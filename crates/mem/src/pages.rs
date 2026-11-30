//! Physical pages as pages of sections, mapped as section views into real Windows placeholders,
//! exactly where and when the game maps them.
//!
//! One `XMemAllocatePhysicalPages` call is one pagefile-backed section, committed whole (SEC_COMMIT,
//! so a Direct3D 12 heap can later be opened over it). A page's number is its index in one
//! process-wide index space, shifted left by 4: the game stores `page >> 4` in 21-bit fields
//! and uses 0 for "no page" (exe: X-73, X-76), so indices start at 1 and stay below 2^21.

use std::collections::BTreeMap;
use windows::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::System::Memory::*;
use windows::Win32::System::Threading::GetCurrentProcess;

pub const PAGE: usize = 0x10000;
/// The game packs `page >> 4` into 21 bits: a real limit of the game's own encoding.
const INDEX_LIMIT: u64 = 1 << 21;

pub(crate) const SPLIT: VIRTUAL_FREE_TYPE = VIRTUAL_FREE_TYPE(0x8000 | 0x2); // MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
const COALESCE: VIRTUAL_FREE_TYPE = VIRTUAL_FREE_TYPE(0x8000 | 0x1); // MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS

static SECTIONS_MADE: host::Counter = host::Counter::new("mem: physical-page sections made");
static PAGES_MAPPED: host::Counter = host::Counter::new("mem: pages mapped");
static PAGES_UNMAPPED: host::Counter = host::Counter::new("mem: pages unmapped");
static VIEWS_SPLIT: host::Counter = host::Counter::new("mem: views split by a partial unmap");
static INDICES_REUSED: host::Counter = host::Counter::new("mem: page-number ranges reused after a free");
static MAP_VIEW_CALLS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls (under state lock)");
static MAP_VIEW_FAILS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls that failed (placeholder needed split or page-by-page fallback)");
static MAP_VIEW_PAGE_FALLBACK: host::Counter = host::Counter::new("mem: multi-page map_run calls that fell back to page-by-page mapping");
static MAP_VIEW_OVER_1MS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls over 1 ms");
static UNMAP_VIEW_CALLS: host::Counter = host::Counter::new("mem: UnmapViewOfFile2 calls (under state lock)");
static UNMAP_VIEW_OVER_1MS: host::Counter = host::Counter::new("mem: UnmapViewOfFile2 calls over 1 ms");
static SPLIT_CALLS: host::Counter = host::Counter::new("mem: VirtualFree(split) calls (under state lock)");
static COALESCE_CALLS: host::Counter = host::Counter::new("mem: VirtualFree(coalesce) calls (under state lock)");

/// A map or unmap, as lane E (`stream`) and anyone else listening sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapEvent {
    /// `len` bytes at `va` now show `section`'s bytes from `offset`.
    Mapped { va: usize, len: usize, section: usize, offset: u64 },
    /// `len` bytes at `va` show no page any more.
    Unmapped { va: usize, len: usize },
}

struct Section {
    handle: usize,
    first: u64,
    pages: u64,
    /// Pages not yet freed by the game.
    live: u64,
    /// Views still showing it (Windows keeps the section alive for them; we keep the handle to remap).
    views: u64,
    flags: u64,
    /// mem's own view of the whole section (0 until first asked), for `page_bytes`.
    own: usize,
    /// Where each page sits in the section when not at its own index (`lay_out`): page i at slot
    /// `slot[i]` (`NO_SLOT`: not placed yet, at its own index).
    slot: Option<Vec<u32>>,
    /// Mapped at least once (a section is laid out only before its first map).
    mapped: bool,
}

const NO_SLOT: u32 = u32::MAX;
static LAID_OUT: host::Counter = host::Counter::new("mem: pages laid out in their section by the address they are mapped at (the graphics heap)");
pub(crate) static NOT_LAID_OUT: host::Counter = host::Counter::new("mem: pages that could not be laid out by address (mapped before, or a slot taken)");

#[derive(Clone, Copy)]
struct View {
    len: usize,
    section: usize,
    offset: u64,
}

/// Read-mostly mirror of `Pages::views`, synced on every map/unmap so `homes::region_home`
/// resolves `Home::Placeholder | Home::Part` views across render threads without contending on
/// the global `mem::STATE` mutex.
static VIEWS_CACHE: std::sync::RwLock<BTreeMap<usize, View>> = std::sync::RwLock::new(BTreeMap::new());

/// Like `Pages::view_at`, reading `VIEWS_CACHE` under a shared read lock (no `STATE` mutex).
pub(crate) fn view_at_cached(va: usize) -> Option<(usize, u64, usize)> {
    let g = VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let (&b, v) = g.range(..=va).next_back()?;
    if va >= b + v.len {
        return None;
    }
    let (sec, off) = (v.section, v.offset + (va - b) as u64);
    let mut end = b + v.len;
    while let Some(n) = g.get(&end).filter(|n| n.section == sec && n.offset == off + (end - va) as u64) {
        end += n.len;
    }
    Some((sec, off, end - va))
}

/// Every view now: (address, length, section, offset), from the mirror (no `STATE` mutex).
pub(crate) fn views_snapshot() -> Vec<(usize, usize, usize, u64)> {
    VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(&va, v)| (va, v.len, v.section, v.offset)).collect()
}

struct SectionSnap {
    first: u64,
    pages: u64,
    live: u64,
    own: usize,
    slot: Option<Vec<u32>>,
}

struct SectionsCache {
    sections: Vec<Option<SectionSnap>>,
    by_first: BTreeMap<u64, usize>,
}

/// Read-mostly mirror of `Pages::sections` and `Pages::by_first`, synced on the rare section
/// metadata updates (`alloc`, `lay_out`, `free`, `close`, first `page_bytes` own-view map) so
/// `page_of`, `page_bytes`, `pool_page_number`, and `figures` never block behind `MapViewOfFile3`
/// / `UnmapViewOfFile2` on the global `mem::STATE` mutex.
static SECTIONS_CACHE: std::sync::RwLock<SectionsCache> = std::sync::RwLock::new(SectionsCache { sections: Vec::new(), by_first: BTreeMap::new() });

/// Like `Pages::lookup`, reading `SECTIONS_CACHE` under a shared read lock (no `STATE` mutex).
pub(crate) fn lookup_cached(page: u64) -> Option<(usize, u64)> {
    if page == 0 || page & 0xf != 0 {
        return None;
    }
    let i = page >> 4;
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let (_, &id) = c.by_first.range(..=i).next_back()?;
    let s = c.sections[id].as_ref()?;
    let k = i.checked_sub(s.first).filter(|&k| k < s.pages)?;
    let at = s.slot.as_ref().map_or(k, |v| if v[k as usize] == NO_SLOT { k } else { v[k as usize] as u64 });
    Some((id, at * PAGE as u64))
}

/// Like `Pages::page_bytes` on the warm path (`own != 0`), reading `SECTIONS_CACHE` under a shared
/// read lock. Returns `Some(Err(()))` if the page is valid but its section's own view is not yet
/// mapped (caller falls back once to `STATE` to map `s.own`).
pub(crate) fn page_bytes_cached(page: u64) -> Option<Result<*mut u8, ()>> {
    if page == 0 || page & 0xf != 0 {
        return None;
    }
    let i = page >> 4;
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let (_, &id) = c.by_first.range(..=i).next_back()?;
    let s = c.sections[id].as_ref()?;
    let k = i.checked_sub(s.first).filter(|&k| k < s.pages)?;
    if s.own == 0 {
        return Some(Err(()));
    }
    let at = s.slot.as_ref().map_or(k, |v| if v[k as usize] == NO_SLOT { k } else { v[k as usize] as u64 });
    Some(Ok((s.own + (at as usize) * PAGE) as *mut u8))
}

/// Like `Pages::page_number`, reading `SECTIONS_CACHE` under a shared read lock (no `STATE` mutex).
pub(crate) fn page_number_cached(id: usize, i: u64) -> Option<u64> {
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let s = c.sections.get(id)?.as_ref()?;
    (i < s.pages).then(|| (s.first + i) << 4)
}

/// Like `Pages::bytes_by_kind`, reading `SECTIONS_CACHE` then `VIEWS_CACHE` without taking
/// `mem::STATE` (locks acquired sequentially, never nested).
pub(crate) fn bytes_by_kind_cached(kind_at: impl Fn(usize) -> Option<usize>) -> ([usize; 4], usize) {
    let lives: Vec<Option<u64>> = {
        let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
        c.sections.iter().map(|s| s.as_ref().map(|s| s.live)).collect()
    };
    let mut kind = vec![0usize; lives.len()];
    {
        let views = VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner());
        for (&va, v) in views.iter() {
            if v.section < kind.len() && kind[v.section] == 0 {
                kind[v.section] = kind_at(va).unwrap_or(0);
            }
        }
    }
    let (mut by, mut nowhere) = ([0usize; 4], 0);
    for (id, live) in lives.into_iter().enumerate() {
        let Some(live) = live else { continue };
        let b = live as usize * PAGE;
        match kind[id] {
            k @ 1..=4 => by[k - 1] += b,
            _ => nowhere += b,
        }
    }
    (by, nowhere)
}

pub(crate) struct Pages {
    sections: Vec<Option<Section>>,
    by_first: BTreeMap<u64, usize>,
    free: BTreeMap<u64, u64>,
    next: u64,
    views: BTreeMap<usize, View>,
}

fn process() -> HANDLE {
    unsafe { GetCurrentProcess() }
}

/// Cut `[va, va+len)` out of the placeholder holding it, as a placeholder of its own.
/// Fails harmlessly when the range already is one.
pub(crate) fn split(va: usize, len: usize) -> bool {
    SPLIT_CALLS.hit();
    let t = std::time::Instant::now();
    let ok = unsafe { VirtualFree(va as _, len, SPLIT).is_ok() };
    host::meter::count("mem: microseconds in VirtualFree(split) (under state lock)", t.elapsed().as_micros() as u64, false);
    ok
}

impl Pages {
    pub(crate) const fn new() -> Self {
        Self { sections: Vec::new(), by_first: BTreeMap::new(), free: BTreeMap::new(), next: 1, views: BTreeMap::new() }
    }

    /// Make `count` pages: one section. Returns their numbers.
    /// Pages handed out and not freed (XMEM_WORKING_SET_STATISTICS' physical page count).
    pub(crate) fn allocated(&self) -> u64 {
        self.next - 1 - self.free.values().sum::<u64>()
    }

    pub(crate) fn alloc(&mut self, flags: u64, count: u64) -> Option<Vec<u64>> {
        if count == 0 {
            return Some(Vec::new());
        }
        // ponytail: first fit over unmerged freed ranges; merge neighbours if the game churns page allocations.
        let reuse = self.free.iter().find(|(_, &n)| n >= count).map(|(&f, &n)| (f, n));
        let first = match reuse {
            Some((f, n)) => {
                self.free.remove(&f);
                if n > count {
                    self.free.insert(f + count, n - count);
                }
                INDICES_REUSED.hit();
                f
            }
            None => {
                if self.next + count > INDEX_LIMIT {
                    host::log!("mem: XMemAllocatePhysicalPages: {count} pages past the game's 21-bit page numbers ({} in use)", self.next - 1);
                    gap!("mem: physical pages past the game's 21-bit page-number field");
                    return None; // the console's failure: no pages
                }
                let f = self.next;
                self.next += count;
                f
            }
        };
        let bytes = count * PAGE as u64;
        let h = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE | SEC_COMMIT, (bytes >> 32) as u32, bytes as u32, None)
        };
        let h = match h {
            Ok(h) => h,
            Err(e) => {
                host::log!("mem: XMemAllocatePhysicalPages: a section of {} MiB refused by Windows: {e}", bytes >> 20);
                self.free.insert(first, count);
                return None;
            }
        };
        SECTIONS_MADE.hit();
        let id = self.sections.len();
        if self.sections.len() == self.sections.capacity() {
            crate::GROWTH.hit();
        }
        self.sections.push(Some(Section { handle: h.0 as usize, first, pages: count, live: count, views: 0, flags, own: 0, slot: None, mapped: false }));
        self.by_first.insert(first, id);
        {
            let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            if c.sections.len() <= id {
                c.sections.resize_with(id + 1, || None);
            }
            c.sections[id] = Some(SectionSnap { first, pages: count, live: count, own: 0, slot: None });
            c.by_first.insert(first, id);
        }
        Some((first..first + count).map(|i| i << 4).collect())
    }

    /// A page number back to (section, byte offset).
    pub(crate) fn lookup(&self, page: u64) -> Option<(usize, u64)> {
        if page == 0 || page & 0xf != 0 {
            return None;
        }
        let i = page >> 4;
        let (_, &id) = self.by_first.range(..=i).next_back()?;
        let s = self.sections[id].as_ref()?;
        let k = i.checked_sub(s.first).filter(|&k| k < s.pages)?;
        let at = s.slot.as_ref().map_or(k, |v| if v[k as usize] == NO_SLOT { k } else { v[k as usize] as u64 });
        Some((id, at * PAGE as u64))
    }

    /// Before `pages` are mapped at `va`: place each in its section at `va`'s offset from `base`,
    /// so a section the size of the reservation `[base, base+size)` holds its pages in the
    /// reservation's address order (the graphics heap: the game maps its one page set into five
    /// parts in an order of its own and reads three parts as one buffer, exe: X-75, X-416).
    /// Only a section never mapped before and exactly the reservation's size.
    pub(crate) fn lay_out(&mut self, va: usize, pages: &[u64], base: usize, size: usize) {
        let mut dirty: Vec<usize> = Vec::new();
        for (n, &p) in pages.iter().enumerate() {
            let Some((id, _)) = self.lookup(p) else { continue };
            let s = self.sections[id].as_mut().unwrap();
            if s.pages as usize * PAGE != size {
                continue;
            }
            if s.slot.is_none() {
                if s.mapped || s.own != 0 {
                    NOT_LAID_OUT.hit();
                    continue;
                }
                s.slot = Some(vec![NO_SLOT; s.pages as usize]);
                if !dirty.contains(&id) {
                    dirty.push(id);
                }
            }
            let k = ((p >> 4) - s.first) as usize;
            let want = ((va + n * PAGE - base) / PAGE) as u32;
            let v = s.slot.as_mut().unwrap();
            if v[k] == NO_SLOT {
                if v.contains(&want) {
                    NOT_LAID_OUT.hit();
                    continue;
                }
                v[k] = want;
                LAID_OUT.hit();
                if !dirty.contains(&id) {
                    dirty.push(id);
                }
            }
        }
        if !dirty.is_empty() {
            let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            for id in dirty {
                if let (Some(src), Some(dst)) = (self.sections.get(id).and_then(|x| x.as_ref()), c.sections.get_mut(id).and_then(|x| x.as_mut())) {
                    dst.slot = src.slot.clone();
                }
            }
        }
    }

    /// The game frees pages (any subset, any order). A section goes when its last page goes.
    pub(crate) fn free(&mut self, pages: &[u64]) -> usize {
        let mut unknown = 0;
        let mut touched: Vec<usize> = Vec::new();
        for &p in pages {
            let Some((id, _)) = self.lookup(p) else {
                unknown += 1;
                continue;
            };
            let s = self.sections[id].as_mut().unwrap();
            s.live -= 1;
            if s.live == 0 {
                let first = s.first;
                self.by_first.remove(&first);
                self.free.insert(first, s.pages);
                {
                    let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
                    c.by_first.remove(&first);
                    if let Some(cs) = c.sections.get_mut(id).and_then(|x| x.as_mut()) {
                        cs.live = 0;
                    }
                }
                if s.views == 0 {
                    self.close(id);
                }
            } else if !touched.contains(&id) {
                touched.push(id);
            }
        }
        if !touched.is_empty() {
            let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            for id in touched {
                if let (Some(src), Some(dst)) = (self.sections.get(id).and_then(|x| x.as_ref()), c.sections.get_mut(id).and_then(|x| x.as_mut())) {
                    dst.live = src.live;
                }
            }
        }
        unknown
    }

    fn close(&mut self, id: usize) {
        crate::streaming::invalidate_pool_cache(id);
        {
            let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = c.sections.get_mut(id) {
                if let Some(old) = slot.take() {
                    c.by_first.remove(&old.first);
                }
            }
        }
        if let Some(s) = self.sections[id].take() {
            unsafe {
                if s.own != 0 {
                    let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: s.own as _ });
                }
                let _ = CloseHandle(HANDLE(s.handle as _));
            }
        }
    }

    /// `(first_page_index, page_count, own_view_base)` for a linear (non-rearranged) section whose
    /// own view is mapped, used to cache lock-free `mem::pool_page_bytes`.
    pub(crate) fn pool_cache_info(&self, id: usize) -> Option<(u64, u32, usize)> {
        let s = self.sections.get(id)?.as_ref()?;
        if s.own == 0 || s.slot.is_some() {
            return None;
        }
        Some((s.first, s.pages as u32, s.own))
    }

    pub(crate) fn section_handle(&self, id: usize) -> Option<HANDLE> {
        self.sections.get(id)?.as_ref().map(|s| HANDLE(s.handle as _))
    }

    pub(crate) fn section_flags(&self, id: usize) -> Option<u64> {
        self.sections.get(id)?.as_ref().map(|s| s.flags)
    }

    /// What backs `va`: (section, byte offset), if a page is mapped there.
    pub(crate) fn page_at(&self, va: usize) -> Option<(usize, u64)> {
        let (&b, v) = self.views.range(..=va).next_back()?;
        (va < b + v.len).then(|| (v.section, v.offset + (va - b) as u64))
    }

    /// Like `page_at`, with the bytes from `va` that stay contiguous in both the address space
    /// and the section, across adjacent views.
    pub(crate) fn view_at(&self, va: usize) -> Option<(usize, u64, usize)> {
        let (&b, v) = self.views.range(..=va).next_back()?;
        if va >= b + v.len {
            return None;
        }
        let (sec, off) = (v.section, v.offset + (va - b) as u64);
        let mut end = b + v.len;
        while let Some(n) = self.views.get(&end).filter(|n| n.section == sec && n.offset == off + (end - va) as u64) {
            end += n.len;
        }
        Some((sec, off, end - va))
    }

    /// A processor pointer to a page's bytes, through mem's own view of its whole section
    /// (made at the first ask; it is no mapping of the game's).
    pub(crate) fn page_bytes(&mut self, page: u64) -> Option<*mut u8> {
        let (id, off) = self.lookup(page)?;
        let s = self.sections[id].as_mut()?;
        if s.own == 0 {
            let v = unsafe { MapViewOfFile3(HANDLE(s.handle as _), Some(process()), None, 0, 0, VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE.0, None) };
            if v.Value.is_null() {
                host::log!("mem: our own view of a section of {} MiB refused: {:?}", (s.pages as usize * PAGE) >> 20, unsafe { GetLastError() });
                return None;
            }
            s.own = v.Value as usize;
            let mut c = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            if let Some(cs) = c.sections.get_mut(id).and_then(|x| x.as_mut()) {
                cs.own = s.own;
            }
        }
        Some((s.own + off as usize) as *mut u8)
    }

    /// mem's own view of each section that has one: (section, address, pages).
    pub(crate) fn own_views(&self) -> Vec<(usize, usize, u64)> {
        self.sections.iter().enumerate().filter_map(|(id, s)| s.as_ref().filter(|s| s.own != 0).map(|s| (id, s.own, s.pages))).collect()
    }

    pub(crate) fn section_pages(&self, id: usize) -> Option<u64> {
        self.sections.get(id)?.as_ref().map(|s| s.pages)
    }

    /// Live page bytes by the kind of the region each section shows in (`kind_at(va)`, 1..=4),
    /// and the live bytes of sections shown nowhere.
    pub(crate) fn bytes_by_kind(&self, kind_at: impl Fn(usize) -> Option<usize>) -> ([usize; 4], usize) {
        let mut kind = vec![0usize; self.sections.len()];
        for (&va, v) in &self.views {
            if kind[v.section] == 0 {
                kind[v.section] = kind_at(va).unwrap_or(0);
            }
        }
        let (mut by, mut nowhere) = ([0usize; 4], 0);
        for (id, s) in self.sections.iter().enumerate() {
            let Some(s) = s else { continue };
            let b = s.live as usize * PAGE;
            match kind[id] {
                k @ 1..=4 => by[k - 1] += b,
                _ => nowhere += b,
            }
        }
        (by, nowhere)
    }

    /// The views in `[lo, hi)`: (address, length).
    pub(crate) fn views_in(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        if hi <= lo {
            return Vec::new();
        }
        self.views.range(lo..hi).map(|(&va, v)| (va, v.len)).collect()
    }

    /// Every address at which byte `offset` of section `id` shows now.
    pub(crate) fn views_of(&self, id: usize, offset: u64) -> Vec<usize> {
        self.views.iter().filter(|(_, v)| v.section == id && offset >= v.offset && offset < v.offset + v.len as u64).map(|(&va, v)| va + (offset - v.offset) as usize).collect()
    }

    /// The game page number of page `i` of section `id`.
    pub(crate) fn page_number(&self, id: usize, i: u64) -> Option<u64> {
        let s = self.sections.get(id)?.as_ref()?;
        (i < s.pages).then(|| (s.first + i) << 4)
    }

    pub(crate) fn mapped_bytes_in(&self, base: usize, size: usize) -> usize {
        self.views.range(base..base + size).map(|(_, v)| v.len).sum()
    }

    /// Map `pages` at `va`, one 64 KiB page each, replacing whatever was there.
    pub(crate) fn map(&mut self, va: usize, pages: &[u64], ev: &mut Vec<MapEvent>) -> bool {
        self.unmap(va, pages.len() * PAGE, ev);
        let mut i = 0;
        while i < pages.len() {
            let Some((sec, off)) = self.lookup(pages[i]) else {
                host::log!("mem: map at {:#x}: page {:#x} is not one of ours", va + i * PAGE, pages[i]);
                return false;
            };
            if let Some(s) = self.sections[sec].as_mut() {
                s.mapped = true;
            }
            // One view for a run of consecutive pages of one section.
            let mut n = 1;
            while i + n < pages.len() && self.lookup(pages[i + n]) == Some((sec, off + (n * PAGE) as u64)) {
                n += 1;
            }
            if !self.map_run(va + i * PAGE, n * PAGE, sec, off, ev) {
                return false;
            }
            i += n;
        }
        if !pages.is_empty() {
            PAGES_MAPPED.add(pages.len() as u64);
        }
        true
    }

    pub(crate) fn map_run(&mut self, va: usize, len: usize, sec: usize, off: u64, ev: &mut Vec<MapEvent>) -> bool {
        let h = self.section_handle(sec).unwrap();
        let try_map = || {
            MAP_VIEW_CALLS.hit();
            let t = std::time::Instant::now();
            let ok = unsafe {
                MapViewOfFile3(h, Some(process()), Some(va as _), off, len, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE.0, None).Value as usize == va
            };
            let us = t.elapsed().as_micros() as u64;
            host::meter::count("mem: microseconds in MapViewOfFile3 (under state lock)", us, false);
            if us >= 1000 {
                MAP_VIEW_OVER_1MS.hit();
            }
            if !ok {
                MAP_VIEW_FAILS.hit();
            }
            ok
        };
        let ok = try_map() || (split(va, len) && try_map());
        if !ok {
            if len > PAGE {
                MAP_VIEW_PAGE_FALLBACK.hit();
                // The range spans placeholders cut earlier: page by page always fits.
                return (0..len / PAGE).all(|k| self.map_run(va + k * PAGE, PAGE, sec, off + (k * PAGE) as u64, ev));
            }
            host::log!("mem: MapViewOfFile3 at {va:#x} refused: {:?}", unsafe { GetLastError() });
            return false;
        }
        let view = View { len, section: sec, offset: off };
        self.views.insert(va, view);
        VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).insert(va, view);
        self.sections[sec].as_mut().unwrap().views += 1;
        ev.push(MapEvent::Mapped { va, len, section: sec, offset: off });
        true
    }

    /// Unmap `[va, va+len)`. Views reaching outside it are cut: the parts outside are mapped again.
    pub(crate) fn unmap(&mut self, va: usize, len: usize, ev: &mut Vec<MapEvent>) {
        let end = va + len;
        let hit: Vec<(usize, View)> = self
            .views
            .range(..end)
            .rev()
            .take_while(|(&b, v)| b + v.len > va)
            .map(|(&b, &v)| (b, v))
            .collect();
        for (b, v) in hit {
            self.views.remove(&b);
            VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).remove(&b);
            UNMAP_VIEW_CALLS.hit();
            let t = std::time::Instant::now();
            unsafe {
                if let Err(e) = UnmapViewOfFile2(process(), MEMORY_MAPPED_VIEW_ADDRESS { Value: b as _ }, MEM_PRESERVE_PLACEHOLDER) {
                    host::log!("mem: UnmapViewOfFile2 at {b:#x}: {e}");
                }
            }
            let us = t.elapsed().as_micros() as u64;
            host::meter::count("mem: microseconds in UnmapViewOfFile2 (under state lock)", us, false);
            if us >= 1000 {
                UNMAP_VIEW_OVER_1MS.hit();
            }
            let (lo, hi) = (b.max(va), (b + v.len).min(end));
            PAGES_UNMAPPED.add(((hi - lo) / PAGE) as u64);
            ev.push(MapEvent::Unmapped { va: lo, len: hi - lo });
            let s = self.sections[v.section].as_mut().unwrap();
            s.views -= 1;
            // Keep the section open while we re-map the kept parts.
            if b < va || b + v.len > end {
                VIEWS_SPLIT.hit();
                if b < va {
                    self.map_run(b, va - b, v.section, v.offset, ev);
                }
                if b + v.len > end {
                    self.map_run(end, b + v.len - end, v.section, v.offset + (end - b) as u64, ev);
                }
            }
            let s = self.sections[v.section].as_ref().unwrap();
            if s.live == 0 && s.views == 0 {
                self.close(v.section);
            }
        }
    }

    /// Put the placeholder pieces of `[base, base+size)` back together once nothing is mapped in it,
    /// so the game's own `VirtualFree(base, 0, MEM_RELEASE)` frees the whole region.
    pub(crate) fn coalesce(&self, base: usize, size: usize) {
        if self.views.range(base..base + size).next().is_none() {
            COALESCE_CALLS.hit();
            let t = std::time::Instant::now();
            unsafe {
                let _ = VirtualFree(base as _, size, COALESCE);
            }
            host::meter::count("mem: microseconds in VirtualFree(coalesce) (under state lock)", t.elapsed().as_micros() as u64, false);
        }
    }
}
