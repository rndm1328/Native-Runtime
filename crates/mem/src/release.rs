//! Streamed pages kept in one place. A graphics page of the streaming pool whose bytes stream has
//! sent to the card is read by the card from its copy; the PC page under it stays committed and,
//! once written, stays in the working set (RAM this process holds) for the rest of the run.
//!
//! `VICTORY_POOL_RELEASE=trim`: a little after a page is sent, each address that shows it (the
//! processor window's, the card window's, mem's own view) is asked to leave the working set.
//! The page's contents stay valid: Windows keeps the page on its lists and, under pressure, in the
//! page file, and a later touch brings it back with no help from us. Commit does not fall; RAM in
//! use does. A page mapped anew before its turn is left alone. Off by default.
//!
//! The two Windows rules this rests on are tests here: an address of a section view that is not
//! locked leaves the working set when unlocked (the call reports "not locked" and drops it), page
//! by page and address by address, with its bytes intact; and the same holds for a section a
//! Direct3D 12 heap was opened over.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::ERROR_NOT_LOCKED;
use windows::Win32::System::Memory::VirtualUnlock;

use crate::pages::PAGE;
use crate::streaming::PoolView;

/// How long after stream's word a page is dropped (`VICTORY_POOL_SETTLE=<secs>`, default 2):
/// the worker that makes the card copy and any immediate post-arrival processor or window-fill
/// reads finish first.
fn settle() -> Duration {
    static D: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let secs = std::env::var("VICTORY_POOL_SETTLE").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2).max(1);
        Duration::from_secs(secs)
    })
}

/// Minimum interval between `due()` passes (`VICTORY_POOL_CADENCE_MS=<ms>`, default 500, or 2000
/// when `VICTORY_POOL_SETTLE >= 6` unless overridden).
fn cadence() -> Duration {
    static D: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let default_ms = if settle() >= Duration::from_secs(6) { 2000 } else { 500 };
        let ms = std::env::var("VICTORY_POOL_CADENCE_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(default_ms).max(100);
        Duration::from_millis(ms)
    })
}

static DROPPED: host::Counter = host::Counter::new("mem: pool release: sent graphics pages asked to leave the working set (pages, once a turn)");
static ASKED: host::Counter = host::Counter::new("mem: pool release: calls made to Windows for them (a run of neighbouring addresses each)");
static REFUSED: host::Counter = host::Counter::new("mem: pool release: calls Windows refused (an error other than not-locked)");
static STALE: host::Counter = host::Counter::new("mem: pool release: pages mapped anew before their turn (left alone)");
static LEFT_GPU: host::Counter = host::Counter::new("mem: pool release: sent pages no longer in the GPU window at their turn (system pages, left alone)");
static NOT_WHOLLY: host::Counter = host::Counter::new("mem: pool release: sent pages with bytes not wholly on the card (left alone)");
static WINDOW_DELAYED: host::Counter = host::Counter::new("mem: pool release: sent pages read by a window fill, their trim delayed");
static NOWHERE: host::Counter = host::Counter::new("mem: pool release: sent pages shown at no address mem knows (nothing to drop)");

pub(crate) fn trim_on() -> bool {
    trim()
}

fn trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_POOL_RELEASE").as_deref() {
        Ok("trim") => {
            host::log!(
                "mem: pool release: sent graphics pages wholly on the card leave the working set {} s after they are sent, every {} ms (VICTORY_POOL_RELEASE=trim)",
                settle().as_secs(),
                cadence().as_millis()
            );
            true
        }
        Ok(other) if !other.is_empty() && other != "0" => {
            host::stub!("mem: VICTORY_POOL_RELEASE has a form that is not written (only trim is): nothing is released");
            false
        }
        _ => false,
    })
}

/// Where each pool page shows in the two windows, kept from the pool's map events so a sent page's
/// addresses are known without a walk of every view.
#[derive(Default)]
struct Shown {
    /// By pool page: the tile + 1 it shows at in the processor's window and in the card's (0: none).
    tiles: Vec<[u32; 2]>,
    /// By window and tile: the pool page + 1 shown there (0: none).
    pages: [Vec<u32>; 2],
}

static SHOWN: Mutex<Shown> = Mutex::new(Shown { tiles: Vec::new(), pages: [Vec::new(), Vec::new()] });
static QUEUE: Mutex<VecDeque<(Instant, u32)>> = Mutex::new(VecDeque::new());
/// Bitset of pool pages stream marked as having every byte on the card (`1`), plus whether stream
/// has ever reported a `wholly` bit (`true` once running under `stream`).
static WHOLLY: Mutex<(bool, Vec<u64>)> = Mutex::new((false, Vec::new()));

/// Stream's mark of whether pool page `index` has every byte on the card (`SENT_WHOLLY`).
pub fn pool_page_wholly(index: u32, wholly: bool) {
    let mut g = WHOLLY.lock().unwrap_or_else(|e| e.into_inner());
    g.0 = true;
    let w = index as usize / 64;
    if wholly {
        if g.1.len() <= w {
            g.1.resize(w + 1, 0);
        }
        g.1[w] |= 1u64 << (index % 64);
    } else if let Some(slot) = g.1.get_mut(w) {
        *slot &= !(1u64 << (index % 64));
    }
}

fn is_wholly(index: u32) -> bool {
    let g = WHOLLY.lock().unwrap_or_else(|e| e.into_inner());
    !g.0 || g.1.get(index as usize / 64).is_some_and(|&w| w >> (index % 64) & 1 != 0)
}

/// Stream's word that a window fill just read pool page `index` after it was sent: push its turn
/// back by `settle()` so the copy finishes before any trim.
pub fn pool_page_window_filled(index: u32) {
    if !trim() {
        return;
    }
    WINDOW_DELAYED.hit();
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back((Instant::now(), index));
}

fn slot<T: Default + Clone>(v: &mut Vec<T>, i: usize) -> &mut T {
    if v.len() <= i {
        v.resize(i + 1, T::default());
    }
    &mut v[i]
}

impl Shown {
    fn clear(&mut self, w: usize, tile: u32) {
        let old = std::mem::take(slot(&mut self.pages[w], tile as usize));
        if old != 0 {
            let t = &mut slot(&mut self.tiles, old as usize - 1)[w];
            if *t == tile + 1 {
                *t = 0;
            }
        }
    }

    fn mapped(&mut self, w: usize, tile: u32, first: u32, n: u32) {
        for k in 0..n {
            self.clear(w, tile + k);
            *slot(&mut self.pages[w], (tile + k) as usize) = first + k + 1;
            slot(&mut self.tiles, (first + k) as usize)[w] = tile + k + 1;
        }
    }

    fn unmapped(&mut self, w: usize, tile: u32, n: u32) {
        for k in 0..n {
            self.clear(w, tile + k);
        }
    }

    fn tiles_of(&self, page: u32) -> [Option<u32>; 2] {
        let t = self.tiles.get(page as usize).copied().unwrap_or_default();
        [t[0].checked_sub(1), t[1].checked_sub(1)]
    }
}

/// The pool's map events, from `streaming::translate`.
pub(crate) fn pool_mapped(view: PoolView, tile: u32, first: u32, n: u32) {
    SHOWN.lock().unwrap_or_else(|e| e.into_inner()).mapped(view as usize, tile, first, n);
}

pub(crate) fn pool_unmapped(view: PoolView, tile: u32, n: u32) {
    SHOWN.lock().unwrap_or_else(|e| e.into_inner()).unmapped(view as usize, tile, n);
}

/// Ask Windows to drop `[va, va + len)` from the working set. True when it did: unlocking memory
/// that is not locked reports "not locked" and removes its pages from the working set. Memory
/// that was locked is unlocked by the first call and dropped by the second.
pub fn drop_from_working_set(va: usize, len: usize) -> bool {
    for _ in 0..2 {
        match unsafe { VirtualUnlock(va as _, len) } {
            Ok(()) => continue,
            Err(e) => return e.code() == ERROR_NOT_LOCKED.to_hresult(),
        }
    }
    false
}

/// Stream's word that pool page `index` is on the card: its turn to leave the working set comes
/// after `SETTLE`. Pages whose turn has come go now.
pub(crate) fn page_sent(index: u32) {
    if !trim() {
        return;
    }
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back((Instant::now(), index));
    due();
}

/// Sorted page addresses as runs of neighbours: (first address, pages), no run over `most` pages.
pub(crate) fn runs_of(mut at: Vec<usize>, most: usize) -> Vec<(usize, usize)> {
    at.sort_unstable();
    at.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for va in at {
        match runs.last_mut() {
            Some((first, n)) if *first + *n * PAGE == va && *n < most => *n += 1,
            _ => runs.push((va, 1)),
        }
    }
    runs
}

/// Drop every queued page whose turn has come (from `page_sent`, and from the resident census's
/// thread so the last pages of a burst are not left waiting for the next send). At most twice a
/// second, each page once however often it was sent meanwhile, and neighbouring addresses in one
/// call: a drop costs a system call and a word to every processor that the mapping is gone.
pub(crate) fn due() {
    if !trim() {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let cad = cadence();
    let wait = settle();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|l| now.duration_since(l) < cad) {
            return;
        }
        *last = Some(now);
    }
    let mut ready = Vec::new();
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|&(t, _)| now.duration_since(t) >= wait) {
            ready.push(q.pop_front().unwrap().1);
        }
        // A page sent again (or delayed by a window fill) since is dropped at that later turn, once.
        let later: std::collections::HashSet<u32> = q.iter().map(|e| e.1).collect();
        ready.retain(|i| !later.contains(i));
    }
    ready.sort_unstable();
    ready.dedup();
    if ready.is_empty() {
        return;
    }
    let Some(w) = crate::streaming::pool_windows() else { return };
    let own = crate::state().pages.own_views().into_iter().find(|v| v.0 == w.section).map(|v| v.1);
    let mut at: Vec<usize> = Vec::with_capacity(ready.len() * 3);
    {
        let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        for index in ready {
            if !crate::resident::still_sent(index) {
                STALE.hit();
                continue;
            }
            let tiles = shown.tiles_of(index);
            // A page that left the GPU window is now a processor-only system page (or unmapped):
            // never trim active system pages.
            if tiles[1].is_none() {
                LEFT_GPU.hit();
                continue;
            }
            if !is_wholly(index) {
                NOT_WHOLLY.hit();
                continue;
            }
            let before = at.len();
            at.extend(tiles[0].map(|t| w.cpu + t as usize * PAGE));
            if !crate::streaming::gpu_window_virtual_only_active() {
                at.extend(tiles[1].map(|t| w.gpu + t as usize * PAGE));
            }
            at.extend(own.map(|o| o + index as usize * PAGE));
            if at.len() == before {
                NOWHERE.hit();
            } else {
                DROPPED.hit();
            }
        }
    }
    for (va, n) in runs_of(at, 512) {
        ASKED.hit();
        if !drop_from_working_set(va, n * PAGE) {
            REFUSED.hit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::in_working_set;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE};

    /// A page-file section of `pages` 64 KiB pages and two views of it.
    fn section(pages: usize) -> (HANDLE, usize, usize) {
        let len = pages * PAGE;
        let h = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, (len >> 32) as u32, len as u32, None) }.unwrap();
        let view = || unsafe { MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, len) }.Value as usize;
        let (a, b) = (view(), view());
        assert!(a != 0 && b != 0 && a != b);
        (h, a, b)
    }

    fn close(h: HANDLE, views: [usize; 2]) {
        for v in views {
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as _ }) }.unwrap();
        }
        unsafe { CloseHandle(h) }.unwrap();
    }

    /// Every 4 KiB of `[va, va + len)`: in the working set or not.
    fn resident(va: usize, len: usize) -> Vec<bool> {
        in_working_set(&(va..va + len).step_by(4096).collect::<Vec<_>>())
    }

    fn fill(va: usize, len: usize, seed: u8) {
        for i in (0..len).step_by(4096) {
            unsafe { std::ptr::write_volatile((va + i) as *mut u8, seed.wrapping_add((i / 4096) as u8)) };
        }
    }

    fn check(va: usize, len: usize, seed: u8) {
        for i in (0..len).step_by(4096) {
            assert_eq!(unsafe { std::ptr::read_volatile((va + i) as *const u8) }, seed.wrapping_add((i / 4096) as u8), "byte {i:#x}");
        }
    }

    /// Windows rule 1: a page of a page-file section view leaves the working set when asked, at
    /// the address asked and only there; another view of the same page keeps holding it until it
    /// is asked too; other pages stay; and the bytes are the same when the page is touched again.
    #[test]
    fn a_section_page_leaves_the_working_set_address_by_address_and_keeps_its_bytes() {
        let (h, a, b) = section(4);
        fill(a, 4 * PAGE, 3);
        check(b, 4 * PAGE, 3);
        assert!(resident(a, 4 * PAGE).iter().all(|&r| r) && resident(b, 4 * PAGE).iter().all(|&r| r), "written and read: held at both views");
        // Page 1, through the first view only.
        assert!(drop_from_working_set(a + PAGE, PAGE));
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| !r), "gone at the address asked");
        assert!(resident(b + PAGE, PAGE).iter().all(|&r| r), "the second view still holds the page");
        assert!(resident(a, PAGE).iter().all(|&r| r) && resident(a + 2 * PAGE, 2 * PAGE).iter().all(|&r| r), "the other pages stay");
        // Through the second view too: now no address holds it.
        assert!(drop_from_working_set(b + PAGE, PAGE));
        assert!(resident(b + PAGE, PAGE).iter().all(|&r| !r));
        // Asked again: still true, nothing to do. A run of pages goes in one call.
        assert!(drop_from_working_set(a + PAGE, PAGE));
        assert!(drop_from_working_set(a + 2 * PAGE, 2 * PAGE));
        assert!(resident(a + 2 * PAGE, 2 * PAGE).iter().all(|&r| !r) && resident(b + 2 * PAGE, 2 * PAGE).iter().all(|&r| r));
        // Touched again: the same bytes, and held again where it was touched.
        check(a, 4 * PAGE, 3);
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| r));
        close(h, [a, b]);
    }

    /// Windows rule 2: the same with the section opened as a Direct3D 12 heap and a buffer placed
    /// over it (the software renderer): the open does not lock the pages, a dropped page keeps
    /// its bytes for the processor, and the heap stays usable.
    #[test]
    fn a_section_opened_as_a_heap_still_lets_its_pages_leave() {
        let _serial = crate::serial();
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::*;
        let dev: ID3D12Device3 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device3> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let (h, a, b) = section(4);
        fill(a, 4 * PAGE, 9);
        let heap: ID3D12Heap = unsafe { dev.OpenExistingHeapFromFileMapping(h) }.expect("the section as a heap");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 * PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        unsafe { dev.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }.expect("a buffer over the opened section");
        assert!(drop_from_working_set(a + PAGE, PAGE), "the open does not lock the page");
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| !r), "gone at the address asked");
        check(b, 4 * PAGE, 9);
        check(a, 4 * PAGE, 9);
        assert!(unsafe { dev.GetDeviceRemovedReason() }.is_ok());
        drop(buffer);
        drop(heap);
        close(h, [a, b]);
    }

    /// Addresses go to Windows as runs of neighbours, each address once, no run over the most.
    #[test]
    fn neighbouring_addresses_go_in_one_call() {
        let p = PAGE;
        assert_eq!(runs_of(vec![5 * p, 2 * p, 3 * p, 9 * p, 2 * p, 4 * p], 256), [(2 * p, 4), (9 * p, 1)]);
        assert_eq!(runs_of(vec![p, 2 * p, 3 * p], 2), [(p, 2), (3 * p, 1)]);
        assert!(runs_of(Vec::new(), 2).is_empty());
    }

    /// The table of where pool pages show follows maps, remaps and unmaps in both windows.
    #[test]
    fn the_shown_table_follows_the_pools_maps() {
        let mut s = Shown::default();
        s.mapped(0, 10, 100, 3);
        s.mapped(1, 20, 101, 1);
        assert_eq!([s.tiles_of(100), s.tiles_of(101), s.tiles_of(102), s.tiles_of(7)], [[Some(10), None], [Some(11), Some(20)], [Some(12), None], [None, None]]);
        // Another page at tile 11: page 101 no longer shows in the processor's window.
        s.mapped(0, 11, 300, 1);
        assert_eq!([s.tiles_of(101), s.tiles_of(300)], [[None, Some(20)], [Some(11), None]]);
        // Page 100 moves to tile 40; the unmap of its old tile, coming after, does not forget the new one.
        s.mapped(0, 40, 100, 1);
        s.unmapped(0, 10, 1);
        assert_eq!(s.tiles_of(100), [Some(40), None]);
        s.unmapped(1, 20, 1);
        assert_eq!(s.tiles_of(101), [None, None]);
    }

    /// Stream's `pool_page_wholly` bitset tracks which sent pages hold every byte on the card.
    #[test]
    fn wholly_bitset_tracks_pages_marked_and_unmarked_by_stream() {
        pool_page_wholly(77, true);
        pool_page_wholly(78, false);
        assert!(is_wholly(77));
        assert!(!is_wholly(78));
        pool_page_wholly(77, false);
        assert!(!is_wholly(77));
    }
}
