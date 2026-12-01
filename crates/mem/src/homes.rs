//! Where the card reads a game GPU address: the Direct3D 12 buffer and offset holding its bytes.
//!
//! A game GPU address is the processor address of the same bytes. Each region's home is found at
//! the first lookup and kept:
//! - homes registered by a higher crate (`set_home`: e.g. `stream`'s card copy at arrival, or a
//!   `gfx` resource made over the placeholder area) come first, the innermost first;
//! - then enclosing homes (`set_outer_home`): the write-only pool's GPU upload heaps, or one
//!   buffer over a whole window, which the homes inside it do not erase and are not erased by;
//! - the slow form, every bind counted (`home_for`): a commit's PC memory opened as a heap
//!   (`OpenExistingHeapFromAddress`), or a placeholder page's section opened as a heap
//!   (`OpenExistingHeapFromFileMapping`), each with one buffer over it (a section's home runs
//!   only as far as the view, `contiguous`). By kind: the coherent pools are read-back memory
//!   (the card writes, the processor reads); anything else here is a gap, named by its count.

//!
//! A lookup takes one read lock and does arithmetic: each home's card address is worked out once,
//! when it is set (no driver call per bind).

use std::collections::{BTreeMap, HashMap};
use std::sync::RwLock;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::Home;

/// The home of a game GPU address.
#[derive(Clone, Debug)]
pub struct GpuHome {
    /// A buffer over the home.
    pub resource: ID3D12Resource,
    /// The byte offset of the address in `resource`.
    pub offset: u64,
    /// The real GPU address the card reads it at (`resource`'s address + `offset`); 0 for a texture.
    pub gpu: u64,
    /// Bytes from the address that stay contiguous in this home.
    pub contiguous: u64,
    /// 0: card memory. Else PC memory the card reads over the bus: 1 + the class of the region
    /// it lies in (`card_reads` counts the bytes bound there).
    pub pc: u8,
    /// Bytes already marked as sized in `OpenedHeap::used` during lookup (`home_covering` /
    /// `region_home`), so `card_reads` skips a redundant `OPENED_HEAPS` lock + lookup.
    pub(crate) used_marked_bytes: u64,
}

impl GpuHome {
    /// A buffer's home (a texture's has no GPU address).
    pub fn is_buffer(&self) -> bool {
        self.gpu != 0
    }
}

#[derive(Clone)]
struct Res(ID3D12Resource);

/// Where a registration's resource goes when the registration is dropped (a home replaced or
/// cleared, an opened heap let go): gfx holds it until every list recorded so far has run
/// (`gfx::release_after_recorded`), so card memory a queued list may still read is never given
/// back under it. Unset (tests, before the device): released at once.
static RELEASE_LATER: std::sync::OnceLock<fn(ID3D12Resource)> = std::sync::OnceLock::new();

/// gfx's deferred release, for every registration's resource (set once, at device creation).
pub fn set_release_later(f: fn(ID3D12Resource)) {
    let _ = RELEASE_LATER.set(f);
}

impl Drop for Res {
    fn drop(&mut self) {
        if let Some(f) = RELEASE_LATER.get() {
            f(self.0.clone());
        }
    }
}
unsafe impl Send for Res {}
unsafe impl Sync for Res {}

/// A registered home: `len` bytes from its address live in `res` from `offset`; `gpu` is the
/// card address of `res` (0 for a texture), read once when the home is set.
#[derive(Clone)]
struct Entry {
    len: usize,
    res: Res,
    offset: u64,
    gpu: u64,
    /// An enclosing home's "are this address's bytes there yet" (stream's tiles), asked at
    /// every lookup that lands in it.
    filled: Option<fn(u64) -> bool>,
    /// `GpuHome::pc`, read once when the home is set.
    pc: u8,
}

impl Entry {
    fn new(va: usize, len: usize, r: &ID3D12Resource, offset: u64) -> Entry {
        // A texture has no GPU address (asking makes the debug layer warn).
        let buffer = unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        // A placed resource answers with its heap's properties; a reserved one fails (tiles on the card).
        let mut p = D3D12_HEAP_PROPERTIES::default();
        // Buffers only: a texture's home is on the card, and asking a reserved texture raises
        // Direct3D error 901 at every home set (boot1: 15,531 of them, the start screen at 4 fps).
        let pc = buffer && unsafe { r.GetHeapProperties(Some(&mut p), None) }.is_ok() && !crate::ledger::local(&p);
        Entry { pc: if pc { pc_class(va) } else { 0 }, ..Entry::on_card(len, r, offset) }
    }

    /// A home over tiles (stream's window parts: reserved buffers, on the card): its heap is not
    /// asked (a reserved resource has none; asking raises Direct3D error 901).
    fn on_card(len: usize, r: &ID3D12Resource, offset: u64) -> Entry {
        let buffer = unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        Entry { len, res: Res(r.clone()), offset, gpu: if buffer { unsafe { r.GetGPUVirtualAddress() } } else { 0 }, filled: None, pc: 0 }
    }

    fn gpu_at(&self, base: usize, va: usize, bytes: u64) -> (u64, u64) {
        let offset = self.offset + (va - base) as u64;
        reads(self.pc, bytes, Use::Bind);
        (if self.gpu != 0 { self.gpu + offset } else { 0 }, (base + self.len - va) as u64)
    }
    fn at(&self, base: usize, va: usize) -> GpuHome {
        let offset = self.offset + (va - base) as u64;
        GpuHome { resource: self.res.0.clone(), offset, gpu: if self.gpu != 0 { self.gpu + offset } else { 0 }, contiguous: (base + self.len - va) as u64, pc: self.pc, used_marked_bytes: 0 }
    }
}

/// Registered by higher crates (`set_home`): va -> home. They do not overlap one another.
static INNER: RwLock<BTreeMap<usize, Entry>> = RwLock::new(BTreeMap::new());
/// Enclosing homes (`set_outer_home`), few: (va, home).
static OUTER: RwLock<Vec<(usize, Entry)>> = RwLock::new(Vec::new());
/// Texture homes by their exact base, beside INNER. The console's GFX10 layout places a
/// texture's smallest levels at its base and level 0 last, and the game packs its partially
/// resident textures so that one texture's larger levels run over the next ones' bases (lanes1:
/// textures at +0, +32 KiB, +48 KiB of 92, 44 and 684 KiB, each with only its small levels
/// there). INNER keeps one home per range, so each texture made took its neighbours' homes; a
/// lookup at a texture's own base answers with that texture here, whichever took the range.
/// Removed by a release at that base (`clear_home`), by a buffer home set over it, or by an unmap.
static TEXTURE_BASES: RwLock<BTreeMap<usize, Entry>> = RwLock::new(BTreeMap::new());

/// One opened PC-memory heap and its placed buffer aliases at 0, +64 KiB, and +128 KiB.
/// Each phase stores `(resource, gpu_va)` so `region_home` never calls `GetDesc()` or
/// `GetGPUVirtualAddress()` on lookups.
struct OpenedHeap {
    heap: ID3D12Heap,
    size: u64,
    phases: [Option<(Res, u64)>; 3],
    /// Our own view of the section the heap was opened at (`open_section`), 0 for a heap opened at
    /// the game's own address.
    view: usize,
    /// Which of its 64 KiB pages the card has been given (`opened`: counts only).
    used: crate::opened::Used,
}
unsafe impl Send for OpenedHeap {}
unsafe impl Sync for OpenedHeap {}

impl Drop for OpenedHeap {
    /// Windows refuses to unmap a view while a heap opened at it lives, and the heap lives until
    /// its buffers' deferred release: the view waits in `VIEWS_TO_UNMAP`.
    fn drop(&mut self) {
        if self.view != 0 {
            VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).push(self.view);
        }
    }
}

/// Views of sections whose opened heap was dropped, unmapped once Windows allows it (`unmap_retired`).
static VIEWS_TO_UNMAP: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static SECTION_VIEWS: host::Counter = host::Counter::new("mem: sections opened for the card at a view of our own (their commit goes back when the process ends)");
static SECTION_BY_MAPPING: host::Counter = host::Counter::new("mem: sections opened for the card by their handle (Windows keeps their commit after the process ends, until a restart)");

/// How a section is opened as a heap: at a view of our own unless `VICTORY_SECTION_HEAP=mapping`
/// (by its handle, the earlier form).
fn section_by_view() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SECTION_HEAP").as_deref() != Ok("mapping"))
}

/// The views in `VIEWS_TO_UNMAP` whose heap is gone by now are unmapped; the rest wait.
fn unmap_retired() {
    use windows::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
    let mut g = VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|&v| unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as _ }) }.is_err());
}

/// The section `handle` as a Direct3D 12 heap, and our view it was opened at (0: by its handle).
///
/// A section opened by its handle (`OpenExistingHeapFromFileMapping`) keeps its whole commit
/// charged to the machine after the process has ended, however the process ends and even when the
/// heap, every view and the handle were let go first, on the card and on WARP alike: each run left
/// what it had opened this way behind, until Windows was restarted. The same section opened at
/// the address of a view (`OpenExistingHeapFromAddress`) leaves nothing. The view is one of our
/// own, apart from the game's: Windows locks the view a heap is opened at (no protection change,
/// no unmap while the heap lives), and the game's views stay free to be protected (`bufguard`),
/// unmapped and remapped.
fn open_section(dev: &ID3D12Device3, handle: windows::Win32::Foundation::HANDLE) -> windows::core::Result<(ID3D12Heap, usize)> {
    use windows::Win32::System::Memory::{MapViewOfFile3, UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE};
    if section_by_view() {
        let v = unsafe { MapViewOfFile3(handle, Some(windows::Win32::System::Threading::GetCurrentProcess()), None, 0, 0, VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE.0, None) };
        if !v.Value.is_null() {
            match unsafe { dev.OpenExistingHeapFromAddress::<ID3D12Heap>(v.Value) } {
                Ok(heap) => {
                    SECTION_VIEWS.hit();
                    return Ok((heap, v.Value as usize));
                }
                Err(e) => {
                    let _ = unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v.Value }) };
                    if SECTION_BY_MAPPING.get() < 8 {
                        host::log!("mem: a section's view refused as a Direct3D 12 heap ({e}): opened by its handle (its commit stays charged after the run)");
                    }
                }
            }
        } else if SECTION_BY_MAPPING.get() < 8 {
            host::log!("mem: a view of our own of a section refused ({:?}): the section is opened by its handle (its commit stays charged after the run)", unsafe { windows::Win32::Foundation::GetLastError() });
        }
    }
    SECTION_BY_MAPPING.hit();
    Ok((unsafe { dev.OpenExistingHeapFromFileMapping::<ID3D12Heap>(handle) }?, 0))
}

#[derive(Default)]
struct Opened {
    /// Commits opened as heaps for the card (slow form), by region base.
    regions: HashMap<usize, OpenedHeap>,
    /// Sections opened as heaps, by section id.
    sections: HashMap<usize, OpenedHeap>,
    /// O(1) reverse index from placed buffer `ID3D12Resource` raw pointer -> `(is_section, key, phase)`
    /// so `given_in` never linearly scans every opened heap and phase.
    by_res: HashMap<usize, (bool, usize, u8)>,
}

static OPENED_HEAPS: RwLock<Option<Opened>> = RwLock::new(None);
static UNFILLED: host::Counter = host::Counter::new("mem: binds into the streaming window over tiles with no bytes yet (they read zeros)");
static UNFILLED_BYTES: host::Counter = host::Counter::new("mem: of those, binds where the game's own memory at the address holds bytes that are not zero (bytes the card never got: the first 48 logged)");
static UNFILLED_ZERO: host::Counter = host::Counter::new("mem: of those, binds where the game's own memory at the address is zeros too, or not readable (nothing lost)");

/// A bind into a window tile with no card memory: counted, and told apart by what the game's
/// own memory holds there (the pool is PC memory: bytes there that are not zero never reached
/// the card, and the card reads zeros in their place).
fn unfilled(va: usize) {
    let t = std::time::Instant::now();
    UNFILLED.hit();
    // On the virtual-only streaming GPU window, avoid `VirtualQuery` over the 24 GiB placeholder
    // and read through `VIEWS_CACHE` + the section's own view (`s.own`) directly.
    if crate::streaming::is_virtual_gpu_window(va, 64) {
        let ptr = crate::pages::view_at_cached(va)
            .filter(|&(_, _, left)| left >= 64)
            .and_then(|(sec, off, _)| crate::pages::section_own_ptr_cached(sec, off));
        match ptr {
            Some(p) => {
                let w: [u32; 16] = unsafe { std::ptr::read_unaligned(p as *const [u32; 16]) };
                if w.iter().all(|&x| x == 0) {
                    UNFILLED_ZERO.hit();
                } else if UNFILLED_BYTES.hit() <= 48 {
                    host::log!("mem: a bind at {va:#x} into a window tile with no card memory, where the game's memory holds {:08x?}", &w[..8]);
                }
            }
            None => {
                UNFILLED_ZERO.hit();
            }
        }
        host::meter::count("mem: microseconds in homes::unfilled()", t.elapsed().as_micros() as u64, false);
        return;
    }
    use windows::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) };
    let end = m.BaseAddress as usize + m.RegionSize;
    let readable = n != 0 && m.State == MEM_COMMIT && m.Protect.0 & (PAGE_NOACCESS.0 | PAGE_GUARD.0) == 0 && end >= va + 64;
    if !readable {
        UNFILLED_ZERO.hit();
        host::meter::count("mem: microseconds in homes::unfilled()", t.elapsed().as_micros() as u64, false);
        return;
    }
    let w: [u32; 16] = unsafe { std::ptr::read_unaligned(va as *const [u32; 16]) };
    if w.iter().all(|&x| x == 0) {
        UNFILLED_ZERO.hit();
    } else if UNFILLED_BYTES.hit() <= 48 {
        host::log!("mem: a bind at {va:#x} into a window tile with no card memory, where the game's memory holds {:08x?}", &w[..8]);
    }
    host::meter::count("mem: microseconds in homes::unfilled()", t.elapsed().as_micros() as u64, false);
}

static NO_HOME: host::Counter = host::Counter::new("mem: GPU addresses with no home");
static BEFORE_CARD: host::Counter = host::Counter::new("mem: card-only commit looked up before its card resource was made (answered none)");
static NO_DEVICE: host::Counter = host::Counter::new("mem: GPU homes asked before the device");
static OPENED: host::Counter = host::Counter::new("mem: PC memory opened as a Direct3D 12 heap for the card (slow form)");
static SLOW_BINDS: host::Counter = host::Counter::new("mem: card bound PC memory (slow form), every bind");

/// How the card uses a bind, for the slow-form count (`home_for`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    /// Shader reads, vertex and index buffers, copy sources.
    Read,
    /// Unordered access, copy destinations, render targets.
    Write,
    /// The caller did not say (`home`).
    Unknown,
}

/// Binds the card made into PC memory, by region class and access (read, write, unknown).
static SLOW: [[std::sync::atomic::AtomicU64; 3]; 32] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 32];

#[inline]
fn slow_bind_idx(va: usize, k: usize, a: Access) {
    SLOW_BINDS.hit();
    SLOW[k.min(31)][a as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::ownership::note_slow_bind(va, a);
}

/// The slow-form binds so far, by class, and the bytes bound in PC memory the card reads over
/// the bus (`card_reads`): "class reads r, writes w, unknown u, bound b MB, views v MB; ..."
/// (empty: none).
pub fn slow_line() -> String {
    let mut out = Vec::new();
    for (k, c) in SLOW.iter().enumerate() {
        let n: Vec<u64> = c.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let b: Vec<u64> = READ_BYTES[k].iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect();
        if n.iter().chain(&b).any(|&x| x > 0) {
            out.push(format!("{} reads {}, writes {}, unknown {}, bound {} MB, views {} MB", crate::class_name(k), n[0], n[1], n[2], b[0] >> 20, b[1] >> 20));
        }
    }
    out.join("; ")
}

/// What a sized use of a home is, for the bytes the card reads over the bus (`card_reads`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Use {
    /// Bound for the card's work as it is recorded (vertex and index buffers, root views, copies):
    /// counted at every bind.
    Bind,
    /// A view the game writes into its tables (buffer and constant views): counted at each write;
    /// a table the game writes once and reads every frame counts once.
    View,
}

/// Bytes bound in PC memory by class and use (bind, view).
static READ_BYTES: [[std::sync::atomic::AtomicU64; 2]; 32] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 32];
static UNSIZED: host::Counter = host::Counter::new("mem: card binds of PC memory with no size given (root views: bytes not counted)");

/// Bytes counted so far for class `k`: (bound, in views written).
#[cfg(test)]
pub(crate) fn read_bytes(k: usize) -> (u64, u64) {
    (READ_BYTES[k][0].load(std::sync::atomic::Ordering::Relaxed), READ_BYTES[k][1].load(std::sync::atomic::Ordering::Relaxed))
}

/// The class of PC memory at `va`, as `GpuHome::pc` holds it (1 + the region's class).
fn pc_class(va: usize) -> u8 {
    let k = crate::region_at(va).map_or(31, |r| crate::class_index(r.what).min(31));
    k as u8 + 1
}

/// The card reads `bytes` of home `h` for `use_` (the bind's declared size, never the home's
/// width: windows reach to an arena's end). Counted only when `h` is PC memory, by class, on the
/// meter (per second) and in `slow_line` (the run). An upper bound per bind, not bytes fetched;
/// reads with no bind (raw addresses in ray walks, mesh programs' buffer reads) are not here.
pub fn card_reads(h: &GpuHome, bytes: u64, use_: Use) {
    reads(h.pc, bytes, use_);
    // When `home_covering` / `region_home` already marked `[offset, offset + bytes)` under
    // `OPENED_HEAPS.read()`, skip taking the lock a second time.
    let need = bytes.min(h.contiguous);
    if h.pc != 0 && need != 0 && need > h.used_marked_bytes {
        given_in(&h.resource, h.offset, need);
    }
}

/// A sized use of `resource` from `offset`: kept in its opened heap's pages when it is one's
/// buffer (a phase's buffer starts 64 KiB further into the heap for each phase).
fn given_in(resource: &ID3D12Resource, offset: u64, bytes: u64) {
    let raw = resource.as_raw() as usize;
    let g = OPENED_HEAPS.read().unwrap();
    let Some(h) = g.as_ref() else { return };
    let Some(&(is_section, key, phase)) = h.by_res.get(&raw) else { return };
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) };
    if let Some(e) = e {
        e.used.mark(offset + ((phase as u64) << 16), bytes, Access::Read);
    }
}

fn reads(pc: u8, bytes: u64, use_: Use) {
    if pc == 0 {
        return;
    }
    if bytes == 0 {
        UNSIZED.hit();
        return;
    }
    let k = (pc - 1) as usize;
    READ_BYTES[k][use_ as usize].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    static NAMES: [[std::sync::OnceLock<&'static str>; 2]; 32] = [const { [const { std::sync::OnceLock::new() }; 2] }; 32];
    let name = NAMES[k][use_ as usize].get_or_init(|| {
        let what = if use_ == Use::Bind { "bound" } else { "in views written" };
        Box::leak(format!("mem: bytes the card reads from PC memory, {what}: {}", crate::class_name(k)).into_boxed_str())
    });
    host::meter::count(name, bytes, false);
}
static OPEN_FAILED: host::Counter = host::Counter::new("mem: PC memory refused as a Direct3D 12 heap");
static POOL_SECTION_OPENED: host::Counter = host::Counter::new("mem: opens of the streaming pool's section as a Direct3D 12 heap (slow form; 0 if its pages are to be let go once sent)");

/// Opens of the streaming pool's section as a heap so far.
#[cfg(test)]
pub(crate) fn pool_section_opens() -> u64 {
    POOL_SECTION_OPENED.get()
}

// lane H: who hears that homes changed (gfx's title-memory directory names pages from them).
static CHANGED: RwLock<Vec<fn(usize, usize)>> = RwLock::new(Vec::new());

/// Call `f(va, len)` after every change to the registered or enclosing homes over `[va, va+len)`
/// (set, replaced, cleared, given back), outside mem's locks.
pub fn on_homes_changed(f: fn(usize, usize)) {
    CHANGED.write().unwrap().push(f);
}

fn changed(ranges: &[(usize, usize)]) {
    let l = CHANGED.read().unwrap().clone();
    for f in l {
        for &(va, len) in ranges {
            f(va, len);
        }
    }
}

/// The ranges of every registered and enclosing home that is a buffer (textures have no address
/// a program reads through), for naming them ahead.
pub fn buffer_homes() -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = INNER.read().unwrap().iter().filter(|(_, e)| e.gpu != 0).map(|(&b, e)| (b, e.len)).collect();
    v.extend(OUTER.read().unwrap().iter().filter(|(_, e)| e.gpu != 0).map(|(b, e)| (*b, e.len)));
    v
}

/// Register `[va, va+len)` as living in `resource` from `offset`. Replaces the homes registered
/// with `set_home` that overlap it; enclosing homes (`set_outer_home`) stay.
pub fn set_home(va: usize, len: usize, resource: &ID3D12Resource, offset: u64) {
    if offset == 0 {
        crate::resources::homed(va, resource);
    }
    let e = Entry::new(va, len, resource, offset);
    let on_card = e.pc == 0;
    let mut gone = Vec::new();
    {
        let texture = unsafe { resource.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
        let mut t = TEXTURE_BASES.write().unwrap();
        if texture && offset == 0 {
            gone.extend(t.insert(va, Entry::new(va, len, resource, 0)).map(|x| (va, x)));
        } else {
            // A buffer (or a texture at an offset of its resource) placed over textures' bases.
            let keys: Vec<usize> = t.range(va..va.saturating_add(len)).map(|(&k, _)| k).collect();
            gone.extend(keys.into_iter().filter_map(|k| t.remove(&k).map(|x| (k, x))));
        }
    }
    {
        let mut g = INNER.write().unwrap();
        let over: Vec<usize> = g.range(..va + len).rev().take_while(|(&b, x)| b + x.len > va || b >= va).filter(|(&b, x)| b + x.len > va).map(|(&b, _)| b).collect();
        gone.extend(over.into_iter().filter_map(|b| g.remove(&b).map(|x| (b, x))));
        gone.extend(g.insert(va, e).map(|x| (va, x)));
    }
    // (the replaced homes' ranges too: their pages past this one's lose their home)
    let mut ranges: Vec<(usize, usize)> = gone.iter().map(|(b, x)| (*b, x.len)).collect();
    drop(gone); // outside the lock: a dropped home's resource goes to gfx's deferred release
    crate::ownership::note_home_set(va, len, on_card);
    ranges.push((va, len));
    changed(&ranges);
}

/// Register an enclosing home: `[va, va+len)` lives in `resource` from `offset` wherever no home
/// of `set_home` covers the address (one buffer over a whole window, the pool's heaps). Replaces
/// enclosing homes it overlaps; homes inside it stay and win.
pub fn set_outer_home(va: usize, len: usize, resource: &ID3D12Resource, offset: u64) {
    set_outer(va, Entry::new(va, len, resource, offset));
}

/// `set_outer_home`, with `filled(address)` saying whether that address's bytes are there
/// yet: every lookup into it that finds them missing is counted (it reads zeros).
pub fn set_outer_home_filled(va: usize, len: usize, resource: &ID3D12Resource, offset: u64, filled: fn(u64) -> bool) {
    set_outer(va, Entry { filled: Some(filled), ..Entry::on_card(len, resource, offset) });
}

/// Diag: whether the address in an outer home with a filled check (the streaming window) has card
/// memory behind it now (None: not in such a home).
pub fn outer_filled(game: u64) -> Option<bool> {
    let va = game as usize;
    OUTER.read().unwrap().iter().find(|(b, e)| va >= *b && va < *b + e.len).and_then(|(_, e)| e.filled.map(|f| f(game)))
}

/// Enclosing homes that overlap one another, set together (stream's window parts, lane E: each
/// part also maps the next part's first bytes, so a buffer across a part boundary still has one
/// home covering it, `home_covering`). Earlier homes they overlap are dropped; these keep each
/// other. A lookup at an address in two takes the first listed.
pub fn set_outer_homes_filled(parts: &[(usize, usize, ID3D12Resource)], filled: fn(u64) -> bool) {
    let gone: Vec<(usize, Entry)> = {
        let mut g = OUTER.write().unwrap();
        let (keep, gone) = std::mem::take(&mut *g).into_iter().partition(|(b, x)| parts.iter().all(|(va, len, _)| b + x.len <= *va || *b >= va + len));
        *g = keep;
        g.extend(parts.iter().map(|(va, len, r)| (*va, Entry { filled: Some(filled), ..Entry::on_card(*len, r, 0) })));
        gone
    };
    let mut ranges: Vec<(usize, usize)> = gone.iter().map(|(b, e)| (*b, e.len)).collect();
    drop(gone);
    for &(va, len, _) in parts {
        crate::ownership::note_home_set(va, len, true);
    }
    ranges.extend(parts.iter().map(|(va, len, _)| (*va, *len)));
    changed(&ranges);
}

fn set_outer(va: usize, e: Entry) {
    let len = e.len;
    let on_card = e.pc == 0;
    let gone: Vec<(usize, Entry)> = {
        let mut g = OUTER.write().unwrap();
        let (keep, gone) = std::mem::take(&mut *g).into_iter().partition(|(b, x)| b + x.len <= va || *b >= va + len);
        *g = keep;
        g.push((va, e));
        gone
    };
    let mut ranges: Vec<(usize, usize)> = gone.iter().map(|(b, e)| (*b, e.len)).collect();
    drop(gone);
    crate::ownership::note_home_set(va, len, on_card);
    ranges.push((va, len));
    changed(&ranges);
}

/// Forget the homes of `set_home` starting inside `[va, va+len)` (an unmap, a release).
/// Enclosing homes stay: a resource released at a window's first page must not take the
/// window's home with it (`clear_outer_home` removes one).
pub fn clear_home(va: usize, len: usize) {
    let gone: Vec<(usize, Entry)> = {
        let mut g = INNER.write().unwrap();
        let keys: Vec<usize> = g.range(va..va.saturating_add(len)).map(|(&b, _)| b).collect();
        let mut gone: Vec<(usize, Entry)> = keys.into_iter().filter_map(|b| g.remove(&b).map(|e| (b, e))).collect();
        // Only the texture released at `va`: the textures whose bases its range runs over stay.
        gone.extend(TEXTURE_BASES.write().unwrap().remove(&va).map(|e| (va, e)));
        gone
    };
    let ranges: Vec<(usize, usize)> = gone.iter().map(|(b, e)| (*b, e.len)).collect();
    drop(gone);
    changed(&ranges);
}

/// Forget the enclosing home that starts at `va`.
pub fn clear_outer_home(va: usize) {
    let gone: Vec<(usize, Entry)> = {
        let mut g = OUTER.write().unwrap();
        let (keep, gone) = std::mem::take(&mut *g).into_iter().partition(|(b, _)| *b != va);
        *g = keep;
        gone
    };
    let ranges: Vec<(usize, usize)> = gone.iter().map(|(b, e)| (*b, e.len)).collect();
    drop(gone);
    changed(&ranges);
}

/// The game gave `[va, va+len)` back to Windows: every home over it goes (registered homes that
/// overlap it, enclosing homes that start in it), and the heaps opened over commits that start in
/// it (their card buffers go to gfx's deferred release, outside the locks).
pub(crate) fn forget_range(va: usize, len: usize) -> usize {
    let end = va.saturating_add(len);
    let inner: Vec<(usize, Entry)> = {
        let mut g = INNER.write().unwrap();
        let keys: Vec<usize> = g.range(..end).filter(|(&b, e)| b + e.len > va).map(|(&b, _)| b).collect();
        let mut gone: Vec<(usize, Entry)> = keys.into_iter().filter_map(|b| g.remove(&b).map(|e| (b, e))).collect();
        let mut t = TEXTURE_BASES.write().unwrap();
        let tk: Vec<usize> = t.range(va..end).map(|(&k, _)| k).collect();
        gone.extend(tk.into_iter().filter_map(|k| t.remove(&k).map(|e| (k, e))));
        gone
    };
    let outer: Vec<(usize, Entry)> = {
        let mut g = OUTER.write().unwrap();
        let (gone, keep) = std::mem::take(&mut *g).into_iter().partition(|(b, _)| *b >= va && *b < end);
        *g = keep;
        gone
    };
    let opened: Vec<OpenedHeap> = {
        let mut g = OPENED_HEAPS.write().unwrap();
        match g.as_mut() {
            Some(h) => {
                let keys: Vec<usize> = h.regions.keys().copied().filter(|&b| b >= va && b < end).collect();
                keys.into_iter()
                    .filter_map(|b| {
                        let e = h.regions.remove(&b)?;
                        for p in e.phases.iter().flatten() {
                            h.by_res.remove(&(p.0.0.as_raw() as usize));
                        }
                        Some(e)
                    })
                    .collect()
            }
            None => Vec::new(),
        }
    };
    let n = inner.len() + outer.len() + opened.len();
    let ranges: Vec<(usize, usize)> = inner.iter().chain(outer.iter()).map(|(b, e)| (*b, e.len)).collect();
    drop((inner, outer, opened));
    changed(&ranges);
    n
}

/// Whether any home lies over `[va, va+len)`.
pub(crate) fn any_over(va: usize, len: usize) -> bool {
    let end = va.saturating_add(len);
    INNER.read().unwrap().range(..end).any(|(&b, e)| b + e.len > va) || OUTER.read().unwrap().iter().any(|(b, e)| *b < end && b + e.len > va)
}

/// Forget the registered home that starts exactly at `va`.
pub(crate) fn clear_home_at(va: usize) {
    let gone = INNER.write().unwrap().remove(&va);
    let range = gone.as_ref().map(|e| (va, e.len));
    drop(gone);
    changed(range.as_slice());
}

/// The home of game GPU address `game`, or `None` (counted).
pub fn home(game: u64) -> Option<GpuHome> {
    home_for(game, Access::Unknown)
}

/// Read-only lookup among already-registered and enclosing homes (`TEXTURE_BASES`, `INNER`,
/// `OUTER`): never opens PC memory as a heap (`region_home`) and never counts a slow bind.
pub fn registered_home(game: u64) -> Option<GpuHome> {
    let va = game as usize;
    if let Some(e) = TEXTURE_BASES.read().unwrap().get(&va) {
        return Some(e.at(va, va));
    }
    if let Some((&b, e)) = INNER.read().unwrap().range(..=va).next_back() {
        if va < b + e.len {
            return Some(e.at(b, va));
        }
    }
    OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va < b + e.len)
        .map(|(b, e)| e.at(*b, va))
}

/// The home of game GPU address `game` for a bind of the given access. A home in PC memory is the
/// slow form: every such bind is counted by class and access (`slow_line`), so a run proves zero.
pub fn home_for(game: u64, access: Access) -> Option<GpuHome> {
    let va = game as usize;
    let found = find(va, access);
    if found.is_none() {
        if crate::region_at(va).is_some_and(|r| crate::resources::card_only(r.what)) {
            BEFORE_CARD.hit();
        } else {
            NO_HOME.hit();
        }
    }
    found
}

/// Whether `resource` is currently registered as the exact texture home at `game`
/// (read-only: never opens PC memory or counts a bind).
pub fn has_texture_home(game: u64, resource: &ID3D12Resource) -> bool {
    TEXTURE_BASES.read().unwrap().get(&(game as usize)).is_some_and(|e| e.res.0.as_raw() == resource.as_raw())
}

/// Whether ANY texture home (ours or another crate's, e.g. `gfx`'s render target / composite) is
/// currently registered at exact base `game` (read-only: never opens PC memory or counts a bind).
pub fn has_any_texture_home(game: u64) -> bool {
    TEXTURE_BASES.read().unwrap().contains_key(&(game as usize))
}

/// Check every 64 KiB window tile covered by `[va, va + len)` against an enclosing home's
/// `filled` predicate, calling `unfilled` for each missing tile so `stream` fills all tiles of
/// a multi-tile buffer bind (not just tile 0). Called outside `OUTER`'s lock.
fn check_filled(filled: Option<fn(u64) -> bool>, base: usize, entry_len: usize, va: usize, len: u64) {
    let Some(f) = filled else { return };
    const TILE: u64 = 64 << 10;
    let start = va as u64;
    let end = start.saturating_add(len.max(1)).min((base + entry_len) as u64);
    let mut at = start;
    while at < end {
        if !f(at) {
            unfilled(at as usize);
        }
        let next = (at & !(TILE - 1)).saturating_add(TILE);
        if next <= at {
            break;
        }
        at = next;
    }
}

/// The draw path's lookup (vertex and index buffers, root views): the card address of game
/// address `game` and the bytes contiguous from it, with no resource taken and no call into
/// Direct3D 12 for a registered home (its address is kept at registration). The slow form (PC
/// memory opened for the card) goes through `home_for`, counted there. A texture's home is no
/// buffer's (as `covering`): a buffer view the game places inside one reads the memory under it,
/// never card address 0 (errors 725 and 726: IASetIndexBuffer and IASetVertexBuffers given a
/// zero address with a size).
pub fn gpu_at(game: u64, access: Access, bytes: u64) -> Option<(u64, u64)> {
    let va = game as usize;
    let mut texture = false;
    if let Some((&b, e)) = INNER.read().unwrap().range(..=va).next_back() {
        if va < b + e.len {
            if e.gpu != 0 {
                return Some(e.gpu_at(b, va, bytes));
            }
            texture = true;
        }
    }
    let outer = OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va < b + e.len)
        .map(|(b, e)| (*b, e.len, e.filled, (e.gpu != 0).then(|| e.gpu_at(*b, va, bytes))));
    if let Some((b, elen, filled, hit)) = outer {
        check_filled(filled, b, elen, va, bytes);
        if let Some(addr) = hit {
            return Some(addr);
        }
        texture = true;
    }
    if let Some((gpu, contiguous, pc)) = region_gpu_at(va, access, texture, bytes) {
        if pc != 0 && access == Access::Write {
            crate::note_gpu_write(game, bytes, 4);
        }
        reads(pc, bytes, Use::Bind);
        return Some((gpu, contiguous));
    }
    let h = if texture {
        TEXTURE_UNDER_BUFFER.hit();
        region_home(va, access, bytes)
    } else {
        home_for(game, access)
    };
    h.filter(GpuHome::is_buffer).map(|h| {
        if h.pc != 0 && access == Access::Write {
            crate::note_gpu_write(game, bytes, 4);
        }
        card_reads(&h, bytes, Use::Bind);
        (h.gpu, h.contiguous)
    })
}

/// Fast path for `gpu_at` into an already-opened PC-memory region or section (graphics heap,
/// write-only pool, coherent pool): returns `(gpu_va, contiguous, pc)` without locking `DEVICE`,
/// calling COM `QueryInterface`, or cloning/dropping `ID3D12Resource`.
#[inline]
fn region_gpu_at(va: usize, access: Access, texture: bool, bytes: u64) -> Option<(u64, u64, u8)> {
    let (base, size, home, class_idx, card_only) = crate::region_meta_at(va)?;
    if card_only || !crate::card::has_device() {
        return None;
    }
    let (gpu_base, off, contiguous) = match home {
        Home::Plain | Home::WriteOnlyPool => {
            let (off, left) = ((va - base) as u64, (base + size - va) as u64);
            (opened_gpu_fast(false, base, (off, bytes.min(left), access))?, off, left)
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            (opened_gpu_fast(true, sec, (off, bytes.min(left as u64), access))?, off, left as u64)
        }
    };
    if gpu_base == 0 {
        return None;
    }
    if texture {
        TEXTURE_UNDER_BUFFER.hit();
    }
    slow_bind_idx(va, class_idx as usize, access);
    Some((gpu_base + off, contiguous, class_idx + 1))
}

/// The home a buffer at game address `game` lives in, as a resource (`home_parts`' lookup, part by
/// part): the innermost home when it is a buffer's, else an enclosing buffer home, else, under a
/// texture's home, the region's own memory up to that texture's end (a texture's home is no
/// buffer's: the bytes under it, as `gpu_at` answers). None where no buffer holds those bytes (a
/// card-only commit under a texture: its only home is the texture).
pub fn buffer_home(game: u64, access: Access) -> Option<GpuHome> {
    let va = game as usize;
    let inner = INNER.read().unwrap().range(..=va).next_back().filter(|(b, e)| va < *b + e.len).map(|(&b, e)| (e.at(b, va), b + e.len));
    if let Some((h, _)) = inner.as_ref().filter(|(h, _)| h.is_buffer()) {
        return Some(h.clone());
    }
    let outer = OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va < b + e.len)
        .and_then(|(b, e)| {
            let h = e.at(*b, va);
            h.is_buffer().then_some((*b, e.len, e.filled, h))
        });
    if let Some((b, elen, filled, h)) = outer {
        check_filled(filled, b, elen, va, 1);
        return Some(h);
    }
    match inner {
        Some((_, end)) => {
            TEXTURE_UNDER_BUFFER.hit();
            region_home(va, access, 0).filter(GpuHome::is_buffer).map(|h| GpuHome { contiguous: h.contiguous.min((end - va) as u64), ..h })
        }
        None => home_for(game, access).filter(GpuHome::is_buffer),
    }
}

/// The real GPU address the card reads game GPU address `game` at (the shape `rt` asks for).
pub fn gpu_address(game: u64) -> Option<u64> {
    home(game).map(|h| h.gpu)
}

fn find(va: usize, access: Access) -> Option<GpuHome> {
    if let Some(e) = TEXTURE_BASES.read().unwrap().get(&va) {
        return Some(e.at(va, va));
    }
    if let Some((&b, e)) = INNER.read().unwrap().range(..=va).next_back() {
        if va < b + e.len {
            return Some(e.at(b, va));
        }
    }
    let outer = OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va < b + e.len)
        .map(|(b, e)| (*b, e.len, e.filled, e.at(*b, va)));
    if let Some((b, elen, filled, h)) = outer {
        check_filled(filled, b, elen, va, 1);
        return Some(h);
    }
    region_home(va, access, 0)
}

/// The slow form's home of `va`: its region's PC memory opened as a heap.
/// Hot path uses read-only `RwLock` lookups (`REGIONS_META`, `VIEWS_CACHE`, `OPENED_HEAPS`) and
/// cached GPU VAs, taking neither `mem::STATE`, `DEVICE`, COM `QueryInterface`, nor any write
/// lock once the heap has been opened.
///
/// `bytes` is the size the use states (0: none): the opened heap keeps which of its pages the card
/// is given (`opened`).
fn region_home(va: usize, access: Access, bytes: u64) -> Option<GpuHome> {
    let (base, size, home, class_idx, card_only) = crate::region_meta_at(va)?;
    // A commit only the card uses: its home is the card resource made over it, none before.
    if card_only {
        return None;
    }
    if !crate::card::has_device() {
        NO_DEVICE.hit();
        return None;
    }
    slow_bind_idx(va, class_idx as usize, access);
    if access == Access::Write {
        crate::note_gpu_write(va as u64, 0, 4);
    }
    let pc = class_idx + 1;
    match home {
        Home::Plain | Home::WriteOnlyPool => {
            let off = (va - base) as u64;
            let contiguous = (base + size - va) as u64;
            let marked = bytes.min(contiguous);
            let given = Some((off, marked, access));
            let (r, gpu) = opened_fast(false, base, given).or_else(|| {
                let dev = crate::card::device()?;
                let made = if let Some(sec_h) = crate::bufguard::section_for(base) {
                    opened(false, base, || open_section(&dev, windows::Win32::Foundation::HANDLE(sec_h as _)), size as u64, &dev, "from a guarded section's view", base)
                } else {
                    opened(false, base, || unsafe { dev.OpenExistingHeapFromAddress::<ID3D12Heap>(base as _) }.map(|h| (h, 0)), size as u64, &dev, "from address", base)
                };
                made.and_then(|_| opened_fast(false, base, given))
            })?;
            Some(GpuHome {
                resource: r,
                offset: off,
                gpu: if gpu != 0 { gpu + off } else { 0 },
                contiguous,
                pc,
                used_marked_bytes: if access == Access::Unknown { 0 } else { marked },
            })
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            let contiguous = left as u64;
            let marked = bytes.min(contiguous);
            let given = Some((off, marked, access));
            let (r, gpu) = opened_fast(true, sec, given).or_else(|| {
                let dev = crate::card::device()?;
                let (handle, pages) = {
                    let s = crate::state();
                    (s.pages.section_handle(sec)?, s.pages.section_pages(sec)?)
                };
                let out = opened(true, sec, || open_section(&dev, handle), pages * crate::PAGE as u64, &dev, "from a section's view", va);
                if out.is_some() {
                    crate::ownership::note_opened_region(base, size);
                }
                out.and_then(|_| opened_fast(true, sec, given))
            })?;
            Some(GpuHome {
                resource: r,
                offset: off,
                gpu: if gpu != 0 { gpu + off } else { 0 },
                contiguous,
                pc,
                used_marked_bytes: if access == Access::Unknown { 0 } else { marked },
            })
        }
    }
}

static TEXTURE_UNDER_BUFFER: host::Counter = host::Counter::new("mem: buffers asked at an address inside a texture's home (answered with the memory under it, not the texture)");
static COVERING_OVER_INNER: host::Counter = host::Counter::new("mem: homes covering a whole range past the inner home at its start (the region's or an enclosing one; console practice: a small resource inside a bigger buffer)");

/// Whether the PC memory region or physical-page section backing `va` has already been opened
/// for the card via `OpenExistingHeapFromAddress` / `OpenExistingHeapFromFileMapping`.
pub(crate) fn is_opened(va: usize) -> bool {
    let Some(region) = crate::region_at(va) else { return false };
    match region.home {
        Home::Plain | Home::WriteOnlyPool => opened_fast(false, region.base, None).is_some(),
        Home::Placeholder | Home::Part => crate::pages::view_at_cached(va).is_some_and(|(sec, _, _)| opened_fast(true, sec, None).is_some()),
    }
}

/// The home holding all of `[game, game+len)` as one buffer: the innermost home at `game` when its
/// contiguous run covers `len`, else an enclosing home covering the range, else the region's own
/// heap when it does. A buffer the game places over a range with a smaller resource's home at its
/// start (one allocation on the console) is one real resource this way, not parts. One lock at a
/// time (INNER, then OUTER, then the state's in `region_home`).
/// Whether any registered home lies in `[va, va+len)`.
pub(crate) fn any_inner(va: usize, len: usize) -> bool {
    INNER.read().unwrap().range(..va + len).next_back().is_some_and(|(&b, e)| b + e.len > va)
}

pub fn home_covering(game: u64, len: u64, access: Access) -> Option<GpuHome> {
    covering(game, len, Some(access))
}

/// `home_covering` among the registered and enclosing homes only: no PC memory is opened for the
/// card (the slow form), nothing counted as a bind (lane H: naming pages ahead).
pub fn registered_covering(game: u64, len: u64) -> Option<GpuHome> {
    covering(game, len, None)
}

fn covering(game: u64, len: u64, access: Option<Access>) -> Option<GpuHome> {
    let va = game as usize;
    let inner = INNER.read().unwrap().range(..=va).next_back().filter(|(b, e)| va < *b + e.len).map(|(&b, e)| e.at(b, va));
    if let Some(h) = &inner {
        // A texture's home is no buffer's: a buffer the game places in the rest of a texture's
        // allocation (gate4g: 0xd600 into a 128x72 R32 texture's home) is the memory under it.
        if !h.is_buffer() {
            if access.is_some() {
                TEXTURE_UNDER_BUFFER.hit();
            }
        } else if h.contiguous >= len {
            return inner;
        }
    }
    let outer = OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va as u64 + len <= (b + e.len) as u64)
        .and_then(|(b, e)| {
            let h = e.at(*b, va);
            h.is_buffer().then_some((*b, e.len, e.filled, h))
        });
    let outer = outer.map(|(b, elen, filled, h)| {
        if access.is_some() {
            check_filled(filled, b, elen, va, len);
        }
        h
    });
    let found = outer.or_else(|| access.and_then(|a| region_home(va, a, len)).filter(|h| h.contiguous >= len));
    if access == Some(Access::Write) && found.as_ref().is_some_and(|h| h.pc != 0) {
        crate::note_gpu_write(game, len, 4);
    }
    if found.is_some() && inner.is_some() && access.is_some() {
        COVERING_OVER_INNER.hit();
    }
    found
}

/// Homes made over `[va, va+len)`: registered ones overlapping it, and sections opened for the
/// card that show there. A move onto the card checks this is 0 (they would go stale).
pub(crate) fn homes_over(va: usize, len: usize) -> usize {
    let set = INNER.read().unwrap().iter().filter(|(&b, e)| b < va + len && b + e.len > va).count() + OUTER.read().unwrap().iter().filter(|(b, e)| *b < va + len && b + e.len > va).count();
    let opened: Vec<usize> = OPENED_HEAPS.read().unwrap().as_ref().map(|h| h.sections.keys().copied().collect()).unwrap_or_default();
    let s = crate::state();
    let secs = s.pages.views_in(va, va + len).iter().filter(|(v, _)| s.pages.view_at(*v).is_some_and(|(sec, ..)| opened.contains(&sec))).count();
    set + secs
}

/// (lane I2) Bytes of PC memory opened as heaps for the card now (each heap counted once
/// regardless of placed phase aliases): mem's part of the card's shared segment.
pub(crate) fn opened_bytes() -> u64 {
    let g = OPENED_HEAPS.read().unwrap();
    g.as_ref().map_or(0, |h| h.regions.values().chain(h.sections.values()).map(|r| r.size).sum())
}

/// Look up an already-opened heap covering `game` using a 64 KiB-shifted placed buffer alias
/// (`+64 KiB` or `+128 KiB`) so that `home.offset % elem == 0`. Used when a typed/structured view
/// with a non-power-of-two element size (such as 12-byte `R32G32B32_FLOAT`) starts at a byte
/// offset not divisible by `elem` from heap byte 0.
pub fn aligned_home(game: u64, elem: u64) -> Option<GpuHome> {
    const STEP: u64 = 64 << 10;
    if elem <= 1 {
        return None;
    }
    let va = game as usize;
    let (base, size, home, class_idx, card_only) = crate::region_meta_at(va)?;
    if card_only || !crate::card::has_device() {
        return None;
    }
    let pc = class_idx + 1;
    let (is_section, key, base_off, contiguous) = match home {
        Home::Plain | Home::WriteOnlyPool => (false, base, (va - base) as u64, (base + size - va) as u64),
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            (true, sec, off, left as u64)
        }
    };
    let phase = (1..=2usize).find(|&k| {
        let shift = k as u64 * STEP;
        base_off >= shift && (base_off - shift) % elem == 0
    })?;
    let shift = phase as u64 * STEP;
    // Fast read-only path once this phase alias already exists (no DEVICE lock / QI).
    if let Some((r, gpu)) = {
        let g = OPENED_HEAPS.read().unwrap();
        g.as_ref().and_then(|h| {
            let entry = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
            entry.used.mark(base_off, 0, Access::Read);
            (entry.size > shift).then(|| entry.phases[phase].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu))).flatten()
        })
    } {
        let off = base_off - shift;
        return Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc, used_marked_bytes: 0 });
    }
    let dev = crate::card::device()?;
    let mut g = OPENED_HEAPS.write().unwrap();
    let h = g.as_mut()?;
    let mut new_raw: Option<usize> = None;
    let (r, gpu) = {
        let entry = if is_section { h.sections.get_mut(&key) } else { h.regions.get_mut(&key) }?;
        if entry.size <= shift {
            return None;
        }
        if entry.phases[phase].is_none() {
            let r = buffer_over_at(&dev, &entry.heap, shift, entry.size - shift).ok()?;
            let gpu = unsafe { r.GetGPUVirtualAddress() };
            new_raw = Some(r.as_raw() as usize);
            entry.phases[phase] = Some((Res(r), gpu));
        }
        entry.phases[phase].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu))?
    };
    if let Some(raw) = new_raw {
        h.by_res.insert(raw, (is_section, key, phase as u8));
    }
    let off = base_off - shift;
    Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc, used_marked_bytes: 0 })
}

/// Read-only fast path for an already-opened heap's phase-0 buffer and cached GPU VA. `given`
/// is the use the card makes of it (heap offset, bytes or 0 for no size, access), kept in the
/// heap's pages; None for a question that gives the card nothing.
#[inline]
fn opened_fast(is_section: bool, key: usize, given: Option<(u64, u64, Access)>) -> Option<(ID3D12Resource, u64)> {
    let g = OPENED_HEAPS.read().unwrap();
    let h = g.as_ref()?;
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
    if let Some((off, bytes, access)) = given {
        e.used.mark(off, bytes, access);
    }
    e.phases[0].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu))
}

/// Read-only fast path returning only the cached GPU VA of an already-opened heap (no COM AddRef/Release).
#[inline]
fn opened_gpu_fast(is_section: bool, key: usize, given: (u64, u64, Access)) -> Option<u64> {
    let g = OPENED_HEAPS.read().unwrap();
    let h = g.as_ref()?;
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
    e.used.mark(given.0, given.1, given.2);
    e.phases[0].as_ref().map(|(_, gpu)| *gpu)
}

/// One opened heap, for the report of what the card is given of it (`opened::report`).
pub(crate) struct OpenedSnap {
    /// A section's (`key` its id) or a region's (`key` its base).
    pub is_section: bool,
    pub key: usize,
    /// Our own view it was opened at (0: opened at the game's address).
    pub view: usize,
    pub used: crate::opened::Snap,
}

/// Every opened heap with its pages' bits; `take_recent` starts their recent sets again.
pub(crate) fn opened_snapshot(take_recent: bool) -> Vec<OpenedSnap> {
    let g = OPENED_HEAPS.read().unwrap();
    let Some(h) = g.as_ref() else { return Vec::new() };
    let of = |is_section: bool, (key, e): (&usize, &OpenedHeap)| OpenedSnap { is_section, key: *key, view: e.view, used: e.used.snap(take_recent) };
    h.regions.iter().map(|x| of(false, x)).chain(h.sections.iter().map(|x| of(true, x))).collect()
}

/// Our own views that sections are opened at for the card: (address, bytes).
pub(crate) fn opened_views() -> Vec<(usize, usize)> {
    let g = OPENED_HEAPS.read().unwrap();
    g.as_ref().map_or(Vec::new(), |h| h.regions.values().chain(h.sections.values()).filter(|e| e.view != 0).map(|e| (e.view, e.size as usize)).collect())
}

/// The buffer and cached GPU VA over an opened heap, opening it at the first ask.
fn opened(
    is_section: bool,
    key: usize,
    open: impl FnOnce() -> windows::core::Result<(ID3D12Heap, usize)>,
    size: u64,
    dev: &ID3D12Device3,
    source: &str,
    va: usize,
) -> Option<(ID3D12Resource, u64)> {
    unmap_retired();
    let mut g = OPENED_HEAPS.write().unwrap();
    let h = g.get_or_insert_with(Default::default);
    let m = if is_section { &mut h.sections } else { &mut h.regions };
    if let Some(e) = m.get(&key) {
        return e.phases[0].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu));
    }
    let made = open().and_then(|(heap, view)| match buffer_over_at(dev, &heap, 0, size) {
        Ok(r) => {
            let gpu = unsafe { r.GetGPUVirtualAddress() };
            Ok((heap, view, r, gpu))
        }
        Err(e) => {
            // The heap goes first (here), then its view.
            drop(heap);
            if view != 0 {
                VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).push(view);
            }
            Err(e)
        }
    });
    match made {
        Ok((heap, view, r, gpu)) => {
            OPENED.hit();
            host::log!("mem: opened heap {:p} {source} at VA {va:#x}, {} MB ({size} bytes)", heap.as_raw(), size >> 20);
            // The streaming pool's own section opened whole: its every page is then charged to the
            // card's shared segment, and a page of it can no longer be let go.
            if is_section && crate::streaming::is_pool_section(key) && POOL_SECTION_OPENED.hit() <= 4 {
                host::log!("mem: the streaming pool's section ({} MiB) opened as a Direct3D 12 heap for the card (slow form), from {}", size >> 20, host::callers(4));
            }
            let raw = r.as_raw() as usize;
            let m = if is_section { &mut h.sections } else { &mut h.regions };
            m.insert(key, OpenedHeap { heap, size, phases: [Some((Res(r.clone()), gpu)), None, None], view, used: crate::opened::Used::new(size) });
            h.by_res.insert(raw, (is_section, key, 0));
            drop(g);
            if !is_section {
                crate::ownership::note_opened_region(key, size as usize);
            }
            Some((r, gpu))
        }
        Err(e) => {
            if OPEN_FAILED.hit() <= 16 {
                host::log!("mem: {} MiB of PC memory refused as a Direct3D 12 heap: {e}", size >> 20);
            }
            None
        }
    }
}

fn buffer_over_at(dev: &ID3D12Device3, heap: &ID3D12Heap, heap_offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // A heap opened over PC memory is a cross-adapter heap; the card also writes some of it.
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.cast::<ID3D12Device>()?.CreatePlacedResource(heap, heap_offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)? };
    Ok(r.unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(dev: &ID3D12Device, len: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    }

    /// An enclosing home and a home inside it: the inner one wins where it lies and erases
    /// nothing; the card address is the resource's plus the offset; clearing the inner one leaves
    /// the outer one answering.
    #[test]
    fn homes_nest_and_resolve_by_arithmetic() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true);
        let (outer, inner) = (buffer(&dev, 1 << 20), buffer(&dev, 1 << 16));
        let a = 0x7ff0_0000_0000usize; // an address no other test uses
        set_outer_home(a, 1 << 20, &outer, 0);
        set_home(a + 0x1000, 1 << 16, &inner, 0x10);
        let at = |va: usize| home(va as u64).map(|h| (h.resource == inner, h.offset, h.gpu, h.contiguous));
        let (og, ig) = unsafe { (outer.GetGPUVirtualAddress(), inner.GetGPUVirtualAddress()) };
        assert_eq!(at(a + 0x1008), Some((true, 0x18, ig + 0x18, (1 << 16) - 8)));
        assert_eq!(at(a + 0x20000), Some((false, 0x20000, og + 0x20000, (1 << 20) - 0x20000)));
        // A second inner home overlapping the first replaces it; the outer one stays.
        set_home(a + 0x8000, 1 << 16, &inner, 0);
        assert_eq!(at(a + 0x1008).map(|x| x.0), Some(false), "the first inner home went; the outer one answers");
        clear_home(a + 0x8000, 1);
        assert_eq!(at(a + 0x8000).map(|x| x.0), Some(false));
        clear_home(a, 1);
        assert_eq!(at(a + 0x8000).map(|x| x.0), Some(false), "clearing at the window's first page leaves its home");
        // A window that says which bytes are there: lookups over missing ones are counted.
        fn filled(addr: u64) -> bool {
            addr < 0x7ff0_0000_0000 + 0x10000
        }
        set_outer_home_filled(a, 1 << 20, &outer, 0, filled);
        let before = UNFILLED.get();
        at(a + 0x100);
        assert_eq!(UNFILLED.get(), before, "filled bytes are not counted");
        at(a + 0x20000);
        assert_eq!(UNFILLED.get(), before + 1);
        clear_outer_home(a);
        assert!(OUTER.read().unwrap().iter().all(|(b, _)| *b != a));
    }

    fn texture(dev: &ID3D12Device, w: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: w as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    }

    /// Textures packed as the game packs partially resident ones (lanes1: bases at +0, +32 KiB and
    /// +48 KiB, each texture's range running over the next bases): each base answers with its own
    /// texture, whichever was made last; releasing one leaves the others; a buffer placed over
    /// them, or an unmap, takes them.
    #[test]
    fn overlapping_textures_keep_their_own_bases() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true);
        let (t1, t2, t3, buf) = (texture(&dev, 16), texture(&dev, 8), texture(&dev, 32), buffer(&dev, 1 << 20));
        let a = 0x7ff1_0000_0000usize; // an address no other test uses
        set_home(a, 0x17000, &t1, 0);
        set_home(a + 0x8000, 0xb000, &t2, 0);
        set_home(a + 0xc000, 0xab000, &t3, 0);
        let at = |va: usize| home(va as u64).map(|h| (h.resource, h.offset));
        assert_eq!(at(a), Some((t1.clone(), 0)), "the first texture's base, though the later ones took its range");
        assert_eq!(at(a + 0x8000), Some((t2.clone(), 0)));
        assert_eq!(at(a + 0xc000), Some((t3.clone(), 0)));
        assert_eq!(at(a + 0xd000), Some((t3.clone(), 0x1000)), "inside a range: the one home INNER keeps there");
        clear_home(a, 0x17000);
        assert_eq!(at(a + 0x8000), Some((t2.clone(), 0)), "releasing the first leaves the bases its range runs over");
        assert!(at(a).map_or(true, |x| x.0 != t1), "the released one answers no more");
        set_home(a + 0x4000, 0x10000, &buf, 0);
        assert_eq!(at(a + 0x8000).map(|x| x.0 == buf), Some(true), "a buffer placed over a texture's base takes it");
        assert_eq!(at(a + 0xc000).map(|x| x.0 == buf), Some(true), "every base inside it");
        forget_range(a, 1 << 20);
        assert!(TEXTURE_BASES.read().unwrap().range(a..a + (1 << 20)).next().is_none(), "an unmap takes every base in it");
    }

    /// Multi-tile buffer lookups into a streaming window (`home_covering`, `gpu_at`, `buffer_home`)
    /// check every 64 KiB tile of the span against `filled`, while `registered_covering` does not;
    /// and `has_texture_home` tracks exact `TEXTURE_BASES` registration.
    #[test]
    fn multi_tile_outer_checks_every_tile_and_tracks_texture_home() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true);
        let (outer, tex, buf) = (buffer(&dev, 4 << 16), texture(&dev, 16), buffer(&dev, 1 << 16));
        let a = 0x7ff2_0000_0000usize;
        fn filled_tile0_only(addr: u64) -> bool {
            addr < 0x7ff2_0000_0000 + 0x10000
        }
        set_outer_home_filled(a, 4 << 16, &outer, 0, filled_tile0_only);

        // `registered_covering` never triggers `filled` / `UNFILLED`.
        let before = UNFILLED.get();
        assert!(registered_covering(a as u64, 3 << 16).is_some());
        assert_eq!(UNFILLED.get(), before);

        // `home_covering` across tiles 0, 1, 2 checks all 3 tiles (2 unfilled).
        assert!(home_covering(a as u64, 3 << 16, Access::Read).is_some());
        assert_eq!(UNFILLED.get(), before + 2);

        // `gpu_at` across tiles 0, 1, 2 checks all 3 tiles (2 more unfilled).
        assert!(gpu_at(a as u64, Access::Read, 3 << 16).is_some());
        assert_eq!(UNFILLED.get(), before + 4);

        // `buffer_home` on unfilled tile 1 checks `filled` (1 more unfilled).
        assert!(buffer_home((a + 0x10000) as u64, Access::Read).is_some());
        assert_eq!(UNFILLED.get(), before + 5);

        // `has_texture_home` reflects `TEXTURE_BASES` across set, clear, and buffer overwrite.
        set_home(a + 0x10000, 0x10000, &tex, 0);
        assert!(has_texture_home((a + 0x10000) as u64, &tex));
        clear_home(a + 0x10000, 0x10000);
        assert!(!has_texture_home((a + 0x10000) as u64, &tex));
        set_home(a + 0x10000, 0x10000, &tex, 0);
        assert!(has_texture_home((a + 0x10000) as u64, &tex));
        set_home(a + 0x10000, 0x10000, &buf, 0);
        assert!(!has_texture_home((a + 0x10000) as u64, &tex));

        clear_home(a + 0x10000, 0x10000);
        clear_outer_home(a);
    }

    /// A section opened for the card is opened at a view of our own, not by its handle (which
    /// leaves the section's commit charged after the process): the view shows the section's bytes,
    /// the game's view of it can still be protected, and our view goes once the heap has.
    #[test]
    fn a_section_is_opened_for_the_card_at_a_view_of_our_own() {
        use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Memory::*;
        for warp in [true, false] {
            if !warp && std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
                continue;
            }
            let dev: ID3D12Device3 = unsafe {
                let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
                let a: IDXGIAdapter = if warp { f.EnumWarpAdapter().unwrap() } else { f.EnumAdapters(0).unwrap() };
                let mut d: Option<ID3D12Device3> = None;
                D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
                d.unwrap()
            };
            let len = 4usize << 16;
            let h = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE | SEC_COMMIT, 0, len as u32, None) }.unwrap();
            let game = unsafe { MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, len) }.Value as usize;
            assert_ne!(game, 0);
            unsafe { *(game as *mut u64) = 0x5151 };
            let before = SECTION_VIEWS.get();
            let (heap, view) = open_section(&dev, h).expect("the section as a heap");
            assert!(view != 0 && view != game, "warp {warp}: opened at a view of our own");
            assert_eq!(SECTION_VIEWS.get(), before + 1);
            assert_eq!(unsafe { *(view as *const u64) }, 0x5151, "warp {warp}: our view shows the section");
            let r = buffer_over_at(&dev, &heap, 0, len as u64).expect("a buffer over the heap");
            let mut old = PAGE_PROTECTION_FLAGS(0);
            unsafe { VirtualProtect(game as _, len, PAGE_NOACCESS, &mut old) }.expect("the game's view protected under the heap");
            unsafe { VirtualProtect(game as _, len, PAGE_READWRITE, &mut old) }.unwrap();
            drop(r);
            drop(heap);
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as _ }) }.expect("our view unmapped once the heap is gone");
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: game as _ }).unwrap();
                CloseHandle(h).unwrap();
            }
        }
    }
}
