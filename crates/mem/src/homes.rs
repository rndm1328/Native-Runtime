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

/// The home of a game GPU address for the length of one call (a view made over it, then let
/// go): `GpuHome` with its resource as a raw pointer, and a counted reference only where the
/// home's own table does not keep the resource alive by itself. Nothing may keep `resource()`
/// past this value's life without a reference of its own (`ID3D12Resource::clone` of a
/// borrowed interface, as the view cache and the twin table take).
pub struct HomeLent {
    raw: *mut std::ffi::c_void,
    /// Keeps `raw` alive where it is a registered or opened home's (those are released when
    /// their registration goes). None for the graphics heap on mem's path with no lock: that
    /// buffer is held for the life of the process (`FAST_GH_RETIRED`).
    _held: Option<ID3D12Resource>,
    /// The byte offset of the address in the resource.
    pub offset: u64,
    /// The real GPU address the card reads it at; 0 for a texture.
    pub gpu: u64,
    /// Bytes from the address that stay contiguous in this home.
    pub contiguous: u64,
    /// As `GpuHome::pc`.
    pub pc: u8,
    used_marked_bytes: u64,
}

impl HomeLent {
    /// The buffer over the home (a raw `ID3D12Resource`), alive while this value is.
    #[inline]
    pub fn resource(&self) -> *mut std::ffi::c_void {
        self.raw
    }
    /// A buffer's home (a texture's has no GPU address).
    #[inline]
    pub fn is_buffer(&self) -> bool {
        self.gpu != 0
    }
}

impl From<GpuHome> for HomeLent {
    fn from(h: GpuHome) -> HomeLent {
        HomeLent { raw: h.resource.as_raw(), offset: h.offset, gpu: h.gpu, contiguous: h.contiguous, pc: h.pc, used_marked_bytes: h.used_marked_bytes, _held: Some(h.resource) }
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

/// Minimum tail headroom (256 KiB) kept ahead of an unsized (`bytes == 0`) lookup in a slab-opened
/// region so root views or out-of-bounds views near a slab boundary never run out of mapped GPU VA.
const SLAB_UNSIZED_TAIL: u64 = 256 << 10;

/// Slab size in bytes for lazy section-slab D3D12 heap opening (`VICTORY_OPENED_SLAB_MB`, default
/// `2` MiB; `0` disables slabbing and opens the whole region at once).
pub(crate) fn slab_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = match std::env::var("VICTORY_OPENED_SLAB_MB") {
            Ok(s) => s.trim().parse::<usize>().unwrap_or(2),
            Err(_) => 2,
        };
        if mb == 0 {
            host::log!("mem: lazy slabbed PC heap opening disabled (VICTORY_OPENED_SLAB_MB=0: whole regions opened)");
            0
        } else {
            let bytes = (mb << 20).max(1 << 20).next_multiple_of(crate::PAGE);
            bytes
        }
    })
}

/// Whether a `Plain` or `WriteOnlyPool` region of class `what` and `size` should be backed by a
/// pagefile section so `region_home` can open only the touched `VICTORY_OPENED_SLAB_MB` slabs at
/// independent views instead of pinning the entire region in WDDM shared memory.
#[inline]
pub(crate) fn wants_slab_section_backing(what: &str, size: usize) -> bool {
    let sb = slab_bytes();
    sb != 0
        && size > sb
        && size >= (8 << 20)
        && matches!(what, "write-only pool" | "coherent pool" | "graphics read-write commit")
}

/// One opened PC-memory heap (either a whole region/section or an on-demand slab span) and its
/// placed buffer aliases at 0, +64 KiB, and +128 KiB relative to `region_off`.
/// Each phase stores `(resource, gpu_va)` so `region_home` never calls `GetDesc()` or
/// `GetGPUVirtualAddress()` on lookups.
struct OpenedHeap {
    heap: ID3D12Heap,
    /// Byte offset of this heap inside the parent region/section (`0` when whole-opened).
    region_off: u64,
    /// Byte length of this heap (`slab_len` or `total_size`).
    size: u64,
    phases: [Option<(Res, u64)>; 3],
    /// Our own view of the section the heap was opened at (`open_section_range`), 0 for a heap
    /// opened at the game's own address or by section handle.
    view: usize,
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

/// Per-region or per-section opened heap state: either one whole-region `OpenedHeap` (`slab_size == 0`)
/// or lazy fixed `slab_size`-byte slabs (`slots[s]` -> index into `heaps`, `u16::MAX` when unopened)
/// plus exact 64 KiB-aligned cross-slab bridge heaps (`bridges`) for spans straddling slab boundaries.
/// Fixed slabs are never widened, merged, or retired.
struct OpenedEntry {
    total_size: u64,
    slab_size: u64,
    slots: Box<[u16]>,
    /// Exact cross-slab bridge heaps `(region_off, region_end, heap_idx)` covering spans that
    /// straddle a slab boundary or need left-padding for `aligned_home` inside a slab's first 128 KiB.
    bridges: Vec<(u64, u64, u16)>,
    /// Pre-registered cross-slab buffer spans `(span_off, span_end)` (64 KiB-aligned, <= 16 MiB)
    /// recorded via `note_buffer_span` and used non-transitively when opening a covering bridge.
    registered_spans: Vec<(u64, u64)>,
    heaps: Vec<Option<OpenedHeap>>,
    /// Which of the parent region/section's 64 KiB pages the card has been given (`opened`).
    used: std::sync::Arc<crate::opened::Used>,
}

impl OpenedEntry {
    /// Maximum pre-registered cross-slab buffer span used to size a bridge hint (larger spans are
    /// still covered in full whenever a caller requests their actual `need_bytes`).
    const MAX_REGISTERED_BRIDGE_HINT: u64 = 16 << 20;

    fn new_whole(heap_item: OpenedHeap) -> Self {
        let total_size = heap_item.size;
        Self::new_range(total_size, heap_item)
    }

    fn new_range(total_size: u64, heap_item: OpenedHeap) -> Self {
        Self {
            total_size,
            slab_size: 0,
            slots: Box::new([]),
            bridges: Vec::new(),
            registered_spans: Vec::new(),
            heaps: vec![Some(heap_item)],
            used: std::sync::Arc::new(crate::opened::Used::new(total_size)),
        }
    }

    fn new_slabbed(total_size: u64, slab_size: u64, registered_spans: Vec<(u64, u64)>) -> Self {
        let n = total_size.div_ceil(slab_size) as usize;
        Self {
            total_size,
            slab_size,
            slots: vec![u16::MAX; n].into_boxed_slice(),
            bridges: Vec::new(),
            registered_spans,
            heaps: Vec::new(),
            used: std::sync::Arc::new(crate::opened::Used::new(total_size)),
        }
    }

    #[inline]
    fn heap_covering(&self, off: u64, need_bytes: u64) -> Option<(u16, &OpenedHeap)> {
        if off >= self.total_size {
            return None;
        }
        let end = off.saturating_add(need_bytes);
        if self.slab_size == 0 {
            if let Some(sh) = self.heaps.first().and_then(|x| x.as_ref()) {
                if off >= sh.region_off && end <= sh.region_off + sh.size {
                    return Some((0, sh));
                }
            }
            for &(b_off, b_end, idx) in &self.bridges {
                if off >= b_off && end <= b_end {
                    if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                        return Some((idx, sh));
                    }
                }
            }
            return None;
        }
        let s0 = (off / self.slab_size) as usize;
        if let Some(&idx) = self.slots.get(s0) {
            if idx != u16::MAX {
                if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                    if off >= sh.region_off && end <= sh.region_off + sh.size {
                        return Some((idx, sh));
                    }
                }
            }
        }
        let mut best: Option<(u64, u16, &OpenedHeap)> = None;
        for &(b_off, b_end, idx) in &self.bridges {
            if off >= b_off && end <= b_end {
                if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                    if best.is_none_or(|(best_end, ..)| b_end > best_end) {
                        best = Some((b_end, idx, sh));
                    }
                }
            }
        }
        best.map(|(_, idx, sh)| (idx, sh))
    }

    #[inline]
    fn aligned_phase(local_off: u64, elem: u64, sh_size: u64) -> Option<usize> {
        const STEP: u64 = 64 << 10;
        (0..=2usize).find(|&k| {
            let shift = k as u64 * STEP;
            local_off >= shift && sh_size > shift && (local_off - shift) % elem == 0
        })
    }

    /// Find an opened slab or bridge covering `off` that can satisfy `(local_off - phase * 64 KiB) % elem == 0`
    /// for some `phase` in `0..=2`. Checks the fixed slab first (O(1)) and falls back to bridges
    /// (needed when `off` lies in the first 128 KiB of a non-zero slab).
    #[inline]
    fn heap_covering_aligned(&self, off: u64, elem: u64) -> Option<(u16, &OpenedHeap, usize)> {
        if off >= self.total_size {
            return None;
        }
        if self.slab_size == 0 {
            if let Some(sh) = self.heaps.first().and_then(|x| x.as_ref()) {
                if off >= sh.region_off && off < sh.region_off + sh.size {
                    if let Some(p) = Self::aligned_phase(off - sh.region_off, elem, sh.size) {
                        return Some((0, sh, p));
                    }
                }
            }
            for &(b_off, b_end, idx) in &self.bridges {
                if off >= b_off && off < b_end {
                    if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                        if let Some(p) = Self::aligned_phase(off - sh.region_off, elem, sh.size) {
                            return Some((idx, sh, p));
                        }
                    }
                }
            }
            return None;
        }
        let s0 = (off / self.slab_size) as usize;
        if let Some(&idx) = self.slots.get(s0) {
            if idx != u16::MAX {
                if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                    if off >= sh.region_off && off < sh.region_off + sh.size {
                        if let Some(phase) = Self::aligned_phase(off - sh.region_off, elem, sh.size) {
                            return Some((idx, sh, phase));
                        }
                    }
                }
            }
        }
        let mut best: Option<(u64, u16, &OpenedHeap, usize)> = None;
        for &(b_off, b_end, idx) in &self.bridges {
            if off >= b_off && off < b_end {
                if let Some(sh) = self.heaps.get(idx as usize).and_then(|x| x.as_ref()) {
                    if let Some(phase) = Self::aligned_phase(off - sh.region_off, elem, sh.size) {
                        if best.is_none_or(|(best_end, ..)| b_end > best_end) {
                            best = Some((b_end, idx, sh, phase));
                        }
                    }
                }
            }
        }
        best.map(|(_, idx, sh, phase)| (idx, sh, phase))
    }

    fn record_span(&mut self, span_off: u64, span_end: u64) {
        if span_end <= span_off || span_end - span_off > Self::MAX_REGISTERED_BRIDGE_HINT {
            return;
        }
        if !self.registered_spans.iter().any(|&(a, b)| a == span_off && b == span_end) {
            self.registered_spans.push((span_off, span_end));
        }
    }

    fn opened_bytes(&self) -> u64 {
        self.heaps.iter().flatten().map(|sh| sh.size).sum()
    }

    fn live_slab_count(&self) -> Option<usize> {
        (self.slab_size != 0).then(|| self.heaps.iter().flatten().count())
    }

    fn opened_mask_words(&self) -> Option<Vec<u64>> {
        let partial_single = self.slab_size == 0
            && self.heaps.first().and_then(|x| x.as_ref()).is_some_and(|sh| sh.region_off != 0 || sh.size < self.total_size);
        if self.slab_size == 0 && !partial_single {
            return None;
        }
        let pages = (self.total_size as usize).div_ceil(crate::PAGE);
        let mut words = vec![0u64; pages.div_ceil(64)];
        for sh in self.heaps.iter().flatten() {
            let p0 = (sh.region_off as usize) / crate::PAGE;
            let p1 = ((sh.region_off + sh.size) as usize).div_ceil(crate::PAGE).min(pages);
            for p in p0..p1 {
                words[p / 64] |= 1u64 << (p % 64);
            }
        }
        Some(words)
    }
}

/// Views of sections whose opened heap was dropped, unmapped once Windows allows it (`unmap_retired`).
static VIEWS_TO_UNMAP: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static SECTION_VIEWS: host::Counter = host::Counter::new("mem: sections opened for the card at a view of our own (their commit goes back when the process ends)");
static SECTION_SLAB_VIEWS: host::Counter = host::Counter::new("mem: section slabs opened on demand for the card (VICTORY_OPENED_SLAB_MB)");
static SECTION_SLAB_BRIDGES: host::Counter = host::Counter::new("mem: cross-slab bridge heaps opened on demand for the card (exact span, no slab widening)");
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

/// Open `[offset, offset + len)` of section `handle` (`len == 0` maps the whole section of
/// `total_bytes`) at a private `MapViewOfFile3` view and wrap it in an `ID3D12Heap` via
/// `OpenExistingHeapFromAddress`. Immediately drops the private view's PTEs from our CPU working
/// set (`drop_from_working_set`) since CPU code never touches the private view.
fn open_section_range(
    dev: &ID3D12Device3,
    handle: windows::Win32::Foundation::HANDLE,
    offset: u64,
    len: usize,
    total_bytes: usize,
) -> windows::core::Result<(ID3D12Heap, usize)> {
    use windows::Win32::System::Memory::{MapViewOfFile3, UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE};
    let map_bytes = if len == 0 { total_bytes } else { len };
    enum ViewRefused {
        Heap(windows::core::Error),
        Map(windows::Win32::Foundation::WIN32_ERROR),
    }
    let mut refused: Option<ViewRefused> = None;
    if section_by_view() {
        let v = unsafe { MapViewOfFile3(handle, Some(windows::Win32::System::Threading::GetCurrentProcess()), None, offset, len, VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE.0, None) };
        if !v.Value.is_null() {
            match unsafe { dev.OpenExistingHeapFromAddress::<ID3D12Heap>(v.Value) } {
                Ok(heap) => {
                    if len == 0 {
                        SECTION_VIEWS.hit();
                    } else {
                        SECTION_SLAB_VIEWS.hit();
                    }
                    if map_bytes != 0 {
                        let _ = crate::release::drop_from_working_set(v.Value as usize, map_bytes);
                    }
                    return Ok((heap, v.Value as usize));
                }
                Err(e) => {
                    let _ = unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v.Value }) };
                    if len != 0 {
                        return Err(e);
                    }
                    refused = Some(ViewRefused::Heap(e));
                }
            }
        } else if len != 0 {
            return Err(windows::core::Error::from_thread());
        } else {
            refused = Some(ViewRefused::Map(unsafe { windows::Win32::Foundation::GetLastError() }));
        }
    } else if len != 0 {
        return Err(windows::Win32::Foundation::E_INVALIDARG.into());
    }
    if SECTION_BY_MAPPING.hit() <= 8 {
        match refused {
            Some(ViewRefused::Heap(e)) => host::log!("mem: a section's view refused as a Direct3D 12 heap ({e}): opened by its handle (its commit stays charged after the run)"),
            Some(ViewRefused::Map(err)) => host::log!("mem: a view of our own of a section refused ({err:?}): the section is opened by its handle (its commit stays charged after the run)"),
            None => {}
        }
    }
    Ok((unsafe { dev.OpenExistingHeapFromFileMapping::<ID3D12Heap>(handle) }?, 0))
}

/// The section `handle` as a whole Direct3D 12 heap, and our view it was opened at (0: by its handle).
#[cfg(test)]
fn open_section(dev: &ID3D12Device3, handle: windows::Win32::Foundation::HANDLE) -> windows::core::Result<(ID3D12Heap, usize)> {
    open_section_range(dev, handle, 0, 0, 0)
}

#[derive(Default)]
struct Opened {
    /// Commits / section-backed regions opened as heaps for the card (slow form), by region base.
    regions: HashMap<usize, OpenedEntry>,
    /// Placeholder sections opened as heaps, by section id.
    sections: HashMap<usize, OpenedEntry>,
    /// Pre-registered cross-slab buffer spans `(span_off, span_end)` recorded via `note_buffer_span`
    /// before a region's `OpenedEntry` has been created.
    pending_spans: HashMap<usize, Vec<(u64, u64)>>,
    /// O(1) reverse index from placed buffer `ID3D12Resource` raw pointer -> `(is_section, key, heap_idx, phase)`
    /// so `given_in` never linearly scans every opened heap and phase.
    by_res: HashMap<usize, (bool, usize, u16, u8)>,
}

static OPENED_HEAPS: RwLock<Option<Opened>> = RwLock::new(None);
/// Lazily created zero-VRAM `+64 KiB`/`+128 KiB` placed buffer phase aliases over `GPU_UPLOAD`
/// (or `UPLOAD`) card heaps (`resources::PIECES`, `card::POOL`, `card::COMMITS`), keyed by
/// `(dev_raw, heap_raw, phase)`.
static CARD_PHASE_ALIASES: RwLock<Option<HashMap<(usize, usize, u8), (Res, u64)>>> = RwLock::new(None);
static FAST_GH_PUBLISHED: host::Counter = host::Counter::new("mem: contiguous PC graphics heap published on lock-free bind path");

pub(crate) fn clear_card_phase_aliases() {
    *CARD_PHASE_ALIASES.write().unwrap() = None;
}
static FAST_GH_CARD_PUBLISHED: host::Counter = host::Counter::new("mem: card-homed graphics heap published on lock-free bind path");

/// One contiguous lock-free graphics-heap home slot: either a moved `GPU_UPLOAD` card buffer
/// (`used = None`, `pc = 0`) or an opened, contiguously mapped PC-memory heap/part (`used = Some`).
#[derive(Clone)]
struct FastGhSlot {
    base: usize,
    size: usize,
    /// Byte offset in `res` corresponding to `base`.
    res_off: u64,
    /// Byte offset in `used` (the parent section) corresponding to `base`.
    used_off: u64,
    /// Real GPU VA corresponding to `base` (`res.GetGPUVirtualAddress() + res_off`).
    gpu_base: u64,
    res: ID3D12Resource,
    used: Option<std::sync::Arc<crate::opened::Used>>,
    mirror: Option<std::sync::Arc<crate::gh_mirror::MirrorBinding>>,
    parts: [(u32, u8); 8],
    parts_len: u8,
}

impl FastGhSlot {
    #[inline(always)]
    fn class_at(&self, off: u32) -> u8 {
        let mut i = 0usize;
        let n = self.parts_len as usize;
        while i < n {
            let (end_off, cls) = self.parts[i];
            if off < end_off {
                return cls;
            }
            i += 1;
        }
        self.parts[0].1
    }
}

/// Lock-free snapshot of up to two non-overlapping `graphics heap` spans (e.g. slot 0 = card-homed
/// `GPU_UPLOAD` WC parts `[tables..cached)` and slot 1 = CPU-cached PC `cached` part, or slot 0 =
/// whole PC fallback). Eliminates `RwLock` acquisitions and COM `AddRef`/`Release` traffic across
/// hundreds of millions of per-run graphics-heap binds and view creates.
struct FastGraphicsHeap {
    slots: [Option<FastGhSlot>; 2],
}
unsafe impl Send for FastGraphicsHeap {}
unsafe impl Sync for FastGraphicsHeap {}

impl FastGraphicsHeap {
    #[inline(always)]
    fn find(&self, va: usize) -> Option<(&FastGhSlot, usize)> {
        if let Some(s) = &self.slots[0] {
            let off = va.wrapping_sub(s.base);
            if off < s.size {
                return Some((s, off));
            }
        }
        if let Some(s) = &self.slots[1] {
            let off = va.wrapping_sub(s.base);
            if off < s.size {
                return Some((s, off));
            }
        }
        None
    }
}

static FAST_GH: std::sync::atomic::AtomicPtr<FastGraphicsHeap> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static FAST_GH_HAS_PC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FAST_GH_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FAST_GH_SIZE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FAST_GH_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOME_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static FAST_GH_PUB: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Every `FastGraphicsHeap` ever published, kept for the life of the process: a reader may
/// hold `&FastGraphicsHeap` after an invalidation, and `HomeLent` hands out the raw pointer
/// of its `res` with no reference counted (`fast_gh_home_lent`). Each entry owns a counted
/// reference to its buffer, so that pointer stays a live object as long as this list is never
/// drained. Draining it needs both of those uses changed first.
static FAST_GH_RETIRED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Monotonic generation bumped on every home/mapping mutation so callers (such as `gfx` engine
/// root-view caching) can reuse resolved `(gpu_va, limit)` pairs across draws while unchanged.
#[inline]
pub fn home_gen() -> u64 {
    HOME_GEN.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
pub(crate) fn bump_home_gen() {
    HOME_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub(crate) fn invalidate_fast_gh() {
    bump_home_gen();
    FAST_GH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let old = FAST_GH.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
    FAST_GH_HAS_PC.store(false, std::sync::atomic::Ordering::Release);
    FAST_GH_SIZE.store(0, std::sync::atomic::Ordering::Release);
    if !old.is_null() {
        FAST_GH_RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(old as usize);
    }
}

#[inline]
pub(crate) fn invalidate_fast_gh_if_overlaps(va: usize, len: usize) {
    if len == 0 {
        return;
    }
    bump_home_gen();
    let size = FAST_GH_SIZE.load(std::sync::atomic::Ordering::Acquire);
    if size == 0 {
        return;
    }
    let base = FAST_GH_BASE.load(std::sync::atomic::Ordering::Relaxed);
    if va < base.saturating_add(size) && va.saturating_add(len) > base {
        invalidate_fast_gh();
    }
}

fn try_publish_fast_gh(va: usize, sec: usize) {
    if FAST_GH_HAS_PC.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Ok(_pub_guard) = FAST_GH_PUB.try_lock() else { return };
    if FAST_GH_HAS_PC.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let cur_ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if !cur_ptr.is_null() {
        // Card-homed slot 0 is already published (split mode: WC parts on GPU_UPLOAD, `cached` in
        // CPU-cached PC RAM). Publish the contiguous PC `Home::Part` containing `va` as slot 1.
        let cur = unsafe { &*cur_ptr };
        let Some(s0) = &cur.slots[0] else { return };
        if s0.used.is_some() || cur.slots[1].is_some() {
            return;
        }
        let regs = crate::regions();
        let Some(gh) = regs.iter().find(|r| r.what == "graphics heap" && r.home == Home::Placeholder && va >= r.base && va < r.base + r.size) else {
            return;
        };
        let Some(part) = regs.iter().find(|r| {
            r.home == Home::Part
                && r.what == "graphics heap part (cached)"
                && r.base >= gh.base
                && r.base + r.size <= gh.base + gh.size
                && va >= r.base
                && va < r.base + r.size
        }) else {
            return;
        };
        if part.size == 0 || part.size > u32::MAX as usize || crate::resources::card_only(part.what) {
            return;
        }
        let (pbase, psize) = (part.base, part.size);
        let pend = pbase + psize;
        if pbase < s0.base + s0.size && pend > s0.base {
            return;
        }
        let union_base = s0.base.min(pbase);
        let union_size = (s0.base + s0.size).max(pend) - union_base;
        let restore_bounds = || {
            FAST_GH_BASE.store(s0.base, std::sync::atomic::Ordering::Relaxed);
            FAST_GH_SIZE.store(s0.size, std::sync::atomic::Ordering::Release);
        };
        FAST_GH_BASE.store(union_base, std::sync::atomic::Ordering::Relaxed);
        FAST_GH_SIZE.store(union_size, std::sync::atomic::Ordering::Release);
        let epoch0 = FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let Some((vsec, sec_off, left)) = crate::pages::view_at_cached(pbase) else {
            restore_bounds();
            return;
        };
        if vsec != sec || left < psize {
            restore_bounds();
            return;
        }
        if any_over(pbase, psize)
            || TEXTURE_BASES.read().unwrap().range(pbase..pend).next().is_some()
        {
            restore_bounds();
            return;
        }
        let Some((res, heap_gpu, local_off, used)) = ({
            let g = OPENED_HEAPS.read().unwrap();
            g.as_ref().and_then(|h| {
                let e = h.sections.get(&sec)?;
                if e.slab_size != 0 {
                    return None;
                }
                let (_, sh) = e.heap_covering(sec_off, psize as u64)?;
                let local_off = sec_off - sh.region_off;
                let (r, gpu) = sh.phases[0].as_ref()?;
                (*gpu != 0).then(|| (r.0.clone(), *gpu, local_off, std::sync::Arc::clone(&e.used)))
            })
        }) else {
            restore_bounds();
            return;
        };
        if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
            restore_bounds();
            return;
        }
        let mut parts = [(0u32, 0u8); 8];
        parts[0] = (psize as u32, crate::class_index(part.what).min(31) as u8);
        let s1 = FastGhSlot {
            base: pbase,
            size: psize,
            res_off: local_off,
            used_off: sec_off,
            gpu_base: heap_gpu + local_off,
            res,
            used: Some(used),
            mirror: None,
            parts,
            parts_len: 1,
        };
        let boxed = Box::into_raw(Box::new(FastGraphicsHeap {
            slots: [Some(s0.clone()), Some(s1)],
        }));
        let old = FAST_GH.swap(boxed, std::sync::atomic::Ordering::AcqRel);
        if !old.is_null() {
            FAST_GH_RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(old as usize);
        }
        if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
            invalidate_fast_gh();
            return;
        }
        FAST_GH_HAS_PC.store(true, std::sync::atomic::Ordering::Release);
        FAST_GH_PUBLISHED.hit();
        drop(_pub_guard);
        changed(&[(pbase, psize)]);
        return;
    }

    let regs = crate::regions();
    let Some(gh) = regs.iter().find(|r| r.what == "graphics heap" && r.home == Home::Placeholder && va >= r.base && va < r.base + r.size) else {
        return;
    };
    let (gh_base, gh_size) = (gh.base, gh.size);
    if gh_size == 0 || gh_size > u32::MAX as usize {
        return;
    }
    // Publish candidate bounds BEFORE sampling `epoch0` so any concurrent home/map/unmap mutation
    // overlapping `[gh_base, gh_base + gh_size)` bumps `FAST_GH_EPOCH`.
    FAST_GH_BASE.store(gh_base, std::sync::atomic::Ordering::Relaxed);
    FAST_GH_SIZE.store(gh_size, std::sync::atomic::Ordering::Release);
    let epoch0 = FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let abort = || {
        FAST_GH_SIZE.store(0, std::sync::atomic::Ordering::Release);
    };

    let regs = crate::regions();
    let mut sub: Vec<(usize, usize, u8, bool)> = regs
        .iter()
        .filter(|r| r.home == Home::Part && r.base >= gh_base && r.base + r.size <= gh_base + gh_size)
        .map(|r| (r.base, r.size, crate::class_index(r.what).min(31) as u8, crate::resources::card_only(r.what)))
        .collect();
    sub.sort_by_key(|x| x.0);
    let mut parts = [(0u32, 0u8); 8];
    let parts_len: u8;
    if sub.is_empty() {
        if crate::resources::card_only(gh.what) {
            abort();
            return;
        }
        parts[0] = (gh_size as u32, crate::class_index(gh.what).min(31) as u8);
        parts_len = 1;
    } else {
        if sub.len() > 8 || sub.iter().any(|x| x.3) {
            abort();
            return;
        }
        let mut cursor = gh_base;
        for (i, &(b, sz, cls, _)) in sub.iter().enumerate() {
            if b != cursor {
                abort();
                return;
            }
            cursor = b + sz;
            parts[i] = ((cursor - gh_base) as u32, cls);
        }
        if cursor != gh_base + gh_size {
            abort();
            return;
        }
        parts_len = sub.len() as u8;
    }

    if crate::pages::view_at_cached(gh_base) != Some((sec, 0, gh_size)) {
        abort();
        return;
    }
    if any_over(gh_base, gh_size)
        || TEXTURE_BASES.read().unwrap().range(gh_base..gh_base + gh_size).next().is_some()
    {
        abort();
        return;
    }
    let Some((res, gpu_base, used)) = ({
        let g = OPENED_HEAPS.read().unwrap();
        g.as_ref().and_then(|h| {
            let e = h.sections.get(&sec)?;
            if e.slab_size != 0 {
                return None;
            }
            let sh = e.heaps.first()?.as_ref()?;
            if sh.region_off != 0 || sh.size < gh_size as u64 {
                return None;
            }
            let (r, gpu) = sh.phases[0].as_ref()?;
            (*gpu != 0).then(|| (r.0.clone(), *gpu, std::sync::Arc::clone(&e.used)))
        })
    }) else {
        abort();
        return;
    };

    if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
        abort();
        return;
    }
    let boxed = Box::into_raw(Box::new(FastGraphicsHeap {
        slots: [
            Some(FastGhSlot {
                base: gh_base,
                size: gh_size,
                res_off: 0,
                used_off: 0,
                gpu_base,
                res,
                used: Some(used),
                mirror: None,
                parts,
                parts_len,
            }),
            None,
        ],
    }));
    FAST_GH.store(boxed, std::sync::atomic::Ordering::Release);
    if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
        invalidate_fast_gh();
        return;
    }
    FAST_GH_HAS_PC.store(true, std::sync::atomic::Ordering::Release);
    FAST_GH_PUBLISHED.hit();
    drop(_pub_guard);
    changed(&[(gh_base, gh_size)]);
}

/// Publish a card-homed `GPU_UPLOAD` graphics heap buffer on the lock-free `FAST_GH` bind/view
/// path right after `set_home(gh_base, gh_size, res, 0)`. Any later overlapping `set_home`,
/// `clear_home`, `clear_home_at`, `set_outer_home`, `forget_range`, or map/unmap invalidates it.
pub(crate) fn publish_card_fast_gh(gh_base: usize, gh_size: usize, res: &ID3D12Resource) {
    publish_card_fast_gh_with_mirror(gh_base, gh_size, res, None);
}

/// Publish a unified CPU-cached `MEM_WRITE_WATCH` + `GPU_UPLOAD` VRAM-mirrored graphics heap on
/// the lock-free `FAST_GH` bind/view path (`gh_mirror`), with per-buffer UAV-page coherence
/// fallback onto `binding.pc_res`.
pub(crate) fn publish_mirrored_fast_gh(
    gh_base: usize,
    gh_size: usize,
    res: &ID3D12Resource,
    binding: std::sync::Arc<crate::gh_mirror::MirrorBinding>,
) {
    publish_card_fast_gh_with_mirror(gh_base, gh_size, res, Some(binding));
}

fn publish_card_fast_gh_with_mirror(
    gh_base: usize,
    gh_size: usize,
    res: &ID3D12Resource,
    mirror: Option<std::sync::Arc<crate::gh_mirror::MirrorBinding>>,
) {
    if gh_size == 0 || gh_size > u32::MAX as usize {
        return;
    }
    let gpu_base = unsafe { res.GetGPUVirtualAddress() };
    if gpu_base == 0 {
        return;
    }
    let _pub_guard = FAST_GH_PUB.lock().unwrap_or_else(|e| e.into_inner());
    invalidate_fast_gh();
    FAST_GH_BASE.store(gh_base, std::sync::atomic::Ordering::Relaxed);
    FAST_GH_SIZE.store(gh_size, std::sync::atomic::Ordering::Release);
    let epoch0 = FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let abort = || {
        FAST_GH_SIZE.store(0, std::sync::atomic::Ordering::Release);
    };
    let end = gh_base.saturating_add(gh_size);
    let exact_inner = {
        let g = INNER.read().unwrap();
        let mut iter = g.range(..end).filter(|(&b, e)| b + e.len > gh_base);
        let first_ok = iter
            .next()
            .is_some_and(|(&b, e)| b == gh_base && e.len == gh_size && e.pc == 0 && e.res.0.as_raw() == res.as_raw());
        first_ok && iter.next().is_none()
    };
    if !exact_inner
        || OUTER.read().unwrap().iter().any(|(b, e)| *b < end && b + e.len > gh_base)
        || TEXTURE_BASES.read().unwrap().range(gh_base..end).next().is_some()
    {
        abort();
        return;
    }
    if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
        abort();
        return;
    }
    let boxed = Box::into_raw(Box::new(FastGraphicsHeap {
        slots: [
            Some(FastGhSlot {
                base: gh_base,
                size: gh_size,
                res_off: 0,
                used_off: 0,
                gpu_base,
                res: res.clone(),
                used: None,
                mirror,
                parts: [(0, 0); 8],
                parts_len: 0,
            }),
            None,
        ],
    }));
    FAST_GH.store(boxed, std::sync::atomic::Ordering::Release);
    if FAST_GH_EPOCH.load(std::sync::atomic::Ordering::Acquire) != epoch0 {
        invalidate_fast_gh();
        return;
    }
    FAST_GH_CARD_PUBLISHED.hit();
}

#[inline]
fn fast_gh_gpu_at(va: usize, access: Access, bytes: u64) -> Option<(u64, u64)> {
    let ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: published `FastGraphicsHeap` instances stay alive in `FAST_GH_RETIRED` if invalidated.
    let (gh, off) = unsafe { &*ptr }.find(va)?;
    let off64 = off as u64;
    let left = (gh.size - off) as u64;
    if let Some(m) = &gh.mirror {
        let route_pc = if access == Access::Write {
            m.note_write(off, bytes)
        } else {
            m.is_uav_range(off, bytes)
        };
        if route_pc && m.pc_gpu_base != 0 {
            let class_idx = m.cached_class;
            slow_bind_idx(va, class_idx as usize, access);
            if access == Access::Write {
                crate::note_gpu_write(va as u64, bytes, 4);
            }
            reads(class_idx + 1, bytes, Use::Bind);
            return Some((m.pc_gpu_base + off64, left));
        }
        return Some((gh.gpu_base + off64, left));
    }
    if let Some(used) = &gh.used {
        let marked = bytes.min(left);
        used.mark(gh.used_off + off64, marked, access);
        let class_idx = gh.class_at(off as u32);
        slow_bind_idx(va, class_idx as usize, access);
        let pc = class_idx + 1;
        if access == Access::Write {
            crate::note_gpu_write(va as u64, bytes, 4);
        }
        reads(pc, bytes, Use::Bind);
    }
    Some((gh.gpu_base + off64, left))
}

#[inline]
fn fast_gh_home(va: usize, access: Access, bytes: u64, write_len: u64) -> Option<GpuHome> {
    let ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: published `FastGraphicsHeap` instances stay alive in `FAST_GH_RETIRED` if invalidated.
    let (gh, off) = unsafe { &*ptr }.find(va)?;
    let off64 = off as u64;
    let left = (gh.size - off) as u64;
    if bytes > left {
        return None;
    }
    let res_off = gh.res_off + off64;
    if let Some(m) = &gh.mirror {
        let route_pc = if access == Access::Write {
            m.note_write(off, write_len.max(bytes))
        } else {
            m.is_uav_range(off, bytes)
        };
        if route_pc && m.pc_gpu_base != 0 {
            let class_idx = m.cached_class;
            slow_bind_idx(va, class_idx as usize, access);
            if access == Access::Write {
                crate::note_gpu_write(va as u64, write_len, 4);
            }
            return Some(GpuHome {
                resource: m.pc_res.clone(),
                offset: res_off,
                gpu: m.pc_gpu_base + off64,
                contiguous: left,
                pc: class_idx + 1,
                used_marked_bytes: 0,
            });
        }
        return Some(GpuHome {
            resource: gh.res.clone(),
            offset: res_off,
            gpu: gh.gpu_base + off64,
            contiguous: left,
            pc: 0,
            used_marked_bytes: 0,
        });
    }
    let (pc, used_marked_bytes) = if let Some(used) = &gh.used {
        let marked = bytes.min(left);
        used.mark(gh.used_off + off64, marked, access);
        let class_idx = gh.class_at(off as u32);
        slow_bind_idx(va, class_idx as usize, access);
        if access == Access::Write {
            crate::note_gpu_write(va as u64, write_len, 4);
        }
        (class_idx + 1, if access == Access::Unknown { 0 } else { marked })
    } else {
        (0, 0)
    };
    Some(GpuHome {
        resource: gh.res.clone(),
        offset: res_off,
        gpu: gh.gpu_base + off64,
        contiguous: left,
        pc,
        used_marked_bytes,
    })
}

/// `fast_gh_home` with the buffer lent, not cloned: no AddRef here and no Release at the
/// caller's end. Every recording thread makes its views over this one buffer, so its
/// reference count's line moved between their processors twice a view. The pointer is the
/// published heap's own counted reference, which is never given up (`FAST_GH_RETIRED`).
#[inline]
fn fast_gh_home_lent(va: usize, access: Access, bytes: u64, write_len: u64) -> Option<HomeLent> {
    let ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: published `FastGraphicsHeap` instances stay alive in `FAST_GH_RETIRED` if invalidated.
    let (gh, off) = unsafe { &*ptr }.find(va)?;
    let off64 = off as u64;
    let left = (gh.size - off) as u64;
    if bytes > left {
        return None;
    }
    let res_off = gh.res_off + off64;
    if let Some(m) = &gh.mirror {
        let route_pc = if access == Access::Write {
            m.note_write(off, write_len.max(bytes))
        } else {
            m.is_uav_range(off, bytes)
        };
        if route_pc && m.pc_gpu_base != 0 {
            let class_idx = m.cached_class;
            slow_bind_idx(va, class_idx as usize, access);
            if access == Access::Write {
                crate::note_gpu_write(va as u64, write_len, 4);
            }
            return Some(HomeLent {
                raw: m.pc_res.as_raw(),
                _held: None,
                offset: res_off,
                gpu: m.pc_gpu_base + off64,
                contiguous: left,
                pc: class_idx + 1,
                used_marked_bytes: 0,
            });
        }
        return Some(HomeLent {
            raw: gh.res.as_raw(),
            _held: None,
            offset: res_off,
            gpu: gh.gpu_base + off64,
            contiguous: left,
            pc: 0,
            used_marked_bytes: 0,
        });
    }
    let (pc, used_marked_bytes) = if let Some(used) = &gh.used {
        let marked = bytes.min(left);
        used.mark(gh.used_off + off64, marked, access);
        let class_idx = gh.class_at(off as u32);
        slow_bind_idx(va, class_idx as usize, access);
        if access == Access::Write {
            crate::note_gpu_write(va as u64, write_len, 4);
        }
        (class_idx + 1, if access == Access::Unknown { 0 } else { marked })
    } else {
        (0, 0)
    };
    Some(HomeLent {
        raw: gh.res.as_raw(),
        _held: None,
        offset: res_off,
        gpu: gh.gpu_base + off64,
        contiguous: left,
        pc,
        used_marked_bytes,
    })
}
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

#[repr(align(64))]
struct SlowRow([std::sync::atomic::AtomicU64; 3]);

/// Per-thread counter sets for `SLOW` and `READ_BYTES`: the first `EXCLUSIVE_SETS` (64) threads
/// each receive a private set with a single writer, allowing plain Relaxed load+add+store (zero
/// `LOCK XADD` pipeline flushes) on every buffer bind and descriptor view creation. Any thread
/// beyond 64 shares the final spill set using atomic `fetch_add`.
const EXCLUSIVE_SETS: usize = 64;
const COUNT_SETS: usize = EXCLUSIVE_SETS + 1;
static COUNT_SETS_NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
thread_local! {
    static COUNT_SET: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// The calling thread's set (`< EXCLUSIVE_SETS` = exclusive single-writer; `EXCLUSIVE_SETS` = shared spill).
#[inline]
fn count_set() -> usize {
    let s = COUNT_SET.get();
    if s != usize::MAX {
        return s;
    }
    static FLUSH_REGISTERED: std::sync::Once = std::sync::Once::new();
    FLUSH_REGISTERED.call_once(|| {
        host::meter::on_tick(flush_read_meters);
        host::on_write(flush_read_meters_nonblocking);
    });
    let s = COUNT_SETS_NEXT.fetch_add(1, std::sync::atomic::Ordering::AcqRel).min(EXCLUSIVE_SETS);
    COUNT_SET.set(s);
    s
}

#[inline]
fn add_counter_cell(set: usize, cell: &std::sync::atomic::AtomicU64, delta: u64) {
    if set < EXCLUSIVE_SETS {
        let cur = cell.load(std::sync::atomic::Ordering::Relaxed);
        cell.store(cur.wrapping_add(delta), std::sync::atomic::Ordering::Relaxed);
    } else {
        cell.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Binds the card made into PC memory, by region class and access (read, write, unknown), in
/// each thread set.
static SLOW: [[SlowRow; 32]; COUNT_SETS] = [const { [const { SlowRow([const { std::sync::atomic::AtomicU64::new(0) }; 3]) }; 32] }; COUNT_SETS];

/// The binds of class `k` so far, by access: the sum of the sets.
fn slow_sums(k: usize) -> [u64; 3] {
    std::array::from_fn(|a| SLOW.iter().map(|set| set[k].0[a].load(std::sync::atomic::Ordering::Relaxed)).sum())
}

#[inline]
fn slow_bind_idx(va: usize, k: usize, a: Access) {
    SLOW_BINDS.hit();
    let set = count_set();
    add_counter_cell(set, &SLOW[set][k.min(31)].0[a as usize], 1);
    crate::ownership::note_slow_bind(va, a);
}

/// The slow-form binds so far, by class, and the bytes bound in PC memory the card reads over
/// the bus (`card_reads`): "class reads r, writes w, unknown u, bound b MB, views v MB; ..."
/// (empty: none).
pub fn slow_line() -> String {
    let mut out = Vec::new();
    for k in 0..32 {
        let n = slow_sums(k);
        let b = read_sums(k);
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

#[repr(align(64))]
struct ReadRow([std::sync::atomic::AtomicU64; 2]);

/// Bytes bound in PC memory by class and use (bind, view), in each thread set (`COUNT_SETS`).
static READ_BYTES: [[ReadRow; 32]; COUNT_SETS] = [const { [const { ReadRow([const { std::sync::atomic::AtomicU64::new(0) }; 2]) }; 32] }; COUNT_SETS];

/// The bytes of class `k` so far, by use: the sum of the sets.
fn read_sums(k: usize) -> [u64; 2] {
    std::array::from_fn(|u| READ_BYTES.iter().map(|set| set[k].0[u].load(std::sync::atomic::Ordering::Relaxed)).sum())
}
static UNSIZED: host::Counter = host::Counter::new("mem: card binds of PC memory with no size given (root views: bytes not counted)");

/// Bytes counted so far for class `k`: (bound, in views written).
#[cfg(test)]
pub(crate) fn read_bytes(k: usize) -> (u64, u64) {
    let b = read_sums(k);
    (b[0], b[1])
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
        given_in(h.resource.as_raw() as usize, h.offset, need);
    }
}

/// `card_reads` for a lent home.
pub fn card_reads_lent(h: &HomeLent, bytes: u64, use_: Use) {
    reads(h.pc, bytes, use_);
    let need = bytes.min(h.contiguous);
    if h.pc != 0 && need != 0 && need > h.used_marked_bytes {
        given_in(h.raw as usize, h.offset, need);
    }
}

/// A sized use of the resource `raw` from `offset`: kept in its opened heap's pages when it is
/// one's buffer (a phase's buffer starts 64 KiB further into the heap for each phase).
fn given_in(raw: usize, offset: u64, bytes: u64) {
    let g = OPENED_HEAPS.read().unwrap();
    let Some(h) = g.as_ref() else { return };
    let Some(&(is_section, key, heap_idx, phase)) = h.by_res.get(&raw) else { return };
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) };
    if let Some(e) = e {
        let region_off = e.heaps.get(heap_idx as usize).and_then(|x| x.as_ref()).map_or(0, |sh| sh.region_off);
        e.used.mark(region_off + offset + ((phase as u64) << 16), bytes, Access::Read);
    }
}

/// Record a game buffer `[off, off + len)` created in PC-memory region `base` (`region_size` bytes)
/// so if it straddles a `VICTORY_OPENED_SLAB_MB` boundary, its first cross-slab bridge sizes to
/// cover the whole buffer (non-transitively, never merging adjacent slabs or other buffers).
pub(crate) fn note_buffer_span(base: usize, region_size: usize, off: usize, len: usize) {
    let sb = slab_bytes();
    if sb == 0 || region_size <= sb || len == 0 || off >= region_size {
        return;
    }
    let end = off.saturating_add(len).min(region_size);
    let s0 = off / sb;
    let s1 = (end - 1) / sb;
    if s0 >= s1 {
        return;
    }
    let page = crate::PAGE as u64;
    let span_off = (off as u64) & !(page - 1);
    let span_end = (end as u64).next_multiple_of(page).min(region_size as u64);
    if span_end - span_off > OpenedEntry::MAX_REGISTERED_BRIDGE_HINT {
        return;
    }
    let mut g = OPENED_HEAPS.write().unwrap();
    let h = g.get_or_insert_with(Default::default);
    if let Some(e) = h.regions.get_mut(&base) {
        if e.slab_size != 0 {
            e.record_span(span_off, span_end);
        }
    } else {
        let list = h.pending_spans.entry(base).or_default();
        if !list.iter().any(|&(a, b)| a == span_off && b == span_end) {
            list.push((span_off, span_end));
        }
    }
}

fn read_meter_name(k: usize, use_: Use) -> &'static str {
    static NAMES: [[std::sync::OnceLock<&'static str>; 2]; 32] = [const { [const { std::sync::OnceLock::new() }; 2] }; 32];
    NAMES[k][use_ as usize].get_or_init(|| {
        let what = if use_ == Use::Bind { "binds" } else { "views" };
        Box::leak(format!("mem: declared bytes of PC-memory {what}: {}", crate::class_name(k)).into_boxed_str())
    })
}

static LAST_FLUSHED_READ_BYTES: std::sync::Mutex<[[u64; 2]; 32]> = std::sync::Mutex::new([[0; 2]; 32]);

fn flush_read_meters_inner(try_only: bool) {
    let mut last = if try_only {
        match LAST_FLUSHED_READ_BYTES.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        }
    } else {
        LAST_FLUSHED_READ_BYTES.lock().unwrap_or_else(|e| e.into_inner())
    };
    let active = COUNT_SETS_NEXT.load(std::sync::atomic::Ordering::Acquire).min(COUNT_SETS);
    if active == 0 {
        return;
    }
    for k in 0..32 {
        for (u, use_) in [(0usize, Use::Bind), (1usize, Use::View)] {
            let mut cur = 0u64;
            for set in &READ_BYTES[..active] {
                cur = cur.wrapping_add(set[k].0[u].load(std::sync::atomic::Ordering::Relaxed));
            }
            let prev = last[k][u];
            if cur > prev {
                let delta = cur - prev;
                last[k][u] = cur;
                host::meter::count(read_meter_name(k, use_), delta, false);
            }
        }
    }
}

/// Publish monotonic deltas of `READ_BYTES` to `host::meter` once per second and at exit.
pub(crate) fn flush_read_meters() {
    flush_read_meters_inner(false);
}

fn flush_read_meters_nonblocking() {
    flush_read_meters_inner(true);
}

fn reads(pc: u8, bytes: u64, use_: Use) {
    if pc == 0 {
        return;
    }
    if bytes == 0 {
        UNSIZED.hit();
        return;
    }
    let k = ((pc - 1) as usize).min(31);
    let set = count_set();
    add_counter_cell(set, &READ_BYTES[set][k].0[use_ as usize], bytes);
}
static OPEN_FAILED: host::Counter = host::Counter::new("mem: PC memory refused as a Direct3D 12 heap");
static POOL_SECTION_OPENED: host::Counter = host::Counter::new("mem: opens of the streaming pool's section as a Direct3D 12 heap (slow form; 0 if its pages are to be let go once sent)");

/// Opens of the streaming pool's section as a heap so far.
#[cfg(test)]
#[allow(dead_code)]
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
    if !ranges.is_empty() {
        bump_home_gen();
    }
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

/// Every currently known buffer home range: registered (`INNER`/`OUTER`) plus `FAST_GH` and
/// already-opened `OPENED_HEAPS` slabs, bridges, and mapped sections (no new heaps opened).
pub fn known_buffer_homes() -> Vec<(usize, usize)> {
    let mut v = buffer_homes();
    let ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if !ptr.is_null() {
        let gh = unsafe { &*ptr };
        for s in gh.slots.iter().flatten() {
            if s.used.is_some() {
                v.push((s.base, s.size));
            }
        }
    }
    let opened_secs: Vec<usize> = {
        let g = OPENED_HEAPS.read().unwrap();
        if let Some(h) = g.as_ref() {
            for (&base, entry) in &h.regions {
                for sh in entry.heaps.iter().flatten() {
                    if sh.size != 0 {
                        v.push((base + sh.region_off as usize, sh.size as usize));
                    }
                }
            }
            h.sections.keys().copied().collect()
        } else {
            Vec::new()
        }
    };
    if !opened_secs.is_empty() {
        let regs = crate::regions();
        let s = crate::state();
        for r in regs.iter().filter(|r| r.home == Home::Placeholder) {
            for (va, len) in s.pages.views_in(r.base, r.base + r.size) {
                if s.pages.view_at(va).is_some_and(|(sec, ..)| opened_secs.contains(&sec)) {
                    v.push((va, len));
                }
            }
        }
    }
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
    invalidate_fast_gh_if_overlaps(va, len);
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
        invalidate_fast_gh_if_overlaps(va, len);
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
    invalidate_fast_gh_if_overlaps(va, len);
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
    invalidate_fast_gh_if_overlaps(va, len);
    for &(b, l) in &ranges {
        invalidate_fast_gh_if_overlaps(b, l);
    }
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
    for &(b, l) in &ranges {
        invalidate_fast_gh_if_overlaps(b, l);
    }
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
    let opened: Vec<OpenedEntry> = {
        let mut g = OPENED_HEAPS.write().unwrap();
        match g.as_mut() {
            Some(h) => {
                h.pending_spans.retain(|&b, _| b < va || b >= end);
                let keys: Vec<usize> = h.regions.keys().copied().filter(|&b| b >= va && b < end).collect();
                keys.into_iter()
                    .filter_map(|b| {
                        let e = h.regions.remove(&b)?;
                        for sh in e.heaps.iter().flatten() {
                            for p in sh.phases.iter().flatten() {
                                h.by_res.remove(&(p.0.0.as_raw() as usize));
                            }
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
    invalidate_fast_gh_if_overlaps(va, len);
    changed(&ranges);
    n
}

/// Whether any home lies over `[va, va+len)`.
pub(crate) fn any_over(va: usize, len: usize) -> bool {
    let end = va.saturating_add(len);
    INNER.read().unwrap().range(..end).any(|(&b, e)| b + e.len > va) || OUTER.read().unwrap().iter().any(|(b, e)| *b < end && b + e.len > va)
}

/// Forget the registered home that starts exactly at `va` ONLY if it still names real resource
/// `res_raw` (clears both `INNER` and `TEXTURE_BASES` without wiping neighbouring aliased homes
/// or a newer resource that replaced `va`).
pub fn clear_home_if(va: usize, res_raw: usize) {
    let mut gone: Vec<(usize, Entry)> = Vec::new();
    {
        let mut inner = INNER.write().unwrap();
        if inner.get(&va).is_some_and(|e| e.res.0.as_raw() as usize == res_raw) {
            if let Some(e) = inner.remove(&va) {
                gone.push((va, e));
            }
        }
        let mut tb = TEXTURE_BASES.write().unwrap();
        if tb.get(&va).is_some_and(|e| e.res.0.as_raw() as usize == res_raw) {
            if let Some(e) = tb.remove(&va) {
                gone.push((va, e));
            }
        }
    }
    let ranges: Vec<(usize, usize)> = gone.iter().map(|(b, e)| (*b, e.len)).collect();
    drop(gone);
    for &(b, len) in &ranges {
        invalidate_fast_gh_if_overlaps(b, len);
    }
    changed(&ranges);
}

/// Forget the registered home that starts exactly at `va`.
pub(crate) fn clear_home_at(va: usize) {
    let gone = INNER.write().unwrap().remove(&va);
    let range = gone.as_ref().map(|e| (va, e.len));
    drop(gone);
    if let Some((b, len)) = range {
        invalidate_fast_gh_if_overlaps(b, len);
    }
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
    crate::coherent_mirror::note_non_bind_access(va, 1, access);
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
    crate::coherent_mirror::note_non_bind_access(va, bytes.max(1) as usize, access);
    if let Some(hit) = fast_gh_gpu_at(va, access, bytes) {
        return Some(hit);
    }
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
    if card_only
        || !crate::card::has_device()
        || (home == Home::WriteOnlyPool && crate::card::pool_has_heaps())
    {
        return None;
    }
    let (gpu_va, contiguous) = match home {
        Home::Plain | Home::WriteOnlyPool => {
            let (off, left) = ((va - base) as u64, (base + size - va) as u64);
            let marked = bytes.min(left);
            let need = if marked != 0 { marked } else { SLAB_UNSIZED_TAIL.min(left) };
            opened_gpu_fast(false, base, off, need, (off, marked, access))?
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            let left_u64 = left as u64;
            let marked = bytes.min(left_u64);
            let (gpu_va, sh_contig) = opened_gpu_fast(true, sec, off, marked, (off, marked, access))?;
            (gpu_va, sh_contig.min(left_u64))
        }
    };
    if gpu_va == 0 {
        return None;
    }
    if texture {
        TEXTURE_UNDER_BUFFER.hit();
    }
    slow_bind_idx(va, class_idx as usize, access);
    Some((gpu_va, contiguous, class_idx + 1))
}

/// The home a buffer at game address `game` lives in, as a resource (`home_parts`' lookup, part by
/// part): the innermost home when it is a buffer's, else an enclosing buffer home, else, under a
/// texture's home, the region's own memory up to that texture's end (a texture's home is no
/// buffer's: the bytes under it, as `gpu_at` answers). None where no buffer holds those bytes (a
/// card-only commit under a texture: its only home is the texture).
pub fn buffer_home(game: u64, access: Access) -> Option<GpuHome> {
    let va = game as usize;
    if let Some(h) = fast_gh_home(va, access, 0, 0) {
        return Some(h);
    }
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
    if let Some(h) = fast_gh_home(va, access, 0, 0) {
        return Some(h);
    }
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
    // A commit only the card uses, or a region already backed by card D3D12 heaps (the moved
    // write-only pool, card-backed uncached commits, moved graphics-heap/placeholder pieces):
    // never pass a D3D12 heap mapping to `OpenExistingHeapFromAddress`.
    if card_only
        || (home == Home::WriteOnlyPool && crate::card::pool_has_heaps())
        || (home == Home::Plain && crate::card::commit_on_card_at(base))
        || (matches!(home, Home::Placeholder | Home::Part) && crate::resources::on_card(va, 1))
    {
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
            let region_left = (base + size - va) as u64;
            let marked = bytes.min(region_left);
            let need = if marked != 0 { marked } else { SLAB_UNSIZED_TAIL.min(region_left) };
            let given = Some((off, marked, access));
            let (r, gpu_base, local_off, sh_contig) = opened_fast(false, base, off, need, given).or_else(|| {
                let dev = crate::card::device()?;
                let sb = slab_bytes();
                let made_ok = if let Some(sec_h) = crate::bufguard::section_for(base) {
                    let handle = windows::Win32::Foundation::HANDLE(sec_h as _);
                    if sb != 0 && size > sb && size >= (8 << 20) && section_by_view() {
                        opened_region_slab(base, size as u64, sb as u64, off, need, handle, &dev)
                    } else {
                        opened(false, base, || open_section_range(&dev, handle, 0, 0, size), size as u64, &dev, "from a guarded section's view", base).is_some()
                    }
                } else {
                    opened(false, base, || unsafe { dev.OpenExistingHeapFromAddress::<ID3D12Heap>(base as _) }.map(|h| (h, 0)), size as u64, &dev, "from address", base).is_some()
                };
                made_ok.then(|| opened_fast(false, base, off, need, given)).flatten()
            })?;
            let contiguous = sh_contig.min(region_left);
            Some(GpuHome {
                resource: r,
                offset: local_off,
                gpu: if gpu_base != 0 { gpu_base + local_off } else { 0 },
                contiguous,
                pc,
                used_marked_bytes: if access == Access::Unknown { 0 } else { marked.min(contiguous) },
            })
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            let contiguous = left as u64;
            let marked = bytes.min(contiguous);
            let given = Some((off, marked, access));
            let (r, gpu_base, local_off, sh_contig) = opened_fast(true, sec, off, marked, given).or_else(|| {
                let dev = crate::card::device()?;
                let (handle, pages) = {
                    let s = crate::state();
                    (s.pages.section_handle(sec)?, s.pages.section_pages(sec)?)
                };
                let sec_bytes = (pages as usize).saturating_mul(crate::PAGE);
                // When a split section part (e.g. `graphics heap part (cached)` after moving the
                // WC sub-parts to GPU_UPLOAD VRAM) covers only a 64 KiB-aligned sub-range of its
                // backing section, map and open ONLY `[part_sec_off, part_sec_off + size)` instead
                // of pinning the entire section in WDDM shared memory (~85 MiB saved).
                let sliced = if home == Home::Part
                    && section_by_view()
                    && !FAST_GH.load(std::sync::atomic::Ordering::Acquire).is_null()
                    && !FAST_GH_HAS_PC.load(std::sync::atomic::Ordering::Acquire)
                    && size < sec_bytes
                    && (size as u64) % 65_536 == 0
                {
                    crate::pages::view_at_cached(base)
                        .filter(|&(vsec, poff, vleft)| vsec == sec && vleft >= size && poff % 65_536 == 0 && poff + size as u64 <= sec_bytes as u64)
                        .map(|(_, poff, _)| (poff, size as u64))
                } else {
                    None
                };
                let out = if let Some((slice_off, slice_len)) = sliced {
                    opened_section_slice(
                        sec,
                        sec_bytes as u64,
                        slice_off,
                        slice_len,
                        || open_section_range(&dev, handle, slice_off, slice_len as usize, sec_bytes),
                        &dev,
                        "from a section part's view",
                        base,
                    )
                } else {
                    opened(true, sec, || open_section_range(&dev, handle, 0, 0, sec_bytes), pages * crate::PAGE as u64, &dev, "from a section's view", va)
                };
                if out.is_some() {
                    crate::ownership::note_opened_region(base, size);
                    changed(&[(base, size)]);
                }
                out.and_then(|_| opened_fast(true, sec, off, marked, given))
            })?;
            let contiguous = sh_contig.min(contiguous);
            if !FAST_GH_HAS_PC.load(std::sync::atomic::Ordering::Relaxed) {
                try_publish_fast_gh(va, sec);
            }
            Some(GpuHome {
                resource: r,
                offset: local_off,
                gpu: if gpu_base != 0 { gpu_base + local_off } else { 0 },
                contiguous,
                pc,
                used_marked_bytes: if access == Access::Unknown { 0 } else { marked.min(contiguous) },
            })
        }
    }
}

static TEXTURE_UNDER_BUFFER: host::Counter = host::Counter::new("mem: buffers asked at an address inside a texture's home (answered with the memory under it, not the texture)");
static COVERING_OVER_INNER: host::Counter = host::Counter::new("mem: homes covering a whole range past the inner home at its start (the region's or an enclosing one; console practice: a small resource inside a bigger buffer)");

/// Whether the PC memory region/slab or physical-page section backing `va` has already been opened
/// for the card via `OpenExistingHeapFromAddress` / `OpenExistingHeapFromFileMapping`.
pub(crate) fn is_opened(va: usize) -> bool {
    let Some(region) = crate::region_at(va) else { return false };
    match region.home {
        Home::Plain | Home::WriteOnlyPool => opened_fast(false, region.base, (va - region.base) as u64, 0, None).is_some(),
        Home::Placeholder | Home::Part => crate::pages::view_at_cached(va).is_some_and(|(sec, off, _)| opened_fast(true, sec, off, 0, None).is_some()),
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
    crate::coherent_mirror::note_non_bind_access(game as usize, len.max(1) as usize, access);
    covering(game, len, Some(access))
}

/// `home_covering` for a caller that uses the home within its own call (a view made over it):
/// the same home, counted and marked the same way, lent with no reference counted where it is
/// the graphics heap on mem's path with no lock (`fast_gh_home_lent`); every other home comes
/// with its counted reference inside.
pub fn home_covering_lent(game: u64, len: u64, access: Access) -> Option<HomeLent> {
    crate::coherent_mirror::note_non_bind_access(game as usize, len.max(1) as usize, access);
    if let Some(h) = fast_gh_home_lent(game as usize, access, len, len) {
        return Some(h);
    }
    covering(game, len, Some(access)).map(HomeLent::from)
}

/// `home_covering` among the registered and enclosing homes only: no PC memory is opened for the
/// card (the slow form), nothing counted as a bind (lane H: naming pages ahead).
pub fn registered_covering(game: u64, len: u64) -> Option<GpuHome> {
    covering(game, len, None)
}

/// Read-only lookup of an already-opened PC-memory home (`FAST_GH` or `OPENED_HEAPS`) covering
/// `[va, va + len)`: never opens a new heap, never marks `used`, and never triggers `note_gpu_write`.
/// Returns `(home, span_base, span_len, source_tag)`.
fn region_home_known(va: usize, len: u64) -> Option<(GpuHome, usize, usize, &'static str)> {
    let ptr = FAST_GH.load(std::sync::atomic::Ordering::Acquire);
    if !ptr.is_null() {
        // SAFETY: published `FastGraphicsHeap` instances stay alive in `FAST_GH_RETIRED`.
        if let Some((gh, off)) = unsafe { &*ptr }.find(va) {
            let left = (gh.size - off) as u64;
            if left >= len {
                let off64 = off as u64;
                let res_off = gh.res_off + off64;
                let pc = if gh.used.is_some() { gh.class_at(off as u32) + 1 } else { 0 };
                return Some((
                    GpuHome {
                        resource: gh.res.clone(),
                        offset: res_off,
                        gpu: gh.gpu_base + off64,
                        contiguous: left,
                        pc,
                        used_marked_bytes: 0,
                    },
                    gh.base,
                    gh.size,
                    "FAST_GH",
                ));
            }
        }
    }
    let (base, size, home, class_idx, card_only) = crate::region_meta_at(va)?;
    if card_only
        || !crate::card::has_device()
        || (home == Home::WriteOnlyPool && crate::card::pool_has_heaps())
    {
        return None;
    }
    let pc = class_idx + 1;
    match home {
        Home::Plain | Home::WriteOnlyPool => {
            let off = (va - base) as u64;
            let region_left = (base + size - va) as u64;
            let (r, gpu_base, local_off, sh_contig, sh_off, sh_size) = opened_fast_with_span(false, base, off, len, None)?;
            let contiguous = sh_contig.min(region_left);
            if contiguous < len {
                return None;
            }
            let span_base = base + sh_off as usize;
            let span_len = (sh_size as usize).min((base + size).saturating_sub(span_base));
            Some((
                GpuHome {
                    resource: r,
                    offset: local_off,
                    gpu: if gpu_base != 0 { gpu_base + local_off } else { 0 },
                    contiguous,
                    pc,
                    used_marked_bytes: 0,
                },
                span_base,
                span_len,
                "OPENED",
            ))
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            let (r, gpu_base, local_off, sh_contig) = opened_fast(true, sec, off, len, None)?;
            let contiguous = sh_contig.min(left as u64);
            if contiguous < len {
                return None;
            }
            Some((
                GpuHome {
                    resource: r,
                    offset: local_off,
                    gpu: if gpu_base != 0 { gpu_base + local_off } else { 0 },
                    contiguous,
                    pc,
                    used_marked_bytes: 0,
                },
                va,
                contiguous as usize,
                "OPENED",
            ))
        }
    }
}

/// `home_covering` among registered (`INNER`/`OUTER`) AND already-opened (`FAST_GH`/`OPENED_HEAPS`)
/// buffer homes: never opens new heaps, never marks `used`, and never triggers `note_gpu_write`.
pub fn known_covering(game: u64, len: u64) -> Option<GpuHome> {
    if let Some(h) = covering(game, len, None) {
        return Some(h);
    }
    region_home_known(game as usize, len).map(|(h, _, _, _)| h)
}

/// Non-poisoning directory lookup for `gfx::memdir::page_in`: checks `INNER`, `OUTER`, `FAST_GH`,
/// and `OPENED_HEAPS` (opening a slab/section on demand using `Access::Read` so read faults never
/// poison `o3`'s `gpu_written` tracking), returning `(home, span_base, span_len, source_tag)` so
/// the directory can eagerly name all 64 KiB pages of the resolved buffer span.
pub fn home_covering_for_dir(game: u64, len: u64) -> Option<(GpuHome, usize, usize, &'static str)> {
    let va = game as usize;
    let inner = INNER.read().unwrap().range(..=va).next_back().filter(|(b, e)| va < *b + e.len).map(|(&b, e)| (b, e.len, e.at(b, va)));
    if let Some((b, elen, h)) = inner {
        if h.is_buffer() && h.contiguous >= len {
            return Some((h, b, elen, "INNER"));
        }
    }
    let outer = OUTER
        .read()
        .unwrap()
        .iter()
        .find(|(b, e)| va >= *b && va as u64 + len <= (b + e.len) as u64)
        .and_then(|(b, e)| {
            let h = e.at(*b, va);
            h.is_buffer().then_some((*b, e.len, h))
        });
    if let Some((b, elen, h)) = outer {
        return Some((h, b, elen, "OUTER"));
    }
    if let Some(known) = region_home_known(va, len) {
        return Some(known);
    }
    let h = region_home(va, Access::Read, len).filter(|h| h.contiguous >= len)?;
    // Re-read the exact span from the now-opened entry (never guesses backwards past non-contiguous views).
    if let Some(known) = region_home_known(va, len) {
        return Some(known);
    }
    let span_len = h.contiguous as usize;
    Some((h, va, span_len, "OPENED"))
}

fn covering(game: u64, len: u64, access: Option<Access>) -> Option<GpuHome> {
    let va = game as usize;
    if let Some(a) = access {
        if let Some(h) = fast_gh_home(va, a, len, len) {
            return Some(h);
        }
    }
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

/// (lane I2) Bytes of PC memory opened as heaps for the card now (each live heap counted once
/// regardless of placed phase aliases): mem's part of the card's shared segment.
pub(crate) fn opened_bytes() -> u64 {
    let g = OPENED_HEAPS.read().unwrap();
    g.as_ref().map_or(0, |h| h.regions.values().chain(h.sections.values()).map(OpenedEntry::opened_bytes).sum())
}

/// Look up a `GPU_UPLOAD` (or `UPLOAD`) card heap covering `va` (`resources::PIECES`,
/// `card::POOL`, or `card::COMMITS`) using a zero-VRAM 64 KiB-shifted placed buffer alias
/// (`+64 KiB` or `+128 KiB`) so that `home.offset % elem == 0`.
/// Returns `None` if an inner registered home (e.g. a `Card` / `o3b` / `o3c` `DEFAULT` buffer)
/// shadows the card heap at `va`, so stale underlying heap bytes are never aliased.
fn aligned_card_heap(va: usize, elem: u64, reg_raw: Option<usize>) -> Option<GpuHome> {
    const STEP: u64 = 64 << 10;
    let (base, len, heap, buf_raw, gpu_upload) = crate::resources::piece_heap_at(va)
        .map(|(b, l, h, raw)| (b, l, h, raw, true))
        .or_else(|| crate::card::card_heap_at(va))?;
    if reg_raw.is_some_and(|raw| raw != buf_raw) {
        return None;
    }
    let local_off = (va - base) as u64;
    let total = len as u64;
    let phase = OpenedEntry::aligned_phase(local_off, elem, total)?;
    let shift = phase as u64 * STEP;
    let off = local_off - shift;
    let contiguous = total - local_off;
    let dev = crate::card::device0()?;
    let key = (dev.as_raw() as usize, heap.as_raw() as usize, phase as u8);
    if let Some((r, gpu)) = {
        let g = CARD_PHASE_ALIASES.read().unwrap();
        g.as_ref().and_then(|m| m.get(&key).map(|(r, gpu)| (r.0.clone(), *gpu)))
    } {
        return Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc: 0, used_marked_bytes: 0 });
    }
    let made = card_buffer_over_at(&dev, &heap, shift, total - shift, gpu_upload).ok()?;
    let made_gpu = unsafe { made.GetGPUVirtualAddress() };
    let (r, gpu) = {
        let mut g = CARD_PHASE_ALIASES.write().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        let entry = m.entry(key).or_insert_with(|| (Res(made), made_gpu));
        (entry.0 .0.clone(), entry.1)
    };
    Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc: 0, used_marked_bytes: 0 })
}

/// Look up a card heap or already-opened PC heap covering `game` using a 64 KiB-shifted placed
/// buffer alias (`+64 KiB` or `+128 KiB`) so that `home.offset % elem == 0`. Used when a
/// typed/structured view with a non-power-of-two element size (such as 12-byte `R32G32B32_FLOAT`)
/// starts at a byte offset not divisible by `elem` from heap byte 0.
pub fn aligned_home(game: u64, elem: u64) -> Option<GpuHome> {
    const STEP: u64 = 64 << 10;
    if elem <= 1 || !crate::card::has_device() {
        return None;
    }
    let va = game as usize;
    let reg_raw = registered_home(game).map(|h| h.resource.as_raw() as usize);
    if let Some(h) = aligned_card_heap(va, elem, reg_raw) {
        return Some(h);
    }
    // Never fall through to opened PC memory when a registered home (card / o3b / o3c / window)
    // shadows `va`.
    if reg_raw.is_some() {
        return None;
    }
    let (base, size, home, class_idx, card_only) = crate::region_meta_at(va)?;
    if card_only
        || (home == Home::WriteOnlyPool && crate::card::pool_has_heaps())
    {
        return None;
    }
    let pc = class_idx + 1;
    let (is_section, key, base_off, max_contiguous) = match home {
        Home::Plain | Home::WriteOnlyPool => (false, base, (va - base) as u64, (base + size - va) as u64),
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::pages::view_at_cached(va)?;
            (true, sec, off, left as u64)
        }
    };
    // If a slabbed region has no opened slab/bridge that can satisfy `elem` alignment at `base_off`
    // (including when `base_off` lies in the first 128 KiB of a non-zero slab and needs a 64/128 KiB
    // shift), open the slab or a small boundary-collar bridge first so `local_off >= shift` holds.
    if !is_section {
        let needs_open_or_bridge = {
            let g = OPENED_HEAPS.read().unwrap();
            match g.as_ref().and_then(|h| h.regions.get(&key)) {
                None => true,
                Some(entry) => entry.heap_covering_aligned(base_off, elem).is_none(),
            }
        };
        if needs_open_or_bridge {
            if let (Some(dev), Some(sec_h)) = (crate::card::device(), crate::bufguard::section_for(base)) {
                let sb = slab_bytes();
                if sb != 0 && size > sb && size >= (8 << 20) && section_by_view() {
                    let s0 = (base_off / sb as u64) as usize;
                    let anchor = if s0 > 0 && (base_off % sb as u64) < 2 * STEP {
                        base_off.saturating_sub(2 * STEP) & !(STEP - 1)
                    } else {
                        base_off
                    };
                    let need = (base_off - anchor).saturating_add(SLAB_UNSIZED_TAIL.min(max_contiguous));
                    let _ = opened_region_slab(base, size as u64, sb as u64, anchor, need, windows::Win32::Foundation::HANDLE(sec_h as _), &dev);
                }
            }
        }
    }
    // Fast read-only path once the covering heap and required phase alias already exist (no DEVICE lock / QI).
    if let Some((r, gpu, off, sh_contig)) = {
        let g = OPENED_HEAPS.read().unwrap();
        g.as_ref().and_then(|h| {
            let entry = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
            let (_, sh, phase) = entry.heap_covering_aligned(base_off, elem)?;
            let local_off = base_off - sh.region_off;
            let sh_contig = sh.region_off + sh.size - base_off;
            entry.used.mark(base_off, 0, Access::Read);
            let shift = phase as u64 * STEP;
            (sh.size > shift)
                .then(|| sh.phases[phase].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu, local_off - shift, sh_contig)))
                .flatten()
        })
    } {
        let contiguous = sh_contig.min(max_contiguous);
        return Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc, used_marked_bytes: 0 });
    }
    let dev = crate::card::device()?;
    let mut g = OPENED_HEAPS.write().unwrap();
    let h = g.as_mut()?;
    let mut new_raw: Option<(usize, u16, u8)> = None;
    let (r, gpu, off, sh_contig) = {
        let entry = if is_section { h.sections.get_mut(&key) } else { h.regions.get_mut(&key) }?;
        let (heap_idx, _, phase) = entry.heap_covering_aligned(base_off, elem)?;
        let sh = entry.heaps.get_mut(heap_idx as usize)?.as_mut()?;
        let local_off = base_off - sh.region_off;
        let sh_contig = sh.region_off + sh.size - base_off;
        let shift = phase as u64 * STEP;
        if sh.size <= shift {
            return None;
        }
        if sh.phases[phase].is_none() {
            let r = buffer_over_at(&dev, &sh.heap, shift, sh.size - shift).ok()?;
            let gpu = unsafe { r.GetGPUVirtualAddress() };
            new_raw = Some((r.as_raw() as usize, heap_idx, phase as u8));
            sh.phases[phase] = Some((Res(r), gpu));
        }
        let (r, gpu) = sh.phases[phase].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu))?;
        (r, gpu, local_off - shift, sh_contig)
    };
    if let Some((raw, heap_idx, phase)) = new_raw {
        h.by_res.insert(raw, (is_section, key, heap_idx, phase));
    }
    let contiguous = sh_contig.min(max_contiguous);
    Some(GpuHome { resource: r, offset: off, gpu: if gpu != 0 { gpu + off } else { 0 }, contiguous, pc, used_marked_bytes: 0 })
}

/// Read-only fast path for an already-opened heap/slab's phase-0 buffer, cached GPU base VA,
/// heap-local byte offset (`off - sh.region_off`), and remaining contiguous bytes in that heap.
#[inline]
fn opened_fast(
    is_section: bool,
    key: usize,
    off: u64,
    need_bytes: u64,
    given: Option<(u64, u64, Access)>,
) -> Option<(ID3D12Resource, u64, u64, u64)> {
    opened_fast_with_span(is_section, key, off, need_bytes, given).map(|(r, gpu, local_off, sh_contig, _, _)| (r, gpu, local_off, sh_contig))
}

#[inline]
fn opened_fast_with_span(
    is_section: bool,
    key: usize,
    off: u64,
    need_bytes: u64,
    given: Option<(u64, u64, Access)>,
) -> Option<(ID3D12Resource, u64, u64, u64, u64, u64)> {
    let g = OPENED_HEAPS.read().unwrap();
    let h = g.as_ref()?;
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
    let (_, sh) = e.heap_covering(off, need_bytes)?;
    if let Some((g_off, bytes, access)) = given {
        e.used.mark(g_off, bytes, access);
    }
    let local_off = off - sh.region_off;
    let sh_contig = sh.region_off + sh.size - off;
    sh.phases[0].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu, local_off, sh_contig, sh.region_off, sh.size))
}

/// Read-only fast path returning `(gpu_va, sh_contiguous)` of an already-opened heap/slab (no COM AddRef/Release).
#[inline]
fn opened_gpu_fast(
    is_section: bool,
    key: usize,
    off: u64,
    need_bytes: u64,
    given: (u64, u64, Access),
) -> Option<(u64, u64)> {
    let g = OPENED_HEAPS.read().unwrap();
    let h = g.as_ref()?;
    let e = if is_section { h.sections.get(&key) } else { h.regions.get(&key) }?;
    let (_, sh) = e.heap_covering(off, need_bytes)?;
    e.used.mark(given.0, given.1, given.2);
    let local_off = off - sh.region_off;
    let sh_contig = sh.region_off + sh.size - off;
    sh.phases[0].as_ref().map(|(_, gpu)| (if *gpu != 0 { *gpu + local_off } else { 0 }, sh_contig))
}

/// One opened region or section, for the report of what the card is given of it (`opened::report`).
pub(crate) struct OpenedSnap {
    /// A section's (`key` its id) or a region's (`key` its base).
    pub is_section: bool,
    pub key: usize,
    /// Private `(view_va, bytes)` views currently opened for this entry (empty when opened at the
    /// game's own address or by section handle).
    pub views: Vec<(usize, usize)>,
    /// `Some(n)` when opened lazily in slabs (`n` active slab heaps); `None` when opened whole.
    pub slab_heaps: Option<usize>,
    pub used: crate::opened::Snap,
}

/// Every opened heap with its pages' bits; `take_recent` starts their recent sets again.
pub(crate) fn opened_snapshot(take_recent: bool) -> Vec<OpenedSnap> {
    let g = OPENED_HEAPS.read().unwrap();
    let Some(h) = g.as_ref() else { return Vec::new() };
    let of = |is_section: bool, (key, e): (&usize, &OpenedEntry)| {
        let mut used = e.used.snap(take_recent);
        used.opened = e.opened_mask_words();
        let views = e.heaps.iter().flatten().filter(|sh| sh.view != 0).map(|sh| (sh.view, sh.size as usize)).collect();
        OpenedSnap { is_section, key: *key, views, slab_heaps: e.live_slab_count(), used }
    };
    h.regions.iter().map(|x| of(false, x)).chain(h.sections.iter().map(|x| of(true, x))).collect()
}

/// Our own views that sections/slabs are opened at for the card: (address, bytes).
pub(crate) fn opened_views() -> Vec<(usize, usize)> {
    let g = OPENED_HEAPS.read().unwrap();
    g.as_ref().map_or(Vec::new(), |h| {
        h.regions
            .values()
            .chain(h.sections.values())
            .flat_map(|e| e.heaps.iter().flatten())
            .filter(|sh| sh.view != 0)
            .map(|sh| (sh.view, sh.size as usize))
            .collect()
    })
}

/// Open the fixed on-demand slab (when `[off, off + need_bytes)` stays inside one slab) or an
/// exact 64 KiB-aligned cross-slab bridge heap (when it straddles a slab boundary) in section-backed
/// region `base` (`total_size` bytes, `slab_size` bytes per slab). Fixed slabs are never widened,
/// merged, or retired.
fn opened_region_slab(
    base: usize,
    total_size: u64,
    slab_size: u64,
    off: u64,
    need_bytes: u64,
    handle: windows::Win32::Foundation::HANDLE,
    dev: &ID3D12Device3,
) -> bool {
    if off >= total_size {
        return false;
    }
    unmap_retired();
    let page = crate::PAGE as u64;
    let need = need_bytes.max(1);
    let end_off = off.saturating_add(need).min(total_size);
    let req_s0 = (off / slab_size) as usize;
    let req_s1 = ((end_off - 1) / slab_size) as usize;
    let is_bridge = req_s0 != req_s1;

    let (region_off, heap_len) = {
        let mut g = OPENED_HEAPS.write().unwrap();
        let h = g.get_or_insert_with(Default::default);
        let pending = h.pending_spans.remove(&base).unwrap_or_default();
        let entry = h.regions.entry(base).or_insert_with(|| OpenedEntry::new_slabbed(total_size, slab_size, pending));
        if entry.heap_covering(off, need_bytes).is_some() {
            return true;
        }
        if entry.slab_size == 0 {
            return false;
        }
        if !is_bridge {
            let r_off = req_s0 as u64 * slab_size;
            let r_len = ((req_s0 + 1) as u64 * slab_size).min(total_size) - r_off;
            (r_off, r_len)
        } else {
            let mut b_off = off & !(page - 1);
            let mut b_end = end_off.next_multiple_of(page).min(total_size);
            // If a single pre-registered cross-slab buffer contains `[off, end_off)`, size the
            // bridge to cover that buffer whole (non-transitively: never merges adjacent slabs
            // or other buffers).
            if let Some(&(r_off, r_end)) = entry
                .registered_spans
                .iter()
                .filter(|&&(a, b)| a <= off && b >= end_off)
                .min_by_key(|&&(a, b)| b - a)
            {
                b_off = b_off.min(r_off);
                b_end = b_end.max(r_end.min(total_size));
            }
            // For a single-boundary crossing, ensure at least a `2 * SLAB_UNSIZED_TAIL` (512 KiB)
            // collar centered on the boundary so sequential unsized binds and `aligned_home` phase
            // shifts near that boundary reuse one small bridge.
            if req_s1 == req_s0 + 1 {
                let boundary = req_s1 as u64 * slab_size;
                b_off = b_off.min(boundary.saturating_sub(SLAB_UNSIZED_TAIL));
                b_end = b_end.max(boundary.saturating_add(SLAB_UNSIZED_TAIL).min(total_size));
            }
            (b_off, b_end - b_off)
        }
    };

    let made = open_section_range(dev, handle, region_off, heap_len as usize, total_size as usize)
        .and_then(|(heap, view)| match buffer_over_at(dev, &heap, 0, heap_len) {
            Ok(r) => {
                let gpu = unsafe { r.GetGPUVirtualAddress() };
                Ok((heap, view, r, gpu))
            }
            Err(e) => {
                drop(heap);
                if view != 0 {
                    VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).push(view);
                }
                Err(e)
            }
        });

    let (heap, view, r, gpu) = match made {
        Ok(x) => x,
        Err(e) => {
            if OPEN_FAILED.hit() <= 16 {
                let kind = if is_bridge { "bridge" } else { "slab" };
                host::log!("mem: {} KiB section {kind} at +{:#x} refused as a Direct3D 12 heap: {e}", heap_len >> 10, region_off);
            }
            return false;
        }
    };

    let heap_raw = {
        let mut g = OPENED_HEAPS.write().unwrap();
        let h = g.get_or_insert_with(Default::default);
        let entry = h.regions.entry(base).or_insert_with(|| OpenedEntry::new_slabbed(total_size, slab_size, Vec::new()));
        let already_covered = entry.heap_covering(off, need_bytes).is_some()
            || (!is_bridge && entry.slots.get(req_s0).is_some_and(|&idx| idx != u16::MAX));
        if already_covered {
            drop(g);
            drop(r);
            drop(heap);
            if view != 0 {
                VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).push(view);
            }
            unmap_retired();
            return true;
        }
        let Some(new_idx) = u16::try_from(entry.heaps.len()).ok() else {
            drop(g);
            drop(r);
            drop(heap);
            if view != 0 {
                VIEWS_TO_UNMAP.lock().unwrap_or_else(|e| e.into_inner()).push(view);
            }
            unmap_retired();
            return false;
        };
        let heap_raw = heap.as_raw();
        let raw = r.as_raw() as usize;
        entry.heaps.push(Some(OpenedHeap {
            heap,
            region_off,
            size: heap_len,
            phases: [Some((Res(r), gpu)), None, None],
            view,
        }));
        if !is_bridge {
            entry.slots[req_s0] = new_idx;
        } else {
            entry.bridges.push((region_off, region_off + heap_len, new_idx));
        }
        h.by_res.insert(raw, (false, base, new_idx, 0));
        heap_raw
    };
    OPENED.hit();
    if is_bridge {
        SECTION_SLAB_BRIDGES.hit();
    }
    let slab_va = base + region_off as usize;
    let kind = if is_bridge { "bridge" } else { "slab" };
    host::log!(
        "mem: opened heap {:p} from a guarded section's {kind} view at VA {slab_va:#x}, {} KiB ({heap_len} bytes)",
        heap_raw,
        heap_len >> 10
    );
    crate::ownership::note_opened_region(slab_va, heap_len as usize);
    changed(&[(slab_va, heap_len as usize)]);
    true
}

/// Open a 64 KiB-aligned sub-range `[slice_off, slice_off + slice_len)` of section `key`
/// (`total_size` bytes) as a single `ID3D12Heap` + placed buffer so unreferenced parts of a split
/// section (e.g. VRAM-migrated sub-parts of the graphics heap) are never pinned in WDDM shared RAM.
fn opened_section_slice(
    key: usize,
    total_size: u64,
    slice_off: u64,
    slice_len: u64,
    open: impl FnOnce() -> windows::core::Result<(ID3D12Heap, usize)>,
    dev: &ID3D12Device3,
    source: &str,
    va: usize,
) -> Option<(ID3D12Resource, u64)> {
    unmap_retired();
    let mut g = OPENED_HEAPS.write().unwrap();
    let h = g.get_or_insert_with(Default::default);
    if let Some(e) = h.sections.get(&key) {
        if let Some((_, sh)) = e.heap_covering(slice_off, slice_len) {
            return sh.phases[0].as_ref().map(|(r, gpu)| (r.0.clone(), *gpu));
        }
    }
    let made = open().and_then(|(heap, view)| match buffer_over_at(dev, &heap, 0, slice_len) {
        Ok(r) => {
            let gpu = unsafe { r.GetGPUVirtualAddress() };
            Ok((heap, view, r, gpu))
        }
        Err(e) => {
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
            host::log!(
                "mem: opened sliced heap {:p} {source} at VA {va:#x}, {} MB ({slice_len} of {} MB section at +{:#x})",
                heap.as_raw(),
                slice_len >> 20,
                total_size >> 20,
                slice_off
            );
            let raw = r.as_raw() as usize;
            let item = OpenedHeap {
                heap,
                region_off: slice_off,
                size: slice_len,
                phases: [Some((Res(r.clone()), gpu)), None, None],
                view,
            };
            let heap_idx = if let Some(entry) = h.sections.get_mut(&key) {
                let idx = entry.heaps.len() as u16;
                entry.heaps.push(Some(item));
                entry.bridges.push((slice_off, slice_off + slice_len, idx));
                idx
            } else {
                h.sections.insert(key, OpenedEntry::new_range(total_size, item));
                0
            };
            h.by_res.insert(raw, (true, key, heap_idx, 0));
            drop(g);
            Some((r, gpu))
        }
        Err(e) => {
            if OPEN_FAILED.hit() <= 16 {
                host::log!("mem: {} MiB section slice refused as a Direct3D 12 heap: {e}", slice_len >> 20);
            }
            None
        }
    }
}

/// The buffer and cached GPU VA over a whole-opened heap, opening it at the first ask.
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
        return e.heaps.first().and_then(|x| x.as_ref()).and_then(|sh| sh.phases[0].as_ref()).map(|(r, gpu)| (r.0.clone(), *gpu));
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
            if !is_section {
                h.pending_spans.remove(&key);
            }
            let m = if is_section { &mut h.sections } else { &mut h.regions };
            m.insert(key, OpenedEntry::new_whole(OpenedHeap { heap, region_off: 0, size, phases: [Some((Res(r.clone()), gpu)), None, None], view }));
            h.by_res.insert(raw, (is_section, key, 0, 0));
            drop(g);
            if !is_section {
                crate::ownership::note_opened_region(key, size as usize);
                changed(&[(key, size as usize)]);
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

fn card_buffer_over_at(dev: &ID3D12Device, heap: &ID3D12Heap, heap_offset: u64, size: u64, gpu_upload: bool) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if gpu_upload { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = if gpu_upload { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_GENERIC_READ };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreatePlacedResource(heap, heap_offset, &desc, state, None, &mut r)? };
    Ok(r.unwrap())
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
        let _serial = crate::serial();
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

    /// WS2.4 + I4: `reads()` records into sharded lock-free cells without calling
    /// `host::meter::count` per bind, and `flush_read_meters()` publishes exact monotonic deltas
    /// under the renamed declared-bytes meter names across multiple threads and multiple flushes.
    #[test]
    fn reads_flushes_exact_multithreaded_deltas_to_renamed_meters() {
        let _serial = crate::serial();
        let k = crate::class_index("coherent pool");
        let pc = (k + 1) as u8;
        let bind_name = read_meter_name(k, Use::Bind);
        let view_name = read_meter_name(k, Use::View);
        assert_eq!(bind_name, "mem: declared bytes of PC-memory binds: coherent pool");
        assert_eq!(view_name, "mem: declared bytes of PC-memory views: coherent pool");

        // Drain any counts from earlier tests first.
        flush_read_meters();
        let bind0 = host::meter::count_total(bind_name);
        let view0 = host::meter::count_total(view_name);

        // Round 1: 4 concurrent threads performing binds and views.
        let threads1: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        reads(pc, 128, Use::Bind);
                    }
                    for _ in 0..100 {
                        reads(pc, 512, Use::View);
                    }
                    // Card-homed (pc == 0) is never counted.
                    reads(0, 4096, Use::Bind);
                })
            })
            .collect();
        for h in threads1 {
            h.join().unwrap();
        }

        // Before flush, `reads()` must not have pushed directly into `host::meter`.
        assert_eq!(host::meter::count_total(bind_name), bind0);
        assert_eq!(host::meter::count_total(view_name), view0);

        flush_read_meters();
        let r1_bind = 4 * 200 * 128;
        let r1_view = 4 * 100 * 512;
        assert_eq!(host::meter::count_total(bind_name), bind0 + r1_bind);
        assert_eq!(host::meter::count_total(view_name), view0 + r1_view);

        // Repeated flush with no new reads publishes zero delta.
        flush_read_meters();
        assert_eq!(host::meter::count_total(bind_name), bind0 + r1_bind);
        assert_eq!(host::meter::count_total(view_name), view0 + r1_view);

        // Round 2: 3 more concurrent threads, followed by a second flush.
        let threads2: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        reads(pc, 64, Use::Bind);
                    }
                    for _ in 0..25 {
                        reads(pc, 256, Use::View);
                    }
                })
            })
            .collect();
        for h in threads2 {
            h.join().unwrap();
        }
        flush_read_meters();
        let r2_bind = 3 * 50 * 64;
        let r2_view = 3 * 25 * 256;
        assert_eq!(host::meter::count_total(bind_name), bind0 + r1_bind + r2_bind);
        assert_eq!(host::meter::count_total(view_name), view0 + r1_view + r2_view);
    }
}
