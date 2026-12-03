//! Two-tier `GPU_UPLOAD` (ReBAR VRAM) shadow for `coherent pool` Vertex/Index Buffer binds
//! (`IASetVertexBuffers` / `IASetIndexBuffer`, `Use::Bind`, `Access::Read`).
//!
//! Coherent-pool GPU read traffic is dominated by VB/IB binds over a modest working set of
//! 64 KiB pages, while `Access::Unknown` (GPU query/timestamp cells) and `Access::Write` live on
//! separate pages.
//!
//! Architecture & lifetime invariants:
//! - **Strict permanent blacklist**: any 64 KiB page that ever sees `Access::Write` or
//!   `Access::Unknown` (GPU sync cells / timestamp resolves / UAVs) is permanently excluded from
//!   shadowing (and evicted immediately if already shadowed), keeping CPU-polled GPU writes 100%
//!   coherent in PC memory.
//! - **Static Tier (`24 MiB` `GPU_UPLOAD` pool = 384 × 64 KiB slots)**:
//!   Clean section-backed `coherent pool` VB/IB pages are armed with `PAGE_READONLY` **before**
//!   copying into dedicated GDDR6 VRAM (closing any concurrent-write TOCTOU window under
//!   `MIRROR.lock()`). A rare CPU write triggers our VEH to restore `PAGE_READWRITE` and mark the
//!   page dirty. If a dirty page's static slot has no in-flight GPU readers at `flush()`, it is
//!   re-armed `PAGE_READONLY` before copying; if an earlier submission is still reading that slot,
//!   only modified 8-byte runs (diffed against the CPU snapshot) are flushed so untouched live
//!   bytes are never overwritten, and the page promotes immediately to the Dynamic Tier while its
//!   old slot retires until its GPU fence completes.
//! - **Dynamic Tier (up to 4 × `8 MiB` per-list, fence-retired `GPU_UPLOAD` ring blocks)**:
//!   Pages that fault for write `> 3×/sec`, pages modified while in flight, non-section regions,
//!   or non-contiguous multi-page spans serve through per-list dynamic ring slices capped at
//!   `MAX_DYN_SLICE_BYTES` (64 KiB) with per-list `(va, len)` deduplication. Slices are tracked
//!   strictly per recording command list (`list_id`): `flush(fence, value, list_ids)` copies and
//!   fence-retires **only** the slices belonging to `list_ids` on the submitting queue, so a
//!   submit on another queue (e.g. Compute) can never prematurely flush or recycle a `DynBlock`
//!   still referenced by an open or in-flight Direct command list. Re-executed lists
//!   (`allow_dynamic == false`) bypass the dynamic ring.
//!
//! Default ON on hardware `D3D12_HEAP_TYPE_GPU_UPLOAD` GPUs; disable with
//! `VICTORY_MEM_COHERENT_MIRROR=0`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Once, RwLock};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows::Win32::System::Memory::{
    VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_PROTECTION_FLAGS,
    PAGE_READONLY, PAGE_READWRITE,
};

const PAGE: usize = crate::PAGE;
const STATIC_SLOTS: usize = 384; // 24 MiB
const STATIC_BYTES: usize = STATIC_SLOTS * PAGE;
const DYN_BLOCK_BYTES: usize = 8 << 20; // 8 MiB per block
const MAX_DYN_BLOCKS: usize = 4; // 32 MiB ceiling
const DYN_ALIGN: usize = 256;
/// Hard cap on per-bind dynamic copies (64 KiB): avoids copying ~1 MiB shared ring VB/IBs on
/// every bind (which burned multi-GB/s CPU memcpy bandwidth and thrashed the 32 MiB ring).
const MAX_DYN_SLICE_BYTES: usize = 64 << 10;
const MAX_STATIC_MULTI_PAGES: usize = 32; // up to 2 MiB contiguous static run
const DYNAMIC_PROMOTE_FAULTS_PER_SEC: u32 = 3;

static BOUNDS_LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static BOUNDS_HI: AtomicUsize = AtomicUsize::new(0);
static HAS_ARMED_STATIC: AtomicBool = AtomicBool::new(false);
static ANY_STATIC_DIRTY: AtomicBool = AtomicBool::new(false);
static HAS_LIST_REFS: AtomicBool = AtomicBool::new(false);
static VEH_INSTALLED: Once = Once::new();

static STATIC_HITS: host::Counter =
    host::Counter::new("mem: coherent_mirror static VB/IB binds served from VRAM");
static STATIC_PAGES_ADDED: host::Counter =
    host::Counter::new("mem: coherent_mirror 64 KiB pages shadowed in static VRAM pool");
static STATIC_WRITE_FAULTS: host::Counter =
    host::Counter::new("mem: coherent_mirror static page CPU write faults caught");
static STATIC_FLUSHED_PAGES: host::Counter =
    host::Counter::new("mem: coherent_mirror dirty static 64 KiB pages flushed to VRAM");
static STATIC_DIFF_FLUSHES: host::Counter = host::Counter::new(
    "mem: coherent_mirror dirty static pages diff-flushed while prior GPU reads in flight",
);
static RACED_WRITE_FAULTS: host::Counter = host::Counter::new(
    "mem: coherent_mirror write faults on a page another thread had made writable meanwhile (the write tried again)",
);
static PROMOTED_DYNAMIC: host::Counter = host::Counter::new(
    "mem: coherent_mirror hot-written pages promoted to dynamic ring (zero future faults)",
);
static DYNAMIC_HITS: host::Counter =
    host::Counter::new("mem: coherent_mirror dynamic VB/IB binds served from VRAM ring");
static DYNAMIC_DEDUP_HITS: host::Counter = host::Counter::new(
    "mem: coherent_mirror dynamic VB/IB binds deduplicated within the same command list",
);
static DYNAMIC_SKIPPED_LARGE: host::Counter = host::Counter::new(
    "mem: coherent_mirror dynamic VB/IB binds skipped (exceeded 64 KiB slice cap)",
);
static DYNAMIC_BYTES: host::Counter =
    host::Counter::new("mem: coherent_mirror dynamic VB/IB bytes flushed to VRAM ring");
static BLACKLISTED_PAGES: host::Counter = host::Counter::new(
    "mem: coherent_mirror 64 KiB pages permanently blacklisted on Write/Unknown access",
);

#[derive(Clone, Copy)]
struct RegionSpan {
    base: usize,
    size: usize,
    section_backed: bool,
}

#[derive(Default)]
struct StaticSlotMeta {
    used: bool,
    retired: bool,
    live_lists: usize,
    owners: Vec<(ID3D12Fence, u64)>,
}

impl StaticSlotMeta {
    fn prune_owners(&mut self) {
        self.owners
            .retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
    }

    fn has_inflight_gpu(&mut self) -> bool {
        self.prune_owners();
        !self.owners.is_empty()
    }

    fn attach_owner(&mut self, fence: &ID3D12Fence, value: u64) {
        if let Some((_, v)) = self.owners.iter_mut().find(|(f, _)| f == fence) {
            *v = (*v).max(value);
        } else {
            self.owners.push((fence.clone(), value));
        }
    }
}

struct StaticPool {
    _heap: ID3D12Heap,
    _res: ID3D12Resource,
    cpu: usize,
    gpu: u64,
    slots: Vec<StaticSlotMeta>,
}
unsafe impl Send for StaticPool {}

impl StaticPool {
    fn reclaim_retired(&mut self) {
        for s in &mut self.slots {
            if s.retired {
                s.prune_owners();
                if s.live_lists == 0 && s.owners.is_empty() {
                    s.used = false;
                    s.retired = false;
                }
            }
        }
    }

    fn find_contiguous_slots(&self, need: usize) -> Option<usize> {
        let mut run = 0usize;
        for (i, s) in self.slots.iter().enumerate() {
            if !s.used {
                run += 1;
                if run == need {
                    return Some(i + 1 - need);
                }
            } else {
                run = 0;
            }
        }
        None
    }
}

struct StaticPage {
    slot: usize,
    armed: bool,
    dirty: bool,
    window_start: Instant,
    faults_in_window: u32,
    /// CPU-cached copy of the last bytes written into `pool.cpu + slot * PAGE`, enabling
    /// sub-page diff flushes if a write occurs while an earlier GPU submission still reads `slot`.
    snapshot: Vec<u8>,
}

struct DynBlock {
    _heap: ID3D12Heap,
    _res: ID3D12Resource,
    cpu: usize,
    gpu: u64,
    len: usize,
    used: usize,
    gen: u64,
    /// Number of currently recording (unsubmitted) command lists holding slices in this block.
    live_lists: usize,
    owners: Vec<(ID3D12Fence, u64)>,
}
unsafe impl Send for DynBlock {}

impl DynBlock {
    fn is_free(&mut self) -> bool {
        self.owners
            .retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
        self.live_lists == 0 && self.owners.is_empty()
    }

    fn attach_owner(&mut self, fence: &ID3D12Fence, value: u64) {
        if let Some((_, v)) = self.owners.iter_mut().find(|(f, _)| f == fence) {
            *v = (*v).max(value);
        } else {
            self.owners.push((fence.clone(), value));
        }
    }
}

struct PendingDynCopy {
    va: usize,
    len: usize,
    block: usize,
    off: usize,
}

#[derive(Default)]
struct ListDynState {
    copies: Vec<PendingDynCopy>,
    blocks: Vec<usize>,
}

#[derive(Default)]
struct Mirror {
    regions: Vec<RegionSpan>,
    blacklisted: HashSet<usize>,
    dynamic_pages: HashSet<usize>,
    static_pool: Option<StaticPool>,
    static_pages: HashMap<usize, StaticPage>,
    static_by_list: HashMap<usize, Vec<usize>>,
    submitted_static_slots: HashMap<usize, Vec<usize>>,
    dyn_blocks: Vec<DynBlock>,
    dyn_cur: Option<usize>,
    dyn_by_list: HashMap<usize, ListDynState>,
    submitted_dyn_blocks: HashMap<usize, Vec<(usize, u64)>>,
    /// Test-only: allow `UPLOAD` heap fallback on WARP.
    #[cfg(test)]
    allow_upload_fallback: bool,
    #[cfg(test)]
    test_dev: Option<ID3D12Device>,
}

impl Mirror {
    fn sync_flags(&self) {
        HAS_ARMED_STATIC.store(
            self.static_pages.values().any(|sp| sp.armed),
            Ordering::Release,
        );
        ANY_STATIC_DIRTY.store(
            self.static_pages.values().any(|sp| sp.dirty),
            Ordering::Release,
        );
        HAS_LIST_REFS.store(
            !self.dyn_by_list.is_empty()
                || !self.submitted_dyn_blocks.is_empty()
                || !self.static_by_list.is_empty()
                || !self.submitted_static_slots.is_empty(),
            Ordering::Release,
        );
    }

    fn record_static_bind(&mut self, list_id: usize, base_slot: usize, num_pages: usize) {
        if list_id == 0 {
            return;
        }
        let Some(pool) = self.static_pool.as_mut() else {
            return;
        };
        let entry = self.static_by_list.entry(list_id).or_default();
        for k in 0..num_pages {
            let s = base_slot + k;
            if !entry.contains(&s) {
                entry.push(s);
                pool.slots[s].live_lists += 1;
            }
        }
        HAS_LIST_REFS.store(true, Ordering::Release);
    }
}

// SAFETY: `Mirror` holds free-threaded D3D12 COM objects and plain metadata; all mutations
// run under `MIRROR.write()` while concurrent shared readers hold `MIRROR.read()`.
unsafe impl Send for Mirror {}
unsafe impl Sync for Mirror {}

static MIRROR: RwLock<Option<Mirror>> = RwLock::new(None);

fn enabled() -> bool {
    #[cfg(test)]
    {
        return std::env::var("VICTORY_MEM_COHERENT_MIRROR").as_deref() != Ok("0");
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_MEM_COHERENT_MIRROR").as_deref() != Ok("0"))
    }
}

fn recompute_bounds(regions: &[RegionSpan]) {
    if regions.is_empty() {
        BOUNDS_LO.store(usize::MAX, Ordering::Relaxed);
        BOUNDS_HI.store(0, Ordering::Release);
        return;
    }
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for r in regions {
        lo = lo.min(r.base);
        hi = hi.max(r.base.saturating_add(r.size));
    }
    BOUNDS_LO.store(lo, Ordering::Relaxed);
    BOUNDS_HI.store(hi, Ordering::Release);
}

#[inline(always)]
fn in_bounds(va: usize, len: usize) -> bool {
    let hi = BOUNDS_HI.load(Ordering::Acquire);
    if hi == 0 {
        return false;
    }
    let lo = BOUNDS_LO.load(Ordering::Relaxed);
    va >= lo && va.saturating_add(len) <= hi
}

fn install_veh_once() {
    VEH_INSTALLED.call_once(|| {
        unsafe { AddVectoredExceptionHandler(1, Some(coherent_mirror_veh)) };
    });
}

/// Whether the page at `va` is committed and writable now.
fn writable_now(va: usize) -> bool {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of our own address space into a struct of ours.
    let got = unsafe { VirtualQuery(Some(va as *const _), &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    got != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// The armed static page `page` took a write: writable again, dirty, counted. False when the
/// mirror holds no armed record of the page.
fn serve_static_write_fault(page: usize) -> bool {
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else {
        return false;
    };
    let Some(sp) = m.static_pages.get_mut(&page) else {
        return false;
    };
    if !sp.armed {
        return false;
    }
    let mut old = PAGE_PROTECTION_FLAGS(0);
    if unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old) }.is_err() {
        return false;
    }
    sp.armed = false;
    sp.dirty = true;
    let now = Instant::now();
    if now.saturating_duration_since(sp.window_start) >= Duration::from_secs(1) {
        sp.window_start = now;
        sp.faults_in_window = 1;
    } else {
        sp.faults_in_window = sp.faults_in_window.saturating_add(1);
    }
    ANY_STATIC_DIRTY.store(true, Ordering::Release);
    STATIC_WRITE_FAULTS.hit();
    true
}

unsafe extern "system" fn coherent_mirror_veh(ep: *mut EXCEPTION_POINTERS) -> i32 {
    if ep.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*(*ep).ExceptionRecord };
    if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // Only handle write faults (`ExceptionInformation[0] == 1`).
    if rec.ExceptionInformation[0] != 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_va = rec.ExceptionInformation[1];
    if !in_bounds(fault_va, 1) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let page = fault_va & !(PAGE - 1);
    if HAS_ARMED_STATIC.load(Ordering::Acquire) && serve_static_write_fault(page) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // Not an armed page of ours now. A second thread that faulted on the same read-only page
    // comes here once the first thread's fault is served (the wait for `MIRROR` is where it
    // stood meanwhile), and so does a write that faulted just before the page left the static
    // tier (promotion, blacklist, the region's end): each of those made the page writable
    // before it let the lock go. The write is tried again; passed on as not ours, it ended the
    // run as an access violation nobody handled.
    if writable_now(fault_va) {
        RACED_WRITE_FAULTS.hit();
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// Register a newly allocated `"coherent pool"` region so VB/IB binds inside it can be shadowed.
pub(crate) fn register_region(base: usize, size: usize, section_backed: bool) {
    if size == 0 || !enabled() {
        return;
    }
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Mirror::default);
    if !m.regions.iter().any(|r| r.base == base && r.size == size) {
        m.regions.push(RegionSpan {
            base,
            size,
            section_backed,
        });
        recompute_bounds(&m.regions);
    }
}

/// Unregister a freed `"coherent pool"` region and restore `PAGE_READWRITE` on any armed pages
/// BEFORE `VirtualFree` runs.
pub(crate) fn unregister_region(base: usize, size: usize) {
    if !in_bounds(base, 1) {
        return;
    }
    let end = base.saturating_add(size);
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    m.regions
        .retain(|r| r.base + r.size <= base || r.base >= end);
    recompute_bounds(&m.regions);
    let evict: Vec<usize> = m
        .static_pages
        .keys()
        .copied()
        .filter(|&p| p >= base && p < end)
        .collect();
    for p in evict {
        if let Some(sp) = m.static_pages.remove(&p) {
            if sp.armed {
                let mut old = PAGE_PROTECTION_FLAGS(0);
                let _ = unsafe { VirtualProtect(p as *const _, PAGE, PAGE_READWRITE, &mut old) };
            }
            if let Some(pool) = m.static_pool.as_mut() {
                pool.slots[sp.slot].retired = true;
            }
        }
    }
    if let Some(pool) = m.static_pool.as_mut() {
        pool.reclaim_retired();
    }
    m.dynamic_pages.retain(|&p| p < base || p >= end);
    m.blacklisted.retain(|&p| p < base || p >= end);
    for ls in m.dyn_by_list.values_mut() {
        ls.copies.retain(|c| c.va + c.len <= base || c.va >= end);
    }
    m.sync_flags();
}

/// Permanently blacklist every 64 KiB page in `[va, va + len)` when `Access::Write` or
/// `Access::Unknown` (GPU sync cells / timestamp resolves / UAVs) touches a `coherent pool` range.
#[inline]
pub(crate) fn note_non_bind_access(va: usize, len: usize, access: crate::Access) {
    if matches!(access, crate::Access::Read) || !in_bounds(va, 1) {
        return;
    }
    note_non_bind_access_slow(va, len);
}

#[cold]
fn note_non_bind_access_slow(va: usize, len: usize) {
    let span = len.max(1);
    let p0 = va & !(PAGE - 1);
    let p1 = va.saturating_add(span - 1) & !(PAGE - 1);
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    let mut p = p0;
    loop {
        if m.blacklisted.insert(p) {
            BLACKLISTED_PAGES.hit();
        }
        if let Some(sp) = m.static_pages.remove(&p) {
            if sp.armed {
                let mut old = PAGE_PROTECTION_FLAGS(0);
                let _ = unsafe { VirtualProtect(p as *const _, PAGE, PAGE_READWRITE, &mut old) };
            }
            if let Some(pool) = m.static_pool.as_mut() {
                // Keep slot retired until all live lists and GPU owners finish reading it.
                pool.slots[sp.slot].retired = true;
            }
        }
        m.dynamic_pages.remove(&p);
        if p >= p1 {
            break;
        }
        p = p.saturating_add(PAGE);
    }
    if let Some(pool) = m.static_pool.as_mut() {
        pool.reclaim_retired();
    }
    m.sync_flags();
}

/// Discard unsubmitted slices and clear rerun tracking when a command list is reset or destroyed.
pub fn discard_list(list_id: usize) {
    if list_id == 0 || !HAS_LIST_REFS.load(Ordering::Acquire) {
        return;
    }
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    if let Some(ls) = m.dyn_by_list.remove(&list_id) {
        for b_idx in ls.blocks {
            if let Some(b) = m.dyn_blocks.get_mut(b_idx) {
                b.live_lists = b.live_lists.saturating_sub(1);
            }
        }
    }
    m.submitted_dyn_blocks.remove(&list_id);
    if let Some(slots) = m.static_by_list.remove(&list_id) {
        if let Some(pool) = m.static_pool.as_mut() {
            for s in slots {
                pool.slots[s].live_lists = pool.slots[s].live_lists.saturating_sub(1);
            }
            pool.reclaim_retired();
        }
    }
    m.submitted_static_slots.remove(&list_id);
    m.sync_flags();
}

fn device_and_heap_type(_m: &Mirror) -> Option<(ID3D12Device, D3D12_HEAP_TYPE)> {
    #[cfg(test)]
    if let Some(dev) = _m.test_dev.as_ref() {
        let ty = crate::card::upload_heap_type(dev);
        if ty == D3D12_HEAP_TYPE_GPU_UPLOAD || _m.allow_upload_fallback {
            return Some((dev.clone(), ty));
        }
        return None;
    }
    let dev = crate::card::device0()?;
    let ty = crate::card::upload_heap_type(&dev);
    #[cfg(test)]
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD && !_m.allow_upload_fallback {
        return None;
    }
    #[cfg(not(test))]
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        return None;
    }
    Some((dev, ty))
}

fn alloc_dynamic_slice(m: &mut Mirror, list_id: usize, va: usize, len: usize) -> Option<u64> {
    if list_id == 0 {
        return None;
    }
    if len > MAX_DYN_SLICE_BYTES {
        DYNAMIC_SKIPPED_LARGE.hit();
        return None;
    }
    // Deduplicate identical `(va, len)` binds within the same recording list: D3D12 only reads
    // the buffer bytes once `ExecuteCommandLists` runs, so both binds observe identical data.
    if let Some(ls) = m.dyn_by_list.get(&list_id) {
        if let Some(existing) = ls.copies.iter().find(|c| c.va == va && c.len == len) {
            if let Some(b) = m.dyn_blocks.get(existing.block) {
                DYNAMIC_DEDUP_HITS.hit();
                return Some(b.gpu + existing.off as u64);
            }
        }
    }
    let aligned = len.next_multiple_of(DYN_ALIGN);
    if aligned > DYN_BLOCK_BYTES {
        return None;
    }
    if let Some(i) = m.dyn_cur {
        let b = &mut m.dyn_blocks[i];
        let off = b.used.next_multiple_of(DYN_ALIGN);
        if off + aligned <= b.len {
            b.used = off + aligned;
            let gpu = b.gpu + off as u64;
            let ls = m.dyn_by_list.entry(list_id).or_default();
            if !ls.blocks.contains(&i) {
                ls.blocks.push(i);
                b.live_lists += 1;
            }
            ls.copies.push(PendingDynCopy {
                va,
                len,
                block: i,
                off,
            });
            HAS_LIST_REFS.store(true, Ordering::Release);
            DYNAMIC_HITS.hit();
            return Some(gpu);
        }
    }
    let idx = match (0..m.dyn_blocks.len())
        .find(|&i| Some(i) != m.dyn_cur && m.dyn_blocks[i].len >= aligned && m.dyn_blocks[i].is_free())
        .or_else(|| m.dyn_cur.filter(|&i| m.dyn_blocks[i].len >= aligned && m.dyn_blocks[i].is_free()))
    {
        Some(i) => {
            m.dyn_blocks[i].used = 0;
            m.dyn_blocks[i].gen = m.dyn_blocks[i].gen.wrapping_add(1);
            i
        }
        None => {
            if m.dyn_blocks.len() >= MAX_DYN_BLOCKS {
                return None;
            }
            let (dev, ty) = device_and_heap_type(m)?;
            let (heap, res, cpu, _) = crate::card::make_heap(
                &dev,
                ty,
                DYN_BLOCK_BYTES,
                D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            )
            .ok()?;
            let gpu = unsafe { res.GetGPUVirtualAddress() };
            m.dyn_blocks.push(DynBlock {
                _heap: heap,
                _res: res,
                cpu,
                gpu,
                len: DYN_BLOCK_BYTES,
                used: 0,
                gen: 1,
                live_lists: 0,
                owners: Vec::new(),
            });
            m.dyn_blocks.len() - 1
        }
    };
    let b = &mut m.dyn_blocks[idx];
    b.used = aligned;
    m.dyn_cur = Some(idx);
    let gpu = b.gpu;
    let ls = m.dyn_by_list.entry(list_id).or_default();
    if !ls.blocks.contains(&idx) {
        ls.blocks.push(idx);
        b.live_lists += 1;
    }
    ls.copies.push(PendingDynCopy {
        va,
        len,
        block: idx,
        off: 0,
    });
    HAS_LIST_REFS.store(true, Ordering::Release);
    DYNAMIC_HITS.hit();
    Some(gpu)
}

/// Resolve a `coherent pool` Vertex/Index Buffer bind `[addr, addr + bytes)` (`Use::Bind`,
/// `Access::Read`) onto its VRAM shadow GPU VA for recording command list `list_id`.
///
/// Pass `allow_dynamic = false` for lists known to re-execute without a reset (so they never bind
/// fence-retired dynamic ring slices). Returns `None` immediately (< 1 ns) if `addr` is outside
/// any `coherent pool` region or touches a blacklisted (`Write`/`Unknown`) page.
#[inline]
pub fn bind_vb_ib(list_id: usize, allow_dynamic: bool, addr: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 {
        return None;
    }
    let va = addr as usize;
    let len = bytes as usize;
    if !in_bounds(va, len) {
        return None;
    }
    bind_vb_ib_slow(list_id, allow_dynamic, va, len)
}

fn bind_vb_ib_slow(list_id: usize, allow_dynamic: bool, va: usize, len: usize) -> Option<u64> {
    let p0 = va & !(PAGE - 1);
    let p1 = (va + len - 1) & !(PAGE - 1);
    let num_pages = (p1 - p0) / PAGE + 1;

    // Shared-read fast path: rejects out-of-region and blacklisted ranges and serves already-bound
    // clean contiguous static hits across concurrent render threads without taking `MIRROR.write()`.
    {
        let g = MIRROR.read().unwrap_or_else(|e| e.into_inner());
        let m = g.as_ref()?;
        let reg = m
            .regions
            .iter()
            .copied()
            .find(|r| va >= r.base && va.saturating_add(len) <= r.base.saturating_add(r.size))?;
        for k in 0..num_pages {
            if m.blacklisted.contains(&(p0 + k * PAGE)) {
                return None;
            }
        }
        if reg.section_backed && num_pages <= MAX_STATIC_MULTI_PAGES {
            if let Some(pool) = m.static_pool.as_ref() {
                if let Some(first_sp) = m.static_pages.get(&p0) {
                    let base_slot = first_sp.slot;
                    let all_clean_contiguous = !first_sp.dirty
                        && (0..num_pages).all(|k| {
                            let p = p0 + k * PAGE;
                            !m.dynamic_pages.contains(&p)
                                && m.static_pages
                                    .get(&p)
                                    .is_some_and(|sp| !sp.dirty && sp.slot == base_slot + k)
                        });
                    if all_clean_contiguous {
                        let list_already_recorded = list_id == 0
                            || m.static_by_list.get(&list_id).is_some_and(|slots| {
                                (0..num_pages).all(|k| slots.contains(&(base_slot + k)))
                            });
                        if list_already_recorded {
                            STATIC_HITS.hit();
                            return Some(pool.gpu + (base_slot * PAGE + (va - p0)) as u64);
                        }
                    }
                }
            }
        }
    }

    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let m = g.as_mut()?;
    let reg = m
        .regions
        .iter()
        .copied()
        .find(|r| va >= r.base && va.saturating_add(len) <= r.base.saturating_add(r.size))?;

    // Never shadow any range touching a blacklisted (GPU Write / Unknown sync cell) page.
    for k in 0..num_pages {
        if m.blacklisted.contains(&(p0 + k * PAGE)) {
            return None;
        }
    }

    // If any already-shadowed static page in this range is dirty while its static slot still has
    // in-flight GPU reads (or exceeded the write-fault threshold), retire that slot now and promote
    // the page to the Dynamic Tier rather than handing out an in-flight static slot to a new list.
    if let Some(pool) = m.static_pool.as_mut() {
        let mut promote_now = Vec::new();
        for k in 0..num_pages {
            let page = p0 + k * PAGE;
            if let Some(sp) = m.static_pages.get(&page) {
                if sp.dirty
                    && (sp.faults_in_window > DYNAMIC_PROMOTE_FAULTS_PER_SEC
                        || pool.slots[sp.slot].has_inflight_gpu())
                {
                    promote_now.push(page);
                }
            }
        }
        if !promote_now.is_empty() {
            for page in promote_now {
                if let Some(sp) = m.static_pages.remove(&page) {
                    pool.slots[sp.slot].retired = true;
                    m.dynamic_pages.insert(page);
                    PROMOTED_DYNAMIC.hit();
                }
            }
            pool.reclaim_retired();
            m.sync_flags();
        }
    }

    let mut any_dynamic = !reg.section_backed || num_pages > MAX_STATIC_MULTI_PAGES;
    let mut all_static = true;
    let mut any_static = false;
    for k in 0..num_pages {
        let p = p0 + k * PAGE;
        if m.dynamic_pages.contains(&p) {
            any_dynamic = true;
        }
        if m.static_pages.contains_key(&p) {
            any_static = true;
        } else {
            all_static = false;
        }
    }

    if !any_dynamic {
        // Fast hit: every page is already shadowed in contiguous static slots.
        if all_static {
            let base_slot = m.static_pages[&p0].slot;
            let contiguous =
                (0..num_pages).all(|k| m.static_pages[&(p0 + k * PAGE)].slot == base_slot + k);
            if contiguous {
                let pool_gpu = m.static_pool.as_ref()?.gpu;
                m.record_static_bind(list_id, base_slot, num_pages);
                STATIC_HITS.hit();
                return Some(pool_gpu + (base_slot * PAGE + (va - p0)) as u64);
            }
        }
        // Fresh clean range: allocate contiguous static slots, arm PAGE_READONLY BEFORE copying
        // bytes (closing the concurrent-write TOCTOU window), and record the initial snapshot.
        if !any_static {
            if m.static_pool.is_none() {
                let (dev, ty) = device_and_heap_type(m)?;
                let (heap, res, cpu, _) = crate::card::make_heap(
                    &dev,
                    ty,
                    STATIC_BYTES,
                    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                )
                .ok()?;
                let gpu = unsafe { res.GetGPUVirtualAddress() };
                m.static_pool = Some(StaticPool {
                    _heap: heap,
                    _res: res,
                    cpu,
                    gpu,
                    slots: (0..STATIC_SLOTS)
                        .map(|_| StaticSlotMeta::default())
                        .collect(),
                });
            }
            let maybe_slot = m.static_pool.as_mut().and_then(|pool| {
                pool.reclaim_retired();
                pool.find_contiguous_slots(num_pages)
            });
            if let Some(base_slot) = maybe_slot {
                install_veh_once();
                let (pool_cpu, pool_gpu) = {
                    let pool = m.static_pool.as_mut().unwrap();
                    let now = Instant::now();
                    for k in 0..num_pages {
                        pool.slots[base_slot + k].used = true;
                        pool.slots[base_slot + k].retired = false;
                        m.static_pages.insert(
                            p0 + k * PAGE,
                            StaticPage {
                                slot: base_slot + k,
                                armed: true,
                                dirty: false,
                                window_start: now,
                                faults_in_window: 0,
                                snapshot: vec![0u8; PAGE],
                            },
                        );
                    }
                    (pool.cpu, pool.gpu)
                };
                // Publish HAS_ARMED_STATIC BEFORE VirtualProtect so any concurrent writer hitting
                // PAGE_READONLY enters our VEH and blocks on MIRROR.lock() until copy finishes.
                HAS_ARMED_STATIC.store(true, Ordering::Release);
                let mut old = PAGE_PROTECTION_FLAGS(0);
                if unsafe {
                    VirtualProtect(
                        p0 as *const _,
                        num_pages * PAGE,
                        PAGE_READONLY,
                        &mut old,
                    )
                }
                .is_ok()
                {
                    for k in 0..num_pages {
                        let page_va = p0 + k * PAGE;
                        let dst_vram = (pool_cpu + (base_slot + k) * PAGE) as *mut u8;
                        let sp = m.static_pages.get_mut(&page_va).unwrap();
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                page_va as *const u8,
                                sp.snapshot.as_mut_ptr(),
                                PAGE,
                            );
                            std::ptr::copy_nonoverlapping(sp.snapshot.as_ptr(), dst_vram, PAGE);
                        }
                    }
                    sfence();
                    m.record_static_bind(list_id, base_slot, num_pages);
                    STATIC_PAGES_ADDED.add(num_pages as u64);
                    STATIC_HITS.hit();
                    return Some(pool_gpu + (base_slot * PAGE + (va - p0)) as u64);
                } else {
                    // Roll back armed state and promote cleanly to Dynamic Tier.
                    let pool = m.static_pool.as_mut().unwrap();
                    for k in 0..num_pages {
                        let page_va = p0 + k * PAGE;
                        m.static_pages.remove(&page_va);
                        pool.slots[base_slot + k].used = false;
                        m.dynamic_pages.insert(page_va);
                    }
                    m.sync_flags();
                }
            }
        }
    }

    if !allow_dynamic {
        return None;
    }
    // Dynamic Tier fallback (hot-written pages, non-contiguous multi-page spans, or non-section regions).
    alloc_dynamic_slice(m, list_id, va, len)
}

/// Copy only modified 8-byte aligned runs of `page_va` relative to `snapshot` into `dst_vram`,
/// updating `snapshot` in place. Leaves untouched byte ranges in `dst_vram` completely untouched so
/// concurrent GPU reads on other sub-ranges of the same 64 KiB page are never overwritten.
unsafe fn diff_flush_page(page_va: usize, snapshot: &mut [u8], dst_vram: *mut u8) -> bool {
    debug_assert_eq!(snapshot.len(), PAGE);
    let src = unsafe { std::slice::from_raw_parts(page_va as *const u64, PAGE / 8) };
    let snap = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr() as *mut u64, PAGE / 8) };
    let mut copied = false;
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == snap[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < src.len() && src[i] != snap[i] {
            snap[i] = src[i];
            i += 1;
        }
        let byte_off = start * 8;
        let byte_len = (i - start) * 8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                snapshot.as_ptr().add(byte_off),
                dst_vram.add(byte_off),
                byte_len,
            );
        }
        copied = true;
    }
    copied
}

/// Flush dirty static pages and copy ONLY the pending dynamic VB/IB slices belonging to
/// `list_ids` (the exact lists submitted on this queue) into their fence-retired `GPU_UPLOAD`
/// ring blocks right before `ExecuteCommandLists`.
pub fn flush(fence: &ID3D12Fence, value: u64, list_ids: &[usize]) {
    let dirty_static = ANY_STATIC_DIRTY.load(Ordering::Acquire);
    let has_lists = HAS_LIST_REFS.load(Ordering::Acquire);
    if !dirty_static && !has_lists {
        return;
    }
    let mut g = MIRROR.write().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    let mut copied_any = false;

    // 1. Flush dirty static pages safely (re-arming PAGE_READONLY before copying when idle, or
    //    diff-flushing + promoting when an earlier GPU submission still reads the slot).
    if ANY_STATIC_DIRTY.swap(false, Ordering::AcqRel) {
        if let Some(pool) = m.static_pool.as_mut() {
            let pool_cpu = pool.cpu;
            let mut to_promote = Vec::new();
            let mut flushed = 0u64;
            for (&page, sp) in m.static_pages.iter_mut() {
                if !sp.dirty {
                    continue;
                }
                let dst_vram = (pool_cpu + sp.slot * PAGE) as *mut u8;
                let inflight = pool.slots[sp.slot].has_inflight_gpu();
                if inflight {
                    // Never overwrite untouched bytes an in-flight GPU submission may still read.
                    if unsafe { diff_flush_page(page, &mut sp.snapshot, dst_vram) } {
                        copied_any = true;
                    }
                    sp.dirty = false;
                    flushed += 1;
                    STATIC_DIFF_FLUSHES.hit();
                    to_promote.push(page);
                } else if sp.faults_in_window > DYNAMIC_PROMOTE_FAULTS_PER_SEC {
                    unsafe {
                        std::ptr::copy_nonoverlapping(page as *const u8, dst_vram, PAGE);
                    }
                    sp.dirty = false;
                    flushed += 1;
                    copied_any = true;
                    to_promote.push(page);
                } else {
                    // Arm PAGE_READONLY BEFORE copying so concurrent CPU writes fault and wait
                    // on MIRROR.lock() instead of silently racing past the copy.
                    sp.armed = true;
                    sp.dirty = false;
                    HAS_ARMED_STATIC.store(true, Ordering::Release);
                    let mut old = PAGE_PROTECTION_FLAGS(0);
                    if unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READONLY, &mut old) }
                        .is_ok()
                    {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                page as *const u8,
                                sp.snapshot.as_mut_ptr(),
                                PAGE,
                            );
                            std::ptr::copy_nonoverlapping(sp.snapshot.as_ptr(), dst_vram, PAGE);
                        }
                        flushed += 1;
                        copied_any = true;
                    } else {
                        sp.armed = false;
                        unsafe {
                            std::ptr::copy_nonoverlapping(page as *const u8, dst_vram, PAGE);
                        }
                        flushed += 1;
                        copied_any = true;
                        to_promote.push(page);
                    }
                }
            }
            if flushed > 0 {
                STATIC_FLUSHED_PAGES.add(flushed);
            }
            for page in to_promote {
                if let Some(sp) = m.static_pages.remove(&page) {
                    pool.slots[sp.slot].retired = true;
                }
                m.dynamic_pages.insert(page);
                PROMOTED_DYNAMIC.hit();
            }
            pool.reclaim_retired();
        }
    }

    // 2. Attach submitting queue's `(fence, value)` to static slots bound by `list_ids`.
    if let Some(pool) = m.static_pool.as_mut() {
        for &list_id in list_ids {
            if let Some(slots) = m.static_by_list.remove(&list_id) {
                for &s in &slots {
                    pool.slots[s].live_lists = pool.slots[s].live_lists.saturating_sub(1);
                    pool.slots[s].attach_owner(fence, value);
                }
                m.submitted_static_slots.insert(list_id, slots);
            } else if let Some(slots) = m.submitted_static_slots.get(&list_id) {
                for &s in slots {
                    pool.slots[s].attach_owner(fence, value);
                }
            }
        }
        pool.reclaim_retired();
    }

    // 3. Flush dynamic slices ONLY for the exact lists in `list_ids`, keeping all other open /
    //    other-queue lists pinned in their own `DynBlock`s until their own queue submits.
    let mut dyn_bytes = 0u64;
    for &list_id in list_ids {
        if let Some(ls) = m.dyn_by_list.remove(&list_id) {
            for c in ls.copies {
                if let Some(b) = m.dyn_blocks.get(c.block) {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            c.va as *const u8,
                            (b.cpu + c.off) as *mut u8,
                            c.len,
                        );
                    }
                    dyn_bytes += c.len as u64;
                    copied_any = true;
                }
            }
            let mut gens = Vec::with_capacity(ls.blocks.len());
            for b_idx in ls.blocks {
                if let Some(b) = m.dyn_blocks.get_mut(b_idx) {
                    b.live_lists = b.live_lists.saturating_sub(1);
                    b.attach_owner(fence, value);
                    gens.push((b_idx, b.gen));
                }
            }
            if !gens.is_empty() {
                m.submitted_dyn_blocks.insert(list_id, gens);
            }
        } else if let Some(gens) = m.submitted_dyn_blocks.get(&list_id) {
            // Re-executed list without reset: refresh fence ownership on untouched blocks.
            for &(b_idx, saved_gen) in gens {
                if let Some(b) = m.dyn_blocks.get_mut(b_idx) {
                    if b.gen == saved_gen {
                        b.attach_owner(fence, value);
                    }
                }
            }
        }
    }
    if dyn_bytes > 0 {
        DYNAMIC_BYTES.add(dyn_bytes);
    }

    m.sync_flags();
    if copied_any {
        sfence();
    }
}

#[inline(always)]
fn sfence() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    };

    #[test]
    fn coherent_mirror_static_fault_dynamic_promote_and_blacklist() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true); // WARP
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let size = 4 * PAGE;
        let ptr = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let base = ptr as usize;

        {
            let mut g = MIRROR.write().unwrap();
            *g = Some(Mirror {
                allow_upload_fallback: true,
                test_dev: Some(dev.clone()),
                ..Mirror::default()
            });
        }
        register_region(base, size, true);

        const LIST_A: usize = 0x1001;

        // 1. Static Tier: initial bind arms PAGE_READONLY before copying; CPU reads succeed
        //    without faulting; CPU write triggers VEH -> dirty -> flush() re-copies & re-arms.
        unsafe { *(base as *mut u64) = 0x1234_5678_9ABC_DEF0 };
        let gpu0 = bind_vb_ib(LIST_A, true, base as u64, 4096)
            .expect("page 0 shadowed in static pool");
        assert_ne!(gpu0, 0);
        assert_eq!(
            unsafe { std::ptr::read_volatile(base as *const u64) },
            0x1234_5678_9ABC_DEF0
        );
        let faults0 = STATIC_WRITE_FAULTS.get();
        unsafe { *(base as *mut u64) = 0xAAAA_BBBB_CCCC_DDDD };
        assert_eq!(
            STATIC_WRITE_FAULTS.get(),
            faults0 + 1,
            "VEH caught write on static page 0"
        );
        flush(&fence, 1, &[LIST_A]);
        // Complete fence 1 so subsequent flushes treat slot 0 as idle (testing fault threshold).
        unsafe { fence.Signal(1).unwrap() };
        let mirrored_val = {
            let g = MIRROR.read().unwrap();
            let m = g.as_ref().unwrap();
            let slot = m.static_pages[&base].slot;
            let cpu = m.static_pool.as_ref().unwrap().cpu + slot * PAGE;
            assert!(
                m.static_pages[&base].armed,
                "page 0 re-armed PAGE_READONLY after 1st flush"
            );
            unsafe { *(cpu as *const u64) }
        };
        assert_eq!(mirrored_val, 0xAAAA_BBBB_CCCC_DDDD);

        // 2. Dynamic promotion after > 3 write faults within 1 second -> PAGE_READWRITE permanently.
        let promoted0 = PROMOTED_DYNAMIC.get();
        for i in 2..=5u64 {
            unsafe { *(base as *mut u64) = i };
            flush(&fence, i, &[LIST_A]);
            unsafe { fence.Signal(i).unwrap() };
        }
        assert_eq!(
            PROMOTED_DYNAMIC.get(),
            promoted0 + 1,
            "hot-written page promoted to Dynamic Tier"
        );
        let faults_after_promote = STATIC_WRITE_FAULTS.get();
        unsafe { *(base as *mut u64) = 0xDEAD_BEEF };
        assert_eq!(
            STATIC_WRITE_FAULTS.get(),
            faults_after_promote,
            "zero faults after dynamic promotion"
        );
        discard_list(LIST_A);
        let dyn_gpu = bind_vb_ib(LIST_A, true, base as u64, 256)
            .expect("dynamic ring serves promoted page");
        assert_ne!(dyn_gpu, 0);
        // Same (va, len) in the same list deduplicates cleanly.
        let dyn_gpu_dup = bind_vb_ib(LIST_A, true, base as u64, 256).unwrap();
        assert_eq!(dyn_gpu_dup, dyn_gpu, "duplicate bind in same list reuses slice");
        // Oversized (> 64 KiB) dynamic bind returns None instead of bloating the ring.
        assert!(
            bind_vb_ib(LIST_A, true, base as u64, (MAX_DYN_SLICE_BYTES + 4096) as u64).is_none(),
            "oversized dynamic bind skipped cleanly"
        );
        // Re-executed list (`allow_dynamic = false`) skips the dynamic ring.
        assert!(
            bind_vb_ib(LIST_A, false, base as u64, 256).is_none(),
            "rerun list must not bind dynamic ring"
        );
        flush(&fence, 6, &[LIST_A]);
        {
            let g = MIRROR.read().unwrap();
            let m = g.as_ref().unwrap();
            let b = &m.dyn_blocks[0];
            assert_eq!(unsafe { *(b.cpu as *const u64) }, 0xDEAD_BEEF);
            assert!(!b.owners.is_empty());
        }

        // 3. Permanent blacklist on Access::Unknown (GPU sync/timestamp cell on page 1):
        let page1 = base + PAGE;
        assert!(bind_vb_ib(LIST_A, true, page1 as u64, 1024).is_some());
        note_non_bind_access(page1, 8, crate::Access::Unknown);
        assert!(
            bind_vb_ib(LIST_A, true, page1 as u64, 1024).is_none(),
            "blacklisted sync-cell page must stay in PC RAM"
        );
        let f_before = STATIC_WRITE_FAULTS.get();
        unsafe { *(page1 as *mut u64) = 0x9999 };
        assert_eq!(STATIC_WRITE_FAULTS.get(), f_before);

        discard_list(LIST_A);
        unregister_region(base, size);
        *MIRROR.write().unwrap() = None;
        unsafe {
            let _ = VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }

    /// Two threads write one armed page at once: the second one's fault reaches the handler
    /// after the first one's was served (the page writable again, its record no longer armed).
    /// Its write is tried again and lands; it is not passed on as a fault nobody owns.
    #[test]
    fn coherent_mirror_second_writer_of_an_armed_page_retries() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true); // WARP
        let size = 2 * PAGE;
        let ptr = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let base = ptr as usize;
        {
            let mut g = MIRROR.write().unwrap();
            *g = Some(Mirror { allow_upload_fallback: true, test_dev: Some(dev.clone()), ..Mirror::default() });
        }
        register_region(base, size, true);
        const LIST_A: usize = 0x3001;
        let raced0 = RACED_WRITE_FAULTS.get();
        let mut raced = false;
        for round in 0..40u64 {
            // Armed again each round: a fresh page of the two, by turns.
            let page = base + (round as usize % 2) * PAGE;
            {
                // Put the page back as a first bind finds it: no record, writable.
                let mut g = MIRROR.write().unwrap();
                let m = g.as_mut().unwrap();
                if m.static_pages.remove(&page).is_some() {
                    let mut old = PAGE_PROTECTION_FLAGS(0);
                    unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old) }.unwrap();
                }
            }
            if bind_vb_ib(LIST_A + round as usize, true, page as u64, 4096).is_none() {
                // The static pool has no free slot left for another round.
                break;
            }
            // The first writer's part, done by hand under the lock while the second writer
            // stands in the handler waiting for it.
            let g = MIRROR.write().unwrap();
            let writer = std::thread::spawn(move || {
                unsafe { std::ptr::write_volatile((page + 64) as *mut u64, 0x5EC0_0000 + round) };
            });
            std::thread::sleep(Duration::from_millis(30));
            let mut g = g;
            {
                let sp = g.as_mut().unwrap().static_pages.get_mut(&page).unwrap();
                assert!(sp.armed, "round {round}: the bind armed the page");
                let mut old = PAGE_PROTECTION_FLAGS(0);
                unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old) }.unwrap();
                sp.armed = false;
                sp.dirty = true;
            }
            drop(g);
            writer.join().expect("the second writer's write went through");
            assert_eq!(unsafe { std::ptr::read_volatile((page + 64) as *const u64) }, 0x5EC0_0000 + round);
            discard_list(LIST_A + round as usize);
            if RACED_WRITE_FAULTS.get() > raced0 {
                raced = true;
                break;
            }
        }
        assert!(raced, "no round had the second writer waiting in the handler");
        unregister_region(base, size);
        *MIRROR.write().unwrap() = None;
        unsafe {
            let _ = VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn coherent_mirror_cross_queue_flush_isolation_and_inflight_static_diff() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true); // WARP
        let direct_fence: ID3D12Fence =
            unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let compute_fence: ID3D12Fence =
            unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let size = 2 * PAGE;
        let ptr = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let base = ptr as usize;

        {
            let mut g = MIRROR.write().unwrap();
            *g = Some(Mirror {
                allow_upload_fallback: true,
                test_dev: Some(dev.clone()),
                ..Mirror::default()
            });
        }
        // Non-section region routes directly to the Dynamic Tier.
        register_region(base, size, false);

        const DIRECT_LIST: usize = 0x2001;
        const COMPUTE_LIST: usize = 0x2002;
        const DISCARDED_LIST: usize = 0x2003;

        // Direct list records a dynamic bind; CPU has not even finalized its bytes yet.
        unsafe { *(base as *mut u64) = 0x1111_1111 };
        let gpu_d = bind_vb_ib(DIRECT_LIST, true, base as u64, 512).unwrap();
        assert_ne!(gpu_d, 0);

        // Unrelated Compute queue submits COMPUTE_LIST and completes immediately.
        // This MUST NOT flush DIRECT_LIST's slice nor release DIRECT_LIST's DynBlock!
        flush(&compute_fence, 1, &[COMPUTE_LIST]);
        unsafe { compute_fence.Signal(1).unwrap() };
        {
            let mut g = MIRROR.write().unwrap();
            let m = g.as_mut().unwrap();
            assert!(
                m.dyn_by_list.contains_key(&DIRECT_LIST),
                "Compute submit must not drain Direct list's pending dynamic copies"
            );
            assert_eq!(m.dyn_blocks[0].live_lists, 1);
            assert!(
                !m.dyn_blocks[0].is_free(),
                "DynBlock must stay pinned while Direct list is unsubmitted"
            );
        }

        // Now CPU finalizes DIRECT_LIST's vertex data right before Direct queue submits.
        unsafe { *(base as *mut u64) = 0x2222_3333_4444_5555 };
        flush(&direct_fence, 7, &[DIRECT_LIST]);
        {
            let mut g = MIRROR.write().unwrap();
            let m = g.as_mut().unwrap();
            let b = &mut m.dyn_blocks[0];
            assert_eq!(unsafe { *(b.cpu as *const u64) }, 0x2222_3333_4444_5555);
            assert_eq!(b.live_lists, 0);
            assert!(
                !b.is_free(),
                "DynBlock must stay pinned while Direct fence 7 is in flight"
            );
            unsafe { direct_fence.Signal(7).unwrap() };
            assert!(b.is_free(), "DynBlock frees once Direct fence 7 completes");
        }

        // Discarding an unsubmitted list cleanly releases its live_lists pin.
        assert!(bind_vb_ib(DISCARDED_LIST, true, base as u64, 512).is_some());
        discard_list(DISCARDED_LIST);
        {
            let mut g = MIRROR.write().unwrap();
            let m = g.as_mut().unwrap();
            assert!(m.dyn_blocks[0].is_free(), "discard_list released block pin");
        }

        // In-flight static-page write: diff-flush copies only modified bytes and promotes page.
        unregister_region(base, size);
        register_region(base, size, true);
        let page1 = base + PAGE;
        unsafe {
            *(page1 as *mut u64) = 0xAAAA_AAAA_AAAA_AAAA; // subrange read by Submit 1
            *((page1 + 64) as *mut u64) = 0x1111_1111_1111_1111;
        }
        const S_LIST1: usize = 0x3001;
        const S_LIST2: usize = 0x3002;
        assert!(bind_vb_ib(S_LIST1, true, page1 as u64, 128).is_some());
        flush(&direct_fence, 10, &[S_LIST1]); // direct_fence is at 7 -> 10 is IN FLIGHT!
        // Simulate a write to offset +64 while Submit 1 is still reading offset +0 on GPU.
        unsafe { *((page1 + 64) as *mut u64) = 0xBBBB_BBBB_BBBB_BBBB };
        // Tamper VRAM slot offset +0 sentinel? We verify offset +64 updated & page promoted.
        let diff_before = STATIC_DIFF_FLUSHES.get();
        let slot_idx = {
            let g = MIRROR.read().unwrap();
            g.as_ref().unwrap().static_pages[&page1].slot
        };
        flush(&direct_fence, 11, &[S_LIST2]);
        assert_eq!(
            STATIC_DIFF_FLUSHES.get(),
            diff_before + 1,
            "in-flight dirty static page used sub-page diff flush"
        );
        {
            let g = MIRROR.read().unwrap();
            let m = g.as_ref().unwrap();
            assert!(
                !m.static_pages.contains_key(&page1) && m.dynamic_pages.contains(&page1),
                "in-flight written static page promoted to dynamic tier"
            );
            let pool = m.static_pool.as_ref().unwrap();
            assert!(pool.slots[slot_idx].retired && pool.slots[slot_idx].used);
            let vram = pool.cpu + slot_idx * PAGE;
            assert_eq!(unsafe { *(vram as *const u64) }, 0xAAAA_AAAA_AAAA_AAAA);
            assert_eq!(unsafe { *((vram + 64) as *const u64) }, 0xBBBB_BBBB_BBBB_BBBB);
        }
        // Once direct_fence completes 10, retired slot reclaims cleanly.
        unsafe { direct_fence.Signal(10).unwrap() };
        discard_list(S_LIST1);
        discard_list(S_LIST2);
        {
            let mut g = MIRROR.write().unwrap();
            let pool = g.as_mut().unwrap().static_pool.as_mut().unwrap();
            pool.reclaim_retired();
            assert!(!pool.slots[slot_idx].used, "retired static slot reclaimed after fence");
        }

        unregister_region(base, size);
        *MIRROR.write().unwrap() = None;
        unsafe {
            let _ = VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }
}
