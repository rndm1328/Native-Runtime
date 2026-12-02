//! Two-tier `GPU_UPLOAD` (ReBAR VRAM) shadow for `coherent pool` Vertex/Index Buffer binds
//! (`IASetVertexBuffers` / `IASetIndexBuffer`, `Use::Bind`, `Access::Read`).
//!
//! Coherent-pool GPU read traffic is dominated by VB/IB binds over a modest working set of
//! 64 KiB pages, while `Access::Unknown` (GPU query/timestamp cells) and `Access::Write` live on
//! separate pages.
//!
//! Architecture:
//! - **Strict permanent blacklist**: any 64 KiB page that ever sees `Access::Write` or
//!   `Access::Unknown` (GPU sync cells / timestamp resolves / UAVs) is permanently excluded from
//!   shadowing (and evicted immediately if already shadowed), keeping CPU-polled GPU writes 100%
//!   coherent in PC memory.
//! - **Static Tier (`24 MiB` `GPU_UPLOAD` pool = 384 × 64 KiB slots)**:
//!   Clean section-backed `coherent pool` VB/IB pages are copied once into dedicated GDDR6 VRAM
//!   and armed with `PAGE_READONLY` (zero fault overhead on CPU reads). A rare CPU write triggers
//!   our VEH to restore `PAGE_READWRITE` and mark the page dirty; `flush()` re-copies the 64 KiB
//!   page before `ExecuteCommandLists` and re-arms `PAGE_READONLY`.
//! - **Dynamic Tier (up to 4 × `8 MiB` fence-retired `GPU_UPLOAD` ring blocks)**:
//!   Pages that fault for write `> 3×/sec` promote permanently to the Dynamic Tier
//!   (`PAGE_READWRITE` forever, zero future page faults). Non-section-backed coherent regions or
//!   non-contiguous multi-page VB/IB spans also serve directly through the Dynamic Tier ring.
//!
//! Default ON on hardware `D3D12_HEAP_TYPE_GPU_UPLOAD` GPUs; disable with
//! `VICTORY_MEM_COHERENT_MIRROR=0`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows::Win32::System::Memory::{VirtualProtect, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE};

const PAGE: usize = crate::PAGE;
const STATIC_SLOTS: usize = 384; // 24 MiB
const STATIC_BYTES: usize = STATIC_SLOTS * PAGE;
const DYN_BLOCK_BYTES: usize = 8 << 20; // 8 MiB per block
const MAX_DYN_BLOCKS: usize = 4; // 32 MiB ceiling
const DYN_ALIGN: usize = 256;
const MAX_STATIC_MULTI_PAGES: usize = 32; // up to 2 MiB contiguous static run
const DYNAMIC_PROMOTE_FAULTS_PER_SEC: u32 = 3;

static BOUNDS_LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static BOUNDS_HI: AtomicUsize = AtomicUsize::new(0);
static HAS_ARMED_STATIC: AtomicBool = AtomicBool::new(false);
static ANY_STATIC_DIRTY: AtomicBool = AtomicBool::new(false);
static ANY_DYN_PENDING: AtomicBool = AtomicBool::new(false);
static VEH_INSTALLED: Once = Once::new();

static STATIC_HITS: host::Counter = host::Counter::new("mem: coherent_mirror static VB/IB binds served from VRAM");
static STATIC_PAGES_ADDED: host::Counter = host::Counter::new("mem: coherent_mirror 64 KiB pages shadowed in static VRAM pool");
static STATIC_WRITE_FAULTS: host::Counter = host::Counter::new("mem: coherent_mirror static page CPU write faults caught");
static STATIC_FLUSHED_PAGES: host::Counter = host::Counter::new("mem: coherent_mirror dirty static 64 KiB pages flushed to VRAM");
static PROMOTED_DYNAMIC: host::Counter = host::Counter::new("mem: coherent_mirror hot-written pages promoted to dynamic ring (zero future faults)");
static DYNAMIC_HITS: host::Counter = host::Counter::new("mem: coherent_mirror dynamic VB/IB binds served from VRAM ring");
static DYNAMIC_BYTES: host::Counter = host::Counter::new("mem: coherent_mirror dynamic VB/IB bytes flushed to VRAM ring");
static BLACKLISTED_PAGES: host::Counter = host::Counter::new("mem: coherent_mirror 64 KiB pages permanently blacklisted on Write/Unknown access");

#[derive(Clone, Copy)]
struct RegionSpan {
    base: usize,
    size: usize,
    section_backed: bool,
}

struct StaticPool {
    _heap: ID3D12Heap,
    _res: ID3D12Resource,
    cpu: usize,
    gpu: u64,
    used: [bool; STATIC_SLOTS],
}
unsafe impl Send for StaticPool {}

struct StaticPage {
    slot: usize,
    armed: bool,
    dirty: bool,
    window_start: Instant,
    faults_in_window: u32,
}

struct DynBlock {
    _heap: ID3D12Heap,
    _res: ID3D12Resource,
    cpu: usize,
    gpu: u64,
    len: usize,
    used: usize,
    unflushed: usize,
    owners: Vec<(ID3D12Fence, u64)>,
}
unsafe impl Send for DynBlock {}

impl DynBlock {
    fn is_free(&mut self) -> bool {
        self.owners.retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
        self.unflushed == 0 && self.owners.is_empty()
    }
}

struct PendingDynCopy {
    va: usize,
    len: usize,
    block: usize,
    off: usize,
}

#[derive(Default)]
struct Mirror {
    regions: Vec<RegionSpan>,
    blacklisted: HashSet<usize>,
    dynamic_pages: HashSet<usize>,
    static_pool: Option<StaticPool>,
    static_pages: HashMap<usize, StaticPage>,
    dyn_blocks: Vec<DynBlock>,
    dyn_cur: Option<usize>,
    pending_dyn: Vec<PendingDynCopy>,
    /// Test-only: allow `UPLOAD` heap fallback on WARP.
    #[cfg(test)]
    allow_upload_fallback: bool,
    #[cfg(test)]
    test_dev: Option<ID3D12Device>,
}

static MIRROR: Mutex<Option<Mirror>> = Mutex::new(None);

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

unsafe extern "system" fn coherent_mirror_veh(ep: *mut EXCEPTION_POINTERS) -> i32 {
    if ep.is_null() || !HAS_ARMED_STATIC.load(Ordering::Acquire) {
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
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let Some(sp) = m.static_pages.get_mut(&page) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if !sp.armed {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let mut old = PAGE_PROTECTION_FLAGS(0);
    if unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old) }.is_err() {
        return EXCEPTION_CONTINUE_SEARCH;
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
    EXCEPTION_CONTINUE_EXECUTION
}

/// Register a newly allocated `"coherent pool"` region so VB/IB binds inside it can be shadowed.
pub(crate) fn register_region(base: usize, size: usize, section_backed: bool) {
    if size == 0 || !enabled() {
        return;
    }
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Mirror::default);
    if !m.regions.iter().any(|r| r.base == base && r.size == size) {
        m.regions.push(RegionSpan { base, size, section_backed });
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
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    m.regions.retain(|r| r.base + r.size <= base || r.base >= end);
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
                pool.used[sp.slot] = false;
            }
        }
    }
    m.dynamic_pages.retain(|&p| p < base || p >= end);
    m.blacklisted.retain(|&p| p < base || p >= end);
    m.pending_dyn.retain(|c| c.va + c.len <= base || c.va >= end);
    if !m.static_pages.values().any(|sp| sp.armed) {
        HAS_ARMED_STATIC.store(false, Ordering::Release);
    }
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
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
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
            // Note: keep slot marked used so any already-recorded command list referencing the old
            // static GPU VA cannot read recycled bytes until region free.
        }
        m.dynamic_pages.remove(&p);
        if p >= p1 {
            break;
        }
        p = p.saturating_add(PAGE);
    }
    if !m.static_pages.values().any(|sp| sp.armed) {
        HAS_ARMED_STATIC.store(false, Ordering::Release);
    }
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

fn find_contiguous_slots(used: &[bool; STATIC_SLOTS], need: usize) -> Option<usize> {
    let mut run = 0usize;
    for (i, &u) in used.iter().enumerate() {
        if !u {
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

fn alloc_dynamic_slice(m: &mut Mirror, va: usize, len: usize) -> Option<u64> {
    let aligned = len.next_multiple_of(DYN_ALIGN);
    if aligned > DYN_BLOCK_BYTES {
        return None;
    }
    if let Some(i) = m.dyn_cur {
        let b = &mut m.dyn_blocks[i];
        let off = b.used.next_multiple_of(DYN_ALIGN);
        if off + aligned <= b.len {
            b.used = off + aligned;
            b.unflushed += 1;
            let gpu = b.gpu + off as u64;
            m.pending_dyn.push(PendingDynCopy { va, len, block: i, off });
            ANY_DYN_PENDING.store(true, Ordering::Release);
            DYNAMIC_HITS.hit();
            return Some(gpu);
        }
    }
    let idx = match (0..m.dyn_blocks.len()).find(|&i| Some(i) != m.dyn_cur && m.dyn_blocks[i].len >= aligned && m.dyn_blocks[i].is_free()) {
        Some(i) => i,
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
                unflushed: 0,
                owners: Vec::new(),
            });
            m.dyn_blocks.len() - 1
        }
    };
    let b = &mut m.dyn_blocks[idx];
    b.used = aligned;
    b.unflushed += 1;
    m.dyn_cur = Some(idx);
    let gpu = b.gpu;
    m.pending_dyn.push(PendingDynCopy { va, len, block: idx, off: 0 });
    ANY_DYN_PENDING.store(true, Ordering::Release);
    DYNAMIC_HITS.hit();
    Some(gpu)
}

/// Resolve a `coherent pool` Vertex/Index Buffer bind `[addr, addr + bytes)` (`Use::Bind`,
/// `Access::Read`) onto its VRAM shadow GPU VA. Returns `None` immediately (< 1 ns) if `addr` is
/// outside any `coherent pool` region or touches a blacklisted (`Write`/`Unknown`) page.
#[inline]
pub fn bind_vb_ib(addr: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 {
        return None;
    }
    let va = addr as usize;
    let len = bytes as usize;
    if !in_bounds(va, len) {
        return None;
    }
    bind_vb_ib_slow(va, len)
}

fn bind_vb_ib_slow(va: usize, len: usize) -> Option<u64> {
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.as_mut()?;
    let reg = m
        .regions
        .iter()
        .copied()
        .find(|r| va >= r.base && va.saturating_add(len) <= r.base.saturating_add(r.size))?;

    let p0 = va & !(PAGE - 1);
    let p1 = (va + len - 1) & !(PAGE - 1);
    let num_pages = (p1 - p0) / PAGE + 1;

    // Never shadow any range touching a blacklisted (GPU Write / Unknown sync cell) page.
    let mut any_dynamic = !reg.section_backed || num_pages > MAX_STATIC_MULTI_PAGES;
    let mut all_static = true;
    let mut any_static = false;
    let mut p = p0;
    for _ in 0..num_pages {
        if m.blacklisted.contains(&p) {
            return None;
        }
        if m.dynamic_pages.contains(&p) {
            any_dynamic = true;
        }
        if m.static_pages.contains_key(&p) {
            any_static = true;
        } else {
            all_static = false;
        }
        p += PAGE;
    }

    if !any_dynamic {
        // Fast hit: every page is already shadowed in contiguous static slots.
        if all_static {
            let base_slot = m.static_pages[&p0].slot;
            let contiguous = (0..num_pages).all(|k| m.static_pages[&(p0 + k * PAGE)].slot == base_slot + k);
            if contiguous {
                let pool = m.static_pool.as_ref()?;
                STATIC_HITS.hit();
                return Some(pool.gpu + (base_slot * PAGE + (va - p0)) as u64);
            }
        }
        // Fresh clean range: allocate contiguous static slots, copy initial bytes, arm PAGE_READONLY.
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
                    used: [false; STATIC_SLOTS],
                });
            }
            let maybe_slot = m
                .static_pool
                .as_ref()
                .and_then(|pool| find_contiguous_slots(&pool.used, num_pages));
            if let Some(base_slot) = maybe_slot {
                install_veh_once();
                let (pool_cpu, pool_gpu) = {
                    let pool = m.static_pool.as_ref().unwrap();
                    (pool.cpu, pool.gpu)
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        p0 as *const u8,
                        (pool_cpu + base_slot * PAGE) as *mut u8,
                        num_pages * PAGE,
                    );
                    sfence();
                }
                let mut old = PAGE_PROTECTION_FLAGS(0);
                if unsafe { VirtualProtect(p0 as *const _, num_pages * PAGE, PAGE_READONLY, &mut old) }.is_ok() {
                    let pool = m.static_pool.as_mut().unwrap();
                    let now = Instant::now();
                    for k in 0..num_pages {
                        pool.used[base_slot + k] = true;
                        m.static_pages.insert(
                            p0 + k * PAGE,
                            StaticPage {
                                slot: base_slot + k,
                                armed: true,
                                dirty: false,
                                window_start: now,
                                faults_in_window: 0,
                            },
                        );
                    }
                    HAS_ARMED_STATIC.store(true, Ordering::Release);
                    STATIC_PAGES_ADDED.add(num_pages as u64);
                    STATIC_HITS.hit();
                    return Some(pool_gpu + (base_slot * PAGE + (va - p0)) as u64);
                } else {
                    // VirtualProtect refused: promote these pages to Dynamic Tier cleanly.
                    for k in 0..num_pages {
                        m.dynamic_pages.insert(p0 + k * PAGE);
                    }
                }
            }
        }
    }

    // Dynamic Tier fallback (hot-written pages, non-contiguous multi-page spans, or non-section regions).
    alloc_dynamic_slice(m, va, len)
}

/// Flush all dirty static pages (re-arming `PAGE_READONLY` or promoting hot pages to Dynamic Tier)
/// and copy all pending dynamic VB/IB slices into their fence-retired `GPU_UPLOAD` ring blocks
/// right before `ExecuteCommandLists`.
pub fn flush(fence: &ID3D12Fence, value: u64) {
    let dirty_static = ANY_STATIC_DIRTY.load(Ordering::Acquire);
    let dirty_dyn = ANY_DYN_PENDING.load(Ordering::Acquire);
    if !dirty_static && !dirty_dyn {
        return;
    }
    let mut g = MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    let mut copied_any = false;

    if ANY_STATIC_DIRTY.swap(false, Ordering::AcqRel) {
        if let Some(pool) = m.static_pool.as_ref() {
            let pool_cpu = pool.cpu;
            let mut to_promote = Vec::new();
            let mut flushed = 0u64;
            for (&page, sp) in m.static_pages.iter_mut() {
                if !sp.dirty {
                    continue;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        page as *const u8,
                        (pool_cpu + sp.slot * PAGE) as *mut u8,
                        PAGE,
                    );
                }
                sp.dirty = false;
                flushed += 1;
                copied_any = true;
                if sp.faults_in_window > DYNAMIC_PROMOTE_FAULTS_PER_SEC {
                    to_promote.push(page);
                } else {
                    let mut old = PAGE_PROTECTION_FLAGS(0);
                    if unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READONLY, &mut old) }.is_ok() {
                        sp.armed = true;
                    } else {
                        to_promote.push(page);
                    }
                }
            }
            if flushed > 0 {
                STATIC_FLUSHED_PAGES.add(flushed);
            }
            for page in to_promote {
                // Keep static slot reserved (never recycled while region lives) so already-recorded
                // command lists stay valid, while all new binds route to the zero-fault Dynamic Tier.
                m.static_pages.remove(&page);
                m.dynamic_pages.insert(page);
                PROMOTED_DYNAMIC.hit();
            }
            if !m.static_pages.values().any(|sp| sp.armed) {
                HAS_ARMED_STATIC.store(false, Ordering::Release);
            }
        }
    }

    if ANY_DYN_PENDING.swap(false, Ordering::AcqRel) && !m.pending_dyn.is_empty() {
        let pending = std::mem::take(&mut m.pending_dyn);
        let mut touched_blocks = [false; MAX_DYN_BLOCKS];
        let mut bytes = 0u64;
        for c in pending {
            if let Some(b) = m.dyn_blocks.get_mut(c.block) {
                unsafe {
                    std::ptr::copy_nonoverlapping(c.va as *const u8, (b.cpu + c.off) as *mut u8, c.len);
                }
                b.unflushed = b.unflushed.saturating_sub(1);
                if c.block < MAX_DYN_BLOCKS {
                    touched_blocks[c.block] = true;
                }
                bytes += c.len as u64;
                copied_any = true;
            }
        }
        for (i, &touched) in touched_blocks.iter().enumerate() {
            if touched {
                if let Some(b) = m.dyn_blocks.get_mut(i) {
                    if let Some((_, v)) = b.owners.iter_mut().find(|(f, _)| f == fence) {
                        *v = (*v).max(value);
                    } else {
                        b.owners.push((fence.clone(), value));
                    }
                }
            }
        }
        if bytes > 0 {
            DYNAMIC_BYTES.add(bytes);
        }
    }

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
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE};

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
            let mut g = MIRROR.lock().unwrap();
            *g = Some(Mirror {
                allow_upload_fallback: true,
                test_dev: Some(dev.clone()),
                ..Mirror::default()
            });
        }
        register_region(base, size, true);

        // 1. Static Tier: initial bind copies page 0 and arms PAGE_READONLY; CPU reads succeed
        //    without faulting; CPU write triggers VEH -> dirty -> flush() re-copies & re-arms.
        unsafe { *(base as *mut u64) = 0x1234_5678_9ABC_DEF0 };
        let gpu0 = bind_vb_ib(base as u64, 4096).expect("page 0 shadowed in static pool");
        assert_ne!(gpu0, 0);
        // CPU read succeeds with 0 faults.
        assert_eq!(unsafe { std::ptr::read_volatile(base as *const u64) }, 0x1234_5678_9ABC_DEF0);
        let faults0 = STATIC_WRITE_FAULTS.get();
        // CPU write triggers VEH transparently.
        unsafe { *(base as *mut u64) = 0xAAAA_BBBB_CCCC_DDDD };
        assert_eq!(STATIC_WRITE_FAULTS.get(), faults0 + 1, "VEH caught write on static page 0");
        flush(&fence, 1);
        // Verify VRAM mirror slot holds updated bytes.
        let mirrored_val = {
            let g = MIRROR.lock().unwrap();
            let m = g.as_ref().unwrap();
            let slot = m.static_pages[&base].slot;
            let cpu = m.static_pool.as_ref().unwrap().cpu + slot * PAGE;
            assert!(m.static_pages[&base].armed, "page 0 re-armed PAGE_READONLY after 1st flush");
            unsafe { *(cpu as *const u64) }
        };
        assert_eq!(mirrored_val, 0xAAAA_BBBB_CCCC_DDDD);

        // 2. Dynamic promotion after > 3 write faults within 1 second -> PAGE_READWRITE permanently.
        let promoted0 = PROMOTED_DYNAMIC.get();
        for i in 2..=5u64 {
            unsafe { *(base as *mut u64) = i };
            flush(&fence, i);
        }
        assert_eq!(PROMOTED_DYNAMIC.get(), promoted0 + 1, "hot-written page promoted to Dynamic Tier");
        let faults_after_promote = STATIC_WRITE_FAULTS.get();
        unsafe { *(base as *mut u64) = 0xDEAD_BEEF };
        assert_eq!(STATIC_WRITE_FAULTS.get(), faults_after_promote, "zero faults after dynamic promotion");
        let dyn_gpu = bind_vb_ib(base as u64, 256).expect("dynamic ring serves promoted page");
        assert_ne!(dyn_gpu, 0);
        flush(&fence, 6);
        // Verify dynamic ring copied updated bytes and tracks fence ownership.
        {
            let g = MIRROR.lock().unwrap();
            let m = g.as_ref().unwrap();
            let b = &m.dyn_blocks[0];
            assert_eq!(unsafe { *(b.cpu as *const u64) }, 0xDEAD_BEEF);
            assert!(!b.owners.is_empty());
        }

        // 3. Permanent blacklist on Access::Unknown (GPU sync/timestamp cell on page 1):
        //    shadow page 1 first, then hit Access::Unknown -> immediately evicted & unshadowed.
        let page1 = base + PAGE;
        assert!(bind_vb_ib(page1 as u64, 1024).is_some());
        note_non_bind_access(page1, 8, crate::Access::Unknown);
        assert!(bind_vb_ib(page1 as u64, 1024).is_none(), "blacklisted sync-cell page must stay in PC RAM");
        // Writing page 1 must NOT fault after eviction.
        let f_before = STATIC_WRITE_FAULTS.get();
        unsafe { *(page1 as *mut u64) = 0x9999 };
        assert_eq!(STATIC_WRITE_FAULTS.get(), f_before);

        // Clean up.
        unregister_region(base, size);
        *MIRROR.lock().unwrap() = None;
        unsafe { let _ = VirtualFree(ptr, 0, MEM_RELEASE); }
    }
}
