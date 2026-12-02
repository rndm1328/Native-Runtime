//! The write-only pool's home (PLAN section 5, first bullet).
//!
//! The game takes its pool at boot and keeps whatever address it is given. That boot runs from
//! the first C++ static initializer, long before the game creates its device (exe: X-77), and
//! calls D3D12ConfigureVirtualMemoryX just before the pools (X-74). So unless `gfx` makes the real
//! device at that call, a fallback must hold the address first. So the address is chosen
//! at the call, at the top of the window [4 GiB, 2^37) on the 2 MiB line, with PC memory there as the
//! fallback until `gfx` hands down the device (in the game the device comes first). Then the pool moves onto processor-writable card
//! heaps (GPU upload heaps) mapped end to end at that same address: every other free range large
//! enough to take a heap is reserved for the moment of the mapping (the fence), so the driver's
//! only choice is ours. Bytes the game wrote meanwhile are carried over once. If the card cannot
//! give that (no GPU upload heaps, or a mapping elsewhere), the pool stays in PC memory, counted
//! and logged.

use std::sync::{Mutex, Once};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Memory::*;
use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

/// The window the pool lives in: below 2^37 two card heaps map end to end (PROBES, "Pool as two heaps").
pub const WINDOW: (usize, usize) = (1 << 32, 1 << 37);
const LINE: usize = 2 << 20;
/// One processor-writable card allocation stays card memory up to about 2,150 MB on this card
/// (PROBES C, size sweep): a real limit of the card, so the pool is split into heaps of at most 2 GiB.
const MAX_HEAP: usize = 2 << 30;
/// Free room kept beside each heap's hole while the fence is up: none. A hole of exactly the
/// heap's size leaves the driver one place for it (card and WARP: `card_small_heaps`, 32 MiB and
/// up land there). With 2 MiB of slack WARP put heap 1 at the hole's high end in 2 of 7 game runs.
const SLACK: usize = 0;

static ON_CARD: host::Counter = host::Counter::new("mem: write-only pool moved onto GPU upload heaps (card memory)");
static ON_UPLOAD: host::Counter = host::Counter::new("mem: write-only pool moved onto upload heaps in PC memory (no GPU upload heaps: slow form)");
static STAYS_PC: host::Counter = host::Counter::new("mem: write-only pool stays in PC memory (card heaps not placed: slow form)");
static CARRIED: host::Counter = host::Counter::new("mem: write-only pool 64 KiB blocks carried over to the card");

struct Dev(ID3D12Device);
unsafe impl Send for Dev {}

struct Heaps(Vec<(usize, ID3D12Heap, ID3D12Resource)>);
unsafe impl Send for Heaps {}

struct Pool {
    base: usize,
    size: usize,
    heaps: Heaps,
    card: bool,
}

static DEVICE: Mutex<Option<Dev>> = Mutex::new(None);
static HAS_DEVICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Extra heap flags for the pool's heaps: the probes try D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.
static POOL_HEAP_FLAGS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The ranges mem placed on GPU upload heaps (the write-only pool, the write-only uncached
/// commits): card memory the processor sees write-combined, where a read runs at tens of MB/s.
/// Asked for every DirectStorage request, so the answer costs no system call: a `VirtualQuery`
/// of the pool in PC memory walks its 2.2 GiB of like pages (2 to 20 ms a call; 3,676 requests
/// at boot took 8.7 s, run win11_rel_opt2_pc). A range is never taken out: a stale one costs
/// its asker one copy more, never a wrong byte.
static WRITE_COMBINED: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// `[base, base + size)` is write-combined card memory from now on. mem's own placements call
/// this; another crate's test may, to stand for one.
pub fn write_combined_range(base: usize, size: usize) {
    let mut g = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    if size != 0 && !g.contains(&(base, size)) {
        g.push((base, size));
    }
}

/// Whether `va` lies in memory mem placed on a GPU upload heap (see `WRITE_COMBINED`), including
/// the write-only pool, write-only uncached commits, placeholder-area / graphics-heap pieces, and
/// GPU-upload ring blocks.
pub fn write_combined(va: usize) -> bool {
    WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(base, size)| va >= base && va - base < size)
}
/// Lock-free mirror of the primary write-only pool's `[base, base + size)` while committed/mapped
/// end-to-end; cleared immediately if `mem::freed` ever overlaps it.
static POOL_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static POOL_SIZE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static POOL_HAS_HEAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lock-free check for whether the write-only pool is already backed by Direct3D 12 heaps
/// (`GPU_UPLOAD` or `UPLOAD`, registered as `OUTER` homes) rather than plain PC memory.
/// When true, `homes::region_home` must never call `OpenExistingHeapFromAddress` on it.
#[inline]
pub(crate) fn pool_has_heaps() -> bool {
    POOL_HAS_HEAPS.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether `[va, va + len)` lies wholly inside the live, end-to-end mapped write-only pool
/// (without `bufguard` active). Avoids PCIe `ReadProcessMemory` stalls on `GPU_UPLOAD` WC VRAM.
pub fn in_write_only_pool(va: usize, len: usize) -> bool {
    if len == 0 || crate::bufguard::on() {
        return false;
    }
    let size = POOL_SIZE.load(std::sync::atomic::Ordering::Acquire);
    if size == 0 {
        return false;
    }
    let base = POOL_BASE.load(std::sync::atomic::Ordering::Relaxed);
    va >= base && va - base <= size && len <= size - (va - base)
}

/// Called from `mem::freed`: invalidate the fast-path pool range if any free/decommit overlaps it.
pub(crate) fn range_freed(addr: usize, len: usize) {
    let size = POOL_SIZE.load(std::sync::atomic::Ordering::Acquire);
    if size == 0 || len == 0 {
        return;
    }
    let base = POOL_BASE.load(std::sync::atomic::Ordering::Relaxed);
    if addr < base.saturating_add(size) && addr.saturating_add(len) > base
        && POOL_SIZE.swap(0, std::sync::atomic::Ordering::AcqRel) != 0
    {
        host::log!("mem: write-only pool fast readability path cleared by free at {addr:#x} ({len} bytes)");
    }
}

/// The write-only pool's bytes on its heaps, and whether those are card memory (GPU upload).
pub(crate) fn pool_bytes() -> (usize, bool) {
    match POOL.lock().unwrap().as_ref() {
        Some(p) if !p.heaps.0.is_empty() => (p.size, p.card),
        _ => (0, false),
    }
}

/// `VICTORY_MEM_POOL_IN_PC=1`: the write-only pool stays the game's own PC memory, opened as a
/// heap for the card at its first bind (the slow form, every bind counted): no fence and so no
/// driver wait at boot (15-30 s), and 2.2 GB of the card left to what it renders. Nothing else
/// is fenced either (the graphics heap, the placeholder area's pieces, the uncached commits stay
/// PC memory opened for the card): the driver's wait comes at the first fenced heap, whichever
/// it is (gate5e: the graphics heap's move waited past the game's 18 s watchdog). The buffer
/// over opened memory takes unordered access (the game's views into the pool, gate5a); an upload
/// heap's does not. Tests set it with `set_in_pc`.
static IN_PC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
pub(crate) fn in_pc() -> bool {
    *IN_PC.get_or_init(|| std::env::var("VICTORY_MEM_POOL_IN_PC").as_deref() == Ok("1"))
}
#[cfg(test)]
pub(crate) fn set_in_pc() {
    let _ = IN_PC.set(true);
}

/// The game's write-only pool request: an address at the top of the window. With the device
/// already handed down the pool goes straight onto the card; else PC memory stands there for now.
pub(crate) fn write_only_pool(size: usize) -> usize {
    let size = size.div_ceil(LINE) * LINE;
    let mut pool = POOL.lock().unwrap();
    if pool.is_some() {
        host::log!("mem: a second write-only pool of {} MiB: plain PC memory in the window", size >> 20);
        gap!("mem: a second write-only pool");
        let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
        let mut p = [crate::address_requirements(&mut req)];
        return unsafe { VirtualAlloc2(None, None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE.0, Some(&mut p)) as usize };
    }
    let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
    let mut p = [crate::address_requirements(&mut req)];
    let dev = DEVICE.lock().unwrap().as_ref().map(|d| d.0.clone());
    // In PC memory (`in_pc`): the game's own memory, opened for the card at its first bind.
    let dev = dev.filter(|_| !in_pc());
    let use_section = dev.is_none()
        && (crate::bufguard::wants_section_backing("write-only pool")
            || crate::o3::wants_pool_section_backing()
            || crate::homes::wants_slab_section_backing("write-only pool", size));
    let reserve_flags = if use_section {
        MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | VIRTUAL_ALLOCATION_TYPE(0x100000)
    } else {
        MEM_RESERVE | VIRTUAL_ALLOCATION_TYPE(0x100000)
    };
    // The pool's range and a slack line after it (see `place`), reserved together.
    let base = unsafe { VirtualAlloc2(None, None, size + SLACK, reserve_flags, PAGE_NOACCESS.0, Some(&mut p)) as usize };
    if base == 0 {
        return 0;
    }
    // Only the address is needed when the card takes the pool at once: no fallback, nothing to carry.
    if use_section {
        if !crate::bufguard::map_section_into_placeholder(base, size) {
            release(base);
            return 0;
        }
    } else if dev.is_none() && unsafe { VirtualAlloc(Some(base as _), size, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        release(base);
        return 0;
    }
    *pool = Some(Pool { base, size, heaps: Heaps(Vec::new()), card: false });
    if in_pc() {
        host::log!("mem: write-only pool {} MiB at {base:#x} in PC memory, opened for the card at its first bind (VICTORY_MEM_POOL_IN_PC=1: no fence, no driver wait, none of the card's memory)", size >> 20);
    }
    let mapped = match dev {
        Some(d) => place(&d, pool.as_mut().unwrap(), true),
        None => true,
    };
    if mapped {
        POOL_BASE.store(base, std::sync::atomic::Ordering::Relaxed);
        POOL_SIZE.store(size, std::sync::atomic::Ordering::Release);
    }
    base
}

/// `gfx` calls this once with the real device, at its D3D12ConfigureVirtualMemoryX answer, before
/// any XMem call (exe: X-74, X-77); the write-only pool then goes onto the card at its own call.
/// Called after the pool, it moves the pool onto the card now.
///
/// Hazard: between freeing the fallback PC memory and the driver's mapping, another thread's allocation of
/// a heap's size or more fails (the fence), and one that lands in the freed range makes the
/// placement fail (then the pool stays in PC memory). Best called before the game starts its
/// worker threads.
/// Dedicated VRAM in bytes for a hardware GPU adapter (`None` for WARP / software).
fn hardware_vram_bytes(dev: &ID3D12Device) -> Option<usize> {
    unsafe {
        let f = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let a = f.EnumAdapterByLuid::<IDXGIAdapter1>(dev.GetAdapterLuid()).ok()?;
        let d = a.GetDesc1().ok()?;
        ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0).then_some(d.DedicatedVideoMemory)
    }
}

/// Whether `dev` runs on a hardware GPU adapter (not WARP / software).
fn is_hardware_adapter(dev: &ID3D12Device) -> bool {
    hardware_vram_bytes(dev).is_some()
}

/// Maximum size of a single write-only pool `GPU_UPLOAD` heap on `dev`.
/// Hardware GPUs with >= 12 GiB dedicated VRAM (e.g. 16 GiB ReBAR GPUs) keep a single
/// contiguous 2,200 MiB pool heap in VRAM end-to-end, avoiding any mid-pool split boundary.
fn max_heap_for(dev: &ID3D12Device) -> usize {
    if hardware_vram_bytes(dev).is_some_and(|v| v >= (12usize << 30)) {
        4 << 30
    } else {
        MAX_HEAP
    }
}

/// Absorb the driver's one-time `GPU_UPLOAD` KMD initialization once at single-threaded boot
/// (`attach_device`) using a small **unfenced** heap (~10 ms instead of ~7,000 ms under a 39-range
/// address-space fence), so all subsequent fenced placements (`graphics heap`, `write-only pool`)
/// finish in ~40–250 ms with zero multi-second stall.
fn warm_fenced_heap(dev: &ID3D12Device) {
    if cfg!(test) {
        return;
    }
    if std::env::var("VICTORY_MEM_FENCE_WARMUP").as_deref() == Ok("0") {
        return;
    }
    if !crate::resources::graphics_heap_goes_to_card() && in_pc() {
        return;
    }
    if upload_heap_type(dev) != D3D12_HEAP_TYPE_GPU_UPLOAD || !is_hardware_adapter(dev) {
        return;
    }
    static WARMED: Once = Once::new();
    WARMED.call_once(|| {
        const WARM_LEN: usize = 64 << 20;
        let t0 = std::time::Instant::now();
        let r = make_heap(
            dev,
            D3D12_HEAP_TYPE_GPU_UPLOAD,
            WARM_LEN,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
        );
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        match r {
            Ok((heap, res, _, tm)) => {
                drop((res, heap));
                host::log!(
                    "mem: unfenced GPU upload heap warm-up ({} MiB) done in {:.0} ms (create/place/map {:.0}/{:.0}/{:.0} ms)",
                    WARM_LEN >> 20,
                    ms,
                    tm[0],
                    tm[1],
                    tm[2],
                );
            }
            Err(e) => {
                host::log!("mem: unfenced GPU upload heap warm-up failed after {:.0} ms: {e}", ms);
            }
        }
    });
}

pub fn attach_device(dev: &ID3D12Device) {
    crate::homes::invalidate_fast_gh();
    crate::homes::clear_card_phase_aliases();
    *DEVICE.lock().unwrap() = Some(Dev(dev.clone()));
    HAS_DEVICE.store(true, std::sync::atomic::Ordering::Release);
    static TIER: std::sync::Once = std::sync::Once::new();
    TIER.call_once(|| host::log!("{}", heap_tier_line(dev)));
    crate::budget::start(dev);
    warm_fenced_heap(dev);
    if let Some(p) = POOL.lock().unwrap().as_mut() {
        if p.heaps.0.is_empty() && !in_pc() {
            POOL_SIZE.store(0, std::sync::atomic::Ordering::Release);
            if place(dev, p, false) {
                POOL_BASE.store(p.base, std::sync::atomic::Ordering::Relaxed);
                POOL_SIZE.store(p.size, std::sync::atomic::Ordering::Release);
            }
        }
    }
    crate::resources::graphics_heap_mapped(None);
}

/// The card's resource heap tier, in words. Tier 2: one heap may hold buffers, targets and other
/// textures together (what targets placed over one shared heap need); tier 1: a heap holds one
/// of those kinds only.
pub(crate) fn heap_tier_line(dev: &ID3D12Device) -> String {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    match unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut _, size_of_val(&o) as u32) } {
        Ok(()) => format!("mem: the card's resource heap tier is {} (2: buffers, targets and other textures may share one heap)", o.ResourceHeapTier.0),
        Err(e) => format!("mem: the card's resource heap tier could not be asked: {e}"),
    }
}

/// Lock-free check for whether `attach_device` has handed down a D3D12 device.
#[inline]
pub(crate) fn has_device() -> bool {
    HAS_DEVICE.load(std::sync::atomic::Ordering::Acquire)
}

/// The device `gfx` handed down, for opening PC memory as heaps.
pub(crate) fn device() -> Option<ID3D12Device3> {
    use windows::core::Interface;
    DEVICE.lock().unwrap().as_ref().and_then(|d| d.0.cast().ok())
}

pub(crate) fn device0() -> Option<ID3D12Device> {
    DEVICE.lock().unwrap().as_ref().map(|d| d.0.clone())
}

/// The card heaps behind the write-only pool: (address, heap, the buffer over the whole heap).
pub fn write_only_heaps() -> Vec<(usize, ID3D12Heap, ID3D12Resource)> {
    POOL.lock().unwrap().as_ref().map(|p| p.heaps.0.clone()).unwrap_or_default()
}

/// Card heap backing the write-only pool or a write-only uncached commit covering `va`:
/// `(heap_base, heap_len, heap, phase0_buf_raw, gpu_upload)`.
pub(crate) fn card_heap_at(va: usize) -> Option<(usize, usize, ID3D12Heap, usize, bool)> {
    use windows::core::Interface;
    if let Some(p) = POOL.lock().unwrap().as_ref() {
        if va >= p.base && va - p.base < p.size {
            for (base, heap, res) in &p.heaps.0 {
                let len = unsafe { res.GetDesc() }.Width as usize;
                if va >= *base && va - *base < len {
                    return Some((*base, len, heap.clone(), res.as_raw() as usize, p.card));
                }
            }
        }
    }
    for h in COMMITS.lock().unwrap().iter() {
        for (base, heap, res) in &h.0 {
            let len = unsafe { res.GetDesc() }.Width as usize;
            if va >= *base && va - *base < len {
                return Some((*base, len, heap.clone(), res.as_raw() as usize, true));
            }
        }
    }
    None
}

pub(crate) fn pool_line() -> String {
    match POOL.lock().unwrap().as_ref() {
        None => "not made".into(),
        Some(p) if p.heaps.0.is_empty() => format!("{} MiB at {:#x}, PC memory", p.size >> 20, p.base),
        Some(p) => format!("{} MiB at {:#x}, {} {} heaps", p.size >> 20, p.base, p.heaps.0.len(), if p.card { "GPU upload" } else { "upload (PC memory)" }),
    }
}

/// The pool's parts: at most `max_heap` each, on the 2 MiB line, end to end.
fn parts(size: usize, max_heap: usize) -> Vec<(usize, usize)> {
    let n = size.div_ceil(max_heap);
    let each = (size / n).div_ceil(LINE) * LINE;
    (0..n).map(|i| (i * each, if i + 1 == n { size - i * each } else { each })).collect()
}

pub(crate) fn reserve_at(va: usize, len: usize) -> bool {
    unsafe { VirtualAlloc2(None, Some(va as _), len, MEM_RESERVE, PAGE_NOACCESS.0, None) as usize == va }
}

pub(crate) fn release(va: usize) {
    crate::bufguard::release_section_backing(va, crate::PAGE);
    unsafe {
        let _ = VirtualFree(va as _, 0, MEM_RELEASE);
    }
}

/// Reserve every free range of at least `min` bytes, except `[keep, keep+keep_len)`.
///
/// Carves `< min` relief pockets (separated by 64 KiB guard reservations, never abutting
/// `[keep, keep + keep_len)`) in both low `< keep` space and 64-bit `>= 4 GiB` space so
/// concurrent `< min` allocations (shader compiler arenas, thread stacks, or driver scratch)
/// during `CreateHeap` are satisfied from relief pockets instead of stealing `keep`.
pub(crate) static FENCES: host::Counter = host::Counter::new("mem: address-space fences raised for a card heap's placement (the driver's one-time wait comes at the first)");
pub(crate) fn fence(min: usize, keep: usize, keep_len: usize) -> Vec<usize> {
    FENCES.hit();
    let mut si = SYSTEM_INFO::default();
    unsafe { GetSystemInfo(&mut si) };
    let (mut va, top) = (si.lpMinimumApplicationAddress as usize, si.lpMaximumApplicationAddress as usize);
    let mut held = Vec::new();
    const LOW_RELIEF_POCKETS: usize = 8;
    const HIGH_RELIEF_POCKETS: usize = 16;
    const FOUR_GIB: usize = 0x1_0000_0000;
    let pocket = ((min / 2) & !(crate::PAGE - 1)).clamp(crate::PAGE, 32 << 20);
    let can_carve = min >= 2 * (1 << 20) && pocket < min;
    let mut low_pockets = if can_carve { LOW_RELIEF_POCKETS } else { 0 };
    let mut high_pockets = if can_carve { HIGH_RELIEF_POCKETS } else { 0 };
    while va < top {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(va as _), &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (b, e) = (mbi.BaseAddress as usize, mbi.BaseAddress as usize + mbi.RegionSize);
        if mbi.State == MEM_FREE {
            // Free ranges start on the 64 KiB line already; cut out the one we keep.
            for (lo, hi) in [(b, e.min(keep)), (b.max(keep + keep_len), e)] {
                // A reservation starts on the 64 KiB line; a free range may not.
                // Also fence any smaller free slice directly abutting `[keep, keep + keep_len)`
                // so it cannot merge with our hole and let the driver map below `keep`.
                let (mut lo, hi) = (lo.next_multiple_of(crate::PAGE), hi & !(crate::PAGE - 1));
                if hi <= lo {
                    continue;
                }
                let abuts_lo = lo == keep + keep_len;
                let abuts_hi = hi == keep;
                // Carve `< min` relief pockets strictly below `keep`, keeping a 64 KiB guard
                // reservation after every pocket so none can merge with another pocket or `keep`.
                while low_pockets > 0 && hi <= keep && hi - lo >= min && lo + pocket + crate::PAGE <= hi {
                    let guard = lo + pocket;
                    if reserve_at(guard, crate::PAGE) {
                        held.push(guard);
                        lo = guard + crate::PAGE;
                        low_pockets -= 1;
                    } else {
                        break;
                    }
                }
                // Carve `< min` relief pockets above 4 GiB (where 64-bit `VirtualAlloc(NULL, ...)`
                // allocates first). If this range abuts `keep + keep_len`, place a 64 KiB guard
                // at `lo` first so no relief pocket can merge with our hole.
                if high_pockets > 0 && hi > FOUR_GIB && hi - lo >= min {
                    let start = lo.max(FOUR_GIB);
                    let need_lead_guard = abuts_lo && start == lo;
                    let prefix_end = if need_lead_guard { start + crate::PAGE } else { start };
                    if prefix_end > lo && prefix_end < hi {
                        if reserve_at(lo, prefix_end - lo) {
                            held.push(lo);
                            lo = prefix_end;
                        }
                    }
                    while high_pockets > 0 && lo >= FOUR_GIB && hi - lo >= min && lo + pocket + crate::PAGE <= hi {
                        let guard = lo + pocket;
                        if reserve_at(guard, crate::PAGE) {
                            held.push(guard);
                            lo = guard + crate::PAGE;
                            high_pockets -= 1;
                        } else {
                            break;
                        }
                    }
                }
                if hi > lo && (hi - lo >= min || abuts_hi || (abuts_lo && lo == keep + keep_len)) {
                    if reserve_at(lo, hi - lo) {
                        held.push(lo);
                    } else {
                        host::log!("mem: fence: {} MiB free at {lo:#x} not reserved: {:?}", (hi - lo) >> 20, unsafe { windows::Win32::Foundation::GetLastError() });
                    }
                }
            }
        }
        va = e;
    }
    held
}

pub(crate) fn upload_heap_type(dev: &ID3D12Device) -> D3D12_HEAP_TYPE {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &mut o as *mut _ as _, size_of_val(&o) as u32) }.is_ok();
    if ok && o.GPUUploadHeapSupported.as_bool() { D3D12_HEAP_TYPE_GPU_UPLOAD } else { D3D12_HEAP_TYPE_UPLOAD }
}

/// Whether `dev` supports native ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` heaps.
pub fn supports_gpu_upload(dev: &ID3D12Device) -> bool {
    upload_heap_type(dev) == D3D12_HEAP_TYPE_GPU_UPLOAD
}

/// Whether internal runtime shader-read tables (`gfx`, `rt`) should use ReBAR
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` VRAM instead of L0 `UPLOAD` / `CUSTOM` host RAM
/// (`VICTORY_INTERNAL_GPU_UPLOAD=0` opts out for A/B comparison).
pub fn internal_gpu_upload_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INTERNAL_GPU_UPLOAD").as_deref() != Ok("0"))
}

/// Heap properties and valid initial resource state for a CPU-written, GPU-read internal buffer:
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` + `STATE_COMMON` when ReBAR is supported and enabled, else
/// `D3D12_HEAP_TYPE_UPLOAD` + `STATE_GENERIC_READ`. Returns `(props, initial_state, is_gpu_upload)`.
pub fn gpu_upload_heap(dev: &ID3D12Device) -> (D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_STATES, bool) {
    if internal_gpu_upload_on() && supports_gpu_upload(dev) {
        (
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON,
            true,
        )
    } else {
        (
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_RESOURCE_STATE_GENERIC_READ,
            false,
        )
    }
}

/// One heap of `len` bytes, a buffer over all of it, mapped: (heap, buffer, processor address).
/// Also returns the milliseconds of CreateHeap, CreatePlacedResource and Map.
pub(crate) fn make_heap(dev: &ID3D12Device, ty: D3D12_HEAP_TYPE, len: usize, flags: D3D12_HEAP_FLAGS) -> windows::core::Result<(ID3D12Heap, ID3D12Resource, usize, [f64; 3])> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
        Alignment: 0,
        Flags: flags,
    };
    let gpu_upload = ty == D3D12_HEAP_TYPE_GPU_UPLOAD;
    let buf = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // The card reads and writes the pool (native-memory.md); an upload heap in PC memory allows reads only.
        Flags: if gpu_upload { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = if gpu_upload { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_GENERIC_READ };
    unsafe {
        let t = std::time::Instant::now();
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&desc, &mut heap)?;
        let t1 = t.elapsed().as_secs_f64() * 1e3;
        let heap = heap.unwrap();
        let mut res: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&heap, 0, &buf, state, None, &mut res)?;
        let t2 = t.elapsed().as_secs_f64() * 1e3;
        let res = res.unwrap();
        let mut p = std::ptr::null_mut();
        res.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p))?;
        Ok((heap, res, p as usize, [t1, t2 - t1, t.elapsed().as_secs_f64() * 1e3 - t2]))
    }
}

/// Commits the card reads and the processor only writes (the "write-only commit, uncached"
/// class): each on its own GPU upload heap from the start, card memory as a PC game keeps its
/// upload data, with nothing to carry. Kept for the run.
static COMMITS: Mutex<Vec<Heaps>> = Mutex::new(Vec::new());
static COMMIT_ON_CARD: host::Counter = host::Counter::new("mem: write-only uncached commits made on GPU upload heaps (card memory)");
static COMMIT_IN_PC: host::Counter = host::Counter::new("mem: write-only uncached commits left in PC memory (slow form: no device, no GPU upload heaps, or the =0 fallback)");

/// Whether the commit at `base` lives on a GPU upload heap.
pub(crate) fn commit_on_card_at(base: usize) -> bool {
    COMMITS.lock().unwrap().iter().any(|h| h.0.first().is_some_and(|x| x.0 == base))
}

/// A processor-written, card-read commit of `size` bytes on a GPU upload heap: its address, or
/// None (then the caller commits PC memory). Below 4 GiB when asked, fenced as the pool is.
/// `VICTORY_MEM_UNCACHED_ON_CARD=0` is the fallback that keeps PC memory.
pub(crate) fn commit_on_card(size: usize, below_4g: bool) -> Option<usize> {
    let made = (|| {
        // Only `below_4g` raises an address-space fence; unfenced commits above 4 GiB can go
        // straight onto GPU upload VRAM even when `VICTORY_MEM_POOL_IN_PC=1`.
        if std::env::var("VICTORY_MEM_UNCACHED_ON_CARD").as_deref() == Ok("0") || (below_4g && in_pc()) {
            return None;
        }
        let dev = device0()?;
        if upload_heap_type(&dev) != D3D12_HEAP_TYPE_GPU_UPLOAD {
            return None;
        }
        let len = size.div_ceil(crate::PAGE) * crate::PAGE;
        let (heap, res, at) = if below_4g {
            let mut req = MEM_ADDRESS_REQUIREMENTS { HighestEndingAddress: 0xFFFF_FFFFusize as _, Alignment: crate::PAGE, ..Default::default() };
            let mut p = [crate::address_requirements(&mut req)];
            let hole = unsafe { VirtualAlloc2(None, None, len, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
            if hole == 0 {
                return None;
            }
            release(hole);
            let f = fence(len, hole, len);
            let r = make_heap(&dev, D3D12_HEAP_TYPE_GPU_UPLOAD, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
            for x in f {
                release(x);
            }
            let (heap, res, at, _) = r.ok()?;
            if at != hole {
                host::log!("mem: a write-only uncached commit's card heap mapped at {at:#x}, not below 4 GiB at {hole:#x}");
                return None;
            }
            (heap, res, at)
        } else {
            let (heap, res, at, _) = make_heap(&dev, D3D12_HEAP_TYPE_GPU_UPLOAD, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS).ok()?;
            (heap, res, at)
        };
        crate::set_home(at, len, &res, 0);
        write_combined_range(at, len);
        crate::ownership::note_write_combined(at, len, crate::ownership::RangeKind::WriteCombinedPiece, "write-only commit, uncached");
        COMMITS.lock().unwrap().push(Heaps(vec![(at, heap, res)]));
        Some(at)
    })();
    if made.is_some() { COMMIT_ON_CARD.hit() } else { COMMIT_IN_PC.hit() };
    made
}

/// `fresh`: the range is only reserved (nothing written yet, nothing to carry over).
/// Returns `true` if the pool range is mapped (either on card heaps or recovered in PC memory),
/// or `false` if the address was lost and nothing is mapped there.
fn place(dev: &ID3D12Device, pool: &mut Pool, fresh: bool) -> bool {
    let (base, size) = (pool.base, pool.size);
    crate::census::opening(base, size);
    let ty = upload_heap_type(dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        host::log!("mem: write-only pool: this adapter has no GPU upload heaps; upload heaps in PC memory");
    }
    let t = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    // What the game wrote before the device came, carried over once.
    let blocks: Vec<(usize, Vec<u8>)> = (0..if fresh { 0 } else { size / crate::PAGE })
        .filter_map(|i| {
            let b = unsafe { std::slice::from_raw_parts((base + i * crate::PAGE) as *const u8, crate::PAGE) };
            b.iter().any(|&x| x != 0).then(|| (i * crate::PAGE, b.to_vec()))
        })
        .collect();
    let parts = parts(size, max_heap_for(dev));
    let min = parts.iter().map(|p| p.1).min().unwrap();
    let end = base + size + SLACK;
    release(base);
    let scan_ms = ms(t);
    let (mut fence_ms, mut unfence_ms, mut n_fenced) = (0.0, 0.0, 0);
    let mut heap_ms = Vec::new();
    let mut heaps = Vec::new();
    let mut why = None;
    for (i, &(off, len)) in parts.iter().enumerate() {
        // This heap's hole: its own range and the slack line after it; the rest held or fenced.
        let (lo, hi) = (base + off, base + off + len + SLACK);
        let hold = hi < end && reserve_at(hi, end - hi);
        let t = std::time::Instant::now();
        let fenced = fence(min, lo, hi - lo);
        fence_ms += ms(t);
        n_fenced += fenced.len();
        let extra = D3D12_HEAP_FLAGS(POOL_HEAP_FLAGS.load(std::sync::atomic::Ordering::Relaxed));
        let made = make_heap(dev, ty, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | extra);
        let t = std::time::Instant::now();
        for f in fenced {
            release(f);
        }
        if hold {
            release(hi);
        }
        unfence_ms += ms(t);
        match made {
            Ok((h, r, p, tm)) if p == base + off => {
                heap_ms.push(tm);
                heaps.push((p, h, r))
            }
            Ok((_, _, p, _)) => {
                why = Some(format!("heap {i} mapped at {p:#x}, not {:#x}", base + off));
                break;
            }
            Err(e) => {
                why = Some(format!("heap {i}: {e}"));
                break;
            }
        }
    }
    // The driver's first heap under a fenced address space waits once (about 15 s on the card,
    // measured by the first_heap probes; not size, not zeroing). Named so a run reads it as load time.
    if let Some(first) = heap_ms.first().filter(|h| h[0] > 1000.0) {
        host::log!("mem: the driver's one-time wait under a fenced address space: {:.0} ms (load time)", first[0]);
    }
    host::log!(
        "mem: write-only pool placement: carry-over scan {scan_ms:.0} ms; fence of {n_fenced} ranges {fence_ms:.0} ms, released in {unfence_ms:.0} ms; heaps (create, place, map) ms: {}",
        heap_ms.iter().map(|h| format!("{:.0}/{:.0}/{:.0}", h[0], h[1], h[2])).collect::<Vec<_>>().join(", ")
    );
    if let Some(why) = why {
        // Back to PC memory at the same address. Everything not yet a heap is free or held; the
        // driver gives a dropped heap's range back late, so wait for it (up to 10 s, load time).
        drop(heaps);
        let t = std::time::Instant::now();
        let mut back = 0;
        while back != base && t.elapsed().as_secs() < 10 {
            back = unsafe { VirtualAlloc2(None, Some(base as _), size + SLACK, MEM_RESERVE, PAGE_NOACCESS.0, None) as usize };
            if back != base {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        let back = if back == base && !unsafe { VirtualAlloc(Some(base as _), size, MEM_COMMIT, PAGE_READWRITE) }.is_null() { back } else { 0 };
        if back != base {
            host::log!("mem: write-only pool: {why}; and its PC memory at {base:#x} could not be taken back");
            gap!("mem: write-only pool lost its address");
            return false;
        }
        for (off, b) in &blocks {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (base + off) as *mut u8, b.len()) };
        }
        crate::census::remade(base, size);
        STAYS_PC.hit();
        host::log!("mem: write-only pool: {why}; stays in PC memory at {base:#x}");
        return true;
    }
    for (off, b) in &blocks {
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (base + off) as *mut u8, b.len()) };
    }
    if !blocks.is_empty() {
        CARRIED.add(blocks.len() as u64);
    }
    crate::census::remade(base, size);
    if ty == D3D12_HEAP_TYPE_GPU_UPLOAD { ON_CARD.hit() } else { ON_UPLOAD.hit() };
    host::log!(
        "mem: write-only pool {} MiB at {base:#x}: {} {} heaps end to end, {} blocks carried over",
        size >> 20,
        heaps.len(),
        if ty == D3D12_HEAP_TYPE_GPU_UPLOAD { "GPU upload" } else { "upload" },
        blocks.len()
    );
    // Under pressure streamed textures give way first, never the pool (PLAN section 5).
    if let Ok(d1) = windows::core::Interface::cast::<ID3D12Device1>(dev) {
        let objs: Vec<Option<ID3D12Pageable>> = heaps.iter().map(|(_, h, _)| windows::core::Interface::cast(h).ok()).collect();
        let pri = vec![D3D12_RESIDENCY_PRIORITY_HIGH; objs.len()];
        if let Err(e) = unsafe { d1.SetResidencyPriority(objs.len() as u32, objs.as_ptr(), pri.as_ptr()) } {
            host::log!("mem: write-only pool: residency priority not set: {e}");
        }
    }
    // Each heap is an enclosing home: resources placed inside it register their own.
    for (at, _, res) in &heaps {
        crate::homes::set_outer_home(*at, unsafe { res.GetDesc() }.Width as usize, res, 0);
    }
    pool.heaps = Heaps(heaps);
    pool.card = ty == D3D12_HEAP_TYPE_GPU_UPLOAD;
    POOL_HAS_HEAPS.store(true, std::sync::atomic::Ordering::Release);
    if pool.card {
        write_combined_range(base, size);
        crate::ownership::note_write_combined(base, size, crate::ownership::RangeKind::WriteCombinedPiece, "write-only pool");
    }
    true
}

#[cfg(test)]
pub(crate) mod probe {
    //! The card part, run as a probe: `cargo test -p mem --lib card::probe -- --ignored --test-threads=1 --nocapture`.
    //! `warp` runs on the software renderer (lane B runs it); `card` opens the real adapter (the orchestrator runs it).
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    pub(crate) fn device(warp: bool) -> ID3D12Device {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter1 = if warp {
                f.EnumWarpAdapter().unwrap()
            } else {
                let mut best: Option<(usize, IDXGIAdapter1, String)> = None;
                let mut i = 0u32;
                while let Ok(cand) = f.EnumAdapters1(i) {
                    i += 1;
                    let Ok(desc) = cand.GetDesc1() else { continue };
                    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                        continue;
                    }
                    let vram = desc.DedicatedVideoMemory;
                    if best.as_ref().is_none_or(|(b, ..)| vram > *b) {
                        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                        let name = String::from_utf16_lossy(&desc.Description[..end]);
                        best = Some((vram, cand, name));
                    }
                }
                let (vram, chosen, name) = best.expect("no hardware DXGI adapter");
                println!("card probe adapter: {name} ({} MiB dedicated VRAM)", vram >> 20);
                chosen
            };
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        }
    }

    /// `device_first`: the order lane C uses (the device at D3D12ConfigureVirtualMemoryX, then the
    /// pool); else the pool first and the move later, with the game's bytes carried over.
    fn run(warp: bool, device_first: bool) {
        let size = 2200 << 20;
        if device_first {
            attach_device(&device(warp));
        }
        let t = std::time::Instant::now();
        let base = write_only_pool(size);
        println!("pool made in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        assert!(base >= WINDOW.0 && base + size <= WINDOW.1 && base % LINE == 0, "pool at {base:#x}");
        unsafe {
            *(base as *mut u64) = 0x5151;
            *((base + size - 8) as *mut u64) = 0x7777;
        }
        if !device_first {
            attach_device(&device(warp));
        }
        println!("{}", pool_line());
        let h = write_only_heaps();
        assert!(!h.is_empty(), "the pool stayed in PC memory: {}", pool_line());
        assert_eq!(h[0].0, base);
        for w in h.windows(2) {
            let len = unsafe { w[0].2.GetDesc().Width } as usize;
            assert_eq!(w[0].0 + len, w[1].0, "heaps not end to end");
        }
        unsafe {
            assert_eq!(*(base as *const u64), 0x5151);
            assert_eq!(*((base + size - 8) as *const u64), 0x7777);
        }
        // Placement is proven by the address; card memory only by the processor's read rate
        // (PROBES C: about 25-45 MB/s from card memory, over 100 from PC memory).
        for (va, _, r) in &h {
            let len = unsafe { r.GetDesc().Width } as usize;
            // 16 MB a place: at 12 MB/s from card memory the check itself would otherwise take most of the probe.
            for at in [*va, *va + len - (16 << 20)] {
                let t = std::time::Instant::now();
                let s: u64 = unsafe { std::slice::from_raw_parts(at as *const u64, (16 << 20) / 8) }.iter().fold(0, |a, &x| a ^ x);
                println!("read 16 MB at {at:#x}: {:.0} MB/s ({s:x})", 16.0 / t.elapsed().as_secs_f64());
            }
        }
        assert_eq!(crate::home(base as u64).map(|g| g.offset), Some(0), "the pool's home");
        // The run's honesty check on the same heaps: none on the card reads fast; WARP's are PC
        // memory and must be caught.
        let fast = crate::honest::check();
        println!("honesty check: {fast} MB of the pool's heaps read like PC memory");
        assert_eq!(fast > 0, warp, "the timed-read check");
        if !warp {
            assert!(POOL.lock().unwrap().as_ref().unwrap().card, "not GPU upload heaps: {}", pool_line());
        }
    }

    /// What absorbs the first pool heap's wait. Each case runs in a process of its own (the wait
    /// is once per process): a small GPU upload heap made first, unfenced or under a fence of its
    /// own, or the pool's heaps made without zeroing. Then the pool, device first, as in a run.
    fn first_heap(warp: bool, case: &str) {
        let dev = device(warp);
        let ty = upload_heap_type(&dev);
        let small = 64 << 20;
        let t = std::time::Instant::now();
        match case {
            "unfenced" => drop(make_heap(&dev, ty, small, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS).unwrap()),
            "unfenced_big" => drop(make_heap(&dev, ty, 1100 << 20, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS).unwrap()),
            "fenced" => {
                let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
                let mut p = [crate::address_requirements(&mut req)];
                let hole = unsafe { VirtualAlloc2(None, None, small + SLACK, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
                release(hole);
                let f = fence(small, hole, small + SLACK);
                let r = make_heap(&dev, ty, small, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
                for x in f {
                    release(x);
                }
                drop(r.unwrap());
            }
            "not_zeroed" => POOL_HEAP_FLAGS.store(D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0, std::sync::atomic::Ordering::Relaxed),
            _ => unreachable!(),
        }
        println!("case {case}: before the pool {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        attach_device(&dev);
        let t = std::time::Instant::now();
        let base = write_only_pool(2200 << 20);
        println!("case {case}: pool made in {:.0} ms ({})", t.elapsed().as_secs_f64() * 1e3, pool_line());
        assert_eq!(write_only_heaps().first().map(|h| h.0), Some(base));
    }

    #[test]
    #[ignore]
    fn card_first_heap_unfenced_warmup() {
        first_heap(false, "unfenced")
    }

    #[test]
    #[ignore]
    fn card_first_heap_unfenced_big_warmup() {
        first_heap(false, "unfenced_big")
    }

    #[test]
    #[ignore]
    fn warp_first_heap_unfenced_big_warmup() {
        first_heap(true, "unfenced_big")
    }

    #[test]
    #[ignore]
    fn card_first_heap_fenced_warmup() {
        first_heap(false, "fenced")
    }

    #[test]
    #[ignore]
    fn card_first_heap_not_zeroed() {
        first_heap(false, "not_zeroed")
    }

    #[test]
    #[ignore]
    fn warp_first_heap_unfenced_warmup() {
        first_heap(true, "unfenced")
    }

    #[test]
    #[ignore]
    fn warp_first_heap_fenced_warmup() {
        first_heap(true, "fenced")
    }

    #[test]
    #[ignore]
    fn warp_first_heap_not_zeroed() {
        first_heap(true, "not_zeroed")
    }

    /// Where the time of making a pool heap goes: one 1,100 MiB GPU upload heap made four ways
    /// (warm-up first), each timed by CreateHeap, CreatePlacedResource and Map.
    fn heap_times(warp: bool) {
        let dev = device(warp);
        let ty = upload_heap_type(&dev);
        let len = 1100 << 20;
        // A fenced case keeps one hole of the heap's size free (with no hole it can only fail: the
        // first version of this probe did that, out of memory, on the card too).
        let one = |flags: D3D12_HEAP_FLAGS, fenced: bool| {
            let f = if fenced {
                let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
                let mut p = [crate::address_requirements(&mut req)];
                let hole = unsafe { VirtualAlloc2(None, None, len + SLACK, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
                release(hole);
                fence(len, hole, len + SLACK)
            } else {
                Vec::new()
            };
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: len as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | flags,
            };
            let t = std::time::Instant::now();
            let mut heap: Option<ID3D12Heap> = None;
            let r = unsafe { dev.CreateHeap(&desc, &mut heap) };
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("    CreateHeap flags {:#x} fenced {fenced} ({} ranges): {ms:.0} ms, {r:?}", flags.0, f.len());
            for x in f {
                release(x);
            }
            ms
        };
        let warm = one(D3D12_HEAP_FLAG_NONE, false);
        println!("heap type {ty:?}; CreateHeap of 1100 MiB: first (warm-up) {warm:.0} ms");
        for (name, flags) in [("zeroed", D3D12_HEAP_FLAG_NONE), ("CREATE_NOT_ZEROED", D3D12_HEAP_FLAG_CREATE_NOT_ZEROED)] {
            println!("  {name}: free {:.0} ms, fenced {:.0} ms", one(flags, false), one(flags, true));
        }
        let (_, _, _, tm) = make_heap(&dev, ty, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS).unwrap();
        println!("  make_heap (create/place/map): {:.0}/{:.0}/{:.0} ms", tm[0], tm[1], tm[2]);
    }

    /// With the fence up and one free hole of the heap's size plus `slack`, how long CreateHeap
    /// takes and where in the hole the heap lands (the low end: bottom-up; the high end: top-down).
    /// Two cases each of slack 0 and slack > 0, so a one-time cost of the first shows as such.
    fn hole_times(warp: bool) {
        let dev = device(warp);
        let ty = upload_heap_type(&dev);
        let len = 1100 << 20;
        for slack in [2usize << 20, 0, 64 << 20, 0] {
            let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
            let mut p = [crate::address_requirements(&mut req)];
            let hole = unsafe { VirtualAlloc2(None, None, len + slack, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
            release(hole);
            let f = fence(LINE, hole, len + slack);
            let t = std::time::Instant::now();
            let r = make_heap(&dev, ty, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            for x in f {
                release(x);
            }
            match r {
                Ok((_, _, at, _)) => println!("slack {} MiB: {ms:.0} ms, heap at hole {:+#x} (high end would be {:+#x})", slack >> 20, at as isize - hole as isize, slack),
                Err(e) => println!("slack {} MiB: {ms:.0} ms, {e}", slack >> 20),
            }
        }
    }

    /// Which heap sizes land in a fenced hole of their own size (smaller ones the driver may
    /// cut from memory it already holds).
    fn small_heaps(warp: bool) {
        let dev = device(warp);
        let ty = upload_heap_type(&dev);
        for len in [64usize << 10, 256 << 10, 1 << 20, 2 << 20, 4 << 20, 16 << 20, 24 << 20, 32 << 20, 48 << 20, 64 << 20, 256 << 20] {
            let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
            let mut p = [crate::address_requirements(&mut req)];
            let hole = unsafe { VirtualAlloc2(None, None, len, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
            release(hole);
            let f = fence(len, hole, len);
            let t = std::time::Instant::now();
            let r = make_heap(&dev, ty, len, D3D12_HEAP_FLAG_NONE);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            for x in f {
                release(x);
            }
            match r {
                Ok((.., at, _)) => println!("{} KiB: {ms:.0} ms, {}", len >> 10, if at == hole { "in the hole".to_string() } else { format!("elsewhere ({at:#x})") }),
                Err(e) => println!("{} KiB: {ms:.0} ms, {e}", len >> 10),
            }
        }
    }

    /// Whether a GPU upload heap of the graphics heap's size lands at a chosen address below 4 GiB
    /// (the graphics heap's home on the card, lane C's proposal), fenced as the pool is.
    fn low_heap(warp: bool) {
        let dev = device(warp);
        let ty = upload_heap_type(&dev);
        let len = 174 << 20;
        let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: (1 << 30) as _, HighestEndingAddress: ((1usize << 32) - 1) as _, Alignment: LINE };
        let mut p = [crate::address_requirements(&mut req)];
        let hole = unsafe { VirtualAlloc2(None, None, len, MEM_RESERVE, PAGE_NOACCESS.0, Some(&mut p)) as usize };
        assert_ne!(hole, 0, "no {} MiB below 4 GiB", len >> 20);
        release(hole);
        let f = fence(len, hole, len);
        let t = std::time::Instant::now();
        let r = make_heap(&dev, ty, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for x in f {
            release(x);
        }
        let (_, res, at, _) = r.unwrap();
        println!("heap type {ty:?}, {} MiB below 4 GiB: {ms:.0} ms, {}", len >> 20, if at == hole { format!("in the hole at {at:#x}") } else { format!("elsewhere ({at:#x}, hole {hole:#x})") });
        println!("its GPU address {:#x}; a processor read {:.0} MB/s", unsafe { res.GetGPUVirtualAddress() }, crate::honest::read_rate(at, 16 << 10));
        assert_eq!(at, hole, "the heap did not land at the chosen address below 4 GiB");
    }

    /// The "write-only commit, uncached" class lands on a GPU upload heap with a card home wherever
    /// the adapter has GPU upload heaps (the card; WARP on current Windows), else PC memory.
    fn uncached_commit(warp: bool) {
        let dev = device(warp);
        let gpu_upload = upload_heap_type(&dev) == D3D12_HEAP_TYPE_GPU_UPLOAD;
        attach_device(&dev);
        let va = crate::virtual_alloc(0, 1 << 20, 0x20401000, 0x283, 0x42404);
        assert_ne!(va, 0);
        unsafe { std::ptr::write_volatile(va as *mut u32, 0x1234) };
        let on_card = commit_on_card_at(va);
        let h = crate::home(va as u64).expect("a home");
        println!("on card: {on_card}; home GPU address {:#x}, {} bytes contiguous", h.gpu, h.contiguous);
        assert_eq!(on_card, gpu_upload, "on a GPU upload heap wherever the adapter has them");
        assert_eq!(unsafe { std::ptr::read_volatile(va as *const u32) }, 0x1234);
        assert_ne!(h.gpu, 0);
    }

    #[test]
    #[ignore]
    fn warp_uncached_commit() {
        uncached_commit(true)
    }

    /// `cargo test -p mem --release --offline card::probe::card_uncached_commit -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn card_uncached_commit() {
        uncached_commit(false)
    }

    #[test]
    #[ignore]
    fn warp_low_heap() {
        low_heap(true)
    }

    #[test]
    #[ignore]
    fn card_low_heap() {
        low_heap(false)
    }

    /// Whether a single 2,200 MiB GPU_UPLOAD heap lands in its fenced hole on the active GPU and
    /// stays in true card VRAM end-to-end (not silently demoted to system RAM).
    #[test]
    #[ignore]
    fn card_single_2200_heap() {
        let dev = device(false);
        let ty = upload_heap_type(&dev);
        assert_eq!(ty, D3D12_HEAP_TYPE_GPU_UPLOAD);
        let len = 2200 << 20;
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: WINDOW.0 as _,
            HighestEndingAddress: (WINDOW.1 - 1) as _,
            Alignment: LINE,
        };
        let mut p = [crate::address_requirements(&mut req)];
        let hole = unsafe { VirtualAlloc2(None, None, len, MEM_RESERVE | VIRTUAL_ALLOCATION_TYPE(0x100000), PAGE_NOACCESS.0, Some(&mut p)) as usize };
        assert_ne!(hole, 0, "no 2200 MiB hole in WINDOW");
        release(hole);
        let f = fence(LINE, hole, len);
        let t = std::time::Instant::now();
        let r = make_heap(&dev, ty, len, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for x in f {
            release(x);
        }
        let (_heap, res, at, tm) = r.unwrap();
        println!(
            "single 2200 MiB GPU_UPLOAD heap: {ms:.0} ms (create/place/map {:.0}/{:.0}/{:.0} ms), at {at:#x} (hole {hole:#x}), gpu {:#x}",
            tm[0],
            tm[1],
            tm[2],
            unsafe { res.GetGPUVirtualAddress() },
        );
        assert_eq!(at, hole, "single 2200 MiB heap did not land in its fenced hole");
        for (label, off) in [("start", 0usize), ("mid", 1100 << 20), ("end", len - (16 << 20))] {
            let rate = crate::honest::read_rate(at + off, 16 << 10);
            println!("  read rate at {label} (+{} MiB): {rate:.0} MB/s", off >> 20);
            assert!(rate < 100.0, "single 2200 MiB heap at {label} read like PC memory ({rate:.0} MB/s)");
        }
    }

    #[test]
    #[ignore]
    fn warp_small_heaps() {
        small_heaps(true)
    }

    #[test]
    #[ignore]
    fn card_small_heaps() {
        small_heaps(false)
    }

    #[test]
    #[ignore]
    fn warp_hole_times() {
        hole_times(true)
    }

    #[test]
    #[ignore]
    fn card_hole_times() {
        hole_times(false)
    }

    #[test]
    #[ignore]
    fn warp_heap_times() {
        heap_times(true)
    }

    #[test]
    #[ignore]
    fn card_heap_times() {
        heap_times(false)
    }

    #[test]
    #[ignore]
    fn warp() {
        run(true, true)
    }

    #[test]
    #[ignore]
    fn warp_device_late() {
        run(true, false)
    }

    #[test]
    fn in_write_only_pool_tracks_bounds_and_invalidates_on_free() {
        let _serial = crate::serial();
        let prev_base = super::POOL_BASE.load(std::sync::atomic::Ordering::Relaxed);
        let prev_size = super::POOL_SIZE.load(std::sync::atomic::Ordering::Acquire);

        let base = 0x1000_0000usize;
        let size = 4 << 20;
        super::POOL_BASE.store(base, std::sync::atomic::Ordering::Relaxed);
        super::POOL_SIZE.store(size, std::sync::atomic::Ordering::Release);

        assert!(super::in_write_only_pool(base, 4096));
        assert!(super::in_write_only_pool(base + 123, size - 123));
        assert!(!super::in_write_only_pool(base, 0));
        assert!(!super::in_write_only_pool(base - 1, 16));
        assert!(!super::in_write_only_pool(base + size - 16, 32));

        // Non-overlapping free keeps the pool range valid.
        super::range_freed(base + size, 4096);
        assert!(super::in_write_only_pool(base, 4096));

        // Overlapping free invalidates immediately.
        super::range_freed(base + 4096, 4096);
        assert!(!super::in_write_only_pool(base, 4096));

        super::POOL_BASE.store(prev_base, std::sync::atomic::Ordering::Relaxed);
        super::POOL_SIZE.store(prev_size, std::sync::atomic::Ordering::Release);
    }

    #[test]
    #[ignore]
    fn card_write_watch_opened_heap_probe() {
        use windows::Win32::System::Memory::{GetWriteWatch, ResetWriteWatch, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE};
        const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
        const WRITE_WATCH_FLAG_RESET: u32 = 1;
        let dev = device(false);
        let dev3: ID3D12Device3 = windows::core::Interface::cast(&dev).unwrap();
        let len = 2usize << 20;
        let ptr = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!ptr.is_null(), "VirtualAlloc MEM_WRITE_WATCH failed");
        let base = ptr as usize;

        // OpenExistingHeapFromAddress on MEM_WRITE_WATCH memory.
        let opened = unsafe { dev3.OpenExistingHeapFromAddress::<ID3D12Heap>(ptr) };
        println!("OpenExistingHeapFromAddress on MEM_WRITE_WATCH: {:?}", opened.as_ref().map(|_| "OK"));
        assert!(opened.is_ok(), "OpenExistingHeapFromAddress failed on MEM_WRITE_WATCH: {opened:?}");
        let heap = opened.unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
        let _res = res.unwrap();

        // Reset write watch, write page 3 (offset 3*4096), and verify GetWriteWatch reports ONLY page 3.
        assert_eq!(unsafe { ResetWriteWatch(ptr, len) }, 0);
        unsafe { *((base + 3 * 4096) as *mut u64) = 0xDEAD_BEEF_CAFE_BABEu64 };
        let mut addrs = vec![std::ptr::null_mut(); 64];
        let mut count = addrs.len();
        let mut gran = 0u32;
        let rc = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, ptr, len, Some(addrs.as_mut_ptr()), Some(&mut count), Some(&mut gran)) };
        println!("GetWriteWatch after 1 write: rc={rc} count={count} gran={gran} addrs={:?}", &addrs[..count]);
        assert_eq!(rc, 0);
        assert_eq!(count, 1);
        assert_eq!(addrs[0] as usize, base + 3 * 4096);

        // Second call with no writes must report 0 dirty pages.
        count = addrs.len();
        let rc2 = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, ptr, len, Some(addrs.as_mut_ptr()), Some(&mut count), Some(&mut gran)) };
        assert_eq!(rc2, 0);
        assert_eq!(count, 0);

        drop((_res, heap));
        unsafe { let _ = VirtualFree(ptr, 0, MEM_RELEASE); }
    }

    #[test]
    #[ignore]
    fn card() {
        run(false, true)
    }
}
