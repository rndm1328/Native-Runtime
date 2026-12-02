//! Opt-in unified CPU-cached `MEM_WRITE_WATCH` + `GPU_UPLOAD` (ReBAR VRAM) mirror for `graphics
//! heap` (`tables and constants` + `write-combined` + `cached`: ~174 MiB contiguous).
//!
//! Enable explicitly with `VICTORY_MEM_GH_MIRROR=1` (when `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD` is
//! not set). Default OFF: the default graphics-heap layout places the console-WC parts (`tables
//! and constants` + `write-combined`, 74 MiB) directly on `GPU_UPLOAD` VRAM with zero write-watch
//! or double-copy overhead, and keeps `cached` (100 MiB) in 100% coherent CPU-cached PC memory so
//! per-buffer GPU writes (`Access::Write`) never split-brain against pre-existing or whole-heap
//! SRVs or cause render-thread wait deadlocks / `GetWriteWatch` flush overhead.
//!
//! When enabled:
//! 1. **Zero split truncation**: the title's single ~174 MiB global buffer resource/view at
//!    `tables and constants` covers the entire span through the end of `cached` on one contiguous
//!    VRAM buffer (`vram_home` / `contains_whole`).
//! 2. **Zero write-combine CPU read penalty**: `[base, base + len)` stays in CPU-cached private
//!    RAM (`MEM_WRITE_WATCH`).
//! 3. **Dirty CPU->VRAM flush + per-buffer UAV fallback**:
//!    - At `queue_execute` (`flush()`), `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` harvests dirty
//!      4 KiB pages, coalesces contiguous runs, and copies them from `MEM_WRITE_WATCH` RAM into
//!      the persistently-mapped `GPU_UPLOAD` VRAM mirror followed by `_mm_sfence()`. Copying
//!      `RAM -> VRAM` never modifies `pc_res` (`MEM_WRITE_WATCH` RAM), so dirty CPU writes on
//!      64 KiB pages that also host a UAV buffer are still flushed into `vram_res` instead of
//!      leaving `vram_res` readers seeing stale zeros.
//!    - Any 64 KiB page touched by a per-buffer GPU write (`Access::Write`, `bytes < 64 MiB`) is
//!      latched in `uav_pages`, bumps `homes::bump_home_gen()`, and routes subsequent per-buffer
//!      accesses on that page to `pc_res` (`OpenExistingHeapFromAddress`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::{
    GetWriteWatch, ResetWriteWatch, VirtualAlloc2, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE,
    VIRTUAL_ALLOCATION_TYPE,
};

const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
const WRITE_WATCH_FLAG_RESET: u32 = 1;
const SYS_PAGE: usize = 4096;
const PAGE64: usize = crate::PAGE;
/// Up to 256 MiB tracked in a fixed 512-byte L1-resident 64 KiB page bitmap (`4096` pages).
const MAX_UAV_WORDS: usize = 64;
/// Buffer writes >= 64 MiB (the title's single 174 MiB whole-heap descriptor) stay on the unified
/// VRAM mirror; smaller per-buffer writes latch their specific 64 KiB pages in `uav_pages`.
const WHOLE_HEAP_WRITE_CUTOFF: u64 = 64 << 20;

struct WatchBuf(Vec<*mut std::ffi::c_void>);
unsafe impl Send for WatchBuf {}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static MIRROR_BASE: AtomicUsize = AtomicUsize::new(0);
static MIRROR_END: AtomicUsize = AtomicUsize::new(0);
/// Serializes `flush()` and owns the reusable `GetWriteWatch` output buffer so `flush()` only
/// takes `MIRROR.read()`, never blocking concurrent `heap_at()` / `binding_for()` readers.
static FLUSH_LOCK: Mutex<WatchBuf> = Mutex::new(WatchBuf(Vec::new()));

static INSTALLED: host::Counter = host::Counter::new(
    "mem: graphics heap moved to unified CPU-cached MEM_WRITE_WATCH + GPU_UPLOAD VRAM mirror",
);
static FLUSH_CALLS: host::Counter = host::Counter::new(
    "mem: gh_mirror flushes with dirty pages copied to VRAM",
);
static FLUSH_PAGES: host::Counter = host::Counter::new(
    "mem: gh_mirror dirty 4 KiB pages copied to VRAM mirror",
);
static FLUSH_BYTES: host::Counter = host::Counter::new(
    "mem: gh_mirror dirty bytes copied to VRAM mirror",
);
static FLUSH_US: host::Counter = host::Counter::new(
    "mem: gh_mirror microseconds in GetWriteWatch + ReBAR memcpy",
);
static UAV_PAGES_MARKED: host::Counter = host::Counter::new(
    "mem: gh_mirror 64 KiB pages routed to coherent PC fallback on per-buffer GPU write",
);

/// Lock-free binding published inside `homes::FastGhSlot` so `fast_gh_home_lent` / `fast_gh_home`
/// / `fast_gh_gpu_at` can route UAV-touched 64 KiB pages to `pc_res` with one L1-cached load.
pub(crate) struct MirrorBinding {
    pub len: usize,
    pub cached_class: u8,
    pub pc_res: ID3D12Resource,
    pub pc_gpu_base: u64,
    uav_pages: Box<[AtomicU64; MAX_UAV_WORDS]>,
    uav_any: AtomicBool,
}
unsafe impl Send for MirrorBinding {}
unsafe impl Sync for MirrorBinding {}

impl MirrorBinding {
    #[inline(always)]
    pub(crate) fn is_uav_range(&self, off: usize, bytes: u64) -> bool {
        if !self.uav_any.load(Ordering::Acquire) || bytes >= WHOLE_HEAP_WRITE_CUTOFF {
            return false;
        }
        let span = (bytes.max(1) as usize).min(self.len.saturating_sub(off));
        if span == 0 {
            return false;
        }
        let p0 = off / PAGE64;
        let p1 = (off + span - 1) / PAGE64;
        for p in p0..=p1 {
            let w = p >> 6;
            if w < MAX_UAV_WORDS && (self.uav_pages[w].load(Ordering::Acquire) & (1u64 << (p & 63))) != 0 {
                return true;
            }
        }
        false
    }

    /// Record a per-buffer GPU write (`Access::Write`) covering `[off, off + bytes)`. Returns
    /// `true` if this write should route to `pc_res` (`bytes < WHOLE_HEAP_WRITE_CUTOFF`).
    #[inline]
    pub(crate) fn note_write(&self, off: usize, bytes: u64) -> bool {
        if bytes >= WHOLE_HEAP_WRITE_CUTOFF {
            return false;
        }
        // Unsized root UAV writes (`bytes == 0`) do not carry a byte extent; latch at least a
        // full 64 KiB span starting at `off` (covering any cross-page tail) rather than 1 byte.
        let raw_span = if bytes == 0 { PAGE64 } else { bytes as usize };
        let span = raw_span.min(self.len.saturating_sub(off));
        if span == 0 {
            return false;
        }
        let p0 = off / PAGE64;
        let p1 = (off + span - 1) / PAGE64;
        let mut newly_marked = 0u64;
        for p in p0..=p1 {
            let w = p >> 6;
            if w < MAX_UAV_WORDS {
                let bit = 1u64 << (p & 63);
                if (self.uav_pages[w].fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
                    newly_marked += 1;
                }
            }
        }
        if newly_marked > 0 {
            self.uav_any.store(true, Ordering::Release);
            crate::homes::bump_home_gen();
            UAV_PAGES_MARKED.add(newly_marked);
        }
        true
    }

    #[inline(always)]
    fn is_uav_page64(&self, p64: usize) -> bool {
        if !self.uav_any.load(Ordering::Acquire) {
            return false;
        }
        let w = p64 >> 6;
        w < MAX_UAV_WORDS && (self.uav_pages[w].load(Ordering::Acquire) & (1u64 << (p64 & 63))) != 0
    }
}

struct MirrorState {
    base: usize,
    len: usize,
    vram_cpu: usize,
    vram_heap: ID3D12Heap,
    vram_res: ID3D12Resource,
    _pc_heap: ID3D12Heap,
    binding: Arc<MirrorBinding>,
}
unsafe impl Send for MirrorState {}
unsafe impl Sync for MirrorState {}

static MIRROR: RwLock<Option<MirrorState>> = RwLock::new(None);

/// Whether the opt-in unified `MEM_WRITE_WATCH` + `GPU_UPLOAD` graphics-heap mirror is enabled.
/// Default OFF (`VICTORY_MEM_GH_MIRROR=1` enables it unless `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD`
/// is explicitly set).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        return false; // unit tests opt in explicitly via `install_at` so existing GH tests stay deterministic
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            if std::env::var_os("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD").is_some() {
                return false;
            }
            std::env::var("VICTORY_MEM_GH_MIRROR").as_deref() == Ok("1")
        })
    }
}

/// Backing `GPU_UPLOAD` mirror heap for `homes::aligned_card_heap` (`+64 KiB`/`+128 KiB` phase
/// aliases for non-power-of-two structured buffers). Returns `None` for UAV-latched pages so
/// phase aliases never bypass `pc_res`.
pub(crate) fn heap_at(va: usize) -> Option<(usize, usize, ID3D12Heap, usize)> {
    if !contains(va, 1) {
        return None;
    }
    let g = MIRROR.read().unwrap_or_else(|e| e.into_inner());
    let m = g.as_ref()?;
    if va < m.base || va >= m.base + m.len {
        return None;
    }
    if m.binding.is_uav_page64((va - m.base) / PAGE64) {
        return None;
    }
    Some((m.base, m.len, m.vram_heap.clone(), m.vram_res.as_raw() as usize))
}

/// Fast lock-free check whether `[va, va + len)` overlaps an installed `gh_mirror` range.
#[inline]
pub(crate) fn contains(va: usize, len: usize) -> bool {
    if !ACTIVE.load(Ordering::Acquire) || len == 0 {
        return false;
    }
    let lo = MIRROR_BASE.load(Ordering::Relaxed);
    let hi = MIRROR_END.load(Ordering::Relaxed);
    va < hi && va.saturating_add(len) > lo
}

/// Fast lock-free check whether `[va, va + len)` lies wholly inside an installed `gh_mirror` range.
#[inline]
pub(crate) fn contains_whole(va: usize, len: usize) -> bool {
    if !ACTIVE.load(Ordering::Acquire) || len == 0 {
        return false;
    }
    let lo = MIRROR_BASE.load(Ordering::Relaxed);
    let hi = MIRROR_END.load(Ordering::Relaxed);
    va >= lo && va.saturating_add(len) <= hi
}

/// Backing unified `GPU_UPLOAD` mirror `(heap, buffer, offset)` for `resources::made` when
/// `[va, va + len)` lies wholly inside the active `gh_mirror` range (prevents 3-part splits on
/// the title's whole-heap buffer resource).
pub(crate) fn vram_home(va: usize, len: usize) -> Option<(ID3D12Heap, ID3D12Resource, u64)> {
    if !contains_whole(va, len) {
        return None;
    }
    let g = MIRROR.read().unwrap_or_else(|e| e.into_inner());
    let m = g.as_ref()?;
    if va < m.base || va.saturating_add(len) > m.base + m.len {
        return None;
    }
    Some((m.vram_heap.clone(), m.vram_res.clone(), (va - m.base) as u64))
}

/// Install the unified `MEM_WRITE_WATCH` + `GPU_UPLOAD` mirror at exact game address `[va, va+len)`
/// after the caller has already unmapped & freed the placeholder at `[va, va+len)` and saved any
/// `carried` pages `(page_va, bytes)`. Returns `(vram_res, binding)` on success.
///
/// On failure, callers should restore the placeholder cleanly (no partial state is left behind).
pub(crate) fn install_at(
    dev: &ID3D12Device,
    va: usize,
    len: usize,
    cached_class: u8,
    carried: &[(usize, Vec<u8>)],
    allow_upload_fallback: bool,
) -> Result<(ID3D12Resource, Arc<MirrorBinding>), String> {
    if len == 0 || len % PAGE64 != 0 || len / PAGE64 > MAX_UAV_WORDS * 64 {
        return Err(format!("gh_mirror length {len:#x} out of bounds"));
    }
    let ty = crate::card::upload_heap_type(dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD && !allow_upload_fallback {
        return Err("adapter does not support GPU_UPLOAD heaps".into());
    }
    let dev3: ID3D12Device3 = dev.cast().map_err(|e| format!("ID3D12Device3 unavailable: {e}"))?;

    // 1. Allocate CPU-cached MEM_WRITE_WATCH private RAM at exact game address `va` (no fence!).
    let ptr = unsafe {
        VirtualAlloc2(
            None,
            Some(va as _),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE.0,
            None,
        )
    };
    if ptr as usize != va {
        if !ptr.is_null() {
            crate::card::release(ptr as usize);
        }
        return Err(format!(
            "VirtualAlloc2 MEM_WRITE_WATCH at {va:#x} ({} MiB) landed at {:#x} (err {:?})",
            len >> 20,
            ptr as usize,
            unsafe { windows::Win32::Foundation::GetLastError() }
        ));
    }

    // 2. Open `[va, va + len)` as a coherent PC heap for per-buffer UAV write fallback.
    let (pc_heap, pc_res) = match (|| -> windows::core::Result<(ID3D12Heap, ID3D12Resource)> {
        let h: ID3D12Heap = unsafe { dev3.OpenExistingHeapFromAddress(ptr) }?;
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
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreatePlacedResource(&h, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)? };
        Ok((h, r.unwrap()))
    })() {
        Ok(pair) => pair,
        Err(e) => {
            crate::card::release(va);
            return Err(format!("OpenExistingHeapFromAddress on MEM_WRITE_WATCH failed: {e}"));
        }
    };
    let pc_gpu_base = unsafe { pc_res.GetGPUVirtualAddress() };

    // 3. Allocate the unfenced unified GPU_UPLOAD (ReBAR VRAM) mirror buffer.
    let (vram_heap, vram_res, vram_cpu, _) = match crate::card::make_heap(
        dev,
        ty,
        len,
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    ) {
        Ok(h) => h,
        Err(e) => {
            drop((pc_res, pc_heap));
            crate::card::release(va);
            return Err(format!("GPU_UPLOAD mirror heap ({} MiB) failed: {e}", len >> 20));
        }
    };

    // 4. Populate initial carried bytes in both CPU-cached RAM and VRAM mirror, then zero-sync
    //    and clear the initial write-watch bitmap.
    unsafe {
        std::ptr::write_bytes(vram_cpu as *mut u8, 0, len);
        for (at, bytes) in carried {
            if *at >= va && *at + bytes.len() <= va + len {
                let off = *at - va;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), *at as *mut u8, bytes.len());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (vram_cpu + off) as *mut u8, bytes.len());
            }
        }
        sfence();
        let _ = ResetWriteWatch(ptr, len);
    }

    let binding = Arc::new(MirrorBinding {
        len,
        cached_class,
        pc_res,
        pc_gpu_base,
        uav_pages: Box::new(std::array::from_fn(|_| AtomicU64::new(0))),
        uav_any: AtomicBool::new(false),
    });

    let state = MirrorState {
        base: va,
        len,
        vram_cpu,
        vram_heap,
        vram_res: vram_res.clone(),
        _pc_heap: pc_heap,
        binding: Arc::clone(&binding),
    };

    *MIRROR.write().unwrap() = Some(state);
    MIRROR_BASE.store(va, Ordering::Relaxed);
    MIRROR_END.store(va + len, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Release);
    INSTALLED.hit();
    Ok((vram_res, binding))
}

/// Harvest dirty 4 KiB pages via `GetWriteWatch(WRITE_WATCH_FLAG_RESET)`, coalesce contiguous
/// runs (excluding any 64 KiB page latched in `uav_pages`), copy them into the persistently-mapped
/// `GPU_UPLOAD` VRAM mirror, and issue `_mm_sfence()` so all writes are visible before GPU submit.
pub fn flush() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut watch_guard = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let guard = MIRROR.read().unwrap_or_else(|e| e.into_inner());
    let Some(m) = guard.as_ref() else {
        return;
    };
    let need = (m.len / SYS_PAGE).max(1);
    if watch_guard.0.len() < need {
        watch_guard.0.resize(need, std::ptr::null_mut());
    }
    let watch_buf = &mut watch_guard.0;
    let t0 = std::time::Instant::now();
    let mut total_pages = 0usize;
    let mut total_bytes = 0usize;
    loop {
        let mut count = watch_buf.len();
        let mut gran = 0u32;
        let rc = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                m.base as *const std::ffi::c_void,
                m.len,
                Some(watch_buf.as_mut_ptr()),
                Some(&mut count),
                Some(&mut gran),
            )
        };
        if rc != 0 || count == 0 {
            break;
        }
        let page_sz = (gran as usize).max(SYS_PAGE);
        // Sort returned addresses so adjacent dirty pages coalesce into single wide WC memcpys.
        let slice = &mut watch_buf[..count];
        slice.sort_unstable_by_key(|&p| p as usize);
        let mut run_start = 0usize;
        let mut run_len = 0usize;
        let base = m.base;
        let end = base + m.len;
        let vram_cpu = m.vram_cpu;
        let flush_run = |rs: usize, rl: usize, copied: &mut usize| {
            if rl == 0 {
                return;
            }
            let off = rs - base;
            unsafe {
                std::ptr::copy_nonoverlapping(rs as *const u8, (vram_cpu + off) as *mut u8, rl);
            }
            *copied += rl;
        };
        for &p in slice.iter() {
            let addr = p as usize;
            if addr < base || addr + page_sz > end {
                continue;
            }
            // Note: do NOT skip UAV-latched 64 KiB pages here. `flush()` copies from CPU RAM
            // (`m.base` == `pc_res`) into `vram_res` and never writes to `pc_res`; skipping these
            // pages starved `vram_res` (and whole-heap / pre-existing SRVs) of CPU writes to
            // unrelated buffers sharing the same 64 KiB page.
            total_pages += 1;
            if run_len > 0 && addr == run_start + run_len {
                run_len += page_sz;
            } else {
                flush_run(run_start, run_len, &mut total_bytes);
                run_start = addr;
                run_len = page_sz;
            }
        }
        flush_run(run_start, run_len, &mut total_bytes);
        if count < watch_buf.len() {
            break;
        }
    }
    if total_bytes > 0 {
        sfence();
        FLUSH_CALLS.hit();
        FLUSH_PAGES.add(total_pages as u64);
        FLUSH_BYTES.add(total_bytes as u64);
        let us = t0.elapsed().as_micros() as u64;
        FLUSH_US.add(us);
        host::meter::count("mem: gh_mirror dirty bytes copied to VRAM mirror", total_bytes as u64, false);
        host::meter::count("mem: gh_mirror microseconds in GetWriteWatch + ReBAR memcpy", us, false);
    }
}

/// Tear down the mirror if its virtual range is freed by the game.
pub(crate) fn range_freed(va: usize, len: usize) {
    if !contains(va, len) {
        return;
    }
    let _serial = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ACTIVE.store(false, Ordering::Release);
    MIRROR_BASE.store(0, Ordering::Relaxed);
    MIRROR_END.store(0, Ordering::Relaxed);
    let old = MIRROR.write().unwrap_or_else(|e| e.into_inner()).take();
    drop(old);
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
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE};

    #[test]
    fn gh_mirror_tracks_dirty_pages_coalesces_copies_and_excludes_uav_pages() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true); // WARP (uses UPLOAD fallback for unit test)
        let len = 4 * PAGE64; // 256 KiB
        // Reserve and immediately free a 64 KiB-aligned hole so install_at has a clean address.
        let probe = unsafe { VirtualAlloc(None, len, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!probe.is_null());
        let base = probe as usize;
        unsafe { let _ = VirtualFree(probe, 0, MEM_RELEASE); }

        let initial_page = vec![0x3Au8; PAGE64];
        let (vram_res, binding) = install_at(&dev, base, len, 1, &[(base, initial_page)], true)
            .expect("gh_mirror install on WARP");
        assert!(contains(base, len));
        assert_eq!(unsafe { *(base as *const u8) }, 0x3A);

        // Publish through homes::publish_mirrored_fast_gh and verify lock-free fast-path routing.
        crate::set_home(base, len, &vram_res, 0);
        crate::homes::publish_mirrored_fast_gh(base, len, &vram_res, Arc::clone(&binding));
        let h_read0 = crate::home_covering_lent(base as u64, 4096, crate::Access::Read).unwrap();
        assert_eq!(h_read0.resource(), vram_res.as_raw(), "non-UAV read routes to VRAM mirror");
        assert_eq!(h_read0.pc, 0, "VRAM mirror read counts 0 slow-form PC binds");

        // Helper to read bytes out of the VRAM mirror's persistently-mapped pointer.
        let mirror_byte = |off: usize| -> u8 {
            let g = MIRROR.read().unwrap();
            let m = g.as_ref().unwrap();
            unsafe { *((m.vram_cpu + off) as *const u8) }
        };
        assert_eq!(mirror_byte(0), 0x3A, "carried initial bytes mirrored immediately");
        assert_eq!(mirror_byte(PAGE64), 0);

        // Write two adjacent 4 KiB pages on page64 #1 (offset PAGE64 and PAGE64 + 4096) and flush.
        unsafe {
            *((base + PAGE64) as *mut u64) = 0x1122_3344_5566_7788;
            *((base + PAGE64 + SYS_PAGE) as *mut u64) = 0xAABB_CCDD_EEFF_0011;
        }
        flush();
        assert_eq!(mirror_byte(PAGE64), 0x88);
        assert_eq!(mirror_byte(PAGE64 + SYS_PAGE), 0x11);

        // Subsequent flush with no writes is a clean no-op.
        let calls_before = FLUSH_CALLS.get();
        flush();
        assert_eq!(FLUSH_CALLS.get(), calls_before);

        // Whole-range check: unified mirror prevents resource_spans splitting and answers vram_home.
        assert!(contains_whole(base, len));
        assert!(vram_home(base, len).is_some());
        assert!(crate::resource_spans(base as u64, len as u64).is_none());

        // Per-buffer GPU write on page64 #2 routes to coherent pc_res, bumps home_gen, and latches
        // uav_pages so subsequent per-buffer reads on page64 #2 also hit pc_res, while CPU writes
        // to page64 #2 are still flushed into vram_res (no stale-zero starvation for shared pages).
        let gen0 = crate::home_gen();
        let h_write2 = crate::home_covering_lent((base + 2 * PAGE64) as u64, 4096, crate::Access::Write).unwrap();
        assert_eq!(h_write2.resource(), binding.pc_res.as_raw(), "per-buffer GPU write routes to coherent PC fallback");
        assert_ne!(h_write2.pc, 0);
        assert!(crate::home_gen() > gen0, "new UAV page latch bumps home_gen");
        let h_read2 = crate::home_covering_lent((base + 2 * PAGE64) as u64, 4096, crate::Access::Read).unwrap();
        assert_eq!(h_read2.resource(), binding.pc_res.as_raw(), "subsequent read on UAV page hits coherent PC fallback");
        assert!(!binding.is_uav_range(0, WHOLE_HEAP_WRITE_CUTOFF), "whole-heap global SRV stays on unified VRAM mirror");
        unsafe { *((base + 2 * PAGE64) as *mut u8) = 0xEE };
        flush();
        assert_eq!(mirror_byte(2 * PAGE64), 0xEE, "CPU write on UAV-latched 64 KiB page still flushes to vram_res");

        // Whole-heap write (>= 64 MiB) does not latch UAV pages.
        assert!(!binding.note_write(0, WHOLE_HEAP_WRITE_CUTOFF));
        assert!(!binding.is_uav_range(3 * PAGE64, 4096));

        crate::clear_home(base, len);
        drop((vram_res, binding));
        range_freed(base, len);
        assert!(!contains(base, len));
        crate::card::release(base);
    }
}
