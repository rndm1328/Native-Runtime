//! Physical pages as pages of sections, mapped as section views into real Windows placeholders,
//! exactly where and when the game maps them.
//!
//! One `XMemAllocatePhysicalPages` call is one pagefile-backed section, committed whole (SEC_COMMIT,
//! so a Direct3D 12 heap can later be opened over it). A page's number is its index in one
//! process-wide index space, shifted left by 4: the game stores `page >> 4` in 21-bit fields
//! and uses 0 for "no page" (exe: X-73, X-76), so indices start at 1 and stay below 2^21.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Once;
use windows::Win32::Foundation::{CloseHandle, GetLastError, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::*;
use windows::Win32::System::SystemInformation::GetTickCount64;
use windows::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId, SwitchToThread};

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
pub(crate) static MAP_VIEW_CALLS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls (under state lock)");
static MAP_VIEW_FAILS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls that failed (placeholder needed split or page-by-page fallback)");
static MAP_VIEW_PAGE_FALLBACK: host::Counter = host::Counter::new("mem: multi-page map_run calls that fell back to page-by-page mapping");
static MAP_VIEW_OVER_1MS: host::Counter = host::Counter::new("mem: MapViewOfFile3 calls over 1 ms");
pub(crate) static UNMAP_VIEW_CALLS: host::Counter = host::Counter::new("mem: UnmapViewOfFile2 calls (under state lock)");
static UNMAP_VIEW_OVER_1MS: host::Counter = host::Counter::new("mem: UnmapViewOfFile2 calls over 1 ms");
static SPLIT_CALLS: host::Counter = host::Counter::new("mem: VirtualFree(split) calls (under state lock)");
static COALESCE_CALLS: host::Counter = host::Counter::new("mem: VirtualFree(coalesce) calls (under state lock)");
pub(crate) static GPU_WIN_MAPS_SKIPPED: host::Counter = host::Counter::new("mem: virtual-only GPU-window pages mapped without MapViewOfFile3");
pub(crate) static GPU_WIN_UNMAPS_SKIPPED: host::Counter = host::Counter::new("mem: virtual-only GPU-window pages unmapped without UnmapViewOfFile2");
pub(crate) static CPU_UNMAP_DEFERRED: host::Counter = host::Counter::new("mem: deferred processor-window pages unmapped without UnmapViewOfFile2");
pub(crate) static CPU_UNMAP_REUSED_HIT: host::Counter = host::Counter::new("mem: deferred processor-window pages remapped with same backing without MapViewOfFile3");
pub(crate) static CPU_UNMAP_FLUSHED_ON_REMAP: host::Counter = host::Counter::new("mem: deferred processor-window kernel views unmapped on conflicting remap");
pub(crate) static NOOP_REMAPS: host::Counter = host::Counter::new("mem: no-op page remaps skipped (same section and offset already mapped)");
pub(crate) static PLACEHOLDERS_COALESCED: host::Counter = host::Counter::new("mem: fragmented placeholders coalesced before MapViewOfFile3");
pub(crate) static TRACKED_MAP_FALLBACK: host::Counter = host::Counter::new("mem: tracked placeholder maps that fell back to try/split/retry (expected 0)");
pub(crate) static SPLIT_FAULT_RETRIED: host::Counter = host::Counter::new("mem: concurrent faults during partial-unmap view split or live remap retried once the view returned");
pub(crate) static SPLIT_FAULT_TIMEOUT: host::Counter = host::Counter::new("mem: concurrent faults during partial-unmap view split that hit the VEH wait deadline and were passed on");

const SPLIT_RECENT_CAP: usize = 256;
/// Grace window after a split/remap completes during which a thread whose `#PF` entered kernel
/// dispatch just before `MapViewOfFile3` finished can still retry cleanly; stale ranges expire
/// automatically so later faults (e.g. buffer-guard faults) never enter the retry path.
const SPLIT_RECENT_TTL_MS: u64 = 500;
/// Upper bound waiting lock-free for an in-flight `UnmapViewOfFile2` -> `MapViewOfFile3` split
/// (or multi-split scatter batch holding `mem::STATE`) to finish.
const SPLIT_WAIT_CAP_MS: u64 = 250;
/// Upper bound retrying non-blocking `VIEWS_CACHE.try_read()` in the VEH handler (>= 3
/// `GetTickCount64` ticks so a single timer tick cannot expire the retry immediately).
const SPLIT_VIEW_TRY_CAP_MS: u64 = 50;

struct RecentSplitSlot {
    lo: AtomicUsize,
    hi: AtomicUsize,
    /// Monotonic `GetTickCount64().max(1)` timestamp written on `SplitGuard::enter` and refreshed
    /// on `SplitGuard::drop`; `0` means unused.
    stamp_ms: AtomicU64,
}

impl RecentSplitSlot {
    const fn empty() -> Self {
        Self {
            lo: AtomicUsize::new(0),
            hi: AtomicUsize::new(0),
            stamp_ms: AtomicU64::new(0),
        }
    }
}

static SPLIT_VEH: Once = Once::new();
static SPLIT_EPOCH: AtomicU64 = AtomicU64::new(0);
static SPLIT_OWNER_TID: AtomicU32 = AtomicU32::new(0);
static SPLIT_ACTIVE_COUNT: AtomicU32 = AtomicU32::new(0);
/// Active transiently-unmapped kept/remapped ranges (slot 0 = map replace, 1 = unmap left, 2 = unmap right).
static SPLIT_ACTIVE: [(AtomicUsize, AtomicUsize); 3] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 3];
/// Recent kept/remapped ranges with a short monotonic TTL (`SPLIT_RECENT_TTL_MS`) so a thread
/// whose `#PF` entered kernel dispatch just before `MapViewOfFile3` finished still retries cleanly
/// once `VirtualQuery` confirms the view is back, without keeping old ranges eligible for the run.
static SPLIT_RECENT: [RecentSplitSlot; SPLIT_RECENT_CAP] =
    [const { RecentSplitSlot::empty() }; SPLIT_RECENT_CAP];
static SPLIT_RECENT_NEXT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn now_tick_ms() -> u64 {
    unsafe { GetTickCount64() }.max(1)
}

#[inline]
fn va_in_slots(va: usize, slots: &[(AtomicUsize, AtomicUsize)]) -> bool {
    for (a_lo, a_hi) in slots {
        let hi = a_hi.load(Ordering::Acquire);
        if hi == 0 || va >= hi {
            continue;
        }
        let lo = a_lo.load(Ordering::Acquire);
        if lo != 0 && va >= lo && a_hi.load(Ordering::Acquire) == hi {
            return true;
        }
    }
    false
}

#[inline]
fn va_in_recent_at(va: usize, now_ms: u64) -> bool {
    for slot in &SPLIT_RECENT {
        let stamp = slot.stamp_ms.load(Ordering::Acquire);
        if stamp == 0 || now_ms.saturating_sub(stamp) > SPLIT_RECENT_TTL_MS {
            continue;
        }
        let hi = slot.hi.load(Ordering::Acquire);
        if hi == 0 || va >= hi {
            continue;
        }
        let lo = slot.lo.load(Ordering::Acquire);
        if lo != 0
            && va >= lo
            && slot.hi.load(Ordering::Acquire) == hi
            && slot.stamp_ms.load(Ordering::Acquire) == stamp
        {
            return true;
        }
    }
    false
}

/// Non-blocking check that `va` is covered by a real (non-virtual-only) mapped view in `VIEWS_CACHE`.
/// Uses `try_read()` with a brief bounded spin/yield so the VEH handler can never deadlock against
/// any lock held on the faulting thread.
fn view_is_mapped_nonblocking(va: usize) -> bool {
    let deadline = now_tick_ms().saturating_add(SPLIT_VIEW_TRY_CAP_MS);
    let mut spins = 0u32;
    loop {
        match VIEWS_CACHE.try_read() {
            Ok(g) => {
                return g
                    .range(..=va)
                    .next_back()
                    .is_some_and(|(&b, v)| !v.virtual_only && va < b + v.len);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let g = e.into_inner();
                return g
                    .range(..=va)
                    .next_back()
                    .is_some_and(|(&b, v)| !v.virtual_only && va < b + v.len);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                spins = spins.wrapping_add(1);
                if spins >= 64 && now_tick_ms() > deadline {
                    return false;
                }
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    unsafe { let _ = SwitchToThread(); }
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageAccess {
    Ready,
    Protected,
    NotMapped,
}

/// Outcome of attempting to materialize a `virtual_only` GPU-window tile inside `gpu_window_fault`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaterializeOutcome {
    /// Transitioned a `virtual_only` tile into a real `PAGE_READWRITE` Windows view.
    Materialized,
    /// A concurrent thread already materialized the tile before we acquired `mem::STATE`, and
    /// `VirtualQuery` confirms the faulting page is now committed and accessible.
    AlreadyReady,
    /// Could not materialize; caller should continue searching exception handlers.
    Unhandled(&'static str),
}

#[inline]
fn query_page_access(fault_va: usize, is_write: bool) -> PageAccess {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(fault_va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if n == 0 || m.State != MEM_COMMIT {
        return PageAccess::NotMapped;
    }
    if m.Protect == PAGE_READWRITE || (!is_write && m.Protect == PAGE_READONLY) {
        PageAccess::Ready
    } else if (m.Protect.0 & (PAGE_NOACCESS.0 | PAGE_GUARD.0)) != 0 {
        PageAccess::Protected
    } else {
        PageAccess::NotMapped
    }
}

unsafe extern "system" fn split_remap_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    let rec = unsafe { &*(*info).ExceptionRecord };
    if rec.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0)
        || rec.NumberParameters < 2
        || rec.ExceptionInformation[0] > 1
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if SPLIT_EPOCH.load(Ordering::Acquire) == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let tid = unsafe { GetCurrentThreadId() };
    if tid == SPLIT_OWNER_TID.load(Ordering::Relaxed) || crate::state_owned_by_current_thread() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let is_write = rec.ExceptionInformation[0] == 1;
    let fault_va = rec.ExceptionInformation[1];
    let in_active = SPLIT_ACTIVE_COUNT.load(Ordering::Acquire) > 0 && va_in_slots(fault_va, &SPLIT_ACTIVE);
    if !in_active && !va_in_recent_at(fault_va, now_tick_ms()) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // Wait lock-free while a split directly covers `fault_va` or while the page is transiently
    // unmapped during an in-flight scatter batch under `mem::STATE`. If the page is already
    // committed and accessible, retry immediately without waiting on unrelated `mem::STATE` holds.
    let deadline = now_tick_ms().saturating_add(SPLIT_WAIT_CAP_MS);
    let mut spins = 0u32;
    loop {
        if SPLIT_ACTIVE_COUNT.load(Ordering::Acquire) > 0 && va_in_slots(fault_va, &SPLIT_ACTIVE) {
            spins = spins.wrapping_add(1);
            if spins >= 64 && now_tick_ms() > deadline {
                break;
            }
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                unsafe { let _ = SwitchToThread(); }
            }
            continue;
        }
        match query_page_access(fault_va, is_write) {
            PageAccess::Ready if view_is_mapped_nonblocking(fault_va) => {
                SPLIT_FAULT_RETRIED.hit();
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            PageAccess::Protected if view_is_mapped_nonblocking(fault_va) => {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            _ => {}
        }
        if !crate::state_is_held()
            && !(SPLIT_ACTIVE_COUNT.load(Ordering::Acquire) > 0 && va_in_slots(fault_va, &SPLIT_ACTIVE))
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        spins = spins.wrapping_add(1);
        if spins >= 64 && now_tick_ms() > deadline {
            break;
        }
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            unsafe { let _ = SwitchToThread(); }
        }
    }
    // Deadline reached: do one final check and retry if the page is mapped and accessible now
    // rather than giving up blindly; count true give-ups so any crash from this path is attributed.
    if query_page_access(fault_va, is_write) == PageAccess::Ready
        && (view_is_mapped_nonblocking(fault_va) || va_in_recent_at(fault_va, now_tick_ms()))
    {
        SPLIT_FAULT_RETRIED.hit();
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    SPLIT_FAULT_TIMEOUT.hit();
    EXCEPTION_CONTINUE_SEARCH
}

/// Scoped guard publishing a transiently-unmapped kept or replaced range while `mem::STATE` is
/// held across `UnmapViewOfFile2` -> `MapViewOfFile3`, so concurrent game threads reading live
/// adjacent pages retry cleanly instead of crashing with `0xc0000005`.
struct SplitGuard {
    slot: usize,
    recent_slot: usize,
    active: bool,
    prev_owner: u32,
}

impl SplitGuard {
    fn enter(slot: usize, lo: usize, hi: usize) -> Self {
        if hi <= lo {
            return Self { slot, recent_slot: 0, active: false, prev_owner: 0 };
        }
        SPLIT_VEH.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(split_remap_fault));
        });
        let now = now_tick_ms();
        let r = SPLIT_RECENT_NEXT.fetch_add(1, Ordering::Relaxed) % SPLIT_RECENT_CAP;
        SPLIT_RECENT[r].stamp_ms.store(0, Ordering::Release);
        SPLIT_RECENT[r].hi.store(0, Ordering::Release);
        SPLIT_RECENT[r].lo.store(lo, Ordering::Release);
        SPLIT_RECENT[r].hi.store(hi, Ordering::Release);
        SPLIT_RECENT[r].stamp_ms.store(now, Ordering::Release);

        SPLIT_ACTIVE[slot].1.store(0, Ordering::Release);
        SPLIT_ACTIVE[slot].0.store(lo, Ordering::Release);
        SPLIT_ACTIVE[slot].1.store(hi, Ordering::Release);

        let tid = unsafe { GetCurrentThreadId() };
        let prev_owner = SPLIT_OWNER_TID.swap(tid, Ordering::Relaxed);
        SPLIT_ACTIVE_COUNT.fetch_add(1, Ordering::Release);
        SPLIT_EPOCH.fetch_add(1, Ordering::Release);
        Self { slot, recent_slot: r, active: true, prev_owner }
    }
}

impl Drop for SplitGuard {
    fn drop(&mut self) {
        if self.active {
            // Refresh the completion timestamp so the short grace window runs from when
            // `MapViewOfFile3` + `VIEWS_CACHE` finished, then clear the active slot.
            SPLIT_RECENT[self.recent_slot].stamp_ms.store(now_tick_ms(), Ordering::Release);
            SPLIT_ACTIVE[self.slot].1.store(0, Ordering::Release);
            SPLIT_ACTIVE[self.slot].0.store(0, Ordering::Release);
            SPLIT_ACTIVE_COUNT.fetch_sub(1, Ordering::Release);
            SPLIT_OWNER_TID.store(self.prev_owner, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
pub(crate) fn test_recent_split_matches_at(va: usize, now_ms: u64) -> bool {
    va_in_recent_at(va, now_ms)
}

#[cfg(test)]
pub(crate) fn test_now_tick_ms() -> u64 {
    now_tick_ms()
}

#[cfg(test)]
pub(crate) const TEST_SPLIT_RECENT_TTL_MS: u64 = SPLIT_RECENT_TTL_MS;

#[cfg(test)]
pub(crate) unsafe fn test_invoke_split_fault_handler(fault_va: usize, is_write: bool) -> i32 {
    use windows::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
    let mut rec = EXCEPTION_RECORD::default();
    rec.ExceptionCode = NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0);
    rec.NumberParameters = 2;
    rec.ExceptionInformation[0] = usize::from(is_write);
    rec.ExceptionInformation[1] = fault_va;
    let mut ctx = CONTEXT::default();
    let mut ep = EXCEPTION_POINTERS {
        ExceptionRecord: &mut rec,
        ContextRecord: &mut ctx,
    };
    unsafe { split_remap_fault(&mut ep) }
}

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
    virtual_only: bool,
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

/// Whether a page shows at `va` for the game now, from the mirror (no `STATE` mutex).
pub(crate) fn shows_a_page(va: usize) -> bool {
    VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner()).range(..=va).next_back().is_some_and(|(&b, v)| va < b + v.len)
}

/// If `va` is backed by a mapped physical-page view (`Placeholder` or `Part`, including the
/// virtual-only streaming GPU window), returns `Some((section_id, section_byte_offset))` without
/// taking `mem::STATE`.
pub(crate) fn page_backing_cached(va: usize) -> Option<(usize, u64)> {
    let g = VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let (&b, v) = g.range(..=va).next_back()?;
    (va < b + v.len).then(|| (v.section, v.offset + (va - b) as u64))
}

/// The parts of `kernel` (the Windows views really mapped in the processor window, in address
/// order) where no view of `logical` (every view the game has, in address order) shows a page:
/// the parked spans, whose unmap was deferred. Each as (address, length, section, offset).
pub(crate) fn parked_spans(kernel: &[(usize, usize, usize, u64)], logical: &[(usize, usize, usize, u64)]) -> Vec<(usize, usize, usize, u64)> {
    let mut out = Vec::new();
    let mut l = 0;
    for &(kb, klen, sec, off) in kernel {
        let kend = kb + klen;
        while l < logical.len() && logical[l].0 + logical[l].1 <= kb {
            l += 1;
        }
        let mut at = kb;
        let mut i = l;
        while at < kend {
            let next = logical.get(i).filter(|v| v.0 < kend).map(|v| (v.0.max(kb), (v.0 + v.1).min(kend)));
            let gap_end = next.map_or(kend, |n| n.0);
            if gap_end > at {
                out.push((at, gap_end - at, sec, off + (at - kb) as u64));
            }
            match next {
                Some((_, end)) => {
                    at = end.max(at);
                    i += 1;
                }
                None => break,
            }
        }
    }
    out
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

/// Direct pointer into section `id`'s own view (`s.own + off`) if already mapped, reading
/// `SECTIONS_CACHE` under a shared read lock (no `STATE` mutex).
pub(crate) fn section_own_ptr_cached(id: usize, off: u64) -> Option<*const u8> {
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let s = c.sections.get(id)?.as_ref()?;
    if s.own == 0 || off >= s.pages * PAGE as u64 {
        return None;
    }
    Some((s.own + off as usize) as *const u8)
}

/// Collect contiguous `(section_id, section_offset, byte_len)` runs covering `[va, va + len)`
/// from `VIEWS_CACHE` under a shared read lock (no `STATE` mutex). Returns `None` if any byte in
/// the range is unmapped.
fn collect_mapped_runs(va: usize, len: usize, stack: &mut [(usize, u64, usize); 16], spill: &mut Vec<(usize, u64, usize)>) -> Option<usize> {
    let end = va.checked_add(len)?;
    let g = VIEWS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let mut cur = va;
    let mut count = 0usize;
    while cur < end {
        let (&b, v) = g.range(..=cur).next_back()?;
        let v_end = b.checked_add(v.len)?;
        if cur >= v_end {
            return None;
        }
        let sec = v.section;
        let off = v.offset + (cur - b) as u64;
        let take = (v_end - cur).min(end - cur);
        if count > 0 {
            let last = if spill.is_empty() { &mut stack[count - 1] } else { spill.last_mut().unwrap() };
            if last.0 == sec && last.1 + last.2 as u64 == off {
                last.2 += take;
                cur += take;
                continue;
            }
        }
        if spill.is_empty() && count < stack.len() {
            stack[count] = (sec, off, take);
        } else {
            if spill.is_empty() {
                spill.extend_from_slice(&stack[..count]);
            }
            spill.push((sec, off, take));
        }
        count += 1;
        cur += take;
    }
    Some(count)
}

/// Copy `[va, va + dst.len())` directly out of `mem`'s permanent per-section views (`s.own`)
/// while holding `SECTIONS_CACHE.read()` across the copy (preventing `Pages::close` from
/// unmapping `s.own` concurrently). Lock ordering is strictly `VIEWS_CACHE` then `SECTIONS_CACHE`
/// (never nested, never taking `mem::STATE`). Returns `false` if any page is unmapped or its
/// section's own view is not mapped yet (caller falls back cleanly).
pub(crate) fn read_mapped_bytes_cached(va: usize, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    let mut stack = [(0usize, 0u64, 0usize); 16];
    let mut spill = Vec::new();
    let Some(count) = collect_mapped_runs(va, dst.len(), &mut stack, &mut spill) else {
        return false;
    };
    let runs: &[(usize, u64, usize)] = if spill.is_empty() { &stack[..count] } else { &spill };
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    for &(sec, off, take) in runs {
        let Some(s) = c.sections.get(sec).and_then(|x| x.as_ref()) else {
            return false;
        };
        let limit = s.pages.saturating_mul(PAGE as u64);
        if s.own == 0 || off.checked_add(take as u64).is_none_or(|hi| hi > limit) {
            return false;
        }
    }
    let mut written = 0usize;
    for &(sec, off, take) in runs {
        let s = c.sections[sec].as_ref().unwrap();
        // SAFETY: `SECTIONS_CACHE.read()` prevents `Pages::close` from unmapping `s.own`, and
        // `off + take <= s.pages * PAGE` was verified above over `PAGE_READWRITE` section memory.
        unsafe {
            std::ptr::copy_nonoverlapping((s.own + off as usize) as *const u8, dst.as_mut_ptr().add(written), take);
        }
        written += take;
    }
    true
}

/// Visit `[va, va + len)` as contiguous slices directly inside `mem`'s permanent per-section views
/// (`s.own`) under `SECTIONS_CACHE.read()` with zero copies and zero syscalls. Returns `false`
/// (invoking `f` zero times) if any page is unmapped or its section's own view is not mapped yet.
pub(crate) fn visit_mapped_bytes_cached<F: FnMut(&[u8])>(va: usize, len: usize, mut f: F) -> bool {
    if len == 0 {
        return true;
    }
    let mut stack = [(0usize, 0u64, 0usize); 16];
    let mut spill = Vec::new();
    let Some(count) = collect_mapped_runs(va, len, &mut stack, &mut spill) else {
        return false;
    };
    let runs: &[(usize, u64, usize)] = if spill.is_empty() { &stack[..count] } else { &spill };
    let c = SECTIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    for &(sec, off, take) in runs {
        let Some(s) = c.sections.get(sec).and_then(|x| x.as_ref()) else {
            return false;
        };
        let limit = s.pages.saturating_mul(PAGE as u64);
        if s.own == 0 || off.checked_add(take as u64).is_none_or(|hi| hi > limit) {
            return false;
        }
    }
    for &(sec, off, take) in runs {
        let s = c.sections[sec].as_ref().unwrap();
        // SAFETY: `SECTIONS_CACHE.read()` pins `s.own` for the duration of `f`; bounds verified above.
        let slice = unsafe { std::slice::from_raw_parts((s.own + off as usize) as *const u8, take) };
        f(slice);
    }
    true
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
    /// Actual Windows section views currently mapped in the separate processor-only streaming page
    /// window (`w.cpu`) when deferred unmap is active: decoupled from logical `views` so unmaps
    /// avoid synchronous cross-core TLB shootdowns until a conflicting remap or region release.
    cpu_kernel_views: BTreeMap<usize, View>,
    /// Free Windows placeholders: `base -> (len, alloc_id)`. Kept in lockstep with
    /// Windows splits, maps, unmaps, and coalesces so `map_run` splits/coalesces before calling
    /// `MapViewOfFile3` (avoiding failed kernel map calls and page-by-page fallbacks).
    placeholders: BTreeMap<usize, (usize, u64)>,
    /// Live slices of original placeholder reservations: `base -> (size, alloc_id)`. Coalescing
    /// never crosses two distinct `alloc_id`s (two distinct `VirtualAlloc2` reservations).
    reservations: BTreeMap<usize, (usize, u64)>,
    next_alloc_id: u64,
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

fn coalesce_range(va: usize, len: usize) -> bool {
    COALESCE_CALLS.hit();
    let t = std::time::Instant::now();
    let ok = unsafe { VirtualFree(va as _, len, COALESCE).is_ok() };
    host::meter::count("mem: microseconds in VirtualFree(coalesce) (under state lock)", t.elapsed().as_micros() as u64, false);
    ok
}

enum PrepResult {
    /// Placeholders were verified/split/coalesced to exact `[va, va+len)` within reservation `alloc_id`.
    Tracked(u64),
    /// Region not tracked (or partial mismatch): run legacy try/split/retry fallback.
    Untracked,
}

impl Pages {
    pub(crate) const fn new() -> Self {
        Self {
            sections: Vec::new(),
            by_first: BTreeMap::new(),
            free: BTreeMap::new(),
            next: 1,
            views: BTreeMap::new(),
            cpu_kernel_views: BTreeMap::new(),
            placeholders: BTreeMap::new(),
            reservations: BTreeMap::new(),
            next_alloc_id: 1,
        }
    }

    /// Record a freshly reserved Windows placeholder region `[base, base + size)`.
    pub(crate) fn register_placeholder(&mut self, base: usize, size: usize) {
        if base == 0 || size == 0 {
            return;
        }
        self.unregister_placeholder(base, size);
        let id = self.next_alloc_id;
        self.next_alloc_id += 1;
        self.reservations.insert(base, (size, id));
        self.placeholders.insert(base, (size, id));
    }

    /// Forget tracked placeholders and reservations in `[addr, addr + len)`, preserving any
    /// left/right remnants outside `[addr, addr + len)` (matching `resources::free_range`, which
    /// splits and releases only the carved subrange).
    pub(crate) fn unregister_placeholder(&mut self, addr: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let ph_hits: Vec<(usize, usize, u64)> = self
            .placeholders
            .range(..end)
            .rev()
            .take_while(|(&b, &(sz, _))| b + sz > addr)
            .map(|(&b, &(sz, id))| (b, sz, id))
            .collect();
        for (b, sz, id) in ph_hits {
            self.placeholders.remove(&b);
            if b < addr {
                self.placeholders.insert(b, (addr - b, id));
            }
            if b + sz > end {
                self.placeholders.insert(end, (b + sz - end, id));
            }
        }
        let res_hits: Vec<(usize, usize, u64)> = self
            .reservations
            .range(..end)
            .rev()
            .take_while(|(&b, &(sz, _))| b + sz > addr)
            .map(|(&b, &(sz, id))| (b, sz, id))
            .collect();
        for (b, sz, id) in res_hits {
            self.reservations.remove(&b);
            if b < addr {
                self.reservations.insert(b, (addr - b, id));
            }
            if b + sz > end {
                self.reservations.insert(end, (b + sz - end, id));
            }
        }
    }

    /// Mirror an external `VirtualFree(addr, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` split.
    pub(crate) fn note_external_split(&mut self, addr: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let Some((&b, &(sz, id))) = self.placeholders.range(..=addr).next_back() else { return };
        if addr < b || end > b + sz || (b == addr && sz == len) {
            return;
        }
        self.placeholders.remove(&b);
        if b < addr {
            self.placeholders.insert(b, (addr - b, id));
        }
        self.placeholders.insert(addr, (len, id));
        if end < b + sz {
            self.placeholders.insert(end, (b + sz - end, id));
        }
    }

    /// Mirror an external `VirtualFree(addr, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)` join.
    pub(crate) fn note_external_coalesce(&mut self, addr: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let hits: Vec<(usize, usize, u64)> = self
            .placeholders
            .range(addr..end)
            .map(|(&b, &(sz, id))| (b, sz, id))
            .collect();
        if hits.is_empty() {
            return;
        }
        let id = hits[0].2;
        let mut cursor = addr;
        for &(b, sz, r) in &hits {
            if b != cursor || r != id {
                return;
            }
            cursor += sz;
        }
        if cursor != end {
            return;
        }
        for (b, _, _) in hits {
            self.placeholders.remove(&b);
        }
        self.placeholders.insert(addr, (len, id));
    }

    fn reservation_of(&self, va: usize, len: usize) -> Option<u64> {
        let (&rb, &(rsz, id)) = self.reservations.range(..=va).next_back()?;
        (va >= rb && va.checked_add(len).is_some_and(|end| end <= rb + rsz)).then_some(id)
    }

    /// Prepare exact Windows placeholder `[va, va + len)` from `self.placeholders` before calling
    /// `MapViewOfFile3`, splitting a larger placeholder or coalescing adjacent fragments within
    /// the same reservation. Removes `[va, va + len)` from `self.placeholders` on `Tracked(id)`.
    fn prepare_placeholder(&mut self, va: usize, len: usize) -> PrepResult {
        let Some(end) = va.checked_add(len) else { return PrepResult::Untracked };
        let hits: Vec<(usize, usize, u64)> = self
            .placeholders
            .range(..end)
            .rev()
            .take_while(|(&b, &(sz, _))| b + sz > va)
            .map(|(&b, &(sz, id))| (b, sz, id))
            .collect();
        if hits.is_empty() {
            return PrepResult::Untracked;
        }
        let mut hits = hits;
        hits.reverse();
        let id = hits[0].2;
        // Verify exact contiguous coverage of `[va, end)` within one single reservation `id`.
        if hits[0].0 > va || hits.last().unwrap().0 + hits.last().unwrap().1 < end {
            return PrepResult::Untracked;
        }
        for w in hits.windows(2) {
            if w[0].0 + w[0].1 != w[1].0 || w[1].2 != id {
                return PrepResult::Untracked;
            }
        }
        if hits.len() == 1 {
            let (b, sz, _) = hits[0];
            if b == va && sz == len {
                self.placeholders.remove(&b);
                return PrepResult::Tracked(id);
            }
            if !split(va, len) {
                return PrepResult::Untracked;
            }
            self.placeholders.remove(&b);
            if b < va {
                self.placeholders.insert(b, (va - b, id));
            }
            if end < b + sz {
                self.placeholders.insert(end, (b + sz - end, id));
            }
            return PrepResult::Tracked(id);
        }
        // Multiple adjacent placeholders cover `[va, end)` in reservation `id`.
        // Trim partial left/right ends first so `[va, end)` is an exact sequence of placeholders.
        let (b0, sz0, _) = hits[0];
        if b0 < va {
            if !split(b0, va - b0) {
                return PrepResult::Untracked;
            }
            self.placeholders.remove(&b0);
            self.placeholders.insert(b0, (va - b0, id));
            self.placeholders.insert(va, (b0 + sz0 - va, id));
            hits[0] = (va, b0 + sz0 - va, id);
        }
        let last_idx = hits.len() - 1;
        let (bk, szk, _) = hits[last_idx];
        if bk + szk > end {
            if !split(end, bk + szk - end) {
                return PrepResult::Untracked;
            }
            self.placeholders.remove(&bk);
            self.placeholders.insert(bk, (end - bk, id));
            self.placeholders.insert(end, (bk + szk - end, id));
            hits[last_idx] = (bk, end - bk, id);
        }
        if !coalesce_range(va, len) {
            return PrepResult::Untracked;
        }
        for &(b, _, _) in &hits {
            self.placeholders.remove(&b);
        }
        PLACEHOLDERS_COALESCED.hit();
        PrepResult::Tracked(id)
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
                self.drain_deferred_cpu_views_for_section(id);
                if self.sections[id].as_ref().is_some_and(|s| s.views == 0) {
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

    /// The Windows views really mapped in the processor window under the deferred unmap, in
    /// address order: (address, length, section, offset). Those no logical view covers are parked.
    pub(crate) fn kernel_views(&self) -> Vec<(usize, usize, usize, u64)> {
        self.cpu_kernel_views.iter().map(|(&va, v)| (va, v.len, v.section, v.offset)).collect()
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
    #[cfg(test)]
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

    fn already_mapped(&self, at: usize, sec: usize, off: u64) -> bool {
        self.views.range(..=at).next_back().is_some_and(|(&b, v)| {
            at < b + v.len && v.section == sec && v.offset + (at - b) as u64 == off
        })
    }

    /// Whether actual Windows kernel views parked in `cpu_kernel_views` already cover
    /// `[va, va + len)` with the exact `(sec, off)` backing (even across adjacent kernel views).
    fn cpu_kernel_covers(&self, va: usize, len: usize, sec: usize, off: u64) -> bool {
        if len == 0 {
            return true;
        }
        let end = va + len;
        let Some((&b, &first_v)) = self.cpu_kernel_views.range(..=va).next_back() else {
            return false;
        };
        if va >= b + first_v.len || first_v.section != sec || first_v.offset + (va - b) as u64 != off {
            return false;
        }
        let mut cursor = (b + first_v.len).min(end);
        while cursor < end {
            let Some(&v) = self.cpu_kernel_views.get(&cursor) else {
                return false;
            };
            if v.section != sec || v.offset != off + (cursor - va) as u64 {
                return false;
            }
            cursor = (cursor + v.len).min(end);
        }
        true
    }

    /// Unmap one real Windows view previously recorded in `cpu_kernel_views`, restoring its
    /// placeholder and decrementing `sections[kv.section].views`.
    fn cpu_kernel_unmap_raw(&mut self, kb: usize, kv: View) {
        crate::source_regions::invalidate(kb, kv.len);
        UNMAP_VIEW_CALLS.hit();
        let t = std::time::Instant::now();
        let unmap_ok = unsafe {
            match UnmapViewOfFile2(process(), MEMORY_MAPPED_VIEW_ADDRESS { Value: kb as _ }, MEM_PRESERVE_PLACEHOLDER) {
                Ok(()) => true,
                Err(e) => {
                    host::log!("mem: UnmapViewOfFile2 at {kb:#x}: {e}");
                    false
                }
            }
        };
        let us = t.elapsed().as_micros() as u64;
        host::meter::count("mem: microseconds in UnmapViewOfFile2 (under state lock)", us, false);
        if us >= 1000 {
            UNMAP_VIEW_OVER_1MS.hit();
        }
        if unmap_ok {
            if let Some(rb) = self.reservation_of(kb, kv.len) {
                self.placeholders.insert(kb, (kv.len, rb));
            }
        }
        if let Some(s) = self.sections.get_mut(kv.section).and_then(|x| x.as_mut()) {
            s.views -= 1;
        }
    }

    /// Map `[va, va + len)` into Windows placeholders and record only the real kernel view(s) in
    /// `cpu_kernel_views` (without touching logical `self.views` or `ev`).
    fn cpu_kernel_map_raw(&mut self, va: usize, len: usize, sec: usize, off: u64) -> bool {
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
        let prep = self.prepare_placeholder(va, len);
        let ok = match prep {
            PrepResult::Tracked(_rb) => {
                if try_map() {
                    true
                } else {
                    TRACKED_MAP_FALLBACK.hit();
                    split(va, len) && try_map()
                }
            }
            PrepResult::Untracked => try_map() || (split(va, len) && try_map()),
        };
        if !ok {
            if len > PAGE {
                MAP_VIEW_PAGE_FALLBACK.hit();
                return (0..len / PAGE).all(|k| self.cpu_kernel_map_raw(va + k * PAGE, PAGE, sec, off + (k * PAGE) as u64));
            }
            host::log!("mem: MapViewOfFile3 at {va:#x} refused: {:?}", unsafe { GetLastError() });
            return false;
        }
        let view = View { len, section: sec, offset: off, virtual_only: false };
        self.cpu_kernel_views.insert(va, view);
        self.sections[sec].as_mut().unwrap().views += 1;
        true
    }

    /// Evict any kernel views in `cpu_kernel_views` that overlap `[va, va + len)` before a new
    /// conflicting mapping is placed there, preserving any still-live logical views outside
    /// `[va, va + len)` under `SplitGuard`.
    fn cpu_kernel_clear_for_remap(&mut self, va: usize, len: usize) {
        let end = va + len;
        let hit: Vec<(usize, View)> = self
            .cpu_kernel_views
            .range(..end)
            .rev()
            .take_while(|(&b, v)| b + v.len > va)
            .map(|(&b, &v)| (b, v))
            .collect();
        for (kb, kv) in hit {
            let kend = kb + kv.len;
            let survivors: Vec<(usize, usize, usize, u64)> = self
                .views
                .range(..kend)
                .rev()
                .take_while(|(&lb, lv)| lb + lv.len > kb)
                .filter_map(|(&lb, &lv)| {
                    let lo = lb.max(kb);
                    let hi = (lb + lv.len).min(kend);
                    (hi > lo).then(|| (lo, hi - lo, lv.section, lv.offset + (lo - lb) as u64))
                })
                .collect();
            let left_guard = if kb < va && survivors.iter().any(|&(lo, ..)| lo < va) { (kb, va) } else { (0, 0) };
            let right_guard = if kend > end && survivors.iter().any(|&(lo, ..)| lo >= end) { (end, kend) } else { (0, 0) };
            let _guard_left = SplitGuard::enter(1, left_guard.0, left_guard.1);
            let _guard_right = SplitGuard::enter(2, right_guard.0, right_guard.1);
            self.cpu_kernel_views.remove(&kb);
            CPU_UNMAP_FLUSHED_ON_REMAP.hit();
            self.cpu_kernel_unmap_raw(kb, kv);
            for (sb, slen, ssec, soff) in survivors {
                self.cpu_kernel_map_raw(sb, slen, ssec, soff);
            }
            drop(_guard_right);
            drop(_guard_left);
            if self.sections.get(kv.section).and_then(|x| x.as_ref()).is_some_and(|s| s.live == 0 && s.views == 0) {
                self.close(kv.section);
            }
        }
    }

    /// Unmap all parked `cpu_kernel_views` inside `[addr, addr + len)` before a region release
    /// (`VirtualFree(MEM_RELEASE)`), coalescing placeholders so Windows accepts the release.
    pub(crate) fn drain_deferred_cpu_views_in(&mut self, addr: usize, len: usize) {
        if self.cpu_kernel_views.is_empty() || len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let hit: Vec<(usize, View)> = self
            .cpu_kernel_views
            .range(..end)
            .rev()
            .take_while(|(&b, v)| b + v.len > addr)
            .map(|(&b, &v)| (b, v))
            .collect();
        if hit.is_empty() {
            return;
        }
        // Clear any remaining logical views inside the released range too.
        let log_hit: Vec<usize> = self
            .views
            .range(..end)
            .rev()
            .take_while(|(&b, v)| b + v.len > addr)
            .map(|(&b, _)| b)
            .collect();
        if !log_hit.is_empty() {
            let mut vc = VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            for b in log_hit {
                self.views.remove(&b);
                vc.remove(&b);
            }
            drop(vc);
            crate::homes::invalidate_fast_gh_if_overlaps(addr, len);
        }
        let mut secs = Vec::new();
        for (kb, kv) in hit {
            self.cpu_kernel_views.remove(&kb);
            self.cpu_kernel_unmap_raw(kb, kv);
            if !secs.contains(&kv.section) {
                secs.push(kv.section);
            }
        }
        // Coalesce `[addr, end)` back into a single placeholder for the caller's `VirtualFree`.
        let _ = coalesce_range(addr, len);
        for sec in secs {
            if self.sections.get(sec).and_then(|x| x.as_ref()).is_some_and(|s| s.live == 0 && s.views == 0) {
                self.close(sec);
            }
        }
    }

    /// Unmap parked `cpu_kernel_views` belonging to `sec_id` that have no live logical view so a
    /// section whose last physical page was freed closes cleanly.
    fn drain_deferred_cpu_views_for_section(&mut self, sec_id: usize) {
        if self.cpu_kernel_views.is_empty() {
            return;
        }
        let dead: Vec<(usize, View)> = self
            .cpu_kernel_views
            .iter()
            .filter(|&(&kb, kv)| {
                kv.section == sec_id
                    && !self.views.range(..kb + kv.len).rev().next().is_some_and(|(&lb, lv)| lb + lv.len > kb)
            })
            .map(|(&kb, &kv)| (kb, kv))
            .collect();
        for (kb, kv) in dead {
            self.cpu_kernel_views.remove(&kb);
            self.cpu_kernel_unmap_raw(kb, kv);
        }
    }

    /// Map `pages` at `va`, one 64 KiB page each, replacing whatever was there.
    pub(crate) fn map(&mut self, va: usize, pages: &[u64], ev: &mut Vec<MapEvent>) -> bool {
        let total_len = pages.len() * PAGE;
        crate::homes::invalidate_fast_gh_if_overlaps(va, total_len);
        let virtual_only = crate::streaming::is_virtual_gpu_window(va, total_len);
        let defer_cpu = !virtual_only && crate::streaming::is_deferred_cpu_window(va, total_len);
        let skip_noop = !crate::bufguard::on() && !crate::residue::is_active();
        let mut i = 0;
        while i < pages.len() {
            let Some((sec, off)) = self.lookup(pages[i]) else {
                host::log!("mem: map at {:#x}: page {:#x} is not one of ours", va + i * PAGE, pages[i]);
                return false;
            };
            if let Some(s) = self.sections[sec].as_mut() {
                s.mapped = true;
            }
            if skip_noop && self.already_mapped(va + i * PAGE, sec, off) {
                NOOP_REMAPS.hit();
                // Still emit `MapEvent::Mapped` so stream's pool state sees the remap.
                ev.push(MapEvent::Mapped { va: va + i * PAGE, len: PAGE, section: sec, offset: off });
                i += 1;
                continue;
            }
            // One view for a run of consecutive pages of one section (stopping before any no-op page).
            let mut n = 1;
            while i + n < pages.len()
                && self.lookup(pages[i + n]) == Some((sec, off + (n * PAGE) as u64))
                && !(skip_noop && self.already_mapped(va + (i + n) * PAGE, sec, off + (n * PAGE) as u64))
            {
                n += 1;
            }
            let run_va = va + i * PAGE;
            let run_len = n * PAGE;
            if defer_cpu && self.cpu_kernel_covers(run_va, run_len, sec, off) {
                self.unmap(run_va, run_len, ev);
                let view = View { len: run_len, section: sec, offset: off, virtual_only: false };
                self.views.insert(run_va, view);
                VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).insert(run_va, view);
                ev.push(MapEvent::Mapped { va: run_va, len: run_len, section: sec, offset: off });
                CPU_UNMAP_REUSED_HIT.add(n as u64);
                i += n;
                continue;
            }
            let replacing = !virtual_only
                && self.views.range(..run_va + run_len).rev().next().is_some_and(|(&b, v)| b + v.len > run_va);
            let _replace_guard = if replacing {
                SplitGuard::enter(0, run_va, run_va + run_len)
            } else {
                SplitGuard::enter(0, 0, 0)
            };
            self.unmap(run_va, run_len, ev);
            let ok = if virtual_only {
                self.map_run_virtual(run_va, run_len, sec, off, ev)
            } else if defer_cpu {
                self.cpu_kernel_clear_for_remap(run_va, run_len);
                if self.cpu_kernel_map_raw(run_va, run_len, sec, off) {
                    let view = View { len: run_len, section: sec, offset: off, virtual_only: false };
                    self.views.insert(run_va, view);
                    VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).insert(run_va, view);
                    ev.push(MapEvent::Mapped { va: run_va, len: run_len, section: sec, offset: off });
                    true
                } else {
                    false
                }
            } else {
                self.map_run(run_va, run_len, sec, off, ev)
            };
            drop(_replace_guard);
            if !ok {
                return false;
            }
            i += n;
        }
        if !pages.is_empty() {
            PAGES_MAPPED.add(pages.len() as u64);
            crate::homes::invalidate_fast_gh_if_overlaps(va, total_len);
        }
        true
    }

    fn map_run_virtual(&mut self, va: usize, len: usize, sec: usize, off: u64, ev: &mut Vec<MapEvent>) -> bool {
        GPU_WIN_MAPS_SKIPPED.add((len / PAGE) as u64);
        let view = View { len, section: sec, offset: off, virtual_only: true };
        self.views.insert(va, view);
        VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).insert(va, view);
        self.sections[sec].as_mut().unwrap().views += 1;
        ev.push(MapEvent::Mapped { va, len, section: sec, offset: off });
        true
    }

    /// VEH fault-time safety net: if an unexpected processor access touches a `virtual_only`
    /// streaming GPU-window tile at `tile_va`, materialize its real Windows view on demand.
    pub(crate) fn materialize_virtual_tile(&mut self, tile_va: usize, fault_va: usize, is_write: bool) -> MaterializeOutcome {
        let Some((&b, &v)) = self.views.range(..=tile_va).next_back() else {
            return MaterializeOutcome::Unhandled("no view covers address");
        };
        if tile_va >= b + v.len {
            return MaterializeOutcome::Unhandled("address beyond nearest preceding view");
        }
        if !v.virtual_only {
            return if query_page_access(fault_va, is_write) == PageAccess::Ready {
                MaterializeOutcome::AlreadyReady
            } else {
                MaterializeOutcome::Unhandled("real view exists but page not accessible")
            };
        }
        let off = v.offset + (tile_va - b) as u64;
        let end = tile_va + PAGE;
        self.views.remove(&b);
        VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).remove(&b);
        self.sections[v.section].as_mut().unwrap().views -= 1;
        let mut dummy = Vec::new();
        if b < tile_va {
            let _ = self.map_run_virtual(b, tile_va - b, v.section, v.offset, &mut dummy);
        }
        if end < b + v.len {
            let _ = self.map_run_virtual(end, b + v.len - end, v.section, v.offset + (end - b) as u64, &mut dummy);
        }
        if self.map_run(tile_va, PAGE, v.section, off, &mut dummy) {
            MaterializeOutcome::Materialized
        } else {
            // Restore the virtual_only record so logical view state stays consistent.
            let _ = self.map_run_virtual(tile_va, PAGE, v.section, off, &mut dummy);
            MaterializeOutcome::Unhandled("MapViewOfFile3 refused")
        }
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
        let prep = self.prepare_placeholder(va, len);
        let ok = match prep {
            PrepResult::Tracked(_rb) => {
                if try_map() {
                    true
                } else {
                    TRACKED_MAP_FALLBACK.hit();
                    // Tracked state diverged from kernel: fall back to legacy split+retry.
                    split(va, len) && try_map()
                }
            }
            PrepResult::Untracked => try_map() || (split(va, len) && try_map()),
        };
        if !ok {
            if len > PAGE {
                MAP_VIEW_PAGE_FALLBACK.hit();
                // The range spans placeholders cut earlier: page by page always fits.
                return (0..len / PAGE).all(|k| self.map_run(va + k * PAGE, PAGE, sec, off + (k * PAGE) as u64, ev));
            }
            host::log!("mem: MapViewOfFile3 at {va:#x} refused: {:?}", unsafe { GetLastError() });
            return false;
        }
        let view = View { len, section: sec, offset: off, virtual_only: false };
        self.views.insert(va, view);
        VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).insert(va, view);
        self.sections[sec].as_mut().unwrap().views += 1;
        ev.push(MapEvent::Mapped { va, len, section: sec, offset: off });
        true
    }

    /// Unmap `[va, va+len)`. Views reaching outside it are cut: the parts outside are mapped again.
    pub(crate) fn unmap(&mut self, va: usize, len: usize, ev: &mut Vec<MapEvent>) {
        crate::homes::invalidate_fast_gh_if_overlaps(va, len);
        let end = va + len;
        let hit: Vec<(usize, View)> = self
            .views
            .range(..end)
            .rev()
            .take_while(|(&b, v)| b + v.len > va)
            .map(|(&b, &v)| (b, v))
            .collect();
        for (b, v) in hit {
            let (lo, hi) = (b.max(va), (b + v.len).min(end));
            if !v.virtual_only && self.cpu_kernel_covers(b, v.len, v.section, v.offset) {
                self.views.remove(&b);
                {
                    let mut vc = VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner());
                    vc.remove(&b);
                    if b < va {
                        let lv = View { len: va - b, section: v.section, offset: v.offset, virtual_only: false };
                        self.views.insert(b, lv);
                        vc.insert(b, lv);
                    }
                    if b + v.len > end {
                        let rv = View { len: b + v.len - end, section: v.section, offset: v.offset + (end - b) as u64, virtual_only: false };
                        self.views.insert(end, rv);
                        vc.insert(end, rv);
                    }
                }
                CPU_UNMAP_DEFERRED.add(((hi - lo) / PAGE) as u64);
                // The Windows view stays, and with it the page in the working set at this address.
                crate::release::parked(lo, hi - lo);
                PAGES_UNMAPPED.add(((hi - lo) / PAGE) as u64);
                ev.push(MapEvent::Unmapped { va: lo, len: hi - lo });
                continue;
            }
            let split_left = if !v.virtual_only && b < va { (b, va) } else { (0, 0) };
            let split_right = if !v.virtual_only && b + v.len > end { (end, b + v.len) } else { (0, 0) };
            let _guard_left = SplitGuard::enter(1, split_left.0, split_left.1);
            let _guard_right = SplitGuard::enter(2, split_right.0, split_right.1);
            self.views.remove(&b);
            VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner()).remove(&b);
            if v.virtual_only {
                GPU_WIN_UNMAPS_SKIPPED.add(((hi - lo) / PAGE) as u64);
            } else {
                crate::source_regions::invalidate(b, v.len);
                UNMAP_VIEW_CALLS.hit();
                let t = std::time::Instant::now();
                let unmap_ok = unsafe {
                    match UnmapViewOfFile2(process(), MEMORY_MAPPED_VIEW_ADDRESS { Value: b as _ }, MEM_PRESERVE_PLACEHOLDER) {
                        Ok(()) => true,
                        Err(e) => {
                            host::log!("mem: UnmapViewOfFile2 at {b:#x}: {e}");
                            false
                        }
                    }
                };
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("mem: microseconds in UnmapViewOfFile2 (under state lock)", us, false);
                if us >= 1000 {
                    UNMAP_VIEW_OVER_1MS.hit();
                }
                if unmap_ok {
                    if let Some(rb) = self.reservation_of(b, v.len) {
                        self.placeholders.insert(b, (v.len, rb));
                    }
                }
            }
            PAGES_UNMAPPED.add(((hi - lo) / PAGE) as u64);
            ev.push(MapEvent::Unmapped { va: lo, len: hi - lo });
            let s = self.sections[v.section].as_mut().unwrap();
            s.views -= 1;
            // Keep the section open while we re-map the kept parts.
            if b < va || b + v.len > end {
                VIEWS_SPLIT.hit();
                if b < va {
                    if v.virtual_only {
                        self.map_run_virtual(b, va - b, v.section, v.offset, ev);
                    } else {
                        self.map_run(b, va - b, v.section, v.offset, ev);
                    }
                }
                if b + v.len > end {
                    if v.virtual_only {
                        self.map_run_virtual(end, b + v.len - end, v.section, v.offset + (end - b) as u64, ev);
                    } else {
                        self.map_run(end, b + v.len - end, v.section, v.offset + (end - b) as u64, ev);
                    }
                }
            }
            let s = self.sections[v.section].as_ref().unwrap();
            if s.live == 0 && s.views == 0 {
                self.close(v.section);
            }
        }
        crate::homes::invalidate_fast_gh_if_overlaps(va, len);
    }

    /// Put the placeholder pieces of `[base, base+size)` back together once nothing is mapped in it,
    /// so the game's own `VirtualFree(base, 0, MEM_RELEASE)` frees the whole region.
    pub(crate) fn coalesce(&mut self, base: usize, size: usize) {
        if crate::streaming::is_virtual_gpu_window(base, size) || crate::streaming::is_deferred_cpu_window(base, size) {
            return;
        }
        if self.views.range(base..base + size).next().is_none() {
            if self.placeholders.get(&base).is_some_and(|&(sz, _)| sz == size) {
                return;
            }
            if coalesce_range(base, size) {
                if let Some(id) = self.reservation_of(base, size) {
                    let end = base + size;
                    let ph_keys: Vec<usize> = self.placeholders.range(base..end).map(|(&b, _)| b).collect();
                    for k in ph_keys {
                        self.placeholders.remove(&k);
                    }
                    self.placeholders.insert(base, (size, id));
                }
            }
        }
    }
}

#[cfg(test)]
mod read_mapped_tests {
    use super::*;

    #[test]
    fn read_and_visit_mapped_bytes_across_contiguous_and_split_views() {
        let mut backing_a = vec![0u8; 2 * PAGE];
        for (i, b) in backing_a.iter_mut().enumerate() {
            *b = (i.wrapping_mul(17).wrapping_add(3) & 0xff) as u8;
        }
        let mut backing_b = vec![0u8; PAGE];
        for (i, b) in backing_b.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31).wrapping_add(9) & 0xff) as u8;
        }

        // Insert synthetic test sections and views at a high non-colliding virtual range,
        // then clean them up before returning so parallel unit tests stay completely isolated.
        const TEST_VA: usize = 0x7000_1000_0000;
        let (sec_a, sec_b) = {
            let mut sc = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            let id_a = sc.sections.len();
            sc.sections.push(Some(SectionSnap { first: 0x100_0000, pages: 2, live: 2, own: backing_a.as_ptr() as usize, slot: None }));
            let id_b = sc.sections.len();
            sc.sections.push(Some(SectionSnap { first: 0x100_0010, pages: 1, live: 1, own: backing_b.as_ptr() as usize, slot: None }));
            (id_a, id_b)
        };
        {
            let mut vc = VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            vc.insert(TEST_VA, View { len: PAGE, section: sec_a, offset: 0, virtual_only: true });
            vc.insert(TEST_VA + PAGE, View { len: PAGE, section: sec_a, offset: PAGE as u64, virtual_only: true });
            vc.insert(TEST_VA + 2 * PAGE, View { len: PAGE, section: sec_b, offset: 0, virtual_only: false });
        }

        // Crosses contiguous sec_a views + sec_b view at unaligned start/end offsets.
        let off = 123usize;
        let len = 2 * PAGE + 200;
        let mut dst = vec![0u8; len];
        assert!(read_mapped_bytes_cached(TEST_VA + off, &mut dst));
        let mut expected = Vec::with_capacity(len);
        expected.extend_from_slice(&backing_a[off..]);
        expected.extend_from_slice(&backing_b[..len - (2 * PAGE - off)]);
        assert_eq!(dst, expected);

        // Zero-copy visitor sees the exact same byte stream coalesced into 2 slices (sec_a coalesced, then sec_b).
        let mut visited = Vec::with_capacity(len);
        let mut chunks = 0usize;
        assert!(visit_mapped_bytes_cached(TEST_VA + off, len, |s| {
            chunks += 1;
            visited.extend_from_slice(s);
        }));
        assert_eq!(chunks, 2, "adjacent contiguous views in sec_a must coalesce");
        assert_eq!(visited, expected);

        // Extending past mapped end into an unmapped hole returns false without invoking visitor.
        let mut bad = vec![0u8; PAGE];
        assert!(!read_mapped_bytes_cached(TEST_VA + 2 * PAGE + 16, &mut bad));
        let mut called = 0usize;
        assert!(!visit_mapped_bytes_cached(TEST_VA + 2 * PAGE + 16, PAGE, |_| called += 1));
        assert_eq!(called, 0, "visitor must not be called when range has an unmapped hole");

        // Cleanup synthetic cache entries.
        {
            let mut vc = VIEWS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            vc.remove(&TEST_VA);
            vc.remove(&(TEST_VA + PAGE));
            vc.remove(&(TEST_VA + 2 * PAGE));
        }
        {
            let mut sc = SECTIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
            sc.sections[sec_a] = None;
            sc.sections[sec_b] = None;
        }
    }
}
