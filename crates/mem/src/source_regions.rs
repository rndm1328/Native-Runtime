//! Positive-only cache of committed, readable 4 KiB page spans inside `mem`-managed regions.
//!
//! Eliminates repeated kernel `VirtualQuery` / 1-byte `ReadProcessMemory` probes on
//! `stream::card::readable_now`, `gfx::readable`, and `rt::builder::read_game_into` while
//! remaining strictly race-free against concurrent `VirtualFree`, `UnmapViewOfFile2`, and
//! `VirtualProtect(PAGE_NOACCESS)` transitions:
//! - Only positive (committed + readable) spans inside `mem`-tracked regions are cached.
//! - Every free, decommit, page unmap, or `PAGE_NOACCESS` protection change calls
//!   [`invalidate`] *before* revoking OS access, incrementing a monotonic revision and
//!   recording the subtracted range in a 64-entry ring so an in-flight off-lock `VirtualQuery`
//!   never re-inserts a freshly invalidated page.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::RwLock;

use windows::Win32::System::Memory::{
    VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY,
};

const SYS_PAGE: usize = 4096;
const RECENT_CAP: usize = 64;

const READABLE_BITS: u32 = PAGE_READONLY.0
    | PAGE_READWRITE.0
    | PAGE_WRITECOPY.0
    | PAGE_EXECUTE_READ.0
    | PAGE_EXECUTE_READWRITE.0
    | PAGE_EXECUTE_WRITECOPY.0;

const BLOCKED_BITS: u32 = PAGE_GUARD.0 | PAGE_NOACCESS.0;

static CACHE_HITS: host::Counter =
    host::Counter::new("mem: source_regions positive cache hits (VirtualQuery / probe skipped)");
static CACHE_MISSES: host::Counter =
    host::Counter::new("mem: source_regions cache misses (off-lock VirtualQuery)");
static DIRECT_HITS: host::Counter =
    host::Counter::new("mem: source_regions direct-copy readable hits (non-WC, non-window)");
static INVALIDATIONS: host::Counter =
    host::Counter::new("mem: source_regions range invalidations (free / unmap / NOACCESS)");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    lo: usize,
    hi: usize,
    wc: bool,
}

struct Cache {
    spans: Vec<Span>,
    rev: u64,
    recent: [(u64, usize, usize); RECENT_CAP],
    recent_head: usize,
}

impl Cache {
    const fn new() -> Self {
        Self {
            spans: Vec::new(),
            rev: 0,
            recent: [(0, 0, 0); RECENT_CAP],
            recent_head: 0,
        }
    }

    /// Returns `Some(any_wc)` when `[lo, hi)` is completely covered by cached spans.
    fn covers(&self, lo: usize, hi: usize) -> Option<bool> {
        let mut idx = self.spans.partition_point(|s| s.hi <= lo);
        let mut cur = lo;
        let mut any_wc = false;
        while cur < hi {
            let s = *self.spans.get(idx)?;
            if s.lo > cur {
                return None;
            }
            any_wc |= s.wc;
            cur = s.hi;
            idx += 1;
        }
        Some(any_wc)
    }

    fn subtract(&mut self, lo: usize, hi: usize) {
        if lo >= hi || self.spans.is_empty() {
            return;
        }
        let mut idx = self.spans.partition_point(|s| s.hi <= lo);
        while idx < self.spans.len() {
            let s = self.spans[idx];
            if s.lo >= hi {
                break;
            }
            if s.lo < lo && s.hi > hi {
                // Split one span into two around `[lo, hi)`.
                self.spans[idx].hi = lo;
                self.spans.insert(idx + 1, Span { lo: hi, hi: s.hi, wc: s.wc });
                break;
            } else if s.lo >= lo && s.hi <= hi {
                self.spans.remove(idx);
            } else if s.lo < lo {
                self.spans[idx].hi = lo;
                idx += 1;
            } else {
                self.spans[idx].lo = hi;
                break;
            }
        }
    }

    fn insert_span(&mut self, add: Span) {
        if add.lo >= add.hi {
            return;
        }
        // Clear any overlapping old entries first (handles protection-attribute changes cleanly).
        self.subtract(add.lo, add.hi);
        let mut pos = self.spans.partition_point(|s| s.lo < add.lo);
        self.spans.insert(pos, add);
        // Coalesce with predecessor when adjacent and same `wc` flag.
        if pos > 0 && self.spans[pos - 1].hi == self.spans[pos].lo && self.spans[pos - 1].wc == self.spans[pos].wc {
            self.spans[pos - 1].hi = self.spans[pos].hi;
            self.spans.remove(pos);
            pos -= 1;
        }
        // Coalesce with successor when adjacent and same `wc` flag.
        if pos + 1 < self.spans.len()
            && self.spans[pos].hi == self.spans[pos + 1].lo
            && self.spans[pos].wc == self.spans[pos + 1].wc
        {
            self.spans[pos].hi = self.spans[pos + 1].hi;
            self.spans.remove(pos + 1);
        }
    }

    fn insert_filtered(&mut self, rev0: u64, segs: &[Span]) {
        if segs.is_empty() {
            return;
        }
        let delta = self.rev.wrapping_sub(rev0);
        if delta > RECENT_CAP as u64 {
            // Too many concurrent invalidations while querying off-lock; skip caching this fill.
            return;
        }
        if delta == 0 {
            for &s in segs {
                self.insert_span(s);
            }
            return;
        }
        // Replay every concurrent invalidation `(r > rev0)` against `segs` before inserting.
        let mut pending: Vec<Span> = segs.to_vec();
        for &(r, sub_lo, sub_hi) in &self.recent {
            if r == 0 || r <= rev0 {
                continue;
            }
            let mut next = Vec::with_capacity(pending.len());
            for s in pending {
                if s.hi <= sub_lo || s.lo >= sub_hi {
                    next.push(s);
                } else {
                    if s.lo < sub_lo {
                        next.push(Span { lo: s.lo, hi: sub_lo, wc: s.wc });
                    }
                    if s.hi > sub_hi {
                        next.push(Span { lo: sub_hi, hi: s.hi, wc: s.wc });
                    }
                }
            }
            pending = next;
            if pending.is_empty() {
                return;
            }
        }
        for s in pending {
            self.insert_span(s);
        }
    }
}

static CACHE: RwLock<Cache> = RwLock::new(Cache::new());
static REV: AtomicU64 = AtomicU64::new(0);

#[inline]
fn align_range(va: usize, len: usize) -> Option<(usize, usize)> {
    let end = va.checked_add(len)?;
    let lo = va & !(SYS_PAGE - 1);
    let hi = end.checked_add(SYS_PAGE - 1)? & !(SYS_PAGE - 1);
    Some((lo, hi))
}

#[inline]
fn in_pool_window(lo: usize, hi: usize) -> bool {
    let Some(w) = crate::streaming::pool_windows() else {
        return false;
    };
    let gpu_hi = w.gpu.saturating_add(w.window);
    let cpu_hi = w.cpu.saturating_add(w.window);
    (lo < gpu_hi && hi > w.gpu) || (lo < cpu_hi && hi > w.cpu)
}

/// Bounds of the `mem`-tracked region containing `va` (whose free/unmap/NOACCESS lifecycle
/// calls [`invalidate`]). Spans outside tracked regions are never cached.
fn tracked_bounds(va: usize) -> Option<(usize, usize)> {
    if let Some((base, size)) = crate::region_bounds_at(va) {
        return Some((base, base.saturating_add(size)));
    }
    if let Some(w) = crate::streaming::pool_windows() {
        let cpu_hi = w.cpu.saturating_add(w.window);
        if va >= w.cpu && va < cpu_hi {
            return Some((w.cpu, cpu_hi));
        }
        let gpu_hi = w.gpu.saturating_add(w.window);
        if va >= w.gpu && va < gpu_hi {
            return Some((w.gpu, gpu_hi));
        }
    }
    None
}

/// Remove `[va, va + len)` (rounded outward to 4 KiB pages) from the positive cache and record
/// the subtraction in the concurrent-query ring. Must be called *before* revoking OS access.
pub(crate) fn invalidate(va: usize, len: usize) {
    if va == 0 || len == 0 {
        return;
    }
    let Some((lo, hi)) = align_range(va, len) else {
        return;
    };
    INVALIDATIONS.hit();
    let mut g = CACHE.write().unwrap_or_else(|e| e.into_inner());
    let next_rev = g.rev.wrapping_add(1).max(1);
    g.rev = next_rev;
    REV.store(next_rev, Release);
    let slot = g.recent_head;
    g.recent[slot] = (next_rev, lo, hi);
    g.recent_head = (slot + 1) % RECENT_CAP;
    g.subtract(lo, hi);
}

#[cfg(test)]
pub(crate) fn clear_for_tests() {
    let mut g = CACHE.write().unwrap_or_else(|e| e.into_inner());
    g.spans.clear();
    g.rev = g.rev.wrapping_add(1);
    REV.store(g.rev, Release);
    g.recent = [(0, 0, 0); RECENT_CAP];
    g.recent_head = 0;
}

/// Off-lock `VirtualQuery` verification of `[lo, hi)`: returns `Some((any_wc, to_cache))` when
/// every page in `[lo, hi)` is committed and readable, or `None` if any page is uncommitted,
/// guarded, or inaccessible.
fn query_range(lo: usize, hi: usize) -> Option<(bool, Vec<Span>)> {
    let mut cur = lo;
    let mut any_wc = false;
    let mut to_cache: Vec<Span> = Vec::new();
    while cur < hi {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        let got = unsafe {
            VirtualQuery(Some(cur as *const c_void), &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
        };
        if got == 0 || m.State != MEM_COMMIT {
            return None;
        }
        let prot = m.Protect.0;
        if (prot & READABLE_BITS) == 0 || (prot & BLOCKED_BITS) != 0 {
            return None;
        }
        let seg_lo = (m.BaseAddress as usize) & !(SYS_PAGE - 1);
        let seg_hi = (m.BaseAddress as usize).saturating_add(m.RegionSize) & !(SYS_PAGE - 1);
        if seg_hi <= cur {
            return None;
        }
        let wc = (prot & PAGE_WRITECOMBINE.0) != 0;
        any_wc |= wc;
        if let Some((t_lo, t_hi)) = tracked_bounds(cur) {
            let c_lo = seg_lo.max(t_lo) & !(SYS_PAGE - 1);
            let c_hi = seg_hi.min(t_hi) & !(SYS_PAGE - 1);
            if c_lo < c_hi {
                to_cache.push(Span { lo: c_lo, hi: c_hi, wc });
            }
        }
        cur = seg_hi;
    }
    Some((any_wc, to_cache))
}

/// Whether every byte in `[va, va + len)` is currently committed and CPU-readable.
/// Uses the positive cache on hits (zero syscalls) and falls back to off-lock `VirtualQuery`.
pub fn is_committed_readable(va: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if va < 0x10000 {
        return false;
    }
    let Some((lo, hi)) = align_range(va, len) else {
        return false;
    };
    {
        let g = CACHE.read().unwrap_or_else(|e| e.into_inner());
        if g.covers(lo, hi).is_some() {
            CACHE_HITS.hit();
            return true;
        }
    }
    CACHE_MISSES.hit();
    let rev0 = REV.load(Acquire);
    let Some((_, to_cache)) = query_range(lo, hi) else {
        return false;
    };
    if !to_cache.is_empty() {
        let mut g = CACHE.write().unwrap_or_else(|e| e.into_inner());
        g.insert_filtered(rev0, &to_cache);
    }
    true
}

/// Whether `[va, va + len)` is safe for a direct `std::ptr::copy_nonoverlapping` without
/// `ReadProcessMemory`: committed, readable, non-write-combined, and inside a persistent
/// `mem`-tracked region outside the dynamic streaming-pool windows (`w.gpu` / `w.cpu`).
pub fn is_direct_readable(va: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if va < 0x10000 {
        return false;
    }
    let Some((lo, hi)) = align_range(va, len) else {
        return false;
    };
    if in_pool_window(lo, hi) {
        return false;
    }
    {
        let g = CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(any_wc) = g.covers(lo, hi) {
            if !any_wc {
                DIRECT_HITS.hit();
                return true;
            }
            return false;
        }
    }
    // Only allow direct copy inside persistent `mem`-tracked regions (where free/decommit/NOACCESS
    // transitions are intercepted by `mem`).
    let Some((t_lo, t_hi)) = crate::region_bounds_at(lo).map(|(b, s)| (b, b.saturating_add(s))) else {
        return false;
    };
    if hi > t_hi || lo < t_lo {
        return false;
    }
    CACHE_MISSES.hit();
    let rev0 = REV.load(Acquire);
    let Some((any_wc, to_cache)) = query_range(lo, hi) else {
        return false;
    };
    if !to_cache.is_empty() {
        let mut g = CACHE.write().unwrap_or_else(|e| e.into_inner());
        g.insert_filtered(rev0, &to_cache);
    }
    !any_wc
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_PROTECTION_FLAGS,
    };

    #[test]
    fn cache_coalesce_split_and_concurrent_rev_filter() {
        let mut c = Cache::new();
        c.insert_span(Span { lo: 0x10000, hi: 0x14000, wc: false });
        c.insert_span(Span { lo: 0x14000, hi: 0x18000, wc: false });
        assert_eq!(c.spans, [Span { lo: 0x10000, hi: 0x18000, wc: false }]);
        assert_eq!(c.covers(0x10000, 0x18000), Some(false));

        // Middle punch-out splits cleanly.
        c.subtract(0x12000, 0x14000);
        assert_eq!(
            c.spans,
            [
                Span { lo: 0x10000, hi: 0x12000, wc: false },
                Span { lo: 0x14000, hi: 0x18000, wc: false },
            ]
        );
        assert_eq!(c.covers(0x10000, 0x18000), None);
        assert_eq!(c.covers(0x14000, 0x18000), Some(false));

        // Concurrent invalidation recorded in `recent` trims an in-flight fill from `rev0`.
        c.spans.clear();
        let rev0 = c.rev;
        c.rev += 1;
        c.recent[0] = (c.rev, 0x22000, 0x24000);
        c.recent_head = 1;
        c.insert_filtered(rev0, &[Span { lo: 0x20000, hi: 0x28000, wc: false }]);
        assert_eq!(
            c.spans,
            [
                Span { lo: 0x20000, hi: 0x22000, wc: false },
                Span { lo: 0x24000, hi: 0x28000, wc: false },
            ]
        );
        assert_eq!(c.covers(0x22000, 0x23000), None);
        assert_eq!(c.covers(0x20000, 0x22000), Some(false));
        assert_eq!(c.covers(0x24000, 0x28000), Some(false));
    }

    #[test]
    fn live_virtual_alloc_commit_noaccess_and_decommit() {
        clear_for_tests();
        let len = 4 * SYS_PAGE;
        let ptr = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let base = ptr as usize;

        assert!(is_committed_readable(base, len));
        assert!(!is_committed_readable(0, 64));

        // Flip middle page to PAGE_NOACCESS and invalidate.
        invalidate(base + SYS_PAGE, SYS_PAGE);
        let mut old = PAGE_PROTECTION_FLAGS(0);
        unsafe { VirtualProtect((base + SYS_PAGE) as _, SYS_PAGE, PAGE_NOACCESS, &mut old) }.unwrap();
        assert!(!is_committed_readable(base, len));
        assert!(is_committed_readable(base, SYS_PAGE));
        assert!(!is_committed_readable(base + SYS_PAGE, SYS_PAGE));
        assert!(is_committed_readable(base + 2 * SYS_PAGE, 2 * SYS_PAGE));

        // Restore and decommit last page.
        unsafe { VirtualProtect((base + SYS_PAGE) as _, SYS_PAGE, PAGE_READWRITE, &mut old) }.unwrap();
        assert!(is_committed_readable(base, len));
        invalidate(base + 3 * SYS_PAGE, SYS_PAGE);
        unsafe { VirtualFree((base + 3 * SYS_PAGE) as _, SYS_PAGE, MEM_DECOMMIT) }.unwrap();
        assert!(!is_committed_readable(base, len));
        assert!(is_committed_readable(base, 3 * SYS_PAGE));

        invalidate(base, len);
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }.unwrap();
        assert!(!is_committed_readable(base, SYS_PAGE));
    }
}
