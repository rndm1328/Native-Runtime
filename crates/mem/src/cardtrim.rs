//! O3a: Standing working-set policy for `CardResults` regions (`VICTORY_OWNERSHIP_TRIM_CARD_RESULTS=1`).
//!
//! `CardResults` regions (`coherent pool`, `graphics read-write commit`: ~2.38 GiB committed PC
//! memory) contain ~1.6 GiB of 64 KiB pages that are never processor-touched during world play
//! (verified by O2 reconciliation in `ownership.rs`). Without trimming, boot and loading touches
//! leave ~1.5–2.1 GiB resident in the process working set for the entire run.
//!
//! When enabled (off by default), this module tracks every live `Kind::CardResults` region at
//! 64 KiB granularity (1 byte/page = ~37 KiB for 2.38 GiB) and keeps never-touched pages out of
//! the working set without requiring the heavy 2 Hz diagnostic detector (`VICTORY_BUF_READ_DETECT`):
//! 1. **Startup settle** (`CREATE_SETTLE` after region creation): coalesced `VirtualUnlock`
//!    (`drop_from_working_set`, up to 32 MiB per call) + one `in_working_set` pass to tag pinned
//!    pages so we never spend syscalls on them again.
//! 2. **World entry** (once `host::meter::world_secs()` becomes `Some`): one coalesced
//!    `VirtualUnlock` across all unpinned `CardResults` pages, clearing boot/loading touches.
//! 3. **Standing record refresh** (every `WORLD_POLL_EVERY` in world): checks only currently
//!    unmarked unpinned pages via `in_working_set`, records any late CPU touches in the ownership
//!    record / gauges, and **never re-trims actively CPU-touched pages** (zero soft-fault
//!    thrashing; any late touch transparently pages back in with its bytes intact).
//!
//! **Lock order:** `TRIM` is a strict leaf lock — never held across `VirtualUnlock`,
//! `in_working_set`, `crate::region_at`, `ownership`, or logging.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use crate::ownership::CardResultsDetectSync;
use crate::pages::PAGE;

const TICK_EVERY: Duration = Duration::from_secs(1);
const CREATE_SETTLE: Duration = Duration::from_secs(2);
const WORLD_POLL_EVERY: Duration = Duration::from_secs(15);
const MAX_RUN_PAGES: usize = 512; // 32 MiB per VirtualUnlock call

const FLAG_DROPPED_INIT: u8 = 1 << 0;
const FLAG_DROPPED_WORLD: u8 = 1 << 1;
const FLAG_PINNED: u8 = 1 << 2;
const FLAG_TOUCHED_WORLD: u8 = 1 << 3;

static ENABLED: AtomicU8 = AtomicU8::new(0);
static REGISTER_EXIT: Once = Once::new();

static PAGES_TRIMMED: host::Counter =
    host::Counter::new("mem: o3a card-results 64 KiB pages trimmed from working set (VICTORY_OWNERSHIP_TRIM_CARD_RESULTS=1)");
static TRIM_CALLS: host::Counter =
    host::Counter::new("mem: o3a card-results VirtualUnlock calls issued");
static TRIM_MS: host::Counter =
    host::Counter::new("mem: o3a card-results milliseconds spent trimming and sampling");
static LATE_TOUCHES: host::Counter =
    host::Counter::new("mem: o3a card-results late touches (64 KiB pages paged back in after world trim)");

#[inline]
pub fn on() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_OWNERSHIP_TRIM_CARD_RESULTS").as_deref() == Ok("1");
            ENABLED.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            v
        }
    }
}

struct TrackedRegion {
    size: usize,
    created: Instant,
    flags: Vec<u8>,
}

impl TrackedRegion {
    fn new(size: usize, now: Instant) -> Self {
        let pages = size / PAGE;
        Self { size, created: now, flags: vec![0u8; pages] }
    }
}

#[derive(Default)]
struct TrimState {
    regions: BTreeMap<usize, TrackedRegion>,
    world_trim_done: bool,
    last_world_poll: Option<Instant>,
    total_trimmed_pages: u64,
    total_late_touches: u64,
}

static TRIM: Mutex<TrimState> = Mutex::new(TrimState {
    regions: BTreeMap::new(),
    world_trim_done: false,
    last_world_poll: None,
    total_trimmed_pages: 0,
    total_late_touches: 0,
});

/// Register a newly allocated `Kind::CardResults` region (`lib.rs::virtual_alloc`).
pub(crate) fn region_made(base: usize, size: usize) {
    if !on() || size < PAGE {
        return;
    }
    let now = Instant::now();
    let mut g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
    g.regions.entry(base).or_insert_with(|| TrackedRegion::new(size, now));
}

/// Remove or retire any `CardResults` region overlapping a freed range (`lib.rs::freed`).
pub(crate) fn range_freed(addr: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let mut g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
    g.regions.retain(|&base, r| base.saturating_add(r.size) <= addr || base >= end);
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrimStats {
    pub sync: CardResultsDetectSync,
    pub trimmed_pages: u64,
    pub late_touches: u64,
    pub regions: usize,
}

fn summarize_locked(s: &TrimState, in_world: bool) -> TrimStats {
    let mut out = TrimStats {
        trimmed_pages: s.total_trimmed_pages,
        late_touches: s.total_late_touches,
        regions: s.regions.len(),
        ..Default::default()
    };
    for r in s.regions.values() {
        for &f in &r.flags {
            if f & FLAG_DROPPED_INIT == 0 {
                continue;
            }
            if f & FLAG_PINNED != 0 {
                out.sync.pinned_bytes += PAGE as u64;
            } else if in_world && (f & FLAG_TOUCHED_WORLD != 0) {
                out.sync.touched_bytes += PAGE as u64;
            } else {
                out.sync.untouched_bytes += PAGE as u64;
            }
        }
    }
    out
}

fn publish_stats(st: &TrimStats) {
    if !crate::bufdetect::on() {
        host::meter::gauge("mem: ownership card-results untouched MB", (st.sync.untouched_bytes >> 20) as f64);
        host::meter::gauge("mem: ownership card-results touched MB", (st.sync.touched_bytes >> 20) as f64);
        crate::ownership::sync_card_results(st.sync);
    }
}

/// Delay world-entry trim past the initial world-entry RT/streaming burst so `VirtualUnlock`
/// and `QueryWorkingSetEx` never contend on the Windows kernel working-set lock during the first
/// world frames.
const WORLD_TRIM_DELAY_SECS: f64 = 3.0;
/// Maximum 64 KiB pages trimmed or queried per paced slice (128 MiB) before yielding the kernel
/// working-set lock briefly.
const PACE_SLICE_RUNS: usize = 4;
const PACE_SLICE_QUERY_PAGES: usize = 2048;
const PACE_SLEEP: Duration = Duration::from_millis(4);

/// Execute one trim/poll step at `now`. Returns `(pages_trimmed_this_tick, late_touches_this_tick, stats)`.
/// Separated from the background loop so unit tests can drive every phase deterministically.
fn tick_inner(now: Instant, in_world: bool, require_mem_region: bool, pace: bool) -> (usize, usize, TrimStats) {
    let t0 = Instant::now();

    // 1. Collect pages needing startup settle trim or world-entry trim.
    let (init_pages, world_pages, do_world_poll): (Vec<(usize, usize)>, Vec<(usize, usize)>, bool) = {
        let mut g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
        let world_now = in_world && !g.world_trim_done;
        if world_now {
            g.world_trim_done = true;
            g.last_world_poll = Some(now);
        }
        let mut init = Vec::new();
        let mut world = Vec::new();
        for (&base, r) in &g.regions {
            let ready = now.saturating_duration_since(r.created) >= CREATE_SETTLE;
            for (idx, &f) in r.flags.iter().enumerate() {
                if (f & FLAG_DROPPED_INIT) == 0 {
                    if ready {
                        init.push((base, idx));
                    }
                } else if world_now && (f & FLAG_DROPPED_WORLD) == 0 && (f & FLAG_PINNED) == 0 {
                    world.push((base, idx));
                }
            }
        }
        let poll = in_world
            && g.world_trim_done
            && !world_now
            && g.last_world_poll.is_none_or(|t| now.saturating_duration_since(t) >= WORLD_POLL_EVERY);
        if poll {
            g.last_world_poll = Some(now);
        }
        (init, world, poll)
    };

    // 2. Issue paced, coalesced VirtualUnlock calls outside all locks. Check region liveness once
    //    per unique region base rather than taking REGIONS_CACHE 38k times.
    let mut drop_addrs: Vec<usize> = Vec::with_capacity(init_pages.len() + world_pages.len());
    if require_mem_region {
        let mut live_bases: std::collections::HashMap<usize, bool> = std::collections::HashMap::new();
        for &(base, idx) in init_pages.iter().chain(world_pages.iter()) {
            let alive = *live_bases.entry(base).or_insert_with(|| crate::region_at(base).is_some());
            if alive {
                drop_addrs.push(base + idx * PAGE);
            }
        }
    } else {
        for &(base, idx) in init_pages.iter().chain(world_pages.iter()) {
            drop_addrs.push(base + idx * PAGE);
        }
    }
    let mut trimmed_now = 0usize;
    let mut calls_now = 0usize;
    let pinned_results: Vec<(usize, bool)> = if !drop_addrs.is_empty() {
        let runs = crate::release::runs_of(drop_addrs.clone(), MAX_RUN_PAGES);
        for (i, (va, n)) in runs.into_iter().enumerate() {
            if pace && i > 0 && i % PACE_SLICE_RUNS == 0 {
                std::thread::sleep(PACE_SLEEP);
            }
            TRIM_CALLS.hit();
            calls_now += 1;
            if crate::drop_from_working_set(va, n * PAGE) {
                trimmed_now += n;
            }
        }
        PAGES_TRIMMED.add(trimmed_now as u64);
        let mut pinned = Vec::with_capacity(drop_addrs.len());
        if pace && drop_addrs.len() > PACE_SLICE_QUERY_PAGES {
            for (ci, chunk) in drop_addrs.chunks(PACE_SLICE_QUERY_PAGES).enumerate() {
                if ci > 0 {
                    std::thread::sleep(PACE_SLEEP);
                }
                pinned.extend(crate::in_working_set(chunk));
            }
        } else {
            pinned = crate::in_working_set(&drop_addrs);
        }
        drop_addrs.into_iter().zip(pinned).collect()
    } else {
        Vec::new()
    };

    // 3. Apply pinned/dropped flags and optionally collect unmarked world pages for standing poll.
    let poll_pages: Vec<(usize, usize, usize)> = {
        let mut g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
        g.total_trimmed_pages += trimmed_now as u64;
        if !pinned_results.is_empty() {
            // Apply in address order against live regions (freed regions were already removed).
            let mut pin_map: BTreeMap<usize, bool> = pinned_results.into_iter().collect();
            for &(base, idx) in &init_pages {
                if let Some(r) = g.regions.get_mut(&base) {
                    if let Some(f) = r.flags.get_mut(idx) {
                        let va = base + idx * PAGE;
                        *f |= FLAG_DROPPED_INIT;
                        if in_world {
                            *f |= FLAG_DROPPED_WORLD;
                        }
                        if pin_map.remove(&va).unwrap_or(false) {
                            *f |= FLAG_PINNED;
                        }
                    }
                }
            }
            for &(base, idx) in &world_pages {
                if let Some(r) = g.regions.get_mut(&base) {
                    if let Some(f) = r.flags.get_mut(idx) {
                        let va = base + idx * PAGE;
                        *f |= FLAG_DROPPED_WORLD;
                        *f &= !FLAG_TOUCHED_WORLD;
                        if pin_map.remove(&va).unwrap_or(false) {
                            *f |= FLAG_PINNED;
                        }
                    }
                }
            }
        }

        let mut poll = Vec::new();
        if do_world_poll {
            for (&base, r) in &g.regions {
                for (idx, &f) in r.flags.iter().enumerate() {
                    if (f & FLAG_DROPPED_WORLD) != 0 && (f & (FLAG_PINNED | FLAG_TOUCHED_WORLD)) == 0 {
                        poll.push((base, idx, base + idx * PAGE));
                    }
                }
            }
        }
        poll
    };

    // 4. Standing world poll (never re-trims): mark any page that returned to the working set.
    let mut late_now = 0usize;
    if !poll_pages.is_empty() {
        let addrs: Vec<usize> = poll_pages.iter().map(|&(_, _, va)| va).collect();
        let valid = if pace && addrs.len() > PACE_SLICE_QUERY_PAGES {
            let mut out = Vec::with_capacity(addrs.len());
            for (ci, chunk) in addrs.chunks(PACE_SLICE_QUERY_PAGES).enumerate() {
                if ci > 0 {
                    std::thread::sleep(PACE_SLEEP);
                }
                out.extend(crate::in_working_set(chunk));
            }
            out
        } else {
            crate::in_working_set(&addrs)
        };
        let mut g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
        for (&(base, idx, _), &v) in poll_pages.iter().zip(&valid) {
            if v {
                if let Some(r) = g.regions.get_mut(&base) {
                    if let Some(f) = r.flags.get_mut(idx) {
                        if (*f & (FLAG_PINNED | FLAG_TOUCHED_WORLD)) == 0 {
                            *f |= FLAG_TOUCHED_WORLD;
                            late_now += 1;
                        }
                    }
                }
            }
        }
        if late_now != 0 {
            g.total_late_touches += late_now as u64;
            LATE_TOUCHES.add(late_now as u64);
        }
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    if trimmed_now != 0 || !poll_pages.is_empty() {
        TRIM_MS.add(elapsed_ms);
    }

    let stats = {
        let g = TRIM.lock().unwrap_or_else(|e| e.into_inner());
        summarize_locked(&g, in_world)
    };
    if trimmed_now != 0 || late_now != 0 || do_world_poll {
        publish_stats(&stats);
    }
    if !world_pages.is_empty() {
        host::log!(
            "mem o3a: world-entry trim dropped {} card-results 64K pages ({} MB) in {} calls ({:.2} ms); untouched {} MB / pinned {} MB",
            trimmed_now,
            (trimmed_now * PAGE) >> 20,
            calls_now,
            t0.elapsed().as_secs_f64() * 1e3,
            stats.sync.untouched_bytes >> 20,
            stats.sync.pinned_bytes >> 20,
        );
    } else if !init_pages.is_empty() {
        host::log!(
            "mem o3a: startup-settle trim dropped {} card-results 64K pages ({} MB) in {} calls ({:.2} ms); pinned {} MB",
            trimmed_now,
            (trimmed_now * PAGE) >> 20,
            calls_now,
            t0.elapsed().as_secs_f64() * 1e3,
            stats.sync.pinned_bytes >> 20,
        );
    }
    (trimmed_now, late_now, stats)
}

fn write_summary() {
    if !on() {
        return;
    }
    let in_world = host::meter::world_secs().is_some();
    let Ok(g) = TRIM.try_lock() else { return };
    let st = summarize_locked(&g, in_world);
    drop(g);
    host::log!(
        "mem o3a card-results summary: {} regions, {} pages trimmed total, {} late world touches | 64K untouched {} MB / touched {} MB / pinned {} MB",
        st.regions,
        st.trimmed_pages,
        st.late_touches,
        st.sync.untouched_bytes >> 20,
        st.sync.touched_bytes >> 20,
        st.sync.pinned_bytes >> 20,
    );
}

/// Start the O3a standing trim thread (`budget::start`). No-op unless
/// `VICTORY_OWNERSHIP_TRIM_CARD_RESULTS=1` is set.
pub(crate) fn start() {
    if !on() {
        return;
    }
    REGISTER_EXIT.call_once(|| host::on_write(write_summary));
    host::log!(
        "mem: o3a standing card-results working-set trim active (settle {} s, world trim at {:.0} s into world, paced 128 MiB slices, standing check every {} s; VICTORY_OWNERSHIP_TRIM_CARD_RESULTS=1)",
        CREATE_SETTLE.as_secs(),
        WORLD_TRIM_DELAY_SECS,
        WORLD_POLL_EVERY.as_secs(),
    );
    // Seed any CardResults regions allocated before `attach_device`.
    for r in crate::regions().into_iter().filter(|r| r.kind == crate::Kind::CardResults) {
        region_made(r.base, r.size);
    }
    std::thread::Builder::new()
        .name("mem cardtrim".into())
        .spawn(move || {
            unsafe {
                let _ = windows::Win32::System::Threading::SetThreadPriority(
                    windows::Win32::System::Threading::GetCurrentThread(),
                    windows::Win32::System::Threading::THREAD_PRIORITY_IDLE,
                );
            }
            loop {
                std::thread::sleep(TICK_EVERY);
                let in_world = host::meter::world_secs().is_some_and(|s| s >= WORLD_TRIM_DELAY_SECS);
                let _ = tick_inner(Instant::now(), in_world, true, true);
            }
        })
        .expect("the mem cardtrim thread");
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    #[test]
    fn o3a_trims_untouched_card_results_and_preserves_late_touches_without_thrashing() {
        let _serial = crate::serial();
        let prev_enabled = ENABLED.swap(2, Ordering::SeqCst);
        {
            let mut g = TRIM.lock().unwrap();
            *g = TrimState::default();
        }

        const PAGES: usize = 32; // 2 MiB
        const BYTES: usize = PAGES * PAGE;
        let ptr = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null(), "VirtualAlloc failed");
        let base = ptr as usize;

        // Touch every page with a distinct byte pattern (simulating startup allocation/writes).
        for i in 0..PAGES {
            unsafe { *((base + i * PAGE) as *mut u64) = 0xA500_0000_0000_0000u64 | i as u64 };
        }
        let all_addrs: Vec<usize> = (0..PAGES).map(|i| base + i * PAGE).collect();
        assert!(crate::in_working_set(&all_addrs).iter().all(|&v| v), "all pages should start resident");

        let t0 = Instant::now();
        {
            let mut g = TRIM.lock().unwrap();
            g.regions.insert(base, TrackedRegion::new(BYTES, t0));
        }

        // Before settle: nothing trimmed.
        let (trimmed0, late0, _) = tick_inner(t0 + Duration::from_secs(1), false, false, false);
        assert_eq!((trimmed0, late0), (0, 0));

        // After settle (startup): all 32 pages leave the working set.
        let (trimmed1, late1, st1) = tick_inner(t0 + CREATE_SETTLE + Duration::from_millis(100), false, false, false);
        assert_eq!(trimmed1, PAGES);
        assert_eq!(late1, 0);
        assert_eq!(st1.sync.untouched_bytes, BYTES as u64);
        assert_eq!(st1.sync.pinned_bytes, 0);
        assert!(crate::in_working_set(&all_addrs).iter().all(|&v| !v), "trimmed pages should leave working set");

        // Simulate loading-screen CPU touches on pages 0..8 before world entry.
        for i in 0..8 {
            let v = unsafe { std::ptr::read_volatile((base + i * PAGE) as *const u64) };
            assert_eq!(v, 0xA500_0000_0000_0000u64 | i as u64, "trimmed page bytes must remain intact");
        }
        assert!(crate::in_working_set(&all_addrs[..8]).iter().all(|&v| v));

        // World entry trim drops all 32 unpinned pages (clearing the 8 loading-screen touches).
        let t_world = t0 + Duration::from_secs(5);
        let (trimmed2, late2, st2) = tick_inner(t_world, true, false, false);
        assert_eq!(trimmed2, PAGES);
        assert_eq!(late2, 0);
        assert_eq!(st2.sync.untouched_bytes, BYTES as u64);
        assert!(crate::in_working_set(&all_addrs).iter().all(|&v| !v), "world trim must drop loading touches");

        // Late world CPU touch on pages 0..4: transparent page-in with intact bytes.
        for i in 0..4 {
            let v = unsafe { std::ptr::read_volatile((base + i * PAGE) as *const u64) };
            assert_eq!(v, 0xA500_0000_0000_0000u64 | i as u64);
        }

        // Standing world check after WORLD_POLL_EVERY: records 4 late touches, does NOT re-trim.
        let t_poll = t_world + WORLD_POLL_EVERY + Duration::from_secs(1);
        let (trimmed3, late3, st3) = tick_inner(t_poll, true, false, false);
        assert_eq!(trimmed3, 0, "standing world check must not re-trim actively touched pages");
        assert_eq!(late3, 4);
        assert_eq!(st3.sync.touched_bytes, (4 * PAGE) as u64);
        assert_eq!(st3.sync.untouched_bytes, ((PAGES - 4) * PAGE) as u64);
        assert!(crate::in_working_set(&all_addrs[..4]).iter().all(|&v| v), "touched pages stay resident");
        assert!(crate::in_working_set(&all_addrs[4..]).iter().all(|&v| !v), "untouched pages stay trimmed");

        // Next standing check: already-marked pages are not double-counted or re-trimmed.
        let (trimmed4, late4, _) = tick_inner(t_poll + WORLD_POLL_EVERY + Duration::from_secs(1), true, false, false);
        assert_eq!((trimmed4, late4), (0, 0));

        // range_freed removes the region cleanly.
        range_freed(base, BYTES);
        assert!(TRIM.lock().unwrap().regions.is_empty());

        unsafe { let _ = VirtualFree(ptr, 0, MEM_RELEASE); }
        {
            let mut g = TRIM.lock().unwrap();
            *g = TrimState::default();
        }
        ENABLED.store(prev_enabled, Ordering::SeqCst);
    }
}
