//! The pool live: `mem`'s map events and `gfx`'s uses of GPU-window addresses drive one
//! `Pool`, DirectStorage completions mark arrivals, and `D3dCard` makes the card copies.
//! Registered once, from `exports()`.

use std::collections::HashMap;
use std::sync::{Mutex, Once};

use crate::card::D3dCard;
use crate::card::Job;
use crate::pool::{Card, Pool, View, TILE};

struct Live {
    pool: Pool,
    cpu: u64,
    gpu: u64,
    window: u64,
    card: Option<D3dCard>,
    /// Range ids by `(address, length, owner texture base VA or 0 for buffers)`: a range is one
    /// bound span or one texture level's (or tail's) bytes. Including the owning texture's base VA
    /// prevents range-ID collisions when two end-aligned textures share a mip-0 `(gpu, len)`.
    ids: HashMap<(u64, u64, u64), u64>,
    /// The same table by id: a forgotten range's entry is found without walking every range
    /// (run az1: 55 s of 300 under the wire lock in that walk, once for each replaced texture).
    keys: HashMap<u64, (u64, u64, u64)>,
    /// Textures described before the device, described when it comes (`(va, desc, min_mip)`).
    early: Vec<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, u32)>,
    /// The last id given (ids are never given twice: the table shrinks).
    next_id: u64,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// Who took `wire_lock!`, for deterministic game-vs-background wait attribution and `TASK_GATE`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Caller {
    /// A game thread (`on_pool`, `on_gpu_use`, `before_submits`, `xg_rows`, `texture_diag`).
    Game,
    /// Latency-critical window-page copy workers (`convert_pages`) that game threads may wait on
    /// in `settle_window_copies` — exempt from `TASK_GATE` and `GAME_WAITING`.
    Urgent,
    /// A background stream thread (`arrived_at`, `arrived_pages`, `flusher`, `maintainer`, `converter`).
    Bg,
    /// A background texture conversion task (`convert_batch`, `TexPacer` flush) serialized through `TASK_GATE`.
    Task,
}

/// The wire lock, taken with the taker's site recorded. A waiter spins a moment, then blocks
/// (gate4v: waiters spun with yields for up to 2 s, a core each, 18 to 24 cores busy in the
/// loading screen). A watcher logs a hold past 2 s with its site and thread, once per hold (the
/// card hang where threads wait on this lock, lane C, gate2c). Time waited and held is counted
/// a second (the meter's line) and held by site at the run's end (`write_holds`).
macro_rules! wire_lock {
    () => {{
        static STAT: SiteStat = SiteStat::new(concat!(file!(), ":", line!()));
        WireGuard::take(&STAT, Caller::Game)
    }};
    (bg) => {{
        static STAT: SiteStat = SiteStat::new(concat!(file!(), ":", line!()));
        WireGuard::take(&STAT, Caller::Bg)
    }};
    (urgent) => {{
        static STAT: SiteStat = SiteStat::new(concat!(file!(), ":", line!()));
        WireGuard::take(&STAT, Caller::Urgent)
    }};
    // A stream conversion task's take: through the tasks' gate first (`TASK_GATE`).
    (task) => {{
        static STAT: SiteStat = SiteStat::new(concat!(file!(), ":", line!()));
        WireGuard::take(&STAT, Caller::Task)
    }};
    ($caller:expr) => {{
        static STAT: SiteStat = SiteStat::new(concat!(file!(), ":", line!()));
        WireGuard::take(&STAT, $caller)
    }};
}

/// Per-site lock-free wire-lock statistics (one `static SiteStat` per `wire_lock!` call site),
/// avoiding a global mutex acquisition on every `WireGuard::drop`.
struct SiteStat {
    site: &'static str,
    takes: std::sync::atomic::AtomicU64,
    held_ns: std::sync::atomic::AtomicU64,
    max_held_ns: std::sync::atomic::AtomicU64,
    long_holds: std::sync::atomic::AtomicU64,
    long_held_ns: std::sync::atomic::AtomicU64,
    waited_ns: std::sync::atomic::AtomicU64,
    long_waits: std::sync::atomic::AtomicU64,
    long_wait_ns: std::sync::atomic::AtomicU64,
    registered: std::sync::atomic::AtomicBool,
}

impl SiteStat {
    const fn new(site: &'static str) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64};
        Self {
            site,
            takes: AtomicU64::new(0),
            held_ns: AtomicU64::new(0),
            max_held_ns: AtomicU64::new(0),
            long_holds: AtomicU64::new(0),
            long_held_ns: AtomicU64::new(0),
            waited_ns: AtomicU64::new(0),
            long_waits: AtomicU64::new(0),
            long_wait_ns: AtomicU64::new(0),
            registered: AtomicBool::new(false),
        }
    }

    #[inline]
    fn record(&'static self, held: u64, waited: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed};
        if !self.registered.load(Relaxed) && !self.registered.swap(true, AcqRel) {
            ALL_SITES.lock().unwrap_or_else(|e| e.into_inner()).push(self);
        }
        self.takes.fetch_add(1, Relaxed);
        self.held_ns.fetch_add(held, Relaxed);
        self.max_held_ns.fetch_max(held, Relaxed);
        let (long_h, long_h_ns) = long_wait(held);
        if long_h != 0 {
            self.long_holds.fetch_add(long_h, Relaxed);
            self.long_held_ns.fetch_add(long_h_ns, Relaxed);
        }
        if waited != 0 {
            self.waited_ns.fetch_add(waited, Relaxed);
            let (long_w, long_w_ns) = long_wait(waited);
            if long_w != 0 {
                self.long_waits.fetch_add(long_w, Relaxed);
                self.long_wait_ns.fetch_add(long_w_ns, Relaxed);
            }
        }
    }
}

/// Every `SiteStat` that has been taken at least once (locked once per static call site).
static ALL_SITES: Mutex<Vec<&'static SiteStat>> = Mutex::new(Vec::new());

/// Epoch for lock-free hold-duration timestamps stored in `HOLDER_ENTER_NS`.
static WIRE_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
#[inline]
fn wire_epoch() -> std::time::Instant {
    *WIRE_EPOCH.get_or_init(std::time::Instant::now)
}
#[inline]
fn epoch_ns(t: std::time::Instant) -> u64 {
    (t.saturating_duration_since(wire_epoch()).as_nanos() as u64).max(1)
}

/// Lock-free current-holder tracking (written solely by the holder of `LIVE`, read via seqlock
/// by the 250 ms hang watcher). Eliminates 2 mutex acquisitions inside every `wire_lock` hold.
static HOLDER_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOLDER_ENTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOLDER_SITE: std::sync::atomic::AtomicPtr<u8> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static HOLDER_SITE_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HOLDER_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Recent completed holds ring (written and scanned solely while holding `LIVE`), used to
/// attribute `>= 1 ms` game-thread waits to either a single long hold, short-hold barging, or
/// OS wake-up / scheduler delay.
const HOLD_RING_LEN: usize = 64;

struct HoldRingSlot {
    seq: std::sync::atomic::AtomicU64,
    held_us: std::sync::atomic::AtomicU64,
    site_ptr: std::sync::atomic::AtomicPtr<u8>,
    site_len: std::sync::atomic::AtomicUsize,
}

impl HoldRingSlot {
    const fn empty() -> Self {
        use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize};
        Self {
            seq: AtomicU64::new(0),
            held_us: AtomicU64::new(0),
            site_ptr: AtomicPtr::new(std::ptr::null_mut()),
            site_len: AtomicUsize::new(0),
        }
    }
}

static HOLD_RING: [HoldRingSlot; HOLD_RING_LEN] = [const { HoldRingSlot::empty() }; HOLD_RING_LEN];

/// Lock-free seqlock snapshot of the current wire-lock holder: `(site, tid, enter_ns, seq)`.
fn holder_snapshot() -> Option<(&'static str, u32, u64, u64)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    for _ in 0..8 {
        let s1 = HOLDER_SEQ.load(Acquire);
        let enter = HOLDER_ENTER_NS.load(Acquire);
        if enter == 0 {
            return None;
        }
        let ptr = HOLDER_SITE.load(Relaxed);
        let len = HOLDER_SITE_LEN.load(Relaxed);
        let tid = HOLDER_TID.load(Relaxed);
        std::sync::atomic::fence(Acquire);
        let s2 = HOLDER_SEQ.load(Acquire);
        if s1 == s2 && !ptr.is_null() {
            // SAFETY: `ptr..ptr+len` is a `&'static str` published before `HOLDER_ENTER_NS != 0`
            // and unchanged while `HOLDER_SEQ == s1 == s2`.
            let site = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
            return Some((site, tid, enter, s1));
        }
    }
    None
}

/// Per-wait handover & hold breakdown captured for game-thread waits `>= 1 ms`.
#[derive(Clone, Copy)]
struct GameWaitInfo {
    handovers: u64,
    seen: u64,
    sum_hold_us: u64,
    max_hold_us: u64,
    max_hold_site: &'static str,
    prev_site: &'static str,
    prev_held_us: u64,
}

/// Lock-free aggregate breakdown of every game-thread wire-lock wait `>= 1 ms`, separating
/// long single holds, OS wake-up delay (`<= 2` handovers with short holds), and barging (`>= 3`
/// handovers with short holds).
struct GameWaitSummary {
    waits: std::sync::atomic::AtomicU64,
    wait_us: std::sync::atomic::AtomicU64,
    ho_le2_waits: std::sync::atomic::AtomicU64,
    ho_le2_us: std::sync::atomic::AtomicU64,
    ho_3_7_waits: std::sync::atomic::AtomicU64,
    ho_3_7_us: std::sync::atomic::AtomicU64,
    ho_8p_waits: std::sync::atomic::AtomicU64,
    ho_8p_us: std::sync::atomic::AtomicU64,
    max_handovers: std::sync::atomic::AtomicU64,
    long_hold_waits: std::sync::atomic::AtomicU64,
    long_hold_us: std::sync::atomic::AtomicU64,
    wakeup_waits: std::sync::atomic::AtomicU64,
    wakeup_us: std::sync::atomic::AtomicU64,
    barge_waits: std::sync::atomic::AtomicU64,
    barge_us: std::sync::atomic::AtomicU64,
}

impl GameWaitSummary {
    const fn new() -> Self {
        use std::sync::atomic::AtomicU64;
        Self {
            waits: AtomicU64::new(0),
            wait_us: AtomicU64::new(0),
            ho_le2_waits: AtomicU64::new(0),
            ho_le2_us: AtomicU64::new(0),
            ho_3_7_waits: AtomicU64::new(0),
            ho_3_7_us: AtomicU64::new(0),
            ho_8p_waits: AtomicU64::new(0),
            ho_8p_us: AtomicU64::new(0),
            max_handovers: AtomicU64::new(0),
            long_hold_waits: AtomicU64::new(0),
            long_hold_us: AtomicU64::new(0),
            wakeup_waits: AtomicU64::new(0),
            wakeup_us: AtomicU64::new(0),
            barge_waits: AtomicU64::new(0),
            barge_us: AtomicU64::new(0),
        }
    }

    fn record(&self, waited_us: u64, info: GameWaitInfo) {
        use std::sync::atomic::Ordering::Relaxed;
        self.waits.fetch_add(1, Relaxed);
        self.wait_us.fetch_add(waited_us, Relaxed);
        self.max_handovers.fetch_max(info.handovers, Relaxed);
        if info.handovers <= 2 {
            self.ho_le2_waits.fetch_add(1, Relaxed);
            self.ho_le2_us.fetch_add(waited_us, Relaxed);
        } else if info.handovers <= 7 {
            self.ho_3_7_waits.fetch_add(1, Relaxed);
            self.ho_3_7_us.fetch_add(waited_us, Relaxed);
        } else {
            self.ho_8p_waits.fetch_add(1, Relaxed);
            self.ho_8p_us.fetch_add(waited_us, Relaxed);
        }
        if info.max_hold_us >= 1_000 {
            self.long_hold_waits.fetch_add(1, Relaxed);
            self.long_hold_us.fetch_add(waited_us, Relaxed);
        } else if info.handovers <= 2 {
            self.wakeup_waits.fetch_add(1, Relaxed);
            self.wakeup_us.fetch_add(waited_us, Relaxed);
        } else {
            self.barge_waits.fetch_add(1, Relaxed);
            self.barge_us.fetch_add(waited_us, Relaxed);
        }
    }
}

static GAME_WAIT_SUMMARY: GameWaitSummary = GameWaitSummary::new();

/// Read completed hold `s` from `HOLD_RING` while holding `LIVE`.
#[inline]
fn read_hold_ring(s: u64) -> Option<(&'static str, u64)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if s == 0 {
        return None;
    }
    let slot = &HOLD_RING[(s as usize) & (HOLD_RING_LEN - 1)];
    if slot.seq.load(Acquire) != s {
        return None;
    }
    let ptr = slot.site_ptr.load(Relaxed);
    let len = slot.site_len.load(Relaxed);
    let held_us = slot.held_us.load(Relaxed);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr..ptr+len` is a `&'static str`, and `LIVE` serializes all ring writes/reads.
    let site = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    Some((site, held_us))
}

/// Summarize all completed holds in `[start_seq, seq)` while holding `LIVE`.
fn collect_game_wait(start_seq: u64, seq: u64) -> GameWaitInfo {
    let handovers = seq.saturating_sub(start_seq);
    let lo = start_seq.max(seq.saturating_sub(HOLD_RING_LEN as u64)).max(1);
    let mut seen = 0u64;
    let mut sum_hold_us = 0u64;
    let mut max_hold_us = 0u64;
    let mut max_hold_site = "";
    for s in lo..seq {
        if let Some((site, held_us)) = read_hold_ring(s) {
            seen += 1;
            sum_hold_us += held_us;
            if held_us >= max_hold_us {
                max_hold_us = held_us;
                max_hold_site = site;
            }
        }
    }
    let (prev_site, prev_held_us) = read_hold_ring(seq.saturating_sub(1)).unwrap_or(("", 0));
    GameWaitInfo { handovers, seen, sum_hold_us, max_hold_us, max_hold_site, prev_site, prev_held_us }
}

static WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Threads of normal priority waiting for the wire lock: background ones wait their turn.
static FOREGROUND_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Zero-spin foreground priority gate for `Caller::Game`: incremented immediately when any game
/// thread fails `LIVE.try_lock()` (before the brief spin loop, closing the 30 us barging blind
/// spot), causing incoming `Caller::Task`/`Caller::Bg` callers to park on `GAME_GATE` instead of
/// barging ahead of game threads on Windows' unfair `SRWLOCK`.
static GAME_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Number of `Task`/`Bg` threads currently entering or parked on `GAME_GATE`, allowing game
/// threads to skip locking `GAME_GATE.0` on decrement when no background thread is parked.
static GAME_GATE_SLEEPERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GAME_GATE: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());
/// The step-aside on (a test measures without it).
// Off: in gate5u the workers' yield loops took 12-24 processor-seconds a second whenever a
// normal thread waited, and the holders ran starved (a hold of the unmap's begin 17.7 ms).
static PRIORITY_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LONG_WAITS: host::Counter = host::Counter::new("stream: holds of the wire lock past 2 s while others waited");
static GAME_LONG_WIRE_WAITS: host::Counter = host::Counter::new("stream: game-thread wire lock waits >= 5 ms");
static GAME_SPIN_WON: host::Counter = host::Counter::new("stream: game-thread wire lock contentions won in brief spin without kernel sleep");
static LET_GAME_IN: host::Counter = host::Counter::new("stream: conversion batches that gave up the wire lock between two of their jobs to a waiting game thread");
static LET_GAME_IN_BG: host::Counter = host::Counter::new("stream: arrival batches that gave up the wire lock between items to a waiting game thread");

/// True when at least one game thread is waiting on `wire_lock`.
#[inline]
pub(crate) fn game_waiting() -> bool {
    GAME_WAITING.load(std::sync::atomic::Ordering::Acquire) > 0
}

/// Between two jobs a conversion task does under one hold of the lock: a game thread blocked on
/// the lock takes it first. The task lets go and takes the lock again as any task does, behind the
/// game's threads (`GAME_GATE`), so a game thread waits for one job of a batch, not for the batch.
/// Only where a batch's jobs do not depend on one hold: each is planned or finished from the
/// state it finds.
fn let_game_in(g: WireGuard) -> WireGuard {
    if GAME_WAITING.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return g;
    }
    drop(g);
    LET_GAME_IN.hit();
    wire_lock!(task)
}
const GAME_SPIN_US: u64 = 30;

thread_local! {
    /// Cached Win32 thread ID for lock-free hang diagnostics (avoids repeated calls under `LIVE`).
    static CACHED_TID: u32 = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
    /// Known steady priority for stream's own worker threads (`Some(prio)` avoids `GetThreadPriority`
    /// syscalls on every `wire_lock` take; left `None` on game/test threads that may change priority).
    static KNOWN_PRIO: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
}

/// Declare a stream-owned thread's steady Win32 priority so `wire_lock` avoids querying
/// `GetThreadPriority` on every acquisition.
pub(crate) fn set_thread_known_prio(prio: i32) {
    KNOWN_PRIO.with(|c| c.set(Some(prio)));
}

#[inline]
fn current_tid() -> u32 {
    CACHED_TID.with(|&id| id)
}

#[inline]
fn current_prio() -> i32 {
    KNOWN_PRIO.with(|c| c.get()).unwrap_or_else(|| unsafe {
        windows::Win32::System::Threading::GetThreadPriority(windows::Win32::System::Threading::GetCurrentThread())
    })
}

/// The guard, its site stat, since when, and the holder's own priority when it was raised to normal
/// for the hold (a stream worker runs below normal: preempted while it holds the lock, it would
/// keep the game's threads waiting behind threads of lower priority than theirs).
struct WireGuard {
    live: std::mem::ManuallyDrop<std::sync::MutexGuard<'static, Option<Live>>>,
    stat: &'static SiteStat,
    seq: u64,
    since: std::time::Instant,
    old_prio: Option<i32>,
    gate: Option<std::sync::MutexGuard<'static, ()>>,
    waited_ns: u64,
    caller: Caller,
    game_wait: Option<GameWaitInfo>,
}

/// Stream's conversion tasks (`convert`, `convert_page`: up to half the workers, each taking the
/// lock twice a job) queue here first, so one of them at a time stands at the wire lock beside the
/// game's takes (a texture view's description, a DirectStorage arrival, a page map). Run 17: the
/// four task sites' takers waited 255 s for the lock, the game's sites 63 s. Held only while
/// waiting for and holding the wire lock, and nothing under the wire lock takes it, so it adds
/// no wait cycle. Neither lock is fair, so this narrows the game's wait; it does not bound it.
static TASK_GATE: Mutex<()> = Mutex::new(());
/// Tasks at the wire lock itself now (past the gate).
static TASKS_AT_LOCK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static TASKS_AT_LOCK_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static RAISED: host::Counter = host::Counter::new("stream: wire lock holds by a thread below normal priority, raised to normal for the hold");

/// Raises this thread to normal priority if it is below: its old priority. Called outside `LIVE`
/// so kernel `GetThreadPriority`/`SetThreadPriority` syscalls never extend wire-lock hold times.
#[inline]
fn raise() -> Option<i32> {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    let old = current_prio();
    (old < THREAD_PRIORITY_NORMAL.0 && unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) }.is_ok()).then(|| {
        RAISED.hit();
        old
    })
}

impl WireGuard {
    fn take(stat: &'static SiteStat, caller: Caller) -> WireGuard {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
        static WATCH: Once = Once::new();
        WATCH.call_once(|| {
            let _ = wire_epoch();
            std::thread::spawn(watch);
        });
        ensure_card_ready();
        let task = caller == Caller::Task;
        let start = std::time::Instant::now();
        let mut waited_any = false;
        // Taken at once if free, else blocked on (no spinning: the holds are short, and a
        // spinner takes a core from the holder).
        let gate = task.then(|| match TASK_GATE.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited_any = true;
                WAITING.fetch_add(1, Relaxed);
                let g = TASK_GATE.lock().unwrap_or_else(|e| e.into_inner());
                WAITING.fetch_sub(1, Relaxed);
                g
            }
        });
        let background = if PRIORITY_ON.load(Relaxed) {
            current_prio() < windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0
        } else {
            false
        };
        if background {
            while FOREGROUND_WAITING.load(Acquire) > 0 {
                waited_any = true;
                std::thread::yield_now();
            }
        }
        if matches!(caller, Caller::Task | Caller::Bg) && GAME_WAITING.load(Acquire) > 0 {
            waited_any = true;
            WAITING.fetch_add(1, Relaxed);
            GAME_GATE_SLEEPERS.fetch_add(1, SeqCst);
            let mut gg = GAME_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
            while GAME_WAITING.load(SeqCst) > 0 {
                gg = GAME_GATE.1.wait(gg).unwrap_or_else(|e| e.into_inner());
            }
            drop(gg);
            GAME_GATE_SLEEPERS.fetch_sub(1, Release);
            WAITING.fetch_sub(1, Relaxed);
        }
        // Raise below-normal threads outside `LIVE` (after `TASK_GATE` and any priority step-aside)
        // so `SetThreadPriority` never runs under the global lock and the thread wakes at normal.
        let old_prio = raise();
        if task {
            let _n = TASKS_AT_LOCK.fetch_add(1, AcqRel) + 1;
            #[cfg(test)]
            TASKS_AT_LOCK_PEAK.fetch_max(_n, AcqRel);
        }
        let mut start_seq = 0u64;
        let g = match LIVE.try_lock() {
            Ok(x) => x,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited_any = true;
                let sb = HOLDER_SEQ.load(Acquire);
                let active = HOLDER_ENTER_NS.load(Acquire) != 0;
                start_seq = if active { sb } else { sb + 1 };
                // Publish `GAME_WAITING` BEFORE the brief spin so `let_game_in()` and incoming
                // `Bg`/`Task` threads step aside at t=0 us instead of barging during the 30 us spin.
                if caller == Caller::Game {
                    GAME_WAITING.fetch_add(1, SeqCst);
                }
                let mut spun = None;
                if caller == Caller::Game {
                    loop {
                        for _ in 0..32 {
                            std::hint::spin_loop();
                        }
                        match LIVE.try_lock() {
                            Ok(x) => {
                                spun = Some(x);
                                break;
                            }
                            Err(std::sync::TryLockError::Poisoned(e)) => {
                                spun = Some(e.into_inner());
                                break;
                            }
                            Err(std::sync::TryLockError::WouldBlock) => {
                                if start.elapsed().as_micros() >= GAME_SPIN_US as u128 {
                                    break;
                                }
                            }
                        }
                    }
                }
                let g = if let Some(x) = spun {
                    GAME_SPIN_WON.hit();
                    x
                } else {
                    WAITING.fetch_add(1, Relaxed);
                    if !background {
                        FOREGROUND_WAITING.fetch_add(1, AcqRel);
                    }
                    let g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                    if !background {
                        FOREGROUND_WAITING.fetch_sub(1, AcqRel);
                    }
                    WAITING.fetch_sub(1, Relaxed);
                    g
                };
                if caller == Caller::Game {
                    if GAME_WAITING.fetch_sub(1, SeqCst) == 1 && GAME_GATE_SLEEPERS.load(SeqCst) > 0 {
                        let _gg = GAME_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
                        GAME_GATE.1.notify_all();
                    }
                }
                g
            }
        };
        if task {
            TASKS_AT_LOCK.fetch_sub(1, AcqRel);
        }
        let (now, waited_ns) = if waited_any {
            let now = std::time::Instant::now();
            (now, (now - start).as_nanos() as u64)
        } else {
            (start, 0)
        };
        let seq = HOLDER_SEQ.fetch_add(1, AcqRel) + 1;
        HOLDER_SITE.store(stat.site.as_ptr() as *mut u8, Relaxed);
        HOLDER_SITE_LEN.store(stat.site.len(), Relaxed);
        HOLDER_TID.store(current_tid(), Relaxed);
        HOLDER_ENTER_NS.store(epoch_ns(now), Release);
        let game_wait = if caller == Caller::Game && waited_ns >= 1_000_000 {
            let eff_start = if start_seq != 0 { start_seq } else { seq };
            Some(collect_game_wait(eff_start, seq))
        } else {
            None
        };
        WireGuard {
            live: std::mem::ManuallyDrop::new(g),
            stat,
            seq,
            since: now,
            old_prio,
            gate,
            waited_ns,
            caller,
            game_wait,
        }
    }
}

impl Drop for WireGuard {
    /// The lock and the tasks' gate let go first; the holder's priority and the hold's counts
    /// after (the meter takes locks of its own, which the next taker's hold would wait behind).
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        if !std::thread::panicking() {
            if let Some(c) = self.live.as_mut().and_then(|l| l.card.as_mut()) {
                c.flush_hold_marks();
            }
        }
        let held = self.since.elapsed().as_nanos() as u64;
        let held_us = held / 1000;
        let slot = &HOLD_RING[(self.seq as usize) & (HOLD_RING_LEN - 1)];
        slot.held_us.store(held_us, Relaxed);
        slot.site_ptr.store(self.stat.site.as_ptr() as *mut u8, Relaxed);
        slot.site_len.store(self.stat.site.len(), Relaxed);
        slot.seq.store(self.seq, Release);
        HOLDER_ENTER_NS.store(0, Release);
        // SAFETY: dropped once, here; the field is not used after.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.live) };
        drop(self.gate.take());
        if let Some(old) = self.old_prio {
            use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY};
            let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(old)) };
        }
        let waited = self.waited_ns;
        let waited_us = waited / 1000;
        host::meter::count("stream: wire lock waited, microseconds", waited_us, false);
        // The same wait by who waited: conversion tasks serialize on TASK_GATE; game threads and
        // background stream threads are counted separately so slow frames distinguish true game
        // stalls from background DirectStorage / worker contention.
        match self.caller {
            Caller::Task => {
                host::meter::count("stream: wire lock waited by stream's conversion tasks (their gate and the lock), microseconds", waited_us, false);
            }
            Caller::Game => {
                host::meter::count("stream: wire lock waited by other takers (the game's threads, arrivals, the converter), microseconds", waited_us, false);
                host::meter::count("stream: wire lock waited by game threads, microseconds", waited_us, false);
                host::frames::note_wire_game_wait_us(waited_us, self.stat.site);
                if let Some(info) = self.game_wait {
                    GAME_WAIT_SUMMARY.record(waited_us, info);
                    if waited >= 5_000_000 {
                        GAME_LONG_WIRE_WAITS.hit();
                        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if LOGGED.fetch_add(1, Relaxed) < 48 {
                            let base_name = |s: &'static str| if s.is_empty() { "-" } else { s.rsplit(['\\', '/']).next().unwrap_or(s) };
                            let site = base_name(self.stat.site);
                            let max_site = base_name(info.max_hold_site);
                            let prev = base_name(info.prev_site);
                            host::log!(
                                "stream: game wire-lock wait {:.2} ms at {site} (frame {}); handovers={} (seen {}, sum_hold={:.2} ms, max_hold={:.2} ms at {max_site}, prev {prev} {:.2} ms)",
                                waited_us as f64 / 1000.0,
                                host::frames::current_frame(),
                                info.handovers,
                                info.seen,
                                info.sum_hold_us as f64 / 1000.0,
                                info.max_hold_us as f64 / 1000.0,
                                info.prev_held_us as f64 / 1000.0,
                            );
                        }
                    }
                }
            }
            Caller::Bg | Caller::Urgent => {
                host::meter::count("stream: wire lock waited by other takers (the game's threads, arrivals, the converter), microseconds", waited_us, false);
                host::meter::count("stream: wire lock waited by background stream threads, microseconds", waited_us, false);
                host::frames::add_wire_bg_wait_us(waited_us);
            }
        }
        host::meter::count("stream: wire lock held, microseconds", held_us, false);
        host::frames::note_wire_hold_us(held_us, self.stat.site);
        self.stat.record(held, waited);
    }
}

/// A wait of `waited` nanoseconds as a long one: (1, its nanoseconds) past a millisecond, the
/// length a frame's thread notices; (0, 0) under it.
fn long_wait(waited: u64) -> (u64, u64) {
    if waited > 1_000_000 {
        (1, waited)
    } else {
        (0, 0)
    }
}

#[cfg(test)]
#[test]
fn a_wait_past_a_millisecond_is_a_long_one() {
    assert_eq!(long_wait(999_999), (0, 0));
    assert_eq!(long_wait(1_000_000), (0, 0));
    assert_eq!(long_wait(2_500_000), (1, 2_500_000));
}

#[cfg(test)]
#[test]
fn dequeue_batch_size_keeps_parallelism_on_small_bursts_and_coalesces_backlogs() {
    use crate::dstorage::{dequeue_batch_size, TEX_DEQUEUE_MAX};
    assert_eq!(dequeue_batch_size(1, 4, TEX_DEQUEUE_MAX), 1);
    assert_eq!(dequeue_batch_size(4, 4, TEX_DEQUEUE_MAX), 1);
    assert_eq!(dequeue_batch_size(5, 4, TEX_DEQUEUE_MAX), 2);
    assert_eq!(dequeue_batch_size(8, 4, TEX_DEQUEUE_MAX), 2);
    assert_eq!(dequeue_batch_size(8, 8, TEX_DEQUEUE_MAX), 1);
    assert_eq!(dequeue_batch_size(32, 4, TEX_DEQUEUE_MAX), 8);
    assert_eq!(dequeue_batch_size(64, 4, TEX_DEQUEUE_MAX), 16);
    assert_eq!(dequeue_batch_size(200, 4, TEX_DEQUEUE_MAX), TEX_DEQUEUE_MAX);
    assert_eq!(dequeue_batch_size(1, 0, TEX_DEQUEUE_MAX), 1);
}

#[cfg(test)]
#[test]
fn coalesce_batch_size_absorbs_small_bursts_and_scales_across_workers() {
    use crate::dstorage::{coalesce_batch_size, COALESCE_MIN_CHUNK, TEX_DEQUEUE_MAX};
    assert_eq!(coalesce_batch_size(1, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), 1);
    assert_eq!(coalesce_batch_size(4, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), 4);
    assert_eq!(coalesce_batch_size(8, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), 8);
    assert_eq!(coalesce_batch_size(12, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), 8);
    assert_eq!(coalesce_batch_size(40, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), 10);
    assert_eq!(coalesce_batch_size(200, COALESCE_MIN_CHUNK, 4, TEX_DEQUEUE_MAX), TEX_DEQUEUE_MAX);
}

/// The watcher: a hold past 2 s with others waiting is logged once, with its site and thread.
fn watch() {
    let mut told = 0;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let Some((site, t, enter_ns, n)) = holder_snapshot() else { continue };
        let waiting = WAITING.load(std::sync::atomic::Ordering::Relaxed);
        if waiting == 0 || n == told {
            continue;
        }
        let held_ns = epoch_ns(std::time::Instant::now()).saturating_sub(enter_ns);
        if held_ns > 2_000_000_000 {
            told = n;
            LONG_WAITS.hit();
            host::log!("stream: the wire lock held {:.1} s from {site} by thread {t}, {waiting} waiting", held_ns as f64 / 1e9);
        }
    }
}

/// The wire lock's holds by site at the run's end, most time held first, plus the aggregate
/// handover / wake-up / long-hold breakdown across all game-thread waits >= 1 ms.
fn write_holds() {
    use std::sync::atomic::Ordering::Relaxed;
    let Ok(sites) = ALL_SITES.try_lock().map(|h| h.clone()) else { return };
    let mut hs: Vec<_> = sites
        .into_iter()
        .map(|s| {
            (
                s.site,
                s.takes.load(Relaxed),
                s.held_ns.load(Relaxed),
                s.max_held_ns.load(Relaxed),
                s.long_holds.load(Relaxed),
                s.long_held_ns.load(Relaxed),
                s.waited_ns.load(Relaxed),
                s.long_waits.load(Relaxed),
                s.long_wait_ns.load(Relaxed),
            )
        })
        .collect();
    hs.sort_by_key(|x| std::cmp::Reverse(x.2));
    for s in hs.iter().take(16) {
        host::log!(
            "stream: wire lock at {}: {} takes, held {:.0} ms (max {:.2} ms, {} holds >1 ms = {:.0} ms), others waited {:.0} ms to take it there; {} waits past 1 ms, {:.0} ms in them",
            s.0,
            s.1,
            s.2 as f64 / 1e6,
            s.3 as f64 / 1e6,
            s.4,
            s.5 as f64 / 1e6,
            s.6 as f64 / 1e6,
            s.7,
            s.8 as f64 / 1e6,
        );
    }
    let gw = GAME_WAIT_SUMMARY.waits.load(Relaxed);
    if gw > 0 {
        host::log!(
            "stream: game wire-lock waits >=1 ms: {} waits ({:.1} ms); handovers 0-2={} ({:.1} ms), 3-7={} ({:.1} ms), 8+={} ({:.1} ms), max_handovers={}; class: long_hold={} ({:.1} ms), wakeup_delay={} ({:.1} ms), short_barge={} ({:.1} ms)",
            gw,
            GAME_WAIT_SUMMARY.wait_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.ho_le2_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.ho_le2_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.ho_3_7_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.ho_3_7_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.ho_8p_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.ho_8p_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.max_handovers.load(Relaxed),
            GAME_WAIT_SUMMARY.long_hold_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.long_hold_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.wakeup_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.wakeup_us.load(Relaxed) as f64 / 1000.0,
            GAME_WAIT_SUMMARY.barge_waits.load(Relaxed),
            GAME_WAIT_SUMMARY.barge_us.load(Relaxed) as f64 / 1000.0,
        );
    }
}

impl std::ops::Deref for WireGuard {
    type Target = Option<Live>;
    fn deref(&self) -> &Option<Live> {
        &self.live
    }
}

impl std::ops::DerefMut for WireGuard {
    fn deref_mut(&mut self) -> &mut Option<Live> {
        &mut self.live
    }
}
static START: Once = Once::new();

static NO_CARD: host::Counter = host::Counter::new("stream: card sends before the device (dropped)");
static PAGES_SENT: host::Counter = host::Counter::new("stream: graphics pages fully arrived and sent to the card (the card reads only its copies from then on)");
static ARRIVED_OUTSIDE: host::Counter = host::Counter::new("stream: bytes arrived outside the pool's windows");

/// Tells mem the pool's figures for the loader's budget word: system pages held, and bytes
/// stream has copied to the card.
/// Ranges of dropped textures leave the pool and the id table.
fn forget(l: &mut Live) {
    let Some(c) = l.card.as_mut() else { return };
    let gone: std::collections::HashSet<u64> = c.take_forgotten().into_iter().collect();
    if gone.is_empty() {
        return;
    }
    for &id in &gone {
        l.pool.forget(id);
    }
    drop_ids(&mut l.ids, &mut l.keys, &gone, |id| c.has_range(id));
}

/// The id table without the forgotten ids the card no longer holds a range for (an id the card
/// took again stays), each found through `keys`.
fn drop_ids(ids: &mut HashMap<(u64, u64, u64), u64>, keys: &mut HashMap<u64, (u64, u64, u64)>, gone: &std::collections::HashSet<u64>, held: impl Fn(u64) -> bool) {
    for &id in gone {
        if !held(id) {
            if let Some(k) = keys.remove(&id) {
                ids.remove(&k);
            }
        }
    }
}

/// The id of range `key`: its own, or the next one (ids are never given twice).
fn id_of(ids: &mut HashMap<(u64, u64, u64), u64>, keys: &mut HashMap<u64, (u64, u64, u64)>, next: &mut u64, key: (u64, u64, u64)) -> u64 {
    *ids.entry(key).or_insert_with(|| {
        *next += 1;
        keys.insert(*next, key);
        *next
    })
}

/// Work drained under `wire_lock!()` in `report(l)` to be pushed to workers and reported to `mem`
/// AFTER dropping `wire_lock!()` so queue locks and heap allocations never extend wire-lock holds.
#[must_use]
struct PendingWork {
    queued: Vec<(u64, u64, u64, u64)>,
    tex_priority: bool,
    page_ctx: Option<crate::card::PagePlanCtx>,
    page_queue: Vec<(u32, u64, u32, u64, u64)>,
    page_priority: bool,
    sent_pages: Vec<u32>,
}

impl PendingWork {
    fn empty() -> Self {
        Self { queued: Vec::new(), tex_priority: false, page_ctx: None, page_queue: Vec::new(), page_priority: false, sent_pages: Vec::new() }
    }

    fn dispatch(self) {
        if !self.queued.is_empty() {
            crate::dstorage::enqueue_tex_sends(self.queued, self.tex_priority);
        }
        if let Some(ctx) = self.page_ctx {
            if !self.page_queue.is_empty() {
                crate::dstorage::enqueue_urgent_pages(ctx, self.page_queue, self.page_priority);
            }
        }
        for page in self.sent_pages {
            PAGES_SENT.hit();
            mem::graphics_page_sent(page);
        }
    }
}

static IN_PAGE_BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn on_page_batch(begin: bool) {
    if !crate::submit::tile_opt_on() {
        return;
    }
    if begin {
        IN_PAGE_BATCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        crate::submit::set_page_batch(true);
    } else {
        let prev = IN_PAGE_BATCH.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        if prev == 1 {
            {
                let mut g = wire_lock!();
                if let Some(c) = g.as_mut().and_then(|l| l.card.as_mut()) {
                    c.flush_tiles();
                }
            }
        }
        crate::submit::set_page_batch(false);
    }
}

fn report(l: &mut Live) -> PendingWork {
    forget(l);
    let mut queued = Vec::new();
    let mut page_ctx = None;
    let mut page_queue = Vec::new();
    if let Some(c) = l.card.as_mut() {
        if IN_PAGE_BATCH.load(std::sync::atomic::Ordering::Acquire) == 0 {
            c.flush_tiles();
        }
        queued = c.take_queued();
        page_queue = c.take_page_queue();
        if !page_queue.is_empty() {
            page_ctx = Some(c.page_plan_ctx());
        }
    }
    mem::set_streamed(l.pool.system_pages * TILE, l.card.as_ref().map_or(0, |c| c.on_card));
    // From here the card reads only its copies: a processor write to these pages is residue
    // (mem's census, VICTORY_MEM_RESIDUE=1).
    let sent_pages = l.pool.take_sent_pages();
    PendingWork { queued, tex_priority: false, page_ctx, page_queue, page_priority: false, sent_pages }
}

/// A card that is not there yet: nothing is described before the device, so this only counts.
struct NoCard;

impl Card for NoCard {
    fn send_range(&mut self, _: u64, _: u64, _: u64) {
        NO_CARD.hit();
    }
    fn free(&mut self, _: u64) {}
}

static GIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mem's ask, once a second while the card is over Windows' budget: the flusher releases every
/// wholly free card heap (it takes the wire lock; mem's thread does not wait for it). The bytes
/// returned are those freed since the last ask (one ask late). Cold levels are not evicted.
fn give(want: u64) -> u64 {
    if want > 0 {
        *crate::card::OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        GIVE.store(true, std::sync::atomic::Ordering::Release);
    }
    GIVEN.swap(0, std::sync::atomic::Ordering::AcqRel)
}

/// Fast 1 ms copy-batch flusher: flushes open sync copy batches, open background texture batches,
/// and coalesced NULL-unmap watermarks. Slow maintenance (`CreateHeap`, `CreateReservedResource`,
/// off-lock heap drops, compaction) runs on the separate `maintainer` thread so it never delays a
/// flush. All three flags are cleared strictly inside `D3dCard::flush_*()` under `wire_lock`.
fn flusher() {
    set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0);
    let mut tick = 0u32;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1));
        tick = tick.wrapping_add(1);
        let r = std::panic::catch_unwind(|| {
            if crate::card::BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire) {
                flush_sync_step(Caller::Bg);
            }
            // Pace periodic background `q_tex` flushes to 4 ms (game `before_submits`, batch caps,
            // `TexPacer`, and cross-queue hazards still flush immediately on demand) so consecutive
            // mip arrivals coalesce into fewer `UpdateTileMappings` and `ExecuteCommandLists` calls.
            if tick % 4 == 0 && crate::card::TEX_BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire) {
                flush_tex_step();
            }
            // Pace periodic `q_unmap` watermark signals to 8 ms (cross-queue reuse and CardMark-
            // ready `reclaim()` still signal immediately on demand) so NULL unmaps coalesce and
            // subresource NULLs superseded by whole-resource NULLs are pruned without stalling
            // `q_tex` cross-queue reuse.
            if tick % 8 == 0 && crate::card::UNMAP_DIRTY.load(std::sync::atomic::Ordering::Acquire) {
                flush_unmap_step();
            }
        });
        if r.is_err() {
            FLUSHER_PANICKED.hit();
            host::log!("stream: the flusher's step panicked (it goes on)");
        }
    }
}

/// Dedicated background maintenance thread for slow heap allocations, over-budget frees, periodic
/// compaction, and hold diagnostics, isolated from the 1 ms `flusher` thread.
fn maintainer() {
    set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0);
    let mut last_watch = std::time::Instant::now();
    let mut last_compact_check = std::time::Instant::now();
    let mut last_reclaim_check = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let r = std::panic::catch_unwind(|| {
            if crate::card::HEAPS_LOW.swap(false, std::sync::atomic::Ordering::AcqRel) {
                make_heaps_ahead();
            }
            if GIVE.swap(false, std::sync::atomic::Ordering::AcqRel) {
                let (freed, dropped_heaps, plan) = {
                    let mut g = wire_lock!(bg);
                    live(&mut g)
                        .and_then(|l| l.card.as_mut())
                        .map_or((0, Vec::new(), None), |c| c.give_spares_and_plan_compact())
                };
                if !dropped_heaps.is_empty() {
                    let t = std::time::Instant::now();
                    drop(dropped_heaps);
                    host::meter::count("stream: microseconds dropping spare heaps on flusher (off wire lock)", t.elapsed().as_micros() as u64, false);
                }
                GIVEN.fetch_add(freed, std::sync::atomic::Ordering::AcqRel);
                if let Some(plan) = plan {
                    let (premade_shells, premade_buf) = build_compact_plan(plan);
                    let mut g = wire_lock!(bg);
                    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
                        c.run_over_budget_compact(premade_shells, premade_buf);
                    }
                }
            }
        });
        if r.is_err() {
            FLUSHER_PANICKED.hit();
            host::log!("stream: the maintainer's step panicked (it goes on)");
        }
        if last_watch.elapsed() >= std::time::Duration::from_millis(100) {
            last_watch = std::time::Instant::now();
            let _ = std::panic::catch_unwind(watch_holds);
            let _ = std::panic::catch_unwind(maybe_seed_reserved_shells);
        }
        if last_reclaim_check.elapsed() >= std::time::Duration::from_millis(250) {
            last_reclaim_check = std::time::Instant::now();
            let _ = std::panic::catch_unwind(|| {
                if let Ok(mut g) = LIVE.try_lock() {
                    if let Some(c) = g.as_mut().and_then(|l| l.card.as_mut()) {
                        c.tick_reclaim();
                    }
                }
            });
        }
        if last_compact_check.elapsed() >= std::time::Duration::from_millis(150) {
            last_compact_check = std::time::Instant::now();
            if std::panic::catch_unwind(maybe_compact).is_err() {
                FLUSHER_PANICKED.hit();
                host::log!("stream: the maintainer's periodic compaction panicked (it goes on)");
            }
        }
    }
}

fn build_compact_plan(plan: crate::card::CompactPlan) -> (Vec<(windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC, windows::Win32::Graphics::Direct3D12::ID3D12Resource)>, Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>) {
    let mut premade_shells = Vec::with_capacity(plan.shells.len());
    for desc in plan.shells {
        if let Ok(res) = crate::card::make_reserved(&plan.device, &desc) {
            premade_shells.push((desc, res));
        }
    }
    let premade_buf = if plan.need_win_buf {
        crate::card::make_compact_buf(&plan.device).ok()
    } else {
        None
    };
    (premade_shells, premade_buf)
}

/// Opportunistic steady-state heap compaction on the maintainer thread: checks sparsity via a
/// non-blocking `try_lock`, creates any missing scratch reserved shells off `wire_lock`, and
/// runs a bounded micro-slice pass under `wire_lock!(bg)`.
fn maybe_compact() {
    let plan = {
        let Ok(mut g) = LIVE.try_lock() else { return };
        g.as_mut().and_then(|l| l.card.as_mut()).and_then(|c| c.plan_periodic_compact())
    };
    let Some(plan) = plan else { return };
    let (do_tex, do_win) = (plan.do_tex, plan.do_win);
    let (premade_shells, premade_buf) = build_compact_plan(plan);
    let mut g = wire_lock!(bg);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.run_periodic_compact(premade_shells, premade_buf, do_tex, do_win);
    }
}

static FLUSHER_PANICKED: host::Counter = host::Counter::new("stream: flusher steps that panicked (the flusher goes on)");
static LONG_BATCHES: host::Counter = host::Counter::new("stream: copy batches seen open over 50 ms (the game's queues wait for their value)");
static LONG_TICKETS: host::Counter = host::Counter::new("stream: gate tickets seen unpassed over 500 ms (the game's queues wait for them)");

#[derive(Clone, Copy, PartialEq, Eq)]
enum TexSubmitFlush {
    Off,
    Priority,
    All,
}

/// Controls when `before_submits` flushes open `q_tex` batches on game `ExecuteCommandLists`:
/// - default / `priority`: flush immediately when an actively bound priority texture is in the
///   open `q_tex` batch (`TEX_PRIORITY_OPEN`), while letting speculative background arrivals
///   coalesce cleanly on the 4 ms flusher tick + auto-flush thresholds.
/// - `all`: flush on any open `q_tex` batch (`TEX_BATCH_OPEN`).
/// - `0`: never flush `q_tex` on game submits (diagnostic only).
fn tex_submit_flush_mode() -> TexSubmitFlush {
    static MODE: std::sync::OnceLock<TexSubmitFlush> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_TEX_SUBMIT_FLUSH").ok().as_deref() {
        Some("0") | Some("off") => TexSubmitFlush::Off,
        Some("all") => TexSubmitFlush::All,
        _ => TexSubmitFlush::Priority,
    })
}

#[inline]
fn tex_submit_flush_due() -> bool {
    match tex_submit_flush_mode() {
        TexSubmitFlush::Off => false,
        TexSubmitFlush::Priority => crate::card::TEX_PRIORITY_OPEN.load(std::sync::atomic::Ordering::Acquire),
        TexSubmitFlush::All => crate::card::TEX_BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire),
    }
}

/// Flush any open copy batch (`q_sync` and priority/all `q_tex`) before a game command-list
/// submission under a single `wire_lock` acquisition so no copy or tile mapping races with
/// `ExecuteCommandLists`.
fn flush_open_for_submit() {
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        if crate::card::BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire) {
            if let Err(e) = c.flush_sync() {
                host::log!("stream: a sync copy batch refused: {e}");
            }
        }
        if tex_submit_flush_due() {
            if let Err(e) = c.flush_tex() {
                host::log!("stream: a tex copy batch refused: {e}");
            }
        }
    }
}

/// Flush the sync copy queue's open batch (`q_sync`).
fn flush_sync_step(caller: Caller) {
    let mut g = wire_lock!(caller);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        if let Err(e) = c.flush_sync() {
            host::log!("stream: a sync copy batch refused: {e}");
        }
    }
}

/// Flush the background streamed texture queue's open batch (`q_tex`) from the flusher thread.
fn flush_tex_step() {
    let mut g = wire_lock!(bg);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        if let Err(e) = c.flush_tex() {
            host::log!("stream: a tex copy batch refused: {e}");
        }
    }
}

/// Flush `q_tex` from a background texture conversion worker through `TASK_GATE` (so `TexPacer`
/// never bypasses `TASK_GATE` to contend directly with game threads on `wire_lock`).
fn flush_tex_task_step() {
    if !crate::card::TEX_BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut g = wire_lock!(task);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        if let Err(e) = c.flush_tex() {
            host::log!("stream: a tex copy batch refused: {e}");
        }
    }
}

/// Signal the background NULL-unmap queue (`q_unmap`) if dirty.
fn flush_unmap_step() {
    let mut g = wire_lock!(bg);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.flush_unmap_signal();
    }
}

/// Every 100 ms: a batch open over 50 ms or a ticket unpassed over 500 ms is counted and its
/// first lines logged with what holds it (the game's queues wait for both).
fn watch_holds() {
    static LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let line = |m: String| {
        if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
            host::log!("{m}");
        }
    };
    static GAUGED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if let Ok(mut g) = LIVE.try_lock() {
        if let Some(c) = g.as_mut().and_then(|l| l.card.as_mut()) {
            let mut at = GAUGED.lock().unwrap_or_else(|e| e.into_inner());
            if at.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                *at = Some(std::time::Instant::now());
                c.gauge_heaps();
            }
            if let Some((v, age, n, done)) = c.open_batch().filter(|b| b.1 > std::time::Duration::from_millis(50)) {
                LONG_BATCHES.hit();
                line(format!("stream: copy batch {v} open {} ms with {n} copies (the queue has passed {done}; flusher flag {})", age.as_millis(), crate::card::BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire)));
            }
        }
    }
    let (head, last, queued) = {
        let q = CONV.lock().unwrap_or_else(|e| e.into_inner());
        (q.0.front().map(|x| (x.1, x.2.elapsed())), q.1, q.0.len())
    };
    let now = CONV_NOW.lock().unwrap_or_else(|e| e.into_inner()).iter().min_by_key(|x| x.2).map(|&(k, t, at)| (k, t, at.elapsed()));
    let passed = PASSED_TO.load(std::sync::atomic::Ordering::Acquire);
    let long = now.is_some_and(|n| n.2 > std::time::Duration::from_millis(500)) || head.is_some_and(|h| h.1 > std::time::Duration::from_millis(500));
    if long && passed < last {
        LONG_TICKETS.hit();
        let gate = GATE.get().map(|g| unsafe { g.0.GetCompletedValue() });
        line(format!("stream: gate tickets handed to {last}, passed to {passed} (fence {gate:?}); the converter on {now:?}; {queued} queued, the oldest {head:?}"));
    }
}

/// Per-heap-kind single-flight gates (`HeapKind` index 0..4) ensuring at most one thread per kind
/// executes an off-lock 64 MiB `CreateHeap` at a time. Strict lock order: `HEAP_MAKING` -> brief
/// `wire_lock` (re-check / install); NEVER acquire `HEAP_MAKING` while holding `wire_lock`.
static HEAP_MAKING: [Mutex<()>; 4] = [Mutex::new(()), Mutex::new(()), Mutex::new(()), Mutex::new(())];

/// e3: the heaps the card runs low on, made without the lock (a 64 MiB CreateHeap takes
/// milliseconds) and then added under it: a mapping call of the game's never makes one.
/// Uses `try_lock` on `HEAP_MAKING` per kind so `maintainer` never duplicates an in-flight
/// off-lock `CreateHeap` already running on another thread.
fn make_heaps_ahead() {
    let want = {
        let mut g = wire_lock!(bg);
        live(&mut g)
            .and_then(|l| l.card.as_ref())
            .map(|c| {
                let (_, tiles, pages) = c.heaps_wanted();
                (tiles.is_some(), pages.is_some(), c.small_heap_wanted().is_some(), c.placed_heap_wanted().is_some())
            })
    };
    let Some((want_tile, want_page, want_small, want_placed)) = want else { return };

    let try_make = |kind: crate::card::HeapKind, flags: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAGS, ask: fn(&D3dCard) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Device, u64)>, add: fn(&mut D3dCard, windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)| {
        let Ok(_flight) = HEAP_MAKING[kind as usize].try_lock() else {
            crate::card::D3dCard::note_heap_race_saved();
            return;
        };
        let target = {
            let mut g = wire_lock!(bg);
            live(&mut g).and_then(|l| l.card.as_ref()).and_then(ask)
        };
        let Some((dev, tiles)) = target else {
            crate::card::D3dCard::note_heap_race_saved();
            return;
        };
        if let Ok(h) = crate::card::make_heap(&dev, tiles, flags) {
            let mut g = wire_lock!(bg);
            if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
                add(c, h, tiles);
            }
        }
    };

    if want_tile {
        try_make(
            crate::card::HeapKind::Tile,
            crate::card::TEXTURE_TILES,
            |c| {
                let (d, t, _) = c.heaps_wanted();
                t.map(|n| (d, n))
            },
            |c, h, n| c.add_heap(h, n, false),
        );
    }
    if want_page {
        try_make(
            crate::card::HeapKind::Window,
            crate::card::WINDOW_HEAP,
            |c| {
                let (d, _, p) = c.heaps_wanted();
                p.map(|n| (d, n))
            },
            |c, h, n| c.add_heap(h, n, true),
        );
    }
    if want_small {
        try_make(
            crate::card::HeapKind::Small,
            crate::card::TEXTURE_TILES,
            |c| c.small_heap_wanted(),
            |c, h, n| c.add_small_heap(h, n),
        );
    }
    if want_placed {
        try_make(
            crate::card::HeapKind::Placed,
            crate::card::TEXTURE_TILES,
            |c| c.placed_heap_wanted(),
            |c, h, n| c.add_placed_heap(h, n),
        );
    }
}

/// Once the first present lands (entering the idle boot/menu window), seed `D3dCard::reserved_seen`
/// from `<cache_dir>\reserved-shells.tsv` so the idle-priority `prewarmer` mints 0-VRAM shells
/// before world-load starts.
fn maybe_seed_reserved_shells() {
    static SEEDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if cfg!(test) || SEEDED.load(std::sync::atomic::Ordering::Acquire) || host::meter::presents() < 1 {
        return;
    }
    let has_card = LIVE.try_lock().is_ok_and(|g| g.as_ref().is_some_and(|l| l.card.is_some()));
    if !has_card {
        return;
    }
    if SEEDED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let path = host::paths::cache_dir().join(crate::card::RESERVED_SHELLS_FILE);
    let rows = crate::card::read_reserved_shells(&path);
    if rows.is_empty() {
        return;
    }
    let seeded = {
        let mut g = wire_lock!(bg);
        live(&mut g).and_then(|l| l.card.as_mut()).map_or(0, |c| c.seed_reserved_shells(rows))
    };
    if seeded > 0 {
        host::log!("stream: seeded {seeded} canonical reserved-shell shapes from {} for idle pre-warming", crate::card::RESERVED_SHELLS_FILE);
    }
}

fn write_reserved_shells() {
    if cfg!(test) {
        return;
    }
    let rows = LIVE
        .try_lock()
        .ok()
        .and_then(|g| g.as_ref().and_then(|l| l.card.as_ref()).map(|c| c.snapshot_reserved_seen()));
    if let Some(rows) = rows {
        let path = host::paths::cache_dir().join(crate::card::RESERVED_SHELLS_FILE);
        let _ = crate::card::write_reserved_shells_to(&path, &rows);
    }
}

/// Event-driven idle-priority background thread that pre-warms 0-VRAM reserved texture shells off
/// `wire_lock` for dynamically observed and idle-seeded shapes, backing off whenever active
/// streaming UTM or game `PreMakeKind::Reserved` holds the WDDM adapter lock.
fn prewarmer() {
    crate::card::register_prewarm_thread(std::thread::current());
    unsafe {
        let _ = windows::Win32::System::Threading::SetThreadPriority(
            windows::Win32::System::Threading::GetCurrentThread(),
            windows::Win32::System::Threading::THREAD_PRIORITY_IDLE,
        );
    }
    set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_IDLE.0);
    let mut more = false;
    let mut idle_fast = true;
    loop {
        if !more && !crate::card::SHELLS_LOW.swap(false, std::sync::atomic::Ordering::AcqRel) {
            std::thread::park();
            idle_fast = !crate::card::premake_reserved_active();
            continue;
        }
        if more && !idle_fast {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        more = false;
        let batch_cap = if idle_fast && !crate::card::premake_reserved_active() {
            crate::card::PREWARM_BATCH_IDLE
        } else {
            crate::card::PREWARM_BATCH
        };
        let r = std::panic::catch_unwind(|| {
            let plan = {
                let mut g = wire_lock!(bg);
                live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| {
                    c.plan_shell_prewarm(batch_cap)
                        .map(|p| (p, c.urgent_gate()))
                })
            };
            let Some(((dev, items, mut has_more), gate)) = plan else { return (false, true) };
            let t0 = std::time::Instant::now();
            let mut made = Vec::with_capacity(batch_cap);
            let mut failed = Vec::new();
            let mut backed_off = false;
            'outer: for (k, desc, count) in items {
                for _ in 0..count {
                    let mut waited = 0u32;
                    while gate.is_active() || crate::card::premake_reserved_active() {
                        crate::card::note_prewarm_backoff();
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        waited += 1;
                        if waited >= 8 {
                            // WDDM lock is actively contended by a streaming/world-load burst:
                            // deposit anything minted so far and pause briefly before retrying.
                            backed_off = true;
                            has_more = true;
                            break 'outer;
                        }
                    }
                    match crate::card::make_reserved(&dev, &desc) {
                        Ok(res) => made.push((k, res)),
                        Err(_) => {
                            failed.push(k);
                            break;
                        }
                    }
                }
            }
            host::meter::count("stream: microseconds pre-warming reserved shells (background thread, off wire lock)", t0.elapsed().as_micros() as u64, false);
            if !made.is_empty() || !failed.is_empty() {
                let mut g = wire_lock!(bg);
                if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
                    c.add_prewarmed_shells(made, failed);
                }
            }
            if backed_off {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let next_idle = !backed_off && !gate.is_active() && !crate::card::premake_reserved_active();
            (has_more, next_idle)
        });
        match r {
            Ok((has_more, next_idle)) => {
                more = has_more;
                idle_fast = next_idle;
            }
            Err(_) => {
                idle_fast = false;
                FLUSHER_PANICKED.hit();
                host::log!("stream: the prewarmer's step panicked (it goes on)");
            }
        }
    }
}

pub fn start() {
    START.call_once(|| {
        std::thread::Builder::new().name("stream flusher".into()).spawn(flusher).expect("the flusher thread");
        std::thread::Builder::new().name("stream maintainer".into()).spawn(maintainer).expect("the maintainer thread");
        let prewarm = std::thread::Builder::new().name("stream prewarmer".into()).spawn(prewarmer).expect("the prewarmer thread");
        crate::card::register_prewarm_thread(prewarm.thread().clone());
        mem::residency::on_over_budget("stream: wholly free card heaps", give);
        mem::on_pool_batch(on_pool_batch);
        gfx::on_page_batch(on_page_batch);
        mem::on_homes_changed(on_homes_changed);
        gfx::on_console_size(console_size);
        gfx::on_processor_textures(texture_mapped, mapped_frame);
        gfx::on_texture_read_back(crate::readback::texture_read);
        gfx::on_texture_write_back(crate::readback::texture_unmapped);
        // gfx's stall and removal reports name the copy queue's state; its bound-views log names
        // what stream filled behind each view (lane C).
        gfx::add_report(crate::card::copy_queue_report);
        gfx::set_fill_reporter(crate::card::fill_report);
        // The texture ledger with the run's other files: at exit, a stop, a crash, a stall.
        host::on_closing(crate::card::quiesce_on_close);
        host::on_write(crate::ledger::write);
        host::on_write(write_holds);
        host::on_write(crate::submit::write_utm_summary);
        host::on_write(write_reserved_shells);
        // Every DirectStorage request not finished, by queue (the game's load watchdog, X-695).
        host::on_write(crate::dstorage::write_pending);
        // At the game's load watchdog trap: its stalled entries walked to their records (X-697).
        host::on_trap(crate::watchdog::at_trap);
    });
}

/// The live card's `Known` descriptions.
static KNOWN: std::sync::RwLock<Option<crate::card::Known>> = std::sync::RwLock::new(None);
static KNOWN_USES: host::Counter = host::Counter::new("stream: texture uses answered without the wire lock (a description already answered 'there', the texture unchanged)");
/// On unless `VICTORY_KNOWN_TEXTURES=0` (every texture use takes the wire lock, as before).
fn known_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_KNOWN_TEXTURES").as_deref() != Ok("0"))
}

static KNOWN_BUFFER_USES: host::Counter = host::Counter::new("stream: buffer uses answered without the wire lock (every window tile already has card memory)");
static BUFFER_WINDOW_SLOW: host::Counter = host::Counter::new("stream: buffer uses routed through the window buffer without a range entry");
/// On unless `VICTORY_KNOWN_BUFFERS=0` (every buffer use takes the wire lock, as before).
fn known_buffers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_KNOWN_BUFFERS").as_deref() != Ok("0"))
}

static FILLED_AT_BIND: host::Counter = host::Counter::new("stream: window tiles given card memory at a bind (the bytes the game's memory holds where a buffer bind reads)");
static NOT_FILLED_AT_BIND: host::Counter = host::Counter::new("stream: window tiles a bind asked for that are not in the GPU view or hold no page (left with no card memory)");

/// Called outside `mem`'s locks whenever homes change in `[va, va + len)`: drop any cached
/// `Known` texture descriptions in that range so a texture whose home was cleared or overwritten
/// re-registers on its next view (never taking `wire_lock!()`).
fn on_homes_changed(va: usize, len: usize) {
    if let Some(k) = KNOWN.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        k.forget_range(va as u64, (va.saturating_add(len)) as u64);
    }
}

/// gfx's `before_submits`: the window tiles binds found without card memory since the last
/// submission get their pages' bytes (pool.rs `window_fill`), then every window copy queued
/// before now is recorded (card.rs `settle_window_copies`), and any open copy batch is flushed
/// at once so the game's submission does not wait for the background flusher to submit it.
fn before_submits() {
    let wanted = crate::card::take_wanted();
    if !wanted.is_empty() {
        let mut work = {
            let mut g = wire_lock!();
            let fill_on = crate::card::fill_at_bind();
            let need = if fill_on {
                live(&mut g)
                    .and_then(|l| l.card.as_ref().map(|c| l.pool.window_fill_need(&wanted, c)))
                    .unwrap_or(0)
            } else {
                0
            };
            if need > 0 {
                g = window_tiles_ahead(g, need);
            }
            if let Some(l) = live(&mut g) {
                if let Some(c) = l.card.as_mut() {
                    let mut any_zeroed = false;
                    for va in wanted {
                        if fill_on && l.pool.window_fill(va, c) {
                            crate::card::settle_ask();
                            FILLED_AT_BIND.hit();
                        } else {
                            if fill_on {
                                NOT_FILLED_AT_BIND.hit();
                            }
                            if c.ensure_window_zeroed(va) {
                                any_zeroed = true;
                            }
                        }
                    }
                    if any_zeroed {
                        c.fence_tiles();
                    }
                }
                report(l)
            } else {
                PendingWork::empty()
            }
        };
        work.page_priority = true;
        // Inline small `WANTED` bursts (<= 32 tiles) directly on the render-submit thread:
        // staging + memcpy run off `wire_lock`, then `finish_page` + proactive `flush_sync()`
        // execute in one lock take without a worker thread wakeup or `SETTLE_CV` wait.
        if work.page_queue.len() <= 32 && !work.page_queue.is_empty() {
            if let Some(ctx) = work.page_ctx.take() {
                let pages = std::mem::take(&mut work.page_queue);
                convert_pages(ctx, pages, true);
            }
        }
        work.dispatch();
    }
    crate::card::settle_window_copies();
    if crate::card::BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire) || tex_submit_flush_due() {
        flush_open_for_submit();
    }
    crate::card::check_settled_at_submit();
}

fn texture_diag(va: u64) -> Option<String> {
    let g = wire_lock!();
    g.as_ref()?.card.as_ref()?.texture_diag(va)
}

/// Live `q_tex` backpressure pacer (read by `convert_batch` workers outside `wire_lock`).
static LIVE_TEX_PACER: Mutex<Option<std::sync::Arc<crate::card::TexPacer>>> = Mutex::new(None);

/// Off-lock single-flight initialization of `D3dCard` + 55-part streaming window buffer so the
/// ~100 ms `CreateCommandQueue`/`CreateReservedResource` startup burst never holds `wire_lock` or
/// stalls concurrent frame-2 game threads.
static CARD_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CARD_INITIALIZING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CARD_INIT: Mutex<()> = Mutex::new(());

fn ensure_card_ready() {
    use std::sync::atomic::Ordering::{Acquire, Release};
    if CARD_READY.load(Acquire) || CARD_INITIALIZING.load(Acquire) {
        return;
    }
    let (Some(w), Some(dev)) = (mem::pool_windows(), gfx::device()) else {
        return;
    };
    let Ok(_init) = CARD_INIT.try_lock() else {
        return;
    };
    if CARD_READY.load(Acquire) {
        return;
    }
    CARD_INITIALIZING.store(true, Release);
    let built = match D3dCard::new(dev, gfx::wait_before_next_submits) {
        Ok(mut c) => {
            if crate::card::window_on() {
                if let Err(e) = c.make_window(w.gpu as u64, w.window as u64) {
                    host::log!("stream: the window buffer refused: {e}");
                    host::stop!("stream: the streaming window's card buffer could not be made (VICTORY_WINDOW_BUFFER=0 keeps a copy per range)", ());
                }
            }
            Some(c)
        }
        Err(e) => {
            host::log!("stream: the card's copy queue refused: {e}");
            None
        }
    };
    let mut early_work = Vec::new();
    if let Some(mut c) = built {
        let mut g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            init_pool_locked(&mut g, w);
        }
        if let Some(l) = g.as_mut() {
            if l.card.is_none() {
                l.pool.refill(&at, &mut c);
                *KNOWN.write().unwrap_or_else(|e| e.into_inner()) = Some(c.known());
                *LIVE_TEX_PACER.lock().unwrap_or_else(|e| e.into_inner()) = c.tex_pacer();
                l.card = Some(c);
                for (va, d, min_mip) in std::mem::take(&mut l.early) {
                    early_work.push(describe_texture(l, va, d, min_mip, None));
                }
                if let Some(c) = l.card.as_mut() {
                    c.flush_hold_marks();
                }
            }
        }
        CARD_READY.store(true, Release);
    }
    CARD_INITIALIZING.store(false, Release);
    drop(_init);
    for work in early_work {
        work.dispatch();
    }
}

fn init_pool_locked(g: &mut Option<Live>, w: mem::PoolWindows) {
    host::log!("stream: pool windows: processor {:#x}, GPU {:#x}, {} GiB each, {} pages", w.cpu, w.gpu, w.window >> 30, w.pages);
    gfx::on_gpu_use(w.gpu as u64, (w.gpu + w.window) as u64, on_gpu_use);
    gfx::before_submits(before_submits);
    gfx::set_texture_diag(texture_diag);
    let pool = Pool::new(w.gpu as u64, w.window as u64, w.pages);
    crate::card::set_pool_cpu(w.cpu as u64, w.window as u64, pool.cpu_bits());
    *KNOWN.write().unwrap_or_else(|e| e.into_inner()) = None;
    *g = Some(Live { pool, cpu: w.cpu as u64, gpu: w.gpu as u64, window: w.window as u64, card: None, ids: HashMap::new(), keys: HashMap::new(), early: Vec::new(), next_id: 0 });
}

/// The pool exists from the first event on, when both windows and the pages do.
fn live(g: &mut Option<Live>) -> Option<&mut Live> {
    if g.is_none() {
        let w = mem::pool_windows()?;
        init_pool_locked(g, w);
    }
    let l = g.as_mut()?;
    if let Some(c) = l.card.as_mut() {
        c.settle();
    }
    if l.card.is_none() && !CARD_INITIALIZING.load(std::sync::atomic::Ordering::Acquire) {
        if let Some(dev) = gfx::device() {
            match D3dCard::new(dev, gfx::wait_before_next_submits) {
                Ok(mut c) => {
                    if crate::card::window_on() {
                        if let Err(e) = c.make_window(l.gpu, l.window) {
                            host::log!("stream: the window buffer refused: {e}");
                            // Goes on with a card copy per range, as VICTORY_WINDOW_BUFFER=0.
                            host::stop!("stream: the streaming window's card buffer could not be made (VICTORY_WINDOW_BUFFER=0 keeps a copy per range)", ());
                        }
                    }
                    l.pool.refill(&at, &mut c);
                    *KNOWN.write().unwrap_or_else(|e| e.into_inner()) = Some(c.known());
                    *LIVE_TEX_PACER.lock().unwrap_or_else(|e| e.into_inner()) = c.tex_pacer();
                    l.card = Some(c);
                    CARD_READY.store(true, std::sync::atomic::Ordering::Release);
                    for (va, d, min_mip) in std::mem::take(&mut l.early) {
                        describe_texture(l, va, d, min_mip, None).dispatch();
                    }
                }
                Err(e) => host::log!("stream: the card's copy queue refused: {e}"),
            }
        }
    }
    Some(l)
}

/// Maximum events and total pages processed under a single `wire_lock!()` hold in `on_pool_batch`
/// so scatter/page-map bursts amortize lock overhead ~15x while keeping per-hold time under ~0.5 ms.
const POOL_BATCH_MAX_EVENTS: usize = 16;
const POOL_BATCH_MAX_PAGES: usize = 64;

fn on_pool_batch(events: &[mem::PoolEvent]) {
    let view = |v: mem::PoolView| match v {
        mem::PoolView::Cpu => View::Cpu,
        mem::PoolView::Gpu => View::Gpu,
    };
    let mut i = 0;
    while i < events.len() {
        let start = i;
        let mut pages_in_chunk = 0usize;
        let mut gpu_pages = 0u64;
        while i < events.len() && (i - start) < POOL_BATCH_MAX_EVENTS {
            let p = match &events[i] {
                mem::PoolEvent::Mapped { view: mem::PoolView::Gpu, pages, .. } => {
                    let n = pages.len();
                    if i > start && pages_in_chunk + n > POOL_BATCH_MAX_PAGES {
                        break;
                    }
                    gpu_pages += n as u64;
                    n
                }
                mem::PoolEvent::Mapped { pages, .. } => {
                    let n = pages.len();
                    if i > start && pages_in_chunk + n > POOL_BATCH_MAX_PAGES {
                        break;
                    }
                    n
                }
                mem::PoolEvent::Unmapped { n, .. } => {
                    let n = *n as usize;
                    if i > start && pages_in_chunk + n > POOL_BATCH_MAX_PAGES {
                        break;
                    }
                    n
                }
            };
            pages_in_chunk += p;
            i += 1;
        }
        let chunk = &events[start..i];
        let work = {
            let g = wire_lock!();
            let mut g = if gpu_pages > 0 { window_tiles_ahead(g, gpu_pages) } else { g };
            let Some(l) = live(&mut g) else { return };
            for e in chunk {
                match (e, l.card.as_mut()) {
                    (mem::PoolEvent::Mapped { view: v, tile, pages }, Some(c)) => l.pool.map(*tile, pages, view(*v), &at, c),
                    (mem::PoolEvent::Mapped { view: v, tile, pages }, None) => l.pool.map(*tile, pages, view(*v), &at, &mut NoCard),
                    (mem::PoolEvent::Unmapped { view: v, tile, n }, Some(c)) => l.pool.unmap(*tile, *n, view(*v), c),
                    (mem::PoolEvent::Unmapped { view: v, tile, n }, None) => l.pool.unmap(*tile, *n, view(*v), &mut NoCard),
                }
            }
            report(l)
        };
        work.dispatch();
    }
}

/// The bytes of a GPU-window range are readable at their own address (mem maps the section
/// view there).
fn at(gpu: u64) -> *const u8 {
    gpu as *const u8
}

fn on_gpu_use(u: gfx::GpuUse) {
    match u {
        gfx::GpuUse::Buffer { va, len } => {
            // Fast path when the window buffer is active and every tile in `[va, va + len)`
            // already holds card memory (`Filled::bits`): nothing to fill and no wire lock taken.
            if known_buffers_on() && crate::card::window_range_all_filled(va, len) {
                KNOWN_BUFFER_USES.hit();
                return;
            }
            let work = {
                let mut g = wire_lock!();
                let need = live(&mut g)
                    .and_then(|l| l.card.as_ref().map(|c| l.pool.fill_range_need(va, len, c)))
                    .unwrap_or(0);
                if need > 0 {
                    g = window_tiles_ahead(g, need);
                }
                let Some(l) = live(&mut g) else { return };
                match l.card.as_mut() {
                    Some(c) if c.has_window() => {
                        // When the window buffer answers all buffers, only missing window tiles
                        // need to be filled; inserting buffer ranges into `Pool::ranges`/`by_tile`
                        // would never be forgotten and caused O(B^2) scans and `STALE_SENDS`.
                        BUFFER_WINDOW_SLOW.hit();
                        if l.pool.fill_range(va, len, c) {
                            crate::card::settle_ask();
                        }
                    }
                    Some(c) => {
                        let id = id_of(&mut l.ids, &mut l.keys, &mut l.next_id, (va, len, 0));
                        let filled = l.pool.fill_range(va, len, c);
                        l.pool.describe(id, va, len, &at, c);
                        if filled {
                            crate::card::settle_ask();
                        }
                    }
                    None => {
                        let id = id_of(&mut l.ids, &mut l.keys, &mut l.next_id, (va, len, 0));
                        l.pool.describe(id, va, len, &at, &mut NoCard);
                    }
                }
                let mut w = report(l);
                w.page_priority = true;
                w
            };
            work.dispatch();
        }
        gfx::GpuUse::Texture { va, desc, min_mip } => {
            // A view at address 0 has no texture (unbound on the console too); record it without
            // acquiring `wire_lock`.
            if va == 0 {
                AT_ZERO.hit();
                crate::ledger::made(0, crate::ledger::Route::Unbound, crate::card::desc_tuple(&desc), 0, crate::ledger::Proof::None);
                return;
            }
            // A description the card has already answered "the texture is there" for at `min_mip`
            // or finer, the texture unchanged since: nothing to do, and no lock taken (card.rs `Known`).
            if known_on() && KNOWN.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.has(va, &desc, min_mip)) {
                KNOWN_USES.hit();
                return;
            }
            // The card texture or shared heap a new description needs is made between two takes of
            // the lock, not under it (run 17: this site held the lock 13.8 s, creation inside it).
            let mut pre = {
                let mut g = wire_lock!();
                let Some(l) = live(&mut g) else { return };
                match premake(l, va, &desc, min_mip) {
                    crate::card::Pre::Nothing => return,
                    crate::card::Pre::Here => {
                        let work = describe_texture(l, va, desc, min_mip, None);
                        drop(g);
                        work.dispatch();
                        return;
                    }
                    other => other,
                }
            };
            // After creating a shared heap off-lock (`Pre::Heap`), re-run `premake` so
            // `CreatePlacedResource2` ALSO runs off `wire_lock` via `Pre::Make` instead of inline.
            for attempt in 0..2 {
                match pre {
                    crate::card::Pre::Heap(h) => {
                        let t_mk = std::time::Instant::now();
                        let kind = h.kind();
                        let is_placed = h.is_placed();
                        let _flight = HEAP_MAKING[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
                        // Re-check under single-flight gate: another thread may already have added a heap.
                        let needed = {
                            let mut g = wire_lock!();
                            live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| h.recheck_needed(c))
                        };
                        let heap = match needed {
                            Some((dev, tiles)) => crate::card::PreHeap::make_with(&dev, tiles, is_placed),
                            None => {
                                crate::card::D3dCard::note_heap_race_saved();
                                None
                            }
                        };
                        let made_us = t_mk.elapsed().as_micros() as u64;
                        if heap.is_some() {
                            host::frames::add_tex_make_us(made_us);
                        }
                        let next = {
                            let mut g = wire_lock!();
                            let Some(l) = live(&mut g) else { return };
                            if let (Some((heap_obj, tiles, placed)), Some(c)) = (heap, l.card.as_mut()) {
                                if placed {
                                    c.add_placed_heap(heap_obj, tiles);
                                } else {
                                    c.add_small_heap(heap_obj, tiles);
                                }
                            }
                            if attempt == 0 {
                                match premake(l, va, &desc, min_mip) {
                                    crate::card::Pre::Nothing => {
                                        drop(g);
                                        drop(_flight);
                                        return;
                                    }
                                    crate::card::Pre::Here => {
                                        let work = describe_texture(l, va, desc, min_mip, None);
                                        drop(g);
                                        drop(_flight);
                                        work.dispatch();
                                        return;
                                    }
                                    other => Some(other),
                                }
                            } else {
                                let work = describe_texture(l, va, desc, min_mip, None);
                                drop(g);
                                drop(_flight);
                                work.dispatch();
                                return;
                            }
                        };
                        drop(_flight);
                        pre = next.unwrap();
                    }
                    crate::card::Pre::Make(p) => {
                        let t_mk = std::time::Instant::now();
                        let made = p.make();
                        host::frames::add_tex_make_us(t_mk.elapsed().as_micros() as u64);
                        let work = {
                            let mut g = wire_lock!();
                            let Some(l) = live(&mut g) else { return };
                            describe_texture(l, va, desc, min_mip, made)
                        };
                        work.dispatch();
                        return;
                    }
                    crate::card::Pre::Nothing | crate::card::Pre::Here => return,
                }
            }
        }
    }
}

static AT_ZERO: host::Counter = host::Counter::new("stream: texture views at address 0 (no texture: unbound on the console too; null views)");
static EARLY: host::Counter = host::Counter::new("stream: textures described before the device (described when it comes)");

/// A texture the game describes at `va`: its card texture made and its ranges given to the
/// pool (or, outside the window, made from the game's bytes). Before the device it is kept and
/// described when the card comes (audit B3).
/// What a description at `va` needs (`D3dCard::texture_premake`), for the window's textures only:
/// before the device, at address 0 and outside the window, all of it is done under the lock.
fn premake(l: &mut Live, va: u64, desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, min_mip: u32) -> crate::card::Pre {
    match l.card.as_mut() {
        Some(c) if va != 0 && (l.gpu..l.gpu + l.window).contains(&va) => c.texture_premake_mip(va, desc, min_mip),
        Some(c) if va != 0 => c.texture_written_premake(va, desc),
        _ => crate::card::Pre::Here,
    }
}

fn describe_texture(l: &mut Live, va: u64, desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, min_mip: u32, premade: Option<crate::card::Premade>) -> PendingWork {
    let Some(c) = l.card.as_mut() else {
        EARLY.hit();
        l.early.push((va, desc, min_mip));
        return PendingWork::empty();
    };
    // A view at address 0: no texture (the game makes some before their array is placed); the
    // console's T# reads nothing there either. Counted, in the ledger; gfx's view is null.
    if va == 0 {
        AT_ZERO.hit();
        crate::ledger::made(0, crate::ledger::Route::Unbound, crate::card::desc_tuple(&desc), 0, crate::ledger::Proof::None);
        return PendingWork::empty();
    }
    // Outside the window: a texture the game writes itself (gfx asks for any texture
    // view whose address has no texture home).
    if !(l.gpu..l.gpu + l.window).contains(&va) {
        c.texture_written_with(va, &desc, premade);
        return report(l);
    }
    let (ids, keys, next) = (&mut l.ids, &mut l.keys, &mut l.next_id);
    let t0 = std::time::Instant::now();
    let ranges = c.texture_with_mip(va, &desc, min_mip, &mut |gpu, len| id_of(ids, keys, next, (gpu, len, va)), premade);
    let t1 = std::time::Instant::now();
    // A replaced texture's ranges go before the new ones are described (an id the new
    // texture took again is described afresh).
    forget(l);
    let t2 = std::time::Instant::now();
    let Some(c) = l.card.as_mut() else { return PendingWork::empty() };
    for (gpu, len, id) in ranges {
        l.pool.describe(id, gpu, len, &at, c);
    }
    let t3 = std::time::Instant::now();
    let mut work = report(l);
    work.tex_priority = true;
    let us = |a: std::time::Instant, b: std::time::Instant| (b - a).as_micros() as u64;
    host::meter::count("stream: a texture description under the wire lock, microseconds: the card's texture made and homed", us(t0, t1), false);
    host::meter::count("stream: a texture description under the wire lock, microseconds: replaced ranges forgotten", us(t1, t2), false);
    host::meter::count("stream: a texture description under the wire lock, microseconds: its ranges described to the pool (sends begun)", us(t2, t3), false);
    host::meter::count("stream: a texture description under the wire lock, microseconds: the report (work handed to workers)", us(t3, std::time::Instant::now()), false);
    work
}

static SIZES: host::Counter = host::Counter::new("stream: texture sizes answered in the console layout (the game places textures by them)");

/// The bytes and alignment of a texture in the console layout, for gfx's answer to the
/// game's size questions (GetResourceAllocationInfo): the console's driver answers with this
/// size, and the game places textures by it. None for a texture gfx makes itself (render
/// target, depth, unordered access), a buffer, or a layout not read here (gfx then answers the
/// PC's size). Layout 0 reads as 4KB_S, as at a texture's description (counted there).
pub fn console_size(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1) -> Option<(u64, u64)> {
    if d.Flags.0 & 7 != 0 || d.Dimension.0 < 2 {
        return None;
    }
    let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
    let s = crate::layout::console_size(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count)?;
    SIZES.hit();
    Some(s)
}

/// A batch of queued sends, on a stream worker: paces on `q_tex` GPU headroom outside `wire_lock`
/// and `TASK_GATE`, makes plans under one `wire_lock!(task)` hold, runs all staging allocations
/// and conversions without the lock (reading through mem's own view of the pool's pages), then
/// records all ready jobs on the copy queue under a single `wire_lock!(task)` hold.
pub(crate) fn convert_batch(batch: Vec<(u64, u64, u64, u64)>, priority: bool) {
    if crate::card::tex_pacing_on() {
        let pacer = LIVE_TEX_PACER.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(p) = pacer {
            p.wait_for_headroom_for(priority, flush_tex_task_step);
        }
    }
    let planned: Vec<(crate::card::Plan, Vec<u32>, u64, u64)> = {
        let mut g = wire_lock!(task);
        let mut out = Vec::with_capacity(batch.len());
        for (range, gpu, len, ticket) in batch {
            g = let_game_in(g);
            let Some(l) = live(&mut g) else { return };
            if !l.pool.complete(gpu, len) {
                continue;
            }
            let (Some(pages), Some(c)) = (l.pool.pages_of(gpu, len), l.card.as_mut()) else { continue };
            if let Some(p) = c.plan_no_heap(range, gpu, len, ticket) {
                out.push((p, pages, gpu, len));
            }
        }
        out
    };
    if planned.is_empty() {
        return;
    }
    // The footprints, staging and conversions, all outside the lock.
    let mut ready = Vec::with_capacity(planned.len());
    for (plan, pages, gpu, len) in planned {
        let Some(mut job) = plan.make() else { continue };
        let Some(src) = source(&pages, gpu, len) else {
            host::stub!("stream: a pool page with no view of mem's (send dropped)");
            continue;
        };
        job.fill(&src);
        ready.push(job);
    }
    if !ready.is_empty() {
        // Group multi-mip uploads targeting the same reserved texture consecutively off-lock
        // (preserving arrival order per texture via stable sort) so their `Op::Tiles` coalesce
        // into one `UpdateTileMappings` call before any `q_tex` auto-flush barrier.
        if ready.len() > 2 {
            ready.sort_by_key(|j| j.tex_group_key());
        }
        let mut g = wire_lock!(task);
        for job in ready {
            g = let_game_in(g);
            // Never call CreateHeap(64 MiB) inline under `wire_lock`, and serialize off-lock
            // tile-heap creation through `HEAP_MAKING[Tile]` so concurrent `tex-conv` workers
            // re-check and never spawn duplicate 64 MiB VRAM heaps.
            while live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.tile_heap_needed_for(&job)).is_some() {
                drop(g);
                let _flight = HEAP_MAKING[crate::card::HeapKind::Tile as usize].lock().unwrap_or_else(|e| e.into_inner());
                g = wire_lock!(task);
                let Some((dev, tiles)) = live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.tile_heap_needed_for(&job)) else {
                    crate::card::D3dCard::note_heap_race_saved();
                    drop(_flight);
                    break;
                };
                drop(g);
                let heap = crate::card::make_heap(&dev, tiles, crate::card::TEXTURE_TILES);
                g = wire_lock!(task);
                match (heap, live(&mut g).and_then(|l| l.card.as_mut())) {
                    (Ok(h), Some(c)) => {
                        c.add_heap(h, tiles, false);
                        crate::card::D3dCard::note_finish_heap_offlock();
                    }
                    _ => {
                        drop(_flight);
                        break;
                    }
                }
                drop(_flight);
            }
            if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
                c.finish_with_priority(job, priority);
            }
        }
    }
}

static CONVERT_PAGE_COPY_OVER_1MS: host::Counter = host::Counter::new("stream: convert_pages single-page memcpys over 1 ms (outside the wire lock)");
static STALE_PAGE_PRE_SKIP: host::Counter = host::Counter::new("stream: stale window copies skipped off-lock via atomic tile_gen before staging/memcpy");

/// A batch of queued window copies, on a dedicated urgent worker (or inline for small `WANTED`
/// bursts): stale generations are skipped lock-free via `Filled::tile_gen` before staging/memcpy,
/// all staging allocations and page memcpys run outside `wire_lock`, then the whole batch is
/// validated and recorded under a single `wire_lock!(urgent)` hold (bypassing `TASK_GATE`).
/// Proactively flushes `q_sync` when `priority` is true (bound buffer copies) or the open batch
/// has lingered >= 250 us so GPU copy DMA overlaps CPU command-list recording.
pub(crate) fn convert_pages(ctx: crate::card::PagePlanCtx, batch: Vec<(u32, u64, u32, u64, u64)>, priority: bool) {
    let mut ended = crate::card::CopyBatchEnded::new_with_filled(ctx.filled(), batch.iter().map(|&(tile, _, _, _, _)| tile));
    let mut plan_us = 0u64;
    let mut lookup_us = 0u64;
    let mut copy_us = 0u64;
    let mut ready = Vec::with_capacity(batch.len());
    for (idx, (tile, gen, page, lo, hi)) in batch.into_iter().enumerate() {
        if !ctx.is_tile_gen_current(tile, gen) {
            STALE_PAGE_PRE_SKIP.hit();
            continue;
        }
        let t0 = std::time::Instant::now();
        let Some(mut job) = ctx.plan(tile, gen, lo, hi).make() else {
            plan_us += t0.elapsed().as_micros() as u64;
            continue;
        };
        let t1 = std::time::Instant::now();
        plan_us += (t1 - t0).as_micros() as u64;
        let Some(at) = mem::pool_page_bytes(page) else {
            lookup_us += t1.elapsed().as_micros() as u64;
            host::stub!("stream: a pool page with no view of mem's (window copy dropped)");
            continue;
        };
        let t2 = std::time::Instant::now();
        lookup_us += (t2 - t1).as_micros() as u64;
        // SAFETY: mem's view of the whole 64 KiB page; `hi` is at most the page's end.
        job.fill(unsafe { std::slice::from_raw_parts(at.add(lo as usize), (hi - lo) as usize) });
        let cp = t2.elapsed().as_micros() as u64;
        if cp >= 1000 {
            CONVERT_PAGE_COPY_OVER_1MS.hit();
        }
        copy_us += cp;
        ready.push((idx, job));
    }
    host::meter::count("stream: microseconds in convert_pages Plan::make (outside the wire lock)", plan_us, false);
    host::meter::count("stream: microseconds in convert_pages mem page lookup (outside the wire lock)", lookup_us, false);
    host::meter::count("stream: microseconds in convert_pages memcpy to staging (outside the wire lock)", copy_us, false);
    if !ready.is_empty() {
        let mut g = wire_lock!(urgent);
        if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
            let mut recorded_any = false;
            for (idx, job) in ready {
                if c.finish_page(job) {
                    ended.mark_tile_done(idx);
                    recorded_any = true;
                }
            }
            if recorded_any && (priority || c.sync_open_elapsed_us() >= 250) {
                let _ = c.flush_sync();
            }
        }
    }
}

/// The `len` bytes of a range at GPU address `gpu` over pool pages `pages`, through mem's own
/// view of the section. The pages are in a row in the section most of the time (the game's
/// allocator hands out runs): read in place; else gathered.
fn source(pages: &[u32], gpu: u64, len: u64) -> Option<std::borrow::Cow<'static, [u8]>> {
    let at = pages.iter().map(|&p| mem::pool_page_bytes(p)).collect::<Option<Vec<_>>>()?;
    let (off, len) = ((gpu % TILE) as usize, len as usize);
    if at.windows(2).all(|w| w[1] as usize == w[0] as usize + TILE as usize) {
        // SAFETY: mem's view covers the whole section and stays mapped; the pages are in a row.
        return Some(unsafe { std::slice::from_raw_parts(at[0].add(off), len) }.into());
    }
    Some(gather(&at, off, len).into())
}

fn gather(at: &[*mut u8], off: usize, len: usize) -> Vec<u8> {
    GATHERED.hit();
    let mut v = Vec::with_capacity(len);
    for (k, p) in at.iter().enumerate() {
        let lo = if k == 0 { off } else { 0 };
        let n = (TILE as usize - lo).min(len - v.len());
        // SAFETY: each pointer is a whole page of mem's view.
        v.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(lo), n) });
    }
    v
}

static GATHERED: host::Counter = host::Counter::new("stream: sends whose pages are not in a row in the section (gathered before converting)");

static XG_UNMATCHED: host::Counter = host::Counter::new("xg: copies into an address with no processor-written card texture (written before its view, or another address than the view's)");

/// The XG computer copied linear rows (`pitch` bytes apart, `plane` a plane of a volume) into
/// subresource `sub` of the texture at `base` (its +0x40 copy): a card texture of ours there
/// takes them as they are, with no console layout on the way; converted outside the lock.
/// False when there is none (the console bytes the copy also wrote are converted at its view).
///
/// # Safety
/// `src` holds every row of that level at those pitches, for the length of the call.
pub unsafe fn xg_rows(base: u64, sub: u32, src: *const u8, pitch: usize, plane: usize) -> bool {
    // Textures are keyed by their GPU address: an address in the pool's processor window is the
    // same bytes at the GPU window's offset (two windows, mem 091c61b).
    let (base, plan) = {
        let mut g = wire_lock!();
        let Some(l) = live(&mut g) else { return false };
        let base = if l.cpu != l.gpu && (l.cpu..l.cpu + l.window).contains(&base) { base - l.cpu + l.gpu } else { base };
        let mut plan = l.card.as_mut().and_then(|c| c.plan_rows(base, sub));
        // No texture of ours, but one gfx made itself at the address: plan its footprints under
        // the lock so staging allocation and row copies run off `wire_lock`.
        if plan.is_none() {
            let gfx = mem::home(base).filter(|h| h.offset == 0 && unsafe { h.resource.GetDesc() }.Dimension != windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER);
            if let (Some(c), Some(h)) = (l.card.as_mut(), gfx) {
                plan = c.plan_rows_gfx(base, &h.resource, sub);
            }
        }
        (base, plan)
    };
    let Some(plan) = plan else {
        XG_UNMATCHED.hit();
        crate::card::note_fill(base, crate::card::XG_NO_TEXTURE, 0);
        // The first misses with mem's book of the address (lane B): a home of gfx's, the pool, or
        // nothing yet.
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            host::log!("xg: a copy into {base:#x} subresource {sub} found no texture of stream's: {}", mem::describe(base as usize));
        }
        return false;
    };
    let Some(mut job) = plan.make() else { return true };
    // SAFETY: the caller vouches for `src`.
    unsafe { job.fill_rows(src, pitch, plane) };
    let mut g = wire_lock!();
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        c.finish_rows(job);
    }
    true
}

/// The processor maps the texture at game address `va` (X-478): its console bytes are where the
/// game writes them (the pool's processor window for an address in the GPU window, the game's
/// own move; else the address itself), converted once a frame from now on.
fn texture_mapped(va: u64, res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) {
    if let Err(Conv::Mapped(va, res, d)) = hand(Conv::Mapped(va, res.clone(), *d), true) {
        texture_mapped_now(Caller::Game, va, &res, &d);
    }
}

/// Ensure a 64 KiB texture tile heap exists off `wire_lock` before `plan_wrote` calls
/// `give_memory_on` for a mapped reserved texture at `va`, eliminating inline `CreateHeap` stalls.
fn ensure_tile_heap_for_mapped(mut g: WireGuard, caller: Caller, va: u64) -> WireGuard {
    while live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.tile_heap_needed_for_mapped(va)).is_some() {
        drop(g);
        let _flight = HEAP_MAKING[crate::card::HeapKind::Tile as usize].lock().unwrap_or_else(|e| e.into_inner());
        g = wire_lock!(caller);
        let Some((dev, tiles)) = live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.tile_heap_needed_for_mapped(va)) else {
            crate::card::D3dCard::note_heap_race_saved();
            drop(_flight);
            break;
        };
        drop(g);
        let heap = crate::card::make_heap(&dev, tiles, crate::card::TEXTURE_TILES);
        g = wire_lock!(caller);
        match (heap, live(&mut g).and_then(|l| l.card.as_mut())) {
            (Ok(h), Some(c)) => {
                c.add_heap(h, tiles, false);
                crate::card::D3dCard::note_finish_heap_offlock();
            }
            _ => {
                drop(_flight);
                break;
            }
        }
        drop(_flight);
    }
    g
}

fn texture_mapped_now(caller: Caller, va: u64, res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) {
    let g = wire_lock!(caller);
    let mut g = ensure_tile_heap_for_mapped(g, caller, va);
    let Some(l) = live(&mut g) else {
        host::stub!("stream: a texture mapped before the pool exists (not converted)");
        return;
    };
    let cpu = if (l.gpu..l.gpu + l.window).contains(&va) { va - l.gpu + l.cpu } else { va };
    let plan = match l.card.as_mut() {
        Some(c) => c.plan_texture_mapped(va, cpu, res, d),
        None => {
            host::stub!("stream: a texture mapped with no card (not converted)");
            None
        }
    };
    drop(g);
    fill_and_finish_plans(caller, plan.into_iter().collect(), false);
}

/// Once a frame (gfx, after a present; None: released ones dropped, nothing converted) and at a
/// texture's unmap (its address: converted).
fn mapped_frame(only: Option<u64>) {
    // An unmap's conversion is gated (the game's next lists read it); once a frame only drops
    // released textures and counts.
    if let Err(Conv::Frame(only)) = hand(Conv::Frame(only), only.is_some()) {
        mapped_frame_now(Caller::Game, only);
    }
}

fn mapped_frame_now(caller: Caller, only: Option<u64>) {
    let plans = {
        let g = wire_lock!(caller);
        let mut g = if let Some(va) = only { ensure_tile_heap_for_mapped(g, caller, va) } else { g };
        let t = std::time::Instant::now();
        let l = live(&mut g);
        host::meter::count("stream: microseconds entering the pool at an unmap (settle; under the wire lock)", t.elapsed().as_micros() as u64, false);
        let t = std::time::Instant::now();
        let plans = match l.and_then(|l| l.card.as_mut()) {
            Some(c) => c.plan_mapped_frame(only, &crate::bink::is_plane),
            None => return,
        };
        if only.is_some() {
            host::meter::count("stream: microseconds beginning unmap conversions (under the wire lock)", t.elapsed().as_micros() as u64, false);
        }
        plans
    };
    fill_and_finish_plans(caller, plans, only.is_some());
}

static NOT_READABLE: host::Counter = host::Counter::new("stream: processor-written textures whose bytes were not all readable when converted (not converted; checked outside the wire lock)");

/// Whole-texture conversion plans begun under `wire_lock`: readability check, staging allocation
/// (`plan.make()`), and console->linear conversion all run outside `wire_lock`, then filled jobs
/// are recorded on `q_sync` under a brief `wire_lock` hold.
fn fill_and_finish_plans(caller: Caller, plans: Vec<crate::card::WholePlan>, at_unmap: bool) {
    if plans.is_empty() {
        return;
    }
    let mut gone = Vec::new();
    let filled: Vec<Job> = plans
        .into_iter()
        .filter_map(|plan| {
            let (at, len) = (plan.cpu, plan.cpu_len);
            if !crate::card::readable(at, len as u64) {
                NOT_READABLE.hit();
                host::log!("stream: a texture the processor wrote: its {len} bytes are not all readable at {at:#x} (not converted)");
                host::stub!("stream: a processor-written texture whose bytes are not all readable (not converted)");
                if at_unmap {
                    gone.push(at);
                }
                return None;
            }
            let (mut j, at, len) = plan.make()?;
            // SAFETY: readable just now; the game's own bytes. Bulk-stage write-combined ranges
            // with AVX2 MOVNTDQA so scattered detile reads hit L1/L2 cache instead of PCIe.
            let staged = unsafe { crate::readback::stage_wc_bytes(at as usize, len) };
            let src = match staged.as_deref() {
                Some(buf) => buf,
                None => unsafe { std::slice::from_raw_parts(at as *const u8, len) },
            };
            j.fill(src);
            Some(j)
        })
        .collect();
    if gone.is_empty() && filled.is_empty() {
        return;
    }
    let mut g = wire_lock!(caller);
    if let Some(c) = live(&mut g).and_then(|l| l.card.as_mut()) {
        for at in gone {
            c.not_readable(at);
        }
        for j in filled {
            c.finish_whole(j);
        }
    }
}

/// Bink decoded a frame into the planes at processor addresses `planes`: their textures are
/// converted, with staging allocation and conversion both running outside `wire_lock`.
pub fn bink_decoded(planes: &[u64]) {
    if let Err(Conv::Planes(planes)) = hand(Conv::Planes(planes.to_vec()), true) {
        bink_decoded_now(Caller::Game, &planes);
    }
}

fn bink_decoded_now(caller: Caller, planes: &[u64]) {
    let plans = {
        let mut g = wire_lock!(caller);
        match live(&mut g).and_then(|l| l.card.as_mut()) {
            Some(c) => c.plan_planes(planes),
            None => return,
        }
    };
    fill_and_finish_plans(caller, plans, false);
}

/// A DirectStorage completion wrote `len` bytes at `va`.
/// The wire lock held by a test until the box is dropped.
#[cfg(test)]
pub(crate) fn hold_wire() -> Box<dyn std::any::Any> {
    Box::new(wire_lock!())
}

static WINDOW_AHEAD: host::Counter = host::Counter::new("stream: window tile heaps made ahead of an arrival or map, without the wire lock");

/// After taking the lock for an arrival or a map that may give up to `n` window tiles card
/// memory: if fewer are free, the lock is let go while a heap is made (CreateHeap of 64 MiB takes
/// milliseconds) and taken again to add it, so the take makes no window heap inline under the
/// lock (run 19: 44 heaps made inline). Only when short; the guard is handed back.
fn window_tiles_ahead(mut g: WireGuard, n: u64) -> WireGuard {
    let caller = g.caller;
    if live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.window_heap_wanted(n)).is_none() {
        return g;
    }
    drop(g);
    let _flight = HEAP_MAKING[crate::card::HeapKind::Window as usize].lock().unwrap_or_else(|e| e.into_inner());
    let mut g = wire_lock!(caller);
    let Some((dev, tiles)) = live(&mut g).and_then(|l| l.card.as_ref()).and_then(|c| c.window_heap_wanted(n)) else {
        crate::card::D3dCard::note_heap_race_saved();
        drop(_flight);
        return g;
    };
    drop(g);
    let heap = crate::card::make_heap(&dev, tiles, crate::card::WINDOW_HEAP);
    let mut g = wire_lock!(caller);
    if let (Ok(h), Some(c)) = (heap, live(&mut g).and_then(|l| l.card.as_mut())) {
        WINDOW_AHEAD.hit();
        c.add_heap(h, tiles, true);
    }
    drop(_flight);
    g
}

/// One completed DirectStorage arrival ready to notify `wire` in a mini-batch (`arrived_batch`).
pub enum Arrived {
    At { va: u64, len: u64 },
    Pages { idx: Vec<u32>, off: u64, len: u64 },
}

/// Apply a mini-batch of completed DirectStorage arrivals under a single `wire_lock!(bg)` hold
/// and dispatch the resulting window-copy and texture-send queues once.
pub fn arrived_batch(items: &[Arrived]) {
    if items.is_empty() {
        return;
    }
    let w = mem::pool_windows();
    let inside_any = |va: u64| {
        w.is_some_and(|w| {
            let win = w.window as u64;
            (va >= w.cpu as u64 && va < w.cpu as u64 + win) || (va >= w.gpu as u64 && va < w.gpu as u64 + win)
        })
    };
    let mut need = 0u64;
    let mut any_live = false;
    for item in items {
        match item {
            Arrived::At { va, len } => {
                if inside_any(*va) {
                    any_live = true;
                    need += *len / crate::pool::TILE + 2;
                } else {
                    ARRIVED_OUTSIDE.add(*len);
                }
            }
            Arrived::Pages { idx, .. } => {
                if !idx.is_empty() {
                    any_live = true;
                    need += idx.len() as u64;
                }
            }
        }
    }
    if !any_live {
        return;
    }
    let mut g = wire_lock!(bg);
    let mut rem_need = need;
    if rem_need > 0 {
        g = window_tiles_ahead(g, rem_need);
    }
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 && game_waiting() {
            let work = live(&mut g).map(report);
            drop(g);
            if let Some(w) = work {
                w.dispatch();
            }
            LET_GAME_IN_BG.hit();
            g = wire_lock!(bg);
            if rem_need > 0 {
                g = window_tiles_ahead(g, rem_need);
            }
        }
        let Some(l) = live(&mut g) else { return };
        match item {
            Arrived::At { va, len } => {
                let base = if *va >= l.cpu && *va < l.cpu + l.window {
                    l.cpu
                } else if *va >= l.gpu && *va < l.gpu + l.window {
                    l.gpu
                } else {
                    continue;
                };
                let tiles = ((*va + *len).div_ceil(crate::pool::TILE)).saturating_sub(*va / crate::pool::TILE);
                rem_need = rem_need.saturating_sub(tiles);
                match l.card.as_mut() {
                    Some(c) => l.pool.arrived_span(*va - base, *len, &at, c),
                    None => l.pool.arrived_span(*va - base, *len, &at, &mut NoCard),
                }
            }
            Arrived::Pages { idx, off, len } => {
                if idx.is_empty() {
                    continue;
                }
                rem_need = rem_need.saturating_sub(idx.len() as u64);
                match l.card.as_mut() {
                    Some(c) => l.pool.arrived(idx, *off, *len, &at, c),
                    None => l.pool.arrived(idx, *off, *len, &at, &mut NoCard),
                }
            }
        }
    }
    let work = live(&mut g).map(report);
    drop(g);
    if let Some(w) = work {
        w.dispatch();
    }
}

pub fn arrived_at(va: u64, len: u64) {
    arrived_batch(&[Arrived::At { va, len }]);
}

/// A DirectStorage completion wrote `len` bytes into pages, by the game's page numbers, from
/// byte `off` of the first.
pub fn arrived_pages(pages: &[u64], off: u64, len: u64) {
    let idx: Vec<u32> = pages.iter().filter_map(|&p| mem::pool_page(p)).collect();
    arrived_batch(&[Arrived::Pages { idx, off, len }]);
}

// --- The converter: what the game's threads ask (a map, an unmap, a Bink decode, present's
// once-a-frame pass) is handed to one thread of stream's, so no game thread takes the wire lock
// for it. A conversion the game's next lists read takes a ticket: every queue running the game's
// lists waits for the gate fence to reach it (gfx's waits before submits), and the converter
// signals the gate on the copy queue after the conversion's copies, in ticket order, whether the
// conversion copied anything or not. A PC game's texture upload: the call returns at once and
// the card waits on the upload's fence. `VICTORY_STREAM_CONVERTER=0` converts on the calling
// thread, as before.

enum Conv {
    Mapped(u64, windows::Win32::Graphics::Direct3D12::ID3D12Resource, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC),
    Frame(Option<u64>),
    Planes(Vec<u64>),
    /// A conversion that takes `ms` (tests of the converters' order and time), keyed `k`.
    #[cfg(test)]
    Sleep(u64, u64),
}
// SAFETY: Direct3D 12 resources may be used from any thread.
unsafe impl Send for Conv {}

/// The gate fence (signalled on the copy queue by the card submitter).
struct Gate(windows::Win32::Graphics::Direct3D12::ID3D12Fence);
// SAFETY: Direct3D 12 fences may be used from any thread.
unsafe impl Send for Gate {}
unsafe impl Sync for Gate {}

/// The queue and the last ticket given.
/// (queued, last ticket, the keys of the conversions running: one texture's in order).
#[allow(clippy::type_complexity)]
static CONV: Mutex<(std::collections::VecDeque<(Conv, u64, std::time::Instant)>, u64, Vec<u64>)> = Mutex::new((std::collections::VecDeque::new(), 0, Vec::new()));
/// The converters' items now: (kind, ticket, since).
static CONV_NOW: Mutex<Vec<(&'static str, u64, std::time::Instant)>> = Mutex::new(Vec::new());
/// Tickets finished above the last passed (they pass once every earlier one has).
static FINISHED: Mutex<(u64, std::collections::BTreeSet<u64>)> = Mutex::new((0, std::collections::BTreeSet::new()));
/// Converter threads: conversions of different textures run at once (ea1: one thread at 16 ms
/// an unmap left 74 queued and the game's submits waiting up to 0.9 s).
const CONVERTERS: usize = 4;

/// What orders a conversion: those of one texture run one at a time, in the order handed.
fn key(c: &Conv) -> u64 {
    match c {
        Conv::Mapped(va, ..) => *va,
        Conv::Frame(Some(va)) => *va,
        Conv::Frame(None) => 1,
        Conv::Planes(p) => p.first().copied().unwrap_or(2),
        #[cfg(test)]
        Conv::Sleep(k, _) => *k,
    }
}
static PASSED_TO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CONV_READY: std::sync::Condvar = std::sync::Condvar::new();
static GATE: std::sync::OnceLock<Gate> = std::sync::OnceLock::new();
static CONVERTER: Once = Once::new();
static HANDED: host::Counter = host::Counter::new("stream: conversions the game's threads handed to the converter (no wire lock on their thread)");
static GATED: host::Counter = host::Counter::new("stream: handed conversions the game's next lists wait for (gate fence tickets)");
static ON_CALLER: host::Counter = host::Counter::new("stream: conversions run on the game's thread (no device yet, or VICTORY_STREAM_CONVERTER=0)");
static CONV_PANICKED: host::Counter = host::Counter::new("stream: handed conversions that panicked (their ticket still passed)");
static GATE_ON_PROCESSOR: host::Counter = host::Counter::new("stream: gate tickets passed on the processor (no copy queue yet)");

fn gate() -> Option<&'static Gate> {
    if let Some(g) = GATE.get() {
        return Some(g);
    }
    let f: windows::Win32::Graphics::Direct3D12::ID3D12Fence = unsafe { gfx::device()?.CreateFence(0, windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE) }.ok()?;
    use windows::core::Interface;
    host::frames::register_copy_fence(f.as_raw() as usize, host::frames::COPY_QUEUE_GATE);
    let _ = GATE.set(Gate(f));
    GATE.get()
}

fn converter_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STREAM_CONVERTER").map_or(true, |v| v != "0"))
}

/// Hands `c` to the converter (`gated`: with a ticket the game's next lists wait for). Err
/// gives it back to be done on the calling thread.
fn hand(c: Conv, gated: bool) -> Result<(), Conv> {
    if !converter_on() {
        ON_CALLER.hit();
        return Err(c);
    }
    let Some(g) = gate() else {
        ON_CALLER.hit();
        return Err(c);
    };
    let t = {
        let mut q = CONV.lock().unwrap_or_else(|e| e.into_inner());
        let t = if gated {
            q.1 += 1;
            q.1
        } else {
            0
        };
        q.0.push_back((c, t, std::time::Instant::now()));
        t
    };
    CONVERTER.call_once(|| {
        for k in 0..CONVERTERS {
            std::thread::Builder::new().name(format!("stream converter {k}")).spawn(converter).expect("a converter thread");
        }
    });
    CONV_READY.notify_all();
    HANDED.hit();
    if t != 0 {
        GATED.hit();
        host::frames::copy_batch_opened(host::frames::COPY_QUEUE_GATE, t, host::frames::qpc());
        gfx::wait_before_next_submits(&g.0, t);
    }
    Ok(())
}

fn converter() {
    set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0);
    loop {
        // The first queued whose texture no other converter is on.
        let (c, t, at, k) = {
            let mut q = CONV.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(i) = q.0.iter().position(|x| !q.2.contains(&key(&x.0))) {
                    let x = q.0.remove(i).unwrap();
                    let k = key(&x.0);
                    q.2.push(k);
                    break (x.0, x.1, x.2, k);
                }
                q = CONV_READY.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let kind = match c {
            Conv::Mapped(..) => "a first map",
            Conv::Frame(Some(_)) => "an unmap",
            Conv::Frame(None) => "the once-a-frame pass",
            Conv::Planes(_) => "a Bink decode",
            #[cfg(test)]
            Conv::Sleep(..) => "a test's sleep",
        };
        let started = std::time::Instant::now();
        CONV_NOW.lock().unwrap_or_else(|e| e.into_inner()).push((kind, t, started));
        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match c {
            Conv::Mapped(va, res, d) => texture_mapped_now(Caller::Bg, va, &res, &d),
            Conv::Frame(only) => mapped_frame_now(Caller::Bg, only),
            Conv::Planes(p) => bink_decoded_now(Caller::Bg, &p),
            #[cfg(test)]
            Conv::Sleep(_, ms) => std::thread::sleep(std::time::Duration::from_millis(ms)),
        }));
        if done.is_err() {
            CONV_PANICKED.hit();
        }
        CONV_NOW.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| !(x.1 == t && x.2 == started));
        {
            let mut q = CONV.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = q.2.iter().position(|&x| x == k) {
                q.2.swap_remove(i);
            }
        }
        CONV_READY.notify_all();
        if t != 0 {
            finished(t);
            host::meter::count("stream: gate ticket microseconds, handed to passed", at.elapsed().as_micros() as u64, false);
        }
    }
}

/// Ticket `t`'s conversion is done: the tickets up to the highest with every earlier one done
/// pass (one signal for them, in order, whichever converter finished first).
fn finished(t: u64) {
    let mut f = FINISHED.lock().unwrap_or_else(|e| e.into_inner());
    f.1.insert(t);
    let mut hi = f.0;
    while f.1.remove(&(hi + 1)) {
        hi += 1;
    }
    if hi > f.0 {
        if std::panic::catch_unwind(|| pass(hi)).is_err() {
            CONV_PANICKED.hit();
            // The gate never left behind: passed on the processor.
            if let Some(g) = GATE.get() {
                let _ = unsafe { g.0.Signal(hi) };
            }
        }
        f.0 = hi;
        PASSED_TO.store(hi, std::sync::atomic::Ordering::Release);
    }
}

/// Ticket `t` passed: signalled on the copy queue after what the conversion submitted there
/// (its batch submitted first).
fn pass(t: u64) {
    let g = GATE.get().expect("a ticket without its gate");
    // Queued for the card submitter after the batch (no queue call under the wire lock; a
    // refused signal is passed on the processor there).
    let queued = {
        let mut w = wire_lock!(bg);
        match live(&mut w).and_then(|l| l.card.as_mut()) {
            Some(c) => {
                let _ = c.flush_sync();
                host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_GATE, t, host::frames::qpc(), host::frames::COPY_CLASS_GATE, 1, 0);
                c.signal_after(&g.0, t);
                true
            }
            None => false,
        }
    };
    if !queued {
        // Nothing was copied for any ticket yet (no card): the gate passes here, never left
        // behind.
        GATE_ON_PROCESSOR.hit();
        let _ = unsafe { g.0.Signal(t) };
    }
}

#[cfg(test)]
mod tests {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Handed conversions pass their tickets in order, whatever they did (here: no pool, so
    /// each does nothing), and the gate reaches the last ticket on the copy queue; the caller
    /// takes no wire lock.
    #[test]
    fn handed_conversions_pass_the_gate_in_order() {
        // Not beside the other test of the wire lock's timing (both hold the one lock).
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D12::*;
        let dev: ID3D12Device = crate::testdev::warp();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let gate = Gate(fence.clone());
        assert!(GATE.set(gate).is_ok(), "the gate is this test's");
        // The lock held here the whole time: a hand must not need it.
        let held = wire_lock!();
        let (handed, gated) = (HANDED.get(), GATED.get());
        for k in 0..5u64 {
            assert!(hand(Conv::Frame(Some(0x1000 * k)), true).is_ok());
        }
        assert!(hand(Conv::Frame(None), false).is_ok());
        assert_eq!((HANDED.get() - handed, GATED.get() - gated), (6, 5));
        drop(held);
        let t = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < 5 {
            assert!(t.elapsed().as_secs() < 20, "the gate reached {}", unsafe { fence.GetCompletedValue() });
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(unsafe { fence.GetCompletedValue() }, 5, "the last ticket, in order");
        assert_eq!(CONV.lock().unwrap().1, 5);
        // ea1's backlog in small: 24 gated conversions of 10 ms each, of different textures,
        // pass in order; with the converters together the last passes in about a quarter of
        // the 240 ms one converter takes.
        let first = CONV.lock().unwrap().1;
        let t = std::time::Instant::now();
        for k in 0..24u64 {
            assert!(hand(Conv::Sleep(0x10_0000 + k, 10), true).is_ok());
        }
        while unsafe { fence.GetCompletedValue() } < first + 24 {
            assert!(t.elapsed().as_secs() < 20);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let took = t.elapsed().as_millis();
        eprintln!("24 conversions of 10 ms: the last ticket passed after {took} ms ({CONVERTERS} converters; one would take 240 ms)");
        assert!(took < 160, "{took} ms");
        // One texture's conversions stay in order and one at a time.
        let t = std::time::Instant::now();
        for _ in 0..4 {
            assert!(hand(Conv::Sleep(0x20_0000, 10), true).is_ok());
        }
        while unsafe { fence.GetCompletedValue() } < first + 28 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(t.elapsed().as_millis() >= 40, "one texture's four ran one at a time");
        // The game thread's cost of a gated hand (queue, ticket, gfx's wait list: none here).
        let n = 2000u64;
        let t = std::time::Instant::now();
        for k in 0..n {
            assert!(hand(Conv::Frame(Some(k)), true).is_ok());
        }
        let per = t.elapsed().as_nanos() as f64 / n as f64 / 1000.0;
        eprintln!("a gated hand: {per:.2} us on the calling thread");
        assert!(per < 50.0, "{per} us a hand");
    }

    /// A conversion task's batch of jobs under the lock lets a game thread in between two jobs
    /// (`let_game_in`): a game thread that came to the lock during the first job has it before
    /// the batch's later jobs, and the task goes on with the lock after it.
    #[test]
    fn a_batch_lets_a_waiting_game_thread_in_between_its_jobs() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        const JOBS: u32 = 64;
        static DONE: AtomicU32 = AtomicU32::new(0);
        // 1: the task holds the lock; 2: the test's game take has had it.
        static STEP: AtomicU32 = AtomicU32::new(0);
        DONE.store(0, SeqCst);
        STEP.store(0, SeqCst);
        let let_in = LET_GAME_IN.get();
        let task = std::thread::spawn(|| {
            let mut g = wire_lock!(task);
            STEP.store(1, SeqCst);
            for _ in 0..JOBS {
                g = let_game_in(g);
                // Until the test's take has had the lock, a job lasts until a game thread is
                // blocked on the lock (the test's, or another test's beside it: either is let in
                // before the next job), at most 5 s.
                let t = std::time::Instant::now();
                while STEP.load(SeqCst) != 2 && GAME_WAITING.load(SeqCst) == 0 && t.elapsed().as_secs() < 5 {
                    std::hint::spin_loop();
                }
                DONE.fetch_add(1, SeqCst);
            }
            drop(g);
        });
        while STEP.load(SeqCst) == 0 {
            std::thread::yield_now();
        }
        let g = wire_lock!();
        let done_when_in = DONE.load(SeqCst);
        STEP.store(2, SeqCst);
        drop(g);
        task.join().unwrap();
        assert_eq!(DONE.load(SeqCst), JOBS, "the task finished its batch");
        assert!(LET_GAME_IN.get() > let_in, "the batch gave up the lock between jobs");
        assert!(done_when_in < JOBS, "the game thread had the lock after {done_when_in} of {JOBS} jobs, not after the batch");
    }

    /// Eight below-normal threads taking the lock for 200 us each, back to back (the stream
    /// workers); a normal thread's takes wait about one hold with the step-aside, and longer
    /// without it. A wall-clock measurement of the step-aside, which is off (gate5u): run by
    /// name on a quiet machine (`--ignored`); beside the suite its worst wait is the machine's.
    #[test]
    #[ignore]
    fn a_normal_thread_takes_the_lock_ahead_of_the_workers() {
        // Not beside the other test of the wire lock's timing (both hold the one lock).
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let workers: Vec<_> = (0..8)
            .map(|k| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) }.unwrap();
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let _g = if k % 2 == 0 { wire_lock!(bg) } else { wire_lock!(task) };
                        let t = std::time::Instant::now();
                        while t.elapsed() < std::time::Duration::from_micros(200) {}
                    }
                })
            })
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let measure = || {
            let mut worst = 0u128;
            let mut sum = 0u128;
            for _ in 0..20 {
                let t = std::time::Instant::now();
                drop(wire_lock!());
                let w = t.elapsed().as_micros();
                sum += w;
                worst = worst.max(w);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            (sum / 20, worst)
        };
        PRIORITY_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let before = measure();
        PRIORITY_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        let after = measure();
        PRIORITY_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for w in workers {
            w.join().unwrap();
        }
        eprintln!("a normal thread's wait for the lock behind 8 workers: {} us mean, {} us worst without the step-aside; {} us mean, {} us worst with it", before.0, before.1, after.0, after.1);
        assert!(after.0 <= before.0, "{after:?} against {before:?}");
        assert!(after.1 < 5_000, "worst {} us", after.1);
    }

    /// `on_pool_batch` applies mixed Cpu/Gpu Mapped and Unmapped events in exact order across
    /// `POOL_BATCH_MAX_EVENTS` / `POOL_BATCH_MAX_PAGES` boundaries in far fewer `wire_lock!()` takes than one per event.
    #[test]
    fn pool_event_batch_applies_all_events_in_one_lock_pass() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = pool_up();
        let (s0, g0) = {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            (l.pool.system_pages, l.pool.graphics_pages)
        };
        // Build > POOL_BATCH_MAX_EVENTS events touching tiles 100..103 repeatedly, ending with tile 100
        // system-only (page 0) and tile 101 in both Cpu+Gpu (page 1), then clean up.
        let mut batch = Vec::with_capacity(POOL_BATCH_MAX_EVENTS * 2 + 8);
        for _ in 0..POOL_BATCH_MAX_EVENTS {
            batch.push(mem::PoolEvent::Mapped { view: mem::PoolView::Cpu, tile: 100, pages: vec![0] });
            batch.push(mem::PoolEvent::Unmapped { view: mem::PoolView::Cpu, tile: 100, n: 1 });
        }
        batch.push(mem::PoolEvent::Mapped { view: mem::PoolView::Cpu, tile: 100, pages: vec![0] });
        batch.push(mem::PoolEvent::Mapped { view: mem::PoolView::Cpu, tile: 101, pages: vec![1] });
        batch.push(mem::PoolEvent::Mapped { view: mem::PoolView::Gpu, tile: 101, pages: vec![1] });
        on_pool_batch(&batch);
        {
            let g = wire_lock!();
            let l = g.as_ref().unwrap();
            assert_eq!((l.pool.system_pages, l.pool.graphics_pages), (s0 + 1, g0 + 1));
        }
        on_pool_batch(&[
            mem::PoolEvent::Unmapped { view: mem::PoolView::Gpu, tile: 101, n: 1 },
            mem::PoolEvent::Unmapped { view: mem::PoolView::Cpu, tile: 101, n: 1 },
            mem::PoolEvent::Unmapped { view: mem::PoolView::Cpu, tile: 100, n: 1 },
        ]);
        {
            let g = wire_lock!();
            let l = g.as_ref().unwrap();
            assert_eq!((l.pool.system_pages, l.pool.graphics_pages), (s0, g0));
        }
    }

    /// A wait of over 2 s for the wire lock is logged with the holder's site; the waiter then
    /// gets the lock when the holder lets go.
    #[test]
    fn a_long_wait_for_the_wire_lock_names_its_holder() {
        let before = LONG_WAITS.get();
        let held = wire_lock!();
        let t = std::thread::spawn(|| {
            let _g = wire_lock!();
        });
        std::thread::sleep(std::time::Duration::from_millis(2700));
        assert_eq!(holder_snapshot().and_then(|(s, ..)| s.split(':').next()), Some(file!()), "the holder's site is recorded");
        assert!(WAITING.load(std::sync::atomic::Ordering::Relaxed) >= 1, "the waiter blocks");
        drop(held);
        t.join().unwrap();
        assert!(LONG_WAITS.get() > before, "the long wait was counted");
    }

    use super::*;
    use std::ffi::c_void;

    fn export(name: &str) -> *const c_void {
        mem::exports().iter().find(|e| e.name == name).unwrap_or_else(|| panic!("mem has no {name}")).addr
    }

    /// The whole chain on the processor, through mem's own answers to the game's calls: the
    /// pair and the pool's pages (the classes the game declares), a scatter map into the
    /// processor window and a map into the GPU window, a DirectStorage completion by page list,
    /// then a buffer bound there: the pool counts the pages, the bytes land in the game's
    /// pages, and the described range is sent (to the stand-in card: no device in this test).
    /// The pool's pair of windows and its four pages, through mem's own answers to the game's
    /// calls, once for the process (mem knows one pool): (processor window, GPU window, pages).
    fn pool_up() -> &'static (usize, usize, Vec<u64>) {
        static POOL: std::sync::OnceLock<(usize, usize, Vec<u64>)> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            type Alloc = extern "system" fn(usize, usize, u32, u64, u32) -> usize;
            type Pages = unsafe extern "system" fn(u64, *mut u64, *mut u64) -> i32;
            let (alloc, pages): (Alloc, Pages) = unsafe { (std::mem::transmute(export("XMemVirtualAlloc")), std::mem::transmute(export("XMemAllocatePhysicalPages"))) };
            start();
            // exe: X-74, X-76 (the pair's classes and the pool's page allocation), as mem answers them.
            let window = 1usize << 30;
            let cpu = alloc(0, window, 0x20402000, 0x21, 0x4);
            let gpu = alloc(0, window, 0x20402000, 0x3, 0x801);
            assert!(cpu != 0 && gpu != 0);
            let mut n = 4u64;
            let mut p = vec![0u64; 4];
            assert_eq!(unsafe { pages(0x380, &mut n, p.as_mut_ptr()) }, 1);
            (cpu, gpu, p)
        })
    }

    #[test]
    fn mem_events_page_list_completion_and_a_bind_reach_the_card_step() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        type Scatter = unsafe extern "system" fn(*const u64, usize, *const u64) -> i32;
        let scatter: Scatter = unsafe { std::mem::transmute(export("XMemMapPhysicalPagesScatter")) };
        let (cpu, gpu, p) = pool_up().clone();
        // Pages the other test of the pool left (back to system pages).
        let (s0, g0) = {
            let g = wire_lock!();
            g.as_ref().map_or((0, 0), |l| (l.pool.system_pages, l.pool.graphics_pages))
        };
        let w = mem::pool_windows().expect("mem knows the pool");
        assert_eq!((w.cpu, w.gpu, w.pages), (cpu, gpu, 4));

        // A resource: tile 2 system (processor only), tiles 3-4 graphics (both windows).
        let vas: Vec<u64> = [2u64, 3, 4].iter().map(|t| (cpu + *t as usize * mem::PAGE) as u64).collect();
        assert_eq!(unsafe { scatter(vas.as_ptr(), 3, p[..3].as_ptr()) }, 1);
        assert!(mem::map_pages(gpu + 3 * mem::PAGE, &p[1..3]));
        {
            let g = wire_lock!();
            let l = g.as_ref().expect("the pool came alive at the first event");
            assert_eq!((l.pool.system_pages, l.pool.graphics_pages), (s0 + 1, g0 + 2));
        }

        // A zlib request into pages p[1], p[2] by page list, from 0x100 into the first page.
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 13 >> 3) as u8).collect();
        let mut z = vec![0x78, 0x01];
        for (k, c) in data.chunks(65535).enumerate() {
            z.push(u8::from(k == 1));
            z.extend_from_slice(&(c.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
            z.extend_from_slice(c);
        }
        z.extend_from_slice(&host::inflate::adler32(&data).to_be_bytes());
        let list = [p[1], p[2]];
        let r = crate::dstorage::Request::to_page_list(1 | 1 << 21 | 1 << 22, list.as_ptr() as u64, 0x100, data.len() as u32, z.as_ptr() as u64, z.len() as u32);
        assert_eq!(crate::dstorage::run_now(&r), 0);
        let seen = unsafe { std::slice::from_raw_parts((cpu + 3 * mem::PAGE + 0x100) as *const u8, data.len()) };
        assert!(seen == &data[..], "the bytes are in the game's pages, at the processor window");
        if !mem::gpu_window_virtual_only_active() {
            let at_gpu = unsafe { std::slice::from_raw_parts((gpu + 3 * mem::PAGE + 0x100) as *const u8, data.len()) };
            assert!(at_gpu == &data[..], "and at the GPU window");
        }

        // A bind of that range: arrived and described, so it goes to the card step once.
        let before = NO_CARD.get();
        on_gpu_use(gfx::GpuUse::Buffer { va: (gpu + 3 * mem::PAGE + 0x100) as u64, len: data.len() as u64 });
        on_gpu_use(gfx::GpuUse::Buffer { va: (gpu + 3 * mem::PAGE + 0x100) as u64, len: data.len() as u64 });
        assert_eq!(NO_CARD.get(), before + 1);
        // A worker reads the range through mem's own view of the pages, in a row or gathered.
        let va = (gpu + 3 * mem::PAGE + 0x100) as u64;
        let pages = wire_lock!().as_ref().unwrap().pool.pages_of(va, data.len() as u64).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(source(&pages, va, data.len() as u64).unwrap()[..] == data[..], "the range through mem's view");
        let at: Vec<*mut u8> = pages.iter().map(|&p| mem::page_bytes(mem::pool_page_number(p).unwrap()).unwrap()).collect();
        assert!(gather(&at, 0x100, data.len()) == data, "and gathered page by page");
        // Leaving the GPU window turns the two graphics pages back into system pages.
        mem::unmap_pages(gpu + 3 * mem::PAGE, 2);
        let g = wire_lock!();
        assert_eq!((g.as_ref().unwrap().pool.system_pages, g.as_ref().unwrap().pool.graphics_pages), (s0 + 3, g0));
    }

    /// lanes2's stall, by class: the card's driver blocks inside UpdateTileMappings (a test's
    /// driver on a WARP card in the live wire); a DirectStorage completion that gives a window
    /// tile card memory returns, and the game's thread gets through `on_gpu_use` for a buffer and
    /// a texture, while that call is still blocked. A card call made under the wire lock again
    /// would hold the lock inside the blocked call, or never reach the submitter: either fails.
    #[test]
    fn a_blocked_card_call_leaves_the_wire_lock_free() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (_, gpu, p) = pool_up().clone();
        let dev: ID3D12Device = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        // The driver is let go with no lock held: if a card call is made under the wire lock (the
        // class this test fails on), the thread inside it holds the lock until let go, and a guard
        // that took the lock first would wait for it for good (a hung test binary, not a failure).
        let let_go = card.submitter().tiles_handle();
        {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            card.make_window(l.gpu, l.window).unwrap();
            assert!(l.card.replace(card).is_none(), "no card in the live wire of a test (no device)");
        }
        // However the test ends: the driver lets go, then the card leaves the live wire (the
        // other tests of the wire have none).
        struct Out<F: Fn(bool)>(F);
        impl<F: Fn(bool)> Drop for Out<F> {
            fn drop(&mut self) {
                (self.0)(false);
                let mine = wire_lock!().as_mut().and_then(|l| l.card.take());
                drop(mine);
            }
        }
        let _out = Out(let_go);
        let sub = |f: &dyn Fn(&crate::submit::Submitter)| {
            let g = wire_lock!();
            f(g.as_ref().unwrap().card.as_ref().unwrap().submitter());
        };
        sub(&|s| s.block_tiles(true));
        // Page p[3] enters the GPU view at tile 8 and its bytes arrive: the tile gets card
        // memory (an UpdateTileMappings, blocked in the driver) and the completion returns.
        let tile = gpu + 8 * mem::PAGE;
        let p3 = p[3];
        let copied = crate::card::WINDOW_BYTES.get();
        let (done, seen) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            assert!(mem::map_pages(tile, &[p3]));
            arrived_at(tile as u64, 4096);
            done.send(()).unwrap();
        });
        assert!(seen.recv_timeout(std::time::Duration::from_secs(20)).is_ok(), "the completion stood behind the blocked card call");
        worker.join().unwrap();
        let t = std::time::Instant::now();
        loop {
            let (blocked, queued) = {
                let g = wire_lock!();
                let s = g.as_ref().unwrap().card.as_ref().unwrap().submitter();
                (s.in_blocked_tiles(), s.queued())
            };
            if blocked {
                eprintln!("the submitter is inside the blocked UpdateTileMappings, {queued} calls queued behind it");
                break;
            }
            assert!(t.elapsed().as_secs() < 20, "the tile's mapping never reached the card submitter");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // The game's thread: a buffer's bind and a texture's view in the window.
        let (done, seen) = std::sync::mpsc::channel();
        let game = std::thread::spawn(move || {
            on_gpu_use(gfx::GpuUse::Buffer { va: tile as u64 + 0x100, len: 2048 });
            let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
            on_gpu_use(gfx::GpuUse::Texture { va: (gpu + 12 * mem::PAGE) as u64, desc, min_mip: 0 });
            done.send(()).unwrap();
        });
        assert!(seen.recv_timeout(std::time::Duration::from_secs(20)).is_ok(), "the game's thread stood in on_gpu_use behind the blocked card call");
        game.join().unwrap();
        // A stream worker's copy of the bytes into the tile takes the lock twice and is queued
        // behind the mapping (its order on the queue).
        let t = std::time::Instant::now();
        while crate::card::WINDOW_BYTES.get() < copied + 4096 {
            assert!(t.elapsed().as_secs() < 20, "the worker's copy stood behind the blocked card call");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        sub(&|s| assert!(s.in_blocked_tiles(), "the card call was still blocked when the others got through"));
        // Let go: every call queued is made, in order, and the copy queue comes idle.
        sub(&|s| s.block_tiles(false));
        let t = std::time::Instant::now();
        loop {
            let idle = {
                let mut g = wire_lock!();
                let c = g.as_mut().unwrap().card.as_mut().unwrap();
                let _ = c.flush();
                c.submitter().queued() == 0 && c.idle()
            };
            if idle {
                break;
            }
            assert!(t.elapsed().as_secs() < 30, "the copy queue never came idle after the driver let go");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        mem::unmap_pages(tile, 1);
    }

    /// Round 3i, by class: a stream worker's staging (an upload chunk's create and map in the
    /// driver, a test's hold here) is made without the wire lock. While a worker stands inside it
    /// (a window tile's copy), the game's thread describes a texture and a buffer and returns. Staging made under the wire lock again holds the lock through
    /// the hold, and the game's thread stands behind it: the test fails.
    #[test]
    fn a_texture_described_while_workers_make_their_staging_does_not_wait_for_them() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use std::sync::atomic::Ordering::*;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (_, gpu, p) = pool_up().clone();
        let dev: ID3D12Device = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            card.make_window(l.gpu, l.window).unwrap();
            assert!(l.card.replace(card).is_none(), "no card in the live wire of a test (no device)");
        }
        struct Out;
        impl Drop for Out {
            fn drop(&mut self) {
                crate::card::HOLD_STAGING.store(false, Release);
                let t = std::time::Instant::now();
                while crate::card::AT_HELD_STAGING.load(Acquire) > 0 && t.elapsed().as_secs() < 20 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                drop(wire_lock!().as_mut().and_then(|l| l.card.take()));
            }
        }
        let _out = Out;
        crate::card::HOLD_STAGING.store(true, Release);
        let tile = gpu + 10 * mem::PAGE;
        let copied = crate::card::WINDOW_BYTES.get();
        // Page p[3] enters the GPU view at tile 10 and its bytes arrive: a window copy, a stream
        // task, stands in its staging.
        assert!(mem::map_pages(tile, &[p[3]]));
        arrived_at(tile as u64, 4096);
        let t = std::time::Instant::now();
        while crate::card::AT_HELD_STAGING.load(Acquire) < 1 {
            assert!(t.elapsed().as_secs() < 20, "the window copy never reached its staging");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // The game's thread: a texture's view in the window and another buffer's bind.
        let (done, seen) = std::sync::mpsc::channel();
        let game = std::thread::spawn(move || {
            let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
            let t = std::time::Instant::now();
            on_gpu_use(gfx::GpuUse::Texture { va: (gpu + 14 * mem::PAGE) as u64, desc, min_mip: 0 });
            on_gpu_use(gfx::GpuUse::Buffer { va: (gpu + 15 * mem::PAGE) as u64, len: 4096 });
            done.send(t.elapsed()).unwrap();
        });
        let took = seen.recv_timeout(std::time::Duration::from_secs(20)).expect("the game's thread stood behind the workers' staging");
        game.join().unwrap();
        eprintln!("the game's describes took {} us while a worker stood in its staging", took.as_micros());
        assert!(crate::card::AT_HELD_STAGING.load(Acquire) >= 1, "the worker was still in its staging");
        // Let go: the window copy reaches the card.
        crate::card::HOLD_STAGING.store(false, Release);
        let t = std::time::Instant::now();
        while crate::card::WINDOW_BYTES.get() < copied + 4096 {
            assert!(t.elapsed().as_secs() < 20, "the window copy never finished after the staging let go");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let t = std::time::Instant::now();
        loop {
            let idle = {
                let mut g = wire_lock!();
                let c = g.as_mut().unwrap().card.as_mut().unwrap();
                let _ = c.flush();
                c.submitter().queued() == 0 && c.idle()
            };
            if idle {
                break;
            }
            assert!(t.elapsed().as_secs() < 30, "the copy queue never came idle");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        mem::unmap_pages(tile, 1);
    }

    /// Eight conversion tasks taking the wire lock back to back: one at a time stands at the lock
    /// itself (the rest at the tasks' gate), so a game thread's take contends with one task's,
    /// not eight. The mechanism only: neither lock is fair, so this bounds nothing in time.
    #[test]
    fn conversion_tasks_stand_at_the_wire_lock_one_at_a_time() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TASKS_AT_LOCK_PEAK.store(0, std::sync::atomic::Ordering::Release);
        let tasks: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..50 {
                        let _g = wire_lock!(task);
                        let t = std::time::Instant::now();
                        while t.elapsed() < std::time::Duration::from_micros(100) {}
                    }
                })
            })
            .collect();
        for _ in 0..50 {
            drop(wire_lock!());
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        for t in tasks {
            t.join().unwrap();
        }
        assert_eq!(TASKS_AT_LOCK_PEAK.load(std::sync::atomic::Ordering::Acquire), 1, "one task at a time at the wire lock");
    }

    /// w-r3k, by class: a game thread's texture description makes its card texture without the
    /// wire lock. While a description is held inside the creation (a test's hold standing in for
    /// the driver), another take of the lock gets it at once; let go, the texture is the
    /// address's home.
    #[test]
    fn a_texture_description_makes_its_card_texture_without_the_wire_lock() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use std::sync::atomic::Ordering::*;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (_, gpu, _) = pool_up().clone();
        let dev: ID3D12Device = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            card.make_window(l.gpu, l.window).unwrap();
            assert!(l.card.replace(card).is_none(), "no card in the live wire of a test (no device)");
        }
        struct Out;
        impl Drop for Out {
            fn drop(&mut self) {
                crate::card::HOLD_PREMAKE.store(false, Release);
                drop(wire_lock!().as_mut().and_then(|l| l.card.take()));
            }
        }
        let _out = Out;
        crate::card::HOLD_PREMAKE.store(true, Release);
        let va = (gpu + 20 * mem::PAGE) as u64;
        let game = std::thread::Builder::new()
            .name("held premake".into())
            .spawn(move || {
                let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 1024, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
                on_gpu_use(gfx::GpuUse::Texture { va, desc, min_mip: 0 });
            })
            .unwrap();
        let t = std::time::Instant::now();
        while crate::card::AT_HELD_PREMAKE.load(Acquire) < 1 {
            assert!(t.elapsed().as_secs() < 20, "the description never reached its texture's creation");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let (done, seen) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            drop(wire_lock!());
            done.send(()).unwrap();
        });
        assert!(seen.recv_timeout(std::time::Duration::from_secs(20)).is_ok(), "the wire lock was held through the texture's creation");
        other.join().unwrap();
        assert_eq!(crate::card::AT_HELD_PREMAKE.load(Acquire), 1, "the creation was still held");
        crate::card::HOLD_PREMAKE.store(false, Release);
        game.join().unwrap();
        let home = mem::home(va).expect("the texture is the address's home");
        let d = unsafe { home.resource.GetDesc() };
        assert_eq!((d.Width, d.Height, d.Format), (1024, 1024, DXGI_FORMAT_R8G8B8A8_UNORM));
    }

    /// Pass 6 end-to-end: once a window tile is filled, `on_gpu_use(GpuUse::Buffer)` answers via
    /// the lock-free `window_range_all_filled` fast path (0 `wire_lock` takes, 0 `Pool::ranges`
    /// growth); after unmapping the tile it immediately falls back to the slow path without
    /// inserting zombie buffer ranges into `Pool::ranges`.
    #[test]
    fn buffer_use_uses_lock_free_fast_path_and_skips_pool_ranges() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (_, gpu, _) = pool_up().clone();
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.add_heap(crate::card::make_heap(&dev, 4, crate::card::WINDOW_HEAP).unwrap(), 4, true);
        let (ranges_before, tile_idx) = {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            card.make_window(l.gpu, l.window).unwrap();
            assert!(l.card.replace(card).is_none());
            // Map tile 25 in GPU view and fill it in the window buffer.
            let tile_idx = 25u32;
            l.pool.map(tile_idx, &[0], View::Gpu, &at, l.card.as_mut().unwrap());
            let va = l.gpu + tile_idx as u64 * TILE;
            assert!(l.pool.fill_range(va, TILE, l.card.as_mut().unwrap()));
            (l.pool.ranges(), tile_idx)
        };
        struct Out;
        impl Drop for Out {
            fn drop(&mut self) {
                drop(wire_lock!().as_mut().and_then(|l| l.card.take()));
            }
        }
        let _out = Out;
        let va = gpu as u64 + tile_idx as u64 * TILE;

        // Filled tile -> lock-free fast path (works even while wire_lock is held by this thread!).
        let fast_before = KNOWN_BUFFER_USES.get();
        let slow_before = BUFFER_WINDOW_SLOW.get();
        {
            let _held = wire_lock!();
            // Would deadlock if on_gpu_use::Buffer tried to take wire_lock!
            on_gpu_use(gfx::GpuUse::Buffer { va, len: TILE });
        }
        assert_eq!(KNOWN_BUFFER_USES.get(), fast_before + 1, "lock-free buffer fast path hit without taking wire_lock");
        assert_eq!(BUFFER_WINDOW_SLOW.get(), slow_before);

        // Unmap the tile -> lock-free check immediately returns false, slow path runs cleanly
        // without adding a zombie range to `Pool::ranges`.
        {
            let mut g = wire_lock!();
            let l = live(&mut g).unwrap();
            let c = l.card.as_mut().unwrap();
            l.pool.unmap(tile_idx, 1, View::Gpu, c);
        }
        on_gpu_use(gfx::GpuUse::Buffer { va, len: TILE });
        assert_eq!(KNOWN_BUFFER_USES.get(), fast_before + 1, "unmapped tile bypassed lock-free fast path");
        assert_eq!(BUFFER_WINDOW_SLOW.get(), slow_before + 1, "slow path handled unfilled tile through window buffer");
        {
            let g = wire_lock!();
            let l = g.as_ref().unwrap();
            assert_eq!(l.pool.ranges(), ranges_before, "window-backed buffer use added 0 entries to Pool::ranges");
        }
    }

    /// Pass 6: verify lock-free `HOLD_RING` + `GAME_WAIT_SUMMARY` accurately classify a long hold
    /// (even when preceded by a tiny hold), short-hold barging, and wake-up delay.
    #[test]
    fn pass6_handover_diagnostics_classify_long_hold_barge_and_wakeup() {
        use std::sync::atomic::Ordering::Relaxed;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

        // 1) Long hold behind wire_lock -> game waiter records handovers >= 1 and long_hold_waits.
        let before_long = GAME_WAIT_SUMMARY.long_hold_waits.load(Relaxed);
        let held = wire_lock!();
        let t = std::thread::spawn(|| {
            let g = wire_lock!();
            let info = g.game_wait;
            drop(g);
            info
        });
        std::thread::sleep(std::time::Duration::from_millis(4));
        drop(held);
        let info = t.join().unwrap().expect("game waiter waited >= 1 ms");
        assert!(info.handovers >= 1, "expected at least 1 handover, got {}", info.handovers);
        assert!(info.max_hold_us >= 1_000, "expected max_hold_us >= 1000, got {}", info.max_hold_us);
        assert!(info.max_hold_site.contains("wire.rs"), "expected wire.rs holder site, got {}", info.max_hold_site);
        assert!(GAME_WAIT_SUMMARY.long_hold_waits.load(Relaxed) > before_long);

        // 2) Summary classification buckets: wakeup delay (<= 2 handovers, short holds) vs barging (>= 3).
        let summary = GameWaitSummary::new();
        summary.record(5_000, GameWaitInfo { handovers: 1, seen: 1, sum_hold_us: 20, max_hold_us: 20, max_hold_site: "a", prev_site: "a", prev_held_us: 20 });
        summary.record(5_000, GameWaitInfo { handovers: 6, seen: 6, sum_hold_us: 1_200, max_hold_us: 250, max_hold_site: "b", prev_site: "b", prev_held_us: 10 });
        summary.record(5_000, GameWaitInfo { handovers: 10, seen: 10, sum_hold_us: 4_500, max_hold_us: 3_200, max_hold_site: "c", prev_site: "d", prev_held_us: 5 });
        assert_eq!(summary.waits.load(Relaxed), 3);
        assert_eq!(summary.ho_le2_waits.load(Relaxed), 1);
        assert_eq!(summary.ho_3_7_waits.load(Relaxed), 1);
        assert_eq!(summary.ho_8p_waits.load(Relaxed), 1);
        assert_eq!(summary.max_handovers.load(Relaxed), 10);
        assert_eq!(summary.wakeup_waits.load(Relaxed), 1);
        assert_eq!(summary.barge_waits.load(Relaxed), 1);
        assert_eq!(summary.long_hold_waits.load(Relaxed), 1);
    }

    #[test]
    fn game_wire_lock_brief_spin_wins_short_hold_without_kernel_sleep() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = GAME_SPIN_WON.get();
        // Repeat a few times in case of a scheduler hiccup during one ~5 us hold.
        for _ in 0..8 {
            let held = wire_lock!(bg);
            let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let s2 = started.clone();
            let t = std::thread::spawn(move || {
                s2.store(true, std::sync::atomic::Ordering::Release);
                let _g = wire_lock!();
            });
            while !started.load(std::sync::atomic::Ordering::Acquire) {
                std::hint::spin_loop();
            }
            // Brief ~5 us busy hold so Caller::Game hits WouldBlock and wins in the 30 us spin.
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_micros() < 5 {
                std::hint::spin_loop();
            }
            drop(held);
            t.join().unwrap();
            if GAME_SPIN_WON.get() > before {
                break;
            }
        }
        assert!(GAME_SPIN_WON.get() > before, "Caller::Game should win a ~5 us contended hold in its brief spin");
    }

    /// WS5.1 Step 1 end-to-end: multiple window tile unmaps within one `wire_lock` hold stage
    /// zero marks until `WireGuard::drop`, which flushes all of them with **exactly one**
    /// `gfx::card_mark()` before releasing `LIVE`.
    #[test]
    fn wire_guard_drop_flushes_coalesced_hold_marks_once_before_unlock() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = pool_up();
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.add_heap(crate::card::make_heap(&dev, 8, crate::card::WINDOW_HEAP).unwrap(), 8, true);
        {
            let mut g = wire_lock!();
            let l = live(&mut g).expect("the pool");
            card.make_window(l.gpu, l.window).unwrap();
            assert!(l.card.replace(card).is_none());
            for tile_idx in 30u32..33u32 {
                l.pool.map(tile_idx, &[0], View::Gpu, &at, l.card.as_mut().unwrap());
                let va = l.gpu + tile_idx as u64 * TILE;
                assert!(l.pool.fill_range(va, TILE, l.card.as_mut().unwrap()));
            }
        }
        struct Out;
        impl Drop for Out {
            fn drop(&mut self) {
                drop(wire_lock!().as_mut().and_then(|l| l.card.take()));
            }
        }
        let _out = Out;

        // Unmap 3 filled window tiles in a single `wire_lock` hold: entries stay staged during
        // the hold (`hold_marks_minted == 0`) and flush on `WireGuard::drop` with 1 mark.
        {
            let mut g = wire_lock!();
            let l = live(&mut g).unwrap();
            let c = l.card.as_mut().unwrap();
            assert_eq!(c.hold_marks_minted(), 0);
            l.pool.unmap(30, 3, View::Gpu, c);
            assert!(c.has_pending_hold_retire(), "window unmaps staged until WireGuard::drop");
            assert_eq!(c.hold_marks_minted(), 0, "no mark minted mid-hold");
        }
        {
            let mut g = wire_lock!();
            let c = live(&mut g).unwrap().card.as_mut().unwrap();
            assert!(!c.has_pending_hold_retire(), "WireGuard::drop flushed staged entries before unlock");
            assert_eq!(c.hold_marks_minted(), 1, "3 window unmaps in one hold minted exactly 1 mark");
        }
    }
}

#[cfg(test)]
mod id_tests {
    use super::*;

    /// Forgotten ids leave both tables unless the card took them again; other ids stay, and a
    /// range described again after its id went gets a new id.
    #[test]
    fn forgotten_ids_leave_the_table_by_their_own_entry() {
        let (mut ids, mut keys, mut next) = (HashMap::new(), HashMap::new(), 0u64);
        let a = id_of(&mut ids, &mut keys, &mut next, (0x1000, 0x100, 0x1000));
        let b = id_of(&mut ids, &mut keys, &mut next, (0x2000, 0x100, 0x2000));
        let c = id_of(&mut ids, &mut keys, &mut next, (0x3000, 0x40, 0));
        // Distinct textures sharing the same `(gpu, len)` mip span get distinct range IDs (Step 3A).
        let a_other = id_of(&mut ids, &mut keys, &mut next, (0x1000, 0x100, 0x1800));
        assert_eq!((a, b, c, a_other), (1, 2, 3, 4));
        assert_eq!(id_of(&mut ids, &mut keys, &mut next, (0x1000, 0x100, 0x1000)), a, "a known range keeps its id");
        let gone: std::collections::HashSet<u64> = [a, b].into_iter().collect();
        drop_ids(&mut ids, &mut keys, &gone, |id| id == b);
        assert!(!ids.contains_key(&(0x1000, 0x100, 0x1000)) && !keys.contains_key(&a), "forgotten and not held: gone from both");
        assert_eq!(
            (ids.get(&(0x2000, 0x100, 0x2000)), ids.get(&(0x3000, 0x40, 0)), ids.get(&(0x1000, 0x100, 0x1800))),
            (Some(&b), Some(&c), Some(&a_other)),
            "held again, never forgotten, and distinct-owner range: kept"
        );
        assert_eq!(ids.len(), keys.len());
        assert_eq!(id_of(&mut ids, &mut keys, &mut next, (0x1000, 0x100, 0x1000)), 5, "described again: a new id");
    }
}
