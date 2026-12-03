//! The measuring instruments of PLAN 17.2: what the crates report, a line a second in the log,
//! and a scorecard at exit (`logs_dir()\<run>.score.json` and `.md`).
//!
//! Fed by the crates: `present()` at each present the player sees (gfx), `card(ms, rt)` for
//! each submission's card time from timestamp queries (gfx, rt), `ours(Layer)` as a guard
//! around time spent inside our own functions, `wait_ours(ms)` for a wait we created (one
//! the console would not have). Nothing is guessed: a row with no reports says so.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Layer {
    Gfx,
    Mem,
    Stream,
    Rt,
    Sys,
    Shader,
    Host,
}
const LAYERS: [&str; 7] = ["gfx", "mem", "stream", "rt", "sys", "shader", "host"];

/// Our layer's time in nanoseconds, by layer, since the last present.
static OURS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static OURS_WAIT: AtomicU64 = AtomicU64::new(0);
/// Waits inside our calls (`waiting`), nanoseconds since the last present: the paced wait.
static PACED: AtomicU64 = AtomicU64::new(0);
/// The frame interval the game asked to be paced to (microseconds; 0: none).
static PACING_US: AtomicU64 = AtomicU64::new(0);
/// The active target frame interval used for telemetry budgets (microseconds; 0: 30 fps default).
static TARGET_US: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's waits inside our calls so far (nanoseconds): taken out of `Ours`.
    static WAITED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Thread-local nanosecond accumulator per layer, flushed to global `OURS` in >=64 us
    /// batches to avoid atomic cache-line bouncing on hot API entries.
    static LOCAL_OURS: [std::cell::Cell<u64>; 7] = const { [const { std::cell::Cell::new(0) }; 7] };
}

/// Flush any buffered thread-local `Ours` time for this thread into the global totals.
pub fn flush_ours_local() {
    LOCAL_OURS.with(|a| {
        for (i, c) in a.iter().enumerate() {
            let v = c.replace(0);
            if v != 0 {
                OURS[i].fetch_add(v, Ordering::Relaxed);
            }
        }
    });
}

/// Add sampled working time (`ns` nanoseconds, already scaled by sample stride) to layer `l`
/// through the thread-local batch accumulator. Used by high-frequency patched sites so
/// `ours ms/frame` accounts for them without per-call clock overhead.
#[inline]
pub fn add_ours_ns(l: Layer, ns: u64) {
    let idx = l as usize;
    LOCAL_OURS.with(|a| {
        let acc = a[idx].get().saturating_add(ns);
        if acc >= 64_000 {
            a[idx].set(0);
            OURS[idx].fetch_add(acc, Ordering::Relaxed);
        } else {
            a[idx].set(acc);
        }
    });
}

/// Time inside our own functions, counted when the guard drops: our layer's working time,
/// without the waits inside it (`waiting`).
pub struct Ours(Layer, Instant, u64);
pub fn ours(l: Layer) -> Ours {
    Ours(l, Instant::now(), WAITED.get())
}
impl Drop for Ours {
    fn drop(&mut self) {
        let waited = WAITED.get() - self.2;
        let ns = (self.1.elapsed().as_nanos() as u64).saturating_sub(waited);
        let idx = self.0 as usize;
        LOCAL_OURS.with(|a| {
            let acc = a[idx].get() + ns;
            if acc >= 64_000 {
                a[idx].set(0);
                OURS[idx].fetch_add(acc, Ordering::Relaxed);
            } else {
                a[idx].set(acc);
            }
        });
    }
}

/// A wait inside one of our calls that the console's call makes too: the frame pacing, the
/// frame-latency wait, the present's wait for the display and for the card. Not our working
/// time; totalled as the frame's "paced wait".
pub struct Waiting(Instant);
pub fn waiting() -> Waiting {
    Waiting(Instant::now())
}
impl Drop for Waiting {
    fn drop(&mut self) {
        let ns = self.0.elapsed().as_nanos() as u64;
        WAITED.set(WAITED.get() + ns);
        PACED.fetch_add(ns, Ordering::Relaxed);
    }
}

/// The frame interval the game's frames are paced to (microseconds), for the headline.
pub fn pacing(us: u32) {
    PACING_US.store(us as u64, Ordering::Relaxed);
    if us != 0 {
        TARGET_US.store(us as u64, Ordering::Relaxed);
    }
}

/// Set the target frame interval (microseconds) used by scorecard pacing metrics and the
/// slow-frame split threshold (independent of `pacing()`, so unlocked runs can omit a pacing
/// label while still flagging >20 ms hitches).
pub fn set_target_us(us: u32) {
    TARGET_US.store(us as u64, Ordering::Relaxed);
}

/// Compute `(target_ms, slow_threshold_ms, pacing_tolerance_ms)` for a target interval in
/// microseconds (`0` defaults to stock 30 fps: `33.333 ms`, `40.0 ms`, `2.0 ms`).
pub fn frame_budget_for_us(us: u64) -> (f64, f64, f64) {
    if us == 0 {
        return (33.333, 40.0, 2.0);
    }
    let target_ms = us as f64 / 1000.0;
    let slow_ms = ((target_ms * 1.2) * 10.0).round() / 10.0;
    let tol_ms = if target_ms < 12.0 { 1.0 } else { 2.0 };
    (target_ms, slow_ms.max(target_ms + 0.5), tol_ms)
}

/// Active `(target_ms, slow_threshold_ms, pacing_tolerance_ms)` for the current run.
pub fn frame_budget_ms() -> (f64, f64, f64) {
    let us = TARGET_US.load(Ordering::Relaxed);
    let us = if us != 0 { us } else { PACING_US.load(Ordering::Relaxed) };
    frame_budget_for_us(us)
}

/// A wait we created (milliseconds): a frame with much of it is labelled *ours*.
pub fn wait_ours(ms: f64) {
    OURS_WAIT.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
}

#[derive(Clone, Copy, Default)]
struct Frame {
    /// 1-based present number of this frame (0 for synthetic unit-test frames).
    present: u64,
    ms: f64,
    card: f64,
    rt: f64,
    ours: [f64; 7],
    wait: f64,
    paced: f64,
    /// Work left out in this frame (the counts marked `left_out`).
    left_out: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Label {
    Card,
    Processor,
    Ours,
}

impl Frame {
    /// PLAN 17.2: card-bound when the card worked most of the frame; ours when a wait we made
    /// took a real share of it; else processor-bound.
    fn label(&self) -> Label {
        if self.wait > 0.1 * self.ms {
            Label::Ours
        } else if self.card >= 0.9 * self.ms {
            Label::Card
        } else {
            Label::Processor
        }
    }
}

struct Meter {
    start: Instant,
    last: Option<Instant>,
    card: f64,
    rt: f64,
    card_reports: u64,
    frames: Vec<Frame>,
    line_from: usize,
    cpu0: f64,
}

#[repr(C)]
struct ThreadEntry32 {
    size: u32,
    usage: u32,
    tid: u32,
    owner_pid: u32,
    base_pri: i32,
    delta_pri: i32,
    flags: u32,
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetProcessTimes(p: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetSystemTimePreciseAsFileTime(t: *mut u64);
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> isize;
    fn Thread32First(snap: isize, e: *mut ThreadEntry32) -> i32;
    fn Thread32Next(snap: isize, e: *mut ThreadEntry32) -> i32;
    fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
    fn GetThreadTimes(h: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetThreadDescription(h: isize, desc: *mut *mut u16) -> i32;
    fn LocalFree(ptr: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    fn CloseHandle(h: isize) -> i32;
}

/// Processor time of the whole process (every thread: the game's and ours), milliseconds.
fn process_ms() -> f64 {
    let (mut a, mut b, mut k, mut u) = (0, 0, 0, 0);
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u) };
    (k + u) as f64 / 1e4
}

// --- Per-thread-class CPU accounting (GetThreadTimes, zero cost on game threads) ---------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThreadClass {
    Game = 0,
    StreamSubmit = 1,
    StreamConvert = 2,
    StreamWorkers = 3,
    Rt = 4,
    HostOther = 5,
}

const THREAD_CLASS_COUNT: usize = 6;
const THREAD_CLASS_NAMES: [&str; THREAD_CLASS_COUNT] = [
    "game",
    "stream-submit",
    "stream-convert",
    "stream-workers",
    "rt",
    "host-other",
];

fn classify_thread_name(name: Option<&str>) -> ThreadClass {
    let Some(raw) = name else { return ThreadClass::Game };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ThreadClass::Game;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("stream") {
        if lower.contains("conv") {
            return ThreadClass::StreamConvert;
        }
        if lower.contains("submit") || lower.contains("copy") || lower.contains("unmap") || lower.contains("slot") {
            return ThreadClass::StreamSubmit;
        }
        return ThreadClass::StreamWorkers;
    }
    if lower.starts_with("dstorage") {
        return ThreadClass::StreamWorkers;
    }
    if lower == "rt" || lower.starts_with("rt-") || lower.starts_with("rt ") {
        return ThreadClass::Rt;
    }
    if lower == "host"
        || lower.starts_with("host ")
        || lower.starts_with("host-")
        || lower.starts_with("victory-")
        || lower.starts_with("victory ")
        || lower.starts_with("gfx")
        || lower.starts_with("mem ")
        || lower.starts_with("mem-")
        || lower.starts_with("sys ")
        || lower.starts_with("sys-")
        || lower.starts_with("sound ")
        || lower.starts_with("sound-")
        || lower == "view write watch"
        || lower.contains("pipelib")
    {
        return ThreadClass::HostOther;
    }
    ThreadClass::Game
}

fn read_thread_description(handle: isize) -> Option<String> {
    let mut ptr: *mut u16 = std::ptr::null_mut();
    let hr = unsafe { GetThreadDescription(handle, &mut ptr) };
    if ptr.is_null() {
        return None;
    }
    let res = if hr >= 0 {
        let mut len = 0usize;
        unsafe {
            while *ptr.add(len) != 0 && len < 256 {
                len += 1;
            }
        }
        let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(ptr, len) });
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    } else {
        None
    };
    unsafe { LocalFree(ptr as *mut std::ffi::c_void) };
    res
}

fn enumerate_thread_cpu() -> Vec<(u32, u64, ThreadClass, u64)> {
    const TH32CS_SNAPTHREAD: u32 = 0x4;
    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;
    let pid = std::process::id();
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == 0 || snap == -1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut e = ThreadEntry32 {
        size: std::mem::size_of::<ThreadEntry32>() as u32,
        usage: 0,
        tid: 0,
        owner_pid: 0,
        base_pri: 0,
        delta_pri: 0,
        flags: 0,
    };
    let mut more = unsafe { Thread32First(snap, &mut e) } != 0;
    while more {
        if e.owner_pid == pid {
            let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, e.tid) };
            if h != 0 {
                let (mut created, mut exited, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
                let ok = unsafe { GetThreadTimes(h, &mut created, &mut exited, &mut kernel, &mut user) } != 0;
                let name = if ok { read_thread_description(h) } else { None };
                unsafe { CloseHandle(h) };
                if ok {
                    let class = classify_thread_name(name.as_deref());
                    out.push((e.tid, created, class, kernel.saturating_add(user)));
                }
            }
        }
        e.size = std::mem::size_of::<ThreadEntry32>() as u32;
        more = unsafe { Thread32Next(snap, &mut e) } != 0;
    }
    unsafe { CloseHandle(snap) };
    out
}

/// Tracks per-thread cumulative CPU (kernel + user in 100 ns units) keyed by `(tid, created)`
/// so TID reuse after a thread exits never corrupts deltas and exited threads' last seen totals
/// remain in `totals_100ns` for the exit summary.
struct ThreadCpuTracker {
    seen: HashMap<(u32, u64), u64>,
    totals_100ns: [u64; THREAD_CLASS_COUNT],
    last_at: Option<Instant>,
}

impl ThreadCpuTracker {
    fn new() -> Self {
        Self {
            seen: HashMap::new(),
            totals_100ns: [0; THREAD_CLASS_COUNT],
            last_at: None,
        }
    }

    fn seed(&mut self, samples: &[(u32, u64, ThreadClass, u64)], now: Instant) {
        self.seen.clear();
        self.totals_100ns = [0; THREAD_CLASS_COUNT];
        for &(tid, created, _, cpu_100ns) in samples {
            self.seen.insert((tid, created), cpu_100ns);
        }
        self.last_at = Some(now);
    }

    fn record_sample(&mut self, samples: &[(u32, u64, ThreadClass, u64)]) -> [u64; THREAD_CLASS_COUNT] {
        let mut delta = [0u64; THREAD_CLASS_COUNT];
        for &(tid, created, class, cpu_100ns) in samples {
            let key = (tid, created);
            let prev = self.seen.get(&key).copied().unwrap_or(0);
            let d = cpu_100ns.saturating_sub(prev);
            if cpu_100ns >= prev {
                self.seen.insert(key, cpu_100ns);
            }
            let idx = class as usize;
            delta[idx] = delta[idx].saturating_add(d);
            self.totals_100ns[idx] = self.totals_100ns[idx].saturating_add(d);
        }
        delta
    }

    fn sample_ms_per_s(&mut self, samples: &[(u32, u64, ThreadClass, u64)], now: Instant) -> [f64; THREAD_CLASS_COUNT] {
        let dt = self.last_at.map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64());
        self.last_at = Some(now);
        let delta = self.record_sample(samples);
        if dt <= 0.0 {
            return [0.0; THREAD_CLASS_COUNT];
        }
        std::array::from_fn(|i| (delta[i] as f64 / 1e4) / dt)
    }

    fn totals_ms(&self) -> [f64; THREAD_CLASS_COUNT] {
        std::array::from_fn(|i| self.totals_100ns[i] as f64 / 1e4)
    }
}

static THREAD_CPU: Mutex<Option<ThreadCpuTracker>> = Mutex::new(None);

fn thread_cpu_start() {
    let samples = enumerate_thread_cpu();
    let now = Instant::now();
    let mut g = THREAD_CPU.lock().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(ThreadCpuTracker::new);
    t.seed(&samples, now);
}

fn log_thread_cpu() {
    let samples = enumerate_thread_cpu();
    let now = Instant::now();
    let rates = {
        let mut g = THREAD_CPU.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(ThreadCpuTracker::new);
        t.sample_ms_per_s(&samples, now)
    };
    let total: f64 = rates.iter().sum();
    let parts: Vec<String> = THREAD_CLASS_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{name}={:.0}", rates[i]))
        .collect();
    crate::log!(
        "cpu-by-class: {:.1} s, present {}: {} (total {:.0} ms/s)",
        since_launch(),
        presents(),
        parts.join(" "),
        total
    );
}

fn thread_cpu_finish(secs: f64) -> [f64; THREAD_CLASS_COUNT] {
    let samples = enumerate_thread_cpu();
    let now = Instant::now();
    let totals_ms = {
        let mut g = THREAD_CPU.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(ThreadCpuTracker::new);
        let _ = t.sample_ms_per_s(&samples, now);
        t.totals_ms()
    };
    let denom = secs.max(1e-9);
    std::array::from_fn(|i| totals_ms[i] / denom)
}

static METER: Mutex<Option<Meter>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);

fn meter() -> std::sync::MutexGuard<'static, Option<Meter>> {
    METER.lock().unwrap_or_else(|e| e.into_inner())
}

static PRESENTS: AtomicU64 = AtomicU64::new(0);
static FIRST_WORLD_PRESENT: AtomicU64 = AtomicU64::new(0);
static FIRST_WORLD_AT: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Presents so far (the frame number recorded input is played back by).
pub fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

/// Record that a world frame (a present with > 100 draws) has occurred. The first call stamps
/// the start of world rendering so memory instruments and world frame-rate lows key off the real
/// first world present rather than a fixed wall-clock guess.
pub fn note_world_present(present: u64, draws: u64) {
    if FIRST_WORLD_AT.set(Instant::now()).is_ok() {
        let p = present.max(1);
        FIRST_WORLD_PRESENT.store(p, Ordering::Release);
        boot(&format!("first world present (present {p}, {draws} draws)"));
    }
}

/// The present number at which world rendering began, or `None` before the first world present.
pub fn first_world_present() -> Option<u64> {
    let p = FIRST_WORLD_PRESENT.load(Ordering::Acquire);
    (p != 0).then_some(p)
}

/// Seconds elapsed since the first world present, or `None` before world rendering begins.
pub fn world_secs() -> Option<f64> {
    FIRST_WORLD_AT.get().map(|t| t.elapsed().as_secs_f64())
}

/// Seconds since the process was created (the launch), from Windows' own clock.
pub fn since_launch() -> f64 {
    let (mut created, mut b, mut k, mut u, mut now) = (0, 0, 0, 0, 0);
    unsafe {
        GetProcessTimes(GetCurrentProcess(), &mut created, &mut b, &mut k, &mut u);
        GetSystemTimePreciseAsFileTime(&mut now);
    }
    now.saturating_sub(created) as f64 / 1e7
}

/// A boot milestone, logged as `boot: <seconds since launch> s <what>`: the boot's timeline
/// (each crate marks its own steps; host marks the game's entry and the first present).
pub fn boot(what: &str) {
    crate::log!("boot: {:.3} s {what}", since_launch());
}

/// Every counter that changed since the last such line, with its total: `totals: <s> s, present
/// <n>: name=total; ...` every 5 s and at the first present, so each phase of a run can be read
/// back (pipelines asked, bytes streamed, resources made) without a clock in the counters.
pub(crate) fn totals() {
    static LAST: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);
    let now = crate::counters();
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let last = g.get_or_insert_with(HashMap::new);
    let mut changed = Vec::new();
    for &(n, v) in &now {
        if last.get(n).copied() != Some(v) {
            changed.push(format!("{n}={v}"));
            last.insert(n, v);
        }
    }
    if !changed.is_empty() {
        crate::log!("totals: {:.1} s, present {}: {}", since_launch(), presents(), changed.join("; "));
    }
}

/// One present the player sees.
pub fn present() {
    flush_ours_local();
    if PRESENTS.load(Ordering::Relaxed) == 0 {
        crate::progress::close_startup();
        boot("first present returned (our Present to Windows)");
        totals();
    }
    let now = Instant::now();
    let present_num = PRESENTS.load(Ordering::Relaxed) + 1;
    {
        let mut g = meter();
        let Some(m) = g.as_mut() else { return };
        frame(m, now, present_num);
    }
    crate::stills::after_present(PRESENTS.fetch_add(1, Ordering::Relaxed) + 1);
}

/// Named meter counts. Hot callers (`mem::card_reads`, `gfx` view and barrier hooks, `stream`
/// wire-lock telemetry) hit `meter::count` tens of millions of times across all worker threads:
/// open-addressed pointer hashing finds the slot, and the count is a plain add to the calling
/// thread's own cell for it (`crate::meter_cell_add`), with no locked instruction (a locked add
/// makes the processor flush its write-combining buffers: see `Counter`). The per-second figure
/// is the total less the total at the last reading.
const METER_SLOTS: usize = crate::METER_CELLS;
const METER_HASH_CAP: usize = 1024;

struct MeterSlot {
    /// Counts from threads with no cells of their own.
    spill: AtomicU64,
    /// The total at the last `take_sec`.
    taken: AtomicU64,
}

impl MeterSlot {
    const fn new() -> Self {
        Self { spill: AtomicU64::new(0), taken: AtomicU64::new(0) }
    }
    #[inline]
    fn add(&self, idx: usize, n: u64) {
        if !crate::meter_cell_add(idx, n) {
            self.spill.fetch_add(n, Ordering::Relaxed);
        }
    }
    fn total(&self, idx: usize) -> u64 {
        self.spill.load(Ordering::Relaxed).wrapping_add(crate::meter_cells_sum(idx))
    }
    fn take_sec(&self, idx: usize) -> u64 {
        let now = self.total(idx);
        now.wrapping_sub(self.taken.swap(now, Ordering::Relaxed))
    }
}

struct MeterHashEntry {
    ptr: AtomicUsize,
    len: AtomicUsize,
    slot: AtomicUsize,
}

impl MeterHashEntry {
    const fn new() -> Self {
        Self { ptr: AtomicUsize::new(0), len: AtomicUsize::new(0), slot: AtomicUsize::new(0) }
    }
}

static METER_SLOTS_DATA: [MeterSlot; METER_SLOTS] = [const { MeterSlot::new() }; METER_SLOTS];
static METER_HASH: [MeterHashEntry; METER_HASH_CAP] = [const { MeterHashEntry::new() }; METER_HASH_CAP];
static METER_META: Mutex<Vec<(&'static str, bool)>> = Mutex::new(Vec::new());
/// Fallback for distinct names beyond `METER_SLOTS` (256): never hit in practice.
static METER_OVERFLOW: Mutex<Vec<(&'static str, u64, u64, bool)>> = Mutex::new(Vec::new());
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static ON_TICK: std::sync::RwLock<Vec<fn()>> = std::sync::RwLock::new(Vec::new());

/// Register a lightweight callback to run at every 1 Hz tick (before per-second counts are
/// drained) and before exit scorecards/reports snapshot counts. Callbacks must be fast and must
/// not take locks that could deadlock with stopped threads.
pub fn on_tick(f: fn()) {
    ON_TICK.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

pub(crate) fn run_tick_hooks() {
    if let Ok(hooks) = ON_TICK.try_read() {
        for &f in hooks.iter() {
            f();
        }
    }
}

#[inline]
fn meter_hash_idx(ptr: usize, len: usize) -> usize {
    let h = (ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (len as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((h >> 54) as usize) & (METER_HASH_CAP - 1)
}

#[cold]
fn count_register_and_add(name: &'static str, n: u64, left_out: bool) {
    let (ptr, len) = (name.as_ptr() as usize, name.len());
    let slot_opt = {
        let mut meta = METER_META.lock().unwrap_or_else(|e| e.into_inner());
        let slot = if let Some(idx) = meta.iter().position(|x| x.0 == name) {
            if left_out && !meta[idx].1 {
                meta[idx].1 = true;
            }
            Some(idx)
        } else if meta.len() < METER_SLOTS {
            let idx = meta.len();
            meta.push((name, left_out));
            Some(idx)
        } else {
            None
        };
        if let Some(idx) = slot {
            // Publish `(ptr, len) -> idx` into the lock-free lookup table (if room remains).
            let start = meter_hash_idx(ptr, len);
            for step in 0..METER_HASH_CAP {
                let e = &METER_HASH[(start + step) & (METER_HASH_CAP - 1)];
                let p = e.ptr.load(Ordering::Relaxed);
                if p == ptr && e.len.load(Ordering::Relaxed) == len {
                    break;
                }
                if p == 0 {
                    e.len.store(len, Ordering::Relaxed);
                    e.slot.store(idx, Ordering::Relaxed);
                    e.ptr.store(ptr, Ordering::Release);
                    break;
                }
            }
        }
        slot
    };
    if let Some(idx) = slot_opt {
        METER_SLOTS_DATA[idx].add(idx, n);
    } else {
        let mut ov = METER_OVERFLOW.lock().unwrap_or_else(|e| e.into_inner());
        match ov.iter_mut().find(|x| x.0 == name) {
            Some(x) => {
                x.1 += n;
                x.2 += n;
                x.3 |= left_out;
            }
            None => ov.push((name, n, n, left_out)),
        }
    }
    if left_out {
        LEFT_OUT.fetch_add(n, Ordering::Relaxed);
    }
}

/// A named count for this frame (`n` more of `name`): totalled on the per-second line and in
/// the scorecard. `left_out` marks work the console does that this frame did not (a draw or
/// dispatch skipped): any of it fails the completeness row (PLAN 17.1).
#[inline]
pub fn count(name: &'static str, n: u64, left_out: bool) {
    if n == 0 {
        return;
    }
    let (ptr, len) = (name.as_ptr() as usize, name.len());
    let start = meter_hash_idx(ptr, len);
    for step in 0..METER_HASH_CAP {
        let e = &METER_HASH[(start + step) & (METER_HASH_CAP - 1)];
        let p = e.ptr.load(Ordering::Acquire);
        if p == ptr && e.len.load(Ordering::Relaxed) == len {
            let idx = e.slot.load(Ordering::Relaxed);
            METER_SLOTS_DATA[idx].add(idx, n);
            if left_out {
                LEFT_OUT.fetch_add(n, Ordering::Relaxed);
            }
            return;
        }
        if p == 0 {
            break;
        }
    }
    count_register_and_add(name, n, left_out);
}

fn take_sec_counts() -> Vec<String> {
    let meta: Vec<&'static str> = METER_META.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|x| x.0).collect();
    let mut out = Vec::new();
    for (idx, name) in meta.into_iter().enumerate() {
        let s = METER_SLOTS_DATA[idx].take_sec(idx);
        if s > 0 {
            out.push(format!("{name} {s}"));
        }
    }
    for x in METER_OVERFLOW.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
        if x.2 > 0 {
            out.push(format!("{} {}", x.0, std::mem::take(&mut x.2)));
        }
    }
    out
}

fn snapshot_named_counts() -> Vec<(&'static str, u64, bool)> {
    let meta: Vec<(&'static str, bool)> = METER_META.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut out = Vec::with_capacity(meta.len());
    for (idx, (name, left_out)) in meta.into_iter().enumerate() {
        out.push((name, METER_SLOTS_DATA[idx].total(idx), left_out));
    }
    for x in METER_OVERFLOW.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        out.push((x.0, x.1, x.3));
    }
    out
}

/// Total count recorded so far for the named meter `name` (0 if never counted).
/// Intended for reports and tests.
pub fn count_total(name: &str) -> u64 {
    let idx_opt = METER_META
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .position(|x| x.0 == name);
    if let Some(idx) = idx_opt {
        return METER_SLOTS_DATA[idx].total(idx);
    }
    METER_OVERFLOW
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|x| x.0 == name)
        .map_or(0, |x| x.1)
}

/// Named levels: (name, latest, maximum).
static GAUGES: Mutex<Vec<(&'static str, f64, f64)>> = Mutex::new(Vec::new());

/// The latest value of a named level (megabytes of card memory in use, a budget): shown on
/// the per-second line; the scorecard keeps the last value and the maximum.
pub fn gauge(name: &'static str, value: f64) {
    let mut g = GAUGES.lock().unwrap_or_else(|e| e.into_inner());
    match g.iter_mut().find(|x| x.0 == name) {
        Some(x) => {
            x.1 = value;
            x.2 = x.2.max(value);
        }
        None => g.push((name, value, value)),
    }
}

fn frame(m: &mut Meter, now: Instant, present: u64) {
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let mut f = Frame { present, card: m.card, rt: m.rt, wait: take(&OURS_WAIT), paced: take(&PACED), left_out: LEFT_OUT.swap(0, Ordering::Relaxed), ..Default::default() };
    for (i, o) in OURS.iter().enumerate() {
        f.ours[i] = take(o);
    }
    m.card = 0.0;
    m.rt = 0.0;
    if let Some(last) = m.last.replace(now) {
        f.ms = (now - last).as_secs_f64() * 1e3;
        crate::hud::frame(f.ms);
        m.frames.push(f);
    }
}

/// The card's time on one submission (milliseconds, from timestamp queries); `rt` for
/// ray-tracing submissions, which are also totalled apart.
pub fn card(ms: f64, rt: bool) {
    let mut g = meter();
    let Some(m) = g.as_mut() else { return };
    m.card += ms;
    m.card_reports += 1;
    if rt {
        m.rt += ms;
    }
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// PLAN 17.3: a scene counts only if it settled: the frame-time medians of its first and
/// second halves agree within 5 %. (first, second, settled)
fn settled(fs: &[Frame]) -> (f64, f64, bool) {
    let half = |s: &[Frame]| pct(&mut s.iter().map(|f| f.ms).collect(), 0.5);
    let (a, b) = (half(&fs[..fs.len() / 2]), half(&fs[fs.len() / 2..]));
    (a, b, a.is_finite() && b.is_finite() && (a - b).abs() <= 0.05 * a.min(b))
}

fn summary(fs: &[Frame]) -> String {
    let mut ms: Vec<f64> = fs.iter().map(|f| f.ms).collect();
    let mut card: Vec<f64> = fs.iter().map(|f| f.card).collect();
    let worst = ms.iter().cloned().fold(f64::NAN, f64::max);
    let ours: Vec<String> = (0..7).filter_map(|i| {
        let t: f64 = fs.iter().map(|f| f.ours[i]).sum::<f64>() / fs.len().max(1) as f64;
        (t > 0.0).then(|| format!("{} {t:.2}", LAYERS[i]))
    }).collect();
    let n = |l| fs.iter().filter(|f| f.label() == l).count();
    let paced = fs.iter().map(|f| f.paced).sum::<f64>() / fs.len().max(1) as f64;
    format!("{} frames, frame ms median {:.1} worst {:.1}, card ms, summed over submissions, median {:.1}, ours ms/frame [{}] working, paced wait ms/frame {paced:.2}, labels card {} processor {} ours {}",
        fs.len(), pct(&mut ms, 0.5), worst, pct(&mut card, 0.5), ours.join(", "), n(Label::Card), n(Label::Processor), n(Label::Ours))
}

/// The overlay's first line, in plain words: a frame's time as the game's own, our layer's
/// working time on the game's threads, and the waits inside our calls that pace it (the
/// console's own pacing, the frame-latency and display waits); then the card's time and the
/// display's (call to screen), which run beside it. The game's part is what is left: frame
/// less ours less the paced wait. Medians and means of the second's frames.
fn headline(fs: &[Frame], display: Option<f64>) -> String {
    let per = |f: &dyn Fn(&Frame) -> f64| fs.iter().map(f).sum::<f64>() / fs.len().max(1) as f64;
    let frame = pct(&mut fs.iter().map(|f| f.ms).collect(), 0.5);
    let ours = per(&|f| f.ours.iter().sum());
    let paced = per(&|f| f.paced);
    let card = pct(&mut fs.iter().map(|f| f.card).collect(), 0.5);
    let display = display.map_or(String::new(), |d| format!(", display {d:.1}"));
    let us = PACING_US.load(Ordering::Relaxed);
    let pacing = if us > 0 { format!(" ({:.0} fps pacing)", 1e6 / us as f64) } else { String::new() };
    format!("frame {frame:.1} ms = game {:.1} + ours {ours:.1} + paced wait {paced:.1}; card ms, summed over submissions {card:.1}{display}{pacing}", (frame - ours - paced).max(0.0))
}

/// Start the instruments: a line a second in the log once presents begin.
pub(crate) fn start() {
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::overlay::start();
    crate::hud::start();
    thread_cpu_start();
    *meter() = Some(Meter { start: Instant::now(), last: None, card: 0.0, rt: 0.0, card_reports: 0, frames: Vec::new(), line_from: 0, cpu0: process_ms() });
    let _ = std::thread::Builder::new().name("host meter".into()).spawn(|| {
        let mut sec = 0u64;
        let mut cpu = process_ms();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            if crate::is_closing() {
                return;
            }
            sec += 1;
            // A run ended by hand: a file `quit-now` in the logs folder ends it as a stop does, with
            // the counters, the call list and every crate's files written (a forced kill writes none).
            let quit = crate::paths::logs_dir().join("quit-now");
            if quit.exists() && std::fs::remove_file(&quit).is_ok() {
                crate::log!("host: quit-now: the run ends by request at second {sec}");
                let q_ms = crate::begin_closing();
                crate::log!("host: quit-now: gpu quiesce {q_ms} ms");
                crate::stop_counts();
                crate::exit(0);
            }
            run_tick_hooks();
            let line = {
                let mut g = meter();
                let Some(m) = g.as_mut() else { return };
                let new = &m.frames[m.line_from..];
                let now = process_ms();
                let counts = take_sec_counts();
                let counts = if counts.is_empty() { String::new() } else { format!(", counts [{}]", counts.join(", ")) };
                let sleeps = crate::timer::line();
                let gauges: Vec<String> = GAUGES.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|x| format!("{} {:.0}", x.0, x.1)).collect();
                let sleeps = if gauges.is_empty() { sleeps } else { format!("{sleeps}, gauges [{}]", gauges.join(", ")) };
                let l = (!new.is_empty()).then(|| {
                    let (frames, display) = crate::frames::line();
                    (headline(new, display), format!("{}{frames}, process processor ms/s {:.0}{counts}{sleeps}", summary(new), now - cpu))
                });
                cpu = now;
                m.line_from = m.frames.len();
                l
            };
            if sec % 5 == 0 {
                totals();
                log_thread_cpu();
            }
            if let Some((head, l)) = line {
                crate::log!("sec {sec}: {l}, in words: {head}");
                crate::overlay::show(&format!("{head}\r\nsec {sec}: {l}"));
            }
        }
    });
}

#[derive(Clone, Copy, Debug)]
struct FrameTimeStats {
    frames: usize,
    median: f64,
    p99: f64,
    p999: f64,
    worst: f64,
    fps_median: f64,
    fps_low_1pct: f64,
    fps_low_0_1pct: f64,
}

fn frame_time_stats(mut ms: Vec<f64>) -> FrameTimeStats {
    let frames = ms.len();
    let median = pct(&mut ms, 0.5);
    let p99 = pct(&mut ms, 0.99);
    let p999 = pct(&mut ms, 0.999);
    let worst = ms.iter().cloned().fold(f64::NAN, f64::max);
    let fps_of = |frame_ms: f64| if frame_ms.is_finite() && frame_ms > 0.0 { 1000.0 / frame_ms } else { f64::NAN };
    FrameTimeStats {
        frames,
        median,
        p99,
        p999,
        worst,
        fps_median: fps_of(median),
        fps_low_1pct: fps_of(p99),
        fps_low_0_1pct: fps_of(p999),
    }
}

/// Compute whole-run and world-only frame time statistics. World frames are strictly after
/// `first_world` (`f.present > fw`), excluding both boot/loading frames and the transition
/// interval ending at the first world present itself.
fn split_frame_stats(fs: &[Frame], first_world: Option<u64>) -> (FrameTimeStats, FrameTimeStats) {
    let all = frame_time_stats(fs.iter().map(|f| f.ms).collect());
    let world_ms: Vec<f64> = match first_world {
        Some(fw) => fs.iter().filter(|f| f.present > fw).map(|f| f.ms).collect(),
        None => Vec::new(),
    };
    (all, frame_time_stats(world_ms))
}

/// Write the scorecard: `<run>.score.json` and `.md` in the logs folder. Once.
pub(crate) fn scorecard() {
    static WRITTEN: AtomicBool = AtomicBool::new(false);
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    crate::stills::finish();
    let (fs, card_reports, secs, cpu) = match meter().as_ref() {
        Some(m) => (m.frames.clone(), m.card_reports, m.start.elapsed().as_secs_f64(), process_ms() - m.cpu0),
        None => return,
    };
    if WRITTEN.swap(true, Ordering::AcqRel) {
        return;
    }
    run_tick_hooks();
    let cpu_by_class = thread_cpu_finish(secs);
    {
        let parts: Vec<String> = THREAD_CLASS_NAMES
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{name}={:.0}", cpu_by_class[i]))
            .collect();
        crate::log!(
            "cpu-by-class (run total, {:.1} s): {} (total {:.0} ms/s)",
            secs,
            parts.join(" "),
            cpu_by_class.iter().sum::<f64>(),
        );
    }
    let fw = first_world_present();
    let (all, world) = split_frame_stats(&fs, fw);
    let (fps_scope, fps) = if world.frames > 0 { ("world", world) } else { ("all", all) };
    let mut card: Vec<f64> = fs.iter().map(|f| f.card).collect();
    let mut rt: Vec<f64> = fs.iter().map(|f| f.rt).collect();
    let (target_ms, slow_ms, tol_ms) = frame_budget_ms();
    let paced_target = fs.iter().filter(|f| (f.ms - target_ms).abs() <= tol_ms).count() as f64 / fs.len().max(1) as f64;
    let within_budget = fs.iter().filter(|f| f.ms <= slow_ms).count() as f64 / fs.len().max(1) as f64;
    let paced_33 = fs.iter().filter(|f| (f.ms - 33.333).abs() <= 2.0).count() as f64 / fs.len().max(1) as f64;
    let within40 = fs.iter().filter(|f| f.ms <= 40.0).count() as f64 / fs.len().max(1) as f64;
    let share = |l| fs.iter().filter(|f| f.label() == l).count() as f64 / fs.len().max(1) as f64;
    let ours: Vec<(String, f64)> = (0..7).map(|i| (LAYERS[i].to_string(), fs.iter().map(|f| f.ours[i]).sum::<f64>() / fs.len().max(1) as f64)).collect();
    let (first, second, settled) = settled(&fs);
    let named: Vec<(&'static str, u64, bool)> = snapshot_named_counts();
    let left_frames = fs.iter().filter(|f| f.left_out > 0).count();
    let left_total: u64 = named.iter().filter(|x| x.2).map(|x| x.1).sum();
    let sl = crate::timer::totals();
    let gauges: Vec<(&'static str, f64, f64)> = GAUGES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let counts = crate::counters();
    let (frames_md, frames_json) = crate::frames::score(fw);
    let num = |x: f64| if x.is_finite() { format!("{x:.3}") } else { "null".into() };
    let fw_json = fw.map_or_else(|| "null".into(), |p| p.to_string());
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let cpu_class_json = THREAD_CLASS_NAMES
        .iter()
        .enumerate()
        .map(|(i, k)| format!("\"{k}\": {}", num(cpu_by_class[i])))
        .collect::<Vec<_>>()
        .join(", ");
    let cpu_class_md = THREAD_CLASS_NAMES
        .iter()
        .enumerate()
        .map(|(i, k)| format!("{k} {}", num(cpu_by_class[i])))
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        "{{\n  \"run\": \"{}\",\n  \"seconds\": {:.1},\n  \"process_processor_ms_per_s\": {},\n  \"processor_ms_per_s_by_class\": {{ {} }},\n  \"frames\": {},\n  \"frame_ms\": {{ \"median\": {}, \"p99\": {}, \"p999\": {}, \"worst\": {} }},\n  \"world\": {{ \"first_present\": {}, \"frames\": {}, \"frame_ms\": {{ \"median\": {}, \"p99\": {}, \"p999\": {}, \"worst\": {} }}, \"fps\": {{ \"median\": {}, \"low_1_percent\": {}, \"low_0_1_percent\": {} }} }},\n  \"fps\": {{ \"scope\": \"{}\", \"median\": {}, \"low_1_percent\": {}, \"low_0_1_percent\": {} }},\n  \"settled\": {{ \"first_half_median\": {}, \"second_half_median\": {}, \"within_5_percent\": {} }},\n  \"target_frame_ms\": {},\n  \"slow_threshold_ms\": {},\n  \"share_within_budget\": {},\n  \"pacing_share_target\": {},\n  \"share_within_40ms\": {},\n  \"pacing_share_33ms_2ms\": {},\n  \"card_reports\": {},\n  \"card_ms\": {{ \"median\": {}, \"rt_median\": {} }},\n  \"ours_ms_per_frame\": {{ {} }},\n  \"labels\": {{ \"card\": {}, \"processor\": {}, \"ours\": {} }},\n  \"game_sleeps\": {{ \"calls\": {}, \"of_0_ms\": {}, \"asked_ms\": {:.1}, \"took_ms\": {:.1} }},\n  \"left_out\": {{ \"total\": {}, \"frames\": {}, \"complete\": {} }},\n  \"named\": {{ {} }},\n  \"gauges\": {{ {} }},\n{}  \"counts\": {{ {} }}\n}}\n",
        esc(&run.to_string_lossy()), secs, num(cpu / secs.max(1e-9)), cpu_class_json, fs.len(),
        num(all.median), num(all.p99), num(all.p999), num(all.worst),
        fw_json, world.frames, num(world.median), num(world.p99), num(world.p999), num(world.worst),
        num(world.fps_median), num(world.fps_low_1pct), num(world.fps_low_0_1pct),
        fps_scope, num(fps.fps_median), num(fps.fps_low_1pct), num(fps.fps_low_0_1pct),
        num(first), num(second), settled, num(target_ms), num(slow_ms), num(within_budget), num(paced_target), num(within40), num(paced_33), card_reports,
        num(pct(&mut card, 0.5)), num(pct(&mut rt, 0.5)),
        ours.iter().map(|(k, v)| format!("\"{k}\": {}", num(*v))).collect::<Vec<_>>().join(", "),
        num(share(Label::Card)), num(share(Label::Processor)), num(share(Label::Ours)),
        sl.0, sl.1, sl.2, sl.3,
        left_total, left_frames, left_total == 0,
        named.iter().map(|(k, v, _)| format!("\"{}\": {v}", esc(k))).collect::<Vec<_>>().join(", "),
        gauges.iter().map(|(k, v, m)| format!("\"{}\": {{ \"last\": {}, \"max\": {} }}", esc(k), num(*v), num(*m))).collect::<Vec<_>>().join(", "),
        frames_json,
        counts.iter().map(|(k, v)| format!("\"{}\": {v}", esc(k))).collect::<Vec<_>>().join(", "));
    let world_md = if world.frames > 0 {
        format!(
            "| World frame ms median / p99 / p99.9 / worst ({} frames after present {}) | {} / {} / {} / {} |\n",
            world.frames,
            fw.unwrap_or(0),
            num(world.median),
            num(world.p99),
            num(world.p999),
            num(world.worst),
        )
    } else {
        String::new()
    };
    let md = format!(
        "# Scorecard: {}\n\n{:.1} s, {} frames presented; card times reported {} times.\n\n| What | Value |\n|---|---|\n| Frame ms median / p99 / p99.9 / worst (all {} frames) | {} / {} / {} / {} |\n{}| Frame rate median / 1% low / 0.1% low (fps, {}) | {} / {} / {} |\n{}| Settled (median of each half within 5 %) | {} ({} / {}) |\n| Frames at {:.1} ms or less | {} |\n| Presents within {:.1} ms of {:.1} ms | {} |\n| Card ms, summed over submissions, median (ray tracing) | {} ({}) |\n| Ours, ms a frame | {} |\n| Processor ms a second, whole process (game and ours, every thread) | {} |\n| Processor ms a second, by thread class | {} |\n| Labels card / processor / ours | {} / {} / {} |\n| Complete (0 left out) | {} ({} left out in {} frames) |\n| Game sleeps (of 0 ms; asked, took) | {} ({}; {:.1} ms, {:.1} ms) |\n\n## Named counts\n\n{}\n\n## Gauges (last, max)\n\n{}\n\n## Counts\n\n{}\n",
        run.to_string_lossy(), secs, fs.len(), card_reports,
        all.frames, num(all.median), num(all.p99), num(all.p999), num(all.worst),
        world_md,
        fps_scope, num(fps.fps_median), num(fps.fps_low_1pct), num(fps.fps_low_0_1pct), frames_md,
        if settled { "yes" } else { "no" }, num(first), num(second), slow_ms, num(within_budget), tol_ms, target_ms, num(paced_target),
        num(pct(&mut card, 0.5)), num(pct(&mut rt, 0.5)),
        ours.iter().map(|(k, v)| format!("{k} {}", num(*v))).collect::<Vec<_>>().join(", "),
        num(cpu / secs.max(1e-9)),
        cpu_class_md,
        num(share(Label::Card)), num(share(Label::Processor)), num(share(Label::Ours)),
        if left_total == 0 { "yes" } else { "no" }, left_total, left_frames,
        sl.0, sl.1, sl.2, sl.3,
        named.iter().map(|(k, v, lo)| format!("- {v} {k}{}", if *lo { " (left out)" } else { "" })).collect::<Vec<_>>().join("\n"),
        gauges.iter().map(|(k, v, m)| format!("- {k}: {} ({})", num(*v), num(*m))).collect::<Vec<_>>().join("\n"),
        counts.iter().map(|(k, v)| format!("- {v} {k}")).collect::<Vec<_>>().join("\n"));
    let md = if crate::listen::on() {
        let (j, r, u) = crate::listen::totals();
        md.replacen("

## Named counts", &format!("
| Listened calls judged / rejected / unjudged | {j} / {r} / {u} |

## Named counts"), 1)
    } else {
        md
    };
    let dir = crate::paths::logs_dir();
    let _ = std::fs::create_dir_all(&dir);
    let mut ft = dir.join(&run);
    ft.as_mut_os_string().push(".frames.tsv");
    crate::frames::write(&ft);
    let mut st = dir.join(&run);
    st.as_mut_os_string().push(".slow-frames.tsv");
    crate::frames::write_sync_report(&st, fw);
    for (ext, text) in [("score.json", json), ("score.md", md)] {
        let mut p = dir.join(&run);
        p.as_mut_os_string().push(".");
        p.as_mut_os_string().push(ext);
        if let Err(e) = std::fs::write(&p, text) {
            crate::log!("host: scorecard {}: {e}", p.display());
        }
    }
    if world.frames > 0 {
        crate::log!(
            "host: scorecard written ({} frames, {} world after present {}; world fps median {} / 1% low {} / 0.1% low {})",
            fs.len(),
            world.frames,
            fw.unwrap_or(0),
            num(world.fps_median),
            num(world.fps_low_1pct),
            num(world.fps_low_0_1pct)
        );
    } else {
        crate::log!(
            "host: scorecard written ({} frames; all-frames fps median {} / 1% low {} / 0.1% low {})",
            fs.len(),
            num(all.fps_median),
            num(all.fps_low_1pct),
            num(all.fps_low_0_1pct)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_labelled_by_who_limited_them() {
        let f = |ms, card, wait| Frame { ms, card, wait, ..Default::default() };
        assert!(f(33.0, 32.0, 0.0).label() == Label::Card);
        assert!(f(33.0, 10.0, 0.0).label() == Label::Processor);
        assert!(f(33.0, 32.0, 8.0).label() == Label::Ours, "a wait of ours outranks the card");
        let mut v = vec![3.0, 1.0, 2.0];
        assert_eq!(pct(&mut v, 0.5), 2.0);
        let run = |a: f64, b: f64| [f(a, 0.0, 0.0); 4].into_iter().chain([f(b, 0.0, 0.0); 4]).collect::<Vec<_>>();
        assert!(settled(&run(33.0, 34.0)).2 && !settled(&run(33.0, 36.0)).2 && !settled(&[]).2);
    }

    #[test]
    fn a_wait_inside_our_call_is_paced_not_ours() {
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / 1e6;
        take(&OURS[Layer::Shader as usize]);
        take(&PACED);
        {
            let _o = ours(Layer::Shader);
            let _w = waiting();
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
        let (o, p) = (take(&OURS[Layer::Shader as usize]), take(&PACED));
        assert!(o < 5.0 && p >= 30.0, "ours {o} ms, paced {p} ms");
        let f = Frame { ms: 33.3, card: 0.4, ours: [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], paced: 0.8, ..Default::default() };
        assert_eq!(headline(&[f], Some(5.1)), "frame 33.3 ms = game 31.9 + ours 0.6 + paced wait 0.8; card ms, summed over submissions 0.4, display 5.1");
        assert!(summary(&[f]).contains("card ms, summed over submissions, median 0.4"));
    }

    #[test]
    fn world_lows_exclude_boot_and_loading_stalls_and_clock_stamps_once() {
        // Boot / loading frames (presents 2..=100) with severe loading stalls, plus present 101
        // (the transition into first world present) at 1,800 ms.
        let mut fs: Vec<Frame> = (2..=98).map(|p| Frame { present: p, ms: 33.333, ..Default::default() }).collect();
        fs.push(Frame { present: 99, ms: 2000.0, ..Default::default() });
        fs.push(Frame { present: 100, ms: 1500.0, ..Default::default() });
        fs.push(Frame { present: 101, ms: 1800.0, ..Default::default() });
        // 1,001 world frames strictly after present 101 (presents 102..=1102):
        // 990 at 33.333 ms, 9 at 100.0 ms, 2 at 250.0 ms.
        for i in 0..990u64 {
            fs.push(Frame { present: 102 + i, ms: 33.333, ..Default::default() });
        }
        for i in 0..9u64 {
            fs.push(Frame { present: 1092 + i, ms: 100.0, ..Default::default() });
        }
        for i in 0..2u64 {
            fs.push(Frame { present: 1101 + i, ms: 250.0, ..Default::default() });
        }

        let (all, world) = split_frame_stats(&fs, Some(101));
        assert_eq!(all.frames, 1101);
        assert_eq!(world.frames, 1001);
        // All-frames 0.1% low is dominated by the boot loading stall (>= 1,800 ms).
        assert!(all.p999 >= 1800.0, "all.p999={}", all.p999);
        // World-only 1% and 0.1% lows exclude boot/loading and the transition into present 101.
        assert!((world.median - 33.333).abs() < 1e-3);
        assert!((world.p99 - 100.0).abs() < 1e-3, "world.p99={}", world.p99);
        assert!((world.p999 - 250.0).abs() < 1e-3, "world.p999={}", world.p999);
        assert!((world.fps_low_1pct - 10.0).abs() < 1e-3);
        assert!((world.fps_low_0_1pct - 4.0).abs() < 1e-3);

        // World present stamp is idempotent once set (does not mutate global `PRESENTS`).
        note_world_present(42, 1500);
        let first = first_world_present().expect("first world present stamped");
        assert_eq!(first, 42);
        assert!(world_secs().is_some_and(|s| s >= 0.0));
        note_world_present(99, 1800);
        assert_eq!(first_world_present(), Some(42), "subsequent world presents do not overwrite the first");
    }

    #[test]
    fn counter_add_zero_does_not_register_duplicates() {
        static ZERO_TEST: crate::Counter = crate::Counter::new("host test: counter add zero dedup");
        for _ in 0..32 {
            assert_eq!(ZERO_TEST.add(0), 0);
        }
        let n0 = crate::counters().iter().filter(|(name, _)| *name == ZERO_TEST.name).count();
        assert_eq!(n0, 0, "add(0) must never push into COUNTERS");
        assert_eq!(ZERO_TEST.add(3), 3);
        assert_eq!(ZERO_TEST.add(0), 3);
        let matches: Vec<u64> = crate::counters()
            .into_iter()
            .filter_map(|(name, v)| (name == ZERO_TEST.name).then_some(v))
            .collect();
        assert_eq!(matches, vec![3], "counter registered exactly once");
    }

    #[test]
    fn sharded_meter_count_dedups_pointers_and_accumulates_concurrently() {
        let name_a: &'static str = "host test: sharded meter count";
        let name_b: &'static str = Box::leak(String::from("host test: sharded meter count").into_boxed_str());
        assert_ne!(name_a.as_ptr(), name_b.as_ptr());

        count(name_a, 0, false);
        let handles: Vec<_> = (0..4)
            .map(|t| {
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        count(if t % 2 == 0 { name_a } else { name_b }, 3, false);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let snap = snapshot_named_counts();
        let found: Vec<_> = snap.iter().filter(|x| x.0 == name_a).collect();
        assert_eq!(found.len(), 1, "distinct pointers with equal text must share one slot");
        assert_eq!(found[0].1, 4 * 500 * 3);
        let drained = take_sec_counts();
        assert!(
            drained.iter().any(|s| s == "host test: sharded meter count 6000"),
            "per-second drain sums all shards: {drained:?}"
        );
        let drained2 = take_sec_counts();
        assert!(
            !drained2.iter().any(|s| s.starts_with(name_a)),
            "second drain sees zero after reset"
        );
    }

    #[test]
    fn frame_budget_scales_dynamically_with_target_interval() {
        assert_eq!(frame_budget_for_us(0), (33.333, 40.0, 2.0));
        assert_eq!(frame_budget_for_us(33_333), (33.333, 40.0, 2.0));
        assert_eq!(frame_budget_for_us(25_000), (25.0, 30.0, 2.0));
        assert_eq!(frame_budget_for_us(16_667), (16.667, 20.0, 2.0));
        assert_eq!(frame_budget_for_us(11_111), (11.111, 13.3, 1.0));
        assert_eq!(frame_budget_for_us(8_333), (8.333, 10.0, 1.0));
        assert_eq!(frame_budget_for_us(6_944), (6.944, 8.3, 1.0));

        let prev_t = TARGET_US.swap(0, Ordering::Relaxed);
        let prev_p = PACING_US.swap(0, Ordering::Relaxed);
        pacing(16_667);
        assert_eq!(frame_budget_ms(), (16.667, 20.0, 2.0));
        // Unlocked mode clears pacing while keeping explicit target for slow-frame cutoff.
        pacing(0);
        set_target_us(16_667);
        assert_eq!(PACING_US.load(Ordering::Relaxed), 0);
        assert_eq!(frame_budget_ms(), (16.667, 20.0, 2.0));
        TARGET_US.store(prev_t, Ordering::Relaxed);
        PACING_US.store(prev_p, Ordering::Relaxed);
    }

    #[test]
    fn thread_cpu_classification_and_delta_accounting_handle_exits_and_tid_reuse() {
        // Classification covers all actual runtime thread names and unnamed/game threads.
        assert_eq!(classify_thread_name(Some("stream card submitter")), ThreadClass::StreamSubmit);
        assert_eq!(classify_thread_name(Some("stream tex submitter")), ThreadClass::StreamSubmit);
        assert_eq!(classify_thread_name(Some("stream unmap submitter")), ThreadClass::StreamSubmit);
        assert_eq!(classify_thread_name(Some("stream slot reset")), ThreadClass::StreamSubmit);
        assert_eq!(classify_thread_name(Some("stream converter 0")), ThreadClass::StreamConvert);
        assert_eq!(classify_thread_name(Some("stream tex-conv 2")), ThreadClass::StreamConvert);
        assert_eq!(classify_thread_name(Some("stream worker 3")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("stream urgent 1")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("stream flusher")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("stream maintainer")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("stream prewarmer")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("stream com drop")), ThreadClass::StreamWorkers);
        assert_eq!(classify_thread_name(Some("rt-prewarmer")), ThreadClass::Rt);
        assert_eq!(classify_thread_name(Some("rt-pool-warm")), ThreadClass::Rt);
        assert_eq!(classify_thread_name(Some("rt")), ThreadClass::Rt);
        assert_eq!(classify_thread_name(Some("host meter")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("victory-hud")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("gfx pipelib warmup")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("gfx-dropper")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("view write watch")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("mem budget")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("sys sound meter")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(Some("sound decode")), ThreadClass::HostOther);
        assert_eq!(classify_thread_name(None), ThreadClass::Game);
        assert_eq!(classify_thread_name(Some("")), ThreadClass::Game);
        assert_eq!(classify_thread_name(Some("MainThread")), ThreadClass::Game);
        assert_eq!(classify_thread_name(Some("JobWorker 0")), ThreadClass::Game);

        // Delta accounting: 100 ns units -> 1 ms = 10_000 units.
        let ms = |m: u64| m * 10_000;
        let mut tr = ThreadCpuTracker::new();
        let t0 = Instant::now();
        // Seed baseline: TID 10 (created=100) already has 50 ms of boot CPU (not counted in run deltas).
        tr.seed(&[(10, 100, ThreadClass::Game, ms(50))], t0);
        assert_eq!(tr.totals_ms(), [0.0; THREAD_CLASS_COUNT]);

        // Sample 1: TID 10 grows 50 -> 150 ms (+100 ms); TID 20 (stream worker) appears at 40 ms;
        // TID 30 (stream converter) appears at 25 ms.
        let d1 = tr.record_sample(&[
            (10, 100, ThreadClass::Game, ms(150)),
            (20, 200, ThreadClass::StreamWorkers, ms(40)),
            (30, 300, ThreadClass::StreamConvert, ms(25)),
        ]);
        assert_eq!(d1[ThreadClass::Game as usize], ms(100));
        assert_eq!(d1[ThreadClass::StreamWorkers as usize], ms(40));
        assert_eq!(d1[ThreadClass::StreamConvert as usize], ms(25));

        // Sample 2: TID 20 exited (absent); TID 30 exited and Windows reused TID 30 for a new RT
        // thread (created=999) with 15 ms; TID 10 grows 150 -> 210 ms (+60 ms).
        let d2 = tr.record_sample(&[
            (10, 100, ThreadClass::Game, ms(210)),
            (30, 999, ThreadClass::Rt, ms(15)),
        ]);
        assert_eq!(d2[ThreadClass::Game as usize], ms(60));
        assert_eq!(d2[ThreadClass::StreamWorkers as usize], 0);
        assert_eq!(d2[ThreadClass::StreamConvert as usize], 0);
        assert_eq!(d2[ThreadClass::Rt as usize], ms(15));

        // Cumulative totals keep exited threads' last seen totals (40 ms worker, 25 ms converter).
        let tot = tr.totals_ms();
        assert!((tot[ThreadClass::Game as usize] - 160.0).abs() < 1e-6);
        assert!((tot[ThreadClass::StreamWorkers as usize] - 40.0).abs() < 1e-6);
        assert!((tot[ThreadClass::StreamConvert as usize] - 25.0).abs() < 1e-6);
        assert!((tot[ThreadClass::Rt as usize] - 15.0).abs() < 1e-6);

        // Live Win32 enumeration smoke test: finds at least the running test thread cleanly.
        let live = enumerate_thread_cpu();
        assert!(!live.is_empty(), "Win32 thread enumeration must see at least this thread");
    }

    #[test]
    fn on_tick_callback_publishes_to_count_total() {
        static TICK_CALLS: AtomicU64 = AtomicU64::new(0);
        fn hook() {
            let n = TICK_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            count("host test: on_tick hook", n, false);
        }
        on_tick(hook);
        let before = count_total("host test: on_tick hook");
        run_tick_hooks();
        let after = count_total("host test: on_tick hook");
        assert!(after > before, "on_tick hook must run and update count_total ({before} -> {after})");
    }
}
