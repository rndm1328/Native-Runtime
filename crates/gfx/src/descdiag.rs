//! Descriptor diagnostics (Priority 5, D1–D5): release-safe, default OFF.
//!
//! - `VICTORY_DESC_DIAG=1`:
//!   - **D1**: Deterministic 1-in-64 thread-local sampling of `copy_record`, its sub-parts
//!     (`copy_mirror`, `pending_carry`, `o3_carry_view`, `carry_twin`, `publish_no_twin`,
//!     `views_twin`, `side_read`, `side_write`, `in_heaps`), `o3_forget_view`,
//!     `viewcache::view` (`vc_hit`, `vc_miss_create`, `vc_miss_rest`, exact `vc_lock_wait`),
//!     exact `viewcache::frame_done` sweeps (`vc_sweep`), and view makers
//!     (`make_srv_at`, `make_uav_at`, `make_cbv`, `make_srv`, `make_uav`).
//!     Staggered sampling phases (`0 mod 64` outer whole, `32 mod 64` copy sub-parts,
//!     `16 mod 64` o3 forget, `48 mod 64` viewcache) prevent inner QPC reads from inflating
//!     outer whole measurements. Per-thread sums live in a fixed 64-thread table with
//!     single-writer relaxed updates (zero cross-core atomic bouncing) and flush per-frame
//!     totals to `host::frames` so `<run>.slow-frames.tsv` reports submit and descriptor cost
//!     side-by-side. Writes `<run>.desc.tsv` at exit and a 1-line/s summary to the log.
//!   - **D2**: Copy shape counters (3x3 `{ring, persistent, cpu_heap}` matrix, `in_heaps`
//!     calls and heap list length, `TwinSrc` clones, exit side-map per-heap and out-of-heap
//!     audit, and O3 tracked view / lock / wait / filter-hit counts).
//!   - **D4**: View-cache miss breakdown by `(origin, shape, mem_class)` with a fixed
//!     `2^22`-bit evicted-key hash filter (new vs came-back misses) and eviction lifetime
//!     buckets (`1`, `2-8`, `9-64`, `>64`), written to `<run>.viewcache.tsv` at exit.
//!   - **D5**: Per-slot/per-handle 64-bit view identity `(gen << 32) | (slot + 1)` carried by
//!     copies (counting redundant copies) and per-twin-slot 64-bit content fingerprint
//!     (counting redundant raw-twin makes). Diagnostic only: never skips any work.
//! - `VICTORY_DESC_BURN=<ns>` (independent of `VICTORY_DESC_DIAG`):
//!   - **D3**: Deciding experiment spinning `<ns>` nanoseconds (unbiased QPC fractional carry)
//!     after each `copy_record`. Logged at boot; never a default.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Mutex, Once, OnceLock};

use windows::Win32::System::Threading::GetCurrentThreadId;

use crate::views::HandleHasher;

// --- Enable switches (single-byte Relaxed load fast path when off) -----------------------------

/// 0 = uninitialized, 1 = off, 2 = on.
static DIAG_STATE: AtomicU8 = AtomicU8::new(0);
/// `u64::MAX` = uninitialized, `0` = off, `>0` = burn nanoseconds per `copy_record`.
static BURN_STATE: AtomicU64 = AtomicU64::new(u64::MAX);

#[inline(always)]
pub(crate) fn on() -> bool {
    match DIAG_STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_diag(),
    }
}

#[cold]
fn init_diag() -> bool {
    let enabled = std::env::var("VICTORY_DESC_DIAG").as_deref() == Ok("1");
    let target = if enabled { 2 } else { 1 };
    let _ = DIAG_STATE.compare_exchange(0, target, AcqRel, Acquire);
    let active = DIAG_STATE.load(Acquire) == 2;
    if active {
        start_diag_services();
    }
    active
}

fn start_diag_services() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        host::log!("gfx descdiag: enabled (VICTORY_DESC_DIAG=1; 1-in-64 deterministic sampling, D1/D2/D4/D5)");
        host::on_write(write_reports);
        #[cfg(not(test))]
        spawn_second_reporter();
    });
}

#[inline(always)]
pub(crate) fn maybe_burn() {
    let ns = BURN_STATE.load(Relaxed);
    if ns == 0 {
        return;
    }
    maybe_burn_slow(ns);
}

#[cold]
fn maybe_burn_slow(raw: u64) {
    let ns = if raw == u64::MAX { init_burn() } else { raw };
    if ns > 0 {
        spin_burn_ns(ns);
    }
}

#[cold]
fn init_burn() -> u64 {
    let ns = std::env::var("VICTORY_DESC_BURN")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let _ = BURN_STATE.compare_exchange(u64::MAX, ns, AcqRel, Acquire);
    let actual = BURN_STATE.load(Acquire);
    if actual > 0 {
        host::log!("gfx descdiag: DIAGNOSTIC VICTORY_DESC_BURN={actual} ns per copy_record (never a default)");
    }
    actual
}

thread_local! {
    static BURN_CARRY: Cell<f64> = const { Cell::new(0.0) };
}

/// Unbiased QPC busy-spin averaging `burn_ns` nanoseconds per call.
/// Batches sub-400 ns burns in TLS until at least 4 QPC ticks accumulate so QPC overhead and
/// 100 ns tick quantization do not skew the average. Accounts for the 0.5-tick mean residual
/// between `t0` and the next tick edge.
pub(crate) fn spin_burn_ns(burn_ns: u64) {
    if burn_ns == 0 {
        return;
    }
    let ticks_per_call = burn_ns as f64 / host::frames::ns_per_tick().max(1.0);
    BURN_CARRY.with(|c| {
        let acc = c.get() + ticks_per_call;
        let min_ticks = if ticks_per_call < 4.0 { 4.0 } else { 1.0 };
        if acc >= min_ticks {
            let k = (acc + 0.5).floor().max(1.0) as u64;
            let t0 = host::frames::qpc();
            while host::frames::qpc().saturating_sub(t0) < k {
                std::hint::spin_loop();
            }
            c.set((acc - (k as f64 - 0.5)).max(0.0));
        } else {
            c.set(acc);
        }
    });
}

// --- D1: Parts & fixed 64-thread table ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Part {
    CopyWhole = 0,
    CopyMirror = 1,
    PendingCarry = 2,
    O3CarryView = 3,
    CarryTwin = 4,
    PublishNoTwin = 5,
    ViewsTwin = 6,
    SideRead = 7,
    SideWrite = 8,
    InHeaps = 9,
    O3ForgetView = 10,
    VcHit = 11,
    VcMissCreate = 12,
    VcMissRest = 13,
    VcLockWait = 14,
    VcSweep = 15,
    MakeSrvAt = 16,
    MakeUavAt = 17,
    MakeCbv = 18,
    MakeSrv = 19,
    MakeUav = 20,
}

pub(crate) const NUM_PARTS: usize = 21;

const PART_NAMES: [&str; NUM_PARTS] = [
    "copy_record",
    "copy_mirror",
    "pending_carry",
    "o3_carry_view",
    "carry_twin",
    "publish_no_twin",
    "views_twin",
    "side_read",
    "side_write",
    "in_heaps",
    "o3_forget_view",
    "vc_hit",
    "vc_miss_create",
    "vc_miss_rest",
    "vc_lock_wait",
    "vc_sweep",
    "make_srv_at",
    "make_uav_at",
    "make_cbv",
    "make_srv",
    "make_uav",
];

/// Sample scale for each part (`64` for 1-in-64 sampled parts, `1` for exact rare parts).
#[inline]
const fn part_scale(p: Part) -> u64 {
    match p {
        Part::VcLockWait | Part::VcSweep => 1,
        _ => 64,
    }
}

/// Endpoint classification for D2's 3x3 copy matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum EndpointKind {
    Ring = 0,
    Persistent = 1,
    CpuHeap = 2,
}

const ENDPOINT_NAMES: [&str; 3] = ["ring", "persistent", "cpu_heap"];

const MAX_THREADS: usize = 64;
const OVERFLOW_SLOT: usize = MAX_THREADS - 1;

#[repr(align(64))]
struct ThreadSlot {
    tid: AtomicU32,
    calls: [AtomicU64; NUM_PARTS],
    /// Scaled QPC ticks (raw_dt * 64 for 1-in-64 parts, raw_dt for exact parts).
    ticks: [AtomicU64; NUM_PARTS],
    copy_matrix: [[AtomicU64; 3]; 3],
    twin_clones: AtomicU64,
    d5_copy_total: AtomicU64,
    d5_copy_same: AtomicU64,
    d5_copy_same_table: AtomicU64,
    d5_twin_total: AtomicU64,
    d5_twin_same: AtomicU64,
}

impl ThreadSlot {
    const fn new() -> Self {
        Self {
            tid: AtomicU32::new(0),
            calls: [const { AtomicU64::new(0) }; NUM_PARTS],
            ticks: [const { AtomicU64::new(0) }; NUM_PARTS],
            copy_matrix: [const { [const { AtomicU64::new(0) }; 3] }; 3],
            twin_clones: AtomicU64::new(0),
            d5_copy_total: AtomicU64::new(0),
            d5_copy_same: AtomicU64::new(0),
            d5_copy_same_table: AtomicU64::new(0),
            d5_twin_total: AtomicU64::new(0),
            d5_twin_same: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn add_stat(slot_idx: usize, a: &AtomicU64, delta: u64) {
        if delta == 0 {
            return;
        }
        if slot_idx < OVERFLOW_SLOT {
            // Single-writer slot: plain non-locked load + add + store on x86-64.
            a.store(a.load(Relaxed).wrapping_add(delta), Relaxed);
        } else {
            a.fetch_add(delta, Relaxed);
        }
    }
}

static THREADS: [ThreadSlot; MAX_THREADS] = [const { ThreadSlot::new() }; MAX_THREADS];
static THREAD_COUNT: AtomicUsize = AtomicUsize::new(0);
static THREAD_NAMES: Mutex<Option<Vec<String>>> = Mutex::new(None);

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
    fn CloseHandle(h: isize) -> i32;
    fn GetThreadDescription(hthread: isize, description: *mut *mut u16) -> i32;
    fn LocalFree(hmem: *mut c_void) -> *mut c_void;
}

fn read_thread_desc(handle: isize) -> Option<String> {
    if handle == 0 {
        return None;
    }
    let mut ptr: *mut u16 = std::ptr::null_mut();
    let hr = unsafe { GetThreadDescription(handle, &mut ptr) };
    if hr < 0 || ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 && len < 256 {
            len += 1;
        }
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(ptr, len) });
    unsafe { LocalFree(ptr as *mut c_void) };
    let clean = s.replace(['\t', '\n', '\r'], " ").trim().to_string();
    (!clean.is_empty()).then_some(clean)
}

fn thread_name_for(idx: usize, tid: u32) -> String {
    if idx == OVERFLOW_SLOT && tid == u32::MAX {
        return "overflow".into();
    }
    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;
    let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
    if h != 0 {
        let name = read_thread_desc(h);
        unsafe { CloseHandle(h) };
        if let Some(n) = name {
            return n;
        }
    }
    if let Ok(g) = THREAD_NAMES.lock() {
        if let Some(v) = g.as_ref() {
            if let Some(n) = v.get(idx) {
                if !n.is_empty() {
                    return n.clone();
                }
            }
        }
    }
    format!("tid-{tid}")
}

#[cold]
fn register_thread_slot() -> usize {
    let tid = unsafe { GetCurrentThreadId() };
    let raw = THREAD_COUNT.fetch_add(1, AcqRel);
    let idx = if raw < OVERFLOW_SLOT { raw } else { OVERFLOW_SLOT };
    if idx < OVERFLOW_SLOT {
        THREADS[idx].tid.store(tid, Release);
        let name = read_thread_desc(unsafe { GetCurrentThread() }).unwrap_or_default();
        let mut g = THREAD_NAMES.lock().unwrap_or_else(|e| e.into_inner());
        let v = g.get_or_insert_with(|| vec![String::new(); MAX_THREADS]);
        v[idx] = name;
    } else {
        THREADS[OVERFLOW_SLOT].tid.store(u32::MAX, Release);
    }
    idx
}

struct TlsState {
    slot: Cell<usize>, // usize::MAX = unregistered
    copy_n: Cell<u64>,
    make_n: Cell<u64>,
    vc_n: Cell<u64>,
    forget_n: Cell<u64>,
    in_heaps_n: Cell<u64>,
    /// True while timing an outer whole call (`CopyWhole` or `Make*`): suppresses inner timers.
    in_outer_whole: Cell<bool>,
    /// True while inside `copy_record` (so `copy_descriptor` knows it was entered from `copy_record`).
    in_copy_record: Cell<bool>,
    /// True on `(copy_n & 63) == 32`: sub-parts inside `copy_descriptor` time themselves.
    sample_copy_parts: Cell<bool>,
    /// Deferred 1-in-64 sample flags when a sub-part hit its phase inside an outer whole sample.
    pending_vc_sample: Cell<bool>,
    pending_forget_sample: Cell<bool>,
    pending_in_heaps_sample: Cell<bool>,
    /// D4 caller context (`origin`, `va`) pushed by view makers / `Views::twin`.
    d4_origin: Cell<u8>,
    d4_va: Cell<u64>,
    /// True while inside `Views::twin` (so `viewcache` does not overwrite `last_view_id`).
    in_twin: Cell<bool>,
    /// D5 view identity produced by the most recent non-twin `viewcache::view` on this thread.
    last_view_id: Cell<u64>,
    /// Deferred D5 view-ID commit handle when inside a timed `MakeGuard` so `d5_heap_shard` mutex
    /// work is executed AFTER `MakeGuard` stops its QPC timer.
    deferred_commit_game: Cell<usize>,
}

impl TlsState {
    const fn new() -> Self {
        Self {
            slot: Cell::new(usize::MAX),
            copy_n: Cell::new(0),
            make_n: Cell::new(0),
            vc_n: Cell::new(0),
            forget_n: Cell::new(0),
            in_heaps_n: Cell::new(0),
            in_outer_whole: Cell::new(false),
            in_copy_record: Cell::new(false),
            sample_copy_parts: Cell::new(false),
            pending_vc_sample: Cell::new(false),
            pending_forget_sample: Cell::new(false),
            pending_in_heaps_sample: Cell::new(false),
            d4_origin: Cell::new(ViewOrigin::Other as u8),
            d4_va: Cell::new(0),
            in_twin: Cell::new(false),
            last_view_id: Cell::new(0),
            deferred_commit_game: Cell::new(0),
        }
    }

    #[inline(always)]
    fn slot_idx(&self) -> usize {
        let s = self.slot.get();
        if s != usize::MAX {
            return s;
        }
        let s = register_thread_slot();
        self.slot.set(s);
        s
    }
}

thread_local! {
    static TLS: TlsState = const { TlsState::new() };
}

#[inline(always)]
fn add_part(part: Part, calls: u64, scaled_ticks: u64) {
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        let slot = &THREADS[idx];
        ThreadSlot::add_stat(idx, &slot.calls[part as usize], calls);
        if scaled_ticks > 0 {
            ThreadSlot::add_stat(idx, &slot.ticks[part as usize], scaled_ticks);
        }
    });
}

#[inline(always)]
pub(crate) fn record_exact_ticks(part: Part, dt_ticks: u64) {
    add_part(part, 1, dt_ticks);
}

#[inline(always)]
pub(crate) fn record_sampled_ticks(part: Part, dt_ticks: u64) {
    add_part(part, 0, dt_ticks.saturating_mul(part_scale(part)));
}

#[inline(always)]
pub(crate) fn count_part_call(part: Part) {
    add_part(part, 1, 0);
}

// --- Copy guards (`copy_record` / `copy_descriptor`) -------------------------------------------

pub(crate) struct CopyOuterGuard {
    active: bool,
    outer_t0: u64,
    prev_in_copy: bool,
    prev_outer: bool,
    prev_parts: bool,
}

impl CopyOuterGuard {
    #[inline(always)]
    pub(crate) fn disabled() -> Self {
        Self { active: false, outer_t0: 0, prev_in_copy: false, prev_outer: false, prev_parts: false }
    }
}

/// Begin D1 sampling for `copy_record` (or direct `copy_descriptor` when not inside `copy_record`).
#[inline]
pub(crate) fn enter_copy(from_record: bool) -> CopyOuterGuard {
    if !on() {
        return CopyOuterGuard::disabled();
    }
    TLS.with(|tls| {
        if !from_record && tls.in_copy_record.get() {
            return CopyOuterGuard::disabled();
        }
        let n = tls.copy_n.get();
        tls.copy_n.set(n.wrapping_add(1));
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].calls[Part::CopyWhole as usize], 1);
        let phase = n & 63;
        let prev_in_copy = tls.in_copy_record.replace(true);
        let prev_outer = tls.in_outer_whole.get();
        let prev_parts = tls.sample_copy_parts.get();
        let outer_t0 = if phase == 0 {
            tls.in_outer_whole.set(true);
            tls.sample_copy_parts.set(false);
            host::frames::qpc()
        } else {
            tls.sample_copy_parts.set(phase == 32 && !prev_outer);
            0
        };
        CopyOuterGuard { active: true, outer_t0, prev_in_copy, prev_outer, prev_parts }
    })
}

impl CopyOuterGuard {
    /// Stop the `CopyWhole` timer before post-copy D5 bookkeeping so D5 never inflates D1.
    #[inline]
    pub(crate) fn finish(mut self) {
        self.finish_inner();
    }

    #[inline]
    fn finish_inner(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        if self.outer_t0 != 0 {
            let dt = host::frames::qpc().saturating_sub(self.outer_t0);
            add_part(Part::CopyWhole, 0, dt.saturating_mul(64));
        }
        TLS.with(|tls| {
            tls.in_copy_record.set(self.prev_in_copy);
            tls.in_outer_whole.set(self.prev_outer);
            tls.sample_copy_parts.set(self.prev_parts);
        });
    }
}

impl Drop for CopyOuterGuard {
    #[inline]
    fn drop(&mut self) {
        self.finish_inner();
    }
}

/// Whether this thread is currently sampling copy sub-parts (`(copy_n & 63) == 32`).
#[inline(always)]
pub(crate) fn sampling_copy_parts() -> bool {
    if !on() {
        return false;
    }
    TLS.with(|tls| tls.sample_copy_parts.get())
}

/// Record a sub-part inside `copy_descriptor` (call counted unconditionally under `diag`,
/// timed when `sampling_copy_parts()` is true).
#[inline(always)]
pub(crate) fn copy_sub_begin(part: Part) -> Option<u64> {
    if !on() {
        return None;
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].calls[part as usize], 1);
        tls.sample_copy_parts.get().then(host::frames::qpc)
    })
}

#[inline(always)]
pub(crate) fn copy_sub_end(part: Part, t0: Option<u64>) {
    if let Some(t0) = t0 {
        let dt = host::frames::qpc().saturating_sub(t0);
        add_part(part, 0, dt.saturating_mul(64));
    }
}

/// Standalone 1-in-64 sampling for `o3::forget_view` (phase 16, deferred if inside outer whole).
#[inline(always)]
pub(crate) fn forget_view_begin() -> Option<u64> {
    if !on() {
        return None;
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].calls[Part::O3ForgetView as usize], 1);
        let n = tls.forget_n.get();
        tls.forget_n.set(n.wrapping_add(1));
        let hit = (n & 63) == 16;
        if tls.in_outer_whole.get() {
            if hit {
                tls.pending_forget_sample.set(true);
            }
            return None;
        }
        if hit || tls.pending_forget_sample.replace(false) {
            Some(host::frames::qpc())
        } else {
            None
        }
    })
}

#[inline(always)]
pub(crate) fn forget_view_end(t0: Option<u64>) {
    if let Some(t0) = t0 {
        let dt = host::frames::qpc().saturating_sub(t0);
        add_part(Part::O3ForgetView, 0, dt.saturating_mul(64));
    }
}

/// Standalone 1-in-64 sampling for `in_heaps` (counts every call; times on copy-parts phase when
/// inside `copy_descriptor`, or its own phase 24 outside `copy_descriptor`).
#[inline(always)]
pub(crate) fn in_heaps_begin() -> Option<u64> {
    if !on() {
        return None;
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].calls[Part::InHeaps as usize], 1);
        if tls.in_copy_record.get() {
            return tls.sample_copy_parts.get().then(host::frames::qpc);
        }
        let n = tls.in_heaps_n.get();
        tls.in_heaps_n.set(n.wrapping_add(1));
        let hit = (n & 63) == 24;
        if tls.in_outer_whole.get() {
            if hit {
                tls.pending_in_heaps_sample.set(true);
            }
            return None;
        }
        if hit || tls.pending_in_heaps_sample.replace(false) {
            Some(host::frames::qpc())
        } else {
            None
        }
    })
}

#[inline(always)]
pub(crate) fn in_heaps_end(t0: Option<u64>) {
    if let Some(t0) = t0 {
        let dt = host::frames::qpc().saturating_sub(t0);
        add_part(Part::InHeaps, 0, dt.saturating_mul(64));
    }
}

// --- View maker guards & D4 origin context -----------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ViewOrigin {
    SrvAt = 0,
    UavAt = 1,
    Cbv = 2,
    Srv = 3,
    Uav = 4,
    RawTwin = 5,
    Other = 6,
}

const ORIGIN_COUNT: usize = 7;
const ORIGIN_NAMES: [&str; ORIGIN_COUNT] = ["srv_at", "uav_at", "cbv", "srv", "uav", "raw_twin", "other"];

pub(crate) struct MakeGuard {
    active: bool,
    part: Part,
    t0: u64,
    prev_outer: bool,
    prev_origin: u8,
    prev_va: u64,
}

impl MakeGuard {
    #[inline(always)]
    pub(crate) fn disabled() -> Self {
        Self {
            active: false,
            part: Part::MakeSrvAt,
            t0: 0,
            prev_outer: false,
            prev_origin: ViewOrigin::Other as u8,
            prev_va: 0,
        }
    }
}

/// Guard for view makers (`dev_view_at`, `dev_uav_at`, `dev_create_cbv/srv/uav`):
/// declares BEFORE `Shown` so `MakeGuard::drop` runs AFTER `Shown::drop` (`publish`).
#[inline]
pub(crate) fn enter_make(part: Part, origin: ViewOrigin) -> MakeGuard {
    if !on() {
        return MakeGuard::disabled();
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].calls[part as usize], 1);
        let n = tls.make_n.get();
        tls.make_n.set(n.wrapping_add(1));
        let prev_outer = tls.in_outer_whole.get();
        let prev_origin = tls.d4_origin.replace(origin as u8);
        let prev_va = tls.d4_va.replace(0);
        tls.last_view_id.set(0);
        let t0 = if (n & 63) == 0 && !prev_outer {
            tls.in_outer_whole.set(true);
            host::frames::qpc()
        } else {
            0
        };
        MakeGuard { active: true, part, t0, prev_outer, prev_origin, prev_va }
    })
}

/// Set the game virtual address of the current view maker for D4 memory-class attribution.
#[inline(always)]
pub(crate) fn set_make_va(va: u64) {
    if !on() {
        return;
    }
    TLS.with(|tls| tls.d4_va.set(va));
}

impl Drop for MakeGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if self.t0 != 0 {
            let dt = host::frames::qpc().saturating_sub(self.t0);
            add_part(self.part, 0, dt.saturating_mul(64));
        }
        let deferred = TLS.with(|tls| {
            tls.in_outer_whole.set(self.prev_outer);
            tls.d4_origin.set(self.prev_origin);
            tls.d4_va.set(self.prev_va);
            tls.deferred_commit_game.replace(0)
        });
        if deferred != 0 {
            commit_made_view_id_now(deferred);
        }
    }
}

/// Push `RawTwin` origin for D4 and suppress `last_view_id` clobber while making a raw twin.
pub(crate) struct TwinScope {
    active: bool,
    prev_origin: u8,
    prev_va: u64,
    prev_in_twin: bool,
}

#[inline]
pub(crate) fn enter_twin_scope(va: u64) -> TwinScope {
    if !on() {
        return TwinScope { active: false, prev_origin: 0, prev_va: 0, prev_in_twin: false };
    }
    TLS.with(|tls| TwinScope {
        active: true,
        prev_origin: tls.d4_origin.replace(ViewOrigin::RawTwin as u8),
        prev_va: tls.d4_va.replace(va),
        prev_in_twin: tls.in_twin.replace(true),
    })
}

impl Drop for TwinScope {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        TLS.with(|tls| {
            tls.d4_origin.set(self.prev_origin);
            tls.d4_va.set(self.prev_va);
            tls.in_twin.set(self.prev_in_twin);
        });
    }
}

/// Decide whether this `viewcache::view` call should time itself (phase 48, deferred if inside outer whole).
#[inline(always)]
pub(crate) fn vc_should_sample() -> bool {
    if !on() {
        return false;
    }
    TLS.with(|tls| {
        let n = tls.vc_n.get();
        tls.vc_n.set(n.wrapping_add(1));
        let hit = (n & 63) == 48;
        if tls.in_outer_whole.get() {
            if hit {
                tls.pending_vc_sample.set(true);
            }
            return false;
        }
        hit || tls.pending_vc_sample.replace(false)
    })
}

// --- D2 counters -------------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn count_copy_endpoints(src: EndpointKind, dst: EndpointKind) {
    if !on() {
        return;
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].copy_matrix[src as usize][dst as usize], 1);
    });
}

#[inline(always)]
pub(crate) fn count_twin_clone() {
    if !on() {
        return;
    }
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        ThreadSlot::add_stat(idx, &THREADS[idx].twin_clones, 1);
    });
}

// --- Viewcache sweeps (H6) ---------------------------------------------------------------------

struct SweepEvent {
    present: u64,
    us: u64,
    freed: u64,
    kept: u64,
}

static SWEEPS: Mutex<Vec<SweepEvent>> = Mutex::new(Vec::new());

pub(crate) fn record_sweep(present: u64, dt_ticks: u64, freed: u64, kept: u64) {
    if !on() {
        return;
    }
    record_exact_ticks(Part::VcSweep, dt_ticks);
    let us = (dt_ticks as f64 * host::frames::ms_per_tick() * 1000.0).round() as u64;
    let mut g = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
    let n = g.len();
    g.push(SweepEvent { present, us, freed, kept });
    drop(g);
    if n < 8 || us >= 500 {
        host::log!("gfx descdiag: viewcache sweep at present {present}: {:.3} ms (freed {freed}, kept {kept})", us as f64 / 1000.0);
    }
}

// --- D4: View-cache miss breakdown & evicted-key filter ----------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ViewShape {
    Buf = 0,
    Tex = 1,
    Null = 2,
}

const SHAPE_COUNT: usize = 3;
const SHAPE_NAMES: [&str; SHAPE_COUNT] = ["buf", "tex", "null"];
const MEM_CLASS_SLOTS: usize = mem::CLASS_COUNT + 2; // 0..CLASS_COUNT = mem classes, CLASS_COUNT = other, +1 = null
const TAG_COUNT: usize = ORIGIN_COUNT * SHAPE_COUNT * MEM_CLASS_SLOTS;

const EVICT_FILTER_BITS: usize = 1 << 22; // 2^22 bits = 512 KiB
const EVICT_FILTER_WORDS: usize = EVICT_FILTER_BITS / 64;

struct VcTagStats {
    hits: AtomicU64,
    misses_new: AtomicU64,
    misses_came_back: AtomicU64,
    evict_1: AtomicU64,
    evict_2_8: AtomicU64,
    evict_9_64: AtomicU64,
    evict_gt64: AtomicU64,
}

impl VcTagStats {
    fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses_new: AtomicU64::new(0),
            misses_came_back: AtomicU64::new(0),
            evict_1: AtomicU64::new(0),
            evict_2_8: AtomicU64::new(0),
            evict_9_64: AtomicU64::new(0),
            evict_gt64: AtomicU64::new(0),
        }
    }
}

struct VcDiagState {
    evicted_bits: Box<[AtomicU64]>,
    tags: Box<[VcTagStats]>,
}

static VC_DIAG: OnceLock<VcDiagState> = OnceLock::new();

fn vc_diag() -> &'static VcDiagState {
    VC_DIAG.get_or_init(|| VcDiagState {
        evicted_bits: (0..EVICT_FILTER_WORDS).map(|_| AtomicU64::new(0)).collect(),
        tags: (0..TAG_COUNT).map(|_| VcTagStats::new()).collect(),
    })
}

fn mem_class_label(idx: usize) -> &'static str {
    if idx < mem::CLASS_COUNT {
        mem::class_name(idx)
    } else if idx == mem::CLASS_COUNT {
        "other"
    } else {
        "null"
    }
}

/// Build the compact D4 tag `(origin, shape, mem_class)` for the current thread's view creation.
#[inline]
pub(crate) fn current_vc_tag(shape: ViewShape, is_null: bool) -> u16 {
    let (origin, va) = TLS.with(|tls| (tls.d4_origin.get() as usize, tls.d4_va.get()));
    let mem_cls = if is_null || shape == ViewShape::Null {
        mem::CLASS_COUNT + 1
    } else if va != 0 {
        mem::class_index_at(va as usize) as usize
    } else {
        mem::CLASS_COUNT
    };
    let origin = origin.min(ORIGIN_COUNT - 1);
    let sh = shape as usize;
    ((origin * SHAPE_COUNT + sh) * MEM_CLASS_SLOTS + mem_cls.min(MEM_CLASS_SLOTS - 1)) as u16
}

fn unpack_vc_tag(tag: u16) -> (&'static str, &'static str, &'static str) {
    let t = (tag as usize).min(TAG_COUNT - 1);
    let mem_cls = t % MEM_CLASS_SLOTS;
    let rem = t / MEM_CLASS_SLOTS;
    let sh = rem % SHAPE_COUNT;
    let origin = rem / SHAPE_COUNT;
    (ORIGIN_NAMES[origin], SHAPE_NAMES[sh], mem_class_label(mem_cls))
}

#[inline]
pub(crate) fn vc_note_hit(tag: u16) {
    if !on() {
        return;
    }
    let st = vc_diag();
    if let Some(s) = st.tags.get(tag as usize) {
        s.hits.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn vc_note_miss(tag: u16, key_hash: u64) {
    if !on() {
        return;
    }
    let st = vc_diag();
    let bit = (key_hash as usize) & (EVICT_FILTER_BITS - 1);
    let came_back = (st.evicted_bits[bit >> 6].load(Relaxed) & (1u64 << (bit & 63))) != 0;
    if let Some(s) = st.tags.get(tag as usize) {
        if came_back {
            s.misses_came_back.fetch_add(1, Relaxed);
        } else {
            s.misses_new.fetch_add(1, Relaxed);
        }
    }
}

#[inline]
pub(crate) fn vc_note_evict(tag: u16, key_hash: u64, uses: u32) {
    if !on() {
        return;
    }
    let st = vc_diag();
    let bit = (key_hash as usize) & (EVICT_FILTER_BITS - 1);
    st.evicted_bits[bit >> 6].fetch_or(1u64 << (bit & 63), Relaxed);
    if let Some(s) = st.tags.get(tag as usize) {
        match uses {
            0..=1 => { s.evict_1.fetch_add(1, Relaxed); }
            2..=8 => { s.evict_2_8.fetch_add(1, Relaxed); }
            9..=64 => { s.evict_9_64.fetch_add(1, Relaxed); }
            _ => { s.evict_gt64.fetch_add(1, Relaxed); }
        }
    }
}

// --- D5: Redundant copy & twin identity tracking -----------------------------------------------

const D5_HEAP_SHARDS: usize = 64;
type D5HeapMap = HashMap<usize, u64, BuildHasherDefault<HandleHasher>>;

struct D5State {
    slot_ids: Box<[AtomicU64]>,
    twin_sigs: Box<[AtomicU64]>,
    heap_ids: [Mutex<D5HeapMap>; D5_HEAP_SHARDS],
}

static D5: OnceLock<D5State> = OnceLock::new();

fn d5() -> &'static D5State {
    D5.get_or_init(|| {
        let n = crate::views::host_slots() as usize;
        D5State {
            slot_ids: (0..n).map(|_| AtomicU64::new(0)).collect(),
            twin_sigs: (0..n).map(|_| AtomicU64::new(0)).collect(),
            heap_ids: std::array::from_fn(|_| Mutex::new(HashMap::with_hasher(BuildHasherDefault::new()))),
        }
    })
}

#[inline]
fn d5_heap_shard(game: usize) -> usize {
    let mut h = HandleHasher::default();
    h.write_usize(game);
    ((h.finish() >> 24) as usize) & (D5_HEAP_SHARDS - 1)
}

#[inline]
pub(crate) fn set_last_view_id(id: u64) {
    if !on() {
        return;
    }
    TLS.with(|tls| {
        if !tls.in_twin.get() {
            tls.last_view_id.set(id);
        }
    });
}

#[inline]
pub(crate) fn commit_made_view_id(game: usize) {
    if !on() {
        return;
    }
    let defer = TLS.with(|tls| {
        if tls.in_outer_whole.get() {
            tls.deferred_commit_game.set(game);
            true
        } else {
            false
        }
    });
    if !defer {
        commit_made_view_id_now(game);
    }
}

#[inline]
fn commit_made_view_id_now(game: usize) {
    let id = TLS.with(|tls| tls.last_view_id.replace(0));
    if id == 0 {
        return;
    }
    let hs = crate::views::get().and_then(|v| v.slot_at(game));
    d5_write_id(game, hs, id);
}

#[inline]
fn d5_read_id(game: usize, hs: Option<u32>) -> u64 {
    let st = d5();
    if let Some(h) = hs {
        st.slot_ids.get(h as usize).map_or(0, |a| a.load(Relaxed))
    } else {
        st.heap_ids[d5_heap_shard(game)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&game)
            .copied()
            .unwrap_or(0)
    }
}

#[inline]
fn d5_write_id(game: usize, hs: Option<u32>, id: u64) {
    let st = d5();
    if let Some(h) = hs {
        if let Some(a) = st.slot_ids.get(h as usize) {
            a.store(id, Relaxed);
        }
    } else {
        let mut g = st.heap_ids[d5_heap_shard(game)].lock().unwrap_or_else(|e| e.into_inner());
        if id == 0 {
            g.remove(&game);
        } else {
            g.insert(game, id);
        }
    }
}

/// Record a descriptor copy `src -> dst` for D5 identity comparison (called AFTER D1 CopyWhole stops).
#[inline]
pub(crate) fn d5_note_copy(dst: usize, dst_hs: Option<u32>, src: usize, src_hs: Option<u32>) {
    if !on() {
        return;
    }
    let src_id = d5_read_id(src, src_hs);
    let dst_prev = d5_read_id(dst, dst_hs);
    let same = src_id != 0 && src_id == dst_prev;
    d5_write_id(dst, dst_hs, src_id);
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        let slot = &THREADS[idx];
        ThreadSlot::add_stat(idx, &slot.d5_copy_total, 1);
        if same {
            ThreadSlot::add_stat(idx, &slot.d5_copy_same, 1);
            if dst_hs.is_some() {
                ThreadSlot::add_stat(idx, &slot.d5_copy_same_table, 1);
            }
        }
    });
}

/// Carry view identity on `CopyDescriptorsSimple` (not counted in `copy_record` D5 totals).
#[inline]
pub(crate) fn d5_carry_only(dst: usize, src: usize) {
    if !on() {
        return;
    }
    let v = crate::views::get();
    let src_hs = v.and_then(|v| v.slot_at(src));
    let dst_hs = v.and_then(|v| v.slot_at(dst));
    let id = d5_read_id(src, src_hs);
    d5_write_id(dst, dst_hs, id);
}

#[inline]
fn twin_sig_hash(res_raw: usize, first: u64, n: u32, rem: u32, uav: bool) -> u64 {
    let mut h = (res_raw as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= first.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let packed = ((n as u64) << 32) | ((rem as u64) << 1) | (uav as u64);
    h ^= packed;
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let out = h ^ (h >> 31);
    if out == 0 { 1 } else { out }
}

/// Record a raw twin make at twin host slot `th` for D5 (lock-free single atomic swap).
#[inline]
pub(crate) fn d5_note_twin(th: u32, res_raw: usize, first: u64, n: u32, rem: u32, uav: bool) {
    if !on() {
        return;
    }
    let sig = twin_sig_hash(res_raw, first, n, rem, uav);
    let prev = d5().twin_sigs.get(th as usize).map_or(0, |a| a.swap(sig, Relaxed));
    TLS.with(|tls| {
        let idx = tls.slot_idx();
        let slot = &THREADS[idx];
        ThreadSlot::add_stat(idx, &slot.d5_twin_total, 1);
        if prev == sig {
            ThreadSlot::add_stat(idx, &slot.d5_twin_same, 1);
        }
    });
}

#[inline]
pub(crate) fn d5_clear_twin(th: u32) {
    if !on() {
        return;
    }
    if let Some(a) = d5().twin_sigs.get(th as usize) {
        a.store(0, Relaxed);
    }
}

// --- Per-frame flush to `host::frames` (`<run>.slow-frames.tsv`) -------------------------------

struct FramePrev {
    copy: [u64; MAX_THREADS],
    make: [u64; MAX_THREADS],
    o3: [u64; MAX_THREADS],
    sweep: [u64; MAX_THREADS],
}

static FRAME_PREV: Mutex<FramePrev> = Mutex::new(FramePrev {
    copy: [0; MAX_THREADS],
    make: [0; MAX_THREADS],
    o3: [0; MAX_THREADS],
    sweep: [0; MAX_THREADS],
});

/// Called once per present right before `host::frames::present_called()` (one Relaxed load when off).
#[inline]
pub(crate) fn flush_frame_to_host() {
    if !on() {
        return;
    }
    let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
    if active == 0 {
        return;
    }
    let mut prev = FRAME_PREV.lock().unwrap_or_else(|e| e.into_inner());
    let mut sum_copy = 0u64;
    let mut sum_make = 0u64;
    let mut sum_o3 = 0u64;
    let mut sum_sweep = 0u64;
    let mut max_thr = 0u64;
    let mut max_tid = 0u32;
    for i in 0..active {
        let s = &THREADS[i];
        let c_now = s.ticks[Part::CopyWhole as usize].load(Relaxed);
        let m_now = s.ticks[Part::MakeSrvAt as usize].load(Relaxed)
            .wrapping_add(s.ticks[Part::MakeUavAt as usize].load(Relaxed))
            .wrapping_add(s.ticks[Part::MakeCbv as usize].load(Relaxed))
            .wrapping_add(s.ticks[Part::MakeSrv as usize].load(Relaxed))
            .wrapping_add(s.ticks[Part::MakeUav as usize].load(Relaxed));
        let o3_now = s.ticks[Part::O3CarryView as usize].load(Relaxed)
            .wrapping_add(s.ticks[Part::O3ForgetView as usize].load(Relaxed));
        let sw_now = s.ticks[Part::VcSweep as usize].load(Relaxed);

        let dc = c_now.wrapping_sub(prev.copy[i]);
        let dm = m_now.wrapping_sub(prev.make[i]);
        let do3 = o3_now.wrapping_sub(prev.o3[i]);
        let dsw = sw_now.wrapping_sub(prev.sweep[i]);
        prev.copy[i] = c_now;
        prev.make[i] = m_now;
        prev.o3[i] = o3_now;
        prev.sweep[i] = sw_now;

        sum_copy = sum_copy.saturating_add(dc);
        sum_make = sum_make.saturating_add(dm);
        sum_o3 = sum_o3.saturating_add(do3);
        sum_sweep = sum_sweep.saturating_add(dsw);
        // Outer non-overlapping descriptor work on thread `i` in this frame.
        let thr_tot = dc.saturating_add(dm).saturating_add(dsw);
        if thr_tot > max_thr {
            max_thr = thr_tot;
            max_tid = s.tid.load(Relaxed);
        }
    }
    drop(prev);
    let us_per_tick = host::frames::ms_per_tick() * 1000.0;
    let to_us = |t: u64| (t as f64 * us_per_tick).round() as u64;
    host::frames::note_desc_frame_us(
        to_us(sum_copy),
        to_us(sum_make),
        to_us(sum_o3),
        to_us(sum_sweep),
        to_us(max_thr),
        max_tid,
    );
}

// --- 1-second log reporter & exit TSV writers --------------------------------------------------

#[cfg(not(test))]
fn spawn_second_reporter() {
    std::thread::spawn(|| {
        let mut sec = 0u64;
        let mut prev_ticks = [[0u64; NUM_PARTS]; MAX_THREADS];
        let mut prev_calls = [[0u64; NUM_PARTS]; MAX_THREADS];
        let mut prev_presents = host::meter::presents();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            sec += 1;
            let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
            let presents_now = host::meter::presents();
            let d_frames = presents_now.saturating_sub(prev_presents).max(1) as f64;
            prev_presents = presents_now;
            let mut part_ticks = [0u64; NUM_PARTS];
            let mut part_calls = [0u64; NUM_PARTS];
            let mut top_thr: Vec<(u64, usize, u32)> = Vec::new();
            for i in 0..active {
                let s = &THREADS[i];
                let mut thr_outer = 0u64;
                for p in 0..NUM_PARTS {
                    let t_now = s.ticks[p].load(Relaxed);
                    let c_now = s.calls[p].load(Relaxed);
                    let dt = t_now.wrapping_sub(prev_ticks[i][p]);
                    let dc = c_now.wrapping_sub(prev_calls[i][p]);
                    prev_ticks[i][p] = t_now;
                    prev_calls[i][p] = c_now;
                    part_ticks[p] = part_ticks[p].saturating_add(dt);
                    part_calls[p] = part_calls[p].saturating_add(dc);
                    if matches!(p, 0 | 15 | 16 | 17 | 18 | 19 | 20) {
                        thr_outer = thr_outer.saturating_add(dt);
                    }
                }
                if thr_outer > 0 {
                    top_thr.push((thr_outer, i, s.tid.load(Relaxed)));
                }
            }
            let cp_calls = part_calls[Part::CopyWhole as usize];
            let mk_calls = part_calls[Part::MakeSrvAt as usize]
                + part_calls[Part::MakeUavAt as usize]
                + part_calls[Part::MakeCbv as usize]
                + part_calls[Part::MakeSrv as usize]
                + part_calls[Part::MakeUav as usize];
            if cp_calls == 0 && mk_calls == 0 {
                continue;
            }
            let mpt = host::frames::ms_per_tick();
            let ms = |t: u64| t as f64 * mpt;
            let us_f = |t: u64| t as f64 * mpt * 1000.0 / d_frames;
            top_thr.sort_by(|a, b| b.0.cmp(&a.0));
            let thr_str: Vec<String> = top_thr
                .iter()
                .take(4)
                .map(|&(t, i, tid)| format!("{}={:.2}ms/f", thread_name_for(i, tid), ms(t) / d_frames))
                .collect();
            host::log!(
                "gfx desc sec {sec}: frames={:.0} copy={} ({:.0}us/f) make={} ({:.0}us/f: srv_at={:.0} uav_at={:.0} cbv={:.0}) o3={:.0}us/f sweep={:.2}ms | copy parts us/f: mir={:.0} pend={:.0} o3c={:.0} twin_c={:.0} pub={:.0} twin={:.0} sr={:.0} sw={:.0} hp={:.0} | top threads: {}",
                d_frames,
                cp_calls,
                us_f(part_ticks[Part::CopyWhole as usize]),
                mk_calls,
                us_f(
                    part_ticks[Part::MakeSrvAt as usize]
                        + part_ticks[Part::MakeUavAt as usize]
                        + part_ticks[Part::MakeCbv as usize]
                        + part_ticks[Part::MakeSrv as usize]
                        + part_ticks[Part::MakeUav as usize]
                ),
                us_f(part_ticks[Part::MakeSrvAt as usize]),
                us_f(part_ticks[Part::MakeUavAt as usize]),
                us_f(part_ticks[Part::MakeCbv as usize]),
                us_f(part_ticks[Part::O3CarryView as usize] + part_ticks[Part::O3ForgetView as usize]),
                ms(part_ticks[Part::VcSweep as usize]),
                us_f(part_ticks[Part::CopyMirror as usize]),
                us_f(part_ticks[Part::PendingCarry as usize]),
                us_f(part_ticks[Part::O3CarryView as usize]),
                us_f(part_ticks[Part::CarryTwin as usize]),
                us_f(part_ticks[Part::PublishNoTwin as usize]),
                us_f(part_ticks[Part::ViewsTwin as usize]),
                us_f(part_ticks[Part::SideRead as usize]),
                us_f(part_ticks[Part::SideWrite as usize]),
                us_f(part_ticks[Part::InHeaps as usize]),
                thr_str.join(", "),
            );
        }
    });
}

fn write_reports() {
    static WRITTEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WRITTEN.swap(true, AcqRel) {
        return;
    }
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let dir = host::paths::logs_dir();
    let _ = std::fs::create_dir_all(&dir);

    let mut desc_path = dir.join(&run);
    desc_path.as_mut_os_string().push(".desc.tsv");
    write_desc_tsv(&desc_path);

    let mut vc_path = dir.join(&run);
    vc_path.as_mut_os_string().push(".viewcache.tsv");
    write_viewcache_tsv(&vc_path);
}

fn write_desc_tsv(path: &std::path::Path) {
    let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
    let npt = host::frames::ns_per_tick();
    let presents = host::meter::presents().max(1) as f64;

    let mut names: Vec<String> = Vec::with_capacity(active);
    for i in 0..active {
        names.push(thread_name_for(i, THREADS[i].tid.load(Relaxed)));
    }

    let mut part_calls = [0u64; NUM_PARTS];
    let mut part_ns = [0f64; NUM_PARTS];
    let mut matrix = [[0u64; 3]; 3];
    let mut twin_clones = 0u64;
    let mut d5_cp_tot = 0u64;
    let mut d5_cp_same = 0u64;
    let mut d5_cp_same_tbl = 0u64;
    let mut d5_tw_tot = 0u64;
    let mut d5_tw_same = 0u64;

    let mut out = String::from("scope\tpart\ttid\tthread\tcalls\tsampled_ns\tns_per_call\tus_per_present\n");

    // Per-(part, thread) rows
    for p in 0..NUM_PARTS {
        for i in 0..active {
            let calls = THREADS[i].calls[p].load(Relaxed);
            let ticks = THREADS[i].ticks[p].load(Relaxed);
            if calls == 0 && ticks == 0 {
                continue;
            }
            let ns = ticks as f64 * npt;
            part_calls[p] += calls;
            part_ns[p] += ns;
            let ns_per = if calls > 0 { ns / calls as f64 } else { 0.0 };
            out.push_str(&format!(
                "thread_part\t{}\t{}\t{}\t{}\t{:.0}\t{:.1}\t{:.2}\n",
                PART_NAMES[p],
                THREADS[i].tid.load(Relaxed),
                names[i],
                calls,
                ns,
                ns_per,
                ns / 1000.0 / presents,
            ));
        }
    }

    // Aggregate per-part rows
    for p in 0..NUM_PARTS {
        if part_calls[p] == 0 && part_ns[p] == 0.0 {
            continue;
        }
        let ns_per = if part_calls[p] > 0 { part_ns[p] / part_calls[p] as f64 } else { 0.0 };
        out.push_str(&format!(
            "part_total\t{}\t0\tALL\t{}\t{:.0}\t{:.1}\t{:.2}\n",
            PART_NAMES[p],
            part_calls[p],
            part_ns[p],
            ns_per,
            part_ns[p] / 1000.0 / presents,
        ));
    }

    // Per-thread outer-work totals + D2/D5 aggregation
    let mut thr_outer_rank: Vec<(f64, u32, &str, f64, f64, f64)> = Vec::new();
    for i in 0..active {
        let s = &THREADS[i];
        for r in 0..3 {
            for c in 0..3 {
                matrix[r][c] += s.copy_matrix[r][c].load(Relaxed);
            }
        }
        twin_clones += s.twin_clones.load(Relaxed);
        d5_cp_tot += s.d5_copy_total.load(Relaxed);
        d5_cp_same += s.d5_copy_same.load(Relaxed);
        d5_cp_same_tbl += s.d5_copy_same_table.load(Relaxed);
        d5_tw_tot += s.d5_twin_total.load(Relaxed);
        d5_tw_same += s.d5_twin_same.load(Relaxed);

        let cp_ns = s.ticks[Part::CopyWhole as usize].load(Relaxed) as f64 * npt;
        let mk_ns = (s.ticks[Part::MakeSrvAt as usize].load(Relaxed)
            + s.ticks[Part::MakeUavAt as usize].load(Relaxed)
            + s.ticks[Part::MakeCbv as usize].load(Relaxed)
            + s.ticks[Part::MakeSrv as usize].load(Relaxed)
            + s.ticks[Part::MakeUav as usize].load(Relaxed)) as f64
            * npt;
        let sw_ns = s.ticks[Part::VcSweep as usize].load(Relaxed) as f64 * npt;
        let outer_ns = cp_ns + mk_ns + sw_ns;
        let outer_calls = s.calls[Part::CopyWhole as usize].load(Relaxed)
            + s.calls[Part::MakeSrvAt as usize].load(Relaxed)
            + s.calls[Part::MakeUavAt as usize].load(Relaxed)
            + s.calls[Part::MakeCbv as usize].load(Relaxed)
            + s.calls[Part::MakeSrv as usize].load(Relaxed)
            + s.calls[Part::MakeUav as usize].load(Relaxed)
            + s.calls[Part::VcSweep as usize].load(Relaxed);
        if outer_calls > 0 || outer_ns > 0.0 {
            let tid = s.tid.load(Relaxed);
            out.push_str(&format!(
                "thread_outer\tcopy+make+sweep\t{}\t{}\t{}\t{:.0}\t{:.1}\t{:.2}\n",
                tid,
                names[i],
                outer_calls,
                outer_ns,
                if outer_calls > 0 { outer_ns / outer_calls as f64 } else { 0.0 },
                outer_ns / 1000.0 / presents,
            ));
            thr_outer_rank.push((outer_ns, tid, names[i].as_str(), cp_ns, mk_ns, sw_ns));
        }
    }

    // D2: 3x3 copy matrix
    for r in 0..3 {
        for c in 0..3 {
            out.push_str(&format!(
                "d2_copy_matrix\t{}->{}\t0\tALL\t{}\t0\t0.0\t0.00\n",
                ENDPOINT_NAMES[r], ENDPOINT_NAMES[c], matrix[r][c]
            ));
        }
    }

    // D2: side-map per-heap and out-of-heap audit (precondition for I1)
    let side_keys = crate::views::side_keys_snapshot();
    let heaps = crate::heaps_snapshot();
    let tbl_bounds = crate::views::view_table_bounds();
    let mut per_heap = vec![0u64; heaps.len()];
    let mut in_table = 0u64;
    let mut out_of_heap = 0u64;
    for &k in &side_keys {
        if let Some((lo, hi)) = tbl_bounds {
            if k >= lo && k < hi {
                in_table += 1;
                continue;
            }
        }
        if let Some(hi_idx) = heaps.iter().position(|&(s, e, _)| k >= s && k < e) {
            per_heap[hi_idx] += 1;
        } else {
            out_of_heap += 1;
        }
    }
    out.push_str(&format!("d2_shape\theaps_len\t0\tALL\t{}\t0\t0.0\t0.00\n", heaps.len()));
    out.push_str(&format!("d2_shape\ttwin_clones\t0\tALL\t{twin_clones}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_shape\tside_live\t0\tALL\t{}\t0\t0.0\t0.00\n", side_keys.len()));
    out.push_str(&format!("d2_shape\tside_in_table\t0\tALL\t{in_table}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_shape\tside_out_of_heap\t0\tALL\t{out_of_heap}\t0\t0.0\t0.00\n"));
    for (idx, (&cnt, &(s, e, step))) in per_heap.iter().zip(&heaps).enumerate() {
        let cap = if step > 0 { (e - s) / step } else { 0 };
        out.push_str(&format!("d2_side_heap\theap_{idx}_cap_{cap}\t0\tALL\t{cnt}\t0\t0.0\t0.00\n"));
    }

    // D2: O3 view registry shape (Addendum 1)
    let (o3_live, o3_locks, o3_waits, o3_empty, o3_hits) = crate::o3::diag_counts();
    out.push_str(&format!("d2_o3\ttracked_live\t0\tALL\t{o3_live}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_o3\tview_locks\t0\tALL\t{o3_locks}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_o3\tview_waits\t0\tALL\t{o3_waits}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_o3\tview_empty\t0\tALL\t{o3_empty}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d2_o3\tfilter_hits\t0\tALL\t{o3_hits}\t0\t0.0\t0.00\n"));

    // D5: identity / no-op counts
    out.push_str(&format!("d5_noop\tcopy_total\t0\tALL\t{d5_cp_tot}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d5_noop\tcopy_same_id\t0\tALL\t{d5_cp_same}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d5_noop\tcopy_same_id_table_dst\t0\tALL\t{d5_cp_same_tbl}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d5_noop\ttwin_total\t0\tALL\t{d5_tw_tot}\t0\t0.0\t0.00\n"));
    out.push_str(&format!("d5_noop\ttwin_same_sig\t0\tALL\t{d5_tw_same}\t0\t0.0\t0.00\n"));

    // H6: per-sweep events
    let sweeps = SWEEPS.lock().unwrap_or_else(|e| e.into_inner());
    let mut max_sweep_us = 0u64;
    for sw in sweeps.iter() {
        max_sweep_us = max_sweep_us.max(sw.us);
        out.push_str(&format!(
            "sweep\tpresent_{}\t0\tALL\t{}\t{}\t0.0\t{:.2}\n",
            sw.present,
            sw.freed,
            sw.us.saturating_mul(1000),
            sw.kept as f64,
        ));
    }

    if let Err(e) = std::fs::write(path, out) {
        host::log!("gfx descdiag: {}: {e}", path.display());
    }

    // Concise summary to the log
    thr_outer_rank.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_t: Vec<String> = thr_outer_rank
        .iter()
        .take(5)
        .map(|&(ns, tid, nm, cp, mk, sw)| {
            format!(
                "{nm}({tid})={:.2}ms/f(cp={:.2},mk={:.2},sw={:.2})",
                ns / 1e6 / presents,
                cp / 1e6 / presents,
                mk / 1e6 / presents,
                sw / 1e6 / presents,
            )
        })
        .collect();
    let cp_same_pct = if d5_cp_tot > 0 { d5_cp_same as f64 * 100.0 / d5_cp_tot as f64 } else { 0.0 };
    let tw_same_pct = if d5_tw_tot > 0 { d5_tw_same as f64 * 100.0 / d5_tw_tot as f64 } else { 0.0 };
    host::log!(
        "gfx descdiag: summary ({:.0} presents): copy_record={} ({:.1} ns/call, {:.2} ms/f); sweeps={} (max {:.2} ms); heaps={} side_live={} side_out_of_heap={}; twin_clones={}; o3(live={} locks={} waits={} hits={}); D5 same copy={}/{} ({:.1}%, tbl={}), same twin={}/{} ({:.1}%); top threads: {}",
        presents,
        part_calls[Part::CopyWhole as usize],
        if part_calls[Part::CopyWhole as usize] > 0 { part_ns[Part::CopyWhole as usize] / part_calls[Part::CopyWhole as usize] as f64 } else { 0.0 },
        part_ns[Part::CopyWhole as usize] / 1e6 / presents,
        sweeps.len(),
        max_sweep_us as f64 / 1000.0,
        heaps.len(),
        side_keys.len(),
        out_of_heap,
        twin_clones,
        o3_live,
        o3_locks,
        o3_waits,
        o3_hits,
        d5_cp_same,
        d5_cp_tot,
        cp_same_pct,
        d5_cp_same_tbl,
        d5_tw_same,
        d5_tw_tot,
        tw_same_pct,
        top_t.join(", "),
    );
}

fn write_viewcache_tsv(path: &std::path::Path) {
    let Some(st) = VC_DIAG.get() else { return };
    struct Row {
        origin: &'static str,
        shape: &'static str,
        mem_class: &'static str,
        hits: u64,
        misses_new: u64,
        misses_back: u64,
        e1: u64,
        e2_8: u64,
        e9_64: u64,
        egt64: u64,
    }
    let mut rows = Vec::new();
    let (mut tot_hits, mut tot_new, mut tot_back, mut tot_e1, mut tot_ev) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for (idx, s) in st.tags.iter().enumerate() {
        let hits = s.hits.load(Relaxed);
        let misses_new = s.misses_new.load(Relaxed);
        let misses_back = s.misses_came_back.load(Relaxed);
        let e1 = s.evict_1.load(Relaxed);
        let e2_8 = s.evict_2_8.load(Relaxed);
        let e9_64 = s.evict_9_64.load(Relaxed);
        let egt64 = s.evict_gt64.load(Relaxed);
        if hits == 0 && misses_new == 0 && misses_back == 0 && e1 == 0 && e2_8 == 0 && e9_64 == 0 && egt64 == 0 {
            continue;
        }
        tot_hits += hits;
        tot_new += misses_new;
        tot_back += misses_back;
        tot_e1 += e1;
        tot_ev += e1 + e2_8 + e9_64 + egt64;
        let (origin, shape, mem_class) = unpack_vc_tag(idx as u16);
        rows.push(Row { origin, shape, mem_class, hits, misses_new, misses_back, e1, e2_8, e9_64, egt64 });
    }
    rows.sort_by(|a, b| (b.misses_new + b.misses_back).cmp(&(a.misses_new + a.misses_back)));

    let mut out = String::from(
        "origin\tshape\tmem_class\thits\tmisses_new\tmisses_came_back\tmiss_total\tcame_back_pct\tevict_1\tevict_2_8\tevict_9_64\tevict_gt64\tevict_total\tevict_1_pct\n",
    );
    for r in &rows {
        let miss_tot = r.misses_new + r.misses_back;
        let ev_tot = r.e1 + r.e2_8 + r.e9_64 + r.egt64;
        let back_pct = if miss_tot > 0 { r.misses_back as f64 * 100.0 / miss_tot as f64 } else { 0.0 };
        let e1_pct = if ev_tot > 0 { r.e1 as f64 * 100.0 / ev_tot as f64 } else { 0.0 };
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{:.1}\n",
            r.origin, r.shape, r.mem_class, r.hits, r.misses_new, r.misses_back, miss_tot, back_pct,
            r.e1, r.e2_8, r.e9_64, r.egt64, ev_tot, e1_pct,
        ));
    }
    if let Err(e) = std::fs::write(path, out) {
        host::log!("gfx descdiag: {}: {e}", path.display());
    }
    let tot_miss = tot_new + tot_back;
    host::log!(
        "gfx descdiag: viewcache D4: hits={tot_hits} misses={tot_miss} (new={tot_new}, came_back={tot_back} [{:.1}%]); evicted={tot_ev} (used_once={tot_e1} [{:.1}%])",
        if tot_miss > 0 { tot_back as f64 * 100.0 / tot_miss as f64 } else { 0.0 },
        if tot_ev > 0 { tot_e1 as f64 * 100.0 / tot_ev as f64 } else { 0.0 },
    );
}

// --- Test helpers ------------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_hooks {
    use super::*;

    pub(crate) struct EnableGuard(u8);
    impl Drop for EnableGuard {
        fn drop(&mut self) {
            DIAG_STATE.store(self.0, Release);
        }
    }

    pub(crate) fn force_enable() -> EnableGuard {
        let prev = DIAG_STATE.swap(2, AcqRel);
        EnableGuard(prev)
    }

    pub(crate) fn part_totals(part: Part) -> (u64, f64) {
        let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
        let npt = host::frames::ns_per_tick();
        let mut calls = 0u64;
        let mut ticks = 0u64;
        for i in 0..active {
            calls += THREADS[i].calls[part as usize].load(Relaxed);
            ticks += THREADS[i].ticks[part as usize].load(Relaxed);
        }
        (calls, ticks as f64 * npt)
    }

    pub(crate) fn copy_matrix_totals() -> [[u64; 3]; 3] {
        let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
        let mut m = [[0u64; 3]; 3];
        for i in 0..active {
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] += THREADS[i].copy_matrix[r][c].load(Relaxed);
                }
            }
        }
        m
    }

    pub(crate) fn d5_totals() -> (u64, u64, u64, u64, u64) {
        let active = THREAD_COUNT.load(Acquire).min(MAX_THREADS);
        let (mut ct, mut cs, mut cst, mut tt, mut ts) = (0, 0, 0, 0, 0);
        for i in 0..active {
            ct += THREADS[i].d5_copy_total.load(Relaxed);
            cs += THREADS[i].d5_copy_same.load(Relaxed);
            cst += THREADS[i].d5_copy_same_table.load(Relaxed);
            tt += THREADS[i].d5_twin_total.load(Relaxed);
            ts += THREADS[i].d5_twin_same.load(Relaxed);
        }
        (ct, cs, cst, tt, ts)
    }

    pub(crate) fn vc_totals() -> (u64, u64, u64, u64, u64, u64, u64) {
        let Some(st) = VC_DIAG.get() else { return (0, 0, 0, 0, 0, 0, 0) };
        let (mut h, mut mn, mut mb, mut e1, mut e2, mut e9, mut eg) = (0, 0, 0, 0, 0, 0, 0);
        for s in st.tags.iter() {
            h += s.hits.load(Relaxed);
            mn += s.misses_new.load(Relaxed);
            mb += s.misses_came_back.load(Relaxed);
            e1 += s.evict_1.load(Relaxed);
            e2 += s.evict_2_8.load(Relaxed);
            e9 += s.evict_9_64.load(Relaxed);
            eg += s.evict_gt64.load(Relaxed);
        }
        (h, mn, mb, e1, e2, e9, eg)
    }
}
