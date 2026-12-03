//! The call-to-screen meter: for every frame, keyed by the game's present number, six moments on
//! one clock (the processor's performance counter, QueryPerformanceCounter):
//! 1. `first`: the game's first command-list call after its previous present call (gfx calls
//!    `issuing` at a list or allocator reset: the engine starts issuing this frame);
//! 2. its submits, first and last (`submitted`, at the game's ExecuteCommandLists);
//! 3. `call`: the game calls present (`present_called`, which gives the frame its number);
//! 4. `card`: the fence of the frame's last submit completes (`card_done`, from gfx's watcher);
//! 5. `out`: our Present to DXGI returns (`presented`, with DXGI's present count);
//! 6. `screen`: the frame was shown, as Windows reports it, not us. That is DXGI's frame
//!    statistics for the swap chain (`dxgi_stats`: its last shown present and that present's
//!    vertical blank, from the sync time and refresh counts). Where the swap chain gives none,
//!    the desktop compositor's timing is used (`no_dxgi_stats`: the compositor's last shown frame
//!    on or after `out`, an approximation). The log names the source once, with the swap chain's
//!    presentation mode (`mode`).
//!
//! Engine call to screen = 6 - 1, in three parts that add up: the game issuing the frame (1 to 3),
//! ours plus the card (3 to 5), waiting for the display (5 to 6). `<run>.frames.tsv` (one row a
//! frame, written at exit), the per-second line and the scorecard carry it. Per frame it costs
//! counter reads and a few uncontended locks; the file is written once.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn QueryPerformanceCounter(t: *mut i64) -> i32;
    fn QueryPerformanceFrequency(f: *mut i64) -> i32;
}

/// The performance counter now (the clock DXGI's sync times are on).
pub fn qpc() -> u64 {
    let mut t = 0;
    unsafe { QueryPerformanceCounter(&mut t) };
    t as u64
}

/// Performance counter frequency in ticks per second.
pub fn qpc_freq() -> u64 {
    static F: OnceLock<u64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut f = 0;
        unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    })
}

/// Convert a performance counter tick delta to nanoseconds.
#[inline]
pub fn ticks_to_ns(ticks: u64) -> u64 {
    ((ticks as u128).saturating_mul(1_000_000_000) / qpc_freq() as u128) as u64
}

/// Milliseconds per counter tick.
pub fn ms_per_tick() -> f64 {
    1000.0 / qpc_freq() as f64
}

/// One frame's moments (counter ticks; 0: not seen).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Row {
    pub first: u64,
    pub first_submit: u64,
    pub last_submit: u64,
    pub submits: u32,
    pub call: u64,
    pub card: u64,
    pub out: u64,
    pub screen: u64,
    /// DXGI's present count for our Present of this frame (0: none yet).
    pub dxgi: u32,
}

impl Row {
    /// (call to screen, issuing, ours and the card, the display) in milliseconds, when all
    /// four moments they need are there.
    pub fn parts(&self) -> Option<[f64; 4]> {
        if self.first == 0 || self.call == 0 || self.out == 0 || self.screen == 0 {
            return None;
        }
        let d = |a: u64, b: u64| (b as f64 - a as f64) * ms_per_tick();
        Some([d(self.first, self.screen), d(self.first, self.call), d(self.call, self.out), d(self.out, self.screen)])
    }
}

static FIRST: AtomicU64 = AtomicU64::new(0);
static FIRST_SUBMIT: AtomicU64 = AtomicU64::new(0);
static LAST_SUBMIT: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

// --- Per-frame GPU busy time (sorted interval union across concurrent queues, QPC ticks) -------

/// Compact per-frame sorted, disjoint union of GPU submission intervals `[start_qpc, end_qpc)`.
/// Most busy GPU frames collapse into a single contiguous interval with zero heap allocations.
#[derive(Clone, Debug)]
enum CardSpan {
    One(u64, u64),
    Many(Vec<(u64, u64)>),
}

/// Sort and merge overlapping or touching `[start, end)` intervals in place, dropping degenerate
/// entries (`end <= start`).
fn merge_intervals(intervals: &mut Vec<(u64, u64)>) {
    intervals.retain(|&(s, e)| e > s);
    if intervals.len() <= 1 {
        return;
    }
    intervals.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut write = 0usize;
    for i in 1..intervals.len() {
        let (s, e) = intervals[i];
        if s <= intervals[write].1 {
            if e > intervals[write].1 {
                intervals[write].1 = e;
            }
        } else {
            write += 1;
            intervals[write] = (s, e);
        }
    }
    intervals.truncate(write + 1);
}

impl CardSpan {
    fn insert(&mut self, s: u64, e: u64) {
        match self {
            CardSpan::One(a, b) => {
                if s <= *b && e >= *a {
                    if s < *a {
                        *a = s;
                    }
                    if e > *b {
                        *b = e;
                    }
                } else {
                    let v = if s < *a { vec![(s, e), (*a, *b)] } else { vec![(*a, *b), (s, e)] };
                    *self = CardSpan::Many(v);
                }
            }
            CardSpan::Many(v) => {
                if let Some(last) = v.last_mut() {
                    if s >= last.0 {
                        if s <= last.1 {
                            if e > last.1 {
                                last.1 = e;
                            }
                        } else {
                            v.push((s, e));
                        }
                        return;
                    }
                }
                v.push((s, e));
                merge_intervals(v);
            }
        }
    }

    fn ticks(&self) -> u64 {
        match self {
            CardSpan::One(a, b) => b.saturating_sub(*a),
            CardSpan::Many(v) => v.iter().fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s))),
        }
    }
}

/// Per-present (1-based frame number) merged GPU busy intervals on the QPC clock. Keyed by
/// present number so out-of-order and late timestamp completions after `present_called()` still
/// attach to their owning frame.
static CARD_INTERVALS: Mutex<BTreeMap<u64, CardSpan>> = Mutex::new(BTreeMap::new());

/// Record one timed GPU submission's interval `[start_qpc, end_qpc)` on the QPC clock for the
/// 1-based frame `present` (from `host::frames::current_frame()`). Degenerate intervals
/// (`end_qpc <= start_qpc`) and `present == 0` are ignored. Safe to call out of order or after
/// `present_called()` once the submission's timestamp query completes.
pub fn card_interval(present: u64, start_qpc: u64, end_qpc: u64) {
    if present == 0 || end_qpc <= start_qpc {
        return;
    }
    let mut map = CARD_INTERVALS.lock().unwrap_or_else(|e| e.into_inner());
    match map.get_mut(&present) {
        Some(span) => span.insert(start_qpc, end_qpc),
        None => {
            map.insert(present, CardSpan::One(start_qpc, end_qpc));
        }
    }
}

/// Merged wall-clock GPU busy time for 1-based frame `present` in milliseconds (0.0 if none).
pub fn card_busy_ms(present: u64) -> f64 {
    if present == 0 {
        return 0.0;
    }
    let ticks = CARD_INTERVALS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&present)
        .map_or(0, CardSpan::ticks);
    ticks as f64 * ms_per_tick()
}

/// `(frames, p50, p90, p99, mean)` of `card_busy_ms` over all frames with `present >= min_present`
/// that have recorded intervals.
fn card_busy_stats(map: &BTreeMap<u64, CardSpan>, min_present: u64) -> (usize, f64, f64, f64, f64) {
    let mpt = ms_per_tick();
    let mut vals: Vec<f64> = map
        .range(min_present..)
        .map(|(_, sp)| sp.ticks() as f64 * mpt)
        .filter(|&v| v > 0.0)
        .collect();
    let n = vals.len();
    if n == 0 {
        return (0, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let mean = vals.iter().sum::<f64>() / n as f64;
    let p50 = pct(&mut vals, 0.50);
    let p90 = pct(&mut vals, 0.90);
    let p99 = pct(&mut vals, 0.99);
    (n, p50, p90, p99, mean)
}

// --- Deterministic per-frame sync & copy-fence stage diagnostics -------------------------------

pub const COPY_QUEUE_SYNC: u8 = 0;
pub const COPY_QUEUE_TEX: u8 = 1;
pub const COPY_QUEUE_GATE: u8 = 2;

pub const COPY_CLASS_WIN_PAGE: u16 = 1 << 0;
pub const COPY_CLASS_TEX_LEVELS: u16 = 1 << 1;
pub const COPY_CLASS_PROC_TEX: u16 = 1 << 2;
pub const COPY_CLASS_FENCE_TILES: u16 = 1 << 3;
pub const COPY_CLASS_COMPACT: u16 = 1 << 4;
pub const COPY_CLASS_BUFFER: u16 = 1 << 5;
pub const COPY_CLASS_GATE: u16 = 1 << 6;

const COPY_RING_LEN: usize = 2048;
const MAX_COPY_SAMPLES: usize = 100_000;

/// Raw COM pointer (`ID3D12Fence::as_raw() as usize`) per stream copy/gate queue kind.
static COPY_FENCES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

struct CopySlot {
    val: AtomicU64,
    t_opened: AtomicU64,
    t_flushed: AtomicU64,
    t_signalled: AtomicU64,
    meta: AtomicU64,
}

impl CopySlot {
    const fn new() -> Self {
        Self {
            val: AtomicU64::new(0),
            t_opened: AtomicU64::new(0),
            t_flushed: AtomicU64::new(0),
            t_signalled: AtomicU64::new(0),
            meta: AtomicU64::new(0),
        }
    }
}

static COPY_RING: OnceLock<Box<[[CopySlot; COPY_RING_LEN]; 3]>> = OnceLock::new();

fn copy_ring() -> &'static [[CopySlot; COPY_RING_LEN]; 3] {
    COPY_RING.get_or_init(|| {
        let mut v: Vec<[CopySlot; COPY_RING_LEN]> = Vec::with_capacity(3);
        for _ in 0..3 {
            v.push(std::array::from_fn(|_| CopySlot::new()));
        }
        v.into_boxed_slice().try_into().ok().unwrap()
    })
}

#[inline]
fn pack_meta(class_mask: u16, copies: u16, tiles: u32) -> u64 {
    (class_mask as u64) | ((copies as u64) << 16) | ((tiles as u64) << 32)
}

#[inline]
fn unpack_meta(meta: u64) -> (u16, u16, u32) {
    ((meta & 0xffff) as u16, ((meta >> 16) & 0xffff) as u16, (meta >> 32) as u32)
}

#[inline]
fn qpc_to_us(a: u64, b: u64) -> u64 {
    if a == 0 || b <= a {
        return 0;
    }
    ((b - a) as f64 * ms_per_tick() * 1000.0).round() as u64
}

/// Register a stream copy/gate fence pointer so `gfx::submit` recognizes incomplete waits on it
/// without adding a reverse crate dependency.
pub fn register_copy_fence(raw_ptr: usize, kind: u8) {
    if let Some(slot) = COPY_FENCES.get(kind as usize) {
        slot.store(raw_ptr, Release);
    }
}

/// Returns the stream queue kind (`COPY_QUEUE_*`) if `raw_ptr` is a registered stream fence.
#[inline]
pub fn copy_fence_kind(raw_ptr: usize) -> Option<u8> {
    if raw_ptr == 0 {
        return None;
    }
    for (i, slot) in COPY_FENCES.iter().enumerate() {
        if slot.load(Acquire) == raw_ptr {
            return Some(i as u8);
        }
    }
    None
}

/// Stamp when a copy batch `value` on queue `kind` opened (first copy recorded or gate ticket handed).
pub fn copy_batch_opened(kind: u8, value: u64, at_qpc: u64) {
    let Some(ring) = copy_ring().get(kind as usize) else { return };
    let slot = &ring[(value as usize) & (COPY_RING_LEN - 1)];
    slot.t_opened.store(at_qpc, Relaxed);
    slot.t_flushed.store(0, Relaxed);
    slot.t_signalled.store(0, Relaxed);
    slot.meta.store(0, Relaxed);
    slot.val.store(value, Release);
}

/// Stamp when a copy batch `value` on queue `kind` was flushed (pushed to its `Submitter` queue).
pub fn copy_batch_flushed(kind: u8, value: u64, at_qpc: u64, class_mask: u16, copies: u16, tiles: u32) {
    let Some(ring) = copy_ring().get(kind as usize) else { return };
    let slot = &ring[(value as usize) & (COPY_RING_LEN - 1)];
    if slot.val.load(Acquire) != value {
        slot.t_opened.store(at_qpc, Relaxed);
        slot.t_signalled.store(0, Relaxed);
    }
    slot.meta.store(pack_meta(class_mask, copies, tiles), Relaxed);
    slot.t_flushed.store(at_qpc, Release);
    slot.val.store(value, Release);
}

/// Stamp when `Submitter` finished `ExecuteCommandLists + Signal` (or `Signal`) for `value`.
pub fn copy_batch_signalled(kind: u8, value: u64, at_qpc: u64) {
    let Some(ring) = copy_ring().get(kind as usize) else { return };
    let slot = &ring[(value as usize) & (COPY_RING_LEN - 1)];
    if slot.val.load(Acquire) == value {
        slot.t_signalled.store(at_qpc, Release);
    }
}

/// Current in-progress 1-based frame number (matches what the next `present_called()` will return).
#[inline]
pub fn current_frame() -> u64 {
    CALLS.load(Relaxed) + 1
}

/// Per-frame CPU sync-wait accumulators (microseconds), swapped in `present_called()`.
static SYNC_SETTLE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_GAME_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_GAME_MAX_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_BG_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_HOLD_MAX_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_HOLD_MAX_SITE: Mutex<&'static str> = Mutex::new("");
/// Game threads' waits for the wire lock this frame, and where the longest of them waited.
static SYNC_WIRE_GAME_WAITS: AtomicU64 = AtomicU64::new(0);
static SYNC_WIRE_GAME_MAX_SITE: Mutex<&'static str> = Mutex::new("");
static SYNC_TEX_MAKE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_READBACK_US: AtomicU64 = AtomicU64::new(0);
static SYNC_WRITEBACK_US: AtomicU64 = AtomicU64::new(0);
static SYNC_RAN_BEFORE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_TEX_PACE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_COPY_WAITS: AtomicU64 = AtomicU64::new(0);
static SYNC_COPY_UNFLUSHED: AtomicU64 = AtomicU64::new(0);
static SYNC_COPY_QUEUED: AtomicU64 = AtomicU64::new(0);
static SYNC_COPY_ON_GPU: AtomicU64 = AtomicU64::new(0);
// Per-frame submission timing (Priority 3, microseconds; always-on, ~2 us/frame overhead).
static SYNC_SUBMIT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_MAX_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_BEFORE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_RING_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_LAYOUT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_EXEC_US: AtomicU64 = AtomicU64::new(0);
static SYNC_SUBMIT_DRAIN_US: AtomicU64 = AtomicU64::new(0);
// Per-frame sampled descriptor timing (Priority 5, microseconds; populated under VICTORY_DESC_DIAG=1).
static SYNC_DESC_COPY_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DESC_MAKE_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DESC_O3_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DESC_SWEEP_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DESC_MAX_THR_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DESC_MAX_THR_TID: AtomicU64 = AtomicU64::new(0);
// Per-frame pipeline compile wait, ray-tracing builder CPU/sync, UpdateTileMappings, and mem state lock.
static SYNC_PSO_WAIT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_PSO_WAITS: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_CALLS: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_ALLOCS: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_READ_US: AtomicU64 = AtomicU64::new(0);
static SYNC_UTM_US: AtomicU64 = AtomicU64::new(0);
static SYNC_UTM_CALLS: AtomicU64 = AtomicU64::new(0);
static SYNC_UTM_TILES: AtomicU64 = AtomicU64::new(0);
static SYNC_MEM_LOCK_HELD_US: AtomicU64 = AtomicU64::new(0);
static SYNC_MEM_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DSTORAGE_IO_US: AtomicU64 = AtomicU64::new(0);
static SYNC_DSTORAGE_DECODE_US: AtomicU64 = AtomicU64::new(0);

// The stages of a ray-tracing builder call (`rt`'s `stage`): every moment of a call is in
// exactly one of them, so a frame's stage times add up to its `rt_ms`.
/// Waiting for the builder's lock (the `rt_lock_wait_ms` column).
pub const RT_LOCK: usize = 0;
/// Reading the game's memory (the `rt_read_ms` column).
pub const RT_READ: usize = 1;
/// gfx finds and holds the game's list, and puts its compute state back after the call.
pub const RT_LIST: usize = 2;
/// Structures evicted for ranges the game unmapped or freed since the last call.
pub const RT_EVICT: usize = 3;
/// Homes looked up for the addresses a build names (stream is told of each range first).
pub const RT_HOME: usize = 4;
/// Packed geometry checked, unpacked and copied to upload memory on the processor.
pub const RT_UNPACK: usize = 5;
/// The driver's size answers (prebuild information).
pub const RT_SIZES: usize = 6;
/// Buffers made by the device (committed resources) and mapped.
pub const RT_ALLOC: usize = 7;
/// A structure's slot found in the pools, with the evictions that makes.
pub const RT_PLACE: usize = 8;
/// Native ray tracing's images: planned, and their passes recorded on the list.
pub const RT_IMAGE: usize = 9;
/// Builds, copies and the instance pass recorded on the list (the hand-off to the card).
pub const RT_RECORD: usize = 10;
/// Geometry table, key snapshot and registry versions written to upload memory.
pub const RT_TABLES: usize = 11;
/// Retired buffers handed to gfx for release after the lists recorded so far.
pub const RT_RELEASE: usize = 12;
/// Everything else in the call.
pub const RT_OTHER: usize = 13;
pub const RT_STAGES: usize = 14;
/// The stages' names, by their numbers.
pub const RT_STAGE_NAMES: [&str; RT_STAGES] = ["lock", "read", "list", "evict", "home", "unpack", "sizes", "alloc", "place", "image", "record", "tables", "release", "other"];

/// The slow-frames columns of the stages after the two that had columns before.
const RT_STAGE_COLUMNS: [(usize, &str); 12] = [
    (RT_LIST, "rt_list_ms"),
    (RT_EVICT, "rt_evict_ms"),
    (RT_HOME, "rt_home_ms"),
    (RT_UNPACK, "rt_unpack_ms"),
    (RT_SIZES, "rt_sizes_ms"),
    (RT_ALLOC, "rt_alloc_ms"),
    (RT_PLACE, "rt_place_ms"),
    (RT_IMAGE, "rt_image_ms"),
    (RT_RECORD, "rt_record_ms"),
    (RT_TABLES, "rt_tables_ms"),
    (RT_RELEASE, "rt_release_ms"),
    (RT_OTHER, "rt_other_ms"),
];

/// Calls recorded with their stages (`add_rt_call`), in nanoseconds: a frame of several hundred
/// short calls would lose milliseconds to rounding each call to a microsecond.
static SYNC_RT_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_RT_STAGE_NS: [AtomicU64; RT_STAGES] = [const { AtomicU64::new(0) }; RT_STAGES];
static SYNC_RT_MAX_CALL_US: AtomicU64 = AtomicU64::new(0);

// --- The start gap: from our Present's return to the frame's first command-list call ------------
//
// A frame that starts late shows as `ap_ms`. What filled the gap is measured four ways:
// 1. `gap_tail_ms`: the rest of our own present after Present returned, until the game's present
//    call returned to it;
// 2. the waits the thread that called present made in the gap through the game's wait calls
//    (WaitForSingleObject and the like, Sleep): their sum, the longest, and what that one was on;
// 3. with the listener on, every call of ours a game thread made in the gap: their sum over all
//    threads, the longest, and its entry;
// 4. how much the frame's wait sums (wire lock, memory lock, textures made, ray-tracing calls,
//    tile mappings, pipeline waits) rose within the gap.

/// The wait sums whose rise within the gap is kept.
const GAP_SUMS: usize = 9;
const GAP_SUM_COLUMNS: [&str; GAP_SUMS] = [
    "gap_wire_game_ms",
    "gap_mem_lock_held_ms",
    "gap_mem_lock_wait_ms",
    "gap_tex_make_ms",
    "gap_rt_ms",
    "gap_utm_ms",
    "gap_pso_wait_ms",
    "gap_dstorage_io_ms",
    "gap_dstorage_decode_ms",
];

fn gap_sums() -> [u64; GAP_SUMS] {
    let mut v = [
        &SYNC_WIRE_GAME_US,
        &SYNC_MEM_LOCK_HELD_US,
        &SYNC_MEM_LOCK_WAIT_US,
        &SYNC_TEX_MAKE_US,
        &SYNC_RT_US,
        &SYNC_UTM_US,
        &SYNC_PSO_WAIT_US,
        &SYNC_DSTORAGE_IO_US,
        &SYNC_DSTORAGE_DECODE_US,
    ]
    .map(|a| a.load(Relaxed));
    v[4] += SYNC_RT_NS.load(Relaxed) / 1000;
    v
}

static GAP_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The gap's start and end (counter ticks; end 0 while it is open).
static GAP_T0: AtomicU64 = AtomicU64::new(0);
static GAP_T1: AtomicU64 = AtomicU64::new(0);
/// The thread that made the latest present call.
static PRESENT_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// When the latest present call returned to the game (0: not yet, or it was deferred).
static PRESENT_RET: AtomicU64 = AtomicU64::new(0);
static GAP_BASE: [AtomicU64; GAP_SUMS] = [const { AtomicU64::new(0) }; GAP_SUMS];
static GAP_RISE: [AtomicU64; GAP_SUMS] = [const { AtomicU64::new(0) }; GAP_SUMS];
static GAP_THR_WAIT_US: AtomicU64 = AtomicU64::new(0);
static GAP_THR_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
/// The longest wait's first object and its call (an index into `waits`' call names).
static GAP_THR_WAIT_MAX_ON: AtomicUsize = AtomicUsize::new(0);
static GAP_THR_WAIT_MAX_CALL: AtomicUsize = AtomicUsize::new(0);
static GAP_CALL_US: AtomicU64 = AtomicU64::new(0);
static GAP_CALL_MAX_US: AtomicU64 = AtomicU64::new(0);
static GAP_CALL_MAX_SITE: Mutex<&'static str> = Mutex::new("");

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentThreadId() -> u32;
}

/// Our Present returned at `t`: the gap opens, unless the next frame's first call came already.
fn gap_open(t: u64) {
    for (b, v) in GAP_BASE.iter().zip(gap_sums()) {
        b.store(v, Relaxed);
    }
    GAP_T1.store(0, Relaxed);
    GAP_T0.store(t, Relaxed);
    GAP_OPEN.store(true, Release);
    let first = FIRST.load(Relaxed);
    if first != 0 {
        gap_close(first);
    }
}

/// The frame's first command-list call came at `t`: the gap closes, and the wait sums' rise in it
/// is kept.
fn gap_close(t: u64) {
    if !GAP_OPEN.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    GAP_T1.store(t, Release);
    for ((rise, base), v) in GAP_RISE.iter().zip(&GAP_BASE).zip(gap_sums()) {
        rise.store(v.saturating_sub(base.load(Relaxed)), Relaxed);
    }
}

/// The part of `t0..t1` inside the gap, in microseconds.
fn in_gap_us(t0: u64, t1: u64) -> u64 {
    let (g0, g1) = (GAP_T0.load(Relaxed), GAP_T1.load(Acquire));
    if g0 == 0 {
        return 0;
    }
    qpc_to_us(t0.max(g0), if g1 == 0 { t1 } else { t1.min(g1) })
}

/// The game's present call returns to it (gfx, when our present ran inside the call).
pub fn present_returned() {
    PRESENT_RET.store(qpc(), Relaxed);
}

/// A wait of the game's begins (`waits`): the time now when it is the present thread's and the
/// gap is open, else 0 (not measured: one load).
#[inline]
pub(crate) fn game_wait_begins() -> u64 {
    if GAP_OPEN.load(Relaxed) && unsafe { GetCurrentThreadId() } == PRESENT_TID.load(Relaxed) {
        qpc()
    } else {
        0
    }
}

/// The wait begun at `t0` (from `game_wait_begins`, not 0) is over: `call` and its first object.
pub(crate) fn game_wait_ends(t0: u64, call: usize, on: usize) {
    let us = in_gap_us(t0, qpc());
    if us == 0 {
        return;
    }
    // Only the present thread writes these between two present calls.
    GAP_THR_WAIT_US.store(GAP_THR_WAIT_US.load(Relaxed) + us, Relaxed);
    if us > GAP_THR_WAIT_MAX_US.load(Relaxed) {
        GAP_THR_WAIT_MAX_US.store(us, Relaxed);
        GAP_THR_WAIT_MAX_ON.store(on, Relaxed);
        GAP_THR_WAIT_MAX_CALL.store(call, Relaxed);
    }
}

/// A listened call of ours begins (`listen`): the time now while the gap is open, else 0.
#[inline]
pub(crate) fn gap_call_begins() -> u64 {
    if GAP_OPEN.load(Relaxed) {
        qpc()
    } else {
        0
    }
}

/// The call begun at `t0` (from `gap_call_begins`, not 0) returned: `site` names its entry.
pub(crate) fn gap_call_ends(t0: u64, site: &'static str) {
    let us = in_gap_us(t0, qpc());
    if us == 0 {
        return;
    }
    GAP_CALL_US.fetch_add(us, Relaxed);
    if us > GAP_CALL_MAX_US.load(Relaxed) {
        let mut s = GAP_CALL_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        if us > GAP_CALL_MAX_US.load(Relaxed) {
            GAP_CALL_MAX_US.store(us, Relaxed);
            *s = site;
        }
    }
}

#[inline]
pub fn add_settle_wait_us(us: u64) {
    if us > 0 { SYNC_SETTLE_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn add_wire_game_wait_us(us: u64) {
    if us > 0 {
        SYNC_WIRE_GAME_US.fetch_add(us, Relaxed);
        SYNC_WIRE_GAME_MAX_US.fetch_max(us, Relaxed);
    }
}
/// A game thread waited `us` for the wire lock at `site` (the place of its own take).
#[inline]
pub fn note_wire_game_wait_us(us: u64, site: &'static str) {
    if us == 0 {
        return;
    }
    SYNC_WIRE_GAME_US.fetch_add(us, Relaxed);
    SYNC_WIRE_GAME_WAITS.fetch_add(1, Relaxed);
    if us > SYNC_WIRE_GAME_MAX_US.load(Relaxed) {
        let mut s = SYNC_WIRE_GAME_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        if us > SYNC_WIRE_GAME_MAX_US.load(Relaxed) {
            SYNC_WIRE_GAME_MAX_US.store(us, Relaxed);
            *s = site;
        }
    }
}
#[inline]
pub fn add_wire_bg_wait_us(us: u64) {
    if us > 0 { SYNC_WIRE_BG_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn note_wire_hold_us(us: u64, site: &'static str) {
    if us > SYNC_WIRE_HOLD_MAX_US.load(Relaxed) {
        let mut s = SYNC_WIRE_HOLD_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        if us > SYNC_WIRE_HOLD_MAX_US.load(Relaxed) {
            SYNC_WIRE_HOLD_MAX_US.store(us, Relaxed);
            *s = site;
        }
    }
}
#[inline]
pub fn add_tex_make_us(us: u64) {
    if us > 0 { SYNC_TEX_MAKE_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn add_readback_wait_us(us: u64) {
    if us > 0 { SYNC_READBACK_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn add_writeback_wait_us(us: u64) {
    if us > 0 { SYNC_WRITEBACK_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn add_ran_before_wait_us(us: u64) {
    if us > 0 { SYNC_RAN_BEFORE_US.fetch_add(us, Relaxed); }
}
#[inline]
pub fn add_tex_pace_wait_us(us: u64) {
    if us > 0 { SYNC_TEX_PACE_US.fetch_add(us, Relaxed); }
}

/// Record one `queue_execute` / `submit` call's wall-clock duration and internal sub-stages (us).
#[inline]
pub fn add_submit_timing_us(total_us: u64, before_us: u64, ring_us: u64, layout_us: u64, exec_us: u64, drain_us: u64) {
    if total_us > 0 {
        SYNC_SUBMIT_US.fetch_add(total_us, Relaxed);
        SYNC_SUBMIT_MAX_US.fetch_max(total_us, Relaxed);
    }
    if before_us > 0 { SYNC_SUBMIT_BEFORE_US.fetch_add(before_us, Relaxed); }
    if ring_us > 0 { SYNC_SUBMIT_RING_US.fetch_add(ring_us, Relaxed); }
    if layout_us > 0 { SYNC_SUBMIT_LAYOUT_US.fetch_add(layout_us, Relaxed); }
    if exec_us > 0 { SYNC_SUBMIT_EXEC_US.fetch_add(exec_us, Relaxed); }
    if drain_us > 0 { SYNC_SUBMIT_DRAIN_US.fetch_add(drain_us, Relaxed); }
}

/// Record per-frame sampled descriptor timing flushed at `present` (under `VICTORY_DESC_DIAG=1`).
#[inline]
pub fn note_desc_frame_us(copy_us: u64, make_us: u64, o3_us: u64, sweep_us: u64, max_thr_us: u64, max_thr_tid: u32) {
    if copy_us > 0 { SYNC_DESC_COPY_US.fetch_add(copy_us, Relaxed); }
    if make_us > 0 { SYNC_DESC_MAKE_US.fetch_add(make_us, Relaxed); }
    if o3_us > 0 { SYNC_DESC_O3_US.fetch_add(o3_us, Relaxed); }
    if sweep_us > 0 { SYNC_DESC_SWEEP_US.fetch_add(sweep_us, Relaxed); }
    if max_thr_us > SYNC_DESC_MAX_THR_US.load(Relaxed) {
        SYNC_DESC_MAX_THR_US.store(max_thr_us, Relaxed);
        SYNC_DESC_MAX_THR_TID.store(max_thr_tid as u64, Relaxed);
    }
}

/// Record a draw/dispatch waiting for a cold pipeline compile (us).
#[inline]
pub fn add_pso_wait_us(us: u64) {
    SYNC_PSO_WAITS.fetch_add(1, Relaxed);
    if us > 0 { SYNC_PSO_WAIT_US.fetch_add(us, Relaxed); }
}

/// Record one ray-tracing builder call's wall time (us).
#[inline]
pub fn add_rt_call_us(us: u64) {
    SYNC_RT_CALLS.fetch_add(1, Relaxed);
    if us > 0 { SYNC_RT_US.fetch_add(us, Relaxed); }
}

/// Record one ray-tracing builder call: its wall time and its time by stage, in counter ticks
/// (`RT_*`; the stages add up to the call).
pub fn add_rt_call(total_ticks: u64, stage_ticks: &[u64; RT_STAGES]) {
    let total = ticks_to_ns(total_ticks);
    SYNC_RT_CALLS.fetch_add(1, Relaxed);
    SYNC_RT_NS.fetch_add(total, Relaxed);
    SYNC_RT_MAX_CALL_US.fetch_max(total / 1000, Relaxed);
    for (sum, &ticks) in SYNC_RT_STAGE_NS.iter().zip(stage_ticks) {
        if ticks != 0 {
            sum.fetch_add(ticks_to_ns(ticks), Relaxed);
        }
    }
}

/// Record time spent waiting on the ray-tracing builder lock (us).
#[inline]
pub fn add_rt_lock_wait_us(us: u64) {
    if us > 0 { SYNC_RT_LOCK_WAIT_US.fetch_add(us, Relaxed); }
}

/// Record one committed resource allocation inside the ray-tracing builder.
#[inline]
pub fn add_rt_alloc() {
    SYNC_RT_ALLOCS.fetch_add(1, Relaxed);
}

/// Record time spent reading game memory inside the ray-tracing builder (us).
#[inline]
pub fn add_rt_read_us(us: u64) {
    if us > 0 { SYNC_RT_READ_US.fetch_add(us, Relaxed); }
}

/// Record one `UpdateTileMappings` call on the stream card submitter (us, tiles).
#[inline]
pub fn add_utm_us(us: u64, tiles: u64) {
    SYNC_UTM_CALLS.fetch_add(1, Relaxed);
    if us > 0 { SYNC_UTM_US.fetch_add(us, Relaxed); }
    if tiles > 0 { SYNC_UTM_TILES.fetch_add(tiles, Relaxed); }
}

/// Record one `mem` state lock hold and wait (us).
#[inline]
pub fn add_mem_lock_us(held_us: u64, wait_us: u64) {
    if held_us > 0 { SYNC_MEM_LOCK_HELD_US.fetch_add(held_us, Relaxed); }
    if wait_us > 0 { SYNC_MEM_LOCK_WAIT_US.fetch_add(wait_us, Relaxed); }
}

/// Record DirectStorage file read wall time across worker threads (us) for gap diagnostics.
#[inline]
pub fn add_dstorage_io_us(us: u64) {
    if us > 0 { SYNC_DSTORAGE_IO_US.fetch_add(us, Relaxed); }
}

/// Record DirectStorage decode (BCPack/zlib/plain) wall time across worker threads (us) for gap diagnostics.
#[inline]
pub fn add_dstorage_decode_us(us: u64) {
    if us > 0 { SYNC_DSTORAGE_DECODE_US.fetch_add(us, Relaxed); }
}

/// Record blocking times inside frame `k`'s `present_now()` (ring fence wait, DXGI Present, O3 boundary).
pub fn note_present_timing_us(k: u64, fence_us: u64, dxgi_us: u64, o3_us: u64) {
    if k == 0 || (fence_us == 0 && dxgi_us == 0 && o3_us == 0) {
        return;
    }
    let idx = k as usize - 1;
    let mut sr = SYNC_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    if sr.len() <= idx {
        sr.resize(idx + 1, SyncRow::default());
    }
    let s = &mut sr[idx];
    s.present_fence_us = s.present_fence_us.saturating_add(fence_us);
    s.dxgi_present_us = s.dxgi_present_us.saturating_add(dxgi_us);
    s.o3_present_us = s.o3_present_us.saturating_add(o3_us);
}

/// Nanoseconds per QPC tick (cached once).
#[inline]
pub fn ns_per_tick() -> f64 {
    ms_per_tick() * 1_000_000.0
}

/// Called in `gfx::submit` when a game queue emits `Wait(fence, value)` on a registered stream
/// fence whose GPU completed value is still `< value`. Classifies the immediate stage (0=unflushed,
/// 1=queued in submitter, 2=on GPU) and returns `(frame_num, stage)` with zero locks.
pub fn copy_wait_observed(kind: u8, value: u64, t_wait: u64) -> (u64, u8) {
    SYNC_COPY_WAITS.fetch_add(1, Relaxed);
    let stage = if let Some(ring) = copy_ring().get(kind as usize) {
        let slot = &ring[(value as usize) & (COPY_RING_LEN - 1)];
        if slot.val.load(Acquire) == value {
            let tf = slot.t_flushed.load(Acquire);
            let ts = slot.t_signalled.load(Acquire);
            if tf == 0 || tf > t_wait {
                SYNC_COPY_UNFLUSHED.fetch_add(1, Relaxed);
                0
            } else if ts == 0 || ts > t_wait {
                SYNC_COPY_QUEUED.fetch_add(1, Relaxed);
                1
            } else {
                SYNC_COPY_ON_GPU.fetch_add(1, Relaxed);
                2
            }
        } else {
            SYNC_COPY_ON_GPU.fetch_add(1, Relaxed);
            2
        }
    } else {
        SYNC_COPY_ON_GPU.fetch_add(1, Relaxed);
        2
    };
    (current_frame(), stage)
}

#[derive(Clone, Copy, Default, Debug)]
pub struct SyncRow {
    pub settle_us: u64,
    pub wire_game_us: u64,
    pub wire_game_max_us: u64,
    pub wire_bg_us: u64,
    pub wire_hold_max_us: u64,
    pub wire_hold_max_site: &'static str,
    pub tex_make_us: u64,
    pub readback_us: u64,
    pub writeback_us: u64,
    pub ran_before_us: u64,
    pub tex_pace_us: u64,
    pub copy_waits: u32,
    pub copy_unflushed: u32,
    pub copy_queued: u32,
    pub copy_on_gpu: u32,
    pub copy_sum_us: u64,
    pub copy_max_us: u32,
    pub copy_max_a_us: u32,
    pub copy_max_b_us: u32,
    pub copy_max_c_us: u32,
    pub copy_max_kind: u8,
    pub copy_max_class: u16,
    pub copy_class_mask: u16,
    // Submission timing (Priority 3)
    pub submit_us: u64,
    pub submit_max_us: u64,
    pub submit_before_us: u64,
    pub submit_ring_us: u64,
    pub submit_layout_us: u64,
    pub submit_exec_us: u64,
    pub submit_drain_us: u64,
    // Descriptor timing (Priority 5, sampled under VICTORY_DESC_DIAG=1)
    pub desc_copy_us: u64,
    pub desc_make_us: u64,
    pub desc_o3_us: u64,
    pub desc_sweep_us: u64,
    pub desc_max_thr_us: u64,
    pub desc_max_thr_tid: u32,
    // S0 full-cause attribution (always-on, lock-free per-frame accumulators)
    pub pso_wait_us: u64,
    pub pso_waits: u32,
    pub rt_us: u64,
    pub rt_lock_wait_us: u64,
    pub rt_calls: u32,
    pub rt_allocs: u32,
    pub rt_read_us: u64,
    pub utm_us: u64,
    pub utm_calls: u32,
    pub utm_tiles: u32,
    pub mem_lock_held_us: u64,
    pub mem_lock_wait_us: u64,
    pub present_fence_us: u64,
    pub dxgi_present_us: u64,
    pub o3_present_us: u64,
    /// The ray-tracing builder calls' time by stage (`RT_*`; the lock and read stages are in
    /// `rt_lock_wait_us` and `rt_read_us`), and the longest single call.
    pub rt_stage_us: [u64; RT_STAGES],
    pub rt_max_call_us: u64,
    // The start gap before this frame (our previous Present's return to this frame's first call).
    /// The rest of our previous present after Present returned.
    pub gap_tail_us: u64,
    /// The present thread's waits through the game's wait calls: sum, longest, and the longest's
    /// call (an index into `waits`' names) and first object.
    pub gap_thr_wait_us: u64,
    pub gap_thr_wait_max_us: u64,
    pub gap_thr_wait_max_call: u8,
    pub gap_thr_wait_max_on: usize,
    /// Listened calls of ours by any game thread: sum, longest, and the longest's entry.
    pub gap_call_us: u64,
    pub gap_call_max_us: u64,
    pub gap_call_max_site: &'static str,
    /// The rise of the frame's wait sums within the gap (`GAP_SUM_COLUMNS`).
    pub gap_rise_us: [u64; GAP_SUMS],
    /// Game threads' waits for the wire lock, and the place of the take that waited longest.
    pub wire_game_waits: u32,
    pub wire_game_max_site: &'static str,
}

#[derive(Clone, Copy, Default, Debug)]
struct CopyWaitSample {
    frame: u64,
    kind: u8,
    class_mask: u16,
    total_us: u32,
    stage_a_us: u32,
    stage_b_us: u32,
    stage_c_us: u32,
}

static SYNC_ROWS: Mutex<Vec<SyncRow>> = Mutex::new(Vec::new());
static COPY_SAMPLES: Mutex<Vec<CopyWaitSample>> = Mutex::new(Vec::new());

/// Called by `gfx`'s background copy-wait watcher once `(kind, value)` reaches `value` at `t_done`.
pub fn copy_wait_completed(frame: u64, kind: u8, value: u64, t_wait: u64, t_done: u64) {
    let total_us = qpc_to_us(t_wait, t_done);
    let (class_mask, stage_a_us, stage_b_us, stage_c_us) = if let Some(ring) = copy_ring().get(kind as usize) {
        let slot = &ring[(value as usize) & (COPY_RING_LEN - 1)];
        if slot.val.load(Acquire) == value {
            let tf = slot.t_flushed.load(Acquire);
            let ts = slot.t_signalled.load(Acquire);
            let (cm, _, _) = unpack_meta(slot.meta.load(Relaxed));
            let tf_eff = if tf != 0 { tf.min(t_done) } else { t_done };
            let ts_eff = if ts != 0 { ts.min(t_done) } else { t_done };
            let a = qpc_to_us(t_wait, tf_eff);
            let b_lo = t_wait.max(tf_eff);
            let b = qpc_to_us(b_lo, ts_eff);
            let c_lo = b_lo.max(ts_eff);
            let c = qpc_to_us(c_lo, t_done);
            (cm, a, b, c)
        } else {
            (0, 0, 0, total_us)
        }
    } else {
        (0, 0, 0, total_us)
    };
    if frame >= 1 {
        let idx = frame as usize - 1;
        let mut sr = SYNC_ROWS.lock().unwrap_or_else(|e| e.into_inner());
        if sr.len() <= idx {
            sr.resize(idx + 1, SyncRow::default());
        }
        let s = &mut sr[idx];
        s.copy_sum_us = s.copy_sum_us.saturating_add(total_us);
        s.copy_class_mask |= class_mask;
        let tot32 = total_us.min(u32::MAX as u64) as u32;
        if tot32 >= s.copy_max_us {
            s.copy_max_us = tot32;
            s.copy_max_a_us = stage_a_us.min(u32::MAX as u64) as u32;
            s.copy_max_b_us = stage_b_us.min(u32::MAX as u64) as u32;
            s.copy_max_c_us = stage_c_us.min(u32::MAX as u64) as u32;
            s.copy_max_kind = kind;
            s.copy_max_class = class_mask;
        }
    }
    let mut cs = COPY_SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    if cs.len() < MAX_COPY_SAMPLES {
        cs.push(CopyWaitSample {
            frame,
            kind,
            class_mask,
            total_us: total_us.min(u32::MAX as u64) as u32,
            stage_a_us: stage_a_us.min(u32::MAX as u64) as u32,
            stage_b_us: stage_b_us.min(u32::MAX as u64) as u32,
            stage_c_us: stage_c_us.min(u32::MAX as u64) as u32,
        });
    }
}

fn copy_queue_name(kind: u8) -> &'static str {
    match kind {
        COPY_QUEUE_SYNC => "sync",
        COPY_QUEUE_TEX => "tex",
        COPY_QUEUE_GATE => "gate",
        _ => "?",
    }
}

fn copy_class_str(mask: u16) -> String {
    if mask == 0 {
        return "-".into();
    }
    let mut parts = Vec::new();
    for (bit, name) in [
        (COPY_CLASS_WIN_PAGE, "WIN"),
        (COPY_CLASS_TEX_LEVELS, "TEX"),
        (COPY_CLASS_PROC_TEX, "PROC"),
        (COPY_CLASS_FENCE_TILES, "ZTILE"),
        (COPY_CLASS_COMPACT, "CMP"),
        (COPY_CLASS_BUFFER, "BUF"),
        (COPY_CLASS_GATE, "GATE"),
    ] {
        if mask & bit != 0 {
            parts.push(name);
        }
    }
    parts.join("|")
}

fn rows() -> std::sync::MutexGuard<'static, Vec<Row>> {
    ROWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The game's frame number `k` (1 = the first present call): its row.
fn with(k: u64, f: impl FnOnce(&mut Row)) {
    let mut r = rows();
    if k >= 1 && (k as usize) <= r.len() {
        f(&mut r[k as usize - 1]);
    }
}

/// A command-list call from the game (gfx: list and allocator resets): the first after a present
/// call starts the frame.
pub fn issuing() {
    if FIRST.load(Relaxed) == 0 {
        let t = qpc();
        if FIRST.compare_exchange(0, t, Relaxed, Relaxed).is_ok() {
            gap_close(t);
        }
    }
}

/// The game submits lists (its ExecuteCommandLists call).
pub fn submitted() {
    let t = qpc();
    let _ = FIRST_SUBMIT.compare_exchange(0, t, Relaxed, Relaxed);
    LAST_SUBMIT.store(t, Relaxed);
    SUBMITS.fetch_add(1, Relaxed);
}

/// The game calls present: the frame's number (1, 2, ...), which the later moments take.
pub fn present_called() -> u64 {
    let call = qpc();
    // The gap before this frame ends here at the latest (a frame with no command-list call).
    gap_close(call);
    let row = Row {
        first: FIRST.swap(0, Relaxed),
        first_submit: FIRST_SUBMIT.swap(0, Relaxed),
        last_submit: LAST_SUBMIT.swap(0, Relaxed),
        submits: SUBMITS.swap(0, Relaxed) as u32,
        call,
        ..Default::default()
    };
    let settle_us = SYNC_SETTLE_US.swap(0, Relaxed);
    let wire_game_us = SYNC_WIRE_GAME_US.swap(0, Relaxed);
    let wire_game_waits = SYNC_WIRE_GAME_WAITS.swap(0, Relaxed) as u32;
    let (wire_game_max_us, wire_game_max_site) = {
        let mut s = SYNC_WIRE_GAME_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        (SYNC_WIRE_GAME_MAX_US.swap(0, Relaxed), std::mem::replace(&mut *s, ""))
    };
    let wire_bg_us = SYNC_WIRE_BG_US.swap(0, Relaxed);
    let (wire_hold_max_us, wire_hold_max_site) = {
        let mut s = SYNC_WIRE_HOLD_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        let us = SYNC_WIRE_HOLD_MAX_US.swap(0, Relaxed);
        let site = std::mem::replace(&mut *s, "");
        (us, site)
    };
    let tex_make_us = SYNC_TEX_MAKE_US.swap(0, Relaxed);
    let readback_us = SYNC_READBACK_US.swap(0, Relaxed);
    let writeback_us = SYNC_WRITEBACK_US.swap(0, Relaxed);
    let ran_before_us = SYNC_RAN_BEFORE_US.swap(0, Relaxed);
    let tex_pace_us = SYNC_TEX_PACE_US.swap(0, Relaxed);
    let copy_waits = SYNC_COPY_WAITS.swap(0, Relaxed) as u32;
    let copy_unflushed = SYNC_COPY_UNFLUSHED.swap(0, Relaxed) as u32;
    let copy_queued = SYNC_COPY_QUEUED.swap(0, Relaxed) as u32;
    let copy_on_gpu = SYNC_COPY_ON_GPU.swap(0, Relaxed) as u32;
    let submit_us = SYNC_SUBMIT_US.swap(0, Relaxed);
    let submit_max_us = SYNC_SUBMIT_MAX_US.swap(0, Relaxed);
    let submit_before_us = SYNC_SUBMIT_BEFORE_US.swap(0, Relaxed);
    let submit_ring_us = SYNC_SUBMIT_RING_US.swap(0, Relaxed);
    let submit_layout_us = SYNC_SUBMIT_LAYOUT_US.swap(0, Relaxed);
    let submit_exec_us = SYNC_SUBMIT_EXEC_US.swap(0, Relaxed);
    let submit_drain_us = SYNC_SUBMIT_DRAIN_US.swap(0, Relaxed);
    let desc_copy_us = SYNC_DESC_COPY_US.swap(0, Relaxed);
    let desc_make_us = SYNC_DESC_MAKE_US.swap(0, Relaxed);
    let desc_o3_us = SYNC_DESC_O3_US.swap(0, Relaxed);
    let desc_sweep_us = SYNC_DESC_SWEEP_US.swap(0, Relaxed);
    let desc_max_thr_us = SYNC_DESC_MAX_THR_US.swap(0, Relaxed);
    let desc_max_thr_tid = SYNC_DESC_MAX_THR_TID.swap(0, Relaxed) as u32;
    let pso_wait_us = SYNC_PSO_WAIT_US.swap(0, Relaxed);
    let pso_waits = SYNC_PSO_WAITS.swap(0, Relaxed) as u32;
    PRESENT_TID.store(unsafe { GetCurrentThreadId() }, Relaxed);
    let present_ret = PRESENT_RET.swap(0, Relaxed);
    let gap_thr_wait_us = GAP_THR_WAIT_US.swap(0, Relaxed);
    let gap_thr_wait_max_us = GAP_THR_WAIT_MAX_US.swap(0, Relaxed);
    let gap_thr_wait_max_call = GAP_THR_WAIT_MAX_CALL.swap(0, Relaxed) as u8;
    let gap_thr_wait_max_on = GAP_THR_WAIT_MAX_ON.swap(0, Relaxed);
    let gap_call_us = GAP_CALL_US.swap(0, Relaxed);
    let (gap_call_max_us, gap_call_max_site) = {
        let mut s = GAP_CALL_MAX_SITE.lock().unwrap_or_else(|e| e.into_inner());
        (GAP_CALL_MAX_US.swap(0, Relaxed), std::mem::replace(&mut *s, ""))
    };
    let gap_rise_us: [u64; GAP_SUMS] = std::array::from_fn(|i| GAP_RISE[i].swap(0, Relaxed));
    let rt_stage_us: [u64; RT_STAGES] = std::array::from_fn(|i| SYNC_RT_STAGE_NS[i].swap(0, Relaxed) / 1000);
    let rt_max_call_us = SYNC_RT_MAX_CALL_US.swap(0, Relaxed);
    let rt_us = SYNC_RT_US.swap(0, Relaxed) + SYNC_RT_NS.swap(0, Relaxed) / 1000;
    let rt_lock_wait_us = SYNC_RT_LOCK_WAIT_US.swap(0, Relaxed) + rt_stage_us[RT_LOCK];
    let rt_calls = SYNC_RT_CALLS.swap(0, Relaxed) as u32;
    let rt_allocs = SYNC_RT_ALLOCS.swap(0, Relaxed) as u32;
    let rt_read_us = SYNC_RT_READ_US.swap(0, Relaxed) + rt_stage_us[RT_READ];
    let utm_us = SYNC_UTM_US.swap(0, Relaxed);
    let utm_calls = SYNC_UTM_CALLS.swap(0, Relaxed) as u32;
    let utm_tiles = SYNC_UTM_TILES.swap(0, Relaxed) as u32;
    let mem_lock_held_us = SYNC_MEM_LOCK_HELD_US.swap(0, Relaxed);
    let mem_lock_wait_us = SYNC_MEM_LOCK_WAIT_US.swap(0, Relaxed);
    let _ = SYNC_DSTORAGE_IO_US.swap(0, Relaxed);
    let _ = SYNC_DSTORAGE_DECODE_US.swap(0, Relaxed);
    let mut r = rows();
    let k = CALLS.fetch_add(1, Relaxed) + 1;
    let i = k as usize - 1;
    if r.len() <= i {
        r.resize(i + 1, Row::default());
    }
    r[i] = row;
    let prev_out = if i > 0 { r[i - 1].out } else { 0 };
    drop(r);
    let mut sr = SYNC_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    if sr.len() <= i {
        sr.resize(i + 1, SyncRow::default());
    }
    let s = &mut sr[i];
    s.settle_us = settle_us;
    s.wire_game_us = wire_game_us;
    s.wire_game_max_us = wire_game_max_us;
    s.wire_bg_us = wire_bg_us;
    s.wire_hold_max_us = wire_hold_max_us;
    s.wire_hold_max_site = wire_hold_max_site;
    s.tex_make_us = tex_make_us;
    s.readback_us = readback_us;
    s.writeback_us = writeback_us;
    s.ran_before_us = ran_before_us;
    s.tex_pace_us = tex_pace_us;
    s.copy_waits = copy_waits;
    s.copy_unflushed = copy_unflushed;
    s.copy_queued = copy_queued;
    s.copy_on_gpu = copy_on_gpu;
    s.submit_us = submit_us;
    s.submit_max_us = submit_max_us;
    s.submit_before_us = submit_before_us;
    s.submit_ring_us = submit_ring_us;
    s.submit_layout_us = submit_layout_us;
    s.submit_exec_us = submit_exec_us;
    s.submit_drain_us = submit_drain_us;
    s.desc_copy_us = desc_copy_us;
    s.desc_make_us = desc_make_us;
    s.desc_o3_us = desc_o3_us;
    s.desc_sweep_us = desc_sweep_us;
    s.desc_max_thr_us = desc_max_thr_us;
    s.desc_max_thr_tid = desc_max_thr_tid;
    s.pso_wait_us = pso_wait_us;
    s.pso_waits = pso_waits;
    s.rt_us = rt_us;
    s.rt_lock_wait_us = rt_lock_wait_us;
    s.rt_calls = rt_calls;
    s.rt_allocs = rt_allocs;
    s.rt_read_us = rt_read_us;
    s.utm_us = utm_us;
    s.utm_calls = utm_calls;
    s.utm_tiles = utm_tiles;
    s.mem_lock_held_us = mem_lock_held_us;
    s.mem_lock_wait_us = mem_lock_wait_us;
    s.rt_stage_us = rt_stage_us;
    s.rt_max_call_us = rt_max_call_us;
    s.gap_tail_us = qpc_to_us(prev_out, present_ret);
    s.gap_thr_wait_us = gap_thr_wait_us;
    s.gap_thr_wait_max_us = gap_thr_wait_max_us;
    s.gap_thr_wait_max_call = gap_thr_wait_max_call;
    s.gap_thr_wait_max_on = gap_thr_wait_max_on;
    s.gap_call_us = gap_call_us;
    s.gap_call_max_us = gap_call_max_us;
    s.gap_call_max_site = gap_call_max_site;
    s.gap_rise_us = gap_rise_us;
    s.wire_game_waits = wire_game_waits;
    s.wire_game_max_site = wire_game_max_site;
    k
}

/// The fence of frame `k`'s last submit completed at `t` (gfx's watcher).
pub fn card_done(k: u64, t: u64) {
    with(k, |r| r.card = t);
}

/// Our Present of frame `k` returned; DXGI counts it as present `dxgi`.
pub fn presented(k: u64, dxgi: u32) {
    let t = qpc();
    with(k, |r| {
        r.out = t;
        r.dxgi = dxgi;
    });
    gap_open(t);
}

/// Where the screen moments come from, and the swap chain's presentation (logged on change, and
/// on the scorecard).
static SOURCE: Mutex<(&str, String)> = Mutex::new(("", String::new()));

fn set_source(src: Option<&'static str>, mode: Option<&str>) {
    let mut s = SOURCE.lock().unwrap_or_else(|e| e.into_inner());
    let before = (s.0, s.1.clone());
    if let Some(x) = src {
        s.0 = x;
    }
    if let Some(m) = mode {
        s.1 = m.to_string();
    }
    if (s.0, s.1.as_str()) != (before.0, before.1.as_str()) {
        drop(s);
        crate::log!("frames: on-screen source: {}", source_line());
    }
}

/// The swap chain's presentation, for the source line (gfx: flip model or not, and the
/// presentation mode DXGI reports).
pub fn mode(what: &str) {
    set_source(None, Some(what));
}

/// The source line: which of Windows' reports the screen moments came from, and how frames
/// were presented.
pub fn source_line() -> String {
    let s = SOURCE.lock().unwrap_or_else(|e| e.into_inner());
    [s.0, s.1.as_str()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join("; ")
}

/// DXGI's frame statistics: present `present` was shown at refresh `present_refresh`; refresh
/// `sync_refresh` happened at counter time `sync_qpc`; `period` is ticks per refresh.
pub fn dxgi_stats(present: u32, present_refresh: u32, sync_refresh: u32, sync_qpc: u64, period: u64) {
    if present == 0 || sync_qpc == 0 {
        return;
    }
    set_source(Some("DXGI frame statistics"), None);
    let at = sync_qpc.saturating_sub(sync_refresh.wrapping_sub(present_refresh) as u64 * period);
    let mut r = rows();
    if let Some(row) = r.iter_mut().rev().take(64).find(|x| x.dxgi == present) {
        if row.screen == 0 {
            row.screen = at;
        }
    }
}

/// DWM_TIMING_INFO, as dwmapi.h lays it out (packed to one byte).
#[repr(C, packed)]
#[derive(Default, Clone, Copy)]
struct DwmTiming {
    size: u32,
    rate: [u32; 2],
    qpc_refresh_period: u64,
    rate_compose: [u32; 2],
    qpc_vblank: u64,
    c_refresh: u64,
    c_dx_refresh: u32,
    qpc_compose: u64,
    c_frame: u64,
    c_dx_present: u32,
    c_refresh_frame: u64,
    c_frame_submitted: u64,
    c_dx_present_submitted: u32,
    c_frame_confirmed: u64,
    c_dx_present_confirmed: u32,
    c_refresh_confirmed: u64,
    c_dx_refresh_confirmed: u32,
    c_frames_late: u64,
    c_frames_outstanding: u32,
    c_frame_displayed: u64,
    qpc_frame_displayed: u64,
    c_refresh_frame_displayed: u64,
    c_frame_complete: u64,
    qpc_frame_complete: u64,
    c_frame_pending: u64,
    qpc_frame_pending: u64,
    c_frames_displayed: u64,
    c_frames_complete: u64,
    c_frames_pending: u64,
    c_frames_available: u64,
    c_frames_dropped: u64,
    c_frames_missed: u64,
    c_refresh_next_displayed: u64,
    c_refresh_next_presented: u64,
    c_refreshes_displayed: u64,
    c_refreshes_presented: u64,
    c_refresh_started: u64,
    c_pixels_received: u64,
    c_pixels_drawn: u64,
    c_buffers_empty: u64,
}

/// The desktop compositor's refresh period in counter ticks (0: unknown).
pub fn dwm_period() -> u64 {
    dwm().map_or(0, |t| t.qpc_refresh_period)
}

fn dwm() -> Option<DwmTiming> {
    #[link(name = "dwmapi", kind = "raw-dylib")]
    extern "system" {
        fn DwmGetCompositionTimingInfo(hwnd: isize, info: *mut DwmTiming) -> i32;
    }
    let mut t = DwmTiming { size: std::mem::size_of::<DwmTiming>() as u32, ..Default::default() };
    (unsafe { DwmGetCompositionTimingInfo(0, &mut t) } >= 0).then_some(t)
}

/// No DXGI statistics this time: from the desktop compositor's timing, each frame presented and
/// not yet seen is given the first vertical blank at or after our Present returned, on the
/// compositor's refresh grid (its latest blank and period), once that blank has passed.
/// Approximate: the earliest the compositor could show it, not a report that it did.
pub fn no_dxgi_stats() {
    let Some(t) = dwm() else { return };
    let (vb, period) = (t.qpc_vblank, t.qpc_refresh_period);
    if vb == 0 || period == 0 {
        return;
    }
    set_source(Some("the desktop compositor's timing (approximate: the first vertical blank after our Present; DXGI gave no frame statistics)"), None);
    let mut r = rows();
    for row in r.iter_mut().rev().take(8) {
        if row.out != 0 && row.screen == 0 && row.out <= vb {
            row.screen = first_blank(row.out, vb, period);
        }
    }
}

/// The first blank at or after `out` on the grid through `vb` (at or after `out`) with `period`.
fn first_blank(out: u64, vb: u64, period: u64) -> u64 {
    vb - (vb - out) / period * period
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// (count, [median, p99, worst] of call to screen, the parts' medians) of `rows`.
fn stats(rows: &[Row]) -> Option<(usize, [f64; 3], [f64; 3])> {
    let all: Vec<[f64; 4]> = rows.iter().filter_map(Row::parts).collect();
    if all.is_empty() {
        return None;
    }
    let mut c: Vec<f64> = all.iter().map(|p| p[0]).collect();
    let worst = c.iter().cloned().fold(f64::NAN, f64::max);
    let part = |i: usize| pct(&mut all.iter().map(|p| p[i]).collect::<Vec<_>>(), 0.5);
    let parts = [part(1), part(2), part(3)];
    Some((all.len(), [pct(&mut c, 0.5), pct(&mut c, 0.99), worst], parts))
}

static LINE_FROM: AtomicU64 = AtomicU64::new(0);

/// The per-second line's part: frames since the last line whose screen moment is in (the two
/// newest wait for theirs), plus median `card_busy_ms` when timed intervals arrived for them.
/// With the display's median part (present call to screen, less ours and the card).
pub(crate) fn line() -> (String, Option<f64>) {
    let (from, to, st) = {
        let r = rows();
        let to = r.len().saturating_sub(2);
        let from = (LINE_FROM.swap(to as u64, Relaxed) as usize).min(to);
        (from, to, stats(&r[from..to]))
    };
    let busy_part = if to > from {
        let map = CARD_INTERVALS.lock().unwrap_or_else(|e| e.into_inner());
        let mpt = ms_per_tick();
        let mut busy: Vec<f64> = map
            .range((from as u64 + 1)..=(to as u64))
            .map(|(_, sp)| sp.ticks() as f64 * mpt)
            .filter(|&v| v > 0.0)
            .collect();
        if !busy.is_empty() {
            format!(", card busy ms median {:.1}", pct(&mut busy, 0.5))
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    match st {
        Some((n, c, p)) => (
            format!(
                ", call to screen ms median {:.1} p99 {:.1} worst {:.1} (issuing {:.1} + ours and card {:.1} + display {:.1}; {n} frames){busy_part}",
                c[0], c[1], c[2], p[0], p[1], p[2]
            ),
            Some(p[2]),
        ),
        None => (busy_part, None),
    }
}

/// The scorecard's rows (markdown) and JSON members.
pub(crate) fn score(first_world: Option<u64>) -> (String, String) {
    let (row_len, st) = {
        let r = rows();
        (r.len(), stats(&r))
    };
    let (all_busy, world_busy) = {
        let map = CARD_INTERVALS.lock().unwrap_or_else(|e| e.into_inner());
        let all = card_busy_stats(&map, 1);
        let world = match first_world {
            Some(fw) => card_busy_stats(&map, fw.saturating_add(1)),
            None => (0, f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        };
        (all, world)
    };
    let num = |x: f64| if x.is_finite() { format!("{x:.3}") } else { "null".into() };
    let src = source_line();
    let (mut md, mut json) = match st {
        Some((n, c, p)) => (
            format!("| Engine call to screen ms median / p99 / worst ({n} frames; {src}) | {} / {} / {} |\n| ... issuing / ours and the card / the display (medians) | {} / {} / {} |\n", num(c[0]), num(c[1]), num(c[2]), num(p[0]), num(p[1]), num(p[2])),
            format!("  \"call_to_screen_ms\": {{ \"frames\": {n}, \"refresh_ms\": {}, \"median\": {}, \"p99\": {}, \"worst\": {}, \"issuing_median\": {}, \"ours_and_card_median\": {}, \"display_median\": {}, \"source\": \"{}\" }},\n", num(dwm_period() as f64 * ms_per_tick()), num(c[0]), num(c[1]), num(c[2]), num(p[0]), num(p[1]), num(p[2]), src.replace('"', "'")),
        ),
        None => (format!("| Engine call to screen | no frame with all its moments ({row_len} frames; {}) |\n", if src.is_empty() { "no on-screen source" } else { &src }), String::new()),
    };
    if all_busy.0 > 0 {
        md.push_str(&format!(
            "| Card busy ms p50 / p90 / p99 / mean (union over queues, {} frames) | {} / {} / {} / {} |\n",
            all_busy.0,
            num(all_busy.1),
            num(all_busy.2),
            num(all_busy.3),
            num(all_busy.4),
        ));
    } else {
        md.push_str("| Card busy ms (union over queues) | no timed intervals reported |\n");
    }
    if world_busy.0 > 0 {
        md.push_str(&format!(
            "| World card busy ms p50 / p90 / p99 / mean ({} frames after present {}) | {} / {} / {} / {} |\n",
            world_busy.0,
            first_world.unwrap_or(0),
            num(world_busy.1),
            num(world_busy.2),
            num(world_busy.3),
            num(world_busy.4),
        ));
    }
    json.push_str(&format!(
        "  \"card_busy_ms\": {{ \"frames\": {}, \"p50\": {}, \"p90\": {}, \"p99\": {}, \"mean\": {}, \"world\": {{ \"frames\": {}, \"p50\": {}, \"p90\": {}, \"p99\": {}, \"mean\": {} }} }},\n",
        all_busy.0,
        num(all_busy.1),
        num(all_busy.2),
        num(all_busy.3),
        num(all_busy.4),
        world_busy.0,
        num(world_busy.1),
        num(world_busy.2),
        num(world_busy.3),
        num(world_busy.4),
    ));
    (md, json)
}

/// `<run>.frames.tsv`: one row a frame, the moments in milliseconds from the first frame's call.
pub(crate) fn write(path: &std::path::Path) {
    let r = rows().clone();
    let busy_map = CARD_INTERVALS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mpt = ms_per_tick();
    let t0 = r.iter().find(|x| x.call != 0).map_or(0, |x| x.call);
    let ms = |t: u64| if t == 0 { "-".to_string() } else { format!("{:.3}", (t as f64 - t0 as f64) * mpt) };
    let mut s = format!("# frames: moments in ms from frame 1's present call; on-screen source: {}\nframe\tfirst\tfirst_submit\tlast_submit\tsubmits\tcall\tcard\tout\tscreen\tdxgi_present\tcall_to_screen\tissuing\tours_and_card\tdisplay\tcard_busy_ms\n", source_line());
    for (i, x) in r.iter().enumerate() {
        let p = x.parts().map_or(["-".to_string(), "-".to_string(), "-".to_string(), "-".to_string()], |p| p.map(|v| format!("{v:.3}")));
        let busy = match busy_map.get(&(i as u64 + 1)).map(CardSpan::ticks).filter(|&t| t > 0) {
            Some(t) => format!("{:.3}", t as f64 * mpt),
            None => "-".to_string(),
        };
        s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", i + 1, ms(x.first), ms(x.first_submit), ms(x.last_submit), x.submits, ms(x.call), ms(x.card), ms(x.out), ms(x.screen), x.dxgi, p[0], p[1], p[2], p[3], busy));
    }
    if let Err(e) = std::fs::write(path, s) {
        crate::log!("frames: {}: {e}", path.display());
    }
}

/// `<run>.slow-frames.tsv` and log summary: deterministic per-frame CPU sync waits and copy-fence
/// stage breakdown (Stage A unflushed, Stage B submitter/UTM queued, Stage C on-GPU) for world
/// frames (or all frames if no world present occurred).
pub(crate) fn write_sync_report(path: &std::path::Path, first_world: Option<u64>) {
    let r = rows().clone();
    let sr = SYNC_ROWS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let samples = COPY_SAMPLES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let busy_map = CARD_INTERVALS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if r.is_empty() {
        return;
    }
    let min_frame = first_world.map_or(1, |fw| fw + 1);
    let mpt = ms_per_tick();
    let t0 = r.iter().find(|x| x.call != 0).map_or(0, |x| x.call);
    let dms = |a: u64, b: u64| if a == 0 || b <= a { 0.0 } else { (b - a) as f64 * mpt };

    // Copy-fence wait summary by queue kind (strictly in world scope when world frames exist).
    let scope_samples: Vec<&CopyWaitSample> = samples.iter().filter(|s| s.frame >= min_frame).collect();
    if !scope_samples.is_empty() {
        let mut totals_ms: Vec<f64> = scope_samples.iter().map(|s| s.total_us as f64 / 1000.0).collect();
        let sum_ms: f64 = totals_ms.iter().sum();
        let sum_a: f64 = scope_samples.iter().map(|s| s.stage_a_us as f64 / 1000.0).sum();
        let sum_b: f64 = scope_samples.iter().map(|s| s.stage_b_us as f64 / 1000.0).sum();
        let sum_c: f64 = scope_samples.iter().map(|s| s.stage_c_us as f64 / 1000.0).sum();
        let p50 = pct(&mut totals_ms, 0.50);
        let p95 = pct(&mut totals_ms, 0.95);
        let p99 = pct(&mut totals_ms, 0.99);
        let worst = totals_ms.iter().cloned().fold(0.0f64, f64::max);
        let mut by_q = [(0usize, 0.0f64, 0.0f64); 3];
        let mut by_class = [0.0f64; 7];
        for s in &scope_samples {
            let k = (s.kind as usize).min(2);
            let ms = s.total_us as f64 / 1000.0;
            by_q[k].0 += 1;
            by_q[k].1 += ms;
            by_q[k].2 = by_q[k].2.max(ms);
            for (bit, slot) in by_class.iter_mut().enumerate() {
                if s.class_mask & (1u16 << bit) != 0 {
                    *slot += ms;
                }
            }
        }
        let mut unflushed = 0u64;
        let mut queued = 0u64;
        let mut on_gpu = 0u64;
        for (i, s) in sr.iter().enumerate() {
            if (i as u64 + 1) >= min_frame {
                unflushed += s.copy_unflushed as u64;
                queued += s.copy_queued as u64;
                on_gpu += s.copy_on_gpu as u64;
            }
        }
        crate::log!(
            "sync: copy-fence waits ({} watched in scope >= frame {min_frame}; observed waits: unflushed={unflushed} queued={queued} on_gpu={on_gpu}): sum={sum_ms:.1} ms (stageA_unflushed={sum_a:.1} stageB_sub={sum_b:.1} stageC_gpu={sum_c:.1}), p50={p50:.2} p95={p95:.2} p99={p99:.2} max={worst:.2} ms; by_queue sync={}({:.1}ms,max={:.2}) tex={}({:.1}ms,max={:.2}) gate={}({:.1}ms,max={:.2}); by_class_ms WIN={:.1} TEX={:.1} PROC={:.1} ZTILE={:.1} CMP={:.1} BUF={:.1} GATE={:.1}",
            scope_samples.len(),
            by_q[0].0, by_q[0].1, by_q[0].2,
            by_q[1].0, by_q[1].1, by_q[1].2,
            by_q[2].0, by_q[2].1, by_q[2].2,
            by_class[0], by_class[1], by_class[2], by_class[3], by_class[4], by_class[5], by_class[6],
        );
    }

    fn short_site(site: &str) -> &str {
        if site.is_empty() {
            "-"
        } else {
            site.rsplit(['\\', '/']).next().unwrap_or(site)
        }
    }

    struct SlowRow {
        frame: usize,
        submits: u32,
        t_call_ms: f64,
        d_call_ms: f64,
        ap_ms: f64,
        rec_ms: f64,
        iss_ms: f64,
        card_lag_ms: f64,
        card_busy_ms: f64,
        sync: SyncRow,
    }
    let mut all_scope: Vec<SlowRow> = Vec::new();
    for i in 1..r.len() {
        let frame = i + 1;
        if (frame as u64) < min_frame {
            continue;
        }
        let prev = r[i - 1];
        let cur = r[i];
        if prev.call == 0 || cur.call == 0 {
            continue;
        }
        let d_call_ms = dms(prev.call, cur.call);
        let ap_base = if prev.out != 0 { prev.out } else { prev.call };
        let ap_ms = dms(ap_base, cur.first);
        let rec_ms = dms(cur.first, cur.last_submit);
        let iss_ms = dms(cur.first, cur.call);
        let card_lag_ms = dms(cur.call, cur.card);
        let card_busy_ms = busy_map.get(&(frame as u64)).map_or(0.0, |sp| sp.ticks() as f64 * mpt);
        let sync = sr.get(i).copied().unwrap_or_default();
        all_scope.push(SlowRow {
            frame,
            submits: cur.submits,
            t_call_ms: dms(t0, cur.call),
            d_call_ms,
            ap_ms,
            rec_ms,
            iss_ms,
            card_lag_ms,
            card_busy_ms,
            sync,
        });
    }

    let (_, slow_ms, _) = crate::meter::frame_budget_ms();
    let mut slow: Vec<&SlowRow> = all_scope.iter().filter(|x| x.d_call_ms >= slow_ms).collect();
    let normal: Vec<&SlowRow> = all_scope.iter().filter(|x| x.d_call_ms < slow_ms).collect();
    let slow_tag = if (slow_ms - slow_ms.round()).abs() < 1e-6 {
        format!("{:.0}ms", slow_ms)
    } else {
        format!("{slow_ms:.1}ms")
    };
    let slow_label = format!("slow >={slow_tag}");
    let normal_label = format!("normal <{slow_tag}");

    // World-scope summary comparing submit & descriptor time in slow (>=40 ms) vs normal (<40 ms) frames.
    if !all_scope.is_empty() {
        let summarize = |label: &str, slice: &[&SlowRow]| {
            if slice.is_empty() {
                return;
            }
            let n = slice.len() as f64;
            let mut sub_ms: Vec<f64> = slice.iter().map(|x| x.sync.submit_us as f64 / 1000.0).collect();
            let sub_sum: f64 = sub_ms.iter().sum();
            let sub_p50 = pct(&mut sub_ms, 0.50);
            let sub_p95 = pct(&mut sub_ms, 0.95);
            let sub_max = sub_ms.iter().cloned().fold(0.0f64, f64::max);
            let bef: f64 = slice.iter().map(|x| x.sync.submit_before_us as f64 / 1000.0).sum();
            let ring: f64 = slice.iter().map(|x| x.sync.submit_ring_us as f64 / 1000.0).sum();
            let ran: f64 = slice.iter().map(|x| x.sync.ran_before_us as f64 / 1000.0).sum();
            let lay: f64 = slice.iter().map(|x| x.sync.submit_layout_us as f64 / 1000.0).sum();
            let ex: f64 = slice.iter().map(|x| x.sync.submit_exec_us as f64 / 1000.0).sum();
            let dr: f64 = slice.iter().map(|x| x.sync.submit_drain_us as f64 / 1000.0).sum();
            let other = (sub_sum - (bef + ring + ran + lay + ex + dr)).max(0.0);
            let d_cp_sum: f64 = slice.iter().map(|x| x.sync.desc_copy_us as f64 / 1000.0).sum();
            let d_mk_sum: f64 = slice.iter().map(|x| x.sync.desc_make_us as f64 / 1000.0).sum();
            let d_o3_sum: f64 = slice.iter().map(|x| x.sync.desc_o3_us as f64 / 1000.0).sum();
            let d_sw_sum: f64 = slice.iter().map(|x| x.sync.desc_sweep_us as f64 / 1000.0).sum();
            let mut d_thr: Vec<f64> = slice.iter().map(|x| x.sync.desc_max_thr_us as f64 / 1000.0).collect();
            let d_thr_sum: f64 = d_thr.iter().sum();
            let desc_part = if d_cp_sum > 0.0 || d_mk_sum > 0.0 || d_sw_sum > 0.0 {
                let d_p50 = pct(&mut d_thr, 0.50);
                let d_p95 = pct(&mut d_thr, 0.95);
                let d_max = d_thr.iter().cloned().fold(0.0f64, f64::max);
                format!(
                    "; desc_max_thr mean={:.2} p50={:.2} p95={:.2} max={:.2} ms (all-thr mean: copy={:.2} make={:.2} o3={:.2} sweep={:.2} ms)",
                    d_thr_sum / n, d_p50, d_p95, d_max,
                    d_cp_sum / n, d_mk_sum / n, d_o3_sum / n, d_sw_sum / n
                )
            } else {
                String::new()
            };
            crate::log!(
                "sync: submit+desc ({label}, {} frames >= frame {min_frame}): submit sum={sub_sum:.1}ms mean={:.2} p50={sub_p50:.2} p95={sub_p95:.2} max={sub_max:.2}ms (before={bef:.1} ring={ring:.1} ran={ran:.1} layout={lay:.1} exec={ex:.1} drain={dr:.1} other={other:.1} ms){desc_part}",
                slice.len(),
                sub_sum / n,
            );
        };
        summarize(&slow_label, &slow);
        summarize(&normal_label, &normal);

        let summarize_s0 = |label: &str, slice: &[&SlowRow]| {
            if slice.is_empty() {
                return;
            }
            let n = slice.len() as f64;
            let sum_ms = |f: fn(&SyncRow) -> u64| slice.iter().map(|x| f(&x.sync) as f64 / 1000.0).sum::<f64>();
            let max_ms = |f: fn(&SyncRow) -> u64| slice.iter().map(|x| f(&x.sync) as f64 / 1000.0).fold(0.0f64, f64::max);
            let rt_sum = sum_ms(|s| s.rt_us);
            let rt_lock = sum_ms(|s| s.rt_lock_wait_us);
            let rt_read = sum_ms(|s| s.rt_read_us);
            let rt_calls: u64 = slice.iter().map(|x| x.sync.rt_calls as u64).sum();
            let rt_allocs: u64 = slice.iter().map(|x| x.sync.rt_allocs as u64).sum();
            let pso_sum = sum_ms(|s| s.pso_wait_us);
            let pso_n: u64 = slice.iter().map(|x| x.sync.pso_waits as u64).sum();
            let utm_sum = sum_ms(|s| s.utm_us);
            let utm_n: u64 = slice.iter().map(|x| x.sync.utm_calls as u64).sum();
            let utm_t: u64 = slice.iter().map(|x| x.sync.utm_tiles as u64).sum();
            let mem_h = sum_ms(|s| s.mem_lock_held_us);
            let mem_w = sum_ms(|s| s.mem_lock_wait_us);
            let pr_f = sum_ms(|s| s.present_fence_us);
            let pr_d = sum_ms(|s| s.dxgi_present_us);
            let pr_o3 = sum_ms(|s| s.o3_present_us);
            crate::log!(
                "sync: s0 ({label}, {} frames): rt={rt_sum:.1}ms(mean={:.2} max={:.2} lock={rt_lock:.1} read={rt_read:.1} calls={rt_calls} allocs={rt_allocs}) pso={pso_sum:.1}ms(n={pso_n} max={:.2}) utm={utm_sum:.1}ms(n={utm_n} tiles={utm_t} max={:.2}) mem_lock={mem_h:.1}ms(wait={mem_w:.1}) present(fence={pr_f:.1} dxgi={pr_d:.1} o3={pr_o3:.1} ms)",
                slice.len(),
                rt_sum / n,
                max_ms(|s| s.rt_us),
                max_ms(|s| s.pso_wait_us),
                max_ms(|s| s.utm_us),
            );
        };
        summarize_s0(&slow_label, &slow);
        summarize_s0(&normal_label, &normal);

        // The ray-tracing calls by stage and the start gap, each as its mean a frame.
        let summarize_stages = |label: &str, slice: &[&SlowRow]| {
            if slice.is_empty() {
                return;
            }
            let n = slice.len() as f64;
            let mean = |f: &dyn Fn(&SyncRow) -> u64| slice.iter().map(|x| f(&x.sync) as f64 / 1000.0).sum::<f64>() / n;
            let stages: Vec<String> = RT_STAGE_COLUMNS.iter().map(|&(stage, name)| format!("{}={:.3}", name.trim_start_matches("rt_").trim_end_matches("_ms"), mean(&|s| s.rt_stage_us[stage]))).collect();
            let rises: Vec<String> = GAP_SUM_COLUMNS.iter().enumerate().map(|(i, name)| format!("{}={:.3}", name.trim_start_matches("gap_").trim_end_matches("_ms"), mean(&|s| s.gap_rise_us[i]))).collect();
            crate::log!(
                "sync: rt stages and start gap ({label}, {} frames), mean ms a frame: rt lock={:.3} read={:.3} {} (longest call mean={:.3} max={:.3}); gap ap={:.3} tail={:.3} present thread waits={:.3} listened calls={:.3} rises {}",
                slice.len(),
                mean(&|s| s.rt_lock_wait_us),
                mean(&|s| s.rt_read_us),
                stages.join(" "),
                mean(&|s| s.rt_max_call_us),
                slice.iter().map(|x| x.sync.rt_max_call_us as f64 / 1000.0).fold(0.0f64, f64::max),
                slice.iter().map(|x| x.ap_ms).sum::<f64>() / n,
                mean(&|s| s.gap_tail_us),
                mean(&|s| s.gap_thr_wait_us),
                mean(&|s| s.gap_call_us),
                rises.join(" "),
            );
        };
        summarize_stages(&slow_label, &slow);
        summarize_stages(&normal_label, &normal);
    }

    // The columns added after the first 57 follow them in this order (scripts read by name).
    let mut header = String::from(
        "frame\tt_call_ms\td_call_ms\tap_ms\trec_ms\tiss_ms\tcard_lag_ms\tcopy_waits\tcopy_unflushed\tcopy_queued\tcopy_gpu\tcopy_max_ms\tcopy_max_q\tcopy_a_ms\tcopy_b_ms\tcopy_c_ms\tcopy_class\tsettle_ms\twire_game_ms\twire_game_max_ms\twire_bg_ms\twire_hold_max_ms\twire_hold_site\ttex_make_ms\treadback_ms\twriteback_ms\tran_before_ms\tbg_pace_ms\tsubmits\tsubmit_ms\tsubmit_max_ms\tsubmit_before_ms\tsubmit_ring_ms\tsubmit_layout_ms\tsubmit_exec_ms\tsubmit_drain_ms\tdesc_copy_ms\tdesc_make_ms\tdesc_o3_ms\tdesc_sweep_ms\tdesc_max_thr_ms\tdesc_max_thr_tid\tpso_wait_ms\tpso_waits\trt_ms\trt_lock_wait_ms\trt_calls\trt_allocs\trt_read_ms\tutm_ms\tutm_calls\tutm_tiles\tmem_lock_held_ms\tmem_lock_wait_ms\tpresent_fence_ms\tdxgi_present_ms\to3_present_ms",
    );
    header.push_str("\trt_max_call_ms");
    for (_, name) in RT_STAGE_COLUMNS {
        header.push('\t');
        header.push_str(name);
    }
    header.push_str("\tgap_tail_ms\tgap_thr_wait_ms\tgap_thr_wait_max_ms\tgap_thr_wait_on\tgap_call_ms\tgap_call_max_ms\tgap_call_site");
    for name in GAP_SUM_COLUMNS {
        header.push('\t');
        header.push_str(name);
    }
    header.push_str("\twire_game_waits\twire_game_max_site\tcard_busy_ms");
    header.push('\n');
    let added = |s: &SyncRow, card_busy_ms: f64| -> String {
        let ms = |us: u64| format!("\t{:.3}", us as f64 / 1000.0);
        let mut t = ms(s.rt_max_call_us);
        for (stage, _) in RT_STAGE_COLUMNS {
            t.push_str(&ms(s.rt_stage_us[stage]));
        }
        t.push_str(&ms(s.gap_tail_us));
        t.push_str(&ms(s.gap_thr_wait_us));
        t.push_str(&ms(s.gap_thr_wait_max_us));
        t.push('\t');
        t.push_str(&if s.gap_thr_wait_max_us == 0 { "-".to_string() } else { crate::waits::what(s.gap_thr_wait_max_call as usize, s.gap_thr_wait_max_on).replace(['\t', '\n', '\r'], " ") });
        t.push_str(&ms(s.gap_call_us));
        t.push_str(&ms(s.gap_call_max_us));
        t.push('\t');
        t.push_str(if s.gap_call_max_site.is_empty() { "-" } else { s.gap_call_max_site });
        for us in s.gap_rise_us {
            t.push_str(&ms(us));
        }
        t.push_str(&format!("\t{}\t{}\t{:.3}", s.wire_game_waits, short_site(s.wire_game_max_site), card_busy_ms));
        t
    };
    let line = |x: &SlowRow| -> String {
        let s = &x.sync;
        let mut l = format!(
            "{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
            x.frame,
            x.t_call_ms,
            x.d_call_ms,
            x.ap_ms,
            x.rec_ms,
            x.iss_ms,
            x.card_lag_ms,
            s.copy_waits,
            s.copy_unflushed,
            s.copy_queued,
            s.copy_on_gpu,
            s.copy_max_us as f64 / 1000.0,
            if s.copy_max_us > 0 { copy_queue_name(s.copy_max_kind) } else { "-" },
            s.copy_max_a_us as f64 / 1000.0,
            s.copy_max_b_us as f64 / 1000.0,
            s.copy_max_c_us as f64 / 1000.0,
            copy_class_str(s.copy_class_mask),
            s.settle_us as f64 / 1000.0,
            s.wire_game_us as f64 / 1000.0,
            s.wire_game_max_us as f64 / 1000.0,
            s.wire_bg_us as f64 / 1000.0,
            s.wire_hold_max_us as f64 / 1000.0,
            short_site(s.wire_hold_max_site),
            s.tex_make_us as f64 / 1000.0,
            s.readback_us as f64 / 1000.0,
            s.writeback_us as f64 / 1000.0,
            s.ran_before_us as f64 / 1000.0,
            s.tex_pace_us as f64 / 1000.0,
            x.submits,
            s.submit_us as f64 / 1000.0,
            s.submit_max_us as f64 / 1000.0,
            s.submit_before_us as f64 / 1000.0,
            s.submit_ring_us as f64 / 1000.0,
            s.submit_layout_us as f64 / 1000.0,
            s.submit_exec_us as f64 / 1000.0,
            s.submit_drain_us as f64 / 1000.0,
            s.desc_copy_us as f64 / 1000.0,
            s.desc_make_us as f64 / 1000.0,
            s.desc_o3_us as f64 / 1000.0,
            s.desc_sweep_us as f64 / 1000.0,
            s.desc_max_thr_us as f64 / 1000.0,
            s.desc_max_thr_tid,
            s.pso_wait_us as f64 / 1000.0,
            s.pso_waits,
            s.rt_us as f64 / 1000.0,
            s.rt_lock_wait_us as f64 / 1000.0,
            s.rt_calls,
            s.rt_allocs,
            s.rt_read_us as f64 / 1000.0,
            s.utm_us as f64 / 1000.0,
            s.utm_calls,
            s.utm_tiles,
            s.mem_lock_held_us as f64 / 1000.0,
            s.mem_lock_wait_us as f64 / 1000.0,
            s.present_fence_us as f64 / 1000.0,
            s.dxgi_present_us as f64 / 1000.0,
            s.o3_present_us as f64 / 1000.0,
        );
        l.push_str(&added(s, x.card_busy_ms));
        l.push('\n');
        l
    };
    let mut tsv = header.clone();
    for x in &slow {
        tsv.push_str(&line(x));
    }
    if let Err(e) = std::fs::write(path, tsv) {
        crate::log!("frames: {}: {e}", path.display());
    }
    // The frames on time, to set the late ones against: every `ONTIME_STEP`th of them with the
    // same columns in `<run>.ontime-frames.tsv` (a file of its own: the slow file's rows are all
    // late), and each column's spread over all of them in the log.
    const ONTIME_STEP: usize = 4;
    if !normal.is_empty() {
        let mut tsv = header.clone();
        for x in normal.iter().step_by(ONTIME_STEP) {
            tsv.push_str(&line(x));
        }
        let ontime = path.with_file_name(path.file_name().map_or(String::new(), |n| n.to_string_lossy().replace(".slow-frames.tsv", ".ontime-frames.tsv")));
        if ontime != path {
            if let Err(e) = std::fs::write(&ontime, tsv) {
                crate::log!("frames: {}: {e}", ontime.display());
            }
        }
        crate::log!("sync: on-time frames (<40 ms; {} frames >= frame {min_frame}; every {ONTIME_STEP}th is a row of the on-time file), each column's mean p50 p90 p99 max:", normal.len());
        let names: Vec<&str> = header.trim_end().split('\t').collect();
        let cells: Vec<Vec<String>> = normal.iter().map(|x| line(x).trim_end().split('\t').map(str::to_string).collect()).collect();
        let mut text = String::new();
        for (c, name) in names.iter().enumerate().skip(2) {
            let mut v: Vec<f64> = cells.iter().filter_map(|r| r.get(c)?.parse::<f64>().ok()).collect();
            if v.len() != cells.len() || name.ends_with("_tid") {
                continue;
            }
            let max = v.iter().cloned().fold(0.0f64, f64::max);
            if max == 0.0 {
                continue;
            }
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            text.push_str(&format!("  {name} {mean:.3} {:.3} {:.3} {:.3} {max:.3}\n", pct(&mut v, 0.50), pct(&mut v, 0.90), pct(&mut v, 0.99)));
        }
        crate::log!("{}", text.trim_end_matches('\n'));
    }

    slow.sort_by(|a, b| b.d_call_ms.total_cmp(&a.d_call_ms));
    let top: Vec<&SlowRow> = slow.into_iter().filter(|x| x.d_call_ms >= 80.0).take(15).collect();
    if !top.is_empty() {
        crate::log!("sync: top {} slow frames (>=80 ms, scope >= frame {min_frame}):", top.len());
        for x in top {
            let s = &x.sync;
            crate::log!(
                "  frame {:>5} t={:>7.1}ms d_call={:>6.1}ms (ap={:>5.1} rec={:>5.1} iss={:>5.1} card={:>5.1} busy={:>5.1}) copy_max={:>5.1}ms[{} A={:.1} B={:.1} C={:.1} {}] wire_g={:.1}(max={:.1}) wire_bg={:.1} hold_max={:.1}[{}] tex_mk={:.1} settle={:.1} rb={:.1} wb={:.1} ran={:.1} bg_pace={:.1} sub={:.1}(n={} max={:.1} bef={:.1} rng={:.1} lay={:.1} ex={:.1} dr={:.1}) desc_thr={:.1}(cp={:.1} mk={:.1} o3={:.1} sw={:.1}) pso={:.1}(n={}) rt={:.1}(lk={:.1} rd={:.1} n={} al={}) utm={:.1}(n={} t={}) mem={:.1}(w={:.1}) pr(f={:.1} dx={:.1} o3={:.1})",
                x.frame,
                x.t_call_ms,
                x.d_call_ms,
                x.ap_ms,
                x.rec_ms,
                x.iss_ms,
                x.card_lag_ms,
                x.card_busy_ms,
                s.copy_max_us as f64 / 1000.0,
                if s.copy_max_us > 0 { copy_queue_name(s.copy_max_kind) } else { "-" },
                s.copy_max_a_us as f64 / 1000.0,
                s.copy_max_b_us as f64 / 1000.0,
                s.copy_max_c_us as f64 / 1000.0,
                copy_class_str(s.copy_class_mask),
                s.wire_game_us as f64 / 1000.0,
                s.wire_game_max_us as f64 / 1000.0,
                s.wire_bg_us as f64 / 1000.0,
                s.wire_hold_max_us as f64 / 1000.0,
                short_site(s.wire_hold_max_site),
                s.tex_make_us as f64 / 1000.0,
                s.settle_us as f64 / 1000.0,
                s.readback_us as f64 / 1000.0,
                s.writeback_us as f64 / 1000.0,
                s.ran_before_us as f64 / 1000.0,
                s.tex_pace_us as f64 / 1000.0,
                s.submit_us as f64 / 1000.0,
                x.submits,
                s.submit_max_us as f64 / 1000.0,
                s.submit_before_us as f64 / 1000.0,
                s.submit_ring_us as f64 / 1000.0,
                s.submit_layout_us as f64 / 1000.0,
                s.submit_exec_us as f64 / 1000.0,
                s.submit_drain_us as f64 / 1000.0,
                s.desc_max_thr_us as f64 / 1000.0,
                s.desc_copy_us as f64 / 1000.0,
                s.desc_make_us as f64 / 1000.0,
                s.desc_o3_us as f64 / 1000.0,
                s.desc_sweep_us as f64 / 1000.0,
                s.pso_wait_us as f64 / 1000.0,
                s.pso_waits,
                s.rt_us as f64 / 1000.0,
                s.rt_lock_wait_us as f64 / 1000.0,
                s.rt_read_us as f64 / 1000.0,
                s.rt_calls,
                s.rt_allocs,
                s.utm_us as f64 / 1000.0,
                s.utm_calls,
                s.utm_tiles,
                s.mem_lock_held_us as f64 / 1000.0,
                s.mem_lock_wait_us as f64 / 1000.0,
                s.present_fence_us as f64 / 1000.0,
                s.dxgi_present_us as f64 / 1000.0,
                s.o3_present_us as f64 / 1000.0,
            );
        }
    }
}

/// The rows so far (tests).
pub fn snapshot() -> Vec<Row> {
    rows().clone()
}

/// Sync rows so far (tests).
pub fn sync_snapshot() -> Vec<SyncRow> {
    SYNC_ROWS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    /// A frame's moments land in its row by number, the screen moment by DXGI's present count,
    /// and the parts add up to call to screen.
    #[test]
    fn a_frame_is_stamped_by_number_and_its_parts_add_up() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        issuing();
        submitted();
        submitted();
        let k = present_called();
        presented(k, 1000 + k as u32);
        let out = snapshot()[k as usize - 1].out;
        let tick = (1.0 / ms_per_tick()) as u64; // a millisecond
        dxgi_stats(1000 + k as u32, 7, 9, out + 20 * tick, 8 * tick);
        let r = snapshot()[k as usize - 1];
        assert_eq!(r.submits, 2);
        assert!(r.first != 0 && r.first <= r.first_submit && r.first_submit <= r.last_submit && r.last_submit <= r.call && r.call <= r.out);
        assert_eq!(r.screen, out + 4 * tick, "two refreshes of 8 ms before the sync time");
        let p = r.parts().unwrap();
        assert!((p[0] - (p[1] + p[2] + p[3])).abs() < 1e-6);
        assert!((p[3] - 4.0).abs() < 0.01);
        assert_eq!(first_blank(105, 130, 10), 110);
        assert_eq!(first_blank(110, 130, 10), 110);
    }

    /// Copy-fence stage diagnostics classify Stage A (unflushed), Stage B (queued in submitter),
    /// and Stage C (on GPU) accurately and split completion latency across the three stages.
    #[test]
    fn copy_fence_stage_diagnostics_split_stages_and_attribute_to_frame() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        register_copy_fence(0xDEAD_BEE0, COPY_QUEUE_SYNC);
        register_copy_fence(0xDEAD_BEE1, COPY_QUEUE_TEX);
        assert_eq!(copy_fence_kind(0xDEAD_BEE0), Some(COPY_QUEUE_SYNC));
        assert_eq!(copy_fence_kind(0xDEAD_BEE1), Some(COPY_QUEUE_TEX));
        assert_eq!(copy_fence_kind(0x1234), None);

        let tick = (1.0 / ms_per_tick()).round() as u64; // ~1 ms in QPC ticks
        let t0 = 1_000_000 * tick;
        let v_a = 7001u64;
        copy_batch_opened(COPY_QUEUE_SYNC, v_a, t0);
        // Observed before flush -> Stage A (unflushed)
        let (f_a, st_a) = copy_wait_observed(COPY_QUEUE_SYNC, v_a, t0 + 2 * tick);
        assert_eq!(st_a, 0, "before flush is Stage A");
        // Flushed at t0 + 5 ms, signalled at t0 + 9 ms, completed at t0 + 14 ms.
        copy_batch_flushed(COPY_QUEUE_SYNC, v_a, t0 + 5 * tick, COPY_CLASS_WIN_PAGE, 3, 2);
        let (_, st_b) = copy_wait_observed(COPY_QUEUE_SYNC, v_a, t0 + 6 * tick);
        assert_eq!(st_b, 1, "after flush, before signal is Stage B");
        copy_batch_signalled(COPY_QUEUE_SYNC, v_a, t0 + 9 * tick);
        let (_, st_c) = copy_wait_observed(COPY_QUEUE_SYNC, v_a, t0 + 10 * tick);
        assert_eq!(st_c, 2, "after signal is Stage C");

        copy_wait_completed(f_a, COPY_QUEUE_SYNC, v_a, t0 + 2 * tick, t0 + 14 * tick);
        add_settle_wait_us(1200);
        add_wire_game_wait_us(340);
        add_wire_game_wait_us(910);
        add_wire_bg_wait_us(4200);
        note_wire_game_wait_us(2000, "crates\\stream\\src\\wire.rs:1581");
        note_wire_game_wait_us(600, "wire.rs:1636");
        note_wire_hold_us(150, "wire.rs:100");
        note_wire_hold_us(2800, "crates\\stream\\src\\wire.rs:980");
        note_wire_hold_us(900, "wire.rs:200");
        add_tex_make_us(4500);
        let k = present_called();
        assert_eq!(k, f_a);
        let sr = sync_snapshot()[k as usize - 1];
        assert_eq!(sr.settle_us, 1200);
        assert_eq!(sr.wire_game_us, 3850);
        assert_eq!(sr.wire_game_max_us, 2000);
        assert_eq!((sr.wire_game_waits, sr.wire_game_max_site), (2, "crates\\stream\\src\\wire.rs:1581"), "the waits noted with their place");
        assert_eq!(sr.wire_bg_us, 4200);
        assert_eq!(sr.wire_hold_max_us, 2800);
        assert_eq!(sr.wire_hold_max_site, "crates\\stream\\src\\wire.rs:980");
        assert_eq!(sr.tex_make_us, 4500);
        assert_eq!(sr.copy_waits, 3);
        assert_eq!(sr.copy_unflushed, 1);
        assert_eq!(sr.copy_queued, 1);
        assert_eq!(sr.copy_on_gpu, 1);
        // Total = 12 ms = 3 ms Stage A + 4 ms Stage B + 5 ms Stage C.
        assert!((sr.copy_max_us as i64 - 12_000).abs() <= 50, "got {} us", sr.copy_max_us);
        assert!((sr.copy_max_a_us as i64 - 3_000).abs() <= 50, "got {} us", sr.copy_max_a_us);
        assert!((sr.copy_max_b_us as i64 - 4_000).abs() <= 50, "got {} us", sr.copy_max_b_us);
        assert!((sr.copy_max_c_us as i64 - 5_000).abs() <= 50, "got {} us", sr.copy_max_c_us);
        assert_eq!(sr.copy_max_kind, COPY_QUEUE_SYNC);
        assert_eq!(sr.copy_class_mask, COPY_CLASS_WIN_PAGE);
    }

    /// Per-frame submit and sampled descriptor timing accumulate cleanly per frame and reset on present.
    #[test]
    fn submit_and_descriptor_timing_accumulate_and_reset_per_frame() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        add_submit_timing_us(4200, 300, 150, 1900, 1400, 350);
        add_submit_timing_us(9800, 100, 250, 4100, 4800, 450);
        note_desc_frame_us(3100, 1400, 220, 650, 2400, 4242);
        let k1 = present_called();
        let sr1 = sync_snapshot()[k1 as usize - 1];
        assert_eq!(sr1.submit_us, 14_000);
        assert_eq!(sr1.submit_max_us, 9800);
        assert_eq!(sr1.submit_before_us, 400);
        assert_eq!(sr1.submit_ring_us, 400);
        assert_eq!(sr1.submit_layout_us, 6000);
        assert_eq!(sr1.submit_exec_us, 6200);
        assert_eq!(sr1.submit_drain_us, 800);
        assert_eq!(sr1.desc_copy_us, 3100);
        assert_eq!(sr1.desc_make_us, 1400);
        assert_eq!(sr1.desc_o3_us, 220);
        assert_eq!(sr1.desc_sweep_us, 650);
        assert_eq!(sr1.desc_max_thr_us, 2400);
        assert_eq!(sr1.desc_max_thr_tid, 4242);

        // Next frame starts clean at zero.
        let k2 = present_called();
        let sr2 = sync_snapshot()[k2 as usize - 1];
        assert_eq!(sr2.submit_us, 0);
        assert_eq!(sr2.submit_max_us, 0);
        assert_eq!(sr2.desc_copy_us, 0);
        assert_eq!(sr2.desc_max_thr_us, 0);
        assert_eq!(sr2.desc_max_thr_tid, 0);
    }

    /// S0 per-frame counters (PSO wait, RT builder, UTM, mem lock, present timings) accumulate
    /// cleanly per frame and reset on present.
    #[test]
    fn s0_counters_accumulate_and_reset_per_frame() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        add_pso_wait_us(12_500);
        add_rt_call_us(3400);
        add_rt_lock_wait_us(250);
        add_rt_alloc();
        add_rt_alloc();
        add_rt_read_us(1100);
        add_utm_us(800, 16);
        add_utm_us(400, 8);
        add_mem_lock_us(900, 150);
        let k1 = present_called();
        note_present_timing_us(k1, 2100, 4500, 300);
        let sr1 = sync_snapshot()[k1 as usize - 1];
        assert_eq!(sr1.pso_wait_us, 12_500);
        assert_eq!(sr1.pso_waits, 1);
        assert_eq!(sr1.rt_us, 3400);
        assert_eq!(sr1.rt_lock_wait_us, 250);
        assert_eq!(sr1.rt_calls, 1);
        assert_eq!(sr1.rt_allocs, 2);
        assert_eq!(sr1.rt_read_us, 1100);
        assert_eq!(sr1.utm_us, 1200);
        assert_eq!(sr1.utm_calls, 2);
        assert_eq!(sr1.utm_tiles, 24);
        assert_eq!(sr1.mem_lock_held_us, 900);
        assert_eq!(sr1.mem_lock_wait_us, 150);
        assert_eq!(sr1.present_fence_us, 2100);
        assert_eq!(sr1.dxgi_present_us, 4500);
        assert_eq!(sr1.o3_present_us, 300);

        let k2 = present_called();
        let sr2 = sync_snapshot()[k2 as usize - 1];
        assert_eq!(sr2.pso_wait_us, 0);
        assert_eq!(sr2.rt_us, 0);
        assert_eq!(sr2.rt_allocs, 0);
        assert_eq!(sr2.utm_us, 0);
        assert_eq!(sr2.mem_lock_held_us, 0);
        assert_eq!(sr2.present_fence_us, 0);
    }

    /// A builder call's stages reach the frame's row (the lock and read stages in the columns
    /// they had), and the start gap keeps what happened between our Present's return and the
    /// frame's first call, and nothing from after it.
    #[test]
    fn rt_stages_and_the_start_gap_land_in_the_frame_row() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let ms = (1.0 / ms_per_tick()).round() as u64;
        let mut stages = [0u64; RT_STAGES];
        stages[RT_LOCK] = ms / 2;
        stages[RT_READ] = ms;
        stages[RT_UNPACK] = 3 * ms;
        stages[RT_ALLOC] = 2 * ms;
        add_rt_call(7 * ms, &stages);
        add_rt_call(ms, &[0; RT_STAGES]);
        add_rt_read_us(250);
        let k0 = present_called();
        let s0 = sync_snapshot()[k0 as usize - 1];
        // Within 2 us: a millisecond is a whole number of ticks only on some counters.
        let near = |got: u64, want: u64| got.abs_diff(want) <= 2;
        assert_eq!(s0.rt_calls, 2);
        assert!(near(s0.rt_us, 8000) && near(s0.rt_max_call_us, 7000), "{s0:?}");
        assert!(near(s0.rt_lock_wait_us, 500) && near(s0.rt_read_us, 1250), "{s0:?}");
        assert!(near(s0.rt_stage_us[RT_UNPACK], 3000) && near(s0.rt_stage_us[RT_ALLOC], 2000) && s0.rt_stage_us[RT_HOME] == 0, "{s0:?}");

        assert_eq!(game_wait_begins(), 0, "no gap before our Present returned");
        presented(k0, 0);
        let wait = || std::thread::sleep(std::time::Duration::from_millis(4));
        let w = game_wait_begins();
        assert_ne!(w, 0);
        wait();
        game_wait_ends(w, 1, 0x1234);
        let c = gap_call_begins();
        assert_ne!(c, 0);
        wait();
        gap_call_ends(c, "a table[3]");
        add_wire_game_wait_us(700);
        present_returned();
        issuing();
        add_wire_game_wait_us(900);
        assert_eq!((game_wait_begins(), gap_call_begins()), (0, 0), "the gap closed at the first call");
        let k1 = present_called();
        let s1 = sync_snapshot()[k1 as usize - 1];
        assert!(s1.gap_thr_wait_us >= 3900 && s1.gap_thr_wait_us == s1.gap_thr_wait_max_us, "{s1:?}");
        assert_eq!((s1.gap_thr_wait_max_call, s1.gap_thr_wait_max_on), (1, 0x1234));
        // The listener's own tests may make calls meanwhile: theirs add to the sum, ours is the longest.
        assert!(s1.gap_call_max_us >= 3900 && s1.gap_call_us >= s1.gap_call_max_us && s1.gap_call_max_site == "a table[3]", "{s1:?}");
        assert!(s1.gap_tail_us >= 7800, "the present call returned after both waits: {s1:?}");
        assert_eq!(s1.gap_rise_us[0], 700, "the wire wait after the first call is not the gap's");
        assert_eq!(s1.wire_game_us, 1600);
        assert_eq!(s1.rt_stage_us, [0; RT_STAGES]);
        let k2 = present_called();
        let s2 = sync_snapshot()[k2 as usize - 1];
        assert_eq!((s2.gap_thr_wait_us, s2.gap_tail_us, s2.gap_rise_us), (0, 0, [0; GAP_SUMS]));
    }

    /// The slow-frames file keeps its first 57 columns in their order with the new ones after
    /// them, every row has a cell a column, and the on-time file has the same columns.
    #[test]
    fn the_report_keeps_its_columns_and_adds_the_on_time_file() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        issuing();
        let a = present_called();
        presented(a, 0);
        std::thread::sleep(std::time::Duration::from_millis(45));
        issuing();
        add_rt_call(5, &[0; RT_STAGES]);
        present_called();
        for _ in 0..3 {
            issuing();
            present_called();
        }
        let slow = std::env::temp_dir().join(format!("victory-host-test-{}.slow-frames.tsv", std::process::id()));
        let ontime = std::env::temp_dir().join(format!("victory-host-test-{}.ontime-frames.tsv", std::process::id()));
        write_sync_report(&slow, None);
        let (s, o) = (std::fs::read_to_string(&slow).unwrap(), std::fs::read_to_string(&ontime).unwrap());
        let _ = (std::fs::remove_file(&slow), std::fs::remove_file(&ontime));
        let header = s.lines().next().unwrap();
        assert_eq!(o.lines().next().unwrap(), header);
        let names: Vec<&str> = header.split('\t').collect();
        assert_eq!((names[0], names[44], names[56], names[57]), ("frame", "rt_ms", "o3_present_ms", "rt_max_call_ms"));
        assert_eq!(names.len(), 57 + 1 + RT_STAGE_COLUMNS.len() + 7 + GAP_SUMS + 3);
        assert!(names.contains(&"rt_unpack_ms") && names.contains(&"gap_thr_wait_on") && names.contains(&"gap_pso_wait_ms") && names.contains(&"gap_dstorage_io_ms") && names.contains(&"gap_dstorage_decode_ms") && names.contains(&"wire_game_max_site") && names.last() == Some(&"card_busy_ms"));
        let d_call = names.iter().position(|n| *n == "d_call_ms").unwrap();
        assert!(s.lines().count() >= 2 && o.lines().count() >= 2);
        for (file, late) in [(&s, true), (&o, false)] {
            for l in file.lines().skip(1) {
                let cells: Vec<&str> = l.split('\t').collect();
                assert_eq!(cells.len(), names.len(), "{l}");
                assert_eq!(cells[d_call].parse::<f64>().unwrap() >= 40.0, late, "{l}");
            }
        }

        // Dynamic 60 fps threshold: a ~25 ms frame is classified as slow (>= 20.0 ms).
        crate::meter::set_target_us(16_667);
        issuing();
        let b = present_called();
        presented(b, 0);
        std::thread::sleep(std::time::Duration::from_millis(25));
        issuing();
        present_called();
        let slow60 = std::env::temp_dir().join(format!("victory-host-test60-{}.slow-frames.tsv", std::process::id()));
        let ontime60 = std::env::temp_dir().join(format!("victory-host-test60-{}.ontime-frames.tsv", std::process::id()));
        write_sync_report(&slow60, None);
        crate::meter::set_target_us(0);
        let (s60, o60) = (std::fs::read_to_string(&slow60).unwrap(), std::fs::read_to_string(&ontime60).unwrap());
        let _ = (std::fs::remove_file(&slow60), std::fs::remove_file(&ontime60));
        assert!(s60.lines().skip(1).any(|l| {
            let v = l.split('\t').nth(d_call).unwrap().parse::<f64>().unwrap();
            (20.0..40.0).contains(&v)
        }), "25 ms frame must land in slow-frames.tsv at 60 fps");
        for (file, late) in [(&s60, true), (&o60, false)] {
            for l in file.lines().skip(1) {
                let cells: Vec<&str> = l.split('\t').collect();
                assert_eq!(cells[d_call].parse::<f64>().unwrap() >= 20.0, late, "{l}");
            }
        }
    }

    #[test]
    fn card_interval_merges_overlaps_sums_disjoint_and_ignores_degenerate() {
        let _g = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let tick = (1.0 / ms_per_tick()).round() as u64; // ~1 ms in QPC ticks

        // (a) Overlapping intervals across concurrent queues merge into union (NOT sum),
        //     including out-of-order late completions after present_called().
        issuing();
        let f_overlap = present_called();
        let base = 500_000 * tick;
        // Direct queue: [0, 10) ms; async compute queue: [3, 12) ms; RT queue: [8, 15) ms;
        // contained interval: [4, 7) ms. Sum would be 10+9+7+3 = 29 ms; union is [0, 15) = 15 ms.
        card_interval(f_overlap, base + 8 * tick, base + 15 * tick); // out of order!
        card_interval(f_overlap, base, base + 10 * tick);
        card_interval(f_overlap, base + 3 * tick, base + 12 * tick);
        card_interval(f_overlap, base + 4 * tick, base + 7 * tick);
        let got_overlap = card_busy_ms(f_overlap);
        assert!(
            (got_overlap - 15.0).abs() < 0.05,
            "overlapping intervals must merge into 15.0 ms union, got {got_overlap}"
        );

        // (b) Disjoint intervals sum properly, and a later bridging interval collapses them.
        issuing();
        let f_disjoint = present_called();
        card_interval(f_disjoint, base, base + 4 * tick);
        card_interval(f_disjoint, base + 10 * tick, base + 16 * tick);
        card_interval(f_disjoint, base + 20 * tick, base + 22 * tick);
        let got_disjoint = card_busy_ms(f_disjoint);
        assert!(
            (got_disjoint - 12.0).abs() < 0.05,
            "disjoint intervals 4 + 6 + 2 ms must sum to 12.0 ms, got {got_disjoint}"
        );
        // Late interval bridging [0, 4) and [10, 16) via [3, 11) -> [0, 16) + [20, 22) = 18 ms.
        card_interval(f_disjoint, base + 3 * tick, base + 11 * tick);
        let got_bridged = card_busy_ms(f_disjoint);
        assert!(
            (got_bridged - 18.0).abs() < 0.05,
            "bridging interval must merge to 18.0 ms union, got {got_bridged}"
        );

        // (c) Empty / degenerate intervals yield 0.0.
        issuing();
        let f_empty = present_called();
        assert_eq!(card_busy_ms(f_empty), 0.0);
        card_interval(0, base, base + 5 * tick); // present == 0 ignored
        assert_eq!(card_busy_ms(0), 0.0);
        card_interval(f_empty, base + 5 * tick, base + 5 * tick); // end == start ignored
        card_interval(f_empty, base + 10 * tick, base + 5 * tick); // end < start ignored
        assert_eq!(card_busy_ms(f_empty), 0.0);

        // Pure helper `merge_intervals` directly tested on degenerate + unsorted input.
        let mut raw = vec![(20, 10), (5, 5), (10, 20), (15, 25), (30, 35), (1, 10)];
        merge_intervals(&mut raw);
        assert_eq!(raw, vec![(1, 25), (30, 35)]);

        // frames.tsv includes `card_busy_ms` column with values for timed frames and `-` for empty.
        let ft = std::env::temp_dir().join(format!("victory-host-busy-{}.frames.tsv", std::process::id()));
        write(&ft);
        let text = std::fs::read_to_string(&ft).unwrap();
        let _ = std::fs::remove_file(&ft);
        let mut lines = text.lines().skip(1); // skip comment line
        let hdr = lines.next().unwrap();
        assert!(hdr.ends_with("\tcard_busy_ms"), "header: {hdr}");
        let mut found_overlap = false;
        let mut found_empty = false;
        for row in lines {
            let cols: Vec<&str> = row.split('\t').collect();
            let fnum: u64 = cols[0].parse().unwrap();
            let busy_col = *cols.last().unwrap();
            if fnum == f_overlap {
                let v: f64 = busy_col.parse().unwrap();
                assert!((v - 15.0).abs() < 0.05, "frames.tsv row: {row}");
                found_overlap = true;
            } else if fnum == f_empty {
                assert_eq!(busy_col, "-", "empty frame should write `-` in frames.tsv: {row}");
                found_empty = true;
            }
        }
        assert!(found_overlap && found_empty);

        // Scorecard JSON & markdown include card_busy_ms p50/p90/p99/mean.
        let (md, json) = score(None);
        assert!(md.contains("Card busy ms p50 / p90 / p99 / mean"), "{md}");
        assert!(json.contains("\"card_busy_ms\":") && json.contains("\"p50\":") && json.contains("\"p90\":") && json.contains("\"p99\":") && json.contains("\"mean\":"), "{json}");
    }
}
