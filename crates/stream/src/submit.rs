//! stream's copy queue, fed in order by one thread of its own: tile mappings, list runs and
//! signals are queued where the wire lock is held and made by the submitter outside it.
//!
//! Why (lanes2, the loading stall): a DirectStorage worker sat inside
//! `ID3D12CommandQueue::UpdateTileMappings` in the driver and the kernel, holding the wire lock,
//! while 16 other workers and the game's thread (`on_gpu_use`, from a bind) waited for the lock.
//! A queue call is a call into the driver that may wait for the driver's own work (paging,
//! the operating system's memory manager); none is made under the lock now. The order on the
//! queue is the order the calls were queued, which is the order they were made under the lock
//! before: a mapping queued before a list runs before it, a signal after the lists queued
//! before it. Every op holds its own references to what it names, so a resource or heap let go
//! meanwhile outlives the op that names it.

use std::collections::{BTreeMap, HashMap, VecDeque};
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// Switch `VICTORY_TILE_OPT=0` to disable (default on): holds pure tile ops across one
/// `map_regions` batch, drops same-batch overwritten mappings, and skips redundant NULL /
/// identical 1D buffer tile mappings on the copy-queue submitter.
pub(crate) fn tile_opt_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TILE_OPT").as_deref() != Ok("0"))
}

static REDUNDANT_WHOLE_NULL: host::Counter = host::Counter::new("stream: whole-resource NULL UpdateTileMappings calls whose resource had no mapped tiles");
static REDUNDANT_SUB_NULL: host::Counter = host::Counter::new("stream: subresource NULL UpdateTileMappings ops whose subresource had no mapped tiles");
static SKIPPED_WHOLE_NULL: host::Counter = host::Counter::new("stream: redundant whole-resource NULL UpdateTileMappings calls skipped (VICTORY_TILE_OPT)");
static SKIPPED_SUB_NULL: host::Counter = host::Counter::new("stream: redundant subresource NULL UpdateTileMappings ops skipped (VICTORY_TILE_OPT)");
static SKIPPED_REDUNDANT_1D: host::Counter = host::Counter::new("stream: redundant 1D buffer tiles skipped in UpdateTileMappings (VICTORY_TILE_OPT)");
static SUPERSEDED_WHOLE: host::Counter = host::Counter::new("stream: tile mapping ops superseded by a whole-resource mapping in the same batch (VICTORY_TILE_OPT)");
static SUPERSEDED_1D_TILES: host::Counter = host::Counter::new("stream: 1D buffer tiles superseded by a later mapping in the same batch (VICTORY_TILE_OPT)");
static SINGLE_OP_BATCH: host::Counter = host::Counter::new("stream: UpdateTileMappings calls from single-op batches");
static SPLIT_HEAP: host::Counter = host::Counter::new("stream: UpdateTileMappings batch splits on heap change (same resource)");
static SPLIT_OVERLAP_1D: host::Counter = host::Counter::new("stream: UpdateTileMappings batch splits on 1D tile overlap");
static SPLIT_OVERLAP_ND: host::Counter = host::Counter::new("stream: UpdateTileMappings batch splits on 2D/3D tile overlap");
static SWEEP_CALLS: host::Counter = host::Counter::new("stream: UpdateTileMappings calls from idle zero-tile sweep");
static SWEEP_TILES: host::Counter = host::Counter::new("stream: window tiles zero-mapped by idle background sweep");
static UNMAP_YIELDED_URGENT: host::Counter = host::Counter::new("stream: q_unmap tile batches yielded WDDM lock to urgent q_sync/q_tex work");
static TEX_YIELDED_SYNC: host::Counter = host::Counter::new("stream: q_tex tile batches yielded WDDM lock to urgent q_sync work");

/// Per-`D3dCard` coordinator allowing background `q_unmap` NULL sweeps and 0-VRAM shell
/// pre-warming to yield WDDM's adapter page-table lock whenever `q_sync` or `q_tex` has active
/// work (and allowing `q_tex` to yield to `q_sync`), while immediately resuming full speed if
/// a higher-priority queue enters a cross-queue `WaitComplete`.
#[derive(Default)]
pub(crate) struct UrgentGate {
    urgent_queued: AtomicUsize,
    sync_queued: AtomicUsize,
    unmap_waiters: AtomicUsize,
    sync_waiters: AtomicUsize,
    mu: Mutex<()>,
    cvar: Condvar,
}

impl UrgentGate {
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.urgent_queued.load(Ordering::Acquire) > 0 && self.unmap_waiters.load(Ordering::Acquire) == 0
    }

    #[inline]
    pub(crate) fn is_sync_active(&self) -> bool {
        self.sync_queued.load(Ordering::Acquire) > 0 && self.sync_waiters.load(Ordering::Acquire) == 0
    }

    #[inline]
    fn on_urgent_push(&self, n: usize, is_sync: bool) {
        if n > 0 {
            self.urgent_queued.fetch_add(n, Ordering::Release);
            if is_sync {
                self.sync_queued.fetch_add(n, Ordering::Release);
            }
        }
    }

    #[inline]
    fn on_urgent_done(&self, n: usize, is_sync: bool) {
        if n == 0 {
            return;
        }
        let wake_all = self.urgent_queued.fetch_sub(n, Ordering::AcqRel) == n;
        let wake_sync = is_sync && self.sync_queued.fetch_sub(n, Ordering::AcqRel) == n;
        if wake_all || wake_sync {
            let _g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
            self.cvar.notify_all();
        }
    }

    pub(crate) fn yield_briefly(&self) {
        if !self.is_active() {
            return;
        }
        let g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
        if self.is_active() {
            UNMAP_YIELDED_URGENT.hit();
            let _ = self.cvar.wait_timeout(g, std::time::Duration::from_micros(400));
        }
    }

    /// Briefly yield `q_tex` between resources when `q_sync` (which render submissions wait on)
    /// has active WDDM work queued and is not blocked waiting on another queue.
    pub(crate) fn yield_for_sync(&self) {
        if !self.is_sync_active() {
            return;
        }
        let g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
        if self.is_sync_active() {
            TEX_YIELDED_SYNC.hit();
            let _ = self.cvar.wait_timeout(g, std::time::Duration::from_micros(250));
        }
    }
}

struct UrgentWaiterGuard<'a>(&'a UrgentGate, bool);

impl<'a> UrgentWaiterGuard<'a> {
    fn new(gate: &'a UrgentGate, is_sync: bool) -> Self {
        gate.unmap_waiters.fetch_add(1, Ordering::AcqRel);
        if is_sync {
            gate.sync_waiters.fetch_add(1, Ordering::AcqRel);
        }
        let _g = gate.mu.lock().unwrap_or_else(|p| p.into_inner());
        gate.cvar.notify_all();
        Self(gate, is_sync)
    }
}

impl Drop for UrgentWaiterGuard<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.sync_waiters.fetch_sub(1, Ordering::AcqRel);
        }
        self.0.unmap_waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One call on a copy queue.
pub(crate) enum Op {
    /// UpdateTileMappings of a region of `res` (None: the whole resource) to `heap` from its
    /// tile `start` (no heap: to NULL). `linear_span` is `Some((lo, hi))` when the region covers
    /// a known non-box linear tile interval `[lo, hi)` within `region.Subresource`, allowing
    /// disjoint multi-run 2D/3D subresource mappings to coalesce into one `UpdateTileMappings`.
    Tiles {
        res: ID3D12Resource,
        region: Option<(D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILE_REGION_SIZE)>,
        heap: Option<ID3D12Heap>,
        start: u32,
        linear_span: Option<(u32, u32)>,
    },
    /// `tiles` tiles of `res` from tile `at`, every one mapped to the one tile `start` of `heap`
    /// (a shared tile of zeros: tiles with no memory of their own read it).
    OneTile { res: ID3D12Resource, at: u32, tiles: u32, heap: ID3D12Heap, start: u32 },
    /// Leave `tiles` consecutive 1D tiles of `res` from tile `at` at their prior mapping during a
    /// multi-range `UpdateTileMappings` batch (`D3D12_TILE_RANGE_FLAG_SKIP`).
    #[allow(dead_code)]
    Skip { res: ID3D12Resource, at: u32, tiles: u32 },
    /// `tiles` tiles of buffer `res` from tile `at`, mapped to a heap of zeros of `run` tiles
    /// (more than one) in runs: the buffer's tile `t` to the heap's tile `(first + t) % run`
    /// (`zero_runs`). `first` is the buffer's first tile in its window, so a window tile that
    /// two overlapping parts hold is the same tile of the heap in both. Zeros as `OneTile`'s
    /// are, and kept by the tracker as a `OneTile` to the heap's tile 0 is.
    Zeros { res: ID3D12Resource, at: u32, tiles: u32, heap: ID3D12Heap, run: u32, first: u32 },
    /// Register a newly created 1D window buffer part for paced idle background zero-tile
    /// sweeping. Processed in strict queue order before any tile ops on `res` so `TileTracker`
    /// tracks every tile of `res` from the start and the sweep never clobbers mapped card tiles.
    /// `run` and `first` as `Zeros` has them; run 1: every tile to the heap's one tile.
    ZeroSweepInit { res: ID3D12Resource, tiles: u32, heap: ID3D12Heap, run: u32, first: u32 },
    /// ExecuteCommandLists of `list`, then Signal(`fence`, `value`): the copy fence's value.
    /// `window_parts` lists any streaming window buffer parts touched by copies in `list`, so
    /// the submitter emits cross-queue GPU `Queue::Wait`s and publishes the signal atomically
    /// under `gfx::lock_window_part_gate()` right at execution time (preventing ERROR 1047).
    /// Run a pre-closed copy command list, signal `fence` with `value`, and register window-part syncs.
    #[cfg_attr(not(test), allow(dead_code))]
    Run { list: ID3D12CommandList, fence: ID3D12Fence, value: u64, window_parts: Vec<ID3D12Resource> },
    /// Close an open copy command list off `wire_lock`, execute it, signal `fence` with `value`,
    /// and register window-part syncs.
    CloseAndRun { list: ID3D12GraphicsCommandList, fence: ID3D12Fence, value: u64, window_parts: Vec<ID3D12Resource> },
    /// Signal(`fence`, `value`) after everything queued before (the converter's gate or a tile
    /// queue watermark). A refused one is signalled on the processor, so the fence is never left
    /// behind.
    Signal { fence: ID3D12Fence, value: u64 },
    /// Wait on the submitter thread until `fence.GetCompletedValue() >= value` before executing
    /// subsequent ops on this queue. Required by D3D12 before calling `UpdateTileMappings` on a
    /// non-simultaneous-access texture whose prior write/tilemapping ran on another queue (error
    /// 1047); runs off `wire_lock` on the background submitter thread.
    WaitComplete { fence: ID3D12Fence, value: u64 },
    /// GPU-side `ID3D12CommandQueue::Wait(fence, value)` before subsequent command-list
    /// executions (`Op::Run`), ordering GPU copy ops without CPU-blocking the submitter thread.
    QueueWait { fence: ID3D12Fence, value: u64 },
}

impl Op {
    fn kind(&self) -> u8 {
        match self {
            Op::Tiles { .. } | Op::OneTile { .. } | Op::Zeros { .. } | Op::Skip { .. } => 1,
            Op::Run { .. } | Op::CloseAndRun { .. } => 2,
            Op::Signal { .. } => 3,
            Op::ZeroSweepInit { .. } => 4,
            Op::WaitComplete { .. } => 5,
            Op::QueueWait { .. } => 6,
        }
    }
}

const KINDS: [&str; 7] = [
    "idle",
    "UpdateTileMappings",
    "ExecuteCommandLists and Signal",
    "a gate Signal",
    "zero-tile sweep init",
    "cross-queue fence wait",
    "cross-queue GPU wait",
];

/// Every submitter's (a run has one to three; a test process several): calls queued, not yet made.
static QUEUED: AtomicUsize = AtomicUsize::new(0);
/// What the primary sync submitter is in (KINDS), and the sync copy fence's last value signalled.
static IN: AtomicU8 = AtomicU8::new(0);
pub(crate) static COPY_SIGNALLED: AtomicU64 = AtomicU64::new(0);
static REFUSED: host::Counter = host::Counter::new("stream: copy-queue signals the driver refused (logged; a gate's passed on the processor)");

#[inline]
fn note_copy_signalled(value: u64) {
    COPY_SIGNALLED.fetch_max(value, Ordering::AcqRel);
}

struct Shared {
    /// `(queued ops, closed, active page-batch hold count)`.
    ops: Mutex<(VecDeque<Op>, bool, usize)>,
    more: Condvar,
    /// Window parts still being swept to the shared zero tile in the background.
    sweep_pending: AtomicUsize,
    /// Whether this submitter sees both map and unmap ops for textures and may skip NULL unmaps
    /// that `TileTracker` believes are redundant (`false` for cross-queue `q_unmap` / `q_tex`).
    track_redundant_nulls: bool,
    /// Whether this submitter is the primary sync copy queue (updates `IN`/`COPY_SIGNALLED`).
    is_primary_sync: bool,
    /// Whether this submitter is the background NULL-unmap queue (`q_unmap`).
    is_unmap: bool,
    /// Optional per-`D3dCard` WDDM priority coordinator shared across `q_sync`, `q_tex`, `q_unmap`.
    urgent_gate: Option<Arc<UrgentGate>>,
    /// How long barrier-free pure tile ops linger to coalesce before draining (`500 us` for
    /// latency-sensitive queues; `2 ms` for background NULL unmaps).
    linger_timeout: std::time::Duration,
    /// Short queue label (`q_sync`, `q_tex`, `q_unmap`) for slow-call logging.
    queue_tag: &'static str,
    /// Per-queue diagnostic counter name for `Op::WaitComplete` CPU wait time.
    wait_metric: &'static str,
    /// Per-submitter lock-free diagnostics for hang/removal reports.
    queued: AtomicUsize,
    in_kind: AtomicU8,
    signalled: AtomicU64,
    utm_us: AtomicU64,
    #[cfg(test)]
    force_opt: AtomicBool,
    /// A test's driver: while set, every UpdateTileMappings blocks inside the call (the second:
    /// the submitter is in one).
    #[cfg(test)]
    block: Mutex<(bool, bool)>,
    #[cfg(test)]
    unblocked: Condvar,
}

/// Lock-free handle for `copy_queue_report()` to inspect any submitter's state.
#[derive(Clone)]
pub(crate) struct SubmitterStats(Weak<Shared>);

impl SubmitterStats {
    pub(crate) fn report(&self) -> Option<(usize, &'static str, u64, u64)> {
        let s = self.0.upgrade()?;
        let q = s.queued.load(Ordering::Relaxed);
        let k = KINDS[s.in_kind.load(Ordering::Relaxed) as usize % KINDS.len()];
        let sig = s.signalled.load(Ordering::Acquire);
        let utm_us = s.utm_us.load(Ordering::Relaxed);
        Some((q, k, sig, utm_us))
    }
}

static LIVE_SUBMITTERS: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// Maximum tile ops drained per barrier-free batch in `run()`.
const MAX_TILE_BATCH: usize = 4096;

/// The unmap queue's ops queued (the batch being made among them) up to which it looks for
/// urgent work before every resource of a batch; past it, before every eighth as before, so a
/// long streaming burst cannot hold the memory its unmaps give back.
const UNMAP_YIELD_BACKLOG: usize = 2 * MAX_TILE_BATCH;

/// Whether the unmap queue looks for urgent work (`UrgentGate::yield_briefly`) before resource
/// `res_idx` of a tile batch, with `queued` ops on its queue. An unmap gives memory back and
/// nothing waits for it; a copy the game's submission waits for does, and both end in the
/// same lock of the adapter. Before every eighth resource only, eight unmap calls ran back to
/// back while a copy stood ready: 23,496 looks for 342,359 unmap calls in a 250 s panning run.
fn unmap_yields_at(res_idx: usize, queued: usize) -> bool {
    (res_idx & 7) == 0 || queued <= UNMAP_YIELD_BACKLOG
}
/// Pure tile ops accumulate briefly when no barrier is queued so concurrent arrivals coalesce,
/// draining immediately once this many ops arrive or `LINGER_TIMEOUT` elapses.
const LINGER_THRESHOLD: usize = 256;
const LINGER_TIMEOUT: std::time::Duration = std::time::Duration::from_micros(500);
/// Paced idle background sweep chunk size (~4 ms CPU / ~45 ms GPU paging on RX 9070 XT) and
/// pause between chunks (~37% WDDM paging duty cycle) so boot and menu frames stay smooth while
/// the full 24 GiB window still finishes sweeping before world load.
/// (Those figures are of every tile mapped to one tile. In runs, `zero_runs`, a chunk of
/// tiles none of which is mapped yet is 4 ranges; the chunk and the pace are left as they were.)
const SWEEP_CHUNK: u32 = 2048;
const SWEEP_PACE: std::time::Duration = std::time::Duration::from_millis(120);
/// Hold the background sweep for large (live-game) window parts until the first present lands
/// (capped at 5 s) so boot `CreateCommittedResource`/`MakeResident` gets uncontended WDDM paging.
const SWEEP_BOOT_HOLD: std::time::Duration = std::time::Duration::from_secs(5);

/// Whether the submitter can drain immediately (without waiting for the linger timeout).
#[inline]
fn drain_now(g: &(VecDeque<Op>, bool, usize)) -> bool {
    if g.1 {
        return true;
    }
    if g.0.is_empty() {
        return false;
    }
    if g.0.iter().any(|o| o.kind() != 1) {
        return true;
    }
    if g.2 == 0 {
        g.0.len() >= LINGER_THRESHOLD
    } else {
        g.0.len() >= MAX_TILE_BATCH
    }
}

/// Whether `push`/`push_many` needs to wake the submitter thread (either immediate drain, or the
/// queue just became non-empty while not held so the thread can start the short linger timer).
#[inline]
fn should_wake(g: &(VecDeque<Op>, bool, usize), was_empty: bool) -> bool {
    drain_now(g) || (was_empty && !g.0.is_empty() && g.2 == 0)
}

#[inline]
fn opt_on(s: &Shared) -> bool {
    #[cfg(test)]
    if s.force_opt.load(Ordering::Relaxed) {
        return true;
    }
    let _ = s;
    tile_opt_on()
}

/// Bracket a `map_regions` page-mapping batch across live submitters: while held, pure tile ops
/// accumulate until the batch ends, `MAX_TILE_BATCH` is reached, or a `Run`/`Signal` barrier
/// arrives.
pub(crate) fn set_page_batch(begin: bool) {
    let mut subs = LIVE_SUBMITTERS.lock().unwrap_or_else(|p| p.into_inner());
    subs.retain(|w| {
        let Some(s) = w.upgrade() else { return false };
        let mut g = s.ops.lock().unwrap_or_else(|p| p.into_inner());
        let was_held = g.2 > 0;
        if begin {
            g.2 += 1;
        } else {
            g.2 = g.2.saturating_sub(1);
        }
        if drain_now(&g) || (was_held && g.2 == 0 && !g.0.is_empty()) {
            s.more.notify_one();
        }
        true
    });
}

/// The copy queue's own thread; ended (after the calls queued) when the card goes.
pub(crate) struct Submitter {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Submitter {
    #[cfg(test)]
    pub(crate) fn new(queue: ID3D12CommandQueue) -> Submitter {
        Self::new_with_gate(queue, "stream card submitter", true, true, true, None)
    }

    #[allow(dead_code)]
    pub(crate) fn new_with(
        queue: ID3D12CommandQueue,
        thread_name: &'static str,
        track_redundant_nulls: bool,
        participate_page_batch: bool,
        is_primary_sync: bool,
    ) -> Submitter {
        Self::new_with_gate(queue, thread_name, track_redundant_nulls, participate_page_batch, is_primary_sync, None)
    }

    pub(crate) fn new_with_gate(
        queue: ID3D12CommandQueue,
        thread_name: &'static str,
        track_redundant_nulls: bool,
        participate_page_batch: bool,
        is_primary_sync: bool,
        urgent_gate: Option<Arc<UrgentGate>>,
    ) -> Submitter {
        let is_unmap = thread_name.contains("unmap");
        let (queue_tag, wait_metric) = if is_primary_sync {
            ("q_sync", "stream: microseconds q_sync submitter waited for cross-queue fence completion")
        } else if thread_name.contains("tex") {
            ("q_tex", "stream: microseconds q_tex submitter waited for cross-queue fence completion")
        } else {
            ("q_unmap", "stream: microseconds q_unmap submitter waited for cross-queue fence completion")
        };
        // The unmap queue waits longer for more of a burst's ops than the copy queues: nothing
        // waits for an unmap, and ops of one resource gathered into one batch make fewer calls.
        let linger_timeout = if is_unmap {
            std::time::Duration::from_millis(8)
        } else if is_primary_sync {
            std::time::Duration::from_micros(150)
        } else {
            LINGER_TIMEOUT
        };
        let shared = Arc::new(Shared {
            ops: Mutex::new((VecDeque::new(), false, 0)),
            more: Condvar::new(),
            sweep_pending: AtomicUsize::new(0),
            track_redundant_nulls,
            is_primary_sync,
            is_unmap,
            urgent_gate,
            linger_timeout,
            queue_tag,
            wait_metric,
            queued: AtomicUsize::new(0),
            in_kind: AtomicU8::new(0),
            signalled: AtomicU64::new(0),
            utm_us: AtomicU64::new(0),
            #[cfg(test)]
            force_opt: AtomicBool::new(false),
            #[cfg(test)]
            block: Mutex::new((false, false)),
            #[cfg(test)]
            unblocked: Condvar::new(),
        });
        if participate_page_batch {
            let mut subs = LIVE_SUBMITTERS.lock().unwrap_or_else(|p| p.into_inner());
            subs.retain(|w| w.strong_count() > 0);
            subs.push(Arc::downgrade(&shared));
        }
        let s = shared.clone();
        let thread = std::thread::Builder::new().name(thread_name.into()).spawn(move || run(&queue, &s)).expect("a card submitter thread");
        Submitter { shared, thread: Some(thread) }
    }

    pub(crate) fn stats(&self) -> SubmitterStats {
        SubmitterStats(Arc::downgrade(&self.shared))
    }

    /// `op` made after every call queued before it. Takes only the submitter's own short lock.
    pub(crate) fn push(&self, op: Op) {
        let mut g = self.shared.ops.lock().unwrap_or_else(|p| p.into_inner());
        let was_empty = g.0.is_empty();
        if matches!(op, Op::ZeroSweepInit { .. }) {
            self.shared.sweep_pending.fetch_add(1, Ordering::Release);
        }
        g.0.push_back(op);
        self.shared.queued.fetch_add(1, Ordering::Relaxed);
        QUEUED.fetch_add(1, Ordering::Relaxed);
        if !self.shared.is_unmap {
            if let Some(gate) = self.shared.urgent_gate.as_ref() {
                gate.on_urgent_push(1, self.shared.is_primary_sync);
            }
        }
        if should_wake(&g, was_empty) {
            self.shared.more.notify_one();
        }
    }

    /// Push a batch of ops atomically under one lock acquisition so the submitter sees them
    /// together and can coalesce `UpdateTileMappings` calls.
    pub(crate) fn push_many(&self, ops: impl IntoIterator<Item = Op>) {
        let mut g = self.shared.ops.lock().unwrap_or_else(|p| p.into_inner());
        let was_empty = g.0.is_empty();
        let before = g.0.len();
        for op in ops {
            if matches!(op, Op::ZeroSweepInit { .. }) {
                self.shared.sweep_pending.fetch_add(1, Ordering::Release);
            }
            g.0.push_back(op);
        }
        let added = g.0.len() - before;
        if added > 0 {
            self.shared.queued.fetch_add(added, Ordering::Relaxed);
            QUEUED.fetch_add(added, Ordering::Relaxed);
            if !self.shared.is_unmap {
                if let Some(gate) = self.shared.urgent_gate.as_ref() {
                    gate.on_urgent_push(added, self.shared.is_primary_sync);
                }
            }
            if should_wake(&g, was_empty) {
                self.shared.more.notify_one();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn set_force_opt(&self, on: bool) {
        self.shared.force_opt.store(on, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_hold(&self, begin: bool) {
        let mut g = self.shared.ops.lock().unwrap_or_else(|p| p.into_inner());
        let was_held = g.2 > 0;
        if begin {
            g.2 += 1;
        } else {
            g.2 = g.2.saturating_sub(1);
        }
        if drain_now(&g) || (was_held && g.2 == 0 && !g.0.is_empty()) {
            self.shared.more.notify_one();
        }
    }

    /// Number of window parts still pending in the background zero-tile sweep.
    #[cfg(test)]
    pub(crate) fn sweep_pending(&self) -> usize {
        self.shared.sweep_pending.load(Ordering::Acquire)
    }

    /// Calls queued here and not yet made.
    #[cfg(test)]
    pub(crate) fn queued(&self) -> usize {
        self.shared.ops.lock().unwrap_or_else(|p| p.into_inner()).0.len()
    }

    /// A test's driver: UpdateTileMappings blocks inside the call while `on`.
    #[cfg(test)]
    pub(crate) fn block_tiles(&self, on: bool) {
        self.shared.block.lock().unwrap().0 = on;
        self.shared.unblocked.notify_all();
    }

    /// A test's driver: `block_tiles` from a handle of its own, used with no other lock held (a
    /// test's guard lets a blocked call go even while another thread holds the wire lock inside
    /// it: lane S, round 3i, two hung stream test binaries).
    #[cfg(test)]
    pub(crate) fn tiles_handle(&self) -> impl Fn(bool) + Send + 'static {
        let s = self.shared.clone();
        move |on| {
            s.block.lock().unwrap_or_else(|p| p.into_inner()).0 = on;
            s.unblocked.notify_all();
        }
    }

    /// The submitter is inside a blocked UpdateTileMappings.
    #[cfg(test)]
    pub(crate) fn in_blocked_tiles(&self) -> bool {
        self.shared.block.lock().unwrap().1
    }
}

impl Drop for Submitter {
    fn drop(&mut self) {
        self.shared.ops.lock().unwrap_or_else(|p| p.into_inner()).1 = true;
        self.shared.more.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Submitter-local state tracker (single thread, zero locks) that identifies redundant NULL and
/// 1D buffer tile mappings so `REDUNDANT_WHOLE_NULL` / `REDUNDANT_SUB_NULL` are counted on every
/// run and skipped when `VICTORY_TILE_OPT=1`.
#[derive(Default)]
struct TileTracker {
    heap_ids: HashMap<usize, u32>,
    next_heap_id: u32,
    /// Per 1D buffer `rptr` that has used `OneTile`: encoded `(heap_id, reuse_bit, tile_offset)`
    /// per 64 KiB tile (`0` = NULL).
    buf_tiles: HashMap<usize, Vec<u64>>,
    /// Per non-tracked resource `rptr`: `subresource -> mapped_tile_count` (`u32::MAX` when box or
    /// partial unmap makes exact tile count unknown until whole-resource NULL).
    tex_mapped: HashMap<usize, HashMap<u32, u32>>,
}

impl TileTracker {
    fn heap_id(&mut self, hptr: usize) -> u32 {
        if let Some(&id) = self.heap_ids.get(&hptr) {
            return id;
        }
        self.next_heap_id = self.next_heap_id.saturating_add(1).max(1);
        let id = self.next_heap_id;
        self.heap_ids.insert(hptr, id);
        id
    }

    #[inline]
    fn encode(hid: u32, start: u32, reuse_single: bool) -> u64 {
        ((hid as u64) << 32) | ((reuse_single as u64) << 31) | ((start & 0x7fff_ffff) as u64)
    }

    fn ensure_buf(&mut self, res: &ID3D12Resource) -> &mut Vec<u64> {
        let rptr = res.as_raw() as usize;
        self.buf_tiles.entry(rptr).or_insert_with(|| {
            let tiles = (unsafe { res.GetDesc() }.Width / 65_536) as usize;
            vec![0u64; tiles]
        })
    }

    fn ensure_buf_len(&mut self, res: &ID3D12Resource, tiles: u32) -> &mut Vec<u64> {
        let rptr = res.as_raw() as usize;
        let v = self.buf_tiles.entry(rptr).or_insert_with(|| vec![0u64; tiles as usize]);
        if v.len() < tiles as usize {
            v.resize(tiles as usize, 0);
        }
        v
    }

    /// Returns `true` if the op is redundant (already in the exact target state). Updates tracker
    /// state unconditionally.
    fn apply_whole(&mut self, rptr: usize, has_heap: bool) -> bool {
        if has_heap {
            self.buf_tiles.remove(&rptr);
            self.tex_mapped.entry(rptr).or_default().insert(0, u32::MAX);
            false
        } else {
            let had_buf = self.buf_tiles.remove(&rptr).is_some_and(|v| v.into_iter().any(|x| x != 0));
            let had_tex = self.tex_mapped.remove(&rptr).is_some();
            let redundant = !had_buf && !had_tex;
            if redundant {
                REDUNDANT_WHOLE_NULL.hit();
            }
            redundant
        }
    }

    fn apply_one_tile(&mut self, res: &ID3D12Resource, at: u32, tiles: u32, hptr: usize, start: u32) -> bool {
        if tiles == 0 {
            return true;
        }
        let hid = self.heap_id(hptr);
        let val = Self::encode(hid, start, true);
        let state = self.ensure_buf(res);
        let lo = at as usize;
        let hi = lo.saturating_add(tiles as usize);
        if hi > state.len() {
            state.resize(hi, 0);
        }
        let slice = &mut state[lo..hi];
        if slice.iter().all(|&x| x == val) {
            return true;
        }
        slice.fill(val);
        false
    }

    fn apply_tiles(&mut self, res: &ID3D12Resource, at: &D3D12_TILED_RESOURCE_COORDINATE, size: &D3D12_TILE_REGION_SIZE, heap: Option<&ID3D12Heap>, start: u32) -> bool {
        let rptr = res.as_raw() as usize;
        let linear_1d = at.Subresource == 0 && at.Y == 0 && at.Z == 0 && !size.UseBox.as_bool();
        if linear_1d && self.buf_tiles.contains_key(&rptr) {
            let count = size.NumTiles as usize;
            if count == 0 {
                return true;
            }
            let hid = heap.map(|h| self.heap_id(h.as_raw() as usize));
            let state = self.buf_tiles.get_mut(&rptr).unwrap();
            let lo = at.X as usize;
            let hi = lo.saturating_add(count);
            if hi > state.len() {
                state.resize(hi, 0);
            }
            let same = (0..count).all(|k| {
                let want = hid.map_or(0, |id| Self::encode(id, start + k as u32, false));
                state[lo + k] == want
            });
            if same {
                return true;
            }
            for k in 0..count {
                state[lo + k] = hid.map_or(0, |id| Self::encode(id, start + k as u32, false));
            }
            return false;
        }

        if heap.is_some() {
            let sub = self.tex_mapped.entry(rptr).or_default();
            if !size.UseBox.as_bool() && at.X == 0 && at.Y == 0 && at.Z == 0 {
                let e = sub.entry(at.Subresource).or_insert(0);
                *e = if *e == u32::MAX { u32::MAX } else { e.saturating_add(size.NumTiles) };
            } else if !size.UseBox.as_bool() {
                let e = sub.entry(at.Subresource).or_insert(0);
                *e = if *e == u32::MAX { u32::MAX } else { e.saturating_add(size.NumTiles) };
            } else {
                sub.insert(at.Subresource, u32::MAX);
            }
            false
        } else {
            let Some(sub) = self.tex_mapped.get_mut(&rptr) else {
                REDUNDANT_SUB_NULL.hit();
                return true;
            };
            if !size.UseBox.as_bool() && !sub.contains_key(&at.Subresource) {
                REDUNDANT_SUB_NULL.hit();
                return true;
            }
            if !size.UseBox.as_bool() && at.X == 0 && at.Y == 0 && at.Z == 0 {
                if let Some(&held) = sub.get(&at.Subresource) {
                    if held != u32::MAX && size.NumTiles >= held {
                        sub.remove(&at.Subresource);
                        if sub.is_empty() {
                            self.tex_mapped.remove(&rptr);
                        }
                    } else {
                        sub.insert(at.Subresource, u32::MAX);
                    }
                }
            }
            false
        }
    }
}

fn span_1d(op: &Op) -> Option<(u32, u32)> {
    match op {
        Op::OneTile { at, tiles, .. } | Op::Zeros { at, tiles, .. } if *tiles > 0 => Some((*at, at.saturating_add(*tiles))),
        Op::Tiles { region: Some((c, sz)), .. } if c.Subresource == 0 && c.Y == 0 && c.Z == 0 && !sz.UseBox.as_bool() && sz.NumTiles > 0 => {
            Some((c.X, c.X.saturating_add(sz.NumTiles)))
        }
        _ => None,
    }
}

/// Whether disjoint merged intervals in `spans` completely cover `[lo, hi)`.
#[inline]
fn spans_cover(spans: &BTreeMap<u32, u32>, lo: u32, hi: u32) -> bool {
    spans.range(..=lo).next_back().is_some_and(|(_, &end)| end >= hi)
}

/// Whether any disjoint interval in `spans` intersects `[lo, hi)`.
#[inline]
fn spans_overlap(spans: &BTreeMap<u32, u32>, lo: u32, hi: u32) -> bool {
    lo < hi && spans.range(..hi).next_back().is_some_and(|(_, &end)| end > lo)
}

/// Insert `[lo, hi)` into disjoint sorted intervals `spans`, merging touching/overlapping runs.
fn spans_insert(spans: &mut BTreeMap<u32, u32>, mut lo: u32, mut hi: u32) {
    if lo >= hi {
        return;
    }
    if let Some((&plo, &phi)) = spans.range(..=lo).next_back() {
        if phi >= lo {
            lo = plo;
            hi = hi.max(phi);
            spans.remove(&plo);
        }
    }
    loop {
        let next = spans.range(lo..=hi).next().map(|(&nlo, &nhi)| (nlo, nhi));
        match next {
            Some((nlo, nhi)) => {
                spans.remove(&nlo);
                hi = hi.max(nhi);
            }
            None => break,
        }
    }
    spans.insert(lo, hi);
}

/// Drop per-resource ops in a barrier-free batch that are overwritten before any command list or
/// fence signal runs on the queue (O(N log N) backwards interval coverage).
fn prune_superseded(ops: &mut Vec<Op>) {
    if let Some(last_whole) = ops.iter().rposition(|o| matches!(o, Op::Tiles { region: None, .. })) {
        if last_whole > 0 {
            SUPERSEDED_WHOLE.add(last_whole as u64);
            ops.drain(..last_whole);
        }
    }
    if ops.len() <= 1 {
        return;
    }
    let mut keep = vec![true; ops.len()];
    let mut covered: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dropped = false;
    for i in (0..ops.len()).rev() {
        let Some((lo, hi)) = span_1d(&ops[i]) else { continue };
        if spans_cover(&covered, lo, hi) {
            keep[i] = false;
            dropped = true;
            SUPERSEDED_1D_TILES.add((hi - lo) as u64);
        } else {
            spans_insert(&mut covered, lo, hi);
        }
    }
    if dropped {
        let mut it = keep.into_iter();
        ops.retain(|_| it.next().unwrap_or(true));
    }
}

struct SweepPart {
    res: ID3D12Resource,
    tiles: u32,
    cursor: u32,
    heap: ID3D12Heap,
    run: u32,
    first: u32,
    added: std::time::Instant,
}

enum Work {
    Op(Op),
    TileBatch,
    Sweep,
}

/// Zero-map up to `SWEEP_CHUNK` untouched (`state == 0`) tiles of the front window part while the
/// submitter is idle, skipping any tile already mapped to card memory or zeros.
fn sweep_chunk(
    q: &ID3D12CommandQueue,
    sweep: &mut VecDeque<SweepPart>,
    tracker: &mut TileTracker,
    s: &Shared,
    win_utm_fence: Option<&ID3D12Fence>,
    win_utm_val: &mut u64,
) {
    let Some(part) = sweep.front_mut() else { return };
    if foreign(&part.heap) {
        sweep.pop_front();
        s.sweep_pending.fetch_sub(1, Ordering::Release);
        return;
    }
    // Hold `WINDOW_PART_GATE` across the check, UpdateTileMappings, and fence publication so a
    // game queue cannot concurrently submit a write to this window part (D3D12 error 1047).
    let t_gate = std::time::Instant::now();
    let _win_gate = gfx::lock_window_part_gate();
    let gate_us = t_gate.elapsed().as_micros() as u64;
    if !gfx::last_writes_with_sync(&part.res).is_empty() {
        drop(_win_gate);
        if gate_us > 0 {
            record_utm_gate_only(s, UtmKind::Zeros, gate_us);
        }
        return;
    }
    let start_idx = part.cursor;
    let end_idx = start_idx.saturating_add(SWEEP_CHUNK).min(part.tiles);
    let hptr = part.heap.as_raw() as usize;
    let hid = tracker.heap_id(hptr);
    let zeros_val = TileTracker::encode(hid, 0, true);
    let state = tracker.ensure_buf_len(&part.res, part.tiles);

    let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
    let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
    let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::new();
    let mut starts: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut total_tiles = 0u64;

    let mut i = start_idx as usize;
    let end = end_idx as usize;
    while i < end {
        if state[i] != 0 {
            i += 1;
            continue;
        }
        let lo = i;
        while i < end && state[i] == 0 {
            state[i] = zeros_val;
            i += 1;
        }
        let n = (i - lo) as u32;
        total_tiles += n as u64;
        coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: lo as u32, ..Default::default() });
        sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: n, ..Default::default() });
        if part.run > 1 {
            // (ranges are read in order across the regions; a region may take several)
            for (_, n, from) in zero_runs(part.run, part.first, lo as u32, n) {
                flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                starts.push(from);
                counts.push(n);
            }
        } else {
            flags.push(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE);
            starts.push(0);
            counts.push(n);
        }
    }

    part.cursor = end_idx;
    if !coords.is_empty() {
        let n = coords.len() as u32;
        let t_drv = std::time::Instant::now();
        unsafe {
            q.UpdateTileMappings(
                &part.res,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                &part.heap,
                flags.len() as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let driver_us = t_drv.elapsed().as_micros() as u64;
        if let Some(uf) = win_utm_fence {
            *win_utm_val += 1;
            if unsafe { q.Signal(uf, *win_utm_val) }.is_ok() {
                gfx::note_window_part_sync(&part.res, uf, *win_utm_val);
            }
        }
        drop(_win_gate);
        SWEEP_CALLS.hit();
        SWEEP_TILES.add(total_tiles);
        crate::card::WINDOW_ZEROED.add(total_tiles);
        record_utm_call(s, UtmKind::Zeros, UtmTiming { is_win: true, gate_us, driver_us }, total_tiles);
    } else {
        drop(_win_gate);
        if gate_us > 0 {
            record_utm_gate_only(s, UtmKind::Zeros, gate_us);
        }
    }

    if part.cursor >= part.tiles {
        sweep.pop_front();
        s.sweep_pending.fetch_sub(1, Ordering::Release);
    }
}

struct EventGuard(Option<windows::Win32::Foundation::HANDLE>);
impl Drop for EventGuard {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(h) };
        }
    }
}

#[inline]
fn set_in(s: &Shared, k: u8) {
    s.in_kind.store(k, Ordering::Relaxed);
    if s.is_primary_sync {
        IN.store(k, Ordering::Relaxed);
    }
}

/// Drain all in-flight GPU work on `q` before the submitter thread exits and releases its COM
/// reference to `q` (prevents D3D12 `ERROR 921: LUCPrepareForDestruction` on shutdown).
fn drain_queue_before_exit(q: &ID3D12CommandQueue, wait_ev: Option<windows::Win32::Foundation::HANDLE>) {
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { q.GetDevice(&mut dev) }.is_err() {
        return;
    }
    let Some(dev) = dev else { return };
    let Ok(fence): windows::core::Result<ID3D12Fence> = (unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }) else {
        return;
    };
    if unsafe { q.Signal(&fence, 1) }.is_err() {
        return;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    if let Some(ev) = wait_ev {
        if unsafe { fence.SetEventOnCompletion(1, ev) }.is_ok() {
            let _ = unsafe { windows::Win32::System::Threading::WaitForSingleObject(ev, 2000) };
            return;
        }
    }
    while unsafe { fence.GetCompletedValue() } < 1 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn run(q: &ID3D12CommandQueue, s: &Shared) {
    let wait_ev = EventGuard(unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.ok());
    let win_utm_fence: Option<ID3D12Fence> = if s.is_primary_sync {
        let mut dev: Option<ID3D12Device> = None;
        unsafe { q.GetDevice(&mut dev) }
            .ok()
            .and_then(|()| dev)
            .and_then(|d| unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok())
    } else {
        None
    };
    let mut win_utm_val: u64 = 0;
    let mut batch: Vec<Op> = Vec::with_capacity(64);
    let mut tracker = TileTracker::default();
    let mut sweep: VecDeque<SweepPart> = VecDeque::new();
    let mut last_sweep: Option<std::time::Instant> = None;
    let mut linger_since: Option<std::time::Instant> = None;
    loop {
        if host::is_closing() {
            drain_queue_before_exit(q, wait_ev.0);
            return;
        }
        batch.clear();
        let work = {
            let mut g = s.ops.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                let linger_expired = g.2 == 0 && linger_since.is_some_and(|t| t.elapsed() >= s.linger_timeout);
                if !g.0.is_empty() && (drain_now(&g) || linger_expired) {
                    linger_since = None;
                    let op = g.0.pop_front().unwrap();
                    if op.kind() == 1 {
                        batch.push(op);
                        while batch.len() < MAX_TILE_BATCH && g.0.front().is_some_and(|o| o.kind() == 1) {
                            batch.push(g.0.pop_front().unwrap());
                        }
                        break Work::TileBatch;
                    }
                    break Work::Op(op);
                }
                if !g.0.is_empty() {
                    if g.2 > 0 {
                        linger_since = None;
                        g = s.more.wait(g).unwrap_or_else(|p| p.into_inner());
                    } else {
                        let since = *linger_since.get_or_insert_with(std::time::Instant::now);
                        let rem = s.linger_timeout.saturating_sub(since.elapsed());
                        if !rem.is_zero() {
                            let (ng, _) = s.more.wait_timeout(g, rem).unwrap_or_else(|p| p.into_inner());
                            g = ng;
                        }
                    }
                    continue;
                }
                linger_since = None;
                if g.1 {
                    drop(g);
                    drain_queue_before_exit(q, wait_ev.0);
                    return;
                }
                if let Some(front) = sweep.front() {
                    let boot_hold = front.tiles > SWEEP_CHUNK
                        && host::meter::presents() == 0
                        && front.added.elapsed() < SWEEP_BOOT_HOLD;
                    let wait = if boot_hold {
                        std::time::Duration::from_millis(100)
                    } else {
                        last_sweep.map_or(std::time::Duration::ZERO, |t| SWEEP_PACE.saturating_sub(t.elapsed()))
                    };
                    if wait.is_zero() {
                        break Work::Sweep;
                    }
                    let (ng, _) = s.more.wait_timeout(g, wait).unwrap_or_else(|p| p.into_inner());
                    g = ng;
                    continue;
                }
                g = s.more.wait(g).unwrap_or_else(|p| p.into_inner());
            }
        };
        match work {
            Work::Op(Op::ZeroSweepInit { res, tiles, heap, run, first }) => {
                set_in(s, 4);
                tracker.ensure_buf_len(&res, tiles);
                if tiles > 0 {
                    sweep.push_back(SweepPart { res, tiles, cursor: 0, heap, run, first, added: std::time::Instant::now() });
                } else {
                    s.sweep_pending.fetch_sub(1, Ordering::Release);
                }
                set_in(s, 0);
                s.queued.fetch_sub(1, Ordering::Relaxed);
                QUEUED.fetch_sub(1, Ordering::Relaxed);
                if !s.is_unmap {
                    if let Some(gate) = s.urgent_gate.as_ref() {
                        gate.on_urgent_done(1, s.is_primary_sync);
                    }
                }
            }
            Work::Op(op) => {
                let kind = op.kind();
                set_in(s, kind);
                let t = std::time::Instant::now();
                let _ = make(q, op, s, wait_ev.0, win_utm_fence.as_ref(), &mut win_utm_val);
                let us = t.elapsed().as_micros() as u64;
                if kind == 2 {
                    host::meter::count("stream: microseconds in ExecuteCommandLists and Signal (the card submitter; no lock held)", us, false);
                }
                set_in(s, 0);
                s.queued.fetch_sub(1, Ordering::Relaxed);
                QUEUED.fetch_sub(1, Ordering::Relaxed);
                if !s.is_unmap {
                    if let Some(gate) = s.urgent_gate.as_ref() {
                        gate.on_urgent_done(1, s.is_primary_sync);
                    }
                }
            }
            Work::TileBatch => {
                let n = batch.len();
                set_in(s, 1);
                make_tile_batch(q, &mut batch, s, &mut tracker, wait_ev.0, win_utm_fence.as_ref(), &mut win_utm_val);
                set_in(s, 0);
                s.queued.fetch_sub(n, Ordering::Relaxed);
                QUEUED.fetch_sub(n, Ordering::Relaxed);
                if !s.is_unmap {
                    if let Some(gate) = s.urgent_gate.as_ref() {
                        gate.on_urgent_done(n, s.is_primary_sync);
                    }
                }
            }
            Work::Sweep => {
                if let Some(gate) = s.urgent_gate.as_ref() {
                    gate.yield_briefly();
                }
                set_in(s, 1);
                sweep_chunk(q, &mut sweep, &mut tracker, s, win_utm_fence.as_ref(), &mut win_utm_val);
                last_sweep = Some(std::time::Instant::now());
                set_in(s, 0);
            }
        }
    }
}

/// One region entry inside a coalesced `UpdateTileMappings` batch for a single `(res, heap)`.
struct TileEntry {
    coord: D3D12_TILED_RESOURCE_COORDINATE,
    size: D3D12_TILE_REGION_SIZE,
    flag: D3D12_TILE_RANGE_FLAGS,
    start: u32,
    count: u32,
    /// True for 1D buffer tile ops (`Y == 0 && Z == 0 && Subresource == 0 && !UseBox`).
    linear_1d: bool,
    /// Known non-box subresource-linear tile interval `[lo, hi)`, when applicable.
    linear_span: Option<(u32, u32)>,
    /// A piece of a `Zeros` mapping (counted as a mapping to zeros, sent as any heap range):
    /// 1 the op's first piece, 2 a later one (not an op of its own in the batched count);
    /// 0 any other entry.
    zeros: u8,
}

/// Conservative overlap check so a single `UpdateTileMappings` call never names the same tile
/// twice (undefined in D3D12). When both entries carry known subresource-linear tile spans (e.g.
/// 1D buffers or non-box 2D/3D mip runs from `map_tiles`), overlap is checked exactly by interval
/// intersection instead of splitting every multi-tile 2D/3D subresource op.
fn entries_overlap(
    entries: &[TileEntry],
    at: &D3D12_TILED_RESOURCE_COORDINATE,
    size: &D3D12_TILE_REGION_SIZE,
    linear_1d: bool,
    linear_span: Option<(u32, u32)>,
) -> bool {
    entries.iter().any(|e| {
        if e.coord.Subresource != at.Subresource {
            return false;
        }
        if let (Some((a0, a1)), Some((b0, b1))) = (e.linear_span, linear_span) {
            return a0 < b1 && b0 < a1;
        }
        if e.linear_1d && linear_1d {
            e.coord.X < at.X.saturating_add(size.NumTiles) && at.X < e.coord.X.saturating_add(e.size.NumTiles)
        } else if !e.size.UseBox.as_bool() && !size.UseBox.as_bool() && e.size.NumTiles == 1 && size.NumTiles == 1 {
            e.coord.X == at.X && e.coord.Y == at.Y && e.coord.Z == at.Z
        } else {
            true
        }
    })
}

/// Kind of an `UpdateTileMappings` call, matching `MAPPING_*` indices:
/// 0 = to card memory, 1 = to the tile of zeros, 2 = to no memory, 3 = whole resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum UtmKind {
    CardMemory = 0,
    Zeros = 1,
    NoMemory = 2,
    WholeResource = 3,
}

impl UtmKind {
    const ALL: [UtmKind; 4] = [
        UtmKind::CardMemory,
        UtmKind::Zeros,
        UtmKind::NoMemory,
        UtmKind::WholeResource,
    ];

    #[inline]
    fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Zeros,
            2 => Self::NoMemory,
            3 => Self::WholeResource,
            _ => Self::CardMemory,
        }
    }

    #[inline]
    fn classify_op(op: &Op) -> Self {
        match op {
            Op::Tiles { region: None, .. } => Self::WholeResource,
            Op::Tiles { heap: None, .. } => Self::NoMemory,
            Op::OneTile { .. } | Op::Zeros { .. } => Self::Zeros,
            _ => Self::CardMemory,
        }
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::CardMemory => "to card memory",
            Self::Zeros => "to tile of zeros",
            Self::NoMemory => "to no memory",
            Self::WholeResource => "whole resource",
        }
    }
}

/// Split timing for a single `UpdateTileMappings` execution: waiting for `WINDOW_PART_GATE`
/// vs the driver `UpdateTileMappings` call itself, tagged with whether the resource is a window part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UtmTiming {
    is_win: bool,
    gate_us: u64,
    driver_us: u64,
}

impl UtmTiming {
    #[inline]
    fn total_us(self) -> u64 {
        self.gate_us.saturating_add(self.driver_us)
    }
}

/// UpdateTileMappings calls by what the tiles are mapped to: 0 card memory of their own, 1 the
/// shared tile of zeros, 2 no memory, 3 a whole resource in one range.
const MAPPING_CALLS: [&str; 4] = [
    "stream: UpdateTileMappings calls to card memory",
    "stream: UpdateTileMappings calls to the tile of zeros",
    "stream: UpdateTileMappings calls to no memory",
    "stream: UpdateTileMappings calls for a whole resource",
];
const MAPPING_TILES: [&str; 4] = [
    "stream: tiles passed to UpdateTileMappings, to card memory",
    "stream: tiles passed to UpdateTileMappings, to the tile of zeros",
    "stream: tiles passed to UpdateTileMappings, to no memory",
    "stream: tiles passed to UpdateTileMappings, a whole resource (not counted in tiles)",
];
const MAPPING_US: [&str; 4] = [
    "stream: microseconds in UpdateTileMappings, to card memory",
    "stream: microseconds in UpdateTileMappings, to the tile of zeros",
    "stream: microseconds in UpdateTileMappings, to no memory",
    "stream: microseconds in UpdateTileMappings, a whole resource",
];
const MAPPING_SLOW: &str = "stream: microseconds in UpdateTileMappings calls that took over a millisecond";
const MAPPING_TOTAL_GATE_US: &str = "stream: microseconds waiting for window-part gate before UpdateTileMappings";
const MAPPING_TOTAL_DRIVER_US: &str = "stream: microseconds in driver UpdateTileMappings (excluding window-part gate wait)";
/// Split driver `UpdateTileMappings` time by `[is_win][kind]` (0 = tex/non-window, 1 = window part).
const MAPPING_DRIVER_US: [[&str; 4]; 2] = [
    [
        "stream: microseconds in driver UpdateTileMappings, tex, to card memory",
        "stream: microseconds in driver UpdateTileMappings, tex, to the tile of zeros",
        "stream: microseconds in driver UpdateTileMappings, tex, to no memory",
        "stream: microseconds in driver UpdateTileMappings, tex, for a whole resource",
    ],
    [
        "stream: microseconds in driver UpdateTileMappings, win, to card memory",
        "stream: microseconds in driver UpdateTileMappings, win, to the tile of zeros",
        "stream: microseconds in driver UpdateTileMappings, win, to no memory",
        "stream: microseconds in driver UpdateTileMappings, win, for a whole resource",
    ],
];
/// Window-part gate wait time before `UpdateTileMappings` by kind (`is_win == true`).
const MAPPING_GATE_US: [&str; 4] = [
    "stream: microseconds waiting for window-part gate before UpdateTileMappings, win, to card memory",
    "stream: microseconds waiting for window-part gate before UpdateTileMappings, win, to the tile of zeros",
    "stream: microseconds waiting for window-part gate before UpdateTileMappings, win, to no memory",
    "stream: microseconds waiting for window-part gate before UpdateTileMappings, win, for a whole resource",
];
/// Call count split by `[is_win][kind]` (0 = tex/non-window, 1 = window part).
const MAPPING_SPLIT_CALLS: [[&str; 4]; 2] = [
    [
        "stream: UpdateTileMappings calls, tex, to card memory",
        "stream: UpdateTileMappings calls, tex, to the tile of zeros",
        "stream: UpdateTileMappings calls, tex, to no memory",
        "stream: UpdateTileMappings calls, tex, for a whole resource",
    ],
    [
        "stream: UpdateTileMappings calls, win, to card memory",
        "stream: UpdateTileMappings calls, win, to the tile of zeros",
        "stream: UpdateTileMappings calls, win, to no memory",
        "stream: UpdateTileMappings calls, win, for a whole resource",
    ],
];

const UTM_SLOW_LOG_US: u64 = 5_000;
const UTM_SLOW_LOG_LIMIT: u32 = 256;
static UTM_SLOW_LOGGED: AtomicU32 = AtomicU32::new(0);
static UTM_OVER_5MS: host::Counter = host::Counter::new("stream: UpdateTileMappings calls taking over 5 ms (gate + driver)");
static UTM_GATE_OVER_5MS: host::Counter = host::Counter::new("stream: UpdateTileMappings window-part gate waits over 5 ms");
static UTM_DRIVER_OVER_5MS: host::Counter = host::Counter::new("stream: UpdateTileMappings driver calls over 5 ms");

struct UtmBucket {
    calls: AtomicU64,
    tiles: AtomicU64,
    gate_us: AtomicU64,
    driver_us: AtomicU64,
    over_5ms: AtomicU64,
    max_total_us: AtomicU64,
    max_gate_us: AtomicU64,
    max_driver_us: AtomicU64,
}

impl UtmBucket {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            tiles: AtomicU64::new(0),
            gate_us: AtomicU64::new(0),
            driver_us: AtomicU64::new(0),
            over_5ms: AtomicU64::new(0),
            max_total_us: AtomicU64::new(0),
            max_gate_us: AtomicU64::new(0),
            max_driver_us: AtomicU64::new(0),
        }
    }

    fn record_call(&self, timing: UtmTiming, tiles: u64) {
        let total = timing.total_us();
        self.calls.fetch_add(1, Ordering::Relaxed);
        if tiles > 0 {
            self.tiles.fetch_add(tiles, Ordering::Relaxed);
        }
        if timing.gate_us > 0 {
            self.gate_us.fetch_add(timing.gate_us, Ordering::Relaxed);
            self.max_gate_us.fetch_max(timing.gate_us, Ordering::Relaxed);
        }
        if timing.driver_us > 0 {
            self.driver_us.fetch_add(timing.driver_us, Ordering::Relaxed);
            self.max_driver_us.fetch_max(timing.driver_us, Ordering::Relaxed);
        }
        if total > 0 {
            self.max_total_us.fetch_max(total, Ordering::Relaxed);
        }
        if total > UTM_SLOW_LOG_US {
            self.over_5ms.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_gate_only(&self, gate_us: u64) {
        if gate_us == 0 {
            return;
        }
        self.gate_us.fetch_add(gate_us, Ordering::Relaxed);
        self.max_gate_us.fetch_max(gate_us, Ordering::Relaxed);
        self.max_total_us.fetch_max(gate_us, Ordering::Relaxed);
        if gate_us > UTM_SLOW_LOG_US {
            self.over_5ms.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Lock-free aggregate split of `UpdateTileMappings` timings across `[is_win as usize][kind]`.
struct UtmSplitStats {
    buckets: [[UtmBucket; 4]; 2],
}

impl UtmSplitStats {
    const fn new() -> Self {
        Self {
            buckets: [
                [const { UtmBucket::new() }; 4],
                [const { UtmBucket::new() }; 4],
            ],
        }
    }

    #[inline]
    fn bucket(&self, is_win: bool, kind: UtmKind) -> &UtmBucket {
        &self.buckets[is_win as usize][kind.as_index()]
    }

    fn record(&self, kind: UtmKind, timing: UtmTiming, tiles: u64) {
        self.bucket(timing.is_win, kind).record_call(timing, tiles);
    }

    fn record_gate_only(&self, kind: UtmKind, gate_us: u64) {
        self.bucket(true, kind).record_gate_only(gate_us);
    }
}

static UTM_SPLIT: UtmSplitStats = UtmSplitStats::new();

fn mapping_kind(flag: D3D12_TILE_RANGE_FLAGS, whole: bool) -> usize {
    if whole {
        3
    } else if flag == D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE {
        1
    } else if flag == D3D12_TILE_RANGE_FLAG_NULL {
        2
    } else {
        0
    }
}

/// Record one executed `UpdateTileMappings` call with split window-part gate wait (`gate_us`) vs
/// driver call (`driver_us`), broken down by kind and window-part flag, and log any call > 5 ms.
fn record_utm_call(s: &Shared, kind: UtmKind, timing: UtmTiming, tiles: u64) {
    let total_us = timing.total_us();
    let k = kind.as_index();
    let w = timing.is_win as usize;

    s.utm_us.fetch_add(total_us, Ordering::Relaxed);
    UTM_SPLIT.record(kind, timing, tiles);

    host::frames::add_utm_us(total_us, tiles);
    host::meter::count(MAPPING_CALLS[k], 1, false);
    host::meter::count(MAPPING_US[k], total_us, false);
    if tiles > 0 {
        host::meter::count(MAPPING_TILES[k], tiles, false);
        host::meter::count("stream: tiles passed to UpdateTileMappings", tiles, false);
    }
    if total_us > 1000 {
        host::meter::count(MAPPING_SLOW, total_us, false);
    }
    host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", total_us, false);
    host::meter::count("stream: UpdateTileMappings calls made", 1, false);

    host::meter::count(MAPPING_SPLIT_CALLS[w][k], 1, false);
    if timing.gate_us > 0 {
        host::meter::count(MAPPING_TOTAL_GATE_US, timing.gate_us, false);
        if timing.is_win {
            host::meter::count(MAPPING_GATE_US[k], timing.gate_us, false);
        }
    }
    if timing.driver_us > 0 {
        host::meter::count(MAPPING_TOTAL_DRIVER_US, timing.driver_us, false);
        host::meter::count(MAPPING_DRIVER_US[w][k], timing.driver_us, false);
    }

    if total_us > UTM_SLOW_LOG_US {
        UTM_OVER_5MS.hit();
        if timing.gate_us > UTM_SLOW_LOG_US {
            UTM_GATE_OVER_5MS.hit();
        }
        if timing.driver_us > UTM_SLOW_LOG_US {
            UTM_DRIVER_OVER_5MS.hit();
        }
        if UTM_SLOW_LOGGED.fetch_add(1, Ordering::Relaxed) < UTM_SLOW_LOG_LIMIT {
            host::log!(
                "stream: slow UpdateTileMappings {:.2} ms (gate {:.2} ms, driver {:.2} ms) on {} [{} {}], {} tiles (frame {})",
                total_us as f64 / 1000.0,
                timing.gate_us as f64 / 1000.0,
                timing.driver_us as f64 / 1000.0,
                s.queue_tag,
                if timing.is_win { "win" } else { "tex" },
                kind.label(),
                tiles,
                host::frames::current_frame(),
            );
        }
    }
}

/// Record a window-part gate wait that occurred when every tile op under the hoisted gate (or
/// sweep chunk) was skipped without issuing `UpdateTileMappings`.
fn record_utm_gate_only(s: &Shared, kind: UtmKind, gate_us: u64) {
    if gate_us == 0 {
        return;
    }
    let k = kind.as_index();
    s.utm_us.fetch_add(gate_us, Ordering::Relaxed);
    UTM_SPLIT.record_gate_only(kind, gate_us);
    host::frames::add_utm_us(gate_us, 0);
    host::meter::count(MAPPING_US[k], gate_us, false);
    host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", gate_us, false);
    host::meter::count(MAPPING_TOTAL_GATE_US, gate_us, false);
    host::meter::count(MAPPING_GATE_US[k], gate_us, false);
    if gate_us > 1000 {
        host::meter::count(MAPPING_SLOW, gate_us, false);
    }
    if gate_us > UTM_SLOW_LOG_US {
        UTM_OVER_5MS.hit();
        UTM_GATE_OVER_5MS.hit();
        if UTM_SLOW_LOGGED.fetch_add(1, Ordering::Relaxed) < UTM_SLOW_LOG_LIMIT {
            host::log!(
                "stream: slow UpdateTileMappings {:.2} ms (gate {:.2} ms, driver 0.00 ms; no call) on {} [win {}], 0 tiles (frame {})",
                gate_us as f64 / 1000.0,
                gate_us as f64 / 1000.0,
                s.queue_tag,
                kind.label(),
                host::frames::current_frame(),
            );
        }
    }
}

/// Log the split `UpdateTileMappings` summary (window-part gate wait vs driver call, by `win`/`tex`
/// and operation kind) at exit, stop, crash, or stall (`host::on_write`).
pub(crate) fn write_utm_summary() {
    for (w, scope) in [(0usize, "tex"), (1usize, "win")] {
        for kind in UtmKind::ALL {
            let b = &UTM_SPLIT.buckets[w][kind.as_index()];
            let calls = b.calls.load(Ordering::Relaxed);
            let gate_us = b.gate_us.load(Ordering::Relaxed);
            let driver_us = b.driver_us.load(Ordering::Relaxed);
            if calls == 0 && gate_us == 0 && driver_us == 0 {
                continue;
            }
            let tiles = b.tiles.load(Ordering::Relaxed);
            let over_5ms = b.over_5ms.load(Ordering::Relaxed);
            let max_total_us = b.max_total_us.load(Ordering::Relaxed);
            let max_gate_us = b.max_gate_us.load(Ordering::Relaxed);
            let max_driver_us = b.max_driver_us.load(Ordering::Relaxed);
            host::log!(
                "stream: UpdateTileMappings split [{scope} {}]: {} calls, {} tiles, gate {:.1} ms (max {:.2} ms), driver {:.1} ms (max {:.2} ms), max_total {:.2} ms, >5 ms: {}",
                kind.label(),
                calls,
                tiles,
                gate_us as f64 / 1000.0,
                max_gate_us as f64 / 1000.0,
                driver_us as f64 / 1000.0,
                max_driver_us as f64 / 1000.0,
                max_total_us as f64 / 1000.0,
                over_5ms,
            );
        }
    }
}

#[cfg(test)]
#[test]
fn a_mapping_call_is_counted_by_what_its_tiles_map_to() {
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NONE, false), 0);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE, false), 1);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NULL, false), 2);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NULL, true), 3);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NONE, true), 3);
}

/// Group barrier-free tile ops by resource (preserving exact arrival order per resource, since
/// distinct resources are independent between `Op::Run`/`Op::Signal` barriers) and coalesce
/// consecutive same-heap regions on each resource into one `UpdateTileMappings` call.
fn make_tile_batch(
    q: &ID3D12CommandQueue,
    batch: &mut Vec<Op>,
    s: &Shared,
    tracker: &mut TileTracker,
    wait_ev: Option<windows::Win32::Foundation::HANDLE>,
    win_utm_fence: Option<&ID3D12Fence>,
    win_utm_val: &mut u64,
) {
    let opt = opt_on(s);
    let track_nulls = s.track_redundant_nulls;
    if batch.len() == 1 {
        let op = batch.pop().unwrap();
        let redundant = match &op {
            Op::Tiles { res, region: None, heap, .. } => {
                if !track_nulls && heap.is_none() {
                    false
                } else {
                    let r = tracker.apply_whole(res.as_raw() as usize, heap.is_some());
                    if r && opt {
                        SKIPPED_WHOLE_NULL.hit();
                    }
                    r
                }
            }
            Op::Tiles { res, region: Some((at, size)), heap, start, .. } => {
                if !track_nulls && heap.is_none() {
                    false
                } else {
                    let rptr = res.as_raw() as usize;
                    let r = tracker.apply_tiles(res, at, size, heap.as_ref(), *start);
                    if r && opt {
                        if heap.is_none() && !tracker.buf_tiles.contains_key(&rptr) {
                            SKIPPED_SUB_NULL.hit();
                        } else {
                            SKIPPED_REDUNDANT_1D.add(size.NumTiles as u64);
                        }
                    }
                    r
                }
            }
            Op::OneTile { res, at, tiles, heap, start } => {
                let r = tracker.apply_one_tile(res, *at, *tiles, heap.as_raw() as usize, *start);
                if r && opt {
                    SKIPPED_REDUNDANT_1D.add(*tiles as u64);
                }
                r
            }
            Op::Zeros { res, at, tiles, heap, .. } => {
                let r = tracker.apply_one_tile(res, *at, *tiles, heap.as_raw() as usize, 0);
                if r && opt {
                    SKIPPED_REDUNDANT_1D.add(*tiles as u64);
                }
                r
            }
            _ => false,
        };
        if redundant && opt {
            return;
        }
        let tiles = match &op {
            Op::Tiles { region, .. } => region.map_or(0, |(_, sz)| sz.NumTiles as u64),
            Op::OneTile { tiles, .. } | Op::Zeros { tiles, .. } => *tiles as u64,
            _ => 0,
        };
        let kind = UtmKind::classify_op(&op);
        if let Some(timing) = make(q, op, s, wait_ev, win_utm_fence, win_utm_val) {
            SINGLE_OP_BATCH.hit();
            record_utm_call(s, kind, timing, tiles);
        }
        return;
    }

    #[cfg(test)]
    {
        let mut b = s.block.lock().unwrap();
        while b.0 {
            b.1 = true;
            b = s.unblocked.wait(b).unwrap();
        }
        b.1 = false;
    }

    // Group ops by resource pointer while keeping each resource's ops in strict arrival order.
    let mut order: Vec<usize> = Vec::new();
    let mut by_res: HashMap<usize, Vec<Op>> = HashMap::new();
    for op in batch.drain(..) {
        let rptr = match &op {
            Op::Tiles { res, .. } | Op::OneTile { res, .. } | Op::Zeros { res, .. } | Op::Skip { res, .. } => res.as_raw() as usize,
            _ => continue,
        };
        if !by_res.contains_key(&rptr) {
            order.push(rptr);
        }
        by_res.entry(rptr).or_default().push(op);
    }

    let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
    let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
    let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::new();
    let mut starts: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut entries: Vec<TileEntry> = Vec::new();

    let flush_run = |res: &ID3D12Resource, heap: &Option<ID3D12Heap>, entries: &mut Vec<TileEntry>, coords: &mut Vec<D3D12_TILED_RESOURCE_COORDINATE>, sizes: &mut Vec<D3D12_TILE_REGION_SIZE>, flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>, starts: &mut Vec<u32>, counts: &mut Vec<u32>, merged_ops: usize, win_utm_val: &mut u64, hoisted_win_gate: bool, pending_gate_us: &mut u64, did_win_utm: &mut bool| {
        if entries.is_empty() {
            return;
        }
        if heap.as_ref().is_some_and(foreign) {
            entries.clear();
            return;
        }
        coords.clear();
        sizes.clear();
        flags.clear();
        starts.clear();
        counts.clear();
        let mut total_tiles = 0u64;
        let kind = UtmKind::from_index(
            entries
                .iter()
                .find(|e| e.flag != D3D12_TILE_RANGE_FLAG_SKIP)
                .map_or(0, |e| if e.zeros != 0 { 1 } else { mapping_kind(e.flag, false) }),
        );
        for e in entries.drain(..) {
            if e.flag != D3D12_TILE_RANGE_FLAG_SKIP {
                total_tiles += e.count as u64;
            }
            coords.push(e.coord);
            sizes.push(e.size);
            flags.push(e.flag);
            starts.push(e.start);
            counts.push(e.count);
        }
        let n = coords.len() as u32;
        let call_utm = || unsafe {
            q.UpdateTileMappings(
                res,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                heap.as_ref(),
                n,
                Some(flags.as_ptr()),
                heap.is_some().then_some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        };
        let timing = if hoisted_win_gate {
            let gate_us = std::mem::take(pending_gate_us);
            let td = std::time::Instant::now();
            call_utm();
            let driver_us = td.elapsed().as_micros() as u64;
            *did_win_utm = true;
            UtmTiming { is_win: true, gate_us, driver_us }
        } else {
            exec_utm_on_resource(q, res, win_utm_fence, win_utm_val, call_utm)
        };
        record_utm_call(s, kind, timing, total_tiles);
        if merged_ops > 1 {
            host::meter::count("stream: UpdateTileMappings ops batched", (merged_ops - 1) as u64, false);
        }
    };

    struct SegItem {
        res: ID3D12Resource,
        heap: Option<ID3D12Heap>,
        hptr: usize,
        entry: TileEntry,
    }

    let mut seg: Vec<SegItem> = Vec::new();
    let mut seg_spans_1d: BTreeMap<u32, u32> = BTreeMap::new();
    let mut seg_nd: Vec<TileEntry> = Vec::new();

    // Flush a conflict-free segment of mutually disjoint tile mappings on one resource: group
    // disjoint ops by `heap_ptr` (eliminating `H0, H1, H0, H1` heap-change splits) and sort
    // disjoint 1D linear ops by `coord.X` within each heap group so adjacent runs coalesce.
    let flush_segment = |seg: &mut Vec<SegItem>,
                         seg_spans_1d: &mut BTreeMap<u32, u32>,
                         seg_nd: &mut Vec<TileEntry>,
                         entries: &mut Vec<TileEntry>,
                         coords: &mut Vec<D3D12_TILED_RESOURCE_COORDINATE>,
                         sizes: &mut Vec<D3D12_TILE_REGION_SIZE>,
                         flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>,
                         starts: &mut Vec<u32>,
                         counts: &mut Vec<u32>,
                         win_utm_val: &mut u64,
                         hoisted_win_gate: bool,
                         pending_gate_us: &mut u64,
                         did_win_utm: &mut bool| {
        if seg.is_empty() {
            return;
        }
        let mut heap_order: Vec<usize> = Vec::new();
        let mut by_heap: HashMap<usize, (ID3D12Resource, Option<ID3D12Heap>, Vec<TileEntry>)> = HashMap::new();
        for item in seg.drain(..) {
            if !by_heap.contains_key(&item.hptr) {
                heap_order.push(item.hptr);
            }
            by_heap
                .entry(item.hptr)
                .or_insert_with(|| (item.res, item.heap, Vec::new()))
                .2
                .push(item.entry);
        }
        seg_spans_1d.clear();
        seg_nd.clear();
        if heap_order.len() > 1 {
            SPLIT_HEAP.add((heap_order.len() - 1) as u64);
        }
        for hptr in heap_order {
            let (res, heap, mut list) = by_heap.remove(&hptr).unwrap();
            let merged_ops = list.iter().filter(|e| e.zeros != 2).count();
            if list.len() > 1 && list.iter().all(|e| e.linear_1d) {
                list.sort_unstable_by_key(|e| e.coord.X);
            }
            entries.clear();
            for e in list {
                if e.linear_1d {
                    if let Some(prev) = entries.last_mut() {
                        if prev.linear_1d && prev.flag == e.flag && prev.coord.X + prev.size.NumTiles == e.coord.X {
                            let merge_ok = match e.flag {
                                D3D12_TILE_RANGE_FLAG_NULL | D3D12_TILE_RANGE_FLAG_SKIP => true,
                                D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE => prev.start == e.start,
                                _ => prev.start + prev.count == e.start,
                            };
                            if merge_ok {
                                prev.size.NumTiles += e.size.NumTiles;
                                prev.count += e.count;
                                prev.linear_span = Some((prev.coord.X, prev.coord.X.saturating_add(prev.size.NumTiles)));
                                continue;
                            }
                        }
                    }
                }
                entries.push(e);
            }
            flush_run(&res, &heap, entries, coords, sizes, flags, starts, counts, merged_ops, win_utm_val, hoisted_win_gate, pending_gate_us, did_win_utm);
        }
    };

    for (res_idx, rptr) in order.into_iter().enumerate() {
        if let Some(gate) = s.urgent_gate.as_ref() {
            if s.is_unmap {
                if unmap_yields_at(res_idx, s.queued.load(Ordering::Relaxed)) {
                    gate.yield_briefly();
                }
            } else if (res_idx & 7) == 0 && !s.is_primary_sync {
                gate.yield_for_sync();
            }
        }
        let mut ops = by_res.remove(&rptr).unwrap();
        if opt {
            prune_superseded(&mut ops);
        }
        // Hoist `WINDOW_PART_GATE` + `win_utm_fence` signal once per window part per batch so
        // multi-heap splits on a single window part take the gate and signal once instead of N times.
        let win_res = ops
            .first()
            .and_then(|o| match o {
                Op::Tiles { res, .. } | Op::OneTile { res, .. } | Op::Zeros { res, .. } | Op::Skip { res, .. } => Some(res.clone()),
                _ => None,
            })
            .filter(|r| gfx::is_window_part(r));
        let hoisted_win_gate = win_res.is_some();
        let mut pending_gate_us = 0u64;
        let _win_gate = hoisted_win_gate.then(|| {
            let tg = std::time::Instant::now();
            let g = gfx::lock_window_part_gate();
            pending_gate_us = tg.elapsed().as_micros() as u64;
            g
        });
        let mut did_win_utm = false;
        seg.clear();
        seg_spans_1d.clear();
        seg_nd.clear();

        for op in ops {
            match op {
                Op::Tiles { res, region: None, heap, .. } => {
                    flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
                    if track_nulls || heap.is_some() {
                        let red = tracker.apply_whole(rptr, heap.is_some());
                        if red && opt {
                            SKIPPED_WHOLE_NULL.hit();
                            continue;
                        }
                    }
                    let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
                    if !heap.as_ref().is_some_and(foreign) {
                        let call_utm = || unsafe {
                            q.UpdateTileMappings(&res, 1, None, None, None::<&ID3D12Heap>, 1, Some(&flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
                        };
                        let timing = if hoisted_win_gate {
                            let gate_us = std::mem::take(&mut pending_gate_us);
                            let td = std::time::Instant::now();
                            call_utm();
                            let driver_us = td.elapsed().as_micros() as u64;
                            did_win_utm = true;
                            UtmTiming { is_win: true, gate_us, driver_us }
                        } else {
                            exec_utm_on_resource(q, &res, win_utm_fence, win_utm_val, call_utm)
                        };
                        record_utm_call(s, UtmKind::WholeResource, timing, 0);
                    }
                }
                Op::Tiles { res, region: Some((at, size)), heap, start, linear_span } => {
                    if track_nulls || heap.is_some() {
                        let red = tracker.apply_tiles(&res, &at, &size, heap.as_ref(), start);
                        if red && opt {
                            if heap.is_none() && !tracker.buf_tiles.contains_key(&rptr) {
                                SKIPPED_SUB_NULL.hit();
                            } else {
                                SKIPPED_REDUNDANT_1D.add(size.NumTiles as u64);
                            }
                            continue;
                        }
                    }
                    let hptr = heap.as_ref().map_or(0, |h| h.as_raw() as usize);
                    let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
                    let linear_1d = at.Subresource == 0 && at.Y == 0 && at.Z == 0 && !size.UseBox.as_bool();
                    let eff_span = linear_span.or_else(|| linear_1d.then(|| (at.X, at.X.saturating_add(size.NumTiles))));
                    let count = size.NumTiles;
                    let overlaps = if linear_1d {
                        spans_overlap(&seg_spans_1d, at.X, at.X.saturating_add(count))
                            || (!seg_nd.is_empty() && entries_overlap(&seg_nd, &at, &size, true, eff_span))
                    } else {
                        let hits_1d = at.Subresource == 0
                            && !seg_spans_1d.is_empty()
                            && eff_span.map_or(true, |(lo, hi)| spans_overlap(&seg_spans_1d, lo, hi));
                        hits_1d || entries_overlap(&seg_nd, &at, &size, false, eff_span)
                    };
                    if overlaps {
                        if !seg.is_empty() {
                            if linear_1d { SPLIT_OVERLAP_1D.hit(); } else { SPLIT_OVERLAP_ND.hit(); }
                        }
                        flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
                    }
                    let entry = TileEntry { coord: at, size, flag, start, count, linear_1d, linear_span: eff_span, zeros: 0 };
                    if linear_1d {
                        spans_insert(&mut seg_spans_1d, at.X, at.X.saturating_add(count));
                    } else {
                        seg_nd.push(TileEntry { coord: entry.coord, size: entry.size, flag: entry.flag, start: entry.start, count: entry.count, linear_1d: entry.linear_1d, linear_span: entry.linear_span, zeros: 0 });
                    }
                    seg.push(SegItem { res, heap, hptr, entry });
                }
                Op::OneTile { res, at, tiles, heap, start } => {
                    let hptr = heap.as_raw() as usize;
                    let red = tracker.apply_one_tile(&res, at, tiles, hptr, start);
                    if red && opt {
                        SKIPPED_REDUNDANT_1D.add(tiles as u64);
                        continue;
                    }
                    let coord = D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() };
                    let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() };
                    let eff_span = Some((at, at.saturating_add(tiles)));
                    let overlaps = spans_overlap(&seg_spans_1d, at, at.saturating_add(tiles))
                        || (!seg_nd.is_empty() && entries_overlap(&seg_nd, &coord, &size, true, eff_span));
                    if overlaps {
                        if !seg.is_empty() {
                            SPLIT_OVERLAP_1D.hit();
                        }
                        flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
                    }
                    spans_insert(&mut seg_spans_1d, at, at.saturating_add(tiles));
                    let entry = TileEntry {
                        coord,
                        size,
                        flag: D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
                        start,
                        count: tiles,
                        linear_1d: true,
                        linear_span: eff_span,
                        zeros: 0,
                    };
                    seg.push(SegItem { res, heap: Some(heap), hptr, entry });
                }
                Op::Zeros { res, at, tiles, heap, run, first } => {
                    let hptr = heap.as_raw() as usize;
                    let red = tracker.apply_one_tile(&res, at, tiles, hptr, 0);
                    if red && opt {
                        SKIPPED_REDUNDANT_1D.add(tiles as u64);
                        continue;
                    }
                    let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
                    let span = Some((at, at.saturating_add(tiles)));
                    if spans_overlap(&seg_spans_1d, at, at.saturating_add(tiles)) || (!seg_nd.is_empty() && entries_overlap(&seg_nd, &coord, &size, true, span)) {
                        if !seg.is_empty() {
                            SPLIT_OVERLAP_1D.hit();
                        }
                        flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
                    }
                    spans_insert(&mut seg_spans_1d, at, at.saturating_add(tiles));
                    // One entry a run: each is an ordinary heap range, so pieces that follow one
                    // another inside a run join as any two ranges of one heap do.
                    for (i, (x, n, from)) in zero_runs(run, first, at, tiles).enumerate() {
                        let entry = TileEntry {
                            coord: D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() },
                            size: D3D12_TILE_REGION_SIZE { NumTiles: n, ..Default::default() },
                            flag: D3D12_TILE_RANGE_FLAG_NONE,
                            start: from,
                            count: n,
                            linear_1d: true,
                            linear_span: Some((x, x.saturating_add(n))),
                            zeros: if i == 0 { 1 } else { 2 },
                        };
                        seg.push(SegItem { res: res.clone(), heap: Some(heap.clone()), hptr, entry });
                    }
                }
                Op::Skip { res, at, tiles } => {
                    let coord = D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() };
                    let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() };
                    let eff_span = Some((at, at.saturating_add(tiles)));
                    let overlaps = spans_overlap(&seg_spans_1d, at, at.saturating_add(tiles))
                        || (!seg_nd.is_empty() && entries_overlap(&seg_nd, &coord, &size, true, eff_span));
                    if overlaps {
                        flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
                    }
                    spans_insert(&mut seg_spans_1d, at, at.saturating_add(tiles));
                    // Reuse the first existing heap in `seg` (or NULL if empty) so `Skip` never
                    // forces an extra `UpdateTileMappings` call on its own.
                    let (heap, hptr) = seg.first().map_or((None, 0usize), |x| (x.heap.clone(), x.hptr));
                    let entry = TileEntry {
                        coord,
                        size,
                        flag: D3D12_TILE_RANGE_FLAG_SKIP,
                        start: 0,
                        count: tiles,
                        linear_1d: true,
                        linear_span: eff_span,
                        zeros: 0,
                    };
                    seg.push(SegItem { res, heap, hptr, entry });
                }
                _ => {}
            }
        }
        flush_segment(&mut seg, &mut seg_spans_1d, &mut seg_nd, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, win_utm_val, hoisted_win_gate, &mut pending_gate_us, &mut did_win_utm);
        if did_win_utm {
            if let (Some(res), Some(uf)) = (win_res.as_ref(), win_utm_fence) {
                *win_utm_val += 1;
                if unsafe { q.Signal(uf, *win_utm_val) }.is_ok() {
                    gfx::note_window_part_sync(res, uf, *win_utm_val);
                }
            }
        }
        drop(_win_gate);
        if pending_gate_us > 0 {
            record_utm_gate_only(s, UtmKind::CardMemory, pending_gate_us);
        }
    }
}

static FOREIGN_HEAP: host::Counter = host::Counter::new("stream: tile mappings into a heap that is not card memory of ours (not sent)");

/// The pieces of a `Zeros` mapping, each (the buffer's tile, tiles, the heap's tile): `tiles`
/// tiles from the buffer's tile `at`, the buffer's tile `t` to tile `(first + t) % run` of a
/// heap of zeros of `run` tiles. Consecutive tiles go to consecutive tiles of the heap, and a
/// piece ends where the heap does.
///
/// Why runs, where every such tile was mapped to one tile of zeros reused (one range naming
/// one heap tile for all its tiles: each tile a mapping of its own to that tile): the end of
/// the process. What was measured, on one card and driver (an RX 6900 XT on
/// 32.0.21045.29003), with a program of its own beside the process that each round times a
/// 4 MiB committed buffer made and freed (how long another program waits for memory on the
/// card):
/// - Reserved buffers alone, 491,520 tiles, the process killed. Every tile mapped to one
///   tile: 16.9 s until the process was gone, and that buffer waited 16.1 s. Consecutive
///   tiles mapped to consecutive tiles of a heap, 512 at a time: 0.8 s and 0.14 s. 16 at a
///   time: 2.4 s and 2.0 s.
/// - A run of the title ended at its spawn, every such tile to one tile (some 490,000 of
///   them): 18 to 20 s until gone and 13.6 to 13.9 s waited, whichever way it ended (a kill,
///   the runtime's own quit, a lost device). The kernel's graphics trace of one such end
///   shows about 1.58 million page-table updates in that time, all on one system thread.
///   The same in runs: 5.3 to 5.8 s until gone and 0.55 to 0.62 s waited.
/// So on that card and driver the wait at the end goes with how finely the tiles are mapped
/// (every tile alone, or runs of consecutive heap tiles), not with how many tiles are mapped;
/// what the system keeps for each is its own affair and was not looked into further.
/// What runs do not remove: a tile that gets memory of its own and goes back to zeros alone
/// is mapped alone again (pieces are one range only when sent together), so a long run holds
/// more of them as it goes. In the standalone program, every seventh tile sent back alone on
/// top of the runs: 6.0 s until gone and a 5.4 s wait.
fn zero_runs(run: u32, first: u32, at: u32, tiles: u32) -> impl Iterator<Item = (u32, u32, u32)> {
    let run = run.max(1);
    debug_assert!(tiles == 0 || at.checked_add(tiles - 1).is_some(), "the tiles of one buffer");
    let mut from = ((first as u64 + at as u64) % run as u64) as u32;
    let mut done = 0u32;
    std::iter::from_fn(move || {
        if done >= tiles {
            return None;
        }
        let n = (run - from).min(tiles - done);
        let piece = (at.saturating_add(done), n, from);
        done += n;
        from = 0;
        Some(piece)
    })
}

/// Whether tiles may be mapped into `heap`: only a card heap of the default type that is not
/// shared across adapters, which is what every heap stream makes for tiles is. A heap opened
/// over PC memory (an address or a section) is a custom cross-adapter heap; another project
/// reports that mapping tiles into one removes the device (its measurement on its own card, not
/// reproduced here), so no such mapping is ever sent from this one place they all pass.
pub(crate) fn tile_heap_admitted(heap: &ID3D12Heap) -> bool {
    let d = unsafe { heap.GetDesc() };
    d.Properties.Type == D3D12_HEAP_TYPE_DEFAULT && d.Flags.0 & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 == 0
}

/// A mapping into a heap `tile_heap_admitted` refuses: counted, named, not sent.
fn foreign(heap: &ID3D12Heap) -> bool {
    if tile_heap_admitted(heap) {
        return false;
    }
    FOREIGN_HEAP.hit();
    host::stop!("stream: a tile mapping into a heap that is not card memory of ours (not sent)", true)
}

fn wait_fence_complete(
    fence: &ID3D12Fence,
    value: u64,
    s: &Shared,
    wait_ev: Option<windows::Win32::Foundation::HANDLE>,
) {
    unsafe {
        let done0 = fence.GetCompletedValue();
        if done0 >= value || done0 == u64::MAX {
            return;
        }
        let _waiter_guard = (!s.is_unmap).then(|| s.urgent_gate.as_deref().map(|g| UrgentWaiterGuard::new(g, s.is_primary_sync))).flatten();
        let t = std::time::Instant::now();
        if let Some(ev) = wait_ev {
            if fence.SetEventOnCompletion(value, ev).is_ok() {
                loop {
                    let cur = fence.GetCompletedValue();
                    if cur >= value || cur == u64::MAX || host::is_closing() {
                        break;
                    }
                    let r = windows::Win32::System::Threading::WaitForSingleObject(ev, 250);
                    if r == windows::Win32::Foundation::WAIT_OBJECT_0 {
                        break;
                    }
                }
            }
        }
        loop {
            let cur = fence.GetCompletedValue();
            if cur >= value || cur == u64::MAX || host::is_closing() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        let us = t.elapsed().as_micros() as u64;
        host::meter::count("stream: microseconds submitter waited for cross-queue fence completion", us, false);
        host::meter::count(s.wait_metric, us, false);
    }
}

/// Execute `UpdateTileMappings` on `res`, returning split timing for window-part gate wait
/// (`gate_us`) vs the driver call itself (`driver_us`). For regular textures (not a streaming
/// window part), runs directly with zero lock overhead (`is_win: false, gate_us: 0`). For
/// streaming window parts, acquires `WINDOW_PART_GATE`, runs `UpdateTileMappings`, and publishes
/// a `win_utm_fence` signal so subsequent game-queue writes GPU-wait strictly one-way (`q_sync ->
/// game queue`, never adding a reverse `q_sync -> game queue` wait that could cycle with
/// cross-queue game cell fences).
fn exec_utm_on_resource(
    q: &ID3D12CommandQueue,
    res: &ID3D12Resource,
    win_utm_fence: Option<&ID3D12Fence>,
    win_utm_val: &mut u64,
    do_utm: impl FnOnce(),
) -> UtmTiming {
    if !gfx::is_window_part(res) {
        let td = std::time::Instant::now();
        do_utm();
        let driver_us = td.elapsed().as_micros() as u64;
        return UtmTiming { is_win: false, gate_us: 0, driver_us };
    }
    let tg = std::time::Instant::now();
    let _gate = gfx::lock_window_part_gate();
    let gate_us = tg.elapsed().as_micros() as u64;
    let td = std::time::Instant::now();
    do_utm();
    let driver_us = td.elapsed().as_micros() as u64;
    if let Some(uf) = win_utm_fence {
        *win_utm_val += 1;
        if unsafe { q.Signal(uf, *win_utm_val) }.is_ok() {
            gfx::note_window_part_sync(res, uf, *win_utm_val);
        }
    }
    UtmTiming { is_win: true, gate_us, driver_us }
}

fn exec_run_list(
    q: &ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    value: u64,
    window_parts: Vec<ID3D12Resource>,
    s: &Shared,
) {
    unsafe {
        // Strictly one-way sync (`q_sync -> game queue`): hold `WINDOW_PART_GATE` only across
        // execute/signal/publish so subsequent game-queue writes GPU-wait on `fence`; never
        // emit a reverse `q_sync.Wait(game_queue)` which can form a GPU fence cycle with
        // out-of-order cross-queue game cell fences.
        let _win_gate = (!window_parts.is_empty()).then(gfx::lock_window_part_gate);
        q.ExecuteCommandLists(&[Some(list)]);
        match q.Signal(&fence, value) {
            Ok(()) => {
                s.signalled.store(value, Ordering::Release);
                if s.is_primary_sync {
                    note_copy_signalled(value);
                }
                for part in &window_parts {
                    gfx::note_window_part_sync(part, &fence, value);
                }
                if let Some(kind) = host::frames::copy_fence_kind(fence.as_raw() as usize) {
                    host::frames::copy_batch_signalled(kind, value, host::frames::qpc());
                }
            }
            Err(e) => {
                REFUSED.hit();
                host::log!("stream: the copy queue refused the signal of {value}: {e}");
                // CPU-signal the fence so waiters (and `signalled` watermarks) unblock cleanly
                // rather than deadlocking if the device was removed.
                let _ = fence.Signal(value);
                s.signalled.store(value, Ordering::Release);
                if s.is_primary_sync {
                    note_copy_signalled(value);
                }
            }
        }
    }
}

fn make(
    q: &ID3D12CommandQueue,
    op: Op,
    s: &Shared,
    wait_ev: Option<windows::Win32::Foundation::HANDLE>,
    win_utm_fence: Option<&ID3D12Fence>,
    win_utm_val: &mut u64,
) -> Option<UtmTiming> {
    match op {
        Op::Tiles { res, region, heap, start, .. } => {
            #[cfg(test)]
            {
                let mut b = s.block.lock().unwrap();
                while b.0 {
                    b.1 = true;
                    b = s.unblocked.wait(b).unwrap();
                }
                b.1 = false;
            }
            if heap.as_ref().is_some_and(foreign) {
                return None;
            }
            let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
            Some(exec_utm_on_resource(q, &res, win_utm_fence, win_utm_val, || match region {
                Some((at, size)) => {
                    let n = size.NumTiles;
                    unsafe { q.UpdateTileMappings(&res, 1, Some(&at), Some(&size), heap.as_ref(), 1, Some(&flag), Some(&start), Some(&n), D3D12_TILE_MAPPING_FLAG_NONE) }
                }
                None => unsafe { q.UpdateTileMappings(&res, 1, None, None, None::<&ID3D12Heap>, 1, Some(&flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE) },
            }))
        }
        Op::OneTile { res, at, tiles, heap, start } => {
            let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
            if foreign(&heap) {
                return None;
            }
            let flag = D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE;
            Some(exec_utm_on_resource(q, &res, win_utm_fence, win_utm_val, || unsafe {
                q.UpdateTileMappings(&res, 1, Some(&coord), Some(&size), &heap, 1, Some(&flag), Some(&start), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE);
            }))
        }
        Op::Skip { res, at, tiles } => {
            let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
            let flag = D3D12_TILE_RANGE_FLAG_SKIP;
            let is_win = gfx::is_window_part(&res);
            let td = std::time::Instant::now();
            unsafe { q.UpdateTileMappings(&res, 1, Some(&coord), Some(&size), None::<&ID3D12Heap>, 1, Some(&flag), None, Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE) }
            let driver_us = td.elapsed().as_micros() as u64;
            Some(UtmTiming { is_win, gate_us: 0, driver_us })
        }
        Op::Zeros { res, at, tiles, heap, run, first } => {
            if tiles == 0 || foreign(&heap) {
                return None;
            }
            let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
            let (mut starts, mut counts) = (Vec::new(), Vec::new());
            for (_, n, from) in zero_runs(run, first, at, tiles) {
                starts.push(from);
                counts.push(n);
            }
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; starts.len()];
            Some(exec_utm_on_resource(q, &res, win_utm_fence, win_utm_val, || unsafe {
                q.UpdateTileMappings(&res, 1, Some(&coord), Some(&size), &heap, flags.len() as u32, Some(flags.as_ptr()), Some(starts.as_ptr()), Some(counts.as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
            }))
        }
        Op::ZeroSweepInit { .. } => None,
        Op::Run { list, fence, value, window_parts } => {
            exec_run_list(q, list, fence, value, window_parts, s);
            None
        }
        Op::CloseAndRun { list, fence, value, window_parts } => {
            unsafe {
                if let Err(e) = list.Close() {
                    host::log!("stream: copy command list Close() failed for {value}: {e}");
                    return None;
                }
                match list.cast::<ID3D12CommandList>() {
                    Ok(cmd) => exec_run_list(q, cmd, fence, value, window_parts, s),
                    Err(e) => host::log!("stream: copy command list cast failed for {value}: {e}"),
                }
            }
            None
        }
        Op::Signal { fence, value } => {
            unsafe {
                if let Err(e) = q.Signal(&fence, value) {
                    REFUSED.hit();
                    host::log!("stream: the copy queue refused a gate signal of {value} ({e}); passed on the processor");
                    let _ = fence.Signal(value);
                }
                s.signalled.fetch_max(value, Ordering::AcqRel);
                if s.is_primary_sync {
                    note_copy_signalled(value);
                }
                if let Some(kind) = host::frames::copy_fence_kind(fence.as_raw() as usize) {
                    host::frames::copy_batch_signalled(kind, value, host::frames::qpc());
                }
            }
            None
        }
        Op::WaitComplete { fence, value } => {
            wait_fence_complete(&fence, value, s, wait_ev);
            None
        }
        Op::QueueWait { fence, value } => {
            unsafe {
                if fence.GetCompletedValue() >= value {
                    return None;
                }
                if let Err(e) = q.Wait(&fence, value) {
                    host::log!("stream: copy-queue GPU Wait({value}) refused: {e}");
                }
            }
            None
        }
    }
}

/// For a hang or removal report, taking no lock: the calls queued and what the submitter is in.
pub(crate) fn report() -> String {
    format!("{} calls queued for the card submitter, it is in {}", QUEUED.load(Ordering::Relaxed), KINDS[IN.load(Ordering::Relaxed) as usize % KINDS.len()])
}

#[cfg(test)]
mod heap_tests {
    use super::*;

    /// Tiles go only into a default card heap: an upload heap and a custom heap in system memory
    /// are refused (the form a heap opened over PC memory has).
    #[test]
    fn tiles_are_mapped_only_into_a_default_card_heap() {
        let dev = crate::testdev::warp();
        let heap = |props: D3D12_HEAP_PROPERTIES| -> Option<ID3D12Heap> {
            let d = D3D12_HEAP_DESC { SizeInBytes: 64 << 10, Properties: props, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
            let mut h: Option<ID3D12Heap> = None;
            unsafe { dev.CreateHeap(&d, &mut h) }.ok().and(h)
        };
        let default = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }).expect("a default heap");
        assert!(tile_heap_admitted(&default));
        let upload = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }).expect("an upload heap");
        assert!(!tile_heap_admitted(&upload));
        // A custom heap in system memory, if this device makes one (the software renderer does).
        if let Some(custom) = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() }) {
            assert!(!tile_heap_admitted(&custom));
        }
    }

    /// Multi-region batched `UpdateTileMappings` covering all four tile range types (`NONE`
    /// incrementing/disjoint heap tiles, `REUSE_SINGLE_TILE` shared tile, `NULL` sub-region and
    /// whole-resource unmaps, and `SKIP` preserving prior mappings) succeeds with zero debug-layer
    /// errors on both WARP and the local hardware GPU, and data copied into the mapped tiles reads
    /// back intact.
    #[test]
    fn batched_multi_region_tile_mappings_round_trip() {
        fn run_on(label: &str, dev: ID3D12Device) {
            let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
            let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let sub = Submitter::new(q);

            let tile = 64 * 1024u64;
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 8 * tile,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
            let res = res.unwrap();

            let mut heap: Option<ID3D12Heap> = None;
            unsafe {
                dev.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 4 * tile,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                        ..Default::default()
                    },
                    &mut heap,
                )
            }
            .unwrap();
            let heap = heap.unwrap();

            let mk_tile = |x: u32, num: u32, start: u32| Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: num, ..Default::default() })),
                heap: Some(heap.clone()),
                start,
                linear_span: None,
            };
            let mk_null = |x: u32, num: u32| Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: num, ..Default::default() })),
                heap: None,
                start: 0,
                linear_span: None,
            };

            // Step 1: Map tiles 1..3 -> heap 1..3 (incrementing NONE), duplicate tile 0 -> heap 3,
            // and contiguous OneTile (REUSE_SINGLE_TILE) on tiles 6 & 7 -> heap 0.
            sub.push_many([
                mk_tile(0, 1, 2),
                mk_tile(1, 2, 1), // tiles 1 -> heap 1, 2 -> heap 2
                mk_tile(5, 1, 3),
                mk_tile(0, 1, 3), // duplicate tile 0 -> flushes first batch before remapping tile 0
                Op::OneTile { res: res.clone(), at: 6, tiles: 1, heap: heap.clone(), start: 0 },
                Op::OneTile { res: res.clone(), at: 7, tiles: 1, heap: heap.clone(), start: 0 },
            ]);
            // Step 2: Exercise SKIP and sub-region NULL in a follow-up batch:
            // - remap tile 0 -> heap 2, SKIP tile 1 (preserving its heap 1 mapping!), remap tile 3 -> heap 3,
            // - NULL sub-region on tile 5.
            sub.push_many([
                mk_tile(0, 1, 2),
                Op::Skip { res: res.clone(), at: 1, tiles: 1 },
                mk_tile(3, 1, 3),
                mk_null(5, 1),
            ]);
            sub.push(Op::Signal { fence: fence.clone(), value: 1 });
            let t = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < 1 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] copy fence timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Upload distinct byte patterns into tile 0 (heap 2: 0xAB), tile 1 (preserved heap 1: 0xCD),
            // and tile 6 (shared heap 0: 0x5A), then read back tile 0, tile 1, and aliased tile 7!
            let up_desc = D3D12_RESOURCE_DESC { Width: 3 * tile, ..buf_desc };
            let mut up: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
            let up = up.unwrap();
            let mut rb: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }.unwrap();
            let rb = rb.unwrap();
            let mut p = std::ptr::null_mut();
            unsafe { up.Map(0, None, Some(&mut p)) }.unwrap();
            unsafe {
                std::ptr::write_bytes(p as *mut u8, 0xAB, tile as usize);
                std::ptr::write_bytes((p as *mut u8).add(tile as usize), 0xCD, tile as usize);
                std::ptr::write_bytes((p as *mut u8).add(2 * tile as usize), 0x5A, tile as usize);
            }
            unsafe { up.Unmap(0, None) };

            let alloc1: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list1: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc1, None) }.unwrap();
            unsafe {
                list1.CopyBufferRegion(&res, 0, &up, 0, tile);
                list1.CopyBufferRegion(&res, tile, &up, tile, tile);
                list1.CopyBufferRegion(&res, 6 * tile, &up, 2 * tile, tile);
                list1.Close().unwrap();
            }
            sub.push(Op::Run { list: list1.cast().unwrap(), fence: fence.clone(), value: 2, window_parts: Vec::new() });
            let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list2: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc2, None) }.unwrap();
            unsafe {
                list2.CopyBufferRegion(&rb, 0, &res, 0, tile);
                list2.CopyBufferRegion(&rb, tile, &res, tile, tile);
                list2.CopyBufferRegion(&rb, 2 * tile, &res, 7 * tile, tile); // reads shared heap 0 written via tile 6
                list2.Close().unwrap();
            }
            sub.push(Op::Run { list: list2.cast().unwrap(), fence: fence.clone(), value: 3, window_parts: Vec::new() });
            while unsafe { fence.GetCompletedValue() } < 3 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] copy run timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut rbp = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut rbp)) }.unwrap();
            let got0 = unsafe { std::slice::from_raw_parts(rbp as *const u8, 64) };
            let got1 = unsafe { std::slice::from_raw_parts((rbp as *const u8).add(tile as usize), 64) };
            let got7 = unsafe { std::slice::from_raw_parts((rbp as *const u8).add(2 * tile as usize), 64) };
            assert!(got0.iter().all(|&b| b == 0xAB), "[{label}] tile 0 NONE readback mismatch");
            assert!(got1.iter().all(|&b| b == 0xCD), "[{label}] tile 1 SKIP-preserved readback mismatch");
            assert!(got7.iter().all(|&b| b == 0x5A), "[{label}] tile 7 REUSE_SINGLE_TILE alias readback mismatch");
            unsafe { rb.Unmap(0, None) };

            // Unmap all tiles to NULL before dropping.
            sub.push(Op::Tiles { res: res.clone(), region: None, heap: None, start: 0, linear_span: None });
            sub.push(Op::Signal { fence: fence.clone(), value: 4 });
            while unsafe { fence.GetCompletedValue() } < 4 {
                assert!(t.elapsed().as_secs() < 10);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            drop(sub);
            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors: {errs:?}");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// On the software renderer: a `Zeros` mapping goes out in runs by each of the three ways a
    /// mapping is sent (one op alone; a batch, here with a skipped stretch between its pieces;
    /// the idle sweep, here of a buffer that is not its window's first): the buffer's tile `t`
    /// is the heap's tile `(first + t) % run`, so bytes written through one tile are read
    /// through the tile a run on and through that heap tile's place in the other buffers, and
    /// not through a neighbour. A tile given memory of its own and sent back to zeros is its
    /// tile of the heap again.
    #[test]
    fn zeros_are_mapped_in_runs_onto_their_heap() {
        let pieces = |run, first, at, tiles| zero_runs(run, first, at, tiles).collect::<Vec<_>>();
        assert_eq!(pieces(8, 0, 5, 20), [(5, 3, 5), (8, 8, 0), (16, 8, 0), (24, 1, 0)], "a piece ends where the heap does");
        assert_eq!(pieces(8, 3, 5, 20), [(5, 8, 0), (13, 8, 0), (21, 4, 0)], "the buffer's first tile in its window shifts the runs");
        assert_eq!(pieces(8, 0, 13, 1), [(13, 1, 5)], "one tile goes to its own tile of the heap");
        assert_eq!(pieces(8, 0, 5, 0), [], "no tiles, no piece");
        assert_eq!(pieces(512, 0, u32::MAX - 1, 2), [(u32::MAX - 1, 2, 510)], "the last tiles a count can name");
        let part = pieces(512, 0, 0, 65_535);
        assert_eq!((part.len(), part[127]), (128, (65_024, 511, 0)), "a part of 4 GiB less a tile: 128 ranges, the last of 511 tiles");
        assert_eq!(part.iter().map(|p| p.1).sum::<u32>(), 65_535, "the pieces are the tiles asked");

        const RUN: u32 = 8;
        let dev = crate::testdev::warp();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let sub = Submitter::new(q);
        let tile = 64 * 1024u64;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 32 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let reserved = || {
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        };
        let (alone, batched, swept) = (reserved(), reserved(), reserved());
        let heap_of = |tiles: u64| {
            let hd = D3D12_HEAP_DESC { SizeInBytes: tiles * tile, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default() };
            let mut h: Option<ID3D12Heap> = None;
            unsafe { dev.CreateHeap(&hd, &mut h) }.unwrap();
            h.unwrap()
        };
        let (heap, own) = (heap_of(RUN as u64), heap_of(4));
        let own_at = |at: u32, tiles: u32, start: u32| Op::Tiles { res: batched.clone(), region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() })), heap: Some(own.clone()), start, linear_span: None };
        let t = std::time::Instant::now();
        let reach = |value: u64| loop {
            let at = unsafe { fence.GetCompletedValue() };
            assert!(at != u64::MAX, "the device was removed");
            if at >= value {
                break;
            }
            assert!(t.elapsed().as_secs() < 20, "fence {value} timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let zeros = |res: &ID3D12Resource, at: u32, tiles: u32| Op::Zeros { res: res.clone(), at, tiles, heap: heap.clone(), run: RUN, first: 0 };
        let committed = |heap: D3D12_HEAP_TYPE, tiles: u64, state: D3D12_RESOURCE_STATES| {
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &D3D12_RESOURCE_DESC { Width: tiles * tile, ..desc }, state, None, &mut r) }.unwrap();
            r.unwrap()
        };
        let (up, back) = (committed(D3D12_HEAP_TYPE_UPLOAD, 2, D3D12_RESOURCE_STATE_GENERIC_READ), committed(D3D12_HEAP_TYPE_READBACK, 7, D3D12_RESOURCE_STATE_COPY_DEST));
        let mut p = std::ptr::null_mut();
        unsafe {
            up.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p as *mut u8, 0x5A, tile as usize);
            std::ptr::write_bytes((p as *mut u8).add(tile as usize), 0xC3, tile as usize);
            up.Unmap(0, None);
        }
        let value = std::cell::Cell::new(0u64);
        let run = |record: &dyn Fn(&ID3D12GraphicsCommandList)| {
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None) }.unwrap();
            record(&list);
            unsafe { list.Close() }.unwrap();
            value.set(value.get() + 1);
            sub.push(Op::Run { list: list.cast().unwrap(), fence: fence.clone(), value: value.get(), window_parts: Vec::new() });
            reach(value.get());
        };
        let read = |want: &[(&ID3D12Resource, u64, u8, &str)]| {
            run(&|l| {
                for (i, (res, at, _, _)) in want.iter().enumerate() {
                    unsafe { l.CopyBufferRegion(&back, i as u64 * tile, *res, at * tile, tile) };
                }
            });
            let mut p = std::ptr::null_mut();
            unsafe { back.Map(0, None, Some(&mut p)) }.unwrap();
            for (i, (_, at, byte, what)) in want.iter().enumerate() {
                let got = unsafe { std::slice::from_raw_parts((p as *const u8).add(i * tile as usize), 64) };
                assert!(got.iter().all(|b| b == byte), "tile {at}: {what}");
            }
            unsafe { back.Unmap(0, None) };
        };
        // The stretch the batch will skip has memory of its own, written through its tile 23.
        sub.push(own_at(22, 3, 0));
        run(&|l| unsafe { l.CopyBufferRegion(&batched, 23 * tile, &up, tile, tile) });
        // One op alone; once it is made, a batch; the sweep (of a buffer three tiles into its
        // window) when the submitter is idle.
        sub.push(zeros(&alone, 3, 27));
        run(&|_| {});
        sub.push_many([
            zeros(&batched, 0, 10),
            zeros(&batched, 10, 12),
            Op::Skip { res: batched.clone(), at: 22, tiles: 3 },
            zeros(&batched, 25, 5),
            Op::ZeroSweepInit { res: swept.clone(), tiles: 32, heap: heap.clone(), run: RUN, first: 3 },
        ]);
        run(&|_| {});
        while sub.shared.sweep_pending.load(Ordering::Acquire) != 0 {
            assert!(t.elapsed().as_secs() < 20, "the sweep timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Written through tile 5 of the first buffer: the heap's tile 5.
        run(&|l| unsafe { l.CopyBufferRegion(&alone, 5 * tile, &up, 0, tile) });
        read(&[
            (&batched, 23, 0xC3, "the skipped stretch keeps the memory it had"),
            (&alone, 13, 0x5A, "a run on, one op alone"),
            (&batched, 21, 0x5A, "the heap's tile 5, in a batch"),
            (&batched, 29, 0x5A, "the heap's tile 5, in a batch past a skipped stretch"),
            (&swept, 26, 0x5A, "the heap's tile 5 by the sweep, the buffer three tiles into its window"),
            (&alone, 6, 0, "the neighbour is the heap's tile 6"),
            (&swept, 29, 0, "tile 29 of the swept buffer is the heap's tile 0"),
        ]);
        // Tile 21 of the second buffer gets memory of its own, is written, and goes back to zeros.
        sub.push(own_at(21, 1, 3));
        run(&|l| unsafe { l.CopyBufferRegion(&batched, 21 * tile, &up, tile, tile) });
        read(&[(&batched, 21, 0xC3, "memory of its own"), (&alone, 13, 0x5A, "the heap's tile 5 is not written through it")]);
        sub.push(zeros(&batched, 21, 1));
        read(&[(&batched, 21, 0x5A, "back to zeros alone: the heap's tile 5 again")]);
        // Both in one batch, either way round: the later op is what the tile is.
        sub.push_many([own_at(21, 1, 3), zeros(&batched, 20, 3)]);
        read(&[(&batched, 21, 0x5A, "memory of its own, then zeros over it, in one batch"), (&batched, 20, 0, "tile 20 is the heap's tile 4")]);
        sub.push_many([zeros(&batched, 20, 3), own_at(21, 1, 3)]);
        read(&[(&batched, 21, 0xC3, "zeros, then memory of its own, in one batch"), (&batched, 22, 0, "tile 22 is the heap's tile 6 now")]);
        for res in [&alone, &batched, &swept] {
            sub.push(Op::Tiles { res: res.clone(), region: None, heap: None, start: 0, linear_span: None });
        }
        value.set(value.get() + 1);
        sub.push(Op::Signal { fence: fence.clone(), value: value.get() });
        reach(value.get());
        drop(sub);
        let errs = crate::testdev::errors(&dev);
        assert!(errs.is_empty(), "debug layer errors: {errs:?}");
    }

    #[test]
    fn tile_opt_skips_redundant_and_superseded_mappings_and_batches_page_bursts() {
        let dev = crate::testdev::warp();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let sub = Submitter::new(q);
        sub.set_force_opt(true);

        let tile = 64 * 1024u64;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut win: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut win) }.unwrap();
        let win = win.unwrap();
        let mut tex_shell: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex_shell) }.unwrap();
        let tex_shell = tex_shell.unwrap();

        let mut zeros: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: tile, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default() }, &mut zeros) }.unwrap();
        let zeros = zeros.unwrap();
        let mut page_heap: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: 2 * tile, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default() }, &mut page_heap) }.unwrap();
        let page_heap = page_heap.unwrap();

        let sup_1d_before = SUPERSEDED_1D_TILES.get();
        let skip_1d_before = SKIPPED_REDUNDANT_1D.get();
        let skip_whole_before = SKIPPED_WHOLE_NULL.get();
        let skip_sub_before = SKIPPED_SUB_NULL.get();

        // Hold page batch across separate pushes: initial OneTile(0..4 -> zeros), then in the same
        // held burst tile 2 -> zeros (redundant) followed by tile 2 -> page_heap[1] (supersedes the
        // intermediate zeros mapping!), plus a never-mapped shell unmapped at sub 0 and whole-NULL.
        sub.set_hold(true);
        sub.push(Op::OneTile { res: win.clone(), at: 0, tiles: 4, heap: zeros.clone(), start: 0 });
        sub.push(Op::OneTile { res: win.clone(), at: 2, tiles: 1, heap: zeros.clone(), start: 0 });
        sub.push(Op::Tiles {
            res: win.clone(),
            region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 2, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
            heap: Some(page_heap.clone()),
            start: 1,
            linear_span: None,
        });
        sub.push(Op::Tiles {
            res: tex_shell.clone(),
            region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 0, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 2, ..Default::default() })),
            heap: None,
            start: 0,
            linear_span: None,
        });
        sub.push(Op::Tiles { res: tex_shell.clone(), region: None, heap: None, start: 0, linear_span: None });
        assert!(sub.queued() >= 5, "held page batch keeps pure tile ops queued until batch ends");
        sub.set_hold(false);
        sub.push(Op::Signal { fence: fence.clone(), value: 1 });
        let t = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < 1 {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Now send a redundant duplicate mapping of tile 2 -> page_heap[1] in a second batch.
        sub.push(Op::Tiles {
            res: win.clone(),
            region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 2, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
            heap: Some(page_heap.clone()),
            start: 1,
            linear_span: None,
        });
        sub.push(Op::Signal { fence: fence.clone(), value: 2 });
        while unsafe { fence.GetCompletedValue() } < 2 {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        assert!(SUPERSEDED_1D_TILES.get() > sup_1d_before, "intermediate OneTile(2) superseded");
        assert!(SKIPPED_REDUNDANT_1D.get() > skip_1d_before, "duplicate Tiles(2 -> page_heap[1]) skipped");
        assert!(SKIPPED_WHOLE_NULL.get() > skip_whole_before, "never-mapped whole-resource NULL skipped");
        assert_eq!(SKIPPED_SUB_NULL.get(), skip_sub_before, "sub-NULL before whole-NULL was already pruned by SUPERSEDED_WHOLE");

        // Clean up mappings on `win` before drop.
        sub.push(Op::Tiles { res: win.clone(), region: None, heap: None, start: 0, linear_span: None });
        sub.push(Op::Signal { fence: fence.clone(), value: 3 });
        while unsafe { fence.GetCompletedValue() } < 3 {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(sub);
        let errs = crate::testdev::errors(&dev);
        assert!(errs.is_empty(), "debug layer errors: {errs:?}");
    }

    /// Idle background zero-tile sweep (`Op::ZeroSweepInit`) maps every untouched tile of a
    /// reserved buffer to the shared single tile without overwriting tiles already mapped to card
    /// memory (verified by readback on both WARP and local HW GPU with zero debug-layer errors).
    #[test]
    fn idle_zero_sweep_preserves_mapped_tiles_and_zeros_rest() {
        fn run_on(label: &str, dev: ID3D12Device) {
            let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
            let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let sub = Submitter::new(q);

            let tile = 64 * 1024u64;
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 8 * tile,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
            let res = res.unwrap();

            let mk_heap = |n: u64| -> ID3D12Heap {
                let mut h: Option<ID3D12Heap> = None;
                unsafe {
                    dev.CreateHeap(
                        &D3D12_HEAP_DESC {
                            SizeInBytes: n * tile,
                            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                            ..Default::default()
                        },
                        &mut h,
                    )
                }
                .unwrap();
                h.unwrap()
            };
            // Sentinel "zero" heap filled with 0x33 so readback proves the idle sweep actually
            // mapped untouched tiles (not merely reading zeros from NULL), while card_heap holds
            // 0xAB (tile 2) and 0xCD (tile 5).
            let sentinel = mk_heap(1);
            let card_heap = mk_heap(2);

            let mut up: Option<ID3D12Resource> = None;
            let up_desc = D3D12_RESOURCE_DESC { Width: 3 * tile, ..buf_desc };
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
            let up = up.unwrap();
            let mut p = std::ptr::null_mut();
            unsafe { up.Map(0, None, Some(&mut p)) }.unwrap();
            unsafe {
                std::ptr::write_bytes(p as *mut u8, 0x33, tile as usize);
                std::ptr::write_bytes((p as *mut u8).add(tile as usize), 0xAB, tile as usize);
                std::ptr::write_bytes((p as *mut u8).add(2 * tile as usize), 0xCD, tile as usize);
            }
            unsafe { up.Unmap(0, None) };

            // Initialize sentinel heap tile 0 with 0x33 via a placed buffer.
            let mut sentinel_buf: Option<ID3D12Resource> = None;
            let one_desc = D3D12_RESOURCE_DESC { Width: tile, ..buf_desc };
            unsafe { dev.CreatePlacedResource(&sentinel, 0, &one_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut sentinel_buf) }.unwrap();
            let sentinel_buf = sentinel_buf.unwrap();

            // Queue ZeroSweepInit followed immediately (in the same atomic push_many!) by real
            // card mappings for tile 2 and tile 5, plus upload copies into sentinel + tiles 2 & 5.
            // Because real ops preempt the idle sweep, tiles 2 & 5 are already tracked in
            // TileTracker before the idle sweep runs and must never be overwritten.
            let alloc1: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list1: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc1, None) }.unwrap();
            unsafe {
                list1.CopyBufferRegion(&sentinel_buf, 0, &up, 0, tile);
                list1.CopyBufferRegion(&res, 2 * tile, &up, tile, tile);
                list1.CopyBufferRegion(&res, 5 * tile, &up, 2 * tile, tile);
                list1.Close().unwrap();
            }
            sub.push_many([
                Op::ZeroSweepInit { res: res.clone(), tiles: 8, heap: sentinel.clone(), run: 1, first: 0 },
                Op::Tiles {
                    res: res.clone(),
                    region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 2, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
                    heap: Some(card_heap.clone()),
                    start: 0,
                    linear_span: None,
                },
                Op::Tiles {
                    res: res.clone(),
                    region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 5, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
                    heap: Some(card_heap.clone()),
                    start: 1,
                    linear_span: None,
                },
                Op::Run { list: list1.cast().unwrap(), fence: fence.clone(), value: 1, window_parts: Vec::new() },
            ]);
            let t = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < 1 || sub.sweep_pending() > 0 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] timed out waiting for idle sweep");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Read back all 8 tiles of `res`.
            let mut rb: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }.unwrap();
            let rb = rb.unwrap();
            let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list2: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc2, None) }.unwrap();
            unsafe {
                list2.CopyBufferRegion(&rb, 0, &res, 0, 8 * tile);
                list2.Close().unwrap();
            }
            sub.push(Op::Run { list: list2.cast().unwrap(), fence: fence.clone(), value: 2, window_parts: Vec::new() });
            while unsafe { fence.GetCompletedValue() } < 2 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] readback timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            let mut rbp = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut rbp)) }.unwrap();
            for idx in 0..8usize {
                let want = match idx {
                    2 => 0xAB,
                    5 => 0xCD,
                    _ => 0x33,
                };
                let got = unsafe { std::slice::from_raw_parts((rbp as *const u8).add(idx * tile as usize), 64) };
                assert!(got.iter().all(|&b| b == want), "[{label}] tile {idx}: expected {want:#x}, got {:#x}", got[0]);
            }
            unsafe { rb.Unmap(0, None) };

            sub.push(Op::Tiles { res: res.clone(), region: None, heap: None, start: 0, linear_span: None });
            sub.push(Op::Signal { fence: fence.clone(), value: 3 });
            while unsafe { fence.GetCompletedValue() } < 3 {
                assert!(t.elapsed().as_secs() < 10);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            drop(sub);
            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors: {errs:?}");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// Pure tile ops linger briefly (`LINGER_TIMEOUT`) and still drain without any barrier, while
    /// a `Signal` barrier drains them immediately.
    #[test]
    fn linger_drains_pure_tiles_without_barrier_and_wakes_immediately_on_signal() {
        let dev = crate::testdev::warp();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let sub = Submitter::new(q);

        let tile = 64 * 1024u64;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
        let res = res.unwrap();
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: 4 * tile, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default() }, &mut heap) }.unwrap();
        let heap = heap.unwrap();

        // Pure tile ops with NO barrier drain via linger timeout well within 100 ms.
        for x in 0..2u32 {
            sub.push(Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
                heap: Some(heap.clone()),
                start: x,
                linear_span: None,
            });
        }
        let t = std::time::Instant::now();
        while sub.queued() > 0 {
            assert!(t.elapsed() < std::time::Duration::from_secs(2), "pure tile ops did not drain after linger");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Pure tile ops followed by a Signal barrier wake and complete promptly.
        for x in 2..4u32 {
            sub.push(Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
                heap: Some(heap.clone()),
                start: x,
                linear_span: None,
            });
        }
        sub.push(Op::Signal { fence: fence.clone(), value: 1 });
        let t2 = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < 1 {
            assert!(t2.elapsed() < std::time::Duration::from_secs(2), "barrier did not wake linger");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        sub.push(Op::Tiles { res: res.clone(), region: None, heap: None, start: 0, linear_span: None });
        sub.push(Op::Signal { fence: fence.clone(), value: 2 });
        while unsafe { fence.GetCompletedValue() } < 2 {
            assert!(t2.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(sub);
        let errs = crate::testdev::errors(&dev);
        assert!(errs.is_empty(), "debug layer errors: {errs:?}");
    }

    /// Multi-region non-box (`UseBox = FALSE`) `UpdateTileMappings` on a 2D reserved texture's
    /// standard mip (multiple disjoint linear intervals mapped to disjoint offsets in one heap in
    /// a single call) and packed mip region succeeds with zero debug-layer errors and exact pixel
    /// readback on both WARP and the local RX 9070 XT GPU.
    #[test]
    fn multi_region_2d_standard_and_packed_tile_mappings_round_trip() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        fn run_on(label: &str, dev: ID3D12Device) {
            let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
            let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let tile = 64 * 1024u64;

            // 512x512 RGBA8 with full mip chain: mip 0 is 4x4 = 16 standard 64 KiB tiles (128x128 px each).
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 10,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
            let tex = tex.unwrap();

            let mut total_tiles = 0u32;
            let mut packed = D3D12_PACKED_MIP_INFO::default();
            let mut tiling = [D3D12_SUBRESOURCE_TILING::default(); 10];
            let mut num_sub = 10u32;
            unsafe { dev.GetResourceTiling(&tex, Some(&mut total_tiles), Some(&mut packed), None, Some(&mut num_sub), 0, tiling.as_mut_ptr()) };
            let mip0 = tiling[0];
            let mip0_tiles = mip0.WidthInTiles * mip0.HeightInTiles as u32;
            assert!(mip0_tiles >= 8, "[{label}] expected >= 8 tiles on mip 0, got {mip0_tiles}");

            // Allocate a single heap larger than mip0 + packed so we can place runs at non-contiguous
            // heap offsets in reverse order (proving multi-region non-box mapping in a single call).
            let heap_tiles = (mip0_tiles + packed.NumTilesForPackedMips + 8) as u64;
            let mut heap: Option<ID3D12Heap> = None;
            unsafe {
                dev.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: heap_tiles * tile,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
                        ..Default::default()
                    },
                    &mut heap,
                )
            }
            .unwrap();
            let heap = heap.unwrap();

            // Split mip 0's `mip0_tiles` linear tiles into 3 disjoint non-box runs crossing tile rows:
            // [0..3) -> heap[10..13), [3..9) -> heap[2..8), [9..mip0_tiles) -> heap[15..]
            // Push through `Submitter` with `linear_span` set so `entries_overlap` coalesces all 3
            // runs (+ packed mips) into ONE `UpdateTileMappings` call with zero `SPLIT_OVERLAP_ND`.
            let sub = Submitter::new(q.clone());
            let w = mip0.WidthInTiles;
            let coord_at = |sub_idx: u32, off: u32| D3D12_TILED_RESOURCE_COORDINATE { X: off % w, Y: off / w, Z: 0, Subresource: sub_idx };
            let r0 = 3u32;
            let r1 = 6u32;
            let r2 = mip0_tiles - r0 - r1;
            let split_nd_before = SPLIT_OVERLAP_ND.get();
            let mut ops = vec![
                Op::Tiles {
                    res: tex.clone(),
                    region: Some((coord_at(0, 0), D3D12_TILE_REGION_SIZE { NumTiles: r0, ..Default::default() })),
                    heap: Some(heap.clone()),
                    start: 10,
                    linear_span: Some((0, r0)),
                },
                Op::Tiles {
                    res: tex.clone(),
                    region: Some((coord_at(0, r0), D3D12_TILE_REGION_SIZE { NumTiles: r1, ..Default::default() })),
                    heap: Some(heap.clone()),
                    start: 2,
                    linear_span: Some((r0, r0 + r1)),
                },
                Op::Tiles {
                    res: tex.clone(),
                    region: Some((coord_at(0, r0 + r1), D3D12_TILE_REGION_SIZE { NumTiles: r2, ..Default::default() })),
                    heap: Some(heap.clone()),
                    start: 15,
                    linear_span: Some((r0 + r1, mip0_tiles)),
                },
            ];
            if packed.NumTilesForPackedMips > 0 {
                let psub = packed.NumStandardMips as u32;
                ops.push(Op::Tiles {
                    res: tex.clone(),
                    region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 0, Y: 0, Z: 0, Subresource: psub }, D3D12_TILE_REGION_SIZE { NumTiles: packed.NumTilesForPackedMips, ..Default::default() })),
                    heap: Some(heap.clone()),
                    start: 0,
                    linear_span: Some((0, packed.NumTilesForPackedMips)),
                });
            }
            sub.push_many(ops);
            sub.push(Op::Signal { fence: fence.clone(), value: 1 });
            let t0 = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < 1 {
                assert!(t0.elapsed().as_secs() < 10, "[{label}] tile batch timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(SPLIT_OVERLAP_ND.get(), split_nd_before, "[{label}] disjoint 2D linear_span ops must not split");
            drop(sub);

            // Upload a unique byte per pixel row/col into mip 0 and read it back intact.
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rows = 0u32;
            let mut total = 0u64;
            unsafe { dev.GetCopyableFootprints(&tex_desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), None, Some(&mut total)) };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut up: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
            let up = up.unwrap();
            let mut rb: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }.unwrap();
            let rb = rb.unwrap();

            let pitch = fp.Footprint.RowPitch as usize;
            let mut p = std::ptr::null_mut();
            unsafe { up.Map(0, None, Some(&mut p)) }.unwrap();
            for y in 0..512usize {
                let row = unsafe { std::slice::from_raw_parts_mut((p as *mut u8).add(y * pitch), 512 * 4) };
                for x in 0..512usize {
                    row[x * 4] = (x & 0xff) as u8;
                    row[x * 4 + 1] = (y & 0xff) as u8;
                    row[x * 4 + 2] = ((x >> 7) ^ (y >> 7)) as u8;
                    row[x * 4 + 3] = 0xEE;
                }
            }
            unsafe { up.Unmap(0, None) };

            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None) }.unwrap();
            let dst_tex = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&tex) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_up = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&up) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let dst_rb = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&rb) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            unsafe {
                list.CopyTextureRegion(&dst_tex, 0, 0, 0, &src_up, None);
                list.CopyTextureRegion(&dst_rb, 0, 0, 0, &dst_tex, None);
                list.Close().unwrap();
                q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                q.Signal(&fence, 2).unwrap();
            }
            let t = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < 2 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] copy timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            let mut rbp = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut rbp)) }.unwrap();
            for y in (0..512usize).step_by(31) {
                let row = unsafe { std::slice::from_raw_parts((rbp as *const u8).add(y * pitch), 512 * 4) };
                for x in (0..512usize).step_by(31) {
                    let want = [(x & 0xff) as u8, (y & 0xff) as u8, ((x >> 7) ^ (y >> 7)) as u8, 0xEE];
                    assert_eq!(&row[x * 4..x * 4 + 4], &want, "[{label}] pixel mismatch at ({x},{y})");
                }
            }
            unsafe { rb.Unmap(0, None) };

            let null_flag = D3D12_TILE_RANGE_FLAG_NULL;
            unsafe {
                q.UpdateTileMappings(&tex, 1, None, None, None::<&ID3D12Heap>, 1, Some(&null_flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
                q.Signal(&fence, 3).unwrap();
            }
            while unsafe { fence.GetCompletedValue() } < 3 {
                assert!(t.elapsed().as_secs() < 10);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors: {errs:?}");
            eprintln!("[{label}] 2D multi-region non-box UpdateTileMappings (mip0={mip0_tiles} tiles in 3 runs + packed={}) OK, 0 debug errors", packed.NumTilesForPackedMips);
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// Cross-queue synchronization across independent COPY queues (`q_tex` -> `q_unmap` -> `q_tex`)
    /// passes D3D12 Debug Layer cleanly on WARP and HW-GPU, and offloading a burst of NULL texture
    /// unmaps to a separate `q_unmap` isolates `q_sync` latency.
    #[test]
    fn multi_copy_queue_cross_wait_and_unmap_isolation() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        fn run_on(label: &str, dev: ID3D12Device, bench: bool) {
            let mk_q = || -> ID3D12CommandQueue {
                unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap()
            };
            let q_sync = mk_q();
            let q_tex = mk_q();
            let q_unmap = mk_q();
            let f_sync: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let f_tex: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let f_unmap: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();

            let tile = 64 * 1024u64;
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
            let tex = tex.unwrap();

            let mut heap: Option<ID3D12Heap> = None;
            unsafe {
                dev.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 8 * tile,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
                        ..Default::default()
                    },
                    &mut heap,
                )
            }
            .unwrap();
            let heap = heap.unwrap();

            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            unsafe { dev.GetCopyableFootprints(&tex_desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mk_buf = |ty: D3D12_HEAP_TYPE, st: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, st, None, &mut r) }.unwrap();
                r.unwrap()
            };
            let up1 = mk_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up2 = mk_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb = mk_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            for (u, byte) in [(&up1, 0xA5u8), (&up2, 0x5Au8)] {
                let mut p = std::ptr::null_mut();
                unsafe {
                    u.Map(0, None, Some(&mut p)).unwrap();
                    std::ptr::write_bytes(p as *mut u8, byte, total as usize);
                    u.Unmap(0, None);
                }
            }

            let coord0 = D3D12_TILED_RESOURCE_COORDINATE::default();
            let size4 = D3D12_TILE_REGION_SIZE { NumTiles: 4, ..Default::default() };
            let none_flag = D3D12_TILE_RANGE_FLAG_NONE;
            let null_flag = D3D12_TILE_RANGE_FLAG_NULL;
            let dst_tex = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&tex) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };

            // 1) q_tex maps tiles 0..4 -> heap[0..4], uploads 0xA5, signals f_tex = 1.
            let alloc1: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list1: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc1, None) }.unwrap();
            let src1 = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&up1) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let s0 = 0u32;
            let c4 = 4u32;
            unsafe {
                q_tex.UpdateTileMappings(&tex, 1, Some(&coord0), Some(&size4), &heap, 1, Some(&none_flag), Some(&s0), Some(&c4), D3D12_TILE_MAPPING_FLAG_NONE);
                list1.CopyTextureRegion(&dst_tex, 0, 0, 0, &src1, None);
                list1.Close().unwrap();
                q_tex.ExecuteCommandLists(&[Some(list1.cast().unwrap())]);
                q_tex.Signal(&f_tex, 1).unwrap();
            }

            let wait_fence = |f: &ID3D12Fence, val: u64| {
                if unsafe { f.GetCompletedValue() } >= val {
                    return;
                }
                let ev = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.unwrap();
                unsafe {
                    f.SetEventOnCompletion(val, ev).unwrap();
                    windows::Win32::System::Threading::WaitForSingleObject(ev, 10_000);
                    let _ = windows::Win32::Foundation::CloseHandle(ev);
                }
                assert!(unsafe { f.GetCompletedValue() } >= val, "[{label}] fence wait timed out for {val}");
            };

            // 2) Wait until f_tex >= 1 completes (D3D12 requires CPU-observed completion before
            // cross-queue UpdateTileMappings on a non-simultaneous-access texture: error 1047),
            // then unmap tex -> NULL on q_unmap and signal f_unmap = 1.
            wait_fence(&f_tex, 1);
            unsafe {
                q_unmap.UpdateTileMappings(&tex, 1, None, None, None::<&ID3D12Heap>, 1, Some(&null_flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
                q_unmap.Signal(&f_unmap, 1).unwrap();
            }

            // 3) Wait until f_unmap >= 1 completes, then remap tiles 0..4 -> heap[4..8] on q_tex,
            // upload 0x5A, read back, and signal f_tex = 2.
            let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list2: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc2, None) }.unwrap();
            let src2 = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&up2) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let dst_rb = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&rb) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let s4 = 4u32;
            wait_fence(&f_unmap, 1);
            unsafe {
                q_tex.UpdateTileMappings(&tex, 1, Some(&coord0), Some(&size4), &heap, 1, Some(&none_flag), Some(&s4), Some(&c4), D3D12_TILE_MAPPING_FLAG_NONE);
                list2.CopyTextureRegion(&dst_tex, 0, 0, 0, &src2, None);
                list2.CopyTextureRegion(&dst_rb, 0, 0, 0, &dst_tex, None);
                list2.Close().unwrap();
                q_tex.ExecuteCommandLists(&[Some(list2.cast().unwrap())]);
                q_tex.Signal(&f_tex, 2).unwrap();
            }

            wait_fence(&f_tex, 2);
            let mut rbp = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut rbp)) }.unwrap();
            let got = unsafe { std::slice::from_raw_parts(rbp as *const u8, 256) };
            assert!(got.iter().all(|&b| b == 0x5A), "[{label}] cross-queue remap readback mismatch: {:#x}", got[0]);
            unsafe { rb.Unmap(0, None) };

            // Clean up `tex` via q_unmap after f_tex = 2 is already complete.
            unsafe {
                q_unmap.UpdateTileMappings(&tex, 1, None, None, None::<&ID3D12Heap>, 1, Some(&null_flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
                q_unmap.Signal(&f_unmap, 2).unwrap();
            }
            wait_fence(&f_unmap, 2);

            if bench {
                // Measure q_sync small copy latency while 400 texture NULL unmaps execute on:
                // (A) the same copy queue, vs (B) a dedicated q_unmap thread + queue.
                let dummies: Vec<ID3D12Resource> = (0..400)
                    .map(|_| {
                        let mut r: Option<ID3D12Resource> = None;
                        unsafe { dev.CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
                        r.unwrap()
                    })
                    .collect();
                let sync_dst = mk_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                let sync_alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
                let sync_list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &sync_alloc, None) }.unwrap();
                unsafe {
                    sync_list.CopyBufferRegion(&sync_dst, 0, &up1, 0, 65536);
                    sync_list.Close().unwrap();
                }
                let cl: ID3D12CommandList = sync_list.cast().unwrap();

                // (A) Shared queue: 400 NULL unmaps + sync copy on q_sync.
                let t_a = std::time::Instant::now();
                unsafe {
                    for d in &dummies {
                        q_sync.UpdateTileMappings(d, 1, None, None, None::<&ID3D12Heap>, 1, Some(&null_flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
                    }
                    q_sync.ExecuteCommandLists(&[Some(cl.clone())]);
                    q_sync.Signal(&f_sync, 1).unwrap();
                }
                while unsafe { f_sync.GetCompletedValue() } < 1 {}
                let shared_us = t_a.elapsed().as_micros();

                // (B) Split queues: 400 NULL unmaps pushed on background q_unmap thread
                // (`track_redundant_nulls = false`) while q_sync runs the small copy concurrently.
                let unmap_sub = Submitter::new_with(q_unmap.clone(), "test unmap", false, false, false);
                let t_b = std::time::Instant::now();
                unmap_sub.push_many(dummies.iter().map(|d| Op::Tiles { res: d.clone(), region: None, heap: None, start: 0, linear_span: None }));
                unmap_sub.push(Op::Signal { fence: f_unmap.clone(), value: 3 });
                unsafe {
                    q_sync.ExecuteCommandLists(&[Some(cl)]);
                    q_sync.Signal(&f_sync, 2).unwrap();
                }
                while unsafe { f_sync.GetCompletedValue() } < 2 {}
                let split_sync_us = t_b.elapsed().as_micros();
                while unsafe { f_unmap.GetCompletedValue() } < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let split_unmap_us = t_b.elapsed().as_micros();
                drop(unmap_sub);
                eprintln!("[{label}] 400 NULL unmaps + 64 KiB sync copy: shared_queue={shared_us} us vs split_q_sync={split_sync_us} us (q_unmap drained in {split_unmap_us} us)");
            }

            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors: {errs:?}");
        }

        run_on("WARP", crate::testdev::warp(), false);
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev, true);
            }
        }
    }

    /// Disjoint 1D buffer mappings interleaved across multiple heaps (`H0, H1, zeros, H0, H1, zeros`)
    /// coalesce into one `UpdateTileMappings` per distinct heap instead of splitting on every
    /// alternation, out-of-order contiguous tiles sort and merge cleanly, and overlapping tiles on
    /// the same index strictly preserve chronological order (last writer wins).
    #[test]
    fn interleaved_disjoint_heaps_group_and_overlapping_tiles_preserve_order() {
        let dev = crate::testdev::warp();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let sub = Submitter::new_with(q, "test heap group", true, false, false);
        sub.set_force_opt(true);

        let tile = 64 * 1024u64;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 12 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
        let res = res.unwrap();

        let mk_heap = |tiles: u64| -> ID3D12Heap {
            let mut h: Option<ID3D12Heap> = None;
            unsafe {
                dev.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: tiles * tile,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                        ..Default::default()
                    },
                    &mut h,
                )
            }
            .unwrap();
            h.unwrap()
        };
        let h0 = mk_heap(4);
        let h1 = mk_heap(4);
        let hz = mk_heap(1);

        let mk_t = |x: u32, heap: &ID3D12Heap, start: u32| Op::Tiles {
            res: res.clone(),
            region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
            heap: Some(heap.clone()),
            start,
            linear_span: None,
        };

        // Interleave H0, H1, and out-of-order zeros across disjoint tiles 0..9, plus an overwrite
        // of tile 0 (H0:0 -> H1:3) which `prune_superseded` resolves to H1:3 cleanly, and an
        // overlapping partial write on tiles 10..12 followed by tile 10 alone.
        let splits_before = SPLIT_HEAP.get();
        sub.push_many([
            mk_t(0, &h0, 0),
            mk_t(1, &h1, 0),
            Op::OneTile { res: res.clone(), at: 8, tiles: 1, heap: hz.clone(), start: 0 },
            mk_t(2, &h0, 1),
            mk_t(3, &h1, 1),
            Op::OneTile { res: res.clone(), at: 6, tiles: 1, heap: hz.clone(), start: 0 },
            mk_t(4, &h0, 2),
            mk_t(5, &h1, 2),
            Op::OneTile { res: res.clone(), at: 7, tiles: 1, heap: hz.clone(), start: 0 },
            mk_t(0, &h1, 3), // supersedes tile 0 -> must end up mapped to h1:3!
            Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: 10, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 2, ..Default::default() })),
                heap: Some(h0.clone()),
                start: 2,
                linear_span: None,
            },
            mk_t(10, &h1, 2), // partial overlap on tile 10 -> must split segment and win for tile 10!
        ]);
        sub.push(Op::Signal { fence: fence.clone(), value: 1 });
        let t = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < 1 {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Only 3 distinct heaps in the first segment -> at most 2 heap transitions instead of 9+!
        let splits_delta = SPLIT_HEAP.get() - splits_before;
        assert!(splits_delta <= 3, "expected grouped heaps (<=3 transitions), got {splits_delta}");

        // Verify tile 0 aliases h1:3 (not h0:0) and tile 10 aliases h1:2 (not h0:2) by writing
        // distinct bytes into tile 5 (h1:2) and tile 0 (h1:3) and reading back tile 10 (h1:2) and
        // tile 11 (h0:3).
        let up_desc = D3D12_RESOURCE_DESC { Width: 2 * tile, ..buf_desc };
        let mut up: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
        let up = up.unwrap();
        let mut rb: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }.unwrap();
        let rb = rb.unwrap();
        let mut p = std::ptr::null_mut();
        unsafe {
            up.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p as *mut u8, 0x33, tile as usize);
            std::ptr::write_bytes((p as *mut u8).add(tile as usize), 0x77, tile as usize);
            up.Unmap(0, None);
        }
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None) }.unwrap();
        unsafe {
            // Write 0x33 to tile 5 (h1:2) and 0x77 to tile 11 (h0:3), then read back tile 10 (must
            // alias h1:2 == 0x33) and tile 11 (h0:3 == 0x77).
            list.CopyBufferRegion(&res, 5 * tile, &up, 0, tile);
            list.CopyBufferRegion(&res, 11 * tile, &up, tile, tile);
            list.Close().unwrap();
        }
        sub.push(Op::Run { list: list.cast().unwrap(), fence: fence.clone(), value: 2, window_parts: Vec::new() });
        let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
        let list2: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc2, None) }.unwrap();
        unsafe {
            list2.CopyBufferRegion(&rb, 0, &res, 10 * tile, tile);
            list2.CopyBufferRegion(&rb, tile, &res, 11 * tile, tile);
            list2.Close().unwrap();
        }
        sub.push(Op::Run { list: list2.cast().unwrap(), fence: fence.clone(), value: 3, window_parts: Vec::new() });
        while unsafe { fence.GetCompletedValue() } < 3 {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        unsafe {
            rb.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u8, (2 * tile) as usize);
            assert!(got[..64].iter().all(|&b| b == 0x33), "tile 10 must preserve later overlap (h1:2)");
            assert!(got[tile as usize..tile as usize + 64].iter().all(|&b| b == 0x77), "tile 11 must preserve h0:3");
            rb.Unmap(0, None);
        }
        drop(sub);
        let errs = crate::testdev::errors(&dev);
        assert!(errs.is_empty(), "debug layer errors: {errs:?}");
    }

    /// The unmap queue looks for urgent work before every resource while its backlog is small,
    /// and before every eighth once the backlog has grown past the line.
    #[test]
    fn the_unmap_queue_yields_before_every_resource_until_its_backlog_grows() {
        for i in 0..32 {
            assert!(unmap_yields_at(i, 0) && unmap_yields_at(i, UNMAP_YIELD_BACKLOG), "resource {i}");
            assert_eq!(unmap_yields_at(i, UNMAP_YIELD_BACKLOG + 1), i % 8 == 0, "resource {i}, past the line");
        }
    }

    #[test]
    fn urgent_gate_yields_when_active_and_wakes_immediately_on_done_or_waiter() {
        let gate = Arc::new(UrgentGate::default());
        assert!(!gate.is_active());

        gate.on_urgent_push(2, true);
        assert!(gate.is_active());
        assert!(gate.is_sync_active());

        // When an urgent submitter enters `WaitComplete`, `is_active()` and `is_sync_active()`
        // clear immediately so `q_unmap`/`q_tex` never stall a waiting `q_sync`.
        {
            let _w = UrgentWaiterGuard::new(&gate, true);
            assert!(!gate.is_active(), "waiter guard must suppress unmap yielding");
            assert!(!gate.is_sync_active(), "sync waiter guard must suppress tex yielding");
            gate.yield_briefly();
            gate.yield_for_sync();
        }
        assert!(gate.is_active(), "dropping waiter guard restores active state while urgent ops remain");
        assert!(gate.is_sync_active(), "dropping sync waiter guard restores sync active state");

        let g2 = Arc::clone(&gate);
        let waiter = std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            g2.yield_briefly();
            t0.elapsed()
        });
        std::thread::sleep(std::time::Duration::from_micros(50));
        gate.on_urgent_done(2, true);
        let elapsed = waiter.join().unwrap();
        assert!(!gate.is_active());
        assert!(!gate.is_sync_active());
        assert!(elapsed < std::time::Duration::from_millis(50), "yield_briefly stayed bounded: {elapsed:?}");
    }

    /// Regression: `q_sync` executing `UpdateTileMappings` and `Op::Run` on a registered streaming
    /// window part must remain strictly one-way (`q_sync -> game queue`) and complete without
    /// waiting on an uncompleted game-queue fence (preventing multi-queue GPU fence cycles).
    #[test]
    fn window_part_sync_never_deadlocks_on_in_flight_game_fence() {
        let dev = crate::testdev::warp();
        let q: ID3D12CommandQueue = unsafe {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
        }
        .unwrap();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let tile = 65_536u64;
        let part_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 2 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut part: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&part_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut part) }.unwrap();
        let part = part.unwrap();
        gfx::register_window_part(0x9b_0000_0000, 2 * tile, &part);

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: tile,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: tile,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&heap_desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();

        let up_desc = D3D12_RESOURCE_DESC { Width: tile, Flags: D3D12_RESOURCE_FLAG_NONE, ..part_desc };
        let mut up: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &up_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
        }
        .unwrap();
        let up = up.unwrap();
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None) }.unwrap();
        unsafe {
            list.CopyBufferRegion(&part, 0, &up, 0, tile);
            list.Close().unwrap();
        }

        // Submit UTM + CopyBufferRegion on the registered window part through `q_sync` and verify
        // both complete immediately without blocking on any external queue fence.
        let sub = Submitter::new(q);
        sub.push_many([
            Op::Tiles {
                res: part.clone(),
                region: Some((
                    D3D12_TILED_RESOURCE_COORDINATE { X: 0, ..Default::default() },
                    D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() },
                )),
                heap: Some(heap.clone()),
                start: 0,
                linear_span: Some((0, 1)),
            },
            Op::Run {
                list: list.cast().unwrap(),
                fence: fence.clone(),
                value: 1,
                window_parts: vec![part.clone()],
            },
        ]);
        let t = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < 1 {
            assert!(t.elapsed().as_secs() < 5, "q_sync window-part op must complete without deadlock");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(sub);
        gfx::unregister_window_part(&part);
        let errs = crate::testdev::errors(&dev);
        assert!(errs.is_empty(), "debug layer errors: {errs:?}");
    }

    /// I5: split `UpdateTileMappings` accounting keeps window-part gate waits separate from
    /// driver call durations across every `(win/tex, UtmKind)` bucket, tracks `> 5 ms` slow calls
    /// and maxes, and `exec_utm_on_resource` isolates gate contention from `do_utm` time.
    #[test]
    fn utm_split_stats_and_exec_separate_gate_wait_from_driver_time() {
        let dev = crate::testdev::warp();
        let tile = 65_536u64;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 2 * tile,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut tex_res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex_res) }.unwrap();
        let tex_res = tex_res.unwrap();
        let mut win_res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut win_res) }.unwrap();
        let win_res = win_res.unwrap();
        let mut heap: Option<ID3D12Heap> = None;
        unsafe {
            dev.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: tile,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: tile,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                },
                &mut heap,
            )
        }
        .unwrap();
        let heap = heap.unwrap();

        // 1) Op -> UtmKind classification covers all four mapping kinds.
        let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
        let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
        assert_eq!(
            UtmKind::classify_op(&Op::Tiles { res: tex_res.clone(), region: Some((coord, size)), heap: Some(heap.clone()), start: 0, linear_span: None }),
            UtmKind::CardMemory,
        );
        assert_eq!(
            UtmKind::classify_op(&Op::Tiles { res: tex_res.clone(), region: Some((coord, size)), heap: None, start: 0, linear_span: None }),
            UtmKind::NoMemory,
        );
        assert_eq!(
            UtmKind::classify_op(&Op::Tiles { res: tex_res.clone(), region: None, heap: None, start: 0, linear_span: None }),
            UtmKind::WholeResource,
        );
        assert_eq!(
            UtmKind::classify_op(&Op::OneTile { res: win_res.clone(), at: 0, tiles: 1, heap: heap.clone(), start: 0 }),
            UtmKind::Zeros,
        );
        assert_eq!(
            UtmKind::classify_op(&Op::Zeros { res: win_res.clone(), at: 0, tiles: 1, heap: heap.clone(), run: 1, first: 0 }),
            UtmKind::Zeros,
        );

        // 2) `UtmSplitStats` aggregates gate vs driver independently by `(win/tex, kind)`.
        let stats = UtmSplitStats::new();
        stats.record(UtmKind::CardMemory, UtmTiming { is_win: false, gate_us: 0, driver_us: 1200 }, 16);
        stats.record(UtmKind::CardMemory, UtmTiming { is_win: false, gate_us: 0, driver_us: 7500 }, 64);
        stats.record(UtmKind::CardMemory, UtmTiming { is_win: true, gate_us: 6200, driver_us: 400 }, 8);
        stats.record(UtmKind::NoMemory, UtmTiming { is_win: false, gate_us: 0, driver_us: 300 }, 4);
        stats.record(UtmKind::WholeResource, UtmTiming { is_win: false, gate_us: 0, driver_us: 900 }, 0);
        stats.record(UtmKind::Zeros, UtmTiming { is_win: true, gate_us: 150, driver_us: 80 }, 32);
        stats.record_gate_only(UtmKind::Zeros, 8100);

        let tex_card = stats.bucket(false, UtmKind::CardMemory);
        assert_eq!(tex_card.calls.load(Ordering::Relaxed), 2);
        assert_eq!(tex_card.tiles.load(Ordering::Relaxed), 80);
        assert_eq!(tex_card.gate_us.load(Ordering::Relaxed), 0);
        assert_eq!(tex_card.driver_us.load(Ordering::Relaxed), 8700);
        assert_eq!(tex_card.over_5ms.load(Ordering::Relaxed), 1);
        assert_eq!(tex_card.max_driver_us.load(Ordering::Relaxed), 7500);

        let win_card = stats.bucket(true, UtmKind::CardMemory);
        assert_eq!(win_card.calls.load(Ordering::Relaxed), 1);
        assert_eq!(win_card.tiles.load(Ordering::Relaxed), 8);
        assert_eq!(win_card.gate_us.load(Ordering::Relaxed), 6200);
        assert_eq!(win_card.driver_us.load(Ordering::Relaxed), 400);
        assert_eq!(win_card.over_5ms.load(Ordering::Relaxed), 1);
        assert_eq!(win_card.max_total_us.load(Ordering::Relaxed), 6600);
        assert_eq!(win_card.max_gate_us.load(Ordering::Relaxed), 6200);
        assert_eq!(win_card.max_driver_us.load(Ordering::Relaxed), 400);

        let win_zeros = stats.bucket(true, UtmKind::Zeros);
        assert_eq!(win_zeros.calls.load(Ordering::Relaxed), 1, "gate-only wait must not bump call count");
        assert_eq!(win_zeros.gate_us.load(Ordering::Relaxed), 8250);
        assert_eq!(win_zeros.driver_us.load(Ordering::Relaxed), 80);
        assert_eq!(win_zeros.over_5ms.load(Ordering::Relaxed), 1);
        assert_eq!(win_zeros.max_gate_us.load(Ordering::Relaxed), 8100);

        let tex_null = stats.bucket(false, UtmKind::NoMemory);
        assert_eq!(tex_null.calls.load(Ordering::Relaxed), 1);
        assert_eq!(tex_null.driver_us.load(Ordering::Relaxed), 300);
        let tex_whole = stats.bucket(false, UtmKind::WholeResource);
        assert_eq!(tex_whole.calls.load(Ordering::Relaxed), 1);
        assert_eq!(tex_whole.driver_us.load(Ordering::Relaxed), 900);

        // 3) Live `exec_utm_on_resource`: non-window resource has `is_win=false, gate_us=0`;
        // registered window part while `WINDOW_PART_GATE` is held puts the wait in `gate_us`,
        // leaving `driver_us` measuring only `do_utm`.
        let q: ID3D12CommandQueue = unsafe {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
        }
        .unwrap();
        let mut win_val = 0u64;
        let t_tex = exec_utm_on_resource(&q, &tex_res, None, &mut win_val, || {});
        assert!(!t_tex.is_win);
        assert_eq!(t_tex.gate_us, 0);

        gfx::register_window_part(0x9c_0000_0000, 2 * tile, &win_res);
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _g = gfx::lock_window_part_gate();
            let _ = tx.send(());
            std::thread::sleep(std::time::Duration::from_millis(12));
        });
        rx.recv().unwrap();
        let t_win = exec_utm_on_resource(&q, &win_res, None, &mut win_val, || {});
        holder.join().unwrap();
        gfx::unregister_window_part(&win_res);
        assert!(t_win.is_win);
        assert!(t_win.gate_us >= 5_000, "expected gate wait >= 5 ms, got {} us", t_win.gate_us);
        assert!(t_win.driver_us < t_win.gate_us, "driver_us ({} us) should exclude gate_us ({} us)", t_win.driver_us, t_win.gate_us);
    }
}
