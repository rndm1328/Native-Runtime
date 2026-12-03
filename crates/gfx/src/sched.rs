//! The console's waits on memory and its bottom-of-pipe values as PC fences (lane W).
//!
//! Console D3D12 list slot 74 `Wait64BitValueX(Address, ComparisonFunc, ReferenceValue,
//! Flags)` stops the card's front end at that point of the list until the u64 at the address
//! compares true (the console driver emits WAIT_REG_MEM64 into that list's own stream; flags 1
//! picks the PFP engine, 2 adds a CE wait: both are the same condition on the PC). List slot 72
//! `Write64BitValueBottomOfPipeX(Destination, Value, Flush, Flags)` with flags 0 writes the value
//! once the work before it is done (RELEASE_MEM). The game uses the pair across queues (exe: X-439,
//! X-441, X-470): a direct list writes a pass object's cell with the frame number and a compute
//! list waits for it, and the other way round; and the card waits for the frame gate, a cell the
//! processor writes when its arena flush is done (X-442, X-551).
//!
//! The PC form, with no time limit and nothing held on a processor thread:
//! - Each cell has one PC fence, made at first sight with the cell's bytes as its value (the
//!   console compares the memory itself, so bytes that already pass let the wait through). A pass
//!   object's cell is one of a fixed table of 128 u64 slots the game hands out from a free list
//!   and zeroes when it takes one (lane W's hand-back): the cells are few and stay put, and since
//!   every wait asks for the current frame number, a slot taken again whose fence still holds an
//!   older frame's number lets no wait through early.
//! - A game list is a run of PC lists, cut at each wait and at each value write (`cut`). At
//!   submit (`run`) each part goes to the queue as it comes; a wait is a queue Wait on its cell's
//!   fence before the part after it, a write a queue Signal of its cell's fence after the work
//!   before it. Lists ahead of a wait are not held: they are already on the queue.
//! - The PC list after a cut has none of the list's state, so the state the game set is set
//!   again on it through the game's own entries (`Keep`), and the engine's draw-time binds are
//!   told the PC list is new.
//! - A cell no list writes (the frame gate) is signalled from the processor with its bytes when
//!   gfx sees the processor's write: at the writer's hook (`gate_written`, a site after the
//!   game's flush job writes the gate) and at the game's every submit and signal.
//! - The only processor wait left is the PC's own rule: a list may not run again before its last
//!   run ended (`ran_before`); it has no limit and names what it waits for.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::{Interface, BOOL};
use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

use crate::{List, Obj};

static CELLS_MADE: host::Counter = host::Counter::new("gfx: cells the card waits on or writes (list slots 74, 72), each with a PC fence");
pub(crate) static CUTS: host::Counter = host::Counter::new("gfx: lists cut at a wait or a value write (the part before goes to the queue first)");
pub(crate) static CUTS_SKIPPED: host::Counter = host::Counter::new("gfx: empty list cuts avoided (leading/back-to-back waits and trailing/back-to-back value writes)");
static QUEUE_WAITS: host::Counter = host::Counter::new("gfx: queue waits on a cell's fence (list slot 74 not yet true at submit)");
static PASSED: host::Counter = host::Counter::new("gfx: memory waits already true at submit (no queue wait)");
static CELL_SIGNALS: host::Counter = host::Counter::new("gfx: cell fences signalled by a queue after the work before a value write (list slot 72, flags 0)");
static CPU_SIGNALS: host::Counter = host::Counter::new("gfx: cell fences signalled by the processor (a cell the game's processor writes: the frame gate)");
static GATE_HOOKS: host::Counter = host::Counter::new("gfx: frame-gate writer hooks (gfx_gate_written)");
static REPLAYED: host::Counter = host::Counter::new("gfx: state calls set again on the PC list after a cut");
pub(crate) static RAN_BEFORE: host::Counter = host::Counter::new("gfx: lists submitted again before their last run ended (waited for it, no limit: the PC runs a list once at a time)");
static LOWER: host::Counter = host::Counter::new("gfx: value writes lower than their cell's last (a fence only rises: later waits on it may pass early)");
static WAITS_BATCH_SPLIT_SAVED: host::Counter = host::Counter::new("gfx sched: ExecuteCommandLists batch splits saved (every wait already satisfied at submit)");
static CUTS_FOR_SATISFIED_WAIT: host::Counter = host::Counter::new("gfx sched: list cuts elided for a wait already satisfied at record time (WS4.1a+)");
static SELF_WAIT_ELIGIBLE: host::Counter = host::Counter::new("gfx sched: same-queue self waits eligible for elision (counted only, I3)");

// --- Cells. ---------------------------------------------------------------------------------

struct Cell {
    fence: ID3D12Fence,
    /// A list writes it (slot 72): only queues signal it.
    gpu: bool,
    /// Set if any value write lower than the cell's previous write (or completed fence) was ever
    /// seen (monotonicity guard for wait/cut elision analyses).
    ever_lower: bool,
    /// Set if the processor (`cpu_cells`) ever signalled this cell's fence.
    ever_cpu: bool,
    /// The last value a queue was told to signal, and that queue (the stall report's other end).
    last: Option<(usize, u64)>,
    /// Queue waits issued on it: (queue, value), pruned once passed.
    waits: Vec<(usize, u64)>,
}

impl Cell {
    /// Whether an unsatisfied queue wait by `q` for `value` is eligible for same-queue self-wait
    /// elision (WS4.1b, I3 counted only): the cell's last GPU signal was on `q` with a value at
    /// least `value`, the cell was never written lower, and it was never CPU-signalled.
    #[inline]
    fn self_wait_eligible(&self, q: usize, value: u64) -> bool {
        !self.ever_lower
            && !self.ever_cpu
            && matches!(self.last, Some((wq, wv)) if wq == q && wv >= value)
    }
}

static CELLS: Mutex<Option<HashMap<usize, Cell>>> = Mutex::new(None);

/// The u64 at a game address, as the card reads it.
fn bytes(at: usize) -> u64 {
    u64::from_le_bytes(unsafe { std::ptr::read_volatile(at as *const [u8; 8]) })
}

/// `f` on the cell at `at`, made at first sight with a fence at the cell's bytes.
fn with_cell<R>(at: usize, f: impl FnOnce(&mut Cell) -> R) -> Option<R> {
    let mut g = CELLS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if !m.contains_key(&at) {
        let fence: ID3D12Fence = match crate::device().map(|d| unsafe { d.CreateFence(bytes(at), D3D12_FENCE_FLAG_NONE) }) {
            Some(Ok(f)) => f,
            _ => {
                host::log!("gfx: no fence could be made for the cell at {at:#x}");
                return host::stop!("gfx: a cell's fence could not be made (its waits and writes left out)", None);
            }
        };
        if CELLS_MADE.hit() <= 64 {
            host::log!("gfx: cell {at:#x} first seen with {} in it", bytes(at));
        }
        m.insert(at, Cell { fence, gpu: false, ever_lower: false, ever_cpu: false, last: None, waits: Vec::new() });
        static REPORT: std::sync::Once = std::sync::Once::new();
        REPORT.call_once(|| crate::add_report(report));
    }
    Some(f(m.get_mut(&at).unwrap()))
}

/// The processor may have written a cell: each cell no list writes whose bytes are past its fence
/// has its fence signalled with them. Cheap (a handful of cells); called at the writer's hook and
/// at every submit and signal of the game's.
pub(crate) fn cpu_cells() {
    let mut g = CELLS.lock().unwrap();
    let Some(m) = g.as_mut() else { return };
    for (&at, c) in m.iter_mut().filter(|(_, c)| !c.gpu) {
        let v = bytes(at);
        if v > unsafe { c.fence.GetCompletedValue() } && v != u64::MAX {
            c.ever_cpu = true;
            CPU_SIGNALS.hit();
            if let Err(e) = unsafe { c.fence.Signal(v) } {
                host::log!("gfx: signalling the cell at {at:#x} with {v} failed: {e}");
            }
        }
    }
}

// exe: X-442, X-551
/// The frame gate's writer hook (a call-hook site after the game's flush job writes the gate; the
/// hand-back names it): the processor's write has landed.
pub(crate) unsafe extern "system" fn gate_written(_ret: usize, _a: usize, _b: usize, _c: usize, _d: usize) {
    GATE_HOOKS.hit();
    cpu_cells();
}

/// The stall report's lines: every queue wait not passed, with both ends (who waits for what,
/// what the cell reads, who last wrote it). try_lock only (crate::queues_report).
fn report() -> String {
    let Ok(mut g) = CELLS.try_lock() else { return "gfx: cells: the lock is held".into() };
    let Some(m) = g.as_mut() else { return String::new() };
    let mut out = Vec::new();
    for (&at, c) in m.iter_mut() {
        let done = unsafe { c.fence.GetCompletedValue() };
        c.waits.retain(|&(_, v)| v > done);
        for &(q, v) in &c.waits {
            let by = match (c.gpu, c.last) {
                (false, _) => "the processor (the frame gate: its writer hook or the next submit or signal)".to_string(),
                (true, Some((wq, wv))) => format!("queue {} with {wv}", crate::object_name(crate::real_of(wq as *mut c_void))),
                (true, None) => "a list not yet submitted".to_string(),
            };
            out.push(format!("cell {at:#x} reads {}, its fence {done}: queue {} waits for {v}; written by {by}", bytes(at), crate::object_name(crate::real_of(q as *mut c_void))));
        }
    }
    if out.is_empty() { "gfx: cells: no queue waits on a cell".into() } else { format!("gfx: cells: {}", out.join("; ")) }
}

/// (lane I2, diag) Who writes the cell at `at` now: the queue that last signalled it, or the
/// processor (try-lock).
pub(crate) fn writer(at: usize) -> String {
    let Ok(g) = CELLS.try_lock() else { return "(the cells' lock is held)".into() };
    match g.as_ref().and_then(|m| m.get(&at)) {
        Some(c) if c.gpu => c.last.map_or("a list not yet submitted".into(), |(q, v)| format!("queue {} with {v}", crate::object_name(crate::real_of(q as *mut c_void)))),
        Some(_) => "the processor".into(),
        None => "no cell".into(),
    }
}

// --- A game list's PC lists. -------------------------------------------------------------------

/// One PC list of a game list's recording: the waits before it, the list (one reference, ours),
/// the value writes after it.
struct Seg {
    waits: Vec<(usize, u64)>,
    list: usize,
    writes: Vec<(usize, u64)>,
}

/// A game list's recording beyond the PC list it records on now (`Obj::real`).
#[derive(Default)]
pub(crate) struct ListSched {
    /// The PC lists before the one recording now.
    segs: Vec<Seg>,
    /// The waits before the PC list recording now, and the writes after it.
    waits: Vec<(usize, u64)>,
    writes: Vec<(usize, u64)>,
    /// The recording's allocator (real), for the PC lists after a cut.
    alloc: usize,
    keep: Keep,
    /// Queries begun and not ended (a cut inside one is refused by Direct3D).
    open_queries: i32,
}

impl Drop for ListSched {
    fn drop(&mut self) {
        for s in self.segs.drain(..) {
            give_back(s.list);
        }
    }
}

/// Closed PC lists free to record on: (type, list). Taken only once their last run ended.
static POOL: Mutex<Vec<(i32, usize)>> = Mutex::new(Vec::new());
/// Each PC list's last run: its queue's fence and value.
static LAST_RUN: Mutex<Option<HashMap<usize, (ID3D12Fence, u64)>>> = Mutex::new(None);

fn done(list: usize) -> bool {
    LAST_RUN.lock().unwrap().as_ref().and_then(|m| m.get(&list)).is_none_or(|(f, v)| unsafe { f.GetCompletedValue() } >= *v)
}

fn give_back(list: usize) {
    let raw = list as *mut c_void;
    let ty = unsafe { List::from_raw_borrowed(&raw) }.map_or(0, |l| unsafe { l.GetType() }.0);
    POOL.lock().unwrap().push((ty, list));
}

/// A PC list of type `ty` recording on `alloc` with `pipeline`: a pooled one whose last run
/// ended, or a new one.
fn recording(ty: D3D12_COMMAND_LIST_TYPE, alloc: usize, pipeline: *mut c_void) -> Option<usize> {
    let alloc = alloc as *mut c_void;
    let a = unsafe { ID3D12CommandAllocator::from_raw_borrowed(&alloc) }?;
    let p = unsafe { ID3D12PipelineState::from_raw_borrowed(&pipeline) };
    let pooled = {
        let mut pool = POOL.lock().unwrap();
        if pool.is_empty() {
            None
        } else {
            let last = LAST_RUN.lock().unwrap();
            let map = last.as_ref();
            pool.iter()
                .position(|&(t, l)| {
                    t == ty.0
                        && map
                            .and_then(|m| m.get(&l))
                            .is_none_or(|(f, v)| unsafe { f.GetCompletedValue() } >= *v)
                })
                .map(|i| pool.swap_remove(i).1)
        }
    };
    if let Some(l) = pooled {
        let raw = l as *mut c_void;
        let list = unsafe { List::from_raw_borrowed(&raw) }.unwrap();
        if let Err(e) = unsafe { list.Reset(a, p) } {
            host::log!("gfx: a pooled PC list's reset failed: {e}");
            return host::stop!("gfx: a pooled PC list could not be reset", None);
        }
        OPENED.hit();
        crate::layouts::begin(raw);
        return Some(l);
    }
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let dev = crate::device()?;
    let made: windows::core::Result<List> = unsafe { dev.CreateCommandList(0, ty, a, p) };
    match made {
        Ok(l) => {
            if let Ok(o) = l.cast::<ID3D12Object>() {
                crate::name_object(&o, &format!("cut list {} type {}", MADE.fetch_add(1, Relaxed), ty.0));
            }
            OPENED.hit();
            let raw = l.into_raw();
            crate::layouts::begin(raw);
            Some(raw as usize)
        }
        Err(e) => {
            host::log!("gfx: a PC list after a cut could not be made: {e}");
            host::stop!("gfx: no PC list for the part after a cut", None)
        }
    }
}

/// Per-list scheduling state stored in `ListPre::sched_state` (lock-free fast path).
/// - `SCHED_CLEAN` (0): no GPU work and no pending `writes` on the current PC list.
/// - `SCHED_DIRTY` (1): GPU work has been recorded on the current PC list, no pending `writes`.
/// - `SCHED_PENDING_WRITE` (2): value write(s) queued to signal after the current PC list; a
///   subsequent GPU work command or memory wait must cut the list first so the signal fires before
///   it. If the list closes with no further work, no trailing empty PC list is created.
const SCHED_CLEAN: u8 = 0;
const SCHED_DIRTY: u8 = 1;
const SCHED_PENDING_WRITE: u8 = 2;

/// Called before recording any GPU work onto game list `l`: transitions `CLEAN -> DIRTY` without
/// locking, or performs a deferred cut when `PENDING_WRITE` is set so the preceding value write(s)
/// signal before this command runs.
#[inline(always)]
pub(crate) fn before_work(l: *mut c_void) {
    let p = crate::pre_list(l);
    let st = p.sched_state.load(Relaxed);
    if st == SCHED_DIRTY {
        return;
    }
    if st == SCHED_CLEAN {
        p.sched_state.store(SCHED_DIRTY, Relaxed);
        return;
    }
    before_work_cut(l);
}

#[cold]
#[inline(never)]
fn before_work_cut(l: *mut c_void) {
    unsafe {
        let _ = cut(l);
    }
    crate::pre_list(l).sched_state.store(SCHED_DIRTY, Relaxed);
}

/// Called from `list_close`: accounts for a trailing `write` that closed without needing a cut.
pub(crate) fn close(l: *mut c_void) {
    let p = crate::pre_list(l);
    if p.sched_state.load(Relaxed) == SCHED_PENDING_WRITE {
        CUTS_SKIPPED.hit();
    }
}

pub(crate) static OPENED: host::Counter = host::Counter::new("gfx: PC lists gfx opened on a game allocator itself (reset or made recording there: the part after a cut)");
pub(crate) static CLOSED_MADE: host::Counter = host::Counter::new("gfx: PC lists made closed for a reset (no pooled list of the type had ended its last run)");

/// A closed PC list of type `ty` that records nowhere: a pooled one whose last run ended (the
/// pool's lists are closed), or a new one made closed.
pub(crate) fn closed(ty: D3D12_COMMAND_LIST_TYPE) -> Option<usize> {
    let pooled = {
        let mut pool = POOL.lock().unwrap();
        pool.iter().position(|&(t, l)| t == ty.0 && done(l)).map(|i| pool.swap_remove(i).1)
    };
    if pooled.is_some() {
        return pooled;
    }
    let made: windows::core::Result<List> = match crate::device() {
        Some(dev) => dev.cast::<ID3D12Device4>().and_then(|dev| unsafe { dev.CreateCommandList1(0, ty, D3D12_COMMAND_LIST_FLAG_NONE) }),
        None => Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL)),
    };
    match made {
        Ok(l) => {
            CLOSED_MADE.hit();
            if let Ok(o) = l.cast::<ID3D12Object>() {
                crate::name_object(&o, &format!("reset list {} type {}", CLOSED_MADE.get(), ty.0));
            }
            Some(l.into_raw() as usize)
        }
        Err(e) => {
            host::log!("gfx: a closed PC list for a reset could not be made: {e}");
            // The game's reset goes to the list still on the card: Direct3D takes it, and the
            // list's next submission waits for that run (ran_before), as a list is run once at a time.
            host::stop!("gfx: no PC list to swap in at a reset while the list's last run is on the card (reset as it is: its next submission waits for that run)", None)
        }
    }
}

/// The game list `l` was made or reset on `alloc`: a new recording. Its earlier PC lists go to
/// the pool; a PC list whose last run has not ended is swapped for one that has, so the new
/// recording never waits for the card (Direct3D lets a list reset while it runs, not run twice).
///
/// The list swapped in is taken closed and is not reset here: the game's reset, which follows,
/// is its one reset on the allocator. (It was reset on the allocator and closed at once here,
/// and then reset again by the game's reset: valid Direct3D 12, but an empty recording that is
/// never submitted between two resets on one allocator. Measured on one card and driver, an
/// RX 6900 XT on 32.0.21045.29003: with that pair at most resets, the process's CPU-visible
/// video memory grew about 1 MiB a reset until it could not be reserved and the device was
/// removed; without it, it stays level. A card that runs behind takes this path at most resets.)
pub(crate) unsafe fn reset(l: *mut c_void, alloc: *mut c_void) {
    let p = crate::pre_list(l);
    p.sched_state.store(SCHED_CLEAN, Relaxed);
    let mut s = p.sched.lock().unwrap();
    for g in s.segs.drain(..) {
        give_back(g.list);
    }
    s.waits.clear();
    s.writes.clear();
    s.keep = Keep::default();
    s.open_queries = 0;
    s.alloc = crate::real_of(alloc) as usize;
    let now = crate::real_of(l) as usize;
    if now != 0 && !done(now) {
        let raw = now as *mut c_void;
        let ty = unsafe { List::from_raw_borrowed(&raw).unwrap().GetType() };
        if let Some(x) = closed(ty) {
            set_real(l, x);
            give_back(now);
            SWAPS.hit();
        }
    }
}

pub(crate) static SWAPS: host::Counter = host::Counter::new("gfx: list resets while their last run is on the card: recorded on another PC list (no wait)");

/// The game list's PC list is now `x`.
fn set_real(l: *mut c_void, x: usize) {
    unsafe { std::sync::atomic::AtomicPtr::from_ptr(&raw mut (*(l as *mut Obj)).real).store(x as *mut c_void, Release) };
}

/// Opt-out rollback for WS4.1a+ record-time satisfied wait cut elision (`VICTORY_ELIDE_SATISFIED_CUTS=0`).
#[inline]
fn elide_satisfied_cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ELIDE_SATISFIED_CUTS").as_deref() != Ok("0"))
}

/// Check whether tracked monotonic cell `at` is already definitively satisfied (`>= value`) at
/// record time so a `SCHED_DIRTY` wait can skip cutting the PC command list (WS4.1a+):
/// - Must already exist in `CELLS` (unseen cells fall through once so `with_cell` tracks them).
/// - Must never have been written lower (`!c.ever_lower`).
/// - Its D3D12 fence must have already completed `>= value` (`done != u64::MAX && done >= value`),
///   or for a CPU-only cell (`!c.gpu`), its memory cell must already read `>= value`.
fn wait_satisfied_at_record(at: usize, value: u64) -> bool {
    let g = CELLS.lock().unwrap();
    let Some(c) = g.as_ref().and_then(|m| m.get(&at)) else {
        return false;
    };
    if c.ever_lower {
        return false;
    }
    let done = unsafe { c.fence.GetCompletedValue() };
    (done != u64::MAX && done >= value) || (!c.gpu && bytes(at) >= value)
}

/// List slot 74 at its place in the list: the part recorded so far is cut off, the wait stands
/// before the rest. When the current PC list has neither recorded GPU work nor pending writes yet
/// (`SCHED_CLEAN`), the wait attaches directly without cutting an empty PC list. When the wait's
/// tracked monotonic cell is already completed at record time (`SCHED_DIRTY`, `passes::times_on()`
/// off), the wait and list cut are elided outright (WS4.1a+).
pub(crate) unsafe fn wait(l: *mut c_void, at: usize, value: u64) {
    let p = crate::pre_list(l);
    let st = p.sched_state.load(Relaxed);
    if st == SCHED_CLEAN {
        p.sched.lock().unwrap().waits.push((at, value));
        crate::passes::gate(l, at, value, true); // lane I2 (diag): the gate's cell
        CUTS_SKIPPED.hit();
        return;
    }
    if st == SCHED_DIRTY
        && !crate::passes::times_on()
        && elide_satisfied_cuts()
        && wait_satisfied_at_record(at, value)
    {
        CUTS_FOR_SATISFIED_WAIT.hit();
        PASSED.hit();
        return;
    }
    if unsafe { cut(l) } {
        p.sched.lock().unwrap().waits.push((at, value));
        crate::passes::gate(l, at, value, true); // lane I2 (diag): the gate's cell
    }
}

/// List slot 72 (flags 0) at its place: the value is the cell's after the work before it.
/// Defers cutting the PC list until later GPU work or a wait arrives, eliminating empty trailing
/// PC lists and redundant state replays when a list ends on a pass-completion write.
pub(crate) unsafe fn write(l: *mut c_void, at: usize, value: u64) {
    let p = crate::pre_list(l);
    let open = {
        let mut s = p.sched.lock().unwrap();
        s.writes.push((at, value));
        s.open_queries
    };
    if open > 0 {
        host::log!("gfx: a wait or value write inside {open} open queries on list {l:p}");
        host::stop!("gfx: a cut inside an open query (the query would end on another PC list; not cut)", return);
    }
    if crate::passes::times_on() {
        if unsafe { cut(l) } {
            crate::passes::gate(l, at, value, false); // lane I2 (diag): the gate's cell
        }
        return;
    }
    if p.sched_state.swap(SCHED_PENDING_WRITE, Relaxed) == SCHED_PENDING_WRITE {
        CUTS_SKIPPED.hit();
    }
}

/// End the game list's PC list here and record on a new one with the same state.
unsafe fn cut(l: *mut c_void) -> bool {
    let p = crate::pre_list(l);
    let (v, r) = unsafe { crate::pc::<List>(l) };
    let ty = unsafe { (v.base__.GetType)(r) };
    let (alloc, open) = {
        let s = p.sched.lock().unwrap();
        (s.alloc, s.open_queries)
    };
    if open > 0 {
        host::log!("gfx: a wait or value write inside {open} open queries on list {l:p}");
        host::stop!("gfx: a cut inside an open query (the query would end on another PC list; not cut)", return false);
    }
    if alloc == 0 {
        host::log!("gfx: a wait or value write on list {l:p} whose allocator gfx was not told");
        return host::stop!("gfx: a cut on a list with no known allocator (not cut)", false);
    }
    // The pipeline on the PC list now (a fade form is set again at its next draw).
    let pipeline = p.pc_pipeline.load(Relaxed);
    // The part after a cut runs in an ExecuteCommandLists of its own: this PC list returns the
    // buffers it wrote or moved to COMMON, as at the game's close (lane S, states.rs).
    crate::passes::cut(l);
    crate::states::close(l);
    let hr = unsafe { (v.Close)(r) };
    if hr.is_err() {
        host::log!("gfx: closing list {l:p}'s PC list at a cut failed {hr:?}");
    }
    let Some(new) = recording(ty, alloc, pipeline) else {
        // The list stays closed: the game's next calls on it fail on the PC. Named above.
        return false;
    };
    set_real(l, new);
    // Diag builds: the part carries its game list's name, as list_reset names the first PC list,
    // so a device removal's report can dump that game list's trace (a pooled list kept another's).
    if cfg!(debug_assertions) {
        let raw = new as *mut c_void;
        if let Some(o) = unsafe { ID3D12Object::from_raw_borrowed(&raw) } {
            crate::name_object(o, &format!("game list {l:p}"));
        }
    }
    CUTS.hit();
    let calls = {
        let mut s = p.sched.lock().unwrap();
        let (waits, writes) = (std::mem::take(&mut s.waits), std::mem::take(&mut s.writes));
        s.segs.push(Seg { waits, list: r as usize, writes });
        s.keep.calls.clone()
    };
    p.sched_state.store(SCHED_CLEAN, Relaxed);
    // The PC list's own state again: our heaps, then the game's calls in their order; the
    // engine's binds and fade form are set again at the next draw.
    p.fade_on.store(false, Relaxed);
    p.rt_dirty.store(true, Relaxed);
    p.bound_ib.store(0, Relaxed);
    p.eng.lock().unwrap().new_pc_list();
    p.ceng.lock().unwrap().new_pc_list();
    crate::set_heaps(l);
    for (slot, _, a) in &calls {
        REPLAYED.hit();
        unsafe { replay(l, *slot, a) };
    }
    true
}

/// One part of a submission: the waits before a PC list, the list, the writes after it.
pub(crate) struct Part {
    waits: Vec<(usize, u64)>,
    pub(crate) list: *mut c_void,
    writes: Vec<(usize, u64)>,
}

/// The game list's PC lists in order, with their waits and writes (the same each time a closed
/// list runs again).
pub(crate) fn parts(l: *mut c_void) -> Vec<Part> {
    let s = crate::pre_list(l).sched.lock().unwrap();
    let mut v: Vec<Part> = s.segs.iter().map(|g| Part { waits: g.waits.clone(), list: g.list as *mut c_void, writes: g.writes.clone() }).collect();
    v.push(Part { waits: s.waits.clone(), list: crate::real_of(l), writes: s.writes.clone() });
    v
}

/// Before a submission: each PC list whose last run has not ended is waited for (Direct3D runs a
/// list once at a time; the console runs it again at once). No limit; after a second it names
/// the list and what the card is waiting on, every five seconds.
pub(crate) fn ran_before(parts: &[Part]) {
    for p in parts {
        let Some((f, at)) = LAST_RUN.lock().unwrap().as_ref().and_then(|m| m.get(&(p.list as usize))).cloned() else { continue };
        if unsafe { f.GetCompletedValue() } >= at {
            continue;
        }
        RAN_BEFORE.hit();
        let t_ran = std::time::Instant::now();
        let _part = crate::part(207, "part a list's last run waited for at its submit");
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap_or_default();
        if unsafe { f.SetEventOnCompletion(at, ev) }.is_err() {
            host::log!("gfx: waiting for a list's last run could not be set up");
        } else {
            let mut waited = 0u32;
            while unsafe { WaitForSingleObject(ev, if waited == 0 { 1000 } else { 5000 }) } != WAIT_OBJECT_0 {
                waited += 1;
                host::log!("gfx: PC list {} runs again: its last run (value {at}) has not ended; the card waits on: {}", crate::object_name(p.list), report());
            }
        }
        let _ = unsafe { CloseHandle(ev) };
        host::frames::add_ran_before_wait_us(t_ran.elapsed().as_micros() as u64);
    }
}

/// The submission's PC lists to the queue `q`, in order: each wait a queue Wait before the part
/// after it, each write a queue Signal after the work before it. `run` false: the lists are left
/// out (`VICTORY_SUBMITS_UPTO`), the waits and writes still go.
/// Returns `(layout_ticks, exec_ticks)` in QPC ticks for per-frame submission diagnostics.
pub(crate) unsafe fn run(q: *mut c_void, parts: &[Part], begin: Option<*mut c_void>, end: Option<*mut c_void>, run: bool) -> (u64, u64) {
    let queue = unsafe { ID3D12CommandQueue::from_raw_borrowed(&(*(q as *const Obj)).real) }.unwrap();
    // The layout model's order is the layer's (layouts.rs `ORDER`); the model is on unless
    // `VICTORY_LAYOUTS=0`, the buffer batch cuts below unless `VICTORY_READ_CARRY=0` (states.rs).
    let on = crate::layouts::on();
    let carry = crate::states::read_carry();
    let mut layout_ticks = 0u64;
    let mut exec_ticks = 0u64;
    let t_lo = host::frames::qpc();
    let _order = on.then(crate::layouts::layout_order);
    if on {
        layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(t_lo));
    }
    let mut batch: Vec<*mut c_void> = begin.into_iter().collect();
    // Buffers the batch's lists left in a read state (states.rs): a list that needs one in COMMON
    // starts a new batch.
    let mut left: Vec<usize> = Vec::new();
    // Texture layouts (layouts.rs): a fix-up list before a list whose first barriers expect a
    // texture elsewhere than the lists submitted before it left it.
    let (ty, done) = if on { (unsafe { queue.GetDesc() }.Type, crate::pre_queue(q).fence.get().map(|f| (f, crate::pre_queue(q).signalled.load(Relaxed) + 1))) } else { (D3D12_COMMAND_LIST_TYPE(0), None) };
    let flush = |batch: &mut Vec<*mut c_void>, left: &mut Vec<usize>, layout_ticks: &mut u64, exec_ticks: &mut u64, is_final: bool| {
        if run && !batch.is_empty() {
            let (ex, lay) = unsafe { execute(q, queue, batch, is_final) };
            *exec_ticks = exec_ticks.saturating_add(ex);
            *layout_ticks = layout_ticks.saturating_add(lay);
        }
        batch.clear();
        left.clear();
    };
    for p in parts {
        if !p.waits.is_empty() {
            if let WaitAction::FlushAndWait(pending) = prepare_part_waits(q as usize, &p.waits, run, !batch.is_empty()) {
                flush(&mut batch, &mut left, &mut layout_ticks, &mut exec_ticks, false);
                for w in &pending {
                    issue_wait(q, queue, w);
                }
            }
        }
        if carry && !crate::states::joins(p.list, &mut left) {
            if run && !batch.is_empty() {
                let (ex, lay) = unsafe { execute(q, queue, &batch, false) };
                exec_ticks = exec_ticks.saturating_add(ex);
                layout_ticks = layout_ticks.saturating_add(lay);
            }
            batch.clear();
        }
        let fix = if let Some(d) = done.filter(|_| run) {
            let tf0 = host::frames::qpc();
            let f = crate::layouts::fixup(queue, ty, p.list, d);
            layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(tf0));
            f
        } else {
            None
        };
        if let Some(mut f) = fix {
            if let Some(work) = f.across.take() {
                // Moves or aliasing re-inits this queue's type cannot make, on gfx's direct queue:
                // flush earlier lists in the batch first so `layouts::executed` stamps them into
                // `STAMPS` before `run_across` queries cross-queue waits!
                if !batch.is_empty() {
                    let (ex, lay) = unsafe { execute(q, queue, &batch, false) };
                    exec_ticks = exec_ticks.saturating_add(ex);
                    layout_ticks = layout_ticks.saturating_add(lay);
                    batch.clear();
                }
                if let Some((fence, value)) = crate::layouts::run_across(work) {
                    if let Err(e) = unsafe { queue.Wait(&fence, value) } {
                        host::log!("gfx: a wait for layout moves failed: {e}");
                    }
                    let tw0 = host::frames::qpc();
                    crate::layouts::waited(queue, &fence, value);
                    layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(tw0));
                }
            }
            if !f.wait_fences.is_empty() {
                if !batch.is_empty() {
                    let (ex, lay) = unsafe { execute(q, queue, &batch, false) };
                    exec_ticks = exec_ticks.saturating_add(ex);
                    layout_ticks = layout_ticks.saturating_add(lay);
                    batch.clear();
                }
                for (wf, wv) in f.wait_fences.drain(..) {
                    crate::depth_alias::CROSS_QUEUE_WAITS.hit();
                    if let Err(e) = unsafe { queue.Wait(&wf, wv) } {
                        host::log!("gfx: a cross-queue alias wait failed: {e}");
                    }
                    let tw0 = host::frames::qpc();
                    crate::layouts::waited(queue, &wf, wv);
                    layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(tw0));
                }
            }
            let tj0 = host::frames::qpc();
            batch.extend(f.joins(queue));
            layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(tj0));
        }
        batch.push(p.list);
        if !p.writes.is_empty() {
            flush(&mut batch, &mut left, &mut layout_ticks, &mut exec_ticks, false);
            for &(at, value) in &p.writes {
                signal_cell(q, queue, at, value);
            }
        }
    }
    batch.extend(end);
    flush(&mut batch, &mut left, &mut layout_ticks, &mut exec_ticks, true);
    (layout_ticks, exec_ticks)
}

/// Every real ExecuteCommandLists of a game submission: one call per run of PC lists between two
/// waits or writes. Lane S's state check before ExecuteCommandLists and lane I2's card instrument
/// at submit go here (the instrument at done: `ran`).
/// Returns `(exec_ticks, layout_executed_ticks)` in QPC ticks.
unsafe fn execute(q: *mut c_void, queue: &ID3D12CommandQueue, lists: &[*mut c_void], is_final: bool) -> (u64, u64) {
    if host::is_closing() {
        return (0, 0);
    }
    let _part = crate::part(206, "part the driver's execute");
    if serial_submits() {
        let t0 = host::frames::qpc();
        unsafe { execute_alone(queue, lists) };
        return (host::frames::qpc().saturating_sub(t0), 0);
    }
    let te0 = host::frames::qpc();
    unsafe { (Interface::vtable(queue).ExecuteCommandLists)(queue.as_raw(), lists.len() as u32, lists.as_ptr()) };
    let te1 = host::frames::qpc();
    let reused = if is_final {
        let pq = crate::pre_queue(q);
        pq.fence.get().map(|f| (f, pq.signalled.load(Relaxed) + 1))
    } else {
        None
    };
    crate::layouts::executed(queue, reused);
    let te2 = host::frames::qpc();
    crate::rangewatch::executed(queue, crate::pre_queue(q).signalled.load(Relaxed) + 1, lists); // lane I2 (diag)
    (te1.saturating_sub(te0), te2.saturating_sub(te1))
}

/// DIAGNOSTIC ONLY, `VICTORY_SERIAL_SUBMITS=1`: one submission on the card at a time, over every
/// queue: each ExecuteCommandLists is followed by a Signal of its own and held (one lock for all
/// queues) until the card has passed it. A hang that stays is one submission's own (the card's
/// record then names it alone); a hang that goes was two queues' work meeting on the card. A
/// submission that has not ended in 3 s is let go and counted (it may wait for a cell a later
/// submission writes); slow, never a default.
fn serial_submits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) && std::env::var("VICTORY_SERIAL_SUBMITS").as_deref() == Ok("1"))
}
static SERIAL: host::Counter = host::Counter::new("gfx: DIAGNOSTIC submissions run alone on the card (VICTORY_SERIAL_SUBMITS=1)");
static SERIAL_LET_GO: host::Counter = host::Counter::new("gfx: DIAGNOSTIC submissions run alone that had not ended in 3 s (let go: the next one overlaps them)");
unsafe fn execute_alone(queue: &ID3D12CommandQueue, lists: &[*mut c_void]) {
    struct F(ID3D12Fence, u64);
    unsafe impl Send for F {}
    static ONE: std::sync::Mutex<Option<F>> = std::sync::Mutex::new(None);
    let mut one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if one.is_none() {
        let mut dev: Option<ID3D12Device> = None;
        let _ = unsafe { queue.GetDevice(&mut dev) };
        *one = dev.and_then(|d| unsafe { d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()).map(|f| F(f, 0));
    }
    unsafe { (Interface::vtable(queue).ExecuteCommandLists)(queue.as_raw(), lists.len() as u32, lists.as_ptr()) };
    crate::layouts::executed(queue, None);
    let Some(f) = one.as_mut() else { return };
    f.1 += 1;
    if unsafe { queue.Signal(&f.0, f.1) }.is_err() {
        return;
    }
    SERIAL.hit();
    let t = std::time::Instant::now();
    // (a removed device completes every fence at all ones)
    while unsafe { f.0.GetCompletedValue() } < f.1 {
        if t.elapsed().as_secs() >= 3 {
            SERIAL_LET_GO.hit();
            break;
        }
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
}

struct PendingWait {
    at: usize,
    value: u64,
    fence: ID3D12Fence,
    gpu: bool,
    self_wait_eligible: bool,
}

enum WaitAction {
    KeepBatch,
    FlushAndWait(Vec<PendingWait>),
}

/// Check every wait in `waits` against its cell BEFORE splitting the current command-list batch
/// (WS4.1a). Already-satisfied waits (`done >= value || bytes(at) >= value`) bump `PASSED` once
/// and are omitted; only genuinely unsatisfied waits are returned.
fn filter_unsatisfied_waits(q: usize, waits: &[(usize, u64)]) -> Vec<PendingWait> {
    cpu_cells();
    let mut pending = Vec::new();
    for &(at, value) in waits {
        let item = with_cell(at, |c| {
            // Bytes that already compare true let the console's wait through, whoever wrote them.
            let done = unsafe { c.fence.GetCompletedValue() };
            if done >= value || bytes(at) >= value {
                return None;
            }
            let self_wait_eligible = c.self_wait_eligible(q, value);
            c.waits.retain(|&(_, v)| v > done);
            c.waits.push((q, value));
            Some(PendingWait {
                at,
                value,
                fence: c.fence.clone(),
                gpu: c.gpu,
                self_wait_eligible,
            })
        });
        match item {
            Some(Some(w)) => pending.push(w),
            _ => {
                PASSED.hit();
            }
        }
    }
    pending
}

/// Decide whether `waits` require flushing `batch` (WS4.1a). When every wait is already satisfied
/// and `run && batch_non_empty`, counts the avoided `ExecuteCommandLists` batch split.
fn prepare_part_waits(q: usize, waits: &[(usize, u64)], run: bool, batch_non_empty: bool) -> WaitAction {
    let pending = filter_unsatisfied_waits(q, waits);
    if pending.is_empty() {
        if run && batch_non_empty {
            WAITS_BATCH_SPLIT_SAVED.hit();
        }
        WaitAction::KeepBatch
    } else {
        WaitAction::FlushAndWait(pending)
    }
}

fn issue_wait(q: *mut c_void, queue: &ID3D12CommandQueue, w: &PendingWait) {
    if w.self_wait_eligible {
        SELF_WAIT_ELIGIBLE.hit();
    }
    QUEUE_WAITS.hit();
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if crate::first(&N, 32) {
        host::log!(
            "gfx: queue {} waits for cell {:#x} >= {} (reads {}; {})",
            crate::object_name(crate::real_of(q)),
            w.at,
            w.value,
            bytes(w.at),
            if w.gpu {
                "a list writes it"
            } else {
                "the processor writes it: it opens at its writer hook or the game's next submit or signal"
            }
        );
    }
    if let Err(e) = unsafe { queue.Wait(&w.fence, w.value) } {
        host::log!("gfx: a queue wait on the cell at {:#x} failed: {e}", w.at);
    }
    crate::layouts::waited(queue, &w.fence, w.value);
}

fn signal_cell(q: *mut c_void, queue: &ID3D12CommandQueue, at: usize, value: u64) {
    let fence = with_cell(at, |c| {
        c.gpu = true;
        if c.last.is_some_and(|(_, v)| value < v) {
            c.ever_lower = true;
            if LOWER.hit() <= 4 {
                host::log!("gfx: cell {at:#x} written {value} after {}", c.last.unwrap().1);
            }
        } else if unsafe { c.fence.GetCompletedValue() } > value {
            c.ever_lower = true;
        }
        c.last = Some((q as usize, value));
        c.fence.clone()
    });
    let Some(fence) = fence else { return };
    CELL_SIGNALS.hit();
    if let Err(e) = unsafe { queue.Signal(&fence, value) } {
        host::log!("gfx: a queue signal of the cell at {at:#x} failed: {e}");
    }
}

/// After the submission's own signal: each PC list's last run is that value.
pub(crate) fn ran(parts: &[Part], fence: &ID3D12Fence, value: u64) {
    let mut g = LAST_RUN.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    for p in parts {
        m.insert(p.list as usize, (fence.clone(), value));
    }
}

/// Fence slot 9 (SetEventOnCompletion): the game's event is set once the value is reached and
/// what the card wrote for the game's memory before it is there (`deliver_all`).
// ponytail: a thread per call (the game does not call it, X-470; tests do); a shared waiter if it
// ever shows in a run.
pub(crate) fn set_event_after_delivery(fence: ID3D12Fence, value: u64, event: HANDLE) -> windows::core::Result<()> {
    if unsafe { fence.GetCompletedValue() } >= value {
        crate::deliver_all();
        return unsafe { SetEvent(event) };
    }
    let ours = unsafe { CreateEventW(None, false, false, None) }?;
    unsafe { fence.SetEventOnCompletion(value, ours) }?;
    let (ours, event) = (ours.0 as usize, event.0 as usize);
    std::thread::spawn(move || unsafe {
        WaitForSingleObject(HANDLE(ours as *mut c_void), u32::MAX);
        crate::deliver_all();
        let _ = SetEvent(HANDLE(event as *mut c_void));
        let _ = CloseHandle(HANDLE(ours as *mut c_void));
    });
    Ok(())
}

// --- The state a PC list after a cut needs again (`Keep`). ------------------------------------

#[derive(Clone)]
enum Args {
    U(u32),
    Ptr(usize),
    Viewports(Vec<D3D12_VIEWPORT>),
    Rects(Vec<RECT>),
    Blend(Option<[f32; 4]>),
    Heaps(Vec<usize>),
    Root(u32, u64),
    Const(u32, u32, u32),
    Consts(u32, Vec<u32>, u32),
    Index(Option<D3D12_INDEX_BUFFER_VIEW>),
    Vertex(u32, Option<Vec<D3D12_VERTEX_BUFFER_VIEW>>, u32),
    Targets(Vec<D3D12_CPU_DESCRIPTOR_HANDLE>, BOOL, Option<D3D12_CPU_DESCRIPTOR_HANDLE>),
    Bounds(f32, f32),
    Rate(i32, Option<[i32; 2]>),
}

/// The game's state calls since the recording began, the last per (slot, key), in their order.
#[derive(Default)]
struct Keep {
    calls: Vec<(usize, u64, Args)>,
    compute_root: usize,
    graphics_root: usize,
}

/// The list slots whose calls put state on the PC list.
const KEPT: [usize; 26] = [20, 21, 22, 23, 24, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 70, 126, 127];
const COMPUTE_ARGS: [usize; 6] = [35, 37, 39, 41, 43, 45];
const GRAPHICS_ARGS: [usize; 6] = [36, 38, 40, 42, 44, 46];

/// The list table's own entries under ours (`keep_table`).
static ORIG: [AtomicUsize; 256] = [const { AtomicUsize::new(0) }; 256];

/// The list table: the kept slots and the query brackets go through ours first.
pub(crate) fn keep_table(t: &mut [usize]) {
    let ours: [(usize, usize); 28] = [
        (20, k20 as *const () as usize), (21, k21 as *const () as usize), (22, k22 as *const () as usize), (23, k23 as *const () as usize),
        (24, k24 as *const () as usize), (32, k32 as *const () as usize), (33, k33 as *const () as usize), (34, k34 as *const () as usize),
        (35, k_root::<35> as *const () as usize), (36, k_root::<36> as *const () as usize), (37, k_const::<37> as *const () as usize), (38, k_const::<38> as *const () as usize),
        (39, k_consts::<39> as *const () as usize), (40, k_consts::<40> as *const () as usize), (41, k_root::<41> as *const () as usize), (42, k_root::<42> as *const () as usize),
        (43, k_root::<43> as *const () as usize), (44, k_root::<44> as *const () as usize), (45, k_root::<45> as *const () as usize), (46, k_root::<46> as *const () as usize),
        (47, k47 as *const () as usize), (48, k48 as *const () as usize), (50, k50 as *const () as usize), (70, k70 as *const () as usize),
        (126, k126 as *const () as usize), (127, k127 as *const () as usize), (28, k28 as *const () as usize), (29, k29 as *const () as usize),
    ];
    debug_assert!(KEPT.iter().all(|k| ours.iter().any(|o| o.0 == *k)));
    for (s, f) in ours {
        ORIG[s].store(t[s], Relaxed);
        t[s] = f;
    }
}

/// The fence value of the cell at `at` (tests).
#[cfg(test)]
pub(crate) fn cell_done(at: usize) -> Option<u64> {
    CELLS.lock().unwrap().as_ref()?.get(&at).map(|c| unsafe { c.fence.GetCompletedValue() })
}

/// The entry under ours at a list slot (0: none of ours there).
#[cfg(test)]
pub(crate) fn under(slot: usize) -> usize {
    ORIG[slot].load(Relaxed)
}

fn orig<F: Copy>(slot: usize) -> F {
    let f = ORIG[slot].load(Relaxed);
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    unsafe { std::mem::transmute_copy(&f) }
}

/// A state call kept: the last per (slot, key); a root signature that changes drops the
/// arguments bound under the old one (Direct3D's rule).
fn keep(l: *mut c_void, slot: usize, key: u64, a: Args) {
    let mut s = crate::pre_list(l).sched.lock().unwrap();
    let k = &mut s.keep;
    match (slot, &a) {
        // The same root signature again keeps its place, ahead of its arguments.
        (33, Args::Ptr(p)) if k.compute_root == *p && *p != 0 => return,
        (34, Args::Ptr(p)) if k.graphics_root == *p && *p != 0 => return,
        (33, Args::Ptr(p)) => {
            k.compute_root = *p;
            k.calls.retain(|c| !COMPUTE_ARGS.contains(&c.0));
        }
        (34, Args::Ptr(p)) => {
            k.graphics_root = *p;
            k.calls.retain(|c| !GRAPHICS_ARGS.contains(&c.0));
        }
        _ => {}
    }
    k.calls.retain(|c| (c.0, c.1) != (slot, key));
    k.calls.push((slot, key, a));
}

type P = *mut c_void;

/// Root signatures and arguments are the PC list's own state only outside engine runs; in engine
/// runs they are the list's `Pre` state, bound at each draw (engine.rs), and need no keeping.
fn roots_kept() -> bool {
    !crate::engine::on()
}

unsafe fn replay(l: P, slot: usize, a: &Args) {
    unsafe {
        match (slot, a) {
            (20, Args::U(t)) => orig::<unsafe extern "system" fn(P, i32)>(20)(l, *t as i32),
            (21, Args::Viewports(v)) => orig::<unsafe extern "system" fn(P, u32, *const D3D12_VIEWPORT)>(21)(l, v.len() as u32, v.as_ptr()),
            (22, Args::Rects(v)) => orig::<unsafe extern "system" fn(P, u32, *const RECT)>(22)(l, v.len() as u32, v.as_ptr()),
            (23, Args::Blend(f)) => orig::<unsafe extern "system" fn(P, *const [f32; 4])>(23)(l, f.as_ref().map_or(std::ptr::null(), |f| f as *const _)),
            (24, Args::U(s)) => orig::<unsafe extern "system" fn(P, u32)>(24)(l, *s),
            (32, Args::Heaps(h)) => orig::<unsafe extern "system" fn(P, u32, *const usize)>(32)(l, h.len() as u32, h.as_ptr()),
            (33 | 34 | 127, Args::Ptr(p)) => orig::<unsafe extern "system" fn(P, P)>(slot)(l, *p as P),
            (35 | 36 | 41..=46, Args::Root(i, h)) => orig::<unsafe extern "system" fn(P, u32, u64)>(slot)(l, *i, *h),
            (37 | 38, Args::Const(i, v, o)) => orig::<unsafe extern "system" fn(P, u32, u32, u32)>(slot)(l, *i, *v, *o),
            (39 | 40, Args::Consts(i, v, o)) => orig::<unsafe extern "system" fn(P, u32, u32, *const u32, u32)>(slot)(l, *i, v.len() as u32, v.as_ptr(), *o),
            (47, Args::Index(v)) => orig::<unsafe extern "system" fn(P, *const D3D12_INDEX_BUFFER_VIEW)>(47)(l, v.as_ref().map_or(std::ptr::null(), |v| v as *const _)),
            (48, Args::Vertex(start, v, n)) => orig::<unsafe extern "system" fn(P, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)>(48)(l, *start, *n, v.as_ref().map_or(std::ptr::null(), |v| v.as_ptr())),
            (50, Args::Targets(rts, single, ds)) => orig::<unsafe extern "system" fn(P, u32, *const D3D12_CPU_DESCRIPTOR_HANDLE, BOOL, *const D3D12_CPU_DESCRIPTOR_HANDLE)>(50)(
                l,
                rts.len() as u32,
                if rts.is_empty() { std::ptr::null() } else { rts.as_ptr() },
                *single,
                ds.as_ref().map_or(std::ptr::null(), |d| d as *const _),
            ),
            (70, Args::Bounds(a, b)) => orig::<unsafe extern "system" fn(P, f32, f32)>(70)(l, *a, *b),
            (126, Args::Rate(r, c)) => orig::<unsafe extern "system" fn(P, i32, *const [i32; 2])>(126)(l, *r, c.as_ref().map_or(std::ptr::null(), |c| c as *const _)),
            _ => unreachable!("gfx: a kept call of slot {slot} in another form"),
        }
    }
}

unsafe fn slice<T: Copy>(p: *const T, n: u32) -> Vec<T> {
    if p.is_null() || n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec() }
}

unsafe extern "system" fn k20(l: P, t: i32) {
    keep(l, 20, 0, Args::U(t as u32));
    unsafe { orig::<unsafe extern "system" fn(P, i32)>(20)(l, t) }
}
unsafe extern "system" fn k21(l: P, n: u32, v: *const D3D12_VIEWPORT) {
    keep(l, 21, 0, Args::Viewports(unsafe { slice(v, n) }));
    unsafe { orig::<unsafe extern "system" fn(P, u32, *const D3D12_VIEWPORT)>(21)(l, n, v) }
}
unsafe extern "system" fn k22(l: P, n: u32, v: *const RECT) {
    keep(l, 22, 0, Args::Rects(unsafe { slice(v, n) }));
    unsafe { orig::<unsafe extern "system" fn(P, u32, *const RECT)>(22)(l, n, v) }
}
unsafe extern "system" fn k23(l: P, f: *const [f32; 4]) {
    keep(l, 23, 0, Args::Blend((!f.is_null()).then(|| unsafe { *f })));
    unsafe { orig::<unsafe extern "system" fn(P, *const [f32; 4])>(23)(l, f) }
}
unsafe extern "system" fn k24(l: P, s: u32) {
    keep(l, 24, 0, Args::U(s));
    unsafe { orig::<unsafe extern "system" fn(P, u32)>(24)(l, s) }
}
unsafe extern "system" fn k32(l: P, n: u32, h: *const usize) {
    keep(l, 32, 0, Args::Heaps(unsafe { slice(h, n) }));
    unsafe { orig::<unsafe extern "system" fn(P, u32, *const usize)>(32)(l, n, h) }
}
unsafe extern "system" fn k33(l: P, s: P) {
    roots_kept().then(|| keep(l, 33, 0, Args::Ptr(s as usize)));
    unsafe { orig::<unsafe extern "system" fn(P, P)>(33)(l, s) }
}
unsafe extern "system" fn k34(l: P, s: P) {
    roots_kept().then(|| keep(l, 34, 0, Args::Ptr(s as usize)));
    unsafe { orig::<unsafe extern "system" fn(P, P)>(34)(l, s) }
}
unsafe extern "system" fn k_root<const S: usize>(l: P, i: u32, h: u64) {
    roots_kept().then(|| keep(l, S, i as u64, Args::Root(i, h)));
    unsafe { orig::<unsafe extern "system" fn(P, u32, u64)>(S)(l, i, h) }
}
unsafe extern "system" fn k_const<const S: usize>(l: P, i: u32, v: u32, o: u32) {
    roots_kept().then(|| keep(l, S, i as u64 | (o as u64) << 32, Args::Const(i, v, o)));
    unsafe { orig::<unsafe extern "system" fn(P, u32, u32, u32)>(S)(l, i, v, o) }
}
unsafe extern "system" fn k_consts<const S: usize>(l: P, i: u32, n: u32, src: *const u32, o: u32) {
    roots_kept().then(|| keep(l, S, i as u64 | (o as u64) << 16 | (n as u64) << 40, Args::Consts(i, unsafe { slice(src, n) }, o)));
    unsafe { orig::<unsafe extern "system" fn(P, u32, u32, *const u32, u32)>(S)(l, i, n, src, o) }
}
unsafe extern "system" fn k47(l: P, v: *const D3D12_INDEX_BUFFER_VIEW) {
    keep(l, 47, 0, Args::Index((!v.is_null()).then(|| unsafe { *v })));
    unsafe { orig::<unsafe extern "system" fn(P, *const D3D12_INDEX_BUFFER_VIEW)>(47)(l, v) }
}
unsafe extern "system" fn k48(l: P, start: u32, n: u32, v: *const D3D12_VERTEX_BUFFER_VIEW) {
    keep(l, 48, start as u64 | (n as u64) << 32, Args::Vertex(start, (!v.is_null()).then(|| unsafe { slice(v, n) }), n));
    unsafe { orig::<unsafe extern "system" fn(P, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)>(48)(l, start, n, v) }
}
unsafe extern "system" fn k50(l: P, n: u32, rts: *const D3D12_CPU_DESCRIPTOR_HANDLE, single: BOOL, ds: *const D3D12_CPU_DESCRIPTOR_HANDLE) {
    // One range (`single`): the game passes the first handle only.
    let count = if single.as_bool() { n.min(1) } else { n };
    let mut kept = unsafe { slice(rts, count) };
    if single.as_bool() && !kept.is_empty() {
        kept.resize(n as usize, kept[0]);
    }
    keep(l, 50, 0, Args::Targets(kept, single, (!ds.is_null()).then(|| unsafe { *ds })));
    unsafe { orig::<unsafe extern "system" fn(P, u32, *const D3D12_CPU_DESCRIPTOR_HANDLE, BOOL, *const D3D12_CPU_DESCRIPTOR_HANDLE)>(50)(l, n, rts, single, ds) }
}
unsafe extern "system" fn k70(l: P, a: f32, b: f32) {
    keep(l, 70, 0, Args::Bounds(a, b));
    unsafe { orig::<unsafe extern "system" fn(P, f32, f32)>(70)(l, a, b) }
}
unsafe extern "system" fn k126(l: P, r: i32, c: *const [i32; 2]) {
    keep(l, 126, 0, Args::Rate(r, (!c.is_null()).then(|| unsafe { *c })));
    unsafe { orig::<unsafe extern "system" fn(P, i32, *const [i32; 2])>(126)(l, r, c) }
}
unsafe extern "system" fn k127(l: P, image: P) {
    keep(l, 127, 0, Args::Ptr(image as usize));
    unsafe { orig::<unsafe extern "system" fn(P, P)>(127)(l, image) }
}

/// Queries that bracket draws (occlusion, pipeline statistics, stream output): a cut inside one
/// is refused (a query begins and ends on one PC list). Timestamps have no begin.
fn brackets(ty: i32) -> bool {
    ty != D3D12_QUERY_TYPE_TIMESTAMP.0
}
unsafe extern "system" fn k28(l: P, heap: P, ty: i32, i: u32) {
    before_work(l);
    if brackets(ty) {
        crate::pre_list(l).sched.lock().unwrap().open_queries += 1;
    }
    unsafe { orig::<unsafe extern "system" fn(P, P, i32, u32)>(28)(l, heap, ty, i) }
}
unsafe extern "system" fn k29(l: P, heap: P, ty: i32, i: u32) {
    before_work(l);
    if brackets(ty) {
        let mut s = crate::pre_list(l).sched.lock().unwrap();
        s.open_queries = (s.open_queries - 1).max(0);
    }
    unsafe { orig::<unsafe extern "system" fn(P, P, i32, u32)>(29)(l, heap, ty, i) }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use windows::core::{GUID, HRESULT};

    struct CellGuard(Vec<usize>);
    impl Drop for CellGuard {
        fn drop(&mut self) {
            if let Ok(mut g) = CELLS.lock() {
                if let Some(m) = g.as_mut() {
                    for &at in &self.0 {
                        m.remove(&at);
                    }
                }
            }
        }
    }

    fn ensure_warp_device() -> ID3D12Device {
        if let Some(d) = crate::device() {
            return d;
        }
        crate::use_warp();
        let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe {
            std::mem::transmute(
                crate::exports()
                    .iter()
                    .find(|e| e.name == "D3D12ConfigureVirtualMemoryX")
                    .unwrap()
                    .addr,
            )
        };
        assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
        crate::device().expect("WARP device initialized")
    }

    unsafe fn vtable_slot(obj: P, s: usize) -> usize {
        unsafe { *(*(obj as *const *const usize)).add(s) }
    }

    fn make_game_device_and_queues() -> (P, P, P) {
        crate::use_warp();
        let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe {
            std::mem::transmute(
                crate::exports()
                    .iter()
                    .find(|e| e.name == "D3D12XboxCreateDevice")
                    .unwrap()
                    .addr,
            )
        };
        let params = [0u8; 0x40];
        let no_iid = GUID::zeroed();
        let mut dev: P = std::ptr::null_mut();
        assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &no_iid, &mut dev) }.is_ok());
        let create_queue = |d: P| -> P {
            let mut q: P = std::ptr::null_mut();
            let f: unsafe extern "system" fn(P, *const [u32; 4], *const GUID, *mut P) -> HRESULT =
                unsafe { std::mem::transmute(vtable_slot(d, 8)) };
            assert!(unsafe { f(d, &[0u32, 0, 0, 1], &no_iid, &mut q) }.is_ok());
            q
        };
        let q1 = create_queue(dev);
        let q2 = create_queue(dev);
        (dev, q1, q2)
    }

    fn release_obj(obj: P) {
        let f: unsafe extern "system" fn(P) -> u32 = unsafe { std::mem::transmute(vtable_slot(obj, 2)) };
        unsafe { f(obj) };
    }

    fn drain_queue(dev: &ID3D12Device, queue: &ID3D12CommandQueue) {
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        unsafe { queue.Signal(&f, 1) }.unwrap();
        unsafe { f.SetEventOnCompletion(1, ev) }.unwrap();
        assert_eq!(unsafe { WaitForSingleObject(ev, 10_000) }, WAIT_OBJECT_0);
        let _ = unsafe { CloseHandle(ev) };
    }

    #[test]
    fn ws4_1a_satisfied_waits_skip_batch_split_and_unsatisfied_flushes() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let dev = ensure_warp_device();
        let (dev_obj, q1_obj, q2_obj) = make_game_device_and_queues();
        let queue1 = unsafe { ID3D12CommandQueue::from_raw_borrowed(&(*(q1_obj as *const Obj)).real) }.unwrap().clone();

        // Keep Boxes alive longer than `_cells` so Drop removes them from `CELLS` before freeing.
        let cell_mem = Box::new(AtomicU64::new(5));
        let cell_fence = Box::new(AtomicU64::new(0));
        let cell_unsat = Box::new(AtomicU64::new(0));
        let a_mem = cell_mem.as_ptr() as usize;
        let a_fence = cell_fence.as_ptr() as usize;
        let a_unsat = cell_unsat.as_ptr() as usize;
        let _cells = CellGuard(vec![a_mem, a_fence, a_unsat]);

        // Advance `cell_fence`'s D3D12 fence to 10 while leaving its memory at 0.
        with_cell(a_fence, |c| unsafe { c.fence.Signal(10) }.unwrap()).unwrap();

        let saved0 = WAITS_BATCH_SPLIT_SAVED.get();
        let passed0 = PASSED.get();
        let qwaits0 = QUEUE_WAITS.get();

        // 1) All waits already satisfied (one via memory bytes >= value, one via fence done >= value):
        //    must keep the batch unsplit, emit 0 queue waits, and bump WAITS_BATCH_SPLIT_SAVED once.
        let action = prepare_part_waits(q1_obj as usize, &[(a_mem, 5), (a_fence, 7)], true, true);
        assert!(matches!(action, WaitAction::KeepBatch), "all-satisfied waits must keep batch");
        assert_eq!(WAITS_BATCH_SPLIT_SAVED.get(), saved0 + 1);
        assert_eq!(PASSED.get(), passed0 + 2);
        assert_eq!(QUEUE_WAITS.get(), qwaits0);

        // 2) Empty batch (`batch_non_empty == false`): still KeepBatch, must NOT bump split-saved counter.
        let action_empty = prepare_part_waits(q1_obj as usize, &[(a_mem, 5)], true, false);
        assert!(matches!(action_empty, WaitAction::KeepBatch));
        assert_eq!(WAITS_BATCH_SPLIT_SAVED.get(), saved0 + 1);
        assert_eq!(PASSED.get(), passed0 + 3);

        // 3) End-to-end `sched::run` with two closed PC lists where part 2 has already-satisfied waits:
        //    must NOT split batch and must emit 0 queue waits.
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l1: List = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        unsafe { l1.Close() }.unwrap();
        let l2: List = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        unsafe { l2.Close() }.unwrap();
        let parts_sat = [
            Part { waits: Vec::new(), list: l1.as_raw(), writes: Vec::new() },
            Part { waits: vec![(a_mem, 5), (a_fence, 7)], list: l2.as_raw(), writes: Vec::new() },
        ];
        unsafe { run(q1_obj, &parts_sat, None, None, true) };
        assert_eq!(WAITS_BATCH_SPLIT_SAVED.get(), saved0 + 2, "sched::run skips split when all waits satisfied");
        assert_eq!(PASSED.get(), passed0 + 5, "each satisfied wait counted once (no double count)");
        assert_eq!(QUEUE_WAITS.get(), qwaits0, "no queue.Wait emitted when all waits satisfied");
        drain_queue(&dev, &queue1);

        // 4) Negative control: one satisfied wait + one unsatisfied wait -> MUST flush batch and emit
        //    only the unsatisfied wait (no double count of the satisfied wait).
        let saved1 = WAITS_BATCH_SPLIT_SAVED.get();
        let passed1 = PASSED.get();
        let qwaits1 = QUEUE_WAITS.get();
        let action_mixed = prepare_part_waits(q1_obj as usize, &[(a_mem, 5), (a_unsat, 3)], true, true);
        let pending = match action_mixed {
            WaitAction::FlushAndWait(v) => v,
            WaitAction::KeepBatch => panic!("unsatisfied wait must request batch flush"),
        };
        assert_eq!(pending.len(), 1);
        assert_eq!((pending[0].at, pending[0].value), (a_unsat, 3));
        assert_eq!(WAITS_BATCH_SPLIT_SAVED.get(), saved1, "unsatisfied wait must not count as split saved");
        assert_eq!(PASSED.get(), passed1 + 1, "only the satisfied wait counted in PASSED");
        issue_wait(q1_obj, &queue1, &pending[0]);
        assert_eq!(QUEUE_WAITS.get(), qwaits1 + 1, "unsatisfied wait emitted one queue.Wait");

        // Unblock queue1 by signalling the unsatisfied cell's fence so drain completes cleanly.
        with_cell(a_unsat, |c| unsafe { c.fence.Signal(3) }.unwrap()).unwrap();
        drain_queue(&dev, &queue1);

        release_obj(q2_obj);
        release_obj(q1_obj);
        release_obj(dev_obj);
    }

    #[test]
    fn i3_4_1b_self_wait_eligibility_and_negative_controls() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let dev = ensure_warp_device();
        let (dev_obj, q1_obj, q2_obj) = make_game_device_and_queues();
        let queue1 = unsafe { ID3D12CommandQueue::from_raw_borrowed(&(*(q1_obj as *const Obj)).real) }.unwrap().clone();

        // Hold queue1 behind a blocker fence so GPU `signal_cell` calls stay in-flight (`done < value`)
        // while we inspect wait eligibility.
        let blocker: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        unsafe { queue1.Wait(&blocker, 1) }.unwrap();

        let cell_clean = Box::new(AtomicU64::new(0));
        let cell_lower = Box::new(AtomicU64::new(0));
        let cell_cpu = Box::new(AtomicU64::new(0));
        let a_clean = cell_clean.as_ptr() as usize;
        let a_lower = cell_lower.as_ptr() as usize;
        let a_cpu = cell_cpu.as_ptr() as usize;
        let _cells = CellGuard(vec![a_clean, a_lower, a_cpu]);

        // Positive control: q1 signals 10 (still in-flight because of `blocker`).
        signal_cell(q1_obj, &queue1, a_clean, 10);
        let elig0 = SELF_WAIT_ELIGIBLE.get();
        let qwaits0 = QUEUE_WAITS.get();

        // Same queue, value == 10 (<= last 10), never lower, never CPU -> eligible, still emits wait.
        let p_same = filter_unsatisfied_waits(q1_obj as usize, &[(a_clean, 10)]);
        assert_eq!(p_same.len(), 1);
        assert!(p_same[0].self_wait_eligible, "clean same-queue self wait must be eligible");
        issue_wait(q1_obj, &queue1, &p_same[0]);
        assert_eq!(SELF_WAIT_ELIGIBLE.get(), elig0 + 1);
        assert_eq!(QUEUE_WAITS.get(), qwaits0 + 1, "I3 counts only and still emits queue.Wait");

        // Negative control 1: different queue (q2) waiting on q1's write -> NOT eligible.
        let p_other_q = filter_unsatisfied_waits(q2_obj as usize, &[(a_clean, 10)]);
        assert_eq!(p_other_q.len(), 1);
        assert!(!p_other_q[0].self_wait_eligible, "cross-queue wait is not a self-wait");

        // Negative control 2: same queue waiting for value > last (11 > 10) -> NOT eligible.
        let p_higher = filter_unsatisfied_waits(q1_obj as usize, &[(a_clean, 11)]);
        assert_eq!(p_higher.len(), 1);
        assert!(!p_higher[0].self_wait_eligible, "wait above last signalled value is not eligible");

        // Negative control 3 (`ever_lower`): q1 writes 10, then 8 (lower!), then 12 -> NOT eligible.
        signal_cell(q1_obj, &queue1, a_lower, 10);
        signal_cell(q1_obj, &queue1, a_lower, 8);
        signal_cell(q1_obj, &queue1, a_lower, 12);
        let elig1 = SELF_WAIT_ELIGIBLE.get();
        let p_lower = filter_unsatisfied_waits(q1_obj as usize, &[(a_lower, 12)]);
        assert_eq!(p_lower.len(), 1);
        assert!(!p_lower[0].self_wait_eligible, "cell ever written lower must never be eligible");
        issue_wait(q1_obj, &queue1, &p_lower[0]);
        assert_eq!(SELF_WAIT_ELIGIBLE.get(), elig1, "ever_lower cell must not bump SELF_WAIT_ELIGIBLE");

        // Negative control 4 (`ever_cpu`): CPU signals cell via `cpu_cells`, then q1 writes 10 -> NOT eligible.
        with_cell(a_cpu, |_| {}).unwrap(); // creates cell with gpu=false, fence=0
        cell_cpu.store(2, Release);
        cpu_cells(); // signals fence to 2 and sets `ever_cpu = true`
        signal_cell(q1_obj, &queue1, a_cpu, 10);
        let elig2 = SELF_WAIT_ELIGIBLE.get();
        let p_cpu = filter_unsatisfied_waits(q1_obj as usize, &[(a_cpu, 10)]);
        assert_eq!(p_cpu.len(), 1);
        assert!(!p_cpu[0].self_wait_eligible, "CPU-signalled cell must never be eligible");
        issue_wait(q1_obj, &queue1, &p_cpu[0]);
        assert_eq!(SELF_WAIT_ELIGIBLE.get(), elig2, "ever_cpu cell must not bump SELF_WAIT_ELIGIBLE");

        // Release `blocker` so queue1 drains cleanly (note: p_clean waited for 10, which q1 already
        // signalled before the wait; p_lower waited for 12 after q1 signalled 12; p_cpu waited for
        // 10 after q1 signalled 10, so every wait on queue1 is satisfied once blocker releases!).
        unsafe { blocker.Signal(1) }.unwrap();
        drain_queue(&dev, &queue1);

        release_obj(q2_obj);
        release_obj(q1_obj);
        release_obj(dev_obj);
    }

    #[test]
    fn ws4_1a_plus_wait_satisfied_at_record_checks_tracked_fence_cpu_and_ever_lower() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let _dev = ensure_warp_device();

        // Unseen cells are NOT elided on first sight so `with_cell` can create & track them.
        let unseen = Box::new(AtomicU64::new(4));
        let a_unseen = unseen.as_ptr() as usize;
        assert!(!wait_satisfied_at_record(a_unseen, 4), "unseen cell must not elide before tracking");

        // Tracked GPU cell (`gpu = true`): satisfied only once its D3D12 fence completes >= value.
        let gpu_cell = Box::new(AtomicU64::new(100));
        let a_gpu = gpu_cell.as_ptr() as usize;
        let _cells = CellGuard(vec![a_gpu]);
        with_cell(a_gpu, |c| {
            c.gpu = true;
            unsafe { c.fence.Signal(9) }.unwrap();
        })
        .unwrap();
        assert!(wait_satisfied_at_record(a_gpu, 9), "completed GPU fence satisfies wait at record time");
        assert!(!wait_satisfied_at_record(a_gpu, 10), "GPU cell ignores raw memory when fence < value");

        // Tracked CPU cell (`gpu = false`): satisfied by memory >= value or fence >= value.
        let cpu_cell = Box::new(AtomicU64::new(0));
        let a_cpu = cpu_cell.as_ptr() as usize;
        let _cpu_guard = CellGuard(vec![a_cpu]);
        with_cell(a_cpu, |_| {}).unwrap();
        assert!(!wait_satisfied_at_record(a_cpu, 4));
        cpu_cell.store(4, Release);
        assert!(wait_satisfied_at_record(a_cpu, 4), "CPU-only cell satisfied when memory >= value");

        // Negative control: once `ever_lower` is set, never reported as elidable at record time.
        with_cell(a_gpu, |c| c.ever_lower = true).unwrap();
        assert!(!wait_satisfied_at_record(a_gpu, 1), "ever_lower cell is disqualified at record time");
    }
}
