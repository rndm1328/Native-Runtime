//! (lane I2) Diag: where a world frame's card time goes (`VICTORY_PASS_TIMES=1`, with the pass
//! records of passes.rs). `<run>.worldpasses.tsv` holds, for every present whose submissions ran
//! over 100 draws and dispatches, each interval of each of its lists on one timeline (every queue's timestamps
//! put on the processor's counter by the queue's own calibration at its submit), so a frame's
//! milliseconds are accounted to:
//! - `pass`: a game pipeline's run (from its first call to the next pipeline's);
//! - `gate`: from a cut (a memory wait or value write, sched.rs) to the next call: the card at the
//!   console's wait, with the cells it waited for and which queue writes each;
//! - `idle`: a queue with nothing of the game's on it, between two of its lists in the frame (or
//!   since the frame before's last); its `cells` name the game's own queue waits on its fences
//!   issued before the list after it (slot Wait, passed at the submit), and which queue signals each.
//!
//! Per present and queue, `sum:pass`, `sum:gate`, `sum:idle` and `sum:span` (first start to last
//! end), whose first three add to the fourth; and `frame:span` over all queues. A frame is written
//! once 16 presents have passed it (its submissions are read by then), at the run's end the rest:
//! nothing is held for the run.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;

/// A queue's timestamps on the processor's counter: its calibration at a submit.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Clock {
    gpu: u64,
    cpu: u64,
    /// Milliseconds a tick of the queue's timestamps.
    ms: f64,
}

impl Clock {
    pub(crate) fn of(q: &ID3D12CommandQueue, ms: f64) -> Option<Clock> {
        let (mut gpu, mut cpu) = (0u64, 0u64);
        unsafe { q.GetClockCalibration(&mut gpu, &mut cpu) }.ok()?;
        Some(Clock { gpu, cpu, ms })
    }
    /// A timestamp's moment in milliseconds on the processor's counter.
    fn at(&self, tick: u64) -> f64 {
        self.cpu as f64 * host::frames::ms_per_tick() + (tick as i128 - self.gpu as i128) as f64 * self.ms
    }
}

/// One list of a done submission as passes.rs read it.
pub(crate) struct ListTimes<'a> {
    pub(crate) name: &'a str,
    pub(crate) ticks: Vec<u64>,
    pub(crate) marks: &'a [crate::passes::Mark],
    /// Per mark index: what its gate waited for and wrote ("wait 0x.. >= v (written by ..)").
    pub(crate) gates: Vec<(usize, String)>,
}

struct Row {
    queue: Arc<str>,
    list: Arc<str>,
    mark: usize,
    kind: &'static str,
    pipeline: String,
    start: f64,
    ms: f64,
    draws: u32,
    dispatches: u32,
    groups: u64,
    cells: String,
}

#[derive(Default)]
struct Frame {
    /// Its draws and dispatches.
    draws: u64,
    rows: Vec<Row>,
    /// Each list's (queue, start, end, the game's queue waits before it).
    spans: Vec<(Arc<str>, f64, f64, String)>,
}

#[derive(Default)]
struct World {
    frames: BTreeMap<u64, Frame>,
    /// Per queue: the present and end of its last list in a frame given out.
    last: HashMap<Arc<str>, (u64, f64)>,
    names: HashMap<String, Arc<str>>,
}

static WORLD: Mutex<Option<World>> = Mutex::new(None);
/// Frames over this many draws are written.
const WORLD_DRAWS: u64 = 100;
/// Presents after which a frame's submissions are taken as read.
const SETTLED: u64 = 16;

impl World {
    fn name(&mut self, s: &str) -> Arc<str> {
        if let Some(a) = self.names.get(s) {
            return a.clone();
        }
        let a: Arc<str> = s.into();
        self.names.insert(s.to_string(), a.clone());
        a
    }

    /// The frames up to `upto` (all: None) as rows, taken out; those of `min_draws` or fewer give
    /// no rows (their lists' ends are still kept for the next frame's idle).
    fn take(&mut self, min_draws: u64, upto: Option<u64>, programs: &dyn Fn(u64) -> String) -> String {
        let keys: Vec<u64> = self.frames.keys().copied().filter(|&p| upto.is_none_or(|u| p <= u)).collect();
        let mut out = String::new();
        for p in keys {
            let mut f = self.frames.remove(&p).unwrap();
            f.spans.sort_by(|a, b| a.1.total_cmp(&b.1));
            // Idle: each queue's gaps between its lists, from the last list of the frame before.
            let mut idle: Vec<Row> = Vec::new();
            for (q, s, e, waits) in &f.spans {
                if let Some(&(lp, le)) = self.last.get(q) {
                    if lp + 1 >= p && *s > le {
                        idle.push(Row { queue: q.clone(), list: "".into(), mark: 0, kind: "idle", pipeline: "(idle)".into(), start: le, ms: s - le, draws: 0, dispatches: 0, groups: 0, cells: waits.clone() });
                    }
                }
                let end = self.last.get(q).map_or(*e, |&(_, le)| le.max(*e));
                self.last.insert(q.clone(), (p, end));
            }
            if f.draws <= min_draws {
                continue;
            }
            f.rows.extend(idle);
            let zero = f.rows.iter().map(|r| r.start).fold(f64::INFINITY, f64::min);
            f.rows.sort_by(|a, b| a.queue.cmp(&b.queue).then(a.start.total_cmp(&b.start)));
            let mut sums: BTreeMap<Arc<str>, ([f64; 3], f64, f64)> = BTreeMap::new();
            for r in &f.rows {
                let e = sums.entry(r.queue.clone()).or_insert(([0.0; 3], f64::INFINITY, f64::NEG_INFINITY));
                e.0[match r.kind { "pass" => 0, "gate" => 1, _ => 2 }] += r.ms;
                e.1 = e.1.min(r.start);
                e.2 = e.2.max(r.start + r.ms);
                let named = r.pipeline.parse::<u64>().map_or(String::new(), programs);
                let _ = writeln!(out, "{p}\t{}\t{}\t{}\t{}\t{}\t{named}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}", r.queue, r.list, r.mark, r.kind, r.pipeline, r.start - zero, r.ms, r.draws, r.dispatches, r.groups, r.cells);
            }
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for (q, (k, s, e)) in &sums {
                for (name, ms) in [("sum:pass", k[0]), ("sum:gate", k[1]), ("sum:idle", k[2]), ("sum:span", e - s)] {
                    let _ = writeln!(out, "{p}\t{q}\t\t\t{name}\t\t\t{:.3}\t{ms:.3}\t\t\t\t", s - zero);
                }
                lo = lo.min(*s);
                hi = hi.max(*e);
            }
            let _ = writeln!(out, "{p}\tall\t\t\tframe:span\t\t\t{:.3}\t{:.3}\t{}\t\t\t", lo - zero, hi - lo, f.draws);
        }
        out
    }
}

pub(crate) const HEADER: &str = "present\tqueue\tlist\tmark\tkind\tpipeline\tprograms\tstart_ms\tms\tdraws\tdispatches\tgroups\tcells\n";

/// A done submission of `present` on `queue`: its lists' intervals, and the game's queue waits
/// issued before it (`waits`). `quiet`: try-lock only.
pub(crate) fn add(present: u64, queue: &str, clock: Clock, lists: Vec<ListTimes>, waits: &[String], quiet: bool) {
    let mut g = if quiet {
        match WORLD.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        }
    } else {
        WORLD.lock().unwrap()
    };
    let w = g.get_or_insert_with(Default::default);
    let q = w.name(queue);
    let mut before = waits.join("; ");
    for l in lists {
        if l.ticks.len() < 2 {
            continue;
        }
        let name = w.name(l.name);
        let f = w.frames.entry(present).or_default();
        f.spans.push((q.clone(), clock.at(l.ticks[0]), clock.at(*l.ticks.last().unwrap()), std::mem::take(&mut before)));
        for (k, (t, m)) in l.ticks.windows(2).zip(l.marks).enumerate() {
            f.draws += (m.draws + m.dispatches) as u64;
            let gate = m.pipeline == crate::passes::GATE;
            let cells = if gate { l.gates.iter().filter(|g| g.0 == k).map(|g| g.1.as_str()).collect::<Vec<_>>().join("; ") } else { String::new() };
            f.rows.push(Row {
                queue: q.clone(),
                list: name.clone(),
                mark: k,
                kind: if gate { "gate" } else { "pass" },
                pipeline: crate::passes::shown(m.pipeline),
                start: clock.at(t[0]),
                ms: t[1].saturating_sub(t[0]) as f64 * clock.ms,
                draws: m.draws,
                dispatches: m.dispatches,
                groups: m.groups,
                cells,
            });
        }
    }
    // Frames settled by now go to the file.
    let now = present_now();
    if let Some(upto) = now.checked_sub(SETTLED) {
        if w.frames.keys().next().is_some_and(|&p| p <= upto) {
            let text = w.take(WORLD_DRAWS, Some(upto), &programs);
            drop(g);
            append(&text);
        }
    }
}

fn programs(p: u64) -> String {
    crate::passes::programs_of(p)
}

/// The present the game is on (tests: their own).
pub(crate) fn present_now() -> u64 {
    #[cfg(test)]
    if let Some(p) = TEST_PRESENT.get() {
        return p;
    }
    host::meter::presents()
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_PRESENT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Fence (real) -> the queue (real) that last signalled it (`VICTORY_PASS_TIMES` only).
static SIGNALLERS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// The game signals `fence` on `queue` (slot 16; both real).
pub(crate) fn signalled(fence: *mut std::ffi::c_void, queue: *mut std::ffi::c_void) {
    if crate::passes::times_on() {
        SIGNALLERS.lock().unwrap().get_or_insert_with(Default::default).insert(fence as usize, queue as usize);
    }
}

/// A game queue wait at a submit, as its idle row names it.
pub(crate) fn wait_label(fence: *mut std::ffi::c_void, value: u64) -> String {
    let by = SIGNALLERS.lock().unwrap().as_ref().and_then(|m| m.get(&(fence as usize)).copied());
    let by = by.map_or("no queue yet (the processor, or a signal to come)".to_string(), |q| format!("queue {}", crate::object_name(q as *mut std::ffi::c_void)));
    format!("the game's wait: fence {} >= {value} (signalled by {by})", crate::object_name(fence))
}

fn append(text: &str) {
    if text.is_empty() {
        return;
    }
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let mut path = host::paths::logs_dir().join(run);
    path.as_mut_os_string().push(".worldpasses.tsv");
    use std::io::Write;
    // The process's first write makes the file anew (a file of the same run name before is gone).
    static MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let first = !MADE.swap(true, std::sync::atomic::Ordering::AcqRel);
    let file = if first { std::fs::File::create(&path) } else { std::fs::OpenOptions::new().append(true).open(&path) };
    if let Ok(mut f) = file {
        if first {
            let _ = f.write_all(HEADER.as_bytes());
        }
        let _ = f.write_all(text.as_bytes());
    }
}

/// The run's end: every frame left.
pub(crate) fn write() {
    let text = match WORLD.try_lock() {
        Ok(mut g) => g.as_mut().map(|w| w.take(WORLD_DRAWS, None, &programs)).unwrap_or_default(),
        Err(_) => return,
    };
    append(&text);
}

/// Tests: every frame now as rows, frames of over `min_draws` draws.
#[cfg(test)]
pub(crate) fn take_all(min_draws: u64) -> String {
    WORLD.lock().unwrap().as_mut().map(|w| w.take(min_draws, None, &programs)).unwrap_or_default()
}
