//! Pipelines made on workers: the game's pipeline calls are answered at once with their object
//! (as the console's are, from its cached descriptions), and the host pipeline is made behind
//! them, from the library when it holds it. A draw or dispatch whose pipeline is still being
//! made waits for it, and makes it itself when no worker has started it. `VICTORY_PIPELINES_SYNC=1`: made inside the game's call, as before (for proofs).
//!
//! As the console makes them (the reference: 58 graphics, 122 compute and 83 mesh pipelines by
//! the first world frame, each at its first bind): a description is recorded (`park`) and made
//! only when a list first binds it (`urge`, to the front); only what an earlier run bound is made
//! ahead (`push`). A recorded one the game releases unbound is never made (`forget`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex, OnceLock};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPELINES_SYNC").as_deref() != Ok("1"))
}

pub(crate) fn sibling_warm_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PSO_SIBLING_WARM").as_deref() != Ok("0"))
}

fn sibling_concurrency() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PSO_SIBLING_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(2, |n| n.clamp(1, 8))
    })
}

fn sibling_total_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_PSO_SIBLING_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024)
    })
}

const SIBLING_PER_COMBO_CAP: usize = 4;

type Work = Box<dyn FnOnce() + Send>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum JobClass {
    Urgent,
    Order,
    Background,
    Sibling,
}

#[derive(Default)]
struct Queue {
    jobs: HashMap<usize, Work>,
    order: VecDeque<usize>,
    urgent: VecDeque<usize>,
    /// Low-priority background work (e.g. speculative fade forms for `bound_before` pipelines),
    /// drained only after both `urgent` and `order` queues are empty so it never delays primary PSOs.
    background: VecDeque<usize>,
    /// Speculative exact-shader-combo state siblings, drained only when `urgent`, `order`, and
    /// `background` are all empty and bounded to `sibling_concurrency()` workers.
    sibling: VecDeque<usize>,
    /// Parked ids indexed by exact shader-stage combo hash (`combo != 0`).
    by_combo: HashMap<u64, Vec<usize>>,
    /// Reverse index for bounded cleanup on `forget` / `take` / pop.
    id_combo: HashMap<usize, u64>,
    /// Number of background workers currently running a speculative sibling job.
    sibling_active: usize,
    /// Total speculative sibling jobs promoted this run.
    siblings_promoted: usize,
    /// Number of urgent or background workers currently executing a job.
    active_workers: usize,
    /// Whether `engine::trim_idle_dxil_cache()` has already run since the last worker job.
    idle_trimmed: bool,
}

impl Queue {
    fn remove_combo_id(&mut self, id: usize) {
        if let Some(combo) = self.id_combo.remove(&id) {
            if let Some(ids) = self.by_combo.get_mut(&combo) {
                if let Some(pos) = ids.iter().position(|&x| x == id) {
                    ids.swap_remove(pos);
                }
                if ids.is_empty() {
                    self.by_combo.remove(&combo);
                }
            }
        }
    }

    fn pop_urgent(&mut self) -> Option<(usize, Work)> {
        let pair = std::iter::from_fn(|| self.urgent.pop_front())
            .find_map(|id| self.jobs.remove(&id).map(|w| (id, w)))?;
        self.remove_combo_id(pair.0);
        self.active_workers += 1;
        self.idle_trimmed = false;
        Some(pair)
    }

    fn pop_bg(&mut self, sib_max: usize) -> Option<(usize, Work, JobClass)> {
        if let Some((id, w)) = self.pop_urgent() {
            return Some((id, w, JobClass::Urgent));
        }
        if let Some((id, w)) = std::iter::from_fn(|| self.order.pop_front())
            .find_map(|id| self.jobs.remove(&id).map(|w| (id, w)))
        {
            self.remove_combo_id(id);
            self.active_workers += 1;
            self.idle_trimmed = false;
            return Some((id, w, JobClass::Order));
        }
        if let Some((id, w)) = std::iter::from_fn(|| self.background.pop_front())
            .find_map(|id| self.jobs.remove(&id).map(|w| (id, w)))
        {
            self.remove_combo_id(id);
            self.active_workers += 1;
            self.idle_trimmed = false;
            return Some((id, w, JobClass::Background));
        }
        if self.sibling_active < sib_max {
            if let Some((id, w)) = std::iter::from_fn(|| self.sibling.pop_front())
                .find_map(|id| self.jobs.remove(&id).map(|w| (id, w)))
            {
                self.remove_combo_id(id);
                self.sibling_active += 1;
                self.active_workers += 1;
                self.idle_trimmed = false;
                return Some((id, w, JobClass::Sibling));
            }
        }
        None
    }

    fn promote_combo_siblings(&mut self, combo: u64, per_combo_cap: usize, total_cap: usize) -> usize {
        if combo == 0 || self.siblings_promoted >= total_cap {
            return 0;
        }
        let Some(ids) = self.by_combo.remove(&combo) else {
            return 0;
        };
        let mut added = 0usize;
        for id in ids {
            self.id_combo.remove(&id);
            if added >= per_combo_cap || self.siblings_promoted >= total_cap {
                continue;
            }
            if !self.jobs.contains_key(&id) || self.urgent.contains(&id) || self.order.contains(&id) || self.background.contains(&id) {
                continue;
            }
            self.sibling.push_back(id);
            self.siblings_promoted += 1;
            added += 1;
        }
        added
    }
}

static Q: Mutex<Option<Queue>> = Mutex::new(None);
/// Dedicated wakeup for urgent-only workers (never blocked by `order` / `background` / `sibling`).
static URGENT_READY: Condvar = Condvar::new();
/// Wakeup for background workers (`urgent`, `order`, `background`, then bounded `sibling`).
static BG_READY: Condvar = Condvar::new();

static QUEUED: host::Counter = host::Counter::new("gfx: pipelines made on workers (the game's call answered at once)");
static URGED: host::Counter = host::Counter::new("gfx: pipelines a bind or draw moved to the front of the workers' queue");
static PARKED: host::Counter = host::Counter::new("gfx: pipeline descriptions recorded (made at their first bind)");
pub(crate) static FORGOTTEN: host::Counter = host::Counter::new("gfx: pipeline descriptions the game released before any bind (never made)");
static SIBLINGS_PROMOTED: host::Counter = host::Counter::new("gfx: parked sibling pipelines queued in background (exact shader-stage match, VICTORY_PSO_SIBLING_WARM)");
static SIBLINGS_WARMED: host::Counter = host::Counter::new("gfx: parked sibling pipelines compiled in background (exact shader-stage match)");

fn start() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        // Dedicated urgent-only workers at NORMAL priority never pull `order`, `background`, or
        // `sibling` jobs, preventing head-of-line blocking when a draw waits on a cold PSO or its
        // parallel fade form.
        let urgent_n = (cpus / 4).clamp(2, 4);
        // Background workers at BELOW_NORMAL priority drain `urgent`, then `order` (`AHEAD`),
        // then `background` (boot fade forms), then capped exact-combo `sibling` pre-warms.
        let bg_n = (cpus / 2).max(2);
        for _ in 0..urgent_n {
            std::thread::spawn(urgent_worker);
        }
        for _ in 0..bg_n {
            std::thread::spawn(bg_worker);
        }
        host::log!("gfx: {bg_n} background + {urgent_n} urgent pipeline workers (sibling warm: {}, cap {}, conc {})", sibling_warm_on(), sibling_total_cap(), sibling_concurrency());
    });
}

/// Make `work` on a worker; `id` names it for `urge` (the game's pipeline object).
pub(crate) fn push(id: usize, work: Work) {
    start();
    QUEUED.hit();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    q.order.push_back(id);
    drop(g);
    BG_READY.notify_one();
}

/// Make `work` immediately on the urgent queue (wakes dedicated urgent workers + any idle
/// background workers), e.g. a cold pipeline's fade form compiled in parallel with its solid form.
pub(crate) fn push_urgent(id: usize, work: Work) {
    start();
    QUEUED.hit();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    q.urgent.push_back(id);
    drop(g);
    URGENT_READY.notify_one();
    BG_READY.notify_one();
}

/// Make `work` on a worker at lowest priority (drained only when both `urgent` and `order` are
/// empty, e.g. speculative fade forms for `bound_before` pipelines). Calling `urge(id)` promotes it
/// immediately to `urgent`.
pub(crate) fn push_bg(id: usize, work: Work) {
    start();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    q.background.push_back(id);
    drop(g);
    BG_READY.notify_one();
}

/// Record `work` for `id`: made only once `urge`d (its first bind).
pub(crate) fn park(id: usize, work: Work) {
    park_with_combo(id, 0, work);
}

/// Record `work` for `id`, optionally tagged with exact shader-stage combo `combo` (`0`: untagged)
/// so binding one variant can speculatively pre-warm state siblings in the background.
pub(crate) fn park_with_combo(id: usize, combo: u64, work: Work) {
    start();
    PARKED.hit();
    let mut g = Q.lock().unwrap();
    let q = g.get_or_insert_with(Default::default);
    q.jobs.insert(id, work);
    if combo != 0 {
        q.by_combo.entry(combo).or_default().push(id);
        q.id_combo.insert(id, combo);
    }
}

/// A bind or a draw needs `id`: made next (true: it was waiting to be made).
pub(crate) fn urge(id: usize) -> bool {
    let mut g = Q.lock().unwrap();
    let Some(q) = g.as_mut() else { return false };
    if !q.jobs.contains_key(&id) {
        return false;
    }
    if !q.urgent.contains(&id) {
        URGED.hit();
        q.urgent.push_back(id);
        drop(g);
        URGENT_READY.notify_one();
        BG_READY.notify_one();
    }
    true
}

/// Promote parked state-variant siblings sharing exact shader-stage combo `combo` onto the
/// bounded background sibling queue.
pub(crate) fn urge_combo_siblings(combo: u64) {
    if combo == 0 || !sibling_warm_on() {
        return;
    }
    let cap = sibling_total_cap();
    if cap == 0 {
        return;
    }
    let added = {
        let mut g = Q.lock().unwrap();
        let Some(q) = g.as_mut() else { return };
        q.promote_combo_siblings(combo, SIBLING_PER_COMBO_CAP, cap)
    };
    if added > 0 {
        SIBLINGS_PROMOTED.add(added as u64);
        BG_READY.notify_all();
    }
}

/// `id`'s work is still in the queue (no worker has started it).
pub(crate) fn queued(id: usize) -> bool {
    Q.lock().unwrap().as_ref().is_some_and(|q| q.jobs.contains_key(&id))
}

/// `id`'s work taken back unmade (the game released it), if no worker has started it.
pub(crate) fn forget(id: usize) -> Option<Work> {
    let w = {
        let mut g = Q.lock().unwrap();
        let q = g.as_mut()?;
        q.remove_combo_id(id);
        q.jobs.remove(&id)
    };
    if w.is_some() {
        FORGOTTEN.hit();
    }
    w
}

/// A draw needs `id` now: its work, if no worker has started it (made on the caller's thread,
/// `run_here`).
pub(crate) fn take(id: usize) -> Option<Work> {
    let mut g = Q.lock().unwrap();
    let q = g.as_mut()?;
    q.remove_combo_id(id);
    q.jobs.remove(&id)
}

/// Make taken work on this thread as a worker would (it may translate a program).
pub(crate) fn run_here(work: Work) {
    let was = WORKER.replace(true);
    work();
    WORKER.set(was);
}

thread_local! {
    static WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static URGENT_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SIBLING_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread is a pipeline worker (the game's threads never translate a program).
pub(crate) fn on_worker() -> bool {
    WORKER.get()
}

/// This worker is currently compiling a draw/bind-urged job (`q.urgent`).
pub(crate) fn is_urgent_job() -> bool {
    URGENT_JOB.get()
}

/// This worker is currently compiling a speculative exact-combo sibling job (`q.sibling`).
pub(crate) fn is_sibling_job() -> bool {
    SIBLING_JOB.get()
}

struct SiblingGuard;
impl Drop for SiblingGuard {
    fn drop(&mut self) {
        let wake = {
            let mut g = Q.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(q) = g.as_mut() {
                q.sibling_active = q.sibling_active.saturating_sub(1);
                !q.sibling.is_empty() && q.urgent.is_empty() && q.order.is_empty() && q.background.is_empty()
            } else {
                false
            }
        };
        if wake {
            BG_READY.notify_one();
        }
    }
}

struct ActiveWorkerGuard {
    wake_bg_for_trim: bool,
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        let wake = {
            let mut g = Q.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(q) = g.as_mut() {
                q.active_workers = q.active_workers.saturating_sub(1);
                self.wake_bg_for_trim && q.active_workers == 0 && !q.idle_trimmed
            } else {
                false
            }
        };
        if wake {
            BG_READY.notify_one();
        }
    }
}

fn urgent_worker() {
    WORKER.set(true);
    loop {
        let work = {
            let mut g = Q.lock().unwrap();
            loop {
                let q = g.get_or_insert_with(Default::default);
                match q.pop_urgent() {
                    Some((_, w)) => break w,
                    None => g = URGENT_READY.wait(g).unwrap(),
                }
            }
        };
        let _active = ActiveWorkerGuard { wake_bg_for_trim: true };
        URGENT_JOB.set(true);
        work();
        URGENT_JOB.set(false);
        drop(_active);
        crate::notify_pipeline_done();
    }
}

fn bg_worker() {
    WORKER.set(true);
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let sib_max = sibling_concurrency();
    loop {
        let (work, class) = {
            let mut g = Q.lock().unwrap();
            loop {
                let q = g.get_or_insert_with(Default::default);
                match q.pop_bg(sib_max) {
                    Some((_, w, class)) => break (w, class),
                    None if q.active_workers == 0 && !q.idle_trimmed => {
                        let (g2, res) = BG_READY.wait_timeout(g, std::time::Duration::from_secs(2)).unwrap();
                        g = g2;
                        if res.timed_out() {
                            let do_trim = {
                                let q = g.get_or_insert_with(Default::default);
                                if q.active_workers == 0 && !q.idle_trimmed {
                                    q.idle_trimmed = true;
                                    true
                                } else {
                                    false
                                }
                            };
                            if do_trim {
                                drop(g);
                                crate::engine::trim_idle_dxil_cache();
                                g = Q.lock().unwrap();
                            }
                        }
                    }
                    None => g = BG_READY.wait(g).unwrap(),
                }
            }
        };
        let _active = ActiveWorkerGuard { wake_bg_for_trim: false };
        let _sib_guard = matches!(class, JobClass::Sibling).then_some(SiblingGuard);
        match class {
            JobClass::Urgent => {
                URGENT_JOB.set(true);
                work();
                URGENT_JOB.set(false);
            }
            JobClass::Order | JobClass::Background => {
                work();
            }
            JobClass::Sibling => {
                SIBLING_JOB.set(true);
                SIBLINGS_WARMED.hit();
                work();
                SIBLING_JOB.set(false);
            }
        }
        drop(_sib_guard);
        drop(_active);
        crate::notify_pipeline_done();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn urged_work_goes_first_and_each_runs_once() {
        use std::sync::{Arc, Mutex};
        // No workers started: the queue's order is read directly.
        let mut q = super::Queue::default();
        let ran = Arc::new(Mutex::new(Vec::new()));
        for id in 1..=3usize {
            let r = ran.clone();
            q.jobs.insert(id, Box::new(move || r.lock().unwrap().push(id)));
            q.order.push_back(id);
        }
        q.urgent.push_back(3);
        while let Some(w) = std::iter::from_fn(|| q.urgent.pop_front().or_else(|| q.order.pop_front())).find_map(|id| q.jobs.remove(&id)) {
            w();
        }
        assert_eq!(*ran.lock().unwrap(), vec![3, 1, 2]);
    }

    #[test]
    fn a_parked_job_runs_only_once_urged_and_a_forgotten_one_never() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        use std::sync::Arc;
        // Ids no other test uses (the queue is the process's).
        let (made, ran) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let r = ran.clone();
        super::park(0xdead_0001, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        let m = made.clone();
        super::park(0xdead_0002, Box::new(move || {
            m.fetch_add(1, SeqCst);
        }));
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(ran.load(SeqCst), 0, "a parked job waits for its bind");
        assert!(super::urge(0xdead_0001));
        let t = std::time::Instant::now();
        while ran.load(SeqCst) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(ran.load(SeqCst), 1, "urged: made on a worker");
        assert!(!super::urge(0xdead_0001), "made: nothing left to urge");
        assert!(super::forget(0xdead_0002).is_some());
        assert!(!super::urge(0xdead_0002));
        assert_eq!(made.load(SeqCst), 0, "forgotten: never made");
    }

    #[test]
    fn a_description_bound_before_is_made_ahead_and_another_waits_for_its_bind() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        use std::sync::Arc;
        let _b = crate::pipelib::BOUND_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let (k_before, k_new) = (0x5eed_0001u128, 0x5eed_0002u128);
        crate::pipelib::bound_before_for_tests(k_before);
        let ahead = crate::AHEAD.get();
        let (a, b) = (crate::later_pipeline(), crate::later_pipeline());
        let (ran_a, ran_b) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let r = ran_a.clone();
        crate::later_or_at_bind(a, k_before, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        let r = ran_b.clone();
        crate::later_or_at_bind(b, k_new, Box::new(move || {
            r.fetch_add(1, SeqCst);
        }));
        assert_eq!(crate::AHEAD.get(), ahead + 1);
        let t = std::time::Instant::now();
        while ran_a.load(SeqCst) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(ran_a.load(SeqCst), 1, "bound in an earlier run: made with no bind");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(ran_b.load(SeqCst), 0, "new: waits for its first bind");
        assert!(super::forget(b as usize).is_some());
    }

    #[test]
    fn urgent_workers_preempt_saturated_background_queue() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::sync::{Arc, Condvar, Mutex};
        // Block every background worker with long-lived `push` jobs, then prove a `push_urgent`
        // job still runs promptly on the dedicated urgent pool with `is_urgent_job() == true`.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let bg_n = (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).max(2);
        let base = 0xfeed_1000usize;
        for i in 0..bg_n {
            let g = gate.clone();
            super::push(base + i, Box::new(move || {
                let mut done = g.0.lock().unwrap();
                while !*done {
                    done = g.1.wait(done).unwrap();
                }
            }));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let urgent_ran = Arc::new(AtomicBool::new(false));
        let saw_urgent_flag = Arc::new(AtomicBool::new(false));
        let ur = urgent_ran.clone();
        let sf = saw_urgent_flag.clone();
        super::push_urgent(base + 0x100, Box::new(move || {
            sf.store(super::is_urgent_job(), SeqCst);
            ur.store(true, SeqCst);
        }));
        let t = std::time::Instant::now();
        while !urgent_ran.load(SeqCst) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        // Release the blocked background workers before asserting so no threads stay parked on failure.
        {
            let mut done = gate.0.lock().unwrap();
            *done = true;
            gate.1.notify_all();
        }
        assert!(urgent_ran.load(SeqCst), "urgent worker must run even while all background workers are saturated");
        assert!(saw_urgent_flag.load(SeqCst), "urgent job must observe is_urgent_job() == true");
    }

    #[test]
    fn combo_siblings_respect_caps_and_priority_order() {
        let mut q = super::Queue::default();
        let combo = 0xc0bb_0123u64;
        for id in 1..=6usize {
            q.jobs.insert(id, Box::new(|| {}));
            q.by_combo.entry(combo).or_default().push(id);
            q.id_combo.insert(id, combo);
        }
        // Removing id 2 before promotion cleans the combo index cleanly.
        q.remove_combo_id(2);
        q.jobs.remove(&2);
        // Per-combo cap = 3, total cap = 10 -> promotes 3 of the remaining 5 parked siblings.
        let added = q.promote_combo_siblings(combo, 3, 10);
        assert_eq!(added, 3);
        assert_eq!(q.siblings_promoted, 3);
        assert!(q.by_combo.is_empty(), "combo entry consumed once");
        // Higher-priority queues (`urgent`, `order`, `background`) always drain before `sibling`.
        q.jobs.insert(100, Box::new(|| {}));
        q.order.push_back(100);
        q.jobs.insert(101, Box::new(|| {}));
        q.background.push_back(101);
        q.jobs.insert(102, Box::new(|| {}));
        q.urgent.push_back(102);

        let (id0, _, c0) = q.pop_bg(2).unwrap();
        assert_eq!(id0, 102);
        assert!(matches!(c0, super::JobClass::Urgent));
        let (id1, _, c1) = q.pop_bg(2).unwrap();
        assert_eq!(id1, 100);
        assert!(matches!(c1, super::JobClass::Order));
        let (id2, _, c2) = q.pop_bg(2).unwrap();
        assert_eq!(id2, 101);
        assert!(matches!(c2, super::JobClass::Background));
        // Concurrency cap `sib_max = 2`: two siblings pop, third waits while active == 2.
        let (_, _, s1) = q.pop_bg(2).unwrap();
        assert!(matches!(s1, super::JobClass::Sibling));
        let (_, _, s2) = q.pop_bg(2).unwrap();
        assert!(matches!(s2, super::JobClass::Sibling));
        assert_eq!(q.sibling_active, 2);
        assert!(q.pop_bg(2).is_none(), "sibling concurrency cap must hold at 2");
        q.sibling_active = 1;
        let (_, _, s3) = q.pop_bg(2).unwrap();
        assert!(matches!(s3, super::JobClass::Sibling));
    }

    #[test]
    fn parked_combo_sibling_prewarms_on_worker_with_sibling_flag() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::sync::Arc;
        let ran = Arc::new(AtomicBool::new(false));
        let saw_sib = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        let s = saw_sib.clone();
        let combo = 0x51b1_cafe_1234u64;
        super::park_with_combo(0xbeef_9001, combo, Box::new(move || {
            s.store(super::is_sibling_job(), SeqCst);
            r.store(true, SeqCst);
        }));
        super::urge_combo_siblings(combo);
        let t = std::time::Instant::now();
        while !ran.load(SeqCst) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert!(ran.load(SeqCst), "parked combo sibling should pre-warm once combo is bound");
        assert!(saw_sib.load(SeqCst), "speculative sibling must run with is_sibling_job() == true");
    }

    #[test]
    fn push_bg_drains_after_urgent_and_order_and_urge_promotes_it() {
        let mut q = super::Queue::default();
        q.jobs.insert(1, Box::new(|| {}));
        q.background.push_back(1);
        q.jobs.insert(2, Box::new(|| {}));
        q.order.push_back(2);
        q.jobs.insert(3, Box::new(|| {}));
        q.background.push_back(3);
        q.jobs.insert(4, Box::new(|| {}));
        q.urgent.push_back(4);
        // Promoting background id 3 to urgent makes it drain ahead of `order` (2) and `background` (1).
        q.urgent.push_back(3);

        let (a, _, ca) = q.pop_bg(2).unwrap();
        assert_eq!(a, 4);
        assert!(matches!(ca, super::JobClass::Urgent));
        let (b, _, cb) = q.pop_bg(2).unwrap();
        assert_eq!(b, 3);
        assert!(matches!(cb, super::JobClass::Urgent));
        let (c, _, cc) = q.pop_bg(2).unwrap();
        assert_eq!(c, 2);
        assert!(matches!(cc, super::JobClass::Order));
        let (d, _, cd) = q.pop_bg(2).unwrap();
        assert_eq!(d, 1);
        assert!(matches!(cd, super::JobClass::Background));
        // Duplicate stale entry for promoted id 3 in `background` is skipped cleanly.
        assert!(q.pop_bg(2).is_none());
    }
}
