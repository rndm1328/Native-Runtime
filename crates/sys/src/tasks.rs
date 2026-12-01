//! Task queue (XTaskQueue), written from public Windows gaming API documentation: a queue has a
//! work port and a completion port, each with a dispatch mode (manual: the game calls
//! Dispatch; thread pool; serialized thread pool; immediate). Callbacks are
//! `fn(context, canceled)`. The game reaches it through the runtime interface
//! 073b7dcb-1fcf-4030-94be-e3c9eb623428 (standard XTaskQueue slot order after XAsync).
//!
//! PC form: thread-pool and serialized ports run on the Windows thread pool
//! (`TrySubmitThreadpoolCallback`); a delayed callback on any port but a manual one waits on a
//! thread-pool timer, then is submitted as if new (an immediate port runs it on the timer's
//! thread at its due time). A manual port keeps its items, delayed ones too, until Dispatch.

use super::c_void;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::Threading::{CloseThreadpoolTimer, CreateThreadpoolTimer, SetThreadpoolTimer, TrySubmitThreadpoolCallback, PTP_CALLBACK_INSTANCE, PTP_TIMER};

pub(crate) type Callback = unsafe extern "system" fn(*mut c_void, bool);
type Terminated = unsafe extern "system" fn(*mut c_void);

#[derive(Clone, Copy)]
pub(crate) struct Item {
    pub ctx: usize,
    pub cb: Callback,
    pub due: Option<Instant>,
}

pub(crate) struct Port {
    mode: u32,
    items: Mutex<VecDeque<Item>>,
    ready: Condvar,
    /// A serialized port's drain is on the thread pool.
    worker: AtomicBool,
}

pub(crate) struct Queue {
    refs: AtomicU32,
    /// Its own ports, or (a composite queue) another queue's.
    ports: [&'static Port; 2],
    terminated: AtomicBool,
    /// Delayed callbacks waiting on a timer: (id, port, item). Terminate takes them.
    delayed: Mutex<Vec<(u64, u32, Item)>>,
}

const MANUAL: u32 = 0;
const THREAD_POOL: u32 = 1;
const SERIALIZED: u32 = 2;
const IMMEDIATE: u32 = 3;
pub(crate) const WORK: u32 = 0;
pub(crate) const COMPLETION: u32 = 1;

static QUEUES: host::Counter = host::Counter::new("sys: task queues made");
static CALLBACKS: host::Counter = host::Counter::new("sys: task queue callbacks run");

fn queue<'a>(h: usize) -> Option<&'a Queue> {
    unsafe { (h as *const Queue).as_ref() }
}

unsafe fn run(it: Item, canceled: bool) {
    CALLBACKS.hit();
    (it.cb)(it.ctx as *mut c_void, canceled);
}

type Job = Box<dyn FnOnce() + Send>;

unsafe extern "system" fn job(_: PTP_CALLBACK_INSTANCE, ctx: *mut c_void) {
    Box::from_raw(ctx as *mut Job)()
}

unsafe extern "system" fn timer_job(_: PTP_CALLBACK_INSTANCE, ctx: *mut c_void, t: PTP_TIMER) {
    CloseThreadpoolTimer(t);
    Box::from_raw(ctx as *mut Job)()
}

/// Run `f` on the Windows thread pool.
pub(crate) fn pool(f: impl FnOnce() + Send + 'static) {
    let ctx = Box::into_raw(Box::new(Box::new(f) as Job)) as *mut c_void;
    if unsafe { TrySubmitThreadpoolCallback(Some(job), Some(ctx), None) }.is_err() {
        // A thread of its own runs it.
        host::stop!("sys: the Windows thread pool refused a task queue callback", {
            let f = unsafe { Box::from_raw(ctx as *mut Job) };
            std::thread::spawn(move || f());
        });
    }
}

/// Run `f` on the Windows thread pool at `due`.
fn pool_at(due: Instant, f: impl FnOnce() + Send + 'static) {
    let ctx = Box::into_raw(Box::new(Box::new(f) as Job)) as *mut c_void;
    let Ok(t) = (unsafe { CreateThreadpoolTimer(Some(timer_job), Some(ctx), None) }) else {
        // A thread of its own waits for the time and runs it.
        return host::stop!("sys: the Windows thread pool refused a timer for a delayed callback", {
            let f = unsafe { Box::from_raw(ctx as *mut Job) };
            std::thread::spawn(move || {
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                f()
            });
        });
    };
    // Relative due time: negative, in 100 ns units.
    let rel = -((due.saturating_duration_since(Instant::now()).as_nanos() / 100) as i64).max(1);
    let ft = FILETIME { dwLowDateTime: rel as u32, dwHighDateTime: (rel >> 32) as u32 };
    unsafe { SetThreadpoolTimer(t, Some(&ft), 0, None) };
}

/// Hand a callback to a queue's port as the port's mode says.
pub(crate) fn submit(q: &'static Queue, p: u32, it: Item) -> i32 {
    let Some(&pt) = q.ports.get(p as usize) else { return E_INVALIDARG };
    if q.terminated.load(Ordering::Acquire) {
        return E_ABORT;
    }
    match (pt.mode, it.due) {
        (MANUAL, _) => {
            pt.items.lock().unwrap().push_back(it);
            pt.ready.notify_all();
        }
        (_, Some(due)) => {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            q.delayed.lock().unwrap().push((id, p, Item { due: None, ..it }));
            pool_at(due, move || {
                let mut d = q.delayed.lock().unwrap();
                // Gone: terminate took it and told it it was canceled.
                let Some(i) = d.iter().position(|x| x.0 == id) else { return };
                let (_, p, it) = d.remove(i);
                drop(d);
                if submit(q, p, it) != S_OK {
                    unsafe { run(it, true) }
                }
            });
        }
        (IMMEDIATE, None) => unsafe { run(it, false) },
        (THREAD_POOL, None) => pool(move || unsafe { run(it, false) }),
        (mode, None) => {
            debug_assert_eq!(mode, SERIALIZED);
            // Serialized: one drain at a time on the pool, in submission order.
            pt.items.lock().unwrap().push_back(it);
            if !pt.worker.swap(true, Ordering::AcqRel) {
                pool(move || drain(pt));
            }
        }
    }
    S_OK
}

/// A serialized port's drain: run its callbacks in order until none is left.
fn drain(pt: &Port) {
    loop {
        let next = pt.items.lock().unwrap().pop_front();
        match next {
            Some(it) => unsafe { run(it, false) },
            None => {
                pt.worker.store(false, Ordering::Release);
                // One submitted after the pop and before the store found the worker busy.
                if pt.items.lock().unwrap().is_empty() || pt.worker.swap(true, Ordering::AcqRel) {
                    return;
                }
            }
        }
    }
}

/// Run one due callback from a manual port, waiting up to `timeout_ms` for one. True if one ran.
fn dispatch_one(q: &Queue, p: u32, timeout_ms: u32) -> bool {
    let Some(&pt) = q.ports.get(p as usize) else { return false };
    let end = (timeout_ms != u32::MAX).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
    let mut items = pt.items.lock().unwrap();
    loop {
        let now = Instant::now();
        if let Some(i) = items.iter().position(|it| it.due.map_or(true, |d| d <= now)) {
            let it = items.remove(i).unwrap();
            drop(items);
            unsafe { run(it, false) };
            return true;
        }
        if q.terminated.load(Ordering::Acquire) {
            return false;
        }
        let next_due = items.iter().filter_map(|it| it.due).min();
        let until = [end, next_due].into_iter().flatten().min();
        match until {
            Some(t) if t <= now => return false,
            Some(t) => items = pt.ready.wait_timeout(items, t - now).unwrap().0,
            None => items = pt.ready.wait(items).unwrap(),
        }
        if end.is_some_and(|e| Instant::now() >= e) && !items.iter().any(|it| it.due.map_or(true, |d| d <= Instant::now())) {
            return false;
        }
    }
}

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_ABORT: i32 = 0x8000_4004u32 as i32;

fn make(ports: [&'static Port; 2]) -> usize {
    let q = Box::leak(Box::new(Queue { refs: AtomicU32::new(1), ports, terminated: AtomicBool::new(false), delayed: Mutex::new(Vec::new()) }));
    q as *const Queue as usize
}

fn new_port(mode: u32) -> &'static Port {
    Box::leak(Box::new(Port { mode, items: Mutex::new(VecDeque::new()), ready: Condvar::new(), worker: AtomicBool::new(false) }))
}

/// The process's default queue (thread pool, thread pool), for async blocks with no queue.
static PROCESS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn process_queue() -> usize {
    match PROCESS.load(Ordering::Acquire) {
        0 => {
            let q = make([new_port(THREAD_POOL), new_port(THREAD_POOL)]);
            match PROCESS.compare_exchange(0, q, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => q,
                Err(other) => other, // ponytail: the loser's queue leaks once.
            }
        }
        q => q,
    }
}

/// Submit to a handle (0: the process queue).
pub(crate) fn submit_to(h: usize, p: u32, it: Item) -> i32 {
    let h = if h == 0 { process_queue() } else { h };
    match queue(h) {
        Some(q) => submit(unsafe { &*(q as *const Queue) }, p, it),
        None => E_INVALIDARG,
    }
}

// Slot 12: XTaskQueueCreate(work mode, completion mode, out handle).
pub(crate) unsafe extern "system" fn create(_this: usize, work: u32, completion: u32, out: *mut usize) -> i32 {
    if out.is_null() || work > IMMEDIATE || completion > IMMEDIATE {
        return E_INVALIDARG;
    }
    let q = make([new_port(work), new_port(completion)]);
    if QUEUES.hit() <= 8 {
        host::log!("sys: task queue {q:#x}: work mode {work}, completion mode {completion}");
    }
    *out = q;
    S_OK
}

// Slot 13: XTaskQueueCreateComposite(work port, completion port, out handle).
pub(crate) unsafe extern "system" fn create_composite(_this: usize, work: usize, completion: usize, out: *mut usize) -> i32 {
    let (Some(w), Some(c)) = ((work as *const Port).as_ref(), (completion as *const Port).as_ref()) else { return E_INVALIDARG };
    if out.is_null() {
        return E_INVALIDARG;
    }
    QUEUES.hit();
    *out = make([&*(w as *const Port), &*(c as *const Port)]);
    S_OK
}

// Slot 14: XTaskQueueGetPort(queue, port, out port handle).
pub(crate) unsafe extern "system" fn get_port(_this: usize, q: usize, p: u32, out: *mut usize) -> i32 {
    match (queue(q).and_then(|q| q.ports.get(p as usize)), out.is_null()) {
        (Some(&pt), false) => {
            *out = pt as *const Port as usize;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

// Slot 15: XTaskQueueDuplicateHandle(queue, out handle).
pub(crate) unsafe extern "system" fn duplicate(_this: usize, q: usize, out: *mut usize) -> i32 {
    host::contract!("task queue duplicate: a queue of ours and an out handle", queue(q).is_some() && !out.is_null(), "queue {q:#x}, out {out:?}");
    match (queue(q), out.is_null()) {
        (Some(x), false) => {
            x.refs.fetch_add(1, Ordering::AcqRel);
            *out = q;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

// Slot 16: XTaskQueueDispatch(queue, port, timeout ms) -> bool.
pub(crate) unsafe extern "system" fn dispatch(_this: usize, q: usize, p: u32, timeout_ms: u32) -> bool {
    queue(q).is_some_and(|q| dispatch_one(q, p, timeout_ms))
}

// Slot 17: XTaskQueueCloseHandle(queue).
pub(crate) unsafe extern "system" fn close(_this: usize, q: usize) {
    if let Some(q) = queue(q) {
        // ponytail: queues are never freed (a callback may still hold one); counted only.
        q.refs.fetch_sub(1, Ordering::AcqRel);
    }
}

// Slot 18: XTaskQueueSubmitCallback(queue, port, context, callback).
pub(crate) unsafe extern "system" fn submit_callback(_this: usize, q: usize, p: u32, ctx: *mut c_void, cb: Callback) -> i32 {
    submit_to(q, p, Item { ctx: ctx as usize, cb, due: None })
}

// Slot 19: XTaskQueueSubmitDelayedCallback(queue, port, delay ms, context, callback).
pub(crate) unsafe extern "system" fn submit_delayed(_this: usize, q: usize, p: u32, ms: u32, ctx: *mut c_void, cb: Callback) -> i32 {
    submit_to(q, p, Item { ctx: ctx as usize, cb, due: Some(Instant::now() + Duration::from_millis(ms as u64)) })
}

// Slot 22: XTaskQueueTerminate(queue, wait, context, terminated callback).
pub(crate) unsafe extern "system" fn terminate(_this: usize, q: usize, wait: bool, ctx: *mut c_void, cb: Option<Terminated>) -> i32 {
    let Some(q) = queue(q) else { return E_INVALIDARG };
    q.terminated.store(true, Ordering::Release);
    // Pending callbacks are told they were canceled, then the terminated callback runs.
    // ponytail: a composite's ports are shared, so their pending items are canceled too.
    let waiting: Vec<Item> = q.delayed.lock().unwrap().drain(..).map(|x| x.2).collect();
    for it in waiting {
        run(it, true);
    }
    for pt in q.ports {
        let pending: Vec<Item> = pt.items.lock().unwrap().drain(..).collect();
        pt.ready.notify_all();
        for it in pending {
            run(it, true);
        }
    }
    let ctx = ctx as usize;
    let done = move || {
        if let Some(cb) = cb {
            cb(ctx as *mut c_void)
        }
    };
    if wait {
        done();
    } else {
        pool(done);
    }
    S_OK
}

// Slot 25: XTaskQueueGetCurrentProcessTaskQueue(out handle) -> bool (a duplicated handle).
pub(crate) unsafe extern "system" fn get_process_queue(_this: usize, out: *mut usize) -> bool {
    !out.is_null() && duplicate(0, process_queue(), out) == S_OK
}

// Slot 26: XTaskQueueSetCurrentProcessTaskQueue(queue).
pub(crate) unsafe extern "system" fn set_process_queue(_this: usize, q: usize) {
    if q != 0 && duplicate(0, q, &mut 0) == S_OK {
        PROCESS.store(q, Ordering::Release);
    }
}

// Slot 29: called with only the object before every queue call (the thread check). Nothing to do.
pub(crate) unsafe extern "system" fn ensure(_this: usize) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static RAN: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn cb(ctx: *mut c_void, canceled: bool) {
        RAN.fetch_add(if canceled { 100 } else { ctx as usize }, Ordering::SeqCst);
    }

    #[test]
    fn a_manual_queue_runs_callbacks_when_dispatched_and_cancels_the_rest() {
        let mut q = 0;
        unsafe {
            assert_eq!(create(0, MANUAL, IMMEDIATE, &mut q), S_OK);
            assert!(!dispatch(0, q, 0, 0), "nothing yet");
            submit_callback(0, q, 0, 1 as *mut c_void, cb);
            submit_callback(0, q, 0, 2 as *mut c_void, cb);
            assert!(dispatch(0, q, 0, 0));
            assert_eq!(RAN.load(Ordering::SeqCst), 1);
            submit_callback(0, q, 1, 5 as *mut c_void, cb); // immediate port: runs now
            assert_eq!(RAN.load(Ordering::SeqCst), 6);
            submit_delayed(0, q, 0, 20, 7 as *mut c_void, cb);
            assert!(dispatch(0, q, 0, 0), "the undelayed one");
            assert!(dispatch(0, q, 0, 1000), "the delayed one, after its delay");
            assert_eq!(RAN.load(Ordering::SeqCst), 15);
            submit_callback(0, q, 0, 9 as *mut c_void, cb);
            assert_eq!(terminate(0, q, true, std::ptr::null_mut(), None), S_OK);
            assert_eq!(RAN.load(Ordering::SeqCst), 115, "the pending one canceled");
            assert!(!dispatch(0, q, 0, 0));
            close(0, q);
        }
    }

    static ORDER: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe extern "system" fn note(ctx: *mut c_void, canceled: bool) {
        ORDER.lock().unwrap().push(if canceled { 1000 + ctx as usize } else { ctx as usize });
    }

    fn wait_for(n: usize) -> Vec<usize> {
        let end = Instant::now() + Duration::from_secs(5);
        while ORDER.lock().unwrap().len() < n && Instant::now() < end {
            std::thread::yield_now();
        }
        ORDER.lock().unwrap().clone()
    }

    #[test]
    fn pool_ports_run_on_the_thread_pool_and_delays_run_on_every_port() {
        let mut q = 0;
        unsafe {
            // Serialized work port: in order. Immediate completion port: delayed ones run too.
            assert_eq!(create(0, SERIALIZED, IMMEDIATE, &mut q), S_OK);
            for i in 1..=50 {
                submit_callback(0, q, 0, i as *mut c_void, note);
            }
            assert_eq!(wait_for(50), (1..=50).collect::<Vec<_>>(), "a serialized port keeps order");
            ORDER.lock().unwrap().clear();
            submit_delayed(0, q, 1, 30, 7 as *mut c_void, note);
            submit_delayed(0, q, 0, 10, 8 as *mut c_void, note);
            assert_eq!(wait_for(2), vec![8, 7], "delayed callbacks run at their due time on both ports");
            ORDER.lock().unwrap().clear();
            // A composite of the serialized queue's work port and a thread-pool queue's port.
            let mut t = 0;
            assert_eq!(create(0, THREAD_POOL, THREAD_POOL, &mut t), S_OK);
            let (mut wp, mut cp, mut c) = (0, 0, 0);
            assert_eq!(get_port(0, q, 0, &mut wp), S_OK);
            assert_eq!(get_port(0, t, 1, &mut cp), S_OK);
            assert_eq!(create_composite(0, wp, cp, &mut c), S_OK);
            for i in 1..=20 {
                submit_callback(0, c, i % 2, i as *mut c_void, note);
            }
            let mut v = wait_for(20);
            v.sort();
            assert_eq!(v, (1..=20).collect::<Vec<_>>());
            ORDER.lock().unwrap().clear();
            submit_delayed(0, t, 0, 200, 3 as *mut c_void, note);
            assert_eq!(terminate(0, t, true, std::ptr::null_mut(), None), S_OK);
            assert_eq!(*ORDER.lock().unwrap(), vec![1003], "a delayed one waiting at terminate is canceled before terminate returns");
            std::thread::sleep(Duration::from_millis(300));
            assert_eq!(*ORDER.lock().unwrap(), vec![1003], "and its timer runs nothing later");
            let mut p = 0;
            assert!(get_process_queue(0, &mut p) && p != 0);
        }
    }
}
