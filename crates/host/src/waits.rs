//! The wait watcher (think tank 2, a1): every wait the game makes through the Windows calls it
//! imports (WaitForSingleObject(Ex), WaitForMultipleObjects, Sleep) is held in its thread's slot
//! while it lasts; a watcher thread looks every 250 ms, and a wait past 1 s is logged once with
//! what it waits on (the object as it was made: an event, semaphore or mutex the game made, and
//! where; or what a crate named it), its timeout and the waiting thread's stack (read then, so a
//! short wait costs a slot write and nothing else), and again when it ends:
//!   `wait: <s> s, present <n>: thread <t> in WaitForSingleObjectEx on [event made at ...] (timeout INFINITE) 1.0 s so far: <stack>`
//!   `wait over: <s> s, present <n>: thread <t> after 9.8 s: object 0 signalled`
//! A run of short sleeps from one place (a poll) is a wait too: a caller whose Sleeps added up to
//! half a second or more in a second is logged with its total (`sleeps:`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn WaitForSingleObject(h: isize, ms: u32) -> u32;
    fn WaitForSingleObjectEx(h: isize, ms: u32, alertable: i32) -> u32;
    fn WaitForMultipleObjects(n: u32, hs: *const isize, all: i32, ms: u32) -> u32;
    fn CreateEventW(sa: usize, manual: i32, initial: i32, name: *const u16) -> isize;
    fn CreateEventA(sa: usize, manual: i32, initial: i32, name: *const u8) -> isize;
    fn CreateSemaphoreW(sa: usize, initial: i32, max: i32, name: *const u16) -> isize;
    fn CreateSemaphoreExW(sa: usize, initial: i32, max: i32, name: *const u16, flags: u32, access: u32) -> isize;
    fn CreateMutexA(sa: usize, owner: i32, name: *const u8) -> isize;
    fn GetCurrentThreadId() -> u32;
    fn RtlCaptureStackBackTrace(skip: u32, n: u32, out: *mut usize, hash: *mut u32) -> u16;
}

/// Over this, a wait is logged (milliseconds).
const LONG_MS: u64 = 1000;

/// One thread's wait now: start (ms since the watcher's clock began, 0: not waiting), the call,
/// up to four objects, the timeout, and whether it was reported.
struct Slot {
    tid: u32,
    start: AtomicU64,
    call: AtomicUsize,
    objects: [AtomicUsize; 4],
    count: AtomicU32,
    timeout: AtomicU32,
    reported: AtomicBool,
}

static SLOTS: Mutex<Vec<&'static Slot>> = Mutex::new(Vec::new());
static LONG: crate::Counter = crate::Counter::new("host: game waits over 1 s (named in the log: wait:)");
const CALLS: [&str; 4] = ["WaitForSingleObject", "WaitForSingleObjectEx", "WaitForMultipleObjects", "Sleep"];

thread_local! {
    static SLOT: &'static Slot = {
        let s: &'static Slot = Box::leak(Box::new(Slot {
            tid: unsafe { GetCurrentThreadId() },
            start: AtomicU64::new(0),
            call: AtomicUsize::new(0),
            objects: Default::default(),
            count: AtomicU32::new(0),
            timeout: AtomicU32::new(0),
            reported: AtomicBool::new(false),
        }));
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).push(s);
        s
    };
}

fn clock() -> &'static Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    clock().elapsed().as_millis() as u64 + 1
}

/// What our objects are: a handle a crate made or met, named by it (a fence's event, a status
/// array's), or one the game made, named by its creation call and its caller.
static NAMES: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

/// Name an object the game may wait on (`what`: what will release it).
pub fn name(handle: usize, what: String) {
    NAMES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(handle, what);
}

fn named(h: usize) -> String {
    let g = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref().and_then(|m| m.get(&h)) {
        Some(s) => format!("{h:#x} ({s})"),
        None => format!("{h:#x} (not made through us)"),
    }
}

/// A wait as the frame meter's start gap names it: the call (an index into `CALLS`) and what its
/// first object is (how it was made, or what a crate named it).
pub(crate) fn what(call: usize, on: usize) -> String {
    let call = CALLS[call.min(3)];
    if on == 0 {
        return call.to_string();
    }
    let g = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref().and_then(|m| m.get(&on)) {
        Some(s) => format!("{call} on {s}"),
        None => format!("{call} on an object not made through us"),
    }
}

/// The first return address into an image host mapped (the game's code), above our frames.
fn caller() -> usize {
    let mut a = [0usize; 8];
    let n = unsafe { RtlCaptureStackBackTrace(1, 8, a.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    a[..n].iter().copied().find(|&x| crate::bind::mapped_place(x).is_some()).unwrap_or(a[0])
}

fn made(what: &str, h: isize, name: Option<String>) -> isize {
    if h != 0 {
        let at = crate::bind::mapped_place(caller()).unwrap_or_else(|| "?".into());
        self::name(h as usize, format!("{what} made at {at}{}", name.map_or(String::new(), |n| format!(" named {n}"))));
    }
    h
}

unsafe fn wide(p: *const u16) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let mut n = 0;
    while *p.add(n) != 0 {
        n += 1;
    }
    Some(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
}

unsafe fn narrow(p: *const u8) -> Option<String> {
    (!p.is_null()).then(|| std::ffi::CStr::from_ptr(p as *const i8).to_string_lossy().into_owned())
}

/// Hold this thread's slot for one wait: `f` makes it.
fn hold<R>(call: usize, objects: &[usize], timeout: u32, f: impl FnOnce() -> R, done: impl FnOnce(&R) -> String) -> R {
    watcher();
    SLOT.with(|s| {
        for (i, o) in s.objects.iter().enumerate() {
            o.store(objects.get(i).copied().unwrap_or(0), Relaxed);
        }
        s.count.store(objects.len() as u32, Relaxed);
        s.call.store(call, Relaxed);
        s.timeout.store(timeout, Relaxed);
        s.reported.store(false, Relaxed);
        s.start.store(now_ms(), Relaxed);
        let gap = crate::frames::game_wait_begins();
        let r = f();
        if gap != 0 {
            crate::frames::game_wait_ends(gap, call, objects.first().copied().unwrap_or(0));
        }
        let t0 = s.start.swap(0, Relaxed);
        if s.reported.load(Relaxed) {
            crate::log!("wait over: {:.1} s, present {}: thread {} after {:.1} s: {}", crate::meter::since_launch(), crate::meter::presents(), s.tid, (now_ms() - t0) as f64 / 1000.0, done(&r));
        }
        r
    })
}

fn result(r: u32) -> String {
    match r {
        0..=63 => format!("object {r} signalled"),
        0x80..=0xbf => format!("object {} abandoned", r - 0x80),
        0xc0 => "an APC ran".into(),
        0x102 => "timed out".into(),
        _ => format!("failed ({r:#x})"),
    }
}

pub(crate) unsafe extern "system" fn wait_one(h: isize, ms: u32) -> u32 {
    hold(0, &[h as usize], ms, || WaitForSingleObject(h, ms), |&r| result(r))
}
pub(crate) unsafe extern "system" fn wait_one_ex(h: isize, ms: u32, alertable: i32) -> u32 {
    hold(1, &[h as usize], ms, || WaitForSingleObjectEx(h, ms, alertable), |&r| result(r))
}
pub(crate) unsafe extern "system" fn wait_many(n: u32, hs: *const isize, all: i32, ms: u32) -> u32 {
    let objs: Vec<usize> = if hs.is_null() { Vec::new() } else { std::slice::from_raw_parts(hs, n.min(64) as usize).iter().map(|&h| h as usize).collect() };
    hold(2, &objs, ms, || WaitForMultipleObjects(n, hs, all, ms), |&r| result(r))
}

/// A Sleep: a long one is a wait like the others; every one adds to its caller's second.
pub(crate) fn sleep(ms: u32, f: impl FnOnce()) {
    let at = caller();
    let t = Instant::now();
    if ms as u64 >= LONG_MS {
        hold(3, &[], ms, f, |_| "slept".into());
    } else {
        let gap = crate::frames::game_wait_begins();
        f();
        if gap != 0 {
            crate::frames::game_wait_ends(gap, 3, 0);
        }
    }
    let took = t.elapsed().as_micros() as u64;
    let mut g = SLEPT.lock().unwrap_or_else(|e| e.into_inner());
    let e = g.get_or_insert_with(HashMap::new).entry(at).or_insert((0, 0));
    e.0 += took;
    e.1 += 1;
}

/// This second's sleeps by caller: (microseconds, calls).
static SLEPT: Mutex<Option<HashMap<usize, (u64, u64)>>> = Mutex::new(None);

pub(crate) unsafe extern "system" fn create_event_w(sa: usize, manual: i32, initial: i32, n: *const u16) -> isize {
    made("event", CreateEventW(sa, manual, initial, n), wide(n))
}
pub(crate) unsafe extern "system" fn create_event_a(sa: usize, manual: i32, initial: i32, n: *const u8) -> isize {
    made("event", CreateEventA(sa, manual, initial, n), narrow(n))
}
pub(crate) unsafe extern "system" fn create_semaphore_w(sa: usize, initial: i32, max: i32, n: *const u16) -> isize {
    made(&format!("semaphore (max {max})"), CreateSemaphoreW(sa, initial, max, n), wide(n))
}
pub(crate) unsafe extern "system" fn create_semaphore_ex_w(sa: usize, initial: i32, max: i32, n: *const u16, flags: u32, access: u32) -> isize {
    made(&format!("semaphore (max {max})"), CreateSemaphoreExW(sa, initial, max, n, flags, access), wide(n))
}
pub(crate) unsafe extern "system" fn create_mutex_a(sa: usize, owner: i32, n: *const u8) -> isize {
    made("mutex", CreateMutexA(sa, owner, n), narrow(n))
}

/// What the watcher found in one look: the lines it logs (kept apart for the tests).
fn look(now: u64, slots: &[&'static Slot], stack: impl Fn(u32) -> Option<String>) -> Vec<String> {
    let mut out = Vec::new();
    for s in slots {
        let t0 = s.start.load(Relaxed);
        if t0 == 0 || now.saturating_sub(t0) < LONG_MS || s.reported.swap(true, Relaxed) {
            continue;
        }
        LONG.hit();
        let n = (s.count.load(Relaxed) as usize).min(4);
        let objs: Vec<String> = s.objects[..n].iter().map(|o| named(o.load(Relaxed))).collect();
        let timeout = match s.timeout.load(Relaxed) {
            u32::MAX => "INFINITE".to_string(),
            t => format!("{t} ms"),
        };
        out.push(format!(
            "wait: {:.1} s, present {}: thread {} in {} on [{}] (timeout {timeout}) {:.1} s so far: {}",
            crate::meter::since_launch(),
            crate::meter::presents(),
            s.tid,
            CALLS[s.call.load(Relaxed).min(3)],
            objs.join(", "),
            now.saturating_sub(t0) as f64 / 1000.0,
            stack(s.tid).unwrap_or_else(|| "(its stack could not be read)".into())
        ));
    }
    out
}

/// The second's polls: callers whose Sleeps added up to half a second or more.
fn polls(slept: HashMap<usize, (u64, u64)>) -> Vec<String> {
    let mut v: Vec<_> = slept.into_iter().filter(|(_, (us, _))| *us >= 500_000).collect();
    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    v.into_iter()
        .map(|(at, (us, n))| {
            format!("sleeps: {:.1} s, present {}: {} slept {} ms in the last second ({n} calls)", crate::meter::since_launch(), crate::meter::presents(), crate::bind::mapped_place(at).unwrap_or_else(|| format!("{at:#x}")), us / 1000)
        })
        .collect()
}

/// The watcher thread, started at the first wait.
fn watcher() {
    static ON: std::sync::Once = std::sync::Once::new();
    ON.call_once(|| {
        clock();
        if cfg!(test) {
            return; // the tests look themselves
        }
        std::thread::spawn(|| {
            let mut tick = 0u32;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
                for l in look(now_ms(), &slots, |tid| crate::crash::thread_stack(tid, 12)) {
                    crate::log!("{l}");
                }
                tick += 1;
                if tick % 4 == 0 {
                    let slept = SLEPT.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
                    for l in polls(slept) {
                        crate::log!("{l}");
                    }
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_wait_is_named_once_with_its_object_and_ends_with_its_result() {
        unsafe {
            let ev = create_event_w(0, 1, 0, std::ptr::null());
            assert_ne!(ev, 0);
            let h = ev as usize;
            let waiter = std::thread::spawn(move || wait_one(h as isize, u32::MAX));
            std::thread::sleep(std::time::Duration::from_millis(1300));
            let slots = SLOTS.lock().unwrap().clone();
            let lines = look(now_ms(), &slots, |_| Some("stack".into()));
            let mine: Vec<&String> = lines.iter().filter(|l| l.contains(&format!("{h:#x}"))).collect();
            assert_eq!(mine.len(), 1, "{lines:?}");
            assert!(mine[0].contains("WaitForSingleObject on") && mine[0].contains("event made at") && mine[0].contains("INFINITE"), "{}", mine[0]);
            assert!(look(now_ms(), &slots, |_| None).iter().all(|l| !l.contains(&format!("{h:#x}"))), "reported once");
            #[link(name = "kernel32", kind = "raw-dylib")]
            extern "system" {
                fn SetEvent(h: isize) -> i32;
            }
            SetEvent(ev);
            assert_eq!(waiter.join().unwrap(), 0, "the game's call gets Windows' answer");
        }
    }

    #[test]
    fn a_short_wait_is_not_logged() {
        unsafe {
            let ev = create_event_w(0, 1, 1, std::ptr::null());
            assert_eq!(wait_one_ex(ev, 0, 0), 0);
            let slots = SLOTS.lock().unwrap().clone();
            assert!(look(now_ms(), &slots, |_| None).iter().all(|l| !l.contains(&format!("{:#x}", ev as usize))));
        }
    }

    #[test]
    fn a_poll_of_short_sleeps_is_named_by_its_caller() {
        let mut m = HashMap::new();
        m.insert(0x1234usize, (600_000u64, 60u64));
        m.insert(0x5678usize, (10_000u64, 1u64));
        let l = polls(m);
        assert_eq!(l.len(), 1, "{l:?}");
        assert!(l[0].contains("slept 600 ms in the last second (60 calls)"), "{}", l[0]);
    }
}
