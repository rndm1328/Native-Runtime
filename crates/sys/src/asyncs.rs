//! XAsync, written new from the GDK's public documentation: a call is an async block the
//! caller owns ({queue, context, completion routine, system area}) and a provider that does the
//! work (ops begin, do work, get result, cancel, cleanup). The game reaches it through runtime
//! interface 073b7dcb, slots 3-11 (exe: forwarders read, A-05; the order is the GDK's XAsync
//! functions, as the argument shapes show). Completion routines run on the block's queue's
//! completion port (the process queue when it has none).
//!
//! The runtime's own async calls (XUser, XGameSave) finish at once through `finish`, their
//! result kept here until the game takes it with the call's Result function.

use super::c_void;
use crate::tasks::{self, Item, COMPLETION, WORK};
use std::collections::HashMap;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[repr(C)]
pub(crate) struct Block {
    pub queue: usize,
    pub context: *mut c_void,
    pub callback: Option<unsafe extern "system" fn(*mut Block)>,
    pub internal: [usize; 4],
}

#[repr(C)]
pub(crate) struct ProviderData {
    pub block: *mut Block,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

pub(crate) type Provider = unsafe extern "system" fn(u32, *const ProviderData) -> i32;
type Work = unsafe extern "system" fn(*mut Block) -> i32;

const BEGIN: u32 = 0;
const DO_WORK: u32 = 1;
const GET_RESULT: u32 = 2;
const CANCEL: u32 = 3;
const CLEANUP: u32 = 4;

pub(crate) const S_OK: i32 = 0;
pub(crate) const E_PENDING: i32 = 0x8000_000Au32 as i32;
pub(crate) const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_ABORT: i32 = 0x8000_4004u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
/// HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED), as the kit's headers define E_NOT_SUPPORTED.
const E_NOT_SUPPORTED: i32 = 0x8007_0032u32 as i32;

#[derive(Clone)]
enum Source {
    /// A provider (the game's, or `run`'s): (provider, its context).
    Provider(Provider, usize),
    /// Ours: the result bytes.
    Ours(Vec<u8>),
}

struct Call {
    source: Source,
    identity: usize,
    status: i32,
    size: usize,
    /// The provider's Cleanup has run: the call is over (XAsyncProvider.h, Cleanup).
    cleaned: bool,
}

static CALLS: Mutex<Option<HashMap<usize, Call>>> = Mutex::new(None);
static DONE: Condvar = Condvar::new();
static BEGUN: host::Counter = host::Counter::new("sys: async calls begun");

fn with<R>(f: impl FnOnce(&mut HashMap<usize, Call>) -> R) -> R {
    f(CALLS.lock().unwrap().get_or_insert_with(HashMap::new))
}

unsafe fn call(p: Provider, op: u32, block: *mut Block, ctx: usize, size: usize, buf: *mut c_void) -> i32 {
    let d = ProviderData { block, buffer_size: size, buffer: buf, context: ctx as *mut c_void };
    p(op, &d)
}

fn start(block: *mut Block, source: Source, identity: usize) {
    BEGUN.hit();
    with(|c| c.insert(block as usize, Call { source, identity, status: E_PENDING, size: 0, cleaned: false }));
}

/// Finish one of the runtime's own async calls now: `result` is what its Result returns.
pub(crate) unsafe fn finish(block: *mut Block, identity: *const u8, hr: i32, result: Vec<u8>) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let n = result.len();
    start(block, Source::Ours(result), identity as usize);
    complete(0, block, hr, n);
    S_OK
}

/// Take one of the runtime's own results into `out` (its Result function).
pub(crate) unsafe fn take(block: *mut Block, identity: *const u8, out: &mut [u8]) -> i32 {
    let mut used = 0;
    get_result(0, block, identity as *const c_void, out.len(), out.as_mut_ptr() as *mut c_void, &mut used)
}

/// The provider's Cleanup, once per call, whichever path reaches it first: completion with no
/// payload and no routine, the end of the completion routine, or XAsyncGetResult (after which,
/// the kit's header says, the block "is no longer associated with the operation"). A second
/// Cleanup would free the provider's context twice.
unsafe fn cleanup_once(p: Provider, block: *mut Block, ctx: usize) {
    let first = with(|c| c.get_mut(&(block as usize)).map_or(true, |x| !std::mem::replace(&mut x.cleaned, true)));
    if first {
        call(p, CLEANUP, block, ctx, 0, std::ptr::null_mut());
    }
}

struct Deliver {
    block: *mut Block,
    /// Cleanup to call after the completion routine (no result, or a failure).
    cleanup: Option<(Provider, usize)>,
}

unsafe extern "system" fn deliver(ctx: *mut c_void, _canceled: bool) {
    let d = Box::from_raw(ctx as *mut Deliver);
    if let Some(f) = (*d.block).callback {
        f(d.block);
    }
    if let Some((p, c)) = d.cleanup {
        cleanup_once(p, d.block, c);
    }
}

unsafe extern "system" fn do_work(ctx: *mut c_void, canceled: bool) {
    let block = ctx as *mut Block;
    if canceled {
        complete(0, block, E_ABORT, 0);
        return;
    }
    let src = with(|c| c.get(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.source.clone()));
    if let Some(Source::Provider(p, pc)) = src {
        let hr = call(p, DO_WORK, block, pc, 0, std::ptr::null_mut());
        if hr != E_PENDING {
            complete(0, block, hr, 0); // nothing if the provider completed it already
        }
    }
}

// Slot 3: XAsyncGetStatus(block, wait).
pub(crate) unsafe extern "system" fn get_status(_this: usize, block: *mut Block, wait: bool) -> i32 {
    let mut g = CALLS.lock().unwrap();
    loop {
        match g.get_or_insert_with(HashMap::new).get(&(block as usize)) {
            None => return E_INVALIDARG,
            Some(c) if c.status == E_PENDING && wait => g = DONE.wait(g).unwrap(),
            Some(c) => return c.status,
        }
    }
}

// Slot 4: XAsyncGetResultSize(block, out size).
pub(crate) unsafe extern "system" fn get_result_size(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    with(|c| match c.get(&(block as usize)) {
        None => E_INVALIDARG,
        Some(x) if x.status != S_OK => x.status,
        Some(x) => {
            if !out.is_null() {
                *out = x.size;
            }
            S_OK
        }
    })
}

// Slot 5: XAsyncCancel(block).
pub(crate) unsafe extern "system" fn cancel(_this: usize, block: *mut Block) {
    let src = with(|c| c.get(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.source.clone()));
    if let Some(Source::Provider(p, pc)) = src {
        call(p, CANCEL, block, pc, 0, std::ptr::null_mut());
    }
    complete(0, block, E_ABORT, 0);
}

unsafe extern "system" fn run_provider(op: u32, d: *const ProviderData) -> i32 {
    let d = &*d;
    match op {
        BEGIN => schedule(0, d.block, 0),
        DO_WORK => {
            let work: Work = std::mem::transmute(d.context);
            let hr = work(d.block);
            complete(0, d.block, hr, 0);
            hr
        }
        _ => S_OK,
    }
}

// Slot 6: XAsyncRun(block, work): the work on the block's queue's work port.
pub(crate) unsafe extern "system" fn run(_this: usize, block: *mut Block, work: Option<Work>) -> i32 {
    match work {
        Some(w) => begin(0, block, w as usize as *mut c_void, std::ptr::null(), std::ptr::null(), Some(run_provider)),
        None => E_INVALIDARG,
    }
}

// Slot 7: XAsyncBegin(block, context, identity, identity name, provider).
pub(crate) unsafe extern "system" fn begin(_this: usize, block: *mut Block, ctx: *mut c_void, identity: *const c_void, _name: *const i8, provider: Option<Provider>) -> i32 {
    let (Some(p), false) = (provider, block.is_null()) else { return E_INVALIDARG };
    start(block, Source::Provider(p, ctx as usize), identity as usize);
    let hr = call(p, BEGIN, block, ctx as usize, 0, std::ptr::null_mut());
    if hr < 0 {
        // A failed begin fails the call; no completion routine runs.
        with(|c| c.get_mut(&(block as usize)).filter(|x| x.status == E_PENDING).map(|x| x.status = hr));
        DONE.notify_all();
        return hr;
    }
    S_OK
}

// Slot 9: XAsyncSchedule(block, delay ms): the provider's do-work on the work port.
pub(crate) unsafe extern "system" fn schedule(_this: usize, block: *mut Block, delay_ms: u32) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let due = (delay_ms > 0).then(|| Instant::now() + Duration::from_millis(delay_ms as u64));
    tasks::submit_to((*block).queue, WORK, Item { ctx: block as usize, cb: do_work, due })
}

// Slot 10: XAsyncComplete(block, result, result size).
pub(crate) unsafe extern "system" fn complete(_this: usize, block: *mut Block, hr: i32, size: usize) {
    if hr == E_PENDING {
        return;
    }
    let src = with(|c| {
        let x = c.get_mut(&(block as usize)).filter(|x| x.status == E_PENDING)?;
        x.status = hr;
        x.size = if hr < 0 { 0 } else { size };
        Some((x.source.clone(), x.size))
    });
    let Some((src, size)) = src else { return };
    DONE.notify_all();
    let cleanup = match src {
        Source::Provider(p, pc) if size == 0 => Some((p, pc)),
        _ => None,
    };
    if (*block).callback.is_none() {
        if let Some((p, pc)) = cleanup {
            cleanup_once(p, block, pc);
        }
        return;
    }
    let d = Box::into_raw(Box::new(Deliver { block, cleanup })) as usize;
    if tasks::submit_to((*block).queue, COMPLETION, Item { ctx: d, cb: deliver, due: None }) != S_OK {
        deliver(d as *mut c_void, true); // the queue is gone: the routine runs here
    }
}

// Slot 11: XAsyncGetResult(block, identity, buffer size, buffer, out used).
pub(crate) unsafe extern "system" fn get_result(_this: usize, block: *mut Block, identity: *const c_void, size: usize, buf: *mut c_void, used: *mut usize) -> i32 {
    let got = with(|c| match c.get(&(block as usize)) {
        None => Err(E_INVALIDARG),
        Some(x) if x.status != S_OK => Err(x.status),
        Some(x) if !identity.is_null() && identity as usize != x.identity => Err(E_INVALIDARG),
        Some(x) if x.size > size => Err(E_NOT_SUFFICIENT_BUFFER),
        // A provider's payload, already taken: the block is no longer associated with the call.
        Some(x) if x.cleaned && x.size > 0 => Err(E_INVALIDARG),
        Some(x) => Ok((x.source.clone(), x.size)),
    });
    let (src, n) = match got {
        Ok(v) => v,
        Err(e) => return e,
    };
    if !used.is_null() {
        *used = n;
    }
    match src {
        Source::Ours(bytes) => {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
            S_OK
        }
        Source::Provider(p, pc) => {
            // No payload: the GDK's XAsyncGetResult page says the call returns E_NOT_SUPPORTED, and
            // there is nothing to ask the provider for (its context may already be cleaned up).
            let hr = if n == 0 { E_NOT_SUPPORTED } else { call(p, GET_RESULT, block, pc, size, buf) };
            cleanup_once(p, block, pc);
            hr
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, Ordering};

    static SEEN: AtomicI32 = AtomicI32::new(0);
    unsafe extern "system" fn done(b: *mut Block) {
        SEEN.store(get_status(0, b, false), Ordering::SeqCst);
    }
    static ID: u8 = 0;
    static FLAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    unsafe extern "system" fn flag(_: *mut Block) {
        FLAG.store(true, Ordering::SeqCst);
    }

    unsafe extern "system" fn provider(op: u32, d: *const ProviderData) -> i32 {
        let d = &*d;
        match op {
            BEGIN => schedule(0, d.block, 0),
            DO_WORK => {
                complete(0, d.block, S_OK, 4);
                S_OK
            }
            GET_RESULT => {
                *(d.buffer as *mut u32) = d.context as u32;
                S_OK
            }
            _ => S_OK,
        }
    }

    fn block(queue: usize) -> Block {
        Block { queue, context: std::ptr::null_mut(), callback: Some(done), internal: [0; 4] }
    }

    #[test]
    fn a_provider_call_runs_on_its_queue_and_gives_its_result() {
        unsafe {
            let mut q = 0;
            assert_eq!(tasks::create(0, 0, 3, &mut q), S_OK); // manual work, immediate completion
            let mut b = block(q);
            assert_eq!(begin(0, &mut b, 77 as *mut c_void, &ID as *const u8 as *const c_void, std::ptr::null(), Some(provider)), S_OK);
            assert_eq!(get_status(0, &mut b, false), E_PENDING);
            assert!(tasks::dispatch(0, q, 0, 0), "do-work is on the work port");
            assert_eq!(SEEN.load(Ordering::SeqCst), S_OK, "the completion routine ran, seeing it done");
            let mut n = 0;
            assert_eq!(get_result_size(0, &mut b, &mut n), S_OK);
            assert_eq!(n, 4);
            let (mut out, mut used) = (0u32, 0);
            assert_eq!(get_result(0, &mut b, std::ptr::null(), 4, &mut out as *mut u32 as *mut c_void, &mut used), S_OK);
            assert_eq!((out, used), (77, 4));
        }
    }

    // A provider whose call has no payload (XAsyncComplete with size 0), counting its ops.
    static EMPTY_RESULTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static EMPTY_CLEANUPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    unsafe extern "system" fn empty_provider(op: u32, d: *const ProviderData) -> i32 {
        let d = &*d;
        match op {
            BEGIN => schedule(0, d.block, 0),
            DO_WORK => {
                complete(0, d.block, S_OK, 0);
                S_OK
            }
            GET_RESULT => {
                EMPTY_RESULTS.fetch_add(1, Ordering::SeqCst);
                S_OK
            }
            CLEANUP => {
                EMPTY_CLEANUPS.fetch_add(1, Ordering::SeqCst);
                S_OK
            }
            _ => S_OK,
        }
    }
    unsafe extern "system" fn take_in_routine(b: *mut Block) {
        let mut used = 9;
        assert_eq!(get_result(0, b, std::ptr::null(), 0, std::ptr::null_mut(), &mut used), E_NOT_SUPPORTED);
        assert_eq!(used, 0);
    }

    /// A call with no payload: XAsyncGetResult answers E_NOT_SUPPORTED (the GDK's page), its
    /// provider's Cleanup runs once whether XAsyncGetResult comes after completion (no routine) or
    /// inside the completion routine, and the provider is never asked for a payload it does not have.
    #[test]
    fn a_call_with_no_payload_is_cleaned_up_once() {
        unsafe {
            for routine in [None, Some(take_in_routine as unsafe extern "system" fn(*mut Block))] {
                let (results, cleanups) = (EMPTY_RESULTS.load(Ordering::SeqCst), EMPTY_CLEANUPS.load(Ordering::SeqCst));
                let mut q = 0;
                assert_eq!(tasks::create(0, 0, 3, &mut q), S_OK); // manual work, immediate completion
                let mut b = Block { callback: routine, ..block(q) };
                assert_eq!(begin(0, &mut b, std::ptr::null_mut(), &ID as *const u8 as *const c_void, std::ptr::null(), Some(empty_provider)), S_OK);
                assert!(tasks::dispatch(0, q, 0, 0), "do-work is on the work port");
                let mut used = 9;
                assert_eq!(get_status(0, &mut b, false), S_OK);
                let again = get_result(0, &mut b, std::ptr::null(), 0, std::ptr::null_mut(), &mut used);
                assert_eq!((again, used), (E_NOT_SUPPORTED, 0), "the GDK's answer for no payload (routine {:?})", routine.is_some());
                assert_eq!(EMPTY_CLEANUPS.load(Ordering::SeqCst) - cleanups, 1, "one Cleanup (routine {:?})", routine.is_some());
                assert_eq!(EMPTY_RESULTS.load(Ordering::SeqCst) - results, 0, "no GetResult op for no payload");
            }
        }
    }

    /// A provider's payload is taken once: a second XAsyncGetResult is refused (the block is no
    /// longer associated with the call) and Cleanup is not run again.
    #[test]
    fn a_payload_is_taken_once() {
        unsafe {
            let mut q = 0;
            assert_eq!(tasks::create(0, 0, 3, &mut q), S_OK);
            let mut b = block(q);
            assert_eq!(begin(0, &mut b, 5 as *mut c_void, &ID as *const u8 as *const c_void, std::ptr::null(), Some(provider)), S_OK);
            assert!(tasks::dispatch(0, q, 0, 0));
            let (mut out, mut used) = (0u32, 0);
            assert_eq!(get_result(0, &mut b, std::ptr::null(), 4, &mut out as *mut u32 as *mut c_void, &mut used), S_OK);
            assert_eq!((out, used), (5, 4));
            assert_eq!(get_result(0, &mut b, std::ptr::null(), 4, &mut out as *mut u32 as *mut c_void, &mut used), E_INVALIDARG);
        }
    }

    #[test]
    fn our_own_calls_finish_at_once() {
        unsafe {
            // The process queue runs the routine on the thread pool: the block must outlive it.
            let b = Box::leak(Box::new(Block { callback: Some(flag), ..block(0) }));
            assert_eq!(finish(b, &ID, S_OK, 0x1234u64.to_le_bytes().to_vec()), S_OK);
            assert_eq!(get_status(0, b, true), S_OK);
            let mut out = [0u8; 8];
            assert_eq!(take(b, &ID, &mut out), S_OK);
            assert_eq!(u64::from_le_bytes(out), 0x1234);
            let other = 1u8;
            assert_eq!(take(b, &other, &mut out), E_INVALIDARG, "another call's Result is refused");
            let end = Instant::now() + Duration::from_secs(5);
            while !FLAG.load(Ordering::SeqCst) && Instant::now() < end {
                std::thread::yield_now();
            }
            assert!(FLAG.load(Ordering::SeqCst), "the completion routine ran on the process queue");
        }
    }
}
