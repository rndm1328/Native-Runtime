//! DirectStorage's objects as the game calls them: the factory, files, status arrays and
//! queues (exe: X-144, X-145, X-146), and requests (X-147, X-148), answered with positional
//! reads and decoding on worker threads. A request's completion is its arrival.
//!
//! The objects are COM-shaped: a method table pointer first. Slots the game is not known to
//! call stop by name.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::File;
use std::os::windows::ffi::OsStringExt;
use std::os::windows::fs::FileExt;
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::bcpack;
use host::inflate;

type Hr = i32;
const S_OK: Hr = 0;
const E_NOINTERFACE: Hr = 0x8000_4002u32 as i32;
const E_INVALIDARG: Hr = 0x8007_0057u32 as i32;
const E_FAIL: Hr = 0x8000_4005u32 as i32;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Guid(u32, u16, u16, [u8; 8]);

// exe: X-144 (the interfaces the game asks for).
pub const IID_FACTORY: Guid = Guid(0x62959d11, 0xd45f, 0x4884, [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae]);
pub const IID_FILE: Guid = Guid(0x43704f9f, 0x27c6, 0x4a9f, [0x88, 0x15, 0xd1, 0x65, 0x27, 0x89, 0x4d, 0xf4]);
pub const IID_STATUS: Guid = Guid(0xcd66d752, 0x2786, 0x44f7, [0x90, 0x70, 0xe2, 0xa6, 0xfd, 0xad, 0x3f, 0x1b]);
pub const IID_QUEUE: Guid = Guid(0x3c02cb0c, 0xc050, 0x4195, [0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5]);

/// Option word bits. exe: X-148 (bits 0 and 22 at the plain builder); X-343 (the streamer's
/// builder: chunk kinds 0-7 put the kind in bits 1-4, kinds 8-15 set bit 0, kinds 9 and 11-13 add
/// bits 5-7); X-344 (bit 21, a page-list destination).
const OPT_ZLIB: u64 = 1;
const OPT_PAGES: u64 = 1 << 21;
const OPT_MEMORY: u64 = 1 << 22;

/// The request as the game passes it, 0x48 bytes. exe: X-147.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub options: u64,
    pub dest: u64,
    pub dest_page_offset: u64,
    pub dest_size: u32,
    _pad0: u32,
    pub source: u64,
    pub offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    pub tag: u64,
    pub name: u64,
}

const _: () = assert!(std::mem::size_of::<Request>() == 0x48);

#[cfg(test)]
impl Request {
    pub(crate) fn to_page_list(options: u64, list: u64, page_offset: u64, dest_size: u32, source: u64, source_size: u32) -> Request {
        Request { options, dest: list, dest_page_offset: page_offset, dest_size, _pad0: 0, source, offset: 0, source_size, intermediate_size: 0, tag: 0, name: 0 }
    }
}

/// One request on the calling thread (tests).
#[cfg(test)]
pub(crate) fn run_now(r: &Request) -> Hr {
    run(r, &mut Vec::new())
}

// The method tables.

/// A method-table slot nobody has seen the game call.
macro_rules! slot_stop {
    ($name:literal) => {{
        // Goes on as E_NOTIMPL (a slot of the interface no call of the game's has reached).
        extern "system" fn f() -> Hr {
            crate::stub_called($name);
            host::stop!($name, 0x8000_4001u32 as Hr)
        }
        f as *const c_void
    }};
}

#[repr(C)]
struct Obj<T> {
    vtbl: *const [*const c_void; 16],
    refs: AtomicU32,
    inner: T,
}

fn make<T>(vtbl: &'static VTable, inner: T) -> *mut c_void {
    Box::into_raw(Box::new(Obj { vtbl: &vtbl.0, refs: AtomicU32::new(1), inner })).cast()
}

/// # Safety: `this` is an `Obj<T>` we made.
unsafe fn obj<'a, T>(this: *mut c_void) -> &'a Obj<T> {
    unsafe { &*this.cast::<Obj<T>>() }
}

struct VTable([*const c_void; 16]);
unsafe impl Sync for VTable {}
unsafe impl Send for VTable {}

/// A method table through the call listener (`host::listen_table`).
fn listened(name: &str, v: [*const c_void; 16]) -> VTable {
    let mut u = v.map(|p| p as usize);
    host::listen_table(name, &mut u);
    VTable(u.map(|p| p as *const c_void))
}

extern "system" fn query<T>(this: *mut c_void, _riid: *const Guid, out: *mut *mut c_void) -> Hr {
    host::stub!("stream: QueryInterface on a DirectStorage object (answered with itself)");
    unsafe {
        (*this.cast::<Obj<T>>()).refs.fetch_add(1, Ordering::Relaxed);
        *out = this;
    }
    S_OK
}

extern "system" fn add_ref<T>(this: *mut c_void) -> u32 {
    unsafe { obj::<T>(this) }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut c_void) -> u32 {
    let left = unsafe { obj::<T>(this) }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        drop(unsafe { Box::from_raw(this.cast::<Obj<T>>()) });
    }
    left
}

// The factory. exe: X-144: +0x10 Release, +0x20 OpenFile, +0x28 CreateStatusArray,
// +0x40 the staging size, +0x50 CreateQueue.

struct Factory {
    staging: AtomicU32,
}

static FACTORY_VT: OnceLock<VTable> = OnceLock::new();
static FILE_VT: OnceLock<VTable> = OnceLock::new();
static STATUS_VT: OnceLock<VTable> = OnceLock::new();
static QUEUE_VT: OnceLock<VTable> = OnceLock::new();

fn factory_vt() -> &'static VTable {
    FACTORY_VT.get_or_init(|| {
        listened("dstorage factory", [
            query::<Factory> as *const c_void,
            add_ref::<Factory> as *const c_void,
            release::<Factory> as *const c_void,
            slot_stop!("stream: DirectStorage factory slot +0x18"),
            open_file as *const c_void,
            create_status_array as *const c_void,
            slot_stop!("stream: DirectStorage factory slot +0x30"),
            slot_stop!("stream: DirectStorage factory slot +0x38"),
            set_staging_size as *const c_void,
            slot_stop!("stream: DirectStorage factory slot +0x48"),
            create_queue as *const c_void,
            slot_stop!("stream: DirectStorage factory slot +0x58"),
            slot_stop!("stream: DirectStorage factory slot +0x60"),
            slot_stop!("stream: DirectStorage factory slot +0x68"),
            slot_stop!("stream: DirectStorage factory slot +0x70"),
            slot_stop!("stream: DirectStorage factory slot +0x78"),
        ])
    })
}

/// `DStorageGetFactory(riid, out)`. exe: X-144.
pub extern "system" fn get_factory(riid: *const Guid, out: *mut *mut c_void) -> Hr {
    if riid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    if unsafe { *riid } != IID_FACTORY {
        host::log!("stream: DStorageGetFactory asked for {:?}", unsafe { *riid });
        return E_NOINTERFACE;
    }
    unsafe { *out = make(factory_vt(), Factory { staging: AtomicU32::new(0) }) };
    S_OK
}

extern "system" fn set_staging_size(this: *mut c_void, bytes: u32) -> Hr {
    // The console's staging buffer bounds compressed bytes in flight; ours reads straight into
    // each worker's own buffer, so the figure is kept and logged only.
    unsafe { obj::<Factory>(this) }.inner.staging.store(bytes, Ordering::Relaxed);
    host::log!("stream: DirectStorage staging size {bytes} bytes (kept, not used)");
    S_OK
}

// Files.

pub struct DsFile {
    file: File,
    /// The file's name (the pending-request dump).
    path: String,
    /// The identity a repeated request is told by.
    id: u64,
    /// A pack of stored ray-tracing structures (`*_bvh*`): counted apart for gate 3, since
    /// they stream through the pool and its budget even when `rt` rebuilds from descriptions.
    bvh: bool,
}

static BVH_REQUESTS: host::Counter = host::Counter::new("stream: requests from stored ray-tracing structure packs");
static BVH_BYTES: host::Counter = host::Counter::new("stream: bytes read from stored ray-tracing structure packs");

fn file_vt() -> &'static VTable {
    FILE_VT.get_or_init(|| {
        let mut v = [slot_stop!("stream: DirectStorage file slot past +0x20 (IDStorageFileX has five)"); 16];
        v[0] = query::<DsFile> as *const c_void;
        v[1] = add_ref::<DsFile> as *const c_void;
        v[2] = release::<DsFile> as *const c_void;
        // Console IDStorageFileX layout: IUnknown, then Close and GetHandle only.
        // The PC's IDStorageFile has GetFileInformation between them; the console's has not.
        v[3] = file_close as *const c_void;
        v[4] = file_handle as *const c_void;
        listened("dstorage file", v)
    })
}

/// The game's package paths, `G:\...`, are the game folder.
fn host_path(wide: &[u16]) -> PathBuf {
    let s = std::ffi::OsString::from_wide(wide).to_string_lossy().into_owned();
    match s.get(..3) {
        Some(p) if p.eq_ignore_ascii_case("g:\\") => host::paths::game_dir().join(&s[3..]),
        _ => {
            // ponytail: one rule here; host owns the full path rules once it has them.
            host::stub!("stream: a DirectStorage path outside G: opened as given");
            PathBuf::from(s)
        }
    }
}

static FILE_CLOSES: host::Counter = host::Counter::new("stream: DirectStorage files closed by the game (the handle kept until the last request on it and the last release)");

/// File +0x18 Close: requests in flight keep their reference, so the handle goes with the last
/// release; nothing new should come for the file (counted).
extern "system" fn file_close(_this: *mut c_void) {
    FILE_CLOSES.hit();
}

static HANDLES_REFUSED: host::Counter = host::Counter::new("stream: DirectStorage GetHandle calls whose duplicate handle could not be made (null given)");

/// File +0x20 GetHandle: returns a new Win32 handle to the file for the caller to close via
/// `CloseHandle`, so a duplicate of ours: the game closing it never closes the file our reads use.
extern "system" fn file_handle(this: *mut c_void) -> *mut c_void {
    use std::os::windows::io::IntoRawHandle;
    match unsafe { obj::<DsFile>(this) }.inner.file.try_clone() {
        Ok(f) => f.into_raw_handle(),
        Err(_) => {
            HANDLES_REFUSED.hit();
            std::ptr::null_mut()
        }
    }
}

extern "system" fn open_file(_this: *mut c_void, path: *const u16, riid: *const Guid, out: *mut *mut c_void) -> Hr {
    if path.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() && unsafe { *riid } != IID_FILE {
        return E_NOINTERFACE;
    }
    let wide = unsafe {
        let mut n = 0;
        while *path.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(path, n)
    };
    let p = host_path(wide);
    let bvh = p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("_bvh"));
    static NEXT_ID: AtomicU32 = AtomicU32::new(1);
    match File::open(&p) {
        Ok(file) => {
            unsafe { *out = make(file_vt(), DsFile { file, path: p.to_string_lossy().into_owned(), id: u64::from(NEXT_ID.fetch_add(1, Ordering::Relaxed)), bvh }) };
            // Lane A's archive record (VICTORY_ARCHIVE_LOG=1; .rpf paths only): the file object
            // the game passes as a request's source is the handle.
            host::archlog::first_open("DirectStorage OpenFile", &p.to_string_lossy(), true, 0);
            host::archlog::open("dstorage", &p.to_string_lossy(), unsafe { *out } as usize, true, 0);
            S_OK
        }
        Err(e) => {
            host::log!("stream: DirectStorage OpenFile {}: {e}", p.display());
            let hr = e.raw_os_error().map_or(E_FAIL, |c| (0x8007_0000u32 | (c as u32 & 0xffff)) as i32);
            host::archlog::first_open("DirectStorage OpenFile", &p.to_string_lossy(), false, hr as u32);
            host::archlog::open("dstorage", &p.to_string_lossy(), 0, false, hr as u32);
            hr
        }
    }
}

// Status arrays. exe: X-146: +0x10 Release, +0x18 IsComplete(index).

pub struct StatusArray {
    done: Vec<AtomicBool>,
    hr: Vec<AtomicI32>,
    /// Per entry, how many statuses the game has enqueued on it: a status sets its entry only
    /// while it is the last one enqueued there, so an older batch's completion never marks a
    /// newer batch's entry done early (the game puts every batch of a queue on entry 0).
    generation: Vec<AtomicU64>,
}

fn status_vt() -> &'static VTable {
    STATUS_VT.get_or_init(|| {
        let mut v = [slot_stop!("stream: DirectStorage status array slot past +0x20"); 16];
        v[0] = query::<Arc<StatusArray>> as *const c_void;
        v[1] = add_ref::<Arc<StatusArray>> as *const c_void;
        v[2] = release::<Arc<StatusArray>> as *const c_void;
        v[3] = is_complete as *const c_void;
        v[4] = get_hresult as *const c_void;
        listened("dstorage status array", v)
    })
}

extern "system" fn create_status_array(_this: *mut c_void, capacity: u32, _name: *const u8, riid: *const Guid, out: *mut *mut c_void) -> Hr {
    if out.is_null() || capacity == 0 {
        return E_INVALIDARG;
    }
    if !riid.is_null() && unsafe { *riid } != IID_STATUS {
        return E_NOINTERFACE;
    }
    let n = capacity as usize;
    // A fresh entry reads as complete with no error, as nothing is pending on it.
    let arr = StatusArray {
        done: (0..n).map(|_| AtomicBool::new(true)).collect(),
        hr: (0..n).map(|_| AtomicI32::new(S_OK)).collect(),
        generation: (0..n).map(|_| AtomicU64::new(0)).collect(),
    };
    unsafe { *out = make(status_vt(), Arc::new(arr)) };
    S_OK
}

extern "system" fn is_complete(this: *mut c_void, index: u32) -> u32 {
    let a = &unsafe { obj::<Arc<StatusArray>>(this) }.inner;
    a.done.get(index as usize).map_or(1, |d| u32::from(d.load(Ordering::Acquire)))
}

extern "system" fn get_hresult(this: *mut c_void, index: u32) -> Hr {
    host::stub!("stream: DirectStorage status array +0x20 (no call to it was found in the exe)");
    crate::stub_called("DirectStorage status array +0x20 (GetHResult)");
    let a = &unsafe { obj::<Arc<StatusArray>>(this) }.inner;
    a.hr.get(index as usize).map_or(E_INVALIDARG, |h| h.load(Ordering::Acquire))
}

// Queues. exe: X-145: +0x18 EnqueueRequest, +0x20 EnqueueStatus, +0x30 Submit, +0x40 at
// destroy (taken as Close), +0x10 Release.

/// What the queue still waits on: requests in enqueue order, by sequence number.
struct Order {
    next: u64,
    /// Every request below this has finished.
    low: u64,
    /// Finished requests at or above `low`.
    above: BTreeSet<u64>,
    /// Statuses waiting for every request before their sequence number: (sequence, array,
    /// entry, the entry's generation when enqueued).
    statuses: VecDeque<(u64, Arc<StatusArray>, u32, u64)>,
    /// The first failure since the last status, reported by the next one.
    failed: Hr,
    /// Archive reads on record (host::archlog), by sequence: told when their status is set.
    logged: BTreeMap<u64, u64>,
    /// Every request not finished: its description, when enqueued, when submitted.
    open: BTreeMap<u64, (Request, std::time::Instant, Option<std::time::Instant>)>,
    /// Fences to signal once every request before their sequence number has finished:
    /// (sequence, the game's fence object, held by a reference, value).
    signals: VecDeque<(u64, usize, u64)>,
    /// Cancels: requests enqueued before the first number whose tag & mask == value finish
    /// without running, E_ABORT.
    cancels: Vec<(u64, u64, u64)>,
}

pub struct Queue {
    /// (sequence, request, its archive record number or 0). Locked before `order` (enqueue).
    pending: Arc<Mutex<Vec<(u64, Request, u64)>>>,
    order: Arc<Mutex<Order>>,
    /// The priority the game made the queue with (-1 low, 0 normal, 1 high, 2 realtime): the
    /// only place the console's storage takes one. Counted with each request; the workers do
    /// not order by it.
    priority: i8,
}

/// The description a queue is made from: where its requests come from (0 a file, 1 memory),
/// how many it holds, its priority and an optional name. These are its first 24 bytes; the
/// newer of the factory's two calls (the one the game uses) takes a description with an
/// options word after them, which is not read.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const u8,
}
const _: () = {
    assert!(std::mem::size_of::<QueueDesc>() == 24);
    assert!(std::mem::offset_of!(QueueDesc, source_type) == 0);
    assert!(std::mem::offset_of!(QueueDesc, capacity) == 8);
    assert!(std::mem::offset_of!(QueueDesc, priority) == 10);
    assert!(std::mem::offset_of!(QueueDesc, name) == 16);
};

/// By the queue's priority: low, normal, high, realtime, and any other value.
static REQUESTS_BY_PRIORITY: [host::Counter; 5] = [
    host::Counter::new("stream: DirectStorage requests on a low-priority queue"),
    host::Counter::new("stream: DirectStorage requests on a normal-priority queue"),
    host::Counter::new("stream: DirectStorage requests on a high-priority queue"),
    host::Counter::new("stream: DirectStorage requests on a realtime-priority queue"),
    host::Counter::new("stream: DirectStorage requests on a queue of a priority outside low to realtime"),
];
static SOURCE_BYTES_BY_PRIORITY: [host::Counter; 5] = [
    host::Counter::new("stream: DirectStorage source bytes asked on a low-priority queue"),
    host::Counter::new("stream: DirectStorage source bytes asked on a normal-priority queue"),
    host::Counter::new("stream: DirectStorage source bytes asked on a high-priority queue"),
    host::Counter::new("stream: DirectStorage source bytes asked on a realtime-priority queue"),
    host::Counter::new("stream: DirectStorage source bytes asked on a queue of a priority outside low to realtime"),
];
/// The counters' index of a queue priority.
fn priority_index(p: i8) -> usize {
    if (-1..=2).contains(&p) { (p + 1) as usize } else { 4 }
}

fn queue_vt() -> &'static VTable {
    QUEUE_VT.get_or_init(|| {
        let mut v = [slot_stop!("stream: DirectStorage queue slot past +0x40"); 16];
        v[0] = query::<Queue> as *const c_void;
        v[1] = add_ref::<Queue> as *const c_void;
        v[2] = release::<Queue> as *const c_void;
        v[3] = enqueue_request as *const c_void;
        v[4] = enqueue_status as *const c_void;
        // DirectStorage's order: EnqueueSignal, Submit, CancelRequestsWithTag.
        v[5] = enqueue_signal as *const c_void;
        v[6] = submit as *const c_void;
        v[7] = cancel_with_tag as *const c_void;
        v[8] = close as *const c_void;
        listened("dstorage queue", v)
    })
}

extern "system" fn create_queue(_this: *mut c_void, desc: *const c_void, riid: *const Guid, out: *mut *mut c_void) -> Hr {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if !riid.is_null() && unsafe { *riid } != IID_QUEUE {
        return E_NOINTERFACE;
    }
    // The description is read for the log and the counts only (no description: normal).
    let priority = match unsafe { (desc as *const QueueDesc).as_ref() } {
        Some(d) => {
            let name = if d.name.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(d.name.cast()) }.to_string_lossy().into_owned() };
            host::log!("stream: a DirectStorage queue made: source type {} (0 file, 1 memory), capacity {}, priority {} (-1 low, 0 normal, 1 high, 2 realtime), name {name:?}", d.source_type, d.capacity, d.priority);
            d.priority
        }
        None => {
            host::log!("stream: a DirectStorage queue made with no description (counted as normal priority)");
            0
        }
    };
    let order = Order { next: 0, low: 0, above: BTreeSet::new(), statuses: VecDeque::new(), failed: S_OK, logged: BTreeMap::new(), open: BTreeMap::new(), signals: VecDeque::new(), cancels: Vec::new() };
    let q = Queue { pending: Arc::new(Mutex::new(Vec::new())), order: Arc::new(Mutex::new(order)), priority };
    QUEUES.lock().unwrap().push((Arc::downgrade(&q.order), Arc::downgrade(&q.pending)));
    unsafe { *out = make(queue_vt(), q) };
    S_OK
}

extern "system" fn enqueue_request(this: *mut c_void, req: *const Request) {
    let q = &unsafe { obj::<Queue>(this) }.inner;
    let r = unsafe { *req };
    REQUESTS_BY_PRIORITY[priority_index(q.priority)].hit();
    SOURCE_BYTES_BY_PRIORITY[priority_index(q.priority)].add(u64::from(r.source_size));
    let mut log = 0;
    if r.options & OPT_MEMORY == 0 && r.source != 0 {
        if host::archlog::name(r.source as usize).is_some() {
            log = host::archlog::read("dstorage", r.source as usize, Some(r.offset), u64::from(r.source_size), r.dest as usize, unsafe { windows::Win32::System::Threading::GetCurrentThreadId() });
        }
        let f = &unsafe { obj::<DsFile>(r.source as *mut c_void) }.inner;
        note_request(f.id, r.offset, u64::from(r.source_size));
        // The file is held until the request finishes (the game may release it meanwhile).
        add_ref::<DsFile>(r.source as *mut c_void);
        if f.bvh {
            BVH_REQUESTS.hit();
            BVH_BYTES.add(u64::from(r.source_size));
        }
    }
    // The sequence is taken and the request made pending under the pending lock: a Submit on
    // another thread between the two would leave the request for a later Submit while a status
    // enqueued after it already waits on it (the game then waits on that status for good).
    let mut pending = q.pending.lock().unwrap_or_else(|e| e.into_inner());
    let seq = {
        let mut o = q.order.lock().unwrap_or_else(|e| e.into_inner());
        o.next += 1;
        let s = o.next - 1;
        if log != 0 {
            o.logged.insert(s, log);
        }
        o.open.insert(s, (r, std::time::Instant::now(), None));
        s
    };
    pending.push((seq, r, log));
    if ENQUEUED.hit() == 1 {
        host::meter::boot("the first DirectStorage request enqueued");
    }
}

extern "system" fn enqueue_status(this: *mut c_void, array: *mut c_void, index: u32) {
    let q = &unsafe { obj::<Queue>(this) }.inner;
    let a = unsafe { obj::<Arc<StatusArray>>(array) }.inner.clone();
    let Some(gen) = a.generation.get(index as usize) else {
        host::log!("stream: a DirectStorage status enqueued on entry {index} of an array of {}", a.done.len());
        return;
    };
    // Under the queue's order lock, so the entry, its generation and `at` agree with the requests
    // enqueued before it.
    let mut o = q.order.lock().unwrap_or_else(|e| e.into_inner());
    let g = gen.fetch_add(1, Ordering::AcqRel) + 1;
    a.done[index as usize].store(false, Ordering::Release);
    let at = o.next;
    o.statuses.push_back((at, a, index, g));
    STATUSES.hit();
    settle(&mut o);
}

static SIGNALS: host::Counter = host::Counter::new("stream: DirectStorage fence signals enqueued (signalled once every earlier request has finished)");
static CANCELS: host::Counter = host::Counter::new("stream: DirectStorage cancels by tag");
static CANCELLED: host::Counter = host::Counter::new("stream: DirectStorage requests cancelled by tag (finished unrun, E_ABORT)");
const E_ABORT: Hr = 0x8000_4004u32 as Hr;

/// Queue +0x28 EnqueueSignal(fence, value): the game's fence (gfx's object: slot 1 AddRef,
/// 2 Release, 10 Signal) signalled on the processor once everything enqueued before it is
/// done, in queue order with the statuses.
extern "system" fn enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    if fence.is_null() {
        host::log!("stream: a DirectStorage signal on no fence");
        return;
    }
    let q = &unsafe { obj::<Queue>(this) }.inner;
    unsafe { com_call::<extern "system" fn(*mut c_void) -> u32>(fence, 1)(fence) };
    let mut o = q.order.lock().unwrap_or_else(|e| e.into_inner());
    let at = o.next;
    o.signals.push_back((at, fence as usize, value));
    SIGNALS.hit();
    settle(&mut o);
}

/// Queue +0x38 CancelRequestsWithTag(mask, value): requests enqueued so far whose tag & mask is
/// value and that have not run finish unrun, reported E_ABORT by their statuses.
extern "system" fn cancel_with_tag(this: *mut c_void, mask: u64, value: u64) {
    let q = &unsafe { obj::<Queue>(this) }.inner;
    let mut o = q.order.lock().unwrap_or_else(|e| e.into_inner());
    let before = o.next;
    o.cancels.push((before, mask, value));
    CANCELS.hit();
}

/// Slot `k` of a COM object's table.
///
/// # Safety
/// `obj` is a live COM object whose slot `k` has type `F`.
unsafe fn com_call<F: Copy>(obj: *mut c_void, k: usize) -> F {
    unsafe { std::mem::transmute_copy(&*(*(obj as *const *const *const c_void)).add(k)) }
}

extern "system" fn submit(this: *mut c_void) {
    let q = &unsafe { obj::<Queue>(this) }.inner;
    let batch = std::mem::take(&mut *q.pending.lock().unwrap_or_else(|e| e.into_inner()));
    {
        let now = std::time::Instant::now();
        let mut o = q.order.lock().unwrap_or_else(|e| e.into_inner());
        for (seq, ..) in &batch {
            if let Some(x) = o.open.get_mut(seq) {
                x.2 = Some(now);
            }
        }
    }
    let w = workers();
    let mut jobs = w.jobs.lock().unwrap_or_else(|e| e.into_inner());
    for (seq, r, log) in batch {
        jobs.push_back(Job::Request { seq, req: r, order: q.order.clone(), log });
    }
    drop(jobs);
    w.ready.notify_all();
}

extern "system" fn close(this: *mut c_void) {
    let q = &unsafe { obj::<Queue>(this) }.inner;
    let n = q.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    if n > 0 {
        // Submitted now: their bytes land and the statuses after them settle, never left pending.
        CLOSED_PENDING.add(n as u64);
        submit(this);
    }
}

/// A status at `at` set while a request before it is still open (an independent check of
/// `low`, from the open requests).
fn status_early(at: u64, open: &BTreeMap<u64, (Request, std::time::Instant, Option<std::time::Instant>)>) -> Option<String> {
    open.range(..at).next().map(|(&seq, _)| format!("the status after request {} set while request {seq} is open", at.wrapping_sub(1)))
}

/// Statuses whose requests have all finished become complete, in queue order.
fn settle(o: &mut Order) {
    while o.above.first() == Some(&o.low) {
        o.above.pop_first();
        o.low += 1;
    }
    while o.statuses.front().is_some_and(|s| s.0 <= o.low) {
        let (at, a, i, g) = o.statuses.pop_front().unwrap();
        contract!("stream: a DirectStorage status is set only once every request before it has finished", status_early(at, &o.open));
        if a.generation[i as usize].load(Ordering::Acquire) == g {
            a.hr[i as usize].store(o.failed, Ordering::Release);
            a.done[i as usize].store(true, Ordering::Release);
            if STATUSES_SET.hit() == 1 {
                host::meter::boot("the first DirectStorage status set");
            }
        } else {
            // The game enqueued a newer status on this entry: that one sets it, when its own
            // requests are done (the older batch's are done by then too: queue order).
            SUPERSEDED.hit();
        }
        // The archive reads this status covers: the game can see them from now on.
        let covered: Vec<u64> = o.logged.range(..at).map(|(&s, _)| s).collect();
        for s in covered {
            let n = o.logged.remove(&s).unwrap();
            host::archlog::settled(n, &format!("status array slot {i} set (hr {:#x})", o.failed));
        }
        o.failed = S_OK;
    }
    while o.signals.front().is_some_and(|s| s.0 <= o.low) {
        let (_, fence, value) = o.signals.pop_front().unwrap();
        let fence = fence as *mut c_void;
        unsafe {
            let hr = com_call::<extern "system" fn(*mut c_void, u64) -> Hr>(fence, 10)(fence, value);
            if hr < 0 {
                host::log!("stream: a DirectStorage fence signal to {value} failed: {hr:#x}");
            }
            com_call::<extern "system" fn(*mut c_void) -> u32>(fence, 2)(fence);
        }
    }
}

// Workers: one request a thread, half as many threads as the processor has, at normal
// priority (the console's DirectStorage does not run below the title: below normal, a batch the
// game waits on sat behind the game's busy threads until Windows' starvation boost, seconds).
// Requests go first; stream tasks (conversions) take at most half the workers, so a request
// never waits behind them for a worker.

enum Job {
    /// `log`: the request's archive record number (host::archlog), 0 for none.
    Request { seq: u64, req: Request, order: Arc<Mutex<Order>>, log: u64 },
    /// Other stream work kept off the game's threads (used by worker-pool tests; production
    /// texture conversions run on the dedicated `TexWorkers` pool).
    #[cfg_attr(not(test), allow(dead_code))]
    Task(Box<dyn FnOnce() + Send>),
}

/// Runs `f` on a stream worker.
#[cfg(test)]
pub(crate) fn on_worker(f: Box<dyn FnOnce() + Send>) {
    let w = workers();
    w.jobs.lock().unwrap().push_back(Job::Task(f));
    w.ready.notify_one();
}

/// Maximum queued texture sends a `stream tex-conv` worker coalesces per dequeue (bounds
/// per-worker in-flight staging while amortizing `wire_lock!(task)` up to 32x during bursts).
pub(crate) const TEX_DEQUEUE_MAX: usize = 32;
/// Maximum queued urgent window-page copies an urgent worker coalesces per dequeue.
pub(crate) const URGENT_DEQUEUE_MAX: usize = 32;
/// Minimum burst size a single worker absorbs before splitting across sibling workers (avoids
/// waking 4 workers to fight over `wire_lock` for 1-page / 1-send batches when off-lock work is
/// ~3-5 us per item while contended lock waits cost ~100-200 us).
pub(crate) const COALESCE_MIN_CHUNK: usize = 8;

/// Adaptive dequeue batch size: keeps full worker parallelism on small bursts (`1` each when
/// `queued <= workers`) and coalesces up to `max_batch` items per worker turn when a backlog forms.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn dequeue_batch_size(queued: usize, workers: usize, max_batch: usize) -> usize {
    queued.div_ceil(workers.max(1)).clamp(1, max_batch.max(1))
}

/// Lock-amortizing dequeue batch size: absorbs small bursts up to `min_chunk` on one worker so
/// sibling workers don't stampede `wire_lock` with 1-2 item batches, then scales evenly across
/// `workers` up to `max_batch` once a larger backlog forms.
pub(crate) fn coalesce_batch_size(queued: usize, min_chunk: usize, workers: usize, max_batch: usize) -> usize {
    let min_c = min_chunk.max(1);
    let max_b = max_batch.max(min_c);
    if queued <= min_c {
        queued.max(1)
    } else {
        queued.div_ceil(workers.max(1)).clamp(min_c, max_b)
    }
}

static TEX_BATCHES_RUN: host::Counter = host::Counter::new("stream: texture conversion batches run on tex-conv workers");
static TEX_SENDS_PROCESSED: host::Counter = host::Counter::new("stream: texture sends processed on tex-conv workers");
static URGENT_BATCHES_RUN: host::Counter = host::Counter::new("stream: urgent window-copy batches run on urgent workers");
static URGENT_PAGES_PROCESSED: host::Counter = host::Counter::new("stream: urgent window-copy items processed on urgent workers");

enum TexItem {
    Send((u64, u64, u64, u64)),
    #[cfg(test)]
    Test(Box<dyn FnOnce() + Send>),
}

static TEX_QUEUE_DEDUP: host::Counter = host::Counter::new("stream: superseded texture sends pruned in tex-conv queue before taking wire_lock");

struct TexQueueState {
    /// High-priority sends triggered directly by `describe_texture()` (actively bound textures).
    priority: VecDeque<(u64, u64, u64, u64)>,
    /// Speculative background sends triggered by `arrived_batch` / `on_pool_batch`.
    normal: VecDeque<TexItem>,
    /// Latest queued ticket per `range` id so superseded sends are skipped before `wire_lock`.
    latest: std::collections::HashMap<u64, u64>,
}

/// Dedicated 4-thread below-normal-priority worker pool for background streamed texture
/// conversions (`convert_batch`), isolated from both the DirectStorage I/O/decompression workers
/// (`stream worker 0..N`) and latency-critical window-copy workers (`stream urgent 0..3`).
/// Separates description-triggered priority sends from speculative background arrivals, prunes
/// superseded range tickets off-lock, and coalesces up to `TEX_DEQUEUE_MAX` sends on dequeue.
struct TexWorkers {
    sends: Mutex<TexQueueState>,
    ready: Condvar,
    n: usize,
}

static TEX_WORKERS: OnceLock<&'static TexWorkers> = OnceLock::new();

#[cfg(test)]
pub(crate) fn task_workers() -> usize {
    tex_workers().n
}

fn tex_workers() -> &'static TexWorkers {
    TEX_WORKERS.get_or_init(|| {
        let n = 4usize;
        let t: &'static TexWorkers = Box::leak(Box::new(TexWorkers {
            sends: Mutex::new(TexQueueState {
                priority: VecDeque::new(),
                normal: VecDeque::new(),
                latest: std::collections::HashMap::new(),
            }),
            ready: Condvar::new(),
            n,
        }));
        for k in 0..n {
            std::thread::Builder::new()
                .name(format!("stream tex-conv {k}"))
                .spawn(move || {
                    unsafe {
                        let _ = windows::Win32::System::Threading::SetThreadPriority(
                            windows::Win32::System::Threading::GetCurrentThread(),
                            windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                        );
                    }
                    crate::wire::set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL.0);
                    loop {
                        enum Deq {
                            Sends(Vec<(u64, u64, u64, u64)>, bool),
                            #[cfg(test)]
                            Test(Box<dyn FnOnce() + Send>),
                        }
                        let work = {
                            let mut q = t.sends.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(first) = q.priority.pop_front() {
                                    if q.latest.get(&first.0).is_some_and(|&lt| first.3 < lt) {
                                        TEX_QUEUE_DEDUP.hit();
                                        continue;
                                    }
                                    let take = coalesce_batch_size(q.priority.len() + 1, COALESCE_MIN_CHUNK, t.n, TEX_DEQUEUE_MAX);
                                    let mut out = Vec::with_capacity(take);
                                    out.push(first);
                                    while out.len() < take {
                                        let Some(item) = q.priority.pop_front() else { break };
                                        if q.latest.get(&item.0).is_some_and(|&lt| item.3 < lt) {
                                            TEX_QUEUE_DEDUP.hit();
                                            continue;
                                        }
                                        out.push(item);
                                    }
                                    if q.priority.is_empty() && q.normal.is_empty() {
                                        q.latest.clear();
                                    }
                                    break Deq::Sends(out, true);
                                }
                                match q.normal.pop_front() {
                                    Some(TexItem::Send(first)) => {
                                        if q.latest.get(&first.0).is_some_and(|&lt| first.3 < lt) {
                                            TEX_QUEUE_DEDUP.hit();
                                            continue;
                                        }
                                        let take = coalesce_batch_size(q.normal.len() + 1, COALESCE_MIN_CHUNK, t.n, TEX_DEQUEUE_MAX);
                                        let mut out = Vec::with_capacity(take);
                                        out.push(first);
                                        while out.len() < take && matches!(q.normal.front(), Some(TexItem::Send(_))) {
                                            if let Some(TexItem::Send(item)) = q.normal.pop_front() {
                                                if q.latest.get(&item.0).is_some_and(|&lt| item.3 < lt) {
                                                    TEX_QUEUE_DEDUP.hit();
                                                    continue;
                                                }
                                                out.push(item);
                                            }
                                        }
                                        if q.priority.is_empty() && q.normal.is_empty() {
                                            q.latest.clear();
                                        }
                                        break Deq::Sends(out, false);
                                    }
                                    #[cfg(test)]
                                    Some(TexItem::Test(f)) => break Deq::Test(f),
                                    None => {
                                        q.latest.clear();
                                        q = t.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                                    }
                                }
                            }
                        };
                        match work {
                            Deq::Sends(batch, priority) => {
                                TEX_BATCHES_RUN.hit();
                                TEX_SENDS_PROCESSED.add(batch.len() as u64);
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || crate::wire::convert_batch(batch, priority))).is_err() {
                                    PANICKED.hit();
                                }
                            }
                            #[cfg(test)]
                            Deq::Test(f) => {
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
                                    PANICKED.hit();
                                }
                            }
                        }
                    }
                })
                .expect("a stream tex-conv worker thread");
        }
        t
    })
}

enum UrgentItem {
    Page(crate::card::PagePlanCtx, (u32, u64, u32, u64, u64), std::time::Instant),
    #[cfg(test)]
    Test(Box<dyn FnOnce() + Send>, std::time::Instant),
}

struct UrgentQueueState {
    /// Bound-buffer / `WANTED` page copies that preempt speculative background arrivals.
    bound: VecDeque<(crate::card::PagePlanCtx, (u32, u64, u32, u64, u64), std::time::Instant)>,
    /// Speculative arrival page copies and test jobs.
    normal: VecDeque<UrgentItem>,
}

/// Dedicated 4-thread worker pool for latency-critical window copies (`convert_pages`) that
/// render submissions may wait on in `settle_window_copies`, kept completely isolated from slow
/// DirectStorage disk/zlib/BCPack reads and texture detiling tasks. Always drains bound-priority
/// copies ahead of speculative arrivals and coalesces backlogged items from the same card.
struct UrgentWorkers {
    items: Mutex<UrgentQueueState>,
    ready: Condvar,
    n: usize,
}

static URGENT_WORKERS: OnceLock<&'static UrgentWorkers> = OnceLock::new();

fn urgent_workers() -> &'static UrgentWorkers {
    URGENT_WORKERS.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
        let n = (cpus / 2).clamp(4, 6);
        let u: &'static UrgentWorkers = Box::leak(Box::new(UrgentWorkers {
            items: Mutex::new(UrgentQueueState { bound: VecDeque::new(), normal: VecDeque::new() }),
            ready: Condvar::new(),
            n,
        }));
        for k in 0..n {
            std::thread::Builder::new()
                .name(format!("stream urgent {k}"))
                .spawn(move || {
                    crate::wire::set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0);
                    loop {
                        enum Deq {
                            Pages(crate::card::PagePlanCtx, Vec<(u32, u64, u32, u64, u64)>, std::time::Instant, bool),
                            #[cfg(test)]
                            Test(Box<dyn FnOnce() + Send>, std::time::Instant),
                        }
                        let work = {
                            let mut q = u.items.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some((ctx, first, enqueued)) = q.bound.pop_front() {
                                    let take = coalesce_batch_size(q.bound.len() + 1, COALESCE_MIN_CHUNK, u.n, URGENT_DEQUEUE_MAX);
                                    let mut batch = Vec::with_capacity(take);
                                    batch.push(first);
                                    while batch.len() < take
                                        && q.bound.front().is_some_and(|(next_ctx, ..)| next_ctx.same_card(&ctx))
                                    {
                                        if let Some((_, item, _)) = q.bound.pop_front() {
                                            batch.push(item);
                                        }
                                    }
                                    break Deq::Pages(ctx, batch, enqueued, true);
                                }
                                match q.normal.pop_front() {
                                    Some(UrgentItem::Page(ctx, first, enqueued)) => {
                                        let take = coalesce_batch_size(q.normal.len() + 1, COALESCE_MIN_CHUNK, u.n, URGENT_DEQUEUE_MAX);
                                        let mut batch = Vec::with_capacity(take);
                                        batch.push(first);
                                        while batch.len() < take
                                            && matches!(q.normal.front(), Some(UrgentItem::Page(next_ctx, ..)) if next_ctx.same_card(&ctx))
                                        {
                                            if let Some(UrgentItem::Page(_, item, _)) = q.normal.pop_front() {
                                                batch.push(item);
                                            }
                                        }
                                        break Deq::Pages(ctx, batch, enqueued, false);
                                    }
                                    #[cfg(test)]
                                    Some(UrgentItem::Test(f, enqueued)) => break Deq::Test(f, enqueued),
                                    None => {
                                        q = u.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                                    }
                                }
                            }
                        };
                        match work {
                            Deq::Pages(ctx, batch, enqueued, priority) => {
                                host::meter::count("stream: microseconds urgent window copies waited for a worker", enqueued.elapsed().as_micros() as u64, false);
                                URGENT_BATCHES_RUN.hit();
                                URGENT_PAGES_PROCESSED.add(batch.len() as u64);
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || crate::wire::convert_pages(ctx, batch, priority))).is_err() {
                                    PANICKED.hit();
                                }
                            }
                            #[cfg(test)]
                            Deq::Test(f, enqueued) => {
                                host::meter::count("stream: microseconds urgent window copies waited for a worker", enqueued.elapsed().as_micros() as u64, false);
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
                                    PANICKED.hit();
                                }
                            }
                        }
                    }
                })
                .expect("a stream urgent worker thread");
        }
        u
    })
}

/// Queue raw texture sends onto the dedicated `tex-conv` pool (outside `wire_lock`).
/// When `priority` is true (sends from `describe_texture()` for actively bound textures), items
/// preempt speculative background arrivals and wake multiple workers when needed.
pub(crate) fn enqueue_tex_sends(sends: Vec<(u64, u64, u64, u64)>, priority: bool) {
    if sends.is_empty() {
        return;
    }
    let t = tex_workers();
    let queued = {
        let mut q = t.sends.lock().unwrap_or_else(|e| e.into_inner());
        for s in sends {
            let entry = q.latest.entry(s.0).or_insert(0);
            if s.3 > *entry {
                *entry = s.3;
            }
            if priority {
                q.priority.push_back(s);
            } else {
                q.normal.push_back(TexItem::Send(s));
            }
        }
        q.priority.len() + q.normal.len()
    };
    if !priority && queued <= COALESCE_MIN_CHUNK {
        t.ready.notify_one();
    } else {
        t.ready.notify_all();
    }
}

/// Queue raw window-page copies onto the dedicated `urgent` pool (outside `wire_lock`).
/// When `priority` is true (buffer bind / `WANTED` fills), items preempt speculative arrivals
/// and wake all idle workers.
pub(crate) fn enqueue_urgent_pages(ctx: crate::card::PagePlanCtx, pages: Vec<(u32, u64, u32, u64, u64)>, priority: bool) {
    if pages.is_empty() {
        return;
    }
    let u = urgent_workers();
    let now = std::time::Instant::now();
    let queued = {
        let mut q = u.items.lock().unwrap_or_else(|e| e.into_inner());
        if priority {
            for p in pages {
                q.bound.push_back((ctx.clone(), p, now));
            }
        } else {
            for p in pages {
                q.normal.push_back(UrgentItem::Page(ctx.clone(), p, now));
            }
        }
        q.bound.len() + q.normal.len()
    };
    if !priority && queued <= COALESCE_MIN_CHUNK {
        u.ready.notify_one();
    } else {
        u.ready.notify_all();
    }
}

#[cfg(test)]
pub(crate) fn on_worker_batches(tasks: Vec<Box<dyn FnOnce() + Send>>, urgent: Vec<Box<dyn FnOnce() + Send>>) {
    if !tasks.is_empty() {
        let n = tasks.len();
        let t = tex_workers();
        {
            let mut q = t.sends.lock().unwrap_or_else(|e| e.into_inner());
            q.normal.extend(tasks.into_iter().map(TexItem::Test));
        }
        if n == 1 {
            t.ready.notify_one();
        } else {
            t.ready.notify_all();
        }
    }
    if !urgent.is_empty() {
        let n = urgent.len();
        let u = urgent_workers();
        let now = std::time::Instant::now();
        {
            let mut q = u.items.lock().unwrap_or_else(|e| e.into_inner());
            for f in urgent {
                q.normal.push_back(UrgentItem::Test(f, now));
            }
        }
        if n == 1 {
            u.ready.notify_one();
        } else {
            u.ready.notify_all();
        }
    }
}

struct Workers {
    jobs: Mutex<VecDeque<Job>>,
    ready: Condvar,
    n: usize,
}

/// Stream tasks running now (changed under the jobs lock).
static TASKS_RUNNING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The next job, under the jobs lock: the first request, else a task while fewer than half the
/// workers run tasks.
fn next_job(q: &mut VecDeque<Job>, n: usize) -> Option<Job> {
    let k = q
        .iter()
        .position(|j| matches!(j, Job::Request { .. }))
        .or_else(|| (TASKS_RUNNING.load(Ordering::Relaxed) < (n / 2).max(1)).then(|| q.iter().position(|j| matches!(j, Job::Task(_)))).flatten())?;
    let j = q.remove(k)?;
    if matches!(j, Job::Task(_)) {
        TASKS_RUNNING.fetch_add(1, Ordering::Relaxed);
    }
    Some(j)
}

static WORKERS: OnceLock<&'static Workers> = OnceLock::new();
/// Each worker's job now: (its queue's order, sequence, since); queue 0 a stream task.
static RUNNING: [Mutex<Option<(usize, u64, std::time::Instant)>>; 64] = [const { Mutex::new(None) }; 64];
/// Every queue made, for the pending-request dump.
static QUEUES: Mutex<Vec<(std::sync::Weak<Mutex<Order>>, std::sync::Weak<Mutex<Vec<(u64, Request, u64)>>>)>> = Mutex::new(Vec::new());
static ENQUEUED: host::Counter = host::Counter::new("stream: DirectStorage requests enqueued");
static FINISHED: host::Counter = host::Counter::new("stream: DirectStorage requests finished (arrived or failed)");
static STATUSES: host::Counter = host::Counter::new("stream: DirectStorage statuses enqueued");
static SUPERSEDED: host::Counter = host::Counter::new("stream: DirectStorage statuses whose entry the game enqueued again before they settled (the newer one sets it)");
static CLOSED_PENDING: host::Counter = host::Counter::new("stream: DirectStorage requests submitted at their queue's close (enqueued, never submitted)");
static STATUSES_SET: host::Counter = host::Counter::new("stream: DirectStorage statuses set complete");
static WORKER_HANDLES: OnceLock<Vec<std::thread::JoinHandle<()>>> = OnceLock::new();

#[inline]
fn filetime_us(ft: windows::Win32::Foundation::FILETIME) -> u64 {
    let ticks_100ns = (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime);
    ticks_100ns / 10
}

/// Cumulative on-core CPU time across all initialized DirectStorage stream workers
/// `(worker_count, user_us, kernel_us)`, sampled lock-free via `GetThreadTimes` at exit/report.
fn worker_cpu_us() -> Option<(usize, u64, u64)> {
    use windows::Win32::Foundation::{FILETIME, HANDLE};
    use windows::Win32::System::Threading::GetThreadTimes;
    let handles = WORKER_HANDLES.get()?;
    let (mut user_us, mut kernel_us) = (0u64, 0u64);
    for h in handles {
        let (mut created, mut exited, mut kernel, mut user) =
            (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        // SAFETY: `JoinHandle` stays alive for the lifetime of the leaked worker pool.
        if unsafe { GetThreadTimes(HANDLE(h.as_raw_handle()), &mut created, &mut exited, &mut kernel, &mut user) }.is_ok() {
            user_us = user_us.saturating_add(filetime_us(user));
            kernel_us = kernel_us.saturating_add(filetime_us(kernel));
        }
    }
    Some((handles.len(), user_us, kernel_us))
}

/// With the run's files (host::on_write: exit, stop, crash, stall): every DirectStorage request
/// not finished, by queue (file, offset, length, destination kind, compression, age, what it
/// waits on), and each worker's job. Tries the locks only (a stopped thread may hold one).
pub fn write_pending() {
    let now = std::time::Instant::now();
    let jobs = WORKERS.get().and_then(|w| w.jobs.try_lock().ok().map(|j| (j.len(), j.iter().filter(|x| matches!(x, Job::Request { .. })).count())));
    let tex_jobs = TEX_WORKERS.get().and_then(|t| t.sends.try_lock().ok().map(|j| j.priority.len() + j.normal.len()));
    let urgent_jobs = URGENT_WORKERS.get().and_then(|u| u.items.try_lock().ok().map(|j| j.bound.len() + j.normal.len()));
    host::log!(
        "PENDING stream: requests enqueued {}, finished {}; statuses enqueued {}, set {}; worker queue {}, tex queue {}, urgent queue {}",
        ENQUEUED.get(),
        FINISHED.get(),
        STATUSES.get(),
        STATUSES_SET.get(),
        jobs.map_or("locked".to_string(), |(n, r)| format!("{n} jobs ({r} requests)")),
        tex_jobs.map_or("idle".to_string(), |n| format!("{n} jobs")),
        urgent_jobs.map_or("idle".to_string(), |n| format!("{n} jobs"))
    );
    let wall_decode_us = DECODE_US.get();
    let plain_us = BY_CODEC[0][3].get();
    let bcpack_us: u64 = BY_CODEC[1..=7].iter().map(|c| c[3].get()).sum();
    let zlib_us = BY_CODEC[8][3].get();
    if wall_decode_us > 0 || BY_CODEC.iter().any(|c| c[0].get() > 0) {
        let plain_out_gb = BY_CODEC[0][2].get() as f64 / (1024.0 * 1024.0 * 1024.0);
        let bcpack_reqs: u64 = BY_CODEC[1..=7].iter().map(|c| c[0].get()).sum();
        let bcpack_out_gb: f64 = BY_CODEC[1..=7].iter().map(|c| c[2].get()).sum::<u64>() as f64 / (1024.0 * 1024.0 * 1024.0);
        let zlib_out_gb = BY_CODEC[8][2].get() as f64 / (1024.0 * 1024.0 * 1024.0);
        host::log!(
            "stream: decode wall by codec: total {:.2} s — zlib {:.2} s ({} reqs, {:.2} GiB out), BCPack {:.2} s ({} reqs, {:.2} GiB out), plain {:.2} s ({} reqs, {:.2} GiB out)",
            wall_decode_us as f64 / 1e6,
            zlib_us as f64 / 1e6,
            BY_CODEC[8][0].get(),
            zlib_out_gb,
            bcpack_us as f64 / 1e6,
            bcpack_reqs,
            bcpack_out_gb,
            plain_us as f64 / 1e6,
            BY_CODEC[0][0].get(),
            plain_out_gb,
        );
    }
    if let Some((n_workers, user_us, kernel_us)) = worker_cpu_us() {
        let total_cpu_s = user_us.saturating_add(kernel_us) as f64 / 1e6;
        host::log!(
            "stream: worker CPU time ({n_workers} workers): {total_cpu_s:.2} s (user {:.2} s, kernel {:.2} s) vs wall decode {:.2} s",
            user_us as f64 / 1e6,
            kernel_us as f64 / 1e6,
            wall_decode_us as f64 / 1e6,
        );
    }
    for (k, slot) in RUNNING.iter().enumerate() {
        if let Some((q, seq, since)) = slot.try_lock().ok().and_then(|g| *g) {
            let what = if q == 0 { "a stream task".to_string() } else { format!("request {seq} of queue {q:#x}") };
            host::log!("PENDING stream: worker {k} on {what} for {:.1} s", (now - since).as_secs_f64());
        }
    }
    let Ok(qs) = QUEUES.try_lock() else {
        return host::log!("PENDING stream: the queue list is locked");
    };
    for (order, pending) in qs.iter() {
        let Some(order) = order.upgrade() else { continue };
        let unsubmitted = pending.upgrade().and_then(|p| p.try_lock().ok().map(|p| p.len()));
        let Ok(o) = order.try_lock() else {
            host::log!("PENDING stream: queue {:#x} locked", Arc::as_ptr(&order) as usize);
            continue;
        };
        if o.open.is_empty() && o.statuses.is_empty() {
            continue;
        }
        let first_status = o.statuses.front().map_or("none".to_string(), |s| format!("at {}", s.0));
        host::log!(
            "PENDING stream: queue {:#x}: next {}, low {}, finished above low {}, statuses waiting {} (first {first_status}), not finished {}, enqueued but not submitted {}",
            Arc::as_ptr(&order) as usize,
            o.next,
            o.low,
            o.above.len(),
            o.statuses.len(),
            o.open.len(),
            unsubmitted.map_or("locked".to_string(), |n| n.to_string())
        );
        for (seq, (r, enq, sub)) in o.open.iter().take(64) {
            let source = if r.options & OPT_MEMORY != 0 {
                format!("memory {:#x}", r.source)
            } else if r.source != 0 {
                let f = &unsafe { obj::<DsFile>(r.source as *mut c_void) }.inner;
                format!("{} at {:#x}", f.path, r.offset)
            } else {
                "no source".to_string()
            };
            let dest = if r.options & OPT_PAGES != 0 { format!("page list {:#x} +{:#x}", r.dest, r.dest_page_offset & 0xffff) } else { format!("address {:#x}", r.dest) };
            let codec = if r.options & OPT_ZLIB != 0 { "zlib".to_string() } else if r.options >> 1 & 15 != 0 { format!("BCPack BC{}", r.options >> 1 & 15) } else { "plain".to_string() };
            let state = match sub {
                None => "enqueued, not submitted".to_string(),
                Some(t) => {
                    let on = RUNNING.iter().position(|s| s.try_lock().ok().is_some_and(|g| g.is_some_and(|(q, x, _)| q == Arc::as_ptr(&order) as usize && x == *seq)));
                    match on {
                        Some(k) => format!("running on worker {k} (submitted {:.1} s ago)", (now - *t).as_secs_f64()),
                        None => format!("submitted {:.1} s ago, waiting for a worker", (now - *t).as_secs_f64()),
                    }
                }
            };
            host::log!("PENDING stream:   request {seq}: {source}, {} -> {} bytes, {dest}, {codec}, options {:#x}, age {:.1} s, {state}", r.source_size, r.dest_size, r.options, (now - *enq).as_secs_f64());
        }
    }
}
static ARRIVALS: host::Counter = host::Counter::new("stream: requests arrived");
static ARRIVED_BYTES: host::Counter = host::Counter::new("stream: bytes arrived");
static FAILED: host::Counter = host::Counter::new("stream: requests failed");
static PANICKED: host::Counter = host::Counter::new("stream: requests whose work panicked (failed, the queue goes on)");
static REQUEST_BATCHES: host::Counter = host::Counter::new("stream: DirectStorage worker request mini-batches");

/// Maximum DirectStorage requests coalesced into one worker mini-batch during backlogs so
/// `wire::arrived_batch`, `urgent`, and `tex-conv` amortize `wire_lock` without delaying quiet bursts.
const DSTORAGE_BATCH_MAX: usize = 8;
const DSTORAGE_BATCH_MAX_BYTES: u64 = 1 << 20;

fn workers() -> &'static Workers {
    WORKERS.get_or_init(|| {
        let n = (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).max(2);
        let w: &'static Workers = Box::leak(Box::new(Workers { jobs: Mutex::new(VecDeque::new()), ready: Condvar::new(), n }));
        let mut handles = Vec::with_capacity(n);
        for k in 0..n {
            let handle = std::thread::Builder::new()
                .name(format!("stream worker {k}"))
                .spawn(move || {
                    crate::wire::set_thread_known_prio(windows::Win32::System::Threading::THREAD_PRIORITY_NORMAL.0);
                    let mut buf = Vec::new();
                    enum Work {
                        Task(Box<dyn FnOnce() + Send>),
                        Requests(Vec<(u64, Request, Arc<Mutex<Order>>, u64)>),
                    }
                    loop {
                        let work = {
                            let mut q = w.jobs.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(j) = next_job(&mut q, w.n) {
                                    match j {
                                        Job::Task(f) => {
                                            if let Some(slot) = RUNNING.get(k) {
                                                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((0, 0, std::time::Instant::now()));
                                            }
                                            break Work::Task(f);
                                        }
                                        Job::Request { seq, req, order, log } => {
                                            if let Some(slot) = RUNNING.get(k) {
                                                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((Arc::as_ptr(&order) as usize, seq, std::time::Instant::now()));
                                            }
                                            let rem = q.len();
                                            let target = if rem >= w.n {
                                                ((rem / w.n) + 1).min(DSTORAGE_BATCH_MAX)
                                            } else {
                                                1
                                            };
                                            let mut batch = Vec::with_capacity(target);
                                            let mut bytes = u64::from(req.dest_size);
                                            batch.push((seq, req, order, log));
                                            while batch.len() < target && bytes < DSTORAGE_BATCH_MAX_BYTES {
                                                let Some(pos) = q.iter().position(|x| matches!(x, Job::Request { .. })) else { break };
                                                if let Some(Job::Request { req: next_req, .. }) = q.get(pos) {
                                                    if bytes + u64::from(next_req.dest_size) > DSTORAGE_BATCH_MAX_BYTES {
                                                        break;
                                                    }
                                                }
                                                let Some(Job::Request { seq, req, order, log }) = q.remove(pos) else { break };
                                                bytes += u64::from(req.dest_size);
                                                batch.push((seq, req, order, log));
                                            }
                                            break Work::Requests(batch);
                                        }
                                    }
                                }
                                q = w.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let batch = match work {
                            Work::Requests(b) => b,
                            Work::Task(f) => {
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
                                    PANICKED.hit();
                                }
                                if let Some(slot) = RUNNING.get(k) {
                                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                }
                                // Under the jobs lock, so a worker that saw the task limit full
                                // is waiting when the wake comes.
                                drop(w.jobs.lock().map(|_| TASKS_RUNNING.fetch_sub(1, Ordering::Relaxed)));
                                w.ready.notify_one();
                                continue;
                            }
                        };
                        let me = k;
                        REQUEST_BATCHES.hit();
                        let mut arrivals = Vec::with_capacity(batch.len());
                        let mut done_list = Vec::with_capacity(batch.len());
                        for (idx, (seq, req, order, log)) in batch.into_iter().enumerate() {
                            if idx > 0 {
                                if let Some(slot) = RUNNING.get(me) {
                                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((Arc::as_ptr(&order) as usize, seq, std::time::Instant::now()));
                                }
                            }
                            let cancelled = order.lock().unwrap_or_else(|e| e.into_inner()).cancels.iter().any(|&(before, mask, value)| seq < before && req.tag & mask == value);
                            // A panic in a request fails it (named), never loses its sequence number.
                            let (hr, arrived) = if cancelled {
                                CANCELLED.hit();
                                (E_ABORT, None)
                            } else {
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_inner(&req, &mut buf))).unwrap_or_else(|_| {
                                    PANICKED.hit();
                                    (E_FAIL, None)
                                })
                            };
                            if req.options & OPT_MEMORY == 0 && req.source != 0 {
                                release::<DsFile>(req.source as *mut c_void);
                            }
                            if log != 0 {
                                // The bytes in place (or not): before any status is set.
                                let head = (hr == S_OK && req.options & OPT_PAGES == 0 && req.dest_size > 0).then(|| unsafe { std::slice::from_raw_parts(req.dest as *const u8, (req.dest_size as usize).min(16)) });
                                host::archlog::done(log, if hr == S_OK { u64::from(req.dest_size) } else { 0 }, &format!("request finished (hr {hr:#x})"), head);
                            }
                            if let Some(a) = arrived {
                                arrivals.push(a);
                            }
                            done_list.push((seq, hr, order));
                        }
                        if !arrivals.is_empty() {
                            crate::wire::arrived_batch(&arrivals);
                        }
                        let mut i = 0;
                        while i < done_list.len() {
                            let order = &done_list[i].2;
                            let mut j = i + 1;
                            while j < done_list.len() && Arc::ptr_eq(order, &done_list[j].2) {
                                j += 1;
                            }
                            let mut o = order.lock().unwrap_or_else(|e| e.into_inner());
                            for &(seq, hr, _) in &done_list[i..j] {
                                if hr != S_OK {
                                    FAILED.hit();
                                    if o.failed == S_OK {
                                        o.failed = hr;
                                    }
                                }
                                o.above.insert(seq);
                                o.open.remove(&seq);
                                FINISHED.hit();
                            }
                            if j == done_list.len() {
                                if let Some(slot) = RUNNING.get(me) {
                                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                }
                            }
                            settle(&mut o);
                            i = j;
                        }
                    }
                })
                .expect("a stream worker thread");
            handles.push(handle);
        }
        let _ = WORKER_HANDLES.set(handles);
        w
    })
}

/// One request: read its source, decode as its options ask, write its destination, and immediately
/// notify `wire` (used by synchronous/inline test callers).
#[cfg(test)]
fn run(r: &Request, buf: &mut Vec<u8>) -> Hr {
    let (hr, arrived) = run_inner(r, buf);
    if let Some(a) = arrived {
        crate::wire::arrived_batch(&[a]);
    }
    hr
}

/// One request: read its source, decode as its options ask, write its destination, returning any
/// completed arrival record for batched notification (`wire::arrived_batch`).
fn run_inner(r: &Request, buf: &mut Vec<u8>) -> (Hr, Option<crate::wire::Arrived>) {
    let src_len = r.source_size as usize;
    let src: &[u8] = if r.options & OPT_MEMORY != 0 {
        // SAFETY: the game's own memory, `source_size` bytes at `source`.
        unsafe { std::slice::from_raw_parts(r.source as *const u8, src_len) }
    } else {
        if r.source == 0 {
            host::log!("stream: a DirectStorage request with no source file");
            return (E_INVALIDARG, None);
        }
        let f = &unsafe { obj::<DsFile>(r.source as *mut c_void) }.inner;
        buf.resize(src_len, 0);
        let t_io = std::time::Instant::now();
        let read_res = read_at(&f.file, buf, r.offset);
        host::frames::add_dstorage_io_us(t_io.elapsed().as_micros() as u64);
        if let Err(e) = read_res {
            host::log!("stream: a DirectStorage read of {src_len} bytes at {:#x} failed: {e}", r.offset);
            return (E_FAIL, None);
        }
        buf
    };
    let n = r.dest_size as usize;
    if r.options & OPT_PAGES != 0 {
        return to_pages(r, src, n);
    }
    if n != 0 && mem::gpu_window_virtual_only_active() {
        if let Some(w) = mem::pool_windows() {
            let dst = r.dest as usize;
            if dst >= w.gpu && dst < w.gpu + w.window {
                let hit = DSTORAGE_TO_GPU_WINDOW.hit();
                if hit <= 8 {
                    host::log!("stream: non-page-list DirectStorage request targeting virtual-only GPU window at {dst:#x} ({n} bytes, options {:#x})", r.options);
                }
            }
        }
    }
    // A decoder reads its own output (zlib's back-references and checksum). Where the destination
    // is write-combined memory (the write-only pool or an uncached commit on a GPU upload heap)
    // such reads run at tens of MB/s, so the decode goes to the worker's buffer and is written
    // to the destination once, in order. A plain request only writes: it stays direct.
    let reads_output = r.options & OPT_ZLIB != 0 || r.options >> 1 & 15 != 0;
    let hr = if reads_output && n != 0 && write_combined(r.dest as usize) {
        VIA_BUFFER.hit();
        VIA_BUFFER_BYTES.add(n as u64);
        OUT.with_borrow_mut(|out| {
            out.resize(n, 0);
            let hr = decode(r.options, src, out);
            // SAFETY: the game's destination, `dest_size` bytes at `dest`.
            unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), r.dest as *mut u8, n) };
            hr
        })
    } else {
        // SAFETY: the game's destination, `dest_size` bytes at `dest`.
        let dst = unsafe { std::slice::from_raw_parts_mut(r.dest as *mut u8, n) };
        decode(r.options, src, dst)
    };
    if hr == S_OK {
        ARRIVALS.hit();
        ARRIVED_BYTES.add(n as u64);
        (hr, Some(crate::wire::Arrived::At { va: r.dest, len: n as u64 }))
    } else {
        (hr, None)
    }
}

static VIA_BUFFER: host::Counter = host::Counter::new("stream: requests decoded into a worker's buffer, then copied (the destination is write-combined memory)");
static VIA_BUFFER_BYTES: host::Counter = host::Counter::new("stream: bytes of requests decoded into a worker's buffer for a write-combined destination");
static DSTORAGE_TO_GPU_WINDOW: host::Counter = host::Counter::new("stream: non-page-list DirectStorage requests targeting virtual-only streaming GPU window");

/// Whether `va` is write-combined card memory: mem's own record of what it placed on GPU upload
/// heaps. Not asked of Windows: a query of the pool in PC memory costs milliseconds a call.
fn write_combined(va: usize) -> bool {
    mem::write_combined(va)
}

/// A page-list destination: `dest` points at the game's page values, one per 64 KiB, and the
/// bytes start at the low 16 bits of `dest_page_offset` in the first page. exe: X-141 (the page
/// table's values); X-344, X-345 (the destination is a page-table entry; the u16 at +0x10 is the
/// address's offset in its 64 KiB tile).
fn to_pages(r: &Request, src: &[u8], n: usize) -> (Hr, Option<crate::wire::Arrived>) {
    if n == 0 {
        ARRIVALS.hit();
        return (S_OK, None);
    }
    let off = (r.dest_page_offset & 0xffff) as usize;
    let count = (off + n).div_ceil(mem::PAGE);
    // SAFETY: the game's page list for this request, one u64 per page the bytes touch.
    let pages = unsafe { std::slice::from_raw_parts(r.dest as *const u64, count) };
    let mut at = Vec::with_capacity(count);
    for &page in pages {
        let Some(p) = mem::page_bytes(page) else {
            host::log!("stream: a page-list request names page {page:#x}, which mem does not know");
            return (E_FAIL, None);
        };
        at.push(p);
    }
    if at.windows(2).all(|w| w[1] as usize == w[0] as usize + mem::PAGE) {
        // The pages in a row in their section (the game's allocator hands out runs): decoded
        // straight into mem's view of them.
        // SAFETY: mem's view covers the pages; `off + n` stays inside them.
        let dst = unsafe { std::slice::from_raw_parts_mut(at[0].add(off), n) };
        let hr = decode(r.options, src, dst);
        if hr != S_OK {
            return (hr, None);
        }
    } else {
        SCATTERED.hit();
        let hr = OUT.with_borrow_mut(|out| {
            out.resize(n, 0);
            let hr = decode(r.options, src, out);
            let mut done = 0;
            for (k, p) in at.iter().enumerate() {
                let first = if k == 0 { off } else { 0 };
                let len = (mem::PAGE - first).min(n - done);
                // SAFETY: mem's view of the 64 KiB page; `first + len` stays inside it.
                unsafe { std::ptr::copy_nonoverlapping(out.as_ptr().add(done), p.add(first), len) };
                done += len;
            }
            hr
        });
        if hr != S_OK {
            return (hr, None);
        }
    }
    ARRIVALS.hit();
    ARRIVED_BYTES.add(n as u64);
    let idx: Vec<u32> = pages.iter().filter_map(|&p| mem::pool_page(p)).collect();
    (S_OK, Some(crate::wire::Arrived::Pages { idx, off: off as u64, len: n as u64 }))
}

static SCATTERED: host::Counter = host::Counter::new("stream: page-list requests over pages not in a row (decoded into a worker's buffer, then copied)");

thread_local! {
    /// A worker's decode buffer for page lists whose pages are not in a row, kept between requests.
    static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn read_at(f: &File, mut buf: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = f.seek_read(buf, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        at += n as u64;
    }
    Ok(())
}

/// The decoding a request's options ask for, into the whole destination.
/// Gate 3's figures, by what a request asks for: requests, bytes in, bytes out, and microseconds
/// decoding. Index 0 a plain read, 1-7 BCPack of that BC format, 8 zlib.
static BY_CODEC: [[host::Counter; 4]; 9] = {
    macro_rules! c {
        ($n:literal) => {
            [
                host::Counter::new(concat!("stream: requests, ", $n)),
                host::Counter::new(concat!("stream: bytes in, ", $n)),
                host::Counter::new(concat!("stream: bytes out, ", $n)),
                host::Counter::new(concat!("stream: microseconds decoding, ", $n)),
            ]
        };
    }
    [c!("plain"), c!("BCPack BC1"), c!("BCPack BC2"), c!("BCPack BC3"), c!("BCPack BC4"), c!("BCPack BC5"), c!("BCPack BC6H"), c!("BCPack BC7"), c!("zlib")]
};
static TO_PAGES: host::Counter = host::Counter::new("stream: requests to a page list");
static FROM_MEMORY: host::Counter = host::Counter::new("stream: requests from memory");
static DECODE_US: host::Counter = host::Counter::new("stream: microseconds decoding, all workers");

/// Accumulate `elapsed_ns` into a per-thread sub-microsecond remainder (`0..1_000`) and return
/// the whole microseconds carried out, avoiding systematic truncation on short decodes.
#[inline]
fn carry_ns_to_us(rem: &mut u64, elapsed_ns: u64) -> u64 {
    let total = rem.saturating_add(elapsed_ns);
    *rem = total % 1_000;
    total / 1_000
}

pub fn decode(options: u64, src: &[u8], dst: &mut [u8]) -> Hr {
    let bc = (options >> 1 & 15) as u8;
    let codec = if options & OPT_ZLIB != 0 { 8 } else { usize::from(bc.min(7)) };
    let [n, bytes_in, bytes_out, decode_us] = &BY_CODEC[codec];
    n.hit();
    bytes_in.add(src.len() as u64);
    bytes_out.add(dst.len() as u64);
    if options & OPT_PAGES != 0 {
        TO_PAGES.hit();
    }
    if options & OPT_MEMORY != 0 {
        FROM_MEMORY.hit();
    }
    let started = std::time::Instant::now();
    let hr = decode_inner(options, bc, src, dst);
    let elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    let us = CODEC_NS_REM.with(|rem| {
        let mut r = rem.get();
        let u = carry_ns_to_us(&mut r[codec], elapsed_ns);
        rem.set(r);
        u
    });
    decode_us.add(us);
    DECODE_US.add(us);
    host::frames::add_dstorage_decode_us(us);
    WORKER_US.with(|c| {
        if let Some(c) = c {
            c.add(us);
        }
    });
    hr
}

thread_local! {
    /// This worker's own decode time, so the scorecard shows how evenly the workers share it.
    static WORKER_US: Option<&'static host::Counter> = std::thread::current().name().filter(|n| n.starts_with("stream worker")).map(|n| {
        let name: &'static str = Box::leak(format!("stream: microseconds decoding, {n}").into_boxed_str());
        &*Box::leak(Box::new(host::Counter::new(name)))
    });
    /// Per-codec sub-microsecond nanosecond remainders for this thread (zero cross-thread traffic).
    static CODEC_NS_REM: Cell<[u64; 9]> = const { Cell::new([0; 9]) };
}

static LONGER_SOURCE: host::Counter = host::Counter::new("stream: uncompressed requests whose source is longer than the destination (the destination's length copied)");

fn decode_inner(options: u64, bc: u8, src: &[u8], dst: &mut [u8]) -> Hr {
    // exe: X-343, X-597. The request builder sets bits 5-7 for chunk kinds 9 and 11-13 (zlib
    // chunks of BC1, BC3, BC4, BC5 with a transform the platform's queue runs; the exe never
    // names it). No chunk of the game's 57 texture files (about 1.03 million) is of those
    // kinds (scratch\port\stream-lane-e.md), so this stays a loud stop.
    if options >> 5 & 7 != 0 {
        host::log!("stream: a request with transform {} (option bits 5-7), options {options:#x}", options >> 5 & 7);
        return host::stop!("stream: a request asks for a transform in option bits 5-7 (no chunk of the game's texture files does)", E_FAIL);
    }
    if options & OPT_ZLIB == 0 && bc == 0 {
        contract!("stream: a request decodes to its dest_size", crate::decoded_len("uncompressed", src.len(), dst.len()));
    }
    let r = match (options & OPT_ZLIB != 0, bc) {
        (true, 0) => match inflate::zlib(src, dst) {
            Ok((_, n)) => {
                contract!("stream: a request decodes to its dest_size", crate::decoded_len("zlib", n, dst.len()));
                if n == dst.len() { Ok(()) } else { Err("zlib: shorter than the destination".to_string()) }
            }
            Err(e) => Err(e.to_string()),
        },
        // DirectStorage's own rule for an uncompressed request: the sizes match. A shorter
        // source fails (never a silent partial success); a longer one is counted.
        (false, 0) if src.len() < dst.len() => Err(format!("uncompressed: {} source bytes for a destination of {}", src.len(), dst.len())),
        (false, 0) => {
            if src.len() > dst.len() {
                LONGER_SOURCE.hit();
            }
            dst.copy_from_slice(&src[..dst.len()]);
            Ok(())
        }
        (false, bc) => match bcpack::Tables::get() {
            Ok(t) => bcpack::decode(bc, src, dst, t).map_err(|e| e.to_string()),
            Err(e) => {
                host::log!("stream: {e}");
                host::stop!("stream: BCPack tables", Err("the BCPack tables did not load".to_string()))
            }
        },
        (true, _) => host::stop!("stream: a request asks for zlib and BCPack together", Err("zlib and BCPack together".to_string())),
    };
    match r {
        Ok(()) => S_OK,
        Err(e) => {
            host::log!("stream: request (options {options:#x}, {} -> {} bytes) failed: {e}", src.len(), dst.len());
            E_FAIL
        }
    }
}

// Repeated requests.

static SEEN: Mutex<Option<HashSet<(u64, u64, u64)>>> = Mutex::new(None);
static REPEATS: host::Counter = host::Counter::new("stream: repeated requests (same file, offset, length)");
static REPEAT_BYTES: host::Counter = host::Counter::new("stream: bytes of repeated requests");
static REQUESTS: host::Counter = host::Counter::new("stream: requests");

/// Every request passes here once: (the file's identity, its offset, its source length).
/// Returns whether it was asked for before.
pub fn note_request(file: u64, offset: u64, len: u64) -> bool {
    REQUESTS.hit();
    let again = !SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert((file, offset, len));
    if again {
        REPEATS.hit();
        REPEAT_BYTES.add(len);
    }
    again
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeat_is_counted() {
        let before = REPEATS.get();
        assert!(!note_request(1 << 40, 0x1000, 77));
        assert!(!note_request(1 << 40, 0x1000, 78));
        assert!(note_request(1 << 40, 0x1000, 77));
        assert_eq!(REPEATS.get(), before + 1);
        assert!(host::counters().iter().any(|(n, c)| n.starts_with("stream: repeated requests") && *c >= 1));
    }

    /// An uncompressed request: matching sizes copy; a shorter source fails; a longer one copies
    /// the destination's length, counted.
    #[test]
    fn uncompressed_sizes_must_cover_the_destination() {
        let src: Vec<u8> = (0..100u8).collect();
        let mut dst = vec![0u8; 100];
        assert_eq!(decode(0, &src, &mut dst), S_OK);
        assert_eq!(dst, src);
        let mut big = vec![7u8; 101];
        assert_ne!(decode(0, &src, &mut big), S_OK, "a shorter source fails");
        let longer = LONGER_SOURCE.get();
        let mut small = vec![0u8; 50];
        assert_eq!(decode(0, &src, &mut small), S_OK);
        assert_eq!((&small[..], LONGER_SOURCE.get()), (&src[..50], longer + 1));
    }

    /// A zlib request whose destination is write-combined memory decodes into the worker's
    /// buffer and is copied in; the same request into ordinary memory decodes in place; a plain
    /// request into write-combined memory stays direct (it only writes).
    #[test]
    fn a_write_combined_destination_is_decoded_through_a_buffer() {
        use windows::Win32::System::Memory::*;
        let data: Vec<u8> = (0..40000u32).map(|i| (i * 13 + i / 97) as u8).collect();
        // One stored block.
        let mut z = vec![0x78, 0x01, 1];
        z.extend_from_slice(&(data.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(data.len() as u16)).to_le_bytes());
        z.extend_from_slice(&data);
        z.extend_from_slice(&inflate::adler32(&data).to_be_bytes());
        let len = 1 << 16;
        let wc = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE) } as usize;
        let plain = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(wc != 0 && plain != 0);
        assert!(!write_combined(wc), "memory mem did not place on the card is not asked of Windows");
        mem::write_combined_range(wc, len);
        assert!(write_combined(wc) && write_combined(wc + len - 1) && !write_combined(wc + len) && !write_combined(plain));
        let req = |options: u64, dest: usize, src: &[u8]| Request {
            options: options | OPT_MEMORY,
            dest: dest as u64,
            dest_page_offset: 0,
            dest_size: data.len() as u32,
            _pad0: 0,
            source: src.as_ptr() as u64,
            offset: 0,
            source_size: src.len() as u32,
            intermediate_size: 0,
            tag: 0,
            name: 0,
        };
        let at = |base: usize| unsafe { std::slice::from_raw_parts(base as *const u8, data.len()) };

        let (n0, b0) = (VIA_BUFFER.get(), VIA_BUFFER_BYTES.get());
        assert_eq!(run_now(&req(OPT_ZLIB, wc, &z)), S_OK);
        assert_eq!(at(wc), &data[..]);
        assert_eq!((VIA_BUFFER.get() - n0, VIA_BUFFER_BYTES.get() - b0), (1, data.len() as u64));

        assert_eq!(run_now(&req(OPT_ZLIB, plain, &z)), S_OK);
        assert_eq!(at(plain), &data[..]);
        unsafe { std::ptr::write_bytes(wc as *mut u8, 0, len) };
        assert_eq!(run_now(&req(0, wc, &data)), S_OK);
        assert_eq!(at(wc), &data[..]);
        assert_eq!(VIA_BUFFER.get() - n0, 1, "ordinary memory and plain requests stay direct");

        unsafe {
            VirtualFree(wc as _, 0, MEM_RELEASE).unwrap();
            VirtualFree(plain as _, 0, MEM_RELEASE).unwrap();
        }
    }

    /// Calls a method-table slot of one of our objects as the game would.
    unsafe fn slot(obj: *mut c_void, at: usize) -> *const c_void {
        unsafe { (**obj.cast::<*const [*const c_void; 16]>())[at / 8] }
    }

    /// The game's sequence, through the method tables: factory, staging, file, status array,
    /// queue, requests (plain from a file, zlib from a file, zlib from memory), status, submit,
    /// poll. The status turns complete only after every request before it.
    #[test]
    fn the_games_sequence_end_to_end() {
        // A zlib stream of 64 KiB: stored blocks, made here.
        let data: Vec<u8> = (0..65536u32).map(|i| (i * 7 + i / 300) as u8).collect();
        let mut z = vec![0x78, 0x01];
        for (k, c) in data.chunks(65535).enumerate() {
            z.push(u8::from(k == 1));
            z.extend_from_slice(&(c.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
            z.extend_from_slice(c);
        }
        z.extend_from_slice(&inflate::adler32(&data).to_be_bytes());
        let mut file_bytes = b"0123456789".to_vec();
        file_bytes.extend_from_slice(&z);
        // The name marks it as a stored ray-tracing structure pack, so the gate-3 count fires.
        let path = std::env::temp_dir().join(format!("stream-ds-test-{}_bvh4.bin", std::process::id()));
        std::fs::write(&path, &file_bytes).unwrap();
        let wide: Vec<u16> = path.as_os_str().encode_wide_z();

        unsafe {
            let mut factory = std::ptr::null_mut();
            assert_eq!(get_factory(&IID_FACTORY, &mut factory), S_OK);
            let staging: extern "system" fn(*mut c_void, u32) -> Hr = std::mem::transmute(slot(factory, 0x40));
            assert_eq!(staging(factory, 32 << 20), S_OK);
            let open: extern "system" fn(*mut c_void, *const u16, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x20));
            let mut file = std::ptr::null_mut();
            assert_eq!(open(factory, wide.as_ptr(), &IID_FILE, &mut file), S_OK);
            let mk_status: extern "system" fn(*mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x28));
            let mut status = std::ptr::null_mut();
            assert_eq!(mk_status(factory, 1, b"fiDeviceDirectStorage\0".as_ptr(), &IID_STATUS, &mut status), S_OK);
            let mk_queue: extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x50));
            let mut queue = std::ptr::null_mut();
            assert_eq!(mk_queue(factory, [0u64; 4].as_ptr().cast(), &IID_QUEUE, &mut queue), S_OK);

            let enqueue: extern "system" fn(*mut c_void, *const Request) = std::mem::transmute(slot(queue, 0x18));
            let enqueue_status: extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(slot(queue, 0x20));
            let submit: extern "system" fn(*mut c_void) = std::mem::transmute(slot(queue, 0x30));
            let is_complete: extern "system" fn(*mut c_void, u32) -> u32 = std::mem::transmute(slot(status, 0x18));

            let mut plain = [0u8; 10];
            let mut out1 = vec![0u8; 65536];
            let mut out2 = vec![0u8; 65536];
            let req = |options: u64, dest: *mut u8, dest_size: usize, source: u64, offset: u64, source_size: usize| Request {
                options,
                dest: dest as u64,
                dest_page_offset: 0,
                dest_size: dest_size as u32,
                _pad0: 0,
                source,
                offset,
                source_size: source_size as u32,
                intermediate_size: 0,
                tag: 0,
                name: 0,
            };
            enqueue(queue, &req(0, plain.as_mut_ptr(), 10, file as u64, 0, 10));
            enqueue(queue, &req(OPT_ZLIB, out1.as_mut_ptr(), 65536, file as u64, 10, z.len()));
            enqueue(queue, &req(OPT_ZLIB | OPT_MEMORY, out2.as_mut_ptr(), 65536, z.as_ptr() as u64, 0, z.len()));
            enqueue_status(queue, status, 0);
            assert_eq!(is_complete(status, 0), 0, "complete before its requests were submitted");
            submit(queue);
            let t = std::time::Instant::now();
            while is_complete(status, 0) == 0 {
                assert!(t.elapsed().as_secs() < 10, "the status never completed");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(&plain, b"0123456789");
            assert!(out1 == data && out2 == data);
            let hr: extern "system" fn(*mut c_void, u32) -> Hr = std::mem::transmute(slot(status, 0x20));
            assert_eq!(hr(status, 0), S_OK);
            assert!(BVH_REQUESTS.get() >= 2 && BVH_BYTES.get() >= 10 + z.len() as u64);
            // Gate 3's instruments fire: by codec, from memory, and each worker's own time.
            assert!(BY_CODEC[8][0].get() >= 2 && BY_CODEC[8][2].get() >= 2 * 65536 && BY_CODEC[0][0].get() >= 1);
            assert!(FROM_MEMORY.get() >= 1 && ARRIVALS.get() >= 3);
            assert!(host::counters().iter().any(|(n, _)| n.starts_with("stream: microseconds decoding, stream worker")));

            // A failing request is reported by the next status, and the queue goes on.
            let mut short = vec![0u8; 100];
            enqueue(queue, &req(OPT_ZLIB, short.as_mut_ptr(), 100, file as u64, 10, z.len()));
            enqueue_status(queue, status, 0);
            submit(queue);
            while is_complete(status, 0) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(hr(status, 0), E_FAIL);
            // Nothing of this queue is left open; the dump finds it settled.
            let q = &obj::<Queue>(queue).inner;
            assert!(q.order.lock().unwrap().open.is_empty() && q.pending.lock().unwrap().is_empty());
            assert!(ENQUEUED.get() >= 4 && FINISHED.get() >= 4 && STATUSES_SET.get() >= 2);
            enqueue(queue, &req(0, plain.as_mut_ptr(), 10, file as u64, 0, 10));
            assert_eq!(q.order.lock().unwrap().open.len(), 1, "enqueued, not submitted: open");
            write_pending();
            enqueue_status(queue, status, 0);
            submit(queue);
            while is_complete(status, 0) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(q.order.lock().unwrap().open.is_empty());

            for o in [queue, status, file, factory] {
                let rel: extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(o, 0x10));
                rel(o);
            }
        }
        std::fs::remove_file(&path).unwrap();
    }


    /// The game's queue and status array, made through the factory as it makes them: (queue,
    /// status, enqueue, enqueue status, submit, is complete, close).
    #[allow(clippy::type_complexity)]
    unsafe fn game_queue() -> (*mut c_void, *mut c_void, extern "system" fn(*mut c_void, *const Request), extern "system" fn(*mut c_void, *mut c_void, u32), extern "system" fn(*mut c_void), extern "system" fn(*mut c_void, u32) -> u32, extern "system" fn(*mut c_void)) {
        unsafe {
            let mut factory = std::ptr::null_mut();
            assert_eq!(get_factory(&IID_FACTORY, &mut factory), S_OK);
            let mk_status: extern "system" fn(*mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x28));
            let mut status = std::ptr::null_mut();
            assert_eq!(mk_status(factory, 1, b"fiDeviceDirectStorage\0".as_ptr(), &IID_STATUS, &mut status), S_OK);
            let mk_queue: extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x50));
            let mut queue = std::ptr::null_mut();
            assert_eq!(mk_queue(factory, [0u64; 4].as_ptr().cast(), &IID_QUEUE, &mut queue), S_OK);
            (
                queue,
                status,
                std::mem::transmute(slot(queue, 0x18)),
                std::mem::transmute(slot(queue, 0x20)),
                std::mem::transmute(slot(queue, 0x30)),
                std::mem::transmute(slot(status, 0x18)),
                std::mem::transmute(slot(queue, 0x40)),
            )
        }
    }

    /// Waits for entry 0 of `status`, a status on `queue`. A slow or loaded machine only delays
    /// it (the workers run below normal and share the pool with other tests' tasks), so there is
    /// no time limit on the completion itself. It fails at once when the completion is lost:
    /// every request before the status finished and the entry not set, or a request neither
    /// finished, queued nor running; and when no request of any queue finished for 120 s.
    unsafe fn wait_complete(queue: *mut c_void, status: *mut c_void, is_complete: extern "system" fn(*mut c_void, u32) -> u32, what: &str) {
        let order = unsafe { obj::<Queue>(queue) }.inner.order.clone();
        let mut progress = (FINISHED.get(), std::time::Instant::now());
        let mut looked = std::time::Instant::now();
        while is_complete(status, 0) == 0 {
            std::thread::yield_now();
            if looked.elapsed() < std::time::Duration::from_millis(200) {
                continue;
            }
            looked = std::time::Instant::now();
            if FINISHED.get() != progress.0 {
                progress = (FINISHED.get(), std::time::Instant::now());
            }
            assert!(progress.1.elapsed().as_secs() < 120, "{what}: no request of any queue finished for 120 s (the workers are stuck)");
            // Under the order lock (settle and every finish run under it); the locks are let go
            // before a failure, so a failing test never poisons the shared job queue.
            let lost = {
                let o = order.lock().unwrap_or_else(|e| e.into_inner());
                if is_complete(status, 0) != 0 {
                    break;
                }
                match o.statuses.front() {
                    None => Some("lost completion: no status waiting and the entry not set".to_string()),
                    Some(s) if s.0 <= o.low => Some(format!("lost completion: every request before the status finished (low {}), the entry not set", o.low)),
                    Some(_) => {
                        let jobs = workers().jobs.lock().unwrap_or_else(|e| e.into_inner());
                        o.open.keys().find(|&&seq| {
                            let queued = jobs.iter().any(|j| matches!(j, Job::Request { seq: s, order: q, .. } if *s == seq && Arc::ptr_eq(q, &order)));
                            let running = RUNNING.iter().any(|r| r.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|(q, s, _)| q == Arc::as_ptr(&order) as usize && s == seq));
                            !queued && !running
                        }).map(|seq| format!("request {seq} lost: not finished, not queued for a worker, not running"))
                    }
                }
            };
            if let Some(m) = lost {
                panic!("{what}: {m}");
            }
        }
    }

    /// The first-use checks name what they find: a decoded length off its dest_size, a status
    /// set with a request before it open, a stub slot called.
    #[test]
    fn the_first_use_checks_name_their_mismatch() {
        assert_eq!(crate::decoded_len("zlib", 4000, 4096).as_deref(), Some("zlib: 4000 bytes for a dest_size of 4096"));
        assert_eq!(crate::decoded_len("zlib", 4096, 4096), None);
        let mut open = BTreeMap::new();
        let r = memory_request(&[], &mut []);
        open.insert(3, (r, std::time::Instant::now(), None));
        assert_eq!(status_early(4, &open).as_deref(), Some("the status after request 3 set while request 3 is open"));
        assert_eq!(status_early(3, &open), None);
        // A stub slot (GetHResult has no call in the exe): the site's mismatch line.
        let (_, status, ..) = unsafe { game_queue() };
        let hr: extern "system" fn(*mut c_void, u32) -> Hr = unsafe { std::mem::transmute(slot(status, 0x20)) };
        hr(status, 0);
        assert!(host::contract::mismatches().iter().any(|l| l.starts_with("contract: stream: a DirectStorage or XG slot with no answer of ours is called: DirectStorage status array +0x20")), "{:?}", host::contract::mismatches());
    }

    /// The workers now: queued requests and tasks, tasks running, and each worker's job.
    fn workers_now() -> String {
        let w = workers();
        let (r, t) = {
            let q = w.jobs.lock().unwrap_or_else(|e| e.into_inner());
            (q.iter().filter(|j| matches!(j, Job::Request { .. })).count(), q.iter().filter(|j| matches!(j, Job::Task(_))).count())
        };
        let on: Vec<String> = RUNNING[..w.n]
            .iter()
            .enumerate()
            .map(|(k, s)| match *s.lock().unwrap_or_else(|e| e.into_inner()) {
                None => format!("{k} idle"),
                Some((0, _, since)) => format!("{k} task {} ms", since.elapsed().as_millis()),
                Some((q, seq, since)) => format!("{k} request {seq} of {q:#x} {} ms", since.elapsed().as_millis()),
            })
            .collect();
        format!("queued {r} requests, {t} tasks; tasks running {}; {}", TASKS_RUNNING.load(Ordering::Relaxed), on.join(", "))
    }

    /// A batch the game waits on completes beside as many normal-priority threads spinning as
    /// the processor has, with twice as many slow stream tasks queued ahead of it and the wire
    /// lock held throughout: within a
    /// bound set by its work (1 s), not by Windows' starvation boost (about 4 s for threads
    /// below normal).
    #[test]
    fn a_batch_completes_beside_spinning_threads_and_queued_tasks() {
        let stop = Arc::new(AtomicBool::new(false));
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        let spinners: Vec<_> = (0..n)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(50));
        for _ in 0..2 * workers().n {
            on_worker(Box::new(|| std::thread::sleep(std::time::Duration::from_millis(500))));
        }
        let src: Vec<Vec<u8>> = (0..32).map(|i| vec![i as u8; 65536]).collect();
        let mut dst: Vec<Vec<u8>> = src.iter().map(|s| vec![0u8; s.len()]).collect();
        let (mut at_submit, mut at_1s) = (String::new(), String::new());
        let took = unsafe {
            let (queue, status, enqueue, enqueue_status, submit, is_complete, _) = game_queue();
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                enqueue(queue, &memory_request(s, d));
            }
            enqueue_status(queue, status, 0);
            // A holder of the wire lock (a map, an unmap, a card test) does not hold a
            // completion: arrivals outside the pool's windows never take it.
            let wire = crate::wire::hold_wire();
            let t = std::time::Instant::now();
            submit(queue);
            at_submit = workers_now();
            while is_complete(status, 0) == 0 {
                if at_1s.is_empty() && t.elapsed() >= std::time::Duration::from_secs(1) {
                    at_1s = workers_now();
                }
                std::thread::yield_now();
            }
            drop(wire);
            t.elapsed()
        };
        stop.store(true, Ordering::Relaxed);
        for t in spinners {
            t.join().unwrap();
        }
        assert!(src == dst);
        eprintln!("32 requests of 64 KiB beside {n} spinning threads and {} queued tasks: {:.1} ms", 2 * workers().n, took.as_secs_f64() * 1e3);
        assert!(took < std::time::Duration::from_secs(1), "the batch took {took:?}; workers at submit: {at_submit}; at 1 s: {at_1s}");
    }

    /// `wait_complete` names both kinds of loss: a request dropped before any worker got it, and
    /// a status whose requests all finished but that never set its entry.
    #[test]
    fn a_lost_request_and_a_lost_completion_are_named() {
        unsafe {
            let fail = |f: &dyn Fn()| -> String {
                let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_err();
                e.downcast_ref::<String>().cloned().unwrap_or_default()
            };
            let src = vec![3u8; 64];
            let mut dst = vec![0u8; 64];
            let (queue, status, enqueue, enqueue_status, _, is_complete, _) = game_queue();
            enqueue(queue, &memory_request(&src, &mut dst));
            enqueue_status(queue, status, 0);
            // Dropped instead of submitted.
            std::mem::take(&mut *obj::<Queue>(queue).inner.pending.lock().unwrap());
            let m = fail(&|| wait_complete(queue, status, is_complete, "dropped"));
            assert!(m.contains("request 0 lost"), "{m}");

            let (queue, status, enqueue, enqueue_status, submit, is_complete, _) = game_queue();
            enqueue(queue, &memory_request(&src, &mut dst));
            enqueue_status(queue, status, 0);
            // A status that will not set its entry when its request finishes.
            obj::<Arc<StatusArray>>(status).inner.generation[0].fetch_add(1, Ordering::AcqRel);
            submit(queue);
            let m = fail(&|| wait_complete(queue, status, is_complete, "unset"));
            assert!(m.contains("lost completion"), "{m}");
        }
    }

    fn memory_request(src: &[u8], dst: &mut [u8]) -> Request {
        Request {
            options: OPT_MEMORY,
            dest: dst.as_mut_ptr() as u64,
            dest_page_offset: 0,
            dest_size: dst.len() as u32,
            _pad0: 0,
            source: src.as_ptr() as u64,
            offset: 0,
            source_size: src.len() as u32,
            intermediate_size: 0,
            tag: 0,
            name: 0,
        }
    }

    /// A queue's priority is read from its description (the byte after the capacity; signed),
    /// and each request counts under it with its source bytes. The workers still run every
    /// request (no ordering by priority).
    #[test]
    fn requests_count_under_their_queues_priority() {
        assert_eq!([-1i8, 0, 1, 2, 3, -2, 127].map(priority_index), [0, 1, 2, 3, 4, 4, 4]);
        unsafe {
            let mut factory = std::ptr::null_mut();
            assert_eq!(get_factory(&IID_FACTORY, &mut factory), S_OK);
            let mk_status: extern "system" fn(*mut c_void, u32, *const u8, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x28));
            let mut status = std::ptr::null_mut();
            assert_eq!(mk_status(factory, 1, b"priority\0".as_ptr(), &IID_STATUS, &mut status), S_OK);
            let mk_queue: extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x50));
            // The description as raw bytes: source type 1 (memory), capacity 0x80, priority 2
            // (realtime), no name, no options. No other test makes a realtime queue.
            let mut desc = [0u8; 32];
            desc[0] = 1;
            desc[8] = 0x80;
            desc[10] = 2;
            let mut queue = std::ptr::null_mut();
            assert_eq!(mk_queue(factory, desc.as_ptr().cast(), &IID_QUEUE, &mut queue), S_OK);
            let enqueue: extern "system" fn(*mut c_void, *const Request) = std::mem::transmute(slot(queue, 0x18));
            let enqueue_status: extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(slot(queue, 0x20));
            let submit: extern "system" fn(*mut c_void) = std::mem::transmute(slot(queue, 0x30));
            let is_complete: extern "system" fn(*mut c_void, u32) -> u32 = std::mem::transmute(slot(status, 0x18));
            let (n, bytes) = (REQUESTS_BY_PRIORITY[3].get(), SOURCE_BYTES_BY_PRIORITY[3].get());
            let src: Vec<u8> = (0..3000u32).map(|b| b as u8).collect();
            let mut dst = vec![0u8; src.len()];
            enqueue(queue, &memory_request(&src, &mut dst));
            enqueue_status(queue, status, 0);
            submit(queue);
            wait_complete(queue, status, is_complete, "a realtime queue's request");
            assert!(src == dst, "the request ran");
            assert_eq!(REQUESTS_BY_PRIORITY[3].get() - n, 1, "counted as realtime");
            assert_eq!(SOURCE_BYTES_BY_PRIORITY[3].get() - bytes, 3000);
            // A low-priority description reads as -1, not 255.
            desc[10] = 0xff;
            assert_eq!((*(desc.as_ptr() as *const QueueDesc)).priority, -1);
        }
    }

    /// load-waits.md row 9, as the game runs it on two queues at once: for each id
    /// EnqueueRequest, then EnqueueStatus(array, entry 0), Submit, and IsComplete(0) polled.
    /// When it says complete every byte of the batch is in place (never early), and every batch
    /// completes (never lost: `wait_complete`).
    #[test]
    fn the_games_batches_on_entry_0_complete_in_order_never_early() {
        let run = || unsafe {
            let (queue, status, enqueue, enqueue_status, submit, is_complete, _) = game_queue();
            for batch in 0..150u32 {
                let k = 1 + batch as usize % 7;
                let src: Vec<Vec<u8>> = (0..k).map(|i| (0..4096 + i * 512).map(|b| (b as u32 ^ batch.wrapping_mul(31) ^ i as u32) as u8).collect()).collect();
                let mut dst: Vec<Vec<u8>> = src.iter().map(|s| vec![0u8; s.len()]).collect();
                for (s, d) in src.iter().zip(dst.iter_mut()) {
                    enqueue(queue, &memory_request(s, d));
                }
                enqueue_status(queue, status, 0);
                assert_eq!(is_complete(status, 0), 0, "batch {batch}: complete before its Submit");
                submit(queue);
                wait_complete(queue, status, is_complete, &format!("batch {batch}"));
                for (i, (s, d)) in src.iter().zip(&dst).enumerate() {
                    assert!(s == d, "batch {batch}: request {i}'s bytes not in place when its status said complete");
                }
            }
        };
        let a = std::thread::spawn(run);
        let b = std::thread::spawn(run);
        a.join().unwrap();
        b.join().unwrap();
    }

    /// An older status still pending on an entry the game has enqueued again does not mark it
    /// done: only the newer one does, once its own requests are done.
    #[test]
    fn an_older_status_never_completes_a_newer_one_on_the_same_entry() {
        let a = Arc::new(StatusArray { done: vec![AtomicBool::new(true)], hr: vec![AtomicI32::new(S_OK)], generation: vec![AtomicU64::new(0)] });
        let mut o = Order { next: 2, low: 0, above: BTreeSet::new(), statuses: VecDeque::new(), failed: S_OK, logged: BTreeMap::new(), open: BTreeMap::new(), signals: VecDeque::new(), cancels: Vec::new() };
        for at in 1..=2 {
            let g = a.generation[0].fetch_add(1, Ordering::AcqRel) + 1;
            a.done[0].store(false, Ordering::Release);
            o.statuses.push_back((at, a.clone(), 0, g));
        }
        o.above.insert(0);
        settle(&mut o);
        assert!(!a.done[0].load(Ordering::Acquire), "the first batch's requests are done, the second's are not");
        o.above.insert(1);
        settle(&mut o);
        assert!(a.done[0].load(Ordering::Acquire) && o.statuses.is_empty());
    }

    /// A queue closed with requests the game never submitted: they run and the status after
    /// them settles (h5); a zero-length page-list request is answered at once.
    #[test]
    fn close_submits_what_is_left_and_a_zero_length_request_is_answered() {
        unsafe {
            let (queue, status, enqueue, enqueue_status, _, is_complete, close) = game_queue();
            let src = vec![7u8; 1000];
            let mut dst = vec![0u8; 1000];
            enqueue(queue, &memory_request(&src, &mut dst));
            let mut none = [0u8; 0];
            let mut zero = memory_request(&src, &mut none);
            zero.options |= OPT_PAGES;
            enqueue(queue, &zero);
            enqueue_status(queue, status, 0);
            close(queue);
            wait_complete(queue, status, is_complete, "a request left at close");
            assert_eq!(dst, src);
            assert!(CLOSED_PENDING.get() >= 2);
        }
    }

    /// Queue +0x28: a fence signalled once the requests enqueued before it are done (not
    /// before), held by a reference until then and released after; +0x38: a cancelled
    /// request is not run and its status reports E_ABORT.
    #[test]
    fn a_signal_follows_its_requests_and_a_cancel_aborts() {
        use std::sync::atomic::AtomicU64;
        static SIGNALLED: AtomicU64 = AtomicU64::new(0);
        static REFS: AtomicU32 = AtomicU32::new(1);
        extern "system" fn add(_: *mut c_void) -> u32 {
            REFS.fetch_add(1, Ordering::AcqRel) + 1
        }
        extern "system" fn rel(_: *mut c_void) -> u32 {
            REFS.fetch_sub(1, Ordering::AcqRel) - 1
        }
        extern "system" fn sig(_: *mut c_void, v: u64) -> Hr {
            SIGNALLED.store(v, Ordering::Release);
            S_OK
        }
        let mut vt = [std::ptr::null::<c_void>(); 16];
        vt[1] = add as *const c_void;
        vt[2] = rel as *const c_void;
        vt[10] = sig as *const c_void;
        let fence_obj = Box::leak(Box::new(vt.as_ptr()));
        let fence = fence_obj as *mut *const *const c_void as *mut c_void;
        unsafe {
            let (queue, status, enqueue, enqueue_status, submit_fn, is_complete, _) = game_queue();
            let signal: extern "system" fn(*mut c_void, *mut c_void, u64) = std::mem::transmute(slot(queue, 0x28));
            let cancel: extern "system" fn(*mut c_void, u64, u64) = std::mem::transmute(slot(queue, 0x38));
            let get_hr: extern "system" fn(*mut c_void, u32) -> Hr = std::mem::transmute(slot(status, 0x20));
            let src = vec![9u8; 4096];
            let mut dst = vec![0u8; 4096];
            enqueue(queue, &memory_request(&src, &mut dst));
            signal(queue, fence, 77);
            assert_eq!(REFS.load(Ordering::Acquire), 2, "held while waiting");
            assert_eq!(SIGNALLED.load(Ordering::Acquire), 0, "not before its request is done");
            submit_fn(queue);
            let t = std::time::Instant::now();
            while SIGNALLED.load(Ordering::Acquire) != 77 {
                assert!(t.elapsed().as_secs() < 10, "the fence was never signalled");
                std::thread::yield_now();
            }
            assert_eq!(dst, src, "signalled after the bytes landed");
            assert_eq!(REFS.load(Ordering::Acquire), 1, "released after");
            // A cancelled request: not run, its status E_ABORT.
            let mut dst2 = vec![0u8; 4096];
            let mut r = memory_request(&src, &mut dst2);
            r.tag = 0x5_0000_0001;
            enqueue(queue, &r);
            cancel(queue, 0xffff_0000_0000, 0x5_0000_0000);
            enqueue_status(queue, status, 0);
            submit_fn(queue);
            let t = std::time::Instant::now();
            while is_complete(status, 0) == 0 {
                assert!(t.elapsed().as_secs() < 10);
                std::thread::yield_now();
            }
            assert_eq!(get_hr(status, 0), E_ABORT);
            assert!(dst2.iter().all(|&b| b == 0), "a cancelled request is not run");
        }
    }

    /// Console IDStorageFileX slot order: +0x18 Close (counts, keeps the handle), +0x20
    /// GetHandle (a handle of the caller's own, which it closes), and nothing past it.
    #[test]
    fn the_file_slots_answer_in_console_order() {
        use std::os::windows::io::FromRawHandle;
        unsafe {
            let mut factory = std::ptr::null_mut();
            assert_eq!(get_factory(&IID_FACTORY, &mut factory), S_OK);
            let open: extern "system" fn(*mut c_void, *const u16, *const Guid, *mut *mut c_void) -> Hr = std::mem::transmute(slot(factory, 0x20));
            let path = std::env::current_exe().unwrap();
            let wide = path.as_os_str().encode_wide_z();
            let mut file = std::ptr::null_mut();
            assert_eq!(open(factory, wide.as_ptr(), std::ptr::null(), &mut file), S_OK);
            assert_ne!(slot(file, 0x28), slot(file, 0x20), "the console's interface ends at GetHandle");
            let handle: extern "system" fn(*mut c_void) -> *mut c_void = std::mem::transmute(slot(file, 0x20));
            let close: extern "system" fn(*mut c_void) = std::mem::transmute(slot(file, 0x18));
            // Each handle is the caller's: the file's size through it, then closed by the caller
            // (dropped here), as the game does; the file object's own handle is never the one given.
            let size_and_close = |h: *mut c_void| std::fs::File::from_raw_handle(h).metadata().unwrap().len();
            let len = std::fs::metadata(&path).unwrap().len();
            let (a, b) = (handle(file), handle(file));
            assert_ne!(a, b, "a new handle each call");
            assert_eq!(size_and_close(a), len);
            assert_eq!(size_and_close(b), len);
            let before = FILE_CLOSES.get();
            close(file);
            assert_eq!(FILE_CLOSES.get(), before + 1);
            assert_eq!(size_and_close(handle(file)), len, "the file stays open after the caller's closes and Close, until the last release");
            release::<DsFile>(file);
        }
    }

    /// Dedicated urgent workers run `urgent` jobs immediately on `"stream urgent ..."` threads
    /// even when every general worker's task slot is blocked.
    #[test]
    fn urgent_workers_run_while_general_task_slots_are_blocked() {
        let cap = task_workers();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let mut blockers: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(cap);
        for _ in 0..cap {
            let tx = entered_tx.clone();
            let rel = release.clone();
            blockers.push(Box::new(move || {
                let _ = tx.send(());
                let (m, cv) = &*rel;
                let mut g = m.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            }));
        }
        on_worker_batches(blockers, Vec::new());
        for _ in 0..cap {
            entered_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("general task worker entered");
        }
        let (urgent_tx, urgent_rx) = std::sync::mpsc::channel();
        on_worker_batches(
            Vec::new(),
            vec![Box::new(move || {
                let name = std::thread::current().name().unwrap_or("").to_string();
                let _ = urgent_tx.send(name);
            })],
        );
        let thread_name = urgent_rx.recv_timeout(std::time::Duration::from_secs(2)).expect("urgent job ran without waiting for blocked general task workers");
        assert!(thread_name.starts_with("stream urgent "), "expected dedicated urgent worker thread, got {thread_name:?}");

        // Unblock general task workers cleanly.
        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
    }

    /// DirectStorage `Job::Request` workers remain completely unblocked even when every background
    /// texture-conversion worker (`stream tex-conv ...`) is stalled (e.g. inside `TexPacer`).
    #[test]
    fn dstorage_requests_run_while_all_tex_conv_workers_are_blocked() {
        let cap = task_workers();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let mut blockers: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(cap);
        for _ in 0..cap {
            let tx = entered_tx.clone();
            let rel = release.clone();
            blockers.push(Box::new(move || {
                let name = std::thread::current().name().unwrap_or("").to_string();
                let _ = tx.send(name);
                let (m, cv) = &*rel;
                let mut g = m.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            }));
        }
        on_worker_batches(blockers, Vec::new());
        for _ in 0..cap {
            let name = entered_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("tex-conv worker entered");
            assert!(name.starts_with("stream tex-conv "), "expected dedicated tex-conv worker, got {name:?}");
        }

        // Submit a DirectStorage memory request while all tex-conv workers are blocked.
        unsafe {
            let (queue, status, enqueue, enqueue_status, submit_fn, is_complete, close) = game_queue();
            let src = vec![0x5Au8; 4096];
            let mut dst = vec![0u8; 4096];
            enqueue(queue, &memory_request(&src, &mut dst));
            enqueue_status(queue, status, 0);
            submit_fn(queue);
            let t = std::time::Instant::now();
            while is_complete(status, 0) == 0 {
                assert!(t.elapsed() < std::time::Duration::from_secs(2), "DirectStorage request starved by blocked tex-conv workers");
                std::thread::yield_now();
            }
            assert_eq!(dst, src);
            close(queue);
        }

        // Unblock tex-conv workers cleanly.
        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
    }

    #[test]
    fn carry_ns_to_us_preserves_submicrosecond_totals() {
        let mut rem = 0u64;
        assert_eq!(carry_ns_to_us(&mut rem, 400), 0);
        assert_eq!(rem, 400);
        assert_eq!(carry_ns_to_us(&mut rem, 400), 0);
        assert_eq!(rem, 800);
        assert_eq!(carry_ns_to_us(&mut rem, 400), 1);
        assert_eq!(rem, 200);

        // 1,000 sub-microsecond decodes of 333 ns each must accumulate to 333 us (not 0 us).
        let mut rem2 = 0u64;
        let mut total_us = 0u64;
        for _ in 0..1_000 {
            total_us += carry_ns_to_us(&mut rem2, 333);
        }
        assert_eq!(total_us, 333);
        assert_eq!(rem2, 0);

        // High-32-bit FILETIME conversion check: 10 seconds = 100_000_000 ticks (100 ns each).
        let ft = windows::Win32::Foundation::FILETIME {
            dwLowDateTime: 0x0000_0000,
            dwHighDateTime: 1,
        };
        assert_eq!(filetime_us(ft), (1u64 << 32) / 10);
    }

    #[test]
    fn per_codec_decode_timers_track_codecs_and_worker_cpu() {
        // Ensure worker pool is initialized so `worker_cpu_us()` reports live worker handles.
        let _ = workers();
        let (n_workers, _, _) = worker_cpu_us().expect("worker handles initialized");
        assert!(n_workers >= 2, "expected >= 2 stream workers, got {n_workers}");

        let plain_src = vec![0xA5u8; 256 * 1024];
        let mut plain_dst = vec![0u8; plain_src.len()];
        let plain_before = BY_CODEC[0][3].get();
        let total_before = DECODE_US.get();
        // Repeat enough copies to reliably cross at least several microseconds even on fast CPUs.
        for _ in 0..64 {
            assert_eq!(decode(0, &plain_src, &mut plain_dst), S_OK);
        }
        let plain_after = BY_CODEC[0][3].get();
        assert!(plain_after > plain_before, "plain decode timer must advance ({plain_before} -> {plain_after})");

        // Build a valid stored-block zlib stream of 64 KiB (Adler-32 + RFC 1950 framing).
        let data: Vec<u8> = (0..65536u32).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
        let mut z = vec![0x78, 0x01];
        for (idx, chunk) in data.chunks(32768).enumerate() {
            let last = u8::from((idx + 1) * 32768 >= data.len());
            let len = chunk.len() as u16;
            z.push(last);
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(chunk);
        }
        z.extend_from_slice(&inflate::adler32(&data).to_be_bytes());
        let mut z_dst = vec![0u8; data.len()];
        let zlib_before = BY_CODEC[8][3].get();
        for _ in 0..32 {
            assert_eq!(decode(OPT_ZLIB, &z, &mut z_dst), S_OK);
        }
        assert_eq!(z_dst, data);
        let zlib_after = BY_CODEC[8][3].get();
        let total_after = DECODE_US.get();
        assert!(zlib_after > zlib_before, "zlib decode timer must advance ({zlib_before} -> {zlib_after})");
        assert!(
            total_after >= total_before + (plain_after - plain_before).min(1) + (zlib_after - zlib_before).min(1),
            "DECODE_US must advance alongside per-codec timers"
        );
        let counters = host::counters();
        assert!(counters.iter().any(|(n, _)| *n == "stream: microseconds decoding, plain"));
        assert!(counters.iter().any(|(n, _)| *n == "stream: microseconds decoding, zlib"));
    }

    trait WideZ {
        fn encode_wide_z(&self) -> Vec<u16>;
    }
    impl WideZ for std::ffi::OsStr {
        fn encode_wide_z(&self) -> Vec<u16> {
            use std::os::windows::ffi::OsStrExt;
            self.encode_wide().chain([0]).collect()
        }
    }
}
