//! The listener (`VICTORY_LISTEN=1`): every method table and export of ours handed to the game
//! goes through `listen`, which, when the switch is on, puts a thunk in front of each entry.
//! Each thunk calls its target and comes back, and records per (table, slot, caller): the
//! call count, the first call's four integer arguments and what it returned, and the latest
//! call's. Off (the default), `listen` hands the entry back unchanged: nothing is in the path.
//!
//! The thunk has a real frame with unwind information, so stack walks and exceptions go
//! through it; it copies the caller's first 16 stack arguments into its own outgoing area, so
//! the target sees them where it expects them (every entry of ours takes fewer).
//!
//! `logs_dir()\<run>.calls.tsv` is written at exit, at a STOP, at a CRASH and by the stall
//! reporter, ordered by first call: order, table, slot, caller (the return address as
//! module+offset), first_frame (-1 before the first present), calls, args and returned (the
//! first call's rcx rdx r8 r9 and rax), accepted, rejected, unjudged. Lane X's ANSWERS.tsv
//! joins on (table, slot, caller).

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// The most callers kept per (table, slot); the rest are counted.
const CALLERS: usize = 32;
// A caller's index shares a word with a time stamp in the thunk's frame (`before`).
const _: () = assert!(CALLERS < 64);

/// The threads that count a caller's calls in a cell of their own; the rest share the last cell.
const COUNT_CELLS: usize = 64;

/// One thread's count of one caller's calls, on a cache line of its own.
#[repr(align(64))]
struct CountCell(AtomicU64);

/// A caller's calls by thread. A listened call writes nothing another thread reads or writes: its
/// count is a plain load and store of the calling thread's own cell. Shared counts cost every
/// call a locked add, and the game's recording threads call one entry from one place side by
/// side, so each call also waited for the line the count is on: 335 ns a call with eight threads,
/// against 14 ns alone (`a_listened_calls_cost`).
struct Counts(Box<[CountCell; COUNT_CELLS]>);

impl Counts {
    fn new() -> Counts {
        Counts(Box::new([const { CountCell(AtomicU64::new(0)) }; COUNT_CELLS]))
    }
    #[inline]
    fn one_more(&self) {
        let k = my_count_cell();
        let cell = &self.0[k].0;
        if k < COUNT_CELLS - 1 {
            // This thread's own cell: no other thread writes it.
            cell.store(cell.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
        } else {
            cell.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn sum(&self) -> u64 {
        self.0.iter().map(|c| c.0.load(Ordering::Relaxed)).sum()
    }
}

/// Count cells given back by threads that ended (their counts stay in them; the next new thread
/// goes on in the cell).
static FREE_COUNT_CELLS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The calling thread's count cell, given back when the thread ends.
struct MyCountCell(usize);
impl Drop for MyCountCell {
    fn drop(&mut self) {
        if self.0 < COUNT_CELLS - 1 {
            if let Ok(mut free) = FREE_COUNT_CELLS.lock() {
                free.push(self.0);
            }
        }
    }
}
thread_local! {
    static MY_COUNT_CELL: MyCountCell = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let given_back = FREE_COUNT_CELLS.lock().ok().and_then(|mut f| f.pop());
        MyCountCell(given_back.unwrap_or_else(|| NEXT.fetch_add(1, Ordering::Relaxed).min(COUNT_CELLS - 1)))
    };
}

/// The calling thread's cell: its own, or the shared last one (past `COUNT_CELLS - 1` threads at
/// once, or a thread that is ending).
#[inline]
fn my_count_cell() -> usize {
    MY_COUNT_CELL.try_with(|c| c.0).unwrap_or(COUNT_CELLS - 1)
}

/// Lock-free per-caller slot: hot `before()`/`after()` paths scan `0..callers_len` and count the
/// call without acquiring any mutex. `register` is only locked once per distinct caller return
/// address (at most `CALLERS` times per site for the whole run). The latest call's arguments and
/// result are kept only while a watch is armed (`ARMED`: the acceptance report reads them).
struct CallerSlot {
    ret: AtomicUsize,
    /// Made when the caller is registered, before `callers_len` shows the slot.
    calls: OnceLock<Counts>,
    /// The frame of its first call (presents so far), -1 before the first present.
    first_frame: AtomicI64,
    first_args: [AtomicU64; 4],
    first_ret_set: AtomicBool,
    first_ret: AtomicU64,
    last_args: [AtomicU64; 4],
    last_ret_set: AtomicBool,
    last_ret: AtomicU64,
    accepted: AtomicU64,
    rejected: AtomicU64,
}

impl CallerSlot {
    const fn new() -> Self {
        Self {
            ret: AtomicUsize::new(0),
            calls: OnceLock::new(),
            first_frame: AtomicI64::new(-1),
            first_args: [const { AtomicU64::new(0) }; 4],
            first_ret_set: AtomicBool::new(false),
            first_ret: AtomicU64::new(0),
            last_args: [const { AtomicU64::new(0) }; 4],
            last_ret_set: AtomicBool::new(false),
            last_ret: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }
    /// The caller's calls so far, over every thread.
    fn calls(&self) -> u64 {
        self.calls.get().map_or(0, Counts::sum)
    }
    /// One more call, with its arguments when the latest call's are kept.
    #[inline]
    fn called(&self, args: &[u64; 4]) {
        if let Some(c) = self.calls.get() {
            c.one_more();
        }
        if ARMED.load(Ordering::Relaxed) {
            for (dst, &val) in self.last_args.iter().zip(args.iter()) {
                dst.store(val, Ordering::Relaxed);
            }
        }
    }
    #[inline]
    fn first_args_val(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.first_args[i].load(Ordering::Relaxed))
    }
    #[inline]
    fn last_args_val(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.last_args[i].load(Ordering::Relaxed))
    }
    #[inline]
    fn first_ret_val(&self) -> Option<u64> {
        self.first_ret_set.load(Ordering::Acquire).then(|| self.first_ret.load(Ordering::Relaxed))
    }
    #[inline]
    fn last_ret_val(&self) -> Option<u64> {
        self.last_ret_set.load(Ordering::Acquire).then(|| self.last_ret.load(Ordering::Relaxed))
    }
}

pub(crate) struct Site {
    table: String,
    slot: u32,
    /// The entry as the frame meter's start gap names it: `table[slot]`, or the export's name.
    name: String,
    target: usize,
    order: AtomicU64,
    callers_len: AtomicUsize,
    callers: Box<[CallerSlot; CALLERS]>,
    register: Mutex<()>,
    overflow: AtomicU64,
}

impl Site {
    /// Every call of the entry so far: its kept callers' and the others'.
    fn calls(&self) -> u64 {
        let len = self.callers_len.load(Ordering::Acquire);
        self.callers[..len].iter().map(CallerSlot::calls).sum::<u64>() + self.overflow.load(Ordering::Relaxed)
    }
}

static SITES: Mutex<Vec<&'static Site>> = Mutex::new(Vec::new());
static ORDER: AtomicU64 = AtomicU64::new(0);

/// Whether the switch is on (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LISTEN").as_deref() == Ok("1"))
}

/// Entry `slot` of `table`, function `f`: `f` itself when the listener is off, else a thunk
/// that records each call and calls `f`. A null `f` is handed back as it is.
pub fn listen(table: &str, slot: u32, f: usize) -> usize {
    if !on() || f == 0 {
        return f;
    }
    // One thunk per entry, however often it is bound.
    static MADE: Mutex<Option<std::collections::HashMap<(String, u32, usize), usize>>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(Default::default);
    if let Some(&t) = made.get(&(table.to_string(), slot, f)) {
        return t;
    }
    let s: &'static Site = Box::leak(Box::new(Site {
        table: table.to_string(),
        slot,
        name: if table.contains('!') { table.to_string() } else { format!("{table}[{slot}]") },
        target: f,
        order: AtomicU64::new(0),
        callers_len: AtomicUsize::new(0),
        callers: Box::new([const { CallerSlot::new() }; CALLERS]),
        register: Mutex::new(()),
        overflow: AtomicU64::new(0),
    }));
    SITES.lock().unwrap_or_else(|e| e.into_inner()).push(s);
    let t = crate::bind::emit_thunk(s as *const Site as usize, victory_listen_common as *const () as usize);
    made.insert((table.to_string(), slot, f), t);
    t
}

/// A whole method table: each entry through `listen`.
pub fn listen_table(table: &str, entries: &mut [usize]) {
    if on() {
        for (i, e) in entries.iter_mut().enumerate() {
            *e = listen(table, i as u32, *e);
        }
    }
}

// Frame (0x118 below the return address): [0..0x20) home, [0x20..0xa0) 16 stack arguments
// for the target, [0xa0..0xc0) rcx rdx r8 r9, 0xc0 the site, 0xc8 the target, [0xd0..0x110)
// xmm0-3, 0x110 the caller's index. The return address is at 0x118, the caller's fifth
// argument at 0x140.
std::arch::global_asm!(
    ".globl victory_listen_common",
    ".p2align 4",
    ".seh_proc victory_listen_common",
    "victory_listen_common:",
    "sub rsp, 0x118", ".seh_stackalloc 0x118",
    ".seh_endprologue",
    "mov [rsp+0xa0], rcx", "mov [rsp+0xa8], rdx", "mov [rsp+0xb0], r8", "mov [rsp+0xb8], r9",
    "mov [rsp+0xc0], r11",
    "movdqu [rsp+0xd0], xmm0", "movdqu [rsp+0xe0], xmm1", "movdqu [rsp+0xf0], xmm2", "movdqu [rsp+0x100], xmm3",
    "mov rcx, r11",
    "mov rdx, [rsp+0x118]",
    "lea r8, [rsp+0xa0]",
    "lea r9, [rsp+0x110]",
    "call {before}",
    "mov [rsp+0xc8], rax",
    "xor r10d, r10d",
    "2:",
    "mov rax, [rsp+0x140+r10*8]",
    "mov [rsp+0x20+r10*8], rax",
    "inc r10",
    "cmp r10, 16",
    "jb 2b",
    "mov rcx, [rsp+0xa0]", "mov rdx, [rsp+0xa8]", "mov r8, [rsp+0xb0]", "mov r9, [rsp+0xb8]",
    "movdqu xmm0, [rsp+0xd0]", "movdqu xmm1, [rsp+0xe0]", "movdqu xmm2, [rsp+0xf0]", "movdqu xmm3, [rsp+0x100]",
    "call qword ptr [rsp+0xc8]",
    "mov [rsp+0xa0], rax",
    "movdqu [rsp+0xd0], xmm0",
    "mov rcx, [rsp+0xc0]",
    "mov rdx, [rsp+0x110]",
    "mov r8, rax",
    "call {after}",
    "mov rax, [rsp+0xa0]",
    "movdqu xmm0, [rsp+0xd0]",
    "add rsp, 0x118",
    "ret",
    ".seh_endproc",
    before = sym before,
    after = sym after,
);
extern "C" {
    fn victory_listen_common();
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetLastError() -> u32;
    fn SetLastError(e: u32);
}

#[cold]
fn register_caller(s: &Site, ret: usize, args: &[u64; 4]) -> u64 {
    let _g = s.register.lock().unwrap_or_else(|e| e.into_inner());
    let len = s.callers_len.load(Ordering::Relaxed);
    for i in 0..len {
        let slot = &s.callers[i];
        if slot.ret.load(Ordering::Relaxed) == ret {
            slot.called(args);
            return i as u64 + 1;
        }
    }
    if len < CALLERS {
        let p = crate::meter::presents();
        let slot = &s.callers[len];
        slot.ret.store(ret, Ordering::Relaxed);
        slot.calls.get_or_init(Counts::new).one_more();
        slot.first_frame.store(if p == 0 { -1 } else { p as i64 }, Ordering::Relaxed);
        for (i, &val) in args.iter().enumerate() {
            slot.first_args[i].store(val, Ordering::Relaxed);
            slot.last_args[i].store(val, Ordering::Relaxed);
        }
        s.callers_len.store(len + 1, Ordering::Release);
        len as u64 + 1
    } else {
        s.overflow.fetch_add(1, Ordering::Relaxed);
        0
    }
}

extern "C" fn before(s: &Site, ret: usize, args: &[u64; 4], idx: &mut u64) -> usize {
    let err = unsafe { GetLastError() };
    if s.order.load(Ordering::Relaxed) == 0 {
        let n = ORDER.fetch_add(1, Ordering::Relaxed) + 1;
        // Before the first present, each call's first time is a boot step (think tank a5): the
        // boot read as the game's own order of first calls, seconds from launch on each.
        if s.order.compare_exchange(0, n, Ordering::Relaxed, Ordering::Relaxed).is_ok() && crate::meter::presents() == 0 {
            crate::meter::boot(&if s.table.contains('!') { format!("first call {}", s.table) } else { format!("first call {}[{}]", s.table, s.slot) });
        }
    }
    let len = s.callers_len.load(Ordering::Acquire);
    let mut found = 0u64;
    for i in 0..len {
        let slot = &s.callers[i];
        if slot.ret.load(Ordering::Relaxed) == ret {
            slot.called(args);
            found = i as u64 + 1;
            break;
        }
    }
    let found = if found != 0 { found } else { register_caller(s, ret, args) };
    // The caller's index (at most `CALLERS`) in the low 6 bits; above them the time now while the
    // frame meter's start gap is open (0: closed), which `after` takes the call's length from.
    *idx = found | crate::frames::gap_call_begins() << 6;
    unsafe { SetLastError(err) };
    s.target
}

extern "C" fn after(s: &'static Site, idx: u64, rax: u64) {
    let began = idx >> 6;
    if began != 0 {
        let err = unsafe { GetLastError() };
        crate::frames::gap_call_ends(began, &s.name);
        unsafe { SetLastError(err) };
    }
    let idx = idx & 63;
    if idx == 0 {
        return;
    }
    let slot = &s.callers[idx as usize - 1];
    if ARMED.load(Ordering::Relaxed) {
        slot.last_ret.store(rax, Ordering::Relaxed);
        if !slot.last_ret_set.load(Ordering::Relaxed) {
            slot.last_ret_set.store(true, Ordering::Release);
        }
    }
    if !slot.first_ret_set.load(Ordering::Relaxed) {
        slot.first_ret.store(rax, Ordering::Relaxed);
        slot.first_ret_set.store(true, Ordering::Release);
    }
}

/// The latest listened call from the game code that returns to `ret`: (table, slot, its
/// arguments, what we returned), for the acceptance report.
pub(crate) fn last_from(ret: usize) -> Option<(String, u32, [u64; 4], Option<u64>)> {
    let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    sites.iter().find_map(|s| {
        let len = s.callers_len.load(Ordering::Acquire);
        (0..len).find_map(|i| {
            let x = &s.callers[i];
            (x.ret.load(Ordering::Relaxed) == ret).then(|| (s.table.clone(), s.slot, x.last_args_val(), x.last_ret_val()))
        })
    })
}

/// Count a judged answer for the call returning to `ret`.
pub(crate) fn judged(ret: usize, accepted: bool) {
    let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    for s in sites.iter() {
        let len = s.callers_len.load(Ordering::Acquire);
        for i in 0..len {
            let x = &s.callers[i];
            if x.ret.load(Ordering::Relaxed) == ret {
                if accepted {
                    x.accepted.fetch_add(1, Ordering::Relaxed);
                } else {
                    x.rejected.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        }
    }
}

/// (calls judged, rejected, unjudged) over every listened call.
pub fn totals() -> (u64, u64, u64) {
    totals_now()
}

/// `totals` with try_lock throughout (a crash or a stall may have stopped a holder).
fn totals_now() -> (u64, u64, u64) {
    let Ok(sites) = SITES.try_lock() else { return (0, 0, 0) };
    let (mut j, mut r, mut all) = (0, 0, 0);
    for s in sites.iter() {
        all += s.calls();
        let len = s.callers_len.load(Ordering::Acquire);
        for i in 0..len {
            let x = &s.callers[i];
            let acc = x.accepted.load(Ordering::Relaxed);
            let rej = x.rejected.load(Ordering::Relaxed);
            j += acc + rej;
            r += rej;
        }
    }
    (j, r, all.saturating_sub(j))
}

/// The file: `logs_dir()\<run>.calls.tsv` (run: `VICTORY_RUN`, else "listen").
pub fn file() -> std::path::PathBuf {
    crate::paths::logs_dir().join(format!("{}.calls.tsv", run_name()))
}

pub fn run_name() -> String {
    std::env::var("VICTORY_RUN").unwrap_or_else(|_| "listen".into())
}

static AT_WRITE: std::sync::RwLock<Vec<fn()>> = std::sync::RwLock::new(Vec::new());

/// A higher crate's own gathering file, written with the calls: at exit, stop, crash and stall
/// (each must be quick and take no lock a stopped thread may hold).
pub fn on_write(f: fn()) {
    AT_WRITE.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

/// Write the calls so far (again each time: the last write is the whole run's).
pub(crate) fn write() {
    static WRITING: AtomicBool = AtomicBool::new(false);
    if let Ok(fs) = AT_WRITE.try_read() {
        for f in fs.iter() {
            f();
        }
    }
    if (!on() && gather() == Gather::Stop) || WRITING.swap(true, Ordering::AcqRel) {
        return;
    }
    if gather() != Gather::Stop {
        write_holes();
    }
    summary();
    if on() {
        write_calls();
    }
    WRITING.store(false, Ordering::Release);
}

fn write_calls() {
    let mut rows: Vec<(u64, String)> = Vec::new();
    // try_lock throughout: a crash or a stall may have stopped a thread holding one.
    if let Ok(sites) = SITES.try_lock() {
        for s in sites.iter() {
            let order = s.order.load(Ordering::Relaxed);
            if order == 0 {
                continue;
            }
            let len = s.callers_len.load(Ordering::Acquire);
            for i in 0..len {
                let x = &s.callers[i];
                let first_args = x.first_args_val();
                let args = first_args.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(",");
                let ret = x.first_ret_val().map_or("-".into(), |r| format!("{r:#x}"));
                let calls = x.calls();
                let accepted = x.accepted.load(Ordering::Relaxed);
                let rejected = x.rejected.load(Ordering::Relaxed);
                let unjudged = calls.saturating_sub(accepted + rejected);
                rows.push((
                    order,
                    format!(
                        "{order}\t{}\t{}\t{}\t{}\t{calls}\t{args}\t{ret}\t{accepted}\t{rejected}\t{unjudged}",
                        s.table,
                        s.slot,
                        crate::crash::place(x.ret.load(Ordering::Relaxed)),
                        x.first_frame.load(Ordering::Relaxed),
                    ),
                ));
            }
            let o = s.overflow.load(Ordering::Relaxed);
            if o > 0 {
                rows.push((order, format!("{order}\t{}\t{}\tother callers\t-\t{o}\t-\t-\t0\t0\t{o}", s.table, s.slot)));
            }
        }
    }
    rows.sort_by_key(|r| r.0);
    let mut text = String::from("order\ttable\tslot\tcaller\tfirst_frame\tcalls\targs\treturned\taccepted\trejected\tunjudged\n");
    for (_, r) in rows {
        text.push_str(&r);
        text.push('\n');
    }
    let p = file();
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    if let Err(e) = std::fs::write(&p, text) {
        crate::log!("host: listener: {} not written: {e}", p.display());
    }
}

// ---------------------------------------------------------------------------------------
// Gathering runs (`VICTORY_UNWRITTEN`, diag builds only; a release build ignores it): a call
// to an unwritten method or import no longer stops the run. It is counted and logged once
// with its caller, and answered so the game goes on; `<run>.unwritten.tsv` lists every one.
//   continue: a method answers E_NOTIMPL; an import answers 0 with last error 120
//             (ERROR_CALL_NOT_IMPLEMENTED)
//   ok:       0 (S_OK) from either; outputs are left as the caller set them, since the
//             signature is not known
// Nothing is concluded from the picture or the timing of such a run: it only gathers.

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Gather {
    Stop,
    Continue,
    Ok,
}

pub(crate) fn gather() -> Gather {
    static MODE: OnceLock<Gather> = OnceLock::new();
    if cfg!(test) {
        return gather_mode(); // the tests set it as they go
    }
    *MODE.get_or_init(|| {
        let m = gather_mode();
        if m != Gather::Stop {
            crate::log!("host: gathering run: unwritten calls answer {} and the game goes on (nothing is concluded from this run's picture or timing)", if m == Gather::Ok { "success" } else { "a failure" });
        }
        m
    })
}

fn gather_mode() -> Gather {
    {
        let m = match std::env::var("VICTORY_UNWRITTEN").as_deref() {
            Ok("continue") => Gather::Continue,
            Ok("ok") => Gather::Ok,
            _ => return Gather::Stop,
        };
        if !cfg!(debug_assertions) {
            crate::log!("host: VICTORY_UNWRITTEN is for diag builds only; this build stops at an unwritten call");
            return Gather::Stop;
        }
        m
    }
}

struct Hole {
    table: String,
    name: String,
    answered: &'static str,
    count: u64,
    callers: Vec<usize>,
    more_callers: u64,
    args: [u64; 4],
}

static HOLES: Mutex<Vec<Hole>> = Mutex::new(Vec::new());
static HOLE_CALLS: crate::Counter = crate::Counter::new("host: gathering: calls to unwritten methods and imports answered and gone past");

std::arch::global_asm!(
    ".globl victory_answer_notimpl",
    "victory_answer_notimpl:",
    "mov eax, 0x80004001",
    "ret",
    ".globl victory_answer_zero",
    "victory_answer_zero:",
    "xor eax, eax",
    "ret",
);
extern "C" {
    fn victory_answer_notimpl();
    fn victory_answer_zero();
}

/// An unwritten `table!name` called from `ret` with `args`: in a gathering run, where to go
/// instead of stopping (an answer stub); None to stop as before.
pub(crate) fn unwritten_hit(table: &str, name: &str, method: bool, ret: usize, args: &[u64; 4]) -> Option<usize> {
    let mode = gather();
    if mode == Gather::Stop {
        return None;
    }
    let (answer, said): (usize, &'static str) = match (mode, method) {
        (Gather::Ok, _) => (victory_answer_zero as *const () as usize, "S_OK (0), outputs untouched"),
        (_, true) => (victory_answer_notimpl as *const () as usize, "E_NOTIMPL"),
        (_, false) => (victory_answer_zero as *const () as usize, "0, last error 120"),
    };
    HOLE_CALLS.hit();
    let mut h = HOLES.lock().unwrap_or_else(|e| e.into_inner());
    match h.iter_mut().find(|x| x.table == table && x.name == name) {
        Some(x) => {
            x.count += 1;
            if !x.callers.contains(&ret) {
                if x.callers.len() < CALLERS {
                    x.callers.push(ret);
                } else {
                    x.more_callers += 1;
                }
            }
        }
        None => {
            drop(h);
            crate::log!("UNWRITTEN {table}!{name} from {}: answered {said}, the run goes on", crate::crash::place(ret));
            HOLES.lock().unwrap_or_else(|e| e.into_inner()).push(Hole { table: table.into(), name: name.into(), answered: said, count: 1, callers: vec![ret], more_callers: 0, args: *args });
        }
    }
    Some(answer)
}

fn write_holes() {
    let Ok(h) = HOLES.try_lock() else { return };
    let mut text = String::from("table\tslot\tcallers\tcount\targs\tanswered\n");
    for x in h.iter() {
        let callers = x.callers.iter().map(|&c| crate::crash::place(c)).collect::<Vec<_>>().join(",");
        let more = if x.more_callers > 0 { format!(",+{} more", x.more_callers) } else { String::new() };
        let args = x.args.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(",");
        text.push_str(&format!("{}\t{}\t{callers}{more}\t{}\t{args}\t{}\n", x.table, x.name, x.count, x.answered));
    }
    let p = crate::paths::logs_dir().join(format!("{}.unwritten.tsv", run_name()));
    let _ = std::fs::create_dir_all(p.parent().unwrap());
    let _ = std::fs::write(&p, text);
}

/// The run's one summary line: methods called, unwritten, rejected, unjudged.
fn summary() {
    let called = SITES.try_lock().map(|s| s.iter().filter(|x| x.calls() > 0).count()).unwrap_or(0);
    let unwritten = HOLES.try_lock().map(|h| h.len()).unwrap_or(0);
    let (_, rejected, unjudged) = totals_now();
    crate::log!("SUMMARY methods called {called}, unwritten {unwritten}, rejected {rejected}, unjudged {unjudged}");
    // Each rejecting site once, with its count (its first hit's line carries the stack).
    if let Ok(w) = WATCHES.try_read() {
        for x in w.iter().filter(|x| x.fail && x.hits.load(Ordering::Relaxed) > 0) {
            crate::log!("SUMMARY REJECTED {} x {}", x.hits.load(Ordering::Relaxed), x.label);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Acceptance: with the listener on, lane X's sites (`sites_dir()\host.accept.txt`) are
// watched. Each is code the game reaches only when its check of one of our answers fails
// ("fail") or passes ("ok"), one site a line:
//   name  rva  len  fnv1a64  watch  fail|ok  label   # ledger; phase; note
// The label is `<table>:<slot>_<method>@ret=<module>+0x<off>`, the caller of the judged call.
// A watch is a one-byte breakpoint: on a hit the byte goes back, the hit is counted, the
// thread steps over the instruction and the breakpoint is put back, so the game runs on. A
// site that is already the game's own trap (int3) is not written; its trap is named instead.

struct Watch {
    addr: usize,
    orig: u8,
    fail: bool,
    /// A probe (`host.probe.txt`): what to log at each hit, instead of a judgement.
    probe: Option<Probe>,
    label: String,
    /// The judged call's return address (0: not known).
    ret: usize,
    /// Fail hits so far: the first is logged with its stack, the rest are counted in the summary.
    hits: AtomicU64,
}

static WATCHES: std::sync::RwLock<Vec<Watch>> = std::sync::RwLock::new(Vec::new());
static ARMED: AtomicBool = AtomicBool::new(false);
static REJECTS: crate::Counter = crate::Counter::new("host: listener: our answer rejected by the game's check (hits; one REJECTED line per site, counts in the SUMMARY)");
static ACCEPTS: crate::Counter = crate::Counter::new("host: listener: our answer accepted by the game's check");

thread_local! {
    static REARM: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Watch `addr`: `fail` if reaching it means the game refused our answer.
pub(crate) fn arm(addr: usize, fail: bool, label: &str, ret: usize) {
    let orig = crate::pe::rd::<u8>(addr);
    if orig != 0xcc {
        let mut old = 0;
        unsafe { crate::pe::VirtualProtect(addr & !0xfff, 0x2000, 0x40, &mut old) }; // read-write-execute
        crate::pe::wr(addr, 0xccu8);
    }
    let mut w = WATCHES.write().unwrap_or_else(|e| e.into_inner());
    w.push(Watch { addr, orig, fail, probe: None, label: label.to_string(), ret, hits: AtomicU64::new(0) });
    ARMED.store(true, Ordering::Release);
}

// ---- Probes (diag `VICTORY_PROBE=1`): `sites_dir()\host.probe.txt`, one site a line:
//   name  rva  len  fnv1a64  probe  max  item...   # note
// At each hit (the first `max` logged, the rest counted) a PROBE line with each item:
//   a register (rax rcx rdx rbx rsp rbp rsi rdi r8..r15): its value;
//   `[reg+0xoff]`: the 8 bytes there; `@reg+0xoff:0xlen` (or `@[reg+0xoff]:0xlen`): bytes as hex;
//   `book:reg` (or `book:[reg+0xoff]`): what our layers know of that address (`set_describer`).
//   `exe` in place of a register: the exe's base (`@exe+0xrva:0x1`, a byte of the image).
// The site stays armed (one byte, stepped over like a watch). A site that is already an int3 of
// the game's own (a trap it asks for) is not armed: its items are read from the trap's context
// when the game stops there (a trap probe, `trap_probe`).

#[derive(Clone)]
struct Probe {
    max: u64,
    items: Vec<String>,
}

static DESCRIBER: OnceLock<fn(usize) -> String> = OnceLock::new();
/// The exe's base for `exe+` probe items.
static PROBE_EXE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Trap probes: (address of the game's int3, label, items).
static TRAP_PROBES: std::sync::RwLock<Vec<(usize, String, Vec<String>)>> = std::sync::RwLock::new(Vec::new());

/// At a crash at `at` (the crash reporter, CONTEXT at `ctx`): the trap probes there, logged.
pub(crate) fn trap_probe(at: usize, ctx: usize) {
    let Ok(t) = TRAP_PROBES.try_read() else { return };
    for (addr, label, items) in t.iter().filter(|p| p.0 == at) {
        let parts: Vec<String> = items.iter().map(|i| probe_item(ctx, i)).collect();
        crate::log!("PROBE {label} at the game's trap {}: {}", crate::crash::place(*addr), parts.join(" "));
    }
}
static PROBE_HITS: crate::Counter = crate::Counter::new("host: probe hits (diag VICTORY_PROBE)");

/// What a lower layer knows of an address, for `book:` probe items (mem: region, page, tile).
pub fn set_describer(f: fn(usize) -> String) {
    let _ = DESCRIBER.set(f);
}

const REGS: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

/// A register of the CONTEXT at `ctx` (Rax at 0x78, then the CONTEXT's order).
fn reg(ctx: usize, name: &str) -> Option<u64> {
    let i = REGS.iter().position(|r| *r == name)?;
    Some(crate::pe::rd::<u64>(ctx + 0x78 + 8 * i))
}

/// Whether `[a, a+len)` can be read (committed, readable, not a guard page).
fn readable(a: usize, len: usize) -> bool {
    #[repr(C)]
    #[derive(Default)]
    struct Mbi {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        part: u16,
        size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualQuery(a: usize, m: *mut Mbi, len: usize) -> usize;
    }
    let mut at = a;
    while at < a.saturating_add(len) {
        let mut m = Mbi::default();
        // Committed, not PAGE_NOACCESS (0x1) or a guard page (0x100).
        if unsafe { VirtualQuery(at, &mut m, std::mem::size_of::<Mbi>()) } == 0 || m.state != 0x1000 || m.protect & 0x101 != 0 || m.protect == 0 {
            return false;
        }
        at = m.base + m.size;
    }
    true
}

/// `reg`, `reg+0xoff` or `[reg+0xoff]` to an address.
fn place(ctx: usize, s: &str) -> Option<usize> {
    let (deref, s) = match s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        Some(x) => (true, x),
        None => (false, s),
    };
    let (r, off) = match s.split_once('+') {
        Some((r, o)) => (r, usize::from_str_radix(o.trim_start_matches("0x"), 16).ok()?),
        None => (s, 0),
    };
    let base = if r == "exe" { PROBE_EXE.load(Ordering::Relaxed) } else { reg(ctx, r)? as usize };
    let a = base.wrapping_add(off);
    if !deref {
        return Some(a);
    }
    readable(a, 8).then(|| crate::pe::rd::<u64>(a) as usize)
}

fn probe_item(ctx: usize, item: &str) -> String {
    if let Some(v) = reg(ctx, item) {
        return format!("{item}={v:#x}");
    }
    if let Some(p) = item.strip_prefix("book:") {
        return match (place(ctx, p), DESCRIBER.get()) {
            (Some(a), Some(f)) => format!("{item}=({a:#x}: {})", f(a)),
            (a, _) => format!("{item}=({a:?}: no describer)"),
        };
    }
    if let Some(p) = item.strip_prefix('@') {
        let Some((at, len)) = p.rsplit_once(':') else { return format!("{item}=?") };
        let len = usize::from_str_radix(len.trim_start_matches("0x"), 16).unwrap_or(0).min(0x1000);
        return match place(ctx, at) {
            Some(a) if readable(a, len) => {
                let b = unsafe { std::slice::from_raw_parts(a as *const u8, len) };
                format!("{item}=({a:#x}) {}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())
            }
            a => format!("{item}=({a:?}) unreadable"),
        };
    }
    if item.starts_with('[') {
        return match place(ctx, item) {
            Some(v) => format!("{item}={v:#x}"),
            None => format!("{item}=unreadable"),
        };
    }
    format!("{item}=?")
}

/// Arm `host.probe.txt` (diag `VICTORY_PROBE=1`) against the exe at `exe_base` (a byte
/// mismatch stops, as a patch's does).
pub(crate) fn arm_probes(exe_base: usize, exe_size: usize) {
    if !cfg!(debug_assertions) || std::env::var("VICTORY_PROBE").as_deref() != Ok("1") {
        return;
    }
    PROBE_EXE.store(exe_base, Ordering::Relaxed);
    let f = crate::paths::sites_dir().join("host.probe.txt");
    let Ok(text) = std::fs::read_to_string(&f) else {
        crate::log!("host: probes asked; {} absent", f.display());
        return;
    };
    let mut n = 0;
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
        let (Some(rva), Some(len), Some(hash), Some(&"probe"), Some(max)) =
            (w.get(1).and_then(|s| hex(s)), w.get(2).and_then(|s| s.parse::<usize>().ok()), w.get(3).and_then(|s| hex(s)), w.get(4), w.get(5).and_then(|s| s.parse::<u64>().ok()))
        else {
            crate::go_on(&format!("host: {} line {}: cannot read `{line}`", f.display(), i + 1));
            continue;
        };
        let at = exe_base + rva as usize;
        if rva as usize + len > exe_size {
            crate::go_on(&format!("host: probe site {} lies outside the exe", w[0]));
            continue;
        }
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        if crate::pe::fnv(bytes) != hash {
            crate::go_on(&format!("host: probe site {} does not match: found {:016x}", w[0], crate::pe::fnv(bytes)));
            continue;
        }
        let orig = crate::pe::rd::<u8>(at);
        if orig == 0xcc {
            // The game's own trap: read at the crash, never armed (stepping over it would trap).
            TRAP_PROBES.write().unwrap_or_else(|e| e.into_inner()).push((at, w[0].to_string(), w[6..].iter().map(|s| s.to_string()).collect()));
            n += 1;
            continue;
        }
        let mut old = 0;
        unsafe { crate::pe::VirtualProtect(at & !0xfff, 0x2000, 0x40, &mut old) }; // read-write-execute
        crate::pe::wr(at, 0xccu8);
        let probe = Probe { max, items: w[6..].iter().map(|s| s.to_string()).collect() };
        WATCHES.write().unwrap_or_else(|e| e.into_inner()).push(Watch { addr: at, orig, fail: false, probe: Some(probe), label: w[0].to_string(), ret: 0, hits: AtomicU64::new(0) });
        ARMED.store(true, Ordering::Release);
        n += 1;
    }
    crate::log!("host: {n} probe sites armed ({})", f.display());
}

/// Arm the sites file against the exe at `exe_base` (a byte mismatch stops, as a patch's does).
pub(crate) fn arm_file(exe_base: usize, exe_size: usize) {
    if !on() {
        return;
    }
    let f = crate::paths::sites_dir().join("host.accept.txt");
    let Ok(text) = std::fs::read_to_string(&f) else {
        crate::log!("host: listener on; no acceptance sites ({} absent): every call unjudged", f.display());
        return;
    };
    let mut n = 0;
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
        let (Some(rva), Some(len), Some(hash), Some(kind), Some(label)) =
            (w.get(1).and_then(|s| hex(s)), w.get(2).and_then(|s| s.parse::<usize>().ok()), w.get(3).and_then(|s| hex(s)), w.get(5), w.get(6))
        else {
            crate::go_on(&format!("host: {} line {}: cannot read `{line}`", f.display(), i + 1));
            continue;
        };
        let at = exe_base + rva as usize;
        if rva as usize + len > exe_size {
            crate::go_on(&format!("host: acceptance site {} lies outside the exe", w[0]));
            continue;
        }
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        if crate::pe::fnv(bytes) != hash {
            crate::go_on(&format!("host: acceptance site {} does not match: found {:016x}", w[0], crate::pe::fnv(bytes)));
            continue;
        }
        let ret = label
            .split_once("@ret=")
            .and_then(|(_, r)| r.split_once("+0x"))
            .and_then(|(m, off)| Some(crate::bind::module_base(m)? + usize::from_str_radix(off, 16).ok()?))
            .unwrap_or(0);
        arm(at, *kind == "fail", label, ret);
        n += 1;
    }
    crate::log!("host: listener: {n} acceptance sites watched ({})", f.display());
}

/// The label of a fail site at `addr`, for the crash report.
pub(crate) fn label_at(addr: usize) -> Option<String> {
    let w = WATCHES.try_read().ok()?;
    w.iter().find(|x| x.addr == addr && x.fail).map(|x| x.label.clone())
}

const CONTINUE: i32 = -1;
const EFLAGS: usize = 0x44;
const RIP: usize = 0xf8;

/// From the first-chance handler: a watched breakpoint, or our step after one. `ctx` is the
/// CONTEXT. None: not ours.
pub(crate) unsafe fn on_exception(code: u32, at: usize, ctx: usize) -> Option<i32> {
    if !ARMED.load(Ordering::Acquire) {
        return None;
    }
    match code {
        0x8000_0004 => {
            let a = REARM.with(|r| r.replace(0));
            if a == 0 {
                return None;
            }
            crate::pe::wr(a, 0xccu8);
            Some(CONTINUE)
        }
        0x8000_0003 => {
            let (orig, fail, label, ret, hits, probe) = {
                let w = WATCHES.read().unwrap_or_else(|e| e.into_inner());
                let x = w.iter().find(|x| x.addr == at)?;
                let n = if x.fail || x.probe.is_some() { x.hits.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
                (x.orig, x.fail, x.label.clone(), x.ret, n, x.probe.clone())
            };
            if let Some(p) = probe {
                PROBE_HITS.hit();
                if hits <= p.max {
                    let items: Vec<String> = p.items.iter().map(|i| probe_item(ctx, i)).collect();
                    crate::log!("PROBE {label} hit {hits} on thread {:?}: {}", std::thread::current().id(), items.join(" "));
                }
                crate::pe::wr(at, orig);
                crate::pe::wr(ctx + RIP, at as u64);
                crate::pe::wr(ctx + EFLAGS, crate::pe::rd::<u32>(ctx + EFLAGS) | 0x100); // one step
                REARM.with(|r| r.set(at));
                return Some(CONTINUE);
            }
            judged(ret, !fail);
            if fail && hits > 1 {
                REJECTS.hit(); // counted; the first hit's line and the summary name it
            } else if fail {
                REJECTS.hit();
                let last = last_from(ret).map_or("no listened call from that caller yet".into(), |(t, s, a, r)| {
                    let a = a.iter().map(|x| format!("{x:#x}")).collect::<Vec<_>>().join(",");
                    format!("{t} slot {s} args {a} returned {}", r.map_or("-".into(), |r| format!("{r:#x}")))
                });
                crate::log!("REJECTED {label}: the game refused our answer; last call {last}; stack {}", crate::crash::stack_at(ctx, 8));
            } else if ACCEPTS.hit() <= 4 {
                crate::log!("host: listener: accepted {label}");
            }
            if !fail && orig != 0xcc {
                // An ok site is judged once: it goes for good (some sit on polling paths, and
                // each hit costs two exceptions).
                crate::pe::wr(at, orig);
                WATCHES.write().unwrap_or_else(|e| e.into_inner()).retain(|w| w.addr != at);
                return Some(CONTINUE);
            }
            if orig == 0xcc {
                if gather() == Gather::Stop {
                    return None; // the game's own trap: it goes on to the crash report, named
                }
                // A gathering run goes past the trap; what follows it is not to be trusted.
                crate::log!("host: gathering: went past the game's own trap at {label}");
                crate::pe::wr(ctx + RIP, at as u64 + 1);
                return Some(CONTINUE);
            }
            crate::pe::wr(at, orig);
            crate::pe::wr(ctx + RIP, at as u64);
            crate::pe::wr(ctx + EFLAGS, crate::pe::rd::<u32>(ctx + EFLAGS) | 0x100); // one step
            REARM.with(|r| r.set(at));
            Some(CONTINUE)
        }
        _ => None,
    }
}

/// Tests that set the process's switches and run name (`VICTORY_LISTEN`, `VICTORY_UNWRITTEN`,
/// `VICTORY_RUN`) run one at a time: the switches decide what the others' calls do and the run
/// name names the files they read back.
#[cfg(test)]
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    static S: std::sync::Mutex<()> = std::sync::Mutex::new(());
    S.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "system" fn add(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        a + b * 10 + c * 100 + d * 1000 + e * 10_000 + f * 100_000
    }

    use super::serial;

    /// Through a listened entry: the target gets every argument (stack ones too), its result
    /// comes back, and the file names the call.
    #[test]
    fn a_listened_call_comes_back_and_is_written() {
        let _l = serial();
        std::env::set_var("VICTORY_LISTEN", "1");
        std::env::set_var("VICTORY_RUN", format!("listen-test-{}", std::process::id()));
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        assert!(on());
        let f = listen("test table", 7, add as *const () as usize);
        assert_ne!(f, add as *const () as usize, "a thunk in front");
        let g: unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(f) };
        // One call site, so one (table, slot, caller) row even when an optimized profile unrolls the loop.
        #[inline(never)]
        fn call(g: unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64) -> u64 {
            unsafe { std::hint::black_box(g)(1, 2, 3, 4, 5, 6) }
        }
        for _ in 0..3 {
            assert_eq!(call(g), 654_321);
        }
        write();
        let text = std::fs::read_to_string(file()).unwrap();
        let row = text.lines().find(|l| l.contains("test table")).expect("a row for the table");
        let c: Vec<&str> = row.split('\t').collect();
        assert_eq!((c[1], c[2], c[4], c[5], c[6], c[7], c[10]), ("test table", "7", "-1", "3", "0x1,0x2,0x3,0x4", "0x9fbf1", "3"), "{row}");
        assert_eq!(listen("test table", 7, add as *const () as usize), f, "one thunk per entry");
        assert!(c[3].contains('+'), "the caller as module+offset: {}", c[3]);
        let _ = std::fs::remove_file(file());
    }

    /// What a listened entry adds to a call, alone and with eight threads calling the one entry
    /// from the one place (as the game's recording threads call a list slot): nanoseconds a call
    /// through the thunk, beside the entry called directly. A wall-clock measurement, run by name:
    /// `cargo test --release -p host --lib a_listened_calls_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn a_listened_calls_cost() {
        let _l = serial();
        std::env::set_var("VICTORY_LISTEN", "1");
        assert!(on());
        type F = unsafe extern "system" fn(u64, u64, u64, u64, u64, u64) -> u64;
        let direct: F = add;
        let listened: F = unsafe { std::mem::transmute(listen("cost table", 1, add as *const () as usize)) };
        #[inline(never)]
        fn calls(f: F, n: u64) -> u64 {
            let mut sum = 0;
            for k in 0..n {
                sum += unsafe { std::hint::black_box(f)(k, 2, 3, 4, 5, 6) };
            }
            sum
        }
        const N: u64 = 4_000_000;
        for threads in [1usize, 8] {
            let mut ns = [0.0f64; 2];
            for (which, f) in [direct, listened].into_iter().enumerate() {
                let t = std::time::Instant::now();
                let hs: Vec<_> = (0..threads).map(|_| std::thread::spawn(move || calls(f, N))).collect();
                for h in hs {
                    std::hint::black_box(h.join().unwrap());
                }
                // Every thread's own nanoseconds a call (they run side by side).
                ns[which] = t.elapsed().as_nanos() as f64 / N as f64;
            }
            println!("{threads} thread(s): {:.1} ns a call direct, {:.1} ns listened: the listener adds {:.1} ns a call", ns[0], ns[1], ns[1] - ns[0]);
        }
    }

    /// A gathering run: an unwritten method answers E_NOTIMPL and an unwritten import 0, the
    /// caller goes on, and the file lists both with their callers and counts.
    #[test]
    fn a_gathering_run_goes_past_unwritten_calls_and_lists_them() {
        let _l = serial();
        std::env::set_var("VICTORY_UNWRITTEN", "continue");
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        std::env::set_var("VICTORY_RUN", format!("gather-test-{}", std::process::id()));
        let m = crate::unwritten("test iface", "slot 9 (+0x48)") as usize;
        let i = crate::bind::make_thunk("test.dll", "Missing", 0, 0);
        type F = unsafe extern "system" fn(u64, u64) -> u32;
        let (m, i): (F, F) = unsafe { (std::mem::transmute(m), std::mem::transmute(i)) };
        for _ in 0..2 {
            assert_eq!(unsafe { m(0x11, 0x22) }, 0x8000_4001, "a method: E_NOTIMPL");
        }
        assert_eq!(unsafe { i(1, 2) }, 0, "an import: 0");
        write_holes();
        let p = crate::paths::logs_dir().join(format!("{}.unwritten.tsv", run_name()));
        let text = std::fs::read_to_string(&p).unwrap();
        let row = text.lines().find(|l| l.starts_with("test iface\t")).expect("the method's row");
        let c: Vec<&str> = row.split('\t').collect();
        assert_eq!((c[1], c[3], c[5]), ("slot 9 (+0x48)", "2", "E_NOTIMPL"), "{row}");
        assert!(c[4].starts_with("0x11,0x22,"), "the first call's arguments: {row}");
        assert!(text.lines().any(|l| l.starts_with("test.dll\tMissing\t") && l.ends_with("0, last error 120")), "{text}");
        std::env::remove_var("VICTORY_UNWRITTEN");
        let _ = std::fs::remove_file(p);
    }

    static ANSWER: AtomicU64 = AtomicU64::new(0);
    unsafe extern "system" fn answer() -> u64 {
        ANSWER.load(Ordering::SeqCst)
    }

    /// A small piece of code that checks our answer, as a game would: `call [answer]; test
    /// rax, rax; jz fail; mov eax, 1; ret; fail: xor eax, eax; ret`. Watched both ways, it
    /// runs on and each outcome is counted against the call.
    #[test]
    fn a_checked_answer_is_judged_both_ways() {
        let _l = serial();
        std::env::set_var("VICTORY_LISTEN", "1");
        #[link(name = "kernel32", kind = "raw-dylib")]
        #[allow(clashing_extern_declarations)]
        extern "system" {
            fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
            #[link_name = "AddVectoredExceptionHandler"]
            fn add_handler(first: u32, f: unsafe extern "system" fn(*const [usize; 2]) -> i32) -> usize;
        }
        unsafe extern "system" fn handler(p: *const [usize; 2]) -> i32 {
            let (rec, ctx) = ((*p)[0], (*p)[1]);
            on_exception(crate::pe::rd::<u32>(rec), crate::pe::rd::<usize>(rec + 0x10), ctx).unwrap_or(0)
        }
        unsafe {
            add_handler(1, handler);
            let code = VirtualAlloc(0, 0x1000, 0x3000, 0x40);
            let target = listen("check table", 3, answer as *const () as usize);
            // 0: sub rsp,0x28; 4: call [rip+0x16]; 10: add rsp,0x28; 14: test rax,rax;
            // 17: jz +6; 19: mov eax,1; 24: ret; 25: xor eax,eax; 27: ret; 0x20: the target
            let mut c = vec![0x48, 0x83, 0xec, 0x28, 0xff, 0x15, 0x16, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0x48, 0x85, 0xc0, 0x74, 0x06, 0xb8, 1, 0, 0, 0, 0xc3, 0x31, 0xc0, 0xc3];
            c.resize(0x20, 0x90);
            c.extend((target as u64).to_le_bytes());
            std::ptr::copy_nonoverlapping(c.as_ptr(), code as *mut u8, c.len());
            let ret = code + 10;
            arm(code + 19, false, "check table:3_answer@ret=test", ret); // the ok branch
            arm(code + 25, true, "check table:3_answer@ret=test", ret); // the fail branch
            let f: unsafe extern "system" fn() -> u32 = std::mem::transmute(code);
            ANSWER.store(5, Ordering::SeqCst);
            assert_eq!(f(), 1);
            ANSWER.store(0, Ordering::SeqCst);
            assert_eq!(f(), 0);
            assert_eq!(f(), 0, "the watch was put back after the first hit");
            ANSWER.store(5, Ordering::SeqCst);
            assert_eq!(f(), 1, "an ok site, once judged, is gone");
            let sites = SITES.lock().unwrap();
            let s = sites.iter().find(|s| s.table == "check table").unwrap();
            assert_eq!(s.callers_len.load(Ordering::Acquire), 1);
            let c0 = &s.callers[0];
            assert_eq!(
                (
                    c0.calls(),
                    c0.accepted.load(Ordering::Relaxed),
                    c0.rejected.load(Ordering::Relaxed),
                ),
                (4, 1, 2)
            );
            assert_eq!(c0.ret.load(Ordering::Relaxed), ret);
            assert_eq!(label_at(code + 25).as_deref(), Some("check table:3_answer@ret=test"));
            // Two fail hits: one REJECTED line (the first), the count kept for the summary.
            let w = WATCHES.read().unwrap();
            assert_eq!(w.iter().find(|x| x.addr == code + 25).map(|x| x.hits.load(Ordering::Relaxed)), Some(2));
        }
    }

    /// Lock-free `before()`/`after()` across 8 concurrent threads and >CALLERS distinct return
    /// addresses registers every slot up to CALLERS exactly once, counts every call accurately,
    /// records first/last return values, and tallies overflow callers without contention or races.
    #[test]
    fn lock_free_callers_concurrent_registration_and_overflow() {
        // The latest call's values are kept while a watch is armed.
        ARMED.store(true, Ordering::Release);
        // Leaked, as every site a thunk names is.
        let site: &'static Site = Box::leak(Box::new(Site {
            table: "concurrent table".into(),
            slot: 99,
            name: "concurrent table[99]".into(),
            target: 0x1234_5678,
            order: AtomicU64::new(0),
            callers_len: AtomicUsize::new(0),
            callers: Box::new([const { CallerSlot::new() }; CALLERS]),
            register: Mutex::new(()),
            overflow: AtomicU64::new(0),
        }));
        const THREADS: usize = 8;
        const DISTINCT_RETS: usize = CALLERS + 8;
        const ITERS_PER_RET: usize = 40;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    for round in 0..ITERS_PER_RET {
                        for r in 0..DISTINCT_RETS {
                            let ret_addr = 0x7000_0000 + r * 16;
                            let args = [t as u64, round as u64, r as u64, 0xaa];
                            let mut idx = 0u64;
                            let target = before(site, ret_addr, &args, &mut idx);
                            assert_eq!(target, 0x1234_5678);
                            after(site, idx, (r as u64) + 1000);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let expected_total = (THREADS * DISTINCT_RETS * ITERS_PER_RET) as u64;
        assert_eq!(site.calls(), expected_total);
        assert_eq!(site.callers_len.load(Ordering::Acquire), CALLERS);
        let mut seen_rets = std::collections::HashSet::new();
        let mut slot_calls = 0u64;
        for i in 0..CALLERS {
            let slot = &site.callers[i];
            let r = slot.ret.load(Ordering::Relaxed);
            assert!(seen_rets.insert(r), "duplicate caller slot for ret {r:#x}");
            let c = slot.calls();
            assert_eq!(c, (THREADS * ITERS_PER_RET) as u64, "caller {r:#x} missed calls");
            slot_calls += c;
            let expected_ret = ((r - 0x7000_0000) / 16) as u64 + 1000;
            assert_eq!(slot.first_ret_val(), Some(expected_ret));
            assert_eq!(slot.last_ret_val(), Some(expected_ret));
        }
        let overflow = site.overflow.load(Ordering::Relaxed);
        assert_eq!(overflow, (THREADS * (DISTINCT_RETS - CALLERS) * ITERS_PER_RET) as u64);
        assert_eq!(slot_calls + overflow, expected_total);
    }
}
