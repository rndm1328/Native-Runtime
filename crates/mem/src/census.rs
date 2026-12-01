//! Gathering-run censuses (diag builds only; nothing is concluded from such a run's timing):
//! - writers (`VICTORY_CENSUS_WRITERS=1`): every instruction that writes a range the card reads or
//!   we translate. The ranges are the game's GPU-visible regions by class (graphics heap parts,
//!   the write-only pool and placeholder area with its upload pieces, the streaming window and
//!   views, the card-read commits), and any range a higher crate names with `range` (gfx's view
//!   table and its ring). Their pages are kept read-only; a write faults once.
//! - objects (`VICTORY_CENSUS_OBJECTS=1`): every read and write inside the objects we hand the
//!   game. A crate makes an object's memory with `object` in this mode: its own state in
//!   ordinary memory in front, the part the game reads in pages kept inaccessible. Offsets are
//!   the game's, from the pointer it holds; one past the length still counts against the object,
//!   which measures how far the game reads.
//!
//! A fault records the instruction, opens that one 4 KiB page, single-steps the instruction, and
//! closes the page again. A write also counts the bytes it changed, from a 64-byte window at the
//! target, read before and after. Written at exit, stop, crash and stall (`host::on_write`):
//! `<run>.writers.tsv` (writer, range, count, bytes changed, first offsets, source) and
//! `<run>.objects.tsv` (instruction, kind, offset, read or write, count, source).
//!
//! **Limits.** Counts are a lower bound: while one thread's page is open for its single step,
//! another thread's write to that page goes by unseen. A protection the game changes itself
//! (XMemProtect) is not followed. Object memory is never given back in this mode.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, Once, OnceLock, RwLock};
use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::*;

use crate::MapEvent;

const SYS_PAGE: usize = 4096;
const WINDOW: usize = 64;
const FIRST_OFFSETS: usize = 4;

/// Region classes the census watches for writers: every one the card reads or we translate.
const WATCHED: &[&str] = &[
    "streaming GPU window",
    "streaming pool view",
    "write-only placeholder area",
    "coherent pool",
    "write-only pool",
    "graphics read-write commit",
    "write-only commit, uncached",
    "graphics heap part (GPU read-only)",
    "graphics heap part (GPU read-only, write-combined)",
    "graphics heap part (tables and constants)",
    "graphics heap part (write-combined)",
    "graphics heap part (cached)",
];

fn switch(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1") && (cfg!(debug_assertions) || cfg!(test))
}

/// The writers census is on for the game's regions (diag builds).
fn regions_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_CENSUS_WRITERS"))
}

#[cfg(test)]
static TEST_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn test_on() -> bool {
    #[cfg(test)]
    return TEST_ON.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// The writers census is on (diag builds).
pub fn writers_on() -> bool {
    regions_on() || test_on()
}

/// The object census is on (diag builds): make the objects handed to the game with `object`.
pub fn objects_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_CENSUS_OBJECTS")) || test_on()
}

/// What a closed page is: in a writer range (read-only) or object memory (no access).
#[derive(Clone, Copy, PartialEq)]
enum Watch {
    Range,
    Object,
}

/// Closed chunks: start -> (length, protection to open with, protection when closed, kind).
static CLOSED: RwLock<BTreeMap<usize, (usize, u32, u32, Watch)>> = RwLock::new(BTreeMap::new());
/// Named writer ranges: start -> (length, name).
static RANGES: RwLock<BTreeMap<usize, (usize, &'static str)>> = RwLock::new(BTreeMap::new());
/// Objects by the start of their watched part: (bytes the game sees before it, kind, watched bytes).
static OBJECTS: RwLock<BTreeMap<usize, (usize, &'static str, usize)>> = RwLock::new(BTreeMap::new());
/// Each kind's objects, by the start of their watched part.
static KINDS: Mutex<Option<HashMap<&'static str, Vec<usize>>>> = Mutex::new(None);
/// Faults so far per (kind, page of the watched part); a pair at the budget is watched no more.
static SPENT: Mutex<Option<HashMap<(&'static str, usize), u64>>> = Mutex::new(None);
static EXHAUSTED: RwLock<Vec<(&'static str, usize)>> = RwLock::new(Vec::new());

/// Faults per (object kind, page) before that page of every object of the kind is let go
/// (`VICTORY_CENSUS_OBJECT_BUDGET`, default 300): a hot field (a list's cursor, read on every
/// call) is measured and then costs nothing. Counts on such a page stop there: the report says so.
fn budget() -> u64 {
    #[cfg(test)]
    if let n @ 1.. = TEST_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
        return n;
    }
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("VICTORY_CENSUS_OBJECT_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(300))
}
#[cfg(test)]
static TEST_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn exhausted(kind: &str, page: usize) -> bool {
    EXHAUSTED.read().unwrap().iter().any(|&(k, p)| k == kind && p == page)
}

/// Page `page` of every object of `kind` is let go: opened and no longer closed.
fn let_go(kind: &'static str, page: usize) {
    EXHAUSTED.write().unwrap().push((kind, page));
    let starts: Vec<usize> = KINDS.lock().unwrap().as_ref().and_then(|m| m.get(kind).cloned()).unwrap_or_default();
    let objs = OBJECTS.read().unwrap();
    let mut c = CLOSED.write().unwrap();
    for s in starts {
        if objs.get(&s).is_some_and(|o| page * SYS_PAGE < o.2) {
            let at = s + page * SYS_PAGE;
            protect(at, SYS_PAGE, PAGE_READWRITE.0);
            forget(&mut c, at, SYS_PAGE);
        }
    }
}
static LET_GO: host::Counter = host::Counter::new("mem: census: object pages let go at their fault budget (counts there stop)");

#[derive(Default)]
struct Writes {
    count: u64,
    bytes: u64,
    offsets: Vec<usize>,
    /// Pages written (the first 1,024), to mark the row when one is let go.
    pages: std::collections::HashSet<usize>,
    more_pages: bool,
}

/// Write faults per watched page before the page is let go (`VICTORY_CENSUS_WRITER_BUDGET`,
/// default 300). Protection is per page, so a page let go is no longer watched for any writer;
/// rows that wrote one are marked. Faulting is the only way to learn the writing instruction: a
/// write watch (`GetWriteWatch`) names dirty pages, not who wrote them, and hardware store
/// sampling (IBS) or data breakpoints need a driver or cover four addresses.
fn writer_budget() -> u64 {
    #[cfg(test)]
    if let n @ 1.. = TEST_WRITER_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
        return n;
    }
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("VICTORY_CENSUS_WRITER_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(300))
}
#[cfg(test)]
static TEST_WRITER_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Write faults per watched page so far, and the pages let go at the budget.
static PAGE_SPENT: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
static PAGES_GONE: RwLock<Option<std::collections::HashSet<usize>>> = RwLock::new(None);
static PAGES_LET_GO: host::Counter = host::Counter::new("mem: census: written pages let go at their fault budget (counts there stop)");

/// (writer, range start) -> what it wrote.
static WRITES: Mutex<Option<HashMap<(usize, usize), Writes>>> = Mutex::new(None);
/// (instruction, object's watched start, offset from the game's pointer, write) -> count.
static ACCESSES: Mutex<Option<HashMap<(usize, usize, usize, bool), u64>>> = Mutex::new(None);

struct Open {
    page: usize,
    closed: u32,
    /// For a write: the window's address, length and bytes before; and its record key.
    write: Option<(usize, usize, [u8; WINDOW], (usize, usize))>,
}
thread_local! {
    static OPEN: std::cell::RefCell<Vec<Open>> = const { std::cell::RefCell::new(Vec::new()) };
}

static FAULTS: host::Counter = host::Counter::new("mem: census: watched accesses recorded");
static UNPROTECTED: host::Counter = host::Counter::new("mem: census: ranges Windows would not protect (not watched)");

fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
        host::on_write(write);
    });
}

fn protect(va: usize, len: usize, p: u32) -> Option<u32> {
    let mut old = PAGE_PROTECTION_FLAGS(0);
    unsafe { VirtualProtect(va as _, len, PAGE_PROTECTION_FLAGS(p), &mut old) }.ok().map(|_| old.0)
}

/// The protection a page is closed with: read-only (writer ranges) or none (objects), keeping
/// its caching modifiers.
fn closed_form(open: u32, w: Watch) -> u32 {
    match w {
        Watch::Range => PAGE_READONLY.0 | (open & (PAGE_WRITECOMBINE.0 | PAGE_NOCACHE.0)),
        Watch::Object => PAGE_NOACCESS.0,
    }
}

/// Forget closed chunks over `[va, va+len)`, keeping what lies outside it.
fn forget(c: &mut BTreeMap<usize, (usize, u32, u32, Watch)>, va: usize, len: usize) {
    let over: Vec<usize> = c.range(..va + len).rev().take_while(|(&s, &(l, ..))| s + l > va || s >= va).filter(|(&s, &(l, ..))| s + l > va).map(|(&s, _)| s).collect();
    for s in over {
        let (l, o, k, w) = c.remove(&s).unwrap();
        if s < va {
            c.insert(s, (va - s, o, k, w));
        }
        if s + l > va + len {
            c.insert(va + len, (s + l - va - len, o, k, w));
        }
    }
}

/// Close every committed, writable page of `[va, va+len)` for writers.
fn close_range(va: usize, len: usize) {
    let mut c = CLOSED.write().unwrap();
    forget(&mut c, va, len);
    let mut at = va;
    while at < va + len {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as _), &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let end = (m.BaseAddress as usize + m.RegionSize).min(va + len);
        let p = m.Protect.0;
        let writable = p & (PAGE_READWRITE.0 | PAGE_WRITECOPY.0 | PAGE_EXECUTE_READWRITE.0) != 0;
        if m.State == MEM_COMMIT && writable && p & PAGE_GUARD.0 == 0 {
            let k = closed_form(p, Watch::Range);
            if protect(at, end - at, k).is_some() {
                c.insert(at, (end - at, p, k, Watch::Range));
                let gone: Vec<usize> = PAGES_GONE.read().unwrap().as_ref().map(|g| g.iter().copied().filter(|&pg| pg >= at && pg < end).collect()).unwrap_or_default();
                for pg in gone {
                    protect(pg, SYS_PAGE, p);
                    forget(&mut c, pg, SYS_PAGE);
                }
            } else if UNPROTECTED.hit() <= 4 {
                host::log!("mem: census: Windows would not protect {at:#x} ({} KiB): {:?}", (end - at) >> 10, unsafe { windows::Win32::Foundation::GetLastError() });
            }
        }
        at = end;
    }
}

/// A higher crate's own range the card reads or we translate (gfx's view table and its ring):
/// watched for writers, by name.
pub fn range(name: &'static str, va: usize, len: usize) {
    if !writers_on() || len == 0 {
        return;
    }
    start();
    RANGES.write().unwrap().insert(va, (len, name));
    close_range(va, len);
}

/// A region the game made: watched if its class is one the card reads.
pub(crate) fn region(what: &'static str, base: usize, size: usize) {
    if regions_on() && WATCHED.contains(&what) {
        start();
        RANGES.write().unwrap().insert(base, (size, what));
        close_range(base, size);
    }
}

/// After maps: close what landed in a watched range.
pub(crate) fn mapped(ev: &[MapEvent]) {
    if !regions_on() {
        return;
    }
    for e in ev {
        match *e {
            MapEvent::Mapped { va, len, .. } if range_at(va).is_some() => close_range(va, len),
            MapEvent::Unmapped { va, len } => forget(&mut CLOSED.write().unwrap(), va, len),
            _ => {}
        }
    }
}

/// `[va, va+len)` changed its memory under the same address (moved onto a card heap, or back):
/// close it again as it is now.
pub(crate) fn remade(va: usize, len: usize) {
    if regions_on() && range_at(va).is_some() {
        close_range(va, len);
    }
}

/// `[va, va+len)` is about to be carried or freed by us: open it.
pub(crate) fn opening(va: usize, len: usize) {
    if !regions_on() {
        return;
    }
    let mut c = CLOSED.write().unwrap();
    let inside: Vec<(usize, usize, u32)> = c.range(va..va + len).map(|(&s, &(l, o, ..))| (s, l, o)).collect();
    for (s, l, o) in inside {
        protect(s, l.min(va + len - s), o);
    }
    forget(&mut c, va, len);
}

/// The innermost named range holding `va`: (start, name).
fn range_at(va: usize) -> Option<(usize, &'static str)> {
    let r = RANGES.read().unwrap();
    r.range(..=va).rev().find(|(&s, &(l, _))| va < s + l).map(|(&s, &(_, n))| (s, n))
}

/// Memory for an object handed to the game, in this mode, zeroed: `[base, base+prefix)` is
/// ordinary memory (a crate's own per-object state, touched on every call), and from
/// `base+prefix`, which falls on a page boundary, `len` bytes and the rest of their pages are
/// watched: every access is counted. `shown` is how many bytes of the object the game sees before
/// the watched part (gfx: the 24-byte header), so offsets are recorded from the game's own
/// pointer, `base+prefix-shown`. `None` when the census is off (make it as usual).
pub fn object(kind: &'static str, prefix: usize, shown: usize, len: usize) -> Option<*mut u8> {
    if !objects_on() {
        return None;
    }
    start();
    // ponytail: one bump arena of pages in 64 MiB chunks, never freed (a gathering run).
    const CHUNK: usize = 64 << 20;
    static ARENA: Mutex<(usize, usize)> = Mutex::new((0, 0));
    let (pre, watched) = (prefix.div_ceil(SYS_PAGE) * SYS_PAGE, len.max(1).div_ceil(SYS_PAGE) * SYS_PAGE);
    let mut a = ARENA.lock().unwrap();
    if a.0 == 0 || a.1 + pre + watched > CHUNK {
        let size = CHUNK.max(pre + watched);
        let base = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        if base == 0 {
            return None;
        }
        *a = (base, 0);
    }
    let at = a.0 + a.1 + pre;
    a.1 += pre + watched;
    drop(a);
    protect(at, watched, PAGE_NOACCESS.0)?;
    OBJECTS.write().unwrap().insert(at, (shown, kind, watched));
    KINDS.lock().unwrap().get_or_insert_with(HashMap::new).entry(kind).or_default().push(at);
    let mut c = CLOSED.write().unwrap();
    c.insert(at, (watched, PAGE_READWRITE.0, PAGE_NOACCESS.0, Watch::Object));
    // Pages of this kind already at their budget stay open.
    for pg in (0..watched / SYS_PAGE).filter(|&pg| exhausted(kind, pg)) {
        protect(at + pg * SYS_PAGE, SYS_PAGE, PAGE_READWRITE.0);
        forget(&mut c, at + pg * SYS_PAGE, SYS_PAGE);
    }
    Some((at - prefix) as *mut u8)
}

unsafe extern "system" fn handler(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    let ctx = unsafe { &mut *(*p).ContextRecord };
    if r.ExceptionCode == NTSTATUS(EXCEPTION_SINGLE_STEP.0) {
        let open: Vec<Open> = OPEN.with(|o| std::mem::take(&mut *o.borrow_mut()));
        if open.is_empty() {
            return 0; // EXCEPTION_CONTINUE_SEARCH: not ours
        }
        for o in open {
            if let Some((w, n, before, key)) = o.write {
                let after = unsafe { std::slice::from_raw_parts(w as *const u8, n) };
                let changed = before[..n].iter().zip(after).filter(|(a, b)| a != b).count() as u64;
                if let Some(m) = WRITES.lock().unwrap().as_mut() {
                    m.entry(key).or_default().bytes += changed;
                }
            }
            // Closed again unless it was let go meanwhile.
            if CLOSED.read().unwrap().range(..=o.page).next_back().is_some_and(|(&s, &(l, ..))| o.page < s + l) {
                protect(o.page, SYS_PAGE, o.closed);
            }
        }
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0) || r.NumberParameters < 2 {
        return 0;
    }
    let (write, at) = (r.ExceptionInformation[0] == 1, r.ExceptionInformation[1]);
    let page = at & !(SYS_PAGE - 1);
    let Some((open_as, closed, watch)) = CLOSED.read().unwrap().range(..=page).next_back().filter(|(&s, &(l, ..))| page < s + l).map(|(_, &(_, o, k, w))| (o, k, w)) else {
        return 0;
    };
    // Only a page still closed as we left it (anything else is not ours to settle).
    let mut m = MEMORY_BASIC_INFORMATION::default();
    if unsafe { VirtualQuery(Some(page as _), &mut m, size_of_val(&m)) } == 0 || m.Protect.0 != closed {
        return 0;
    }
    if watch == Watch::Range && !write {
        return 0;
    }
    if protect(page, SYS_PAGE, open_as).is_none() {
        return 0;
    }
    FAULTS.hit();
    let from = r.ExceptionAddress as usize;
    let mut rec = None;
    match watch {
        Watch::Range => {
            let (start, _) = range_at(at).unwrap_or((page, ""));
            let key = (from, start);
            {
                let mut g = WRITES.lock().unwrap();
                let w = g.get_or_insert_with(HashMap::new).entry(key).or_default();
                w.count += 1;
                if w.offsets.len() < FIRST_OFFSETS && !w.offsets.contains(&(at - start)) {
                    w.offsets.push(at - start);
                }
                if w.pages.len() < 1024 {
                    w.pages.insert(page);
                } else if !w.pages.contains(&page) {
                    w.more_pages = true;
                }
            }
            let spent = {
                let mut g = PAGE_SPENT.lock().unwrap();
                let n = g.get_or_insert_with(HashMap::new).entry(page).or_default();
                *n += 1;
                *n
            };
            if spent == writer_budget() {
                PAGES_LET_GO.hit();
                PAGES_GONE.write().unwrap().get_or_insert_with(Default::default).insert(page);
                // Not closed again after this write's single step (it is no longer listed).
                forget(&mut CLOSED.write().unwrap(), page, SYS_PAGE);
            }
            let n = WINDOW.min(page + SYS_PAGE - at);
            let mut before = [0u8; WINDOW];
            before[..n].copy_from_slice(unsafe { std::slice::from_raw_parts(at as *const u8, n) });
            rec = Some((at, n, before, key));
        }
        Watch::Object => {
            let (obj, shown, kind) = OBJECTS.read().unwrap().range(..=at).next_back().map(|(&s, &(sh, k, _))| (s, sh, k)).unwrap_or((page, 0, "between objects"));
            *ACCESSES.lock().unwrap().get_or_insert_with(HashMap::new).entry((from, obj, at - obj + shown, write)).or_default() += 1;
            let pg = (page - obj.min(page)) / SYS_PAGE;
            let spent = {
                let mut g = SPENT.lock().unwrap();
                let n = g.get_or_insert_with(HashMap::new).entry((kind, pg)).or_default();
                *n += 1;
                *n
            };
            if spent == budget() {
                LET_GO.hit();
                let_go(kind, pg);
            }
        }
    }
    OPEN.with(|o| o.borrow_mut().push(Open { page, closed, write: rec }));
    ctx.EFlags |= 0x100; // the trap flag: one instruction, then the single step above
    -1
}

/// Write both files (each time: the last is the whole run's). Never waits on a lock.
fn write() {
    let dir = host::paths::logs_dir();
    let run = host::run_name();
    let src = |a: usize| crate::watch::source_name(a);
    if writers_on() {
        if let (Ok(w), Ok(r)) = (WRITES.try_lock(), RANGES.try_read()) {
            let mut rows: Vec<_> = w.as_ref().map(|m| m.iter().collect()).unwrap_or_default();
            rows.sort_by(|a, b| b.1.count.cmp(&a.1.count));
            // `counted`: "all", or "to budget" where a page the writer wrote ran out its budget
            // and later writes there were not seen.
            let gone = PAGES_GONE.try_read().ok().and_then(|g| g.clone()).unwrap_or_default();
            let mut t = String::from("writer\trange\tcount\tbytes_changed\tfirst_offsets\tsource\tcounted\n");
            for (&(from, start), v) in rows {
                let name = r.get(&start).map_or("unnamed", |x| x.1);
                let offs = v.offsets.iter().map(|o| format!("{o:#x}")).collect::<Vec<_>>().join(",");
                let cut = (v.more_pages && !gone.is_empty()) || v.pages.iter().any(|p| gone.contains(p));
                t += &format!("{}\t{name}\t{}\t{}\t{offs}\t{}\t{}\n", host::place(from), v.count, v.bytes, src(from), if cut { "to budget" } else { "all" });
            }
            let _ = std::fs::write(dir.join(format!("{run}.writers.tsv")), t);
            if !gone.is_empty() {
                host::log!("mem: census: {} written pages ran out their budget of {} faults: their writers' counts stop there (rows marked \"to budget\")", gone.len(), writer_budget());
            }
        }
    }
    if objects_on() {
        if let (Ok(a), Ok(o)) = (ACCESSES.try_lock(), OBJECTS.try_read()) {
            let mut rows: Vec<_> = a.as_ref().map(|m| m.iter().collect()).unwrap_or_default();
            rows.sort_by(|x, y| y.1.cmp(x.1));
            // `counted`: "all", or "to budget" where the row's (kind, page) ran out its fault
            // budget and later accesses there were not counted.
            let gone = EXHAUSTED.try_read().map(|e| e.clone()).unwrap_or_default();
            let mut t = String::from("instruction\tkind\toffset\taccess\tcount\tsource\tcounted\n");
            for (&(from, obj, off, w), n) in rows {
                let (kind, shown) = o.get(&obj).map_or(("between objects", 0), |x| (x.1, x.0));
                let cut = gone.contains(&(kind, off.saturating_sub(shown) / SYS_PAGE));
                t += &format!("{}\t{kind}\t{off:#x}\t{}\t{n}\t{}\t{}\n", host::place(from), if w { "write" } else { "read" }, src(from), if cut { "to budget" } else { "all" });
            }
            let _ = std::fs::write(dir.join(format!("{run}.objects.tsv")), t);
            if !gone.is_empty() {
                let objects: usize = gone.iter().map(|&(k, pg)| o.values().filter(|x| x.1 == k && pg * SYS_PAGE < x.2).count()).sum();
                host::log!("mem: census: {} object pages ran out their budget of {} faults ({objects} object pages in all): their counts stop there (rows marked \"to budget\")", gone.len(), budget());
            }
        }
    }
}

/// Write the files now (tests).
#[cfg(test)]
mod tests {
    use super::*;

    #[inline(never)]
    fn site_a(p: usize) {
        unsafe { (p as *mut u32).write_volatile(0x1111) }
    }
    #[inline(never)]
    fn site_b(p: usize) {
        unsafe { (p as *mut u64).write_volatile(0x2222_3333) }
    }
    #[inline(never)]
    fn field(p: usize) -> u64 {
        unsafe { (p as *const u64).read_volatile() }
    }

    /// Two write sites into a watched range and two field reads of an object, read back from the
    /// two files (the run's own name, in the temp folder).
    /// The tests share the run's files and the switches.
    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn writers_and_object_fields_are_written_out() {
        let _serial = crate::serial();
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        std::env::set_var("VICTORY_RUN", format!("census-test-{}", std::process::id()));
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        let buf = unsafe { VirtualAlloc(None, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        range("test range", buf, 0x10000);
        site_a(buf + 0x10);
        site_a(buf + 0x10);
        site_b(buf + 0x2008);
        assert_eq!((field(buf + 0x10) as u32, field(buf + 0x2008)), (0x1111, 0x2222_3333), "the writes landed, and reads go by");
        // gfx's shape: its own state before the game's pointer, a 24-byte header the game sees,
        // the watched tail from the page boundary; offsets read from the game's pointer.
        let base = object("test object", 0x58, 0x18, 0x40).unwrap() as usize;
        unsafe { (base as *mut u64).write_volatile(7) }; // ordinary memory: not recorded
        let o = base + 0x58 - 0x18;
        assert_eq!((base + 0x58) % SYS_PAGE, 0, "the watched part starts on a page");
        assert_eq!(field(o + 0x18) + field(o + 0x30), 0, "zeroed");
        write();
        let dir = host::paths::logs_dir();
        let w = std::fs::read_to_string(dir.join(format!("{}.writers.tsv", host::run_name()))).unwrap();
        let rows: Vec<Vec<&str>> = w.lines().filter(|l| l.contains("\ttest range\t")).map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 2, "two writers: {w}");
        let mut got: Vec<(&str, &str, &str)> = rows.iter().map(|c| (c[2], c[3], c[4])).collect();
        got.sort();
        assert_eq!(got, [("1", "4", "0x2008"), ("2", "2", "0x10")], "{w}");
        assert!(rows[0][0] != rows[1][0] && rows.iter().all(|c| c[0].contains('+')), "two writers, as module+offset: {w}");
        let a = std::fs::read_to_string(dir.join(format!("{}.objects.tsv", host::run_name()))).unwrap();
        for off in ["0x18", "0x30"] {
            assert!(a.lines().any(|l| l.contains(&format!("\ttest object\t{off}\tread\t1\t"))), "{off}: {a}");
        }
        TEST_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = std::fs::remove_file(dir.join(format!("{}.writers.tsv", host::run_name())));
        let _ = std::fs::remove_file(dir.join(format!("{}.objects.tsv", host::run_name())));
    }

    /// A hot page is let go at its budget: later accesses there are not counted (in this object
    /// or a new one of the kind), and the file marks the counts that stopped.
    #[test]
    fn an_object_page_past_its_budget_is_let_go_and_said_so() {
        let _serial = crate::serial();
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        TEST_BUDGET.store(3, std::sync::atomic::Ordering::Relaxed);
        std::env::set_var("VICTORY_RUN", format!("census-budget-{}", std::process::id()));
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        let o = object("budget test", 0, 0, 0x40).unwrap() as usize;
        for _ in 0..3 {
            field(o + 0x8); // the third spends the budget
        }
        field(o + 0x20);
        field(o + 0x8);
        let o2 = object("budget test", 0, 0, 0x40).unwrap() as usize;
        field(o2 + 0x10);
        write();
        let p = host::paths::logs_dir().join(format!("{}.objects.tsv", host::run_name()));
        let a = std::fs::read_to_string(&p).unwrap();
        let rows: Vec<&str> = a.lines().filter(|l| l.contains("\tbudget test\t")).collect();
        assert_eq!(rows.len(), 1, "only the counts before the budget: {a}");
        assert!(rows[0].contains("\tbudget test\t0x8\tread\t3\t") && rows[0].ends_with("\tto budget"), "{a}");
        TEST_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
        TEST_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = std::fs::remove_file(p);
    }

    /// A written page is let go at its budget: later writes there are not counted, and the
    /// file marks the writer's counts that stopped.
    #[test]
    fn a_written_page_past_its_budget_is_let_go_and_said_so() {
        let _serial = crate::serial();
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        TEST_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        TEST_WRITER_BUDGET.store(3, std::sync::atomic::Ordering::Relaxed);
        std::env::set_var("VICTORY_RUN", format!("census-wbudget-{}", std::process::id()));
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        let buf = unsafe { VirtualAlloc(None, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        range("budget range", buf, 0x10000);
        for _ in 0..5 {
            site_a(buf + 0x40); // the third spends the page's budget; the last two go unseen
        }
        site_b(buf + 0x80); // the same page: unseen
        site_b(buf + 0x1008); // another page: still watched
        assert_eq!(field(buf + 0x40) as u32, 0x1111);
        write();
        let p = host::paths::logs_dir().join(format!("{}.writers.tsv", host::run_name()));
        let w = std::fs::read_to_string(&p).unwrap();
        let rows: Vec<Vec<&str>> = w.lines().filter(|l| l.contains("\tbudget range\t")).map(|l| l.split('\t').collect()).collect();
        let a = rows.iter().find(|c| c[4] == "0x40").expect(&w);
        assert_eq!((a[2], a[6]), ("3", "to budget"), "{w}");
        let b = rows.iter().find(|c| c[4] == "0x1008").expect(&w);
        assert_eq!((b[2], b[6]), ("1", "all"), "the write to the page let go is not counted: {w}");
        TEST_WRITER_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
        TEST_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let _ = std::fs::remove_file(p);
    }
}
