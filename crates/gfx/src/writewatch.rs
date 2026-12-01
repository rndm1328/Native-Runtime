//! A proving switch (`VICTORY_VIEW_WRITE_WATCH=1`): which instructions write the game's view
//! table. Lane I1's round-3 list of descriptor writers (the six patched copies, the gated
//! writers that call slots 17 and 24 since gfx sets the device byte) was found by search
//! (references to the descriptor size and the default records), which cannot see a raw store that
//! uses neither (ledger X-258: "needs a run").
//!
//! At the first descriptor table bound in the ring, its whole ring chunk (the game's, read: 4,096 records,
//! 128 KiB) is made read-only; at the first table bound below the ring (a shared block, X-683),
//! the 4 KiB page holding it. Every write there faults: the writing instruction is recorded,
//! the page is opened, the instruction runs one step, and the page is closed again (the trap
//! flag). Every second while anything was recorded, and at the end, one line per writer:
//! `gfx: write watch: <ring chunk|shared block> writer <address> (<game+offset | ours | other>)
//! x<count>`.
//!
//! Pass: writers from our image (gfx's `copy_record`, the six patched sites' call) are seen,
//! which proves the watch fires, and none from the game's image or anything else. A game
//! address is a writer gfx does not see: disassemble it.
//!
//! (lane I2) `VICTORY_WRITE_WATCH_AT=<hex address>,<bytes>`: a third range, any game address (a
//! record or count buffer an indirect call reads), armed at the first table bound. The same
//! writer lines, and the first `SAMPLES` writes each with its address and the present it came in:
//! whether the processor writes memory the card reads, and when. The card's writes do not fault,
//! so a range whose bytes change with no processor writer was written by the card. Each page
//! keeps its own cache bits (the write-only pool is write-combined).
//!
//! ponytail: while a page is open for one thread's single step, another thread's write to it is
//! not seen; a per-page count of open windows if a run ever shows a writer only sometimes.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::*;

const PAGE: usize = 4096;
const NAMES: [&str; 3] = ["ring chunk", "shared block", "watched address range"];
/// The watched ranges: [start, end) each (0: not yet armed).
static RANGES: [(AtomicUsize, AtomicUsize); 3] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 3];
/// Each range's cache bits (PAGE_NOCACHE, PAGE_WRITECOMBINE), kept through its protections.
static CACHE: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// The first writes into the address range: (address + 1, instruction, present).
const SAMPLES: usize = 64;
static SAMPLED: [(AtomicUsize, AtomicUsize, AtomicU64); SAMPLES] = [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; SAMPLES];
static NEXT_SAMPLE: AtomicUsize = AtomicUsize::new(0);
/// Writers: (instruction address + 1, range index, count), open addressing.
const SLOTS: usize = 512;
static WRITERS: [(AtomicUsize, AtomicUsize, AtomicU64); SLOTS] = [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; SLOTS];
static LOST: AtomicU64 = AtomicU64::new(0);
pub(crate) static WRITES: host::Counter = host::Counter::new("gfx: write watch: writes into the watched view-table ranges (VICTORY_VIEW_WRITE_WATCH)");

thread_local! {
    /// The page this thread opened for its single step (0: none).
    static OPEN: Cell<usize> = const { Cell::new(0) };
    /// That page's range.
    static OPEN_RANGE: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VIEW_WRITE_WATCH").as_deref() == Ok("1"))
}

/// `VICTORY_WRITE_WATCH_AT`: the address range to watch (page-aligned outward).
pub(crate) fn at_range() -> Option<(usize, usize)> {
    static AT: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| parse_at(&std::env::var("VICTORY_WRITE_WATCH_AT").ok()?))
}

fn parse_at(v: &str) -> Option<(usize, usize)> {
    let (a, n) = v.split_once(',')?;
    let a = usize::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?;
    let n: usize = n.trim().parse().ok()?;
    let start = a & !(PAGE - 1);
    Some((start, (a + n.max(1)).div_ceil(PAGE) * PAGE - start))
}

/// A table bound at game handle `h`: arms the ring chunk or shared-block page it lies in, once
/// (and the address range, `VICTORY_WRITE_WATCH_AT`).
#[inline]
pub(crate) fn table_bound(h: u64) {
    static ANY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ANY.get_or_init(|| on() || at_range().is_some()) {
        return;
    }
    table_bound_slow(h);
}

#[cold]
fn table_bound_slow(h: u64) {
    if let Some((start, len)) = at_range() {
        arm(2, start, len);
    }
    if !on() {
        return;
    }
    let Some((lo, hi)) = crate::views::ring_bounds() else { return };
    let h = h as usize;
    if (lo..hi).contains(&h) {
        let start = lo + (h - lo) / (crate::views::chunk() * crate::views::RECORD) * (crate::views::chunk() * crate::views::RECORD);
        arm(0, start, crate::views::chunk() * crate::views::RECORD);
    } else if crate::views::get().is_some_and(|v| v.game_slot(h).is_some()) {
        arm(1, h & !(PAGE - 1), PAGE);
    }
}

/// Watch `[start, start+len)` as range `i`, once.
pub(crate) fn arm(i: usize, start: usize, len: usize) {
    static HANDLER: std::sync::Once = std::sync::Once::new();
    if RANGES[i].0.compare_exchange(0, start, AcqRel, Acquire).is_err() {
        return;
    }
    HANDLER.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
        start_seconds();
    });
    let mut m = MEMORY_BASIC_INFORMATION::default();
    unsafe { VirtualQuery(Some(start as _), &mut m, size_of_val(&m)) };
    CACHE[i].store((m.Protect.0 & (PAGE_NOCACHE.0 | PAGE_WRITECOMBINE.0)) as usize, Release);
    RANGES[i].1.store(start + len, Release);
    host::log!("gfx: write watch: {} armed at {start:#x}, {len} bytes (protection {:#x})", NAMES[i], m.Protect.0);
    protect(start, len, PAGE_READONLY, i);
}

/// `p` with range `i`'s cache bits.
fn protect(va: usize, len: usize, p: PAGE_PROTECTION_FLAGS, i: usize) -> bool {
    let mut old = PAGE_PROTECTION_FLAGS(0);
    let p = PAGE_PROTECTION_FLAGS(p.0 | CACHE[i].load(Acquire) as u32);
    unsafe { VirtualProtect(va as _, len, p, &mut old) }.is_ok()
}

fn range_of(at: usize) -> Option<usize> {
    (0..RANGES.len()).find(|&i| at >= RANGES[i].0.load(Acquire) && at < RANGES[i].1.load(Acquire))
}

/// A write into the address range: kept among the first `SAMPLES`.
fn sample(at: usize, from: usize) {
    let k = NEXT_SAMPLE.fetch_add(1, Relaxed);
    if let Some(s) = SAMPLED.get(k) {
        s.1.store(from, Relaxed);
        s.2.store(host::meter::presents(), Relaxed);
        s.0.store(at + 1, Release);
    }
}

fn record(from: usize, i: usize) {
    WRITES.hit();
    let k = from.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55;
    for n in 0..SLOTS {
        let s = &WRITERS[(k + n) % SLOTS];
        match s.0.compare_exchange(0, from + 1, AcqRel, Acquire) {
            Ok(_) => {
                s.1.store(i, Relaxed);
                s.2.fetch_add(1, Relaxed);
                return;
            }
            Err(x) if x == from + 1 => {
                s.2.fetch_add(1, Relaxed);
                return;
            }
            Err(_) => {}
        }
    }
    LOST.fetch_add(1, Relaxed);
}

unsafe extern "system" fn handler(p: *mut EXCEPTION_POINTERS) -> i32 {
    let (r, c) = unsafe { (&*(*p).ExceptionRecord, &mut *(*p).ContextRecord) };
    if r.ExceptionCode == NTSTATUS(EXCEPTION_SINGLE_STEP.0) {
        let page = OPEN.with(|o| o.replace(0));
        if page == 0 {
            return 0; // not ours (the listener's, a debugger's)
        }
        protect(page, PAGE, PAGE_READONLY, OPEN_RANGE.with(|o| o.get()));
        return -1;
    }
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0) || r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
        return 0;
    }
    let at = r.ExceptionInformation[1];
    let Some(i) = range_of(at) else { return 0 };
    let page = at & !(PAGE - 1);
    if !protect(page, PAGE, PAGE_READWRITE, i) {
        return 0;
    }
    record(r.ExceptionAddress as usize, i);
    if i == 2 {
        sample(at, r.ExceptionAddress as usize);
    }
    OPEN.with(|o| o.set(page));
    OPEN_RANGE.with(|o| o.set(i));
    c.EFlags |= 0x100; // the trap flag: one instruction, then the page closes again
    -1
}

/// (base, size) of the image holding `f`.
fn image_of(f: usize) -> (usize, usize) {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    unsafe { VirtualQuery(Some(f as _), &mut m, size_of_val(&m)) };
    let base = m.AllocationBase as usize;
    if base == 0 || unsafe { *(base as *const u16) } != 0x5a4d {
        return (0, 0);
    }
    (base, unsafe { *((base + *((base + 0x3c) as *const u32) as usize + 0x50) as *const u32) } as usize)
}

/// Each writer's line: its address, whose code it is, how many writes.
pub(crate) fn lines() -> Vec<String> {
    let ours = image_of(lines as fn() -> Vec<String> as usize);
    let game = host::exe_export("__XMemAllocationHooks__").map_or((0, 0), image_of);
    let mut v: Vec<(usize, usize, u64)> = WRITERS.iter().filter(|s| s.0.load(Acquire) != 0).map(|s| (s.0.load(Acquire) - 1, s.1.load(Relaxed), s.2.load(Relaxed))).collect();
    v.sort();
    let mut out: Vec<String> = v
        .into_iter()
        .map(|(a, i, n)| {
            let who = if a.wrapping_sub(game.0) < game.1 {
                format!("game+{:#x}", a - game.0)
            } else if a.wrapping_sub(ours.0) < ours.1 {
                "ours".to_string()
            } else {
                "other".to_string()
            };
            format!("gfx: write watch: {} writer {a:#x} ({who}) x{n}", NAMES[i])
        })
        .collect();
    if LOST.load(Relaxed) != 0 {
        out.push(format!("gfx: write watch: {} writes from writers past the table's {SLOTS}", LOST.load(Relaxed)));
    }
    let samples: Vec<String> = SAMPLED
        .iter()
        .filter(|s| s.0.load(Acquire) != 0)
        .map(|s| format!("{:#x} by {:#x} at present {}", s.0.load(Acquire) - 1, s.1.load(Relaxed), s.2.load(Relaxed)))
        .collect();
    if !samples.is_empty() {
        out.push(format!("gfx: write watch: watched address range, first writes: {}", samples.join("; ")));
    }
    out
}

fn start_seconds() {
    std::thread::Builder::new()
        .name("view write watch".into())
        .spawn(|| {
            let mut last = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let n = WRITES.get();
                if n != last {
                    last = n;
                    for l in lines() {
                        host::log!("{l}");
                    }
                }
            }
        })
        .expect("the view write watch thread");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the write count and the handler: one at a time (a write in one test's range
    /// is counted while the other counts its own).
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The watch fires: a write into an armed range is recorded once per write, from our image,
    /// and the page closes again after it; a read is not recorded.
    #[test]
    fn writes_into_a_watched_range_are_recorded_by_instruction() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let va = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        arm(1, va, 2 * PAGE);
        let n = WRITES.get();
        assert_eq!(unsafe { std::ptr::read_volatile(va as *const u64) }, 0);
        assert_eq!(WRITES.get(), n, "a read is not recorded");
        unsafe { std::ptr::write_volatile((va + 8) as *mut u64, 5) };
        assert_eq!(WRITES.get(), n + 1, "a write is recorded");
        unsafe { std::ptr::write_volatile((va + 16) as *mut u64, 6) };
        assert_eq!(WRITES.get(), n + 2, "the page closed again after the first");
        unsafe { std::ptr::write_volatile((va + PAGE) as *mut u64, 7) };
        assert_eq!(unsafe { std::ptr::read_volatile((va + 8) as *const u64) }, 5);
        assert_eq!(WRITES.get(), n + 3);
        let l = lines();
        assert!(l.iter().any(|l| l.contains("shared block writer") && l.contains("(ours)")), "{l:?}");
        protect(va, 2 * PAGE, PAGE_READWRITE, 1);
    }

    /// (lane I2) The address range: parsed page-aligned outward; a write there is a writer line
    /// and a sample with its address; the page keeps its cache bits (here none).
    #[test]
    fn the_address_range_records_its_writes_with_their_place() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(parse_at("0x1ff6718800,4096"), Some((0x1ff6718000, 2 * PAGE)));
        assert_eq!(parse_at("1000,1"), Some((0x1000, PAGE)));
        assert_eq!(parse_at("nonsense"), None);
        let va = unsafe { VirtualAlloc(None, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        arm(2, va, PAGE);
        unsafe { std::ptr::write_volatile((va + 0x40) as *mut u32, 9) };
        assert_eq!(unsafe { std::ptr::read_volatile((va + 0x40) as *const u32) }, 9);
        let l = lines();
        assert!(l.iter().any(|l| l.contains("watched address range writer") && l.contains("(ours)")), "{l:?}");
        assert!(l.iter().any(|l| l.contains("first writes") && l.contains(&format!("{:#x} by", va + 0x40))), "{l:?}");
        protect(va, PAGE, PAGE_READWRITE, 2);
    }
}
