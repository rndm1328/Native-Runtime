//! host: maps the game's exe, binds its imports, applies the hash-checked patches and runs
//! its entry point. Also the log and the stop-and-count facility every other crate uses.
//!
//! The seam: `sys`, `mem`, `gfx`, `shader`, `rt` and `stream` depend on this crate for
//! `log!`, `stub!`, `stop!` and `Export`. Each hands back a table of the console-only
//! imports it answers. `app` (the program) collects the tables and calls `run`.

// The Agility SDK's two symbols, when the build asks for them (build.rs, VICTORY_AGILITY_SDK).
include!(concat!(env!("OUT_DIR"), "/agility.rs"));

use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

pub mod archlog;
mod bind;
pub mod contract;
mod crash;
pub use crash::{callers, on_trap, STALL_HOOK};
pub use bind::{emit_thunk, exe_base, FREE_HOOK};

/// Registered by `mem` (`VICTORY_BUF_READ_DETECT=1`) to observe game buffer address spans
/// `(va, bytes, kind)` that `gfx` binds or targets for card writes (`0`: unordered-access buffer
/// view, `1`: root unordered-access bind, `2`: card buffer copy destination, `3`: query or
/// timestamp resolve destination).
pub static GPU_WRITE_HOOK: std::sync::OnceLock<fn(u64, u64, u8)> = std::sync::OnceLock::new();
mod listen;
mod loadwatch;
pub use crash::{place, thread_stack};

/// The crash and panic reporters for a program that does not go through `run` (the prebuild): a
/// fault in it is named in the log as in a game run, not lost with the process.
pub fn report_crashes() {
    crash::install();
}
pub use listen::{listen, listen_table, on_write, run_name, set_describer};
pub mod frames;
pub mod hud;
pub mod inflate;
pub mod meter;
pub mod paths;
pub mod progress;
mod overlay;
pub use overlay::place_game_window;
mod pe;
pub mod stills;
mod timer;
pub mod verdict;
pub mod waits;

/// One console-only import answered by a crate of ours.
pub struct Export {
    pub dll: &'static str,
    pub name: &'static str,
    pub addr: *const c_void,
}
unsafe impl Sync for Export {}

/// What a platform crate hands the binder.
pub type Exports = &'static [Export];

static LOG: Mutex<Option<File>> = Mutex::new(None);

/// Send the log to a file as well as stderr.
pub fn log_to(path: &std::path::Path) -> std::io::Result<()> {
    *LOG.lock().unwrap() = Some(File::create(path)?);
    Ok(())
}

#[doc(hidden)]
pub fn write_log(args: fmt::Arguments) {
    let line = format!("{args}\n");
    eprint!("{line}");
    if let Some(f) = LOG.lock().unwrap().as_mut() {
        let _ = f.write_all(line.as_bytes());
    }
}

const COUNTER_EXACT_PREFIX: u64 = 64;

/// Counters that get a cell in every thread's cells; a counter past these counts in its `spill`.
const COUNTER_CELLS: usize = 4096;
/// Meter slots that get a cell in every thread's cells (meter.rs's `METER_SLOTS`).
pub(crate) const METER_CELLS: usize = 256;
/// Threads' cell sets `Counter::get` can sum (a set is used again by a later thread once its
/// thread has ended, so this is the most threads alive at once); a thread past these spills.
const COUNTER_CELL_SETS: usize = 1024;

/// One thread's counts, a cell a counter and a cell a meter slot: written by that thread alone (a
/// plain load and store), read by any thread. Never freed: a thread's counts outlive it.
struct ThreadCells {
    counters: [AtomicU64; COUNTER_CELLS],
    /// The meter's named counts (meter.rs).
    meter: [AtomicU64; METER_CELLS],
}

/// `n` more of meter slot `idx` in the calling thread's cells: a plain add, no locked instruction.
/// False: the thread has no cells (it is ending, or is past `COUNTER_CELL_SETS`).
#[inline]
pub(crate) fn meter_cell_add(idx: usize, n: u64) -> bool {
    MY_CELLS
        .try_with(|c| {
            // SAFETY: a set is never freed; this thread is its only writer.
            let Some(cells) = (unsafe { c.0.as_ref() }) else { return false };
            let cell = &cells.meter[idx];
            cell.store(cell.load(Ordering::Relaxed).wrapping_add(n), Ordering::Relaxed);
            true
        })
        .unwrap_or(false)
}

/// Meter slot `idx` summed over every thread's cells.
pub(crate) fn meter_cells_sum(idx: usize) -> u64 {
    let mut total = 0u64;
    for set in &CELL_SETS[..CELL_SETS_LEN.load(Ordering::Relaxed).min(COUNTER_CELL_SETS)] {
        // SAFETY: a published set is never freed.
        if let Some(cells) = unsafe { set.load(Ordering::Acquire).as_ref() } {
            total = total.wrapping_add(cells.meter[idx].load(Ordering::Relaxed));
        }
    }
    total
}

static CELL_SETS: [std::sync::atomic::AtomicPtr<ThreadCells>; COUNTER_CELL_SETS] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; COUNTER_CELL_SETS];
static CELL_SETS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Cell sets whose thread has ended, for the next new thread (their counts stay in them).
static CELL_SETS_FREE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The calling thread's cells (null: none could be given), handed on when the thread ends.
struct MyCells(*const ThreadCells);
impl Drop for MyCells {
    fn drop(&mut self) {
        if !self.0.is_null() {
            if let Ok(mut free) = CELL_SETS_FREE.lock() {
                free.push(self.0 as usize);
            }
        }
    }
}
fn take_cells() -> MyCells {
    if let Some(p) = CELL_SETS_FREE.lock().ok().and_then(|mut f| f.pop()) {
        return MyCells(p as *const ThreadCells);
    }
    let at = CELL_SETS_LEN.fetch_add(1, Ordering::Relaxed);
    if at >= COUNTER_CELL_SETS {
        CELL_SETS_LEN.store(COUNTER_CELL_SETS, Ordering::Relaxed);
        return MyCells(std::ptr::null());
    }
    // SAFETY: all-zero bytes are a valid `ThreadCells`; the set is leaked and so lives for ever.
    let p = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::new::<ThreadCells>()) } as *mut ThreadCells;
    CELL_SETS[at].store(p, Ordering::Release);
    MyCells(p)
}
thread_local! {
    static MY_CELLS: MyCells = take_cells();
}

/// A named count that shows in the scorecard once it has fired.
/// The first `COUNTER_EXACT_PREFIX` (64) hits update `first` atomically so `== 1` (for `stub!` /
/// `stop!`) and `<= 48` (for log rate-limiters) return exact cross-thread counts; once `first`
/// reaches 64 it is only read, and every later hit is a plain add to the calling thread's own cell
/// for this counter: no locked instruction. A locked add costs more than its own cycles on the
/// hot paths: it makes the processor flush its part-filled write-combining buffers, and the hits
/// sit between gfx's stores to card-visible memory (the descriptor heap, the upload tables), so
/// each one turned a line's worth of combined stores into several bus writes (three quarters of
/// an inlined descriptor copy's time, by `descriptor_path_profile_on_the_card`).
#[repr(align(64))]
pub struct Counter {
    pub name: &'static str,
    first: AtomicU64,
    /// Its cell's index + 1 in every thread's cells (0: not given yet; over `COUNTER_CELLS`: none).
    id: std::sync::atomic::AtomicU32,
    /// Hits with no cell to take them (a counter or thread past the limits, a thread ending).
    spill: AtomicU64,
}

static COUNTERS: Mutex<Vec<&'static Counter>> = Mutex::new(Vec::new());

impl Counter {
    pub const fn new(name: &'static str) -> Self {
        Self { name, first: AtomicU64::new(0), id: std::sync::atomic::AtomicU32::new(0), spill: AtomicU64::new(0) }
    }
    /// Count one. Returns an exact count for the first 64 hits (and a value > 64 thereafter).
    #[inline]
    pub fn hit(&'static self) -> u64 {
        self.add(1)
    }
    #[inline]
    pub fn add(&'static self, by: u64) -> u64 {
        let base = self.first.load(Ordering::Relaxed);
        if by == 0 {
            return base;
        }
        if base >= COUNTER_EXACT_PREFIX {
            let id = self.id.load(Ordering::Relaxed) as usize;
            if id.wrapping_sub(1) < COUNTER_CELLS {
                let prev = MY_CELLS.try_with(|c| {
                    // SAFETY: a set is never freed; this thread is its only writer.
                    let cell = unsafe { c.0.as_ref() }.map(|cells| &cells.counters[id - 1])?;
                    let prev = cell.load(Ordering::Relaxed);
                    cell.store(prev.wrapping_add(by), Ordering::Relaxed);
                    Some(prev)
                });
                if let Ok(Some(prev)) = prev {
                    return base.saturating_add(prev).saturating_add(by);
                }
            }
            let prev = self.spill.fetch_add(by, Ordering::Relaxed);
            return base.saturating_add(prev).saturating_add(by);
        }
        let before = self.first.fetch_add(by, Ordering::Relaxed);
        if before == 0 {
            let mut all = COUNTERS.lock().unwrap();
            all.push(self);
            self.id.store(all.len().min(COUNTER_CELLS + 1) as u32, Ordering::Relaxed);
        }
        before + by
    }
    pub fn get(&self) -> u64 {
        let mut total = self.first.load(Ordering::Relaxed).wrapping_add(self.spill.load(Ordering::Relaxed));
        let id = self.id.load(Ordering::Relaxed) as usize;
        if id.wrapping_sub(1) < COUNTER_CELLS {
            for set in &CELL_SETS[..CELL_SETS_LEN.load(Ordering::Relaxed).min(COUNTER_CELL_SETS)] {
                // SAFETY: a published set is never freed.
                if let Some(cells) = unsafe { set.load(Ordering::Acquire).as_ref() } {
                    total = total.wrapping_add(cells.counters[id - 1].load(Ordering::Relaxed));
                }
            }
        }
        total
    }
}

#[cfg(test)]
mod counter_tests {
    use super::*;

    /// Hits past the exact prefix are plain adds to each thread's own cell: the sum over threads is
    /// exact, threads that ended keep their counts, and a later thread takes an ended thread's cells.
    #[test]
    fn hits_from_many_threads_sum_exactly_and_outlive_their_threads() {
        static C: Counter = Counter::new("host test: counter cells");
        for k in 1..=COUNTER_EXACT_PREFIX {
            assert_eq!(C.hit(), k, "the first hits are exact");
        }
        assert!(C.hit() > COUNTER_EXACT_PREFIX);
        const THREADS: u64 = 12;
        const HITS: u64 = 200_000;
        for round in 1..=2u64 {
            let hs: Vec<_> = (0..THREADS)
                .map(|_| {
                    std::thread::spawn(|| {
                        for _ in 0..HITS {
                            C.hit();
                        }
                        C.add(5);
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            assert_eq!(C.get(), COUNTER_EXACT_PREFIX + 1 + round * THREADS * (HITS + 5), "round {round}");
        }
        assert_eq!(C.add(0), COUNTER_EXACT_PREFIX, "adding nothing returns the prefix and counts nothing");
        assert!(CELL_SETS_LEN.load(Ordering::Relaxed) <= COUNTER_CELL_SETS);
    }
}

/// Every counter that has fired, with its count.
pub fn counters() -> Vec<(&'static str, u64)> {
    COUNTERS.lock().unwrap().iter().map(|c| (c.name, c.get())).collect()
}

/// Log every counter and end the process. Rule 7: a stop is loud, named and counted.
pub fn stop_now(name: &str) -> ! {
    progress::close_startup();
    write_log(format_args!("STOP {name}"));
    stop_counts();
    exit(3)
}

pub(crate) fn stop_counts() {
    meter::run_tick_hooks();
    listen::write();
    verdict::write();
    for (n, c) in counters() {
        write_log(format_args!("  count {c:>12}  {n}"));
    }
}

static CLOSING: AtomicBool = AtomicBool::new(false);
static FAST_CLOSE: AtomicBool = AtomicBool::new(false);
static ON_CLOSING: std::sync::RwLock<Vec<fn()>> = std::sync::RwLock::new(Vec::new());

#[cfg(test)]
static TEST_CLOSE_HOOK: Mutex<Option<Box<dyn Fn(&str) + Send>>> = Mutex::new(None);

/// True once the process has begun shutting down (window closed, console signal, or `exit`).
/// Hot paths (GPU submission, present, HUD/overlay) poll this lock-free to stop new work at once.
#[inline]
pub fn is_closing() -> bool {
    CLOSING.load(Ordering::Acquire)
}

/// True when shutdown was initiated interactively (window close or console close/Ctrl+C), where
/// slow non-essential waits such as pending still captures should be skipped.
#[inline]
pub(crate) fn is_fast_close() -> bool {
    FAST_CLOSE.load(Ordering::Acquire)
}

/// Register a quick, non-deadlocking hook to run when an interactive close begins (for example,
/// quiescing in-flight GPU work and releasing the swap chain while the hidden game HWND is valid).
pub fn on_closing(f: fn()) {
    ON_CLOSING.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

fn run_closing_hooks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Ok(hooks) = ON_CLOSING.try_read() {
            for &f in hooks.iter() {
                f();
            }
        }
    });
}

/// Stop new GPU work, hide windows, and run closing hooks once (before exit reports or process
/// termination). Safe to call from `quit-now`, `request_close`, and `exit`.
pub(crate) fn begin_closing() -> u128 {
    CLOSING.store(true, Ordering::Release);
    progress::close_startup();
    hud::hide();
    overlay::hide();
    overlay::hide_game_window();
    let t = std::time::Instant::now();
    run_closing_hooks();
    t.elapsed().as_millis()
}

/// Begin an immediate, clean process shutdown (idempotent). Used by the game window's `WM_CLOSE` /
/// `WM_DESTROY` subclass and the console control handler so closing the window never leaves a
/// headless background process running.
pub fn request_close(reason: &'static str) {
    if CLOSING.swap(true, Ordering::AcqRel) {
        return;
    }
    FAST_CLOSE.store(true, Ordering::Release);
    #[cfg(test)]
    {
        let hook = TEST_CLOSE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = hook.as_ref() {
            f(reason);
            return;
        }
    }
    write_log(format_args!("host: closing ({reason})"));
    progress::close_startup();
    hud::hide();
    overlay::hide();
    overlay::hide_game_window();
    // Hard watchdog: guarantee full process termination even if an exit hook or driver call stalls.
    let _ = std::thread::Builder::new().name("victory-close-watchdog".into()).spawn(|| {
        std::thread::sleep(std::time::Duration::from_millis(4000));
        unsafe { pe::TerminateProcess(pe::GetCurrentProcess(), 0) };
    });
    let spawned = std::thread::Builder::new().name("victory-shutdown".into()).spawn(|| {
        exit(0)
    });
    if spawned.is_err() {
        unsafe { pe::TerminateProcess(pe::GetCurrentProcess(), 0) };
    }
}

pub(crate) fn install_console_ctrl_handler() {
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }
    unsafe extern "system" fn handler(ctrl_type: u32) -> i32 {
        let reason = match ctrl_type {
            0 => "console Ctrl+C",
            1 => "console Ctrl+Break",
            2 => "console window closed",
            5 => "user logoff",
            6 => "system shutdown",
            _ => return 0,
        };
        request_close(reason);
        1
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        SetConsoleCtrlHandler(Some(handler), 1);
    });
}

/// End the process at once. Not `process::exit`: once game code has run, the shared C
/// runtime's exit list belongs to a live game and must not run under it.
pub(crate) fn exit(code: u32) -> ! {
    let q_ms = begin_closing();
    let t_w = std::time::Instant::now();
    listen::write();
    verdict::write();
    meter::scorecard();
    let w_ms = t_w.elapsed().as_millis();
    write_log(format_args!("host: exit(code={code}): gpu quiesce {q_ms} ms, reports {w_ms} ms; terminating process"));
    unsafe { pe::TerminateProcess(pe::GetCurrentProcess(), code) };
    std::process::abort()
}

#[macro_export]
macro_rules! log {
    ($($t:tt)*) => { $crate::write_log(format_args!($($t)*)) };
}

/// Something not written yet that the game can survive: counted, logged at its first hit.
#[macro_export]
macro_rules! stub {
    ($name:literal) => {{
        static C: $crate::Counter = $crate::Counter::new($name);
        if C.hit() == 1 {
            $crate::log!("STUB {}", $name);
        }
    }};
}

/// A function address the game may call that stops loudly, naming `what!name`, when it is
/// called (and shows in the census at its first touch): for methods of interfaces nobody has
/// written yet, handed out where the game expects a table of functions.
pub fn unwritten(what: &str, name: &str) -> *const c_void {
    bind::make_thunk_as(what, name, 0, 0, true) as *const c_void
}

/// Bind every import of `name` from the game's own DLL `dll` to `wrapper` instead, and store
/// the real export's address in `real` when it is bound (forwards followed). Registered before
/// `run`; the DLL stays the game's (its other exports bind as before).
pub fn wrap_game_export(dll: &str, name: &str, wrapper: usize, real: &'static std::sync::atomic::AtomicUsize) {
    bind::wrap_game_export(dll, name, wrapper, real)
}

/// An export of the game's exe (by name, or "#ordinal"), once host has mapped it; None
/// before. For example the exe's allocation hook table, `__XMemAllocationHooks__`.
pub fn exe_export(name: &str) -> Option<usize> {
    bind::exe_export(name)
}

/// A stop. `stop!("name", fallback)`: in a run it goes on: `WENT ON name` logged at its first
/// hit, a counter of that name, and `fallback` is the macro's value (the answer that lets the
/// game go on: not found, the failure the game handles, a plain result); `VICTORY_STRICT=1` and
/// the calling crate's unit tests keep the stop. `stop!("name")` (no fallback) still ends the
/// run: the form for sites not given their answer yet.
#[macro_export]
macro_rules! stop {
    ($name:literal) => {
        $crate::stop_now($name)
    };
    ($name:literal, $fallback:expr) => {{
        if cfg!(test) {
            $crate::stop_now($name)
        }
        $crate::go_on($name);
        $fallback
    }};
}

/// Whether a stop ends the run (`VICTORY_STRICT=1`).
pub fn strict() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_STRICT").as_deref() == Ok("1"))
}

/// A stop that goes on (see `stop!`): counted under its name, `WENT ON <name>` logged at its
/// first hit; true then (the site may log its facts once). Strict, or host's own unit tests:
/// the stop.
pub fn go_on(name: &str) -> bool {
    if strict() || cfg!(test) {
        stop_now(name)
    }
    static SEEN: Mutex<Option<std::collections::HashMap<String, &'static Counter>>> = Mutex::new(None);
    let c = *SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(name.to_string())
        .or_insert_with(|| Box::leak(Box::new(Counter::new(Box::leak(format!("WENT ON {name}").into_boxed_str())))));
    let first = c.hit() == 1;
    if first {
        write_log(format_args!("WENT ON {name}"));
    }
    first
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn CreateMutexW(attr: usize, owner: i32, name: *const u16) -> isize;
    fn GetLastError() -> u32;
    #[link_name = "CloseHandle"]
    fn close_handle(h: isize) -> i32;
    #[link_name = "Sleep"]
    fn sleep_ms(ms: u32);
}

/// One game instance on this PC at a time (the owner's rule: a second one takes the machine past
/// its commit limit and freezes it). A named object lives as long as its process; a later
/// instance waits here until the earlier one has ended.
fn one_instance() {
    let name: Vec<u16> = "Local\\victory-native-one-instance\0".encode_utf16().collect();
    let mut said = false;
    loop {
        let h = unsafe { CreateMutexW(0, 0, name.as_ptr()) };
        if unsafe { GetLastError() } != 183 {
            return; // ours; kept open until the process ends
        }
        if !said {
            eprintln!("host: another game instance is running; waiting for it to end (one at a time)");
            said = true;
        }
        unsafe {
            close_handle(h);
            sleep_ms(2000);
        }
    }
}

/// Map the exe, bind imports (Windows' own straight to Windows, console-only to `tables`),
/// apply patches, call the entry point. Lane A writes this; gate 0 is its first proof.
///
/// Switches: `VICTORY_CENSUS=1` logs, in order, the first touch of every import and every
/// run-time load; `VICTORY_DRY=1` maps and binds everything and ends before any game code
/// runs; `VICTORY_RUN=<name>` also writes the log to `logs_dir()\<name>.log`;
/// `VICTORY_EXE` names another exe (the tests' own).
pub fn run(tables: &[Exports]) -> ! {
    if let Some(run) = std::env::var_os("VICTORY_RUN") {
        one_instance();
        let dir = paths::logs_dir();
        let _ = std::fs::create_dir_all(&dir);
        let mut p = dir.join(run);
        p.as_mut_os_string().push(".log");
        if let Err(e) = log_to(&p) {
            log!("host: log file {}: {e}", p.display());
        }
    }
    bind::run(tables)
}

#[cfg(test)]
pub(crate) struct CloseTestGuard {
    _serial: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl CloseTestGuard {
    pub(crate) fn install(f: impl Fn(&str) + Send + 'static) -> Self {
        static SERIAL: Mutex<()> = Mutex::new(());
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        CLOSING.store(false, Ordering::Release);
        FAST_CLOSE.store(false, Ordering::Release);
        *TEST_CLOSE_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
        Self { _serial: serial }
    }
}

#[cfg(test)]
impl Drop for CloseTestGuard {
    fn drop(&mut self) {
        *TEST_CLOSE_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
        CLOSING.store(false, Ordering::Release);
        FAST_CLOSE.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_counter_shows_only_after_it_fires() {
        static C: Counter = Counter::new("test: fires");
        assert!(!counters().iter().any(|(n, _)| *n == "test: fires"));
        assert_eq!(C.hit(), 1);
        assert_eq!(C.add(2), 3);
        assert!(counters().contains(&("test: fires", 3)));
    }

    #[test]
    fn gpu_write_hook_delivers_address_span_and_kind() {
        static SEEN: Mutex<Vec<(u64, u64, u8)>> = Mutex::new(Vec::new());
        let _ = GPU_WRITE_HOOK.set(|va, len, kind| SEEN.lock().unwrap().push((va, len, kind)));
        if let Some(f) = GPU_WRITE_HOOK.get() {
            f(0x2_0000_1000, 4096, 2);
        }
        assert!(SEEN.lock().unwrap().contains(&(0x2_0000_1000, 4096, 2)));
    }
}
