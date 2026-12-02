//! The loader's budget word kept live against the card's real budget (PLAN section 5, last bullet).
//!
//! One word is both the streaming pool's size and the loader's byte limit, written once by the
//! game at start (exe: X-30) and compared by the loader with its running total plus each load
//! (exe: X-143, X-245); its address and the total's are in `sites\mem.sites.txt`. Never below
//! the loader's running total (exe: X-246). The pool keeps its full
//! size (it is PC memory); what is limited is the word: system pages held plus the graphics bytes
//! the card can really hold, where those are the card's budget less everything on the card that
//! is not streamed graphics. The word is only lowered or restored, never raised above the
//! game's own value. `stream` reports its counts with `set_streamed`. A thread re-reads the
//! budget when Windows says it changed, and logs the word beside the budget every minute.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HANDLE, LUID};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
use windows::Win32::System::ProcessStatus::{GetPerformanceInfo, GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows::Win32::System::Threading::{CreateEventW, GetCurrentProcess, WaitForSingleObject};

static SYSTEM: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_ON_CARD: AtomicU64 = AtomicU64::new(0);
static CARD_USAGE: AtomicU64 = AtomicU64::new(0);
static CARD_BUDGET: AtomicU64 = AtomicU64::new(0);
static WORD: AtomicUsize = AtomicUsize::new(0);
static STARTED: Once = Once::new();
static DEBUG_ADAPTER: OnceLock<IDXGIAdapter3> = OnceLock::new();
const RAM_INTERVAL: Duration = Duration::from_secs(1);

/// Latest DXGI local video-memory headroom (`budget.saturating_sub(usage)`), or `None` before the
/// budget thread has reported (e.g. unit tests).
pub(crate) fn card_headroom() -> Option<u64> {
    let b = CARD_BUDGET.load(Ordering::Acquire);
    (b != 0).then(|| b.saturating_sub(CARD_USAGE.load(Ordering::Relaxed)))
}

static LOWERED: host::Counter = host::Counter::new("mem: loader budget word lowered below the game's value");
static RESTORED: host::Counter = host::Counter::new("mem: loader budget word restored to the game's value");
static CHANGED_BY_GAME: host::Counter = host::Counter::new("mem: loader budget word changed by the game after start (mem stops writing it)");
static FLOORED: host::Counter = host::Counter::new("mem: loader budget word held at the loader's running total (no further load fits: VICTORY_LOADER_WORD=follow only)");
static BUDGET_EVENTS: host::Counter = host::Counter::new("mem: card budget changes from Windows");

/// `stream` reports the streaming pool's system pages held and the bytes of its graphics pages
/// now on the card.
pub fn set_streamed(system_bytes: u64, graphics_on_card_bytes: u64) {
    SYSTEM.store(system_bytes, Ordering::Relaxed);
    GRAPHICS_ON_CARD.store(graphics_on_card_bytes, Ordering::Relaxed);
}

/// An address from the sites file, if it is there.
pub(crate) fn site(name: &str) -> Option<usize> {
    let text = std::fs::read_to_string(host::paths::sites_dir().join("mem.sites.txt")).ok()?;
    let line = text.lines().find(|l| l.split_whitespace().next() == Some(name))?;
    let a = line.split_whitespace().nth(1)?;
    usize::from_str_radix(a.trim_start_matches("0x"), 16).ok()
}

/// The word's value given the card's budget and use: never above the game's own value, and
/// never below the loader's running total `held` (exe: X-246: below it, readers that subtract the
/// total from the word go wrong).
pub(crate) fn word_for(start: u64, held: u64, system: u64, budget: u64, usage: u64, graphics_on_card: u64) -> u64 {
    let other = usage.saturating_sub(graphics_on_card);
    start.min((system + budget.saturating_sub(other)).max(held))
}

/// The console keeps the game's word (6,236 MiB): over the card's budget, Windows pages. Following
/// the budget (`VICTORY_LOADER_WORD=follow`) starved the loader when card memory outside mem's
/// homes filled the budget (gate4s/t: the word at the loader's total, the load watchdog, X-695).
fn follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LOADER_WORD").as_deref() == Ok("follow"))
}

fn committed(va: usize) -> bool {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && m.State == MEM_COMMIT
}

fn ram_log_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_RAM_LOG").as_deref() != Ok("0"))
}

fn adapter_by_luid(luid: LUID) -> windows::core::Result<IDXGIAdapter3> {
    unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumAdapterByLuid(luid) }
}

/// Find the adapter before installing the D3D callback, which must avoid calling D3D.
pub fn prepare_ram_log(dev: &ID3D12Device) {
    if ram_log_enabled() && DEBUG_ADAPTER.get().is_none() {
        match adapter_by_luid(unsafe { dev.GetAdapterLuid() }) {
            Ok(adapter) => { let _ = DEBUG_ADAPTER.set(adapter); }
            Err(e) => host::log!("mem: adapter for the D3D error snapshot unavailable: {e}"),
        }
    }
}

/// Take a fresh sample for the debug callback, without taking mem's state locks.
pub fn ram_error_line() -> Option<String> {
    if !ram_log_enabled() {
        return None;
    }
    let adapter = DEBUG_ADAPTER.get();
    let local = adapter.and_then(|a| video_memory(a, DXGI_MEMORY_SEGMENT_GROUP_LOCAL).ok());
    Some(ram_line(adapter, local.as_ref()))
}

fn video_memory(adapter: &IDXGIAdapter3, group: DXGI_MEMORY_SEGMENT_GROUP) -> windows::core::Result<DXGI_QUERY_VIDEO_MEMORY_INFO> {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info)? };
    Ok(info)
}

fn physical_memory() -> windows::core::Result<MEMORYSTATUSEX> {
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    unsafe { GlobalMemoryStatusEx(&mut m)? };
    Ok(m)
}

// GlobalMemoryStatusEx's page-file counters can be capped by the process's commit limit.
fn system_commit() -> windows::core::Result<(u64, u64)> {
    let mut p = PERFORMANCE_INFORMATION::default();
    unsafe { GetPerformanceInfo(&mut p, size_of::<PERFORMANCE_INFORMATION>() as u32)? };
    let avail = p.CommitLimit.saturating_sub(p.CommitTotal);
    Ok(((avail * p.PageSize) as u64, (p.CommitLimit * p.PageSize) as u64))
}

fn process_memory() -> windows::core::Result<PROCESS_MEMORY_COUNTERS_EX> {
    let mut p = PROCESS_MEMORY_COUNTERS_EX { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), (&mut p as *mut PROCESS_MEMORY_COUNTERS_EX).cast(), p.cb)? };
    Ok(p)
}

fn ram_line(adapter: Option<&IDXGIAdapter3>, local: Option<&DXGI_QUERY_VIDEO_MEMORY_INFO>) -> String {
    let pair = |avail: u64, total: u64| format!("{} of {}", avail >> 20, total >> 20);
    let phys = physical_memory();
    let physical = phys.as_ref().map_or_else(|e| format!("unavailable ({e})"), |m| pair(m.ullAvailPhys, m.ullTotalPhys));
    let process_commit = phys.as_ref().map_or_else(|_| "unavailable".into(), |m| pair(m.ullAvailPageFile, m.ullTotalPageFile));
    let commit = system_commit().map_or_else(|e| format!("unavailable ({e})"), |(avail, total)| pair(avail, total));
    let process = process_memory().map_or_else(
        |e| format!("process memory unavailable ({e})"),
        |p| format!("process private MB {}, working set MB {}", p.PrivateUsage >> 20, p.WorkingSetSize >> 20),
    );
    let video = |info: Option<&DXGI_QUERY_VIDEO_MEMORY_INFO>| {
        info.map_or_else(|| "unavailable".into(), |v| format!("{}/{}", v.CurrentUsage >> 20, v.Budget >> 20))
    };
    let shared = adapter.and_then(|a| video_memory(a, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).ok());
    format!("ram: avail phys MB {physical}, system commit avail MB {commit}, process commit avail MB {process_commit}, {process}; card use/budget MB local {}, non-local {}", video(local), video(shared.as_ref()))
}

/// Start the budget thread, once, when the device comes (from `attach_device`): the memory line
/// each second, and the loader's word kept when the sites file gives its address.
pub(crate) fn start(dev: &ID3D12Device) {
    if cfg!(test) {
        return; // mem's own tests: no game exe, and the word's address may hold a test's memory
    }
    let sites = site("loader_budget_word").zip(site("loader_total_word"));
    if sites.is_none() {
        host::stub!("mem: no loader budget word or total in sites\\mem.sites.txt (the word is left as the game wrote it)");
    }
    if let Some((at, _)) = sites {
        WORD.store(at, Ordering::Relaxed);
    }
    let luid: LUID = unsafe { dev.GetAdapterLuid() };
    host::hud::card_adapter(luid.LowPart, luid.HighPart);
    STARTED.call_once(|| {
        std::thread::Builder::new().name("mem budget".into()).spawn(move || run(sites, luid)).expect("the mem budget thread");
        crate::resident::start();
        crate::bufdetect::start();
        crate::bufguard::start();
        crate::cardtrim::start();
        crate::o3::start();
        crate::ownership::start();
    });
}

/// The loader's word as mem keeps it: (the game's value, the value last written).
#[derive(Default)]
struct Word {
    start: u64,
    last: u64,
    stopped: bool,
}

impl Word {
    /// Follow the card's budget; false once mem has stopped keeping it.
    fn keep(&mut self, at: usize, total: usize, info: &DXGI_QUERY_VIDEO_MEMORY_INFO) -> bool {
        if self.stopped {
            return false;
        }
        if !committed(at) {
            return true; // the exe is not mapped yet
        }
        let word = unsafe { &*(at as *const AtomicU64) };
        let now = word.load(Ordering::Relaxed);
        if self.start == 0 {
            if now == 0 {
                return true; // the game has not written it yet
            }
            (self.start, self.last) = (now, now);
            host::log!("mem: loader budget word: the game's value {} MiB ({})", now >> 20, if follow() { "following the card's budget" } else { "kept, as the console does" });
        }
        if !follow() {
            return true;
        }
        if now != self.last {
            CHANGED_BY_GAME.hit();
            host::log!("mem: loader budget word changed by the game to {} MiB; mem stops writing it", now >> 20);
            self.stopped = true;
            return false;
        }
        let (system, graphics) = (SYSTEM.load(Ordering::Relaxed), GRAPHICS_ON_CARD.load(Ordering::Relaxed));
        let held = unsafe { &*(total as *const AtomicU64) }.load(Ordering::Relaxed);
        let want = word_for(self.start, held, system, info.Budget, info.CurrentUsage, graphics);
        if want == held && want < self.start {
            FLOORED.hit();
        }
        if want != self.last {
            word.store(want, Ordering::Relaxed);
            if want < self.start { LOWERED.hit() } else { RESTORED.hit() };
            self.last = want;
        }
        true
    }
}

fn run(sites: Option<(usize, usize)>, luid: LUID) {
    let adapter = match adapter_by_luid(luid) {
        Ok(a) => a,
        Err(e) => {
            host::log!("mem: budget: the device's adapter is not found: {e}; no memory line, and the word is left as the game wrote it");
            return;
        }
    };
    // (lane I2) The card's own memory, beside which "card in use" is read: in use above it is
    // held off the card at times (Windows pages it per submission).
    if let Ok(d) = unsafe { adapter.GetDesc() } {
        host::hud::card_total(d.DedicatedVideoMemory as u64);
        host::log!("mem: the card has {} MB of its own memory ({} MB of system memory dedicated, {} MB shared)", d.DedicatedVideoMemory >> 20, d.DedicatedSystemMemory >> 20, d.SharedSystemMemory >> 20);
    }
    let event: HANDLE = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    let _cookie = unsafe { adapter.RegisterVideoMemoryBudgetChangeNotificationEvent(event) };
    let mut word = Word::default();
    let mut minute: Option<std::time::Instant> = None;
    let mut next_ram = ram_log_enabled().then(|| Instant::now() + RAM_INTERVAL);
    loop {
        // Wakes on a budget change, or every second for the line and stream's counts.
        let wait_ms = next_ram.map_or(1000, |due| {
            due.saturating_duration_since(Instant::now()).as_millis().max(1) as u32
        });
        if unsafe { WaitForSingleObject(event, wait_ms) }.0 == 0 {
            BUDGET_EVENTS.hit();
        }
        let info = video_memory(&adapter, DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
        let now = Instant::now();
        if next_ram.is_some_and(|due| now >= due) {
            next_ram = Some(now + RAM_INTERVAL);
            host::log!("mem: {}", ram_line(Some(&adapter), info.as_ref().ok()));
        }
        let Ok(info) = info else { continue };
        CARD_USAGE.store(info.CurrentUsage, Ordering::Relaxed);
        CARD_BUDGET.store(info.Budget, Ordering::Release);
        crate::residency::pressure(info.CurrentUsage, info.Budget);
        let kept = sites.is_some_and(|(at, total)| word.keep(at, total, &info));
        let held = sites.filter(|_| word.start != 0).map(|(_, total)| unsafe { &*(total as *const AtomicU64) }.load(Ordering::Relaxed));
        let w = (kept || word.stopped).then_some((word.last, word.start, held.unwrap_or(0)));
        let f = crate::figures();
        let streamed = GRAPHICS_ON_CARD.load(Ordering::Relaxed);
        let w = w.filter(|w| w.1 != 0);
        for (name, v) in gauges(&f, streamed, &info, w) {
            host::meter::gauge(name, v);
        }
        // (lane I2) The shared segment each second: system memory the card reaches. Ours there is
        // the PC memory mem opened for the card; the rest is the runtime's and driver's own (upload
        // and read-back heaps among them) and what Windows demoted from the card over its budget.
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let shared = unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared) }.is_ok().then_some(shared);
        host::hud::card_memory(info.CurrentUsage, info.Budget, shared.as_ref().map_or(0, |s| s.CurrentUsage));
        if let Some(s) = &shared {
            for (name, v) in shared_gauges(s.CurrentUsage, crate::homes::opened_bytes()) {
                host::meter::gauge(name, v);
            }
        }
        // The gauges reach the meter's line each second; the whole line goes to the log each minute.
        if minute.is_none_or(|m| m.elapsed().as_secs() >= 60) {
            minute = Some(std::time::Instant::now());
            host::meter::gauge("mem: card heaps that read like PC memory MB", crate::honest::check() as f64);
            host::log!("{}", line(&f, streamed, SYSTEM.load(Ordering::Relaxed), &info, w));
            // The shared segment: system memory the card reaches (the opened PC memory, what Windows
            // demotes over the local budget). A create fails for memory only when both are spent.
            if let Some(shared) = &shared {
                host::log!("mem: the card's shared segment {} of {} MB budget (local {} of {} MB)", shared.CurrentUsage >> 20, shared.Budget >> 20, info.CurrentUsage >> 20, info.Budget >> 20);
            }
            // Over the budget: the largest committed resources, to set beside the console's sizes.
            if info.CurrentUsage > info.Budget {
                for (i, (owner, bytes, what)) in crate::ledger::largest(20).iter().enumerate() {
                    host::log!("mem: largest card resource {}: {} MB, {owner}, {what}", i + 1, bytes >> 20);
                }
            }
            let slow = crate::homes::slow_line();
            if !slow.is_empty() {
                host::log!("mem: card bound PC memory (slow form) so far: {slow}");
            }
            if crate::ownership::on() {
                let slow_owner = crate::ownership::slow_by_owner_line();
                if !slow_owner.is_empty() {
                    host::log!("mem: card bound PC memory (slow form) by owner: {slow_owner}");
                }
                crate::ownership::publish_gauges(host::meter::world_secs().is_some());
            }
        }
    }
}

/// The line's figures as the meter's gauges (MB): the per-second line and the scorecard.
fn gauges(f: &crate::Figures, streamed_on_card: u64, info: &DXGI_QUERY_VIDEO_MEMORY_INFO, word: Option<(u64, u64, u64)>) -> Vec<(&'static str, f64)> {
    let mb = |b: u64| (b >> 20) as f64;
    let card2 = if f.pool.1 { f.pool.0 } else { 0 } + f.pieces + f.ring;
    let mut g = vec![
        ("mem: card in use MB", mb(info.CurrentUsage)),
        ("mem: card budget MB", mb(info.Budget)),
        // (orchestrator, run 19) The machine's free commit: the run's process ended with no crash line while
        // three compilers died of out-of-memory in the same second. A run that ends near 0 here died of it.
        ("mem: system commit free MB", mb(crate::status().ullAvailPageFile)),
        ("mem: process commit MB", mb(crate::process_commit())),
        ("mem: 1 static assets PC MB", mb(f.pc[0] as u64)),
        ("mem: 1 static assets card copies MB", mb(streamed_on_card)),
        ("mem: 2 per-frame PC MB", mb(f.pc[1] as u64)),
        ("mem: 2 per-frame card MB", mb(card2 as u64)),
        ("mem: 3 card results PC MB", mb(f.pc[2] as u64)),
        ("mem: 4 processor-only PC MB", mb(f.pc[3] as u64)),
        ("mem: pages shown nowhere MB", mb(f.pages_nowhere as u64)),
        ("mem: card in none of mem's homes MB", mb(info.CurrentUsage.saturating_sub(streamed_on_card + card2 as u64))),
        // What is in use beyond mem's homes and every owner's figure: the driver's own (the
        // pipelines it holds, the runtime's), and anything made with no owner named.
        ("mem: card in no owner's figure MB", mb(info.CurrentUsage.saturating_sub(card2 as u64 + crate::ledger::total()))),
    ];
    for (owner, bytes, _) in crate::ledger::owners() {
        g.push((owner_gauge(owner), mb(bytes.max(0) as u64)));
    }
    if let Some((w, _, total)) = word {
        g.push(("mem: loader word MB", mb(w)));
        g.push(("mem: loader total MB", mb(total)));
    }
    g
}

/// (lane I2) The shared segment's gauges (MB): in use, the PC memory mem opened for the card,
/// and the rest (the runtime's and driver's system-memory heaps, and what Windows demoted from
/// the card: over the local budget this is the figure that grows with demotion).
fn shared_gauges(in_use: u64, opened: u64) -> [(&'static str, f64); 3] {
    let mb = |b: u64| (b >> 20) as f64;
    [
        ("mem: card shared segment in use MB", mb(in_use)),
        ("mem: card shared segment: PC memory opened for the card MB", mb(opened)),
        ("mem: card shared segment beyond the PC memory opened MB", mb(in_use.saturating_sub(opened))),
    ]
}

#[cfg(test)]
#[test]
fn the_shared_segment_splits_into_opened_and_the_rest() {
    let g = shared_gauges(11_589 << 20, 9_000 << 20);
    assert_eq!(g.map(|x| x.1), [11_589.0, 9_000.0, 2_589.0]);
    assert_eq!(shared_gauges(5 << 20, 9 << 20)[2].1, 0.0, "opened over in use (a release between the reads) gives 0, never a wrap");
}

/// The gauge name of an owner's card bytes (made once per owner).
fn owner_gauge(owner: &'static str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<(&'static str, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut n = NAMES.lock().unwrap();
    if let Some(&(_, g)) = n.iter().find(|x| x.0 == owner) {
        return g;
    }
    let g: &'static str = Box::leak(format!("mem: card held by {owner} MB").into_boxed_str());
    n.push((owner, g));
    g
}

/// The memory line (plan 17.2, gate 4): MB by the four kinds, PC and card apart; card memory in
/// use beside the budget; what is on the card in none of mem's homes; the loader's word.
pub(crate) fn line(f: &crate::Figures, streamed_on_card: u64, system: u64, info: &DXGI_QUERY_VIDEO_MEMORY_INFO, word: Option<(u64, u64, u64)>) -> String {
    let mb = |b: u64| b >> 20;
    let pool_card = if f.pool.1 { f.pool.0 as u64 } else { 0 };
    let kind2_card = pool_card + (f.pieces + f.ring) as u64;
    let ours_on_card = streamed_on_card + kind2_card;
    let word = match word {
        Some((w, game, total)) => format!("loader word {} MB (game's {}, loader's total {})", mb(w), mb(game), mb(total)),
        None => "loader word not kept".into(),
    };
    let owners: String = crate::ledger::owners().iter().filter(|o| o.1 > 0).map(|(o, b, n)| format!(", {o} {} MB in {n}", mb(*b as u64))).collect();
    let unowned = mb(info.CurrentUsage.saturating_sub(kind2_card + crate::ledger::total()));
    format!(
        "mem line: 1 static assets PC {} MB, card copies {} MB (stream's system pages {} MB) | 2 per-frame PC {} MB, card {} MB (pool {} MB{}, pieces {} MB, ring {} MB) | 3 card results PC {} MB | 4 processor-only PC {} MB | pages shown nowhere {} MB | card {} of {} MB budget, {} MB of it in none of mem's homes (by owner{owners}; in no owner's figure {unowned} MB: the driver's pipelines and its own) | {word}",
        mb(f.pc[0] as u64), mb(streamed_on_card), mb(system),
        mb(f.pc[1] as u64), mb(kind2_card), mb(f.pool.0 as u64), if f.pool.1 || f.pool.0 == 0 { "" } else { " upload heaps in PC memory" }, mb(f.pieces as u64), mb(f.ring as u64),
        mb(f.pc[2] as u64), mb(f.pc[3] as u64), mb(f.pages_nowhere as u64),
        mb(info.CurrentUsage), mb(info.Budget), mb(info.CurrentUsage.saturating_sub(ours_on_card)),
    )
}

#[cfg(test)]
mod tests {
    use super::{physical_memory, process_memory, system_commit, word_for};
    const M: u64 = 1 << 20;

    #[test]
    fn ram_snapshot_reports_physical_commit_and_process_memory() {
        let phys = physical_memory().unwrap();
        assert!((1..=phys.ullTotalPhys).contains(&phys.ullAvailPhys));
        assert!((1..=phys.ullTotalPageFile).contains(&phys.ullAvailPageFile));
        let (avail, limit) = system_commit().unwrap();
        assert!((1..=limit).contains(&avail));
        let process = process_memory().unwrap();
        assert!(process.PrivateUsage > 0);
        assert!(process.WorkingSetSize > 0);
    }

    #[test]
    fn the_word_follows_the_card_and_never_passes_the_games_value() {
    let _serial = crate::serial();
        let start = 6236 * M;
        // Plenty of card room: the game's own value.
        assert_eq!(word_for(start, 0, 1000 * M, 9300 * M, 4000 * M, 0), start);
        // 3,000 MiB used by others, 2,000 MiB of streamed graphics on the card, 500 MiB system pages:
        // the card holds 9,300 - 3,000 = 6,300 MiB of graphics; word = 500 + 6,300, capped.
        assert_eq!(word_for(start, 0, 500 * M, 9300 * M, 5000 * M, 2000 * M), start);
        // A smaller budget (another program took card memory): lowered.
        assert_eq!(word_for(start, 0, 500 * M, 6000 * M, 5000 * M, 2000 * M), 3500 * M);
        // Over budget already: only the system pages remain.
        assert_eq!(word_for(start, 0, 500 * M, 2000 * M, 5000 * M, 2000 * M), 500 * M);
        // Never below what the loader already holds.
        assert_eq!(word_for(start, 4000 * M, 500 * M, 6000 * M, 5000 * M, 2000 * M), 4000 * M);
    }
}

#[cfg(test)]
mod commit_tests {
    /// The process's commit charge is read (a running test process holds more than 1 MB and less than 1 TB).
    #[test]
    fn the_process_commit_is_read() {
        let b = crate::process_commit();
        assert!(b > 1 << 20 && b < 1 << 40, "{b}");
    }
}
