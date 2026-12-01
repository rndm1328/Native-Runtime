//! Streamed pages kept in one place. A graphics page of the streaming pool whose bytes stream has
//! sent to the card is read by the card from its copy; the PC page under it stays committed and,
//! once written, stays in the working set (RAM this process holds) for the rest of the run.
//!
//! `VICTORY_POOL_RELEASE=trim` (on by default; `VICTORY_POOL_RELEASE=0` turns it off): a little
//! after a page is sent, each address that shows it (the processor window's, the card window's,
//! mem's own view) is asked to leave the working set.
//! The page's contents stay valid: Windows keeps the page on its lists and, under pressure, in the
//! page file, and a later touch brings it back with no help from us. Commit does not fall; RAM in
//! use does. A page mapped anew before its turn is left alone.
//!
//! The drops are made by a thread of the trim's own, never by the thread that reports a send (a
//! game thread or a stream worker): that thread only queues the page. The processor window's
//! deferred unmaps stay on under the trim: an address whose unmap was deferred ("parked": no page
//! shows there for the game, the Windows view is still mapped) keeps its page in the working set,
//! and a pool page can be parked at several addresses, so every parked address is asked to leave
//! at the trim's next pass, whatever its page is (`VICTORY_POOL_RELEASE_PARKED=0`: left alone).
//! No view is unmapped for it.
//!
//! `VICTORY_POOL_RELEASE_WATCH=1` adds an audit, off by default: 10 s and 60 s after a page is
//! dropped Windows is asked whether it is back in the working set and at which address (the
//! processor window's or mem's own view's), counted for texture pages and window-buffer pages
//! apart: the measure of who still reads a page whose bytes are on the card.
//!
//! The two Windows rules this rests on are tests here: an address of a section view that is not
//! locked leaves the working set when unlocked (the call reports "not locked" and drops it), page
//! by page and address by address, with its bytes intact; and the same holds for a section a
//! Direct3D 12 heap was opened over.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::ERROR_NOT_LOCKED;
use windows::Win32::System::Memory::VirtualUnlock;

use crate::pages::PAGE;
use crate::streaming::PoolView;

/// How long after stream's word a page is dropped (`VICTORY_POOL_SETTLE=<secs>`, default 2):
/// the worker that makes the card copy and any immediate post-arrival processor or window-fill
/// reads finish first.
fn settle() -> Duration {
    static D: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let secs = std::env::var("VICTORY_POOL_SETTLE").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(2).max(1);
        Duration::from_secs(secs)
    })
}

/// Minimum interval between `due()` passes (`VICTORY_POOL_CADENCE_MS=<ms>`, default 500, or 2000
/// when `VICTORY_POOL_SETTLE >= 6` unless overridden).
fn cadence() -> Duration {
    static D: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let default_ms = if settle() >= Duration::from_secs(6) { 2000 } else { 500 };
        let ms = std::env::var("VICTORY_POOL_CADENCE_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(default_ms).max(100);
        Duration::from_millis(ms)
    })
}

static DROPPED: host::Counter = host::Counter::new("mem: pool release: sent graphics pages asked to leave the working set (pages, once a turn)");
static ASKED: host::Counter = host::Counter::new("mem: pool release: calls made to Windows for them (a run of neighbouring addresses each)");
static REFUSED: host::Counter = host::Counter::new("mem: pool release: calls Windows refused (an error other than not-locked)");
static STALE: host::Counter = host::Counter::new("mem: pool release: pages mapped anew before their turn (left alone)");
static LEFT_GPU: host::Counter = host::Counter::new("mem: pool release: sent pages no longer in the GPU window at their turn (system pages, left alone)");
static NOT_WHOLLY: host::Counter = host::Counter::new("mem: pool release: sent pages with bytes not wholly on the card (left alone)");
static WINDOW_DELAYED: host::Counter = host::Counter::new("mem: pool release: sent pages read by a window fill, their trim delayed");
static NOWHERE: host::Counter = host::Counter::new("mem: pool release: sent pages shown at no address mem knows (nothing to drop)");
static OWN_TRIMMED: host::Counter = host::Counter::new("mem: pool release: addresses of mem's own view of the pool asked to leave the working set (pages)");
static PARKED_TRIMMED: host::Counter = host::Counter::new("mem: pool release: parked processor-window addresses (unmap deferred) asked to leave the working set (pages)");
static PARKED_STALE: host::Counter = host::Counter::new("mem: pool release: parked processor-window addresses showing a page again at their turn (left alone)");
static SPLIT: host::Counter = host::Counter::new("mem: pool release: runs of addresses Windows refused whole, asked again in halves");

/// Parse `VICTORY_POOL_RELEASE`: defaults to `true` (`trim`) in runtime builds (`false` under
/// `cfg!(test)` unless explicitly set to `"trim"` so deterministic `steps` tests run without the
/// background thread), and turns off on `"0"` / `"off"` / `"none"`. Unknown values return `None`.
pub(crate) fn parse_trim_switch(raw: Option<&str>, default_on: bool) -> Option<bool> {
    match raw.map(str::trim) {
        None | Some("") => Some(default_on),
        Some("trim") | Some("1") => Some(true),
        Some("0") | Some("off") | Some("none") => Some(false),
        Some(_) => None,
    }
}

fn trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_POOL_RELEASE").ok();
        match parse_trim_switch(raw.as_deref(), !cfg!(test)) {
            Some(true) => {
                host::log!(
                    "mem: pool release: sent graphics pages wholly on the card leave the working set {} s after they are sent, every {} ms (VICTORY_POOL_RELEASE=trim; =0 disables)",
                    settle().as_secs(),
                    cadence().as_millis()
                );
                true
            }
            Some(false) => {
                if !cfg!(test) {
                    host::log!("mem: pool release disabled (VICTORY_POOL_RELEASE=0)");
                }
                false
            }
            None => {
                host::stub!("mem: VICTORY_POOL_RELEASE has a form that is not written (only trim or 0 is): nothing is released");
                false
            }
        }
    })
}

/// Where each pool page shows in the two windows, kept from the pool's map events so a sent page's
/// addresses are known without a walk of every view.
#[derive(Default)]
struct Shown {
    /// By pool page: the tile + 1 it shows at in the processor's window and in the card's (0: none).
    tiles: Vec<[u32; 2]>,
    /// By window and tile: the pool page + 1 shown there (0: none).
    pages: [Vec<u32>; 2],
}

static SHOWN: Mutex<Shown> = Mutex::new(Shown { tiles: Vec::new(), pages: [Vec::new(), Vec::new()] });
static QUEUE: Mutex<VecDeque<(Instant, u32)>> = Mutex::new(VecDeque::new());
/// Bitset of pool pages stream marked as having every byte on the card (`1`), plus whether stream
/// has ever reported a `wholly` bit (`true` once running under `stream`).
static WHOLLY: Mutex<(bool, Vec<u64>)> = Mutex::new((false, Vec::new()));

/// By pool page: the card's window buffer holds its tile (stream's word, `pool_page_in_window`).
static WINDOW: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Stream's word of how the card holds sent pool page `index`: `true` when the window buffer holds
/// its tile (bytes a buffer bind reads; a later bind may have it copied again from the PC page),
/// `false` when every byte of it lies in sent textures only. The trim's later check of dropped
/// pages (`watch_check`) is counted by this.
pub fn pool_page_in_window(index: u32, window: bool) {
    let mut g = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let w = index as usize / 64;
    if window {
        if g.len() <= w {
            g.resize(w + 1, 0);
        }
        g[w] |= 1u64 << (index % 64);
    } else if let Some(slot) = g.get_mut(w) {
        *slot &= !(1u64 << (index % 64));
    }
}

/// What stream last said of pool page `index` with `pool_page_in_window` (stream's tests read it back).
#[doc(hidden)]
pub fn pool_page_in_window_now(index: u32) -> bool {
    in_window(index)
}

fn in_window(index: u32) -> bool {
    WINDOW.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize / 64).is_some_and(|&w| w >> (index % 64) & 1 != 0)
}

/// A pool page the trim dropped, watched for a later touch: when it was dropped, its address in
/// the processor window and in mem's own view (0: none was dropped), whether the window buffer
/// held it, and the checks made so far.
#[derive(Clone, Copy)]
struct Dropped {
    at: Instant,
    cpu: usize,
    own: usize,
    window: bool,
    checks: u8,
}

static WATCH: Mutex<Option<std::collections::HashMap<u32, Dropped>>> = Mutex::new(None);
/// Set once a page is watched: `forget` costs nothing before.
static WATCHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A dropped page is checked this long after its drop, and once more after the second span.
const FIRST_CHECK: Duration = Duration::from_secs(10);
const SECOND_CHECK: Duration = Duration::from_secs(60);

static CHECKED: [host::Counter; 2] = [
    host::Counter::new("mem: pool release: dropped texture pages (every byte in sent textures) checked 10 s later for a touch"),
    host::Counter::new("mem: pool release: dropped window-buffer pages checked 10 s later for a touch"),
];
static CHECKED_AGAIN: [host::Counter; 2] = [
    host::Counter::new("mem: pool release: dropped texture pages still out at 10 s, checked again at 60 s"),
    host::Counter::new("mem: pool release: dropped window-buffer pages still out at 10 s, checked again at 60 s"),
];
static BACK_AT_WINDOW: [host::Counter; 2] = [
    host::Counter::new("mem: pool release: dropped texture pages found back in the working set at the processor window's address (read or written through the game's window)"),
    host::Counter::new("mem: pool release: dropped window-buffer pages found back in the working set at the processor window's address (read or written through the game's window)"),
];
static BACK_AT_OWN: [host::Counter; 2] = [
    host::Counter::new("mem: pool release: dropped texture pages found back in the working set at mem's own view (read by stream, or written by an arrival)"),
    host::Counter::new("mem: pool release: dropped window-buffer pages found back in the working set at mem's own view (read by stream, or written by an arrival)"),
];
static UNJUDGED: host::Counter = host::Counter::new("mem: pool release: dropped pages that got new bytes, another tile or left the card's window before their first check (not judged)");

/// `VICTORY_POOL_RELEASE_WATCH=1`: the trim's audit of dropped pages (`watch_check`). Off by
/// default: it keeps a record of each dropped page and asks Windows about 32 addresses for it, about
/// 30 ms of the trim thread a pass at most, which a run that is not measuring touches need not pay.
/// With it off no page is watched, so `forget` and `watch_check` do nothing.
fn watch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(test) || *ON.get_or_init(|| std::env::var("VICTORY_POOL_RELEASE_WATCH").as_deref() == Ok("1"))
}

fn watch(index: u32, d: Dropped) {
    if !watch_on() {
        return;
    }
    WATCH.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(index, d);
    WATCHING.store(true, std::sync::atomic::Ordering::Release);
}

/// Pool page `index` is no longer sent as it was (new bytes, another tile, out of the card's
/// window): a touch of it from now on is its new use, so it is watched no more. Called under
/// stream's lock: a map removal, no system call.
fn forget(index: u32) {
    if !WATCHING.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let gone = WATCH.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&index));
    if gone.is_some_and(|d| d.checks == 0) {
        UNJUDGED.hit();
    }
}

/// (`VICTORY_POOL_RELEASE_WATCH=1` only.)
/// The trim's question to Windows about the pages it dropped: is any 4 KiB of a page back in the
/// working set, and at which address? A page left alone stays out; one read or written since is
/// back at the address it was touched through: the processor window's (the game, or a reader of
/// ours through that window) or mem's own view's (stream's readers; an arrival's writes end the
/// watch before, in `forget`). Each page is asked `FIRST_CHECK` after its drop and, if still out,
/// once more at `SECOND_CHECK`; a page found back is counted once and watched no more. At most
/// `most` pages a pass. No lock is held while Windows is asked.
fn watch_check(now: Instant, most: usize) {
    if !WATCHING.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let due: Vec<(u32, Dropped)> = {
        let g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_ref() else { return };
        m.iter()
            .filter(|(_, d)| {
                let age = now.saturating_duration_since(d.at);
                (d.checks == 0 && age >= FIRST_CHECK) || (d.checks == 1 && age >= SECOND_CHECK)
            })
            .take(most)
            .map(|(&i, &d)| (i, d))
            .collect()
    };
    if due.is_empty() {
        return;
    }
    const PARTS: usize = PAGE / 4096;
    let mut addrs = Vec::with_capacity(due.len() * 2 * PARTS);
    for (_, d) in &due {
        for a in [d.cpu, d.own] {
            if a != 0 {
                addrs.extend((0..PARTS).map(|k| a + k * 4096));
            }
        }
    }
    let held = crate::resident::in_working_set(&addrs);
    let mut g = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    let mut i = 0;
    for (index, d) in due {
        let mut back = [false; 2];
        for (w, a) in [d.cpu, d.own].into_iter().enumerate() {
            if a != 0 {
                back[w] = held[i..i + PARTS].iter().any(|&h| h);
                i += PARTS;
            }
        }
        // Forgotten or dropped anew while Windows was asked: that answer is another page's.
        let Some(e) = m.get_mut(&index).filter(|e| e.at == d.at && e.checks == d.checks) else { continue };
        let kind = d.window as usize;
        if d.checks == 0 { CHECKED[kind].hit() } else { CHECKED_AGAIN[kind].hit() };
        if back[0] {
            BACK_AT_WINDOW[kind].hit();
        }
        if back[1] {
            BACK_AT_OWN[kind].hit();
        }
        if back[0] || back[1] || d.checks >= 1 {
            m.remove(&index);
        } else {
            e.checks = 1;
        }
    }
}

/// Stream's mark of whether pool page `index` has every byte on the card (`SENT_WHOLLY`).
pub fn pool_page_wholly(index: u32, wholly: bool) {
    if !wholly {
        forget(index);
    }
    let mut g = WHOLLY.lock().unwrap_or_else(|e| e.into_inner());
    g.0 = true;
    let w = index as usize / 64;
    if wholly {
        if g.1.len() <= w {
            g.1.resize(w + 1, 0);
        }
        g.1[w] |= 1u64 << (index % 64);
    } else if let Some(slot) = g.1.get_mut(w) {
        *slot &= !(1u64 << (index % 64));
    }
}

fn is_wholly(index: u32) -> bool {
    let g = WHOLLY.lock().unwrap_or_else(|e| e.into_inner());
    !g.0 || g.1.get(index as usize / 64).is_some_and(|&w| w >> (index % 64) & 1 != 0)
}

/// Stream's word that a window fill just read pool page `index` after it was sent: push its turn
/// back by `settle()` so the copy finishes before any trim.
pub fn pool_page_window_filled(index: u32) {
    // The window buffer holds its tile from now on.
    pool_page_in_window(index, true);
    if !trim() {
        return;
    }
    WINDOW_DELAYED.hit();
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back((Instant::now(), index));
}

fn slot<T: Default + Clone>(v: &mut Vec<T>, i: usize) -> &mut T {
    if v.len() <= i {
        v.resize(i + 1, T::default());
    }
    &mut v[i]
}

impl Shown {
    fn clear(&mut self, w: usize, tile: u32) {
        let old = std::mem::take(slot(&mut self.pages[w], tile as usize));
        if old != 0 {
            let t = &mut slot(&mut self.tiles, old as usize - 1)[w];
            if *t == tile + 1 {
                *t = 0;
            }
        }
    }

    fn mapped(&mut self, w: usize, tile: u32, first: u32, n: u32) {
        for k in 0..n {
            self.clear(w, tile + k);
            *slot(&mut self.pages[w], (tile + k) as usize) = first + k + 1;
            slot(&mut self.tiles, (first + k) as usize)[w] = tile + k + 1;
        }
    }

    fn unmapped(&mut self, w: usize, tile: u32, n: u32) {
        for k in 0..n {
            self.clear(w, tile + k);
        }
    }

    fn tiles_of(&self, page: u32) -> [Option<u32>; 2] {
        let t = self.tiles.get(page as usize).copied().unwrap_or_default();
        [t[0].checked_sub(1), t[1].checked_sub(1)]
    }
}

/// The pool's map events, from `streaming::translate`.
pub(crate) fn pool_mapped(view: PoolView, tile: u32, first: u32, n: u32) {
    SHOWN.lock().unwrap_or_else(|e| e.into_inner()).mapped(view as usize, tile, first, n);
}

pub(crate) fn pool_unmapped(view: PoolView, tile: u32, n: u32) {
    SHOWN.lock().unwrap_or_else(|e| e.into_inner()).unmapped(view as usize, tile, n);
}

/// Ask Windows to drop `[va, va + len)` from the working set. True when it did: unlocking memory
/// that is not locked reports "not locked" and removes its pages from the working set. Memory
/// that was locked is unlocked by the first call and dropped by the second.
pub fn drop_from_working_set(va: usize, len: usize) -> bool {
    for _ in 0..2 {
        match unsafe { VirtualUnlock(va as _, len) } {
            Ok(()) => continue,
            Err(e) => return e.code() == ERROR_NOT_LOCKED.to_hresult(),
        }
    }
    false
}

/// Stream's word that pool page `index` is on the card: its turn to leave the working set comes
/// after `SETTLE`. Only queued here: the caller is a game thread or a stream worker, and the drops
/// are the trim thread's.
pub(crate) fn page_sent(index: u32) {
    if !trim() {
        return;
    }
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back((Instant::now(), index));
    start();
}

/// The trim's own thread, started at the first page queued: a pass every `cadence()`.
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new()
            .name("mem pool release".into())
            .spawn(|| loop {
                std::thread::sleep(cadence());
                due();
            })
            .expect("the mem pool release thread");
    });
}

/// `VICTORY_POOL_RELEASE_PARKED=0`: parked processor-window addresses are left in the working set.
fn parked_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_POOL_RELEASE_PARKED").as_deref() != Ok("0"))
}

/// Processor-window spans whose unmap was deferred since the last pass: (address, bytes).
static PARKED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// mem's word (under its state lock) that `[va, va + len)` of the processor window no longer shows
/// a page while its Windows view stays mapped. Only queued.
pub(crate) fn parked(va: usize, len: usize) {
    if !trim() || !parked_on() {
        return;
    }
    park(va, len);
    start();
}

fn park(va: usize, len: usize) {
    PARKED.lock().unwrap_or_else(|e| e.into_inner()).push((va, len));
}

/// The parked addresses queued since the last pass, a page each, less those where `shows` a page
/// again (mapped anew since: the game reads there, so it is left alone).
fn parked_due(shows: impl Fn(usize) -> bool) -> Vec<usize> {
    let spans = std::mem::take(&mut *PARKED.lock().unwrap_or_else(|e| e.into_inner()));
    let mut at = Vec::new();
    for (va, len) in spans {
        for a in (va..va + len).step_by(PAGE) {
            if shows(a) {
                PARKED_STALE.hit();
            } else {
                PARKED_TRIMMED.hit();
                at.push(a);
            }
        }
    }
    at
}

/// Ask Windows to drop `n` pages from `va`; a run it refuses whole is asked again in halves, so one
/// address it will not take (no view there any more) costs the others nothing. Returns the pages
/// refused.
fn drop_run(va: usize, n: usize) -> usize {
    ASKED.hit();
    if drop_from_working_set(va, n * PAGE) {
        return 0;
    }
    if n == 1 {
        return 1;
    }
    SPLIT.hit();
    let half = n / 2;
    drop_run(va, half) + drop_run(va + half * PAGE, n - half)
}

/// Drop every address of `at`, neighbours in one call. Returns the pages Windows refused.
fn drop_all(at: Vec<usize>) -> usize {
    let mut refused = 0;
    for (va, n) in runs_of(at, 512) {
        refused += drop_run(va, n);
    }
    REFUSED.add(refused as u64);
    refused
}

/// Sorted page addresses as runs of neighbours: (first address, pages), no run over `most` pages.
pub(crate) fn runs_of(mut at: Vec<usize>, most: usize) -> Vec<(usize, usize)> {
    at.sort_unstable();
    at.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for va in at {
        match runs.last_mut() {
            Some((first, n)) if *first + *n * PAGE == va && *n < most => *n += 1,
            _ => runs.push((va, 1)),
        }
    }
    runs
}

/// One pass of the trim (its own thread, every `cadence()`): every queued page whose turn has
/// come and every address parked since the last pass, each page once however often it was sent
/// meanwhile, and neighbouring addresses in one call: a drop costs a system call and a word to
/// every processor that the mapping is gone.
pub(crate) fn due() {
    if !trim() {
        return;
    }
    let now = Instant::now();
    let mut at = sent_due(now, settle());
    at.extend(parked_due(crate::pages::shows_a_page));
    if !at.is_empty() {
        drop_all(at);
    }
    // Pages dropped in earlier passes: back in the working set since? Only with
    // VICTORY_POOL_RELEASE_WATCH=1 (no page is watched otherwise); 4,096 pages a pass: about 30 ms.
    watch_check(now, 4096);
}

/// The addresses of the queued sent pages whose turn has come (`wait` after their last send or
/// window fill): the processor window's, the card window's when it is really mapped, and mem's own
/// view's. A page mapped anew since, one that left the GPU window (a system page now) and one
/// with bytes the card does not hold give none.
fn sent_due(now: Instant, wait: Duration) -> Vec<usize> {
    let mut ready = Vec::new();
    {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|&(t, _)| now.saturating_duration_since(t) >= wait) {
            ready.push(q.pop_front().unwrap().1);
        }
        // A page sent again (or delayed by a window fill) since is dropped at that later turn, once.
        let later: std::collections::HashSet<u32> = q.iter().map(|e| e.1).collect();
        ready.retain(|i| !later.contains(i));
    }
    ready.sort_unstable();
    ready.dedup();
    if ready.is_empty() {
        return Vec::new();
    }
    let Some(w) = crate::streaming::pool_windows() else { return Vec::new() };
    // mem's own view of the pool: published without the state lock once stream has read a page.
    let own = crate::streaming::pool_own_view(w.section).or_else(|| crate::state().pages.own_views().into_iter().find(|v| v.0 == w.section).map(|v| v.1));
    let mut at: Vec<usize> = Vec::with_capacity(ready.len() * 3);
    let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    for index in ready {
        if !crate::resident::still_sent(index) {
            STALE.hit();
            continue;
        }
        let tiles = shown.tiles_of(index);
        // A page that left the GPU window is now a processor-only system page (or unmapped):
        // never trim active system pages.
        if tiles[1].is_none() {
            LEFT_GPU.hit();
            continue;
        }
        if !is_wholly(index) {
            NOT_WHOLLY.hit();
            continue;
        }
        let before = at.len();
        let cpu = tiles[0].map_or(0, |t| w.cpu + t as usize * PAGE);
        let own_at = own.map_or(0, |o| o + index as usize * PAGE);
        if cpu != 0 {
            at.push(cpu);
        }
        if !crate::streaming::gpu_window_virtual_only_active() {
            at.extend(tiles[1].map(|t| w.gpu + t as usize * PAGE));
        }
        if own_at != 0 {
            OWN_TRIMMED.hit();
            at.push(own_at);
        }
        if at.len() == before {
            NOWHERE.hit();
        } else {
            DROPPED.hit();
            watch(index, Dropped { at: now, cpu, own: own_at, window: in_window(index), checks: 0 });
        }
    }
    at
}

/// The trim's own steps for the tests of the whole path (`crate::tests`), without the
/// `VICTORY_POOL_RELEASE` gate: (park a span, the parked addresses due, queue a sent page, the sent
/// pages' addresses due, drop them).
#[cfg(test)]
pub(crate) mod steps {
    use super::*;

    pub(crate) fn park(va: usize, len: usize) {
        super::park(va, len);
    }

    pub(crate) fn parked_due() -> Vec<usize> {
        super::parked_due(crate::pages::shows_a_page)
    }

    pub(crate) fn queue(index: u32, sent: Instant) {
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back((sent, index));
    }

    pub(crate) fn sent_due(now: Instant, wait: Duration) -> Vec<usize> {
        super::sent_due(now, wait)
    }

    pub(crate) fn drop_all(at: Vec<usize>) -> usize {
        super::drop_all(at)
    }

    /// (parked addresses asked, parked addresses left alone, sent pages left for having left the
    /// GPU window, runs asked again in halves)
    pub(crate) fn counts() -> [u64; 4] {
        [PARKED_TRIMMED.get(), PARKED_STALE.get(), LEFT_GPU.get(), SPLIT.get()]
    }

    pub(crate) fn watch_check(now: Instant) {
        super::watch_check(now, usize::MAX);
    }

    /// By kind (0 texture pages, 1 window-buffer pages): (checked at 10 s, checked again at 60 s,
    /// back at the processor window's address, back at mem's own view); then the pages not judged.
    pub(crate) fn watch_counts() -> ([[u64; 4]; 2], u64) {
        let of = |k: usize| [CHECKED[k].get(), CHECKED_AGAIN[k].get(), BACK_AT_WINDOW[k].get(), BACK_AT_OWN[k].get()];
        ([of(0), of(1)], UNJUDGED.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::in_working_set;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE};

    /// A page-file section of `pages` 64 KiB pages and two views of it.
    fn section(pages: usize) -> (HANDLE, usize, usize) {
        let len = pages * PAGE;
        let h = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, (len >> 32) as u32, len as u32, None) }.unwrap();
        let view = || unsafe { MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, len) }.Value as usize;
        let (a, b) = (view(), view());
        assert!(a != 0 && b != 0 && a != b);
        (h, a, b)
    }

    fn close(h: HANDLE, views: [usize; 2]) {
        for v in views {
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as _ }) }.unwrap();
        }
        unsafe { CloseHandle(h) }.unwrap();
    }

    /// Every 4 KiB of `[va, va + len)`: in the working set or not.
    fn resident(va: usize, len: usize) -> Vec<bool> {
        in_working_set(&(va..va + len).step_by(4096).collect::<Vec<_>>())
    }

    fn fill(va: usize, len: usize, seed: u8) {
        for i in (0..len).step_by(4096) {
            unsafe { std::ptr::write_volatile((va + i) as *mut u8, seed.wrapping_add((i / 4096) as u8)) };
        }
    }

    fn check(va: usize, len: usize, seed: u8) {
        for i in (0..len).step_by(4096) {
            assert_eq!(unsafe { std::ptr::read_volatile((va + i) as *const u8) }, seed.wrapping_add((i / 4096) as u8), "byte {i:#x}");
        }
    }

    /// Windows rule 1: a page of a page-file section view leaves the working set when asked, at
    /// the address asked and only there; another view of the same page keeps holding it until it
    /// is asked too; other pages stay; and the bytes are the same when the page is touched again.
    #[test]
    fn a_section_page_leaves_the_working_set_address_by_address_and_keeps_its_bytes() {
        let (h, a, b) = section(4);
        fill(a, 4 * PAGE, 3);
        check(b, 4 * PAGE, 3);
        assert!(resident(a, 4 * PAGE).iter().all(|&r| r) && resident(b, 4 * PAGE).iter().all(|&r| r), "written and read: held at both views");
        // Page 1, through the first view only.
        assert!(drop_from_working_set(a + PAGE, PAGE));
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| !r), "gone at the address asked");
        assert!(resident(b + PAGE, PAGE).iter().all(|&r| r), "the second view still holds the page");
        assert!(resident(a, PAGE).iter().all(|&r| r) && resident(a + 2 * PAGE, 2 * PAGE).iter().all(|&r| r), "the other pages stay");
        // Through the second view too: now no address holds it.
        assert!(drop_from_working_set(b + PAGE, PAGE));
        assert!(resident(b + PAGE, PAGE).iter().all(|&r| !r));
        // Asked again: still true, nothing to do. A run of pages goes in one call.
        assert!(drop_from_working_set(a + PAGE, PAGE));
        assert!(drop_from_working_set(a + 2 * PAGE, 2 * PAGE));
        assert!(resident(a + 2 * PAGE, 2 * PAGE).iter().all(|&r| !r) && resident(b + 2 * PAGE, 2 * PAGE).iter().all(|&r| r));
        // Touched again: the same bytes, and held again where it was touched.
        check(a, 4 * PAGE, 3);
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| r));
        close(h, [a, b]);
    }

    /// Windows rule 2: the same with the section opened as a Direct3D 12 heap and a buffer placed
    /// over it (the software renderer): the open does not lock the pages, a dropped page keeps
    /// its bytes for the processor, and the heap stays usable.
    #[test]
    fn a_section_opened_as_a_heap_still_lets_its_pages_leave() {
        let _serial = crate::serial();
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::*;
        let dev: ID3D12Device3 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device3> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let (h, a, b) = section(4);
        fill(a, 4 * PAGE, 9);
        let heap: ID3D12Heap = unsafe { dev.OpenExistingHeapFromFileMapping(h) }.expect("the section as a heap");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4 * PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        unsafe { dev.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }.expect("a buffer over the opened section");
        assert!(drop_from_working_set(a + PAGE, PAGE), "the open does not lock the page");
        assert!(resident(a + PAGE, PAGE).iter().all(|&r| !r), "gone at the address asked");
        check(b, 4 * PAGE, 9);
        check(a, 4 * PAGE, 9);
        assert!(unsafe { dev.GetDeviceRemovedReason() }.is_ok());
        drop(buffer);
        drop(heap);
        close(h, [a, b]);
    }

    /// Addresses go to Windows as runs of neighbours, each address once, no run over the most.
    #[test]
    fn neighbouring_addresses_go_in_one_call() {
        let p = PAGE;
        assert_eq!(runs_of(vec![5 * p, 2 * p, 3 * p, 9 * p, 2 * p, 4 * p], 256), [(2 * p, 4), (9 * p, 1)]);
        assert_eq!(runs_of(vec![p, 2 * p, 3 * p], 2), [(p, 2), (3 * p, 1)]);
        assert!(runs_of(Vec::new(), 2).is_empty());
    }

    /// The table of where pool pages show follows maps, remaps and unmaps in both windows.
    #[test]
    fn the_shown_table_follows_the_pools_maps() {
        let mut s = Shown::default();
        s.mapped(0, 10, 100, 3);
        s.mapped(1, 20, 101, 1);
        assert_eq!([s.tiles_of(100), s.tiles_of(101), s.tiles_of(102), s.tiles_of(7)], [[Some(10), None], [Some(11), Some(20)], [Some(12), None], [None, None]]);
        // Another page at tile 11: page 101 no longer shows in the processor's window.
        s.mapped(0, 11, 300, 1);
        assert_eq!([s.tiles_of(101), s.tiles_of(300)], [[None, Some(20)], [Some(11), None]]);
        // Page 100 moves to tile 40; the unmap of its old tile, coming after, does not forget the new one.
        s.mapped(0, 40, 100, 1);
        s.unmapped(0, 10, 1);
        assert_eq!(s.tiles_of(100), [Some(40), None]);
        s.unmapped(1, 20, 1);
        assert_eq!(s.tiles_of(101), [None, None]);
    }

    /// Stream's `pool_page_wholly` bitset tracks which sent pages hold every byte on the card.
    #[test]
    fn wholly_bitset_tracks_pages_marked_and_unmarked_by_stream() {
        let _serial = crate::serial();
        pool_page_wholly(77, true);
        pool_page_wholly(78, false);
        assert!(is_wholly(77));
        assert!(!is_wholly(78));
        pool_page_wholly(77, false);
        assert!(!is_wholly(77));
    }

    #[test]
    fn pool_release_switch_defaults_on_in_runtime_and_honors_explicit_off() {
        assert_eq!(parse_trim_switch(None, true), Some(true));
        assert_eq!(parse_trim_switch(Some(""), true), Some(true));
        assert_eq!(parse_trim_switch(None, false), Some(false));
        assert_eq!(parse_trim_switch(Some("trim"), false), Some(true));
        assert_eq!(parse_trim_switch(Some("1"), false), Some(true));
        assert_eq!(parse_trim_switch(Some("0"), true), Some(false));
        assert_eq!(parse_trim_switch(Some("off"), true), Some(false));
        assert_eq!(parse_trim_switch(Some("none"), true), Some(false));
        assert_eq!(parse_trim_switch(Some("bogus"), true), None);
    }
}
