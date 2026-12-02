//! (lane I1, r3k) Diag `VICTORY_SLOT_TRUTH=<key>[,<key>...]` or `=all` (diag and test builds):
//! does the host slot a program reads hold the view the game's own slot names at the call?
//!
//! gfx writes nothing into the game's 32-byte records (its views live on the host side), so a
//! record by itself says nothing. With the switch on, every view the game makes through the API
//! leaves a **tag** in its record, as the console's driver leaves a descriptor there: the view's
//! title address, bytes and form words, a serial and `MAGIC` sealed with the other seven words. A copy carries the record as the
//! console's does (the API copies copy the 32 bytes; the six inlined sites already do; a view in
//! one of the game's CPU-only heaps keeps its tag beside it, `SIDE`). gfx's own null fills write
//! nothing. **The switch changes game memory**: the records of views made through the API hold
//! tags instead of what was there (zeros, or an earlier lap's bytes).
//!
//! Per host slot, gfx keeps what it was last published with (the tag's serial) and what viewcache
//! last put in it (the real resource, first byte, bytes). At each draw or dispatch of a watched
//! program, every table entry its bind file names is checked on the processor, at the call:
//! 1. **serial**: the record's tag now against the host slot's (an unseen copy, the game's own
//!    write, a retaken ring chunk, a pending or replaced view not yet remade, gfx's null fill);
//! 2. **home**: the tag's title address resolved through mem now, against the host view's
//!    resource and byte range, and the raw twin's for a raw reader (a home replaced after the view
//!    was made);
//! 3. **slot table**: what the program indexes (the engine slot table's own and twin entries)
//!    against the host slot and its owner.
//!
//! The card reads descriptors and the slot table when the list runs, not at the call: each watched
//! entry's host-slot write generation is kept and compared again at the list's submission (4,
//! **later**). After the submission, each indirect call keeps its entries' generations in its
//! pass record (passes.rs), and a stall report prints them against the generations at the card's
//! time for the last call the card began (5, **at the card**).
//!
//! Every store is bounded: `HOST` by the host slots and heap handles, `SIDE` by the CPU-only
//! heaps' handles, `LATER` at `KEEP` entries a list (more are counted, not kept), `LAST` by one
//! call's entries.

use super::*;
use std::collections::HashMap;
use std::sync::Mutex;

/// The tag's seal's start (`VCI1`).
const MAGIC: u32 = 0x5643_4931;

static SERIAL: AtomicU32 = AtomicU32::new(1);
/// Tags of views at handles in the game's CPU-only heaps (no game record there).
static SIDE: Mutex<Option<HashMap<usize, [u32; 8]>>> = Mutex::new(None);

/// Per host slot: the serial it was last published with (0: none, or gfx's own), the real
/// resource and byte range viewcache last put in it, and its write generation.
#[derive(Clone, Copy, Default)]
struct Host {
    serial: u32,
    res: usize,
    first: u64,
    bytes: u64,
    gen: u32,
}
/// Keyed by `key`: a host slot, or (high bit set) a handle in one of the game's CPU-only heaps.
static HOST: Mutex<Option<HashMap<u64, Host>>> = Mutex::new(None);
const HEAP: u64 = 1 << 63;
/// Where what is kept for game handle `game` (a slot of the view table or a CPU-only heap's
/// handle) lives in `HOST`.
fn key(game: usize) -> Option<u64> {
    if crate::in_heaps(game).is_some() {
        return Some(HEAP | game as u64);
    }
    let v = get()?;
    host_now(v, v.slot_of(game)?).map(|h| h as u64)
}
/// Per game list: the watched entries checked in its recording, (host slot, generation, label).
static LATER: Mutex<Option<HashMap<usize, Vec<(u32, u32, String)>>>> = Mutex::new(None);
/// At most this many kept for one list between its submissions or resets.
const KEEP: usize = 1 << 14;
/// Per game list: the watched entries of its latest checked call (host slot, generation, label).
static LAST: Mutex<Option<HashMap<usize, Vec<(u32, u32, String)>>>> = Mutex::new(None);
/// One call's entries, as an indirect call's pass record keeps them.
pub(crate) type Entries = Vec<(u32, u32, String)>;

pub(crate) static CHECKED: host::Counter = host::Counter::new("gfx: slot truth: watched table entries checked (VICTORY_SLOT_TRUTH)");
pub(crate) static SERIAL_OFF: host::Counter = host::Counter::new("gfx: slot truth: entries whose game record does not hold the view their host slot was published with (an unseen copy or write, a retaken ring chunk, a view not yet remade, gfx's null fill)");
pub(crate) static HOME_OFF: host::Counter = host::Counter::new("gfx: slot truth: entries whose host view is not over the memory the game's record names now (another resource or range, or null)");
pub(crate) static TABLE_OFF: host::Counter = host::Counter::new("gfx: slot truth: entries the engine slot table sends to another host slot than the game slot's, or whose host slot another game slot owns");
pub(crate) static LATER_OFF: host::Counter = host::Counter::new("gfx: slot truth: watched entries whose host slot was written again between the call and the list's submission");
pub(crate) static NOT_KEPT: host::Counter = host::Counter::new("gfx: slot truth: watched entries not kept for the submission check (a list over 16384 between submissions: counted, not judged later)");
pub(crate) static AT_CARD_OFF: host::Counter = host::Counter::new("gfx: slot truth: entries of the card's last indirect call (stall report) whose host slot was written again after the call");
pub(crate) static UNTAGGED: host::Counter = host::Counter::new("gfx: slot truth: watched entries whose game record holds no tag and whose host slot none (made before the switch, or never through the API: not judged)");

fn keys() -> &'static [String] {
    static K: OnceLock<Vec<String>> = OnceLock::new();
    K.get_or_init(|| {
        if !cfg!(debug_assertions) {
            return Vec::new();
        }
        let k: Vec<String> = std::env::var("VICTORY_SLOT_TRUTH").map(|v| v.split(',').map(|k| k.trim().to_ascii_lowercase()).filter(|k| !k.is_empty()).collect()).unwrap_or_default();
        if !k.is_empty() {
            host::log!("gfx: slot truth: armed for {} program keys ({}); tags written at views made through the API", k.len(), k.join(","));
        }
        k
    })
}
#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Whether the switch is on (tags are written).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    !keys().is_empty()
}
/// Whether program `key` is checked.
pub(crate) fn watched(key: &str) -> bool {
    #[cfg(test)]
    if TEST_ON.with(|t| t.get()) {
        return true;
    }
    keys().iter().any(|k| k == "all" || k == key)
}

/// A tag's last word: `MAGIC` sealed with the other seven, so any later write over the record
/// (the game's free-list link over dword 0 of a freed slot, X-548, leaves the rest) unmakes it.
fn seal(r: &[u32; 8]) -> u32 {
    r[..7].iter().fold(MAGIC, |h, &w| (h ^ w).wrapping_mul(0x0100_0193))
}
/// Whether a record holds a whole tag.
pub(crate) fn is_tag(r: &[u32; 8]) -> bool {
    r[7] == seal(r)
}
/// The 32 bytes at a game handle: its record in the view table, or the tag beside a CPU-only
/// heap's handle (zeros: none).
fn record(game: usize) -> [u32; 8] {
    if crate::in_heaps(game).is_some() {
        return SIDE.lock().unwrap().as_ref().and_then(|m| m.get(&game).copied()).unwrap_or([0; 8]);
    }
    if get().is_some_and(|v| v.slot_of(game).is_some()) {
        // SAFETY: a slot of the game's view table, its own memory.
        return unsafe { std::ptr::read_unaligned(game as *const [u32; 8]) };
    }
    [0; 8]
}
fn put(game: usize, r: [u32; 8]) {
    if crate::in_heaps(game).is_some() {
        SIDE.lock().unwrap().get_or_insert_with(Default::default).insert(game, r);
    } else if get().is_some_and(|v| v.slot_of(game).is_some()) {
        // SAFETY: as in `record`.
        unsafe { std::ptr::write_unaligned(game as *mut [u32; 8], r) };
    }
}

/// The game made a view at handle `game` through the API (slots 17, 18, 19, 70, 71; after its
/// title address and facts are set): its record takes a tag.
pub(crate) fn made(game: usize) {
    if !on() {
        return;
    }
    let (a, f) = (address(game), facts(game));
    made_with(game, a, f);
}
/// Same as `made`, with pre-loaded `(va, facts)` so COW publishes can tag `game` before swapping
/// `Views::map` / `FlatRecord::host_slot`.
pub(crate) fn made_with(game: usize, a: u64, f: [u32; FACT_WORDS]) {
    if !on() {
        return;
    }
    let mut r = [a as u32, (a >> 32) as u32, f[3], f[0], f[6], f[1], SERIAL.fetch_add(1, Relaxed), 0];
    r[7] = seal(&r);
    put(game, r);
}
/// A descriptor copy `src` -> `dst` (the API's, or an inlined site's after its own 32-byte copy):
/// the record goes with it, as the console's copy copies it.
pub(crate) fn copied(dst: usize, src: usize) {
    if !on() {
        return;
    }
    put(dst, record(src));
    // The descriptor copied is the source's view: what viewcache put there goes with it.
    if let (Some(d), Some(s)) = (key(dst), key(src)) {
        let mut g = HOST.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        let from = m.get(&s).copied().unwrap_or_default();
        let e = m.entry(d).or_default();
        (e.res, e.first, e.bytes) = (from.res, from.first, from.bytes);
    }
}
/// Aliased descriptor copy `src` -> `dst` (`VICTORY_DESC_ALIAS=on`): carries the 32-byte tag
/// without touching `HOST`, because `dst` aliases `src`'s immutable COW host slot directly.
pub(crate) fn copied_tag_only(dst: usize, src: usize) {
    if !on() {
        return;
    }
    put(dst, record(src));
}
/// Copy `HOST`'s `(res, first, bytes)` metadata from a CPU-only heap handle `src_game` (or mirror
/// host slot) into a freshly materialized COW host slot `dst_hs` (used in `Shadow` mode or when
/// promoting a CPU-only heap view).
pub(crate) fn copy_host_view(dst_hs: u32, src_game: usize) {
    if !on() {
        return;
    }
    if let Some(s) = key(src_game) {
        let mut g = HOST.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        let from = m.get(&s).copied().unwrap_or_default();
        let e = m.entry(dst_hs as u64).or_default();
        (e.res, e.first, e.bytes) = (from.res, from.first, from.bytes);
    }
}
/// A shared immutable raw-twin host slot `th` was just materialized once (or recycled and
/// re-materialized): bump its generation so `LATER` / `at_card` catch any premature reuse.
pub(crate) fn shared_twin_made(th: u32) {
    if !on() {
        return;
    }
    let mut g = HOST.lock().unwrap();
    let e = g.get_or_insert_with(Default::default).entry(th as u64).or_default();
    e.gen = e.gen.wrapping_add(1);
}

/// Host slot `hs` (game slot `s`, raw twin `twin`) was just published from game handle `game`.
pub(crate) fn published(game: usize, hs: u32, twin: Option<u32>) {
    if !on() {
        return;
    }
    let r = record(game);
    let serial = if is_tag(&r) { r[6] } else { 0 };
    let mut g = HOST.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    for h in std::iter::once(hs).chain(twin) {
        let e = m.entry(h as u64).or_default();
        e.serial = serial;
        e.gen = e.gen.wrapping_add(1);
    }
}
/// gfx's own null view in host slot `hs` (a fill: the game made nothing there).
pub(crate) fn own(hs: u32) {
    if on() {
        HOST.lock().unwrap().get_or_insert_with(Default::default).entry(hs as u64).or_default().serial = 0;
    }
}
/// viewcache put a view of `bytes` from byte `first` of real resource `res` (null: a null view;
/// bytes 0: a texture, or the whole resource) at CPU handle `dest`.
pub(crate) fn host_view(dest: usize, res: usize, first: u64, bytes: u64) {
    if !on() {
        return;
    }
    let Some(v) = get() else { return };
    // The mirror's or shader-visible host heap's slots by host slot; a CPU-only heap's real
    // handle by the game's handle.
    let k = if dest >= v.mirror_cpu && (dest - v.mirror_cpu) / v.incr < host_slots() as usize {
        ((dest - v.mirror_cpu) / v.incr) as u64
    } else if dest >= v.host_cpu && (dest - v.host_cpu) / v.incr < host_slots() as usize {
        ((dest - v.host_cpu) / v.incr) as u64
    } else {
        match crate::game_handle_of(dest) {
            Some(g) => HEAP | g as u64,
            None => return,
        }
    };
    let mut g = HOST.lock().unwrap();
    let e = g.get_or_insert_with(Default::default).entry(k).or_default();
    (e.res, e.first, e.bytes) = (res, first, bytes);
}

/// The host slot behind game slot `s` as it stands (none given yet: None; nothing is given here).
fn host_now(v: &Views, s: usize) -> Option<u32> {
    v.in_ring(s).or_else(|| v.map[s].load(Acquire).checked_sub(1))
}

static LOGGED: AtomicU32 = AtomicU32::new(0);
fn line(kind: &str, label: &str, detail: String) {
    if LOGGED.fetch_add(1, Relaxed) < 64 {
        host::log!("gfx: slot truth: {kind} at present {}: {label}: {detail}", host::meter::presents());
    }
}

/// The check at a watched program's call (contract.rs): table `param` entry `i` at game handle
/// `game` on list `list`; `raw` a raw reader (it reads the slot's raw twin where there is one).
pub(crate) fn check(list: usize, key: &str, param: u8, i: u32, game: usize, raw: bool) {
    let Some(v) = get() else { return };
    let Some(s) = v.slot_of(game) else { return };
    let Some(base_hs) = host_now(v, s) else { return };
    let entries = crate::engine::slot_entries(s);
    // Under COW descriptor aliasing (`VICTORY_DESC_ALIAS=on`), a ring slot's `SLOT_TABLE[REMAP]`
    // points at an immutable COW host slot `own != base_hs` rather than `in_ring(s)`.
    let aliased = v.is_ring_slot(s) && entries.is_some_and(|(own, _)| own != base_hs);
    let hs = if aliased { entries.unwrap().0 } else { base_hs };
    CHECKED.hit();
    let label = format!("program {key} table {param} entry {i} (game slot {s}, host slot {hs}{})", if aliased { format!(" aliased from ring {base_hs}") } else { String::new() });
    let r = record(game);
    let tag = is_tag(&r).then_some(r);
    let (host, th, twin) = {
        let g = HOST.lock().unwrap();
        let host = g.as_ref().and_then(|m| m.get(&(hs as u64)).copied()).unwrap_or_default();
        let th = entries
            .and_then(|(own, tw)| (tw != own).then_some(tw))
            .or_else(|| v.twins[hs as usize].load(Acquire).checked_sub(1));
        let twin = th.and_then(|t| g.as_ref().and_then(|m| m.get(&(t as u64)).copied()));
        (host, th, twin)
    };
    // 1. The serial.
    if tag.is_none() && host.serial == 0 {
        UNTAGGED.hit();
    } else if tag.map_or(0, |t| t[6]) != host.serial {
        SERIAL_OFF.hit();
        line("the game's record is not the view its host slot was published with", &label, format!("record {r:x?}, host slot's serial {} (0: none or gfx's own null fill)", host.serial));
    }
    // 2. The home: the memory the record names now, against the view in the host slot (and its
    // raw twin for a raw reader).
    if let Some(t) = tag {
        let (va, bytes, kind) = (t[0] as u64 | (t[1] as u64) << 32, t[2] as u64, t[3] & 0xff);
        if va != 0 && kind != 2 {
            let seen = if raw && twin.is_some() { twin.unwrap() } else { host };
            let home = mem::buffer_home(va, mem::Access::Unknown);
            let ok = home.as_ref().is_some_and(|h| windows::core::Interface::as_raw(&h.resource) as usize == seen.res && seen.first <= h.offset && h.offset + bytes <= seen.first + seen.bytes);
            if !ok {
                HOME_OFF.hit();
                line("the host view is not over the memory the game's record names", &label, format!("record names {bytes} bytes at {va:#x}: home {}; the {} holds {} bytes from byte {} of {:#x}", home.as_ref().map_or("none".to_string(), |h| format!("{:#x} +{}", windows::core::Interface::as_raw(&h.resource) as usize, h.offset)), if raw && twin.is_some() { "raw twin" } else { "host slot" }, seen.bytes, seen.first, seen.res));
            }
        } else if va != 0 && kind == 2 {
            let home = mem::home_for(va, mem::Access::Read);
            if !home.as_ref().is_some_and(|h| windows::core::Interface::as_raw(&h.resource) as usize == host.res) {
                HOME_OFF.hit();
                line("the host view is not over the texture the game's record names", &label, format!("record names a texture at {va:#x}: home {}; the host slot holds {:#x}", home.as_ref().map_or("none".to_string(), |h| format!("{:#x}", windows::core::Interface::as_raw(&h.resource) as usize)), host.res));
            }
        }
    }
    // 3. The slot table the program indexes, and who owns the host slot.
    let owner = v.by_when[base_hs as usize].0.load(Relaxed);
    let own_ok = if v.is_ring_slot(s) {
        owner == s as u32 + 1 && v.was_written(base_hs) && v.was_written(hs)
    } else {
        v.map[s].load(Acquire) == hs + 1 && v.was_written(hs)
    };
    if !own_ok || entries.is_some_and(|(own, tw)| own != hs || (raw && th.is_some_and(|t| tw != t))) {
        TABLE_OFF.hit();
        line("the program indexes another host slot, or another game slot owns it", &label, format!("slot table (own, twin) {entries:?}, ring/base slot {base_hs} owner {:?}, written=({},{}) twin {th:?}", owner.checked_sub(1), v.was_written(base_hs), v.was_written(hs)));
    }
    // 4. Kept for the list's submission, and as its latest call's (5).
    {
        let mut lg = LAST.lock().unwrap();
        let entry = lg.get_or_insert_with(Default::default).entry(list).or_default();
        entry.push((hs, host.gen, label.clone()));
        if raw {
            if let (Some(t), Some(tw)) = (th, twin) {
                entry.push((t, tw.gen, format!("{label} (raw twin {t})")));
            }
        }
    }
    let mut g = LATER.lock().unwrap();
    let kept = g.get_or_insert_with(Default::default).entry(list).or_default();
    if kept.len() < KEEP {
        kept.push((hs, host.gen, label.clone()));
        if raw && kept.len() < KEEP {
            if let (Some(t), Some(tw)) = (th, twin) {
                kept.push((t, tw.gen, format!("{label} (raw twin {t})")));
            }
        }
    } else {
        NOT_KEPT.hit();
    }
}

/// A watched call's checks begin on game list `list` (contract.rs): its latest call's entries
/// start again.
pub(crate) fn call_begins(list: usize) {
    if let Some(m) = LAST.lock().unwrap().as_mut() {
        m.remove(&list);
    }
}
/// The entries of game list `list`'s latest checked call (an indirect call's pass record keeps
/// them): none when the switch is off or that call read no watched entry.
pub(crate) fn at_call(list: usize) -> Entries {
    if !on() {
        return Vec::new();
    }
    LAST.lock().unwrap().as_ref().and_then(|m| m.get(&list).cloned()).unwrap_or_default()
}
/// The stall report's last indirect call: each of its entries' host slot generation at the call
/// against now (written again after the submission, before or while the card ran it). Try-locks.
pub(crate) fn at_card(prefix: &str, entries: &[(u32, u32, String)]) {
    if entries.is_empty() {
        return;
    }
    let Ok(g) = HOST.try_lock() else {
        host::log!("{prefix}:   slot truth at the card: the lock is held");
        return;
    };
    for (hs, gen, label) in entries {
        let now = g.as_ref().and_then(|m| m.get(&(*hs as u64))).map_or(0, |e| e.gen);
        if now != *gen {
            AT_CARD_OFF.hit();
        }
        host::log!("{prefix}:   slot truth at the card: {label}: generation {gen} at the call, {now} now{}", if now != *gen { ": WRITTEN AGAIN" } else { "" });
    }
}

/// Game list `list` is submitted: its watched entries' host slots against their generation at
/// the call.
pub(crate) fn submitted(list: usize) {
    let Some(seen) = LATER.lock().unwrap().as_mut().and_then(|m| m.remove(&list)) else { return };
    let g = HOST.lock().unwrap();
    for (hs, gen, label) in seen {
        let now = g.as_ref().and_then(|m| m.get(&(hs as u64))).map_or(0, |e| e.gen);
        if now != gen {
            LATER_OFF.hit();
            line("the host slot was written again between the call and the submission", &label, format!("generation {gen} at the call, {now} at the submission"));
        }
    }
}
/// Game list `list` is reset: a recording not submitted is not judged.
pub(crate) fn reset(list: usize) {
    if let Some(m) = LATER.lock().unwrap().as_mut() {
        m.remove(&list);
    }
    call_begins(list);
}
