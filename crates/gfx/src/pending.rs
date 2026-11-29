//! Texture views the game makes at a GPU address before a texture is there (slots 70, 71).
//!
//! The console's view is the address: a texture descriptor names memory, and the program reads
//! whatever the pages there hold when it runs, so a view made before stream has the texture reads
//! it once its pages arrive. A Direct3D 12 descriptor names a resource when it is made; a null one
//! reads zeros until the slot is written again. So each such null view is kept here, with what
//! the game asked, and made again over the texture once one is at its address: checked where every
//! draw's table entries pass (engine.rs `fill_holes`), once a present per entry. Any later write of
//! the slot (a view made there, or a copy into it) replaces it; a copy carries it.
//!
//! The same holds for a view made over a texture that is later replaced at its address (stream
//! makes a texture anew when the game describes another format family or more levels there, and
//! drops the old one; run 26: 4,748). The descriptor names the old texture, which is released
//! once the lists recorded so far have run; a list recorded later that binds the slot would read
//! a released resource. So every texture view made at an address is noted by address (`made_over`),
//! and a change of the homes there (`homes_changed`, from mem) keeps it here as replaced: the next
//! draw that reads the slot makes it again over what lies there now, or null until a texture is
//! there. Copies of the slot (the view table's entries) are noted with it.
// exe: X-334, X-335, X-336

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;

/// What the game asked at slot 70 or 71: the description of what lies at the address, its
/// 40-byte view description followed by the u64 address, and which slot.
#[derive(Clone, Copy)]
pub(crate) struct Pending {
    pub res: D3D12_RESOURCE_DESC,
    pub view: [u64; 6],
    pub uav: bool,
    /// The present it was last checked at (u64::MAX: not yet).
    checked: u64,
    /// Made over a texture whose home at the address changed since: made again (over what is
    /// there, or null) at the next check whatever lies there.
    pub replaced: bool,
}

impl Pending {
    pub fn addr(&self) -> u64 {
        self.view[5]
    }
}

static KEPT: Mutex<Option<HashMap<usize, Pending>>> = Mutex::new(None);
/// Entries kept now: the draws' walk skips the lock while it is 0.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// A bit per game slot (modulo its size) set where a view was ever kept: the draws' walk, the
/// view makers and the copies take the lock only there. Never cleared, and 4M bits over the
/// view table's 1.25M slots and the CPU-only heaps' handles: a bit set for nothing costs one
/// locked lookup.
// ponytail: bits never cleared; a count per bit if the lock shows in ours ms.
const MARKS: usize = 1 << 22;
static MARK: [AtomicU64; MARKS / 64] = [const { AtomicU64::new(0) }; MARKS / 64];
fn mark(game: usize) -> (&'static AtomicU64, u64) {
    let k = (game / 32) % MARKS;
    (&MARK[k / 64], 1 << (k % 64))
}
pub(crate) static MADE_NULL: host::Counter = host::Counter::new("gfx: texture views made null at an address with no texture yet, kept to be made again (slots 70, 71)");
pub(crate) static REPLACED: host::Counter = host::Counter::new("gfx: texture views made over a texture whose home at their address changed since, kept to be made again before a draw reads them");
pub(crate) static REMADE: host::Counter = host::Counter::new("gfx: texture views made again over the texture now at their address (null until it was there)");

fn with<R>(f: impl FnOnce(&mut HashMap<usize, Pending>) -> R) -> R {
    let mut g = KEPT.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    let r = f(m);
    LIVE.store(m.len(), Relaxed);
    r
}

/// The null view just made at game handle `game` waits for a texture at its address.
pub(crate) fn keep(game: usize, res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool) {
    MADE_NULL.hit();
    let (w, b) = mark(game);
    w.fetch_or(b, Relaxed);
    with(|m| m.insert(game, Pending { res, view, uav, checked: u64::MAX, replaced: false }));
}

/// Texture views made over a texture at their address: (address -> game handles, handle ->
/// (address, what the game asked)).
#[derive(Default)]
struct Over {
    at: BTreeMap<u64, HashSet<usize>>,
    by: HashMap<usize, Pending>,
}
static OVER: Mutex<Option<Over>> = Mutex::new(None);
static OVER_LIVE: AtomicUsize = AtomicUsize::new(0);

fn over<R>(f: impl FnOnce(&mut Over) -> R) -> R {
    let mut g = OVER.lock().unwrap();
    let o = g.get_or_insert_with(Default::default);
    let r = f(o);
    OVER_LIVE.store(o.by.len(), Relaxed);
    r
}

impl Over {
    fn remove(&mut self, game: usize) {
        if let Some(p) = self.by.remove(&game) {
            if let Some(s) = self.at.get_mut(&p.addr()) {
                s.remove(&game);
                if s.is_empty() {
                    self.at.remove(&p.addr());
                }
            }
        }
    }
    fn insert(&mut self, game: usize, p: Pending) {
        self.remove(game);
        self.at.entry(p.addr()).or_default().insert(game);
        self.by.insert(game, p);
    }
}

/// The view just made at game handle `game` is over the texture at its address.
pub(crate) fn made_over(game: usize, res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool) {
    static LISTEN: std::sync::Once = std::sync::Once::new();
    LISTEN.call_once(|| mem::on_homes_changed(homes_changed));
    let (w, b) = mark(game);
    w.fetch_or(b, Relaxed);
    over(|o| o.insert(game, Pending { res, view, uav, checked: u64::MAX, replaced: false }));
}

/// mem: the homes over `[va, va+len)` changed (any thread, some holding stream's lock): the
/// texture views made at those addresses are kept to be made again.
fn homes_changed(va: usize, len: usize) {
    if OVER_LIVE.load(Relaxed) == 0 {
        return;
    }
    let (lo, hi) = (va as u64, va.saturating_add(len) as u64);
    let moved: Vec<(usize, Pending)> = over(|o| {
        let games: Vec<usize> = o.at.range(lo..hi).flat_map(|(_, s)| s.iter().copied()).collect();
        let moved: Vec<(usize, Pending)> = games.into_iter().filter_map(|g| o.by.get(&g).copied().map(|p| (g, p))).collect();
        for (g, _) in &moved {
            o.remove(*g);
        }
        moved
    });
    if moved.is_empty() {
        return;
    }
    REPLACED.add(moved.len() as u64);
    with(|m| {
        for (g, p) in moved {
            m.insert(g, Pending { checked: u64::MAX, replaced: true, ..p });
        }
    });
}

/// A fresh write at `game` (a view made there): what was kept there is gone.
pub(crate) fn forget(game: usize) {
    let (w, b) = mark(game);
    if w.load(Relaxed) & b == 0 {
        return;
    }
    if LIVE.load(Relaxed) != 0 {
        with(|m| m.remove(&game));
    }
    if OVER_LIVE.load(Relaxed) != 0 {
        over(|o| o.remove(game));
    }
}

/// A descriptor copy `src` -> `dst`: the kept view goes with it, or `dst`'s is gone.
pub(crate) fn carry(dst: usize, src: usize) {
    let marked = |g: usize| {
        let (w, b) = mark(g);
        w.load(Relaxed) & b != 0
    };
    if !(marked(src) || marked(dst)) {
        return;
    }
    if OVER_LIVE.load(Relaxed) != 0 {
        over(|o| match o.by.get(&src).copied() {
            Some(p) => {
                let (w, b) = mark(dst);
                w.fetch_or(b, Relaxed);
                o.insert(dst, p)
            }
            None => o.remove(dst),
        });
    }
    if LIVE.load(Relaxed) != 0 {
        with(|m| match m.get(&src).copied() {
            Some(p) => {
                let (w, b) = mark(dst);
                w.fetch_or(b, Relaxed);
                m.insert(dst, p)
            }
            None => m.remove(&dst),
        });
    }
}

/// The view kept at `game`, if it was not checked at present `now` (marked checked).
pub(crate) fn due(game: usize, now: u64) -> Option<Pending> {
    let (w, b) = mark(game);
    if LIVE.load(Relaxed) == 0 || w.load(Relaxed) & b == 0 {
        return None;
    }
    with(|m| {
        let p = m.get_mut(&game)?;
        (p.checked != now).then(|| {
            p.checked = now;
            *p
        })
    })
}

/// Whether a view at `game` is noted as made over the texture at its address.
#[cfg(test)]
pub(crate) fn noted(game: usize) -> bool {
    OVER_LIVE.load(Relaxed) != 0 && over(|o| o.by.contains_key(&game))
}

/// Whether a view is kept at `game`.
#[cfg(test)]
pub(crate) fn kept(game: usize) -> bool {
    LIVE.load(Relaxed) != 0 && with(|m| m.contains_key(&game))
}
