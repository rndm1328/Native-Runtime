//! (lane I2) The host view ring's chunks, given to the game's ring chunks as they are used.
//!
//! exe: X-249, X-251, X-715
//! The game's ring has more chunks (108 of 8,192 slots) than the host heap holds beside the
//! game's other slots (54 on the 3080's 1,000,000). The game takes its chunks from a free list
//! (X-249: one marked free or whose fence has completed), not in ring order, so any two of its
//! chunks can be live at once: a fixed fold (game chunk k on host chunk k mod 54) put two live
//! chunks' views in one host chunk (runs 8-10: a pair live at every stop, 7,157 owner changes in
//! run 10). Here a game chunk gets a host chunk at its first use and keeps it. A host chunk goes
//! to another game chunk only once no list that bound it is left recording or on the card (each
//! bind holds it until the list's submission completes or the list is reset), the least recently
//! used first. With every host chunk held, the taker waits for the card, then (named stop) takes
//! the old fold's chunk.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

static GIVEN: host::Counter = host::Counter::new("gfx: host ring chunks given to a game ring chunk at its first use");
static TAKEN_BACK: host::Counter = host::Counter::new("gfx: host ring chunks taken from a game chunk no list in flight bound (least recently used)");
static WAITED: host::Counter = host::Counter::new("gfx: host ring chunk takes that waited for the card (every host chunk held by a list in flight)");
pub(super) static LOST_BOUND: host::Counter = host::Counter::new("gfx: tables bound in a game ring chunk whose host chunk was taken since its views were written (they read another chunk's views)");

/// The host chunks of a folded ring: `game` game chunks on `host` host chunks.
pub(crate) struct Chunks {
    /// Per game chunk: its host chunk + 1 (0: none).
    of_game: Box<[AtomicU32]>,
    /// Per game chunk: its host chunk was taken since it was last written.
    lost: Box<[AtomicBool]>,
    /// Per host chunk: its game chunk + 1 (0: none yet).
    owner: Box<[AtomicU32]>,
    /// Per host chunk: binds of it held by lists the card has not finished (recording, or
    /// submitted and not completed).
    busy: Box<[AtomicU32]>,
    /// Per host chunk: the list that last took a hold on it (one hold a recording).
    last_list: Box<[AtomicUsize]>,
    /// Per host chunk: `clock` at its last use (least recently used is taken first).
    used: Box<[AtomicU64]>,
    /// Per host chunk: the present at its last use.
    at: Box<[AtomicU64]>,
    clock: AtomicU64,
    take: Mutex<()>,
}

/// What a take may do while every host chunk is held: let the card's finished work go (holds
/// dropped), and how long to wait in all before taking the fold's chunk.
pub(crate) struct Wait<'a> {
    pub(crate) drain: &'a dyn Fn(),
    pub(crate) limit: std::time::Duration,
}

impl Chunks {
    pub(crate) fn new(game: usize, host: usize) -> Self {
        let v32 = |n: usize| (0..n).map(|_| AtomicU32::new(0)).collect();
        let v64 = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect();
        Chunks {
            of_game: v32(game),
            lost: (0..game).map(|_| AtomicBool::new(false)).collect(),
            owner: v32(host),
            busy: v32(host),
            last_list: (0..host).map(|_| AtomicUsize::new(0)).collect(),
            used: v64(host),
            at: v64(host),
            clock: AtomicU64::new(1),
            take: Mutex::new(()),
        }
    }

    fn touch(&self, h: usize, present: u64) {
        let c = self.clock.load(Relaxed);
        if self.used[h].load(Relaxed) != c {
            self.used[h].store(c, Relaxed);
        }
        if self.at[h].load(Relaxed) != present {
            self.at[h].store(present, Relaxed);
        }
    }

    /// The host chunk of game chunk `g`, given now if it has none (`given(g, h)` runs under the
    /// take lock before anyone else can use it: the slot table's entries).
    pub(crate) fn host_of(&self, g: usize, present: u64, wait: &Wait, given: &dyn Fn(usize, usize)) -> usize {
        if let Some(h) = self.of_game[g].load(Acquire).checked_sub(1) {
            self.touch(h as usize, present);
            return h as usize;
        }
        let _t = self.take.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = self.of_game[g].load(Acquire).checked_sub(1) {
            return h as usize;
        }
        let start = std::time::Instant::now();
        let mut waited = false;
        let h = loop {
            if let Some(h) = self.free() {
                break h;
            }
            if start.elapsed() >= wait.limit {
                let h = g % self.owner.len();
                break host::stop!("gfx: every host ring chunk held by lists in flight past the wait (the fold's chunk taken: a list in flight may read new views)", h);
            }
            if !waited {
                waited = true;
                WAITED.hit();
            }
            (wait.drain)();
            std::thread::sleep(std::time::Duration::from_micros(500));
        };
        if let Some(old) = self.owner[h].load(Acquire).checked_sub(1) {
            self.of_game[old as usize].store(0, Release);
            self.lost[old as usize].store(true, Relaxed);
            TAKEN_BACK.hit();
            if present.saturating_sub(self.at[h].load(Relaxed)) < 2 {
                super::RING_REUSED_SOON.hit();
            }
        }
        GIVEN.hit();
        // (`lost[g]` stays as it is: only a write makes the chunk's views its own again.)
        self.owner[h].store(g as u32 + 1, Release);
        self.clock.fetch_add(1, Relaxed);
        self.touch(h, present);
        given(g, h);
        self.of_game[g].store(h as u32 + 1, Release);
        h
    }

    /// A host chunk no list holds: one never given first, else the least recently used.
    fn free(&self) -> Option<usize> {
        if let Some(h) = (0..self.owner.len()).find(|&h| self.owner[h].load(Acquire) == 0) {
            return Some(h);
        }
        (0..self.owner.len()).filter(|&h| self.busy[h].load(Acquire) == 0).min_by_key(|&h| self.used[h].load(Relaxed))
    }

    /// Game chunk `g` written: its views are its own again.
    pub(crate) fn written(&self, g: usize) {
        if self.lost[g].load(Relaxed) {
            self.lost[g].store(false, Relaxed);
        }
    }

    /// Whether host chunk `h` is game chunk `g`'s.
    pub(crate) fn owns(&self, h: usize, g: usize) -> bool {
        self.owner[h].load(Acquire) == g as u32 + 1
    }

    /// Whether game chunk `g`'s host chunk was taken since it was written.
    pub(crate) fn lost(&self, g: usize) -> bool {
        self.lost[g].load(Relaxed)
    }

    /// A bind of host chunk `h` by `list`: true when the list takes a hold (the caller arranges
    /// `done(h, list)` at the list's completion or reset).
    pub(crate) fn bound(&self, h: usize, list: usize) -> bool {
        if self.last_list[h].swap(list, AcqRel) == list {
            return false;
        }
        self.busy[h].fetch_add(1, AcqRel);
        true
    }

    /// A hold of `list` on host chunk `h` let go (its submission completed, or it was reset).
    pub(crate) fn done(&self, h: usize, list: usize) {
        self.busy[h].fetch_sub(1, AcqRel);
        let _ = self.last_list[h].compare_exchange(list, 0, AcqRel, Relaxed);
    }

    /// `list` reset: its next recording takes holds anew (its last one's go with its submission).
    pub(crate) fn list_reset(&self, list: usize) {
        for l in self.last_list.iter() {
            let _ = l.compare_exchange(list, 0, AcqRel, Relaxed);
        }
    }

    #[cfg(test)]
    fn busy(&self, h: usize) -> u32 {
        self.busy[h].load(Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const NOW: Wait = Wait { drain: &|| {}, limit: Duration::ZERO };

    /// Two game chunks the fold put on one host chunk get two, while both are live.
    #[test]
    fn live_game_chunks_never_share_a_host_chunk() {
        let c = Chunks::new(8, 4);
        let (a, b) = (c.host_of(1, 0, &NOW, &|_, _| {}), c.host_of(5, 0, &NOW, &|_, _| {}));
        assert_ne!(a, b, "game chunks 1 and 5 (1 mod 4 both)");
        assert_eq!(c.host_of(1, 0, &NOW, &|_, _| {}), a, "a game chunk keeps its host chunk");
    }

    /// A held host chunk is not taken; the least recently used free one is; a taken chunk's game
    /// chunk is lost until written again.
    #[test]
    fn a_host_chunk_is_taken_only_once_no_list_holds_it() {
        let c = Chunks::new(8, 2);
        let a = c.host_of(0, 0, &NOW, &|_, _| {});
        let b = c.host_of(1, 0, &NOW, &|_, _| {});
        assert!(c.bound(a, 100), "list 100 holds game chunk 0's host chunk");
        assert!(!c.bound(a, 100), "one hold a recording");
        let given = std::cell::Cell::new(None);
        assert_eq!(c.host_of(2, 1, &NOW, &|g, h| given.set(Some((g, h)))), b, "the free one, not the held one");
        assert_eq!(given.get(), Some((2, b)), "the slot table's entries written for the new owner");
        assert!(c.lost(1) && !c.lost(0));
        // A bind of the lost chunk gives it a host chunk again, and it stays lost (its views went
        // with the old one) until written.
        assert!(c.bound(a, 100) == false && c.host_of(1, 1, &NOW, &|_, _| {}) != usize::MAX);
        assert!(c.lost(1), "still lost after a bind gave it a chunk");
        c.written(1);
        assert!(!c.lost(1));
        // The hold goes with the list's completion: the chunk can be taken again.
        c.done(a, 100);
        assert_eq!(c.busy(a), 0);
        assert!(c.bound(a, 100), "after the hold went, a new recording holds again");
    }

    /// A reset list holds again at its next bind, even though its last recording's hold is still
    /// with its submission.
    #[test]
    fn a_reset_list_holds_again() {
        let c = Chunks::new(4, 2);
        let a = c.host_of(0, 0, &NOW, &|_, _| {});
        assert!(c.bound(a, 7));
        c.list_reset(7);
        assert!(c.bound(a, 7), "the new recording's hold");
        assert_eq!(c.busy(a), 2);
        c.done(a, 7);
        c.done(a, 7);
        assert_eq!(c.busy(a), 0);
    }

    /// With every host chunk held, a take waits while the card finishes (the drain lets holds go),
    /// then takes the chunk let go.
    #[test]
    fn a_take_waits_for_the_card_when_every_chunk_is_held() {
        let c = Chunks::new(4, 2);
        let a = c.host_of(0, 0, &NOW, &|_, _| {});
        let b = c.host_of(1, 0, &NOW, &|_, _| {});
        assert!(c.bound(a, 1) && c.bound(b, 2));
        let drains = std::cell::Cell::new(0);
        let drain = || {
            drains.set(drains.get() + 1);
            if drains.get() == 3 {
                c.done(b, 2);
            }
        };
        let w = Wait { drain: &drain, limit: Duration::from_secs(5) };
        assert_eq!(c.host_of(2, 0, &w, &|_, _| {}), b, "the chunk the card let go");
        assert_eq!(drains.get(), 3);
        // (Past the limit with every chunk held: the fold's chunk under a named stop, never a hang;
        // a stop ends a test, so that path is not run here.)
    }
}
