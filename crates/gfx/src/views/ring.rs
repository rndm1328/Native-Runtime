//! (lane I2) The host view ring's chunks, given to the game's ring chunks as they are used and
//! given back by the game's own rule; as many as the host heap has room for.
//!
//! exe: X-249, X-251, X-256, X-715
//! The game's ring has more chunks (216 of 4,096 slots, read from the game: views.rs `ring_chunk`;
//! 108 of 8,192 was an inference, F32) than the host heap holds beside the game's other slots
//! (run 14: 122,968 persistent slots and about 69,000 live twins beside gfx's own 65,536, so the
//! whole ring cannot fit). The game takes its
//! chunks from a free list (X-249), not in ring order, so any two can be live at once; a fixed fold
//! (game chunk k on host chunk k mod a divisor) put two live chunks' views in one host chunk (runs 8-10).
//! Here a game chunk gets a host chunk at its first use (write or bind) and keeps it until the game
//! retires it (the three retirement sites, hook `gfx_chunk_retired`) and the record's token has
//! completed on its queue's fence: the test the game's pop makes before taking the chunk again
//! (X-249, X-256). A token of -1 (no submission used it) frees it at once. A record taken again
//! before its token was seen complete is live again: it keeps its host chunk. No time limit: a
//! take with no host chunk free waits only while a retired chunk's token has been handed to a
//! queue (it will complete); with none coming, more game chunks are live than host chunks: a stop
//! with the counts.
//!
//! Size: no fixed count (run 15: a world frame held 54 at once, in 8,192-slot chunks and wanted more). Host chunks sit at
//! the top of the host heap, chunk h at slots [top - (h + 1) x chunk, top - h x chunk) (chunk: the game's, read); the
//! persistent slots, twins and gfx's own views grow from the bottom. A chunk is added when every
//! one in use is live and the bottom's high-water mark is below the new boundary (`Tokens::room`,
//! asked after the new count is published; the bottom checks the count after its own take, so the
//! two never cross); free chunks at the top go back to the bottom as they come free. At most the
//! game's own chunk count.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::Mutex;

static GIVEN: host::Counter = host::Counter::new("gfx: host ring chunks given to a game ring chunk at its first use");
static FREED: host::Counter = host::Counter::new("gfx: host ring chunks given back at their game chunk's retirement token (completed on its queue's fence)");
static FREED_UNUSED: host::Counter = host::Counter::new("gfx: host ring chunks given back at once (retired with no submission's token: -1)");
pub(super) static RETIRED: host::Counter = host::Counter::new("gfx: game ring chunk retirements seen (gfx_chunk_retired)");
static RETAKEN: host::Counter = host::Counter::new("gfx: retired game ring chunks taken again by the game before their token was seen complete (they keep their host chunk)");
static WAITED: host::Counter = host::Counter::new("gfx: host ring chunk takes that waited for a retired chunk's token (no host chunk free)");
static STRAYS: host::Counter = host::Counter::new("gfx: host ring chunks given to a game chunk the game has not taken again since its host chunk came back (a look-up of a dead chunk: given back at the next sweep)");
static GROWN: host::Counter = host::Counter::new("gfx: host ring grown by a chunk (every chunk in it live, room above the bottom's slots)");
static SHRUNK: host::Counter = host::Counter::new("gfx: host ring shrunk by a chunk (a free chunk at its top back to the bottom's slots)");
pub(super) static LOST_BOUND: host::Counter = host::Counter::new("gfx: tables bound in a game ring chunk whose host chunk was given back since its views were written (they read another chunk's views)");

/// What the game's records and fences say (the game's memory and its fences in a run; a model in
/// the tests).
pub(crate) trait Tokens {
    /// Whether token `t` (queue byte << 56 | 56-bit value) has completed on its queue's fence.
    fn done(&self, t: u64) -> bool;
    /// Whether token `t`'s value has been handed to its queue (so it will complete).
    fn coming(&self, t: u64) -> bool;
    /// Record `rec`'s count of takes now (None: not readable).
    fn takes(&self, rec: usize) -> Option<u32>;
    /// Whether `chunks` host chunks fit above the bottom's slots (asked after the count is set).
    fn room(&self, chunks: usize) -> bool;
}

/// A retired game chunk whose token has not been seen complete.
struct Pending {
    g: usize,
    rec: usize,
    takes: u32,
    token: u64,
}

/// The host chunks of a folded ring: `game` game chunks on `host` host chunks.
pub(crate) struct Chunks {
    /// Per game chunk: its host chunk + 1 (0: none).
    of_game: Box<[AtomicU32]>,
    /// Per game chunk: its host chunk was given back since it was last written.
    lost: Box<[AtomicBool]>,
    /// Per host chunk (as many as may ever be): its game chunk + 1 (0: free).
    owner: Box<[AtomicU32]>,
    /// The host chunks the ring has now (the bottom's slots end below them).
    count: AtomicUsize,
    live: AtomicUsize,
    peak: AtomicUsize,
    take: Mutex<Vec<Pending>>,
    /// Per game chunk: the record, takes and token it was last given back at (a give with the
    /// takes unchanged is a stray: the game has not taken the chunk again).
    back: Mutex<std::collections::HashMap<usize, (usize, u32, u64)>>,
}

impl Chunks {
    /// A ring of `game` game chunks on at most `host` host chunks, none taken yet.
    pub(crate) fn new(game: usize, host: usize) -> Self {
        Chunks {
            count: AtomicUsize::new(0),
            of_game: (0..game).map(|_| AtomicU32::new(0)).collect(),
            lost: (0..game).map(|_| AtomicBool::new(false)).collect(),
            owner: (0..host).map(|_| AtomicU32::new(0)).collect(),
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            take: Mutex::new(Vec::new()),
            back: Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// The game chunks this ring has.
    pub(crate) fn game_chunks(&self) -> usize {
        self.of_game.len()
    }

    /// The host chunks the ring has now.
    pub(crate) fn count(&self) -> usize {
        self.count.load(SeqCst)
    }

    /// A free host chunk: the lowest free one, else one more if the heap has room.
    fn free(&self, t: &dyn Tokens) -> Option<usize> {
        let c = self.count.load(SeqCst);
        if let Some(h) = (0..c).find(|&h| self.owner[h].load(Acquire) == 0) {
            return Some(h);
        }
        if c == self.owner.len() {
            return None;
        }
        self.count.store(c + 1, SeqCst);
        if !t.room(c + 1) {
            self.count.store(c, SeqCst);
            return None;
        }
        GROWN.hit();
        Some(c)
    }

    /// Free host chunks at the top go back to the bottom.
    fn shrink(&self) {
        let mut c = self.count.load(SeqCst);
        while c > 0 && self.owner[c - 1].load(Acquire) == 0 {
            c -= 1;
            SHRUNK.hit();
        }
        self.count.store(c, SeqCst);
    }

    /// The host chunk of game chunk `g`, given now if it has none (`given(g, h)` runs under the
    /// take lock before anyone else can use it: the slot table's entries).
    pub(crate) fn host_of(&self, g: usize, t: &dyn Tokens, given: &dyn Fn(usize, usize)) -> usize {
        if let Some(h) = self.of_game[g].load(Acquire).checked_sub(1) {
            return h as usize;
        }
        let mut pending = self.take.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = self.of_game[g].load(Acquire).checked_sub(1) {
            return h as usize;
        }
        let mut waited = false;
        let h = loop {
            if let Some(h) = self.free(t) {
                break h;
            }
            if self.sweep(&mut pending, t) > 0 {
                continue;
            }
            if pending.iter().any(|p| t.coming(p.token)) {
                if !waited {
                    waited = true;
                    WAITED.hit();
                }
                drop(pending);
                std::thread::sleep(std::time::Duration::from_micros(500));
                pending = self.take.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(h) = self.of_game[g].load(Acquire).checked_sub(1) {
                    return h as usize;
                }
                continue;
            }
            // Every host chunk holds a live game chunk, or one retired with a token not yet
            // handed to a queue: more live than fit (the game takes all but about two of its chunks at most, X-249).
            host::log!("gfx: no host ring chunk for game chunk {g}: {} of {} host chunks live (at most {} by the heap's size; the bottom's slots stop it growing further), {} retired not complete ({} coming), {} strays given so far", self.live.load(Relaxed), self.count(), self.owner.len(), pending.len(), pending.iter().filter(|p| t.coming(p.token)).count(), STRAYS.get());
            host::stop!("gfx: more live game ring chunks than host ring chunks (counts in the log line before)");
        };
        GIVEN.hit();
        self.owner[h].store(g as u32 + 1, Release);
        let live = self.live.fetch_add(1, Relaxed) + 1;
        if live > self.peak.fetch_max(live, Relaxed) {
            host::log!("gfx: host ring chunks live: a new peak of {live} ({} in the ring, at most {})", self.count(), self.owner.len());
        }
        given(g, h);
        self.of_game[g].store(h as u32 + 1, Release);
        // A give to a chunk the game has not taken again since its host chunk came back: a look-up
        // of a dead chunk. It goes back at the next sweep (its old token has completed).
        if let Some(&(rec, takes, token)) = self.back.lock().unwrap_or_else(|e| e.into_inner()).get(&g) {
            if t.takes(rec) == Some(takes) {
                STRAYS.hit();
                pending.push(Pending { g, rec, takes, token });
            }
        }
        h
    }

    /// Give back the host chunks of retired game chunks whose token has completed (one taken
    /// again stays). The number given back.
    fn sweep(&self, pending: &mut Vec<Pending>, t: &dyn Tokens) -> usize {
        let mut n = 0;
        pending.retain(|p| {
            if t.takes(p.rec) != Some(p.takes) {
                RETAKEN.hit();
                return false;
            }
            if !t.done(p.token) {
                return true;
            }
            if self.give_back(p, t) {
                FREED.hit();
                n += 1;
            }
            false
        });
        if n > 0 {
            self.shrink();
        }
        n
    }

    /// Give back game chunk `p.g`'s host chunk, unless the game took the record again meanwhile.
    fn give_back(&self, p: &Pending, t: &dyn Tokens) -> bool {
        let Some(h) = self.of_game[p.g].load(Acquire).checked_sub(1) else { return false };
        self.of_game[p.g].store(0, Release);
        if t.takes(p.rec) != Some(p.takes) {
            // Taken between the checks: live again, its host chunk kept.
            self.of_game[p.g].store(h + 1, Release);
            RETAKEN.hit();
            return false;
        }
        self.lost[p.g].store(true, Relaxed);
        self.owner[h as usize].store(0, Release);
        self.live.fetch_sub(1, Relaxed);
        self.back.lock().unwrap_or_else(|e| e.into_inner()).insert(p.g, (p.rec, p.takes, p.token));
        true
    }

    /// The game retired these chunks: (game chunk, record, its takes, its token).
    pub(crate) fn retired(&self, chunks: &[(usize, usize, u32, u64)], t: &dyn Tokens) {
        let mut pending = self.take.lock().unwrap_or_else(|e| e.into_inner());
        for &(g, rec, takes, token) in chunks {
            RETIRED.hit();
            pending.retain(|p| p.g != g);
            let p = Pending { g, rec, takes, token };
            if token == u64::MAX {
                if self.give_back(&p, t) {
                    FREED_UNUSED.hit();
                }
            } else {
                pending.push(p);
            }
        }
        self.sweep(&mut pending, t);
        self.shrink();
    }

    /// Game chunk `g` written: its views are its own again.
    pub(crate) fn written(&self, g: usize) {
        if self.lost[g].load(Relaxed) {
            self.lost[g].store(false, Relaxed);
        }
    }

    /// Whether game chunk `g`'s host chunk was given back since it was written.
    pub(crate) fn lost(&self, g: usize) -> bool {
        self.lost[g].load(Relaxed)
    }

    #[cfg(test)]
    fn mapped(&self, g: usize) -> Option<usize> {
        self.of_game[g].load(Relaxed).checked_sub(1).map(|h| h as usize)
    }
}

/// Whether `completed` has reached token `t`'s value: a 56-bit wrapped compare (X-256).
pub(crate) fn reached(completed: u64, t: u64) -> bool {
    completed.wrapping_sub(t & ((1 << 56) - 1)) & (1 << 55) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A queue's fence: completed and handed-over values; records' take counts.
    #[derive(Default)]
    struct Model {
        completed: Cell<u64>,
        handed: Cell<u64>,
        takes: std::cell::RefCell<std::collections::HashMap<usize, u32>>,
        /// Each `coming` check completes one more value (the card moving on while a take waits).
        moves: Cell<bool>,
        /// Host chunks the bottom leaves room for (0: no limit).
        room: Cell<usize>,
    }
    impl Tokens for Model {
        fn done(&self, t: u64) -> bool {
            reached(self.completed.get(), t)
        }
        fn coming(&self, t: u64) -> bool {
            if self.moves.get() {
                self.completed.set(self.completed.get() + 1);
            }
            reached(self.handed.get(), t)
        }
        fn takes(&self, rec: usize) -> Option<u32> {
            Some(*self.takes.borrow().get(&rec).unwrap_or(&1))
        }
        fn room(&self, chunks: usize) -> bool {
            self.room.get() == 0 || chunks <= self.room.get()
        }
    }

    /// The ring grows by a chunk only when every chunk in it is live and the bottom leaves room,
    /// and gives free chunks at its top back.
    #[test]
    fn the_ring_grows_by_room_and_shrinks_from_the_top() {
        let (c, m) = (Chunks::new(8, 6), Model::default());
        m.room.set(3);
        assert_eq!(c.count(), 0, "no chunk before the first use");
        let a = c.host_of(0, &m, &|_, _| {});
        let b = c.host_of(1, &m, &|_, _| {});
        let d = c.host_of(2, &m, &|_, _| {});
        assert_eq!((a, b, d, c.count()), (0, 1, 2, 3), "grown one at a time");
        // No room for a fourth: with a retired chunk's token coming, the take waits for it.
        c.retired(&[(1, 101, 1, 4)], &m);
        m.handed.set(4);
        m.moves.set(true);
        assert_eq!(c.host_of(3, &m, &|_, _| {}), b, "game chunk 1's, never a fourth over the bottom's slots");
        assert_eq!(c.count(), 3);
        // The top chunk comes free: the ring shrinks; the bottom may take its slots.
        m.moves.set(false);
        c.retired(&[(2, 102, 1, u64::MAX)], &m);
        assert_eq!(c.count(), 2, "a free chunk at the top goes back");
        // A free chunk below a live one stays in the ring.
        c.retired(&[(0, 100, 1, u64::MAX)], &m);
        assert_eq!(c.count(), 2, "chunk 1 (game chunk 3) is live above it");
        assert_eq!(c.host_of(4, &m, &|_, _| {}), 0, "the lowest free chunk first");
    }

    /// Two game chunks the fold put on one host chunk get two, while both are live.
    #[test]
    fn live_game_chunks_never_share_a_host_chunk() {
        let (c, m) = (Chunks::new(8, 4), Model::default());
        let (a, b) = (c.host_of(1, &m, &|_, _| {}), c.host_of(5, &m, &|_, _| {}));
        assert_ne!(a, b, "game chunks 1 and 5 (1 mod 4 both)");
        assert_eq!(c.host_of(1, &m, &|_, _| {}), a, "a game chunk keeps its host chunk");
        let given = Cell::new(None);
        let d = c.host_of(2, &m, &|g, h| given.set(Some((g, h))));
        assert_eq!(given.get(), Some((2, d)), "the slot table's entries written for the new owner");
    }

    /// Retired with -1: given back at once. Retired with a token: given back once it completed.
    #[test]
    fn a_host_chunk_comes_back_at_its_retirement_token() {
        let (c, m) = (Chunks::new(8, 2), Model::default());
        let a = c.host_of(0, &m, &|_, _| {});
        let b = c.host_of(1, &m, &|_, _| {});
        c.retired(&[(0, 100, 1, u64::MAX)], &m);
        assert_eq!(c.mapped(0), None, "no submission used it: back at once");
        assert!(c.lost(0));
        assert_eq!(c.host_of(2, &m, &|_, _| {}), a);
        // Queue 1's token 7: not back until its fence reaches 7.
        let t = 1 << 56 | 7;
        m.completed.set(6);
        c.retired(&[(1, 101, 1, t)], &m);
        assert_eq!(c.mapped(1), Some(b), "the token has not completed");
        m.completed.set(7);
        m.handed.set(7);
        assert_eq!(c.host_of(3, &m, &|_, _| {}), b, "back at 7, and given to the next taker");
        assert!(c.lost(1));
        c.written(1);
        assert!(!c.lost(1), "written again: its views are its own");
    }

    /// A look-up of a chunk the game has not taken again since its host chunk came back gives one
    /// (a stray); the next sweep takes it back. Taken again by the game, it is the game's.
    #[test]
    fn a_stray_give_goes_back_at_the_next_sweep() {
        let (c, m) = (Chunks::new(8, 2), Model::default());
        c.host_of(0, &m, &|_, _| {});
        c.retired(&[(0, 100, 1, u64::MAX)], &m);
        assert_eq!(c.mapped(0), None);
        c.host_of(0, &m, &|_, _| {});
        c.retired(&[], &m);
        assert_eq!(c.mapped(0), None, "a stray: back at the sweep");
        m.takes.borrow_mut().insert(100, 2);
        let h = c.host_of(0, &m, &|_, _| {});
        c.retired(&[], &m);
        assert_eq!(c.mapped(0), Some(h), "taken again by the game: kept");
    }

    /// A record the game takes again before its token was seen complete keeps its host chunk.
    #[test]
    fn a_chunk_taken_again_keeps_its_host_chunk() {
        let (c, m) = (Chunks::new(8, 2), Model::default());
        let a = c.host_of(0, &m, &|_, _| {});
        c.retired(&[(0, 100, 1, 9)], &m);
        m.takes.borrow_mut().insert(100, 2);
        m.completed.set(9);
        c.retired(&[], &m);
        assert_eq!(c.mapped(0), Some(a), "live again: kept");
    }

    /// With no host chunk free, a take waits for a retired chunk's token that a queue has (the
    /// card completes it), then takes that chunk; never a time limit.
    #[test]
    fn a_take_waits_for_a_coming_token() {
        let (c, m) = (Chunks::new(8, 2), Model::default());
        let _ = c.host_of(0, &m, &|_, _| {});
        let b = c.host_of(1, &m, &|_, _| {});
        c.retired(&[(1, 101, 1, 5)], &m);
        m.handed.set(5);
        m.moves.set(true);
        assert_eq!(c.host_of(2, &m, &|_, _| {}), b, "game chunk 1's host chunk, once 5 completed");
        assert!(m.completed.get() >= 5);
        // (With no token coming and every chunk live, the take is a stop with the counts; a stop
        // ends a test, so that path is not run here.)
    }

    /// (F32) The game's 216 chunks: an odd chunk and the even one beside it (one 256 KiB host chunk
    /// under the old size) each hold a host chunk of their own, and each comes back only at its
    /// OWN token; 216 game chunks on the host's room never share one.
    #[test]
    fn an_odd_chunk_comes_back_only_at_its_own_token() {
        let (c, m) = (Chunks::new(216, 181), Model::default());
        let (even, odd) = (c.host_of(40, &m, &|_, _| {}), c.host_of(41, &m, &|_, _| {}));
        assert_ne!(even, odd, "game chunks 40 and 41 (one host chunk of 8,192 slots before)");
        let (te, to) = (1 << 56 | 9, 2 << 56 | 7);
        c.retired(&[(40, 140, 1, te), (41, 141, 1, to)], &m);
        // The odd one's token (7) completes first; the even one's (9) not yet: only the odd comes back.
        m.completed.set(7);
        c.retired(&[], &m);
        assert_eq!((c.mapped(40), c.mapped(41)), (Some(even), None), "41 back at its own 7; 40 waits for its 9");
        m.completed.set(8);
        c.retired(&[], &m);
        assert_eq!(c.mapped(40), Some(even), "not by the other's token or any before its own");
        m.completed.set(9);
        c.retired(&[], &m);
        assert_eq!(c.mapped(40), None, "40 back at 9");
        // Every game chunk live at once up to the host's room: all distinct.
        let (c, m) = (Chunks::new(216, 181), Model::default());
        let hs: std::collections::HashSet<usize> = (0..181).map(|g| c.host_of(g, &m, &|_, _| {})).collect();
        assert_eq!(hs.len(), 181, "181 live game chunks on 181 host chunks, none shared");
    }

    /// Tokens compare in 56 bits, wrapped (X-256).
    #[test]
    fn tokens_compare_in_56_bits() {
        assert!(reached((1 << 56) - 1, 2 << 56 | ((1 << 56) - 2)));
        assert!(!reached((1 << 56) - 1, 2 << 56 | 1), "1 after the wrap is not reached at 2^56 - 1");
        assert!(reached(1, 3 << 56 | ((1 << 56) - 1)), "2^56 - 1 is reached at 1 after the wrap");
    }
}
