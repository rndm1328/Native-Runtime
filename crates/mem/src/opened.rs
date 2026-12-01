//! Which pages of the PC memory opened as heaps the card is given. Counts only.
//!
//! PC memory opened as a Direct3D 12 heap is held in RAM by the open, every page of it, until the
//! heap is let go: no working-set trim returns any of it (hardware probe
//! `bufdetect::tests::card_opened_section_view_trim_physical_memory`). What the open costs is
//! therefore the heap's whole size, and what could be saved is the part of it the card never uses.
//! Each opened heap keeps one bit per 64 KiB page for every way the card is given its bytes
//! (`homes`' slow form):
//! - `sized`: uses that say their size (vertex and index buffers, views written, copies);
//! - `starts`: the first page of uses that give none (root views: they reach to the home's end);
//! - `asked`: lookups that state no use (`Access::Unknown`: a resource made over the memory, a check);
//! - `recent`: the first two since the last report.
//!
//! A use whose pages are already set only reads two words: nothing is written per use.
//!
//! The report (on the space census's turn, `VICTORY_MEM_SPACE`) sets them against the pages that
//! are resident at the game's own address, per heap and in all, and says what the card's pages
//! would come to if the memory were opened in pieces of 1, 16 or 64 MiB instead of whole.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::homes::Access;
use crate::pages::PAGE;

/// One opened heap's bits.
pub(crate) struct Used {
    pages: usize,
    sized: Box<[AtomicU64]>,
    starts: Box<[AtomicU64]>,
    asked: Box<[AtomicU64]>,
    recent: Box<[AtomicU64]>,
}

/// A copy of one heap's bits.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Snap {
    pub pages: usize,
    pub sized: Vec<u64>,
    pub starts: Vec<u64>,
    pub asked: Vec<u64>,
    pub recent: Vec<u64>,
    /// For slab-opened regions: bitset of 64 KiB pages whose slab heap is actually opened (`None`
    /// when the whole region/section was opened as a single heap).
    pub opened: Option<Vec<u64>>,
}

/// Pages `first..=last` set in `words`; a word that already holds them is only read.
#[inline]
fn set(words: &[AtomicU64], first: usize, last: usize) {
    let (w0, w1) = (first / 64, last / 64);
    for w in w0..=w1 {
        let lo = if w == w0 { first % 64 } else { 0 };
        let hi = if w == w1 { last % 64 } else { 63 };
        let mask = (u64::MAX >> (63 - hi)) & (u64::MAX << lo);
        if words[w].load(Relaxed) & mask != mask {
            words[w].fetch_or(mask, Relaxed);
        }
    }
}

impl Used {
    pub(crate) fn new(size: u64) -> Used {
        let pages = (size as usize).div_ceil(PAGE);
        let words = || (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect::<Box<[AtomicU64]>>();
        Used { pages, sized: words(), starts: words(), asked: words(), recent: words() }
    }

    /// The card is given `bytes` from heap offset `off` for `access` (`bytes` 0: no size given).
    #[inline]
    pub(crate) fn mark(&self, off: u64, bytes: u64, access: Access) {
        let first = (off / PAGE as u64) as usize;
        if first >= self.pages {
            return;
        }
        let last = if bytes == 0 { first } else { (((off + bytes - 1) / PAGE as u64) as usize).min(self.pages - 1) };
        if access == Access::Unknown {
            set(&self.asked, first, last);
            return;
        }
        if bytes == 0 {
            set(&self.starts, first, first);
        } else {
            set(&self.sized, first, last);
        }
        set(&self.recent, first, last);
    }

    /// The bits now; `take_recent` clears `recent` (the report's interval starts again).
    pub(crate) fn snap(&self, take_recent: bool) -> Snap {
        let copy = |w: &[AtomicU64]| w.iter().map(|x| x.load(Relaxed)).collect::<Vec<u64>>();
        let recent = if take_recent { self.recent.iter().map(|x| x.swap(0, Relaxed)).collect() } else { copy(&self.recent) };
        Snap { pages: self.pages, sized: copy(&self.sized), starts: copy(&self.starts), asked: copy(&self.asked), recent, opened: None }
    }
}

/// What the report keeps of one heap, in 64 KiB pages.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Tally {
    /// Pages actually opened as Direct3D 12 heaps (all pages when whole-opened; opened slabs only when slabbed).
    pub pages: usize,
    /// Total pages of the underlying region or section (`>= pages`).
    pub region_pages: usize,
    /// Given to the card: `sized` or `starts`.
    pub given: usize,
    pub sized: usize,
    /// At the start of an unsized use, in no sized one.
    pub starts_only: usize,
    /// Asked with no use stated, never given.
    pub asked_only: usize,
    pub recent: usize,
    /// Resident at the game's address.
    pub resident: usize,
    pub given_resident: usize,
    /// Neither given to the card nor resident at the game's address.
    pub neither: usize,
    /// Pages in the pieces of 1, 16 and 64 MiB that hold a given page; and a recent one.
    pub pieces: [usize; 3],
    pub pieces_recent: [usize; 3],
}

/// The piece sizes of `Tally::pieces`, in 64 KiB pages.
const PIECES: [usize; 3] = [16, 256, 1024];

impl Tally {
    fn add(&mut self, o: &Tally) {
        self.pages += o.pages;
        self.region_pages += o.region_pages;
        self.given += o.given;
        self.sized += o.sized;
        self.starts_only += o.starts_only;
        self.asked_only += o.asked_only;
        self.recent += o.recent;
        self.resident += o.resident;
        self.given_resident += o.given_resident;
        self.neither += o.neither;
        for k in 0..3 {
            self.pieces[k] += o.pieces[k];
            self.pieces_recent[k] += o.pieces_recent[k];
        }
    }
}

/// `s` counted, with `resident[page]` saying whether the page is resident at the game's address.
pub(crate) fn tally(s: &Snap, resident: &[bool]) -> Tally {
    let bit = |w: &[u64], p: usize| w.get(p / 64).is_some_and(|&x| x >> (p % 64) & 1 != 0);
    let mut t = Tally { region_pages: s.pages, ..Default::default() };
    let (mut in_piece, mut in_piece_recent) = ([false; 3], [false; 3]);
    for p in 0..s.pages {
        let is_open = s.opened.as_deref().map_or(true, |w| bit(w, p));
        let (sized, start, asked, recent) = (bit(&s.sized, p), bit(&s.starts, p), bit(&s.asked, p), bit(&s.recent, p));
        let given = sized || start;
        let res = resident.get(p).copied().unwrap_or(false);
        t.pages += is_open as usize;
        t.given += given as usize;
        t.sized += sized as usize;
        t.starts_only += (start && !sized) as usize;
        t.asked_only += (asked && !given) as usize;
        t.recent += recent as usize;
        t.resident += res as usize;
        t.given_resident += (given && res) as usize;
        t.neither += (is_open && !given && !res) as usize;
        for (k, &n) in PIECES.iter().enumerate() {
            in_piece[k] |= given;
            in_piece_recent[k] |= recent;
            if (p + 1) % n == 0 || p + 1 == s.pages {
                let len = p % n + 1;
                t.pieces[k] += if in_piece[k] { len } else { 0 };
                t.pieces_recent[k] += if in_piece_recent[k] { len } else { 0 };
                (in_piece[k], in_piece_recent[k]) = (false, false);
            }
        }
    }
    t
}

fn mb(pages: usize) -> usize {
    pages * PAGE >> 20
}

/// One heap's line.
fn line(name: &str, own_view: bool, slab_heaps: Option<usize>, t: &Tally, view_resident: Option<usize>) -> String {
    let where_str = match slab_heaps {
        Some(n) => format!(" of {} MB ({n} slab heaps at views of our own)", mb(t.region_pages)),
        None if own_view => " (at a view of our own)".to_string(),
        None => " (at the game's address: the open made it resident there)".to_string(),
    };
    format!(
        "{name} {} MB{where_str}: given to the card {} MB ({} sized, {} more at the starts of unsized uses), {} since the last report; in pieces of 1/16/64 MiB {}/{}/{} MB ({}/{}/{} since the last report); asked with no use {} MB more; resident at the game's address {} MB ({} of it given); neither given nor resident {} MB{}",
        mb(t.pages),
        mb(t.given),
        mb(t.sized),
        mb(t.starts_only),
        mb(t.recent),
        mb(t.pieces[0]),
        mb(t.pieces[1]),
        mb(t.pieces[2]),
        mb(t.pieces_recent[0]),
        mb(t.pieces_recent[1]),
        mb(t.pieces_recent[2]),
        mb(t.asked_only),
        mb(t.resident),
        mb(t.given_resident),
        mb(t.neither),
        view_resident.map_or(String::new(), |v| format!("; our view resident {} MB", mb(v))),
    )
}

static REPORTS: host::Counter = host::Counter::new("mem: reports of the card's use of opened PC memory");

/// The report: every opened heap's bits against the pages resident at the game's address, logged
/// and gauged. One 4 KiB page of each 64 KiB page is asked for residency.
pub(crate) fn report() {
    let heaps = crate::homes::opened_snapshot(true);
    if heaps.is_empty() {
        return;
    }
    REPORTS.hit();
    let views = crate::pages::views_snapshot();
    let mut all = Tally::default();
    let (mut small, mut small_n) = (Tally::default(), 0usize);
    let (mut views_resident, mut views_total) = (0usize, 0usize);
    let mut lines: Vec<(usize, String)> = Vec::new();
    let mut heap_count = 0usize;
    for h in &heaps {
        heap_count += h.slab_heaps.unwrap_or(1);
        // The game's address of each page of the heap (0: shown nowhere).
        let mut game = vec![0usize; h.used.pages];
        let name = if h.is_section {
            let mut at = None;
            for &(va, len, section, offset) in &views {
                if section != h.key {
                    continue;
                }
                at.get_or_insert(va);
                for k in 0..len / PAGE {
                    if let Some(g) = game.get_mut(offset as usize / PAGE + k) {
                        *g = va + k * PAGE;
                    }
                }
            }
            at.and_then(crate::region_at).map_or("a section shown nowhere", |r| r.what)
        } else {
            for (k, g) in game.iter_mut().enumerate() {
                *g = h.key + k * PAGE;
            }
            crate::region_at(h.key).map_or("a region given back", |r| r.what)
        };
        let shown: Vec<usize> = game.iter().copied().filter(|&g| g != 0).collect();
        let mut answers = crate::in_working_set(&shown).into_iter();
        let resident: Vec<bool> = game.iter().map(|&g| g != 0 && answers.next().unwrap_or(false)).collect();
        let t = tally(&h.used, &resident);
        let (view_res, view_pages) = if !h.views.is_empty() {
            let mut addrs = Vec::new();
            let mut total = 0usize;
            for &(v, bytes) in &h.views {
                let p = bytes / PAGE;
                total += p;
                addrs.extend((0..p).map(|k| v + k * PAGE));
            }
            (Some(crate::in_working_set(&addrs).iter().filter(|&&b| b).count()), total)
        } else {
            (None, 0)
        };
        views_resident += view_res.unwrap_or(0);
        views_total += view_pages;
        all.add(&t);
        if mb(t.region_pages) >= 16 {
            lines.push((t.pages, line(name, !h.views.is_empty(), h.slab_heaps, &t, view_res)));
        } else {
            small.add(&t);
            small_n += 1;
        }
    }
    host::log!(
        "mem opened at {:.0} s: {} heaps over {} MB of PC memory (of {} MB in those regions), all of it held in RAM by the open: given to the card {} MB ({} sized, {} more at the starts of unsized uses), {} since the last report; in pieces of 1/16/64 MiB {}/{}/{} MB; asked with no use {} MB more; resident at the game's address {} MB; neither given nor resident {} MB; our own views resident {} of {} MB",
        host::meter::since_launch(),
        heap_count,
        mb(all.pages),
        mb(all.region_pages),
        mb(all.given),
        mb(all.sized),
        mb(all.starts_only),
        mb(all.recent),
        mb(all.pieces[0]),
        mb(all.pieces[1]),
        mb(all.pieces[2]),
        mb(all.asked_only),
        mb(all.resident),
        mb(all.neither),
        mb(views_resident),
        mb(views_total),
    );
    lines.sort_unstable_by_key(|l| std::cmp::Reverse(l.0));
    for (_, l) in lines.iter().take(12) {
        host::log!("mem opened: {l}");
    }
    if small_n > 0 {
        host::log!("mem opened: {small_n} heaps under 16 MB, {} MB: given to the card {} MB, {} since the last report; neither given nor resident {} MB", mb(small.pages), mb(small.given), mb(small.recent), mb(small.neither));
    }
    let g = |pages: usize| mb(pages) as f64;
    host::meter::gauge("mem: opened for the card: given to the card, MB (64 KiB pages; the rest is held and never used)", g(all.given));
    host::meter::gauge("mem: opened for the card: given to the card since the last report, MB", g(all.recent));
    host::meter::gauge("mem: opened for the card: given to the card, in pieces of 16 MiB, MB", g(all.pieces[1]));
    host::meter::gauge("mem: opened for the card: neither given to the card nor resident at the game's address, MB", g(all.neither));
    host::meter::gauge("mem: opened for the card: our own views resident, MB (working set only: the open holds the RAM)", g(views_resident));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sized uses set every page they cover, unsized ones their first page, lookups with no use a
    /// set of their own; the recent set starts again at each taking; pieces round the card's pages
    /// up to whole pieces, the last piece being as long as the heap leaves it.
    #[test]
    fn uses_are_kept_by_page_and_counted_against_residency() {
        let p = PAGE as u64;
        // 300 pages: 18 pieces of 1 MiB and a part (12 pages), 1 of 16 MiB and a part (44 pages).
        let u = Used::new(300 * p);
        u.mark(3 * p + 5, 2 * p, Access::Read); // pages 3, 4, 5
        u.mark(70 * p, 1, Access::Write); // page 70
        u.mark(63 * p + 100, 0, Access::Read); // start: page 63
        u.mark(4 * p, 0, Access::Write); // start inside a sized use
        u.mark(100 * p, 30 * p, Access::Unknown); // asked: pages 100..=129
        u.mark(5 * p, p, Access::Unknown); // asked, also given
        u.mark(299 * p, 10 * p, Access::Read); // cut at the heap's end: page 299
        u.mark(300 * p, 1, Access::Read); // past the end: nothing
        let s = u.snap(true);
        assert_eq!(s.pages, 300);
        // Resident: pages 0..=4 and 100..=109.
        let resident: Vec<bool> = (0..300).map(|k| k < 5 || (100..110).contains(&k)).collect();
        let t = tally(&s, &resident);
        assert_eq!((t.given, t.sized, t.starts_only, t.asked_only), (6, 5, 1, 30));
        assert_eq!((t.recent, t.resident, t.given_resident), (6, 15, 2));
        assert_eq!(t.neither, 300 - 6 - 15 + 2);
        // 1 MiB pieces holding a given page: 0 (3, 4, 5), 3 (63), 4 (70), 18 (299: the 12-page part).
        assert_eq!(t.pieces, [16 + 16 + 16 + 12, 256 + 44, 300]);
        assert_eq!(t.pieces_recent, t.pieces);
        // Taken: the recent set is empty until the next use; the others stay.
        u.mark(200 * p, p, Access::Read);
        let t2 = tally(&u.snap(false), &resident);
        assert_eq!((t2.given, t2.recent, t2.pieces_recent), (7, 1, [16, 256, 300]));
        let l = line("write-only pool", true, None, &t, Some(32));
        assert!(l.starts_with("write-only pool 18 MB (at a view of our own): given to the card 0 MB") && l.ends_with("our view resident 2 MB"), "{l}");

        // Slab-opened mask: only pages inside opened slabs count toward `pages` and `neither`, while
        // `region_pages` retains the full region size.
        let mut s_slab = u.snap(false);
        let mut mask = vec![0u64; (300usize).div_ceil(64)];
        for p_idx in 0..16 {
            mask[p_idx / 64] |= 1u64 << (p_idx % 64);
        }
        s_slab.opened = Some(mask);
        let ts = tally(&s_slab, &resident);
        assert_eq!((ts.pages, ts.region_pages), (16, 300));
        // In opened pages 0..16: pages 0..=4 resident (5), pages 3..=5 given (3, with 3 & 4 also resident -> 6 covered),
        // leaving 16 - 6 = 10 opened pages neither given nor resident (unopened pages 16..300 add 0).
        assert_eq!(ts.neither, 10);
        let ls = line("coherent pool", true, Some(1), &ts, Some(0));
        assert!(ls.contains("coherent pool 1 MB of 18 MB (1 slab heaps at views of our own)"), "{ls}");
    }
}
