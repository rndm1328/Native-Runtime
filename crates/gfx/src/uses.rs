//! Draws, dispatches and mesh dispatches per pipeline (lane H), on the game's list calls, direct
//! and indirect, counted whether the call then runs, is skipped or left out. At `host::on_write`:
//! `<run>.pipeline-uses.tsv`, one line per pipeline used: its number (the pipelines file's
//! first_pipeline numbering), its stages' digests, the three counts, the first and last present
//! it was used in (0-based completed presents from `host::meter::presents()`, matching
//! `crate::present::PRESENTS` with no off-by-one shift).
//!
//! On in every build: hot callers accumulate per command list in [`ListUses`] (non-atomic counts
//! flushed to the shared table at list close, reset, and submit), and direct [`count`] does a
//! single relaxed `host::meter::presents()` load plus a relaxed add. The table is indexed by
//! pipeline number, grown a chunk at a time.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub(crate) enum Use {
    Draw = 0,
    Dispatch = 1,
    Mesh = 2,
}

struct Row {
    n: [AtomicU64; 3],
    /// Minimum present number observed (`u64::MAX` = unset, printed as 0 if `n` was touched directly).
    first: AtomicU64,
    last: AtomicU64,
}

impl Default for Row {
    fn default() -> Self {
        Self {
            n: [const { AtomicU64::new(0) }; 3],
            first: AtomicU64::new(u64::MAX),
            last: AtomicU64::new(0),
        }
    }
}

const CHUNK: usize = 4096;
// ponytail: 4096 chunks of 4096 rows (16.7M pipeline numbers; a run makes thousands); past it counted
const CHUNKS: usize = 4096;
static TABLE: [AtomicPtr<[Row; CHUNK]>; CHUNKS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; CHUNKS];
static PAST: host::Counter = host::Counter::new("gfx: list calls of a pipeline number past the uses table (not in <run>.pipeline-uses.tsv)");
/// Per pipeline number, its stages (`STAGE:digest:hash;`), as the pipelines file writes them.
static STAGES: Mutex<Vec<Option<Box<str>>>> = Mutex::new(Vec::new());

fn chunk(c: usize) -> &'static [Row; CHUNK] {
    let p = TABLE[c].load(Acquire);
    if !p.is_null() {
        return unsafe { &*p };
    }
    let fresh = Box::into_raw(Box::new(std::array::from_fn::<Row, CHUNK, _>(|_| Row::default())));
    match TABLE[c].compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
        Ok(_) => unsafe { &*fresh },
        Err(other) => {
            drop(unsafe { Box::from_raw(fresh) });
            unsafe { &*other }
        }
    }
}

#[inline]
fn merge_row(n: usize, counts: [u64; 3], first: u64, last: u64) {
    if n >= CHUNK * CHUNKS {
        let total = counts[0].saturating_add(counts[1]).saturating_add(counts[2]);
        if total > 0 {
            PAST.add(total);
        }
        return;
    }
    let r = &chunk(n / CHUNK)[n % CHUNK];
    for (i, &c) in counts.iter().enumerate() {
        if c != 0 {
            r.n[i].fetch_add(c, Relaxed);
        }
    }
    if first < r.first.load(Relaxed) {
        r.first.fetch_min(first, Relaxed);
    }
    if last > r.last.load(Relaxed) {
        r.last.fetch_max(last, Relaxed);
    }
}

#[cfg(test)]
#[inline]
fn count_at(n: usize, what: Use, present: u64) {
    if n >= CHUNK * CHUNKS {
        PAST.hit();
        return;
    }
    let r = &chunk(n / CHUNK)[n % CHUNK];
    r.n[what as usize].fetch_add(1, Relaxed);
    if present < r.first.load(Relaxed) {
        r.first.fetch_min(present, Relaxed);
    }
    if present > r.last.load(Relaxed) {
        r.last.fetch_max(present, Relaxed);
    }
}

/// Linear-scan threshold before [`ListUses`] lazily builds a per-list `FxMap` index.
const LIST_INDEX_THRESHOLD: usize = 16;

#[derive(Clone, Copy, Debug)]
struct ListUseEntry {
    pipeline: usize,
    counts: [u64; 3],
    first: u64,
    last: u64,
}

/// Per-command-list accumulator for pipeline draw/dispatch/mesh counts, flushed once into the
/// shared [`TABLE`] at list close, reset, or submit. Eliminates per-draw atomic RMWs and cache-line
/// contention across recording threads; repeated calls on the same pipeline hit the last-entry
/// cache in one comparison and one non-atomic increment.
#[derive(Default)]
pub(crate) struct ListUses {
    entries: Vec<ListUseEntry>,
    last_pos: usize,
    index: Option<crate::fxhash::FxMap<usize, usize>>,
}

impl ListUses {
    /// Record one call (`Use::Draw`, `Use::Dispatch`, or `Use::Mesh`) for pipeline number `p`
    /// using the current completed present count (`host::meter::presents()`).
    #[inline]
    pub(crate) fn record(&mut self, p: usize, what: Use) {
        self.record_at(p, what, host::meter::presents());
    }

    /// Record one call for pipeline number `p` at explicit present number `present`.
    #[inline]
    pub(crate) fn record_at(&mut self, p: usize, what: Use, present: u64) {
        if p >= CHUNK * CHUNKS {
            PAST.hit();
            return;
        }
        let k = what as usize;
        // Fast path: consecutive calls on the same pipeline (1 compare + 1 non-atomic add).
        if let Some(e) = self.entries.get_mut(self.last_pos) {
            if e.pipeline == p {
                e.counts[k] += 1;
                if present < e.first {
                    e.first = present;
                }
                if present > e.last {
                    e.last = present;
                }
                return;
            }
        }
        let found = if let Some(map) = &self.index {
            map.get(&p).copied()
        } else {
            self.entries.iter().position(|e| e.pipeline == p)
        };
        if let Some(pos) = found {
            let e = &mut self.entries[pos];
            e.counts[k] += 1;
            if present < e.first {
                e.first = present;
            }
            if present > e.last {
                e.last = present;
            }
            self.last_pos = pos;
            return;
        }
        let pos = self.entries.len();
        let mut counts = [0u64; 3];
        counts[k] = 1;
        self.entries.push(ListUseEntry { pipeline: p, counts, first: present, last: present });
        self.last_pos = pos;
        if let Some(map) = &mut self.index {
            map.insert(p, pos);
        } else if self.entries.len() > LIST_INDEX_THRESHOLD {
            let mut map = crate::fxhash::FxMap::with_capacity_and_hasher(
                self.entries.len() * 2,
                crate::fxhash::FxBuildHasher::default(),
            );
            for (i, e) in self.entries.iter().enumerate() {
                map.insert(e.pipeline, i);
            }
            self.index = Some(map);
        }
    }

    /// Merge all accumulated per-pipeline counts and first/last presents into the global [`TABLE`]
    /// and clear this accumulator (preserving allocated capacity for reuse after list reset).
    pub(crate) fn flush(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        for e in self.entries.drain(..) {
            merge_row(e.pipeline, e.counts, e.first, e.last);
        }
        self.last_pos = 0;
        if let Some(map) = &mut self.index {
            map.clear();
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A game list call with the list's current pipeline (null: none bound, row 0).
#[cfg(test)]
pub(crate) fn count(list: *mut std::ffi::c_void, what: Use) {
    let p = crate::pre_list(list).pipeline.load(Relaxed);
    let n = if p.is_null() { 0 } else { crate::pre_pipeline(p).number.load(Relaxed) } as usize;
    count_at(n, what, host::meter::presents());
}

/// Pipeline `n` was made with these stages (programs.rs, as it describes it).
pub(crate) fn stages(n: u64, stages: &str) {
    static HOOKED: std::sync::Once = std::sync::Once::new();
    HOOKED.call_once(|| host::on_write(write));
    let mut s = STAGES.lock().unwrap();
    let n = n as usize;
    if s.len() <= n {
        s.resize(n + 1, None);
    }
    s[n] = Some(stages.into());
}

/// The table's lines (the file's text).
fn text() -> String {
    let stages = STAGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut t = String::from("pipeline\tstages\tdraws\tdispatches\tmesh_dispatches\tfirst_present\tlast_present\n");
    for (c, slot) in TABLE.iter().enumerate() {
        let p = slot.load(Acquire);
        if p.is_null() {
            continue;
        }
        for (i, r) in unsafe { &*p }.iter().enumerate() {
            let k = r.n.each_ref().map(|c| c.load(Relaxed));
            if k == [0; 3] {
                continue;
            }
            let n = c * CHUNK + i;
            let st = stages.get(n).and_then(|s| s.as_deref()).unwrap_or(if n == 0 { "(none bound)" } else { "-" });
            let first = match r.first.load(Relaxed) {
                u64::MAX => 0,
                v => v,
            };
            t += &format!("{n}\t{st}\t{}\t{}\t{}\t{first}\t{}\n", k[0], k[1], k[2], r.last.load(Relaxed));
        }
    }
    t
}

fn write() {
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let mut p = host::paths::logs_dir().join(run);
    p.as_mut_os_string().push(".pipeline-uses.tsv");
    let _ = std::fs::write(p, text());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_count_and_grow() {
        let r = &chunk(5)[7];
        r.n[Use::Dispatch as usize].fetch_add(3, Relaxed);
        stages(5 * CHUNK as u64 + 7, "CS:ab:cd;");
        let t = text();
        assert!(t.lines().any(|l| l == format!("{}\tCS:ab:cd;\t0\t3\t0\t0\t0", 5 * CHUNK + 7)), "{t}");
        assert!(std::ptr::eq(chunk(5), chunk(5)));
    }

    fn read_row(n: usize) -> ([u64; 3], u64, u64) {
        let r = &chunk(n / CHUNK)[n % CHUNK];
        let first = match r.first.load(Relaxed) {
            u64::MAX => 0,
            v => v,
        };
        (r.n.each_ref().map(|c| c.load(Relaxed)), first, r.last.load(Relaxed))
    }

    #[test]
    fn list_uses_two_threads_matches_unbatched_totals_and_presents() {
        // Two disjoint high chunk ranges so this test never collides with `rows_count_and_grow`.
        const UNBATCHED_BASE: usize = 10 * CHUNK;
        const BATCHED_BASE: usize = 11 * CHUNK;
        const NUM_PIPES: usize = 24; // > LIST_INDEX_THRESHOLD (16) to exercise FxMap fallback too.

        // Thread A records earlier presents (including 0 and 7) and flushes AFTER Thread B
        // flushes later presents (12..25), testing out-of-order first_present/last_present merges.
        let mut ops_a: Vec<(usize, Use, u64)> = Vec::new();
        let mut ops_b: Vec<(usize, Use, u64)> = Vec::new();

        for p in 0..NUM_PIPES {
            let base_present = if p % 3 == 0 { 0 } else { 7 + (p as u64 % 5) };
            // Consecutive runs on the same PSO hit the fast last_pos path.
            for rep in 0..4 {
                ops_a.push((p, Use::Draw, base_present + rep));
            }
            ops_a.push((p, Use::Dispatch, base_present + 10));
            if p % 2 == 0 {
                ops_a.push((p, Use::Mesh, base_present + 2));
            }

            // Thread B uses strictly later first presents on odd pipelines and higher last presents.
            let b_first = base_present + 5;
            ops_b.push((p, Use::Draw, b_first));
            ops_b.push((p, Use::Dispatch, b_first + 3));
            ops_b.push((p, Use::Mesh, b_first + 15));
            ops_b.push((p, Use::Mesh, b_first + 15));
        }

        // 1. Apply unbatched (`count_at`) across two threads.
        let (ua, ub) = (ops_a.clone(), ops_b.clone());
        let t1 = std::thread::spawn(move || {
            for (p, what, pres) in ua {
                count_at(UNBATCHED_BASE + p, what, pres);
            }
        });
        let t2 = std::thread::spawn(move || {
            for (p, what, pres) in ub {
                count_at(UNBATCHED_BASE + p, what, pres);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();

        // 2. Apply batched (`ListUses::record_at` + `flush`) across two threads, forcing B to
        //    flush before A to verify `first_present` (fetch_min) and `last_present` (fetch_max).
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (ba, bb) = (ops_a, ops_b);
        let tb = std::thread::spawn(move || {
            let mut lu = ListUses::default();
            for (p, what, pres) in bb {
                lu.record_at(BATCHED_BASE + p, what, pres);
            }
            assert!(!lu.is_empty());
            lu.flush();
            assert!(lu.is_empty());
            // Second flush on empty accumulator must be a no-op.
            lu.flush();
            tx.send(()).unwrap();
        });
        let ta = std::thread::spawn(move || {
            let mut lu = ListUses::default();
            for (p, what, pres) in ba {
                lu.record_at(BATCHED_BASE + p, what, pres);
            }
            rx.recv().unwrap();
            lu.flush();
            assert!(lu.is_empty());
        });
        ta.join().unwrap();
        tb.join().unwrap();

        // 3. Every pipeline's totals AND first/last presents must match exactly.
        for p in 0..NUM_PIPES {
            let expected = read_row(UNBATCHED_BASE + p);
            let actual = read_row(BATCHED_BASE + p);
            assert_eq!(actual, expected, "pipeline offset {p}: batched {actual:?} != unbatched {expected:?}");
        }

        // 4. Verify `ListUses::record` (reading `host::meter::presents()`) + reuse after flush.
        let p_live = 12 * CHUNK + 3;
        let mut lu = ListUses::default();
        let before = host::meter::presents();
        lu.record(p_live, Use::Draw);
        lu.record(p_live, Use::Draw);
        lu.record(p_live, Use::Mesh);
        lu.flush();
        let after = host::meter::presents();
        let (counts, first, last) = read_row(p_live);
        assert_eq!(counts, [2, 0, 1]);
        assert!(first >= before && first <= after, "first={first} outside {before}..={after}");
        assert!(last >= first && last <= after, "last={last} outside {first}..={after}");
    }
}
