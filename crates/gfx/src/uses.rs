//! Draws, dispatches and mesh dispatches per pipeline (lane H), on the game's list calls, direct
//! and indirect, counted whether the call then runs, is skipped or left out. At `host::on_write`:
//! `<run>.pipeline-uses.tsv`, one line per pipeline used: its number (the pipelines file's
//! first_pipeline numbering), its stages' digests, the three counts, the first and last present
//! it was used in (presents before the call).
//!
//! On in every build: a call costs one relaxed add, plus a relaxed store the first time and when
//! the present moves on. The table is indexed by pipeline number, grown a chunk at a time.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub(crate) enum Use {
    Draw = 0,
    Dispatch = 1,
    Mesh = 2,
}

#[derive(Default)]
struct Row {
    n: [AtomicU64; 3],
    first: AtomicU64,
    last: AtomicU64,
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

/// A game list call with the list's current pipeline (null: none bound, row 0).
pub(crate) fn count(list: *mut std::ffi::c_void, what: Use) {
    let p = crate::pre_list(list).pipeline.load(Relaxed);
    let n = if p.is_null() { 0 } else { crate::pre_pipeline(p).number.load(Relaxed) } as usize;
    if n >= CHUNK * CHUNKS {
        PAST.hit();
        return;
    }
    let r = &chunk(n / CHUNK)[n % CHUNK];
    let present = crate::present::PRESENTS.get();
    if r.n[what as usize].fetch_add(1, Relaxed) == 0 && r.n.iter().map(|c| c.load(Relaxed)).sum::<u64>() == 1 {
        r.first.store(present, Relaxed);
    }
    if r.last.load(Relaxed) != present {
        r.last.store(present, Relaxed);
    }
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
            t += &format!("{n}\t{st}\t{}\t{}\t{}\t{}\t{}\n", k[0], k[1], k[2], r.first.load(Relaxed), r.last.load(Relaxed));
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
}
