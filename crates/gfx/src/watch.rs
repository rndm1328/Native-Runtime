//! (lane I2) Diag `VICTORY_WATCH_PROGRAM=<key>[,<key>...]` (diag and test builds only): at each
//! engine draw or dispatch of a watched program (its cache key, as pipeline-uses.tsv names it), the
//! title address and byte count of every table entry its bind file says it reads, and its root
//! constants, are kept (the last use per program). The stall report prints them with the first
//! words at each address, read by the processor: with the write-only pool in PC memory
//! (`VICTORY_MEM_POOL_IN_PC=1`) those are the bytes as the card left them. For a pass whose output
//! the card hangs on (an indirect record), it shows the inputs the record was made from.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Words printed at each watched address (512: a 2 KiB constant buffer whole, the light probes' N at
/// byte 0x588).
const WORDS: usize = 512;

/// One table entry a watched program read: where (its label), its title address, its bytes.
pub(crate) struct Seen {
    pub(crate) at: String,
    pub(crate) va: u64,
    pub(crate) bytes: u64,
}

struct Use {
    pipeline: u32,
    entries: Vec<Seen>,
    consts: Vec<Vec<u32>>,
    /// A direct dispatch's group counts (None: a draw or an indirect call).
    groups: Option<[u32; 3]>,
}

thread_local! {
    /// The direct dispatch this thread is making (list slot 63), taken by the next `keep`.
    static GROUPS: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
}

/// A direct dispatch of `x` x `y` x `z` groups is being made on this thread (diag: only when a
/// program is watched).
pub(crate) fn dispatching(x: u32, y: u32, z: u32) {
    if !keys().is_empty() {
        GROUPS.with(|g| g.set(Some([x, y, z])));
    }
}

static LAST: Mutex<Option<HashMap<String, Use>>> = Mutex::new(None);

/// The watched keys (none: the diag is off).
pub(crate) fn keys() -> &'static [String] {
    static K: OnceLock<Vec<String>> = OnceLock::new();
    K.get_or_init(|| {
        if !cfg!(debug_assertions) {
            return Vec::new();
        }
        std::env::var("VICTORY_WATCH_PROGRAM").map(|v| v.split(',').map(|k| k.trim().to_ascii_lowercase()).filter(|k| !k.is_empty()).collect()).unwrap_or_default()
    })
}

/// Whether program `key` is watched.
pub(crate) fn watched(key: &str) -> bool {
    !keys().is_empty() && keys().iter().any(|k| k == key)
}

/// A use of watched program `key` by pipeline `pipeline`: its entries and constants, kept.
pub(crate) fn keep(key: &str, pipeline: u32, entries: Vec<Seen>, consts: Vec<Vec<u32>>) {
    let groups = GROUPS.with(|g| g.take());
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Default::default).insert(key.to_string(), Use { pipeline, entries, consts, groups });
}

/// The words at `va` (at most `WORDS`, within `bytes`), if the processor can read them.
fn words(va: u64, bytes: u64) -> Option<Vec<u32>> {
    let n = (bytes as usize / 4).clamp(1, WORDS);
    (va != 0 && crate::readable(va as usize, n * 4)).then(|| (0..n).map(|i| unsafe { std::ptr::read_unaligned((va as usize + 4 * i) as *const u32) }).collect())
}

/// The stall report's lines: every watched program's last use (try-lock: the report never waits).
pub(crate) fn report(prefix: &str) -> usize {
    let Ok(g) = LAST.try_lock() else { return 0 };
    let Some(m) = g.as_ref() else { return 0 };
    for (key, u) in m {
        host::log!("{prefix}:   watched program {key} (pipeline {}): groups {:?}, root constants {:?}", u.pipeline, u.groups, u.consts);
        for e in &u.entries {
            let w = words(e.va, e.bytes).map_or("(not readable by the processor)".to_string(), |w| format!("{w:x?}"));
            host::log!("{prefix}:   watched program {key}: {} at {:#x} ({} bytes): {w}", e.at, e.va, e.bytes);
        }
    }
    m.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kept use reports the words at its entries' addresses (here a buffer of this process).
    #[test]
    fn a_watched_use_reports_its_entries_words() {
        let data: Vec<u32> = (0..1024).map(|i| 0x1000 + i).collect();
        keep("feedbeef", 585, vec![Seen { at: "table 1 entry 1".into(), va: data.as_ptr() as u64, bytes: 16 }, Seen { at: "table 0 entry 36".into(), va: 0, bytes: 64 }], vec![vec![1, 2, 3]]);
        assert_eq!(words(data.as_ptr() as u64, 16), Some(vec![0x1000, 0x1001, 0x1002, 0x1003]));
        assert_eq!(words(data.as_ptr() as u64, 1 << 20).map(|w| w.len()), Some(WORDS), "at most 512 words");
        assert_eq!(words(data.as_ptr() as u64, 1024 * 4).map(|w| w.len()), Some(WORDS));
        assert_eq!(words(0, 64), None);
        assert!(report("test") >= 1);
    }
}
