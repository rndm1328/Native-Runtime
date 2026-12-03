//! VICTORY_ARCHIVE_LOG=1: one log line per archive (`.rpf`) open, read, completion, seek, size
//! and close, from both ways the game reads files: Windows file calls (the host's CreateFileW
//! and the ReadFile family, `via` "file") and DirectStorage (stream's, `via` "dstorage"). Off by
//! default; each line names the archive, the offset and length asked, the bytes returned, the
//! destination, the status the game was given and when (ms since the process began), and the
//! first four bytes delivered (an archive's table of contents begins "RPF9").

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Whether the log is on.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ARCHIVE_LOG").as_deref() == Ok("1"))
}

/// Whether a path names an archive.
pub fn is_archive(path: &str) -> bool {
    path.to_ascii_lowercase().trim_end_matches('\0').ends_with(".rpf")
}

fn t_ms() -> f64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
}

fn handles() -> &'static Mutex<HashMap<usize, String>> {
    static H: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The archive a handle (or DirectStorage file object) was opened on.
pub fn name(handle: usize) -> Option<String> {
    if !on() {
        return None;
    }
    handles().lock().unwrap_or_else(|e| e.into_inner()).get(&handle).cloned()
}

/// Every distinct file the game opens, once, in every run (no switch): `file opened: <s since
/// launch> s, present <n>, via <how>: <path>` (or `file open failed ... error <e>`), the list a
/// reference run's "dstorage: file opened" lines are compared with. A set lookup per open.
pub fn first_open(via: &str, path: &str, ok: bool, err: u32) {
    static SEEN: Mutex<Option<std::collections::HashSet<(String, bool)>>> = Mutex::new(None);
    let key = (path.to_ascii_lowercase(), ok);
    if !SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(key) {
        return;
    }
    let (t, n) = (crate::meter::since_launch(), crate::meter::presents());
    if ok {
        crate::log!("file opened: {t:.1} s, present {n}, via {via}: {path}");
    } else {
        crate::log!("file open failed: {t:.1} s, present {n}, via {via}: {path}: error {err:#x}");
    }
}

/// An open of `path` answered with `handle` (0 or -1: failed, `err` the error).
pub fn open(via: &str, path: &str, handle: usize, ok: bool, err: u32) {
    if !on() || !is_archive(path) {
        return;
    }
    if ok {
        handles().lock().unwrap_or_else(|e| e.into_inner()).insert(handle, path.to_string());
        crate::log!("archive: {:.1} ms open via {via} {path} -> handle {handle:#x}", t_ms());
    } else {
        crate::log!("archive: {:.1} ms open via {via} {path} failed: error {err}", t_ms());
    }
}

/// A read asked: its number for `done`.
pub fn read(via: &str, handle: usize, offset: Option<u64>, asked: u64, dest: usize, thread: u32) -> u64 {
    static N: AtomicU64 = AtomicU64::new(1);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let path = name(handle).unwrap_or_else(|| format!("handle {handle:#x}"));
    let at = offset.map_or("the file's position (unknown)".to_string(), |o| format!("{o:#x}"));
    crate::log!("archive: {:.1} ms read #{n} via {via} {path} at {at}, {asked:#x} bytes into {dest:#x} (thread {thread})", t_ms());
    n
}

/// Read `n` answered: `returned` bytes, `status` as the game was given it, `head` the first
/// bytes delivered (when the data is there now).
pub fn done(n: u64, returned: u64, status: &str, head: Option<&[u8]>) {
    let h = head.map(|b| {
        let hex: Vec<String> = b.iter().take(4).map(|x| format!("{x:02x}")).collect();
        let text: String = b.iter().take(4).map(|&x| if x.is_ascii_graphic() { x as char } else { '.' }).collect();
        format!(", first bytes {} \"{text}\"", hex.join(" "))
    });
    crate::log!("archive: {:.1} ms read #{n} done: {returned:#x} bytes, {status}{}", t_ms(), h.unwrap_or_default());
}

/// Read `n` seen by the game later than its completion (DirectStorage: the status array slot
/// the game polls, set once every earlier request has finished): what it saw and when.
pub fn settled(n: u64, what: &str) {
    crate::log!("archive: {:.1} ms read #{n} settled: {what}", t_ms());
}

/// A seek or size query on an archive handle.
pub fn note(via: &str, handle: usize, what: &str) {
    if let Some(p) = name(handle) {
        crate::log!("archive: {:.1} ms {what} via {via} {p}", t_ms());
    }
}

/// A handle closed.
pub fn close(handle: usize) {
    if !on() {
        return;
    }
    if let Some(p) = handles().lock().unwrap_or_else(|e| e.into_inner()).remove(&handle) {
        crate::log!("archive: {:.1} ms close {p}", t_ms());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn archives_are_named_by_extension() {
        assert!(super::is_archive(r"G:\x64\levels\world\terrain.RPF"));
        assert!(!super::is_archive(r"G:\x64\data\x.rpf.bak"));
    }
}
