//! XPackage, written from public Windows gaming API documentation, in its PC form: the game folder
//! is the whole install, every chunk is there, and nothing ever downloads. XPackageIsPackaged
//! answers yes, as the old layer did on its road into the world (runtime.rs, VICTORY_PACKAGED;
//! 0: no); the queries behind it answer as a complete install, so the answers agree whichever
//! way that goes. Runtime
//! interface af406016/0b9d556e (exe: read by lane B, to be validated (B-11):
//! scratch\port\exe\answers\B-11-shapes.md; slots 3, 5 and 9 also by the game's own calls).

use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};
use std::ffi::c_void;

const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// This install's package identifier: the title id in hex, as the old layer gave it on its road
/// into the world (33 bytes at most).
fn identifier() -> String {
    format!("{:08X}", crate::runtime::title().unwrap_or(0))
}

/// The install's size: the bytes in the game folder, counted once (the old layer's progress).
fn install_bytes() -> u64 {
    fn size(dir: &std::path::Path) -> u64 {
        std::fs::read_dir(dir).map_or(0, |rd| rd.flatten().map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        }).sum())
    }
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| size(&host::paths::game_dir()).max(1))
}

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

static TOKEN: u8 = 0;
fn token() -> usize {
    &TOKEN as *const u8 as usize
}

// Slot 3: XPackageGetCurrentProcessPackageIdentifier(size, buffer).
pub(crate) unsafe extern "system" fn current_identifier(_this: usize, size: usize, buf: *mut u8) -> i32 {
    let s = identifier();
    if buf.is_null() || size < s.len() + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
    *buf.add(s.len()) = 0;
    S_OK
}
// Slot 5: XPackageCreateInstallationMonitor(id, selector count, selectors, interval ms, queue,
// out monitor): a monitor of its own, which keeps the queue its callbacks go to.
pub(crate) unsafe extern "system" fn create_monitor(_this: usize, _id: *const i8, _n: u32, _sel: usize, _ms: u32, queue: usize, out: *mut usize) -> i32 {
    put(out, Box::leak(Box::new(queue)) as *const usize as usize)
}
// Slot 6: XPackageCloseInstallationMonitorHandle(monitor); slot 26: XPackageCloseMountHandle(mount).
pub(crate) unsafe extern "system" fn close(_this: usize, _h: usize) {}

/// XPackageInstallationProgress: totalBytes, installedBytes, launchBytes (u64), launchable,
/// completed (bool).
#[repr(C)]
pub(crate) struct Progress {
    total: u64,
    installed: u64,
    launch: u64,
    launchable: bool,
    completed: bool,
}
// Slot 7: XPackageGetInstallationProgress(monitor, out progress): complete.
pub(crate) unsafe extern "system" fn progress(_this: usize, _m: usize, out: *mut Progress) {
    let n = install_bytes();
    put(out, Progress { total: n, installed: n, launch: n, launchable: true, completed: true });
}
type ProgressChanged = unsafe extern "system" fn(*mut c_void, usize);

/// The game's progress callback (context, monitor) run from a task queue item.
unsafe extern "system" fn progress_changed(item: *mut c_void, _canceled: bool) {
    let (ctx, monitor, cb) = *Box::from_raw(item as *mut (usize, usize, ProgressChanged));
    cb(ctx as *mut c_void, monitor);
}

static PROGRESS_CALLS: host::Counter = host::Counter::new("sys: XPackage progress callbacks queued (the install complete)");
// Slot 9: XPackageRegisterInstallationProgressChanged(monitor, ctx, callback, out token). The
// install is complete: the callback is told so once, on the monitor's queue, after this call
// returns (exe: X-687: two of the game's waits are set only from this callback when the
// progress reads completed, and one writes this call's result into its context after it
// returns, so it may not run inside it).
// ponytail: "after it returns" is a 16 ms delay on the queue, not an ordering guarantee.
pub(crate) unsafe extern "system" fn register_progress(_this: usize, m: usize, ctx: usize, cb: Option<ProgressChanged>, out: *mut u64) -> i32 {
    let hr = put(out, 1);
    if let (Some(cb), true) = (cb, hr == S_OK && m != 0) {
        PROGRESS_CALLS.hit();
        let queue = *(m as *const usize);
        let item = Box::into_raw(Box::new((ctx, m, cb))) as usize;
        let due = Some(std::time::Instant::now() + std::time::Duration::from_millis(16));
        let r = crate::tasks::submit_to(queue, 1, crate::tasks::Item { ctx: item, cb: progress_changed, due });
        if r != S_OK {
            host::log!("sys: XPackage progress callback not queued ({r:#x})");
        }
    }
    hr
}
/// XPackageChunkSelector: its type (0 language, 1 tag, 2 chunk, 3 feature), then a language,
/// tag or feature name, or a chunk id.
#[repr(C)]
struct Selector {
    kind: u32,
    value: usize,
}

/// What the install has: the chunk ids of the game folder's layout (`layout_*.xml`) and the
/// languages of its MicrosoftGame.config's resources; it lists no tags or features.
fn has() -> &'static (Vec<u32>, Vec<String>) {
    static HAS: std::sync::OnceLock<(Vec<u32>, Vec<String>)> = std::sync::OnceLock::new();
    HAS.get_or_init(|| {
        let dir = host::paths::game_dir();
        let attr = |text: &str, tag: &str, name: &str| -> Vec<String> {
            text.split(&format!("<{tag} ")).skip(1).filter_map(|t| t.split_once(&format!("{name}=\"")).and_then(|x| x.1.split_once('"')).map(|x| x.0.to_string())).collect()
        };
        let layout = std::fs::read_dir(&dir).ok().into_iter().flatten().flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("layout_") && n.to_string_lossy().ends_with(".xml")));
        let chunks: Vec<u32> = layout.and_then(|p| std::fs::read_to_string(p).ok()).map(|t| attr(&t, "Chunk", "Id").iter().filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
        let langs = std::fs::read_to_string(dir.join("MicrosoftGame.Config")).map(|t| attr(&t, "Resource", "Language")).unwrap_or_default();
        host::log!("sys: XPackage: the install has {} chunks and {} languages (game folder's layout and MicrosoftGame.config)", chunks.len(), langs.len());
        (chunks, langs)
    })
}

/// Whether the install has what a selector names; the selector's words for the log.
unsafe fn has_selector(s: &Selector) -> (bool, String) {
    let text = |p: usize| if p == 0 { String::new() } else { std::ffi::CStr::from_ptr(p as *const i8).to_string_lossy().into_owned() };
    let (chunks, langs) = has();
    match s.kind {
        0 => {
            let l = text(s.value);
            (langs.iter().any(|x| x.eq_ignore_ascii_case(&l)), format!("language {l}"))
        }
        1 => (false, format!("tag {}", text(s.value))),
        2 => (chunks.contains(&(s.value as u32)), format!("chunk {}", s.value as u32)),
        3 => (false, format!("feature {}", text(s.value))),
        k => (false, format!("selector type {k}")),
    }
}

static SELECTORS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
// Slot 12: XPackageFindChunkAvailability(id, selector count, selectors, out availability). The
// game's chunk-selector walk takes a selector as true when this succeeds, whatever the
// availability (exe: X-687), so the result is what matters: success, Ready (0), when the install
// has every selector named, as the console answers; else the invalid-selector failure (the game
// tests only its sign). Each selector asked is logged once.
pub(crate) unsafe extern "system" fn chunk_availability(_this: usize, _id: *const i8, n: u32, sel: usize, out: *mut u32) -> i32 {
    if sel != 0 {
        let all = std::slice::from_raw_parts(sel as *const Selector, n as usize);
        let mut ok = true;
        for s in all {
            let (yes, what) = has_selector(s);
            ok &= yes;
            let mut seen = SELECTORS.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&what) {
                host::log!("sys: XPackageFindChunkAvailability {what}: {}", if yes { "the install has it" } else { "not in the install" });
                seen.push(what);
            }
        }
        if !ok {
            return E_INVALIDARG;
        }
    }
    put(out, 0)
}
// Slot 14: XPackageChangeChunkInstallOrder(id, selector count, selectors); slot 19:
// XPackageUninstallChunks (lane X B-11, inferred: called once a chunk is Ready). Nothing to change.
pub(crate) unsafe extern "system" fn chunks_noop(_this: usize, _id: *const i8, _n: u32, _sel: usize) -> i32 {
    S_OK
}
static INSTALL: u8 = 0;
// Slot 16: XPackageInstallChunksAsync(id, selector count, selectors, interval ms, suppress ui,
// block): they are installed.
pub(crate) unsafe extern "system" fn install_chunks_async(_this: usize, _id: *const i8, _n: u32, _sel: usize, _ms: u32, _quiet: bool, block: *mut Block) -> i32 {
    asyncs::finish(block, &INSTALL, S_OK, token().to_le_bytes().to_vec())
}
// Slot 17: XPackageInstallChunksResult(block, out monitor).
pub(crate) unsafe extern "system" fn install_chunks_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &INSTALL, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 18: XPackageEstimateDownloadSize(id, selector count, selectors, out bytes, out show ui):
// nothing to download.
pub(crate) unsafe extern "system" fn estimate_download(_this: usize, _id: *const i8, _n: u32, _sel: usize, bytes: *mut u64, ui: *mut bool) -> i32 {
    if !ui.is_null() {
        *ui = false;
    }
    put(bytes, 0)
}
static MOUNT: u8 = 0;
// Slot 37: XPackageMountWithUiAsync(id, block) (the game allocates the block, waits on it with
// XAsyncGetStatus, then takes slot 38): every package is the game folder, mounted as G:.
pub(crate) unsafe extern "system" fn mount_async(_this: usize, _id: *const i8, block: *mut Block) -> i32 {
    asyncs::finish(block, &MOUNT, S_OK, token().to_le_bytes().to_vec())
}
// Slot 38: XPackageMountWithUiResult(block, out mount).
pub(crate) unsafe extern "system" fn mount_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &MOUNT, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 25: XPackageGetMountPath(mount, size, path): G:\ (the host maps it to the game folder);
// the game strips a trailing separator and appends its own.
pub(crate) unsafe extern "system" fn mount_path(_this: usize, _m: usize, size: usize, out: *mut u8) -> i32 {
    let p = b"G:\\";
    if out.is_null() || size < p.len() + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::copy_nonoverlapping(p.as_ptr(), out, p.len());
    *out.add(p.len()) = 0;
    S_OK
}

// Slot 34 (package identifier) -> bool: false sends the game straight to its finished path (100%).
// Slot 34 maps to XPackageUninstallPackage: nothing is uninstalled.
// to be validated (B-11)).
pub(crate) unsafe extern "system" fn uninstall_package(_this: usize, _id: *const i8) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_unless_switched_off() {
        assert!(crate::runtime::packaged_from(None) && crate::runtime::packaged_from(Some("1")));
        assert!(!crate::runtime::packaged_from(Some("0")));
    }

    /// A tag or feature the layout does not list fails (the game reads the sign); with no
    /// selectors the answer is Ready.
    #[test]
    fn selectors_the_install_lacks_fail() {
        unsafe {
            let name = b"nosuchtag ";
            let tag = [Selector { kind: 1, value: name.as_ptr() as usize }];
            let mut a = 9;
            assert_eq!(chunk_availability(0, std::ptr::null(), 1, tag.as_ptr() as usize, &mut a), E_INVALIDARG);
            assert_eq!(chunk_availability(0, std::ptr::null(), 0, 0, &mut a), S_OK);
            assert_eq!(a, 0);
        }
    }

    #[test]
    fn the_install_is_complete() {
        unsafe {
            let mut id = [0u8; 0x21];
            assert_eq!(current_identifier(0, id.len(), id.as_mut_ptr()), S_OK);
            assert!(id.contains(&0));
            let mut a = 9;
            assert_eq!(chunk_availability(0, id.as_ptr() as _, 1, 0, &mut a), S_OK);
            assert_eq!(a, 0, "Ready");
            let mut p = Progress { total: 0, installed: 0, launch: 0, launchable: false, completed: false };
            progress(0, 0, &mut p);
            assert!(p.completed && p.installed == p.total);
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(mount_async(0, id.as_ptr() as _, b), S_OK);
            let mut m = 0;
            assert_eq!(mount_result(0, b, &mut m), S_OK);
            let mut path = [0u8; 0x100];
            assert_eq!(mount_path(0, m, path.len(), path.as_mut_ptr()), S_OK);
            assert_eq!(&path[..4], b"G:\\\0");
        }
    }
}
