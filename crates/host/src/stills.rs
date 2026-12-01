//! Stills for the picture check (PLAN 17.3): the game's window at fixed frame numbers, into
//! `logs_dir()\<run>-stills\frame-NNNNN.bmp`. `VICTORY_STILLS=n,n,...` picks the presents
//! (default every 150th up to 1500: ten stills in about 50 seconds at 30 fps); only with
//! `VICTORY_RUN` set.
//!
//! A still is the presented surface itself: gfx copies the game's frame (before our copy into
//! the swap chain, at its real size) into a read-back buffer in present n's own list and hands
//! a grab here (`give`); the stills thread waits for the card and writes it. Exact: present n.
//! Diag `VICTORY_STILLS_FROM=window`: the old capture, the window through PrintWindow with full
//! content (what the compositor has; present n or the one after); `=both`: both, the window's
//! as frame-NNNNN-window.bmp.

use std::sync::Mutex;
use std::thread::JoinHandle;

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn EnumWindows(f: extern "system" fn(usize, isize) -> i32, l: isize) -> i32;
    fn GetWindowThreadProcessId(w: usize, pid: *mut u32) -> u32;
    fn IsWindowVisible(w: usize) -> i32;
    fn GetClientRect(w: usize, r: *mut [i32; 4]) -> i32;
    fn GetDC(w: usize) -> usize;
    fn ReleaseDC(w: usize, dc: usize) -> i32;
    fn PrintWindow(w: usize, dc: usize, flags: u32) -> i32;
}
#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn CreateCompatibleDC(dc: usize) -> usize;
    fn CreateCompatibleBitmap(dc: usize, w: i32, h: i32) -> usize;
    fn SelectObject(dc: usize, o: usize) -> usize;
    fn GetDIBits(dc: usize, bm: usize, start: u32, lines: u32, bits: *mut u8, info: *mut [u32; 10], usage: u32) -> i32;
    fn DeleteObject(o: usize) -> i32;
    fn DeleteDC(dc: usize) -> i32;
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentProcessId() -> u32;
}

static PENDING: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// A still's pixels: (width, height, top-down BGRA rows).
pub type Image = Result<(i32, i32, Vec<u8>), String>;
type Grab = Box<dyn FnOnce() -> Image + Send>;
static GRABS: Mutex<Vec<(u64, Grab)>> = Mutex::new(Vec::new());

/// The presents stills are taken at.
pub fn frames() -> &'static [u64] {
    static F: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    F.get_or_init(|| match std::env::var("VICTORY_STILLS") {
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => (1..=10).map(|i| i * 150).collect(),
    })
}

fn from() -> Option<String> {
    std::env::var("VICTORY_STILLS_FROM").ok()
}
fn from_window() -> bool {
    from().as_deref() == Some("window")
}

/// Whether present `n` (counted from 1) wants its surface read back for a still.
pub fn wanted(n: u64) -> bool {
    if std::env::var_os("VICTORY_RUN").is_none() || from_window() {
        return false;
    }
    if frames().contains(&n) {
        return true;
    }
    // On request: a file `still-now` in the logs folder asks for the next present's still (a
    // guided run looks at the screen before its next key); the file is taken away.
    let ask = crate::paths::logs_dir().join("still-now");
    if ask.exists() && std::fs::remove_file(&ask).is_ok() {
        ASKED.lock().unwrap_or_else(|e| e.into_inner()).push(n);
        return true;
    }
    false
}
static ASKED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Present `n`'s still: `grab` waits for the read-back and returns the pixels (run on the
/// stills thread).
pub fn give(n: u64, grab: Grab) {
    GRABS.lock().unwrap_or_else(|e| e.into_inner()).push((n, grab));
}

/// After present `n` (counted from 1): a still if `n` is one of the frames.
pub(crate) fn after_present(n: u64) {
    if !frames().contains(&n) && !ASKED.lock().unwrap_or_else(|e| e.into_inner()).contains(&n) {
        return;
    }
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let grab = {
        let mut g = GRABS.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().position(|x| x.0 == n).map(|i| g.swap_remove(i).1)
    };
    if grab.is_none() && !from_window() {
        crate::log!("host: no still at present {n}: gfx gave no read-back");
        return;
    }
    let both = from().as_deref() == Some("both");
    let h = std::thread::spawn(move || {
        let window = both.then(capture);
        let image = match grab {
            Some(g) => g(),
            None => capture(),
        };
        write(&run, n, "", image);
        if let Some(w) = window {
            write(&run, n, "-window", w);
        }
    });
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(h);
}

fn write(run: &std::ffi::OsStr, n: u64, tag: &str, image: Image) {
    let mut dir = crate::paths::logs_dir().join(run);
    dir.as_mut_os_string().push("-stills");
    let path = dir.join(format!("frame-{n:05}{tag}.bmp"));
    match image.and_then(|(w, h, px)| {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        std::fs::write(&path, bmp(w, h, &px)).map_err(|e| e.to_string())?;
        // The largest colour byte (alpha left out): 0 is an all-black still.
        let max = px.chunks_exact(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
        Ok((w, h, max))
    }) {
        Ok((w, h, max)) => crate::log!("host: still{tag} at present {n}: {} ({w}x{h}, max pixel {max})", path.display()),
        Err(e) => crate::log!("host: no still{tag} at present {n}: {e}"),
    }
}

/// At exit: let stills under way finish (up to 3 seconds; a window whose thread has stopped
/// answering would hold one forever). On an interactive user close (`is_fast_close`), skip the
/// wait so closing the window never stalls behind a pending capture.
pub(crate) fn finish() {
    if crate::is_fast_close() {
        return;
    }
    let t = std::time::Instant::now();
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    while p.iter().any(|h| !h.is_finished()) && t.elapsed().as_secs() < 3 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    p.clear();
}

/// The process's largest visible top-level window: (handle, width, height).
fn window() -> Option<(usize, i32, i32)> {
    static BEST: Mutex<(usize, i32, i32)> = Mutex::new((0, 0, 0));
    extern "system" fn each(w: usize, _: isize) -> i32 {
        let mut pid = 0;
        let mut r = [0i32; 4];
        unsafe {
            GetWindowThreadProcessId(w, &mut pid);
            if pid == GetCurrentProcessId()
                && w != crate::overlay::WINDOW.load(std::sync::atomic::Ordering::Acquire)
                && w != crate::hud::WINDOW.load(std::sync::atomic::Ordering::Acquire)
                && w != crate::progress::WINDOW.load(std::sync::atomic::Ordering::Acquire)
                && IsWindowVisible(w) != 0
                && GetClientRect(w, &mut r) != 0
            {
                let mut b = BEST.lock().unwrap_or_else(|e| e.into_inner());
                if r[2] * r[3] > b.1 * b.2 {
                    *b = (w, r[2], r[3]);
                }
            }
        }
        1
    }
    static SEARCH: Mutex<()> = Mutex::new(());
    let _one = SEARCH.lock().unwrap_or_else(|e| e.into_inner());
    *BEST.lock().unwrap_or_else(|e| e.into_inner()) = (0, 0, 0);
    unsafe { EnumWindows(each, 0) };
    let b = *BEST.lock().unwrap_or_else(|e| e.into_inner());
    (b.0 != 0 && b.1 > 0 && b.2 > 0).then_some(b)
}

/// The window's client area as top-down BGRA rows.
fn capture() -> Result<(i32, i32, Vec<u8>), String> {
    let (w, wd, ht) = window().ok_or("no visible window of this process")?;
    unsafe {
        let screen = GetDC(0);
        let dc = CreateCompatibleDC(screen);
        let bm = CreateCompatibleBitmap(screen, wd, ht);
        let old = SelectObject(dc, bm);
        // PW_CLIENTONLY | PW_RENDERFULLCONTENT.
        let ok = PrintWindow(w, dc, 3) != 0;
        SelectObject(dc, old);
        let mut px = vec![0u8; (wd * ht * 4) as usize];
        // BITMAPINFOHEADER: size 40, width, -height (top-down), 1 plane, 32 bits, BI_RGB.
        let mut info = [40u32, wd as u32, (-ht) as u32, 1 | 32 << 16, 0, 0, 0, 0, 0, 0];
        let rows = GetDIBits(dc, bm, 0, ht as u32, px.as_mut_ptr(), &mut info, 0);
        DeleteObject(bm);
        DeleteDC(dc);
        ReleaseDC(0, screen);
        if !ok || rows != ht {
            return Err(format!("PrintWindow {ok}, {rows} of {ht} rows"));
        }
        Ok((wd, ht, px))
    }
}

/// A 32-bit top-down BMP.
fn bmp(w: i32, h: i32, px: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(54 + px.len());
    b.extend(b"BM");
    for v in [54 + px.len() as u32, 0, 54, 40, w as u32, (-h) as u32] {
        b.extend(v.to_le_bytes());
    }
    b.extend((1u16).to_le_bytes());
    b.extend((32u16).to_le_bytes());
    for v in [0u32, px.len() as u32, 2835, 2835, 0, 0] {
        b.extend(v.to_le_bytes());
    }
    b.extend(px);
    b
}
