//! An always-on-top panel (60 by 9 letter heights) with the meter's per-second line, for the owner watching a run.
//! Off unless `VICTORY_OVERLAY=1` (the F9 HUD, `hud`, shows the player's figures; this panel is the
//! meter's raw line, which the log has every second anyway). It never takes focus or clicks (they pass
//! through to the game), repaints once a second, and stills leave it out.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn RegisterClassW(c: *const WndClass) -> u16;
    fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: usize, menu: usize, inst: usize, p: usize) -> usize;
    fn DefWindowProcW(w: usize, m: u32, a: usize, b: isize) -> isize;
    fn GetMessageW(msg: *mut [usize; 6], w: usize, min: u32, max: u32) -> i32;
    fn DispatchMessageW(msg: *const [usize; 6]) -> isize;
    fn SetLayeredWindowAttributes(w: usize, key: u32, alpha: u8, flags: u32) -> i32;
    fn InvalidateRect(w: usize, r: *const [i32; 4], erase: i32) -> i32;
    fn BeginPaint(w: usize, ps: *mut [u8; 72]) -> usize;
    fn EndPaint(w: usize, ps: *const [u8; 72]) -> i32;
    fn GetClientRect(w: usize, r: *mut [i32; 4]) -> i32;
    fn FillRect(dc: usize, r: *const [i32; 4], brush: usize) -> i32;
    fn DrawTextW(dc: usize, text: *const u16, n: i32, r: *mut [i32; 4], format: u32) -> i32;
    fn SystemParametersInfoW(action: u32, n: u32, p: *mut [i32; 4], f: u32) -> i32;
    fn SetWindowPos(w: usize, after: usize, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
    fn GetWindowLongW(w: usize, index: i32) -> i32;
    fn AdjustWindowRectEx(r: *mut [i32; 4], style: u32, menu: i32, ex: u32) -> i32;
}
#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn GetStockObject(i: i32) -> usize;
    fn SetTextColor(dc: usize, c: u32) -> u32;
    fn SetBkMode(dc: usize, m: i32) -> i32;
    fn SelectObject(dc: usize, o: usize) -> usize;
    fn CreateFontW(h: i32, w: i32, esc: i32, orient: i32, weight: i32, italic: u32, underline: u32, strike: u32, charset: u32, out: u32, clip: u32, quality: u32, pitch: u32, face: *const u16) -> usize;
}

#[repr(C)]
struct WndClass {
    style: u32,
    proc_: unsafe extern "system" fn(usize, u32, usize, isize) -> isize,
    extra: [i32; 2],
    inst: usize,
    icon: usize,
    cursor: usize,
    brush: usize,
    menu: *const u16,
    name: *const u16,
}

/// The overlay's window, 0 while there is none.
pub(crate) static WINDOW: AtomicUsize = AtomicUsize::new(0);
static TEXT: Mutex<String> = Mutex::new(String::new());

unsafe extern "system" fn proc_(w: usize, m: u32, a: usize, b: isize) -> isize {
    if m != 0x000f {
        return DefWindowProcW(w, m, a, b); // all but WM_PAINT
    }
    let mut ps = [0u8; 72];
    let dc = BeginPaint(w, &mut ps);
    let mut r = [0i32; 4];
    GetClientRect(w, &mut r);
    FillRect(dc, &r, GetStockObject(4)); // BLACK_BRUSH
    // A 30-pixel face the owner can read from the chair (VICTORY_OVERLAY_FONT: another height).
    static FONT: AtomicUsize = AtomicUsize::new(0);
    if FONT.load(Ordering::Relaxed) == 0 {
        let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        FONT.store(CreateFontW(-font_px(), 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()), Ordering::Relaxed);
    }
    let f = FONT.load(Ordering::Relaxed);
    SelectObject(dc, if f != 0 { f } else { GetStockObject(17) });
    SetTextColor(dc, 0x00ffffff);
    SetBkMode(dc, 1);
    r[0] += 10;
    r[1] += 6;
    r[2] -= 10;
    let t: Vec<u16> = TEXT.lock().unwrap_or_else(|e| e.into_inner()).encode_utf16().collect();
    DrawTextW(dc, t.as_ptr(), t.len() as i32, &mut r, 0x10 | 0x800); // word break, no prefix
    EndPaint(w, &ps);
    0
}

fn font_px() -> i32 {
    std::env::var("VICTORY_OVERLAY_FONT").ok().and_then(|v| v.parse().ok()).unwrap_or(30)
}

/// Start the overlay (once), if this run has one.
pub(crate) fn start() {
    if std::env::var_os("VICTORY_OVERLAY").is_none_or(|v| v != "1") {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        *TEXT.lock().unwrap_or_else(|e| e.into_inner()) = "victory: waiting for the first present".into();
        std::thread::spawn(|| unsafe {
            let name: Vec<u16> = "victory-overlay\0".encode_utf16().collect();
            let c = WndClass { style: 0, proc_, extra: [0; 2], inst: 0, icon: 0, cursor: 0, brush: 0, menu: std::ptr::null(), name: name.as_ptr() };
            RegisterClassW(&c);
            // WS_EX_TOPMOST | TOOLWINDOW | LAYERED | TRANSPARENT | NOACTIVATE; WS_POPUP | WS_VISIBLE.
            let w = CreateWindowExW(0x0808_00a8, name.as_ptr(), name.as_ptr(), 0x9000_0000, 8, 8, font_px() * 60, font_px() * 9, 0, 0, 0, 0);
            if w == 0 {
                crate::log!("host: no overlay window");
                return;
            }
            SetLayeredWindowAttributes(w, 0, 200, 2); // LWA_ALPHA
            WINDOW.store(w, Ordering::Release);
            crate::log!("host: overlay on (VICTORY_OVERLAY=1; unset turns it off)");
            let mut m = [0usize; 6];
            while GetMessageW(&mut m, 0, 0, 0) > 0 {
                DispatchMessageW(&m);
            }
        });
    });
}

/// Show a line (the meter's per-second line).
pub(crate) fn show(line: &str) {
    let w = WINDOW.load(Ordering::Acquire);
    if w == 0 {
        return;
    }
    *TEXT.lock().unwrap_or_else(|e| e.into_inner()) = line.to_string();
    unsafe { InvalidateRect(w, std::ptr::null(), 0) };
}

/// The game's window on the right half of the desktop's work area, where the owner watches runs
/// (`VICTORY_WINDOW=asis` leaves it where the game put it; `VICTORY_WINDOW=<w>x<h>`, for example
/// 1920x1080, gives it a client area of that size at the work area's top left, so a 16:9 picture
/// is not stretched). Asynchronous: the window's own thread moves it when it next reads its
/// messages, so the caller never waits on the game.
pub fn place_game_window(w: usize) {
    crate::hud::set_game_window(w);
    let v = std::env::var("VICTORY_WINDOW").unwrap_or_default();
    if w == 0 || v == "asis" {
        return;
    }
    let mut r = [0i32; 4];
    unsafe {
        if SystemParametersInfoW(0x30, 0, &mut r, 0) == 0 {
            return; // SPI_GETWORKAREA
        }
        if let Some((cw, ch)) = client_size(&v) {
            // The outer size whose client area is cw x ch, from the window's own styles.
            let (style, ex) = (GetWindowLongW(w, -16) as u32, GetWindowLongW(w, -20) as u32);
            let mut o = [0, 0, cw, ch];
            AdjustWindowRectEx(&mut o, style, 0, ex);
            SetWindowPos(w, 0, r[0], r[1], o[2] - o[0], o[3] - o[1], 0x4014);
            return;
        }
        let half = (r[2] - r[0]) / 2;
        // SWP_NOZORDER | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS
        SetWindowPos(w, 0, r[0] + half, r[1], half, r[3] - r[1], 0x4014);
    }
}

/// `<w>x<h>` as a client size (both above 0).
fn client_size(v: &str) -> Option<(i32, i32)> {
    let (a, b) = v.split_once(['x', 'X'])?;
    let (w, h) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

#[cfg(test)]
#[test]
fn a_window_size_is_read_as_width_x_height() {
    assert_eq!(client_size("1920x1080"), Some((1920, 1080)));
    assert_eq!(client_size("2560X1440"), Some((2560, 1440)));
    assert_eq!((client_size("asis"), client_size("0x1080"), client_size("")), (None, None, None));
}
