//! Lightweight native Win32 progress popups and missed-step alerts (`user32` + `gdi32` only).
//!
//! Used by `victory-setup-amd`, `shader-tool`, `xlate`, `gfx::prebuild`, and `victory-native-amd` startup
//! so long-running preparation steps ("Please wait — preparing shaders", "Please wait — building
//! pipelines") give clear visual feedback without adding any launcher or third-party GUI crates.
//!
//! Disabled automatically in unit tests (`cfg!(test)`), when `VICTORY_NO_POPUPS=1`, when `CI` is
//! set, or after calling [`set_disabled(true)`] (for `--no-popup` / headless automation).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Instant;

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn RegisterClassW(c: *const WndClass) -> u16;
    fn CreateWindowExW(
        ex: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: usize,
        menu: usize,
        inst: usize,
        param: usize,
    ) -> usize;
    fn DefWindowProcW(w: usize, m: u32, a: usize, b: isize) -> isize;
    fn GetMessageW(msg: *mut [usize; 6], w: usize, min: u32, max: u32) -> i32;
    fn DispatchMessageW(msg: *const [usize; 6]) -> isize;
    fn PostMessageW(w: usize, m: u32, a: usize, b: isize) -> i32;
    fn PostQuitMessage(code: i32);
    fn DestroyWindow(w: usize) -> i32;
    fn SetTimer(w: usize, id: usize, elapse_ms: u32, proc_: usize) -> usize;
    fn KillTimer(w: usize, id: usize) -> i32;
    fn InvalidateRect(w: usize, r: *const [i32; 4], erase: i32) -> i32;
    fn BeginPaint(w: usize, ps: *mut [u8; 72]) -> usize;
    fn EndPaint(w: usize, ps: *const [u8; 72]) -> i32;
    fn GetClientRect(w: usize, r: *mut [i32; 4]) -> i32;
    fn FillRect(dc: usize, r: *const [i32; 4], brush: usize) -> i32;
    fn DrawTextW(dc: usize, text: *const u16, n: i32, r: *mut [i32; 4], format: u32) -> i32;
    fn SystemParametersInfoW(action: u32, n: u32, p: *mut [i32; 4], f: u32) -> i32;
    fn SetWindowLongPtrW(w: usize, index: i32, val: isize) -> isize;
    fn GetWindowLongPtrW(w: usize, index: i32) -> isize;
    fn MessageBoxW(owner: usize, text: *const u16, caption: *const u16, flags: u32) -> i32;
    fn ShowWindow(w: usize, cmd: i32) -> i32;
    fn LoadIconW(inst: usize, name: usize) -> usize;
    fn LoadCursorW(inst: usize, name: usize) -> usize;
}

#[link(name = "shell32", kind = "raw-dylib")]
extern "system" {
    fn Shell_NotifyIconW(message: u32, data: *const NotifyIconData) -> i32;
}

/// `NOTIFYICONDATAW` (x64, 976 bytes).
#[repr(C)]
struct NotifyIconData {
    size: u32,
    hwnd: usize,
    id: u32,
    flags: u32,
    callback_message: u32,
    icon: usize,
    tip: [u16; 128],
    state: u32,
    state_mask: u32,
    info: [u16; 256],
    version: u32,
    info_title: [u16; 64],
    info_flags: u32,
    guid: [u8; 16],
    balloon_icon: usize,
}

#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn CreateSolidBrush(color: u32) -> usize;
    fn DeleteObject(obj: usize) -> i32;
    fn SetTextColor(dc: usize, c: u32) -> u32;
    fn SetBkMode(dc: usize, m: i32) -> i32;
    fn SelectObject(dc: usize, o: usize) -> usize;
    fn CreateFontW(
        h: i32,
        w: i32,
        esc: i32,
        orient: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strike: u32,
        charset: u32,
        out: u32,
        clip: u32,
        quality: u32,
        pitch: u32,
        face: *const u16,
    ) -> usize;
    fn GetStockObject(i: i32) -> usize;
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

const WM_DESTROY: u32 = 0x0002;
const WM_PAINT: u32 = 0x000F;
const WM_CLOSE: u32 = 0x0010;
const WM_TIMER: u32 = 0x0113;
const GWLP_USERDATA: i32 = -21;
const SPI_GETWORKAREA: u32 = 0x0030;
const TIMER_ID: usize = 1;
const WM_LBUTTONUP: u32 = 0x0202;
const WM_LBUTTONDBLCLK: u32 = 0x0203;
/// The tray icon's messages (WM_APP + 1).
const WM_TRAY: u32 = 0x8001;
const TRAY_ID: u32 = 1;
/// The collapse button's size and its margin from the top-right corner.
const BUTTON: i32 = 24;
const BUTTON_MARGIN: i32 = 10;

// BGR colors (Win32 COLORREF is 0x00BBGGRR).
const COL_BG: u32 = 0x0020_1A18; // #181A20 dark slate
const COL_BORDER: u32 = 0x0044_3A33; // #333A44 subtle frame
const COL_TRACK: u32 = 0x003D_2F2A; // #2A2F3D progress track
const COL_ACCENT: u32 = 0x00F6_823B; // #3B82F6 crisp blue accent
const COL_HEADLINE: u32 = 0x00FF_FFFF; // white
const COL_DETAIL: u32 = 0x00DC_D4CC; // soft light gray
const COL_MUTED: u32 = 0x009E_948B; // muted footer text

const POPUP_W: i32 = 540;
const POPUP_H: i32 = 156;

/// Currently visible progress window HWND (0 when none), so `stills` never captures it.
pub(crate) static WINDOW: AtomicUsize = AtomicUsize::new(0);

static DISABLED_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Explicitly disable (or re-enable) GUI popups for this process (e.g. `--no-popup`).
pub fn set_disabled(disabled: bool) {
    DISABLED_OVERRIDE.store(disabled, Ordering::Release);
}

/// Returns `true` when GUI popups should be suppressed (tests, CI, or explicit opt-out).
pub fn disabled() -> bool {
    if cfg!(test) || DISABLED_OVERRIDE.load(Ordering::Acquire) {
        return true;
    }
    if std::env::var("VICTORY_NO_POPUPS").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        return true;
    }
    if std::env::var_os("CI").is_some() {
        return true;
    }
    false
}

struct State {
    headline: String,
    detail: String,
    done: u64,
    total: u64,
    started: Instant,
}

struct PopupInner {
    hwnd: AtomicUsize,
    closed: AtomicBool,
    tick: AtomicU64,
    last_paint_ms: AtomicU64,
    /// Hidden, with a tray icon in its place.
    in_tray: AtomicBool,
    /// Timer ticks since the tray tooltip was last refreshed.
    tray_ticks: AtomicU64,
    state: Mutex<State>,
}

impl PopupInner {
    fn new(headline: &str, detail: &str) -> Self {
        Self {
            hwnd: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            tick: AtomicU64::new(0),
            last_paint_ms: AtomicU64::new(0),
            in_tray: AtomicBool::new(false),
            tray_ticks: AtomicU64::new(0),
            state: Mutex::new(State {
                headline: headline.to_string(),
                detail: detail.to_string(),
                done: 0,
                total: 0,
                started: Instant::now(),
            }),
        }
    }
}

/// Handle to a non-blocking native progress popup. Closing or dropping it dismisses the window.
pub struct Popup {
    inner: Option<Arc<PopupInner>>,
}

impl Popup {
    /// Opens a centered, non-activating progress popup unless popups are disabled.
    pub fn open(headline: &str, detail: &str) -> Self {
        if disabled() {
            return Self { inner: None };
        }
        let inner = Arc::new(PopupInner::new(headline, detail));
        let thread_inner = Arc::clone(&inner);
        let _ = std::thread::Builder::new()
            .name("victory-progress".into())
            .spawn(move || run_window(thread_inner));
        Self { inner: Some(inner) }
    }

    /// Updates the popup's text and progress bar (`total == 0` shows an animated indeterminate bar).
    pub fn update(&self, headline: &str, detail: &str, done: u64, total: u64) {
        let Some(inner) = &self.inner else { return };
        if inner.closed.load(Ordering::Acquire) {
            return;
        }
        let elapsed_ms = {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.headline.clear();
            st.headline.push_str(headline);
            st.detail.clear();
            st.detail.push_str(detail);
            st.done = done.min(total);
            st.total = total;
            st.started.elapsed().as_millis() as u64
        };
        // Throttle repaints to ~15 Hz so high-throughput loops pay negligible overhead.
        let prev = inner.last_paint_ms.load(Ordering::Relaxed);
        let force = total > 0 && done >= total;
        if force || elapsed_ms.saturating_sub(prev) >= 65 {
            inner.last_paint_ms.store(elapsed_ms, Ordering::Relaxed);
            let hwnd = inner.hwnd.load(Ordering::Acquire);
            if hwnd != 0 {
                unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
            }
        }
    }

    /// Updates only the detail text while keeping the current headline and progress mode.
    pub fn set_detail(&self, detail: &str) {
        let Some(inner) = &self.inner else { return };
        if inner.closed.load(Ordering::Acquire) {
            return;
        }
        {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.detail.clear();
            st.detail.push_str(detail);
        }
        let hwnd = inner.hwnd.load(Ordering::Acquire);
        if hwnd != 0 {
            unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
        }
    }

    /// Dismisses the popup immediately.
    pub fn close(&mut self) {
        if let Some(inner) = self.inner.take() {
            inner.closed.store(true, Ordering::Release);
            let hwnd = inner.hwnd.load(Ordering::Acquire);
            if hwnd != 0 {
                unsafe { PostMessageW(hwnd, WM_CLOSE, 0, 0) };
            }
        }
    }
}

impl Drop for Popup {
    fn drop(&mut self) {
        self.close();
    }
}

static STARTUP_POPUP: Mutex<Option<Popup>> = Mutex::new(None);

/// Opens (or replaces) the process-wide startup popup shown before the first game frame presents.
pub fn startup_open(headline: &str, detail: &str) {
    if disabled() {
        return;
    }
    let mut g = STARTUP_POPUP.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some(Popup::open(headline, detail));
}

/// Closes the process-wide startup popup if it is open (called on first present or early stop).
pub fn close_startup() {
    let mut g = STARTUP_POPUP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut p) = g.take() {
        p.close();
    }
}

/// Shows an unmistakable error alert (always written to stderr; also shown in a Win32 dialog
/// unless popups are disabled) so missed setup steps are obvious even when launched directly.
pub fn alert_error(title: &str, body: &str) {
    eprintln!("\n=== {title} ===\n{body}\n");
    if disabled() {
        return;
    }
    let title_w = wide(title);
    let body_w = wide(body);
    // MB_OK (0) | MB_ICONWARNING (0x30) | MB_TOPMOST (0x40000)
    unsafe {
        MessageBoxW(0, body_w.as_ptr(), title_w.as_ptr(), 0x0004_0030);
    }
}

/// Formats a compact progress summary line (`"1,234 / 5,000 (25%) — 14s"`).
pub fn format_progress(what: &str, done: u64, total: u64, elapsed_secs: u64) -> String {
    if total == 0 {
        return format!("{what} — {} elapsed", format_duration(elapsed_secs));
    }
    let clamped = done.min(total);
    let pct = ((clamped as u128 * 100) / (total as u128)) as u64;
    format!(
        "{what}: {clamped} / {total} ({pct}%) — {}",
        format_duration(elapsed_secs)
    )
}

/// Formats seconds cleanly (`"14s"` or `"2m 05s"`).
pub fn format_duration(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m {:02}s", secs / 60, secs % 60)
    }
}

/// Computes the filled pixel span `[left, right)` inside a bar of width `track_w`.
fn bar_span(done: u64, total: u64, tick: u64, track_w: i32) -> (i32, i32) {
    if track_w <= 0 {
        return (0, 0);
    }
    if total > 0 {
        let clamped = done.min(total);
        let fill = ((clamped as u128 * track_w as u128) / (total as u128)) as i32;
        return (0, fill.clamp(0, track_w));
    }
    // Smooth bouncing indeterminate bar (pill width = 28% of track).
    let pill = (track_w * 28 / 100).max(36).min(track_w);
    let travel = (track_w - pill).max(1) as u64;
    let period = travel * 2;
    let step = (tick * 9) % period;
    let pos = if step <= travel { step } else { period - step } as i32;
    (pos, (pos + pill).min(track_w))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn run_window(inner: Arc<PopupInner>) {
    static CLASS_ONCE: Once = Once::new();
    let class_name = wide("victory-progress-popup");
    CLASS_ONCE.call_once(|| unsafe {
        let wc = WndClass {
            style: 0,
            proc_: wnd_proc,
            extra: [0; 2],
            inst: 0,
            icon: 0,
            cursor: LoadCursorW(0, 32512), // IDC_ARROW
            brush: 0,
            menu: std::ptr::null(),
            name: class_name.as_ptr(),
        };
        RegisterClassW(&wc);
    });

    if inner.closed.load(Ordering::Acquire) {
        return;
    }

    // Center horizontally in the upper-middle of the primary work area.
    let mut work = [0i32; 4];
    let (x, y) = unsafe {
        if SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work, 0) != 0 {
            let cx = work[0] + ((work[2] - work[0] - POPUP_W) / 2).max(16);
            let cy = work[1] + ((work[3] - work[1] - POPUP_H) / 3).max(24);
            (cx, cy)
        } else {
            (120, 120)
        }
    };

    let title_w = wide("Native-Runtime");
    // WS_EX_TOPMOST (0x8) | WS_EX_TOOLWINDOW (0x80) | WS_EX_NOACTIVATE (0x0800_0000)
    // WS_POPUP (0x8000_0000) | WS_VISIBLE (0x1000_0000)
    let hwnd = unsafe {
        CreateWindowExW(
            0x0800_0088,
            class_name.as_ptr(),
            title_w.as_ptr(),
            0x9000_0000,
            x,
            y,
            POPUP_W,
            POPUP_H,
            0,
            0,
            0,
            0,
        )
    };
    if hwnd == 0 {
        return;
    }

    // Transfer one Arc reference into GWLP_USERDATA; reclaimed on WM_DESTROY.
    let raw = Arc::into_raw(Arc::clone(&inner)) as isize;
    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw);
    }
    inner.hwnd.store(hwnd, Ordering::Release);
    WINDOW.store(hwnd, Ordering::Release);

    if inner.closed.load(Ordering::Acquire) {
        unsafe { DestroyWindow(hwnd) };
    } else {
        unsafe {
            SetTimer(hwnd, TIMER_ID, 50, 0);
            InvalidateRect(hwnd, std::ptr::null(), 0);
        }
    }

    let mut msg = [0usize; 6];
    unsafe {
        while GetMessageW(&mut msg, 0, 0, 0) > 0 {
            DispatchMessageW(&msg);
        }
    }

    let _ = WINDOW.compare_exchange(hwnd, 0, Ordering::AcqRel, Ordering::Relaxed);
    inner.hwnd.store(0, Ordering::Release);
}

/// The collapse button's rectangle in a client area `width` wide.
fn button_rect(width: i32) -> [i32; 4] {
    [width - BUTTON_MARGIN - BUTTON, BUTTON_MARGIN, width - BUTTON_MARGIN, BUTTON_MARGIN + BUTTON]
}

/// The tray tooltip: the headline and progress, cut to the tooltip's 127 characters.
fn tray_tip(headline: &str, detail: &str) -> [u16; 128] {
    let text = if detail.is_empty() { headline.to_string() } else { format!("{headline}\n{detail}") };
    let mut tip = [0u16; 128];
    for (i, c) in text.encode_utf16().take(127).enumerate() {
        tip[i] = c;
    }
    tip
}

fn tray_data(w: usize, tip: [u16; 128]) -> NotifyIconData {
    NotifyIconData {
        size: std::mem::size_of::<NotifyIconData>() as u32,
        hwnd: w,
        id: TRAY_ID,
        flags: 1 | 2 | 4, // NIF_MESSAGE | NIF_ICON | NIF_TIP
        callback_message: WM_TRAY,
        icon: miami_icon(),
        tip,
        state: 0,
        state_mask: 0,
        info: [0; 256],
        version: 0,
        info_title: [0; 64],
        info_flags: 0,
        guid: [0; 16],
        balloon_icon: 0,
    }
}

fn current_tip(inner: &PopupInner) -> [u16; 128] {
    let st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    tray_tip(&st.headline, &st.detail)
}

/// Hide the popup and put its icon in the tray (the work goes on).
unsafe fn collapse(w: usize, inner: &PopupInner) {
    if inner.in_tray.swap(true, Ordering::AcqRel) {
        return;
    }
    if Shell_NotifyIconW(0, &tray_data(w, current_tip(inner))) == 0 {
        inner.in_tray.store(false, Ordering::Release); // no tray: stay on screen
        return;
    }
    ShowWindow(w, 0); // SW_HIDE
}

/// Take the icon out of the tray and show the popup again.
unsafe fn restore(w: usize, inner: &PopupInner) {
    if !inner.in_tray.swap(false, Ordering::AcqRel) {
        return;
    }
    Shell_NotifyIconW(2, &tray_data(w, [0; 128])); // NIM_DELETE
    ShowWindow(w, 4); // SW_SHOWNOACTIVATE
    InvalidateRect(w, std::ptr::null(), 0);
}

/// The tray icon: a synthwave sun (gold to hot pink, cut by widening bands toward its base) over a
/// cyan horizon, at the small-icon size. Made once.
fn miami_icon() -> usize {
    static ICON: AtomicUsize = AtomicUsize::new(0);
    let made = ICON.load(Ordering::Acquire);
    if made != 0 {
        return made;
    }
    let size = unsafe { GetSystemMetrics(49) }.clamp(16, 64); // SM_CXSMICON
    let pixels = miami_pixels(size);
    let icon = unsafe {
        let info = IconBitmapInfo { size: 40, width: size, height: -size, planes: 1, bits: 32, rest: [0; 6] };
        let mut bits: *mut u32 = std::ptr::null_mut();
        let color = CreateDIBSection(0, (&info as *const IconBitmapInfo).cast(), 0, &mut bits, 0, 0);
        if color == 0 || bits.is_null() {
            return LoadIconW(0, 32512); // IDI_APPLICATION
        }
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits, pixels.len());
        let mask_bits = vec![0u8; (size as usize).div_ceil(16) * 2 * size as usize];
        let mask = CreateBitmap(size, size, 1, 1, mask_bits.as_ptr());
        let ii = IconInfo { is_icon: 1, hot_x: 0, hot_y: 0, mask, color };
        let icon = CreateIconIndirect(&ii);
        DeleteObject(color);
        DeleteObject(mask);
        if icon == 0 { LoadIconW(0, 32512) } else { icon }
    };
    ICON.store(icon, Ordering::Release);
    icon
}

/// The icon's pixels, premultiplied 0xAARRGGBB, top row first.
fn miami_pixels(size: i32) -> Vec<u32> {
    let s = size as f64;
    let (cx, cy, r) = (s / 2.0, s * 0.47, s * 0.40);
    let horizon = (s * 0.84).round();
    let line = (s / 16.0).max(1.0);
    let lerp = |a: [f64; 3], b: [f64; 3], t: f64| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0));
    let (gold, pink, cyan) = ([255.0, 209.0, 102.0], [255.0, 46.0, 151.0], [45.0, 226.0, 230.0]);
    let mut out = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            let mut a = 0.0;
            let mut c = [0.0; 3];
            // The sun: edge coverage from the distance to its circle; above the horizon only.
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let cover = (r - d + 0.5).clamp(0.0, 1.0);
            if cover > 0.0 && py < horizon - line {
                // Bands in the lower half, wider toward the horizon.
                // Four gaps across the lower half, each thicker than the last (at least a pixel).
                let t = (py - cy) / r;
                let cut = [(0.12, 0.06), (0.34, 0.09), (0.56, 0.12), (0.78, 0.15)]
                    .iter()
                    .any(|&(at, thick)| (t - at).abs() * r < (thick * r).max(1.0) / 2.0);
                if !cut {
                    a = cover;
                    c = lerp(gold, pink, (py - (cy - r)) / (2.0 * r));
                }
            }
            // The horizon line in cyan, full width.
            if py >= horizon - line && py < horizon {
                a = 1.0;
                c = cyan;
            }
            let a8 = (a * 255.0).round() as u32;
            let ch = |v: f64| ((v * a).round() as u32).min(255);
            out.push(a8 << 24 | ch(c[0]) << 16 | ch(c[1]) << 8 | ch(c[2]));
        }
    }
    out
}

#[repr(C)]
struct IconBitmapInfo {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bits: u16,
    rest: [u32; 6],
}

#[repr(C)]
struct IconInfo {
    is_icon: i32,
    hot_x: u32,
    hot_y: u32,
    mask: usize,
    color: usize,
}

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn GetSystemMetrics(i: i32) -> i32;
    fn CreateIconIndirect(ii: *const IconInfo) -> usize;
}

#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn CreateDIBSection(dc: usize, info: *const std::ffi::c_void, usage: u32, bits: *mut *mut u32, section: usize, offset: u32) -> usize;
    fn CreateBitmap(w: i32, h: i32, planes: u32, bits: u32, data: *const u8) -> usize;
}

unsafe extern "system" fn wnd_proc(w: usize, m: u32, a: usize, b: isize) -> isize {
    let inner_of = |w: usize| (GetWindowLongPtrW(w, GWLP_USERDATA) as *const PopupInner).as_ref();
    match m {
        WM_LBUTTONUP => {
            let (x, y) = ((b & 0xffff) as i16 as i32, ((b >> 16) & 0xffff) as i16 as i32);
            let mut rc = [0i32; 4];
            GetClientRect(w, &mut rc);
            let r = button_rect(rc[2]);
            if x >= r[0] && x < r[2] && y >= r[1] && y < r[3] {
                if let Some(inner) = inner_of(w) {
                    collapse(w, inner);
                }
            }
            0
        }
        WM_TRAY => {
            let event = (b & 0xffff) as u32;
            if event == WM_LBUTTONUP || event == WM_LBUTTONDBLCLK {
                if let Some(inner) = inner_of(w) {
                    restore(w, inner);
                }
            }
            0
        }
        WM_TIMER => {
            let ptr = GetWindowLongPtrW(w, GWLP_USERDATA) as *const PopupInner;
            if !ptr.is_null() {
                let inner = &*ptr;
                if inner.closed.load(Ordering::Acquire) {
                    KillTimer(w, TIMER_ID);
                    DestroyWindow(w);
                    return 0;
                }
                // In the tray: the tooltip follows the progress once a second.
                if inner.in_tray.load(Ordering::Acquire) {
                    if inner.tray_ticks.fetch_add(1, Ordering::Relaxed) % 20 == 19 {
                        let mut d = tray_data(w, current_tip(inner));
                        d.flags = 4; // NIF_TIP
                        Shell_NotifyIconW(1, &d); // NIM_MODIFY
                    }
                    return 0;
                }
                let is_indeterminate = inner
                    .state
                    .lock()
                    .map(|s| s.total == 0)
                    .unwrap_or(true);
                if is_indeterminate {
                    inner.tick.fetch_add(1, Ordering::Relaxed);
                    InvalidateRect(w, std::ptr::null(), 0);
                }
            }
            0
        }
        WM_CLOSE => {
            KillTimer(w, TIMER_ID);
            DestroyWindow(w);
            0
        }
        WM_DESTROY => {
            KillTimer(w, TIMER_ID);
            let ptr = SetWindowLongPtrW(w, GWLP_USERDATA, 0) as *const PopupInner;
            if !ptr.is_null() {
                let inner = Arc::from_raw(ptr);
                if inner.in_tray.swap(false, Ordering::AcqRel) {
                    Shell_NotifyIconW(2, &tray_data(w, [0; 128])); // the icon leaves with the popup
                }
                inner.closed.store(true, Ordering::Release);
                inner.hwnd.store(0, Ordering::Release);
            }
            let _ = WINDOW.compare_exchange(w, 0, Ordering::AcqRel, Ordering::Relaxed);
            PostQuitMessage(0);
            0
        }
        WM_PAINT => {
            let mut ps = [0u8; 72];
            let dc = BeginPaint(w, &mut ps);
            paint(w, dc);
            EndPaint(w, &ps);
            0
        }
        _ => DefWindowProcW(w, m, a, b),
    }
}

unsafe fn paint(w: usize, dc: usize) {
    let mut rc = [0i32; 4];
    GetClientRect(w, &mut rc);
    let width = rc[2];
    let height = rc[3];

    // Background + 1px border + 4px top accent stripe.
    let bg_brush = CreateSolidBrush(COL_BG);
    let border_brush = CreateSolidBrush(COL_BORDER);
    let track_brush = CreateSolidBrush(COL_TRACK);
    let accent_brush = CreateSolidBrush(COL_ACCENT);

    FillRect(dc, &rc, border_brush);
    let inner_rc = [1, 1, width - 1, height - 1];
    FillRect(dc, &inner_rc, bg_brush);
    let stripe = [1, 1, width - 1, 5];
    FillRect(dc, &stripe, accent_brush);

    let ptr = GetWindowLongPtrW(w, GWLP_USERDATA) as *const PopupInner;
    let (headline, detail, done, total, tick) = if !ptr.is_null() {
        let inner = &*ptr;
        let st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.headline.clone(),
            st.detail.clone(),
            st.done,
            st.total,
            inner.tick.load(Ordering::Relaxed),
        )
    } else {
        ("Please wait...".into(), String::new(), 0, 0, 0)
    };

    static FONT_HEAD: AtomicUsize = AtomicUsize::new(0);
    static FONT_BODY: AtomicUsize = AtomicUsize::new(0);
    static FONT_FOOT: AtomicUsize = AtomicUsize::new(0);
    if FONT_HEAD.load(Ordering::Relaxed) == 0 {
        let face = wide("Segoe UI");
        FONT_HEAD.store(
            CreateFontW(-20, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()),
            Ordering::Relaxed,
        );
        FONT_BODY.store(
            CreateFontW(-14, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()),
            Ordering::Relaxed,
        );
        FONT_FOOT.store(
            CreateFontW(-12, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()),
            Ordering::Relaxed,
        );
    }

    SetBkMode(dc, 1); // TRANSPARENT
    let fallback = GetStockObject(17);

    // Headline
    let fh = FONT_HEAD.load(Ordering::Relaxed);
    SelectObject(dc, if fh != 0 { fh } else { fallback });
    SetTextColor(dc, COL_HEADLINE);
    let mut head_rc = [20, 18, width - 20 - BUTTON - BUTTON_MARGIN, 48];
    let head_u16: Vec<u16> = headline.encode_utf16().collect();
    DrawTextW(dc, head_u16.as_ptr(), head_u16.len() as i32, &mut head_rc, 0x8820); // DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS

    // Detail line
    let fb = FONT_BODY.load(Ordering::Relaxed);
    SelectObject(dc, if fb != 0 { fb } else { fallback });
    SetTextColor(dc, COL_DETAIL);
    let mut det_rc = [20, 52, width - 20, 76];
    let det_u16: Vec<u16> = detail.encode_utf16().collect();
    DrawTextW(dc, det_u16.as_ptr(), det_u16.len() as i32, &mut det_rc, 0x8820);

    // Progress bar track + fill
    let track_l = 20;
    let track_r = width - 20;
    let track_t = 88;
    let track_b = 104;
    let track_rc = [track_l, track_t, track_r, track_b];
    FillRect(dc, &track_rc, track_brush);
    let (fl, fr) = bar_span(done, total, tick, track_r - track_l);
    if fr > fl {
        let fill_rc = [track_l + fl, track_t, track_l + fr, track_b];
        FillRect(dc, &fill_rc, accent_brush);
    }

    // The collapse button: a dash on the track color.
    let br = button_rect(width);
    FillRect(dc, &br, track_brush);
    let dash_w = BUTTON / 2;
    let dash = [br[0] + (BUTTON - dash_w) / 2, br[1] + BUTTON / 2 - 1, br[0] + (BUTTON + dash_w) / 2, br[1] + BUTTON / 2 + 1];
    let dash_brush = CreateSolidBrush(COL_DETAIL);
    FillRect(dc, &dash, dash_brush);
    DeleteObject(dash_brush);

    // Subtle footer
    let ff = FONT_FOOT.load(Ordering::Relaxed);
    SelectObject(dc, if ff != 0 { ff } else { fallback });
    SetTextColor(dc, COL_MUTED);
    let mut foot_rc = [20, 118, width - 20, height - 10];
    let foot_txt = if total > 0 {
        let pct = ((done.min(total) as u128 * 100) / (total as u128)) as u64;
        format!("Native-Runtime — {pct}% complete (closes automatically; – sends it to the tray)")
    } else {
        "Native-Runtime — working (closes automatically; – sends it to the tray)".to_string()
    };
    let foot_u16: Vec<u16> = foot_txt.encode_utf16().collect();
    DrawTextW(dc, foot_u16.as_ptr(), foot_u16.len() as i32, &mut foot_rc, 0x8820);

    DeleteObject(bg_brush);
    DeleteObject(border_brush);
    DeleteObject(track_brush);
    DeleteObject(accent_brush);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popups_stay_disabled_during_tests() {
        assert!(disabled());
        let mut p = Popup::open("Please wait", "Testing");
        p.update("Please wait", "Halfway", 5, 10);
        p.set_detail("Almost done");
        p.close();
        assert_eq!(WINDOW.load(Ordering::Acquire), 0);
    }

    #[test]
    fn the_tray_record_has_windows_size_and_a_cut_tip() {
        assert_eq!(std::mem::size_of::<NotifyIconData>(), 976);
        let tip = tray_tip(&"x".repeat(200), "");
        assert_eq!((tip[126], tip[127]), (u16::from(b'x'), 0));
        let tip = tray_tip("Please wait", "Packing");
        assert_eq!(String::from_utf16_lossy(&tip[..19]), "Please wait\nPacking");
    }

    #[test]
    fn the_icon_has_a_sun_a_horizon_and_clear_corners() {
        for size in [16, 24, 32] {
            let p = miami_pixels(size);
            assert_eq!(p.len(), (size * size) as usize);
            assert_eq!(p[0] >> 24, 0, "top-left corner is clear at {size}");
            let mid = p[(size / 4 * size + size / 2) as usize];
            assert_eq!(mid >> 24, 255, "the sun's upper middle is solid at {size}");
            let horizon = (size as f64 * 0.84).round() as i32 - 1;
            assert_eq!(p[(horizon * size) as usize] & 0x00ff_ffff, 0x2de2e6, "a cyan horizon at {size}");
        }
    }

    /// Writes the icon, 8x enlarged over grey, to `miami-icon.bmp` in the temp folder.
    #[test]
    #[ignore]
    fn write_the_icon_to_look_at() {
        let (n, k) = (32, 8);
        let p = miami_pixels(n);
        let s = n * k;
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(54 + (s * s * 4) as u32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&s.to_le_bytes());
        out.extend_from_slice(&(-s).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]);
        for y in 0..s {
            for x in 0..s {
                let c = p[((y / k) * n + x / k) as usize];
                let a = c >> 24;
                let ch = |sh: u32| ((c >> sh & 0xff) + 0x30 * (255 - a) / 255) as u8;
                out.extend_from_slice(&[ch(0), ch(8), ch(16), 255]);
            }
        }
        std::fs::write(std::env::temp_dir().join("miami-icon.bmp"), out).unwrap();
    }

    #[test]
    fn format_progress_and_duration_behave() {
        assert_eq!(format_duration(0), "0s");
        assert_eq!(format_duration(59), "59s");
        assert_eq!(format_duration(65), "1m 05s");
        assert_eq!(
            format_progress("Translating shaders", 25, 100, 12),
            "Translating shaders: 25 / 100 (25%) — 12s"
        );
        assert_eq!(
            format_progress("Translating shaders", 150, 100, 61),
            "Translating shaders: 100 / 100 (100%) — 1m 01s"
        );
        assert_eq!(
            format_progress("Extracting shaders", 0, 0, 8),
            "Extracting shaders — 8s elapsed"
        );
    }

    #[test]
    fn bar_span_clamps_determinate_and_animates_indeterminate() {
        assert_eq!(bar_span(0, 100, 0, 500), (0, 0));
        assert_eq!(bar_span(50, 100, 0, 500), (0, 250));
        assert_eq!(bar_span(200, 100, 0, 500), (0, 500));
        let (l0, r0) = bar_span(0, 0, 0, 500);
        let (l1, r1) = bar_span(0, 0, 10, 500);
        assert!(l0 >= 0 && r0 <= 500 && r0 > l0);
        assert!(l1 >= 0 && r1 <= 500 && r1 > l1);
        assert_ne!(l0, l1);
    }
}
