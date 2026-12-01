//! The performance HUD: a small translucent panel over the game's top-left corner with the frame
//! rate, the card's and the processor's load, and memory use against its limits (card memory
//! against Windows' budget for this process, system memory against the PC's). In every build
//! profile; F9 shows and hides it (`VICTORY_HUD_KEY=F1`..`F24` or a virtual-key number picks
//! another key, `VICTORY_HUD=1` starts with it shown).
//!
//! A layered, click-through, never-focused window of its own, so nothing is drawn into the
//! game's frames and stills leave it out. It follows the game's window, hides while another
//! application is in front, and repaints twice a second while shown; hidden, it costs one key
//! poll every 50 ms.
//!
//! Sources: frames per second from the game's presents (native frames: this runtime makes no
//! frames of its own; frames a driver inserts after our present are not visible from inside the
//! process); card load from Windows' GPU engine counters (3D engines, as Task Manager shows);
//! processor load from Windows' processor times; card memory from DXGI, fed by mem each second
//! (`card_memory`); system memory from Windows' memory status.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn RegisterClassW(c: *const WndClass) -> u16;
    fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: usize, menu: usize, inst: usize, p: usize) -> usize;
    fn DefWindowProcW(w: usize, m: u32, a: usize, b: isize) -> isize;
    fn PeekMessageW(msg: *mut [usize; 6], w: usize, min: u32, max: u32, remove: u32) -> i32;
    fn DispatchMessageW(msg: *const [usize; 6]) -> isize;
    fn ShowWindow(w: usize, cmd: i32) -> i32;
    fn ShowWindowAsync(w: usize, cmd: i32) -> i32;
    fn UpdateLayeredWindow(w: usize, dst: usize, pt: *const [i32; 2], size: *const [i32; 2], src: usize, src_pt: *const [i32; 2], key: u32, blend: *const [u8; 4], flags: u32) -> i32;
    fn GetAsyncKeyState(vk: i32) -> i16;
    fn GetForegroundWindow() -> usize;
    fn GetWindowThreadProcessId(w: usize, pid: *mut u32) -> u32;
    fn GetClientRect(w: usize, r: *mut [i32; 4]) -> i32;
    fn ClientToScreen(w: usize, p: *mut [i32; 2]) -> i32;
    fn IsIconic(w: usize) -> i32;
    fn IsWindow(w: usize) -> i32;
    fn GetDC(w: usize) -> usize;
    fn ReleaseDC(w: usize, dc: usize) -> i32;
    fn FillRect(dc: usize, r: *const [i32; 4], brush: usize) -> i32;
}
#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn CreateCompatibleDC(dc: usize) -> usize;
    fn CreateDIBSection(dc: usize, info: *const std::ffi::c_void, usage: u32, bits: *mut *mut u32, section: usize, offset: u32) -> usize;
    fn SelectObject(dc: usize, o: usize) -> usize;
    fn DeleteObject(o: usize) -> i32;
    fn CreateSolidBrush(c: u32) -> usize;
    fn SetTextColor(dc: usize, c: u32) -> u32;
    fn SetBkMode(dc: usize, m: i32) -> i32;
    fn TextOutW(dc: usize, x: i32, y: i32, s: *const u16, n: i32) -> i32;
    fn GetTextExtentPoint32W(dc: usize, s: *const u16, n: i32, size: *mut [i32; 2]) -> i32;
    fn CreateFontW(h: i32, w: i32, esc: i32, orient: i32, weight: i32, italic: u32, underline: u32, strike: u32, charset: u32, out: u32, clip: u32, quality: u32, pitch: u32, face: *const u16) -> usize;
    fn GdiFlush() -> i32;
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetCurrentProcessId() -> u32;
    fn GetProcessTimes(p: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GlobalMemoryStatusEx(m: *mut MemoryStatus) -> i32;
    fn K32GetProcessMemoryInfo(p: isize, c: *mut ProcessMemory, cb: u32) -> i32;
}
#[link(name = "pdh", kind = "raw-dylib")]
extern "system" {
    fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut isize) -> u32;
    fn PdhAddEnglishCounterW(query: isize, path: *const u16, user: usize, counter: *mut isize) -> u32;
    fn PdhCollectQueryData(query: isize) -> u32;
    fn PdhGetFormattedCounterArrayW(counter: isize, format: u32, size: *mut u32, count: *mut u32, items: *mut u8) -> u32;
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

#[repr(C)]
struct BitmapInfo {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bits: u16,
    compression: u32,
    image_size: u32,
    x_ppm: i32,
    y_ppm: i32,
    used: u32,
    important: u32,
    colors: [u32; 1],
}

#[repr(C)]
#[derive(Default)]
struct MemoryStatus {
    length: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page: u64,
    avail_page: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended: u64,
}

#[repr(C)]
#[derive(Default)]
struct ProcessMemory {
    cb: u32,
    faults: u32,
    peak_working_set: usize,
    working_set: usize,
    quota_peak_paged: usize,
    quota_paged: usize,
    quota_peak_nonpaged: usize,
    quota_nonpaged: usize,
    pagefile: usize,
    peak_pagefile: usize,
    private: usize,
}

/// The HUD's window, 0 while there is none (stills leave it out).
pub(crate) static WINDOW: AtomicUsize = AtomicUsize::new(0);
/// The game's window, as gfx found it (0 before the device is made).
static GAME: AtomicUsize = AtomicUsize::new(0);
static SHOWN: AtomicBool = AtomicBool::new(false);
static CARD_USAGE: AtomicU64 = AtomicU64::new(0);
static CARD_BUDGET: AtomicU64 = AtomicU64::new(0);
static CARD_SHARED: AtomicU64 = AtomicU64::new(0);
static CARD_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Frame times (when, ms) of the last 10 s, recorded while the HUD is shown.
static FRAMES: Mutex<VecDeque<(Instant, f64)>> = Mutex::new(VecDeque::new());

/// The game's window: the HUD sits over its client area's top left.
pub(crate) fn set_game_window(w: usize) {
    GAME.store(w, Ordering::Release);
}

/// Immediately hide the HUD window during shutdown (non-blocking across threads).
pub(crate) fn hide() {
    let w = WINDOW.load(Ordering::Acquire);
    if w != 0 {
        unsafe { ShowWindowAsync(w, 0) };
    }
}

/// The card's memory as DXGI reports it for this process (bytes): local use and budget, shared
/// use. From mem's budget thread each second.
pub fn card_memory(usage: u64, budget: u64, shared: u64) {
    CARD_USAGE.store(usage, Ordering::Relaxed);
    CARD_BUDGET.store(budget, Ordering::Relaxed);
    CARD_SHARED.store(shared, Ordering::Relaxed);
}

/// The card's own memory (bytes), once from the adapter's description.
pub fn card_total(bytes: u64) {
    CARD_TOTAL.store(bytes, Ordering::Relaxed);
}

/// One present's frame time (ms), from the meter. Kept only while the HUD is shown.
pub(crate) fn frame(ms: f64) {
    if !SHOWN.load(Ordering::Relaxed) || !ms.is_finite() {
        return;
    }
    let now = Instant::now();
    let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    while f.front().is_some_and(|x| now - x.0 > Duration::from_secs(10)) || f.len() >= 4096 {
        f.pop_front();
    }
    f.push_back((now, ms));
}

/// The toggle key: `VICTORY_HUD_KEY` as F1..F24 or a virtual-key number (decimal or 0x hex); F9.
fn key() -> i32 {
    let v = std::env::var("VICTORY_HUD_KEY").unwrap_or_default();
    let v = v.trim();
    if let Some(n) = v.strip_prefix(['F', 'f']).and_then(|n| n.parse::<i32>().ok()).filter(|n| (1..=24).contains(n)) {
        return 0x6f + n;
    }
    if let Some(h) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        if let Ok(n) = i32::from_str_radix(h, 16) {
            return n;
        }
    }
    v.parse().ok().filter(|n| (1..=0xfe).contains(n)).unwrap_or(0x78)
}

/// Start the HUD's thread (once): hidden until the key, or shown with `VICTORY_HUD=1`.
pub(crate) fn start() {
    if std::env::var_os("VICTORY_HUD").is_some_and(|v| v == "0") {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let vk = key();
        let on = std::env::var_os("VICTORY_HUD").is_some_and(|v| v == "1");
        std::thread::Builder::new().name("victory-hud".into()).spawn(move || run(vk, on)).ok();
    });
}

unsafe extern "system" fn proc_(w: usize, m: u32, a: usize, b: isize) -> isize {
    DefWindowProcW(w, m, a, b)
}

fn run(vk: i32, mut on: bool) {
    let name: Vec<u16> = "victory-hud\0".encode_utf16().collect();
    let w = unsafe {
        let c = WndClass { style: 0, proc_, extra: [0; 2], inst: 0, icon: 0, cursor: 0, brush: 0, menu: std::ptr::null(), name: name.as_ptr() };
        RegisterClassW(&c);
        // WS_EX_TOPMOST | TOOLWINDOW | LAYERED | TRANSPARENT | NOACTIVATE; WS_POPUP, not yet visible.
        CreateWindowExW(0x0808_00a8, name.as_ptr(), name.as_ptr(), 0x8000_0000, 0, 0, 1, 1, 0, 0, 0, 0)
    };
    if w == 0 {
        crate::log!("hud: no window; the HUD is off");
        return;
    }
    WINDOW.store(w, Ordering::Release);
    crate::log!("hud: {} shows and hides the performance HUD (VICTORY_HUD_KEY: another key)", key_name(vk));
    let mut was_down = false;
    let mut visible = false;
    let mut probe = Probe::default();
    let mut painter = Painter::default();
    let mut next = Instant::now();
    loop {
        if crate::is_closing() {
            if visible {
                unsafe { ShowWindow(w, 0) };
            }
            return;
        }
        let mut m = [0usize; 6];
        while unsafe { PeekMessageW(&mut m, 0, 0, 0, 1) } > 0 {
            unsafe { DispatchMessageW(&m) };
        }
        let game = GAME.load(Ordering::Acquire);
        let alive = game != 0 && unsafe { IsWindow(game) } != 0;
        let front = alive && game_in_front(game);
        let down = unsafe { GetAsyncKeyState(vk) } < 0;
        if down && !was_down && front {
            on = !on;
            crate::log!("hud: {}", if on { "shown" } else { "hidden" });
            next = Instant::now();
        }
        was_down = down;
        SHOWN.store(on, Ordering::Relaxed);
        let want = on && front && alive && unsafe { IsIconic(game) } == 0;
        if want && Instant::now() >= next {
            next = Instant::now() + Duration::from_millis(500);
            let s = probe.sample();
            let mut r = [0i32; 4];
            let mut at = [0i32; 2];
            unsafe {
                GetClientRect(game, &mut r);
                ClientToScreen(game, &mut at);
            }
            painter.paint(w, &s, at, r[3] - r[1]);
            if !visible {
                unsafe { ShowWindow(w, 4) }; // SW_SHOWNOACTIVATE
                visible = true;
            }
        } else if !want && visible {
            unsafe { ShowWindow(w, 0) };
            visible = false;
            if !on {
                FRAMES.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn key_name(vk: i32) -> String {
    if (0x70..=0x87).contains(&vk) { format!("F{}", vk - 0x6f) } else { format!("key {vk:#x}") }
}

/// The game's window or another of this process's windows is in front.
fn game_in_front(game: usize) -> bool {
    let f = unsafe { GetForegroundWindow() };
    if f == 0 {
        return false;
    }
    if f == game {
        return true;
    }
    let mut pid = 0;
    unsafe { GetWindowThreadProcessId(f, &mut pid) };
    pid == unsafe { GetCurrentProcessId() }
}

/// One reading of everything the panel shows. NaN: not known (yet).
#[derive(Default)]
struct Sample {
    fps: f64,
    frame_ms: f64,
    low_1pct: f64,
    gpu: f64,
    gpu_game: f64,
    vram: u64,
    vram_budget: u64,
    vram_shared: u64,
    vram_total: u64,
    cpu: f64,
    cpu_game: f64,
    threads: u32,
    ram_game: u64,
    ram_used: u64,
    ram_total: u64,
    commit_used: u64,
    commit_limit: u64,
}

#[derive(Default)]
struct Probe {
    /// (idle, kernel, user) system times and the process's processor time, 100 ns units.
    last_cpu: Option<(u64, u64, u64, u64, Instant)>,
    gpu: Option<Gpu>,
    gpu_failed: bool,
}

struct Gpu {
    query: isize,
    counter: isize,
    pid_tag: String,
    buf: Vec<u64>,
}

impl Gpu {
    fn open() -> Option<Gpu> {
        let (mut q, mut c) = (0isize, 0isize);
        let path: Vec<u16> = "\\GPU Engine(*engtype_3D)\\Utilization Percentage\0".encode_utf16().collect();
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 || PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) != 0 {
                return None;
            }
            PdhCollectQueryData(q);
        }
        Some(Gpu { query: q, counter: c, pid_tag: format!("pid_{}_", unsafe { GetCurrentProcessId() }), buf: Vec::new() })
    }

    /// (all processes, this process) 3D-engine load in percent, summed over engines, at most 100.
    fn read(&mut self) -> Option<(f64, f64)> {
        const MORE_DATA: u32 = 0x8000_07d2;
        unsafe {
            if PdhCollectQueryData(self.query) != 0 {
                return None;
            }
            let (mut size, mut count) = (0u32, 0u32);
            let r = PdhGetFormattedCounterArrayW(self.counter, 0x200, &mut size, &mut count, std::ptr::null_mut());
            if r != MORE_DATA || size == 0 {
                return None;
            }
            // u64 storage keeps the items (pointer, status, double) aligned.
            self.buf.resize((size as usize).div_ceil(8), 0);
            if PdhGetFormattedCounterArrayW(self.counter, 0x200, &mut size, &mut count, self.buf.as_mut_ptr().cast()) != 0 {
                return None;
            }
            let (mut all, mut ours) = (0.0, 0.0);
            let items = self.buf.as_ptr().cast::<u8>();
            for i in 0..count as usize {
                let item = items.add(i * 24);
                let name = *(item as *const *const u16);
                let status = *(item.add(8) as *const u32);
                let v = *(item.add(16) as *const f64);
                if status > 1 || !v.is_finite() {
                    continue; // neither PDH_CSTATUS_VALID_DATA nor NEW_DATA
                }
                all += v;
                if !name.is_null() {
                    let mut n = 0;
                    while *name.add(n) != 0 && n < 512 {
                        n += 1;
                    }
                    if String::from_utf16_lossy(std::slice::from_raw_parts(name, n)).contains(&self.pid_tag) {
                        ours += v;
                    }
                }
            }
            Some((all.min(100.0), ours.min(100.0)))
        }
    }
}

impl Probe {
    fn sample(&mut self) -> Sample {
        let mut s = Sample { fps: f64::NAN, frame_ms: f64::NAN, low_1pct: f64::NAN, gpu: f64::NAN, gpu_game: f64::NAN, cpu: f64::NAN, cpu_game: f64::NAN, ..Default::default() };
        // Frames: the last second for the rate and mean time, the last 10 s for the 1 % low.
        {
            let f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            let last: Vec<f64> = f.iter().filter(|x| now - x.0 <= Duration::from_secs(1)).map(|x| x.1).collect();
            if let Some(first) = f.front() {
                let span = (now - first.0).as_secs_f64().min(1.0);
                if span >= 0.25 && !last.is_empty() {
                    s.fps = last.len() as f64 / span;
                    s.frame_ms = last.iter().sum::<f64>() / last.len() as f64;
                }
            }
            if f.len() >= 20 {
                let mut all: Vec<f64> = f.iter().map(|x| x.1).collect();
                all.sort_by(|a, b| a.total_cmp(b));
                let p99 = all[((all.len() - 1) as f64 * 0.99).round() as usize];
                if p99 > 0.0 {
                    s.low_1pct = 1e3 / p99;
                }
            }
        }
        // Processor: the system's busy share and the process's share of every logical processor.
        s.threads = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        let (mut idle, mut kernel, mut user) = (0u64, 0u64, 0u64);
        let (mut a, mut b, mut pk, mut pu) = (0u64, 0u64, 0u64, 0u64);
        unsafe {
            GetSystemTimes(&mut idle, &mut kernel, &mut user);
            GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut pk, &mut pu);
        }
        let now = Instant::now();
        if let Some((i0, k0, u0, p0, t0)) = self.last_cpu {
            let total = (kernel - k0) + (user - u0); // kernel time includes idle
            if total > 0 {
                s.cpu = 100.0 * (total.saturating_sub(idle - i0)) as f64 / total as f64;
            }
            let wall = (now - t0).as_secs_f64() * 1e7 * s.threads as f64;
            if wall > 0.0 {
                s.cpu_game = (100.0 * (pk + pu - p0) as f64 / wall).min(100.0);
            }
        }
        self.last_cpu = Some((idle, kernel, user, pk + pu, now));
        // The card's load (opened on first use; off for good if Windows has no such counters).
        if self.gpu.is_none() && !self.gpu_failed {
            self.gpu = Gpu::open();
            self.gpu_failed = self.gpu.is_none();
            if self.gpu_failed {
                crate::log!("hud: no GPU engine counters; the card's load is not shown");
            }
        }
        if let Some((all, ours)) = self.gpu.as_mut().and_then(Gpu::read) {
            (s.gpu, s.gpu_game) = (all, ours);
        }
        s.vram = CARD_USAGE.load(Ordering::Relaxed);
        s.vram_budget = CARD_BUDGET.load(Ordering::Relaxed);
        s.vram_shared = CARD_SHARED.load(Ordering::Relaxed);
        s.vram_total = CARD_TOTAL.load(Ordering::Relaxed);
        let mut m = MemoryStatus { length: std::mem::size_of::<MemoryStatus>() as u32, ..Default::default() };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            s.ram_total = m.total_phys;
            s.ram_used = m.total_phys - m.avail_phys;
            s.commit_limit = m.total_page;
            s.commit_used = m.total_page - m.avail_page;
        }
        let mut p = ProcessMemory { cb: std::mem::size_of::<ProcessMemory>() as u32, ..Default::default() };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) } != 0 {
            s.ram_game = p.working_set as u64;
        }
        s
    }
}

// The palette: Miami at night. Colors are 0x00BBGGRR (GDI).
const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    (b as u32) << 16 | (g as u32) << 8 | r as u32
}
const PANEL: u32 = rgb(0x12, 0x08, 0x22);
const TRACK: u32 = rgb(0x2c, 0x1a, 0x4a);
const PINK: u32 = rgb(0xff, 0x2e, 0x97);
const CYAN: u32 = rgb(0x2d, 0xe2, 0xe6);
const VIOLET: u32 = rgb(0xb3, 0x88, 0xff);
const ORANGE: u32 = rgb(0xff, 0x9e, 0x3d);
const PEACH: u32 = rgb(0xff, 0xc8, 0x7a);
const WHITE: u32 = rgb(0xff, 0xf4, 0xfb);
const DIM: u32 = rgb(0xa8, 0x9b, 0xc9);
const HOT: u32 = rgb(0xff, 0x4d, 0x6d);
/// The panel's opacity behind the text (the text and bars are opaque).
const PANEL_ALPHA: u32 = 0xd2;

#[derive(Default)]
struct Painter {
    px: i32,
    dc: usize,
    bitmap: usize,
    bits: usize,
    size: (i32, i32),
    fonts: [usize; 3],
}

impl Painter {
    /// Fonts and the bitmap for a value height of `px` pixels.
    fn prepare(&mut self, px: i32) {
        if px == self.px && self.dc != 0 {
            return;
        }
        unsafe {
            for f in self.fonts {
                if f != 0 {
                    DeleteObject(f);
                }
            }
            if self.bitmap != 0 {
                DeleteObject(self.bitmap);
            }
            if self.dc == 0 {
                self.dc = CreateCompatibleDC(0);
            }
            let font = |h: i32, weight: i32, face: &str| {
                let face: Vec<u16> = format!("{face}\0").encode_utf16().collect();
                // ANTIALIASED_QUALITY: grey edges, no ClearType colors over a translucent panel.
                CreateFontW(-h, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0, face.as_ptr())
            };
            self.fonts = [font(px, 600, "Bahnschrift SemiBold"), font(px * 4 / 5, 700, "Bahnschrift SemiBold Condensed"), font(px * 3 / 5, 400, "Bahnschrift")];
            let (w, h) = (px * 22, px * 9 + px / 2);
            let info = BitmapInfo { size: 40, width: w, height: -h, planes: 1, bits: 32, compression: 0, image_size: 0, x_ppm: 0, y_ppm: 0, used: 0, important: 0, colors: [0] };
            let mut bits: *mut u32 = std::ptr::null_mut();
            self.bitmap = CreateDIBSection(self.dc, (&info as *const BitmapInfo).cast(), 0, &mut bits, 0, 0);
            SelectObject(self.dc, self.bitmap);
            self.bits = bits as usize;
            self.size = (w, h);
        }
        self.px = px;
    }

    fn text(&self, font: usize, color: u32, x: i32, y: i32, s: &str) -> i32 {
        let t: Vec<u16> = s.encode_utf16().collect();
        let mut size = [0i32; 2];
        unsafe {
            SelectObject(self.dc, self.fonts[font]);
            SetTextColor(self.dc, color);
            TextOutW(self.dc, x, y, t.as_ptr(), t.len() as i32);
            GetTextExtentPoint32W(self.dc, t.as_ptr(), t.len() as i32, &mut size);
        }
        x + size[0]
    }

    fn width(&self, font: usize, s: &str) -> i32 {
        let t: Vec<u16> = s.encode_utf16().collect();
        let mut size = [0i32; 2];
        unsafe {
            SelectObject(self.dc, self.fonts[font]);
            GetTextExtentPoint32W(self.dc, t.as_ptr(), t.len() as i32, &mut size);
        }
        size[0]
    }

    fn pixels(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.bits as *mut u32, (self.size.0 * self.size.1) as usize) }
    }

    /// A horizontal run from `a` to `b` (0x00RRGGBB in the bitmap's order) at rows y..y+h.
    fn gradient(&mut self, x: i32, y: i32, w: i32, h: i32, stops: &[u32]) {
        let width = self.size.0;
        let px = self.pixels();
        for dx in 0..w.max(0) {
            let t = dx as f64 / (w - 1).max(1) as f64 * (stops.len() - 1) as f64;
            let i = (t.floor() as usize).min(stops.len() - 2);
            let c = mix(stops[i], stops[i + 1], t - i as f64);
            for dy in 0..h {
                px[((y + dy) * width + x + dx) as usize] = to_bitmap(c);
            }
        }
    }

    /// A meter bar: the track, then the filled share (pink when 90 % or more of the limit).
    fn bar(&mut self, x: i32, y: i32, w: i32, h: i32, share: f64, stops: &[u32]) {
        let track = to_bitmap(TRACK);
        let width = self.size.0;
        let px = self.pixels();
        for dy in 0..h {
            for dx in 0..w {
                px[((y + dy) * width + x + dx) as usize] = track;
            }
        }
        if share.is_finite() && share > 0.0 {
            let fill = ((w as f64) * share.min(1.0)).round() as i32;
            if share >= 0.9 {
                self.gradient(x, y, fill, h, &[ORANGE, HOT]);
            } else {
                self.gradient(x, y, fill, h, stops);
            }
        }
    }

    fn paint(&mut self, window: usize, s: &Sample, at: [i32; 2], game_h: i32) {
        let px = std::env::var("VICTORY_HUD_SIZE").ok().and_then(|v| v.parse().ok()).unwrap_or((game_h / 50).clamp(14, 30));
        self.prepare(px);
        let (w, h) = self.size;
        let brush = unsafe { CreateSolidBrush(PANEL) };
        unsafe {
            FillRect(self.dc, &[0, 0, w, h], brush);
            DeleteObject(brush);
            SetBkMode(self.dc, 1);
        }
        let pad = px * 3 / 4;
        let row_h = px * 3 / 2;
        let label_x = pad;
        let value_end = pad + px * 11 / 2;
        let more_x = value_end + px * 2;
        let bar_w = w - more_x - pad;
        let bar_h = (px / 6).max(3);
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let num = |v: f64, digits: usize| if v.is_finite() { format!("{v:.digits$}") } else { "--".into() };
        // (label, label color, value, unit, detail, bar share, bar colors)
        let vram_detail = if s.vram_budget > 0 {
            let card = if s.vram_total > 0 { format!("  ·  card {:.0} GB", gb(s.vram_total)) } else { String::new() };
            format!("of {:.1} GB budget{card}  ·  shared {:.1} GB", gb(s.vram_budget), gb(s.vram_shared))
        } else {
            "waiting for the card's budget".into()
        };
        let rows: [(&str, u32, String, &str, String, f64, [u32; 2]); 5] = [
            ("FPS", PINK, num(s.fps, 0), "fps", format!("native  ·  {} ms  ·  1% low {}  ·  FG —", num(s.frame_ms, 1), num(s.low_1pct, 0)), f64::NAN, [PINK, ORANGE]),
            ("GPU", CYAN, num(s.gpu, 0), "%", format!("load  ·  game {}%", num(s.gpu_game, 0)), s.gpu / 100.0, [CYAN, VIOLET]),
            ("VRAM", VIOLET, if s.vram_budget > 0 { num(gb(s.vram), 1) } else { "--".into() }, "GB", vram_detail, if s.vram_budget > 0 { s.vram as f64 / s.vram_budget as f64 } else { f64::NAN }, [VIOLET, PINK]),
            ("CPU", ORANGE, num(s.cpu, 0), "%", format!("load  ·  game {}%  ·  {} threads", num(s.cpu_game, 0), s.threads), s.cpu / 100.0, [ORANGE, PINK]),
            ("RAM", PEACH, num(gb(s.ram_game), 1), "GB", format!("game  ·  system {:.1} of {:.1} GB  ·  commit {:.0}/{:.0}", gb(s.ram_used), gb(s.ram_total), gb(s.commit_used), gb(s.commit_limit)), if s.ram_total > 0 { s.ram_used as f64 / s.ram_total as f64 } else { f64::NAN }, [PEACH, PINK]),
        ];
        let top = pad / 2 + bar_h + pad / 2;
        for (i, (label, color, value, unit, detail, share, stops)) in rows.iter().enumerate() {
            let y = top + i as i32 * row_h;
            // Baselines line up: the label and the small text sit lower than the value.
            self.text(1, *color, label_x, y + px / 5, label);
            let vw = self.width(0, value);
            let end = self.text(0, WHITE, value_end - vw, y, value);
            self.text(2, *color, end + px / 6, y + px * 2 / 5, unit);
            let detail_y = if share.is_finite() { y + px / 10 } else { y + px * 2 / 5 };
            self.text(2, DIM, more_x, detail_y, detail);
            if share.is_finite() {
                unsafe { GdiFlush() };
                self.bar(more_x, y + px * 9 / 10, bar_w, bar_h, *share, stops);
            }
        }
        unsafe { GdiFlush() };
        self.gradient(0, 0, w, bar_h, &[PINK, VIOLET, CYAN]);
        self.finish();
        let size = [w, h];
        let pos = [at[0] + px / 2, at[1] + px / 2];
        let blend = [0u8, 0, 255, 1]; // AC_SRC_OVER, constant 255, AC_SRC_ALPHA
        unsafe {
            let screen = GetDC(0);
            UpdateLayeredWindow(window, screen, &pos, &size, self.dc, &[0, 0], 0, &blend, 2);
            ReleaseDC(0, screen);
        }
    }

    /// Alpha for every pixel, premultiplied: the panel translucent, what was drawn on it opaque,
    /// and the corners rounded (with smooth edges).
    fn finish(&mut self) {
        let (w, h) = self.size;
        let radius = (self.px / 2) as f64;
        let panel = to_bitmap(PANEL);
        let px = self.pixels();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let c = px[i] & 0x00ff_ffff;
                let mut a = if c == panel { PANEL_ALPHA } else { 255 };
                // Distance outside the rounded corner's circle, for the four corners.
                let cx = (x as f64 + 0.5).clamp(radius, w as f64 - radius);
                let cy = (y as f64 + 0.5).clamp(radius, h as f64 - radius);
                let d = ((x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - cy).powi(2)).sqrt() - radius;
                if d > -1.0 {
                    a = (a as f64 * (-d).clamp(0.0, 1.0)) as u32;
                }
                let scale = |v: u32| v * a / 255;
                px[i] = a << 24 | scale(c >> 16 & 0xff) << 16 | scale(c >> 8 & 0xff) << 8 | scale(c & 0xff);
            }
        }
    }
}

/// GDI's 0x00BBGGRR as the bitmap's 0x00RRGGBB.
fn to_bitmap(c: u32) -> u32 {
    (c & 0xff) << 16 | (c & 0xff00) | (c >> 16 & 0xff)
}

fn mix(a: u32, b: u32, t: f64) -> u32 {
    let ch = |c: u32, s: u32| ((c >> s) & 0xff) as f64;
    let m = |s: u32| ((ch(a, s) * (1.0 - t) + ch(b, s) * t).round() as u32) << s;
    m(0) | m(8) | m(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_toggle_key_reads_function_keys_and_numbers() {
        std::env::remove_var("VICTORY_HUD_KEY");
        assert_eq!(key(), 0x78);
        for (v, vk) in [("F1", 0x70), ("f12", 0x7b), ("F24", 0x87), ("0x77", 0x77), ("119", 119), ("F25", 0x78), ("nonsense", 0x78)] {
            std::env::set_var("VICTORY_HUD_KEY", v);
            assert_eq!(key(), vk, "{v}");
        }
        std::env::remove_var("VICTORY_HUD_KEY");
        assert_eq!(key_name(0x78), "F9");
    }

    #[test]
    fn colors_mix_and_swap_channels() {
        assert_eq!(to_bitmap(rgb(1, 2, 3)), 0x010203);
        assert_eq!(mix(0, 0xff_ffff, 0.0), 0);
        assert_eq!(mix(0, 0xff_ffff, 1.0), 0xff_ffff);
        assert_eq!(mix(rgb(0, 0, 0), rgb(200, 100, 50), 0.5), rgb(100, 50, 25));
    }

    /// Reads this PC's figures twice, half a second apart (rates need two readings).
    #[test]
    #[ignore]
    fn read_this_pcs_figures() {
        let mut p = Probe::default();
        p.sample();
        let t = Instant::now();
        while t.elapsed() < Duration::from_millis(500) {}
        let s = p.sample();
        println!("gpu {:.1}% (ours {:.1}%), cpu {:.1}% (ours {:.1}%, {} threads), ram ours {} MB, system {}/{} MB, commit {}/{} MB",
            s.gpu, s.gpu_game, s.cpu, s.cpu_game, s.threads, s.ram_game >> 20, s.ram_used >> 20, s.ram_total >> 20, s.commit_used >> 20, s.commit_limit >> 20);
        assert!(s.gpu.is_finite() && (0.0..=100.0).contains(&s.gpu), "the GPU engine counters read");
        assert!(s.cpu.is_finite() && s.cpu_game > 0.0, "processor times read");
        assert!(s.ram_total > s.ram_used && s.ram_game > 0);
    }

    /// Paints one panel to a file (`hud.bmp` in the temp folder) to look at the design.
    #[test]
    #[ignore]
    fn paint_a_panel_to_look_at() {
        let mut p = Painter::default();
        p.prepare(22);
        let s = Sample { fps: 30.0, frame_ms: 33.3, low_1pct: 28.4, gpu: 74.0, gpu_game: 71.0, vram: 9 << 30, vram_budget: 14 << 30, vram_shared: 1 << 29, vram_total: 16 << 30, cpu: 43.0, cpu_game: 18.0, threads: 16, ram_game: 11 << 30, ram_used: 24 << 30, ram_total: 32 << 30, commit_used: 40 << 30, commit_limit: 64 << 30 };
        p.paint(0, &s, [0, 0], 1100);
        // Composite over a mid-grey scene so the translucency shows.
        let (w, h) = p.size;
        let mut out = Vec::new();
        let file = 54 + (w * h * 4) as u32;
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&file.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&(-h).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]);
        for (i, &c) in p.pixels().iter().enumerate() {
            let a = c >> 24;
            let (x, y) = (i as i32 % w, i as i32 / w);
            let bg = if (x / 16 + y / 16) % 2 == 0 { 0x60 } else { 0x90 };
            let ch = |s: u32| ((c >> s & 0xff) + bg * (255 - a) / 255) as u8;
            out.extend_from_slice(&[ch(0), ch(8), ch(16), 255]);
        }
        let path = std::env::temp_dir().join("hud.bmp");
        std::fs::write(&path, out).unwrap();
        println!("{}", path.display());
    }
}
