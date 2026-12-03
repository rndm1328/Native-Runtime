//! The present (PLAN section 6): a flip-model swap chain on the game's own window, made at the
//! first present at the presented surface's size. A present is one pass that copies the given
//! rectangle of the given plane into the swap chain's buffer, then the flip. Pacing is the swap
//! chain's frame-latency wait, answered at the game's own frame-wait method.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::{Interface, BOOL, HRESULT};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, ReleaseSemaphore, SetEvent, WaitForMultipleObjectsEx, WaitForSingleObject, WaitForSingleObjectEx, INFINITE};

use crate::typed;

static WINDOW: AtomicIsize = AtomicIsize::new(0);
static WAITABLE: AtomicUsize = AtomicUsize::new(0);
static TOKEN: AtomicU64 = AtomicU64::new(0);
/// True when the active swap chain presents with `SyncInterval = 0` (VRR / immediate tearing).
static IMMEDIATE_PRESENT: AtomicBool = AtomicBool::new(false);

/// `VICTORY_VSYNC=auto|0|1`:
/// - `auto` (default): `Present(0, ALLOW_TEARING)` when `VICTORY_FPS` is active (VRR / low-latency
///   Independent Flip on Windows 11), `Present(1, 0)` in stock 30 fps mode.
/// - `0` / `off` / `false`: immediate tearing flip (`Present(0, ALLOW_TEARING)` when supported).
/// - `1` / `on` / `true`: strict VSync (`Present(1, 0)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VsyncMode {
    Auto,
    Off,
    On,
}

fn parse_vsync(raw: Option<&str>) -> VsyncMode {
    match raw.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("1") || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") => VsyncMode::On,
        Some(s) if s.eq_ignore_ascii_case("0") || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") => VsyncMode::Off,
        _ => VsyncMode::Auto,
    }
}

fn vsync_mode() -> VsyncMode {
    static MODE: std::sync::OnceLock<VsyncMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_vsync(std::env::var("VICTORY_VSYNC").ok().as_deref()))
}

fn present_args(vsync: VsyncMode, fps_active: bool, tearing_supported: bool) -> (u32, DXGI_PRESENT) {
    let immediate = match vsync {
        VsyncMode::On => false,
        VsyncMode::Off => true,
        VsyncMode::Auto => fps_active,
    };
    if !immediate {
        (1, DXGI_PRESENT(0))
    } else if tearing_supported {
        (0, DXGI_PRESENT_ALLOW_TEARING)
    } else {
        (0, DXGI_PRESENT(0))
    }
}

pub(crate) fn set_window(w: HWND) {
    WINDOW.store(w.0 as isize, Relaxed);
}

pub(crate) fn install_close_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| host::on_closing(quiesce_on_close));
}

/// Drain the last in-flight present fence (bounded) and drop the DXGI swap chain while the
/// hidden game HWND is still valid, so DWM and the GPU driver detach cleanly before process exit.
pub(crate) fn quiesce_on_close() {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(150);
    let pr = loop {
        match PRESENTER.try_lock() {
            Ok(mut g) => break g.take(),
            Err(_) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(_) => return,
        }
    };
    let Some(pr) = pr else { return };
    WAITABLE.store(0, Release);
    unsafe {
        if pr.next > 0 && pr.fence.GetCompletedValue() < pr.next {
            if let Ok(ev) = CreateEventW(None, false, false, None) {
                if pr.fence.SetEventOnCompletion(pr.next, ev).is_ok() {
                    WaitForSingleObject(ev, 250);
                }
                let _ = CloseHandle(ev);
            }
        }
    }
    drop(pr);
}
#[cfg(test)]
pub(crate) fn window() -> HWND {
    HWND(WINDOW.load(Relaxed) as *mut c_void)
}

pub static PRESENTS: host::Counter = host::Counter::new("gfx: presents");
static EARLY_WAITS: host::Counter = host::Counter::new("gfx: frame waits before the first present (answered at once)");
static EMPTY_PRESENTS: host::Counter = host::Counter::new("gfx: presents of no plane (nothing shown)");
static FRAME_STATS: host::Counter = host::Counter::new("gfx: frame statistics asked (answered with none)");

const BUFFERS: u32 = 3;

pub(crate) struct Presenter {
    pub(crate) swap: IDXGISwapChain3,
    queue: *mut c_void,
    ring: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    pub(crate) fence: ID3D12Fence,
    event: HANDLE,
    pub(crate) next: u64,
    shown: (u32, u32),
    tearing: bool,
}
unsafe impl Send for Presenter {}

pub(crate) static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

/// The swap chain's format for a presented surface: flip model takes four formats; an sRGB
/// surface is copied into its plain twin (same bytes).
fn swap_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match f {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

fn make_presenter(queue: *mut c_void, surface: &D3D12_RESOURCE_DESC) -> windows::core::Result<Presenter> {
    let hwnd = HWND(WINDOW.load(Relaxed) as *mut c_void);
    if hwnd.0.is_null() {
        return host::stop!("gfx: a present with no window: none was on the thread that made the device (the present fails)", Err(windows::Win32::Foundation::E_HANDLE.into()));
    }
    let Some(format) = swap_format(surface.Format) else {
        host::log!("gfx: presented surface format {}", surface.Format.0);
        return host::stop!("gfx: a present of a surface format the flip model cannot show (the present fails)", Err(windows::Win32::Foundation::E_INVALIDARG.into()));
    };
    unsafe {
        let q = typed::<ID3D12CommandQueue>(queue);
        let mut dev: Option<ID3D12Device> = None;
        q.GetDevice(&mut dev)?;
        let dev = dev.unwrap();
        let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let tearing_ok = factory.cast::<IDXGIFactory5>().ok().is_some_and(|f5| {
            let mut supported = BOOL(0);
            f5.CheckFeatureSupport(
                DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                (&mut supported as *mut BOOL).cast(),
                std::mem::size_of::<BOOL>() as u32,
            )
            .is_ok()
                && supported.as_bool()
        });
        let mut desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: surface.Width as u32,
            Height: surface.Height,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32
                | if tearing_ok { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 } else { 0 },
            ..Default::default()
        };
        let (swap, tearing) = match factory.CreateSwapChainForHwnd(q, hwnd, &desc, None, None) {
            Ok(s) => (s.cast::<IDXGISwapChain3>()?, tearing_ok),
            Err(e) if tearing_ok => {
                host::log!("gfx: swap chain with ALLOW_TEARING failed ({e}); retrying without tearing");
                desc.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32;
                (factory.CreateSwapChainForHwnd(q, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?, false)
            }
            Err(e) => return Err(e),
        };
        let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        const MAX_LATENCY: u32 = 2;
        if let Err(e) = swap.SetMaximumFrameLatency(MAX_LATENCY) {
            host::log!("gfx: SetMaximumFrameLatency({MAX_LATENCY}) failed: {e}");
        }
        WAITABLE.store(swap.GetFrameLatencyWaitableObject().0 as usize, Release);
        let (sync_interval, _) = present_args(vsync_mode(), crate::fps::active(), tearing);
        IMMEDIATE_PRESENT.store(sync_interval == 0, Release);
        let mut ring = Vec::new();
        for _ in 0..BUFFERS {
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)?;
            l.Close()?;
            crate::name_object(&l.cast()?, &format!("present copy {}", ring.len()));
            ring.push((a, l, 0));
        }
        let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        host::log!(
            "gfx: swap chain {}x{} format {} on window {:?}, {BUFFERS} buffers, ALLOW_TEARING={}, MaxFrameLatency={MAX_LATENCY}, vsync={}",
            desc.Width,
            desc.Height,
            format.0,
            hwnd.0,
            if tearing { "on" } else { "off" },
            if sync_interval == 0 { "off(vrr)" } else { "on" }
        );
        Ok(Presenter { swap, queue, ring, fence, event, next: 0, shown: (desc.Width, desc.Height), tearing })
    }
}

/// Off (`VICTORY_LAYOUTS=0`): the presented surface moved between `from` and `to` with an
/// enhanced barrier (all of it, the copy's sync and access on the copy side).
fn src_barrier(list: &ID3D12GraphicsCommandList, src: &ID3D12Resource, from: D3D12_BARRIER_LAYOUT, to: D3D12_BARRIER_LAYOUT) -> windows::core::Result<()> {
    let copy = |l: D3D12_BARRIER_LAYOUT| l == D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    let b = [D3D12_TEXTURE_BARRIER {
        SyncBefore: if copy(from) { D3D12_BARRIER_SYNC_COPY } else { D3D12_BARRIER_SYNC_ALL },
        SyncAfter: if copy(to) { D3D12_BARRIER_SYNC_COPY } else { D3D12_BARRIER_SYNC_ALL },
        AccessBefore: if copy(from) { D3D12_BARRIER_ACCESS_COPY_SOURCE } else { D3D12_BARRIER_ACCESS_COMMON },
        AccessAfter: if copy(to) { D3D12_BARRIER_ACCESS_COPY_SOURCE } else { D3D12_BARRIER_ACCESS_COMMON },
        LayoutBefore: from,
        LayoutAfter: to,
        pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
    }];
    let g = [D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }];
    unsafe { list.cast::<ID3D12GraphicsCommandList7>()?.Barrier(&g) };
    drop(b.into_iter().map(|b| std::mem::ManuallyDrop::into_inner(b.pResource)).collect::<Vec<_>>());
    Ok(())
}

fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

// exe: X-124
/// One plane of the console's present, as the game fills it (0x48 bytes each).
#[repr(C)]
struct Plane {
    token: u64,
    resource_count: u32,
    resources: *const *mut c_void,
    source_rects: *const RECT,
    dest_placement: *const c_void,
    color_space: u32,
}

/// The parameters of the console's present (the call's last argument, 0x20 bytes; may be null):
/// the share of one scan-out within which a late frame is still shown at once, the count of
/// views in each plane's rectangles, extended descriptions, and the flags.
#[repr(C)]
struct PresentParams {
    immediate_threshold_percent: f32,
    view_count: u32,
    extended_count: u32,
    extended: *const c_void,
    flags: u32,
}
const _: () = {
    assert!(std::mem::size_of::<PresentParams>() == 0x20);
    assert!(std::mem::offset_of!(PresentParams, immediate_threshold_percent) == 0);
    assert!(std::mem::offset_of!(PresentParams, view_count) == 4);
    assert!(std::mem::offset_of!(PresentParams, extended_count) == 8);
    assert!(std::mem::offset_of!(PresentParams, extended) == 0x10);
    assert!(std::mem::offset_of!(PresentParams, flags) == 0x18);
    assert!(std::mem::size_of::<Plane>() == 0x48 - 0x18);
    assert!(std::mem::offset_of!(Plane, resource_count) == 8);
    assert!(std::mem::offset_of!(Plane, resources) == 0x10);
    assert!(std::mem::offset_of!(Plane, source_rects) == 0x18);
    assert!(std::mem::offset_of!(Plane, dest_placement) == 0x20);
    assert!(std::mem::offset_of!(Plane, color_space) == 0x28);
};

static PRESENT_NO_PARAMS: host::Counter = host::Counter::new("gfx: presents with no parameters (the call's last argument null)");
/// By flag: 1 immediate, 2 do not wait, 4 persist, 8 no variable refresh, and any bit past 8.
static PRESENT_FLAGS: [host::Counter; 5] = [
    host::Counter::new("gfx: presents asked immediate (flag 1; shown as any other present)"),
    host::Counter::new("gfx: presents asked not to wait (flag 2; shown as any other present)"),
    host::Counter::new("gfx: presents asked to persist (flag 4; shown as any other present)"),
    host::Counter::new("gfx: presents asked without variable refresh (flag 8; shown as any other present)"),
    host::Counter::new("gfx: presents with flag bits past 8"),
];
static PRESENT_THRESHOLDS: host::Counter = host::Counter::new("gfx: presents with an immediate threshold above zero (a late frame within it is shown at once on the console; not acted on)");
static PRESENT_EXTENDED: host::Counter = host::Counter::new("gfx: presents with extended descriptions (not read)");

/// What a present asks beside its planes: counted by flag, each distinct set logged once. The
/// handler does not act on any of it.
fn present_params_asked(params: *const c_void) {
    let Some(p) = (unsafe { (params as *const PresentParams).as_ref() }) else {
        PRESENT_NO_PARAMS.hit();
        return;
    };
    for (bit, c) in PRESENT_FLAGS.iter().enumerate() {
        if (bit < 4 && p.flags & (1 << bit) != 0) || (bit == 4 && p.flags & !0xf != 0) {
            c.hit();
        }
    }
    if p.immediate_threshold_percent > 0.0 {
        PRESENT_THRESHOLDS.hit();
    }
    if p.extended_count != 0 {
        PRESENT_EXTENDED.hit();
    }
    static SEEN: Mutex<Vec<(u32, u32, u32, u32)>> = Mutex::new(Vec::new());
    if crate::first_seen(&SEEN, (p.flags, p.immediate_threshold_percent.to_bits(), p.view_count, p.extended_count)) {
        host::log!("gfx: a present with flags {:#x}, immediate threshold {} %, {} views, {} extended descriptions (each distinct set logged once)",
            p.flags, p.immediate_threshold_percent, p.view_count, p.extended_count);
    }
}

/// The parameters are read where the console's layout puts them, and each flag counts once.
#[cfg(test)]
#[test]
fn a_presents_parameters_are_read_and_counted_by_flag() {
    let mut raw = [0u8; 0x20];
    raw[0..4].copy_from_slice(&25.0f32.to_le_bytes());
    raw[4..8].copy_from_slice(&1u32.to_le_bytes());
    raw[0x18..0x1c].copy_from_slice(&0x9u32.to_le_bytes());
    let p = unsafe { &*(raw.as_ptr() as *const PresentParams) };
    assert_eq!((p.immediate_threshold_percent, p.view_count, p.extended_count, p.flags), (25.0, 1, 0, 9));
    let before: Vec<u64> = PRESENT_FLAGS.iter().map(|c| c.get()).collect();
    let (none, thresholds) = (PRESENT_NO_PARAMS.get(), PRESENT_THRESHOLDS.get());
    present_params_asked(raw.as_ptr().cast());
    present_params_asked(std::ptr::null());
    let after: Vec<u64> = PRESENT_FLAGS.iter().map(|c| c.get()).collect();
    assert_eq!(after[0] - before[0], 1, "immediate");
    assert_eq!(after[3] - before[3], 1, "no variable refresh");
    assert_eq!((after[1] - before[1], after[2] - before[2], after[4] - before[4]), (0, 0, 0));
    assert_eq!(PRESENT_NO_PARAMS.get() - none, 1);
    assert_eq!(PRESENT_THRESHOLDS.get() - thresholds, 1);
}

// exe: X-124
/// Queue slot 32: (plane count, planes, parameters).
pub(crate) unsafe extern "system" fn present(queue: *mut c_void, n: u32, planes: *const u8, params: *const c_void) -> HRESULT {
    if host::is_closing() {
        return S_OK;
    }
    crate::drain_debug_messages();
    let _ours = crate::ours_at(109, "present");
    present_params_asked(params);
    if n == 0 {
        EMPTY_PRESENTS.hit();
        return S_OK;
    }
    if n > 1 {
        host::stop!("gfx: a present of two planes: the compose pass is not written (the first plane shown)", ());
    }
    crate::descdiag::flush_frame_to_host();
    let k = host::frames::present_called();
    let p = unsafe { &*(planes as *const Plane) };
    let surface = unsafe { *p.resources };
    let res = unsafe { typed::<ID3D12Resource>(surface) };
    let desc = unsafe { res.GetDesc() };
    let rect = if p.source_rects.is_null() {
        RECT { left: 0, top: 0, right: desc.Width as i32, bottom: desc.Height as i32 }
    } else {
        unsafe { *p.source_rects }
    };
    static PRESENT_SEQ: AtomicU64 = AtomicU64::new(0);
    PRESENTS.hit();
    let presents = PRESENT_SEQ.fetch_add(1, Relaxed) + 1;
    {
        static LAST_DRAWS: AtomicU64 = AtomicU64::new(0);
        let d = crate::TALLIED[crate::DRAW].get();
        let delta = d.saturating_sub(LAST_DRAWS.swap(d, Relaxed));
        if delta > 100 {
            host::meter::note_world_present(presents, delta);
        }
    }
    crate::pix::at_present(presents);
    if presents == 1 {
        host::log!("gfx: first present: {n} plane, {} resource, rect {},{} {}x{}, surface {}x{} format {}, color space {}",
            p.resource_count, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top, desc.Width, desc.Height, desc.Format.0, p.color_space);
    }
    // Behind a held submit (a gate, list slot 74) the present follows it on the queue's worker,
    // with what it needs copied out of the game's call; the game's call returns at once.
    if crate::queued_work(queue) {
        let (q, s) = (queue as usize, surface as usize);
        DEFERRED_PRESENTS.hit();
        crate::in_order(queue, false, move || {
            let hr = present_now(q as *mut c_void, s as *mut c_void, rect, k);
            if hr.is_err() {
                host::log!("gfx: a present on the queue worker failed {hr:?}");
            }
        });
        return S_OK;
    }
    let hr = present_now(queue, surface, rect, k);
    host::frames::present_returned();
    hr
}

static DEFERRED_PRESENTS: host::Counter = host::Counter::new("gfx: presents kept in order behind a held submit (on the queue worker)");

fn present_now(queue: *mut c_void, surface: *mut c_void, rect: RECT, k: u64) -> HRESULT {
    if host::is_closing() {
        return S_OK;
    }
    crate::census_presented(surface);
    crate::views::gauge_twins();
    let res = unsafe { typed::<ID3D12Resource>(surface) };
    let desc = unsafe { res.GetDesc() };
    let hr = {
        let mut guard = PRESENTER.lock().unwrap();
        if guard.is_none() {
            match make_presenter(queue, &desc) {
                Ok(pr) => *guard = Some(pr),
                Err(e) => {
                    host::log!("gfx: swap chain failed: {e}");
                    return crate::failed!(e.code());
                }
            }
        }
        let pr = guard.as_mut().unwrap();
        if pr.queue != queue {
            host::stop!("gfx: a present on a second queue: the swap chain is on the first (shown there)", ());
        }
        let layout = crate::texture_layout(surface).unwrap_or(0);
        unsafe { show(pr, res, rect, layout, k) }.unwrap_or_else(|e| crate::failed!(e.code()))
    };
    // Quiescent frame boundary (outside PRESENTER lock): run any due O3c pool promotion or
    // opt-in live demotion self-test (`VICTORY_OWNERSHIP_TEST_DEMOTE=1`).
    let t_o3 = std::time::Instant::now();
    crate::o3::on_present_boundary();
    let o3_us = t_o3.elapsed().as_micros() as u64;
    if o3_us >= 10 {
        host::frames::note_present_timing_us(k, 0, 0, o3_us);
    }
    hr
}

unsafe fn show(pr: &mut Presenter, src: &ID3D12Resource, rect: RECT, layout: u32, k: u64) -> windows::core::Result<HRESULT> {
    unsafe {
        crate::frames::watch(k);
        let slot = (pr.next % BUFFERS as u64) as usize;
        let (alloc, list, done_at) = &pr.ring[slot];
        let mut fence_us = 0u64;
        if pr.fence.GetCompletedValue() < *done_at {
            let t_f = std::time::Instant::now();
            pr.fence.SetEventOnCompletion(*done_at, pr.event)?;
            let _wait = host::meter::waiting();
            WaitForSingleObject(pr.event, INFINITE);
            fence_us = t_f.elapsed().as_micros() as u64;
        }
        let back: ID3D12Resource = pr.swap.GetBuffer(pr.swap.GetCurrentBackBufferIndex())?;
        alloc.Reset()?;
        list.Reset(alloc, None)?;
        // The surface's subresource 0 (the one copied) from the layout the lists submitted so far
        // left it in (layouts.rs; `layout`: the one it was made in, for one not seen), and back.
        // Off (`VICTORY_LAYOUTS=0`), as before: the layout gfx last put it in (COMMON: the
        // legacy states interoperate).
        let l7: ID3D12GraphicsCommandList7 = list.cast()?;
        let on = crate::layouts::on();
        let order = on.then(crate::layouts::layout_order);
        let enhanced = layout != 0;
        let moved = if on {
            let m = crate::layouts::own_move(&l7, src, Some(0), D3D12_BARRIER_LAYOUT_COPY_SOURCE, layout);
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
            Some(m)
        } else if enhanced {
            src_barrier(list, src, D3D12_BARRIER_LAYOUT(layout as i32), D3D12_BARRIER_LAYOUT_COPY_SOURCE)?;
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
            None
        } else {
            list.ResourceBarrier(&[transition(src, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
            None
        };
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&back), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let bx = D3D12_BOX { left: rect.left as u32, top: rect.top as u32, front: 0, right: rect.right as u32, bottom: rect.bottom as u32, back: 1 };
        list.CopyTextureRegion(&dst, 0, 0, 0, &from, Some(&bx));
        // Diag `VICTORY_PRESENT_TINT=1`: at the first still's present the window buffer is
        // cleared to magenta instead (a still from the window must then hold it).
        let copy_off = cfg!(debug_assertions) && std::env::var("VICTORY_PRESENT_COPY").as_deref() == Ok("0");
        let runs = !crate::lists_left_out() && !copy_off;
        let n = host::meter::presents() + 1;
        // `VICTORY_PRESENT_TINT=all`: every present is magenta (nothing of the game's frame shown):
        // whether what gfx presents reaches the screen at all, seen by eye.
        let tint_mode = if cfg!(debug_assertions) { std::env::var("VICTORY_PRESENT_TINT").ok() } else { None };
        if tint_mode.as_deref() == Some("all") || (tint_mode.as_deref() == Some("1") && host::stills::frames().first() == Some(&n)) {
            tint(pr, list, &back)?;
        }
        if host::stills::wanted(n) && runs {
            match read_back(pr, list, src, rect) {
                Ok(rb) => host::stills::give(n, Box::new(move || rb.take())),
                Err(e) => host::log!("gfx: no read-back for the still at present {n}: {e}"),
            }
            if dump_rtvs_on() {
                dump_frame_rtvs(pr, list, &l7, n);
            }
            if crate::texdump::on() {
                crate::texdump::dump_frame(pr.queue, list, &l7, pr.fence.clone(), pr.next + 1, n);
            }
        } else {
            if dump_rtvs_on() {
                clear_frame_rtvs();
            }
            if crate::texdump::on() {
                crate::texdump::clear_frame();
            }
        }
        match moved {
            Some(m) => {
                m.back(&l7);
                list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
            }
            None if enhanced => {
                src_barrier(list, src, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT(layout as i32))?;
                list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
            }
            None => list.ResourceBarrier(&[transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON), transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]),
        }
        list.Close()?;
        let q = typed::<ID3D12CommandQueue>(pr.queue);
        // Diag `VICTORY_PRESENT_COPY=0`: the copy into the swap chain is left out (the present itself
        // still goes): a card hang bisected between the present and the game's lists.
        if runs {
            q.ExecuteCommandLists(&[Some(list.cast()?)]);
        }
        drop(order);
        // The system scales the shown part of the buffer to the window.
        let shown = ((rect.right - rect.left) as u32, (rect.bottom - rect.top) as u32);
        if shown != pr.shown {
            pr.swap.SetSourceSize(shown.0, shown.1)?;
            pr.shown = shown;
        }
        let (sync, flags) = present_args(vsync_mode(), crate::fps::active(), pr.tearing);
        IMMEDIATE_PRESENT.store(sync == 0, Release);
        let t_dxgi = std::time::Instant::now();
        let hr = {
            let _wait = host::meter::waiting();
            pr.swap.Present(sync, flags)
        };
        let dxgi_us = t_dxgi.elapsed().as_micros() as u64;
        host::frames::note_present_timing_us(k, fence_us, dxgi_us, 0);
        crate::frames::shown(k, &pr.swap);
        crate::tallies_to_meter();
        host::meter::present();
        crate::pipelib::drain_unclaimed_warm(host::meter::presents());
        // Diag: the watched programs' last inputs every 300 presents, not only in a stall report
        // (a run with no stall printed none).
        if !crate::watch::keys().is_empty() && host::meter::presents() % 300 == 0 {
            crate::watch::report(&format!("watch at present {}", host::meter::presents()));
        }
        if std::env::var_os("VICTORY_WATCH_RANGE").is_some() && host::meter::presents() % 300 == 0 {
            crate::rangewatch::report(&format!("range watch at present {}", host::meter::presents()));
        }
        crate::programs::frame_done();
        crate::viewcache::frame_done();
        crate::textures::frame();
        pr.next += 1;
        q.Signal(&pr.fence, pr.next)?;
        pr.ring[slot].2 = pr.next;
        if hr.is_err() {
            host::log!("gfx: Present failed {hr:?}");
        }
        Ok(hr)
    }
}

fn device(pr: &Presenter) -> windows::core::Result<ID3D12Device> {
    let mut dev: Option<ID3D12Device> = None;
    unsafe { typed::<ID3D12CommandQueue>(pr.queue).GetDevice(&mut dev)? };
    Ok(dev.unwrap())
}

static TINTS: host::Counter = host::Counter::new("gfx: diag presents cleared to magenta (VICTORY_PRESENT_TINT)");

/// The back buffer (in the copy-destination state) cleared to magenta, back in that state.
unsafe fn tint(pr: &Presenter, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource) -> windows::core::Result<()> {
    unsafe {
        let dev = device(pr)?;
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })?;
        let h = heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(back, None, h);
        list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        list.ClearRenderTargetView(h, &[1.0, 0.0, 1.0, 1.0], None);
        list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
        // The clear reads the descriptor as it is recorded; the heap goes with this one present.
        if TINTS.hit() == 1 {
            host::log!("gfx: diag tint: present {} cleared to magenta", host::meter::presents() + 1);
        }
    }
    Ok(())
}

/// A still's read-back: the presented surface copied whole into a read-back buffer by this
/// present's list, done when the presenter's fence passes `value`.
struct ReadBack {
    fence: ID3D12Fence,
    value: u64,
    buf: ID3D12Resource,
    pitch: usize,
    rect: RECT,
    format: DXGI_FORMAT,
}
unsafe impl Send for ReadBack {}

/// Recorded while the surface is a copy source (after the copy into the window buffer).
unsafe fn read_back(pr: &Presenter, list: &ID3D12GraphicsCommandList, src: &ID3D12Resource, rect: RECT) -> windows::core::Result<ReadBack> {
    unsafe {
        let dev = device(pr)?;
        let desc = src.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        dev.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
        let bd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buf)?;
        let buf = buf.unwrap();
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&buf), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &from, None);
        Ok(ReadBack { fence: pr.fence.clone(), value: pr.next + 1, buf, pitch: fp.Footprint.RowPitch as usize, rect, format: desc.Format })
    }
}

impl ReadBack {
    /// On the stills thread: waits (up to 10 s) for the card, then the shown rect as BGRA.
    fn take(self) -> host::stills::Image {
        unsafe {
            let ev = CreateEventW(None, false, false, None).map_err(|e| e.to_string())?;
            let set = self.fence.SetEventOnCompletion(self.value, ev);
            let waited = set.is_ok() && WaitForSingleObject(ev, 10_000) == WAIT_OBJECT_0;
            let _ = CloseHandle(ev);
            if !waited {
                return Err(format!("the card did not finish the present's list in 10 s ({set:?})"));
            }
            let mut p = std::ptr::null_mut();
            self.buf.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let len = self.pitch * self.rect.bottom as usize;
            let img = to_bgra(std::slice::from_raw_parts(p as *const u8, len), self.pitch, self.rect, self.format);
            self.buf.Unmap(0, None);
            img
        }
    }
}

/// The rect of a row-major surface as top-down BGRA (alpha 255); a float surface (linear) is
/// encoded with the sRGB curve, as the display shows it.
fn to_bgra(bytes: &[u8], pitch: usize, r: RECT, format: DXGI_FORMAT) -> host::stills::Image {
    let Some(f) = swap_format(format) else { return Err(format!("a still of surface format {}", format.0)) };
    let size = if f == DXGI_FORMAT_R16G16B16A16_FLOAT { 8 } else { 4 };
    let (w, h) = ((r.right - r.left) as usize, (r.bottom - r.top) as usize);
    let unit = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut out = Vec::with_capacity(w * h * 4);
    for y in r.top as usize..r.bottom as usize {
        for x in r.left as usize..r.right as usize {
            let p = &bytes[y * pitch + x * size..][..size];
            let [b, g, rd] = match f {
                DXGI_FORMAT_R8G8B8A8_UNORM => [p[2], p[1], p[0]],
                DXGI_FORMAT_B8G8R8A8_UNORM => [p[0], p[1], p[2]],
                DXGI_FORMAT_R10G10B10A2_UNORM => {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    [(v >> 22 & 0xff) as u8, (v >> 12 & 0xff) as u8, (v >> 2 & 0xff) as u8]
                }
                _ => {
                    let c = |i: usize| unit(srgb(half(u16::from_le_bytes([p[i], p[i + 1]]))));
                    [c(4), c(2), c(0)]
                }
            };
            out.extend([b, g, rd, 255]);
        }
    }
    Ok((w as i32, h as i32, out))
}

/// Tests: `surface` (common state) cleared to `colour` and read back as a still is, through
/// the presenter's queue and fence.
#[cfg(test)]
pub(crate) fn clear_and_read_back(surface: &ID3D12Resource, rect: RECT, colour: [f32; 4]) -> host::stills::Image {
    let mut g = PRESENTER.lock().unwrap();
    let pr = g.as_mut().unwrap();
    let rb = unsafe {
        let dev = device(pr).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let h = heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(surface, None, h);
        list.ResourceBarrier(&[transition(surface, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        list.ClearRenderTargetView(h, &colour, None);
        list.ResourceBarrier(&[transition(surface, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let rb = read_back(pr, &list, surface, rect).unwrap();
        list.ResourceBarrier(&[transition(surface, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        list.Close().unwrap();
        let q = typed::<ID3D12CommandQueue>(pr.queue);
        q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        pr.next += 1;
        q.Signal(&pr.fence, pr.next).unwrap();
        (rb, alloc, list)
    };
    drop(g);
    // The allocator and list live until the card is past them.
    let (rb, _alloc, _list) = rb;
    rb.take()
}

fn half(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10 & 0x1f) as i32, (h & 0x3ff) as f32);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => 0.0,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn srgb(c: f32) -> f32 {
    if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[cfg(test)]
#[test]
fn to_bgra_reads_each_surface_format() {
    // A 2x2 surface, 16-byte rows; the still is its bottom-right pixel.
    let r = RECT { left: 1, top: 1, right: 2, bottom: 2 };
    let one = |px: &[u8], f| {
        let mut b = vec![0u8; 32];
        b[16 + px.len()..16 + 2 * px.len()].copy_from_slice(px);
        to_bgra(&b, 16, r, f).unwrap().2
    };
    assert_eq!(one(&[10, 20, 30, 0], DXGI_FORMAT_R8G8B8A8_UNORM), [30, 20, 10, 255]);
    assert_eq!(one(&[10, 20, 30, 0], DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), [10, 20, 30, 255]);
    // r 1023, g 0, b 512 (10 bits each, red lowest).
    assert_eq!(one(&(1023u32 | 512 << 20).to_le_bytes(), DXGI_FORMAT_R10G10B10A2_UNORM), [128, 0, 255, 255]);
    // r 1.0, g 0.0, b 0.5 as halves: 0.5 is 188 after the sRGB curve.
    let f: Vec<u8> = [0x3c00u16, 0, 0x3800, 0x3c00].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(one(&f, DXGI_FORMAT_R16G16B16A16_FLOAT), [188, 0, 255, 255]);
    assert!(to_bgra(&[0; 32], 16, r, DXGI_FORMAT_R32_FLOAT).is_err());
}

// exe: C-01#12
/// Device slot 78: (output, interval length in microseconds, intervals per frame, flags).
/// Recorded and logged; the frame rate is the game's own (PLAN section 6).
pub(crate) unsafe extern "system" fn set_frame_interval(_dev: *mut c_void, _output: *mut c_void, length_us: u32, period: u32, flags: u32) -> HRESULT {
    let _ours = crate::ours_at(110, "set_frame_interval");
    host::log!("gfx: frame interval {length_us} us, period {period}, flags {flags:#x}");
    INTERVAL_US.store(length_us, Relaxed);
    NEXT_US.store(0, Relaxed);
    let eff = effective_interval_us() as u32;
    if pace_on() {
        host::meter::pacing(eff);
    } else {
        host::meter::pacing(0);
    }
    if let Some(target_us) = crate::fps::telemetry_target_us() {
        host::meter::set_target_us(target_us);
    } else if length_us != 0 {
        host::meter::set_target_us(length_us);
    }
    S_OK
}

/// Effective frame-event pacing interval in microseconds: `0` before the title sets an interval or
/// in `VICTORY_FPS=0|unlocked` mode; `VICTORY_FPS`'s rounded interval when capped; `INTERVAL_US`
/// verbatim in stock mode.
fn effective_interval_us() -> u64 {
    let raw = INTERVAL_US.load(Relaxed);
    if raw == 0 {
        return 0;
    }
    match crate::fps::pace_interval_us() {
        Some(us) => us as u64,
        None => raw as u64,
    }
}

/// The console's frame interval (slot 78's length): its frame events come once an interval.
static INTERVAL_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The next interval boundary a frame-event wait may return at (microseconds of `clock`).
static NEXT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PACED: host::Counter = host::Counter::new("gfx: frame-event waits held to the console's frame interval (slot 78's length)");

/// The interval boundary a wait at `now` returns at: the next one after `now`, and never one
/// before `next` (each boundary once).
fn next_boundary(now: u64, len: u64, next: u64) -> u64 {
    ((now / len) + 1).max(next.div_ceil(len)) * len
}

/// How a frame-event wait was late (`pace`).
#[derive(Debug, PartialEq, Clone, Copy)]
enum Late {
    /// On time (or the late-frame switch is off): held to the boundary.
    No,
    /// Past its boundary: returned at once and the interval grid moved to `now`.
    Moved,
}

static LATE_MOVED: host::Counter = host::Counter::new("gfx: late frame-event waits returned at once, the interval grid moved to now (VICTORY_LATE_FRAME=1)");

/// `VICTORY_LATE_FRAME=1|0`: when enabled, a frame-event wait that comes after its boundary
/// returns at once and restarts the interval grid at `now` (`pace`). Defaults to `false` at stock
/// 30 fps (every wait held to the next boundary) and `true` whenever `VICTORY_FPS` is active or
/// the interval is `<= 20 ms` (preventing 60->30 fps double-buffer cadence cliffs).
fn late_override() -> Option<bool> {
    static OVR: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *OVR.get_or_init(|| match std::env::var("VICTORY_LATE_FRAME").ok().as_deref().map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("1") || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") => Some(true),
        Some(s) if s.eq_ignore_ascii_case("0") || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") => Some(false),
        _ => None,
    })
}

fn late_enabled(override_val: Option<bool>, fps_active: bool, len_us: u64) -> bool {
    if let Some(v) = override_val {
        return v;
    }
    fps_active || (len_us > 0 && len_us <= 20_000)
}

fn late_on(len_us: u64) -> bool {
    late_enabled(late_override(), crate::fps::active(), len_us)
}

/// Cap for draining DXGI's frame-latency waitable handle in `wait_frame_event`:
/// non-blocking (`0 ms`) when unlocked immediate tearing is active; otherwise scaled with the
/// active interval down to `4 ms` (so 120/240 fps never stall on a 16 ms floor).
fn waitable_cap_ms(effective_us: u64, timeout_ms: u32, immediate: bool) -> u32 {
    if effective_us == 0 && immediate {
        return 0;
    }
    let interval_ms = if effective_us == 0 {
        16
    } else {
        ((effective_us / 1000) as u32).clamp(4, 50)
    };
    timeout_ms.min(interval_ms)
}

/// What a frame-event wait at `now` does, `next` being the boundary due (0: none yet): the time
/// it returns at (never before `now`), the boundary due after it, and whether it was late.
///
/// `late` off: the next boundary after `now`, each boundary once (`next_boundary`).
/// `late` on: a wait at or before its boundary is held to it (`next`, next due `next + len`).
/// A wait past its boundary returns at once and moves the interval grid to `now` (`now`, next
/// due `now + len`), so a slow frame takes its actual duration rather than waiting for a second
/// boundary while the next frame still receives a full interval before its deadline instead of
/// falling permanently behind an unrecoverable grid. Showing is unchanged: the present itself
/// still waits for the display's vertical blank.
fn pace(now: u64, len: u64, next: u64, late: bool) -> (u64, u64, Late) {
    if !late || next == 0 {
        let target = next_boundary(now, len, next);
        return (target, target + len, Late::No);
    }
    if now <= next {
        return (next, next + len, Late::No);
    }
    (now, now + len, Late::Moved)
}

/// Count late waits and the microseconds they arrived past their boundary.
fn count_late(late: Late, behind_us: u64) {
    match late {
        Late::No => return,
        Late::Moved => LATE_MOVED.hit(),
    };
    host::meter::count("gfx: microseconds late frame-event waits came after their boundary (VICTORY_LATE_FRAME=1)", behind_us, false);
}

#[cfg(test)]
#[test]
fn a_late_frame_wait_returns_at_once_and_moves_the_grid() {
    // Off: as `next_boundary`, whatever the lateness.
    assert_eq!(pace(307, 100, 300, false), (400, 500, Late::No));
    assert_eq!(pace(10, 100, 0, false), (100, 200, Late::No));
    // On. The first wait and a wait at or before its boundary are held to the boundary.
    assert_eq!(pace(10, 100, 0, true), (100, 200, Late::No));
    assert_eq!(pace(210, 100, 300, true), (300, 400, Late::No));
    assert_eq!(pace(300, 100, 300, true), (300, 400, Late::No), "on the boundary is on time");
    // Late by a small overrun: returns at once and restarts the grid at now.
    assert_eq!(pace(307, 100, 300, true), (307, 407, Late::Moved));
    assert_eq!(pace(390, 100, 407, true), (407, 507, Late::No), "the frame after is paced to the moved grid");
    // Late by over one or two intervals: same rule, grid restarts at now with no catch-up burst.
    assert_eq!(pace(450, 100, 300, true), (450, 550, Late::Moved));
    assert_eq!(pace(501, 100, 300, true), (501, 601, Late::Moved));
    assert_eq!(pace(590, 100, 601, true), (601, 701, Late::No), "held to the moved grid");
    // Recovery with tight frames (work = 95% of interval): after one slow frame (120%),
    // subsequent 95% frames immediately resume paced waits at interval cadence.
    let mut next = 300;
    let (t1, after1, late1) = pace(320, 100, next, true);
    assert_eq!((t1, after1, late1), (320, 420, Late::Moved));
    next = after1;
    let (t2, after2, late2) = pace(t1 + 95, 100, next, true);
    assert_eq!((t2, after2, late2), (420, 520, Late::No));
    next = after2;
    let (t3, after3, late3) = pace(t2 + 95, 100, next, true);
    assert_eq!((t3, after3, late3), (520, 620, Late::No));
    // Invariant: a wait never returns before `now`, and the next boundary is always `t + len`.
    for now in 0..700 {
        for next in [0, 100, 300, 333, 601] {
            for late in [false, true] {
                let (t, after, _) = pace(now, 100, next, late);
                assert!(t >= now && after == t + 100, "now {now} next {next} late {late}: {t} {after}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn frame_waits_return_once_a_boundary() {
    assert_eq!(next_boundary(10, 100, 0), 100);
    assert_eq!(next_boundary(100, 100, 200), 200, "the boundary just returned is not returned again");
    assert_eq!(next_boundary(450, 100, 200), 500, "a late wait takes the next boundary, not a missed one");
}

/// The pacing timer blocks about as long as asked (not spinning: the thread's processor time
/// stays small).
#[cfg(test)]
#[test]
fn the_pacing_timer_blocks_for_its_time() {
    let t = std::time::Instant::now();
    assert!(timer_to(5000), "a high-resolution waitable timer on this system");
    let us = t.elapsed().as_micros();
    assert!((4500..20000).contains(&us), "blocked {us} us for 5000");
}

fn clock_us() -> u64 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

fn pace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FRAME_PACE").as_deref() != Ok("0"))
}

/// A frame-event wait as the console's: it returns at the next boundary of the frame interval the
/// game set (an origin event at offset 0 is the interval's start), once per boundary, so the game
/// loop runs at the console's rate and not at the PC's (gate4c: about 300 presents a second
/// against the game's 33,333 us). `VICTORY_FRAME_PACE=0`: not held. False: the timeout came first.
/// Block the calling thread `us` microseconds on a high-resolution waitable timer (false: the
/// system has none).
fn timer_to(us: u64) -> bool {
    use windows::Win32::System::Threading::*;
    thread_local! {
        static TIMER: Option<windows::Win32::Foundation::HANDLE> = unsafe { CreateWaitableTimerExW(None, windows::core::PCWSTR::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0) }.ok();
    }
    TIMER.with(|t| {
        let Some(t) = *t else { return false };
        // Relative, in 100 ns units.
        let due = -(us as i64 * 10);
        unsafe { SetWaitableTimer(t, &due, 0, None, None, false) }.is_ok() && unsafe { WaitForSingleObject(t, INFINITE) } == windows::Win32::Foundation::WAIT_OBJECT_0
    })
}

fn paced_wait(timeout_ms: u32) -> bool {
    let len = effective_interval_us();
    if len == 0 || !pace_on() {
        return true;
    }
    let _wait = host::meter::waiting();
    let now = clock_us();
    let due = NEXT_US.load(Relaxed);
    let (target, after, late) = pace(now, len, due, late_on(len));
    if target - now > timeout_ms as u64 * 1000 {
        std::thread::sleep(std::time::Duration::from_millis(timeout_ms as u64));
        return false;
    }
    PACED.hit();
    // A high-resolution timer to the boundary (blocked, not spun); a millisecond's sleep and a
    // spin where the system has none.
    let spun = std::time::Instant::now();
    // (The timer to 300 us before the boundary, then a short spin: the boundary kept to the microsecond.)
    if target - now > 300 && timer_to(target - now - 300) {
        while clock_us() < target {
            std::thread::yield_now();
        }
    } else {
        if target - now > 1500 {
            std::thread::sleep(std::time::Duration::from_micros(target - now - 1000));
        }
        while clock_us() < target {
            std::thread::yield_now();
        }
    }
    host::meter::count("gfx: frame pacing wait, microseconds", spun.elapsed().as_micros() as u64, false);
    count_late(late, now.saturating_sub(due));
    NEXT_US.store(after, Relaxed);
    true
}

// ---- opt-in live G-buffer / HDR RTV BMP dumper (`VICTORY_DUMP_RTVS=1`) ----

pub(crate) fn dump_rtvs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) && std::env::var("VICTORY_DUMP_RTVS").as_deref() == Ok("1"))
}

struct RtvRef(ID3D12Resource);
unsafe impl Send for RtvRef {}

static RTV_VIEWS: Mutex<Option<HashMap<usize, RtvRef>>> = Mutex::new(None);
#[derive(Default)]
struct FrameRtvs {
    gbuf: Vec<(usize, RtvRef)>,
    extra: Vec<(usize, RtvRef)>,
}
static FRAME_RTVS: Mutex<Option<FrameRtvs>> = Mutex::new(None);

pub(crate) fn note_rtv_view(handle: usize, real: *mut c_void) {
    if !dump_rtvs_on() {
        return;
    }
    let mut g = RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if real.is_null() {
        map.remove(&handle);
        return;
    }
    if let Some(r) = unsafe { ID3D12Resource::from_raw_borrowed(&real) } {
        map.insert(handle, RtvRef(r.clone()));
    }
}

pub(crate) fn note_bound_rtvs(handles: &[usize]) {
    if !dump_rtvs_on() || handles.is_empty() {
        return;
    }
    let resolved: Vec<(usize, ID3D12Resource)> = {
        let g = RTV_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_ref() else { return };
        handles.iter().filter_map(|h| m.get(h).map(|r| (r.0.as_raw() as usize, r.0.clone()))).collect()
    };
    if resolved.is_empty() {
        return;
    }
    let mut fg = FRAME_RTVS.lock().unwrap_or_else(|e| e.into_inner());
    let fr = fg.get_or_insert_with(FrameRtvs::default);
    if resolved.len() >= 4 {
        fr.gbuf = resolved.into_iter().map(|(p, r)| (p, RtvRef(r))).collect();
        return;
    }
    for (p, r) in resolved {
        if fr.extra.len() >= 6 || fr.gbuf.iter().any(|(q, _)| *q == p) || fr.extra.iter().any(|(q, _)| *q == p) {
            continue;
        }
        let d = unsafe { r.GetDesc() };
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Width >= 1280 && d.Height >= 720 {
            fr.extra.push((p, RtvRef(r)));
        }
    }
}

fn clear_frame_rtvs() {
    if let Some(fr) = FRAME_RTVS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        fr.gbuf.clear();
        fr.extra.clear();
    }
}

fn rtv_format_supported(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_TYPELESS
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8A8_TYPELESS
            | DXGI_FORMAT_R10G10B10A2_UNORM
            | DXGI_FORMAT_R10G10B10A2_TYPELESS
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R16G16B16A16_TYPELESS
            | DXGI_FORMAT_R11G11B10_FLOAT
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R8_UNORM
    )
}

fn f11(b: u32) -> f32 {
    let e = (b >> 6) & 0x1f;
    let m = (b & 0x3f) as f32;
    match e {
        0 => m * 2f32.powi(-20),
        31 => if m != 0.0 { f32::NAN } else { f32::INFINITY },
        _ => (1.0 + m / 64.0) * 2f32.powi(e as i32 - 15),
    }
}

fn f10(b: u32) -> f32 {
    let e = (b >> 5) & 0x1f;
    let m = (b & 0x1f) as f32;
    match e {
        0 => m * 2f32.powi(-19),
        31 => if m != 0.0 { f32::NAN } else { f32::INFINITY },
        _ => (1.0 + m / 32.0) * 2f32.powi(e as i32 - 15),
    }
}

fn half_ieee(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10 & 0x1f) as i32, (h & 0x3ff) as f32);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m != 0.0 { f32::NAN } else { s * f32::INFINITY },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn write_bgra_bmp(path: &std::path::Path, w: i32, h: i32, bgra: &[u8]) -> std::io::Result<()> {
    let pixel_bytes = (w as u32) * (h as u32) * 4;
    let file_size = 54 + pixel_bytes;
    let mut hdr = [0u8; 54];
    hdr[0..2].copy_from_slice(b"BM");
    hdr[2..6].copy_from_slice(&file_size.to_le_bytes());
    hdr[10..14].copy_from_slice(&54u32.to_le_bytes());
    hdr[14..18].copy_from_slice(&40u32.to_le_bytes());
    hdr[18..22].copy_from_slice(&w.to_le_bytes());
    hdr[22..26].copy_from_slice(&(-h).to_le_bytes()); // top-down
    hdr[26..28].copy_from_slice(&1u16.to_le_bytes());
    hdr[28..30].copy_from_slice(&32u16.to_le_bytes());
    hdr[34..38].copy_from_slice(&pixel_bytes.to_le_bytes());
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let mut f = std::fs::File::create(path)?;
    use std::io::Write;
    f.write_all(&hdr)?;
    f.write_all(bgra)
}

unsafe fn dump_frame_rtvs(pr: &Presenter, list: &ID3D12GraphicsCommandList, l7: &ID3D12GraphicsCommandList7, present_n: u64) {
    let items: Vec<(String, ID3D12Resource)> = {
        let mut fg = FRAME_RTVS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fr) = fg.as_mut() else { return };
        let mut out = Vec::new();
        for (i, (_, r)) in fr.gbuf.drain(..).enumerate() {
            out.push((format!("gbuf{i}"), r.0));
        }
        for (i, (_, r)) in fr.extra.drain(..).enumerate() {
            out.push((format!("rtv{i}"), r.0));
        }
        out
    };
    if items.is_empty() {
        return;
    }
    let mut jobs: Vec<(String, ReadBack, u32, u32)> = Vec::new();
    for (tag, res) in items {
        let d = unsafe { res.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width < 1280 || d.Height < 720 || !rtv_format_supported(d.Format) {
            continue;
        }
        let rect = RECT { left: 0, top: 0, right: d.Width as i32, bottom: d.Height as i32 };
        let m = crate::layouts::own_move(l7, &res, Some(0), D3D12_BARRIER_LAYOUT_COPY_SOURCE, 0);
        match unsafe { read_back(pr, list, &res, rect) } {
            Ok(rb) => jobs.push((tag, rb, d.Width as u32, d.Height as u32)),
            Err(e) => host::log!("gfx: rtv dump p{present_n} {tag} read_back failed: {e}"),
        }
        m.back(l7);
    }
    if jobs.is_empty() {
        return;
    }
    let run = std::env::var("VICTORY_RUN").unwrap_or_else(|_| "run".into());
    let dir = host::paths::logs_dir().join(format!("{run}-stills"));
    std::thread::spawn(move || {
        for (tag, rb, w, h) in jobs {
            let fmt = rb.format;
            unsafe {
                let Ok(ev) = CreateEventW(None, false, false, None) else { continue };
                let ok = rb.fence.SetEventOnCompletion(rb.value, ev).is_ok() && WaitForSingleObject(ev, 10_000) == WAIT_OBJECT_0;
                let _ = CloseHandle(ev);
                if !ok {
                    continue;
                }
                let mut p = std::ptr::null_mut();
                if rb.buf.Map(0, None, Some(&mut p)).is_err() {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(p as *const u8, rb.pitch * h as usize);
                let (mut nz, mut nan, mut inf, mut neg) = (0u64, 0u64, 0u64, 0u64);
                let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
                let unit = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let bpp: usize = match fmt {
                    DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => 8,
                    DXGI_FORMAT_R8_UNORM => 1,
                    _ => 4,
                };
                for y in 0..h as usize {
                    let row = &bytes[y * rb.pitch..];
                    let dst = &mut bgra[y * w as usize * 4..];
                    for x in 0..w as usize {
                        let px = &row[x * bpp..x * bpp + bpp];
                        let [b, g, r] = match fmt {
                            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => {
                                if px[0] | px[1] | px[2] != 0 { nz += 1; }
                                [px[2], px[1], px[0]]
                            }
                            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => {
                                if px[0] | px[1] | px[2] != 0 { nz += 1; }
                                [px[0], px[1], px[2]]
                            }
                            DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => {
                                let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                                if v & 0x3fff_ffff != 0 { nz += 1; }
                                [(v >> 22 & 0xff) as u8, (v >> 12 & 0xff) as u8, (v >> 2 & 0xff) as u8]
                            }
                            DXGI_FORMAT_R8_UNORM => {
                                if px[0] != 0 { nz += 1; }
                                [px[0], px[0], px[0]]
                            }
                            DXGI_FORMAT_R16G16_FLOAT => {
                                let c0 = half_ieee(u16::from_le_bytes([px[0], px[1]]));
                                let c1 = half_ieee(u16::from_le_bytes([px[2], px[3]]));
                                if c0.is_nan() || c1.is_nan() { nan += 1; [255, 0, 255] }
                                else if c0.is_infinite() || c1.is_infinite() { inf += 1; [255, 0, 255] }
                                else {
                                    if c0 < 0.0 || c1 < 0.0 { neg += 1; }
                                    if c0 != 0.0 || c1 != 0.0 { nz += 1; }
                                    [0, unit(c1), unit(c0)]
                                }
                            }
                            DXGI_FORMAT_R11G11B10_FLOAT => {
                                let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                                let (cr, cg, cb) = (f11(v & 0x7ff), f11((v >> 11) & 0x7ff), f10((v >> 22) & 0x3ff));
                                if cr.is_nan() || cg.is_nan() || cb.is_nan() { nan += 1; [255, 0, 255] }
                                else if cr.is_infinite() || cg.is_infinite() || cb.is_infinite() { inf += 1; [255, 0, 255] }
                                else {
                                    if cr != 0.0 || cg != 0.0 || cb != 0.0 { nz += 1; }
                                    [unit(srgb(cb / (1.0 + cb))), unit(srgb(cg / (1.0 + cg))), unit(srgb(cr / (1.0 + cr)))]
                                }
                            }
                            _ => {
                                let cr = half_ieee(u16::from_le_bytes([px[0], px[1]]));
                                let cg = half_ieee(u16::from_le_bytes([px[2], px[3]]));
                                let cb = half_ieee(u16::from_le_bytes([px[4], px[5]]));
                                if cr.is_nan() || cg.is_nan() || cb.is_nan() { nan += 1; [255, 0, 255] }
                                else if cr.is_infinite() || cg.is_infinite() || cb.is_infinite() { inf += 1; [255, 0, 255] }
                                else {
                                    if cr < 0.0 || cg < 0.0 || cb < 0.0 { neg += 1; }
                                    if cr != 0.0 || cg != 0.0 || cb != 0.0 { nz += 1; }
                                    [unit(srgb(cb.max(0.0) / (1.0 + cb.max(0.0)))), unit(srgb(cg.max(0.0) / (1.0 + cg.max(0.0)))), unit(srgb(cr.max(0.0) / (1.0 + cr.max(0.0))))]
                                }
                            }
                        };
                        dst[x * 4] = b;
                        dst[x * 4 + 1] = g;
                        dst[x * 4 + 2] = r;
                        dst[x * 4 + 3] = 255;
                    }
                }
                rb.buf.Unmap(0, None);
                let out_path = dir.join(format!("frame-{present_n:05}-{tag}-f{}.bmp", fmt.0));
                let saved = write_bgra_bmp(&out_path, w as i32, h as i32, &bgra);
                host::log!("gfx: rtv dump p{present_n} {tag} {w}x{h} fmt={}: nonzero={nz} nan={nan} inf={inf} neg={neg} -> {} ({saved:?})", fmt.0, out_path.display());
            }
        }
    });
}

// D3D12XBOX_SCHEDULE_FRAME_OBJECT_LIST / D3D12XBOX_WAIT_FRAME_OBJECT_LIST layouts and flags.
#[repr(C)]
struct ScheduleFrameObjectList {
    count: u32,
    objects: *const HANDLE,
}

#[repr(C)]
struct WaitFrameObjectList {
    count: u32,
    objects: *const HANDLE,
    signaled_object_index: *mut u32,
}

const WAIT_FLAG_WAIT_ALL: u32 = 0x1;
const WAIT_FLAG_PROCESS_TOKEN_ON_TIMEOUT: u32 = 0x2;
const SIGNALED_OBJECT_NONE: u32 = 0xFFFF_FFFF;
const SIGNALED_OBJECT_PRIMARY: u32 = 0xFFFF_FFFE;

static SCHEDULED_HANDLES: Mutex<Option<HashMap<u32, Vec<usize>>>> = Mutex::new(None);
static WAIT_FRAME_LOGS: AtomicU32 = AtomicU32::new(0);
static WAITABLE_CAPPED: host::Counter = host::Counter::new("gfx: frame-event waits where DXGI frame-latency handle did not signal within cap (proceeded on interval timer)");
static WAIT_TIMEOUTS: host::Counter = host::Counter::new("gfx: frame-event waits that timed out (returned S_FALSE)");

const FRAME_EVENT_ORIGIN: u32 = 0;

fn signal_scheduled(ty: u32) {
    let handles: Vec<usize> = {
        let g = SCHEDULED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().and_then(|m| m.get(&ty)).cloned().unwrap_or_default()
    };
    for h in handles {
        if h != 0 {
            let handle = HANDLE(h as *mut c_void);
            // Ancillary signal objects may be events or semaphores.
            if unsafe { SetEvent(handle) }.is_err() {
                let _ = unsafe { ReleaseSemaphore(handle, 1, None) };
            }
        }
    }
}

/// Wait on the next frame-interval boundary AND ancillary wait handles together.
/// Returns: `Ok(None)` if the primary frame event fired (or all fired under `wait_all`),
/// `Ok(Some(i))` if ancillary handle `i` fired first (when `!wait_all`), or `Err(())` on timeout.
fn wait_with_ancillary(timeout_ms: u32, ancillary: &[HANDLE], wait_all: bool) -> Result<Option<u32>, ()> {
    use windows::Win32::System::Threading::*;
    let len = effective_interval_us();
    let paced = len != 0 && pace_on();
    if !paced {
        if ancillary.is_empty() {
            return Ok(None);
        }
        if !wait_all {
            // Primary interval is immediate when pacing is off; check if an ancillary handle is already ready first.
            let r = unsafe { WaitForMultipleObjectsEx(ancillary, false, 0, true) };
            let idx = r.0.wrapping_sub(WAIT_OBJECT_0.0);
            if (idx as usize) < ancillary.len() {
                return Ok(Some(idx));
            }
            return Ok(None);
        }
        let r = {
            let _wait = host::meter::waiting();
            unsafe { WaitForMultipleObjectsEx(ancillary, true, timeout_ms, true) }
        };
        return if r == WAIT_TIMEOUT { Err(()) } else { Ok(None) };
    }

    let _wait = host::meter::waiting();
    let now = clock_us();
    let due_at = NEXT_US.load(Relaxed);
    let (target, after, late) = pace(now, len, due_at, late_on(len));
    let rem_us = target.saturating_sub(now);
    let timer = unsafe { CreateWaitableTimerExW(None, windows::core::PCWSTR::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0) }
        .or_else(|_| unsafe { CreateWaitableTimerW(None, false, windows::core::PCWSTR::null()) });
    let Ok(timer) = timer else {
        return if paced_wait(timeout_ms) { Ok(None) } else { Err(()) };
    };
    let due = -((rem_us.max(1)) as i64 * 10);
    let _ = unsafe { SetWaitableTimer(timer, &due, 0, None, None, false) };
    let mut all = Vec::with_capacity(1 + ancillary.len());
    all.push(timer);
    all.extend_from_slice(ancillary);
    let r = unsafe { WaitForMultipleObjectsEx(&all, wait_all, timeout_ms, true) };
    let _ = unsafe { CloseHandle(timer) };
    if r == WAIT_TIMEOUT {
        return Err(());
    }
    let idx = r.0.wrapping_sub(WAIT_OBJECT_0.0);
    if !wait_all && idx >= 1 && (idx as usize) <= ancillary.len() {
        return Ok(Some(idx - 1));
    }
    PACED.hit();
    count_late(late, now.saturating_sub(due_at));
    NEXT_US.store(after, Relaxed);
    Ok(None)
}

/// Device slot 79: ScheduleFrameEventX(type, offset_us, ancillary_signal_list, flags).
pub(crate) unsafe extern "system" fn schedule_frame_event(_dev: *mut c_void, ty: u32, offset_us: u32, ancillary_list: *mut c_void, flags: u32) -> HRESULT {
    let _ours = crate::ours_at(111, "schedule_frame_event");
    let mut handles = Vec::new();
    if !ancillary_list.is_null() {
        let list = unsafe { &*(ancillary_list as *const ScheduleFrameObjectList) };
        if list.count > 0 && !list.objects.is_null() {
            let slice = unsafe { std::slice::from_raw_parts(list.objects, list.count as usize) };
            handles.extend(slice.iter().map(|h| h.0 as usize));
        }
    }
    host::log!("gfx: frame event {ty} scheduled at {offset_us} us, ancillary {}, flags {flags:#x}", handles.len());
    let mut g = SCHEDULED_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if handles.is_empty() {
        map.remove(&ty);
    } else {
        map.insert(ty, handles);
    }
    S_OK
}

/// Device slot 80: WaitFrameEventX(type, timeout_ms, ancillary_wait_list, flags, token).
/// Frame events tick on the console's frame-interval timer, not on Present: DXGI's frame-latency
/// waitable object is drained with a short cap so a present thread waiting on this thread can
/// never deadlock when `timeout_ms` is `INFINITE` (`0xFFFFFFFF`). Timeouts return `S_FALSE`.
pub(crate) unsafe extern "system" fn wait_frame_event(_dev: *mut c_void, ty: u32, timeout_ms: u32, ancillary_list: *mut c_void, flags: u32, token: *mut u64) -> HRESULT {
    if host::is_closing() {
        std::thread::sleep(std::time::Duration::from_millis(50));
        return S_FALSE;
    }
    let _ours = crate::ours_at(112, "wait_frame_event");
    let (ancillary, out_idx): (&[HANDLE], *mut u32) = if !ancillary_list.is_null() {
        let list = unsafe { &*(ancillary_list as *const WaitFrameObjectList) };
        let hs = if list.count > 0 && !list.objects.is_null() {
            unsafe { std::slice::from_raw_parts(list.objects, list.count as usize) }
        } else {
            &[]
        };
        (hs, list.signaled_object_index)
    } else {
        (&[], std::ptr::null_mut())
    };
    if WAIT_FRAME_LOGS.fetch_add(1, Relaxed) < 16 {
        host::log!("gfx: wait_frame_event(ty={ty}, timeout_ms={timeout_ms:#x}, ancillary={}, flags={flags:#x})", ancillary.len());
    }
    let set_idx = |v: u32| {
        if !out_idx.is_null() {
            unsafe { *out_idx = v };
        }
    };
    let write_token = || {
        if !token.is_null() {
            // Only ORIGIN (type 0) produces a new frame pipeline token; other event types observe
            // the current token without double-incrementing.
            let v = if ty == FRAME_EVENT_ORIGIN {
                TOKEN.fetch_add(1, Relaxed) + 1
            } else {
                TOKEN.load(Relaxed)
            };
            unsafe { *token = v };
        }
    };

    let wait_all = flags & WAIT_FLAG_WAIT_ALL != 0;
    if timeout_ms != 0 {
        if !ancillary.is_empty() {
            match wait_with_ancillary(timeout_ms, ancillary, wait_all) {
                Err(()) => {
                    WAIT_TIMEOUTS.hit();
                    set_idx(SIGNALED_OBJECT_NONE);
                    if flags & WAIT_FLAG_PROCESS_TOKEN_ON_TIMEOUT != 0 {
                        write_token();
                    }
                    return S_FALSE;
                }
                Ok(Some(i)) => {
                    set_idx(i);
                    return S_OK;
                }
                Ok(None) => {}
            }
        } else if !paced_wait(timeout_ms) {
            WAIT_TIMEOUTS.hit();
            set_idx(SIGNALED_OBJECT_NONE);
            if flags & WAIT_FLAG_PROCESS_TOKEN_ON_TIMEOUT != 0 {
                write_token();
            }
            return S_FALSE;
        }
        // Drain DXGI's frame-latency waitable object if ready, with a short cap so a present
        // thread blocked behind this wait can never deadlock (especially for timeout_ms=INFINITE).
        let h = WAITABLE.load(Acquire);
        if h == 0 {
            EARLY_WAITS.hit();
        } else {
            let cap_ms = waitable_cap_ms(effective_interval_us(), timeout_ms, IMMEDIATE_PRESENT.load(Acquire));
            let r = {
                let _wait = host::meter::waiting();
                unsafe { WaitForSingleObjectEx(HANDLE(h as *mut c_void), cap_ms, true) }
            };
            if r == WAIT_TIMEOUT {
                WAITABLE_CAPPED.hit();
            }
        }
    } else if !ancillary.is_empty() && !wait_all {
        let r = unsafe { WaitForMultipleObjectsEx(ancillary, false, 0, true) };
        let idx = r.0.wrapping_sub(WAIT_OBJECT_0.0);
        if (idx as usize) < ancillary.len() {
            set_idx(idx);
            return S_OK;
        }
    }

    signal_scheduled(ty);
    set_idx(SIGNALED_OBJECT_PRIMARY);
    write_token();
    S_OK
}

// exe: C-01#13
/// Device slot 81: (token, kinds, count in/out, records). No statistics yet: count 0, counted.
pub(crate) unsafe extern "system" fn frame_statistics(_dev: *mut c_void, _token: u64, _kinds: u32, count: *mut u32, _out: *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(113, "frame_statistics");
    FRAME_STATS.hit();
    if !count.is_null() {
        unsafe { *count = 0 };
    }
    S_OK
}

#[cfg(test)]
#[test]
fn wait_frame_event_never_deadlocks_and_honors_timeout_and_ancillary() {
    use windows::Win32::System::Threading::{CreateEventW, CreateSemaphoreW, ResetEvent, SetEvent, WaitForSingleObject};
    let prev_waitable = WAITABLE.load(Acquire);
    let prev_interval = INTERVAL_US.load(Relaxed);

    // 1. An unsignaled DXGI WAITABLE handle with INFINITE timeout must NOT deadlock, and
    //    scheduled ancillary objects work for both events and semaphores.
    let unsignaled = unsafe { CreateEventW(None, true, false, windows::core::PCWSTR::null()) }.unwrap();
    let sched_ev = unsafe { CreateEventW(None, true, false, windows::core::PCWSTR::null()) }.unwrap();
    let sched_sem = unsafe { CreateSemaphoreW(None, 0, 4, windows::core::PCWSTR::null()) }.unwrap();
    let sched_arr = [sched_ev, sched_sem];
    WAITABLE.store(unsignaled.0 as usize, Release);
    INTERVAL_US.store(16_000, Relaxed);
    NEXT_US.store(0, Relaxed);

    let mut sched = ScheduleFrameObjectList { count: 2, objects: sched_arr.as_ptr() };
    let hr = unsafe { schedule_frame_event(std::ptr::null_mut(), 0, 0, (&mut sched as *mut ScheduleFrameObjectList).cast(), 0) };
    assert_eq!(hr, S_OK);

    let mut tok = 0u64;
    let mut out_idx = 0u32;
    let mut wl = WaitFrameObjectList { count: 0, objects: std::ptr::null(), signaled_object_index: &mut out_idx };
    let t0 = std::time::Instant::now();
    let hr = unsafe { wait_frame_event(std::ptr::null_mut(), 0, INFINITE, (&mut wl as *mut WaitFrameObjectList).cast(), 0, &mut tok) };
    assert_eq!(hr, S_OK);
    assert!(tok > 0);
    assert_eq!(out_idx, SIGNALED_OBJECT_PRIMARY);
    assert!(t0.elapsed().as_millis() < 500, "wait_frame_event blocked too long on unsignaled WAITABLE");
    assert_eq!(unsafe { WaitForSingleObject(sched_ev, 0) }, WAIT_OBJECT_0, "scheduled ancillary event must be signaled");
    assert_eq!(unsafe { WaitForSingleObject(sched_sem, 0) }, WAIT_OBJECT_0, "scheduled ancillary semaphore must be released");

    // 1b. Non-origin event type (DISPLAY_FLIP = 2) does not advance TOKEN.
    let mut tok_flip = 0u64;
    let hr = unsafe { wait_frame_event(std::ptr::null_mut(), 2, 0, std::ptr::null_mut(), 0, &mut tok_flip) };
    assert_eq!(hr, S_OK);
    assert_eq!(tok_flip, tok, "non-origin frame event must not double-increment token");

    // 2. Timeout shorter than remaining interval returns S_FALSE (success), not failure HRESULT.
    let _ = unsafe { ResetEvent(sched_ev) };
    INTERVAL_US.store(500_000, Relaxed);
    NEXT_US.store(clock_us() + 500_000, Relaxed);
    let tok_before = tok;
    out_idx = 0;
    let hr = unsafe { wait_frame_event(std::ptr::null_mut(), 0, 5, (&mut wl as *mut WaitFrameObjectList).cast(), 0, &mut tok) };
    assert_eq!(hr, S_FALSE, "timeout must return S_FALSE");
    assert_eq!(out_idx, SIGNALED_OBJECT_NONE);
    assert_eq!(tok, tok_before, "token unchanged without PROCESS_TOKEN_ON_TIMEOUT");

    // 3. PROCESS_TOKEN_ON_TIMEOUT writes a new token even on S_FALSE timeout.
    let hr = unsafe {
        wait_frame_event(
            std::ptr::null_mut(),
            0,
            5,
            (&mut wl as *mut WaitFrameObjectList).cast(),
            WAIT_FLAG_PROCESS_TOKEN_ON_TIMEOUT,
            &mut tok,
        )
    };
    assert_eq!(hr, S_FALSE);
    assert_eq!(tok, tok_before + 1);

    // 4. Signaled ancillary wait handle wakes WaitFrameEventX immediately and reports index 0.
    let anc = unsafe { CreateEventW(None, true, true, windows::core::PCWSTR::null()) }.unwrap();
    let mut wl_anc = WaitFrameObjectList { count: 1, objects: &anc, signaled_object_index: &mut out_idx };
    out_idx = SIGNALED_OBJECT_NONE;
    let hr = unsafe { wait_frame_event(std::ptr::null_mut(), 0, 100, (&mut wl_anc as *mut WaitFrameObjectList).cast(), 0, &mut tok) };
    assert_eq!(hr, S_OK);
    assert_eq!(out_idx, 0);

    // Clean up global state.
    let _ = unsafe { SetEvent(unsignaled) };
    let _ = unsafe { CloseHandle(unsignaled) };
    let _ = unsafe { CloseHandle(sched_ev) };
    let _ = unsafe { CloseHandle(sched_sem) };
    let _ = unsafe { CloseHandle(anc) };
    let _ = unsafe { schedule_frame_event(std::ptr::null_mut(), 0, 0, std::ptr::null_mut(), 0) };
    WAITABLE.store(prev_waitable, Release);
    INTERVAL_US.store(prev_interval, Relaxed);
    NEXT_US.store(0, Relaxed);
}

#[cfg(test)]
#[test]
fn vsync_late_frame_and_waitable_policies_scale_for_60_120_and_unlocked() {
    assert_eq!(parse_vsync(None), VsyncMode::Auto);
    assert_eq!(parse_vsync(Some("auto")), VsyncMode::Auto);
    assert_eq!(parse_vsync(Some("0")), VsyncMode::Off);
    assert_eq!(parse_vsync(Some("off")), VsyncMode::Off);
    assert_eq!(parse_vsync(Some("1")), VsyncMode::On);
    assert_eq!(parse_vsync(Some("on")), VsyncMode::On);

    // Auto keeps VSync at stock 30 fps, switches to VRR/ALLOW_TEARING when VICTORY_FPS is active.
    assert_eq!(present_args(VsyncMode::Auto, false, true), (1, DXGI_PRESENT(0)));
    assert_eq!(present_args(VsyncMode::Auto, true, true), (0, DXGI_PRESENT_ALLOW_TEARING));
    assert_eq!(present_args(VsyncMode::Auto, true, false), (0, DXGI_PRESENT(0)));
    assert_eq!(present_args(VsyncMode::On, true, true), (1, DXGI_PRESENT(0)));
    assert_eq!(present_args(VsyncMode::Off, false, true), (0, DXGI_PRESENT_ALLOW_TEARING));

    // Late-frame re-anchoring defaults off at stock 30 fps, on for <=20 ms or VICTORY_FPS, and respects overrides.
    assert!(!late_enabled(None, false, 33_333));
    assert!(late_enabled(None, false, 16_667));
    assert!(late_enabled(None, true, 33_333));
    assert!(!late_enabled(Some(false), true, 16_667));
    assert!(late_enabled(Some(true), false, 33_333));

    // Waitable drain timeout scales down below 16 ms for 120/240 fps and is 0 when unlocked+immediate.
    assert_eq!(waitable_cap_ms(33_333, INFINITE, false), 33);
    assert_eq!(waitable_cap_ms(16_667, INFINITE, true), 16);
    assert_eq!(waitable_cap_ms(8_333, INFINITE, true), 8);
    assert_eq!(waitable_cap_ms(4_167, INFINITE, true), 4);
    assert_eq!(waitable_cap_ms(0, INFINITE, true), 0);
    assert_eq!(waitable_cap_ms(0, INFINITE, false), 16);
    assert_eq!(waitable_cap_ms(33_333, 5, false), 5);

    // effective_interval_us follows VICTORY_FPS cap/unlocked once INTERVAL_US is non-zero.
    let prev = INTERVAL_US.swap(33_333, Relaxed);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Stock)));
    assert_eq!(effective_interval_us(), 33_333);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Cap(60))));
    assert_eq!(effective_interval_us(), 16_667);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Cap(90))));
    assert_eq!(effective_interval_us(), 11_111);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Cap(120))));
    assert_eq!(effective_interval_us(), 8_333);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Unlocked)));
    assert_eq!(effective_interval_us(), 0);
    INTERVAL_US.store(0, Relaxed);
    crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Cap(60))));
    assert_eq!(effective_interval_us(), 0, "does not pace before SetFrameIntervalX");
    crate::fps::TEST_MODE.with(|t| t.set(None));
    INTERVAL_US.store(prev, Relaxed);
}
