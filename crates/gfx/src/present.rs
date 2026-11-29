//! The present (PLAN section 6): a flip-model swap chain on the game's own window, made at the
//! first present at the presented surface's size. A present is one pass that copies the given
//! rectangle of the given plane into the swap chain's buffer, then the flip. Pacing is the swap
//! chain's frame-latency wait, answered at the game's own frame-wait method.

use std::ffi::c_void;
use std::sync::atomic::{AtomicIsize, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::{Interface, HRESULT};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, WaitForSingleObjectEx, INFINITE};

use crate::typed;

static WINDOW: AtomicIsize = AtomicIsize::new(0);
static WAITABLE: AtomicUsize = AtomicUsize::new(0);
static TOKEN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn set_window(w: HWND) {
    WINDOW.store(w.0 as isize, Relaxed);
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
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: surface.Width as u32,
            Height: surface.Height,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32,
            ..Default::default()
        };
        let swap: IDXGISwapChain3 = factory.CreateSwapChainForHwnd(q, hwnd, &desc, None, None)?.cast()?;
        let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        WAITABLE.store(swap.GetFrameLatencyWaitableObject().0 as usize, Release);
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
        host::log!("gfx: swap chain {}x{} format {} on window {:?}, {BUFFERS} buffers", desc.Width, desc.Height, format.0, hwnd.0);
        Ok(Presenter { swap, queue, ring, fence, event, next: 0, shown: (desc.Width, desc.Height) })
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

// exe: X-124
/// Queue slot 32: (plane count, planes, parameters).
pub(crate) unsafe extern "system" fn present(queue: *mut c_void, n: u32, planes: *const u8, _params: *const c_void) -> HRESULT {
    crate::drain_debug_messages();
    let _ours = crate::ours_at(109, "present");
    if n == 0 {
        EMPTY_PRESENTS.hit();
        return S_OK;
    }
    if n > 1 {
        host::stop!("gfx: a present of two planes: the compose pass is not written (the first plane shown)", ());
    }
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
    let presents = PRESENTS.hit();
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
    present_now(queue, surface, rect, k)
}

static DEFERRED_PRESENTS: host::Counter = host::Counter::new("gfx: presents kept in order behind a held submit (on the queue worker)");

fn present_now(queue: *mut c_void, surface: *mut c_void, rect: RECT, k: u64) -> HRESULT {
    crate::census_presented(surface);
    let res = unsafe { typed::<ID3D12Resource>(surface) };
    let desc = unsafe { res.GetDesc() };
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
}

unsafe fn show(pr: &mut Presenter, src: &ID3D12Resource, rect: RECT, layout: u32, k: u64) -> windows::core::Result<HRESULT> {
    unsafe {
        crate::frames::watch(k);
        let slot = (pr.next % BUFFERS as u64) as usize;
        let (alloc, list, done_at) = &pr.ring[slot];
        if pr.fence.GetCompletedValue() < *done_at {
            pr.fence.SetEventOnCompletion(*done_at, pr.event)?;
            let _wait = host::meter::waiting();
            WaitForSingleObject(pr.event, INFINITE);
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
        let hr = {
            let _wait = host::meter::waiting();
            pr.swap.Present(1, DXGI_PRESENT(0))
        };
        crate::frames::shown(k, &pr.swap);
        crate::tallies_to_meter();
        host::meter::present();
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
    if pace_on() {
        host::meter::pacing(length_us);
    }
    S_OK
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
    let len = INTERVAL_US.load(Relaxed) as u64;
    if len == 0 || !pace_on() {
        return true;
    }
    let _wait = host::meter::waiting();
    let now = clock_us();
    let target = next_boundary(now, len, NEXT_US.load(Relaxed));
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
    NEXT_US.store(target + len, Relaxed);
    true
}

// exe: X-119, C-01#12
/// Device slot 79: (event type, offset in microseconds, output, flags). Logged.
pub(crate) unsafe extern "system" fn schedule_frame_event(_dev: *mut c_void, ty: u32, offset_us: u32, _output: *mut c_void, flags: u32) -> HRESULT {
    let _ours = crate::ours_at(111, "schedule_frame_event");
    host::log!("gfx: frame event {ty} scheduled at {offset_us} us, flags {flags:#x}");
    S_OK
}

// exe: X-123
/// Device slot 80: (event type, timeout in ms, output, flags, token out). The game asks with a
/// zero timeout only for the next frame's token, and waits with a timeout before it presents:
/// that wait is the swap chain's frame-latency wait.
pub(crate) unsafe extern "system" fn wait_frame_event(_dev: *mut c_void, _ty: u32, timeout_ms: u32, _output: *mut c_void, _flags: u32, token: *mut u64) -> HRESULT {
    let _ours = crate::ours_at(112, "wait_frame_event");
    if timeout_ms != 0 && !paced_wait(timeout_ms) {
        return HRESULT::from_win32(WAIT_TIMEOUT.0);
    }
    if timeout_ms != 0 {
        let h = WAITABLE.load(Acquire);
        if h == 0 {
            EARLY_WAITS.hit();
        } else {
            let r = {
                let _wait = host::meter::waiting();
                unsafe { WaitForSingleObjectEx(HANDLE(h as *mut c_void), timeout_ms, true) }
            };
            if r == WAIT_TIMEOUT {
                return HRESULT::from_win32(WAIT_TIMEOUT.0);
            }
        }
    }
    if !token.is_null() {
        unsafe { *token = TOKEN.fetch_add(1, Relaxed) + 1 };
    }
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
