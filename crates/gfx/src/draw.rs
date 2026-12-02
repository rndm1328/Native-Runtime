//! What converted vertex programs read per draw (agreed with lane D; X-418, X-419): the console
//! hands a vertex program a table of buffer descriptors (one per input slot), the draw's start
//! or base vertex, and its vertex index. Converted programs read them from one root constant
//! buffer of ours per draw, at b1 in REMAINDER_SPACE:
//!
//! `{ uint4 vb[16]; uint s2; uint v0_bias; uint2 pad; }`, `vb[n]` = (heap index of a raw view of
//! the buffer the slot's address lives in, the address's byte offset in it, stride, size), size 0
//! for an unbound slot; s2 = StartVertexLocation (Draw) or BaseVertexLocation (DrawIndexed);
//! v0_bias = StartVertexLocation (Draw), 0 (DrawIndexed).
//!
//! One raw view per home buffer (per 512 MiB window of it), so vertex data the game writes per frame
//! needs no descriptor of its own. The constants go to upload pages of the list's, released at
//! the queue's fence with the rest of what the list holds.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// The draw constants' size on the 256-byte line Direct3D 12 asks of a root constant buffer.
const DRAW_BYTES: usize = 512;
const PAGE: usize = 1 << 20;
/// A raw view covers at most this much of a buffer (2^27 4-byte elements).
const WINDOW: u64 = 512 << 20;
pub(crate) const SLOTS: usize = 16;

pub(crate) static DRAW_CONSTANTS: host::Counter = host::Counter::new("gfx: draws given their vertex-fetch constants (b1 space 900)");
pub(crate) static OWN_VIEWS: host::Counter = host::Counter::new("gfx: raw views of vertex-buffer homes (heap-indexed by converted vertex programs)");

/// A vertex-buffer slot the game bound: its game address, bytes and stride.
#[derive(Clone, Copy, Default)]
pub(crate) struct Vb {
    pub addr: u64,
    pub size: u32,
    pub stride: u32,
}

/// A list's draw state: its vertex buffers and its current upload page.
#[derive(Default)]
pub(crate) struct DrawState {
    pub vbs: [Vb; SLOTS],
    page: Option<(ID3D12Resource, usize, u64)>,
    used: usize,
    /// The list's topology is the console's rect list (pcrange::RECTLIST).
    pub rect: bool,
}

impl DrawState {
    /// A new recording: the page went with the last submission (or is dropped).
    pub(crate) fn reset(&mut self) {
        self.page = None;
        self.used = 0;
        self.rect = false;
    }
}

/// The heap index of a raw view over the window of `res` that holds byte `off`: (index, its base).
fn view_for(res: &ID3D12Resource, off: u64) -> Option<(u32, u64)> {
    static VIEWS: Mutex<Option<HashMap<(usize, u64), (u32, ID3D12Resource)>>> = Mutex::new(None);
    let w = off / WINDOW;
    let mut g = VIEWS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if let Some((i, _)) = m.get(&(res.as_raw() as usize, w)) {
        return Some((*i, w * WINDOW));
    }
    let width = unsafe { res.GetDesc() }.Width;
    let n = ((width - w * WINDOW).min(WINDOW) / 4) as u32;
    let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: w * WINDOW / 4, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    };
    let i = crate::views::own_view(Some(res), &d)?;
    OWN_VIEWS.hit();
    // ponytail: a view (and its buffer) is kept for the run; homes are long-lived buffers.
    m.insert((res.as_raw() as usize, w), (i, res.clone()));
    Some((i, w * WINDOW))
}

/// The draw constants for a list's draw, written to its page: their GPU address.
pub(crate) fn constants(list: *mut c_void, st: &mut DrawState, s2: u32, v0_bias: u32) -> Option<u64> {
    let dev = crate::device()?;
    if st.page.is_none() || st.used + DRAW_BYTES > PAGE {
        let (props, init_state, _) = mem::gpu_upload_heap(&dev);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: PAGE as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, init_state, None, &mut r) }.ok()?;
        let r = r?;
        let mut p = std::ptr::null_mut();
        unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)) }.ok()?;
        let gpu = unsafe { r.GetGPUVirtualAddress() };
        crate::hold_with_list(list, r.clone());
        st.page = Some((r, p as usize, gpu));
        st.used = 0;
    }
    let mut words = [0u32; DRAW_BYTES / 4];
    for (n, vb) in st.vbs.iter().enumerate() {
        if vb.size == 0 || vb.addr == 0 {
            continue;
        }
        let Some(h) = mem::home_for(vb.addr, mem::Access::Read) else { continue };
        let Some((i, base)) = view_for(&h.resource, h.offset) else { continue };
        let size = (vb.size as u64).min(h.contiguous).min(WINDOW - (h.offset - base)) as u32;
        words[n * 4..n * 4 + 4].copy_from_slice(&[i, (h.offset - base) as u32, vb.stride, size]);
    }
    words[SLOTS * 4] = s2;
    words[SLOTS * 4 + 1] = v0_bias;
    let (_, cpu, gpu) = st.page.as_ref().unwrap();
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, (*cpu + st.used) as *mut u8, DRAW_BYTES) };
    let at = gpu + st.used as u64;
    st.used += DRAW_BYTES;
    DRAW_CONSTANTS.hit();
    Some(at)
}

static RECT_DRAWS: host::Counter = host::Counter::new("gfx: rect-list draws");
static RECT_NOT_FIRST: host::Counter = host::Counter::new("gfx: rect draws whose first vertex is not the right-angle corner (slot 0's first two floats read as x, y; non-indexed draws; of the first 4,096 rect draws)");

/// A rect-list draw (orchestrator: see the corner rule on the game's own data): the first three
/// per pipeline log slot 0's first three vertices (up to four floats each), and every
/// non-indexed one counts whether vertex 0 is the corner (shares x with one vertex and y with
/// the other). Reading slot 0's first floats as the position is an assumption.
pub(crate) fn rect_draw(st: &DrawState, pipeline: u64, first: u32, indexed: bool) {
    // The first 4,096 only: the address check is a VirtualQuery, which walks the pages of the
    // region it finds (milliseconds in the game's large heaps), two a frame on the loading screen.
    if RECT_DRAWS.hit() > 4096 {
        return;
    }
    let vb = st.vbs[0];
    if indexed || vb.addr == 0 || vb.stride < 8 || (vb.size as u64) < (first as u64 + 3) * vb.stride as u64 {
        return;
    }
    let at = |k: u64| vb.addr + (first as u64 + k) * vb.stride as u64;
    if !crate::readable(at(0) as usize, 2 * vb.stride as usize + 8) {
        return;
    }
    let f = |k: u64, i: u64| unsafe { std::ptr::read_unaligned((at(k) + 4 * i) as *const f32) };
    let v: Vec<Vec<f32>> = (0..3).map(|k| (0..(vb.stride as u64 / 4).min(4)).map(|i| f(k, i)).collect()).collect();
    let corner = |c: usize, a: usize, b: usize| (v[c][0] == v[a][0] && v[c][1] == v[b][1]) || (v[c][0] == v[b][0] && v[c][1] == v[a][1]);
    if !corner(0, 1, 2) {
        RECT_NOT_FIRST.hit();
    }
    static SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap();
    let n = g.get_or_insert_with(HashMap::new).entry(pipeline).or_insert(0);
    *n += 1;
    if *n <= 3 {
        let which = (0..3).find(|&c| corner(c, (c + 1) % 3, (c + 2) % 3));
        host::log!("gfx: rect draw on pipeline {pipeline}: slot 0 stride {} vertices {:?}; the right-angle corner is vertex {which:?}", vb.stride, v);
    }
}
