//! The depth twin. The console lets shaders write some depth textures (the game makes them with
//! the unordered flag and moves them into the unordered or target layout); a PC depth texture
//! takes neither (error 599). Such a texture gets a colour twin of the same bytes that shaders
//! write: unordered-access views on the depth texture are made on the twin, and at the game's
//! barriers the bytes go across. Into the unordered or target layout: depth -> twin, after the
//! barrier. Out of them: twin -> depth, before it. While the game holds it there, the depth
//! texture rests in the common layout and the twin is the live one; the twin rests in the
//! unordered layout except around its copies.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Real depth texture -> its twin.
static TWINS: Mutex<Option<HashMap<usize, Arc<Twin>>>> = Mutex::new(None);

pub(crate) static MADE: host::Counter = host::Counter::new("gfx: depth textures the console lets shaders write, given a colour twin the shaders write");
/// ponytail: the twin takes no target views (none seen, lane H); a target view on a twinned
/// depth texture is counted, and its writes do not reach the twin.
pub(crate) static TARGETS: host::Counter = host::Counter::new("gfx: render-target views on a depth texture with a twin (made on the depth texture as before: target writes do not reach the twin)");
pub(crate) static VIEWS: host::Counter = host::Counter::new("gfx: unordered-access views on a depth texture, made on its colour twin");
pub(crate) static NO_PLANE: host::Counter = host::Counter::new("gfx: unordered-access views on a depth plane with no twin (the console's 16-bit depth with stencil, made 24-bit: null)");
static ENTERED: host::Counter = host::Counter::new("gfx: depth-twin copies depth -> twin (a barrier into the unordered or target layout)");
static LEFT: host::Counter = host::Counter::new("gfx: depth-twin copies twin -> depth (a barrier out of the unordered or target layout)");
static SEEN: [host::Counter; 2] = [
    host::Counter::new("gfx: depth textures with a twin given an unordered-access view (each counted once: the rest need no twin)"),
    host::Counter::new("gfx: depth textures with a twin given a depth-stencil view (each counted once: the rest need no depth form)"),
];
static INSIDE: host::Counter = host::Counter::new("gfx: barriers between the unordered and target layouts on a depth texture with a twin (made on the twin)");

/// A depth texture's twin: one colour texture per plane shaders write (depth: the plane's own
/// bytes, R16 or R32; stencil: R8), each copied to and from its plane subresource by subresource.
pub(crate) struct Twin {
    /// (plane, colour texture).
    planes: Vec<(u32, ID3D12Resource)>,
    /// The depth texture has two planes (its plane 1 subresources follow all of plane 0's).
    planar: bool,
    mips: u32,
    slices: u32,
    /// Diag: bit 0 an unordered view made on it, bit 1 a depth-stencil view (`seen`).
    seen: std::sync::atomic::AtomicU8,
}
unsafe impl Send for Twin {}
unsafe impl Sync for Twin {}

impl Twin {
    pub(crate) fn plane(&self, p: u32) -> Option<&ID3D12Resource> {
        self.planes.iter().find(|x| x.0 == p).map(|x| &x.1)
    }
    pub(crate) fn resources(&self) -> impl Iterator<Item = &ID3D12Resource> {
        self.planes.iter().map(|x| &x.1)
    }
    /// Diag (lane S, round 3f): the first unordered view (0) or depth-stencil view (1) made on
    /// this texture, counted once per texture. A twinned texture with no unordered view needs no
    /// twin; one with no depth-stencil view needs no depth form (run 19: 315 twins, 322 MB, 316
    /// unordered views and 1,045 depth-stencil views on them, not per texture).
    pub(crate) fn seen(&self, kind: u8) {
        if self.seen.fetch_or(1 << kind, std::sync::atomic::Ordering::Relaxed) & 1 << kind == 0 {
            SEEN[kind as usize].hit();
        }
    }
}

/// The twins' formats by plane: one-plane depth its colour family; D32S8 depth R32 and stencil
/// R8; D24S8 stencil R8 only (its 24-bit depth plane has no colour format of its bytes, and the
/// console's is 16-bit: such views are null, counted).
fn planes_of(f: DXGI_FORMAT) -> &'static [(u32, DXGI_FORMAT)] {
    match f {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => &[(0, DXGI_FORMAT_R16_TYPELESS)],
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => &[(0, DXGI_FORMAT_R32_TYPELESS)],
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => &[(0, DXGI_FORMAT_R32_TYPELESS), (1, DXGI_FORMAT_R8_TYPELESS)],
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => &[(1, DXGI_FORMAT_R8_TYPELESS)],
        _ => &[],
    }
}

/// The plane a game unordered view names: 1 for its stencil (PlaneSlice 1, or a stencil format).
pub(crate) fn view_plane(v: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> u32 {
    let slice = unsafe {
        match v.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => v.Anonymous.Texture2D.PlaneSlice,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => v.Anonymous.Texture2DArray.PlaneSlice,
            _ => 0,
        }
    };
    if slice == 1 || matches!(v.Format, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT) { 1 } else { 0 }
}

/// A view format twin `t` takes for a game view format: one of the twin's own family as given,
/// any other (a depth, stencil, typeless or absent one) the twin's plain reading (R16_UNORM,
/// R32_FLOAT, R8_UINT), as the depth texture's shader views read it.
pub(crate) fn view_format(f: DXGI_FORMAT, t: &ID3D12Resource) -> DXGI_FORMAT {
    let (own, plain): (&[i32], DXGI_FORMAT) = match unsafe { t.GetDesc() }.Format {
        DXGI_FORMAT_R8_TYPELESS => (&[61, 62, 63, 64], DXGI_FORMAT_R8_UINT),
        DXGI_FORMAT_R32_TYPELESS => (&[41, 42, 43], DXGI_FORMAT_R32_FLOAT),
        _ => (&[54, 56, 57, 58, 59], DXGI_FORMAT_R16_UNORM),
    };
    if own.contains(&f.0) { f } else { plain }
}

/// Whether a texture of the game's flags and this PC description gets a twin.
pub(crate) fn wanted(game_flags: i32, d: &D3D12_RESOURCE_DESC1) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && game_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        && !planes_of(d.Format).is_empty()
}

/// The twin of a depth texture of description `d`: on the card, in the unordered layout.
pub(crate) fn make(dev: &ID3D12Device10, d: &D3D12_RESOURCE_DESC1) -> Option<Twin> {
    let mut planes = Vec::new();
    for &(plane, f) in planes_of(d.Format) {
        let td = D3D12_RESOURCE_DESC1 { Format: f, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Alignment: 0, ..*d };
        let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut r = std::ptr::null_mut();
        let hr = unsafe { (Interface::vtable(dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &td, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r) };
        if hr.is_ok() && !r.is_null() {
            // The twin's layout in the texture layout model (layouts.rs).
            crate::layouts::made(r, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32);
        }
        if hr.is_err() {
            host::log!("gfx: a depth twin {}x{}x{} format {} failed {hr:?}", td.Width, td.Height, td.DepthOrArraySize, td.Format.0);
            return None;
        }
        let r = unsafe { ID3D12Resource::from_raw(r) };
        mem::ledger::resource("gfx: depth twins", &r);
        planes.push((plane, r));
    }
    MADE.hit();
    Some(Twin { planes, planar: crate::planar(d.Format), mips: d.MipLevels.max(1) as u32, slices: d.DepthOrArraySize.max(1) as u32, seen: Default::default() })
}

/// lane H: any twin made (the view paths look twins up only then).
pub(crate) static ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static READS: host::Counter = host::Counter::new("gfx: shader-resource views on a depth texture with a twin (made on the depth texture: they read the twin's writes only after a barrier out of the unordered layout)");
pub(crate) static DEPTH_VIEWS: host::Counter = host::Counter::new("gfx: depth-stencil views on a depth texture with a twin");
const SYNCS: [&str; 2] = ["gfx: depth-twin syncs twin -> depth (card copies, a shader write reaching the depth side)", "gfx: depth-twin syncs depth -> twin (card copies, the depth side reaching the shaders)"];
const SYNC_KB: [&str; 2] = ["gfx: depth-twin sync KB copied twin -> depth", "gfx: depth-twin sync KB copied depth -> twin"];

pub(crate) fn add(depth: usize, twin: Twin) {
    ANY.store(true, std::sync::atomic::Ordering::Relaxed);
    TWINS.lock().unwrap().get_or_insert_with(HashMap::new).insert(depth, Arc::new(twin));
}

pub(crate) fn of(depth: usize) -> Option<Arc<Twin>> {
    TWINS.lock().unwrap().as_ref()?.get(&depth).cloned()
}

/// At the depth texture's release: the twin, to be held until the card is past.
pub(crate) fn remove(depth: usize) -> Option<Arc<Twin>> {
    TWINS.lock().unwrap().as_mut()?.remove(&depth)
}

/// What a game barrier entry on a depth texture with a twin needs around the game's batch.
#[derive(Debug, PartialEq)]
pub(crate) enum Op {
    /// After the batch: depth -> twin.
    Enter,
    /// Before the batch: twin -> depth.
    Leave,
    /// After the batch: the twins' own barrier (a two-plane texture's twins are two resources,
    /// so the game's entry cannot be turned into theirs).
    Inside,
}

const IN: [u32; 4] = [
    D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32,
];

/// Whether `l` is a render-target or unordered-access layout (generic or queue-specific) handled
/// by a depth texture's colour twin.
pub(crate) fn is_twin_layout(l: u32) -> bool {
    IN.contains(&l)
}

fn set(w: &mut u64, side: u32, v: i32) {
    *w = *w & !(0xffff_ffffu64 << side) | (v as u32 as u64) << side;
}

/// The game's texture barrier entry `e` (words as Direct3D 12 lays them; layouts `before` and
/// `after` already the PC's numbers) on a depth texture with twin `twin`: rewritten in place.
/// Between the unordered and target layouts it is the twin's; into them the depth texture goes to
/// the common layout as a copy source, out of them it leaves the common layout as a copy dest.
pub(crate) fn rewrite(e: &mut [u64], twin: &Twin, before: &mut u32, after: &mut u32) -> Option<Op> {
    let (b, a) = (IN.contains(before), IN.contains(after));
    let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
    if b || a {
        // The discard flag names layouts the twin now takes.
        e[7] = 0;
    }
    match (b, a) {
        (true, true) if !twin.planar => {
            INSIDE.hit();
            e[3] = twin.planes[0].1.as_raw() as u64;
            for side in [0, 32] {
                set(&mut e[0], side, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0);
            }
            (*before, *after) = (IN[1], IN[1]);
            None
        }
        (true, true) => {
            // The depth texture rests in the common layout; the twins get their barrier after.
            INSIDE.hit();
            for side in [0, 32] {
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_COMMON.0);
            }
            (*before, *after) = (common, common);
            Some(Op::Inside)
        }
        (false, true) => {
            set(&mut e[0], 32, D3D12_BARRIER_SYNC_COPY.0);
            set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COPY_SOURCE.0);
            *after = common;
            // From undefined there are no bytes to carry.
            (*before != D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32).then_some(Op::Enter)
        }
        (true, false) => {
            set(&mut e[0], 0, D3D12_BARRIER_SYNC_COPY.0);
            set(&mut e[1], 0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
            *before = common;
            Some(Op::Leave)
        }
        (false, false) => None,
    }
}

fn word(lo: i32, hi: i32) -> u64 {
    lo as u32 as u64 | (hi as u32 as u64) << 32
}

fn entry(r: &ID3D12Resource, sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC), access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS), layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT), sub: [u64; 3]) -> [u64; 8] {
    [word(sync.0.0, sync.1.0), word(access.0.0, access.1.0), word(layout.0.0, layout.1.0), r.as_raw() as u64, sub[0], sub[1], sub[2], 0]
}

fn barrier(l: &ID3D12GraphicsCommandList7, es: &[[u64; 8]]) {
    let g = [1u64 | (es.len() as u64) << 32, es.as_ptr() as u64];
    unsafe { (Interface::vtable(l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP) }
}

/// The (mip + slice * mips) subresources a barrier range names (words 4..6), and whether it names
/// plane `plane` of the depth texture; all for the whole texture.
fn named(t: &Twin, plane: u32, sub: [u64; 3]) -> Vec<u32> {
    let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
    let per_plane = t.mips * t.slices;
    if mips_n == 0 {
        if first == u32::MAX {
            return (0..per_plane).collect();
        }
        // One subresource index of the depth texture: in this plane or not.
        return if first / per_plane == plane { vec![first % per_plane] } else { Vec::new() };
    }
    let (fp, np) = (sub[2] as u32, ((sub[2] >> 32) as u32).max(1));
    if !(fp..fp + np).contains(&plane) {
        return Vec::new();
    }
    // (A slice count of 0 in a ranged barrier taken as one.)
    let (fs, ns) = (sub[1] as u32, ((sub[1] >> 32) as u32).max(1));
    (fs..fs + ns).flat_map(|s| (first..first + mips_n).map(move |m| m + s * t.mips)).collect()
}

/// Subresources `idx` of one plane between the depth texture and its twin (`to_twin`: depth ->
/// twin), whole as CopyResource for a one-plane texture's every subresource.
fn copy(l: &ID3D12GraphicsCommandList7, t: &Twin, depth: &ID3D12Resource, plane: u32, twin: &ID3D12Resource, idx: &[u32], to_twin: bool) {
    // lane H: syncs and their bytes, per second in the meter's lines (one card copy per subresource).
    let td = unsafe { twin.GetDesc() };
    let bpp = match td.Format { DXGI_FORMAT_R8_TYPELESS => 1, DXGI_FORMAT_R16_TYPELESS => 2, _ => 4 };
    let bytes: u64 = idx.iter().map(|&i| (td.Width >> (i % t.mips)).max(1) * ((td.Height >> (i % t.mips)).max(1) as u64) * bpp).sum();
    host::meter::count(SYNCS[to_twin as usize], idx.len() as u64, false);
    host::meter::count(SYNC_KB[to_twin as usize], bytes.div_ceil(1024), false);
    if !t.planar && idx.len() as u32 == t.mips * t.slices {
        return unsafe { if to_twin { l.CopyResource(twin, depth) } else { l.CopyResource(depth, twin) } };
    }
    let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // Not owned: the location borrows the resource for the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    for &i in idx {
        let d = i + plane * t.mips * t.slices;
        unsafe {
            if to_twin {
                l.CopyTextureRegion(&loc(twin, i), 0, 0, 0, &loc(depth, d), None)
            } else {
                l.CopyTextureRegion(&loc(depth, d), 0, 0, 0, &loc(twin, i), None)
            }
        };
    }
}

/// A twin's own subresource range for a game range: plane 0 of the twin.
fn twin_sub(sub: [u64; 3]) -> [u64; 3] {
    if (sub[0] >> 32) as u32 == 0 {
        // An index or the whole texture: the whole twin (the copies name the subresources).
        return [u32::MAX as u64, 0, 0];
    }
    [sub[0], sub[1], 1 << 32]
}

use D3D12_BARRIER_ACCESS_COPY_DEST as CD;
use D3D12_BARRIER_ACCESS_COPY_SOURCE as CS;
use D3D12_BARRIER_ACCESS_UNORDERED_ACCESS as UA;
use D3D12_BARRIER_LAYOUT_COMMON as LC;
use D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as LU;
use D3D12_BARRIER_SYNC_ALL as ALL;
use D3D12_BARRIER_SYNC_COPY as COPY;

/// After a batch with a barrier into the unordered or target layout: depth -> twin.
pub(crate) fn enter(l: &ID3D12GraphicsCommandList7, depth: &ID3D12Resource, t: &Twin, sub: [u64; 3]) {
    ENTERED.hit();
    for (plane, twin) in &t.planes {
        let idx = named(t, *plane, sub);
        if idx.is_empty() {
            continue;
        }
        let ts = twin_sub(sub);
        barrier(l, &[entry(twin, (ALL, COPY), (UA, CD), (LU, LC), ts)]);
        copy(l, t, depth, *plane, twin, &idx, true);
        barrier(l, &[entry(twin, (COPY, ALL), (CD, UA), (LC, LU), ts)]);
    }
}

/// Before a batch with a barrier out of the unordered or target layout: twin -> depth.
/// `before_subs` gives the list-tracked `(subresource, current_layout)` pairs returned by
/// `layouts::note` so `depth` is transitioned from its actual current layout (e.g.
/// `DEPTH_STENCIL_WRITE`) into `COMMON` / `COPY_DEST` before `CopyTextureRegion`.
pub(crate) fn leave(l: &ID3D12GraphicsCommandList7, depth: &ID3D12Resource, t: &Twin, sub: [u64; 3], before_subs: &[([u64; 3], u32)]) {
    LEFT.hit();
    if before_subs.is_empty() {
        barrier(l, &[entry(depth, (COPY, COPY), (CS, CD), (LC, LC), sub)]);
    } else {
        let es: Vec<[u64; 8]> = before_subs
            .iter()
            .map(|&(s, b)| {
                if b == LC.0 as u32 {
                    entry(depth, (COPY, COPY), (CS, CD), (LC, LC), s)
                } else {
                    let acc = if b == u32::MAX {
                        D3D12_BARRIER_ACCESS_NO_ACCESS
                    } else {
                        crate::layout_access(b).unwrap_or(D3D12_BARRIER_ACCESS_COMMON)
                    };
                    entry(depth, (ALL, COPY), (acc, CD), (D3D12_BARRIER_LAYOUT(b as i32), LC), s)
                }
            })
            .collect();
        barrier(l, &es);
    }
    for (plane, twin) in &t.planes {
        let idx = named(t, *plane, sub);
        if idx.is_empty() {
            continue;
        }
        let ts = twin_sub(sub);
        barrier(l, &[entry(twin, (ALL, COPY), (UA, CS), (LU, LC), ts)]);
        copy(l, t, depth, *plane, twin, &idx, false);
        barrier(l, &[entry(twin, (COPY, ALL), (CS, UA), (LC, LU), ts)]);
    }
}

/// After a batch with a barrier between the unordered and target layouts on a two-plane
/// texture: the twins' own.
pub(crate) fn inside(l: &ID3D12GraphicsCommandList7, t: &Twin) {
    let es: Vec<[u64; 8]> = t.planes.iter().map(|(_, r)| entry(r, (ALL, ALL), (UA, UA), (LU, LU), [u32::MAX as u64, 0, 0])).collect();
    barrier(l, &es);
}
