//! The depth twin. The console lets shaders write some depth textures (the game makes them with
//! the unordered flag and moves them into the unordered or target layout); a PC depth texture
//! takes neither (error 599). Such a texture gets a colour twin of the same bytes that shaders
//! write: unordered-access views on the depth texture are made on the twin, and at the game's
//! barriers the bytes go across. Into the unordered or target layout: depth -> twin, after the
//! barrier. Out of them: twin -> depth, before it. While the game holds it there, the depth
//! texture rests in the common layout and the twin is the live one; the twin rests in the
//! unordered layout except around its copies.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Real depth texture -> its twin.
static TWINS: RwLock<Option<HashMap<usize, Arc<Twin>>>> = RwLock::new(None);

pub(crate) static MADE: host::Counter = host::Counter::new("gfx: depth textures the console lets shaders write, given a colour twin the shaders write");
/// ponytail: the twin takes no target views (none seen, lane H); a target view on a twinned
/// depth texture is counted, and its writes do not reach the twin.
pub(crate) static TARGETS: host::Counter = host::Counter::new("gfx: render-target views on a depth texture with a twin (made on the depth texture as before: target writes do not reach the twin)");
pub(crate) static VIEWS: host::Counter = host::Counter::new("gfx: unordered-access views on a depth texture, made on its colour twin");
pub(crate) static NO_PLANE: host::Counter = host::Counter::new("gfx: unordered-access views on a depth plane with no twin (the console's 16-bit depth with stencil, made 24-bit: null)");
static ENTERED: host::Counter = host::Counter::new("gfx: depth-twin copies depth -> twin (a barrier into the unordered or target layout)");
pub(crate) static ENTER_ELIDED_IN_STEP: host::Counter = host::Counter::new("gfx: depth-twin depth -> twin copies elided because depth remained read-only since Leave (VICTORY_TWIN_IN_STEP)");
static LEFT: host::Counter = host::Counter::new("gfx: depth-twin copies twin -> depth (a barrier out of the unordered or target layout)");
static SEEN: [host::Counter; 2] = [
    host::Counter::new("gfx: depth textures with a twin given an unordered-access view (each counted once: the rest need no twin)"),
    host::Counter::new("gfx: depth textures with a twin given a depth-stencil view (each counted once: the rest need no depth form)"),
];
static INSIDE: host::Counter = host::Counter::new("gfx: barriers between the unordered and target layouts on a depth texture with a twin (made on the twin)");

/// One colour plane twin with cached format/dimensions/bpp so view/copy paths never call `GetDesc()`.
struct PlaneTwin {
    plane: u32,
    fmt: DXGI_FORMAT,
    res: ID3D12Resource,
    width: u64,
    height: u32,
    bpp: u64,
}

/// A depth texture's twin: one colour texture per plane shaders write (depth: the plane's own
/// bytes, R16 or R32; stencil: R8), each copied to and from its plane subresource by subresource.
pub(crate) struct Twin {
    /// Colour plane twins.
    planes: Vec<PlaneTwin>,
    /// The depth texture has two planes (its plane 1 subresources follow all of plane 0's).
    planar: bool,
    /// True when both the parent depth texture and its colour twin live on shared tier-2
    /// depth-alias heaps (`VICTORY_DEPTH_ALIAS=1`).
    pub(crate) aliased: bool,
    mips: u32,
    slices: u32,
    /// Diag: bit 0 an unordered view made on it, bit 1 a depth-stencil view (`seen`).
    seen: std::sync::atomic::AtomicU8,
}
unsafe impl Send for Twin {}
unsafe impl Sync for Twin {}

impl Twin {
    pub(crate) fn plane(&self, p: u32) -> Option<&ID3D12Resource> {
        self.planes.iter().find(|x| x.plane == p).map(|x| &x.res)
    }
    pub(crate) fn plane_with_fmt(&self, p: u32) -> Option<(&ID3D12Resource, DXGI_FORMAT)> {
        self.planes.iter().find(|x| x.plane == p).map(|x| (&x.res, x.fmt))
    }
    pub(crate) fn resources(&self) -> impl Iterator<Item = &ID3D12Resource> {
        self.planes.iter().map(|x| &x.res)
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

pub(crate) fn plane_count(f: DXGI_FORMAT) -> usize {
    planes_of(f).len()
}

pub(crate) fn single_plane_of(f: DXGI_FORMAT) -> Option<(u32, DXGI_FORMAT)> {
    match planes_of(f) {
        &[p] => Some(p),
        _ => None,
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

/// A view format a twin of cached typeless format `twin_fmt` takes for a game view format: one
/// of the twin's own family as given, any other (a depth, stencil, typeless or absent one) the
/// twin's plain reading (R16_UNORM, R32_FLOAT, R8_UINT), as the depth texture's shader views read it.
pub(crate) fn view_format_for(f: DXGI_FORMAT, twin_fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    let (own, plain): (&[i32], DXGI_FORMAT) = match twin_fmt {
        DXGI_FORMAT_R8_TYPELESS => (&[61, 62, 63, 64], DXGI_FORMAT_R8_UINT),
        DXGI_FORMAT_R32_TYPELESS => (&[41, 42, 43], DXGI_FORMAT_R32_FLOAT),
        _ => (&[54, 56, 57, 58, 59], DXGI_FORMAT_R16_UNORM),
    };
    if own.contains(&f.0) { f } else { plain }
}

/// A view format twin `t` takes for a game view format (retained for tests/callers without cached `fmt`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn view_format(f: DXGI_FORMAT, t: &ID3D12Resource) -> DXGI_FORMAT {
    view_format_for(f, unsafe { t.GetDesc() }.Format)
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
        let bpp = match f { DXGI_FORMAT_R8_TYPELESS => 1, DXGI_FORMAT_R16_TYPELESS => 2, _ => 4 };
        planes.push(PlaneTwin { plane, fmt: f, res: r, width: td.Width, height: td.Height, bpp });
    }
    MADE.hit();
    Some(Twin { planes, planar: crate::planar(d.Format), aliased: false, mips: d.MipLevels.max(1) as u32, slices: d.DepthOrArraySize.max(1) as u32, seen: Default::default() })
}

/// Construct a [`Twin`] from a single-plane colour resource already placed in a shared depth-alias
/// heap (`VICTORY_DEPTH_ALIAS=1`).
pub(crate) fn from_placed_plane(plane: u32, fmt: DXGI_FORMAT, res: ID3D12Resource, d: &D3D12_RESOURCE_DESC1) -> Twin {
    let bpp = match fmt {
        DXGI_FORMAT_R8_TYPELESS => 1,
        DXGI_FORMAT_R16_TYPELESS => 2,
        _ => 4,
    };
    MADE.hit();
    Twin {
        planes: vec![PlaneTwin { plane, fmt, res, width: d.Width, height: d.Height, bpp }],
        planar: crate::planar(d.Format),
        aliased: true,
        mips: d.MipLevels.max(1) as u32,
        slices: d.DepthOrArraySize.max(1) as u32,
        seen: Default::default(),
    }
}

/// lane H: any twin made (the view paths look twins up only then).
pub(crate) static ANY: AtomicBool = AtomicBool::new(false);
pub(crate) static READS: host::Counter = host::Counter::new("gfx: shader-resource views on a depth texture with a twin (made on the depth texture: they read the twin's writes only after a barrier out of the unordered layout)");
pub(crate) static DEPTH_VIEWS: host::Counter = host::Counter::new("gfx: depth-stencil views on a depth texture with a twin");
const SYNCS: [&str; 2] = ["gfx: depth-twin syncs twin -> depth (card copies, a shader write reaching the depth side)", "gfx: depth-twin syncs depth -> twin (card copies, the depth side reaching the shaders)"];
const SYNC_KB: [&str; 2] = ["gfx: depth-twin sync KB copied twin -> depth", "gfx: depth-twin sync KB copied depth -> twin"];

pub(crate) fn add(depth: usize, twin: Twin) {
    ANY.store(true, Release);
    TWINS.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(depth, Arc::new(twin));
}

pub(crate) fn of(depth: usize) -> Option<Arc<Twin>> {
    TWINS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&depth).cloned()
}

/// At the depth texture's release: the twin, to be held until the card is past.
pub(crate) fn remove(depth: usize) -> Option<Arc<Twin>> {
    TWINS.write().unwrap_or_else(|e| e.into_inner()).as_mut()?.remove(&depth)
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
    /// After the batch: an aliased twin entered UNORDERED_ACCESS via DISCARD/UNDEFINED without an
    /// `Enter` copy; emit an aliasing handoff barrier on the twin if another twin evicted it.
    ActivateTwin,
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

#[cfg(test)]
static TEST_IN_STEP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0=env, 1=off, 2=on

#[cfg(test)]
pub(crate) fn test_set_in_step(enabled: Option<bool>) {
    TEST_IN_STEP.store(
        match enabled {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Release,
    );
}

/// Whether read-only depth-twin `Enter` copy elision is enabled (default on; opt-out via
/// `VICTORY_TWIN_IN_STEP=0`).
pub(crate) fn in_step_on() -> bool {
    #[cfg(test)]
    match TEST_IN_STEP.load(Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TWIN_IN_STEP").as_deref() != Ok("0"))
}

/// Whether `l` is a strictly read-only Enhanced Barrier texture layout (excludes `COMMON`,
/// `UNDEFINED`, `PRESENT`, and all write layouts).
#[inline]
pub(crate) fn is_read_only_layout(l: u32) -> bool {
    matches!(
        D3D12_BARRIER_LAYOUT(l as i32),
        D3D12_BARRIER_LAYOUT_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ
            | D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
            | D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ
            | D3D12_BARRIER_LAYOUT_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE
            | D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE
    )
}

const READ_ONLY_ACCESS_MASK: u32 = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
    | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
    | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32;

/// Whether `a` contains strictly read-only access bits (or `NO_ACCESS`); rejects `COMMON` (`0`)
/// and any write access bit (`RENDER_TARGET`, `UNORDERED_ACCESS`, `DEPTH_STENCIL_WRITE`,
/// `COPY_DEST`, `RESOLVE_DEST`, etc.).
#[inline]
pub(crate) fn is_read_only_access(a: u32) -> bool {
    a == D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 || (a != 0 && (a & !READ_ONLY_ACCESS_MASK) == 0)
}

#[inline]
fn is_whole_subresource(sub: [u64; 3]) -> bool {
    sub[0] as u32 == u32::MAX && (sub[0] >> 32) as u32 == 0
}

/// Per-command-list tracking of whole-resource twinned depth textures whose depth plane and colour
/// UAV twin are currently proven byte-identical (`in_step`) after a whole-resource `Leave` copy
/// into a strictly read-only layout, with no intervening write/discard/clear/copy.
#[derive(Default)]
pub(crate) struct ListState {
    any: AtomicBool,
    in_step: Mutex<Vec<usize>>,
}

impl ListState {
    #[inline]
    pub(crate) fn is_in_step(&self, real: usize) -> bool {
        if real == 0 || !self.any.load(Acquire) {
            return false;
        }
        self.in_step.lock().unwrap_or_else(|e| e.into_inner()).contains(&real)
    }

    pub(crate) fn mark_in_step(&self, real: usize) {
        if real == 0 {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if !g.contains(&real) {
            g.push(real);
        }
        self.any.store(true, Release);
    }

    #[inline]
    pub(crate) fn invalidate(&self, real: usize) {
        if real == 0 || !self.any.load(Acquire) {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|&r| r == real) {
            g.swap_remove(pos);
            if g.is_empty() {
                self.any.store(false, Release);
            }
        }
    }

    #[inline]
    pub(crate) fn clear(&self) {
        if !self.any.load(Acquire) {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
        self.any.store(false, Release);
    }

    /// Update `in_step` for a non-twin -> non-twin texture barrier on `real`: keep `in_step` only
    /// across strictly read-only layouts and accesses with no `DISCARD` flag; invalidate otherwise.
    #[inline]
    pub(crate) fn note_non_twin_barrier(&self, real: usize, before: u32, after: u32, acc_before: u32, acc_after: u32, discard: bool) {
        if real == 0 || !self.any.load(Acquire) {
            return;
        }
        if !discard
            && is_read_only_layout(before)
            && is_read_only_layout(after)
            && is_read_only_access(acc_before)
            && is_read_only_access(acc_after)
        {
            return;
        }
        self.invalidate(real);
    }
}

/// The game's texture barrier entry `e` (words as Direct3D 12 lays them; layouts `before` and
/// `after` already the PC's numbers) on a depth texture with twin `twin`: rewritten in place.
/// Between the unordered and target layouts it is the twin's; into them the depth texture goes to
/// the common layout as a copy source, out of them it leaves the common layout as a copy dest.
/// When `state` is provided, tracks whole-resource read-only `in_step` state to elide redundant
/// `depth -> twin` `Enter` copies when the depth plane stayed read-only since `Leave`.
pub(crate) fn rewrite_tracked(
    e: &mut [u64],
    real: usize,
    twin: &Twin,
    before: &mut u32,
    after: &mut u32,
    state: Option<&ListState>,
) -> Option<Op> {
    let (b, a) = (IN.contains(before), IN.contains(after));
    let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
    let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
    let acc_before = e[1] as u32;
    let acc_after = (e[1] >> 32) as u32;
    let discard = (e[7] as u32 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32) != 0;
    let whole = is_whole_subresource([e[4], e[5], e[6]]);
    let can_track = state.is_some() && in_step_on() && !twin.aliased;
    if b || a {
        // The discard flag names layouts the twin now takes.
        e[7] = 0;
    }
    match (b, a) {
        (true, true) if !twin.planar => {
            if let Some(st) = state {
                st.invalidate(real);
            }
            INSIDE.hit();
            e[3] = twin.planes[0].res.as_raw() as u64;
            for side in [0, 32] {
                set(&mut e[0], side, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0);
            }
            (*before, *after) = (IN[1], IN[1]);
            None
        }
        (true, true) => {
            if let Some(st) = state {
                st.invalidate(real);
            }
            // The depth texture rests in the common layout; the twins get their barrier after.
            INSIDE.hit();
            for side in [0, 32] {
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_COMMON.0);
            }
            (*before, *after) = (common, common);
            Some(Op::Inside)
        }
        (false, true) => {
            if discard || *before == undef {
                if let Some(st) = state {
                    st.invalidate(real);
                }
                // Contents are explicitly undefined/discarded: transition depth to COMMON with no copy.
                set(&mut e[0], 32, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COMMON.0);
                *after = common;
                if twin.aliased { Some(Op::ActivateTwin) } else { None }
            } else if can_track
                && whole
                && state.is_some_and(|st| st.is_in_step(real))
                && is_read_only_layout(*before)
                && is_read_only_access(acc_before)
            {
                // Depth stayed strictly read-only since `Leave` copied `twin -> depth`: the twin
                // already holds identical bytes, so park depth in COMMON and elide `Enter` copy.
                if let Some(st) = state {
                    st.invalidate(real);
                }
                ENTER_ELIDED_IN_STEP.hit();
                set(&mut e[0], 32, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COMMON.0);
                *after = common;
                None
            } else {
                if let Some(st) = state {
                    st.invalidate(real);
                }
                set(&mut e[0], 32, D3D12_BARRIER_SYNC_COPY.0);
                set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COPY_SOURCE.0);
                *after = common;
                Some(Op::Enter)
            }
        }
        (true, false) => {
            if discard || *after == undef {
                if let Some(st) = state {
                    st.invalidate(real);
                }
                // Leaving into UNDEFINED or with DISCARD: no live bytes to carry back to depth.
                set(&mut e[0], 0, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 0, D3D12_BARRIER_ACCESS_COMMON.0);
                *before = common;
                None
            } else {
                if let Some(st) = state {
                    if can_track && whole && is_read_only_layout(*after) && is_read_only_access(acc_after) {
                        st.mark_in_step(real);
                    } else {
                        st.invalidate(real);
                    }
                }
                set(&mut e[0], 0, D3D12_BARRIER_SYNC_COPY.0);
                set(&mut e[1], 0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
                *before = common;
                Some(Op::Leave)
            }
        }
        (false, false) => {
            if let Some(st) = state {
                st.note_non_twin_barrier(real, *before, *after, acc_before, acc_after, discard);
            }
            None
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rewrite(e: &mut [u64], twin: &Twin, before: &mut u32, after: &mut u32) -> Option<Op> {
    rewrite_tracked(e, 0, twin, before, after, None)
}

fn word(lo: i32, hi: i32) -> u64 {
    lo as u32 as u64 | (hi as u32 as u64) << 32
}

fn entry(r: &ID3D12Resource, sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC), access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS), layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT), sub: [u64; 3]) -> [u64; 8] {
    entry_flags(r, sync, access, layout, sub, D3D12_TEXTURE_BARRIER_FLAG_NONE)
}

fn entry_flags(
    r: &ID3D12Resource,
    sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
    access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
    layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT),
    sub: [u64; 3],
    flags: D3D12_TEXTURE_BARRIER_FLAGS,
) -> [u64; 8] {
    [word(sync.0.0, sync.1.0), word(access.0.0, access.1.0), word(layout.0.0, layout.1.0), r.as_raw() as u64, sub[0], sub[1], sub[2], flags.0 as u32 as u64]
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
fn copy(l: &ID3D12GraphicsCommandList7, t: &Twin, depth: &ID3D12Resource, pt: &PlaneTwin, idx: &[u32], to_twin: bool) {
    // lane H: syncs and their bytes, per second in the meter's lines (one card copy per subresource).
    let bytes: u64 = idx.iter().map(|&i| (pt.width >> (i % t.mips)).max(1) * ((pt.height >> (i % t.mips)).max(1) as u64) * pt.bpp).sum();
    host::meter::count(SYNCS[to_twin as usize], idx.len() as u64, false);
    host::meter::count(SYNC_KB[to_twin as usize], bytes.div_ceil(1024), false);
    if !t.planar && idx.len() as u32 == t.mips * t.slices {
        return unsafe { if to_twin { l.CopyResource(&pt.res, depth) } else { l.CopyResource(depth, &pt.res) } };
    }
    let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // Not owned: the location borrows the resource for the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    for &i in idx {
        let d = i + pt.plane * t.mips * t.slices;
        unsafe {
            if to_twin {
                l.CopyTextureRegion(&loc(&pt.res, i), 0, 0, 0, &loc(depth, d), None)
            } else {
                l.CopyTextureRegion(&loc(depth, d), 0, 0, 0, &loc(&pt.res, i), None)
            }
        };
    }
}

/// A twin's own subresource range for a game range: plane 0 of the twin.
fn twin_sub(t: &Twin, sub: [u64; 3]) -> [u64; 3] {
    let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
    if mips_n == 0 {
        if first == u32::MAX {
            return [u32::MAX as u64, 0, 0];
        }
        let per_plane = (t.mips * t.slices).max(1);
        return [(first % per_plane) as u64, 0, 0];
    }
    [sub[0], sub[1], 1 << 32]
}

/// Whether two Enhanced-Barrier subresource descriptors may overlap on the same resource.
fn subs_may_overlap(a: [u64; 3], b: [u64; 3]) -> bool {
    let (am0, amn) = (a[0] as u32, (a[0] >> 32) as u32);
    let (bm0, bmn) = (b[0] as u32, (b[0] >> 32) as u32);
    if amn == 0 && am0 == u32::MAX || bmn == 0 && bm0 == u32::MAX {
        return true;
    }
    if amn == 0 || bmn == 0 {
        return a[0] == b[0] || amn != bmn;
    }
    let (as0, asn) = (a[1] as u32, ((a[1] >> 32) as u32).max(1));
    let (bs0, bsn) = (b[1] as u32, ((b[1] >> 32) as u32).max(1));
    let (ap0, apn) = (a[2] as u32, ((a[2] >> 32) as u32).max(1));
    let (bp0, bpn) = (b[2] as u32, ((b[2] >> 32) as u32).max(1));
    let overlap = |s0: u32, sn: u32, t0: u32, tn: u32| s0 < t0.saturating_add(tn) && t0 < s0.saturating_add(sn);
    overlap(am0, amn, bm0, bmn) && overlap(as0, asn, bs0, bsn) && overlap(ap0, apn, bp0, bpn)
}

fn conflicts_with(barriers: &[[u64; 8]], res_raw: u64, sub: [u64; 3]) -> bool {
    barriers.iter().any(|e| {
        (e[3] == res_raw && subs_may_overlap([e[4], e[5], e[6]], sub))
            || (e[3] != res_raw && crate::shared_area_overlaps(e[3] as usize, res_raw as usize))
    })
}

use D3D12_BARRIER_ACCESS_COPY_DEST as CD;
use D3D12_BARRIER_ACCESS_COPY_SOURCE as CS;
use D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE as DSW_ACC;
use D3D12_BARRIER_ACCESS_NO_ACCESS as NA;
use D3D12_BARRIER_ACCESS_UNORDERED_ACCESS as UA;
use D3D12_BARRIER_LAYOUT_COMMON as LC;
use D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as LDSW;
use D3D12_BARRIER_LAYOUT_UNDEFINED as LUNDEF;
use D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as LU;
use D3D12_BARRIER_SYNC_ALL as ALL;
use D3D12_BARRIER_SYNC_COPY as COPY;
use D3D12_TEXTURE_BARRIER_FLAG_DISCARD as FDISCARD;

/// After a batch with a barrier into the unordered or target layout: depth -> twin.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn enter(l: &ID3D12GraphicsCommandList7, depth: &ID3D12Resource, t: &Twin, sub: [u64; 3]) {
    ENTERED.hit();
    for pt in &t.planes {
        let idx = named(t, pt.plane, sub);
        if idx.is_empty() {
            continue;
        }
        let ts = twin_sub(t, sub);
        barrier(l, &[entry(&pt.res, (ALL, COPY), (UA, CD), (LU, LC), ts)]);
        copy(l, t, depth, pt, &idx, true);
        barrier(l, &[entry(&pt.res, (COPY, ALL), (CD, UA), (LC, LU), ts)]);
    }
}

/// Batched `enter`: merges non-overlapping twin pre-barriers, copies, and post-barriers across
/// all `Op::Enter` ops from one `Barrier()` call into a single pre-barrier + parallel copies +
/// single post-barrier (cuts per-slice GPU flushes on cube/array shadow maps by 6x-30x).
pub(crate) fn enter_batch(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, ops: &[(&ID3D12Resource, &Twin, [u64; 3])]) {
    if ops.is_empty() {
        return;
    }
    let mut pre: Vec<[u64; 8]> = Vec::new();
    let mut post: Vec<[u64; 8]> = Vec::new();
    let mut copies: Vec<(&ID3D12Resource, &Twin, usize, Vec<u32>)> = Vec::new();
    let flush = |pre: &mut Vec<[u64; 8]>, copies: &mut Vec<(&ID3D12Resource, &Twin, usize, Vec<u32>)>, post: &mut Vec<[u64; 8]>| {
        if !pre.is_empty() {
            barrier(l, pre);
            pre.clear();
        }
        for (depth, t, pi, idx) in copies.drain(..) {
            copy(l, t, depth, &t.planes[pi], &idx, true);
        }
        if !post.is_empty() {
            barrier(l, post);
            post.clear();
        }
    };
    let whole = [u32::MAX as u64, 0, 0];
    for &(depth, t, sub) in ops {
        ENTERED.hit();
        let ts = twin_sub(t, sub);
        for (pi, pt) in t.planes.iter().enumerate() {
            let idx = named(t, pt.plane, sub);
            if idx.is_empty() {
                continue;
            }
            if conflicts_with(&pre, pt.res.as_raw() as u64, ts) {
                flush(&mut pre, &mut copies, &mut post);
            }
            if t.aliased {
                let raw = pt.res.as_raw() as usize;
                let twin_intra = crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra);
                if twin_intra {
                    flush(&mut pre, &mut copies, &mut post);
                    crate::depth_alias::emit_global_flush(l);
                    barrier(l, &[entry(&pt.res, (ALL, ALL), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL, COPY), (UA, CD), (LU, LC), ts));
            post.push(entry(&pt.res, (COPY, ALL), (CD, UA), (LC, LU), ts));
            copies.push((depth, t, pi, idx));
        }
    }
    flush(&mut pre, &mut copies, &mut post);
}

/// Before a batch with a barrier out of the unordered or target layout: twin -> depth.
/// `before_subs` gives the list-tracked `(subresource, current_layout)` pairs returned by
/// `layouts::note` so `depth` is transitioned from its actual current layout (e.g.
/// `DEPTH_STENCIL_WRITE`) into `COMMON` / `COPY_DEST` before `CopyTextureRegion`.
#[cfg_attr(not(test), allow(dead_code))]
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
    for pt in &t.planes {
        let idx = named(t, pt.plane, sub);
        if idx.is_empty() {
            continue;
        }
        let ts = twin_sub(t, sub);
        barrier(l, &[entry(&pt.res, (ALL, COPY), (UA, CS), (LU, LC), ts)]);
        copy(l, t, depth, pt, &idx, false);
        barrier(l, &[entry(&pt.res, (COPY, ALL), (CS, UA), (LC, LU), ts)]);
    }
}

/// Batched `leave`: merges all non-overlapping depth + twin pre-barriers, copies, and twin
/// post-barriers across all `Op::Leave` ops from one `Barrier()` call.
pub(crate) fn leave_batch(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, ops: &[(&ID3D12Resource, &Twin, [u64; 3], &[([u64; 3], u32)], bool)]) {
    if ops.is_empty() {
        return;
    }
    let mut pre: Vec<[u64; 8]> = Vec::new();
    let mut post: Vec<[u64; 8]> = Vec::new();
    let mut copies: Vec<(&ID3D12Resource, &Twin, usize, Vec<u32>)> = Vec::new();
    let flush = |pre: &mut Vec<[u64; 8]>, copies: &mut Vec<(&ID3D12Resource, &Twin, usize, Vec<u32>)>, post: &mut Vec<[u64; 8]>| {
        if !pre.is_empty() {
            barrier(l, pre);
            pre.clear();
        }
        for (depth, t, pi, idx) in copies.drain(..) {
            copy(l, t, depth, &t.planes[pi], &idx, false);
        }
        if !post.is_empty() {
            barrier(l, post);
            post.clear();
        }
    };
    let whole = [u32::MAX as u64, 0, 0];
    let is_direct = unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT;
    for &(depth, t, sub, before_subs, depth_intra) in ops {
        LEFT.hit();
        let depth_raw = depth.as_raw() as u64;
        let ts = twin_sub(t, sub);
        let depth_conflict = if before_subs.is_empty() {
            conflicts_with(&pre, depth_raw, sub)
        } else {
            before_subs.iter().any(|&(s, _)| conflicts_with(&pre, depth_raw, s))
        };
        let twin_conflict = t.planes.iter().any(|pt| conflicts_with(&pre, pt.res.as_raw() as u64, ts));
        if depth_conflict || twin_conflict || depth_intra {
            flush(&mut pre, &mut copies, &mut post);
        }
        if depth_intra {
            crate::depth_alias::emit_global_flush(l);
            if is_direct {
                // Stage 1: whole-resource UNDEFINED -> DEPTH_STENCIL_WRITE (DISCARD) clears HTILE;
                // Stage 2: DSW -> COMMON (COPY_DEST) ahead of twin -> depth copy.
                barrier(l, &[entry_flags(depth, (ALL, ALL), (NA, DSW_ACC), (LUNDEF, LDSW), whole, FDISCARD)]);
                pre.push(entry(depth, (ALL, COPY), (DSW_ACC, CD), (LDSW, LC), whole));
            } else {
                crate::depth_alias::COMPUTE_INTRA_SKIP.hit();
                pre.push(entry(depth, (ALL, COPY), (NA, CD), (LUNDEF, LC), whole));
            }
        } else if before_subs.is_empty() {
            pre.push(entry(depth, (COPY, COPY), (CS, CD), (LC, LC), sub));
        } else {
            for &(s, b) in before_subs {
                if b == LC.0 as u32 {
                    pre.push(entry(depth, (COPY, COPY), (CS, CD), (LC, LC), s));
                } else {
                    let acc = if b == u32::MAX {
                        D3D12_BARRIER_ACCESS_NO_ACCESS
                    } else {
                        crate::layout_access(b).unwrap_or(D3D12_BARRIER_ACCESS_COMMON)
                    };
                    pre.push(entry(depth, (ALL, COPY), (acc, CD), (D3D12_BARRIER_LAYOUT(b as i32), LC), s));
                }
            }
        }
        for (pi, pt) in t.planes.iter().enumerate() {
            let idx = named(t, pt.plane, sub);
            if idx.is_empty() {
                continue;
            }
            if t.aliased {
                let raw = pt.res.as_raw() as usize;
                let twin_intra = crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra);
                if twin_intra {
                    flush(&mut pre, &mut copies, &mut post);
                    crate::depth_alias::emit_global_flush(l);
                    barrier(l, &[entry(&pt.res, (ALL, ALL), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL, COPY), (UA, CS), (LU, LC), ts));
            post.push(entry(&pt.res, (COPY, ALL), (CS, UA), (LC, LU), ts));
            copies.push((depth, t, pi, idx));
        }
    }
    flush(&mut pre, &mut copies, &mut post);
}

/// After a batch with a barrier between the unordered and target layouts on a two-plane
/// texture: the twins' own.
pub(crate) fn inside(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, t: &Twin) {
    let whole = [u32::MAX as u64, 0, 0];
    if t.aliased {
        let mut reinits = Vec::new();
        for pt in &t.planes {
            let raw = pt.res.as_raw() as usize;
            if crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra) {
                reinits.push(entry(&pt.res, (ALL, ALL), (NA, UA), (LUNDEF, LU), whole));
                crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
            }
        }
        if !reinits.is_empty() {
            crate::depth_alias::emit_global_flush(l);
            barrier(l, &reinits);
        }
    }
    let es: Vec<[u64; 8]> = t.planes.iter().map(|pt| entry(&pt.res, (ALL, ALL), (UA, UA), (LU, LU), whole)).collect();
    barrier(l, &es);
}

/// After a batch where an aliased twin entered `UNORDERED_ACCESS` via `DISCARD`/`UNDEFINED`
/// without a depth -> twin copy: record the twin touch (and emit an inline `UNDEFINED -> UA`
/// barrier if another twin evicted it earlier within the same command list).
pub(crate) fn activate_twin(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, t: &Twin) {
    if !t.aliased {
        return;
    }
    let whole = [u32::MAX as u64, 0, 0];
    let mut es = Vec::new();
    for pt in &t.planes {
        let raw = pt.res.as_raw() as usize;
        if crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra) {
            es.push(entry(&pt.res, (ALL, ALL), (NA, UA), (LUNDEF, LU), whole));
            crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
        }
    }
    if !es.is_empty() {
        crate::depth_alias::emit_global_flush(l);
        barrier(l, &es);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_skips_discard_and_undefined_copies_and_detects_subresource_overlap() {
        let u = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
        let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let discard = D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32;
        let dummy = Twin { planes: Vec::new(), mips: 1, slices: 1, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };

        // Normal enter (DSW -> UA) and leave (UA -> DSW) still emit sync ops.
        let mut e = [0u64; 8];
        let (mut b, mut a) = (dsw, u);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), Some(Op::Enter));
        assert_eq!(a, common);

        let mut e = [0u64; 8];
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), Some(Op::Leave));
        assert_eq!(b, common);

        // DISCARD entering UA skips the dead depth->twin copy and leaves depth in COMMON.
        let mut e = [0u64; 8];
        e[7] = discard as u64;
        let (mut b, mut a) = (dsw, u);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), None);
        assert_eq!(a, common);

        // UNDEFINED entering UA skips the dead depth->twin copy and leaves depth in COMMON.
        let mut e = [0u64; 8];
        let (mut b, mut a) = (undef, u);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), None);
        assert_eq!(a, common);

        // DISCARD leaving UA skips the dead twin->depth copy and transitions depth from COMMON.
        let mut e = [0u64; 8];
        e[7] = discard as u64;
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), None);
        assert_eq!(b, common);

        // Leaving UA into UNDEFINED skips the dead twin->depth copy and transitions depth COMMON->UNDEFINED.
        let mut e = [0u64; 8];
        let (mut b, mut a) = (u, undef);
        assert_eq!(rewrite(&mut e, &dummy, &mut b, &mut a), None);
        assert_eq!((b, a), (common, undef));

        // Disjoint array slices do not conflict, allowing barrier batching; overlapping or whole-resource ranges do.
        let slice = |s: u32| [0u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let whole = [u32::MAX as u64, 0, 0];
        assert!(!subs_may_overlap(slice(0), slice(1)));
        assert!(!subs_may_overlap(slice(0), slice(5)));
        assert!(subs_may_overlap(slice(2), slice(2)));
        assert!(subs_may_overlap(slice(0), whole));
        assert!(subs_may_overlap(whole, slice(3)));
    }

    #[test]
    fn in_step_elides_readonly_reenter_and_invalidates_on_every_hazard() {
        let u = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let sr = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
        let dsr = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 as u32;
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let cs = D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32;
        let acc_ua = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let acc_sr = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        let acc_dsr = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
        let acc_dsw = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
        let acc_cs = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
        let acc_common = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
        let whole = [u32::MAX as u64, 0, 0];
        let partial = [0u64, 0, 0];
        let mk = |ab: u32, aa: u32, sub: [u64; 3], flags: u32| -> [u64; 8] {
            [0, ab as u64 | (aa as u64) << 32, 0, 0, sub[0], sub[1], sub[2], flags as u64]
        };

        let dummy = Twin { planes: Vec::new(), mips: 1, slices: 1, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
        let aliased = Twin { planes: Vec::new(), mips: 1, slices: 1, planar: false, aliased: true, seen: std::sync::atomic::AtomicU8::new(0) };
        let res = 0x1000usize;
        test_set_in_step(Some(true));

        // 1. Leave (UA -> SR) marks in_step; RO transition (SR -> DSR -> CS) keeps it;
        //    re-entering UA elides the depth -> twin copy and clears in_step!
        let st = ListState::default();
        let before_elided = ENTER_ELIDED_IN_STEP.get();
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(st.is_in_step(res));

        st.note_non_twin_barrier(res, sr, dsr, acc_sr, acc_dsr, false);
        assert!(st.is_in_step(res));
        st.note_non_twin_barrier(res, dsr, cs, acc_dsr, acc_cs, false);
        assert!(st.is_in_step(res));

        let mut e = mk(acc_cs, acc_ua, whole, 0);
        let (mut b, mut a) = (cs, u);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), None, "read-only Enter elided");
        assert_eq!(a, common);
        assert_eq!(ENTER_ELIDED_IN_STEP.get(), before_elided + 1);
        assert!(!st.is_in_step(res), "entering UA clears in_step because shaders may write twin");

        // 2. Write layout (SR -> DSW) invalidates in_step -> next Enter MUST copy.
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(st.is_in_step(res));
        st.note_non_twin_barrier(res, sr, dsw, acc_sr, acc_dsw, false);
        assert!(!st.is_in_step(res));
        let mut e = mk(acc_dsw, acc_ua, whole, 0);
        let (mut b, mut a) = (dsw, u);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Enter));

        // 3. COMMON layout/access, DISCARD, Clear/Copy invalidate, Reset, partial subresource,
        //    aliased twin, and VICTORY_TWIN_IN_STEP=0 all prevent elision.
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_non_twin_barrier(res, sr, common, acc_sr, acc_common, false);
        assert!(!st.is_in_step(res), "COMMON invalidates in_step");

        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_non_twin_barrier(res, sr, sr, acc_sr, acc_sr, true);
        assert!(!st.is_in_step(res), "DISCARD invalidates in_step");

        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.invalidate(res); // ClearDepthStencilView / CopyTextureRegion / CopyResource / writable DSV
        assert!(!st.is_in_step(res));

        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.clear(); // Reset
        assert!(!st.is_in_step(res));

        // Partial subresource never marks or elides.
        let mut e = mk(acc_ua, acc_sr, partial, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(!st.is_in_step(res));

        // Aliased twin never elides.
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &aliased, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(!st.is_in_step(res));

        // Opt-out switch disables elision.
        test_set_in_step(Some(false));
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(!st.is_in_step(res));
        test_set_in_step(None);
    }
}
