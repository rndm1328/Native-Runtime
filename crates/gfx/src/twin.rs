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
pub(crate) static BATCH_COALESCED: host::Counter = host::Counter::new("gfx: depth-twin per-slice barrier batches coalesced into whole-resource CopyResource (WS3B.2)");
pub(crate) static LEAVE_THEN_WHOLE_CLEAR: host::Counter = host::Counter::new("gfx: depth-twin Leave -> DSW followed immediately by ClearDepthStencilView (counted only, WS3B.5)");
static SEEN: [host::Counter; 2] = [
    host::Counter::new("gfx: depth textures with a twin given an unordered-access view (each counted once: the rest need no twin)"),
    host::Counter::new("gfx: depth textures with a twin given a depth-stencil view (each counted once: the rest need no depth form)"),
];
static INSIDE: host::Counter = host::Counter::new("gfx: barriers between the unordered and target layouts on a depth texture with a twin (made on the twin)");
pub(crate) static NATIVE_DEPTH_UAV_RESOURCES: host::Counter = host::Counter::new("gfx: depth textures created with native D3D12 UAV support (VICTORY_NATIVE_DEPTH_UAV=1, no colour twin)");
pub(crate) static NATIVE_DEPTH_UAV_VIEWS: host::Counter = host::Counter::new("gfx: native depth/stencil UAVs created directly on depth textures (VICTORY_NATIVE_DEPTH_UAV=1)");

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

/// Active D3D12 device's `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL` + planar `FORMAT_SUPPORT` probe result (WS3 Track 3A).
static NATIVE_DEPTH_UAV_SUPPORTED: AtomicBool = AtomicBool::new(false);
static NATIVE_DEPTH_UAV_D32S8_INTERLEAVED: AtomicBool = AtomicBool::new(false);
static NATIVE_DEPTH_UAV_D32S8_PLANAR: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(crate) static TEST_NATIVE_DEPTH_UAV_LOCK: Mutex<()> = Mutex::new(());
#[cfg(test)]
static TEST_NATIVE_DEPTH_UAV: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0=env, 1=off, 2=on

#[cfg(test)]
pub(crate) fn test_set_native_depth_uav(enabled: Option<bool>) {
    TEST_NATIVE_DEPTH_UAV.store(
        match enabled {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Release,
    );
}

/// Record the active device's `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL` and planar `D32S8` typed-UAV
/// format-support probe result (called on device init in `card::check` before any resource creation).
pub(crate) fn set_native_depth_uav_caps(supported: bool, d32s8_interleaved: bool, d32s8_planar_uav: bool) {
    NATIVE_DEPTH_UAV_SUPPORTED.store(supported, Release);
    NATIVE_DEPTH_UAV_D32S8_INTERLEAVED.store(d32s8_interleaved, Release);
    NATIVE_DEPTH_UAV_D32S8_PLANAR.store(d32s8_planar_uav, Release);
}

/// Returns `(uav_of_depth_stencil_supported, d32s8_interleaved, d32s8_planar_uav)` reported by the
/// active device.
pub(crate) fn native_depth_uav_caps() -> (bool, bool, bool) {
    (
        NATIVE_DEPTH_UAV_SUPPORTED.load(Acquire),
        NATIVE_DEPTH_UAV_D32S8_INTERLEAVED.load(Acquire),
        NATIVE_DEPTH_UAV_D32S8_PLANAR.load(Acquire),
    )
}

/// Whether the explicit opt-in switch `VICTORY_NATIVE_DEPTH_UAV=1` (or alias `VICTORY_DEPTH_UAV=1`)
/// is enabled (default off).
pub(crate) fn native_depth_uav_env_on() -> bool {
    #[cfg(test)]
    match TEST_NATIVE_DEPTH_UAV.load(Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_NATIVE_DEPTH_UAV").as_deref() == Ok("1")
            || std::env::var("VICTORY_DEPTH_UAV").as_deref() == Ok("1")
    })
}

/// Map `(parent_resource_format, plane)` to the exact Direct3D 12 native depth/stencil UAV view
/// format (Agility SDK 1.621.0 specification, separate-plane D32S8 mode). Returns `None` for
/// unsupported formats (including `D24_UNORM_S8_UINT` / `R24G8_TYPELESS`) or invalid planes.
pub(crate) fn native_depth_uav_format(res_fmt: DXGI_FORMAT, plane: u32) -> Option<DXGI_FORMAT> {
    match (res_fmt, plane) {
        (DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM, 0) => Some(DXGI_FORMAT_R16_UNORM),
        (DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT, 0) => Some(DXGI_FORMAT_R32_FLOAT),
        (DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 0) => {
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        }
        (DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1) => {
            Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
        }
        _ => None,
    }
}

/// Whether a depth texture with game flags `game_flags` and PC description `d` should use native
/// Direct3D 12 depth/stencil UAVs instead of allocating a colour twin (`VICTORY_NATIVE_DEPTH_UAV=1`
/// AND active device reports `UAVOfDepthStencilSupported`). `D24_UNORM_S8_UINT` / `R24G8_TYPELESS`,
/// multisampled textures, non-2D textures, and `D32S8` when `D32S8Interleaved == true` are NOT
/// eligible and fall back cleanly to colour twins.
pub(crate) fn native_depth_uav_supports(game_flags: i32, d: &D3D12_RESOURCE_DESC1) -> bool {
    if !native_depth_uav_env_on() {
        return false;
    }
    let (supported, d32s8_interleaved, d32s8_planar_uav) = native_depth_uav_caps();
    if !supported {
        return false;
    }
    let fmt_ok = match d.Format {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => true,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => true,
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            !d32s8_interleaved && d32s8_planar_uav
        }
        _ => false,
    };
    fmt_ok
        && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count.max(1) == 1
        && game_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        && game_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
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

/// Map a single `D3D12_BARRIER_ACCESS` to its narrowest legal `D3D12_BARRIER_SYNC` scope for
/// Enhanced Barriers, falling back to `D3D12_BARRIER_SYNC_ALL` for `COMMON`, `NO_ACCESS`, or any
/// combined/unlisted access bitmask (WS3B.1).
///
/// Note on `NO_ACCESS`: D3D12 Enhanced Barrier validation (error 1417) forbids `SYNC_NONE` on
/// `SyncBefore` if the subresource was accessed earlier in the same `ExecuteCommandLists` (even
/// when transitioning from `UNDEFINED`), so `NO_ACCESS` maps to `SYNC_ALL`, matching `lib.rs`'s
/// `UNDEFINED_SYNCED` invariant.
#[inline]
pub(crate) fn sync_for_access(access: D3D12_BARRIER_ACCESS) -> D3D12_BARRIER_SYNC {
    match access {
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ => {
            D3D12_BARRIER_SYNC_DEPTH_STENCIL
        }
        D3D12_BARRIER_ACCESS_RENDER_TARGET => D3D12_BARRIER_SYNC_RENDER_TARGET,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS => {
            D3D12_BARRIER_SYNC_ALL_SHADING
        }
        D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_COPY_DEST => {
            D3D12_BARRIER_SYNC_COPY
        }
        D3D12_BARRIER_ACCESS_RESOLVE_SOURCE | D3D12_BARRIER_ACCESS_RESOLVE_DEST => {
            D3D12_BARRIER_SYNC_RESOLVE
        }
        D3D12_BARRIER_ACCESS_NO_ACCESS => D3D12_BARRIER_SYNC_ALL,
        _ => D3D12_BARRIER_SYNC_ALL,
    }
}

/// Queue-type-safe wrapper around [`sync_for_access`]: graphics-only sync scopes (`DEPTH_STENCIL`,
/// `RENDER_TARGET`, `RESOLVE`) are forbidden on `COMPUTE` command lists and fall back to
/// `SYNC_ALL` there.
#[inline]
fn sync_for_access_on_list(access: D3D12_BARRIER_ACCESS, is_direct: bool) -> D3D12_BARRIER_SYNC {
    let s = sync_for_access(access);
    if !is_direct
        && matches!(
            s,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL
                | D3D12_BARRIER_SYNC_RENDER_TARGET
                | D3D12_BARRIER_SYNC_RESOLVE
        )
    {
        return D3D12_BARRIER_SYNC_ALL;
    }
    s
}

/// Compute `[plane0_mask, plane1_mask]` of subresources (`mip + slice * mips`, `0..64`) named by
/// an Enhanced Barrier subresource descriptor `sub`. Returns `None` if `mips * slices` is 0 or
/// exceeds 64, or if a ranged descriptor exceeds `(mips, slices)` (callers treat `None`
/// conservatively: never elide, whole-resource invalidate on writes).
fn sub_masks(mips: u32, slices: u32, planar: bool, sub: [u64; 3]) -> Option<[u64; 2]> {
    let per_plane = mips.checked_mul(slices)?;
    if per_plane == 0 || per_plane > 64 {
        return None;
    }
    let all_plane = if per_plane == 64 { u64::MAX } else { (1u64 << per_plane) - 1 };
    let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
    if mips_n == 0 {
        if first == u32::MAX {
            return Some([all_plane, if planar { all_plane } else { 0 }]);
        }
        let plane = first / per_plane;
        let idx = first % per_plane;
        return match plane {
            0 => Some([1u64 << idx, 0]),
            1 if planar => Some([0, 1u64 << idx]),
            _ => Some([0, 0]),
        };
    }
    let fm = first;
    let nm = mips_n;
    let fs = sub[1] as u32;
    let ns = ((sub[1] >> 32) as u32).max(1);
    let fp = sub[2] as u32;
    let np = ((sub[2] >> 32) as u32).max(1);
    if fm.checked_add(nm).is_none_or(|end| end > mips)
        || fs.checked_add(ns).is_none_or(|end| end > slices)
    {
        return None;
    }
    let mut mask = 0u64;
    for s in fs..fs + ns {
        for m in fm..fm + nm {
            mask |= 1u64 << (m + s * mips);
        }
    }
    let fp_end = fp.saturating_add(np);
    let m0 = if fp == 0 && fp_end > 0 { mask } else { 0 };
    let m1 = if planar && fp <= 1 && fp_end > 1 { mask } else { 0 };
    Some([m0, m1])
}

struct InStepEntry {
    real: usize,
    mips: u32,
    slices: u32,
    planar: bool,
    /// Per-plane bitmasks of subresources (`mip + slice * mips`, `0..64`) currently proven
    /// byte-identical between depth and colour twin.
    masks: [u64; 2],
}

/// Per-command-list tracking of twinned depth textures whose subresources are currently proven
/// byte-identical (`in_step`) between the depth plane and colour UAV twin after a `Leave` copy
/// into a strictly read-only layout, with no intervening write/discard/clear/copy (WS3B.3); plus
/// per-list detection of `Leave -> DEPTH_STENCIL_WRITE` followed immediately by a whole
/// `ClearDepthStencilView` (WS3B.5).
#[derive(Default)]
pub(crate) struct ListState {
    any: AtomicBool,
    in_step: Mutex<Vec<InStepEntry>>,
    any_pending_dsw_leave: AtomicBool,
    pending_dsw_leave: Mutex<Vec<usize>>,
}

impl ListState {
    /// True if any subresource of `real` is currently tracked `in_step`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn is_in_step(&self, real: usize) -> bool {
        if real == 0 || !self.any.load(Acquire) {
            return false;
        }
        self.in_step.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|e| e.real == real && e.masks != [0, 0])
    }

    /// True iff every subresource named by `sub` on `real` is currently tracked `in_step`.
    #[inline]
    pub(crate) fn is_in_step_sub(&self, real: usize, twin: &Twin, sub: [u64; 3]) -> bool {
        if real == 0 || !self.any.load(Acquire) {
            return false;
        }
        let Some(req) = sub_masks(twin.mips, twin.slices, twin.planar, sub) else {
            return false;
        };
        if req == [0, 0] {
            return false;
        }
        let g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().any(|e| {
            e.real == real
                && e.mips == twin.mips
                && e.slices == twin.slices
                && e.planar == twin.planar
                && (e.masks[0] & req[0]) == req[0]
                && (e.masks[1] & req[1]) == req[1]
        })
    }

    /// Mark every subresource named by `sub` on `real` as `in_step`.
    pub(crate) fn mark_in_step_sub(&self, real: usize, twin: &Twin, sub: [u64; 3]) {
        if real == 0 {
            return;
        }
        let Some(m) = sub_masks(twin.mips, twin.slices, twin.planar, sub) else {
            self.invalidate(real);
            return;
        };
        if m == [0, 0] {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = g.iter_mut().find(|e| e.real == real) {
            if e.mips != twin.mips || e.slices != twin.slices || e.planar != twin.planar {
                *e = InStepEntry { real, mips: twin.mips, slices: twin.slices, planar: twin.planar, masks: m };
            } else {
                e.masks[0] |= m[0];
                e.masks[1] |= m[1];
            }
        } else {
            g.push(InStepEntry { real, mips: twin.mips, slices: twin.slices, planar: twin.planar, masks: m });
        }
        self.any.store(true, Release);
    }

    /// Clear `in_step` for only the subresources named by `sub` on `real` (or whole resource if
    /// `sub` cannot be represented in the 64-subresource bitmask).
    #[inline]
    pub(crate) fn invalidate_sub(&self, real: usize, twin: &Twin, sub: [u64; 3]) {
        if real == 0 || !self.any.load(Acquire) {
            return;
        }
        let Some(m) = sub_masks(twin.mips, twin.slices, twin.planar, sub) else {
            self.invalidate(real);
            return;
        };
        if m == [0, 0] {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|e| e.real == real) {
            if g[pos].mips != twin.mips || g[pos].slices != twin.slices || g[pos].planar != twin.planar {
                g.swap_remove(pos);
            } else {
                g[pos].masks[0] &= !m[0];
                g[pos].masks[1] &= !m[1];
                if g[pos].masks == [0, 0] {
                    g.swap_remove(pos);
                }
            }
            if g.is_empty() {
                self.any.store(false, Release);
            }
        }
    }

    /// Conservatively invalidate all subresources of `real`.
    #[inline]
    pub(crate) fn invalidate(&self, real: usize) {
        if real == 0 || !self.any.load(Acquire) {
            return;
        }
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|e| e.real == real) {
            g.swap_remove(pos);
            if g.is_empty() {
                self.any.store(false, Release);
            }
        }
    }

    #[inline]
    pub(crate) fn note_dsw_leave(&self, real: usize) {
        if real == 0 {
            return;
        }
        let mut g = self.pending_dsw_leave.lock().unwrap_or_else(|e| e.into_inner());
        if !g.contains(&real) {
            g.push(real);
        }
        self.any_pending_dsw_leave.store(true, Release);
    }

    #[inline]
    pub(crate) fn clear_dsw_leave(&self, real: usize) {
        if real == 0 || !self.any_pending_dsw_leave.load(Acquire) {
            return;
        }
        let mut g = self.pending_dsw_leave.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|&r| r == real) {
            g.swap_remove(pos);
            if g.is_empty() {
                self.any_pending_dsw_leave.store(false, Release);
            }
        }
    }

    #[inline]
    pub(crate) fn clear_all_dsw_leaves(&self) {
        if !self.any_pending_dsw_leave.load(Acquire) {
            return;
        }
        let mut g = self.pending_dsw_leave.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
        self.any_pending_dsw_leave.store(false, Release);
    }

    /// Record a `ClearDepthStencilView` on `real` (`whole` = no partial clip rects): hits
    /// `LEAVE_THEN_WHOLE_CLEAR` if `real` had an immediately preceding `Op::Leave -> DSW`, and
    /// invalidates all `in_step` subresources of `real`.
    #[inline]
    pub(crate) fn note_clear_depth(&self, real: usize, whole: bool) {
        if real != 0 && self.any_pending_dsw_leave.load(Acquire) {
            let mut hit = false;
            {
                let mut g = self.pending_dsw_leave.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = g.iter().position(|&r| r == real) {
                    g.swap_remove(pos);
                    hit = true;
                    if g.is_empty() {
                        self.any_pending_dsw_leave.store(false, Release);
                    }
                }
            }
            if hit && whole {
                LEAVE_THEN_WHOLE_CLEAR.hit();
            }
        }
        self.invalidate(real);
    }

    #[inline]
    pub(crate) fn clear(&self) {
        if self.any.load(Acquire) {
            let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
            g.clear();
            self.any.store(false, Release);
        }
        self.clear_all_dsw_leaves();
    }

    /// Update `in_step` for a non-twin -> non-twin texture barrier on `real`: keep `in_step` only
    /// across strictly read-only layouts and accesses with no `DISCARD` flag; invalidate touched
    /// subresources otherwise. Always clears any pending `Leave -> DSW` flag on `real`.
    #[inline]
    pub(crate) fn note_non_twin_barrier(
        &self,
        real: usize,
        before: u32,
        after: u32,
        acc_before: u32,
        acc_after: u32,
        discard: bool,
        sub: [u64; 3],
    ) {
        self.clear_dsw_leave(real);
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
        let mut g = self.in_step.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|e| e.real == real) {
            match sub_masks(g[pos].mips, g[pos].slices, g[pos].planar, sub) {
                Some(m) => {
                    g[pos].masks[0] &= !m[0];
                    g[pos].masks[1] &= !m[1];
                    if g[pos].masks == [0, 0] {
                        g.swap_remove(pos);
                    }
                }
                None => {
                    g.swap_remove(pos);
                }
            }
            if g.is_empty() {
                self.any.store(false, Release);
            }
        }
    }
}

/// The game's texture barrier entry `e` (words as Direct3D 12 lays them; layouts `before` and
/// `after` already the PC's numbers) on a depth texture with twin `twin`: rewritten in place.
/// Between the unordered and target layouts it is the twin's; into them the depth texture goes to
/// the common layout as a copy source, out of them it leaves the common layout as a copy dest.
/// When `state` is provided, tracks per-subresource read-only `in_step` state to elide redundant
/// `depth -> twin` `Enter` copies when the touched subresources stayed read-only since `Leave`,
/// and records `Leave -> DEPTH_STENCIL_WRITE` for `LEAVE_THEN_WHOLE_CLEAR`.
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
    let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
    let acc_before = e[1] as u32;
    let acc_after = (e[1] >> 32) as u32;
    let discard = (e[7] as u32 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32) != 0;
    let sub = [e[4], e[5], e[6]];
    let can_track = state.is_some() && in_step_on() && !twin.aliased;
    if b || a {
        // The discard flag names layouts the twin now takes.
        e[7] = 0;
    }
    match (b, a) {
        (true, true) if !twin.planar => {
            if let Some(st) = state {
                st.invalidate_sub(real, twin, sub);
                st.clear_dsw_leave(real);
            }
            INSIDE.hit();
            e[3] = twin.planes[0].res.as_raw() as u64;
            for side in [0, 32] {
                set(&mut e[0], side, D3D12_BARRIER_SYNC_ALL_SHADING.0);
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0);
            }
            (*before, *after) = (IN[1], IN[1]);
            None
        }
        (true, true) => {
            if let Some(st) = state {
                st.invalidate_sub(real, twin, sub);
                st.clear_dsw_leave(real);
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
            if let Some(st) = state {
                st.clear_dsw_leave(real);
            }
            if discard || *before == undef {
                if let Some(st) = state {
                    st.invalidate_sub(real, twin, sub);
                }
                // Contents are explicitly undefined/discarded: transition depth to COMMON with no copy.
                set(&mut e[0], 32, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COMMON.0);
                *after = common;
                if twin.aliased { Some(Op::ActivateTwin) } else { None }
            } else if can_track
                && state.is_some_and(|st| st.is_in_step_sub(real, twin, sub))
                && is_read_only_layout(*before)
                && is_read_only_access(acc_before)
            {
                // Subresources stayed strictly read-only since `Leave` copied `twin -> depth`: the
                // twin already holds identical bytes, so park depth in COMMON and elide `Enter` copy.
                if let Some(st) = state {
                    st.invalidate_sub(real, twin, sub);
                }
                ENTER_ELIDED_IN_STEP.hit();
                set(&mut e[0], 32, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COMMON.0);
                *after = common;
                None
            } else {
                if let Some(st) = state {
                    st.invalidate_sub(real, twin, sub);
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
                    st.invalidate_sub(real, twin, sub);
                    st.clear_dsw_leave(real);
                }
                // Leaving into UNDEFINED or with DISCARD: no live bytes to carry back to depth.
                set(&mut e[0], 0, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], 0, D3D12_BARRIER_ACCESS_COMMON.0);
                *before = common;
                None
            } else {
                if let Some(st) = state {
                    if can_track && is_read_only_layout(*after) && is_read_only_access(acc_after) {
                        st.mark_in_step_sub(real, twin, sub);
                    } else {
                        st.invalidate_sub(real, twin, sub);
                    }
                    if *after == dsw {
                        st.note_dsw_leave(real);
                    } else {
                        st.clear_dsw_leave(real);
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
                st.note_non_twin_barrier(real, *before, *after, acc_before, acc_after, discard, sub);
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

enum CopySubs {
    Whole,
    List(Vec<u32>),
}

/// Subresources of one plane between the depth texture and its twin (`to_twin`: depth -> twin),
/// whole as `CopyResource` for a one-plane texture's every subresource.
fn copy_subs(l: &ID3D12GraphicsCommandList7, t: &Twin, depth: &ID3D12Resource, pt: &PlaneTwin, subs: CopySubs, to_twin: bool) {
    // lane H: syncs and their bytes, per second in the meter's lines (one card copy per subresource).
    let (sub_count, bytes, is_whole, list) = match subs {
        CopySubs::Whole => {
            let one_slice: u64 = (0..t.mips)
                .map(|m| (pt.width >> m).max(1) * ((pt.height >> m).max(1) as u64) * pt.bpp)
                .sum();
            ((t.mips * t.slices) as u64, one_slice * t.slices as u64, !t.planar, None)
        }
        CopySubs::List(idx) => {
            let b: u64 = idx
                .iter()
                .map(|&i| (pt.width >> (i % t.mips)).max(1) * ((pt.height >> (i % t.mips)).max(1) as u64) * pt.bpp)
                .sum();
            let whole = !t.planar && idx.len() as u32 == t.mips * t.slices;
            (idx.len() as u64, b, whole, Some(idx))
        }
    };
    host::meter::count(SYNCS[to_twin as usize], sub_count, false);
    host::meter::count(SYNC_KB[to_twin as usize], bytes.div_ceil(1024), false);
    if is_whole {
        return unsafe { if to_twin { l.CopyResource(&pt.res, depth) } else { l.CopyResource(depth, &pt.res) } };
    }
    let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // Not owned: the location borrows the resource for the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    if let Some(idx) = list {
        for i in idx {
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
}

/// Subresources `idx` of one plane between the depth texture and its twin (`to_twin`: depth ->
/// twin), whole as CopyResource for a one-plane texture's every subresource.
fn copy(l: &ID3D12GraphicsCommandList7, t: &Twin, depth: &ID3D12Resource, pt: &PlaneTwin, idx: &[u32], to_twin: bool) {
    copy_subs(l, t, depth, pt, CopySubs::List(idx.to_vec()), to_twin);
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
use D3D12_BARRIER_SYNC_ALL_SHADING as ALL_SHADING;
use D3D12_BARRIER_SYNC_COPY as COPY;
use D3D12_BARRIER_SYNC_DEPTH_STENCIL as DS_SYNC;
use D3D12_TEXTURE_BARRIER_FLAG_DISCARD as FDISCARD;

/// Check whether `subs` (all targeting the same non-planar, single-plane texture of shape
/// `(mips, slices)`) partition `0..(mips * slices)` with zero missing and zero duplicate
/// subresources across `subs.len() >= 2` ops (WS3B.2).
fn can_coalesce_subs(mips: u32, slices: u32, planar: bool, plane: u32, subs: &[[u64; 3]]) -> bool {
    if planar || subs.len() < 2 {
        return false;
    }
    let Some(per_plane) = mips.checked_mul(slices) else {
        return false;
    };
    if per_plane < 2 {
        return false;
    }
    let named_raw = |sub: [u64; 3]| -> Option<Vec<u32>> {
        let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
        if mips_n == 0 {
            if first == u32::MAX {
                return Some((0..per_plane).collect());
            }
            return if first / per_plane == plane {
                Some(vec![first % per_plane])
            } else {
                Some(Vec::new())
            };
        }
        let (fp, np) = (sub[2] as u32, ((sub[2] >> 32) as u32).max(1));
        if !(fp..fp.saturating_add(np)).contains(&plane) {
            return Some(Vec::new());
        }
        let (fs, ns) = (sub[1] as u32, ((sub[1] >> 32) as u32).max(1));
        if first.checked_add(mips_n).is_none_or(|e| e > mips)
            || fs.checked_add(ns).is_none_or(|e| e > slices)
        {
            return None;
        }
        Some((fs..fs + ns).flat_map(|s| (first..first + mips_n).map(move |m| m + s * mips)).collect())
    };
    if per_plane <= 64 {
        let full = if per_plane == 64 { u64::MAX } else { (1u64 << per_plane) - 1 };
        let mut seen = 0u64;
        for &sub in subs {
            let Some(idx) = named_raw(sub) else {
                return false;
            };
            if idx.is_empty() {
                return false;
            }
            for i in idx {
                if i >= per_plane {
                    return false;
                }
                let bit = 1u64 << i;
                if (seen & bit) != 0 {
                    return false;
                }
                seen |= bit;
            }
        }
        seen == full
    } else {
        let mut seen = vec![false; per_plane as usize];
        let mut count = 0u32;
        for &sub in subs {
            let Some(idx) = named_raw(sub) else {
                return false;
            };
            if idx.is_empty() {
                return false;
            }
            for i in idx {
                let Some(slot) = seen.get_mut(i as usize) else {
                    return false;
                };
                if *slot {
                    return false;
                }
                *slot = true;
                count += 1;
            }
        }
        count == per_plane
    }
}

/// Unified `before` layout for a coalesced `leave_batch` resource:
/// - `Some(None)`: every op had empty `before_subs` (assume `COMMON`)
/// - `Some(Some(layout))`: every op had non-empty `before_subs` all agreeing on `layout`
/// - `None`: incompatible/heterogeneous `before_subs` (cannot coalesce into one whole barrier)
fn unified_leave_before(before_lists: &[&[([u64; 3], u32)]]) -> Option<Option<u32>> {
    if before_lists.is_empty() {
        return None;
    }
    if before_lists.iter().all(|b| b.is_empty()) {
        return Some(None);
    }
    if before_lists.iter().any(|b| b.is_empty()) {
        return None;
    }
    let first = before_lists[0][0].1;
    if before_lists.iter().all(|b| b.iter().all(|&(_, l)| l == first)) {
        Some(Some(first))
    } else {
        None
    }
}

fn plan_enter_coalesce(ops: &[(&ID3D12Resource, &Twin, [u64; 3])]) -> Vec<usize> {
    if ops.len() < 2 {
        return Vec::new();
    }
    let mut checked: Vec<usize> = Vec::new();
    let mut coalesced: Vec<usize> = Vec::new();
    for &(depth, t, _) in ops {
        let raw = depth.as_raw() as usize;
        if checked.contains(&raw) {
            continue;
        }
        checked.push(raw);
        if t.planar || t.planes.len() != 1 {
            continue;
        }
        let subs: Vec<[u64; 3]> = ops
            .iter()
            .filter(|&&(d, _, _)| d.as_raw() as usize == raw)
            .map(|&(_, _, s)| s)
            .collect();
        if can_coalesce_subs(t.mips, t.slices, t.planar, t.planes[0].plane, &subs) {
            coalesced.push(raw);
        }
    }
    coalesced
}

fn plan_leave_coalesce(
    ops: &[(&ID3D12Resource, &Twin, [u64; 3], &[([u64; 3], u32)], bool)],
) -> Vec<(usize, Option<u32>)> {
    if ops.len() < 2 {
        return Vec::new();
    }
    let mut checked: Vec<usize> = Vec::new();
    let mut coalesced: Vec<(usize, Option<u32>)> = Vec::new();
    for &(depth, t, ..) in ops {
        let raw = depth.as_raw() as usize;
        if checked.contains(&raw) {
            continue;
        }
        checked.push(raw);
        if t.planar || t.planes.len() != 1 {
            continue;
        }
        let mut subs: Vec<[u64; 3]> = Vec::new();
        let mut before_lists: Vec<&[([u64; 3], u32)]> = Vec::new();
        let mut any_intra = false;
        for &(d, _, sub, before_subs, depth_intra) in ops {
            if d.as_raw() as usize == raw {
                if depth_intra {
                    any_intra = true;
                    break;
                }
                subs.push(sub);
                before_lists.push(before_subs);
            }
        }
        if any_intra || subs.len() < 2 {
            continue;
        }
        let Some(unified_before) = unified_leave_before(&before_lists) else {
            continue;
        };
        if can_coalesce_subs(t.mips, t.slices, t.planar, t.planes[0].plane, &subs) {
            coalesced.push((raw, unified_before));
        }
    }
    coalesced
}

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
        barrier(l, &[entry(&pt.res, (ALL_SHADING, COPY), (UA, CD), (LU, LC), ts)]);
        copy(l, t, depth, pt, &idx, true);
        barrier(l, &[entry(&pt.res, (COPY, ALL_SHADING), (CD, UA), (LC, LU), ts)]);
    }
}

/// Batched `enter`: merges non-overlapping twin pre-barriers, copies, and post-barriers across
/// all `Op::Enter` ops from one `Barrier()` call into a single pre-barrier + parallel copies +
/// single post-barrier (cuts per-slice GPU flushes on cube/array shadow maps by 6x-30x), and
/// coalesces full-slice sets of a non-planar texture into 1 whole-resource pre-barrier + 1
/// `CopyResource` + 1 whole-resource post-barrier (WS3B.2).
pub(crate) fn enter_batch(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, ops: &[(&ID3D12Resource, &Twin, [u64; 3])]) {
    if ops.is_empty() {
        return;
    }
    let coalesced = plan_enter_coalesce(ops);
    let mut emitted_coalesced: Vec<usize> = Vec::new();
    let mut pre: Vec<[u64; 8]> = Vec::new();
    let mut post: Vec<[u64; 8]> = Vec::new();
    let mut copies: Vec<(&ID3D12Resource, &Twin, usize, CopySubs)> = Vec::new();
    let flush = |pre: &mut Vec<[u64; 8]>, copies: &mut Vec<(&ID3D12Resource, &Twin, usize, CopySubs)>, post: &mut Vec<[u64; 8]>| {
        if !pre.is_empty() {
            barrier(l, pre);
            pre.clear();
        }
        for (depth, t, pi, subs) in copies.drain(..) {
            copy_subs(l, t, depth, &t.planes[pi], subs, true);
        }
        if !post.is_empty() {
            barrier(l, post);
            post.clear();
        }
    };
    let whole = [u32::MAX as u64, 0, 0];
    for &(depth, t, sub) in ops {
        let depth_raw = depth.as_raw() as usize;
        if coalesced.contains(&depth_raw) {
            if emitted_coalesced.contains(&depth_raw) {
                continue;
            }
            emitted_coalesced.push(depth_raw);
            BATCH_COALESCED.hit();
            ENTERED.hit();
            let pt = &t.planes[0];
            if conflicts_with(&pre, pt.res.as_raw() as u64, whole) {
                flush(&mut pre, &mut copies, &mut post);
            }
            if t.aliased {
                let raw = pt.res.as_raw() as usize;
                let twin_intra = crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra);
                if twin_intra {
                    flush(&mut pre, &mut copies, &mut post);
                    crate::depth_alias::emit_global_flush(l);
                    barrier(l, &[entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL_SHADING, COPY), (UA, CD), (LU, LC), whole));
            post.push(entry(&pt.res, (COPY, ALL_SHADING), (CD, UA), (LC, LU), whole));
            copies.push((depth, t, 0, CopySubs::Whole));
            continue;
        }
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
                    barrier(l, &[entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL_SHADING, COPY), (UA, CD), (LU, LC), ts));
            post.push(entry(&pt.res, (COPY, ALL_SHADING), (CD, UA), (LC, LU), ts));
            copies.push((depth, t, pi, CopySubs::List(idx)));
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
    let is_direct = unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT;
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
                    let sb = sync_for_access_on_list(acc, is_direct);
                    entry(depth, (sb, COPY), (acc, CD), (D3D12_BARRIER_LAYOUT(b as i32), LC), s)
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
        barrier(l, &[entry(&pt.res, (ALL_SHADING, COPY), (UA, CS), (LU, LC), ts)]);
        copy(l, t, depth, pt, &idx, false);
        barrier(l, &[entry(&pt.res, (COPY, ALL_SHADING), (CS, UA), (LC, LU), ts)]);
    }
}

/// Batched `leave`: merges all non-overlapping depth + twin pre-barriers, copies, and twin
/// post-barriers across all `Op::Leave` ops from one `Barrier()` call, and coalesces full-slice
/// sets of a non-planar texture into 1 whole-resource pre-barrier pair + 1 `CopyResource` + 1
/// whole-resource twin post-barrier (WS3B.2).
pub(crate) fn leave_batch(pc: *mut std::ffi::c_void, l: &ID3D12GraphicsCommandList7, ops: &[(&ID3D12Resource, &Twin, [u64; 3], &[([u64; 3], u32)], bool)]) {
    if ops.is_empty() {
        return;
    }
    let coalesced = plan_leave_coalesce(ops);
    let mut emitted_coalesced: Vec<usize> = Vec::new();
    let mut pre: Vec<[u64; 8]> = Vec::new();
    let mut post: Vec<[u64; 8]> = Vec::new();
    let mut copies: Vec<(&ID3D12Resource, &Twin, usize, CopySubs)> = Vec::new();
    let flush = |pre: &mut Vec<[u64; 8]>, copies: &mut Vec<(&ID3D12Resource, &Twin, usize, CopySubs)>, post: &mut Vec<[u64; 8]>| {
        if !pre.is_empty() {
            barrier(l, pre);
            pre.clear();
        }
        for (depth, t, pi, subs) in copies.drain(..) {
            copy_subs(l, t, depth, &t.planes[pi], subs, false);
        }
        if !post.is_empty() {
            barrier(l, post);
            post.clear();
        }
    };
    let whole = [u32::MAX as u64, 0, 0];
    let is_direct = unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT;
    for &(depth, t, sub, before_subs, depth_intra) in ops {
        let depth_raw_usize = depth.as_raw() as usize;
        if let Some(&(_, unified_before)) = coalesced.iter().find(|&&(r, _)| r == depth_raw_usize) {
            if emitted_coalesced.contains(&depth_raw_usize) {
                continue;
            }
            emitted_coalesced.push(depth_raw_usize);
            BATCH_COALESCED.hit();
            LEFT.hit();
            let depth_raw = depth_raw_usize as u64;
            let pt = &t.planes[0];
            if conflicts_with(&pre, depth_raw, whole) || conflicts_with(&pre, pt.res.as_raw() as u64, whole) {
                flush(&mut pre, &mut copies, &mut post);
            }
            match unified_before {
                None => pre.push(entry(depth, (COPY, COPY), (CS, CD), (LC, LC), whole)),
                Some(b) if b == LC.0 as u32 => pre.push(entry(depth, (COPY, COPY), (CS, CD), (LC, LC), whole)),
                Some(b) => {
                    let acc = if b == u32::MAX {
                        D3D12_BARRIER_ACCESS_NO_ACCESS
                    } else {
                        crate::layout_access(b).unwrap_or(D3D12_BARRIER_ACCESS_COMMON)
                    };
                    let sb = sync_for_access_on_list(acc, is_direct);
                    pre.push(entry(depth, (sb, COPY), (acc, CD), (D3D12_BARRIER_LAYOUT(b as i32), LC), whole));
                }
            }
            if t.aliased {
                let raw = pt.res.as_raw() as usize;
                let twin_intra = crate::depth_alias::record_touch(pc as usize, raw, LU.0 as u32, false).is_some_and(|(_, intra)| intra);
                if twin_intra {
                    flush(&mut pre, &mut copies, &mut post);
                    crate::depth_alias::emit_global_flush(l);
                    barrier(l, &[entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL_SHADING, COPY), (UA, CS), (LU, LC), whole));
            post.push(entry(&pt.res, (COPY, ALL_SHADING), (CS, UA), (LC, LU), whole));
            copies.push((depth, t, 0, CopySubs::Whole));
            continue;
        }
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
                barrier(l, &[entry_flags(depth, (ALL, DS_SYNC), (NA, DSW_ACC), (LUNDEF, LDSW), whole, FDISCARD)]);
                pre.push(entry(depth, (DS_SYNC, COPY), (DSW_ACC, CD), (LDSW, LC), whole));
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
                    let sb = sync_for_access_on_list(acc, is_direct);
                    pre.push(entry(depth, (sb, COPY), (acc, CD), (D3D12_BARRIER_LAYOUT(b as i32), LC), s));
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
                    barrier(l, &[entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole)]);
                    crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
                }
            }
            pre.push(entry(&pt.res, (ALL_SHADING, COPY), (UA, CS), (LU, LC), ts));
            post.push(entry(&pt.res, (COPY, ALL_SHADING), (CS, UA), (LC, LU), ts));
            copies.push((depth, t, pi, CopySubs::List(idx)));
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
                reinits.push(entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole));
                crate::layouts::note_intra_reinit(pc, pt.res.as_raw(), LU.0 as u32);
            }
        }
        if !reinits.is_empty() {
            crate::depth_alias::emit_global_flush(l);
            barrier(l, &reinits);
        }
    }
    let es: Vec<[u64; 8]> = t.planes.iter().map(|pt| entry(&pt.res, (ALL_SHADING, ALL_SHADING), (UA, UA), (LU, LU), whole)).collect();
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
            es.push(entry(&pt.res, (ALL, ALL_SHADING), (NA, UA), (LUNDEF, LU), whole));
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

    static TEST_IN_STEP_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn in_step_elides_readonly_reenter_and_invalidates_on_every_hazard() {
        let _guard = TEST_IN_STEP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
        let mk = |ab: u32, aa: u32, sub: [u64; 3], flags: u32| -> [u64; 8] {
            [0, ab as u64 | (aa as u64) << 32, 0, 0, sub[0], sub[1], sub[2], flags as u64]
        };

        let dummy = Twin { planes: Vec::new(), mips: 1, slices: 1, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
        let aliased = Twin { planes: Vec::new(), mips: 1, slices: 1, planar: false, aliased: true, seen: std::sync::atomic::AtomicU8::new(0) };
        let huge = Twin { planes: Vec::new(), mips: 1, slices: 65, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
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

        st.note_non_twin_barrier(res, sr, dsr, acc_sr, acc_dsr, false, whole);
        assert!(st.is_in_step(res));
        st.note_non_twin_barrier(res, dsr, cs, acc_dsr, acc_cs, false, whole);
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
        st.note_non_twin_barrier(res, sr, dsw, acc_sr, acc_dsw, false, whole);
        assert!(!st.is_in_step(res));
        let mut e = mk(acc_dsw, acc_ua, whole, 0);
        let (mut b, mut a) = (dsw, u);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Enter));

        // 3. COMMON layout/access, DISCARD, Clear/Copy invalidate, Reset, >64 subresources,
        //    aliased twin, and VICTORY_TWIN_IN_STEP=0 all prevent elision.
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_non_twin_barrier(res, sr, common, acc_sr, acc_common, false, whole);
        assert!(!st.is_in_step(res), "COMMON invalidates in_step");

        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &dummy, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_non_twin_barrier(res, sr, sr, acc_sr, acc_sr, true, whole);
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

        // >64 subresources per plane falls back conservatively to non-elision.
        let mut e = mk(acc_ua, acc_sr, whole, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &huge, &mut b, &mut a, Some(&st)), Some(Op::Leave));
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

    #[test]
    fn per_subresource_in_step_elides_ranged_cube_slices_and_handles_partial_invalidation() {
        let _guard = TEST_IN_STEP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let u = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let sr = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let acc_ua = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let acc_sr = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        let acc_dsw = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
        let whole = [u32::MAX as u64, 0, 0];
        let slice_range = |s: u32| [0u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let slice_index = |s: u32| [s as u64, 0, 0];
        let mk = |ab: u32, aa: u32, sub: [u64; 3], flags: u32| -> [u64; 8] {
            [0, ab as u64 | (aa as u64) << 32, 0, 0, sub[0], sub[1], sub[2], flags as u64]
        };

        let cube = Twin { planes: Vec::new(), mips: 1, slices: 6, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
        let res = 0x2000usize;
        test_set_in_step(Some(true));

        // 1. Ranged Leave (UA -> SR) on all 6 cube faces followed by ranged Enter (SR -> UA) elides all 6!
        let st = ListState::default();
        for s in 0..6u32 {
            let mut e = mk(acc_ua, acc_sr, slice_range(s), 0);
            let (mut b, mut a) = (u, sr);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        }
        for s in 0..6u32 {
            assert!(st.is_in_step_sub(res, &cube, slice_range(s)));
        }
        assert!(st.is_in_step_sub(res, &cube, whole));

        let before = ENTER_ELIDED_IN_STEP.get();
        for s in 0..6u32 {
            let mut e = mk(acc_sr, acc_ua, slice_range(s), 0);
            let (mut b, mut a) = (sr, u);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), None, "slice {s} elided");
            assert_eq!(a, common);
        }
        assert_eq!(ENTER_ELIDED_IN_STEP.get(), before + 6);
        assert!(!st.is_in_step(res));

        // 2. Partial invalidation: Leave slices 0..6, write slice 2 (SR -> DSW) -> slice 2 is NOT
        //    elided, whole Enter is NOT elided, while slices 0,1,3,4,5 STAY elidable!
        for s in 0..6u32 {
            let mut e = mk(acc_ua, acc_sr, slice_range(s), 0);
            let (mut b, mut a) = (u, sr);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        }
        st.note_non_twin_barrier(res, sr, dsw, acc_sr, acc_dsw, false, slice_range(2));
        assert!(!st.is_in_step_sub(res, &cube, slice_range(2)), "slice 2 invalidated");
        assert!(!st.is_in_step_sub(res, &cube, whole), "whole resource cannot elide when slice 2 is dirty");
        for s in [0u32, 1, 3, 4, 5] {
            assert!(st.is_in_step_sub(res, &cube, slice_range(s)), "untouched slice {s} stays in_step");
            // Single-index subresource query matches ranged mark identically.
            assert!(st.is_in_step_sub(res, &cube, slice_index(s)));
        }
        // Slice 2 Enter MUST copy.
        let mut e = mk(acc_dsw, acc_ua, slice_range(2), 0);
        let (mut b, mut a) = (dsw, u);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Enter));
        // Slices 0, 1, 3, 4, 5 Enter ELIDE.
        for s in [0u32, 1, 3, 4, 5] {
            let mut e = mk(acc_sr, acc_ua, slice_range(s), 0);
            let (mut b, mut a) = (sr, u);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), None, "slice {s} still elides");
        }
        assert!(!st.is_in_step(res));

        // 3. Conservative whole-resource invalidation (Clear/Copy/DSV) clears ALL slices.
        for s in 0..6u32 {
            let mut e = mk(acc_ua, acc_sr, slice_range(s), 0);
            let (mut b, mut a) = (u, sr);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        }
        st.invalidate(res);
        for s in 0..6u32 {
            assert!(!st.is_in_step_sub(res, &cube, slice_range(s)));
        }

        // 4. Planar D32S8: plane 0 Leave does NOT mark plane 1 or whole resource.
        let planar = Twin { planes: Vec::new(), mips: 1, slices: 2, planar: true, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
        let p0_s0 = [0u64 | (1u64 << 32), 0u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let p1_s0 = [0u64 | (1u64 << 32), 0u64 | (1u64 << 32), 1u64 | (1u64 << 32)];
        let both_s0 = [0u64 | (1u64 << 32), 0u64 | (1u64 << 32), 0u64 | (2u64 << 32)];
        let mut e = mk(acc_ua, acc_sr, p0_s0, 0);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &planar, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        assert!(st.is_in_step_sub(res, &planar, p0_s0));
        assert!(!st.is_in_step_sub(res, &planar, p1_s0));
        assert!(!st.is_in_step_sub(res, &planar, both_s0));
        assert!(!st.is_in_step_sub(res, &planar, whole));

        test_set_in_step(None);
    }

    #[test]
    fn coalesce_full_slice_sets_and_reject_partial_duplicate_planar_and_heterogeneous() {
        let slice = |s: u32| [0u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let all6: Vec<[u64; 3]> = (0..6u32).map(slice).collect();
        let five: Vec<[u64; 3]> = (0..5u32).map(slice).collect();
        let dup6 = vec![slice(0), slice(1), slice(2), slice(3), slice(4), slice(4)];
        let out_of_order = vec![slice(5), slice(2), slice(0), slice(4), slice(1), slice(3)];
        let single_idx: Vec<[u64; 3]> = (0..6u32).map(|s| [s as u64, 0, 0]).collect();

        // 6 per-slice cube ops coalesce to 1 whole-resource op; 5 of 6 do NOT.
        assert!(can_coalesce_subs(1, 6, false, 0, &all6));
        assert!(can_coalesce_subs(1, 6, false, 0, &out_of_order));
        assert!(can_coalesce_subs(1, 6, false, 0, &single_idx));
        assert!(!can_coalesce_subs(1, 6, false, 0, &five), "5 of 6 slices must NOT coalesce");
        assert!(!can_coalesce_subs(1, 6, false, 0, &dup6), "duplicate slices must NOT coalesce");
        assert!(!can_coalesce_subs(1, 6, true, 0, &all6), "planar texture must NOT coalesce");
        assert!(!can_coalesce_subs(1, 1, false, 0, &[slice(0)]), "single op needs no coalescing");

        // Multi-mip + multi-slice: 2 mips x 3 slices covered across 6 ops coalesces.
        let mip_slice = |m: u32, s: u32| [m as u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let all_2x3: Vec<[u64; 3]> = (0..3).flat_map(|s| (0..2).map(move |m| mip_slice(m, s))).collect();
        assert!(can_coalesce_subs(2, 3, false, 0, &all_2x3));
        assert!(!can_coalesce_subs(2, 3, false, 0, &all_2x3[..5]));

        // Leave before_subs compatibility checks.
        let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let empty: &[([u64; 3], u32)] = &[];
        let b_common_0 = [(slice(0), common)];
        let b_common_1 = [(slice(1), common)];
        let b_dsw_1 = [(slice(1), dsw)];
        assert_eq!(unified_leave_before(&[empty, empty]), Some(None));
        assert_eq!(unified_leave_before(&[&b_common_0, &b_common_1]), Some(Some(common)));
        assert_eq!(unified_leave_before(&[&b_common_0, &b_dsw_1]), None, "mixed layouts cannot coalesce");
        assert_eq!(unified_leave_before(&[empty, &b_common_1]), None, "mixed empty/non-empty cannot coalesce");
    }

    #[test]
    fn sync_for_access_maps_every_access_kind_legally() {
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE), D3D12_BARRIER_SYNC_DEPTH_STENCIL);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ), D3D12_BARRIER_SYNC_DEPTH_STENCIL);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_RENDER_TARGET), D3D12_BARRIER_SYNC_RENDER_TARGET);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_SHADER_RESOURCE), D3D12_BARRIER_SYNC_ALL_SHADING);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS), D3D12_BARRIER_SYNC_ALL_SHADING);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_COPY_SOURCE), D3D12_BARRIER_SYNC_COPY);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_COPY_DEST), D3D12_BARRIER_SYNC_COPY);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_RESOLVE_SOURCE), D3D12_BARRIER_SYNC_RESOLVE);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_RESOLVE_DEST), D3D12_BARRIER_SYNC_RESOLVE);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_NO_ACCESS), D3D12_BARRIER_SYNC_ALL);
        assert_eq!(sync_for_access(D3D12_BARRIER_ACCESS_COMMON), D3D12_BARRIER_SYNC_ALL);
        assert_eq!(
            sync_for_access(D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0)),
            D3D12_BARRIER_SYNC_ALL
        );
        // Compute command list safety: graphics-only sync scopes fall back to SYNC_ALL.
        assert_eq!(sync_for_access_on_list(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, true), D3D12_BARRIER_SYNC_DEPTH_STENCIL);
        assert_eq!(sync_for_access_on_list(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, false), D3D12_BARRIER_SYNC_ALL);
        assert_eq!(sync_for_access_on_list(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, false), D3D12_BARRIER_SYNC_ALL_SHADING);
        assert_eq!(sync_for_access_on_list(D3D12_BARRIER_ACCESS_COPY_SOURCE, false), D3D12_BARRIER_SYNC_COPY);
        assert_eq!(sync_for_access_on_list(D3D12_BARRIER_ACCESS_NO_ACCESS, false), D3D12_BARRIER_SYNC_ALL);
    }

    #[test]
    fn leave_then_whole_clear_counts_only_uninterrupted_dsw_leave_to_clear() {
        let _guard = TEST_IN_STEP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let u = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let sr = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
        let acc_ua = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let acc_dsw = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
        let acc_sr = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        let whole = [u32::MAX as u64, 0, 0];
        let slice = |s: u32| [0u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
        let mk = |ab: u32, aa: u32, sub: [u64; 3]| -> [u64; 8] {
            [0, ab as u64 | (aa as u64) << 32, 0, 0, sub[0], sub[1], sub[2], 0]
        };
        let cube = Twin { planes: Vec::new(), mips: 1, slices: 6, planar: false, aliased: false, seen: std::sync::atomic::AtomicU8::new(0) };
        let res = 0x3000usize;
        let st = ListState::default();

        // 1. Multi-slice Leave -> DSW followed immediately by whole ClearDepthStencilView hits ONCE.
        let before = LEAVE_THEN_WHOLE_CLEAR.get();
        for s in 0..6u32 {
            let mut e = mk(acc_ua, acc_dsw, slice(s));
            let (mut b, mut a) = (u, dsw);
            assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        }
        // OMSetRenderTargets binds writable DSV (invalidate in_step) before ClearDepthStencilView.
        st.invalidate(res);
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);
        // Second clear without another Leave -> DSW does not double-count.
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);

        // 2. Intervening draw/dispatch clears pending flag -> does NOT count.
        let mut e = mk(acc_ua, acc_dsw, whole);
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.clear_all_dsw_leaves();
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);

        // 3. Intervening barrier clears pending flag -> does NOT count.
        let mut e = mk(acc_ua, acc_dsw, whole);
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_non_twin_barrier(res, dsw, sr, acc_dsw, acc_sr, false, whole);
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);

        // 4. Intervening Reset clears pending flag -> does NOT count.
        let mut e = mk(acc_ua, acc_dsw, whole);
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.clear();
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);

        // 5. Leave -> SR (not DSW) does NOT count.
        let mut e = mk(acc_ua, acc_sr, whole);
        let (mut b, mut a) = (u, sr);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);

        // 6. Partial-rect clear (whole=false) consumes flag without hitting counter.
        let mut e = mk(acc_ua, acc_dsw, whole);
        let (mut b, mut a) = (u, dsw);
        assert_eq!(rewrite_tracked(&mut e, res, &cube, &mut b, &mut a, Some(&st)), Some(Op::Leave));
        st.note_clear_depth(res, false);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);
        st.note_clear_depth(res, true);
        assert_eq!(LEAVE_THEN_WHOLE_CLEAR.get(), before + 1);
    }

    #[test]
    fn native_depth_uav_format_and_eligibility_matrix() {
        let _guard = TEST_NATIVE_DEPTH_UAV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                set_native_depth_uav_caps(false, false, false);
                test_set_native_depth_uav(None);
            }
        }
        let _reset = ResetGuard;

        // 1. Exact Agility SDK 1.621.0 view format mapping table.
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R16_TYPELESS, 0), Some(DXGI_FORMAT_R16_UNORM));
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_D16_UNORM, 0), Some(DXGI_FORMAT_R16_UNORM));
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R16_TYPELESS, 1), None);
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R32_TYPELESS, 0), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_D32_FLOAT, 0), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R32_TYPELESS, 1), None);
        assert_eq!(
            native_depth_uav_format(DXGI_FORMAT_R32G8X24_TYPELESS, 0),
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        );
        assert_eq!(
            native_depth_uav_format(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 0),
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        );
        assert_eq!(
            native_depth_uav_format(DXGI_FORMAT_R32G8X24_TYPELESS, 1),
            Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
        );
        assert_eq!(
            native_depth_uav_format(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1),
            Some(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
        );
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R32G8X24_TYPELESS, 2), None);
        // D24S8 / R24G8 and colour formats are never eligible.
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R24G8_TYPELESS, 0), None);
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R24G8_TYPELESS, 1), None);
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_D24_UNORM_S8_UINT, 0), None);
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_D24_UNORM_S8_UINT, 1), None);
        assert_eq!(native_depth_uav_format(DXGI_FORMAT_R8G8B8A8_UNORM, 0), None);

        let ds_uav = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let desc = |fmt: DXGI_FORMAT, dim: D3D12_RESOURCE_DIMENSION, samples: u32| D3D12_RESOURCE_DESC1 {
            Dimension: dim,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAGS(ds_uav),
            ..Default::default()
        };

        // 2. Opt-in gate off -> always false even when hardware reports support.
        set_native_depth_uav_caps(true, false, true);
        test_set_native_depth_uav(Some(false));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));

        // 3. Opt-in gate on + hardware unsupported -> always false.
        set_native_depth_uav_caps(false, false, false);
        test_set_native_depth_uav(Some(true));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));

        // 4. Opt-in gate on + hardware supported, separate-plane D32S8 with planar typed-UAV format support.
        set_native_depth_uav_caps(true, false, true);
        assert_eq!(native_depth_uav_caps(), (true, false, true));
        for fmt in [
            DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_D16_UNORM,
            DXGI_FORMAT_R32_TYPELESS,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R32G8X24_TYPELESS,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        ] {
            assert!(
                native_depth_uav_supports(ds_uav, &desc(fmt, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)),
                "format {} should be eligible",
                fmt.0
            );
            // SampleDesc.Count == 0 normalizes to 1 in pc_desc1.
            assert!(native_depth_uav_supports(ds_uav, &desc(fmt, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0)));
        }
        // D24S8 / R24G8, MSAA, non-2D, and missing flags fall back cleanly.
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R24G8_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_D24_UNORM_S8_UINT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1)));
        assert!(!native_depth_uav_supports(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));

        // 5. Driver reports !d32s8_interleaved but lacks TYPED_UNORDERED_ACCESS_VIEW on formats 21/22
        //    -> D16/D32 stay native while D32S8/R32G8X24 falls back cleanly to colour twins.
        set_native_depth_uav_caps(true, false, false);
        assert_eq!(native_depth_uav_caps(), (true, false, false));
        assert!(native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));

        // 6. Hardware reports d32s8_interleaved == true -> D32S8/R32G8X24 falls back to twin while D16/D32 stay native.
        set_native_depth_uav_caps(true, true, false);
        assert_eq!(native_depth_uav_caps(), (true, true, false));
        assert!(native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
        assert!(!native_depth_uav_supports(ds_uav, &desc(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1)));
    }
}
