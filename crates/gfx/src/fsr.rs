//! Opt-in PC AMD FidelityFX SDK 2.x (FSR 4.x) upscaler bridge (`VICTORY_FSR_DLL`).
//!
//! Wraps the five C API exports (`ffxCreateContext`, `ffxDestroyContext`, `ffxConfigure`,
//! `ffxQuery`, `ffxDispatch`) of the title's shipped FidelityFX loader DLL via
//! `host::wrap_game_export`:
//!
//! - When `VICTORY_FSR_DLL` is unset or empty, every call counts a diagnostic counter and
//!   forwards directly to the title's original mapped loader DLL (default behavior unchanged).
//! - When `VICTORY_FSR_DLL=<path>` points to a PC `amd_fidelityfx_loader_dx12.dll` (with sibling
//!   signed `amd_fidelityfx_upscaler_dx12.dll` v4.x), calls are translated cleanly to the PC
//!   Direct3D 12 backend:
//!   - Console backend descriptor IDs (`FFX_API_BACKEND_ID_XBOX`) are rewritten to DX12
//!     (`FFX_API_BACKEND_ID_DX12`), console resource-allocation callback descriptors are omitted,
//!     and wrapped `device` / `commandList` handles are unwrapped to real PC COM pointers.
//!   - Enhanced-barrier title textures passed to `ffxDispatch` are bridged through per-slot
//!     cached legacy `CreateCommittedResource` staging textures (`CopyResource` in/out using
//!     `gfx::layouts`-tracked Enhanced Barriers on the title textures and legacy barriers on the
//!     staging textures), so the PC upscaler's internal legacy `ResourceBarrier` calls never mix
//!     with Enhanced Barriers on any resource.
//!   - After `ffxDispatch`, the title's shader-visible descriptor heaps (`set_heaps`) and compute
//!     root signature / PSO (`restore_compute`) are restored on the command list.
//!
//! All struct definitions and constants follow the public MIT-licensed AMD FidelityFX SDK 2.x
//! C headers (`ffx_api.h`, `ffx_api_types.h`, `ffx_api_dx12.h`, `ffx_upscale.h`).

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::{Interface, PCSTR, PCWSTR};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
};

const SHIPPED_DLL: &str = "amd_fidelityfx_loader_xbox.dll";

// --- Public MIT FidelityFX SDK 2.x constants ----------------------------------------------------

pub const FFX_API_RETURN_OK: u32 = 0;
pub const FFX_API_RETURN_ERROR: u32 = 1;
pub const FFX_API_RETURN_NO_PROVIDER: u32 = 4;
pub const FFX_API_RETURN_ERROR_PARAMETER: u32 = 6;

pub const FFX_API_BACKEND_MASK: u64 = 0xff00_0000;
#[allow(dead_code)]
pub const FFX_API_BACKEND_ID_DX12: u64 = 0x0000_0000;
#[allow(dead_code)]
pub const FFX_API_BACKEND_ID_XBOX: u64 = 0x0200_0000;

pub const FFX_API_EFFECT_ID_UPSCALE: u64 = 0x0001_0000;

pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12: u64 = 0x0000_0002;
pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS: u64 = 0x0000_0003;

pub const FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: u64 = 4;
pub const FFX_API_DESC_TYPE_OVERRIDE_VERSION: u64 = 5;
pub const FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION: u64 = 6;
#[allow(dead_code)]
pub const FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG: u64 = 7;

pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x00;
pub const FFX_API_DISPATCH_DESC_TYPE_UPSCALE: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x01;
pub const FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x06;
pub const FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x09;
pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x0b;

#[allow(dead_code)]
pub const FFX_API_RESOURCE_STATE_COMMON: u32 = 1 << 0;
pub const FFX_API_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 1 << 1;
pub const FFX_API_RESOURCE_STATE_COMPUTE_READ: u32 = 1 << 2;
pub const FFX_API_RESOURCE_STATE_PIXEL_READ: u32 = 1 << 3;
pub const FFX_API_RESOURCE_STATE_COPY_SRC: u32 = 1 << 4;
pub const FFX_API_RESOURCE_STATE_COPY_DEST: u32 = 1 << 5;
pub const FFX_API_RESOURCE_STATE_RENDER_TARGET: u32 = 1 << 8;
pub const FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT: u32 = 1 << 9;

// --- Public MIT FidelityFX SDK 2.x ABI structs --------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxApiHeader {
    pub ty: u64,
    pub p_next: *mut FfxApiHeader,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxApiDimensions2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxApiFloatCoords2D {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxApiResourceDescription {
    pub ty: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxApiResource {
    pub resource: *mut c_void,
    pub description: FfxApiResourceDescription,
    pub state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxCreateBackendDX12Desc {
    pub header: FfxApiHeader,
    pub device: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxCreateContextDescUpscale {
    pub header: FfxApiHeader,
    pub flags: u32,
    pub max_render_size: FfxApiDimensions2D,
    pub max_upscale_size: FfxApiDimensions2D,
    pub fp_message: Option<unsafe extern "C" fn(u32, *const u16)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxCreateContextDescUpscaleVersion {
    pub header: FfxApiHeader,
    pub version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxOverrideVersion {
    pub header: FfxApiHeader,
    pub version_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxQueryDescGetVersions {
    pub header: FfxApiHeader,
    pub create_desc_type: u64,
    pub device: *mut c_void,
    pub output_count: *mut u64,
    pub version_ids: *mut u64,
    pub version_names: *mut *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxQueryGetProviderVersion {
    pub header: FfxApiHeader,
    pub version_id: u64,
    pub version_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxQueryDescUpscaleGetGPUMemoryUsageV2 {
    pub header: FfxApiHeader,
    pub device: *mut c_void,
    pub max_render_size: FfxApiDimensions2D,
    pub max_upscale_size: FfxApiDimensions2D,
    pub flags: u32,
    pub gpu_memory_usage_upscaler: *mut c_void,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxConfigureDescGlobalDebug {
    pub header: FfxApiHeader,
    pub effect_id: u64,
    pub fp_message: Option<unsafe extern "C" fn(u32, *const u16)>,
    pub debug_level: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxDispatchDescUpscale {
    pub header: FfxApiHeader,
    pub command_list: *mut c_void,
    pub color: FfxApiResource,
    pub depth: FfxApiResource,
    pub motion_vectors: FfxApiResource,
    pub exposure: FfxApiResource,
    pub reactive: FfxApiResource,
    pub transparency_and_composition: FfxApiResource,
    pub output: FfxApiResource,
    pub jitter_offset: FfxApiFloatCoords2D,
    pub motion_vector_scale: FfxApiFloatCoords2D,
    pub render_size: FfxApiDimensions2D,
    pub upscale_size: FfxApiDimensions2D,
    pub enable_sharpening: bool,
    pub sharpness: f32,
    pub frame_time_delta: f32,
    pub pre_exposure: f32,
    pub reset: bool,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov_angle_vertical: f32,
    pub view_space_to_meters_factor: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfxDispatchDescUpscaleGenerateReactiveMask {
    pub header: FfxApiHeader,
    pub command_list: *mut c_void,
    pub color_opaque_only: FfxApiResource,
    pub color_pre_upscale: FfxApiResource,
    pub out_reactive: FfxApiResource,
    pub render_size: FfxApiDimensions2D,
    pub scale: f32,
    pub cutoff_threshold: f32,
    pub binary_value: f32,
    pub flags: u32,
}

type PfnFfxCreateContext = unsafe extern "C" fn(*mut *mut c_void, *mut FfxApiHeader, *const c_void) -> u32;
type PfnFfxDestroyContext = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
type PfnFfxConfigure = unsafe extern "C" fn(*mut *mut c_void, *const FfxApiHeader) -> u32;
type PfnFfxQuery = unsafe extern "C" fn(*mut *mut c_void, *mut FfxApiHeader) -> u32;
type PfnFfxDispatch = unsafe extern "C" fn(*mut *mut c_void, *const FfxApiHeader) -> u32;

// --- Shipped loader passthrough slots & counters ------------------------------------------------

static REAL_CREATE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY: AtomicUsize = AtomicUsize::new(0);
static REAL_CONFIGURE: AtomicUsize = AtomicUsize::new(0);
static REAL_QUERY: AtomicUsize = AtomicUsize::new(0);
static REAL_DISPATCH: AtomicUsize = AtomicUsize::new(0);

static CALLS_CREATE: host::Counter = host::Counter::new("gfx fsr: ffxCreateContext calls");
static CALLS_DESTROY: host::Counter = host::Counter::new("gfx fsr: ffxDestroyContext calls");
static CALLS_CONFIGURE: host::Counter = host::Counter::new("gfx fsr: ffxConfigure calls");
static CALLS_QUERY: host::Counter = host::Counter::new("gfx fsr: ffxQuery calls");
static CALLS_DISPATCH: host::Counter = host::Counter::new("gfx fsr: ffxDispatch calls");
static PC_DISPATCH_UPSCALE: host::Counter = host::Counter::new("gfx fsr: PC FSR upscale dispatches bridged");
static PC_DISPATCH_REACTIVE: host::Counter = host::Counter::new("gfx fsr: PC FSR reactive-mask dispatches bridged");
static STAGING_CREATED: host::Counter = host::Counter::new("gfx fsr: legacy staging textures created for Enhanced-Barrier bridge");

/// Register wrappers for the five FidelityFX loader exports before `host` binds the title.
pub fn wrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        host::wrap_game_export(SHIPPED_DLL, "ffxCreateContext", wrap_create_context as *const () as usize, &REAL_CREATE);
        host::wrap_game_export(SHIPPED_DLL, "ffxDestroyContext", wrap_destroy_context as *const () as usize, &REAL_DESTROY);
        host::wrap_game_export(SHIPPED_DLL, "ffxConfigure", wrap_configure as *const () as usize, &REAL_CONFIGURE);
        host::wrap_game_export(SHIPPED_DLL, "ffxQuery", wrap_query as *const () as usize, &REAL_QUERY);
        host::wrap_game_export(SHIPPED_DLL, "ffxDispatch", wrap_dispatch as *const () as usize, &REAL_DISPATCH);
    });
}

// --- Lazy PC FidelityFX DLL loader --------------------------------------------------------------

struct PcFfx {
    _module: HMODULE,
    create_context: PfnFfxCreateContext,
    destroy_context: PfnFfxDestroyContext,
    configure: PfnFfxConfigure,
    query: PfnFfxQuery,
    dispatch: PfnFfxDispatch,
}
unsafe impl Send for PcFfx {}
unsafe impl Sync for PcFfx {}

static PC_FFX: OnceLock<Option<PcFfx>> = OnceLock::new();

fn pc_ffx_path() -> Option<PathBuf> {
    let v = std::env::var_os("VICTORY_FSR_DLL")?;
    let p = PathBuf::from(v);
    (!p.as_os_str().is_empty()).then_some(p)
}

fn pc_ffx() -> Option<&'static PcFfx> {
    PC_FFX
        .get_or_init(|| {
            let path = pc_ffx_path()?;
            let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
            let module = unsafe {
                LoadLibraryExW(
                    PCWSTR(wide.as_ptr()),
                    None,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            };
            let module = match module {
                Ok(m) => m,
                Err(e) => {
                    host::log!("gfx fsr: failed to load VICTORY_FSR_DLL={}: {e}", path.display());
                    return None;
                }
            };
            let sym = |name: &[u8]| -> Option<*const c_void> {
                unsafe { GetProcAddress(module, PCSTR(name.as_ptr())) }.map(|f| f as *const c_void)
            };
            let (Some(c), Some(d), Some(cfg), Some(q), Some(disp)) = (
                sym(b"ffxCreateContext\0"),
                sym(b"ffxDestroyContext\0"),
                sym(b"ffxConfigure\0"),
                sym(b"ffxQuery\0"),
                sym(b"ffxDispatch\0"),
            ) else {
                host::log!("gfx fsr: VICTORY_FSR_DLL={} missing required ffx* exports", path.display());
                return None;
            };
            host::log!("gfx fsr: loaded PC FidelityFX loader {}", path.display());
            unsafe {
                Some(PcFfx {
                    _module: module,
                    create_context: std::mem::transmute::<*const c_void, PfnFfxCreateContext>(c),
                    destroy_context: std::mem::transmute::<*const c_void, PfnFfxDestroyContext>(d),
                    configure: std::mem::transmute::<*const c_void, PfnFfxConfigure>(cfg),
                    query: std::mem::transmute::<*const c_void, PfnFfxQuery>(q),
                    dispatch: std::mem::transmute::<*const c_void, PfnFfxDispatch>(disp),
                })
            }
        })
        .as_ref()
}

unsafe extern "C" fn ffx_log_message(ty: u32, msg: *const u16) {
    if msg.is_null() {
        return;
    }
    let mut len = 0usize;
    while len < 1024 && unsafe { *msg.add(len) } != 0 {
        len += 1;
    }
    let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(msg, len) });
    let kind = if ty == 0 { "ERROR" } else { "WARN" };
    host::log!("gfx fsr [{kind}]: {text}");
}

// --- Per-slot legacy staging texture cache ------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StagingKey {
    slot: u8,
    dim: i32,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: i32,
    uav: bool,
}

struct StagingTex {
    key: StagingKey,
    res: ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
}
unsafe impl Send for StagingTex {}

static STAGING: Mutex<Option<HashMap<u8, StagingTex>>> = Mutex::new(None);

fn clear_staging_for_device(dev_raw: usize) {
    static DEV: AtomicUsize = AtomicUsize::new(0);
    if DEV.swap(dev_raw, Ordering::AcqRel) != dev_raw {
        if let Ok(mut g) = STAGING.lock() {
            *g = None;
        }
    }
}

fn staging_format(fmt: DXGI_FORMAT, want_uav: bool) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_TYPELESS,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB if want_uav => DXGI_FORMAT_R8G8B8A8_TYPELESS,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB if want_uav => DXGI_FORMAT_B8G8R8A8_TYPELESS,
        other => other,
    }
}

fn acquire_staging(dev: &ID3D12Device, slot: u8, src: &ID3D12Resource, want_uav: bool) -> Option<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
    clear_staging_for_device(dev.as_raw() as usize);
    let sd = unsafe { src.GetDesc() };
    let fmt = staging_format(sd.Format, want_uav);
    let key = StagingKey {
        slot,
        dim: sd.Dimension.0,
        width: sd.Width,
        height: sd.Height,
        depth: sd.DepthOrArraySize,
        mips: sd.MipLevels,
        format: fmt.0,
        uav: want_uav,
    };
    let mut g = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(cur) = map.get(&slot) {
        if cur.key == key {
            return Some((cur.res.clone(), cur.state));
        }
    }
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: sd.Dimension,
        Alignment: 0,
        Width: sd.Width,
        Height: sd.Height,
        DepthOrArraySize: sd.DepthOrArraySize,
        MipLevels: sd.MipLevels,
        Format: fmt,
        SampleDesc: sd.SampleDesc,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: if want_uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
    };
    let mut created: Option<ID3D12Resource> = None;
    if let Err(e) = unsafe {
        dev.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut created,
        )
    } {
        host::log!("gfx fsr: staging slot {slot} ({}x{} fmt {} uav={want_uav}) failed: {e}", sd.Width, sd.Height, fmt.0);
        return None;
    }
    let res = created?;
    if let Ok(obj) = res.cast::<ID3D12Object>() {
        crate::name_object(&obj, &format!("fsr staging slot {slot}"));
    }
    STAGING_CREATED.hit();
    if let Some(old) = map.insert(slot, StagingTex { key, res: res.clone(), state: D3D12_RESOURCE_STATE_COMMON }) {
        crate::release_after_recorded(vec![old.res]);
    }
    Some((res, D3D12_RESOURCE_STATE_COMMON))
}

fn update_staging_state(slot: u8, state: D3D12_RESOURCE_STATES) {
    if let Ok(mut g) = STAGING.lock() {
        if let Some(cur) = g.as_mut().and_then(|m| m.get_mut(&slot)) {
            cur.state = state;
        }
    }
}

fn legacy_barrier(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    if before == after {
        return;
    }
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe { list.ResourceBarrier(std::slice::from_ref(&barrier)) };
    // Explicitly drop the `ID3D12Resource` clone held inside `ManuallyDrop`.
    unsafe {
        let mut t = ManuallyDrop::take(&mut barrier.Anonymous.Transition);
        ManuallyDrop::drop(&mut t.pResource);
    }
}

fn ffx_state_to_layout(state: u32) -> D3D12_BARRIER_LAYOUT {
    if state & FFX_API_RESOURCE_STATE_UNORDERED_ACCESS != 0 {
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
    } else if state & (FFX_API_RESOURCE_STATE_COMPUTE_READ | FFX_API_RESOURCE_STATE_PIXEL_READ) != 0 {
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
    } else if state & FFX_API_RESOURCE_STATE_COPY_SRC != 0 {
        D3D12_BARRIER_LAYOUT_COPY_SOURCE
    } else if state & FFX_API_RESOURCE_STATE_COPY_DEST != 0 {
        D3D12_BARRIER_LAYOUT_COPY_DEST
    } else if state & FFX_API_RESOURCE_STATE_RENDER_TARGET != 0 {
        D3D12_BARRIER_LAYOUT_RENDER_TARGET
    } else if state & FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT != 0 {
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ
    } else {
        D3D12_BARRIER_LAYOUT_COMMON
    }
}

fn enhanced_title_barrier(
    pc_list: *mut c_void,
    list7: &ID3D12GraphicsCommandList7,
    res: &ID3D12Resource,
    before: D3D12_BARRIER_LAYOUT,
    after: D3D12_BARRIER_LAYOUT,
) {
    let entries: Vec<([u64; 3], u32)> = if crate::layouts::on() {
        crate::layouts::note(
            pc_list,
            res.as_raw(),
            D3D12_BARRIER_LAYOUT_COMMON.0 as u32,
            [u32::MAX as u64, 0, 0],
            before.0 as u32,
            after.0 as u32,
        )
    } else {
        vec![([u32::MAX as u64, 0, 0], before.0 as u32)]
    };
    let mut barriers: Vec<D3D12_TEXTURE_BARRIER> = Vec::with_capacity(entries.len());
    let access_after = crate::layout_access(after.0 as u32).unwrap_or(D3D12_BARRIER_ACCESS_COMMON);
    for (sub, b) in entries {
        let access_before = if b == u32::MAX {
            D3D12_BARRIER_ACCESS_NO_ACCESS
        } else {
            crate::layout_access(b).unwrap_or(D3D12_BARRIER_ACCESS_COMMON)
        };
        barriers.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: access_before,
            AccessAfter: access_after,
            LayoutBefore: D3D12_BARRIER_LAYOUT(b as i32),
            LayoutAfter: after,
            pResource: ManuallyDrop::new(Some(res.clone())),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: sub[0] as u32,
                NumMipLevels: (sub[0] >> 32) as u32,
                FirstArraySlice: sub[1] as u32,
                NumArraySlices: (sub[1] >> 32) as u32,
                FirstPlane: sub[2] as u32,
                NumPlanes: (sub[2] >> 32) as u32,
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
    }
    if !barriers.is_empty() {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
        };
        unsafe { list7.Barrier(&[group]) };
        for mut b in barriers {
            unsafe { ManuallyDrop::drop(&mut b.pResource) };
        }
    }
}

fn unwrap_device_raw(game_dev: *mut c_void) -> *mut c_void {
    if !game_dev.is_null() && crate::kind_of(game_dev) == Some(crate::Kind::Device) {
        return crate::real_of(game_dev);
    }
    if !game_dev.is_null() {
        return game_dev;
    }
    crate::device().map_or(std::ptr::null_mut(), |d| d.as_raw())
}

// --- Bridge helper for inputs and outputs in ffxDispatch ----------------------------------------

struct BridgedOut {
    slot: u8,
    title_res: ID3D12Resource,
    title_layout: D3D12_BARRIER_LAYOUT,
    staging_res: ID3D12Resource,
}

fn bridge_input(
    dev: &ID3D12Device,
    game_list: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    slot: u8,
    res: &mut FfxApiResource,
) {
    if res.resource.is_null() {
        return;
    }
    let Some(title_res) = crate::real_resource(res.resource) else {
        return;
    };
    let Some((staging_res, st_state)) = acquire_staging(dev, slot, &title_res, false) else {
        return;
    };
    let title_layout = crate::layouts::own_at(game_list, title_res.as_raw())
        .map(|l| D3D12_BARRIER_LAYOUT(l as i32))
        .unwrap_or_else(|| ffx_state_to_layout(res.state));

    enhanced_title_barrier(list.as_raw(), list7, &title_res, title_layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    legacy_barrier(list, &staging_res, st_state, D3D12_RESOURCE_STATE_COPY_DEST);
    unsafe { list.CopyResource(&staging_res, &title_res) };
    legacy_barrier(list, &staging_res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    enhanced_title_barrier(list.as_raw(), list7, &title_res, D3D12_BARRIER_LAYOUT_COPY_SOURCE, title_layout);
    update_staging_state(slot, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    res.resource = staging_res.as_raw();
    res.state = FFX_API_RESOURCE_STATE_COMPUTE_READ;
}

fn prepare_output(
    dev: &ID3D12Device,
    game_list: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    slot: u8,
    res: &mut FfxApiResource,
) -> Option<BridgedOut> {
    if res.resource.is_null() {
        return None;
    }
    let title_res = crate::real_resource(res.resource)?;
    let (staging_res, st_state) = acquire_staging(dev, slot, &title_res, true)?;
    let title_layout = crate::layouts::own_at(game_list, title_res.as_raw())
        .map(|l| D3D12_BARRIER_LAYOUT(l as i32))
        .unwrap_or_else(|| ffx_state_to_layout(res.state));

    legacy_barrier(list, &staging_res, st_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    update_staging_state(slot, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    res.resource = staging_res.as_raw();
    res.state = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS;
    Some(BridgedOut { slot, title_res, title_layout, staging_res })
}

fn finish_output(list: &ID3D12GraphicsCommandList, list7: &ID3D12GraphicsCommandList7, out: BridgedOut) {
    legacy_barrier(list, &out.staging_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    enhanced_title_barrier(list.as_raw(), list7, &out.title_res, out.title_layout, D3D12_BARRIER_LAYOUT_COPY_DEST);
    unsafe { list.CopyResource(&out.title_res, &out.staging_res) };
    enhanced_title_barrier(list.as_raw(), list7, &out.title_res, D3D12_BARRIER_LAYOUT_COPY_DEST, out.title_layout);
    update_staging_state(out.slot, D3D12_RESOURCE_STATE_COPY_SOURCE);
}

// --- The 5 wrapped FFX API entry points ---------------------------------------------------------

unsafe extern "C" fn wrap_create_context(
    context: *mut *mut c_void,
    desc: *mut FfxApiHeader,
    mem_cb: *const c_void,
) -> u32 {
    let n = CALLS_CREATE.hit();
    let Some(pc) = pc_ffx() else {
        let f: PfnFfxCreateContext = unsafe { std::mem::transmute(REAL_CREATE.load(Ordering::Acquire)) };
        return unsafe { f(context, desc, mem_cb) };
    };
    if desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    // Copy and rewrite the descriptor chain into local storage so console backend IDs,
    // wrapped device pointers, and console allocation callbacks are cleanly translated.
    let mut upscale_node: Option<FfxCreateContextDescUpscale> = None;
    let mut backend_node: Option<FfxCreateBackendDX12Desc> = None;
    let mut override_node: Option<FfxOverrideVersion> = None;
    let mut version_node: Option<FfxCreateContextDescUpscaleVersion> = None;
    let mut seen_types: Vec<u64> = Vec::new();

    let mut cur = desc;
    let mut depth = 0usize;
    while !cur.is_null() && depth < 32 {
        let ty = unsafe { (*cur).ty };
        seen_types.push(ty);
        let sub = ty & !FFX_API_BACKEND_MASK;
        if ty == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE {
            let mut u = unsafe { *(cur as *const FfxCreateContextDescUpscale) };
            u.header.p_next = std::ptr::null_mut();
            if u.fp_message.is_none() && crate::debug_layer_on() {
                u.fp_message = Some(ffx_log_message);
            }
            if n <= 8 {
                host::log!(
                    "gfx fsr: create upscale context maxRender={}x{} maxUpscale={}x{} flags={:#x}",
                    u.max_render_size.width,
                    u.max_render_size.height,
                    u.max_upscale_size.width,
                    u.max_upscale_size.height,
                    u.flags
                );
            }
            upscale_node = Some(u);
        } else if sub == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 {
            let src = unsafe { &*(cur as *const FfxCreateBackendDX12Desc) };
            backend_node = Some(FfxCreateBackendDX12Desc {
                header: FfxApiHeader { ty: FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12, p_next: std::ptr::null_mut() },
                device: unwrap_device_raw(src.device),
            });
        } else if sub == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS {
            if n <= 8 {
                host::log!("gfx fsr: omitting console allocation callbacks descriptor ({ty:#x}) on PC DX12 backend");
            }
        } else if ty == FFX_API_DESC_TYPE_OVERRIDE_VERSION {
            let mut o = unsafe { *(cur as *const FfxOverrideVersion) };
            o.header.p_next = std::ptr::null_mut();
            override_node = Some(o);
        } else if ty == FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION {
            let mut v = unsafe { *(cur as *const FfxCreateContextDescUpscaleVersion) };
            v.header.p_next = std::ptr::null_mut();
            version_node = Some(v);
        } else if n <= 8 {
            host::log!("gfx fsr: skipping unrecognized create descriptor type {ty:#x}");
        }
        cur = unsafe { (*cur).p_next };
        depth += 1;
    }

    if backend_node.is_none() {
        let dev_raw = unwrap_device_raw(std::ptr::null_mut());
        if !dev_raw.is_null() {
            backend_node = Some(FfxCreateBackendDX12Desc {
                header: FfxApiHeader { ty: FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12, p_next: std::ptr::null_mut() },
                device: dev_raw,
            });
        }
    }

    if n <= 8 {
        host::log!("gfx fsr: ffxCreateContext #{n} chain types={seen_types:#x?}");
    }

    let call_chain = |u: &mut Option<FfxCreateContextDescUpscale>,
                      b: &mut Option<FfxCreateBackendDX12Desc>,
                      o: &mut Option<FfxOverrideVersion>,
                      v: &mut Option<FfxCreateContextDescUpscaleVersion>|
     -> u32 {
        let mut ptrs: Vec<*mut FfxApiHeader> = Vec::with_capacity(4);
        if let Some(n) = u.as_mut() {
            ptrs.push(&mut n.header as *mut FfxApiHeader);
        }
        if let Some(n) = b.as_mut() {
            ptrs.push(&mut n.header as *mut FfxApiHeader);
        }
        if let Some(n) = o.as_mut() {
            ptrs.push(&mut n.header as *mut FfxApiHeader);
        }
        if let Some(n) = v.as_mut() {
            ptrs.push(&mut n.header as *mut FfxApiHeader);
        }
        if ptrs.is_empty() {
            return FFX_API_RETURN_ERROR_PARAMETER;
        }
        for i in 0..ptrs.len() {
            unsafe {
                (*ptrs[i]).p_next = if i + 1 < ptrs.len() { ptrs[i + 1] } else { std::ptr::null_mut() };
            }
        }
        unsafe { (pc.create_context)(context, ptrs[0], std::ptr::null()) }
    };

    let mut rc = call_chain(&mut upscale_node, &mut backend_node, &mut override_node, &mut version_node);
    // If an application-passed override version ID wasn't found by the PC upscaler DLL, retry
    // without the override so the loader picks the highest compatible version (FSR 4.x on RDNA 4).
    if rc == FFX_API_RETURN_NO_PROVIDER && override_node.is_some() {
        host::log!("gfx fsr: override version returned NO_PROVIDER; retrying with PC loader default (FSR 4.x)");
        override_node = None;
        rc = call_chain(&mut upscale_node, &mut backend_node, &mut override_node, &mut version_node);
    }

    if rc == FFX_API_RETURN_OK && !context.is_null() {
        let mut pv = FfxQueryGetProviderVersion {
            header: FfxApiHeader { ty: FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION, p_next: std::ptr::null_mut() },
            version_id: 0,
            version_name: std::ptr::null(),
        };
        let qrc = unsafe { (pc.query)(context, &mut pv.header) };
        let name = if qrc == FFX_API_RETURN_OK && !pv.version_name.is_null() {
            unsafe { CStr::from_ptr(pv.version_name) }.to_string_lossy().into_owned()
        } else {
            "<unknown>".to_string()
        };
        host::log!("gfx fsr: context created OK -> active PC provider version={name} (id={:#x})", pv.version_id);
    } else {
        host::log!("gfx fsr: PC ffxCreateContext returned error code {rc}");
    }
    rc
}

unsafe extern "C" fn wrap_destroy_context(context: *mut *mut c_void, mem_cb: *const c_void) -> u32 {
    CALLS_DESTROY.hit();
    let Some(pc) = pc_ffx() else {
        let f: PfnFfxDestroyContext = unsafe { std::mem::transmute(REAL_DESTROY.load(Ordering::Acquire)) };
        return unsafe { f(context, mem_cb) };
    };
    unsafe { (pc.destroy_context)(context, std::ptr::null()) }
}

unsafe extern "C" fn wrap_configure(context: *mut *mut c_void, desc: *const FfxApiHeader) -> u32 {
    let n = CALLS_CONFIGURE.hit();
    let Some(pc) = pc_ffx() else {
        let f: PfnFfxConfigure = unsafe { std::mem::transmute(REAL_CONFIGURE.load(Ordering::Acquire)) };
        return unsafe { f(context, desc) };
    };
    if n <= 8 && !desc.is_null() {
        host::log!("gfx fsr: ffxConfigure #{n} type={:#x}", unsafe { (*desc).ty });
    }
    unsafe { (pc.configure)(context, desc) }
}

unsafe extern "C" fn wrap_query(context: *mut *mut c_void, desc: *mut FfxApiHeader) -> u32 {
    let n = CALLS_QUERY.hit();
    let Some(pc) = pc_ffx() else {
        let f: PfnFfxQuery = unsafe { std::mem::transmute(REAL_QUERY.load(Ordering::Acquire)) };
        return unsafe { f(context, desc) };
    };
    if desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }

    // Temporarily unwrap any wrapped device pointers in the query chain, then restore them.
    let mut saved_devs: Vec<(*mut *mut c_void, *mut c_void)> = Vec::new();
    let mut cur = desc;
    let mut depth = 0usize;
    while !cur.is_null() && depth < 32 {
        let ty = unsafe { (*cur).ty };
        if ty == FFX_API_QUERY_DESC_TYPE_GET_VERSIONS {
            let q = unsafe { &mut *(cur as *mut FfxQueryDescGetVersions) };
            saved_devs.push((&mut q.device as *mut *mut c_void, q.device));
            q.device = unwrap_device_raw(q.device);
        } else if ty == FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2 {
            let q = unsafe { &mut *(cur as *mut FfxQueryDescUpscaleGetGPUMemoryUsageV2) };
            saved_devs.push((&mut q.device as *mut *mut c_void, q.device));
            q.device = unwrap_device_raw(q.device);
        }
        cur = unsafe { (*cur).p_next };
        depth += 1;
    }

    let rc = unsafe { (pc.query)(context, desc) };

    for (slot, orig) in saved_devs {
        unsafe { *slot = orig };
    }

    if n <= 16 {
        let ty = unsafe { (*desc).ty };
        if ty == FFX_API_QUERY_DESC_TYPE_GET_VERSIONS && rc == FFX_API_RETURN_OK {
            let q = unsafe { &*(desc as *const FfxQueryDescGetVersions) };
            let count = if !q.output_count.is_null() { unsafe { *q.output_count } } else { 0 };
            let mut names = Vec::new();
            if !q.version_names.is_null() {
                for i in 0..(count as usize).min(16) {
                    let p = unsafe { *q.version_names.add(i) };
                    if !p.is_null() {
                        names.push(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned());
                    }
                }
            }
            host::log!("gfx fsr: ffxQuery(GET_VERSIONS, effect={:#x}) -> count={count} names={names:?}", q.create_desc_type);
        } else {
            host::log!("gfx fsr: ffxQuery #{n} type={ty:#x} -> rc={rc}");
        }
    }
    rc
}

unsafe extern "C" fn wrap_dispatch(context: *mut *mut c_void, desc: *const FfxApiHeader) -> u32 {
    let n = CALLS_DISPATCH.hit();
    let Some(pc) = pc_ffx() else {
        let f: PfnFfxDispatch = unsafe { std::mem::transmute(REAL_DISPATCH.load(Ordering::Acquire)) };
        return unsafe { f(context, desc) };
    };
    if desc.is_null() {
        return FFX_API_RETURN_ERROR_PARAMETER;
    }
    let Some(dev) = crate::device() else {
        return FFX_API_RETURN_ERROR;
    };

    let ty = unsafe { (*desc).ty };
    if ty == FFX_API_DISPATCH_DESC_TYPE_UPSCALE {
        let mut d = unsafe { *(desc as *const FfxDispatchDescUpscale) };
        let game_list = d.command_list;
        let Some(real_list) = crate::real_list(game_list) else {
            host::log!("gfx fsr: ffxDispatch(UPSCALE) with non-gfx command list {game_list:p}");
            return FFX_API_RETURN_ERROR_PARAMETER;
        };
        let Ok(list7) = real_list.cast::<ID3D12GraphicsCommandList7>() else {
            return FFX_API_RETURN_ERROR;
        };
        crate::holding(game_list);

        if n <= 4 {
            host::log!(
                "gfx fsr: dispatch UPSCALE #{n} render={}x{} upscale={}x{} jitter=({:.3},{:.3}) mvScale=({:.1},{:.1}) dt={:.2} reset={} flags={:#x}",
                d.render_size.width,
                d.render_size.height,
                d.upscale_size.width,
                d.upscale_size.height,
                d.jitter_offset.x,
                d.jitter_offset.y,
                d.motion_vector_scale.x,
                d.motion_vector_scale.y,
                d.frame_time_delta,
                d.reset,
                d.flags,
            );
        }

        bridge_input(&dev, game_list, &real_list, &list7, 0, &mut d.color);
        bridge_input(&dev, game_list, &real_list, &list7, 1, &mut d.depth);
        bridge_input(&dev, game_list, &real_list, &list7, 2, &mut d.motion_vectors);
        bridge_input(&dev, game_list, &real_list, &list7, 3, &mut d.exposure);
        bridge_input(&dev, game_list, &real_list, &list7, 4, &mut d.reactive);
        bridge_input(&dev, game_list, &real_list, &list7, 5, &mut d.transparency_and_composition);
        let bridged_out = prepare_output(&dev, game_list, &real_list, 6, &mut d.output);

        d.command_list = real_list.as_raw();
        let rc = unsafe { (pc.dispatch)(context, &d.header) };
        PC_DISPATCH_UPSCALE.hit();

        if let Some(out) = bridged_out {
            finish_output(&real_list, &list7, out);
        }
        // FSR 4 binds its own shader-visible descriptor heap, root signature, and compute PSO.
        crate::set_heaps(game_list);
        crate::restore_compute(game_list);
        if rc != FFX_API_RETURN_OK && n <= 16 {
            host::log!("gfx fsr: PC ffxDispatch(UPSCALE) returned {rc}");
        }
        return rc;
    }

    if ty == FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK {
        let mut d = unsafe { *(desc as *const FfxDispatchDescUpscaleGenerateReactiveMask) };
        let game_list = d.command_list;
        let Some(real_list) = crate::real_list(game_list) else {
            return FFX_API_RETURN_ERROR_PARAMETER;
        };
        let Ok(list7) = real_list.cast::<ID3D12GraphicsCommandList7>() else {
            return FFX_API_RETURN_ERROR;
        };
        crate::holding(game_list);

        bridge_input(&dev, game_list, &real_list, &list7, 7, &mut d.color_opaque_only);
        bridge_input(&dev, game_list, &real_list, &list7, 8, &mut d.color_pre_upscale);
        let bridged_out = prepare_output(&dev, game_list, &real_list, 9, &mut d.out_reactive);

        d.command_list = real_list.as_raw();
        let rc = unsafe { (pc.dispatch)(context, &d.header) };
        PC_DISPATCH_REACTIVE.hit();

        if let Some(out) = bridged_out {
            finish_output(&real_list, &list7, out);
        }
        crate::set_heaps(game_list);
        crate::restore_compute(game_list);
        return rc;
    }

    if n <= 8 {
        host::log!("gfx fsr: forwarding unhandled ffxDispatch type {ty:#x}");
    }
    unsafe { (pc.dispatch)(context, desc) }
}

// --- ABI layout verification tests --------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn ffx_abi_layouts_match_sdk() {
        // Sizes and field offsets verified against public MIT AMD FidelityFX SDK 2.x headers
        // (ffx_api.h, ffx_api_types.h, ffx_api_dx12.h, ffx_upscale.h) for x86_64 MSVC C ABI.
        assert_eq!(size_of::<FfxApiHeader>(), 16);
        assert_eq!(offset_of!(FfxApiHeader, ty), 0);
        assert_eq!(offset_of!(FfxApiHeader, p_next), 8);

        assert_eq!(size_of::<FfxApiResourceDescription>(), 32);
        assert_eq!(size_of::<FfxApiResource>(), 48);
        assert_eq!(offset_of!(FfxApiResource, resource), 0);
        assert_eq!(offset_of!(FfxApiResource, description), 8);
        assert_eq!(offset_of!(FfxApiResource, state), 40);

        assert_eq!(size_of::<FfxCreateBackendDX12Desc>(), 24);
        assert_eq!(offset_of!(FfxCreateBackendDX12Desc, device), 16);

        assert_eq!(size_of::<FfxCreateContextDescUpscale>(), 48);
        assert_eq!(offset_of!(FfxCreateContextDescUpscale, flags), 16);
        assert_eq!(offset_of!(FfxCreateContextDescUpscale, max_render_size), 20);
        assert_eq!(offset_of!(FfxCreateContextDescUpscale, max_upscale_size), 28);
        assert_eq!(offset_of!(FfxCreateContextDescUpscale, fp_message), 40);

        assert_eq!(size_of::<FfxQueryDescGetVersions>(), 56);
        assert_eq!(offset_of!(FfxQueryDescGetVersions, create_desc_type), 16);
        assert_eq!(offset_of!(FfxQueryDescGetVersions, device), 24);
        assert_eq!(offset_of!(FfxQueryDescGetVersions, output_count), 32);
        assert_eq!(offset_of!(FfxQueryDescGetVersions, version_ids), 40);
        assert_eq!(offset_of!(FfxQueryDescGetVersions, version_names), 48);

        assert_eq!(size_of::<FfxQueryGetProviderVersion>(), 32);
        assert_eq!(offset_of!(FfxQueryGetProviderVersion, version_id), 16);
        assert_eq!(offset_of!(FfxQueryGetProviderVersion, version_name), 24);

        assert_eq!(size_of::<FfxQueryDescUpscaleGetGPUMemoryUsageV2>(), 56);
        assert_eq!(offset_of!(FfxQueryDescUpscaleGetGPUMemoryUsageV2, device), 16);
        assert_eq!(offset_of!(FfxQueryDescUpscaleGetGPUMemoryUsageV2, max_render_size), 24);
        assert_eq!(offset_of!(FfxQueryDescUpscaleGetGPUMemoryUsageV2, max_upscale_size), 32);
        assert_eq!(offset_of!(FfxQueryDescUpscaleGetGPUMemoryUsageV2, flags), 40);
        assert_eq!(offset_of!(FfxQueryDescUpscaleGetGPUMemoryUsageV2, gpu_memory_usage_upscaler), 48);

        assert_eq!(size_of::<FfxDispatchDescUpscale>(), 432);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, command_list), 16);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, color), 24);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, depth), 72);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, motion_vectors), 120);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, exposure), 168);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, reactive), 216);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, transparency_and_composition), 264);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, output), 312);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, jitter_offset), 360);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, motion_vector_scale), 368);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, render_size), 376);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, upscale_size), 384);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, enable_sharpening), 392);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, sharpness), 396);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, frame_time_delta), 400);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, pre_exposure), 404);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, reset), 408);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, camera_near), 412);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, camera_far), 416);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, camera_fov_angle_vertical), 420);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, view_space_to_meters_factor), 424);
        assert_eq!(offset_of!(FfxDispatchDescUpscale, flags), 428);

        assert_eq!(size_of::<FfxDispatchDescUpscaleGenerateReactiveMask>(), 192);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, command_list), 16);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, color_opaque_only), 24);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, color_pre_upscale), 72);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, out_reactive), 120);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, render_size), 168);
        assert_eq!(offset_of!(FfxDispatchDescUpscaleGenerateReactiveMask, flags), 188);
    }

    #[test]
    fn ffx_state_and_staging_format_mappings() {
        assert_eq!(ffx_state_to_layout(FFX_API_RESOURCE_STATE_UNORDERED_ACCESS), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(ffx_state_to_layout(FFX_API_RESOURCE_STATE_COMPUTE_READ), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        assert_eq!(ffx_state_to_layout(FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT), D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ);
        assert_eq!(staging_format(DXGI_FORMAT_D32_FLOAT, false), DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(staging_format(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, false), DXGI_FORMAT_R32G8X24_TYPELESS);
        assert_eq!(staging_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, true), DXGI_FORMAT_R8G8B8A8_TYPELESS);
        assert_eq!(staging_format(DXGI_FORMAT_R16G16B16A16_FLOAT, true), DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
}
