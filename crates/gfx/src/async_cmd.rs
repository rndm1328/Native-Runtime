//! DirectX 12 Agility SDK 1.621.0+ Async Commands (`ID3D12GraphicsCommandList12`,
//! `D3D12_FEATURE_ASYNC_COMMANDS = 63`).
//!
//! Provides verified COM bindings for `ID3D12GraphicsCommandList12` (inheriting from
//! `ID3D12GraphicsCommandList11` -> `ID3D12GraphicsCommandList10`) and safe batched copy
//! wrappers (`copy_resources`, `copy_texture_regions`, `copy_buffer_regions`) with automatic
//! fallback to sequential `ID3D12GraphicsCommandList` copies when:
//! - `VICTORY_ASYNC_COPY=0` is set,
//! - the active device does not report `D3D12_ASYNC_COMMANDS_IMPL_NATIVE` (`2`),
//! - `QueryInterface` for `ID3D12GraphicsCommandList12` fails,
//! - the batch contains `<= 1` item, or
//! - destination-resource uniqueness constraints are not met.
//!
//! All GUIDs, vtable slot indices, and `#[repr(C)]` struct definitions match the public
//! DirectX 12 Agility SDK `1.621.0` `d3d12.h` / `d3d12.idl` headers.

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::OnceLock;

use windows::core::{IUnknown_Vtbl, Interface, GUID};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::card::{D3D12FeatureDataAsyncCommands, D3D12_FEATURE_ASYNC_COMMANDS};

// --- Verified Agility SDK 1.621.0 constants & IIDs (`d3d12.h`) ----------------------------------

/// `D3D12_ASYNC_COMMANDS_IMPL` enum values (`d3d12.h`).
pub const D3D12_ASYNC_COMMANDS_IMPL_NOT_SUPPORTED: u32 = 0;
pub const D3D12_ASYNC_COMMANDS_IMPL_FALLBACK: u32 = 1;
pub const D3D12_ASYNC_COMMANDS_IMPL_NATIVE: u32 = 2;

/// `IID_ID3D12GraphicsCommandList11` (`823aee5b-c932-4b15-b4c4-4a28e7c34dea`, `d3d12.h`).
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST11: GUID =
    GUID::from_values(0x823aee5b, 0xc932, 0x4b15, [0xb4, 0xc4, 0x4a, 0x28, 0xe7, 0xc3, 0x4d, 0xea]);

/// `IID_ID3D12GraphicsCommandList12` (`9524ea5e-c1b0-4fe5-a203-a75abc5d8e3a`, `d3d12.h`).
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST12: GUID =
    GUID::from_values(0x9524ea5e, 0xc1b0, 0x4fe5, [0xa2, 0x03, 0xa7, 0x5a, 0xbc, 0x5d, 0x8e, 0x3a]);

// --- Verified Agility SDK 1.621.0 ABI structs (`d3d12.h`) ---------------------------------------

/// `D3D12_CLEAR_DATA` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub union D3D12_CLEAR_DATA {
    pub Floats: [f32; 4],
    pub Uints: [u32; 4],
    pub Sints: [i32; 4],
    pub Bytes: [u8; 16],
}

impl Default for D3D12_CLEAR_DATA {
    fn default() -> Self {
        Self { Bytes: [0; 16] }
    }
}

/// `D3D12_TEXTURE_COPY_DESC_TYPE` (`d3d12.h`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[allow(non_camel_case_types)]
pub struct D3D12_TEXTURE_COPY_DESC_TYPE(pub i32);

pub const D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE: D3D12_TEXTURE_COPY_DESC_TYPE =
    D3D12_TEXTURE_COPY_DESC_TYPE(0);
pub const D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE: D3D12_TEXTURE_COPY_DESC_TYPE =
    D3D12_TEXTURE_COPY_DESC_TYPE(1);
pub const D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER: D3D12_TEXTURE_COPY_DESC_TYPE =
    D3D12_TEXTURE_COPY_DESC_TYPE(2);

/// `D3D12_TEXTURE_COPY_REGION` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(non_snake_case)]
pub struct D3D12_TEXTURE_COPY_REGION {
    pub DestX: u32,
    pub DestY: u32,
    pub DestZ: u32,
    pub pSourceBox: *const D3D12_BOX,
}

impl Default for D3D12_TEXTURE_COPY_REGION {
    fn default() -> Self {
        Self::WHOLE_AT_ORIGIN
    }
}

impl D3D12_TEXTURE_COPY_REGION {
    /// Whole subresource copied to `(0, 0, 0)` with `pSourceBox == null`.
    pub const WHOLE_AT_ORIGIN: Self = Self {
        DestX: 0,
        DestY: 0,
        DestZ: 0,
        pSourceBox: std::ptr::null(),
    };
}

/// `D3D12_TEXTURE_TEXTURE_COPY_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(non_snake_case)]
pub struct D3D12_TEXTURE_TEXTURE_COPY_DESC {
    pub pDest: *mut c_void,
    pub DestSubresourceIndex: u32,
    pub pSource: *mut c_void,
    pub SourceSubresourceIndex: u32,
}

/// `D3D12_BUFFER_TEXTURE_COPY_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[allow(non_snake_case)]
pub struct D3D12_BUFFER_TEXTURE_COPY_DESC {
    pub pBuffer: *mut c_void,
    pub pTexture: *mut c_void,
    pub SubresourceIndex: u32,
    pub PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

/// Anonymous union inside `D3D12_TEXTURE_COPY_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub union D3D12_TEXTURE_COPY_DESC_0 {
    pub TextureTextureCopy: D3D12_TEXTURE_TEXTURE_COPY_DESC,
    pub BufferTextureCopy: D3D12_BUFFER_TEXTURE_COPY_DESC,
}

/// `D3D12_TEXTURE_COPY_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub struct D3D12_TEXTURE_COPY_DESC {
    pub Type: D3D12_TEXTURE_COPY_DESC_TYPE,
    pub NumRegions: u32,
    pub pCopyRegions: *const D3D12_TEXTURE_COPY_REGION,
    pub Anonymous: D3D12_TEXTURE_COPY_DESC_0,
}

/// Static `'static` whole-subresource region (`DestX=0, DestY=0, DestZ=0, pSourceBox=null`) so
/// whole-subresource `D3D12_TEXTURE_COPY_DESC` constructors never risk dangling stack temporaries.
struct SyncWholeRegion(D3D12_TEXTURE_COPY_REGION);
unsafe impl Sync for SyncWholeRegion {}

static WHOLE_REGION: SyncWholeRegion = SyncWholeRegion(D3D12_TEXTURE_COPY_REGION::WHOLE_AT_ORIGIN);

impl D3D12_TEXTURE_COPY_DESC {
    /// Whole-subresource texture-to-texture copy descriptor (uses `'static` origin region).
    #[inline]
    pub fn texture_to_texture_whole(
        dst: &ID3D12Resource,
        dst_subresource: u32,
        src: &ID3D12Resource,
        src_subresource: u32,
    ) -> Self {
        Self::texture_to_texture(dst, dst_subresource, src, src_subresource, std::slice::from_ref(&WHOLE_REGION.0))
    }

    /// Whole-subresource buffer-to-texture copy descriptor (uses `'static` origin region).
    #[inline]
    pub fn buffer_to_texture_whole(
        buffer: &ID3D12Resource,
        texture: &ID3D12Resource,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Self {
        Self::buffer_to_texture(buffer, texture, subresource, footprint, std::slice::from_ref(&WHOLE_REGION.0))
    }

    /// Whole-subresource texture-to-buffer copy descriptor (uses `'static` origin region).
    #[inline]
    pub fn texture_to_buffer_whole(
        buffer: &ID3D12Resource,
        texture: &ID3D12Resource,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Self {
        Self::texture_to_buffer(buffer, texture, subresource, footprint, std::slice::from_ref(&WHOLE_REGION.0))
    }

    /// Texture-to-texture subresource copy descriptor. Note: `regions` must outlive the
    /// `CopyTextureRegions` call (for whole-subresource copies prefer [`texture_to_texture_whole`]).
    #[inline]
    pub fn texture_to_texture(
        dst: &ID3D12Resource,
        dst_subresource: u32,
        src: &ID3D12Resource,
        src_subresource: u32,
        regions: &[D3D12_TEXTURE_COPY_REGION],
    ) -> Self {
        Self {
            Type: D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE,
            NumRegions: regions.len() as u32,
            pCopyRegions: if regions.is_empty() { std::ptr::null() } else { regions.as_ptr() },
            Anonymous: D3D12_TEXTURE_COPY_DESC_0 {
                TextureTextureCopy: D3D12_TEXTURE_TEXTURE_COPY_DESC {
                    pDest: dst.as_raw(),
                    DestSubresourceIndex: dst_subresource,
                    pSource: src.as_raw(),
                    SourceSubresourceIndex: src_subresource,
                },
            },
        }
    }

    /// Buffer-to-texture subresource copy descriptor (upload staging -> texture).
    #[inline]
    pub fn buffer_to_texture(
        buffer: &ID3D12Resource,
        texture: &ID3D12Resource,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        regions: &[D3D12_TEXTURE_COPY_REGION],
    ) -> Self {
        Self {
            Type: D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE,
            NumRegions: regions.len() as u32,
            pCopyRegions: if regions.is_empty() { std::ptr::null() } else { regions.as_ptr() },
            Anonymous: D3D12_TEXTURE_COPY_DESC_0 {
                BufferTextureCopy: D3D12_BUFFER_TEXTURE_COPY_DESC {
                    pBuffer: buffer.as_raw(),
                    pTexture: texture.as_raw(),
                    SubresourceIndex: subresource,
                    PlacedFootprint: footprint,
                },
            },
        }
    }

    /// Texture-to-buffer subresource copy descriptor (texture -> readback buffer).
    #[inline]
    pub fn texture_to_buffer(
        buffer: &ID3D12Resource,
        texture: &ID3D12Resource,
        subresource: u32,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        regions: &[D3D12_TEXTURE_COPY_REGION],
    ) -> Self {
        Self {
            Type: D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER,
            NumRegions: regions.len() as u32,
            pCopyRegions: if regions.is_empty() { std::ptr::null() } else { regions.as_ptr() },
            Anonymous: D3D12_TEXTURE_COPY_DESC_0 {
                BufferTextureCopy: D3D12_BUFFER_TEXTURE_COPY_DESC {
                    pBuffer: buffer.as_raw(),
                    pTexture: texture.as_raw(),
                    SubresourceIndex: subresource,
                    PlacedFootprint: footprint,
                },
            },
        }
    }

    /// Raw destination key `(resource_ptr, subresource_or_offset)` for duplicate-target checks.
    /// Returns `None` if either required resource pointer is null or the type is unrecognized.
    #[inline]
    pub fn dest_subresource_key(&self) -> Option<(*mut c_void, u64)> {
        unsafe {
            match self.Type {
                D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE => {
                    let tt = self.Anonymous.TextureTextureCopy;
                    if tt.pDest.is_null() || tt.pSource.is_null() {
                        return None;
                    }
                    Some((tt.pDest, tt.DestSubresourceIndex as u64))
                }
                D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE => {
                    let bt = self.Anonymous.BufferTextureCopy;
                    if bt.pBuffer.is_null() || bt.pTexture.is_null() {
                        return None;
                    }
                    Some((bt.pTexture, bt.SubresourceIndex as u64))
                }
                D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER => {
                    let bt = self.Anonymous.BufferTextureCopy;
                    if bt.pBuffer.is_null() || bt.pTexture.is_null() {
                        return None;
                    }
                    Some((bt.pBuffer, bt.PlacedFootprint.Offset))
                }
                _ => None,
            }
        }
    }
}

/// `D3D12_CLEAR_TEXTURE_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub struct D3D12_CLEAR_TEXTURE_DESC {
    pub pTexture: *mut c_void,
    pub SubresourceIndex: u32,
    pub ClearValue: D3D12_CLEAR_DATA,
    pub Format: DXGI_FORMAT,
    pub pRegion: *const D3D12_BOX,
}

/// `D3D12_FILL_BUFFER_DESC` (`d3d12.h`).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(non_snake_case)]
pub struct D3D12_FILL_BUFFER_DESC {
    pub pBuffer: *mut c_void,
    pub Offset: u64,
    pub FillValue: D3D12_CLEAR_DATA,
    pub Format: DXGI_FORMAT,
    pub RawPatternSizeInBytes: u32,
    pub RepeatCount: u32,
}

// --- Verified Agility SDK 1.621.0 COM vtables (`d3d12.h`) ---------------------------------------

/// `ID3D12GraphicsCommandList11Vtbl` (`d3d12.h`, 88 slots: 0..85 from `CommandList10` + 86..87).
#[repr(C)]
#[allow(non_snake_case)]
pub struct ID3D12GraphicsCommandList11_Vtbl {
    pub base__: ID3D12GraphicsCommandList10_Vtbl,
    /// Slot 86: `ID3D12GraphicsCommandList11::WaitBarrier`.
    pub WaitBarrier: unsafe extern "system" fn(
        this: *mut c_void,
        num_barrier_groups: u32,
        p_barrier_groups: *const D3D12_BARRIER_GROUP,
        num_fences: u32,
        pp_fences: *const *mut c_void,
        p_fence_values: *const u64,
    ),
    /// Slot 87: `ID3D12GraphicsCommandList11::SignalBarrier`.
    pub SignalBarrier: unsafe extern "system" fn(
        this: *mut c_void,
        num_barrier_groups: u32,
        p_barrier_groups: *const D3D12_BARRIER_GROUP,
        p_fence: *mut c_void,
        fence_value: u64,
    ),
}

/// `ID3D12GraphicsCommandList12Vtbl` (`d3d12.h`, 98 slots: 0..87 from `CommandList11` + 88..97).
#[repr(C)]
#[allow(non_snake_case)]
pub struct ID3D12GraphicsCommandList12_Vtbl {
    pub base__: ID3D12GraphicsCommandList11_Vtbl,
    /// Slot 88: `ID3D12GraphicsCommandList12::CopyBufferRegions`.
    pub CopyBufferRegions: unsafe extern "system" fn(
        this: *mut c_void,
        num_regions: u32,
        pp_dest_buffers: *const *mut c_void,
        p_dest_offsets: *const u64,
        pp_source_buffers: *const *mut c_void,
        p_source_offsets: *const u64,
        p_sizes: *const u64,
    ),
    /// Slot 89: `ID3D12GraphicsCommandList12::CopyTextureRegions`.
    pub CopyTextureRegions: unsafe extern "system" fn(
        this: *mut c_void,
        num_copy_descs: u32,
        p_copy_descs: *const D3D12_TEXTURE_COPY_DESC,
    ),
    /// Slot 90: `ID3D12GraphicsCommandList12::CopyResources`.
    pub CopyResources: unsafe extern "system" fn(
        this: *mut c_void,
        num_source_dest_pairs: u32,
        pp_dest_resources: *const *mut c_void,
        pp_source_resources: *const *mut c_void,
    ),
    /// Slot 91: `ID3D12GraphicsCommandList12::CopyTilesAsync`.
    pub CopyTilesAsync: unsafe extern "system" fn(
        this: *mut c_void,
        p_tiled_resource: *mut c_void,
        p_tile_region_start_coordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        p_tile_region_size: *const D3D12_TILE_REGION_SIZE,
        p_buffer: *mut c_void,
        buffer_offset: u64,
        flags: D3D12_TILE_COPY_FLAGS,
    ),
    /// Slot 92: `ID3D12GraphicsCommandList12::ResolveSubresourceRegionAsync`.
    pub ResolveSubresourceRegionAsync: unsafe extern "system" fn(
        this: *mut c_void,
        p_dest_resource: *mut c_void,
        dest_subresource: u32,
        dest_x: u32,
        dest_y: u32,
        p_source_resource: *mut c_void,
        source_subresource: u32,
        p_source_rect: *const RECT,
        format: DXGI_FORMAT,
        resolve_mode: D3D12_RESOLVE_MODE,
    ),
    /// Slot 93: `ID3D12GraphicsCommandList12::ResolveQueryDataAsync`.
    pub ResolveQueryDataAsync: unsafe extern "system" fn(
        this: *mut c_void,
        p_query_heap: *mut c_void,
        ty: D3D12_QUERY_TYPE,
        start_index: u32,
        num_queries: u32,
        p_dest_buffer: *mut c_void,
        dest_offset: u64,
    ),
    /// Slot 94: `ID3D12GraphicsCommandList12::ClearBoundDepthStencilView`.
    pub ClearBoundDepthStencilView: unsafe extern "system" fn(
        this: *mut c_void,
        clear_flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        num_regions: u32,
        p_regions: *const D3D12_BOX,
    ),
    /// Slot 95: `ID3D12GraphicsCommandList12::ClearBoundRenderTargetViews`.
    pub ClearBoundRenderTargetViews: unsafe extern "system" fn(
        this: *mut c_void,
        render_target_mask: u32,
        p_clear_values: *const D3D12_CLEAR_DATA,
        p_num_regions: *const u32,
        pp_regions: *const *const D3D12_BOX,
    ),
    /// Slot 96: `ID3D12GraphicsCommandList12::ClearTextureSubresources`.
    pub ClearTextureSubresources: unsafe extern "system" fn(
        this: *mut c_void,
        num_clear_descs: u32,
        p_clear_descs: *const D3D12_CLEAR_TEXTURE_DESC,
    ),
    /// Slot 97: `ID3D12GraphicsCommandList12::FillBuffers`.
    pub FillBuffers: unsafe extern "system" fn(
        this: *mut c_void,
        num_fill_descs: u32,
        p_fill_descs: *const D3D12_FILL_BUFFER_DESC,
    ),
}

// --- Runtime gating & diagnostic counters -------------------------------------------------------

static COPY_RESOURCES_BATCHES: host::Counter =
    host::Counter::new("gfx async_cmd: batched CopyResources calls (ID3D12GraphicsCommandList12)");
static COPY_RESOURCES_ITEMS: host::Counter =
    host::Counter::new("gfx async_cmd: total resource pairs coalesced into CopyResources");
static COPY_TEX_BATCHES: host::Counter =
    host::Counter::new("gfx async_cmd: batched CopyTextureRegions calls (ID3D12GraphicsCommandList12)");
static COPY_TEX_ITEMS: host::Counter =
    host::Counter::new("gfx async_cmd: total texture copy descs coalesced into CopyTextureRegions");
static COPY_BUF_BATCHES: host::Counter =
    host::Counter::new("gfx async_cmd: batched CopyBufferRegions calls (ID3D12GraphicsCommandList12)");
static COPY_BUF_ITEMS: host::Counter =
    host::Counter::new("gfx async_cmd: total buffer regions coalesced into CopyBufferRegions");
static FALLBACK_ITEMS: host::Counter =
    host::Counter::new("gfx async_cmd: copy items executed via sequential fallback");
static QI_FAILS: host::Counter =
    host::Counter::new("gfx async_cmd: QueryInterface(ID3D12GraphicsCommandList12) failures");

/// Cached `(device_raw_ptr, D3D12_ASYNC_COMMANDS_IMPL)` so per-frame checks are a single atomic load.
static CACHED_DEV: AtomicUsize = AtomicUsize::new(0);
static CACHED_IMPL: AtomicU32 = AtomicU32::new(D3D12_ASYNC_COMMANDS_IMPL_NOT_SUPPORTED);

/// Whether `VICTORY_ASYNC_COPY` is enabled (`!= "0"`, default ON).
#[inline]
pub fn env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ASYNC_COPY").as_deref() != Ok("0"))
}

/// Whether `ID3D12GraphicsCommandList12` batched copies are explicitly opted in on
/// `D3D12_COMMAND_LIST_TYPE_COPY` (SDMA) lists (`VICTORY_ASYNC_COPY_ON_COPY_QUEUE=1`, default OFF).
///
/// AMD Software: Agility SDK Retail Edition `26.20.12.04` (`32.0.32012.4004`) on RX 9070 XT
/// silently leaves mixed-mip/mixed-format `CopyTextureRegions` targets zeroed on `COPY` lists
/// with 0 D3D12 Debug Layer errors and can trigger BugCheck `0x00000119 (0x1)` (invalid fence ID).
/// `DIRECT` and `COMPUTE` lists (including FSR 4.1.2 `CopyResources`) are unaffected.
#[inline]
pub fn copy_queue_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ASYNC_COPY_ON_COPY_QUEUE").as_deref() == Ok("1"))
}

/// Queries `D3D12_FEATURE_ASYNC_COMMANDS` (`63`) on `dev` (cached per device pointer).
/// Returns `0` = not supported, `1` = fallback, `2` = native.
pub fn probe_device(dev: &ID3D12Device) -> u32 {
    let raw = dev.as_raw() as usize;
    if CACHED_DEV.load(Ordering::Acquire) == raw {
        return CACHED_IMPL.load(Ordering::Relaxed);
    }
    let mut data = D3D12FeatureDataAsyncCommands::default();
    let impl_kind = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_ASYNC_COMMANDS,
            (&mut data as *mut D3D12FeatureDataAsyncCommands).cast(),
            std::mem::size_of::<D3D12FeatureDataAsyncCommands>() as u32,
        )
    }
    .ok()
    .map_or(D3D12_ASYNC_COMMANDS_IMPL_NOT_SUPPORTED, |_| data.impl_kind);
    CACHED_IMPL.store(impl_kind, Ordering::Relaxed);
    CACHED_DEV.store(raw, Ordering::Release);
    impl_kind
}

/// True when `dev` reports native `D3D12_ASYNC_COMMANDS_IMPL_NATIVE` (`2`).
#[inline]
pub fn native_on_device(dev: &ID3D12Device) -> bool {
    probe_device(dev) == D3D12_ASYNC_COMMANDS_IMPL_NATIVE
}

/// True when `VICTORY_ASYNC_COPY != "0"` AND `dev` supports native async commands (`impl == 2`).
#[inline]
pub fn on_device(dev: &ID3D12Device) -> bool {
    env_on() && native_on_device(dev)
}

/// Runtime gate: true when `VICTORY_ASYNC_COPY != "0"` AND the active `gfx` device reports
/// `D3D12_ASYNC_COMMANDS_IMPL_NATIVE` (`2`). Auto-disables when `async_commands_impl != 2`.
pub fn on() -> bool {
    if !env_on() {
        return false;
    }
    if let Some(dev) = crate::device() {
        return native_on_device(&dev);
    }
    CACHED_DEV.load(Ordering::Acquire) != 0
        && CACHED_IMPL.load(Ordering::Relaxed) == D3D12_ASYNC_COMMANDS_IMPL_NATIVE
}

// --- COM wrapper around `ID3D12GraphicsCommandList12` -------------------------------------------

/// Owned COM handle to `ID3D12GraphicsCommandList12`.
#[repr(transparent)]
pub struct AsyncCommandList {
    raw: NonNull<c_void>,
}

// D3D12 command lists are free-threaded / externally synchronized (matching `windows`'s
// `ID3D12GraphicsCommandList`..`ID3D12GraphicsCommandList10` impls).
unsafe impl Send for AsyncCommandList {}
unsafe impl Sync for AsyncCommandList {}

impl Clone for AsyncCommandList {
    fn clone(&self) -> Self {
        unsafe {
            let vtbl = &**(self.raw.as_ptr() as *const *const IUnknown_Vtbl);
            (vtbl.AddRef)(self.raw.as_ptr());
        }
        Self { raw: self.raw }
    }
}

impl Drop for AsyncCommandList {
    fn drop(&mut self) {
        unsafe {
            let vtbl = &**(self.raw.as_ptr() as *const *const IUnknown_Vtbl);
            (vtbl.Release)(self.raw.as_ptr());
        }
    }
}

impl AsyncCommandList {
    /// Query `ID3D12GraphicsCommandList12` from `list`, gated on `VICTORY_ASYNC_COPY != "0"` and
    /// `D3D12_ASYNC_COMMANDS_IMPL_NATIVE` (`2`) on `list`'s parent device.
    pub fn try_from_list(list: &ID3D12GraphicsCommandList) -> Option<Self> {
        if !env_on() {
            return None;
        }
        let mut dev: Option<ID3D12Device> = None;
        unsafe { list.GetDevice(&mut dev) }.ok()?;
        let dev = dev?;
        Self::try_from_list_on_device(&dev, list)
    }

    /// Same as [`try_from_list`], reusing an already-held `&ID3D12Device` to avoid `GetDevice`.
    ///
    /// Refuses `D3D12_COMMAND_LIST_TYPE_COPY` unless `VICTORY_ASYNC_COPY_ON_COPY_QUEUE=1` is set
    /// (see [`copy_queue_env_on`]).
    pub fn try_from_list_on_device(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList) -> Option<Self> {
        if !on_device(dev) {
            return None;
        }
        if unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_COPY && !copy_queue_env_on() {
            return None;
        }
        unsafe { Self::query_unchecked(list) }
    }

    /// Raw `QueryInterface(IID_ID3D12GraphicsCommandList12)` without checking `env_on()` or
    /// `D3D12_FEATURE_ASYNC_COMMANDS` (internal / diagnostic use).
    unsafe fn query_unchecked(list: &ID3D12GraphicsCommandList) -> Option<Self> {
        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            (Interface::vtable(list).base__.base__.base__.base__.QueryInterface)(
                list.as_raw(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST12,
                &mut out,
            )
        };
        if hr.is_ok() {
            NonNull::new(out).map(|raw| Self { raw })
        } else {
            QI_FAILS.hit();
            None
        }
    }

    #[inline]
    pub fn as_raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    #[inline]
    fn vtable(&self) -> &ID3D12GraphicsCommandList12_Vtbl {
        unsafe { &**(self.raw.as_ptr() as *const *const ID3D12GraphicsCommandList12_Vtbl) }
    }

    /// Direct call to `ID3D12GraphicsCommandList12::CopyResources`.
    ///
    /// # Safety
    /// Every element of `dst_resources` and `src_resources` must be a valid `ID3D12Resource*`
    /// in the required copy state, with `dst_resources.len() == src_resources.len()` and no
    /// duplicate destination resource in `dst_resources`.
    #[inline]
    pub unsafe fn copy_resources_raw(&self, dst_resources: &[*mut c_void], src_resources: &[*mut c_void]) {
        debug_assert_eq!(dst_resources.len(), src_resources.len());
        if dst_resources.is_empty() {
            return;
        }
        unsafe {
            (self.vtable().CopyResources)(
                self.raw.as_ptr(),
                dst_resources.len() as u32,
                dst_resources.as_ptr(),
                src_resources.as_ptr(),
            );
        }
    }

    /// Direct call to `ID3D12GraphicsCommandList12::CopyTextureRegions`.
    ///
    /// # Safety
    /// Every descriptor and referenced `pCopyRegions` / `pSourceBox` pointer must be valid for
    /// the duration of the call and obey D3D12 copy & destination uniqueness rules.
    #[inline]
    pub unsafe fn copy_texture_regions_raw(&self, descs: &[D3D12_TEXTURE_COPY_DESC]) {
        if descs.is_empty() {
            return;
        }
        unsafe {
            (self.vtable().CopyTextureRegions)(
                self.raw.as_ptr(),
                descs.len() as u32,
                descs.as_ptr(),
            );
        }
    }

    /// Direct call to `ID3D12GraphicsCommandList12::CopyBufferRegions`.
    ///
    /// # Safety
    /// All five slices must have equal length, every resource pointer must be a valid
    /// `ID3D12Resource*` in the required copy state, and destination regions must obey D3D12
    /// destination uniqueness rules.
    #[inline]
    pub unsafe fn copy_buffer_regions_raw(
        &self,
        dst_buffers: &[*mut c_void],
        dst_offsets: &[u64],
        src_buffers: &[*mut c_void],
        src_offsets: &[u64],
        sizes: &[u64],
    ) {
        let n = dst_buffers.len();
        debug_assert_eq!(n, dst_offsets.len());
        debug_assert_eq!(n, src_buffers.len());
        debug_assert_eq!(n, src_offsets.len());
        debug_assert_eq!(n, sizes.len());
        if n == 0 {
            return;
        }
        unsafe {
            (self.vtable().CopyBufferRegions)(
                self.raw.as_ptr(),
                n as u32,
                dst_buffers.as_ptr(),
                dst_offsets.as_ptr(),
                src_buffers.as_ptr(),
                src_offsets.as_ptr(),
                sizes.as_ptr(),
            );
        }
    }
}

/// Convenience alias for `AsyncCommandList::try_from_list`.
#[inline]
pub fn try_from_list(list: &ID3D12GraphicsCommandList) -> Option<AsyncCommandList> {
    AsyncCommandList::try_from_list(list)
}

/// Convenience alias for `AsyncCommandList::try_from_list_on_device`.
#[inline]
pub fn try_from_list_on_device(dev: &ID3D12Device, list: &ID3D12GraphicsCommandList) -> Option<AsyncCommandList> {
    AsyncCommandList::try_from_list_on_device(dev, list)
}

// --- High-level batched helpers with automatic sequential fallback ------------------------------

/// One buffer-to-buffer region copy entry for [`copy_buffer_regions`].
#[derive(Clone, Copy, Debug)]
pub struct BufferCopyRegion {
    pub dst: *mut c_void,
    pub dst_offset: u64,
    pub src: *mut c_void,
    pub src_offset: u64,
    pub size: u64,
}

impl BufferCopyRegion {
    #[inline]
    pub fn new(
        dst: &ID3D12Resource,
        dst_offset: u64,
        src: &ID3D12Resource,
        src_offset: u64,
        size: u64,
    ) -> Self {
        Self {
            dst: dst.as_raw(),
            dst_offset,
            src: src.as_raw(),
            src_offset,
            size,
        }
    }
}

/// True when all pointers in `ptrs` are non-null and pairwise distinct.
#[inline]
fn all_distinct_non_null(ptrs: &[*mut c_void]) -> bool {
    for (i, &p) in ptrs.iter().enumerate() {
        if p.is_null() {
            return false;
        }
        if ptrs[..i].contains(&p) {
            return false;
        }
    }
    true
}

/// True when all `D3D12_TEXTURE_COPY_DESC` items have valid non-null pointers and pairwise
/// distinct `(dest_resource, dest_subresource_or_offset)` targets (allows multiple distinct mip
/// or array subresources of the same texture in one `CopyTextureRegions` batch).
#[inline]
fn texture_descs_disjoint(descs: &[D3D12_TEXTURE_COPY_DESC]) -> bool {
    let n = descs.len();
    if n <= 32 {
        let mut keys = [(std::ptr::null_mut(), 0u64); 32];
        for (i, d) in descs.iter().enumerate() {
            let Some(k) = d.dest_subresource_key() else {
                return false;
            };
            if keys[..i].contains(&k) {
                return false;
            }
            keys[i] = k;
        }
        return true;
    }
    let mut keys = Vec::with_capacity(n);
    for d in descs {
        let Some(k) = d.dest_subresource_key() else {
            return false;
        };
        if keys.contains(&k) {
            return false;
        }
        keys.push(k);
    }
    true
}

/// True when all buffer copies have valid non-null pointers, non-zero sizes, and pairwise
/// non-overlapping `[dst_offset, dst_offset + size)` ranges within any shared destination buffer
/// (allows multiple disjoint byte ranges in the same destination buffer in one
/// `CopyBufferRegions` batch).
#[inline]
fn buffer_ranges_disjoint(
    dsts: &[*mut c_void],
    dst_offsets: &[u64],
    srcs: &[*mut c_void],
    sizes: &[u64],
) -> bool {
    for i in 0..dsts.len() {
        let d = dsts[i];
        let s = srcs[i];
        let sz = sizes[i];
        if d.is_null() || s.is_null() || sz == 0 {
            return false;
        }
        let a0 = dst_offsets[i];
        let Some(a1) = a0.checked_add(sz) else {
            return false;
        };
        for j in 0..i {
            if dsts[j] == d {
                let b0 = dst_offsets[j];
                let b1 = b0 + sizes[j];
                if a0 < b1 && b0 < a1 {
                    return false;
                }
            }
        }
    }
    true
}

/// Copy `(dst, src)` resource pairs using `ID3D12GraphicsCommandList12::CopyResources` when
/// `async_list` is `Some`, `pairs.len() > 1`, and all destination resources are distinct;
/// otherwise executes sequential `list.CopyResource(dst, src)`.
///
/// Returns `true` when the batched `CopyResources` path was used.
///
/// # Safety
/// Every resource in `pairs` must be in a valid copy state on `list`.
pub unsafe fn copy_resources(
    list: &ID3D12GraphicsCommandList,
    async_list: Option<&AsyncCommandList>,
    pairs: &[(&ID3D12Resource, &ID3D12Resource)],
) -> bool {
    let n = pairs.len();
    if n == 0 {
        return false;
    }
    if let Some(alist) = async_list {
        if n > 1 {
            // Stack fast path for up to 16 pairs (zero heap allocation for FSR's 6 inputs).
            if n <= 16 {
                let mut dsts = [std::ptr::null_mut(); 16];
                let mut srcs = [std::ptr::null_mut(); 16];
                for (i, &(dst, src)) in pairs.iter().enumerate() {
                    dsts[i] = dst.as_raw();
                    srcs[i] = src.as_raw();
                }
                if all_distinct_non_null(&dsts[..n]) {
                    unsafe { alist.copy_resources_raw(&dsts[..n], &srcs[..n]) };
                    COPY_RESOURCES_BATCHES.hit();
                    COPY_RESOURCES_ITEMS.add(n as u64);
                    return true;
                }
            } else {
                let mut dsts = Vec::with_capacity(n);
                let mut srcs = Vec::with_capacity(n);
                for &(dst, src) in pairs {
                    dsts.push(dst.as_raw());
                    srcs.push(src.as_raw());
                }
                if all_distinct_non_null(&dsts) {
                    unsafe { alist.copy_resources_raw(&dsts, &srcs) };
                    COPY_RESOURCES_BATCHES.hit();
                    COPY_RESOURCES_ITEMS.add(n as u64);
                    return true;
                }
            }
        }
    }
    for &(dst, src) in pairs {
        unsafe { list.CopyResource(dst, src) };
    }
    FALLBACK_ITEMS.add(n as u64);
    false
}

/// Sequential `ID3D12GraphicsCommandList::CopyTextureRegion` fallback for a slice of
/// `D3D12_TEXTURE_COPY_DESC`.
unsafe fn copy_texture_regions_sequential(
    list: &ID3D12GraphicsCommandList,
    descs: &[D3D12_TEXTURE_COPY_DESC],
) {
    let make_sub = |raw: *mut c_void, sub: u32| -> D3D12_TEXTURE_COPY_LOCATION {
        let res = unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned();
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(res),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        }
    };
    let make_fp = |raw: *mut c_void, fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| -> D3D12_TEXTURE_COPY_LOCATION {
        let res = unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned();
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(res),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        }
    };

    for d in descs {
        let (mut dst_loc, mut src_loc) = match d.Type {
            D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE => {
                let tt = unsafe { d.Anonymous.TextureTextureCopy };
                (
                    make_sub(tt.pDest, tt.DestSubresourceIndex),
                    make_sub(tt.pSource, tt.SourceSubresourceIndex),
                )
            }
            D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE => {
                let bt = unsafe { d.Anonymous.BufferTextureCopy };
                (
                    make_sub(bt.pTexture, bt.SubresourceIndex),
                    make_fp(bt.pBuffer, bt.PlacedFootprint),
                )
            }
            D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER => {
                let bt = unsafe { d.Anonymous.BufferTextureCopy };
                (
                    make_fp(bt.pBuffer, bt.PlacedFootprint),
                    make_sub(bt.pTexture, bt.SubresourceIndex),
                )
            }
            _ => continue,
        };
        if d.NumRegions == 0 || d.pCopyRegions.is_null() {
            unsafe { list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
        } else {
            let regions = unsafe { std::slice::from_raw_parts(d.pCopyRegions, d.NumRegions as usize) };
            for r in regions {
                let sbox = if r.pSourceBox.is_null() { None } else { Some(r.pSourceBox) };
                unsafe { list.CopyTextureRegion(&dst_loc, r.DestX, r.DestY, r.DestZ, &src_loc, sbox) };
            }
        }
        unsafe {
            ManuallyDrop::drop(&mut dst_loc.pResource);
            ManuallyDrop::drop(&mut src_loc.pResource);
        }
    }
}

/// Execute texture copies using `ID3D12GraphicsCommandList12::CopyTextureRegions` when
/// `async_list` is `Some`, `descs.len() > 1`, and destination `(resource, subresource)` targets
/// are pairwise distinct (multiple distinct subresources of the same texture are supported);
/// otherwise falls back to sequential `list.CopyTextureRegion`.
///
/// Workaround for AMD Adrenalin `32.0.32029.2010` + Agility SDK `1.621.0`: batched
/// `BUFFER_TO_TEXTURE` descriptors of mixed dimensions with `pSourceBox == NULL` silently reuse
/// the last descriptor's box unless explicit `D3D12_BOX` bounds are provided. This helper
/// automatically materializes explicit `D3D12_BOX` bounds from each `PlacedFootprint.Footprint`
/// whenever a batched `BUFFER_TO_TEXTURE` descriptor omits `pSourceBox` (zero heap allocation
/// for `<= 16` single-region descriptors).
///
/// Returns `true` when the batched `CopyTextureRegions` path was used.
///
/// # Safety
/// Every resource and region pointer in `descs` must be valid for the call and in a valid copy
/// state on `list`.
pub unsafe fn copy_texture_regions(
    list: &ID3D12GraphicsCommandList,
    async_list: Option<&AsyncCommandList>,
    descs: &[D3D12_TEXTURE_COPY_DESC],
) -> bool {
    let n = descs.len();
    if n == 0 {
        return false;
    }
    if let Some(alist) = async_list {
        if n > 1 && texture_descs_disjoint(descs) {
            let needs_b2t_boxes = descs.iter().any(|d| {
                if d.Type != D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE {
                    return false;
                }
                if d.NumRegions == 0 || d.pCopyRegions.is_null() {
                    return true;
                }
                let regs = unsafe { std::slice::from_raw_parts(d.pCopyRegions, d.NumRegions as usize) };
                regs.iter().any(|r| r.pSourceBox.is_null())
            });
            if !needs_b2t_boxes {
                unsafe { alist.copy_texture_regions_raw(descs) };
            } else if n <= 16
                && descs.iter().all(|d| {
                    d.Type != D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE || d.NumRegions <= 1
                })
            {
                // Zero-allocation stack fast path for <= 16 single-region descriptors (covers
                // full multi-mip texture uploads up to 32Kx32K).
                let mut patched = [descs[0]; 16];
                let mut boxes = [D3D12_BOX::default(); 16];
                let mut regs = [D3D12_TEXTURE_COPY_REGION::WHOLE_AT_ORIGIN; 16];
                for i in 0..n {
                    patched[i] = descs[i];
                    if patched[i].Type != D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE {
                        continue;
                    }
                    let fp = unsafe { patched[i].Anonymous.BufferTextureCopy.PlacedFootprint.Footprint };
                    let (needs, dest_xyz) = if patched[i].NumRegions == 0 || patched[i].pCopyRegions.is_null() {
                        (true, (0, 0, 0))
                    } else {
                        let r = unsafe { *patched[i].pCopyRegions };
                        (r.pSourceBox.is_null(), (r.DestX, r.DestY, r.DestZ))
                    };
                    if needs {
                        boxes[i] = D3D12_BOX {
                            left: 0,
                            top: 0,
                            front: 0,
                            right: fp.Width,
                            bottom: fp.Height,
                            back: fp.Depth.max(1),
                        };
                        regs[i] = D3D12_TEXTURE_COPY_REGION {
                            DestX: dest_xyz.0,
                            DestY: dest_xyz.1,
                            DestZ: dest_xyz.2,
                            pSourceBox: &boxes[i],
                        };
                        patched[i].NumRegions = 1;
                        patched[i].pCopyRegions = &regs[i];
                    }
                }
                unsafe { alist.copy_texture_regions_raw(&patched[..n]) };
            } else {
                // General heap path for > 16 descriptors or multi-subrect descriptors.
                let mut patched_descs: Vec<D3D12_TEXTURE_COPY_DESC> = descs.to_vec();
                let mut boxes: Vec<D3D12_BOX> = Vec::with_capacity(n);
                let mut regions: Vec<D3D12_TEXTURE_COPY_REGION> = Vec::with_capacity(n);
                // Record (desc_idx, region_start, region_len) before wiring pointers so Vec
                // reallocations cannot invalidate any stored pointers.
                let mut reg_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(n);
                let mut box_links: Vec<(usize, usize)> = Vec::with_capacity(n);

                for (i, d) in patched_descs.iter().enumerate() {
                    if d.Type != D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE {
                        continue;
                    }
                    let fp = unsafe { d.Anonymous.BufferTextureCopy.PlacedFootprint.Footprint };
                    let full_box = D3D12_BOX {
                        left: 0,
                        top: 0,
                        front: 0,
                        right: fp.Width,
                        bottom: fp.Height,
                        back: fp.Depth.max(1),
                    };
                    if d.NumRegions == 0 || d.pCopyRegions.is_null() {
                        let b_idx = boxes.len();
                        boxes.push(full_box);
                        let r_start = regions.len();
                        regions.push(D3D12_TEXTURE_COPY_REGION {
                            DestX: 0,
                            DestY: 0,
                            DestZ: 0,
                            pSourceBox: std::ptr::null(),
                        });
                        box_links.push((r_start, b_idx));
                        reg_spans.push((i, r_start, 1));
                    } else {
                        let src_regs = unsafe { std::slice::from_raw_parts(d.pCopyRegions, d.NumRegions as usize) };
                        if src_regs.iter().any(|r| r.pSourceBox.is_null()) {
                            let b_idx = boxes.len();
                            boxes.push(full_box);
                            let r_start = regions.len();
                            for r in src_regs {
                                let r_idx = regions.len();
                                regions.push(*r);
                                if r.pSourceBox.is_null() {
                                    box_links.push((r_idx, b_idx));
                                }
                            }
                            reg_spans.push((i, r_start, src_regs.len()));
                        }
                    }
                }
                for (r_idx, b_idx) in box_links {
                    regions[r_idx].pSourceBox = unsafe { boxes.as_ptr().add(b_idx) };
                }
                for (d_idx, r_start, r_len) in reg_spans {
                    patched_descs[d_idx].NumRegions = r_len as u32;
                    patched_descs[d_idx].pCopyRegions = unsafe { regions.as_ptr().add(r_start) };
                }
                unsafe { alist.copy_texture_regions_raw(&patched_descs) };
            }
            COPY_TEX_BATCHES.hit();
            COPY_TEX_ITEMS.add(n as u64);
            return true;
        }
    }
    unsafe { copy_texture_regions_sequential(list, descs) };
    FALLBACK_ITEMS.add(n as u64);
    false
}

/// Execute buffer region copies using `ID3D12GraphicsCommandList12::CopyBufferRegions` when
/// `async_list` is `Some`, `regions.len() > 1`, and destination byte ranges are pairwise
/// non-overlapping (disjoint offsets into the same destination buffer are supported); otherwise
/// falls back to sequential `list.CopyBufferRegion`.
///
/// Returns `true` when the batched `CopyBufferRegions` path was used.
///
/// # Safety
/// Every resource pointer in `regions` must be a valid `ID3D12Resource*` in a valid copy state.
pub unsafe fn copy_buffer_regions(
    list: &ID3D12GraphicsCommandList,
    async_list: Option<&AsyncCommandList>,
    regions: &[BufferCopyRegion],
) -> bool {
    let n = regions.len();
    if n == 0 {
        return false;
    }
    if let Some(alist) = async_list {
        if n > 1 {
            if n <= 32 {
                let mut dsts = [std::ptr::null_mut(); 32];
                let mut doffs = [0u64; 32];
                let mut srcs = [std::ptr::null_mut(); 32];
                let mut soffs = [0u64; 32];
                let mut sizes = [0u64; 32];
                for (i, r) in regions.iter().enumerate() {
                    dsts[i] = r.dst;
                    doffs[i] = r.dst_offset;
                    srcs[i] = r.src;
                    soffs[i] = r.src_offset;
                    sizes[i] = r.size;
                }
                if buffer_ranges_disjoint(&dsts[..n], &doffs[..n], &srcs[..n], &sizes[..n]) {
                    unsafe {
                        alist.copy_buffer_regions_raw(
                            &dsts[..n],
                            &doffs[..n],
                            &srcs[..n],
                            &soffs[..n],
                            &sizes[..n],
                        );
                    }
                    COPY_BUF_BATCHES.hit();
                    COPY_BUF_ITEMS.add(n as u64);
                    return true;
                }
            } else {
                let mut dsts = Vec::with_capacity(n);
                let mut doffs = Vec::with_capacity(n);
                let mut srcs = Vec::with_capacity(n);
                let mut soffs = Vec::with_capacity(n);
                let mut sizes = Vec::with_capacity(n);
                for r in regions {
                    dsts.push(r.dst);
                    doffs.push(r.dst_offset);
                    srcs.push(r.src);
                    soffs.push(r.src_offset);
                    sizes.push(r.size);
                }
                if buffer_ranges_disjoint(&dsts, &doffs, &srcs, &sizes) {
                    unsafe {
                        alist.copy_buffer_regions_raw(&dsts, &doffs, &srcs, &soffs, &sizes);
                    }
                    COPY_BUF_BATCHES.hit();
                    COPY_BUF_ITEMS.add(n as u64);
                    return true;
                }
            }
        }
    }
    for r in regions {
        if let (Some(dst), Some(src)) = unsafe {
            (
                ID3D12Resource::from_raw_borrowed(&r.dst),
                ID3D12Resource::from_raw_borrowed(&r.src),
            )
        } {
            unsafe { list.CopyBufferRegion(dst, r.dst_offset, src, r.src_offset, r.size) };
        }
    }
    FALLBACK_ITEMS.add(n as u64);
    false
}

/// Structure-of-Arrays overload of [`copy_buffer_regions`] for callers that already maintain
/// parallel arrays (zero extra transposition copy).
///
/// Returns `true` when the batched `CopyBufferRegions` path was used.
///
/// # Safety
/// All five slices must have equal length and valid `ID3D12Resource*` pointers in copy states.
pub unsafe fn copy_buffer_regions_soa(
    list: &ID3D12GraphicsCommandList,
    async_list: Option<&AsyncCommandList>,
    dst_buffers: &[*mut c_void],
    dst_offsets: &[u64],
    src_buffers: &[*mut c_void],
    src_offsets: &[u64],
    sizes: &[u64],
) -> bool {
    let n = dst_buffers.len();
    debug_assert_eq!(n, dst_offsets.len());
    debug_assert_eq!(n, src_buffers.len());
    debug_assert_eq!(n, src_offsets.len());
    debug_assert_eq!(n, sizes.len());
    if n == 0 {
        return false;
    }
    if let Some(alist) = async_list {
        if n > 1 && buffer_ranges_disjoint(dst_buffers, dst_offsets, src_buffers, sizes) {
            unsafe {
                alist.copy_buffer_regions_raw(dst_buffers, dst_offsets, src_buffers, src_offsets, sizes);
            }
            COPY_BUF_BATCHES.hit();
            COPY_BUF_ITEMS.add(n as u64);
            return true;
        }
    }
    for i in 0..n {
        if let (Some(dst), Some(src)) = unsafe {
            (
                ID3D12Resource::from_raw_borrowed(&dst_buffers[i]),
                ID3D12Resource::from_raw_borrowed(&src_buffers[i]),
            )
        } {
            unsafe { list.CopyBufferRegion(dst, dst_offsets[i], src, src_offsets[i], sizes[i]) };
        }
    }
    FALLBACK_ITEMS.add(n as u64);
    false
}

// --- Unit & hardware card tests -----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

    #[test]
    fn agility_1621_iids_and_vtbl_slots_match_header() {
        // Exact GUIDs from DirectX 12 Agility SDK 1.621.0 d3d12.h (DEFINE_GUID lines 47238-47242).
        assert_eq!(
            ID3D12GraphicsCommandList10::IID,
            GUID::from_values(0x7013c015, 0xd161, 0x4b63, [0xa0, 0x8c, 0x23, 0x85, 0x52, 0xdd, 0x8a, 0xcc])
        );
        assert_eq!(
            IID_ID3D12_GRAPHICS_COMMAND_LIST11,
            GUID::from_values(0x823aee5b, 0xc932, 0x4b15, [0xb4, 0xc4, 0x4a, 0x28, 0xe7, 0xc3, 0x4d, 0xea])
        );
        assert_eq!(
            IID_ID3D12_GRAPHICS_COMMAND_LIST12,
            GUID::from_values(0x9524ea5e, 0xc1b0, 0x4fe5, [0xa2, 0x03, 0xa7, 0x5a, 0xbc, 0x5d, 0x8e, 0x3a])
        );

        let ptr = size_of::<usize>();
        // ID3D12GraphicsCommandList10Vtbl has 86 slots (0..85).
        assert_eq!(size_of::<ID3D12GraphicsCommandList10_Vtbl>(), 86 * ptr);
        // ID3D12GraphicsCommandList11Vtbl adds WaitBarrier (86) and SignalBarrier (87) -> 88 slots.
        assert_eq!(size_of::<ID3D12GraphicsCommandList11_Vtbl>(), 88 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList11_Vtbl, WaitBarrier), 86 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList11_Vtbl, SignalBarrier), 87 * ptr);
        // ID3D12GraphicsCommandList12Vtbl adds 10 methods (88..97) -> 98 slots.
        assert_eq!(size_of::<ID3D12GraphicsCommandList12_Vtbl>(), 98 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, CopyBufferRegions), 88 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, CopyTextureRegions), 89 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, CopyResources), 90 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, CopyTilesAsync), 91 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, ResolveSubresourceRegionAsync), 92 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, ResolveQueryDataAsync), 93 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, ClearBoundDepthStencilView), 94 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, ClearBoundRenderTargetViews), 95 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, ClearTextureSubresources), 96 * ptr);
        assert_eq!(offset_of!(ID3D12GraphicsCommandList12_Vtbl, FillBuffers), 97 * ptr);
    }

    #[test]
    fn agility_1621_async_struct_layouts_match_msvc_abi() {
        assert_eq!(size_of::<D3D12_CLEAR_DATA>(), 16);
        assert_eq!(align_of::<D3D12_CLEAR_DATA>(), 4);

        assert_eq!(size_of::<D3D12_TEXTURE_COPY_DESC_TYPE>(), 4);
        assert_eq!(align_of::<D3D12_TEXTURE_COPY_DESC_TYPE>(), 4);
        assert_eq!(D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE.0, 0);
        assert_eq!(D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE.0, 1);
        assert_eq!(D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER.0, 2);

        assert_eq!(size_of::<D3D12_TEXTURE_COPY_REGION>(), 24);
        assert_eq!(align_of::<D3D12_TEXTURE_COPY_REGION>(), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_REGION, DestX), 0);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_REGION, DestY), 4);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_REGION, DestZ), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_REGION, pSourceBox), 16);

        assert_eq!(size_of::<D3D12_TEXTURE_TEXTURE_COPY_DESC>(), 32);
        assert_eq!(align_of::<D3D12_TEXTURE_TEXTURE_COPY_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_TEXTURE_COPY_DESC, pDest), 0);
        assert_eq!(offset_of!(D3D12_TEXTURE_TEXTURE_COPY_DESC, DestSubresourceIndex), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_TEXTURE_COPY_DESC, pSource), 16);
        assert_eq!(offset_of!(D3D12_TEXTURE_TEXTURE_COPY_DESC, SourceSubresourceIndex), 24);

        assert_eq!(size_of::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>(), 32);
        assert_eq!(align_of::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>(), 8);

        assert_eq!(size_of::<D3D12_BUFFER_TEXTURE_COPY_DESC>(), 56);
        assert_eq!(align_of::<D3D12_BUFFER_TEXTURE_COPY_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_BUFFER_TEXTURE_COPY_DESC, pBuffer), 0);
        assert_eq!(offset_of!(D3D12_BUFFER_TEXTURE_COPY_DESC, pTexture), 8);
        assert_eq!(offset_of!(D3D12_BUFFER_TEXTURE_COPY_DESC, SubresourceIndex), 16);
        assert_eq!(offset_of!(D3D12_BUFFER_TEXTURE_COPY_DESC, PlacedFootprint), 24);

        assert_eq!(size_of::<D3D12_TEXTURE_COPY_DESC>(), 72);
        assert_eq!(align_of::<D3D12_TEXTURE_COPY_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, Type), 0);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, NumRegions), 4);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, pCopyRegions), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, Anonymous), 16);

        assert_eq!(size_of::<D3D12_CLEAR_TEXTURE_DESC>(), 40);
        assert_eq!(align_of::<D3D12_CLEAR_TEXTURE_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, pTexture), 0);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, SubresourceIndex), 8);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, ClearValue), 12);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, Format), 28);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, pRegion), 32);

        assert_eq!(size_of::<D3D12_FILL_BUFFER_DESC>(), 48);
        assert_eq!(align_of::<D3D12_FILL_BUFFER_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, pBuffer), 0);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, Offset), 8);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, FillValue), 16);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, Format), 32);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, RawPatternSizeInBytes), 36);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, RepeatCount), 40);
    }

    #[test]
    fn distinct_and_disjoint_guards_handle_duplicates_and_overlaps() {
        let a = 0x1000usize as *mut c_void;
        let b = 0x2000usize as *mut c_void;
        let c = 0x3000usize as *mut c_void;
        assert!(all_distinct_non_null(&[a, b, c]));
        assert!(!all_distinct_non_null(&[a, b, a]));
        assert!(!all_distinct_non_null(&[a, std::ptr::null_mut()]));

        // Disjoint ranges in the same buffer are allowed; overlapping ranges are rejected.
        assert!(buffer_ranges_disjoint(&[a, a], &[0, 256], &[b, b], &[256, 256]));
        assert!(!buffer_ranges_disjoint(&[a, a], &[0, 128], &[b, b], &[256, 256]));
        assert!(buffer_ranges_disjoint(&[a, b], &[0, 0], &[c, c], &[256, 256]));
        assert!(!buffer_ranges_disjoint(&[a, b], &[0, 0], &[c, c], &[0, 256]));
    }

    #[test]
    fn fallback_and_batch_on_warp_copy_bytes_cleanly() {
        // Verify both sequential fallback (`async_list = None` and `len == 1`) and native
        // batched path (when WARP + Agility 1.621.0 reports `impl_kind == 2`) produce exact bytes.
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("warp");
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev)
                .expect("warp device");
            let dev = dev.unwrap();
            let impl_kind = probe_device(&dev);

            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();

            let alist = try_from_list(&list);
            assert_eq!(
                alist.is_some(),
                env_on() && impl_kind == D3D12_ASYNC_COMMANDS_IMPL_NATIVE,
                "try_from_list must match (env_on && impl_kind == 2); got impl_kind={impl_kind}"
            );

            let make_buf = |size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .unwrap();
                r.unwrap()
            };
            let src = make_buf(512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let dst_fb = make_buf(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let dst_b = make_buf(512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut p = std::ptr::null_mut();
            src.Map(0, None, Some(&mut p)).unwrap();
            let slice = std::slice::from_raw_parts_mut(p as *mut u8, 512);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(3).wrapping_add(7);
            }
            src.Unmap(0, None);

            // 1) Forced fallback (async_list = None) AND single-item fallback (len == 1).
            assert!(!copy_buffer_regions(&list, None, &[BufferCopyRegion::new(&dst_fb, 0, &src, 0, 256)]));
            assert!(!copy_buffer_regions(&list, alist.as_ref(), &[BufferCopyRegion::new(&dst_fb, 0, &src, 0, 256)]));
            // 2) Batched 2-region copy into disjoint halves of dst_b.
            let used_batch = copy_buffer_regions(
                &list,
                alist.as_ref(),
                &[
                    BufferCopyRegion::new(&dst_b, 0, &src, 0, 256),
                    BufferCopyRegion::new(&dst_b, 256, &src, 256, 256),
                ],
            );
            assert_eq!(used_batch, alist.is_some());

            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev = CreateEventW(None, false, false, None).unwrap();
            q.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            WaitForSingleObject(ev, INFINITE);

            let mut out_p = std::ptr::null_mut();
            dst_fb.Map(0, None, Some(&mut out_p)).unwrap();
            let got_fb = std::slice::from_raw_parts(out_p as *const u8, 256);
            for (i, &b) in got_fb.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_mul(3).wrapping_add(7));
            }
            dst_fb.Unmap(0, None);

            dst_b.Map(0, None, Some(&mut out_p)).unwrap();
            let got_b = std::slice::from_raw_parts(out_p as *const u8, 512);
            for (i, &b) in got_b.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_mul(3).wrapping_add(7));
            }
            dst_b.Unmap(0, None);
        }
    }

    /// CARD (`VICTORY_CARD=1`, Agility SDK 1.621.0 + RX 9070 XT): verifies
    /// `ID3D12GraphicsCommandList12` on BOTH `DIRECT` and `COPY` command lists with the D3D12
    /// Debug Layer enabled:
    /// 1. `QueryInterface(IID_ID3D12GraphicsCommandList12)` succeeds on both `DIRECT` and `COPY`.
    /// 2. Batched `CopyResources` across 6 disjoint textures (matching FSR 4.1.2).
    /// 3. Batched `CopyTextureRegions` (`Buffer -> Texture` and `Texture -> Texture`).
    /// 4. Batched `CopyBufferRegions` across disjoint buffers.
    /// 5. Exact readback byte equality + 0 D3D12 Debug Layer errors across all stages.
    /// Also probes Agility 1.621.0 Debug Layer rules for `NumRegions=0` and repeated destinations
    /// (diagnostic output to inform Wave 4 `stream::card` batching).
    #[test]
    #[ignore]
    fn async_copy_batch_debug_layer_on_card() {
        if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
            eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
            return;
        }
        unsafe {
            let mut dbg: Option<ID3D12Debug> = None;
            let dbg_ok = D3D12GetDebugInterface(&mut dbg).is_ok();
            if let Some(d) = dbg {
                d.EnableDebugLayer();
                eprintln!("async_copy_batch_debug_layer_on_card: D3D12 debug layer enabled");
            } else {
                eprintln!("async_copy_batch_debug_layer_on_card: D3D12 debug layer unavailable (dbg_ok={dbg_ok})");
            }

            let dev = crate::adapter::create_probe_device().expect("hardware D3D12 device");
            let impl_kind = probe_device(&dev);
            eprintln!("async_copy_batch_debug_layer_on_card: D3D12_FEATURE_ASYNC_COMMANDS impl={impl_kind}");
            assert_eq!(
                impl_kind, D3D12_ASYNC_COMMANDS_IMPL_NATIVE,
                "expected native async commands (2) on RX 9070 XT + Agility 1.621.0, got {impl_kind}"
            );

            let iq = dev.cast::<ID3D12InfoQueue>().ok();
            if let Some(q) = &iq {
                q.ClearStoredMessages();
            }
            let drain_iq = |stage: &str| -> Vec<String> {
                let mut errs = Vec::new();
                if let Some(q) = &iq {
                    let n = q.GetNumStoredMessages();
                    for i in 0..n {
                        let mut len = 0usize;
                        if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                            continue;
                        }
                        let mut buf = vec![0u8; len];
                        let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                        if q.GetMessage(i, Some(m), &mut len).is_ok() {
                            let sev = (*m).Severity;
                            let text = if !(*m).pDescription.is_null() && (*m).DescriptionByteLength > 0 {
                                let bytes = std::slice::from_raw_parts(
                                    (*m).pDescription,
                                    (*m).DescriptionByteLength.saturating_sub(1),
                                );
                                String::from_utf8_lossy(bytes).into_owned()
                            } else {
                                String::new()
                            };
                            eprintln!("  [{stage} {sev:?} id={}] {text}", (*m).ID.0);
                            if sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                                errs.push(format!("[{stage} {sev:?} id={}] {text}", (*m).ID.0));
                            }
                        }
                    }
                    q.ClearStoredMessages();
                }
                errs
            };

            let make_buf = |size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .unwrap();
                r.unwrap()
            };

            let make_tex = |w: u64, h: u32, mips: u16, fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: w,
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: mips,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .unwrap();
                r.unwrap()
            };

            let transition_many = |list: &ID3D12GraphicsCommandList,
                                   items: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)]| {
                let mut bs: Vec<D3D12_RESOURCE_BARRIER> = items
                    .iter()
                    .filter(|(_, before, after)| before != after)
                    .map(|(res, before, after)| D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: ManuallyDrop::new(Some((*res).clone())),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: *before,
                                StateAfter: *after,
                            }),
                        },
                    })
                    .collect();
                if !bs.is_empty() {
                    list.ResourceBarrier(&bs);
                    for b in &mut bs {
                        let mut t = ManuallyDrop::take(&mut b.Anonymous.Transition);
                        ManuallyDrop::drop(&mut t.pResource);
                    }
                }
            };

            let ev = CreateEventW(None, false, false, None).unwrap();
            let mut all_errors: Vec<String> = Vec::new();

            // Verify COPY-queue safety guard: by default `try_from_list` refuses COPY lists to
            // avoid AMD 26.20.12.04 SDMA CopyTextureRegions corruption / BugCheck 0x119(0x1).
            {
                let copy_alloc: ID3D12CommandAllocator =
                    dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap();
                let copy_list: ID3D12GraphicsCommandList = dev
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &copy_alloc, None)
                    .unwrap();
                let copy_alist = try_from_list(&copy_list);
                assert_eq!(
                    copy_alist.is_some(),
                    copy_queue_env_on(),
                    "COPY list try_from_list must be gated by VICTORY_ASYNC_COPY_ON_COPY_QUEUE"
                );
                copy_list.Close().unwrap();
                eprintln!(
                    "  [COPY guard] try_from_list(COPY) -> {} (opt_in={})",
                    copy_alist.is_some(),
                    copy_queue_env_on()
                );
            }

            // Test DIRECT command lists (and COPY only when explicitly opted in via
            // VICTORY_ASYNC_COPY_ON_COPY_QUEUE=1).
            let mut queues: Vec<(&str, D3D12_COMMAND_LIST_TYPE)> =
                vec![("DIRECT", D3D12_COMMAND_LIST_TYPE_DIRECT)];
            if copy_queue_env_on() {
                queues.push(("COPY", D3D12_COMMAND_LIST_TYPE_COPY));
            }
            for (qname, qtype) in queues {
                let queue: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: qtype, ..Default::default() })
                    .unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(qtype).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, qtype, &alloc, None).unwrap();
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let mut fence_val = 0u64;

                let alist = try_from_list(&list);
                eprintln!("  [{qname}] QueryInterface(ID3D12GraphicsCommandList12) -> {}", alist.is_some());
                let alist = alist.unwrap_or_else(|| panic!("{qname} list failed QI for ID3D12GraphicsCommandList12"));

                // --- Test 1: Batched CopyResources (6 disjoint textures, matching FSR 4.1.2) ---
                // 64x64 RGBA8 = 256 bytes/row (already 256-byte aligned!), 16 KiB per texture.
                const W: u32 = 64;
                const H: u32 = 64;
                const ROW_PITCH: u32 = W * 4;
                const TEX_BYTES: usize = (ROW_PITCH * H) as usize;
                const N_FSR: usize = 6;

                let mut src_tex = Vec::with_capacity(N_FSR);
                let mut dst_tex = Vec::with_capacity(N_FSR);
                let mut ups = Vec::with_capacity(N_FSR);
                let mut rbs = Vec::with_capacity(N_FSR);
                let mut expected_tex = Vec::with_capacity(N_FSR);

                for k in 0..N_FSR {
                    // Use COMMON on COPY queue (required by D3D12 copy queue rules), and COMMON on DIRECT too.
                    src_tex.push(make_tex(W as u64, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON));
                    dst_tex.push(make_tex(W as u64, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON));
                    let up = make_buf(TEX_BYTES as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                    let rb = make_buf(TEX_BYTES as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

                    let mut pattern = vec![0u8; TEX_BYTES];
                    for (idx, b) in pattern.iter_mut().enumerate() {
                        *b = ((idx as u32).wrapping_mul(17).wrapping_add((k as u32 + 1) * 53)) as u8;
                    }
                    let mut p = std::ptr::null_mut();
                    up.Map(0, None, Some(&mut p)).unwrap();
                    std::ptr::copy_nonoverlapping(pattern.as_ptr(), p as *mut u8, TEX_BYTES);
                    up.Unmap(0, None);
                    ups.push(up);
                    rbs.push(rb);
                    expected_tex.push(pattern);
                }

                let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: W,
                        Height: H,
                        Depth: 1,
                        RowPitch: ROW_PITCH,
                    },
                };

                let submit_and_reset = |queue: &ID3D12CommandQueue,
                                        alloc: &ID3D12CommandAllocator,
                                        list: &ID3D12GraphicsCommandList,
                                        fence: &ID3D12Fence,
                                        fv: &mut u64| {
                    list.Close().unwrap();
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    *fv += 1;
                    queue.Signal(fence, *fv).unwrap();
                    fence.SetEventOnCompletion(*fv, ev).unwrap();
                    WaitForSingleObject(ev, INFINITE);
                    alloc.Reset().unwrap();
                    list.Reset(alloc, None).unwrap();
                };

                // --- Test 2a: Batched CopyTextureRegions (Buffer -> Texture for all 6 src_tex!) ---
                // Note: pass 1 explicit WHOLE_AT_ORIGIN region per desc.
                let whole_region = D3D12_TEXTURE_COPY_REGION::WHOLE_AT_ORIGIN;
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let pre: Vec<_> = src_tex
                        .iter()
                        .map(|t| (t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST))
                        .collect();
                    transition_many(&list, &pre);
                }
                let upload_descs: Vec<D3D12_TEXTURE_COPY_DESC> = (0..N_FSR)
                    .map(|k| {
                        D3D12_TEXTURE_COPY_DESC::buffer_to_texture(
                            &ups[k],
                            &src_tex[k],
                            0,
                            fp,
                            std::slice::from_ref(&whole_region),
                        )
                    })
                    .collect();
                let batched_up = copy_texture_regions(&list, Some(&alist), &upload_descs);
                assert!(batched_up, "{qname}: expected batched CopyTextureRegions (Buffer->Texture)");

                // Transition src_tex -> COPY_SOURCE, dst_tex -> COPY_DEST (on DIRECT). On COPY
                // queue, all resources must remain in COMMON (implicit promotion/decay across
                // ExecuteCommandLists), so flush between write and subsequent read of the same resource.
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let mut mid = Vec::with_capacity(N_FSR * 2);
                    for k in 0..N_FSR {
                        mid.push((&src_tex[k], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE));
                        mid.push((&dst_tex[k], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
                    }
                    transition_many(&list, &mid);
                } else {
                    submit_and_reset(&queue, &alloc, &list, &fence, &mut fence_val);
                }

                // Batched CopyResources (6 disjoint texture pairs!)
                let pairs: Vec<(&ID3D12Resource, &ID3D12Resource)> =
                    (0..N_FSR).map(|k| (&dst_tex[k], &src_tex[k])).collect();
                let batched_res = copy_resources(&list, Some(&alist), &pairs);
                assert!(batched_res, "{qname}: expected batched CopyResources for 6 FSR textures");

                // Readback all 6 dst_tex via batched CopyTextureRegions (Texture -> Buffer)!
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let pre_rb: Vec<_> = dst_tex
                        .iter()
                        .map(|t| (t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE))
                        .collect();
                    transition_many(&list, &pre_rb);
                } else {
                    submit_and_reset(&queue, &alloc, &list, &fence, &mut fence_val);
                }
                let rb_descs: Vec<D3D12_TEXTURE_COPY_DESC> = (0..N_FSR)
                    .map(|k| {
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer(
                            &rbs[k],
                            &dst_tex[k],
                            0,
                            fp,
                            std::slice::from_ref(&whole_region),
                        )
                    })
                    .collect();
                let batched_rb = copy_texture_regions(&list, Some(&alist), &rb_descs);
                assert!(batched_rb, "{qname}: expected batched CopyTextureRegions (Texture->Buffer)");

                // --- Test 2b: Batched CopyTextureRegions (Texture -> Texture across 3 disjoint pairs) ---
                let mut tt_dst = Vec::with_capacity(3);
                let mut tt_rb = Vec::with_capacity(3);
                for _ in 0..3 {
                    tt_dst.push(make_tex(W as u64, H, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON));
                    tt_rb.push(make_buf(TEX_BYTES as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
                }
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let pre_tt: Vec<_> = tt_dst
                        .iter()
                        .map(|t| (t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST))
                        .collect();
                    transition_many(&list, &pre_tt);
                }
                let tt_descs: Vec<D3D12_TEXTURE_COPY_DESC> = (0..3)
                    .map(|k| {
                        D3D12_TEXTURE_COPY_DESC::texture_to_texture(
                            &tt_dst[k],
                            0,
                            &dst_tex[k],
                            0,
                            std::slice::from_ref(&whole_region),
                        )
                    })
                    .collect();
                let batched_tt = copy_texture_regions(&list, Some(&alist), &tt_descs);
                assert!(batched_tt, "{qname}: expected batched CopyTextureRegions (Texture->Texture)");
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let pre_tt_rb: Vec<_> = tt_dst
                        .iter()
                        .map(|t| (t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE))
                        .collect();
                    transition_many(&list, &pre_tt_rb);
                } else {
                    submit_and_reset(&queue, &alloc, &list, &fence, &mut fence_val);
                }
                let tt_rb_descs: Vec<D3D12_TEXTURE_COPY_DESC> = (0..3)
                    .map(|k| {
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer(
                            &tt_rb[k],
                            &tt_dst[k],
                            0,
                            fp,
                            std::slice::from_ref(&whole_region),
                        )
                    })
                    .collect();
                assert!(copy_texture_regions(&list, Some(&alist), &tt_rb_descs));

                // --- Test 3: Batched CopyBufferRegions (4 disjoint dst buffers) ---
                const N_BUF: usize = 4;
                const BUF_SZ: usize = 4096;
                let buf_src = make_buf(
                    (N_BUF * BUF_SZ) as u64,
                    D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let mut buf_expected = vec![0u8; N_BUF * BUF_SZ];
                for (i, b) in buf_expected.iter_mut().enumerate() {
                    *b = ((i as u32).wrapping_mul(31).wrapping_add(11)) as u8;
                }
                let mut bp = std::ptr::null_mut();
                buf_src.Map(0, None, Some(&mut bp)).unwrap();
                std::ptr::copy_nonoverlapping(buf_expected.as_ptr(), bp as *mut u8, buf_expected.len());
                buf_src.Unmap(0, None);

                let mut buf_dsts = Vec::with_capacity(N_BUF);
                let mut buf_rbs = Vec::with_capacity(N_BUF);
                for _ in 0..N_BUF {
                    buf_dsts.push(make_buf(BUF_SZ as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON));
                    buf_rbs.push(make_buf(BUF_SZ as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
                }
                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let pre_b: Vec<_> = buf_dsts
                        .iter()
                        .map(|b| (b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST))
                        .collect();
                    transition_many(&list, &pre_b);
                }
                let buf_regions: Vec<BufferCopyRegion> = (0..N_BUF)
                    .map(|k| BufferCopyRegion::new(&buf_dsts[k], 0, &buf_src, (k * BUF_SZ) as u64, BUF_SZ as u64))
                    .collect();
                let batched_buf = copy_buffer_regions(&list, Some(&alist), &buf_regions);
                assert!(batched_buf, "{qname}: expected batched CopyBufferRegions");

                if qtype == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    let mid_b: Vec<_> = buf_dsts
                        .iter()
                        .map(|b| (b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE))
                        .collect();
                    transition_many(&list, &mid_b);
                } else {
                    submit_and_reset(&queue, &alloc, &list, &fence, &mut fence_val);
                }
                let rb_buf_regions: Vec<BufferCopyRegion> = (0..N_BUF)
                    .map(|k| BufferCopyRegion::new(&buf_rbs[k], 0, &buf_dsts[k], 0, BUF_SZ as u64))
                    .collect();
                assert!(copy_buffer_regions(&list, Some(&alist), &rb_buf_regions));

                // Execute and wait.
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).unwrap();
                fence.SetEventOnCompletion(fence_val, ev).unwrap();
                WaitForSingleObject(ev, INFINITE);

                // Verify exact byte equality on all 6 FSR CopyResources textures.
                for k in 0..N_FSR {
                    let mut p = std::ptr::null_mut();
                    rbs[k].Map(0, None, Some(&mut p)).unwrap();
                    let got = std::slice::from_raw_parts(p as *const u8, TEX_BYTES);
                    assert_eq!(got, &expected_tex[k][..], "{qname}: CopyResources texture #{k} byte mismatch");
                    rbs[k].Unmap(0, None);
                }
                // Verify exact byte equality on all 3 Texture->Texture CopyTextureRegions textures.
                for k in 0..3 {
                    let mut p = std::ptr::null_mut();
                    tt_rb[k].Map(0, None, Some(&mut p)).unwrap();
                    let got = std::slice::from_raw_parts(p as *const u8, TEX_BYTES);
                    assert_eq!(got, &expected_tex[k][..], "{qname}: CopyTextureRegions T2T #{k} byte mismatch");
                    tt_rb[k].Unmap(0, None);
                }
                // Verify exact byte equality on all 4 CopyBufferRegions buffers.
                for k in 0..N_BUF {
                    let mut p = std::ptr::null_mut();
                    buf_rbs[k].Map(0, None, Some(&mut p)).unwrap();
                    let got = std::slice::from_raw_parts(p as *const u8, BUF_SZ);
                    assert_eq!(
                        got,
                        &buf_expected[k * BUF_SZ..(k + 1) * BUF_SZ],
                        "{qname}: CopyBufferRegions buffer #{k} byte mismatch"
                    );
                    buf_rbs[k].Unmap(0, None);
                }

                let stage_errs = drain_iq(qname);
                eprintln!(
                    "  [{qname}] verified 6x CopyResources + 15x CopyTextureRegions + 8x CopyBufferRegions: {} debug errors",
                    stage_errs.len()
                );
                all_errors.extend(stage_errs);
            }

            // Verify Wave 4 (stream::card) edge cases on live RX 9070 XT with exact byte readback:
            //   Case 1: CopyTextureRegions B->T: SAME dest texture (mip 0=64x64, mip 1=32x32), read back sequentially
            //   Case 2: CopyTextureRegions T->B: SAME dest readback buffer (offset 0 and offset 16384), uploaded sequentially
            //   Case 3: CopyTextureRegions B->T: SAME src upload buffer, DIFFERENT dest textures (64x64 and 32x32)
            //   Case 4: CopyBufferRegions: SAME dest buffer at disjoint offsets (0..256 and 256..512)
            {
                let queue: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let alist = try_from_list(&list).unwrap();
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

                let mip0_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 64,
                        Height: 64,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let mip1_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 16384,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 32,
                        Height: 32,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let up_mip = make_buf(32768, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let mut mip_expected = vec![0u8; 32768];
                for (i, b) in mip_expected.iter_mut().enumerate() {
                    // Distinct per-row & per-byte pattern (non-256 periodic!).
                    *b = (((i as u32) ^ ((i as u32) >> 8).wrapping_mul(37)).wrapping_mul(13).wrapping_add(0x5A)) as u8;
                }
                let mut mp = std::ptr::null_mut();
                up_mip.Map(0, None, Some(&mut mp)).unwrap();
                std::ptr::copy_nonoverlapping(mip_expected.as_ptr(), mp as *mut u8, mip_expected.len());
                up_mip.Unmap(0, None);

                // Case 1: Batched B->T via copy_texture_regions() into SAME texture (mip 0=64x64 & mip 1=32x32),
                // verifying automatic explicit-box materialization fixes the Adrenalin mixed-size B->T quirk!
                let t_c1 = make_tex(64, 64, 2, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_c1_m0 = make_buf(16384, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_c1_m1 = make_buf(8192, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let c1_up = [
                    D3D12_TEXTURE_COPY_DESC::buffer_to_texture_whole(&up_mip, &t_c1, 0, mip0_fp),
                    D3D12_TEXTURE_COPY_DESC::buffer_to_texture_whole(&up_mip, &t_c1, 1, mip1_fp),
                ];
                assert!(copy_texture_regions(&list, Some(&alist), &c1_up));
                transition_many(&list, &[(&t_c1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let fp1_zero = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: mip1_fp.Footprint };
                assert!(copy_texture_regions(
                    &list,
                    Some(&alist),
                    &[
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c1_m0, &t_c1, 0, mip0_fp),
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c1_m1, &t_c1, 1, fp1_zero),
                    ],
                ));

                // Case 2: Batched T->T mixed-size (mip 0=64x64 & mip 1=32x32) into SAME dest texture t_c2,
                // then batched T->B into SAME readback buffer rb_c2 at disjoint offsets!
                let t_c2 = make_tex(64, 64, 2, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_c2 = make_buf(32768, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let c2_tt = [
                    D3D12_TEXTURE_COPY_DESC::texture_to_texture_whole(&t_c2, 0, &t_c1, 0),
                    D3D12_TEXTURE_COPY_DESC::texture_to_texture_whole(&t_c2, 1, &t_c1, 1),
                ];
                assert!(copy_texture_regions(&list, Some(&alist), &c2_tt));
                transition_many(&list, &[(&t_c2, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let c2_rb = [
                    D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c2, &t_c2, 0, mip0_fp),
                    D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c2, &t_c2, 1, mip1_fp),
                ];
                assert!(copy_texture_regions(&list, Some(&alist), &c2_rb));

                // Case 3: Batched B->T via copy_texture_regions() from SAME upload buffer into TWO DISTINCT
                // mixed-size textures (64x64 and 32x32).
                let t_c3a = make_tex(64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let t_c3b = make_tex(32, 32, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_c3a = make_buf(16384, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_c3b = make_buf(8192, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let c3_up = [
                    D3D12_TEXTURE_COPY_DESC::buffer_to_texture_whole(&up_mip, &t_c3a, 0, mip0_fp),
                    D3D12_TEXTURE_COPY_DESC::buffer_to_texture_whole(&up_mip, &t_c3b, 0, mip1_fp),
                ];
                assert!(copy_texture_regions(&list, Some(&alist), &c3_up));
                transition_many(
                    &list,
                    &[
                        (&t_c3a, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        (&t_c3b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ],
                );
                let c3_rb = [
                    D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c3a, &t_c3a, 0, mip0_fp),
                    D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&rb_c3b, &t_c3b, 0, fp1_zero),
                ];
                assert!(copy_texture_regions(&list, Some(&alist), &c3_rb));

                // Case 4: Same dest buffer, two non-overlapping offsets (0..256 and 256..512) in CopyBufferRegions!
                let b_src = make_buf(512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let b_dst = make_buf(512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                let b_rb = make_buf(512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let b_exp: Vec<u8> = (0..512).map(|i| ((i * 7 + 19) & 0xff) as u8).collect();
                let mut bp = std::ptr::null_mut();
                b_src.Map(0, None, Some(&mut bp)).unwrap();
                std::ptr::copy_nonoverlapping(b_exp.as_ptr(), bp as *mut u8, 512);
                b_src.Unmap(0, None);

                transition_many(&list, &[(&b_dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                assert!(copy_buffer_regions(
                    &list,
                    Some(&alist),
                    &[
                        BufferCopyRegion::new(&b_dst, 0, &b_src, 0, 256),
                        BufferCopyRegion::new(&b_dst, 256, &b_src, 256, 256),
                    ],
                ));
                transition_many(&list, &[(&b_dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&b_rb, 0, &b_dst, 0, 512);

                // Case 5: Shared-source CopyResources (2 distinct dst textures reading from 1 shared src texture,
                // covering aliased FSR input slots).
                let ss_d0 = make_tex(64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let ss_d1 = make_tex(64, 64, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
                let ss_rb0 = make_buf(16384, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let ss_rb1 = make_buf(16384, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                assert!(copy_resources(&list, Some(&alist), &[(&ss_d0, &t_c3a), (&ss_d1, &t_c3a)]));
                transition_many(
                    &list,
                    &[
                        (&ss_d0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        (&ss_d1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ],
                );
                assert!(copy_texture_regions(
                    &list,
                    Some(&alist),
                    &[
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&ss_rb0, &ss_d0, 0, mip0_fp),
                        D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&ss_rb1, &ss_d1, 0, mip0_fp),
                    ],
                ));

                // Case 6: BC7 64x64 full 7-mip chain (64x64 down to 1x1 sub-block mips!) via copy_texture_regions.
                let bc7_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 64,
                    DepthOrArraySize: 1,
                    MipLevels: 7,
                    Format: DXGI_FORMAT_BC7_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    ..Default::default()
                };
                let mut bc7_tex: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &bc7_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut bc7_tex,
                )
                .unwrap();
                let bc7_tex = bc7_tex.unwrap();
                let mut bc7_fps = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 7];
                let mut bc7_rows = [0u32; 7];
                let mut bc7_row_bytes = [0u64; 7];
                let mut bc7_total = 0u64;
                dev.GetCopyableFootprints(
                    &bc7_desc,
                    0,
                    7,
                    0,
                    Some(bc7_fps.as_mut_ptr()),
                    Some(bc7_rows.as_mut_ptr()),
                    Some(bc7_row_bytes.as_mut_ptr()),
                    Some(&mut bc7_total),
                );
                let bc7_up = make_buf(bc7_total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let bc7_rb = make_buf(bc7_total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                let mut bc7_exp = vec![0u8; bc7_total as usize];
                for (i, b) in bc7_exp.iter_mut().enumerate() {
                    *b = ((i as u32).wrapping_mul(29).wrapping_add(0xA3)) as u8;
                }
                let mut p = std::ptr::null_mut();
                bc7_up.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(bc7_exp.as_ptr(), p as *mut u8, bc7_exp.len());
                bc7_up.Unmap(0, None);
                let bc7_up_descs: Vec<_> = (0..7u32)
                    .map(|m| D3D12_TEXTURE_COPY_DESC::buffer_to_texture_whole(&bc7_up, &bc7_tex, m, bc7_fps[m as usize]))
                    .collect();
                assert!(copy_texture_regions(&list, Some(&alist), &bc7_up_descs));
                transition_many(&list, &[(&bc7_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let bc7_rb_descs: Vec<_> = (0..7u32)
                    .map(|m| D3D12_TEXTURE_COPY_DESC::texture_to_buffer_whole(&bc7_rb, &bc7_tex, m, bc7_fps[m as usize]))
                    .collect();
                assert!(copy_texture_regions(&list, Some(&alist), &bc7_rb_descs));

                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, 1).unwrap();
                fence.SetEventOnCompletion(1, ev).unwrap();
                WaitForSingleObject(ev, INFINITE);

                let check_m0 = |buf: &ID3D12Resource| -> bool {
                    let mut p = std::ptr::null_mut();
                    buf.Map(0, None, Some(&mut p)).unwrap();
                    let ok = std::slice::from_raw_parts(p as *const u8, 16384) == &mip_expected[..16384];
                    buf.Unmap(0, None);
                    ok
                };
                let check_m1 = |buf: &ID3D12Resource, base: usize| -> bool {
                    let mut p = std::ptr::null_mut();
                    buf.Map(0, None, Some(&mut p)).unwrap();
                    let s = std::slice::from_raw_parts(p as *const u8, base + 8192);
                    let ok = (0..32usize).all(|y| {
                        s[base + y * 256..base + y * 256 + 128]
                            == mip_expected[16384 + y * 256..16384 + y * 256 + 128]
                    });
                    buf.Unmap(0, None);
                    ok
                };
                let c1_m0 = check_m0(&rb_c1_m0);
                let c1_m1 = check_m1(&rb_c1_m1, 0);
                let c2_m0 = check_m0(&rb_c2);
                let c2_m1 = check_m1(&rb_c2, 16384);
                let c3_m0 = check_m0(&rb_c3a);
                let c3_m1 = check_m1(&rb_c3b, 0);
                let mut out_bp = std::ptr::null_mut();
                b_rb.Map(0, None, Some(&mut out_bp)).unwrap();
                let c4_ok = std::slice::from_raw_parts(out_bp as *const u8, 512) == &b_exp[..];
                b_rb.Unmap(0, None);
                let c5_ok = check_m0(&ss_rb0) && check_m0(&ss_rb1);
                let c6_ok = {
                    let mut bp2 = std::ptr::null_mut();
                    bc7_rb.Map(0, None, Some(&mut bp2)).unwrap();
                    let got = std::slice::from_raw_parts(bp2 as *const u8, bc7_total as usize);
                    let ok = (0..7usize).all(|m| {
                        let base = bc7_fps[m].Offset as usize;
                        let pitch = bc7_fps[m].Footprint.RowPitch as usize;
                        let rb = bc7_row_bytes[m] as usize;
                        (0..bc7_rows[m] as usize).all(|y| {
                            got[base + y * pitch..base + y * pitch + rb]
                                == bc7_exp[base + y * pitch..base + y * pitch + rb]
                        })
                    });
                    bc7_rb.Unmap(0, None);
                    ok
                };

                let wave4_errs = drain_iq("wave4_edge_cases");
                eprintln!(
                    "  [wave4 & fsr edge cases] C1(same-tex B->T): {c1_m0}/{c1_m1} | C2(mixed-sz T->T + same-buf T->B): {c2_m0}/{c2_m1} | C3(same-src diff-sz B->T): {c3_m0}/{c3_m1} | C4(same-dst buf): {c4_ok} | C5(shared-src CopyResources): {c5_ok} | C6(BC7 7-mip 64..1): {c6_ok} | debug_errs={}",
                    wave4_errs.len()
                );
                assert!(c1_m0 && c1_m1, "C1 same-tex multi-mip B->T byte mismatch");
                assert!(c2_m0 && c2_m1, "C2 mixed-sz T->T / same-buf T->B byte mismatch");
                assert!(c3_m0 && c3_m1, "C3 same-src diff-sz B->T byte mismatch");
                assert!(c4_ok, "C4 same-dst disjoint-offset CopyBufferRegions byte mismatch");
                assert!(c5_ok, "C5 shared-source CopyResources byte mismatch");
                assert!(c6_ok, "C6 BC7 7-mip 64x64..1x1 CopyTextureRegions byte mismatch");
                all_errors.extend(wave4_errs);
            }

            assert!(
                all_errors.is_empty(),
                "D3D12 Debug Layer reported {} errors:\n{}",
                all_errors.len(),
                all_errors.join("\n")
            );
            eprintln!(
                "async_copy_batch_debug_layer_on_card: PASS (0 debug layer errors, exact byte equality on DIRECT{})",
                if copy_queue_env_on() { " + COPY" } else { "; COPY safely gated off" }
            );
        }
    }
}
