//! The card contract (diag and test builds; `VICTORY_CONTRACTS=0` off) and GPU capability
//! probing shared with preflight (`victory-setup-amd --check` / `--gpu-info` and
//! `victory-native-amd`). Verifies both hardware D3D12 requirements and compatibility between the
//! active GPU (AMD RDNA vs NVIDIA vs Intel) and the offline shader cache's `max_wave` / `rdna`
//! translation settings.

use std::ffi::c_void;
use windows::core::{Interface, BOOL};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};
use windows::Win32::Graphics::Dxgi::*;

/// DirectX 12 Agility SDK 1.618–1.621 retail feature enum values (`d3d12.h`), not yet exposed
/// in `windows 0.62.2`.
pub(crate) const D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);
pub(crate) const D3D12_FEATURE_ASYNC_COMMANDS: D3D12_FEATURE = D3D12_FEATURE(63);
pub(crate) const D3D12_FEATURE_D3D12_OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
pub(crate) const D3D12_FEATURE_UAV_OF_DEPTH_STENCIL: D3D12_FEATURE = D3D12_FEATURE(81);

/// DirectX 12 Agility SDK retail `D3D12_FEATURE_DATA_TIGHT_ALIGNMENT` (`d3d12.h`).
/// `support_tier`: `0` = NOT_SUPPORTED, `1` = TIER_1.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct D3D12FeatureDataTightAlignment {
    pub support_tier: u32,
}

/// DirectX 12 Agility SDK retail `D3D12_FEATURE_DATA_ASYNC_COMMANDS` (`d3d12.h`).
/// `impl_kind`: `0` = NOT_SUPPORTED, `1` = FALLBACK, `2` = NATIVE.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct D3D12FeatureDataAsyncCommands {
    pub impl_kind: u32,
}

/// DirectX 12 Agility SDK retail `D3D12_FEATURE_DATA_D3D12_OPTIONS22` (`d3d12.h`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct D3D12FeatureDataOptions22 {
    pub shader_execution_reordering_actually_reorders: BOOL,
    pub create_byte_offset_views_supported: BOOL,
    pub max_1d_dispatch_size: u32,
    pub max_1d_dispatch_mesh_size: u32,
}

/// DirectX 12 Agility SDK 1.621.0 retail `D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL` (`d3d12.h`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct D3D12FeatureDataUavOfDepthStencil {
    pub uav_of_depth_stencil_supported: BOOL,
    pub d32s8_interleaved: BOOL,
}

static UNMET: host::Counter = host::Counter::new("gfx: card contract: assumptions the card does not meet (named in the log)");

/// Hardware capabilities of the selected Direct3D 12 adapter.
#[derive(Debug, Clone)]
pub struct GpuCaps {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_vram_mb: u64,
    pub shader_model: u32,
    pub resource_binding_tier: u32,
    pub tiled_resources_tier: u32,
    pub root_sig_version: u32,
    pub enhanced_barriers: bool,
    pub mesh_shader_tier: u32,
    pub raytracing_tier: u32,
    pub wave_ops: bool,
    pub wave_lane_min: u32,
    pub wave_lane_max: u32,
    pub native_16bit_ops: bool,
    pub typed_uav_loads: bool,
    pub gpu_upload_heap: bool,
    pub max_view_heap: u32,
    pub uav_of_depth_stencil: bool,
    pub d32s8_interleaved: bool,
    /// True when `uav_of_depth_stencil && !d32s8_interleaved` AND `D3D12_FEATURE_FORMAT_SUPPORT`
    /// reports `D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW` for both
    /// `R32_FLOAT_X8X24_TYPELESS` (plane 0) and `X32_TYPELESS_G8X24_UINT` (plane 1).
    pub uav_of_d32s8_planar: bool,
    /// `D3D12_FEATURE_ASYNC_COMMANDS` (63): `0` = not supported, `1` = fallback, `2` = native.
    pub async_commands_impl: u32,
    /// `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT` (54): `0` = not supported, `1` = tier 1.
    pub tight_alignment_tier: u32,
    /// `D3D12_FEATURE_D3D12_OPTIONS22` (65): `CreateByteOffsetViewsSupported`.
    pub byte_offset_views: bool,
    /// `D3D12_FEATURE_D3D12_OPTIONS22` (65): `ShaderExecutionReorderingActuallyReorders`.
    pub ser_actually_reorders: bool,
}

impl GpuCaps {
    pub fn is_amd(&self) -> bool {
        self.vendor_id == 0x1002
    }

    pub fn is_nvidia(&self) -> bool {
        self.vendor_id == 0x10DE
    }

    pub fn vendor_name(&self) -> &'static str {
        match self.vendor_id {
            0x1002 => "AMD",
            0x10DE => "NVIDIA",
            0x8086 => "Intel",
            0x1414 => "Microsoft",
            _ => "Other",
        }
    }

    /// Recommended `--max-wave` for `xlate build` on this GPU (`64` on AMD RDNA with 64-lane
    /// waves, `32` on NVIDIA / Intel / 32-lane GPUs).
    pub fn recommended_max_wave(&self) -> u32 {
        if self.is_amd() && self.wave_lane_max >= 64 {
            64
        } else {
            32
        }
    }

    /// Recommended `--rdna` flag for `xlate build` (`true` on AMD GPUs only).
    pub fn recommended_rdna(&self) -> bool {
        self.is_amd()
    }

    /// Returns any missing hardware D3D12 requirements (e.g., Pascal/GTX 10 lacks Mesh Shaders Tier 1).
    pub fn missing_hardware_features(&self) -> Vec<String> {
        let mut bad = Vec::new();
        if self.shader_model < D3D_SHADER_MODEL_6_6.0 as u32 {
            bad.push(format!("Shader Model 6.6 (GPU reports {:#x})", self.shader_model));
        }
        if self.resource_binding_tier < 3 {
            bad.push(format!("Resource Binding Tier 3 (GPU reports Tier {})", self.resource_binding_tier));
        }
        if !self.enhanced_barriers {
            bad.push("Enhanced Barriers (ID3D12Device10; Windows 10 requires DirectX 12 Agility SDK)".into());
        }
        if self.mesh_shader_tier < D3D12_MESH_SHADER_TIER_1.0 as u32 {
            bad.push("Mesh Shaders Tier 1 (requires NVIDIA Turing/RTX 20+/GTX 16+ or AMD RDNA 2+)".into());
        }
        if !self.wave_ops || self.wave_lane_max < 32 {
            bad.push(format!("Wave Operations >= 32 lanes (GPU reports {}..{})", self.wave_lane_min, self.wave_lane_max));
        }
        if !self.typed_uav_loads {
            bad.push("Typed UAV loads of additional formats".into());
        }
        bad
    }

    /// Validates an engine shader cache's `index.tsv` line-1 marker against this GPU's hardware
    /// wave width, vendor RDNA support, and native 16-bit shader op support.
    pub fn supports_cache_marker(&self, marker: &str) -> Result<(), String> {
        let field = |name: &str| marker.split('\t').find_map(|f| f.strip_prefix(name)?.strip_prefix('='));
        let rec_wave = self.recommended_max_wave();
        let rec_rdna_flag = if self.recommended_rdna() { "" } else { " -Rdna:$false" };
        let rebuild_hint = format!(
            ".\\scripts\\build-cache.ps1 -MaxWave {rec_wave}{rec_rdna_flag} -RtFastMiss"
        );

        if let Some(mw) = field("max_wave").and_then(|v| v.parse::<u32>().ok()) {
            if mw > self.wave_lane_max && self.wave_lane_max > 0 {
                return Err(format!(
                    "shader cache was built for max_wave={mw}, but {} ({}) only supports up to {}-lane waves (WaveSize({mw}) fails pipeline creation); rebuild with {rebuild_hint}",
                    self.name,
                    self.vendor_name(),
                    self.wave_lane_max,
                ));
            }
        }
        if let Some(rdna) = field("rdna").and_then(|v| v.parse::<u32>().ok()) {
            if rdna != 0 && !self.is_amd() {
                return Err(format!(
                    "shader cache was built with AMD RDNA float/half mode (rdna={rdna}), which is incompatible with non-AMD GPU {} ({}); rebuild with {rebuild_hint}",
                    self.name,
                    self.vendor_name(),
                ));
            }
            // Bit 16 (xlate::emit::rdna::F16) emits native SM 6.6 `half` arithmetic.
            if (rdna & 16) != 0 && !self.native_16bit_ops {
                return Err(format!(
                    "shader cache uses native 16-bit float ops (rdna={rdna}), but {} does not support Native16BitShaderOpsSupported; rebuild with {rebuild_hint}",
                    self.name,
                ));
            }
        }
        Ok(())
    }
}

fn ask<T: Default>(dev: &ID3D12Device, f: D3D12_FEATURE, mut t: T) -> Option<T> {
    unsafe { dev.CheckFeatureSupport(f, &mut t as *mut T as *mut c_void, std::mem::size_of::<T>() as u32) }.ok().map(|_| t)
}

/// Queries all relevant capabilities of `dev`.
pub(crate) fn query(dev: &ID3D12Device) -> GpuCaps {
    let o = ask(dev, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS::default()).unwrap_or_default();
    let o1 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1::default()).unwrap_or_default();
    let o4 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_DATA_D3D12_OPTIONS4::default()).unwrap_or_default();
    let o5 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5::default()).unwrap_or_default();
    let o7 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7::default()).unwrap_or_default();
    let o12 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS12::default()).unwrap_or_default();
    let o16 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16::default());
    let o19 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS19::default());
    let uav_ds = ask(dev, D3D12_FEATURE_UAV_OF_DEPTH_STENCIL, D3D12FeatureDataUavOfDepthStencil::default());
    let (uav_of_depth_stencil, d32s8_interleaved) = uav_ds.map_or((false, false), |u| {
        (u.uav_of_depth_stencil_supported.as_bool(), u.d32s8_interleaved.as_bool())
    });
    let fmt_typed_uav = |fmt: DXGI_FORMAT| -> bool {
        ask(
            dev,
            D3D12_FEATURE_FORMAT_SUPPORT,
            D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: fmt, ..Default::default() },
        )
        .is_some_and(|fs| fs.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0)
    };
    let uav_of_d32s8_planar = uav_of_depth_stencil
        && !d32s8_interleaved
        && fmt_typed_uav(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        && fmt_typed_uav(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT);
    let async_commands_impl = ask(dev, D3D12_FEATURE_ASYNC_COMMANDS, D3D12FeatureDataAsyncCommands::default())
        .map_or(0, |a| a.impl_kind);
    let tight_alignment_tier = ask(dev, D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT, D3D12FeatureDataTightAlignment::default())
        .map_or(0, |t| t.support_tier);
    let o22 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS22, D3D12FeatureDataOptions22::default());
    let (byte_offset_views, ser_actually_reorders) = o22.map_or((false, false), |x| {
        (
            x.create_byte_offset_views_supported.as_bool(),
            x.shader_execution_reordering_actually_reorders.as_bool(),
        )
    });
    let sm = ask(dev, D3D12_FEATURE_SHADER_MODEL, D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_8 })
        .or_else(|| ask(dev, D3D12_FEATURE_SHADER_MODEL, D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 }))
        .map_or(0, |s| s.HighestShaderModel.0 as u32);
    let rs = ask(dev, D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_DATA_ROOT_SIGNATURE { HighestVersion: D3D_ROOT_SIGNATURE_VERSION_1_1 })
        .map_or(0, |r| r.HighestVersion.0 as u32);

    let (name, vendor_id, device_id, dedicated_vram_mb) = (|| -> Option<(String, u32, u32, u64)> {
        let f: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok()?;
        let a: IDXGIAdapter1 = unsafe { f.EnumAdapterByLuid(dev.GetAdapterLuid()) }.ok()?;
        let d = unsafe { a.GetDesc1() }.ok()?;
        let n = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_owned();
        Some((n, d.VendorId, d.DeviceId, (d.DedicatedVideoMemory as u64) >> 20))
    })()
    .unwrap_or_else(|| ("Unknown GPU".into(), 0, 0, 0));

    let enhanced_barriers = o12.EnhancedBarriersSupported.as_bool() && dev.cast::<ID3D12Device10>().is_ok();

    GpuCaps {
        name,
        vendor_id,
        device_id,
        dedicated_vram_mb,
        shader_model: sm,
        resource_binding_tier: o.ResourceBindingTier.0 as u32,
        tiled_resources_tier: o.TiledResourcesTier.0 as u32,
        root_sig_version: rs,
        enhanced_barriers,
        mesh_shader_tier: o7.MeshShaderTier.0 as u32,
        raytracing_tier: o5.RaytracingTier.0 as u32,
        wave_ops: o1.WaveOps.as_bool(),
        wave_lane_min: o1.WaveLaneCountMin,
        wave_lane_max: o1.WaveLaneCountMax,
        native_16bit_ops: o4.Native16BitShaderOpsSupported.as_bool(),
        typed_uav_loads: o.TypedUAVLoadAdditionalFormats.as_bool(),
        gpu_upload_heap: o16.is_some_and(|x| x.GPUUploadHeapSupported.as_bool()),
        max_view_heap: o19.map_or(0, |x| x.MaxViewDescriptorHeapSize),
        uav_of_depth_stencil,
        d32s8_interleaved,
        uav_of_d32s8_planar,
        async_commands_impl,
        tight_alignment_tier,
        byte_offset_views,
        ser_actually_reorders,
    }
}

/// Probes the selected hardware D3D12 adapter's capabilities cleanly (used by preflight & `--gpu-info`).
pub fn probe_gpu() -> Option<GpuCaps> {
    let dev = crate::adapter::create_probe_device()?;
    Some(query(&dev))
}

/// One assumption: met or named.
fn need(what: &str, needs: impl std::fmt::Display, gives: impl std::fmt::Display, met: bool) {
    if !met {
        UNMET.hit();
        host::log!("gfx: card contract: {what} needs {needs}, the card gives {gives}");
    }
}

pub(crate) fn check(dev: &ID3D12Device) {
    let caps = query(dev);
    crate::twin::set_native_depth_uav_caps(
        caps.uav_of_depth_stencil,
        caps.d32s8_interleaved,
        caps.uav_of_d32s8_planar,
    );
    host::log!(
        "gfx: agility features: uav_of_depth_stencil={} (d32s8_interleaved={}, d32s8_planar_uav={}), async_commands={} ({}), tight_alignment_tier={}, byte_offset_views={}, ser_reorders={}",
        caps.uav_of_depth_stencil,
        caps.d32s8_interleaved,
        caps.uav_of_d32s8_planar,
        caps.async_commands_impl,
        match caps.async_commands_impl {
            2 => "native",
            1 => "fallback",
            _ => "none",
        },
        caps.tight_alignment_tier,
        caps.byte_offset_views,
        caps.ser_actually_reorders,
    );
    if crate::twin::native_depth_uav_env_on() {
        host::log!(
            "gfx: VICTORY_NATIVE_DEPTH_UAV=1: UAVOfDepthStencilSupported={}, D32S8Interleaved={}, D32S8PlanarTypedUAV={} -> {}",
            caps.uav_of_depth_stencil,
            caps.d32s8_interleaved,
            caps.uav_of_d32s8_planar,
            if caps.uav_of_depth_stencil {
                if caps.uav_of_d32s8_planar {
                    "native depth/stencil UAVs active (D16/D32/D32S8)"
                } else {
                    "native depth UAVs active for D16/D32 (D32S8 falling back to colour twins)"
                }
            } else {
                "not supported on active runtime/driver; falling back to colour twins"
            },
        );
    }
    // Hard check: in real runs with engine shaders enabled, refuse a cache compiled for wider
    // waves (e.g. max_wave=64 on a 32-lane NVIDIA GPU) or AMD RDNA float mode on non-AMD hardware.
    if !cfg!(test) && crate::engine::on() {
        let index = host::paths::engine_cache_dir().join("shader").join("index.tsv");
        if let Ok(text) = std::fs::read_to_string(&index) {
            if let Some(first) = text.lines().next() {
                if let Err(msg) = caps.supports_cache_marker(first) {
                    host::log!("gfx: {msg}");
                    host::stop!("gfx: shader cache does not match this GPU's wave width or vendor (rebuild with scripts/build-cache.ps1)");
                }
            }
        }
    }
    if !crate::engine::contract::on() {
        return;
    }
    let o = ask(dev, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS::default()).unwrap_or_default();
    let o1 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1::default()).unwrap_or_default();
    let o16 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16::default());
    let o19 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS19::default());

    // The translated programs: shader model 6.6 (heap-indexed views and samplers, engine.rs's
    // profiles) on resource binding tier 3 with root signature 1.1.
    need("shader model (the translated programs' profile)", "6.6 (0x66)", format!("{:#x}", caps.shader_model), caps.shader_model >= D3D_SHADER_MODEL_6_6.0 as u32);
    need("resource binding tier (heap-indexed views)", 3, caps.resource_binding_tier, caps.resource_binding_tier >= 3);
    need("root signature version", "1.1 (2)", caps.root_sig_version, caps.root_sig_version >= D3D_ROOT_SIGNATURE_VERSION_1_1.0 as u32);
    // The game's layouts and gfx's barriers.
    need("enhanced barriers", true, caps.enhanced_barriers, caps.enhanced_barriers);
    // Lane G's mesh programs: tier 1's limits (256 vertices, 256 primitives, 32 KiB of outputs,
    // 128 threads a group) are what meshfit sizes to.
    need("mesh shader tier (lane G's 256/256/32 KiB/128-thread groups)", 1, caps.mesh_shader_tier, caps.mesh_shader_tier >= D3D12_MESH_SHADER_TIER_1.0 as u32);
    // Native ray tracing (rt): inline ray queries are tier 1.1.
    need("ray tracing tier (inline queries)", "1.1 (11)", caps.raytracing_tier, caps.raytracing_tier >= D3D12_RAYTRACING_TIER_1_1.0 as u32);
    // Lane H's wave forms: console wave64 programs run as 32- or 64-lane host waves.
    need("wave operations", true, caps.wave_ops, caps.wave_ops);
    need("host wave width (lane H's wave32/wave64 forms)", "32 or 64", format!("{}..{}", caps.wave_lane_min, caps.wave_lane_max), caps.wave_lane_min >= 32 && caps.wave_lane_max <= 64 || [32, 64].contains(&caps.wave_lane_min));
    // Typed unordered loads of formats past R32 (the console loads any typed UAV).
    need("typed UAV loads of additional formats", true, caps.typed_uav_loads, caps.typed_uav_loads);
    // gfx's view heap: views.rs sizes it from OPTIONS19 (or a probe) and assumes 1,000,000 at
    // least (the game's ring folds onto what there is; the fold's line names the game's need).
    let views = caps.max_view_heap;
    need("shader-visible view heap", "1,000,000 slots", views, views == 0 || views >= 1_000_000);
    host::log!(
        "gfx: card contract: asked: shader model {:#x}, binding tier {}, tiled tier {}, root signature {}, enhanced barriers {}, mesh tier {}, ray tracing tier {}, waves {} ({}..{} lanes, {} in all), int64 ops {}, native 16-bit ops {}, typed UAV loads {}, GPU upload heaps {}, view heap {views}, sampler heap {}, uav_of_depth_stencil {} (d32s8_interleaved {}, d32s8_planar_uav {})",
        caps.shader_model,
        caps.resource_binding_tier,
        o.TiledResourcesTier.0,
        caps.root_sig_version,
        caps.enhanced_barriers,
        caps.mesh_shader_tier,
        caps.raytracing_tier,
        caps.wave_ops,
        caps.wave_lane_min,
        caps.wave_lane_max,
        o1.TotalLaneCount,
        o1.Int64ShaderOps.as_bool(),
        caps.native_16bit_ops,
        caps.typed_uav_loads,
        o16.map_or("not said".to_string(), |o| o.GPUUploadHeapSupported.as_bool().to_string()),
        o19.map_or("not said".to_string(), |o| o.MaxSamplerDescriptorHeapSize.to_string()),
        caps.uav_of_depth_stencil,
        caps.d32s8_interleaved,
        caps.uav_of_d32s8_planar,
    );
}

/// The game's view table against the host heap (views.rs): its slots fit, or the ring folds.
pub(crate) fn view_table(game_slots: usize, host: u32) {
    if crate::engine::contract::on() {
        need("the game's view table", format!("{game_slots} host slots to map one to one"), format!("{host} (the ring folds onto whole chunks)"), game_slots <= host as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(name: &str, vendor_id: u32, max_wave: u32, native_16bit_ops: bool, mesh_tier: u32) -> GpuCaps {
        GpuCaps {
            name: name.into(),
            vendor_id,
            device_id: 0x1234,
            dedicated_vram_mb: 16384,
            shader_model: 0x66,
            resource_binding_tier: 3,
            tiled_resources_tier: 4,
            root_sig_version: 2,
            enhanced_barriers: true,
            mesh_shader_tier: mesh_tier,
            raytracing_tier: 11,
            wave_ops: true,
            wave_lane_min: 32,
            wave_lane_max: max_wave,
            native_16bit_ops,
            typed_uav_loads: true,
            gpu_upload_heap: true,
            max_view_heap: 1_000_000,
            uav_of_depth_stencil: false,
            d32s8_interleaved: false,
            uav_of_d32s8_planar: false,
            async_commands_impl: 0,
            tight_alignment_tier: 0,
            byte_offset_views: false,
            ser_actually_reorders: false,
        }
    }

    #[test]
    fn agility_1621_feature_struct_layouts() {
        assert_eq!(D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT, D3D12_FEATURE(54));
        assert_eq!(std::mem::size_of::<D3D12FeatureDataTightAlignment>(), 4);
        assert_eq!(D3D12_FEATURE_ASYNC_COMMANDS, D3D12_FEATURE(63));
        assert_eq!(std::mem::size_of::<D3D12FeatureDataAsyncCommands>(), 4);
        assert_eq!(D3D12_FEATURE_D3D12_OPTIONS22, D3D12_FEATURE(65));
        assert_eq!(std::mem::size_of::<D3D12FeatureDataOptions22>(), 16);
        assert_eq!(std::mem::offset_of!(D3D12FeatureDataOptions22, create_byte_offset_views_supported), 4);
        assert_eq!(std::mem::offset_of!(D3D12FeatureDataOptions22, max_1d_dispatch_size), 8);
        assert_eq!(std::mem::offset_of!(D3D12FeatureDataOptions22, max_1d_dispatch_mesh_size), 12);
        assert_eq!(D3D12_FEATURE_UAV_OF_DEPTH_STENCIL, D3D12_FEATURE(81));
        assert_eq!(std::mem::size_of::<D3D12FeatureDataUavOfDepthStencil>(), 8);
        assert_eq!(std::mem::align_of::<D3D12FeatureDataUavOfDepthStencil>(), 4);
        assert_eq!(std::mem::offset_of!(D3D12FeatureDataUavOfDepthStencil, uav_of_depth_stencil_supported), 0);
        assert_eq!(std::mem::offset_of!(D3D12FeatureDataUavOfDepthStencil, d32s8_interleaved), 4);
    }

    #[test]
    fn nvidia_rejects_wave64_and_rdna_caches_while_accepting_wave32_portable() {
        let tier1 = D3D12_MESH_SHADER_TIER_1.0 as u32;
        let nv = caps("NVIDIA GeForce RTX 4080", 0x10DE, 32, true, tier1);
        assert!(!nv.is_amd() && nv.is_nvidia());
        assert_eq!(nv.recommended_max_wave(), 32);
        assert!(!nv.recommended_rdna());
        assert!(nv.missing_hardware_features().is_empty());

        let amd_cache = "engine=container\truntime=native-runtime-amd\txlate=2\tmax_wave=64\trdna=31\tslot_remap=1";
        let err_wave = nv.supports_cache_marker(amd_cache).unwrap_err();
        assert!(err_wave.contains("max_wave=64") && err_wave.contains("-MaxWave 32 -Rdna:$false"));

        let rdna_only = "engine=container\truntime=native-runtime-amd\txlate=2\tmax_wave=32\trdna=31\tslot_remap=1";
        let err_rdna = nv.supports_cache_marker(rdna_only).unwrap_err();
        assert!(err_rdna.contains("rdna=31") && err_rdna.contains("NVIDIA"));

        let nv_cache = "engine=container\truntime=native-runtime-amd\txlate=2\tmax_wave=32\trdna=0\tslot_remap=1";
        assert!(nv.supports_cache_marker(nv_cache).is_ok());
    }

    #[test]
    fn amd_rdna_accepts_both_wave64_and_portable_and_rejects_f16_without_hw_support() {
        let tier1 = D3D12_MESH_SHADER_TIER_1.0 as u32;
        let amd = caps("AMD Radeon RX 9070 XT", 0x1002, 64, true, tier1);
        assert!(amd.is_amd());
        assert_eq!(amd.recommended_max_wave(), 64);
        assert!(amd.recommended_rdna());
        assert!(amd.missing_hardware_features().is_empty());
        let amd_cache = "engine=container\truntime=native-runtime-amd\txlate=2\tmax_wave=64\trdna=31\tslot_remap=1";
        assert!(amd.supports_cache_marker(amd_cache).is_ok());

        let no_f16 = caps("Older AMD GPU", 0x1002, 64, false, tier1);
        assert!(no_f16.supports_cache_marker(amd_cache).unwrap_err().contains("Native16BitShaderOpsSupported"));
        assert!(no_f16.supports_cache_marker("engine=container\truntime=native-runtime-amd\txlate=2\tmax_wave=64\trdna=15\tslot_remap=1").is_ok());

        let pascal = caps("NVIDIA GeForce GTX 1080", 0x10DE, 32, false, 0);
        let missing = pascal.missing_hardware_features();
        assert!(missing.iter().any(|m| m.contains("Mesh Shaders Tier 1")));
    }
}
