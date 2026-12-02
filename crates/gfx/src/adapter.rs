use windows::core::{Interface, IUnknown, Result};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

struct AdapterInfo {
    index: u32,
    name: String,
    software: bool,
    dedicated_vram: u64,
}

// The caller supplies DXGI index order for an override and GPU preference order
// otherwise. Carry the successful probe's device through to the caller.
// When no explicit override is requested, prefer the eligible hardware adapter
// with the largest dedicated VRAM (breaking ties by DXGI high-performance rank)
// so a discrete GPU is never displaced by a small integrated GPU if Windows
// flips display preference order.
fn choose_adapter<'a, T>(
    candidates: impl Iterator<Item = (&'a AdapterInfo, Option<T>)>,
    requested: &str,
) -> Option<(u32, Option<T>)> {
    if !requested.is_empty() {
        return candidates
            .into_iter()
            .find(|(info, _)| !info.software && adapter_matches(requested, info.index, &info.name))
            .map(|(info, probe)| (info.index, probe));
    }
    let mut best: Option<(u64, u32, Option<T>)> = None;
    for (info, probe) in candidates {
        if info.software || probe.is_none() {
            continue;
        }
        if best.as_ref().is_none_or(|(best_vram, _, _)| info.dedicated_vram > *best_vram) {
            best = Some((info.dedicated_vram, info.index, probe));
        }
    }
    best.map(|(_, index, probe)| (index, probe))
}

pub(super) fn enhanced_barriers(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS12).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }
    .is_ok()
        && options.EnhancedBarriersSupported.as_bool()
        && device.cast::<ID3D12Device10>().is_ok()
}

fn create_on(adapter: Option<&IDXGIAdapter1>) -> Result<Option<ID3D12Device>> {
    let mut device = None;
    unsafe {
        match adapter {
            Some(adapter) => D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            None => D3D12CreateDevice(None::<&IUnknown>, D3D_FEATURE_LEVEL_12_0, &mut device)?,
        }
    }
    Ok(device)
}

pub(super) fn create_device() -> Result<Option<ID3D12Device>> {
    let requested = std::env::var("VICTORY_D3D12_ADAPTER").unwrap_or_default();
    let requested = requested.trim();
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) };
    let mut adapters = Vec::new();
    if let Ok(factory) = &factory {
        for index in 0.. {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
            let name = String::from_utf16_lossy(&desc.Description);
            let info = AdapterInfo {
                index,
                name: name.trim_end_matches('\0').to_owned(),
                software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
                    || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c),
                dedicated_vram: desc.DedicatedVideoMemory as u64,
            };
            adapters.push((info, adapter, desc));
        }
    }

    let (device, reason) = if !requested.is_empty() {
        factory?;
        let Some((index, _)) = choose_adapter(adapters.iter().map(|(info, _, _)| (info, None::<()>)), requested) else {
            return Err(windows::core::Error::new(
                DXGI_ERROR_NOT_FOUND,
                format!("VICTORY_D3D12_ADAPTER={requested} matched no hardware adapter"),
            ));
        };
        let (_, adapter, _) = adapters.iter().find(|(info, _, _)| info.index == index).unwrap();
        (super::step("D3D12CreateDevice on the requested adapter", || create_on(Some(adapter)))?, "VICTORY_D3D12_ADAPTER")
    } else {
        let preferred = factory.and_then(|factory| factory.cast::<IDXGIFactory6>()).ok();
        let mut rank = 0;
        let in_preference_order = std::iter::from_fn(|| {
            let factory = preferred.as_ref()?;
            let adapter = unsafe {
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(rank, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            }.ok()?;
            rank += 1;
            Some(adapter)
        });
        let candidates = in_preference_order.filter_map(|adapter| {
            let luid = unsafe { adapter.GetDesc1() }.ok()?.AdapterLuid;
            let (info, _, _) = adapters.iter().find(|(_, _, desc)| same_luid(desc.AdapterLuid, luid))?;
            let device = if info.software {
                None
            } else {
                create_on(Some(&adapter)).ok().flatten().filter(enhanced_barriers)
            };
            Some((info, device))
        });
        match choose_adapter(candidates, "") {
            Some((_, device)) => (device, "high-performance"),
            None => (super::step("D3D12CreateDevice on the default adapter", || create_on(None))?, "default"),
        }
    };

    let selected = device.as_ref().map(|device| unsafe { device.GetAdapterLuid() });
    let mut logged_selection = false;
    for (info, _, desc) in &adapters {
        let choice = if selected.is_some_and(|luid| same_luid(luid, desc.AdapterLuid)) {
            logged_selection = true;
            format!("; chosen by {reason}")
        } else {
            String::new()
        };
        host::log!(
            "gfx: device step: adapter {} \"{}\" (vendor 0x{:04x}, device 0x{:04x}, dedicated MB {}, shared MB {}{})",
            info.index, info.name, desc.VendorId, desc.DeviceId,
            desc.DedicatedVideoMemory >> 20, desc.SharedSystemMemory >> 20, choice,
        );
    }
    if selected.is_some() && !logged_selection {
        host::log!("gfx: device step: DXGI adapter description unavailable; chosen by {reason}");
    }
    Ok(device)
}

/// Quietly creates a temporary device on the exact adapter `create_device()` would select
/// (honoring `VICTORY_D3D12_ADAPTER` and `DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE`) for preflight
/// and `--gpu-info` probing without emitting runtime boot logs.
pub(super) fn create_probe_device() -> Option<ID3D12Device> {
    let requested = std::env::var("VICTORY_D3D12_ADAPTER").unwrap_or_default();
    let requested = requested.trim();
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok()?;
    let mut adapters = Vec::new();
    for index in 0.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
        let name = String::from_utf16_lossy(&desc.Description);
        let info = AdapterInfo {
            index,
            name: name.trim_end_matches('\0').to_owned(),
            software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
                || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c),
            dedicated_vram: desc.DedicatedVideoMemory as u64,
        };
        adapters.push((info, adapter, desc));
    }
    if !requested.is_empty() {
        let (index, _) = choose_adapter(adapters.iter().map(|(info, _, _)| (info, None::<()>)), requested)?;
        let (_, adapter, _) = adapters.iter().find(|(info, _, _)| info.index == index)?;
        return create_on(Some(adapter)).ok().flatten();
    }
    if let Ok(preferred) = factory.cast::<IDXGIFactory6>() {
        let mut rank = 0;
        let in_order = std::iter::from_fn(|| {
            let adapter = unsafe {
                preferred.EnumAdapterByGpuPreference::<IDXGIAdapter1>(rank, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            }
            .ok()?;
            rank += 1;
            Some(adapter)
        });
        let candidates = in_order.filter_map(|adapter| {
            let luid = unsafe { adapter.GetDesc1() }.ok()?.AdapterLuid;
            let (info, _, _) = adapters.iter().find(|(_, _, desc)| same_luid(desc.AdapterLuid, luid))?;
            let dev = if info.software {
                None
            } else {
                create_on(Some(&adapter)).ok().flatten().filter(enhanced_barriers)
            };
            Some((info, dev))
        });
        if let Some((_, Some(dev))) = choose_adapter(candidates, "") {
            return Some(dev);
        }
    }
    // Fallback: first non-software adapter even if it lacks enhanced barriers so preflight can report why.
    if let Some((_, adapter, _)) = adapters.iter().find(|(info, _, _)| !info.software) {
        if let Some(dev) = create_on(Some(adapter)).ok().flatten() {
            return Some(dev);
        }
    }
    create_on(None).ok().flatten()
}

fn same_luid(a: windows::Win32::Foundation::LUID, b: windows::Win32::Foundation::LUID) -> bool {
    a.LowPart == b.LowPart && a.HighPart == b.HighPart
}

#[cfg(test)]
mod tests {
    use super::{choose_adapter, AdapterInfo};

    fn adapter(index: u32, name: &str, software: bool) -> AdapterInfo {
        AdapterInfo { index, name: name.into(), software, dedicated_vram: 0 }
    }

    #[test]
    fn prefers_discrete_gpu_over_small_igpu_even_if_ranked_first() {
        let igpu = AdapterInfo { index: 0, name: "AMD Radeon(TM) Graphics".into(), software: false, dedicated_vram: 485 << 20 };
        let dgpu = AdapterInfo { index: 1, name: "AMD Radeon RX 9070 XT".into(), software: false, dedicated_vram: 16191 << 20 };
        let candidates = [(&igpu, Some(())), (&dgpu, Some(()))];
        assert_eq!(choose_adapter(candidates.into_iter(), ""), Some((1, Some(()))));
        assert_eq!(choose_adapter(candidates.into_iter(), "0"), Some((0, Some(()))));
    }

    #[test]
    fn prefers_the_first_eligible_adapter_in_performance_order() {
        let dxgi = [adapter(0, "Intel Iris Xe", false), adapter(1, "NVIDIA RTX 3070 Ti", false)];
        let high_performance = [(&dxgi[1], Some(())), (&dxgi[0], Some(()))];
        assert_eq!(choose_adapter(high_performance.into_iter(), ""), Some((1, Some(()))));
        let only_discrete_supports_barriers = [(&dxgi[0], None), (&dxgi[1], Some(()))];
        assert_eq!(choose_adapter(only_discrete_supports_barriers.into_iter(), ""), Some((1, Some(()))));
    }

    #[test]
    fn skips_software_even_when_it_supports_barriers_or_matches_the_override() {
        let warp = adapter(0, "Microsoft WARP", true);
        let gpu = adapter(1, "GPU", false);
        let candidates = [(&warp, Some(())), (&gpu, Some(()))];
        assert_eq!(choose_adapter(candidates.into_iter(), ""), Some((1, Some(()))));
        assert_eq!(choose_adapter(candidates.into_iter(), "0"), None);
    }

    #[test]
    fn explicit_index_and_name_take_priority_over_capabilities() {
        let intel = adapter(0, "Intel Iris Xe", false);
        let nvidia = adapter(1, "NVIDIA RTX 3070 Ti", false);
        let candidates = [(&intel, None), (&nvidia, Some(()))];
        assert_eq!(choose_adapter(candidates.into_iter(), "0"), Some((0, None)));
        assert_eq!(choose_adapter(candidates.into_iter(), "iRiS"), Some((0, None)));
        assert_eq!(choose_adapter(candidates.into_iter(), "missing"), None);
    }

    #[test]
    fn falls_back_to_default_when_no_hardware_supports_barriers() {
        let intel = adapter(0, "Intel Iris Xe", false);
        let warp = adapter(1, "Microsoft WARP", true);
        let candidates = [(&intel, None), (&warp, Some(()))];
        assert_eq!(choose_adapter(candidates.into_iter(), ""), None);
    }
}

/// `VICTORY_D3D12_ADAPTER`: a DXGI index, or a part of the adapter's name (any case). The same
/// rule as xlate's own copy in `emit/host.rs` (kept apart so xlate's source, and every engine
/// cache made from it, is untouched).
fn adapter_matches(requested: &str, index: u32, name: &str) -> bool {
    if let Ok(wanted) = requested.parse::<u32>() {
        wanted == index
    } else {
        !requested.is_empty() && name.to_lowercase().contains(&requested.to_lowercase())
    }
}
