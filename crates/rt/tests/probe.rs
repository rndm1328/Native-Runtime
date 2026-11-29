use windows::Win32::Graphics::{Direct3D::*, Direct3D12::*, Dxgi::*};

// Linked for the Agility SDK's two symbols (host's build.rs, VICTORY_AGILITY_SDK): this test names
// no crate of ours otherwise, and an unnamed dependency is not linked.
extern crate host;

#[test]
fn warp_ray_tracing_tier() {
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
        let d = a.GetDesc1().unwrap();
        assert!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        let mut dev: Option<ID3D12Device5> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
        let dev = dev.unwrap();
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &mut o5 as *mut _ as _, std::mem::size_of_val(&o5) as u32).unwrap();
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_HIGHEST_SHADER_MODEL };
        dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, std::mem::size_of_val(&sm) as u32).unwrap();
        eprintln!("warp: {} rt tier {:?} sm {:?}", String::from_utf16_lossy(&d.Description), o5.RaytracingTier, sm.HighestShaderModel);
    }
}
