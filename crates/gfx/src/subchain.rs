//! A view of the chain from a texture's most-detailed resident level (lane I1: the game's view
//! maker describes a partially resident 2D texture from level m: width >> m, height >> m,
//! levels - m, at the texture's own base). Stream keeps one card texture for both descriptions
//! where their levels are the same bytes (`stream::card::sub_chain`); the view made over that
//! texture then starts m levels in, as the game's view of the smaller description starts at
//! its own level 0.

use windows::Win32::Graphics::Direct3D12::*;

/// The level m at which description `r` (what the game says lies at the address) starts in
/// the texture `t` (the card texture at the address): Some(0) for the texture itself, Some(m)
/// for the 2D chain from m (same slices, width and height `>> m`), None otherwise.
pub(crate) fn first_level(t: &D3D12_RESOURCE_DESC, r: &D3D12_RESOURCE_DESC) -> Option<u32> {
    if t.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || r.Dimension != t.Dimension || r.DepthOrArraySize != t.DepthOrArraySize {
        return None;
    }
    (0..t.MipLevels.max(1) as u32).find(|&m| (t.Width >> m).max(1) == r.Width && (t.Height >> m).max(1) == r.Height)
}

/// `v`, a view of the chain from level `m`, as a view of the whole texture: its most-detailed
/// level and its level clamp `m` further in (2D and 2D-array views; others as they are).
pub(crate) fn shift(v: &D3D12_SHADER_RESOURCE_VIEW_DESC, m: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut o = *v;
    if m == 0 {
        return o;
    }
    unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = &mut o.Anonymous.Texture2D;
                t.MostDetailedMip += m;
                if t.ResourceMinLODClamp != 0.0 {
                    t.ResourceMinLODClamp += m as f32;
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = &mut o.Anonymous.Texture2DArray;
                t.MostDetailedMip += m;
                if t.ResourceMinLODClamp != 0.0 {
                    t.ResourceMinLODClamp += m as f32;
                }
            }
            _ => {}
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_of_the_chain_from_m_starts_m_levels_in() {
        let t = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 512, DepthOrArraySize: 1, MipLevels: 11, ..Default::default() };
        let r = |w, h| D3D12_RESOURCE_DESC { Width: w, Height: h, ..t };
        assert_eq!(first_level(&t, &t), Some(0));
        assert_eq!(first_level(&t, &r(256, 128)), Some(2));
        assert_eq!(first_level(&t, &r(1, 1)), Some(10));
        assert_eq!(first_level(&t, &r(256, 256)), None, "not the chain's shape");
        assert_eq!(first_level(&t, &D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..r(256, 128) }), None, "other slices");
        let v = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 3, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } }, ..Default::default() };
        let s = unsafe { shift(&v, 2).Anonymous.Texture2D };
        assert_eq!((s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp), (3, 3, 0.0));
    }

    /// The shifted view is a valid view of the whole texture under the debug layer (its level
    /// clamp in the resource's own levels, D3D12_TEX2D_SRV).
    #[test]
    fn the_shifted_view_is_valid_over_the_whole_texture() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        crate::debug_first();
        unsafe {
            let x: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = x.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            let d = d.unwrap();
            let q: ID3D12InfoQueue = d.cast().unwrap();
            // The process's tests share this one WARP device (one per adapter): only messages of
            // view creation count, and no bad view is made here to prove the layer (that broke
            // the `world` test beside it); the info queue is the layer's.
            let errors = || (0..q.GetNumStoredMessages()).filter(|&i| {
                let mut n = 0;
                let _ = q.GetMessage(i, None, &mut n);
                let mut b = vec![0u64; n.div_ceil(8)];
                let m = b.as_mut_ptr() as *mut D3D12_MESSAGE;
                q.GetMessage(i, Some(m), &mut n).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength)).contains("ShaderResourceView")
            }).count();
            let t = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 512, DepthOrArraySize: 1, MipLevels: 11, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            d.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let r = r.unwrap();
            let h: ID3D12DescriptorHeap = d.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, ..Default::default() }).unwrap();
            let at = h.GetCPUDescriptorHandleForHeapStart();
            let view = |most, levels, clamp| D3D12_SHADER_RESOURCE_VIEW_DESC { Format: t.Format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: most, MipLevels: levels, PlaneSlice: 0, ResourceMinLODClamp: clamp } } };
            // The game's view of the chain from level 2 (9 levels): all of them, then the last 8
            // clamped from its level 1.
            let before = errors();
            d.CreateShaderResourceView(&r, Some(&shift(&view(0, u32::MAX, 0.0), 2)), at);
            d.CreateShaderResourceView(&r, Some(&shift(&view(0, 9, 1.0), 2)), at);
            assert_eq!(errors(), before, "a shifted view of the whole texture");
        }
    }
}
