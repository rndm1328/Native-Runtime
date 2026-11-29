//! Tests' devices: WARP with Direct3D's debug layer, turned on once before the process makes any
//! device (turned on after one, it removes the devices made before). `errors` reads what the
//! layer said, so a test can show it said nothing.

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

/// A WARP device, the debug layer on (`VICTORY_DEBUG_LAYER=0` leaves it off, as gfx's tests do).
pub(crate) fn warp() -> ID3D12Device {
    static LAYER: std::sync::Once = std::sync::Once::new();
    LAYER.call_once(|| unsafe {
        if std::env::var("VICTORY_DEBUG_LAYER").as_deref() != Ok("0") {
            let mut d: Option<ID3D12Debug> = None;
            D3D12GetDebugInterface(&mut d).expect("the debug layer (the Graphics Tools feature)");
            d.unwrap().EnableDebugLayer();
        }
    });
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    }
}

/// The debug layer's errors and corruptions on `dev` since the last call (then cleared); empty
/// with the layer off.
pub(crate) fn errors(dev: &ID3D12Device) -> Vec<String> {
    let Ok(q) = dev.cast::<ID3D12InfoQueue>() else { return Vec::new() };
    let mut out = Vec::new();
    unsafe {
        // None dropped for want of room since the last read (a full queue would hide errors).
        let lost = q.GetNumMessagesDiscardedByMessageCountLimit();
        if lost != 0 {
            out.push(format!("{lost} messages discarded at the info queue's limit (not read)"));
        }
        for i in 0..q.GetNumStoredMessages() {
            let mut len = 0usize;
            if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                continue;
            }
            let mut buf = vec![0u64; len.div_ceil(8)];
            let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
            if q.GetMessage(i, Some(m), &mut len).is_ok() && matches!((*m).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION) {
                let d = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength.saturating_sub(1));
                out.push(format!("{}: {}", (*m).ID.0, String::from_utf8_lossy(d)));
            }
        }
        q.ClearStoredMessages();
    }
    out
}

/// The debug layer is on in this process (its info queue answers on `dev`).
pub(crate) fn layer_on(dev: &ID3D12Device) -> bool {
    dev.cast::<ID3D12InfoQueue>().is_ok()
}
