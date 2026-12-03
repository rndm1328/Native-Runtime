//! The game's start, called the way the game calls it: through our tables by the console's slot
//! numbers and argument layouts, on WARP. Device, queues, lists, fences, heaps, signatures, a
//! surface filled and presented twice through a flip-model swap chain on a hidden window.

use super::*;
use std::mem::transmute;
use windows::core::w;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
use windows::Win32::UI::WindowsAndMessaging::*;

type P = *mut c_void;

/// Tests that read gfx's process-wide debug-error count, or make the debug layer report on
/// purpose, hold this: D3D12 hands one device per adapter to a process, so every test's messages
/// reach the same callback and count.
pub(crate) static DEBUG_COUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe fn slot(obj: P, s: usize) -> usize {
    unsafe { *(*(obj as *const *const usize)).add(s) }
}
macro_rules! call {
    ($obj:expr, $s:expr, fn($($t:ty),*) $(-> $r:ty)?, $($a:expr),*) => {{
        let f: unsafe extern "system" fn(P $(, $t)*) $(-> $r)? = unsafe { transmute(slot($obj, $s)) };
        unsafe { f($obj $(, $a)*) }
    }};
}

const NO_IID: GUID = GUID::zeroed();

/// The game's view table (placed once a process, as the game places it once): its address, its
/// ring's, the heap object.
fn view_table(dev: P) -> (usize, usize, P) {
    static T: OnceLock<(usize, usize, usize)> = OnceLock::new();
    let &(table, ring, heap) = T.get_or_init(|| {
        let slots = 1_245_184usize;
        let table = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, slots * 32, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) } as usize;
        assert_ne!(table, 0);
        let ring = table + (slots - 262_144) * 32;
        RING_HINTS.lock().unwrap().push(ring as u64);
        let mut vheap: P = std::ptr::null_mut();
        let vd = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: slots as u32, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 1 };
        assert!(unsafe { make_placed(dev, &vd, table, &mut vheap) }.is_ok());
        (table, ring, vheap as usize)
    });
    (table, ring, heap as P)
}

fn hidden_window() -> HWND {
    unsafe extern "system" fn proc_(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        unsafe { DefWindowProcW(h, m, w, l) }
    }
    unsafe {
        let inst = GetModuleHandleW(None).unwrap();
        let wc = WNDCLASSW { lpfnWndProc: Some(proc_), hInstance: inst.into(), lpszClassName: w!("gfx-test"), ..Default::default() };
        RegisterClassW(&wc);
        CreateWindowExW(WINDOW_EX_STYLE(0), w!("gfx-test"), w!("gfx test"), WS_OVERLAPPEDWINDOW, 0, 0, 640, 360, None, None, Some(inst.into()), None).unwrap()
    }
}

fn committed(dev: P, heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> P {
    // Slot 26 takes the return buffer first and the device second; it answers a custom heap.
    let mut custom = D3D12_HEAP_PROPERTIES::default();
    let f: unsafe extern "system" fn(*mut D3D12_HEAP_PROPERTIES, P, u32, D3D12_HEAP_TYPE) -> *mut D3D12_HEAP_PROPERTIES = unsafe { transmute(slot(dev, 26)) };
    assert_eq!(unsafe { f(&mut custom, dev, 1, heap) }, &mut custom as *mut _);
    assert_eq!(custom.Type, D3D12_HEAP_TYPE_CUSTOM);
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let mut out: P = std::ptr::null_mut();
    let hr = call!(dev, 27, fn(*const D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS, *const D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, *const D3D12_CLEAR_VALUE, *const GUID, *mut P) -> HRESULT,
        &props, D3D12_HEAP_FLAG_NONE, desc, state, std::ptr::null(), &NO_IID, &mut out);
    assert!(hr.is_ok(), "committed resource {hr:?}");
    out
}

fn transition(res: P, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> [usize; 4] {
    // type 0 (transition), flags 0 | resource | subresource (all) | before, after
    [0, res as usize, 0xffff_ffff | ((before.0 as usize) << 32), after.0 as usize]
}

#[test]
fn the_game_start_runs_through_our_tables_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    // Counted from here: other tests' expected refusals (held under the same lock) came before.
    let errors_before = debug_errors();
    use_warp();
    let window = hidden_window();

    // The import, found by name the way the binder finds it.
    let e = exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").expect("device creation exported");
    assert_eq!(e.dll, "d3d12_xs.dll");
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(e.addr) };
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    // The game's order: ConfigureVirtualMemoryX (a 16-byte description) makes the device first.
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let early = device().expect("the device exists before the game creates it");
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    // The game reads this byte in place: set, it asks device methods for its views and copies.
    assert_eq!(unsafe { *(dev as *const u8).add(0x18) }, 1);
    assert_eq!(device().unwrap(), early, "device creation hands back the device made early");
    assert!(real_device5(dev).is_some());
    assert_eq!(present::window(), window, "the window found at device creation is the game's");
    // QueryInterface answers the device's own family with itself.
    let mut same: P = std::ptr::null_mut();
    assert!(call!(dev, 0, fn(*const GUID, *mut P) -> HRESULT, &ID3D12Device11::IID, &mut same).is_ok());
    assert_eq!(same, dev);
    call!(dev, 2, fn() -> u32,);
    // The console's DXGI chain, as the game walks it: device QI, GetAdapter, EnumOutputs(0), the rate list.
    let mut dxgi: P = std::ptr::null_mut();
    assert!(call!(dev, 0, fn(*const GUID, *mut P) -> HRESULT, &IDXGIDevice::IID, &mut dxgi).is_ok());
    let mut adapter: P = std::ptr::null_mut();
    assert!(call!(dxgi, 7, fn(*mut P) -> HRESULT, &mut adapter).is_ok());
    let mut output: P = std::ptr::null_mut();
    assert!(call!(adapter, 7, fn(u32, *mut P) -> HRESULT, 0, &mut output).is_ok());
    let mut n = 6u32;
    assert!(call!(output, 21, fn(u32, u32, *mut u32, *mut c_void) -> HRESULT, 0, 0, &mut n, std::ptr::null_mut()).is_ok());
    assert_eq!(n, 0);
    for o in [output, adapter, dxgi] {
        assert_eq!(call!(o, 2, fn() -> u32,), 0);
    }

    // Queues: slot 8 for the direct queue, slot 48 for the four compute queues.
    let mut queue: P = std::ptr::null_mut();
    let mut cqueue: P = std::ptr::null_mut();
    let d = [0u32, 0, 0, 1];
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &d, &NO_IID, &mut queue).is_ok());
    assert!(direct_queue().is_some());
    for k in [1u32, 2, 3, 0] {
        let mut q: P = std::ptr::null_mut();
        let d = [2u32, 0, k, (k == 0) as u32];
        assert!(call!(dev, 48, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &d, &NO_IID, &mut q).is_ok());
        cqueue = q;
    }

    // An allocator and a list per type, as the setup makes them: slots 9, 73, then the list's 132, 131, 9.
    let mut alloc: P = std::ptr::null_mut();
    let mut list: P = std::ptr::null_mut();
    let mut compute: (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    for (ty, d) in [(0u32, [0u32, 2, 1, 0]), (2, [2, 2, 1, 0])] {
        let mut a: P = std::ptr::null_mut();
        let mut l: P = std::ptr::null_mut();
        assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, ty, &NO_IID, &mut a).is_ok());
        assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &d, a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
        assert!(real_list4(l).is_some());
        // The game writes packets in place only while its write pointer is below the end.
        let w = l as *const u64;
        assert!(unsafe { *w.add(3) >= *w.add(6) });
        call!(l, 132, fn(u32, u32, u64, u64), 0x700000, 0, 0, 0xffff_ffff_ff00);
        call!(l, 131, fn(u32, u32, u64, u64), 0xc3c0, 0x8002_0000, 0, 0xffff_ffff_ff00);
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        if ty == 0 {
            (alloc, list) = (a, l);
        } else {
            compute = (a, l);
        }
    }

    // Pacing setup, increment sizes, heaps, the five indirect signatures, a fence.
    assert!(call!(dev, 79, fn(u32, u32, P, u32) -> HRESULT, 2, 0, std::ptr::null_mut(), 0).is_ok());
    assert!(call!(dev, 78, fn(P, u32, u32, u32) -> HRESULT, std::ptr::null_mut(), 16_666, 3, 0).is_ok());
    let rtv_size = call!(dev, 15, fn(u32) -> u32, 2);
    assert!(rtv_size > 0);
    for t in [0u32, 1, 3, 4] {
        call!(dev, 15, fn(u32) -> u32, t);
    }
    let mut rtv_heap: P = std::ptr::null_mut();
    for (t, n, f) in [(1u32, 0x80u32, 1u32), (1, 0x80, 0), (2, 0x1000, 0), (3, 0x800, 0)] {
        let mut h: P = std::ptr::null_mut();
        let d = [t, n, f, 0];
        assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &d, &NO_IID, &mut h).is_ok());
        if t == 2 {
            rtv_heap = h;
        }
    }
    let rtv = call!(rtv_heap, 9, fn() -> usize,);
    assert_ne!(rtv, 0);
    // The setup's own view heap ({0, 3128, 0, 1}) and its timestamp query heap (slot 39).
    let mut views: P = std::ptr::null_mut();
    let d = [0u32, 0xc38, 0, 1];
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &d, &NO_IID, &mut views).is_ok());
    let view0 = call!(views, 9, fn() -> usize,);
    let mut qh: P = std::ptr::null_mut();
    let d = [2u32, 64, 1];
    assert!(call!(dev, 39, fn(*const [u32; 3], *const GUID, *mut P) -> HRESULT, &d, &NO_IID, &mut qh).is_ok());
    for (stride, ty) in [(16u32, 0u32), (20, 1), (12, 0x69), (12, 2), (12, 10)] {
        let arg = [ty, 0, 0, 0];
        #[repr(C)]
        struct Sig(u32, u32, *const [u32; 4], u32);
        let s = Sig(stride, 1, &arg, 0);
        let mut out: P = std::ptr::null_mut();
        let hr = call!(dev, 41, fn(*const Sig, P, *const GUID, *mut P) -> HRESULT, &s, std::ptr::null_mut(), &NO_IID, &mut out);
        assert!(hr.is_ok(), "signature type {ty:#x}: {hr:?}");
    }
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut fence).is_ok());

    // The surface: a render target bigger than the shown rectangle, filled from an upload buffer.
    let (w, h) = (1920u32, 1080u32);
    let (shown_w, shown_h) = (1600i32, 900i32);
    let tex = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w as u64, Height: h, DepthOrArraySize: 1, MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
    };
    let surface = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &tex, D3D12_RESOURCE_STATE_COMMON);
    // X-339..X-341: a committed card resource takes its address from the title's allocation hook;
    // that address is its GPU address, with the real resource as its home.
    let sva = call!(surface, 11, fn() -> u64,);
    assert!(HOOKED.get() >= 1 && mem::home(sva).is_some_and(|h| h.resource == real_resource(surface).unwrap() && h.offset == 0));
    // Slot 133 at an address whose home is a texture (stream's, lane E): that texture, its game
    // barriers dropped; the console layout (0x100 | tiling mode, X-346) is the PC's choice.
    let tex1 = D3D12_RESOURCE_DESC1 {
        Dimension: tex.Dimension, Width: tex.Width, Height: tex.Height, DepthOrArraySize: 1, MipLevels: 1, Format: tex.Format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default()
    };
    assert_eq!(pc_desc1(&tex1).Layout, D3D12_TEXTURE_LAYOUT_UNKNOWN);
    let mut streamed: P = std::ptr::null_mut();
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, sva, &tex1, -1, std::ptr::null(), &NO_IID, &mut streamed).is_ok());
    assert!(real_resource(streamed) == real_resource(surface) && pre_resource(streamed).streamed.load(Relaxed));
    let pitch = w as u64 * 4;
    let buf = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: pitch * h as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let upload = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ);
    // Slot 127 as the game calls it: a read-back buffer, layout undefined, with the console's 0x20000 flag.
    let rb_props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
    let rb = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAGS(0x20000), ..Default::default()
    };
    let mut readback: P = std::ptr::null_mut();
    let hr = call!(dev, 127, fn(*const D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS, *const D3D12_RESOURCE_DESC1, i32, *const c_void, P, u32, *const c_void, *const GUID, *mut P) -> HRESULT,
        &rb_props, D3D12_HEAP_FLAG_NONE, &rb, -1, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &NO_IID, &mut readback);
    assert!(hr.is_ok(), "slot 127 {hr:?}");
    let mut p: *mut u32 = std::ptr::null_mut();
    assert!(call!(upload, 8, fn(u32, *const D3D12_RANGE, *mut *mut u32) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
    unsafe { std::slice::from_raw_parts_mut(p, (pitch / 4 * h as u64) as usize).fill(0xff20_8040) };
    call!(upload, 9, fn(u32, *const D3D12_RANGE), 0, std::ptr::null());
    call!(dev, 20, fn(P, *const c_void, usize), surface, std::ptr::null(), rtv);
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), surface, &srv, view0);

    // A root signature from the PC serializer, for the compute state rt puts back.
    let ser: unsafe extern "system" fn(*const D3D12_VERSIONED_ROOT_SIGNATURE_DESC, *mut Option<ID3DBlob>, *mut Option<ID3DBlob>) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12SerializeVersionedRootSignature").unwrap().addr) };
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs_desc, &mut blob, std::ptr::null_mut()) }.is_ok());
    let blob = blob.unwrap();
    let mut root: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob.GetBufferPointer(), blob.GetBufferSize(), &NO_IID, &mut root).is_ok());
    // The upscaler DLL's deserializer import reads the same blob back.
    let deser: unsafe extern "system" fn(*const c_void, usize, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12CreateRootSignatureDeserializer").unwrap().addr) };
    // (A version 1.0 blob: Direct3D 12's 1.0 deserializer refuses 1.1 blobs, as the console's does.)
    let v10 = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_0, ..Default::default() };
    let mut b10: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&v10, &mut b10, std::ptr::null_mut()) }.is_ok());
    let b10 = b10.unwrap();
    let mut d: P = std::ptr::null_mut();
    let hr = unsafe { deser(b10.GetBufferPointer(), b10.GetBufferSize(), &ID3D12RootSignatureDeserializer::IID, &mut d) };
    assert!(hr.is_ok(), "{hr:?}");
    let d = unsafe { ID3D12RootSignatureDeserializer::from_raw(d as _) };
    // Our serializer adds lane C's own parameters; the deserializer gives the blob's back.
    assert!(!unsafe { d.GetRootSignatureDesc() }.is_null());
    // Device slots 49 and 119 and queue slots 23 and 24 are answered, not stops.
    assert_eq!(call!(dev, 49, fn(u64, u64) -> u64, 0x11f, 1), 0);
    let mut record = [0u8; 0x80];
    assert!(call!(dev, 119, fn(u64, u32, u64) -> HRESULT, record.as_mut_ptr() as u64, 0x80, 0).is_ok());
    assert!(call!(queue, 23, fn(u32) -> HRESULT, 0).is_ok());
    assert!(call!(queue, 24, fn() -> HRESULT,).is_ok());
    // Device slot 101 (a ray-tracing pipeline) fails cleanly with no object.
    let mut so: P = 1 as P;
    let bytes = [0u8; 64];
    let name: Vec<u16> = "RayGen".encode_utf16().chain([0]).collect();
    let export = D3D12_EXPORT_DESC { Name: windows::core::PCWSTR(name.as_ptr()), ..Default::default() };
    let lib = D3D12_DXIL_LIBRARY_DESC { DXILLibrary: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr() as _, BytecodeLength: 64 }, NumExports: 1, pExports: &export as *const _ as *mut _ };
    let subs = [D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, pDesc: &lib as *const _ as _ }];
    let sod = D3D12_STATE_OBJECT_DESC { Type: D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE, NumSubobjects: 1, pSubobjects: subs.as_ptr() };
    assert_eq!(call!(dev, 101, fn(*const D3D12_STATE_OBJECT_DESC, *const GUID, *mut P) -> HRESULT, &sod, &NO_IID, &mut so), E_FAIL);
    assert!(so.is_null());
    // Device slot 55 (a pipeline variant) gives no pipeline, so the game makes it whole.
    let mut var: P = 1 as P;
    assert_eq!(call!(dev, 55, fn(P, u32, *const c_void, *const GUID, *mut P) -> HRESULT, std::ptr::null_mut(), 0, std::ptr::null(), &NO_IID, &mut var), E_FAIL);
    assert!(var.is_null());
    // A depth-stencil surface the game also writes (format 19 with both flags): the UAV flag is
    // dropped at creation, and a view for writing on it is counted, named and made null.
    let ds = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G8X24_TYPELESS,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
    let depth = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &ds, D3D12_RESOURCE_STATE_COMMON);
    let before = UAV_ON_DROPPED.get();
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_UINT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), depth, std::ptr::null_mut(), &uav, view0 + 32 * 100);
    assert_eq!(UAV_ON_DROPPED.get(), before + 1, "a view for writing on the dropped flag is counted");
    // Something rt retires while the list records: it must live until that list's submission is done.
    let retired = real_resource(upload).unwrap();
    let refs = |r: &ID3D12Resource| unsafe {
        let v = Interface::vtable(r);
        (v.base__.base__.base__.base__.AddRef)(r.as_raw());
        (v.base__.base__.base__.base__.Release)(r.as_raw())
    };
    let before = refs(&retired);

    // The game's view table: its own memory, placed as a heap (X-231), ring at its end (X-216).
    let (table, ring, vheap) = view_table(dev);
    assert_eq!(call!(vheap, 9, fn() -> usize,), table, "the game int3s unless the heap starts at its address");
    assert_eq!(call!(vheap, 10, fn() -> u64,), table as u64);
    assert_eq!(call!(dev, 15, fn(u32) -> u32, 0), 32, "view records are the console's 32 bytes");
    // A view in a persistent slot, the game's inlined copy of it into the ring, a two-slot copy.
    // (Null views: a view of the surface bound in a table would pin the surface's state for the debug layer.)
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), std::ptr::null_mut(), &srv, table + 7 * 32);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), std::ptr::null_mut(), &srv, table + 8 * 32);
    unsafe { views::copy_record(table + 7 * 32, ring - table, table, 0) };
    call!(dev, 24, fn(u32, usize, usize, u32), 2, ring + 32, table + 7 * 32, 0);
    call!(dev, 17, fn(*const (u64, u32), usize), std::ptr::null(), table + 9 * 32);
    assert_eq!(host_slot_of((ring - table) / 32), Some(views::host_slots() - 262_144));
    // The slot table (t2 space 900): ring slots and written persistent slots give their host slot,
    // a slot never written gives u32::MAX.
    assert_eq!(views::slot_table_entry((ring - table) / 32), views::host_slots() - 262_144);
    assert_eq!(views::slot_table_entry(7), host_slot_of(7).unwrap());
    assert_eq!(views::slot_table_entry(100), u32::MAX);
    // A root signature with one two-view table, bound from the ring.
    let range = D3D12_DESCRIPTOR_RANGE1 { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 3, ..Default::default() };
    let param = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let rs_table = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() } },
    };
    let mut blob2: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs_table, &mut blob2, std::ptr::null_mut()) }.is_ok());
    let blob2 = blob2.unwrap();
    let mut root_table: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob2.GetBufferPointer(), blob2.GetBufferSize(), &NO_IID, &mut root_table).is_ok());
    assert_eq!(pre_root(root_table).root.get(), Some(&roots::RootInfo { draw: Some(2), fade: Some(3), remainder: Some(4), facts: Some(5), slots: Some(6), starts: Some(1), table: vec![Some(0), None, None, None, None, None, None] }), "the remainder table follows the game's one parameter");
    // A constant buffer 4 bytes off the 16-byte line: a raw view, its remainder in the table, carried by a copy.
    let fake = 0x5000_0000_0000usize;
    let cbuf = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ);
    mem::set_home(fake, 0x1000, &real_resource(cbuf).unwrap(), 0);
    call!(dev, 17, fn(*const (u64, u32), usize), &((fake + 0x104) as u64, 64u32), table + 10 * 32);
    call!(dev, 17, fn(*const (u64, u32), usize), &((fake + 0x200) as u64, 64u32), table + 11 * 32);
    assert_eq!((views::remainder(table + 10 * 32), views::remainder(table + 11 * 32)), (4, 0));
    call!(dev, 24, fn(u32, usize, usize, u32), 1, ring + 4 * 32, table + 10 * 32, 0);
    assert_eq!(views::remainder(ring + 4 * 32), 4, "a descriptor copy carries the remainder");
    // Slot 70 (X-335): a view at a GPU address, the address after the standard 40-byte
    // description; they land on the address's home at its offset.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);
    let buf_at = D3D12_RESOURCE_DESC { Width: 256, ..buf };
    let srv_at = SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    }, (fake + 0x100) as u64, 0x40, 0, 0);
    let before_at = VIEWS_AT.get();
    call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &buf_at, &srv_at, table + 14 * 32);
    assert_eq!(VIEWS_AT.get(), before_at + 1);
    assert_eq!(views::facts(table + 14 * 32), [1, 4, 64, 256, DXGI_FORMAT_R32_TYPELESS.0 as u32, 0x1688, 1, 0]);
    // A texture view at an address with no texture yet (X-335): a null view, kept; a copy carries
    // it; once a texture's home starts there it is made again over it, checked once a present.
    let t4 = D3D12_RESOURCE_DESC { Width: 4, Height: 4, Flags: D3D12_RESOURCE_FLAG_NONE, ..tex };
    let tex_va = 0x5100_0000_0000usize;
    let srv_tex = SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: t4.Format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    }, tex_va as u64, 0, 0, 0);
    let (null0, kept0, remade0) = (NULL_TEXTURE_VIEWS.get(), pending::MADE_NULL.get(), pending::REMADE.get());
    call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &t4, &srv_tex, table + 15 * 32);
    assert_eq!((NULL_TEXTURE_VIEWS.get(), pending::MADE_NULL.get()), (null0 + 1, kept0 + 1), "no texture there: a null view, kept");
    call!(dev, 24, fn(u32, usize, usize, u32), 1, ring + 6 * 32, table + 15 * 32, 0);
    assert!(pending::kept(table + 15 * 32) && pending::kept(ring + 6 * 32), "a copy carries it");
    let now = host::meter::presents();
    assert!(!remake_pending(ring + 6 * 32, now), "no texture yet: left null");
    let real4 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &t4, D3D12_RESOURCE_STATE_COMMON);
    mem::set_home(tex_va, 0x10000, &real_resource(real4).unwrap(), 0);
    assert!(!remake_pending(ring + 6 * 32, now), "checked once a present");
    assert!(remake_pending(ring + 6 * 32, now + 1), "the texture there now: made again over it");
    assert_eq!((pending::REMADE.get(), NULL_TEXTURE_VIEWS.get()), (remade0 + 1, null0 + 1), "made over the texture, not null again");
    assert!(!pending::kept(ring + 6 * 32) && pending::kept(table + 15 * 32), "the slot made again is done; the other still waits");
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), std::ptr::null_mut(), &srv, table + 15 * 32);
    assert!(!pending::kept(table + 15 * 32), "a view made at the slot replaces it");
    // w-r3n: the view made over the texture is noted by its address; a copy is noted with it. The
    // texture there replaced (stream drops it, the home goes): both are kept, made again null at
    // the next check (never left naming the old texture), and over the new one once it is there.
    assert!(pending::noted(ring + 6 * 32), "made over the texture at its address: noted");
    call!(dev, 24, fn(u32, usize, usize, u32), 1, table + 16 * 32, ring + 6 * 32, 0);
    assert!(pending::noted(table + 16 * 32), "a copy of it: noted too");
    let replaced0 = pending::REPLACED.get();
    mem::clear_home(tex_va, 0x10000);
    assert_eq!(pending::REPLACED.get(), replaced0 + 1, "the home at the address changed: address epoch invalidated");
    assert!(pending::kept(ring + 6 * 32) && pending::kept(table + 16 * 32) && !pending::noted(ring + 6 * 32));
    let (null1, remade1) = (NULL_TEXTURE_VIEWS.get(), pending::REMADE.get());
    assert!(remake_pending(table + 16 * 32, now + 2), "no texture there now: made again, null");
    assert_eq!((NULL_TEXTURE_VIEWS.get(), pending::REMADE.get()), (null1 + 1, remade1 + 1));
    assert!(pending::kept(table + 16 * 32), "null: kept for the texture to come");
    let real4b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &t4, D3D12_RESOURCE_STATE_COMMON);
    mem::set_home(tex_va, 0x10000, &real_resource(real4b).unwrap(), 0);
    assert!(remake_pending(table + 16 * 32, now + 3) && remake_pending(ring + 6 * 32, now + 3), "the new texture there: both made over it");
    assert_eq!(NULL_TEXTURE_VIEWS.get(), null1 + 1, "over the new texture, not null");
    assert!(pending::noted(table + 16 * 32) && pending::noted(ring + 6 * 32) && !pending::kept(ring + 6 * 32));
    // Lane I1 (r3j section 3): replaced by a texture of another format family, the old view's
    // format (R8G8B8A8_UNORM_SRGB, 32 bits) outside the new texture's cast class (R16_FLOAT, 16
    // bits): made null and kept, not made with the stale format (an invalid view on the PC).
    let e_family = debug_errors();
    mem::clear_home(tex_va, 0x10000);
    let t4f = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R16_FLOAT, Flags: D3D12_RESOURCE_FLAG_NONE, ..t4 };
    let real4f = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &t4f, D3D12_RESOURCE_STATE_COMMON);
    let fmt = |o: P| unsafe { real_resource(o).unwrap().GetDesc() }.Format.0;
    assert!(viewcache::in_class(real_of(real4b), t4.Format, true), "the same family: in class ({} over {})", t4.Format.0, fmt(real4b));
    assert!(!viewcache::in_class(real_of(real4f), t4.Format, true), "another family: out of class ({} over {})", t4.Format.0, fmt(real4f));
    mem::set_home(tex_va, 0x10000, &real_resource(real4f).unwrap(), 0);
    let (null2, outside2) = (pending::MADE_NULL.get(), REMADE_OUTSIDE.get());
    assert!(remake_pending(table + 16 * 32, now + 4), "made again");
    assert_eq!((pending::MADE_NULL.get(), REMADE_OUTSIDE.get()), (null2 + 1, outside2 + 1), "outside the new texture's class: null, kept");
    assert!(pending::kept(table + 16 * 32) && !pending::noted(table + 16 * 32), "kept for a texture it fits");
    if debug_layer_on() {
        assert_eq!(debug_errors(), e_family, "no debug-layer error from the view made again over another format family");
    }
    mem::clear_home(tex_va, 0x10000);
    // Slot 61 (X-350..X-352): the console's sampler description, as the WARP run's first one:
    // linear everywhere, wrap, LOD 0..12, anisotropy 1, no comparison.
    let mut cs = [0u32; 0x6c / 4];
    cs[1] = 1;
    cs[2] = 1;
    cs[3] = 2;
    cs[4] = 2;
    cs[6] = 1;
    cs[7] = 1;
    cs[8] = 1;
    cs[10] = 12.0f32.to_bits();
    cs[13] = 1;
    cs[16] = 1;
    let sd = console_sampler(cs.as_ptr() as *const u8);
    assert_eq!((sd.Filter, sd.AddressU, sd.MaxLOD, sd.MaxAnisotropy, sd.ComparisonFunc), (D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, 12.0, 1, D3D12_COMPARISON_FUNC_NEVER));
    cs[1] = 3;
    cs[5] = 2;
    assert_eq!(console_sampler(cs.as_ptr() as *const u8).Filter, D3D12_FILTER_MAXIMUM_ANISOTROPIC);
    cs[1] = 2;
    cs[2] = 2;
    cs[3] = 1;
    cs[5] = 0;
    cs[16] = 4;
    assert_eq!(console_sampler(cs.as_ptr() as *const u8).Filter, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT);
    // The bias, in either of the console's two fields: standard helper fills +0x2c, the
    // game's builder +0x30.
    cs[0x2c / 4] = (-1.0f32).to_bits();
    assert_eq!(console_sampler(cs.as_ptr() as *const u8).MipLODBias, -1.0, "console MipLODBias (+0x2c)");
    cs[0x2c / 4] = 0;
    cs[0x30 / 4] = (-0.5f32).to_bits();
    assert_eq!(console_sampler(cs.as_ptr() as *const u8).MipLODBias, -0.5, "the game's place for it");
    cs[0x30 / 4] = 0;
    // Slot 25 in the console's return form (X-113): return buffer, then the device.
    let mut info = D3D12_RESOURCE_ALLOCATION_INFO::default();
    let tex25 = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAGS(0x300005), ..tex };
    let f25: unsafe extern "system" fn(*mut D3D12_RESOURCE_ALLOCATION_INFO, P, u32, u32, *const D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_ALLOCATION_INFO = unsafe { transmute(slot(dev, 25)) };
    assert_eq!(unsafe { f25(&mut info, dev, 1, 1, &tex25) }, &mut info as *mut _);
    assert!(info.SizeInBytes >= tex.Width * tex.Height as u64 * 4 && info.Alignment >= 4096, "{info:?}");
    // A version 1.0 signature with a table of constant buffers and a root one: both become SRVs in
    // CONSTANT_SPACE, the table's host start gets a root constant before the remainder table.
    let cbv_range = D3D12_DESCRIPTOR_RANGE { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_CBV, NumDescriptors: 2, ..Default::default() };
    let cparams = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &cbv_range } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let rs_cbv = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_0: D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: cparams.as_ptr(), ..Default::default() } },
    };
    let mut blob3: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs_cbv, &mut blob3, std::ptr::null_mut()) }.is_ok());
    let blob3 = blob3.unwrap();
    let mut root_cbvs: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob3.GetBufferPointer(), blob3.GetBufferSize(), &NO_IID, &mut root_cbvs).is_ok());
    assert_eq!(pre_root(root_cbvs).root.get(), Some(&roots::RootInfo { draw: Some(3), fade: Some(4), remainder: Some(5), facts: Some(6), slots: Some(7), starts: Some(2), table: vec![Some(0), None, None, None, None, None, None, None] }));
    let b3 = unsafe { std::slice::from_raw_parts(blob3.GetBufferPointer() as *const u8, blob3.GetBufferSize()) };
    assert_eq!(roots::info(b3), roots::RootInfo { draw: Some(3), fade: Some(4), remainder: Some(5), facts: Some(6), slots: Some(7), starts: Some(2), table: vec![Some(0), None, None, None, None, None, None, None] });

    // A game buffer over two of mem's parts (the graphics heap's device resource): two real
    // buffers behind one game object, resolved by offset.
    let half = D3D12_RESOURCE_DESC { Width: 4096, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..buf };
    let parts: Vec<ID3D12Resource> = (0..2).map(|_| real_resource(committed(dev, D3D12_HEAP_TYPE_DEFAULT, &half, D3D12_RESOURCE_STATE_COMMON)).unwrap()).collect();
    let split_va = 0x5100_0000_0000u64;
    let split = wrap(Kind::Resource, parts[0].clone()) as P;
    pre_resource(split).at.store(split_va, Relaxed);
    pre_resource(split).set_parts(parts.iter().enumerate().map(|(i, r)| Part { offset: i as u64 * 4096, len: 4096, res: r.clone(), res_off: 0, card: true }).collect());
    assert_eq!(call!(split, 11, fn() -> u64,), split_va, "a resource at a game address answers that address");
    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert!(call!(split, 8, fn(u32, *const D3D12_RANGE, *mut *mut c_void) -> HRESULT, 0, std::ptr::null(), &mut mapped).is_ok());
    assert_eq!(mapped as u64, split_va);
    assert_eq!(part_at(split, 4100), (parts[1].as_raw(), 4, 4092));
    // A raw view in the second part.
    let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 1024, NumElements: 16, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    };
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), split, &raw_srv, table + 12 * 32);
    // (X-416: constants in the graphics heap stay at the game's offsets in its home, no ring place.)
    call!(dev, 17, fn(*const (u64, u32), usize), &((fake + 0x114) as u64, 64u32), table + 13 * 32);
    assert_eq!(views::remainder(table + 13 * 32), 4);
    // The view facts (lane D): a constant buffer of 64 bytes; a copy carries them.
    assert_eq!(views::facts(table + 13 * 32), [3, 4, 16, 64, 0, 0x1688, 1, 0]);
    call!(dev, 24, fn(u32, usize, usize, u32), 1, ring + 5 * 32, table + 13 * 32, 0);
    assert_eq!(views::facts(ring + 5 * 32)[..4], [3, 4, 16, 64]);
    // A raw view over its first part; a typed view's
    // start off the 16-byte line keeps the difference as its remainder.
    let (real0, off0, left0) = part_at(split, 0);
    assert_eq!((real0, raw_span(off0, left0, 4096, 0)), (parts[0].as_raw(), (0, 1024, 0)));
    assert_eq!(raw_span(4100, 4092, 64, 0), (1024, 17, 4));
    // A resource over two in-place parts (lane B from acd8b66: every graphics-heap part in place).
    let made_inplace = wrap(Kind::Resource, parts[0].clone()) as P;
    pre_resource(made_inplace).at.store(0x5300_0000_0000, Relaxed);
    pre_resource(made_inplace).set_parts(parts.iter().enumerate().map(|(i, r)| Part { offset: i as u64 * 4096, len: 4096, res: r.clone(), res_off: 0, card: false }).collect());
    // make_parts as slot 133 calls it: a card part registered as its span's home, an in-place
    // part on its home's buffer at the home's offset; the card home goes with the resource.
    let made_va = 0x5200_0000_0000u64;
    mem::set_home(made_va as usize, 4096, &parts[1], 512);
    let spans = [mem::Span { offset: 0, len: 4096, home: mem::ResourceHome::PcMemory }, mem::Span { offset: 4096, len: 8192, home: mem::ResourceHome::Card }];
    let dev10: ID3D12Device10 = device().unwrap().cast().unwrap();
    let ps = make_parts(&dev10, made_va, &D3D12_RESOURCE_DESC1 { Width: 12288, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..rb }, D3D12_BARRIER_LAYOUT_UNDEFINED, &spans).unwrap();
    assert_eq!((ps[0].res.as_raw(), ps[0].res_off, ps[0].card), (parts[1].as_raw(), 512, false));
    assert!(ps[1].card && unsafe { ps[1].res.GetDesc() }.Width == 8192);
    assert_eq!(mem::home(made_va + 4096).map(|h| (h.resource.as_raw(), h.offset)), Some((ps[1].res.as_raw(), 0)));
    let made = wrap(Kind::Resource, ps[0].res.clone()) as P;
    pre_resource(made).at.store(made_va, Relaxed);
    pre_resource(made).set_parts(ps);
    call!(made, 2, fn() -> u32,);
    assert!(mem::home(made_va + 4096).is_none(), "a card part's home goes with its resource");
    mem::clear_home(made_va as usize, 4096);

    // Slot 86 (X-160) in diag skip mode: a stream whose vertex program is not converted gives a
    // game pipeline with no real one; draws with it are skipped and counted, the program listed.
    unsafe { std::env::set_var("VICTORY_MISSING_PROGRAMS", "skip") };
    assert!(programs::skip_missing());
    let mut container = b"DXBC".to_vec();
    container.extend((0u8..16).collect::<Vec<_>>());
    container.extend([0u8; 12]);
    let mut stream = [0u64; 0x2b0 / 8];
    stream[1] = root_table as u64;
    (stream[2], stream[3], stream[4]) = (1, container.as_ptr() as u64, container.len() as u64);
    let sdesc = [0x2b0u64, stream.as_ptr() as u64];
    let mut lacking_pipe: P = std::ptr::null_mut();
    assert!(call!(dev, 86, fn(*const [u64; 2], *const GUID, *mut P) -> HRESULT, &sdesc, &NO_IID, &mut lacking_pipe).is_ok());
    // Recorded (later.rs): the game's object is back at once, made only at its first bind.
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(pre_pipeline(lacking_pipe).pending.load(Acquire), "not made before a list binds it");
    assert_eq!(programs::MISSING_PIPELINES.get(), 0);
    // The same description released unbound: never made.
    let mut unbound: P = std::ptr::null_mut();
    let forgotten = later::FORGOTTEN.get();
    assert!(call!(dev, 86, fn(*const [u64; 2], *const GUID, *mut P) -> HRESULT, &sdesc, &NO_IID, &mut unbound).is_ok());
    assert_eq!(call!(unbound, 2, fn() -> u32,), 0, "released: no hold left");
    assert_eq!(later::FORGOTTEN.get(), forgotten + 1);

    let mut stamp = Box::new(0u64);
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    // Slots 148 and 62: list-owned upload memory, copied on the card into a read-back buffer.
    let rdesc = D3D12_RESOURCE_DESC { Width: 256, ..buf };
    let readback = committed(dev, D3D12_HEAP_TYPE_READBACK, &rdesc, D3D12_RESOURCE_STATE_COPY_DEST);
    // The game's read-back buffer is its own memory, a home of mem's: here a game address whose
    // home is the buffer.
    let readback_va = 0x5100_0000_0000u64;
    mem::set_home(readback_va as usize, 256, &real_resource(readback).unwrap(), 0);
    let mut uploaded = 0usize;
    for frame in 1..=2u64 {
        assert!(call!(alloc, 8, fn() -> HRESULT,).is_ok());
        assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
        if frame == 1 {
            // Its first bind (slot 25): made on a worker, at the front.
            call!(list, 25, fn(P), lacking_pipe);
            call!(list, 25, fn(P), std::ptr::null_mut());
            let t = std::time::Instant::now();
            while pre_pipeline(lacking_pipe).pending.load(Acquire) {
                assert!(t.elapsed().as_secs() < 30, "a pipeline still being made 30 s after its bind");
                std::thread::yield_now();
            }
            assert!(real_of(lacking_pipe).is_null() && pre_pipeline(lacking_pipe).made().and_then(|m| m.lacks.as_ref()).is_some());
            assert_eq!(programs::MISSING_PIPELINES.get(), 1, "the unbound one was never made");
            assert_eq!(MADE_AT_BIND.get(), 1);
        }
        if frame == 2 {
            call!(list, 34, fn(P), root_table);
            call!(list, 36, fn(u32, u64), 0, ring as u64);
            // Lane D's vertex fetch: a vertex buffer at a game address, then the draw constants
            // (b1 space 900) with a raw view of the buffer it lives in.
            let vbv = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: (fake + 0x100) as u64, SizeInBytes: 64, StrideInBytes: 16 };
            call!(list, 48, fn(u32, u32, *const D3D12_VERTEX_BUFFER_VIEW), 0, 1, &vbv);
            assert!(pre_list(list).draw.lock().unwrap().vbs[0].size == 64);
            let counts = (draw::DRAW_CONSTANTS.get(), draw::OWN_VIEWS.get());
            draw_constants(list, 7, 7);
            assert_eq!((draw::DRAW_CONSTANTS.get(), draw::OWN_VIEWS.get()), (counts.0 + 1, counts.1 + 1));
            call!(list, 34, fn(P), root_cbvs);
            call!(list, 36, fn(u32, u64), 0, (ring + 4 * 32) as u64);
            call!(list, 42, fn(u32, u64), 1, (fake + 0x200) as u64);
            // A draw with the pipeline that lacks its program: skipped, counted.
            call!(list, 25, fn(P), lacking_pipe);
            call!(list, 12, fn(u32, u32, u32, u32), 3, 1, 0, 0);
            assert_eq!((programs::SKIPPED_DRAWS.get(), programs::missing_rows()), (1, vec![("VS", 1, 1)]));
            // A draw with a pipeline no worker has started (recorded, never urged): made on the
            // draw's own thread and waited for, never skipped waiting.
            let mut c2 = container.clone();
            c2[4] ^= 0xff;
            let mut s2 = stream;
            (s2[3], s2[4]) = (c2.as_ptr() as u64, c2.len() as u64);
            let mut cold: P = std::ptr::null_mut();
            assert!(call!(dev, 86, fn(*const [u64; 2], *const GUID, *mut P) -> HRESULT, &[0x2b0u64, s2.as_ptr() as u64], &NO_IID, &mut cold).is_ok());
            assert!(pre_pipeline(cold).pending.load(Acquire));
            let counts = (WAITED.get(), MADE_HERE.get());
            pre_list(list).pipeline.store(cold, Relaxed);
            call!(list, 12, fn(u32, u32, u32, u32), 3, 1, 0, 0);
            pre_list(list).pipeline.store(std::ptr::null_mut(), Relaxed);
            assert!(!pre_pipeline(cold).pending.load(Acquire), "made before the draw went on");
            assert_eq!((WAITED.get(), MADE_HERE.get()), (counts.0 + 1, counts.1 + 1));
        }
        if frame == 2 {
            assert!(mem::home(uploaded as u64).is_none(), "a list's uploads are forgotten at its reset");
        }
        if frame == 1 {
            let up = call!(list, 148, fn(u32, u32) -> *mut u8, 64, 256);
            assert!(!up.is_null() && up as usize % 256 == 0);
            assert!(call!(list, 148, fn(u32, u32) -> *mut u8, 8, 48).is_null(), "an alignment that is not a power of two");
            unsafe { std::slice::from_raw_parts_mut(up, 64).fill(0x5a) };
            assert!(mem::home(up as u64).is_some_and(|h| h.gpu != 0), "the upload's address is a home on the card");
            call!(list, 62, fn(u64, u64, u64, u32), readback_va + 16, up as u64, 64, 0);
            uploaded = up as usize;
            // The other slots the old layer's run called and ours stopped on: answered by ours now.
            for (k, f) in [(80, list_dispatch_x as usize), (129, list_dispatch_mesh as usize), (28, list_begin_query as usize), (37, list_compute_constant as usize), (38, list_graphics_constant as usize)] {
                // Slots whose calls are kept for a cut (sched.rs) have ours over the entry.
                let at = crate::under_record(k);
                assert!(at == f || crate::sched::under(k) == f, "list slot {k}");
            }
            call!(list, 33, fn(P), root);
            restore_compute(list);
            // A copy across the split resource's two parts, between barriers that become one per part.
            let b = [transition(split, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)];
            call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
            call!(list, 15, fn(P, u64, P, u64, u64), split, 4000, upload, 0, 200);
            let b = [transition(split, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)];
            call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
            let dropped = STREAMED_BARRIERS.get();
            let b = [transition(streamed, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)];
            call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
            assert_eq!(STREAMED_BARRIERS.get(), dropped + 1);
            // A UAV barrier on a resource whose parts are all in place still reaches every part.
            call!(list, 26, fn(u32, *const [usize; 4]), 1, [[2usize, made_inplace as usize, 0, 0]].as_ptr());
            release_after_recorded(vec![retired.clone()]);
            assert_eq!(refs(&retired), before + 1);
            // The compute list starts its next recording, as the game's do each frame.
            assert!(call!(compute.0, 8, fn() -> HRESULT,).is_ok());
            assert!(call!(compute.1, 10, fn(P, P) -> HRESULT, compute.0, std::ptr::null_mut()).is_ok());
            assert!(call!(compute.1, 9, fn() -> HRESULT,).is_ok());
            // A compute submission: timed with a compute list of ours.
            call!(cqueue, 35, fn(u32, *const P, u64, u32), 1, &compute.1, 0, 0);
        }
        let b = [transition(surface, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)];
        call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
        #[repr(C)]
        struct Loc(P, u32, u32, u64, DXGI_FORMAT, u32, u32, u32, u32);
        let dst = Loc(surface, 0, 0, 0, DXGI_FORMAT_UNKNOWN, 0, 0, 0, 0);
        let src = Loc(upload, 1, 0, 0, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, w, h, 1, pitch as u32);
        call!(list, 16, fn(*const Loc, u32, u32, u32, *const Loc, *const c_void), &dst, 0, 0, 0, &src, std::ptr::null());
        let b = [transition(surface, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)];
        call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
        call!(list, 50, fn(u32, *const usize, i32, *const usize), 1, &rtv, 0, std::ptr::null());
        // Slot 52 (X-398): the game's clear pass clears the target through its handle.
        call!(list, 52, fn(usize, *const [f32; 4], u32, *const c_void), rtv, &[0.0, 0.0, 0.0, 1.0], 0, std::ptr::null());
        let vp = D3D12_VIEWPORT { Width: w as f32, Height: h as f32, MaxDepth: 1.0, ..Default::default() };
        call!(list, 21, fn(u32, *const D3D12_VIEWPORT), 1, &vp);
        let sc = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
        call!(list, 22, fn(u32, *const RECT), 1, &sc);
        let b = [transition(surface, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON)];
        call!(list, 26, fn(u32, *const [usize; 4]), 1, b.as_ptr());
        // Slots 126/128 (X-521, X-522): the default shading rate (1X1, both combiners passthrough),
        // and the console's group record, counted.
        call!(list, 126, fn(u32, *const [u32; 2]), 0, &[0u32, 0]);
        call!(list, 128, fn(*const [u32; 2]), &[1u32, 0]);
        // Slot 72 (X-439): an end-of-pipe timestamp to a game address, there once the card is past.
        unsafe { std::ptr::write_volatile(&mut *stamp, 0) };
        call!(list, 72, fn(usize, u64, u32, u32), &mut *stamp as *mut u64 as usize, 0, 0, 1);
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());

        // The submission thread's order: a token, the lists, a signal, the frame wait, the present.
        let mut token = 0u64;
        assert!(call!(dev, 80, fn(u32, u32, P, u32, *mut u64) -> HRESULT, 0, 0, std::ptr::null_mut(), 2, &mut token).is_ok());
        assert_ne!(token, 0);
        // stream's upload fence: the queue waits on it before the game's lists (here already reached).
        let upload_fence: ID3D12Fence = unsafe { device().unwrap().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        wait_before_next_submits(&upload_fence, 1);
        unsafe { upload_fence.Signal(1) }.unwrap();
        let lists = [list];
        call!(queue, 35, fn(u32, *const P, u64, u32), 1, lists.as_ptr(), token, 3);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, frame).is_ok());
        // Held through frame 1's submission; released at the next submission after it finished.
        if frame > 1 {
            flush_dropper();
        }
        assert_eq!(refs(&retired), if frame == 1 { before + 1 } else { before });
        let mut t2 = 0u64;
        assert!(call!(dev, 80, fn(u32, u32, P, u32, *mut u64) -> HRESULT, 2, INFINITE, std::ptr::null_mut(), 0, &mut t2).is_ok());
        let res = [surface];
        let rect = RECT { left: 0, top: 0, right: shown_w, bottom: shown_h };
        let place = [0f32; 2];
        let mut planes = [0u64; 9];
        planes[0] = token;
        planes[1] = 1;
        planes[2] = res.as_ptr() as u64;
        planes[3] = &rect as *const RECT as u64;
        planes[4] = place.as_ptr() as u64;
        let params = [0u64; 8];
        let hr = call!(queue, 32, fn(u32, *const u64, *const u64) -> HRESULT, 1, planes.as_ptr(), params.as_ptr());
        assert!(hr.is_ok(), "present {hr:?}");

        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, frame, event).is_ok());
        unsafe { WaitForSingleObject(event, INFINITE) };
        assert_eq!(call!(fence, 8, fn() -> u64,), frame);
        // The timestamp is at its address once the game's fence says the frame is done (put there
        // before the fence's event was set, the signal not held), not at some later call.
        assert_ne!(unsafe { std::ptr::read_volatile(&*stamp) }, 0, "frame {frame}'s slot-72 timestamp absent when its fence signalled");
        if frame == 1 {
            let r = real_resource(readback).unwrap();
            let mut p = std::ptr::null_mut();
            unsafe { r.Map(0, None, Some(&mut p)) }.unwrap();
            let got = unsafe { std::slice::from_raw_parts(p as *const u8, 96) }.to_vec();
            unsafe { r.Unmap(0, None) };
            assert!(got[16..80].iter().all(|&b| b == 0x5a), "slot 62 copied the upload into the read-back buffer");
        }
    }
    // Nothing of ours writes there after the fence: the game may free or reuse it (a later copy
    // landed in a freed block Direct3D had taken back, and the next submit read it as a pointer).
    unsafe { std::ptr::write_volatile(&mut *stamp, 0x5a5a_5a5a) };
    drain();
    assert_eq!(unsafe { std::ptr::read_volatile(&*stamp) }, 0x5a5a_5a5a, "a timestamp written after its fence");
    assert!(STAMPS_DELIVERED.get() >= 2);
    let mut freq = 0u64;
    assert!(call!(queue, 18, fn(*mut u64) -> HRESULT, &mut freq).is_ok());
    assert!(freq > 0);
    assert_eq!(present::PRESENTS.get(), 2);
    // X-230: every draw, dispatch and close found the list's packet cursor where we left it, and
    // the check sees a cursor the game moved.
    assert!(CURSOR_CHECKS.get() >= 4, "cursor checks: {}", CURSOR_CHECKS.get());
    let mut fake = [0u64; 8];
    assert_eq!(cursor_moved(fake.as_ptr() as *const u8), None);
    fake[3] = 0x40;
    assert_eq!(cursor_moved(fake.as_ptr() as *const u8), Some((0x40, 0)));
    assert!(stamps::TIMED.get() >= 1, "a submission timed on the card");
    // The shown part of the swap chain is the game's rectangle.
    let pr = present::PRESENTER.lock().unwrap();
    let mut sw = 0;
    let mut sh = 0;
    unsafe { pr.as_ref().unwrap().swap.GetSourceSize(&mut sw, &mut sh) }.unwrap();
    assert_eq!((sw as i32, sh as i32), (shown_w, shown_h));
    drop(pr);
    // A still is the presented surface read back at its shown size: magenta in, magenta out.
    let rect = RECT { left: 0, top: 0, right: shown_w, bottom: shown_h };
    let (sw, sh, px) = present::clear_and_read_back(&real_resource(surface).unwrap(), rect, [1.0, 0.0, 1.0, 1.0]).unwrap();
    assert_eq!((sw, sh, px.len()), (shown_w, shown_h, (shown_w * shown_h * 4) as usize));
    assert!(px.chunks_exact(4).all(|p| p == [255, 0, 255, 255]), "a read-back still pixel was not magenta");

    // Format caps: a 16-bit colour texture the console lets shaders write keeps its flag through
    // a same-size cast (sized with its castable list, no debug-layer error); a stencil family,
    // which no cast can write, loses it.
    {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_B5G5R5A1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
        let pd = pc_desc1(&d);
        assert_ne!(pd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, 0, "B5G5R5A1 lost unordered access");
        assert!(allocation_of(&device().unwrap(), &[pd]).SizeInBytes > 0);
        let s = pc_desc1(&D3D12_RESOURCE_DESC1 { Format: DXGI_FORMAT_R32G8X24_TYPELESS, ..d });
        assert_eq!(s.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, 0, "a stencil family kept unordered access");
    }

    // The heap-wide view watch (X-506..508) fires on a view of 256 MiB or more.
    let before = HEAP_WIDE_VIEWS.get();
    let _ = raw_span(0, 1 << 30, 1 << 28, 0);
    assert_eq!(HEAP_WIDE_VIEWS.get(), before + 1);

    // Prove the zero: no debug-layer error so far, and the counter fires on a real one.
    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "debug layer errors in the start sequence (see the log)");
        let bad = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 0, Height: 0, ..tex };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut out: P = std::ptr::null_mut();
        let _ = crate::errors_expected(|| call!(dev, 27, fn(*const D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS, *const D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, *const D3D12_CLEAR_VALUE, *const GUID, *mut P) -> HRESULT,
            &props, D3D12_HEAP_FLAG_NONE, &bad, D3D12_RESOURCE_STATE_COMMON, std::ptr::null(), &NO_IID, &mut out));
        assert!(debug_errors() > errors_before, "the debug-layer counter did not fire on a bad resource");
    } else {
        host::log!("gfx test: no debug layer on this machine: the error count was not checked");
    }
}

/// The unversioned serializer gives a blob the device-free deserializer reads as 1.0, and the
/// device id export holds the id.
#[test]
fn the_unversioned_serializer_and_the_device_id() {
    let find = |n: &str| exports().iter().find(|e| e.name == n).unwrap().addr;
    let ser: unsafe extern "system" fn(*const D3D12_ROOT_SIGNATURE_DESC, D3D_ROOT_SIGNATURE_VERSION, *mut Option<ID3DBlob>, *mut Option<ID3DBlob>) -> HRESULT = unsafe { transmute(find("D3D12SerializeRootSignature")) };
    let d = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&d, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, std::ptr::null_mut()) }.is_ok());
    let blob = blob.unwrap();
    let mut de: Option<ID3D12RootSignatureDeserializer> = None;
    unsafe { D3D12CreateRootSignatureDeserializer(blob.GetBufferPointer(), blob.GetBufferSize(), &ID3D12RootSignatureDeserializer::IID, &mut de as *mut _ as *mut *mut c_void) }.unwrap();
    let back = unsafe { &*de.unwrap().GetRootSignatureDesc() };
    assert!(back.Flags.contains(d.Flags), "the game's flags kept (gfx adds its own)");
    assert!(unsafe { ser(std::ptr::null(), D3D_ROOT_SIGNATURE_VERSION_1_0, &mut None, std::ptr::null_mut()) }.is_err());
    assert_eq!(unsafe { *(find("IID_ID3D12Device") as *const GUID) }, ID3D12Device::IID);
}

#[test]
fn every_unwritten_slot_is_a_distinct_named_stop() {
    // The entries under the recording thunks (`record_table`): each slot's own function.
    let t: Vec<usize> = (0..SLOTS).map(|s| if under_record(s) == 0 { unsafe { *table(Kind::List).add(s) } } else { under_record(s) }).collect();
    // Unwritten slots are all different functions (each knows its table and slot).
    let mut seen: Vec<usize> = t.to_vec();
    seen.sort();
    seen.dedup();
    // Shared answers: 131 and 132 by name; 41/43 and 42/44 (root constant buffers bound as raw
    // root shader-resource views, roots.rs) have identical bodies the linker may fold.
    let shared: Vec<(usize, usize)> = (0..SLOTS).flat_map(|i| (i + 1..SLOTS).map(move |j| (i, j))).filter(|&(i, j)| t[i] == t[j]).collect();
    assert!(shared.iter().all(|p| [(41, 43), (42, 44), (131, 132)].contains(p)), "list slots sharing a function: {shared:?}");
    assert!(shared.contains(&(131, 132)));
    let d = unsafe { std::slice::from_raw_parts(table(Kind::Device), SLOTS) };
    assert_ne!(d[200], t[200]);
}

#[test]
fn device_creation_fits_the_games_stack() {
    // The game's entry thread has the exe's 1 MiB stack; test threads have 2 MiB.
    use_warp();
    let ok = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().is_ok()).unwrap().join().unwrap();
    assert!(ok);
}

/// PLAN 6 and 17.1's theory, tried before the world runs: translating at the call is cheap enough
/// on the game's threads. Synthetic frames at the world's call counts per present (the plan's
/// census), made through our tables exactly as the game calls them, on trivial programs and
/// tiny resources so the card's own work is near zero. Per frame: milliseconds inside gfx on the
/// calling thread by method family (the calls do nothing but enter gfx), and the card's time.
/// Mesh dispatches (about 290 a present) are not in it: no console list slot for them is known.
///
/// Run alone (one device a process), in release for honest numbers (no debug layer, optimized):
///   cargo test -p gfx --release --offline load_probe_warp -- --ignored --nocapture
///   cargo test -p gfx --release --offline load_probe_card -- --ignored --nocapture
fn load_probe(warp: bool) {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    if warp {
        use_warp();
    }
    let _window = hidden_window();
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    let (mut alloc, mut list): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut alloc).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], alloc, std::ptr::null_mut(), &NO_IID, &mut list).is_ok());
    assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut fence).is_ok());
    let mut dispatch_sig: P = std::ptr::null_mut();
    {
        let arg = [2u32, 0, 0, 0];
        #[repr(C)]
        struct Sig(u32, u32, *const [u32; 4], u32);
        assert!(call!(dev, 41, fn(*const Sig, P, *const GUID, *mut P) -> HRESULT, &Sig(12, 1, &arg, 0), std::ptr::null_mut(), &NO_IID, &mut dispatch_sig).is_ok());
    }

    // The game's view table (placed heap, ring at its end) and a buffer at a game address.
    let slots = 1_245_184usize;
    let table = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, slots * 32, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) } as usize;
    let ring = table + (slots - 262_144) * 32;
    RING_HINTS.lock().unwrap().push(ring as u64);
    let mut vheap: P = std::ptr::null_mut();
    let vd = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: slots as u32, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 1 };
    assert!(unsafe { make_placed(dev, &vd, table, &mut vheap) }.is_ok());
    let buf = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let upload = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ);
    let fake = 0x5000_0000_0000usize;
    mem::set_home(fake, 1 << 16, &real_resource(upload).unwrap(), 0);
    let mut p: *mut u32 = std::ptr::null_mut();
    assert!(call!(upload, 8, fn(u32, *const D3D12_RANGE, *mut *mut u32) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
    unsafe { std::slice::from_raw_parts_mut(p, 4).copy_from_slice(&[1, 1, 1, 0]) };
    let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), std::ptr::null_mut(), &null_srv, table + 7 * 32);

    // A root signature as the game's: a three-view table, four root constants, a root view.
    let ser: unsafe extern "system" fn(*const D3D12_VERSIONED_ROOT_SIGNATURE_DESC, *mut Option<ID3DBlob>, *mut Option<ID3DBlob>) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12SerializeVersionedRootSignature").unwrap().addr) };
    let range = D3D12_DESCRIPTOR_RANGE1 { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 3, ..Default::default() };
    let ps = [
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 0, RegisterSpace: 1, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
    ];
    let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 3, pParameters: ps.as_ptr(), ..Default::default() } } };
    let mut blob: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs, &mut blob, std::ptr::null_mut()) }.is_ok());
    let blob = blob.unwrap();
    let mut root: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob.GetBufferPointer(), blob.GetBufferSize(), &NO_IID, &mut root).is_ok());
    // Two trivial compute pipelines over it (made directly: their creation is not per frame).
    let src = "[numthreads(1,1,1)] void main() {}";
    let mut code: Option<ID3DBlob> = None;
    assert!(unsafe { D3DCompile(src.as_ptr() as *const c_void, src.len(), windows::core::s!("probe"), None, None, windows::core::s!("main"), windows::core::s!("cs_5_1"), 0, 0, &mut code, None) }.is_ok());
    let code = code.unwrap();
    let pipelines: Vec<P> = (0..2)
        .map(|_| {
            let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(unsafe { typed::<ID3D12RootSignature>(root) }.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: unsafe { code.GetBufferPointer() }, BytecodeLength: unsafe { code.GetBufferSize() } },
                ..Default::default()
            };
            let p: ID3D12PipelineState = unsafe { device().unwrap().CreateComputePipelineState(&d) }.unwrap();
            let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
            wrap(Kind::Pipeline, p) as P
        })
        .collect();

    // The card's time: two timestamps of the probe's own around each frame's commands.
    let dev12 = device().unwrap();
    let mut qh: Option<ID3D12QueryHeap> = None;
    unsafe { dev12.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut qh) }.unwrap();
    let qh = qh.unwrap();
    let rb = D3D12_RESOURCE_DESC { Width: 16, ..buf };
    let mut back: Option<ID3D12Resource> = None;
    unsafe { dev12.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rb, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back) }.unwrap();
    let back = back.unwrap();
    let mut freq = 0u64;
    assert!(call!(queue, 18, fn(*mut u64) -> HRESULT, &mut freq).is_ok());

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);
    let buf_at = D3D12_RESOURCE_DESC { Width: 256, ..buf };
    let srv_at = |k: usize| {
        SrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
            },
            (fake + 0x100 * (k % 64)) as u64,
            0x40,
            0,
            0,
        )
    };
    // One global barrier group: compute writes to compute reads (sync 0x80, access UAV 0x10).
    let barrier = [0x80u32, 0x80, 0x10, 0x10];
    let group = [1u64 << 32, barrier.as_ptr() as u64];
    let consts = [1u32, 2, 3, 4];
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();

    // Per present, the world's census (PLAN): family, calls.
    const FAMILIES: [(&str, usize); 13] = [
        ("graphics root-table binds", 3400),
        ("ExecuteIndirect", 1450),
        ("root views", 1400),
        ("root-constant sets", 1400),
        ("pipeline sets", 1040),
        ("compute root-table binds", 670),
        ("dispatches", 300),
        ("enhanced barriers", 170),
        ("views made at an address", 3700),
        ("constant-buffer views", 1600),
        ("descriptor copies", 950),
        ("fence polls", 1500),
        ("list open, heaps, close, submit, signal", 1),
    ];
    let frames = 60;
    let mut totals = [0f64; FAMILIES.len()];
    let mut card = 0f64;
    for frame in 0..frames + 5 {
        let mut ms = [0f64; FAMILIES.len()];
        let t = std::time::Instant::now();
        assert!(call!(alloc, 8, fn() -> HRESULT,).is_ok());
        assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
        let heaps = [vheap];
        call!(list, 32, fn(u32, *const P), 1, heaps.as_ptr());
        call!(list, 33, fn(P), root);
        call!(list, 34, fn(P), root);
        ms[12] += t.elapsed().as_secs_f64() * 1e3;
        unsafe {
            let (v, r) = pc::<List>(list);
            (v.EndQuery)(r, qh.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
        for (f, &(_, n)) in FAMILIES.iter().enumerate().take(12) {
            let t = std::time::Instant::now();
            for k in 0..n {
                match f {
                    0 => call!(list, 36, fn(u32, u64), 0, (ring + 32 * (k % 4096)) as u64),
                    1 => call!(list, 61, fn(P, u32, P, u64, P, u64), dispatch_sig, 1, upload, 0, std::ptr::null_mut(), 0),
                    2 => call!(list, 44, fn(u32, u64), 2, (fake + 0x100 * (k % 64)) as u64),
                    3 => call!(list, 40, fn(u32, u32, *const u32, u32), 1, 4, consts.as_ptr(), 0),
                    4 => call!(list, 25, fn(P), pipelines[k % 2]),
                    5 => call!(list, 35, fn(u32, u64), 0, (ring + 32 * (k % 4096)) as u64),
                    6 => call!(list, 14, fn(u32, u32, u32), 1, 1, 1),
                    7 => call!(list, 146, fn(u32, *const [u64; 2]), 1, &group),
                    8 => call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &buf_at, &srv_at(k), ring + 32 * (8192 + k % 4096)),
                    9 => call!(dev, 17, fn(*const (u64, u32), usize), &((fake + 0x100 * (k % 64)) as u64, 256u32), ring + 32 * (16384 + k % 4096)),
                    10 => call!(dev, 24, fn(u32, usize, usize, u32), 1, ring + 32 * (24576 + k % 4096), table + 7 * 32, 0),
                    _ => {
                        call!(fence, 8, fn() -> u64,);
                    }
                }
            }
            ms[f] += t.elapsed().as_secs_f64() * 1e3;
        }
        let t = std::time::Instant::now();
        unsafe {
            let (v, r) = pc::<List>(list);
            (v.EndQuery)(r, qh.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            (v.ResolveQueryData)(r, qh.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, back.as_raw(), 0);
        }
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
        let lists = [list];
        call!(queue, 35, fn(u32, *const P, u64, u32), 1, lists.as_ptr(), 0, 0);
        let value = frame as u64 + 1;
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, value).is_ok());
        ms[12] += t.elapsed().as_secs_f64() * 1e3;
        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, value, event).is_ok());
        unsafe { WaitForSingleObject(event, INFINITE) };
        let mut q = std::ptr::null_mut();
        unsafe { back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut q)) }.unwrap();
        let s = unsafe { std::slice::from_raw_parts(q as *const u64, 2) };
        let card_ms = s[1].saturating_sub(s[0]) as f64 * 1e3 / freq as f64;
        unsafe { back.Unmap(0, Some(&D3D12_RANGE::default())) };
        if frame >= 5 {
            for (a, b) in totals.iter_mut().zip(ms) {
                *a += b;
            }
            card += card_ms;
        }
    }
    let per = |x: f64| x / frames as f64;
    println!("load probe on {} ({frames} frames after 5 warm-up), per frame:", if warp { "WARP" } else { "the card" });
    let sum: f64 = totals.iter().sum();
    for (k, &(name, n)) in FAMILIES.iter().enumerate() {
        println!("  {:>8.3} ms  {:>5} calls  {:>7.3} us a call  {name}", per(totals[k]), n, per(totals[k]) * 1e3 / n as f64);
    }
    println!("  {:>8.3} ms  inside gfx on the calling thread, all families", per(sum));
    // The driver's own share of a view: the same raw buffer view made straight into a
    // processor-only heap, 3,700 times, not through gfx.
    let cpu: ID3D12DescriptorHeap = unsafe { dev12.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 4096, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }) }.unwrap();
    let start = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let incr = unsafe { dev12.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let raw = real_resource(upload).unwrap();
    let t = std::time::Instant::now();
    for k in 0..3700 {
        unsafe { dev12.CreateShaderResourceView(&raw, Some(&srv_at(k).0), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + (k % 4096) * incr }) };
    }
    let base = t.elapsed().as_secs_f64() * 1e3;
    println!("  {:>8.3} ms   3700 calls  {:>7.3} us a call  driver baseline: the same view made directly (not through gfx), once", base, base * 1e3 / 3700.0);
    // And a descriptor copy (what a cached view costs): one made view copied 3,700 times.
    let t = std::time::Instant::now();
    for k in 0..3700 {
        unsafe { dev12.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + (1 + k % 4095) * incr }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }
    let copy = t.elapsed().as_secs_f64() * 1e3;
    println!("  {:>8.3} ms   3700 calls  {:>7.3} us a call  driver baseline: a descriptor copy", copy, copy * 1e3 / 3700.0);
    println!("  {:>8.3} ms  card time (timestamps around the frame's commands)", per(card));
    assert!(sum > 0.0);
}

#[test]
#[ignore]
fn load_probe_warp() {
    load_probe(true)
}

#[test]
#[ignore]
fn load_probe_card() {
    load_probe(false)
}

/// Whether this machine's runtime takes barrier layout 31 itself (Direct3D 12's
/// DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE, the game's frame-end layout for its
/// targets), and that each substitute gfx can send for it (COMMON, GENERIC_READ, SHADER_RESOURCE:
/// `VICTORY_LAYOUT31`) takes the game's own pair cleanly: frame 1 ends RENDER_TARGET -> 31 with
/// sync and access after NONE / NO_ACCESS, frame 2 begins 31 -> RENDER_TARGET with sync and access
/// before NONE / NO_ACCESS, in two submissions, on WARP with the debug layer. Answered: the three
/// substitutes give no error on every runtime (a warning that barrier-only lists could say NONE
/// everywhere is expected). 31 itself depends on the runtime, and gfx never sends it, so it is
/// printed, not judged: the Windows 11 runtime refuses it at Close ("LayoutAfter UNKNOWN (31) is
/// incompatible with command list type DIRECT"); the Agility SDK 1.620 runtime takes it.
#[test]
fn layout_31_pair_on_this_runtime() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        crate::debug_first();
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        let dev: ID3D12Device10 = d.unwrap().cast().unwrap();
        let Ok(iq) = dev.cast::<ID3D12InfoQueue>() else {
            println!("no debug layer here: layout 31 not checked");
            return;
        };
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut value = 0;
        // (layout sent for 31, whether it must be taken: None for 31 itself, the runtime's choice)
        for (sub, ok) in [(31, None), (0, Some(true)), (1, Some(true)), (6, Some(true))] {
            iq.ClearStoredMessages();
            let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default() };
            let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut real: *mut c_void = std::ptr::null_mut();
            let hr = (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_RENDER_TARGET, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut real);
            assert!(hr.is_ok(), "{hr:?}");
            let tex = ID3D12Resource::from_raw(real);
            let tb = |sb: i32, sa: i32, ab: u32, aa: u32, lb: i32, la: i32| D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(sb), SyncAfter: D3D12_BARRIER_SYNC(sa), AccessBefore: D3D12_BARRIER_ACCESS(ab as i32), AccessAfter: D3D12_BARRIER_ACCESS(aa as i32),
                LayoutBefore: D3D12_BARRIER_LAYOUT(lb), LayoutAfter: D3D12_BARRIER_LAYOUT(la), pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() }, Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
            };
            // The game's values from the card runs, with `sub` for its 31.
            let pair = [[tb(0x40, 0, 0x8, 0x8000_0000, 2, sub)], [tb(0, 0x40, 0x8000_0000, 0x8, sub, 2)]];
            let mut closed = true;
            for b in &pair {
                let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None).unwrap();
                // D3D12 hands back one device per adapter in a process: this is gfx's WARP device,
                // so 31's refusal reaches gfx's message callback too (expected, on this thread only).
                let closed_ok = crate::errors_expected(|| {
                    l.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }]);
                    l.Close().is_ok()
                });
                if !closed_ok {
                    closed = false;
                    break;
                }
                q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
                value += 1;
                q.Signal(&fence, value).unwrap();
                while fence.GetCompletedValue() < value {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            let mut text = Vec::new();
            for i in 0..iq.GetNumStoredMessages() {
                let mut n = 0usize;
                let _ = iq.GetMessage(i, None, &mut n);
                let mut buf = vec![0u64; n / 8 + 1];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                if iq.GetMessage(i, Some(m), &mut n).is_ok() && (*m).Severity.0 <= 1 {
                    text.push(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength.saturating_sub(1))).into_owned());
                }
            }
            println!("layout 31 sent as {sub}: closed {closed}, messages {text:?}");
            if let Some(ok) = ok {
                assert_eq!(closed && text.is_empty(), ok, "layout {sub}: closed {closed}, {text:?}");
            }
            assert!(dev.GetDeviceRemovedReason().is_ok());
            drop(pair.into_iter().flatten().map(|b| std::mem::ManuallyDrop::into_inner(b.pResource)).collect::<Vec<_>>());
        }
    }
}

/// The owner's rule: Direct3D errors are a ledger, and the run goes on. Two different bad calls
/// and one made a thousand times (its text's numbers differ each time) give three rows with those
/// counts, and nothing stops. The bad calls return an HRESULT: a void call (a view) that fails
/// validation makes the debug layer remove the device.
#[test]
fn d3d_errors_are_a_ledger_and_the_run_goes_on() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    if !debug_layer_on() {
        println!("no debug layer here: the ledger not checked");
        return;
    }
    let made = |d: D3D12_RESOURCE_DESC| unsafe {
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_ok()
    };
    let tex = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 4, Height: 4, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let rows = |part: &str| d3d_ledger::rows_with(part);
    let sum = |part: &str| rows(part).iter().map(|r| r.2).sum::<u64>();
    // More mip levels than a 4x4 texture has; a texture with no format; a buffer that is not
    // row-major, 1,000 times at different widths.
    let parts = ["MipLevels", "Format", "Layout"];
    let was: Vec<u64> = parts.iter().map(|p| sum(p)).collect();
    made(D3D12_RESOURCE_DESC { MipLevels: 9, ..tex });
    made(D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_UNKNOWN, ..tex });
    for k in 0..1000 {
        made(D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096 + 256 * k, Height: 1, Format: DXGI_FORMAT_UNKNOWN, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..tex });
    }
    let all: Vec<_> = parts.iter().map(|p| rows(p)).collect();
    println!("ledger rows: {all:?}");
    let grew: Vec<u64> = parts.iter().zip(&was).map(|(p, w)| sum(p) - w).collect();
    assert_eq!(grew, [1, 1, 1000], "rows {all:?}");
    assert!(rows("Layout").iter().any(|r| r.2 >= 1000), "one row for the repeated call: {all:?}");
    assert!(rows("Device removal").is_empty(), "the bad calls removed the device");
    // Addresses, numbers and quoted names vary between instances of one message.
    assert_eq!(d3d_ledger::normalise("Resource 0x1F84DCD000 slice 12 named 'game list 4'"), d3d_ledger::normalise("Resource 0x2a slice 7 named 'x'"));
}

#[test]
fn engine_buffer_views_keep_the_titles_form_on_their_line() {
    // structured, stride 24: on its line, and clamped when past what the buffer holds
    assert_eq!(title_first(48, 1000, 24, 10, false), Some((2, 10)));
    assert_eq!(title_first(40, 1000, 24, 10, false), None);
    assert_eq!(title_first(48, 200, 24, 10, false), Some((2, 8)));
    assert_eq!(title_first(48, 20, 24, 10, false), None);
    // raw: 16-byte line, first element in 4-byte units
    assert_eq!(title_first(32, u64::MAX, 4, 8, true), Some((8, 8)));
    assert_eq!(title_first(36, u64::MAX, 4, 8, true), None);
    // the console's views carry a format and a stride: typed where they agree, else structured
    // The host ring (the fixed fold, VICTORY_RING_FOLD=1): the game's (X-715: 216 chunks of 4,096
    // slots, read from the game) where it fits; on the 3080's 1,000,000 beside the game's 360,448
    // other slots, 108 chunks (the most that divide 216 in 574,016 slots); a ring that is no whole
    // number of chunks and does not fit has none.
    assert_eq!(views::ring_size(884_736, 4096, 360_448, 1 << 21), Some(884_736));
    assert_eq!(views::ring_size(884_736, 4096, 360_448, 1_000_000), Some(108 * 4096));
    assert_eq!(views::ring_size(884_736 + 1, 4096, 360_448, 1_000_000), None);
    assert_eq!(title_buffer_form(DXGI_FORMAT_R8G8B8A8_UNORM, 4), (DXGI_FORMAT_R8G8B8A8_UNORM, 0));
    assert_eq!(title_buffer_form(DXGI_FORMAT_R8G8B8A8_UNORM, 16), (DXGI_FORMAT_UNKNOWN, 16));
    assert_eq!(title_buffer_form(DXGI_FORMAT_UNKNOWN, 24), (DXGI_FORMAT_UNKNOWN, 24));
}

/// A cube-array view of a depth texture (the lights' shadow cubes) is made a 2D-array view of
/// the same faces, which is how the console's light programs read it; a colour texture's stays
/// a cube array. Neither raises a debug-layer error.
#[test]
fn a_depth_textures_cube_array_view_is_made_a_view_of_its_faces() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    let was = errors();
    let texture = |format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 12, MipLevels: 1, Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, state, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, ..Default::default() }) }.unwrap();
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let view = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MostDetailedMip: 0, MipLevels: 1, First2DArrayFace: 0, NumCubes: 2, ResourceMinLODClamp: 0.0 } },
    };
    let n = viewcache::FACES.get();
    let colour = texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    viewcache::srv(&dev, colour.as_raw(), Some(&view(DXGI_FORMAT_R8G8B8A8_UNORM)), at);
    assert_eq!(viewcache::FACES.get(), n, "a colour texture's cube-array view stays one");
    let depth = texture(DXGI_FORMAT_R16_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    viewcache::srv(&dev, depth.as_raw(), Some(&view(DXGI_FORMAT_R16_UNORM)), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize });
    assert_eq!(viewcache::FACES.get(), n + 1, "the depth texture's is made a view of its faces");
    let rd = unsafe { depth.GetDesc() };
    assert_eq!(view_dim(Some(rd), Some(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0)), D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32, "and recorded as a 2D array");
    assert_eq!(view_dim(Some(unsafe { colour.GetDesc() }), Some(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0)), D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0 as u32);
    if debug_layer_on() {
        assert_eq!(errors(), was, "no debug-layer error from either view");
    }
}

/// The depth twin (twin.rs) on an R16 depth cube: the game's barriers into the unordered layout,
/// between unordered and target, and out to shader reads, whole and for one slice, rewritten and
/// carried by the twin's copies, raise no error on the debug layer.
#[test]
fn a_depth_twin_carries_the_bytes_at_the_games_barriers() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    if !debug_layer_on() {
        println!("no debug layer here: not checked");
        return;
    }
    let dev: ID3D12Device10 = dev.cast().unwrap();
    for f in [DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS] {
    let planar = f != DXGI_FORMAT_R16_TYPELESS;
    let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 6, MipLevels: 1, Format: f, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default() };
    assert!(twin::wanted(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, &d));
    assert!(!twin::wanted(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0, &d));
    let depth: ID3D12Resource = unsafe {
        let mut r = std::ptr::null_mut();
        let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &d, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r).unwrap();
        ID3D12Resource::from_raw(r)
    };
    let tw = twin::make(&dev, &d).expect("the twin");
    let twin = tw.resources().next().unwrap().clone();
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    let was = errors();
    // The view the game's would be made as: all six slices, the twin's colour reading.
    if !planar {
        assert_eq!(twin::view_format(DXGI_FORMAT_UNKNOWN, &twin), DXGI_FORMAT_R16_UNORM);
        assert_eq!(twin::view_format(DXGI_FORMAT_D16_UNORM, &twin), DXGI_FORMAT_R16_UNORM);
    }
    assert_eq!(tw.plane(1).is_some(), planar, "a stencil twin for the two-plane formats");
    unsafe {
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let v = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: twin::view_format(DXGI_FORMAT_R16_TYPELESS, &twin),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { ArraySize: 6, ..Default::default() } },
        };
        dev.CreateUnorderedAccessView(&twin, None, Some(&v), heap.GetCPUDescriptorHandleForHeapStart());
    }
    let (rt, ua, dsw, srv) = (D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32);
    unsafe {
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        let w = |lo: i32, hi: i32| lo as u32 as u64 | (hi as u32 as u64) << 32;
        let acc = |l: u32| match l as i32 {
            x if x == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 => D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
            x if x == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
            x if x == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 => D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0,
            _ => D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        };
        // A game barrier as list_enhanced_barriers rewrites and sends it, with the twin's copies.
        let game = |before: u32, after: u32, sub: [u64; 3]| {
            let mut e = [w(D3D12_BARRIER_SYNC_ALL.0, D3D12_BARRIER_SYNC_ALL.0), w(acc(before), acc(after)), 0, depth.as_raw() as u64, sub[0], sub[1], sub[2], 0];
            let (mut b, mut af) = (before, after);
            let op = twin::rewrite(&mut e, &tw, &mut b, &mut af);
            e[2] = b as u64 | (af as u64) << 32;
            if op == Some(twin::Op::Leave) {
                twin::leave(&l, &depth, &tw, sub, &[]);
            }
            let g = [1u64 | 1 << 32, e.as_ptr() as u64];
            (Interface::vtable(&l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP);
            if op == Some(twin::Op::Enter) {
                twin::enter(&l, &depth, &tw, sub);
            }
            if op == Some(twin::Op::Inside) {
                twin::inside(l.as_raw(), &l, &tw);
            }
            op
        };
        let all = [u32::MAX as u64, 0, 0];
        // Mips 0..1, slices 2..3, plane 0..1.
        let slice2 = [1u64 << 32, 2 | 1 << 32, (if planar { 2u64 } else { 1 }) << 32];
        assert_eq!(game(dsw, ua, all), Some(twin::Op::Enter));
        assert_eq!(game(ua, rt, all), if planar { Some(twin::Op::Inside) } else { None });
        assert_eq!(game(rt, srv, all), Some(twin::Op::Leave));
        assert_eq!(game(srv, ua, slice2), Some(twin::Op::Enter));
        assert_eq!(game(ua, dsw, slice2), Some(twin::Op::Leave));
        assert_eq!(game(dsw, srv, slice2), None);
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&f, 1).unwrap();
        while f.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
    }
    assert_eq!(errors(), was, "format {}: the twin's barriers and copies raised errors: {:?}", f.0, d3d_ledger::rows_with(""));
    }
}

/// The stencil-family twins' copies: each plane of a D24S8 or D32S8 texture copies to and from a
/// one-plane colour texture (stencil R8, depth R32), subresource by subresource, with no error.
#[test]
fn depth_stencil_planes_copy_to_and_from_colour_textures() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    if !debug_layer_on() {
        println!("no debug layer here: not checked");
        return;
    }
    let make = |f, flags| unsafe {
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: f, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
        r.unwrap()
    };
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    for (name, ds, plane, tw) in [("d24s8 stencil->r8", DXGI_FORMAT_R24G8_TYPELESS, 1u32, DXGI_FORMAT_R8_TYPELESS), ("d32s8 stencil->r8", DXGI_FORMAT_R32G8X24_TYPELESS, 1, DXGI_FORMAT_R8_TYPELESS), ("d32s8 depth->r32", DXGI_FORMAT_R32G8X24_TYPELESS, 0, DXGI_FORMAT_R32_TYPELESS), ("d24s8 depth->r32", DXGI_FORMAT_R24G8_TYPELESS, 0, DXGI_FORMAT_R32_TYPELESS)] {
        let depth = make(ds, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let twin = make(tw, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let was = errors();
        unsafe {
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
            let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i } };
            let t = |r: &ID3D12Resource, from, to| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: from, StateAfter: to }) },
                ..Default::default()
            };
            l.ResourceBarrier(&[t(&depth, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE), t(&twin, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            l.CopyTextureRegion(&loc(&twin, 0), 0, 0, 0, &loc(&depth, plane), None);
            l.ResourceBarrier(&[t(&depth, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST), t(&twin, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyTextureRegion(&loc(&depth, plane), 0, 0, 0, &loc(&twin, 0), None);
            let _ = l.Close();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            while f.GetCompletedValue() < 1 { std::thread::yield_now(); }
        }
        assert_eq!(errors(), was, "{name}: {:?}", d3d_ledger::rows_with(""));
    }
}

/// lane H: the depth and stencil reads of the two-plane depth textures (D32S8 made 19, the
/// console's D16S8 made 45): each plane's own formats are views of the texture, not another
/// family (8cb469b made them null), and the device takes them on the debug layer.
#[test]
fn planar_depth_reads_are_views_of_their_texture() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    if !debug_layer_on() {
        println!("no debug layer here: not checked");
        return;
    }
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    for (tex, views) in [(DXGI_FORMAT_R32G8X24_TYPELESS, [(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0u32), (DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1)]), (DXGI_FORMAT_D24_UNORM_S8_UINT, [(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 0), (DXGI_FORMAT_X24_TYPELESS_G8_UINT, 1)]), (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, [(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0), (DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1)])] {
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: tex, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_DEPTH_WRITE, None, &mut r) }.unwrap();
        let r = r.unwrap();
        let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
        for (f, plane) in views {
            assert!(viewcache::format_fits(r.as_raw(), f), "format {} on {} judged another family", f.0, tex.0);
            let was = errors();
            let v = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: f,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: plane, ..Default::default() } },
            };
            unsafe { dev.CreateShaderResourceView(&r, Some(&v), heap.GetCPUDescriptorHandleForHeapStart()) };
            assert_eq!(errors(), was, "view {} plane {plane} of {}: {:?}", f.0, tex.0, d3d_ledger::rows_with(""));
        }
        // Another family stays null.
        assert!(!viewcache::format_fits(r.as_raw(), DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!viewcache::format_fits(r.as_raw(), if tex.0 <= 22 { DXGI_FORMAT_R24_UNORM_X8_TYPELESS } else { DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS }));
    }
}

/// w-r3o: an unordered-access view of a texture in a format outside its cast class is made null,
/// as a shader-resource view is (the unordered path made it: an invalid view on the PC); one in
/// its class is made. Both on the debug layer with no error.
#[test]
fn an_unordered_view_outside_its_textures_class_is_null() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_TYPELESS, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
    let r = r.unwrap();
    let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let view = |f: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: f, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } } };
    let (e0, other0) = (errors(), viewcache::OTHER_FAMILY.get());
    viewcache::uav(&dev, r.as_raw(), std::ptr::null_mut(), Some(&view(DXGI_FORMAT_R32_UINT)), at);
    assert_eq!(viewcache::OTHER_FAMILY.get(), other0, "R32_UINT on R32_TYPELESS: in its class, made");
    viewcache::uav(&dev, r.as_raw(), std::ptr::null_mut(), Some(&view(DXGI_FORMAT_R16_FLOAT)), at);
    assert_eq!(viewcache::OTHER_FAMILY.get(), other0 + 1, "R16_FLOAT on R32_TYPELESS: another class, null");
    if debug_layer_on() {
        assert_eq!(errors(), e0, "no debug-layer error: {:?}", d3d_ledger::rows_with(""));
    }
}

/// lane H: the depth twin's bytes, compared both ways on WARP's debug layer, for the two-plane
/// formats the game's 1440p targets use (D32S8 made 19: depth R32 and stencil R8 twins; the
/// console's D16S8 made 45: the stencil twin). Depth -> twin: each slice cleared to its own depth
/// and stencil through a depth view, the game's barrier into the unordered layout, each twin
/// subresource read back. Twin -> depth: the twins written through their unordered views (a
/// whole value and a rect of another), the game's barrier out of it, each plane of the depth
/// texture read back through its copyable footprint.
#[test]
fn depth_twin_bytes_go_across_both_ways() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    if !debug_layer_on() {
        println!("no debug layer here: not checked");
        return;
    }
    let dev: ID3D12Device10 = dev.cast().unwrap();
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    const W: u32 = 64;
    const H: u32 = 32;
    const SLICES: u32 = 2;
    // (depth texture format, its depth view's format, whether the depth plane has a twin)
    for (f, dsv_format, depth_twin) in [(DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, true), (DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT, false), (DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, true)] {
        let was = errors();
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: W as u64, Height: H, DepthOrArraySize: SLICES as u16, MipLevels: 1, Format: f, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default() };
        let depth: ID3D12Resource = unsafe {
            let mut r = std::ptr::null_mut();
            let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &d, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r).unwrap();
            ID3D12Resource::from_raw(r)
        };
        let tw = twin::make(&dev, &d).expect("the twin");
        assert_eq!(tw.plane(0).is_some(), depth_twin);
        let stencil = tw.plane(1).expect("a stencil twin").clone();
        let dz = |s: u32| [0.25f32, 0.5][s as usize];
        let ds = |s: u32| [0x5au8, 0xa5][s as usize];
        // Written through the twins: (whole, rect over the left half) per slice.
        let tz = |s: u32| [(0.75f32, 0.125f32), (0.875, 0.375)][s as usize];
        let ts = |s: u32| [(0xc3u8, 0x3cu8), (0x11, 0x22)][s as usize];
        // Readback: (resource, subresource, footprint in one buffer).
        let mut reads: Vec<(ID3D12Resource, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> = Vec::new();
        let mut total = 0u64;
        let mut plan = |r: &ID3D12Resource, sub: u32| {
            let rd = unsafe { r.GetDesc() };
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut size = 0u64;
            unsafe { dev.GetCopyableFootprints(&rd, sub, 1, total, Some(&mut fp), None, None, Some(&mut size)) };
            total = (fp.Offset + size).next_multiple_of(512);
            reads.push((r.clone(), sub, fp));
        };
        // Depth -> twin reads (the twins' subresources), then twin -> depth reads (both planes).
        for s in 0..SLICES {
            if let Some(z) = tw.plane(0) {
                plan(z, s);
            }
            plan(&stencil, s);
        }
        let first_depth_read = (SLICES * if depth_twin { 2 } else { 1 }) as usize;
        for p in 0..2 {
            for s in 0..SLICES {
                plan(&depth, s + p * SLICES);
            }
        }
        let rb: ID3D12Resource = unsafe {
            let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r).unwrap();
            r.unwrap()
        };
        unsafe {
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
            let tb = |r: &ID3D12Resource, sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC), acc: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS), lay: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT)| {
                let b = [D3D12_TEXTURE_BARRIER {
                    SyncBefore: sync.0,
                    SyncAfter: sync.1,
                    AccessBefore: acc.0,
                    AccessAfter: acc.1,
                    LayoutBefore: lay.0,
                    LayoutAfter: lay.1,
                    pResource: std::mem::transmute_copy(r),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                }];
                l.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }]);
            };
            let copy_out = |i: usize| {
                let (r, sub, fp) = &reads[i];
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub } };
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
                l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            };
            // The game's barrier, as list_enhanced_barriers rewrites and sends it, with the twin's copies.
            let w = |lo: i32, hi: i32| lo as u32 as u64 | (hi as u32 as u64) << 32;
            let game = |before: D3D12_BARRIER_LAYOUT, after: D3D12_BARRIER_LAYOUT, acc: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS)| {
                let mut e = [w(D3D12_BARRIER_SYNC_ALL.0, D3D12_BARRIER_SYNC_ALL.0), w(acc.0.0, acc.1.0), 0, depth.as_raw() as u64, u32::MAX as u64, 0, 0, 0];
                let (mut b, mut af) = (before.0 as u32, after.0 as u32);
                let op = twin::rewrite(&mut e, &tw, &mut b, &mut af);
                e[2] = b as u64 | (af as u64) << 32;
                if op == Some(twin::Op::Leave) {
                    twin::leave(&l, &depth, &tw, [u32::MAX as u64, 0, 0], &[]);
                }
                let g = [1u64 | 1 << 32, e.as_ptr() as u64];
                (Interface::vtable(&l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP);
                if op == Some(twin::Op::Enter) {
                    twin::enter(&l, &depth, &tw, [u32::MAX as u64, 0, 0]);
                }
                op
            };
            // Depth side: each slice its own depth and stencil.
            let dsv_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: SLICES, ..Default::default() }).unwrap();
            let dsv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
            for s in 0..SLICES {
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr + s as usize * dsv_inc };
                let v = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: dsv_format, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY, Flags: D3D12_DSV_FLAG_NONE, Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: s, ArraySize: 1 } } };
                dev.CreateDepthStencilView(&depth, Some(&v), h);
                l.ClearDepthStencilView(h, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, dz(s), ds(s), None);
            }
            assert_eq!(game(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)), Some(twin::Op::Enter));
            // The twins as entered.
            for r in tw.resources() {
                tb(r, (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY), (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE), (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_SOURCE));
            }
            for i in 0..first_depth_read {
                copy_out(i);
            }
            for r in tw.resources() {
                tb(r, (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW), (D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS), (D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS));
            }
            // Twin side: written through the views gfx makes for the game's (a whole value, then a rect).
            let n = 2 * SLICES;
            let gpu: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap();
            let cpu: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: n, ..Default::default() }).unwrap();
            l.SetDescriptorHeaps(&[Some(gpu.clone())]);
            let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let rect = [windows::Win32::Foundation::RECT { left: 0, top: 0, right: W as i32 / 2, bottom: H as i32 }];
            let mut k = 0u32;
            for s in 0..SLICES {
                // (the game's view format, the twin, whole and rect values as uint)
                let mut jobs: Vec<(DXGI_FORMAT, &ID3D12Resource, u32, u32)> = vec![(DXGI_FORMAT_R8_UINT, &stencil, ts(s).0 as u32, ts(s).1 as u32)];
                if let Some(z) = tw.plane(0) {
                    jobs.push((DXGI_FORMAT_R32_UINT, z, tz(s).0.to_bits(), tz(s).1.to_bits()));
                }
                for (gf, r, whole, part) in jobs {
                    let v = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: twin::view_format(gf, r), ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: s, ArraySize: 1, PlaneSlice: 0 } } };
                    let c = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.GetCPUDescriptorHandleForHeapStart().ptr + (k * inc) as usize };
                    let gc = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: gpu.GetCPUDescriptorHandleForHeapStart().ptr + (k * inc) as usize };
                    let gg = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.GetGPUDescriptorHandleForHeapStart().ptr + (k * inc) as u64 };
                    dev.CreateUnorderedAccessView(r, None, Some(&v), c);
                    dev.CreateUnorderedAccessView(r, None, Some(&v), gc);
                    l.ClearUnorderedAccessViewUint(gg, c, r, &[whole; 4], &[]);
                    l.ClearUnorderedAccessViewUint(gg, c, r, &[part; 4], &rect);
                    k += 1;
                }
            }
            assert_eq!(game(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE)), Some(twin::Op::Leave));
            tb(&depth, (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY), (D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE), (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE));
            for i in first_depth_read..reads.len() {
                copy_out(i);
            }
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
        }
        assert_eq!(errors(), was, "format {}: errors {:?}", f.0, d3d_ledger::rows_with(""));
        let mut p: *mut c_void = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut p)) }.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, total as usize) };
        let texel = |i: usize, x: u32, y: u32| -> u32 {
            let fp = &reads[i].2;
            let size = if fp.Footprint.Format == DXGI_FORMAT_R8_TYPELESS || fp.Footprint.Format == DXGI_FORMAT_R8_UINT { 1 } else { 4 };
            let o = fp.Offset as usize + y as usize * fp.Footprint.RowPitch as usize + x as usize * size;
            if size == 1 { bytes[o] as u32 } else { u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) }
        };
        let mut bad = Vec::new();
        let mut check = |what: String, i: usize, left: u32, right: u32, mask: u32| {
            for (x, want) in [(0, left), (W / 2 - 1, left), (W / 2, right), (W - 1, right)] {
                for y in [0, H - 1] {
                    let got = texel(i, x, y) & mask;
                    if got != want & mask {
                        bad.push(format!("{what} at ({x},{y}): {got:#x}, want {:#x}", want & mask));
                    }
                }
            }
        };
        let mut i = 0;
        for s in 0..SLICES {
            if depth_twin {
                check(format!("format {} depth -> twin, slice {s}", f.0), i, dz(s).to_bits(), dz(s).to_bits(), u32::MAX);
                i += 1;
            }
            check(format!("format {} stencil -> twin, slice {s}", f.0), i, ds(s) as u32, ds(s) as u32, 0xff);
            i += 1;
        }
        for s in 0..SLICES {
            let at = first_depth_read + s as usize;
            if depth_twin {
                check(format!("format {} twin -> depth plane, slice {s}", f.0), at, tz(s).1.to_bits(), tz(s).0.to_bits(), u32::MAX);
            } else {
                // No depth twin: the plane keeps its cleared depth (24-bit unorm in the low bits).
                let d24 = (dz(s) as f64 * 16777215.0).round() as u32;
                check(format!("format {} depth plane kept, slice {s}", f.0), at, d24, d24, 0xff_ffff);
            }
            check(format!("format {} twin -> stencil plane, slice {s}", f.0), at + SLICES as usize, ts(s).1 as u32, ts(s).0 as u32, 0xff);
        }
        unsafe { rb.Unmap(0, None) };
        println!("format {}: {} reads compared, footprint formats {:?}", f.0, reads.len(), reads.iter().map(|r| r.2.Footprint.Format.0).collect::<Vec<_>>());
        assert!(bad.is_empty(), "{bad:#?}");
    }
}

/// lane H, on the card (run alone, holding scratch\port\CARD-RUN): what one depth-twin sync costs
/// at 2560x1440 against the plain cost of one depth copy at that size (a depth texture copied
/// whole to another). Timestamps around each copy, 64 times; the median printed in ms.
/// `cargo test -p gfx --lib twin_sync_cost_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn twin_sync_cost_on_the_card() {
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    let dev: ID3D12Device10 = dev.cast().unwrap();
    let tex = |f: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, layout: D3D12_BARRIER_LAYOUT| -> ID3D12Resource {
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 2560, Height: 1440, DepthOrArraySize: 1, MipLevels: 1, Format: f, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default() };
        unsafe {
            let mut r = std::ptr::null_mut();
            let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &d, layout, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r).unwrap();
            ID3D12Resource::from_raw(r)
        }
    };
    let ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let ua = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let common = D3D12_BARRIER_LAYOUT_COMMON;
    let d32 = tex(DXGI_FORMAT_R32G8X24_TYPELESS, ds, common);
    let d32b = tex(DXGI_FORMAT_R32G8X24_TYPELESS, ds, common);
    let d24 = tex(DXGI_FORMAT_D24_UNORM_S8_UINT, ds, common);
    let d24b = tex(DXGI_FORMAT_D24_UNORM_S8_UINT, ds, common);
    let r32 = tex(DXGI_FORMAT_R32_TYPELESS, ua, common);
    let r8 = tex(DXGI_FORMAT_R8_TYPELESS, ua, common);
    let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(r) }, Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i } };
    // (name, dest, dest sub, source, source sub; None: a whole-resource copy)
    let cases: Vec<(&str, &ID3D12Resource, u32, &ID3D12Resource, Option<u32>)> = vec![
        ("reference: D32S8 depth texture copied whole", &d32b, 0, &d32, None),
        ("reference: D24S8 depth texture copied whole", &d24b, 0, &d24, None),
        ("D32S8 depth plane -> R32 twin", &r32, 0, &d32, Some(0)),
        ("R32 twin -> D32S8 depth plane", &d32, 0, &r32, Some(0)),
        ("D32S8 stencil plane -> R8 twin", &r8, 0, &d32, Some(1)),
        ("R8 twin -> D32S8 stencil plane", &d32, 1, &r8, Some(0)),
        ("D24S8 stencil plane -> R8 twin", &r8, 0, &d24, Some(1)),
        ("R8 twin -> D24S8 stencil plane", &d24, 1, &r8, Some(0)),
    ];
    const N: u32 = 64;
    unsafe {
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let freq = q.GetTimestampFrequency().unwrap() as f64;
        let stamps = 2 * N * cases.len() as u32;
        let qh: ID3D12QueryHeap = { let mut h: Option<ID3D12QueryHeap> = None; dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: stamps, NodeMask: 0 }, &mut h).unwrap(); h.unwrap() };
        let rb: ID3D12Resource = {
            let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: stamps as u64 * 8, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r).unwrap();
            r.unwrap()
        };
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        // Every copy between textures resting in the common layout (the twin's own rule).
        let all = |sync: D3D12_BARRIER_SYNC| {
            let mut bs = Vec::new();
            for r in [&d32, &d32b, &d24, &d24b, &r32, &r8] {
                bs.push(D3D12_TEXTURE_BARRIER { SyncBefore: sync, SyncAfter: sync, AccessBefore: D3D12_BARRIER_ACCESS_COMMON, AccessAfter: D3D12_BARRIER_ACCESS_COMMON, LayoutBefore: common, LayoutAfter: common, pResource: std::mem::transmute_copy(r), Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() }, Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE });
            }
            l.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: bs.len() as u32, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: bs.as_ptr() } }]);
        };
        let mut k = 0;
        for _ in 0..N {
            for (_, dst, ds_, src, ss) in &cases {
                all(D3D12_BARRIER_SYNC_COPY);
                l.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, k);
                match ss {
                    None => l.CopyResource(*dst, *src),
                    Some(s) => l.CopyTextureRegion(&loc(dst, *ds_), 0, 0, 0, &loc(src, *s), None),
                }
                all(D3D12_BARRIER_SYNC_COPY);
                l.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, k + 1);
                k += 2;
            }
        }
        l.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, stamps, &rb, 0);
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let t = std::slice::from_raw_parts(p as *const u64, stamps as usize);
        for (c, (name, ..)) in cases.iter().enumerate() {
            let mut ms: Vec<f64> = (0..N as usize).map(|i| { let at = 2 * (i * cases.len() + c); (t[at + 1] - t[at]) as f64 / freq * 1000.0 }).collect();
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("{name}: median {:.4} ms, min {:.4}, max {:.4}", ms[ms.len() / 2], ms[0], ms[ms.len() - 1]);
        }
        rb.Unmap(0, None);
    }
}

/// Hardware probe: measure `GetResourceAllocationInfo3` size & alignment for standard 2D/array
/// depth textures (`ALLOW_DEPTH_STENCIL`) and their colour UAV twins (`ALLOW_UNORDERED_ACCESS`)
/// on the local GPU.
/// `cargo test --profile diag --offline -p gfx --lib depth_twin_alloc_sizes_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn depth_twin_alloc_sizes_on_the_card() {
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    let shapes: &[(u64, u32, u16, DXGI_FORMAT, &str)] = &[
        (768, 768, 6, DXGI_FORMAT_R16_TYPELESS, "large-cube"),
        (2048, 2048, 1, DXGI_FORMAT_R16_TYPELESS, "large-2d"),
        (1024, 1024, 3, DXGI_FORMAT_R16_TYPELESS, "large-3slice"),
        (256, 256, 6, DXGI_FORMAT_R16_TYPELESS, "med-cube"),
        (1024, 1024, 1, DXGI_FORMAT_R16_TYPELESS, "med-2d"),
        (512, 512, 3, DXGI_FORMAT_R16_TYPELESS, "med-3slice"),
        (128, 128, 6, DXGI_FORMAT_R16_TYPELESS, "small-cube"),
        (512, 512, 1, DXGI_FORMAT_R16_TYPELESS, "small-2d"),
        (256, 256, 3, DXGI_FORMAT_R16_TYPELESS, "small-3slice"),
        (2560, 1440, 1, DXGI_FORMAT_R32_TYPELESS, "screen-r32"),
        (1728, 960, 1, DXGI_FORMAT_R32G8X24_TYPELESS, "screen-d32s8"),
    ];
    for &(w, h, a, f, tag) in shapes {
        let dd = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: a,
            MipLevels: 1,
            Format: f,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let da = allocation_of(&dev, &[dd]);
        let td = D3D12_RESOURCE_DESC1 {
            Format: if f == DXGI_FORMAT_R32G8X24_TYPELESS { DXGI_FORMAT_R32_TYPELESS } else { f },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..dd
        };
        let ta = allocation_of(&dev, &[td]);
        println!(
            "{tag:14} {w}x{h}x{a} fmt={}: depth size={:#x} ({:.3} MiB) align={:#x} | twin size={:#x} ({:.3} MiB) align={:#x}",
            f.0,
            da.SizeInBytes,
            da.SizeInBytes as f64 / 1048576.0,
            da.Alignment,
            ta.SizeInBytes,
            ta.SizeInBytes as f64 / 1048576.0,
            ta.Alignment
        );
    }
}

/// The world's calls the old run made and ours had not (ENGINE-ASKS section 5), each through
/// gfx's table by its console slot with the game's arguments, on WARP with the debug layer, each
/// checked by what the card wrote: list slots 14, 26, 28, 29, 30, 37, 39, 43, 45, 51, 61 (every
/// signature kind), 74, 80, 85, 86, 101, 129, 148; device slot 71; slot 6 of a pipeline and a
/// root signature.
#[test]
fn the_worlds_calls_run_through_our_tables_on_warp() {
    world(false)
}

/// The world test's calls timed: microseconds a call of ours through the table against the same
/// Direct3D 12 call made straight on the PC objects. Run alone, in release, with and without the
/// debug layer:
///   $env:VICTORY_D3D_DEBUG = "0"; cargo test -p gfx --release --offline call_costs -- --ignored --nocapture
#[test]
#[ignore]
fn call_costs_on_warp() {
    world(true)
}

fn world(timing: bool) {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    let _window = hidden_window();
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    let (mut alloc, mut list): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut alloc).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], alloc, std::ptr::null_mut(), &NO_IID, &mut list).is_ok());
    assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut fence).is_ok());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    // The game's five signatures (slot 41): Draw, DrawIndexed, Dispatch, DispatchMesh, console 0x69.
    #[repr(C)]
    struct Sig(u32, u32, *const [u32; 4], u32);
    let sigs: Vec<P> = [(16u32, 0u32), (20, 1), (12, 2), (12, 10), (12, 0x69)]
        .iter()
        .map(|&(stride, ty)| {
            let arg = [ty, 0, 0, 0];
            let mut out: P = std::ptr::null_mut();
            assert!(call!(dev, 41, fn(*const Sig, P, *const GUID, *mut P) -> HRESULT, &Sig(stride, 1, &arg, 0), std::ptr::null_mut(), &NO_IID, &mut out).is_ok());
            out
        })
        .collect();

    // The game's view table with its ring.
    let (_, ring, vheap) = view_table(dev);
    // And a shader-visible sampler heap: every list binds both.
    let mut sheap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[1u32, 0x80, 1, 0], &NO_IID, &mut sheap).is_ok());
    // A sampler made there (slot 61) and copied to the next slot with the console's heap type 4
    // (its unbounded sampler heap): a sampler copy on the PC, counted, with no debug-layer error.
    {
        let mut desc = [0u8; 0x54];
        for o in [0x18usize, 0x1c, 0x20] {
            desc[o..o + 4].copy_from_slice(&1u32.to_le_bytes());
        }
        desc[0x40..0x44].copy_from_slice(&1u32.to_le_bytes());
        // (made in a processor-only sampler heap, as the game makes its samplers: X-350)
        let mut made_in: P = std::ptr::null_mut();
        assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[1u32, 0x80, 0, 0], &NO_IID, &mut made_in).is_ok());
        let (from, at) = (call!(made_in, 9, fn() -> usize,), call!(sheap, 9, fn() -> usize,));
        let step = call!(dev, 15, fn(u32) -> u32, 4) as usize;
        assert_eq!(step, call!(dev, 15, fn(u32) -> u32, 1) as usize, "type 4's step is the sampler heap's");
        call!(dev, 61, fn(*const u8, usize), desc.as_ptr(), from);
        let (e, c) = (debug_errors(), crate::TYPE4_COPIES.get());
        call!(dev, 24, fn(u32, usize, usize, u32), 1, at + step, from, 4);
        assert_eq!(crate::TYPE4_COPIES.get(), c + 1, "a type-4 copy is counted");
        if debug_layer_on() {
            assert_eq!(debug_errors(), e, "a type-4 copy is a sampler copy: no debug-layer error");
        }
    }

    // One root signature for every program: four constants (b0), a root SRV (t0), a root UAV
    // (u0), a table of one UAV (u1).
    let ser: unsafe extern "system" fn(*const D3D12_VERSIONED_ROOT_SIGNATURE_DESC, *mut Option<ID3DBlob>, *mut Option<ID3DBlob>) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12SerializeVersionedRootSignature").unwrap().addr) };
    let range = D3D12_DESCRIPTOR_RANGE1 { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV, NumDescriptors: 1, BaseShaderRegister: 1, ..Default::default() };
    let view = |ty, reg| D3D12_ROOT_PARAMETER1 { ParameterType: ty, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: reg, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
    let ps = [
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
    ];
    let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 4, pParameters: ps.as_ptr(), ..Default::default() } } };
    let mut blob: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs, &mut blob, std::ptr::null_mut()) }.is_ok());
    let blob = blob.unwrap();
    let mut root: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob.GetBufferPointer(), blob.GetBufferSize(), &NO_IID, &mut root).is_ok());
    let real_root = unsafe { typed::<ID3D12RootSignature>(root) }.clone();

    // The programs: each writes out[c.x + i] = c.y + i (plus t0's first word for compute).
    // Root constants are read by parameter index in space 901 (roots.rs), as converted programs do.
    const CS: &str = r#"cbuffer C : register(b0, space901) { uint4 c; } ByteAddressBuffer src : register(t0); RWByteAddressBuffer dst : register(u0); RWByteAddressBuffer tab : register(u1);
        [numthreads(4, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { dst.Store((c.x + t.x) * 4, c.y + src.Load(0) + t.x); if (t.x == 0) tab.Store(c.x * 4, c.z); }"#;
    const VS: &str = r#"cbuffer C : register(b0, space901) { uint4 c; } RWByteAddressBuffer dst : register(u0);
        float4 main(uint v : SV_VertexID) : SV_Position { dst.Store((c.x + v) * 4, c.y + v); return float4(0, 0, 0, 1); }"#;
    const MS: &str = r#"cbuffer C : register(b0, space901) { uint4 c; } RWByteAddressBuffer dst : register(u0); struct V { float4 p : SV_Position; };
        [numthreads(1, 1, 1)] [outputtopology("triangle")] void main(uint3 g : SV_GroupID, out vertices V v[1], out indices uint3 i[1]) { SetMeshOutputCounts(1, 1); v[0].p = float4(0, 0, 0, 1); i[0] = uint3(0, 0, 0); dst.Store((c.x + g.x) * 4, c.y + g.x); }"#;
    let dxc = shader::dxc::Dxc::new().expect("dxc");
    let (cs, vs, ms) = (dxc.compile(CS, "cs_6_0", &[]).unwrap(), dxc.compile(VS, "vs_6_0", &[]).unwrap(), dxc.compile(MS, "ms_6_5", &[]).unwrap());
    let bc = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr() as *const c_void, BytecodeLength: b.len() };
    let rd = || std::mem::ManuallyDrop::new(Some(real_root.clone()));
    let cd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: rd(), CS: bc(&cs), ..Default::default() };
    let cpipe = wrap(Kind::Pipeline, unsafe { dev12.CreateComputePipelineState::<ID3D12PipelineState>(&cd) }.unwrap()) as P;
    let _ = std::mem::ManuallyDrop::into_inner(cd.pRootSignature);
    // Its group size as pipeline_made keeps it (DispatchX in threads, slot 80).
    let [tx, ty, tz] = shader::container::chunk(&cs, b"PSV0").and_then(shader::sig::psv_numthreads).unwrap();
    assert_eq!([tx, ty, tz], [4, 1, 1]);
    pre_pipeline(cpipe).threads.store(tx as u64 | (ty as u64) << 21 | (tz as u64) << 42, Relaxed);
    let mut blend = D3D12_BLEND_DESC::default();
    for t in &mut blend.RenderTarget {
        *t = D3D12_RENDER_TARGET_BLEND_DESC { SrcBlend: D3D12_BLEND_ONE, DestBlend: D3D12_BLEND_ZERO, BlendOp: D3D12_BLEND_OP_ADD, SrcBlendAlpha: D3D12_BLEND_ONE, DestBlendAlpha: D3D12_BLEND_ZERO, BlendOpAlpha: D3D12_BLEND_OP_ADD, LogicOp: D3D12_LOGIC_OP_NOOP, RenderTargetWriteMask: 0xf, ..Default::default() };
    }
    let rast = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() };
    let gd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: rd(),
        VS: bc(&vs),
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: rast,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let vpipe = wrap(Kind::Pipeline, unsafe { dev12.CreateGraphicsPipelineState::<ID3D12PipelineState>(&gd) }.unwrap()) as P;
    let _ = std::mem::ManuallyDrop::into_inner(gd.pRootSignature);
    #[repr(C, align(8))]
    struct Sub<T>(i32, T);
    #[repr(C)]
    struct MeshStream(Sub<*mut c_void>, Sub<D3D12_SHADER_BYTECODE>, Sub<D3D12_RASTERIZER_DESC>, Sub<D3D12_DEPTH_STENCIL_DESC>, Sub<D3D12_BLEND_DESC>);
    let mut stream = MeshStream(
        Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0, real_root.as_raw()),
        Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0, bc(&ms)),
        Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0, rast),
        Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0, D3D12_DEPTH_STENCIL_DESC::default()),
        Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0, blend),
    );
    let sd = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: std::mem::size_of::<MeshStream>(), pPipelineStateSubobjectStream: &mut stream as *mut _ as *mut c_void };
    let mpipe = wrap(Kind::Pipeline, unsafe { dev12.cast::<ID3D12Device2>().unwrap().CreatePipelineState::<ID3D12PipelineState>(&sd) }.expect("WARP makes mesh pipelines")) as P;

    // Pipeline and root-signature slot 6: SetName on the real object.
    for o in [cpipe, root] {
        assert!(call!(o, 6, fn(PCWSTR) -> HRESULT, w!("world test")).is_ok());
    }
    let mut n = 64u32;
    let mut name = [0u16; 32];
    assert!(unsafe { typed::<ID3D12PipelineState>(cpipe).GetPrivateData(&WKPDID_D3DDebugObjectNameW, &mut n, Some(name.as_mut_ptr() as *mut c_void)) }.is_ok());
    assert_eq!(String::from_utf16_lossy(&name[..n as usize / 2]).trim_end_matches('\0'), "world test");

    // The memory: the written buffer and a table's buffer on the card at game addresses,
    // read-backs, the indirect records, a depth target, query heaps.
    let buf = |w: u64, f: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: w, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: f, ..Default::default()
    };
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let out = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(4096, uav), D3D12_RESOURCE_STATE_COMMON);
    let tab_desc = buf(256, uav);
    let tab = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &tab_desc, D3D12_RESOURCE_STATE_COMMON);
    let (out_va, tab_va) = (call!(out, 11, fn() -> u64,), call!(tab, 11, fn() -> u64,));
    assert!(mem::home(out_va).is_some() && mem::home(tab_va).is_some());
    let rb_out = committed(dev, D3D12_HEAP_TYPE_READBACK, &buf(4096, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    let rb = committed(dev, D3D12_HEAP_TYPE_READBACK, &buf(1 << 16, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    let args = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf(4096, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ);
    let args_va = 0x5200_0000_0000usize;
    mem::set_home(args_va, 4096, &real_resource(args).unwrap(), 0);
    let mut a: *mut u32 = std::ptr::null_mut();
    assert!(call!(args, 8, fn(u32, *const D3D12_RANGE, *mut *mut u32) -> HRESULT, 0, std::ptr::null(), &mut a).is_ok());
    let a = unsafe { std::slice::from_raw_parts_mut(a, 1024) };
    a[0..4].copy_from_slice(&[3, 1, 0, 0]); // Draw at 0
    a[4..9].copy_from_slice(&[3, 1, 0, 0, 0]); // DrawIndexed at 16
    a[12..15].copy_from_slice(&[1, 1, 1]); // Dispatch at 48
    a[16..19].copy_from_slice(&[1, 1, 1]); // DispatchMesh at 64
    a[20..23].copy_from_slice(&[1, 1, 1]); // console 0x69 at 80
    a[128..131].copy_from_slice(&[0, 1, 2]); // indices at 512
    let depth_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    };
    let depth = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &depth_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let mut dsv_heap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[3u32, 4, 0, 0], &NO_IID, &mut dsv_heap).is_ok());
    let dsv = call!(dsv_heap, 9, fn() -> usize,);
    call!(dev, 21, fn(P, *const c_void, usize), depth, std::ptr::null(), dsv);
    let (mut occl, mut stamps): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 39, fn(*const [u32; 3], *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1], &NO_IID, &mut occl).is_ok());
    assert!(call!(dev, 39, fn(*const [u32; 3], *const GUID, *mut P) -> HRESULT, &[1u32, 2, 1], &NO_IID, &mut stamps).is_ok());
    // Device slot 71: a raw UAV of the table's buffer made at its game address in the ring.
    #[repr(C)]
    struct UavAt(D3D12_UNORDERED_ACCESS_VIEW_DESC, u64);
    assert_eq!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(), 0x28);
    let at = UavAt(
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } },
        },
        tab_va,
    );
    let tab_view = ring + 32 * 100;
    let uavs_at = UAVS_AT.get();
    call!(dev, 71, fn(*const D3D12_RESOURCE_DESC, *const UavAt, usize), &tab_desc, &at, tab_view);
    assert_eq!(UAVS_AT.get(), uavs_at + 1);

    let indirect = |k: usize, off: u64| call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[k], 1, args, off, std::ptr::null_mut(), 0);
    let submit = |value: u64| {
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
        let lists = [list];
        call!(queue, 35, fn(u32, *const P, u64, u32), 1, lists.as_ptr(), 0, 0);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, value).is_ok());
    };
    let wait = |value: u64| {
        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, value, event).is_ok());
        assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card finished");
    };
    let read = |r: P, words: usize| {
        let mut p: *mut u32 = std::ptr::null_mut();
        assert!(call!(r, 8, fn(u32, *const D3D12_RANGE, *mut *mut u32) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
        let v = unsafe { std::slice::from_raw_parts(p, words) }.to_vec();
        call!(r, 9, fn(u32, *const D3D12_RANGE), 0, std::ptr::null());
        v
    };
    let set = |base: u32, tag: u32| call!(list, 39, fn(u32, u32, *const u32, u32), 0, 2, [base, tag].as_ptr(), 0);
    let gset = |base: u32, tag: u32| call!(list, 40, fn(u32, u32, *const u32, u32), 0, 2, [base, tag].as_ptr(), 0);
    let open = || {
        assert!(call!(alloc, 8, fn() -> HRESULT,).is_ok());
        assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
        call!(list, 32, fn(u32, *const P), 2, [vheap, sheap].as_ptr());
        call!(list, 33, fn(P), root);
        call!(list, 34, fn(P), root);
    };
    // Compute's bindings: slot 148's list-owned upload read by address as a root SRV (43), a root
    // UAV (45), the table (35).
    let compute_binds = |first: u32| {
        call!(list, 25, fn(P), cpipe);
        let up = call!(list, 148, fn(u32, u32) -> *mut u8, 16, 256);
        assert!(!up.is_null());
        unsafe { *(up as *mut u32) = first };
        call!(list, 43, fn(u32, u64), 1, up as u64);
        call!(list, 45, fn(u32, u64), 2, out_va);
        call!(list, 35, fn(u32, u64), 3, tab_view as u64);
    };

    open();
    let b = [transition(out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), transition(tab, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
    call!(list, 26, fn(u32, *const [usize; 4]), 2, b.as_ptr());
    compute_binds(7);
    // Constants by slots 39 and 37 (c.z, the table's word).
    set(0, 100);
    call!(list, 37, fn(u32, u32, u32), 0, 55, 2);
    call!(list, 14, fn(u32, u32, u32), 1, 1, 1);
    let thread_dispatches = THREAD_DISPATCHES.get();
    set(8, 200);
    call!(list, 80, fn(u32, u32, u32, u32), 6, 1, 1, 0x20);
    assert_eq!(THREAD_DISPATCHES.get(), thread_dispatches + 1);
    set(16, 300);
    call!(list, 80, fn(u32, u32, u32, u32), 1, 1, 1, 0);
    set(20, 400);
    indirect(2, 48);
    set(24, 500);
    indirect(4, 80);
    // Graphics: an indirect Draw and DrawIndexed (its index buffer at a game address, slot 47),
    // a root UAV (46), constants (40).
    call!(list, 25, fn(P), vpipe);
    call!(list, 20, fn(D3D_PRIMITIVE_TOPOLOGY), D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    call!(list, 46, fn(u32, u64), 2, out_va);
    gset(32, 600);
    indirect(0, 0);
    let ibv = D3D12_INDEX_BUFFER_VIEW { BufferLocation: (args_va + 512) as u64, SizeInBytes: 12, Format: DXGI_FORMAT_R32_UINT };
    call!(list, 47, fn(*const D3D12_INDEX_BUFFER_VIEW), &ibv);
    gset(36, 700);
    indirect(1, 16);
    // Mesh: an indirect DispatchMesh and slot 129.
    call!(list, 25, fn(P), mpipe);
    gset(40, 800);
    indirect(3, 64);
    gset(44, 900);
    call!(list, 129, fn(u32, u32, u32), 2, 1, 1);
    // Queries (slots 28, 29, 30) into the read-back.
    call!(list, 28, fn(P, D3D12_QUERY_TYPE, u32), occl, D3D12_QUERY_TYPE_OCCLUSION, 0);
    call!(list, 29, fn(P, D3D12_QUERY_TYPE, u32), occl, D3D12_QUERY_TYPE_OCCLUSION, 0);
    call!(list, 29, fn(P, D3D12_QUERY_TYPE, u32), stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    call!(list, 30, fn(P, D3D12_QUERY_TYPE, u32, u32, P, u64), occl, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, rb, 32768);
    call!(list, 30, fn(P, D3D12_QUERY_TYPE, u32, u32, P, u64), stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, rb, 32776);
    // Slot 101 (a console clear bracket): answered 0.
    assert_eq!(call!(list, 101, fn(u64, u64) -> u64, 1, 0), 0);
    // A depth clear (slot 51), then the texture read back into a buffer (slot 85).
    call!(list, 51, fn(usize, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, 0, std::ptr::null());
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE)].as_ptr());
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    unsafe { dev12.GetCopyableFootprints(&depth_desc, 0, 1, 4096, Some(&mut fp), None, None, None) };
    #[repr(C)]
    struct Loc(P, u32, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);
    assert_eq!(std::mem::size_of::<Loc>(), std::mem::size_of::<D3D12_TEXTURE_COPY_LOCATION>());
    let (dst, src) = (Loc(rb, 1, 0, fp), Loc(depth, 0, 0, D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()));
    call!(list, 85, fn(*const Loc, u32, u32, u32, *const Loc, *const D3D12_BOX, u32), &dst, 0, 0, 0, &src, std::ptr::null(), 0);
    // Both buffers back: slot 86 (CopyResource with its trailing word) and slot 15.
    let b = [transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(tab, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)];
    call!(list, 26, fn(u32, *const [usize; 4]), 2, b.as_ptr());
    call!(list, 86, fn(P, P, u32), rb_out, out, 0);
    call!(list, 15, fn(P, u64, P, u64, u64), rb, 0, tab, 0, 256);
    submit(1);
    wait(1);

    let o = read(rb_out, 64);
    assert_eq!(o[0..4], [107, 108, 109, 110], "Dispatch, constants by 39 and 37, a list upload read by address");
    assert_eq!(o[8..16], [207, 208, 209, 210, 211, 212, 213, 214], "DispatchX of 6 threads: 2 groups of 4 (the last runs whole)");
    assert_eq!(o[16..20], [307, 308, 309, 310], "DispatchX in groups");
    assert_eq!(o[20..24], [407, 408, 409, 410], "indirect Dispatch");
    assert_eq!(o[24..28], [507, 508, 509, 510], "indirect console 0x69");
    assert_eq!(o[32..35], [600, 601, 602], "indirect Draw");
    assert_eq!(o[36..39], [700, 701, 702], "indirect DrawIndexed");
    assert_eq!(o[40], 800, "indirect DispatchMesh");
    assert_eq!(o[44..46], [900, 901], "DispatchMesh (slot 129)");
    let m = read(rb, 8196);
    assert_eq!([m[0], m[8], m[16], m[20], m[24]], [55; 5], "the table's UAV made at its address (device 71)");
    assert_eq!(f32::from_bits(m[1024]), 0.25, "the depth clear read back through slot 85");
    assert_eq!((m[8192], m[8193]), (0, 0), "an occlusion query over no draws");
    assert!(m[8194] != 0 || m[8195] != 0, "a timestamp resolved");

    // Slot 74: a list that waits on a memory value the processor writes (the frame gate): the
    // queue waits on the cell's fence until the processor's write is seen (the writer's hook).
    let gate = Box::new(std::sync::atomic::AtomicU64::new(0));
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    call!(list, 74, fn(usize, u32, u64, u32), gate.as_ptr() as usize, 7, 1, 1);
    compute_binds(0);
    set(60, 1000);
    call!(list, 14, fn(u32, u32, u32), 1, 1, 1);
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)].as_ptr());
    call!(list, 86, fn(P, P, u32), rb_out, out, 0);
    submit(2);
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(call!(fence, 8, fn() -> u64,) < 2, "held while the gate is shut");
    gate.store(1, Release);
    unsafe { crate::sched::gate_written(0, 0, 0, 0, 0) };
    wait(2);
    assert_eq!(read(rb_out, 64)[60..64], [1000, 1001, 1002, 1003], "run once the gate opened");

    // Slot 146 as the console has it: a buffer barrier ending its use (SyncAfter NONE, no
    // access), then one taking it up again in the same submission, then a copy from it. The PC
    // refuses an access after SyncAfter NONE in one ExecuteCommandLists (error 1417, gate5j).
    let eb = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(256, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON);
    let w = |sb: D3D12_BARRIER_SYNC, sa: D3D12_BARRIER_SYNC, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS| {
        [sb.0 as u32 as u64 | (sa.0 as u32 as u64) << 32, ab.0 as u32 as u64 | (aa.0 as u32 as u64) << 32, eb as u64, 0, u64::MAX]
    };
    let enhanced = |e: [u64; 5]| call!(list, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, e.as_ptr() as u64]);
    let sync_none = SYNC_NONE.get();
    open();
    enhanced(w(D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST));
    call!(list, 15, fn(P, u64, P, u64, u64), eb, 0, args, 0, 256);
    enhanced(w(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_NO_ACCESS));
    enhanced(w(D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE));
    call!(list, 15, fn(P, u64, P, u64, u64), rb, 40960, eb, 0, 256);
    submit(3);
    wait(3);
    assert_eq!(SYNC_NONE.get(), sync_none + 3);
    assert_eq!(read(rb, 10240 + 3)[10240..10243], [3, 1, 0], "the copy after the barrier pair ran");

    // ExecuteIndirect from a card buffer the game made in the copy state and copied its records
    // into (no barrier: the console needs none; the PC refused it, ERROR 538 in gate5i).
    let ab = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(256, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    let counts = crate::states::counts();
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    call!(list, 15, fn(P, u64, P, u64, u64), ab, 0, args, 48, 12);
    // Its count from a buffer made and filled the same way (the count read as an indirect argument too).
    let cb = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(256, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    call!(list, 15, fn(P, u64, P, u64, u64), cb, 0, args, 20, 4);
    compute_binds(0);
    set(52, 1100);
    call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[2], 1, ab, 0, cb, 0);
    // The same from a buffer gfx does not track the state of (gate5v's ERROR 538: the write-only
    // pool's opened buffer, a window of a home, resting in the common state), copied into and
    // executed from in the same list.
    let pool = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(65536, uav), D3D12_RESOURCE_STATE_COMMON);
    call!(list, 15, fn(P, u64, P, u64, u64), pool, 0x100, args, 48, 12);
    set(56, 1200);
    call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[2], 1, pool, 0x100, std::ptr::null_mut(), 0);
    // Copied into again after the call, in the same list (gate6a's ERROR 538 and 527: the call
    // had promoted it to the indirect-argument state, which a copy may not write), and executed
    // from once more.
    call!(list, 15, fn(P, u64, P, u64, u64), pool, 0x100, args, 48, 12);
    call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[2], 1, pool, 0x100, std::ptr::null_mut(), 0);
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)].as_ptr());
    call!(list, 86, fn(P, P, u32), rb_out, out, 0);
    submit(4);
    wait(4);
    // The argument and count buffers moved from the copy state to the indirect one (2), the pool
    // the same twice, and once to the copy state between.
    let now = crate::states::counts();
    assert!(now[1] >= counts[1] + 4 && now[0] >= counts[0] + 1, "{counts:?} -> {now:?}");
    assert_eq!(read(rb_out, 64)[52..60], [1100, 1101, 1102, 1103, 1200, 1201, 1202, 1203], "dispatched from the copied records");

    // ERROR 1334's class: a texture's creation layout is its recorded layout until its first
    // barrier, on every creation path (slot 27 by its legacy state, 127 by layout; slot 133's in
    // a placeholder area, which these tests have none of).
    let color = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Flags: D3D12_RESOURCE_FLAG_NONE, ..depth_desc };
    let made_rt = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..color }, D3D12_RESOURCE_STATE_RENDER_TARGET);
    assert_eq!(texture_layout(made_rt), Some(D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32));
    let made_srv = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &color, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    assert_eq!(texture_layout(made_srv), Some(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32));
    let uav_tex = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0;
    let mut made3: P = std::ptr::null_mut();
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    assert!(call!(dev, 127, fn(*const D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS, *const D3D12_RESOURCE_DESC1, i32, *const c_void, P, u32, *const c_void, *const GUID, *mut P) -> HRESULT,
        &props, D3D12_HEAP_FLAG_NONE, &uav_tex, ua, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &NO_IID, &mut made3).is_ok());
    assert_eq!(texture_layout(made3), Some(ua as u32));


    // Device slots 18 and 19: buffer views past their buffer's end, gate5g's shapes (the console
    // reads 0 there; the PC refused them, error 31): one wholly past (null), one partly (cut).
    let small = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(128, uav), D3D12_RESOURCE_STATE_COMMON);
    let raw_srv = |first: u64, n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    };
    let past = viewcache::PAST_END.get();
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), small, &raw_srv(32, 20), ring + 32 * 101);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), small, &raw_srv(16, 20), ring + 32 * 102);
    let wide = D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } };
    let wide = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, Anonymous: wide };
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), small, std::ptr::null_mut(), &wide, ring + 32 * 103);
    assert_eq!(viewcache::PAST_END.get(), past + 3);

    // Device slot 18 with gate5n's words: a raw view at element 0x2b1406e (8 bytes off the
    // 16-byte line), 0x1b30 elements, of the 193,986,560-byte buffer. The PC takes raw views
    // only from a 16-byte line (error 31, then the device removed): made from the line below,
    // the 8 bytes in the remainder table for the shader.
    let heap_wide = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(193_986_560, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON);
    let wide_slot = ring + 32 * 104;
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), heap_wide, &raw_srv(0x2b1406e, 0x1b30), wide_slot);
    assert_eq!(views::remainder(wide_slot), 8, "the 8 bytes the view was moved down by, for the shader");

    // Slot 146 with the logs' texture shapes (skipiis1, gate5j): a target parked in PRESENT (31)
    // with no access and sync NONE after, taken up again in the same submission (sync NONE, no
    // access before), cleared on both sides. The PC refuses NONE there when the target is used
    // again (1417), and a sync with no access in the common layout (1331).
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
    };
    let rt = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &rt_desc, D3D12_RESOURCE_STATE_COMMON);
    let mut rtv_heap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[2u32, 4, 0, 0], &NO_IID, &mut rtv_heap).is_ok());
    let rtv = call!(rtv_heap, 9, fn() -> usize,);
    call!(dev, 20, fn(P, *const c_void, usize), rt, std::ptr::null(), rtv);
    let tex = |sync: [u32; 2], access: [u32; 2], layout: [u32; 2]| {
        let w = |p: [u32; 2]| p[0] as u64 | (p[1] as u64) << 32;
        [w(sync), w(access), w(layout), rt as u64, u32::MAX as u64, 0, 0, 0]
    };
    let textures = |e: [u64; 8]| call!(list, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, e.as_ptr() as u64]);
    let clear = || call!(list, 52, fn(usize, *const [f32; 4], u32, *const c_void), rtv, &[0.0f32; 4], 0, std::ptr::null());
    let parked = PARKED_COMMON.get();
    open();
    textures(tex([0, 0x40], [0x8000_0000, 8], [0, 2])); // common -> target (its first use)
    clear();
    textures(tex([0x40, 0], [8, 0x8000_0000], [2, 31])); // the frame-end park
    textures(tex([0, 0x40], [0x8000_0000, 8], [31, 2])); // taken up again
    clear();
    textures(tex([0x40, 0], [8, 0x8000_0000], [2, 31]));
    // The same park in the target layout itself (gate6a's 1417 twice: no access, sync NONE, a
    // layout other than common), taken up and cleared in the same submission.
    let (in_layout, kept) = (PARKED_IN_LAYOUT.get(), NO_ACCESS_KEPT.get());
    textures(tex([0, 0x40], [0x8000_0000, 8], [31, 2]));
    clear();
    textures(tex([0x40, 0], [8, 0x8000_0000], [2, 2])); // parked in the target layout
    textures(tex([0, 0x40], [0x8000_0000, 8], [2, 2])); // taken up again
    clear();
    textures(tex([0x40, 0], [8, 0], [2, 0]));
    // The 1417 shapes of lanes1 and lanes2 (lane S, round 3): a target parked in the undefined
    // layout (no access, sync NONE after), then taken up from it (a discard: no access, sync NONE
    // before) and cleared, in the same submission. On the PC NONE there bars the access after the
    // park and the one before the discard (1417); both sides keep no access and take SYNC_ALL.
    // (The layout model's cases: only with it on, `VICTORY_LAYOUTS`; off, run 1's.)
    let model_on = crate::layouts::on();
    let (e_u, u0) = (debug_errors(), [UNDEFINED_SYNCED[0].get(), UNDEFINED_SYNCED[1].get()]);
    let synced_on = undefined_synced();
    if synced_on {
        textures(tex([0, 0x40], [0x8000_0000, 8], [0, 2]));
        clear();
        textures(tex([0x40, 0], [8, 0x8000_0000], [2, u32::MAX])); // the park into undefined
        // The take-up out of undefined as the game gives it for a new target: no DISCARD flag
        // (run m18). Sent with the flag (the PC's rule: initialised by a clear, a copy, a discard
        // or the flag), counted; one that carries the flag already is not counted again.
        let d0 = UNDEFINED_DISCARDS.get();
        textures(tex([0, 0x40], [0x8000_0000, 8], [u32::MAX, 2]));
        assert_eq!(UNDEFINED_DISCARDS.get(), d0 + u64::from(undefined_discard()), "a flagless take-up out of undefined into the target layout is sent with DISCARD");
        clear();
        textures(tex([0x40, 0], [8, 0x8000_0000], [2, u32::MAX])); // parked again
        // The discard out of it, with the DISCARD flag as the game's state 0x1c sends it (X-455).
        call!(list, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, { let mut e = tex([0, 0x40], [0x8000_0000, 8], [u32::MAX, 2]); e[7] = D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u64; e }.as_ptr() as u64]);
        assert_eq!(UNDEFINED_DISCARDS.get(), d0 + u64::from(undefined_discard()), "the game's own DISCARD is not counted");
        clear();
        textures(tex([0x40, 0], [8, 0], [2, 0]));
    }
    if model_on {
        // (For the layout model's case 1 below: the target left in the target layout.)
        textures(tex([1, 1], [0, 8], [0, 2]));
    }
    submit(5);
    wait(5);
    // The target's last writer is this submission (writers.rs): its barriers and clears.
    let q = pre_queue(queue);
    let (wf, wv) = last_write(&real_resource(rt).unwrap()).expect("the target's last writing submission");
    assert_eq!((wf.as_raw(), wv), (q.fence.get().unwrap().as_raw(), q.signalled.load(Relaxed)), "the queue's own fence and the value after it");
    let e_u1 = debug_errors();
    println!("textures 1417 (a park into undefined, a discard out of it, one submission): {} errors {:?}", e_u1 - e_u, crate::states::ERROR_TEXTS.lock().unwrap().iter().map(|t| t.chars().take(240).collect::<String>()).collect::<Vec<_>>());
    assert_eq!(PARKED_COMMON.get(), parked + if synced_on { 6 } else { 5 }, "each no-access side in the common layout (one in the undefined case)");
    assert_eq!((PARKED_IN_LAYOUT.get(), NO_ACCESS_KEPT.get()), (in_layout + 2, kept), "each no-access side in the target layout given its access");
    let synced = if synced_on { [u0[0] + 2, u0[1] + 2] } else { u0 };
    assert_eq!([UNDEFINED_SYNCED[0].get(), UNDEFINED_SYNCED[1].get()], synced, "each undefined side sent with SYNC_ALL");
    assert_eq!(e_u1, e_u, "no debug-layer errors for the undefined park and discard");


    // Slot 85 with X-710's shape: the console's D16S8 (118, made a PC 32-bit depth with stencil)
    // copied to a staging footprint in R16_TYPELESS for its depth plane: not copied, counted.
    let d16_desc = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT(118), Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..depth_desc };
    let d16 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &d16_desc, D3D12_RESOURCE_STATE_COMMON);
    let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R16_TYPELESS, Width: 64, Height: 64, Depth: 1, RowPitch: 256 } };
    let (unlike, selfs) = (DEPTH_PLANE_UNLIKE.get(), textures::SELF_COPIES.get());
    open();
    // The texture layout model (lane S, round 3: errors 1334 of lanes1, gate6w2), through slot 146
    // and the game queue. 1. The game's first barrier on a texture in a list names a layout other
    // than the one the lists submitted before left it in (lanes1: SHADER_RESOURCE where the layer
    // held DIRECT_QUEUE_GENERIC_READ): a fix-up list before it moves the texture there.
    let (e_l, l0) = (debug_errors(), crate::layouts::counts());
    if model_on {
        textures(tex([1, 1], [0x80, 8], [6, 2])); // the game's "shader resource -> target"; held: target
        clear();
        textures(tex([1, 1], [8, 0], [2, 0]));
        // 2. Subresources in different layouts inside one list (probe 21): mip 0 moved alone, then a
        // whole-texture barrier from the layout the game thinks they share: one barrier each.
        let mips_desc = D3D12_RESOURCE_DESC { MipLevels: 2, Flags: D3D12_RESOURCE_FLAG_NONE, ..rt_desc };
        let two = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &mips_desc, D3D12_RESOURCE_STATE_COMMON);
        let on_two = |sync: [u32; 2], access: [u32; 2], layout: [u32; 2], sub: u64| {
            let w = |p: [u32; 2]| p[0] as u64 | (p[1] as u64) << 32;
            call!(list, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w(sync), w(access), w(layout), two as u64, sub, 0, 0, 0].as_ptr() as u64]);
        };
        on_two([1, 1], [0, 0x400], [0, 8], 0); // subresource 0: common -> copy destination
        on_two([1, 1], [0, 0x80], [0, 6], u32::MAX as u64); // whole: "common" -> shader resource
        on_two([1, 1], [0x80, 0], [6, 0], u32::MAX as u64);
    }
    call!(list, 85, fn(*const Loc, u32, u32, u32, *const Loc, *const D3D12_BOX, u32), &Loc(rb, 1, 0, foot), 0, 0, 0, &Loc(d16, 0, 0, D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()), std::ptr::null(), 0);
    // Slot 86 as X-710 has it: a depth texture copied onto itself, flag 0x10 (left out).
    call!(list, 86, fn(P, P, u32), depth, depth, 0x10);
    // Slot 129 over the PC's mesh limits (65,535 a side, 2^22 in all): left out.
    let over = MESH_OVER.get();
    call!(list, 129, fn(u32, u32, u32), 70_000, 1, 1);
    call!(list, 129, fn(u32, u32, u32), 4096, 4096, 1);
    assert_eq!(MESH_OVER.get(), over + 2);
    submit(6);
    wait(6);
    assert_eq!((DEPTH_PLANE_UNLIKE.get(), textures::SELF_COPIES.get()), (unlike + 1, selfs + 1));
    // (With the layout model on, submission 6's layout cases barrier the target themselves.)
    if !model_on {
        assert_eq!(last_write(&real_resource(rt).unwrap()).map(|w| w.1), Some(wv), "a submission that did not touch the target leaves it");
    }
    let (e_l1, l1) = (debug_errors(), crate::layouts::counts());
    if model_on {
        println!("layouts (a first barrier from another layout than held; subresources apart in one list): {} errors {:?}", e_l1 - e_l, crate::states::ERROR_TEXTS.lock().unwrap().iter().map(|t| t.chars().take(240).collect::<String>()).collect::<Vec<_>>());
        assert_eq!((l1[1] - l0[1], l1[2] - l0[2], l1[3] - l0[3]), (1, 1, 1), "one barrier split, one subresource fixed by one fix-up list: {l0:?} -> {l1:?}");
        assert_eq!(e_l1, e_l, "no debug-layer errors in the layout cases");
        assert_eq!(texture_layout(rt), Some(0), "the target's submitted layout: common");
    }

    // Slot 62 out of a texture the card writes (c4): stream's read-back (here one writing a
    // pattern into the game's memory at the texture's address) made once the card is past the
    // copy's submission, then the bytes to the destination, before the game's signal passes.
    fn pattern_read_back(at: u64, _: &ID3D12Resource, _: &D3D12_RESOURCE_DESC, _: u32, _: u32) -> bool {
        for (i, b) in unsafe { std::slice::from_raw_parts_mut(at as *mut u8, 4096) }.iter_mut().enumerate() {
            *b = i as u8 ^ 0x5a;
        }
        true
    }
    on_texture_read_back(pattern_read_back);
    let mut game_mem = vec![0u8; 4096];
    let mut dst_mem = vec![0u8; 256];
    let (tva, at0) = (game_mem.as_mut_ptr() as u64, pre_resource(rt).at.load(Relaxed));
    pre_resource(rt).at.store(tva, Relaxed);
    TEXTURES_AT.write().unwrap().insert(tva, (rt as usize, 4096));
    mem::set_home(tva as usize, 4096, &real_resource(rt).unwrap(), 0);
    let outs = COPIES_OUT.get();
    open();
    call!(list, 62, fn(u64, u64, u64, u32), dst_mem.as_mut_ptr() as u64, tva + 256, 256, 0);
    submit(7);
    wait(7);
    assert_eq!(COPIES_OUT.get(), outs + 1);
    assert!(dst_mem.iter().enumerate().all(|(i, &b)| b == (i + 256) as u8 ^ 0x5a), "the texture's bytes read back before the signal passed");
    mem::clear_home(tva as usize, 4096);
    TEXTURES_AT.write().unwrap().remove(&tva);
    pre_resource(rt).at.store(at0, Relaxed);

    if timing {
        // Each family N times through gfx's table, then the same call on the PC objects.
        const N: usize = 4000;
        open();
        call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
        let (pv, pl) = unsafe { pc::<List>(list) };
        let real_out = unsafe { real_resource(out).unwrap().GetGPUVirtualAddress() };
        let time = |f: &mut dyn FnMut(usize)| {
            let t = std::time::Instant::now();
            for k in 0..N {
                f(k);
            }
            t.elapsed().as_secs_f64() * 1e6 / N as f64
        };
        let mut rows: Vec<(&str, f64, f64)> = Vec::new();
        call!(list, 25, fn(P), vpipe);
        call!(list, 20, fn(D3D_PRIMITIVE_TOPOLOGY), D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        call!(list, 46, fn(u32, u64), 2, out_va);
        gset(32, 600);
        let ours = time(&mut |_| call!(list, 12, fn(u32, u32, u32, u32), 3, 1, 0, 0));
        let raw = time(&mut |_| unsafe { (pv.DrawInstanced)(pl, 3, 1, 0, 0) });
        rows.push(("draw (list 12)", ours, raw));
        let ours = time(&mut |k| call!(list, 40, fn(u32, u32, *const u32, u32), 0, 2, [k as u32, 1].as_ptr(), 0));
        let raw = time(&mut |k| unsafe { (pv.SetGraphicsRoot32BitConstants)(pl, 0, 2, [k as u32, 1].as_ptr() as *const c_void, 0) });
        rows.push(("graphics constants (list 40)", ours, raw));
        let ours = time(&mut |_| call!(list, 46, fn(u32, u64), 2, out_va));
        let raw = time(&mut |_| unsafe { (pv.SetGraphicsRootUnorderedAccessView)(pl, 2, real_out) });
        rows.push(("graphics root UAV (list 46)", ours, raw));
        let ours = time(&mut |_| call!(list, 25, fn(P), vpipe));
        let raw = time(&mut |_| unsafe { (pv.SetPipelineState)(pl, real_of(vpipe)) });
        rows.push(("set pipeline (list 25)", ours, raw));
        let ours = time(&mut |_| call!(list, 35, fn(u32, u64), 3, tab_view as u64));
        let host_table = views::get().unwrap().host_table(tab_view as u64).unwrap();
        let raw = time(&mut |_| unsafe { (pv.SetComputeRootDescriptorTable)(pl, 3, host_table) });
        rows.push(("compute table (list 35)", ours, raw));
        call!(list, 25, fn(P), cpipe);
        let ours = time(&mut |_| call!(list, 14, fn(u32, u32, u32), 1, 1, 1));
        let raw = time(&mut |_| unsafe { (pv.Dispatch)(pl, 1, 1, 1) });
        rows.push(("dispatch (list 14)", ours, raw));
        let ours = time(&mut |_| indirect(2, 48));
        let (rsig, rargs) = (real_of(sigs[2]), real_of(args));
        let raw = time(&mut |_| unsafe { (pv.ExecuteIndirect)(pl, rsig, 1, rargs, 48, std::ptr::null_mut(), 0) });
        rows.push(("ExecuteIndirect (list 61)", ours, raw));
        let ours = time(&mut |k| call!(dev, 71, fn(*const D3D12_RESOURCE_DESC, *const UavAt, usize), &tab_desc, &at, ring + 32 * (200 + k % 1000)));
        let cpu: ID3D12DescriptorHeap = unsafe { dev12.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1024, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }) }.unwrap();
        let (start, incr) = (unsafe { cpu.GetCPUDescriptorHandleForHeapStart() }.ptr, unsafe { dev12.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize);
        let tab_real = real_resource(tab).unwrap();
        let raw = time(&mut |k| unsafe { dev12.CreateUnorderedAccessView(&tab_real, None, Some(&at.0), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + (k % 1024) * incr }) });
        rows.push(("UAV at an address (device 71)", ours, raw));
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
        // Submits of empty lists, each once (the timed list's commands are never run; a list
        // submitted again waits for its last run, as the PC runs a list once at a time).
        let a2 = {
            let mut a: P = std::ptr::null_mut();
            assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut a).is_ok());
            a
        };
        let empties: Vec<P> = (0..4 * 256)
            .map(|_| {
                let mut l: P = std::ptr::null_mut();
                assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], a2, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
                assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
                l
            })
            .collect();
        let t = std::time::Instant::now();
        for l in &empties[..256] {
            call!(queue, 35, fn(u32, *const P, u64, u32), 1, l, 0, 0);
        }
        let ours = t.elapsed().as_secs_f64() * 1e6 / 256.0;
        let (qv, ql) = unsafe { pc::<ID3D12CommandQueue>(queue) };
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, 8).is_ok());
        wait(8);
        let t = std::time::Instant::now();
        // The same work straight: the list between two timing lists, then a fence signal.
        let f2: ID3D12Fence = unsafe { dev12.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        for (k, l) in empties[256..].chunks(3).take(256).enumerate() {
            let r = [real_of(l[0]), real_of(l[1]), real_of(l[2])];
            unsafe { (qv.ExecuteCommandLists)(ql, 3, r.as_ptr()) };
            let _ = unsafe { (qv.Signal)(ql, f2.as_raw(), k as u64 + 1) };
        }
        let raw = t.elapsed().as_secs_f64() * 1e6 / 256.0;
        rows.push(("execute (queue 35)", ours, raw));
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, 9).is_ok());
        wait(9);
        println!("call costs on WARP, debug layer {}: microseconds a call (ours through the table, the same call straight, ours less straight)", if debug_layer_on() { "on" } else { "off" });
        for (name, ours, raw) in rows {
            println!("  {ours:>9.2} {raw:>9.2} {:>9.2}  {name}", ours - raw);
        }
    }

    // Release (slot 2) on a fresh queue, command signature, heap and fence (lane X's census:
    // untested), each to no references; the device's slot 0 (QueryInterface) and slot 2 on the
    // reference it adds.
    let mut q2: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut q2).is_ok());
    let mut sig2: P = std::ptr::null_mut();
    assert!(call!(dev, 41, fn(*const Sig, P, *const GUID, *mut P) -> HRESULT, &Sig(12, 1, &[2u32, 0, 0, 0], 0), std::ptr::null_mut(), &NO_IID, &mut sig2).is_ok());
    let mut heap2: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 16, 0, 0], &NO_IID, &mut heap2).is_ok());
    let mut fence2: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut fence2).is_ok());
    // The queue first: the others' calls after it walk the queue list (a freed queue there was
    // read after its release).
    for (o, what) in [(q2, "queue"), (sig2, "signature"), (heap2, "heap"), (fence2, "fence")] {
        assert_eq!(call!(o, 2, fn() -> u32,), 0, "the {what} released: no references left");
    }
    assert!(!QUEUES.lock().unwrap().contains(&(q2 as usize)), "a released queue leaves the queue list");
    let mut again: P = std::ptr::null_mut();
    assert!(call!(dev, 0, fn(*const GUID, *mut P) -> HRESULT, &ID3D12Device::IID, &mut again).is_ok());
    assert!(!again.is_null());
    assert!(call!(again, 2, fn() -> u32,) > 0, "the device keeps its other references");

    // An engine program declaring the remainder table (t244 space 1) beside the slot table gets
    // a root SRV of its own, bound with the table's address.
    let bind = engine::parse("stage\tCs\nroot_srv\t255\nroot_srv\t244\n").unwrap();
    let (_, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
    assert!(l.slots.is_some() && l.remainders.is_some() && l.slots != l.remainders && l.views.is_empty());
    assert!(views::remainders_va().is_some());

    // Lane G's USER_ROOT_LIMIT (Other(272)): the bytes behind each root view to the end of its
    // home. A view 256 bytes into the 4096-byte arguments home has 3840; one 2 bytes off the
    // 4-byte line is bound at the line below with 2 more; under 16 bytes, no home, or a view the
    // title never bound: the sink buffer and 0.
    let bind = engine::parse(concat!(
        "stage\tCs\nuser_dwords\t5\n",
        "user\t0\t3\tOther(272)\t0\nuser\t1\t5\tOther(272)\t0\nuser\t2\t6\tOther(272)\t0\nuser\t3\t7\tOther(272)\t0\nuser\t4\t8\tOther(272)\t0\n",
        "root_srv\t3\nroot_srv\t5\nroot_uav\t6\nroot_srv\t7\nroot_srv\t8\n",
    )).unwrap();
    let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
    let mut st = engine::ListState::default();
    st.view(3, args_va as u64 + 0x100);
    st.view(5, args_va as u64 + 4090);
    st.view(7, 0x5300_0000_0000);
    st.view(8, args_va as u64 + 0x102);
    let a = engine::before_draw(&mut st, &rs, &l);
    assert_eq!(a.user[0].1, vec![3840, 0, 0, 0, 3840]);
    let args_gpu = unsafe { real_resource(args).unwrap().GetGPUVirtualAddress() };
    // The root signature's order: the SRVs (3, 5, 7, 8), then the UAV (6).
    let gpus: Vec<u64> = a.views.iter().map(|v| v.4).collect();
    assert_eq!(gpus, vec![args_gpu + 0x100, sink_va(), sink_va(), args_gpu + 0x100, sink_va()]);

    // The contract check: one binding of each kind wrong, each named by its counter. Table 2 is
    // bound at slot 100 (the raw 256-byte UAV of `tab`); entry 10 is an SRV of the target `rt`
    // (left in the common layout); entry 5000 was never written, entry 262,100 is past the table.
    use engine::contract::*;
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), rt, std::ptr::null(), ring + 32 * 110);
    let bind = engine::parse(concat!(
        "stage\tCs\nuser_dwords\t7\n",
        "user\t0\t2\tTable\t0\nuser\t1\t9\tTable\t0\nuser\t2\t13\tTable\t0\nuser\t3\t4\tConstants\t3\n",
        "user\t4\t6\tOther(272)\t0\nuser\t5\t2\tOther(257)\t40\nuser\t6\t3\tOther(272)\t0\n",
        "root_srv\t3\nroot_srv\t5\nroot_srv\t7\nroot_srv\t11\nroot_cbv\t12\nroot_srv\t255\nroot_srv\t249\n",
        "view\t3\troot\tsrv\traw\t0\t8000\nview\t11\troot\tsrv\ttex2d\t0\t0\n",
        "view\t2\t0\tsrv\traw\t0\t0\nview\t2\t0\tuav\ttex2d\t0\t0\nview\t2\t0\tuav\tstructured\t16\t0\nview\t2\t0\tuav\traw\t0\t1024\n",
        "view\t2\t10\tsrv\ttex3d\t0\t0\nview\t2\t10\tuav\ttex2d\t0\t0\n",
        "view\t2\t5000\tsrv\traw\t0\t0\nview\t2\t262100\tsrv\traw\t0\t0\nview\t2\theap\tsrv\traw\t0\t0\nview\t2\tany\tsrv\traw\t0\t0\ntable\t2\t1\n",
    )).unwrap();
    let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
    let mut st = engine::ListState::default();
    st.table(2, (ring + 32 * 100) as u64);
    st.table(13, view_table(dev).0 as u64);
    for (p, a) in [(3, 0x100), (11, 0x100), (12, 0x110)] {
        st.view(p, args_va as u64 + a);
    }
    st.view(7, 0x5300_0000_0000);
    let kinds = [
        &ROOT_UNBOUND, &ROOT_NO_BYTES, &ROOT_SHORT, &ROOT_TEXTURE, &ROOT_CBV_OFF256, &LIMIT_NO_VIEW, &TABLE_UNBOUND,
        &CONSTANTS_UNSET, &VIEW_ADDRESS_ZERO, &ENTRY_OUTSIDE, &ENTRY_UNWRITTEN, &ENTRY_ACCESS, &ENTRY_KIND, &ENTRY_FORM,
        &ENTRY_DIMENSION, &ENTRY_SHORT, &ENTRY_LAYOUT, &SLOTS_UNSET, &RT_UNSET,
    ];
    let before: Vec<u64> = kinds.iter().map(|k| k.get()).collect();
    let not_known = LAYOUT_NOT_KNOWN.get();
    engine::before_draw(&mut st, &rs, &l);
    // The check is off in release test builds and under VICTORY_CONTRACTS=0: nothing to count.
    // No list here moved `rt`, so its layout at the draw is not known and not judged, with the
    // layout model on or off: the submitted layout is not the draw's (run 16's 9 of 33; run 25's
    // 7,517 judged that way with the model on).
    for (k, b) in kinds.iter().zip(&before).filter(|_| on()) {
        if std::ptr::eq(*k, &ENTRY_LAYOUT) {
            assert_eq!(k.get(), *b, "not judged from another list's layout");
            assert!(LAYOUT_NOT_KNOWN.get() > not_known, "counted as not known");
            continue;
        }
        assert!(k.get() > *b, "named: {}", k.name);
    }
    // Lane I1: a table in the view table outside the ring is right in the engine path (it reaches
    // the program as its offset there, each entry through the slot table): no kind names it. Root
    // arguments are kept by place (places.rs): a signature with the same places reads them
    // (nothing named); one whose places moved reads each parameter at its own place: a place
    // nothing wrote, and one another kind of argument wrote, are named.
    use crate::places::{of, CONSTANTS as C, TABLE as T, VIEW as V};
    let mut a_kinds = vec![(T, 1); 14];
    (a_kinds[3], a_kinds[4]) = ((V, 2), (C, 1));
    let bind_c = engine::parse("stage\tCs\nuser_dwords\t2\nuser\t0\t13\tTable\t0\nuser\t1\t4\tConstants\t0\nroot_srv\t3\n").unwrap();
    let (rs_c, l_c) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind_c)]).unwrap();
    let mut sc = engine::ListState::default();
    sc.signature(1, Some(of(&a_kinds, 0).compute));
    sc.table(13, view_table(dev).0 as u64);
    sc.constants(4, 1, [5u32].as_ptr(), 0);
    sc.view(3, args_va as u64 + 0x100);
    let counts = |ks: &[&host::Counter]| ks.iter().map(|k| k.get()).collect::<Vec<_>>();
    let k0 = counts(&kinds);
    let o0 = OTHER_KIND.get();
    engine::before_draw(&mut sc, &rs_c, &l_c);
    assert_eq!((counts(&kinds), OTHER_KIND.get()), (k0.clone(), o0), "all bound under the signature, the table off the ring: nothing named");
    sc.signature(2, Some(of(&a_kinds, 0).compute));
    engine::before_draw(&mut sc, &rs_c, &l_c);
    assert_eq!((counts(&kinds), OTHER_KIND.get()), (k0.clone(), o0), "the same places: read through them, nothing named");
    // Two dwords of constants first: every later place moves by one.
    let mut b_kinds = a_kinds.clone();
    b_kinds[0] = (C, 2);
    sc.signature(3, Some(of(&b_kinds, 0).compute));
    let (t0, c0) = (TABLE_UNBOUND.get(), CONSTANTS_UNSET.get());
    engine::before_draw(&mut sc, &rs_c, &l_c);
    if on() {
        assert!(TABLE_UNBOUND.get() > t0 && CONSTANTS_UNSET.get() > c0, "table 13 and the constants at places nothing wrote");
        assert!(OTHER_KIND.get() > o0, "the root view at a place the old view and constants wrote");
    }
    // R9: every root parameter a layout declares is bound (a root view has no bounds), and every
    // table entry a bind file says the program reads holds a view of its own: the slot table (not
    // made here), the remainder table, the ray-tracing registry (none yet), title memory (no
    // directory), a game root view the title never bound, and a table whose entries were never
    // written.
    let bind9 = engine::parse(concat!(
        "stage\tCs\nuser_dwords\t1\nuser\t0\t2\tTable\t0\n",
        "root_srv\t255\nroot_srv\t244\nroot_srv\t249\nroot_srv\t3\nroot_srv\t254\nroot_uav\t253\n",
        "memory\t254\t2097152\t65536\t2147483648\t253\t13194\n",
        "view\t2\t7000\tsrv\traw\t0\t0\nview\t2\t7001\tuav\ttex2d\t0\t0\ntable\t2\t2\n",
    )).unwrap();
    let (rs9, l9) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind9)]).unwrap();
    let mut st9 = engine::ListState::default();
    let t9 = ring + 32 * 6000;
    st9.table(2, t9 as u64);
    let holes = [0usize, 1, 7000, 7001].map(|e| t9 + e * 32);
    assert!(holes.iter().all(|&g| views::holds_own(g) == Some(false)), "the entries start never written");
    // What the console reads at a hole: the game's own record there. Entry 7001's holds an image
    // descriptor the game wrote itself (no call made a view there); entry 7000's only a first
    // dword (the game's free-list link, run 32): a null descriptor on the console, as the zeros.
    unsafe { std::ptr::write_unaligned(holes[3] as *mut [u64; 4], [0x1234_5600, 0x2403c, 0, 0]) };
    unsafe { std::ptr::write_unaligned(holes[2] as *mut [u64; 4], [0x1f40, 0, 0, 0]) };
    // Entry 1: a slot the game made a view at through the API (its handle has one on record) whose
    // host slot holds none now: the console reads that view there, so a lost view, its zero bytes
    // notwithstanding (r3k).
    views::set_owner(holes[1], 0x1000, 1);
    let counts = || [engine::NULLS_ZERO_RECORD.get(), engine::NULLS_READS_ZERO.get(), engine::NULLS_GAME_RECORD.get(), engine::NULLS_MADE_HERE.get()];
    let c0 = counts();
    let filled = views::NULLS_FILLED.get();
    let a9 = engine::before_draw(&mut st9, &rs9, &l9);
    let c1 = counts();
    assert_eq!([c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]], [1, 1, 1, 1], "a zero record, a free-list link, one descriptor the game wrote, one view the game made there");
    // The console's rules: a buffer of 0 records reads 0 whatever its base; an image with a
    // format and size does not.
    assert_eq!(engine::console_record([0x1234_5600, 0, 0, 0], true), 1);
    assert_eq!(engine::console_record([0x1234_5600 | 0x10 << 32, 0x2403c, 0, 0], true), 2, "a buffer of 0x2403c records");
    assert_eq!(engine::console_record([0x1234_5600 | 0x10 << 32, 0x0, 0, 0], true), 1, "a buffer of 0 records");
    assert_eq!(engine::console_record([0x1234_5600 | 0x10 << 32, 0x0, 0, 0], false), 2, "an image with dword 1 set");
    assert!(a9.slots.is_some_and(|s| s.1 != 0) && a9.remainders.is_some_and(|s| s.1 != 0) && a9.rt.is_some_and(|s| s.1 != 0), "t255, t244, t249 bound");
    assert!(a9.memory.is_some_and(|m| m.1 != 0 && m.3 != 0), "title memory's directory and faults bound");
    assert!(a9.views.iter().all(|v| v.4 != 0), "every game root view bound");
    assert!(holes.iter().all(|&g| views::holds_own(g) == Some(true)), "each hole a null view of its own");
    assert_eq!(views::NULLS_FILLED.get(), filled + 4);
    // The unwritten line's extent and laps: entries 0 and 1 now hold views of their own, written
    // at this present.
    let p = host::meter::presents();
    assert_eq!(views::table_laps(t9, 2), format!("entries with a view of their own (entry@present written): [0@{p} 1@{p}], present now {p}"));
    // Slot 71 at entry 7001 with no texture at its address: a null view, kept; once a texture's
    // home is there, the draw's walk (fill_holes) makes it again over it.
    let uav_va = 0x5200_0000_0000usize;
    let t2 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 4, Height: 4, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let uav_at = UavAt(D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: t2.Format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    }, uav_va as u64);
    let (kept9, remade9) = (pending::MADE_NULL.get(), pending::REMADE.get());
    call!(dev, 71, fn(*const D3D12_RESOURCE_DESC, *const UavAt, usize), &t2, &uav_at, t9 + 7001 * 32);
    assert_eq!(pending::MADE_NULL.get(), kept9 + 1, "no texture there: a null UAV, kept");
    let tex9 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &t2, D3D12_RESOURCE_STATE_COMMON);
    mem::set_home(uav_va, 0x10000, &real_resource(tex9).unwrap(), 0);
    engine::before_draw(&mut st9, &rs9, &l9);
    assert_eq!(pending::REMADE.get(), remade9 + 1, "the draw's walk made it again over the texture now there");
    engine::before_draw(&mut st9, &rs9, &l9);
    assert_eq!(pending::REMADE.get(), remade9 + 1, "once");
    mem::clear_home(uav_va, 0x10000);
    // A texture view made at address 0 (its texture not placed yet) in an entry a program
    // reads: the contract names the read.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvZ(D3D12_SHADER_RESOURCE_VIEW_DESC, u64);
    let bind0 = engine::parse("stage\tCs\nuser_dwords\t1\nuser\t0\t2\tTable\t0\nview\t2\t0\tsrv\ttex2d\t0\t0\ntable\t2\t1\n").unwrap();
    let (rs0, l0) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind0)]).unwrap();
    let tz = ring + 32 * 6200;
    let srv0 = SrvZ(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: t2.Format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    }, 0);
    call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvZ, usize), &t2, &srv0, tz);
    let mut st0 = engine::ListState::default();
    st0.table(2, tz as u64);
    let z0 = ENTRY_AT_ZERO.get();
    engine::before_draw(&mut st0, &rs0, &l0);
    if on() {
        assert_eq!(ENTRY_AT_ZERO.get(), z0 + 1, "a view made at address 0 that the program reads is named");
    }
    engine::before_draw(&mut st9, &rs9, &l9);
    assert_eq!(views::NULLS_FILLED.get(), filled + 4, "filled once");

    // Cached: a pipeline's shape of bindings is checked its first four draws, then no more (the
    // table moved, as the ring moves it each draw).
    for _ in 0..3 {
        engine::before_draw(&mut st, &rs, &l);
    }
    st.table(2, (ring + 32 * 120) as u64);
    let again: Vec<u64> = kinds.iter().map(|k| k.get()).collect();
    engine::before_draw(&mut st, &rs, &l);
    assert_eq!(kinds.iter().map(|k| k.get()).collect::<Vec<_>>(), again);

    // a3: the frame's work reaches the totals at a present (other tests add too: at least ours).
    tallies_to_meter();
    for (k, least) in [(DISPATCH, 4), (INDIRECT, 5)] {
        assert!(TALLIED[k].get() >= least, "{}: {}", TALLIED[k].name, TALLIED[k].get());
    }

    states_on_homes(StatesKit { dev, dev12: &dev12, list, queue, fence, sigs: &sigs, args, out, rb_out, cpipe, vpipe, wait: &wait, read: &read, open: &open, compute_binds: &compute_binds, buf: &buf });

    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "no debug-layer errors");
    }
}

/// An acceleration-structure view (slot 18, and slot 70 with the address after the description)
/// keeps the structure's title address for the view-address words rt's registry is keyed by; the
/// PC slot gets a null view, never a PC structure view at a title address.
#[test]
fn an_acceleration_structure_view_keeps_the_structures_title_address() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let (table, ring, _) = view_table(dev);
    let tlas = 0x1f9a_0040_0000u64;
    let rtas = |va: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: va } },
    };
    let n = STRUCTURE_VIEWS.get();
    let slot = table + 32 * 50;
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), std::ptr::null_mut(), &rtas(tlas), slot);
    assert_eq!(views::address(slot), tlas, "slot 18: the top level's title address");
    // Slot 70: (resource description, view description + the address).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);
    let buf = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 0x10000, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let slot70 = table + 32 * 51;
    call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &buf, &SrvAt(rtas(0), tlas + 0x1000, 0, 0, 0), slot70);
    assert_eq!(views::address(slot70), tlas + 0x1000, "slot 70: the address after the description when the view names none");
    assert_eq!(STRUCTURE_VIEWS.get(), n + 2);
    // A copy into the ring carries it, as the game stages its tables.
    let r = ring + 32 * 31_000;
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, r, slot, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    assert_eq!(views::address(r), tlas, "carried by a copy");
    engine::TEST_ENGINE.set(false);
}

/// A slot holding a texture view at address 0 (an unplaced streaming texture) made again with an
/// address is counted; one made again at 0, a buffer view, or a slot never at 0 is not.
#[test]
fn a_view_slot_at_address_0_made_again_with_an_address_is_counted() {
    let n = AT_ZERO_PLACED.get();
    let (a, b) = (0x7000_0000usize, 0x7000_0020usize);
    zero_watch(a, 0, true);
    zero_watch(a, 0, true);
    assert_eq!(AT_ZERO_PLACED.get(), n, "made again at 0: still unplaced");
    zero_watch(b, 0x1234_0000, true);
    zero_watch(a, 0x1f90_0000, true);
    assert_eq!(AT_ZERO_PLACED.get(), n + 1, "made again with an address");
    zero_watch(a, 0x1f90_0000, true);
    zero_watch(b, 0, false);
    zero_watch(b, 0x10, false);
    assert_eq!(AT_ZERO_PLACED.get(), n + 1, "once only; buffers and slots never at 0 not counted");
}

/// A view made in one of the game's CPU-only heaps (no shader reads there) keeps its remainder,
/// facts and title address by handle; a copy to another CPU-only heap and then into the view table
/// carries them all (run 11: 5,252 views off the 16-byte line in CPU-only heaps). A constant-buffer
/// view's slot gives its address to a view-address word (engine 0x101) like any buffer view's.
#[test]
fn a_view_staged_through_cpu_only_heaps_keeps_its_remainder_and_address() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let (table, ring, _) = view_table(dev);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &desc, D3D12_RESOURCE_STATE_COMMON);
    let ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let heap = || {
        let mut h: P = std::ptr::null_mut();
        assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 4, 0, 0], &NO_IID, &mut h).is_ok());
        call!(h, 9, fn() -> usize,)
    };
    let (a, c) = (heap(), heap());
    // An unordered structured view of 28-byte elements from byte 28: 12 bytes past its 16-byte line.
    let u28 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 1, NumElements: 16, StructureByteStride: 28, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE } },
    };
    let off16 = OFF16_IN_HEAPS.get();
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), b, std::ptr::null_mut(), &u28, a);
    assert_eq!(OFF16_IN_HEAPS.get(), off16 + 1, "counted, not a stop");
    let (rem, facts, addr) = (views::remainder(a), views::facts(a), views::address(a));
    assert_eq!(rem, 12);
    assert_ne!(addr, 0, "the view's title address, kept by handle");
    // CPU-only heap to CPU-only heap, then into the ring.
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, c, a, ty);
    assert_eq!((views::remainder(c), views::facts(c), views::address(c)), (rem, facts, addr), "a copy between CPU-only heaps carries them");
    let slot = ring + 32 * 30_000;
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, slot, c, ty);
    assert_eq!((views::remainder(slot), views::facts(slot), views::address(slot)), (rem, facts, addr), "and on into the view table");
    // A constant-buffer view at an address: its slot gives the address; a null one gives 0.
    let fake = 0x5200_0000_0000usize;
    let cbuf = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &D3D12_RESOURCE_DESC { Width: 0x1000, Flags: D3D12_RESOURCE_FLAG_NONE, ..desc }, D3D12_RESOURCE_STATE_GENERIC_READ);
    mem::set_home(fake, 0x1000, &real_resource(cbuf).unwrap(), 0);
    let cbv = table + 32 * 40;
    call!(dev, 17, fn(*const (u64, u32), usize), &((fake + 0x100) as u64, 64u32), cbv);
    assert_eq!(views::address(cbv), (fake + 0x100) as u64, "a constant-buffer view's address");
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, slot, cbv, ty);
    assert_eq!(views::address(slot), (fake + 0x100) as u64, "carried by a copy");
    call!(dev, 17, fn(*const (u64, u32), usize), std::ptr::null(), cbv);
    assert_eq!(views::address(cbv), 0, "a null constant-buffer view: none");
    mem::clear_home(fake, 0x1000);
    engine::TEST_ENGINE.set(false);
}

/// Buffer views in the form each program reads them (engine runs with the cache's raw twins): the
/// console's buffer descriptor is an address, a stride, a count and a format, and the instruction
/// decides how it is read, so one game slot is read raw by one program and structured or typed by
/// another. xlate reads raw and structured buffers as bytes through the slot's twin (the slot
/// table's second run) and typed ones through the slot's own view. So (lane I2) a structured title
/// view is raw in its own slot, which is its twin too (no extra host slot); a typed one keeps its
/// typed view and gets a raw twin of the same bytes, at view making (slots 18, 19), carried by
/// descriptor copies (slot 24) from the table and from a CPU-only heap of the game's; a twin is given
/// back when its slot's view needs none, and taken again three presents later.
#[test]
fn buffer_views_in_the_programs_form() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (table, ring, _) = view_table(dev);
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: uav, ..Default::default()
    };
    let b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &desc, D3D12_RESOURCE_STATE_COMMON);
    let srv = |format: DXGI_FORMAT, first: u64, n: u32, stride: u32, flags: D3D12_BUFFER_SRV_FLAGS| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: stride, Flags: flags } },
    };
    let at = |k: usize| ring + 32 * (20_000 + k);
    let make = |d: &D3D12_SHADER_RESOURCE_VIEW_DESC, h: usize| call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), b, d, h);
    // 0: structured of 16 bytes from byte 48; 1: typed four floats from byte 160; 2: raw; 3: an
    // unordered structured view of 8 bytes; 4: a copy of 0; 5: a structured view made in a CPU-only
    // heap and copied in; 6: structured, then made raw over it.
    let none = D3D12_BUFFER_SRV_FLAG_NONE;
    make(&srv(DXGI_FORMAT_UNKNOWN, 3, 10, 16, none), at(0));
    make(&srv(DXGI_FORMAT_R32G32B32A32_FLOAT, 10, 4, 0, none), at(1));
    make(&srv(DXGI_FORMAT_R32_TYPELESS, 64, 16, 0, D3D12_BUFFER_SRV_FLAG_RAW), at(2));
    let u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 128, NumElements: 32, StructureByteStride: 8, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE } },
    };
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), b, std::ptr::null_mut(), &u, at(3));
    let ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, at(4), at(0), ty);
    let mut cpu_heap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 4, 0, 0], &NO_IID, &mut cpu_heap).is_ok());
    let cpu = call!(cpu_heap, 9, fn() -> usize,);
    make(&srv(DXGI_FORMAT_UNKNOWN, 2, 8, 32, none), cpu);
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, at(5), cpu, ty);
    make(&srv(DXGI_FORMAT_UNKNOWN, 3, 10, 16, none), at(6));
    make(&srv(DXGI_FORMAT_R32_TYPELESS, 64, 16, 0, D3D12_BUFFER_SRV_FLAG_RAW), at(6));
    // 7: an unordered structured view of 28 bytes from byte 28 (12 bytes past a 16-byte line: the
    // particle bounds' form, run6); 8: typed (a twin), then structured over it (the twin given back).
    let u28 = D3D12_UNORDERED_ACCESS_VIEW_DESC { Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 1, NumElements: 16, StructureByteStride: 28, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE } }, ..u };
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), b, std::ptr::null_mut(), &u28, at(7));
    // Per-slot fallback path (`SharedTwinMode::Off`): typed (a twin), then structured over it
    // (the twin given back to `spare` and quarantined for three presents before reuse).
    let prev_st = views::test_set_shared_twin_mode(views::SharedTwinMode::Off);
    let persist = |k: usize| table + 32 * (20_000 + k);
    let given = views::TWINS_GIVEN_BACK.get();
    make(&srv(DXGI_FORMAT_R32_UINT, 8, 4, 0, none), persist(0));
    let typed_twin = engine::slot_entries(views::get().unwrap().game_slot(persist(0)).unwrap()).unwrap().1;
    make(&srv(DXGI_FORMAT_UNKNOWN, 3, 10, 16, none), persist(0));
    assert_eq!(views::TWINS_GIVEN_BACK.get(), given + 1, "a persistent typed view's twin given back when a structured view replaces it");
    // The given-back slot is taken again only three presents later (lists in flight read it).
    let taken = views::SPARES_TAKEN.get();
    make(&srv(DXGI_FORMAT_R32_UINT, 8, 4, 0, none), at(9));
    assert_eq!(views::SPARES_TAKEN.get(), taken, "not taken within three presents");
    views::TEST_PRESENTS.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
    make(&srv(DXGI_FORMAT_R32_UINT, 8, 4, 0, none), at(10));
    assert_eq!(views::SPARES_TAKEN.get(), taken + 1, "taken three presents later");
    assert_eq!(engine::slot_entries(views::get().unwrap().game_slot(at(10)).unwrap()).unwrap().1, typed_twin, "the given-back twin slot");
    // Ring slot `at(8)` on a wide (>=2M) host heap: retains its attached twin slot across
    // structured/texture overwrites (avoiding `spare` mutex churn) while routing raw reads to `hs`,
    // and reuses the same twin slot when a typed view next lands on `at(8)`.
    make(&srv(DXGI_FORMAT_R32_UINT, 8, 4, 0, none), at(8));
    let ring_twin = engine::slot_entries(views::get().unwrap().game_slot(at(8)).unwrap()).unwrap().1;
    let given_ring = views::TWINS_GIVEN_BACK.get();
    make(&srv(DXGI_FORMAT_UNKNOWN, 3, 10, 16, none), at(8));
    if views::host_slots() >= 2_000_000 {
        assert_eq!(views::TWINS_GIVEN_BACK.get(), given_ring, "wide host heap retains ring twin slot without spare churn");
        let after_struct = engine::slot_entries(views::get().unwrap().game_slot(at(8)).unwrap()).unwrap();
        assert_eq!(after_struct.0, after_struct.1, "structured ring view routes raw reads to its own host slot");
        let taken_ring = views::SPARES_TAKEN.get();
        make(&srv(DXGI_FORMAT_R32_UINT, 8, 4, 0, none), at(8));
        assert_eq!(views::SPARES_TAKEN.get(), taken_ring, "reusing retained ring twin does not touch spare");
        assert_eq!(engine::slot_entries(views::get().unwrap().game_slot(at(8)).unwrap()).unwrap().1, ring_twin, "ring slot reused its retained twin host slot");
        make(&srv(DXGI_FORMAT_UNKNOWN, 3, 10, 16, none), at(8));
    }
    views::test_set_shared_twin_mode(prev_st);
    // 11: a typed unordered view of 32-bit words from byte 20 (4 bytes past a 16-byte line): a
    // counter cleared by typed stores through the slot's own view and added to through its raw
    // twin, as the clear passes and the passes that count do (runs 6, 8, 9).
    let u32v = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_UINT, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 5, NumElements: 8, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE } }, ..u };
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), b, std::ptr::null_mut(), &u32v, at(11));
    let counter = engine::slot_entries(views::get().unwrap().game_slot(at(11)).unwrap()).unwrap();
    assert_ne!(counter.0, counter.1, "a typed view: a raw twin of its own");
    assert_eq!(views::twin_facts(at(11)), Some([0x101, 4, 9, 36, 39, 0x1688, 1, 0]), "its twin from byte 16 (the 16-byte line below byte 20), 9 words");
    assert_eq!(views::remainder(at(11)), 0, "the typed view itself has no remainder (it starts at its own first element)");
    // 12: a structured view of 4-byte elements (format unknown, stride 4) from byte 8, read typed
    // (`buffer_load_format_x`, as the light probes' GenerateArgs reads its counters): R32_UINT, the
    // word whole, not R8G8B8A8_UNORM (a 0xFF byte read as 1.0).
    make(&srv(DXGI_FORMAT_UNKNOWN, 2, 8, 4, none), at(12));
    let words = engine::slot_entries(views::get().unwrap().game_slot(at(12)).unwrap()).unwrap();

    // The contract check: two programs read slot 0, one raw and one structured, and others read
    // the rest in the forms their bind files say; nothing is named. A structured read of another
    // element size than the title's structured view is not named (xlate steps by the view's own
    // stride, as the console does: run 19's ped materials); a typed read of another element size
    // than the title's typed view is (no twin can meet it).
    use engine::contract::*;
    let check = |views_: &str| {
        let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views_}")).unwrap();
        let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
        let mut st = engine::ListState::default();
        st.table(1, at(0) as u64);
        let before = ENTRY_FORM.get();
        engine::before_draw(&mut st, &rs, &l);
        ENTRY_FORM.get() - before
    };
    let red = [
        check("view\t1\t0\tsrv\traw\t0\t0\nview\t1\t1\tsrv\traw\t0\t0\nview\t1\t3\tuav\traw\t0\t0\nview\t1\t4\tsrv\traw\t0\t0\nview\t1\t5\tsrv\traw\t0\t0\nview\t1\t2\tsrv\traw\t0\t0\n"),
        check("view\t1\t0\tsrv\tstructured\t16\t0\nview\t1\t1\tsrv\ttyped\t16\t0\nview\t1\t3\tuav\tstructured\t8\t0\nview\t1\t5\tsrv\tstructured\t32\t0\n"),
        check("view\t1\t0\tsrv\tstructured\t8\t0\n"),
        check("view\t1\t1\tsrv\ttyped\t8\t0\n"),
    ];
    println!("ENTRY_FORM per check (raw readers, the title's form, another element size): {red:?}");
    // Row C2: a read past a view's end counted by the game's view's form. Slot 0 is structured
    // (160 bytes), slot 2 raw (64), slot 1 typed (64): each short, counted structured, neither,
    // typed. A raw read of slot 1 goes through its raw twin and is still counted typed.
    let short = |views_: &str| {
        let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views_}")).unwrap();
        let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
        let mut st = engine::ListState::default();
        st.table(1, at(0) as u64);
        let before = [ENTRY_SHORT.get(), SHORT_STRUCTURED.get(), SHORT_TYPED.get()];
        engine::before_draw(&mut st, &rs, &l);
        [ENTRY_SHORT.get() - before[0], SHORT_STRUCTURED.get() - before[1], SHORT_TYPED.get() - before[2]]
    };
    let shorts = [
        short("view\t1\t0\tsrv\tstructured\t16\t200\n"),
        short("view\t1\t2\tsrv\traw\t0\t100\n"),
        short("view\t1\t1\tsrv\ttyped\t16\t100\n"),
        short("view\t1\t1\tsrv\traw\t0\t100\n"),
    ];
    // (lane S) The check samples the first few draws of each shape. A layout made in the place of
    // a dropped one (the same address) is another pipeline's: its draws are checked as a new shape.
    let same_place = {
        let make = |views_: &str| {
            let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views_}")).unwrap();
            let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
            (rs, std::sync::Arc::try_unwrap(l).unwrap())
        };
        let mut st = engine::ListState::default();
        st.table(1, at(0) as u64);
        let (rs, mut l) = make("view\t1\t2\tsrv\traw\t0\t16\n");
        for _ in 0..8 {
            engine::before_draw(&mut st, &rs, &l);
        }
        let (rs, second) = make("view\t1\t1\tsrv\ttyped\t16\t100\n");
        l = second;
        let before = SHORT_TYPED.get();
        engine::before_draw(&mut st, &rs, &l);
        SHORT_TYPED.get() - before
    };
    // The slot table: each slot's own host slot, and the twin a raw reader reads.
    let v = views::get().unwrap();
    let runs: Vec<(u32, u32)> = (0..9).map(|k| engine::slot_entries(v.game_slot(at(k)).unwrap()).unwrap()).collect();
    assert_ne!(runs[1].0, runs[1].1, "slot 1, typed: a raw twin of its own: {runs:?}");
    for k in [0, 2, 3, 4, 5, 6, 7, 8] {
        assert_eq!(runs[k].0, runs[k].1, "slot {k}: raw or structured, its twin is its own (raw) view: {runs:?}");
    }
    // The typed view's twin: raw over the same bytes (160 bytes in, 64 long: 16 words).
    let raw = |n: u32, uav: bool| [1 | (uav as u32) << 8, 4, n, n * 4, 39, 0x1688, 1, 0];
    assert_eq!(views::twin_facts(at(1)), Some(raw(16, false)));
    for k in [0, 3, 4, 5, 6, 7, 8] {
        assert_eq!(views::twin_facts(at(k)), None, "slot {k}: no twin");
    }
    assert_eq!(views::remainder(at(7)), 12, "the 28-byte view 12 bytes past its 16-byte line");

    // On the card (WARP): the bytes through both views of slot 0 and the unordered twin of slot 3,
    // read by a program that picks them from the heap as the translated ones do (raw through the
    // twin, structured through the slot's own view). The buffer's word i holds i.
    unsafe {
        let real = real_resource(b).unwrap();
        let mk = |ty: D3D12_HEAP_TYPE, len: u64, f: D3D12_RESOURCE_FLAGS, s: D3D12_RESOURCE_STATES| {
            let mut r: Option<ID3D12Resource> = None;
            dev12.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &D3D12_RESOURCE_DESC { Width: len, Flags: f, ..desc }, s, None, &mut r).unwrap();
            r.unwrap()
        };
        let up = mk(D3D12_HEAP_TYPE_UPLOAD, 1 << 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).unwrap();
        for i in 0..(1 << 14) {
            *(p as *mut u32).add(i) = i as u32;
        }
        let o = mk(D3D12_HEAP_TYPE_DEFAULT, 256, uav, D3D12_RESOURCE_STATE_COMMON);
        let rb = mk(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let ps = [
            D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 10 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 0, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        ];
        let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 2, pParameters: ps.as_ptr(), Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, ..Default::default() } } };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&rs, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = dev12.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
        // As the translated programs read: bytes through the twin, at remainder + i x stride + offset.
        const CS: &str = r#"cbuffer C : register(b0) { uint mode; uint twin; uint own; uint utwin; uint u28; uint rem; uint cown; uint ctwin; uint crem; uint sown; } RWByteAddressBuffer o : register(u0);
            [numthreads(1, 1, 1)] void main() {
                if (mode == 0) { ByteAddressBuffer t = ResourceDescriptorHeap[twin]; ByteAddressBuffer s = ResourceDescriptorHeap[own];
                    o.Store(0, t.Load(0)); o.Store(4, s.Load(0)); o.Store(8, t.Load(4)); o.Store(12, s.Load(16)); }
                else if (mode == 5) { Buffer<uint> t = ResourceDescriptorHeap[sown]; o.Store(56, t[5]); }
                else if (mode == 2) { RWBuffer<uint> c = ResourceDescriptorHeap[cown]; for (uint i = 0; i < 4; i++) { c[i] = 0; } }
                else if (mode == 3) { RWByteAddressBuffer w = ResourceDescriptorHeap[ctwin]; for (uint i = 0; i < 4; i++) { w.InterlockedAdd(crem + 4 * i, i + 1); } }
                else if (mode == 4) { RWBuffer<uint> c = ResourceDescriptorHeap[cown]; RWByteAddressBuffer w = ResourceDescriptorHeap[ctwin];
                    for (uint i = 0; i < 4; i++) { o.Store(32 + 4 * i, c[i]); } o.Store(48, w.Load(crem - 4)); o.Store(52, w.Load(crem + 16)); }
                else { RWByteAddressBuffer u = ResourceDescriptorHeap[utwin]; o.Store(16, u.Load(0));
                    RWByteAddressBuffer w = ResourceDescriptorHeap[u28];
                    o.Store(20, w.Load(rem + 2 * 28 + 4)); o.Store(24, w.Load(rem));
                    w.Store(rem + 3 * 28, 0xABCD); o.Store(28, w.Load(rem + 3 * 28)); } }"#;
        let cs = shader::dxc::Dxc::new().expect("dxc").compile(CS, "cs_6_6", &[]).unwrap();
        let cd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() }, ..Default::default() };
        let pipe: ID3D12PipelineState = dev12.CreateComputePipelineState(&cd).unwrap();
        let _ = std::mem::ManuallyDrop::into_inner(cd.pRootSignature);
        let q: ID3D12CommandQueue = dev12.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a: ID3D12CommandAllocator = dev12.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev12.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        let tr = |r: &ID3D12Resource, b: D3D12_RESOURCE_STATES, af: D3D12_RESOURCE_STATES| {
            let w = [0usize, r.as_raw() as usize, 0xffff_ffff | (b.0 as u32 as usize) << 32, af.0 as u32 as usize];
            l.ResourceBarrier(std::slice::from_raw_parts(w.as_ptr() as *const D3D12_RESOURCE_BARRIER, 1));
        };
        l.CopyBufferRegion(&real, 0, &up, 0, 1 << 16);
        tr(&real, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        l.SetDescriptorHeaps(&[Some(v.host.clone())]);
        l.SetComputeRootSignature(&root);
        l.SetPipelineState(&pipe);
        l.SetComputeRootUnorderedAccessView(1, o.GetGPUVirtualAddress());
        // The twin's remainder is the one the programs read by the twin's host slot (t244).
        let crem = views::twin_remainder(at(11)).unwrap();
        let k = [0u32, runs[0].1, runs[0].0, runs[3].1, runs[7].1, views::remainder(at(7)), counter.0, counter.1, crem, words.0];
        l.SetComputeRoot32BitConstants(0, 10, k.as_ptr() as _, 0);
        l.Dispatch(1, 1, 1);
        l.SetComputeRoot32BitConstant(0, 5, 0);
        l.Dispatch(1, 1, 1);
        tr(&real, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        l.SetComputeRoot32BitConstant(0, 1, 0);
        l.Dispatch(1, 1, 1);
        // The counter: a typed clear, then atomic adds through the twin, then both read (a UAV
        // barrier between passes, as the game's).
        let uavb = |r: &ID3D12Resource| {
            let w = [2usize, r.as_raw() as usize, 0, 0]; // D3D12_RESOURCE_BARRIER_TYPE_UAV
            l.ResourceBarrier(std::slice::from_raw_parts(w.as_ptr() as *const D3D12_RESOURCE_BARRIER, 1));
        };
        for m in 2..5u32 {
            uavb(&real);
            l.SetComputeRoot32BitConstant(0, m, 0);
            l.Dispatch(1, 1, 1);
        }
        tr(&o, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        tr(&real, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        l.CopyBufferRegion(&rb, 0, &o, 0, 256);
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev12.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&f, 1).unwrap();
        while f.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
        let mut r = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut r)).unwrap();
        let got = std::slice::from_raw_parts(r as *const u32, 15).to_vec();
        // Slot 7: element 2's word 1 at byte 28 + 56 + 4 (word 22), element 0 at byte 28 (word 7),
        // and element 3 written and read back where the title's element is.
        assert_eq!(got[..8], [12, 12, 13, 16, 256, 22, 7, 0xABCD], "slot 0 (structured, raw in its own slot) at byte 48; the unordered slot 3 at byte 1024; the 28-byte slot 7 by element");
        // Slot 11: the typed clear and the twin's adds meet on the same four words (bytes 20-35);
        // the words beside them (4 and 9) keep the buffer's i.
        assert_eq!(got[8..14], [1, 2, 3, 4, 4, 9], "a typed clear and raw-twin atomic adds on the same bytes");
        // Slot 12: element 5 from byte 8 is word 7, read whole by a typed load.
        assert_eq!(got[14], 7, "a typed read of a 4-byte structured view takes the word");
    }

    if on() {
        assert_eq!(red, [0, 0, 0, 1], "ENTRY_FORM per check: raw readers, the title's form, a structured read of another element size, a typed one");
        assert_eq!(shorts, [[1, 1, 0], [1, 0, 0], [1, 0, 1], [1, 0, 1]], "short entries by the game's view's form: structured, raw, typed, typed read raw through its twin");
        assert_eq!(same_place, 1, "a layout made where a dropped one was is checked as a new shape");
    }
    engine::TEST_ENGINE.set(false);
    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "no debug-layer errors");
    }
}

/// What `world` hands the resource-state tests (lane S).
struct StatesKit<'a> {
    dev: P,
    dev12: &'a ID3D12Device,
    list: P,
    queue: P,
    fence: P,
    sigs: &'a [P],
    args: P,
    out: P,
    rb_out: P,
    cpipe: P,
    vpipe: P,
    wait: &'a dyn Fn(u64),
    read: &'a dyn Fn(P, usize) -> Vec<u32>,
    open: &'a dyn Fn(),
    compute_binds: &'a dyn Fn(u32),
    buf: &'a dyn Fn(u64, D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC,
}

/// Lane S: buffers that are windows of one home (one real resource), as the game's are, used
/// the ways the run's errors 527 and 538 came from. Every list starts its buffers in COMMON
/// (the debug layer's own model: a buffer decays to COMMON at the end of each
/// ExecuteCommandLists, whatever it was made in), so each case is one submission.
fn states_on_homes(k: StatesKit) {
    let StatesKit { dev, dev12, list, queue, fence, sigs, args, out, rb_out, cpipe, vpipe, wait, read, open, compute_binds, buf } = k;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let e0 = debug_errors();
    let c0 = crate::states::counts();
    let texts = || { crate::drain_debug_messages(); crate::states::ERROR_TEXTS.lock().unwrap().iter().map(|t| t.chars().take(300).collect::<String>()).collect::<Vec<_>>() };
    crate::drain_debug_messages();
    crate::states::ERROR_TEXTS.lock().unwrap().clear();
    // The home: game memory opened for the card as a heap with one buffer over it, as mem's
    // `buffer_over` makes the write-only pool's (a custom heap: today's "promotes" guess says no),
    // and three game buffers made inside it (slot 133).
    let len = 1usize << 16;
    let mem_at = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, len, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) };
    let heap: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(mem_at) }.expect("game memory opened as a heap");
    let home: ID3D12Resource = {
        let d = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | uav, ..buf(len as u64, uav) };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev12.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let home_va = 0x5300_0000_0000usize;
    mem::set_home(home_va, len, &home, 0);
    let window = |off: usize| {
        let d = buf(256, uav);
        let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Width: d.Width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
        let mut o: P = std::ptr::null_mut();
        assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (home_va + off) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut o).is_ok());
        assert_eq!(real_of(o), home.as_raw(), "a window of the home");
        o
    };
    let (w1, w2, w3) = (window(0x100), window(0x1000), window(0x2000));
    // A buffer the game tracks the state of (slot 27), made in the copy state.
    let tracked = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf(256, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
    // A second list for a submission of two.
    let (mut alloc2, mut list2): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut alloc2).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], alloc2, std::ptr::null_mut(), &NO_IID, &mut list2).is_ok());
    assert!(call!(list2, 9, fn() -> HRESULT,).is_ok());
    let set = |base: u32, tag: u32| call!(list, 39, fn(u32, u32, *const u32, u32), 0, 2, [base, tag].as_ptr(), 0);
    let copy_in = |l: P, dst: P| call!(l, 15, fn(P, u64, P, u64, u64), dst, 0, args, 48, 12);
    let ei = |dst: P, base: u32, tag: u32| {
        set(base, tag);
        call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[2], 1, dst, 0, std::ptr::null_mut(), 0);
    };
    let out_back = |l: P| {
        call!(l, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)].as_ptr());
        call!(l, 86, fn(P, P, u32), rb_out, out, 0);
    };
    // (lane S, r3j) Each case's fence value must be above the last: a value already passed makes
    // `wait` return before the card has run the case, and its read-back is the last case's.
    let last = std::cell::Cell::new(0u64);
    let run = |lists: &[P], value: u64| {
        assert!(value > last.get(), "fence value {value} after {}: the wait would not wait", last.get());
        last.set(value);
        for &l in lists {
            assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        }
        call!(queue, 35, fn(u32, *const P, u64, u32), lists.len() as u32, lists.as_ptr(), 0, 0);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, value).is_ok());
        wait(value);
    };

    // 1. Copy, ExecuteIndirect, copy, ExecuteIndirect in one list, on a window of the home and on
    //    the tracked buffer; then a second list in the same submission copies into both again
    //    (gate6w2's 538 and 527: the home promoted to the indirect-argument state by the call, a
    //    copy into it later in the submission).
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    copy_in(list, w1);
    ei(w1, 0, 1400);
    copy_in(list, w1);
    ei(w1, 4, 1500);
    copy_in(list, tracked);
    ei(tracked, 8, 1600);
    copy_in(list, tracked);
    ei(tracked, 12, 1700);
    assert!(call!(alloc2, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(list2, 10, fn(P, P) -> HRESULT, alloc2, std::ptr::null_mut()).is_ok());
    copy_in(list2, w1);
    copy_in(list2, tracked);
    out_back(list2);
    run(&[list, list2], 20);
    assert_eq!(read(rb_out, 16)[0..16], [1400, 1401, 1402, 1403, 1500, 1501, 1502, 1503, 1600, 1601, 1602, 1603, 1700, 1701, 1702, 1703], "dispatched from the copied records");
    let e1 = debug_errors();
    let c1 = crate::states::counts();
    // The model moved them (not a quiet zero): reads after the copies, writes after the calls,
    // both buffers back to COMMON at list A's close and again at list B's.
    assert!(c1[1] >= c0[1] + 4 && c1[0] >= c0[0] + 2 && c1[4] >= c0[4] + 4, "{c0:?} -> {c1:?}");
    println!("states 1 (copy, indirect, copy, indirect; a second list copies again): {} errors {:?}", e1 - e0, texts());

    // 2. A root UAV write into the home (a dispatch), then an index read of the same bytes (a draw).
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    call!(list, 45, fn(u32, u64), 2, (home_va + 0x2000) as u64);
    set(0, 0);
    call!(list, 14, fn(u32, u32, u32), 1, 1, 1);
    // The title's own transition of the buffer between the write and the read. gfx sends none
    // of its own there: root views and index buffers are not fed to the state model
    // (states.rs), so the order of a write through a root view and a later read on the same
    // list is the title's barrier's to give. Without one WARP, which runs a dispatch on its
    // worker threads, may read first on a loaded machine (the draw then read the old indices).
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(w3, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDEX_BUFFER)].as_ptr());
    call!(list, 25, fn(P), vpipe);
    call!(list, 20, fn(D3D_PRIMITIVE_TOPOLOGY), D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    call!(list, 46, fn(u32, u64), 2, call!(out, 11, fn() -> u64,));
    call!(list, 40, fn(u32, u32, *const u32, u32), 0, 2, [48u32, 1800].as_ptr(), 0);
    let ibv = D3D12_INDEX_BUFFER_VIEW { BufferLocation: (home_va + 0x2000) as u64, SizeInBytes: 12, Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT };
    call!(list, 47, fn(*const D3D12_INDEX_BUFFER_VIEW), &ibv);
    call!(list, 13, fn(u32, u32, u32, i32, u32), 3, 1, 0, 0, 0);
    out_back(list);
    run(&[list], 21);
    assert_eq!(read(rb_out, 51)[48..51], [1800, 1801, 1802], "drawn with the indices the dispatch wrote");
    let e2 = debug_errors();
    println!("states 2 (a root UAV write, then an index read of the same home): {} errors {:?}", e2 - e1, texts());
    let _ = (w3, cpipe);

    // 3. The game's legacy barriers on a window of the home, after another window of it was used:
    //    the home has one state, and the game's before-state is about its window only.
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    copy_in(list, w2);
    ei(w2, 16, 1900);
    copy_in(list, w1);
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(w1, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)].as_ptr());
    ei(w1, 20, 2000);
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(w1, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_DEST)].as_ptr());
    copy_in(list, w1);
    out_back(list);
    run(&[list], 22);
    assert_eq!(read(rb_out, 24)[16..24], [1900, 1901, 1902, 1903, 2000, 2001, 2002, 2003], "dispatched from both windows");
    let e3 = debug_errors();
    let c3 = crate::states::counts();
    assert!(c3[2] >= c1[2] + 2, "the game's two transitions on the window sent from the home's state: {c1:?} -> {c3:?}");
    println!("states 3 (the game's legacy barriers on a window of the home): {} errors {:?}", e3 - e2, texts());

    // 4. Error 1047's class (lanes1): a list that only reads the home sends no transition at its
    //    close (a transition is an access the layer bars while another queue reads the buffer). A
    //    second reading list joins its submission; a list that then writes the home starts an
    //    ExecuteCommandLists of its own (the home still in the read state otherwise: error 538).
    //    (Only with its switch on, `VICTORY_READ_CARRY`.)
    let model_on = crate::states::read_carry();
    let reads = |l: P, at: u64| call!(l, 15, fn(P, u64, P, u64, u64), rb_out, at, w1, 0, 12);
    let second = || {
        assert!(call!(alloc2, 8, fn() -> HRESULT,).is_ok());
        assert!(call!(list2, 10, fn(P, P) -> HRESULT, alloc2, std::ptr::null_mut()).is_ok());
    };
    if model_on {
        open();
        reads(list, 0);
        second();
        reads(list2, 64);
        run(&[list, list2], 23);
        let c4 = crate::states::counts();
        assert_eq!((c4[4], c4[5], c4[6]), (c3[4], c3[5] + 2, c3[6]), "two reading lists: no return, both left in the read state, one batch: {c3:?} -> {c4:?}");
        open();
        reads(list, 0);
        second();
        copy_in(list2, w1);
        run(&[list, list2], 24);
        let c5 = crate::states::counts();
        // Reads of two kinds across the lists of one batch: an indirect-argument read, then a copy read.
        open();
        call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
        compute_binds(0);
        ei(w1, 24, 2100);
        out_back(list);
        second();
        reads(list2, 128);
        run(&[list, list2], 25);
        let c6 = crate::states::counts();
        assert_eq!(c6[6], c5[6], "an indirect-argument read and a copy read join one batch: {c5:?} -> {c6:?}");
        let e4 = debug_errors();
        println!("states 4 (a reading list, then a reading or a writing list in the same submission; two read kinds): {} errors {:?}", e4 - e3, texts());
        assert_eq!((c5[5], c5[6]), (c4[5] + 1, c4[6] + 1), "a writing list after a reading one: a new ExecuteCommandLists: {c4:?} -> {c5:?}");
    }
    let e4 = if model_on { debug_errors() } else { e3 };

    // 5. Lane S, round 3g: the game's enhanced buffer barriers (slot 146) on windows of the home,
    //    which now reach it: two windows of the one home in one group with different state pairs
    //    (the game batches up to 1,024: its copy-dest -> indirect-argument and its shader-resource
    //    -> unordered forms), after gfx's own legacy move of the home for a copy in the same list,
    //    then an ExecuteIndirect from the window (gfx's legacy move to INDIRECT_ARGUMENT).
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    copy_in(list, w1);
    let sent = crate::BUFFER_BARRIERS_PC.get();
    let bb = |w: P, sync: [u64; 2], access: [u64; 2]| [sync[0] | sync[1] << 32, access[0] | access[1] << 32, w as u64, 0, u64::MAX];
    let group = [bb(w1, [0x200, 0x800], [0x400, 0x200]), bb(w2, [0x80, 0x1000], [0x80, 0x10])].concat();
    call!(list, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 2 << 32, group.as_ptr() as u64]);
    assert_eq!(crate::BUFFER_BARRIERS_PC.get(), sent + 2, "both of the game's barriers reached the home");
    ei(w1, 28, 2200);
    out_back(list);
    run(&[list], 26);
    assert_eq!(read(rb_out, 32)[28..32], [2200, 2201, 2202, 2203], "dispatched from the copied records after the game's barriers");
    let e5 = debug_errors();
    println!("states 5 (the game's enhanced buffer barriers on two windows of one home, beside gfx's legacy moves): {} errors {:?}", e5 - e4, texts());

    // 6. Lane S, round 3h, run 33's three new classes from round 3g's barriers on the home:
    //    (a) the home moved by gfx's legacy transition (a copy into a window, then an
    //        ExecuteIndirect from it: COPY_DEST, then INDIRECT_ARGUMENT, explicit) and then named
    //        by the game's enhanced barrier on that window (6 -> 5): 1351 on the home;
    //    (b) across two lists of one submission, the home accessed through one window, then the
    //        game's barrier on another window from its state 0x16 (sync NONE, no access) to 5:
    //        1417 on the home ("accessed before, a barrier that specifies SyncBefore NONE").
    //    Sent as global barriers with the game's sync and access, the layer takes both.
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    copy_in(list, w1);
    ei(w1, 32, 2300);
    call!(list, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, bb(w1, [0x800, 0x1000], [0x200, 0x10]).as_ptr() as u64]);
    out_back(list);
    assert!(call!(alloc2, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(list2, 10, fn(P, P) -> HRESULT, alloc2, std::ptr::null_mut()).is_ok());
    call!(list2, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, bb(w3, [0, 0x1000], [0x8000_0000, 0x10]).as_ptr() as u64]);
    copy_in(list2, w1);
    run(&[list, list2], 27);
    assert_eq!(read(rb_out, 36)[32..36], [2300, 2301, 2302, 2303], "dispatched from the copied records");
    let e6 = debug_errors();
    println!("states 6 (the game's barrier on a home a legacy move left explicit; another window's from no access after the home was used, across lists): {} errors {:?}", e6 - e5, texts());
    mem::clear_home(home_va, 1);

    // 7. w-r3n, row G: a buffer over two pages that are one home (the area's record once its pages
    //    are one run, site mem_area_pages): the game's object over it is one part, and an indirect
    //    call through that object reads the record a compute pass wrote through the address past
    //    the first page (where a home cut at the page ended: the old cut).
    let len2 = 2usize << 16;
    let mem2 = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, len2, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) };
    let heap2: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(mem2) }.expect("two pages opened as a heap");
    let home2: ID3D12Resource = {
        let d = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | uav, ..buf(len2 as u64, uav) };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev12.CreatePlacedResource(&heap2, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let home2_va = 0x5310_0000_0000usize;
    mem::set_home(home2_va, len2, &home2, 0);
    let record = {
        let d = buf(len2 as u64, uav);
        let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Width: d.Width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
        let mut o: P = std::ptr::null_mut();
        assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, home2_va as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut o).is_ok());
        assert_eq!(real_of(o), home2.as_raw(), "the record over both pages: the home's one buffer");
        assert_eq!(pre_resource(o).parts_arc().map_or(1, |p| p.len()), 1, "one part, not one per page");
        o
    };
    let at = 0x10010u64;
    open();
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)].as_ptr());
    compute_binds(0);
    // The compute pass: dst.Store(t * 4, 1 + t) at the record's byte 0x10010, through the address:
    // the dispatch record (1, 2, 3).
    call!(list, 45, fn(u32, u64), 2, home2_va as u64 + at);
    set(0, 1);
    call!(list, 14, fn(u32, u32, u32), 1, 1, 1);
    // The title's own transition between the write and the read, as in case 2 (without it WARP
    // read the record before its dispatch had written it in 7 runs of 12 on a loaded machine).
    call!(list, 26, fn(u32, *const [usize; 4]), 1, [transition(record, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)].as_ptr());
    compute_binds(0);
    set(40, 3000);
    call!(list, 61, fn(P, u32, P, u64, P, u64), sigs[2], 1, record, at, std::ptr::null_mut(), 0);
    out_back(list);
    run(&[list], 28); // (orchestrator) 28: cases 5 and 6 used 26 and 27; a value already passed made this wait return at once (the suite aborted in 4 runs of 6)
    assert_eq!(read(rb_out, 44)[40..44], [3000, 3001, 3002, 3003], "dispatched from the record the compute pass wrote past the first page");
    let e7 = debug_errors();
    println!("states 7 (a compute write past the first page, read by an indirect call through the object): {} errors {:?}", e7 - e6, texts());
    mem::clear_home(home2_va, 1);
    assert_eq!((e1 - e0, e2 - e1, e3 - e2, e4 - e3, e5 - e4, e6 - e5, e7 - e6), (0, 0, 0, 0, 0, 0, 0), "debug-layer errors in the state cases: {:?}", texts());
}

/// Run 16's screen-door draws drawn solid (139, every one with a fade form made later) and the
/// bounded compute form's same class: a program's second form made on a worker was "not made
/// yet" at its first draw or dispatch, which went on with the plain program. Its first ask now
/// decides it (made, or refused and counted) before the draw goes on.
#[test]
fn a_programs_second_form_is_decided_at_its_first_ask() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    assert!(later::on(), "pipelines made on workers (the run's default)");
    // A well-formed empty container (no parts: no program), which Direct3D 12 refuses cleanly.
    let mut empty = b"DXBC".to_vec();
    empty.extend([0u8; 16]);
    empty.extend([1u8, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let b = engine::Bounded::raw(&empty, engine::Bind::default());
    assert!(b.has_build_inputs(), "unmade bounded form holds build inputs before first partial dispatch");
    let _ = b.pipeline();
    assert!(b.decided(), "the form is decided before the dispatch goes on, not queued");
    assert!(!b.has_build_inputs(), "bounded build inputs must be released immediately after decision");
}

/// A pipeline's fade form is handed to the workers at the pipeline's first bind, once, and is
/// decided there (made, or refused and counted) with no faded draw: the first faded draw then
/// finds it and makes nothing on the drawing thread (a cold form costs the driver's compiler
/// half a second or more; six at their first faded draws made one 3 s frame).
#[test]
fn a_fade_form_is_made_by_a_worker_from_the_first_bind() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    assert!(later::on(), "pipelines made on workers (the run's default)");
    let device = crate::device().expect("the device");
    let root: ID3D12RootSignature = unsafe {
        let desc = D3D12_ROOT_SIGNATURE_DESC::default();
        let mut blob = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        device.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap()
    };
    // A stream with no programs and a well-formed empty container for the fade program: a
    // description Direct3D 12 refuses cleanly, which decides the form as a made one does.
    let mut empty = b"DXBC".to_vec();
    empty.extend([0u8; 16]);
    empty.extend([1u8, 0, 0, 0]);
    empty.extend(32u32.to_le_bytes());
    empty.extend(0u32.to_le_bytes());
    let fade = std::sync::Arc::new(engine::Fade::new(&[0u8; 0x400], &[], (root, std::sync::Arc::new(engine::Layout::default()), empty.into())));
    assert!(fade.has_build_inputs(), "unmade fade form holds build inputs before decision");
    let (ahead0, at_draw0) = engine::Fade::counts();
    fade.make_ahead();
    fade.make_ahead();
    assert_eq!(engine::Fade::counts().0, ahead0 + 1, "handed to the workers once");
    let t = std::time::Instant::now();
    while !fade.decided() && t.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(fade.decided(), "a worker decided the form with no faded draw");
    assert!(!fade.has_build_inputs(), "fade build inputs must be released immediately after decision");
    let _ = fade.pipeline();
    assert_eq!(engine::Fade::counts().1, at_draw0, "the first faded draw found it decided: nothing made on the drawing thread");
}

/// Lane D's bounded (.tc) compute forms from an engine cache, made on WARP with the root
/// signature gfx builds from their binding (Other(271) user data). Run alone, at a cache:
///   $env:VICTORY_ENGINE_CACHE = "<run>\native-cache-x14"; cargo test -p gfx --offline bounded_forms -- --ignored
#[test]
#[ignore]
fn bounded_forms_from_the_engine_cache_make_pipelines_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let keys: Vec<String> = std::fs::read_dir(engine::dir().join("dxil")).expect("an engine cache (VICTORY_ENGINE_CACHE)")
        .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".tc.bind").map(str::to_string))
        .take(64)
        .collect();
    assert!(!keys.is_empty(), "the cache has bounded forms");
    // WARP's waves are 4 lanes: a program that asks for 32 (as on the card) is refused in either
    // form; each bounded form is made exactly where its plain form is.
    let (mut made, mut both_refused) = (0, 0);
    for k in &keys {
        let plain = engine::Bounded::files(k, "").expect("its plain form").made_now();
        let bounded = engine::Bounded::from_key(k).expect("its bounded form").made_now();
        assert_eq!(bounded, plain, "{k}: the bounded form made where the plain one is");
        if bounded { made += 1 } else { both_refused += 1 }
    }
    println!("bounded forms made on WARP: {made} of {}; {both_refused} refused in both forms (wave size)", keys.len());
    assert!(made > 0);
}

/// (lane F, R7) A tracing program bound before rt's first registry reads the empty one: a card
/// address, count 0 and zeros over every byte the lookup reads (header and entry 0, 0-40), so
/// it finds no structure and traces no ray instead of reading an unset root SRV.
#[test]
fn the_empty_ray_tracing_registry_finds_nothing() {
    unsafe {
        crate::debug_first(); // before any device of the process (lib.rs debug_first)
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        let (r, va) = crate::memdir::empty_registry(&d.unwrap()).expect("WARP makes the empty registry");
        assert_ne!(va, 0);
        assert!(r.GetDesc().Width >= 80);
        let mut p = std::ptr::null_mut();
        r.Map(0, None, Some(&mut p)).unwrap();
        assert!(std::slice::from_raw_parts(p as *const u32, 20).iter().all(|&w| w == 0));
    }
}

/// Lane W (sched.rs): the console's waits on memory (list slot 74) and bottom-of-pipe values
/// (slot 72, flags 0) as fences in the console's order, through our tables on WARP with the
/// debug layer:
/// (a) a list reset while its submission waits on the card, then the list that opens its gate
///     recorded and submitted: no wait of ours, both recordings run, in order;
/// (b) the same closed list executed twice with a hold between;
/// (c) two lists in one submission, the second gated: the first's effect lands while the gate
///     is shut;
/// (d) a wait in the middle of a list: the first half's effect lands before the gate opens, and
///     the second half runs with the state set before the wait (no binds after it);
/// (e) a value written on one queue releases a wait on another;
/// (f) a timestamp and a value are in the game's memory when the game's fence cell says done.
#[test]
fn waits_and_writes_keep_the_consoles_order_on_warp() {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let queue = |ty: u32| {
        let mut q: P = std::ptr::null_mut();
        assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[ty, 0, 0, 1], &NO_IID, &mut q).is_ok());
        q
    };
    let (dq, cq) = (queue(0), queue(2));
    let alloc = |ty: u32| {
        let mut a: P = std::ptr::null_mut();
        assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, ty, &NO_IID, &mut a).is_ok());
        a
    };
    let list = |ty: u32, a: P| {
        let mut l: P = std::ptr::null_mut();
        assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[ty, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
        l
    };
    let fence = || {
        let mut f: P = std::ptr::null_mut();
        assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut f).is_ok());
        f
    };
    let (fd, fc) = (fence(), fence());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();

    // One compute program: out[c.x + i] = c.y + i, or with c.z an atomic count at word c.z.
    let ser: unsafe extern "system" fn(*const D3D12_VERSIONED_ROOT_SIGNATURE_DESC, *mut Option<ID3DBlob>, *mut Option<ID3DBlob>) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12SerializeVersionedRootSignature").unwrap().addr) };
    let ps = [
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 0, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
    ];
    let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 2, pParameters: ps.as_ptr(), ..Default::default() } } };
    let mut blob: Option<ID3DBlob> = None;
    assert!(unsafe { ser(&rs, &mut blob, std::ptr::null_mut()) }.is_ok());
    let blob = blob.unwrap();
    let mut root: P = std::ptr::null_mut();
    assert!(call!(dev, 16, fn(u32, *const c_void, usize, *const GUID, *mut P) -> HRESULT, 0, blob.GetBufferPointer(), blob.GetBufferSize(), &NO_IID, &mut root).is_ok());
    const CS: &str = r#"cbuffer C : register(b0, space901) { uint4 c; } RWByteAddressBuffer dst : register(u0);
        [numthreads(4, 1, 1)] void main(uint3 t : SV_DispatchThreadID) { if (c.z != 0) { if (t.x == 0) { uint o; dst.InterlockedAdd(c.z * 4, 1, o); } return; } dst.Store((c.x + t.x) * 4, c.y + t.x); }"#;
    let cs = shader::dxc::Dxc::new().expect("dxc").compile(CS, "cs_6_0", &[]).unwrap();
    let cd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(unsafe { typed::<ID3D12RootSignature>(root) }.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
        ..Default::default()
    };
    let pipe = wrap(Kind::Pipeline, unsafe { dev12.CreateComputePipelineState::<ID3D12PipelineState>(&cd) }.unwrap()) as P;
    let _ = std::mem::ManuallyDrop::into_inner(cd.pRootSignature);

    let buf = |heap: D3D12_HEAP_TYPE, f: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: f, ..Default::default()
        };
        committed(dev, heap, &d, state)
    };
    // A program's output and its read-back.
    let pair = || (buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON), buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
    let read = |r: P| {
        let mut p: *mut u32 = std::ptr::null_mut();
        assert!(call!(r, 8, fn(u32, *const D3D12_RANGE, *mut *mut u32) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
        let v = unsafe { std::slice::from_raw_parts(p, 4) }.to_vec();
        call!(r, 9, fn(u32, *const D3D12_RANGE), 0, std::ptr::null());
        v
    };
    // The game's view table and a sampler heap: every list binds both first.
    let (_, _, vheap) = view_table(dev);
    let mut sheap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[1u32, 0x80, 1, 0], &NO_IID, &mut sheap).is_ok());
    let open = |l: P, a: P| {
        assert!(call!(l, 10, fn(P, P) -> HRESULT, a, std::ptr::null_mut()).is_ok());
        call!(l, 32, fn(u32, *const P), 2, [vheap, sheap].as_ptr());
        call!(l, 33, fn(P), root);
        call!(l, 25, fn(P), pipe);
    };
    let barrier = |l: P, r: P, b: D3D12_RESOURCE_STATES, a: D3D12_RESOURCE_STATES| call!(l, 26, fn(u32, *const [usize; 4]), 1, [transition(r, b, a)].as_ptr());
    let consts = |l: P, tag: u32, count_at: u32| call!(l, 39, fn(u32, u32, *const u32, u32), 0, 3, [0, tag, count_at].as_ptr(), 0);
    let dispatch = |l: P| call!(l, 14, fn(u32, u32, u32), 1, 1, 1);
    let copy_out = |l: P, (out, rb): (P, P)| {
        barrier(l, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        call!(l, 86, fn(P, P, u32), rb, out, 0);
        barrier(l, out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    };
    // A dispatch writing tag.. into the pair's output, read back, the output left common.
    let work = |l: P, (out, rb): (P, P), tag: u32| {
        barrier(l, out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        call!(l, 45, fn(u32, u64), 1, call!(out, 11, fn() -> u64,));
        consts(l, tag, 0);
        dispatch(l);
        copy_out(l, (out, rb));
    };
    let wait74 = |l: P, cell: &AtomicU64, v: u64, flags: u32| call!(l, 74, fn(usize, u32, u64, u32), cell.as_ptr() as usize, 7, v, flags);
    let write72 = |l: P, cell: &AtomicU64, v: u64| call!(l, 72, fn(usize, u64, u32, u32), cell.as_ptr() as usize, v, 0x800, 0);
    let close = |l: P| assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    let exec = |q: P, ls: &[P]| call!(q, 35, fn(u32, *const P, u64, u32), ls.len() as u32, ls.as_ptr(), 0, 0);
    let signal = |q: P, f: P, v: u64| assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, v).is_ok());
    let done = |f: P| call!(f, 8, fn() -> u64,);
    let finished = |f: P, v: u64| {
        assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, v, event).is_ok());
        assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card reached {v}");
    };
    let until = |what: &str, f: &dyn Fn() -> bool| {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(10), "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    // The processor opens a gate as the game's flush job does, then the writer's hook runs.
    let open_gate = |g: &AtomicU64, v: u64| {
        g.store(v, Release);
        unsafe { crate::sched::gate_written(0, 0, 0, 0, 0) };
    };
    let tags = |t: u32| vec![t, t + 1, t + 2, t + 3];

    // (c) Two lists in one submission, the second behind a gate the processor opens.
    let (g1, x1) = (Box::new(AtomicU64::new(0)), Box::new(AtomicU64::new(0)));
    let (p1, p2) = (pair(), pair());
    let (l1, l2) = (list(0, alloc(0)), list(0, alloc(0)));
    close(l1);
    close(l2);
    open(l1, alloc(0));
    work(l1, p1, 100);
    write72(l1, &x1, 1);
    close(l1);
    open(l2, alloc(0));
    wait74(l2, &g1, 1, 1);
    work(l2, p2, 200);
    close(l2);
    exec(dq, &[l1, l2]);
    signal(dq, fd, 1);
    until("(c) the first list's value signalled while the second waits", &|| crate::sched::cell_done(x1.as_ptr() as usize).is_some_and(|v| v >= 1));
    assert_eq!(read(p1.1), tags(100), "(c) the first list ran while the gate was shut");
    assert_eq!(done(fd), 0, "(c) the second list waits for its gate");
    open_gate(&g1, 1);
    finished(fd, 1);
    assert_eq!(read(p2.1), tags(200), "(c) the second list ran once the gate opened");

    // (d) A wait in the middle of a list; the half after it binds nothing.
    let g2 = Box::new(AtomicU64::new(0));
    let (p3a, p3b) = (pair(), pair());
    let l3 = list(0, alloc(0));
    close(l3);
    open(l3, alloc(0));
    barrier(l3, p3a.0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    call!(l3, 45, fn(u32, u64), 1, call!(p3a.0, 11, fn() -> u64,));
    consts(l3, 300, 0);
    dispatch(l3);
    copy_out(l3, p3a);
    barrier(l3, p3a.0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    consts(l3, 400, 0);
    // The same root signature again: it keeps its place ahead of its arguments.
    call!(l3, 33, fn(P), root);
    let cuts = crate::sched::CUTS.get();
    wait74(l3, &g2, 1, 1);
    assert_eq!(crate::sched::CUTS.get(), cuts + 1, "(d) the list is cut at its wait");
    dispatch(l3);
    barrier(l3, p3a.0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    call!(l3, 86, fn(P, P, u32), p3b.1, p3a.0, 0);
    barrier(l3, p3a.0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    close(l3);
    exec(dq, &[l3]);
    signal(dq, fd, 2);
    until("(d) the half before the wait ran", &|| read(p3a.1) == tags(300));
    assert_eq!((done(fd), read(p3b.1)), (1, vec![0; 4]), "(d) the half after the wait waits for its gate");
    open_gate(&g2, 1);
    finished(fd, 2);
    assert_eq!(read(p3b.1), tags(400), "(d) the half after the wait ran with the state set before it");

    // (e) and (f): a value written on the direct queue releases a wait on the compute queue; the
    // value and a timestamp are in memory when the direct fence's cell says done.
    let x2 = Box::new(AtomicU64::new(0));
    let stamp = Box::new(AtomicU64::new(0));
    let (p4, p5, p6) = (pair(), pair(), pair());
    let (c0, c1, d1) = (list(2, alloc(2)), list(2, alloc(2)), list(0, alloc(0)));
    for l in [c0, c1, d1] {
        close(l);
    }
    open(c0, alloc(2));
    work(c0, p6, 550);
    close(c0);
    open(c1, alloc(2));
    wait74(c1, &x2, 5, 0);
    work(c1, p4, 500);
    close(c1);
    open(d1, alloc(0));
    work(d1, p5, 600);
    write72(d1, &x2, 5);
    call!(d1, 72, fn(usize, u64, u32, u32), stamp.as_ptr() as usize, 0, 0, 1);
    close(d1);
    exec(cq, &[c0]);
    signal(cq, fc, 1);
    exec(cq, &[c1]);
    signal(cq, fc, 2);
    finished(fc, 1);
    assert_eq!(done(fc), 1, "(e) the compute list waits for the direct queue's value");
    exec(dq, &[d1]);
    signal(dq, fd, 3);
    finished(fc, 2);
    assert_eq!((read(p4.1), read(p5.1), read(p6.1)), (tags(500), tags(600), tags(550)), "(e) both queues' lists ran");
    let cell = call!(fd, 12, fn() -> *mut u64,);
    until("(f) the direct fence's cell reaches 3", &|| unsafe { std::ptr::read_volatile(cell) } >= 3);
    assert_eq!(x2.load(Acquire), 5, "(f) the value is in memory when the fence's cell says done");
    assert_ne!(stamp.load(Acquire), 0, "(f) the timestamp is in memory when the fence's cell says done");

    // (a) A list reset while its submission waits on the card, then the list that opens its
    // gate recorded and submitted after the list's next recording: nothing of ours waits.
    let x3 = Box::new(AtomicU64::new(0));
    let (p7, p8) = (pair(), pair());
    let (l4, d2) = (list(2, alloc(2)), list(0, alloc(0)));
    close(l4);
    close(d2);
    open(l4, alloc(2));
    wait74(l4, &x3, 7, 0);
    work(l4, p7, 700);
    close(l4);
    exec(cq, &[l4]);
    signal(cq, fc, 3);
    let (swaps, ran, opened) = (crate::sched::SWAPS.get(), crate::sched::RAN_BEFORE.get(), crate::sched::OPENED.get());
    open(l4, alloc(2));
    assert_eq!(crate::sched::SWAPS.get(), swaps + 1, "(a) the reset took another PC list (its own is on the card)");
    assert_eq!(crate::sched::OPENED.get(), opened, "(a) the list taken is not opened by us: the game's reset is its only reset on the allocator");
    work(l4, p8, 800);
    close(l4);
    exec(cq, &[l4]);
    signal(cq, fc, 4);
    open(d2, alloc(0));
    write72(d2, &x3, 7);
    close(d2);
    exec(dq, &[d2]);
    signal(dq, fd, 4);
    finished(fc, 4);
    assert_eq!((read(p7.1), read(p8.1)), (tags(700), tags(800)), "(a) both recordings ran");
    assert_eq!(crate::sched::RAN_BEFORE.get(), ran, "(a) no wait of ours for the card");
    // (a) With no pooled list of the type: one is made closed, opened by nobody, and takes a
    // reset on an allocator as the game's reset gives it (no copy list was ever pooled here).
    {
        let (made, opened) = (crate::sched::CLOSED_MADE.get(), crate::sched::OPENED.get());
        let raw = crate::sched::closed(D3D12_COMMAND_LIST_TYPE_COPY).expect("(a) a closed list is made") as *mut c_void;
        assert_eq!((crate::sched::CLOSED_MADE.get(), crate::sched::OPENED.get()), (made + 1, opened), "(a) made closed, not opened");
        let l = unsafe { ID3D12GraphicsCommandList::from_raw(raw) };
        let a: ID3D12CommandAllocator = unsafe { crate::device().unwrap().CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
        assert_eq!(unsafe { l.GetType() }, D3D12_COMMAND_LIST_TYPE_COPY);
        // Reset succeeds only on a closed command list (calling Close() on an already-closed list
        // triggers D3D12 debug-layer error 547 and trips the zero-errors assertion below).
        unsafe { l.Reset(&a, None) }.expect("(a) it is closed already and its first reset is the caller's");
        unsafe { l.Close() }.unwrap();
    }

    // (b) The same closed list executed twice with a hold between: the second execution waits
    // for the first (the rule of the PC), which the gate holds; the gate opens once it waits.
    let g3 = Arc::new(AtomicU64::new(0));
    let p9 = pair();
    let l5 = list(2, alloc(2));
    close(l5);
    open(l5, alloc(2));
    wait74(l5, &g3, 1, 0);
    barrier(l5, p9.0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    call!(l5, 45, fn(u32, u64), 1, call!(p9.0, 11, fn() -> u64,));
    consts(l5, 0, 1);
    dispatch(l5);
    copy_out(l5, p9);
    close(l5);
    exec(cq, &[l5]);
    signal(cq, fc, 5);
    let ran = crate::sched::RAN_BEFORE.get();
    let g = g3.clone();
    let opener = std::thread::spawn(move || {
        let t = Instant::now();
        while crate::sched::RAN_BEFORE.get() == ran {
            assert!(t.elapsed() < Duration::from_secs(10), "(b) the second execution waits for the first");
            std::thread::sleep(Duration::from_millis(1));
        }
        g.store(1, Release);
        unsafe { crate::sched::gate_written(0, 0, 0, 0, 0) };
    });
    exec(cq, &[l5]);
    signal(cq, fc, 6);
    opener.join().unwrap();
    finished(fc, 6);
    assert_eq!(read(p9.1)[1], 2, "(b) the closed list ran twice");

    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "no debug-layer errors");
    }
}

/// Lane S, round 3g: the game's buffer barrier on a buffer whose home is game memory opened for
/// the card (a window of one home, slot 133: the game's pools, mem's pieces) reaches the card's
/// list. Before, a split buffer's barriers went only to its card parts, so a dispatch's writes
/// there met the next ExecuteIndirect with no barrier (the garbage-size families). The barrier is
/// the game's own UAV -> indirect-argument form (its state 5 -> 6: ALL_SHADING, UNORDERED_ACCESS
/// -> EXECUTE_INDIRECT, INDIRECT_ARGUMENT), and the debug layer takes it on that home.
#[test]
fn a_buffer_barrier_on_a_home_in_pc_memory_reaches_the_card_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let errors_before = debug_errors();
    let mut q: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0, 0, 0, 1], &NO_IID, &mut q).is_ok());
    let (mut a, mut l): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut a).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
    // The home: game memory opened as a heap, one buffer over it (as mem's `buffer_over`).
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let buf = |w: u64, f: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: w, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: f, ..Default::default() };
    let len = 1usize << 16;
    let mem_at = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, len, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) };
    let heap: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(mem_at) }.expect("game memory opened as a heap");
    let home: ID3D12Resource = {
        let d = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | uav, ..buf(len as u64, uav) };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev12.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let home_va = 0x5310_0000_0000usize;
    mem::set_home(home_va, len, &home, 0);
    // The game's records buffer: a window of the home (slot 133).
    let d = buf(256, uav);
    let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Width: d.Width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
    let mut w: P = std::ptr::null_mut();
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (home_va + 0x100) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut w).is_ok());
    assert_eq!(real_of(w), home.as_raw(), "a window of the home");
    assert!(crate::is_split(w), "a window has its home as its one part");
    // The game's barrier (slot 146, one buffer group): state 5 -> 6.
    let sent = crate::BUFFER_BARRIERS_PC.get();
    let e = [0x1000u64 | 0x800 << 32, 0x10u64 | 0x200 << 32, w as u64, 0, u64::MAX];
    call!(l, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, e.as_ptr() as u64]);
    assert_eq!(crate::BUFFER_BARRIERS_PC.get(), sent + 1, "the game's barrier reached the card (a global barrier for a home in PC memory)");
    // Round 3i's diag: the same barrier again with no work between is what joining would save;
    // both calls are sync points of their own (no other barrier in them).
    let (only, joinable) = (crate::GLOBAL_ONLY.get(), crate::GLOBAL_JOINABLE.get());
    call!(l, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, e.as_ptr() as u64]);
    if cfg!(debug_assertions) {
        assert_eq!((crate::GLOBAL_ONLY.get() - only, crate::GLOBAL_JOINABLE.get() - joinable), (1, 1), "a second global with the same words and no work between");
    }
    // A reserved buffer as a home (stream's window is one): the game's barrier on a window of it
    // asks nothing of its heap (901: GetHeapProperties on a reserved resource, run 33).
    let reserved: ID3D12Resource = {
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev12.CreateReservedResource(&buf(len as u64, uav), D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let reserved_va = 0x5320_0000_0000usize;
    // Registered as stream registers its window's reserved parts (an outer home over tiles).
    mem::set_outer_home_filled(reserved_va, len, &reserved, 0, |_| true);
    let mut wr: P = std::ptr::null_mut();
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (reserved_va + 0x100) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut wr).is_ok());
    assert_eq!(real_of(wr), reserved.as_raw(), "a window of the reserved home");
    let e2 = [0x1000u64 | 0x80 << 32, 0x10u64 | 0x80 << 32, wr as u64, 0, u64::MAX];
    call!(l, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | 1 << 32, e2.as_ptr() as u64]);
    assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    let mut f: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut f).is_ok());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, 1).is_ok());
    assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, 1, event).is_ok());
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card reached 1");
    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "no debug-layer errors");
    }
}

/// Lane S, round 3f: with the layout model off, a texture's layout (what stream's read-backs move
/// it from) is the one the lists submitted so far left it in, never one a list recorded and not
/// yet submitted set. The game locks a texture after a render it recorded and has not submitted
/// (X-723): a read-back from the recorded layout names one the layer does not hold (run 19's
/// RT/SR pair, 1334 on an unnamed list).
#[test]
fn a_textures_layout_is_the_submitted_lists_with_the_model_off() {
    if crate::layouts::on() {
        return;
    }
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let errors_before = debug_errors();
    let mut q: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0, 0, 0, 1], &NO_IID, &mut q).is_ok());
    let (mut a, mut l): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut a).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
    let td = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 16, Height: 16, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
    };
    let t = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &td, D3D12_RESOURCE_STATE_COMMON);
    assert_eq!(texture_layout(t), Some(0), "made in the common layout");
    // The game's barrier: common -> render target, the whole texture.
    let w = |p: [u32; 2]| p[0] as u64 | (p[1] as u64) << 32;
    call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w([0, 8]), w([0, 2]), t as u64, u32::MAX as u64, 0, 0, 0].as_ptr() as u64]);
    assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    assert_eq!(texture_layout(t), Some(0), "recorded and closed, not submitted: the layer still holds the common layout");
    call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    assert_eq!(texture_layout(t), Some(2), "submitted: the render-target layout");
    let mut f: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut f).is_ok());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, 1).is_ok());
    assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, 1, event).is_ok());
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card reached 1");
    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "no debug-layer errors");
    }
}

/// Lane S, round 3b: texture layouts across queues and gfx's own moves, on WARP under the debug
/// layer, through the game's slots (8 queues, 73 lists, 146 barriers, 35 submits).
/// (a) A compute list's first barrier names SHADER_RESOURCE where a direct list left the texture
///     in RENDER_TARGET, which a compute list cannot name: the move is made on gfx's direct queue,
///     ordered after the direct list's batch and before the compute list (else 1334).
/// (b) gfx's own move of every subresource (a read-back's) where they are in different layouts:
///     each from its own, and back (a whole-texture barrier from subresource 0's: 1334).
#[test]
fn texture_layouts_across_queues_and_own_moves_on_warp() {
    if !crate::layouts::on() {
        return;
    }
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let errors_before = debug_errors();
    crate::states::ERROR_TEXTS.lock().unwrap().clear();
    let texts = || crate::states::ERROR_TEXTS.lock().unwrap().iter().map(|t| t.chars().take(260).collect::<String>()).collect::<Vec<_>>();
    let queue = |ty: u32| {
        let mut q: P = std::ptr::null_mut();
        assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[ty, 0, 0, 1], &NO_IID, &mut q).is_ok());
        q
    };
    let (dq, cq) = (queue(0), queue(2));
    let made_list = |ty: u32| {
        let (mut a, mut l): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, ty, &NO_IID, &mut a).is_ok());
        assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[ty, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
        (a, l)
    };
    let ((da, dl), (ca, cl)) = (made_list(0), made_list(2));
    let reopen = |a: P, l: P| {
        assert!(call!(a, 8, fn() -> HRESULT,).is_ok());
        assert!(call!(l, 10, fn(P, P) -> HRESULT, a, std::ptr::null_mut()).is_ok());
    };
    let mut f: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut f).is_ok());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    let run = |q: P, l: P, v: u64| {
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
        assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, v).is_ok());
        assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, v, event).is_ok());
        assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card reached {v}");
    };
    let td = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 16, Height: 16, DepthOrArraySize: 1, MipLevels: 2, Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let t = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &td, D3D12_RESOURCE_STATE_COMMON);
    // A texture barrier as the game sends it: (access before, after), (layout before, after), subresources.
    let tb = |l: P, access: [u32; 2], layout: [u32; 2], sub: u32| {
        let w = |p: [u32; 2]| p[0] as u64 | (p[1] as u64) << 32;
        call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w(access), w(layout), t as u64, sub as u64, 0, 0, 0].as_ptr() as u64]);
    };
    let all = u32::MAX;

    // (a) As the game's queues hand work across (X-721): the direct list's second part waits for a
    //     cell the compute list writes, and nothing waits on the processor between the two
    //     submissions. The move waits only for the batch that left the texture there (the direct
    //     list's first part), not for the direct submission's end: no deadlock.
    let c0 = crate::layouts::counts();
    let cell: &'static std::sync::atomic::AtomicU64 = Box::leak(Box::default());
    tb(dl, [0, 8], [0, 2], all); // common -> target, on the direct queue
    call!(dl, 74, fn(usize, u32, u64, u32), cell.as_ptr() as usize, 7, 1, 1);
    tb(cl, [0x80, 0x10], [6, 3], all); // "shader resource" -> unordered, on the compute queue
    call!(cl, 72, fn(usize, u64, u32, u32), cell.as_ptr() as usize, 1, 0x800, 0);
    for (q, l) in [(dq, dl), (cq, cl)] {
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    }
    assert!(call!(cq, 16, fn(P, u64) -> HRESULT, f, 1).is_ok());
    assert!(call!(dq, 16, fn(P, u64) -> HRESULT, f, 2).is_ok());
    assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, 2, event).is_ok());
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "both queues came out (no deadlock)");
    reopen(da, dl);
    tb(dl, [0x10, 0], [3, 0], all);
    run(dq, dl, 3);
    let c1 = crate::layouts::counts();
    let e1 = debug_errors();
    println!("layouts across queues (a compute list expecting a layout only a direct one names): {} errors {:?}", e1 - errors_before, texts());
    assert_eq!((c1[4] - c0[4], c1[5] - c0[5], c1[6] - c0[6]), (2, 1, 0), "both subresources moved in one move list on gfx's direct queue: {c0:?} -> {c1:?}");

    // (b)
    reopen(da, dl);
    tb(dl, [0, 8], [0, 2], 0); // subresource 0 only: target
    run(dq, dl, 4);
    let a: ID3D12CommandAllocator = unsafe { dev12.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let l: ID3D12GraphicsCommandList7 = unsafe { dev12.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None) }.unwrap();
    let q: ID3D12CommandQueue = unsafe { dev12.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
    let res = real_resource(t).unwrap();
    let moved = crate::own_move(&l, &res, None, D3D12_BARRIER_LAYOUT_COPY_SOURCE, 0);
    moved.back(&l);
    unsafe { l.Close() }.unwrap();
    unsafe { q.ExecuteCommandLists(&[Some(l.cast().unwrap())]) };
    let pf: ID3D12Fence = unsafe { dev12.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe { q.Signal(&pf, 1) }.unwrap();
    unsafe { pf.SetEventOnCompletion(1, event) }.unwrap();
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0);
    let c2 = crate::layouts::counts();
    reopen(da, dl);
    tb(dl, [8, 0], [2, 0], 0);
    run(dq, dl, 5);
    let e2 = debug_errors();
    println!("own moves (subresources in two layouts): {} errors {:?}", e2 - e1, texts());
    assert_eq!(c2[7] - c1[7], 2, "both subresources moved, each from its own layout");
    assert_eq!(texture_layout(t), Some(0), "back in the common layout");
    // (c) Error 1350's class: a texture made in a legacy state other than COMMON (slot 27), moved
    //     by the game's legacy transition (slot 26), then by its enhanced barrier (slot 146).
    let lt = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { MipLevels: 1, ..td }, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    reopen(da, dl);
    call!(dl, 26, fn(u32, *const [usize; 4]), 1, [transition(lt, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)].as_ptr());
    let w = |p: [u32; 2]| p[0] as u64 | (p[1] as u64) << 32;
    call!(dl, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w([8, 0]), w([2, 0]), lt as u64, all as u64, 0, 0, 0].as_ptr() as u64]);
    run(dq, dl, 6);
    let e3 = debug_errors();
    println!("legacy texture transitions with enhanced barriers (made in a legacy state): {} errors {:?}", e3 - e2, texts());
    assert_eq!(texture_layout(lt), Some(0), "the legacy move and the enhanced one in the model");
    assert_eq!(e3, errors_before, "no debug-layer errors: {:?}", texts());

    // (d) Run 5's 1334s on fix-up lists. A direct list is cut at a cell wait (its second part is
    //     behind a queue Wait the card has not reached); a compute list submitted after it on the
    //     processor runs first on the card and writes the cell. The layer checks the held part when
    //     the wait is met, after the compute list (probes 150-152), so the model's processor order
    //     is not the layer's: the held part gets no fix-up (the game's own barrier, right in the
    //     card's order, stands), and the texture's layout is not known until a list in order
    //     touches it.
    let t2 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { MipLevels: 1, ..td }, D3D12_RESOURCE_STATE_COMMON);
    let tb2 = |l: P, access: [u32; 2], layout: [u32; 2]| {
        call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w(access), w(layout), t2 as u64, all as u64, 0, 0, 0].as_ptr() as u64]);
    };
    let c4 = crate::layouts::counts();
    let cell2: &'static std::sync::atomic::AtomicU64 = Box::leak(Box::default());
    reopen(da, dl);
    reopen(ca, cl);
    call!(dl, 74, fn(usize, u32, u64, u32), cell2.as_ptr() as usize, 7, 1, 1);
    tb2(dl, [0x80, 8], [6, 2]); // shader resource -> target: right after the compute list
    tb2(dl, [8, 0], [2, 0]);
    tb2(cl, [0, 0x10], [0, 3]); // common -> unordered
    tb2(cl, [0x10, 0x80], [3, 6]); // -> shader resource, then the cell
    call!(cl, 72, fn(usize, u64, u32, u32), cell2.as_ptr() as usize, 1, 0x800, 0);
    for (q, l) in [(dq, dl), (cq, cl)] {
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    }
    assert!(call!(cq, 16, fn(P, u64) -> HRESULT, f, 7).is_ok());
    assert!(call!(dq, 16, fn(P, u64) -> HRESULT, f, 8).is_ok());
    assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, 8, event).is_ok());
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "both queues came out");
    let c5 = crate::layouts::counts();
    let real2 = crate::real_of(t2);
    assert!(crate::layouts::unsure(real2), "touched by two queues in an order the layer may take otherwise: not sure");
    // A list in order after both are done, from the layout the layer holds (common, the held
    // part's last), which the model's processor order has as shader resource: no fix-up; then sure
    // again, in the target layout.
    reopen(da, dl);
    tb2(dl, [0, 8], [0, 2]);
    run(dq, dl, 9);
    let e4 = debug_errors();
    println!("layouts behind a queue wait (a cut list held, a later compute list first on the card): {} errors {:?}", e4 - e3, texts());
    assert!(c5[9] > c4[9] && c5[8] > c4[8], "the held part counted and its fix-up not sent: {c4:?} -> {c5:?}");
    assert_eq!(crate::layouts::counts()[2], c4[2], "no fix-up sent: {c4:?}");
    assert_eq!((crate::layouts::submitted(real2), crate::layouts::unsure(real2)), (Some(2), false), "sure again after a list in order, in the target layout");
    assert_eq!(e4, errors_before, "no debug-layer errors: {:?}", texts());

    // (e) Two queues held behind cells the processor writes, both touching one texture; the cells
    //     opened in the other order than they were submitted in, so the layer takes the compute
    //     list first. A list in order after them, right in the layer's order, gets no fix-up from
    //     the model's processor-order layout.
    let t3 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { MipLevels: 1, ..td }, D3D12_RESOURCE_STATE_COMMON);
    let tb3 = |l: P, access: [u32; 2], layout: [u32; 2]| {
        call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w(access), w(layout), t3 as u64, all as u64, 0, 0, 0].as_ptr() as u64]);
    };
    // (sched keeps every cell's address for the run, as the game's stay put: not on this thread's stack.)
    let (ca3, cb3): (&'static std::sync::atomic::AtomicU64, &'static std::sync::atomic::AtomicU64) = (Box::leak(Box::default()), Box::leak(Box::default()));
    let c6 = crate::layouts::counts();
    reopen(da, dl);
    reopen(ca, cl);
    call!(dl, 74, fn(usize, u32, u64, u32), ca3.as_ptr() as usize, 7, 1, 1);
    tb3(dl, [0x10, 8], [3, 2]); // unordered -> target: right after the compute list
    call!(cl, 74, fn(usize, u32, u64, u32), cb3.as_ptr() as usize, 7, 1, 1);
    tb3(cl, [0, 0x10], [0, 3]); // common -> unordered
    for (q, l) in [(dq, dl), (cq, cl)] {
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    }
    let wait_for = |q: P, v: u64| {
        assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, v).is_ok());
        assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, v, event).is_ok());
        assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0, "the card reached {v}");
    };
    cb3.store(1, std::sync::atomic::Ordering::SeqCst);
    wait_for(cq, 10);
    ca3.store(1, std::sync::atomic::Ordering::SeqCst);
    wait_for(dq, 11);
    let real3 = crate::real_of(t3);
    assert!(crate::layouts::unsure(real3), "two held queues on one subresource: not sure");
    reopen(da, dl);
    tb3(dl, [8, 0], [2, 0]); // target -> common: the layer's order
    run(dq, dl, 12);
    let c7 = crate::layouts::counts();
    let e5 = debug_errors();
    println!("layouts behind two queue waits (opened in the other order): {} errors {:?}", e5 - e4, texts());
    assert_eq!(c7[2], c6[2], "no fix-up sent: {c6:?} -> {c7:?}");
    assert_eq!((crate::layouts::submitted(real3), crate::layouts::unsure(real3)), (Some(0), false), "sure again after a list in order");
    assert_eq!(e5, errors_before, "no debug-layer errors: {:?}", texts());

    // (f) Run 7's largest row (4,818: "Barrier layout(UNORDERED_ACCESS) ... expected
    //     (SHADER_RESOURCE) ... DIRECT ... 'layout fix-up list'"): a compute list cut at a cell
    //     wait moves a texture SR -> UAV behind it; a direct list submitted after it on the
    //     processor, with no processor wait between, reads it from SR (the layer's order: the
    //     direct list first). The model's processor order holds UAV there: no fix-up from it. Then
    //     a direct list in order after both, from UAV (the layer's), gets none from the model's SR.
    let t4 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { MipLevels: 1, ..td }, D3D12_RESOURCE_STATE_COMMON);
    let tb4 = |l: P, access: [u32; 2], layout: [u32; 2]| {
        call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w(access), w(layout), t4 as u64, all as u64, 0, 0, 0].as_ptr() as u64]);
    };
    reopen(da, dl);
    tb4(dl, [0, 0x80], [0, 6]); // common -> shader resource, in order
    run(dq, dl, 13);
    let c8 = crate::layouts::counts();
    let cell4: &'static std::sync::atomic::AtomicU64 = Box::leak(Box::default());
    reopen(da, dl);
    reopen(ca, cl);
    call!(cl, 74, fn(usize, u32, u64, u32), cell4.as_ptr() as usize, 7, 1, 1);
    tb4(cl, [0x80, 0x10], [6, 3]); // shader resource -> unordered, behind the wait
    tb4(dl, [0x80, 8], [6, 2]); // shader resource -> target -> shader resource
    tb4(dl, [8, 0x80], [2, 6]);
    for (q, l) in [(cq, cl), (dq, dl)] {
        assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
        call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    }
    wait_for(dq, 14);
    cell4.store(1, std::sync::atomic::Ordering::SeqCst);
    wait_for(cq, 15);
    let real4 = crate::real_of(t4);
    assert!(crate::layouts::unsure(real4), "a direct list in order while the compute list's touch behind a wait was pending: not sure");
    reopen(da, dl);
    tb4(dl, [0x10, 0], [3, 0]); // unordered -> common: the layer's order
    run(dq, dl, 16);
    let c9 = crate::layouts::counts();
    let e6 = debug_errors();
    println!("layouts: run 7's shape (a held compute part, a direct list after it on the processor): {} errors {:?}", e6 - e5, texts());
    assert_eq!(c9[2], c8[2], "no fix-up sent: {c8:?} -> {c9:?}");
    assert!(c9[8] >= c8[8] + 2, "both fix-ups the model's order asked for not sent: {c8:?} -> {c9:?}");
    assert_eq!((crate::layouts::submitted(real4), crate::layouts::unsure(real4)), (Some(0), false), "sure again after a list in order");
    assert_eq!(e6, errors_before, "no debug-layer errors: {:?}", texts());

    // (g) The 1334 class of the game's own (s-on 16, run 8 6, lanes1 2: "Barrier
    //     layout(SHADER_RESOURCE) ... expected (DIRECT_QUEUE_GENERIC_READ)", a depth texture's):
    //     a list moves a texture into DIRECT_QUEUE_GENERIC_READ, and a later list of the same queue,
    //     behind a cell wait the processor opens, moves it from SHADER_RESOURCE (the console checks
    //     neither). Only that queue touches the texture, so the layer checks the later list right
    //     after the earlier one whatever it waits for: its fix-up is sent.
    let t5 = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { MipLevels: 1, ..td }, D3D12_RESOURCE_STATE_COMMON);
    let tb5 = |l: P, access: [u32; 2], layout: [u32; 2]| {
        call!(l, 146, fn(u32, *const [u64; 2]), 1, &[1u64 | 1 << 32, [w([1, 1]), w(access), w(layout), t5 as u64, all as u64, 0, 0, 0].as_ptr() as u64]);
    };
    reopen(da, dl);
    tb5(dl, [0, 0x80], [0, 19]); // common -> direct-queue generic read
    run(dq, dl, 17);
    let c10 = crate::layouts::counts();
    let cell5: &'static std::sync::atomic::AtomicU64 = Box::leak(Box::default());
    reopen(da, dl);
    call!(dl, 74, fn(usize, u32, u64, u32), cell5.as_ptr() as usize, 7, 1, 1);
    tb5(dl, [0x80, 0], [6, 0]); // the game's "shader resource -> common", behind the wait
    assert!(call!(dl, 9, fn() -> HRESULT,).is_ok());
    call!(dq, 35, fn(u32, *const P, u64, u32), 1, [dl].as_ptr(), 0, 0);
    cell5.store(1, std::sync::atomic::Ordering::SeqCst);
    wait_for(dq, 18);
    let c11 = crate::layouts::counts();
    let e7 = debug_errors();
    println!("layouts: one queue's texture, a list behind a wait from another layout than its queue left (the game's own 1334 class): {} errors {:?}", e7 - e6, texts());
    assert_eq!((c11[2] - c10[2], c11[10] - c10[10]), (1, 1), "the fix-up sent though its queue waits: {c10:?} -> {c11:?}");
    assert_eq!(crate::layouts::submitted(crate::real_of(t5)), Some(0));
    assert_eq!(e7, errors_before, "no debug-layer errors: {:?}", texts());
}

// exe: X-411, X-413
/// Slot 67's description names its program by the code at +0x28 (+0x30 bytes), not by the record
/// id at +0x58, which in lanes1 named the next record (6 of 6 logged): the code's program is found.
#[test]
fn slot_67_finds_the_program_by_its_code() {
    let (a, b) = (vec![0xbfu8, 0xa0, 3, 0, 1, 2, 3, 4], vec![0xbfu8, 0xa0, 3, 0, 9, 9]);
    let codes: std::collections::HashMap<u64, String> = [(code_hash(&a), "a".to_string()), (code_hash(&b), "b".to_string())].into();
    let mut desc = [0u64; 12];
    desc[5] = a.as_ptr() as u64;
    desc[6] = a.len() as u64;
    desc[11] = 0x1234; // a record id naming another program: not read
    assert_eq!(desc_layout(desc.as_ptr() as *const u8, &codes).as_deref(), Some("a"));
    desc[5] = b.as_ptr() as u64;
    desc[6] = b.len() as u64;
    assert_eq!(desc_layout(desc.as_ptr() as *const u8, &codes).as_deref(), Some("b"));
    desc[6] = 3;
    assert_eq!(desc_layout(desc.as_ptr() as *const u8, &codes), None, "a code that matches no program");
}

/// CARD (`VICTORY_CARD=1`, the orchestrator's alone; lane I2): the largest shader-visible view heap
/// the card's driver makes, against what it says (OPTIONS19's MaxViewDescriptorHeapSize; the
/// 3080 said 1,000,000 in run7). Each size is tried on the first hardware adapter and printed.
#[test]
#[ignore]
fn card_view_heap_sizes() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumAdapters1(0).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d).unwrap();
        let dev = d.unwrap();
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        let said = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &mut o as *mut _ as *mut _, std::mem::size_of_val(&o) as u32).is_ok();
        println!("OPTIONS19 {}: MaxViewDescriptorHeapSize {}", if said { "answered" } else { "not supported" }, o.MaxViewDescriptorHeapSize);
        for n in [1_000_000u32, 1 << 20, 1_310_720, 1_500_000, 1 << 21] {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
            let r = dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc);
            println!("shader-visible view heap of {n} slots: {}", match &r { Ok(_) => "made".to_string(), Err(e) => format!("refused {e}") });
        }
    }
}

// exe: X-420, X-421
/// A draw whose pipeline is still being made waits for it, however long, and goes: the console's
/// pipeline is usable when its call returns, so no draw is skipped. The wait is counted and its
/// size kept (40 ms here, twenty times the old 2 ms limit after which draws were skipped).
#[test]
fn a_draw_waits_for_its_pipeline_however_long_and_is_never_skipped() {
    let list = wrap_raw(Kind::List, std::ptr::null_mut()) as *mut c_void;
    let p = later_pipeline();
    pre_pipeline(p).set_game_key(0x1234);
    let at = p as usize;
    later::park(at, Box::new(move || {
        std::thread::sleep(std::time::Duration::from_millis(40));
        pre_pipeline(at as *mut c_void).pending.store(false, Release);
    }));
    pre_list(list).pipeline.store(p, Relaxed);
    let (w0, ms0) = (WAITED.get(), WAIT_MS.get());
    assert!(ready(list), "the draw goes once its pipeline is made");
    assert!(!pre_pipeline(p).pending.load(Acquire));
    assert_eq!(WAITED.get(), w0 + 1);
    assert!(WAIT_MS.get() >= ms0 + 30, "the wait's size is kept: {} ms", WAIT_MS.get() - ms0);
    assert!(WAIT_MAX.get() >= 30);
    assert!(ready(list), "made: no wait");
    assert_eq!(WAITED.get(), w0 + 1);
}

/// Row C2 (round 3g): what a device answers for buffer loads that run past a view's end, through
/// table views (root views have no bounds). The buffer's word i holds 0x100 + i. Views: 0 raw of
/// 12 bytes; 1 structured, stride 12, one element; 2 typed R32_UINT, three elements. The words
/// written, in order: raw Load4(0), raw Load4(4), raw Load2(8), raw Load(12), structured Load(0)
/// (3 words), structured Load(1) (3 words), typed Load(2), typed Load(3).
fn bounds_probe(dev: &ID3D12Device) -> Vec<u32> {
    unsafe {
        let buf = |ty: D3D12_HEAP_TYPE, len: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, state, None, &mut r).unwrap();
            r.unwrap()
        };
        // The data lives in an upload buffer (readable by shaders in GENERIC_READ).
        let data = buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        data.Map(0, None, Some(&mut p)).unwrap();
        for i in 0..64 {
            *(p as *mut u32).add(i) = 0x100 + i as u32;
        }
        let out = buf(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let rb = buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 3, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap();
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + i * inc };
        let view = |format, n: u32, stride: u32, flags| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: stride, Flags: flags } },
        };
        dev.CreateShaderResourceView(&data, Some(&view(DXGI_FORMAT_R32_TYPELESS, 3, 0, D3D12_BUFFER_SRV_FLAG_RAW)), at(0));
        dev.CreateShaderResourceView(&data, Some(&view(DXGI_FORMAT_UNKNOWN, 1, 12, D3D12_BUFFER_SRV_FLAG_NONE)), at(1));
        dev.CreateShaderResourceView(&data, Some(&view(DXGI_FORMAT_R32_UINT, 3, 0, D3D12_BUFFER_SRV_FLAG_NONE)), at(2));
        let ps = [D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 0, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL }];
        let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: ps.as_ptr(), Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, ..Default::default() } } };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&rs, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
        const CS: &str = r#"RWByteAddressBuffer o : register(u0);
            [numthreads(1, 1, 1)] void main() {
                ByteAddressBuffer r = ResourceDescriptorHeap[0];
                StructuredBuffer<uint3> s = ResourceDescriptorHeap[1];
                Buffer<uint> t = ResourceDescriptorHeap[2];
                o.Store4(0, r.Load4(0)); o.Store4(16, r.Load4(4)); o.Store2(32, r.Load2(8)); o.Store(40, r.Load(12));
                o.Store3(44, s.Load(0)); o.Store3(56, s.Load(1)); o.Store(68, t.Load(2)); o.Store(72, t.Load(3)); }"#;
        let cs = shader::dxc::Dxc::new().expect("dxc").compile(CS, "cs_6_6", &[]).unwrap();
        let cd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() }, ..Default::default() };
        let pipe: ID3D12PipelineState = dev.CreateComputePipelineState(&cd).unwrap();
        let _ = std::mem::ManuallyDrop::into_inner(cd.pRootSignature);
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        let tr = |r: &ID3D12Resource, b: D3D12_RESOURCE_STATES, af: D3D12_RESOURCE_STATES| {
            let w = [0usize, r.as_raw() as usize, 0xffff_ffff | (b.0 as u32 as usize) << 32, af.0 as u32 as usize];
            l.ResourceBarrier(std::slice::from_raw_parts(w.as_ptr() as *const D3D12_RESOURCE_BARRIER, 1));
        };
        tr(&out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        l.SetDescriptorHeaps(&[Some(heap.clone())]);
        l.SetComputeRootSignature(&root);
        l.SetPipelineState(&pipe);
        l.SetComputeRootUnorderedAccessView(0, out.GetGPUVirtualAddress());
        l.Dispatch(1, 1, 1);
        tr(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        l.CopyBufferRegion(&rb, 0, &out, 0, 256);
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&f, 1).unwrap();
        while f.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
        let mut r = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut r)).unwrap();
        std::slice::from_raw_parts(r as *const u32, 19).to_vec()
    }
}

/// How a device answers loads across a view's end (`bounds_probe`), in words: the in-bounds
/// dwords kept and the rest 0 ("per dword"), the whole load 0, or something else.
fn bounds_answer(w: &[u32]) -> String {
    let raw = match (&w[0..4], &w[4..8], &w[8..10]) {
        ([0x100, 0x101, 0x102, 0], [0x101, 0x102, 0, 0], [0x102, 0]) => "per dword (in-bounds dwords kept, the rest 0)",
        ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0]) => "the whole load 0",
        _ => "other",
    };
    format!(
        "raw Load4/Load2 across the end: {raw}; raw Load wholly past: {:#x}; structured element 0 {:x?}, element 1 (one past) {:x?}; typed element 2 {:#x}, element 3 (one past) {:#x}",
        w[10], &w[11..14], &w[14..17], w[17], w[18]
    )
}

/// Row C2 on WARP (the probe itself checked: in-bounds loads exact, wholly-out loads 0; WARP's
/// answer for loads across the end printed, not asserted: WARP is not the card).
#[test]
fn loads_across_a_views_end_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d).unwrap();
        d.unwrap()
    };
    let w = bounds_probe(&dev);
    println!("WARP: {}", bounds_answer(&w));
    println!("WARP words: {w:x?}");
    assert_eq!((w[10], &w[11..14], w[17]), (0, &[0x100, 0x101, 0x102][..], 0x102), "wholly out reads 0; in-bounds reads are exact: {w:x?}");
    assert_eq!((&w[14..17], w[18]), (&[0, 0, 0][..], 0), "an element wholly past reads 0: {w:x?}");
}

/// CARD (`VICTORY_CARD=1`, the orchestrator's alone): `bounds_probe` on the first hardware adapter
/// (the 3080). Prints whether its driver keeps the in-bounds dwords of a load across a view's end
/// (the console's raw range check is per dword, OOB_SELECT 3) or zeroes the whole load.
#[test]
#[ignore]
fn card_loads_across_a_views_end() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumAdapters1(0).unwrap();
        let name = String::from_utf16_lossy(&a.GetDesc1().unwrap().Description).trim_end_matches('\0').to_string();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d).unwrap();
        let w = bounds_probe(&d.unwrap());
        println!("CARD {name}: {}", bounds_answer(&w));
        println!("CARD words: {w:x?}");
    }
}

/// Run 21: a render target made at an address does not take stream's texture of its shape there
/// (stream makes its textures with no flags): its view would be null, and a clear on it removes
/// the device. Without the flag asked, or with it held, the texture is the game's.
#[test]
fn a_target_does_not_take_a_streamed_texture_of_its_shape() {
    let t = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 1024, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let d = D3D12_RESOURCE_DESC1 { Dimension: t.Dimension, Width: 1024, Height: 1024, DepthOrArraySize: 1, MipLevels: 1, Format: t.Format, SampleDesc: t.SampleDesc, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default() };
    assert!(!adopts(&t, &d), "a target over a texture made without the flag");
    assert!(!adopts(&t, &D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..d }), "nor a shader-written one");
    assert!(adopts(&t, &D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_NONE, ..d }), "a streamed texture's own description");
    assert!(adopts(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..t }, &d), "a texture that has the flag");
    assert!(!adopts(&t, &D3D12_RESOURCE_DESC1 { Width: 512, Flags: D3D12_RESOURCE_FLAG_NONE, ..d }), "another shape");
}

/// Stream pools reserved shells under `canonical_cast_format` (`BC7_UNORM` for 16-byte BC2/3/5/6H/7,
/// `BC1_UNORM` for 8-byte BC1/BC4, `R8G8B8A8_UNORM` for 32-bit color) with `pCastableFormats`.
/// `adopts` must accept same-class non-depth formats so `dev_create_at` does not overwrite stream's
/// texture home with a blank committed `IN_PLACE_TEXTURES` resource, while still rejecting
/// cross-class formats, depth formats, and target/UAV creations.
#[test]
fn adopts_accepts_canonical_cast_streamed_shell_and_rejects_mismatches() {
    let shell_bc7 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 10,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let make_d = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 512,
        DepthOrArraySize: 1,
        MipLevels: 10,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    assert!(adopts(&shell_bc7, &make_d(DXGI_FORMAT_BC3_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE)));
    assert!(adopts(&shell_bc7, &make_d(DXGI_FORMAT_BC7_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE)));
    assert!(adopts(&shell_bc7, &make_d(DXGI_FORMAT_BC5_UNORM, D3D12_RESOURCE_FLAG_NONE)));
    assert!(!adopts(&shell_bc7, &make_d(DXGI_FORMAT_BC1_UNORM, D3D12_RESOURCE_FLAG_NONE)), "8B BC must not adopt 16B BC shell");
    assert!(!adopts(&shell_bc7, &make_d(DXGI_FORMAT_BC3_UNORM_SRGB, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)), "target must not adopt streamed shell");

    let shell_bc1 = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_BC1_UNORM, ..shell_bc7 };
    assert!(adopts(&shell_bc1, &make_d(DXGI_FORMAT_BC1_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE)));
    assert!(adopts(&shell_bc1, &make_d(DXGI_FORMAT_BC4_UNORM, D3D12_RESOURCE_FLAG_NONE)));
    assert!(!adopts(&shell_bc1, &make_d(DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_FLAG_NONE)));

    let shell_rgba = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..shell_bc7 };
    assert!(adopts(&shell_rgba, &make_d(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE)));
    assert!(!adopts(&shell_rgba, &make_d(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_NONE)), "depth format must not adopt color shell");
    assert!(!adopts(&shell_rgba, &make_d(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)), "depth-stencil resource must not adopt color shell");
}

/// Run 21b: gfx released nothing (32,500 held, 0 let go; 20,643 card marks, 0 passed): every
/// list made or reset held every release until its submission, and the game keeps about 600
/// lists made and idle. The class: a list that has recorded nothing since it was made or reset
/// references nothing on the card. The list table's every slot from `RECORDING_FROM` (all but
/// IUnknown, the object slots, GetDevice, GetType, Close and Reset) goes through the thunk that
/// makes its list a holder; each thunk's entry is the slot's own.
#[test]
fn every_recording_slot_of_the_list_table_makes_its_list_a_holder() {
    let t = unsafe { std::slice::from_raw_parts(table(Kind::List), SLOTS) };
    let common = victory_list_record as *const () as usize;
    for (s, &e) in t.iter().enumerate() {
        // A thunk: `mov r11, info` (49 bb, 8 bytes), `jmp [rip]` (ff 25 0), the common entry.
        let code = unsafe { std::slice::from_raw_parts(e as *const u8, 24) };
        let thunk = code[..2] == [0x49, 0xbb] && code[10..16] == [0xff, 0x25, 0, 0, 0, 0] && u64::from_le_bytes(code[16..].try_into().unwrap()) as usize == common;
        if s < RECORDING_FROM || NOT_RECORDING.contains(&s) {
            assert!(!thunk, "list slot {s} (not a recording call) has no thunk");
            assert_eq!(under_record(s), 0);
            continue;
        }
        assert!(thunk, "list slot {s} goes through the recording thunk");
        let info = u64::from_le_bytes(code[2..10].try_into().unwrap()) as *const usize;
        assert_eq!(unsafe { *info }, under_record(s), "list slot {s}: the thunk's entry is the slot's own");
        assert_ne!(under_record(s), 0);
    }
}

/// Run 21b's release rows on WARP: with 600 lists made and idle a release is let go and a card
/// mark passes at once; one list that recorded a use holds both until its submission has run,
/// and what is released between its runs until it has run again (r3i);
/// a reset through slot 139 (the thunk first, then the reset) leaves the list holding nothing.
#[test]
fn a_release_waits_only_for_lists_that_recorded() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    // Each list its own allocator (one recording list an allocator), made as the game's setup
    // makes them (slot 73, then the list's cache controls 132 and 131, and Close), left idle; a
    // third of them reset (slot 10) and left idle open, a third left open from creation.
    let (allocs, lists): (Vec<P>, Vec<P>) = (0..600)
        .map(|i| {
            let (mut a, mut l): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
            assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut a).is_ok());
            assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());
            if i % 3 != 2 {
                call!(l, 132, fn(u32, u32, u64, u64), 0x700000, 0, 0, 0xffff_ffff_ff00);
                call!(l, 131, fn(u32, u32, u64, u64), 0xc3c0, 0x8002_0000, 0, 0xffff_ffff_ff00);
                assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
            }
            if i % 3 == 1 {
                assert!(call!(l, 10, fn(P, P) -> HRESULT, a, std::ptr::null_mut()).is_ok());
            }
            (a, l)
        })
        .unzip();
    let mine = |l: &usize| lists.contains(&(*l as P));
    let holders = || OPEN_LISTS.lock().unwrap().iter().filter(|l| mine(l)).count();
    assert_eq!(holders(), 0, "600 lists made and idle hold nothing");
    let mut r: Option<ID3D12Resource> = None;
    unsafe { device().unwrap().CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() }, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
    let r = r.unwrap();
    let refs = |r: &ID3D12Resource| unsafe {
        let v = Interface::vtable(r);
        (v.base__.base__.base__.base__.AddRef)(r.as_raw());
        (v.base__.base__.base__.base__.Release)(r.as_raw())
    };
    let before = refs(&r);
    release_after_recorded(vec![r.clone()]);
    flush_dropper();
    assert_eq!(refs(&r), before, "let go at once: no list has recorded");
    assert!(card_mark().passed(), "a card mark passes at once");
    assert!(lists.iter().all(|&l| pre_list(l).held.lock().unwrap().is_empty()), "nothing pushed into an idle list");

    // One list records a use: a UAV barrier on a buffer of the game's (slot 26).
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 4096, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() }, D3D12_RESOURCE_STATE_COMMON);
    let l = lists[7];
    call!(l, 26, fn(u32, *const [usize; 4]), 1, [[2usize, buf as usize, 0, 0]].as_ptr());
    assert_eq!(holders(), 1, "the list that recorded holds");
    release_after_recorded(vec![r.clone()]);
    let mark = card_mark();
    assert_eq!(refs(&r), before + 1, "held by the list that recorded");
    assert!(!mark.passed());
    assert!(lists.iter().filter(|&&x| x != l).all(|&x| pre_list(x).held.lock().unwrap().is_empty()), "the idle lists still hold nothing");

    // Its submission, run to the end; the next drain lets both go.
    assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &l, 0, 0);
    assert_eq!(holders(), 0, "a list submitted once holds nothing (its holds are the queue's)");
    assert!(pre_list(l).held.lock().unwrap().is_empty(), "what it held went with the run");
    let q = pre_queue(queue);
    let ran = || {
        while unsafe { q.fence.get().unwrap().GetCompletedValue() } < q.signalled.load(Acquire) {
            std::thread::yield_now();
        }
        drain();
    };
    ran();
    // Pure callbacks (CardMark) pass synchronously inline during drain() before the dropper runs.
    assert!(mark.passed(), "the mark passed inline once the list ran");
    flush_dropper();
    assert_eq!(refs(&r), before, "let go once the list ran");

    // r3i (gate6q): the game runs a closed list again without a reset. Known only at its second
    // submission; from there it holds until its reset, what it held going with each run.
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &l, 0, 0);
    assert_eq!(holders(), 1, "a list run again holds on (until its reset)");
    ran();
    release_after_recorded(vec![r.clone()]);
    let mark = card_mark();
    assert_eq!(refs(&r), before + 1, "held for the list's next run");
    assert!(!mark.passed());
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &l, 0, 0);
    ran();
    assert!(mark.passed(), "the mark passed inline once the list ran again");
    flush_dropper();
    assert_eq!(refs(&r), before, "let go once the list ran again");

    // Slot 139 (a reset with console flags 0) goes through the thunk, then resets: not holding.
    assert!(call!(allocs[7], 8, fn() -> HRESULT,).is_ok());
    // Held across the reset only by the queue, if its last run is still on the card.
    release_after_recorded(vec![r.clone()]);
    assert!(call!(l, 139, fn(P, P, u32) -> HRESULT, allocs[7], std::ptr::null_mut(), 0).is_ok());
    assert_eq!(holders(), 0, "a reset list holds nothing until it records");
    flush_dropper();
    assert_eq!(refs(&r), before, "a release held for the next run is let go at the reset (its runs done)");
    release_after_recorded(vec![r.clone()]);
    flush_dropper();
    assert_eq!(refs(&r), before, "and the next release is let go at once");
    // A list submitted once of another kind (lists[8]: recorded, submitted, never run again or
    // reset, as the game's pool leaves them): it holds nothing after its run.
    let once = lists[8];
    call!(once, 20, fn(u32), 4);
    assert!(call!(once, 9, fn() -> HRESULT,).is_ok());
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &once, 0, 0);
    ran();
    release_after_recorded(vec![r.clone()]);
    flush_dropper();
    assert_eq!(refs(&r), before, "a list submitted once and left unreset holds nothing");
    call!(l, 20, fn(u32), 4);
    assert_eq!(holders(), 1, "its first recorded call makes it a holder");
    // What `rt` records on a list goes past the list table's slots: taking the real list for it
    // makes the list a holder (lists[10]: reset and idle), so a buffer a build names stays until
    // the list ran.
    let built = lists[10];
    assert!(pre_list(built).held.lock().unwrap().is_empty());
    assert!(real_list4(built).is_some());
    assert_eq!(holders(), 2, "a list rt records on holds as from a recorded call");
    release_after_recorded(vec![r.clone()]);
    assert_eq!(pre_list(built).held.lock().unwrap().len(), 1, "it holds the release until its submission");
    // A list released while holding leaves the holders (release_later must never reach it).
    for &x in &lists {
        assert_eq!(call!(x, 2, fn() -> u32,), 0);
    }
    assert_eq!(OPEN_LISTS.lock().unwrap().iter().filter(|o| mine(o)).count(), 0, "released lists left the holders");
    call!(buf, 2, fn() -> u32,);
    for &a in &allocs {
        call!(a, 2, fn() -> u32,);
    }
}

/// r3k, `VICTORY_SLOT_TRUTH` (views/truth.rs) on WARP. Views at an address over two homes, and an
/// API copy, check clean; then a raw 32-byte copy the game makes behind gfx's back and a free-list
/// link written over a record are found by the serial leg, the copied record's other memory by the
/// home leg, a home replaced after its view by the home leg, and a host slot written again before
/// the list's submission by the later leg. With the switch off the game's records are untouched.
#[test]
fn the_slot_truth_finds_a_game_slot_rewritten_behind_gfx() {
    use views::truth;
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (_, ring, _) = view_table(dev);
    let at = |k: usize| ring + 32 * (26_000 + k);
    let buf = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let (a, b, c) = (0x5600_0000_0000usize, 0x5600_0010_0000usize, committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ));
    for (va, r) in [(a, committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ)), (b, committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ))] {
        mem::set_home(va, 1 << 16, &real_resource(r).unwrap(), 0);
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);
    let view_at = |va: usize, h: usize| {
        let d = SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 64, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
        }, va as u64, 0x40, 0, 0);
        call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &D3D12_RESOURCE_DESC { Width: 256, ..buf }, &d, h);
    };
    let record = |h: usize| unsafe { std::ptr::read_unaligned(h as *const [u32; 8]) };
    // Off: the game's record is not touched.
    let before = record(at(0));
    view_at(a + 0x100, at(0));
    assert_eq!(record(at(0)), before, "with the switch off gfx writes nothing into the game's record");
    truth::TEST_ON.with(|t| t.set(true));
    view_at(a + 0x100, at(1));
    view_at(a + 0x200, at(2));
    view_at(b + 0x100, at(3));
    call!(dev, 24, fn(u32, usize, usize, u32), 1, at(4), at(1), 0);
    assert!(truth::is_tag(&record(at(1))), "a view made through the API leaves its tag");
    assert_eq!(record(at(4)), record(at(1)), "an API copy carries the record");
    let check = |entries: &[u32]| {
        let views: String = entries.iter().map(|e| format!("view\t1\t{e}\tsrv\traw\t0\t0\n")).collect();
        let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views}")).unwrap();
        let (rs, l) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
        let mut st = engine::ListState::default();
        st.table(1, at(0) as u64);
        let n = || [truth::CHECKED.get(), truth::SERIAL_OFF.get(), truth::HOME_OFF.get(), truth::TABLE_OFF.get()];
        let n0 = n();
        engine::before_draw(&mut st, &rs, &l);
        let n1 = n();
        [n1[0] - n0[0], n1[1] - n0[1], n1[2] - n0[2], n1[3] - n0[3]]
    };
    assert_eq!(check(&[1, 2, 3, 4]), [4, 0, 0, 0], "views at an address and an API copy: the records and the host slots agree");
    // Behind gfx's back: the game copies record 3 over record 2 with a plain 32-byte copy (no
    // patched site), and a free-list link lands over record 1.
    unsafe { std::ptr::copy_nonoverlapping(at(3) as *const u8, at(2) as *mut u8, 32) };
    unsafe { std::ptr::write_unaligned(at(1) as *mut [u64; 4], [0x1f40, 0, 0, 0]) };
    assert_eq!(check(&[1, 2]), [2, 2, 1, 0], "both found by their serial, the copied record's other memory by its home");
    // A home replaced after its view: the record still names the address, the host view is over
    // the old resource.
    mem::set_home(a, 1 << 16, &real_resource(c).unwrap(), 0);
    assert_eq!(check(&[3, 4]), [2, 0, 1, 0], "the home replaced under entry 4's view");
    // The game frees a slot: its free-list link over dword 0 only (X-548), the rest the old tag.
    view_at(b + 0x100, at(5));
    unsafe { std::ptr::write_unaligned(at(5) as *mut u32, 0x1f40) };
    assert!(!truth::is_tag(&record(at(5))), "a link over a tag unmakes it");
    assert_eq!(check(&[5]), [1, 1, 0, 0], "a freed slot read: its record is no longer the published view, no home judged from a link");
    // A host slot written again between the call and the submission.
    truth::reset(0);
    let seen = truth::LATER_OFF.get();
    check(&[3]);
    view_at(b + 0x100, at(3));
    truth::submitted(0);
    assert_eq!(truth::LATER_OFF.get(), seen + 1, "written again before the submission");
    // At the card: the latest call's entries (an indirect call's pass record keeps them), against
    // the host slot's generation when a stall report reads them.
    check(&[3]);
    let kept = truth::at_call(0);
    assert_eq!(kept.len(), 1, "the latest call's one watched entry");
    let off = truth::AT_CARD_OFF.get();
    truth::at_card("test", &kept);
    assert_eq!(truth::AT_CARD_OFF.get(), off, "unchanged since the call");
    view_at(b + 0x100, at(3));
    truth::at_card("test", &kept);
    assert_eq!(truth::AT_CARD_OFF.get(), off + 1, "written again after the call");
    // Not judged: the view at record 0 was made with the switch off (no tag, no serial).
    let untagged = truth::UNTAGGED.get();
    assert_eq!(check(&[0])[0], 1);
    assert_eq!(truth::UNTAGGED.get(), untagged + 1, "an entry made before the switch is counted as not judged");
    truth::TEST_ON.with(|t| t.set(false));
    engine::TEST_ENGINE.set(false);
}

/// (lane I1 r3m, X-730) The presented surfaces' block at every size of the game's own display
/// table: the game carves its surfaces out of one block of a fixed size planned for two at
/// 3840x2160, each as slot 25 answers it rounded to 64 KiB, and traps unless the block holds them
/// and is used within 2 MiB. Run 41 trapped at 2560x1440 with 34 MiB left; sized by the site, the
/// game's own slack (its 4K remainder) is kept at each size, and 4K is as the game has it.
#[test]
fn the_presented_surfaces_block_holds_the_output_at_each_size_of_the_games_table() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let info: unsafe extern "system" fn(*mut D3D12_RESOURCE_ALLOCATION_INFO, P, u32, u32, *const D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_ALLOCATION_INFO = unsafe { transmute(slot(dev, 25)) };
    let block: unsafe extern "system" fn(usize, usize, usize, usize) = unsafe { transmute(exports().iter().find(|e| e.dll == "site" && e.name == "gfx_output_block").unwrap().addr) };
    let (x, s) = (0x400_0000usize, 0x520_0000usize);
    let mut words = [0u32; 2];
    output::TEST_SIZE_AT.with(|t| t.set(words.as_mut_ptr() as usize));
    output::TEST_SURFACES.with(|t| t.set(Some((2, 28))));
    let mut remainders = Vec::new();
    for (w, h) in [(3840u32, 2160u32), (2560, 1440), (1920, 1080), (1664, 936), (1280, 720)] {
        words = [w, h];
        // The site: the game's choice of block (flags ZF set: Series X's), then its store.
        let mut scope = [0u64; 2];
        unsafe { block(scope.as_mut_ptr() as usize, x, s, 0x40) };
        let budget = scope[1];
        // The game's carve (its allocation hook): each surface as slot 25 answers, rounded to 64 KiB.
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w as u64, Height: h, DepthOrArraySize: 1, MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28), SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
        };
        let mut a = D3D12_RESOURCE_ALLOCATION_INFO::default();
        unsafe { info(&mut a, dev, 1, 1, &d) };
        let mut cursor = 0u64;
        for _ in 0..2 {
            cursor += (a.SizeInBytes + 0xffff) & !0xffff;
            assert!(cursor <= budget, "{w}x{h}: a surface past the block's end ({cursor} > {budget}): the game's hook traps");
        }
        let left = budget - cursor;
        assert!(left < 0x20_0000, "{w}x{h}: {left} bytes of the block unused: the game's check traps (run 41: 2560x1440, 0x2200000)");
        remainders.push(left);
        if (w, h) == (3840, 2160) {
            assert_eq!(budget, x as u64, "4K: the game's own block");
        }
        // Series S's block is the game's, whatever the size (that profile is not run).
        unsafe { block(scope.as_mut_ptr() as usize, x, s, 0) };
        assert_eq!(scope[1], s as u64);
    }
    assert!(remainders.iter().all(|&r| r == remainders[0]), "the game's own 4K slack at every size: {remainders:?}");
    // Without the addresses the block stays the game's (and the check would trap: named in the log).
    output::TEST_SURFACES.with(|t| t.set(None));
    words = [2560, 1440];
    let mut scope = [0u64; 2];
    unsafe { block(scope.as_mut_ptr() as usize, x, s, 0x40) };
    assert_eq!(scope[1], x as u64);
}

/// The game's hang handler's trap (site gfx_hang_trap): the export returns, counted; no write to 0.
#[test]
fn the_games_hang_trap_is_not_taken() {
    let trap: unsafe extern "system" fn() = unsafe { transmute(exports().iter().find(|e| e.dll == "site" && e.name == "gfx_hang_trap").unwrap().addr) };
    let before = HANG_TRAPS.get();
    unsafe { trap() };
    assert_eq!(HANG_TRAPS.get(), before + 1);
}

/// CARD (`VICTORY_CARD=1`): what the card does with a compute program that writes, with atomic
/// adds and stores, into a buffer placed over PC memory opened as a heap (mem's slow form: the
/// write-only pool in PC memory, where the game's culling and particle jobs write), against the
/// same program writing into a buffer in card memory. Each dispatch (158 groups of 64 threads,
/// the size of the meshlet-culling job run n2 stopped in) must end within 10 s with the device
/// alive and every thread's add and store there. Prints each form's time and result.
#[test]
#[ignore]
fn card_compute_writes_into_opened_pc_memory() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    const CS: &str = "RWByteAddressBuffer u : register(u0);\n[numthreads(64, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) { uint was; u.InterlockedAdd(0, 1, was); u.Store(16 + 4 * id.x, id.x + 1); }";
    let cs = shader::dxc::Dxc::new().expect("dxc").compile(CS, "cs_6_0", &[]).unwrap();
    unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumAdapters1(0).unwrap();
        let name = String::from_utf16_lossy(&a.GetDesc1().unwrap().Description).trim_end_matches('\0').to_string();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut d).unwrap();
        let dev = d.unwrap();
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &al, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let p = D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
        let rd = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &p, ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let b = blob.unwrap();
        let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())).unwrap();
        let pso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&root), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() }, ..Default::default() })
            .unwrap();
        let (groups, len) = (158u32, 1usize << 20);
        let threads = groups * 64;
        let buf = |flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
        };
        // The PC-memory form: committed game memory opened as a heap, one buffer over it (mem's `buffer_over`).
        let at = VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u32;
        let heap: ID3D12Heap = dev.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(at as _).expect("PC memory opened as a heap");
        let mut pc: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&heap, 0, &buf(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COMMON, None, &mut pc).expect("a buffer over the opened heap");
        // The card-memory form.
        let mut card: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COMMON, None, &mut card).unwrap();
        let ev = CreateEventW(None, false, false, None).unwrap();
        let mut value = 0u64;
        let mut run = |what: &str, r: &ID3D12Resource| -> bool {
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetComputeRootUnorderedAccessView(0, r.GetGPUVirtualAddress());
            l.Dispatch(groups, 1, 1);
            l.Close().unwrap();
            let t = std::time::Instant::now();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            value += 1;
            q.Signal(&fence, value).unwrap();
            fence.SetEventOnCompletion(value, ev).unwrap();
            let ended = WaitForSingleObject(ev, 10_000).0 == 0;
            let removed = dev.GetDeviceRemovedReason();
            println!("CARD {name}: {what}: {} in {:.1} ms; device {}", if ended { "ended" } else { "NOT ENDED in 10 s" }, t.elapsed().as_secs_f64() * 1e3, if removed.is_ok() { "alive".to_string() } else { format!("REMOVED {removed:?}") });
            let ok = ended && removed.is_ok();
            if ok {
                al.Reset().unwrap();
                l.Reset(&al, None).unwrap();
            }
            ok
        };
        let pc_ok = run("a dispatch writing PC memory opened as a heap", pc.as_ref().unwrap());
        if pc_ok {
            let adds = *at;
            let stores = (0..threads as usize).filter(|&i| *at.add(4 + i) == i as u32 + 1).count();
            println!("CARD {name}: PC memory after it: {adds} atomic adds of {threads}, {stores} stores of {threads} there");
            assert_eq!((adds, stores as u32), (threads, threads), "every thread's add and store reached the PC memory");
        }
        let card_ok = pc_ok && run("the same dispatch writing card memory", card.as_ref().unwrap());
        assert!(pc_ok, "the dispatch into opened PC memory ended with the device alive");
        assert!(card_ok, "the dispatch into card memory ended with the device alive");
    }
}

/// Index and vertex buffer views (error 725's class): address 0 with no bytes stays the empty
/// view; address 0 with bytes, and an address with no home, are the sink, never larger than it.
#[test]
fn input_buffers_at_address_zero_are_the_sink() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    // The process's device (the one `device()` gives: the sink is made on it).
    std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::the_device().map(|_| ()).unwrap()).unwrap().join().unwrap();
    let sink = crate::sink_va();
    assert_ne!(sink, 0, "the sink buffer is made");
    assert_eq!(crate::card_range(0, 0), (0, 0));
    assert_eq!(crate::card_range(0, 4096), (sink, 4096));
    assert_eq!(crate::card_range(0, 1 << 30), (sink, crate::SINK), "never larger than the sink");
}

/// `VICTORY_DRIVER_FAULTS`: a fault list's lines give one program hash each (the prebuild loop's
/// file has the stage and the reason after it); anything that is no 32-digit hash is no entry.
#[test]
fn a_fault_list_names_program_hashes() {
    let list = programs::faults_from("0123456789abcdef0123456789ABCDEF\tCS\tcrash: at the driver\n\n# a note\nshort\n00000000000000000000000000000001\n");
    assert_eq!(list.len(), 2);
    assert!(list.contains("0123456789abcdef0123456789abcdef"), "lower case, as a description names it");
    assert!(list.contains("00000000000000000000000000000001"));
}

/// A constant buffer view at an address colocated with a texture home must resolve the underlying
/// buffer home (via `home_covering`/`buffer_home`) instead of handing the texture to `viewcache::srv`
/// and producing a null view (`viewcache::MISFITS`).
#[test]
fn cbv_over_texture_home_resolves_underlying_buffer() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::the_device().unwrap()).unwrap().join().unwrap();
    let buf = {
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1 << 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let tex = {
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let a = 0x7ff3_0000_0000usize;
    mem::set_outer_home(a, 1 << 16, &buf, 0);
    mem::set_home(a, 1 << 14, &tex, 0);
    // `home_for` returns the colocated texture, whereas `home_covering`/`buffer_home` resolves the buffer.
    assert!(!mem::home_for(a as u64, mem::Access::Read).unwrap().is_buffer());
    let h = mem::home_covering(a as u64, 0x70, mem::Access::Read).or_else(|| mem::buffer_home(a as u64, mem::Access::Read)).unwrap();
    assert!(h.is_buffer() && h.resource == buf && h.offset == 0);
    mem::clear_home(a, 1 << 14);
    mem::clear_outer_home(a);
}

/// Fix 2A: single-mip BC7 probe cube-arrays (e.g. 32x32x156 BC7_UNORM) are rewritten to
/// `TEXTURE2DARRAY` in both `viewcache::srv` and `view_dim`, while RGBA8 and multi-mip BC7 stay
/// `TEXTURECUBEARRAY`.
#[test]
fn single_mip_bc7_cube_array_reads_as_2d_array() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::the_device().unwrap()).unwrap().join().unwrap();
    let d_bc7 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 32,
        Height: 32,
        DepthOrArraySize: 156,
        MipLevels: 1,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d_bc7, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
    let probe = r.unwrap();
    let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
    let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let v = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_BC7_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MostDetailedMip: 0, MipLevels: 1, First2DArrayFace: 0, NumCubes: 26, ResourceMinLODClamp: 0.0 },
        },
    };
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    let was = errors();
    let n = viewcache::FACES.get();
    viewcache::srv(&dev, probe.as_raw(), Some(&v), at);
    assert_eq!(viewcache::FACES.get(), n + 1, "single-mip BC7 cube-array must be rewritten to 2D-array");
    assert_eq!(view_dim(Some(d_bc7), Some(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0)), D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32);
    let d_multi = D3D12_RESOURCE_DESC { MipLevels: 4, ..d_bc7 };
    assert_eq!(view_dim(Some(d_multi), Some(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0)), D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0 as u32);
    if debug_layer_on() {
        assert_eq!(errors(), was, "no debug-layer error from rewritten BC7 probe array view");
    }
}

/// Fix 2B: `title_first` clamps element-aligned typed/structured views whose length runs past
/// `left` instead of returning `None` and forcing a `RAW` downgrade; unaligned offsets still return
/// `None`.
#[test]
fn title_first_clamps_aligned_typed_views_instead_of_forcing_raw() {
    // 8-byte typed element (e.g. R16G16B16A16_SNORM) aligned at +0x10, 40 bytes left (5 elements), asks 16.
    assert_eq!(title_first(0x10, 40, 8, 16, false), Some((2, 5)));
    // Exact fit: unchanged.
    assert_eq!(title_first(0x10, 128, 8, 16, false), Some((2, 16)));
    // Unaligned start: rejected (must stay None).
    assert_eq!(title_first(0x14, 128, 8, 16, false), None);
    // Fewer than 1 element left when n > 0: rejected so we never make a 0-element typed view.
    assert_eq!(title_first(0x10, 4, 8, 16, false), None);
    // Zero-length view on aligned offset stays valid.
    assert_eq!(title_first(0x10, 0, 8, 0, false), Some((2, 0)));
}

/// Fix 2C: depth-twin barrier rewrite recognizes the console's queue-specific UAV layouts (20, 26)
/// alongside generic UAV (3) and render-target (2).
#[test]
fn depth_twin_handles_queue_specific_uav_layouts() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev: ID3D12Device10 = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::the_device().unwrap()).unwrap().join().unwrap().cast().unwrap();
    let d = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 32,
        Height: 32,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let t = twin::make(&dev, &d).expect("twin made for R32 depth");
    let mut e = [0u64; 8];
    let (mut b, mut a) = (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32);
    assert_eq!(twin::rewrite(&mut e, &t, &mut b, &mut a), Some(twin::Op::Enter));
    let (mut b, mut a) = (D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32);
    assert_eq!(twin::rewrite(&mut e, &t, &mut b, &mut a), Some(twin::Op::Leave));
    let (mut b, mut a) = (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32);
    assert_eq!(twin::rewrite(&mut e, &t, &mut b, &mut a), None, "non-planar twin rewrites the barrier in place");
    assert_ne!(e[3], 0, "resource pointer rewritten to the twin");
    assert_eq!((b, a), (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32));
}

/// End-to-end WARP test for O3b / O3c graphics plumbing:
/// 1. Buffer created in PC memory (`is_split == true`) with live SRV, UAV, and CBV descriptors
///    recorded in the view table (including a descriptor copy carrying O3 tracking).
/// 2. `o3::promote_pool_card` uploads initial PC bytes onto a new `DEFAULT` card heap buffer,
///    swaps the wrapped `ID3D12Resource` (`is_split` true -> false), updates `mem`'s home, and
///    remakes all live SRV / UAV / CBV descriptors.
/// 3. Live GPU `CopyBufferRegion` through the swapped wrapped `Obj` writes a new pattern onto the
///    card buffer (leaving the underlying PC pages untouched while promoted).
/// 4. `o3::demote_to_pc` waits for submitted queues, reads back the GPU-written bytes from the
///    card buffer via the private `COPY` queue, restores them into PC memory, clears the card
///    home, swaps `Obj` back to `is_split == true`, and remakes all live descriptors.
/// 5. Shared-area aliasing invalidation: placing a texture and a buffer on the same shared tier-2
///    heap span and issuing an enhanced buffer barrier (`ty == 2`) evicts the overlapping texture
///    (`SHARED_AREA_REACQUIRED` increments and `layouts::first_discard` resets to `true`).
/// 6. Zero D3D12 debug-layer errors across the entire sequence.
#[test]
fn o3_promotion_demotion_views_and_shared_aliasing_on_warp() {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();

    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (table, _, _) = view_table(dev);

    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    let mut alloc: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc).is_ok());
    let mut list: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc, std::ptr::null_mut(), &NO_IID, &mut list).is_ok());
    assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, D3D12_FENCE_FLAGS, *const GUID, *mut P) -> HRESULT, 0, D3D12_FENCE_FLAG_NONE, &NO_IID, &mut fence).is_ok());

    let run_list = |fval: u64| {
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
        call!(queue, 35, fn(u32, *const P, u64, u32), 1, &list, 0, 0);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, fval).is_ok());
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, fval, ev).is_ok());
        unsafe {
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }
        assert!(call!(alloc, 8, fn() -> HRESULT,).is_ok());
    };

    // 1. Allocate 64 KiB of real PC memory backed by an opened D3D12 heap (like `write-only pool`).
    let len = 64 * 1024usize;
    let pc_ptr = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
    assert!(!pc_ptr.is_null());
    let pc_va = pc_ptr as usize;
    let init_words = unsafe { std::slice::from_raw_parts_mut(pc_ptr as *mut u32, len / 4) };
    for (i, w) in init_words.iter_mut().enumerate() {
        *w = 0x1111_0000u32 ^ (i as u32);
    }

    let pc_heap: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(pc_ptr as _) }.unwrap();
    let pc_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut pc_buf_opt: Option<ID3D12Resource> = None;
    unsafe { dev12.CreatePlacedResource(&pc_heap, 0, &pc_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut pc_buf_opt) }.unwrap();
    let pc_buf = pc_buf_opt.unwrap();
    mem::set_outer_home(pc_va, len, &pc_buf, 0);

    o3::test_set_force_track(true);

    // Create the wrapped title buffer through slot 133 (`dev_create_at`).
    let buf_d1 = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut obj: P = std::ptr::null_mut();
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, pc_va as u64, &buf_d1, -1, std::ptr::null(), &NO_IID, &mut obj).is_ok());
    assert!(is_split(obj), "pool buffer starts split on its PC memory home");
    let orig_real = real_of(obj);
    assert_eq!(orig_real, pc_buf.as_raw());

    // Record live SRV (with non-zero FirstElement!), UAV, CBV, and a copied descriptor slot.
    let slot_srv = table + 1000 * 32;
    let slot_srv_copy = table + 1001 * 32;
    let slot_uav = table + 1002 * 32;
    let slot_cbv = table + 1003 * 32;
    let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 4, NumElements: 16, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    };
    let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 16, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
        },
    };
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), obj, &raw_srv, slot_srv);
    call!(dev, 24, fn(u32, usize, usize, u32), 1, slot_srv_copy, slot_srv, 0);
    call!(dev, 19, fn(P, P, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, usize), obj, std::ptr::null_mut(), &raw_uav, slot_uav);
    call!(dev, 17, fn(*const (u64, u32), usize), &(pc_va as u64, 256u32), slot_cbv);

    // 2. Promote PC -> DEFAULT card heap via `o3::promote_pool_card`.
    let remade0 = o3::test_views_remade_count();
    let swapped0 = o3::test_objs_swapped_count();
    o3::test_promote_pool_card(pc_va, len, true).expect("promote_pool_card succeeded");

    assert!(!is_split(obj), "promoted buffer wrapper is no longer split");
    let card_real = real_of(obj);
    assert_ne!(card_real, orig_real, "wrapper now points at the new DEFAULT card resource");
    assert_eq!(o3::test_objs_swapped_count(), swapped0 + 1);
    assert!(o3::test_views_remade_count() >= remade0 + 4, "all 4 live views (SRV, copied SRV, UAV, CBV) were remade");
    let h_card = mem::registered_home(pc_va as u64).expect("card home registered");
    assert_eq!(h_card.resource.as_raw(), card_real);
    assert_eq!(h_card.pc, 0, "registered home is card-only");

    // 3. Verify uploaded bytes on the card buffer, then overwrite the card buffer with a new GPU
    //    pattern via `list_copy_buffer_region` through the swapped wrapped `Obj`!
    let stage_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..pc_desc };
    let up_obj = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &stage_desc, D3D12_RESOURCE_STATE_GENERIC_READ);
    let rb_obj = committed(dev, D3D12_HEAP_TYPE_READBACK, &stage_desc, D3D12_RESOURCE_STATE_COPY_DEST);
    {
        let mut p: P = std::ptr::null_mut();
        assert!(call!(up_obj, 8, fn(u32, *const D3D12_RANGE, *mut P) -> HRESULT, 0, &D3D12_RANGE { Begin: 0, End: 0 }, &mut p).is_ok());
        let ws = unsafe { std::slice::from_raw_parts_mut(p as *mut u32, len / 4) };
        for (i, w) in ws.iter_mut().enumerate() {
            *w = 0xCAFE_0000u32 ^ (i as u32);
        }
        call!(up_obj, 9, fn(u32, *const D3D12_RANGE), 0, std::ptr::null());
    }
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    // First copy initial uploaded card contents to rb_obj to prove upload preserved PC bytes.
    call!(list, 15, fn(P, u64, P, u64, u64), rb_obj, 0, obj, 0, len as u64);
    run_list(1);
    {
        let mut p: P = std::ptr::null_mut();
        assert!(call!(rb_obj, 8, fn(u32, *const D3D12_RANGE, *mut P) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
        let ws = unsafe { std::slice::from_raw_parts(p as *const u32, len / 4) };
        assert_eq!(ws[0], 0x1111_0000, "initial PC byte 0 uploaded to card");
        assert_eq!(ws[len / 4 - 1], 0x1111_0000 ^ ((len / 4 - 1) as u32), "initial PC last word uploaded to card");
        call!(rb_obj, 9, fn(u32, *const D3D12_RANGE), 0, &D3D12_RANGE { Begin: 0, End: 0 });
    }
    // Now overwrite card buffer with GPU pattern 0xCAFE_xxxx while PC memory still holds 0x1111_xxxx.
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    call!(list, 15, fn(P, u64, P, u64, u64), obj, 0, up_obj, 0, len as u64);
    run_list(2);
    assert_eq!(unsafe { *(pc_ptr as *const u32) }, 0x1111_0000, "PC pages still untouched while GPU wrote card buffer");

    // 4. Demote back to PC via `o3::demote_to_pc`: GPU-written bytes MUST appear in PC memory,
    //    `Obj` must swap back to `is_split == true` on `pc_buf`, and views must be remade again!
    let remade1 = o3::test_views_remade_count();
    let swapped1 = o3::test_objs_swapped_count();
    o3::test_demote_to_pc(pc_va, len, &|bytes| {
        assert_eq!(bytes.len(), len);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), pc_ptr, len) };
    })
    .expect("demote_to_pc succeeded");

    assert!(is_split(obj), "demoted wrapper swapped back to split PC home");
    assert_eq!(real_of(obj), pc_buf.as_raw(), "demoted wrapper real_of points back to PC home");
    assert_eq!(o3::test_objs_swapped_count(), swapped1 + 1);
    assert!(o3::test_views_remade_count() >= remade1 + 4, "all 4 live views remade on demotion");
    let pc_after = unsafe { std::slice::from_raw_parts(pc_ptr as *const u32, len / 4) };
    assert_eq!(pc_after[0], 0xCAFE_0000, "GPU-written word 0 restored into PC memory");
    assert_eq!(pc_after[len / 4 - 1], 0xCAFE_0000 ^ ((len / 4 - 1) as u32), "GPU-written last word restored into PC memory");

    // Verify a subsequent CPU write into PC memory is immediately visible through `obj` on GPU!
    unsafe { *(pc_ptr as *mut u32) = 0xDEAD_BEEF };
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    call!(list, 15, fn(P, u64, P, u64, u64), rb_obj, 0, obj, 0, 256);
    run_list(3);
    {
        let mut p: P = std::ptr::null_mut();
        assert!(call!(rb_obj, 8, fn(u32, *const D3D12_RANGE, *mut P) -> HRESULT, 0, std::ptr::null(), &mut p).is_ok());
        assert_eq!(unsafe { *(p as *const u32) }, 0xDEAD_BEEF, "CPU write after demotion is visible to GPU through swapped Obj");
        call!(rb_obj, 9, fn(u32, *const D3D12_RANGE), 0, &D3D12_RANGE { Begin: 0, End: 0 });
    }

    // 5. Shared-area aliasing invalidation: an enhanced buffer barrier on a shared-heap buffer
    //    evicts an overlapping shared-heap texture so its next UNDEFINED activation gets DISCARD.
    let fake_heap = 0x03B0_0000usize;
    let fake_tex = 0x03B1_0000usize;
    let fake_buf = 0x03B2_0000usize;
    shared_area_add(fake_tex, fake_heap, 0, 64 * 1024);
    shared_area_add(fake_buf, fake_heap, 0, 64 * 1024);
    let sub_all = [u32::MAX as u64, 0, 0];
    note_shared_area_barrier(fake_tex);
    assert!(layouts::first_discard(fake_tex as *mut c_void, sub_all), "first activation of texture needs DISCARD");
    assert!(!layouts::first_discard(fake_tex as *mut c_void, sub_all), "second activation without eviction keeps bytes");
    let reacq_before = SHARED_AREA_REACQUIRED.get();
    note_shared_area_barrier(fake_buf);
    assert_eq!(SHARED_AREA_REACQUIRED.get(), reacq_before + 1, "overlapping buffer barrier evicted shared-area texture");
    assert!(layouts::first_discard(fake_tex as *mut c_void, sub_all), "evicted texture gets DISCARD on next UNDEFINED activation");
    shared_area_remove(fake_tex);
    shared_area_remove(fake_buf);

    o3::test_set_force_track(false);
    call!(obj, 2, fn() -> u32,);
    call!(up_obj, 2, fn() -> u32,);
    call!(rb_obj, 2, fn() -> u32,);
    call!(list, 2, fn() -> u32,);
    call!(alloc, 2, fn() -> u32,);
    call!(fence, 2, fn() -> u32,);
    call!(queue, 2, fn() -> u32,);
    mem::clear_outer_home(pc_va);
    drop(pc_buf);
    drop(pc_heap);
    unsafe { let _ = VirtualFree(pc_ptr as _, 0, MEM_RELEASE); }

    assert_eq!(debug_errors(), errors_before, "O3 promotion/demotion/view-remake WARP roundtrip produced D3D12 debug errors");
}

/// D1/D2/D4/D5 self-check on WARP:
/// 1. Drives 1,000,000 real `copy_record` copies on WARP and verifies that the 1-in-64 sampled
///    `copy_record` total agrees within 10% of the ground-truth full elapsed time.
/// 2. Verifies D2 copy endpoint matrix counts all 1,000,000 copies and `side_keys_snapshot` has
///    no handles outside registered heaps.
/// 3. Verifies D5 same-identity copy detection accurately distinguishes fresh vs repeated copies.
/// 4. Verifies D4 viewcache tracks hits, new misses, eviction lifetime buckets (`2-8`), and
///    re-misses via the 2^22-bit evicted-key hash filter.
#[test]
fn descdiag_d1_sampling_d2_shape_d4_viewcache_and_d5_noop_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let _diag = descdiag::test_hooks::force_enable();
    let errors_before = debug_errors();
    use_warp();

    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let (table, _, _) = view_table(dev);

    // Create two distinct raw SRVs on two real WARP buffers in the view table.
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buf_a = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let buf_b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 16, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    };
    let slot_src = table + 1200 * 32;
    let slot_dst = table + 1201 * 32;
    let slot_alt = table + 1202 * 32;
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_a, &srv_desc, slot_src);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_b, &srv_desc, slot_alt);

    // 1. Drive 1,000,000 `copy_record` copies: first copy slot_src -> slot_dst (different id),
    //    then 999,999 repeated copies slot_src -> slot_dst (same id).
    const N: u64 = 1_000_000;
    let (calls0, ns0) = descdiag::test_hooks::part_totals(descdiag::Part::CopyWhole);
    let mat0 = descdiag::test_hooks::copy_matrix_totals();
    let (d5_tot0, d5_same0, d5_tbl0, _, _) = descdiag::test_hooks::d5_totals();

    let t0 = host::frames::qpc();
    for _ in 0..N {
        unsafe { views::copy_record(slot_src, 0, slot_dst, 0) };
    }
    let full_ns = host::frames::qpc().saturating_sub(t0) as f64 * host::frames::ns_per_tick();

    let (calls1, ns1) = descdiag::test_hooks::part_totals(descdiag::Part::CopyWhole);
    let mat1 = descdiag::test_hooks::copy_matrix_totals();
    let (d5_tot1, d5_same1, d5_tbl1, _, _) = descdiag::test_hooks::d5_totals();

    let d_calls = calls1 - calls0;
    let sampled_ns = ns1 - ns0;
    assert_eq!(d_calls, N, "every copy_record call counted");
    let rel_err = (sampled_ns - full_ns).abs() / full_ns.max(1.0);
    eprintln!(
        "D1 WARP 1M self-check: full={:.2} ms, sampled(1/64)={:.2} ms, rel_err={:.2}%",
        full_ns / 1e6,
        sampled_ns / 1e6,
        rel_err * 100.0
    );
    assert!(
        rel_err <= 0.10,
        "1-in-64 sampled total ({:.2} ms) diverged >10% from full timing ({:.2} ms), rel_err={:.2}%",
        sampled_ns / 1e6,
        full_ns / 1e6,
        rel_err * 100.0
    );

    // 2. D2 copy matrix totals match N.
    let mut mat_sum = 0u64;
    for r in 0..3 {
        for c in 0..3 {
            mat_sum += mat1[r][c] - mat0[r][c];
        }
    }
    assert_eq!(mat_sum, N, "D2 3x3 copy matrix accounts for every copy");

    // 3. D5 copy identity: first copy overwrote empty slot_dst, next N-1 copies matched slot_src's identity.
    assert_eq!(d5_tot1 - d5_tot0, N);
    assert_eq!(d5_same1 - d5_same0, N - 1, "repeated identical copies detected");
    assert_eq!(d5_tbl1 - d5_tbl0, N - 1, "table-destination redundant copies detected");

    // Verify changing source to slot_alt breaks identity match (1 fresh copy, then 1 same copy).
    let (_, s_before, _, _, _) = descdiag::test_hooks::d5_totals();
    unsafe { views::copy_record(slot_alt, 0, slot_dst, 0) };
    let (_, s_mid, _, _, _) = descdiag::test_hooks::d5_totals();
    assert_eq!(s_mid, s_before, "different view identity must NOT count as redundant");
    unsafe { views::copy_record(slot_alt, 0, slot_dst, 0) };
    let (_, s_after, _, _, _) = descdiag::test_hooks::d5_totals();
    assert_eq!(s_after, s_mid + 1, "second identical copy of alt view counts as redundant");

    // 4. D4 viewcache: miss_new -> 2 hits -> evict after 128 frame_done ticks -> re-miss counts as came_back!
    // Disable buffer bypass for this sub-check since `BypassMode::On` bypasses all buffer views.
    let prev_vc_bypass = viewcache::test_set_bypass_mode(viewcache::BypassMode::Off);
    let buf_vc = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let slot_vc = table + 1203 * 32;
    let (h0, mn0, mb0, _, e20, _, _) = descdiag::test_hooks::vc_totals();
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_vc, &srv_desc, slot_vc);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_vc, &srv_desc, slot_vc);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_vc, &srv_desc, slot_vc);
    let (h1, mn1, mb1, _, _, _, _) = descdiag::test_hooks::vc_totals();
    assert_eq!(mn1 - mn0, 1, "first create is a new miss");
    assert_eq!(mb1 - mb0, 0, "not evicted yet");
    assert_eq!(h1 - h0, 2, "two subsequent creates hit the view cache (total uses = 3)");

    // Advance 128 presents so the entry ages past 64 presents and is evicted at a multiple-of-64 sweep.
    for _ in 0..128 {
        viewcache::frame_done();
    }
    let (_, _, _, _, e21, _, _) = descdiag::test_hooks::vc_totals();
    assert!(e21 > e20, "3-use entry evicted into the 2-8 bucket");

    // Re-creating the exact same view now hits the 2^22-bit evicted-key filter -> came_back!
    let (_, _, mb_pre, _, _, _, _) = descdiag::test_hooks::vc_totals();
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf_vc, &srv_desc, slot_vc);
    let (_, _, mb_post, _, _, _, _) = descdiag::test_hooks::vc_totals();
    assert_eq!(mb_post - mb_pre, 1, "re-creating evicted view detected as came_back");
    viewcache::test_set_bypass_mode(prev_vc_bypass);

    call!(buf_vc, 2, fn() -> u32,);
    call!(buf_b, 2, fn() -> u32,);
    call!(buf_a, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "descdiag WARP self-check produced D3D12 debug errors");
}

/// D3 burn accuracy check: unbiased QPC fractional-carry spin averages within 20% of target ns.
#[test]
fn descdiag_d3_spin_burn_matches_target_duration() {
    let n = 50_000u64;
    let target_ns = 500u64; // 50,000 * 500 ns = 25.0 ms
    let t0 = host::frames::qpc();
    for _ in 0..n {
        descdiag::spin_burn_ns(target_ns);
    }
    let elapsed_ms = host::frames::qpc().saturating_sub(t0) as f64 * host::frames::ms_per_tick();
    let expected_ms = (n * target_ns) as f64 / 1e6;
    eprintln!("D3 burn check: target={expected_ms:.2} ms, actual={elapsed_ms:.2} ms");
    assert!(
        elapsed_ms >= expected_ms * 0.85 && elapsed_ms <= expected_ms * 1.35,
        "spin_burn_ns({target_ns}) x {n}: expected ~{expected_ms:.2} ms, got {elapsed_ms:.2} ms"
    );
}

/// I3: per-present single-shard viewcache sweep evicts expired entries (>64 presents old) across
/// 16 incremental presents instead of stalling every 64th present, while keeping fresh entries
/// (`age <= 64`) intact with zero D3D12 debug errors.
#[test]
fn viewcache_i3_single_shard_per_present_sweep_on_warp() {
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let real_dev = crate::device().expect("WARP device");

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let real_buf = crate::real_of(buf);
    let heap: ID3D12DescriptorHeap = unsafe {
        real_dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 64,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let base_h = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let incr = unsafe { real_dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;

    // Insert 64 distinct raw SRVs over the SAME buffer (varying only FirstElement): `shard_of`
    // must hash the buffer offset so entries spread evenly across the 64 shards instead of piling
    // onto one shard mutex/sweep.
    let before_entries = viewcache::test_total_entries();
    for i in 0..64u64 {
        let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: i * 4,
                    NumElements: 4,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        viewcache::srv(&real_dev, real_buf, Some(&d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + (i as usize) * incr });
    }
    assert!(viewcache::test_total_entries() >= before_entries + 64, "64 distinct views inserted");
    let occupied = viewcache::test_occupied_shards();
    assert!(occupied >= 24, "same-resource buffer SRVs must spread across shards (only {occupied}/64 occupied)");

    // Advance 64 presents: every entry has age <= 64, so all 64 must still be retained.
    for _ in 0..64 {
        viewcache::frame_done();
    }
    let at_64 = viewcache::test_total_entries();
    assert!(at_64 >= 64, "entries with age <= 64 must stay cached (got {at_64})");

    // Refresh entry 0 so it stays fresh, then advance 64 presents (one full round-robin across
    // all 64 shards): the 63 stale entries (>64 presents old) must be swept incrementally while
    // entry 0 remains cached!
    let fresh = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    };
    viewcache::srv(&real_dev, real_buf, Some(&fresh), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h });

    let mut drops_per_present = 0usize;
    let mut prev = viewcache::test_total_entries();
    for _ in 0..64 {
        viewcache::frame_done();
        let cur = viewcache::test_total_entries();
        if cur < prev {
            drops_per_present += 1;
        }
        prev = cur;
    }
    assert!(drops_per_present >= 20, "evictions must spread across many presents (saw drops on {drops_per_present}/64 presents)");
    assert!(prev <= at_64 - 63, "all 63 stale entries evicted after 64 incremental shard sweeps (at_64={at_64}, now={prev})");
    assert!(prev >= 1, "refreshed entry 0 must survive the sweep");

    call!(buf, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "I3 sweep WARP test produced D3D12 debug errors");
}

/// I2 (`VICTORY_VIEW_CACHE_BYPASS`): verifies the fixed D4 class rule (`should_bypass_class`)
/// and exercises `Off`, `Shadow`, and `On` modes end-to-end on WARP with zero D3D12 debug errors.
#[test]
fn viewcache_i2_bypass_off_shadow_and_on_on_warp() {
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let real_dev = crate::device().expect("WARP device");

    // 1. Verify fixed D4 bypass rule:
    assert!(viewcache::should_bypass_class(false, mem::BYPASS_CLASS_GH_TABLES));
    assert!(viewcache::should_bypass_class(false, mem::BYPASS_CLASS_GH_WC));
    assert!(viewcache::should_bypass_class(false, mem::BYPASS_CLASS_STREAM_WIN));
    assert!(!viewcache::should_bypass_class(false, mem::BYPASS_CLASS_NONE));
    assert!(viewcache::should_bypass_class(true, mem::BYPASS_CLASS_GH_TABLES));
    assert!(!viewcache::should_bypass_class(true, mem::BYPASS_CLASS_GH_WC), "cbv|write-combined is 98.8% hit: must stay cached");
    assert!(viewcache::should_bypass_class(true, mem::BYPASS_CLASS_STREAM_WIN));
    assert!(!viewcache::should_bypass_class(true, mem::BYPASS_CLASS_NONE));

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let real_buf = crate::real_of(buf);
    let heap: ID3D12DescriptorHeap = unsafe {
        real_dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let base_h = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let incr = unsafe { real_dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let mk_desc = |first: u64| {
        let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: 4,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
        d
    };

    let prev_mode = viewcache::test_set_bypass_mode(viewcache::BypassMode::Off);

    // 2. Off mode: bypass=true still inserts into cache.
    let (h0, m0, b0, s0) = viewcache::test_counters();
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(100), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h }, true);
    let (h1, m1, b1, s1) = viewcache::test_counters();
    assert_eq!((h1 - h0, m1 - m0, b1 - b0, s1 - s0), (0, 1, 0, 0), "Off mode caches normally");

    // 3. Shadow mode: bypass=true writes both scratch slot and cache, increments BYPASS_SHADOW.
    viewcache::test_set_bypass_mode(viewcache::BypassMode::Shadow);
    let (h0, m0, b0, s0) = viewcache::test_counters();
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(104), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + incr }, true);
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(104), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 2 * incr }, true);
    let (h1, m1, b1, s1) = viewcache::test_counters();
    assert_eq!((h1 - h0, m1 - m0, b1 - b0, s1 - s0), (1, 1, 0, 2), "Shadow mode counts both bypass forms while answering from cache");

    // 4. On mode: bypass=true writes straight to dest with zero cache inserts/hits; bypass=false still caches.
    viewcache::test_set_bypass_mode(viewcache::BypassMode::On);
    let entries_before = viewcache::test_total_entries();
    let (h0, m0, b0, s0) = viewcache::test_counters();
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(108), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 3 * incr }, true);
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(108), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 4 * incr }, true);
    let (h1, m1, b1, s1) = viewcache::test_counters();
    assert_eq!((h1 - h0, m1 - m0, b1 - b0, s1 - s0), (0, 0, 2, 0), "On mode bypasses cache directly");
    assert_eq!(viewcache::test_total_entries(), entries_before, "bypassed views add zero cache entries");

    // Non-bypassed view still uses the cache normally in On mode.
    let (h0, m0, b0, _) = viewcache::test_counters();
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(112), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 5 * incr }, false);
    viewcache::test_srv_with_bypass(&real_dev, real_buf, &mk_desc(112), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 6 * incr }, false);
    let (h1, m1, b1, _) = viewcache::test_counters();
    assert_eq!((h1 - h0, m1 - m0, b1 - b0), (1, 1, 0), "non-bypassed views remain cached");

    // Copy the bypassed descriptor to another slot to confirm Direct3D wrote a valid descriptor at dest.
    unsafe {
        real_dev.CopyDescriptorsSimple(
            1,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 7 * incr },
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 3 * incr },
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }

    viewcache::test_set_bypass_mode(prev_mode);
    call!(buf, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "I2 bypass WARP test produced D3D12 debug errors");
}

/// Verifies `viewcache::raw_buf_srv` and `raw_buf_uav` produce valid descriptors on WARP without
/// `GetDesc()`, honor I2 `BypassMode` for `raw_twin` views, and match `srv`/`uav` byte-for-byte.
#[test]
fn raw_buf_twin_fast_path_matches_standard_and_honors_bypass_on_warp() {
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let real_dev = crate::device().expect("WARP device");

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let real_buf = crate::real_of(buf);
    let heap: ID3D12DescriptorHeap = unsafe {
        real_dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 6,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let base_h = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
    let incr = unsafe { real_dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;

    let prev_mode = viewcache::test_set_bypass_mode(viewcache::BypassMode::Off);
    let h0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h };
    let h1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + incr };
    let h2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 2 * incr };
    let h3 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 3 * incr };

    // SRV fast path shares the exact cache key with standard `viewcache::srv` and produces a valid descriptor.
    viewcache::srv(&real_dev, real_buf, Some(&raw_srv(16, 8)), h0);
    let (hits0, made0, _, _) = viewcache::test_counters();
    viewcache::raw_buf_srv(&real_dev, real_buf, 16, 8, h1, 0);
    let (hits1, made1, _, _) = viewcache::test_counters();
    assert_eq!((hits1 - hits0, made1 - made0), (1, 0), "raw_buf_srv must share cache key with standard raw SRV");

    // UAV fast path shares the exact cache key with standard `viewcache::uav` and produces a valid descriptor.
    viewcache::uav(&real_dev, real_buf, std::ptr::null_mut(), Some(&raw_uav(20, 8)), h2);
    let (hits0, made0, _, _) = viewcache::test_counters();
    viewcache::raw_buf_uav(&real_dev, real_buf, 20, 8, h3, 0);
    let (hits1, made1, _, _) = viewcache::test_counters();
    assert_eq!((hits1 - hits0, made1 - made0), (1, 0), "raw_buf_uav must share cache key with standard raw UAV");

    // Confirm D3D12 accepts both fast-path descriptors as valid copy sources.
    unsafe {
        real_dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 4 * incr }, h1, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        real_dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_h + 5 * incr }, h3, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    // Exercise `VICTORY_DESC_TWIN_COPY` mode switch round-trip.
    let prev_tc = views::test_set_twin_copy_mode(views::TwinCopyMode::Shadow);
    assert_eq!(views::test_set_twin_copy_mode(views::TwinCopyMode::On), views::TwinCopyMode::Shadow);
    assert_eq!(views::test_set_twin_copy_mode(prev_tc), views::TwinCopyMode::On);

    viewcache::test_set_bypass_mode(prev_mode);
    call!(buf, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "raw_buf twin WARP test produced D3D12 debug errors");
}

/// End-to-end WARP test for `VICTORY_DESC_TWIN_COPY` (`Off`, `Shadow`, `On`) on `persistent -> ring`
/// `copy_descriptor` calls, including seqlock updates on persistent slot mutation and release.
#[test]
fn twin_copy_persistent_to_ring_off_shadow_and_on_on_warp() {
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());

    let (base, ring, _) = view_table(dev);
    let p_slot = base + 32 * 512; // persistent slot
    let r_slot = |k: usize| ring + 32 * (28_000 + k);

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);

    // Create a typed (non-raw) buffer SRV at `p_slot` so it gets a raw twin.
    let make_typed = |h: usize, first: u64, count: u32| {
        let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf, &d, h);
    };
    make_typed(p_slot, 0, 16);

    let prev_st = views::test_set_shared_twin_mode(views::SharedTwinMode::Off);
    let prev_tc = views::test_set_twin_copy_mode(views::TwinCopyMode::Off);
    let prev_vc = viewcache::test_set_bypass_mode(viewcache::BypassMode::Off);

    // 1. Off mode: persistent -> ring uses materialize_twin, TWIN_COPIED does not increment.
    let (c0, _, m0, _) = views::test_twin_copy_counters();
    unsafe { views::copy_descriptor(r_slot(0), p_slot) };
    let (c1, _, m1, _) = views::test_twin_copy_counters();
    assert_eq!(c1 - c0, 0, "Off mode must not copy persistent twin directly");
    assert_eq!(m1 - m0, 0);

    // 2. Shadow mode: validates source mirror twin ownership, TwinData identity, and D3D12 copy legality.
    views::test_set_twin_copy_mode(views::TwinCopyMode::Shadow);
    make_typed(p_slot, 0, 16);
    let (c0, chk0, m0, _) = views::test_twin_copy_counters();
    unsafe { views::copy_descriptor(r_slot(1), p_slot) };
    let (c1, chk1, m1, _) = views::test_twin_copy_counters();
    assert_eq!(c1 - c0, 0, "Shadow mode keeps standard path");
    assert_eq!(chk1 - chk0, 1, "Shadow mode must validate the persistent -> ring twin");
    assert_eq!(m1 - m0, 0, "Shadow mode must observe zero mismatches on persistent -> ring twin");

    // 3. On mode: copies persistent mirror twin directly without touching viewcache.
    views::test_set_twin_copy_mode(views::TwinCopyMode::On);
    let (c0, _, _, _) = views::test_twin_copy_counters();
    let (vh0, vm0, _, _) = viewcache::test_counters();
    unsafe { views::copy_descriptor(r_slot(2), p_slot) };
    let (c1, _, _, _) = views::test_twin_copy_counters();
    let (vh1, vm1, _, _) = viewcache::test_counters();
    assert_eq!(c1 - c0, 1, "On mode must copy persistent twin directly");
    assert_eq!((vh1 - vh0, vm1 - vm0), (0, 0), "direct persistent twin copy must not touch viewcache");

    // 4. Update persistent slot to a different typed range: seqlock advances and Shadow + On stay consistent.
    views::test_set_twin_copy_mode(views::TwinCopyMode::Shadow);
    make_typed(p_slot, 8, 24);
    let (_, chk0, m0, _) = views::test_twin_copy_counters();
    unsafe { views::copy_descriptor(r_slot(3), p_slot) };
    let (_, chk1, m1, _) = views::test_twin_copy_counters();
    assert_eq!(chk1 - chk0, 1, "Shadow mode must validate after persistent slot update");
    assert_eq!(m1 - m0, 0, "Shadow mode must match after persistent slot update");

    views::test_set_twin_copy_mode(views::TwinCopyMode::On);
    let (c0, _, _, _) = views::test_twin_copy_counters();
    unsafe { views::copy_descriptor(r_slot(4), p_slot) };
    let (c1, _, _, _) = views::test_twin_copy_counters();
    assert_eq!(c1 - c0, 1, "On mode must copy updated persistent twin directly");

    // 5. Overwrite persistent slot with a raw buffer SRV (needs no twin): twin slot released cleanly.
    let raw_d = raw_srv(0, 64);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf, &raw_d, p_slot);
    let (c0, _, _, _) = views::test_twin_copy_counters();
    unsafe { views::copy_descriptor(r_slot(5), p_slot) };
    let (c1, _, _, _) = views::test_twin_copy_counters();
    assert_eq!(c1 - c0, 0, "persistent slot without twin must not trigger direct twin copy");

    viewcache::test_set_bypass_mode(prev_vc);
    views::test_set_twin_copy_mode(prev_tc);
    views::test_set_shared_twin_mode(prev_st);
    call!(buf, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "twin_copy WARP test produced D3D12 debug errors");
}

/// End-to-end WARP test for `VICTORY_SHARED_TWIN` (`On` and `Shadow`): verifies that repeated
/// `cpu_heap -> ring` and `persistent -> ring` copies of the same typed buffer view share ONE
/// immutable shader-visible host slot (`SLOT_TABLE[TWIN + ds]`), overwriting a persistent source
/// leaves earlier ring copies pointing to the old immutable slot, and `Shadow` mode reports 0 mismatches.
#[test]
fn shared_immutable_twin_deduplicates_copies_across_cpu_heap_and_persistent_on_warp() {
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());

    let (base, ring, _) = view_table(dev);
    let p_slot = base + 32 * 600;
    let r_slot = |k: usize| ring + 32 * (30_000 + k);
    let r_idx = |k: usize| (r_slot(k) - base) / 32;

    // Create an ordinary CPU-only heap to test `cpu_heap -> ring` sharing as well.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 16,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    let mut cpu_heap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const D3D12_DESCRIPTOR_HEAP_DESC, *const GUID, *mut P) -> HRESULT, &heap_desc, &NO_IID, &mut cpu_heap).is_ok());
    let cpu_start = call!(cpu_heap, 9, fn() -> usize,);
    let c_slot = cpu_start + 32 * 2;

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 8192,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);

    let make_typed = |h: usize, first: u64, count: u32| {
        let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_RESOURCE_VIEW_DESC_MAPPING_FIX(),
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf, &d, h);
    };
    #[allow(non_snake_case)]
    fn D3D12_DEFAULT_SHADER_RESOURCE_VIEW_DESC_MAPPING_FIX() -> u32 {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    }

    let prev_st = views::test_set_shared_twin_mode(views::SharedTwinMode::On);

    // 1. Create identical typed SRV on both CPU heap and persistent slot.
    let (made0, hits0, _, _, _) = views::test_shared_twin_counters();
    make_typed(c_slot, 4, 32); // CPU heap: does not publish yet
    let (made1, hits1, _, _, _) = views::test_shared_twin_counters();
    assert_eq!((made1 - made0, hits1 - hits0), (0, 0), "CPU-only heap view creation must not materialize twin");

    // First cpu_heap -> ring copy materializes the shared immutable host slot ONCE.
    unsafe { views::copy_descriptor(r_slot(0), c_slot) };
    let (made2, hits2, _, _, _) = views::test_shared_twin_counters();
    assert_eq!(made2 - made1, 1, "first publication materializes shared twin once");
    assert_eq!(hits2 - hits1, 0);
    let (_, th0) = engine::slot_entries(r_idx(0)).expect("slot table entries");

    // 2. Subsequent cpu_heap -> ring copies and persistent slot + persistent -> ring copies ALL reuse `th0`!
    for k in 1..=4 {
        unsafe { views::copy_descriptor(r_slot(k), c_slot) };
    }
    make_typed(p_slot, 4, 32);
    unsafe { views::copy_descriptor(r_slot(5), p_slot) };
    let (made3, hits3, _, _, _) = views::test_shared_twin_counters();
    assert_eq!(made3 - made2, 0, "reused TwinKey must create zero additional twins");
    assert_eq!(hits3 - hits2, 6, "4 cpu_heap->ring + 1 persistent publish + 1 persistent->ring all hit shared slot");
    for k in 1..=5 {
        let (_, thk) = engine::slot_entries(r_idx(k)).expect("slot table entries");
        assert_eq!(thk, th0, "ring slot {k} must alias exact shared twin slot {th0}");
    }
    assert!(views::twin_facts(r_slot(0)).is_some(), "twin_facts resolves via shared TwinSlot");

    // 3. Mutating persistent source to a different slice allocates a NEW shared slot `th_new` without clobbering `th0`.
    make_typed(p_slot, 16, 16);
    unsafe { views::copy_descriptor(r_slot(6), p_slot) };
    let (_, th_new) = engine::slot_entries(r_idx(6)).expect("slot table entries");
    let (_, th0_after) = engine::slot_entries(r_idx(0)).expect("slot table entries");
    assert_ne!(th_new, th0, "distinct TwinKey gets its own immutable host slot");
    assert_eq!(th0_after, th0, "prior ring slot keeps pointing at immutable old twin slot");

    // 4. Shadow mode validates zero mismatches.
    views::test_set_shared_twin_mode(views::SharedTwinMode::Shadow);
    let (_, _, chk0, mis0, _) = views::test_shared_twin_counters();
    unsafe { views::copy_descriptor(r_slot(7), c_slot) };
    let (_, _, chk1, mis1, _) = views::test_shared_twin_counters();
    assert_eq!(chk1 - chk0, 1);
    assert_eq!(mis1 - mis0, 0, "Shadow mode must observe zero mismatches");

    // 5. Overwriting ring slot with a raw buffer view restores TWIN = REMAP without invalidating `th0`.
    views::test_set_shared_twin_mode(views::SharedTwinMode::On);
    let raw_d = raw_srv(0, 64);
    call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), buf, &raw_d, r_slot(0));
    let (h0, tw0) = engine::slot_entries(r_idx(0)).expect("slot table entries");
    assert_eq!(tw0, h0, "raw view has no separate twin");

    views::test_set_shared_twin_mode(prev_st);
    call!(buf, 2, fn() -> u32,);
    call!(cpu_heap, 2, fn() -> u32,);
    assert_eq!(debug_errors(), errors_before, "shared_twin WARP test produced D3D12 debug errors");
}

/// Deterministic regression test for the compact `Pre` split, lazy `PipelineMade` allocation,
/// and `OBJECT_NAMES` cleanup on object release.
#[test]
fn pre_layout_is_compact_and_cleans_object_names_on_release() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    assert!(std::mem::size_of::<Pre>() <= 128, "Pre grew past 128 B: {}", std::mem::size_of::<Pre>());
    assert_eq!(std::mem::align_of::<Pre>(), 16, "Pre must be 16-byte aligned for COM wrapper layout");
    assert_eq!(std::mem::offset_of!(Pre, holder), 0, "Pre.holder must sit at offset 0 for victory_list_record");

    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());

    // Create a wrapped fence, name it via SetName (slot 6), and verify OBJECT_NAMES + gauge
    // clean up on final Release (slot 2).
    let mut fence: P = std::ptr::null_mut();
    let hr = call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut fence);
    assert!(hr.is_ok() && !fence.is_null());

    let real_fence = real_of(fence);
    let names_before = OBJECT_NAMES_LEN.load(Relaxed);
    let real_obj = unsafe { ID3D12Object::from_raw_borrowed(&real_fence) }.expect("wrapped fence real object");
    name_object(real_obj, "test-cleanup-fence");
    assert_eq!(OBJECT_NAMES_LEN.load(Relaxed), names_before + 1, "name_object must record entry in OBJECT_NAMES");
    assert_eq!(object_name(real_fence), "test-cleanup-fence");

    assert_eq!(call!(fence, 2, fn() -> u32,), 0, "final release of fence");
    assert_eq!(OBJECT_NAMES_LEN.load(Relaxed), names_before, "Release must remove entry from OBJECT_NAMES");
    assert_eq!(object_name(real_fence), format!("{real_fence:p}"), "released object's name must not leak in OBJECT_NAMES");

    // Verify a parked PipelinePre increments LIVE_PIPELINES without allocating PipelineMade.
    let (pipes0, made0) = (LIVE_PIPELINES.load(Relaxed), LIVE_PIPELINES_MADE.load(Relaxed));
    let parked = wrap_raw(Kind::Pipeline, std::ptr::null_mut()) as P;
    assert_eq!(LIVE_PIPELINES.load(Relaxed), pipes0 + 1);
    assert_eq!(LIVE_PIPELINES_MADE.load(Relaxed), made0, "parked pipeline must not allocate PipelineMade");
    assert_eq!(call!(parked, 2, fn() -> u32,), 0);
    assert_eq!(LIVE_PIPELINES.load(Relaxed), pipes0, "releasing parked pipeline decrements LIVE_PIPELINES");
    println!(
        "Pre layout sizes: Pre={} PipelinePre={} PipelineMade={} ResourcePre={} ListPre={} QueuePre={} RootSigPre={}",
        std::mem::size_of::<Pre>(),
        std::mem::size_of::<PipelinePre>(),
        std::mem::size_of::<PipelineMade>(),
        std::mem::size_of::<ResourcePre>(),
        std::mem::size_of::<ListPre>(),
        std::mem::size_of::<QueuePre>(),
        std::mem::size_of::<RootSigPre>(),
    );
}

#[test]
fn drain_releases_com_objects_off_thread_and_runs_card_marks_inline() {
    use_warp();
    let _g = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let r: ID3D12Fence = unsafe { device().unwrap().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let refs = |x: &ID3D12Fence| unsafe {
        let v = &*(x.as_raw() as *const *const ID3D12Fence_Vtbl).read();
        (v.base__.base__.base__.base__.AddRef)(x.as_raw());
        (v.base__.base__.base__.base__.Release)(x.as_raw())
    };
    let caller = std::thread::current().id();

    // Pure callback (`objs.is_empty()`) runs inline on the calling thread.
    let inline_tid = Arc::new(Mutex::new(None));
    let inline_tid_c = Arc::clone(&inline_tid);
    drop_held_batch(vec![Arc::new(Held {
        objs: Vec::new(),
        alias_reals: Vec::new(),
        then: Some(Box::new(move || {
            *inline_tid_c.lock().unwrap() = Some(std::thread::current().id());
        })),
    })]);
    assert_eq!(*inline_tid.lock().unwrap(), Some(caller), "empty-objs Held must drop inline on caller thread");

    // Non-empty COM release runs off-thread on gfx-dropper, and `then` runs strictly after `objs` drop.
    let before = refs(&r);
    let drop_tid = Arc::new(Mutex::new(None));
    let drop_tid_c = Arc::clone(&drop_tid);
    let refs_in_then = Arc::new(AtomicU32::new(u32::MAX));
    let refs_in_then_c = Arc::clone(&refs_in_then);
    let r_probe = r.clone();
    let extra = r.clone();
    assert_eq!(refs(&r), before + 2);
    drop_held_batch(vec![Arc::new(Held {
        objs: vec![extra.into()],
        alias_reals: Vec::new(),
        then: Some(Box::new(move || {
            *drop_tid_c.lock().unwrap() = Some(std::thread::current().id());
            let cur = unsafe {
                let v = &*(r_probe.as_raw() as *const *const ID3D12Fence_Vtbl).read();
                (v.base__.base__.base__.base__.AddRef)(r_probe.as_raw());
                (v.base__.base__.base__.base__.Release)(r_probe.as_raw())
            };
            refs_in_then_c.store(cur, Release);
        })),
    })]);
    flush_dropper();
    let tid = drop_tid.lock().unwrap().expect("gfx-dropper must execute then callback");
    assert_ne!(tid, caller, "COM object Held must drop on gfx-dropper, not caller thread");
    // Inside `then`, `extra` is already released while `r_probe` and `r` are still alive (`before + 1`).
    assert_eq!(refs_in_then.load(Acquire), before + 1, "objs must be released before `then` executes");
    assert_eq!(refs(&r), before, "all temporary refs must be released after flush_dropper");
    let _ = dev;
}

#[test]
fn empty_list_cuts_are_avoided_for_leading_waits_and_trailing_writes() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());

    let mut alloc: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut alloc).is_ok());
    let mut list: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 2, 1, 0], alloc, std::ptr::null_mut(), &NO_IID, &mut list).is_ok());

    let close = |l: P| assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    let open = |l: P, a: P| assert!(call!(l, 10, fn(P, P) -> HRESULT, a, std::ptr::null_mut()).is_ok());
    let wait74 = |l: P, cell: &AtomicU64, v: u64| call!(l, 74, fn(usize, u32, u64, u32), cell.as_ptr() as usize, 7, v, 0);
    let write72 = |l: P, cell: &AtomicU64, v: u64| call!(l, 72, fn(usize, u64, u32, u32), cell.as_ptr() as usize, v, 0x800, 0);

    let (c1, c2, c3, c4) = (
        Box::new(AtomicU64::new(0)),
        Box::new(AtomicU64::new(0)),
        Box::new(AtomicU64::new(0)),
        Box::new(AtomicU64::new(0)),
    );
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let buf = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let uav_barrier = |l: P| {
        let b = [D3D12_RESOURCE_BARRIER_TYPE_UAV.0 as usize, buf as usize, 0, 0];
        call!(l, 26, fn(u32, *const [usize; 4]) -> u64, 1, &b as *const _);
    };

    // Case 1: leading waits + work + trailing writes => 0 cuts, 1 PC list.
    close(list);
    open(list, alloc);
    let cuts0 = sched::CUTS.get();
    let skip0 = sched::CUTS_SKIPPED.get();
    wait74(list, &c1, 1);
    wait74(list, &c2, 2);
    uav_barrier(list);
    write72(list, &c3, 3);
    write72(list, &c4, 4);
    close(list);
    assert_eq!(sched::CUTS.get(), cuts0, "leading waits and trailing writes must not cut");
    assert_eq!(sched::parts(list).len(), 1, "single PC list carries both pre-waits and post-writes");
    assert!(sched::CUTS_SKIPPED.get() >= skip0 + 4, "skipped cuts accounted");

    // Case 2: work -> write -> wait -> work => exactly 1 cut (no empty list between write and wait).
    open(list, alloc);
    let cuts1 = sched::CUTS.get();
    uav_barrier(list);
    write72(list, &c3, 5);
    wait74(list, &c1, 6);
    uav_barrier(list);
    close(list);
    assert_eq!(sched::CUTS.get(), cuts1 + 1, "write followed by wait cuts once, not twice");
    assert_eq!(sched::parts(list).len(), 2, "exactly two PC lists: work+write then wait+work");

    // Case 3: work -> write -> work => deferred cut fires before second work (1 cut, 2 parts).
    open(list, alloc);
    let cuts2 = sched::CUTS.get();
    uav_barrier(list);
    write72(list, &c3, 7);
    uav_barrier(list);
    close(list);
    assert_eq!(sched::CUTS.get(), cuts2 + 1, "work after pending write triggers deferred cut");
    assert_eq!(sched::parts(list).len(), 2);

    // Reset + release `list` so it does not remain in `OPEN_LISTS` holding references for other tests.
    open(list, alloc);
    close(list);
    let _ = call!(list, 2, fn() -> u32,);
    let _ = call!(buf, 2, fn() -> u32,);
    let _ = call!(alloc, 2, fn() -> u32,);
    let _ = call!(dev, 2, fn() -> u32,);
}

/// CARD (`VICTORY_CARD=1`, run alone): what gfx's descriptor paths cost a call on one thread, so the
/// costly one is named with no game run. Views are made and copied through the game's own entries
/// (device slot 18, the inlined-copy patch) at ring and persistent slots; the last rows are the
/// driver's calls alone. Views here have no title address, so a raw twin comes from the view cache
/// (in the game the twins of per-frame buffers are made by the driver each time: add the "driver
/// alone" create to a twin's cost for that case).
/// `VICTORY_CARD=1 cargo test --release -p gfx --lib descriptor_path_costs_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn descriptor_path_costs_on_the_card() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (table, ring, _) = view_table(dev);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 20, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &desc, D3D12_RESOURCE_STATE_COMMON);
    let srv = |format: DXGI_FORMAT, first: u64, n: u32, stride: u32, flags: D3D12_BUFFER_SRV_FLAGS| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: stride, Flags: flags } },
    };
    let none = D3D12_BUFFER_SRV_FLAG_NONE;
    let raw = D3D12_BUFFER_SRV_FLAG_RAW;
    const SPAN: usize = 4096;
    const N: usize = 400_000;
    // Each case its own SPAN slots of the ring and of the persistent part.
    let at = |case: usize, i: usize| ring + 32 * (40_000 + case * SPAN + i % SPAN);
    let persist = |case: usize, i: usize| table + 32 * (40_000 + case * SPAN + i % SPAN);
    let make = |d: &D3D12_SHADER_RESOURCE_VIEW_DESC, h: usize| call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), b, d, h);
    let time = |name: &str, f: &mut dyn FnMut(usize)| -> f64 {
        for i in 0..2 * SPAN {
            f(i);
        }
        let t = std::time::Instant::now();
        for i in 0..N {
            f(i);
        }
        let ns = t.elapsed().as_nanos() as f64 / N as f64;
        println!("{ns:9.1} ns a call: {name}");
        ns
    };
    println!("host view slots {}; {N} calls a row, one thread", views::host_slots());

    // Views made at ring slots (1,024 distinct ranges: the view cache holds them after the first round).
    let typed_ns = time("view made at a ring slot: typed R32_UINT (a raw twin with it)", &mut |i| make(&srv(DXGI_FORMAT_R32_UINT, (i % 1024) as u64 * 4, 4, 0, none), at(0, i)));
    let plain = time("view made at a ring slot: raw (no twin)", &mut |i| make(&srv(DXGI_FORMAT_R32_TYPELESS, (i % 1024) as u64 * 4, 4, 0, raw), at(1, i)));
    time("view made at a ring slot: structured, 16-byte elements", &mut |i| make(&srv(DXGI_FORMAT_UNKNOWN, (i % 1024) as u64, 4, 16, none), at(2, i)));
    println!("{:9.1} ns: what the twin adds to a view made (typed less raw)", typed_ns - plain);

    // The game's inlined copy (the patch's entry), by where the source is and whether it has a twin.
    for i in 0..SPAN {
        make(&srv(DXGI_FORMAT_R32_UINT, (i % 1024) as u64 * 4, 4, 0, none), persist(3, i));
        make(&srv(DXGI_FORMAT_R32_TYPELESS, (i % 1024) as u64 * 4, 4, 0, raw), persist(4, i));
        make(&srv(DXGI_FORMAT_R32_UINT, (i % 1024) as u64 * 4, 4, 0, none), at(5, i));
    }
    let with_twin = time("copy, persistent slot -> ring slot: typed (twin carried)", &mut |i| unsafe { views::copy_record(persist(3, i), 0, at(6, i), 0) });
    let no_twin = time("copy, persistent slot -> ring slot: raw (no twin)", &mut |i| unsafe { views::copy_record(persist(4, i), 0, at(7, i), 0) });
    time("copy, ring slot -> ring slot: typed (twin carried)", &mut |i| unsafe { views::copy_record(at(5, i), 0, at(8, i), 0) });
    println!("{:9.1} ns: what the twin adds to a copy", with_twin - no_twin);
    // Each ring slot takes a view of another shape every round (typed with a twin, then structured):
    // no store to the slot table or the facts table can be left out.
    for i in 0..SPAN {
        make(&srv(DXGI_FORMAT_UNKNOWN, (i % 1024) as u64, 4, 16, none), persist(10, i));
    }
    time("copy, persistent slot -> ring slot: another shape every round", &mut |i| unsafe {
        views::copy_record(if (i / SPAN) % 2 == 0 { persist(3, i) } else { persist(10, i) }, 0, at(9, i), 0)
    });

    // The driver alone: one raw buffer view made, one descriptor copied, into processor-only and
    // shader-visible heaps of its own.
    unsafe {
        let res = typed::<ID3D12Resource>(b).clone();
        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| -> ID3D12DescriptorHeap {
            dev12.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: SPAN as u32, Flags: flags, NodeMask: 0 }).unwrap()
        };
        let (cpu_a, cpu_b, vis) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        let incr = dev12.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let h = |heap: &ID3D12DescriptorHeap, i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (i % SPAN) * incr };
        let ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        time("driver alone: raw buffer view made in a processor-only heap", &mut |i| dev12.CreateShaderResourceView(&res, Some(&srv(DXGI_FORMAT_R32_TYPELESS, (i % 1024) as u64 * 4, 4, 0, raw)), h(&cpu_a, i)));
        time("driver alone: raw buffer view made in a shader-visible heap", &mut |i| dev12.CreateShaderResourceView(&res, Some(&srv(DXGI_FORMAT_R32_TYPELESS, (i % 1024) as u64 * 4, 4, 0, raw)), h(&vis, i)));
        time("driver alone: descriptor copied, processor-only -> processor-only", &mut |i| dev12.CopyDescriptorsSimple(1, h(&cpu_b, i), h(&cpu_a, i), ty));
        time("driver alone: descriptor copied, processor-only -> shader-visible", &mut |i| dev12.CopyDescriptorsSimple(1, h(&vis, i), h(&cpu_a, i), ty));
    }
    let _ = call!(b, 2, fn() -> u32,);
    let _ = call!(dev, 2, fn() -> u32,);
}

/// A sampling profile of the calling thread for the card cost test: its instruction pointer is
/// read as often as a second thread can while `f` runs, then named by function and by source line
/// (dbghelp; the test executable needs its .pdb with line tables:
/// `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`). Prints the top rows of both.
mod sampler {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
        fn SuspendThread(h: isize) -> u32;
        fn ResumeThread(h: isize) -> u32;
        fn GetThreadContext(h: isize, ctx: *mut c_void) -> i32;
        fn GetCurrentThreadId() -> u32;
        fn GetCurrentProcess() -> isize;
        fn GetModuleHandleW(name: *const u16) -> isize;
        fn CloseHandle(h: isize) -> i32;
    }
    #[link(name = "dbghelp")]
    extern "system" {
        fn SymSetOptions(o: u32) -> u32;
        fn SymInitialize(p: isize, path: *const u8, invade: i32) -> i32;
        fn SymLoadModuleEx(p: isize, file: isize, image: *const u8, module: *const u8, base: u64, size: u32, data: *const c_void, flags: u32) -> u64;
        fn SymFromAddr(p: isize, addr: u64, disp: *mut u64, sym: *mut c_void) -> i32;
        fn SymGetLineFromAddr64(p: isize, addr: u64, disp: *mut u32, line: *mut c_void) -> i32;
    }

    #[repr(C, align(16))]
    struct Context([u8; 1232]);

    /// (function, file:line) of a code address; a place outside our symbols by its module.
    fn name(addr: u64) -> (String, String) {
        static READY: std::sync::Once = std::sync::Once::new();
        unsafe {
            let p = GetCurrentProcess();
            READY.call_once(|| {
                // Our image by its own path, its .pdb beside it (dbghelp's own module walk does not
                // find the symbols: host's crash.rs).
                let exe = std::env::current_exe().unwrap();
                let dir = std::ffi::CString::new(exe.parent().unwrap().to_str().unwrap()).unwrap();
                let image = std::ffi::CString::new(exe.to_str().unwrap()).unwrap();
                SymSetOptions(0x2 | 0x10); // undecorated names, line numbers
                SymInitialize(p, dir.as_ptr() as *const u8, 0);
                SymLoadModuleEx(p, 0, image.as_ptr() as *const u8, std::ptr::null(), GetModuleHandleW(std::ptr::null()) as u64, 0, std::ptr::null(), 0);
            });
            let mut info = [0u64; 48];
            let b = info.as_mut_ptr() as *mut u8;
            *(b as *mut u32) = 88; // SizeOfStruct
            *(b.add(80) as *mut u32) = 280; // MaxNameLen
            let mut disp = 0u64;
            let func = if SymFromAddr(p, addr, &mut disp, b as *mut c_void) != 0 {
                let len = *(b.add(76) as *const u32) as usize;
                String::from_utf8_lossy(std::slice::from_raw_parts(b.add(84), len.min(280))).into_owned()
            } else {
                let place = host::place(addr as usize);
                place.split('+').next().unwrap_or("?").to_string()
            };
            let mut line = [0u64; 5];
            *(line.as_mut_ptr() as *mut u32) = 40;
            let mut d32 = 0u32;
            let at = if SymGetLineFromAddr64(p, addr, &mut d32, line.as_mut_ptr() as *mut c_void) != 0 {
                let file = std::ffi::CStr::from_ptr(line[3] as *const i8).to_string_lossy().into_owned();
                let mut parts: Vec<&str> = file.rsplit(|c| c == '\\' || c == '/').take(2).collect();
                parts.reverse();
                format!("{}:{}", parts.join("/"), line[2] as u32)
            } else {
                func.clone()
            };
            (func, at)
        }
    }

    pub(super) fn profile(what: &str, secs: f64, mut f: impl FnMut(usize)) {
        let tid = unsafe { GetCurrentThreadId() };
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let reader = std::thread::spawn(move || {
            let mut rips: Vec<u64> = Vec::with_capacity(1 << 20);
            let mut ctx = Context([0; 1232]);
            unsafe {
                let h = OpenThread(0x4a, 0, tid); // suspend and resume, get context, query
                while !stop2.load(Ordering::Relaxed) && rips.len() < rips.capacity() {
                    *(ctx.0.as_mut_ptr().add(0x30) as *mut u32) = 0x10_0001; // CONTEXT_CONTROL
                    if SuspendThread(h) != u32::MAX {
                        let ok = GetThreadContext(h, ctx.0.as_mut_ptr() as *mut c_void) != 0;
                        ResumeThread(h);
                        if ok {
                            rips.push(*(ctx.0.as_ptr().add(0xf8) as *const u64));
                        }
                    }
                    for _ in 0..2000 {
                        std::hint::spin_loop();
                    }
                }
                CloseHandle(h);
            }
            rips
        });
        let t = std::time::Instant::now();
        let mut i = 0usize;
        while t.elapsed().as_secs_f64() < secs {
            for _ in 0..1024 {
                f(i);
                i += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        let rips = reader.join().unwrap();
        let mut by_addr: HashMap<u64, u32> = HashMap::new();
        for r in &rips {
            *by_addr.entry(*r).or_default() += 1;
        }
        let (mut funcs, mut lines): (HashMap<String, u32>, HashMap<String, u32>) = Default::default();
        for (a, n) in by_addr {
            let (func, at) = name(a);
            *lines.entry(format!("{at}  [{func}]")).or_default() += n;
            *funcs.entry(func).or_default() += n;
        }
        let total = rips.len().max(1) as f64;
        println!("--- profile: {what}: {} samples over {i} calls", rips.len());
        for (title, m, top) in [("by function", funcs, 14usize), ("by source line", lines, 36usize)] {
            let mut v: Vec<(String, u32)> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            println!("  {title}:");
            for (k, n) in v.into_iter().take(top) {
                let k: String = k.chars().take(150).collect();
                println!("  {:5.1}%  {k}", 100.0 * n as f64 / total);
            }
        }
    }
}

/// CARD (`VICTORY_CARD=1`, run alone): where the processor is inside the game's inlined descriptor
/// copy and a view made with its twin, by source line (see `sampler`).
/// `VICTORY_CARD=1 CARGO_PROFILE_RELEASE_DEBUG=line-tables-only cargo test --release -p gfx --lib descriptor_path_profile_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn descriptor_path_profile_on_the_card() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let (table, ring, _) = view_table(dev);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 20, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let b = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &desc, D3D12_RESOURCE_STATE_COMMON);
    let srv = |format: DXGI_FORMAT, first: u64, n: u32, stride: u32, flags: D3D12_BUFFER_SRV_FLAGS| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: 0x1688,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: stride, Flags: flags } },
    };
    let (none, raw) = (D3D12_BUFFER_SRV_FLAG_NONE, D3D12_BUFFER_SRV_FLAG_RAW);
    const SPAN: usize = 4096;
    let at = |case: usize, i: usize| ring + 32 * (60_000 + case * SPAN + i % SPAN);
    let persist = |case: usize, i: usize| table + 32 * (60_000 + case * SPAN + i % SPAN);
    let make = |d: &D3D12_SHADER_RESOURCE_VIEW_DESC, h: usize| call!(dev, 18, fn(P, *const D3D12_SHADER_RESOURCE_VIEW_DESC, usize), b, d, h);
    for i in 0..SPAN {
        make(&srv(DXGI_FORMAT_R32_TYPELESS, (i % 1024) as u64 * 4, 4, 0, raw), persist(0, i));
        make(&srv(DXGI_FORMAT_R32_UINT, (i % 1024) as u64 * 4, 4, 0, none), persist(1, i));
    }
    sampler::profile("copy, persistent slot -> ring slot, raw (no twin)", 2.0, |i| unsafe { views::copy_record(persist(0, i), 0, at(0, i), 0) });
    sampler::profile("copy, persistent slot -> ring slot, typed (twin carried)", 2.0, |i| unsafe { views::copy_record(persist(1, i), 0, at(1, i), 0) });
    sampler::profile("view made at a ring slot, typed (a raw twin with it)", 2.0, |i| make(&srv(DXGI_FORMAT_R32_UINT, (i % 1024) as u64 * 4, 4, 0, none), at(2, i)));
    let _ = call!(b, 2, fn() -> u32,);
    let _ = call!(dev, 2, fn() -> u32,);
}

/// Condvar wakeup in `wait_pipeline_pending` / `notify_pipeline_done`: verifies immediate
/// cross-thread wakeup without lost wakeups across repeated concurrent completions.
#[test]
fn pipeline_pending_condvar_wakes_promptly_without_lost_wakeup() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    let t0 = std::time::Instant::now();
    for _ in 0..64 {
        let pending = Arc::new(AtomicBool::new(true));
        let p = pending.clone();
        let h = std::thread::spawn(move || {
            p.store(false, SeqCst);
            notify_pipeline_done();
        });
        wait_pipeline_pending(&pending);
        h.join().unwrap();
    }
    assert!(t0.elapsed() < std::time::Duration::from_secs(2), "64 condvar handoffs took {:?}", t0.elapsed());
}

/// Multiple distinct PC-homed enhanced buffer barriers in a single `Barrier` call coalesce into one
/// legal `D3D12_GLOBAL_BARRIER` (preserving `NO_ACCESS` and `COMMON == 0` separation), validated
/// on WARP with zero D3D12 debug-layer errors.
#[test]
fn multiple_pc_home_buffer_barriers_coalesce_into_single_global_barrier_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let errors_before = debug_errors();
    let mut q: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0, 0, 0, 1], &NO_IID, &mut q).is_ok());
    let (mut a, mut l): (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 9, fn(u32, *const GUID, *mut P) -> HRESULT, 0, &NO_IID, &mut a).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0, 2, 1, 0], a, std::ptr::null_mut(), &NO_IID, &mut l).is_ok());

    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let buf = |w: u64, f: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: w,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: f,
        ..Default::default()
    };
    let len = 1usize << 16;
    let mem_at = unsafe {
        windows::Win32::System::Memory::VirtualAlloc(
            None,
            len,
            windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT,
            windows::Win32::System::Memory::PAGE_READWRITE,
        )
    };
    let heap: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(mem_at) }.unwrap();
    let home: ID3D12Resource = {
        let d = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | uav, ..buf(len as u64, uav) };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev12.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let home_va = 0x5340_0000_0000usize;
    mem::set_home(home_va, len, &home, 0);

    let d = buf(256, uav);
    let d1 = D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Width: d.Width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        ..Default::default()
    };
    let (mut w1, mut w2, mut w3): (P, P, P) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (home_va + 0x100) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut w1).is_ok());
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (home_va + 0x400) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut w2).is_ok());
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const c_void, *const GUID, *mut P) -> HRESULT, (home_va + 0x800) as u64, &d1, -1, std::ptr::null(), &NO_IID, &mut w3).is_ok());

    let pc_before = crate::BUFFER_BARRIERS_PC.get();
    let merged_before = crate::GLOBAL_MERGED_IN_CALL.get();
    // Three distinct buffer barriers in one call:
    // 1) COMPUTE_SHADING / UAV -> ALL_SHADING / SRV
    // 2) COMPUTE_SHADING / UAV -> EXECUTE_INDIRECT / INDIRECT_ARGUMENT
    // 3) COPY / COPY_DEST -> INDEX_INPUT / INDEX_BUFFER
    let entries: [[u64; 5]; 3] = [
        [
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32 as u64) | ((D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32 as u64) << 32),
            (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32 as u64) | ((D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32 as u64) << 32),
            w1 as u64,
            0,
            u64::MAX,
        ],
        [
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32 as u64) | ((D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32 as u64) << 32),
            (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32 as u64) | ((D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32 as u64) << 32),
            w2 as u64,
            0,
            u64::MAX,
        ],
        [
            (D3D12_BARRIER_SYNC_COPY.0 as u32 as u64) | ((D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32 as u64) << 32),
            (D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32 as u64) | ((D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32 as u64) << 32),
            w3 as u64,
            0,
            u64::MAX,
        ],
    ];
    call!(l, 146, fn(u32, *const [u64; 2]), 1, &[2u64 | (3u64 << 32), entries.as_ptr() as u64]);
    assert_eq!(crate::BUFFER_BARRIERS_PC.get() - pc_before, 3);
    assert_eq!(crate::GLOBAL_MERGED_IN_CALL.get() - merged_before, 2, "2nd and 3rd PC-home barriers must merge into 1st");

    // Verify `NO_ACCESS` and `COMMON == 0` are never merged into non-zero access barriers.
    let mut gvec = Vec::new();
    let nz = [0x1000u64 | (0x200u64 << 32), 0x80u64 | (0x400u64 << 32)];
    let common_side = [0x1000u64 | (0x200u64 << 32), 0u64 | (0x400u64 << 32)];
    let no_access = [0u64 | (0x1000u64 << 32), (D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 as u64) | (0x80u64 << 32)];
    assert!(!crate::push_or_merge_global(&mut gvec, nz));
    assert!(!crate::push_or_merge_global(&mut gvec, common_side));
    assert!(!crate::push_or_merge_global(&mut gvec, no_access));
    assert_eq!(gvec.len(), 6, "incompatible COMMON/NO_ACCESS globals must remain separate");

    assert!(call!(l, 9, fn() -> HRESULT,).is_ok());
    call!(q, 35, fn(u32, *const P, u64, u32), 1, [l].as_ptr(), 0, 0);
    let mut f: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, u32, *const GUID, *mut P) -> HRESULT, 0, 0, &NO_IID, &mut f).is_ok());
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, 1).is_ok());
    assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, 1, event).is_ok());
    assert_eq!(unsafe { WaitForSingleObject(event, 10_000) }, windows::Win32::Foundation::WAIT_OBJECT_0);
    if debug_layer_on() {
        assert_eq!(debug_errors(), errors_before, "coalesced global barrier must produce zero debug-layer errors");
    }
    mem::clear_home(home_va, len);
    unsafe {
        let _ = windows::Win32::System::Memory::VirtualFree(mem_at, 0, windows::Win32::System::Memory::MEM_RELEASE);
    }
}

/// The rig of the processor-path card tests (`cpu_paths_*`): the game's view table, a
/// processor-only heap of the game's, a graphics heap in PC memory opened for the card (its
/// tables-and-constants part, whose buffer views are made past the view cache, and its cached
/// part, whose views come from the cache) and textures with homes at title addresses. Views are
/// made through the game's own entries (device slots 70 and 17), copied by the inlined-copy patch.
struct CpuRig {
    dev: P,
    dev12: ID3D12Device,
    table: usize,
    ring: usize,
    /// The game's handles of its processor-only heap: 32 bytes each.
    heap: usize,
    tables_va: usize,
    cached_va: usize,
    tex_va: usize,
    tex: D3D12_RESOURCE_DESC,
    /// mem answers the graphics heap on its path with no lock (as in a game run).
    fast_heap: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuSrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);

const CPU_SPAN: usize = 4096;
const CPU_TEXTURES: usize = 16;

impl CpuRig {
    fn new() -> CpuRig {
        // The graphics heap stays in PC memory (the form the measured runs use).
        std::env::set_var("VICTORY_MEM_POOL_IN_PC", "1");
        std::env::set_var("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD", "0");
        engine::TEST_ENGINE.set(true);
        let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
        assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
        let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
        let params = [0u8; 0x40];
        let mut dev: P = std::ptr::null_mut();
        assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
        let dev12 = device().unwrap();
        let (table, ring, _) = view_table(dev);
        let mut h: P = std::ptr::null_mut();
        assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, (64 * CPU_SPAN) as u32, 0, 0], &NO_IID, &mut h).is_ok());
        let heap = call!(h, 9, fn() -> usize,);

        // The graphics heap: a placeholder cut into two parts, one set of pages mapped into both.
        let xmem = |name: &str| mem::exports().iter().find(|e| e.name == name).unwrap().addr;
        let valloc: extern "system" fn(usize, usize, u32, u64, u32) -> usize = unsafe { transmute(xmem("XMemVirtualAlloc")) };
        let alloc_pages: unsafe extern "system" fn(u64, *mut u64, *mut u64) -> i32 = unsafe { transmute(xmem("XMemAllocatePhysicalPages")) };
        let map_pages: unsafe extern "system" fn(usize, u64, *const u64) -> usize = unsafe { transmute(xmem("XMemMapPhysicalPages")) };
        const PAGE: usize = 0x10000;
        let part = 8 * PAGE;
        let gh = valloc(0, 2 * part, 0x42000, 0x7, 0x1);
        assert_ne!(gh, 0);
        unsafe { windows::Win32::System::Memory::VirtualFree(gh as _, part, windows::Win32::System::Memory::VIRTUAL_FREE_TYPE(0x8000 | 0x2)) }.unwrap();
        assert_eq!(valloc(gh, part, 0x20406000, 0x27, 0x8404), gh);
        assert_eq!(valloc(gh + part, part, 0x20406000, 0x27, 0x2004), gh + part);
        let mut pages = [0u64; 16];
        let mut n = 16u64;
        assert_eq!(unsafe { alloc_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
        assert_eq!(unsafe { map_pages(gh + part, 8, pages[..8].as_ptr()) }, gh + part);
        assert_eq!(unsafe { map_pages(gh, 8, pages[8..].as_ptr()) }, gh);
        let published = || host::counters().iter().find(|c| c.0 == "mem: contiguous PC graphics heap published on lock-free bind path").map_or(0, |c| c.1);
        let before = published();
        assert!(mem::home_for(gh as u64 + 0x100, mem::Access::Read).is_some(), "the graphics heap opens for the card");
        let fast_heap = published() > before;

        let tex = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let tex_va = 0x5b00_0000_0000usize;
        for k in 0..CPU_TEXTURES {
            let t = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &tex, D3D12_RESOURCE_STATE_COMMON);
            mem::set_home(tex_va + k * PAGE, PAGE, &real_resource(t).unwrap(), 0);
        }
        CpuRig { dev, dev12, table, ring, heap, tables_va: gh, cached_va: gh + part, tex_va, tex, fast_heap }
    }
    /// Ring slot `i` of a case's own span of the ring; the same of the persistent part and of the
    /// processor-only heap.
    fn at(&self, case: usize, i: usize) -> usize {
        self.ring + 32 * (100_000 + case * CPU_SPAN + i % CPU_SPAN)
    }
    fn persist(&self, case: usize, i: usize) -> usize {
        self.table + 32 * (100_000 + case * CPU_SPAN + i % CPU_SPAN)
    }
    fn cpu(&self, case: usize, i: usize) -> usize {
        self.heap + 32 * (case * CPU_SPAN + i % CPU_SPAN)
    }
    /// Slot 70: a view of a 256-byte buffer at one of 1,024 title addresses from `base`.
    fn buffer_view(&self, base: usize, i: usize, format: DXGI_FORMAT, n: u32, stride: u32, flags: D3D12_BUFFER_SRV_FLAGS, h: usize) {
        let d = CpuSrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: stride, Flags: flags } },
            },
            (base + (i % 1024) * 256) as u64, 0x40, 0, 0,
        );
        let r = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        call!(self.dev, 70, fn(*const D3D12_RESOURCE_DESC, *const CpuSrvAt, usize), &r, &d, h);
    }
    fn raw_view(&self, base: usize, i: usize, h: usize) {
        self.buffer_view(base, i, DXGI_FORMAT_R32_TYPELESS, 16, 0, D3D12_BUFFER_SRV_FLAG_RAW, h)
    }
    /// A typed view: gfx keeps a raw twin beside it.
    fn typed_view(&self, base: usize, i: usize, h: usize) {
        self.buffer_view(base, i, DXGI_FORMAT_R32_UINT, 16, 0, D3D12_BUFFER_SRV_FLAG_NONE, h)
    }
    fn structured_view(&self, base: usize, i: usize, h: usize) {
        self.buffer_view(base, i, DXGI_FORMAT_UNKNOWN, 4, 16, D3D12_BUFFER_SRV_FLAG_NONE, h)
    }
    /// Slot 17: a constant buffer of 256 bytes at one of 1,024 title addresses from `base`.
    fn constants(&self, base: usize, i: usize, h: usize) {
        call!(self.dev, 17, fn(*const (u64, u32), usize), &((base + (i % 1024) * 256) as u64, 256u32), h);
    }
    /// Slot 70: a view of the texture at title address `k` (its home is there: the view is kept
    /// with its address, to be made again if the home changes).
    fn texture_view(&self, k: usize, h: usize) {
        let d = CpuSrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: self.tex.Format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            },
            (self.tex_va + (k % CPU_TEXTURES) * 0x10000) as u64, 0, 0, 0,
        );
        call!(self.dev, 70, fn(*const D3D12_RESOURCE_DESC, *const CpuSrvAt, usize), &self.tex, &d, h);
    }
    /// A program's layout: `explicit` named entries of its table at parameter 1 (every fourth a
    /// texture when `textures`), the table declared `declared` entries long (0: not declared).
    fn layout(&self, explicit: u32, declared: u32, textures: bool) -> std::sync::Arc<engine::Layout> {
        let views: String = (0..explicit).map(|e| format!("view\t1\t{e}\tsrv\t{}\t0\t0\n", if textures && e % 4 == 3 { "tex2d" } else { "raw" })).collect();
        let table = if declared > 0 { format!("table\t1\t{declared}\n") } else { String::new() };
        let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views}{table}")).unwrap();
        engine::root_signature(&self.dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap().1
    }
    /// The sources every case copies from, in the processor-only heap and in the persistent part
    /// (cases 0 raw, 1 typed, 2 constants, 3 textures; in the heap, case 4: every fourth a texture
    /// and the rest raw, case 5: raw, typed, constants and texture in turn), and two spans of the
    /// ring filled as the game fills its tables: case 0 with buffer views only, case 1 with every
    /// fourth a texture view.
    fn sources(&self) {
        for i in 0..CPU_SPAN {
            for h in [self.cpu(0, i), self.persist(0, i)] {
                self.raw_view(self.tables_va, i, h);
            }
            for h in [self.cpu(1, i), self.persist(1, i)] {
                self.typed_view(self.tables_va, i, h);
            }
            for h in [self.cpu(2, i), self.persist(2, i)] {
                self.constants(self.tables_va, i, h);
            }
            for h in [self.cpu(3, i), self.persist(3, i)] {
                self.texture_view(i, h);
            }
            if i % 4 == 3 {
                self.texture_view(i / 4, self.cpu(4, i));
            } else {
                self.raw_view(self.tables_va, i, self.cpu(4, i));
            }
            match i % 4 {
                0 => self.raw_view(self.tables_va, i, self.cpu(5, i)),
                1 => self.typed_view(self.tables_va, i, self.cpu(5, i)),
                2 => self.constants(self.tables_va, i, self.cpu(5, i)),
                _ => self.texture_view(i / 4, self.cpu(5, i)),
            }
        }
        for i in 0..CPU_SPAN {
            unsafe {
                views::copy_record(self.cpu(0, i), 0, self.at(0, i), 0);
                views::copy_record(self.cpu(4, i), 0, self.at(1, i), 0);
            }
        }
    }
}
// The rig's raw pointers are the device and addresses every thread of the game uses too.
unsafe impl Send for CpuRig {}
unsafe impl Sync for CpuRig {}


fn cpu_card() -> bool {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return false;
    }
    true
}

/// The work of one call of a row, for thread `t` of the row (its own slots) and call `i`.
type CpuRow<'a> = &'a (dyn Fn(usize, usize) + Sync);

/// CARD (`VICTORY_CARD=1`, run alone): what the three per-draw processor paths cost a call, on one
/// thread and on eight at once (the game records its lists on as many: what they share shows
/// only there), driven as the game drives them: views made at the game's addresses (slot 70) and
/// constant buffers (slot 17) at handles of a processor-only heap and at persistent slots, the
/// inlined copy from the processor-only heap into the ring with and without a raw twin, and a
/// draw's check of its table entries (`fill_holes`) over tables whose texture entries are kept
/// with their address but need no remake.
/// `VICTORY_CARD=1 cargo test --release -p gfx --lib cpu_paths_costs_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn cpu_paths_costs_on_the_card() {
    if !cpu_card() {
        return;
    }
    let r = CpuRig::new();
    const N: usize = 400_000;
    const THREADS: usize = 8;
    let time = |name: &str, f: &mut dyn FnMut(usize)| -> f64 {
        for i in 0..2 * CPU_SPAN {
            f(i);
        }
        let t = std::time::Instant::now();
        for i in 0..N {
            f(i);
        }
        let ns = t.elapsed().as_nanos() as f64 / N as f64;
        println!("{ns:9.1} ns a call: {name}");
        ns
    };
    // The same on `THREADS` threads at once, each on its own slots: the mean of their calls.
    let time_mt = |name: &str, f: CpuRow| -> f64 {
        let gate = std::sync::Barrier::new(THREADS);
        let total = AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (gate, total) = (&gate, &total);
                s.spawn(move || {
                    engine::TEST_ENGINE.set(true);
                    for i in 0..2 * CPU_SPAN {
                        f(t, i);
                    }
                    gate.wait();
                    let t0 = std::time::Instant::now();
                    for i in 0..N {
                        f(t, i);
                    }
                    total.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                });
            }
        });
        let ns = total.load(Relaxed) as f64 / (THREADS * N) as f64;
        println!("{ns:9.1} ns a call on each of {THREADS} threads: {name}");
        ns
    };
    println!("host view slots {}; {N} calls a row; graphics heap on mem's path with no lock: {}", views::host_slots(), r.fast_heap);
    r.sources();

    println!("-- item 2: views made (slot 70) and constant buffers (slot 17)");
    time("view at an address, processor-only heap: raw, tables part (made past the cache)", &mut |i| r.raw_view(r.tables_va, i, r.cpu(6, i)));
    time("view at an address, processor-only heap: typed, tables part (its twin kept by number)", &mut |i| r.typed_view(r.tables_va, i, r.cpu(7, i)));
    time("view at an address, processor-only heap: structured, tables part", &mut |i| r.structured_view(r.tables_va, i, r.cpu(8, i)));
    time("view at an address, processor-only heap: raw, cached part (from the view cache)", &mut |i| r.raw_view(r.cached_va, i, r.cpu(9, i)));
    time("view at an address, processor-only heap: a texture", &mut |i| r.texture_view(i, r.cpu(10, i)));
    time("constant buffer, processor-only heap: tables part (made past the cache)", &mut |i| r.constants(r.tables_va, i, r.cpu(11, i)));
    time("constant buffer, processor-only heap: cached part (from the view cache)", &mut |i| r.constants(r.cached_va, i, r.cpu(12, i)));
    time("view at an address, persistent slot: raw, tables part", &mut |i| r.raw_view(r.tables_va, i, r.persist(6, i)));
    time("view at an address, persistent slot: typed, tables part (its twin made with it)", &mut |i| r.typed_view(r.tables_va, i, r.persist(7, i)));
    time("constant buffer, persistent slot: tables part", &mut |i| r.constants(r.tables_va, i, r.persist(8, i)));
    time("mem alone: the home covering 256 bytes of the graphics heap, taken and let go", &mut |i| {
        std::hint::black_box(mem::home_covering((r.tables_va + (i % 1024) * 256) as u64, 256, mem::Access::Read));
    });
    time("mem alone: the same home lent (no reference counted)", &mut |i| {
        std::hint::black_box(mem::home_covering_lent((r.tables_va + (i % 1024) * 256) as u64, 256, mem::Access::Read).map(|h| h.resource()));
    });
    time_mt("view at an address, processor-only heap: raw, tables part", &|t, i| r.raw_view(r.tables_va, i, r.cpu(16 + t, i)));
    time_mt("view at an address, processor-only heap: typed, tables part", &|t, i| r.typed_view(r.tables_va, i, r.cpu(24 + t, i)));
    time_mt("constant buffer, processor-only heap: tables part", &|t, i| r.constants(r.tables_va, i, r.cpu(32 + t, i)));
    time_mt("constant buffer, processor-only heap: cached part", &|t, i| r.constants(r.cached_va, i, r.cpu(40 + t, i)));
    time_mt("mem alone: the home covering 256 bytes of the graphics heap, taken and let go", &|_, i| {
        std::hint::black_box(mem::home_covering((r.tables_va + (i % 1024) * 256) as u64, 256, mem::Access::Read));
    });
    time_mt("mem alone: the same home lent (no reference counted)", &|_, i| {
        std::hint::black_box(mem::home_covering_lent((r.tables_va + (i % 1024) * 256) as u64, 256, mem::Access::Read).map(|h| h.resource()));
    });

    println!("-- item 1: the inlined copy into the ring");
    let raw = time("copy, processor-only heap -> ring: raw (no twin)", &mut |i| unsafe { views::copy_record(r.cpu(0, i), 0, r.at(2, i), 0) });
    let typed = time("copy, processor-only heap -> ring: typed (twin made at the ring slot)", &mut |i| unsafe { views::copy_record(r.cpu(1, i), 0, r.at(3, i), 0) });
    time("copy, processor-only heap -> ring: constant buffer", &mut |i| unsafe { views::copy_record(r.cpu(2, i), 0, r.at(4, i), 0) });
    time("copy, processor-only heap -> ring: texture (kept with its address)", &mut |i| unsafe { views::copy_record(r.cpu(3, i), 0, r.at(5, i), 0) });
    let p_raw = time("copy, persistent slot -> ring: raw (no twin)", &mut |i| unsafe { views::copy_record(r.persist(0, i), 0, r.at(6, i), 0) });
    let p_typed = time("copy, persistent slot -> ring: typed (twin copied from the source's)", &mut |i| unsafe { views::copy_record(r.persist(1, i), 0, r.at(7, i), 0) });
    println!("{:9.1} ns: what the twin adds to a copy from the processor-only heap; {:.1} ns from a persistent slot", typed - raw, p_typed - p_raw);
    // Each ring slot takes a view of another kind every round (raw, typed, constants, texture in
    // turn): no store to the slot table, the facts table or the kept-view bits can be left out.
    time("copy, processor-only heap -> ring: another kind every round (raw, typed, constants, texture)", &mut |i| unsafe { views::copy_record(r.cpu(5, i + i / CPU_SPAN), 0, r.at(8, i), 0) });
    time_mt("copy, processor-only heap -> ring: typed (twin made at the ring slot)", &|t, i| unsafe { views::copy_record(r.cpu(1, i), 0, r.at(10 + t, i), 0) });
    time_mt("copy, processor-only heap -> ring: another kind every round", &|t, i| unsafe { views::copy_record(r.cpu(5, i + i / CPU_SPAN), 0, r.at(18 + t, i), 0) });
    unsafe {
        let res = mem::home_covering(r.tables_va as u64, 256, mem::Access::Read).unwrap().resource;
        let heap = |flags: D3D12_DESCRIPTOR_HEAP_FLAGS| -> ID3D12DescriptorHeap {
            r.dev12.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: CPU_SPAN as u32, Flags: flags, NodeMask: 0 }).unwrap()
        };
        let (cpu_a, vis) = (heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE), heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE));
        let incr = r.dev12.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let h = |heap: &ID3D12DescriptorHeap, i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + (i % CPU_SPAN) * incr };
        let ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        time("driver alone: raw buffer view made in a processor-only heap", &mut |i| r.dev12.CreateShaderResourceView(&res, Some(&raw_srv((i % 1024) as u64 * 64, 16)), h(&cpu_a, i)));
        time("driver alone: raw buffer view made in a shader-visible heap", &mut |i| r.dev12.CreateShaderResourceView(&res, Some(&raw_srv((i % 1024) as u64 * 64, 16)), h(&vis, i)));
        time("driver alone: descriptor copied, processor-only -> shader-visible", &mut |i| r.dev12.CopyDescriptorsSimple(1, h(&vis, i), h(&cpu_a, i), ty));
    }

    println!("-- item 3: a draw's check of its table entries (fill_holes)");
    // A new table every draw, 16 slots further on (the game cuts each draw's table from the ring).
    let tables = |case: usize, i: usize| r.at(case, (i * 16) % (CPU_SPAN - 512)) as u64;
    for (name, explicit, declared, textures, case) in [
        ("11 named entries, table not declared; buffer views only", 11u32, 0u32, false, 0usize),
        ("11 named entries, 96 declared; buffer views only", 11, 96, false, 0),
        ("11 named entries, 96 declared; every fourth entry a texture view", 11, 96, true, 1),
        ("22 named entries, 192 declared; every fourth entry a texture view", 22, 192, true, 1),
        ("22 named entries, 256 declared; every fourth entry a texture view", 22, 256, true, 1),
    ] {
        let layout = r.layout(explicit, declared, textures);
        let mut st = engine::ListState::default();
        time(&format!("fill_holes, a new table each draw: {name}"), &mut |i| {
            st.table(1, tables(case, i));
            engine::test_fill_holes(&mut st, &layout);
        });
    }
    let layout = r.layout(22, 192, true);
    let mut st = engine::ListState::default();
    st.table(1, tables(1, 0));
    time("fill_holes, the same table every draw (the list's clean cache): 22 named, 192 declared, textures", &mut |_| engine::test_fill_holes(&mut st, &layout));
    // Eight lists at once, each checking its draws' tables while the others do.
    let states: Vec<std::sync::Mutex<engine::ListState>> = (0..THREADS).map(|_| Default::default()).collect();
    time_mt("fill_holes, a new table each draw: 22 named entries, 192 declared; every fourth a texture view", &|t, i| {
        let mut st = states[t].lock().unwrap();
        st.table(1, tables(1, i + 7 * t));
        engine::test_fill_holes(&mut st, &layout);
    });
    let _ = call!(r.dev, 2, fn() -> u32,);
}

/// CARD (`VICTORY_CARD=1`, run alone): where the processor is, by source line, inside the paths
/// `cpu_paths_costs_on_the_card` times (see `sampler`): the calling thread alone, then the same
/// thread while seven others do the same work on their own slots.
/// `VICTORY_CARD=1 CARGO_PROFILE_RELEASE_DEBUG=line-tables-only cargo test --release -p gfx --lib cpu_paths_profile_on_the_card -- --ignored --nocapture`
#[test]
#[ignore]
fn cpu_paths_profile_on_the_card() {
    if !cpu_card() {
        return;
    }
    let r = CpuRig::new();
    println!("graphics heap on mem's path with no lock: {}", r.fast_heap);
    r.sources();
    let secs = 2.0;
    // Thread 0 sampled; with `others`, seven more threads run the row on their own slots meanwhile.
    let profile = |what: &str, others: bool, f: CpuRow| {
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 1..if others { 8 } else { 1 } {
                let stop = &stop;
                s.spawn(move || {
                    engine::TEST_ENGINE.set(true);
                    let mut i = 0usize;
                    while !stop.load(Relaxed) {
                        f(t, i);
                        i += 1;
                    }
                });
            }
            sampler::profile(&format!("{what}{}", if others { " (one of eight threads)" } else { "" }), secs, |i| f(0, i));
            stop.store(true, Relaxed);
        });
    };
    for others in [false, true] {
        profile("view at an address, processor-only heap: typed, tables part", others, &|t, i| r.typed_view(r.tables_va, i, r.cpu(24 + t, i)));
        profile("constant buffer, processor-only heap: tables part", others, &|t, i| r.constants(r.tables_va, i, r.cpu(32 + t, i)));
        profile("constant buffer, processor-only heap: cached part", others, &|t, i| r.constants(r.cached_va, i, r.cpu(40 + t, i)));
        profile("copy, processor-only heap -> ring: typed (twin made at the ring slot)", others, &|t, i| unsafe { views::copy_record(r.cpu(1, i), 0, r.at(10 + t, i), 0) });
        profile("copy, processor-only heap -> ring: another kind every round", others, &|t, i| unsafe { views::copy_record(r.cpu(5, i + i / CPU_SPAN), 0, r.at(18 + t, i), 0) });
    }
    let layout = r.layout(22, 192, true);
    let mut st = engine::ListState::default();
    sampler::profile("fill_holes, a new table each draw: 22 named entries, 192 declared; every fourth a texture view", secs, |i| {
        st.table(1, r.at(1, (i * 16) % (CPU_SPAN - 512)) as u64);
        engine::test_fill_holes(&mut st, &layout);
    });
    let _ = call!(r.dev, 2, fn() -> u32,);
}

/// The kept-view bytes and block stamps a draw's table check reads (`Views::ring_range_clean`),
/// on WARP: a texture view kept with its address but not due leaves its declared range clean (no
/// slot-by-slot walk); it turns due when its texture's home changes between two draws, with no
/// store to its slot, and the second draw makes it again; a slot goes due, resolved and due again
/// by stores and by a second home change. After every step the block-level answer is the one the
/// slots give one by one (`test_range_clean_by_slot`), also over 3,000 seeded steps of copies and
/// home changes.
#[test]
fn kept_views_in_a_declared_range_are_checked_by_block_and_made_again_when_due() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    engine::TEST_ENGINE.set(true);
    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (table, ring, _) = view_table(dev);
    let v = views::get().unwrap();
    let (a, b, host_base) = v.unfolded_ring_geom().expect("the tests' ring has a host slot for every game slot");

    // This test's own slots: 256 of the ring from a block's first slot, and persistent sources.
    const FIRST: usize = 92_160;
    let s0 = (ring - table) / 32 + FIRST;
    assert_eq!(s0 % 64, 0);
    let slot = |i: usize| ring + 32 * (FIRST + i);
    let src = |i: usize| table + 32 * (FIRST + i);
    let clean = |i: usize, n: usize| v.ring_range_clean(s0 + i, n, a, b, host_base);
    let by_slot = |i: usize, n: usize| v.test_range_clean_by_slot(s0 + i, n, a, host_base);
    let kept = |i: usize| v.test_kept(s0 + i).0;
    let stamp_of = |i: usize| v.test_kept(s0 + i).1;
    // A clean check stamps the blocks it read with the epoch (another test's home change may
    // move the epoch meanwhile: then the stamps are of the older one, and nothing is said).
    let clean_stamps = |i: usize, n: usize| -> bool {
        let e0 = pending::due_epoch();
        let c = clean(i, n);
        c && (pending::due_epoch() != e0 || (i..i + n).step_by(64).all(|j| stamp_of(j) == e0 & 0xffff_ffff))
    };

    // A buffer's home and two texture addresses: A with a texture there, B with none yet.
    let buf = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 0x1000, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let tex = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 4, Height: 4, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let (buf_va, a_va, b_va) = (0x5c80_0000_0000usize, 0x5c00_0000_0000usize, 0x5c00_0010_0000usize);
    let cbuf = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf, D3D12_RESOURCE_STATE_GENERIC_READ);
    mem::set_home(buf_va, 0x1000, &real_resource(cbuf).unwrap(), 0);
    let texture = || real_resource(committed(dev, D3D12_HEAP_TYPE_DEFAULT, &tex, D3D12_RESOURCE_STATE_COMMON)).unwrap();
    let textures = [texture(), texture(), texture(), texture()];
    mem::set_home(a_va, 0x10000, &textures[0], 0);
    let buffer_view = |h: usize| {
        let d = CpuSrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 16, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
            },
            (buf_va + 0x100) as u64, 0x40, 0, 0,
        );
        call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const CpuSrvAt, usize), &D3D12_RESOURCE_DESC { Width: 256, ..buf }, &d, h);
    };
    let texture_view = |va: usize, h: usize| {
        let d = CpuSrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: tex.Format, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            },
            va as u64, 0, 0, 0,
        );
        call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const CpuSrvAt, usize), &tex, &d, h);
    };
    let copy = |from: usize, to: usize| unsafe { views::copy_record(from, 0, to, 0) };
    // Sources: 0 a buffer view, 1 a view over A's texture, 2 a view at B (null, kept, due).
    buffer_view(src(0));
    texture_view(a_va, src(1));
    texture_view(b_va, src(2));
    assert!(pending::noted(src(1)) && pending::kept(src(2)));

    // 1. Buffer views only: every range clean, its blocks stamped.
    for i in 0..256 {
        copy(src(0), slot(i));
    }
    assert!(by_slot(0, 256) && clean_stamps(0, 256), "a clean check stamps each block");

    // 2. A kept view that is not due leaves its range clean, and the stamp stands.
    let before = stamp_of(64);
    copy(src(1), slot(70));
    assert_eq!(kept(70), 1, "kept, not due");
    assert!(pending::noted(slot(70)));
    assert_eq!(stamp_of(64), before, "a store of a view that is not due leaves the block's stamp");
    assert!(clean(0, 256) && by_slot(0, 256), "a kept view that needs no remake: no walk");

    // 3. A draw over the table (4 named entries, 128 declared): nothing made again.
    let layout = {
        let views: String = (0..4).map(|e| format!("view\t1\t{e}\tsrv\traw\t0\t0\n")).collect();
        let bind = engine::parse(&format!("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\n{views}table\t1\t128\n")).unwrap();
        engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap().1
    };
    let mut st = engine::ListState::default();
    let mut draw = |table_at: usize| {
        st.table(1, slot(table_at) as u64);
        engine::test_fill_holes(&mut st, &layout);
    };
    draw(0);
    assert!(pending::noted(slot(70)) && clean(0, 256));

    // 4. The home at A changes between two draws: no store to slot 70, its view is due.
    mem::set_home(a_va, 0x10000, &textures[1], 0);
    assert!(pending::kept(slot(70)), "its texture's home changed");
    assert_ne!(stamp_of(64), pending::due_epoch() & 0xffff_ffff, "the epoch moved: the block's stamp is of another epoch");
    assert_eq!(kept(70), 1, "the byte is as stored until a check reads the block");
    assert!(!by_slot(0, 256) && !clean(0, 256), "the range holds a view that is due");
    assert_eq!(kept(70), 2, "the check found it");
    assert!(clean(0, 64) && clean(128, 128) && !clean(64, 64) && !clean(70, 1) && clean(71, 57), "only ranges holding the slot are walked");
    // The second draw (the same table, the same list) makes it again over the new texture.
    draw(0);
    assert!(pending::noted(slot(70)), "made again at the draw after the change");
    assert_eq!(kept(70), 1);
    assert!(by_slot(0, 256) && clean_stamps(0, 256), "clean again, the block stamped again");

    // 5. A copy from a source whose view is due (the persistent slot still names the old home)
    // is due at its store; the draw makes the ring's copy again.
    assert!(pending::kept(src(1)));
    copy(src(1), slot(71));
    assert_eq!(kept(71), 2, "due at the store");
    assert_eq!(stamp_of(64), 0, "a due view stored: the block's stamp cleared");
    assert!(!clean(0, 256) && !by_slot(0, 256));
    draw(0);
    assert!(pending::noted(slot(71)) && clean(0, 256) && by_slot(0, 256));

    // 6. One slot: due (a null view: no texture at B), resolved by a store, due again by a home
    // change, made again by the next draw.
    copy(src(2), slot(90));
    assert_eq!(kept(90), 2);
    assert!(!clean(0, 256) && !by_slot(0, 256));
    draw(0);
    assert!(pending::kept(slot(90)) && !clean(0, 256), "no texture at B yet: still due after a draw");
    texture_view(a_va, src(3));
    assert!(pending::noted(src(3)));
    copy(src(3), slot(90));
    assert_eq!(kept(90), 1, "resolved by the store of a view that is not due");
    assert!(by_slot(0, 256) && clean_stamps(0, 256), "the block is stamped again once no slot of it is due");
    mem::set_home(a_va, 0x10000, &textures[2], 0);
    assert!(pending::kept(slot(90)) && pending::kept(slot(70)) && pending::kept(slot(71)), "every view over A is due again");
    assert!(!clean(0, 256) && !by_slot(0, 256));
    draw(0);
    assert!(pending::noted(slot(90)) && pending::noted(slot(70)) && pending::noted(slot(71)), "all made again by the next draw");
    assert!(clean(0, 256) && by_slot(0, 256));
    // The texture arrives at B: a slot holding the null view is made over it at its draw.
    copy(src(2), slot(91));
    mem::set_home(b_va, 0x10000, &textures[3], 0);
    assert!(!clean(64, 64));
    draw(0);
    assert!(pending::noted(slot(91)), "the texture is there now: made over it");
    // Nothing in the span is due now.
    assert!(clean(0, 256) && by_slot(0, 256));

    // A named entry that is due is made again at the draw too (the named entries' span is read
    // whole first: it is not clean), and so is one never written (a null view of its own).
    mem::set_home(a_va, 0x10000, &textures[0], 0);
    copy(src(3), slot(2));
    assert!(pending::kept(slot(2)), "a named entry holding a view over the changed home");
    draw(0);
    assert!(pending::noted(slot(2)) && clean(0, 256) && by_slot(0, 256), "the named entry made again");

    // 7. Seeded steps on two spans in step: copies of each kind into the same random slots of
    // both, home changes at A now and then, draws over both. The first span's draws check by
    // span and by block; the second's look at every entry one by one (`TEST_FILL_BY_SLOT`, the
    // check as it was before blocks). After each step a random range of the first span answers
    // as its slots do one by one, and after each draw both spans hold due and made-again views
    // at the same slots: a view is made again at the same draw either way.
    let slot_y = |i: usize| ring + 32 * (FIRST + 512 + i);
    for i in 0..256 {
        copy(src(0), slot(i));
        copy(src(0), slot_y(i));
    }
    let mut st_y = engine::ListState::default();
    let mut draw_y = |table_at: usize| {
        engine::TEST_FILL_BY_SLOT.set(true);
        st_y.table(1, slot_y(table_at) as u64);
        engine::test_fill_holes(&mut st_y, &layout);
        engine::TEST_FILL_BY_SLOT.set(false);
    };
    let same = |step: usize| {
        for j in 0..256 {
            assert_eq!((pending::kept(slot(j)), pending::noted(slot(j))), (pending::kept(slot_y(j)), pending::noted(slot_y(j))), "step {step}: slot {j} by block and one by one");
        }
    };
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as usize % n
    };
    let mut home = 0usize;
    let (mut draws, mut remade) = (0usize, 0usize);
    for step in 0..3000 {
        match next(16) {
            k @ 0..=12 => {
                let from = src(match k {
                    0..=6 => 0,
                    7..=9 => 3,
                    10..=11 => 1,
                    _ => 2,
                });
                let i = next(256);
                copy(from, slot(i));
                copy(from, slot_y(i));
            }
            // A fresh view over A's texture now (a source that is not due).
            13 => texture_view(a_va, src(3)),
            14 if step % 5 == 0 => {
                home = (home + 1) % 3;
                mem::set_home(a_va, 0x10000, &textures[home], 0);
            }
            _ => {
                let t = next(128);
                let due = (t..t + 128).filter(|&j| pending::kept(slot(j))).count();
                draw(t);
                draw_y(t);
                draws += 1;
                remade += due - (t..t + 128).filter(|&j| pending::kept(slot(j))).count();
                same(step);
            }
        }
        let (i, n) = (next(256), 1 + next(200));
        let n = n.min(256 - i);
        assert_eq!(clean(i, n), by_slot(i, n), "step {step}: range [{i}, {}) by block and by slot", i + n);
        if step % 16 == 0 {
            same(step);
        }
    }
    same(3000);
    assert!(draws > 100 && remade > 100, "the steps drew {draws} times and made {remade} views again");
    mem::clear_home(a_va, 0x10000);
    mem::clear_home(b_va, 0x10000);
    mem::clear_home(buf_va, 0x1000);
    engine::TEST_ENGINE.set(false);
    let _ = call!(dev, 2, fn() -> u32,);
}

/// End-to-end verification of `VICTORY_DEPTH_ALIAS=1` (paired tier-2 aliasing heaps for
/// overlapping twinned depth textures and their single-plane colour UAV twins):
/// 1. Switch OFF (`false`) keeps depth parents and twins as separate committed resources (0 chunks).
/// 2. Switch ON (`true`) places 3 overlapping shapes (`128x128x6`, `512x512x1`, `256x256x3`) at
///    `va0` AND a disjoint neighbour (`512x512x1`) at `va1 = va0 + 0x90000` into ONE paired
///    depth+twin chunk (2 heaps total for 4 depth textures + 4 colour twins).
/// 3. Exercises the exact simultaneous multi-alias `Leave` batch (`UA -> SRV` on all 3 shapes at
///    `va0` in one `Barrier()` call) plus gameplay switches `A -> B -> C` (`SRV -> DSW`,
///    `ClearDepthStencilView`, `Enter` depth->twin copy, `ActivateTwin` via `UNDEFINED -> UA`,
///    and `Leave` twin->depth copy).
/// 4. Verifies exact R16_UNORM readback pixels on `A`, `B`, and untouched neighbour `va1`,
///    clean chunk teardown on resource release, and ZERO D3D12 debug-layer errors.
fn run_depth_alias_e2e(warp: bool) {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    let errors_before = debug_errors();
    if warp {
        use_warp();
    } else {
        WARP.store(false, Relaxed);
    }

    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();

    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    let mut alloc: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc).is_ok());
    let mut list: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc, std::ptr::null_mut(), &NO_IID, &mut list).is_ok());
    assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, D3D12_FENCE_FLAGS, *const GUID, *mut P) -> HRESULT, 0, D3D12_FENCE_FLAG_NONE, &NO_IID, &mut fence).is_ok());

    let run_list = |fval: u64| {
        assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
        call!(queue, 35, fn(u32, *const P, u64, u32), 1, &list, 0, 0);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, fval).is_ok());
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, fval, ev).is_ok());
        unsafe {
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }
        assert!(call!(alloc, 8, fn() -> HRESULT,).is_ok());
    };

    // Allocate 2 MiB of PC memory opened as an outer home so `dev_create_at` takes the in-place texture path.
    let mem_len = 2 << 20;
    let pc_ptr = unsafe { VirtualAlloc(None, mem_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
    assert!(!pc_ptr.is_null());
    let pc_va = pc_ptr as usize;
    assert_eq!(pc_va % 0x10000, 0);
    let pc_heap: ID3D12Heap = unsafe { dev12.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(pc_ptr as _) }.unwrap();
    let pc_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: mem_len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut pc_buf_opt: Option<ID3D12Resource> = None;
    unsafe { dev12.CreatePlacedResource(&pc_heap, 0, &pc_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut pc_buf_opt) }.unwrap();
    let pc_buf = pc_buf_opt.unwrap();
    mem::set_outer_home(pc_va, mem_len, &pc_buf, 0);

    let make_depth_desc = |w: u64, h: u32, slices: u16| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: h,
        DepthOrArraySize: slices,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let clear_val = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_D16_UNORM,
        Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 0.0, Stencil: 0 } },
    };

    // 1. Switch OFF: creates separate committed resources, 0 shared chunks.
    depth_alias::test_set_config(Some(false), true, 4 << 20);
    let (_, placed0, _, _) = depth_alias::test_stats();
    let mut off_obj: P = std::ptr::null_mut();
    let d_small = make_depth_desc(512, 512, 1);
    assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const D3D12_CLEAR_VALUE, *const GUID, *mut P) -> HRESULT, pc_va as u64, &d_small, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0, &clear_val, &NO_IID, &mut off_obj).is_ok());
    let off_twin = twin::of(real_of(off_obj) as usize).expect("committed twin created when switch OFF");
    assert!(!off_twin.aliased, "switch OFF must not mark twin aliased");
    let (_, placed_after_off, _, _) = depth_alias::test_stats();
    assert_eq!(placed_after_off, placed0, "switch OFF must not place on shared depth-alias heaps");
    call!(off_obj, 2, fn() -> u32,);

    // 2. Switch ON: place 3 overlapping shapes at `va0` + 1 disjoint neighbour at `va1 = va0 + 0x90000`.
    depth_alias::test_set_config(Some(true), true, 4 << 20);
    let va0 = pc_va as u64;
    let va1 = va0 + 0x90000;
    let d_a = make_depth_desc(128, 128, 6);
    let d_b = make_depth_desc(512, 512, 1);
    let d_c = make_depth_desc(256, 256, 3);
    let mut obj_a: P = std::ptr::null_mut();
    let mut obj_b: P = std::ptr::null_mut();
    let mut obj_c: P = std::ptr::null_mut();
    let mut obj_n: P = std::ptr::null_mut();
    for (va, desc, out) in [(va0, &d_a, &mut obj_a), (va0, &d_b, &mut obj_b), (va0, &d_c, &mut obj_c), (va1, &d_b, &mut obj_n)] {
        assert!(call!(dev, 133, fn(u64, *const D3D12_RESOURCE_DESC1, i32, *const D3D12_CLEAR_VALUE, *const GUID, *mut P) -> HRESULT, va, desc, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0, &clear_val, &NO_IID, out).is_ok());
    }
    let (chunks_on, placed_on, overlap_fb, _) = depth_alias::test_stats();
    assert_eq!(chunks_on, 1, "all 4 depth+twin pairs fit in 1 shared chunk pair");
    assert_eq!(placed_on, placed0 + 4, "all 4 depth+twin pairs placed on shared heaps");
    assert_eq!(overlap_fb, 0, "no overlap fallbacks on disjoint neighbour");
    for obj in [obj_a, obj_b, obj_c, obj_n] {
        assert!(twin::of(real_of(obj) as usize).expect("twin").aliased, "twin marked aliased");
    }

    // Create DSV heap for A (slice 0), B, C (slice 0), and neighbour N.
    let mut dsv_heap: P = std::ptr::null_mut();
    let dsv_hd = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 4, ..Default::default() };
    assert!(call!(dev, 14, fn(*const D3D12_DESCRIPTOR_HEAP_DESC, *const GUID, *mut P) -> HRESULT, &dsv_hd, &NO_IID, &mut dsv_heap).is_ok());
    let dsv_step = call!(dev, 15, fn(D3D12_DESCRIPTOR_HEAP_TYPE) -> u32, D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
    let dsv_base = call!(dsv_heap, 9, fn() -> usize,);
    let dsv_h = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_base + i * dsv_step };
    let dsv_2d = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D16_UNORM, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
    let dsv_arr = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D16_UNORM,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Flags: D3D12_DSV_FLAG_NONE,
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 1 } },
    };
    call!(dev, 21, fn(P, *const D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE), obj_a, &dsv_arr, dsv_h(0));
    call!(dev, 21, fn(P, *const D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE), obj_b, &dsv_2d, dsv_h(1));
    call!(dev, 21, fn(P, *const D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE), obj_c, &dsv_arr, dsv_h(2));
    call!(dev, 21, fn(P, *const D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE), obj_n, &dsv_2d, dsv_h(3));

    let word = |lo: i32, hi: i32| lo as u32 as u64 | (hi as u32 as u64) << 32;
    let tex_bar = |obj: P, lb: D3D12_BARRIER_LAYOUT, la: D3D12_BARRIER_LAYOUT, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS, sub: [u64; 3], flags: i32| -> [u64; 8] {
        [
            word(D3D12_BARRIER_SYNC_ALL.0, D3D12_BARRIER_SYNC_ALL.0),
            word(ab.0, aa.0),
            word(lb.0, la.0),
            obj as u64,
            sub[0],
            sub[1],
            sub[2],
            flags as u32 as u64,
        ]
    };
    let send_bars = |list: P, bs: &[[u64; 8]]| {
        let g = [1u64 | (bs.len() as u64) << 32, bs.as_ptr() as u64];
        call!(list, 146, fn(u32, *const [u64; 2]), 1, &g);
    };
    let all = [u32::MAX as u64, 0, 0];
    let slice_sub = |s: u32| [1u64 << 32, (s as u64) | (1u64 << 32), 1u64 << 32];

    let readback_r16 = |res: &ID3D12Resource, w: u32, h: u32, fval: u64| -> u16 {
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        let desc = unsafe { res.GetDesc() };
        unsafe { dev12.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb_opt: Option<ID3D12Resource> = None;
        unsafe {
            dev12
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_opt,
                )
                .unwrap();
        }
        let rb = rb_opt.unwrap();
        assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
        let l7: ID3D12GraphicsCommandList7 = unsafe { typed::<List>(list) }.cast().unwrap();
        // Copy from twin (in UNORDERED_ACCESS) via COMMON to readback buffer and return twin to UNORDERED_ACCESS.
        let b_in = [D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            LayoutAfter: D3D12_BARRIER_LAYOUT_COMMON,
            pResource: unsafe { std::mem::transmute_copy(res) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }];
        let b_out = [D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            LayoutBefore: D3D12_BARRIER_LAYOUT_COMMON,
            LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            pResource: unsafe { std::mem::transmute_copy(res) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }];
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&rb) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        unsafe {
            l7.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b_in.as_ptr() } }]);
            l7.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            l7.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b_out.as_ptr() } }]);
        }
        run_list(fval);
        let mut p: *mut c_void = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut p)).unwrap() };
        let row_pitch = fp.Footprint.RowPitch as usize;
        let sample = unsafe { *((p as *const u8).add((h as usize / 2) * row_pitch + (w as usize / 2) * 2) as *const u16) };
        unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        sample
    };

    // 3. Present-708 style simultaneous batch Leave (UA -> SRV) on A (6 slices), B (whole), C (3 slices), and N (whole).
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    let mut init_bars = Vec::new();
    for s in 0..6 {
        init_bars.push(tex_bar(obj_a, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, slice_sub(s), 0));
    }
    init_bars.push(tex_bar(obj_b, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, all, 0));
    for s in 0..3 {
        init_bars.push(tex_bar(obj_c, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, slice_sub(s), 0));
    }
    init_bars.push(tex_bar(obj_n, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, all, 0));
    send_bars(list, &init_bars);
    run_list(1);

    // 4. Write 0.5 into disjoint neighbour `N` (`va1`), and switch `va0` from C -> A (clear 0.75, Enter -> twin_A).
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    send_bars(list, &[
        tex_bar(obj_n, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, 0),
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, 0),
    ]);
    call!(list, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(3), D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, 0, std::ptr::null());
    call!(list, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(0), D3D12_CLEAR_FLAG_DEPTH, 0.75, 0, 0, std::ptr::null());
    send_bars(list, &[
        tex_bar(obj_n, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    run_list(2);

    let twin_a_res = twin::of(real_of(obj_a) as usize).unwrap().plane(0).unwrap().clone();
    let sample_a = readback_r16(&twin_a_res, 128, 128, 3);
    assert!((sample_a as i32 - 0xC000).abs() <= 2, "A depth 0.75 synced to aliased twin_A: got {sample_a:#x}");

    // 5. Switch `va0` from A -> B (clear 0.25, Enter -> twin_B), and verify C's ActivateTwin (UNDEFINED -> UA).
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, 0),
    ]);
    call!(list, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(1), D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, 0, std::ptr::null());
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    run_list(4);

    let twin_b_res = twin::of(real_of(obj_b) as usize).unwrap().plane(0).unwrap().clone();
    let sample_b = readback_r16(&twin_b_res, 512, 512, 5);
    assert!((sample_b as i32 - 0x4000).abs() <= 2, "B depth 0.25 synced to aliased twin_B: got {sample_b:#x}");

    // Verify disjoint neighbour `N` at `va1 = va0 + 0x90000` was completely untouched by A <-> B switches on `va0`!
    let twin_n_res = twin::of(real_of(obj_n) as usize).unwrap().plane(0).unwrap().clone();
    let sample_n = readback_r16(&twin_n_res, 512, 512, 6);
    assert!((sample_n as i32 - 0x8000).abs() <= 2, "disjoint neighbour N preserved 0.5: got {sample_n:#x}");

    // ActivateTwin path (`UNDEFINED -> UNORDERED_ACCESS`) on C after B owned the twin heap.
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    send_bars(list, &[
        tex_bar(obj_c, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0),
    ]);
    run_list(7);

    // 6. Out-of-order multi-threaded record vs submit + closed-list re-execution (RUN_TWICE):
    // Record List 2 (A: clear 0.75 + Enter -> twin_A) BEFORE recording List 1 (B: clear 0.25),
    // then submit List 1 -> List 2, and re-execute List 1 -> List 2 without resetting either list.
    let mut alloc1: P = std::ptr::null_mut();
    let mut alloc2: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc1).is_ok());
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc2).is_ok());
    let mut list1: P = std::ptr::null_mut();
    let mut list2: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc1, std::ptr::null_mut(), &NO_IID, &mut list1).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc2, std::ptr::null_mut(), &NO_IID, &mut list2).is_ok());

    // Record List 2 FIRST (touches A while C currently owns the heap).
    send_bars(list2, &[
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, 0),
    ]);
    call!(list2, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(0), D3D12_CLEAR_FLAG_DEPTH, 0.75, 0, 0, std::ptr::null());
    send_bars(list2, &[
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    assert!(call!(list2, 9, fn() -> HRESULT,).is_ok());

    // Record List 1 SECOND (touches B).
    send_bars(list1, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, 0),
    ]);
    call!(list1, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(1), D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, 0, std::ptr::null());
    send_bars(list1, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());

    let submit_and_wait = |q: P, l: P, f: P, fval: u64| {
        call!(q, 35, fn(u32, *const P, u64, u32), 1, &l, 0, 0);
        assert!(call!(q, 16, fn(P, u64) -> HRESULT, f, fval).is_ok());
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        assert!(call!(f, 9, fn(u64, HANDLE) -> HRESULT, fval, ev).is_ok());
        unsafe {
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }
    };

    // Submit List 1 (B) then List 2 (A): List 2 must still receive submit-time UNDEFINED+DISCARD!
    let (_, _, _, reinits_before_ooo) = depth_alias::test_stats();
    submit_and_wait(queue, list1, fence, 8);
    submit_and_wait(queue, list2, fence, 9);
    let (_, _, _, reinits_after_ooo) = depth_alias::test_stats();
    assert!(reinits_after_ooo >= reinits_before_ooo + 2, "out-of-order submit must re-init both B and A ({reinits_before_ooo} -> {reinits_after_ooo})");
    let sample_a_ooo = readback_r16(&twin_a_res, 128, 128, 10);
    assert!((sample_a_ooo as i32 - 0xC000).abs() <= 2, "out-of-order A depth 0.75: got {sample_a_ooo:#x}");

    // Re-execute closed List 1 (B) then closed List 2 (A) WITHOUT reset (RUN_TWICE)!
    submit_and_wait(queue, list1, fence, 11);
    submit_and_wait(queue, list2, fence, 12);
    let (_, _, _, reinits_after_rerun) = depth_alias::test_stats();
    assert!(reinits_after_rerun >= reinits_after_ooo + 2, "closed-list rerun must re-init again ({reinits_after_ooo} -> {reinits_after_rerun})");
    let sample_a_rerun = readback_r16(&twin_a_res, 128, 128, 13);
    assert!((sample_a_rerun as i32 - 0xC000).abs() <= 2, "rerun A depth 0.75: got {sample_a_rerun:#x}");

    // 7. Held-queue aliasing re-init: queue waits on an unreached fence when submitting B;
    // Stage 1 UNDEFINED+DISCARD + Stage 2 must STILL fire (never skipped by `held`).
    let hold_fence_real: ID3D12Fence = unsafe { dev12.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    wait_before_next_submits(&hold_fence_real, 1);
    let (_, _, _, reinits_before_held) = depth_alias::test_stats();
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &list1, 0, 0);
    assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, 14).is_ok());
    // Release the hold fence on CPU so GPU runs List 1.
    unsafe { hold_fence_real.Signal(1) }.unwrap();
    let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, 14, ev).is_ok());
    unsafe {
        WaitForSingleObject(ev, INFINITE);
        let _ = CloseHandle(ev);
    }
    let (_, _, _, reinits_after_held) = depth_alias::test_stats();
    assert!(reinits_after_held >= reinits_before_held + 1, "held-queue submit must STILL re-init evicted B ({reinits_before_held} -> {reinits_after_held})");
    let sample_b_held = readback_r16(&twin_b_res, 512, 512, 15);
    assert!((sample_b_held as i32 - 0x4000).abs() <= 2, "held-queue B depth 0.25: got {sample_b_held:#x}");

    // 8. Cross-queue compute queue touching evicted depth A (SRV) -> runs Stage 1+2 via `across()`
    // waiting on evicted B's queue stamp; then Direct clears B with NO barrier in the list
    // (`ClearDepthStencilView` alias tracking) + copies B -> N via slot 86 (`list_copy_resource_86`).
    let mut c_queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[2u32, 0, 0, 1], &NO_IID, &mut c_queue).is_ok());
    let mut c_alloc: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_COMPUTE, &NO_IID, &mut c_alloc).is_ok());
    let mut c_list: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[2u32, 0, 0, 0], c_alloc, std::ptr::null_mut(), &NO_IID, &mut c_list).is_ok());
    let mut c_fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, D3D12_FENCE_FLAGS, *const GUID, *mut P) -> HRESULT, 0, D3D12_FENCE_FLAG_NONE, &NO_IID, &mut c_fence).is_ok());

    send_bars(c_list, &[
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, all, 0),
    ]);
    assert!(call!(c_list, 9, fn() -> HRESULT,).is_ok());
    submit_and_wait(c_queue, c_list, c_fence, 1);

    // Now A owns the depth heap (left by compute queue). Clear B directly on Direct with NO
    // preceding barrier in the list -> `ClearDepthStencilView` alias hook must re-init B -> DSW!
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    call!(list, 51, fn(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8, u32, *const RECT), dsv_h(1), D3D12_CLEAR_FLAG_DEPTH, 0.625, 0, 0, std::ptr::null());
    // Copy B -> N via slot 86 (`CopyResource` with flags word) after moving B to COPY_SOURCE and N to COPY_DEST.
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_COPY_SOURCE, all, 0),
        tex_bar(obj_n, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST, all, 0),
    ]);
    call!(list, 86, fn(P, P, u32), obj_n, obj_b, 0);
    send_bars(list, &[
        tex_bar(obj_n, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    run_list(16);
    let sample_n_copy = readback_r16(&twin_n_res, 512, 512, 17);
    assert!((sample_n_copy as i32 - 0xA000).abs() <= 2, "barrier-free ClearDSV (0.625) + slot-86 CopyResource B->N: got {sample_n_copy:#x}");

    // 8b. Cross-queue `!has_across` eviction + `already_reinit == true` global-flush test:
    // Compute queue activates A's twin (`UNDEFINED -> UNORDERED_ACCESS`, `Op::ActivateTwin`,
    // `has_across == false` on compute!), then Direct activates B's twin (`Op::Inside`) and
    // B's depth (`UNDEFINED -> DSW (DISCARD)`, `already_reinit == true`): both must emit
    // `GLOBAL_FLUSHES` and cross-queue `wait_fences` (`CROSS_QUEUE_WAITS`) with 0 debug errors.
    let gf0 = depth_alias::GLOBAL_FLUSHES.get();
    let cqw0 = depth_alias::CROSS_QUEUE_WAITS.get();
    // Submit A on compute (leave it in flight briefly or signal without CPU wait so STAMPS is uncompleted).
    assert!(call!(c_alloc, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(c_list, 10, fn(P, P) -> HRESULT, c_alloc, std::ptr::null_mut()).is_ok());
    send_bars(c_list, &[
        tex_bar(obj_a, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    assert!(call!(c_list, 9, fn() -> HRESULT,).is_ok());
    // Hold `c_queue` behind an unsignalled fence briefly so `c_queue`'s stamp stays incomplete
    // when Direct submits `obj_b`, deterministically exercising `Fix::wait_fences`!
    let hold_c: ID3D12Fence = unsafe { dev12.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let cq_real = unsafe { typed::<ID3D12CommandQueue>(c_queue) };
    unsafe { cq_real.Wait(&hold_c, 1) }.unwrap();
    call!(c_queue, 35, fn(u32, *const P, u64, u32), 1, &c_list, 0, 0);
    assert!(call!(c_queue, 16, fn(P, u64) -> HRESULT, c_fence, 2).is_ok());

    // Direct activates B's depth via `already_reinit == true` (`UNDEFINED -> DSW (DISCARD)`),
    // enters B's twin (`Op::Enter`), and hits `Op::Inside` (`UA -> UA`) while `c_queue`'s stamp
    // on A+twin_A is still pending!
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, all, D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0),
    ]);
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    send_bars(list, &[
        tex_bar(obj_b, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, all, 0),
    ]);
    assert!(call!(list, 9, fn() -> HRESULT,).is_ok());
    call!(queue, 35, fn(u32, *const P, u64, u32), 1, &list, 0, 0);
    assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, 19).is_ok());
    // Release `c_queue` and wait for both queues to drain cleanly (verifying deadlock-free ordering).
    unsafe { hold_c.Signal(1) }.unwrap();
    let ev_c = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(c_fence, 9, fn(u64, HANDLE) -> HRESULT, 2, ev_c).is_ok());
    unsafe { WaitForSingleObject(ev_c, INFINITE); let _ = CloseHandle(ev_c); }
    let ev_d = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, 19, ev_d).is_ok());
    unsafe { WaitForSingleObject(ev_d, INFINITE); let _ = CloseHandle(ev_d); }
    drop(hold_c);
    assert!(depth_alias::GLOBAL_FLUSHES.get() >= gf0 + 2, "global cache-flush barrier must fire on both compute and direct alias activations ({gf0} -> {})", depth_alias::GLOBAL_FLUSHES.get());
    assert!(depth_alias::CROSS_QUEUE_WAITS.get() >= cqw0 + 1, "cross-queue wait_fences must fire when Direct evicts compute-owned sibling without has_across ({cqw0} -> {})", depth_alias::CROSS_QUEUE_WAITS.get());

    // 9. Teardown: releasing resources defers unregistering while an open list holds references,
    // then reclaims the empty chunk cleanly once submitted and drained on gfx-dropper.
    drop(twin_a_res);
    drop(twin_b_res);
    drop(twin_n_res);
    // Reset `list1`/`list2` so their `reruns` hold drops cleanly, open `list` to verify deferred teardown!
    assert!(call!(alloc1, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(list1, 10, fn(P, P) -> HRESULT, alloc1, std::ptr::null_mut()).is_ok());
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());
    assert!(call!(alloc2, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(list2, 10, fn(P, P) -> HRESULT, alloc2, std::ptr::null_mut()).is_ok());
    assert!(call!(list2, 9, fn() -> HRESULT,).is_ok());
    assert!(call!(list, 10, fn(P, P) -> HRESULT, alloc, std::ptr::null_mut()).is_ok());
    // Touch `list` so it is in `OPEN_LISTS`, holding deferred releases until submitted.
    send_bars(list, &[
        tex_bar(obj_n, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COMMON, all, 0),
    ]);
    for obj in [obj_a, obj_b, obj_c, obj_n] {
        call!(obj, 2, fn() -> u32,);
    }
    let (chunks_while_open, _, _, _) = depth_alias::test_stats();
    assert_eq!(chunks_while_open, 1, "deferred release must keep chunk/spans alive while open list still holds them");
    run_list(20);
    drain();
    flush_dropper();
    let (chunks_after, _, _, reinits) = depth_alias::test_stats();
    assert_eq!(chunks_after, 0, "releasing all placed depth+twin pairs reclaims empty chunk after GPU drain");
    assert!(reinits >= 8, "aliasing re-initialisations fired across switches, OOO, reruns, held & cross-queue ({reinits})");

    depth_alias::test_set_config(None, false, 0);
    call!(c_list, 2, fn() -> u32,);
    call!(c_alloc, 2, fn() -> u32,);
    call!(c_fence, 2, fn() -> u32,);
    call!(c_queue, 2, fn() -> u32,);
    drop(hold_fence_real);
    call!(list1, 2, fn() -> u32,);
    call!(list2, 2, fn() -> u32,);
    call!(alloc1, 2, fn() -> u32,);
    call!(alloc2, 2, fn() -> u32,);
    call!(dsv_heap, 2, fn() -> u32,);
    call!(list, 2, fn() -> u32,);
    call!(alloc, 2, fn() -> u32,);
    call!(fence, 2, fn() -> u32,);
    call!(queue, 2, fn() -> u32,);
    mem::clear_outer_home(pc_va);
    drop(pc_buf);
    drop(pc_heap);
    unsafe { let _ = VirtualFree(pc_ptr as _, 0, MEM_RELEASE); }

    assert_eq!(debug_errors(), errors_before, "depth_alias E2E produced D3D12 debug errors: {:?}", d3d_ledger::rows_with(""));
}

#[test]
fn depth_alias_shared_parents_and_twins_on_warp() {
    run_depth_alias_e2e(true);
}

/// Hardware validation of `VICTORY_DEPTH_ALIAS=1` on the local GPU with D3D12 debug layer.
/// `$env:VICTORY_D3D12_ADAPTER='1'; cargo test --profile diag --offline -p gfx --lib depth_alias_shared_parents_and_twins_on_card -- --ignored --nocapture`
#[test]
#[ignore]
fn depth_alias_shared_parents_and_twins_on_card() {
    run_depth_alias_e2e(false);
}

/// Phase 2C (`VICTORY_DESC_ALIAS=on|shadow`): end-to-end WARP test covering:
/// 1. `persistent -> ring` zero-copy `SLOT_TABLE[REMAP]` aliasing, COW overwrite preservation,
///    and 3-present quarantine before reuse.
/// 2. `cpu_heap -> ring` zero-copy aliasing and `{cpu_heap, persistent} -> {persistent, cpu_heap}`
///    refcounted COW slot sharing (retiring only when the final owner drops its ref).
/// 3. `remake_pending` on an aliased ring slot redirecting to its own ring host slot without
///    mutating the aliased immutable COW source slot.
/// 4. `VICTORY_DESC_ALIAS=shadow` validation (0 mismatches) and `VICTORY_SLOT_TRUTH` validation
///    proving 0 `SERIAL_OFF`/`HOME_OFF`/`TABLE_OFF`/`LATER_OFF` even when sources are overwritten
///    before submission (including typed buffers using shared immutable raw twins).
#[test]
fn cow_descriptor_aliasing_persistent_cpu_heap_and_quarantine_on_warp() {
    use views::{truth, DescAliasMode, SharedTwinMode};
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    engine::TEST_ENGINE.set(true);
    let prev_mode = views::test_set_desc_alias_mode(DescAliasMode::On);
    let prev_st = views::test_set_shared_twin_mode(SharedTwinMode::On);
    let errors_before = debug_errors();

    let vm: unsafe extern "system" fn(*const u32) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12ConfigureVirtualMemoryX").unwrap().addr) };
    assert!(unsafe { vm([0u32; 4].as_ptr()) }.is_ok());
    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT = unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let params = [0u8; 0x40];
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), params.as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();
    let (table, ring, _) = view_table(dev);
    let v = views::get().unwrap();
    let persist = |k: usize| table + 32 * (30_000 + k);
    let rslot = |k: usize| ring + 32 * (30_000 + k);

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1 << 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let (va_a, va_b) = (0x5700_0000_0000usize, 0x5700_0010_0000usize);
    let res_a = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc, D3D12_RESOURCE_STATE_GENERIC_READ);
    let res_b = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc, D3D12_RESOURCE_STATE_GENERIC_READ);
    mem::set_home(va_a, 1 << 16, &real_resource(res_a).unwrap(), 0);
    mem::set_home(va_b, 1 << 16, &real_resource(res_b).unwrap(), 0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SrvAt(D3D12_SHADER_RESOURCE_VIEW_DESC, u64, u32, u64, u32);
    let make_raw_at = |va: usize, n_words: u32, h: usize| {
        let d = SrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n_words, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            },
            va as u64,
            0x40,
            0,
            0,
        );
        call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &D3D12_RESOURCE_DESC { Width: n_words as u64 * 4, ..buf_desc }, &d, h);
    };
    let make_typed_at = |va: usize, n_elems: u32, h: usize| {
        let d = SrvAt(
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n_elems, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
                },
            },
            va as u64,
            0x40,
            0,
            0,
        );
        call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &D3D12_RESOURCE_DESC { Width: n_elems as u64 * 4, ..buf_desc }, &d, h);
    };

    let mut cpu_heap: P = std::ptr::null_mut();
    assert!(call!(dev, 14, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 16, 0, 0], &NO_IID, &mut cpu_heap).is_ok());
    let cpu0 = call!(cpu_heap, 9, fn() -> usize,);
    let cslot = |k: usize| cpu0 + k * 32;

    // Drain any previously retired COW slots from earlier tests in this process by advancing presents.
    views::TEST_PRESENTS.fetch_add(4, std::sync::atomic::Ordering::Relaxed);
    for k in 0..8 {
        make_raw_at(va_a, 16, persist(100 + k));
    }

    // 1. Persistent -> Ring aliasing + COW overwrite + 3-present quarantine.
    let (ph0, hh0, rh0, alloc0, ret0, _, _, _) = views::test_desc_alias_counters();
    make_raw_at(va_a + 4, 16, persist(0)); // 4 bytes off 16-byte line -> remainder = 4
    let hs1 = engine::slot_entries(v.game_slot(persist(0)).unwrap()).unwrap().0;
    assert_eq!(views::remainder(persist(0)), 4);
    unsafe { views::copy_descriptor(rslot(0), persist(0)) };
    let (ph1, _, _, alloc1, _, _, _, _) = views::test_desc_alias_counters();
    assert_eq!(ph1, ph0 + 1, "persistent -> ring must hit COW alias fast path");
    assert_eq!(alloc1, alloc0 + 1, "persistent create allocates 1 COW slot");
    assert_eq!(engine::slot_entries(v.game_slot(rslot(0)).unwrap()).unwrap().0, hs1, "ring slot aliases persistent COW host slot");
    assert_eq!(views::written(rslot(0)), Some(true));
    assert_eq!(views::holds_own(rslot(0)), Some(true));
    assert_eq!(views::remainder(rslot(0)), 4, "aliased ring slot reads source remainder");
    assert_eq!(views::address(rslot(0)), (va_a + 4) as u64);

    // Overwrite `persist(0)`: must allocate fresh `hs2 != hs1`, retire `hs1`, and leave `rslot(0)` intact.
    make_raw_at(va_b, 32, persist(0));
    let hs2 = engine::slot_entries(v.game_slot(persist(0)).unwrap()).unwrap().0;
    assert_ne!(hs2, hs1, "overwriting persistent slot must COW to a new host slot");
    assert_eq!(engine::slot_entries(v.game_slot(rslot(0)).unwrap()).unwrap().0, hs1, "aliased ring slot keeps old immutable hs1");
    assert_eq!(views::remainder(rslot(0)), 4, "old immutable hs1 remainder untouched");
    assert_eq!(views::remainder(persist(0)), 0, "new hs2 remainder updated");
    let (_, _, _, _, ret1, _, _, _) = views::test_desc_alias_counters();
    assert_eq!(ret1, ret0 + 1, "overwritten hs1 retired into quarantine");

    // Must not reuse `hs1` within < 3 presents, then must reuse `hs1` 3 presents later.
    make_raw_at(va_b, 16, persist(1));
    let hs3 = engine::slot_entries(v.game_slot(persist(1)).unwrap()).unwrap().0;
    assert_ne!(hs3, hs1, "quarantined hs1 must not be reused before SPARE_AFTER presents");
    views::TEST_PRESENTS.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
    make_raw_at(va_b, 16, persist(2));
    let hs4 = engine::slot_entries(v.game_slot(persist(2)).unwrap()).unwrap().0;
    assert_eq!(hs4, hs1, "quarantined hs1 reused 3 presents later");

    // 2. CPU-only heap -> Ring aliasing + refcount sharing across persistent & cpu_heap copies.
    make_raw_at(va_a + 8, 24, cslot(0));
    unsafe { views::copy_descriptor(rslot(1), cslot(0)) };
    let (_, hh1, _, _, _, _, _, _) = views::test_desc_alias_counters();
    assert_eq!(hh1, hh0 + 1, "cpu_heap -> ring must hit COW alias fast path");
    let chs1 = engine::slot_entries(v.game_slot(rslot(1)).unwrap()).unwrap().0;
    assert_eq!(views::remainder(rslot(1)), 8);

    // Refcount share: cslot(0) -> persist(3) -> persist(4), and cslot(0) -> cslot(1) via API copy.
    unsafe { views::copy_descriptor(persist(3), cslot(0)) };
    unsafe { views::copy_descriptor(persist(4), persist(3)) };
    let ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    call!(dev, 24, fn(u32, usize, usize, D3D12_DESCRIPTOR_HEAP_TYPE), 1, cslot(1), cslot(0), ty);
    let (_, _, rh1, _, ret_before_drop, _, _, _) = views::test_desc_alias_counters();
    assert_eq!(rh1, rh0 + 3, "cpu->persist, persist->persist, and cpu->cpu must refcount-alias");
    assert_eq!(engine::slot_entries(v.game_slot(persist(3)).unwrap()).unwrap().0, chs1);
    assert_eq!(engine::slot_entries(v.game_slot(persist(4)).unwrap()).unwrap().0, chs1);
    assert_eq!(views::holds_own(persist(3)), Some(true));
    assert_eq!(views::holds_own(persist(4)), Some(true));

    // Overwriting 3 of 4 owners must NOT retire `chs1`; overwriting the 4th MUST retire `chs1`.
    make_raw_at(va_b, 16, cslot(0));
    make_raw_at(va_b, 16, persist(3));
    make_raw_at(va_b, 16, persist(4));
    assert_eq!(views::test_desc_alias_counters().4, ret_before_drop, "chs1 stays live while cslot(1) holds last ref");
    make_raw_at(va_b, 16, cslot(1));
    assert_eq!(views::test_desc_alias_counters().4, ret_before_drop + 1, "chs1 retired once final strong owner dropped");

    // 3. `remake_pending` on an aliased ring slot writes into `in_ring(ds)` without mutating `shs`.
    let tex_va = 0x5700_0020_0000usize;
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let tex_srv = SrvAt(
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        },
        tex_va as u64,
        0x40,
        0,
        0,
    );
    call!(dev, 70, fn(*const D3D12_RESOURCE_DESC, *const SrvAt, usize), &tex_desc, &tex_srv, persist(5));
    let hs_null = engine::slot_entries(v.game_slot(persist(5)).unwrap()).unwrap().0;
    unsafe { views::copy_descriptor(rslot(2), persist(5)) };
    assert_eq!(engine::slot_entries(v.game_slot(rslot(2)).unwrap()).unwrap().0, hs_null);
    let tex_res = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc, D3D12_RESOURCE_STATE_COMMON);
    mem::set_home(tex_va, 64 * 64 * 4, &real_resource(tex_res).unwrap(), 0);
    assert!(remake_pending(rslot(2), host::meter::presents() + 100), "aliased pending ring slot remade once texture arrives");
    let remade_hs = engine::slot_entries(v.game_slot(rslot(2)).unwrap()).unwrap().0;
    assert_ne!(remade_hs, hs_null, "remade ring slot redirects to its own ring host slot");
    assert_eq!(engine::slot_entries(v.game_slot(persist(5)).unwrap()).unwrap().0, hs_null, "persistent source COW slot untouched");

    // 4. Shadow mode verification (0 mismatches).
    views::test_set_desc_alias_mode(DescAliasMode::Shadow);
    let (_, _, _, _, _, _, sc0, sm0) = views::test_desc_alias_counters();
    make_raw_at(va_a + 12, 16, persist(6));
    make_raw_at(va_b + 4, 16, cslot(2));
    unsafe {
        views::copy_descriptor(rslot(3), persist(6));
        views::copy_descriptor(rslot(4), cslot(2));
    }
    let (_, _, _, _, _, _, sc1, sm1) = views::test_desc_alias_counters();
    assert_eq!(sc1, sc0 + 2, "shadow mode validated both persistent->ring and cpu_heap->ring");
    assert_eq!(sm1, sm0, "shadow mode must have zero mismatches");

    // 5. `VICTORY_SLOT_TRUTH` with `DescAliasMode::On` + `SharedTwinMode::On`, including
    // overwriting persistent & cpu_heap sources BEFORE submission!
    views::test_set_desc_alias_mode(DescAliasMode::On);
    truth::TEST_ON.with(|t| t.set(true));
    truth::reset(77);
    make_raw_at(va_a + 0x100, 64, persist(7));
    make_typed_at(va_b + 0x200, 32, cslot(3));
    unsafe {
        views::copy_descriptor(rslot(10), persist(7));
        views::copy_descriptor(rslot(11), cslot(3));
    }
    let bind = engine::parse("stage\tCs\nuser_dwords\t1\nuser\t0\t1\tTable\t0\nview\t1\t0\tsrv\traw\t0\t0\nview\t1\t1\tsrv\traw\t0\t0\n").unwrap();
    let (rs, layout) = engine::root_signature(&dev12, &[(D3D12_SHADER_VISIBILITY_ALL, &bind)]).unwrap();
    let mut st = engine::ListState::default();
    st.list = 77;
    st.table(1, rslot(10) as u64);
    let n0 = [truth::CHECKED.get(), truth::SERIAL_OFF.get(), truth::HOME_OFF.get(), truth::TABLE_OFF.get(), truth::LATER_OFF.get()];
    engine::before_draw(&mut st, &rs, &layout);
    // Immediately overwrite BOTH sources before list submission — COW must keep in-flight slots valid!
    make_raw_at(va_b, 16, persist(7));
    make_raw_at(va_a, 16, cslot(3));
    truth::submitted(77);
    let n1 = [truth::CHECKED.get(), truth::SERIAL_OFF.get(), truth::HOME_OFF.get(), truth::TABLE_OFF.get(), truth::LATER_OFF.get()];
    assert_eq!(
        [n1[0] - n0[0], n1[1] - n0[1], n1[2] - n0[2], n1[3] - n0[3], n1[4] - n0[4]],
        [2, 0, 0, 0, 0],
        "slot truth must pass with 0 serial/home/table/later errors even after overwriting aliased sources before submission"
    );

    truth::TEST_ON.with(|t| t.set(false));
    views::test_set_shared_twin_mode(prev_st);
    views::test_set_desc_alias_mode(prev_mode);
    engine::TEST_ENGINE.set(false);
    assert_eq!(debug_errors(), errors_before, "COW descriptor aliasing produced D3D12 debug errors");
}

/// Index-buffer state tracking across a shared single-resource pool (`GPU_UPLOAD` write-only pool):
/// 1. `CopyBufferRegion(pool)` -> `IASetIndexBuffer(pool)` -> `DrawIndexedInstanced` ->
///    `CopyBufferRegion(pool)` -> `DrawIndexedInstanced` (without rebinding IB) must emit transitions
///    cleanly with 0 D3D12 debug errors 538/527.
/// 2. `IASetIndexBuffer(pool)` WITHOUT drawing followed by `CopyBufferRegion(pool)` must NOT
///    fabricate an `INDEX_BUFFER` promotion (0 error 527).
/// 3. Two lists submitted in one `ExecuteCommandLists` batch — List A draws indexed from `pool`
///    (promoting it to `INDEX_BUFFER` and leaving it in `LEFT_READ`), List B writes `pool` — must
///    split the submission via `states::joins` so List B starts in `COMMON` (0 error 527).
#[test]
fn ia_index_buffer_draw_transitions_and_batch_split_on_warp() {
    use windows::core::s;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST;

    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let errors_before = debug_errors();

    let create: unsafe extern "system" fn(P, *const c_void, *const GUID, *mut P) -> HRESULT =
        unsafe { transmute(exports().iter().find(|e| e.name == "D3D12XboxCreateDevice").unwrap().addr) };
    let mut dev: P = std::ptr::null_mut();
    assert!(unsafe { create(std::ptr::null_mut(), [0u8; 0x40].as_ptr() as _, &NO_IID, &mut dev) }.is_ok());
    let dev12 = device().unwrap();

    // Minimal graphics PSO + empty root signature for real DrawIndexedInstanced on WARP.
    let mut rs_blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC::default();
    unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut rs_blob, None) }.unwrap();
    let rs_blob = rs_blob.unwrap();
    let rs: ID3D12RootSignature = unsafe {
        dev12.CreateRootSignature(0, std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize()))
    }
    .unwrap();
    let mut vs_blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
    let vs_src = "float4 main() : SV_Position { return float4(0, 0, 0, 1); }";
    unsafe { D3DCompile(vs_src.as_ptr() as _, vs_src.len(), s!("ib-test"), None, None, s!("main"), s!("vs_5_0"), 0, 0, &mut vs_blob, None) }.unwrap();
    let vs_blob = vs_blob.unwrap();
    let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&rs) },
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: unsafe { vs_blob.GetBufferPointer() }, BytecodeLength: unsafe { vs_blob.GetBufferSize() } },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { dev12.CreateGraphicsPipelineState(&pso_desc) }.unwrap();

    let mut queue: P = std::ptr::null_mut();
    assert!(call!(dev, 8, fn(*const [u32; 4], *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 1], &NO_IID, &mut queue).is_ok());
    let mut alloc1: P = std::ptr::null_mut();
    let mut alloc2: P = std::ptr::null_mut();
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc1).is_ok());
    assert!(call!(dev, 9, fn(D3D12_COMMAND_LIST_TYPE, *const GUID, *mut P) -> HRESULT, D3D12_COMMAND_LIST_TYPE_DIRECT, &NO_IID, &mut alloc2).is_ok());
    let mut list1: P = std::ptr::null_mut();
    let mut list2: P = std::ptr::null_mut();
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc1, std::ptr::null_mut(), &NO_IID, &mut list1).is_ok());
    assert!(call!(dev, 73, fn(*const [u32; 4], P, P, *const GUID, *mut P) -> HRESULT, &[0u32, 0, 0, 0], alloc2, std::ptr::null_mut(), &NO_IID, &mut list2).is_ok());
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());
    assert!(call!(list2, 9, fn() -> HRESULT,).is_ok());
    let mut fence: P = std::ptr::null_mut();
    assert!(call!(dev, 36, fn(u64, D3D12_FENCE_FLAGS, *const GUID, *mut P) -> HRESULT, 0, D3D12_FENCE_FLAG_NONE, &NO_IID, &mut fence).is_ok());

    let submit_and_wait = |lists: &[P], fval: u64| {
        call!(queue, 35, fn(u32, *const P, u64, u32), lists.len() as u32, lists.as_ptr(), 0, 0);
        assert!(call!(queue, 16, fn(P, u64) -> HRESULT, fence, fval).is_ok());
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        assert!(call!(fence, 9, fn(u64, HANDLE) -> HRESULT, fval, ev).is_ok());
        unsafe {
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }
    };
    let prep_draw = |list: P| {
        let raw = real_of(list);
        let l = unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&raw) }.unwrap();
        unsafe {
            l.SetGraphicsRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[RECT { right: 1, bottom: 1, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
        }
    };

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 0x10000,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let src = committed(dev, D3D12_HEAP_TYPE_UPLOAD, &D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buf_desc }, D3D12_RESOURCE_STATE_GENERIC_READ);
    let pool = committed(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc, D3D12_RESOURCE_STATE_COMMON);
    let pool_va = 0x5c00_0000_0000u64;
    let pool_real = real_resource(pool).unwrap();
    mem::set_home(pool_va as usize, 0x10000, &pool_real, 0);
    let ibv = D3D12_INDEX_BUFFER_VIEW { BufferLocation: pool_va + 0x1000, SizeInBytes: 64, Format: DXGI_FORMAT_R16_UINT };

    // Case 1: CopyBufferRegion -> IASetIndexBuffer -> DrawIndexed -> CopyBufferRegion -> DrawIndexed (same IB, not rebound).
    assert!(call!(list1, 10, fn(P, P) -> HRESULT, alloc1, std::ptr::null_mut()).is_ok());
    prep_draw(list1);
    call!(list1, 15, fn(P, u64, P, u64, u64), pool, 0, src, 0, 256);
    call!(list1, 47, fn(*const D3D12_INDEX_BUFFER_VIEW), &ibv as *const _);
    call!(list1, 13, fn(u32, u32, u32, i32, u32), 3, 1, 0, 0, 0);
    call!(list1, 15, fn(P, u64, P, u64, u64), pool, 0x400, src, 0, 256);
    call!(list1, 13, fn(u32, u32, u32, i32, u32), 3, 1, 0, 0, 0);
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());
    submit_and_wait(&[list1], 1);
    assert!(call!(alloc1, 8, fn() -> HRESULT,).is_ok());

    // Case 2: IASetIndexBuffer WITHOUT drawing -> CopyBufferRegion (must stay in COMMON, no bogus INDEX_BUFFER -> COPY_DEST barrier).
    assert!(call!(list1, 10, fn(P, P) -> HRESULT, alloc1, std::ptr::null_mut()).is_ok());
    call!(list1, 47, fn(*const D3D12_INDEX_BUFFER_VIEW), &ibv as *const _);
    call!(list1, 15, fn(P, u64, P, u64, u64), pool, 0x800, src, 0, 256);
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());
    submit_and_wait(&[list1], 2);
    assert!(call!(alloc1, 8, fn() -> HRESULT,).is_ok());

    // Case 3: Batch of 2 lists — list1 promotes pool via DrawIndexed (LEFT_READ), list2 writes pool via CopyBufferRegion.
    let cuts_before = states::counts()[6];
    assert!(call!(list1, 10, fn(P, P) -> HRESULT, alloc1, std::ptr::null_mut()).is_ok());
    prep_draw(list1);
    call!(list1, 47, fn(*const D3D12_INDEX_BUFFER_VIEW), &ibv as *const _);
    call!(list1, 13, fn(u32, u32, u32, i32, u32), 3, 1, 0, 0, 0);
    assert!(call!(list1, 9, fn() -> HRESULT,).is_ok());

    assert!(call!(list2, 10, fn(P, P) -> HRESULT, alloc2, std::ptr::null_mut()).is_ok());
    call!(list2, 15, fn(P, u64, P, u64, u64), pool, 0xC00, src, 0, 256);
    assert!(call!(list2, 9, fn() -> HRESULT,).is_ok());

    submit_and_wait(&[list1, list2], 3);
    assert!(call!(alloc1, 8, fn() -> HRESULT,).is_ok());
    assert!(call!(alloc2, 8, fn() -> HRESULT,).is_ok());
    assert!(states::counts()[6] > cuts_before, "states::joins must split the batch between index-read list1 and copy-dest list2");

    mem::clear_home(pool_va as usize, 0x10000);
    for o in [pool, src, list1, list2, alloc1, alloc2, fence, queue] {
        call!(o, 2, fn() -> u32,);
    }
    assert_eq!(debug_errors(), errors_before, "IA index buffer draw transitions produced D3D12 debug errors: {:?}", d3d_ledger::rows_with(""));
}

/// WS3 Track 3B live verification on WARP (+ D3D12 debug layer):
/// - 3B.1: narrowed sync scopes (`ALL_SHADING`, `DEPTH_STENCIL`, `COPY`, `ALL` on `UNDEFINED`) on
///   both DIRECT and COMPUTE command lists produce zero D3D12 debug errors.
/// - 3B.2: 6-slice cube `enter_batch` / `leave_batch` coalesce into 1 whole-resource `CopyResource`
///   (`BATCH_COALESCED`), while 5-of-6 slices do not.
/// - 3B.3: ranged per-slice `in_step` elision leaves both depth and twin in valid D3D12 states.
/// - 3B.4: console copy slots 85 (`list_copy_texture_region_85`) and 86 (`list_copy_resource_86`)
///   invalidate `twin_state` on the copy destination.
#[test]
fn twin_track_3b_narrow_sync_coalesce_and_slot85_86_invalidation_on_warp() {
    let _one = DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
    use_warp();
    let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| make_device().unwrap()).unwrap().join().unwrap();
    let dev: ID3D12Device10 = dev.cast().unwrap();
    let errors = || d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
    let was = errors();

    let make_depth = |initial_layout: D3D12_BARRIER_LAYOUT| -> (ID3D12Resource, twin::Twin) {
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 32,
            Height: 32,
            DepthOrArraySize: 6,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let depth: ID3D12Resource = unsafe {
            let mut r = std::ptr::null_mut();
            let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            (Interface::vtable(&dev).CreateCommittedResource3)(
                dev.as_raw(),
                &p,
                D3D12_HEAP_FLAG_NONE,
                &d,
                initial_layout,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &ID3D12Resource::IID,
                &mut r,
            )
            .unwrap();
            ID3D12Resource::from_raw(r)
        };
        let tw = twin::make(&dev, &d).expect("twin made");
        (depth, tw)
    };
    let slice = |s: u32| [0u64 | (1u64 << 32), s as u64 | (1u64 << 32), 0u64 | (1u64 << 32)];
    let whole = [u32::MAX as u64, 0, 0];
    let w = |lo: i32, hi: i32| lo as u32 as u64 | (hi as u32 as u64) << 32;
    let send_tex = |l: &ID3D12GraphicsCommandList7, e: &[u64; 8]| unsafe {
        let g = [1u64 | (1u64 << 32), e.as_ptr() as u64];
        (Interface::vtable(l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP);
    };

    // --- 1. DIRECT queue: coalesced 6-slice vs uncoalesced 5-slice + every sync_for_access layout + in_step elision ---
    let (depth, tw) = make_depth(D3D12_BARRIER_LAYOUT_COMMON);
    unsafe {
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();

        // Coalesced 6-slice Enter & Leave.
        let c0 = twin::BATCH_COALESCED.get();
        let enter6: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3])> = (0..6u32).map(|s| (&depth, &tw, slice(s))).collect();
        twin::enter_batch(l.as_raw(), &l, &enter6);
        assert_eq!(twin::BATCH_COALESCED.get(), c0 + 1, "6 cube slices coalesce in enter_batch");

        // In-place non-planar UAV -> UAV barrier narrowed to ALL_SHADING.
        let mut e = [
            w(D3D12_BARRIER_SYNC_ALL.0, D3D12_BARRIER_SYNC_ALL.0),
            w(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0),
            0,
            depth.as_raw() as u64,
            whole[0],
            whole[1],
            whole[2],
            0,
        ];
        let (mut b, mut af) = (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32);
        assert_eq!(twin::rewrite_tracked(&mut e, depth.as_raw() as usize, &tw, &mut b, &mut af, None), None);
        e[2] = b as u64 | (af as u64) << 32;
        send_tex(&l, &e);
        twin::inside(l.as_raw(), &l, &tw);

        let common_u = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let bsubs: Vec<[([u64; 3], u32); 1]> = (0..6u32).map(|s| [(slice(s), common_u)]).collect();
        let leave6: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3], &[([u64; 3], u32)], bool)> =
            (0..6u32).map(|s| (&depth, &tw, slice(s), bsubs[s as usize].as_slice(), false)).collect();
        twin::leave_batch(l.as_raw(), &l, &leave6);
        assert_eq!(twin::BATCH_COALESCED.get(), c0 + 2, "6 cube slices coalesce in leave_batch");

        // Uncoalesced 5-of-6 slices must NOT increment BATCH_COALESCED.
        twin::enter_batch(l.as_raw(), &l, &enter6[..5]);
        twin::leave_batch(l.as_raw(), &l, &leave6[..5]);
        assert_eq!(twin::BATCH_COALESCED.get(), c0 + 2, "5 of 6 slices must not coalesce");

        // Exercise every sync_for_access layout in twin::leave (DSW, DSR, SR, CS, UNDEFINED).
        let transition_depth = |from_s: D3D12_BARRIER_SYNC, to_s: D3D12_BARRIER_SYNC, from_a: D3D12_BARRIER_ACCESS, to_a: D3D12_BARRIER_ACCESS, from_l: D3D12_BARRIER_LAYOUT, to_l: D3D12_BARRIER_LAYOUT| {
            let entry = [w(from_s.0, to_s.0), w(from_a.0, to_a.0), w(from_l.0, to_l.0), depth.as_raw() as u64, whole[0], whole[1], whole[2], 0];
            send_tex(&l, &entry);
        };
        for (layout, acc, sync) in [
            (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_SYNC_DEPTH_STENCIL),
            (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ, D3D12_BARRIER_SYNC_DEPTH_STENCIL),
            (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_SYNC_ALL_SHADING),
            (D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_SYNC_COPY),
        ] {
            transition_depth(D3D12_BARRIER_SYNC_COPY, sync, D3D12_BARRIER_ACCESS_COPY_DEST, acc, D3D12_BARRIER_LAYOUT_COMMON, layout);
            twin::leave(&l, &depth, &tw, whole, &[(whole, layout.0 as u32)]);
        }
        // UNDEFINED before_sub (NO_ACCESS -> SYNC_ALL, preventing error 1417 after prior access).
        twin::leave(&l, &depth, &tw, whole, &[(whole, u32::MAX)]);

        // Ranged per-slice in_step elision round-trip: Leave(UA->SR) -> elided Enter(SR->UA) -> Leave(UA->SR).
        let st = twin::ListState::default();
        let u = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let sr = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
        for s in 0..6u32 {
            let mut e = [
                w(D3D12_BARRIER_SYNC_ALL_SHADING.0, D3D12_BARRIER_SYNC_ALL_SHADING.0),
                w(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0),
                0,
                depth.as_raw() as u64,
                slice(s)[0],
                slice(s)[1],
                slice(s)[2],
                0,
            ];
            let (mut b, mut af) = (u, sr);
            assert_eq!(twin::rewrite_tracked(&mut e, depth.as_raw() as usize, &tw, &mut b, &mut af, Some(&st)), Some(twin::Op::Leave));
            e[2] = b as u64 | (af as u64) << 32;
            twin::leave(&l, &depth, &tw, slice(s), &[(slice(s), common_u)]);
            send_tex(&l, &e);
        }
        for s in 0..6u32 {
            let mut e = [
                w(D3D12_BARRIER_SYNC_ALL_SHADING.0, D3D12_BARRIER_SYNC_ALL_SHADING.0),
                w(D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0),
                0,
                depth.as_raw() as u64,
                slice(s)[0],
                slice(s)[1],
                slice(s)[2],
                0,
            ];
            let (mut b, mut af) = (sr, u);
            assert_eq!(twin::rewrite_tracked(&mut e, depth.as_raw() as usize, &tw, &mut b, &mut af, Some(&st)), None, "slice {s} elided");
            e[2] = b as u64 | (af as u64) << 32;
            send_tex(&l, &e);
        }
        twin::leave_batch(l.as_raw(), &l, &leave6);

        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&f, 1).unwrap();
        while f.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
    }

    // --- 2. COMPUTE queue: verify ALL_SHADING / COPY / ALL narrowed syncs are 100% legal on COMPUTE lists ---
    let (cdepth, ctw) = make_depth(D3D12_BARRIER_LAYOUT_COMMON);
    unsafe {
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let cl: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).unwrap();

        let enter6: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3])> = (0..6u32).map(|s| (&cdepth, &ctw, slice(s))).collect();
        twin::enter_batch(cl.as_raw(), &cl, &enter6);
        twin::inside(cl.as_raw(), &cl, &ctw);
        let common_u = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        let bsubs: Vec<[([u64; 3], u32); 1]> = (0..6u32).map(|s| [(slice(s), common_u)]).collect();
        let leave6: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3], &[([u64; 3], u32)], bool)> =
            (0..6u32).map(|s| (&cdepth, &ctw, slice(s), bsubs[s as usize].as_slice(), false)).collect();
        twin::leave_batch(cl.as_raw(), &cl, &leave6);
        // Compute leave from UNDEFINED (NO_ACCESS -> SYNC_ALL, preventing error 1417 after prior access).
        twin::leave(&cl, &cdepth, &ctw, whole, &[(whole, u32::MAX)]);

        cl.Close().unwrap();
        cq.ExecuteCommandLists(&[Some(cl.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cq.Signal(&f, 1).unwrap();
        while f.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }
    }

    // --- 3. 3B.4: slots 85 and 86 invalidate twin_state on copy destination ---
    let (dst_res, dst_tw) = make_depth(D3D12_BARRIER_LAYOUT_COMMON);
    let (src_res, _src_tw) = make_depth(D3D12_BARRIER_LAYOUT_COMMON);
    let dst_raw = dst_res.as_raw() as usize;
    unsafe {
        let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None).unwrap();
        let wrapped_list = wrap(Kind::List, l) as P;
        let wrapped_dst = wrap(Kind::Resource, dst_res) as P;
        let wrapped_src = wrap(Kind::Resource, src_res) as P;

        // Slot 86 (list_copy_resource_86) invalidates dst twin_state.
        pre_list(wrapped_list).twin_state.mark_in_step_sub(dst_raw, &dst_tw, whole);
        assert!(pre_list(wrapped_list).twin_state.is_in_step(dst_raw));
        textures::list_copy_resource_86(wrapped_list, wrapped_dst, wrapped_src, 0);
        assert!(!pre_list(wrapped_list).twin_state.is_in_step(dst_raw), "slot 86 must invalidate dst twin_state");

        // Slot 85 (list_copy_texture_region_85) invalidates dst twin_state.
        pre_list(wrapped_list).twin_state.mark_in_step_sub(dst_raw, &dst_tw, whole);
        assert!(pre_list(wrapped_list).twin_state.is_in_step(dst_raw));
        let make_loc = |game_obj: P, sub: u32| -> D3D12_TEXTURE_COPY_LOCATION {
            let mut loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(None),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            *(&mut loc.pResource as *mut _ as *mut P) = game_obj;
            loc
        };
        let dloc = make_loc(wrapped_dst, 0);
        let sloc = make_loc(wrapped_src, 0);
        textures::list_copy_texture_region_85(wrapped_list, &dloc, 0, 0, 0, &sloc, std::ptr::null(), 0);
        assert!(!pre_list(wrapped_list).twin_state.is_in_step(dst_raw), "slot 85 must invalidate dst twin_state");
        std::mem::forget(dloc);
        std::mem::forget(sloc);

        for o in [wrapped_dst, wrapped_src, wrapped_list] {
            call!(o, 2, fn() -> u32,);
        }
    }

    if debug_layer_on() {
        assert_eq!(errors(), was, "WS3 Track 3B barriers/copies raised D3D12 debug errors: {:?}", d3d_ledger::rows_with(""));
    }
}

/// WS3 Track 3A unit test: verifies `pc_desc1` preserves `ALLOW_UNORDERED_ACCESS` alongside
/// `ALLOW_DEPTH_STENCIL` ONLY when `VICTORY_NATIVE_DEPTH_UAV=1` AND hardware supports it for an
/// eligible format (stripping `ALLOW_RENDER_TARGET` and `ALLOW_SIMULTANEOUS_ACCESS`, and falling
/// back cleanly to colour twins for `D24S8`, MSAA, and interleaved `D32S8`).
#[test]
fn native_depth_uav_pc_desc1_preserves_uav_only_when_active_and_eligible() {
    let _guard = twin::TEST_NATIVE_DEPTH_UAV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            twin::set_native_depth_uav_caps(false, false, false);
            twin::test_set_native_depth_uav(None);
        }
    }
    let _reset = ResetGuard;

    let all_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    let ds_uav = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let mk = |fmt: DXGI_FORMAT, samples: u32| D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
        Flags: all_flags,
        ..Default::default()
    };

    // 1. Opt-in off (even with hw supported) -> UAV stripped (100% unchanged Track 3B path).
    twin::set_native_depth_uav_caps(true, false, true);
    twin::test_set_native_depth_uav(Some(false));
    for fmt in [DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS] {
        let p = pc_desc1(&mk(fmt, 1));
        assert_eq!(p.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, "opt-in off must strip UAV for format {}", fmt.0);
    }

    // 2. Opt-in on + hw supported + separate-plane D32S8 with planar typed-UAV format support.
    twin::set_native_depth_uav_caps(true, false, true);
    twin::test_set_native_depth_uav(Some(true));
    for fmt in [
        DXGI_FORMAT_R16_TYPELESS,
        DXGI_FORMAT_D16_UNORM,
        DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT(118), // console D16S8 -> PC D32_FLOAT_S8X24_UINT
    ] {
        let p = pc_desc1(&mk(fmt, 1));
        assert_eq!(
            p.Flags, ds_uav,
            "format {} must keep DS|UAV and strip RT|SIMULTANEOUS (got {:#x})",
            fmt.0, p.Flags.0
        );
        // Legacy state legality keeps UNORDERED_ACCESS and strips RENDER_TARGET.
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0;
        let rt = D3D12_RESOURCE_STATE_RENDER_TARGET.0;
        assert_eq!(pcrange::legal_for(ua, p.Flags.0, false), ua);
        assert_eq!(pcrange::legal_for(rt, p.Flags.0, false), 0);
    }

    // D24S8 / R24G8 and MSAA MUST still strip UAV so they fall back cleanly to twin.rs.
    for fmt in [DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT] {
        let p = pc_desc1(&mk(fmt, 1));
        assert_eq!(p.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, "format {} must strip UAV", fmt.0);
    }
    let msaa = pc_desc1(&mk(DXGI_FORMAT_R16_TYPELESS, 4));
    assert_eq!(msaa.Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, "MSAA must strip UAV");

    // 3. Separate-plane D32S8 reported, but CheckFormatSupport lacks TYPED_UNORDERED_ACCESS_VIEW
    //    on formats 21/22 -> D16/D32 keep UAV, D32S8/R32G8X24/118 strip UAV (fall back to twin).
    twin::set_native_depth_uav_caps(true, false, false);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R16_TYPELESS, 1)).Flags, ds_uav);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R32_TYPELESS, 1)).Flags, ds_uav);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R32G8X24_TYPELESS, 1)).Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1)).Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT(118), 1)).Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);

    // 4. Interleaved D32S8 -> D32S8/R32G8X24 strips UAV (falls back to twin), D16/D32 keep UAV.
    twin::set_native_depth_uav_caps(true, true, false);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R16_TYPELESS, 1)).Flags, ds_uav);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R32_TYPELESS, 1)).Flags, ds_uav);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_R32G8X24_TYPELESS, 1)).Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    assert_eq!(pc_desc1(&mk(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1)).Flags, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
}

/// CARD (`VICTORY_CARD=1`, Agility SDK 1.621.0 + supporting driver): proves all 5 WS3 Track 3A
/// native depth/stencil UAV verification points on the active hardware adapter with 0 D3D12 Debug
/// Layer errors (committed 2D/2DArray R16_TYPELESS, placed tier-2 DEFAULT heap R16_TYPELESS,
/// planar R32G8X24_TYPELESS + D32_FLOAT_S8X24_UINT plane 0 & 1 UAVs when `!d32s8_interleaved`,
/// and DIRECT + COMPUTE Enhanced Barriers with `ClearDepthStencilView`).
#[test]
#[ignore]
fn native_depth_uav_debug_layer_on_card() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    unsafe {
        let mut dbg: Option<ID3D12Debug> = None;
        let dbg_ok = D3D12GetDebugInterface(&mut dbg).is_ok();
        if let Some(d) = dbg {
            d.EnableDebugLayer();
            eprintln!("native_depth_uav_debug_layer_on_card: D3D12 debug layer enabled");
        } else {
            eprintln!("native_depth_uav_debug_layer_on_card: D3D12 debug layer unavailable (dbg_ok={dbg_ok})");
        }

        let dev = adapter::create_probe_device().expect("hardware D3D12 device");
        let mut feat = card::D3D12FeatureDataUavOfDepthStencil::default();
        let query_ok = dev
            .CheckFeatureSupport(
                card::D3D12_FEATURE_UAV_OF_DEPTH_STENCIL,
                (&mut feat as *mut card::D3D12FeatureDataUavOfDepthStencil).cast(),
                std::mem::size_of::<card::D3D12FeatureDataUavOfDepthStencil>() as u32,
            )
            .is_ok();
        let supported = query_ok && feat.uav_of_depth_stencil_supported.as_bool();
        let interleaved = query_ok && feat.d32s8_interleaved.as_bool();
        eprintln!(
            "native_depth_uav_debug_layer_on_card: query_ok={query_ok} UAVOfDepthStencilSupported={supported} D32S8Interleaved={interleaved}"
        );
        for (name, fmt) in [
            ("R16_TYPELESS(53)", DXGI_FORMAT_R16_TYPELESS),
            ("D16_UNORM(55)", DXGI_FORMAT_D16_UNORM),
            ("R16_UNORM(56)", DXGI_FORMAT_R16_UNORM),
            ("R32_TYPELESS(39)", DXGI_FORMAT_R32_TYPELESS),
            ("D32_FLOAT(40)", DXGI_FORMAT_D32_FLOAT),
            ("R32_FLOAT(41)", DXGI_FORMAT_R32_FLOAT),
            ("R32G8X24_TYPELESS(19)", DXGI_FORMAT_R32G8X24_TYPELESS),
            ("D32_FLOAT_S8X24_UINT(20)", DXGI_FORMAT_D32_FLOAT_S8X24_UINT),
            ("R32_FLOAT_X8X24_TYPELESS(21)", DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
            ("X32_TYPELESS_G8X24_UINT(22)", DXGI_FORMAT_X32_TYPELESS_G8X24_UINT),
            ("R32G32_UINT(17)", DXGI_FORMAT_R32G32_UINT),
        ] {
            let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: fmt, ..Default::default() };
            let ok = dev
                .CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&mut fs as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
                )
                .is_ok();
            let typed_uav = fs.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0;
            let uav_load = fs.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0;
            let uav_store = fs.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0;
            eprintln!(
                "  format_support {name}: ok={ok} s1={:#010x} s2={:#010x} typed_uav={typed_uav} load={uav_load} store={uav_store}",
                fs.Support1.0 as u32, fs.Support2.0 as u32
            );
        }
        if !supported {
            eprintln!("SKIPPED: active runtime/driver reported UAVOfDepthStencilSupported=false");
            return;
        }

        let iq = dev.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &iq {
            q.ClearStoredMessages();
        }
        let drain_iq = |stage: &str| -> Vec<String> {
            let mut err_msgs = Vec::new();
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
                            let bytes = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength.saturating_sub(1));
                            String::from_utf8_lossy(bytes).into_owned()
                        } else {
                            String::new()
                        };
                        eprintln!("  [{stage} {sev:?} id={}] {text}", (*m).ID.0);
                        if sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                            err_msgs.push(format!("[{stage} {sev:?} id={}] {text}", (*m).ID.0));
                        }
                    }
                }
                q.ClearStoredMessages();
            }
            err_msgs
        };
        let mut all_errors: Vec<String> = Vec::new();

        let dev10: ID3D12Device10 = dev.cast().expect("ID3D12Device10");
        let dev12: ID3D12Device12 = dev.cast().expect("ID3D12Device12");
        let ds_uav = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        let make_committed = |fmt: DXGI_FORMAT, w: u64, h: u32, slices: u16, clear: Option<DXGI_FORMAT>| -> ID3D12Resource {
            let d = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: slices,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: ds_uav,
                ..Default::default()
            };
            let cast = casts(&d);
            let cv = clear.map(|cf| D3D12_CLEAR_VALUE {
                Format: cf,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 },
                },
            });
            let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut raw = std::ptr::null_mut();
            let hr = (Interface::vtable(&dev10).CreateCommittedResource3)(
                dev10.as_raw(),
                &p,
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                cv.as_ref().map_or(std::ptr::null(), |c| c as *const _),
                std::ptr::null_mut(),
                cast.len() as u32,
                cast_ptr(&cast),
                &ID3D12Resource::IID,
                &mut raw,
            );
            assert!(hr.is_ok(), "CreateCommittedResource3 failed for fmt={} {w}x{h}x{slices}: {hr:?}", fmt.0);
            ID3D12Resource::from_raw(raw)
        };

        // Descriptors: CBV/SRV/UAV heap (16 slots) + DSV heap (8 slots).
        let view_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let dsv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let view_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let dsv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
        let view_base = view_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_base = dsv_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let vslot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: view_base + i * view_inc };
        let dslot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dsv_base + i * dsv_inc };

        // 1. Committed R16_TYPELESS 2D (256x256x1), 2DArray (128x128x6), and R32_TYPELESS 2D (256x256x1)
        //    with R16_UNORM / R32_FLOAT UAV, D16_UNORM / D32_FLOAT DSV, and SRV.
        let r16_2d = make_committed(DXGI_FORMAT_R16_TYPELESS, 256, 256, 1, Some(DXGI_FORMAT_D16_UNORM));
        let r16_arr = make_committed(DXGI_FORMAT_R16_TYPELESS, 128, 128, 6, Some(DXGI_FORMAT_D16_UNORM));
        let r32_2d = make_committed(DXGI_FORMAT_R32_TYPELESS, 256, 256, 1, Some(DXGI_FORMAT_D32_FLOAT));
        dev.CreateUnorderedAccessView(
            &r32_2d,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            }),
            vslot(10),
        );
        dev.CreateShaderResourceView(
            &r32_2d,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            }),
            vslot(11),
        );
        dev.CreateDepthStencilView(
            &r32_2d,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
                },
            }),
            dslot(5),
        );
        dev.CreateUnorderedAccessView(
            &r16_2d,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            }),
            vslot(0),
        );
        dev.CreateShaderResourceView(
            &r16_2d,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            }),
            vslot(1),
        );
        dev.CreateDepthStencilView(
            &r16_2d,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
                },
            }),
            dslot(0),
        );

        dev.CreateUnorderedAccessView(
            &r16_arr,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: 6,
                        PlaneSlice: 0,
                    },
                },
            }),
            vslot(2),
        );
        dev.CreateShaderResourceView(
            &r16_arr,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 6,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            }),
            vslot(3),
        );
        dev.CreateDepthStencilView(
            &r16_arr,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: 6,
                    },
                },
            }),
            dslot(1),
        );

        // 2. Placed resource in a tier-2 DEFAULT heap (CreatePlacedResource2) for R16_TYPELESS.
        all_errors.extend(drain_iq("step1_r16_committed"));
        let placed_desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: ds_uav,
            ..Default::default()
        };
        let placed_cast = casts(&placed_desc);
        let placed_cast_len = placed_cast.len() as u32;
        let placed_cast_ptr = cast_ptr(&placed_cast);
        let alloc = dev12.GetResourceAllocationInfo3(
            0,
            1,
            &placed_desc,
            Some(&placed_cast_len),
            Some(&placed_cast_ptr),
            None,
        );
        assert!(alloc.SizeInBytes > 0 && alloc.SizeInBytes != u64::MAX);
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: alloc.SizeInBytes.max(64 * 1024),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alloc.Alignment.max(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64),
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&heap_desc, &mut heap).expect("tier-2 DEFAULT heap");
        let heap = heap.unwrap();
        let placed_cv = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_D16_UNORM,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 },
            },
        };
        let mut placed_raw = std::ptr::null_mut();
        let hr = (Interface::vtable(&dev10).CreatePlacedResource2)(
            dev10.as_raw(),
            heap.as_raw(),
            0,
            &placed_desc,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            &placed_cv,
            placed_cast_len,
            placed_cast_ptr,
            &ID3D12Resource::IID,
            &mut placed_raw,
        );
        assert!(hr.is_ok(), "CreatePlacedResource2 failed for R16_TYPELESS DS|UAV: {hr:?}");
        let r16_placed = ID3D12Resource::from_raw(placed_raw);
        dev.CreateUnorderedAccessView(
            &r16_placed,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R16_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            }),
            vslot(4),
        );
        dev.CreateDepthStencilView(
            &r16_placed,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D16_UNORM,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
                },
            }),
            dslot(2),
        );

        // 3. Committed planar R32G8X24_TYPELESS (19) and D32_FLOAT_S8X24_UINT (20) when !d32s8_interleaved
        //    AND driver CheckFormatSupport reports TYPED_UNORDERED_ACCESS_VIEW for both plane view formats.
        all_errors.extend(drain_iq("step2_r16_placed"));
        let fmt_supports_uav = |fmt: DXGI_FORMAT| -> bool {
            let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: fmt, ..Default::default() };
            dev.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&mut fs as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            )
            .is_ok()
                && (fs.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0)
        };
        let d32s8_planar_uav_ok = !interleaved
            && fmt_supports_uav(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
            && fmt_supports_uav(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT);
        eprintln!("  d32s8_planar_uav_ok={d32s8_planar_uav_ok} (interleaved={interleaved})");
        let mut planar_targets: Vec<(ID3D12Resource, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::new();
        if d32s8_planar_uav_ok {
            let r32s8_typeless = make_committed(DXGI_FORMAT_R32G8X24_TYPELESS, 256, 256, 1, None);
            let d32s8_concrete = make_committed(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 256, 256, 1, Some(DXGI_FORMAT_D32_FLOAT_S8X24_UINT));
            for (res, idx) in [(&r32s8_typeless, 0usize), (&d32s8_concrete, 1usize)] {
                // Plane 0 (Depth): R32_FLOAT_X8X24_TYPELESS, PlaneSlice = 0
                dev.CreateUnorderedAccessView(
                    res,
                    None,
                    Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                        },
                    }),
                    vslot(6 + idx * 2),
                );
                // Plane 1 (Stencil): X32_TYPELESS_G8X24_UINT, PlaneSlice = 1
                dev.CreateUnorderedAccessView(
                    res,
                    None,
                    Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 1 },
                        },
                    }),
                    vslot(7 + idx * 2),
                );
                // DSV: D32_FLOAT_S8X24_UINT
                let dh = dslot(3 + idx);
                dev.CreateDepthStencilView(
                    res,
                    Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                        Flags: D3D12_DSV_FLAG_NONE,
                        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
                        },
                    }),
                    dh,
                );
            }
            planar_targets.push((r32s8_typeless, dslot(3)));
            planar_targets.push((d32s8_concrete, dslot(4)));
        }

        // 4. Enhanced Barriers on DIRECT (UA -> DSW -> ClearDepthStencilView -> SR -> UA -> COMMON)
        //    and COMPUTE (COMMON -> COMPUTE_QUEUE_UNORDERED_ACCESS -> COMMON).
        all_errors.extend(drain_iq("step3_d32s8_planar"));
        assert!(
            all_errors.is_empty(),
            "native_depth_uav_debug_layer_on_card failed before step 4 (GetDeviceRemovedReason={:?}):\n{}",
            dev.GetDeviceRemovedReason(),
            all_errors.join("\n")
        );
        let w = |lo: i32, hi: i32| lo as u32 as u64 | (hi as u32 as u64) << 32;
        let whole = [u32::MAX as u64, 0, 0];
        let emit_barrier = |l: &ID3D12GraphicsCommandList7,
                            r: &ID3D12Resource,
                            sb: D3D12_BARRIER_SYNC,
                            sa: D3D12_BARRIER_SYNC,
                            ab: D3D12_BARRIER_ACCESS,
                            aa: D3D12_BARRIER_ACCESS,
                            lb: D3D12_BARRIER_LAYOUT,
                            la: D3D12_BARRIER_LAYOUT| {
            let e = [w(sb.0, sa.0), w(ab.0, aa.0), w(lb.0, la.0), r.as_raw() as u64, whole[0], whole[1], whole[2], 0];
            let g = [1u64 | (1u64 << 32), e.as_ptr() as u64];
            (Interface::vtable(l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP);
        };

        let dq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let dl: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).unwrap();

        let mut direct_items: Vec<(&ID3D12Resource, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS)> = vec![
            (&r16_2d, dslot(0), D3D12_CLEAR_FLAG_DEPTH),
            (&r16_arr, dslot(1), D3D12_CLEAR_FLAG_DEPTH),
            (&r16_placed, dslot(2), D3D12_CLEAR_FLAG_DEPTH),
            (&r32_2d, dslot(5), D3D12_CLEAR_FLAG_DEPTH),
        ];
        for (res, dh) in &planar_targets {
            direct_items.push((res, *dh, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL));
        }

        for &(res, dh, cflags) in &direct_items {
            emit_barrier(
                &dl,
                res,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            );
            dl.ClearDepthStencilView(dh, cflags, 1.0, 0, None);
            emit_barrier(
                &dl,
                res,
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            );
            emit_barrier(
                &dl,
                res,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            );
            emit_barrier(
                &dl,
                res,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COMMON,
            );
        }
        dl.Close().unwrap();
        dq.ExecuteCommandLists(&[Some(dl.cast().unwrap())]);
        let df: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        dq.Signal(&df, 1).unwrap();
        while df.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }

        let cq: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .unwrap();
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let cl: ID3D12GraphicsCommandList7 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).unwrap();
        for &(res, _, _) in &direct_items {
            emit_barrier(
                &cl,
                res,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COMMON,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
            );
            emit_barrier(
                &cl,
                res,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COMMON,
            );
        }
        cl.Close().unwrap();
        cq.ExecuteCommandLists(&[Some(cl.cast().unwrap())]);
        let cf: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cq.Signal(&cf, 1).unwrap();
        while cf.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }

        // 5. Assert 0 D3D12 Debug Layer errors or corruptions.
        all_errors.extend(drain_iq("step4_barriers"));
        assert!(
            all_errors.is_empty(),
            "native_depth_uav_debug_layer_on_card raised {} D3D12 debug error(s):\n{}",
            all_errors.len(),
            all_errors.join("\n")
        );
        if iq.is_some() {
            eprintln!("native_depth_uav_debug_layer_on_card: PASSED with 0 D3D12 Debug Layer errors");
        }
    }
}

#[test]
fn resolve_title_buffer_prefers_byte_offset_over_phase_alias_and_falls_back() {
    let _guard = card::TEST_AGILITY_TOGGLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = card::byte_offset_views_supported();
    card::test_set_byte_offset_views_env(Some(true));
    card::set_byte_offset_views_supported(true);

    let fake_real = 0x1000usize as *mut c_void;

    // 1. Element-aligned R32G32B32_FLOAT (off=24, elem=12) -> Standard, not ByteOffset.
    let r = resolve_title_buffer(0, fake_real, 24, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).unwrap();
    assert_eq!(r.kind, TitleBufferKind::Standard { first: 2 });
    assert_eq!(r.clamped_n, 5);

    // 2. Unaligned R32G32B32_FLOAT SRV (off=4, 16, 20; elem=12) -> ByteOffset directly on `real`.
    for off in [4u64, 16, 20] {
        let r = resolve_title_buffer(0, fake_real, off, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).unwrap();
        assert_eq!(r.kind, TitleBufferKind::ByteOffset);
        assert_eq!(r.real, fake_real);
        assert_eq!(r.off, off);
        assert_eq!(r.clamped_n, 5);
    }

    // 2b. Typed 96-bit R32G32B32_FLOAT UAV is rejected by D3D12 (error 342) -> None (raw fallback).
    assert!(resolve_title_buffer(0, fake_real, 4, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, true).is_none());
    assert!(resolve_title_buffer(0, fake_real, 24, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, true).is_none());

    // 3. Clamping works on ByteOffset: left=30, elem=12, n=5 -> clamped_n=2.
    let r = resolve_title_buffer(0, fake_real, 4, 30, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).unwrap();
    assert_eq!(r.kind, TitleBufferKind::ByteOffset);
    assert_eq!(r.clamped_n, 2);

    // 4. n > 0 with left < elem -> None (falls back to raw).
    assert!(resolve_title_buffer(0, fake_real, 4, 8, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).is_none());

    // 5. n == 0 with off % elem != 0 -> ByteOffset with clamped_n == 0 (viewcache emits null view).
    let r = resolve_title_buffer(0, fake_real, 4, 120, 12, 0, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).unwrap();
    assert_eq!(r.kind, TitleBufferKind::ByteOffset);
    assert_eq!(r.clamped_n, 0);

    // 6. Structured stride=12 at off=4, stride=24 at off=8, stride=20 at off=4 -> ByteOffset (SRV & UAV).
    for is_uav in [false, true] {
        let r = resolve_title_buffer(0, fake_real, 4, 120, 12, 4, false, DXGI_FORMAT_UNKNOWN, 12, is_uav).unwrap();
        assert_eq!(r.kind, TitleBufferKind::ByteOffset);
        let r = resolve_title_buffer(0, fake_real, 8, 240, 24, 4, false, DXGI_FORMAT_UNKNOWN, 24, is_uav).unwrap();
        assert_eq!(r.kind, TitleBufferKind::ByteOffset);
        let r = resolve_title_buffer(0, fake_real, 4, 200, 20, 4, false, DXGI_FORMAT_UNKNOWN, 20, is_uav).unwrap();
        assert_eq!(r.kind, TitleBufferKind::ByteOffset);
    }

    // 7. RAW view off 16-byte line is NEVER turned into ByteOffset (stays None -> raw_span / remainder).
    assert!(resolve_title_buffer(0, fake_real, 4, 120, 4, 10, true, DXGI_FORMAT_R32_TYPELESS, 0, false).is_none());

    // 8. When byte-offset views are disabled via env or unsupported, falls back cleanly (None with va=0).
    card::test_set_byte_offset_views_env(Some(false));
    assert!(resolve_title_buffer(0, fake_real, 4, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).is_none());
    card::test_set_byte_offset_views_env(Some(true));
    card::set_byte_offset_views_supported(false);
    assert!(resolve_title_buffer(0, fake_real, 4, 120, 12, 5, false, DXGI_FORMAT_R32G32B32_FLOAT, 0, false).is_none());

    card::set_byte_offset_views_supported(prev);
    card::test_set_byte_offset_views_env(None);
}

#[test]
fn byte_offset_view_words_and_null_fallbacks() {
    let srv = card::D3D12ShaderResourceViewDescByteOffset {
        format: DXGI_FORMAT_R32G32B32_FLOAT,
        view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        buffer_byte_offset: card::D3D12BufferSrvByteOffset {
            offset: 16,
            size: 36,
            structure_byte_stride: 0,
            flags: D3D12_BUFFER_SRV_FLAG_NONE,
        },
    };
    let sw = viewcache::srv_byte_offset_words(&srv);
    assert_eq!(sw[0] >> 32, 12);
    assert_eq!(sw[2], 16);
    assert_eq!(sw[3], 36);
    assert_eq!(sw[4], 0);

    // Empty byte-offset SRV -> standard D3D12_SRV_DIMENSION_BUFFER null view (never BUFFER_BYTE_OFFSET with Size==0).
    let ns = viewcache::null_srv_from_byte_offset(&srv);
    assert_eq!(ns.ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
    assert_eq!(ns.Format, DXGI_FORMAT_R32G32B32_FLOAT);
    unsafe {
        assert_eq!(ns.Anonymous.Buffer.FirstElement, 0);
        assert_eq!(ns.Anonymous.Buffer.NumElements, 0);
        assert_eq!(ns.Anonymous.Buffer.StructureByteStride, 0);
    }

    let uav = card::D3D12UnorderedAccessViewDescByteOffset {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
        buffer_byte_offset: card::D3D12BufferUavByteOffset {
            offset: 8,
            size: 48,
            structure_byte_stride: 24,
            counter_offset_in_bytes: 0,
            flags: D3D12_BUFFER_UAV_FLAG_NONE,
        },
    };
    let uw = viewcache::uav_byte_offset_words(&uav);
    assert_eq!(uw[0] >> 32, 9);
    assert_eq!(uw[1], 8);
    assert_eq!(uw[2], 48);
    assert_eq!(uw[3], 0);
    assert_eq!(uw[4] & 0xffff_ffff, 24);

    // Structured byte-offset UAV null fallback clears stride and gives a concrete format.
    let nu = viewcache::null_uav_from_byte_offset(&uav);
    assert_eq!(nu.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
    assert_eq!(nu.Format, DXGI_FORMAT_R8G8B8A8_UNORM);
    unsafe {
        assert_eq!(nu.Anonymous.Buffer.FirstElement, 0);
        assert_eq!(nu.Anonymous.Buffer.NumElements, 0);
        assert_eq!(nu.Anonymous.Buffer.StructureByteStride, 0);
        assert_eq!(nu.Anonymous.Buffer.CounterOffsetInBytes, 0);
    }

    // 96-bit R32G32B32_FLOAT UAV null fallback also substitutes R8G8B8A8_UNORM (D3D12 error 342 guard).
    let uav_f3 = card::D3D12UnorderedAccessViewDescByteOffset {
        format: DXGI_FORMAT_R32G32B32_FLOAT,
        ..uav
    };
    assert_eq!(viewcache::null_uav_from_byte_offset(&uav_f3).Format, DXGI_FORMAT_R8G8B8A8_UNORM);
}

/// CARD (`VICTORY_CARD=1`, Agility SDK 1.621.0 + RX 9070 XT): verifies BOTH Rank 4 Part 2
/// (Tight Alignment committed + sub-64KiB placed + `GetDesc`/`GetResourceAllocationInfo`) and
/// Rank 5 (Byte-Offset Buffer SRV/UAV creation, `viewcache` bypass & cached & empty->null paths,
/// plus live GPU compute shader read/write verification) with 0 D3D12 Debug Layer errors.
#[test]
#[ignore]
fn tight_alignment_and_byte_offset_views_on_card() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::core::s;

    let _guard = card::TEST_AGILITY_TOGGLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_ta_tier = card::tight_alignment_tier();
    let prev_bo = card::byte_offset_views_supported();

    unsafe {
        let mut dbg: Option<ID3D12Debug> = None;
        let dbg_ok = D3D12GetDebugInterface(&mut dbg).is_ok();
        if let Some(d) = dbg {
            d.EnableDebugLayer();
            eprintln!("tight_alignment_and_byte_offset_views_on_card: D3D12 debug layer enabled");
        } else {
            eprintln!("tight_alignment_and_byte_offset_views_on_card: D3D12 debug layer unavailable (dbg_ok={dbg_ok})");
        }

        let dev = adapter::create_probe_device().expect("hardware D3D12 device");
        let caps = card::query(&dev);
        eprintln!(
            "CARD {}: tight_alignment_tier={}, byte_offset_views={}, ser_reorders={}",
            caps.name, caps.tight_alignment_tier, caps.byte_offset_views, caps.ser_actually_reorders
        );
        assert!(caps.tight_alignment_tier >= card::D3D12_TIGHT_ALIGNMENT_TIER_1, "expected Tight Alignment Tier 1+");
        assert!(caps.byte_offset_views, "expected CreateByteOffsetViewsSupported=true");

        card::test_set_tight_alignment_env(Some(true));
        card::set_tight_alignment_tier(caps.tight_alignment_tier);
        card::test_set_byte_offset_views_env(Some(true));
        card::set_byte_offset_views_supported(caps.byte_offset_views);

        let iq = dev.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &iq {
            q.ClearStoredMessages();
        }
        let drain_iq = |stage: &str| -> Vec<String> {
            let mut err_msgs = Vec::new();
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
                            let bytes = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength.saturating_sub(1));
                            String::from_utf8_lossy(bytes).into_owned()
                        } else {
                            String::new()
                        };
                        eprintln!("  [{stage} {sev:?} id={}] {text}", (*m).ID.0);
                        if sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                            err_msgs.push(format!("[{stage} {sev:?} id={}] {text}", (*m).ID.0));
                        }
                    }
                }
                q.ClearStoredMessages();
            }
            err_msgs
        };
        let mut all_errors: Vec<String> = Vec::new();

        let dev10: ID3D12Device10 = dev.cast().expect("ID3D12Device10");

        // =========================================================================
        // PART 1: TIGHT ALIGNMENT (Committed, Placed at sub-64KiB offsets, GetDesc)
        // =========================================================================
        let def_props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut shared_heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: 4 * 1024 * 1024,
                Properties: def_props,
                Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
                Flags: D3D12_HEAP_FLAG_NONE,
            },
            &mut shared_heap,
        )
        .expect("tier-2 DEFAULT heap");
        let shared_heap = shared_heap.unwrap();

        let ds_clear = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_D32_FLOAT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 },
            },
        };
        let rt_clear = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0, 0.0, 0.0, 1.0] },
        };

        let cases: &[(&str, D3D12_RESOURCE_DESC1, D3D12_BARRIER_LAYOUT, Option<&D3D12_CLEAR_VALUE>, u64, bool)] = &[
            (
                "buffer_1024_uav",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 1024,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                256, // sub-64KiB offset!
                true,
            ),
            (
                "tex2d_32x32_plain",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                4096, // sub-64KiB offset!
                true,
            ),
            (
                "tex2d_32x32_uav",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                None,
                8192,
                true,
            ),
            (
                "tex2d_32x32_rt",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                Some(&rt_clear),
                12288,
                true,
            ),
            (
                "tex2d_32x32_rt_uav",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                Some(&rt_clear),
                16384,
                true,
            ),
            (
                "tex2d_32x32_ds",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                Some(&ds_clear),
                20480,
                false, // AMD RDNA 4 keeps depth-stencil surfaces at 64 KiB alignment, flag still valid
            ),
            (
                "tex2d_32x32_ds_denysr",
                D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_D32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
                    ..Default::default()
                },
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                Some(&ds_clear),
                24576,
                false,
            ),
        ];

        for &(label, desc, layout, clear, sub_offset, expect_smaller) in cases {
            assert!(card::tight_alignment_eligible(&desc), "{label} should be eligible");
            let d_tight = D3D12_RESOURCE_DESC1 {
                Flags: D3D12_RESOURCE_FLAGS(desc.Flags.0 | card::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0),
                ..desc
            };
            let std_alloc = allocation_of(&dev, &[desc]);
            let tight_alloc = allocation_of(&dev, &[d_tight]);
            eprintln!(
                "  TA {label}: std=({} B, align {}) vs tight=({} B, align {})",
                std_alloc.SizeInBytes, std_alloc.Alignment, tight_alloc.SizeInBytes, tight_alloc.Alignment
            );
            assert!(
                tight_alloc.SizeInBytes != u64::MAX && tight_alloc.SizeInBytes <= std_alloc.SizeInBytes,
                "{label}: tight size ({}) should be <= std size ({})",
                tight_alloc.SizeInBytes, std_alloc.SizeInBytes
            );
            assert!(
                tight_alloc.Alignment > 0 && tight_alloc.Alignment <= std_alloc.Alignment,
                "{label}: expected tight alignment ({}) <= std alignment ({})",
                tight_alloc.Alignment, std_alloc.Alignment
            );
            if expect_smaller {
                assert!(
                    tight_alloc.Alignment < std_alloc.Alignment && tight_alloc.SizeInBytes < std_alloc.SizeInBytes,
                    "{label}: expected strictly tighter alignment/size, got tight=({}, {}) vs std=({}, {})",
                    tight_alloc.SizeInBytes, tight_alloc.Alignment, std_alloc.SizeInBytes, std_alloc.Alignment
                );
            }

            // Committed creation via create_committed3_maybe_tight
            let cast = casts(&desc);
            let clear_ptr = clear.map_or(std::ptr::null(), |c| c as *const _);
            let mut comm_raw = std::ptr::null_mut();
            let before_comm = TIGHT_ALIGNED_COMMITTED.get();
            let hr = create_committed3_maybe_tight(&dev10, &def_props, &desc, layout, clear_ptr, &cast, &mut comm_raw);
            assert!(hr.is_ok(), "TA committed {label} failed: {hr:?}");
            assert_eq!(TIGHT_ALIGNED_COMMITTED.get(), before_comm + 1, "TA committed counter should increment for {label}");
            let comm_res = ID3D12Resource::from_raw(comm_raw);
            let gd = comm_res.GetDesc();
            let ledger_alloc = dev.GetResourceAllocationInfo(0, &[gd]);
            eprintln!(
                "    committed GetDesc: Align={} Flags={:#x}; GetResourceAllocationInfo(GetDesc())=({} B, align {})",
                gd.Alignment, gd.Flags.0, ledger_alloc.SizeInBytes, ledger_alloc.Alignment
            );
            assert!(ledger_alloc.SizeInBytes != u64::MAX, "GetResourceAllocationInfo(GetDesc()) failed for {label}");

            // Placed creation at sub-64KiB offset on standard 64KiB DEFAULT heap
            let placed_off = sub_offset.next_multiple_of(tight_alloc.Alignment);
            if expect_smaller {
                assert!(placed_off < 65536, "{label}: expected sub-64KiB placed_off, got {placed_off}");
            }
            let mut placed_raw = std::ptr::null_mut();
            let hr_p = (Interface::vtable(&dev10).CreatePlacedResource2)(
                dev10.as_raw(),
                shared_heap.as_raw(),
                placed_off,
                &d_tight,
                layout,
                clear_ptr,
                cast.len() as u32,
                cast_ptr(&cast),
                &ID3D12Resource::IID,
                &mut placed_raw,
            );
            assert!(hr_p.is_ok(), "TA placed {label} at off={placed_off} failed: {hr_p:?}");
            let _placed_res = ID3D12Resource::from_raw(placed_raw);
            all_errors.extend(drain_iq(&format!("TA_{label}")));
        }

        // =========================================================================
        // PART 2: BYTE-OFFSET BUFFER VIEWS (SRV/UAV, viewcache, live GPU readback)
        // =========================================================================
        let view_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 64,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let view_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu_base = view_heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let gpu_base = view_heap.GetGPUDescriptorHandleForHeapStart().ptr;
        let cslot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base + i * view_inc };
        let gslot = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base + (i * view_inc) as u64 };

        let buf_bytes: u64 = 4096;
        let make_buf = |heap_ty: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: buf_bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .unwrap();
            r.unwrap()
        };
        let src_buf = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let dst_buf = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let up_buf = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let rb_buf = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        // Fill upload buffer with distinct recognizable u32/f32 words at every 4-byte slot:
        // dword i = f32::to_bits(1000.0 + i as f32).
        {
            let mut p = std::ptr::null_mut();
            up_buf.Map(0, None, Some(&mut p)).unwrap();
            let words = std::slice::from_raw_parts_mut(p as *mut u32, (buf_bytes / 4) as usize);
            for (i, w) in words.iter_mut().enumerate() {
                *w = (1000.0f32 + i as f32).to_bits();
            }
            up_buf.Unmap(0, None);
        }

        // 2a. Direct CreateShaderResourceView & CreateUnorderedAccessView across typed + structured offsets.
        //     Note: DXGI_FORMAT_R32G32B32_FLOAT (96-bit) is valid for SRV only in D3D12 (never typed UAV).
        let view_cases: &[(&str, DXGI_FORMAT, u32, u64, u64, bool)] = &[
            ("typed_r32g32b32_off4", DXGI_FORMAT_R32G32B32_FLOAT, 0, 4, 36, false),
            ("typed_r32g32b32_off16", DXGI_FORMAT_R32G32B32_FLOAT, 0, 16, 36, false),
            ("typed_r32g32b32_off20", DXGI_FORMAT_R32G32B32_FLOAT, 0, 20, 36, false),
            ("typed_r32g32b32a32_off16", DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, 48, true),
            ("struct_s12_off4", DXGI_FORMAT_UNKNOWN, 12, 4, 36, true),
            ("struct_s12_off16", DXGI_FORMAT_UNKNOWN, 12, 16, 36, true),
            ("struct_s20_off4", DXGI_FORMAT_UNKNOWN, 20, 4, 60, true),
            ("struct_s24_off8", DXGI_FORMAT_UNKNOWN, 24, 8, 72, true),
            ("struct_s24_off16", DXGI_FORMAT_UNKNOWN, 24, 16, 72, true),
            ("struct_s48_off16", DXGI_FORMAT_UNKNOWN, 48, 16, 144, true),
        ];
        for (idx, &(label, fmt, stride, off, size, test_uav)) in view_cases.iter().enumerate() {
            let srv_d = card::D3D12ShaderResourceViewDescByteOffset {
                format: fmt,
                view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                buffer_byte_offset: card::D3D12BufferSrvByteOffset {
                    offset: off,
                    size,
                    structure_byte_stride: stride,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            };
            (Interface::vtable(&dev).CreateShaderResourceView)(
                dev.as_raw(),
                src_buf.as_raw(),
                (&srv_d as *const card::D3D12ShaderResourceViewDescByteOffset).cast(),
                cslot(idx * 2),
            );
            if test_uav {
                let uav_d = card::D3D12UnorderedAccessViewDescByteOffset {
                    format: fmt,
                    view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                    buffer_byte_offset: card::D3D12BufferUavByteOffset {
                        offset: off,
                        size,
                        structure_byte_stride: stride,
                        counter_offset_in_bytes: 0,
                        flags: D3D12_BUFFER_UAV_FLAG_NONE,
                    },
                };
                (Interface::vtable(&dev).CreateUnorderedAccessView)(
                    dev.as_raw(),
                    dst_buf.as_raw(),
                    std::ptr::null_mut(),
                    (&uav_d as *const card::D3D12UnorderedAccessViewDescByteOffset).cast(),
                    cslot(idx * 2 + 1),
                );
            }
            all_errors.extend(drain_iq(&format!("BO_{label}")));
        }

        // 2b. Exercise viewcache::srv_buf_byte_offset & uav_buf_byte_offset in BOTH BypassMode::On and BypassMode::Off,
        //     including empty size==0 -> standard null view safety (including 96-bit empty UAV guard)!
        let prev_bypass = viewcache::test_set_bypass_mode(viewcache::BypassMode::On);
        for mode in [viewcache::BypassMode::On, viewcache::BypassMode::Off] {
            viewcache::test_set_bypass_mode(mode);
            let non_empty_srv = card::D3D12ShaderResourceViewDescByteOffset {
                format: DXGI_FORMAT_R32G32B32_FLOAT,
                view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                buffer_byte_offset: card::D3D12BufferSrvByteOffset {
                    offset: 4,
                    size: 36,
                    structure_byte_stride: 0,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            };
            let empty_srv = card::D3D12ShaderResourceViewDescByteOffset {
                buffer_byte_offset: card::D3D12BufferSrvByteOffset { size: 0, ..non_empty_srv.buffer_byte_offset },
                ..non_empty_srv
            };
            let non_empty_struct_uav = card::D3D12UnorderedAccessViewDescByteOffset {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                    offset: 16,
                    size: 36,
                    structure_byte_stride: 12,
                    counter_offset_in_bytes: 0,
                    flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            };
            let empty_struct_uav = card::D3D12UnorderedAccessViewDescByteOffset {
                buffer_byte_offset: card::D3D12BufferUavByteOffset { size: 0, ..non_empty_struct_uav.buffer_byte_offset },
                ..non_empty_struct_uav
            };
            let non_empty_typed_uav = card::D3D12UnorderedAccessViewDescByteOffset {
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                    offset: 16,
                    size: 48,
                    structure_byte_stride: 0,
                    counter_offset_in_bytes: 0,
                    flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            };
            let empty_f3_uav = card::D3D12UnorderedAccessViewDescByteOffset {
                format: DXGI_FORMAT_R32G32B32_FLOAT,
                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                    offset: 4,
                    size: 0,
                    structure_byte_stride: 0,
                    counter_offset_in_bytes: 0,
                    flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            };
            viewcache::srv_buf_byte_offset(&dev, src_buf.as_raw(), &non_empty_srv, cslot(24), 0x1000, false, Some(buf_bytes));
            viewcache::srv_buf_byte_offset(&dev, src_buf.as_raw(), &empty_srv, cslot(25), 0x1000, false, Some(buf_bytes));
            viewcache::uav_buf_byte_offset(&dev, dst_buf.as_raw(), std::ptr::null_mut(), &non_empty_struct_uav, cslot(26), 0x1000, Some(buf_bytes));
            viewcache::uav_buf_byte_offset(&dev, dst_buf.as_raw(), std::ptr::null_mut(), &empty_struct_uav, cslot(27), 0x1000, Some(buf_bytes));
            viewcache::uav_buf_byte_offset(&dev, dst_buf.as_raw(), std::ptr::null_mut(), &non_empty_typed_uav, cslot(28), 0x1000, Some(buf_bytes));
            viewcache::uav_buf_byte_offset(&dev, dst_buf.as_raw(), std::ptr::null_mut(), &empty_f3_uav, cslot(29), 0x1000, Some(buf_bytes));
            all_errors.extend(drain_iq(&format!("BO_viewcache_{mode:?}")));
        }
        viewcache::test_set_bypass_mode(prev_bypass);

        // 2c. Real GPU compute shader execution & readback proving exact float3, float4 & structured values!
        //     Shader copies 3 elements from SRV t0 -> UAV u0 (both bound via descriptor table).
        let compile_cs = |src: &str| -> Vec<u8> {
            let mut code: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            let r = D3DCompile(
                src.as_ptr() as *const _,
                src.len(),
                s!("bo-cs"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut err),
            );
            if r.is_err() {
                let msg = err.map_or_else(String::new, |e| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned()
                });
                panic!("D3DCompile failed: {msg}");
            }
            let b = code.unwrap();
            std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()).to_vec()
        };
        // Buffer<float3> (typed R32G32B32_FLOAT byte-offset SRV) -> RWStructuredBuffer<float3> (stride=12 byte-offset UAV)
        let cs_f3_to_s12 = compile_cs(
            "Buffer<float3> src : register(t0);\n\
             RWStructuredBuffer<float3> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );
        let cs_f4 = compile_cs(
            "Buffer<float4> src : register(t0);\n\
             RWBuffer<float4> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );
        let cs_s12 = compile_cs(
            "struct S12 { uint a; uint b; uint c; };\n\
             StructuredBuffer<S12> src : register(t0);\n\
             RWStructuredBuffer<S12> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );
        let cs_s20 = compile_cs(
            "struct S20 { uint d[5]; };\n\
             StructuredBuffer<S20> src : register(t0);\n\
             RWStructuredBuffer<S20> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );
        let cs_s24 = compile_cs(
            "struct S24 { uint d[6]; };\n\
             StructuredBuffer<S24> src : register(t0);\n\
             RWStructuredBuffer<S24> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );
        let cs_s48 = compile_cs(
            "struct S48 { uint d[12]; };\n\
             StructuredBuffer<S48> src : register(t0);\n\
             RWStructuredBuffer<S48> dst : register(u0);\n\
             [numthreads(3, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x]; }\n",
        );

        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 1,
            },
        ];
        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let mut rs_blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(
            &D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &param,
                ..Default::default()
            },
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut rs_blob,
            None,
        )
        .unwrap();
        let rs_blob = rs_blob.unwrap();
        let root: ID3D12RootSignature = dev
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize()),
            )
            .unwrap();
        let make_pso = |bc: &[u8]| -> ID3D12PipelineState {
            dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bc.as_ptr() as _, BytecodeLength: bc.len() },
                ..Default::default()
            })
            .unwrap()
        };
        let pso_f3_s12 = make_pso(&cs_f3_to_s12);
        let pso_f4 = make_pso(&cs_f4);
        let pso_s12 = make_pso(&cs_s12);
        let pso_s20 = make_pso(&cs_s20);
        let pso_s24 = make_pso(&cs_s24);
        let pso_s48 = make_pso(&cs_s48);

        let q: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut fval = 0u64;

        // Place test pairs in distinct non-overlapping ranges of dst_buf so we can verify exact writes & zero neighbor corruption:
        // (label, pso, srv_fmt, srv_stride, uav_fmt, uav_stride, src_off, dst_off, size_bytes)
        let gpu_checks: &[(&str, &ID3D12PipelineState, DXGI_FORMAT, u32, DXGI_FORMAT, u32, u64, u64, u64)] = &[
            ("f3_off4_to_s12", &pso_f3_s12, DXGI_FORMAT_R32G32B32_FLOAT, 0, DXGI_FORMAT_UNKNOWN, 12, 4, 256 + 4, 36),
            ("f3_off16_to_s12", &pso_f3_s12, DXGI_FORMAT_R32G32B32_FLOAT, 0, DXGI_FORMAT_UNKNOWN, 12, 16, 384 + 16, 36),
            ("f3_off20_to_s12", &pso_f3_s12, DXGI_FORMAT_R32G32B32_FLOAT, 0, DXGI_FORMAT_UNKNOWN, 12, 20, 512 + 20, 36),
            ("f4_off16", &pso_f4, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, 640 + 16, 48),
            ("s12_off4", &pso_s12, DXGI_FORMAT_UNKNOWN, 12, DXGI_FORMAT_UNKNOWN, 12, 4, 768 + 4, 36),
            ("s12_off16", &pso_s12, DXGI_FORMAT_UNKNOWN, 12, DXGI_FORMAT_UNKNOWN, 12, 16, 896 + 16, 36),
            ("s20_off4", &pso_s20, DXGI_FORMAT_UNKNOWN, 20, DXGI_FORMAT_UNKNOWN, 20, 4, 1024 + 4, 60),
            ("s24_off8", &pso_s24, DXGI_FORMAT_UNKNOWN, 24, DXGI_FORMAT_UNKNOWN, 24, 8, 1280 + 8, 72),
            ("s48_off16", &pso_s48, DXGI_FORMAT_UNKNOWN, 48, DXGI_FORMAT_UNKNOWN, 48, 16, 1536 + 16, 144),
        ];

        // Upload src_buf from up_buf (dst_buf starts zero-initialized on DEFAULT heap).
        list.CopyBufferRegion(&src_buf, 0, &up_buf, 0, buf_bytes);
        let to_read = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&src_buf),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[to_read]);
        list.SetDescriptorHeaps(&[Some(view_heap.clone())]);
        list.SetComputeRootSignature(&root);

        for (i, &(_label, pso, srv_fmt, srv_stride, uav_fmt, uav_stride, src_off, dst_off, size)) in gpu_checks.iter().enumerate() {
            let slot_base = 34 + i * 2;
            let srv_d = card::D3D12ShaderResourceViewDescByteOffset {
                format: srv_fmt,
                view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
                shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                buffer_byte_offset: card::D3D12BufferSrvByteOffset {
                    offset: src_off,
                    size,
                    structure_byte_stride: srv_stride,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            };
            let uav_d = card::D3D12UnorderedAccessViewDescByteOffset {
                format: uav_fmt,
                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                    offset: dst_off,
                    size,
                    structure_byte_stride: uav_stride,
                    counter_offset_in_bytes: 0,
                    flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            };
            (Interface::vtable(&dev).CreateShaderResourceView)(
                dev.as_raw(),
                src_buf.as_raw(),
                (&srv_d as *const card::D3D12ShaderResourceViewDescByteOffset).cast(),
                cslot(slot_base),
            );
            (Interface::vtable(&dev).CreateUnorderedAccessView)(
                dev.as_raw(),
                dst_buf.as_raw(),
                std::ptr::null_mut(),
                (&uav_d as *const card::D3D12UnorderedAccessViewDescByteOffset).cast(),
                cslot(slot_base + 1),
            );
            list.SetPipelineState(pso);
            list.SetComputeRootDescriptorTable(0, gslot(slot_base));
            list.Dispatch(1, 1, 1);
        }

        let to_copy = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&dst_buf),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[to_copy]);
        list.CopyBufferRegion(&rb_buf, 0, &dst_buf, 0, buf_bytes);
        list.Close().unwrap();
        q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        fval += 1;
        q.Signal(&fence, fval).unwrap();
        while fence.GetCompletedValue() < fval {
            std::thread::yield_now();
        }

        // Verify exact GPU readback bytes AND untouched guard words before/after each range!
        let mut p = std::ptr::null_mut();
        rb_buf.Map(0, None, Some(&mut p)).unwrap();
        let rb_words = std::slice::from_raw_parts(p as *const u32, (buf_bytes / 4) as usize);
        for &(label, _pso, _sf, _ss, _uf, _us, src_off, dst_off, size) in gpu_checks {
            let n_words = (size / 4) as usize;
            let src_w = (src_off / 4) as usize;
            let dst_w = (dst_off / 4) as usize;
            assert_eq!(rb_words[dst_w - 1], 0, "{label}: guard word before range corrupted");
            assert_eq!(rb_words[dst_w + n_words], 0, "{label}: guard word after range corrupted");
            for k in 0..n_words {
                let want = (1000.0f32 + (src_w + k) as f32).to_bits();
                let got = rb_words[dst_w + k];
                assert_eq!(
                    got, want,
                    "{label}: dword[{k}] mismatch (want {}, got {})",
                    f32::from_bits(want), f32::from_bits(got)
                );
            }
            eprintln!("  GPU readback {label} (src_off={src_off}, dst_off={dst_off}, size={size}): EXACT MATCH");
        }
        rb_buf.Unmap(0, None);

        all_errors.extend(drain_iq("BO_gpu_readback"));
        assert!(
            all_errors.is_empty(),
            "tight_alignment_and_byte_offset_views_on_card raised {} D3D12 debug error(s):\n{}",
            all_errors.len(),
            all_errors.join("\n")
        );
        eprintln!("tight_alignment_and_byte_offset_views_on_card: PASSED with 0 D3D12 Debug Layer errors");
    }

    card::set_tight_alignment_tier(prev_ta_tier);
    card::test_set_tight_alignment_env(None);
    card::set_byte_offset_views_supported(prev_bo);
    card::test_set_byte_offset_views_env(None);
}
