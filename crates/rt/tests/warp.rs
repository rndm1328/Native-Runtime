//! The 7 answers proven on the software renderer (WARP) against a processor reference: builds,
//! refits, compaction, rehydrate and a ray query, all through `rt::exports()` as the game calls
//! them, with game addresses that are not card addresses (they reach the card only through the
//! provider's home lookup, and destinations have no home at all).

use std::ffi::c_void;
use std::sync::Mutex;

use rt::BatchedDesc2;
use windows::core::{Interface, GUID, HRESULT, PCWSTR};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

static LOCK: Mutex<()> = Mutex::new(());
/// Every address the builder asked a home for.
static ASKED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static RESTORES: Mutex<u32> = Mutex::new(0);

const GAME: u64 = 0x10_0000_0000;
/// Destinations: game addresses with nothing behind them.
const DEST: u64 = 0x5_0000_0000;

/// The home lookup the answers use (`mem`'s, over buffers registered with `mem::set_home`),
/// recording every address asked.
fn home(a: u64, bytes: u64) -> Option<u64> {
    ASKED.lock().unwrap().push(a);
    rt::mem_home(a, bytes)
}

fn count(name: &str) -> u64 {
    host::counters().iter().find(|(n, _)| *n == name).map_or(0, |c| c.1)
}

fn export(prefix: &str) -> *const c_void {
    rt::exports().iter().find(|e| e.name.starts_with(prefix)).unwrap_or_else(|| panic!("no export {prefix}")).addr
}

struct Gpu {
    dev: ID3D12Device5,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    value: u64,
    keep: Vec<ID3D12Resource>,
    next_game: u64,
}

impl Gpu {
    fn new() -> Gpu {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            // The card only through the orchestrator's probe: RT_HW_ADAPTER=<DXGI adapter index>.
            let a: IDXGIAdapter1 = match std::env::var("RT_HW_ADAPTER") {
                Ok(i) => f.EnumAdapters1(i.parse().unwrap()).unwrap(),
                Err(_) => {
                    let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
                    assert!(a.GetDesc1().unwrap().Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0, "not the software renderer");
                    a
                }
            };
            // Direct3D 12's debug layer is on unless RT_NO_DEBUG_LAYER is set; its errors fail the test.
            if std::env::var_os("RT_NO_DEBUG_LAYER").is_none() {
                let mut d: Option<ID3D12Debug> = None;
                D3D12GetDebugInterface(&mut d).expect("the debug layer (Graphics Tools) or RT_NO_DEBUG_LAYER");
                let d = d.unwrap();
                d.EnableDebugLayer();
                if std::env::var_os("RT_GBV").is_some() {
                    d.cast::<ID3D12Debug1>().unwrap().SetEnableGPUBasedValidation(true);
                }
            }
            let mut dev: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            Gpu { dev, queue, alloc, list, fence, value: 0, keep: vec![], next_game: GAME }
        }
    }
    fn submit(&mut self) {
        unsafe {
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            self.fence.SetEventOnCompletion(self.value, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            self.dev.GetDeviceRemovedReason().unwrap();
            self.debug_messages();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
        }
    }
    fn debug_messages(&self) {
        unsafe {
            let Ok(q) = self.dev.cast::<ID3D12InfoQueue>() else { return };
            let mut errors = vec![];
            for i in 0..q.GetNumStoredMessages() {
                let mut n = 0;
                q.GetMessage(i, None, &mut n).unwrap();
                let mut buf = vec![0u64; n.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                q.GetMessage(i, Some(m), &mut n).unwrap();
                let text = String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription as *const u8, (*m).DescriptionByteLength.saturating_sub(1)));
                if (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    errors.push(text.into_owned());
                } else if (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0 {
                    eprintln!("d3d12 warning: {text}");
                }
            }
            q.ClearStoredMessages();
            assert!(errors.is_empty(), "debug layer: {errors:#?}");
        }
    }
    /// A processor-visible buffer the card can also write, given a game address. Returns
    /// (game address, mapped pointer).
    fn game_buffer(&mut self, bytes: &[u8], size: u64) -> (u64, *mut u8) {
        unsafe {
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let size = size.max(bytes.len() as u64).max(256);
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            let p = p as *mut u8;
            std::ptr::write_bytes(p, 0, size as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            let g = self.next_game;
            self.next_game += 0x1000_0000;
            mem::set_home(g as usize, size as usize, &r, 0);
            self.keep.push(r);
            (g, p)
        }
    }
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)).to_vec() }
}

impl Gpu {
    /// A game buffer homed at the address the processor reads it at (as the game's own memory
    /// is: one address for the processor and the card), for geometry the builder unpacks from the
    /// game's memory. Returns that address.
    fn game_bytes_in_place(&mut self, bytes: &[u8]) -> u64 {
        let (_, p) = self.game_buffer(bytes, 0);
        let r = self.keep.last().unwrap().clone();
        unsafe { mem::set_home(p as usize, bytes.len().max(256), &r, 0) };
        p as u64
    }
}

/// `quad(0.)` in the two forms only the game's builder reads: its indices as a cluster stream
/// (index format R16_TYPELESS; one cluster, pool 0..4, triangles 0 1 2 and 0 2 3) and its
/// vertices quantized (vertex format R32G32_FLOAT, 8 bytes each, the header just before them,
/// axis order 0: the 16-bit part is x). `turned`: bit 15 of the stride. It names 2 vertices, as
/// the game names counts below its indices (its builder is told no count).
fn packed_quad(g: &mut Gpu, turned: bool) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    let mut stream: Vec<u8> = Vec::new();
    for w in [0x8000_0001u32, 2, 4, 0, 0, 0, 0, 2 << 14 | 1 << 7, 3 << 14 | 2 << 7] {
        stream.extend_from_slice(&w.to_le_bytes());
    }
    for v in [0u16, 1, 2, 3] {
        stream.extend_from_slice(&v.to_le_bytes());
    }
    // Before the vertices: 96 bytes of something else, then origin (z, y, x), the order word,
    // scale (z, y, x) and a word not read.
    let mut verts = vec![0xa5u8; 96];
    for f in [0.0f32, -1.0, -1.0] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    verts.extend_from_slice(&0u32.to_le_bytes());
    for f in [1.0f32, 0.5, 0.5, 0.0] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    // (x, y) in quarter steps of the scale: -1 is 0, 1 is 4; z stays 0.
    for (qx, qy) in [(0u32, 0u32), (4, 0), (4, 4), (0, 4)] {
        let (w0, w1) = (qy & 0xff, qx << 16 | qy >> 8);
        verts.extend_from_slice(&w0.to_le_bytes());
        verts.extend_from_slice(&w1.to_le_bytes());
    }
    let ib = g.game_bytes_in_place(&stream);
    let vb = g.game_bytes_in_place(&verts) + 128;
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: DXGI_FORMAT_R16_TYPELESS,
                VertexFormat: DXGI_FORMAT_R32G32_FLOAT,
                IndexCount: 6,
                VertexCount: 2,
                IndexBuffer: ib,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: if turned { 0x8008 } else { 8 } },
                ..Default::default()
            },
        },
    }
}

// ---- the scene and its processor reference ----

type V3 = [f32; 3];

/// Triangles of a bottom-level structure: (vertices, indices or none).
struct Mesh {
    v: Vec<V3>,
    i: Option<Vec<u32>>,
}
impl Mesh {
    fn tris(&self) -> Vec<[V3; 3]> {
        match &self.i {
            Some(i) => i.chunks(3).map(|t| [self.v[t[0] as usize], self.v[t[1] as usize], self.v[t[2] as usize]]).collect(),
            None => self.v.chunks(3).map(|t| [t[0], t[1], t[2]]).collect(),
        }
    }
}

fn quad(z: f32) -> Mesh {
    Mesh { v: vec![[-1., -1., z], [1., -1., z], [1., 1., z], [-1., 1., z]], i: Some(vec![0, 1, 2, 0, 2, 3]) }
}
fn tri() -> Mesh {
    Mesh { v: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]], i: None }
}

/// Instances: (mesh index, translation).
fn reference(meshes: &[&Mesh], inst: &[(usize, V3)], rays: &[(V3, V3)]) -> Vec<Option<(f32, u32, u32)>> {
    let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: V3, b: V3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    rays.iter()
        .map(|(o, d)| {
            let mut best: Option<(f32, u32, u32)> = None;
            for (ii, (m, t)) in inst.iter().enumerate() {
                for (pi, tr) in meshes[*m].tris().iter().enumerate() {
                    let p: Vec<V3> = tr.iter().map(|v| [v[0] + t[0], v[1] + t[1], v[2] + t[2]]).collect();
                    let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
                    let h = cross(*d, e2);
                    let a = dot(e1, h);
                    if a.abs() < 1e-9 {
                        continue;
                    }
                    let s = sub(*o, p[0]);
                    let u = dot(s, h) / a;
                    let q = cross(s, e1);
                    let v = dot(*d, q) / a;
                    let tt = dot(e2, q) / a;
                    if u >= 0. && v >= 0. && u + v <= 1. && tt > 0. && best.map_or(true, |b| tt < b.0) {
                        best = Some((tt, ii as u32, pi as u32));
                    }
                }
            }
            best
        })
        .collect()
}

fn rays() -> Vec<(V3, V3)> {
    // 8 x 8 rays straight down +z over x in [-2, 4], y in [-1.6, 1.6]; jittered off the edges.
    (0..64).map(|k| ([-2.0 + (k % 8) as f32 * 0.83 + 0.013, -1.6 + (k / 8) as f32 * 0.45 + 0.007, 0.], [0., 0., 1.])).collect()
}

fn instance_desc(blas_game: u64, t: V3, id: u32) -> D3D12_RAYTRACING_INSTANCE_DESC {
    D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: [1., 0., 0., t[0], 0., 1., 0., t[1], 0., 0., 1., t[2]],
        _bitfield1: id | (0xff << 24),
        _bitfield2: 0,
        AccelerationStructure: blas_game,
    }
}

// ---- the query shader (DXC from the Windows SDK, loaded by path: tests only) ----

const QUERY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer outp : register(u0);
ByteAddressBuffer instances : register(t2);
ByteAddressBuffer geometry : register(t3);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    RayDesc r;
    r.Origin = asfloat(rays.Load3(i * 32));
    r.Direction = asfloat(rays.Load3(i * 32 + 16));
    r.TMin = 0;
    r.TMax = 1e30;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) q.CommitNonOpaqueTriangleHit();
    }
    uint4 res = uint4(0, 0, 0, 0);
    uint4 after = uint4(0, 0, 0, 0);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        res = uint4(1, asuint(q.CommittedRayT()), q.CommittedInstanceIndex(), q.CommittedPrimitiveIndex());
        uint2 tail = instances.Load2(q.CommittedInstanceIndex() * 80 + 64);
        uint2 vb = geometry.Load2((tail.x + q.CommittedGeometryIndex()) * 48);
        after = uint4(vb, tail.y, tail.x);
    }
    outp.Store4(i * 32, res);
    outp.Store4(i * 32 + 16, after);
    // The third instance names a structure we never built.
    if (i == 0) outp.Store4(64 * 32, instances.Load4(2 * 80 + 64));
}
"#;

fn dxc_compile(src: &str) -> Vec<u8> {
    if let Ok(dir) = std::env::var("RT_DXC_DIR") {
        unsafe {
            let w = |s: String| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
            // dxil.dll first, so the compiler signs what it makes.
            LoadLibraryW(PCWSTR(w(format!(r"{dir}\dxil.dll")).as_ptr())).expect("dxil.dll (set RT_DXC_DIR or VICTORY_DXC)");
            let m: HMODULE = LoadLibraryW(PCWSTR(w(format!(r"{dir}\dxcompiler.dll")).as_ptr())).expect("dxcompiler.dll (set RT_DXC_DIR or VICTORY_DXC)");
            type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
            let create: Create = std::mem::transmute(GetProcAddress(m, windows::core::s!("DxcCreateInstance")).unwrap());
            let mut p = std::ptr::null_mut();
            create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut p).ok().unwrap();
            let c = IDxcCompiler3::from_raw(p);
            let args: Vec<Vec<u16>> = ["-T", "cs_6_5", "-E", "main"].iter().map(|a| w(a.to_string())).collect();
            let argp: Vec<PCWSTR> = args.iter().map(|a| PCWSTR(a.as_ptr())).collect();
            let buf = DxcBuffer { Ptr: src.as_ptr() as *const c_void, Size: src.len(), Encoding: DXC_CP_UTF8.0 };
            let r: IDxcResult = c.Compile(&buf, Some(&argp), None).unwrap();
            if r.GetStatus().unwrap().is_err() {
                let mut e: Option<IDxcBlobUtf8> = None;
                r.GetOutput(DXC_OUT_ERRORS, &mut None, &mut e).unwrap();
                let e = e.unwrap();
                panic!("dxc: {}", String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())));
            }
            let mut o: Option<IDxcBlob> = None;
            r.GetOutput(DXC_OUT_OBJECT, &mut None, &mut o).unwrap();
            let o = o.unwrap();
            return std::slice::from_raw_parts(o.GetBufferPointer() as *const u8, o.GetBufferSize()).to_vec();
        }
    }
    let dxc = shader::dxc::Dxc::new().expect("DXC (install Windows SDK or set VICTORY_DXC / RT_DXC_DIR)");
    dxc.compile(src, "cs_6_5", &[]).expect("dxc compile")
}

/// The walk emitter's text in the hook's terms (`uint v{n}` / `s{n}`): registers set from the
/// rays, the emitted region, its outputs stored as `QUERY` stores them.
fn walk_shader(region: &shader::walks::Region) -> String {
    format!(
        r#"
RaytracingAccelerationStructure WALK_TLAS : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer outp : register(u0);
ByteAddressBuffer instances : register(t2);
ByteAddressBuffer geometry : register(t3);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    uint3 o = rays.Load3(i * 32);
    uint3 d = rays.Load3(i * 32 + 16);
    uint v0 = o.x, v1 = o.y, v2 = o.z, v3 = d.x, v4 = d.y, v5 = d.z, v6 = asuint(1e30f);
    uint v7 = 7, v8 = 7, v9 = 7, v10 = 7, v11 = 7, v12 = 7;
    uint s3 = 0xc5u << 24, s5 = 0;
{}
    uint4 res = uint4(v7, v6, v8, v9);
    uint4 after = uint4(0, 0, 0, 0);
    if (v7 == 1) {{
        uint2 tail = instances.Load2(v8 * 80 + 64);
        uint2 vb = geometry.Load2((tail.x + v10) * 48);
        after = uint4(vb, tail.y, tail.x);
    }}
    outp.Store4(i * 32, res);
    outp.Store4(i * 32 + 16, after);
    if (i == 0) outp.Store4(64 * 32, instances.Load4(2 * 80 + 64));
}}
"#,
        shader::walks::emit(region, None)
    )
}

/// The emitted region against the processor: closest hit gives the reference's hits; first hit
/// gives the same hit or miss per ray with and without ending at the first hit; a mask of 0
/// misses everything.
fn walk_queries(g: &mut Gpu, want: &[Option<(f32, u32, u32)>], vbs: &[u64]) {
    use shader::walks::{Hit, Mask, Region};
    const V: u32 = 256;
    let region = |mask, hit| Region {
        mask,
        hit,
        origin: [V, V + 1, V + 2],
        dir: [V + 3, V + 4, V + 5],
        tmin: None,
        tmax: V + 6,
        flags: Some(5),
        hit_out: Some(V + 7),
        instance: Some(V + 8),
        geometry: Some(V + 10),
        primitive: Some(V + 9),
        bary: Some([V + 11, V + 12]),
    far: None,
    };
    let run = |g: &mut Gpu, r: &Region| Query::new(g, &rays(), &walk_shader(r)).run(g, T);
    agree(&run(g, &region(Mask::Known(0xd5), Hit::Closest)), want, vbs);
    let hits = |v: &[Option<(f32, u32, u32, u64)>]| v.iter().map(|h| h.is_some()).collect::<Vec<_>>();
    let want_hits: Vec<bool> = want.iter().map(|h| h.is_some()).collect();
    let first = run(g, &region(Mask::Computed(3), Hit::First));
    assert_eq!(hits(&first), want_hits, "first hit, ending at the first hit");
    assert_eq!(hits(&run(g, &region(Mask::Computed(3), Hit::Closest))), want_hits, "first hit, searched to the closest");
    assert!(run(g, &region(Mask::Known(0), Hit::Closest)).iter().all(|h| h.is_none()), "mask 0 visits no instance");
    eprintln!("walk emitter ok: closest agrees with the processor; first hit agrees both ways; mask passed");
}

struct Query {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    rays: u64,
    out: (u64, *mut u8),
}

impl Query {
    fn new(g: &mut Gpu, rays: &[(V3, V3)], src: &str) -> Query {
        unsafe {
            let code = dxc_compile(src);
            let p = |t, reg| D3D12_ROOT_PARAMETER { ParameterType: t, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
            let params = [p(D3D12_ROOT_PARAMETER_TYPE_SRV, 0), p(D3D12_ROOT_PARAMETER_TYPE_SRV, 1), p(D3D12_ROOT_PARAMETER_TYPE_UAV, 0), p(D3D12_ROOT_PARAMETER_TYPE_SRV, 2), p(D3D12_ROOT_PARAMETER_TYPE_SRV, 3)];
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 5, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = g.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr() as *const c_void, BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso = g.dev.CreateComputePipelineState(&pd).unwrap();
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let rb: Vec<[f32; 8]> = rays.iter().map(|(o, d)| [o[0], o[1], o[2], 0., d[0], d[1], d[2], 0.]).collect();
            let r = g.game_buffer(&bytes(&rb), 0).0;
            let out = g.game_buffer(&[], 64 * 32 + 16);
            Query { root, pso, rays: home(r, 0).unwrap(), out: (home(out.0, 0).unwrap(), out.1) }
        }
    }
    /// Per ray: (t, instance, primitive, the hit geometry's game vertex address from the tables).
    fn run(&self, g: &mut Gpu, tlas_key: u64) -> Vec<Option<(f32, u32, u32, u64)>> {
        unsafe {
            g.list.SetComputeRootSignature(&self.root);
            g.list.SetPipelineState(&self.pso);
            g.list.SetComputeRootShaderResourceView(0, rt::structure(tlas_key).unwrap());
            g.list.SetComputeRootShaderResourceView(3, rt::instance_table(tlas_key).unwrap());
            g.list.SetComputeRootShaderResourceView(4, rt::geometry_table());
            g.list.SetComputeRootShaderResourceView(1, self.rays);
            g.list.SetComputeRootUnorderedAccessView(2, self.out.0);
            g.list.Dispatch(1, 1, 1);
            g.submit();
            let o = std::slice::from_raw_parts(self.out.1 as *const [u32; 8], 64);
            let unknown = *(self.out.1.add(64 * 32) as *const [u32; 4]);
            assert_eq!(unknown[1], 0, "the instance naming no structure is marked not found");
            o.iter()
                .map(|r| {
                    if r[0] != 1 {
                        return None;
                    }
                    assert_eq!(r[6], 1, "a hit instance is marked found");
                    Some((f32::from_bits(r[1]), r[2], r[3], r[4] as u64 | (r[5] as u64) << 32))
                })
                .collect()
        }
    }
}

/// `vb`: the game vertex address of each instance's mesh.
fn agree(got: &[Option<(f32, u32, u32, u64)>], want: &[Option<(f32, u32, u32)>], vb: &[u64]) {
    let (mut hits, mut misses) = (0, 0);
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        match (g, w) {
            (Some(g), Some(w)) => {
                assert!((g.0 - w.0).abs() < 1e-4 && g.1 == w.1 && g.2 == w.2, "ray {k}: card {g:?} reference {w:?}");
                assert_eq!(g.3, vb[g.1 as usize], "ray {k}: the tables name the hit geometry");
                hits += 1;
            }
            (None, None) => misses += 1,
            _ => panic!("ray {k}: card {g:?} reference {w:?}"),
        }
    }
    assert!(hits >= 8 && misses >= 8, "scene must have hits and misses: {hits} {misses}");
}

// ---- the game's side of the calls ----

type Dtor = unsafe extern "system" fn(*mut c_void);
type Prebuild = unsafe extern "system" fn(*mut c_void, *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, *const c_void, *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO);

/// The game's builder object. The answers that take a device or a list resolve gfx's objects
/// first; these proofs call the same core (`rt::at`) with the WARP device and list.
struct Game {
    this: Box<[u64; 3]>,
    prebuild: Prebuild,
    dtor: Dtor,
}

impl Game {
    fn new(g: &Gpu) -> Game {
        unsafe {
            let mut this = Box::new([0xdead_u64; 3]);
            rt::at::make(this.as_mut_ptr() as *mut c_void, g.dev.clone());
            assert!(this[0] != 0 && this[1] == 0 && this[2] == 0, "the object holds one pointer, the rest zeroed");
            Game {
                this,
                prebuild: std::mem::transmute(export("?GetRaytracingAccelerationStructurePrebuildInfo")),
                dtor: std::mem::transmute(export("??1XboxBvhBuilder")),
            }
        }
    }
    fn this(&self) -> *mut c_void {
        self.this.as_ptr() as *mut c_void
    }
    fn build(&self, g: &Gpu, d: &[BatchedDesc2]) {
        if unsafe { rt::at::build(self.this(), &g.list, d, &home) } {
            *RESTORES.lock().unwrap() += 1;
        }
    }
    fn copy(&self, g: &Gpu, dest: u64, src: u64) {
        unsafe { rt::at::copy(self.this(), &g.list, dest, src, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT) };
    }
    fn rehydrate(&self, g: &Gpu, d: &[D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC], blobs: &[u64]) -> HRESULT {
        unsafe { rt::at::rehydrate(self.this(), &g.list, d, blobs.as_ptr(), &home) }.0
    }
}
impl Drop for Game {
    fn drop(&mut self) {
        unsafe { (self.dtor)(self.this()) };
        assert_eq!(self.this[0], 0);
    }
}

/// The game's geometry description of a mesh uploaded at game addresses.
fn geometry(g: &mut Gpu, m: &Mesh) -> (D3D12_RAYTRACING_GEOMETRY_DESC, *mut u8) {
    let (vb, vp) = g.game_buffer(&bytes(&m.v), 0);
    let mut t = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
        VertexCount: m.v.len() as u32,
        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 },
        ..Default::default()
    };
    if let Some(i) = &m.i {
        t.IndexFormat = DXGI_FORMAT_R32_UINT;
        t.IndexCount = i.len() as u32;
        t.IndexBuffer = g.game_buffer(&bytes(i), 0).0;
    }
    (D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: t } }, vp)
}

fn batched(dest: u64, src: u64, inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, post: &[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]) -> BatchedDesc2 {
    BatchedDesc2 {
        // The game's scratch address is a game address too; ours is used instead.
        desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: dest, Inputs: inputs, SourceAccelerationStructureData: src, ScratchAccelerationStructureData: DEST + 0x0f00_0000 },
        num_postbuild: post.len() as u32,
        postbuild: post.as_ptr(),
        stream_bytes: 0,
        stream: std::ptr::null(),
    }
}

fn blas_inputs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: i32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
        NumDescs: geoms.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms.as_ptr() },
    }
}

fn tlas_inputs(instances_game: u64, n: u32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(0),
        NumDescs: n,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances_game },
    }
}

const A: u64 = DEST;
const B: u64 = DEST + 0x10_0000;
const B2: u64 = DEST + 0x20_0000;
const R: u64 = DEST + 0x30_0000;
const T: u64 = DEST + 0x40_0000;
const NOWHERE: u64 = DEST + 0x50_0000;

fn no_destination_was_looked_up() {
    assert!(ASKED.lock().unwrap().iter().all(|a| !(DEST..DEST + 0x1000_0000).contains(a)), "a destination reached the home lookup");
}

#[test]
fn the_seven_names() {
    let names: Vec<&str> = rt::exports().iter().map(|e| e.name).collect();
    assert_eq!(names.len(), 7);
    assert!(rt::exports().iter().all(|e| e.dll == "XboxBvhBuilder.dll" && !e.addr.is_null()));
    for n in ["??0XboxBvhBuilder@@", "??1XboxBvhBuilder@@", "?BuildRaytracingAccelerationStructureBatched2X@", "?GetRaytracingAccelerationStructurePrebuildInfo@", "?CopyRaytracingAccelerationStructure@", "?RehydrateRaytracingAccelerationStructureBatched2X@", "?Set64BitMortonCodes@"] {
        assert!(names.iter().any(|x| x.starts_with(n)), "{n}");
    }
}

#[test]
fn build_refit_compact_rehydrate_and_query_agree_with_the_processor() {
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let q = Query::new(&mut g, &rays(), QUERY);

    // Two bottom-level structures (A refittable, B compactable) and a top level of three
    // instances, one of which names a structure that was never built.
    let mut qa = quad(0.);
    let (ga, va) = geometry(&mut g, &qa);
    let tb = tri();
    let (gb, _) = geometry(&mut g, &tb);
    let ga = [ga];
    let gb = [gb];
    let (post_game, post_ptr) = g.game_buffer(&[], 256);
    let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post_game, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
    let place = [(0usize, [0., 0., 5.]), (1usize, [3., 0., 7.])];
    let mut inst = vec![instance_desc(A, place[0].1, 0), instance_desc(B, place[1].1, 1), instance_desc(NOWHERE, [0., 0., 1.], 2)];
    let (ig, ip) = g.game_buffer(&bytes(&inst), 0);
    let tl = tlas_inputs(ig, 3);

    // Prebuild: the PC driver's own sizes.
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    let ia = blas_inputs(&ga, 1);
    unsafe { (game.prebuild)(game.this(), &ia, std::ptr::null(), &mut info) };
    let mut own = Default::default();
    unsafe { g.dev.GetRaytracingAccelerationStructurePrebuildInfo(&ia, &mut own) };
    assert!(info.ResultDataMaxSizeInBytes > 0 && info.ResultDataMaxSizeInBytes == own.ResultDataMaxSizeInBytes && info.ScratchDataSizeInBytes == own.ScratchDataSizeInBytes);

    let misses = count("rt: instances naming a structure we never built");
    let rebuilt = count("rt: refit made a full build (source missing or not updatable)");
    // One batched call holding both bottom levels and the top level, as the game sends them.
    let restores = *RESTORES.lock().unwrap();
    game.build(&g, &[batched(A, 0, ia, &[]), batched(B, 0, blas_inputs(&gb, 0), &post), batched(T, 0, tl, &[])]);
    assert_eq!(*RESTORES.lock().unwrap(), restores + 1, "the list's compute state is handed back after the instance pass");
    g.submit();
    let vbs = [unsafe { ga[0].Anonymous.Triangles.VertexBuffer.StartAddress }, unsafe { gb[0].Anonymous.Triangles.VertexBuffer.StartAddress }];
    let want = reference(&[&qa, &tb], &place, &rays());
    agree(&q.run(&mut g, T), &want, &vbs);
    eprintln!("step 1 ok: build, top-level instance pass, rays agree");
    walk_queries(&mut g, &want, &vbs);

    // The card counted the instance whose structure we never built; it is read at the next call.
    game.build(&g, &[batched(T, 0, tl, &[])]);
    g.submit();
    let m = count("rt: instances naming a structure we never built") - misses;
    eprintln!("step 2: missing instances counted by the card: {m}");
    assert!(m >= 1, "the missing instance was counted");

    // Refit: move A's vertices by +1 in z, refit in place, rebuild the top level.
    for v in qa.v.iter_mut() {
        v[2] += 1.;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes(&qa.v).as_ptr(), va, 48) };
    let before = q.run(&mut g, T);
    let refits = count("rt: refits");
    game.build(&g, &[batched(A, A, blas_inputs(&ga, 1 | 0x20), &[]), batched(T, 0, tl, &[])]);
    g.submit();
    assert_eq!(count("rt: refit made a full build (source missing or not updatable)"), rebuilt, "the refit was a refit");
    assert_eq!(count("rt: refits"), refits + 1);
    let want = reference(&[&qa, &tb], &place, &rays());
    let after = q.run(&mut g, T);
    agree(&after, &want, &vbs);
    assert!(before.iter().zip(&after).any(|(b, a)| matches!((b, a), (Some(b), Some(a)) if (a.0 - b.0 - 1.).abs() < 1e-4)), "the refit moved the hits");
    eprintln!("step 3 ok: refit moved the hits by 1");

    // Compaction: the game read the compacted size we emitted at its address, copies B to B2,
    // then builds a different structure over B's range. The top level now names B2.
    let compacted = unsafe { (post_ptr as *const u64).read_volatile() };
    eprintln!("step 4: compacted size at the game's address (custom heap, write-back, L0, as mem's coherent pools): {compacted}");
    assert!(compacted > 0, "the card's postbuild write to a processor-visible custom heap did not arrive: a fact for mem's kind 3");
    let (copies, not_ready) = (count("rt: compaction copies"), count("rt: compacted size not ready (copy sized as source)"));
    game.copy(&g, B2, B);
    g.submit();
    let c = (count("rt: compaction copies") - copies, count("rt: compacted size not ready (copy sized as source)") - not_ready);
    eprintln!("step 5: copies {}, copies whose own compacted size (read-back memory) was not ready {}", c.0, c.1);
    assert_eq!(c, (1, 0), "copied at our own compacted size");
    // The game builds over B's range a structure of the same size (the same triangle at another
    // address), so ours at B is reused in place: B2 must keep naming B's old geometry.
    let (gb_moved, _) = geometry(&mut g, &tb);
    let gb_moved = [gb_moved];
    let b_va = rt::structure(B);
    game.build(&g, &[batched(B, 0, blas_inputs(&gb_moved, 0), &[])]);
    assert_eq!(rt::structure(B), b_va, "the rebuild at B fitted and reused the structure");
    assert!(rt::structure(B2).is_some());
    inst[1].AccelerationStructure = B2;
    unsafe { std::ptr::copy_nonoverlapping(bytes(&inst).as_ptr(), ip, inst.len() * 64) };
    game.build(&g, &[batched(T, 0, tl, &[])]);
    g.submit();
    agree(&q.run(&mut g, T), &want, &vbs);

    // Rehydrate: a stored structure arrives with its geometry beside it, at R; and one whose
    // description carries no geometry.
    let found = count("rt: rehydrates whose geometry was found");
    let missing = count("rt: rehydrates whose geometry was not found");
    let blob = [0x1234_5678u64, 0x1234_9999, 0x1234_aaaa];
    let mut empty = blas_inputs(&ga, 0);
    empty.NumDescs = 0;
    let evicted = count("rt: structures evicted by a new one over their range");
    let x87 = ["rt: rehydrate bottom levels with a geometry pointer", "rt: rehydrate bottom levels whose first vertex address is not 0", "rt: rehydrate bottom levels whose first index address is not 0"].map(|n| (n, count(n)));
    // R's structure is larger than 256 bytes (a second geometry of 200 triangles behind every
    // ray), so a rebuild at R + 256 sized by our own prebuild would evict it.
    let far = Mesh { v: (0..600).map(|k| [(k % 7) as f32, (k % 5) as f32 + (k / 3) as f32 * 0.01, -100.]).collect(), i: None };
    let (gfar, _) = geometry(&mut g, &far);
    let gr = [gb[0], gfar];
    let rd = [
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: R, Inputs: blas_inputs(&gr, 0), SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0 },
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: R + 256, Inputs: blas_inputs(&ga, 0), SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0 },
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: NOWHERE + 0x1000, Inputs: empty, SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0 },
    ];
    let hr = game.rehydrate(&g, &rd, &blob);
    assert_eq!(hr, HRESULT(0));
    assert_eq!(count("rt: rehydrates whose geometry was found"), found + 2);
    // R's first geometry is not indexed, R + 256's is.
    assert_eq!(x87.map(|(n, c)| count(n) - c), [2, 2, 1]);
    eprintln!("step 6 ok: rehydrates counted found 2, not found 1");
    assert_eq!(count("rt: rehydrates whose geometry was not found"), missing + 1);
    let bad = game.rehydrate(&g, &rd[..1], &[0u64]);
    assert!(bad.is_err(), "a request without its stored blob is refused");
    inst[0].AccelerationStructure = R + 256;
    inst[1].AccelerationStructure = R;
    unsafe { std::ptr::copy_nonoverlapping(bytes(&inst).as_ptr(), ip, inst.len() * 64) };
    game.build(&g, &[batched(T, 0, tl, &[])]);
    g.submit();
    agree(&q.run(&mut g, T), &want, &vbs);
    assert_eq!(count("rt: structures evicted by a new one over their range"), evicted, "neighbours 256 bytes apart both kept");
    eprintln!("step 7 ok: compacted and rehydrated structures hit; neighbours kept");
    if std::env::var_os("VICTORY_RT_ROLE_FLAGS").is_some() {
        assert!(count("rt: build flags chosen by role (VICTORY_RT_ROLE_FLAGS)") > 0);
    }
    no_destination_was_looked_up();
    assert_eq!(count("rt: home shorter than the range a build reads"), 0);
    drop(game);
}


// ---- the far-keeping walk (the far-keeping tracers' candidate rule) as a ray query ----

const FA: u64 = DEST + 0x60_0000;
const FB: u64 = DEST + 0x70_0000;
const FT: u64 = DEST + 0x80_0000;
const FT2: u64 = DEST + 0x90_0000;

/// The emitted region with a far register: per ray (hit, committed t, far) as f32 bits, far
/// starting at 10000.0 as the tracers' set-up starts it.
fn far_shader(region: &shader::walks::Region) -> String {
    format!(
        r#"
RaytracingAccelerationStructure WALK_TLAS : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer outp : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    uint3 o = rays.Load3(i * 32);
    uint3 d = rays.Load3(i * 32 + 16);
    uint v0 = o.x, v1 = o.y, v2 = o.z, v3 = d.x, v4 = d.y, v5 = d.z, v6 = asuint(10000.0f), v13 = asuint(10000.0f);
    uint v7 = 7;
{}
    outp.Store4(i * 32, uint4(v7, v6, v13, 0));
}}
"#,
        shader::walks::emit(region, None)
    )
}

impl Query {
    /// Per ray, the first four words the shader stored.
    fn raw(&self, g: &mut Gpu, tlas_key: u64) -> Vec<[u32; 4]> {
        unsafe {
            g.list.SetComputeRootSignature(&self.root);
            g.list.SetPipelineState(&self.pso);
            g.list.SetComputeRootShaderResourceView(0, rt::structure(tlas_key).unwrap());
            g.list.SetComputeRootShaderResourceView(1, self.rays);
            g.list.SetComputeRootUnorderedAccessView(2, self.out.0);
            g.list.Dispatch(1, 1, 1);
            g.submit();
            std::slice::from_raw_parts(self.out.1 as *const [u32; 8], 64).iter().map(|r| [r[0], r[1], r[2], r[3]]).collect()
        }
    }
}

/// One opaque quad at z 5; then a non-opaque quad at z 2 in front of it, once in each winding.
/// Facing the ray, the near quad is never committed and its distance is the far value; facing
/// away, it is committed. The two windings must give the two outcomes, one each.
#[test]
fn the_far_rule_runs_as_a_ray_query() {
    use shader::walks::{Hit, Mask, Region};
    const V: u32 = 256;
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let region = Region { mask: Mask::Known(0xff), hit: Hit::Closest, origin: [V, V + 1, V + 2], dir: [V + 3, V + 4, V + 5], tmin: None, tmax: V + 6, flags: None, hit_out: Some(V + 7), instance: None, geometry: None, primitive: None, bary: None, far: Some(V + 13) };
    let q = Query::new(&mut g, &rays(), &far_shader(&region));
    let wall = quad(0.);
    let (gw, _) = geometry(&mut g, &wall);
    let gw = [gw];
    let near_ccw = quad(0.);
    let near_cw = Mesh { v: near_ccw.v.clone(), i: Some(vec![0, 2, 1, 0, 3, 2]) };
    let mut scene = |g: &mut Gpu, near: Option<&Mesh>, blas: u64, tlas: u64| {
        let mut inst = vec![instance_desc(FA, [0., 0., 5.], 0)];
        let mut b = vec![batched(FA, 0, blas_inputs(&gw, 0), &[])];
        let gn;
        if let Some(m) = near {
            let (mut d, _) = geometry(g, m);
            d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
            gn = [d];
            b.push(batched(blas, 0, blas_inputs(&gn, 0), &[]));
            inst.push(instance_desc(blas, [0., 0., 2.], 1));
        }
        let (ig, _) = g.game_buffer(&bytes(&inst), 0);
        b.push(batched(tlas, 0, tlas_inputs(ig, inst.len() as u32), &[]));
        game.build(g, &b);
        g.submit();
        q.raw(g, tlas)
    };
    let on = |k: usize| rays()[k].0[0].abs() < 1. && rays()[k].0[1].abs() < 1.;
    let f = |x: u32| f32::from_bits(x);
    let alone = scene(&mut g, None, 0, FT);
    let both: Vec<Vec<[u32; 4]>> = [&near_ccw, &near_cw].iter().zip([(FB, FT2), (FB + 0x8_0000, FT2 + 0x8_0000)]).map(|(m, (b, t))| scene(&mut g, Some(m), b, t)).collect();
    let mut kept = [0usize; 2];
    let mut n = 0;
    for k in (0..64).filter(|&k| on(k)) {
        n += 1;
        assert!(alone[k][0] == 1 && (f(alone[k][1]) - 5.).abs() < 1e-4 && f(alone[k][2]) == 10000., "ray {k} alone: {:?}", alone[k]);
        for (w, r) in both.iter().enumerate() {
            let r = r[k];
            assert_eq!(r[0], 1, "ray {k} winding {w}: a hit");
            if (f(r[1]) - 5.).abs() < 1e-4 && (f(r[2]) - 2.).abs() < 1e-4 {
                kept[w] += 1; // the near quad faced the ray: far 2, wall committed
            } else {
                assert!((f(r[1]) - 2.).abs() < 1e-4 && f(r[2]) == 10000., "ray {k} winding {w}: {r:?}");
            }
        }
    }
    assert!(n >= 4, "rays on the quads: {n}");
    assert!((kept[0] == n && kept[1] == 0) || (kept[0] == 0 && kept[1] == n), "one winding faces the ray on every ray, the other on none: {kept:?} of {n}");
    eprintln!("far rule ok on {n} rays: facing kept as far {kept:?}, facing away committed");
}

/// The game's builder's own forms (`rt::packed`) build the triangles their plain twins build:
/// the far rule's scene (an opaque wall at z 5, a non-opaque quad at z 2 whose winding decides
/// what a ray reports) with the near quad once plain in each winding and once packed (a cluster
/// stream over quantized vertices) with bit 15 of the stride clear and set. Every ray reports
/// the same for a packed quad as for its plain twin, and the two windings differ.
#[test]
fn packed_geometry_builds_what_its_plain_form_builds() {
    use shader::walks::{Hit, Mask, Region};
    const V: u32 = 256;
    const P: u64 = DEST + 0xa0_0000;
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let region = Region { mask: Mask::Known(0xff), hit: Hit::Closest, origin: [V, V + 1, V + 2], dir: [V + 3, V + 4, V + 5], tmin: None, tmax: V + 6, flags: None, hit_out: Some(V + 7), instance: None, geometry: None, primitive: None, bary: None, far: Some(V + 13) };
    let q = Query::new(&mut g, &rays(), &far_shader(&region));
    let (gw, _) = geometry(&mut g, &quad(0.));
    let gw = [gw];
    let plain = |g: &mut Gpu, i: Vec<u32>| {
        let (mut d, _) = geometry(g, &Mesh { v: quad(0.).v, i: Some(i) });
        d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        d
    };
    // Turned: first and third index of each triangle change places.
    // The plain quad again where the processor reads it, 16-bit indices, naming 2 vertices.
    let few = {
        let m = quad(0.);
        let i16: Vec<u16> = m.i.as_ref().unwrap().iter().map(|&i| i as u16).collect();
        let (vb, ib) = (g.game_bytes_in_place(&bytes(&m.v)), g.game_bytes_in_place(&bytes(&i16)));
        let mut d = plain(&mut g, vec![0, 1, 2, 0, 2, 3]);
        d.Anonymous.Triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexFormat: DXGI_FORMAT_R16_UINT, VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT, IndexCount: 6, VertexCount: 2, IndexBuffer: ib, VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 }, ..Default::default() };
        d
    };
    const RAISED: &str = "rt: geometries whose vertex count was raised to cover their largest index (the game's builder reads a vertex by its index, whatever the count)";
    let raised = count(RAISED);
    let nears = [plain(&mut g, vec![0, 1, 2, 0, 2, 3]), plain(&mut g, vec![2, 1, 0, 3, 2, 0]), packed_quad(&mut g, false), packed_quad(&mut g, true), few];
    const UNPACKED: [&str; 2] = [
        "rt: geometries whose cluster stream (index format R16_TYPELESS) was unpacked into 16-bit indices for the card",
        "rt: geometries whose quantized vertices (vertex format R32G32_FLOAT) were unpacked into floats for the card",
    ];
    let before = UNPACKED.map(count);
    let seen: Vec<Vec<[u32; 4]>> = nears
        .iter()
        .enumerate()
        .map(|(k, near)| {
            let (wall, blas, tlas) = (P + k as u64 * 0x30_0000, P + k as u64 * 0x30_0000 + 0x10_0000, P + k as u64 * 0x30_0000 + 0x20_0000);
            let inst = [instance_desc(wall, [0., 0., 5.], 0), instance_desc(blas, [0., 0., 2.], 1)];
            let gn = [*near];
            let (ig, _) = g.game_buffer(&bytes(&inst), 0);
            game.build(&g, &[batched(wall, 0, blas_inputs(&gw, 0), &[]), batched(blas, 0, blas_inputs(&gn, 0), &[]), batched(tlas, 0, tlas_inputs(ig, 2), &[])]);
            g.submit();
            q.raw(&mut g, tlas)
        })
        .collect();
    assert_eq!(UNPACKED.map(count), [before[0] + 2, before[1] + 2], "both packed quads were unpacked, indices and vertices");
    let on: Vec<usize> = (0..64).filter(|&k| rays()[k].0[0].abs() < 1. && rays()[k].0[1].abs() < 1.).collect();
    assert!(on.len() >= 4, "rays on the quads: {}", on.len());
    assert_eq!(seen[2], seen[0], "the packed quad reports what the plain one does on every ray");
    assert_eq!(seen[3], seen[1], "turned (bit 15 of the stride), what the plain one turned does");
    assert_eq!(seen[4], seen[0], "a plain quad naming fewer vertices than its indices reach is built whole");
    assert_eq!(count(RAISED), raised + 3, "the three that named 2 vertices were told to the card with 4");
    assert!(on.iter().all(|&k| seen[0][k] != seen[1][k]), "the two windings differ on every ray on the quads");
    drop(game);
    g.submit();
}

/// The game compacts a structure that allows updates and then refits the compacted copy in
/// place, every frame. The copy allows updates as its source did, so the refit is a refit, in
/// place. (It was made a full build sized as an uncompacted structure, about twice what the game
/// holds at the copy's destination: the neighbours behind it were evicted, run n-rt2.) And a
/// refit that must become a full build keeps the span the destination had.
#[test]
fn a_compacted_copy_of_an_updatable_structure_is_refitted_in_place() {
    const K: u64 = DEST + 0x300_0000;
    const REBUILT: &str = "rt: refit made a full build (source missing or not updatable)";
    const EVICTED: &str = "rt: structures evicted by a new one over their range";
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let (d, _) = geometry(&mut g, &quad(0.));
    let d = [d];
    let (post_game, post_ptr) = g.game_buffer(&[], 256);
    let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post_game, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
    // Built allowing updates, its compacted size asked for; then copied at that size to K + 1 MiB,
    // with a neighbour right behind the copy (where the game's allocator puts the next one).
    game.build(&g, &[batched(K, 0, blas_inputs(&d, 1), &post)]);
    g.submit();
    let compacted = unsafe { (post_ptr as *const u64).read_volatile() };
    assert!(compacted > 0);
    let (copy, behind) = (K + 0x10_0000, K + 0x10_0000 + compacted.next_multiple_of(256));
    game.copy(&g, copy, K);
    game.build(&g, &[batched(behind, 0, blas_inputs(&d, 0), &[])]);
    g.submit();
    let (rebuilt, refits, evicted, at) = (count(REBUILT), count("rt: refits"), count(EVICTED), rt::structure(copy));
    game.build(&g, &[batched(copy, copy, blas_inputs(&d, 1 | 0x20), &[])]);
    g.submit();
    assert_eq!((count(REBUILT), count("rt: refits")), (rebuilt, refits + 1), "the refit of the copy was a refit");
    assert_eq!(rt::structure(copy), at, "in place");
    assert!(rt::structure(behind).is_some() && count(EVICTED) == evicted, "the neighbour behind the copy stays");
    // A refit of a structure built without updates (the neighbour) becomes a full build: it keeps
    // the span it had, so what lies behind it (a third, 256 bytes on) stays too.
    let third = behind + 0x1_0000;
    game.build(&g, &[batched(third, 0, blas_inputs(&d, 0), &[])]);
    g.submit();
    let evicted = count(EVICTED);
    game.build(&g, &[batched(behind, behind, blas_inputs(&d, 1 | 0x20), &[])]);
    g.submit();
    assert_eq!(count(REBUILT), rebuilt + 1);
    assert!(rt::structure(third).is_some() && count(EVICTED) == evicted, "a refit made a full build evicts nothing");
    drop(game);
    g.submit();
}

/// Two destinations of one batch closer than the first one's size: placing the second evicts the
/// first (a new structure evicts what it overlaps) after the first was planned. Nothing of the
/// first is recorded (the record loop looked its structure up and panicked: the run that first
/// got its builds through ended so); the second is built.
#[test]
fn a_build_evicted_by_a_later_one_of_its_batch_is_not_recorded() {
    const K: u64 = DEST + 0x200_0000;
    const NOT_RECORDED: &str = "rt: builds not recorded: a later description of the same batch was placed over their destination";
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    // Use enough triangles that even a compact WARP BLAS exceeds 0x100 bytes so K + 0x100
    // genuinely overlaps [K, K + span) on every D3D12 runtime.
    let mut v = Vec::new();
    let mut i = Vec::new();
    for q in 0..16u32 {
        let base = q * 4;
        let x = q as f32 * 2.5;
        v.extend_from_slice(&[[x, -1., 0.], [x + 1., -1., 0.], [x + 1., 1., 0.], [x, 1., 0.]]);
        i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mesh = Mesh { v, i: Some(i) };
    let (d, _) = geometry(&mut g, &mesh);
    let d = [d];
    let inputs = blas_inputs(&d, 0);
    let mut prebuild = Default::default();
    unsafe { g.dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut prebuild) };
    assert!(prebuild.ResultDataMaxSizeInBytes > 0x100, "test mesh BLAS must exceed 0x100 bytes so K+0x100 overlaps (got {:#x})", prebuild.ResultDataMaxSizeInBytes);
    let before = count(NOT_RECORDED);
    game.build(&g, &[batched(K, 0, inputs, &[]), batched(K + 0x100, 0, inputs, &[])]);
    g.submit();
    assert_eq!(count(NOT_RECORDED), before + 1);
    assert!(rt::structure(K).is_none() && rt::structure(K + 0x100).is_some(), "the evicted one is gone, the later one built");
    drop(game);
    g.submit();
}

/// R11 (gate6a lost the card at a build): the run's errors as input, on WARP with the debug
/// layer, whose errors fail the test. Index format 53 (the typeless 16-bit form: a cluster stream
/// to the game's builder) in the prebuild query (1162) and in a build (1158) reaches the card as
/// R16_UINT over unpacked indices and builds; one whose stream cannot be read is left out and
/// counted; a geometry whose home is a texture
/// (card address 0: the null vertex and index buffers and the fault at 0x0) and one with a vertex
/// format the PC lacks are left out and named, the builds beside them still made; the debug
/// layer sees nothing wrong.
#[test]
fn the_runs_broken_geometry_never_reaches_the_card() {
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let m = quad(1.0);
    let (vb, _) = g.game_buffer(&bytes(&m.v), 0);
    let i16: Vec<u16> = m.i.as_ref().unwrap().iter().map(|&i| i as u16).collect();
    let (ib, _) = g.game_buffer(&bytes(&i16), 0);
    // The quad's indices as a cluster stream, where the processor reads them.
    let stream = packed_quad(&mut g, false);
    let stream = unsafe { stream.Anonymous.Triangles.IndexBuffer };
    let tri_as = |f: DXGI_FORMAT, ib: u64, vb: u64, vf: DXGI_FORMAT| D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                IndexFormat: f,
                VertexFormat: vf,
                IndexCount: 6,
                VertexCount: 4,
                IndexBuffer: ib,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 },
                ..Default::default()
            },
        },
    };
    // Game memory homed by a texture (a home with no card address).
    let tex_game = unsafe {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        g.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
        let r = r.unwrap();
        let at = g.next_game;
        g.next_game += 0x1000_0000;
        mem::set_home(at as usize, 256 * 256 * 4, &r, 0);
        g.keep.push(r);
        at
    };
    let tri = |ib: u64, vb: u64, vf: DXGI_FORMAT| tri_as(DXGI_FORMAT_R16_UINT, ib, vb, vf);
    const UNPACKED: &str = "rt: geometries whose cluster stream (index format R16_TYPELESS) was unpacked into 16-bit indices for the card";
    const REFUSED: &str = "rt: geometries left out: packed indices or vertices that could not be read or do not hold what the description counts";
    let (texture0, format0, unpacked0, refused0) = (count("rt: ranges a build reads whose home is a texture (no card address there: sent from the processor's memory, or the geometry left out)"), count("rt: geometries left out: a console index or vertex format with no PC form"), count(UNPACKED), count(REFUSED));
    // Format 53 over a stream; the same format over an address the processor cannot read (the
    // plain indices' game address is no memory of this process).
    let good = [tri_as(DXGI_FORMAT_R16_TYPELESS, stream, vb, DXGI_FORMAT_R32G32B32_FLOAT), tri_as(DXGI_FORMAT_R16_TYPELESS, ib, vb, DXGI_FORMAT_R32G32B32_FLOAT)];
    let mixed = [tri(tex_game, tex_game + 0x100, DXGI_FORMAT_R32G32B32_FLOAT), tri(ib, vb, DXGI_FORMAT_R32G32B32_FLOAT)];
    let no_form = [tri(ib, vb, DXGI_FORMAT_R32G32B32A32_FLOAT)];
    let mut info = Default::default();
    unsafe { (game.prebuild)(game.this(), &blas_inputs(&good, 0), std::ptr::null(), &mut info) };
    assert!(info.ResultDataMaxSizeInBytes > 0);
    unsafe { (game.prebuild)(game.this(), &blas_inputs(&no_form, 0), std::ptr::null(), &mut info) };
    game.build(&g, &[batched(A, 0, blas_inputs(&good, 0), &[]), batched(B, 0, blas_inputs(&mixed, 0), &[]), batched(B2, 0, blas_inputs(&no_form, 0), &[])]);
    g.submit();
    assert!(count("rt: ranges a build reads whose home is a texture (no card address there: sent from the processor's memory, or the geometry left out)") > texture0, "the texture's home named");
    assert!(count("rt: geometries left out: a console index or vertex format with no PC form") > format0, "the format without a PC form named");
    assert_eq!(count(UNPACKED), unpacked0 + 1, "the cluster stream reached the card as plain indices");
    assert_eq!(count(REFUSED), refused0 + 1, "the stream that cannot be read is left out, counted");
    assert!(rt::structure(A).is_some() && rt::structure(B).is_some(), "the builds beside them still made");
    drop(game);
    g.submit();
}

/// (lane F, X-708) The exports' own entry code, by name, with no device: Batched2X answers an
/// empty batch (no descriptions, or none at all) without a list or builder being touched;
/// Set64BitMortonCodes (the game ignores it, X-696) only counts the option it has no Direct3D 12
/// counterpart for.
#[test]
fn batched2x_and_morton_codes_by_their_exports() {
    type Build = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const BatchedDesc2);
    type Morton = unsafe extern "system" fn(*mut c_void, bool);
    let build: Build = unsafe { std::mem::transmute(export("?BuildRaytracingAccelerationStructureBatched2X@")) };
    let morton: Morton = unsafe { std::mem::transmute(export("?Set64BitMortonCodes@")) };
    // A builder object that was never made: any touch of it, or of the list, would stop.
    let mut this = [0u64; 3];
    let one = [unsafe { std::mem::zeroed::<BatchedDesc2>() }];
    unsafe {
        build(this.as_mut_ptr() as *mut c_void, std::ptr::null_mut(), 0, one.as_ptr());
        build(this.as_mut_ptr() as *mut c_void, std::ptr::null_mut(), 1, std::ptr::null());
    }
    assert_eq!(this, [0; 3], "the object is left as it was");
    let name = "rt: build option with no Direct3D 12 counterpart (64-bit Morton codes)";
    let before = count(name);
    unsafe {
        morton(this.as_mut_ptr() as *mut c_void, true);
        morton(this.as_mut_ptr() as *mut c_void, false);
    }
    assert_eq!(count(name), before + 2, "each call counted");
    assert_eq!(this, [0; 3], "the object is left as it was");
}

/// Multi-list / multi-queue regression: recording two batched builds on separate command lists
/// (one Direct, one Compute) before submitting either, then submitting the second list first on
/// the Compute queue (out of recording order, concurrent with the Direct queue) must not corrupt
/// scratch, key snapshots, empty BLAS, instance descriptions, or postbuild buffers, and must pass
/// the D3D12 debug layer cleanly.
#[test]
fn concurrent_lists_and_out_of_order_submit_stay_clean() {
    const BLAS_A: u64 = DEST + 0x300_0000;
    const BLAS_B: u64 = DEST + 0x310_0000;
    const BLAS_C: u64 = DEST + 0x320_0000;
    const BLAS_D: u64 = DEST + 0x330_0000;
    const TLAS_1: u64 = DEST + 0x340_0000;
    const TLAS_2: u64 = DEST + 0x350_0000;

    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);

    let ma = quad(1.0);
    let mb = quad(2.0);
    let (ga, _) = geometry(&mut g, &ma);
    let (gb, _) = geometry(&mut g, &mb);
    let (vba, vbb) = unsafe { (ga.Anonymous.Triangles.VertexBuffer.StartAddress, gb.Anonymous.Triangles.VertexBuffer.StartAddress) };
    let ga_arr = [ga];
    let gb_arr = [gb];

    // Step 1: build BLAS_A and BLAS_B on the direct list so they are complete before TLAS builds.
    game.build(&g, &[batched(BLAS_A, 0, blas_inputs(&ga_arr, 0), &[]), batched(BLAS_B, 0, blas_inputs(&gb_arr, 0), &[])]);
    g.submit();

    // Prepare separate Direct and Compute command lists recorded BEFORE either is submitted.
    let (q_comp, alloc_c, list_c, fence_c): (ID3D12CommandQueue, ID3D12CommandAllocator, ID3D12GraphicsCommandList4, ID3D12Fence) = unsafe {
        let q = g.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let a = g.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let l = g.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a, None).unwrap();
        let f = g.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        (q, a, l, f)
    };
    let inst1 = [instance_desc(BLAS_A, [0., 0., 5.], 0), instance_desc(BLAS_B, [3., 0., 7.], 1), instance_desc(NOWHERE, [0., 0., 1.], 2)];
    let inst2 = [instance_desc(BLAS_B, [0., 0., 5.], 0), instance_desc(BLAS_A, [3., 0., 7.], 1), instance_desc(NOWHERE, [0., 0., 1.], 2)];
    let inst1_va = g.game_buffer(&bytes(&inst1), 0).0;
    let inst2_va = g.game_buffer(&bytes(&inst2), 0).0;
    let (post1_va, post1_ptr) = g.game_buffer(&[], 256);
    let (post2_va, post2_ptr) = g.game_buffer(&[], 256);
    let post1 = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post1_va, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
    let post2 = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post2_va, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];

    // Record Direct list FIRST (caches keys snapshot on first TLAS, allocates scratch/post/ours).
    game.build(
        &g,
        &[
            batched(BLAS_C, 0, blas_inputs(&ga_arr, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0), &post1),
            batched(TLAS_1, 0, tlas_inputs(inst1_va, inst1.len() as u32), &[]),
        ],
    );
    // Record Compute list SECOND (reuses cached keys snapshot, own scratch/post/ours/empty).
    unsafe {
        rt::at::build(
            game.this(),
            &list_c,
            &[
                batched(BLAS_D, 0, blas_inputs(&gb_arr, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0), &post2),
                batched(TLAS_2, 0, tlas_inputs(inst2_va, inst2.len() as u32), &[]),
            ],
            &home,
        );
        list_c.Close().unwrap();
    }

    // Submit Compute list FIRST (reverse of recording order!), with the Direct queue waiting on
    // the GPU fence before executing its own list (so both lists were recorded concurrently and
    // run out of recording order across Direct and Compute queues).
    unsafe {
        let cmd_c: ID3D12CommandList = list_c.clone().into();
        q_comp.ExecuteCommandLists(&[Some(cmd_c)]);
        q_comp.Signal(&fence_c, 1).unwrap();
        g.queue.Wait(&fence_c, 1).unwrap();
    }
    g.submit();
    unsafe {
        if fence_c.GetCompletedValue() < 1 {
            let ev = CreateEventW(None, false, false, None).unwrap();
            fence_c.SetEventOnCompletion(1, ev).unwrap();
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
        }
        drop((list_c, alloc_c, q_comp, fence_c));
    }

    let c1 = unsafe { (post1_ptr as *const u64).read_volatile() };
    let c2 = unsafe { (post2_ptr as *const u64).read_volatile() };
    assert!(c1 > 0 && c2 > 0, "both queues wrote valid compacted sizes: c1={c1}, c2={c2}");

    // Verify both TLAS_1 and TLAS_2 produce exact ray-hit agreement against CPU reference.
    let q = Query::new(&mut g, &rays(), QUERY);
    let place1 = [(0usize, [0., 0., 5.]), (1usize, [3., 0., 7.])];
    let place2 = [(1usize, [0., 0., 5.]), (0usize, [3., 0., 7.])];
    let want1 = reference(&[&ma, &mb], &place1, &rays());
    let want2 = reference(&[&ma, &mb], &place2, &rays());
    agree(&q.run(&mut g, TLAS_1), &want1, &[vba, vbb]);
    agree(&q.run(&mut g, TLAS_2), &want2, &[vbb, vba]);

    drop(game);
    g.submit();
}

/// Regression for D3D12 error 1158: updating a compacted updatable BLAS (in-place or out-of-place)
/// or updating a TLAS whose instance count grew past its initial slot must reserve at least the
/// driver's `ResultDataMaxSizeInBytes`, preserve game-space neighbor spans on relocation, and pass
/// the D3D12 debug layer with zero errors.
#[test]
fn updates_reserve_driver_prebuild_size_on_compacted_and_growing_structures() {
    const BLAS_SRC: u64 = DEST + 0x500_0000;
    const BLAS_COMP: u64 = DEST + 0x520_0000;
    const BLAS_OUT: u64 = DEST + 0x540_0000;
    const TLAS_CHECK: u64 = DEST + 0x560_0000;
    const TLAS_GROW: u64 = DEST + 0x580_0000;

    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);

    // Build a multi-triangle BLAS with ALLOW_UPDATE | ALLOW_COMPACTION so compaction shrinks it
    // noticeably below ResultDataMaxSizeInBytes.
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    for k in 0..128u32 {
        let z = 4.0 + (k as f32) * 0.01;
        let b = k * 3;
        verts.extend([[-1.0, -1.0, z], [1.0, -1.0, z], [0.0, 1.0, z]]);
        idx.extend([b, b + 1, b + 2]);
    }
    let mesh = Mesh { v: verts, i: Some(idx) };
    let (gd, vp) = geometry(&mut g, &mesh);
    let vb_va = unsafe { gd.Anonymous.Triangles.VertexBuffer.StartAddress };
    let gd_arr = [gd];

    let allow_both = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
    let (post_va, post_ptr) = g.game_buffer(&[], 256);
    let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
        DestBuffer: post_va,
        InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
    }];
    game.build(&g, &[batched(BLAS_SRC, 0, blas_inputs(&gd_arr, allow_both), &post)]);
    g.submit();
    let compacted = unsafe { (post_ptr as *const u64).read_volatile() };
    assert!(compacted > 0, "compacted size must be written");

    // Compact BLAS_SRC -> BLAS_COMP, then place a neighbor immediately after BLAS_COMP + compacted
    // (aligned to 256) in game address space to confirm in-place relocation preserves `span`.
    let neighbor_key = BLAS_COMP + ((compacted + 255) & !255);
    let nb_mesh = quad(1.0);
    let (nb_g, _) = geometry(&mut g, &nb_mesh);
    let nb_arr = [nb_g];
    game.copy(&g, BLAS_COMP, BLAS_SRC);
    game.build(&g, &[batched(neighbor_key, 0, blas_inputs(&nb_arr, 0), &[])]);
    g.submit();
    assert!(rt::structure(BLAS_COMP).is_some() && rt::structure(neighbor_key).is_some());

    // Shift vertices slightly, then refit BLAS_COMP both OUT-OF-PLACE (into BLAS_OUT) and IN-PLACE
    // (into BLAS_COMP). Both must reserve >= ResultDataMaxSizeInBytes without D3D12 error 1158,
    // and the in-place relocation must not evict `neighbor_key`.
    let mut moved = mesh.v.clone();
    for v in &mut moved {
        v[2] += 1.0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes(&moved).as_ptr(), vp, bytes(&moved).len());
    }
    let upd_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
    game.build(&g, &[batched(BLAS_OUT, BLAS_COMP, blas_inputs(&gd_arr, upd_flags), &[])]);
    g.submit();
    assert!(rt::structure(BLAS_OUT).is_some(), "out-of-place update from compacted source succeeded");

    game.build(&g, &[batched(BLAS_COMP, BLAS_COMP, blas_inputs(&gd_arr, upd_flags), &[])]);
    g.submit();
    assert!(rt::structure(BLAS_COMP).is_some(), "in-place update of compacted BLAS succeeded");
    assert!(rt::structure(neighbor_key).is_some(), "in-place relocation must preserve span and not evict neighbor");

    // Build a TLAS referencing the refit BLAS_COMP + BLAS_OUT to verify both are valid for tracing.
    let inst = [instance_desc(BLAS_COMP, [0., 0., 0.], 0), instance_desc(BLAS_OUT, [2.5, 0., 0.], 1), instance_desc(NOWHERE, [0., 0., 1.], 2)];
    let inst_va = g.game_buffer(&bytes(&inst), 0).0;
    game.build(&g, &[batched(TLAS_CHECK, 0, tlas_inputs(inst_va, inst.len() as u32), &[])]);
    g.submit();
    let moved_mesh = Mesh { v: moved, i: mesh.i };
    let q = Query::new(&mut g, &rays(), QUERY);
    let want = reference(&[&moved_mesh], &[(0, [0., 0., 0.]), (0, [2.5, 0., 0.])], &rays());
    agree(&q.run(&mut g, TLAS_CHECK), &want, &[vb_va, vb_va]);

    // Growing TLAS test: build an updatable TLAS with 2 instances (gets the 2 MiB floor), then
    // update it in-place with enough instances to exceed 2 MiB so the driver's ResultDataMaxSizeInBytes
    // forces slot relocation instead of writing past the initial 2 MiB slot.
    let small_inst = [instance_desc(BLAS_COMP, [0., 0., 0.], 0), instance_desc(BLAS_OUT, [2.5, 0., 0.], 1)];
    let small_va = g.game_buffer(&bytes(&small_inst), 0).0;
    let mut small_in = tlas_inputs(small_va, small_inst.len() as u32);
    small_in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    game.build(&g, &[batched(TLAS_GROW, 0, small_in, &[])]);
    g.submit();

    let big_n: u32 = 24_000;
    let big_inst: Vec<D3D12_RAYTRACING_INSTANCE_DESC> = (0..big_n).map(|i| instance_desc(BLAS_COMP, [(i % 64) as f32 * 0.1, (i / 64) as f32 * 0.1, 0.], i)).collect();
    let big_va = g.game_buffer(&bytes(&big_inst), 0).0;
    let mut big_in = tlas_inputs(big_va, big_n);
    big_in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    let va_before = rt::structure(TLAS_GROW).unwrap();
    game.build(&g, &[batched(TLAS_GROW, TLAS_GROW, big_in, &[])]);
    g.submit();
    let va_after = rt::structure(TLAS_GROW).unwrap();
    let mut pre = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { g.dev.GetRaytracingAccelerationStructurePrebuildInfo(&big_in, &mut pre) };
    if pre.ResultDataMaxSizeInBytes > (2 << 20) {
        assert_ne!(va_before, va_after, "growing TLAS past 2 MiB must relocate to a larger slot");
    }

    drop(game);
    g.submit();
}

/// The calls of one list recording share one scratch buffer and one pair of size-report buffers
/// (`rt::builder::in_recording`): what they build, refit and report is what calls with buffers of
/// their own do, and a new recording takes its own.
#[test]
fn the_calls_of_a_recording_share_buffers_and_build_the_same() {
    let _l = LOCK.lock().unwrap();
    let mut g = Gpu::new();
    let game = Game::new(&g);
    let q = Query::new(&mut g, &rays(), QUERY);
    let mut qa = quad(0.);
    let (ga, va) = geometry(&mut g, &qa);
    let tb = tri();
    let (gb, _) = geometry(&mut g, &tb);
    let (ga, gb) = ([ga], [gb]);
    let (post_game, post_ptr) = g.game_buffer(&[], 256);
    let post = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post_game, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
    let place = [(0usize, [0., 0., 5.]), (1usize, [3., 0., 7.])];
    let mut inst = vec![instance_desc(A, place[0].1, 0), instance_desc(B, place[1].1, 1), instance_desc(NOWHERE, [0., 0., 1.], 2)];
    let (ig, ip) = g.game_buffer(&bytes(&inst), 0);
    let tl = tlas_inputs(ig, 3);
    let scratch = "rt: build calls whose scratch was their list recording's own (none taken from the pool)";
    let reports = "rt: build calls whose size reports went into their list recording's own buffers (none taken from the pools)";

    // One recording: each bottom level by a call of its own (a compacted size asked of the
    // second), then the top level by a third.
    let before = (count(scratch), count(reports));
    {
        let _recording = rt::builder::in_recording(0x7001);
        game.build(&g, &[batched(A, 0, blas_inputs(&ga, 1), &[])]);
        game.build(&g, &[batched(B, 0, blas_inputs(&gb, 0), &post)]);
        game.build(&g, &[batched(T, 0, tl, &[])]);
    }
    assert_eq!((count(scratch) - before.0, count(reports) - before.1), (2, 1), "the second and third calls built in the first's scratch; the third reported into the second's buffers");
    g.submit();
    let vbs = [unsafe { ga[0].Anonymous.Triangles.VertexBuffer.StartAddress }, unsafe { gb[0].Anonymous.Triangles.VertexBuffer.StartAddress }];
    let want = reference(&[&qa, &tb], &place, &rays());
    agree(&q.run(&mut g, T), &want, &vbs);

    // A second recording: A moved and refitted, then the top level again, a call each.
    for v in qa.v.iter_mut() {
        v[2] += 1.;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes(&qa.v).as_ptr(), va, 48) };
    let misses = count("rt: instances naming a structure we never built");
    let before = (count(scratch), count(reports));
    {
        let _recording = rt::builder::in_recording(0x7002);
        game.build(&g, &[batched(A, A, blas_inputs(&ga, 1 | 0x20), &[])]);
        game.build(&g, &[batched(T, 0, tl, &[])]);
    }
    assert_eq!((count(scratch) - before.0, count(reports) - before.1), (1, 0), "a new recording takes buffers of its own, and its second call builds in its first's scratch");
    g.submit();
    assert!(count("rt: instances naming a structure we never built") > misses, "the first recording's top level counted its missing instance in its own slot");
    let want = reference(&[&qa, &tb], &place, &rays());
    agree(&q.run(&mut g, T), &want, &vbs);

    // The compacted size reached the game, and our own copy of it, in the first recording's
    // read-back slot, sizes the compacting copy.
    assert!(unsafe { (post_ptr as *const u64).read_volatile() } > 0, "the compacted size was written at the game's address");
    let not_ready = count("rt: compacted size not ready (copy sized as source)");
    game.copy(&g, B2, B);
    g.submit();
    assert_eq!(count("rt: compacted size not ready (copy sized as source)"), not_ready, "the copy was sized from the read-back slot");
    inst[1].AccelerationStructure = B2;
    unsafe { std::ptr::copy_nonoverlapping(bytes(&inst).as_ptr(), ip, inst.len() * 64) };
    game.build(&g, &[batched(T, 0, tl, &[])]);
    g.submit();
    agree(&q.run(&mut g, T), &want, &vbs);
    drop(game);
}
