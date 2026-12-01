//! Native ray tracing's images (`VICTORY_NATIVE_RT=1`) proven on the software renderer: builds
//! through `rt::at` write, at each game destination, exactly the bytes `xlate::nativert` lays out
//! (the bottom level's triangle nodes with the geometry's own vertices, the top level's header,
//! tree and console instance records), and prebuild answers leave room for them. Its own process:
//! the switch is read once.

use std::ffi::c_void;

use rt::BatchedDesc2;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
use xlate::nativert as img;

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
            let a: IDXGIAdapter1 = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Debug> = None;
            D3D12GetDebugInterface(&mut d).expect("the debug layer (Graphics Tools)");
            d.unwrap().EnableDebugLayer();
            let mut dev: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList4 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            Gpu { dev, queue, alloc, list, fence, value: 0, keep: vec![], next_game: 0x10_0000_0000 }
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
            let q = self.dev.cast::<ID3D12InfoQueue>().unwrap();
            let mut errors = vec![];
            for i in 0..q.GetNumStoredMessages() {
                let mut n = 0;
                q.GetMessage(i, None, &mut n).unwrap();
                let mut buf = vec![0u64; n.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                q.GetMessage(i, Some(m), &mut n).unwrap();
                if (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    errors.push(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription as *const u8, (*m).DescriptionByteLength.saturating_sub(1))).into_owned());
                }
            }
            q.ClearStoredMessages();
            assert!(errors.is_empty(), "debug layer: {errors:#?}");
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
        }
    }
    /// A processor-visible buffer the card writes, at a game address of its own (`mem`'s home).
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

fn count(name: &str) -> u64 {
    host::counters().iter().find(|(n, _)| *n == name).map_or(0, |c| c.1)
}

fn word(p: *const u8, at: u64) -> u32 {
    unsafe { std::ptr::read_unaligned(p.add(at as usize) as *const u32) }
}

fn batched(dest: u64, inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, post: &[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]) -> BatchedDesc2 {
    BatchedDesc2 {
        desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: dest, Inputs: inputs, SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0 },
        num_postbuild: post.len() as u32,
        postbuild: post.as_ptr(),
        stream_bytes: 0,
        stream: std::ptr::null(),
    }
}

/// Half-precision bits of a few exact values.
fn h(x: f32) -> u16 {
    let t = [(0.0, 0), (1.0, 0x3C00), (2.0, 0x4000), (3.0, 0x4200), (-0.5, 0xB800), (0.25, 0x3400)];
    t.iter().find(|e| e.0 == x).unwrap_or_else(|| panic!("no half for {x}")).1
}

#[test]
fn images_at_each_destination_hold_the_layouts_and_the_geometrys_vertices() {
    std::env::set_var("VICTORY_NATIVE_RT", "1");
    assert!(rt::images());
    let mut g = Gpu::new();
    let mut this = Box::new([0u64; 3]);
    let this_p = this.as_mut_ptr() as *mut c_void;
    unsafe { rt::at::make(this_p, g.dev.clone()) };
    assert_eq!(count("rt: native ray-tracing registry versions (top levels by game address)"), 1, "an empty registry from the start");
    let home = |a: u64, n: u64| rt::mem_home(a, n);

    // Geometry 0: 4 vertices (R32G32B32_FLOAT), 2 triangles by 16-bit indices that start 2 bytes
    // into their buffer, under a transform. Geometry 1: one triangle of R16G16B16A16_FLOAT, no
    // indices, no transform.
    let v0: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 2.0]];
    let (vb0, _) = g.game_buffer(&bytes(&v0), 0);
    let idx: [u16; 7] = [0xEEEE, 0, 1, 2, 2, 1, 3];
    let (ib0, _) = g.game_buffer(&bytes(&idx), 0);
    let m: [f32; 12] = [2.0, 0.0, 0.0, 10.0, 0.0, 0.0, -1.0, 20.0, 0.0, 1.0, 0.0, 30.0];
    let (tr0, _) = g.game_buffer(&bytes(&m), 0);
    let v1: [[u16; 4]; 3] = [[h(1.0), h(2.0), h(3.0), 0], [h(-0.5), h(0.25), h(0.0), 0], [h(0.0), h(1.0), h(2.0), 0]];
    let (vb1, _) = g.game_buffer(&bytes(&v1), 0);
    let tri = |vb: u64, fmt: DXGI_FORMAT, stride: u64, n: u32| D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
        VertexFormat: fmt,
        VertexCount: n,
        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: stride },
        ..Default::default()
    };
    let mut t0 = tri(vb0, DXGI_FORMAT_R32G32B32_FLOAT, 12, 4);
    t0.IndexFormat = DXGI_FORMAT_R16_UINT;
    t0.IndexCount = 6;
    t0.IndexBuffer = ib0 + 2;
    t0.Transform3x4 = tr0;
    let t1 = tri(vb1, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, 3);
    let geoms = [
        D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: t0 } },
        D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: t1 } },
    ];
    let blas_in = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
        NumDescs: 2,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms.as_ptr() },
    };
    let shape = [(2u32, 1u32), (1, 2)];
    let blas_bytes = img::blas_image_size(&[2, 1]);
    let prebuild = |i: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS| {
        let b = unsafe { &*(this[0] as *const std::sync::Mutex<rt::Builder>) };
        b.lock().unwrap().prebuild(i).ResultDataMaxSizeInBytes
    };
    let blas_size = prebuild(&blas_in);
    assert!(blas_size >= blas_bytes, "prebuild {blas_size} leaves no room for the image's {blas_bytes}");
    let (blas, bp) = g.game_buffer(&[], blas_size);
    let (post, pp) = g.game_buffer(&[], 8);
    let pd = [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: post, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }];
    unsafe { rt::at::build(this_p, &g.list, &[batched(blas, blas_in, &pd)], &home) };
    g.submit();

    // The bottom level: the layout, then each node's vertices as the build sees them.
    let mut want = vec![0u8; blas_bytes as usize];
    img::write_blas_image(&mut want, &shape);
    let got = unsafe { std::slice::from_raw_parts(bp, blas_bytes as usize) };
    let first = img::first_triangle_byte(2) as usize;
    assert_eq!(&got[..first], &want[..first], "the root and prefix table");
    let tf = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]) };
    let verts: Vec<[[f32; 3]; 3]> = vec![
        [tf(v0[0]), tf(v0[1]), tf(v0[2])],
        [tf(v0[2]), tf(v0[1]), tf(v0[3])],
        [[1.0, 2.0, 3.0], [-0.5, 0.25, 0.0], [0.0, 1.0, 2.0]],
    ];
    for (j, tv) in verts.iter().enumerate() {
        let at = first + 64 * j;
        assert_eq!(&got[at + 36..at + 64], &want[at + 36..at + 64], "node {j}'s words");
        for (k, v) in tv.iter().enumerate() {
            for c in 0..3 {
                let x = f32::from_bits(word(bp, (at + 12 * k + 4 * c) as u64));
                assert!((x - v[c]).abs() < 1e-5, "node {j} vertex {k}.{c}: {x} not {}", v[c]);
            }
        }
    }
    let told = unsafe { std::ptr::read_unaligned(pp as *const u64) };
    assert!(told >= blas_bytes, "the compacted size the game is told ({told}) holds the image ({blas_bytes})");

    // The top level: three instances (one wound counter-clockwise, one masked out), the header
    // and tree from the processor, the records from the card.
    let inst = |t: [f32; 12], id: u32, mask: u32, flags: u32| {
        let mut d = [0u8; 64];
        for (k, v) in t.iter().enumerate() {
            d[4 * k..4 * k + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        d[48..52].copy_from_slice(&(id | mask << 24).to_le_bytes());
        d[52..56].copy_from_slice(&(7 | flags << 24).to_le_bytes());
        d[56..64].copy_from_slice(&blas.to_le_bytes());
        d
    };
    let descs = [
        inst([1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0], 1, 0xFF, 0),
        inst([0.0, -2.0, 0.0, 1.0, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.5, 3.0], 2, 0xFF, 2),
        inst([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0], 3, 0, 1),
    ];
    let (descs_g, _) = g.game_buffer(&descs.concat(), 0);
    let tlas_in = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        NumDescs: 3,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs_g },
        ..Default::default()
    };
    let tlas_bytes = img::tlas_image_size(3);
    let tlas_size = prebuild(&tlas_in);
    assert!(tlas_size >= tlas_bytes);
    let (tlas, tp) = g.game_buffer(&[], tlas_size);
    for round in 0..2 {
        unsafe { rt::at::build(this_p, &g.list, &[batched(tlas, tlas_in, &[])], &home) };
        g.submit();
        let mut want = vec![0u8; tlas_bytes as usize];
        img::write_tlas_header(&mut want, 3);
        let head = img::instance_offset(3, 0) as usize;
        let got = unsafe { std::slice::from_raw_parts(tp, tlas_bytes as usize) };
        assert_eq!(&got[..head], &want[..head], "round {round}: the header and tree");
        for (i, d) in descs.iter().enumerate() {
            let r = img::instance_record(d, i as u32);
            let at = img::instance_offset(3, i as u32) as usize;
            assert_eq!(&got[at..at + 64], &r[..64], "round {round}: record {i}'s first half");
            assert_eq!(&got[at + 112..at + 128], &r[112..], "round {round}: record {i}'s index");
            for k in 0..12 {
                let (x, y) = (f32::from_bits(word(tp, (at + 64 + 4 * k) as u64)), f32::from_bits(word(r.as_ptr(), 64 + 4 * k as u64)));
                assert!((x - y).abs() <= 1e-5 * y.abs().max(1.0), "round {round}: record {i} world-to-object {k}: {x} not {y}");
            }
        }
        // The header is written once for a count; the records every build.
        assert_eq!(count("rt: images written at a destination (whole: a new structure or new counts)"), 2, "round {round}");
    }
    // A count seen before is written from the header kept on the card: 2 instances, then 3 again.
    for (k, n) in [(3u64, 2u32), (4, 3)] {
        let mut t = tlas_in;
        t.NumDescs = n;
        unsafe { rt::at::build(this_p, &g.list, &[batched(tlas, t, &[])], &home) };
        g.submit();
        let mut want = vec![0u8; img::tlas_image_size(n) as usize];
        img::write_tlas_header(&mut want, n);
        let head = img::instance_offset(n, 0) as usize;
        assert_eq!(unsafe { std::slice::from_raw_parts(tp, head) }, &want[..head], "{n} instances: the header and tree");
        assert_eq!(count("rt: images written at a destination (whole: a new structure or new counts)"), k);
    }
    assert_eq!(count("rt: top-level image headers made (one per distinct instance count, kept on the card)"), 2, "made once a count");
    // Two top levels of one new count (1 instance) in one call: both are planned before the
    // count's header exists. One header is made and both images are written from it. (The second
    // made it again and the map let the first go at once, the list still naming it: the debug
    // layer's "deleted prior to closing the command list", then the card stopped.)
    {
        let mut t = tlas_in;
        t.NumDescs = 1;
        let size = prebuild(&t);
        let ((a, ap), (b, bp2)) = (g.game_buffer(&[], size), g.game_buffer(&[], size));
        unsafe { rt::at::build(this_p, &g.list, &[batched(a, t, &[]), batched(b, t, &[])], &home) };
        g.submit();
        let mut want = vec![0u8; img::tlas_image_size(1) as usize];
        img::write_tlas_header(&mut want, 1);
        let head = img::instance_offset(1, 0) as usize;
        for (which, p) in [("first", ap), ("second", bp2)] {
            assert_eq!(unsafe { std::slice::from_raw_parts(p, head) }, &want[..head], "the {which} of two top levels of one count: the header and tree");
        }
        assert_eq!(count("rt: top-level image headers made (one per distinct instance count, kept on the card)"), 3, "one header for the two");
    }
    assert_eq!(count("rt: images not written: the destination has no card buffer with unordered access holding all of it (the structure reads empty)"), 0);
    assert_eq!(count("rt: image vertex passes (a bottom level's triangle nodes, every build and refit)"), 2);

    // Regression: 16-bit indices placed at the exact tail of a 64 KiB buffer (zero slack bytes
    // past the last u16), alongside a 32-bit indexed geometry and an emptied geometry whose
    // vertex buffer has no home. Before branching `image.hlsl::vertices`, the flattened ternary
    // read 4*n bytes past the end of 16-bit index buffers (GPU page fault on real hardware) and
    // touched the transform/vertex buffers for emptied geometries.
    {
        const PRIMS: usize = 512;
        const IB16_BYTES: usize = PRIMS * 3 * 2;
        const BUF_SIZE: usize = 65536;
        let tail_off = BUF_SIZE - IB16_BYTES;
        let mut ib16_buf = vec![0u8; BUF_SIZE];
        for p in 0..PRIMS {
            let tri: [u16; 3] = [(p % 4) as u16, ((p + 1) % 4) as u16, ((p + 2) % 4) as u16];
            let at = tail_off + p * 6;
            ib16_buf[at..at + 6].copy_from_slice(&bytes(&tri));
        }
        let (ib16_g, _) = g.game_buffer(&ib16_buf, BUF_SIZE as u64);
        let ib32: [u32; 6] = [0, 1, 2, 2, 1, 3];
        let (ib32_g, _) = g.game_buffer(&bytes(&ib32), 0);
        let mut g16 = tri(vb0, DXGI_FORMAT_R32G32B32_FLOAT, 12, 4);
        g16.IndexFormat = DXGI_FORMAT_R16_UINT;
        g16.IndexCount = (PRIMS * 3) as u32;
        g16.IndexBuffer = ib16_g + tail_off as u64;
        let mut g32 = tri(vb0, DXGI_FORMAT_R32G32B32_FLOAT, 12, 4);
        g32.IndexFormat = DXGI_FORMAT_R32_UINT;
        g32.IndexCount = 6;
        g32.IndexBuffer = ib32_g;
        let g_missing = tri(0xDEAD_0000, DXGI_FORMAT_R32G32B32_FLOAT, 12, 30);
        let geoms_tail = [
            D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: g16 } },
            D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: g32 } },
            D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: g_missing } },
        ];
        let blas_tail_in = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            NumDescs: 3,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms_tail.as_ptr() },
            ..Default::default()
        };
        let sz = prebuild(&blas_tail_in);
        let (blas_tail, btp) = g.game_buffer(&[], sz);
        unsafe { rt::at::build(this_p, &g.list, &[batched(blas_tail, blas_tail_in, &[])], &home) };
        g.submit();
        let base = img::first_triangle_byte(3) as usize;
        // Verify last triangle of the tail-aligned 16-bit geometry.
        let last_at = base + 64 * (PRIMS - 1);
        for (k, &vi) in [(PRIMS - 1) % 4, PRIMS % 4, (PRIMS + 1) % 4].iter().enumerate() {
            for c in 0..3 {
                let x = f32::from_bits(word(btp, (last_at + 12 * k + 4 * c) as u64));
                assert!((x - v0[vi][c]).abs() < 1e-5, "tail 16-bit prim vertex {k}.{c}: {x} not {}", v0[vi][c]);
            }
        }
        // Verify 32-bit indexed geometry triangle 1 ([2, 1, 3]).
        let g32_at = base + 64 * (PRIMS + 1);
        for (k, &vi) in [2usize, 1, 3].iter().enumerate() {
            for c in 0..3 {
                let x = f32::from_bits(word(btp, (g32_at + 12 * k + 4 * c) as u64));
                assert!((x - v0[vi][c]).abs() < 1e-5, "32-bit prim vertex {k}.{c}: {x} not {}", v0[vi][c]);
            }
        }
        // Verify emptied geometry writes zeroed degenerate vertices (never NaN or OOB).
        let emp_at = base + 64 * (PRIMS + 2);
        for w in 0..9 {
            assert_eq!(word(btp, (emp_at + 4 * w) as u64), 0, "emptied geometry vertex word {w} must be zero");
        }
    }

    // Regression: rehydrated static world BLAS whose stored blob leaves less room than
    // `blas_image_size` must be hosted in our `memdir`-mapped side-image pool instead of being
    // dropped as empty, with `patch.hlsl` writing `side_title_va >> 8` into the TLAS record +60.
    {
        let mut g_rehyd = tri(vb0, DXGI_FORMAT_R32G32B32_FLOAT, 12, 4);
        let ib32: [u32; 6] = [0, 1, 2, 2, 1, 3];
        let (ib32_g, _) = g.game_buffer(&bytes(&ib32), 0);
        g_rehyd.IndexFormat = DXGI_FORMAT_R32_UINT;
        g_rehyd.IndexCount = 6;
        g_rehyd.IndexBuffer = ib32_g;
        let geoms_r = [D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: g_rehyd },
        }];
        let rehyd_in = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geoms_r.as_ptr() },
            ..Default::default()
        };
        let (rehyd_dest, _) = g.game_buffer(&[], 256);
        // Stored serialized header whose DeserializedSizeInBytes (64) is smaller than blas_image_size (256).
        let hdr = D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER {
            SerializedSizeInBytesIncludingHeader: 128,
            DeserializedSizeInBytes: 64,
            ..Default::default()
        };
        let blob_addr = &hdr as *const _ as u64;
        let rd = [D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: rehyd_dest,
            Inputs: rehyd_in,
            SourceAccelerationStructureData: blob_addr,
            ScratchAccelerationStructureData: 0,
        }];
        let (hr, changed) = unsafe { rt::at::rehydrate(this_p, &g.list, &rd, &blob_addr, &home) };
        assert_eq!(hr.0, 0);
        assert!(changed);
        // Build a TLAS referencing the rehydrated BLAS.
        let mut inst = [0u8; 64];
        for (i, v) in [1.0f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.].iter().enumerate() {
            inst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        inst[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
        inst[56..64].copy_from_slice(&rehyd_dest.to_le_bytes());
        let (inst_g, _) = g.game_buffer(&inst, 0);
        let tlas_in = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: inst_g },
            ..Default::default()
        };
        let tsz = prebuild(&tlas_in);
        let (tlas_r, trp) = g.game_buffer(&[], tsz);
        unsafe { rt::at::build(this_p, &g.list, &[batched(tlas_r, tlas_in, &[])], &home) };
        g.submit();

        let rec_at = img::instance_offset(1, 0);
        let blas_ptr = word(trp, rec_at + 56);
        let blas_sh8 = word(trp, rec_at + 60);
        assert_eq!(blas_ptr, img::BLAS_POINTER);
        let side_title_va = u64::from(blas_sh8) << 8;
        assert_ne!(side_title_va, rehyd_dest, "overflow rehydrate BLAS must redirect to side-image pool");
        assert!(side_title_va >= 0x18_0000_0000 && side_title_va < 0x1E_0000_0000, "side_title_va {side_title_va:#x} must lie inside memdir side window");
        let sh = mem::registered_covering(side_title_va, img::blas_image_size(&[2])).expect("side-image pool chunk must be registered in mem");
        // Copy side-image bytes to a readback buffer and verify V_B marker + triangle 0 vertices.
        let img_bytes = img::blas_image_size(&[2]);
        let rb = unsafe {
            let mut r: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: img_bytes.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            g.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r).unwrap();
            let r = r.unwrap();
            g.list.CopyBufferRegion(&r, 0, &sh.resource, sh.offset, img_bytes);
            r
        };
        g.submit();
        let rb_ptr = unsafe {
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            p as *const u8
        };
        assert_eq!(word(rb_ptr, 16), img::MARKER[0]);
        assert_eq!(word(rb_ptr, 20), img::MARKER[1]);
        let t0_at = img::first_triangle_byte(1);
        for (k, &vi) in [0usize, 1, 2].iter().enumerate() {
            for c in 0..3 {
                let x = f32::from_bits(word(rb_ptr, t0_at + 12 * k as u64 + 4 * c as u64));
                assert!((x - v0[vi][c]).abs() < 1e-5, "side-image rehydrate vertex {k}.{c}: {x} not {}", v0[vi][c]);
            }
        }
    }

    unsafe {
        let words = this_p as *mut *mut std::sync::Mutex<rt::Builder>;
        drop(Box::from_raw(words.read()));
    }
}
