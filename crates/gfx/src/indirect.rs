//! Indirect draws and dispatches (plan section 6; lane B, lent to lane C).
//!
//! The game makes five one-argument command signatures at start (device slot 41, exe: X-118):
//! Draw (16 bytes), DrawIndexed (20), Dispatch (12), DispatchMesh (12, the mesh path on the direct
//! list), and a console type 0x69 (12), used only on compute lists: a dispatch's group counts,
//! answered as a Dispatch (exe: X-446..X-453). Each ExecuteIndirect (list slot 61, both lists) is
//! the same Direct3D 12 call, made at once with the real signature and the argument buffer's real
//! resource. The game always passes one command and no count buffer, and steps its records itself.
//!
//! Draws: converted vertex programs take the start vertex (Draw) or base vertex (DrawIndexed)
//! from Shader Model 6.8's SV_StartVertexLocation and the vertex index from SV_VertexID, which on
//! the RTX 3080 and WARP hold the console's own numbers (lane D, D-05; probe `card_vertex_ids`).
//! So an indirect draw needs nothing from its record on the processor: it gets the same draw
//! constants as a direct draw (the vertex-buffer table at b1) and the call goes as it is.
//!
//! Skip mode (a pipeline lacking its programs): the call is skipped and counted as a draw or a
//! dispatch; nothing of the argument buffer is read.

use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT};

/// What a signature's one argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Shape {
    Draw,
    DrawIndexed,
    Dispatch,
    Mesh,
    /// Console argument type 0x69 (12 bytes), answered as a dispatch.
    Console69,
}

impl Shape {
    fn of(ty: u32) -> Option<Shape> {
        match ty {
            0 => Some(Shape::Draw),
            1 => Some(Shape::DrawIndexed),
            2 => Some(Shape::Dispatch),
            10 => Some(Shape::Mesh),
            0x69 => Some(Shape::Console69),
            _ => None,
        }
    }
    fn draws(self) -> bool {
        matches!(self, Shape::Draw | Shape::DrawIndexed | Shape::Mesh)
    }
}

/// The game's signatures: object -> (shape, stride).

pub(crate) static CALLS: host::Counter = host::Counter::new("gfx: ExecuteIndirect calls");
static BIG_COUNTS: host::Counter = host::Counter::new("gfx: ExecuteIndirect calls with more commands than the console's 65,535 (named in the log)");
static CONSOLE69: host::Counter =host::Counter::new("gfx: ExecuteIndirect with the console 0x69 signature (answered as a dispatch)");

/// At slot 41: remember what the game's signature `obj` is. One argument only (the game's five).
pub(crate) fn signature_made(obj: *mut c_void, args: &[[u32; 4]], stride: u32) {
    let shape = match args {
        [a] => Shape::of(a[0]),
        _ => None,
    };
    let Some(shape) = shape else {
        host::log!("gfx: a command signature of {} arguments {args:x?}, stride {stride}", args.len());
        return host::stop!("gfx: a command signature other than the game's one-argument five (its ExecuteIndirect calls left out)", ());
    };
    // On the signature object itself: read at every ExecuteIndirect with no lock.
    let k = [Shape::Draw, Shape::DrawIndexed, Shape::Dispatch, Shape::Mesh, Shape::Console69].iter().position(|&s| s == shape).unwrap() as u64;
    crate::pre_cmdsig(obj).sig.store(k + 1 | (stride as u64) << 32, std::sync::atomic::Ordering::Relaxed);
}

fn signature(obj: *mut c_void) -> Option<(Shape, u32)> {
    if obj.is_null() {
        return None;
    }
    let w = crate::pre_cmdsig(obj).sig.load(std::sync::atomic::Ordering::Relaxed);
    let shape = *[Shape::Draw, Shape::DrawIndexed, Shape::Dispatch, Shape::Mesh, Shape::Console69].get((w as u32 as usize).checked_sub(1)?)?;
    Some((shape, (w >> 32) as u32))
}

// exe: X-118 (the five signatures), X-446..X-453 (slot 61, its arguments)
/// ExecuteIndirect as Direct3D 12 has it: (signature, MaxCommandCount, argument buffer and
/// offset, count buffer and offset), all game objects of ours.
pub(crate) unsafe extern "system" fn execute(this: *mut c_void, sig: *mut c_void, max: u32, args: *mut c_void, args_off: u64, count: *mut c_void, count_off: u64) {
    let _ours = crate::ours_sampled(114, "indirect_execute");
    crate::sched::before_work(this);
    crate::tally(crate::INDIRECT);
    CALLS.hit();
    crate::cursor_unmoved(this);
    let Some((shape, _stride)) = signature(sig) else {
        return host::stop!("gfx: ExecuteIndirect with a signature the game did not make at slot 41 (left out)", ());
    };
    crate::trace::note(this, crate::trace::What::Indirect, shape as u64, max as u64, 0);
    if !crate::ready(this) {
        return;
    }
    crate::clear_twin_dsw_leaves(this);
    crate::record_use(this, match shape { Shape::Draw | Shape::DrawIndexed => crate::uses::Use::Draw, Shape::Mesh => crate::uses::Use::Mesh, _ => crate::uses::Use::Dispatch }); // lane H
    if let Some(l) = crate::lacking(this) {
        return crate::programs::skipped(l, !shape.draws());
    }
    // The console takes at most 65,535 commands a call: a larger count is a
    // wrong read of the game's call (named, the first 8).
    if max > 65535 && BIG_COUNTS.hit() <= 8 {
        host::log!("gfx: ExecuteIndirect {shape:?} with at most {max} commands (over the console's 65,535), count buffer {}", !count.is_null());
    }
    if shape == Shape::Console69 && CONSOLE69.hit() <= 8 {
        let p = crate::pre_list(this).pipeline.load(std::sync::atomic::Ordering::Relaxed);
        let t = if p.is_null() { 0 } else { crate::pre_pipeline(p).threads.load(std::sync::atomic::Ordering::Relaxed) };
        host::log!("gfx: ExecuteIndirect 0x69 (at most {max}) with pipeline {} of group {}x{}x{}, arguments at +{args_off:#x}, count buffer {}", if p.is_null() { 0 } else { crate::pre_pipeline(p).number.load(std::sync::atomic::Ordering::Relaxed) }, t & 0x1f_ffff, t >> 21 & 0x1f_ffff, t >> 42 & 0x1f_ffff, !count.is_null());
    }
    if crate::first_draws(this, format_args!("indirect {shape:?} of at most {max}")) {
        return;
    }
    crate::passes::call(this, match shape { Shape::Draw | Shape::DrawIndexed => crate::uses::Use::Draw, Shape::Mesh => crate::uses::Use::Mesh, _ => crate::uses::Use::Dispatch }, true); // lane I2
    let (a, a_off, _) = crate::part_at(args, args_off);
    let (c, c_off, _) = if count.is_null() { (std::ptr::null_mut(), 0, 0) } else { crate::part_at(count, count_off) };
    // The draw constants a direct draw gets (the vertex-buffer table); the start or base vertex
    // reaches the program through SV_StartVertexLocation.
    if matches!(shape, Shape::Draw | Shape::DrawIndexed) {
        crate::draw_constants(this, 0, 0);
    } else if crate::engine::on() {
        // Engine runs: the root arguments on the PC list, as at a direct mesh dispatch or dispatch.
        crate::engine_apply(this, shape != Shape::Mesh);
    }
    // The argument and count buffers are read as indirect arguments, and an indexed indirect draw
    // also accesses the currently bound index buffer (which may share the same single-resource pool).
    let ib = if shape == Shape::DrawIndexed {
        crate::pre_list(this).bound_ib.load(std::sync::atomic::Ordering::Relaxed) as *mut c_void
    } else {
        std::ptr::null_mut()
    };
    let mut a_bits = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0;
    if !ib.is_null() && ib == a {
        a_bits |= D3D12_RESOURCE_STATE_INDEX_BUFFER.0;
    }
    crate::states::read(this, a, a_bits);
    crate::states::read(this, c, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0);
    if !ib.is_null() && ib != a {
        crate::states::read(this, ib, D3D12_RESOURCE_STATE_INDEX_BUFFER.0);
    }
    unsafe {
        let (v, r) = crate::pc::<crate::List>(this);
        crate::argcensus::before(this, shape, a, a_off); // lane I2 (diag)
        crate::rangewatch::record(a, a_off, !shape.draws()); // lane I2 (diag)
        (v.ExecuteIndirect)(r, crate::real_of(sig), max, a, a_off, c, c_off);
    }
}

#[cfg(test)]
mod tests {
    //! On WARP, through the game's signature shapes: an indirect Draw and DrawIndexed whose vertex
    //! program reads the start or base vertex from SV_StartVertexLocation (Shader Model 6.8, as
    //! converted programs do) and an indirect dispatch, checked by reading back what they wrote.
    use super::*;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

    fn compile(src: &str, target: windows::core::PCSTR) -> Vec<u8> {
        let mut code: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        let r = unsafe { D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("indirect-test"), None, None, s!("main"), target, 0, 0, &mut code, Some(&mut err)) };
        if r.is_err() {
            let e = err.map(|e| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned() });
            panic!("compile: {e:?}");
        }
        let c = code.unwrap();
        unsafe { std::slice::from_raw_parts(c.GetBufferPointer() as *const u8, c.GetBufferSize()) }.to_vec()
    }

    fn buffer(dev: &ID3D12Device, ty: D3D12_HEAP_TYPE, len: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
        r.unwrap()
    }

    fn upload(dev: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
        let r = buffer(dev, D3D12_HEAP_TYPE_UPLOAD, bytes.len().max(256) as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        unsafe {
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
        }
        r
    }

    fn sig(dev: &ID3D12Device, ty: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32) -> ID3D12CommandSignature {
        let a = D3D12_INDIRECT_ARGUMENT_DESC { Type: ty, ..Default::default() };
        let d = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &a, NodeMask: 0 };
        let mut s: Option<ID3D12CommandSignature> = None;
        unsafe { dev.CreateCommandSignature(&d, None, &mut s) }.unwrap();
        s.unwrap()
    }

    fn root(dev: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER]) -> ID3D12RootSignature {
        let d = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE, ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        unsafe { D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
        let b = blob.unwrap();
        unsafe { dev.CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())) }.unwrap()
    }

    fn param(ty: D3D12_ROOT_PARAMETER_TYPE, register: u32, space: u32, vis: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER {
        D3D12_ROOT_PARAMETER { ParameterType: ty, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: space } }, ShaderVisibility: vis }
    }

    fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    #[test]
    fn indirect_draws_and_dispatches_through_the_games_shapes_on_warp() {
        let dev: ID3D12Device = unsafe {
            crate::debug_first();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let al: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None) }.unwrap();

        // Points, one per vertex, each writing (vertex index, start vertex) into a UAV at its index.
        let dxc = shader::dxc::Dxc::new().expect("DXC (VICTORY_DXC)");
        let vs = dxc
            .compile(
                "struct O { float4 p : SV_Position; nointerpolation uint v : V; };\n\
                 O main(uint id : SV_VertexID, uint start : SV_StartVertexLocation) { O o; o.p = float4(0, 0, 0, 1); o.v = id + start * 1000; return o; }",
                "vs_6_8",
                &[],
            )
            .unwrap();
        let ps = dxc
            .compile(
                "RWStructuredBuffer<uint> u : register(u0);\nstruct I { float4 p : SV_Position; nointerpolation uint v : V; };\n\
                 float4 main(I i) : SV_Target { InterlockedMax(u[i.v % 1000], i.v); return 0; }",
                "ps_6_0",
                &[],
            )
            .unwrap();
        let rs = root(&dev, &[param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: unsafe { std::mem::transmute_copy(&rs) },
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            NumRenderTargets: 0,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pd.RasterizerState = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ForcedSampleCount: 1, ..Default::default() };
        let pso: ID3D12PipelineState = unsafe { dev.CreateGraphicsPipelineState(&pd) }.unwrap();
        let uav = buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let ib = upload(&dev, bytemuck(&[0u32, 1, 2, 3]));
        // The game's records: a Draw {4 vertices, 1, start 5, 0} at 0; a DrawIndexed {4 indices,
        // 1, first 0, base 7, 0} at 16; a Dispatch {2, 1, 1} at 48.
        let mut rec = [0u32; 16];
        rec[..4].copy_from_slice(&[4, 1, 5, 0]);
        rec[4..9].copy_from_slice(&[4, 1, 0, 7, 0]);
        rec[12..15].copy_from_slice(&[2, 1, 1]);
        let records = upload(&dev, bytemuck(&rec));

        let cs = compile("RWStructuredBuffer<uint> u : register(u0);\n[numthreads(1,1,1)] void main(uint3 g : SV_GroupID) { u[g.x] = 9000 + g.x; }", s!("cs_5_1"));
        let crs = root(&dev, &[param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        let cpso: ID3D12PipelineState = unsafe {
            dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&crs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() },
                ..Default::default()
            })
        }
        .unwrap();
        let rb = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 1024, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let (draw, indexed, dispatch) = (sig(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16), sig(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20), sig(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12));
        unsafe {
            l.SetGraphicsRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: 1, bottom: 1, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            l.ExecuteIndirect(&draw, 1, &records, 0, None, 0);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress() + 256);
            l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: ib.GetGPUVirtualAddress(), SizeInBytes: 16, Format: DXGI_FORMAT_R32_UINT }));
            l.ExecuteIndirect(&indexed, 1, &records, 16, None, 0);
            l.SetComputeRootSignature(&crs);
            l.SetPipelineState(&cpso);
            l.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress() + 512);
            l.ExecuteIndirect(&dispatch, 1, &records, 48, None, 0);
            l.ResourceBarrier(&[transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyBufferRegion(&rb, 0, &uav, 0, 1024);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            f.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u32, 256);
            // The record's start vertex (5) and base vertex (7) reach the program; the vertex index
            // counts from 0 and is the raw index (the console's v0, D-05).
            assert_eq!(&got[..5], &[5000, 5001, 5002, 5003, 0], "the indirect Draw");
            assert_eq!(&got[64..69], &[7000, 7001, 7002, 7003, 0], "the indirect DrawIndexed");
            assert_eq!(&got[128..131], &[9000, 9001, 0], "the indirect dispatch's two groups");
        }
    }

    /// What SV_VertexID holds on an adapter (WARP or the card): a Draw from start vertex 5 and a
    /// DrawIndexed with base vertex 7 over indices 0..3; and whether it has Shader Model 6.8
    /// (SV_StartVertexLocation, lane D). Run: `cargo test -p gfx --lib indirect::tests::card_vertex_ids -- --ignored --nocapture`.
    fn vertex_ids(warp: bool) {
        let dev: ID3D12Device = unsafe {
            crate::debug_first();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = if warp { f.EnumWarpAdapter().unwrap() } else { f.EnumAdapters(0).unwrap() };
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(0x68) };
        let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, size_of_val(&sm) as u32) }.is_ok();
        println!("highest shader model: {:#x} (query {})", sm.HighestShaderModel.0, if ok { "ok" } else { "refused" });
        let vs = compile("struct O { float4 p : SV_Position; nointerpolation uint v : V; };
O main(uint id : SV_VertexID) { O o; o.p = float4(0, 0, 0, 1); o.v = id; return o; }", s!("vs_5_1"));
        let ps = compile("RWStructuredBuffer<uint> u : register(u0);
struct I { float4 p : SV_Position; nointerpolation uint v : V; };
float4 main(I i) : SV_Target { InterlockedAdd(u[i.v], 1); return 0; }", s!("ps_5_1"));
        let rs = root(&dev, &[param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, 0, D3D12_SHADER_VISIBILITY_ALL)]);
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: unsafe { std::mem::transmute_copy(&rs) },
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX, PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, NumRenderTargets: 0,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        pd.RasterizerState = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ForcedSampleCount: 1, ..Default::default() };
        let pso: ID3D12PipelineState = unsafe { dev.CreateGraphicsPipelineState(&pd) }.unwrap();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let al: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None) }.unwrap();
        let uav = buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, 512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let ib = upload(&dev, bytemuck(&[0u32, 1, 2, 3]));
        let rb = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 512, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        unsafe {
            l.SetGraphicsRootSignature(&rs);
            l.SetPipelineState(&pso);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: 1, bottom: 1, ..Default::default() }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            l.DrawInstanced(4, 1, 5, 0);
            l.SetGraphicsRootUnorderedAccessView(0, uav.GetGPUVirtualAddress() + 256);
            l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: ib.GetGPUVirtualAddress(), SizeInBytes: 16, Format: DXGI_FORMAT_R32_UINT }));
            l.DrawIndexedInstanced(4, 1, 0, 7, 0);
            l.ResourceBarrier(&[transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyBufferRegion(&rb, 0, &uav, 0, 512);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            f.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u32, 128);
            let ids = |at: usize| (0..64).filter(|&i| got[at + i] != 0).collect::<Vec<_>>();
            println!("SV_VertexID: Draw(4, start 5) -> {:?}; DrawIndexed(indices 0..3, base 7) -> {:?}", ids(0), ids(64));
        }
    }

    #[test]
    #[ignore]
    fn warp_vertex_ids() {
        vertex_ids(true)
    }

    #[test]
    #[ignore]
    fn card_vertex_ids() {
        vertex_ids(false)
    }

    fn bytemuck(w: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) }
    }
}
