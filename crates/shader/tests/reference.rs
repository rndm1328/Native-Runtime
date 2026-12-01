//! Plan 7's check: each lifted program against the reference executor. The console program
//! runs on the processor (`shader::reference`); lane D's HLSL runs on WARP as a real pixel
//! pipeline (a vertex stage of ours feeding the lifted pixel stage, drawn into one pixel), from
//! the same inputs. Outputs are compared bit for bit (a NaN matches any NaN): the lifted `Out`
//! is reinterpreted as uint into 32-bit integer targets, so nothing is converted on the way.
//!
//! Inputs: each vertex attribute the pixel program declares gets the same per-vertex values on
//! both sides (WARP: our vertex stage's outputs; reference: P0, P10, P20 per channel). Flat
//! (`nointerpolation`) inputs take the first vertex, as the console's P0 does. Programs reading
//! an interpolated attribute or the position are counted unchecked until the barycentric
//! inputs are modelled.

use shader::reference::{self, Wave};
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

/// The members of the lifted pixel program's `In` struct: (declaration line, field name).
fn inputs(hlsl: &str) -> Vec<(String, String)> {
    let Some(s) = hlsl.split("struct In {").nth(1) else { return vec![] };
    s.split("};").next().unwrap().lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| (l.to_string(), l.split(':').next().unwrap().split_whitespace().last().unwrap().to_string())).collect()
}

/// The test value of attribute n, channel c, at vertex k.
fn attr_value(n: usize, c: usize, k: usize) -> f32 {
    ((n as f32 + 1.0) * 0.375 + c as f32 * 1.25 - k as f32 * 2.5 - 0.0625) * 1.1
}

/// The pixel stage's compiled input signature: (semantic name, index, register), from DXC's
/// disassembly. The compiler drops inputs the program never reads, so registers are known only
/// after compiling.
fn signature(dis: &str) -> Vec<(String, u32, u32)> {
    signature_of(dis, "; Input signature:")
}

fn signature_of(dis: &str, which: &str) -> Vec<(String, u32, u32)> {
    let t = dis.split(which).nth(1).unwrap_or("");
    t.lines()
        .skip(3)
        .take_while(|l| l.starts_with("; ") && l.len() > 3)
        .filter_map(|l| {
            let w: Vec<&str> = l[2..].split_whitespace().collect();
            Some((w.first()?.to_string(), w.get(1)?.parse().ok()?, w.get(3)?.parse().ok()?))
        })
        .collect()
}

/// Our vertex stage: a triangle over the one pixel, and every element of the pixel stage's
/// compiled input signature at the same register (so the pair links), each attribute with its
/// per-vertex test values. Our position goes last when the pixel stage does not read it.
fn vertex_stage(sig: &[(String, u32, u32)]) -> String {
    let mut els: Vec<_> = sig.to_vec();
    els.sort_by_key(|e| e.2);
    let mut s = String::from("struct V {
");
    for (k, (n, i, _)) in els.iter().enumerate() {
        s += &format!("    float4 e{k} : {n}{};
", if n.starts_with("SV_") { String::new() } else { i.to_string() });
    }
    let own_pos = !els.iter().any(|e| e.0 == "SV_Position");
    if own_pos {
        s += "    float4 pos_ : SV_Position;
";
    }
    s += "};
V main(uint id : SV_VertexID) {
    V o = (V)0;
    float2 p[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
";
    for (k, (n, i, _)) in els.iter().enumerate() {
        if n == "SV_Position" {
            s += &format!("    o.e{k} = float4(p[id], 0.5, 1);
");
            continue;
        }
        let v = |vx: usize| format!("asfloat(uint4({}))", (0..4).map(|c| format!("0x{:08x}u", attr_value(*i as usize, c, vx).to_bits())).collect::<Vec<_>>().join(", "));
        s += &format!("    {{ float4 a[3] = {{ {}, {}, {} }}; o.e{k} = a[id]; }}
", v(0), v(1), v(2));
    }
    if own_pos {
        s += "    o.pos_ = float4(p[id], 0.5, 1);
";
    }
    s + "    return o;
}
"
}

/// The lifted pixel stage with its `Out` reinterpreted as uint4 targets.
/// Whether the console program itself reads the pixel position (its input registers are not
/// modelled yet). Lane C's fade test (`cov_ = ...`) reads it too; that line is ours, not the
/// console's.
fn reads_position(hlsl: &str) -> bool {
    hlsl.lines().any(|x| x.contains("i.pos_") && !x.trim_start().starts_with("cov_ ="))
}

fn pixel_stage(hlsl: &str, outs: &[(String, String)], _has_in: bool) -> String {
    // The wrapper takes the lifted entry's own parameters, whatever they are (In i, the
    // position, lane C's coverage output), and passes them through.
    let params = main_params(hlsl);
    let decl: Vec<String> = params.iter().map(|(t, n, sem)| if sem.is_empty() { format!("{t} {n}") } else { format!("{t} {n} : {sem}") }).collect();
    let args: Vec<&str> = params.iter().map(|p| p.1.as_str()).collect();
    let mut s = hlsl.replacen("Out main(", "Out lifted(", 1);
    s += "struct OutU {
";
    for (f, _) in outs {
        s += &format!("    uint4 {f} : SV_Target{};
", &f[1..]);
    }
    s += &format!("}};
OutU main({}) {{
    Out o = lifted({});
    OutU u;
", decl.join(", "), args.join(", "));
    for (f, _) in outs {
        s += &format!("    u.{f} = asuint(o.{f});
");
    }
    s + "    return u;
}
"
}

/// The reference's exports as the HLSL fields would hold them: `o{n}` for colour target n.
/// Per target: the four components (None when disabled) and whether each is approximate.
fn expected(d: &reference::Done, outs: &[(String, String)]) -> Result<Vec<(u32, [Option<u32>; 4], [bool; 4], [bool; 4])>, String> {
    outs.iter()
        .map(|(n, _)| {
            let t: u32 = n.strip_prefix('o').and_then(|t| t.parse().ok()).ok_or(format!("field {n}"))?;
            let e = d.exports.iter().find(|e| e.target == t).ok_or(format!("no export to target {t}"))?;
            let lane = e.exec.trailing_zeros() as usize;
            Ok((t, [0, 1, 2, 3].map(|k| e.component(lane, k)), [0, 1, 2, 3].map(|k| e.approximate(lane, k)), [0, 1, 2, 3].map(|k| e.filtered(lane, k))))
        })
        .collect()
}

fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

/// For a component the reference marks approximate (a 1-ULP transcendental upstream): equal
/// within a relative 2^-16, an allowance for the console's 1 ULP carried through a chain of
/// ops with cancellation (a v_rsq_f32 through subtractions measured 2^-19 apart). Lift bugs
/// seen so far are orders of magnitude larger.
/// ponytail: one fixed allowance; derive it per program from the op chain if checks need it.
fn near(a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a) as f64, f32::from_bits(b) as f64);
    same(a, b) || (x - y).abs() <= (2f64).powi(-16) * x.abs().max(y.abs()).max(1e-30)
}

struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    targets: Vec<ID3D12Resource>,
    rtv: ID3D12DescriptorHeap,
    readback: ID3D12Resource,
    views: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
}

fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

impl Warp {
    fn new() -> Warp {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            // REF_CARD=1: the first hardware adapter (the orchestrator's card run), else WARP.
            let a: IDXGIAdapter1 = if card() { f.EnumAdapters1(0).unwrap() } else { f.EnumWarpAdapter().unwrap() };
            // The debug layer names why a pipeline is refused (linkage above all).
            let mut d: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut d).is_ok() {
                d.unwrap().EnableDebugLayer();
            }
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let rtv: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 8, ..Default::default() }).unwrap();
            let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let mut targets = vec![];
            for k in 0..8 {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut t: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut t).unwrap();
                let t = t.unwrap();
                let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv.GetCPUDescriptorHandleForHeapStart().ptr + k * step };
                dev.CreateRenderTargetView(&t, None, h);
                targets.push(t);
            }
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut readback: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(8 * 256), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).unwrap();
            let heap = |ty, n| -> ID3D12DescriptorHeap { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap() };
            let (views, samplers) = (heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, VIEWS), heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLERS as u32));
            // Every heap sampler point-filtered with wrap addressing, as the zeroed S# records.
            let sstep = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
            for k in 0..SAMPLERS {
                let d = D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    MipLODBias: 0.0,
                    MaxAnisotropy: 1,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                    BorderColor: [0.0; 4],
                    MinLOD: 0.0,
                    MaxLOD: f32::MAX,
                };
                dev.CreateSampler(&d, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: samplers.GetCPUDescriptorHandleForHeapStart().ptr + k * sstep });
            }
            Warp { dev, queue, alloc, list, targets, rtv, readback: readback.unwrap(), views, samplers }
        }
    }

    fn messages(&self) -> String {
        unsafe {
            let Ok(q) = self.dev.cast::<ID3D12InfoQueue>() else { return String::new() };
            let mut out = vec![];
            for i in 0..q.GetNumStoredMessages() {
                let mut n = 0;
                q.GetMessage(i, None, &mut n).unwrap();
                let mut buf = vec![0u64; n.div_ceil(8)];
                let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                q.GetMessage(i, Some(m), &mut n).unwrap();
                if (*m).Severity.0 > D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    continue;
                }
                out.push(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription as *const u8, (*m).DescriptionByteLength.saturating_sub(1))).into_owned());
            }
            q.ClearStoredMessages();
            out.join(" | ")
        }
    }

    fn transition(&self, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: unsafe { std::mem::transmute_copy(r) }, Subresource: 0, StateBefore: from, StateAfter: to }),
            },
            ..Default::default()
        };
        unsafe { self.list.ResourceBarrier(&[b]) };
    }

    /// Draws the pair into one pixel; returns each target's uint4 (`targets` = the SV_Target
    /// numbers the pixel stage writes). Err: the pipeline was refused (linkage).
    /// A root signature of one root descriptor per buffer the lifted program declares, in
    /// order, each over an upload buffer holding `bytes`.
    /// Textures (`TEX` texels square, RGBA32F) go through one-SRV tables; samplers through the
    /// directly indexed sampler heap, every slot point-filtered with wrap addressing.
    fn bind(&self, bufs: &[Buf]) -> Result<Bound, String> {
        unsafe {
            let statics: Vec<D3D12_STATIC_SAMPLER_DESC> = bufs
                .iter()
                .filter_map(|b| b.sampler.as_ref().map(|x| (b, x)))
                .map(|(b, x)| D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(x.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(x.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(x.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(x.address[2] as i32),
                    MipLODBias: x.mip_bias,
                    MaxAnisotropy: x.anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(x.compare as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(x.border as i32),
                    MinLOD: x.min_lod,
                    MaxLOD: x.max_lod,
                    ShaderRegister: b.reg,
                    RegisterSpace: b.space,
                    ShaderVisibility: b.vis,
                })
                .collect();
            let heap_of = |k: usize, b: &Buf| b.heap.unwrap_or(8000 + k as u32);
            let all: Vec<&Buf> = bufs.iter().filter(|b| b.sampler.is_none()).collect();
            let bufs: Vec<&Buf> = all.iter().copied().filter(|b| b.heap.is_none()).collect();
            let ranges: Vec<D3D12_DESCRIPTOR_RANGE> = bufs
                .iter()
                .map(|b| D3D12_DESCRIPTOR_RANGE { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 1, BaseShaderRegister: b.reg, RegisterSpace: b.space, OffsetInDescriptorsFromTableStart: 0 })
                .collect();
            let params: Vec<D3D12_ROOT_PARAMETER> = bufs
                .iter()
                .zip(&ranges)
                .map(|(b, r)| D3D12_ROOT_PARAMETER {
                    ParameterType: if b.texture { D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE } else if b.kind == 'b' { D3D12_ROOT_PARAMETER_TYPE_CBV } else { D3D12_ROOT_PARAMETER_TYPE_SRV },
                    Anonymous: if b.texture {
                        D3D12_ROOT_PARAMETER_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: r } }
                    } else {
                        D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: b.reg, RegisterSpace: b.space } }
                    },
                    ShaderVisibility: b.vis,
                })
                .collect();
            let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), NumStaticSamplers: statics.len() as u32, pStaticSamplers: statics.as_ptr(), Flags: flags };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
            let blob = blob.unwrap();
            let root = self.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("root signature: {e}: {}", self.messages()))?;
            // One view heap and one sampler heap for the whole run (made in `Warp::new`):
            // creating shader-visible heaps per program exhausts WARP. Each draw waits for the
            // queue, so rewriting entries here is safe.
            let (views, samplers) = (self.views.clone(), self.samplers.clone());
            if all.iter().enumerate().any(|(k, b)| heap_of(k, b) >= VIEWS) {
                return Err("a heap index past the check's view heap".into());
            }
            let vstep = self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let mut res = vec![];
            let mut keep = vec![];
            for (k, b) in all.iter().enumerate() {
                let h = heap_of(k, b) as usize;
                let up = |bytes: u64| {
                    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
                    let mut r: Option<ID3D12Resource> = None;
                    self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes), D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r).unwrap();
                    let r = r.unwrap();
                    let mut p = std::ptr::null_mut();
                    r.Map(0, None, Some(&mut p)).unwrap();
                    std::ptr::copy_nonoverlapping(b.bytes.as_ptr(), p as *mut u8, b.bytes.len());
                    r.Unmap(0, None);
                    r
                };
                if !b.texture && b.heap.is_some() {
                    // A raw buffer view (ByteAddressBuffer) at its heap index.
                    let r = up(b.bytes.len() as u64);
                    let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: b.bytes.len() as u32 / 4, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
                    };
                    self.dev.CreateShaderResourceView(&r, Some(&d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + h * vstep });
                    keep.push(r);
                    continue;
                }
                if !b.texture {
                    res.push(Slot::Root(b.kind, up(b.bytes.len() as u64)));
                    continue;
                }
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: TEX as u64,
                    Height: TEX,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut t: Option<ID3D12Resource> = None;
                self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut t).unwrap();
                let t = t.unwrap();
                let src = up(b.bytes.len() as u64);
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&src),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: TEX, Height: TEX, Depth: 1, RowPitch: 16 * TEX } } },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&t), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                self.transition(&t, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                self.dev.CreateShaderResourceView(&t, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + h * vstep });
                if b.heap.is_none() {
                    res.push(Slot::Table(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: views.GetGPUDescriptorHandleForHeapStart().ptr + (h * vstep) as u64 }));
                }
                keep.push(t);
                keep.push(src);
            }
            self.submit_and_wait();
            Ok(Bound { root, res, heaps: [Some(views), Some(samplers)], _keep: keep })
        }
    }

    fn submit_and_wait(&self) {
        unsafe {
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            self.dev.GetDeviceRemovedReason().unwrap();
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
        }
    }

    /// Runs a vertex stage alone over `n` points and captures its outputs by stream output, in
    /// the order of `sems` (semantic name, index), four dwords each, per vertex.
    fn stream(&self, vs: &[u8], sems: &[(String, u32)], n: u32, b: &Bound) -> Result<Vec<u32>, String> {
        unsafe {
            let names: Vec<std::ffi::CString> = sems.iter().map(|(s, _)| std::ffi::CString::new(s.as_str()).unwrap()).collect();
            let decl: Vec<D3D12_SO_DECLARATION_ENTRY> = sems
                .iter()
                .zip(&names)
                .map(|((_, i), c)| D3D12_SO_DECLARATION_ENTRY { Stream: 0, SemanticName: windows::core::PCSTR(c.as_ptr() as *const u8), SemanticIndex: *i, StartComponent: 0, ComponentCount: 4, OutputSlot: 0 })
                .collect();
            let stride = 16 * sems.len() as u32;
            let pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(b.root.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as *const c_void, BytecodeLength: vs.len() },
                StreamOutput: D3D12_STREAM_OUTPUT_DESC { pSODeclaration: decl.as_ptr(), NumEntries: decl.len() as u32, pBufferStrides: &stride, NumStrides: 1, RasterizedStream: D3D12_SO_NO_RASTERIZED_STREAM },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let pso: Result<ID3D12PipelineState, _> = self.dev.CreateGraphicsPipelineState(&pd);
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let pso = pso.map_err(|e| format!("pipeline refused: {e}: {}", self.messages()))?;
            let size = (stride * n) as u64;
            let mk = |heap, bytes, state| {
                let hp = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes), state, None, &mut r).unwrap();
                r.unwrap()
            };
            let so = mk(D3D12_HEAP_TYPE_DEFAULT, size + 256, D3D12_RESOURCE_STATE_STREAM_OUT);
            let rb = mk(D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST);
            b.set(&self.list);
            self.list.SetPipelineState(&pso);
            self.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            let va = so.GetGPUVirtualAddress();
            // The filled-size counter sits after the data (committed buffers start zeroed).
            self.list.SOSetTargets(0, Some(&[D3D12_STREAM_OUTPUT_BUFFER_VIEW { BufferLocation: va, SizeInBytes: size, BufferFilledSizeLocation: va + size }]));
            self.list.DrawInstanced(n, 1, 0, 0);
            self.transition(&so, D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            self.list.CopyBufferRegion(&rb, 0, &so, 0, size);
            self.submit_and_wait();
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let out = std::slice::from_raw_parts(p as *const u32, size as usize / 4).to_vec();
            rb.Unmap(0, None);
            Ok(out)
        }
    }

    fn draw(&self, vs: &[u8], ps: &[u8], targets: &[u32], b: &Bound) -> Result<Vec<[u32; 4]>, String> {
        unsafe {
            let n = targets.iter().max().map_or(0, |t| t + 1);
            let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(b.root.clone())),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as *const c_void, BytecodeLength: vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as *const c_void, BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: n,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            for k in 0..n as usize {
                pd.RTVFormats[k] = DXGI_FORMAT_R32G32B32A32_UINT;
                pd.BlendState.RenderTarget[k].RenderTargetWriteMask = 0xf;
            }
            let pso: Result<ID3D12PipelineState, _> = self.dev.CreateGraphicsPipelineState(&pd);
            drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
            let pso = pso.map_err(|e| format!("pipeline refused: {e}: {}", self.messages()))?;
            let step = self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let start = self.rtv.GetCPUDescriptorHandleForHeapStart();
            for k in 0..n as usize {
                self.list.ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + k * step }, &[0.0; 4], None);
            }
            self.list.OMSetRenderTargets(n, Some(&start), true, None);
            b.set(&self.list);
            self.list.SetPipelineState(&pso);
            self.list.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
            self.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 1, bottom: 1 }]);
            self.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            self.list.DrawInstanced(3, 1, 0, 0);
            for &t in targets {
                let r = &self.targets[t as usize];
                self.transition(r, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: t as u64 * 256, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_UINT, Width: 1, Height: 1, Depth: 1, RowPitch: 256 } },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                self.transition(r, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            }
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            let e = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, e).unwrap();
            WaitForSingleObject(e, INFINITE);
            self.dev.GetDeviceRemovedReason().unwrap();
            let mut p = std::ptr::null_mut();
            self.readback.Map(0, None, Some(&mut p)).unwrap();
            let out = targets.iter().map(|&t| *(p.add(t as usize * 256) as *const [u32; 4])).collect();
            self.readback.Unmap(0, None);
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            Ok(out)
        }
    }
}

/// A buffer the lifted program declares: register kind ('t' or 'b'), register, space, contents.
struct Buf {
    name: String,
    kind: char,
    reg: u32,
    space: u32,
    /// A 2D texture of TEX x TEX RGBA32F texels, rows packed, instead of a buffer.
    texture: bool,
    /// The stages that see it (a pair binds each stage's own).
    vis: D3D12_SHADER_VISIBILITY,
    /// A static sampler (kind 's'): the game's root-signature description it stands for.
    sampler: Option<shader::rootsig::Sampler>,
    /// A view the program reaches through `ResourceDescriptorHeap[i]`: its host heap index (no
    /// root parameter).
    heap: Option<u32>,
    bytes: Vec<u8>,
}

/// Texture side and sampler heap size of the check.
const TEX: u32 = 16;
const SAMPLERS: usize = 2048;
const VIEWS: u32 = 16384;

enum Slot {
    Root(char, ID3D12Resource),
    Table(D3D12_GPU_DESCRIPTOR_HANDLE),
}

struct Bound {
    root: ID3D12RootSignature,
    res: Vec<Slot>,
    heaps: [Option<ID3D12DescriptorHeap>; 2],
    _keep: Vec<ID3D12Resource>,
}

impl Bound {
    fn set(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.SetDescriptorHeaps(&self.heaps);
            list.SetGraphicsRootSignature(&self.root);
            for (k, s) in self.res.iter().enumerate() {
                match s {
                    Slot::Root('b', r) => list.SetGraphicsRootConstantBufferView(k as u32, r.GetGPUVirtualAddress()),
                    Slot::Root(_, r) => list.SetGraphicsRootShaderResourceView(k as u32, r.GetGPUVirtualAddress()),
                    Slot::Table(h) => list.SetGraphicsRootDescriptorTable(k as u32, *h),
                }
            }
        }
    }
}

/// The lifted program's buffer and texture declarations: `ByteAddressBuffer n : register(tN,
/// spaceS);`, `Texture2D<float4> n : register(tN, spaceS);` and `cbuffer n : register(bN,
/// spaceS) { ... };`.
fn declared(hlsl: &str) -> Vec<(String, char, u32, u32)> {
    hlsl.lines()
        .filter(|l| l.starts_with("ByteAddressBuffer ") || l.starts_with("cbuffer ") || l.starts_with("Texture2D<float4> ") || l.starts_with("SamplerState "))
        .map(|l| {
            let name = l.split_whitespace().nth(1).unwrap().to_string();
            let r = &l[l.find("register(").unwrap() + 9..];
            let (reg, rest) = r.split_once(',').unwrap();
            let space = rest.trim().trim_start_matches("space");
            let space = &space[..space.find(')').unwrap()];
            (name, reg.as_bytes()[0] as char, reg[1..].parse().unwrap(), space.parse().unwrap())
        })
        .collect()
}

/// A buffer's test contents: floats near the buffer's number, no NaN or denormals, with full
/// mantissas (times 1.1) so narrowing and rounding are exercised; distinct per buffer and dword.
fn pattern(n: usize, bytes: usize) -> Vec<u8> {
    (0..bytes / 4).flat_map(|k| (((n * 64 + k % 61) as f32 * 0.25 + 1.0) * 1.1).to_bits().to_le_bytes()).collect()
}

/// Wall-clock per phase of the check, in microseconds, printed with the progress lines.
static PHASE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const PHASES: [&str; 5] = ["lift", "resources", "reference", "DXC", "WARP"];
const LIFT: usize = 0;
const RES: usize = 1;
const REF: usize = 2;
const DXC: usize = 3;
const WARP: usize = 4;

fn timed<T>(k: usize, f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let r = f();
    PHASE[k].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    r
}

fn phases() -> String {
    PHASES.iter().zip(&PHASE).map(|(n, t)| format!("{n} {:.1} s", t.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)).collect::<Vec<_>>().join(", ")
}

/// What one item of the check came to, for the progress lines.
#[derive(Clone, Copy)]
enum Came {
    Agrees,
    Disagrees,
    Unchecked,
    Skipped,
}

/// `f` over `items` on `REF_THREADS` threads (default a quarter of the processors), each with its
/// own DXC and WARP device; results in item order. Prints a progress line every 100 items, so a
/// killed run still shows its counts.
fn par_map<T: Sync, R: Send>(what: &str, items: &[T], f: impl Fn(&shader::dxc::Dxc, &Warp, &T) -> R + Sync, came: impl Fn(&R) -> Came + Sync) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let threads = std::env::var("REF_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get() / 4)).max(1);
    let (next, counts) = (AtomicUsize::new(0), [const { AtomicUsize::new(0) }; 4]);
    let started = std::time::Instant::now();
    let mut out: Vec<(usize, R)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let (dxc, warp) = (shader::dxc::Dxc::new().unwrap(), Warp::new());
                    let mut mine = vec![];
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(x) = items.get(i) else { break };
                        let r = f(&dxc, &warp, x);
                        counts[came(&r) as usize].fetch_add(1, Relaxed);
                        let done: usize = counts.iter().map(|c| c.load(Relaxed)).sum();
                        if done % 100 == 0 || done == items.len() {
                            let c = counts.each_ref().map(|c| c.load(Relaxed));
                            eprintln!("{what} {done}/{}: agree {}, disagree {}, unchecked {}, skipped {}; {:.0} s on {threads} threads ({})", items.len(), c[0], c[1], c[2], c[3], started.elapsed().as_secs_f64(), phases());
                        }
                        mine.push((i, r));
                    }
                    mine
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn came(r: &Result<Tally, String>) -> Came {
    match r {
        Ok(t) if t.bad.is_empty() => Came::Agrees,
        Ok(_) => Came::Disagrees,
        Err(_) => Came::Unchecked,
    }
}

/// What a lifted program reads besides its inputs, given the same data on both sides: each
/// declared buffer over its own pattern; on the console side, each user table's pointer in its
/// user register, buffer descriptors (V#) at the layout's table dwords pointing at those buffers,
/// root descriptors' addresses, and root constants (small integers: they index heaps) in their
/// user registers. 2D textures are TEX x TEX RGBA32F on both sides (a T# in the table; an SRV
/// table on the PC side); every sampler is point-filtered with wrap addressing (a zeroed sampler
/// heap; PC point samplers), so sampling compares bit for bit. Lane C's remainders and
/// per-table starts are 0, so the PC views start where the descriptors do.
/// Returns (user registers to set, console memory, the PC side's buffers).
fn resources(l: &shader::lift::Lifted, p: &shader::store::Program, env: &shader::lift::Env) -> Result<(Vec<(usize, u32)>, reference::Memory, Vec<Buf>), String> {
    resources_with(l, p, env, false, 0)
}

/// `resources`, with `same_vertices` for a pair's vertex program: vertex records 0-2 identical,
/// so its parameters are constant over the triangle and interpolate exactly on both sides (the
/// console's P0 + I P10 + J P20 and D3D's plane equations round differently, which a fract-like
/// pixel program magnifies), and buffer values in [0, 1), so the coordinates it computes stay
/// small (point sampling at |u| ~ 1e6 picks a different texel under D3D's fixed-point texel
/// addressing than floor(u * size)).
/// `heap_base` offsets the stage's heap views (its `lane_c_starts`) and vertex buffers, so the
/// two stages of a pair keep apart in the one descriptor heap.
fn resources_with(l: &shader::lift::Lifted, p: &shader::store::Program, env: &shader::lift::Env, same_vertices: bool, heap_base: u32) -> Result<(Vec<(usize, u32)>, reference::Memory, Vec<Buf>), String> {
    use shader::rootsig::Param;
    let not_yet: Vec<&str> = [("Texture1D", "1D images"), ("Texture3D", "3D images"), ("Texture2DArray", "image arrays"), ("RWByteAddressBuffer", "writable buffers")].iter().filter(|(k, _)| l.hlsl.contains(k)).map(|(_, n)| *n).collect();
    if !not_yet.is_empty() {
        return Err(format!("{} (not bound yet)", not_yet.join(", ")));
    }
    const SIZE: usize = 1 << 16;
    let mut bufs: Vec<Buf> = declared(&l.hlsl)
        .into_iter()
        .enumerate()
        .map(|(n, (name, kind, reg, space))| -> Result<Buf, String> {
            if kind == 's' {
                let st = env.rootsig.as_ref().and_then(|r| r.samplers.iter().find(|x| x.reg == reg && x.space == space)).ok_or(format!("static sampler s{reg} space{space} not in the root signature"))?;
                return Ok(Buf { name, kind, reg, space, texture: false, vis: D3D12_SHADER_VISIBILITY_ALL, sampler: Some(st.clone()), heap: None, bytes: vec![] });
            }
            let texture = name.starts_with("tx");
            // Root constants are small integers: programs use them as heap indices.
            let bytes = if name == "lane_c_fade" {
                // Lane C's fade mask: every sample kept (no fade).
                vec![0xff; SIZE]
            } else if name.starts_with("lane_c_") {
                vec![0; SIZE]
            } else if name.starts_with("rc") {
                (0..SIZE as u32 / 4).flat_map(|j| (1 + (j * 37 + n as u32 * 11) % 61).to_le_bytes()).collect()
            } else {
                // Texels in [0, 1), so saturated colour paths still see them.
                let x = pattern(n, if texture { 16 * (TEX * TEX) as usize } else { SIZE });
                if texture || same_vertices { x.chunks(4).flat_map(|c| (f32::from_le_bytes(c.try_into().unwrap()).fract()).to_le_bytes()).collect() } else { x }
            };
            Ok(Buf { name, kind, reg, space, texture, vis: D3D12_SHADER_VISIBILITY_ALL, sampler: None, heap: None, bytes })
        })
        .collect::<Result<_, String>>()?;
    // Views through lane C's heap: `<type> name = ResourceDescriptorHeap[lane_c_start(k) + iu];`
    // (view-table k's start plus the range's place in it). Host starts are 256 * k.
    let mut views = vec![];
    for line in l.hlsl.lines().map(str::trim) {
        let Some((lhs, rhs)) = line.split_once(" = ResourceDescriptorHeap[lane_c_start(") else { continue };
        let (ty, name) = lhs.rsplit_once(' ').ok_or(format!("heap view {line}"))?;
        let (k, rest) = rhs.split_once(") + ").ok_or(format!("heap view {line}"))?;
        let i = rest.split('u').next().unwrap_or("");
        let (k, i): (u32, u32) = (k.parse().map_err(|_| format!("heap view {line}"))?, i.parse().map_err(|_| format!("heap view {line}"))?);
        if !views.iter().any(|v: &(String, String, u32, u32)| v.1 == name) {
            views.push((ty.to_string(), name.to_string(), k, i));
        }
    }
    let other_heap = l.hlsl.matches("ResourceDescriptorHeap[").count() - l.hlsl.matches("ResourceDescriptorHeap[lane_c_start(").count() - l.hlsl.matches("ResourceDescriptorHeap[vb_.x]").count();
    if other_heap > 0 {
        return Err("heap views by computed index (not bound yet)".into());
    }
    for (ty, name, k, i) in &views {
        let texture = ty.starts_with("Texture2D<");
        if !texture && ty != "ByteAddressBuffer" {
            return Err(format!("heap view of type {ty} (not bound yet)"));
        }
        let n = bufs.len();
        let x = pattern(n, if texture { 16 * (TEX * TEX) as usize } else { SIZE });
        let bytes = if texture || same_vertices { x.chunks(4).flat_map(|c| (f32::from_le_bytes(c.try_into().unwrap()).fract()).to_le_bytes()).collect() } else { x };
        bufs.push(Buf { name: name.clone(), kind: 't', reg: 0, space: 0, texture, vis: D3D12_SHADER_VISIBILITY_ALL, sampler: None, heap: Some(heap_base + 256 * k + i), bytes });
    }
    if let Some(b) = bufs.iter_mut().find(|b| b.name == "lane_c_starts") {
        for k in 0..64usize {
            b.bytes[4 * k..4 * k + 4].copy_from_slice(&(heap_base + 256 * k as u32).to_le_bytes());
        }
    }
    // Vertex buffers (legacy vertex programs): slot n is lane C's `lane_c_vb[n]` = (heap index,
    // offset, stride, bytes) over a raw view, and on the console a V# at 16 * n in the table s[0:1]
    // points at the same bytes. Six records of 64 bytes, so vertices 6 and 7 read out of range.
    const STRIDE: u32 = 64;
    const RECORDS: u32 = 6;
    let slots: std::collections::BTreeSet<u32> = l.hlsl.match_indices("vb_ = lane_c_vb[").filter_map(|(at, m)| l.hlsl[at + m.len()..].split(']').next()?.parse().ok()).collect();
    let mut vbs = vec![];
    for &slot in &slots {
        let n = bufs.len();
        vbs.push((slot, n));
        let mut bytes = pattern(n, 4096);
        if same_vertices {
            bytes = bytes.chunks(4).flat_map(|c| (f32::from_le_bytes(c.try_into().unwrap()).fract()).to_le_bytes()).collect();
        }
        if same_vertices {
            let first: Vec<u8> = bytes[..STRIDE as usize].to_vec();
            for r in 1..3 {
                bytes[r * STRIDE as usize..(r + 1) * STRIDE as usize].copy_from_slice(&first);
            }
        }
        bufs.push(Buf { name: format!("vb{slot}"), kind: 't', reg: 0, space: 0, texture: false, vis: D3D12_SHADER_VISIBILITY_ALL, sampler: None, heap: Some(heap_base + 4000 + slot), bytes });
    }
    if let Some(b) = bufs.iter_mut().find(|b| b.name == "lane_c_draw") {
        for &(slot, _) in &vbs {
            for (j, x) in [heap_base + 4000 + slot, 0, STRIDE, STRIDE * RECORDS].iter().enumerate() {
                let o = 16 * slot as usize + 4 * j;
                b.bytes[o..o + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
    }
    let at = |n: usize| 0x10_0000u64 * (n as u64 + 1);
    let mut mem = reference::Memory::default();
    let mut sregs = vec![];
    if !vbs.is_empty() {
        // Buffer resource (guide 8.1.8 table 37): base, stride, num_records, dst_sel XYZW,
        // format 77, OOB_SELECT 1 (index against num_records only, as lane C's bound).
        let mut t = vec![0u8; 256];
        for &(slot, n) in &vbs {
            let v = [at(n) as u32, (at(n) >> 32) as u32 & 0xffff | STRIDE << 16, RECORDS, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 77 << 12 | 1 << 28];
            for (j, d) in v.iter().enumerate() {
                let o = 16 * slot as usize + 4 * j;
                t[o..o + 4].copy_from_slice(&d.to_le_bytes());
            }
        }
        mem.map(0x3000_0000, t);
        sregs.push((0, 0x3000_0000));
        sregs.push((1, 0));
    }
    let (Some(rs), Some(base)) = (&env.rootsig, shader::layout::table_base(p.stage)) else {
        for (n, b) in bufs.iter().enumerate() {
            mem.map(at(n), b.bytes.clone());
        }
        return Ok((sregs, mem, bufs));
    };
    let lay = shader::layout::parse(&p.layout);
    // Root constants: dword j of bR in user register base + off + j, and in the cbuffer.
    // Root constants: the layout names the parameter by index (lane X, X-541); its first user
    // register follows the parameters before it (a table one, constants one per dword, a root
    // descriptor two), as the lift places them.
    let size = |x: &Param| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 };
    for &(reg, idx) in &lay.constants {
        let Some(&Param::Constants { reg: r0, num }) = rs.params.get(idx as usize) else { continue };
        if r0 != reg {
            continue;
        }
        let off: u32 = rs.params[..idx as usize].iter().map(size).sum();
        if let Some(b) = bufs.iter_mut().find(|b| b.name == format!("rc{idx}")) {
            for j in 0..num as usize {
                sregs.push(((base + off) as usize + j, u32::from_le_bytes(b.bytes[4 * j..4 * j + 4].try_into().unwrap())));
            }
        }
    }
    // By declared name: root-bound buffers only (a heap view's local name can spell the same).
    let index = |bufs: &[Buf], name: String| bufs.iter().position(|b| b.name == name && b.heap.is_none());
    // Root descriptors: the buffer's 64-bit address in two user registers.
    for w in lay.other.iter().filter(|w| w[1] == 0x100) {
        let Some((reg, space)) = rs.params.iter().find_map(|x| if let Param::Srv { reg, space } = x { (*reg == w[3]).then_some((*reg, *space)) } else { None }) else { continue };
        if let Some(n) = index(&bufs, format!("rt{reg}_{space}")) {
            let r = (base + (w[5] >> 16 & 0xff)) as usize;
            sregs.push((r, at(n) as u32));
            sregs.push((r + 1, (at(n) >> 32) as u32));
        }
    }
    // User tables: at least 4 KiB each, zero (unbound) except the buffer descriptors.
    let spaces: Vec<u32> = rs.params.iter().filter_map(|x| if let Param::Table { space, .. } = x { Some(*space) } else { None }).collect();
    let mut tables = vec![vec![0u8; 1 << 16]; spaces.len()];
    // Heap view (k, i) is range i of the k-th table that holds views (lane C's order).
    let view_tables: Vec<usize> = rs.params.iter().filter_map(|x| if let Param::Table { ranges, .. } = x { Some(ranges) } else { None }).enumerate().filter(|(_, r)| !r.iter().all(|x| x.0 == shader::rootsig::Range::Sampler)).map(|(t, _)| t).collect();
    let tables_ranges: Vec<&Vec<(shader::rootsig::Range, u32)>> = rs.params.iter().filter_map(|x| if let Param::Table { ranges, .. } = x { Some(ranges) } else { None }).collect();
    let mut facts: Vec<(usize, [u32; 8])> = vec![];
    let heap_view_of = |b: &shader::layout::Binding| -> Option<usize> {
        let k = view_tables.iter().position(|&t| t == b.table as usize)? as u32;
        let want = if b.kind == 0x302 { shader::rootsig::Range::Cbv } else { shader::rootsig::Range::Srv };
        let i = tables_ranges[b.table as usize].iter().position(|r| r.0 == want && r.1 == b.register)? as u32;
        bufs.iter().position(|x| x.heap == Some(heap_base + 256 * k + i))
    };
    for b in &lay.bindings {
        let Some(&space) = spaces.get(b.table as usize) else { continue };
        let o = 4 * b.dword as usize;
        let hv = heap_view_of(b);
        let v: Vec<u32> = if let Some(n) = index(&bufs, format!("tx{}_{space}", b.register)).filter(|_| b.kind == 0x300).or(hv.filter(|&n| bufs[n].texture)) {
            // Image resource (guide 8.2.10 table 45), as the executor reads it: base / 256,
            // format 77 (32_32_32_32 float), width and height - 1, dst_sel XYZW, levels 0-0,
            // SW mode 0 (linear).
            let (base, m) = (at(n) >> 8, (TEX - 1) as u64);
            let q0 = base | 77 << 52 | (m & 3) << 62;
            let q1 = m >> 2 | m << 14 | (4 | 5 << 3 | 6 << 6 | 7 << 9) << 32;
            vec![q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32, 0, 0, 0, 0]
        } else {
            let name = match b.kind {
                0x302 => format!("cb{}_{space}", b.register),
                0x300 => format!("tb{}_{space}", b.register),
                _ => continue,
            };
            let root = index(&bufs, name);
            let Some(n) = root.or(hv) else { continue };
            if root.is_none() && b.kind == 0x300 && l.hlsl.contains(&format!("amd_fmt({},", bufs[n].name)) {
                // A heap view the program reads typed: one 32-bit float per element. The
                // console reads stride 4, SIZE / 4 records, format 32_FLOAT, OOB_SELECT 1 (index
                // against num_records); lane C's view facts say the same to the lifted program:
                // [buffer, element bytes, elements, bytes, DXGI_FORMAT_R32_FLOAT, default
                // mapping, flags 0, 0] at the view's heap slot.
                let slot = bufs[n].heap.unwrap() as usize;
                facts.push((slot, [1u32, 4, SIZE as u32 / 4, SIZE as u32, 41, 0x1688, 0, 0]));
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff | 4 << 16, SIZE as u32 / 4, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 1 << 28]
            } else {
                // Buffer resource (RDNA 2 guide 8.1.8 table 37): base, stride 0, num_records =
                // size, dst_sel XYZW, format 32_FLOAT, OOB_SELECT 3 (raw).
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff, SIZE as u32, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28]
            }
        };
        // A table grows to hold its highest binding.
        let t = &mut tables[b.table as usize];
        if t.len() < o + 4 * v.len() {
            t.resize(o + 4 * v.len(), 0);
        }
        for (k, d) in v.iter().enumerate() {
            t[o + 4 * k..o + 4 * k + 4].copy_from_slice(&d.to_le_bytes());
        }
    }
    if let Some(f) = bufs.iter_mut().find(|b| b.name == "lane_c_facts") {
        for (slot, w) in facts {
            let need = (slot + 1) * 32;
            if f.bytes.len() < need {
                f.bytes.resize(need, 0);
            }
            for (j, x) in w.iter().enumerate() {
                f.bytes[slot * 32 + 4 * j..slot * 32 + 4 * j + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
    }
    if l.hlsl.contains("SamplerDescriptorHeap") {
        if rs.flags & 0x800 == 0 {
            return Err("samplers from a heap the root signature does not index".into());
        }
        // The heap pointers follow the root parameters' user registers, the view heap first
        // (as the lifter places them). An all-zero S# is point filtering with wrap addressing
        // (guide 8.2.11 table 46: filters 0 point, clamp 0 wrap), as the PC side's samplers are.
        let r = base + rs.params.iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum::<u32>() + (rs.flags & 0x400 != 0) as u32;
        sregs.push((r as usize, 0x2000_0000));
        mem.map(0x2000_0000, vec![0; 16 * SAMPLERS]);
    }
    // Tables spaced by the largest, rounded up to 64 KiB, so a grown one overlaps no other.
    let stride = tables.iter().map(|t| t.len()).max().unwrap_or(0).div_ceil(0x1_0000).max(1) as u64 * 0x1_0000;
    for (t, bytes) in tables.into_iter().enumerate() {
        let a = 0x1000_0000 + stride * t as u64;
        sregs.push(((base + t as u32) as usize, a as u32));
        mem.map(a, bytes);
    }
    for (n, b) in bufs.iter().enumerate() {
        mem.map(at(n), b.bytes.clone());
    }
    Ok((sregs, mem, bufs))
}

/// Each program's lift environment (root signature and packed inputs from its container), built
/// as `shader-tool lift` builds it.
fn envs() -> std::collections::HashMap<String, shader::lift::Env> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let tag = sites.get("priv_tag").unwrap() as u16;
    let mut out = std::collections::HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        let Ok(d) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        let rootsig = shader::container::chunk(&d, b"PRIV").and_then(|c| shader::rootsig::decode(c, tag).ok());
        let psv_inputs = shader::container::chunk(&d, b"PSV0").and_then(|c| shader::sig::psv(c).ok()).map(|p| p.inputs);
        out.insert(f[0].to_string(), shader::lift::Env { rootsig, psv_inputs, numthreads: None, ..Default::default() });
    }
    out
}

fn programs() -> Vec<(String, shader::store::Program)> {
    let mut progs = vec![];
    for e in std::fs::read_dir(shader::programs_dir()).expect("extracted programs (shader-tool extract)") {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "prog") {
            progs.push((p.file_stem().unwrap().to_string_lossy().into_owned(), shader::store::Program::from_bytes(&std::fs::read(&p).unwrap()).unwrap()));
        }
    }
    progs.sort_by(|a, b| a.0.cmp(&b.0));
    progs
}

/// The game's vertex/pixel pairs (its graphics records), by program key, as `shader-tool link`
/// reads them.
fn game_pairs() -> std::collections::BTreeSet<(String, String)> {
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let cache = host::paths::cache_dir().join("shader");
    let data = std::fs::read(cache.join("entry0.bin")).unwrap();
    let st = shader::store::Store::parse(&data, sites.get("store_magic").unwrap() as u32).unwrap();
    let mut key_of = std::collections::HashMap::new();
    for l in std::fs::read_to_string(cache.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if let (Ok(c), Ok(k)) = (f[1].parse::<u32>(), f[2].parse::<u32>()) {
            key_of.insert((c, k), f[0].to_string());
        }
    }
    let mut out = std::collections::BTreeSet::new();
    for g in &st.graphics {
        let (pc, vc) = (g.slots[0].0, g.slots[1].0);
        if let (Some(pk), Some(vk)) = (key_of.get(&(pc, 0)), key_of.get(&(vc, 1))) {
            out.insert((vk.clone(), pk.clone()));
        }
    }
    out
}

/// The entry point's parameters, (type, name, semantic), from `Out main(...)` or `void main(...)`.
fn main_params(hlsl: &str) -> Vec<(String, String, String)> {
    let Some(at) = hlsl.find("Out main(").or_else(|| hlsl.find("void main(")) else { return vec![] };
    let rest = &hlsl[at..];
    let (Some(a), Some(b)) = (rest.find('('), rest.find(')')) else { return vec![] };
    rest[a + 1..b]
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            let (decl, sem) = x.split_once(':').map_or((x, ""), |(d, s)| (d.trim(), s.trim()));
            let w: Vec<&str> = decl.split_whitespace().collect();
            (w[..w.len().saturating_sub(1)].join(" "), w.last().copied().unwrap_or("").to_string(), sem.to_string())
        })
        .collect()
}

/// Vertex programs the check can feed: inputs only the vertex id and the start vertex (0 in
/// our draws); vertex buffers come from `resources`.
fn vertex_inputs_ok(l: &shader::lift::Lifted) -> Result<(), String> {
    let other: Vec<String> = main_params(&l.hlsl).into_iter().map(|p| p.2).filter(|s| s != "SV_VertexID" && s != "SV_StartVertexLocation").collect();
    if !other.is_empty() {
        return Err(format!("vertex inputs {other:?}"));
    }
    Ok(())
}

/// The console's start for a vertex program: vertex ids in v0 of the given lanes, the start
/// vertex (0) in s2 where the lift reads it.
fn vertex_wave(sregs: &[(usize, u32)], lanes: usize) -> Wave {
    let mut w = Wave::new(64);
    w.set_mask(reference::EXEC, (1u64 << lanes) - 1);
    w.s[2] = 0;
    for &(r, x) in sregs {
        w.s[r] = x;
    }
    for lane in 0..lanes {
        w.v[0][lane] = lane as u32;
    }
    w
}

/// For a component derived from a filtered (bilinear) sample: equal within 2^-7 of the larger
/// magnitude or absolutely (texels here are in [0, 1)). The hardware's filter weights carry a
/// few fraction bits only (D3D asks for 8 subtexel bits), so filtered values are counted apart.
fn near_filtered(a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a) as f64, f32::from_bits(b) as f64);
    same(a, b) || (x - y).abs() <= (2f64).powi(-7) * x.abs().max(y.abs()).max(1.0)
}

#[derive(Default)]
struct Tally {
    components: usize,
    approximate: usize,
    approx_exact: usize,
    filtered: usize,
    bad: Vec<String>,
}

impl Tally {
    fn compare(&mut self, what: String, got: u32, want: u32, approx: bool, filtered: bool) {
        self.components += 1;
        self.approximate += (approx && !filtered) as usize;
        self.approx_exact += (approx && !filtered && same(got, want)) as usize;
        self.filtered += filtered as usize;
        let ok = if filtered { near_filtered(got, want) } else if approx { near(got, want) } else { same(got, want) };
        if !ok {
            self.bad.push(format!("{what}: WARP {got:#010x} reference {want:#010x}{}", if filtered { " (filtered)" } else { "" }));
        }
    }
}

/// The output field's export target: `pos` 12, `p{n}`/`pf{n}` 32 + n.
fn vertex_target(f: &str) -> Result<u32, String> {
    if f == "pos" {
        return Ok(12);
    }
    f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse::<u32>().map(|n| 32 + n).map_err(|_| format!("output field {f}"))
}

/// One vertex program: eight vertices by stream output against the reference's lanes 0-7.
fn check_vertex(dxc: &shader::dxc::Dxc, warp: &Warp, key: &str, l: &shader::lift::Lifted, p: &shader::store::Program, env: &shader::lift::Env) -> Result<Tally, String> {
    vertex_inputs_ok(l)?;
    let (sregs, mem, bufs) = timed(RES, || resources(l, p, env))?;
    let code = shader::isa::decode(&p.code).map_err(|e| format!("decode: {}", e.why))?;
    let done = timed(REF, || reference::run(&code, vertex_wave(&sregs, 8), &mem, 1 << 20)).map_err(|e| format!("reference refuses: {e}"))?;
    let sems: Vec<(String, u32)> = l
        .outputs
        .iter()
        .map(|(_, d)| {
            let s = d.split(':').nth(1).ok_or(format!("output declaration {d}"))?.trim().trim_end_matches(';');
            let n = s.trim_end_matches(|c: char| c.is_ascii_digit());
            Ok((n.to_string(), s[n.len()..].parse().unwrap_or(0)))
        })
        .collect::<Result<_, String>>()?;
    let vs = timed(DXC, || dxc.compile(&l.hlsl, l.profile, check_args())).map_err(|e| format!("DXC: {e}"))?;
    let got = timed(WARP, || warp.stream(&vs, &sems, 8, &warp.bind(&bufs)?).map_err(|e| format!("WARP refuses: {e}")))?;
    let mut t = Tally::default();
    for (j, (f, _)) in l.outputs.iter().enumerate() {
        let target = vertex_target(f)?;
        // A parameter below the highest that the program never exports is 0 in the HLSL and
        // has no export here: nothing to compare.
        let Some(e) = done.exports.iter().find(|e| e.target == target) else { continue };
        for k in 0..8usize {
            for c in 0..4 {
                let Some(w) = e.component(k, c) else { continue };
                t.compare(format!("{key} vertex {k} {f}.{c}"), got[(k * l.outputs.len() + j) * 4 + c], w, e.approximate(k, c), e.filtered(k, c));
            }
        }
    }
    Ok(t)
}

/// One pixel program: our vertex stage feeds it the test attributes; one pixel against the
/// reference fed the same values as P0, P10, P20.
fn check_pixel(dxc: &shader::dxc::Dxc, warp: &Warp, l: &shader::lift::Lifted, key: &str, p: &shader::store::Program, env: &shader::lift::Env) -> Result<Tally, String> {
    let ins = inputs(&l.hlsl);
    if reads_position(&l.hlsl) {
        return Err("reads the position (its input registers are not modelled yet)".into());
    }
    let (sregs, mut mem, bufs) = timed(RES, || resources(l, p, env))?;
    let attrs = ins.iter().filter(|(_, f)| f != "pos_").map(|(_, f)| f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse::<usize>().map_err(|_| format!("input field {f}"))).collect::<Result<Vec<_>, _>>()?.into_iter().max();
    mem.params = (0..attrs.map_or(0, |m| m + 1)).map(|n| [0, 1, 2, 3].map(|c| [attr_value(n, c, 0).to_bits(), (attr_value(n, c, 1) - attr_value(n, c, 0)).to_bits(), (attr_value(n, c, 2) - attr_value(n, c, 0)).to_bits()])).collect();
    let code = shader::isa::decode(&p.code).map_err(|e| format!("decode: {}", e.why))?;
    // The pixel's barycentrics: our triangle's vertex 1 and 2 weights at the one pixel's centre
    // are 0.25 and 0.25 (w = 1, so perspective and linear agree). The lifter reads them as
    // persp_center I, J in v0, v1. inferred: the console's I and J weight the primitive's
    // second and third vertices, as P10 and P20 say.
    let mut wave = Wave::new(64);
    for &(r, x) in &sregs {
        wave.s[r] = x;
    }
    for lane in 0..64 {
        (wave.v[0][lane], wave.v[1][lane]) = (0.25f32.to_bits(), 0.25f32.to_bits());
    }
    let done = timed(REF, || reference::run(&code, wave, &mem, 1 << 20)).map_err(|e| format!("reference refuses: {e}"))?;
    let want = expected(&done, &l.outputs)?;
    let ps = timed(DXC, || dxc.compile(&pixel_stage(&l.hlsl, &l.outputs, !ins.is_empty()), l.profile, check_args())).map_err(|e| format!("DXC: {e}"))?;
    let vs = timed(DXC, || dxc.compile(&vertex_stage(&signature(&dxc.disassemble(&ps).map_err(|e| format!("DXC: {e}"))?)), "vs_6_6", check_args())).map_err(|e| format!("our vertex stage: {e}"))?;
    let targets: Vec<u32> = want.iter().map(|w| w.0).collect();
    let got = timed(WARP, || warp.draw(&vs, &ps, &targets, &warp.bind(&bufs)?).map_err(|e| format!("WARP refuses: {e}")))?;
    let mut t = Tally::default();
    for ((tg, w, ap, fl), g) in want.iter().zip(&got) {
        for c in 0..4 {
            if let Some(w) = w[c] {
                t.compare(format!("{key} o{tg}.{c}"), g[c], w, ap[c], fl[c]);
            }
        }
    }
    Ok(t)
}

/// The lifted vertex stage with only its position replaced: our triangle over the one pixel,
/// by vertex id, so the pixel's weights are known (I = J = 0.25). Its own position is checked
/// by stream output; every parameter it exports goes out as it computes it. The wrapper takes
/// the lifted entry's own parameters, so the stage's signature is unchanged.
fn vertex_pair_stage(hlsl: &str) -> String {
    let params = main_params(hlsl);
    let mut decl: Vec<String> = params.iter().map(|(t, n, s)| format!("{t} {n} : {s}")).collect();
    let args: Vec<String> = params.iter().map(|p| p.1.clone()).collect();
    let id = match params.iter().find(|p| p.2 == "SV_VertexID") {
        Some(p) => p.1.clone(),
        None => {
            decl.push("uint id_ : SV_VertexID".into());
            "id_".into()
        }
    };
    let mut s = hlsl.replacen("Out main(", "Out lifted_vs(", 1);
    s += &format!("Out main({}) {{\n    float2 p_[3] = {{ float2(-1, -1), float2(-1, 3), float2(3, -1) }};\n    Out o = lifted_vs({});\n    o.pos = float4(p_[{id}], 0.5, 1);\n    return o;\n}}\n", decl.join(", "), args.join(", "));
    s
}

/// One game pair: the lifted vertex program feeds the lifted pixel program in one pipeline; the
/// reference runs the vertex program on vertices 0-2 and feeds its parameter exports to the
/// pixel program as P0, P10, P20. Returns the comparison and whether a parameter the pixel
/// program reads differs between the vertices.
fn check_pair(dxc: &shader::dxc::Dxc, warp: &Warp, (vk, vl, vp, venv): (&str, &shader::lift::Lifted, &shader::store::Program, &shader::lift::Env), (pk, pl, pp, penv): (&str, &shader::lift::Lifted, &shader::store::Program, &shader::lift::Env)) -> Result<(Tally, bool), String> {
    if pl.void || reads_position(&pl.hlsl) || !vl.outputs.iter().any(|(f, _)| f == "pos") {
        return Err("pixel program void or reading the position, or vertex program without one".into());
    }
    vertex_inputs_ok(vl)?;
    let (vs_regs, vs_mem, mut vs_bufs) = timed(RES, || resources_with(vl, vp, venv, true, 0)).map_err(|e| format!("vertex program: {e}"))?;
    let (ps_regs, mut ps_mem, mut ps_bufs) = timed(RES, || resources_with(pl, pp, penv, false, 8192)).map_err(|e| format!("pixel program: {e}"))?;
    let vcode = shader::isa::decode(&vp.code).map_err(|e| format!("decode: {}", e.why))?;
    let vd = timed(REF, || reference::run(&vcode, vertex_wave(&vs_regs, 3), &vs_mem, 1 << 20)).map_err(|e| format!("the reference refuses the vertex program: {}", e.split(" at 0x").next().unwrap_or("")))?;
    // Its parameters as the primitive's: P0 = vertex 0, P10 = 1 - 0, P20 = 2 - 0. A parameter or
    // component it never exports is 0, as the lifted Out's zero start holds it.
    let ins = inputs(&pl.hlsl);
    let read: Vec<usize> = ins.iter().filter(|(_, f)| f != "pos_").map(|(_, f)| f.trim_start_matches(|c: char| c.is_ascii_alphabetic()).parse().map_err(|_| format!("input field {f}"))).collect::<Result<_, String>>()?;
    let last = read.iter().max().map_or(0, |m| m + 1);
    let (mut vs_approx, mut differs) = (false, false);
    ps_mem.params = (0..last)
        .map(|n| {
            let e = vd.exports.iter().find(|e| e.target == 32 + n as u32);
            [0, 1, 2, 3].map(|c| {
                let at = |k: usize| e.and_then(|e| e.component(k, c)).unwrap_or(0);
                vs_approx |= e.is_some_and(|e| (0..3).any(|k| e.approximate(k, c)));
                differs |= read.contains(&n) && (at(1) != at(0) || at(2) != at(0));
                let f = |k: usize| f32::from_bits(at(k));
                [at(0), (f(1) - f(0)).to_bits(), (f(2) - f(0)).to_bits()]
            })
        })
        .collect();
    let mut w = Wave::new(64);
    for &(r, x) in &ps_regs {
        w.s[r] = x;
    }
    for lane in 0..64 {
        (w.v[0][lane], w.v[1][lane]) = (0.25f32.to_bits(), 0.25f32.to_bits());
    }
    let pcode = shader::isa::decode(&pp.code).map_err(|e| format!("decode: {}", e.why))?;
    let pd = timed(REF, || reference::run(&pcode, w, &ps_mem, 1 << 20)).map_err(|e| format!("the reference refuses the pixel program: {}", e.split(" at 0x").next().unwrap_or("")))?;
    let want = expected(&pd, &pl.outputs)?;
    // The pair on WARP: the wrappers must keep the lifted stages' signatures.
    let compile = |src: &str, profile: &str| timed(DXC, || dxc.compile(src, profile, check_args())).map_err(|e| format!("DXC: {e}"));
    let dis = |b: &[u8]| timed(DXC, || dxc.disassemble(b)).map_err(|e| format!("DXC: {e}"));
    let vs = compile(&vertex_pair_stage(&vl.hlsl), vl.profile)?;
    if signature_of(&dis(&vs)?, "; Output signature:") != signature_of(&dis(&compile(&vl.hlsl, vl.profile)?)?, "; Output signature:") {
        return Err("our wrapper changed the vertex stage's output signature".into());
    }
    let ps = compile(&pixel_stage(&pl.hlsl, &pl.outputs, !ins.is_empty()), pl.profile)?;
    if signature(&dis(&ps)?) != signature(&dis(&compile(&pl.hlsl, pl.profile)?)?) {
        return Err("our wrapper changed the pixel stage's input signature".into());
    }
    for b in &mut vs_bufs {
        b.vis = D3D12_SHADER_VISIBILITY_VERTEX;
    }
    for b in &mut ps_bufs {
        b.vis = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    vs_bufs.append(&mut ps_bufs);
    let targets: Vec<u32> = want.iter().map(|w| w.0).collect();
    let got = timed(WARP, || warp.draw(&vs, &ps, &targets, &warp.bind(&vs_bufs)?).map_err(|e| format!("WARP refuses the pair: {e}")))?;
    let mut t = Tally::default();
    for ((tg, w, ap, fl), g) in want.iter().zip(&got) {
        for c in 0..4 {
            if let Some(w) = w[c] {
                t.compare(format!("{vk}+{pk} o{tg}.{c}"), g[c], w, ap[c] || vs_approx, fl[c]);
            }
        }
    }
    Ok((t, differs))
}

/// Reasons a program was not checked, counted by kind (the program key and the offset dropped).
fn by_reason(unchecked: &[(String, String)]) -> std::collections::BTreeMap<String, usize> {
    let mut m = std::collections::BTreeMap::new();
    for (_, why) in unchecked {
        let w = why.split(" at 0x").next().unwrap_or(why);
        let w: String = w.chars().take(140).collect();
        *m.entry(w).or_default() += 1;
    }
    m
}

/// Fails when fewer than `floor` were checked, naming the commonest reasons the rest were not
/// (a wrapper DXC refuses shows up here by its error, not only as a short count).
fn floor(what: &str, checked: usize, floor: usize, unchecked: &[(String, String)]) {
    if checked < floor {
        let mut r: Vec<(String, usize)> = by_reason(unchecked).into_iter().collect();
        r.sort_by(|a, b| b.1.cmp(&a.1));
        let top: Vec<String> = r.iter().take(3).map(|(w, n)| format!("{n} x {w}")).collect();
        panic!("checked {checked} {what}, fewer than the {floor} checked before; commonest reasons not checked: {top:#?}");
    }
}

/// Disagreements already reported to the lifting lane, one per line, exactly as printed (kept
/// outside the tree: they name programs). Each must still disagree, so an entry is removed the
/// moment its fix lands. Returns the remaining disagreements.
fn without_known(mut bad: Vec<String>, checked: Option<&std::collections::BTreeSet<String>>) -> Vec<String> {
    let known_at = host::paths::sites_dir().parent().unwrap().join("lane-f-known-disagreements.txt");
    let known: Vec<String> = std::fs::read_to_string(&known_at).unwrap_or_default().lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
    // Fixed: its program was checked and the line no longer appears. Unchecked: nothing known.
    let fixed: Vec<&String> = known.iter().filter(|k| checked.is_some_and(|c| c.contains(k.split(' ').next().unwrap_or(""))) && !bad.contains(k)).collect();
    assert!(fixed.is_empty(), "known disagreements that now agree (delete them from {}): {fixed:#?}", known_at.display());
    bad.retain(|b| !known.contains(b));
    eprintln!("known disagreements, reported and awaiting the lift's fix: {}", known.len());
    bad
}

/// Plan 7 on the game's own pairs: the lifted vertex program feeds the lifted pixel program in
/// one real pipeline on WARP, against the chained reference. So linkage (export n reaches input
/// n, interpolated or flat) is checked against the console's meaning, not only accepted by the
/// driver. A pair the check cannot set up is counted with its reason; only a disagreement or
/// the floor fails.
#[test]
#[ignore = "full extracted shader corpus sweep on WARP (requires shader-tool extract)"]
fn lifted_pairs_agree_with_the_reference_executor() {
    let progs: std::collections::HashMap<String, shader::store::Program> = programs().into_iter().collect();
    let envs = envs();
    let no_env = shader::lift::Env::default();
    // REF_ONLY=<key>[,<key>...]: only the pairs with one of those programs.
    let only = |k: &String| std::env::var("REF_ONLY").map_or(true, |o| o.split(',').any(|x| x == k));
    let pairs: Vec<(String, String)> = game_pairs().into_iter().filter(|(v, p)| only(v) || only(p)).collect();
    let env = |k: &str| envs.get(k).unwrap_or(&no_env);
    // One conversion per program, not one per pair it appears in.
    let started = std::time::Instant::now();
    let keys: Vec<&String> = pairs.iter().flat_map(|(v, p)| [v, p]).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let lifts = par_map("lifting", &keys, |_, _, k| timed(LIFT, || shader::lift::lift_with(k, progs.get(*k)?, env(k)).ok()), |l| if l.is_some() { Came::Agrees } else { Came::Skipped });
    let lifted: std::collections::HashMap<&String, shader::lift::Lifted> = keys.iter().copied().zip(lifts).filter_map(|(k, l)| Some((k, l?))).collect();
    let lift = |k: &String| lifted.get(k);
    let results = par_map(
        "pairs",
        &pairs,
        |dxc, warp, (vk, pk)| {
            let (vl, pl) = (lift(vk)?, lift(pk)?);
            Some(check_pair(dxc, warp, (vk, vl, &progs[vk], env(vk)), (pk, pl, &progs[pk], env(pk))))
        },
        |r| match r {
            None => Came::Skipped,
            Some(Ok((t, _))) if t.bad.is_empty() => Came::Agrees,
            Some(Ok(_)) => Came::Disagrees,
            Some(Err(_)) => Came::Unchecked,
        },
    );
    let (mut both, mut checked, mut varying, mut components) = (0, 0, 0, 0);
    let mut unchecked = vec![];
    let mut bad = vec![];
    for ((vk, pk), r) in pairs.iter().zip(results) {
        let Some(r) = r else { continue };
        both += 1;
        match r {
            Ok((t, differs)) => {
                checked += 1;
                varying += differs as usize;
                components += t.components;
                bad.extend(t.bad);
            }
            Err(e) => unchecked.push((format!("{vk}+{pk}"), e)),
        }
    }
    eprintln!("time {:.0} s ({})", started.elapsed().as_secs_f64(), phases());
    eprintln!("game pairs {}: both lifted {both}; checked {checked} as real pipelines ({varying} with a parameter the pixel program reads that differs between the vertices; {components} output components); not checked {}", pairs.len(), unchecked.len());
    for (w, n) in by_reason(&unchecked) {
        eprintln!("  not checked, {w}: {n}");
    }
    let bad = without_known(bad, None);
    eprintln!("pairs check: {}", if bad.is_empty() && checked >= 466 { "PASS" } else { "FAIL" });
    assert!(bad.is_empty(), "{bad:#?}");
    floor("pairs", checked, 466, &unchecked);
}

/// Plan 7: every lifted program on WARP against the reference executor. A program the check
/// cannot set up is counted with its reason and the run goes on; only a disagreement or a
/// floor fails.
#[test]
#[ignore = "full extracted shader corpus sweep on WARP (requires shader-tool extract)"]
fn lifted_programs_agree_with_the_reference_executor() {
    let progs = programs();
    let envs = envs();
    let no_env = shader::lift::Env::default();
    let (mut lifted, mut void, mut checked, mut checked_vs, mut with_inputs) = (0, 0, 0, 0, 0);
    let (mut components, mut components_vs, mut approximate, mut approx_exact) = (0, 0, 0, 0);
    let (mut filtered_programs, mut filtered_components) = (0, 0);
    let mut unchecked: Vec<(String, String)> = vec![];
    let mut bad = vec![];
    let mut disagreeing = std::collections::BTreeSet::new();
    let mut checked_keys = std::collections::BTreeSet::new();
    let started = std::time::Instant::now();
    // Per program: None if it does not lift; else (void, vertex, with inputs, the check).
    let results = par_map(
        "programs",
        &progs,
        |dxc, warp, (key, p)| {
            // Compute programs are not drawn here (lane E's compute check runs them): not lifted.
            // REF_ONLY=<key>[,<key>...]: only those programs (the floors then fail).
            if p.stage == shader::lift::COMPUTE || std::env::var("REF_ONLY").is_ok_and(|o| !o.split(',').any(|k| k == key)) {
                return None;
            }
            let env = envs.get(key).unwrap_or(&no_env);
            let t = std::time::Instant::now();
            let l = timed(LIFT, || shader::lift::lift_with(key, p, env));
            if t.elapsed().as_secs_f64() > 1.0 {
                eprintln!("slow lift {key}: stage {} {:.1} s, {}", p.stage, t.elapsed().as_secs_f64(), l.as_ref().map_or_else(|e| format!("refused: {}", e.chars().take(80).collect::<String>()), |_| "lifted".into()));
            }
            let l = l.ok()?;
            if std::env::var("REF_HLSL").is_ok_and(|k| k == *key) {
                eprintln!("{}", l.hlsl);
                eprintln!("static samplers: {:?}", env.rootsig.as_ref().map(|r| &r.samplers));
            }
            if l.void {
                return Some((true, false, false, Err(String::new())));
            }
            if std::env::var_os("REF_TRACE").is_some() {
                eprintln!("trace {key}");
            }
            let vertex = l.profile.starts_with("vs_");
            let r = if vertex {
                check_vertex(dxc, warp, key, &l, p, env)
            } else if l.profile.starts_with("ps_") {
                check_pixel(dxc, warp, &l, key, p, env)
            } else {
                Err(format!("{} programs are not drawn by this check", l.profile))
            };
            Some((false, vertex, !inputs(&l.hlsl).is_empty(), r))
        },
        |r| match r {
            None | Some((true, ..)) => Came::Skipped,
            Some((.., r)) => came(r),
        },
    );
    // REF_OUT=<path>: one verdict per lifted program, key<TAB>verdict (lane D's scene table).
    let mut verdicts = String::new();
    for ((key, _), r) in progs.iter().zip(results) {
        let Some((is_void, vertex, has_inputs, r)) = r else { continue };
        lifted += 1;
        if is_void {
            void += 1;
            verdicts += &format!("{key}	void
");
            continue;
        }
        verdicts += &match &r {
            Ok(t) if t.bad.is_empty() => format!("{key}	agree
"),
            Ok(t) => format!("{key}	disagree: {}
", t.bad[0]),
            Err(e) => format!("{key}	unchecked: {}
", e.lines().next().unwrap_or("")),
        };
        match r {
            Ok(t) => {
                checked_keys.insert(key.clone());
                if vertex {
                    checked_vs += 1;
                    components_vs += t.components;
                } else {
                    checked += 1;
                    components += t.components;
                    with_inputs += has_inputs as usize;
                }
                approximate += t.approximate;
                approx_exact += t.approx_exact;
                filtered_programs += (t.filtered > 0) as usize;
                filtered_components += t.filtered;
                if !t.bad.is_empty() {
                    disagreeing.insert(key.clone());
                }
                bad.extend(t.bad);
            }
            Err(e) => unchecked.push((key.clone(), e)),
        }
    }
    if let Ok(at) = std::env::var("REF_OUT") {
        std::fs::write(&at, verdicts).unwrap_or_else(|e| eprintln!("REF_OUT {at}: {e}"));
    }
    let disagree = disagreeing.len();
    eprintln!("time {:.0} s ({})", started.elapsed().as_secs_f64(), phases());
    eprintln!("lifted {lifted}: checked {checked} pixel programs as real pipelines ({with_inputs} with vertex inputs; {components} output components) and {checked_vs} vertex programs by stream output (8 vertices each, {components_vs} output components); {approximate} components compared within a tolerance after a transcendental or an interpolation, {approx_exact} of them equal bit for bit; agree {}, disagree {disagree}; no colour output (nothing to compare) {void}", checked + checked_vs - disagree.min(checked + checked_vs));
    eprintln!("of them with filtered sampling, compared within 2^-7: {filtered_programs} programs, {filtered_components} components");
    eprintln!("lifted but not checked: {}", unchecked.len());
    for (w, n) in by_reason(&unchecked) {
        eprintln!("  {n}: {w}");
    }
    if std::env::var_os("REF_ALL").is_some() {
        for (k, w) in &unchecked {
            eprintln!("  {k}: {w}");
        }
    }
    let bad = without_known(bad, Some(&checked_keys));
    eprintln!("program check: {}", if bad.is_empty() && checked >= 910 && checked_vs >= 451 { "PASS" } else { "FAIL" });
    assert!(bad.is_empty(), "{bad:#?}");
    // A floor, so "unchecked" can never quietly swallow the programs that were checked before.
    floor("pixel programs", checked, 910, &unchecked);
    floor("vertex programs", checked_vs, 451, &unchecked);
}

/// REF_CARD=1: run on the card instead of WARP (only the orchestrator runs this).
fn card() -> bool {
    std::env::var_os("REF_CARD").is_some()
}

/// The shipped arguments on the card; on WARP the exact fused multiply-add (WARP does not fuse
/// FMad, the card does: the card run proves the shipped form).
fn check_args() -> &'static [&'static str] {
    if card() { shader::lift::DXC_ARGS } else { shader::lift::CHECK_ARGS }
}
