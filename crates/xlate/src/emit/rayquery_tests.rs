//! Native ray tracing on the card (`rayquery.rs`): a host TLAS over a few triangles built
//! here with D3D12, the images the host would write (`crate::nativert`) in the tests' title
//! memory, a hand-built registry, and a synthetic program that walks the image the way a
//! traversal loop does, one node test after another: R start, the T node, V_B, the
//! triangle, R next. The lane's committed hit must be the primitive its ray was aimed at, with
//! the console's sign and barycentric order (checked against `crate::bvh` on the same
//! triangle), and R next must commit and find nothing more.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::host::{Dispatch, Host, Root, Stride, View, err};
use super::lower::intersect::TEST_MEMORY;
use super::{HostShader, lower, validator};
use crate::bvh::{self, Ray};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::nativert as img;
use crate::{gfx10, io, ir, resource, structure};

const THREADS: u32 = 32;
/// The tests' title memory: the TLAS image here, the BLAS image 64 KiB on.
const TLAS_AT: u64 = 0x12_3456_0000;
const BLAS_AT: u64 = TLAS_AT + 0x1_0000;
/// View-heap slots: records, results, title memory, the TLAS.
const SLOT_TITLE: u32 = 2;
const SLOT_TLAS: u32 = 3;

/// Triangles of a host BLAS, by geometry, and its instances.
pub(super) struct Scene {
    /// Per geometry: (D3D12 geometry flags, triangle-list vertices).
    pub geometries: Vec<(u32, Vec<[f32; 3]>)>,
    /// Per instance: the 3x4 row-major transform and the D3D12 instance flags.
    pub instances: Vec<([f32; 12], u32)>,
    /// Per instance: its instance mask (none: 0xFF).
    pub masks: Vec<u8>,
}

impl Scene {
    fn mask(&self, i: usize) -> u32 {
        u32::from(self.masks.get(i).copied().unwrap_or(0xFF))
    }
}

fn translation(x: f32, y: f32, z: f32) -> [f32; 12] {
    [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z]
}

/// Builds the scene's BLAS and TLAS on `list` and returns the TLAS's GPU address.
pub(super) fn build_accel(
    dev: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    keep: &mut Vec<ID3D12Resource>,
    scene: &Scene,
) -> Result<u64, String> {
    let dev5: ID3D12Device5 = dev.cast().map_err(err)?;
    let list4: ID3D12GraphicsCommandList4 = list.cast().map_err(err)?;
    // SAFETY: D3D12 calls with descriptions that outlive them; `keep` holds the resources
    // until the caller's fence.
    unsafe {
        let make = |heap: D3D12_HEAP_TYPE, size: u64, flags, state| -> Result<ID3D12Resource, String> {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size.max(256),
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
            .map_err(err)?;
            r.ok_or_else(|| "no resource".to_string())
        };
        let upload = |bytes: &[u8]| -> Result<ID3D12Resource, String> {
            let b = make(
                D3D12_HEAP_TYPE_UPLOAD,
                bytes.len() as u64,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).map_err(err)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
            Ok(b)
        };
        let uav_barrier = |r: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    // SAFETY: a borrowed pointer; the barrier never releases it.
                    pResource: std::mem::transmute_copy(r),
                }),
            },
        };
        let build = |inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
                     keep: &mut Vec<ID3D12Resource>|
         -> Result<ID3D12Resource, String> {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            dev5.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info);
            let dest = make(
                D3D12_HEAP_TYPE_DEFAULT,
                info.ResultDataMaxSizeInBytes,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )?;
            let scratch = make(
                D3D12_HEAP_TYPE_DEFAULT,
                info.ScratchDataSizeInBytes,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )?;
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest.GetGPUVirtualAddress(),
                    Inputs: *inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.ResourceBarrier(&[uav_barrier(&dest)]);
            keep.push(scratch);
            Ok(dest)
        };
        let mut descs = Vec::new();
        for (flags, vertices) in &scene.geometries {
            let bytes: Vec<u8> = vertices.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
            let vb = upload(&bytes)?;
            descs.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(*flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: vertices.len() as u32,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb.GetGPUVirtualAddress(),
                            StrideInBytes: 12,
                        },
                    },
                },
            });
            keep.push(vb);
        }
        let blas = build(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
                NumDescs: descs.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: descs.as_ptr(),
                },
            },
            keep,
        )?;
        let instances: Vec<D3D12_RAYTRACING_INSTANCE_DESC> = scene
            .instances
            .iter()
            .enumerate()
            .map(|(i, (m, flags))| D3D12_RAYTRACING_INSTANCE_DESC {
                Transform: *m,
                _bitfield1: i as u32 | scene.mask(i) << 24,
                // The host clears TRIANGLE_FRONT_COUNTERCLOCKWISE (CONTRACT.md).
                _bitfield2: (flags & !2) << 24,
                AccelerationStructure: blas.GetGPUVirtualAddress(),
            })
            .collect();
        let bytes = std::slice::from_raw_parts(instances.as_ptr().cast::<u8>(), size_of_val(&instances[..]));
        let ib = upload(bytes)?;
        let tlas = build(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
                NumDescs: instances.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: ib.GetGPUVirtualAddress(),
                },
            },
            keep,
        )?;
        keep.push(ib);
        let va = tlas.GetGPUVirtualAddress();
        keep.push(blas);
        keep.push(tlas);
        Ok(va)
    }
}

/// Whether the device can trace inline rays (DXR 1.1).
fn inline_rays(host: &Host) -> bool {
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a feature query with a valid out pointer.
    unsafe {
        host.device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32)
            .is_ok()
            && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0
    }
}

// Machine words of the synthetic program.
fn v_mov(d: u32, src: u32) -> u32 {
    0x7E00_0200 | d << 17 | src
}
/// An inline integer constant 0-64 as a source.
fn int(n: u32) -> u32 {
    0x80 + n
}
fn vgpr(n: u32) -> u32 {
    0x100 + n
}
/// `image_bvh_intersect_ray v[data:data+3], [v1, v3..v12], s[rsrc:rsrc+3]`.
fn node_test(data: u32, rsrc: u32) -> [u32; 5] {
    [0xF198_9F07, 0x01 | data << 8 | (rsrc >> 2) << 16, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]
}
/// `s_mov_b32 s<d>, lit(value)`.
fn s_mov_lit(d: u32, value: u32) -> [u32; 2] {
    [0xBE80_03FF | d << 16, value]
}
/// `buffer_store_dwordx4 v[data:data+3], v34, s[12:15], 0 offen offset:<off>`.
fn store4(data: u32, off: u32) -> [u32; 2] {
    [0xE078_1000 | off, 0x8003_0022 | data << 8]
}

/// The program: each thread's ray (v3-v12, as `intersect_tests.rs` lays out a record) walks
/// the image: R start (v[13:16] -> v21, v22), the T node (-> v23), V_B (-> v24), the triangle
/// (v[25:28]), R next with the distance found as its extent (v[29:32]). Results at 48 bytes
/// a thread... laid out as three dwordx4 at 64 bytes a thread.
fn program() -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // offset:16 -> v[5:8]
        0xE038_1020,
        0x8002_0914, // offset:32 -> v[9:12]
        0x3444_0086, // v_lshlrev_b32 v34, 6, v0
    ];
    let tlas = (TLAS_AT >> 8) as u32;
    let blas = (BLAS_AT >> 8) as u32;
    w.extend(s_mov_lit(24, tlas));
    w.extend(s_mov_lit(25, bvh::BOX_SORT | (TLAS_AT >> 40) as u32));
    w.extend(s_mov_lit(26, 0xFFFF_FFFF));
    w.extend(s_mov_lit(27, 0x8900_03FF));
    w.extend(s_mov_lit(28, blas));
    w.extend(s_mov_lit(29, bvh::BOX_SORT | (BLAS_AT >> 40) as u32));
    w.extend(s_mov_lit(30, 0xFFFF_FFFF));
    w.extend(s_mov_lit(31, 0x8900_03FF));
    // R start.
    w.push(v_mov(1, int(img::START_POINTER)));
    w.extend(node_test(13, 24));
    w.push(v_mov(21, vgpr(13)));
    w.push(v_mov(22, vgpr(14)));
    // The T node it named.
    w.push(v_mov(1, vgpr(13)));
    w.extend(node_test(13, 24));
    w.push(v_mov(23, vgpr(13)));
    // V_B (as an instance record names it).
    w.push(v_mov(1, int(img::BLAS_POINTER)));
    w.extend(node_test(13, 28));
    w.push(v_mov(24, vgpr(13)));
    // The triangle node.
    w.push(v_mov(1, vgpr(13)));
    w.extend(node_test(25, 28));
    // t = numerator / denominator, the extent of R next.
    w.push(0x7E42_5400 | vgpr(26)); // v_rcp_f32 v33, v26
    w.push(0x1006_4319); // v_mul_f32 v3, v25, v33
    w.push(v_mov(1, int(img::NEXT_POINTER)));
    w.extend(node_test(29, 24));
    w.extend(store4(21, 0));
    w.extend(store4(25, 16));
    w.extend(store4(29, 32));
    w.push(0xBF81_0000); // s_endpgm
    w
}

fn native(words: &[u32]) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 40,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers `native` with native ray tracing on or off; validated when the validator is there.
fn lower_with(native: &NativeProgram, on: bool) -> HostShader {
    super::TEST_NATIVE_RT.set(Some(on));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        packing: None,
    })
    .expect("lowers");
    super::TEST_NATIVE_RT.set(None);
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        written_root_uavs: lowered.written_root_uavs,
        written_table_uavs: lowered.written_table_uavs,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// The scene: one BLAS of two geometries (three and two triangles, one wound the other way),
/// three instances of it.
fn scene() -> Scene {
    let tri = |cx: f32, z: f32, ccw: bool| {
        let (a, b, c) = ([cx - 1.0, -1.0, z], [cx, 1.0, z], [cx + 1.0, -1.0, z]);
        if ccw { vec![a, c, b] } else { vec![a, b, c] }
    };
    let g0: Vec<[f32; 3]> = (0..3).flat_map(|p| tri(3.0 * p as f32, 5.0 + p as f32, false)).collect();
    let g1: Vec<[f32; 3]> = (0..2)
        .flat_map(|p| tri(3.0 * (3 + p) as f32, 8.0 + p as f32, p == 1))
        .collect();
    Scene {
        geometries: vec![(1, g0), (0, g1)],
        instances: vec![
            (translation(0.0, 0.0, 0.0), 0),
            (translation(0.0, 10.0, 0.0), 0),
            // Front counter-clockwise on the title's side: the records keep it, the host's
            // instance does not.
            (translation(0.0, -10.0, 20.0), 2),
        ],
        masks: Vec::new(),
    }
}

/// Byte buffers of the tests' title memory: the TLAS image at `TLAS_AT`, the BLAS image at
/// `BLAS_AT`.
fn title_memory(scene: &Scene) -> (Vec<u32>, Vec<u32>) {
    let n = scene.instances.len() as u32;
    let mut tlas = vec![0u8; img::tlas_image_size(n) as usize];
    img::write_tlas_header(&mut tlas, n);
    for (i, (m, flags)) in scene.instances.iter().enumerate() {
        let mut desc = [0u8; 64];
        for (k, f) in m.iter().enumerate() {
            desc[4 * k..4 * k + 4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        desc[48..52].copy_from_slice(&(i as u32 | scene.mask(i) << 24).to_le_bytes());
        desc[52..56].copy_from_slice(&(flags << 24).to_le_bytes());
        desc[56..64].copy_from_slice(&BLAS_AT.to_le_bytes());
        let at = img::instance_offset(n, i as u32) as usize;
        tlas[at..at + 128].copy_from_slice(&img::instance_record(&desc, i as u32));
    }
    let geoms: Vec<(u32, u32)> = scene.geometries.iter().map(|(f, v)| ((v.len() / 3) as u32, *f)).collect();
    let prims: Vec<u32> = geoms.iter().map(|g| g.0).collect();
    let mut blas = vec![0u8; img::blas_image_size(&prims) as usize];
    img::write_blas_image(&mut blas, &geoms);
    let mut memory = vec![0u8; (BLAS_AT - TLAS_AT) as usize];
    memory[..tlas.len()].copy_from_slice(&tlas);
    memory.extend(&blas);
    let words = memory.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let blas_words = blas.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    (words, blas_words)
}

/// What a thread is aimed at: (instance, geometry, primitive), or nothing.
type Aim = Option<(usize, usize, usize)>;

/// The rays: one at each primitive of each instance (barycentrics u 0.5, v 0.25), and misses.
fn rays(scene: &Scene) -> (Vec<Aim>, Vec<Ray>) {
    let mut aims = Vec::new();
    let mut rays = Vec::new();
    for (i, (m, _)) in scene.instances.iter().enumerate() {
        for (g, (_, v)) in scene.geometries.iter().enumerate() {
            for p in 0..v.len() / 3 {
                let t = &v[3 * p..3 * p + 3];
                let at: [f32; 3] = std::array::from_fn(|a| 0.25 * t[0][a] + 0.5 * t[1][a] + 0.25 * t[2][a]);
                let world = [at[0] + m[3], at[1] + m[7], at[2] + m[11]];
                aims.push(Some((i, g, p)));
                rays.push(Ray::new([world[0], world[1], world[2] - 3.0], [0.0, 0.0, 1.0], 100.0));
            }
        }
    }
    while rays.len() < THREADS as usize {
        aims.push(None);
        rays.push(Ray::new([-50.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0));
    }
    (aims, rays)
}

fn word(w: &[u32], byte: u64) -> u32 {
    w[(byte / 4) as usize]
}

#[test]
fn the_synthetic_walk_decodes_as_written() {
    let names: Vec<&str> = gfx10::decode(&native(&program()).code)
        .expect("decodes")
        .iter()
        .map(|i| i.name().unwrap_or("?"))
        .collect();
    assert_eq!(names.iter().filter(|n| **n == "image_bvh_intersect_ray").count(), 5);
    for n in ["v_rcp_f32", "v_mul_f32", "buffer_store_dwordx4", "s_endpgm"] {
        assert!(names.contains(&n), "{n} in {names:?}");
    }
}

#[test]
fn the_rt_count_validates_and_binds_the_faults() {
    // VICTORY_NATIVE_RT_COUNT: valid DXIL (`lower_with` validates), other code, the faults bound.
    let n = native(&program());
    let plain = lower_with(&n, true);
    super::TEST_NATIVE_RT_COUNT.set(Some(true));
    let counted = lower_with(&n, true);
    super::TEST_NATIVE_RT_COUNT.set(None);
    assert_ne!(counted.dxil, plain.dxil);
    assert!(counted.root_uavs.contains(&super::SLOT_FAULTS));
}

#[test]
fn native_rt_off_leaves_the_translation_unchanged() {
    // The switch off is the translation as it was: the same bytes twice, and no ray query.
    let n = native(&program());
    let off = lower_with(&n, false);
    assert_eq!(off.dxil, lower_with(&n, false).dxil);
    assert!(!off.root_srvs.contains(&super::SLOT_RT_TABLE));
    let on = lower_with(&n, true);
    assert_ne!(on.dxil, off.dxil);
    assert!(on.root_srvs.contains(&super::SLOT_RT_TABLE));
}

#[test]
// (translator lane) on the real card: `--ignored` to run it (the module was not compiled before).
#[ignore]
fn a_walk_of_the_image_finds_the_primitive_each_ray_aims_at_on_the_card() {
    let scene = scene();
    let (memory, blas_words) = title_memory(&scene);
    let (aims, rays) = rays(&scene);
    let mut records = vec![0u32; (THREADS * 16) as usize];
    for (t, r) in rays.iter().enumerate() {
        let rec = &mut records[16 * t..16 * t + 13];
        rec[2] = r.extent.to_bits();
        for a in 0..3 {
            rec[3 + a] = r.origin[a].to_bits();
            rec[6 + a] = r.direction[a].to_bits();
            rec[9 + a] = r.inverse[a].to_bits();
        }
    }
    // The registry: one entry, the TLAS image at its title address.
    let mut table = vec![0u32; 4 + 16];
    table[0] = 1;
    table[4] = TLAS_AT as u32;
    table[5] = (TLAS_AT >> 32) as u32;
    table[6] = SLOT_TLAS;
    table[7] = scene.instances.len() as u32;
    table[8] = TLAS_AT as u32;
    table[9] = (TLAS_AT >> 32) as u32;

    TEST_MEMORY.set(Some((SLOT_TITLE, TLAS_AT)));
    let shader = lower_with(&native(&program()), true);
    TEST_MEMORY.set(None);
    assert!(shader.root_srvs.contains(&super::SLOT_RT_TABLE));

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    if !inline_rays(&host) {
        eprintln!("no DXR 1.1 on the device; skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
    // Root parameters: user data, then the root views by slot (the registry only).
    assert_eq!(shader.root_srvs, vec![super::SLOT_RT_TABLE]);
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0; 5])),
                    (1, Root::View { srv: true, data: table }),
                ],
                views: &[
                    View::Buffer { data: &records, stride: Stride::Raw },
                    View::RawUav(16 * THREADS),
                    View::Buffer { data: &memory, stride: Stride::Raw },
                    View::Accel(&scene),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    let out = &out[0];
    let n = scene.instances.len() as u32;
    let prefix = |g: usize| {
        let root = u64::from(img::BLAS_POINTER >> 3) * 64;
        word(&blas_words, root + u64::from(word(&blas_words, root + u64::from(img::BOX_PARAM_AT))) + 4 * g as u64)
    };
    let mut hits = 0;
    for (t, aim) in aims.iter().enumerate() {
        let got = &out[16 * t..16 * t + 12];
        let f = |k: usize| f32::from_bits(got[k]);
        let Some((i, g, p)) = *aim else {
            assert_eq!(got[0..2], [bvh::NONE; 2], "thread {t}: a miss starts nothing");
            continue;
        };
        let ctx = format!("thread {t} aimed at {aim:?}: {got:x?}");
        assert_eq!(got[0..2], [6 << 3 | 5, img::NEXT_POINTER], "R start: {ctx}");
        let inst = (img::instance_offset(n, i as u32) / 8) as u32 | 6;
        assert_eq!(got[2], inst, "T node: {ctx}");
        assert_eq!(got[3], img::triangle_pointer(prefix(g), p as u32), "V_B: {ctx}");
        // The console's test on the same triangle, in object space, as the reference.
        let v = &scene.geometries[g].1[3 * p..3 * p + 3];
        let node = bvh::tests::triangles(v, 9);
        let m = scene.instances[i].0;
        let ray = &rays[t];
        let object = Ray::new([ray.origin[0] - m[3], ray.origin[1] - m[7], ray.origin[2] - m[11]], ray.direction, 100.0);
        let want = bvh::intersect(&node, 0, &object, true).map(f32::from_bits);
        let distance = f(4) / f(5);
        assert!((distance - 3.0).abs() < 1e-4, "t: {ctx}");
        assert!((distance - want[0] / want[1]).abs() < 1e-4, "t against the console: {ctx}");
        assert_eq!(f(5).signum(), want[1].signum(), "winding against the console: {ctx}");
        assert!((f(6) / f(5) - want[2] / want[1]).abs() < 1e-4, "I against the console: {ctx}");
        assert!((f(7) / f(5) - want[3] / want[1]).abs() < 1e-4, "J against the console: {ctx}");
        assert!((f(6) / f(5) - 0.5).abs() < 1e-4 && (f(7) / f(5) - 0.25).abs() < 1e-4, "u, v: {ctx}");
        // Kind 1 of a pair: the guest reads the primitive word at +56.
        assert_eq!(word(&blas_words, u64::from(got[3] >> 3) * 64 + 52 + 4 * u64::from(got[3] & 1)), p as u32);
        assert_eq!(got[8..10], [bvh::NONE; 2], "R next after the commit: {ctx}");
        hits += 1;
    }
    assert_eq!(hits, 15);
}

// (translator lane) VICTORY_RT_COMMIT (`scratch\port\L4-shaders.md` E3b): the same walk
// with the trace at the walk's entry (`victory_rt_trace`, as `crate::rtverify::trace_stubs`
// writes it) and the query in commit mode: opaque geometry (geometry 0) is committed by the
// hardware and shown once through the candidate path, non-opaque geometry (geometry 1) comes as
// a candidate; either way the program sees the primitive its ray was aimed at, and R next ends.

/// A `victory_rt_trace` (0xF2): result `data` (one dword), NSA operands `addr`, `rsrc`.
fn trace_pseudo(data: u32, addr: &[u32], rsrc: u32) -> Vec<u32> {
    let (op, extra) = (0xF2u32, addr.len() - 1);
    let nsa = extra.div_ceil(4) as u32;
    let mut w = vec![0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) | nsa << 1 | 1 << 8 | 1 << 15, addr[0] | data << 8 | (rsrc >> 2) << 16];
    for chunk in addr[1..].chunks(4) {
        w.push(chunk.iter().enumerate().map(|(k, &a)| a << (8 * k)).sum());
    }
    w
}

/// [`program`] with the walk's trace before R start: [node, node, descriptor 0-1, origin
/// (v4-v6), direction (v7-v9), tmin 0 (v40), extent (v3), mask 0xFF << 24 (v41)].
fn program_commit() -> Vec<u32> {
    let w = program();
    let at = w.iter().position(|&x| x == v_mov(1, int(img::START_POINTER))).expect("R start");
    let mut out = w[..at + 1].to_vec();
    out.push(v_mov(40, int(0)));
    out.push(v_mov(41, 0xFF));
    out.push(0xFF00_0000);
    out.push(v_mov(42, 24));
    out.push(v_mov(43, 25));
    out.extend(trace_pseudo(44, &[1, 1, 42, 43, 4, 5, 6, 7, 8, 9, 40, 3, 41], 24));
    out.extend(&w[at + 1..]);
    out
}

#[test]
fn committed_walks_find_the_primitive_each_ray_aims_at_on_warp() {
    let scene = scene();
    let (memory, blas_words) = title_memory(&scene);
    let (aims, rays) = rays(&scene);
    let mut records = vec![0u32; (THREADS * 16) as usize];
    for (t, r) in rays.iter().enumerate() {
        let rec = &mut records[16 * t..16 * t + 13];
        rec[2] = r.extent.to_bits();
        for a in 0..3 {
            rec[3 + a] = r.origin[a].to_bits();
            rec[6 + a] = r.direction[a].to_bits();
            rec[9 + a] = r.inverse[a].to_bits();
        }
    }
    // The registry: one entry, the TLAS image at its title address.
    let mut table = vec![0u32; 4 + 16];
    table[0] = 1;
    table[4] = TLAS_AT as u32;
    table[5] = (TLAS_AT >> 32) as u32;
    table[6] = SLOT_TLAS;
    table[7] = scene.instances.len() as u32;
    table[8] = TLAS_AT as u32;
    table[9] = (TLAS_AT >> 32) as u32;

    TEST_MEMORY.set(Some((SLOT_TITLE, TLAS_AT)));
    super::set_commit_here(true);
    let shader = lower_with(&native(&program_commit()), true);
    super::set_commit_here(false);
    TEST_MEMORY.set(None);
    assert!(shader.root_srvs.contains(&super::SLOT_RT_TABLE));

    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    if !inline_rays(&host) {
        eprintln!("no DXR 1.1 on the device; skipped");
        return;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
    // Root parameters: user data, then the root views by slot (the registry only).
    assert_eq!(shader.root_srvs, vec![super::SLOT_RT_TABLE]);
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0; 5])),
                    (1, Root::View { srv: true, data: table }),
                ],
                views: &[
                    View::Buffer { data: &records, stride: Stride::Raw },
                    View::RawUav(16 * THREADS),
                    View::Buffer { data: &memory, stride: Stride::Raw },
                    View::Accel(&scene),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    let out = &out[0];
    let n = scene.instances.len() as u32;
    let prefix = |g: usize| {
        let root = u64::from(img::BLAS_POINTER >> 3) * 64;
        word(&blas_words, root + u64::from(word(&blas_words, root + u64::from(img::BOX_PARAM_AT))) + 4 * g as u64)
    };
    let mut hits = 0;
    for (t, aim) in aims.iter().enumerate() {
        let got = &out[16 * t..16 * t + 12];
        let f = |k: usize| f32::from_bits(got[k]);
        let Some((i, g, p)) = *aim else {
            assert_eq!(got[0..2], [bvh::NONE; 2], "thread {t}: a miss starts nothing");
            continue;
        };
        let ctx = format!("thread {t} aimed at {aim:?}: {got:x?}");
        assert_eq!(got[0..2], [6 << 3 | 5, img::NEXT_POINTER], "R start: {ctx}");
        let inst = (img::instance_offset(n, i as u32) / 8) as u32 | 6;
        assert_eq!(got[2], inst, "T node: {ctx}");
        assert_eq!(got[3], img::triangle_pointer(prefix(g), p as u32), "V_B: {ctx}");
        // The console's test on the same triangle, in object space, as the reference.
        let v = &scene.geometries[g].1[3 * p..3 * p + 3];
        let node = bvh::tests::triangles(v, 9);
        let m = scene.instances[i].0;
        let ray = &rays[t];
        let object = Ray::new([ray.origin[0] - m[3], ray.origin[1] - m[7], ray.origin[2] - m[11]], ray.direction, 100.0);
        let want = bvh::intersect(&node, 0, &object, true).map(f32::from_bits);
        let distance = f(4) / f(5);
        assert!((distance - 3.0).abs() < 1e-4, "t: {ctx}");
        assert!((distance - want[0] / want[1]).abs() < 1e-4, "t against the console: {ctx}");
        assert_eq!(f(5).signum(), want[1].signum(), "winding against the console: {ctx}");
        assert!((f(6) / f(5) - want[2] / want[1]).abs() < 1e-4, "I against the console: {ctx}");
        assert!((f(7) / f(5) - want[3] / want[1]).abs() < 1e-4, "J against the console: {ctx}");
        assert!((f(6) / f(5) - 0.5).abs() < 1e-4 && (f(7) / f(5) - 0.25).abs() < 1e-4, "u, v: {ctx}");
        // Kind 1 of a pair: the guest reads the primitive word at +56.
        assert_eq!(word(&blas_words, u64::from(got[3] >> 3) * 64 + 52 + 4 * u64::from(got[3] & 1)), p as u32);
        assert_eq!(got[8..10], [bvh::NONE; 2], "R next after the commit: {ctx}");
        hits += 1;
    }
    assert_eq!(hits, 15);
}

/// The walk's output on the card (16 dwords a thread), the trace's instance mask `mask`
/// (`VICTORY_RT_MASK`; none: the switch off, 0xFF), or none without a DXR 1.1 device.
fn walk(scene: &Scene, mask: Option<u8>) -> Option<Vec<u32>> {
    let (memory, _) = title_memory(scene);
    let (_, rays) = rays(scene);
    let mut records = vec![0u32; (THREADS * 16) as usize];
    for (t, r) in rays.iter().enumerate() {
        let rec = &mut records[16 * t..16 * t + 13];
        rec[2] = r.extent.to_bits();
        for a in 0..3 {
            rec[3 + a] = r.origin[a].to_bits();
            rec[6 + a] = r.direction[a].to_bits();
            rec[9 + a] = r.inverse[a].to_bits();
        }
    }
    let mut table = vec![0u32; 4 + 16];
    table[0] = 1;
    table[4] = TLAS_AT as u32;
    table[5] = (TLAS_AT >> 32) as u32;
    table[6] = SLOT_TLAS;
    table[7] = scene.instances.len() as u32;
    table[8] = TLAS_AT as u32;
    table[9] = (TLAS_AT >> 32) as u32;
    TEST_MEMORY.set(Some((SLOT_TITLE, TLAS_AT)));
    super::TEST_RT_MASK.set(Some(mask.is_some()));
    super::TEST_RT_MASK_ALL.set(mask);
    let shader = lower_with(&native(&program()), true);
    super::TEST_RT_MASK_ALL.set(None);
    super::TEST_RT_MASK.set(None);
    TEST_MEMORY.set(None);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).ok()?;
    if !inline_rays(&host) {
        return None;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::View { srv: true, data: table })],
                views: &[
                    View::Buffer { data: &records, stride: Stride::Raw },
                    View::RawUav(16 * THREADS),
                    View::Buffer { data: &memory, stride: Stride::Raw },
                    View::Accel(scene),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    Some(out[0].clone())
}

/// `VICTORY_RT_MASK`: the trace's instance mask is the one the title's code tests the
/// record's +48 dword against. Off, the masks only off, the translation is the old one. With
/// instance masks 0xFF, 0x01 and 0x58 and the title's mask 0x58, the second instance's
/// candidates (the title would leave its record at once: `0x01 & 0x58 == 0`) are no longer
/// candidates; every other ray's walk is the same, word for word, as with 0xFF (and so finds
/// the primitive it is aimed at, as the walk test checks against `crate::bvh`). Candidates
/// started: 15 with 0xFF, 10 with 0x58.
#[test]
// (translator lane) on the real card: `--ignored` to run it (the module was not compiled before).
#[ignore]
fn the_title_s_instance_mask_leaves_out_the_instances_it_would_not_enter_on_the_card() {
    let n = native(&program());
    super::TEST_RT_MASK.set(Some(false));
    let off = lower_with(&n, true);
    super::TEST_RT_MASK.set(None);
    assert_eq!(off.dxil, lower_with(&n, true).dxil, "off is off");
    let mut scene = scene();
    scene.masks = vec![0xFF, 0x01, 0x58];
    const TITLE: u8 = 0x58;
    let (aims, _) = rays(&scene);
    let (memory, _) = title_memory(&scene);
    let (Some(all), Some(masked)) = (walk(&scene, None), walk(&scene, Some(TITLE))) else {
        eprintln!("no DXR 1.1 hardware device; skipped");
        return;
    };
    let started = |out: &[u32]| (0..THREADS as usize).filter(|&t| out[16 * t] != bvh::NONE).count();
    assert_eq!(started(&all), 15);
    assert_eq!(started(&masked), 10);
    let n = scene.instances.len() as u32;
    for (t, aim) in aims.iter().enumerate() {
        let (a, m) = (&all[16 * t..16 * t + 12], &masked[16 * t..16 * t + 12]);
        match *aim {
            Some((1, _, _)) => {
                // With 0xFF the candidate comes, and its record says what the title does.
                let record = u64::from(img::instance_offset(n, 1));
                assert_eq!(a[2], (record / 8) as u32 | 6, "thread {t}: the T node names its record");
                let at48 = word(&memory, record + 48);
                assert_eq!(at48 & u32::from(TITLE) << 24, 0, "the title leaves this instance: {at48:#x}");
                assert_eq!(m[0..2], [bvh::NONE; 2], "thread {t}: with the mask, no candidate");
            }
            _ => assert_eq!(a, m, "thread {t} aimed at {aim:?}: the same walk"),
        }
    }
}

// (lane F) The whole walk as one query (`victory_rt_query`, as `crate::rtverify::query_stubs`
// writes it): opaque triangles commit as the hardware's; a non-opaque one facing the ray is not
// committed and its distance is the far value; one facing away is committed.

/// A `victory_rt_query` (0xF3): three result dwords at `data`, NSA operands `addr`.
fn query_pseudo(data: u32, addr: &[u32]) -> Vec<u32> {
    let (op, extra) = (0xF3u32, addr.len() - 1);
    let nsa = extra.div_ceil(4) as u32;
    let mut w = vec![0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) | nsa << 1 | 0xF << 8 | 1 << 15, addr[0] | data << 8];
    for chunk in addr[1..].chunks(4) {
        w.push(chunk.iter().enumerate().map(|(k, &a)| a << (8 * k)).sum());
    }
    w
}

/// Records as [`program`] loads them; then [the structure's address (v43-v44), origin (v4-v6),
/// direction (v7-v9), tmin 0 (v40), extent (v3), mask 0xFF << 24 (v41), far in 10000 (v42),
/// kind in 0 (v40)] and the four results stored at the thread's record.
fn program_query() -> Vec<u32> {
    let mut w = program()[..13].to_vec();
    w.extend(s_mov_lit(24, TLAS_AT as u32));
    w.extend(s_mov_lit(25, (TLAS_AT >> 32) as u32));
    w.push(v_mov(40, int(0)));
    w.push(v_mov(41, 0xFF));
    w.push(0xFF00_0000);
    w.push(v_mov(42, 0xFF));
    w.push(10000f32.to_bits());
    w.push(v_mov(43, 24));
    w.push(v_mov(44, 25));
    w.extend(query_pseudo(45, &[43, 44, 4, 5, 6, 7, 8, 9, 40, 3, 41, 42, 40]));
    w.extend(store4(45, 0));
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// Per thread (t, hit, far, kind) for `scene`, rays as [`rays`] aims them.
fn query_walk(scene: &Scene) -> Option<Vec<[u32; 4]>> {
    let (_, rays) = rays(scene);
    let mut records = vec![0u32; (THREADS * 16) as usize];
    for (t, r) in rays.iter().enumerate() {
        let rec = &mut records[16 * t..16 * t + 13];
        rec[2] = r.extent.to_bits();
        for a in 0..3 {
            rec[3 + a] = r.origin[a].to_bits();
            rec[6 + a] = r.direction[a].to_bits();
        }
    }
    let mut table = vec![0u32; 4 + 16];
    table[0] = 1;
    table[4] = TLAS_AT as u32;
    table[5] = (TLAS_AT >> 32) as u32;
    table[6] = SLOT_TLAS;
    super::set_query_here(true);
    let shader = lower_with(&native(&program_query()), false);
    super::set_query_here(false);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).ok()?;
    if !inline_rays(&host) {
        return None;
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
    let memory = vec![0u32; 64];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::View { srv: true, data: table })],
                views: &[View::Buffer { data: &records, stride: Stride::Raw }, View::RawUav(16 * THREADS), View::Buffer { data: &memory, stride: Stride::Raw }, View::Accel(scene)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch");
    Some((0..THREADS as usize).map(|t| [out[0][16 * t], out[0][16 * t + 1], out[0][16 * t + 2], out[0][16 * t + 3]]).collect())
}

#[test]
fn a_walk_query_keeps_facing_non_opaque_hits_as_far_on_warp() {
    // One instance of one BLAS: an opaque triangle at z 5 (the wall), and, in the second and
    // third scenes, a non-opaque one at z 3.5 in front of it, wound one way, then the other.
    let tri = |z: f32, ccw: bool| {
        let (a, b, c) = ([-1.0, -1.0, z], [0.0, 1.0, z], [1.0, -1.0, z]);
        if ccw { vec![a, c, b] } else { vec![a, b, c] }
    };
    let scene = |near: Option<bool>| Scene {
        geometries: std::iter::once((1, tri(5.0, false))).chain(near.map(|ccw| (0, tri(3.5, ccw)))).collect(),
        instances: vec![(translation(0.0, 0.0, 0.0), 0)],
        masks: Vec::new(),
    };
    let wall = scene(None);
    let (aims, rays) = rays(&wall);
    let Some(alone) = query_walk(&wall) else {
        eprintln!("no WARP device with DXR 1.1; skipped");
        return;
    };
    let f = f32::from_bits;
    // The wall alone: hit at 3 past each aimed ray's origin (z -3 .. 5 is 8), far unchanged;
    // wound clockwise as the ray sees it, D3D's front: kind 0xFE (0, the kind in, on a miss).
    for (t, aim) in aims.iter().enumerate() {
        let r = alone[t];
        match aim {
            Some(_) => assert!(r[1] == 1 && (f(r[0]) - (5.0 - rays[t].origin[2])).abs() < 1e-4 && f(r[2]) == 10000.0 && r[3] == 0xFE, "thread {t} alone: {r:x?}"),
            None => assert!(r[1] == 0 && f(r[0]) == 100.0 && f(r[2]) == 10000.0 && r[3] == 0, "thread {t} misses: {r:x?}"),
        }
    }
    let both: Vec<Vec<[u32; 4]>> = [false, true].iter().map(|&ccw| query_walk(&scene(Some(ccw))).unwrap()).collect();
    let mut kept = [0usize; 2];
    let mut n = 0;
    for (t, aim) in aims.iter().enumerate() {
        if aim.is_none() {
            continue;
        }
        n += 1;
        let (wall_t, near_t) = (5.0 - rays[t].origin[2], 3.5 - rays[t].origin[2]);
        for (w, r) in both.iter().enumerate() {
            let r = r[t];
            assert_eq!(r[1], 1, "thread {t} winding {w}: a hit");
            if (f(r[0]) - wall_t).abs() < 1e-4 && (f(r[2]) - near_t).abs() < 1e-4 {
                kept[w] += 1; // the near triangle faced the ray: far, the wall committed
                assert_eq!(r[3], 0xFE, "thread {t} winding {w}: the wall's kind");
            } else {
                assert!((f(r[0]) - near_t).abs() < 1e-4 && f(r[2]) == 10000.0 && r[3] == 0xFF, "thread {t} winding {w}: {r:x?}");
            }
        }
    }
    assert!(n >= 1, "rays on the triangles: {n}");
    assert!((kept[0] == n && kept[1] == 0) || (kept[0] == 0 && kept[1] == n), "one winding faces the ray on every ray, the other on none: {kept:?} of {n}");
    eprintln!("walk query ok on {n} rays: facing kept as far {kept:?}, facing away committed");
}

/// (lane F) The kit's own walk, compiled by the console compiler from a probe of ours
/// (`XLATE_KIT_PROBE=<container>`: `XboxRayQuery` over the ShortStack or HT traversal header, a
/// Proceed loop that commits a non-opaque candidate when `Alpha[geometry + contribution] & 1`,
/// then stores (status, t, primitive, instance) a thread for the ray from (x, 0, -3) along +z).
/// With `VICTORY_NATIVE_RT` on, the title's walk runs as compiled over the images in title
/// memory (read through the directory) and its marker nodes are answered from a ray query over
/// the host's structure. Kit output stays out of the tree: the path comes from the environment.
#[test]
fn the_kits_own_walk_over_images_finds_the_closest_accepted_triangle_on_the_card() {
    use super::{MEMORY_FAULTS, MEMORY_PAGES, USER_MEMORY_BASE, USER_VIEW_ADDRESS};
    let Some(path) = std::env::var_os("XLATE_KIT_PROBE") else { return };
    let bytes = std::fs::read(&path).expect("the probe");
    let scene = scene();
    let (memory, _) = title_memory(&scene);
    super::TEST_NATIVE_RT.set(Some(true));
    let h = super::translate(&bytes).expect("translates");
    super::TEST_NATIVE_RT.set(None);
    let mut shader = h;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil).expect("DXIL validation");
    }
    let mut srvs = shader.root_srvs.clone();
    srvs.sort_unstable();
    assert_eq!(srvs, vec![super::SLOT_RT_TABLE, super::SLOT_MEMORY]);
    assert_eq!(shader.root_uavs, vec![super::SLOT_FAULTS]);
    // Heap: t0 (read only as its address), t1 Alpha, u0 Out, the TLAS, then the memory copies.
    const ACCEL: u32 = 3;
    const COPIES: u32 = 4;
    for alpha in [[1u32, 0], [1, 1]] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            constants[u.index as usize] = match (u.root, u.slot, u.dword) {
                (RootType::Table, _, _) => 0,
                (RootType::Other(USER_VIEW_ADDRESS), 0, 0) => TLAS_AT as u32,
                (RootType::Other(a), 0, 0) if a == USER_VIEW_ADDRESS + 1 => (TLAS_AT >> 32) as u32,
                (RootType::Other(USER_MEMORY_BASE), _, 0) => COPIES,
                (RootType::Other(USER_MEMORY_BASE), _, 1) => 1,
                _ => 0,
            };
        }
        let mut directory = vec![0u32; 2 * MEMORY_PAGES as usize];
        let p0 = (TLAS_AT >> 16) as usize;
        for k in 0..memory.len().div_ceil(0x4000) {
            directory[2 * (p0 + k)] = 1;
            directory[2 * (p0 + k) + 1] = 0x1_0000 * k as u32;
        }
        let mut table = vec![0u32; 4 + 16];
        table[0] = 1;
        table[4] = TLAS_AT as u32;
        table[5] = (TLAS_AT >> 32) as u32;
        table[6] = ACCEL;
        table[7] = scene.instances.len() as u32;
        table[8] = TLAS_AT as u32;
        table[9] = (TLAS_AT >> 32) as u32;
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        // The kit's walks are 32 lanes wide: WARP's waves are 4, so this needs the card
        // (`VICTORY_CARD=1`, outside a card run).
        let Ok(host) = Host::new(false) else {
            eprintln!("no card allowed (VICTORY_CARD=1); skipped");
            return;
        };
        if !inline_rays(&host) {
            eprintln!("no DXR 1.1 on the device; skipped");
            return;
        }
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(constants)),
                        (1, Root::View { srv: true, data: table }),
                        (2, Root::Uav(2 * MEMORY_FAULTS + 4096)),
                        (3, Root::View { srv: true, data: directory }),
                    ],
                    views: &[
                        View::Buffer { data: &[0; 4], stride: Stride::Raw },
                        View::Buffer { data: &alpha, stride: Stride::Raw },
                        View::RawUav(4 * THREADS),
                        View::Accel(&scene),
                        View::RawUav(4),
                        View::RawUavData(&memory),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        // Results: the view UAVs in order (Out first), then the root UAV.
        let got = &out[0];
        // The reference: instance 0 (the only one at y 0); triangle p of geometry g centred at
        // x = 3 (its index across both), z 5 + that index; geometry 0 opaque, geometry 1
        // committed only where Alpha says.
        for x in 0..THREADS {
            let r = &got[4 * x as usize..4 * x as usize + 4];
            let want = match x {
                0 | 3 | 6 => Some((x / 3, 5.0 + (x / 3) as f32 + 3.0, x / 3)),
                9 | 12 if alpha[1] & 1 != 0 => Some((x / 3, 5.0 + (x / 3) as f32 + 3.0, x / 3 - 3)),
                _ => None,
            };
            match want {
                Some((_, t, p)) => {
                    assert_eq!(r[0], 1, "lane {x} alpha {alpha:?}: a triangle hit, {r:x?}");
                    assert!((f32::from_bits(r[1]) - t).abs() < 1e-4, "lane {x} alpha {alpha:?}: t {r:x?}");
                    assert_eq!([r[2], r[3]], [p, 0], "lane {x} alpha {alpha:?}: primitive and instance");
                }
                None => assert_eq!(r[0], 0, "lane {x} alpha {alpha:?}: a miss, {r:x?}"),
            }
        }
        eprintln!("kit walk over images ok with alpha {alpha:?}");
    }
}

/// (lane F) The plain form (`crate::rtplain`) of a kit probe (`XLATE_PLAIN_PROBE=<container>`:
/// a walk with an inline any-hit lambda, as the game's are): every walk rewritten, and the
/// translation validates. No device.
#[test]
fn the_plain_form_of_a_kit_walk_translates_and_validates() {
    let Some(path) = std::env::var_os("XLATE_PLAIN_PROBE") else { return };
    let bytes = std::fs::read(&path).expect("the probe");
    let c = crate::Container::parse(&bytes).unwrap();
    let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)).unwrap();
    let native = crate::native_programs(dxil.data).unwrap().into_iter().find(|p| matches!(p.stage, crate::HwStage::Cs)).unwrap();
    let sites = crate::rtsites::find(&native.code, native.wave64).unwrap();
    let r = crate::rtplain::rewrite(&native.code, native.wave64, native.vgprs, &sites, &|_| Some(None)).unwrap();
    assert!(r.skipped.is_empty(), "every walk in plain form: {:?}", r.skipped);
    assert_eq!(r.sites, sites.len());
    if std::env::var_os("XLATE_PLAIN_DUMP").is_some() {
        let text: String = crate::gfx10::decode(&r.code).unwrap().iter().map(|i| format!("{:8x}  {}
", i.offset, i.text(native.wave64))).collect();
        std::fs::write(format!("{}.plain.txt", path.to_string_lossy()), text).unwrap();
    }
    super::TEST_NATIVE_RT.set(Some(true));
    super::TEST_RT_PLAIN.set(Some(true));
    super::RQ_ALLOC_FLAGS.set(None);
    let h = super::translate(&bytes);
    super::TEST_RT_PLAIN.set(None);
    super::TEST_NATIVE_RT.set(None);
    let mut h = h.expect("translates");
    assert_eq!(super::RQ_ALLOC_FLAGS.get(), Some(0), "the plain form's query: no forced flags (opaque geometry commits in hardware)");
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).expect("the validator");
    v.validate(&mut h.dxil).expect("DXIL validation");
    eprintln!("plain form: {} walks, {} bytes of DXIL", r.sites, h.dxil.len());
}

/// (lane F) The cost probe's scene: a 16 x 16 grid of instances of one BLAS. Geometry 0 is
/// opaque, a 32 x 32 grid of quads at z 10 (2,048 triangles); geometry 1 is alpha-tested (no
/// flags), four layers of 16 x 16 quads at z 2, 4, 6, 8 (2,048 triangles).
fn bench_scene(one: bool) -> Scene {
    let quads = |n: usize, z: f32| -> Vec<[f32; 3]> {
        let s = 1.0 / n as f32;
        (0..n * n)
            .flat_map(|k| {
                let (x, y) = ((k % n) as f32 * s, (k / n) as f32 * s);
                [[x, y, z], [x, y + s, z], [x + s, y, z], [x + s, y, z], [x, y + s, z], [x + s, y + s, z]]
            })
            .collect()
    };
    let leaves: Vec<[f32; 3]> = [2.0, 4.0, 6.0, 8.0].iter().flat_map(|&z| quads(16, z)).collect();
    Scene {
        geometries: vec![(1, quads(32, 10.0)), (0, leaves)],
        // `one`: a single instance scaled over the same 16 x 16 (the wave-shared instance walk of
        // the HT form then never splits a wave between instances).
        instances: if one {
            vec![([16.0, 0.0, 0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0)]
        } else {
            (0..256).map(|i| (translation((i % 16) as f32, (i / 16) as f32, 0.0), 0)).collect()
        },
        masks: Vec::new(),
    }
}

/// (lane F) Card cost of the image form against the plain form, on the cost probe's scene and
/// rays (`XLATE_BENCH_DIR=<folder>` holding `kit_ss.bin`, `kit_ht.bin` (the kit's walks, compiled
/// by the console compiler) and `plain.cso` (the same source with a plain `RayQuery`, by the
/// SDK's dxc): one ray a pixel of 1280 x 720, the alpha test in the Proceed loop). Prints the
/// mean milliseconds of each over 20 dispatches, the candidates a ray, and whether the forms
/// agree ray by ray. Card only (`VICTORY_CARD=1`).
///
/// (lane F) Then the same with `_m` probes (`kit_ss_ahs_m.bin`, `plain_m.cso`: the trace's
/// instance mask 0x40, the instances' masks 0x40 and 0x80 in turn, so half are left out) and `_f`
/// ones (`kit_ss_ahs_f.bin`, `plain_f.cso`: first hit, so only hit or miss is compared).
#[test]
fn the_image_form_against_a_plain_ray_query_on_the_card() {
    use super::host::{TIMED_MS, TIME_REPEATS};
    use super::{MEMORY_FAULTS, MEMORY_PAGES, USER_MEMORY_BASE, USER_VIEW_ADDRESS};
    let Some(dir) = std::env::var_os("XLATE_BENCH_DIR").map(std::path::PathBuf::from) else { return };
    let (w, h) = (1280u32, 720u32);
    type Row = (&'static str, &'static str, Option<bool>);
    let variants: [(&str, &str, bool, Vec<Row>, bool); 3] = [
        ("", "plain", false, vec![("kit_ss", "kit_ss", None), ("kit_ht", "kit_ht", None), ("kit_ss_ahs", "kit_ss_ahs", None), ("kit_ss_ahs plain", "kit_ss_ahs", Some(true))], false),
        (", mask 0x40", "plain_m", true, vec![("kit_ss_ahs_m", "kit_ss_ahs_m", None), ("kit_ss_ahs_m plain", "kit_ss_ahs_m", Some(true))], false),
        (", first hit", "plain_f", false, vec![("kit_ss_ahs_f", "kit_ss_ahs_f", None), ("kit_ss_ahs_f plain", "kit_ss_ahs_f", Some(false))], true),
    ];
    for (variant, cso_name, masked, rows, hit_only) in variants {
    for one in [false, true] {
    eprintln!("scene: {}{variant}", if one { "one instance" } else { "16 x 16 instances" });
    let mut scene = bench_scene(one);
    if masked {
        scene.masks = (0..scene.instances.len()).map(|i| if i % 2 == 0 { 0x40 } else { 0x80 }).collect();
    }
    let (memory, _) = title_memory(&scene);
    let alpha: Vec<u32> = (0..128u32).map(|k| (k * 7 / 3) & 1).collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no card allowed (VICTORY_CARD=1); skipped");
        return;
    };
    assert!(inline_rays(&host), "DXR 1.1");
    TIME_REPEATS.set(20);
    let mut results: Vec<(&str, f64, Vec<u32>)> = Vec::new();
    // The plain form: its own root signature (in the DXIL); table t0-t1, u0.
    let Ok(cso) = std::fs::read(dir.join(format!("{cso_name}.cso"))) else {
        eprintln!("no {cso_name}.cso; skipped");
        continue;
    };
    let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &cso) }.expect("its root signature");
    let pso = host.compute_pipeline_with(&root, &cso).expect("plain pipeline");
    let out = host
        .dispatch(&root, &pso, &Dispatch {
            roots: vec![(0, Root::Table { sampler: false, index: 0 })],
            views: &[View::Accel(&scene), View::Buffer { data: &alpha, stride: Stride::Raw }, View::RawUav(4 * w * h)],
            samplers: &[],
            groups: [w / 32, h, 1],
        })
        .expect("plain dispatch");
    results.push(("plain RayQuery", TIMED_MS.get(), out[0].clone()));
    // (lane F) `kit_ss_ahs`: the game's form, the alpha test as the kit's inline any-hit lambda
    // fused into the walk, over images and in plain form (`crate::rtplain`).
    for &(name, file, plain) in &rows {
        let Ok(bytes) = std::fs::read(dir.join(format!("{file}.bin"))) else {
            eprintln!("{name}: no {file}.bin; skipped");
            continue;
        };
        super::TEST_NATIVE_RT.set(Some(true));
        super::TEST_RT_PLAIN.set(plain);
        let mut shader = super::translate(&bytes).expect("translates");
        super::TEST_RT_PLAIN.set(None);
        super::TEST_NATIVE_RT.set(None);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader.dxil).expect("DXIL validation");
        }
        const ACCEL: u32 = 3;
        const COPIES: u32 = 4;
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            constants[u.index as usize] = match (u.root, u.slot, u.dword) {
                (RootType::Other(USER_VIEW_ADDRESS), 0, 0) => TLAS_AT as u32,
                (RootType::Other(a), 0, 0) if a == USER_VIEW_ADDRESS + 1 => (TLAS_AT >> 32) as u32,
                (RootType::Other(USER_MEMORY_BASE), _, 0) => COPIES,
                (RootType::Other(USER_MEMORY_BASE), _, 1) => 1,
                _ => 0,
            };
        }
        let mut directory = vec![0u32; 2 * MEMORY_PAGES as usize];
        let p0 = (TLAS_AT >> 16) as usize;
        for k in 0..memory.len().div_ceil(0x4000) {
            directory[2 * (p0 + k)] = 1;
            directory[2 * (p0 + k) + 1] = 0x1_0000 * k as u32;
        }
        let mut table = vec![0u32; 4 + 16];
        table[0] = 1;
        table[4] = TLAS_AT as u32;
        table[5] = (TLAS_AT >> 32) as u32;
        table[6] = ACCEL;
        table[7] = scene.instances.len() as u32;
        table[8] = TLAS_AT as u32;
        table[9] = (TLAS_AT >> 32) as u32;
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        let out = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![
                    (0, Root::Constants(constants)),
                    (1, Root::View { srv: true, data: table }),
                    (2, Root::Uav(2 * MEMORY_FAULTS + 4096)),
                    (3, Root::View { srv: true, data: directory }),
                ],
                views: &[
                    View::Buffer { data: &[0; 4], stride: Stride::Raw },
                    View::Buffer { data: &alpha, stride: Stride::Raw },
                    View::RawUav(4 * w * h),
                    View::Accel(&scene),
                    View::RawUav(4),
                    View::RawUavData(&memory),
                ],
                samplers: &[],
                groups: [w / 32, h, 1],
            })
            .expect("image dispatch");
        results.push((name, TIMED_MS.get(), out[0].clone()));
    }
    TIME_REPEATS.set(0);
    let plain = results[0].2.clone();
    let rays = (w * h) as usize;
    for (name, ms, out) in &results {
        let hits = (0..rays).filter(|&r| out[4 * r] != 0).count();
        let cands: u64 = (0..rays).map(|r| u64::from(out[4 * r + 3] & 0xffff)).sum();
        // First hit: any accepted hit will do, so hit or miss alone.
        let same = |r: usize| out[4 * r] == plain[4 * r] && (hit_only || (f32::from_bits(out[4 * r + 1]) - f32::from_bits(plain[4 * r + 1])).abs() < 1e-4 && out[4 * r + 2] == plain[4 * r + 2]);
        let agree = (0..rays).filter(|&r| same(r)).count();
        eprintln!("{name:16} {ms:8.3} ms for {rays} rays; hits {hits}; candidates a ray {:.2}; agrees with plain on {agree} of {rays}", cands as f64 / rays as f64);
        // Where the disagreements fall: by lane (x % 32), by wave in the two-instance period
        // (x / 32 % 5: instances are 80 pixels wide), by row in an instance (y % 45, in 5s); and
        // of those, how many have no hit at all.
        let bad: Vec<usize> = (0..rays).filter(|&r| !same(r)).collect();
        if !bad.is_empty() {
            let mut lane = [0u32; 32];
            let mut wave = [0u32; 5];
            let mut row = [0u32; 9];
            for &r in &bad {
                let (x, y) = (r % w as usize, r / w as usize);
                lane[x % 32] += 1;
                wave[x / 32 % 5] += 1;
                row[y % 45 / 5] += 1;
            }
            let none = bad.iter().filter(|&&r| out[4 * r] == 0).count();
            let first = bad[0];
            eprintln!("  {} disagree ({none} with no hit); by lane {lane:?}; by wave {wave:?}; by row {row:?}", bad.len());
            eprintln!("  first at x {} y {}: got {:x?} plain {:x?}", first % w as usize, first / w as usize, &out[4 * first..4 * first + 4], &plain[4 * first..4 * first + 4]);
        }
    }
    }
    }
}
