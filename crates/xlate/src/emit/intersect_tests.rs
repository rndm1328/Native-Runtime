//! The ray-tracing node test end to end: a synthetic compute program that
//! runs `image_bvh64_intersect_ray` (or the 32-bit form) once per thread,
//! lowered to DXIL, validated by `dxil.dll` when present, run on the host
//! GPU and WARP, and compared dword for dword with the CPU reference
//! ([`crate::bvh`]).
//!
//! The nodes are in a raw buffer. Two ways to name it are run: the
//! buffer's descriptor from the program's table (a resource of the host,
//! [`crate::resource::BvhNodes::Resource`]), and the title's way, a
//! descriptor of numbers over title memory with the structure's address in
//! the node pointer or in the descriptor. These tests have no host that
//! keeps copies of title memory and their directory, so for the second
//! they put a stand-in under the node reader
//! (`lower::intersect::TEST_MEMORY`); without it the same program reads
//! through the directory, which is only checked to lower and validate.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower::intersect::{TEST_HOLE, TEST_MEMORY};
use super::{HostShader, lower, validator};
use crate::bvh::{self, Ray, tests as nodes};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::resource::BvhNodes;
use crate::{ShaderError, io, ir, resource, structure};

/// Threads of one group, each with its own record.
const THREADS: u32 = 32;
/// Bytes of a thread's record: the node pointer (two dwords), the ray's
/// extent, origin, direction and inverse direction, and whether the
/// thread runs the instruction.
const RECORD: u32 = 64;
/// Where the nodes start in the buffer.
const NODES: u32 = THREADS * RECORD;
/// What the result registers hold before the instruction.
const BEFORE: [u32; 4] = [1, 2, 3, 4];

/// How the program names the nodes' memory.
#[derive(Clone, Copy, PartialEq)]
enum Descriptor {
    /// The buffer's descriptor from the table.
    Table,
    /// Numbers, as the title builds it: dwords 0 and 1 (the base address
    /// in 256-byte units and the box sorting bit); the size and the rest of
    /// the flags as the title sets them.
    Numbers(u32, u32),
}

/// The descriptor the title builds for the 64-bit form: the whole address
/// space, sorted boxes, barycentrics returned.
const WHOLE: Descriptor = Descriptor::Numbers(0, bvh::BOX_SORT);

/// The program: per thread, the record's twelve operand dwords in v1-v12,
/// the instruction's result in v13-v16 (under a lane mask of the threads
/// whose record says so), stored to the UAV at 16 bytes a thread.
fn program(wide: bool, descriptor: Descriptor) -> Vec<u32> {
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
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        // v_mov_b32 v13+k, 1+k
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k));
    }
    let rsrc = match descriptor {
        Descriptor::Table => 8,
        Descriptor::Numbers(word0, word1) => {
            // s_mov_b32 s24, word0
            w.extend([0xBE98_03FF, word0]);
            if word1 == bvh::BOX_SORT {
                // As the title makes it.
                w.push(0xBE99_0B81); // s_brev_b32 s25, 1
            } else {
                w.extend([0xBE99_03FF, word1]); // s_mov_b32 s25, word1
            }
            w.extend([
                0xBE9A_03C1, // s_mov_b32 s26, -1
                0xBE9B_03FF,
                0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            ]);
            24
        }
    };
    w.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    let first = 0x0000_0D01 | (rsrc >> 2) << 16;
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF198_9F07, first, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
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
        vgprs: 22,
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

/// Lowers the program; the DXIL is validated when the validator is there.
fn build(
    wide: bool,
    descriptor: Descriptor,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    build_compute_shader(&native(&program(wide, descriptor)))
}

/// `native`, a compute program, translated (the tests' own way: no container).
pub(super) fn build_compute_shader(
    native: &NativeProgram,
) -> Result<(HostShader, resource::Resources), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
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
    })?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        written_root_uavs: lowered.written_root_uavs,
        written_table_uavs: lowered.written_table_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok((shader, res))
}

/// One thread's test: a node (by its index in the node list), the kind its
/// pointer carries, and the ray; `None` leaves the thread masked out.
type Case = Option<(usize, u32, Ray)>;

/// The scene: node dwords (a 32-bit box node takes 32, the others 16) and
/// where each node starts, in dwords from the first node.
struct Scene {
    words: Vec<u32>,
    starts: Vec<usize>,
}

impl Scene {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            starts: Vec::new(),
        }
    }

    /// Adds a node of `dwords` (16 or 32) and returns its index.
    fn add(&mut self, node: [u32; 28], dwords: usize) -> usize {
        self.starts.push(self.words.len());
        let mut padded = [0u32; 32];
        padded[..28].copy_from_slice(&node);
        // Bytes the instruction must not read as part of the node: what
        // follows a 64-byte node, and a box node's last 16 bytes.
        for w in padded.iter_mut().skip(if dwords == 16 { 16 } else { 28 }) {
            *w = 0x7fc0_dead;
        }
        self.words.extend(&padded[..dwords]);
        self.starts.len() - 1
    }

    /// The pointer of node `n` with `kind`, counted from the first node.
    fn pointer(&self, n: usize, kind: u32) -> u32 {
        (4 * self.starts[n] as u32) >> 3 | kind
    }

    /// What the instruction reads of node `n`.
    fn node(&self, n: usize) -> [u32; 28] {
        std::array::from_fn(|k| self.words.get(self.starts[n] + k).copied().unwrap_or(0))
    }
}

/// A small generator of repeatable numbers.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// A float in -1..1 in steps of 1/4096 (exactly representable).
    fn unit(&mut self) -> f32 {
        (self.next() % 8193) as f32 / 4096.0 - 1.0
    }

    fn vector(&mut self, scale: f32) -> [f32; 3] {
        [
            self.unit() * scale,
            self.unit() * scale,
            self.unit() * scale,
        ]
    }
}

/// The scene and batches of cases over it.
fn scene() -> (Scene, Vec<Vec<Case>>) {
    let mut s = Scene::new();
    let mut g = Numbers(0x5eed);
    const UNIT: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let moved =
        |b: [f32; 6], by: [f32; 3]| -> [f32; 6] { std::array::from_fn(|k| b[k] + by[k % 3]) };
    let off = [f32::NAN; 6];
    let mut box_nodes = Vec::new();
    // The boxes of the reference's own tests, in both widths.
    let lined = [
        moved(UNIT, [30.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 0.0, 0.0]),
        moved(UNIT, [10.0, 5.0, 0.0]),
        moved(UNIT, [20.0, 0.0, 0.0]),
    ];
    let ids = [0x105, 0x20c, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids, lined), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids, lined), 16), 4));
    // Boxes around the origin, one switched off, one child missing.
    let around = [
        UNIT,
        moved(UNIT, [0.5, 0.5, 0.5]),
        off,
        [-4.0, -0.25, -0.25, 4.0, 0.25, 0.25],
    ];
    let ids2 = [8, bvh::NONE, 24, 0x1fff_fffc];
    box_nodes.push((s.add(nodes::box32(ids2, around), 32), 5));
    box_nodes.push((s.add(nodes::box16(ids2, around), 16), 4));
    // A child that is not there with inverted infinite bounds (the title's
    // builder leaves such slots): every ray "enters" it at minus infinity.
    let mut empty = lined;
    empty[1] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let ids3 = [0x105, bvh::NONE, 0x304, 0x400];
    box_nodes.push((s.add(nodes::box32(ids3, empty), 32), 5));
    // Random boxes.
    for n in 0..6 {
        let boxes: [[f32; 6]; 4] = std::array::from_fn(|_| {
            let (c, h) = (g.vector(8.0), g.vector(2.0).map(f32::abs));
            std::array::from_fn(|k| c[k % 3] + if k < 3 { -h[k] } else { h[k - 3] })
        });
        let ids: [u32; 4] = std::array::from_fn(|k| 0x1000 * (n + 1) + 8 * k as u32 + 5);
        if n % 2 == 0 {
            box_nodes.push((s.add(nodes::box32(ids, boxes), 32), 5));
        } else {
            box_nodes.push((s.add(nodes::box16(ids, boxes), 16), 4));
        }
    }
    // Triangles: one of the reference's tests, a pair as the title's
    // builder stores it, all four triangles of a full node with turned
    // ids, random ones.
    let mut triangle_nodes = Vec::new();
    let front = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];
    triangle_nodes.push((s.add(nodes::triangles(&front, 9), 16), 0));
    let pair = s.add(
        nodes::triangles(
            &[front[0], front[1], front[2], [2.0, 2.0, 5.0]],
            9 | 0x80 | 6 << 8,
        ),
        16,
    );
    triangle_nodes.extend([(pair, 0), (pair, 1)]);
    let five = [
        [-3.0, -1.0, 6.0],
        [-1.0, 2.0, 6.5],
        [1.0, -1.0, 6.0],
        [3.0, 2.0, 6.5],
        [5.0, -1.0, 7.0],
    ];
    // I and J per triangle: (1, 2), (2, 0), (0, 1), (1, 2).
    let full = s.add(nodes::triangles(&five, 9 | 2 << 8 | 4 << 16 | 9 << 24), 16);
    triangle_nodes.extend((0..4).map(|k| (full, k)));
    for _ in 0..5 {
        let c = g.vector(6.0);
        let v: [[f32; 3]; 3] = std::array::from_fn(|_| {
            let d = g.vector(3.0);
            [c[0] + d[0], c[1] + d[1], c[2] + d[2]]
        });
        triangle_nodes.push((s.add(nodes::triangles(&v, 9), 16), 0));
    }
    let mut cases: Vec<Case> = Vec::new();
    // Rays of the reference's tests against the lined-up boxes.
    for &(n, kind) in &box_nodes[..2] {
        for (origin, direction, extent) in [
            ([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.5),
            ([0.0; 3], [1.0, 0.0, 0.0], 19.0),
            ([0.0; 3], [-1.0, 0.0, 0.0], 1000.0),
            ([40.0, 0.0, 0.0], [-2.0, 0.0, 0.0], 1000.0),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            ([0.0, 0.5, 0.25], [1.0, -0.0, 0.0], 1000.0),
            ([0.0; 3], [0.0; 3], 1000.0),
        ] {
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Random rays at every box node, half of them aimed at a box.
    for &(n, kind) in &box_nodes {
        let words = s.node(n);
        let boxes = if kind == 5 {
            bvh::boxes32(&words)
        } else {
            bvh::boxes16(&words)
        };
        for k in 0..12 {
            let origin = g.vector(12.0);
            let direction = if k % 2 == 0 {
                let b = boxes[(k / 2) % 4];
                if b[0].is_nan() {
                    g.vector(1.0)
                } else {
                    std::array::from_fn(|a| (b[a] + b[3 + a]) / 2.0 - origin[a] + g.unit() / 2.0)
                }
            } else {
                g.vector(1.0)
            };
            let extent = if k % 3 == 0 { 6.0 } else { 100.0 };
            cases.push(Some((n, kind, Ray::new(origin, direction, extent))));
        }
    }
    // Rays at every triangle: aimed inside, at an edge, at a vertex, past
    // it, from both sides, along each axis.
    for &(n, kind) in &triangle_nodes {
        let p = bvh::triangle_vertices(&s.node(n), kind);
        let at = |w: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a])
        };
        for (k, w) in [
            [0.5, 0.25, 0.25],
            [0.125, 0.75, 0.125],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [1.0, 0.0, 0.0],
            [0.75, 0.75, -0.5],
            [-0.25, 0.5, 0.75],
            [0.25, 0.25, 0.5],
        ]
        .into_iter()
        .enumerate()
        {
            let target = at(w);
            let origin = if k % 2 == 0 { [0.0; 3] } else { g.vector(16.0) };
            let mut direction: [f32; 3] = std::array::from_fn(|a| target[a] - origin[a]);
            if k == 7 {
                // The triangle lies behind.
                direction = direction.map(|d| -d);
            }
            cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
        }
        for axis in 0..3 {
            for sign in [1.0f32, -1.0] {
                let target = at([0.25, 0.5, 0.25]);
                let mut origin = target;
                origin[axis] -= 8.0 * sign;
                let mut direction = [0.0; 3];
                direction[axis] = sign;
                cases.push(Some((n, kind, Ray::new(origin, direction, 100.0))));
            }
        }
    }
    // Kinds the instruction does not read, and threads masked out.
    let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
    cases.extend([
        Some((triangle_nodes[0].0, 6, ray)),
        Some((triangle_nodes[0].0, 7, ray)),
        None,
        Some((
            box_nodes[0].0,
            5,
            Ray::new([0.0; 3], [1.0, 0.0, 0.0], 1000.0),
        )),
        None,
    ]);
    let batches = cases
        .chunks(THREADS as usize)
        .map(<[Case]>::to_vec)
        .collect();
    (s, batches)
}

/// The buffer for one batch: the threads' records, then the nodes. Node
/// pointers count from `base` before the first node, in bytes.
fn buffer(scene: &Scene, batch: &[Case], base: u64) -> Vec<u32> {
    let mut data = vec![0u32; (NODES / 4) as usize];
    for (t, case) in batch.iter().enumerate() {
        let Some((n, kind, ray)) = case else { continue };
        let r = &mut data[t * (RECORD / 4) as usize..][..13];
        let pointer = (base >> 3) + u64::from(scene.pointer(*n, *kind));
        (r[0], r[1]) = (pointer as u32, (pointer >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
        r[12] = 1;
    }
    data.extend(&scene.words);
    data
}

fn expected(scene: &Scene, case: &Case, sort: bool) -> [u32; 4] {
    match case {
        Some((n, kind, ray)) => bvh::intersect(&scene.node(*n), *kind, ray, sort),
        None => BEFORE,
    }
}

/// Sets the tests' title memory for this thread until dropped.
struct Memory;

impl Memory {
    fn at(base: u64) -> Self {
        // Heap slot 0: the buffer of records and nodes.
        TEST_MEMORY.set(Some((0, base)));
        Self
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        TEST_MEMORY.set(None);
    }
}

/// Runs every batch on the hardware adapter and WARP and compares with
/// the reference. `pointers` is what node pointers count from, in bytes
/// before the first node.
fn run(wide: bool, descriptor: Descriptor, pointers: u64, sort: bool) {
    let (shader, res) = build(wide, descriptor).expect("the program lowers");
    assert_eq!(res.bvh.len(), 1);
    let (scene, batches) = scene();
    // The reference must see a bit of everything, or the comparison
    // proves little.
    let all: Vec<&Case> = batches.iter().flatten().collect();
    let results: Vec<[u32; 4]> = all.iter().map(|c| expected(&scene, c, sort)).collect();
    let boxes = |hits: usize| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 4 | 5, _)))
                    && r.iter().filter(|&&x| x != bvh::NONE).count() == hits
            })
            .count()
    };
    let triangles = |hit: bool| {
        all.iter()
            .zip(&results)
            .filter(|(c, r)| {
                matches!(c, Some((_, 0..=3, _))) && (r[0] != f32::INFINITY.to_bits()) == hit
            })
            .count()
    };
    assert!(
        boxes(0) > 5 && boxes(1) > 5 && boxes(2) > 5 && boxes(3) > 0,
        "box cases"
    );
    assert!(
        triangles(true) > 30 && triangles(false) > 30,
        "triangle cases"
    );
    // Sorting must matter to some case, or the unsorted run proves nothing.
    assert!(
        all.iter()
            .any(|c| expected(&scene, c, true) != expected(&scene, c, false)),
        "no case tells sorted from unsorted"
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (b, batch) in batches.iter().enumerate() {
            let data = buffer(&scene, batch, pointers);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5]))],
                        views: &[
                            View::Buffer {
                                data: &data,
                                stride: Stride::Raw,
                            },
                            View::RawUav(4 * THREADS),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                let case = batch.get(t).copied().flatten();
                let want = match batch.get(t) {
                    Some(c) => expected(&scene, c, sort),
                    // A thread past the batch: its record is zeros, so it
                    // is masked out.
                    None => BEFORE,
                };
                let got = &out[0][4 * t..4 * t + 4];
                assert_eq!(
                    got,
                    want,
                    "{label}, batch {b} thread {t}: {case:x?}\n got {:x?} = {:?}\nwant {:x?} = {:?}",
                    got,
                    got.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(),
                    want,
                    want.map(f32::from_bits),
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

#[test]
fn the_64_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    // Pointers count from the buffer's start.
    run(true, Descriptor::Table, u64::from(NODES), true);
    assert_eq!(
        build(true, Descriptor::Table).unwrap().1.bvh[0].1,
        BvhNodes::Resource
    );
}

#[test]
fn the_32_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card() {
    run(false, Descriptor::Table, u64::from(NODES), true);
}

/// Where the tests' title memory puts the buffer: past 4 GiB, on 256 bytes.
const BASE: u64 = 0x12_3456_7800;

/// The node test over title memory where 128-byte box nodes meet 64 KiB page ends
/// (`VICTORY_BVH_PAGE_REUSE`, `intersect.rs` `bvh_second_half`): the buffer sits so that the
/// first node, a 32-bit box node, ends its page with its first half and starts the next with
/// its second (the second half's own look), and the next nodes lie inside that page (the second
/// half through the first half's copy). Then the same with that next page missing: the first
/// node's last two children and every later node read zeros, and a box child in a missing page
/// is not hit. Each thread's result against [`bvh::intersect`] of the words the instruction
/// reads. WARP only (never the card). Run with each of `VICTORY_BVH_PAGE_REUSE=0` (the
/// second half's own look, which then finds the first half's page in the thread's cache) and
/// `VICTORY_BVH_PAGE_CACHE=0` too.
#[test]
fn the_node_test_across_page_ends_and_a_missing_page_matches_the_reference_on_warp() {
    // Records, then the nodes from a page's last 64 bytes on.
    let base = 0x12_3456_0000u64 + 0x1_0000 - 64 - u64::from(NODES);
    let first = base + u64::from(NODES);
    assert_eq!(first % 0x1_0000, 0x1_0000 - 64);
    let (scene, batches) = scene();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let page = |a: u64| a >> 16;
    for hole in [None, Some(page(first) + 1)] {
        // (the memory's place and the hole are part of the translation)
        let _memory = Memory::at(base);
        TEST_HOLE.set(hole);
        let (shader, _) = build(true, WHOLE).expect("the program lowers");
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
        // What the instruction reads of node `n` with that page missing.
        let words = |n: usize, kind: u32| {
            let at = first + 4 * scene.starts[n] as u64;
            let mut w = scene.node(n);
            let gone = |a: u64| hole == Some(page(a));
            if gone(at) {
                w = [0; 28];
                if matches!(kind, 4 | 5) {
                    w[..4].fill(bvh::NONE);
                }
            } else if kind == 5 && gone(at + 64) {
                w[16..].fill(0);
                w[2..4].fill(bvh::NONE);
            }
            w
        };
        let (mut far, mut near, mut missing) = (0, 0, 0);
        for (b, batch) in batches.iter().enumerate() {
            let data = buffer(&scene, batch, first);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(vec![0; 5]))],
                        views: &[
                            View::Buffer { data: &data, stride: Stride::Raw },
                            View::RawUav(4 * THREADS),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                let case = batch.get(t).copied().flatten();
                let want = match case {
                    Some((n, kind, ray)) => {
                        let at = first + 4 * scene.starts[n] as u64;
                        if kind == 5 {
                            if page(at) == page(at + 64) { near += 1 } else { far += 1 }
                        }
                        if hole.is_some_and(|h| h == page(at) || kind == 5 && h == page(at + 64)) {
                            missing += 1;
                        }
                        bvh::intersect(&words(n, kind), kind, &ray, true)
                    }
                    None => BEFORE,
                };
                let got = &out[0][4 * t..4 * t + 4];
                assert_eq!(got, want, "hole {hole:x?}, batch {b} thread {t}: {case:x?}");
            }
        }
        // (both ways of the second half, and the missing page, actually tested)
        assert!(far > 0 && near > 0, "far {far} near {near}");
        assert!(hole.is_none() || missing > 0);
        TEST_HOLE.set(None);
    }
}

/// `VICTORY_BVH_CENSUS=1`: each node test adds 1 to the census dword of what it found
/// ([`super::CENSUS_WHAT`]): the scene of the test above, with its missing page, against the
/// reference's results. The test returns are unchanged. WARP only (never the card).
#[test]
fn the_census_counts_each_node_test_by_what_it_found_on_warp() {
    use super::{CENSUS_DWORDS, SLOT_BVH_CENSUS};
    let base = 0x12_3456_0000u64 + 0x1_0000 - 64 - u64::from(NODES);
    let first = base + u64::from(NODES);
    let page = |a: u64| a >> 16;
    let hole = page(first) + 1;
    let (scene, batches) = scene();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let mut seen = [0u32; 6];
    for hole in [None, Some(hole)] {
    let _memory = Memory::at(base);
    TEST_HOLE.set(hole);
    let was = super::shader::TEST_BVH_CENSUS.replace(true);
    let made = build(true, WHOLE);
    super::shader::TEST_BVH_CENSUS.set(was);
    TEST_HOLE.set(None);
    let shader = made.expect("the program lowers").0;
    assert!(shader.root_uavs.contains(&SLOT_BVH_CENSUS), "{:?}", shader.root_uavs);
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
    for batch in &batches {
        let data = buffer(&scene, batch, first);
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(vec![0; 5])), (1, Root::Uav(CENSUS_DWORDS))],
                    views: &[
                        View::Buffer { data: &data, stride: Stride::Raw },
                        View::RawUav(4 * THREADS),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
        let mut want = [0u32; CENSUS_DWORDS as usize];
        for (t, case) in batch.iter().enumerate() {
            let Some((n, kind, _)) = *case else { continue };
            let at = first + 4 * scene.starts[n] as u64;
            let got = &out[0][4 * t..4 * t + 4];
            let what = if Some(page(at)) == hole {
                4
            } else if matches!(kind, 4 | 5) {
                usize::from(got.iter().all(|&w| w == bvh::NONE))
            } else if kind < 4 {
                if got[0] == f32::INFINITY.to_bits() { 3 } else { 2 }
            } else {
                5
            };
            want[what] += 1;
        }
        assert_eq!(&out[1][..], &want[..], "census of a batch");
        for k in 0..6 {
            seen[k] += want[k];
        }
    }
    }
    // (each kind of finding actually counted)
    assert!(seen[..5].iter().all(|&n| n > 0), "{seen:?}");
}

/// `VICTORY_RAY_LOG=1`: in the group the header names, while it holds records, each node test
/// writes the thread, its byte offset, its 12 operand dwords and its 4 results; the count says
/// how many there were; another group, or a header that holds none, logs nothing; what the
/// tests return is the same as without the log. WARP only (never the card).
#[test]
fn the_ray_log_holds_each_node_test_of_its_group_on_warp() {
    use super::{RAY_LOG_HEADER, RAY_LOG_RECORD, SLOT_RAY_LOG};
    let base = 0x12_3456_0000u64;
    let first = base + u64::from(NODES);
    let (scene, batches) = scene();
    let words = program(true, WHOLE);
    let site = 4 * words.iter().position(|&w| w == 0xF19C_9F07).expect("the test's place") as u32;
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let _memory = Memory::at(base);
    let plain = build(true, WHOLE).expect("the program lowers").0;
    assert!(!plain.root_uavs.contains(&SLOT_RAY_LOG), "{:?}", plain.root_uavs);
    let was = super::shader::TEST_RAY_LOG.replace(true);
    let made = build(true, WHOLE);
    super::shader::TEST_RAY_LOG.set(was);
    let logged = made.expect("the program lowers").0;
    assert!(logged.root_uavs.contains(&SLOT_RAY_LOG), "{:?}", logged.root_uavs);
    let pipe = |s: &HostShader| host.compute_pipeline(s).unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
    let (plain_root, plain_pso) = pipe(&plain);
    let (root, pso) = pipe(&logged);
    let mut tested = 0;
    for batch in &batches {
        let data = buffer(&scene, batch, first);
        let views = [View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(4 * THREADS)];
        let run = |root, pso, roots| {
            host.dispatch(root, pso, &Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] })
                .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"))
        };
        let want = run(&plain_root, &plain_pso, vec![(0, Root::Constants(vec![0; 5]))]);
        let active: Vec<usize> = (0..batch.len()).filter(|&t| batch[t].is_some()).collect();
        // (held, group x): all held in group 0; five held; none held; another group.
        for (held, x) in [(THREADS, 0), (5, 0), (0, 0), (THREADS, 1)] {
            let mut log = vec![0u32; (RAY_LOG_HEADER + held * RAY_LOG_RECORD) as usize];
            log[..4].copy_from_slice(&[held, x, 0, 0]);
            let out = run(&root, &pso, vec![(0, Root::Constants(vec![0; 5])), (1, Root::UavData(log))]);
            assert_eq!(out[0], want[0], "the tests' results with the log");
            let log = &out[1];
            let made = if x == 0 && held > 0 { active.len() as u32 } else { 0 };
            assert_eq!(log[4], made, "records made (held {held}, group {x})");
            let mut threads = Vec::new();
            for r in 0..made.min(held) as usize {
                let rec = &log[(RAY_LOG_HEADER + r as u32 * RAY_LOG_RECORD) as usize..][..RAY_LOG_RECORD as usize];
                let t = rec[0] as usize;
                assert!(batch.get(t).is_some_and(Option::is_some), "a record of thread {t}, which does not test");
                assert_eq!(rec[1], site, "the test's place");
                assert_eq!(&rec[2..14], &data[16 * t..16 * t + 12], "thread {t}'s operands");
                assert_eq!(&rec[14..18], &want[0][4 * t..4 * t + 4], "thread {t}'s results");
                assert_eq!(&rec[18..], &[0, 0]);
                threads.push(t);
            }
            threads.sort_unstable();
            threads.dedup();
            assert_eq!(threads.len(), made.min(held) as usize, "a record a thread");
            if held == THREADS && x == 0 {
                assert_eq!(threads, active);
                tested += active.len();
            }
        }
    }
    assert!(tested > 0);
}

#[test]
fn the_64_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's way: one descriptor for all of memory, the structure's
    // address folded into a 64-bit pointer.
    let _memory = Memory::at(BASE);
    run(true, WHOLE, BASE + u64::from(NODES), true);
}

#[test]
fn the_32_bit_node_test_over_title_memory_matches_the_reference_on_the_card() {
    // The title's other way: the structure's address in the descriptor
    // (in 256-byte units, 40 bits), a 32-bit pointer from there. Here with
    // an address past 2^40 bytes, and without box sorting.
    let base = 0x312_3456_7800u64;
    let structure = base + u64::from(NODES);
    let _memory = Memory::at(base);
    let descriptor = Descriptor::Numbers((structure >> 8) as u32, (structure >> 40) as u32);
    run(false, descriptor, 0, false);
    // And sorted.
    let descriptor = Descriptor::Numbers(
        (structure >> 8) as u32,
        (structure >> 40) as u32 | bvh::BOX_SORT,
    );
    run(false, descriptor, 0, true);
}

#[test]
fn a_descriptor_of_numbers_is_title_memory_read_through_the_directory() {
    for wide in [true, false] {
        let native = native(&program(wide, WHOLE));
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
        // The flags the title sets: sorted boxes, barycentrics, a
        // ray-tracing structure. No resource is taken for it: the buffer
        // loads' and the store's descriptors are all there is.
        assert_eq!(res.bvh.len(), 1);
        assert_eq!(
            res.bvh[0].1,
            BvhNodes::Memory {
                word1: 0x8000_0000,
                word3: 0x8900_03ff
            }
        );
        assert_eq!(res.descriptors.len(), 5);
        // Without the tests' stand-in the nodes are read as the title's
        // programs will read them: through the host's directory of title
        // memory. The program lowers and validates, and asks the host for
        // the directory and for the list of pages it found no copy of.
        let (shader, _) = build(wide, WHOLE).expect("lowers through the directory");
        assert!(shader.root_srvs.contains(&super::SLOT_MEMORY));
        assert!(shader.root_uavs.contains(&super::SLOT_FAULTS));
    }
}

#[test]
fn a_structure_that_returns_triangle_ids_is_refused_by_name() {
    // Triangle return mode 0 (bit 24 of dword 3 clear): the last two
    // result dwords would be a triangle id and a hit status.
    let mut words = program(true, WHOLE);
    let flags = words.iter().position(|&w| w == 0x8900_03FF).unwrap();
    words[flags] = 0x8800_03FF;
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let io = io::raise(&p, &native).expect("io::raise");
    let r = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        packing: None,
    });
    match r {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert_eq!(what, "a ray-tracing structure that returns triangle ids");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

/// A buffer view picked from the table at an index the program computes,
/// whose dwords 0 and 1 the program reads as numbers (the tracer takes its
/// structure's address so, by an index from a constant buffer): they are
/// the view's title address from the host's table by view heap slot, after
/// the strides in the same root view.
#[test]
fn a_picked_views_address_comes_from_the_hosts_table() {
    use super::{SLOT_STRIDES, SLOT_STRIDES_BYTES, VIEW_ADDRESSES};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0208, // v_mov_b32 v1, s8
        0x7E04_0209, // v_mov_b32 v2, s9
        0x342A_0083, // v_lshlrev_b32 v21, 3, v0
        0xE074_1000,
        0x8003_0115, // buffer_store_dwordx2 v[1:2], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let (shader, _) = build_compute_shader(&native(&words)).expect("the program lowers");
    assert!(shader.root_srvs.contains(&SLOT_STRIDES), "{:?}", shader.root_srvs);
    assert!(
        !shader.user_data.iter().any(|u| u.root == RootType::Other(super::USER_VIEW_ADDRESS)),
        "no host word for a fixed place"
    );
    let mut table = vec![0u32; SLOT_STRIDES_BYTES as usize / 4];
    let at = VIEW_ADDRESSES as usize / 4;
    // Slot 2, the one picked; slot 0 as a decoy.
    table[at..at + 2].copy_from_slice(&[0xdead_0000, 0xdd]);
    table[at + 4..at + 6].copy_from_slice(&[0x1234_5600, 0x42]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let decoy = [7u32; 4];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    // s0: the picked view's place in the table (slot 2).
                    roots: vec![
                        (0, Root::Constants(vec![2, 0, 0, 0, 0])),
                        (1, Root::View { srv: true, data: table.clone() }),
                    ],
                    views: &[
                        View::Buffer { data: &decoy, stride: Stride::Raw },
                        View::RawUav(8 * THREADS),
                        View::Buffer { data: &decoy, stride: Stride::Raw },
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        for t in 0..THREADS as usize {
            assert_eq!(out[0][2 * t..2 * t + 2], [0x1234_5600, 0x42], "{label} thread {t}");
        }
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device available");
}

/// `VICTORY_SLOT_REMAP` (bb-translator, the picture lane's layout): a buffer view picked from
/// the table at an index the program computes (`s0`) is read at the host slot the remap
/// table after the view addresses gives for that index. Indices inside the heap, just below
/// NVIDIA's 1,000,000 views and past it each reach the slot the table maps them to; with the
/// remap off the same program reads the slot of its own index. WARP only (never the card).
#[test]
fn a_picked_view_is_read_at_the_slot_the_remap_table_gives() {
    use super::{SLOT_REMAP, SLOT_REMAP_BYTES, SLOT_STRIDES};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6     (the picked view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_0000,
        0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
        0xBF8C_0000, // s_waitcnt (all)
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let lower_with = |remap: bool| {
        let was = super::shader::TEST_SLOT_REMAP.replace(remap);
        let made = build_compute_shader(&native(&words));
        super::shader::TEST_SLOT_REMAP.set(was);
        made.expect("the program lowers").0
    };
    let remapped = lower_with(true);
    let plain = lower_with(false);
    assert!(remapped.root_srvs.contains(&SLOT_STRIDES), "{:?}", remapped.root_srvs);
    assert_ne!(remapped.dxil, plain.dxil, "the remap changes the translation");
    // index -> host slot: inside the heap, just below 1,000,000 views, past it
    let cases = [(2u32, 0u32), (999_999, 2), (1_000_001, 0)];
    let mut table = vec![0u32; SLOT_REMAP_BYTES as usize / 4];
    // (the UAV's index, 1, may be remapped too: to itself)
    table[(SLOT_REMAP / 4 + 1) as usize] = 1;
    for (index, slot) in cases {
        table[(SLOT_REMAP / 4 + index) as usize] = slot;
    }
    let (a, b) = ([0xA0A0_0000u32; 4], [0xB0B0_0000u32; 4]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let run = |shader: &HostShader, index: u32| {
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 0) {
                constants[u.index as usize] = index;
            }
        }
        let mut roots = vec![(0, Root::Constants(constants))];
        if shader.root_srvs.contains(&SLOT_STRIDES) {
            roots.push((1, Root::View { srv: true, data: table.clone() }));
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots,
                    views: &[
                        View::Buffer { data: &a, stride: Stride::Raw },
                        View::RawUav(THREADS),
                        View::Buffer { data: &b, stride: Stride::Raw },
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        out[0][0]
    };
    for (index, slot) in cases {
        let want = if slot == 0 { a[0] } else { b[0] };
        assert_eq!(run(&remapped, index), want, "index {index} mapped to slot {slot}");
    }
    assert_eq!(run(&plain, 2), b[0], "without the remap, index 2 is slot 2");
}

/// Renderer port 5 under `VICTORY_SLOT_REMAP`: with raw twins at [`super::SLOT_STRIDES_COUNT`],
/// a raw view picked at index `i` is read at the host slot of the table's second run
/// (`SLOT_REMAP_TWIN_BYTES`), dword `SLOT_STRIDES_COUNT + i`, not the first run's. Indices
/// inside the heap and past NVIDIA's 1,000,000 views. WARP only (never the card).
#[test]
fn a_raw_twin_is_read_at_the_slot_the_remap_tables_second_run_gives() {
    use super::{SLOT_REMAP, SLOT_REMAP_TWIN_BYTES, SLOT_STRIDES, SLOT_STRIDES_COUNT};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6     (the picked view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_0000,
        0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
        0xBF8C_0000, // s_waitcnt (all)
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let was = super::shader::TEST_SLOT_REMAP.replace(true);
    super::shader::RAW_VIEWS_HERE.set(Some(SLOT_STRIDES_COUNT));
    let made = build_compute_shader(&native(&words));
    super::shader::RAW_VIEWS_HERE.set(None);
    super::shader::TEST_SLOT_REMAP.set(was);
    let shader = made.expect("the program lowers").0;
    assert!(shader.root_srvs.contains(&SLOT_STRIDES), "{:?}", shader.root_srvs);
    // First run: every index to slot 0 (a); second run: the cases' twins to slot 2 (b).
    let cases = [2u32, 1_000_001];
    let mut table = vec![0u32; SLOT_REMAP_TWIN_BYTES as usize / 4];
    // (the UAV, a raw view of the table at slot 1, is read through its twin too: to itself)
    table[(SLOT_REMAP / 4 + SLOT_STRIDES_COUNT + 1) as usize] = 1;
    for index in cases {
        table[(SLOT_REMAP / 4 + SLOT_STRIDES_COUNT + index) as usize] = 2;
    }
    let (a, b) = ([0xA0A0_0000u32; 4], [0xB0B0_0000u32; 4]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
    for index in cases.into_iter().chain([7]) {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 0) {
                constants[u.index as usize] = index;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants)), (1, Root::View { srv: true, data: table.clone() })],
                    views: &[
                        View::Buffer { data: &a, stride: Stride::Raw },
                        View::RawUav(THREADS),
                        View::Buffer { data: &b, stride: Stride::Raw },
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = if index == 7 { a[0] } else { b[0] };
        assert_eq!(out[0][0], want, "index {index}: its twin's entry in the second run");
    }
}

/// (lane G, with lane C's gfx 11fff0e) A raw view of a title descriptor reads at the title's
/// address although the PC's view starts on the 16-byte line below: every byte offset adds the
/// view's remainder, read from `t<SLOT_REMAINDERS>` at the host slot the remap gives. The view
/// picked here starts 0, 4, 8 and 12 bytes early; the store's view 0. WARP only (never the card).
#[test]
fn a_raw_views_reads_add_its_remainder() {
    use super::{SLOT_REMAINDERS, SLOT_REMAP, SLOT_REMAP_BYTES, SLOT_STRIDES, SLOT_STRIDES_COUNT};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6     (the picked view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_0000,
        0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
        0xBF8C_0000, // s_waitcnt (all)
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let was = super::shader::TEST_SLOT_REMAP.replace(true);
    let rem_was = super::shader::TEST_REMAINDERS.replace(true);
    let made = build_compute_shader(&native(&words));
    super::shader::TEST_REMAINDERS.set(rem_was);
    super::shader::TEST_SLOT_REMAP.set(was);
    let shader = made.expect("the program lowers").0;
    assert!(shader.root_srvs.contains(&SLOT_REMAINDERS) && shader.root_srvs.contains(&SLOT_STRIDES), "{:?}", shader.root_srvs);
    // Index 7 is host slot 0 (the data), the UAV's index 1 host slot 1.
    let mut table = vec![0u32; SLOT_REMAP_BYTES as usize / 4];
    table[(SLOT_REMAP / 4 + 7) as usize] = 0;
    table[(SLOT_REMAP / 4 + 1) as usize] = 1;
    let data = [0xD000_0000u32, 0xD000_0001, 0xD000_0002, 0xD000_0003, 0xD000_0004];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
    for rem in [0u32, 4, 8, 12] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 0) {
                constants[u.index as usize] = 7;
            }
        }
        let mut rems = vec![0u32; SLOT_STRIDES_COUNT as usize];
        rems[0] = rem;
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    // (root views by register: t244, then t255)
                    roots: vec![
                        (0, Root::Constants(constants)),
                        (1, Root::View { srv: true, data: rems }),
                        (2, Root::View { srv: true, data: table.clone() }),
                    ],
                    views: &[View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(THREADS)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], data[rem as usize / 4], "a view {rem} bytes early");
        assert!(out[0].iter().take(THREADS as usize).all(|&x| x == out[0][0]), "every lane's store at its own place");
    }
}

/// (lane I1, run 19's form rows) A structured load (an index) takes the element size from the
/// view, as the console's buffer instructions take it from the descriptor's stride: the program
/// declares 4-byte elements, the view's slot-table word says 16, and lane i reads dword 4i.
/// WARP only (never the card).
#[test]
fn a_structured_load_steps_by_the_views_own_stride() {
    use super::{SLOT_REMAP, SLOT_REMAP_BYTES, SLOT_STRIDES};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6     (the picked view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_2000,
        0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 idxen
        0xBF8C_0000, // s_waitcnt (all)
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let was = super::shader::TEST_SLOT_REMAP.replace(true);
    let made = build_compute_shader(&native(&words));
    super::shader::TEST_SLOT_REMAP.set(was);
    let shader = made.expect("the program lowers").0;
    assert!(shader.root_srvs.contains(&SLOT_STRIDES), "{:?}", shader.root_srvs);
    // Index 7 is host slot 0 (the data) with a 16-byte stride; the UAV's index 1 host slot 1.
    let mut table = vec![0u32; SLOT_REMAP_BYTES as usize / 4];
    table[7] = 16;
    table[(SLOT_REMAP / 4 + 7) as usize] = 0;
    table[(SLOT_REMAP / 4 + 1) as usize] = 1;
    let data: Vec<u32> = (0..THREADS * 4).map(|i| 0xE000_0000 + i).collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 0) {
            constants[u.index as usize] = 7;
        }
    }
    let mut roots = vec![(0, Root::Constants(constants))];
    for (i, srv) in shader.root_srvs.iter().enumerate() {
        if *srv == SLOT_STRIDES {
            roots.push((1 + i as u32, Root::View { srv: true, data: table.clone() }));
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch { roots, views: &[View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(THREADS)], samplers: &[], groups: [1, 1, 1] },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    for lane in 0..THREADS as usize {
        assert_eq!(out[0][lane], data[4 * lane], "lane {lane}: element {lane} at the view's 16-byte stride");
    }
}

/// `VICTORY_COUNT_UNMADE` (guards lane, ZERO-AUDIT M1): a pick whose remap entry is the null
/// slot (the table's last entry says which), or carries `UNMADE_BIT`, adds 1 to the root UAV
/// `u<SLOT_UNMADE>`; a pick of a made slot adds 0, and the flagged one still reads its slot.
/// The program of the test above, one thread a lane. WARP only (never the card).
#[test]
fn a_pick_of_an_unmade_view_is_counted_once() {
    use super::{SLOT_REMAP, SLOT_REMAP_BYTES, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_UNMADE, UNMADE_BIT};
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x8F06_8500, // s_lshl_b32 s6, s0, 5
        0xF408_0202,
        0x0C00_0000, // s_load_dwordx4 s[8:11], s[4:5], s6     (the picked view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_0000,
        0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
        0xBF8C_0000, // s_waitcnt (all)
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let (was_remap, was_count) = (
        super::shader::TEST_SLOT_REMAP.replace(true),
        super::shader::TEST_COUNT_UNMADE.replace(true),
    );
    let made = build_compute_shader(&native(&words));
    super::shader::TEST_SLOT_REMAP.set(was_remap);
    super::shader::TEST_COUNT_UNMADE.set(was_count);
    let shader = made.expect("the program lowers").0;
    assert!(shader.root_uavs.contains(&SLOT_UNMADE), "{:?}", shader.root_uavs);
    // Host slots: 0 and 2 hold views, 3 is the null slot.
    const NULL: u32 = 3;
    let mut table = vec![0u32; SLOT_REMAP_BYTES as usize / 4];
    table[(SLOT_REMAP / 4 + SLOT_STRIDES_COUNT - 1) as usize] = NULL;
    table[(SLOT_REMAP / 4 + 1) as usize] = 1; // the UAV
    table[(SLOT_REMAP / 4 + 5) as usize] = 2; // made
    table[(SLOT_REMAP / 4 + 6) as usize] = NULL; // no host slot: waiting
    table[(SLOT_REMAP / 4 + 7) as usize] = 2 | UNMADE_BIT; // a kept slot that reads null
    let (a, b) = ([0xA0A0_0000u32; 4], [0xB0B0_0000u32; 4]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("compute_pipeline failed: {e}"));
    let run = |index: u32| {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if (u.root, u.slot, u.dword) == (RootType::Constants, 0, 0) {
                constants[u.index as usize] = index;
            }
        }
        // Root views by slot: u252 (the count), then t255 (the strides and the table).
        assert!(SLOT_UNMADE < SLOT_STRIDES);
        let roots = vec![
            (0, Root::Constants(constants)),
            (1, Root::Uav(4)),
            (2, Root::View { srv: true, data: table.clone() }),
        ];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots,
                    views: &[
                        View::Buffer { data: &a, stride: Stride::Raw },
                        View::RawUav(THREADS),
                        View::Buffer { data: &b, stride: Stride::Raw },
                        View::Buffer { data: &a, stride: Stride::Raw },
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        // (the picked value, the count: every lane picks once)
        (out[0][0], out[1][0])
    };
    // Each lane's pick counts: one wave of THREADS lanes, one pick each.
    assert_eq!(run(5), (b[0], 0), "a made slot counts nothing");
    assert_eq!(run(6).1, THREADS, "the null slot counts each pick");
    assert_eq!(run(7), (b[0], THREADS), "a flagged slot counts, and reads its slot");
}

/// `VICTORY_MEMORY_PAGE_GROUPS`: two loads a lane off one base address, the second 2,044 bytes
/// on, through the host's directory of title memory: lane 0's second load crosses into the next
/// page (its own look), lanes 1-30 stay in their first load's page (that load's look), lane 31's
/// second load reaches a page with no copy (zeros, and the page noted for the host). Title
/// memory here holds each dword's own address. WARP only (never the card). Run also with
/// `VICTORY_MEMORY_PAGE_GROUPS=0`: the same results.
#[test]
fn loads_off_one_base_read_through_the_directory_on_warp() {
    use super::{MEMORY_FAULTS, MEMORY_PAGES, USER_MEMORY_BASE};
    const STRIDE: u32 = 0x850;
    const SECOND: u32 = 2044;
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (the UAV, slot 1)
        0x1602_00FF,
        STRIDE, // v_mul_u32_u24 v1, 0x850, v0
        0x4A04_0200, // v_add_nc_u32 v2, s0, v1
        0x7E06_0201, // v_mov_b32 v3, s1
        0xDC30_8000,
        0x047D_0002, // global_load_dword v4, v[2:3], off
        0xDC30_8000 | SECOND,
        0x057D_0002, // global_load_dword v5, v[2:3], off offset:2044
        0xBF8C_0000, // s_waitcnt (all)
        0x340C_0083, // v_lshlrev_b32 v6, 3, v0
        0xE074_1000,
        0x8003_0406, // buffer_store_dwordx2 v[4:5], v6, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let (shader, _) = build_compute_shader(&native(&words)).expect("the program lowers");
    assert!(shader.root_srvs.contains(&super::SLOT_MEMORY), "{:?}", shader.root_srvs);
    // Title memory: pages P (copy 1) and P + 1 (copy 2), each dword holding its own address;
    // P + 2 has no copy.
    let (high, low) = (0x12u32, 0x3456_F804u32);
    let page = |lo: u32| (lo >> 16 | high << 16) as usize;
    let p = page(low);
    let copy = |pg: usize| -> Vec<u32> { (0..0x4000u32).map(|d| ((pg as u32) << 16) + 4 * d).collect() };
    let (one, two) = (copy(p), copy(p + 1));
    let mut directory = vec![0u32; 2 * MEMORY_PAGES as usize];
    directory[2 * p] = 1;
    directory[2 * (p + 1)] = 2;
    const BASE_SLOT: u32 = 2;
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        constants[u.index as usize] = match (u.root, u.slot, u.dword) {
            (RootType::Constants, 0, 0) => low,
            (RootType::Constants, 0, 1) => high,
            (RootType::Other(USER_MEMORY_BASE), 0, 0) => BASE_SLOT,
            (RootType::Other(USER_MEMORY_BASE), 0, 1) => 2,
            _ => 0,
        };
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
    // Root views by slot: u253 (the fault notes), then t254 (the directory).
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![
                    (0, Root::Constants(constants)),
                    (1, Root::Uav(2 * MEMORY_FAULTS)),
                    (2, Root::View { srv: true, data: directory }),
                ],
                views: &[
                    View::Buffer { data: &[0; 4], stride: Stride::Raw },
                    View::RawUav(2 * THREADS),
                    View::RawUav(4),
                    View::RawUavData(&one),
                    View::RawUavData(&two),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
    let (got, faults) = (&out[0], &out[4]);
    for lane in 0..THREADS {
        let first = low + lane * STRIDE;
        let second = first + SECOND;
        let want_second = if page(second) == p + 2 { 0 } else { second };
        assert_eq!(
            [got[2 * lane as usize], got[2 * lane as usize + 1]],
            [first, want_second],
            "lane {lane}"
        );
    }
    // Lane 0 crossed into P + 1, lane 31 into P + 2, which was noted.
    assert_eq!(page(low + SECOND), p + 1);
    assert_eq!(page(low + 31 * STRIDE + SECOND), p + 2);
    let place = (p + 2) % (MEMORY_FAULTS as usize - 1) + 1;
    assert_eq!(faults[place], (p + 2) as u32, "the missing page noted");
}

/// A register that holds a lane mask on one path and a number on the other
/// (the ray tracer's SGPRs reused between saved masks and constant-buffer
/// fields), joined where the wave takes one edge, then cut with mask
/// operations and read as a number: the mask operations compute on the
/// numbers (`sop`), and the read is the console's register.
#[test]
fn mask_operations_on_a_joined_number_give_the_number() {
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x7D88_0098, // v_cmp_gt_u32 vcc_lo, 24, v0
        0x8706_7E6A, // s_and_b32 s6, vcc_lo, exec_lo (lanes 0-23)
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 +1
        0x8106_8101, // s_add_i32 s6, s1, 1 (a number)
        0x8707_FF06,
        0x00FF_00FF, // s_and_b32 s7, s6, 0x00ff00ff
        0x8808_0207, // s_or_b32 s8, s7, s2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0208, // v_mov_b32 v1, s8
        0x342A_0082, // v_lshlrev_b32 v21, 2, v0
        0xE070_1000,
        0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    // On the first try refused, as before (programs that translate so do
    // not change); `translate` tries such a program once more with mask
    // operations on numbers read as numbers.
    match build_compute_shader(&native(&words)) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, lower::MASK_ELSEWHERE),
        other => panic!("{:?}", other.map(|_| ())),
    }
    let (shader, _) = lower::with_mask_ops_on_numbers(|| build_compute_shader(&native(&words)))
        .expect("the program lowers");
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // The hardware device only: the program declares the console's 32
    // lanes (its wave operations), which WARP does not take.
    let mut ran = 0;
    for (label, warp) in [("hardware", false)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the {label} device does not take this program (waves of 64?): {e}; not run");
                continue;
            }
        };
        let unused = [0u32; 4];
        for (constants, want) in [
            // The mask's path: lanes 0-23 as the number.
            ([0, 0x1234_5678, 0x0100_0000], 0x01FF_00FF),
            // The number's path.
            ([1, 0x1234_5678, 0x0100_0000], 0x0134_0079),
        ] {
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants([&constants[..], &[0, 0]].concat()))],
                        views: &[View::Buffer { data: &unused, stride: Stride::Raw }, View::RawUav(4 * THREADS)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            for t in 0..THREADS as usize {
                assert_eq!(out[0][t], want, "{label} {constants:x?} thread {t}");
            }
        }
        ran += 1;
    }
    if ran == 0 {
        eprintln!("not run on a device; lowered only");
    }
}

/// `VICTORY_RT_LOOP_CAP`: a traversal-style step counter that only stops at 2^32
/// (`s_add_i32 s18, s18, 1` .. `s_cmp_eq_u32 s18, -1`) becomes the title's 65,535 cap
/// (`s_cmpk_gt_u32 s18, 0xfffe`), a compare with no counter before it stays, and a program
/// without a node test is left alone; the capped program declares the census sink its count
/// goes to, and validates.
#[test]
fn an_uncapped_step_counter_gets_the_titles_cap_and_its_count() {
    use crate::gfx10;
    const LOOP: [u32; 6] = [
        0xBE92_0380, // s_mov_b32 s18, 0
        0x8112_8112, // s_add_i32 s18, s18, 1
        0xBE8F_037E, // s_mov_b32 s15, exec_lo
        0xBF06_C112, // s_cmp_eq_u32 s18, -1
        0xBF84_FFFC, // s_cbranch_scc0 (back to the add)
        0xBF06_C113, // s_cmp_eq_u32 s19, -1 (no counter before it)
    ];
    let mut words = program(true, WHOLE);
    let end = words.len() - 1;
    words.splice(end..end, LOOP);
    let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let mut code = bytes(&words);
    let changed = super::loop_cap_patch(&mut code);
    let at = 4 * (end + 3);
    assert_eq!(changed, vec![at]);
    let list = gfx10::decode(&code).expect("decodes");
    let cmp = list.iter().find(|i| i.offset == at).expect("the compare");
    assert_eq!((cmp.name(), cmp.words[0]), (Some("s_cmpk_gt_u32"), 0xB592_FFFE));
    assert_eq!(code[at + 8..at + 12], 0xBF06_C113u32.to_le_bytes(), "no counter: unchanged");
    // No node test: nothing changes.
    let mut plain = bytes(&[LOOP.as_slice(), &[0xBF81_0000]].concat());
    assert!(super::loop_cap_patch(&mut plain).is_empty());
    // Translated with the cap: the census sink is declared (and the program validates).
    let mut native = native(&words);
    native.code = code;
    let was = super::LOOP_CAPPED.replace(changed);
    let made = build_compute_shader(&native);
    super::LOOP_CAPPED.set(was);
    let shader = made.expect("the capped program lowers").0;
    assert!(shader.root_uavs.contains(&super::SLOT_BVH_CENSUS), "{:?}", shader.root_uavs);
    let plain = build(true, WHOLE).expect("lowers").0;
    assert!(!plain.root_uavs.contains(&super::SLOT_BVH_CENSUS));
}

/// (lane G) No access through a title root view leaves the bytes behind its address
/// (`USER_ROOT_LIMIT`): 32 threads load the dword at byte 128 + 4 x id of a root UAV and store it
/// at byte 4 x id. With 256 bytes behind the view every load and store runs; with 192 the loads
/// past byte 192 read 0 (threads 16 up store 0); with 0 nothing is read or written (the view
/// keeps what it held). The buffer is larger than every limit, so a missing bound would show as
/// the old words. WARP only (never the card).
#[test]
fn a_root_views_accesses_stay_within_the_bytes_behind_it_on_warp() {
    use super::USER_ROOT_LIMIT;
    let words: [u32; 14] = [
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x1101_4FAC, // s_mov_b32 s11, 0x11014fac
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE030_1080,
        0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen offset:128
        0xBF8C_0000, // s_waitcnt (all)
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        0xBF8C_0000, // s_waitcnt (all)
        0xBF81_0000, // s_endpgm
        0xBF81_0000,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 1,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [THREADS, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let shader = build_compute_shader(&native).expect("the program lowers").0;
    assert!(
        shader.user_data.iter().any(|u| u.root == RootType::Other(USER_ROOT_LIMIT) && u.slot == 0),
        "the view's limit is asked for: {:?}",
        shader.user_data
    );
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
    let held: Vec<u32> = (0..128).map(|k| 1000 + k).collect();
    for limit in [256u32, 192, 0] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Other(USER_ROOT_LIMIT) {
                constants[u.index as usize] = limit;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants)), (1, Root::UavData(held.clone()))],
                    views: &[],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
        let want: Vec<u32> = (0..THREADS)
            .map(|t| match limit {
                0 => 1000 + t,
                _ if 128 + 4 * t + 4 <= limit => 1032 + t,
                _ => 0,
            })
            .collect();
        assert_eq!(&out[0][..THREADS as usize], &want[..], "{limit} bytes behind the view");
        assert_eq!(&out[0][THREADS as usize..], &held[THREADS as usize..], "{limit}: nothing past the stores");
    }
}

/// (lane G) A title root constant buffer is read within the bytes behind it, as a real CBV and
/// read as a root SRV (renderer port 5): `s_buffer_load_dword` at a byte the user data gives,
/// from a view holding 512 bytes whose limit says 256; byte 16 reads its word, byte 300 reads 0
/// (not the word there). WARP only (never the card).
#[test]
fn a_root_constant_buffer_is_read_within_the_bytes_behind_it_on_warp() {
    use super::USER_ROOT_LIMIT;
    let words: [u32; 18] = [
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x1101_4FAC, // s_mov_b32 s11, 0x11014fac
        0xBE8C_0302, // s_mov_b32 s12, s2
        0xBE8D_0303, // s_mov_b32 s13, s3
        0xBE8E_03C1, // s_mov_b32 s14, -1
        0xBE8F_03FF,
        0x1101_4FAC, // s_mov_b32 s15, 0x11014fac
        0xF420_0404,
        0x0800_0000, // s_buffer_load_dword s16, s[8:11], s4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0210, // v_mov_b32 v1, s16
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xE070_1000,
        0x8003_0102, // buffer_store_dword v1, v2, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let root = |slot: u8, user: u8| RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: user, slot };
    let used = |kind, slot: u8, user: u8, stride| UsedResource { kind, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride, dwords: 4, user_data: user, slot };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            root(0, 0),
            root(1, 2),
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 2 },
        ],
        used: vec![used(ResourceType::Cbv, 0, 0, 0), used(ResourceType::Uav, 1, 2, 1)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [THREADS, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let held: Vec<u32> = (0..128).map(|k| 500 + k).collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for port5 in [false, true] {
        let was = super::shader::CONSTANTS_RAW_HERE.replace(Some(port5));
        let made = build_compute_shader(&native);
        super::shader::CONSTANTS_RAW_HERE.set(was);
        let shader = made.expect("the program lowers").0;
        assert!(shader.user_data.iter().any(|u| u.root == RootType::Other(USER_ROOT_LIMIT) && u.slot == 0), "port 5 {port5}: {:?}", shader.user_data);
        let Ok(host) = Host::new(true) else {
            eprintln!("no SM 6.6 WARP device; not run");
            return;
        };
        let (rs, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
        for (at, want) in [(16u32, 504u32), (300, 0)] {
            let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                constants[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Other(USER_ROOT_LIMIT), 0) => 256,
                    (RootType::Other(USER_ROOT_LIMIT), 1) => 4 * THREADS,
                    (RootType::Constants, 2) => at,
                    _ => 0,
                };
            }
            // (root views by register then kind: b0, then u1)
            let view = if port5 { Root::View { srv: true, data: held.clone() } } else { Root::View { srv: false, data: held.clone() } };
            let out = host
                .dispatch(&rs, &pso, &Dispatch { roots: vec![(0, Root::Constants(constants)), (1, view), (2, Root::Uav(THREADS))], views: &[], samplers: &[], groups: [1, 1, 1] })
                .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
            assert_eq!(out[0][0], want, "port 5 {port5}: byte {at}");
        }
    }
}

/// `VICTORY_PAGE_MARKS_ROOT=1`: stores through a root UAV of the title's mark the 64 KiB pages
/// they reach in `u<SLOT_PAGE_MARKS>`, from the title address the host gives for the view's byte
/// 0 (`USER_ROOT_MARK`), and the shader says all its root-UAV stores are marked
/// (`PAGE_MARKS_ROOT_FLAG`). The root view begins 64 bytes before a page's end, and 32 threads
/// store a dword each at 4 x their id: the stores reach that page and the next. Off, nothing
/// is marked and the flag is absent. WARP only (never the card).
#[test]
fn stores_through_a_root_uav_mark_their_pages_on_warp() {
    use super::{PAGE_MARK_BYTES, PAGE_MARKS_ROOT_FLAG, SLOT_PAGE_MARKS, USER_ROOT_LIMIT, USER_ROOT_MARK, USER_VIEW_BIAS};
    let words: [u32; 9] = [
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF,
        0x1101_4FAC, // s_mov_b32 s11, 0x11014fac
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 1,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [THREADS, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let title = 0x12_3456_FFC0u64;
    let page = (title >> 16) as usize;
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let plain = build_compute_shader(&native).expect("the program lowers").0;
    assert!(!plain.written_root_uavs.contains(&PAGE_MARKS_ROOT_FLAG), "{:?}", plain.written_root_uavs);
    let was = super::shader::TEST_PAGE_MARKS_ROOT.replace(true);
    let made = build_compute_shader(&native);
    super::shader::TEST_PAGE_MARKS_ROOT.set(was);
    let shader = made.expect("the program lowers").0;
    assert!(shader.written_root_uavs.contains(&PAGE_MARKS_ROOT_FLAG), "{:?}", shader.written_root_uavs);
    assert!(shader.root_uavs.contains(&SLOT_PAGE_MARKS), "{:?}", shader.root_uavs);
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("WARP: compute_pipeline failed: {e}"));
    // The host binds the view 16-aligned: here at its own start, so the bias is 0 and byte 0
    // is the title address.
    let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        constants[u.index as usize] = match (u.root, u.slot, u.dword) {
            (RootType::Constants, 0, 0) => title as u32,
            (RootType::Constants, 0, 1) => (title >> 32) as u32,
            (RootType::Other(USER_VIEW_BIAS), 0, 0) => 0,
            (RootType::Other(k), 0, 0) if k == USER_ROOT_MARK => title as u32,
            (RootType::Other(k), 0, 0) if k == USER_ROOT_MARK + 1 => (title >> 32) as u32,
            // (the whole view: the root UAV's bytes)
            (RootType::Other(USER_ROOT_LIMIT), 0, 0) => 4 * THREADS,
            _ => 0,
        };
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![
                    (0, Root::Constants(constants)),
                    (1, Root::Uav(THREADS)),
                    (2, Root::Uav(PAGE_MARK_BYTES / 4)),
                ],
                views: &[],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("WARP: dispatch failed: {e}"));
    let (stored, marks) = (&out[0], &out[1]);
    assert_eq!(&stored[..], &(0..THREADS).collect::<Vec<_>>()[..], "the stores ran");
    let bit = |p: usize| marks[p / 32] >> (p % 32) & 1;
    // (64 bytes left in the page, 128 stored: both pages; widened by 16, no third)
    assert_eq!((bit(page), bit(page + 1)), (1, 1), "the two pages marked");
    let all: u32 = marks[..marks.len() - 1].iter().map(|w| w.count_ones()).sum();
    let set: Vec<usize> = (0..(marks.len() - 1) * 32).filter(|&p| bit(p) == 1).collect();
    assert_eq!(all, 2, "only those (marked pages {set:x?}, want {page:x} and {:x})", page + 1);
    assert_eq!(marks[marks.len() - 1] & 1, 0, "trusted");
}

/// `VICTORY_RT_FAST_MISS=1`: `image_bvh64_intersect_ray` lowers without binding title memory
/// (`SLOT_MEMORY` / `SLOT_FAULTS`), returns `[NONE; 4]` for box kinds 4/5 and `MISS` for
/// triangles/others, and leaves inactive lanes untouched.
#[test]
fn rt_fast_miss_answers_empty_without_title_memory() {
    use super::shader::{SLOT_FAULTS, SLOT_MEMORY};
    let prev = super::TEST_RT_FAST_MISS.replace(Some(true));
    let built = build(true, WHOLE);
    super::TEST_RT_FAST_MISS.set(prev);
    let (shader, res) = built.expect("fast-miss lowers and validates");
    assert_eq!(res.bvh.len(), 1);
    assert!(!shader.root_srvs.contains(&SLOT_MEMORY), "fast-miss must not bind SLOT_MEMORY");
    assert!(!shader.root_uavs.contains(&SLOT_FAULTS), "fast-miss must not bind SLOT_FAULTS");

    let mut s = Scene::new();
    let n = s.add([0u32; 28], 32);
    let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
    let batch: Vec<Case> = (0..THREADS as usize)
        .map(|t| if t % 9 == 8 { None } else { Some((n, (t % 8) as u32, ray)) })
        .collect();
    let data = buffer(&s, &batch, 0x1000_0000);

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("WARP compute_pipeline");
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; 5]))],
                views: &[
                    View::Buffer {
                        data: &data,
                        stride: Stride::Raw,
                    },
                    View::RawUav(4 * THREADS),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("WARP dispatch");
    let miss_bits = bvh::MISS.map(f32::to_bits);
    for (t, case) in batch.iter().enumerate() {
        let got: [u32; 4] = out[0][4 * t..4 * t + 4].try_into().unwrap();
        let want = match case {
            None => BEFORE,
            Some((_, 4 | 5, _)) => [bvh::NONE; 4],
            Some(_) => miss_bits,
        };
        assert_eq!(got, want, "thread {t} ({case:?})");
    }
}
