//! The compute check (lane E): the game's compute programs through the reference executor's
//! thread group (`shader::reference::group`), one whole group from the same inputs the HLSL side
//! gets. This first part answers which programs the group runner executes to their end; the
//! compare against the converted HLSL on the software renderer builds on it.
//!
//! Inputs, from the program's own layout and root signature (lane F's pixel check builds the
//! same, `reference.rs`): each user table a 64 KiB table whose bindings are descriptors over
//! their own pattern buffers (64 KiB each; images 2D RGBA32F 1024 x 1024, linear; writable buffers zeroed); root
//! descriptors' addresses and root constants (small integers: they index heaps) in their user
//! registers; heap pointers after them over unbound (all-zero) descriptors.

use shader::reference::{group, Memory};
use shader::rootsig::Param;
use std::collections::{BTreeMap, HashMap};

const SIZE: usize = 1 << 16;
/// (lane G) The hostile-data runs ([`the_door_mesh_program_survives_hostile_data_on_warp`]):
/// the slot table with its remap and twin runs (a cache built with `slot_remap=1`), every index
/// to its own heap slot (past the check's heap: its last, null slot).
static REMAP_TABLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (lane G) USER_ROOT_LIMIT forced to this (u32::MAX: each root view's own bytes).
static LIMIT_FORCE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
/// (lane G) The mesh draw's group count (`DispatchMesh(n, 1, 1)`).
static MESH_GROUPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
/// (lane G) Make the mesh pipeline and stop there (no draw).
static PSO_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (lane G) The longest a list may take before the check calls it hung.
const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);
const TEX: u64 = 1024;

/// Buffer contents: a 61-dword cycle, repeated (images are large). Floats in [0, 1), or with
/// `ints` small integers (1 to 61): programs that take heap indices or offsets from their
/// buffers read those as integers.
fn pattern(n: usize, bytes: usize, ints: bool) -> Vec<u8> {
    let cycle: Vec<u8> = (0..61u32)
        .flat_map(|k| if ints { 1 + (k * 37 + n as u32 * 11) % 61 } else { (((n as u32 * 64 + k) as f32 * 0.25 + 1.0) * 1.1).fract().to_bits() }.to_le_bytes())
        .collect();
    cycle.iter().copied().cycle().take(bytes / 4 * 4).collect()
}

/// The scene set's programs of `stage` ("compute", "mesh"): their program keys; with
/// VICTORY_COMPUTE_KEYS (a file of keys, one per line) only those.
fn scene(stage: &str) -> Vec<String> {
    let all = scene_all(stage);
    match std::env::var_os("VICTORY_COMPUTE_KEYS").and_then(|f| std::fs::read_to_string(f).ok()) {
        Some(t) => {
            let want: std::collections::BTreeSet<&str> = t.lines().map(str::trim).collect();
            all.into_iter().filter(|k| want.contains(k.as_str())).collect()
        }
        None => all,
    }
}

fn scene_all(stage: &str) -> Vec<String> {
    let path = std::env::var_os("VICTORY_SCENE_PROGRAMS").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../scratch/port/scene-programs.tsv"));
    let Ok(t) = std::fs::read_to_string(&path) else { return vec![] };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.get(2) == Some(&stage)).then(|| f[1].to_string())
    }).collect()
}

/// Each program's lift environment from its container, as lane F's check builds it.
fn envs() -> HashMap<String, shader::lift::Env> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let tag = sites.get("priv_tag").unwrap() as u16;
    let mut out = HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        let Ok(d) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        out.insert(f[0].to_string(), shader::lift::Env::from_container(&d, tag));
    }
    out
}

/// The dispatch blob's words: (wave lanes, COMPUTE_PGM_RSRC2). Word 4 bit 20 is wave32 (lane
/// H's census), word 6 RSRC2 (X-587).
fn blob(p: &shader::store::Program) -> Option<(u32, u32)> {
    let b = p.extra.first().filter(|b| b.len() >= 28)?;
    let w = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    Some((if w(4) >> 20 & 1 == 1 { 32 } else { 64 }, w(6)))
}

/// A table binding as the console side builds it: user table `table` (layout numbering), at
/// dword `dword`, a descriptor over `bytes` at `addr` (an image when `texture`; a UAV, zeroed,
/// when `uav`).
#[derive(Clone)]
struct Bind {
    /// A buffer the program reads typed (`amd_fmt`): one 32-bit float per element (with
    /// `inputs`' heap mode, the engine's typed views: four 32-bit floats).
    typed: bool,
    /// A constant-buffer binding (layout kind 0x302).
    cbv: bool,
    /// A buffer descriptor's stride (its V# word 1 bits 29:16; 0 raw).
    stride: u32,
    /// The engine compare: this texture's view type where the engine's program views
    /// textures of one access as two kinds (from the lifted record, [`engine_textures`]).
    view: String,
    table: u32,
    dword: u32,
    addr: u64,
    bytes: Vec<u8>,
    texture: bool,
    uav: bool,
}

/// The console side's user registers, memory, and its table bindings (for the PC side).
/// `heap`: the tables inside one view heap at console address 0, as the conversion engine's
/// contract has them (xlate emit/mod.rs: a table's user dword is the byte offset of its first
/// descriptor, heap bases 0): view table t at byte 0x8000 * (t + 1) (heap slot 1024 (t + 1)),
/// a sampler-only table at 16 * 128 * (t + 1), all S# zero; heap pointers 0.
///
/// With `heap`, also the buffer strides the container program's used-resource table gives
/// ((table, dword), stride): those descriptors carry the stride, SIZE / stride records and
/// OOB_SELECT 1, as an indexed (`idxen`) read expects and the engine assumes.
fn inputs(p: &shader::store::Program, env: &shader::lift::Env, n_user: usize, ints: bool, typed: &[(u32, u32)], heap: Option<&[((u32, u32), u32)]>) -> Result<(Vec<u32>, Memory, Vec<Bind>), String> {
    let strides = heap.unwrap_or(&[]);
    let heap = heap.is_some();
    let mut mem = Memory::default();
    let mut user = vec![0u32; n_user];
    let set = |user: &mut Vec<u32>, r: usize, v: u32| -> Result<(), String> {
        *user.get_mut(r).ok_or_else(|| format!("user register s{r} past the {n_user} the program takes"))? = v;
        Ok(())
    };
    // s0..s3 are named by no layout record: a mapped zero page behind each pair.
    mem.map(0xe000_0000, vec![0; SIZE]);
    for r in 0..4.min(n_user) {
        set(&mut user, r, if r % 2 == 0 { 0xe000_0000 } else { 0 })?;
    }
    let mut binds = vec![];
    let Some(rs) = &env.rootsig else { return Ok((user, mem, binds)) };
    let base = shader::layout::table_base(p.stage).ok_or("no table base for the stage")? as usize;
    let lay = shader::layout::parse(&p.layout);
    // Address plan: each binding 16 MiB apart (a TEX x TEX 32_32_32_32 image is 16 MiB), below
    // the tables (0xc000_0000), heaps (0xd000_0000, 0xd800_0000) and zero page (0xe000_0000).
    let at = |n: usize| 0x100_0000u64 * (n as u64 + 1);
    const _: () = assert!(16 * TEX * TEX <= 0x100_0000);
    let mut bufs = 0usize;
    // Root constants: small integers.
    for &(reg, idx) in &lay.constants {
        let Some(Param::Constants { num, .. }) = rs.params.get(idx as usize) else { continue };
        let off: u32 = rs.params[..idx as usize].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
        for j in 0..*num as usize {
            set(&mut user, base + off as usize + j, 1 + (j as u32 * 37 + reg * 11) % 61)?;
        }
    }
    // Root descriptors: a buffer's address in two user registers.
    for (k, x) in rs.params.iter().enumerate() {
        if matches!(x, Param::Srv { .. } | Param::Uav { .. }) {
            let off: u32 = rs.params[..k].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
            let n = bufs;
            bufs += 1;
            let uav = matches!(x, Param::Uav { .. });
            let bytes = if uav { vec![0; SIZE] } else { pattern(n, SIZE, ints) };
            // A root view's Bind: table u32::MAX, dword = its parameter index.
            binds.push(Bind { typed: false, cbv: false, stride: 0, view: String::new(), table: u32::MAX, dword: k as u32, addr: at(n), bytes: bytes.clone(), texture: false, uav });
            mem.map(at(n), bytes);
            set(&mut user, base + off as usize, at(n) as u32)?;
            set(&mut user, base + off as usize + 1, (at(n) >> 32) as u32)?;
        }
    }
    // Tables: descriptors over their own buffers.
    let tables: Vec<usize> = rs.params.iter().enumerate().filter(|(_, x)| matches!(x, Param::Table { .. })).map(|(k, _)| k).collect();
    let mut bytes = vec![vec![0u8; SIZE]; tables.len()];
    for b in &lay.bindings {
        let Some(t) = bytes.get_mut(b.table as usize) else { continue };
        let o = 4 * b.dword as usize;
        let n = bufs;
        bufs += 1;
        if at(n) >= 0xc000_0000 {
            return Err("more bindings than the check's address plan".into());
        }
        let d: Vec<u32> = if b.dwords >= 8 {
            // A 2D image: T# base / 256, format 77 (32_32_32_32 float), TEX x TEX, dst_sel XYZW,
            // linear (as lane F's check).
            let px = pattern(n, 16 * (TEX * TEX) as usize, false);
            binds.push(Bind { typed: false, cbv: false, stride: 0, view: String::new(), table: b.table, dword: b.dword, addr: at(n), bytes: px.clone(), texture: true, uav: b.kind == 0x303 });
            mem.map(at(n), px);
            let (b8, m) = (at(n) >> 8, TEX - 1);
            let q0 = b8 | 77 << 52 | (m & 3) << 62;
            let q1 = m >> 2 | m << 14 | (4 | 5 << 3 | 6 << 6 | 7 << 9) << 32;
            vec![q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32, 0, 0, 0, 0]
        } else {
            let x = if b.kind == 0x303 { vec![0; SIZE] } else { pattern(n, SIZE, ints) };
            let typed = typed.contains(&(b.table, b.dword));
            binds.push(Bind { typed, cbv: b.kind == 0x302, stride: 0, view: String::new(), table: b.table, dword: b.dword, addr: at(n), bytes: x.clone(), texture: false, uav: b.kind == 0x303 });
            mem.map(at(n), x);
            let d: Vec<u32> = if typed && heap {
                // The engine's typed views (four 32-bit floats): stride 16, SIZE / 16 records,
                // format 77 (32_32_32_32_FLOAT), OOB_SELECT 1.
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff | 16 << 16, SIZE as u32 / 16, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 77 << 12 | 1 << 28]
            } else if typed {
                // Read typed (as lane F's check): stride 4, SIZE / 4 records, format 32_FLOAT,
                // OOB_SELECT 1 (index against num_records); the PC view is raw with R32_FLOAT facts, as
                // gfx makes every buffer view (lib.rs, "buffer views made raw").
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff | 4 << 16, SIZE as u32 / 4, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 1 << 28]
            } else if let Some(&(_, st)) = strides.iter().find(|x| x.0 == (b.table, b.dword) && x.1 > 0) {
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff | st << 16, SIZE as u32 / st, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 1 << 28]
            } else {
                vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff, SIZE as u32, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28]
            };
            binds.last_mut().unwrap().stride = d[1] >> 16 & 0x3fff;
            d
        };
        for (k, x) in d.iter().enumerate() {
            if o + 4 * k + 4 <= t.len() {
                t[o + 4 * k..o + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
    }
    for (t, (&k, mut b)) in tables.iter().zip(bytes).enumerate() {
        let off: u32 = rs.params[..k].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
        let samplers_only = matches!(&rs.params[k], Param::Table { ranges, .. } if ranges.iter().all(|r| r.0 == shader::rootsig::Range::Sampler));
        let a = match (heap, samplers_only) {
            (false, _) => 0xc000_0000 + 0x1_0000 * t as u64,
            (true, false) => 0x8000 * (t as u64 + 1),
            (true, true) => 16 * 128 * (t as u64 + 1),
        };
        if heap {
            // A table holds 1024 descriptors here (a sampler table's records stay zero).
            if b[0x8000..].iter().any(|&x| x != 0) {
                return Err("a table past 1024 descriptors (the engine check's heap plan)".into());
            }
            b.truncate(if samplers_only { 0 } else { 0x8000 });
            if samplers_only {
                binds.retain(|x| x.table != t as u32);
            }
        }
        mem.map(a, b);
        set(&mut user, base + off as usize, a as u32)?;
    }
    // Heap pointers after the parameters: the view heap, then the sampler heap (as the
    // layout places them), over zeroed (unbound) descriptors.
    let mut r = base + rs.params.iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num as usize, _ => 2 }).sum::<usize>();
    if heap {
        // The heap at 0, behind the tables (mapped first, so they win).
        mem.map(0, vec![0; SLOTS as usize * 32]);
    }
    for (flag, a) in [(0x400, 0xd000_0000u64), (0x800, 0xd800_0000)] {
        if rs.flags & flag != 0 {
            if heap {
                set(&mut user, r, 0)?;
                r += 1;
                continue;
            }
            // The view heap as many records as the PC's slot table (SLOTS): an index past it is
            // unmapped here (not checkable) instead of a slot the PC would read as slot 0.
            mem.map(a, vec![0; if flag == 0x400 { SLOTS as usize * 32 } else { 1 << 20 }]);
            set(&mut user, r, a as u32)?;
            r += 1;
        }
    }
    Ok((user, mem, binds))
}

/// The reason of a refusal without its addresses and numbers, for the tally.
fn reason(e: &str) -> String {
    let e = e.split_once(": ").map_or(e, |x| x.1);
    let e = e.split_once(" at 0x").map_or(e.to_string(), |(a, b)| format!("{a} at{}", b.split_once(':').map_or(String::new(), |x| format!(":{}", x.1))));
    e.chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect::<String>().split("0x").next().unwrap().trim().to_string()
}

/// How many of the scene set's compute programs the group runner executes to their end (one
/// group, the inputs above), and why the others stop. Prints the tally; asserts only that the
/// set was read.
#[test]
fn the_group_runner_executes_the_scene_sets_compute_programs() {
    run_set("compute");
}

/// The same for the scene set's mesh programs: one group of 64-lane waves (`group::mesh_waves`),
/// with the GS-alloc messages and exports it sends counted.
#[test]
fn the_group_runner_executes_the_scene_sets_mesh_programs() {
    run_set("mesh");
}

/// Mesh groups get the largest LDS allocation (inferred: the GS stage's LDS size is not read
/// from the program's blob yet).
const MESH_LDS: usize = 64 * 1024;

fn run_set(stage: &str) {
    let mesh = stage == "mesh";
    let keys = scene(stage);
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    // Mesh: groups that sent a GS alloc, and that exported.
    let (mut alloc, mut exported) = (0usize, 0usize);
    let envs = envs();
    let (mut ran, mut why): (Vec<String>, BTreeMap<String, Vec<String>>) = (vec![], BTreeMap::new());
    let mut with_ints = 0usize;
    // RSRC2 census: [TIDIG_COMP_CNT below the group's dimensions, LDS size disagreeing with
    // the code's use of LDS, programs looked at, with LDS, with a group of 2 or 3 dimensions].
    let mut census = [0usize; 6];
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    // One program, told in full (its refusal and the user registers it was given).
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)).take(only.unwrap_or(usize::MAX)) {
        let mut no = |r: String| why.entry(r).or_default().push(key.clone());
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into()); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let (lanes, rsrc2) = if mesh {
            (64, 0)
        } else {
            let Some(b) = blob(&p) else { no("no dispatch blob".into()); continue };
            b
        };
        let Some(env) = envs.get(key) else { no("no container".into()); continue };
        let Some(nt) = env.numthreads else { no("no thread-group size".into()); continue };
        let code = match shader::isa::decode(&p.code) {
            Ok(c) => c,
            Err(e) => { no(format!("decode: {e:?}")); continue }
        };
        let lds = if mesh { MESH_LDS } else { (rsrc2 >> 15 & 0x1ff) as usize * 512 };
        // The RSRC2 fields against the program: TIDIG_COMP_CNT covers the group's dimensions;
        // an LDS allocation exactly when the code has LDS (DS, not GDS) instructions.
        let dims = if nt[2] > 1 { 2 } else if nt[1] > 1 { 1 } else { 0 };
        if !mesh && rsrc2 >> 11 & 3 < dims {
            census[0] += 1;
            // Does the code read the thread-id VGPR the count leaves out (v1 or v2)?
            let missing = (rsrc2 >> 11 & 3) + 1;
            // In program order (a first look, ignoring branches): is v1 (v2) read as a VALU
            // source before a VALU writes it? If not, the launch value is never used.
            use shader::isa::Enc;
            let first_read = |v: u32| {
                for i in &code {
                    let (srcs, dst) = match i.enc {
                        Enc::Vop1 => (vec![i.f(8, 0)], Some(i.f(24, 17))),
                        Enc::Vop2 => (vec![i.f(8, 0), 256 + i.f(16, 9)], Some(i.f(24, 17))),
                        Enc::Vop3 => (vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)], Some(i.f(7, 0))),
                        _ => continue,
                    };
                    if srcs.contains(&(256 + v)) {
                        return true;
                    }
                    if dst == Some(v) {
                        return false;
                    }
                }
                false
            };
            let reads = (missing..=dims).any(first_read);
            census[5] += reads as usize;
            eprintln!("  rsrc2 census: {key} TIDIG_COMP_CNT {} for threads {nt:?}; reads the launch v{missing}..v{dims} before writing it: {reads}", rsrc2 >> 11 & 3);
        }
        // DS_SWIZZLE, DS_PERMUTE and DS_BPERMUTE move data between lanes without LDS memory.
        let uses_lds = code.iter().any(|i| i.enc == shader::isa::Enc::Ds && i.f(17, 17) == 0 && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")));
        if !mesh && (lds > 0) != uses_lds {
            census[1] += 1;
            if census[1] <= 3 {
                eprintln!("  rsrc2 census: {key} has LDS {lds} bytes, LDS instructions {uses_lds}");
            }
        }
        census[2] += !mesh as usize;
        census[3] += (!mesh && lds > 0) as usize;
        census[4] += (!mesh && dims > 0) as usize;
        // Float buffers first; a stop at an address or offset read from the data, again with
        // integer buffers.
        let mut last = Err(String::new());
        for ints in [false, true] {
            // A mesh program's user data: the registers up to its last table or heap pointer.
            let n_user = if mesh { 48 } else { (rsrc2 >> 1 & 31) as usize };
            let (user, mem, _) = match inputs(&p, env, n_user, ints, &[], None) {
                Ok(x) => x,
                Err(e) => { last = Err(format!("inputs: {e}")); break }
            };
            let waves = if mesh { group::mesh_waves(lanes, nt[0] * nt[1] * nt[2], 0, &user) } else { group::compute_waves(rsrc2, lanes, nt, [0; 3], &user) };
            let waves = match waves {
                Ok(w) => w,
                Err(e) => { last = Err(format!("launch: {e}")); break }
            };
            if one.is_some() {
                eprintln!("{key}: wave {lanes}, rsrc2 {rsrc2:#x}, threads {nt:?}, lds {lds}, integer buffers {ints}, user {:x?}", user);
            }
            last = group::run_group(&code, waves, lds, mem, 2_000_000).map(|g| {
                if mesh {
                    alloc += !g.gs_alloc.is_empty() as usize;
                    exported += g.waves.iter().any(|d| !d.exports.is_empty()) as usize;
                }
                ints
            });
            match &last {
                Err(e) if ["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) => {
                    if one.is_some() {
                        eprintln!("{key}: {e}");
                    }
                }
                _ => break,
            }
        }
        match last {
            Ok(ints) => {
                ran.push(key.clone());
                with_ints += ints as usize;
            }
            Err(e) => {
                if one.is_some() {
                    eprintln!("{key}: {e}");
                }
                no(if e.starts_with("inputs: ") || e.starts_with("launch: ") { e } else { reason(&e) })
            }
        }
    }
    let total = ran.len() + why.values().map(Vec::len).sum::<usize>();
    if mesh {
        eprintln!("mesh: {alloc} groups sent a GS alloc, {exported} exported");
    } else {
        eprintln!("rsrc2 census over {} programs: {} with TIDIG_COMP_CNT below the group's dimensions ({} of them reading the missing launch VGPR before writing it), {} with an LDS size that disagrees with the code ({} have LDS, {} a 2D or 3D group)", census[2], census[0], census[5], census[1], census[3], census[4]);
    }
    eprintln!("{stage}: {} of {total} executed to their end ({with_ints} of them with integer buffers)", ran.len());
    let mut v: Vec<_> = why.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(40) {
        eprintln!("  {:5}  {r}  (e.g. {})", k.len(), k[0]);
    }
    if let Ok(out) = std::env::var(if mesh { "VICTORY_MESH_TSV" } else { "VICTORY_COMPUTE_TSV" }) {
        let mut s = String::from("key\tresult\n");
        for k in &ran {
            s += &format!("{k}\texecuted\n");
        }
        for (r, ks) in &why {
            for k in ks {
                s += &format!("{k}\t{r}\n");
            }
        }
        std::fs::write(out, s).unwrap();
    }
    assert!(total > 0);
}

/// The compare's first stage: the scene set's compute programs lifted (lane H's compute path)
/// and compiled for cs_6_6. Prints how many compile, the lifter's and the compiler's refusals,
/// and the register-bound globals and views the compiled ones declare (what the PC side binds).
#[test]
fn the_scene_sets_compute_programs_lift_and_compile() {
    let keys = scene("compute");
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    let envs = envs();
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    let keys: Vec<&String> = keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)).take(only.unwrap_or(usize::MAX)).collect();
    // One outcome per program: Ok(declared registers and views) or Err(reason). The lifter's
    // structure pass is slow on large programs: the set is shared over threads.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2).max(1));
    let outcomes: std::sync::Mutex<Vec<(String, Result<Vec<String>, String>)>> = Default::default();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let dxc = shader::dxc::Dxc::new().unwrap();
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(key) = keys.get(k) else { break };
                    let r = (|| -> Result<Vec<String>, String> {
                        let b = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).map_err(|_| "no extracted program".to_string())?;
                        let p = shader::store::Program::from_bytes(&b).unwrap();
                        let env = envs.get(*key).ok_or("no container")?;
                        let l = shader::lift::lift_with(key, &p, env).map_err(|e| format!("lift: {}", reason(&e)))?;
                        if one.is_some() {
                            eprintln!("{}", l.hlsl.lines().filter(|x| x.contains("register(") || x.contains("ResourceDescriptorHeap") || x.contains("numthreads")).collect::<Vec<_>>().join("
"));
                        }
                        dxc.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS).map_err(|e| format!("dxc: {}", reason(e.lines().next().unwrap_or(""))))?;
                        let mut d: Vec<String> = l.registers.iter().map(|r| format!("{}{} space{} ({})", r.kind, r.reg, r.space, if r.name.starts_with("lane_c_") { r.name.as_str() } else { "game" })).collect();
                        d.extend(l.views.iter().map(|v| format!("view {}", v.ty)));
                        if l.heap_by_index {
                            d.push("view (a computed heap index)".into());
                        }
                        Ok(d)
                    })();
                    outcomes.lock().unwrap().push((key.to_string(), r));
                }
            });
        }
    });
    let (mut compiled, mut why, mut decl): (Vec<String>, BTreeMap<String, Vec<String>>, BTreeMap<String, usize>) = Default::default();
    for (key, r) in outcomes.into_inner().unwrap() {
        match r {
            Ok(d) => {
                compiled.push(key);
                for x in d {
                    *decl.entry(x).or_default() += 1;
                }
            }
            Err(e) => why.entry(e).or_default().push(key),
        }
    }
    compiled.sort();
    let total = compiled.len() + why.values().map(Vec::len).sum::<usize>();
    eprintln!("compute: {} of {total} lift and compile ({threads} threads)", compiled.len());
    let mut v: Vec<_> = why.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(25) {
        eprintln!("  {:5}  {r}  (e.g. {})", k.len(), k[0]);
    }
    eprintln!("declared by the compiled programs (count of declarations):");
    for (r, n) in &decl {
        eprintln!("  {n:5}  {r}");
    }
    if let Ok(out) = std::env::var("VICTORY_COMPILED_TSV") {
        std::fs::write(out, compiled.join("
")).unwrap();
    }
    assert!(total > 0);
}

// ---- The compare: the same inputs through the lifted HLSL on WARP ------------------------------

use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

/// Host heap slots of the check (lane C's view tables start at 256 x k).
const SLOTS: u32 = 16384;

/// The software renderer, one device for the whole check.
struct Warp {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    views: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
    /// SLOTS null raw-buffer views (not shader visible), copied over `views` before each
    /// program: no slot keeps an earlier program's view or holds no descriptor (lane H's slot 0
    /// for a "none" heap slot reads a null view, 0).
    nulls: ID3D12DescriptorHeap,
}

fn buffer_desc(size: u64, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

impl Warp {
    fn new() -> Warp {
        Self::on(false)
    }

    /// (lane G) On the card (the first hardware adapter) with `card`, else WARP. Card runs are
    /// the orchestrator's alone (`VICTORY_CARD=1`).
    fn on(card: bool) -> Warp {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter1 = if card {
                (0..)
                    .map_while(|i| f.EnumAdapters1(i).ok())
                    .find(|a| a.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0))
                    .expect("no hardware adapter")
            } else {
                f.EnumWarpAdapter().unwrap()
            };
            // The debug layer names what a list does wrong (read before it runs).
            let mut d: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut d).is_ok() {
                let d = d.unwrap();
                d.EnableDebugLayer();
            }
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let heap = |ty, n| -> ID3D12DescriptorHeap { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap() };
            let (views, samplers) = (heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS), heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 2048));
            // Heap samplers point-filtered with wrap addressing, as the console's zeroed S#s.
            let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
            for k in 0..2048 {
                let d = D3D12_SAMPLER_DESC { Filter: D3D12_FILTER_MIN_MAG_MIP_POINT, AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP, AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP, AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP, MaxAnisotropy: 1, MaxLOD: f32::MAX, ..Default::default() };
                dev.CreateSampler(&d, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: samplers.GetCPUDescriptorHandleForHeapStart().ptr + k * step });
            }
            let nulls: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: SLOTS, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }).unwrap();
            let vstep = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let null = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 1, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } } };
            for k in 0..SLOTS as usize {
                dev.CreateShaderResourceView(None, Some(&null), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: nulls.GetCPUDescriptorHandleForHeapStart().ptr + k * vstep });
            }
            Warp { dev, queue, alloc, list, fence, value: 0, views, samplers, nulls }
        }
    }

    /// A buffer the processor reads and writes directly (WARP's L0 memory), holding `bytes`.
    fn buffer(&self, bytes: &[u8], size: u64, uav: bool) -> (ID3D12Resource, *mut u8) {
        unsafe {
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            self.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(size.max(256), uav), D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::write_bytes(p as *mut u8, 0, size.max(256) as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len());
            (r, p as *mut u8)
        }
    }

    fn slot(&self, s: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let step = unsafe { self.dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { self.views.GetCPUDescriptorHandleForHeapStart() }.ptr + s as usize * step }
    }

    fn transition(&self, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: unsafe { std::mem::transmute_copy(r) }, Subresource: 0, StateBefore: from, StateAfter: to }) },
            ..Default::default()
        };
        unsafe { self.list.ResourceBarrier(&[b]) };
    }

    /// The debug layer's errors since the last call.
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

    fn wait(&mut self) -> Result<(), String> {
        unsafe {
            let closed = self.list.Close();
            let m = self.messages();
            if closed.is_err() || !m.is_empty() {
                self.alloc.Reset().unwrap();
                self.list.Reset(&self.alloc, None).unwrap();
                return Err(format!("the list is refused: {m}"));
            }
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            let start = std::time::Instant::now();
            while self.fence.GetCompletedValue() < self.value {
                if self.dev.GetDeviceRemovedReason().is_err() {
                    break;
                }
                if start.elapsed() > WAIT_LIMIT {
                    return Err(format!("the list did not finish in {} s (hung)", WAIT_LIMIT.as_secs()));
                }
                std::thread::yield_now();
            }
            self.dev.GetDeviceRemovedReason().map_err(|e| format!("device removed: {e}"))?;
            self.alloc.Reset().unwrap();
            self.list.Reset(&self.alloc, None).unwrap();
            Ok(())
        }
    }
}

/// The (layout table, dword) of each table view the lifted program reads or writes typed
/// (`amd_fmt(<view>,`, `amd_fmt_st(<view>,`).
fn typed_views(l: &shader::lift::Lifted, env: &shader::lift::Env) -> Vec<(u32, u32)> {
    let Some(rs) = env.rootsig.as_ref() else { return vec![] };
    let tables: Vec<&Vec<(shader::rootsig::Range, u32)>> = rs.params.iter().filter_map(|x| if let Param::Table { ranges, .. } = x { Some(ranges) } else { None }).collect();
    let view_tables: Vec<usize> = (0..tables.len()).filter(|&t| !tables[t].iter().all(|r| r.0 == shader::rootsig::Range::Sampler)).collect();
    l.views.iter().filter(|v| (l.hlsl.contains(&format!("amd_fmt({},", v.name)) || l.hlsl.contains(&format!("amd_fmt_st({},", v.name)))).filter_map(|v| Some((*view_tables.get(v.table)? as u32, 8 * v.index))).collect()
}

/// What the lifted program reads and writes, bound on WARP from the console side's inputs:
/// lane C's tables (remainders 0, starts 256 x k, facts per slot), each table view at its slot
/// over the same bytes as the console's descriptor, root constants with the console's user
/// register values, the root signature's static samplers. One group runs; returns each UAV's
/// contents by its console address. Err: not checkable (named).
/// `extra`: bytes of a zeroed UAV bound at u0 space899 (the mesh compare's outputs), read back
/// as address u64::MAX.
fn on_warp(w: &mut Warp, cs: &[u8], l: &shader::lift::Lifted, p: &shader::store::Program, env: &shader::lift::Env, user: &[u32], binds: &[Bind], extra: Option<u64>) -> Result<Vec<(u64, Vec<u8>)>, String> {
    // A computed heap index reads lane_c_slot, all "none" here: the lifted code reads 0 for it
    // (its `s_ != 0xffffffffu` guard), as the console reads its zeroed heap record.
    let rs = env.rootsig.as_ref().ok_or("no root signature")?;
    let base = shader::layout::table_base(p.stage).ok_or("no table base")? as usize;
    let lay = shader::layout::parse(&p.layout);
    let tables: Vec<&Vec<(shader::rootsig::Range, u32)>> = rs.params.iter().filter_map(|x| if let Param::Table { ranges, .. } = x { Some(ranges) } else { None }).collect();
    let view_tables: Vec<usize> = (0..tables.len()).filter(|&t| !tables[t].iter().all(|r| r.0 == shader::rootsig::Range::Sampler)).collect();
    let mut keep: Vec<ID3D12Resource> = vec![];
    // Every slot a null view first (the previous program's views gone).
    unsafe { w.dev.CopyDescriptorsSimple(SLOTS, w.views.GetCPUDescriptorHandleForHeapStart(), w.nulls.GetCPUDescriptorHandleForHeapStart(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let mut facts = vec![0u8; SLOTS as usize * 32];
    let mut uavs: Vec<(u64, *mut u8, usize)> = vec![];
    // The slots the program reaches: its table views, and the image helpers' slots
    // (`h_ld_<type>((lane_c_start(k) + iu), ...)`, `h_st_...`, lane H's run-time typed images).
    let mut slots: Vec<(usize, u32, String)> = l.views.iter().map(|v| (v.table, v.index, v.ty.clone())).collect();
    for (at, _) in l.hlsl.match_indices("h_") {
        let rest = &l.hlsl[at + 2..];
        let Some(rest) = rest.strip_prefix("ld_").or(rest.strip_prefix("st_")) else { continue };
        let Some((ty, args)) = rest.split_once('(') else { continue };
        if !ty.chars().all(|c| c.is_ascii_alphanumeric()) || ty.is_empty() {
            continue;
        }
        if args.starts_with("uint s") {
            continue; // the helper's own definition
        }
        let Some(x) = args.strip_prefix("(lane_c_start(") else { return Err(format!("an image helper {ty} at a computed slot (not bound yet)")) };
        let (k, i) = x.split_once(") + ").ok_or("an image helper's slot")?;
        let (k, i): (usize, u32) = (k.parse().map_err(|_| "an image helper's slot")?, i.split('u').next().unwrap_or("").parse().map_err(|_| "an image helper's slot")?);
        if !slots.iter().any(|x| x.0 == k && x.1 == i) {
            slots.push((k, i, ty.to_string()));
        }
    }
    // RW images, read back after the dispatch: (console address, texture, readback buffer, bytes).
    let mut images: Vec<Image> = vec![];
    for (table, index, ty) in &slots {
        let t = *view_tables.get(*table).ok_or("a view past the view tables")? as u32;
        let b = binds.iter().find(|b| b.table == t && b.dword == 8 * index).ok_or_else(|| format!("{ty} at table {t} position {index} has no console descriptor"))?;
        let s = 256 * *table as u32 + index;
        if s >= SLOTS {
            return Err("a view past the check's heap".into());
        }
        let f = make_view(w, b, s, ty, &mut keep, &mut uavs, &mut images)?;
        facts[32 * s as usize..32 * s as usize + 32].copy_from_slice(&f.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    }
    // Root parameters: lane C's three tables, then the game's root constants.
    let first = |idx: usize| rs.params[..idx].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum::<u32>() as usize;
    // The game's root parameters as the PC binds them: (type, register, space) and its value.
    enum Root {
        Consts(Vec<u32>),
        View(u64),
    }
    let mut consts: Vec<(D3D12_ROOT_PARAMETER_TYPE, u32, u32, Root)> = vec![];
    for r in l.registers.iter().filter(|r| !r.name.starts_with("lane_c_")) {
        match r.kind {
            // Root constants by parameter index: parameter k at b(k) space 901 (lift.rs
            // ROOT_CONSTANT_SPACE, lanes C and H).
            'b' if r.space == shader::lift::ROOT_CONSTANT_SPACE => {
                let idx = r.reg as usize;
                let Some(Param::Constants { num, .. }) = rs.params.get(idx) else { return Err(format!("{} (b{} space{}) is not root constants", r.name, r.reg, r.space)) };
                consts.push((D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, r.reg, r.space, Root::Consts((0..*num as usize).map(|j| user.get(base + first(idx) + j).copied().unwrap_or(0)).collect())));
            }
            't' | 'u' => {
                let k = rs.params.iter().position(|x| match x { Param::Srv { reg, space } => r.kind == 't' && *reg == r.reg && *space == r.space, Param::Uav { reg, space } => r.kind == 'u' && *reg == r.reg && *space == r.space, _ => false }).ok_or_else(|| format!("a game register {}{} space{} ({}) that is no root view (not bound yet)", r.kind, r.reg, r.space, r.name))?;
                let b = binds.iter().find(|b| b.table == u32::MAX && b.dword == k as u32).ok_or("a root view without its console buffer")?;
                let (res, ptr) = w.buffer(&b.bytes, b.bytes.len() as u64, b.uav);
                if b.uav {
                    uavs.push((b.addr, ptr, b.bytes.len()));
                }
                let va = unsafe { res.GetGPUVirtualAddress() };
                keep.push(res);
                consts.push((if b.uav { D3D12_ROOT_PARAMETER_TYPE_UAV } else { D3D12_ROOT_PARAMETER_TYPE_SRV }, r.reg, r.space, Root::View(va)));
            }
            'b' => {
                let (idx, num) = lay.constants.iter().find(|c| c.0 == r.reg).and_then(|&(_, idx)| match rs.params.get(idx as usize) { Some(Param::Constants { num, .. }) => Some((idx as usize, *num)), _ => None }).ok_or_else(|| format!("{} (b{}) is not root constants (not bound yet)", r.name, r.reg))?;
                consts.push((D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, r.reg, 0, Root::Consts((0..num as usize).map(|j| user.get(base + first(idx) + j).copied().unwrap_or(0)).collect())));
            }
            's' => {}
            k => return Err(format!("a game register {}{} ({}) (not bound yet)", k, r.reg, r.name)),
        }
    }
    let (rem, _) = w.buffer(&[], SLOTS as u64 * 4, false);
    let (fct, _) = w.buffer(&facts, facts.len() as u64, false);
    let starts: Vec<u8> = (0..64u32).flat_map(|k| (256 * k).to_le_bytes()).collect();
    let (stb, _) = w.buffer(&starts, 256, false);
    // lane_c_slot (t2 space900): every game slot "none" (u32::MAX), as the console side's view
    // heap holds only zeroed (unbound) descriptors.
    let (slt, _) = w.buffer(&vec![0xff; SLOTS as usize * 4], SLOTS as u64 * 4, false);
    let ext = extra.map(|n| w.buffer(&[], n, true));
    // The root signature and pipeline live until the list has run.
    let _alive = unsafe {
        let mut params = vec![
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 900 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 900 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 900 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        ];
        params.push(D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 2, RegisterSpace: 900 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL });
        params.push(D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 899 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL });
        for (ty, reg, space, v) in &consts {
            params.push(match v {
                Root::Consts(v) => D3D12_ROOT_PARAMETER { ParameterType: *ty, Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: *reg, RegisterSpace: *space, Num32BitValues: v.len() as u32 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
                Root::View(_) => D3D12_ROOT_PARAMETER { ParameterType: *ty, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: *reg, RegisterSpace: *space } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            });
        }
        let statics: Vec<D3D12_STATIC_SAMPLER_DESC> = rs
            .samplers
            .iter()
            .filter(|x| l.registers.iter().any(|r| r.kind == 's' && r.reg == x.reg && r.space == x.space))
            .map(|x| D3D12_STATIC_SAMPLER_DESC {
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
                ShaderRegister: x.reg,
                RegisterSpace: x.space,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        let flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), NumStaticSamplers: statics.len() as u32, pStaticSamplers: statics.as_ptr(), Flags: flags };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = w.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("root signature: {e}"))?;
        let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() }, ..Default::default() };
        let pso: Result<ID3D12PipelineState, _> = w.dev.CreateComputePipelineState(&pd);
        drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
        let pso = pso.map_err(|e| format!("pipeline refused: {e}"))?;
        if std::env::var_os("VICTORY_COMPARE_TRACE").is_some() {
            eprintln!("  pipeline made ({} bytes of DXIL)", cs.len());
        }
        w.list.SetDescriptorHeaps(&[Some(w.views.clone()), Some(w.samplers.clone())]);
        w.list.SetComputeRootSignature(&root);
        w.list.SetPipelineState(&pso);
        w.list.SetComputeRootShaderResourceView(0, rem.GetGPUVirtualAddress());
        w.list.SetComputeRootShaderResourceView(1, fct.GetGPUVirtualAddress());
        w.list.SetComputeRootConstantBufferView(2, stb.GetGPUVirtualAddress());
        w.list.SetComputeRootShaderResourceView(3, slt.GetGPUVirtualAddress());
        // u0 space899: the extra output, or the facts buffer as a stand-in no program declares.
        w.list.SetComputeRootUnorderedAccessView(4, ext.as_ref().map_or(fct.GetGPUVirtualAddress(), |e| e.0.GetGPUVirtualAddress()));
        for (k, (ty, _, _, v)) in consts.iter().enumerate() {
            match v {
                Root::Consts(v) => w.list.SetComputeRoot32BitConstants(5 + k as u32, v.len() as u32, v.as_ptr() as *const c_void, 0),
                Root::View(va) if *ty == D3D12_ROOT_PARAMETER_TYPE_UAV => w.list.SetComputeRootUnorderedAccessView(5 + k as u32, *va),
                Root::View(va) => w.list.SetComputeRootShaderResourceView(5 + k as u32, *va),
            }
        }
        w.list.Dispatch(1, 1, 1);
        for (_, tx, rb, _) in &images {
            w.transition(tx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: TEX as u32, Height: TEX as u32, Depth: 1, RowPitch: 16 * TEX as u32 } };
            let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot } };
            let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(tx), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            w.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        (root, pso)
    };
    w.wait()?;
    // Read while the resources are alive.
    let mut out: Vec<(u64, Vec<u8>)> = uavs.into_iter().map(|(a, p, n)| (a, unsafe { std::slice::from_raw_parts(p, n) }.to_vec())).collect();
    for (a, _, rb, n) in &images {
        unsafe {
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            out.push((*a, std::slice::from_raw_parts(p as *const u8, *n).to_vec()));
            rb.Unmap(0, None);
        }
    }
    if let (Some((_, ptr)), Some(n)) = (&ext, extra) {
        out.push((u64::MAX, unsafe { std::slice::from_raw_parts(*ptr, n as usize) }.to_vec()));
    }
    drop((rem, fct, stb, slt, ext, keep));
    Ok(out)
}

/// A readback of an RW image: (console address, texture, readback buffer, bytes).
type Image = (u64, ID3D12Resource, ID3D12Resource, usize);

/// One view of the compare's heap: slot `s` over console binding `b`, as HLSL type `ty`
/// (ByteAddressBuffer, RWByteAddressBuffer, Texture2D/3D/2DArray and their RW forms); returns
/// the facts gfx would write for it. Its resources go in `keep`, a UAV buffer's mapped bytes in
/// `uavs`, an RW image's readback in `images`.
fn make_view(w: &Warp, b: &Bind, s: u32, ty: &str, keep: &mut Vec<ID3D12Resource>, uavs: &mut Vec<(u64, *mut u8, usize)>, images: &mut Vec<Image>) -> Result<[u32; 8], String> {
    let base_ty = ty.split('<').next().unwrap_or(ty);
    let f = match base_ty {
        // The engine's typed buffer views (RGBA32F elements) and constant buffers.
        "Typed4" | "RWTyped4" | "CBuffer" if !b.texture => {
            let uav = base_ty == "RWTyped4";
            if uav != b.uav {
                return Err(format!("{ty} at slot {s} but the layout's descriptor is {}", if b.uav { "a UAV" } else { "not a UAV" }));
            }
            let size = (b.bytes.len() as u64).div_ceil(256) * 256;
            let (r, ptr) = w.buffer(&b.bytes, size, uav);
            let n = b.bytes.len() as u32 / 16;
            unsafe {
                match base_ty {
                    "CBuffer" => w.dev.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: r.GetGPUVirtualAddress(), SizeInBytes: size.min(65536) as u32 }), w.slot(s)),
                    "RWTyped4" => {
                        let d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: n, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE } } };
                        w.dev.CreateUnorderedAccessView(&r, None, Some(&d), w.slot(s));
                        uavs.push((b.addr, ptr, b.bytes.len()));
                    }
                    _ => {
                        let d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE } } };
                        w.dev.CreateShaderResourceView(&r, Some(&d), w.slot(s));
                    }
                }
            }
            keep.push(r);
            [0; 8]
        }
        "ByteAddressBuffer" | "RWByteAddressBuffer" if !b.texture => {
            let uav = base_ty.starts_with("RW");
            if uav != b.uav {
                return Err(format!("{ty} at slot {s} but the layout's descriptor is {}", if b.uav { "a UAV" } else { "not a UAV" }));
            }
            let (r, ptr) = w.buffer(&b.bytes, b.bytes.len() as u64, uav);
            let n = b.bytes.len() as u32 / 4;
            let f = unsafe {
                if uav {
                    let d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: n, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } } };
                    w.dev.CreateUnorderedAccessView(&r, None, Some(&d), w.slot(s));
                    uavs.push((b.addr, ptr, b.bytes.len()));
                    let mut t = d;
                    if b.typed {
                        (t.Format, t.Anonymous.Buffer.Flags) = (DXGI_FORMAT_R32_FLOAT, D3D12_BUFFER_UAV_FLAG_NONE);
                    }
                    gfx::uav_facts(Some(r.GetDesc()), Some(&t))
                } else {
                    let d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } } };
                    w.dev.CreateShaderResourceView(&r, Some(&d), w.slot(s));
                    let mut t = d;
                    if b.typed {
                        (t.Format, t.Anonymous.Buffer.Flags) = (DXGI_FORMAT_R32_FLOAT, D3D12_BUFFER_SRV_FLAG_NONE);
                    }
                    gfx::srv_facts(Some(r.GetDesc()), Some(&t))
                }
            };
            keep.push(r);
            f
        }
        // A 1D view: row 0 of the console's 2D texture (inferred: the console's 1D read at x
        // reads the texel a 2D read at (x, 0) does).
        "Texture1D" | "Texture2D" | "Texture3D" | "Texture2DArray" | "RWTexture2D" | "RWTexture3D" | "RWTexture2DArray" if b.texture => {
            let rw = base_ty.starts_with("RW");
            let three = base_ty.ends_with("3D");
            let array = base_ty.ends_with("Array");
            let one = base_ty.ends_with("1D");
            let rows = if one { 1 } else { TEX as u32 };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: if three { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else if one { D3D12_RESOURCE_DIMENSION_TEXTURE1D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
                Width: TEX,
                Height: rows,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: if rw { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let f = unsafe {
                let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut tx: Option<ID3D12Resource> = None;
                w.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tx).map_err(|e| format!("texture: {e}"))?;
                let tx = tx.unwrap();
                let (src, _) = w.buffer(&b.bytes, b.bytes.len() as u64, false);
                let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: TEX as u32, Height: rows, Depth: 1, RowPitch: 16 * TEX as u32 } };
                let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&src), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot } };
                let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&tx), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
                w.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                w.transition(&tx, D3D12_RESOURCE_STATE_COPY_DEST, if rw { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE });
                if rw {
                    let vd = if three {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: 1 } } }
                    } else if array {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0 } } }
                    } else {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } } }
                    };
                    w.dev.CreateUnorderedAccessView(&tx, None, Some(&vd), w.slot(s));
                    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                    let mut rb: Option<ID3D12Resource> = None;
                    w.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &buffer_desc(b.bytes.len() as u64, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).map_err(|e| format!("readback: {e}"))?;
                    images.push((b.addr, tx.clone(), rb.unwrap(), b.bytes.len()));
                    keep.push(tx);
                    keep.push(src);
                    gfx::uav_facts(Some(desc), Some(&vd))
                } else {
                    let vd = if one {
                        D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() } } }
                    } else if three {
                        D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } } }
                    } else if array {
                        D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() } } }
                    } else {
                        D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } } }
                    };
                    w.dev.CreateShaderResourceView(&tx, Some(&vd), w.slot(s));
                    keep.push(tx);
                    keep.push(src);
                    gfx::srv_facts(Some(desc), Some(&vd))
                }
            };
            f
        }
        t => return Err(format!("view type {t} over a {} descriptor (not bound yet)", if b.texture { "image" } else { "buffer" })),
    };
    Ok(f)
}

/// Bit for bit, a NaN matching any NaN.
fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

/// The compare over the scene set's compute programs (VICTORY_COMPUTE_KEYS: a list of keys, e.g.
/// the ones that lift): each program's one group through the group runner and, from the same
/// inputs, through its lifted HLSL on WARP; every UAV dword compared. Reports runs to its end,
/// compared, agrees, disagrees (the first difference), and why the others are not checkable.
#[test]
fn the_scene_sets_compute_programs_agree_on_warp() {
    let keys = scene("compute");
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    let envs = envs();
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Warp::new();
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    // Rounding apart: the console's V_RCP/V_SQRT/V_EXP/V_LOG are 1-ulp approximations (guide
    // 12.x) and filtered samples weigh with the unit's own fixed-point precision, so a program
    // whose every mismatch is within ULPS is tallied on its own, not as agreeing.
    const ULPS: u32 = 4;
    let (mut ran, mut agree, mut near, mut disagree, mut unchecked): (usize, Vec<String>, Vec<(String, String)>, Vec<(String, String)>, BTreeMap<String, Vec<String>>) = Default::default();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)).take(only.unwrap_or(usize::MAX)) {
        let mut no = |r: String| unchecked.entry(r).or_default().push(key.clone());
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into()); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let (Some((lanes, rsrc2)), Some(env)) = (blob(&p), envs.get(key)) else { no("no dispatch blob or container".into()); continue };
        let Some(nt) = env.numthreads else { no("no thread-group size".into()); continue };
        let Ok(code) = shader::isa::decode(&p.code) else { no("decode".into()); continue };
        let lds = (rsrc2 >> 15 & 0x1ff) as usize * 512;
        let lifted = shader::lift::lift_with(key, &p, env);
        let typed = lifted.as_ref().map(|l| typed_views(l, env)).unwrap_or_default();
        // The console side, as the run check does (float buffers, then integer ones).
        let mut got = None;
        for ints in [false, true] {
            let Ok((user, mem, binds)) = inputs(&p, env, (rsrc2 >> 1 & 31) as usize, ints, &typed, None) else { break };
            let Ok(waves) = group::compute_waves(rsrc2, lanes, nt, [0; 3], &user) else { break };
            match group::run_group(&code, waves, lds, mem, 2_000_000) {
                Ok(g) => {
                    got = Some((g, user, binds));
                    break;
                }
                Err(e) if ["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) => {}
                Err(_) => break,
            }
        }
        let Some((g, user, binds)) = got else { no("the group runner stops".into()); continue };
        ran += 1;
        let l = match lifted {
            Ok(l) => l,
            Err(e) => { no(format!("lift: {}", reason(&e))); continue }
        };
        let cs = match dxc.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS) {
            Ok(c) => c,
            Err(e) => { no(format!("dxc: {}", reason(e.lines().next().unwrap_or("")))); continue }
        };
        if std::env::var_os("VICTORY_COMPARE_TRACE").is_some() {
            eprintln!("on WARP: {key}");
        }
        let pc = match on_warp(&mut w, &cs, &l, &p, env, &user, &binds, None) {
            Ok(x) => x,
            Err(e) => { no(e); continue }
        };
        if pc.is_empty() {
            no("writes no UAV buffer".into());
            continue;
        }
        if one.is_some() {
            for x in env.rootsig.iter().flat_map(|r| &r.samplers) {
                eprintln!("{key}: static sampler s{} space{}: filter {:#x} address {:?} compare {} lod {}..{}", x.reg, x.space, x.filter, x.address, x.compare, x.min_lod, x.max_lod);
            }
            for b in &binds {
                eprintln!("{key}: bind table {} dword {} at {:#x} uav {} texture {} typed {}", b.table, b.dword, b.addr, b.uav, b.texture, b.typed);
            }
            for v in &l.views {
                eprintln!("{key}: view {} {} table {} index {}", v.name, v.ty, v.table, v.index);
            }
            for (addr, bytes) in &pc {
                let w: Vec<String> = bytes.chunks(4).take(8).map(|c| format!("{:08x}", u32::from_le_bytes(c.try_into().unwrap()))).collect();
                let c: Vec<String> = (0..8u64).map(|k| format!("{:08x}", g.mem.dword(addr + 4 * k).unwrap_or(0))).collect();
                eprintln!("{key}: UAV {addr:#x}
  console {}
  WARP    {}", c.join(" "), w.join(" "));
            }
        }
        // The first mismatch, how many dwords mismatch, and the widest float distance in ulps
        // (u32::MAX when a mismatch is not two same-signed floats).
        let (mut first, mut count, mut widest) = (None, 0usize, 0u32);
        for (addr, bytes) in &pc {
            for (k, c) in bytes.chunks(4).enumerate() {
                let x = u32::from_le_bytes(c.try_into().unwrap());
                let y = g.mem.dword(addr + 4 * k as u64).unwrap_or(0);
                if !same(x, y) {
                    first.get_or_insert_with(|| format!("UAV at {addr:#x} dword {k}: console {y:#010x}, WARP {x:#010x}"));
                    count += 1;
                    let finite = |v: u32| v >> 23 & 0xff != 0xff;
                    widest = widest.max(if x >> 31 == y >> 31 && finite(x) && finite(y) { x.abs_diff(y) } else { u32::MAX });
                }
            }
        }
        match first {
            None => agree.push(key.clone()),
            Some(d) if widest <= ULPS => near.push((key.clone(), format!("{d} ({count} dwords, at most {widest} ulps)"))),
            Some(d) => disagree.push((key.clone(), format!("{d} ({count} dwords{})", if widest == u32::MAX { String::new() } else { format!(", at most {widest} ulps") }))),
        }
    }
    let compared = agree.len() + near.len() + disagree.len();
    eprintln!("compute compare: runs to its end {ran}, compared {compared}, agrees {}, within {ULPS} ulps {}, disagrees {}", agree.len(), near.len(), disagree.len());
    for (k, d) in &near {
        eprintln!("  within {ULPS} ulps {k}: {d}");
    }
    for (k, d) in &disagree {
        eprintln!("  disagrees {k}: {d}");
    }
    let mut v: Vec<_> = unchecked.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(20) {
        eprintln!("  {:5}  not checkable: {r}  (e.g. {})", k.len(), k[0]);
    }
}

/// Debugging aid: VICTORY_COMPUTE_KEY's lifted HLSL written to VICTORY_HLSL_OUT.
#[test]
fn dump_one_lifted_program() {
    let (Ok(key), Ok(out)) = (std::env::var("VICTORY_COMPUTE_KEY"), std::env::var("VICTORY_HLSL_OUT")) else { return };
    let envs = envs();
    let b = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).unwrap();
    let p = shader::store::Program::from_bytes(&b).unwrap();
    let l = shader::lift::lift_with(&key, &p, &envs[&key]).unwrap();
    std::fs::write(out, &l.hlsl).unwrap();
}

/// A lifted mesh program (lane G's ms_6_6 form) as a compute shader WARP can run and read back:
/// its output section stores to `ngg_out` (u0 space899) instead: the SetMeshOutputCounts pair at
/// byte 0, vertex i's NggVertex float4 fields at 16 + (i * fields + k) * 16, primitive i's
/// indices at `tri0` + 16 i and its cull flag 12 bytes on. Returns (HLSL, vertex field names,
/// vertex and primitive array sizes).
fn mesh_as_compute(h: &str) -> Result<(String, Vec<String>, u32, u32), String> {
    let st = h.find("struct NggVertex {").ok_or("no NggVertex struct")?;
    let body = &h[st..st + h[st..].find("};").ok_or("NggVertex struct end")?];
    let mut fields = vec![];
    for line in body.lines().skip(1) {
        let t = line.trim().trim_start_matches("nointerpolation ").trim();
        if t.is_empty() {
            continue;
        }
        let rest = t.strip_prefix("float4 ").ok_or_else(|| format!("a vertex field not float4: {t}"))?;
        fields.push(rest.split_whitespace().next().unwrap_or("").to_string());
    }
    let sig_at = h.find(", out vertices NggVertex ngg_verts[").ok_or("no mesh signature")?;
    let close = sig_at + h[sig_at..].find(") {").ok_or("mesh signature end")?;
    let sig = &h[sig_at..close];
    let size = |name: &str| sig.split(name).nth(1).and_then(|x| x.split(']').next()).and_then(|x| x.parse::<u32>().ok());
    let (nv, np) = (size("ngg_verts[").ok_or("vertex array size")?, size("ngg_tris[").ok_or("primitive array size")?);
    let s = format!("{}{}", &h[..sig_at], &h[close..]).replace("[outputtopology(\"triangle\")]\n", "RWByteAddressBuffer ngg_out : register(u0, space899);\n");
    let nf = fields.len() as u32;
    let tri0 = 16 + nv * nf * 16;
    let mut out = String::new();
    for line in s.lines() {
        let t = line.trim_start();
        if let Some(a) = t.strip_prefix("SetMeshOutputCounts(") {
            out += &format!("    if (gi == 0u) ngg_out.Store2(0u, uint2({}));\n", a.strip_suffix(");").ok_or("SetMeshOutputCounts form")?);
        } else if let Some(at) = t.find("ngg_verts[gi] = ngg_v;") {
            let stores: Vec<String> = fields.iter().enumerate().map(|(k, f)| format!("ngg_out.Store4(16u + (gi * {nf}u + {k}u) * 16u, asuint(ngg_v.{f}));")).collect();
            out += &format!("    {}{{ {} }}\n", &t[..at], stores.join(" "));
        } else if let Some(a) = t.strip_prefix("ngg_tris[gi] = ") {
            out += &format!("        ngg_out.Store3({tri0}u + gi * 16u, {});\n", a.strip_suffix(';').ok_or("index form")?);
        } else if let Some(a) = t.strip_prefix("ngg_prims[gi].cull = ") {
            out += &format!("        ngg_out.Store({tri0}u + gi * 16u + 12u, ({}) ? 1u : 0u);\n", a.strip_suffix(';').ok_or("cull form")?);
        } else {
            out += line;
            out.push('\n');
        }
    }
    if ["ngg_verts", "ngg_tris", "ngg_prims", "SetMeshOutputCounts"].iter().any(|x| out.contains(x)) {
        return Err("mesh outputs written outside the output section".into());
    }
    Ok((out, fields, nv, np))
}

/// The mesh compare (lane G's two-wave frame): each scene mesh program that lifts, one group
/// (group 0, 128 threads, two 64-lane console waves) through the group runner and
/// `mesh_outputs`, and its lifted HLSL, with the output section stored to a buffer
/// (`mesh_as_compute`), on WARP from the same inputs; counts, positions, ATTR n (pN fields,
/// inferred to be export 32 + N) and primitives compared bit for bit. Reports lift, compile,
/// runs to its end, compared, agrees, within 4 ulps, disagrees.
///
/// WARP's compiler crashes the process on some very large programs, so the sweep runs in a
/// child process that journals each key (VICTORY_MESH_JOURNAL); the parent starts it again past
/// a key it died on, which is tallied "WARP crashed the process".
#[test]
fn the_scene_sets_mesh_programs_agree_on_warp() {
    let keys = scene("mesh");
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    const ULPS: u32 = 4;
    let journal = std::env::var_os("VICTORY_MESH_JOURNAL");
    if journal.is_none() && std::env::var_os("VICTORY_COMPUTE_KEY").is_none() {
        return mesh_parent(keys.len(), ULPS);
    }
    let done: std::collections::BTreeSet<String> = journal.as_ref().and_then(|j| std::fs::read_to_string(j).ok()).unwrap_or_default().lines().filter_map(|x| x.split('\t').next().map(str::to_string)).collect();
    let jot = |line: String| {
        if let Some(j) = &journal {
            use std::io::Write;
            writeln!(std::fs::OpenOptions::new().create(true).append(true).open(j).unwrap(), "{line}").unwrap();
        }
    };
    let envs = envs();
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Warp::new();
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    let (mut lifted, mut compiled, mut ran) = (0usize, 0usize, 0usize);
    let (mut agree, mut near, mut disagree, mut unchecked): (Vec<String>, Vec<(String, String)>, Vec<(String, String)>, BTreeMap<String, Vec<String>>) = Default::default();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k) && !done.contains(*k)).take(only.unwrap_or(usize::MAX)) {
        // Journal: "key\tstage reached (0 none, 1 lifted, 2 compiled, 3 ran)\tverdict\tdetail".
        let mut stage = 0;
        let mut no = |r: String, stage: u32| {
            jot(format!("{key}\t{stage}\tno\t{r}"));
            unchecked.entry(r).or_default().push(key.clone())
        };
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into(), stage); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let Some(env) = envs.get(key) else { no("no container".into(), stage); continue };
        let Some(nt) = env.numthreads else { no("no thread-group size".into(), stage); continue };
        let l = match shader::lift::lift_with(key, &p, env) {
            Ok(l) => l,
            Err(e) => { no(format!("lift: {}", reason(&e)), stage); continue }
        };
        lifted += 1;
        stage = 1;
        let (hlsl, fields, nv, np) = match mesh_as_compute(&l.hlsl) {
            Ok(x) => x,
            Err(e) => { no(format!("as compute: {e}"), stage); continue }
        };
        let cs = match dxc.compile(&hlsl, "cs_6_6", shader::lift::DXC_ARGS) {
            Ok(c) => c,
            Err(e) => { no(format!("dxc: {}", reason(e.lines().next().unwrap_or(""))), stage); continue }
        };
        compiled += 1;
        stage = 2;
        let Ok(code) = shader::isa::decode(&p.code) else { no("decode".into(), stage); continue };
        let typed = typed_views(&l, env);
        let mut got = None;
        for ints in [false, true] {
            let Ok((user, mem, binds)) = inputs(&p, env, 48, ints, &typed, None) else { break };
            let Ok(waves) = group::mesh_waves(64, nt[0] * nt[1] * nt[2], 0, &user) else { break };
            match group::run_group(&code, waves, MESH_LDS, mem, 2_000_000) {
                Ok(g) => {
                    got = Some((g, user, binds));
                    break;
                }
                Err(e) if ["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) => {}
                Err(e) => {
                    if one.is_some() {
                        eprintln!("{key}: {e}");
                    }
                    break;
                }
            }
        }
        let Some((g, user, binds)) = got else { no("the group runner stops".into(), stage); continue };
        let c = match group::mesh_outputs(&g) {
            Ok(c) => c,
            Err(e) => { no(format!("mesh outputs: {}", reason(&e)), stage); continue }
        };
        ran += 1;
        stage = 3;
        let nf = fields.len() as u64;
        let bytes = 16 + nv as u64 * nf * 16 + np as u64 * 16;
        if std::env::var_os("VICTORY_COMPARE_TRACE").is_some() {
            eprintln!("on WARP: {key}");
        }
        jot(format!("{key}\tstarted"));
        let pc = match on_warp(&mut w, &cs, &l, &p, env, &user, &binds, Some(bytes)) {
            Ok(x) => x,
            Err(e) => { no(e, stage); continue }
        };
        let out = &pc.iter().find(|x| x.0 == u64::MAX).unwrap().1;
        let word = |at: u64| u32::from_le_bytes(out[at as usize..at as usize + 4].try_into().unwrap());
        // (what, console, PC) for every compared word.
        let mut words: Vec<(String, u32, u32)> = vec![("vertex count".into(), c.verts.min(nv), word(0)), ("primitive count".into(), c.prims.min(np), word(4))];
        if (c.verts.min(nv), c.prims.min(np)) == (word(0), word(4)) {
            for (k, f) in fields.iter().enumerate() {
                let console = if f == "pos" { Some(&c.pos) } else { f.strip_prefix('p').and_then(|n| n.parse::<u32>().ok()).map(|n| c.params.get(&n)).unwrap_or(None) };
                let Some(console) = console else {
                    if f == "pos" || f.strip_prefix('p').is_some_and(|n| n.parse::<u32>().is_ok()) {
                        words.push((format!("{f} (no console export)"), 0, 1));
                    }
                    continue;
                };
                for i in 0..c.verts.min(nv) as u64 {
                    for j in 0..4u64 {
                        words.push((format!("vertex {i} {f}.{}", ["x", "y", "z", "w"][j as usize]), console[i as usize][j as usize], word(16 + (i * nf + k as u64) * 16 + 4 * j)));
                    }
                }
            }
            for (n, _) in c.params.iter().filter(|(n, _)| !fields.contains(&format!("p{n}"))) {
                words.push((format!("parameter {n} exported, no p{n} field"), 0, 1));
            }
            let tri0 = 16 + nv as u64 * nf * 16;
            for i in 0..c.prims.min(np) as u64 {
                let (ix, cull) = c.tris[i as usize];
                for j in 0..3u64 {
                    words.push((format!("primitive {i} index {j}"), ix[j as usize], word(tri0 + 16 * i + 4 * j)));
                }
                words.push((format!("primitive {i} cull"), cull as u32, word(tri0 + 16 * i + 12)));
            }
        }
        // The game's own UAV buffers too.
        for (addr, bytes) in pc.iter().filter(|x| x.0 != u64::MAX) {
            for (k, b) in bytes.chunks(4).enumerate() {
                words.push((format!("UAV at {addr:#x} dword {k}"), g.mem.dword(addr + 4 * k as u64).unwrap_or(0), u32::from_le_bytes(b.try_into().unwrap())));
            }
        }
        let (mut first, mut count, mut widest) = (None, 0usize, 0u32);
        for (what, y, x) in &words {
            if !same(*x, *y) {
                first.get_or_insert_with(|| format!("{what}: console {y:#010x}, WARP {x:#010x}"));
                count += 1;
                let finite = |v: u32| v >> 23 & 0xff != 0xff;
                widest = widest.max(if x >> 31 == y >> 31 && finite(*x) && finite(*y) && !what.contains("count") && !what.contains("primitive") { x.abs_diff(*y) } else { u32::MAX });
            }
        }
        if one.is_some() {
            eprintln!("{key}: console {} vertices {} primitives, fields {fields:?}, params {:?}", c.verts, c.prims, c.params.keys().collect::<Vec<_>>());
        }
        match first {
            None => {
                jot(format!("{key}\t3\tagree\t-"));
                agree.push(key.clone())
            }
            Some(d) if widest <= ULPS => {
                let d = format!("{d} ({count} words, at most {widest} ulps)");
                jot(format!("{key}\t3\tnear\t{d}"));
                near.push((key.clone(), d))
            }
            Some(d) => {
                let d = format!("{d} ({count} words)");
                jot(format!("{key}\t3\tdisagree\t{d}"));
                disagree.push((key.clone(), d))
            }
        }
    }
    let compared = agree.len() + near.len() + disagree.len();
    eprintln!("mesh compare over {} scene mesh programs: lift {lifted}, compile as compute {compiled}, runs to its end {ran}, compared {compared}, agrees {}, within {ULPS} ulps {}, disagrees {}", keys.len(), agree.len(), near.len(), disagree.len());
    for (k, d) in &near {
        eprintln!("  within {ULPS} ulps {k}: {d}");
    }
    for (k, d) in &disagree {
        eprintln!("  disagrees {k}: {d}");
    }
    let mut v: Vec<_> = unchecked.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(25) {
        eprintln!("  {:5}  not checkable: {r}  (e.g. {})", k.len(), k[0]);
    }
}

/// The mesh sweep's parent: runs the child (this test with VICTORY_MESH_JOURNAL) until it ends
/// cleanly, a key the child died on journaled "WARP crashed the process", then tallies.
fn mesh_parent(total: usize, ulps: u32) {
    let j = std::env::temp_dir().join(format!("victory-mesh-journal-{}.tsv", std::process::id()));
    let _ = std::fs::remove_file(&j);
    for _ in 0..200 {
        let st = std::process::Command::new(std::env::current_exe().unwrap()).args(["the_scene_sets_mesh_programs_agree_on_warp", "--exact", "--nocapture", "--test-threads=1"]).env("VICTORY_MESH_JOURNAL", &j).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().unwrap();
        if st.success() {
            break;
        }
        let text = std::fs::read_to_string(&j).unwrap_or_default();
        let Some(last) = text.lines().last().filter(|l| l.ends_with("\tstarted")) else { panic!("the mesh sweep's child failed ({st}) outside a WARP run") };
        let key = last.split('\t').next().unwrap().to_string();
        let mut f = std::fs::OpenOptions::new().append(true).open(&j).unwrap();
        use std::io::Write;
        writeln!(f, "{key}\t3\tno\tWARP crashed the process ({st})").unwrap();
    }
    let text = std::fs::read_to_string(&j).unwrap();
    let rows: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect::<Vec<_>>()).filter(|r| r.len() == 4).collect();
    let at_least = |n: &str| rows.iter().filter(|r| r[1] >= n).count();
    let of = |v: &str| rows.iter().filter(|r| r[2] == v).collect::<Vec<_>>();
    let (agree, near, disagree) = (of("agree"), of("near"), of("disagree"));
    eprintln!("mesh compare over {total} scene mesh programs: lift {}, compile as compute {}, runs to its end {}, compared {}, agrees {}, within {ulps} ulps {}, disagrees {}", at_least("1"), at_least("2"), at_least("3") , agree.len() + near.len() + disagree.len(), agree.len(), near.len(), disagree.len());
    for r in &near {
        eprintln!("  within {ulps} ulps {}: {}", r[0], r[3]);
    }
    for r in &disagree {
        eprintln!("  disagrees {}: {}", r[0], r[3]);
    }
    let mut why: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for r in of("no") {
        why.entry(r[3].to_string()).or_default().push(r[0]);
    }
    let mut v: Vec<_> = why.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(25) {
        eprintln!("  {:5}  not checkable: {r}  (e.g. {})", k.len(), k[0]);
    }
    if let Ok(out) = std::env::var("VICTORY_MESH_JOURNAL_OUT") {
        std::fs::copy(&j, out).unwrap();
    }
}

/// The DXIL resource kinds (DxilResourceProperties: kind bits 7:0, UAV bit 12) of every handle
/// a program makes from the descriptor heaps: (kind, uav).
fn heap_kinds(disassembly: &str) -> std::collections::BTreeSet<(u32, bool)> {
    let mut from_heap = std::collections::HashSet::new();
    let mut out = std::collections::BTreeSet::new();
    for l in disassembly.lines() {
        let t = l.trim();
        if t.contains("@dx.op.createHandleFromHeap(") {
            if let Some(v) = t.split(" = ").next() {
                from_heap.insert(v.to_string());
            }
        } else if let Some(at) = t.find("@dx.op.annotateHandle(") {
            let args = &t[at..];
            let Some(h) = args.split("%dx.types.Handle ").nth(1).and_then(|x| x.split(',').next()) else { continue };
            if !from_heap.contains(h.trim()) {
                continue;
            }
            let Some(n) = args.split("ResourceProperties { i32 ").nth(1).and_then(|x| x.split(',').next()).and_then(|x| x.trim().parse::<u32>().ok()) else { continue };
            out.insert((n & 0xff, n >> 12 & 1 == 1));
        }
    }
    out
}

/// The conversion engine's program `hs` (xlate) on WARP, bound by its contract (xlate
/// emit/mod.rs): user data as root constants at b0 space0 (the console's user registers, so a
/// table is its byte offset in the heap: `inputs` with `heap`), heap views at the console's
/// index (view table t's descriptor at dword d: slot 1024 (t + 1) + d / 8), root views by
/// parameter index in space 1, static samplers s<n> space0. Raw buffer views and RGBA32F 2D
/// images only: a program making any other kind of heap view is refused (not bound yet).
/// How the engine's program `dis` (its disassembly) views heap buffers, for (SRVs, UAVs): 0
/// raw, 1 typed, 2 both (which binding is which: [`engine_typed`]); and its textures, for
/// (SRVs, UAVs): the one kind of each (2D, 3D or 2D array; a program viewing textures of one
/// access as two kinds is refused); any other kind is refused (not bound yet).
fn engine_kinds(dis: &str) -> Result<(u8, u8, [&'static str; 2]), String> {
    let k = heap_kinds(dis);
    let mut tex = ["Texture2D", "Texture2D"];
    for uav in [false, true] {
        let kinds: Vec<u32> = k.iter().filter(|x| x.1 == uav && matches!(x.0, 1 | 2 | 4 | 7)).map(|x| x.0).collect();
        if uav && kinds.contains(&1) {
            return Err("a 1D UAV texture (not bound yet)".into());
        }
        tex[uav as usize] = match kinds.first() {
            _ if kinds.len() > 1 => "mixed", Some(1) => "Texture1D", Some(4) => "Texture3D", Some(7) => "Texture2DArray", _ => "Texture2D" };
    }
    let state = |uav| match (k.contains(&(10, uav)), k.contains(&(11, uav))) { (true, true) => 2, (true, false) => 1, _ => 0 };
    // 2 Texture2D, 10 TypedBuffer, 11 RawBuffer, 13 CBuffer, 14 Sampler (the heap samplers:
    // point and wrap, as zero S#s).
    if let Some(k) = k.iter().copied().find(|&(k, _)| ![1, 2, 4, 7, 10, 11, 13, 14].contains(&k)) {
        let name = ["invalid", "Texture1D", "Texture2D", "Texture2DMS", "Texture3D", "TextureCube", "Texture1DArray", "Texture2DArray", "Texture2DMSArray", "TextureCubeArray", "TypedBuffer", "RawBuffer", "StructuredBuffer", "CBuffer", "Sampler", "TBuffer", "RTAccelerationStructure"].get(k.0 as usize).copied().unwrap_or("another kind");
        return Err(format!("a heap view of DXIL resource kind {name}{} (not bound yet)", if k.1 { " UAV" } else { "" }));
    }
    Ok((state(false), state(true), tex))
}

/// The buffer bindings (layout table, dword) the engine views typed, from [`engine_kinds`]: all
/// of an access's, none, or where it views both, those the record's lifted program reads or
/// writes typed (`amd_fmt`: a `buffer_load/store_format` takes its descriptor's format, which
/// the engine reads through a typed view; inferred that the record and the container's program
/// use the same bindings so).
fn engine_typed(key: &str, p: &shader::store::Program, env: &shader::lift::Env, kinds: (u8, u8, [&str; 2])) -> Vec<(u32, u32)> {
    let lifted = if kinds.0 == 2 || kinds.1 == 2 { shader::lift::lift_with(key, p, env).ok().map(|l| typed_views(&l, env)) } else { None };
    shader::layout::parse(&p.layout).bindings.iter().filter(|b| b.dwords < 8).filter(|b| {
        let k = match b.kind { 0x300 => kinds.0, 0x303 => kinds.1, _ => 0 };
        k == 1 || k == 2 && lifted.as_ref().is_some_and(|v| v.contains(&(b.table, b.dword)))
    }).map(|b| (b.table, b.dword)).collect()
}

/// `twin`: the bytes of a mesh compute twin's output (root UAV MESH_TWIN_UAV), read back as
/// address u64::MAX.
/// Where the engine's program views textures of one access as two kinds ([`engine_kinds`]'s
/// "mixed"): each texture binding's (layout table, dword) view type as the record's lifted
/// program declares it (inferred: the container's program views them so too).
fn engine_textures(key: &str, p: &shader::store::Program, env: &shader::lift::Env, kinds: &(u8, u8, [&str; 2])) -> Result<HashMap<(u32, u32), String>, String> {
    if !kinds.2.contains(&"mixed") {
        return Ok(HashMap::new());
    }
    let l = shader::lift::lift_with(key, p, env).map_err(|_| "textures viewed as two kinds, and the record does not lift".to_string())?;
    let rs = env.rootsig.as_ref().ok_or("no root signature")?;
    let tables: Vec<&Vec<(shader::rootsig::Range, u32)>> = rs.params.iter().filter_map(|x| if let Param::Table { ranges, .. } = x { Some(ranges) } else { None }).collect();
    let view_tables: Vec<usize> = (0..tables.len()).filter(|&t| !tables[t].iter().all(|r| r.0 == shader::rootsig::Range::Sampler)).collect();
    Ok(l.views.iter().filter(|v| v.ty.contains("Texture")).filter_map(|v| Some(((*view_tables.get(v.table)? as u32, 8 * v.index), v.ty.clone()))).collect())
}

/// [`on_warp_engine`], with WARP's device lost while it runs (a call that panics: WARP reports
/// a removal late, at the next resource made) as a "device removed" error; the caller drops
/// the device and makes a new one.
fn engine_run(w: &mut Warp, hs: &xlate::emit::HostShader, user: &[u32], binds: &[Bind], twin: Option<u64>, tex: [&str; 2]) -> Result<Vec<(u64, Vec<u8>)>, String> {
    engine_run_or_draw(w, hs, user, binds, twin, tex, None)
}

/// As [`engine_run`]; with `draw` (a pixel program), `hs` is a mesh program drawn with it into a
/// DRAW x DRAW RGBA32F target (one group, `DispatchMesh(1, 1, 1)`), whose texels come back at
/// address `u64::MAX - 1`.
fn engine_run_or_draw(w: &mut Warp, hs: &xlate::emit::HostShader, user: &[u32], binds: &[Bind], twin: Option<u64>, tex: [&str; 2], draw: Option<&[u8]>) -> Result<Vec<(u64, Vec<u8>)>, String> {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_warp_engine(w, hs, user, binds, twin, tex, draw)));
    std::panic::set_hook(hook);
    r.unwrap_or_else(|p| {
        let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
        Err(format!("device removed (while it ran): {why}"))
    })
}

/// `tex`: the kind of the engine's texture views, SRV and UAV ([`engine_kinds`]).
fn on_warp_engine(w: &mut Warp, hs: &xlate::emit::HostShader, user: &[u32], binds: &[Bind], twin: Option<u64>, tex: [&str; 2], draw: Option<&[u8]>) -> Result<Vec<(u64, Vec<u8>)>, String> {
    if !hs.root_cbvs.is_empty() {
        return Err("a root CBV (not bound yet)".into());
    }
    // A device an earlier program removed (WARP reports it late): named, the caller makes a
    // new one.
    if unsafe { w.dev.GetDeviceRemovedReason() }.is_err() {
        return Err("device removed (by the program before)".into());
    }
    let mut keep: Vec<ID3D12Resource> = vec![];
    unsafe { w.dev.CopyDescriptorsSimple(SLOTS, w.views.GetCPUDescriptorHandleForHeapStart(), w.nulls.GetCPUDescriptorHandleForHeapStart(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let mut uavs: Vec<(u64, *mut u8, usize)> = vec![];
    let mut images: Vec<Image> = vec![];
    for b in binds.iter().filter(|b| b.table != u32::MAX) {
        let s = 1024 * (b.table + 1) + b.dword / 8;
        if s >= SLOTS {
            return Err("a view past the check's heap".into());
        }
        let rw = format!("RW{}", tex[1]);
        let ty = match (b.texture, b.uav, b.cbv, b.typed) {
            (true, ..) if !b.view.is_empty() => b.view.as_str(),
            (true, false, ..) if tex[0] == "mixed" => return Err("a texture the lifted record does not view, of a program viewing two kinds".into()),
            (true, true, ..) if tex[1] == "mixed" => return Err("a texture the lifted record does not view, of a program viewing two kinds".into()),
            (true, false, ..) => tex[0],
            (true, true, ..) => rw.as_str(),
            (false, _, true, _) => "CBuffer",
            (false, false, _, true) => "Typed4",
            (false, true, _, true) => "RWTyped4",
            (false, false, ..) => "ByteAddressBuffer",
            (false, true, ..) => "RWByteAddressBuffer",
        };
        make_view(w, b, s, ty, &mut keep, &mut uavs, &mut images)?;
    }
    // Root views by (parameter, kind 1 SRV / 2 UAV), as xlate's root_signature_for orders them.
    let mut views: Vec<(u8, u8)> = hs.root_srvs.iter().map(|&r| (r, 1)).chain(hs.root_uavs.iter().map(|&r| (r, 2))).collect();
    views.sort_unstable();
    views.dedup();
    let mut vas = vec![];
    let mut twin_out = None;
    // (lane G) Each title root view's bytes, for its USER_ROOT_LIMIT word.
    let mut root_bytes: Vec<(u8, u32)> = Vec::new();
    for &(slot, kind) in &views {
        // The engine's own root views: the twin's output, and the heap's buffer strides (dword
        // i the element bytes of slot i's buffer view, as its console descriptor holds them).
        if kind == 2 && slot == 245 {
            let n = twin.ok_or("a twin's output without its size")?;
            let (res, ptr) = w.buffer(&[], n, true);
            twin_out = Some((ptr, n));
            vas.push(unsafe { res.GetGPUVirtualAddress() });
            keep.push(res);
            continue;
        }
        // The remainder table: every view here starts at its console address (0 bytes early).
        if kind == 1 && slot == xlate::emit::SLOT_REMAINDERS {
            let bytes = vec![0u8; xlate::emit::SLOT_STRIDES_COUNT as usize * 4];
            let (res, _) = w.buffer(&bytes, bytes.len() as u64, false);
            vas.push(unsafe { res.GetGPUVirtualAddress() });
            keep.push(res);
            continue;
        }
        if kind == 1 && slot == xlate::emit::SLOT_STRIDES {
            let remap = REMAP_TABLE.load(std::sync::atomic::Ordering::Relaxed);
            let n = if remap { xlate::emit::SLOT_REMAP_TWIN_BYTES as usize / 4 } else { xlate::emit::SLOT_STRIDES_COUNT as usize };
            let mut t = vec![0u32; n];
            if remap {
                // (the remap run, then the twins': index i reads heap slot i, or the last null one)
                let count = xlate::emit::SLOT_STRIDES_COUNT as usize;
                let at = xlate::emit::SLOT_REMAP as usize / 4;
                // As gfx's (engine.rs): a slot with no view remaps to a Texture2D null view in
                // the plain run and to a raw null view in the twin run (the heap's last two slots).
                let made: std::collections::BTreeSet<u32> = binds.iter().filter(|b| b.table != u32::MAX).map(|b| 1024 * (b.table + 1) + b.dword / 8).collect();
                for i in 0..2 * count {
                    let s = (i % count) as u32;
                    t[at + i] = if made.contains(&s) { s } else if i < count { SLOTS - 1 } else { SLOTS - 2 };
                }
                let tex2d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } } };
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() } } };
                unsafe {
                    w.dev.CreateShaderResourceView(None, Some(&tex2d), w.slot(SLOTS - 1));
                    w.dev.CreateShaderResourceView(None, Some(&raw), w.slot(SLOTS - 2));
                }
            }
            for b in binds.iter().filter(|b| b.table != u32::MAX && !b.texture) {
                if let Some(x) = t.get_mut((1024 * (b.table + 1) + b.dword / 8) as usize) {
                    *x = b.stride;
                }
            }
            let bytes: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
            let (res, _) = w.buffer(&bytes, bytes.len() as u64, false);
            vas.push(unsafe { res.GetGPUVirtualAddress() });
            keep.push(res);
            continue;
        }
        let b = binds.iter().find(|b| b.table == u32::MAX && b.dword == slot as u32).ok_or("a root view without its console buffer")?;
        root_bytes.push((slot, b.bytes.len() as u32));
        let (res, ptr) = w.buffer(&b.bytes, b.bytes.len() as u64, kind == 2);
        if kind == 2 {
            uavs.push((b.addr, ptr, b.bytes.len()));
        }
        vas.push(unsafe { res.GetGPUVirtualAddress() });
        keep.push(res);
    }
    let n_user = hs.user_data_dwords().max(1);
    let mut consts: Vec<u32> = (0..n_user as usize).map(|i| user.get(i).copied().unwrap_or(0)).collect();
    for u in hs.user_data.iter().filter(|u| u.root == xlate::native::RootType::Other(xlate::emit::USER_ROOT_LIMIT)) {
        if let (Some(&(_, n)), Some(x)) = (root_bytes.iter().find(|r| r.0 == u.slot), consts.get_mut(u.index as usize)) {
            let force = LIMIT_FORCE.load(std::sync::atomic::Ordering::Relaxed);
            *x = if force == u32::MAX { n } else { force };
        }
    }
    let _alive = unsafe {
        let mut params = vec![D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: xlate::emit::USER_DATA_SPACE, Num32BitValues: n_user } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL }];
        for &(slot, kind) in &views {
            params.push(D3D12_ROOT_PARAMETER { ParameterType: if kind == 2 { D3D12_ROOT_PARAMETER_TYPE_UAV } else { D3D12_ROOT_PARAMETER_TYPE_SRV }, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: slot as u32, RegisterSpace: xlate::emit::ROOT_CBV_SPACE } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL });
        }
        let statics: Vec<D3D12_STATIC_SAMPLER_DESC> = hs
            .static_samplers
            .iter()
            .enumerate()
            .map(|(n, d)| D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(d.filter_for_host(false) as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(d.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(d.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(d.address[2] as i32),
                MipLODBias: d.mip_lod_bias,
                MaxAnisotropy: d.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(d.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(d.border as i32),
                MinLOD: d.min_lod,
                MaxLOD: d.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: xlate::emit::SAMPLER_SPACE,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        let flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), NumStaticSamplers: statics.len() as u32, pStaticSamplers: statics.as_ptr(), Flags: flags };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = w.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("root signature: {e}"))?;
        // (lane G) the mesh program drawn: the same bindings as graphics root parameters
        if let Some(ps) = draw {
            let pso = mesh_pso(&w.dev, &root, &hs.dxil, ps)?;
            if PSO_ONLY.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(vec![]);
            }
            let texels = draw_target(w, &root, &pso, |l| {
                l.SetGraphicsRoot32BitConstants(0, n_user, consts.as_ptr() as *const c_void, 0);
                for (k, (&(_, kind), va)) in views.iter().zip(&vas).enumerate() {
                    if kind == 2 {
                        l.SetGraphicsRootUnorderedAccessView(1 + k as u32, *va);
                    } else {
                        l.SetGraphicsRootShaderResourceView(1 + k as u32, *va);
                    }
                }
            })?;
            drop(keep);
            return Ok(vec![(u64::MAX - 1, texels)]);
        }
        let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: hs.dxil.as_ptr() as *const c_void, BytecodeLength: hs.dxil.len() }, ..Default::default() };
        let pso: Result<ID3D12PipelineState, _> = w.dev.CreateComputePipelineState(&pd);
        drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
        let pso = pso.map_err(|e| format!("pipeline refused: {e}"))?;
        w.list.SetDescriptorHeaps(&[Some(w.views.clone()), Some(w.samplers.clone())]);
        w.list.SetComputeRootSignature(&root);
        w.list.SetPipelineState(&pso);
        w.list.SetComputeRoot32BitConstants(0, n_user, consts.as_ptr() as *const c_void, 0);
        for (k, (&(_, kind), va)) in views.iter().zip(&vas).enumerate() {
            if kind == 2 {
                w.list.SetComputeRootUnorderedAccessView(1 + k as u32, *va);
            } else {
                w.list.SetComputeRootShaderResourceView(1 + k as u32, *va);
            }
        }
        w.list.Dispatch(1, 1, 1);
        for (_, tx, rb, _) in &images {
            w.transition(tx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: TEX as u32, Height: TEX as u32, Depth: 1, RowPitch: 16 * TEX as u32 } };
            let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot } };
            let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(tx), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            w.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        (root, pso)
    };
    w.wait()?;
    let mut out: Vec<(u64, Vec<u8>)> = uavs.into_iter().map(|(a, p, n)| (a, unsafe { std::slice::from_raw_parts(p, n) }.to_vec())).collect();
    for (a, _, rb, n) in &images {
        unsafe {
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            out.push((*a, std::slice::from_raw_parts(p as *const u8, *n).to_vec()));
            rb.Unmap(0, None);
        }
    }
    if let Some((ptr, n)) = twin_out {
        out.push((u64::MAX, unsafe { std::slice::from_raw_parts(ptr, n as usize) }.to_vec()));
    }
    drop(keep);
    Ok(out)
}

/// The container's own compute program (what the engine translates), from its DXIL part: its
/// code, launch word (COMPUTE_PGM_RSRC2), wave size and user-data layout are its own.
fn container_program(container: &[u8]) -> Option<xlate::native::NativeProgram> {
    let c = xlate::Container::parse(container).ok()?;
    let part = c.part(xlate::FourCC::DXIL)?;
    xlate::native::native_programs(part.data).ok()?.into_iter().find(|n| n.stage == xlate::native::HwStage::Cs)
}

/// The container program's user registers: the record's (`user`, laid out by the root
/// signature, `inputs`) with each root parameter moved to where the container's own layout
/// puts it (RootParam::user_data, its dwords from the parameter's first).
fn container_user(user: &[u32], n: usize, rs: &shader::rootsig::RootSig, base: usize, layout: &[xlate::native::RootParam]) -> Vec<u32> {
    let first = |idx: usize| rs.params.get(..idx).map(|p| p.iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum::<u32>() as usize);
    let mut out = vec![0u32; n.max(user.len())];
    out[..user.len()].copy_from_slice(user);
    for rp in layout {
        // A slot past the root signature's parameters: left as the record has it.
        let Some(from) = first(rp.slot as usize).map(|f| base + f) else { continue };
        for j in 0..rp.sgprs as usize {
            if let (Some(&v), Some(o)) = (user.get(from + j), out.get_mut(rp.user_data as usize + j)) {
                *o = v;
            }
        }
    }
    out.truncate(n);
    out
}

/// Each UAV dword of `pc` against the console memory `mem`: (first mismatch, mismatches,
/// widest ulp distance; u32::MAX when not two same-signed finite floats).
fn compare_uavs(pc: &[(u64, Vec<u8>)], mem: &Memory) -> (Option<String>, usize, u32) {
    let (mut first, mut count, mut widest) = (None, 0usize, 0u32);
    for (addr, bytes) in pc {
        for (k, c) in bytes.chunks(4).enumerate() {
            let x = u32::from_le_bytes(c.try_into().unwrap());
            let y = mem.dword(addr + 4 * k as u64).unwrap_or(0);
            if !same(x, y) {
                first.get_or_insert_with(|| format!("UAV at {addr:#x} dword {k}: console {y:#010x}, PC {x:#010x}"));
                count += 1;
                let finite = |v: u32| v >> 23 & 0xff != 0xff;
                widest = widest.max(if x >> 31 == y >> 31 && finite(x) && finite(y) { x.abs_diff(y) } else { u32::MAX });
            }
        }
    }
    (first, count, widest)
}

/// The proof job's compute half: the conversion engine's DXIL (xlate::emit::translate of the
/// program's container, the engine cache's own input) for the compute compare's keys, on WARP
/// by the engine's binding contract, against the reference executor from the same inputs.
/// The reference runs the stored record's code (the program the game runs); the engine's output
/// matched it, not the container's own compute program, wherever the two differ (8 of 8 in the
/// first run). The container's program runs too, to count where it gives the same outputs. Reports: translated, runs to its
/// end, compared, agrees, within 4 ulps, disagrees; container code equal to the record's, and
/// same outputs.
#[test]
fn the_engines_compute_programs_agree_with_the_reference() {
    let keys = scene("compute");
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    const ULPS: u32 = 4;
    let dir = host::paths::cache_dir().join("shader");
    let layout_hash: HashMap<String, String> = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Some((f.first()?.to_string(), f.get(6)?.to_string()))
    }).collect();
    let envs = envs();
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Some(Warp::new());
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    let (mut translated, mut ran, mut same_code, mut same_out, mut both) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut out_differ: Vec<String> = vec![];
    // Where the container program's entry differs from the record's: launch word, wave size,
    // thread group, user-data layout.
    let mut entry_diffs = [0usize; 4];
    // (c): the engine agrees with the record's run; the keys whose record program stops.
    let mut with_either = 0usize;
    let mut record_stops: Vec<String> = vec![];
    let (mut agree, mut near, mut disagree, mut unchecked): (Vec<String>, Vec<(String, String)>, Vec<(String, String)>, BTreeMap<String, Vec<String>>) = Default::default();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)) {
        let mut no = |r: String| unchecked.entry(r).or_default().push(key.clone());
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into()); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let (Some((lanes, rsrc2)), Some(env)) = (blob(&p), envs.get(key)) else { no("no dispatch blob or container".into()); continue };
        let Some(nt) = env.numthreads else { no("no thread-group size".into()); continue };
        let Some(container) = layout_hash.get(key).and_then(|h| std::fs::read(dir.join("containers").join(format!("{h}.dxbc"))).ok()) else { no("no container file".into()); continue };
        let hs = match xlate::emit::translate(&container) {
            Ok(h) => h,
            Err(e) => { no(format!("engine: {}", reason(&e.to_string()))); continue }
        };
        translated += 1;
        let kinds = match dxc.disassemble(&hs.dxil).map_err(|e| format!("disassembly: {e}")).and_then(|d| engine_kinds(&d)) {
            Ok(k) => k,
            Err(e) => { no(e); continue }
        };
        // The buffer bindings the engine views typed: their console descriptors typed too.
        let typed = engine_typed(key, &p, env, kinds);
        let Some(cprog) = container_program(&container) else { no("no compute code in the container".into()); continue };
        let xlate::native::StageIo::Cs(cio) = cprog.io else { no("the container's compute program has no dispatch settings".into()); continue };
        let ccode = cprog.code.clone();
        // The container's used-resource strides, by (layout table, dword): a parameter's table
        // index is its place among the root signature's tables.
        let strides: Vec<((u32, u32), u32)> = {
            let rs = env.rootsig.as_ref().unwrap();
            cprog.used.iter().filter(|u| u.root == xlate::native::RootType::Table && u.stride > 0).filter_map(|u| {
                let t = rs.params.get(..u.slot as usize)?.iter().filter(|x| matches!(x, Param::Table { .. })).count() as u32;
                Some(((t, u.table_offset_dwords), u.stride))
            }).collect()
        };
        if one.is_some() {
            eprintln!("{key}: used {:?}", cprog.used.iter().map(|u| (u.kind, u.root, u.slot, u.table_offset_dwords, u.lower_bound, u.stride, u.dwords)).collect::<Vec<_>>());
        }
        let codes_equal = ccode == p.code;
        // The two programs' entries: launch word, wave size, thread group, user-data layout.
        let rs = env.rootsig.as_ref().unwrap();
        let base = shader::layout::table_base(p.stage).unwrap_or(0) as usize;
        let record_layout: Vec<(u8, u32)> = {
            let first = |idx: usize| rs.params[..idx].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum::<u32>();
            (0..rs.params.len()).map(|k| (k as u8, base as u32 + first(k))).collect()
        };
        let layout_moves = cprog.layout.iter().filter(|rp| record_layout.get(rp.slot as usize).is_some_and(|&(_, at)| at != rp.user_data as u32)).count();
        entry_diffs[0] += (cio.rsrc2 != rsrc2) as usize;
        entry_diffs[1] += (cprog.wave64 != (lanes == 64)) as usize;
        entry_diffs[2] += (cio.threads != nt) as usize;
        entry_diffs[3] += (layout_moves > 0) as usize;
        if one.is_some() {
            eprintln!("{key}: record rsrc2 {rsrc2:#x} wave {lanes} threads {nt:?}; container rsrc2 {:#x} wave {} threads {:?}, layout {:?}", cio.rsrc2, if cprog.wave64 { 64 } else { 32 }, cio.threads, cprog.layout.iter().map(|r| (r.slot, r.user_data, r.sgprs)).collect::<Vec<_>>());
        }
        same_code += codes_equal as usize;
        let (Ok(code), Ok(rcode)) = (shader::isa::decode(&ccode), shader::isa::decode(&p.code)) else { no("decode".into()); continue };
        let lds = (rsrc2 >> 15 & 0x1ff) as usize * 512;
        let (cwave, clds) = (if cprog.wave64 { 64 } else { 32 }, (cio.rsrc2 >> 15 & 0x1ff) as usize * 512);
        // The container's program (what the engine translates) from its own entry: launch
        // word, wave size, thread group, user data by its layout.
        let (mut got, mut why) = (None, String::new());
        for ints in [false, true] {
            let (user, mem, binds) = match inputs(&p, env, (rsrc2 >> 1 & 31) as usize, ints, &typed, Some(&strides)) {
                Ok(x) => x,
                Err(e) => { why = format!("inputs: {e}"); break }
            };
            let cuser = container_user(&user, (cio.rsrc2 >> 1 & 31) as usize, rs, base, &cprog.layout);
            let waves = match group::compute_waves(cio.rsrc2, cwave, cio.threads, [0; 3], &cuser) {
                Ok(w) => w,
                Err(e) => { why = format!("launch: {e}"); break }
            };
            match group::run_group(&code, waves, clds, mem.clone(), 2_000_000) {
                Ok(g) => {
                    got = Some((g, user, cuser, binds, mem));
                    break;
                }
                Err(e) => {
                    why = e.clone();
                    if !["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) {
                        break;
                    }
                }
            }
        }
        let Some((g, user, cuser, binds, mem0)) = got else { no(format!("the group runner stops on the container's program: {}", reason(&why))); continue };
        ran += 1;
        if std::env::var_os("VICTORY_COMPARE_TRACE").is_some() {
            eprintln!("engine on WARP: {key}");
        }
        let mut binds = binds;
        match engine_textures(key, &p, env, &kinds) {
            Ok(m) => binds.iter_mut().filter(|b| b.texture).for_each(|b| b.view = m.get(&(b.table, b.dword)).cloned().unwrap_or_default()),
            Err(e) => { no(e); continue }
        }
        let pc = match engine_run(w.as_mut().unwrap(), &hs, &cuser, &binds, None, kinds.2) {
            Ok(x) => x,
            Err(e) => {
                // A program that loses WARP's device: named, and a new device for the rest.
                if e.contains("device removed") {
                    // The old device dropped first: D3D12 gives a live one back.
                    w = None;
                    w = Some(Warp::new());
                    no(format!("removes WARP's device ({})", reason(&e)));
                } else {
                    no(reason(&e));
                }
                continue;
            }
        };
        if one.is_some() {
            for b in &binds {
                eprintln!("{key}: bind table {} dword {} at {:#x} uav {} texture {} typed {} cbv {}", b.table, b.dword, b.addr, b.uav, b.texture, b.typed, b.cbv);
            }
            eprintln!("{key}: root srvs {:?} uavs {:?} cbvs {:?}, user data {:?}", hs.root_srvs, hs.root_uavs, hs.root_cbvs, hs.user_data);
        }
        if pc.is_empty() {
            no("writes no UAV buffer".into());
            continue;
        }
        // (a) the engine against the container's program.
        let (first, count, widest) = compare_uavs(&pc, &g.mem);
        match first {
            None => agree.push(key.clone()),
            Some(d) if widest <= ULPS => near.push((key.clone(), format!("{d} ({count} dwords, at most {widest} ulps)"))),
            Some(d) => disagree.push((key.clone(), format!("{d} ({count} dwords{})", if widest == u32::MAX { String::new() } else { format!(", at most {widest} ulps") }))),
        }
        // (b) the container's program against the record's, and (c) the engine against the
        // record's, from the same inputs (the record's own entry).
        match group::compute_waves(rsrc2, lanes, nt, [0; 3], &user).and_then(|wv| group::run_group(&rcode, wv, lds, mem0, 2_000_000)) {
            Ok(gr) => {
                both += 1;
                let container: Vec<(u64, Vec<u8>)> = pc.iter().map(|(a, b)| (*a, (0..b.len() / 4).flat_map(|k| g.mem.dword(a + 4 * k as u64).unwrap_or(0).to_le_bytes()).collect())).collect();
                match compare_uavs(&container, &gr.mem).0 {
                    None => same_out += 1,
                    Some(d) => out_differ.push(format!("{key} ({})", d.replace("console", "record").replace("PC", "container"))),
                }
                with_either += compare_uavs(&pc, &gr.mem).0.is_none() as usize;
            }
            Err(e) => record_stops.push(format!("{key} ({})", reason(&e))),
        }
    }
    let compared = agree.len() + near.len() + disagree.len();
    eprintln!("engine compute compare over {} keys: translated {translated}, the container's program runs to its end {ran}, compared {compared}", keys.len());
    eprintln!("  (a) engine against the container's program: agrees {}, within {ULPS} ulps {}, disagrees {}", agree.len(), near.len(), disagree.len());
    eprintln!("  (b) container's program against the record's: same outputs {same_out} of {both} (the record's program stopped in {})", record_stops.len());
    eprintln!("  (c) engine against the record's program: agrees {with_either} of {both}");
    eprintln!("  container code equal to the stored record's: {same_code} of {translated}; the container's entry differs from the record's in: launch word {}, wave size {}, thread group {}, user-data layout {}", entry_diffs[0], entry_diffs[1], entry_diffs[2], entry_diffs[3]);
    for d in &out_differ {
        eprintln!("  container and record outputs differ: {d}");
    }
    for d in &record_stops {
        eprintln!("  the record's program stops: {d}");
    }
    for (k, d) in &near {
        eprintln!("  within {ULPS} ulps {k}: {d}");
    }
    for (k, d) in &disagree {
        eprintln!("  disagrees {k}: {d}");
    }
    let mut v: Vec<_> = unchecked.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(25) {
        eprintln!("  {:5}  not checkable: {r}  (e.g. {})", k.len(), k[0]);
    }
}

/// Debugging aid: VICTORY_COMPUTE_KEY's stored record code against its container's native
/// programs (lengths, first differing byte, the decoded instruction counts).
#[test]
fn record_and_container_code_side_by_side() {
    let Ok(key) = std::env::var("VICTORY_COMPUTE_KEY") else { return };
    let dir = host::paths::cache_dir().join("shader");
    let h = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().find(|l| l.starts_with(&key)).unwrap().split('\t').nth(6).unwrap().to_string();
    let container = std::fs::read(dir.join("containers").join(format!("{h}.dxbc"))).unwrap();
    let p = shader::store::Program::from_bytes(&std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).unwrap()).unwrap();
    let c = xlate::Container::parse(&container).unwrap();
    let progs = xlate::native::native_programs(c.part(xlate::FourCC::DXIL).unwrap().data).unwrap();
    eprintln!("record: {} bytes, {} instructions", p.code.len(), shader::isa::decode(&p.code).map(|c| c.len()).unwrap_or(0));
    let names = |c: &[u8]| shader::isa::decode(c).map(|v| v.iter().map(|i| format!("{:#x} {} {:08x?}", i.off, i.name().unwrap_or("?"), i.w)).collect::<Vec<_>>()).unwrap_or_default();
    if std::env::var_os("VICTORY_LIST").is_some() {
        eprintln!("record:
  {}", names(&p.code).join("
  "));
        for n in &progs {
            eprintln!("container {:?}:
  {}", n.stage, names(&n.code).join("
  "));
        }
    }
    for n in &progs {
        let first = n.code.iter().zip(&p.code).position(|(a, b)| a != b);
        eprintln!("container {:?}: {} bytes, {} instructions, first differing byte {first:?}, record is a prefix: {}", n.stage, n.code.len(), shader::isa::decode(&n.code).map(|c| c.len()).unwrap_or(0), n.code.starts_with(&p.code) || p.code.starts_with(&n.code));
    }
}

/// Debugging aid: VICTORY_COMPUTE_KEY's mesh compute twin (xlate) layout and bindings.
#[test]
fn mesh_twin_layout_of_one_program() {
    let Ok(key) = std::env::var("VICTORY_COMPUTE_KEY") else { return };
    let dir = host::paths::cache_dir().join("shader");
    let h = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().find(|l| l.starts_with(&key)).unwrap().split('\t').nth(6).unwrap().to_string();
    let container = std::fs::read(dir.join("containers").join(format!("{h}.dxbc"))).unwrap();
    match xlate::emit::translate_mesh_as_compute(&container) {
        Ok((hs, lay)) => eprintln!("{key}: rows {:?} max {} / {}; user data {:?}; root uavs {:?} srvs {:?}", lay.rows, lay.max_vertices, lay.max_primitives, hs.user_data, hs.root_uavs, hs.root_srvs),
        Err(e) => eprintln!("{key}: {e}"),
    }
    let c = xlate::Container::parse(&container).unwrap();
    for n in xlate::native::native_programs(c.part(xlate::FourCC::DXIL).unwrap().data).unwrap() {
        eprintln!("{key}: native {:?} wave64 {} layout {:?} io {:?}", n.stage, n.wave64, n.layout.iter().map(|r| (r.slot, r.user_data, r.sgprs)).collect::<Vec<_>>(), match &n.io { xlate::native::StageIo::Ms(m) => format!("{m:?}"), _ => String::new() });
    }
}

/// The proof job's mesh half: each scene mesh program's container translated as its compute
/// twin (xlate `translate_mesh_as_compute`, lane G), on WARP by the engine's binding contract,
/// against the reference executor's run of the container's own mesh program (one group, group
/// 0, its 64-lane waves to each barrier, `group::mesh_outputs`), and of the stored record's.
/// Compared: every vertex below the console's GS-alloc count (position, and each further output
/// row as ATTR n, n its place among the non-position rows: inferred, lane G's rows are the
/// signature registers in order), every primitive below its count (three indices, cull flag),
/// and every primitive above it culled (the engine declares its maxima and culls first). Counts
/// by stage: (a) engine against the container's program, (b) container against record.
#[test]
fn the_engines_mesh_programs_agree_with_the_reference() {
    let keys = scene("mesh");
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    const ULPS: u32 = 4;
    let dir = host::paths::cache_dir().join("shader");
    let layout_hash: HashMap<String, String> = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Some((f.first()?.to_string(), f.get(6)?.to_string()))
    }).collect();
    let envs = envs();
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Some(Warp::new());
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    let (mut translated, mut ran, mut both, mut same_out, mut half_rows) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut record_stops, mut record_differ): (BTreeMap<String, usize>, BTreeMap<String, Vec<String>>) = Default::default();
    let (mut agree, mut near, mut disagree, mut unchecked): (Vec<String>, Vec<(String, String)>, Vec<(String, String)>, BTreeMap<String, Vec<String>>) = Default::default();
    let (mut drawn, mut drawn_differ): (Vec<String>, Vec<String>) = Default::default();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)).take(only.unwrap_or(usize::MAX)) {
        let mut no = |r: String| unchecked.entry(r).or_default().push(key.clone());
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into()); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let Some(env) = envs.get(key) else { no("no container".into()); continue };
        let Some(container) = layout_hash.get(key).and_then(|h| std::fs::read(dir.join("containers").join(format!("{h}.dxbc"))).ok()) else { no("no container file".into()); continue };
        let (hs, lay) = match xlate::emit::translate_mesh_as_compute(&container) {
            Ok(x) => x,
            Err(e) => { no(format!("engine: {}", reason(&e.to_string()))); continue }
        };
        translated += 1;
        let kinds = match dxc.disassemble(&hs.dxil).map_err(|e| format!("disassembly: {e}")).and_then(|d| engine_kinds(&d)) {
            Ok(k) => k,
            Err(e) => { no(e); continue }
        };
        let typed = engine_typed(key, &p, env, kinds);
        let cprog = xlate::Container::parse(&container).ok().and_then(|c| xlate::native::native_programs(c.part(xlate::FourCC::DXIL)?.data).ok()).and_then(|v| v.into_iter().find(|n| n.stage == xlate::native::HwStage::Ms));
        let Some(cprog) = cprog else { no("no mesh program in the container".into()); continue };
        let xlate::native::StageIo::Ms(mio) = &cprog.io else { no("the container's mesh program has no settings".into()); continue };
        let strides: Vec<((u32, u32), u32)> = {
            let rs = env.rootsig.as_ref().unwrap();
            cprog.used.iter().filter(|u| u.root == xlate::native::RootType::Table && u.stride > 0).filter_map(|u| {
                let t = rs.params.get(..u.slot as usize)?.iter().filter(|x| matches!(x, Param::Table { .. })).count() as u32;
                Some(((t, u.table_offset_dwords), u.stride))
            }).collect()
        };
        let (Ok(code), Ok(rcode)) = (shader::isa::decode(&cprog.code), shader::isa::decode(&p.code)) else { no("decode".into()); continue };
        let lanes = if cprog.wave64 { 64 } else { 32 };
        let (mut got, mut why) = (None, String::new());
        for ints in [false, true] {
            let (user, mem, binds) = match inputs(&p, env, 48, ints, &typed, Some(&strides)) {
                Ok(x) => x,
                Err(e) => { why = format!("inputs: {e}"); break }
            };
            let waves = match group::mesh_waves(lanes, mio.threads, 0, &user) {
                Ok(w) => w,
                Err(e) => { why = format!("launch: {e}"); break }
            };
            match group::run_group(&code, waves, MESH_LDS, mem.clone(), 2_000_000).and_then(|g| group::mesh_outputs(&g).map(|o| (g, o))) {
                Ok(g) => {
                    got = Some((g, user, binds, mem));
                    break;
                }
                Err(e) => {
                    why = e.clone();
                    if !["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) {
                        break;
                    }
                }
            }
        }
        if got.is_none() && one.is_some() {
            eprintln!("{key}: {why}");
        }
        let Some(((_, c), user, binds, mem0)) = got else { no(format!("the group runner stops on the container's program: {}", reason(&why))); continue };
        ran += 1;
        // User data dword i is SGPR 8 + i in a mesh program (xlate HwStage::user_sgpr).
        let udata: Vec<u32> = user.iter().skip(8).copied().collect();
        // The twin's rows per vertex: the highest signature row + 1 (xlate twin_store).
        let rows = lay.rows.iter().map(|r| r.2 as u64 + 1).max().unwrap_or(0);
        let tri0 = 16 + lay.max_vertices as u64 * rows * 16;
        let bytes = tri0 + lay.max_primitives as u64 * 16;
        if std::env::var_os("VICTORY_COMPARE_TRACE").is_some() {
            eprintln!("engine mesh on WARP: {key}");
        }
        let mut binds = binds;
        match engine_textures(key, &p, env, &kinds) {
            Ok(m) => binds.iter_mut().filter(|b| b.texture).for_each(|b| b.view = m.get(&(b.table, b.dword)).cloned().unwrap_or_default()),
            Err(e) => { no(e); continue }
        }
        let pc = match engine_run(w.as_mut().unwrap(), &hs, &udata, &binds, Some(bytes), kinds.2) {
            Ok(x) => x,
            Err(e) => {
                // A program that loses WARP's device: named, and a new device for the rest.
                if e.contains("device removed") {
                    // The old device dropped first: D3D12 gives a live one back.
                    w = None;
                    w = Some(Warp::new());
                    no(format!("removes WARP's device ({})", reason(&e)));
                } else {
                    no(reason(&e));
                }
                continue;
            }
        };
        let out = &pc.iter().find(|x| x.0 == u64::MAX).unwrap().1;
        let word = |at: u64| u32::from_le_bytes(out[at as usize..at as usize + 4].try_into().unwrap());
        let mut words: Vec<(String, u32, u32)> = vec![];
        if c.verts > lay.max_vertices || c.prims > lay.max_primitives {
            no("the console's counts are above the engine's maxima".into());
            continue;
        }
        // Each console export to its signature row: the position (pos0) to SV_POSITION's row,
        // `exp param<n>` to its MeshIo row (per-vertex only: param bit 7 clear). 16-bit rows
        // (fp16) are set aside and counted: how the twin stores them is lane G's to say.
        let mut sources: Vec<(u32, String, &Vec<[u32; 4]>)> = vec![];
        if let Some(r) = lay.rows.iter().find(|r| r.0 == "SV_POSITION") {
            sources.push((r.2, "SV_POSITION".into(), &c.pos));
        }
        // (lane G) A 16-bit row: the twin holds each half as its 32-bit float (legacyF16ToF32)
        // at the row and column the signature gives it. The console's dword: channel c in dword
        // c, low half; with `pack2` channel c in dword c / 2 (odd channels high), and the next
        // signature row's channels from dwords 2 and 3.
        let mut halves: Vec<(u32, String, Vec<[u32; 4]>)> = vec![];
        for o in mio.outputs.iter().filter(|o| o.param & 0x80 == 0) {
            match c.params.get(&(o.param as u32)) {
                Some(v) if !o.fp16 => sources.push((o.row as u32, format!("param {}", o.param), v)),
                Some(v) => {
                    // (the second row of a `pack2` pair is the next 16-bit signature row no
                    // entry names, not always row + 1: set aside, counted)
                    half_rows += o.pack2 as usize;
                    for r in 0..1 {
                        let decoded: Vec<[u32; 4]> = v
                            .iter()
                            .map(|d| {
                                std::array::from_fn(|ch| {
                                    let (dw, hi) = if o.pack2 { (2 * r + ch / 2, ch & 1) } else { (ch, 0) };
                                    half_to_f32((d[dw] >> (16 * hi)) as u16)
                                })
                            })
                            .collect();
                        halves.push((o.row as u32 + r as u32, format!("param {} (16-bit, row +{r})", o.param), decoded));
                    }
                }
                None => half_rows += 1,
            }
        }
        for (k, what, v) in &halves {
            sources.push((*k, what.clone(), v));
        }
        for (k, what, console) in &sources {
            for i in 0..c.verts as u64 {
                for j in 0..4u64 {
                    words.push((format!("vertex {i} {what} row {k}.{}", ["x", "y", "z", "w"][j as usize]), console[i as usize][j as usize], word(16 + (i * rows + *k as u64) * 16 + 4 * j)));
                }
            }
        }
        for i in 0..lay.max_primitives as u64 {
            let (ix, cull) = if i < c.prims as u64 { c.tris[i as usize] } else { ([0; 3], true) };
            for j in 0..3u64 {
                words.push((format!("primitive {i} index {j}"), ix[j as usize], word(tri0 + 16 * i + 4 * j)));
            }
            words.push((format!("primitive {i} cull"), cull as u32, word(tri0 + 16 * i + 12)));
        }
        let (mut first, mut count, mut widest) = (None, 0usize, 0u32);
        for (what, y, x) in &words {
            if !same(*x, *y) {
                first.get_or_insert_with(|| format!("{what}: console {y:#010x}, PC {x:#010x}"));
                count += 1;
                let finite = |v: u32| v >> 23 & 0xff != 0xff;
                widest = widest.max(if what.contains("primitive") || x >> 31 != y >> 31 || !finite(*x) || !finite(*y) { u32::MAX } else { x.abs_diff(*y) });
            }
        }
        if one.is_some() {
            eprintln!("{key}: console {} vertices {} primitives; rows {:?}; params {:?}", c.verts, c.prims, lay.rows, c.params.keys().collect::<Vec<_>>());
        }
        match first {
            None => agree.push(key.clone()),
            Some(d) if widest <= ULPS => near.push((key.clone(), format!("{d} ({count} words, at most {widest} ulps)"))),
            Some(d) => disagree.push((key.clone(), format!("{d} ({count} words)"))),
        }
        // (lane G) `VICTORY_MESH_DRAW=1`: the engine's mesh form itself (xlate::emit::translate,
        // the DXIL the engine cache holds) drawn on WARP with a white pixel program, from the
        // same inputs, against a plain PC mesh shader drawing the reference executor's
        // positions and kept triangles: lit texels of each, and whether the two images are the
        // same texel for texel.
        if std::env::var_os("VICTORY_MESH_DRAW").is_some() {
            let r = (|| -> Result<(usize, usize, usize), String> {
                let ms = xlate::emit::translate(&container).map_err(|e| format!("engine: {e}"))?;
                let ps = dxc.compile(WHITE_PS, "ps_6_6", &[])?;
                let got = engine_run_or_draw(w.as_mut().unwrap(), &ms, &udata, &binds, None, kinds.2, Some(&ps))?;
                let got = &got.iter().find(|x| x.0 == u64::MAX - 1).ok_or("no target")?.1;
                let kept: Vec<[u32; 3]> = c.tris.iter().filter(|t| !t.1).map(|t| t.0).collect();
                if one.is_some() {
                    let f = |v: &[u32; 4]| v.map(f32::from_bits);
                    eprintln!("{key}: kept {kept:?}; positions {:?}", c.pos.iter().take(6).map(f).collect::<Vec<_>>());
                }
                let want = reference_draw(w.as_mut().unwrap(), &dxc, &c.pos, &kept, &ps)?;
                let lit = |t: &[u8]| t.chunks(16).filter(|x| x[..4] != [0; 4]).count();
                let differ = got.chunks(16).zip(want.chunks(16)).filter(|(a, b)| a != b).count();
                Ok((lit(got), lit(&want), differ))
            })();
            match r {
                Ok((g, wnt, 0)) => drawn.push(format!("{key}: {g} texels lit, the reference {wnt}, same image; {} of {} primitives kept", c.tris.iter().filter(|t| !t.1).count(), c.prims)),
                Ok((g, wnt, d)) => drawn_differ.push(format!("{key}: {g} texels lit, the reference {wnt}, {d} texels differ")),
                Err(e) => drawn_differ.push(format!("{key}: not drawn: {}", reason(&e))),
            }
        }
        // (b) the record's mesh program from the same inputs.
        match group::mesh_waves(64, nt_of(env), 0, &user).and_then(|wv| group::run_group(&rcode, wv, MESH_LDS, mem0, 2_000_000)).and_then(|g| group::mesh_outputs(&g)) {
            Ok(o) => {
                both += 1;
                if o == c {
                    same_out += 1;
                } else {
                    let what = if (o.verts, o.prims) != (c.verts, c.prims) { format!("counts {} {} against {} {}", o.verts, o.prims, c.verts, c.prims) } else if o.pos != c.pos { "positions".into() } else if o.tris != c.tris { "primitives".into() } else { "parameters".into() };
                    record_differ.entry(what).or_default().push(key.clone());
                }
            }
            Err(e) => *record_stops.entry(reason(&e)).or_default() += 1,
        }
    }
    let compared = agree.len() + near.len() + disagree.len();
    eprintln!("engine mesh compare over {} scene mesh programs: translated {translated}, the container's program runs to its end {ran}, compared {compared}", keys.len());
    eprintln!("  (a) engine against the container's program: agrees {}, within {ULPS} ulps {}, disagrees {}", agree.len(), near.len(), disagree.len());
    eprintln!("  (b) container's program against the record's: same outputs {same_out} of {both}");
    eprintln!("  16-bit output rows set aside (not compared): {half_rows}");
    if std::env::var_os("VICTORY_MESH_DRAW").is_some() {
        eprintln!("  drawn (the engine's mesh form against a plain mesh shader of the reference's outputs): same image {}, differ or not drawn {}", drawn.len(), drawn_differ.len());
        for d in drawn.iter().chain(&drawn_differ) {
            eprintln!("    {d}");
        }
    }
    for (r, k) in &record_differ {
        eprintln!("  {:5}  container and record outputs differ in {r} (e.g. {})", k.len(), k[..k.len().min(3)].join(", "));
    }
    for (r, n) in &record_stops {
        eprintln!("  {n:5}  the record's program stops: {r}");
    }
    for (k, d) in &near {
        eprintln!("  within {ULPS} ulps {k}: {d}");
    }
    for (k, d) in disagree.iter().take(40) {
        eprintln!("  disagrees {k}: {d}");
    }
    let mut v: Vec<_> = unchecked.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(25) {
        eprintln!("  {:5}  not checkable: {r}  (e.g. {})", k.len(), k[0]);
    }
}

/// A program's thread-group size from its container (PSV0), 128 when it gives none.
fn nt_of(env: &shader::lift::Env) -> u32 {
    env.numthreads.map_or(128, |n| n[0] * n[1] * n[2])
}

/// (lane G) The 32-bit float bits of a 16-bit float (exact: every half is a float).
fn half_to_f32(h: u16) -> u32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, (h as u32 >> 10) & 0x1f, h as u32 & 0x3ff);
    match (e, m) {
        (0, 0) => s,
        (0, _) => {
            // subnormal: normalize
            let mut m = m;
            let mut e = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e as u32) << 23 | (m & 0x3ff) << 13
        }
        (0x1f, _) => s | 0xff << 23 | m << 13,
        _ => s | (e + 127 - 15) << 23 | m << 13,
    }
}

#[test]
fn half_to_f32_is_exact() {
    for (h, f) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x0001, 5.960_464_5e-8), (0x7bff, 65504.0), (0x3555, 0.333_251_95)] {
        assert_eq!(half_to_f32(h), f.to_bits(), "{h:#x}");
    }
    assert_eq!(half_to_f32(0x7c00), f32::INFINITY.to_bits());
}


/// (lane G) The draw's target: DRAW x DRAW texels.
const DRAW: u32 = 128;

/// A pixel program writing 1.0 everywhere it is drawn (reads nothing the mesh side must give).
const WHITE_PS: &str = "float4 main() : SV_Target { return 1.0; }";

/// A plain PC mesh shader: positions and triangles from two root views, the counts in two root
/// constants.
const REFERENCE_MS: &str = "StructuredBuffer<float4> P : register(t0);\nStructuredBuffer<uint4> T : register(t1);\ncbuffer C : register(b0) { uint nv; uint np; };\nstruct V { float4 pos : SV_Position; };\n[outputtopology(\"triangle\")] [numthreads(1, 1, 1)]\nvoid main(out vertices V v[256], out indices uint3 t[256]) {\n  SetMeshOutputCounts(nv, np);\n  for (uint i = 0; i < nv; i++) { v[i].pos = P[i]; }\n  for (uint j = 0; j < np; j++) { t[j] = T[j].xyz; }\n}\n";

/// A mesh pipeline of `ms` and `ps` on `root`: one RGBA32F target, no depth, no culling (as
/// xlate's `Host::mesh_pipeline_with` makes them).
fn mesh_pso(dev: &ID3D12Device, root: &ID3D12RootSignature, ms: &[u8], ps: &[u8]) -> Result<ID3D12PipelineState, String> {
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
    #[repr(C)]
    struct Stream {
        root: Sub<*mut c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    let mut blend = D3D12_BLEND_DESC::default();
    for rt in &mut blend.RenderTarget {
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    }
    let mut targets = D3D12_RT_FORMAT_ARRAY::default();
    targets.RTFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    targets.NumRenderTargets = 1;
    let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
    let mut stream = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, code(ms)),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, code(ps)),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() }),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, D3D12_DEPTH_STENCIL_DESC::default()),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT_UNKNOWN),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: std::mem::size_of::<Stream>(), pPipelineStateSubobjectStream: (&raw mut stream).cast() };
    let dev2: ID3D12Device2 = dev.cast().map_err(|e| e.to_string())?;
    unsafe { dev2.CreatePipelineState(&desc) }.map_err(|e| format!("mesh pipeline refused: {e}"))
}

/// Draws one mesh group with `pso` into a cleared DRAW x DRAW RGBA32F target (`bind` sets the
/// root parameters) and returns its texels' bytes.
fn draw_target(w: &mut Warp, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, bind: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<Vec<u8>, String> {
    unsafe {
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let td = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: DRAW as u64, Height: DRAW, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
        };
        let mut rt: Option<ID3D12Resource> = None;
        w.dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut rt).map_err(|e| e.to_string())?;
        let rt = rt.unwrap();
        let rtvs: ID3D12DescriptorHeap = w.dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }).map_err(|e| e.to_string())?;
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        w.dev.CreateRenderTargetView(&rt, None, rtv);
        let (rb, _) = w.buffer(&[], (DRAW * DRAW * 16) as u64, false);
        let l = &w.list;
        l.ClearRenderTargetView(rtv, &[0.0; 4], None);
        l.SetDescriptorHeaps(&[Some(w.views.clone()), Some(w.samplers.clone())]);
        l.SetGraphicsRootSignature(root);
        l.SetPipelineState(pso);
        bind(l);
        l.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: DRAW as f32, Height: DRAW as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: DRAW as i32, bottom: DRAW as i32 }]);
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        let l6: ID3D12GraphicsCommandList6 = l.cast().map_err(|e| format!("no mesh dispatch: {e}"))?;
        l6.DispatchMesh(MESH_GROUPS.load(std::sync::atomic::Ordering::Relaxed).max(1), 1, 1);
        w.transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: DRAW, Height: DRAW, Depth: 1, RowPitch: 16 * DRAW } };
        let to = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot } };
        let from = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rt), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        w.wait()?;
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let out = std::slice::from_raw_parts(p as *const u8, (DRAW * DRAW * 16) as usize).to_vec();
        rb.Unmap(0, None);
        drop((rt, rtvs, rb));
        Ok(out)
    }
}

/// The reference's mesh outputs drawn by [`REFERENCE_MS`]: `pos` raw float bits, `tris` the
/// kept triangles.
fn reference_draw(w: &mut Warp, dxc: &shader::dxc::Dxc, pos: &[[u32; 4]], tris: &[[u32; 3]], ps: &[u8]) -> Result<Vec<u8>, String> {
    if pos.len() > 256 || tris.len() > 256 {
        return Err("more than 256 vertices or primitives".into());
    }
    let ms = dxc.compile(REFERENCE_MS, "ms_6_5", &[])?;
    let root = unsafe {
        let params = [
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 2 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
            D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 3, pParameters: params.as_ptr(), NumStaticSamplers: 0, pStaticSamplers: std::ptr::null(), Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = w.dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("root signature: {e}"))?;
        root
    };
    let pso = mesh_pso(&w.dev, &root, &ms, ps)?;
    let pb: Vec<u8> = pos.iter().flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes())).collect();
    let tb: Vec<u8> = tris.iter().flat_map(|t| [t[0], t[1], t[2], 0].into_iter().flat_map(|x| x.to_le_bytes())).collect();
    let (pr, _) = w.buffer(&pb, pb.len().max(16) as u64, false);
    let (tr, _) = w.buffer(&tb, tb.len().max(16) as u64, false);
    let counts = [pos.len() as u32, tris.len() as u32];
    let out = draw_target(w, &root, &pso, |l| unsafe {
        l.SetGraphicsRoot32BitConstants(0, 2, counts.as_ptr() as *const c_void, 0);
        l.SetGraphicsRootShaderResourceView(1, pr.GetGPUVirtualAddress());
        l.SetGraphicsRootShaderResourceView(2, tr.GetGPUVirtualAddress());
    });
    drop((pr, tr));
    out
}

/// (lane G) The draw compare can see a triangle: a known one drawn by the reference path lights
/// texels, and the same with its corners moved lights a different set.
#[test]
fn the_mesh_draw_compare_sees_a_triangle() {
    let dxc = shader::dxc::Dxc::new().unwrap();
    let mut w = Warp::new();
    let ps = dxc.compile(WHITE_PS, "ps_6_6", &[]).unwrap();
    let f = |v: [f32; 4]| v.map(f32::to_bits);
    let pos = [f([-1.0, -1.0, 0.5, 1.0]), f([1.0, -1.0, 0.5, 1.0]), f([-1.0, 1.0, 0.5, 1.0])];
    let a = reference_draw(&mut w, &dxc, &pos, &[[0, 1, 2]], &ps).unwrap();
    let moved = [pos[0], pos[1], f([1.0, 1.0, 0.5, 1.0])];
    let b = reference_draw(&mut w, &dxc, &moved, &[[0, 1, 2]], &ps).unwrap();
    let lit = |t: &[u8]| t.chunks(16).filter(|x| x[..4] != [0; 4]).count();
    let differ = a.chunks(16).zip(b.chunks(16)).filter(|(x, y)| x != y).count();
    eprintln!("known triangle: {} texels lit; moved: {}; {differ} texels differ", lit(&a), lit(&b));
    assert!(lit(&a) > 0 && differ > 0);
}


// ---- (lane G) R3 and R4: the cache's mesh programs under hostile data, and their pipelines ----

/// The engine cache these runs read (`VICTORY_HOSTILE_CACHE`, a cache's `shader` folder;
/// unset, `native-cache-x20\shader` beside the cache folder).
fn hostile_cache() -> std::path::PathBuf {
    std::env::var_os("VICTORY_HOSTILE_CACHE").map(Into::into).unwrap_or_else(|| {
        let c = host::paths::cache_dir();
        c.parent().map_or(c.clone(), |p| p.to_path_buf()).join("native-cache-x20").join("shader")
    })
}

/// A view a bind file's `view` line names: (parameter, table entry or none for a root view or a
/// heap pick, register, shape, element bytes).
type ViewLine = (u8, Option<u32>, String, String, u32);

/// A cached program as gfx loads it: its DXIL and bind file (`<dir>\<key>.dxil`, `.bind`), and
/// the bind file's views.
fn cached_program(dir: &std::path::Path, key: &str) -> Result<(xlate::emit::HostShader, Vec<ViewLine>), String> {
    use xlate::native::{HwStage, RootType};
    let dxil = std::fs::read(dir.join(format!("{key}.dxil"))).map_err(|e| format!("no dxil: {e}"))?;
    let bind = std::fs::read_to_string(dir.join(format!("{key}.bind"))).map_err(|e| format!("no bind: {e}"))?;
    let mut hs = xlate::emit::HostShader {
        stage: HwStage::Ms,
        dxil,
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
        root_uavs: vec![],
        written_root_uavs: vec![],
        written_table_uavs: vec![],
        root_indexed_views: vec![],
    };
    let mut views = vec![];
    for l in bind.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        let n = |i: usize| f.get(i).and_then(|x| x.parse::<u32>().ok()).ok_or(format!("a bind line {l:?}"));
        let x = |i: usize| f.get(i).and_then(|x| x.parse::<f32>().ok()).ok_or(format!("a bind line {l:?}"));
        match f[0] {
            // (lane I2: compute programs too, dispatched as one group)
            "stage" => match f.get(1).copied() {
                Some("Ms") => hs.stage = HwStage::Ms,
                Some("Cs") => hs.stage = HwStage::Cs,
                _ => return Err("not a mesh or compute program".into()),
            },
            "root_srv" => hs.root_srvs.push(n(1)? as u8),
            "root_uav" => hs.root_uavs.push(n(1)? as u8),
            "root_cbv" => hs.root_cbvs.push(n(1)? as u8),
            // sampler <register> <filter> <u> <v> <w> <bias> <anisotropy> <comparison> <border> <min lod> <max lod>
            // (as gfx's engine.rs reads it)
            "sampler" => {
                if n(1)? as usize != hs.static_samplers.len() {
                    return Err("immediate samplers out of register order".into());
                }
                hs.static_samplers.push(xlate::emit::StaticSampler {
                    filter: n(2)?,
                    address: [n(3)?, n(4)?, n(5)?],
                    mip_lod_bias: x(6)?,
                    max_anisotropy: n(7)?.clamp(1, 16),
                    comparison: n(8)?.max(1),
                    border: n(9)?.min(2),
                    min_lod: x(10)?,
                    max_lod: x(11)?,
                });
            }
            "user" => {
                let root = match f.get(3).copied().unwrap_or("") {
                    "Table" => RootType::Table,
                    "Constants" => RootType::Constants,
                    "ResourceHeap" => RootType::ResourceHeap,
                    "SamplerHeap" => RootType::SamplerHeap,
                    k => match k.strip_prefix("Other(").and_then(|x| x.strip_suffix(')')).and_then(|x| x.parse().ok()) {
                        Some(c) => RootType::Other(c),
                        None => return Err(format!("user kind {k}")),
                    },
                };
                hs.user_data.push(xlate::emit::UserData { index: n(1)?, slot: n(2)? as u8, root, dword: n(4)? });
            }
            "view" => views.push((n(1)? as u8, f.get(2).and_then(|x| x.parse().ok()), f[3].to_string(), f[4].to_string(), n(5)?)),
            _ => {}
        }
    }
    Ok((hs, views))
}

/// The hostile cases, by name (the last, every word zero, for compute programs only: lane I2).
const HOSTILE: [&str; 6] = ["random bytes", "the root limit at 0", "a root view of 16 bytes", "no table views", "every word all ones", "every word zero"];

/// A word source: xorshift from `seed`, or one word throughout.
struct Words(u64, Option<u32>);

impl Words {
    fn next(&mut self) -> u32 {
        if let Some(w) = self.1 {
            return w;
        }
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as u32
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len / 4).flat_map(|_| self.next().to_le_bytes()).collect()
    }
}

/// One draw of `hs` (with the white pixel program `ps`) under case `case` (of [`HOSTILE`]),
/// `groups` mesh groups, data from `seed`: Ok, or why it failed (a hang or the device lost:
/// "LOST ..."), or why it did not run. Each view a bind line names is made at its table entry,
/// of its own shape (constant buffers raw: port 5 reads them through the raw twin); the rest of
/// the heap is gfx's nulls.
#[allow(clippy::too_many_arguments)]
fn hostile_draw(w: &mut Warp, hs: &xlate::emit::HostShader, views: &[ViewLine], tex: [&str; 2], ps: &[u8], case: usize, groups: u32, seed: u64) -> Result<(), String> {
    use xlate::native::RootType;
    let mut words = Words(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, [(4, u32::MAX), (5, 0)].iter().find(|c| c.0 == case).map(|c| c.1));
    // Tables in the order of their parameters; each at the heap byte the engine's contract gives.
    let mut tables: Vec<u8> = hs.user_data.iter().filter(|u| u.root == RootType::Table).map(|u| u.slot).collect();
    tables.sort_unstable();
    tables.dedup();
    let mut user = vec![0u32; hs.user_data_dwords().max(1) as usize];
    for u in &hs.user_data {
        user[u.index as usize] = match u.root {
            RootType::Table => 0x8000 * (tables.iter().position(|&t| t == u.slot).unwrap() as u32 + 1),
            RootType::Constants => words.next(),
            _ => 0,
        };
    }
    let mut binds = vec![];
    for (param, entry, reg, shape, elem) in views {
        let Some(entry) = entry else {
            let uav = hs.root_uavs.contains(param);
            if hs.root_srvs.contains(param) || uav {
                let b = words.bytes(if case == 2 { 16 } else { 4096 });
                binds.push(Bind { typed: false, cbv: false, stride: 0, view: String::new(), table: u32::MAX, dword: u32::from(*param), addr: 0, bytes: b, texture: false, uav });
            }
            continue;
        };
        let Some(t) = tables.iter().position(|t| t == param) else { continue };
        if case == 3 {
            continue;
        }
        let texture = shape.starts_with("tex") || shape.starts_with("cube");
        let typed = shape == "typed";
        let stride = if shape == "structured" { *elem } else if typed { 16 } else { 0 };
        // (a texture: the check's TEX x TEX texels of 16 bytes)
        let b = words.bytes(if texture { 16 * (TEX * TEX) as usize } else { 4096 });
        // (the view's own kind, where the check makes it; else the program's texture kind)
        let kind = match (shape.as_str(), reg == "uav") {
            ("tex1d", false) => "Texture1D",
            ("tex2d", false) => "Texture2D",
            ("tex2darray", false) => "Texture2DArray",
            ("tex3d", false) => "Texture3D",
            ("tex2d", true) => "RWTexture2D",
            ("tex2darray", true) => "RWTexture2DArray",
            ("tex3d", true) => "RWTexture3D",
            _ => "",
        };
        binds.push(Bind { typed, cbv: false, stride, view: kind.to_string(), table: t as u32, dword: 8 * entry, addr: 0x1000_0000 + u64::from(*entry), bytes: b, texture, uav: reg == "uav" });
    }
    use std::sync::atomic::Ordering::Relaxed;
    LIMIT_FORCE.store(if case == 1 { 0 } else { u32::MAX }, Relaxed);
    MESH_GROUPS.store(groups, Relaxed);
    REMAP_TABLE.store(true, Relaxed);
    // (a compute program: one group, no pixel program)
    let r = engine_run_or_draw(w, hs, &user, &binds, None, tex, (hs.stage != xlate::native::HwStage::Cs).then_some(ps));
    REMAP_TABLE.store(false, Relaxed);
    MESH_GROUPS.store(1, Relaxed);
    LIMIT_FORCE.store(u32::MAX, Relaxed);
    match r {
        Ok(_) => Ok(()),
        Err(e) if e.contains("device removed") || e.contains("hung") => Err(format!("LOST: {e}")),
        Err(e) => Err(e),
    }
}

/// A job for [`hostile_child`]: on the card or not, seeds a case, groups, pipelines only, the
/// programs (folder, key).
struct Job {
    card: bool,
    seeds: u64,
    groups: u32,
    pso: bool,
    forms: Vec<(std::path::PathBuf, String)>,
}

/// What a job gave: programs run (or pipelines made) and their indices, failures (key, case,
/// why), programs not run by why.
#[derive(Default)]
struct Tally {
    ran_at: Vec<usize>,
    /// (lane I2) Each program run, with its slowest case's milliseconds.
    ran_ms: Vec<(usize, u64)>,
    fails: Vec<(String, String, String)>,
    skipped: BTreeMap<String, usize>,
}

/// Runs `job` in child processes of this test binary, one after another, until `budget`
/// passes: a program that ends its process (a fault in the driver or in WARP) is a failure by
/// its key, and the next child goes on after it.
fn hostile_job(job: &Job, budget: std::time::Duration) -> Tally {
    use std::io::BufRead;
    let file = std::env::temp_dir().join(format!("victory-hostile-{}.tsv", std::process::id()));
    let mut text = format!("{}\t{}\t{}\t{}\n", job.card, job.seeds, job.groups, job.pso);
    for (d, k) in &job.forms {
        text += &format!("{}\t{k}\n", d.display());
    }
    std::fs::write(&file, text).unwrap();
    let start = std::time::Instant::now();
    let mut t = Tally::default();
    let mut from = 0;
    while from < job.forms.len() && start.elapsed() < budget {
        let left = budget.saturating_sub(start.elapsed());
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["hostile_child", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
            .env("VICTORY_HOSTILE_JOB", &file)
            .env("VICTORY_HOSTILE_FROM", from.to_string())
            .env("VICTORY_HOSTILE_UNTIL_MS", left.as_millis().to_string())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut open = None;
        let mut done = 0;
        for l in std::io::BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok) {
            // (libtest's own "test hostile_child ... " may lead the first line)
            let Some(at) = l.find("HOSTILE\t") else { continue };
            let f: Vec<&str> = l[at..].splitn(5, '\t').collect();
            if f.len() < 3 {
                continue;
            }
            let i: usize = f[2].parse().unwrap();
            let note = |k: usize| f.get(k).unwrap_or(&"").to_string();
            match f[1] {
                "start" => {
                    open = Some(i);
                    continue;
                }
                "ran" => {
                    t.ran_at.push(i);
                    t.ran_ms.push((i, note(3).parse().unwrap_or(0)));
                }
                "skip" => *t.skipped.entry(note(3)).or_default() += 1,
                _ => t.fails.push((job.forms[i].1.clone(), note(3), note(4))),
            }
            open = None;
            done += 1;
        }
        let status = child.wait().unwrap();
        let Some(i) = open else {
            // (the child went to the end of the list or of its time)
            assert!(status.success() || done > 0, "the hostile child failed at its start: {status}");
            break;
        };
        t.fails.push((job.forms[i].1.clone(), "-".into(), format!("LOST: the process ended ({status}) while it ran")));
        from = i + 1;
    }
    let _ = std::fs::remove_file(&file);
    t
}

/// The child of [`hostile_job`] (not a check of its own): runs the job file's programs from
/// `VICTORY_HOSTILE_FROM` until `VICTORY_HOSTILE_UNTIL_MS`, one line each on stdout.
/// `VICTORY_HOSTILE_CASE`: that case alone.
#[test]
#[ignore]
fn hostile_child() {
    let Some(file) = std::env::var_os("VICTORY_HOSTILE_JOB") else { return };
    let text = std::fs::read_to_string(file).unwrap();
    let mut lines = text.lines();
    let h: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let (card, seeds, groups, pso) = (h[0] == "true", h[1].parse::<u64>().unwrap(), h[2].parse::<u32>().unwrap(), h[3] == "true");
    let forms: Vec<(&str, &str)> = lines.map(|l| l.split_once('\t').unwrap()).collect();
    let from: usize = std::env::var("VICTORY_HOSTILE_FROM").unwrap().parse().unwrap();
    let until = std::time::Duration::from_millis(std::env::var("VICTORY_HOSTILE_UNTIL_MS").unwrap().parse().unwrap());
    let only = std::env::var("VICTORY_HOSTILE_CASE").ok();
    let dxc = shader::dxc::Dxc::new().unwrap();
    let ps = dxc.compile(WHITE_PS, "ps_6_6", &[]).unwrap();
    let mut w = Warp::on(card);
    let start = std::time::Instant::now();
    let out = |s: String| {
        use std::io::Write;
        let mut o = std::io::stdout().lock();
        let _ = writeln!(o, "{}", s.replace('\n', " "));
        let _ = o.flush();
    };
    PSO_ONLY.store(pso, std::sync::atomic::Ordering::Relaxed);
    for (i, (dir, key)) in forms.iter().enumerate().skip(from) {
        if start.elapsed() > until {
            break;
        }
        out(format!("HOSTILE\tstart\t{i}"));
        let (hs, views) = match cached_program(std::path::Path::new(dir), key) {
            Ok(x) => x,
            Err(e) => {
                out(format!("HOSTILE\tskip\t{i}\t{}", reason(&e)));
                continue;
            }
        };
        if pso {
            // (no table views: a pipeline needs none)
            match hostile_draw(&mut w, &hs, &views, ["", ""], &ps, 3, 1, 1) {
                Ok(()) => out(format!("HOSTILE\tran\t{i}")),
                Err(e) if e.contains("pipeline") || e.starts_with("LOST") => {
                    out(format!("HOSTILE\tfail\t{i}\tpipeline\t{e}"));
                    w = Warp::on(card);
                }
                Err(e) => out(format!("HOSTILE\tskip\t{i}\t{}", reason(&e))),
            }
            continue;
        }
        let tex = match dxc.disassemble(&hs.dxil).map_err(|e| e.to_string()).and_then(|d| engine_kinds(&d)) {
            Ok(k) => k.2,
            Err(e) => {
                out(format!("HOSTILE\tskip\t{i}\t{}", reason(&e)));
                continue;
            }
        };
        let mut slowest = std::time::Duration::ZERO;
        // (lane I2) compute: every case is run; each slow one is named (case, milliseconds)
        let mut slow: Vec<(&str, u128)> = vec![];
        let mut end = String::new();
        // (every word zero: compute programs only)
        let cases = if hs.stage == xlate::native::HwStage::Cs { HOSTILE.len() } else { HOSTILE.len() - 1 };
        'cases: for (case, name) in HOSTILE.iter().enumerate().take(cases) {
            if only.as_ref().is_some_and(|c| *c != case.to_string()) {
                continue;
            }
            for seed in 0..seeds {
                let t = std::time::Instant::now();
                match hostile_draw(&mut w, &hs, &views, tex, &ps, case, groups, seed + 1) {
                    // (lane I2) A compute group past SLOW_GROUP did not come out of a loop in time:
                    // the class this check is for (a loop left only at the translator's limit).
                    Ok(()) if hs.stage == xlate::native::HwStage::Cs && t.elapsed() > SLOW_GROUP => {
                        slow.push((name, t.elapsed().as_millis()));
                        continue 'cases;
                    }
                    Ok(()) => slowest = slowest.max(t.elapsed()),
                    Err(e) if e.starts_with("LOST") => {
                        end = format!("HOSTILE\tfail\t{i}\t{name}\t{e} after {:?}", t.elapsed());
                        w = Warp::on(card);
                        break 'cases;
                    }
                    Err(e) => {
                        end = format!("HOSTILE\tskip\t{i}\t{}", reason(&e));
                        break 'cases;
                    }
                }
            }
        }
        if end.is_empty() && !slow.is_empty() {
            let names: Vec<&str> = slow.iter().map(|s| s.0).collect();
            let ms: Vec<String> = slow.iter().map(|s| s.1.to_string()).collect();
            end = format!("HOSTILE\tfail\t{i}\t{}\tSLOW: one group took {} ms", names.join(", "), ms.join(", "));
        }
        if end.is_empty() {
            end = format!("HOSTILE\tran\t{i}\t{}", slowest.as_millis());
        }
        out(end);
    }
}

/// (lane I2) One compute group on WARP taking longer than this has stayed in a loop the title's
/// data does not end: a normal group takes milliseconds; a loop run to the translator's limit
/// of 2^20 steps takes seconds.
const SLOW_GROUP: std::time::Duration = std::time::Duration::from_secs(2);

/// The door's program: the mesh form gate5q/5r/5t/5v lost the card in (pipeline 407,
/// MSR_VS_CascadeShadows_drawskinned, `VS:eece571b41f92a900d9b03e723d34619`), from the engine
/// cache as gfx loads it.
const DOOR_PROGRAM: &str = "eece571b41f92a900d9b03e723d34619";

fn door_hostile(card: bool) {
    let dir = hostile_cache().join("dxil");
    if !dir.join(format!("{DOOR_PROGRAM}.dxil")).is_file() {
        eprintln!("SKIPPED: no {DOOR_PROGRAM} in {}", dir.display());
        return;
    }
    // 92 groups, as the door's draw; 8 seeds a case.
    let job = Job { card, seeds: 8, groups: 92, pso: false, forms: vec![(dir, DOOR_PROGRAM.to_string())] };
    let t = hostile_job(&job, std::time::Duration::from_secs(600));
    eprintln!(
        "door program {DOOR_PROGRAM} on {}: cases {HOSTILE:?} x 8 seeds, 92 groups: ran {}, failed {:?}, not run {:?}",
        if card { "the card" } else { "WARP" },
        t.ran_at.len(),
        t.fails,
        t.skipped
    );
    assert!(t.skipped.is_empty(), "the door's program did not run: {:?}", t.skipped);
    assert!(t.fails.is_empty(), "{:#?}", t.fails);
    assert_eq!(t.ran_at.len(), 1);
}

/// R3 (lane G): the door's mesh program under hostile data on WARP: its root view t3 and every
/// table view filled with random bytes, the root view's limit word at 0 and at its true value,
/// a root view of 16 bytes, no table views at all (gfx's nulls), every user word all ones; 92
/// groups, 8 seeds a case. Every draw ends within 20 s, the device stays, the process lives.
#[test]
fn the_door_mesh_program_survives_hostile_data_on_warp() {
    door_hostile(false);
}

/// CARD (`VICTORY_CARD=1`, the orchestrator's alone): the door's hostile runs on the card.
#[test]
#[ignore]
fn card_the_door_mesh_program_survives_hostile_data() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    door_hostile(true);
}

/// The cache's mesh programs that read a root view at a computed offset (a `view <p> root`
/// line whose reach is 0), in key order; `VICTORY_HOSTILE_KEY`: that program alone.
fn computed_root_mesh_programs() -> Vec<(std::path::PathBuf, String)> {
    let dir = hostile_cache().join("dxil");
    if let Ok(k) = std::env::var("VICTORY_HOSTILE_KEY") {
        return vec![(dir, k)];
    }
    let Ok(rd) = std::fs::read_dir(&dir) else { return vec![] };
    let mut keys: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".bind").map(String::from))
        .filter(|k| {
            std::fs::read_to_string(dir.join(format!("{k}.bind"))).is_ok_and(|b| {
                b.lines().any(|l| l == "stage\tMs") && b.lines().any(|l| l.starts_with("view\t") && l.split('\t').nth(2) == Some("root") && l.ends_with("\t0"))
            })
        })
        .collect();
    keys.sort();
    keys.into_iter().map(|k| (dir.clone(), k)).collect()
}

fn sample_hostile(card: bool) {
    let forms = computed_root_mesh_programs();
    if forms.is_empty() {
        eprintln!("SKIPPED: no mesh programs with computed root-view offsets in {}", hostile_cache().display());
        return;
    }
    // One seed a case, 8 groups, for a minute.
    let n = forms.len();
    let t = hostile_job(&Job { card, seeds: 1, groups: 8, pso: false, forms }, std::time::Duration::from_secs(60));
    eprintln!(
        "mesh programs with computed root-view offsets: {n} in the cache; on {} in a minute: ran {}, failed {}, not run {:?}",
        if card { "the card" } else { "WARP" },
        t.ran_at.len(),
        t.fails.len(),
        t.skipped
    );
    for (k, case, why) in &t.fails {
        eprintln!("  failed {k} ({case}): {why}");
    }
    assert!(t.fails.is_empty(), "{} failed", t.fails.len());
    assert!(!t.ran_at.is_empty(), "none ran: {:?}", t.skipped);
}

/// R3 (lane G): as the door's, over as many of the cache's mesh programs with computed
/// root-view offsets as run in a minute, every case once, 8 groups. On WARP.
///
/// OPEN (2026-11-28): x20's 001776f8… and 0019e77b… end WARP's process in their first draw
/// (an access violation in WARP's JIT code or its memcpy; 2173 is the debug layer's exit) in
/// every case, with all-zero data too, with views of each bind line's shape at its entries and
/// gfx's nulls elsewhere. Their DXIL has no unbounded form: every heap pick through t255's
/// remap, no private or group-shared arrays, root constants within the 20 dwords. Siblings
/// with the same views pass. WARP's or the program's: not known; the card form answers it.
/// Until then this WARP form names them and fails.
#[test]
fn mesh_programs_with_computed_root_offsets_survive_hostile_data_on_warp() {
    sample_hostile(false);
}

/// CARD (`VICTORY_CARD=1`): the sample's hostile runs on the card.
#[test]
#[ignore]
fn card_mesh_programs_with_computed_root_offsets_survive_hostile_data() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    sample_hostile(true);
}

// ---- (lane I2) round 3: the compute passes the card did not come out of ----

/// The three compute programs that took the time in lanes1's finished world submissions
/// (pipelines 794, 777, 776: 311, 223 and 76 ms for 4, 2 and 1 dispatches).
const SLOW_COMPUTE: [&str; 3] = ["77e8be7372d9290dc5d8d955217b43c9", "9001604c19935e3d70b1f20fb108734e", "d83d89bf6c050d538da65517276a6967"];

/// R3's form for compute programs (lane I2): each program of `VICTORY_HOSTILE_KEYS` (a file of
/// keys, one a line: the compute programs of a submission the card did not finish), else the
/// three slow ones, from the engine cache as gfx loads it, one group under every hostile case
/// (random bytes, the root limit at 0, a root view of 16 bytes, no table views, all ones, all
/// zeros), `VICTORY_HOSTILE_SEEDS` seeds (default 2). On WARP.
///
/// Fails: a group that ends WARP's process or loses the device, or one that does not end within
/// SLOW_GROUP when what it reads is what the title did NOT write (every word zero, or no table
/// views: gfx's null views): a loop the missing data does not end, the class a stalled
/// submission is suspected of (a program slow on every case, zeros included, fails too: its
/// size or a loop no data ends; the listing tells which). Named only: a group slow on cases
/// that still carry random or all-ones words (random bytes, the root limit at 0, a 16-byte root
/// view, all ones), a loop whose trip count is the data's (the console's own code loops as long
/// on those words; 776's N x N tile loops, N from its constant buffer, are one).
#[test]
fn compute_programs_survive_hostile_data_on_warp() {
    let dir = hostile_cache().join("dxil");
    let keys: Vec<String> = match std::env::var_os("VICTORY_HOSTILE_KEYS") {
        Some(f) => std::fs::read_to_string(f).unwrap().lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect(),
        None => SLOW_COMPUTE.iter().map(|k| k.to_string()).collect(),
    };
    let forms: Vec<(std::path::PathBuf, String)> = keys.iter().filter(|k| dir.join(format!("{k}.dxil")).is_file()).map(|k| (dir.clone(), k.clone())).collect();
    if forms.is_empty() {
        eprintln!("SKIPPED: none of the {} programs in {}", keys.len(), dir.display());
        return;
    }
    let seeds = std::env::var("VICTORY_HOSTILE_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let t = hostile_job(&Job { card: false, seeds, groups: 1, pso: false, forms: forms.clone() }, std::time::Duration::from_secs(3600));
    let mut by_time = t.ran_ms.clone();
    by_time.sort_by_key(|x| std::cmp::Reverse(x.1));
    eprintln!("compute programs under hostile data on WARP: {} of {} keys in the cache; ran {}, failed {}, not run {:?}", forms.len(), keys.len(), t.ran_at.len(), t.fails.len(), t.skipped);
    for (i, ms) in by_time.iter().take(10) {
        eprintln!("  slowest case {ms} ms: {}", forms[*i].1);
    }
    // (slow only where the words are random or all ones: the data's trip count, named)
    let by_data = |case: &str, why: &str| why.starts_with("SLOW") && !case.split(", ").any(|c| c == HOSTILE[3] || c == HOSTILE[5]);
    for (k, case, why) in &t.fails {
        eprintln!("  {} {k} ({case}): {why}", if by_data(case, why) { "trip count from the data:" } else { "FAILED" });
    }
    let failed: Vec<_> = t.fails.iter().filter(|(_, case, why)| !by_data(case, why)).collect();
    assert!(failed.is_empty(), "{} failed: {failed:#?}", failed.len());
    assert!(!t.ran_at.is_empty() || !t.fails.is_empty(), "none ran: {:?}", t.skipped);
}

/// Every mesh form the cache holds, as (folder, key): each `dxil\<key>` of stage Ms (the
/// packed forms of programs over 32 KiB among them), and each trimmed pair's mesh half
/// `meshpairs\<mesh>.<pixel>.ms`. With the keys of the forms meshfit made for programs over
/// 32 KiB (`meshpairs.tsv`).
fn mesh_forms() -> (Vec<(std::path::PathBuf, String)>, std::collections::BTreeSet<String>) {
    let root = hostile_cache();
    let mut forms = vec![];
    for sub in ["dxil", "meshpairs"] {
        let dir = root.join(sub);
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        let mut keys: Vec<String> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().to_str()?.strip_suffix(".bind").map(String::from))
            .filter(|k| (sub == "dxil" || k.ends_with(".ms")) && std::fs::read_to_string(dir.join(format!("{k}.bind"))).is_ok_and(|b| b.lines().any(|l| l == "stage\tMs")))
            .collect();
        keys.sort();
        forms.extend(keys.into_iter().map(|k| (dir.clone(), k)));
    }
    let over = std::fs::read_to_string(root.join("meshpairs.tsv"))
        .unwrap_or_default()
        .lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            match f.get(2) {
                Some(&"Packed") => Some(f[0].to_string()),
                Some(&"TrimReads") => Some(format!("{}.{}.ms", f[0], f[1])),
                _ => None,
            }
        })
        .collect();
    (forms, over)
}

fn mesh_pipelines(card: bool) {
    let (forms, over) = mesh_forms();
    if forms.is_empty() {
        eprintln!("SKIPPED: no mesh forms in {}", hostile_cache().display());
        return;
    }
    let n = forms.len();
    let keys: Vec<String> = forms.iter().map(|f| f.1.clone()).collect();
    let dirs: Vec<std::path::PathBuf> = forms.iter().map(|f| f.0.clone()).collect();
    let start = std::time::Instant::now();
    let t = hostile_job(&Job { card, seeds: 1, groups: 1, pso: true, forms }, std::time::Duration::from_secs(6 * 3600));
    let made_over = t.ran_at.iter().filter(|&&i| over.contains(&keys[i])).count();
    // The made forms' outputs as the validator measures them (D3D12's 32 KiB): the largest, and
    // how many pass 24 KiB.
    let bytes: Vec<u64> = t.ran_at.iter().filter_map(|&i| std::fs::read(dirs[i].join(format!("{}.dxil", keys[i]))).ok().and_then(|d| xlate::emit::mesh_output_bytes_of(&d))).collect();
    eprintln!("made forms' outputs: the largest {} bytes; {} over 24 KiB", bytes.iter().max().unwrap_or(&0), bytes.iter().filter(|&&b| b > 24 * 1024).count());
    eprintln!(
        "mesh pipelines on {} in {:.0} s: {} of {n} forms made ({made_over} of the {} forms meshfit made for programs over 32 KiB); refused {}; not tried {:?}",
        if card { "the card" } else { "WARP" },
        start.elapsed().as_secs_f64(),
        t.ran_at.len(),
        over.len(),
        t.fails.len(),
        t.skipped
    );
    for (k, _, e) in &t.fails {
        eprintln!("  refused {k}: {e}");
    }
    assert!(t.skipped.is_empty(), "not tried: {:?}", t.skipped);
    assert!(t.fails.is_empty(), "{} refused", t.fails.len());
    assert_eq!(made_over, over.len());
}

/// R4 (lane G): every mesh form of the cache (`VICTORY_HOSTILE_CACHE`, default x20) makes its
/// pipeline on WARP with the white pixel program; the forms meshfit made for programs over
/// 32 KiB (packed, and the trimmed pairs' mesh halves) counted on their own. Ignored: some
/// minutes.
#[test]
#[ignore]
fn every_mesh_form_of_the_cache_makes_its_pipeline_on_warp() {
    mesh_pipelines(false);
}

/// CARD (`VICTORY_CARD=1`): the same on the card.
#[test]
#[ignore]
fn card_every_mesh_form_of_the_cache_makes_its_pipeline() {
    if std::env::var("VICTORY_CARD").as_deref() != Ok("1") {
        eprintln!("SKIPPED: card tests need VICTORY_CARD=1");
        return;
    }
    mesh_pipelines(true);
}
