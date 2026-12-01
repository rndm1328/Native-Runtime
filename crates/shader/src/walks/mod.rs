//! Ray walks recognised in the console programs and emitted as hardware ray queries (lane F).
//!
//! What a walk is on the console: a loop in a compute program around `image_bvh_intersect_ray`
//! (or its 64-bit form), which tests a ray against one node of the console's structure and
//! returns either up to four child node pointers or a triangle candidate (distance, barycentric
//! numerators). The loop keeps its own stack, moves the ray into an instance's space at an
//! instance node (after the instance-mask test), runs the game's accept code on triangle
//! candidates, and keeps the hit. After the loop the program reads what it needs of the hit.
//!
//! What replaces it (plan 8), per walk site: one `RayQuery` with `TraceRayInline(structure,
//! flags, mask, ray)` from the walk's own origin, direction, extent and mask; a `Proceed()` loop
//! that runs the game's accept code on non-opaque candidates only; the walk's live-outs from the
//! committed hit plus `rt`'s per-instance and per-geometry tables.
//!
//! This module is the recogniser: per program, its walk sites, each site's instance-mask test
//! (the mask the ray query passes) and its hit form (first accepted hit, or closest). `emit`
//! writes a region as a ray query; `Site::ray` names its ray registers, the outputs are named by
//! hand until the lifter gives the live-out list.

mod emit;
pub mod lds;
pub use emit::{emit, Region, DECLS};

use crate::isa::{Enc, Inst};
use std::collections::BTreeSet;

/// A register as one number: scalar registers and specials by their operand code, vector
/// registers as 256 + n (the 9-bit source encoding).
pub type Reg = u32;
const V: u32 = 256;

/// The visit test at an instance node: visit when `(instance mask & M) != 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mask {
    /// M is a constant: AND with `M << 24`, an unsigned compare against `2^k - 1`, a shift
    /// keeping the top bits or one bit, or a sign test.
    Known(u8),
    /// M is a value the program computes (`AND` with a register holding `M << 24`): the emitter
    /// passes that register.
    Computed(Reg),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// An accepted candidate also sets a lane state that the loop's continue test reads: the
    /// lane leaves at its first accepted hit.
    First,
    /// The loop shrinks the extent to each accepted hit and goes on.
    Closest,
    /// The extent is never rewritten in the loop (to be read by hand).
    Other,
}

#[derive(Clone, Debug)]
pub struct Site {
    /// The instance-step test (node type compared with 6).
    pub at: u32,
    /// Per-lane traversal (`v_cmpx`), else wave-uniform.
    pub vector: bool,
    /// The instruction that tests the mask word.
    pub test: u32,
    pub mask: Option<Mask>,
    /// The bottom-level loop (first, last instruction offset).
    pub inner: (u32, u32),
    pub hit: Hit,
    pub ray: Option<Ray>,
}

/// The world-space ray the walk starts from: registers as they stand at `entry` (the head of the
/// outermost loop holding the site), read by the walk's first intersect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ray {
    pub entry: u32,
    pub origin: [Reg; 3],
    pub dir: [Reg; 3],
    /// Maximum distance in; the accepted distance out.
    pub extent: Reg,
}

fn name(i: &Inst) -> &'static str {
    i.name().unwrap_or("")
}

fn w1(i: &Inst, hi: u32, lo: u32) -> u32 {
    (i.w.get(1).copied().unwrap_or(0) >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

/// The value of a source operand that is a constant (inline or literal).
fn konst(i: &Inst, code: u32) -> Option<u32> {
    match code {
        128..=192 => Some(code - 128),
        193..=208 => Some((-((code - 192) as i32)) as u32),
        255 => i.lit,
        _ => None,
    }
}

/// Source operand codes (9-bit form: < 256 scalar or constant, >= 256 vector).
fn sources(i: &Inst) -> Vec<u32> {
    let n = name(i);
    match i.enc {
        Enc::Sop2 | Enc::Sopc => vec![i.f(7, 0), i.f(15, 8)],
        Enc::Sop1 => vec![i.f(7, 0)],
        Enc::Sopk => vec![i.f(22, 16)],
        Enc::Smem => vec![i.f(5, 0) * 2],
        Enc::Vop1 => vec![i.f(8, 0)],
        Enc::Vop2 => {
            let mut v = vec![i.f(8, 0), V + i.f(16, 9)];
            if n.starts_with("v_fmac") || n.starts_with("v_mac") || n == "v_cndmask_b32" {
                v.push(if n == "v_cndmask_b32" { 106 } else { V + i.f(24, 17) });
            }
            v
        }
        Enc::Vopc => vec![i.f(8, 0), V + i.f(16, 9)],
        Enc::Vop3 => {
            // A VOPC, VOP2 or VOP1 opcode in the 64-bit form has no third source (but cndmask
            // and the carry ops read one), nor do the lane reads and writes.
            let two = i.op < 256 || (256..320).contains(&i.op) && ![257, 296, 297, 298].contains(&i.op) || (384..512).contains(&i.op) || matches!(n, "v_readlane_b32" | "v_writelane_b32");
            let mut v = vec![w1(i, 8, 0), w1(i, 17, 9)];
            if !two {
                v.push(w1(i, 26, 18));
            }
            v
        }
        Enc::Vop3p => vec![w1(i, 8, 0), w1(i, 17, 9), w1(i, 26, 18)],
        Enc::Ds => vec![V + w1(i, 7, 0), V + w1(i, 15, 8), V + w1(i, 23, 16)],
        Enc::Flat | Enc::Global | Enc::Scratch => vec![V + w1(i, 7, 0), V + w1(i, 15, 8), w1(i, 22, 16)],
        Enc::Mubuf | Enc::Mtbuf => vec![V + w1(i, 7, 0), V + w1(i, 15, 8)],
        Enc::Mimg => mimg_addresses(i),
        _ => vec![],
    }
}

/// The register an instruction writes (the first one, for multi-dword results).
fn dest(i: &Inst) -> Option<Reg> {
    match i.enc {
        Enc::Sop2 | Enc::Sop1 | Enc::Sopk => Some(i.f(22, 16)),
        Enc::Smem => Some(i.f(12, 6)),
        Enc::Vop1 => Some(if name(i) == "v_readfirstlane_b32" { i.f(24, 17) } else { V + i.f(24, 17) }),
        Enc::Vop2 => Some(V + i.f(24, 17)),
        Enc::Vop3 | Enc::Vop3p => Some(if i.op < 256 || name(i) == "v_readlane_b32" { i.f(7, 0) } else { V + i.f(7, 0) }),
        Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch => Some(V + w1(i, 31, 24)),
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg => Some(V + w1(i, 15, 8)),
        _ => None,
    }
}

fn mimg_addresses(i: &Inst) -> Vec<Reg> {
    let mut a = vec![V + w1(i, 7, 0)];
    for &w in &i.w[2..] {
        for k in 0..4 {
            a.push(V + ((w >> (8 * k)) & 0xff));
        }
    }
    a
}

fn is_bvh(i: &Inst) -> bool {
    name(i).starts_with("image_bvh")
}

/// `v_cndmask` sources and the mask it selects by.
fn cndmask(i: &Inst) -> Option<(u32, u32, u32)> {
    match (i.enc, name(i)) {
        (Enc::Vop2, "v_cndmask_b32") => Some((i.f(8, 0), V + i.f(16, 9), 106)),
        (Enc::Vop3, "v_cndmask_b32") => Some((w1(i, 8, 0), w1(i, 17, 9), w1(i, 26, 18))),
        _ => None,
    }
}

/// Loops: (target, back-edge offset) of every backward branch.
fn loops(code: &[Inst]) -> Vec<(u32, u32)> {
    code.iter().filter_map(|i| i.branch_target().filter(|&t| t <= i.off).map(|t| (t, i.off))).collect()
}

/// The walk loop of each site: the outermost loop around it that holds only the site's own
/// intersects (two for a wave-uniform walk, one per-lane), as (head, back-edge). The region the
/// emitter replaces lies inside it.
pub fn walk_loops(code: &[Inst]) -> Vec<(u32, u32)> {
    let lp = loops(code);
    let mut out: Vec<(u32, u32)> = sites(code)
        .iter()
        .filter_map(|s| {
            let own = |&(t, b): &(u32, u32)| t <= s.at && s.at <= b && (1..=2 - s.vector as usize).contains(&code.iter().filter(|i| is_bvh(i) && (t..=b).contains(&i.off)).count());
            lp.iter().copied().filter(own).max_by_key(|&(t, b)| b - t)
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The walk-only instructions (the intersects and the LDS stack operations the walk keeps its
/// stack with: DS opcodes 26, 28 and 90, undocumented on the console) found outside every
/// walk loop. The reference executor never executes a walk, only the program around it, so
/// each of these is a program it cannot check.
/// Each walk loop as one region with a single entry and exit and the same lane activity at both
/// (lane A's opaque ranges): the loop span, plus, after a per-lane walk, the move that restores
/// exec from the mask saved before the loop (the loop leaves with its lanes switched off).
pub fn opaque_ranges(code: &[Inst]) -> Vec<(u32, u32)> {
    walk_loops(code)
        .into_iter()
        .map(|(first, last)| {
            let next = code.iter().position(|i| i.off == last).and_then(|k| code.get(k + 1));
            let restores = next.is_some_and(|i| matches!(i.name(), Some("s_mov_b32" | "s_mov_b64")) && dest(i) == Some(126));
            (first, if restores { next.unwrap().off } else { last })
        })
        .collect()
}

/// Where a walk's set-up begins: the load of the structure's descriptor whose address pair the
/// set-up shifts right by 8 (`s_lshr_b64 .., 8`: the 256-byte structure pointer, from which it
/// reads the console structure's header), searched back from the walk loop's first instruction,
/// not past the end of the walk before it. The ray query replaces everything from there.
pub fn setup_start(code: &[Inst], loop_first: u32) -> Option<u32> {
    use crate::structure::regs::regs;
    let at = code.iter().position(|i| i.off == loop_first)?;
    let floor = walk_loops(code).into_iter().filter(|l| l.1 < loop_first).map(|l| l.1).max().unwrap_or(0);
    (0..at).rev().take_while(|&k| code[k].off > floor).find_map(|k| {
        let i = &code[k];
        if name(i) != "s_lshr_b64" || i.f(15, 8) != 136 {
            return None;
        }
        let lo = i.f(7, 0);
        (0..k).rev().take(12).find(|&j| name(&code[j]).starts_with("s_load_dwordx") && regs(&code[j]).1.first() == Some(&lo)).map(|j| code[j].off)
    })
}

/// Scalar registers a region writes that later code reads before writing them again (in program
/// order): the region's scalar or mask outputs, which lane A's opaque regions must be told of
/// (masks) or which must be dead. A first reading: control flow after the region is not
/// followed, so lane A's check is the proof.
pub fn region_scalar_outputs(code: &[Inst], range: (u32, u32)) -> Vec<Reg> {
    region_outputs(code, range).into_iter().filter(|&r| r < V).collect()
}

/// Every register (scalar, mask, vector as V+n) a region writes that later code reads before
/// writing it again, in program order (the same first reading as `region_scalar_outputs`).
pub fn region_outputs(code: &[Inst], (first, last): (u32, u32)) -> Vec<Reg> {
    // Every register each instruction reads and writes, wide loads and implicit vcc included.
    use crate::structure::regs::regs;
    let written: BTreeSet<Reg> = code.iter().filter(|i| (first..=last).contains(&i.off)).flat_map(|i| regs(i).1).collect();
    written
        .into_iter()
        .filter(|&r| {
            for i in code.iter().filter(|i| i.off > last) {
                let (rd, wr) = regs(i);
                if rd.contains(&r) {
                    return true;
                }
                if wr.contains(&r) {
                    return false;
                }
            }
            false
        })
        .collect()
}

pub fn walk_ops_outside(code: &[Inst], spans: &[(u32, u32)]) -> Vec<u32> {
    code.iter()
        .filter(|i| is_bvh(i) || i.enc == Enc::Ds && matches!(i.op, 13 | 14 | 45) /* DS write, write2, read-exchange after the decoder fix (X-536) */)
        .filter(|i| !spans.iter().any(|&(t, b)| (t..=b).contains(&i.off)))
        .map(|i| i.off)
        .collect()
}

/// The walk sites of one program, in code order.
// exe: X-220, X-221 (intersect and instance-step counts), X-222 (the instance word at +48),
// X-223, X-224 (the literal-mask sites); X-225 (the other forms) is inferred.
pub fn sites(code: &[Inst]) -> Vec<Site> {
    let lp = loops(code);
    let bvh: Vec<usize> = (0..code.len()).filter(|&k| is_bvh(&code[k])).collect();
    let in_walk = |off: u32| lp.iter().any(|&(t, b)| t <= off && off <= b && bvh.iter().any(|&k| (t..=b).contains(&code[k].off)));
    let mut out = Vec::new();
    for (k, i) in code.iter().enumerate() {
        let scalar = name(i) == "s_cmp_eq_u32" && konst(i, i.f(15, 8)) == Some(6);
        let vector = i.enc == Enc::Vopc && name(i).starts_with("v_cmpx_eq_") && konst(i, i.f(8, 0)) == Some(6);
        if !(scalar || vector) || !in_walk(i.off) {
            continue;
        }
        let (test, mask) = mask_test(code, k).map_or((0, None), |(t, m)| (t, Some(m)));
        // The bottom-level loop: the one holding the site (per-lane walks) or the next intersect's.
        let inner_of = |off: u32| lp.iter().copied().filter(|&(t, b)| t <= off && off <= b).min_by_key(|&(t, b)| b - t);
        let inner = if vector {
            inner_of(i.off)
        } else {
            bvh.iter().map(|&b| code[b].off).find(|&o| o > i.off).and_then(inner_of)
        };
        let Some(inner) = inner else { continue };
        out.push(Site { at: i.off, vector, test, mask, inner, hit: hit_form(code, inner), ray: ray(code, &lp, i.off, vector) });
    }
    out
}

/// The walk's ray: the first intersect of the walk loop (the outermost loop holding the site and
/// only its own intersects: two for a wave-uniform walk, one per-lane) reads extent, origin and
/// direction (after the node pointer, 64-bit in the `bvh64` form). Origin and direction are the
/// registers holding the world-space ray through the loop: those the intersect reads when
/// nothing in the loop writes them before it, else the world copy a per-lane walk restores.
fn ray(code: &[Inst], lp: &[(u32, u32)], site: u32, vector: bool) -> Option<Ray> {
    let own = |&(t, b): &(u32, u32)| t <= site && site <= b && (1..=2 - vector as usize).contains(&code.iter().filter(|i| is_bvh(i) && (t..=b).contains(&i.off)).count());
    let (t, b) = lp.iter().copied().filter(own).max_by_key(|&(t, b)| b - t)?;
    let first = code.iter().find(|i| is_bvh(i) && (t..=b).contains(&i.off))?;
    let a = mimg_addresses(first);
    let k = if name(first).contains("64") { 2 } else { 1 };
    let writes = |r: Reg, range: std::ops::Range<u32>| code.iter().filter(move |i| range.contains(&i.off) && dest(i) == Some(r));
    // A per-lane walk moves the ray into an instance's space and back: before the intersect it
    // selects `v_cndmask r, r, w`, where w (never written in the loop) is the world-space ray.
    let world = |r: Reg| -> Option<Reg> {
        let pre: Vec<&Inst> = writes(r, t..first.off).collect();
        if pre.is_empty() {
            return Some(r);
        }
        let w = pre.iter().map(|i| cndmask(i).and_then(|(x, y, _)| [(x, y), (y, x)].into_iter().find(|&(s, _)| s == r).map(|(_, w)| w))).collect::<Option<BTreeSet<Reg>>>()?;
        let w = *w.iter().next().filter(|_| w.len() == 1)?;
        (w >= V && writes(w, t..b + 1).next().is_none()).then_some(w)
    };
    let three = |j: usize| -> Option<[Reg; 3]> { Some([world(a[j])?, world(a[j + 1])?, world(a[j + 2])?]) };
    Some(Ray { entry: t, origin: three(k + 1)?, dir: three(k + 4)?, extent: a[k] })
}

/// The instance word (id in bits 23:0, mask in 31:24) is the first dword of a load at instance
/// node + 48; its first reader after the site is the mask test.
fn mask_test(code: &[Inst], site: usize) -> Option<(u32, Mask)> {
    let near = |j: usize| (j as i64 - site as i64).unsigned_abs() as usize;
    let or48 = (site.saturating_sub(160)..(site + 40).min(code.len()))
        .filter(|&j| matches!(name(&code[j]), "s_or_b32" | "v_or_b32") && sources(&code[j]).iter().any(|&c| konst(&code[j], c) == Some(48)))
        .min_by_key(|&j| (j > site, near(j)))?;
    let (load, word) = (or48 + 1..(or48 + 150).min(code.len())).find_map(|j| {
        let l = &code[j];
        let at0 = match l.enc {
            Enc::Smem => name(l).starts_with("s_load_dwordx") && w1(l, 20, 0) == 0,
            Enc::Global => name(l).starts_with("global_load_dword") && l.f(11, 0) == 0,
            _ => false,
        };
        at0.then(|| (j, dest(l).unwrap()))
    })?;
    let mut cur = word;
    let mut shift: Option<u32> = None;
    let mut brev: Vec<(Reg, u32)> = Vec::new();
    for j in load.max(site) + 1..(load.max(site) + 200).min(code.len()) {
        let i = &code[j];
        if is_bvh(i) {
            return None;
        }
        let n = name(i);
        if n == "s_brev_b32" {
            if let Some(v) = konst(i, i.f(7, 0)) {
                brev.push((i.f(22, 16), v.reverse_bits()));
            }
        }
        let src = sources(i);
        if !src.contains(&cur) {
            if dest(i) == Some(cur) {
                return None;
            }
            continue;
        }
        let value = |c: u32| konst(i, c).or_else(|| brev.iter().rev().find(|b| b.0 == c).map(|b| b.1));
        let other: Vec<u32> = src.iter().copied().filter(|&c| c != cur).collect();
        let top = |c: u32| (c & c.wrapping_add(1) == 0 && (24..=31).contains(&(32 - c.leading_zeros()))).then(|| (0xffu32 << (32 - c.leading_zeros() - 24)) as u8);
        return Some((i.off, match n {
            "s_and_b32" | "v_and_b32" => {
                let o = other[0];
                match (value(o), shift) {
                    (Some(v), None) if v & 0xff_ffff == 0 && v != 0 => Mask::Known((v >> 24) as u8),
                    (Some(1), Some(k)) => Mask::Known(1 << (k - 24)),
                    (None, Some(k)) => Mask::Known((0xffu32 << (k - 24)) as u8),
                    (None, None) => Mask::Computed(o),
                    _ => return None,
                }
            }
            "s_lshr_b32" | "v_lshrrev_b32" => {
                let k = value(if n == "s_lshr_b32" { i.f(15, 8) } else { i.f(8, 0) })?;
                if !(24..=31).contains(&k) {
                    return None;
                }
                shift = Some(k);
                cur = dest(i)?;
                continue;
            }
            _ if n.contains("_cmp") && n.ends_with("_i32") && other.iter().any(|&o| matches!(value(o), Some(0) | Some(0xffff_ffff))) => Mask::Known(0x80),
            _ if n.contains("_cmp") && shift.is_some() && other.iter().any(|&o| value(o) == Some(0)) => Mask::Known((0xffu32 << (shift.unwrap() - 24)) as u8),
            _ if n.contains("_cmp") && n.contains("_u32") => other.iter().find_map(|&o| value(o).and_then(top)).map(Mask::Known)?,
            _ => return None,
        }));
    }
    None
}

/// First or closest: see `Hit`. `inner` is the bottom-level loop.
fn hit_form(code: &[Inst], (t, b): (u32, u32)) -> Hit {
    let body: Vec<&Inst> = code.iter().filter(|i| (t..=b).contains(&i.off)).collect();
    let Some(bvh) = body.iter().find(|i| is_bvh(i)) else { return Hit::Other };
    let addr = mimg_addresses(bvh);
    let mut extent: BTreeSet<Reg> = [addr[if name(bvh).contains("64") { 2 } else { 1 }]].into();
    for _ in 0..4 {
        for i in &body {
            if name(i) == "v_mov_b32" && i.f(8, 0) >= V && extent.contains(&dest(i).unwrap()) {
                extent.insert(i.f(8, 0));
            }
        }
    }
    let shrinks: Vec<usize> = (0..body.len()).filter(|&k| cndmask(body[k]).is_some() && extent.contains(&dest(body[k]).unwrap())).collect();
    if shrinks.is_empty() {
        return Hit::Other;
    }
    // States: a cndmask of two constants on the same predicate, near a shrink.
    let mut states = BTreeSet::new();
    for &k in &shrinks {
        let pred = cndmask(body[k]).unwrap().2;
        for j in k.saturating_sub(8)..(k + 8).min(body.len()) {
            if let Some((a, c, p)) = cndmask(body[j]) {
                if p == pred && konst(body[j], a).is_some() && konst(body[j], c).is_some() {
                    states.insert(dest(body[j]).unwrap());
                }
            }
        }
    }
    for _ in 0..2 {
        for i in &body {
            if let Some((a, c, _)) = cndmask(i) {
                if states.contains(&a) || states.contains(&c) {
                    states.insert(dest(i).unwrap());
                }
            }
        }
    }
    // The continue test: from a little before the last saveexec to the back-edge.
    let cut = body.iter().rposition(|i| name(i).starts_with("s_and_saveexec")).unwrap_or(body.len().saturating_sub(14));
    let compared = body[cut.saturating_sub(8)..].iter().any(|i| {
        name(i).starts_with("v_cmp") && {
            let s = sources(i);
            s.iter().any(|c| states.contains(c)) && s.iter().any(|&c| konst(i, c).is_some())
        }
    });
    if compared { Hit::First } else { Hit::Closest }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Program;

    /// Every walk program in the extracted containers (lane D's `shader-tool extract`); fails,
    /// never skips, when they are missing.
    pub(crate) fn walk_programs() -> Vec<(String, Vec<Inst>)> {
        let dir = crate::programs_dir();
        let census = std::fs::read_to_string(host::paths::sites_dir().parent().unwrap().join("shader-census.tsv")).expect("lane D's census");
        let head: Vec<&str> = census.lines().next().unwrap().split('\t').collect();
        let walk = head.iter().position(|h| *h == "walk").expect("a walk column");
        census
            .lines()
            .skip(1)
            .filter(|l| l.split('\t').nth(walk) == Some("1"))
            .map(|l| {
                let key = l.split('\t').next().unwrap().to_string();
                let p = Program::from_bytes(&std::fs::read(dir.join(format!("{key}.prog"))).expect("the program containers (shader-tool extract)")).unwrap();
                let code = crate::isa::decode(&p.code).unwrap();
                (key, code)
            })
            .collect()
    }

    /// WALK_LIST=1: per walk program, its size, sites, hit forms and masks (the tracer list).
    #[test]
    fn walk_program_list() {
        if std::env::var_os("WALK_LIST").is_none() {
            return;
        }
        let census = std::fs::read_to_string(host::paths::sites_dir().parent().unwrap().join("shader-census.tsv")).unwrap();
        let stage = |k: &str| census.lines().find(|l| l.starts_with(k)).and_then(|l| l.split(char::from(9)).nth(1)).unwrap_or("?").to_string();
        let mut rows: Vec<_> = walk_programs()
            .into_iter()
            .map(|(k, code)| {
                let s = sites(&code);
                let c = |h: Hit| s.iter().filter(|x| x.hit == h).count();
                let unknown = s.iter().filter(|x| x.mask.is_none()).count();
                (code.len(), k.clone(), stage(&k), s.len(), c(Hit::Closest), c(Hit::First), c(Hit::Other), unknown)
            })
            .collect();
        // WALK_SPANS=<key>,...: each walk region's loop span and set-up offsets.
        for (k, code) in walk_programs().into_iter().filter(|(k, _)| std::env::var("WALK_SPANS").is_ok_and(|o| o.split(',').any(|x| x == k))) {
            for (span, setup, alone) in lds::walk_setups(&code) {
                eprintln!("walk region {k} loop {:#x}..={:#x} set-up {setup:x?} stack-only {alone}", span.0, span.1);
                let at = code.iter().position(|i| i.off == span.1).unwrap_or(0);
                if let Some(r) = opaque_ranges(&code).into_iter().find(|r| r.0 == span.0) {
                    eprintln!("  opaque range {:#x}-{:#x} outputs {:?}", r.0, r.1, region_outputs(&code, r).iter().map(|&x| emit::name(x)).collect::<Vec<_>>());
                    if let Some(st) = setup_start(&code, r.0) {
                        eprintln!("  with its set-up {:#x}-{:#x} outputs {:?}", st, r.1, region_outputs(&code, (st, r.1)).iter().map(|&x| emit::name(x)).collect::<Vec<_>>());
                    }
                }
                let around: Vec<String> = code[at.saturating_sub(2)..(at + 5).min(code.len())].iter().map(|i| format!("{:x} {} d{} s{}", i.off, i.name().unwrap_or("?"), i.f(22, 16), i.f(7, 0))).collect();
                eprintln!("  at its end: {around:?}");
            }
        }
        // WALK_OPS=<key>@<first>-<last>: the mnemonics there, one per line (to set against a
        // listing the console compiler makes from known source).
        // Several ranges: comma-separated; each block starts with a "range" line.
        if let Ok(all) = std::env::var("WALK_OPS") {
            let progs = walk_programs();
            for at in all.split(',') {
                let (k, r) = at.split_once('@').unwrap();
                let (a, b) = r.split_once('-').unwrap();
                let h = |x: &str| u32::from_str_radix(x.trim_start_matches("0x"), 16).unwrap();
                let (_, code) = progs.iter().find(|(x, _)| x == k).unwrap();
                println!("range {at}");
                for i in code.iter().filter(|i| (h(a)..=h(b)).contains(&i.off)) {
                    // WALK_OPS_REGS=1: the destination and sources too (registers: v as 256+n).
                    let regs = if std::env::var_os("WALK_OPS_REGS").is_some() {
                        let (r, w) = crate::structure::regs::regs(i);
                        format!(" w {w:?} r {r:?}")
                    } else {
                        String::new()
                    };
                    match i.lit {
                        Some(l) => println!("{:x} {} lit {l:#x}{regs}", i.off, i.name().unwrap_or("?")),
                        None => println!("{:x} {}{regs}", i.off, i.name().unwrap_or("?")),
                    }
                }
            }
        }
        // WALK_CODE=<raw code file>: the same for code from elsewhere (a container's program):
        // its sites, and each walk region with its set-up and outputs.
        if let Ok(path) = std::env::var("WALK_CODE") {
            let code = crate::isa::decode(&std::fs::read(&path).unwrap()).unwrap();
            for s in sites(&code) {
                println!("site {s:x?}");
            }
            for r in opaque_ranges(&code) {
                let st = setup_start(&code, r.0);
                println!("region {:#x}-{:#x} set-up {st:x?} outputs {:?}", r.0, r.1, region_outputs(&code, r).iter().map(|&x| emit::name(x)).collect::<Vec<_>>());
            }
        }
        // WALK_SITES=<key>: each site as `sites` finds it.
        if let Ok(ks) = std::env::var("WALK_SITES") {
            for (k, code) in walk_programs().into_iter().filter(|(x, _)| ks.split(',').any(|k| k == x)) {
                for s in sites(&code) {
                    println!("site {k} {s:x?}");
                }
            }
        }
        // WALK_AT=<key>@<offset>: the instruction there, its sources and each source's writers.
        if let Ok(at) = std::env::var("WALK_AT") {
            let (k, off) = at.split_once('@').unwrap();
            let off = u32::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
            let (_, code) = walk_programs().into_iter().find(|(x, _)| x == k).unwrap();
            let pred = lds::predecessors(&lds::successors(&code));
            let i = code.iter().position(|i| i.off == off).unwrap();
            eprintln!("at {off:#x}: {} sources {:?}", code[i].name().unwrap_or("?"), sources(&code[i]));
            // Scalar sources: their writers before it in program order (the last few).
            for r in sources(&code[i]).into_iter().filter(|&r| r < 106) {
                let w: Vec<(u32, &str)> = code[..i].iter().filter(|j| dest(j) == Some(r)).map(|j| (j.off, j.name().unwrap_or("?"))).collect();
                eprintln!("  s{r} written before, in order: {:x?}", &w[w.len().saturating_sub(6)..]);
            }
            for r in sources(&code[i]).into_iter().chain([106, 107]) {
                let (w, start) = lds::producers(&code, &pred, i, r);
                eprintln!("  r{r}: written at {:x?} (reaches the start: {start})", w.iter().map(|&j| (code[j].off, code[j].name().unwrap_or("?"))).collect::<Vec<_>>());
            }
        }
        rows.sort();
        for r in rows.iter().rev() {
            eprintln!("walk program {} stage {} instructions {} sites {} closest {} first {} other {} mask unknown {}", r.1, r.2, r.0, r.3, r.4, r.5, r.6, r.7);
        }
    }

    #[test]
    #[ignore = "requires external shader-census.tsv and extracted programs"]
    fn every_walk_site_has_its_mask() {
        let progs = walk_programs();
        assert_eq!(progs.len(), 64);
        let (mut n, mut vector, mut i32w, mut i64w) = (0, 0, 0, 0);
        let mut known = 0;
        let mut computed = 0;
        let mut first = 0;
        let mut closest = 0;
        let mut rays = 0;
        for (key, code) in &progs {
            i32w += code.iter().filter(|i| name(i) == "image_bvh_intersect_ray").count();
            i64w += code.iter().filter(|i| name(i) == "image_bvh64_intersect_ray").count();
            for s in sites(code) {
                if std::env::var_os("WALKS_DUMP").is_some() {
                    eprintln!("site\t{key}\t{:x}\t{:?}\t{:?}", s.at, s.mask, s.hit);
                }
                n += 1;
                vector += s.vector as usize;
                match s.mask {
                    Some(Mask::Known(_)) => known += 1,
                    Some(Mask::Computed(_)) => computed += 1,
                    None => panic!("{key} site {:#x}: mask not recognised", s.at),
                }
                match s.hit {
                    Hit::First => first += 1,
                    Hit::Closest => closest += 1,
                    Hit::Other => {}
                }
                rays += s.ray.is_some() as usize;
                if std::env::var_os("WALKS_DUMP").is_some() {
                    eprintln!("ray\t{key}\t{:x}\t{:?}", s.at, s.ray);
                }
            }
        }
        eprintln!("sites {n} (vector {vector}), masks known {known} computed {computed}, hits first {first} closest {closest}, rays {rays}");
        // Every intersect belongs to exactly one site: two per wave-uniform site, one per lane walk.
        assert_eq!(2 * (n - vector), i32w);
        assert_eq!(vector, i64w);
        assert_eq!(known + computed, n);
        // The hit form is a pattern reading; both forms must occur (each can fire).
        assert!(first > 0 && closest > 0);
        // The walk-only instructions stay inside the walk loops.
        let spans: Vec<Vec<(u32, u32)>> = progs.iter().map(|(_, c)| walk_loops(c)).collect();
        let outside: Vec<(&String, Vec<u32>)> = progs.iter().zip(&spans).map(|((k, c), sp)| (k, walk_ops_outside(c, sp))).filter(|(_, v)| !v.is_empty()).collect();
        for (k, v) in &outside {
            eprintln!("walk-only instructions outside a walk loop: {k} at {:x?}", &v[..v.len().min(6)]);
        }
        eprintln!("programs with walk-only instructions outside their walk loops: {}", outside.len());
        // How far before the next walk loop's head each one sits (instructions), or after the last.
        let mut near = std::collections::BTreeMap::<&str, usize>::new();
        for ((k, c), sp) in progs.iter().zip(&spans) {
            let heads: Vec<u32> = sp.iter().map(|l| l.0).collect();
            for off in walk_ops_outside(c, sp) {
                let at = |o: u32| c.partition_point(|i| i.off < o);
                let gap = heads.iter().filter(|&&h| h > off).map(|&h| at(h) - at(off)).min();
                let class = match gap { Some(g) if g <= 24 => "within 24 before a walk loop", Some(g) if g <= 200 => "24-200 before a walk loop", Some(_) => "farther before a walk loop", None => "after every walk loop" };
                *near.entry(class).or_default() += 1;
                let _ = k;
            }
        }
        eprintln!("walk-only instructions outside walk loops, by place: {near:?}");
        // Orchestrator's rule: nothing outside a walk region uses the walk-only instructions. It
        // is false in these programs (stack set-up before the loop, and LDS use elsewhere), so
        // the region must take the set-up in, and the rest are counted as uncheckable.
        assert_eq!(outside.len(), 30);
        // Rays found at 305 of 319 wave-uniform and 72 of 78 per-lane sites; the other 20 write
        // the ray in the loop some other way (WALKS_DUMP lists them).
        assert_eq!(rays, 377);
    }
}

