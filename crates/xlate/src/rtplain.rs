//! (lane F) The plain form of a per-lane walk (`VICTORY_RT_PLAIN`, with native ray tracing): one
//! hardware ray query, and the title's own per-node code run on each candidate it gives, as a PC
//! title's `Proceed` loop runs its any-hit test.
//!
//! The kit's per-lane walk (shape A, `crate::rtsites`) with an inline any-hit lambda has one
//! loop: pop a node, test it, then the code for the node's kind: an instance (its setup: the
//! ray into object space, the BLAS base, the instance's flags), a triangle (the range and face
//! tests, opaque or the title's accept code, the commit), a box (push the children). Its code
//! from the "back to the TLAS" restore (`v_cmp_eq_u32 vcc, 4, S`) to the end of the node's
//! work (the target of the `s_cbranch_execz` after `v_cmpx_eq_u32 exec, 3, S`) is the per-node
//! code, C. The plain form runs C twice for each candidate the query gives: as an instance visit
//! (S = 4, the node the candidate's instance record) and as a triangle visit (S = 3, the node
//! the candidate's triangle), with the node test's result the candidate's. The title commits in
//! its own registers; the query commits when the title's committed distance changed. Opaque
//! geometry commits in hardware; a hardware hit the title never saw goes through C once more
//! after the query ends (phase 1), so the title's committed registers hold it.
//!
//! ```text
//! P (the way into the loop)  ->  s_branch S
//! S: P; victory_rt_ptrace F <- [TLAS base, world ray, tmin, extent, flags, mask]
//!    phase = 0; save exec; L = exec
//! L: exec = L; victory_rt_pnext phase <- [F, phase, extent]  (0 a candidate, 1 the unseen hit, 2 done)
//!    v_cmpx_ne_u32 exec, 2, phase; L = exec; s_cbranch_execz X
//!    T = extent
//!    victory_rt_pinst N <- [TLAS base, phase]; S = 4; C (its test: victory_rt_ptest)
//!    exec = L; victory_rt_ptri N <- [B, phase]; S = 3; C
//!    exec = L; victory_rt_pcommit [T, extent, phase]; s_branch L
//! X: restore exec; S = 0; s_branch to the walk's exit
//! ```
//!
//! Images stay: the title's code reads the instance records and triangle nodes the host writes
//! (`crate::nativert`); only the tree walk, its stack and its node tests are gone.

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};
use crate::ir::Reg;
use crate::rtsites::{self, Shape, Site};
use crate::rtverify::{Asm, EXEC_LO, LiveAfter, Rewritten, S_BRANCH, S_CBRANCH_EXECZ, S_NOP, is_sopp_branch, pseudo, s_mov, sopp, v_mov, walk_body_from};
use std::collections::HashSet;

pub(crate) const PTRACE: u32 = 0xF4;
pub(crate) const PNEXT: u32 = 0xF5;
pub(crate) const PINST: u32 = 0xF6;
pub(crate) const PTRI: u32 = 0xF7;
pub(crate) const PTEST: u32 = 0xF8;
pub(crate) const PCOMMIT: u32 = 0xF9;

/// VGPRs past the program's own.
const TEMPS: u32 = 14;

/// One walk's plain form, from its code.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The loop's first instruction and its exit.
    pub first: usize,
    pub exit: usize,
    /// The per-node code: `[c0, c1)`.
    pub c0: usize,
    pub c1: usize,
    /// The node test, and its four result VGPRs.
    pub test: usize,
    pub data: u32,
    /// The node pointer, the walk's status (3 go on, 4 back to the TLAS), the base the node
    /// pointer is from (address >> 8).
    pub node: u32,
    pub status: u32,
    pub base: u32,
    /// What the restore puts in the base (the TLAS image's), the origin and the direction.
    pub tlas: Operand,
    pub origin: [Operand; 3],
    pub dir: [Operand; 3],
    /// The committed distance (the extent), the minimum distance.
    pub extent: u32,
    pub tmin: Option<u32>,
    /// The instance mask the title tests records against.
    pub mask: Mask,
    /// The walk stops at its first accepted hit: its node work sets the status to 0 (stop) or 3
    /// by the accept (`v_cndmask_b32 S, 0, 3, _` past the node test), as the kit's code for
    /// `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` does.
    pub first_hit: bool,
}

/// An instance mask: a literal, or an SGPR the walk does not write.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mask {
    Literal(u8),
    Sgpr(u8),
}

fn vreg(o: &Operand) -> Option<u32> {
    match *o {
        Operand::Vector { reg, .. } => Some(u32::from(reg)),
        _ => None,
    }
}

fn is_const(o: &Operand, v: u8) -> bool {
    // Inline integers 0-64 are codes 128-192.
    matches!(*o, Operand::Const(c) if c == 128 + v)
}

/// `v_mov_b32 v<d>, <o>` (a literal takes its dword).
fn mov_from(d: u32, o: &Operand) -> Result<Vec<u32>, &'static str> {
    Ok(match *o {
        Operand::Scalar { code, .. } => vec![v_mov(d, u32::from(code))],
        Operand::Vector { reg, .. } => vec![v_mov(d, 256 + u32::from(reg))],
        Operand::Const(c) => vec![v_mov(d, u32::from(c))],
        Operand::Literal(v) => vec![v_mov(d, 255), v],
        Operand::Attr { .. } => return Err("an attribute in the walk's restore"),
    })
}

/// The plain form of `site`, or why not.
pub fn plan(list: &[Instruction], code_len: usize, site: &Site, wave64: bool) -> Result<Plan, &'static str> {
    if site.shape != Shape::A || site.top_loop.is_some() {
        return Err("not a per-lane walk");
    }
    let [test] = site.tests[..] else { return Err("not one node test") };
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let (first, exit) = (site.lane_loop.0, site.exit);
    let kt = at(test);
    // The status test nearest before the node test: `v_cmpx_eq_u32 exec, 3, S`, or (the restore
    // having taken 3 from S) `v_cmp_gt_u32 vcc, 2, S` and `s_and_saveexec _, vcc`; then its skip.
    // And the restore's `v_cmp_eq_u32 vcc, 4, S` nearest before.
    let gate = |k: usize| -> Option<(u32, usize, bool)> {
        let Fields::Valu(v) = list[k].fields(wave64) else { return None };
        match list[k].name()? {
            "v_cmpx_eq_u32" if v.src.len() == 2 && is_const(&v.src[0], 3) => Some((vreg(&v.src[1])?, k + 1, false)),
            "v_cmp_gt_u32" if v.src.len() == 2 && is_const(&v.src[0], 2) && list.get(k + 1)?.name()?.starts_with("s_and_saveexec_b") => Some((vreg(&v.src[1])?, k + 2, true)),
            _ => None,
        }
    };
    let (kx, (gated, kskip, minus3)) = (at(first)..kt).rev().find_map(|k| gate(k).map(|g| (k, g))).ok_or("no status test before the node test")?;
    // The status the restore compares: the gated register, or the one it is selected from.
    let k0 = (at(first)..kx).rev().find(|&k| list[k].name() == Some("v_cmp_eq_u32") && matches!(list[k].fields(wave64), Fields::Valu(ref v) if v.src.len() == 2 && is_const(&v.src[0], 4) && vreg(&v.src[1]).is_some())).ok_or("no restore before the status test")?;
    let Fields::Valu(ref eq) = list[k0].fields(wave64) else { unreachable!() };
    let status = vreg(&eq.src[1]).unwrap();
    // The restore: `v_cndmask_b32 D, D, X, vcc` between them.
    let mut restore: Vec<(u32, Operand)> = Vec::new();
    for i in &list[k0 + 1..kx] {
        let Fields::Valu(v) = i.fields(wave64) else { continue };
        if i.name() == Some("v_cndmask_b32") && v.src.len() == 3 && let Some(d) = v.dst.as_ref().and_then(vreg) && vreg(&v.src[0]) == Some(d) && v.neg == 0 && v.abs == 0 {
            restore.push((d, v.src[1]));
        }
    }
    let from = |r: u32| restore.iter().find(|x| x.0 == r).map(|x| x.1);
    // -3 is inline code 195.
    let less3 = list[k0 + 1..kx].iter().any(|i| i.name() == Some("v_add_nc_u32") && matches!(i.fields(wave64), Fields::Valu(ref v) if v.dst.as_ref().and_then(vreg) == Some(status) && matches!(v.src.as_slice(), [Operand::Const(195), x] if vreg(x) == Some(status))));
    // `v_cndmask_b32 G, S, 3, vcc`: the gated register selected from the status.
    let selected = list[k0 + 1..kx].iter().any(|i| i.name() == Some("v_cndmask_b32") && matches!(i.fields(wave64), Fields::Valu(ref v) if v.dst.as_ref().and_then(vreg) == Some(gated) && v.src.len() == 3 && vreg(&v.src[0]) == Some(status) && is_const(&v.src[1], 3)));
    let ok = match (minus3, gated == status) {
        (true, true) => less3,
        (false, true) => from(status).is_some_and(|o| is_const(&o, 3)),
        (false, false) => selected,
        (true, false) => false,
    };
    if !ok {
        return Err("the restore does not set the status to go on");
    }
    // The end of the node's work: where the status test's skip goes.
    let skip = list.get(kskip).filter(|i| i.name() == Some("s_cbranch_execz")).ok_or("no skip after the status test")?;
    let Ok(Flow::Branch(c1)) = gfx10::control(skip, code_len, |a| list[..at(a)].last()) else { return Err("the status test's skip") };
    let (c0, k1) = (list[k0].offset, at(c1));
    if !(test < c1 && c1 < exit) || list.get(k1).is_none_or(|i| i.offset != c1) {
        return Err("the node test outside the node's work");
    }
    // The node test's result and its node address: `v_add_co_u32 lo, _, X, N` with X from
    // `v_lshlrev_b64 X, 5, B` (the base, address >> 8, in units of 8 bytes).
    let Fields::Image { data, ref addr, .. } = list[kt].fields(wave64) else { return Err("the node test's fields") };
    let data = vreg(&data).ok_or("the node test's result")?;
    let lo = addr.first().and_then(vreg).ok_or("the node test's address")?;
    let writer = |r: u32, before: usize| (kx..before).rev().find(|&k| crate::ir::effects_of(&list[k], wave64, 256).is_some_and(|(_, w)| w.contains(&Reg::V(r as u8))));
    let ka = writer(lo, kt).ok_or("no node address")?;
    let Fields::Valu(ref add) = list[ka].fields(wave64) else { return Err("the node address") };
    if list[ka].name() != Some("v_add_co_u32") || add.src.len() != 2 {
        return Err("the node address is not base + node");
    }
    let (a, b) = (vreg(&add.src[0]).ok_or("the node address")?, vreg(&add.src[1]).ok_or("the node address")?);
    let shifted = |r: u32| -> Option<u32> {
        let k = writer(r, ka)?;
        let Fields::Valu(v) = list[k].fields(wave64) else { return None };
        (list[k].name() == Some("v_lshlrev_b64") && is_const(&v.src[0], 5)).then(|| vreg(&v.src[1])).flatten()
    };
    let (node, base) = match (shifted(a), shifted(b)) {
        (Some(base), None) => (b, base),
        (None, Some(base)) => (a, base),
        _ => return Err("the node address is not base + node"),
    };
    let tlas = from(base).ok_or("the restore does not set the base")?;
    let world = |r: &[u8; 3]| -> Result<[Operand; 3], &'static str> {
        let v: Vec<Operand> = r.iter().map(|&x| from(u32::from(x)).ok_or("the restore does not set the world ray")).collect::<Result<_, _>>()?;
        Ok([v[0], v[1], v[2]])
    };
    let (origin, dir) = (world(&site.ray.origin)?, world(&site.ray.direction)?);
    // Flow in the node's work stays in it.
    for i in &list[k0..k1] {
        match gfx10::control(i, code_len, |a| list[..at(a)].last()).map_err(|_| "the node's work does not decode")? {
            Flow::Jump(t) | Flow::Branch(t) if t < c0 || t > c1 || !is_sopp_branch(i) => return Err("the node's work branches out"),
            Flow::Stop => return Err("the node's work ends the program"),
            _ => {}
        }
        if i.name().is_some_and(|n| n.starts_with("image_bvh")) && i.offset != test {
            return Err("a second node test in the node's work");
        }
    }
    let mask = instance_mask(&list[k0..k1], wave64).or(match site.mask {
        rtsites::Mask::Literal(m) => Some(Mask::Literal(m)),
        _ => None,
    });
    let mask = mask.ok_or("the instance mask is not known")?;
    if let Mask::Sgpr(m) = mask
        && list[at(first)..at(exit)].iter().any(|i| crate::ir::effects_of(i, wave64, 256).is_some_and(|(_, w)| w.contains(&Reg::S(m))))
    {
        return Err("the instance mask's SGPR changes in the walk");
    }
    let first_hit = list[kt + 1..k1].iter().any(|i| {
        i.name() == Some("v_cndmask_b32")
            && matches!(i.fields(wave64), Fields::Valu(ref v) if v.dst.as_ref().and_then(vreg).is_some_and(|d| d == status || d == gated) && v.src.len() == 3 && (is_const(&v.src[0], 0) && is_const(&v.src[1], 3) || is_const(&v.src[0], 3) && is_const(&v.src[1], 0)))
    });
    Ok(Plan {
        first_hit,
        first,
        exit,
        c0,
        c1,
        test,
        data,
        node,
        status,
        base,
        tlas,
        origin,
        dir,
        extent: u32::from(site.ray.extent),
        tmin: site.tmin.map(u32::from),
        mask,
    })
}

/// The instance mask of the instance setup in `code` (a node's work): its test of the record's
/// +48 dword (the first of the `global_load_dwordx4` of the node's +48): `2^k - 1 < R` or `R >> k`
/// (the top 32 - k bits, k 24 up), `R & M << 24` tested against 0, or `R & X` with `X = s_lshl_b32 M, 24` (an SGPR). None
/// if there is no such test, or two that differ.
fn instance_mask(code: &[Instruction], wave64: bool) -> Option<Mask> {
    let r = code.iter().find_map(|i| match i.fields(wave64) {
        Fields::Flat { dst: Some(Operand::Vector { reg, dwords: 4 }), .. } if i.name() == Some("global_load_dwordx4") => Some(u32::from(reg)),
        _ => None,
    })?;
    let mut found = None;
    for i in code {
        let Fields::Valu(v) = i.fields(wave64) else { continue };
        let m = match (i.name(), v.src.as_slice()) {
            // `2^k - 1 < R`, k 24 up: the top 32 - k bits.
            (Some("v_cmp_lt_u32"), [Operand::Literal(l), x]) if vreg(x) == Some(r) && (24..32).any(|k| *l == (1u32 << k) - 1) => Mask::Literal((0xFFu32 << (l.trailing_ones() - 24)) as u8),
            (Some("v_and_b32"), [Operand::Literal(m), x]) if vreg(x) == Some(r) && m & 0xFF_FFFF == 0 => Mask::Literal((m >> 24) as u8),
            // `X = R >> k`, k 24 up: tested against 0 (the top 32 - k bits), or first and'ed with
            // a 0/1 select (bit k alone).
            (Some("v_lshrrev_b32"), [Operand::Const(c), y]) if vreg(y) == Some(r) && (128 + 24..=128 + 31).contains(c) => {
                let k = u32::from(*c - 128);
                let x = v.dst.as_ref().and_then(vreg)?;
                let here = code.iter().position(|j| j.offset == i.offset)?;
                let reads_x = |j: &Instruction| crate::ir::effects_of(j, wave64, 256).is_some_and(|(r, _)| r.contains(&Reg::V(x as u8)));
                let user = code[here + 1..].iter().find(|j| reads_x(j))?;
                let Fields::Valu(u) = user.fields(wave64) else { return None };
                match user.name()? {
                    "v_cmp_ne_u32" | "v_cmpx_ne_u32" if u.src.len() == 2 && is_const(&u.src[0], 0) => Mask::Literal((0xFFu32 << (k - 24)) as u8),
                    "v_and_b32" if u.src.len() == 2 => {
                        let z = u.src.iter().filter_map(vreg).find(|&z| z != x)?;
                        let sel = code[..here + 1 + code[here + 1..].iter().position(|j| j.offset == user.offset)?].iter().rev().find(|j| crate::ir::effects_of(j, wave64, 256).is_some_and(|(_, w)| w.contains(&Reg::V(z as u8))))?;
                        match (sel.name(), sel.fields(wave64)) {
                            (Some("v_cndmask_b32"), Fields::Valu(sv)) if sv.src.len() == 3 && is_const(&sv.src[0], 0) && is_const(&sv.src[1], 1) => Mask::Literal((1u32 << (k - 24)) as u8),
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            (Some("v_and_b32"), [Operand::Scalar { code: x, .. }, y]) if vreg(y) == Some(r) => {
                // The shift nearest before it.
                let here = code.iter().position(|j| j.offset == i.offset)?;
                let shl = code[..here].iter().rev().find(|j| crate::ir::effects_of(j, wave64, 256).is_some_and(|(_, w)| w.contains(&Reg::S(*x))))?;
                match (shl.name(), shl.fields(wave64)) {
                    (Some("s_lshl_b32"), Fields::Sop { src, .. }) if matches!(src.as_slice(), [Operand::Scalar { .. }, c] if is_const(c, 24)) => {
                        let Operand::Scalar { code: m, .. } = src[0] else { unreachable!() };
                        Mask::Sgpr(m)
                    }
                    _ => return None,
                }
            }
            _ => continue,
        };
        if found.is_some_and(|f| f != m) {
            return None;
        }
        found = Some(m);
    }
    found
}

/// Whether `i` is an `s_branch` from outside `p`'s loop into it.
fn jump_in_of(list: &[Instruction], code_len: usize, p: &Plan, i: &Instruction) -> bool {
    let at = |off: usize| list.partition_point(|x| x.offset < off);
    i.name() == Some("s_branch") && (i.offset < p.first || i.offset >= p.exit) && matches!(gfx10::control(i, code_len, |a| list[..at(a)].last()), Ok(Flow::Jump(x)) if x >= p.first && x < p.exit)
}

/// What the stub leaves in the registers the code after the walk reads of the loop's
/// ([`LiveAfter`]): the per-node code's (the title's committed values and its own state) as the
/// copies leave them; the status 0 (done); what only the rest of the loop writes (the iteration
/// budget's cut-off marker, the node pointer, the stack), 0: a query always finishes. The
/// registers to zero, or why not (a committed result the rest writes, a special register).
fn zeros(list: &[Instruction], wave64: bool, live: &LiveAfter, p: &Plan, committed: &[u8], body: &HashSet<usize>, gone: &[(&HashSet<usize>, usize, &[Reg])]) -> Result<Vec<Reg>, String> {
    let writes = |r: Reg, c: bool| list.iter().filter(|i| body.contains(&i.offset) && (i.offset >= p.c0 && i.offset < p.c1) == c).any(|i| crate::ir::effects_of(i, wave64, 256).is_some_and(|(_, w)| w.contains(&r)));
    let status = Reg::V(p.status as u8);
    let mut z = Vec::new();
    for (r, at) in live.reads(body, gone) {
        if r == status || !writes(r, false) {
            continue;
        }
        // Written by the per-node code too: a kit register it reuses as scratch on paths that go
        // round again (the walk's own registers are what the rest writes), unless it is one of the
        // committed results.
        if writes(r, true) && matches!(r, Reg::V(v) if committed.contains(&v)) {
            return Err(format!("{r:?} read at {at:#x}, a committed result the rest of the loop writes"));
        }
        if !matches!(r, Reg::V(_) | Reg::S(0..=105)) {
            return Err(format!("{r:?} read at {at:#x}"));
        }
        z.push(r);
    }
    Ok(z)
}

/// The program's walks that `wanted` names (by their loop's first instruction: `Some(None)` its
/// own hit form, `Some(Some(closest))` one given) in plain form, where their plan holds; the
/// others stay as they are, named in `skipped`.
/// `sites` are the program's (found before any other rewrite moved code: offsets inside the
/// loops are the same).
pub fn rewrite(code: &[u8], wave64: bool, vgprs: u16, sites: &[Site], wanted: &dyn Fn(usize) -> Option<Option<bool>>) -> Result<Rewritten, ShaderError> {
    let mut out = Rewritten { code: code.to_vec(), vgprs, sites: 0, skipped: Vec::new() };
    let chosen: Vec<(&Site, Option<bool>)> = sites.iter().filter_map(|s| wanted(s.lane_loop.0).map(|c| (s, c))).collect();
    if chosen.is_empty() {
        return Ok(out);
    }
    if u32::from(vgprs) + TEMPS > 256 {
        out.skipped.extend(chosen.iter().map(|(s, _)| (s.pop, "too few free VGPRs")));
        return Ok(out);
    }
    let list = gfx10::decode(code)?;
    let live = LiveAfter::new(code, wave64, vgprs)?;
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    // Two free lane masks (aligned pairs in wave64): codes 0-105 nothing names.
    let mut used = [false; 128];
    for i in &list {
        if let Some((r, w)) = crate::ir::effects_of(i, wave64, vgprs) {
            for x in r.into_iter().chain(w) {
                if let Reg::S(c) = x {
                    used[usize::from(c.min(127))] = true;
                }
            }
        }
    }
    let width = if wave64 { 2 } else { 1 };
    let free: Vec<u32> = (0..106u32).step_by(width).filter(|&c| (c..c + width as u32).all(|x| !used[x as usize])).take(2).collect();
    let [s_save, s_lanes] = free[..] else {
        out.skipped.extend(chosen.iter().map(|(s, _)| (s.pop, "no free SGPRs")));
        return Ok(out);
    };
    // `s_mov_b32` / `s_mov_b64` of a lane mask.
    let mask_mov = |d: u32, s: u32| if wave64 { 0xBE80_0400 | d << 16 | s } else { s_mov(d, s) };
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let t = u32::from(vgprs);
    let (t_base, t_ray, t_tmin, t_flags, t_found, t_phase, t_before, t_out, t_mask) = (t, t + 1, t + 7, t + 8, t + 9, t + 10, t + 11, t + 12, t + 13);
    // Each chosen walk's plan and way in.
    let mut ready: Vec<(&Site, bool, Plan, &Instruction, HashSet<usize>)> = Vec::new();
    for &(site, closest) in &chosen {
        let p = match plan(&list, code.len(), site, wave64) {
            Ok(p) => p,
            Err(why) => {
                out.skipped.push((site.pop, why));
                continue;
            }
        };
        // The way in: the instruction falling into the loop, or the one `s_branch` into it.
        let k = at(p.first);
        let jump_in = |i: &Instruction| i.name() == Some("s_branch") && (i.offset < p.first || i.offset >= p.exit) && matches!(gfx10::control(i, code.len(), |a| list[..at(a)].last()), Ok(Flow::Jump(x)) if x >= p.first && x < p.exit);
        let falls = !matches!(gfx10::control(&list[k - 1], code.len(), |a| list[..at(a)].last()), Ok(Flow::Jump(_) | Flow::Stop));
        let jumps: Vec<&Instruction> = list.iter().filter(|i| jump_in(i)).collect();
        let before = match (falls, jumps.as_slice()) {
            (true, []) => &list[k - 1],
            (false, [j]) => *j,
            _ => {
                out.skipped.push((site.pop, "not one way into the walk's loop"));
                continue;
            }
        };
        let Ok(body) = walk_body_from(&list, code.len(), p.first, p.exit, before) else {
            out.skipped.push((site.pop, "the walk's loop is entered from elsewhere"));
            continue;
        };
        let into_loop = jump_in(before);
        let n = before.name().unwrap_or("");
        if !into_loop && (is_sopp_branch(before) || n.starts_with("s_getpc") || n.starts_with("s_setpc") || n == "s_endpgm" || n.starts_with("victory_") || before.words.len() > 2) {
            out.skipped.push((site.pop, "the instruction before the walk's loop cannot move"));
            continue;
        }
        let closest = closest.unwrap_or(!p.first_hit);
        ready.push((site, closest, p, before, body));
    }
    // What each hands on, the others' loops gone (never run; their stubs always write their
    // status and what they zero). A walk refused runs its loop; what a stub zeroes can grow: so
    // asked again until nothing changes (refusals stay).
    let mut zeros_of: Vec<Result<Vec<Reg>, String>> = vec![Ok(Vec::new()); ready.len()];
    for _ in 0..8 {
        let writes: Vec<Vec<Reg>> = ready.iter().zip(&zeros_of).map(|(r, z)| z.as_ref().map_or(Vec::new(), |z| z.iter().copied().chain([Reg::V(r.2.status as u8)]).collect())).collect();
        let mut changed = false;
        for n in 0..ready.len() {
            if zeros_of[n].is_err() {
                continue;
            }
            let gone: Vec<(&HashSet<usize>, usize, &[Reg])> = ready.iter().enumerate().filter(|(m, _)| *m != n && zeros_of[*m].is_ok()).map(|(m, r)| (&r.4, r.3.offset, writes[m].as_slice())).collect();
            let z = zeros(&list, wave64, &live, &ready[n].2, &ready[n].0.committed, &ready[n].4, &gone);
            changed |= z != zeros_of[n];
            zeros_of[n] = z;
        }
        if !changed {
            break;
        }
    }
    for ((site, closest, p, before, _), z) in ready.into_iter().zip(zeros_of) {
        let zeros = match z {
            Ok(z) => z,
            Err(why) => {
                if std::env::var_os("VICTORY_RT_PLAIN_WHY").is_some() {
                    eprintln!("rt plain: pop {:#x}: {why}", site.pop);
                }
                out.skipped.push((site.pop, "the code after the walk reads a value of the loop's it cannot have"));
                continue;
            }
        };
        let into_loop = jump_in_of(&list, code.len(), &p, before);
        let undo = (asm.words.len(), asm.fixups.len(), asm.labels.len());
        let s = asm.here();
        if !into_loop {
            asm.words.extend(&before.words);
        }
        let mut ops = mov_from(t_base, &p.tlas);
        for (n, o) in p.origin.iter().chain(&p.dir).enumerate() {
            ops = ops.and_then(|mut w| {
                w.extend(mov_from(t_ray + n as u32, o)?);
                Ok(w)
            });
        }
        let Ok(ops) = ops else {
            out.skipped.push((site.pop, "the restore's sources"));
            continue;
        };
        asm.words.extend(ops);
        asm.words.push(v_mov(t_tmin, p.tmin.map_or(128, |r| 256 + r)));
        // RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (4) for a first-hit walk.
        asm.words.push(v_mov(t_flags, if closest { 128 } else { 132 }));
        match p.mask {
            Mask::Literal(m) => asm.words.extend([v_mov(t_mask, 255), u32::from(m)]),
            Mask::Sgpr(s) => asm.words.push(v_mov(t_mask, u32::from(s))),
        }
        let ray: Vec<u32> = (0..6).map(|n| t_ray + n).collect();
        let mut a = vec![t_base];
        a.extend(&ray);
        a.extend([t_tmin, p.extent, t_flags, t_mask]);
        asm.words.extend(pseudo(PTRACE, t_found, 0x1, &a, 0));
        asm.words.push(v_mov(t_phase, 128));
        asm.words.push(mask_mov(s_save, EXEC_LO));
        asm.words.push(mask_mov(s_lanes, EXEC_LO));
        let (l, x) = (asm.label(), asm.label());
        asm.bind(l);
        asm.words.push(mask_mov(EXEC_LO, s_lanes));
        asm.words.extend(pseudo(PNEXT, t_phase, 0x1, &[t_found, t_phase, p.extent], 0));
        // v_cmpx_ne_u32 exec, 2, phase (VOPC: src0 the inline 2, vsrc1 the phase).
        asm.words.push(0x7C00_0000 | 0xD5 << 17 | t_phase << 9 | 130);
        asm.words.push(mask_mov(s_lanes, EXEC_LO));
        asm.branch_to(S_CBRANCH_EXECZ, x);
        asm.words.push(v_mov(t_before, 256 + p.extent));
        for visit in [PINST, PTRI] {
            let from = if visit == PINST { t_base } else { p.base };
            asm.words.extend(pseudo(visit, p.node, 0x1, &[from, t_phase], 0));
            asm.words.push(v_mov(p.status, if visit == PINST { 132 } else { 131 }));
            // C, its node test the candidate's, its branches to its own copy (c1: its end).
            let (k0, k1) = (at(p.c0), at(p.c1));
            let labels: Vec<usize> = (k0..=k1).map(|_| asm.label()).collect();
            for k in k0..k1 {
                asm.bind(labels[k - k0]);
                let i = &list[k];
                if i.offset == p.test {
                    asm.words.extend(pseudo(PTEST, p.data, 0xF, &[t_phase], 0));
                } else if is_sopp_branch(i) {
                    let Ok(Flow::Jump(to) | Flow::Branch(to)) = gfx10::control(i, code.len(), |a| list[..at(a)].last()) else { unreachable!() };
                    asm.fixups.push((asm.words.len(), labels[at(to) - k0]));
                    asm.words.push(i.words[0] & 0xFFFF_0000);
                } else {
                    asm.words.extend(&i.words);
                }
            }
            asm.bind(labels[k1 - k0]);
            asm.words.push(mask_mov(EXEC_LO, s_lanes));
        }
        asm.words.extend(pseudo(PCOMMIT, t_out, 0x1, &[t_before, p.extent, t_phase], 0));
        asm.branch_to(S_BRANCH, l);
        asm.bind(x);
        asm.words.push(mask_mov(EXEC_LO, s_save));
        asm.words.push(v_mov(p.status, 128));
        for r in &zeros {
            match *r {
                Reg::V(v) => asm.words.push(v_mov(u32::from(v), 128)),
                Reg::S(c) => asm.words.push(s_mov(u32::from(c), 128)),
                _ => unreachable!(),
            }
        }
        asm.branch_at(S_BRANCH, p.exit);
        let w0 = before.offset / 4;
        let simm = (s as i64 - (before.offset as i64 + 4)) / 4;
        if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm) || asm.far {
            asm.words.truncate(undo.0);
            asm.fixups.truncate(undo.1);
            asm.labels.truncate(undo.2);
            asm.far = false;
            out.skipped.push((site.pop, "too far for a branch"));
            continue;
        }
        words[w0] = sopp(S_BRANCH, simm as i32);
        for w in &mut words[w0 + 1..w0 + before.words.len()] {
            *w = S_NOP;
        }
        out.sites += 1;
    }
    if out.sites == 0 {
        return Ok(out);
    }
    let far = |simm: i64| !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
    if asm.fixups.iter().any(|&(w, l)| far((asm.labels[l].unwrap_or(0) as i64 - (asm.base as i64 + 4 * w as i64 + 4)) / 4)) {
        out.skipped.extend(chosen.iter().map(|(s, _)| (s.pop, "too far for a branch")));
        out.sites = 0;
        return Ok(out);
    }
    words.extend(asm.finish());
    out.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    out.vgprs = vgprs + TEMPS as u16;
    Ok(out)
}
