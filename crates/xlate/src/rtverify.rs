//! Ported from our own night base (batch-night 35337113 and later, its final state).
//!
//! Verify mode of native ray tracing (`VICTORY_NATIVE_RT_VERIFY=1`): each traversal site
//! ([`crate::rtsites`]) runs twice, first as the title wrote it over the console's BVH at the
//! structure's Dest, then a copy of it over the host's image (`crate::nativert`) at the second
//! address the registry gives for that Dest; the copy's committed distance and hit are compared
//! with the original's and counted (`RT_VERIFY_*` of the fault buffer), and the original's
//! results go on. A rewrite of the machine code before translation:
//!
//! ```text
//! D (the descriptor load the root pointer comes from)  ->  s_branch S1
//! S1: save the region's registers it reads and writes; D; back
//! the region [D, loop end] runs as written; each way out -> S2(k)
//! S2(k): k; save every register the region writes; restore S1's; the copy
//! copy of [D, loop end], with D followed by victory_rt_redirect (the image's address)
//! every way out of the copy -> CMP: victory_rt_check; restore S2's; resume at way out k
//! ```
//!
//! A site is left as it is (and named in [`Rewritten::skipped`]) where any of that cannot be
//! made safe: wave64, no descriptor load found, a way into the region past D, too few free
//! registers, SCC live across a stub.

use crate::ShaderError;
use crate::gfx10::{self, Encoding, Fields, Flow, Instruction, Operand};
use crate::ir::Reg;
use crate::rtsites;

/// The opcodes of the two instructions (MIMG, NSA), named in `gfx10::opcodes`.
const REDIRECT: u32 = 0xF0;
const CHECK: u32 = 0xF1;
/// (translator lane) `victory_rt_trace`: [`trace_stubs`].
const TRACE: u32 = 0xF2;
/// (lane F) The whole walk as one query ([`query_stubs`]).
const QUERY: u32 = 0xF3;
/// `s_mov_b32` (SOP1) with the destination and source fields 0.
const S_MOV_B32: u32 = 0xBE80_0300;

pub struct Rewritten {
    pub code: Vec<u8>,
    /// VGPRs the rewritten code uses.
    pub vgprs: u16,
    /// Sites rewritten.
    pub sites: usize,
    /// Sites left as they are, by their pop's offset, and why.
    pub skipped: Vec<(usize, &'static str)>,
}

// Encoders.
pub(crate) fn sopp(op: u32, simm: i32) -> u32 {
    0xBF80_0000 | op << 16 | (simm as u32 & 0xFFFF)
}
pub(crate) const S_NOP: u32 = 0xBF80_0000;
pub(crate) const S_BRANCH: u32 = 2;
const S_CBRANCH_SCC0: u32 = 4;
const S_CBRANCH_SCC1: u32 = 5;
pub(crate) const S_CBRANCH_EXECZ: u32 = 8;
pub(crate) const EXEC_LO: u32 = 126;
pub(crate) fn s_mov(d: u32, s: u32) -> u32 {
    0xBE80_0300 | d << 16 | s
}
fn s_mov_lit(d: u32, v: u32) -> [u32; 2] {
    [s_mov(d, 0xFF), v]
}
fn s_cmp_eq_lit(s: u32, v: u32) -> [u32; 2] {
    [0xBF06_FF00 | s, v]
}
/// `v_mov_b32 v<d>, <src code>` (SGPR codes as they are, VGPRs 256 up).
pub(crate) fn v_mov(d: u32, src: u32) -> u32 {
    0x7E00_0200 | d << 17 | src
}
fn v_readfirstlane(d: u32, v: u32) -> u32 {
    0x7E00_0400 | d << 17 | (0x100 + v)
}
/// A verify instruction: `data` (dmask bits), NSA addresses `addr`, descriptor SGPRs `rsrc`.
pub(crate) fn pseudo(op: u32, data: u32, dmask: u32, addr: &[u32], rsrc: u32) -> Vec<u32> {
    let extra = addr.len() - 1;
    let nsa = extra.div_ceil(4) as u32;
    let mut w = vec![
        0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) | nsa << 1 | dmask << 8 | 1 << 15,
        addr[0] | data << 8 | (rsrc >> 2) << 16,
    ];
    for chunk in addr[1..].chunks(4) {
        w.push(chunk.iter().enumerate().map(|(k, &a)| a << (8 * k)).sum());
    }
    w
}

/// The code being appended: words at byte `base` on, branches to labels fixed at the end.
pub(crate) struct Asm {
    pub(crate) base: usize,
    pub(crate) words: Vec<u32>,
    /// (word index of a SOPP branch, label)
    pub(crate) fixups: Vec<(usize, usize)>,
    pub(crate) labels: Vec<Option<usize>>,
    /// A branch to a known offset that did not fit.
    pub(crate) far: bool,
}

impl Asm {
    pub(crate) fn here(&self) -> usize {
        self.base + 4 * self.words.len()
    }
    pub(crate) fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }
    pub(crate) fn bind(&mut self, l: usize) {
        self.labels[l] = Some(self.here());
    }
    pub(crate) fn branch_to(&mut self, op: u32, l: usize) {
        self.fixups.push((self.words.len(), l));
        self.words.push(sopp(op, 0));
    }
    /// A branch to a byte offset already known.
    pub(crate) fn branch_at(&mut self, op: u32, target: usize) {
        let simm = (target as i64 - (self.here() as i64 + 4)) / 4;
        self.far |= !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
        self.words.push(sopp(op, simm as i32));
    }
    pub(crate) fn finish(mut self) -> Vec<u32> {
        for &(at, l) in &self.fixups {
            let target = self.labels[l].expect("a bound label");
            let simm = (target as i64 - (self.base as i64 + 4 * at as i64 + 4)) / 4;
            self.words[at] = (self.words[at] & 0xFFFF_0000) | (simm as u32 & 0xFFFF);
        }
        std::mem::take(&mut self.words)
    }
}

pub(crate) fn is_sopp_branch(i: &Instruction) -> bool {
    i.encoding == Encoding::Sopp && i.name().is_some_and(|n| n.starts_with("s_branch") || n.starts_with("s_cbranch_"))
}

fn writes(inst: &Instruction, reg: Reg) -> bool {
    crate::ir::effects_of(inst, false, 256).is_some_and(|(_, w)| w.contains(&reg))
}

/// The scalar load of a descriptor whose dwords 0-1 the root pointer's address comes from:
/// back from `before` to an `s_or_b32 _, _, 48`, then along its sources to a 4-dword load.
fn descriptor_load(list: &[Instruction], before: usize) -> Option<usize> {
    let name = |i: &Instruction| i.name().unwrap_or("");
    let end = list.partition_point(|i| i.offset < before);
    let or48 = (end.saturating_sub(400)..end).rev().find(|&k| {
        name(&list[k]) == "s_or_b32"
            && matches!(&list[k].fields(false), Fields::Sop { src, .. } if src.iter().any(|s| *s == Operand::Const(128 + 48)))
    })?;
    // Along the first operand of each definition: scalar moves and shifts, and through VGPRs
    // (`v_mov_b32 v, s` then `v_readlane_b32 s, v, lane`).
    let data = |inst: &Instruction| -> Option<Reg> {
        let (r, _) = crate::ir::effects_of(inst, false, 256)?;
        r.into_iter().find(|x| match *x {
            Reg::S(c) => c < 106,
            Reg::V(_) => true,
            Reg::Scc => false,
        })
    };
    let mut want = data(&list[or48])?;
    let mut at = or48;
    for _ in 0..24 {
        let def = (0..at).rev().find(|&k| writes(&list[k], want))?;
        let n = name(&list[def]);
        if n == "s_load_dwordx4" || n == "s_buffer_load_dwordx4" {
            return Some(def);
        }
        want = data(&list[def])?;
        at = def;
    }
    None
}

// (translator lane) Option 2 (`VICTORY_RT_COMMIT`, `scratch\port\L4-shaders.md` E3b): the
// walk's trace at its entry, with the title's own minimum distance and instance mask.
/// The walks of `orig` traced at their entry in `code` (`orig` after [`redirect`], the same
/// offsets): the instruction before each walk's loop goes to a stub that runs it, then
/// `victory_rt_trace` on the walk's node pointer, descriptor, ray, minimum distance, extent and
/// mask (`mask << 24`), then back into the loop (a 64-bit node pointer: two result dwords):
///
/// ```text
/// P (the instruction falling into the loop)  ->  s_branch S
/// S: P; v_mov tmp, tmin (or 0); v_mov tmp+1, mask << 24; v_mov tmp+2..3, descriptor 0-1;
///    victory_rt_trace tmp+4, [node, node', tmp+2, tmp+3, origin, direction, tmp, extent, tmp+1]
///    s_branch to the loop
/// ```
///
/// All or nothing: refused, and why, unless every walk of the program can be traced so (wave32,
/// a literal mask, one way into its loop, from an instruction that may move); rewritten, the
/// program's node tests only Proceed (`emit::rt_commit_here`). Six VGPRs past the program's own.
pub fn trace_stubs(orig: &[u8], code: &[u8], wave64: bool, vgprs: u16) -> Result<Result<Rewritten, &'static str>, ShaderError> {
    let sites = rtsites::find(orig, wave64)?;
    if sites.is_empty() || wave64 || u32::from(vgprs) + 6 > 256 {
        return Ok(Err("no sites, wave64 or too few VGPRs"));
    }
    let list = gfx10::decode(code)?;
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    for inst in &list {
        if let Flow::Jump(t) | Flow::Branch(t) = gfx10::control(inst, code.len(), |a| list[..at(a)].last())? {
            jumps.push((inst.offset, t));
        }
    }
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let tmp = u32::from(vgprs);
    let mut done: Vec<usize> = Vec::new();
    for site in &sites {
        let crate::rtsites::Mask::Literal(mask) = site.mask else { return Ok(Err("a mask not a literal")) };
        if site.ray.node.is_empty() || site.ray.node.len() > 2 {
            return Ok(Err("a node pointer of neither one nor two VGPRs"));
        }
        // Shape B: the wave's top level loop is the walk's way in.
        let outer = site.top_loop.unwrap_or(site.lane_loop);
        let start = outer.0;
        if done.contains(&start) {
            continue;
        }
        // One way in: falling in from the instruction before; no jump from outside the loop.
        if jumps.iter().any(|&(from, t)| t == start && (from < start || from > outer.1)) {
            return Ok(Err("a jump into the loop from outside"));
        }
        let k = at(start);
        if k == 0 || list.get(k).is_none_or(|i| i.offset != start) {
            return Ok(Err("no instruction before the loop"));
        }
        let p = &list[k - 1];
        let n = p.name().unwrap_or("");
        // A conditional branch before the loop (past it, when no lane goes in) is made again in
        // the stub, to its own target.
        let skip = (is_sopp_branch(p) && n.starts_with("s_cbranch_"))
            .then(|| jumps.iter().find(|j| j.0 == p.offset).map(|j| j.1))
            .flatten();
        if (is_sopp_branch(p) && skip.is_none()) || n.starts_with("s_getpc") || n.starts_with("s_setpc") || n.starts_with("s_swappc") || n == "s_endpgm" || n.starts_with("victory_") || p.words.len() > 2 {
            return Ok(Err("the instruction before the loop cannot move"));
        }
        // The redirect's patch already sits there: its stub falls into the loop by a branch.
        if words[p.offset / 4] != p.words[0] {
            return Ok(Err("the redirect's patch is the instruction before the loop"));
        }
        let s = asm.here();
        match skip {
            Some(target) => asm.branch_at((p.words[0] >> 16) & 0x7F, target),
            None => asm.words.extend(&p.words),
        }
        asm.words.push(v_mov(tmp, site.tmin.map_or(128, |r| 256 + u32::from(r))));
        asm.words.push(v_mov(tmp + 1, 0xFF));
        asm.words.push(u32::from(mask) << 24);
        let desc = u32::from(site.descriptor);
        asm.words.push(v_mov(tmp + 2, desc));
        asm.words.push(v_mov(tmp + 3, desc + 1));
        let n0 = u32::from(site.ray.node[0]);
        let n1 = u32::from(*site.ray.node.last().unwrap());
        let r = &site.ray;
        let mut a = vec![n0, n1, tmp + 2, tmp + 3];
        a.extend(r.origin.iter().chain(&r.direction).map(|&v| u32::from(v)));
        a.extend([tmp, u32::from(r.extent), tmp + 1]);
        // Its result: one dword (two with a 64-bit node pointer: the dmask says which).
        asm.words.extend(pseudo(TRACE, tmp + 4, if site.ray.node.len() == 2 { 3 } else { 1 }, &a, desc));
        asm.branch_at(S_BRANCH, start);
        let w0 = p.offset / 4;
        let simm = (s as i64 - (p.offset as i64 + 4)) / 4;
        if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm) {
            return Ok(Err("too far for a branch"));
        }
        words[w0] = sopp(S_BRANCH, simm as i32);
        for w in &mut words[w0 + 1..w0 + p.words.len()] {
            *w = S_NOP;
        }
        done.push(start);
    }
    if done.is_empty() || asm.far {
        return Ok(Err("too far for a branch"));
    }
    words.extend(asm.finish());
    Ok(Ok(Rewritten {
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        vgprs: vgprs + 6,
        sites: done.len(),
        skipped: Vec::new(),
    }))
}

/// (lane F) One walk replaced by one ray query: where its loop starts and where it leaves to,
/// the registers its code reads after it, and the ray's. A plan line (hex offsets; registers
/// `s<n>` / `v<n>`):
///
/// `<program hash prefix> <loop first>-<exit> va=s<n> origin=v,v,v dir=v,v,v extent=v<n>
///  [tmin=v<n>] mask=<hex> closest|first [hit=v<n>] [far=v<n>] [kind=v<n>] [zero=s<n>,..] [vzero=v<n>,..]`
///
/// `va`: an SGPR pair holding the structure's title address at the loop's entry; `exit`: the
/// one place the walk leaves to (the instruction after its last back edge); `zero`: lane masks
/// the walk hands on that are 0 for every thread after it (its active mask; the iteration
/// limit, assumed never reached); `vzero`: vector registers the code after it tests for the
/// walk's cut-off marker (-1), 0 here since a query always finishes; `kind`: the committed
/// triangle's hit kind (0xFE facing the ray, 0xFF facing away), left as it was on a miss.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryPlan {
    pub program: String,
    pub first: usize,
    pub exit: usize,
    pub va: u32,
    pub origin: [u32; 3],
    pub dir: [u32; 3],
    pub extent: u32,
    pub tmin: Option<u32>,
    pub mask: u8,
    pub closest: bool,
    pub hit: Option<u32>,
    pub far: Option<u32>,
    pub kind: Option<u32>,
    pub zero: Vec<u32>,
    pub vzero: Vec<u32>,
}

impl QueryPlan {
    pub fn parse(text: &str) -> Result<Vec<QueryPlan>, String> {
        let hex = |x: &str| usize::from_str_radix(x.trim_start_matches("0x"), 16).map_err(|e| format!("{x}: {e}"));
        let reg = |x: &str, k: char| -> Result<u32, String> { x.strip_prefix(k).and_then(|n| n.parse().ok()).ok_or(format!("register {x}")) };
        let three = |x: &str| -> Result<[u32; 3], String> {
            let v: Vec<u32> = x.split(',').map(|r| reg(r, 'v')).collect::<Result<_, _>>()?;
            v.try_into().map_err(|_| format!("three registers: {x}"))
        };
        text.lines()
            .map(|l| l.split('#').next().unwrap().trim())
            .filter(|l| !l.is_empty())
            .map(|l| {
                let mut w = l.split_whitespace();
                let program = w.next().unwrap().to_string();
                let (a, b) = w.next().and_then(|r| r.split_once('-')).ok_or(format!("range: {l}"))?;
                let mut p = QueryPlan { program, first: hex(a)?, exit: hex(b)?, va: 0, origin: [0; 3], dir: [0; 3], extent: 0, tmin: None, mask: 0xFF, closest: true, hit: None, far: None, kind: None, zero: Vec::new(), vzero: Vec::new() };
                let mut va = None;
                for f in w {
                    match f.split_once('=') {
                        Some(("va", r)) => va = Some(reg(r, 's')?),
                        Some(("origin", r)) => p.origin = three(r)?,
                        Some(("dir", r)) => p.dir = three(r)?,
                        Some(("extent", r)) => p.extent = reg(r, 'v')?,
                        Some(("tmin", r)) => p.tmin = Some(reg(r, 'v')?),
                        Some(("mask", m)) => p.mask = u8::from_str_radix(m.trim_start_matches("0x"), 16).map_err(|e| format!("mask {m}: {e}"))?,
                        Some(("hit", r)) => p.hit = Some(reg(r, 'v')?),
                        Some(("far", r)) => p.far = Some(reg(r, 'v')?),
                        Some(("kind", r)) => p.kind = Some(reg(r, 'v')?),
                        Some(("zero", r)) => p.zero = r.split(',').map(|x| reg(x, 's')).collect::<Result<_, _>>()?,
                        Some(("vzero", r)) => p.vzero = r.split(',').map(|x| reg(x, 'v')).collect::<Result<_, _>>()?,
                        None if f == "closest" => p.closest = true,
                        None if f == "first" => p.closest = false,
                        _ => return Err(format!("field {f}")),
                    }
                }
                p.va = va.ok_or(format!("no va: {l}"))?;
                Ok(p)
            })
            .collect()
    }
}

/// (lane F) Each planned walk replaced by one ray query: the instruction falling into its loop
/// (or the branch into a rotated loop) goes to a stub that runs it (not the branch), then
/// `victory_rt_query` on the structure's address, the ray, tmin, extent, mask and flags and the
/// far distance, moves the committed distance, hit and far to the walk's own registers, zeroes
/// the lane masks the plan names, and branches to the walk's exit: the loop is never entered.
/// Nine VGPRs past the program's own. Refused, and why, unless every plan fits.
pub fn query_stubs(code: &[u8], wave64: bool, vgprs: u16, plans: &[QueryPlan]) -> Result<Rewritten, ShaderError> {
    let refuse = |what: &'static str| Err(ShaderError::Unsupported { offset: 0, what });
    if wave64 || u32::from(vgprs) + 9 > 256 {
        return refuse("a walk query in wave64 code or without 9 VGPRs to spare");
    }
    let list = gfx10::decode(code)?;
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    for inst in &list {
        if let Flow::Jump(t) | Flow::Branch(t) = gfx10::control(inst, code.len(), |a| list[..at(a)].last())? {
            jumps.push((inst.offset, t));
        }
    }
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let tmp = u32::from(vgprs);
    for p in plans {
        let k = at(p.first);
        if k == 0 || list.get(k).is_none_or(|i| i.offset != p.first) {
            return refuse("a walk query's loop not on an instruction");
        }
        // The way in: the instruction before the loop, or the branch there into a rotated loop.
        let before = &list[k - 1];
        let into_loop = before.name() == Some("s_branch") && jumps.iter().any(|j| j.0 == before.offset && j.1 >= p.first && j.1 < p.exit);
        walk_body(&list, code.len(), p.first, p.exit).map_err(|what| ShaderError::Unsupported { offset: p.first, what })?;
        let n = before.name().unwrap_or("");
        if !into_loop && (is_sopp_branch(before) || n.starts_with("s_getpc") || n.starts_with("s_setpc") || n == "s_endpgm" || n.starts_with("victory_") || before.words.len() > 2) {
            return refuse("the instruction before a walk query's loop cannot move");
        }
        let s = asm.here();
        if !into_loop {
            asm.words.extend(&before.words);
        }
        asm.words.push(v_mov(tmp, p.va));
        asm.words.push(v_mov(tmp + 1, p.va + 1));
        asm.words.push(v_mov(tmp + 2, p.tmin.map_or(128, |r| 256 + r)));
        // RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (4) for a first-hit walk.
        asm.words.push(v_mov(tmp + 3, 0xFF));
        asm.words.push(u32::from(p.mask) << 24 | if p.closest { 0 } else { 4 });
        // The far distance in: the walk's register, else 0 (unused).
        asm.words.push(v_mov(tmp + 4, p.far.map_or(128, |r| 256 + r)));
        let mut a = vec![tmp, tmp + 1];
        a.extend(p.origin.iter().chain(&p.dir).copied());
        // The kind in: the walk's register, else any (unused).
        a.extend([tmp + 2, p.extent, tmp + 3, tmp + 4, p.kind.unwrap_or(tmp + 2)]);
        asm.words.extend(pseudo(QUERY, tmp + 5, 0xF, &a, 0));
        asm.words.push(v_mov(p.extent, 256 + tmp + 5));
        if let Some(h) = p.hit {
            asm.words.push(v_mov(h, 256 + tmp + 6));
        }
        if let Some(f) = p.far {
            asm.words.push(v_mov(f, 256 + tmp + 7));
        }
        if let Some(d) = p.kind {
            asm.words.push(v_mov(d, 256 + tmp + 8));
        }
        for &z in &p.zero {
            asm.words.push(S_MOV_B32 | z << 16 | 128);
        }
        for &z in &p.vzero {
            asm.words.push(v_mov(z, 128));
        }
        asm.branch_at(S_BRANCH, p.exit);
        let w0 = before.offset / 4;
        let simm = (s as i64 - (before.offset as i64 + 4)) / 4;
        if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm) || asm.far {
            return refuse("a walk query's stub too far for a branch");
        }
        words[w0] = sopp(S_BRANCH, simm as i32);
        for w in &mut words[w0 + 1..w0 + before.words.len()] {
            *w = S_NOP;
        }
    }
    words.extend(asm.finish());
    Ok(Rewritten { code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), vgprs: vgprs + 9, sites: plans.len(), skipped: Vec::new() })
}


/// (lane F) The program's walks' plans ([`QueryPlan`]), one per site in order, or why not:
/// from the site finder's record and the code after each walk. A register the walk writes is
/// one the code after it reads when some lane can read the walk's value: the read's SSA value
/// is followed back through partial writes (a lane outside a write's guard keeps the old value)
/// and phis to a value made in the loop, and the engine's lane analysis must leave a lane that
/// meets the read's conditions and none of those writes' guards
/// ([`crate::structure::Bools::meet`]; when that search grows too large the lane is assumed to
/// exist). Each such register gets a role or the site is refused, naming the register and the
/// read: the extent (the committed distance); far (selected from a `v_min_f32` in the loop);
/// hit (the one other committed register, or one the loop selects into that the code after
/// only tests against 0); a cut-off marker (read as `== -1`: 0, a query always
/// finishes); the loop's active mask (`s_andn2 s, s, exec` in the loop: 0 at the exit). Every
/// walk is planned closest-hit: a first-hit walk gets the nearest hit, which is one of its own.
///
/// The program's other walks that are planned too are gone after the rewrite: reads inside
/// their loops do not count, except of the registers their query reads (its inputs, read at its
/// entry), and a value one of them made reaches a read only if its query writes that register
/// whatever the outcome (hit, markers, masks; the distance, far and kind pass through on a
/// miss), else what entered it might be this walk's, so it counts as this walk's. Planned from
/// every walk replaced, then again from the ones that passed, until the set and their outputs
/// settle.
pub fn derive_plans(code: &[u8], wave64: bool, vgprs: u16, sites: &[rtsites::Site], program: &str) -> Vec<Result<QueryPlan, String>> {
    // (what the query always writes, what it reads)
    let outputs = |q: &QueryPlan| -> (Vec<Reg>, Vec<Reg>) {
        let mut o: Vec<Reg> = q.hit.into_iter().chain(q.vzero.iter().copied()).map(|v| Reg::V(v as u8)).collect();
        o.extend(q.zero.iter().map(|&z| Reg::S(z as u8)));
        let mut i: Vec<Reg> = vec![Reg::S(q.va as u8), Reg::S(q.va as u8 + 1)];
        i.extend(q.origin.iter().chain(&q.dir).copied().chain([q.extent]).chain(q.tmin).chain(q.far).chain(q.kind).map(|v| Reg::V(v as u8)));
        (o, i)
    };
    let mut replaced: Vec<Option<(Vec<Reg>, Vec<Reg>)>> = sites.iter().map(|_| None).collect();
    // After the first pass (every walk whose loop is one taken as replaced), a walk refused once
    // stays refused (its loop stays, so its reads count from then on): the set only shrinks, so
    // this ends.
    let mut out = derive_pass(code, wave64, vgprs, sites, program, &replaced, true);
    let mut refused: Vec<Option<String>> = sites.iter().map(|_| None).collect();
    let mut first = true;
    loop {
        for (j, r) in out.iter().enumerate().filter(|_| !first) {
            if let (Err(w), None) = (r, &refused[j]) {
                refused[j] = Some(w.clone());
            }
        }
        let next: Vec<Option<(Vec<Reg>, Vec<Reg>)>> = out.iter().zip(&refused).map(|(r, x)| if x.is_some() { None } else { r.as_ref().ok().map(outputs) }).collect();
        if next == replaced && !first {
            return out.into_iter().zip(refused).map(|(r, x)| x.map_or(r, Err)).collect();
        }
        replaced = next;
        first = false;
        out = derive_pass(code, wave64, vgprs, sites, program, &replaced, false);
    }
}

/// One pass of [`derive_plans`]: `replaced[j]` what site j's query always writes and what it
/// reads, when it is taken as replaced; with `all`, every site is, writing every register and
/// reading its ray's.
fn derive_pass(code: &[u8], wave64: bool, vgprs: u16, sites: &[rtsites::Site], program: &str, replaced: &[Option<(Vec<Reg>, Vec<Reg>)>], all: bool) -> Vec<Result<QueryPlan, String>> {
    use crate::ir::effects_of;
    if wave64 {
        return sites.iter().map(|_| Err("wave64".to_string())).collect();
    }
    let (Ok(list), Ok(p)) = (gfx10::decode(code), crate::ir::build(code, wave64, vgprs)) else {
        return sites.iter().map(|_| Err("the program does not decode or build".to_string())).collect();
    };
    let Ok(st) = crate::structure::structure(&p) else {
        return sites.iter().map(|_| Err("the lane analysis refuses the program".to_string())).collect();
    };
    // Where each value is made: (block, Some(instruction)), or (block, None) for a phi.
    let mut defs: Defs = Default::default();
    for (b, blk) in p.blocks.iter().enumerate() {
        for ph in &blk.phis {
            defs.insert(ph.value, (b, None));
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, Some(i)));
            }
        }
    }
    let name = |i: &Instruction| i.name().unwrap_or("");
    let fx = |i: &Instruction| effects_of(i, wave64, vgprs);
    let full = waterfall_writes(&list, wave64, vgprs);
    // A value through phis that only pass it on (every argument it, or a phi of the same kind).
    let settle = |v: crate::ir::Value| -> crate::ir::Value {
        let (mut seen, mut work, mut src) = (std::collections::HashSet::new(), vec![v], None);
        while let Some(x) = work.pop() {
            if !seen.insert(x) {
                continue;
            }
            match defs.get(&x) {
                Some(&(b, None)) => work.extend(p.blocks[b].phis.iter().find(|ph| ph.value == x).map(|ph| ph.args.clone()).unwrap_or_default()),
                _ if src.is_some_and(|y| y != x) => return v,
                _ => src = Some(x),
            }
        }
        src.unwrap_or(v)
    };
    // Each site's way in: the blocks and places of the instruction before its loop.
    let entries: Vec<Vec<(usize, usize)>> = sites
        .iter()
        .map(|o| {
            let first = o.top_loop.unwrap_or(o.lane_loop).0;
            let Some(k) = list.iter().position(|i| i.offset == first).filter(|&k| k > 0) else { return Vec::new() };
            p.blocks.iter().enumerate().filter_map(|(b, blk)| blk.insts.iter().position(|x| x.machine.offset == list[k - 1].offset).map(|i| (b, i))).collect()
        })
        .collect();
    let bodies: Vec<Result<std::collections::HashSet<usize>, &'static str>> = sites.iter().map(|o| walk_body(&list, code.len(), o.top_loop.unwrap_or(o.lane_loop).0, o.exit)).collect();
    sites
        .iter()
        .enumerate()
        .map(|(me, site)| {
            let start = site.top_loop.unwrap_or(site.lane_loop).0;
            let exit = site.exit;
            let body = bodies[me].as_ref().map_err(|w| w.to_string())?;
            let inside = |b: usize| body.contains(&p.blocks[b].offset);
            let span = |j: usize, b: usize| bodies[j].as_ref().is_ok_and(|o| o.contains(&p.blocks[b].offset));
            // Another walk taken as replaced whose loop holds block b: whether its query always
            // writes r, and whether it reads r.
            let replacing = |b: usize| (0..sites.len()).find(|&j| j != me && (all && bodies[j].is_ok() || replaced[j].is_some()) && span(j, b));
            // (whether its query writes r whatever the outcome; where it is entered)
            let other = |b: usize, r: Reg| -> Option<(bool, Vec<(usize, usize)>)> { replacing(b).map(|j| (all || replaced[j].as_ref().unwrap().0.contains(&r), entries[j].clone())) };
            let input = |j: usize, r: Reg| {
                if all {
                    let ray = &sites[j].ray;
                    ray.origin.iter().chain(&ray.direction).chain([&ray.extent]).any(|&v| Reg::V(v) == r)
                } else {
                    replaced[j].as_ref().unwrap().1.contains(&r)
                }
            };
            let mut written: Vec<Reg> = Vec::new();
            for blk in p.blocks.iter().enumerate().filter(|(b, _)| inside(*b)).map(|x| x.1) {
                for inst in &blk.insts {
                    for &(r, _) in &inst.writes {
                        if !written.contains(&r) && !matches!(r, Reg::S(126) | Reg::S(127) | Reg::Scc) {
                            written.push(r);
                        }
                    }
                }
            }
            // The reads after the walk that can see the walk's value of r, by offset.
            let live_reads = |r: Reg| -> Vec<&crate::ir::Inst> {
                let mut found: Vec<&crate::ir::Inst> = Vec::new();
                for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| !inside(*b) && replacing(*b).is_none()) {
                    for (i, inst) in blk.insts.iter().enumerate() {
                        let Some(&(_, v)) = inst.reads.iter().find(|x| x.0 == r) else { continue };
                        // A read of the instruction's own operands, not a partial write's old value.
                        if !fx(&inst.machine).is_some_and(|e| e.0.contains(&r)) {
                            continue;
                        }
                        let mut cond = vec![(st.reach[b], true)];
                        if let Some(g) = st.guards[b][i] {
                            cond.push((g, true));
                        }
                        if walk_value(&p, &st, &defs, &inside, &other, &full, r, v, &mut cond, &mut Default::default()) {
                            found.push(inst);
                        }
                    }
                }
                found.sort_by_key(|i| i.machine.offset);
                found
            };
            let in_loop: Vec<&Instruction> = list.iter().filter(|i| body.contains(&i.offset)).collect();
            let mins: Vec<u8> = in_loop.iter().filter(|i| name(i) == "v_min_f32").filter_map(|i| fx(i)).flat_map(|e| e.1).filter_map(|r| if let Reg::V(v) = r { Some(v) } else { None }).collect();
            let selects_min = |v: u8| in_loop.iter().any(|i| name(i) == "v_cndmask_b32" && fx(i).is_some_and(|e| e.1.contains(&Reg::V(v)) && e.0.iter().any(|r| matches!(r, Reg::V(m) if mins.contains(m)))));
            // Written in the loop by a select, or moved there from one.
            let selects: Vec<Reg> = in_loop.iter().filter(|i| name(i) == "v_cndmask_b32").filter_map(|i| fx(i)).flat_map(|e| e.1).collect();
            let selected = |v: u8| selects.contains(&Reg::V(v)) || in_loop.iter().any(|i| name(i) == "v_mov_b32" && fx(i).is_some_and(|e| e.1.contains(&Reg::V(v)) && e.0.iter().any(|r| selects.contains(r))));
            // `v_xor_b32 v, a, b` in the loop with a or b written there by `v_cndmask_b32 x, 0xff, ..`.
            let kind_made = |v: u8| {
                let kinds: Vec<String> = in_loop.iter().filter_map(|i| i.text(wave64).strip_prefix("v_cndmask_b32 ").and_then(|r| r.split_once(", lit(0x000000ff), ")).map(|(d, _)| d.to_string())).collect();
                in_loop.iter().any(|i| i.text(wave64).strip_prefix(&format!("v_xor_b32 v{v}, ")).is_some_and(|r| r.split(", ").any(|x| kinds.iter().any(|k| k == x))))
            };
            let active_mask = |s: u8| in_loop.iter().any(|i| name(i) == "s_andn2_b32" && fx(i).is_some_and(|e| e.1.contains(&Reg::S(s)) && e.0.contains(&Reg::S(126))));
            // An iteration counter: stepped by 1 in the loop and compared there with a bound,
            // every read after only a compare that gives the same for any count under that bound
            // (the budget assumed never reached: [`budget_split`]), so 0 stands in for it.
            let loop_insts: Vec<&crate::ir::Inst> = p.blocks.iter().enumerate().filter(|(b, _)| inside(*b)).flat_map(|(_, blk)| &blk.insts).collect();
            let counter = |v: u8, reads: &[&crate::ir::Inst]| -> bool {
                if !in_loop.iter().any(|i| i.text(wave64) == format!("v_add_nc_u32 v{v}, 1, v{v}")) {
                    return false;
                }
                let bounds: Vec<Split> = loop_insts.iter().filter_map(|i| budget_split(i, v, wave64, &settle)).collect();
                let Some(b) = bounds.first() else { return false };
                bounds.iter().all(|x| x.at == b.at) && !reads.is_empty() && reads.iter().all(|r| budget_split(r, v, wave64, &settle).is_some_and(|x| x.covers(b)))
            };
            let mut q = QueryPlan {
                program: program.to_string(),
                first: start,
                exit,
                va: 0,
                origin: site.ray.origin.map(u32::from),
                dir: site.ray.direction.map(u32::from),
                extent: u32::from(site.ray.extent),
                tmin: site.tmin.map(u32::from),
                mask: 0xFF,
                closest: true,
                hit: None,
                far: None,
                kind: None,
                zero: Vec::new(),
                vzero: Vec::new(),
            };
            for &r in &written {
                let reads = live_reads(r);
                let Some(&reader) = reads.first() else { continue };
                let rn = reader.name();
                match r {
                    Reg::V(v) if u32::from(v) == q.extent => {}
                    Reg::V(v) if counter(v, &reads) => q.vzero.push(u32::from(v)),
                    Reg::V(v) if selects_min(v) && q.far.is_none() => q.far = Some(u32::from(v)),
                    Reg::V(v) if reads.iter().all(|r| marker_test(r, v, wave64)) => q.vzero.push(u32::from(v)),
                    // The committed triangle's hit kind: made in the loop as `0xFE` / `0xFF` by a
                    // select, xor'd with the instance's winding bit, and read only against 0xFE/0xFF.
                    Reg::V(v) if q.kind.is_none() && kind_made(v) && reads.iter().all(|r| kind_test(r, v, wave64)) => q.kind = Some(u32::from(v)),
                    // The committed node: one the site finder names, or one the loop selects into (or
                    // moves a select's result to); the query's 0 or 1 stands in for it where every
                    // read gives the same for both ([`hit_test`]).
                    Reg::V(v) if q.hit.is_none() && (site.committed.contains(&v) || selected(v)) && reads.iter().all(|r| hit_test(r, v, wave64)) => q.hit = Some(u32::from(v)),
                    Reg::S(s) if active_mask(s) => q.zero.push(u32::from(s)),
                    _ => return Err(format!("{r:?} read by {rn} at {:#x} has no role", reader.machine.offset)),
                }
            }
            // Another replaced walk's query reads its inputs at its entry: one of this walk's
            // registers there is fine only where this query leaves the console's own value (the
            // distance, far, the kind).
            let exact: Vec<Reg> = [Some(q.extent), q.far, q.kind].into_iter().flatten().map(|v| Reg::V(v as u8)).collect();
            for j in (0..sites.len()).filter(|&j| j != me && (all && bodies[j].is_ok() || replaced[j].is_some())) {
                let o = &sites[j];
                let Some(k) = list.iter().position(|i| i.offset == o.top_loop.unwrap_or(o.lane_loop).0).filter(|&k| k > 0) else { continue };
                let entry = list[k - 1].offset;
                for &r in written.iter().filter(|&&r| input(j, r) && !exact.contains(&r)) {
                    for (b, blk) in p.blocks.iter().enumerate() {
                        let Some(i) = blk.insts.iter().position(|x| x.machine.offset == entry) else { continue };
                        let Some(v) = value_at(&p, b, Some(i), r) else { continue };
                        let mut cond = vec![(st.reach[b], true)];
                        if let Some(g) = st.guards[b][i] {
                            cond.push((g, true));
                        }
                        if walk_value(&p, &st, &defs, &inside, &other, &full, r, v, &mut cond, &mut Default::default()) {
                            return Err(format!("{r:?} read as an input by the walk at {:#x}", o.top_loop.unwrap_or(o.lane_loop).0));
                        }
                    }
                }
            }
            // The structure's title address: the descriptor the walk's set-up loaded.
            let k = list.partition_point(|i| i.offset < start);
            let load = descriptor_load(&list, start).or_else(|| descriptor_load_x2(&list, k)).ok_or("no descriptor load before the walk")?;
            let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = list[load].fields(wave64) else {
                return Err("the descriptor load's form".to_string());
            };
            if let Some(i) = list[load + 1..k].iter().find(|i| fx(i).is_some_and(|e| e.1.contains(&Reg::S(code)) || e.1.contains(&Reg::S(code + 1)))) {
                return Err(format!("the descriptor's dwords rewritten before the loop (load at {:#x}, {} at {:#x})", list[load].offset, i.text(wave64), i.offset));
            }
            q.va = u32::from(code);
            Ok(q)
        })
        .collect()
}

type Defs = std::collections::HashMap<crate::ir::Value, (usize, Option<usize>)>;

/// (lane F) Which registers a walk writes the code after it can read the walk's value of, by the
/// lane analysis [`derive_plans`] uses (a lane must meet the read's conditions and none of the
/// later writes' guards): built once a program.
pub(crate) struct LiveAfter {
    p: crate::ir::Program,
    st: crate::structure::Structured,
    defs: Defs,
    full: std::collections::HashSet<usize>,
    wave64: bool,
    vgprs: u16,
}

impl LiveAfter {
    pub(crate) fn new(code: &[u8], wave64: bool, vgprs: u16) -> Result<Self, ShaderError> {
        let list = gfx10::decode(code)?;
        let p = crate::ir::build(code, wave64, vgprs)?;
        let st = crate::structure::structure(&p)?;
        let mut defs: Defs = Default::default();
        for (b, blk) in p.blocks.iter().enumerate() {
            for ph in &blk.phis {
                defs.insert(ph.value, (b, None));
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, Some(i)));
                }
            }
        }
        let full = waterfall_writes(&list, wave64, vgprs);
        Ok(LiveAfter { p, st, defs, full, wave64, vgprs })
    }

    /// For the walk whose loop's instructions are `body`: each register it writes that some read
    /// after it can see its value of, with that read's offset. `gone`: the loops of other walks
    /// rewritten (never run; reads in them do not count): the instruction their way in is at,
    /// and the registers their stub always writes (other values pass through from the way in).
    pub(crate) fn reads(&self, body: &std::collections::HashSet<usize>, gone: &[(&std::collections::HashSet<usize>, usize, &[Reg])]) -> Vec<(Reg, usize)> {
        let p = &self.p;
        let inside = |b: usize| body.contains(&p.blocks[b].offset);
        let replacing = |b: usize| gone.iter().position(|g| g.0.contains(&p.blocks[b].offset));
        let entry = |at: usize| -> Vec<(usize, usize)> { p.blocks.iter().enumerate().filter_map(|(b, blk)| blk.insts.iter().position(|x| x.machine.offset == at).map(|i| (b, i))).collect() };
        let other = |b: usize, r: Reg| replacing(b).map(|j| (gone[j].2.contains(&r), entry(gone[j].1)));
        let mut written: Vec<Reg> = Vec::new();
        for blk in p.blocks.iter().enumerate().filter(|(b, _)| inside(*b)).map(|x| x.1) {
            for inst in &blk.insts {
                for &(r, _) in &inst.writes {
                    if !written.contains(&r) && !matches!(r, Reg::S(126) | Reg::S(127) | Reg::Scc) {
                        written.push(r);
                    }
                }
            }
        }
        let mut out = Vec::new();
        for &r in &written {
            'r: for (b, blk) in p.blocks.iter().enumerate().filter(|(b, _)| !inside(*b) && replacing(*b).is_none()) {
                for (i, inst) in blk.insts.iter().enumerate() {
                    let Some(&(_, v)) = inst.reads.iter().find(|x| x.0 == r) else { continue };
                    // A read of the instruction's own operands, not a partial write's old value.
                    if !crate::ir::effects_of(&inst.machine, self.wave64, self.vgprs).is_some_and(|e| e.0.contains(&r)) {
                        continue;
                    }
                    let mut cond = vec![(self.st.reach[b], true)];
                    if let Some(g) = self.st.guards[b][i] {
                        cond.push((g, true));
                    }
                    if walk_value(p, &self.st, &self.defs, &inside, &other, &self.full, r, v, &mut cond, &mut Default::default()) {
                        out.push((r, inst.machine.offset));
                        break 'r;
                    }
                }
            }
        }
        out
    }
}

/// The value `r` holds after instruction `i` of block `b` (`None`: at the block's start): the
/// last write before, else the block's phi, else what its (first) predecessor ends with.
fn value_at(p: &crate::ir::Program, b: usize, i: Option<usize>, r: Reg) -> Option<crate::ir::Value> {
    let (mut b, mut i) = (b, i);
    let mut seen = std::collections::HashSet::new();
    loop {
        let blk = &p.blocks[b];
        let upto = i.map_or(0, |i| i + 1);
        if let Some(v) = blk.insts[..upto].iter().rev().find_map(|x| x.writes.iter().find(|w| w.0 == r).map(|w| w.1)) {
            return Some(v);
        }
        if let Some(ph) = blk.phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        if !seen.insert(b) {
            return None;
        }
        b = *blk.preds.first()?;
        i = p.blocks[b].insts.len().checked_sub(1);
    }
}

/// (lane F) The instructions of the walk at `first..exit`: what its way in (the fall into
/// `first`, or the `s_branch` before it into a rotated loop) reaches without leaving the range.
/// Code in the range the walk never runs (the tail a skip path lands on) is not the walk's.
/// Refused if the walk goes anywhere but `exit` (or where an `s_branch` at `exit` goes), or if
/// anything else jumps or falls into it.
pub(crate) fn walk_body(list: &[Instruction], code_len: usize, first: usize, exit: usize) -> Result<std::collections::HashSet<usize>, &'static str> {
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let k = at(first);
    if k == 0 || list.get(k).is_none_or(|i| i.offset != first) {
        return Err("a walk's loop not on an instruction");
    }
    walk_body_from(list, code_len, first, exit, &list[k - 1])
}

/// [`walk_body`] with the way in `before`: the instruction falling into `first`, or an
/// `s_branch` (anywhere) into the loop.
pub(crate) fn walk_body_from(list: &[Instruction], code_len: usize, first: usize, exit: usize, before: &Instruction) -> Result<std::collections::HashSet<usize>, &'static str> {
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let flow = |i: &Instruction| gfx10::control(i, code_len, |a| list[..at(a)].last()).map_err(|_| "a walk's control flow does not decode");
    let entry = match flow(before)? {
        Flow::Jump(t) if t >= first && t < exit => t,
        _ => first,
    };
    let exit_to = list.get(at(exit)).filter(|i| i.offset == exit && i.name() == Some("s_branch")).and_then(|i| match flow(i) {
        Ok(Flow::Jump(t)) => Some(t),
        _ => None,
    });
    let mut body = std::collections::HashSet::new();
    let mut work = vec![entry];
    while let Some(o) = work.pop() {
        if o == exit || Some(o) == exit_to {
            continue;
        }
        if o < first || o >= exit {
            return Err("a walk's loop left other than to its exit");
        }
        if !body.insert(o) {
            continue;
        }
        let i = &list[at(o)];
        let next = o + 4 * i.words.len();
        match flow(i)? {
            Flow::Next => work.push(next),
            Flow::Jump(t) => work.push(t),
            Flow::Branch(t) => work.extend([t, next]),
            Flow::Stop => return Err("a walk's loop ends the program or jumps by register"),
        }
    }
    for i in list.iter().filter(|i| !body.contains(&i.offset) && i.offset != before.offset) {
        let next = i.offset + 4 * i.words.len();
        let into = match flow(i)? {
            Flow::Next => body.contains(&next),
            Flow::Jump(t) => body.contains(&t),
            Flow::Branch(t) => body.contains(&t) || body.contains(&next),
            Flow::Stop => false,
        };
        if into {
            return Err("a walk's loop entered from elsewhere");
        }
    }
    Ok(body)
}

/// The VGPR writes inside a waterfall loop's body (`v_readfirstlane_b32 sX, vY`;
/// `v_cmpx_eq_u32 exec_lo, sX, vY`; ...; `s_andn2_wrexec_b32 sZ, sZ`; `s_cbranch_execnz` back to
/// the readfirstlane) with no other exec write between the compare and them: by the loop's
/// exit every lane that entered it took exactly one iteration's write, so each is a full write
/// for a read after the loop (and for one inside, under the same exec, too).
fn waterfall_writes(list: &[Instruction], wave64: bool, vgprs: u16) -> std::collections::HashSet<usize> {
    let mut full = std::collections::HashSet::new();
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    for (j, w) in list.iter().enumerate() {
        if w.name() != Some("s_andn2_wrexec_b32") {
            continue;
        }
        let Some(br) = list.get(j + 1).filter(|i| i.name() == Some("s_cbranch_execnz")) else { continue };
        let Ok(Flow::Branch(t)) = gfx10::control(br, list.last().map_or(0, |l| l.offset + 4 * l.words.len()), |a| list[..at(a)].last()) else { continue };
        let top = at(t);
        let Some(ops) = list.get(top).and_then(|i| i.text(wave64).strip_prefix("v_readfirstlane_b32 ").map(str::to_string)) else { continue };
        let Some(c) = (top + 1..j).find(|&k| list[k].text(wave64) == format!("v_cmpx_eq_u32 exec_lo, {ops}")) else { continue };
        for i in &list[c + 1..j] {
            let Some((_, wr)) = crate::ir::effects_of(i, wave64, vgprs) else {
                // A scalar load (an SGPR offset form the effects table may not know) writes no exec.
                if i.name().is_some_and(|n| n.starts_with("s_load_") || n.starts_with("s_buffer_load_") || n.starts_with("s_waitcnt") || n == "s_nop" || n == "s_inst_prefetch") {
                    continue;
                }
                break;
            };
            if wr.contains(&Reg::S(126)) {
                break;
            }
            if wr.iter().any(|r| matches!(r, Reg::V(_))) {
                full.insert(i.offset);
            }
        }
    }
    full
}

/// A read of a hit kind: `==` or `!=` 0xFE or 0xFF.
fn kind_test(inst: &crate::ir::Inst, v: u8, wave64: bool) -> bool {
    let t = inst.machine.text(wave64);
    let cmp = t.strip_prefix("v_cmpx_").or_else(|| t.strip_prefix("v_cmp_")).unwrap_or("");
    (cmp.starts_with("eq_") || cmp.starts_with("ne_")) && (t.ends_with(&format!(", lit(0x000000fe), v{v}")) || t.ends_with(&format!(", lit(0x000000ff), v{v}")))
}

/// A read of a cut-off marker: `== -1` or `!= -1` (0 after a query, which always finishes).
fn marker_test(inst: &crate::ir::Inst, v: u8, wave64: bool) -> bool {
    let t = inst.machine.text(wave64);
    (t.starts_with("v_cmp_eq_") || t.starts_with("v_cmp_ne_")) && t.ends_with(&format!(", -1, v{v}"))
}

/// A read of the committed node that gives the same for the console's node pointer of a
/// committed triangle (nonzero; bit 2 clear, types 0-3) and the query's 1, and for a miss
/// (0 both): an unsigned compare with 0, `== 0` / `!= 0`, or `v_and_b32 x, 4, v` (the
/// triangle-or-procedural bit: D3D's committed status 1 or 2 is built from it).
fn hit_test(inst: &crate::ir::Inst, v: u8, wave64: bool) -> bool {
    let t = inst.machine.text(wave64);
    let cmp = t.strip_prefix("v_cmpx_").or_else(|| t.strip_prefix("v_cmp_")).unwrap_or("");
    let zero = t.ends_with(&format!(", 0, v{v}")) && (cmp.contains("_u32 ") || cmp.starts_with("eq_") || cmp.starts_with("ne_"));
    zero || t.starts_with("v_and_b32 ") && t.ends_with(&format!(", 4, v{v}"))
}

/// An unsigned compare of a count `c` with a bound, as where it splits: `c < at` on one side.
#[derive(Clone, Debug, PartialEq)]
struct Split {
    /// The bound: a literal, or an SGPR's SSA value, plus 0 or 1.
    at: (Bound, u64),
}

#[derive(Clone, Debug, PartialEq)]
enum Bound {
    Lit(u64),
    Sgpr(crate::ir::Value),
}

impl Split {
    /// Whether this compare gives the same for every count below `b`'s split.
    fn covers(&self, b: &Split) -> bool {
        match (&self.at.0, &b.at.0) {
            (Bound::Lit(x), Bound::Lit(y)) => x + self.at.1 >= y + b.at.1,
            (Bound::Sgpr(x), Bound::Sgpr(y)) => x == y && self.at.1 >= b.at.1,
            _ => false,
        }
    }
}

/// `inst` as an unsigned compare (lt, le, gt, ge) of `v{v}` with a literal, an inline integer or
/// an SGPR: where it splits the count.
fn budget_split(inst: &crate::ir::Inst, v: u8, wave64: bool, settle: &dyn Fn(crate::ir::Value) -> crate::ir::Value) -> Option<Split> {
    let t = inst.machine.text(wave64);
    let (op, rest) = t.strip_prefix("v_cmp_")?.split_once("_u32 ")?;
    let ops: Vec<&str> = rest.split(", ").collect();
    let [_, a, b] = ops[..] else { return None };
    let me = format!("v{v}");
    let (k, left) = if a == me { (b, true) } else if b == me { (a, false) } else { return None };
    let bound = if let Some(h) = k.strip_prefix("lit(0x").and_then(|x| x.strip_suffix(')')) {
        Bound::Lit(u64::from_str_radix(h, 16).ok()?)
    } else if let Ok(n) = k.parse::<u64>() {
        Bound::Lit(n)
    } else if let Some(n) = k.strip_prefix('s').and_then(|n| n.parse::<u8>().ok()) {
        Bound::Sgpr(settle(inst.reads.iter().find(|r| r.0 == Reg::S(n))?.1))
    } else {
        return None;
    };
    // With c on the left: c < K and c >= K split at K; c <= K and c > K at K + 1.
    let op = if left { op } else { match op { "lt" => "gt", "gt" => "lt", "le" => "ge", "ge" => "le", _ => return None } };
    let plus = match op { "lt" | "ge" => 0, "le" | "gt" => 1, _ => return None };
    Some(Split { at: (bound, plus) })
}

/// Whether some lane meeting `cond` holds in `v` a value made in the loop (`inside`): through
/// phis, and through partial writes to the lanes outside their guards. A value made in another
/// replaced walk (`other`) counts as this walk's unless that walk's query always writes the register;
/// else it is what entered that walk, followed from its way in.
#[allow(clippy::too_many_arguments)]
fn walk_value(p: &crate::ir::Program, st: &crate::structure::Structured, defs: &Defs, inside: &dyn Fn(usize) -> bool, other: &dyn Fn(usize, Reg) -> Option<(bool, Vec<(usize, usize)>)>, full: &std::collections::HashSet<usize>, reg: Reg, v: crate::ir::Value, cond: &mut Vec<(crate::structure::Bool, bool)>, seen: &mut std::collections::HashSet<crate::ir::Value>) -> bool {
    // A value met again on this path (a loop's phi through its own body) adds no new way in.
    if !seen.insert(v) {
        return false;
    }
    if seen.len() > 4096 {
        return true;
    }
    let Some(&(b, i)) = defs.get(&v) else { return false };
    if inside(b) {
        return st.bools.meet(cond);
    }
    if let Some((writes, ways_in)) = other(b, reg) {
        // Gone after the rewrite: its query writes the register, or it holds what came in.
        if writes {
            return false;
        }
        if ways_in.is_empty() {
            return st.bools.meet(cond);
        }
        return ways_in.into_iter().any(|(eb, ei)| {
            let Some(at) = value_at(p, eb, Some(ei), reg) else { return st.bools.meet(cond) };
            let n = cond.len();
            cond.push((st.reach[eb], true));
            if let Some(g) = st.guards[eb][ei] {
                cond.push((g, true));
            }
            let live = walk_value(p, st, defs, inside, other, full, reg, at, cond, seen);
            cond.truncate(n);
            live
        });
    }
    match i {
        None => {
            // Each argument as the lanes that come along its edge hold it: they met what holds
            // entering its predecessor.
            let args = p.blocks[b].phis.iter().find(|ph| ph.value == v).map(|ph| ph.args.clone()).unwrap_or_default();
            args.into_iter().zip(p.blocks[b].preds.clone()).any(|(a, pred)| {
                cond.push((st.reach[pred], true));
                let live = walk_value(p, st, defs, inside, other, full, reg, a, cond, seen);
                cond.pop();
                live
            })
        }
        Some(i) => {
            let inst = &p.blocks[b].insts[i];
            let Some(g) = st.guards[b][i] else { return false };
            if full.contains(&inst.machine.offset) {
                return false;
            }
            if !matches!(reg, Reg::V(_)) {
                return false;
            }
            let Some(&(_, old)) = inst.reads.iter().find(|r| r.0 == reg) else { return false };
            cond.push((g, false));
            let live = walk_value(p, st, defs, inside, other, full, reg, old, cond, seen);
            cond.pop();
            live
        }
    }
}

/// The two-dword scalar load of a structure view's descriptor nearest before instruction `k`
/// whose first dword the set-up masks with `0xffffff00` (the title address).
fn descriptor_load_x2(list: &[Instruction], k: usize) -> Option<usize> {
    (k.saturating_sub(200)..k).rev().find(|&j| list[j].name() == Some("s_load_dwordx2") && {
        let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = list[j].fields(false) else { return false };
        list[j + 1..k].iter().any(|i| i.name() == Some("s_and_b32") && i.words.get(1) == Some(&0xFFFF_FF00) && matches!(i.fields(false), Fields::Sop { ref src, .. } if src.iter().any(|s| matches!(s, Operand::Scalar { code: c, .. } if *c == code))))
    })
}

/// Rewrites `code` for verify mode; sites it cannot make safe stay as they are.
pub fn rewrite(code: &[u8], wave64: bool, vgprs: u16) -> Result<Rewritten, ShaderError> {
    Ok(rewrite_with(code, wave64, vgprs, false)?.0)
}

/// (translator lane) [`rewrite`] for `VICTORY_RT_COMMIT` (`emit::rt_commit`): the copy of each
/// walk traced at its loop's entry as [`trace_stubs`] traces it, so the check compares the
/// title's walk with the committed one. All or nothing: `None` unless every site is rewritten
/// and traced (a literal mask, a node pointer of one or two VGPRs).
pub fn rewrite_committed(code: &[u8], wave64: bool, vgprs: u16) -> Result<Option<Rewritten>, ShaderError> {
    let n = rtsites::find(code, wave64)?.len();
    let (r, traced) = rewrite_with(code, wave64, vgprs, true)?;
    Ok((n > 0 && r.sites == n && traced == n && r.skipped.is_empty()).then_some(r))
}

fn rewrite_with(code: &[u8], wave64: bool, vgprs: u16, commit: bool) -> Result<(Rewritten, usize), ShaderError> {
    let mut traced = 0;
    let sites = rtsites::find(code, wave64)?;
    let mut out = Rewritten {
        code: code.to_vec(),
        vgprs,
        sites: 0,
        skipped: Vec::new(),
    };
    if sites.is_empty() {
        return Ok((out, traced));
    }
    if wave64 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "wave64")));
        return Ok((out, traced));
    }
    let list = gfx10::decode(code)?;
    let index = |off: usize| list.partition_point(|i| i.offset < off);
    let size = |k: usize| 4 * list[k].words.len();
    // Free SGPRs: codes 0-105 nothing names.
    let mut used = [false; 128];
    for i in &list {
        if let Some((r, w)) = crate::ir::effects_of(i, false, vgprs) {
            for x in r.into_iter().chain(w) {
                if let Reg::S(c) = x {
                    used[usize::from(c.min(127))] = true;
                }
            }
        }
    }
    let free: Vec<u32> = (0..106u32).rev().filter(|&c| !used[c as usize]).take(3).collect();
    let [sk, se, sx] = free[..] else {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "no free SGPRs")));
        return Ok((out, traced));
    };
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm {
        base: code.len(),
        words: Vec::new(),
        fixups: Vec::new(),
        labels: Vec::new(),
        far: false,
    };
    let mut top_vgpr = u32::from(vgprs);
    let mut patched: Vec<usize> = Vec::new();
    let mut regions: Vec<(usize, usize)> = Vec::new();
    'site: for site in &sites {
        let skip = |out: &mut Rewritten, why| out.skipped.push((site.pop, why));
        let start = site.top_loop.unwrap_or(site.lane_loop).0;
        let end_off = site.top_loop.unwrap_or(site.lane_loop).1;
        let Some(d) = descriptor_load(&list, start) else {
            skip(&mut out, "no descriptor load");
            continue;
        };
        let (d_idx, end_idx) = (d, index(end_off));
        let region = d_idx..=end_idx;
        let in_region = |off: usize| list[d_idx].offset <= off && off <= end_off;
        let dk = list[d_idx].offset;
        if patched.iter().any(|&p| in_region(p)) || regions.iter().any(|r| r.0 <= end_off && dk <= r.1) {
            skip(&mut out, "shares code with another site");
            continue;
        }
        // Ways in past D, and flow the copy cannot keep.
        let mut exits: Vec<usize> = Vec::new();
        for (k, inst) in list.iter().enumerate() {
            let flow = gfx10::control(inst, code.len(), |a| list[..index(a)].last())?;
            let inside = region.contains(&k);
            match flow {
                Flow::Jump(t) | Flow::Branch(t) => {
                    if !inside && in_region(t) {
                        skip(&mut out, "a way into the region past its start");
                        continue 'site;
                    }
                    if inside && t == dk {
                        skip(&mut out, "a branch back to the descriptor load");
                        continue 'site;
                    }
                    if inside && !is_sopp_branch(inst) {
                        skip(&mut out, "a far jump in the region");
                        continue 'site;
                    }
                    if inside && !in_region(t) && !exits.contains(&t) {
                        exits.push(t);
                    }
                }
                Flow::Stop if inside => {
                    skip(&mut out, "the program ends in the region");
                    continue 'site;
                }
                _ => {}
            }
        }
        let last = &list[end_idx];
        let fall = last.offset + size(end_idx);
        let falls = !(last.name() == Some("s_branch"));
        if falls && !exits.contains(&fall) {
            exits.push(fall);
        }
        // The fall-through's instruction is displaced by a branch to the stub.
        let fall_idx = index(fall);
        if falls && (fall_idx >= list.len() || list[fall_idx].offset != fall) {
            skip(&mut out, "the region's fall-through");
            continue;
        }
        // Registers: read and written in the region, written.
        let (mut rd, mut wr): (Vec<Reg>, Vec<Reg>) = (Vec::new(), Vec::new());
        let mut scc_first_read = None;
        for k in region.clone() {
            if let Some((r, w)) = crate::ir::effects_of(&list[k], false, vgprs) {
                if scc_first_read.is_none() && (r.contains(&Reg::Scc) || w.contains(&Reg::Scc)) {
                    scc_first_read = Some(r.contains(&Reg::Scc));
                }
                rd.extend(r);
                wr.extend(w);
            }
        }
        if scc_first_read == Some(true) {
            skip(&mut out, "SCC live into the region");
            continue;
        }
        // SCC live at a way out (the stubs compare).
        for &x in &exits {
            let first = list[index(x)..].iter().find_map(|i| {
                let (r, w) = crate::ir::effects_of(i, false, vgprs)?;
                (r.contains(&Reg::Scc) || w.contains(&Reg::Scc)).then(|| r.contains(&Reg::Scc))
            });
            if first == Some(true) {
                skip(&mut out, "SCC live out of the region");
                continue 'site;
            }
        }
        let plain = |r: &Reg| match *r {
            Reg::V(_) => true,
            Reg::S(c) => c < 126 && c != 125,
            Reg::Scc => false,
        };
        wr.retain(plain);
        wr.sort_unstable();
        wr.dedup();
        rd.retain(|r| plain(r) && wr.contains(r));
        rd.sort_unstable();
        rd.dedup();
        // (translator lane) with `commit`, six more for the trace's operands and result.
        let need = (wr.len() + rd.len() + 4 + if commit { 6 } else { 0 }) as u32;
        if u32::from(vgprs) + need > 256 {
            skip(&mut out, "too few free VGPRs");
            continue;
        }
        let slot_a = u32::from(vgprs);
        let slot_b = slot_a + rd.len() as u32;
        let tmp = slot_b + wr.len() as u32;
        let src = |r: &Reg| match *r {
            Reg::V(v) => 0x100 + u32::from(v),
            Reg::S(c) => u32::from(c),
            Reg::Scc => unreachable!(),
        };
        let save = |asm: &mut Asm, regs: &[Reg], slot: u32| {
            for (k, r) in regs.iter().enumerate() {
                asm.words.push(v_mov(slot + k as u32, src(r)));
            }
        };
        let restore = |asm: &mut Asm, regs: &[Reg], slot: u32| {
            for (k, r) in regs.iter().enumerate() {
                match *r {
                    Reg::V(v) => asm.words.push(v_mov(u32::from(v), 0x100 + slot + k as u32)),
                    Reg::S(c) => asm.words.push(v_readfirstlane(u32::from(c), slot + k as u32)),
                    Reg::Scc => {}
                }
            }
        };
        let b_slot = |r: Reg| wr.iter().position(|&x| x == r).map(|k| slot_b + k as u32);
        // The committed distance and the hit's register, from the site.
        let t_reg = u32::from(site.committed.first().copied().unwrap_or(site.ray.extent));
        let id_reg = u32::from(site.committed.get(1).copied().unwrap_or(site.committed.first().copied().unwrap_or(site.ray.extent)));
        let (Some(t_orig), Some(id_orig)) = (b_slot(Reg::V(t_reg as u8)), b_slot(Reg::V(id_reg as u8))) else {
            skip(&mut out, "the committed registers are not written in the region");
            continue;
        };
        let Operand::Scalar { code: desc, .. } = (match list[d_idx].fields(false) {
            Fields::Smem { data: Some(d), .. } => d,
            _ => unreachable!(),
        }) else {
            continue;
        };
        let desc = u32::from(desc);

        // What a site that ends out of a branch's reach is undone to.
        let undo = (words.clone(), asm.words.len(), asm.fixups.len(), asm.labels.len(), top_vgpr, patched.len(), regions.len());
        top_vgpr = top_vgpr.max(tmp + 4 + if commit { 6 } else { 0 });
        // S1: before D.
        let s1 = asm.here();
        asm.words.push(s_mov(se, EXEC_LO));
        save(&mut asm, &rd, slot_a);
        asm.words.extend(s_mov_lit(sk, 0xFFFF_FFFF));
        asm.words.extend(&list[d_idx].words);
        asm.branch_at(S_BRANCH, dk + size(d_idx));
        // D -> S1.
        let w0 = dk / 4;
        words[w0] = sopp(S_BRANCH, ((s1 as i64 - (dk as i64 + 4)) / 4) as i32);
        for w in &mut words[w0 + 1..w0 + list[d_idx].words.len()] {
            *w = S_NOP;
        }
        // S2(k) for every way out; the fall-through's first checks it came from the region.
        let copy_start = asm.label();
        let resume: Vec<usize> = exits.iter().map(|_| asm.label()).collect();
        let mut s2 = Vec::new();
        for (k, &x) in exits.iter().enumerate() {
            let here = asm.here();
            s2.push(here);
            if falls && x == fall {
                // From elsewhere: the displaced instruction, and on.
                let from_region = asm.label();
                asm.words.extend(s_cmp_eq_lit(sk, 0xFFFF_FFFF));
                asm.branch_to(S_CBRANCH_SCC1, from_region);
                asm.bind(resume[k]);
                asm.words.extend(s_mov_lit(sk, 0));
                let displaced = &list[fall_idx];
                if is_sopp_branch(displaced) {
                    // A branch: the same, from here.
                    let Ok(Flow::Jump(t) | Flow::Branch(t)) =
                        gfx10::control(displaced, code.len(), |a| list[..index(a)].last())
                    else {
                        unreachable!()
                    };
                    asm.branch_at(displaced.opcode.into(), t);
                } else {
                    asm.words.extend(&displaced.words);
                }
                asm.branch_at(S_BRANCH, fall + size(fall_idx));
                asm.bind(from_region);
            } else {
                // Resuming here goes straight to the way out.
                let l = resume[k];
                let skip_resume = asm.label();
                asm.branch_to(S_BRANCH, skip_resume);
                asm.bind(l);
                asm.words.extend(s_mov_lit(sk, 0));
                asm.branch_at(S_BRANCH, x);
                asm.bind(skip_resume);
            }
            asm.words.extend(s_mov_lit(sk, k as u32));
            asm.words.push(s_mov(sx, EXEC_LO));
            asm.words.push(s_mov(EXEC_LO, se));
            save(&mut asm, &wr, slot_b);
            restore(&mut asm, &rd, slot_a);
            asm.branch_to(S_BRANCH, copy_start);
        }
        // The original's ways out -> S2.
        for k in region.clone() {
            let inst = &list[k];
            if !is_sopp_branch(inst) {
                continue;
            }
            let Ok(Flow::Jump(t) | Flow::Branch(t)) = gfx10::control(inst, code.len(), |a| list[..index(a)].last()) else {
                continue;
            };
            if let Some(e) = exits.iter().position(|&x| x == t) {
                let simm = (s2[e] as i64 - (inst.offset as i64 + 4)) / 4;
                words[inst.offset / 4] = (words[inst.offset / 4] & 0xFFFF_0000) | (simm as u32 & 0xFFFF);
            }
        }
        if falls {
            let e = exits.iter().position(|&x| x == fall).unwrap();
            let fw = fall / 4;
            words[fw] = sopp(S_BRANCH, ((s2[e] as i64 - (fall as i64 + 4)) / 4) as i32);
            for w in &mut words[fw + 1..fw + list[fall_idx].words.len()] {
                *w = S_NOP;
            }
            patched.push(fall);
        }
        patched.push(dk);
        regions.push((dk, fall));
        // The copy.
        asm.bind(copy_start);
        let cmp = asm.label();
        let starts: Vec<usize> = region.clone().map(|_| asm.label()).collect();
        // (translator lane) VICTORY_RT_COMMIT: the copy's walk traced as it falls into its loop
        // (the loop's back edges go past it, to the loop's own first instruction).
        let entry = index(site.top_loop.unwrap_or(site.lane_loop).0);
        let literal = match site.mask {
            rtsites::Mask::Literal(m) => Some(m),
            _ => None,
        };
        for (n, k) in region.clone().enumerate() {
            let inst = &list[k];
            if commit && k == entry && let Some(mask) = literal && (1..=2).contains(&site.ray.node.len()) {
                let t = tmp + 4;
                asm.words.push(v_mov(t, site.tmin.map_or(128, |r| 256 + u32::from(r))));
                asm.words.push(v_mov(t + 1, 0xFF));
                asm.words.push(u32::from(mask) << 24);
                asm.words.push(v_mov(t + 2, desc));
                asm.words.push(v_mov(t + 3, desc + 1));
                let r = &site.ray;
                let mut a = vec![u32::from(r.node[0]), u32::from(*r.node.last().unwrap()), t + 2, t + 3];
                a.extend(r.origin.iter().chain(&r.direction).map(|&v| u32::from(v)));
                a.extend([t, u32::from(r.extent), t + 1]);
                asm.words.extend(pseudo(TRACE, t + 4, if r.node.len() == 2 { 3 } else { 1 }, &a, desc));
                traced += 1;
            }
            asm.bind(starts[n]);
            if k == d_idx {
                asm.words.extend(&inst.words);
                asm.words.push(v_mov(tmp, desc));
                asm.words.push(v_mov(tmp + 1, desc + 1));
                asm.words.extend(pseudo(REDIRECT, tmp, 0x7, &[tmp, tmp + 1], desc));
                asm.words.push(v_readfirstlane(desc, tmp));
                asm.words.push(v_readfirstlane(desc + 1, tmp + 1));
                asm.words.push(v_mov(tmp + 3, 0x100 + tmp + 2));
                continue;
            }
            if is_sopp_branch(inst) {
                let Ok(Flow::Jump(t) | Flow::Branch(t)) = gfx10::control(inst, code.len(), |a| list[..index(a)].last()) else {
                    unreachable!()
                };
                let target = if in_region(t) { starts[index(t) - d_idx] } else { cmp };
                asm.fixups.push((asm.words.len(), target));
                asm.words.push(inst.words[0] & 0xFFFF_0000);
                continue;
            }
            asm.words.extend(&inst.words);
        }
        if falls {
            asm.branch_to(S_BRANCH, cmp);
        }
        // CMP: count, restore the original's state, resume at its way out.
        asm.bind(cmp);
        asm.words.push(s_mov(EXEC_LO, se));
        asm.words.extend(pseudo(
            CHECK,
            tmp + 2,
            0x1,
            &[t_reg, t_orig, id_reg, id_orig, tmp + 3],
            desc,
        ));
        restore(&mut asm, &wr, slot_b);
        asm.words.push(s_mov(EXEC_LO, sx));
        for (k, &l) in resume.iter().enumerate() {
            asm.words.extend(s_cmp_eq_lit(sk, k as u32));
            asm.branch_to(S_CBRANCH_SCC1, l);
        }
        asm.branch_to(S_BRANCH, resume[0]);
        // The whole program (and the stub for its first instruction) within a branch's reach.
        if asm.far || asm.here() + 64 > 4 * 0x7FFF {
            (words, top_vgpr) = (undo.0, undo.4);
            asm.words.truncate(undo.1);
            asm.fixups.truncate(undo.2);
            asm.labels.truncate(undo.3);
            asm.far = false;
            patched.truncate(undo.5);
            regions.truncate(undo.6);
            skip(&mut out, "too far for a branch");
            continue;
        }
        out.sites += 1;
    }
    // `sk` reads 0 until a region sets it: the program's first instruction is displaced.
    if out.sites > 0 {
        let first = &list[0];
        if is_sopp_branch(first) || first.offset != 0 {
            out.sites = 0;
            out.skipped.extend(sites.iter().map(|s| (s.pop, "the program's first instruction")));
            out.code = code.to_vec();
            out.vgprs = vgprs;
            return Ok((out, traced));
        }
        let init = asm.here();
        asm.words.extend(s_mov_lit(sk, 0));
        asm.words.extend(&first.words);
        asm.branch_at(S_BRANCH, 4 * first.words.len());
        words[0] = sopp(S_BRANCH, ((init as i64 - 4) / 4) as i32);
        for w in &mut words[1..first.words.len()] {
            *w = S_NOP;
        }
    }
    // A branch the 16-bit offset cannot reach: the program stays as it was.
    let far = |simm: i64| !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
    if asm.far || asm.fixups.iter().any(|&(at, l)| {
        far((asm.labels[l].unwrap_or(0) as i64 - (asm.base as i64 + 4 * at as i64 + 4)) / 4)
    }) || asm.here() > 4 * 0x7FFF
    {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "too far for a branch")));
        out.sites = 0;
        out.code = code.to_vec();
        out.vgprs = vgprs;
        return Ok((out, traced));
    }
    let appended = asm.finish();
    words.extend(appended);
    out.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    out.vgprs = top_vgpr.min(256) as u16;
    let _ = S_CBRANCH_SCC0;
    Ok((out, traced))
}

/// Second images of native ray tracing (`VICTORY_RT_SECOND`, `emit::rt_second`): in a program
/// that answers its node tests natively, each site's root pointer goes to the host's image of
/// its structure at the second address the registry gives (`victory_rt_redirect`, as verify
/// mode's copy does), so the title's loop walks the image while the DLL's BVH stays at Dest for
/// the programs left on the console's test. A structure with no second image keeps its pointer.
///
/// ```text
/// D (the descriptor load the root pointer comes from)  ->  s_branch S
/// S: D; with no lane active, back (the redirect reads a lane); victory_rt_redirect on its
///    dwords 0-1; back after D
/// ```
///
/// Three VGPRs past the program's own; SCC untouched. Wave64 programs, sites without a
/// descriptor load, or sites that share one, stay as they are (named in [`Rewritten::skipped`]).
pub fn redirect(code: &[u8], wave64: bool, vgprs: u16) -> Result<Rewritten, ShaderError> {
    let sites = rtsites::find(code, wave64)?;
    let mut out = Rewritten { code: code.to_vec(), vgprs, sites: 0, skipped: Vec::new() };
    if sites.is_empty() {
        return Ok(out);
    }
    if wave64 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "wave64")));
        return Ok(out);
    }
    if u32::from(vgprs) + 3 > 256 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "too few free VGPRs")));
        return Ok(out);
    }
    let list = gfx10::decode(code)?;
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let tmp = u32::from(vgprs);
    let mut done: Vec<usize> = Vec::new();
    for site in &sites {
        let start = site.top_loop.unwrap_or(site.lane_loop).0;
        let Some(d) = descriptor_load(&list, start) else {
            out.skipped.push((site.pop, "no descriptor load"));
            continue;
        };
        if done.contains(&d) {
            // Its descriptor is redirected already (sites sharing one load).
            out.sites += 1;
            continue;
        }
        let Fields::Smem { data: Some(Operand::Scalar { code: desc, .. }), .. } = list[d].fields(false) else {
            out.skipped.push((site.pop, "a descriptor load without a destination"));
            continue;
        };
        let (desc, dk, len) = (u32::from(desc), list[d].offset, list[d].words.len());
        let s = asm.here();
        asm.words.extend(&list[d].words);
        asm.branch_at(S_CBRANCH_EXECZ, dk + 4 * len);
        asm.words.push(v_mov(tmp, desc));
        asm.words.push(v_mov(tmp + 1, desc + 1));
        asm.words.extend(pseudo(REDIRECT, tmp, 0x7, &[tmp, tmp + 1], desc));
        asm.words.push(v_readfirstlane(desc, tmp));
        asm.words.push(v_readfirstlane(desc + 1, tmp + 1));
        asm.branch_at(S_BRANCH, dk + 4 * len);
        let w0 = dk / 4;
        words[w0] = sopp(S_BRANCH, ((s as i64 - (dk as i64 + 4)) / 4) as i32);
        for w in &mut words[w0 + 1..w0 + len] {
            *w = S_NOP;
        }
        done.push(d);
        out.sites += 1;
    }
    let far = |simm: i64| !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
    if out.sites == 0 || asm.far || done.iter().any(|&d| far((asm.base as i64 - list[d].offset as i64) / 4)) || asm.here() > 4 * 0x7FFF {
        if out.sites > 0 {
            out.skipped.extend(sites.iter().map(|s| (s.pop, "too far for a branch")));
        }
        out.sites = 0;
        out.code = code.to_vec();
        return Ok(out);
    }
    words.extend(asm.finish());
    out.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    out.vgprs = vgprs + 3;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The redirect stub decodes as written: the descriptor load, two moves, the redirect with
    /// its two address operands and three results, two readfirstlanes back, and the branch.
    #[test]
    fn the_redirect_stub_decodes() {
        let d: [u32; 2] = [0xF408_0114, 0xFA00_0000]; // s_load_dwordx4 s[4:7], s[40:41], null
        let mut w = d.to_vec();
        w.push(sopp(S_CBRANCH_EXECZ, -1)); // to after the load (byte 8)
        w.push(v_mov(40, 4));
        w.push(v_mov(41, 5));
        w.extend(pseudo(REDIRECT, 40, 0x7, &[40, 41], 4));
        w.push(v_readfirstlane(4, 40));
        w.push(v_readfirstlane(5, 41));
        w.push(sopp(S_BRANCH, -9)); // back to after the load (byte 8)
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let list = gfx10::decode(&bytes).unwrap();
        let names: Vec<&str> = list.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(
            names,
            ["s_load_dwordx4", "s_cbranch_execz", "v_mov_b32", "v_mov_b32", "victory_rt_redirect", "v_readfirstlane_b32", "v_readfirstlane_b32", "s_branch"]
        );
    }

    /// A program without a traversal site comes back as it was.
    #[test]
    fn a_program_without_sites_is_not_redirected() {
        let code: Vec<u8> = [0xBF81_0000u32].iter().flat_map(|x| x.to_le_bytes()).collect(); // s_endpgm
        let r = redirect(&code, false, 24).unwrap();
        assert_eq!((r.code, r.sites, r.vgprs), (code, 0, 24));
    }

    #[test]
    fn the_verify_instructions_decode_with_their_operands() {
        let w = pseudo(CHECK, 40, 1, &[18, 41, 15, 42, 43], 0);
        let code: Vec<u8> = w.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        let list = gfx10::decode(&code).unwrap();
        assert_eq!(list[0].name(), Some("victory_rt_check"));
        let Fields::Image { data, addr, rsrc, .. } = list[0].fields(false) else { panic!() };
        assert_eq!(data, Operand::Vector { reg: 40, dwords: 1 });
        let regs: Vec<u8> = addr.iter().map(|a| if let Operand::Vector { reg, .. } = a { *reg } else { 0 }).collect();
        assert_eq!(regs, vec![18, 41, 15, 42, 43]);
        assert_eq!(rsrc, Operand::Scalar { code: 0, dwords: 4 });
        let w = pseudo(REDIRECT, 40, 7, &[40, 41], 4);
        let code: Vec<u8> = w.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        let list = gfx10::decode(&code).unwrap();
        assert_eq!(list[0].name(), Some("victory_rt_redirect"));
        let Fields::Image { data, .. } = list[0].fields(false) else { panic!() };
        assert_eq!(data, Operand::Vector { reg: 40, dwords: 3 });
    }
}
