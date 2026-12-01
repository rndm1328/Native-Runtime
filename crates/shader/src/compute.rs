//! Lane H: the compute stage's pieces of the lifter (a child module of `lift`, so it works on
//! the lifter's own context). Shared memory (LDS) and barriers, the questions a console program
//! asks of its whole wave (plan 7a: wave64 made exact through shared memory), and the lane-count
//! operations on masks. Every meaning is from AMD's RDNA 2 instruction set guide (2020-11-30),
//! cited by section; what the guide does not say is marked inferred.
//!
//! The console wave of a thread is its flat index gi divided by the wave size, and its lane is
//! gi mod the wave size (threads fill waves in flat order: inferred, the layout lane D's lane
//! exchange already assumes). Nothing here depends on the PC's own wave size: every question
//! the console asks of its wave is answered through groupshared memory between barriers, so a
//! wave64 program is exact on 32-lane hardware.

use super::*;
use crate::structure::Act;

/// Lane H's part of the lifter's context.
#[derive(Default)]
pub(super) struct State {
    /// The program's LDS allocation in dwords (0: none).
    lds_words: u32,
    lds_used: bool,
    /// Ballots emitted so far (names b{n}_lo / b{n}_hi; any ballot needs bal_).
    ballots: u32,
    /// Some thread may have ended while others go on (an end under a lane test or a group split,
    /// or in a loop): a barrier is then not group-uniform in HLSL, so barriers are refused.
    pub(super) partial_end: bool,
    ldepth: u32,
    gdepth: u32,
    frames: Vec<u8>,
    /// Per predicated frame (frames bit 4), the convergence state outside it: inside, the frame
    /// is a converged scope of its own (lane A's predicated loops).
    outside: Vec<(u32, u32, Vec<Option<(String, bool)>>)>,
    /// Group-wide votes emitted so far (names ga{n}).
    #[allow(dead_code)]
    votes: u32,
    /// Enclosing constructs, innermost last: a lane if's condition and whether its else part is
    /// open, or None for anything else (a frame, a wave or uniform if).
    open: Vec<Option<(String, bool)>>,
    /// HLSL helper functions (typed image access), in order of first use.
    helpers: Vec<String>,
    /// A typed buffer load through a RW view: amd_fmt and vb_bytes for RWByteAddressBuffer.
    pub(super) rw_fmt: bool,
    /// A typed buffer store: amd_fmt_st.
    st_fmt: bool,
    /// The instruction asking the wave, for refusals.
    what: &'static str,
    /// SCC branches (instruction index) whose condition is the same for every console wave of the
    /// group (`group_uniform_branches`); every other branch may differ between waves.
    uniform: std::collections::BTreeSet<usize>,
    /// VGPRs the compiler keeps scalar registers in, one per lane (`spill_vgprs`).
    spill: std::collections::BTreeSet<u32>,
}

/// Compute launch: the LDS allocation from the dispatch blob's word 6 (read as
/// COMPUTE_PGM_RSRC2), bits 23:15 in 512-byte units (exe: X-587, from the data; request H-01 to
/// lane X): the 480 compute programs that use LDS memory all have it non-zero, the 2,204 others
/// zero; no DS immediate offset reaches the end it gives, and 210 programs pass half of it.
pub(super) fn setup(c: &mut Ctx, rsrc2: u32, code: &[u8]) {
    c.h.lds_words = (rsrc2 >> 15 & 0x1ff) * 128;
    let code = crate::isa::decode(code).unwrap_or_default();
    c.h.uniform = group_uniform_branches(&code, rsrc2);
    c.h.spill = spill_vgprs(&code);
}

/// The compiler parks scalar registers in the lanes of a VGPR it keeps for that: v_writelane
/// into lane k (a constant) and v_readlane back from lane k, the VGPR touched by nothing else.
/// No HLSL wave intrinsic compiles to v_writelane on the console shader compiler, at either wave size.
/// Each (VGPR, lane) is then one plain variable.
fn spill_vgprs(code: &[Inst]) -> std::collections::BTreeSet<u32> {
    let lane_const = |i: &Inst| i.enc == crate::isa::Enc::Vop3 && (128..=192).contains(&i.f(49, 41)) && i.f(15, 8) == 0 && i.f(63, 59) == 0;
    let spill_op = |i: &Inst| matches!(i.name(), Some("v_writelane_b32" | "v_readlane_b32")) && lane_const(i);
    let mut v: std::collections::BTreeSet<u32> = code.iter().filter(|i| i.name() == Some("v_writelane_b32") && lane_const(i)).map(|i| i.f(7, 0)).collect();
    for i in code {
        let (r, w) = crate::structure::regs::regs(i);
        if spill_op(i) {
            continue;
        }
        for x in r.into_iter().chain(w) {
            if x >= 256 {
                v.remove(&(x - 256));
            }
        }
    }
    v
}

/// v_writelane / v_readlane on a spill VGPR (`spill_vgprs`): the variable sp{v}_{lane}. Both
/// act whatever exec holds (guide 12.12), as the plain assignment does for the thread.
pub(super) fn spill(c: &mut Ctx, i: &Inst, name: &str) -> Option<Result<(), String>> {
    if i.enc != crate::isa::Enc::Vop3 || !(128..=192).contains(&i.f(49, 41)) || i.f(15, 8) != 0 || i.f(63, 59) != 0 {
        return None;
    }
    let k = i.f(49, 41) - 128;
    let r = (|| match name {
        "v_writelane_b32" if c.h.spill.contains(&i.f(7, 0)) => {
            let v = i.f(7, 0);
            let x = c.src(i.f(40, 32), i.lit)?;
            let decl = format!("    uint sp{v}_{k} = 0u;");
            if !c.pre.contains(&decl) {
                writeln!(c.pre, "{decl}").unwrap();
            }
            writeln!(c.body, "    sp{v}_{k} = {x};").unwrap();
            Ok(())
        }
        "v_readlane_b32" if i.f(40, 32) >= 256 && c.h.spill.contains(&(i.f(40, 32) - 256)) => {
            let (v, d) = (i.f(40, 32) - 256, i.f(7, 0));
            if d > 105 {
                return refuse(format!("{name} into a special register"));
            }
            let decl = format!("    uint sp{v}_{k} = 0u;");
            if !c.pre.contains(&decl) {
                return refuse(format!("{name}: lane {k} of spill v{v} read before any write"));
            }
            clobber(c, d)?;
            c.written_s.insert(d);
            c.max_s = c.max_s.max(d);
            writeln!(c.body, "    s{d} = sp{v}_{k};").unwrap();
            Ok(())
        }
        _ => Err(String::new()),
    })();
    match r {
        Err(e) if e.is_empty() => None,
        r => Some(r),
    }
}

/// The SCC branches whose condition is the same for every console wave of one group. Every wave of a group starts with the same user registers and group ids (guide 3.12);
/// a scalar value differs between waves only through a wave's own data: a vector value read
/// into a scalar (readfirstlane, readlane, a compare's mask, a carry), exec or vcc read as data,
/// hardware state (s_getreg, the clocks, messages), the group-info word (it holds the wave's
/// index), or a scalar load whose address depends on one of those. Flow-insensitive: a register
/// varying anywhere counts as varying everywhere. SCC at a branch is that of the scalar
/// instructions back to its last writer in the same straight run (a jump target in between
/// counts as varying).
fn group_uniform_branches(code: &[Inst], rsrc2: u32) -> std::collections::BTreeSet<usize> {
    use crate::isa::Enc;
    let mut v = [false; 128];
    if rsrc2 >> 10 & 1 == 1 {
        let r = (rsrc2 >> 1 & 0x1f) + (rsrc2 >> 7 & 1) + (rsrc2 >> 8 & 1) + (rsrc2 >> 9 & 1);
        v[r as usize] = true;
    }
    let targets: std::collections::BTreeSet<u32> = code.iter().filter(|i| i.enc == Enc::Sopp && (2..=9).contains(&i.op)).map(|i| (i.off as i64 + 4 + 4 * (i.w[0] as u16 as i16 as i64)) as u32).collect();
    // Scalar ALU instructions that leave SCC as it was (guide 12.1-12.4, the SCC column).
    let keeps = |n: &str| ["s_mov", "s_cmov", "s_movk", "s_cmovk", "s_cselect", "s_mul_i32", "s_mul_hi", "s_mulk", "s_bfm", "s_brev", "s_getpc", "s_sext", "s_bitset", "s_movrel", "s_setreg", "s_getreg", "s_version", "s_call"].iter().any(|p| n.starts_with(p)) && !n.contains("saveexec");
    let reads_scc = |n: &str| ["s_cselect", "s_cmov", "s_addc", "s_subb", "s_cbranch_scc"].iter().any(|p| n.starts_with(p));
    let salu = |i: &Inst| matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk);
    let scc_at = |k: usize, v: &[bool; 128]| -> bool {
        let mut j = k;
        while j > 0 {
            if targets.contains(&code[j].off) {
                return true;
            }
            j -= 1;
            let i = &code[j];
            let n = i.name().unwrap_or("");
            if !salu(i) || keeps(n) {
                continue;
            }
            // A writer that also reads SCC (s_addc, s_subb) is taken as varying.
            return crate::sin::reads(i).iter().any(|&r| r >= 106 || v[r as usize]) || reads_scc(n);
        }
        true
    };
    loop {
        let mut changed = false;
        for (k, i) in code.iter().enumerate() {
            let n = i.name().unwrap_or("");
            let w = crate::sin::writes(i);
            if w.is_empty() {
                continue;
            }
            let vec_src = !salu(i) && i.enc != Enc::Smem;
            let hw = n.starts_with("s_getreg") || n.starts_with("s_memtime") || n.starts_with("s_memrealtime") || n.starts_with("s_sendmsg");
            let from = vec_src || hw || crate::sin::reads(i).iter().any(|&r| r >= 106 || v[r as usize]) || (reads_scc(n) && scc_at(k, &v));
            if from {
                for r in w {
                    if r < 128 && !v[r as usize] {
                        v[r as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    code.iter().enumerate().filter(|(k, i)| i.name().is_some_and(|n| n.starts_with("s_cbranch_scc")) && !scc_at(*k, &v)).map(|(k, _)| k).collect()
}

/// A wave-uniform branch whose test is the same for every wave of the group.
fn group_uniform(c: &Ctx, t: &crate::structure::Test) -> bool {
    matches!(t, crate::structure::Test::Uniform(k) if c.h.uniform.contains(k))
}

/// Groupshared declarations and helpers for the top of the HLSL (after the lane exchange array).
/// D3D12 gives a group 32 KiB of groupshared memory: past that is a platform limit, named.
pub(super) fn decls(c: &Ctx, h: &mut String) -> Result<(), String> {
    let mut bytes = if c.exchange { 4 * c.group } else { 0 };
    if c.h.lds_used {
        let n = c.h.lds_words;
        bytes += 4 * n;
        // Guide 9.6: an LDS address outside the allocation writes nothing and reads zero.
        // ponytail: each dword is checked on its own and the low two address bits are dropped;
        // M0's clamp is not modelled (inferred: the programs leave it at -1).
        writeln!(h, "groupshared uint lds_[{n}];").unwrap();
        writeln!(h, "uint lds_ld(uint a) {{ uint i = a >> 2; return i < {n}u ? lds_[i] : 0u; }}").unwrap();
        writeln!(h, "void lds_st(uint a, uint v) {{ uint i = a >> 2; if (i < {n}u) lds_[i] = v; }}").unwrap();
        // Sub-dword writes clear then set their bytes atomically, so threads writing the other
        // bytes of the same dword keep theirs.
        writeln!(h, "void lds_stn(uint a, uint v, uint m) {{ uint i = a >> 2; uint sh = (a & 3u) * 8u; if (i < {n}u) {{ InterlockedAnd(lds_[i], ~(m << sh)); InterlockedOr(lds_[i], (v & m) << sh); }} }}").unwrap();
    }
    if c.h.rw_fmt {
        // lane D's typed-buffer helpers again, over a RW view (HLSL overloads by type).
        let vb = PKRTZ.lines().find(|l| l.starts_with("uint vb_bytes(ByteAddressBuffer")).ok_or("no vb_bytes helper")?;
        let at = PKRTZ.find("uint4 amd_fmt(ByteAddressBuffer").ok_or("no amd_fmt helper")?;
        let end = at + PKRTZ[at..].find("\n}\n").ok_or("amd_fmt without its end")? + 3;
        writeln!(h, "{}", vb.replace("ByteAddressBuffer b", "RWByteAddressBuffer b")).unwrap();
        h.push_str(&PKRTZ[at..end].replace("ByteAddressBuffer b", "RWByteAddressBuffer b"));
    }
    if c.h.st_fmt {
        h.push_str(FMT_STORE);
    }
    if !c.h.helpers.is_empty() {
        writeln!(h, "{FMT_CLASS}").unwrap();
        for f in &c.h.helpers {
            writeln!(h, "{f}").unwrap();
        }
    }
    if c.h.ballots > 0 {
        let words = c.group.div_ceil(64) * 2;
        bytes += 4 * words;
        writeln!(h, "groupshared uint bal_[{words}];").unwrap();
    }
    if bytes > 32768 {
        return refuse(format!("groupshared memory {bytes} bytes (LDS {} + the lifter's arrays) past D3D12's 32 KiB", 4 * c.h.lds_words));
    }
    Ok(())
}

/// The whole thread group reaches this point together, so a group barrier is legal in HLSL: no
/// lane-divergent construct encloses it, no thread can have ended early, and either the group is
/// one console wave (wave-uniform flow is then group-uniform) or no construct encloses it.
fn converged(c: &Ctx, what: &str) -> Result<(), String> {
    if c.group == 0 {
        return refuse(format!("{what} outside compute"));
    }
    if c.h.ldepth > 0 {
        return refuse(format!("{what} under a lane test"));
    }
    if c.h.partial_end {
        return refuse(format!("{what} after some threads may have ended"));
    }
    if c.h.gdepth > 0 || multi(c) && !c.cond.is_empty() {
        return refuse(format!("{what} inside a branch or loop of a group of several waves"));
    }
    Ok(())
}

/// Tree mode: the group's convergence as the tree is emitted (lane D's lane_depth also counts
/// wave-level ifs, which keep a console wave together). `ldepth`: enclosing lane ifs and frames
/// left by a break under one. `gdepth`, only when a group holds several console waves:
/// enclosing wave and uniform ifs, loops, and frames left by a break under those. `frames`: per
/// open frame, what its divergence added (1 lane, 2 group).
fn multi(c: &Ctx) -> bool {
    c.group > c.wave
}

pub(super) fn enter_if(c: &mut Ctx, t: &crate::structure::Test) -> (bool, bool) {
    let lane = matches!(t, crate::structure::Test::Lane(_));
    c.h.open.push(match t {
        crate::structure::Test::Lane(k) => Some((format!("t{}_{}", k.at, k.reg), false)),
        _ => None,
    });
    let group = !lane && multi(c) && !group_uniform(c, t);
    c.h.ldepth += lane as u32;
    c.h.gdepth += group as u32;
    (lane, group)
}

/// The if's else part begins.
pub(super) fn else_part(c: &mut Ctx) {
    if let Some(Some(x)) = c.h.open.last_mut() {
        x.1 = true;
    }
}

pub(super) fn leave_if(c: &mut Ctx, k: (bool, bool)) {
    c.h.open.pop();
    c.h.ldepth -= k.0 as u32;
    c.h.gdepth -= k.1 as u32;
}

/// A loop in a multi-wave group may run different counts per wave; a loop holding an end may
/// end some threads while others go round again.
/// `live`: Some(this thread's live bit) for lane A's predicated loop, which every thread of the
/// group runs every iteration (its exits are its own breaks and continues, which clear the live
/// bit or skip the rest of the round; its body's nodes are guarded through `guard`). Entered
/// converged, it is a converged scope: barriers at its body's top level and ballots in its
/// guards (closed and reopened as lane ifs) are group-uniform.
pub(super) fn enter_frame(c: &mut Ctx, is_loop: bool, body: &[crate::structure::Node], live: Option<&str>) {
    if live.is_some() && c.h.ldepth == 0 && c.h.gdepth == 0 && !c.h.partial_end {
        let open = std::mem::take(&mut c.h.open);
        c.h.outside.push((c.h.ldepth, c.h.gdepth, open));
        c.h.frames.push(4);
        return;
    }
    fn ends(ns: &[crate::structure::Node]) -> bool {
        use crate::structure::Node;
        ns.iter().any(|n| match n {
            Node::End => true,
            Node::If { then, els, .. } => ends(then) || ends(els),
            Node::Block(b) | Node::Loop(b) => ends(b),
            _ => false,
        })
    }
    if is_loop && ends(body) {
        c.h.partial_end = true;
    }
    let m = multi(c);
    // A loop's count per wave follows its exits: tests the waves may answer differently split
    // the group (below); a loop left only under group-uniform tests runs alike in every wave.
    c.h.frames.push(0);
    c.h.open.push(None);
    // A loop left by a break (or continued) under a splitting test runs its whole body on fewer
    // threads from the second iteration on, not only after the jump.
    if is_loop {
        if body.iter().any(|n| jumps(c, n, false, m, true)) {
            *c.h.frames.last_mut().unwrap() |= 1;
            c.h.ldepth += 1;
        }
        if m && body.iter().any(|n| jumps(c, n, false, m, false)) {
            *c.h.frames.last_mut().unwrap() |= 2;
            c.h.gdepth += 1;
        }
    }
}

pub(super) fn leave_frame(c: &mut Ctx) {
    let f = c.h.frames.pop().unwrap_or(0);
    if f & 4 != 0 {
        let (l, g, open) = c.h.outside.pop().unwrap();
        (c.h.ldepth, c.h.gdepth, c.h.open) = (l, g, open);
        return;
    }
    c.h.open.pop();
    c.h.ldepth -= (f & 1) as u32;
    c.h.gdepth -= (f >> 1 & 1) as u32;
}

/// Lane A's guard around a node of a predicated loop's body (`if ({cond}) {`, cond the live
/// bit and not continued): a lane if as far as convergence goes, so a ballot inside it closes it
/// and asks the group with `cond` in its bit.
#[allow(dead_code)] // until lane A's tree.rs calls it
pub(super) fn guard(c: &mut Ctx, cond: &str) {
    c.h.open.push(Some((cond.to_string(), false)));
    c.h.ldepth += 1;
}

/// The end of `guard`'s if.
#[allow(dead_code)] // until lane A's tree.rs calls it
pub(super) fn unguard(c: &mut Ctx) {
    c.h.open.pop();
    c.h.ldepth -= 1;
}

/// Whether `bit` is set in any thread of the group (an HLSL bool), asked where every thread
/// of the group is present: a predicated loop's body at its top level, at the end of a round.
#[allow(dead_code)] // until lane A's tree.rs calls it
pub(super) fn group_any(c: &mut Ctx, bit: &str) -> Result<String, String> {
    converged(c, "a predicated loop's vote")?;
    let n = c.h.votes;
    c.h.votes += 1;
    // bal_ is declared once a ballot is counted.
    c.h.ballots += 1;
    writeln!(c.pre, "    bool ga{n} = false;").unwrap();
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync(); if ((gi & 31u) == 0u) bal_[gi >> 5] = 0u; GroupMemoryBarrierWithGroupSync();").unwrap();
    writeln!(c.body, "    if ({bit}) InterlockedOr(bal_[gi >> 5], 1u << (gi & 31u)); GroupMemoryBarrierWithGroupSync();").unwrap();
    writeln!(c.body, "    {{ uint a_ = 0u; for (uint w_ = 0u; w_ < {}u; w_++) a_ |= bal_[w_]; ga{n} = a_ != 0u; }}", c.group.div_ceil(32)).unwrap();
    Ok(format!("ga{n}"))
}

/// Before node `n` of the innermost frame's body: a break or continue under a test in `n`
/// leaves the rest of the frame to fewer threads.
pub(super) fn frame_node(c: &mut Ctx, n: &crate::structure::Node) {
    let m = multi(c);
    let Some(&f) = c.h.frames.last() else { return };
    let l = f & 1 == 0 && jumps(c, n, false, m, true);
    let g = f & 2 == 0 && m && jumps(c, n, false, m, false);
    let f = c.h.frames.last_mut().unwrap();
    if l {
        *f |= 1;
        c.h.ldepth += 1;
    }
    if g {
        *f |= 2;
        c.h.gdepth += 1;
    }
}

/// Whether `n` holds a break or continue under a test that splits the group (a lane test; with
/// several waves per group (`multi`) and not `lane_only`, any test).
fn jumps(c: &Ctx, n: &crate::structure::Node, under: bool, multi: bool, lane_only: bool) -> bool {
    use crate::structure::{Node, Test};
    match n {
        Node::Break(_) | Node::Continue(_) => under,
        Node::If { test, then, els } => {
            let split = match test {
                Test::Lane(_) => true,
                _ => !lane_only && multi && !group_uniform(c, test),
            };
            let u = under || split;
            then.iter().chain(els.iter()).any(|x| jumps(c, x, u, multi, lane_only))
        }
        Node::Block(b) | Node::Loop(b) => b.iter().any(|x| jumps(c, x, under, multi, lane_only)),
        _ => false,
    }
}

/// An end reached while other threads of the group may go on.
pub(super) fn end(c: &mut Ctx) {
    if c.h.ldepth > 0 || c.h.gdepth > 0 {
        c.h.partial_end = true;
    }
}

/// S_BARRIER (guide 12.5 SOPP, 4.3): every wave of the group waits for the others.
/// Under nothing but lane ifs, the barrier is taken with the ifs closed: s_barrier is a scalar
/// instruction every wave runs whatever its exec, and a wave cannot be branched around a barrier
/// the other waves still reach (the group would never meet), so every thread of the group is at
/// it on the console; where all waves skip it alike, the extra sync orders nothing new.
pub(super) fn barrier(c: &mut Ctx) -> Result<(), String> {
    if let Some((_, reopen)) = split(c, true)? {
        writeln!(c.body, "    GroupMemoryBarrierWithGroupSync();").unwrap();
        c.body.push_str(&reopen);
        return Ok(());
    }
    converged(c, "s_barrier")?;
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync();").unwrap();
    Ok(())
}

/// The console wave's mask of a per-thread bit: (low word, high word) as HLSL names; the high
/// word is "0u" in wave32. Every thread sets its bit in its 32-lane word of bal_ between barriers.
fn ballot(c: &mut Ctx, bit: &str) -> Result<(String, String), String> {
    let what = format!("{} (the console wave's mask of {bit})", c.h.what);
    // Inside lane ifs only, of an exec bit or of a lane mask read as data: asked with the ifs
    // closed (see split), of the threads present only, as the structurer's check takes a mask
    // read as data (check.rs: the bits of the threads at that point).
    let exec = bit == "act_" || bit.starts_with('t') && bit.ends_with("_126") || bit.starts_with('m') || bit == "vcc_l";
    let (bit, reopen) = match split(c, exec)? {
        Some((conds, reopen)) => (format!("({conds} && {bit})"), reopen),
        None => {
            converged(c, &what)?;
            (bit.to_string(), String::new())
        }
    };
    let r = ballot_here(c, &bit);
    c.body.push_str(&reopen);
    Ok(r)
}

/// Inside nothing but lane ifs (no frame, loop or other if between the converged group and
/// here, no early end), the group is converged again once those ifs are closed: closes them and
/// returns (this thread's being inside them, the text that reopens them). The statements and
/// the threads that run them are unchanged. A question about a bit asked this way is exact only
/// for bits that are 0 for threads outside the ifs, as exec bits are (`exec_bit`).
fn split(c: &mut Ctx, exec_bit: bool) -> Result<Option<(String, String)>, String> {
    if c.h.ldepth == 0 || !exec_bit || c.h.partial_end || c.h.gdepth > 0 || c.group == 0 {
        return Ok(None);
    }
    let lanes: Option<Vec<(String, bool)>> = c.h.open.iter().cloned().collect();
    let Some(lanes) = lanes.filter(|l| l.len() as u32 == c.h.ldepth) else { return Ok(None) };
    let conds: Vec<String> = lanes.iter().map(|(t, e)| if *e { format!("!{t}") } else { t.clone() }).collect();
    for _ in &lanes {
        writeln!(c.body, "    }}").unwrap();
    }
    let mut reopen = String::new();
    for k in &conds {
        writeln!(reopen, "    if ({k}) {{").unwrap();
    }
    Ok(Some((format!("({})", conds.join(" && ")), reopen)))
}

/// The ballot itself, at a point the whole group reaches.
fn ballot_here(c: &mut Ctx, bit: &str) -> (String, String) {
    let n = c.h.ballots;
    c.h.ballots += 1;
    let lo = format!("b{n}_lo");
    writeln!(c.pre, "    uint {lo} = 0u;").unwrap();
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync(); if ((gi & 31u) == 0u) bal_[gi >> 5] = 0u; GroupMemoryBarrierWithGroupSync();").unwrap();
    writeln!(c.body, "    if ({bit}) InterlockedOr(bal_[gi >> 5], 1u << (gi & 31u)); GroupMemoryBarrierWithGroupSync();").unwrap();
    if c.wave == 64 {
        let hi = format!("b{n}_hi");
        writeln!(c.pre, "    uint {hi} = 0u;").unwrap();
        writeln!(c.body, "    {lo} = bal_[(gi >> 5) & ~1u]; {hi} = bal_[(gi >> 5) | 1u];").unwrap();
        (lo, hi)
    } else {
        writeln!(c.body, "    {lo} = bal_[gi >> 5];").unwrap();
        (lo, "0u".to_string())
    }
}

/// A wave-level branch's test (the structurer's Test::Wave: taken when any lane of the console
/// wave has its bit) in a wave64 compute program.
pub(super) fn wave_any(c: &mut Ctx, bit: &str) -> Result<String, String> {
    c.h.what = "a wave-level branch";
    let (lo, hi) = ballot(c, bit)?;
    Ok(format!("(({lo} | {hi}) != 0u)"))
}

/// A lane mask read as a number (a mask register or its high word as an ordinary source): the
/// console wave's mask, by ballot where the group is converged.
pub(super) fn mask_value(c: &mut Ctx, code: u32) -> Result<String, String> {
    let Some((bit, high)) = mask_of(c, code) else { return refuse(format!("lane mask s{code} used as data")) };
    c.h.what = "a lane mask used as data";
    let (lo, hi) = ballot(c, &bit)?;
    Ok(if high { hi } else { lo })
}

/// The per-thread bit of a mask operand, and whether the operand is the mask's high word.
fn mask_of(c: &mut Ctx, code: u32) -> Option<(String, bool)> {
    let exec = if c.tree { "act_" } else { "true" };
    match code {
        126 => Some((exec.to_string(), false)),
        127 if c.wave == 64 => Some((exec.to_string(), true)),
        106 if c.vcc => Some(("vcc_l".to_string(), false)),
        107 if c.vcc && c.wave == 64 => Some(("vcc_l".to_string(), true)),
        r if r < 104 && c.masks.contains(&r) => Some((format!("m{r}"), false)),
        r if r < 105 && r % 2 == 1 && c.wave == 64 && c.masks.contains(&(r - 1)) => Some((format!("m{}", r - 1), true)),
        _ => None,
    }
}

/// Writes a VGPR, for this thread only when it is active (Act::Run predicates it).
fn put_v(c: &mut Ctx, act: Act, dst: u32, e: &str) {
    let d = c.vdst(dst);
    if act == Act::Run {
        writeln!(c.body, "    if (act_) {d} = {e};").unwrap();
    } else {
        writeln!(c.body, "    {d} = {e};").unwrap();
    }
}

fn put_s(c: &mut Ctx, d: u32, e: &str) -> Result<(), String> {
    clobber(c, d)?;
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    writeln!(c.body, "    s{d} = {e};").unwrap();
    Ok(())
}

/// Instructions that ask the whole console wave, emitted outside any per-thread predicate (they
/// hold barriers). `act` is the structurer's activity (On outside tree mode). Ok(false): not one
/// of them, and the lifter goes on as before.
pub(super) fn wave_inst(c: &mut Ctx, i: &Inst, act: Act) -> Result<bool, String> {
    if c.group == 0 {
        return Ok(false);
    }
    let Some(name) = i.name() else { return Ok(false) };
    c.h.what = name;
    match (i.enc, name) {
        // V_MBCNT_LO/HI_U32_B32 (guide 12.12 VOP3): D = S1 + the count of S0's bits below this
        // lane, in mask word 0 (lanes 0-31) or word 1 (32-63); in wave32 the HI form is a move.
        (Enc::Vop3, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") => {
            if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
                return refuse(format!("{name} with modifiers"));
            }
            if act == Act::Off {
                return refuse(format!("{name} on an inactive thread"));
            }
            let (dst, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
            let p = format!("(gi & {}u)", c.wave - 1);
            let below = if name == "v_mbcnt_hi_u32_b32" {
                if c.wave == 32 { "0u".to_string() } else { format!("({p} >= 32u ? (1u << ({p} - 32u)) - 1u : 0u)") }
            } else {
                format!("({p} < 32u ? (1u << {p}) - 1u : 0xffffffffu)")
            };
            let word = match mask_of(c, s0) {
                Some((bit, hi)) => {
                    let (lo, h) = ballot(c, &bit)?;
                    if hi { h } else { lo }
                }
                None => c.src(s0, i.lit)?,
            };
            let add = c.src(s1, i.lit)?;
            put_v(c, act, dst, &format!("({add} + countbits({word} & {below}))"));
            Ok(true)
        }
        // V_READFIRSTLANE_B32 (guide 12.8 VOP1): the SGPR takes S0 of the first lane set in exec
        // (lane 0 when exec is 0), the read ignoring exec. Wave32 stays with lanes D and C
        // (WaveReadLaneFirst); wave64 goes through the ballot and the lane exchange.
        (Enc::Vop1, "v_readfirstlane_b32") if i.ext == Ext::None && c.wave == 64 => {
            let (d, s0) = (i.f(24, 17), i.f(8, 0));
            if d > 105 {
                return refuse(format!("v_readfirstlane_b32 into s{d}"));
            }
            let v = c.src(s0, i.lit)?;
            if s0 < 256 {
                put_s(c, d, &v)?;
                return Ok(true);
            }
            let exec = if c.tree { "act_" } else { "true" };
            let (lo, hi) = ballot(c, exec)?;
            exchange_all(c, &v)?;
            put_s(c, d, &format!("lane_x[(gi & ~63u) | ({lo} != 0u ? firstbitlow({lo}) : ({hi} != 0u ? 32u + firstbitlow({hi}) : 0u))]"))?;
            Ok(true)
        }
        // DS_BPERMUTE_B32 (guide 10.4.4): Dst[lane] = src[index], index = (ADDR + offset0) bits
        // 6:2, within each 32-lane half of the wave; a disabled source lane reads 0 and only
        // enabled lanes are written.
        (Enc::Ds, "ds_bpermute_b32") => {
            if c.group % 32 != 0 {
                return refuse("ds_bpermute_b32 in a group that is not whole 32-lane halves");
            }
            if act == Act::Off {
                return refuse(format!("{name} on an inactive thread"));
            }
            let (off0, addr, data0, vdst) = (i.f(7, 0), i.f(39, 32), i.f(47, 40), i.f(63, 56));
            let (a, v) = (c.src(256 + addr, None)?, c.src(256 + data0, None)?);
            let src = if act == Act::Run { format!("(act_ ? {v} : 0u)") } else { v };
            exchange_all(c, &src)?;
            put_v(c, act, vdst, &format!("lane_x[(gi & ~31u) | ((({a} + {off0}u) >> 2) & 31u)]"));
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Every thread of the group writes `val` to lane_x at its flat index; lane_x then holds the
/// group's values until the next exchange.
fn exchange_all(c: &mut Ctx, val: &str) -> Result<(), String> {
    // Inside lane ifs every thread may write (only the reader's choice of lane matters).
    let reopen = match split(c, true)? {
        Some((_, r)) => r,
        None => {
            converged(c, "a lane exchange")?;
            String::new()
        }
    };
    c.exchange = true;
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync(); lane_x[gi] = {val}; GroupMemoryBarrierWithGroupSync();").unwrap();
    c.body.push_str(&reopen);
    Ok(())
}

/// Lane counts of a mask operand (guide 12.3 SOP1): S_BCNT1_I32_B32/B64 (ones, SCC = result !=
/// 0), S_FF1_I32_B32/B64 (first one from the LSB, -1 if none), S_FLBIT_I32_B32/B64 (first one
/// from the MSB, counted from the MSB, -1 if none). A 32-bit form reads a wave32 mask or one word
/// of a wave64 mask. Ok(false): S0 is not a lane mask.
pub(super) fn mask_count(c: &mut Ctx, i: &Inst) -> Result<bool, String> {
    let Some(name) = i.name() else { return Ok(false) };
    // S_LSHL_B64 / S_LSHL_B32 (guide 12.1 SOP2: D = S0 << S1[5:0] or [4:0]) of the constant 1,
    // in the wave's width, in tree mode: the mask of the one lane S1 names (programs build it
    // from s_ff1 of exec to take one lane at a time). This thread's bit: its lane equals S1.
    if c.tree && i.enc == Enc::Sop2 && (name == "s_lshl_b64" && c.wave == 64 || name == "s_lshl_b32" && c.wave == 32) && (i.w[0] & 0xff) == 129 {
        let (d, s1) = (i.w[0] >> 16 & 0x7f, i.w[0] >> 8 & 0xff);
        let x = c.src(s1, i.lit)?;
        set_mask(c, d)?;
        writeln!(c.body, "    m{d} = (gi & {0}u) == ({x} & {0}u); scc = 1u;", c.wave - 1).unwrap();
        // SCC = result != 0, which a single set bit always is.
        c.scc = true;
        c.scc_junk = false;
        return Ok(true);
    }
    if i.enc != Enc::Sop1 || !matches!(name, "s_bcnt1_i32_b64" | "s_bcnt1_i32_b32" | "s_ff1_i32_b64" | "s_ff1_i32_b32" | "s_flbit_i32_b64" | "s_flbit_i32_b32") {
        return Ok(false);
    }
    let (d, s0) = (i.w[0] >> 16 & 0x7f, i.w[0] & 0xff);
    let Some((bit, hi)) = mask_of(c, s0) else { return Ok(false) };
    c.h.what = name;
    if d > 105 {
        return refuse(format!("{name} into s{d}"));
    }
    let wide = name.ends_with("b64");
    if wide && (c.wave != 64 || hi) {
        return refuse(format!("{name} of a wave32 mask or of a mask's high word"));
    }
    let (lo, h) = ballot(c, &bit)?;
    let (lo, h) = if wide { (lo, h) } else if hi { (h, "0u".to_string()) } else { (lo, "0u".to_string()) };
    let e = if name.starts_with("s_bcnt") {
        format!("(countbits({lo}) + countbits({h}))")
    } else if name.starts_with("s_ff1") {
        format!("({lo} != 0u ? firstbitlow({lo}) : ({h} != 0u ? 32u + firstbitlow({h}) : 0xffffffffu))")
    } else if wide {
        format!("({h} != 0u ? 31u - firstbithigh({h}) : ({lo} != 0u ? 63u - firstbithigh({lo}) : 0xffffffffu))")
    } else {
        format!("({lo} != 0u ? 31u - firstbithigh({lo}) : 0xffffffffu)")
    };
    put_s(c, d, &e)?;
    if name.starts_with("s_bcnt") {
        c.scc = true;
        c.scc_junk = false;
        writeln!(c.body, "    scc = s{d} != 0u ? 1u : 0u;").unwrap();
    }
    Ok(true)
}

/// LDS indexed and atomic operations (guide 10.4.3 Tables 54-55, 12.13): one address = ADDR +
/// {offset1, offset0}; two addresses = ADDR + offsetN * 4 (8 for 64-bit data), times 64 for the
/// ST64 forms. Byte addresses; data and results in consecutive VGPRs.
pub(super) fn ds(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if i.f(17, 17) != 0 {
        return refuse(format!("{name} on GDS"));
    }
    if name == "ds_nop" {
        return Ok(());
    }
    if c.group == 0 || c.h.lds_words == 0 {
        return refuse(format!("{name} with no LDS allocation"));
    }
    let (off0, off1, addr, data0, data1, vdst) = (i.f(7, 0), i.f(15, 8), i.f(39, 32), i.f(47, 40), i.f(55, 48), i.f(63, 56));
    c.h.lds_used = true;
    let a = c.src(256 + addr, None)?;
    let one = format!("({a} + {}u)", off1 << 8 | off0);
    let rd = |c: &mut Ctx, r: u32| c.src(256 + r, None);
    let (wide, st64) = (name.ends_with("b64"), name.contains("st64"));
    let two = |k: u32| format!("({a} + {}u)", k * if wide { 8 } else { 4 } * if st64 { 64 } else { 1 });
    let mut out: Vec<(u32, String)> = Vec::new();
    let mut st: Vec<String> = Vec::new();
    match name {
        "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
            let n = match name { "ds_read_b32" => 1, "ds_read_b64" => 2, "ds_read_b96" => 3, _ => 4 };
            for k in 0..n {
                out.push((vdst + k, format!("lds_ld({one} + {}u)", 4 * k)));
            }
        }
        "ds_read2_b32" | "ds_read2st64_b32" => {
            out.push((vdst, format!("lds_ld({})", two(off0))));
            out.push((vdst + 1, format!("lds_ld({})", two(off1))));
        }
        "ds_read2_b64" | "ds_read2st64_b64" => {
            for (k, o) in [off0, off1].into_iter().enumerate() {
                out.push((vdst + 2 * k as u32, format!("lds_ld({})", two(o))));
                out.push((vdst + 2 * k as u32 + 1, format!("lds_ld({} + 4u)", two(o))));
            }
        }
        // Zero or sign extended to a dword (Table 55); the D16 forms write one half of VDST and
        // keep the other (guide 9.7 says so for D16 memory loads; inferred to hold for DS).
        "ds_read_u8" | "ds_read_i8" | "ds_read_u16" | "ds_read_i16" | "ds_read_u16_d16" | "ds_read_u16_d16_hi" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" => {
            let bits = if name.contains("8") { 8 } else { 16 };
            let raw = format!("((lds_ld({one}) >> (({one} & 3u) * 8u)) & 0x{:x}u)", (1u32 << bits) - 1);
            let e = match name {
                "ds_read_i8" | "ds_read_i16" => format!("asuint(asint({raw} << {0}u) >> {0}u)", 32 - bits),
                n if n.ends_with("_d16") => format!("(({} & 0xffff0000u) | {raw})", rd(c, vdst)?),
                n if n.ends_with("_d16_hi") => format!("(({} & 0xffffu) | ({raw} << 16))", rd(c, vdst)?),
                _ => raw,
            };
            out.push((vdst, e));
        }
        "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" => {
            let n = match name { "ds_write_b32" => 1, "ds_write_b64" => 2, "ds_write_b96" => 3, _ => 4 };
            for k in 0..n {
                st.push(format!("lds_st({one} + {}u, {})", 4 * k, rd(c, data0 + k)?));
            }
        }
        "ds_write2_b32" | "ds_write2st64_b32" => {
            st.push(format!("lds_st({}, {})", two(off0), rd(c, data0)?));
            st.push(format!("lds_st({}, {})", two(off1), rd(c, data1)?));
        }
        "ds_write2_b64" | "ds_write2st64_b64" => {
            for (o, r) in [(off0, data0), (off1, data1)] {
                st.push(format!("lds_st({}, {})", two(o), rd(c, r)?));
                st.push(format!("lds_st({} + 4u, {})", two(o), rd(c, r + 1)?));
            }
        }
        "ds_write_b8" | "ds_write_b16" => st.push(format!("lds_stn({one}, {}, 0x{}u)", rd(c, data0)?, if name.ends_with('8') { "ff" } else { "ffff" })),
        "ds_write_b8_d16_hi" | "ds_write_b16_d16_hi" => st.push(format!("lds_stn({one}, {} >> 16, 0x{}u)", rd(c, data0)?, if name.contains("b8") { "ff" } else { "ffff" })),
        _ => return atomic(c, name, &one, data0, data1, vdst),
    }
    // Every value is read before any register is written (VDST may overlap ADDR).
    if !out.is_empty() {
        writeln!(c.body, "    {{").unwrap();
        for (k, (_, e)) in out.iter().enumerate() {
            writeln!(c.body, "      uint r{k}_ = {e};").unwrap();
        }
        for (k, (r, _)) in out.iter().enumerate() {
            let d = c.vdst(*r);
            writeln!(c.body, "      {d} = r{k}_;").unwrap();
        }
        writeln!(c.body, "    }}").unwrap();
    }
    for s in st {
        writeln!(c.body, "    {s};").unwrap();
    }
    Ok(())
}

/// 32-bit LDS atomics (guide 12.13): the old value goes to VDST in the RTN forms.
fn atomic(c: &mut Ctx, name: &str, at: &str, data0: u32, data1: u32, vdst: u32) -> Result<(), String> {
    let base = name.trim_start_matches("ds_").replace("_rtn", "");
    let v = c.src(256 + data0, None)?;
    let n = c.h.lds_words;
    let op = match base.as_str() {
        "add_u32" => format!("InterlockedAdd(lds_[i_], {v}, o_)"),
        "sub_u32" => format!("InterlockedAdd(lds_[i_], 0u - {v}, o_)"),
        "min_u32" => format!("InterlockedMin(lds_[i_], {v}, o_)"),
        "max_u32" => format!("InterlockedMax(lds_[i_], {v}, o_)"),
        "and_b32" => format!("InterlockedAnd(lds_[i_], {v}, o_)"),
        "or_b32" => format!("InterlockedOr(lds_[i_], {v}, o_)"),
        "xor_b32" => format!("InterlockedXor(lds_[i_], {v}, o_)"),
        "wrxchg_b32" => format!("InterlockedExchange(lds_[i_], {v}, o_)"),
        // DS_CMPST: MEM = (MEM == DATA0) ? DATA1 : MEM (the compare value first).
        "cmpst_b32" => format!("InterlockedCompareExchange(lds_[i_], {v}, {}, o_)", c.src(256 + data1, None)?),
        // The signed forms on the unsigned array: a compare-exchange loop.
        "min_i32" | "max_i32" => {
            let cmp = if base == "min_i32" { "<" } else { ">" };
            format!("o_ = lds_[i_]; [allow_uav_condition] for (;;) {{ uint n_ = asint({v}) {cmp} asint(o_) ? {v} : o_; uint p_; InterlockedCompareExchange(lds_[i_], o_, n_, p_); if (p_ == o_) break; o_ = p_; }}")
        }
        _ => return refuse(format!("{name} (not lifted yet)")),
    };
    writeln!(c.body, "    {{ uint i_ = ({at}) >> 2; uint o_ = 0u; if (i_ < {n}u) {{ {op}; }}").unwrap();
    if name.contains("_rtn") {
        let d = c.vdst(vdst);
        writeln!(c.body, "      {d} = o_;").unwrap();
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// MUBUF stores and atomics through a raw view (guide 8.1, 12.14; MUBUF fields Table 98:
/// OFFSET 11:0, OFFEN 12, IDXEN 13, GLC 14 = return the pre-op value for atomics, LDS 16,
/// VADDR 39:32, VDATA 47:40, SRSRC 52:48, TFE 55, SOFFSET 63:56). Byte address = offset +
/// soffset + VGPR offset; the view is lane C's raw UAV (stores past it are dropped by D3D, as the
/// console's range check drops them; inferred to agree byte for byte only at whole dwords).
pub(super) fn buffer_write(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (off12, offen, idxen, glc, lds) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(14, 14) == 1, i.f(16, 16) == 1);
    let (vaddr, vdata, srsrc, tfe, soff) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(55, 55) == 1, i.f(63, 56));
    if lds || tfe || idxen {
        return refuse(format!("{name} with lds, tfe or idxen"));
    }
    let (buf, rem) = raw_view(c, srsrc, name)?;
    if !(buf.starts_with("uv") || buf.starts_with("ru")) {
        return refuse(format!("{name} through a read-only view"));
    }
    let mut addr = format!("{off12}u");
    if soff != 0x7d {
        addr = format!("{addr} + {}", c.src(soff, None)?);
    }
    if offen {
        addr = format!("{addr} + {}", c.src(256 + vaddr, None)?);
    }
    let a = format!("({addr}{rem})");
    let v = |c: &mut Ctx, k: u32| c.src(256 + vdata + k, None);
    if let Some(op) = name.strip_prefix("buffer_atomic_") {
        let call = match op {
            "swap" => format!("InterlockedExchange({a}, {}, o_)", v(c, 0)?),
            // CMPSWAP: src = DATA[0], cmp = DATA[1]; MEM = (MEM == cmp) ? src : MEM.
            "cmpswap" => format!("InterlockedCompareExchange({a}, {}, {}, o_)", v(c, 1)?, v(c, 0)?),
            "add" => format!("InterlockedAdd({a}, {}, o_)", v(c, 0)?),
            "sub" => format!("InterlockedAdd({a}, 0u - {}, o_)", v(c, 0)?),
            "umin" => format!("InterlockedMin({a}, {}, o_)", v(c, 0)?),
            "umax" => format!("InterlockedMax({a}, {}, o_)", v(c, 0)?),
            // The int overloads compare signed.
            "smin" => format!("InterlockedMin({a}, asint({}), io_); o_ = asuint(io_)", v(c, 0)?),
            "smax" => format!("InterlockedMax({a}, asint({}), io_); o_ = asuint(io_)", v(c, 0)?),
            "and" => format!("InterlockedAnd({a}, {}, o_)", v(c, 0)?),
            "or" => format!("InterlockedOr({a}, {}, o_)", v(c, 0)?),
            "xor" => format!("InterlockedXor({a}, {}, o_)", v(c, 0)?),
            _ => return refuse(format!("{name} (not lifted yet)")),
        };
        writeln!(c.body, "    {{ uint o_ = 0u; int io_ = 0; {buf}.{call};").unwrap();
        if glc {
            let d = c.vdst(vdata);
            writeln!(c.body, "      {d} = o_;").unwrap();
        }
        writeln!(c.body, "    }}").unwrap();
        return Ok(());
    }
    let n = match name {
        "buffer_store_dword" => 1,
        "buffer_store_dwordx2" => 2,
        "buffer_store_dwordx3" => 3,
        "buffer_store_dwordx4" => 4,
        // Sub-dword stores: S0[7:0] or [15:0] (D16_HI: [23:16] or [31:16]) into their bytes, the
        // dword's other bytes kept (atomically, as other threads may write them).
        "buffer_store_byte" | "buffer_store_short" | "buffer_store_byte_d16_hi" | "buffer_store_short_d16_hi" => {
            let m = if name.contains("byte") { "0xffu" } else { "0xffffu" };
            let x = v(c, 0)?;
            let x = if name.ends_with("d16_hi") { format!("({x} >> 16)") } else { x };
            writeln!(c.body, "    {{ uint a_ = {a}; uint sh_ = (a_ & 3u) * 8u; {buf}.InterlockedAnd(a_ & ~3u, ~({m} << sh_)); {buf}.InterlockedOr(a_ & ~3u, ({x} & {m}) << sh_); }}").unwrap();
            return Ok(());
        }
        _ => return refuse(format!("memory: {name} (not lifted yet)")),
    };
    let vals: Vec<String> = (0..n).map(|k| v(c, k)).collect::<Result<_, _>>()?;
    let (st, ty) = if n == 1 { ("Store".to_string(), String::new()) } else { (format!("Store{n}"), format!("uint{n}")) };
    writeln!(c.body, "    {buf}.{st}({a}, {ty}({}));", vals.join(", ")).unwrap();
    Ok(())
}

/// BUFFER_STORE_FORMAT_X..XYZW and their D16 forms (guide 8.1, 12.14: the format comes from the
/// resource; D16 data is two 16-bit elements per VGPR, low half first) through a typed buffer
/// view from a user table: lane C's facts give the element bytes, count and DXGI format, and the
/// element is converted as D3D converts to that format (inferred to be the console's: UNORM and
/// SNORM clamped and rounded to nearest even, integers clamped to the format's range, FLOAT16
/// rounded to nearest even). Channels the instruction does not supply are written 0 (inferred).
/// An index at or past the element count writes nothing (Table 35); an unknown format writes
/// nothing.
pub(super) fn buffer_store_format(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let d16 = name.contains("_d16_");
    let n = name.rsplit('_').next().unwrap().len() as u32;
    let (off12, offen, idxen, lds) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(16, 16) == 1);
    let (vaddr, vdata, srsrc, tfe, soff) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(55, 55) == 1, i.f(63, 56));
    if lds || tfe {
        return refuse(format!("{name} with lds or tfe"));
    }
    let Some(Sym::Desc(b, 0)) = c.sym.get(&srsrc).copied() else {
        return refuse(format!("{name} through s{srsrc} ({:?}), not a table view", c.sym.get(&srsrc)));
    };
    if c.bindings[b].kind != 0x303 {
        return refuse(format!("{name} through a kind {:#x} view", c.bindings[b].kind));
    }
    let (buf, rem) = table_view(c, b, name)?;
    let slot = table_slot(c, b, Range::Uav)?;
    c.facts = true;
    c.h.st_fmt = true;
    let idx = if idxen { c.src(256 + vaddr, None)? } else { "0u".to_string() };
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + idxen as u32, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    let mut v = Vec::new();
    for k in 0..4 {
        v.push(if k >= n {
            "0u".to_string()
        } else if d16 {
            format!("(({} >> {}u) & 0xffffu)", c.src(256 + vdata + k / 2, None)?, 16 * (k % 2))
        } else {
            c.src(256 + vdata + k, None)?
        });
    }
    writeln!(c.body, "    {{ uint s_ = {slot}; uint4 f0_ = lane_c_facts.Load4(s_ * 32u); uint4 f1_ = lane_c_facts.Load4(s_ * 32u + 16u); if ((f0_.x & 0xffu) == 1u && {idx} < f0_.z) amd_fmt_st({buf}, {idx} * f0_.y + {off}{rem}, f1_.x, uint4({}), {d16}); }}", v.join(", ")).unwrap();
    Ok(())
}

/// BUFFER_LOAD_FORMAT_* through a buffer descriptor loaded from the view heap (bindless:
/// hd{h} is lane C's host slot for the game's slot). As lane D's table form (guide 8.1 linear
/// addressing, Table 35: an index at or past the element count reads 0), with the view's facts
/// and remainder taken by host slot, an SRV (facts tag 1) or UAV (0x101) view; a slot holding
/// neither reads 0.
pub(super) fn heap_format_load(c: &mut Ctx, i: &Inst, h: u32) -> Result<(), String> {
    let name = i.name().unwrap();
    let n = name.rsplit('_').next().unwrap().len() as u32;
    let (off12, offen, idxen) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1);
    let (vaddr, vdata, soff) = (i.f(39, 32), i.f(47, 40), i.f(63, 56));
    if name.contains("_d16_") {
        return refuse(format!("{name} through a heap view (d16 not lifted yet)"));
    }
    c.facts = true;
    c.h.rw_fmt = true;
    let mark = "// lane H: views by host slot".to_string();
    if !c.decls.contains(&mark) {
        c.decls.push(mark);
    }
    let idx = if idxen { c.src(256 + vaddr, None)? } else { "0u".to_string() };
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + idxen as u32, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    writeln!(c.body, "    {{ uint s_ = hd{h}; uint4 r_ = 0u; if (s_ != 0xffffffffu) {{ uint4 f0_ = lane_c_facts.Load4(s_ * 32u); uint4 f1_ = lane_c_facts.Load4(s_ * 32u + 16u); uint a_ = {idx} * f0_.y + {off} + lane_c_rem.Load(s_ * 4u); if ({idx} < f0_.z) {{ if (f0_.x == 1u) {{ ByteAddressBuffer b_ = ResourceDescriptorHeap[s_]; r_ = amd_fmt(b_, a_, f1_.x, f1_.y); }} else if (f0_.x == 0x101u) {{ RWByteAddressBuffer b_ = ResourceDescriptorHeap[s_]; r_ = amd_fmt(b_, a_, f1_.x, f1_.y); }} }} }}").unwrap();
    for j in 0..n {
        let d = c.vdst(vdata + j);
        writeln!(c.body, "      {d} = r_.{};", ["x", "y", "z", "w"][j as usize]).unwrap();
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// lift's desc_part names the raw-view rewrite steps of view-heap descriptor h as binding
/// HEAP_PART + h (never a layout binding).
pub(super) const HEAP_PART: usize = 1 << 30;

/// A raw buffer view from the view heap at lane C's host slot hd{h} (lane C makes every buffer
/// and constant-buffer view raw, with its remainder per host slot): (HLSL buffer, text added to
/// each byte address). Read-only (an SRV; a store through it is refused by buffer_write).
/// ponytail: a game slot never written (u32::MAX) reads host slot 0 instead of zeros; the
/// console reads whatever that slot held, which is undefined too.
pub(super) fn heap_raw(c: &mut Ctx, h: u32) -> (String, String) {
    let mark = "// lane H: views by host slot".to_string();
    if !c.decls.contains(&mark) {
        c.decls.push(mark);
    }
    let b = format!("hb{h}");
    if !c.body.contains(&format!("ByteAddressBuffer {b} =")) {
        writeln!(c.body, "    ByteAddressBuffer {b} = ResourceDescriptorHeap[hd{h} == 0xffffffffu ? 0u : hd{h}]; uint {b}_rem = hd{h} == 0xffffffffu ? 0u : lane_c_rem.Load(hd{h} * 4u);").unwrap();
    }
    (b.clone(), format!(" + {b}_rem"))
}

/// An inline integer constant (guide 6.2: 1..64, -1..-16, sign extended to 64 bits) as a lane
/// mask: this thread's bit of it.
/// A scalar register's value read as a lane mask (guide 3.1 state table: EXEC and VCC hold one bit per thread; a
/// 64-lane mask is the register pair, the low register first): each thread takes its own bit,
/// lane = gi mod the console wave size (as for exchanges). Exact whatever the value; no wave
/// operation is needed.
pub(super) fn data_mask(c: &mut Ctx, r: u32) -> Result<String, String> {
    // Not data either (a mask lost at a join, or never written): the mask operation is refused.
    if !c.written_s.contains(&r) {
        return refuse(format!("a lane-mask operation on operand {r}"));
    }
    let lo = c.src(r, None)?;
    if !(c.w64 || c.wave == 64) {
        return Ok(format!("((({lo} >> (gi & 31u)) & 1u) != 0u)"));
    }
    let hi = c.src(r + 1, None)?;
    Ok(format!("((((((gi & 63u) < 32u) ? {lo} : {hi}) >> (gi & 31u)) & 1u) != 0u)"))
}

pub(super) fn const_mask(c: &Ctx, code: u32) -> Option<String> {
    let v: i64 = match code {
        128..=192 => (code - 128) as i64,
        193..=208 => -((code - 192) as i64),
        _ => return None,
    };
    let (lo, hi) = (v as u32, (v >> 32) as u32);
    let hi = if c.w64 { hi } else { 0 };
    Some(format!("((((gi & {}u) < 32u ? 0x{lo:x}u : 0x{hi:x}u) >> (gi & 31u)) & 1u) != 0u", if c.w64 { 63 } else { 31 }))
}

/// The store-side conversion: a DXGI format's bytes from four 32-bit channels (float bits for
/// float and normalized formats, integers for integer ones; d16: 16-bit halves and integers).
const FMT_STORE: &str = r#"uint amd_unq(uint x, uint n, bool d16) { float f = d16 ? f16tof32(x) : asfloat(x); f = isnan(f) ? 0.0f : saturate(f); return (uint)round(f * (float)((1u << n) - 1u)); }
uint amd_snq(uint x, uint n, bool d16) { float f = d16 ? f16tof32(x) : asfloat(x); f = isnan(f) ? 0.0f : clamp(f, -1.0f, 1.0f); return asuint((int)round(f * (float)((1u << (n - 1u)) - 1u))) & ((1u << n) - 1u); }
uint amd_uiq(uint x, uint n) { return n >= 32u ? x : min(x, (1u << n) - 1u); }
uint amd_siq(uint x, uint n, bool d16) { int v = d16 ? (asint(x << 16) >> 16) : asint(x); int hi = (1 << (n - 1u)) - 1; return asuint(clamp(v, -hi - 1, hi)) & ((1u << n) - 1u); }
uint amd_h(uint x, bool d16) { return d16 ? (x & 0xffffu) : f16rne(x); }
void amd_put(RWByteAddressBuffer b, uint a, uint v, uint bytes) {
    if (bytes >= 4u) { b.Store(a & ~3u, v); return; }
    uint sh = (a & 3u) * 8u, m = (bytes == 1u ? 0xffu : 0xffffu) << sh;
    b.InterlockedAnd(a & ~3u, ~m); b.InterlockedOr(a & ~3u, (v << sh) & m);
}
void amd_fmt_st(RWByteAddressBuffer b, uint a, uint f, uint4 v, bool d16) {
    if ((f >= 2u && f <= 4u) || (f >= 6u && f <= 8u) || (f >= 16u && f <= 18u) || (f >= 41u && f <= 43u)) {
        uint n = f <= 4u ? 4u : f <= 8u ? 3u : f <= 18u ? 2u : 1u;
        bool fl = f == 2u || f == 6u || f == 16u || f == 41u, si = f == 4u || f == 8u || f == 18u || f == 43u;
        [unroll] for (uint i = 0u; i < 4u; i++) if (i < n) b.Store(a + 4u * i, !d16 ? v[i] : fl ? asuint(f16tof32(v[i])) : si ? asuint(asint(v[i] << 16) >> 16) : v[i]);
        return;
    }
    uint4 q;
    if (f >= 10u && f <= 14u) {
        if (f == 10u) q = uint4(amd_h(v.x, d16), amd_h(v.y, d16), amd_h(v.z, d16), amd_h(v.w, d16));
        else if (f == 11u) q = uint4(amd_unq(v.x, 16u, d16), amd_unq(v.y, 16u, d16), amd_unq(v.z, 16u, d16), amd_unq(v.w, 16u, d16));
        else if (f == 12u) q = uint4(amd_uiq(v.x, 16u), amd_uiq(v.y, 16u), amd_uiq(v.z, 16u), amd_uiq(v.w, 16u));
        else if (f == 13u) q = uint4(amd_snq(v.x, 16u, d16), amd_snq(v.y, 16u, d16), amd_snq(v.z, 16u, d16), amd_snq(v.w, 16u, d16));
        else q = uint4(amd_siq(v.x, 16u, d16), amd_siq(v.y, 16u, d16), amd_siq(v.z, 16u, d16), amd_siq(v.w, 16u, d16));
        b.Store(a & ~3u, q.x | (q.y << 16)); b.Store((a & ~3u) + 4u, q.z | (q.w << 16)); return;
    }
    if (f >= 34u && f <= 38u) {
        if (f == 34u) q.xy = uint2(amd_h(v.x, d16), amd_h(v.y, d16)); else if (f == 35u) q.xy = uint2(amd_unq(v.x, 16u, d16), amd_unq(v.y, 16u, d16));
        else if (f == 36u) q.xy = uint2(amd_uiq(v.x, 16u), amd_uiq(v.y, 16u)); else if (f == 37u) q.xy = uint2(amd_snq(v.x, 16u, d16), amd_snq(v.y, 16u, d16));
        else q.xy = uint2(amd_siq(v.x, 16u, d16), amd_siq(v.y, 16u, d16));
        amd_put(b, a, q.x | (q.y << 16), 4u); return;
    }
    if (f >= 54u && f <= 59u && f != 55u) {
        uint h = f == 54u ? amd_h(v.x, d16) : f == 56u ? amd_unq(v.x, 16u, d16) : f == 57u ? amd_uiq(v.x, 16u) : f == 58u ? amd_snq(v.x, 16u, d16) : amd_siq(v.x, 16u, d16);
        amd_put(b, a, h, 2u); return;
    }
    if ((f >= 28u && f <= 32u && f != 29u) || f == 87u) {
        uint4 x = f == 87u ? v.zyxw : v;
        if (f == 28u || f == 87u) q = uint4(amd_unq(x.x, 8u, d16), amd_unq(x.y, 8u, d16), amd_unq(x.z, 8u, d16), amd_unq(x.w, 8u, d16));
        else if (f == 30u) q = uint4(amd_uiq(x.x, 8u), amd_uiq(x.y, 8u), amd_uiq(x.z, 8u), amd_uiq(x.w, 8u));
        else if (f == 31u) q = uint4(amd_snq(x.x, 8u, d16), amd_snq(x.y, 8u, d16), amd_snq(x.z, 8u, d16), amd_snq(x.w, 8u, d16));
        else q = uint4(amd_siq(x.x, 8u, d16), amd_siq(x.y, 8u, d16), amd_siq(x.z, 8u, d16), amd_siq(x.w, 8u, d16));
        amd_put(b, a, q.x | (q.y << 8) | (q.z << 16) | (q.w << 24), 4u); return;
    }
    if (f >= 49u && f <= 52u) {
        if (f == 49u) q.xy = uint2(amd_unq(v.x, 8u, d16), amd_unq(v.y, 8u, d16)); else if (f == 50u) q.xy = uint2(amd_uiq(v.x, 8u), amd_uiq(v.y, 8u));
        else if (f == 51u) q.xy = uint2(amd_snq(v.x, 8u, d16), amd_snq(v.y, 8u, d16)); else q.xy = uint2(amd_siq(v.x, 8u, d16), amd_siq(v.y, 8u, d16));
        amd_put(b, a, q.x | (q.y << 8), 2u); return;
    }
    if (f >= 61u && f <= 64u) {
        uint x = f == 61u ? amd_unq(v.x, 8u, d16) : f == 62u ? amd_uiq(v.x, 8u) : f == 63u ? amd_snq(v.x, 8u, d16) : amd_siq(v.x, 8u, d16);
        amd_put(b, a, x, 1u); return;
    }
    if (f == 24u) { amd_put(b, a, amd_unq(v.x, 10u, d16) | (amd_unq(v.y, 10u, d16) << 10) | (amd_unq(v.z, 10u, d16) << 20) | (amd_unq(v.w, 2u, d16) << 30), 4u); return; }
    if (f == 25u) { amd_put(b, a, amd_uiq(v.x, 10u) | (amd_uiq(v.y, 10u) << 10) | (amd_uiq(v.z, 10u) << 20) | (amd_uiq(v.w, 2u) << 30), 4u); return; }
}
"#;

/// The host heap slot of a table view (lane C: view i of table k is ResourceDescriptorHeap[
/// starts[k] + i]), with lane D's checks of heap_view.
fn table_slot(c: &mut Ctx, b: usize, want: Range) -> Result<String, String> {
    let bind = c.bindings[b].clone();
    let (t, _, at) = range_of(c, &bind, want)?;
    let k = c.cb_tables.iter().position(|&x| x == t).ok_or("a view in a sampler table")?;
    if bind.dword % 8 != 0 || at as u32 != bind.dword / 8 {
        return refuse(format!("table {k}: range position {at} but layout dword {}", bind.dword));
    }
    // lane_c_start is declared with the first table view or resource declaration.
    let mark = "// lane H: views by host slot".to_string();
    if !c.decls.contains(&mark) {
        c.decls.push(mark);
    }
    Ok(format!("(lane_c_start({k}) + {at}u)"))
}

/// Dword k (1 to 7) of an image descriptor read as a number: the T# words a program takes its
/// view's size from, rebuilt from lane C's view facts (a texture: 2 width, 3 height, 4 depth or
/// array size, 5 mip levels in the view, 6 most detailed mip). Field places match how the console
/// shader compiler reads them for GetDimensions (dword1[31:30] and dword2[13:0] width - 1, dword2[29:14]
/// height - 1, dword3[15:12] base level, dword4[15:0] depth - 1); dword3[19:16] last level is the
/// guide's image descriptor (inferred). Every other field reads 0: format, swizzle, tiling and
/// type are the host view's business.
pub(super) fn tsharp_word(c: &mut Ctx, x: Sym) -> Option<Result<String, String>> {
    let (s, k) = match x {
        Sym::HeapDesc(h, k @ 1..=7, false) => (format!("hd{h}"), k),
        Sym::Desc(b, k @ 1..=7) if matches!(c.bindings[b].kind, 0x300 | 0x303) => {
            let want = if c.bindings[b].kind == 0x300 { Range::Srv } else { Range::Uav };
            match table_slot(c, b, want) {
                Ok(s) => (s, k),
                Err(e) => return Some(Err(e)),
            }
        }
        _ => return None,
    };
    c.facts = true;
    let mark = "// lane H: views by host slot".to_string();
    if !c.decls.contains(&mark) {
        c.decls.push(mark);
    }
    let def = "#define tsharp_f(s, w) ((s) == 0xffffffffu ? 1u : lane_c_facts.Load((s) * 32u + (w) * 4u))".to_string();
    if !c.decls.contains(&def) {
        c.decls.push(def);
    }
    let f = |w: u32| format!("tsharp_f({s}, {w}u)");
    Some(Ok(match k {
        1 => format!("((({} - 1u) & 3u) << 30)", f(2)),
        2 => format!("(((({} - 1u) >> 2) & 0x3fffu) | ((({} - 1u) & 0xffffu) << 14))", f(2), f(3)),
        3 => format!("((({} & 0xfu) << 12) | ((({} + {} - 1u) & 0xfu) << 16))", f(6), f(6), f(5)),
        4 => format!("(({} - 1u) & 0xffffu)", f(4)),
        _ => "0u".to_string(),
    }))
}

/// The host slot of an image descriptor in s[r..r+7]: a table view of the given kind or a heap
/// view (u32::MAX when the game slot holds none).
fn image_slot(c: &mut Ctx, r: u32, uav: bool, name: &str) -> Result<String, String> {
    match c.sym.get(&r).copied() {
        Some(Sym::Desc(b, 0)) if c.bindings[b].kind == if uav { 0x303 } else { 0x300 } => table_slot(c, b, if uav { Range::Uav } else { Range::Srv }),
        Some(Sym::Desc(b, 0)) if uav && c.bindings[b].kind == 0x300 => refuse(format!("{name} to a read-only view")),
        Some(Sym::Desc(b, 0)) if !uav && c.bindings[b].kind == 0x303 => table_slot(c, b, Range::Uav),
        Some(Sym::HeapDesc(h, 0, false)) => Ok(format!("hd{h}")),
        x => refuse(format!("{name}: image descriptor s{r} is {x:?}")),
    }
}

/// A typed image access whose element type follows the view's format at run time: the console
/// image units convert per the descriptor's format (guide 8.2), so an integer format moves its
/// integers and every other format its float; HLSL needs the type, so the access branches on
/// the format class from lane C's view facts (word 1 of a texture's facts is its DXGI format).
/// `tex` is the HLSL type without element (Texture2D, RWTexture3D, ...).
fn typed_helper(c: &mut Ctx, tex: &str, store: bool) -> String {
    c.facts = true;
    let name = format!("h_{}_{tex}", if store { "st" } else { "ld" });
    if c.h.helpers.iter().any(|h| h.contains(&format!(" {name}("))) {
        return name;
    }
    let rw = tex.starts_with("RW");
    // Address: Load takes (coords, mip 0) as int; a RW view indexes by uint coords.
    let n = match tex.trim_start_matches("RW") {
        "Texture1D" => 1,
        "Texture2D" | "Texture1DArray" => 2,
        _ => 3,
    };
    let (at_ty, get) = if rw { (if n == 1 { "uint".to_string() } else { format!("uint{n}") }, "t[at]".to_string()) } else { (format!("int{}", n + 1), "t.Load(at)".to_string()) };
    let body = |elem: &str, conv_in: &str, conv_out: &str| {
        if store { format!("{tex}<{elem}> t = ResourceDescriptorHeap[s]; t[at] = {conv_in};") } else { format!("{tex}<{elem}> t = ResourceDescriptorHeap[s]; r = {conv_out}({get});") }
    };
    let f = if store {
        format!(
            // d16: each value is a 16-bit element, an integer for integer formats and a half
            // for the others (guide 8.2, D16 instructions).
            "void {name}(uint s, {at_ty} at, uint4 v, bool d16) {{ if (s == 0xffffffffu) return; uint k = fmt_class(lane_c_facts.Load(s * 32u + 4u)); if (k == 1u) {{ {} }} else if (k == 2u) {{ {} }} else {{ {} }} }}",
            body("uint4", "v", ""),
            body("int4", "d16 ? (asint(v << 16) >> 16) : asint(v)", ""),
            body("float4", "d16 ? f16tof32(v) : asfloat(v)", "")
        )
    } else {
        format!(
            "uint4 {name}(uint s, {at_ty} at) {{ uint4 r = 0u; if (s == 0xffffffffu) return r; uint k = fmt_class(lane_c_facts.Load(s * 32u + 4u)); if (k == 1u) {{ {} }} else if (k == 2u) {{ {} }} else {{ {} }} return r; }}",
            body("uint4", "", ""),
            body("int4", "", "asuint"),
            body("float4", "", "asuint")
        )
    };
    c.h.helpers.push(f);
    name
}

/// DXGI formats by class: 1 unsigned integer, 2 signed integer, 0 anything else (float, UNORM,
/// SNORM, sRGB, shared exponent). From the DXGI_FORMAT enumeration's documented values.
const FMT_CLASS: &str = "uint fmt_class(uint f) { switch (f) { case 3: case 7: case 12: case 17: case 22: case 25: case 30: case 36: case 42: case 47: case 50: case 57: case 62: return 1u; case 4: case 8: case 14: case 18: case 32: case 38: case 43: case 52: case 59: case 64: return 2u; default: return 0u; } }";

/// IMAGE_LOAD of a typed view (guide 12.16, 8.2): the element at the view's first mip, its
/// channels in DMASK order. `a` are the integer address components (x, y, z or slice by DIM)
/// as HLSL int expressions.
pub(super) fn image_load(c: &mut Ctx, i: &Inst, tex: &str, a: &[String], dmask: u32) -> Result<(), String> {
    let name = i.name().unwrap();
    let srsrc = i.f(52, 48) * 4;
    let uav = matches!(c.sym.get(&srsrc), Some(Sym::Desc(b, 0)) if c.bindings[*b].kind == 0x303);
    let s = image_slot(c, srsrc, false, name)?;
    let (t, at) = if uav {
        let u: Vec<String> = a.iter().map(|x| format!("uint({x})")).collect();
        (format!("RW{tex}"), if u.len() == 1 { u[0].clone() } else { format!("uint{}({})", u.len(), u.join(", ")) })
    } else {
        (tex.to_string(), format!("int{}({}, 0)", a.len() + 1, a.join(", ")))
    };
    let f = typed_helper(c, &t, false);
    writeln!(c.body, "    {{ uint4 r_ = {f}({s}, {at});").unwrap();
    let mut k = 0;
    for ch in 0..4 {
        if dmask >> ch & 1 == 1 {
            let d = c.vdst(i.f(47, 40) + k);
            writeln!(c.body, "      {d} = r_.{};", ["x", "y", "z", "w"][ch]).unwrap();
            k += 1;
        }
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// IMAGE_STORE to a typed view (guide 12.16, 8.2): DMASK picks the channels taken from
/// consecutive VGPRs; the others are 0.
/// `a`: the address components as uint expressions (lift.rs's mimg_addr).
pub(super) fn image_store(c: &mut Ctx, i: &Inst, tex: &str, a: &[String], dmask: u32, d16: bool) -> Result<(), String> {
    let name = i.name().unwrap();
    let s = image_slot(c, i.f(52, 48) * 4, true, name)?;
    let at = if a.len() == 1 { a[0].clone() } else { format!("uint{}({})", a.len(), a.join(", ")) };
    let mut comp = Vec::new();
    let mut k = 0;
    for ch in 0..4 {
        if dmask >> ch & 1 == 1 {
            // D16: two elements per VGPR, the low half first.
            // The low element reads only the low half (a register with only it written is fine).
            c.low_ok = d16 && k % 2 == 0;
            let r = c.src(256 + i.f(47, 40) + if d16 { k / 2 } else { k }, None);
            c.low_ok = false;
            let r = r?;
            comp.push(if d16 { format!("(({r} >> {}u) & 0xffffu)", 16 * (k % 2)) } else { r });
            k += 1;
        } else {
            comp.push("0u".to_string());
        }
    }
    let f = typed_helper(c, &format!("RW{tex}"), true);
    writeln!(c.body, "    {f}({s}, {at}, uint4({}), {d16});", comp.join(", ")).unwrap();
    Ok(())
}

/// VOP3P packed 16-bit math (guide 12.10; fields Table 86: VDST 7:0, NEG_HI 10:8, OPSEL 13:11
/// for the low halves of sources 0-2, CLMP 15, SRC0-2 at 40:32, 49:41, 58:50, NEG 63:61). The
/// high halves' selects: source 0 bit 59, source 1 bit 60, source 2 bit 14 (exe: X-599; Table
/// 86's description prints 14, 60, 59 while its field name OPSEL_HI2 at [14] agrees; none of the
/// 964 two-source packed ops sets bit 14, while 59 and 60 vary). Sources must be registers (inline constants are refused: how they
/// fill the two halves is not stated). f16 halves: add, mul and min/max are computed in f32 and
/// rounded to nearest even (exact: f32 holds a 16-bit product or sum exactly before the one
/// rounding); fma uses one rounding (amd_fma_f16). fp16 denormals are kept (float mode).
pub(super) fn vop3p(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (dst, neg_hi, opsel, clamp, neg) = (i.f(7, 0), i.f(10, 8), i.f(13, 11), i.f(15, 15) == 1, i.f(63, 61));
    let n = match name {
        "v_pk_fma_f16" | "v_pk_mad_u16" | "v_pk_mad_i16" => 3,
        _ => 2,
    };
    let hisel = [i.f(59, 59), i.f(60, 60), i.f(14, 14)];
    let mut s = Vec::new();
    for k in 0..n {
        let code = i.f(40 + 9 * k, 32 + 9 * k);
        if !(code <= 105 || code >= 256) {
            return refuse(format!("{name} with a constant operand"));
        }
        s.push(c.src(code, None)?);
    }
    let f16 = name.ends_with("_f16");
    if !f16 && (neg | neg_hi != 0 || clamp) {
        return refuse(format!("{name} with neg or clamp"));
    }
    // One half: k = 0 low, 1 high.
    let half = |k: u32| -> Result<String, String> {
        let h = |j: usize| {
            let sel = if k == 0 { opsel >> j & 1 } else { hisel[j] };
            format!("(({} >> {}u) & 0xffffu)", s[j], 16 * sel)
        };
        let fl = |j: usize| {
            let x = format!("f16tof32({})", h(j));
            if (if k == 0 { neg } else { neg_hi }) >> j & 1 == 1 { format!("(-{x})") } else { x }
        };
        let sx = |j: usize| format!("(asint({} << 16) >> 16)", h(j));
        // The f16 round mode (s_round_mode, lane D's c.f16_rtz): nearest even or toward zero.
        let rnd = if c.f16_rtz { "f16rtz" } else { "f16rne" };
        let fin = |e: String| if clamp { format!("{rnd}(asuint(saturate({e})))") } else { format!("{rnd}(asuint((precise float)({e})))") };
        Ok(match name {
            "v_pk_add_f16" => fin(format!("{} + {}", fl(0), fl(1))),
            "v_pk_mul_f16" => fin(format!("{} * {}", fl(0), fl(1))),
            "v_pk_min_f16" => fin(format!("min({}, {})", fl(0), fl(1))),
            "v_pk_max_f16" => fin(format!("max({}, {})", fl(0), fl(1))),
            // One rounding: the exact sum rounded to odd in f32, then to f16 (lane D's fma_rto).
            "v_pk_fma_f16" if clamp => format!("{rnd}(asuint(saturate(asfloat(fma_rto({}, {}, {})))))", fl(0), fl(1), fl(2)),
            "v_pk_fma_f16" => format!("{rnd}(fma_rto({}, {}, {}))", fl(0), fl(1), fl(2)),
            "v_pk_add_u16" | "v_pk_add_i16" => format!("({} + {})", h(0), h(1)),
            "v_pk_sub_u16" | "v_pk_sub_i16" => format!("({} - {})", h(0), h(1)),
            "v_pk_mul_lo_u16" => format!("({} * {})", h(0), h(1)),
            "v_pk_mad_u16" => format!("({} * {} + {})", h(0), h(1), h(2)),
            "v_pk_mad_i16" => format!("asuint({} * {} + {})", sx(0), sx(1), sx(2)),
            "v_pk_lshlrev_b16" => format!("({} << ({} & 15u))", h(1), h(0)),
            "v_pk_lshrrev_b16" => format!("({} >> ({} & 15u))", h(1), h(0)),
            "v_pk_ashrrev_i16" => format!("asuint({} >> ({} & 15u))", sx(1), h(0)),
            "v_pk_max_u16" => format!("max({}, {})", h(0), h(1)),
            "v_pk_min_u16" => format!("min({}, {})", h(0), h(1)),
            "v_pk_max_i16" => format!("asuint(max({}, {}))", sx(0), sx(1)),
            "v_pk_min_i16" => format!("asuint(min({}, {}))", sx(0), sx(1)),
            _ => return refuse(format!("{name} (packed math not lifted yet)")),
        })
    };
    let (lo, hi) = (half(0)?, half(1)?);
    let d = c.vdst(dst);
    c.half.remove(&dst);
    writeln!(c.body, "    {d} = (({lo}) & 0xffffu) | ((({hi}) & 0xffffu) << 16);").unwrap();
    Ok(())
}

/// The carry operations (guide 12.7 VOP2, 12.12 VOP3B): V_ADD_CO_CI_U32 D = S0 + S1 + carry-in,
/// carry-out = the sum >= 2^32; V_SUB_CO_CI_U32 D = S0 - S1 - cin, borrow = S1 + cin > S0;
/// V_SUBREV_CO_CI_U32 D = S1 - S0 - cin, borrow = S0 + cin > S1 (the guide's line repeats the
/// SUB form; the borrow of the subtraction it defines is used, inferred); V_ADD_CO_U32,
/// V_SUB_CO_U32, V_SUBREV_CO_U32 the same with no carry-in (VOP3B only). VOP2: carry in and out
/// in VCC. VOP3B (VDST 7:0, SDST 14:8, CLMP 15, SRC0-2, OMOD 60:59, NEG 63:61): carry out to the
/// SGPR (pair) SDST, carry in from S2. Each lane's carry is this thread's bit of the mask.
pub(super) fn carry(c: &mut Ctx, i: &Inst) -> Result<bool, String> {
    let name = i.name().unwrap();
    let (op, cin_form) = match name {
        "v_add_co_ci_u32" => ("add", true),
        "v_sub_co_ci_u32" => ("sub", true),
        "v_subrev_co_ci_u32" => ("subrev", true),
        "v_add_co_u32" => ("add", false),
        "v_sub_co_u32" => ("sub", false),
        "v_subrev_co_u32" => ("subrev", false),
        _ => return Ok(false),
    };
    if i.ext != Ext::None {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    let (dst, s0, s1, cin, cout) = match i.enc {
        Enc::Vop2 => (i.f(24, 17), i.f(8, 0), 256 + i.f(16, 9), Some(106), 106),
        Enc::Vop3 => {
            if i.f(15, 15) != 0 || i.f(63, 59) != 0 {
                return refuse(format!("{name} with clamp, omod or neg"));
            }
            (i.f(7, 0), i.f(40, 32), i.f(49, 41), cin_form.then(|| i.f(58, 50)), i.f(14, 8))
        }
        _ => return Ok(false),
    };
    let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
    let k = match cin {
        None => "0u".to_string(),
        Some(106) if c.vcc => "(vcc_l ? 1u : 0u)".to_string(),
        Some(128) => "0u".to_string(),
        Some(r) if r < 104 && c.masks.contains(&r) => format!("(m{r} ? 1u : 0u)"),
        Some(r) => return refuse(format!("{name} with carry-in s{r}, not a lane mask")),
    };
    let (val, out) = match op {
        "add" => (format!("(uint)t_"), "(t_ >> 32) != 0u".to_string()),
        "sub" => (format!("({a} - {b} - {k})"), format!("((uint64_t){b} + {k}) > (uint64_t){a}")),
        _ => (format!("({b} - {a} - {k})"), format!("((uint64_t){a} + {k}) > (uint64_t){b}")),
    };
    let flag = match cout {
        106 => {
            use_vcc(c);
            "vcc_l".to_string()
        }
        125 => String::new(),
        r if r < 104 => {
            set_mask(c, r)?;
            format!("m{r}")
        }
        r => return refuse(format!("{name} with carry-out to s{r}")),
    };
    let d = c.vdst(dst);
    // Both results from the old sources (D or the carry may be a source).
    writeln!(c.body, "    {{ uint64_t t_ = (uint64_t){a} + (uint64_t){b} + {k}; uint r_ = {val}; bool c_ = {out}; {d} = r_;{} }}", if flag.is_empty() { String::new() } else { format!(" {flag} = c_;") }).unwrap();
    Ok(true)
}

/// Vector ALU operations lift.rs's valu() has no arm for: their source count (default 2).
pub(super) fn nsrc(name: &str) -> usize {
    match name {
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" | "v_cvt_f32_f16" | "v_sin_f32" | "v_cos_f32" | "v_ffbh_u32" | "v_ffbl_b32" | "v_ffbh_i32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" | "v_rcp_iflag_f32" => 1,
        "v_med3_f32" | "v_med3_i32" | "v_med3_u32" | "v_min3_i32" | "v_min3_u32" | "v_max3_i32" | "v_max3_u32" | "v_add3_u32" | "v_mad_u32_u24" | "v_mad_i32_i24" | "v_xad_u32" | "v_add_lshl_u32" | "v_alignbit_b32" | "v_alignbyte_b32" | "v_xor3_b32" => 3,
        _ => 2,
    }
}

/// Of the operations below, those with float results: VOP3 abs/neg apply to their float
/// sources and omod/clamp to the result.
pub(super) const FLOAT_OPS: &[&str] = &["v_med3_f32", "v_sin_f32", "v_cos_f32", "v_cvt_f32_f16", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2", "v_cvt_f32_ubyte3", "v_ldexp_f32", "v_rcp_iflag_f32"];

/// The HLSL value of a vector ALU operation lift.rs's valu() has no arm for, from its sources
/// (`s` raw, `a(k)` as a float with VOP3 abs/neg; `res` applies omod/clamp to a float result).
/// Meanings: guide 12.7 (VOP2), 12.8 (VOP1), 12.12 (VOP3).
pub(super) fn valu_more(name: &str, s: &[String], a: &dyn Fn(usize) -> String, res: &dyn Fn(String) -> String) -> Option<String> {
    let sx24 = |x: &str| format!("(asint({x} << 8) >> 8)");
    // V_MED3_I32/U32: the larger of the two sources other than the largest (12.12).
    let med3 = |ty: &str, cast: &str| {
        let (x, y, z) = (format!("{cast}({})", s[0]), format!("{cast}({})", s[1]), format!("{cast}({})", s[2]));
        format!("asuint(({ty})med3_{}({x}, {y}, {z}))", if ty == "int" { "i" } else { "u" })
    };
    Some(match name {
        "v_min_u32" => format!("min({}, {})", s[0], s[1]),
        "v_max_u32" => format!("max({}, {})", s[0], s[1]),
        "v_min_i32" => format!("asuint(min(asint({}), asint({})))", s[0], s[1]),
        "v_max_i32" => format!("asuint(max(asint({}), asint({})))", s[0], s[1]),
        "v_min3_u32" => format!("min(min({}, {}), {})", s[0], s[1], s[2]),
        "v_max3_u32" => format!("max(max({}, {}), {})", s[0], s[1], s[2]),
        "v_min3_i32" => format!("asuint(min(min(asint({}), asint({})), asint({})))", s[0], s[1], s[2]),
        "v_max3_i32" => format!("asuint(max(max(asint({}), asint({})), asint({})))", s[0], s[1], s[2]),
        "v_med3_u32" => med3("uint", ""),
        "v_med3_i32" => med3("int", "asint"),
        // V_MED3_F32: any NaN source gives V_MIN3_F32 of the three; else the larger of the two
        // sources other than the largest, by V_MAX3_F32 equality in source order.
        "v_med3_f32" => res(format!("med3_f({}, {}, {})", a(0), a(1), a(2))),
        "v_add3_u32" => format!("({} + {} + {})", s[0], s[1], s[2]),
        "v_xad_u32" => format!("(({} ^ {}) + {})", s[0], s[1], s[2]),
        "v_xor3_b32" => format!("({} ^ {} ^ {})", s[0], s[1], s[2]),
        "v_add_lshl_u32" => format!("(({} + {}) << ({} & 31u))", s[0], s[1], s[2]),
        // V_ALIGNBIT_B32: ({S0, S1} >> S2[4:0]) low 32 bits; V_ALIGNBYTE_B32: >> 8 * S2[4:0] as
        // the guide prints it (a shift of 64 or more gives 0).
        "v_alignbit_b32" => format!("(uint)((((uint64_t){}) << 32 | (uint64_t){}) >> ({} & 31u))", s[0], s[1], s[2]),
        "v_alignbyte_b32" => format!("((({2} & 31u) * 8u) >= 64u ? 0u : (uint)((((uint64_t){0}) << 32 | (uint64_t){1}) >> (({2} & 31u) * 8u)))", s[0], s[1], s[2]),
        // 24-bit multiplies: the low 24 bits of each source, unsigned or sign extended; the low
        // 32 bits of the product (HI: bits 63:32 of the signed product), plus S2 for MAD.
        "v_mad_u32_u24" => format!("((({} & 0xffffffu) * ({} & 0xffffffu)) + {})", s[0], s[1], s[2]),
        "v_mad_i32_i24" => format!("asuint({} * {} + asint({}))", sx24(&s[0]), sx24(&s[1]), s[2]),
        "v_mul_i32_i24" => format!("asuint({} * {})", sx24(&s[0]), sx24(&s[1])),
        "v_mul_hi_i32_i24" => format!("(uint)(((int64_t){} * (int64_t){}) >> 32)", sx24(&s[0]), sx24(&s[1])),
        "v_mul_hi_i32" => format!("(uint)(((int64_t)asint({}) * (int64_t)asint({})) >> 32)", s[0], s[1]),
        "v_bcnt_u32_b32" => format!("(countbits({}) + {})", s[0], s[1]),
        "v_bfm_b32" => format!("(((1u << ({} & 31u)) - 1u) << ({} & 31u))", s[0], s[1]),
        "v_xnor_b32" => format!("~({} ^ {})", s[0], s[1]),
        // V_FFBH_U32: the first one counted from the MSB (-1 if none); V_FFBL_B32 from the LSB;
        // V_FFBH_I32: the first bit unlike the sign bit counted from the MSB (-1 for 0 and -1).
        "v_ffbh_u32" => format!("({0} == 0u ? 0xffffffffu : 31u - firstbithigh({0}))", s[0]),
        "v_ffbl_b32" => format!("firstbitlow({})", s[0]),
        "v_ffbh_i32" => format!("(({0} == 0u || {0} == 0xffffffffu) ? 0xffffffffu : 31u - firstbithigh(asint({0})))", s[0]),
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let k = name.as_bytes()[name.len() - 1] - b'0';
            res(format!("(float)(({} >> {}u) & 0xffu)", s[0], 8 * k))
        }
        // The half in S0[15:0], widened exactly (fp16 denormals are kept: float mode bits 7:6).
        "v_cvt_f32_f16" => res(format!("f16tof32({} & 0xffffu)", s[0])),
        // V_SIN/COS_F32: sin(S0 * 2 pi), approximate as the other transcendentals.
        "v_sin_f32" => res(format!("sin({} * 6.2831853f)", a(0))),
        "v_cos_f32" => res(format!("cos({} * 6.2831853f)", a(0))),
        "v_rcp_iflag_f32" => res(format!("(1.0f / {})", a(0))),
        "v_ldexp_f32" => res(format!("ldexp({}, (float)asint({}))", a(0), s[1])),
        // V_CVT_FLR_I32_F32: (int)floor(S0); V_CVT_RPI_I32_F32: (int)floor(S0 + 0.5); out of
        // range as V_CVT_I32_F32 (saturating, NaN 0; inferred to be the same conversion).
        "v_cvt_flr_i32_f32" => format!("amd_cvt_i32(floor({}))", a(0)),
        "v_cvt_rpi_i32_f32" => format!("amd_cvt_i32(floor({} + 0.5f))", a(0)),
        _ => return None,
    })
}

/// HLSL helpers valu_more's expressions use (at the top of every lifted program).
pub(super) const VALU_HELPERS: &str = "uint med3_u(uint x, uint y, uint z) { uint m = max(max(x, y), z); return m == x ? max(y, z) : m == y ? max(x, z) : max(x, y); }
int med3_i(int x, int y, int z) { int m = max(max(x, y), z); return m == x ? max(y, z) : m == y ? max(x, z) : max(x, y); }
float med3_f(float x, float y, float z) { if (isnan(x) || isnan(y) || isnan(z)) return min(min(x, y), z); float m = max(max(x, y), z); return m == x ? max(y, z) : m == y ? max(x, z) : max(x, y); }
";

#[cfg(test)]
mod tests {
    use super::*;

    /// A wave64 compute program of 64 threads: 28-byte dispatch blob with word 4 bit 20 clear
    /// (wave64), word 5 DX10 clamp only, word 6 = `rsrc2`.
    fn cs(words: &[u32], rsrc2: u32) -> Program {
        let mut blob = vec![0u8; 28];
        blob[20..24].copy_from_slice(&(1u32 << 21).to_le_bytes());
        blob[24..28].copy_from_slice(&rsrc2.to_le_bytes());
        Program { stage: COMPUTE, code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), layout: vec![], extra: vec![blob] }
    }

    /// buffer_atomic_smin/smax use the int overloads: DXIL's AtomicBinOp signed min/max (IMin 4,
    /// IMax 5), not the unsigned 6/7.
    #[test]
    fn signed_buffer_atomics_are_signed_in_dxil() {
        let h = "RWByteAddressBuffer b : register(u0);\n[numthreads(1, 1, 1)] void main(uint gi : SV_GroupIndex) { int io_ = 0; b.InterlockedMin(0, asint(gi), io_); b.InterlockedMax(4, asint(gi), io_); b.Store(8, asuint(io_)); }";
        let d = crate::dxc::Dxc::new().unwrap();
        let dis = d.disassemble(&d.compile(h, "cs_6_6", DXC_ARGS).unwrap()).unwrap();
        let ops: Vec<&str> = dis.lines().filter(|l| l.contains("@dx.op.atomicBinOp")).filter_map(|l| l.split(", i32 ").nth(1)).collect();
        assert!(ops.iter().any(|o| o.starts_with('4')) && ops.iter().any(|o| o.starts_with('5')), "{ops:?}");
    }

    /// A bindless typed load: s_load_dwordx4 s[8:11], s[4:5], 0 from the view heap (root
    /// signature flag 0x400, its pointer in s4) ; buffer_load_format_x v1, v0, s[8:11] idxen ;
    /// s_endpgm. Lifts and compiles, reading the facts and remainder by host slot.
    #[test]
    fn a_heap_typed_buffer_load_lifts_and_compiles() {
        let words = [(0b111101 << 26) | (2 << 18) | (8 << 6) | 2, 0x7d << 25, (0b111000 << 26) | (1 << 13), (0x7d << 24) | (2 << 16) | (1 << 8), 0xbf81_0000, isa::S_CODE_END];
        let rs = RootSig { flags: 0x400, params: vec![], samplers: vec![] };
        let e = Env { numthreads: Some([64, 1, 1]), rootsig: Some(rs), ..Default::default() };
        let l = lift_with("t", &cs(&words, 0), &e).unwrap();
        for want in ["lane_c_slot.Load(", "lane_c_facts.Load4(s_ * 32u)", "lane_c_rem.Load(s_ * 4u)", "amd_fmt(b_"] {
            assert!(l.hlsl.contains(want), "{want} missing:\n{}", l.hlsl);
        }
        // Keep the loaded value live so the whole path is compiled.
        let h = l.hlsl.replacen("[numthreads", "RWByteAddressBuffer o_ : register(u0, space7);\n[numthreads", 1);
        let at = h.rfind('}').unwrap();
        let h = format!("{}    o_.Store(gi * 4u, v1);\n{}", &h[..at], &h[at..]);
        crate::dxc::Dxc::new().unwrap().compile(&h, l.profile, DXC_ARGS).unwrap();
    }

    #[test]
    fn lds_barrier_and_a_wave64_lane_count_lift_and_compile() {
        // v_lshlrev_b32 v1, 2, v0 ; ds_write_b32 v1, v0 ; s_barrier ; ds_read_b32 v2, v1 offset:4 ;
        // v_cmp_gt_u32 vcc, 32, v0 ; s_bcnt1_i32_b64 s0, vcc ; v_mov_b32 v3, s0 ; s_endpgm
        let ds = |op: u32, off: u32| (0b110110 << 26) | (op << 18) | off;
        let words = [(26 << 25) | (1 << 17) | 130, ds(13, 0), 1 | 0 << 8, 0xbf8a_0000, ds(54, 4), 1 | 2 << 24, (0x3e << 25) | (196 << 17) | 160, 0xbe80_0000 | (16 << 8) | 106, (0x3f << 25) | (3 << 17) | (1 << 9), 0xbf81_0000, isa::S_CODE_END];
        let env = Env { numthreads: Some([64, 1, 1]), ..Default::default() };
        let l = lift_with("t", &cs(&words, 1 << 15), &env).unwrap();
        for want in ["groupshared uint lds_[128];", "lds_st(", "lds_ld(", "groupshared uint bal_[2];", "InterlockedOr(bal_[gi >> 5]", "countbits(b0_lo) + countbits(b0_hi)"] {
            assert!(l.hlsl.contains(want), "{want} missing:\n{}", l.hlsl);
        }
        let d = crate::dxc::Dxc::new().unwrap();
        d.compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        // s_mov_b32 s0, 1 ; s_cmp_eq_u32 s0, 1 ; s_cbranch_scc0 +1 ; s_barrier ; s_endpgm: the
        // branch's test is a constant, the same in every wave, so the barrier under it is
        // group-uniform for one wave per group and for two.
        let br = [0xbe80_0381, 0xbf06_8100, 0xbf84_0001, 0xbf8a_0000, 0xbf81_0000, isa::S_CODE_END];
        assert!(lift_with("t", &cs(&br, 0), &env).is_ok());
        let two = Env { numthreads: Some([128, 1, 1]), ..Default::default() };
        assert!(lift_with("t", &cs(&br, 0), &two).is_ok());
        // The test from a wave's own lane (v_readfirstlane_b32 s0, v0 first): two waves may
        // branch differently, refused.
        let brw = [0x7e00_0500, 0xbf06_8100, 0xbf84_0001, 0xbf8a_0000, 0xbf81_0000, isa::S_CODE_END];
        assert!(lift_with("t", &cs(&brw, 0), &two).err().unwrap().contains("group of several waves"));
        // A loop the threads leave one by one (exec narrowed each pass, wave-level back branch):
        // v_mov_b32 v1, 0 ; L: s_barrier ; v_add_nc_u32 v1, 1, v1 ; v_cmpx_gt_u32 v0, v1 ;
        // s_cbranch_execnz L ; s_endpgm. The barrier heads the body but runs on fewer threads
        // from the second pass on: refused.
        let lp = [0x7e02_0280, 0xbf8a_0000, (37 << 25) | (1 << 17) | (1 << 9) | 129, (0x3e << 25) | (212 << 17) | (1 << 9) | 256, 0xbf89_fffc, 0xbf81_0000, isa::S_CODE_END];
        let r = lift_with("t", &cs(&lp, 0), &env);
        assert!(r.as_ref().err().is_some_and(|e| e.contains("s_barrier under a lane test")), "{:?}", r.as_ref().map(|l| l.hlsl.clone()));
        // The same code with no LDS allocation is refused by name.
        assert!(lift_with("t", &cs(&words, 0), &env).err().unwrap().contains("no LDS allocation"));
    }

    #[test]
    fn a_scalar_spilled_to_a_vgpr_lane_is_a_variable() {
        // s_mov_b32 s0, 7 ; v_writelane_b32 v5, s0, 3 ; s_mov_b32 s0, 0 ; v_readlane_b32 s1, v5, 3
        let words = [0xbe80_0387, 0xd761_0005, 0x0001_0600, 0xbe80_0380, 0xd760_0001, 0x0001_0705, 0xbf81_0000, isa::S_CODE_END];
        let env = Env { numthreads: Some([64, 1, 1]), ..Default::default() };
        let l = lift_with("t", &cs(&words, 0), &env);
        let h = l.as_ref().map(|l| l.hlsl.clone()).unwrap_or_else(|e| e.clone());
        assert!(h.contains("sp5_3 = ") && h.contains("s1 = sp5_3;"), "{h}");
        // The same VGPR also written as data (v_mov_b32 v5, 0 first): not a spill.
        let mut w2 = vec![0x7e0a_0280];
        w2.extend_from_slice(&words);
        let r = lift_with("t", &cs(&w2, 0), &env).map(|l| l.hlsl);
        assert!(r.as_ref().map_or(true, |h| !h.contains("sp5_3")), "{r:?}");
    }

    #[test]
    fn a_barrier_in_a_loop_counted_alike_by_every_wave_lifts() {
        // s_add_u32 s0, 0, 0 ; L: s_barrier ; s_add_u32 s0, s0, 1 ; s_cmp_lt_u32 s0, 4 ;
        // s_cbranch_scc1 L ; s_endpgm: two console waves per group, the same count in each.
        let same = [0x8000_8080, 0xbf8a_0000, 0x8000_8100, 0xbf0a_8400, 0xbf85_fffc, 0xbf81_0000, isa::S_CODE_END];
        let two = Env { numthreads: Some([128, 1, 1]), ..Default::default() };
        let l = lift_with("t", &cs(&same, 0), &two);
        assert!(l.as_ref().is_ok_and(|l| l.hlsl.contains("GroupMemoryBarrierWithGroupSync")), "{:?}", l.err());
        // The count from a wave's own lane (v_readfirstlane_b32 s1, v0 ; s_cmp_lt_u32 s0, s1):
        // the waves may go round different numbers of times, so the barrier is refused.
        let wave = [0x8000_8080, 0x7e02_0500, 0xbf8a_0000, 0x8000_8100, 0xbf0a_0100, 0xbf85_fffc, 0xbf81_0000, isa::S_CODE_END];
        let r = lift_with("t", &cs(&wave, 0), &two);
        assert!(r.as_ref().err().is_some_and(|e| e.contains("several waves")), "{:?}", r.as_ref().map(|l| l.hlsl.clone()));
    }

}

#[cfg(test)]
mod corpus {
    use crate::isa::{self, Enc};
    use std::collections::BTreeMap;

    /// The tree shape of H_KEYS (structurer nodes, code runs collapsed), to see where ends sit.
    #[test]
    #[ignore]
    fn tree_shape() {
        use crate::structure::{Node, Test};
        fn show(ns: &[Node], d: usize, code: &[crate::isa::Inst], out: &mut String) {
            for n in ns {
                let pad = "  ".repeat(d);
                match n {
                    Node::Code(v) => {
                        let names: Vec<&str> = v.iter().map(|&(k, _)| code[k].name().unwrap_or("?")).filter(|n| n.starts_with("s_barrier") || n.starts_with("ds_") || n.contains("readfirstlane") || n.contains("store") || n.contains("atomic")).collect();
                        out.push_str(&format!("{pad}code {} [{}]\n", v.len(), names.join(" ")));
                    }
                    Node::If { test, then, els } => {
                        out.push_str(&format!("{pad}if {}\n", match test { Test::Lane(_) => "lane", Test::Wave(_) => "wave", Test::Uniform(_) => "uniform" }));
                        show(then, d + 1, code, out);
                        out.push_str(&format!("{pad}else\n"));
                        show(els, d + 1, code, out);
                    }
                    Node::Block(b) => {
                        out.push_str(&format!("{pad}block\n"));
                        show(b, d + 1, code, out);
                    }
                    Node::Loop(b) => {
                        out.push_str(&format!("{pad}loop\n"));
                        show(b, d + 1, code, out);
                    }
                    x => out.push_str(&format!("{pad}{x:?}\n")),
                }
            }
        }
        for k in std::env::var("H_KEYS").unwrap_or_default().split(',').filter(|k| !k.is_empty()) {
            let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
            let p = crate::store::Program::from_bytes(&b).unwrap();
            let code = isa::decode(&p.code).unwrap();
            let w = u32::from_le_bytes(p.extra[0][16..20].try_into().unwrap()) >> 20 & 1 == 0;
            let t = crate::structure::structure(&code, w, 4).unwrap();
            let mut out = String::new();
            show(&t.body, 0, &code, &mut out);
            println!("{k} wave64 {w}:\n{out}");
        }
    }

    /// DXC's whole message for the lifted HLSL of H_KEYS (the lift report keeps its first line).
    #[test]
    #[ignore]
    fn dxc_errors() {
        let d = crate::dxc::Dxc::new().unwrap();
        for k in std::env::var("H_KEYS").unwrap_or_default().split(',').filter(|k| !k.is_empty()) {
            let h = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("hlsl").join(format!("{k}.hlsl"))).unwrap();
            let e = d.compile(&h, "cs_6_6", super::super::DXC_ARGS).err().unwrap_or_default();
            println!("{k}:\n{}", e.lines().filter(|l| l.contains("error")).take(5).collect::<Vec<_>>().join("\n"));
        }
    }

    /// VOP3P OPSEL_HI bits (14, 59, 60) by source count, over every program: which bit a
    /// missing third source leaves clear tells which bit is source 2's.
    #[test]
    #[ignore]
    fn vop3p_opsel_hi_census() {
        let mut m: BTreeMap<(usize, u32, &str), usize> = BTreeMap::new();
        for e in std::fs::read_dir(crate::programs_dir()).unwrap() {
            let b = std::fs::read(e.unwrap().path()).unwrap();
            let Ok(p) = crate::store::Program::from_bytes(&b) else { continue };
            let Ok(code) = isa::decode(&p.code) else { continue };
            for i in code.iter().filter(|i| i.enc == Enc::Vop3p) {
                let nm = i.name().unwrap_or("?");
                let n = if matches!(nm, "v_pk_fma_f16" | "v_pk_mad_u16" | "v_pk_mad_i16" | "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" | "v_dot2_f32_f16") { 3 } else { 2 };
                *m.entry((n, i.f(14, 14) | i.f(59, 59) << 1 | i.f(60, 60) << 2, if nm.starts_with("v_fma_mix") { "mix" } else { "pk" })).or_default() += 1;
            }
        }
        for ((n, h, k), c) in &m {
            println!("{k} sources {n}: bit14 {} bit59 {} bit60 {}: {c}", h & 1, h >> 1 & 1, h >> 2 & 1);
        }
    }

    /// Time of the structurer on the programs in H_KEYS (comma separated).
    #[test]
    #[ignore]
    fn structure_time() {
        for k in std::env::var("H_KEYS").unwrap_or_default().split(',').filter(|k| !k.is_empty()) {
            let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
            let p = crate::store::Program::from_bytes(&b).unwrap();
            let code = isa::decode(&p.code).unwrap();
            let w = u32::from_le_bytes(p.extra[0][16..20].try_into().unwrap()) >> 20 & 1 == 0;
            let t = std::time::Instant::now();
            let t0 = std::time::Instant::now();
            let g = crate::structure::thread::build(&code, w).map(|_| ());
            println!("build {:?} in {:?}", g.is_ok(), t0.elapsed());
            let t1 = std::time::Instant::now();
            let s = crate::structure::check::structured(&code, w).map(|_| ());
            println!("structured {:?} in {:?}", s.is_ok(), t1.elapsed());
            let r = crate::structure::structure(&code, w, std::env::var("H_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(64)).map(|_| ()).map_err(|e| e.why);
            println!("{k}: {} instructions, wave64 {w}: {:?} in {:?}", code.len(), r, t.elapsed());
        }
    }

    /// Compute programs: DS forms used (programs), and the LDS size field of the dispatch blob's
    /// word 6 against the highest DS immediate offset seen. Run by hand:
    /// cargo test --release -p shader --offline compute::corpus -- --ignored --nocapture
    #[test]
    #[ignore]
    fn compute_ds_census() {
        let dir = crate::programs_dir();
        let mut forms: BTreeMap<&str, usize> = BTreeMap::new();
        let mut lds: BTreeMap<u32, usize> = BTreeMap::new();
        let (mut over, mut half, mut n) = (0, 0, 0);
        let mut cross: BTreeMap<(bool, bool), usize> = BTreeMap::new();
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            let b = std::fs::read(&p).unwrap();
            let Ok(prog) = crate::store::Program::from_bytes(&b) else { continue };
            if prog.stage != 7 {
                continue;
            }
            n += 1;
            let Ok(code) = isa::decode(&prog.code) else { continue };
            let mut seen = std::collections::BTreeSet::new();
            let mut max_off = 0;
            for i in &code {
                if i.enc == Enc::Ds {
                    let nm = i.name().unwrap_or("ds_?");
                    seen.insert(nm);
                    let adj = if nm.ends_with("b64") { 8 } else { 4 };
                    let o = if nm.contains("2st64") { i.f(15, 8).max(i.f(7, 0)) * 64 * adj } else if nm.contains("read2") || nm.contains("write2") || nm.contains("xchg2") { i.f(15, 8).max(i.f(7, 0)) * adj } else { i.f(15, 0) };
                    if !nm.contains("permute") && !nm.contains("append") && !nm.contains("consume") {
                        max_off = max_off.max(o);
                    }
                }
                if i.name() == Some("s_barrier") {
                    seen.insert("s_barrier");
                }
            }
            for s in &seen {
                *forms.entry(s).or_default() += 1;
            }
            let w6 = prog.extra.first().filter(|b| b.len() >= 28).map(|b| u32::from_le_bytes(b[24..28].try_into().unwrap())).unwrap_or(0);
            let f = w6 >> 15 & 0x1ff;
            *lds.entry(f).or_default() += 1;
            let uses = seen.iter().any(|s| s.starts_with("ds_") && !s.contains("permute") && !s.contains("append"));
            *cross.entry((uses, f == 0)).or_default() += 1;
            half += (uses && max_off >= f * 256) as usize;
            over += (uses && max_off >= f * 512) as usize;
        }
        println!("compute programs {n}");
        for (k, v) in &forms {
            println!("{v:6} {k}");
        }
        println!("word 6 bits 23:15 (programs): {lds:?}");
        println!("(uses LDS memory, field 0): {cross:?}");
        println!("programs with an immediate at or past field*256: {half}; field*512: {over}");
    }
}
