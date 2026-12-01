//! The walk programs' LDS stack operations (lane F). Before the decoder fix (lane D 7613089,
//! lane X X-536: the DS opcode is bits 25:18 and GDS bit 17, one bit above the guide's Table 94)
//! they decoded as 26, 28 and 90, numbers the guides name GDS-only semaphores or leave out. Their
//! meanings were then inferred blind from the programs (`tests::lds_opcode_meanings`, every test
//! below run against load, store, two-slot store, atomic and store-with-return rivals), and the
//! survivors are exactly the guide's meanings of the corrected numbers, so the test now stands
//! as evidence that the corrected decode reads these programs right:
//! - 13 DS_WRITE_B32 (the push): only ADDR and DATA0 vary; per site three of them and one pop at
//!   one shared offset.
//! - 14 DS_WRITE2_B32: DATA0 at ADDR + OFFSET0 * 4, DATA1 at ADDR + OFFSET1 * 4; read as one byte
//!   offset, 3 uses would be unaligned. The wave-uniform walks' pop is 55 DS_READ2_B32 at the
//!   same slots.
//! - 45 DS_WRXCHG_RTN_B32 (the pop): returns the slot, leaves DATA0 (-1, read by nothing else)
//!   there; VDST is always read, first by the walk's continue test.
//!   Stack geometry (`Form`): the wave-uniform walks address a ring, `pointer & 0x3fc`, the
//!   pointer stepping by 128 and compared itself for emptiness; the per-lane walks address
//!   `index << 2`, the index a 9- or 10-bit field of a state register, over a -1 bottom the
//!   set-up stores before the loop (78 loops; the wave-uniform 319 show no bottom).
//!
//! Counted statically (per loop and per use), not path by path: balance on every path waits
//! for lane A's structurer.
//!
//! The vector register decoder here reads the operand fields the RDNA 2 guide documents for
//! each encoding (chapter 13). Widths come from the name's operand types; it is an
//! approximation for dataflow evidence, not an executor.

use crate::isa::{Enc, Ext, Inst};
use std::collections::BTreeSet;

/// Registers of a 64-bit operand type: 2, else 1.
fn width(t: &str) -> u32 {
    if matches!(t, "f64" | "b64" | "u64" | "i64") { 2 } else { 1 }
}

/// A source field's VGPR (9-bit fields: 256 + n), if it names one.
fn vsrc(code: u32) -> Option<u32> {
    (256..512).contains(&code).then(|| code - 256)
}

fn span(r: u32, n: u32) -> impl Iterator<Item = u32> {
    r..(r + n).min(256)
}

/// Registers a memory op moves, from its name: dwordxN, bN, read2/write2, rtn, format_xyzw.
fn mem_dwords(name: &str) -> u32 {
    let two = if name.contains("2_") || name.contains("2st64_") { 2 } else { 1 };
    let per = if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name.ends_with("_f64") || name.ends_with("dwordx2") {
        2
    } else if name.ends_with("dwordx3") || name.ends_with("_b96") {
        3
    } else if name.ends_with("dwordx4") || name.ends_with("_b128") {
        4
    } else if let Some(f) = name.rsplit_once("format_").map(|x| x.1) {
        f.len() as u32
    } else {
        1
    };
    two * per
}

/// The VGPRs an instruction reads and writes, from the documented fields (VOP1/2/C/3/3P,
/// VINTRP, DS, MUBUF/MTBUF, MIMG, FLAT/GLOBAL/SCRATCH, EXP). DS operands follow the op's guide
/// name.
pub fn vgprs(i: &Inst) -> (Vec<u32>, Vec<u32>) {
    let name = i.name().unwrap_or("");
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let parts: Vec<&str> = name.split('_').collect();
    // Destination and source widths: v_cvt_<dst>_<src>, else the last type suffix for both.
    let (dw, sw) = if parts.len() >= 4 && parts[1] == "cvt" { (width(parts[2]), width(parts[3])) } else { let t = width(parts.last().copied().unwrap_or("")); (t, t) };
    let src0 = |r: &mut Vec<u32>| {
        let c = match i.ext {
            Ext::Sdwa if i.f(55, 55) == 1 => return,
            Ext::Sdwa | Ext::Dpp16 => 256 + i.f(39, 32),
            _ => i.f(8, 0),
        };
        if let Some(v) = vsrc(c) {
            r.extend(span(v, sw));
        }
    };
    match i.enc {
        Enc::Vop1 => {
            src0(&mut r);
            if name != "v_readfirstlane_b32" && name != "v_nop" {
                w.extend(span(i.f(24, 17), dw));
            }
        }
        Enc::Vop2 => {
            src0(&mut r);
            r.extend(span(i.f(16, 9), sw));
            let d = i.f(24, 17);
            if name.contains("mac_") || name.starts_with("v_fmac") {
                r.extend(span(d, dw));
            }
            w.extend(span(d, dw));
        }
        Enc::Vopc => {
            src0(&mut r);
            r.extend(span(i.f(16, 9), sw));
        }
        Enc::Vop3 | Enc::Vop3p => {
            for f in [i.f(40, 32), i.f(49, 41), i.f(58, 50)] {
                if let Some(v) = vsrc(f) {
                    r.extend(span(v, sw));
                }
            }
            let d = i.f(7, 0);
            if name == "v_writelane_b32" {
                r.push(d);
                w.push(d);
            } else if !(i.enc == Enc::Vop3 && i.op < 256) && name != "v_readlane_b32" {
                w.extend(span(d, dw));
            }
        }
        Enc::Vintrp => {
            if !name.starts_with("v_interp_mov") {
                r.push(i.f(7, 0));
            }
            w.push(i.f(25, 18));
        }
        Enc::Ds => {
            let (addr, d0, d1, vd) = (i.f(39, 32), i.f(47, 40), i.f(55, 48), i.f(63, 56));
            let (reads_data, data1, ret) = match (i.op, name) {
                (_, n) if n.starts_with("ds_read") => (false, false, mem_dwords(n)),
                (_, n) if n.starts_with("ds_swizzle") || n.contains("permute") => (true, false, 1),
                (_, n) if n.starts_with("ds_append") || n.starts_with("ds_consume") => (false, false, 1),
                (_, n) if n.starts_with("ds_nop") || n.starts_with("ds_gws") => (false, false, 0),
                (_, n) => (true, n.contains("2_") || n.contains("2st64_") || n.contains("cmpst") || n.contains("mskor"), if n.contains("rtn") { mem_dwords(n) } else { 0 }),
            };
            let per = if name.contains("64") { 2 } else { 1 };
            if !name.starts_with("ds_append") && !name.starts_with("ds_consume") && !name.starts_with("ds_gws") && !name.starts_with("ds_nop") {
                r.push(addr);
            }
            if reads_data {
                r.extend(span(d0, per));
            }
            if data1 {
                r.extend(span(d1, per));
            }
            w.extend(span(vd, ret));
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let (offen, idxen) = (i.f(12, 12), i.f(13, 13));
            r.extend(span(i.f(39, 32), (offen + idxen).max(1)));
            let n = mem_dwords(name);
            if name.contains("store") {
                r.extend(span(i.f(47, 40), n));
            } else {
                w.extend(span(i.f(47, 40), n));
            }
        }
        Enc::Mimg => {
            let a = i.f(39, 32);
            r.push(a);
            if i.f(2, 1) > 0 {
                for &x in &i.w[2..] {
                    r.extend((0..4).map(|k| x >> (8 * k) & 0xff).filter(|&v| v != 0));
                }
            } else {
                // ponytail: four consecutive address VGPRs without NSA; derive from dim if it matters.
                r.extend(span(a + 1, 3));
            }
            let n = if name.contains("bvh") { 4 } else { i.f(11, 8).count_ones().max(1) };
            if name.contains("store") {
                r.extend(span(i.f(47, 40), n));
            } else {
                w.extend(span(i.f(47, 40), n));
            }
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            let saddr_off = matches!(i.f(54, 48), 0x7d | 0x7f);
            r.extend(span(i.f(39, 32), if i.enc == Enc::Scratch { 1 } else if saddr_off { 2 } else { 1 }));
            let n = mem_dwords(name);
            if name.contains("store") || name.contains("atomic") {
                r.extend(span(i.f(47, 40), n));
            }
            if name.contains("load") || name.contains("atomic") && i.f(16, 16) == 1 {
                w.extend(span(i.f(63, 56), n));
            }
        }
        Enc::Exp => {
            for (k, f) in [i.f(39, 32), i.f(47, 40), i.f(55, 48), i.f(63, 56)].into_iter().enumerate() {
                if i.f(3, 0) >> k & 1 == 1 {
                    r.push(f);
                }
            }
        }
        _ => {}
    }
    (r, w)
}

/// Instruction-level successors (index into `code`): the next one unless the instruction ends
/// the path (s_endpgm, s_branch, a computed jump), plus a branch's target.
pub fn successors(code: &[Inst]) -> Vec<Vec<usize>> {
    let at: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    code.iter()
        .enumerate()
        .map(|(k, i)| {
            let name = i.name().unwrap_or("");
            let mut s = vec![];
            let ends = matches!(name, "s_endpgm" | "s_branch" | "s_setpc_b64" | "s_code_end");
            if !ends && k + 1 < code.len() {
                s.push(k + 1);
            }
            if let Some(t) = i.branch_target().and_then(|t| at.get(&t)) {
                s.push(*t);
            }
            s
        })
        .collect()
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Reach {
    /// Some path's first reference to the register reads it.
    pub read: bool,
    /// Some path's first reference writes it.
    pub write: bool,
    /// Some path reaches the end without referencing it.
    pub end: bool,
}

/// From after instruction `k`, each path's first reference to VGPR `r`.
pub fn forward(code: &[Inst], succ: &[Vec<usize>], k: usize, r: u32) -> (Reach, Vec<usize>) {
    let mut out = Reach::default();
    let mut readers = vec![];
    let mut seen = vec![false; code.len()];
    let mut todo: Vec<usize> = succ[k].clone();
    if todo.is_empty() {
        out.end = true;
    }
    while let Some(j) = todo.pop() {
        if std::mem::replace(&mut seen[j], true) {
            continue;
        }
        let (rd, wr) = vgprs(&code[j]);
        if rd.contains(&r) {
            out.read = true;
            readers.push(j);
        } else if wr.contains(&r) {
            out.write = true;
        } else if succ[j].is_empty() {
            out.end = true;
        } else {
            todo.extend(&succ[j]);
        }
    }
    (out, readers)
}

/// The writes of VGPR `r` that reach instruction `k` (backward over the paths), and whether
/// some path reaches the program's start without one.
pub fn producers(code: &[Inst], pred: &[Vec<usize>], k: usize, r: u32) -> (Vec<usize>, bool) {
    let (mut found, mut start) = (vec![], false);
    let mut seen = vec![false; code.len()];
    let mut todo: Vec<usize> = pred[k].clone();
    if k == 0 || todo.is_empty() {
        start = true;
    }
    while let Some(j) = todo.pop() {
        if std::mem::replace(&mut seen[j], true) {
            continue;
        }
        if vgprs(&code[j]).1.contains(&r) {
            found.push(j);
        } else if j == 0 || pred[j].is_empty() {
            start = true;
        } else {
            todo.extend(&pred[j]);
        }
    }
    (found, start)
}

pub fn predecessors(succ: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut p = vec![vec![]; succ.len()];
    for (k, s) in succ.iter().enumerate() {
        for &t in s {
            p[t].push(k);
        }
    }
    p
}

/// Whether instruction `k` is a walk's stack set-up store: a DS_WRITE_B32 outside the walk loops, before
/// one, storing -1 on every path (the stack's bottom, read by the empty pop's continue test).
pub fn is_sentinel(code: &[Inst], pred: &[Vec<usize>], loops: &[(u32, u32)], k: usize) -> bool {
    let i = &code[k];
    if !(i.enc == Enc::Ds && i.op == 13) || loops.iter().any(|&(t, b)| (t..=b).contains(&i.off)) || !loops.iter().any(|l| l.0 > i.off) {
        return false;
    }
    let (pd, _) = producers(code, pred, k, i.f(47, 40));
    !pd.is_empty() && pd.iter().all(|&j| code[j].name() == Some("v_mov_b32") && code[j].f(8, 0) == 0xc1)
}

/// The set-up of sentinel store `k`: the store, the producers of its address and data, and,
/// grown to a fixed point, every reader of those outside the loops whose own results are read
/// only by the set-up and the loops (copies of the stack pointer): stack-only work. Second:
/// whether that is proven, i.e. nothing outside the set-up, the loops and other walks' sentinel
/// stores reads a register the set-up writes. Instructions need not be contiguous: scalar work between them stays outside.
pub fn setup(code: &[Inst], succ: &[Vec<usize>], pred: &[Vec<usize>], loops: &[(u32, u32)], k: usize) -> (BTreeSet<usize>, bool) {
    let in_loops = |j: usize| loops.iter().any(|&(t, b)| (t..=b).contains(&code[j].off));
    let i = &code[k];
    let (pd, _) = producers(code, pred, k, i.f(47, 40));
    let (pa, _) = producers(code, pred, k, i.f(39, 32));
    let mut chain: BTreeSet<usize> = pd.iter().chain(&pa).copied().chain([k]).collect();
    loop {
        let mut add = vec![];
        for &j in &chain {
            for r in vgprs(&code[j]).1 {
                for &x in forward(code, succ, j, r).1.iter().filter(|&&x| !chain.contains(&x) && !in_loops(x)) {
                    let w = vgprs(&code[x]).1;
                    if !w.is_empty() && code[x].enc != Enc::Ds && w.iter().all(|&q| forward(code, succ, x, q).1.iter().all(|&y| chain.contains(&y) || in_loops(y) || y == x)) {
                        add.push(x);
                    }
                }
            }
        }
        if add.iter().all(|x| chain.contains(x)) {
            break;
        }
        chain.extend(add);
    }
    let mut alone = true;
    for &j in &chain {
        for r in vgprs(&code[j]).1 {
            // Another walk's sentinel store reusing the lane offset is stack-only work too.
            for &x in forward(code, succ, j, r).1.iter().filter(|&&x| !chain.contains(&x) && !in_loops(x) && !is_sentinel(code, pred, loops, x)) {
                alone = false;
                if std::env::var_os("LDS_WHY").is_some() {
                    eprintln!("set-up register v{r} (written by {:?} at {:x}) read outside the region by {:?} at {:x}", code[j].name(), code[j].off, code[x].name(), code[x].off);
                }
            }
        }
    }
    (chain, alone)
}

/// Per walk loop (`walks::walk_loops`), the byte offsets of its stack set-up: the loop's region
/// is its span plus these (not a contiguous range), with whether the set-up is proven
/// stack-only. A sentinel belongs to the first loop after it.
pub fn walk_setups(code: &[Inst]) -> Vec<((u32, u32), Vec<u32>, bool)> {
    let succ = successors(code);
    let pred = predecessors(&succ);
    let loops = super::walk_loops(code);
    let mut out: Vec<((u32, u32), Vec<u32>, bool)> = loops.iter().map(|&l| (l, vec![], true)).collect();
    for k in 0..code.len() {
        if !is_sentinel(code, &pred, &loops, k) {
            continue;
        }
        let Some(n) = loops.iter().enumerate().filter(|(_, l)| l.0 > code[k].off).min_by_key(|(_, l)| l.0).map(|(n, _)| n) else { continue };
        let (set, proven) = setup(code, &succ, &pred, &loops, k);
        out[n].1.extend(set.iter().map(|&j| code[j].off));
        out[n].1.sort();
        out[n].2 &= proven;
    }
    out
}

/// The two stack address forms the walks use (inferred from the programs): the wave-uniform
/// walks' ring, `pointer & 0x3fc` with the pointer stepping by 128; the per-lane walks'
/// `index << 2`, the index a `w`-bit field (`v_bfe_u32 state, 2, w`) of a state register.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Form {
    Ring,
    Indexed(u32),
}

/// The address form of every push (13) and pop (45) inside the walk loops, in order.
pub fn stack_forms(code: &[Inst], pred: &[Vec<usize>], loops: &[(u32, u32)]) -> Vec<Option<Form>> {
    let mut out = vec![];
    for (k, i) in code.iter().enumerate() {
        if !(i.enc == Enc::Ds && matches!(i.op, 13 | 45) && loops.iter().any(|&(t, b)| (t..=b).contains(&i.off))) {
            continue;
        }
        let (pa, _) = producers(code, pred, k, i.f(39, 32));
        let form = |j: usize| -> Option<Form> {
            let x = &code[j];
            match x.name()? {
                "v_and_b32" if x.lit == Some(0x3fc) => Some(Form::Ring),
                "v_lshlrev_b32" if x.f(8, 0) == 130 => {
                    let (ip, _) = producers(code, pred, j, x.f(16, 9));
                    let ws: Option<BTreeSet<u32>> = ip.iter().map(|&q| (code[q].name() == Some("v_bfe_u32") && code[q].f(49, 41) == 130 && (129..=160).contains(&code[q].f(58, 50))).then(|| code[q].f(58, 50) - 128)).collect();
                    ws.filter(|w| w.len() == 1).map(|w| Form::Indexed(*w.iter().next().unwrap()))
                }
                _ => None,
            }
        };
        let fs: Option<BTreeSet<_>> = pa.iter().map(|&j| form(j).map(|f| format!("{f:?}"))).collect();
        out.push(fs.filter(|f| f.len() == 1).and_then(|_| form(pa[0])));
    }
    out
}

/// One past the largest stack byte a push or pop can reach, from the forms and offsets.
pub fn stack_end(code: &[Inst], pred: &[Vec<usize>], loops: &[(u32, u32)]) -> Option<u32> {
    let ops = code.iter().filter(|i| i.enc == Enc::Ds && matches!(i.op, 13 | 45) && loops.iter().any(|&(t, b)| (t..=b).contains(&i.off)));
    let mut end = 0;
    for (i, f) in ops.zip(stack_forms(code, pred, loops)) {
        let off = i.f(15, 8) << 8 | i.f(7, 0);
        end = end.max(off + match f? { Form::Ring => 0x400, Form::Indexed(w) => 4 << w });
    }
    Some(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn ds(i: &Inst, op: u16) -> bool {
        i.enc == Enc::Ds && i.op == op
    }

    /// The evidence for each opcode's meaning over all 64 walk programs, and against each rival
    /// (a load, a store, a two-slot store, an atomic, a store returning the previous value).
    #[test]
    #[ignore = "requires external shader-census.tsv and extracted programs"]
    fn lds_opcode_meanings() {
        let progs = super::super::tests::walk_programs();
        assert_eq!(progs.len(), 64);
        let mut ev: BTreeMap<&str, usize> = BTreeMap::new();
        let mut fields: BTreeMap<(u16, &str), BTreeSet<u32>> = BTreeMap::new();
        let mut first_use: BTreeMap<String, usize> = BTreeMap::new();
        let mut pairs: BTreeMap<String, usize> = BTreeMap::new();
        let mut geom: BTreeMap<String, usize> = BTreeMap::new();
        for (_, code) in &progs {
            let succ = successors(code);
            let pred = predecessors(&succ);
            let loops = super::super::walk_loops(code);
            let sites = super::super::sites(code);
            let inside = |off: u32| loops.iter().any(|&(t, b)| (t..=b).contains(&off));
            for (k, i) in code.iter().enumerate() {
                if !(ds(i, 13) || ds(i, 14) || ds(i, 45)) {
                    continue;
                }
                let op = i.op;
                *ev.entry(match op { 13 => "op 13 uses", 14 => "op 14 uses", _ => "op 45 uses" }).or_default() += 1;
                for (f, v) in [("gds", i.f(17, 17)), ("data0", i.f(47, 40)), ("data1", i.f(55, 48)), ("vdst", i.f(63, 56))] {
                    fields.entry((op, f)).or_default().insert(v);
                }
                let (o0, o1) = (i.f(7, 0), i.f(15, 8));
                // As one 16-bit byte offset (the single-address forms) the offset of a dword
                // access must be a multiple of 4; as two dword slots (the two-slot form) the two
                // must differ.
                if (o1 << 8 | o0) % 4 != 0 {
                    *ev.entry(match op { 13 => "op 13 offset not dword-aligned as one byte offset", 14 => "op 14 offset not dword-aligned as one byte offset", _ => "op 45 offset not dword-aligned as one byte offset" }).or_default() += 1;
                }
                if op == 14 && o0 == o1 {
                    *ev.entry("op 14 slots equal").or_default() += 1;
                }
                // Producers of the data operands the field shape names.
                let data: Vec<u32> = match op { 14 => vec![i.f(47, 40), i.f(55, 48)], _ => vec![i.f(47, 40)] };
                for d in data {
                    if producers(code, &pred, k, d).1 {
                        *ev.entry("a data operand without a producer on some path").or_default() += 1;
                    }
                }
                // A rival that returns into VDST (v0 for 26 and 28) would overwrite v0; the
                // program reads v0 afterwards expecting its earlier value.
                if op != 45 && forward(code, &succ, k, i.f(63, 56)).0.read {
                    *ev.entry(match op { 13 => "op 13: VDST read afterwards with its earlier value", _ => "op 14: VDST read afterwards with its earlier value" }).or_default() += 1;
                }
                if op == 45 {
                    let d0 = i.f(47, 40);
                    let (p, _) = producers(code, &pred, k, d0);
                    if !p.is_empty() && p.iter().all(|&j| code[j].name() == Some("v_mov_b32") && code[j].f(8, 0) == 0xc1) {
                        *ev.entry("op 45: DATA0 is the constant -1 on every path").or_default() += 1;
                    }
                    // Under a load, DATA0's producer would be dead: its only reader is this op.
                    if p.iter().all(|&j| forward(code, &succ, j, d0).1.iter().all(|&x| x == k)) {
                        *ev.entry("op 45: DATA0's value read by nothing else").or_default() += 1;
                    }
                    let (reach, readers) = forward(code, &succ, k, i.f(63, 56));
                    if reach.read {
                        *ev.entry("op 45: VDST read afterwards").or_default() += 1;
                    }
                    for j in readers {
                        *first_use.entry(code[j].name().unwrap_or("?").to_string()).or_default() += 1;
                    }
                }
                if !inside(i.off) {
                    *ev.entry(match op { 13 => "op 13 outside the walk loops", 14 => "op 14 outside the walk loops", _ => "op 45 outside the walk loops" }).or_default() += 1;
                    // The stack sentinel: -1 stored before a loop.
                    let (p, _) = producers(code, &pred, k, i.f(47, 40));
                    let before = loops.iter().any(|l| l.0 > i.off);
                    if op == 13 && before && !p.is_empty() && p.iter().all(|&j| code[j].name() == Some("v_mov_b32") && code[j].f(8, 0) == 0xc1) {
                        *ev.entry("op 13 before a walk loop storing -1 (the stack's bottom)").or_default() += 1;
                    }
                }
            }
            // Per walk loop: pushes, pops and two-slot stores against its sites; offsets alike.
            for &(t, b) in &loops {
                let n = |op: u16| code.iter().filter(|i| ds(i, op) && (t..=b).contains(&i.off)).count();
                let offs = |op: u16| code.iter().filter(|i| ds(i, op) && (t..=b).contains(&i.off)).map(|i| (i.f(7, 0), i.f(15, 8))).collect::<BTreeSet<_>>();
                let here: Vec<_> = sites.iter().filter(|s| (t..=b).contains(&s.at)).collect();
                let uniform = here.iter().filter(|s| !s.vector).count();
                *ev.entry("walk loops").or_default() += 1;
                if n(13) == 3 * here.len() && n(45) == here.len() && n(14) == 3 * uniform {
                    *ev.entry("walk loops with 3 op 13 and 1 op 45 per site, 3 op 14 per wave-uniform site").or_default() += 1;
                }
                let x2 = code.iter().filter(|i| i.enc == Enc::Ds && i.name() == Some("ds_read2_b32") && (t..=b).contains(&i.off)).map(|i| (i.f(7, 0), i.f(15, 8))).collect::<BTreeSet<_>>();
                for (kk, i) in code.iter().enumerate().filter(|(_, i)| i.name() == Some("ds_read2_b32") && (t..=b).contains(&i.off)) {
                    let used: Vec<bool> = (0..4).map(|q| forward(code, &succ, kk, i.f(63, 56) + q).0.read).collect();
                    let d: Vec<(u32, u32)> = vec![(i.f(47, 40), i.f(55, 48))];
                    let consts: Vec<String> = [i.f(47, 40), i.f(47, 40) + 1, i.f(55, 48), i.f(55, 48) + 1].iter().map(|&r| { let (p, _) = producers(code, &pred, kk, r); p.iter().map(|&j| format!("{}:{:x}", code[j].name().unwrap_or("?"), code[j].f(8, 0))).collect::<Vec<_>>().join("|") }).collect();
                    *pairs.entry(format!("wrxchg2 returned regs read {used:?}, data {d:?} from {consts:?}")).or_default() += 1;
                }
                if uniform > 0 {
                    *pairs.entry(format!("op 14 {:?} / ds_read2_b32 {:?} (count {})", offs(14), x2, code.iter().filter(|i| i.name() == Some("ds_read2_b32") && (t..=b).contains(&i.off)).count())).or_default() += 1;
                }
                // Geometry: each push's and pop's address is `pointer & mask`; the pointer steps.
                for (kk, i) in code.iter().enumerate().filter(|(_, i)| (ds(i, 13) || ds(i, 45)) && (t..=b).contains(&i.off)) {
                    let (pa, _) = producers(code, &pred, kk, i.f(39, 32));
                    let g: Vec<String> = pa.iter().map(|&j| {
                        let x = &code[j];
                        let lit = x.lit.map(|l| format!("{l:#x}")).unwrap_or_else(|| format!("c{}", x.f(8, 0)));
                        format!("{}:{lit}", x.name().unwrap_or("?"))
                    }).collect();
                    *geom.entry(format!("{} addr from {g:?}", if ds(i, 13) { "push" } else { "pop" })).or_default() += 1;
                }
                for (kk, i) in code.iter().enumerate().filter(|(_, i)| ds(i, 45) && (t..=b).contains(&i.off)) {
                    let (pa, _) = producers(code, &pred, kk, i.f(39, 32));
                    for &j in &pa {
                        // The pointer (or index): the address producer's VGPR source.
                        let x = &code[j];
                        let srcs: Vec<u32> = vgprs(x).0;
                        for &pr in &srcs {
                            let (pp, start) = producers(code, &pred, j, pr);
                            let outside: Vec<String> = pp.iter().filter(|&&q| !(t..=b).contains(&code[q].off)).map(|&q| format!("{}:{}", code[q].name().unwrap_or("?"), code[q].lit.map(|l| format!("{l:#x}")).unwrap_or_else(|| format!("c{}", code[q].f(8, 0))))).collect();
                            let inside: Vec<String> = pp.iter().filter(|&&q| (t..=b).contains(&code[q].off)).map(|&q| format!("{}:{}", code[q].name().unwrap_or("?"), code[q].lit.map(|l| format!("{l:#x}")).unwrap_or_else(|| format!("c{}", code[q].f(8, 0))))).collect();
                            let readers: BTreeSet<&str> = (0..code.len()).filter(|&q| (t..=b).contains(&code[q].off) && vgprs(&code[q]).0.contains(&pr)).map(|q| code[q].name().unwrap_or("?")).collect();
                            *geom.entry(format!("{} pop pointer v: init {outside:?} steps {inside:?} start-reached {start} readers in loop {readers:?}", if uniform > 0 { "wave-uniform" } else { "per-lane" })).or_default() += 1;
                        }
                    }
                }
                for (kk, i) in code.iter().enumerate().filter(|(_, i)| (ds(i, 13) || ds(i, 45)) && (t..=b).contains(&i.off) && uniform == 0) {
                    let (pa, _) = producers(code, &pred, kk, i.f(39, 32));
                    for &j in &pa {
                        let idx = code[j].f(16, 9);
                        let (ip, _) = producers(code, &pred, j, idx);
                        let d: Vec<String> = ip.iter().map(|&q| { let x = &code[q]; format!("{} {:x?} lit {:?}", x.name().unwrap_or("?"), [x.f(40, 32), x.f(49, 41), x.f(58, 50)], x.lit) }).collect();
                        *geom.entry(format!("per-lane index from {d:?}")).or_default() += 1;
                    }
                }
                let neg1 = code.iter().enumerate().filter(|(kk, i)| ds(i, 13) && (t..=b).contains(&i.off) && { let (p, _) = producers(code, &pred, *kk, i.f(47, 40)); !p.is_empty() && p.iter().all(|&j| code[j].name() == Some("v_mov_b32") && code[j].f(8, 0) == 0xc1) }).count();
                *geom.entry(format!("{} loop: in-loop pushes of -1: {neg1}", if uniform > 0 { "wave-uniform" } else { "per-lane" })).or_default() += 1;
                if offs(13) == offs(45) && offs(13).len() == 1 {
                    *ev.entry("walk loops whose op 13 and op 45 share one offset").or_default() += 1;
                }
            }
        }
        // Decision 1: a walk region is its loop plus the stack set-up before it. Per loop with a
        // sentinel store, prove that nothing outside the region reads what the set-up wrote:
        // the registers it computes are read only by the set-up and the loop, and no LDS read
        // outside the walk loops reaches the stack's bytes.
        let (mut outside_progs, mut unproven_lds_progs) = (BTreeSet::new(), BTreeSet::new());
        // Per program, its set-ups' offsets, and those whose proof fails (named on a drift).
        let (mut setups_of, mut lost): (BTreeMap<String, Vec<String>>, Vec<String>) = (BTreeMap::new(), vec![]);
        for (key, code) in &progs {
            let succ = successors(code);
            let pred = predecessors(&succ);
            let loops = super::super::walk_loops(code);
            let in_loops = |j: usize| loops.iter().any(|&(t, b)| (t..=b).contains(&code[j].off));
            // The stack's bytes end where the largest push or pop address can reach (None when
            // an address has neither stack form).
            let stack_end = stack_end(code, &pred, &loops);
            for g in stack_forms(code, &pred, &loops) {
                *ev.entry(match g { Some(Form::Ring) => "stack addresses pointer & 0x3fc", Some(Form::Indexed(_)) => "stack addresses bfe(state, 2, w) << 2", None => "stack addresses of another form" }).or_default() += 1;
            }
            let stack_end = stack_end.unwrap_or(u32::MAX);
            for (k, i) in code.iter().enumerate() {
                if !(ds(i, 13) || ds(i, 14) || ds(i, 45)) || in_loops(k) {
                    continue;
                }
                if !is_sentinel(code, &pred, &loops, k) {
                    outside_progs.insert(key.clone());
                    *ev.entry("uses of 13, 14, 45 outside every walk region (loop and set-up)").or_default() += 1;
                    continue;
                }
                *ev.entry("set-ups (sentinel stores before a walk loop)").or_default() += 1;
                let (_, alone) = setup(code, &succ, &pred, &loops, k);
                setups_of.entry(key.clone()).or_default().push(format!("{:#x}", i.off));
                if alone {
                    *ev.entry("set-ups whose registers are read only by the set-up and the walk loops").or_default() += 1;
                } else {
                    lost.push(format!("{key} set-up at {:#x}", i.off));
                }
            }
            // LDS reads outside the walk loops, and whether their address is a constant past the stack.
            for (k, i) in code.iter().enumerate() {
                if i.enc != Enc::Ds || in_loops(k) || vgprs(i).1.is_empty() && !i.name().unwrap_or("").contains("cmpst") {
                    continue;
                }
                let (pa, _) = producers(code, &pred, k, i.f(39, 32));
                let base: Option<u32> = pa.iter().map(|&j| (code[j].name() == Some("v_mov_b32")).then(|| code[j].f(8, 0)).and_then(|c| match c { 128..=192 => Some(c - 128), 255 => code[j].lit, _ => None })).collect::<Option<BTreeSet<u32>>>().and_then(|s| (s.len() == 1).then(|| *s.iter().next().unwrap()));
                let lo = base.map(|b| b + (i.f(15, 8) << 8 | i.f(7, 0)) * if i.name().unwrap_or("").contains("2") { 0 } else { 1 } + if i.name().unwrap_or("").contains("2") { i.f(7, 0).min(i.f(15, 8)) * 8 } else { 0 });
                // Whatever the address register holds, the address is at least the offset.
                let name = i.name().unwrap_or("");
                let floor = if name.contains("2st64") { i.f(7, 0).min(i.f(15, 8)) * 64 * if name.ends_with("64") { 8 } else { 4 } } else if name.contains("2_") { i.f(7, 0).min(i.f(15, 8)) * if name.ends_with("64") { 8 } else { 4 } } else { i.f(15, 8) << 8 | i.f(7, 0) };
                let past = lo.is_some_and(|l| l >= stack_end) || floor >= stack_end;
                if !past {
                    unproven_lds_progs.insert(key.clone());
                }
                *ev.entry(if past { "LDS reads outside walk loops proven past the stack" } else { "LDS reads outside walk loops not proven apart from the stack" }).or_default() += 1;
                if !past && std::env::var_os("LDS_WHY").is_some() {
                    eprintln!("unproven LDS read {:?} at {:x} base {base:?} offsets {}/{} stack end {stack_end:#x} after a barrier {}", i.name(), i.off, i.f(7, 0), i.f(15, 8), code[..k].iter().rev().take_while(|x| !(x.enc == Enc::Ds && x.op == 45)).any(|x| x.name() == Some("s_barrier")));
                }
            }
        }
        eprintln!("programs using 13, 14 or 45 outside every walk region: {} {outside_progs:?}", outside_progs.len());
        eprintln!("programs with an LDS read outside the walk loops not proven apart from the stack: {} {unproven_lds_progs:?}", unproven_lds_progs.len());
        for (k, v) in &ev {
            eprintln!("{k}: {v}");
        }
        let mut fu: Vec<_> = first_use.into_iter().collect();
        fu.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("op 45's VDST first read by: {fu:?}");
        if std::env::var_os("LDS_WHY").is_some() {
            for (k, v) in &pairs {
                eprintln!("wave-uniform loops {v}: {k}");
            }
        }
        if std::env::var_os("LDS_GEOM").is_some() {
            for (k, v) in &geom {
                eprintln!("geom {v}: {k}");
            }
        }
        let e = |k: &str| ev.get(k).copied().unwrap_or(0);
        let one = |op: u16, f: &str| fields[&(op, f)].len() == 1;
        // Field shape: the operands each opcode takes (a field that never varies is unused).
        assert!(one(13, "gds") && one(14, "gds") && one(45, "gds") && fields[&(13, "gds")].contains(&0), "GDS = 0 everywhere: the guide's GDS-only meanings cannot hold");
        assert!(!one(13, "data0") && one(13, "data1") && one(13, "vdst"), "13: ADDR and DATA0 only");
        assert!(!one(14, "data0") && !one(14, "data1") && one(14, "vdst"), "14: ADDR, DATA0 and DATA1");
        assert!(!one(45, "data0") && one(45, "data1") && !one(45, "vdst"), "45: ADDR, DATA0 and VDST");
        assert_eq!((e("op 13 uses"), e("op 14 uses"), e("op 45 uses")), (1279, 963, 397));
        // Rivals that return into VDST (v0 for 26 and 28) would clobber a v0 read afterwards.
        assert_eq!((e("op 13: VDST read afterwards with its earlier value"), e("op 14: VDST read afterwards with its earlier value")), (1278, 963));
        // 28 as one address: 3 uses would be unaligned dword accesses; as two slots none clash.
        assert_eq!((e("op 13 offset not dword-aligned as one byte offset"), e("op 14 offset not dword-aligned as one byte offset"), e("op 45 offset not dword-aligned as one byte offset"), e("op 14 slots equal")), (0, 3, 0, 0));
        assert_eq!(e("a data operand without a producer on some path"), 0);
        // 45: DATA0 is -1 and read by nothing else (a load would make it dead); VDST is used,
        // first by the walk's continue test.
        assert_eq!((e("op 45: DATA0 is the constant -1 on every path"), e("op 45: DATA0's value read by nothing else"), e("op 45: VDST read afterwards")), (397, 397, 397));
        // Stack discipline: per site three pushes and one pop at one shared offset.
        assert_eq!((e("walk loops"), e("walk loops with 3 op 13 and 1 op 45 per site, 3 op 14 per wave-uniform site"), e("walk loops whose op 13 and op 45 share one offset")), (397, 397, 397));
        // Decision 1: the set-ups and what they prove.
        assert_eq!((e("set-ups (sentinel stores before a walk loop)"), e("set-ups whose registers are read only by the set-up and the walk loops")), (78, 78), "set-ups that lost their proof: {lost:#?}
set-ups per program: {setups_of:#?}");
        assert_eq!((e("LDS reads outside walk loops proven past the stack"), e("LDS reads outside walk loops not proven apart from the stack"), unproven_lds_progs.len()), (9, 13, 4), "programs with an unproven LDS read: {unproven_lds_progs:?} (LDS_WHY=1 names each read)");
        // Stack geometry, derived per push and pop from its address's producers.
        assert_eq!((e("stack addresses pointer & 0x3fc"), e("stack addresses bfe(state, 2, w) << 2"), e("stack addresses of another form")), (1276, 312, 0));
        // The regions lane A builds: loop span plus set-up offsets, from the public function.
        let setups: Vec<_> = progs.iter().flat_map(|(_, c)| walk_setups(c)).collect();
        assert_eq!((setups.len(), setups.iter().filter(|s| !s.1.is_empty()).count(), setups.iter().filter(|s| !s.1.is_empty() && s.2).count()), (397, 78, 78), "regions with a set-up whose proof fails: {:#x?}", setups.iter().filter(|s| !s.1.is_empty() && !s.2).map(|s| (s.0, &s.1)).collect::<Vec<_>>());
        // Decision 3: uses outside every region, refused by name until understood.
        assert_eq!((e("uses of 13, 14, 45 outside every walk region (loop and set-up)"), outside_progs.len()), (16, 8), "programs with uses outside every region: {outside_progs:?}");

    }
}
