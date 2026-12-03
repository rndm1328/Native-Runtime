//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`LICM`] (not on unless asked): an instruction without an effect
//!   that cannot trap, inside a loop, whose operands are made outside the
//!   loop, moves to the block before the loop.
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// Immutable metadata loads (`t255`/`t244`) as pure plus nearest-common-dominator
/// (LCA) hoisting of uniform descriptor handle chains (`VICTORY_OPT_HANDLES=0` off).
pub const HANDLES: u32 = 128;
/// Read-only raw buffer / CBV loads as pure in shaders that write no resource
/// memory (`VICTORY_OPT_PURE_CBV=0` off).
pub const PURE_CBV: u32 = 256;
/// Loop-invariant code motion: pure instructions that cannot trap, whose
/// operands are made outside a natural loop, move to the block before it.
pub const LICM: u32 = 512;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | HANDLES | PURE_CBV | LICM;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The passes that run when nothing says which: every one but [`WIDE`],
/// which no card has shown a gain for yet, and [`LICM`], which no game run
/// has measured yet (`VICTORY_SHADER_OPT=1023` asks for both, `959` for
/// the usual passes and [`LICM`]).
pub const DEFAULT: u32 = ALL & !WIDE & !LICM;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit type (`half` or `i16`), as a result or an operand.
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (`usize::MAX` if not reached; 0 for the entry).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` by the immediate dominators `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// A natural loop: its header and the blocks of its body.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// Whether a call with an effect may end a lane's run or do what nothing here
/// knows (`dx.op.discard`, any call not named below). After one, the lanes
/// that go on are not the lanes that entered the loop. Barriers, stage
/// outputs and stores to resources leave every lane running.
fn may_stop_lanes(f: &Func) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    !(name == "barrier"
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(name, "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream")
        || name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange"))
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// integer values known equal to a constant, and comparisons (by their
/// operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    ints: HashMap<V, V>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    ints: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Whether `h` is an annotated handle to one of the host's immutable metadata
    /// root SRVs (`t255` `SLOT_STRIDES` or `t244` `SLOT_REMAINDERS` in `ROOT_CBV_SPACE=1`).
    fn is_immutable_meta_srv(&self, h: V) -> bool {
        let V::Inst(ann_i) = h else { return false };
        let Op::Call(af, aargs) = &self.insts[ann_i as usize].op else { return false };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" || aargs.len() < 2 {
            return false;
        }
        let V::Inst(ch_i) = aargs[1] else { return false };
        let Op::Call(cf, cargs) = &self.insts[ch_i as usize].op else { return false };
        if self.funcs[*cf as usize].name != "dx.op.createHandleFromBinding" || cargs.len() < 2 {
            return false;
        }
        let V::Const(ci) = cargs[1] else { return false };
        let Const::Aggregate(fields) = &self.consts[ci as usize].1 else { return false };
        if fields.len() != 4 {
            return false;
        }
        let int = |idx: usize| match self.consts[fields[idx] as usize].1 {
            Const::Int(k) => Some(k),
            _ => None,
        };
        matches!(
            (int(0), int(1), int(2), int(3)),
            (Some(255), Some(255), Some(1), Some(0)) | (Some(244), Some(244), Some(1), Some(0))
        )
    }

    /// Whether instruction `i` is a `rawBufferLoad` from `t255` or `t244`.
    fn is_meta_load(&self, i: u32) -> bool {
        matches!(
            &self.insts[i as usize].op,
            Op::Call(f, args)
                if self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")
                    && args.get(1).is_some_and(|&h| self.is_immutable_meta_srv(h))
        )
    }

    /// Whether `h` is an annotated read-only (non-UAV) resource handle.
    fn is_readonly_annotated_handle(&self, h: V) -> bool {
        let V::Inst(ann_i) = h else { return false };
        let Op::Call(af, aargs) = &self.insts[ann_i as usize].op else { return false };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" || aargs.len() < 3 {
            return false;
        }
        let V::Const(ci) = aargs[2] else { return false };
        let Const::Aggregate(fields) = &self.consts[ci as usize].1 else { return false };
        fields
            .first()
            .and_then(|&fc| match self.consts[fc as usize].1 {
                Const::Int(kind) => Some((kind & 0x1000) == 0),
                _ => None,
            })
            .unwrap_or(false)
    }

    /// Whether any reached block writes GPU resource/shared memory or synchronizes
    /// across threads. Thread-private (`space 0`, e.g. step-budget counter) stores
    /// and stage outputs/discards do not write buffer/CBV memory.
    fn writes_resource_memory(&self, effects: &[Effect]) -> bool {
        let reached = self.reached();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => return true,
                    Op::Store(ptr, _) => {
                        let base = match *ptr {
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => *base,
                                _ => *ptr,
                            },
                            _ => *ptr,
                        };
                        let private = matches!(base, V::Global(g) if self.globals[g as usize].space == 0);
                        if !private {
                            return true;
                        }
                    }
                    Op::Call(f, _) if effects[*f as usize] == Effect::Writes => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let stage_only = name.starts_with("dx.op.storeOutput")
                            || name.starts_with("dx.op.storeVertexOutput")
                            || name.starts_with("dx.op.storePrimitiveOutput")
                            || name == "dx.op.setMeshOutputCounts"
                            || name == "dx.op.discard"
                            || name == "dx.op.emitStream"
                            || name == "dx.op.cutStream";
                        if !stage_only {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Whether a `createHandleFromHeap` index is clamped (safe to hoist to the
    /// nearest common dominator without risking an out-of-bounds heap lookup).
    fn is_clamped_heap_index(&self, idx: V) -> bool {
        match idx {
            V::Const(_) => true,
            V::Inst(i) => match &self.insts[i as usize].op {
                // `slot_remap`: bitcast(extract(rawBufferLoad(t255, ...)))
                Op::Cast(Cast::Bitcast, V::Inst(ext)) => matches!(
                    &self.insts[*ext as usize].op,
                    Op::Extract(V::Inst(ld), 0) if self.is_meta_load(*ld)
                ),
                // `binary.i32` opcode 40 = UMin clamp (sampler / view-limit clamp)
                Op::Call(f, args) => {
                    self.funcs[*f as usize].name == "dx.op.binary.i32"
                        && args.first().and_then(|&v| self.int_value(v)) == Some(40)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// [`HANDLES`]: hoists duplicated uniform descriptor handle chains (`t255`
    /// remap/stride loads, clamped `createHandleFromHeap`, `annotateHandle`,
    /// `t244` remainder loads) only as far as the nearest block dominating all
    /// uses (the dominator-tree LCA), never speculatively to entry above an
    /// outer guard. Returns whether any instruction moved.
    fn hoist_handles_lca(&mut self, passes: u32) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let effects = self.effects();
        let writes_mem = self.writes_resource_memory(&effects);
        let tree = self.dominator_tree();
        let nb = self.blocks.len();
        let mut idom = vec![usize::MAX; nb];
        let mut depth = vec![0usize; nb];
        idom[0] = 0;
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
                depth[c] = depth[b] + 1;
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            while depth[b] > depth[a] {
                b = idom[b];
            }
            b == a
        };
        let lca = |mut a: usize, mut b: usize| -> usize {
            while depth[a] > depth[b] {
                a = idom[a];
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            while a != b {
                a = idom[a];
                b = idom[b];
            }
            a
        };

        let mut block_of: Vec<Option<usize>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                block_of[i as usize] = Some(b);
            }
        }

        let is_hoistable_pure = |m: &Self, i: u32| -> bool {
            if m.class(&effects, i, passes, writes_mem) != Effect::Pure {
                return false;
            }
            if let Op::Call(f, args) = &m.insts[i as usize].op {
                let name = m.funcs[*f as usize].name.as_str();
                if name == "dx.op.getDimensions"
                    || name.starts_with("dx.op.threadId")
                    || name == "dx.op.flattenedThreadIdInGroup"
                    || name.starts_with("dx.op.loadInput")
                {
                    return false;
                }
                // Only hoist immutable metadata loads (`t255`/`t244`), never general
                // rawBufferLoads (even in write-free shaders).
                if name.starts_with("dx.op.rawBufferLoad") && !m.is_meta_load(i) {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args.get(3).and_then(|&v| m.int_value(v)) != Some(0);
                    let clamped = args.get(1).is_some_and(|&idx| m.is_clamped_heap_index(idx));
                    if non_uniform || !clamped {
                        return false;
                    }
                }
            }
            true
        };

        // Canonical value numbering across reached blocks so identical pure handle
        // chains in sibling blocks share one `vn`.
        let mut vn: Vec<u32> = (0..self.insts.len() as u32).collect();
        let mut expr_vn: HashMap<Key, u32> = HashMap::new();
        let map_v = |vn: &[u32], v: V| match v {
            V::Inst(x) => V::Inst(vn[x as usize]),
            other => other,
        };
        let mut seed_groups: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
        let mut seed_order: Vec<u32> = Vec::new();

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if !is_hoistable_pure(self, i) {
                    continue;
                }
                let inst = &self.insts[i as usize];
                let key = match &inst.op {
                    Op::Bin(op, a, b_op) => {
                        let (a, b_op) = (map_v(&vn, *a), map_v(&vn, *b_op));
                        let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                            && self.int_bits(inst.ty).is_some();
                        let (a, b_op) = if commutes && b_op < a { (b_op, a) } else { (a, b_op) };
                        Some(Key::Bin(*op as u8, a, b_op))
                    }
                    Op::Cast(op, v) => Some(Key::Cast(*op as u8, inst.ty, map_v(&vn, *v))),
                    Op::Cmp(p, a, b_op) => Some(Key::Cmp(*p, map_v(&vn, *a), map_v(&vn, *b_op))),
                    Op::Select(c, t, f) => {
                        Some(Key::Select(map_v(&vn, *c), map_v(&vn, *t), map_v(&vn, *f)))
                    }
                    Op::Extract(a, n) => Some(Key::Extract(map_v(&vn, *a), *n)),
                    Op::Call(f, args) => {
                        let mapped: Vec<V> = args.iter().map(|&a| map_v(&vn, a)).collect();
                        Some(Key::Call(*f, mapped))
                    }
                    Op::Gep(ty, p, idx) => {
                        let mapped: Vec<V> = idx.iter().map(|&x| map_v(&vn, x)).collect();
                        Some(Key::Gep(*ty, map_v(&vn, *p), mapped))
                    }
                    Op::Load(p) => Some(Key::Load(map_v(&vn, *p))),
                    _ => None,
                };
                if let Some(k) = key {
                    let id = *expr_vn.entry(k).or_insert(i);
                    vn[i as usize] = id;
                }
                let is_seed = self.is_meta_load(i)
                    || match &self.insts[i as usize].op {
                        Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                            "dx.op.createHandleFromHeap" => true,
                            "dx.op.annotateHandle" => matches!(
                                args.get(1),
                                Some(V::Inst(ch))
                                    if matches!(&self.insts[*ch as usize].op, Op::Call(cf, _) if self.funcs[*cf as usize].name == "dx.op.createHandleFromHeap")
                            ),
                            _ => false,
                        },
                        Op::Extract(V::Inst(src), _) => self.is_meta_load(*src),
                        Op::Cast(Cast::Bitcast, V::Inst(src)) => matches!(
                            &self.insts[*src as usize].op,
                            Op::Extract(V::Inst(ld), _) if self.is_meta_load(*ld)
                        ),
                        _ => false,
                    };
                if is_seed {
                    let g = vn[i as usize];
                    let list = seed_groups.entry(g).or_insert_with(|| {
                        seed_order.push(g);
                        Vec::new()
                    });
                    list.push((b, i));
                }
            }
        }

        let mut moved_any = false;
        for g in seed_order {
            let occs = &seed_groups[&g];
            if occs.len() < 2 {
                continue;
            }
            let mut target = occs[0].0;
            let mut distinct = false;
            for &(b, _) in &occs[1..] {
                if b != occs[0].0 {
                    distinct = true;
                }
                target = lca(target, b);
            }
            if !distinct {
                continue;
            }
            // If an occurrence is already in `target`, `merge()` already dominates all others.
            if occs.iter().any(|&(b, _)| b == target) {
                continue;
            }
            let rep = occs[0].1;
            let Some(rep_b) = block_of[rep as usize] else { continue };
            if dominates(rep_b, target) {
                continue;
            }

            // Collect `rep`'s pure operand cone not yet dominating `target`, in def-before-use order.
            let mut cone: Vec<u32> = Vec::new();
            let mut seen: Vec<u32> = Vec::new();
            let mut ok = true;
            fn collect(
                m: &Module,
                i: u32,
                target: usize,
                block_of: &[Option<usize>],
                dominates: &dyn Fn(usize, usize) -> bool,
                is_hoistable: &dyn Fn(&Module, u32) -> bool,
                seen: &mut Vec<u32>,
                cone: &mut Vec<u32>,
                ok: &mut bool,
            ) {
                if !*ok || seen.contains(&i) {
                    return;
                }
                let Some(b) = block_of[i as usize] else {
                    *ok = false;
                    return;
                };
                if dominates(b, target) {
                    return;
                }
                if !is_hoistable(m, i) {
                    *ok = false;
                    return;
                }
                seen.push(i);
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(op) = v {
                        collect(m, op, target, block_of, dominates, is_hoistable, seen, cone, ok);
                    }
                });
                if *ok {
                    cone.push(i);
                }
            }
            collect(
                self,
                rep,
                target,
                &block_of,
                &dominates,
                &is_hoistable_pure,
                &mut seen,
                &mut cone,
                &mut ok,
            );
            if !ok || cone.is_empty() {
                continue;
            }
            for &id in &cone {
                if let Some(old_b) = block_of[id as usize] {
                    self.blocks[old_b].body.retain(|&x| x != id);
                }
                self.blocks[target].body.push(id);
                block_of[id as usize] = Some(target);
            }
            moved_any = true;
        }
        moved_any
    }

    /// Runs one clean-up fixpoint round (`merge`, guarded-select folding,
    /// branch/CFG simplification, DCE + rawBufferLoad narrowing, and redundant
    /// barrier elimination).
    fn run_opt_fixpoint(&mut self, passes: u32) {
        for _ in 0..4 {
            let mut changed = self.merge(passes);
            if passes & FOLD != 0 {
                changed |= self.fold_guarded_selects();
                changed |= self.prune();
                changed |= self.simplify_cfg();
            }
            if passes & DEAD != 0 {
                changed |= self.drop_dead_body();
                changed |= self.narrow_raw_buffer_loads();
            }
            if passes & LOADS != 0 {
                changed |= self.elim_redundant_barriers();
            }
            if passes & LICM != 0 {
                // What it moves out of a loop, the next round's merge can
                // find made already above the loop.
                changed |= self.licm();
            }
            if !changed {
                break;
            }
        }
    }

    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | HANDLES | PURE_CBV | LICM) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            self.run_opt_fixpoint(passes);
            if passes & HANDLES != 0 && self.hoist_handles_lca(passes) {
                self.run_opt_fixpoint(passes);
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Works around an RDNA 4 (`gfx1201`) `amdxc64.dll` compiler crash (`SCCVNBase` null
    /// dereference during adjacent scalar descriptor-load coalescing): when a uniform
    /// resource-heap buffer handle (`TypedBuffer`, `RawBuffer`, or `StructuredBuffer`) whose
    /// index comes from a buffer load (such as the slot-remap table) is passed to
    /// `dx.op.getDimensions` and also read or written in the same program, wrapping the
    /// uniform index in `dx.op.waveReadLaneFirst.i32` breaks the faulty operand chain while
    /// compiling to identical scalar descriptor loads on the GPU.
    ///
    /// Returns `true` if at least one `waveReadLaneFirst.i32` call was inserted (the caller
    /// must set `flags::WAVE_OPS`).
    pub(crate) fn guard_buffer_dimensions(&mut self) -> bool {
        let reached = self.reached();
        let mut targets: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if self.funcs[*f as usize].name != "dx.op.getDimensions" || args.len() < 2 {
                    continue;
                }
                let V::Inst(ann_i) = args[1] else {
                    continue;
                };
                let Op::Call(af, aargs) = &self.insts[ann_i as usize].op else {
                    continue;
                };
                if self.funcs[*af as usize].name != "dx.op.annotateHandle" || aargs.len() < 3 {
                    continue;
                }
                // ResourceProperties.kind low byte: 10 = TypedBuffer, 11 = RawBuffer,
                // 12 = StructuredBuffer (high bits hold UAV / coherent flags).
                let is_buffer = match aargs[2] {
                    V::Const(ci) => match &self.consts[ci as usize].1 {
                        Const::Aggregate(fields) => fields
                            .first()
                            .and_then(|&fc| match self.consts[fc as usize].1 {
                                Const::Int(k) => Some(matches!(k & 0xff, 10 | 11 | 12)),
                                _ => None,
                            })
                            .unwrap_or(false),
                        _ => false,
                    },
                    _ => false,
                };
                if !is_buffer {
                    continue;
                }
                let V::Inst(ch_i) = aargs[1] else {
                    continue;
                };
                let Op::Call(cf, cargs) = &self.insts[ch_i as usize].op else {
                    continue;
                };
                if self.funcs[*cf as usize].name != "dx.op.createHandleFromHeap" || cargs.len() < 4
                {
                    continue;
                }
                let sampler = self.int_value(cargs[2]) != Some(0);
                let non_uniform = self.int_value(cargs[3]) != Some(0);
                if sampler || non_uniform {
                    continue;
                }
                let V::Inst(idx_i) = cargs[1] else {
                    continue;
                };
                if let Op::Call(idxf, _) = &self.insts[idx_i as usize].op
                    && self.funcs[*idxf as usize].name == "dx.op.waveReadLaneFirst.i32"
                {
                    continue;
                }
                if !targets.contains(&ch_i) {
                    targets.push(ch_i);
                }
            }
        }
        if targets.is_empty() {
            return false;
        }
        let i32t = self.int(32);
        let fty = self.func_ty(i32t, vec![i32t, i32t]);
        let V::Func(wf) =
            self.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false)
        else {
            unreachable!()
        };
        let op118 = self.i32(118);
        let mut inserted = false;
        for ch_i in targets {
            let Op::Call(_, cargs) = &self.insts[ch_i as usize].op else {
                continue;
            };
            let idx = cargs[1];
            let new_id = self.insts.len() as u32;
            self.insts.push(super::Inst {
                ty: i32t,
                op: Op::Call(wf, vec![op118, idx]),
            });
            if let Op::Call(_, cargs) = &mut self.insts[ch_i as usize].op {
                cargs[1] = V::Inst(new_id);
            }
            for blk in &mut self.blocks {
                if let Some(pos) = blk.body.iter().position(|&x| x == ch_i) {
                    blk.body.insert(pos, new_id);
                    inserted = true;
                    break;
                }
            }
        }
        inserted
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    /// (lane G) The thread's step budget: every back edge of the function (an edge to a block
    /// that dominates its source; the console's loops and the ones the lowering makes alike)
    /// goes through a block of its own that adds 1 to one counter of the thread, set to 0 at
    /// the entry and never again, and leaves for a block that returns once the count reaches
    /// `limit`. Nested loops so share one budget. The block the thread leaves through (empty
    /// but its return: the caller adds what a stopped thread does) and the back edges counted,
    /// or `None` where the function has no loop.
    pub(crate) fn step_budget(&mut self, limit: u32) -> Option<(usize, usize)> {
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; self.blocks.len()];
        idom[0] = 0;
        for (b, children) in tree.children.iter().enumerate() {
            for &c in children {
                idom[c] = b;
            }
        }
        let dominates = |h: usize, mut b: usize| loop {
            if b == h {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let mut back = Vec::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(s, b) && !back.contains(&(b, s)) {
                    back.push((b, s));
                }
            }
        }
        if back.is_empty() {
            return None;
        }
        let i32t = self.int(32);
        let steps = self.private_global("steps", i32t);
        let zero = self.i32(0);
        self.store(0, steps, zero);
        let stop = self.new_block();
        self.terminate(stop, Term::Ret);
        let (one, cap) = (self.i32(1), self.i32(limit));
        let edges = back.len();
        for (b, h) in back {
            let via = self.new_block();
            let to = |x: usize| if x == h { via } else { x };
            let t = match self.blocks[b].term {
                Some(Term::Br(x)) => Term::Br(to(x)),
                Some(Term::CondBr(c, x, y)) => Term::CondBr(c, to(x), to(y)),
                t => t.expect("a branch"),
            };
            self.blocks[b].term = Some(t);
            for p in self.blocks[h].phis.clone() {
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    for e in incoming.iter_mut().filter(|e| e.1 == b) {
                        e.1 = via;
                    }
                }
            }
            let n = self.load(via, steps);
            let n = self.bin(via, Bin::Add, n, one);
            self.store(via, steps, n);
            let go = self.cmp(via, pred::IULT, n, cap);
            self.terminate(via, Term::CondBr(go, h, stop));
        }
        Some((stop, edges))
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands, plus integer
            // equality (`a == K` on true edge, `a != K` on false edge).
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
                if (p == pred::EQ && holds) || (p == pred::NE && !holds) {
                    let eq = match (a, b) {
                        (V::Inst(_), V::Const(_)) if self.int_k(b).is_some_and(|(w, _)| w > 1) => {
                            Some((a, b))
                        }
                        (V::Const(_), V::Inst(_)) if self.int_k(a).is_some_and(|(w, _)| w > 1) => {
                            Some((b, a))
                        }
                        _ => None,
                    };
                    if let Some((var, k)) = eq
                        && let std::collections::hash_map::Entry::Vacant(e) = facts.ints.entry(var)
                    {
                        e.insert(k);
                        learned.ints.push(var);
                    }
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// (lane G) A float that is 0 or at least 1 in magnitude whatever the program reads: an
    /// integer's conversion, or such a constant (a product with it underflows to no zero).
    pub(crate) fn whole(&self, v: V) -> bool {
        if let Some(k) = self.float_k(v) {
            return k == 0.0 || k.is_finite() && k.abs() >= 1.0;
        }
        let V::Inst(i) = v else { return false };
        matches!(self.insts[i as usize].op, Op::Cast(Cast::UiToFp | Cast::SiToFp, _))
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Bits within `mask(bits)` that are provably zero for integer value `v`.
    fn known_zero_bits(&self, v: V, bits: u32, depth: u32) -> u64 {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return (!k) & all;
        }
        let V::Inst(id) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => {
                let Some(sb) = self.int_bits(self.type_of(src)) else {
                    return 0;
                };
                let high_zeros = (!mask(sb)) & all;
                let low_zeros = self.known_zero_bits(src, sb, next) & mask(sb);
                (high_zeros | low_zeros) & all
            }
            Op::Bin(Bin::And, x, y) => {
                (self.known_zero_bits(x, bits, next) | self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Or, x, y) => {
                (self.known_zero_bits(x, bits, next) & self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Shl, x, sh) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let low = if s == 0 { 0 } else { mask(s) };
                    ((self.known_zero_bits(x, bits, next) << s) | low) & all
                } else {
                    0
                }
            }
            Op::Bin(Bin::LShr, x, sh) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let high = (!mask(bits - s)) & all;
                    ((self.known_zero_bits(x, bits, next) >> s) | high) & all
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                (self.known_zero_bits(t, bits, next) & self.known_zero_bits(f, bits, next)) & all
            }
            _ => 0,
        }
    }

    /// Sound inclusive `[lo, hi]` unsigned range for an `i32` value `v`.
    fn unsigned_range_i32(&self, v: V, depth: u32) -> (u32, u32) {
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32;
            return (k, k);
        }
        let V::Inst(id) = v else {
            return (0, u32::MAX);
        };
        let Some(next) = depth.checked_sub(1) else {
            return (0, u32::MAX);
        };
        match &self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb < 32 => (0, mask(sb) as u32),
                _ => (0, u32::MAX),
            },
            Op::Bin(Bin::And, x, y) => {
                let (_, hx) = self.unsigned_range_i32(*x, next);
                let (_, hy) = self.unsigned_range_i32(*y, next);
                let kz = self.known_zero_bits(v, 32, next) as u32;
                (0, hx.min(hy).min(!kz))
            }
            Op::Bin(Bin::LShr, x, sh) => {
                if let Some((_, s)) = self.int_k(*sh)
                    && s < 32
                {
                    let (lx, hx) = self.unsigned_range_i32(*x, next);
                    (lx >> s, hx >> s)
                } else {
                    (0, u32::MAX)
                }
            }
            Op::Select(_, t, f) => {
                let (lt, ht) = self.unsigned_range_i32(*t, next);
                let (lf, hf) = self.unsigned_range_i32(*f, next);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
            {
                match self.int_k(args[0]).map(|k| k.1) {
                    Some(40) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], next);
                        let (lb, hb) = self.unsigned_range_i32(args[2], next);
                        (la.min(lb), ha.min(hb))
                    }
                    Some(39) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], next);
                        let (lb, hb) = self.unsigned_range_i32(args[2], next);
                        (la.max(lb), ha.max(hb))
                    }
                    _ => (0, u32::MAX),
                }
            }
            _ => (0, u32::MAX),
        }
    }

    /// Sound inclusive `[lo, hi]` signed range for an `i32` value `v`.
    fn signed_range_i32(&self, v: V, depth: u32) -> (i32, i32) {
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32 as i32;
            return (k, k);
        }
        let V::Inst(id) = v else {
            return (i32::MIN, i32::MAX);
        };
        let Some(next) = depth.checked_sub(1) else {
            return (i32::MIN, i32::MAX);
        };
        match &self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb < 31 => (0, mask(sb) as i32),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Cast(Cast::SExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb > 0 && sb < 32 => {
                    let hi = ((1i64 << (sb - 1)) - 1) as i32;
                    let lo = -(1i64 << (sb - 1)) as i32;
                    (lo, hi)
                }
                _ => (i32::MIN, i32::MAX),
            },
            Op::Bin(Bin::And, _, _) | Op::Bin(Bin::LShr, _, _) => {
                let (lo, hi) = self.unsigned_range_i32(v, next);
                if hi <= i32::MAX as u32 {
                    (lo as i32, hi as i32)
                } else {
                    (i32::MIN, i32::MAX)
                }
            }
            Op::Select(_, t, f) => {
                let (lt, ht) = self.signed_range_i32(*t, next);
                let (lf, hf) = self.signed_range_i32(*f, next);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
            {
                match self.int_k(args[0]).map(|k| k.1) {
                    Some(38) => {
                        let (la, ha) = self.signed_range_i32(args[1], next);
                        let (lb, hb) = self.signed_range_i32(args[2], next);
                        (la.min(lb), ha.min(hb))
                    }
                    Some(37) => {
                        let (la, ha) = self.signed_range_i32(args[1], next);
                        let (lb, hb) = self.signed_range_i32(args[2], next);
                        (la.max(lb), ha.max(hb))
                    }
                    _ => (i32::MIN, i32::MAX),
                }
            }
            _ => (i32::MIN, i32::MAX),
        }
    }

    /// Simplifies `dx.op.binary.i32` integer `IMax` (37), `IMin` (38), `UMax` (39),
    /// `UMin` (40) via constant folding, idempotence, lattice absorption, and
    /// interval bounds (e.g. eliding `UMin(x & 0x7FF, 2047)`).
    fn simplify_int_minmax(&mut self, ty: Ty, code: u64, a: V, b: V) -> Option<V> {
        if a == b {
            return Some(a);
        }
        if let (Some((32, ka)), Some((32, kb))) = (self.int_k(a), self.int_k(b)) {
            let (ua, ub) = (ka as u32, kb as u32);
            let (sa, sb) = (ua as i32, ub as i32);
            let r = match code {
                37 => sa.max(sb) as u32,
                38 => sa.min(sb) as u32,
                39 => ua.max(ub),
                40 => ua.min(ub),
                _ => return None,
            };
            return Some(self.k(ty, 32, u64::from(r)));
        }
        // Lattice absorption & duplicate reduction:
        //   max(min(x, y), x) -> x, min(max(x, y), x) -> x
        //   min(min(x, y), x) -> min(x, y), max(max(x, y), x) -> max(x, y)
        let dual = match code {
            37 => 38,
            38 => 37,
            39 => 40,
            40 => 39,
            _ => return None,
        };
        for (inner, other) in [(a, b), (b, a)] {
            if let V::Inst(id) = inner
                && let Op::Call(f, args) = &self.insts[id as usize].op
                && self.funcs[*f as usize].name == "dx.op.binary.i32"
                && args.len() == 3
                && let Some((_, inner_code)) = self.int_k(args[0])
                && (args[1] == other || args[2] == other)
            {
                if inner_code == dual {
                    return Some(other);
                }
                if inner_code == code {
                    return Some(inner);
                }
            }
        }
        // Interval-range folding (4 levels deep).
        match code {
            39 | 40 => {
                let (la, ha) = self.unsigned_range_i32(a, 4);
                let (lb, hb) = self.unsigned_range_i32(b, 4);
                if code == 40 {
                    if ha <= lb {
                        return Some(a);
                    }
                    if hb <= la {
                        return Some(b);
                    }
                } else {
                    if la >= hb {
                        return Some(a);
                    }
                    if lb >= ha {
                        return Some(b);
                    }
                }
            }
            37 | 38 => {
                let (la, ha) = self.signed_range_i32(a, 4);
                let (lb, hb) = self.signed_range_i32(b, 4);
                if code == 38 {
                    if ha <= lb {
                        return Some(a);
                    }
                    if hb <= la {
                        return Some(b);
                    }
                } else {
                    if la >= hb {
                        return Some(a);
                    }
                    if lb >= ha {
                        return Some(b);
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    (Bin::Shl | Bin::LShr | Bin::AShr, Some(0), _) => Some(self.k(ty, bits, 0)),
                    // Double XOR with identical constant: `(x ^ k) ^ k -> x`.
                    (Bin::Xor, _, Some(k)) | (Bin::Xor, Some(k), _) => {
                        let other = if kb.is_some() { a } else { b };
                        if let V::Inst(oid) = other
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[oid as usize].op
                        {
                            if self.int_k(y).is_some_and(|(_, k2)| k2 == k) {
                                return Some(x);
                            }
                            if self.int_k(x).is_some_and(|(_, k2)| k2 == k) {
                                return Some(y);
                            }
                        }
                        None
                    }
                    // Known-zero bit absorption/annihilation for `other & m`:
                    // e.g. `(zext(i16) & 0xFFFF) -> zext(i16)`, `((x >> 24) & 0xFF) -> x >> 24`,
                    // `((x << 16) & 0xFFFF) -> 0`.
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) => {
                        let other = if kb.is_some() { a } else { b };
                        let unknown = all & !self.known_zero_bits(other, bits, 4);
                        if (unknown & m) == 0 {
                            return Some(self.k(ty, bits, 0));
                        }
                        if (unknown & !m) == 0 {
                            return Some(other);
                        }
                        None
                    }
                    // `((lo | (hi << 16)) >> 16)` -> `hi` when `lo` fits in low `sh` bits and `hi` fits in `bits - sh` bits.
                    (Bin::LShr, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        let sh = sh as u32;
                        let fits_in = |v: V, w: u32| -> bool {
                            let V::Inst(id) = v else {
                                return self.int_k(v).is_some_and(|(_, k)| (k & !mask(w)) == 0);
                            };
                            match self.insts[id as usize].op {
                                Op::Cast(Cast::ZExt, src) => {
                                    self.int_bits(self.type_of(src)).is_some_and(|sb| sb <= w)
                                }
                                Op::Bin(Bin::And, x, y) => {
                                    self.int_k(x)
                                        .or_else(|| self.int_k(y))
                                        .is_some_and(|(_, k)| (k & !mask(w)) == 0)
                                }
                                _ => false,
                            }
                        };
                        let V::Inst(aid) = a else { return None };
                        if let Op::Bin(Bin::Or, x, y) = self.insts[aid as usize].op {
                            for (lo, hi) in [(x, y), (y, x)] {
                                if !fits_in(lo, sh) {
                                    continue;
                                }
                                if let V::Inst(hid) = hi
                                    && let Op::Bin(Bin::Shl, val, s2) = self.insts[hid as usize].op
                                    && self.int_k(s2).is_some_and(|(_, k)| k == u64::from(sh))
                                    && fits_in(val, bits - sh)
                                {
                                    return Some(val);
                                }
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Truncate through a low-bit mask or high-bit OR-shift (16-bit unpack).
                        if op == Cast::Trunc
                            && let V::Inst(xid) = x
                        {
                            let low_mask = mask(to);
                            let next = match self.insts[xid as usize].op {
                                Op::Bin(Bin::And, v, m)
                                    if self.int_k(m).is_some_and(|(_, k)| (k & low_mask) == low_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::And, m, v)
                                    if self.int_k(m).is_some_and(|(_, k)| (k & low_mask) == low_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::Or, a, b) => {
                                    let shifted_out = |v: V| -> bool {
                                        let V::Inst(vid) = v else {
                                            return self.int_k(v).is_some_and(|(_, k)| (k & low_mask) == 0);
                                        };
                                        matches!(
                                            self.insts[vid as usize].op,
                                            Op::Bin(Bin::Shl, _, sh) if self.int_k(sh).is_some_and(|(_, s)| s >= u64::from(to))
                                        )
                                    };
                                    if shifted_out(b) {
                                        Some(a)
                                    } else if shifted_out(a) {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(v) = next {
                                if let V::Inst(vid) = v
                                    && let Op::Cast(Cast::ZExt | Cast::SExt, z) = self.insts[vid as usize].op
                                    && self.type_of(z) == ty
                                {
                                    return Some(z);
                                }
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, v);
                                *changed = true;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if self.funcs[f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
            {
                let (code, a, b) = (self.int_k(args[0])?.1, args[1], args[2]);
                if matches!(code, 37..=40) {
                    self.simplify_int_minmax(ty, code, a, b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32, passes: u32, writes_mem: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() && !self.globals[g as usize].writable => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.rawBufferLoad") {
                    if passes & HANDLES != 0 && self.is_meta_load(i) {
                        return Effect::Pure;
                    }
                    if passes & PURE_CBV != 0
                        && !writes_mem
                        && args.get(1).is_some_and(|&h| self.is_readonly_annotated_handle(h))
                    {
                        return Effect::Pure;
                    }
                }
                effects[*f as usize]
            }
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            // A size query stays where the lowering put it: AMD's D3D12
            // compiler (amdxc64 32.0.32029.2010, RDNA4) crashes making the
            // pipeline of some compute programs when one `getDimensions`
            // serves the uses of another below it (29 of the title's
            // `CS_RaytracingResolve` programs; RDNA2 makes them either way).
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.getDimensions" => return None,
            Op::Call(f, args) => {
                let mut a = args.clone();
                // Canonicalize commutative integer min/max (`IMax=37, IMin=38, UMax=39, UMin=40`).
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && a.len() == 3
                    && self.int_k(a[0]).is_some_and(|(_, code)| matches!(code, 37..=40))
                    && a[2] < a[1]
                {
                    a.swap(1, 2);
                }
                Key::Call(*f, a)
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let writes_mem = self.writes_resource_memory(&effects);
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for v in learned.ints {
                        facts.ints.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_val = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => facts.ints.get(&v).copied().unwrap_or(v),
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let kv = known_val(&facts, v);
                    changed |= kv != v;
                    kv
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i, passes, writes_mem);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_val(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Whether the `dx.op` call named `name` (without the prefix) computes
    /// from its arguments alone and cannot trap on any of them, so it may
    /// run where the program would not have run it.
    fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "makeDouble"
                | "splitDouble"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// Whether instruction `i` of a loop may move to the block before the
    /// loop. `guaranteed`: every lane that enters the loop runs `i`, before
    /// any call that may stop a lane ([`may_stop_lanes`]); without it only
    /// what cannot trap and reads nothing moves.
    fn can_hoist(&self, effects: &[Effect], i: u32, guaranteed: bool) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => self.int_k(*rhs).is_some_and(|(_, k)| k != 0),
            Op::Bin(Bin::SDiv, _, rhs) => self.int_k(*rhs).is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
            // A constant table's dword, where the program reads it anyway
            // (an index past the table is not read ahead of its guard).
            Op::Load(_) => guaranteed && self.class(effects, i, 0, true) == Effect::Pure,
            Op::Call(f, _) => {
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                // What the other lanes hold (derivatives, quad and wave
                // reads) changes as lanes leave the loop; a size query stays
                // where the lowering put it (`key`).
                if name.starts_with("deriv") || name.starts_with("quad") || name.starts_with("wave") || name.starts_with("getDimensions") {
                    return false;
                }
                guaranteed || Self::is_speculatable_pure_call(name)
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// Whether every operand of instruction `i` is made outside the loop
    /// `in_loop`, in a block that dominates `dom_target`.
    fn operands_invariant(&self, i: u32, in_loop: &[bool], def_block: &[usize], idom: &[usize], dom_target: usize) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    /// Puts a block of its own on the conditional edge `entry_pred ->
    /// header`: `entry_pred -> ph -> header`. The header's joins, `tree` and
    /// the outer loops' bodies follow.
    fn split_preheader(&mut self, entry_pred: usize, header: usize, tree: &mut Tree, loops: &mut [NaturalLoop], cur_idx: usize) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader: the edge into the loop is not conditional"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// [`LICM`]: instructions without an effect that cannot trap, whose
    /// operands are made outside a natural loop, move to the block before
    /// the loop (inner loops first, so what is invariant in several loops
    /// leaves them all). Returns whether anything moved.
    fn licm(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        // The back edges (latch -> header), by header.
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        if latches_by_header.is_empty() {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        // Inner loops first; by header, so the result does not depend on the map's order.
        loops.sort_by_key(|l| (l.size, l.header));

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let stops = |m: &Self, i: u32| matches!(m.insts[i as usize].op, Op::Call(f, _) if effects[f as usize] == Effect::Writes && may_stop_lanes(&m.funcs[f as usize]));
        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header].iter().copied().filter(|&p| !loops[idx].in_loop[p]).collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            // The blocks every lane that enters the loop runs: from the
            // header along plain branches into blocks with no other way in,
            // up to a call that may stop a lane.
            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                if self.blocks[cur].body.iter().any(|&i| stops(self, i)) {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next)) if loops[idx].in_loop[next] && next != header && tree.preds[next].len() == 1 && tree.preds[next][0] == cur => {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| loops[idx].in_loop[b]).collect();

            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if stops(self, i) {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        if self.can_hoist(&effects, i, guaranteed) && self.operands_invariant(i, &loops[idx].in_loop, &def_block, &tree.idom, dom_target) {
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(entry_pred, header, &mut tree, &mut loops, idx);
                                    guaranteed_blocks.push(false);
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Whether a pure `dx.op.*` call is strictly lane-local and trap-free, so
    /// backward lane-observation demand can propagate through it.
    fn is_lane_local_math_call(&self, f: u32) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let Some(op) = name.strip_prefix("dx.op.") else {
            return false;
        };
        op.starts_with("unary.")
            || op.starts_with("binary.")
            || op.starts_with("tertiary.")
            || op.starts_with("dot")
            || op.starts_with("isSpecialFloat.")
            || op == "makeDouble"
            || op == "splitDouble"
            || op == "bfi"
            || op == "ibfe"
            || op == "ubfe"
    }

    /// Strips boolean negations (`xor c, true`) from `(c, truth)` so guarded
    /// selects with negated predicates match the same canonical lane guard.
    fn norm_cond(&self, mut c: V, mut truth: bool) -> (V, bool) {
        for _ in 0..4 {
            let V::Inst(id) = c else { break };
            match self.insts[id as usize].op {
                Op::Bin(Bin::Xor, a, b) if self.int_k(b) == Some((1, 1)) => {
                    c = a;
                    truth = !truth;
                }
                Op::Bin(Bin::Xor, a, b) if self.int_k(a) == Some((1, 1)) => {
                    c = b;
                    truth = !truth;
                }
                _ => break,
            }
        }
        (c, truth)
    }

    /// Backward lane-observation folding for guarded `select(c, t, f)`: if
    /// every live observation of a select occurs only on lanes where `c == true`
    /// (respectively `false`), replace the select with `t` (respectively `f`).
    fn fold_guarded_selects(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Demand {
            Unused,
            Where(V, bool),
            All,
        }
        let meet = |cur: Demand, add: Demand| -> Demand {
            match (cur, add) {
                (Demand::Unused, x) | (x, Demand::Unused) => x,
                (Demand::Where(c1, b1), Demand::Where(c2, b2)) if c1 == c2 && b1 == b2 => {
                    Demand::Where(c1, b1)
                }
                _ => Demand::All,
            }
        };

        let effects = self.effects();
        let reached = self.reached();
        let mut demand = vec![Demand::Unused; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let raise = |demand: &mut [Demand], work: &mut Vec<u32>, v: V, d: Demand| {
            let V::Inst(id) = v else { return };
            let next = meet(demand[id as usize], d);
            if next != demand[id as usize] {
                demand[id as usize] = next;
                work.push(id);
            }
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    raise(&mut demand, &mut work, V::Inst(i), Demand::All);
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                raise(&mut demand, &mut work, c, Demand::All);
            }
        }

        while let Some(i) = work.pop() {
            let d = demand[i as usize];
            if d == Demand::Unused {
                continue;
            }
            match &self.insts[i as usize].op {
                Op::Select(cond, t, f) => {
                    let (cond, t, f) = (*cond, *t, *f);
                    raise(&mut demand, &mut work, cond, d);
                    let (nc, ntruth) = self.norm_cond(cond, true);
                    match d {
                        Demand::Where(dc, dtruth) if dc == nc => {
                            if dtruth == ntruth {
                                raise(&mut demand, &mut work, t, d);
                            } else {
                                raise(&mut demand, &mut work, f, d);
                            }
                        }
                        Demand::Where(dc, dtruth) => {
                            // `t` is observed on `{dc == dtruth} ∩ {nc == ntruth}`,
                            // which is a subset of both; prefer matching an inner
                            // select's guard when visible, else propagate `nc`.
                            let pick = |val: V, side_truth: bool| -> Demand {
                                if let V::Inst(vid) = val
                                    && let Op::Select(vc, ..) = self.insts[vid as usize].op
                                    && self.norm_cond(vc, true).0 == dc
                                {
                                    Demand::Where(dc, dtruth)
                                } else {
                                    Demand::Where(nc, side_truth)
                                }
                            };
                            raise(&mut demand, &mut work, t, pick(t, ntruth));
                            raise(&mut demand, &mut work, f, pick(f, !ntruth));
                        }
                        Demand::All => {
                            raise(&mut demand, &mut work, t, Demand::Where(nc, ntruth));
                            raise(&mut demand, &mut work, f, Demand::Where(nc, !ntruth));
                        }
                        Demand::Unused => {}
                    }
                }
                Op::Bin(op, a, b)
                    if !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) =>
                {
                    let (a, b) = (*a, *b);
                    raise(&mut demand, &mut work, a, d);
                    raise(&mut demand, &mut work, b, d);
                }
                Op::Cast(_, v) | Op::Extract(v, _) => {
                    let v = *v;
                    raise(&mut demand, &mut work, v, d);
                }
                Op::Cmp(_, a, b) => {
                    let (a, b) = (*a, *b);
                    raise(&mut demand, &mut work, a, d);
                    raise(&mut demand, &mut work, b, d);
                }
                Op::Call(f, args)
                    if effects[*f as usize] == Effect::Pure && self.is_lane_local_math_call(*f) =>
                {
                    for &a in args {
                        raise(&mut demand, &mut work, a, d);
                    }
                }
                op => {
                    for_each_operand(op, |v| {
                        raise(&mut demand, &mut work, v, Demand::All);
                    });
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Demand::Where(dc, dtruth) = demand[i as usize] else {
                    continue;
                };
                let Op::Select(cond, t, f) = self.insts[i as usize].op else {
                    continue;
                };
                let (nc, ntruth) = self.norm_cond(cond, true);
                if nc == dc {
                    repl[i as usize] = Some(if dtruth == ntruth { t } else { f });
                    changed = true;
                }
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// CFG clean-up: folds degenerate `CondBr(_, t, t) -> Br(t)`, merges
    /// single-predecessor linear chains `a -> b` when `b` has no phis, and
    /// bypasses empty trampoline blocks `t` (`Br(s)`) when safe for `s`'s phis.
    fn simplify_cfg(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..16 {
            let mut step_changed = false;
            let reached = self.reached();

            // 1. Degenerate `CondBr(_, t, t) -> Br(t)`.
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let ok = self.blocks[t].phis.iter().all(|&p| {
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        return true;
                    };
                    let mut val: Option<V> = None;
                    for &(v, from) in inc {
                        if from == b {
                            match val {
                                None => val = Some(v),
                                Some(prev) if prev == v => {}
                                Some(_) => return false,
                            }
                        }
                    }
                    true
                });
                if !ok {
                    continue;
                }
                self.blocks[b].term = Some(Term::Br(t));
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        let mut kept_b = false;
                        inc.retain(|&(_, from)| {
                            if from != b {
                                true
                            } else if !kept_b {
                                kept_b = true;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                step_changed = true;
            }

            // Build reached predecessor lists.
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    preds[s].push(b);
                }
            }

            // 2. Merge linear single-predecessor chain `a -> b`.
            let mut merged_one = false;
            for a in 0..self.blocks.len() {
                if !reached[a] {
                    continue;
                }
                let Some(Term::Br(b)) = self.blocks[a].term else {
                    continue;
                };
                if b == 0 || b == a || !self.blocks[b].phis.is_empty() {
                    continue;
                }
                if preds[b].len() != 1 || preds[b][0] != a {
                    continue;
                }
                let mut b_body = std::mem::take(&mut self.blocks[b].body);
                self.blocks[a].body.append(&mut b_body);
                let b_term = self.blocks[b].term.take();
                self.blocks[a].term = b_term;
                let succs = successors(b_term);
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    for &p in &self.blocks[s].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for entry in inc.iter_mut() {
                                if entry.1 == b {
                                    entry.1 = a;
                                }
                            }
                        }
                    }
                }
                merged_one = true;
                step_changed = true;
                break;
            }
            if merged_one {
                any_changed = true;
                continue;
            }

            // 3. Bypass empty trampoline `t -> Br(s)`.
            for t in 1..self.blocks.len() {
                if !reached[t] {
                    continue;
                }
                if !self.blocks[t].phis.is_empty() || !self.blocks[t].body.is_empty() {
                    continue;
                }
                let Some(Term::Br(s)) = self.blocks[t].term else {
                    continue;
                };
                if s == t || preds[t].is_empty() {
                    continue;
                }
                if self.blocks[s].phis.is_empty() {
                    let mut redirected = false;
                    for &p in &preds[t] {
                        if p == t {
                            continue;
                        }
                        let new_term = match self.blocks[p].term {
                            Some(Term::Br(x)) if x == t => Some(Term::Br(s)),
                            Some(Term::CondBr(c, x, y)) if x == t || y == t => Some(Term::CondBr(
                                c,
                                if x == t { s } else { x },
                                if y == t { s } else { y },
                            )),
                            _ => None,
                        };
                        if let Some(nt) = new_term {
                            self.blocks[p].term = Some(nt);
                            redirected = true;
                        }
                    }
                    if redirected {
                        step_changed = true;
                        break;
                    }
                } else if preds[t].len() == 1 {
                    let p = preds[t][0];
                    if p != t && !successors(self.blocks[p].term).contains(&s) {
                        let new_term = match self.blocks[p].term {
                            Some(Term::Br(x)) if x == t => Some(Term::Br(s)),
                            Some(Term::CondBr(c, x, y)) if (x == t) ^ (y == t) => Some(
                                Term::CondBr(c, if x == t { s } else { x }, if y == t { s } else { y }),
                            ),
                            _ => None,
                        };
                        if let Some(nt) = new_term {
                            self.blocks[p].term = Some(nt);
                            for &phi in &self.blocks[s].phis {
                                if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                                    for entry in inc.iter_mut() {
                                        if entry.1 == t {
                                            entry.1 = p;
                                        }
                                    }
                                }
                            }
                            step_changed = true;
                            break;
                        }
                    }
                }
            }

            if !step_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// [`DEAD`] body pass (without dropping declarations/tables yet): keeps
    /// instructions with an effect, branch conditions, and what they read,
    /// transitively. Returns whether any block's instructions or phis shrank.
    fn drop_dead_body(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        let mut changed = false;
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            let before = blk.body.len() + blk.phis.len();
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
            changed |= blk.body.len() + blk.phis.len() != before;
        }
        changed
    }

    /// Shrinks `dx.op.rawBufferLoad.*` component masks (`15/7/3 -> 7/3/1`)
    /// when post-DCE `extractvalue` uses only read a lower contiguous prefix
    /// of lanes (`0..=max_lane`) and never read the status lane (`4`) or the
    /// aggregate as a whole.
    fn narrow_raw_buffer_loads(&mut self) -> bool {
        let reached = self.reached();
        let mut is_raw_load = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && args.len() == 6
                    && self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")
                {
                    is_raw_load[i as usize] = true;
                }
            }
        }
        // 0 = unused, bit 0..3 = lanes 0..3 read, bit 7 = unshrinkable.
        let mut used_lanes = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), lane) if is_raw_load[*src as usize] => {
                        if *lane < 4 {
                            used_lanes[*src as usize] |= 1u8 << *lane;
                        } else {
                            used_lanes[*src as usize] |= 0x80;
                        }
                    }
                    op => {
                        for_each_operand(op, |v| {
                            if let V::Inst(src) = v
                                && is_raw_load[src as usize]
                            {
                                used_lanes[src as usize] |= 0x80;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term
                && is_raw_load[src as usize]
            {
                used_lanes[src as usize] |= 0x80;
            }
        }

        let mut updates: Vec<(u32, u8)> = Vec::new();
        for (id, &flag) in is_raw_load.iter().enumerate() {
            if !flag {
                continue;
            }
            let mask_bits = used_lanes[id];
            if mask_bits == 0 || mask_bits & 0x80 != 0 {
                continue;
            }
            let max_lane = 7 - mask_bits.leading_zeros();
            let want_mask = (1u8 << (max_lane + 1)) - 1;
            let Op::Call(_, args) = &self.insts[id].op else {
                continue;
            };
            if let Some((8, cur_mask)) = self.int_k(args[4])
                && u64::from(want_mask) < cur_mask
            {
                updates.push((id as u32, want_mask));
            }
        }
        if updates.is_empty() {
            return false;
        }
        for (id, want_mask) in updates {
            let new_m = self.i8(want_mask);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = new_m;
            }
        }
        true
    }

    /// Drops intra-block back-to-back `dx.op.barrier` calls whose fence/sync
    /// mode bits are already a subset of a preceding barrier with no
    /// intervening memory access, atomic, wave/lane op, or effectful call.
    fn elim_redundant_barriers(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut prev_mode: Option<u64> = None;
            for i in body {
                match &self.insts[i as usize].op {
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.barrier" && args.len() == 2 =>
                    {
                        if let Some((_, mode)) = self.int_k(args[1]) {
                            if let Some(pm) = prev_mode
                                && (pm & mode) == mode
                            {
                                changed = true;
                                continue;
                            }
                            prev_mode = Some(prev_mode.unwrap_or(0) | mode);
                        } else {
                            prev_mode = None;
                        }
                        kept.push(i);
                    }
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..)
                    | Op::Gep(..) => {
                        kept.push(i);
                    }
                    Op::Call(f, _) if effects[*f as usize] == Effect::Pure => {
                        kept.push(i);
                    }
                    _ => {
                        prev_mode = None;
                        kept.push(i);
                    }
                }
            }
            self.blocks[b].body = kept;
        }
        changed
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_body();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= narrow(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.native_16bit |= narrow(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_size_query_is_not_reused() {
        let Diamond {
            k: Kit { mut m, b, writes, .. },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
        let top = m.call(b, dims, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, dims, vec![x, y]);
        m.call(then, writes, vec![again, again]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[again, again]]);
        assert_eq!(body(&m, then), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        // `then -> deep -> meet` collapses so `b` branches straight to `meet` (and `other`
        // bypasses straight to `join`), `never` is dead, and `meet` stores `[x, x]`.
        assert!(matches!(m.blocks[b].term, Some(Term::CondBr(cond, t, f)) if cond == c && t == meet && f == join));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, b)]);
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                LICM,
                LICM | FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn guard_buffer_dimensions_wraps_uniform_buffer_heap_index_once_and_skips_others() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let p_i8 = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![p_i8]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let dims_ty = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let main_ty = m.func_ty(void, vec![]);
        let _main = m.function("main", main_ty, None, true);
        let b = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.groupId.i32", tid_ty, Some(Attr::ReadNone), false);
        let op94 = m.i32(94);
        let zero = m.i32(0);
        let dyn_idx = m.call(b, tid_f, vec![op94, zero]);

        let cfh_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let cfh_f = m.function("dx.op.createHandleFromHeap", cfh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let dim_ty = m.func_ty(dims_ty, vec![i32t, handle, i32t]);
        let dim_f = m.function("dx.op.getDimensions", dim_ty, Some(Attr::ReadOnly), false);

        let op218 = m.i32(218);
        let op216 = m.i32(216);
        let op72 = m.i32(72);
        let f_false = m.bool(false);
        let f_true = m.bool(true);
        let iu = m.undef(i32t);

        // 1. Uniform texture2D (kind 2) -> must NOT be wrapped.
        let ch_tex = m.call(b, cfh_f, vec![op218, dyn_idx, f_false, f_false]);
        let p_tex = {
            let k = m.i32(2);
            let e = m.i32(0x409);
            m.aggregate(props_ty, &[k, e])
        };
        let h_tex = m.call(b, ann_f, vec![op216, ch_tex, p_tex]);
        let _d_tex = m.call(b, dim_f, vec![op72, h_tex, zero]);

        // 2. Non-uniform RawBuffer (kind 11) -> must NOT be wrapped.
        let ch_nonunif = m.call(b, cfh_f, vec![op218, dyn_idx, f_false, f_true]);
        let p_raw = {
            let k = m.i32(11);
            m.aggregate(props_ty, &[k, zero])
        };
        let h_nonunif = m.call(b, ann_f, vec![op216, ch_nonunif, p_raw]);
        let _d_nonunif = m.call(b, dim_f, vec![op72, h_nonunif, iu]);

        // 3. Uniform RawBuffer (kind 11) with constant index -> must NOT be wrapped.
        let ch_const = m.call(b, cfh_f, vec![op218, zero, f_false, f_false]);
        let h_const = m.call(b, ann_f, vec![op216, ch_const, p_raw]);
        let _d_const = m.call(b, dim_f, vec![op72, h_const, iu]);

        // 4. Uniform RWByteAddressBuffer (kind 0x100b) with dynamic index -> MUST be wrapped.
        let ch_buf = m.call(b, cfh_f, vec![op218, dyn_idx, f_false, f_false]);
        let p_rwraw = {
            let k = m.i32(0x100b);
            m.aggregate(props_ty, &[k, zero])
        };
        let h_buf = m.call(b, ann_f, vec![op216, ch_buf, p_rwraw]);
        let _d_buf = m.call(b, dim_f, vec![op72, h_buf, iu]);
        m.terminate(b, Term::Ret);

        assert!(m.guard_buffer_dimensions());
        // Idempotent on second call.
        assert!(!m.guard_buffer_dimensions());

        let count_wf = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            })
            .count();
        assert_eq!(count_wf, 1, "only the dynamic uniform buffer handle is wrapped");
        assert!(m.usage().wave_ops);
        // Only ch_buf's index operand changed, and the new op sits right before ch_buf.
        let V::Inst(ch_buf_id) = ch_buf else { unreachable!() };
        let pos = m.blocks[b].body.iter().position(|&id| id == ch_buf_id).unwrap();
        let prev = m.blocks[b].body[pos - 1];
        let Op::Call(_, args) = &m.insts[ch_buf_id as usize].op else { unreachable!() };
        assert_eq!(args[1], V::Inst(prev));
    }

    #[test]
    fn lca_handle_hoist_stops_at_nearest_dominator_and_keeps_e7c21f7_guard() {
        // CFG: entry (b0) -> [guard_ok (b1) | early_ret (b4)]
        //      guard_ok (b1) -> [left (b2) | right (b3)] -> join (b5)
        // Both b2 and b3 independently look up the same clamped t255/heap/t244 chain
        // for a uniform raw buffer (and b3 also calls getDimensions on it). b2 also
        // creates a single-branch handle (must NOT hoist).
        let build = || {
            let mut m = Module::default();
            let void = m.void();
            let i32t = m.int(32);
            let f32t = m.float();
            let i1t = m.int(1);
            let i8t = m.int(8);
            let p_i8 = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![p_i8]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let dims_ty = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let main_ty = m.func_ty(void, vec![]);
            let _main = m.function("main", main_ty, None, true);

            let b0 = m.new_block();
            let b1 = m.new_block();
            let b2 = m.new_block();
            let b3 = m.new_block();
            let b4 = m.new_block();
            let b5 = m.new_block();

            let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
            let gid_f = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
            let cfb_ty = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            let cfb_f = m.function("dx.op.createHandleFromBinding", cfb_ty, Some(Attr::ReadNone), false);
            let cfh_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            let cfh_f = m.function("dx.op.createHandleFromHeap", cfh_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let rbl_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let rbl_f = m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);
            let rbs_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
            let dim_ty = m.func_ty(dims_ty, vec![i32t, handle, i32t]);
            let dim_f = m.function("dx.op.getDimensions", dim_ty, Some(Attr::ReadOnly), false);

            let (zero, one, four, k255, k244) = (m.i32(0), m.i32(1), m.i32(4), m.i32(255), m.i32(244));
            let (op94, op217, op218, op216, op139, op140, op72) = (m.i32(94), m.i32(217), m.i32(218), m.i32(216), m.i32(139), m.i32(140), m.i32(72));
            let (f_false, m1, iu) = (m.bool(false), m.i8(1), m.undef(i32t));

            let p_raw = { let k = m.i32(11); m.aggregate(props_ty, &[k, zero]) };
            let p_rwraw = { let k = m.i32(0x100b); m.aggregate(props_ty, &[k, zero]) };
            let b_t255 = { let sp = m.i32(1); let cl = m.i8(0); m.aggregate(bind_ty, &[k255, k255, sp, cl]) };
            let b_t244 = { let sp = m.i32(1); let cl = m.i8(0); m.aggregate(bind_ty, &[k244, k244, sp, cl]) };
            let t255_raw = m.call(b0, cfb_f, vec![op217, b_t255, k255, f_false]);
            let t255 = m.call(b0, ann_f, vec![op216, t255_raw, p_raw]);
            let t244_raw = m.call(b0, cfb_f, vec![op217, b_t244, k244, f_false]);
            let t244 = m.call(b0, ann_f, vec![op216, t244_raw, p_raw]);

            let g0 = m.call(b0, gid_f, vec![op94, zero]);
            let g1 = m.call(b0, gid_f, vec![op94, one]);
            let guard = m.cmp(b0, pred::NE, g0, zero);
            m.terminate(b0, Term::CondBr(guard, b1, b4));
            m.terminate(b4, Term::Ret);

            let pick = m.cmp(b1, pred::NE, g1, zero);
            m.terminate(b1, Term::CondBr(pick, b2, b3));

            let emit_chain = |m: &mut Module, blk: usize, off_c: u32, rw: bool| -> (V, V) {
                let off = m.i32(off_c);
                let ld = m.call(blk, rbl_f, vec![op139, t255, off, iu, m1, four]);
                let ex = m.extract(blk, ld, 0);
                let slot = m.cast(blk, Cast::Bitcast, ex, i32t);
                let ch = m.call(blk, cfh_f, vec![op218, slot, f_false, f_false]);
                let h = m.call(blk, ann_f, vec![op216, ch, if rw { p_rwraw } else { p_raw }]);
                let two = m.i32(2);
                let rem_at = m.bin(blk, Bin::Shl, slot, two);
                let rld = m.call(blk, rbl_f, vec![op139, t244, rem_at, iu, m1, four]);
                let rex = m.extract(blk, rld, 0);
                let rem = m.cast(blk, Cast::Bitcast, rex, i32t);
                (h, rem)
            };

            // Shared handle in b2 and b3 (off 64) -> must hoist to b1 (LCA), NOT b0!
            let (h_l, rem_l) = emit_chain(&mut m, b2, 64, true);
            // Single-branch handle only in b2 (off 128) -> must stay in b2!
            let (h_only, rem_only) = emit_chain(&mut m, b2, 128, true);
            let sum_l = m.bin(b2, Bin::Add, rem_l, rem_only);
            m.call(b2, rbs_f, vec![op140, h_l, zero, iu, sum_l, iu, iu, iu, m1, four]);
            m.call(b2, rbs_f, vec![op140, h_only, zero, iu, rem_only, iu, iu, iu, m1, four]);
            m.terminate(b2, Term::Br(b5));

            let (h_r, rem_r) = emit_chain(&mut m, b3, 64, true);
            let d = m.call(b3, dim_f, vec![op72, h_r, iu]);
            let d0 = m.extract(b3, d, 0);
            let sum_r = m.bin(b3, Bin::Add, rem_r, d0);
            m.call(b3, rbs_f, vec![op140, h_r, zero, iu, sum_r, iu, iu, iu, m1, four]);
            m.terminate(b3, Term::Br(b5));
            m.terminate(b5, Term::Ret);
            (m, b0, b1, b2, b3)
        };

        let count_cfh = |m: &Module, b: usize| -> usize {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"))
                .count()
        };

        // With HANDLES enabled: shared handle moves to b1 (LCA), NEVER b0 (above outer guard);
        // single-branch handle stays in b2; b3 drops its duplicate.
        let (mut m, b0, b1, b2, b3) = build();
        m.optimise(DEFAULT);
        assert_eq!(count_cfh(&m, b0), 0, "must NOT hoist above outer guard into entry b0");
        assert_eq!(count_cfh(&m, b1), 1, "shared handle must hoist to LCA b1");
        assert_eq!(count_cfh(&m, b2), 1, "single-branch handle stays in b2");
        assert_eq!(count_cfh(&m, b3), 0, "duplicate handle in b3 deduplicated");
        // e7c21f7 guard still wraps the hoisted uniform buffer handle in b1.
        assert!(m.guard_buffer_dimensions(), "e7c21f7 guard must still protect hoisted getDimensions handle");
        let wf_in_b1 = m.blocks[b1]
            .body
            .iter()
            .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"))
            .count();
        assert_eq!(wf_in_b1, 1);

        // With HANDLES cleared (VICTORY_OPT_HANDLES=0): nothing hoisted.
        let (mut m_off, b0, b1, b2, b3) = build();
        m_off.optimise(DEFAULT & !HANDLES);
        assert_eq!(count_cfh(&m_off, b0), 0);
        assert_eq!(count_cfh(&m_off, b1), 0);
        assert_eq!(count_cfh(&m_off, b2), 2);
        assert_eq!(count_cfh(&m_off, b3), 1);
    }

    #[test]
    fn pure_cbv_merges_readonly_raw_loads_only_in_write_free_shaders() {
        let make = |with_uav_write: bool| {
            let mut m = Module::default();
            let void = m.void();
            let i32t = m.int(32);
            let f32t = m.float();
            let i1t = m.int(1);
            let i8t = m.int(8);
            let p_i8 = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![p_i8]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let main_ty = m.func_ty(void, vec![]);
            let _main = m.function("main", main_ty, None, true);
            let b0 = m.new_block();
            let b1 = m.new_block();
            let b_early = m.new_block();

            let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
            let gid_f = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
            let cfb_ty = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            let cfb_f = m.function("dx.op.createHandleFromBinding", cfb_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let rbl_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let rbl_f = m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);
            let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
            let out_f = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);

            let (zero, four, m1, iu, f_false) = (m.i32(0), m.i32(4), m.i8(1), m.undef(i32t), m.bool(false));
            let (op94, op217, op216, op139, op5) = (m.i32(94), m.i32(217), m.i32(216), m.i32(139), m.i32(5));
            let p_raw = { let k = m.i32(11); m.aggregate(props_ty, &[k, zero]) };
            let b_t0 = { let sp = m.i32(1); let cl = m.i8(0); m.aggregate(bind_ty, &[zero, zero, sp, cl]) };
            let raw_h = m.call(b0, cfb_f, vec![op217, b_t0, zero, f_false]);
            let cbv = m.call(b0, ann_f, vec![op216, raw_h, p_raw]);

            // Thread-private space-0 store (like step_budget) must NOT block PURE_CBV.
            let steps = m.private_global("steps", i32t);
            m.store(b0, steps, zero);

            let l0 = m.call(b0, rbl_f, vec![op139, cbv, four, iu, m1, four]);
            let v0 = m.extract(b0, l0, 0);
            if with_uav_write {
                let p_uav = { let k = m.i32(0x100b); m.aggregate(props_ty, &[k, zero]) };
                let b_u0 = { let sp = m.i32(1); let cl = m.i8(1); m.aggregate(bind_ty, &[zero, zero, sp, cl]) };
                let u_raw = m.call(b0, cfb_f, vec![op217, b_u0, zero, f_false]);
                let uav = m.call(b0, ann_f, vec![op216, u_raw, p_uav]);
                let rbs_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
                let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
                let op140 = m.i32(140);
                m.call(b0, rbs_f, vec![op140, uav, zero, iu, zero, iu, iu, iu, m1, four]);
            }
            // Genuine opaque branch so simplify_cfg does not merge b0 and b1.
            let g0 = m.call(b0, gid_f, vec![op94, zero]);
            let guard = m.cmp(b0, pred::NE, g0, zero);
            m.terminate(b0, Term::CondBr(guard, b1, b_early));
            m.terminate(b_early, Term::Ret);

            let l1 = m.call(b1, rbl_f, vec![op139, cbv, four, iu, m1, four]);
            let v1 = m.extract(b1, l1, 0);
            let sum = m.bin(b1, Bin::Add, v0, v1);
            let col = m.i8(0);
            m.call(b1, out_f, vec![op5, zero, zero, col, sum]);
            m.terminate(b1, Term::Ret);
            m
        };
        let count_rbl = |m: &Module| -> usize {
            m.blocks
                .iter()
                .flat_map(|b| &b.body)
                .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"))
                .count()
        };

        let mut ro = make(false);
        ro.optimise(DEFAULT);
        assert_eq!(count_rbl(&ro), 1, "write-free shader merges dominated raw CBV loads");

        let mut ro_off = make(false);
        ro_off.optimise(DEFAULT & !PURE_CBV);
        assert_eq!(count_rbl(&ro_off), 2, "VICTORY_OPT_PURE_CBV=0 keeps both loads");

        let mut rw = make(true);
        rw.optimise(DEFAULT);
        assert_eq!(count_rbl(&rw), 2, "shader with UAV write must NOT treat CBV/raw load as pure");
    }

    #[test]
    fn int_minmax_range_and_bitmask_identities_fold() {
        let mut m = Module::default();
        let (void, i32t, i16t) = (m.void(), m.int(32), m.int(16));
        let bin3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let rd_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let wr_ty = m.func_ty(void, vec![i32t, i32t]);
        let minmax = m.function("dx.op.binary.i32", bin3, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", rd_ty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", wr_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (zero, one, k7ff, k2047, kffff, k16) = (
            m.i32(0),
            m.i32(1),
            m.i32(0x7ff),
            m.i32(2047),
            m.i32(0xffff),
            m.i32(16),
        );
        let (op_imax, op_imin, op_umax, op_umin) = (m.i32(37), m.i32(38), m.i32(39), m.i32(40));
        let x = m.call(b, reads, vec![zero, one]);
        let y = m.call(b, reads, vec![one, zero]);

        // Range fold: UMin(x & 0x7ff, 2047) -> x & 0x7ff.
        let masked = m.bin(b, Bin::And, x, k7ff);
        let clamped = m.call(b, minmax, vec![op_umin, masked, k2047]);
        // Lattice absorption: IMax(IMin(x, y), x) -> x.
        let mn = m.call(b, minmax, vec![op_imin, x, y]);
        let absorbed = m.call(b, minmax, vec![op_imax, mn, x]);
        // Known-zero And absorption & annihilation.
        let t16 = m.cast(b, Cast::Trunc, x, i16t);
        let z16 = m.cast(b, Cast::ZExt, t16, i32t);
        let redundant_mask = m.bin(b, Bin::And, z16, kffff);
        let shl16 = m.bin(b, Bin::Shl, x, k16);
        let zero_and = m.bin(b, Bin::And, shl16, kffff);
        // Double xor: (y ^ 0x7ff) ^ 0x7ff -> y; sub self -> 0.
        let x1 = m.bin(b, Bin::Xor, y, k7ff);
        let x2 = m.bin(b, Bin::Xor, x1, k7ff);
        let zsub = m.bin(b, Bin::Sub, x, x);
        // Commutative CSE of UMax(x, y) and UMax(y, x).
        let u1 = m.call(b, minmax, vec![op_umax, x, y]);
        let u2 = m.call(b, minmax, vec![op_umax, y, x]);

        m.call(b, writes, vec![clamped, absorbed]);
        m.call(b, writes, vec![redundant_mask, zero_and]);
        m.call(b, writes, vec![x2, zsub]);
        m.call(b, writes, vec![u1, u2]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let st = stores(&m, b);
        assert_eq!(st[0], [masked, x]);
        assert_eq!(st[1], [z16, zero]);
        assert_eq!(st[2], [y, zero]);
        assert_eq!(st[3][0], st[3][1], "commutative UMax CSEs");
        m.write();
    }

    #[test]
    fn fold_guarded_selects_elides_inner_select_behind_alu() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![zero, one]);
        let y = m.call(b, reads, vec![one, two]);
        let old1 = m.call(b, reads, vec![two, zero]);
        let old2 = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);

        // Guarded sequence: s1 = select(c, x, old1); sum = s1 + 1; s2 = select(c, sum, old2).
        // `s1` is only ever observed when `c == true`, so `s1` must fold directly to `x`.
        let s1 = m.select(b, c, x, old1);
        let sum = m.bin(b, Bin::Add, s1, one);
        let s2 = m.select(b, c, sum, old2);
        m.call(b, writes, vec![s2, zero]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let select_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(select_count, 1, "inner guarded select eliminated");
        let V::Inst(sum_id) = sum else { unreachable!() };
        assert!(matches!(m.insts[sum_id as usize].op, Op::Bin(Bin::Add, a, _) if a == x));
        m.write();
    }

    #[test]
    fn simplify_cfg_merges_linear_chains_and_bypasses_trampolines() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (zero, one) = (m.i32(0), m.i32(1));
        let x = m.call(b, reads, vec![zero, one]);
        let c = m.cmp(b, pred::NE, x, zero);
        let t_tramp = m.new_block();
        let f_tramp = m.new_block();
        let mid = m.new_block();
        let tail = m.new_block();

        // Both sides go through empty trampolines to `mid` (no PHIs) -> CondBr(c, mid, mid) -> Br(mid) -> merge into b -> merge tail!
        m.terminate(b, Term::CondBr(c, t_tramp, f_tramp));
        m.terminate(t_tramp, Term::Br(mid));
        m.terminate(f_tramp, Term::Br(mid));
        let y = m.bin(mid, Bin::Add, x, one);
        m.terminate(mid, Term::Br(tail));
        m.call(tail, writes, vec![y, zero]);
        m.terminate(tail, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)), "entire degenerate CFG collapsed into entry block");
        assert_eq!(stores(&m, b), [[y, zero]]);
        m.write();
    }

    #[test]
    fn narrow_raw_buffer_loads_shrinks_component_mask() {
        let mut m = Module::default();
        let (void, i32t, f32t, i1t, i8t) = (m.void(), m.int(32), m.float(), m.int(1), m.int(8));
        let p_i8 = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![p_i8]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let cfb_ty = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
        let cfb_f = m.function("dx.op.createHandleFromBinding", cfb_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let rbl_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let out_f = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);

        let (zero, four, m15, iu, f_false, col) = (m.i32(0), m.i32(4), m.i8(15), m.undef(i32t), m.bool(false), m.i8(0));
        let (op217, op216, op139, op5) = (m.i32(217), m.i32(216), m.i32(139), m.i32(5));
        let p_raw = { let k = m.i32(11); m.aggregate(props_ty, &[k, zero]) };
        let b_t0 = { let sp = m.i32(1); let cl = m.i8(0); m.aggregate(bind_ty, &[zero, zero, sp, cl]) };
        let raw_h = m.call(b, cfb_f, vec![op217, b_t0, zero, f_false]);
        let h = m.call(b, ann_f, vec![op216, raw_h, p_raw]);

        // Load 4 components (mask=15), use only lane 0 -> mask shrinks to 1.
        let l_x = m.call(b, rbl_f, vec![op139, h, zero, iu, m15, four]);
        let vx = m.extract(b, l_x, 0);
        // Load 4 components (mask=15), use lane 1 -> mask shrinks to 3.
        let l_xy = m.call(b, rbl_f, vec![op139, h, four, iu, m15, four]);
        let vy = m.extract(b, l_xy, 1);
        let sum = m.bin(b, Bin::Add, vx, vy);
        m.call(b, out_f, vec![op5, zero, zero, col, sum]);
        m.terminate(b, Term::Ret);

        m.optimise(DEFAULT);
        let V::Inst(lx_id) = l_x else { unreachable!() };
        let V::Inst(lxy_id) = l_xy else { unreachable!() };
        let Op::Call(_, ref ax) = m.insts[lx_id as usize].op else { unreachable!() };
        let Op::Call(_, ref axy) = m.insts[lxy_id as usize].op else { unreachable!() };
        assert_eq!(m.int_k(ax[4]), Some((8, 1)));
        assert_eq!(m.int_k(axy[4]), Some((8, 3)));
        m.write();
    }

    #[test]
    fn elim_redundant_barriers_drops_back_to_back_subsumed_only() {
        let mut m = Module::default();
        let (void, i32t) = (m.void(), m.int(32));
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        let wr_ty = m.func_ty(void, vec![i32t, i32t]);
        let bar = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let writes = m.function("dx.op.bufferStore.i32", wr_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let (op80, m_tgsm, m_all, zero, one) = (m.i32(80), m.i32(9), m.i32(11), m.i32(0), m.i32(1));
        // Back-to-back identical barriers -> second dropped.
        m.call(b, bar, vec![op80, m_tgsm]);
        m.call(b, bar, vec![op80, m_tgsm]);
        // Stronger barrier after weaker -> kept, then weaker after stronger -> dropped.
        m.call(b, bar, vec![op80, m_all]);
        m.call(b, bar, vec![op80, m_tgsm]);
        // Intervening store resets barrier state -> next barrier kept.
        m.call(b, writes, vec![zero, one]);
        m.call(b, bar, vec![op80, m_tgsm]);
        m.terminate(b, Term::Ret);

        m.optimise(LOADS | DEAD);
        let bars: Vec<u64> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.barrier" => {
                    m.int_k(args[1]).map(|k| k.1)
                }
                _ => None,
            })
            .collect();
        assert_eq!(bars, [9, 11, 9]);
        m.write();
    }

    /// [`LICM`]: what a loop computes from values made above it leaves the
    /// loop, onto a block of its own where the way in is conditional; what
    /// may trap, reads memory or depends on the lanes stays.
    #[test]
    fn licm_hoists_pure_invariants_splits_cond_entry_and_respects_traps() {
        let inst_id = |v: V| match v {
            V::Inst(i) => i,
            _ => unreachable!(),
        };
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let size = k.m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
        let deriv = k.m.function("dx.op.derivCoarseX.i32", fty, Some(Attr::ReadNone), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, km1) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(u32::MAX));
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        let d = k.m.call(k.b, inp, vec![k1, k1]); // may be 0
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        // Invariant and safe: these leave the loop.
        let inv1 = k.m.bin(head, Bin::Mul, a, k3);
        let inv2 = k.m.bin(head, Bin::Add, inv1, k7);
        let inv_div_safe = k.m.bin(head, Bin::UDiv, inv2, k3);
        let inv_cb = k.m.call(head, cb, vec![k0, k1]);
        // Invariant operands, and these stay: a divisor that may be 0, a
        // signed division by -1, a read of memory, a size query, a
        // derivative and a wave read.
        let unsafe_udiv = k.m.bin(head, Bin::UDiv, a, d);
        let unsafe_sdiv_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let mem_read = k.m.call(head, k.reads, vec![k0, k1]);
        let size_query = k.m.call(head, size, vec![k0, k1]);
        let slope = k.m.call(head, deriv, vec![a, k1]);
        let lane_op = k.m.call(head, wave, vec![a, k1]);
        let mut sum = acc;
        for v in [inv_div_safe, inv_cb, mem_read, size_query, slope, lane_op, unsafe_udiv, unsafe_sdiv_m1] {
            sum = k.m.bin(head, Bin::Add, sum, v);
        }
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);
        let final_acc = k.m.phi(exit, i32t);
        k.m.set_phi(final_acc, vec![(k0, k.b), (sum, head)]);
        k.m.call(exit, k.writes, vec![k0, final_acc]);
        k.m.terminate(exit, Term::Ret);

        let (mut m, entry) = (k.m, k.b);
        // Not one of the usual passes until a game run has measured it.
        assert_eq!(DEFAULT & LICM, 0);
        assert_eq!(MODULE & LICM, LICM);
        m.optimise(LICM);
        // The conditional edge into the loop has a block of its own.
        let Some(Term::CondBr(_, ph, _)) = m.blocks[entry].term else {
            panic!("the entry still branches two ways");
        };
        assert_ne!(ph, head, "a block before the loop");
        assert!(matches!(m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in [inv1, inv2, inv_div_safe, inv_cb] {
            assert!(m.blocks[ph].body.contains(&inst_id(v)), "{v:?} moves before the loop");
            assert!(!m.blocks[head].body.contains(&inst_id(v)), "{v:?} leaves the loop");
        }
        for v in [unsafe_udiv, unsafe_sdiv_m1, mem_read, size_query, slope, lane_op] {
            assert!(m.blocks[head].body.contains(&inst_id(v)), "{v:?} stays in the loop");
            assert!(!m.blocks[ph].body.contains(&inst_id(v)), "{v:?} is not before the loop");
        }
        // The header's joins name the new block, not the entry.
        for &p in &m.blocks[head].phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else { panic!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        m.write();

        // Invariant in two loops: it leaves both.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        let (outer, inner, outer_latch, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(outer));
        let oi = k.m.phi(outer, i32t);
        k.m.terminate(outer, Term::Br(inner));
        let ii = k.m.phi(inner, i32t);
        let dbl_inv = k.m.bin(inner, Bin::Add, x, k4);
        let use_it = k.m.bin(inner, Bin::Add, dbl_inv, ii);
        k.m.call(inner, k.writes, vec![ii, use_it]);
        let next_ii = k.m.bin(inner, Bin::Add, ii, k1);
        let in_more = k.m.cmp(inner, pred::IULT, next_ii, k4);
        k.m.terminate(inner, Term::CondBr(in_more, inner, outer_latch));
        k.m.set_phi(ii, vec![(k0, outer), (next_ii, inner)]);
        let next_oi = k.m.bin(outer_latch, Bin::Add, oi, k1);
        let out_more = k.m.cmp(outer_latch, pred::IULT, next_oi, k4);
        k.m.terminate(outer_latch, Term::CondBr(out_more, outer, exit));
        k.m.set_phi(oi, vec![(k0, k.b), (next_oi, outer_latch)]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(LICM);
        assert!(k.m.blocks[k.b].body.contains(&inst_id(dbl_inv)), "all the way to the entry");
        assert!(!k.m.blocks[outer].body.contains(&inst_id(dbl_inv)));
        assert!(!k.m.blocks[inner].body.contains(&inst_id(dbl_inv)));
        k.m.write();
    }

    /// [`LICM`]: in a block of the loop not every lane runs, a call that
    /// reads (a constant buffer) stays and plain arithmetic moves; after a
    /// call that may stop a lane, a constant-buffer read in the header stays
    /// too.
    #[test]
    fn licm_keeps_reads_behind_a_branch_or_a_discard_in_the_loop() {
        let inst_id = |v: V| match v {
            V::Inst(i) => i,
            _ => unreachable!(),
        };
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let discard = k.m.function("dx.op.discard", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(5));
        let a = k.m.call(k.b, inp, vec![k0, k0]);
        let (head, side, latch, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let before = k.m.call(head, cb, vec![k0, k0]);
        k.m.call(head, discard, vec![idx, k0]);
        let after = k.m.call(head, cb, vec![k0, k1]);
        let odd = k.m.bin(head, Bin::And, idx, k1);
        let take = k.m.cmp(head, pred::NE, odd, k0);
        k.m.terminate(head, Term::CondBr(take, side, latch));
        let side_cb = k.m.call(side, cb, vec![k1, k1]);
        let side_alu = k.m.bin(side, Bin::Xor, a, k5);
        let both = k.m.bin(side, Bin::Add, side_cb, side_alu);
        k.m.call(side, k.writes, vec![idx, both]);
        k.m.terminate(side, Term::Br(latch));
        let sum = k.m.bin(latch, Bin::Add, before, after);
        k.m.call(latch, k.writes, vec![k0, sum]);
        let next = k.m.bin(latch, Bin::Add, idx, k1);
        let more = k.m.cmp(latch, pred::IULT, next, k5);
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise(LICM);
        let entry = &k.m.blocks[k.b].body;
        assert!(entry.contains(&inst_id(before)), "read by every lane that enters, before the discard");
        assert!(entry.contains(&inst_id(side_alu)), "arithmetic may run ahead of its branch");
        assert!(k.m.blocks[head].body.contains(&inst_id(after)), "a read after the discard stays");
        assert!(k.m.blocks[side].body.contains(&inst_id(side_cb)), "a read behind a branch stays");
        k.m.write();
    }

    #[test]
    fn facts_propagates_i32_equality_into_dominated_branch() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (zero, seven, one) = (m.i32(0), m.i32(7), m.i32(1));
        let x = m.call(b, reads, vec![zero, one]);
        let eq7 = m.cmp(b, pred::EQ, x, seven);
        let (then, other) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(eq7, then, other));
        // Behind `x == 7`: `x + 1` folds directly to `8`.
        let sum = m.bin(then, Bin::Add, x, one);
        m.call(then, writes, vec![sum, zero]);
        m.terminate(then, Term::Ret);
        m.call(other, writes, vec![x, one]);
        m.terminate(other, Term::Ret);

        m.optimise(FOLD | FACTS | DEAD);
        let eight = m.i32(8);
        assert_eq!(stores(&m, then), [[eight, zero]]);
        assert_eq!(stores(&m, other), [[x, one]]);
        m.write();
    }
}
