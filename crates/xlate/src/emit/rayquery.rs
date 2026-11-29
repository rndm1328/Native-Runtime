//! Ported from our own night base (batch-night 35337113 and later, its final state).
//!
//! Native ray tracing in the node test (`VICTORY_NATIVE_RT=1`, [`super::super::native_rt`]):
//! the marker nodes of the images the host writes at a structure's Dest ([`crate::nativert`])
//! answered from the lane's inline `RayQuery` over the host's acceleration structure.
//!
//! The title's traversal loop runs as written and walks the image: R start (trace, advance),
//! a T node (to the candidate's instance record), the instance setup, V_B (to the candidate's
//! triangle node), the accept code, then R next (commit if the title took the candidate,
//! advance). Every host hit is a non-opaque candidate; the title's code decides.
//!
//! ```text
//! kind 5, marked:   R start / R next / T / V_B by the node's kind word
//! kind 0-1, marked: the candidate's [t·s, s, u·s, v·s] (s = ±1 by its winding) or a miss
//! anything else:    the console's test
//! a page without a host copy: a miss
//! ```

use super::intersect::NodeAt;
use super::{Attr, Bin, Lower, Term, V, flags, pred};
use crate::bvh;
use crate::nativert as img;

/// `RAY_FLAG_FORCE_NON_OPAQUE`: every hit goes to the title's accept code.
const FORCE_NON_OPAQUE: u32 = 2;
/// Steps of the table's binary search: up to 2^20 entries.
const SEARCH_STEPS: u32 = 20;

/// Byte of registry entry `at` (16 + 64 * at).
fn l_entry(l: &mut Lower<'_>, block: usize, at: V, k6: V, k16: V) -> V {
    let byte = l.s.m.bin(block, Bin::Shl, at, k6);
    l.s.m.bin(block, Bin::Add, byte, k16)
}

impl Lower<'_> {
    /// The thread's ray query, allocated once in the entry block.
    fn ray_query(&mut self) -> V {
        if let Some(q) = self.s.ray_query {
            return q;
        }
        let entry = self.s.entry;
        // (translator lane) VICTORY_RT_COMMIT: no forced flags; opaque geometry is the hardware's.
        // (lane F) A program whose walks are queries, or with walks in plain form: no forced flags
        // either.
        let flags = if super::super::rt_commit_here() || super::super::rt_query_here() || super::super::rt_plain_here() { 0 } else { FORCE_NON_OPAQUE };
        #[cfg(test)]
        super::super::RQ_ALLOC_FLAGS.set(Some(flags));
        let k = self.s.m.i32(flags);
        let i32t = self.s.t.i32;
        let q = self.s.op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[k]);
        self.s.flags |= flags::RAYTRACING;
        self.s.ray_query = Some(q);
        q
    }

    fn rq_scalar_i32(&mut self, opcode: u32) -> V {
        let (c, q, i32t) = (self.cur, self.ray_query(), self.s.t.i32);
        self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, opcode, &[q])
    }

    fn rq_scalar_f32(&mut self, opcode: u32) -> V {
        let (c, q, f32t) = (self.cur, self.ray_query(), self.s.t.f32);
        self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, opcode, &[q])
    }

    fn rq_proceed(&mut self) -> V {
        let (c, q, i1) = (self.cur, self.ray_query(), self.s.t.i1);
        self.s.op(c, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q])
    }

    /// Four dwords of a raw buffer at byte `byte` (`mask`: which), as integers.
    fn rt_load(&mut self, h: V, byte: V, mask: u8) -> Vec<V> {
        let c = self.cur;
        let (iu, m, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(mask), self.s.m.i32(4));
        let res = self.s.t.res_ret;
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, m, align]);
        (0..mask.count_ones())
            .map(|k| {
                let f = self.s.m.extract(c, r, k);
                self.as_int(f)
            })
            .collect()
    }

    /// The registry entry of the TLAS image at title address `lo`, `hi`
    /// ([`super::super::shader::SLOT_RT_TABLE`]): whether there is one, and its heap index.
    fn rt_lookup(&mut self, lo: V, hi: V) -> (V, V) {
        let (found, e) = self.rt_entry(lo, hi);
        (found, e[2])
    }

    /// The registry entry whose key is `lo`, `hi`: whether there is one, and its dwords 0-5.
    fn rt_entry(&mut self, lo: V, hi: V) -> (V, Vec<V>) {
        let table = self.s.root_srv_handle(super::super::shader::SLOT_RT_TABLE);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let zero = k(self, 0);
        let count = self.rt_load(table, zero, 1)[0];
        let (one, k6, k16) = (k(self, 1), k(self, 6), k(self, 16));
        let entry = |l: &mut Self, at: V| {
            let byte = l.s.m.bin(c, Bin::Shl, at, k6);
            l.s.m.bin(c, Bin::Add, byte, k16)
        };
        // The last entry whose key is not above the address: a loop while the range has more
        // than one entry (at most SEARCH_STEPS rounds for a table of 2^20).
        let (head, body, done) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::Br(head));
        let i32t = self.s.t.i32;
        let (base, n) = (self.s.m.phi(head, i32t), self.s.m.phi(head, i32t));
        let half = self.s.m.bin(head, Bin::LShr, n, one);
        let more = self.s.m.cmp(head, pred::NE, half, zero);
        self.s.m.terminate(head, Term::CondBr(more, body, done));
        let mid = self.s.m.bin(body, Bin::Add, base, half);
        let byte = l_entry(self, body, mid, k6, k16);
        self.cur = body;
        let e = self.rt_load(table, byte, 0b11);
        let below = self.s.m.cmp(body, pred::IULT, e[1], hi);
        let same = self.s.m.cmp(body, pred::EQ, e[1], hi);
        let le = self.s.m.cmp(body, pred::IULE, e[0], lo);
        let same = self.s.m.bin(body, Bin::And, same, le);
        let le = self.s.m.bin(body, Bin::Or, below, same);
        let next_base = self.s.m.select(body, le, mid, base);
        let next_n = self.s.m.bin(body, Bin::Sub, n, half);
        self.s.m.terminate(body, Term::Br(head));
        self.s.m.set_phi(base, vec![(zero, c), (next_base, body)]);
        self.s.m.set_phi(n, vec![(count, c), (next_n, body)]);
        self.cur = done;
        let c = done;
        let _ = (entry, SEARCH_STEPS);
        let byte = l_entry(self, c, base, k6, k16);
        let mut e = self.rt_load(table, byte, 0b1111);
        let k16 = k(self, 16);
        let byte = self.s.m.bin(c, Bin::Add, byte, k16);
        e.extend(self.rt_load(table, byte, 0b11));
        let any = self.s.m.cmp(c, pred::NE, count, zero);
        let lo_eq = self.s.m.cmp(c, pred::EQ, e[0], lo);
        let hi_eq = self.s.m.cmp(c, pred::EQ, e[1], hi);
        let found = self.s.m.bin(c, Bin::And, any, lo_eq);
        let found = self.s.m.bin(c, Bin::And, found, hi_eq);
        (found, e)
    }

    /// Verify mode's instructions (`crate::rtverify`): `victory_rt_redirect` gives a
    /// descriptor's dwords 0-1 the address of the image the registry names for its structure
    /// (and 1 if there is one); `victory_rt_check` counts a ray, and whether the copy's
    /// committed distance and hit differ from the original's, into the fault buffer.
    pub(super) fn rt_pseudo(&mut self, inst: &super::Inst, b: usize, i: usize) -> Result<(), super::Why> {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::Reg;
        let Fields::Image { data, addr, .. } = &inst.fields else { unreachable!() };
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a verify instruction's result");
        };
        let mut x = Vec::new();
        for a in addr {
            let Operand::Vector { reg, .. } = *a else {
                return Err("a verify instruction's operands");
            };
            let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let guard = self.guard(b, i)?;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let gate = self.begin_guarded(guard);
        let zero = k(self, 0);
        if inst.name() == "victory_rt_redirect" {
            let c = self.cur;
            // The descriptor load the redirect follows is the structure view's table entry, whose
            // dwords the host gives as the view's title address itself: dword 0 its low 32 bits,
            // dword 1 its bits from 32 up (`Lower::view_address`, `USER_VIEW_ADDRESS`; the title
            // masks dword 0's low byte and keeps dword 1's, 40 bits). Not the node test's
            // descriptor, which holds address >> 8 (`crate::bvh`): reading it that way (109b7a63)
            // made every key wrong, and run153d found no image. Run142d's check mode, with this
            // form, counted 4,000-8,000 rays a line, each one whose redirect found an image.
            let (low_byte, high_byte) = (k(self, 0xFF), k(self, 0xFFFF_FF00));
            let lo = self.s.m.bin(c, Bin::And, x[0], high_byte);
            let hi = self.s.m.bin(c, Bin::And, x[1], low_byte);
            let (found, e) = self.rt_entry(lo, hi);
            let c = self.cur;
            // The image's address back into the descriptor, the other bits kept.
            let keep0 = self.s.m.bin(c, Bin::And, x[0], low_byte);
            let new0 = self.s.m.bin(c, Bin::And, e[4], high_byte);
            let new0 = self.s.m.bin(c, Bin::Or, new0, keep0);
            let keep1 = self.s.m.bin(c, Bin::And, x[1], high_byte);
            let new1 = self.s.m.bin(c, Bin::And, e[5], low_byte);
            let new1 = self.s.m.bin(c, Bin::Or, new1, keep1);
            let out0 = self.s.m.select(c, found, new0, x[0]);
            let out1 = self.s.m.select(c, found, new1, x[1]);
            let i32t = self.s.t.i32;
            let flag = self.s.m.cast(c, super::Cast::ZExt, found, i32t);
            let yes = self.s.m.bool(true);
            let missed = self.s.m.bin(c, Bin::Xor, found, yes);
            self.rt_count_lanes(super::super::shader::RT_COUNT_REDIRECTED, found);
            self.rt_count_lanes(super::super::shader::RT_COUNT_NOT_REDIRECTED, missed);
            if super::super::native_rt_count() {
                // The key it looked for, where none was found (the last lane's wins).
                let c = self.cur;
                let (keep, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(c, Term::CondBr(missed, keep, done));
                let h = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
                let iu = self.s.m.undef(i32t);
                for (n, v) in [lo, hi].into_iter().enumerate() {
                    let at = k(self, 4 * (super::super::shader::RT_REDIRECT_MISS + n as u32));
                    // atomicBinOp: Exchange (8).
                    let xchg = k(self, 8);
                    self.s.op(keep, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, xchg, at, iu, iu, v]);
                }
                self.s.m.terminate(keep, Term::Br(done));
                self.cur = done;
            }
            let r = self.end_guarded(gate, &[(out0, zero), (out1, zero), (flag, zero)]);
            for (n, &v) in r.iter().enumerate() {
                self.write(inst, Reg::V(dst + n as u8), v, guard);
            }
            return Ok(());
        }
        // (translator lane) VICTORY_RT_COMMIT: the walk's trace at its entry
        // (`crate::rtverify::trace_stubs`): [node, node', descriptor 0-1, origin, direction, tmin,
        // extent, mask << 24]. Traced whenever its image is found; a ray the host cannot trace
        // gets one that meets nothing, so the walk's R start only ever Proceeds a traced query.
        if inst.name() == "victory_rt_trace" {
            let wide = matches!(*data, Operand::Vector { dwords: 2, .. });
            let (low, high) = self.bvh_address(x[2], x[3], x[0], wide.then(|| x[1]));
            let c = self.cur;
            let k128 = k(self, 128);
            let base_low = self.s.m.bin(c, Bin::Sub, low, k128);
            let borrow = self.s.m.cmp(c, pred::IULT, low, k128);
            let i32t = self.s.t.i32;
            let borrow = self.s.m.cast(c, super::Cast::ZExt, borrow, i32t);
            let base_high = self.s.m.bin(c, Bin::Sub, high, borrow);
            let (found, heap) = self.rt_lookup(base_low, base_high);
            let c = self.cur;
            let f: Vec<V> = x[4..12].iter().map(|&v| self.as_float(v)).collect();
            let (finite, abs_mask) = (k(self, 0x7F80_0000), k(self, 0x7FFF_FFFF));
            let mut ok = self.s.m.bool(true);
            let mut moving = self.s.m.bool(false);
            for (n, &bits) in x[4..10].iter().enumerate() {
                let abs = self.s.m.bin(c, Bin::And, bits, abs_mask);
                let fin = self.s.m.cmp(c, pred::IULT, abs, finite);
                ok = self.s.m.bin(c, Bin::And, ok, fin);
                if n >= 3 {
                    let nz = self.s.m.cmp(c, pred::NE, abs, zero);
                    moving = self.s.m.bin(c, Bin::Or, moving, nz);
                }
            }
            let fzero = self.s.m.f32(0);
            let (tmin, extent) = (f[6], f[7]);
            let a = self.s.m.cmp(c, pred::OGE, tmin, fzero);
            let b = self.s.m.cmp(c, pred::OLE, tmin, extent);
            ok = self.s.m.bin(c, Bin::And, ok, moving);
            ok = self.s.m.bin(c, Bin::And, ok, a);
            ok = self.s.m.bin(c, Bin::And, ok, b);
            let (trace, done) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(found, trace, done));
            self.cur = trace;
            let q = self.ray_query();
            let h = self.s.heap_handle(trace, heap, false, true, (16, 0));
            let (k24, fone) = (k(self, 24), self.s.m.f32(1f32.to_bits()));
            let mask = self.s.m.bin(trace, Bin::LShr, x[12], k24);
            let sel = |l: &mut Self, v: V, none: V| l.s.m.select(trace, ok, v, none);
            let mask = sel(self, mask, zero);
            let o: Vec<V> = (0..3).map(|n| sel(self, f[n], fzero)).collect();
            let d: Vec<V> = (0..3).map(|n| sel(self, f[3 + n], if n == 2 { fone } else { fzero })).collect();
            let (t0, t1) = (sel(self, tmin, fzero), sel(self, extent, fzero));
            let void = self.s.t.void;
            self.s.op(
                trace,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void,
                179,
                &[q, h, zero, mask, o[0], o[1], o[2], t0, d[0], d[1], d[2], t1],
            );
            self.rt_count(super::super::shader::RT_COUNT_TRACES);
            let end = self.cur;
            self.s.m.terminate(end, Term::Br(done));
            self.cur = done;
            let flag = self.s.m.cast(done, super::Cast::ZExt, found, i32t);
            let mut outs = vec![(flag, zero)];
            if wide {
                outs.push((zero, zero));
            }
            let r = self.end_guarded(gate, &outs);
            for (n, &v) in r.iter().enumerate() {
                self.write(inst, Reg::V(dst + n as u8), v, guard);
            }
            return Ok(());
        }
        // (lane F) The plain form (`crate::rtplain`).
        if let Some(out) = self.rt_plain(inst.name(), &x)? {
            let defaults: Vec<(V, V)> = out.iter().map(|&v| (v, zero)).collect();
            let r = self.end_guarded(gate, &defaults);
            for (n, &v) in r.iter().enumerate() {
                self.write(inst, Reg::V(dst + n as u8), v, guard);
            }
            return Ok(());
        }
        // (lane F) The whole walk as one query (`crate::rtverify::query_stubs`): [structure
        // address 0-1, origin, direction, tmin, extent, mask << 24 | ray flags, far, kind] ->
        // [the committed distance (the extent on a miss), hit (1/0), far, kind (the committed
        // triangle's hit kind, 0xFE facing the ray, 0xFF facing away; the kind in on a miss)].
        // Opaque triangles commit as
        // the hardware's; a non-opaque one facing the ray is not committed and its distance goes
        // to far (the nearest such), one facing away is committed.
        if inst.name() == "victory_rt_query" {
            let c = self.cur;
            let (low_byte, high_byte) = (k(self, 0xFF), k(self, 0xFFFF_FF00));
            let lo = self.s.m.bin(c, Bin::And, x[0], high_byte);
            let hi = self.s.m.bin(c, Bin::And, x[1], low_byte);
            let (found, heap) = self.rt_lookup(lo, hi);
            let c = self.cur;
            let f: Vec<V> = x[2..12].iter().map(|&v| self.as_float(v)).collect();
            let (extent, far_in) = (f[7], f[9]);
            let i32t = self.s.t.i32;
            let (f32t, i1, void) = (self.s.t.f32, self.s.t.i1, self.s.t.void);
            let (trace, done) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(found, trace, done));
            self.cur = trace;
            let q = self.ray_query();
            let h = self.s.heap_handle(trace, heap, false, true, (16, 0));
            let k24 = k(self, 24);
            let mask = self.s.m.bin(trace, Bin::LShr, x[10], k24);
            let rflags = self.s.m.bin(trace, Bin::And, x[10], low_byte);
            self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &[q, h, rflags, mask, f[0], f[1], f[2], f[6], f[3], f[4], f[5], extent]);
            self.rt_count(super::super::shader::RT_COUNT_TRACES);
            let trace_end = self.cur;
            let (head, body, commit, cont, after) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(trace_end, Term::Br(head));
            let far = self.s.m.phi(head, f32t);
            let more = self.s.op(head, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
            self.s.m.terminate(head, Term::CondBr(more, body, after));
            let front = self.s.op(body, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[q]);
            let t = self.s.op(body, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[q]);
            let nearer = self.s.m.cmp(body, pred::OLT, t, far);
            let keep = self.s.m.bin(body, Bin::And, front, nearer);
            let next_far = self.s.m.select(body, keep, t, far);
            self.s.m.terminate(body, Term::CondBr(front, cont, commit));
            self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[q]);
            self.s.m.terminate(commit, Term::Br(cont));
            self.s.m.terminate(cont, Term::Br(head));
            self.s.m.set_phi(far, vec![(far_in, trace_end), (next_far, cont)]);
            let status = self.s.op(after, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[q]);
            let one = k(self, 1);
            let hit = self.s.m.cmp(after, pred::EQ, status, one);
            let ct = self.s.op(after, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[q]);
            let t_out = self.s.m.select(after, hit, ct, extent);
            let facing = self.s.op(after, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[q]);
            let (fe, ff) = (k(self, 0xFE), k(self, 0xFF));
            let kind = self.s.m.select(after, facing, fe, ff);
            let kind = self.s.m.select(after, hit, kind, x[12]);
            let hit = self.s.m.cast(after, super::Cast::ZExt, hit, i32t);
            self.s.m.terminate(after, Term::Br(done));
            self.cur = done;
            let mut out = Vec::new();
            for (inside, outside) in [(t_out, extent), (far, far_in)] {
                let v = self.s.m.phi(done, f32t);
                self.s.m.set_phi(v, vec![(inside, after), (outside, c)]);
                out.push(v);
            }
            let h = self.s.m.phi(done, i32t);
            self.s.m.set_phi(h, vec![(hit, after), (zero, c)]);
            let kd = self.s.m.phi(done, i32t);
            self.s.m.set_phi(kd, vec![(kind, after), (x[12], c)]);
            let (t_bits, far_bits) = (self.as_int(out[0]), self.as_int(out[1]));
            let r = self.end_guarded(gate, &[(t_bits, zero), (h, zero), (far_bits, zero), (kd, zero)]);
            for (n, &v) in r.iter().enumerate() {
                self.write(inst, Reg::V(dst + n as u8), v, guard);
            }
            return Ok(());
        }
        // victory_rt_check [t copy, t original, id copy, id original, found]
        let c = self.cur;
        let (tc, to) = (self.as_float(x[0]), self.as_float(x[1]));
        let diff = self.s.m.bin(c, Bin::Sub, tc, to);
        let diff = self.unary(6, diff);
        let size = self.unary(6, to);
        let one = self.s.m.f32(1f32.to_bits());
        let size = self.binary(35, size, one);
        let tol = self.s.m.f32(1e-3f32.to_bits());
        let tol = self.s.m.bin(c, Bin::Mul, size, tol);
        // (NaN on either side: a mismatch.)
        let close = self.s.m.cmp(c, pred::OLE, diff, tol);
        let same_bits = self.s.m.cmp(c, pred::EQ, x[0], x[1]);
        let t_same = self.s.m.bin(c, Bin::Or, close, same_bits);
        let (z, ones) = (k(self, 0), k(self, 0xFFFF_FFFF));
        let hit = |l: &mut Self, v: V| {
            let a = l.s.m.cmp(c, pred::NE, v, z);
            let b = l.s.m.cmp(c, pred::NE, v, ones);
            l.s.m.bin(c, Bin::And, a, b)
        };
        let (hc, ho) = (hit(self, x[2]), hit(self, x[3]));
        let hit_same = self.s.m.cmp(c, pred::EQ, hc, ho);
        let found = self.s.m.cmp(c, pred::NE, x[4], z);
        // By program (`RT_VERIFY_BY_PROGRAM`): the kinds of difference, decided before the branch.
        let by_program = super::super::verify_index().map(|i| {
            let k1 = self.s.m.f32(1e-2f32.to_bits());
            let tol1 = self.s.m.bin(c, Bin::Mul, size, k1);
            let near = self.s.m.cmp(c, pred::OLE, diff, tol1);
            let nearer = self.s.m.cmp(c, pred::OLT, tc, to);
            let t = self.s.m.bool(true);
            let tdiff = self.s.m.bin(c, Bin::Xor, t_same, t);
            let (nc, no) = (self.s.m.bin(c, Bin::Xor, hc, t), self.s.m.bin(c, Bin::Xor, ho, t));
            let both = self.s.m.bin(c, Bin::And, hc, ho);
            let neither = self.s.m.bin(c, Bin::And, nc, no);
            let both_diff = self.s.m.bin(c, Bin::And, both, tdiff);
            let far = self.s.m.bin(c, Bin::Xor, near, t);
            let kinds = [
                t,
                self.s.m.bin(c, Bin::And, both_diff, near),
                self.s.m.bin(c, Bin::And, both_diff, far),
                self.s.m.bin(c, Bin::And, both_diff, nearer),
                self.s.m.bin(c, Bin::And, neither, tdiff),
                self.s.m.bin(c, Bin::And, ho, nc),
                self.s.m.bin(c, Bin::And, hc, no),
            ];
            (super::super::shader::RT_VERIFY_BY_PROGRAM + i * super::super::shader::RT_VERIFY_EACH, kinds)
        });
        let (count, done) = (self.s.m.new_block(), self.s.m.new_block());
        let missing = if by_program.is_some() { self.s.m.new_block() } else { done };
        self.s.m.terminate(c, Term::CondBr(found, count, missing));
        let h = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        if let Some((base, _)) = by_program {
            // No image in the registry: not compared, counted.
            let at = k(self, 4 * (base + 7));
            let one = k(self, 1);
            self.s.op(missing, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, one]);
            self.s.m.terminate(missing, Term::Br(done));
        }
        self.cur = count;
        if let Some((base, kinds)) = by_program {
            for (n, kind) in kinds.into_iter().enumerate() {
                let add = self.s.m.cast(count, super::Cast::ZExt, kind, i32t);
                let at = k(self, 4 * (base + n as u32));
                self.s.op(count, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
            }
        }
        let t = self.s.m.bool(true);
        for (place, bad) in [
            (super::super::shader::RT_VERIFY_RAYS, None),
            (super::super::shader::RT_VERIFY_T, Some(t_same)),
            (super::super::shader::RT_VERIFY_HIT, Some(hit_same)),
        ] {
            let add = match bad {
                None => k(self, 1),
                Some(same) => {
                    let differs = self.s.m.bin(count, Bin::Xor, same, t);
                    self.s.m.cast(count, super::Cast::ZExt, differs, i32t)
                }
            };
            let at = k(self, 4 * place);
            self.s.op(count, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
        }
        self.s.m.terminate(count, Term::Br(done));
        self.cur = done;
        let r = self.end_guarded(gate, &[(zero, zero)]);
        self.write(inst, Reg::V(dst), r[0], guard);
        Ok(())
    }

    /// With [`super::super::native_rt_count`]: the lanes here added to fault-buffer dword
    /// `place`, one atomic per wave (its first lane, with the ballot's count).
    fn rt_count(&mut self, place: u32) {
        let t = self.s.m.bool(true);
        self.rt_count_lanes(place, t);
    }

    /// [`Self::rt_count`] of the lanes where `pred` holds.
    fn rt_count_lanes(&mut self, place: u32, pred: V) {
        if !super::super::native_rt_count() {
            return;
        }
        let c = self.cur;
        let (i32t, i1t) = (self.s.t.i32, self.s.t.i1);
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[pred]);
        let mut n = None;
        for k in 0..4 {
            let w = self.s.m.extract(c, ballot, k);
            let bits = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[w]);
            n = Some(match n {
                None => bits,
                Some(a) => self.s.m.bin(c, Bin::Add, a, bits),
            });
        }
        let first = self.s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        let (add, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(first, add, done));
        let h = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
        let (zero, at, iu) = (self.s.m.i32(0), self.s.m.i32(4 * place), self.s.m.undef(i32t));
        self.s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, n.unwrap()]);
        self.s.m.terminate(add, Term::Br(done));
        self.s.flags |= flags::WAVE_OPS;
        self.cur = done;
    }

    /// Whether the 64 KiB page of title address `lo`, `hi` has no host copy (the directory's
    /// entry reads 0, [`Self::memory`]).
    fn rt_page_missing(&mut self, lo: V, hi: V) -> V {
        #[cfg(test)]
        if super::intersect::TEST_MEMORY.get().is_some() {
            return self.s.m.bool(false);
        }
        use super::super::shader::{MEMORY_PAGES, SLOT_MEMORY};
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8, k3) = (k(self, 16), k(self, 0xFF), k(self, 3));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        let last = k(self, MEMORY_PAGES - 1);
        let page = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, super::Tag::Clamp);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let copy = self.rt_load(directory, at, 1)[0];
        let zero = k(self, 0);
        self.s.m.cmp(c, pred::EQ, copy, zero)
    }

    /// The node test with native ray tracing: marked nodes from the ray query, the rest the
    /// console's test ([`Self::bvh_console`]). Starts in the current block (under the
    /// instruction's lane guard) and leaves `self.cur` at the block it ends in.
    /// `offset`: the instruction's, by which the site finder's levels are looked up.
    pub(super) fn rt_node(&mut self, at: NodeAt, pointer: V, ray: &super::intersect::Ray, sort: bool, offset: usize) -> [V; 4] {
        let NodeAt::Memory { low, high, .. } = at else {
            return self.bvh_console(at, pointer, ray, sort);
        };
        let head = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k4, k5, k6, k7, zero) = (k(self, 4), k(self, 5), k(self, 6), k(self, 7), k(self, 0));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let missing = self.rt_page_missing(low, high);
        let is5 = self.s.m.cmp(head, pred::EQ, kind, k5);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (b5, not5, bt, j0) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(head, Term::CondBr(is5, b5, not5));
        self.s.m.terminate(not5, Term::CondBr(is_triangle, bt, j0));
        let marked = |l: &mut Self, w: &[V]| {
            let c = l.cur;
            let (m0, m1) = (l.s.m.i32(img::MARKER[0]), l.s.m.i32(img::MARKER[1]));
            let a = l.s.m.cmp(c, pred::EQ, w[0], m0);
            let b = l.s.m.cmp(c, pred::EQ, w[1], m1);
            l.s.m.bin(c, Bin::And, a, b)
        };
        self.cur = b5;
        let w5 = self.bvh_node_words(at, None, img::BOX_MARKER_AT, 4);
        let marked5 = marked(self, &w5);
        let b5_end = self.cur;
        self.s.m.terminate(b5_end, Term::Br(j0));
        self.cur = bt;
        let wt = self.bvh_node_words(at, None, img::TRIANGLE_MARKER_AT, 2);
        let marked_t = marked(self, &wt);
        let bt_end = self.cur;
        self.s.m.terminate(bt_end, Term::Br(j0));
        self.cur = j0;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let no = self.s.m.bool(false);
        let is_marked = self.s.m.phi(j0, i1);
        self.s
            .m
            .set_phi(is_marked, vec![(marked5, b5_end), (marked_t, bt_end), (no, not5)]);
        let kind_word = self.s.m.phi(j0, i32t);
        self.s.m.set_phi(kind_word, vec![(w5[2], b5_end), (zero, bt_end), (zero, not5)]);
        let param = self.s.m.phi(j0, i32t);
        self.s.m.set_phi(param, vec![(w5[3], b5_end), (zero, bt_end), (zero, not5)]);
        let (bv, bc, j1) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(j0, Term::CondBr(is_marked, bv, bc));
        self.cur = bc;
        self.rt_count(super::super::shader::RT_COUNT_CONSOLE);
        let console = self.bvh_console(at, pointer, ray, sort);
        let bc_end = self.cur;
        self.s.m.terminate(bc_end, Term::Br(j1));
        self.cur = bv;
        self.rt_count(super::super::shader::RT_COUNT_NATIVE);
        let level = self.rt_level(offset);
        let mask = self.rt_mask(offset);
        let native = self.rt_marked(at, low, high, kind, kind_word, param, ray, level, mask);
        let bv_end = self.cur;
        self.s.m.terminate(bv_end, Term::Br(j1));
        self.cur = j1;
        let none = self.s.m.i32(bvh::NONE);
        let miss = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        std::array::from_fn(|n| {
            let phi = self.s.m.phi(j1, i32t);
            self.s.m.set_phi(phi, vec![(console[n], bc_end), (native[n], bv_end)]);
            // A page without a copy: a miss (upstream #2853), whatever its zeros say.
            let lost = self.s.m.select(j1, is_box, none, miss[n]);
            self.s.m.select(j1, missing, lost, phi)
        })
    }

    /// Which marked nodes the node test at `offset` can meet ([`crate::rtsites`]): 1 shape B's
    /// top level (R start, R next, T nodes), 2 its per-lane level (V_B, triangles), 0 any (shape
    /// A, and tests the finder does not place). Fewer kinds make less code for the driver.
    fn rt_level(&mut self, offset: usize) -> u8 {
        if self.rt_levels.is_none() {
            let mut levels = std::collections::HashMap::new();
            if let Ok(sites) = crate::rtsites::find(&self.x.native.code, self.x.native.wave64) {
                for site in sites.iter().filter(|s| s.shape == crate::rtsites::Shape::B) {
                    let (lo, hi) = site.lane_loop;
                    for &t in &site.tests {
                        levels.insert(t, if (lo..=hi).contains(&t) { 2 } else { 1 });
                    }
                }
            }
            self.rt_levels = Some(levels);
        }
        self.rt_levels.as_ref().and_then(|l| l.get(&offset).copied()).unwrap_or(0)
    }

    /// The instance inclusion mask of the trace a node test at `offset` starts: with
    /// [`super::super::rt_mask`], the mask the traversal's own code tests every instance record
    /// against ([`crate::rtsites::Mask::Literal`]). The title goes into an instance only if
    /// `(record+48 & mask << 24) != 0`, and the host's instance desc holds that same dword
    /// (`InstanceID:24, InstanceMask:8`: `victory-gpu` `nativert.rs` `REWRITE` writes the
    /// title's desc dword 12 into both), so the host leaves out exactly the instances whose
    /// candidates the title's code never takes. Otherwise (no proof: another form of test, an
    /// SGPR, none found, a test shared by traversals of different masks) 0xFF, every instance.
    fn rt_mask(&mut self, offset: usize) -> u8 {
        if !super::super::rt_mask() && !super::super::rt_commit_here() {
            return 0xFF;
        }
        #[cfg(test)]
        if let Some(m) = super::super::TEST_RT_MASK_ALL.get() {
            return m;
        }
        if self.rt_masks.is_none() {
            let mut masks = std::collections::HashMap::new();
            if let Ok(sites) = crate::rtsites::find(&self.x.native.code, self.x.native.wave64) {
                for site in &sites {
                    let m = match site.mask {
                        crate::rtsites::Mask::Literal(m) => m,
                        _ => 0xFF,
                    };
                    for &t in &site.tests {
                        let e = masks.entry(t).or_insert(m);
                        if *e != m {
                            *e = 0xFF;
                        }
                    }
                }
            }
            self.rt_masks = Some(masks);
        }
        self.rt_masks.as_ref().and_then(|m| m.get(&offset).copied()).unwrap_or(0xFF)
    }

    /// A marked node's result (`kind`: the pointer's low bits; `kind_word`, `param`: a box
    /// node's words 120 and 124; `level`: [`Self::rt_level`]; `mask`: [`Self::rt_mask`]).
    #[allow(clippy::too_many_arguments)]
    fn rt_marked(
        &mut self,
        at: NodeAt,
        low: V,
        high: V,
        kind: V,
        kind_word: V,
        param: V,
        ray: &super::intersect::Ray,
        level: u8,
        mask: u8,
    ) -> [V; 4] {
        let head = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k4, kff) = (k(self, 4), k(self, 0xFF));
        let none = k(self, bvh::NONE);
        let vk = self.s.m.bin(head, Bin::And, kind_word, kff);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (top, lane) = (level != 2, level != 1);
        let b_none = self.s.m.new_block();
        let join = self.s.m.new_block();
        // Dispatch: triangle, then the box kinds in turn (those of the test's level).
        let mut from = head;
        let mut next_test = |l: &mut Self, cond: V| {
            let (yes, no) = (l.s.m.new_block(), l.s.m.new_block());
            l.s.m.terminate(from, Term::CondBr(cond, yes, no));
            from = no;
            yes
        };
        let mut arms: Vec<([V; 4], usize)> = Vec::new();
        let is_kind = |l: &mut Self, want: u32| {
            let w = l.s.m.i32(want);
            l.s.m.cmp(head, pred::EQ, vk, w)
        };
        if lane {
            let b = next_test(self, is_triangle);
            self.cur = b;
            let r = self.rt_triangle(kind);
            arms.push((r, self.cur));
        }
        if top {
            let (is_start, is_next) = (is_kind(self, img::KIND_START), is_kind(self, img::KIND_NEXT));
            let root = self.s.m.bin(head, Bin::Or, is_start, is_next);
            let b = next_test(self, root);
            self.cur = b;
            let r = self.rt_root(at, low, high, ray, is_start, mask);
            arms.push((r, self.cur));
            let is = is_kind(self, img::KIND_RANGE);
            let b = next_test(self, is);
            self.cur = b;
            let r = self.rt_range(at, kind_word, param);
            arms.push((r, self.cur));
        }
        if lane {
            let is = is_kind(self, img::KIND_BLAS);
            let b = next_test(self, is);
            self.cur = b;
            let r = self.rt_blas(low, high, param);
            arms.push((r, self.cur));
        }
        self.s.m.terminate(from, Term::Br(b_none));
        arms.push(([none; 4], b_none));
        for &(_, end) in &arms {
            self.s.m.terminate(end, Term::Br(join));
        }
        self.cur = join;
        let i32t = self.s.t.i32;
        std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(phi, arms.iter().map(|(r, end)| (r[n], *end)).collect());
            phi
        })
    }

    /// `[child 0, child 1, none, none]` if `going`, else all none (R start, R next).
    fn rt_children(&mut self, at: NodeAt, going: V) -> [V; 4] {
        let ch = self.bvh_node_words(at, None, 0, 2);
        let c = self.cur;
        let none = self.s.m.i32(bvh::NONE);
        [
            self.s.m.select(c, going, ch[0], none),
            self.s.m.select(c, going, ch[1], none),
            none,
            none,
        ]
    }

    /// R start and R next, with one `Proceed` between them (less code for the driver): R start
    /// traces over the TLAS the registry names for the image (the node's address less 128); R
    /// next commits the last candidate if the title's committed distance (the test's extent)
    /// came down to it. Then the next candidate.
    fn rt_root(&mut self, at: NodeAt, low: V, high: V, ray: &super::intersect::Ray, is_start: V, mask: u8) -> [V; 4] {
        let head = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (start, next, go) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(is_start, start, next));
        let i1 = self.s.t.i1;
        let void = self.s.t.void;
        let q = self.ray_query();
        // R start.
        self.cur = start;
        let c = start;
        let (k128, zero) = (k(self, 128), k(self, 0));
        let base_low = self.s.m.bin(c, Bin::Sub, low, k128);
        let borrow = self.s.m.cmp(c, pred::IULT, low, k128);
        let i32t = self.s.t.i32;
        let borrow = self.s.m.cast(c, super::Cast::ZExt, borrow, i32t);
        let base_high = self.s.m.bin(c, Bin::Sub, high, borrow);
        let (found, heap) = self.rt_lookup(base_low, base_high);
        // A ray the host cannot trace (upstream #2311): no trace, no children.
        let c = self.cur;
        let finite = k(self, 0x7F80_0000);
        let abs_mask = k(self, 0x7FFF_FFFF);
        let mut ok = found;
        let mut moving = self.s.m.bool(false);
        for (n, &f) in ray.origin.iter().chain(&ray.direction).enumerate() {
            let bits = self.as_int(f);
            let abs = self.s.m.bin(c, Bin::And, bits, abs_mask);
            let fin = self.s.m.cmp(c, pred::IULT, abs, finite);
            ok = self.s.m.bin(c, Bin::And, ok, fin);
            if n >= 3 {
                let nz = self.s.m.cmp(c, pred::NE, abs, zero);
                moving = self.s.m.bin(c, Bin::Or, moving, nz);
            }
        }
        let fzero = self.s.m.f32(0);
        let ahead = self.s.m.cmp(c, pred::OGE, ray.extent, fzero);
        ok = self.s.m.bin(c, Bin::And, ok, moving);
        ok = self.s.m.bin(c, Bin::And, ok, ahead);
        let trace = self.s.m.new_block();
        let commit_mode = super::super::rt_commit_here();
        let mask = if commit_mode {
            // (translator lane) VICTORY_RT_COMMIT: the walk's entry traced this query whenever
            // the image is found (`victory_rt_trace`); R start only Proceeds it.
            self.s.m.terminate(c, Term::CondBr(found, trace, go));
            self.cur = trace;
            k(self, u32::from(mask))
        } else {
            self.s.m.terminate(c, Term::CondBr(ok, trace, go));
            let h = self.s.heap_handle(trace, heap, false, true, (16, 0));
            let mask = k(self, u32::from(mask));
            let [ox, oy, oz] = ray.origin;
            let [dx, dy, dz] = ray.direction;
            // (lane F) Beside plain-form walks the query has no forced flags: the image form's
            // every hit goes to the title's code by its trace's own.
            let flags = if super::super::rt_plain_here() { k(self, FORCE_NON_OPAQUE) } else { zero };
            self.s.op(
                trace,
                "rayQuery_TraceRayInline",
                Attr::NoUnwind,
                void,
                179,
                &[q, h, flags, mask, ox, oy, oz, fzero, dx, dy, dz, ray.extent],
            );
            self.cur = trace;
            self.rt_count(super::super::shader::RT_COUNT_TRACES);
            mask
        };
        let trace = self.cur;
        self.s.m.terminate(trace, Term::Br(go));
        // R next.
        self.cur = next;
        let t = self.rq_scalar_f32(199);
        let took = self.s.m.cmp(next, pred::OLE, ray.extent, t);
        let commit = self.s.m.new_block();
        self.s.m.terminate(next, Term::CondBr(took, commit, go));
        self.s
            .op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[q]);
        self.s.m.terminate(commit, Term::Br(go));
        // Both: the next candidate, unless R start did not trace.
        let (yes, no) = (self.s.m.bool(true), self.s.m.bool(false));
        let traced = self.s.m.phi(go, i1);
        self.s
            .m
            .set_phi(traced, vec![(yes, trace), (no, c), (yes, next), (yes, commit)]);
        let (ask, end) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(go, Term::CondBr(traced, ask, end));
        self.cur = ask;
        let p = self.rq_proceed();
        self.s.m.terminate(ask, Term::Br(end));
        self.cur = end;
        let going = self.s.m.phi(end, i1);
        self.s.m.set_phi(going, vec![(p, ask), (no, go)]);
        let going = if commit_mode { self.rt_show_committed(low, high, ray, is_start, mask, traced, going) } else { going };
        self.rt_children(at, going)
    }

    /// (translator lane) VICTORY_RT_COMMIT: when the query is done (`going` false on a lane that
    /// `traced`) and holds a hit the title never saw (committed by the hardware, opaque: the
    /// title's extent still above it), the same query traced again over that hit's distance
    /// alone, every hit non-opaque, so the hit comes back as a candidate through the title's own
    /// code. Whether the lane goes on.
    #[allow(clippy::too_many_arguments)]
    fn rt_show_committed(&mut self, low: V, high: V, ray: &super::intersect::Ray, is_start: V, mask: V, traced: V, going: V) -> V {
        let q = self.ray_query();
        let (c, i1, i32t, void, f32t) = (self.cur, self.s.t.i1, self.s.t.i32, self.s.t.void, self.s.t.f32);
        let t = self.s.m.bool(true);
        let done = self.s.m.bin(c, Bin::Xor, going, t);
        let done = self.s.m.bin(c, Bin::And, done, traced);
        let (check, again, fin) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(done, check, fin));
        let status = self.s.op(check, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[q]);
        let ct = self.s.op(check, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[q]);
        let zero = self.s.m.i32(0);
        let some = self.s.m.cmp(check, pred::NE, status, zero);
        let unseen = self.s.m.cmp(check, pred::OGT, ray.extent, ct);
        let show = self.s.m.bin(check, Bin::And, some, unseen);
        self.s.m.terminate(check, Term::CondBr(show, again, fin));
        // The image's base: R start is slot 2, R next slot 4 (`img::START_POINTER`, `NEXT_POINTER`).
        let (k128, k256) = (self.s.m.i32(128), self.s.m.i32(256));
        let back = self.s.m.select(again, is_start, k128, k256);
        let base_low = self.s.m.bin(again, Bin::Sub, low, back);
        let borrow = self.s.m.cmp(again, pred::IULT, low, back);
        let borrow = self.s.m.cast(again, super::Cast::ZExt, borrow, i32t);
        let base_high = self.s.m.bin(again, Bin::Sub, high, borrow);
        self.cur = again;
        let (_, heap) = self.rt_lookup(base_low, base_high);
        let b = self.cur;
        let h = self.s.heap_handle(b, heap, false, true, (16, 0));
        let below = self.s.m.f32((1.0f32 - 1.0 / 1_048_576.0).to_bits());
        let above = self.s.m.f32((1.0f32 + 1.0 / 1_048_576.0).to_bits());
        let t0 = self.s.m.bin(b, Bin::Mul, ct, below);
        let t1 = self.s.m.bin(b, Bin::Mul, ct, above);
        let flags = self.s.m.i32(FORCE_NON_OPAQUE);
        let [ox, oy, oz] = ray.origin;
        let [dx, dy, dz] = ray.direction;
        self.s.op(b, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &[q, h, flags, mask, ox, oy, oz, t0, dx, dy, dz, t1]);
        let p = self.rq_proceed();
        let b = self.cur;
        self.s.m.terminate(b, Term::Br(fin));
        self.cur = fin;
        let out = self.s.m.phi(fin, i1);
        self.s.m.set_phi(out, vec![(going, c), (going, check), (p, b)]);
        out
    }

    /// A T node: in slot 0 the child whose instance range holds the candidate's instance.
    fn rt_range(&mut self, at: NodeAt, kind_word: V, lo: V) -> [V; 4] {
        let inst = self.rq_scalar_i32(201);
        let ch = self.bvh_node_words(at, None, 0, 4);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k8, zero, one, k4) = (k(self, 8), k(self, 0), k(self, 1), k(self, 4));
        let none = k(self, bvh::NONE);
        let span = self.s.m.bin(c, Bin::LShr, kind_word, k8);
        let empty = self.s.m.cmp(c, pred::EQ, span, zero);
        let span = self.s.m.select(c, empty, one, span);
        let d = self.s.m.bin(c, Bin::Sub, inst, lo);
        let child = self.s.m.bin(c, Bin::UDiv, d, span);
        let above = self.s.m.cmp(c, pred::IUGE, inst, lo);
        let within = self.s.m.cmp(c, pred::IULT, child, k4);
        let inside = self.s.m.bin(c, Bin::And, above, within);
        let mut pick = ch[3];
        for n in (0..3).rev() {
            let kn = self.s.m.i32(n as u32);
            let is = self.s.m.cmp(c, pred::EQ, child, kn);
            pick = self.s.m.select(c, is, ch[n], pick);
        }
        [self.s.m.select(c, inside, pick, none), none, none, none]
    }

    /// V_B: the candidate's triangle node, through the prefix table `prefix` bytes from it.
    fn rt_blas(&mut self, low: V, high: V, prefix: V) -> [V; 4] {
        let g = self.rq_scalar_i32(203);
        let p = self.rq_scalar_i32(204);
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (one, k2, k3) = (k(self, 1), k(self, 2), k(self, 3));
        let none = k(self, bvh::NONE);
        let g4 = self.s.m.bin(c, Bin::Shl, g, k2);
        let off = self.s.m.bin(c, Bin::Add, prefix, g4);
        let lo = self.s.m.bin(c, Bin::Add, low, off);
        let carry = self.s.m.cmp(c, pred::IULT, lo, low);
        let i32t = self.s.t.i32;
        let carry = self.s.m.cast(c, super::Cast::ZExt, carry, i32t);
        let hi = self.s.m.bin(c, Bin::Add, high, carry);
        let (h, byte, ..) = self.bvh_memory(lo, hi, None);
        let first = self.rt_load(h, byte, 1)[0];
        let c = self.cur;
        // One primitive a node, kind 0 (`img::triangle_pointer`).
        let _ = one;
        let slot = self.s.m.bin(c, Bin::Add, first, p);
        let ptr = self.s.m.bin(c, Bin::Shl, slot, k3);
        [ptr, none, none, none]
    }

    /// A triangle node: the candidate as the console's test returns it (the distance's
    /// numerator, the denominator, I and J over it) with a denominator of ±1 by the winding,
    /// if the node's kind is the candidate's primitive's; else a miss.
    fn rt_triangle(&mut self, kind: V) -> [V; 4] {
        let p = self.rq_scalar_i32(204);
        let t = self.rq_scalar_f32(199);
        let q = self.ray_query();
        let (c, f32t, i1) = (self.cur, self.s.t.f32, self.s.t.i1);
        let (b0, b1) = (self.s.m.i8(0), self.s.m.i8(1));
        let u = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 193, &[q, b0]);
        let v = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, 193, &[q, b1]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[q]);
        // One primitive a node: the candidate's node is triangle 0 of it.
        let _ = p;
        let zero = self.s.m.i32(0);
        let same = self.s.m.cmp(c, pred::EQ, kind, zero);
        let (plus, minus) = (self.s.m.f32(1f32.to_bits()), self.s.m.f32((-1f32).to_bits()));
        let s = self.s.m.select(c, front, plus, minus);
        let out = [
            self.s.m.bin(c, Bin::Mul, t, s),
            s,
            self.s.m.bin(c, Bin::Mul, u, s),
            self.s.m.bin(c, Bin::Mul, v, s),
        ];
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, same, out[n], miss[n]);
            self.as_int(f)
        })
    }

    /// (lane F) The plain form's instructions (`crate::rtplain`), on their operands `x`: their
    /// results, or None for another instruction.
    ///
    /// - `victory_rt_ptrace` [TLAS image base >> 8, origin, direction, tmin, extent, ray flags,
    ///   instance mask] -> 1 if traced (the image in the registry, a ray the host can trace), else 0.
    /// - `victory_rt_pnext` [traced, phase, the title's committed distance] -> the next phase: 0
    ///   a candidate, 1 the query's committed hit when the title's distance is above it (a hit
    ///   the hardware committed alone), 2 done.
    /// - `victory_rt_pinst` [TLAS image base, phase] -> the node pointer of the candidate's (phase
    ///   0) or committed hit's (1) instance record: the image's first record (header +52) plus
    ///   two slots an instance, kind 6.
    /// - `victory_rt_ptri` [BLAS image base, phase] -> its triangle node pointer, through V_B's
    ///   prefix table (`img::triangle_pointer`).
    /// - `victory_rt_ptest` [phase] -> the node test's result for that triangle: [t*s, s, u*s,
    ///   v*s], s = +-1 by its winding (as `rt_triangle`).
    /// - `victory_rt_pcommit` [distance before, after, phase]: commits the candidate if the
    ///   title's committed distance changed on it.
    fn rt_plain(&mut self, name: &str, x: &[V]) -> Result<Option<Vec<V>>, super::Why> {
        if !matches!(name, "victory_rt_ptrace" | "victory_rt_pnext" | "victory_rt_pinst" | "victory_rt_ptri" | "victory_rt_ptest" | "victory_rt_pcommit") {
            return Ok(None);
        }
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (i32t, f32t, i1, void) = (self.s.t.i32, self.s.t.f32, self.s.t.i1, self.s.t.void);
        let q = self.ray_query();
        // The image's address (base << 8) as low and high dwords.
        let address = |l: &mut Self, base: V| {
            let c = l.cur;
            let (k8, k24) = (k(l, 8), k(l, 24));
            (l.s.m.bin(c, Bin::Shl, base, k8), l.s.m.bin(c, Bin::LShr, base, k24))
        };
        let word = |l: &mut Self, lo: V, hi: V| {
            let (h, byte, ..) = l.bvh_memory(lo, hi, None);
            l.rt_load(h, byte, 1)[0]
        };
        Ok(Some(match name {
            "victory_rt_ptrace" => {
                let (lo, hi) = address(self, x[0]);
                let (found, heap) = self.rt_lookup(lo, hi);
                let c = self.cur;
                let f: Vec<V> = x[1..9].iter().map(|&v| self.as_float(v)).collect();
                let (finite, abs_mask, zero) = (k(self, 0x7F80_0000), k(self, 0x7FFF_FFFF), k(self, 0));
                let mut ok = found;
                let mut moving = self.s.m.bool(false);
                for (n, &bits) in x[1..7].iter().enumerate() {
                    let abs = self.s.m.bin(c, Bin::And, bits, abs_mask);
                    let fin = self.s.m.cmp(c, pred::IULT, abs, finite);
                    ok = self.s.m.bin(c, Bin::And, ok, fin);
                    if n >= 3 {
                        let nz = self.s.m.cmp(c, pred::NE, abs, zero);
                        moving = self.s.m.bin(c, Bin::Or, moving, nz);
                    }
                }
                let fzero = self.s.m.f32(0);
                let (tmin, extent) = (f[6], f[7]);
                let a = self.s.m.cmp(c, pred::OGE, tmin, fzero);
                let b = self.s.m.cmp(c, pred::OLE, tmin, extent);
                ok = self.s.m.bin(c, Bin::And, ok, moving);
                ok = self.s.m.bin(c, Bin::And, ok, a);
                ok = self.s.m.bin(c, Bin::And, ok, b);
                let (trace, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(c, Term::CondBr(ok, trace, done));
                let h = self.s.heap_handle(trace, heap, false, true, (16, 0));
                let low_byte = k(self, 0xFF);
                let mask = self.s.m.bin(trace, Bin::And, x[10], low_byte);
                let flags = x[9];
                self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &[q, h, flags, mask, f[0], f[1], f[2], tmin, f[3], f[4], f[5], extent]);
                self.cur = trace;
                self.rt_count(super::super::shader::RT_COUNT_TRACES);
                let end = self.cur;
                self.s.m.terminate(end, Term::Br(done));
                self.cur = done;
                vec![self.s.m.cast(done, super::Cast::ZExt, ok, i32t)]
            }
            "victory_rt_pnext" => {
                let c = self.cur;
                let extent = self.as_float(x[2]);
                let (zero, one, two) = (k(self, 0), k(self, 1), k(self, 2));
                let is0 = self.s.m.cmp(c, pred::EQ, x[1], zero);
                let traced = self.s.m.cmp(c, pred::NE, x[0], zero);
                let go = self.s.m.bin(c, Bin::And, is0, traced);
                let (ask, check, done) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(c, Term::CondBr(go, ask, done));
                let more = self.s.op(ask, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
                self.s.m.terminate(ask, Term::CondBr(more, done, check));
                let status = self.s.op(check, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[q]);
                let ct = self.s.op(check, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[q]);
                let some = self.s.m.cmp(check, pred::NE, status, zero);
                let unseen = self.s.m.cmp(check, pred::OLT, ct, extent);
                let unseen = self.s.m.bin(check, Bin::And, some, unseen);
                let next = self.s.m.select(check, unseen, one, two);
                self.s.m.terminate(check, Term::Br(done));
                self.cur = done;
                let v = self.s.m.phi(done, i32t);
                self.s.m.set_phi(v, vec![(two, c), (zero, ask), (next, check)]);
                vec![v]
            }
            "victory_rt_pinst" => {
                let i = self.rq_pick(x[1], 201, 207, PickKind::I32);
                let (lo, hi) = address(self, x[0]);
                let c = self.cur;
                let k52 = k(self, 52);
                let lo52 = self.s.m.bin(c, Bin::Or, lo, k52);
                let first = word(self, lo52, hi);
                let c = self.cur;
                let (k3, k4, k6) = (k(self, 3), k(self, 4), k(self, 6));
                let slot = self.s.m.bin(c, Bin::LShr, first, k3);
                let i16 = self.s.m.bin(c, Bin::Shl, i, k4);
                let ptr = self.s.m.bin(c, Bin::Add, slot, i16);
                vec![self.s.m.bin(c, Bin::Or, ptr, k6)]
            }
            "victory_rt_ptri" => {
                let g = self.rq_pick(x[1], 203, 209, PickKind::I32);
                let p = self.rq_pick(x[1], 204, 210, PickKind::I32);
                let (lo, hi) = address(self, x[0]);
                let c = self.cur;
                let k124 = k(self, img::BOX_PARAM_AT);
                let at = self.s.m.bin(c, Bin::Or, lo, k124);
                let prefix = word(self, at, hi);
                let c = self.cur;
                let k2 = k(self, 2);
                let g4 = self.s.m.bin(c, Bin::Shl, g, k2);
                let off = self.s.m.bin(c, Bin::Add, prefix, g4);
                let lo2 = self.s.m.bin(c, Bin::Add, lo, off);
                let carry = self.s.m.cmp(c, pred::IULT, lo2, lo);
                let carry = self.s.m.cast(c, super::Cast::ZExt, carry, i32t);
                let hi2 = self.s.m.bin(c, Bin::Add, hi, carry);
                let first = word(self, lo2, hi2);
                let c = self.cur;
                let slot = self.s.m.bin(c, Bin::Add, first, p);
                let k3 = k(self, 3);
                vec![self.s.m.bin(c, Bin::Shl, slot, k3)]
            }
            "victory_rt_ptest" => {
                let t = self.rq_pick(x[0], 199, 200, PickKind::F32);
                let u = self.rq_pick(x[0], 193, 194, PickKind::Bary(0));
                let v = self.rq_pick(x[0], 193, 194, PickKind::Bary(1));
                let front = self.rq_pick(x[0], 191, 192, PickKind::I1);
                let c = self.cur;
                let (plus, minus) = (self.s.m.f32(1f32.to_bits()), self.s.m.f32((-1f32).to_bits()));
                let s = self.s.m.select(c, front, plus, minus);
                let out = [self.s.m.bin(c, Bin::Mul, t, s), s, self.s.m.bin(c, Bin::Mul, u, s), self.s.m.bin(c, Bin::Mul, v, s)];
                out.iter().map(|&f| self.as_int(f)).collect()
            }
            _ => {
                // victory_rt_pcommit
                let c = self.cur;
                let zero = k(self, 0);
                let is0 = self.s.m.cmp(c, pred::EQ, x[2], zero);
                let moved = self.s.m.cmp(c, pred::NE, x[0], x[1]);
                let took = self.s.m.bin(c, Bin::And, is0, moved);
                let (commit, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(c, Term::CondBr(took, commit, done));
                self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[q]);
                self.s.m.terminate(commit, Term::Br(done));
                self.cur = done;
                vec![zero]
            }
        }))
    }

    /// (lane F) A query state value: the candidate's (DXIL op `cand`) at phase 0, else the
    /// committed hit's (`comm`). Only the one asked for is read.
    fn rq_pick(&mut self, phase: V, cand: u32, comm: u32, kind: PickKind) -> V {
        let q = self.ray_query();
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let is_cand = self.s.m.cmp(c, pred::EQ, phase, zero);
        let (a, b, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(is_cand, a, b));
        let (ty, name) = match kind {
            PickKind::I32 => (self.s.t.i32, "rayQuery_StateScalar.i32"),
            PickKind::F32 => (self.s.t.f32, "rayQuery_StateScalar.f32"),
            PickKind::I1 => (self.s.t.i1, "rayQuery_StateScalar.i1"),
            PickKind::Bary(_) => (self.s.t.f32, "rayQuery_StateVector.f32"),
        };
        let mut vals = Vec::new();
        for (blk, op) in [(a, cand), (b, comm)] {
            let mut args = vec![q];
            if let PickKind::Bary(n) = kind {
                args.push(self.s.m.i8(n));
            }
            let attr = Attr::ReadOnly;
            vals.push(self.s.op(blk, name, attr, ty, op, &args));
            self.s.m.terminate(blk, Term::Br(join));
        }
        self.cur = join;
        let v = self.s.m.phi(join, ty);
        self.s.m.set_phi(v, vec![(vals[0], a), (vals[1], b)]);
        v
    }
}

/// (lane F) What [`Lower::rq_pick`] reads.
#[derive(Clone, Copy)]
enum PickKind {
    I32,
    F32,
    I1,
    /// A barycentric, by its index.
    Bary(u8),
}
