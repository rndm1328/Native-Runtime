//! Ported from our own night base (batch-night 35337113 and later, its final state).
//!
//! Native ray tracing (`VICTORY_NATIVE_RT=1`): the console-format *images* the host writes at
//! a structure's Dest in title memory in place of the builder's BVH, so that the title's own
//! traversal loops walk them unmodified. Their marker nodes are answered by the translated
//! `image_bvh*` test from an inline `RayQuery` over the host's structure (`emit/rayquery.rs`).
//! The layouts are the contract's (`scratch/nativedxr/CONTRACT.md`, rev 2):
//!
//! - TLAS image: a header whose root is **R start**; R start and **R next** (kind-5 box nodes,
//!   children `[T root, R next]`) start and advance the lane's query; **T nodes**, a 4-ary
//!   tree over instance indices, lead to the candidate's instance record; the records are the
//!   console's 128-byte instance nodes.
//! - BLAS image: **V_B**, the root an instance record names, leads to the candidate's triangle
//!   node through a prefix table; a triangle node holds a pair of primitives (kinds 0 and 1)
//!   and the words the title's accept code reads (+48 geometry and flags, +52/+56 primitives).
//!
//! A node pointer is `slot * 8 + kind`, a slot 64 bytes from the image's base.

/// The marker of a node the host made: bytes 112-119 of a box node, 36-43 of a triangle node.
pub const MARKER: [u32; 2] = [0x544E_5256, 0x8A3C_5E71];
/// No child.
pub const NONE: u32 = 0xFFFF_FFFF;
/// Byte of the marker in a kind-5 box node (the box test does not read 112-127).
pub const BOX_MARKER_AT: u32 = 112;
/// Byte of the marker in a triangle node (the fourth vertex, unused with one triangle a node).
pub const TRIANGLE_MARKER_AT: u32 = 36;
/// Byte of a marked box node's kind word (`KIND_*` in the low byte, a parameter above).
pub const BOX_KIND_AT: u32 = 120;
/// Byte of a marked box node's second parameter.
pub const BOX_PARAM_AT: u32 = 124;

/// The TLAS root: starts the lane's query.
pub const KIND_START: u32 = 1;
/// The TLAS root's second visit: commits the last candidate if the title took it, advances.
pub const KIND_NEXT: u32 = 2;
/// A node of the instance-range tree: kind word `3 | span << 8`, parameter `lo`.
pub const KIND_RANGE: u32 = 3;
/// A BLAS root: parameter = byte offset of the prefix table from the node.
pub const KIND_BLAS: u32 = 4;

const SLOT: usize = 64;
/// An instance record's ParentNode (`XboxBvh4Instance_OffsetToParentNode`).
pub const INSTANCE_PARENT_AT: usize = 116;
/// R start: slot 2, kind 5.
pub const START_POINTER: u32 = 2 << 3 | 5;
/// R next: slot 4, kind 5.
pub const NEXT_POINTER: u32 = 4 << 3 | 5;
/// The first T node's slot.
const FIRST_RANGE_SLOT: usize = 6;
/// V_B: slot 0 of a BLAS image, kind 5. What instance records hold at +56.
pub const BLAS_POINTER: u32 = 5;
/// The prefix table's byte offset from V_B (its parameter, +124): in V_B's box bytes 64-111 for
/// at most [`PREFIX_IN_ROOT`] geometries (clear of V_B's header words +48 root, +52 elements,
/// +56 parents, +60), else right after V_B.
pub const PREFIX_IN_ROOT_AT: u32 = 64;
/// See [`PREFIX_IN_ROOT_AT`].
pub const PREFIX_AFTER_ROOT: u32 = 128;
/// Geometries whose prefix entries fit in V_B's bytes 64-111.
pub const PREFIX_IN_ROOT: usize = 12;
/// With the prefix table in V_B, the parent table (V_B's two slots) is at V_B's bytes 24-31.
const PARENTS_IN_ROOT_AT: usize = 24;

/// The kit's header words for its parent table (`XboxBvh4Node_GetParentTableOffset`): +52 the
/// offset to the elements, +56 the offset to the parents. A walk whose stack runs empty climbs
/// to the parent of its last node through this table (HT's per-lane BLAS stack, ShortStack's
/// restart): parent of slot c at `parents + 4 * (c - elements / 64)`. Our images answer "none"
/// for every node, so an empty stack ends the walk, as the images mean.
pub const ELEMENTS_AT: usize = 52;
/// See [`ELEMENTS_AT`].
pub const PARENTS_AT: usize = 56;

/// Slots of a parent table covering `base` slots and itself (4 bytes a slot).
fn table_slots(base: usize) -> usize {
    let mut t = 0;
    while (4 * (base + t)).div_ceil(SLOT) > t {
        t += 1;
    }
    t
}

/// Writes a parent table of NONE at byte `tb` covering slots `0..cover`, and the header words
/// naming it with elements at byte `elements`.
fn write_parents(out: &mut [u8], tb: usize, cover: usize, elements: usize) {
    for c in 0..cover {
        put(out, tb + 4 * c, NONE);
    }
    put(out, ELEMENTS_AT, elements as u32);
    put(out, PARENTS_AT, (tb + elements / 16) as u32);
}

fn put(out: &mut [u8], at: usize, word: u32) {
    out[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

/// A marked kind-5 box node at byte `at`: `children`, boxes spanning everything, the marker,
/// the kind word and the parameter.
fn marked_box(out: &mut [u8], at: usize, children: [u32; 4], kind: u32, param: u32) {
    for (k, c) in children.iter().enumerate() {
        put(out, at + 4 * k, *c);
    }
    for b in 0..4 {
        for a in 0..3 {
            put(out, at + 16 + 24 * b + 4 * a, (-f32::MAX).to_bits());
            put(out, at + 16 + 24 * b + 12 + 4 * a, f32::MAX.to_bits());
        }
    }
    put(out, at + BOX_MARKER_AT as usize, MARKER[0]);
    put(out, at + BOX_MARKER_AT as usize + 4, MARKER[1]);
    put(out, at + BOX_KIND_AT as usize, kind);
    put(out, at + BOX_PARAM_AT as usize, param);
}

/// One node of the instance-range tree: instances `[lo + k * span, lo + (k + 1) * span)` under
/// child `k`.
struct Range {
    lo: u32,
    span: u32,
    children: [u32; 4],
}

/// The instance-range tree for `count` instances in preorder (the root first), with instance
/// pointers made by `instance`.
fn ranges(count: u32, instance: impl Fn(u32) -> u32 + Copy) -> Vec<Range> {
    fn node(out: &mut Vec<Range>, count: u32, lo: u32, span: u32, instance: impl Fn(u32) -> u32 + Copy) -> u32 {
        let me = out.len();
        out.push(Range { lo, span, children: [NONE; 4] });
        for k in 0..4 {
            let start = lo + k * span;
            if start >= count {
                break;
            }
            let child = if span == 1 {
                instance(start)
            } else {
                node(out, count, start, span / 4, instance)
            };
            out[me].children[k as usize] = child;
        }
        ((FIRST_RANGE_SLOT + 2 * me) as u32) << 3 | 5
    }
    let mut span = 1u32;
    while u64::from(span) * 4 < u64::from(count) {
        span *= 4;
    }
    let mut out = Vec::new();
    node(&mut out, count, 0, span, instance);
    out
}

fn range_nodes(count: u32) -> usize {
    ranges(count, |_| 0).len()
}

/// A TLAS image's slots: (the parent table's first, the first instance record's).
fn tlas_slots(count: u32) -> (usize, usize) {
    let table = FIRST_RANGE_SLOT + 2 * range_nodes(count);
    (table, table + table_slots(table + 2 * count as usize))
}

/// Byte of instance record `i` in a TLAS image of `count` instances.
pub fn instance_offset(count: u32, i: u32) -> u64 {
    (tlas_slots(count).1 * SLOT) as u64 + 128 * u64::from(i)
}

/// Bytes of the TLAS image of `count` instances (256-aligned).
pub fn tlas_image_size(count: u32) -> u64 {
    instance_offset(count, count).next_multiple_of(256)
}

/// Writes the parts of a TLAS image that depend on the instance count alone: the header,
/// R start, R next and the instance-range tree. `out` holds [`tlas_image_size`] bytes.
pub fn write_tlas_header(out: &mut [u8], count: u32) {
    let (table, first) = tlas_slots(count);
    let tree = ranges(count, |i| ((first as u32 + 2 * i) << 3) | 6);
    out[..first * SLOT].fill(0);
    put(out, 0, MARKER[0]);
    put(out, 8, count);
    put(out, 48, START_POINTER);
    let root = ((FIRST_RANGE_SLOT as u32) << 3) | 5;
    marked_box(out, 2 * SLOT, [root, NEXT_POINTER, NONE, NONE], KIND_START, 0);
    marked_box(out, 4 * SLOT, [root, NEXT_POINTER, NONE, NONE], KIND_NEXT, 0);
    for (n, r) in tree.iter().enumerate() {
        marked_box(out, (FIRST_RANGE_SLOT + 2 * n) * SLOT, r.children, KIND_RANGE | r.span << 8, r.lo);
    }
    write_parents(out, table * SLOT, first + 2 * count as usize, first * SLOT);
}

/// The 128-byte console instance record of `D3D12_RAYTRACING_INSTANCE_DESC` `desc` (64 bytes,
/// the title's: BLAS address its Dest) at index `index`.
pub fn instance_record(desc: &[u8; 64], index: u32) -> [u8; 128] {
    let word = |k: usize| u32::from_le_bytes(desc[4 * k..4 * k + 4].try_into().unwrap());
    let mut out = [0u8; 128];
    out[..48].copy_from_slice(&desc[..48]);
    put(&mut out, 48, word(12));
    put(&mut out, 52, word(13));
    put(&mut out, 56, BLAS_POINTER);
    let blas = u64::from(word(14)) | u64::from(word(15)) << 32;
    put(&mut out, 60, (blas >> 8) as u32);
    let m: Vec<f64> = (0..12).map(|k| f64::from(f32::from_bits(word(k)))).collect();
    for (k, v) in pack_world_to_object(&inverse_3x4(&m)).iter().enumerate() {
        put(&mut out, 64 + 4 * k, (*v as f32).to_bits());
    }
    put(&mut out, 112, index);
    // The kit's ParentNode: where a walk whose stack ran empty in this instance's BLAS goes back
    // to in the TLAS (ShortStack's restart). R next: what would have been popped.
    put(&mut out, INSTANCE_PARENT_AT, NEXT_POINTER);
    out
}

/// A row-major 3x4 world-to-object transform in the console record's order (+64): the translation
/// column, then the 3x3 by rows (the kit's `XdxrMatrix_PackInstanceWorldToObject`; the title's
/// walks add the first three dwords after the multiply).
pub fn pack_world_to_object(m: &[f64; 12]) -> [f64; 12] {
    [m[3], m[7], m[11], m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]
}

/// The inverse of a row-major 3x4 affine transform (zeros if singular).
fn inverse_3x4(m: &[f64]) -> [f64; 12] {
    let a = |r: usize, c: usize| m[4 * r + c];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    if det == 0.0 || !det.is_finite() {
        return [0.0; 12];
    }
    let mut inv = [[0.0f64; 3]; 3];
    for (r, row) in inv.iter_mut().enumerate() {
        for (c, x) in row.iter_mut().enumerate() {
            // Cofactor of (c, r), over the determinant.
            let (r0, r1) = ([1, 0, 0][c], [2, 2, 1][c]);
            let (c0, c1) = ([1, 0, 0][r], [2, 2, 1][r]);
            let minor = a(r0, c0) * a(r1, c1) - a(r0, c1) * a(r1, c0);
            *x = if (r + c) % 2 == 0 { minor } else { -minor } / det;
        }
    }
    let mut out = [0.0; 12];
    for r in 0..3 {
        for c in 0..3 {
            out[4 * r + c] = inv[r][c];
        }
        out[4 * r + 3] = -(0..3).map(|c| inv[r][c] * a(c, 3)).sum::<f64>();
    }
    out
}

/// A BLAS image's layout: (the prefix table's byte, the parent table's byte, the first triangle
/// node's slot). The parent table covers V_B, the prefix table and itself: the walks climb only
/// from V_B (its one child is a triangle, so nothing is pushed and the last node is always V_B).
/// Both tables are in V_B when they fit, so a small image stays 128 bytes and 64 a triangle
/// (the small rehydrate blobs of run 70).
fn blas_layout(geometries: usize) -> (usize, usize, usize) {
    if geometries <= PREFIX_IN_ROOT {
        return (PREFIX_IN_ROOT_AT as usize, PARENTS_IN_ROOT_AT, 2);
    }
    let table = 2 + (4 * geometries).div_ceil(SLOT);
    (PREFIX_AFTER_ROOT as usize, table * SLOT, table + table_slots(table))
}

/// The prefix table's byte in a BLAS image.
fn prefix_at(geometries: usize) -> usize {
    blas_layout(geometries).0
}

/// The slot of a BLAS image's first triangle node.
fn first_triangle_slot(geometries: usize) -> usize {
    blas_layout(geometries).2
}

/// Bytes of the BLAS image of geometries with these primitive counts (64-aligned: the image of
/// a small rehydrate must fit in what its blob holds, run 70).
pub fn blas_image_size(prims: &[u32]) -> u64 {
    // One primitive a node: its three vertices at 0-35 (the marker is vertex 3's place).
    let nodes: u64 = prims.iter().map(|&p| u64::from(p)).sum();
    (first_triangle_slot(prims.len()) * SLOT) as u64 + 64 * nodes
}

/// Writes a BLAS image for geometries `(primitive count, D3D12 geometry flags)` into `out`
/// ([`blas_image_size`] bytes). V_B is slot 0, and the header is in its first bytes (its children
/// and boxes, which the marker's answer never reads): +0 = 0 (bit 24 clear: not dehydrated), +4
/// the geometry count, +8 the primitive count, +16 the marker; the prefix table follows at +24
/// when it fits.
pub fn write_blas_image(out: &mut [u8], geoms: &[(u32, u32)]) {
    out.fill(0);
    let mut slot = write_blas_root(out, geoms) as usize / SLOT;
    for (g, &(prims, flags)) in geoms.iter().enumerate() {
        for p in 0..prims {
            let at = slot * SLOT;
            put(out, at + TRIANGLE_MARKER_AT as usize, MARKER[0]);
            put(out, at + TRIANGLE_MARKER_AT as usize + 4, MARKER[1]);
            put(out, at + 48, (g as u32) << 8 | (flags & 0x7F));
            put(out, at + 52, p);
            put(out, at + 56, NONE);
            // Triangle 0's id byte: I weighs node vertex 1, J vertex 2 (`crate::bvh`), the
            // input triangle's own order, which the host's vertex pass writes at 0, 12, 24.
            put(out, at + 60, TRIANGLE_ID);
            slot += 1;
        }
    }
}

/// Writes the part of a BLAS image before its triangle nodes (V_B, the header in it, the prefix
/// table) into `out` (at least [`first_triangle_byte`] bytes, zeroed): what the host makes on the
/// processor; the nodes are the host's vertex pass's. Returns the first node's byte.
pub fn write_blas_root(out: &mut [u8], geoms: &[(u32, u32)]) -> u64 {
    let prefix = prefix_at(geoms.len());
    marked_box(out, 0, [NONE; 4], KIND_BLAS, prefix as u32);
    let total: u32 = geoms.iter().map(|g| g.0).sum();
    put(out, 0, 0);
    put(out, 4, geoms.len() as u32);
    put(out, 8, total);
    put(out, 12, 0);
    put(out, 16, MARKER[0]);
    put(out, 20, MARKER[1]);
    // The BLAS header word the VBuffer walkers test at +60 (bits 24-29 pick a 3x3 of their own
    // above 0xffffff): 0, the instance's matrix (`marked_box` had a box's f32::MAX there).
    put(out, BLAS_HEADER_WORD_AT, 0);
    put(out, 48, BLAS_POINTER);
    let (_, table, first) = blas_layout(geoms.len());
    write_parents(out, table, first, first * SLOT);
    let mut slot = first_triangle_slot(geoms.len());
    for (g, &(prims, _)) in geoms.iter().enumerate() {
        put(out, prefix + 4 * g, slot as u32);
        slot += prims as usize;
    }
    first_triangle_byte(geoms.len())
}

/// The node pointer of primitive `p` of the geometry whose prefix-table entry is `first`.
pub fn triangle_pointer(first: u32, p: u32) -> u32 {
    (first + p) << 3
}

/// A BLAS image's header word the VBuffer walkers read (V_B's byte 60).
pub const BLAS_HEADER_WORD_AT: usize = 60;
/// A triangle node's id word (+60): triangle 0 with I at node vertex 1 and J at vertex 2.
pub const TRIANGLE_ID: u32 = 1 | 2 << 2;
/// Byte of a BLAS image's first triangle node, for geometries this many.
pub fn first_triangle_byte(geometries: usize) -> u64 {
    (first_triangle_slot(geometries) * SLOT) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(b: &[u8], at: u64) -> u32 {
        let at = at as usize;
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    /// Walks a TLAS image to instance `c` the way a lane's tests answer, as the shader does.
    fn walk_to(img: &[u8], c: u32) -> u32 {
        let start = word(img, 48);
        assert_eq!(start, START_POINTER);
        let at = |p: u32| u64::from(p >> 3) * 64;
        let mut node = word(img, at(start));
        for _ in 0..32 {
            if node & 7 == 6 {
                return node;
            }
            let a = at(node);
            assert_eq!([word(img, a + 112), word(img, a + 116)], MARKER);
            let kind = word(img, a + 120);
            assert_eq!(kind & 0xFF, KIND_RANGE);
            let (lo, span) = (word(img, a + 124), kind >> 8);
            let k = (c - lo) / span;
            assert!(k < 4);
            node = word(img, a + 4 * u64::from(k));
        }
        panic!("no instance");
    }

    #[test]
    fn tlas_image_reaches_every_instance() {
        for count in [1u32, 2, 4, 5, 16, 17, 100, 1000] {
            let mut img = vec![0u8; tlas_image_size(count) as usize];
            write_tlas_header(&mut img, count);
            for c in 0..count {
                let p = walk_to(&img, c);
                assert_eq!(u64::from(p >> 3) * 64, instance_offset(count, c), "count {count} c {c}");
            }
        }
    }

    #[test]
    fn blas_image_names_each_primitive() {
        let many: Vec<(u32, u32)> = (0..30).map(|g| (g % 4 + 1, g & 1)).collect();
        for geoms in [&[(3u32, 1u32), (0, 0), (5, 2)][..], &many[..]] {
            names_each_primitive(geoms);
        }
        // The image of one triangle: V_B and one triangle node.
        assert_eq!(blas_image_size(&[1]), 192);
    }

    fn names_each_primitive(geoms: &[(u32, u32)]) {
        let prims: Vec<u32> = geoms.iter().map(|g| g.0).collect();
        let mut img = vec![0u8; blas_image_size(&prims) as usize];
        write_blas_image(&mut img, &geoms);
        assert_eq!(word(&img, 0) >> 24 & 1, 0);
        let root = u64::from(BLAS_POINTER >> 3) * 64;
        assert_eq!(word(&img, root + 120), KIND_BLAS);
        for (g, &(n, flags)) in geoms.iter().enumerate() {
            let first = word(&img, root + u64::from(word(&img, root + u64::from(BOX_PARAM_AT))) + 4 * g as u64);
            for p in 0..n {
                let ptr = triangle_pointer(first, p);
                let at = u64::from(ptr >> 3) * 64;
                assert_eq!([word(&img, at + 36), word(&img, at + 40)], MARKER);
                assert_eq!(word(&img, at + 48), (g as u32) << 8 | flags);
                assert_eq!(word(&img, at + 52 + 4 * u64::from(ptr & 1)), p);
            }
        }
    }

    /// The kit's parent lookup (`XboxBvh4Node_LoadParentPointer`) through the header words:
    /// none for every slot a walk climbs from.
    fn parent(img: &[u8], slot: u32) -> u32 {
        let off = (word(img, ELEMENTS_AT as u64) / 64).wrapping_sub(word(img, PARENTS_AT as u64) / 4);
        let dw = slot.wrapping_sub(off);
        word(img, u64::from(dw) * 4)
    }

    #[test]
    fn every_climb_ends_the_walk() {
        for count in [1u32, 5, 17, 256, 1000] {
            let mut img = vec![0u8; tlas_image_size(count) as usize];
            write_tlas_header(&mut img, count);
            let slots = (instance_offset(count, count) / 64) as u32;
            for c in 0..slots {
                assert_eq!(parent(&img, c), NONE, "TLAS of {count}: slot {c}");
            }
            assert_eq!(u64::from(word(&img, ELEMENTS_AT as u64)), instance_offset(count, 0), "elements are the instance records");
        }
        for g in [1usize, 9, 12, 13, 30] {
            let geoms: Vec<(u32, u32)> = (0..g).map(|k| (k as u32 % 3 + 1, 0)).collect();
            let prims: Vec<u32> = geoms.iter().map(|x| x.0).collect();
            let mut img = vec![0u8; blas_image_size(&prims) as usize];
            write_blas_image(&mut img, &geoms);
            assert_eq!(parent(&img, BLAS_POINTER >> 3), NONE, "BLAS of {g}: V_B");
            for c in 0..(first_triangle_byte(g) / 64) as u32 {
                assert_eq!(parent(&img, c), NONE, "BLAS of {g}: slot {c}");
            }
            assert_eq!(word(&img, 48), BLAS_POINTER);
            assert_eq!(word(&img, BLAS_HEADER_WORD_AT as u64), 0);
        }
    }

    #[test]
    fn a_climb_from_an_instance_goes_on_at_r_next() {
        let r = instance_record(&[0u8; 64], 7);
        assert_eq!(u32::from_le_bytes(r[INSTANCE_PARENT_AT..INSTANCE_PARENT_AT + 4].try_into().unwrap()), NEXT_POINTER);
        assert_eq!(u32::from_le_bytes(r[112..116].try_into().unwrap()), 7);
    }

    #[test]
    fn instance_record_inverts_its_transform() {
        let m = [2.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, -3.0, 2.0, 0.0, 4.0, 0.0, 3.0];
        let mut desc = [0u8; 64];
        for (k, v) in m.iter().enumerate() {
            desc[4 * k..4 * k + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        desc[48..52].copy_from_slice(&(0xFF00_0007u32).to_le_bytes());
        desc[56..64].copy_from_slice(&0x12_3456_7800u64.to_le_bytes());
        let r = instance_record(&desc, 9);
        assert_eq!(word(&r, 48), 0xFF00_0007);
        assert_eq!(word(&r, 56), BLAS_POINTER);
        assert_eq!(word(&r, 60), 0x1234_5678);
        assert_eq!(word(&r, 112), 9);
        // Unpacked from the console's order: translation column first, then the 3x3 by rows.
        let w: Vec<f32> = (0..12).map(|k| f32::from_bits(word(&r, 64 + 4 * k))).collect();
        let inv = [w[3], w[4], w[5], w[0], w[6], w[7], w[8], w[1], w[9], w[10], w[11], w[2]];
        // A point through the transform and back.
        let p = [1.0f32, 2.0, 3.0];
        let apply = |t: &[f32], p: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| t[4 * r] * p[0] + t[4 * r + 1] * p[1] + t[4 * r + 2] * p[2] + t[4 * r + 3])
        };
        let back = apply(&inv, apply(&m, p));
        for a in 0..3 {
            assert!((back[a] - p[a]).abs() < 1e-5, "{back:?}");
        }
    }
}
