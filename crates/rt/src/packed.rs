//! Geometry in the forms only the game's own builder reads. Its build call takes the standard
//! Direct3D 12 description, but three values in it mean something else there, and the PC's builder
//! would read them as what they say:
//!
//! - an index format of `R16_TYPELESS` names no 16-bit indices: the index buffer is a stream of
//!   clusters ([`indices`]);
//! - a vertex format of `R32G32_FLOAT` names no pairs of floats: each vertex is 8 bytes of
//!   quantized position, scaled by a header that lies just before the first vertex
//!   ([`positions`]);
//! - bit 15 of the vertex stride is no part of the stride: it turns the triangles of a cluster
//!   stream round ([`stride`]).
//!
//! exe: no ledger id yet. Read in XboxBvhBuilder.dll: the description reader that packs the
//! kernels' constants (index format to index kind, vertex format to element kind ored with the
//! stride's low dword, the header view at the vertex address less 0x80) and the DXIL of its
//! LoadTriangles and ReloadTriangles kernels (index kind 4, element kind 0, the stride's bit 15).
//!
//! Everything here works on bytes the caller read from the game's memory; nothing is trusted: a
//! count or an offset the bytes do not hold makes the triangle empty (three times vertex 0), which
//! keeps every later triangle's number, or refuses the geometry.

/// The stride the game's builder steps by (its low 15 bits) and whether a cluster stream's
/// triangles are turned round (bit 15). Bits above are no part of either (the builder ors the low
/// dword into a word whose upper half is the element kind).
pub fn stride(given: u64) -> (u64, bool) {
    (given & 0x7fff, given & 0x8000 != 0)
}

/// The bytes before the first vertex that [`positions`] reads.
pub const HEADER: usize = 32;

fn word(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// A cluster stream's sizes, from its first 12 bytes: (clusters, triangles, the bytes before the
/// vertex pool). None when the header is short or names more than a 16-bit stream can hold.
pub fn stream_head(head: &[u8]) -> Option<(usize, usize, usize)> {
    let clusters = (word(head, 0)? & 0x1ffff) as usize;
    let triangles = word(head, 4)? as usize;
    // 2048 clusters is all a triangle word can name; a stream's triangles are counted by a u32 the
    // description divides by three.
    if clusters > 2048 || triangles > 0x1000_0000 {
        return None;
    }
    Some((clusters, triangles, 12 + 16 * clusters + 4 * triangles))
}

/// What [`indices`] found wrong, per triangle (each is made empty).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Wrong {
    /// Triangles naming a cluster the stream does not have.
    pub cluster: u32,
    /// Triangles whose pool entry lies past the bytes read.
    pub pool: u32,
}

/// The pool entries (16-bit vertex numbers) a stream's first `triangles` triangles reach, so the
/// caller knows how many pool bytes to read. `stream`: at least the bytes before the pool.
pub fn pool_entries(stream: &[u8], triangles: usize) -> Option<usize> {
    let (clusters, in_stream, pool_at) = stream_head(stream)?;
    if triangles > in_stream || stream.len() < pool_at {
        return None;
    }
    let mut top = 0usize;
    for t in 0..triangles {
        let e = word(stream, 12 + 16 * clusters + 4 * t)?;
        let m = (e >> 21) as usize;
        if m >= clusters {
            continue;
        }
        let base = cluster_base(stream, m)?;
        let local = (e & 0x7f).max(e >> 7 & 0x7f).max(e >> 14 & 0x7f) as usize;
        top = top.max(base + local + 1);
    }
    Some(top)
}

/// Where cluster `m`'s vertices start in the pool: 16 bits of its second word, a 17th from bit
/// 14 of its first.
fn cluster_base(stream: &[u8], m: usize) -> Option<usize> {
    let (a, b) = (word(stream, 12 + 16 * m)?, word(stream, 16 + 16 * m)?);
    Some(((b & 0xffff) | (a << 2 & 0x1_0000)) as usize)
}

/// Decode a cluster stream's first `triangles` triangles into `out` (reusing its allocation) and
/// return `(max_vertex_index, wrong)` in a single pass.
pub fn indices_into(stream: &[u8], triangles: usize, turned: bool, out: &mut Vec<u16>) -> Option<(u32, Wrong)> {
    let (clusters, in_stream, pool_at) = stream_head(stream)?;
    if triangles > in_stream || stream.len() < pool_at {
        return None;
    }
    let pool = &stream[pool_at..];
    let entry = |at: usize| pool.get(2 * at..2 * at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    out.clear();
    out.reserve(3 * triangles);
    let mut wrong = Wrong::default();
    let mut top = 0u16;
    for t in 0..triangles {
        let e = word(stream, 12 + 16 * clusters + 4 * t)?;
        let m = (e >> 21) as usize;
        let tri = if m >= clusters {
            wrong.cluster += 1;
            None
        } else {
            let base = cluster_base(stream, m)?;
            let at = |shift: u32| entry(base + (e >> shift & 0x7f) as usize);
            match (at(0), at(7), at(14)) {
                (Some(a), Some(b), Some(c)) => {
                    top = top.max(a).max(b).max(c);
                    Some(if turned { [c, b, a] } else { [a, b, c] })
                }
                _ => {
                    wrong.pool += 1;
                    None
                }
            }
        };
        out.extend_from_slice(&tri.unwrap_or([0; 3]));
    }
    Some((u32::from(top), wrong))
}

/// The plain 16-bit indices of a cluster stream's first `triangles` triangles, three each, in
/// the stream's order (a triangle keeps its number). The stream: three words (clusters in the low
/// 17 bits, triangles, pool entries), 16 bytes per cluster, a word per triangle (three 7-bit
/// places in its cluster's part of the pool, then the cluster's number in the top 11 bits), then
/// the pool of vertex numbers. `turned`: first and third index change places. None when the
/// stream does not hold `triangles` triangles. The vertex numbers are the pool's as they are:
/// the game's builder reads a vertex by its number and is told no vertex count.
pub fn indices(stream: &[u8], triangles: usize, turned: bool) -> Option<(Vec<u16>, Wrong)> {
    let mut out = Vec::with_capacity(3 * triangles);
    let (_, wrong) = indices_into(stream, triangles, turned, &mut out)?;
    Some((out, wrong))
}

/// Decode `count` quantized vertices into `out` (reusing its allocation).
pub fn positions_into(header: &[u8], data: &[u8], stride: usize, count: usize, out: &mut Vec<f32>) -> Option<()> {
    if header.len() < HEADER || stride == 0 {
        return None;
    }
    let f = |at: usize| word(header, at).map(f32::from_bits);
    let origin = [f(0)?, f(4)?, f(8)?];
    let order = word(header, 12)?;
    let scale = [f(16)?, f(20)?, f(24)?];
    out.clear();
    out.reserve(3 * count);
    for i in 0..count {
        let (w0, w1) = (word(data, i * stride)?, word(data, i * stride + 4)?);
        let q = [w0 >> 8, (w0 & 0xff) | (w1 & 0xffff) << 8, w1 >> 16];
        let p = [0, 1, 2].map(|k| origin[k] + scale[k] * q[k] as f32);
        out.extend_from_slice(&match order {
            0 => [p[2], p[1], p[0]],
            1 => [p[1], p[2], p[0]],
            _ => p,
        });
    }
    Some(())
}

/// The positions of `count` quantized vertices as three floats each. `header`: the [`HEADER`]
/// bytes before the first vertex (three floats of origin, a word naming the axis order, three
/// floats of scale); `data`: the vertices, `stride` bytes apart, 8 bytes each: 24 bits (the
/// first word's upper three bytes), 24 bits (its low byte under the second word's low half) and
/// 16 bits (the second word's upper half), each times its scale plus its origin. The axis word
/// says which of the three is x: 0 the third (then second, first), 1 the second (then third,
/// first), anything else the first.
pub fn positions(header: &[u8], data: &[u8], stride: usize, count: usize) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(3 * count);
    positions_into(header, data, stride, count, &mut out)?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream made as the layout says, of triangles given as (cluster, three places).
    fn stream(bases: &[u32], triangles: &[(u32, [u32; 3])], pool: &[u16]) -> Vec<u8> {
        let mut s = Vec::new();
        for w in [bases.len() as u32 | 0x8000_0000, triangles.len() as u32, pool.len() as u32] {
            s.extend_from_slice(&w.to_le_bytes());
        }
        for &b in bases {
            // The base's 17th bit lives in bit 14 of the first word, beside other bits.
            for w in [0x3000_0000 | (b >> 16 & 1) << 14, b & 0xffff | 0x7c_0000, 0x7f_f7ff, 0x7ff] {
                s.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &(m, [a, b, c]) in triangles {
            s.extend_from_slice(&(m << 21 | c << 14 | b << 7 | a).to_le_bytes());
        }
        for &p in pool {
            s.extend_from_slice(&p.to_le_bytes());
        }
        s
    }

    #[test]
    fn a_stream_of_two_clusters_gives_its_triangles_in_order() {
        // Cluster 0 holds vertices 10, 11, 12, 13; cluster 1 starts at pool entry 4: 12, 13, 20.
        let s = stream(&[0, 4], &[(0, [0, 1, 2]), (0, [2, 1, 3]), (1, [0, 1, 2]), (1, [2, 0, 1])], &[10, 11, 12, 13, 12, 13, 20]);
        assert_eq!(stream_head(&s), Some((2, 4, 12 + 32 + 16)));
        assert_eq!(pool_entries(&s, 4), Some(7));
        assert_eq!(pool_entries(&s, 2), Some(4), "only the triangles asked for");
        let (i, wrong) = indices(&s, 4, false).unwrap();
        assert_eq!(i, [10, 11, 12, 12, 11, 13, 12, 13, 20, 20, 12, 13]);
        assert_eq!(wrong, Wrong::default());
        let (turned, _) = indices(&s, 4, true).unwrap();
        assert_eq!(turned, [12, 11, 10, 13, 11, 12, 20, 13, 12, 13, 12, 20], "bit 15 of the stride: first and third change places");
        assert_eq!(indices(&s, 3, false).unwrap().0.len(), 9, "the description's count, not the stream's");
        assert!(indices(&s, 5, false).is_none(), "more triangles than the stream holds");
    }

    #[test]
    fn a_cluster_past_65535_pool_entries_takes_its_17th_bit_from_the_first_word() {
        let mut pool = vec![0u16; 0x1_0003];
        pool[0x1_0000..].copy_from_slice(&[7, 8, 9]);
        let s = stream(&[0x1_0000], &[(0, [0, 1, 2])], &pool);
        assert_eq!(indices(&s, 1, false).unwrap().0, [7, 8, 9]);
    }

    #[test]
    fn what_the_bytes_do_not_hold_makes_a_triangle_empty_and_keeps_the_numbers() {
        let s = stream(&[0], &[(0, [0, 1, 2]), (3, [0, 1, 2]), (0, [0, 1, 9]), (0, [0, 1, 3]), (0, [2, 1, 0])], &[1, 2, 3, 50]);
        let (i, wrong) = indices(&s, 5, false).unwrap();
        assert_eq!(i, [1, 2, 3, 0, 0, 0, 0, 0, 0, 1, 2, 50, 3, 2, 1], "a vertex number is the pool's, whatever count the description names");
        assert_eq!(wrong, Wrong { cluster: 1, pool: 1 });
        let (short, wrong) = indices(&s[..s.len() - 3], 5, false).unwrap();
        assert_eq!((short, wrong), (vec![0; 15], Wrong { cluster: 1, pool: 4 }), "a short pool empties triangles only");
        assert!(indices(&s[..40], 5, false).is_none(), "a stream cut inside its triangles is refused");
        assert!(stream_head(&s[..7]).is_none());
        let mut many = s.clone();
        many[..4].copy_from_slice(&0x801_u32.to_le_bytes());
        assert!(stream_head(&many).is_none(), "more clusters than a triangle word can name");
    }

    #[test]
    fn quantized_vertices_scale_from_the_header_in_the_axis_order_it_names() {
        let header = |order: u32| -> Vec<u8> {
            let mut h = Vec::new();
            for f in [100.0f32, 200.0, 300.0] {
                h.extend_from_slice(&f.to_le_bytes());
            }
            h.extend_from_slice(&order.to_le_bytes());
            for f in [0.5f32, 0.25, 2.0, 0.0] {
                h.extend_from_slice(&f.to_le_bytes());
            }
            h
        };
        // First 24 bits 0x000102 = 258, second 24 bits 0x000304 = 772, last 16 bits 5.
        let vertex = |a: u32, b: u32, c: u32| -> [u8; 8] {
            let (w0, w1) = (a << 8 | (b & 0xff), c << 16 | b >> 8);
            let mut v = [0u8; 8];
            v[..4].copy_from_slice(&w0.to_le_bytes());
            v[4..].copy_from_slice(&w1.to_le_bytes());
            v
        };
        // Two vertices 12 bytes apart (4 bytes of something else after each).
        let mut data = Vec::new();
        for v in [vertex(258, 772, 5), vertex(0xff_ffff, 0xff_ffff, 0xffff)] {
            data.extend_from_slice(&v);
            data.extend_from_slice(&[0xee; 4]);
        }
        let p = [100.0 + 0.5 * 258.0, 200.0 + 0.25 * 772.0, 300.0 + 2.0 * 5.0];
        assert_eq!(positions(&header(2), &data, 12, 1).unwrap(), p);
        assert_eq!(positions(&header(0), &data, 12, 1).unwrap(), [p[2], p[1], p[0]]);
        assert_eq!(positions(&header(1), &data, 12, 1).unwrap(), [p[1], p[2], p[0]]);
        let both = positions(&header(7), &data, 12, 2).unwrap();
        assert_eq!(both[3..], [100.0 + 0.5 * 16777215.0, 200.0 + 0.25 * 16777215.0, 300.0 + 2.0 * 65535.0]);
        assert!(positions(&header(2), &data[..19], 12, 2).is_none(), "the second vertex is not all there");
        assert!(positions(&header(2)[..31], &data, 12, 1).is_none());
    }

    #[test]
    fn the_stride_is_its_low_15_bits() {
        assert_eq!(stride(8), (8, false));
        assert_eq!(stride(0x8008), (8, true));
        assert_eq!(stride(0x1_0000_800c), (12, true));
    }
}
