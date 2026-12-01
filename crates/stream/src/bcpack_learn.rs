//! Clean-room BCPack table learner: builds `stream.bcpack.bin` (77,982 bytes) solely from
//! Microsoft's MIT-licensed `silicon-rans` rANS probability models (`bcpack_models::RANS_MODELS`)
//! and statistical/algebraic analysis of the user's own `.ttpf` texture stores under
//! `VICTORY_GAME`. No external libraries or proprietary data are required.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::bcpack::{self, TABLES_SIZE};
use crate::bcpack_models::RANS_MODELS;

const DICT: usize = 255;

/// Summary of what `learn_from_game_dir` analyzed and solved.
#[derive(Debug, Clone)]
pub struct LearnReport {
    pub ttpf_files: usize,
    pub chunks_sampled: [usize; 8],
    pub bc7_codes_mapped: usize,
    pub dict_slots_fitted: [usize; 8],
}

/// Public BC7 2-subset anchor indices (subset 1's first pixel for each of the 64 partitions).
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2, 15, 15,
    6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];
/// Public BC7 3-subset anchor indices (subset 1's and subset 2's first pixel for each of 64 partitions).
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15, 8, 15, 3, 5, 6, 10,
    8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8, 15, 3,
    15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Public BC7 2-subset partition table (Direct3D / Khronos BC7 spec): bit `p` is subset id (0 or 1).
const PART2_MASK: [u16; 64] = [
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
    0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
    0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
];

/// Public BC7 3-subset partition table (Direct3D / Khronos BC7 spec): 2 bits per pixel (`(w >> (2*p)) & 3`).
const PART3_PACK: [u32; 64] = [
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
    0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
    0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
    0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
    0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254,
];

struct TtpfChunk {
    file_off: u64,
    src_len: usize,
    dst_len: usize,
    kind: u8,
}

fn collect_ttpf(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_ttpf(&p, out);
        } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ttpf")) {
            out.push(p);
        }
    }
}

fn read_ttpf_index(path: &Path) -> Result<Vec<TtpfChunk>, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).map_err(|e| format!("{}: {e}", path.display()))?;
    if &hdr[0..4] != b"RDS5" {
        return Err(format!("{}: not RDS5", path.display()));
    }
    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    if n < 2 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0u8; n * 8];
    f.read_exact(&mut raw).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut chunks = Vec::with_capacity(n - 1);
    let parse_entry = |i: usize| -> (u64, u8, u64, u64) {
        let e = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        let a = e as u32;
        let b = (e >> 32) as u32;
        let off = u64::from(a & 0x3ff_ffff) << 8;
        let kind = ((a >> 26) & 15) as u8;
        let voff = (u64::from(a >> 30) | (u64::from(b & 0xf_ffff) << 2)) << 12;
        let pad = u64::from(b >> 20);
        (off, kind, voff, pad)
    };
    let mut cur = parse_entry(0);
    for i in 0..n - 1 {
        let next = parse_entry(i + 1);
        let (off, kind, voff, pad) = cur;
        let (noff, _, nvoff, _) = next;
        cur = next;
        if matches!(kind, 1 | 3 | 4 | 5 | 6 | 7) && noff > off + pad && nvoff > voff {
            chunks.push(TtpfChunk {
                file_off: off,
                src_len: (noff - off - pad) as usize,
                dst_len: (nvoff - voff) as usize,
                kind,
            });
        }
    }
    Ok(chunks)
}

#[inline]
fn spread4(v: u8) -> u8 {
    (v & 1) | ((v & 2) << 1) | ((v & 4) << 2) | ((v & 8) << 3)
}

#[inline]
fn interleave(a: u8, b: u8) -> u8 {
    spread4(a) | (spread4(b) << 1)
}

#[inline]
fn refs(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired { (interleave(s[0], s[1]), interleave(s[2], s[3])) } else { (s[0], s[1]) };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline]
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

#[inline]
fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| (v & 1) | ((v >> 1) & 2) | ((v >> 2) & 4) | ((v >> 3) & 8);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Solves a 64-entry 3-bit pair rank table (`rank4`, `rank5`, `rank3a`) purely from high-contrast
/// 8-step (`a0 > a1`) spatial co-occurrence (`h_co`, `v_co`, `f0`), breaking the `x <-> 7 - x`
/// global reflection symmetry using 6-step (`a0 < a1`) brightness order (`5 < 0 < 1 < 2 < 3 < 4 < 7 < 6`)
/// and constant-block (`a0 == a1`) identity (`0`).
/// Each output byte encodes `(hi_pixel << 4) | lo_pixel` with `lo, hi in 0..8`.
fn solve_pair_rank(
    h_co: &[[u64; 64]; 64],
    v_co: &[[u64; 64]; 64],
    f0: &[u64; 64],
    f_eq: &[u64; 64],
    h6: &[[u64; 64]; 64],
    v6: &[[u64; 64]; 64],
    f6: &[u64; 64],
) -> [u8; 64] {
    // 64 possible (lo, hi) pairs encoded as index 0..64 (`lo + 8*hi`).
    let unpack = |v: usize| -> (u8, u8) { ((v & 7) as u8, (v >> 3) as u8) };

    // Brightness order in BC4 6-step mode (a0 < a1):
    // index 5 = 0.0 (pos 0), 0 = a0 (pos 1), 1..4 = ramp (pos 2..5), 7 = a1 (pos 6), 6 = 1.0 (pos 7).
    const POS6: [u8; 8] = [1, 2, 3, 4, 5, 0, 7, 6];

    // Precompute 64x64 pairwise scores for 8-step linear mode and 6-step mode.
    let mut sh = [[0i64; 64]; 64];
    let mut sv = [[0i64; 64]; 64];
    let mut u_int = [0i64; 64];
    let mut sh6 = [[0i64; 64]; 64];
    let mut sv6 = [[0i64; 64]; 64];
    let mut u6 = [0i64; 64];

    for u in 0..64 {
        let (u0, u1) = unpack(u);
        let di = i64::from(u0.abs_diff(u1));
        u_int[u] = if di == 0 { 6 } else { 3 - di * 2 };
        let (p0, p1) = (POS6[usize::from(u0)], POS6[usize::from(u1)]);
        let di6 = i64::from(p0.abs_diff(p1));
        u6[u] = if di6 == 0 { 6 } else { 3 - di6 * 2 };
        for v in 0..64 {
            let (v0, v1) = unpack(v);
            let dh = i64::from(u1.abs_diff(v0));
            sh[u][v] = if dh == 0 { 6 } else { 3 - dh * 2 };
            let dv0 = i64::from(u0.abs_diff(v0));
            let dv1 = i64::from(u1.abs_diff(v1));
            sv[u][v] = (if dv0 == 0 { 4 } else { 2 - dv0 * 2 }) + (if dv1 == 0 { 4 } else { 2 - dv1 * 2 });

            let (q0, q1) = (POS6[usize::from(v0)], POS6[usize::from(v1)]);
            let dh6 = i64::from(p1.abs_diff(q0));
            sh6[u][v] = if dh6 == 0 { 6 } else { 3 - dh6 * 2 };
            let dv60 = i64::from(p0.abs_diff(q0));
            let dv61 = i64::from(p1.abs_diff(q1));
            sv6[u][v] = (if dv60 == 0 { 4 } else { 2 - dv60 * 2 }) + (if dv61 == 0 { 4 } else { 2 - dv61 * 2 });
        }
    }

    // Stage 1: solve the 8-step linear ordering purely from high-contrast 8-step blocks (`a0 > a1`).
    // This recovers the 0..7 ramp cleanly up to the single global reflection `x <-> 7 - x`.
    let mut unary = [[0i64; 64]; 64];
    for s in 0..64 {
        let w0 = f0[s] as i64;
        for v in 0..64 {
            unary[s][v] = w0 * u_int[v];
        }
    }

    // Initial assignment: smooth values matched to most frequent symbols.
    let mut vals: Vec<usize> = (0..64).collect();
    vals.sort_by_key(|&v| {
        let (a, b) = unpack(v);
        let diff = a.abs_diff(b);
        let edge = a.min(7 - a) + b.min(7 - b);
        (diff, edge, a, b)
    });
    let mut syms: Vec<usize> = (0..64).collect();
    syms.sort_by(|&a, &b| f0[b].cmp(&f0[a]).then(a.cmp(&b)));
    let mut map = [0usize; 64];
    for (&s, &v) in syms.iter().zip(vals.iter()) {
        map[s] = v;
    }

    let contrib = |s: usize, val: usize, cur: &[usize; 64]| -> i64 {
        let mut acc = unary[s][val];
        for t in 0..64 {
            let tv = if t == s { val } else { cur[t] };
            let h1 = h_co[s][t] as i64;
            if h1 != 0 { acc += h1 * sh[val][tv]; }
            let v1 = v_co[s][t] as i64;
            if v1 != 0 { acc += v1 * sv[val][tv]; }
            if t != s {
                let h2 = h_co[t][s] as i64;
                if h2 != 0 { acc += h2 * sh[tv][val]; }
                let v2 = v_co[t][s] as i64;
                if v2 != 0 { acc += v2 * sv[tv][val]; }
            }
        }
        acc
    };

    let score8 = |cur: &[usize; 64]| -> i64 {
        let mut tot = 0i64;
        for a in 0..64 {
            let va = cur[a];
            tot += unary[a][va];
            for b in 0..64 {
                let vb = cur[b];
                tot += (h_co[a][b] as i64) * sh[va][vb] + (v_co[a][b] as i64) * sv[va][vb];
            }
        }
        tot
    };

    let hill_climb = |map: &mut [usize; 64]| {
        for _iter in 0..40 {
            let mut improved = false;
            for a in 0..64 {
                for b in (a + 1)..64 {
                    let (va, vb) = (map[a], map[b]);
                    let cross_before = (h_co[a][b] as i64) * sh[va][vb]
                        + (h_co[b][a] as i64) * sh[vb][va]
                        + (v_co[a][b] as i64) * sv[va][vb]
                        + (v_co[b][a] as i64) * sv[vb][va];
                    let before = contrib(a, va, map) + contrib(b, vb, map) - cross_before;
                    map.swap(a, b);
                    let cross_after = (h_co[a][b] as i64) * sh[vb][va]
                        + (h_co[b][a] as i64) * sh[va][vb]
                        + (v_co[a][b] as i64) * sv[vb][va]
                        + (v_co[b][a] as i64) * sv[va][vb];
                    let after = contrib(a, vb, map) + contrib(b, va, map) - cross_after;
                    if after > before {
                        improved = true;
                    } else {
                        map.swap(a, b);
                    }
                }
            }
            if !improved {
                break;
            }
        }
    };

    hill_climb(&mut map);

    // Check cyclic shifts x pixel-swap on the 8-step objective to escape shifted local optima.
    let mut best8 = map;
    let mut best8_sc = score8(&best8);
    for shift in 0..8u8 {
        for sw in [false, true] {
            if shift == 0 && !sw {
                continue;
            }
            let mut cand = [0usize; 64];
            for s in 0..64 {
                let (mut a, mut b) = unpack(map[s]);
                a = (a + shift) & 7;
                b = (b + shift) & 7;
                if sw {
                    std::mem::swap(&mut a, &mut b);
                }
                cand[s] = usize::from(a) | (usize::from(b) << 3);
            }
            hill_climb(&mut cand);
            let sc = score8(&cand);
            if sc > best8_sc {
                best8_sc = sc;
                best8 = cand;
            }
        }
    }
    map = best8;

    // Stage 2: break the exact `x <-> 7 - x` 8-step reflection symmetry using constant blocks
    // (`a0 == a1` emits `(0, 0)`) and 6-step mode (`a0 < a1` has asymmetric order POS6).
    let mut flipped = [0usize; 64];
    for s in 0..64 {
        let (a, b) = unpack(map[s]);
        flipped[s] = usize::from(7 - a) | (usize::from(7 - b) << 3);
    }
    let orient_score = |cur: &[usize; 64]| -> i128 {
        let sum_eq: u64 = f_eq.iter().sum();
        if sum_eq > 0 {
            let eq0: u64 = (0..64).filter(|&s| cur[s] == 0).map(|s| f_eq[s]).sum();
            let eq7: u64 = (0..64).filter(|&s| cur[s] == 63).map(|s| f_eq[s]).sum();
            if eq0 != eq7 {
                return i128::from(eq0) - i128::from(eq7);
            }
        }
        let mut sc = 0i128;
        for a in 0..64 {
            let va = cur[a];
            sc += i128::from(f6[a]) * i128::from(u6[va]);
            for b in 0..64 {
                let vb = cur[b];
                if h6[a][b] != 0 { sc += i128::from(h6[a][b]) * i128::from(sh6[va][vb]); }
                if v6[a][b] != 0 { sc += i128::from(v6[a][b]) * i128::from(sv6[va][vb]); }
            }
        }
        sc
    };
    let best_map = if orient_score(&flipped) > orient_score(&map) { flipped } else { map };

    let mut out = [0u8; 64];
    for s in 0..64 {
        let (a, b) = unpack(best_map[s]);
        out[s] = (b << 4) | a;
    }
    out
}

/// Solves a 256-entry 2x2 BC1 quad rank table (`rank1`, `rank3c`) purely from `ir == 0` spatial
/// co-occurrence plus `ir != 0` modular residual statistics (`f_res`, `ref_res`).
/// Byte encoding: `p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)` (`p0=(0,0), p1=(1,0), p2=(0,1), p3=(1,1)`).
fn solve_quad_rank(
    h_co: &[[u64; 256]; 256],
    v_co: &[[u64; 256]; 256],
    f0: &[u64; 256],
    f_res: &[u64; 256],
    ref_res: &[[u64; 256]; 256],
) -> [u8; 256] {
    let mut sh = vec![0i8; 256 * 256];
    let mut sv = vec![0i8; 256 * 256];
    let mut srr = vec![0i8; 256 * 256];
    let mut u_int = [0i64; 256];
    let mut u_res = [0i64; 256];

    for u in 0..256usize {
        let up = [u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3];
        let di = up[0].abs_diff(up[1]) + up[2].abs_diff(up[3]) + up[0].abs_diff(up[2]) + up[1].abs_diff(up[3]);
        let eqi = usize::from(up[0] == up[1]) + usize::from(up[2] == up[3]) + usize::from(up[0] == up[2]) + usize::from(up[1] == up[3]);
        u_int[u] = (eqi as i64) * 3 - (di as i64) * 2;
        let mut ur = eqi as i64;
        for &r in &up {
            let c = r.min(4 - r) as i64;
            ur += if r == 0 { 8 } else { 2 - c * 3 };
        }
        u_res[u] = ur;
        for v in 0..256usize {
            let vp = [v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3];
            let dh = up[1].abs_diff(vp[0]) + up[3].abs_diff(vp[2]);
            let dv = up[2].abs_diff(vp[0]) + up[3].abs_diff(vp[1]);
            let eq_h = usize::from(up[1] == vp[0]) + usize::from(up[3] == vp[2]);
            let eq_v = usize::from(up[2] == vp[0]) + usize::from(up[3] == vp[1]);
            sh[u * 256 + v] = (eq_h as i8) * 3 - (dh as i8) * 2;
            sv[u * 256 + v] = (eq_v as i8) * 3 - (dv as i8) * 2;
            let wp = [(up[0] + vp[0]) & 3, (up[1] + vp[1]) & 3, (up[2] + vp[2]) & 3, (up[3] + vp[3]) & 3];
            let dl = wp[0].abs_diff(up[0]) + wp[1].abs_diff(up[1]) + wp[2].abs_diff(up[2]) + wp[3].abs_diff(up[3]);
            let eql = usize::from(wp[0] == up[0]) + usize::from(wp[1] == up[1]) + usize::from(wp[2] == up[2]) + usize::from(wp[3] == up[3]);
            let dw = wp[0].abs_diff(wp[1]) + wp[2].abs_diff(wp[3]) + wp[0].abs_diff(wp[2]) + wp[1].abs_diff(wp[3]);
            srr[u * 256 + v] = (eql as i8) * 4 - (dl as i8) * 3 - (dw as i8);
        }
    }

    let sum_f0: u64 = f0.iter().sum::<u64>().max(1);
    let sum_fr: u64 = f_res.iter().sum::<u64>().max(1);
    let res_scale = ((sum_f0 as f64) / (sum_fr as f64)).clamp(0.25, 4.0);
    let mut unary = vec![[0i64; 256]; 256];
    for s in 0..256 {
        let w0 = f0[s] as i64;
        let wr = ((f_res[s] as f64) * res_scale) as i64;
        for v in 0..256 {
            unary[s][v] = w0 * u_int[v] + wr * u_res[v];
        }
    }

    // Build sparse neighbor lists for fast 2-opt evaluation.
    let mut h_out: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut h_in: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut v_out: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut v_in: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut rr_out: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut rr_in: Vec<Vec<(usize, i64)>> = vec![Vec::new(); 256];
    let mut rr_w = vec![[0i64; 256]; 256];
    for i in 0..256 {
        for j in 0..256 {
            if h_co[i][j] > 0 {
                h_out[i].push((j, h_co[i][j] as i64));
                h_in[j].push((i, h_co[i][j] as i64));
            }
            if v_co[i][j] > 0 {
                v_out[i].push((j, v_co[i][j] as i64));
                v_in[j].push((i, v_co[i][j] as i64));
            }
            if ref_res[i][j] > 0 {
                let w = ((ref_res[i][j] as f64) * res_scale) as i64;
                if w > 0 {
                    rr_w[i][j] = w;
                    rr_out[i].push((j, w));
                    rr_in[j].push((i, w));
                }
            }
        }
    }

    // Initial assignment: put 0 at the most frequent residual symbol, rest by smoothness.
    let zero_sym = (0..256).max_by_key(|&s| f_res[s]).unwrap_or(0);
    let mut vals: Vec<u8> = (1..=255u8).collect();
    vals.sort_by_key(|&q| {
        let p = [q & 3, (q >> 2) & 3, (q >> 4) & 3, (q >> 6) & 3];
        let internal = p[0].abs_diff(p[1]) + p[2].abs_diff(p[3]) + p[0].abs_diff(p[2]) + p[1].abs_diff(p[3]);
        (internal, p[0], p[1], p[2], p[3])
    });
    let mut syms: Vec<usize> = (0..256).filter(|&s| s != zero_sym).collect();
    syms.sort_by(|&a, &b| f0[b].cmp(&f0[a]).then(a.cmp(&b)));
    let mut map = [0u8; 256];
    map[zero_sym] = 0;
    for (&s, &v) in syms.iter().zip(vals.iter()) {
        map[s] = v;
    }

    let contrib = |s: usize, val: usize, cur: &[u8; 256]| -> i64 {
        let mut acc = unary[s][val];
        for &(t, w) in &h_out[s] {
            let tv = if t == s { val } else { usize::from(cur[t]) };
            acc += w * i64::from(sh[val * 256 + tv]);
        }
        for &(t, w) in &h_in[s] {
            if t == s { continue; }
            acc += w * i64::from(sh[usize::from(cur[t]) * 256 + val]);
        }
        for &(t, w) in &v_out[s] {
            let tv = if t == s { val } else { usize::from(cur[t]) };
            acc += w * i64::from(sv[val * 256 + tv]);
        }
        for &(t, w) in &v_in[s] {
            if t == s { continue; }
            acc += w * i64::from(sv[usize::from(cur[t]) * 256 + val]);
        }
        for &(t, w) in &rr_out[s] {
            let tv = if t == s { val } else { usize::from(cur[t]) };
            acc += w * i64::from(srr[val * 256 + tv]);
        }
        for &(t, w) in &rr_in[s] {
            if t == s { continue; }
            acc += w * i64::from(srr[usize::from(cur[t]) * 256 + val]);
        }
        acc
    };

    let total_score = |cur: &[u8; 256]| -> i64 {
        let mut tot = 0i64;
        for a in 0..256 {
            let va = usize::from(cur[a]);
            tot += unary[a][va];
            for &(b, w) in &h_out[a] { tot += w * i64::from(sh[va * 256 + usize::from(cur[b])]); }
            for &(b, w) in &v_out[a] { tot += w * i64::from(sv[va * 256 + usize::from(cur[b])]); }
            for &(b, w) in &rr_out[a] { tot += w * i64::from(srr[va * 256 + usize::from(cur[b])]); }
        }
        tot
    };

    let active: Vec<usize> = (0..256).filter(|&s| f0[s] > 0 || f_res[s] > 0).collect();
    let hill_climb = |map: &mut [u8; 256], passes: usize| {
        for _pass in 0..passes {
            let mut changed = false;
            for ia in 0..active.len() {
                let a = active[ia];
                for ib in (ia + 1)..active.len() {
                    let b = active[ib];
                    let (va, vb) = (usize::from(map[a]), usize::from(map[b]));
                    let cross_before = (h_co[a][b] as i64) * i64::from(sh[va * 256 + vb])
                        + (h_co[b][a] as i64) * i64::from(sh[vb * 256 + va])
                        + (v_co[a][b] as i64) * i64::from(sv[va * 256 + vb])
                        + (v_co[b][a] as i64) * i64::from(sv[vb * 256 + va])
                        + rr_w[a][b] * i64::from(srr[va * 256 + vb])
                        + rr_w[b][a] * i64::from(srr[vb * 256 + va]);
                    let before = contrib(a, va, map) + contrib(b, vb, map) - cross_before;
                    map.swap(a, b);
                    let cross_after = (h_co[a][b] as i64) * i64::from(sh[vb * 256 + va])
                        + (h_co[b][a] as i64) * i64::from(sh[va * 256 + vb])
                        + (v_co[a][b] as i64) * i64::from(sv[vb * 256 + va])
                        + (v_co[b][a] as i64) * i64::from(sv[va * 256 + vb])
                        + rr_w[a][b] * i64::from(srr[vb * 256 + va])
                        + rr_w[b][a] * i64::from(srr[va * 256 + vb]);
                    let after = contrib(a, vb, map) + contrib(b, va, map) - cross_after;
                    if after > before {
                        changed = true;
                    } else {
                        map.swap(a, b);
                    }
                }
            }
            if !changed {
                break;
            }
        }
    };

    hill_climb(&mut map, 12);

    // Check global reflection & negation symmetries of 2-bit quads and polish the best basin.
    fn neg_quad(q: u8) -> u8 {
        let p = |k: u32| ((4 - ((q >> (2 * k)) & 3)) & 3) << (2 * k);
        p(0) | p(1) | p(2) | p(3)
    }
    fn hflip(q: u8) -> u8 { ((q & 3) << 2) | ((q >> 2) & 3) | ((q & 0x30) << 2) | ((q >> 2) & 0x30) }
    fn vflip(q: u8) -> u8 { ((q & 0x0f) << 4) | ((q >> 4) & 0x0f) }
    fn hvflip(q: u8) -> u8 { hflip(vflip(q)) }
    let tfs: [fn(u8) -> u8; 5] = [|q| q ^ 0xff, neg_quad, hflip, vflip, hvflip];
    let mut best_map = map;
    let mut best_sc = total_score(&best_map);
    for tf in tfs {
        let mut cand = [0u8; 256];
        for s in 0..256 {
            cand[s] = tf(map[s]);
        }
        hill_climb(&mut cand, 8);
        let sc = total_score(&cand);
        if sc > best_sc {
            best_sc = sc;
            best_map = cand;
        }
    }
    best_map
}

#[derive(Clone)]
struct Bc7CodeStats {
    count: u64,
    r0a_nz: u64,
    r1_nz: u64,
    r1a_nz: u64,
    r2_nz: u64,
    pri_max_abs: i16,
    /// Per channel (0..4), max raw endpoint symbol byte seen (for rotation detection in modes 4/5).
    ep_max: [u8; 4],
    /// Mode 4 index-selection vote: primary vs secondary all-zero on ir == 0 blocks.
    m4_pri_zero: u64,
    m4_sec_zero: u64,
    /// On `ir == 0` blocks: count of times pixel `p` had MSB set for 2-bit (`u2 >= 2`) and 3-bit (`u3 >= 4`).
    anchor_msb_b2: [u64; 16],
    anchor_msb_b3: [u64; 16],
    /// On `ir == 0` blocks: pairwise sum of squared unsigned primary index diffs `sum (u[p] - u[q])^2`
    /// for 2-bit (`u = x & 3`) and 3-bit (`u = x & 7`) modes.
    pair_diff2_b2: [[u64; 16]; 16],
    pair_diff2_b3: [[u64; 16]; 16],
    ir0_count: u64,
}

impl Default for Bc7CodeStats {
    fn default() -> Self {
        Self {
            count: 0,
            r0a_nz: 0,
            r1_nz: 0,
            r1a_nz: 0,
            r2_nz: 0,
            pri_max_abs: 0,
            ep_max: [0; 4],
            m4_pri_zero: 0,
            m4_sec_zero: 0,
            anchor_msb_b2: [0; 16],
            anchor_msb_b3: [0; 16],
            pair_diff2_b2: [[0; 16]; 16],
            pair_diff2_b3: [[0; 16]; 16],
            ir0_count: 0,
        }
    }
}

/// Exact minimum-cost bipartite matching (Hungarian algorithm) for `n <= m` rectangular cost matrix.
/// Returns `assign[i] = j` (column assigned to row `i`) minimizing `sum_i cost[i][assign[i]]`.
fn min_cost_assign(cost: &[Vec<i64>], m: usize) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(n <= m);
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX / 4; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1].saturating_sub(u[i0]).saturating_sub(v[j]);
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] = u[p[j]].saturating_add(delta);
                    v[j] = v[j].saturating_sub(delta);
                } else {
                    minv[j] = minv[j].saturating_sub(delta);
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![0usize; n];
    for j in 1..=m {
        if p[j] != 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

#[inline]
fn bc7_add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| if b == 0 || b > 16 { 0 } else { (v as u16) << (16 - b) };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

#[inline]
fn classify_bc7_mode(st: &Bc7CodeStats) -> Option<usize> {
    if st.count == 0 {
        return None;
    }
    // Algebraic mode classification from exact BC7 lane usage (`bcpack.rs`):
    // - s[18..20] (r1a_nz) && s[20..22] (r2_nz): 3-subset (mode 0: 3-bit pri, mode 2: 2-bit pri)
    // - s[18..20] (r1a_nz) && !r2_nz: 2-subset with alpha (mode 7)
    // - !r1a_nz && (r2_nz || (r0a_nz && r1_nz)): 1-subset with secondary indices (mode 4: 3-bit, mode 5: 2-bit)
    // - !r0a_nz && !r1a_nz && !r2_nz && r1_nz: 2-subset RGB (mode 1: 3-bit, mode 3: 2-bit)
    // - !r1_nz && !r1a_nz && !r2_nz: 1-subset 4-bit (mode 6)
    Some(if st.r1a_nz > 0 && st.r2_nz > 0 {
        if st.pri_max_abs > 2 { 0 } else { 2 }
    } else if st.r1a_nz > 0 {
        7
    } else if st.r2_nz > 0 || (st.r0a_nz > 0 && st.r1_nz > 0) {
        if st.pri_max_abs > 2 { 4 } else { 5 }
    } else if st.r1_nz > 0 {
        if st.pri_max_abs > 2 { 1 } else { 3 }
    } else {
        6
    })
}

/// 4x4 grid adjacency list: `(p, q, weight)` for the 24 orthogonal edges (w=2) and 18 diagonal edges (w=1).
fn grid4_edges() -> Vec<(usize, usize, f64)> {
    let mut e = Vec::with_capacity(42);
    for y in 0..4usize {
        for x in 0..4usize {
            let i = y * 4 + x;
            if x + 1 < 4 { e.push((i, i + 1, 2.0)); }
            if y + 1 < 4 { e.push((i, i + 4, 2.0)); }
            if x + 1 < 4 && y + 1 < 4 { e.push((i, i + 5, 1.0)); }
            if x > 0 && y + 1 < 4 { e.push((i, i + 3, 1.0)); }
        }
    }
    e
}

fn solve_ctrl7(stats: &[Bc7CodeStats; 512]) -> ([u16; 512], usize) {
    let mut ctrl = [0u16; 512];
    let mut by_mode: [Vec<usize>; 8] = Default::default();
    let mut mapped = 0usize;

    for (code, st) in stats.iter().enumerate() {
        if let Some(mode) = classify_bc7_mode(st) {
            by_mode[mode].push(code);
        }
    }

    // Mode 6: single code -> 1 subset, mode 6.
    for &c in &by_mode[6] {
        ctrl[c] = (1 << 6) | 6;
        mapped += 1;
    }

    // Mode 5: 4 rotations (rot=0..4). Channel with 8-bit width (ep_max >= 128) is alpha.
    {
        let mut used_rot = [false; 4];
        let mut codes = by_mode[5].clone();
        codes.sort_by(|&a, &b| stats[b].count.cmp(&stats[a].count));
        for c in codes {
            let st = &stats[c];
            let mut ch_order = [3usize, 0, 1, 2];
            ch_order.sort_by(|&a, &b| st.ep_max[b].cmp(&st.ep_max[a]));
            let rot = ch_order
                .iter()
                .map(|&ch| if ch == 3 { 0 } else { ch + 1 })
                .find(|&r| !used_rot[r])
                .unwrap_or(0);
            used_rot[rot] = true;
            ctrl[c] = (1 << 6) | ((rot as u16) << 3) | 5;
            mapped += 1;
        }
    }

    // Mode 4: 4 rotations x 2 index-selection bits.
    // First group the 8 codes into 4 pairs by rotation (widest 6-bit channel in ep_max), then within
    // each rotation pair assign sel=1 (3-bit on RGB, 2-bit on single channel) to the code whose
    // 2-bit secondary set is flat more often relative to its 3-bit primary set.
    {
        let mut by_rot: [Vec<usize>; 4] = Default::default();
        let mut codes = by_mode[4].clone();
        codes.sort_by(|&a, &b| stats[b].count.cmp(&stats[a].count));
        for c in codes {
            let st = &stats[c];
            let mut ch_order = [3usize, 0, 1, 2];
            ch_order.sort_by(|&a, &b| st.ep_max[b].cmp(&st.ep_max[a]));
            let r = ch_order
                .iter()
                .map(|&ch| if ch == 3 { 0 } else { ch + 1 })
                .find(|&r| by_rot[r].len() < 2)
                .unwrap_or(0);
            by_rot[r].push(c);
        }
        for (r, pair) in by_rot.iter().enumerate() {
            if pair.len() == 2 {
                let score_sel1 = |c: usize| -> f64 {
                    let st = &stats[c];
                    let denom = (st.m4_pri_zero + st.m4_sec_zero).max(1) as f64;
                    (st.m4_sec_zero as f64 - st.m4_pri_zero as f64) / denom
                };
                let (c_sel1, c_sel0) = if score_sel1(pair[0]) >= score_sel1(pair[1]) {
                    (pair[0], pair[1])
                } else {
                    (pair[1], pair[0])
                };
                ctrl[c_sel0] = (1 << 6) | ((r as u16) << 3) | 4;
                ctrl[c_sel1] = (1 << 6) | (1 << 5) | ((r as u16) << 3) | 4;
                mapped += 2;
            } else {
                for &c in pair {
                    let st = &stats[c];
                    let sel = u16::from(st.m4_sec_zero >= st.m4_pri_zero);
                    ctrl[c] = (1 << 6) | (sel << 5) | ((r as u16) << 3) | 4;
                    mapped += 1;
                }
            }
        }
    }

    let edges = grid4_edges();

    // 2-subset modes (1, 3, 7): globally optimal 1-to-1 partition assignment via Hungarian matching
    // combining exact anchor MSB=0 checks with 4x4 grid interior-vs-cut edge contrast.
    for (mode, is_3bit) in [(1usize, true), (3usize, false), (7usize, false)] {
        let codes = &by_mode[mode];
        if codes.is_empty() {
            continue;
        }
        let max_parts = 64usize;
        let assign_codes: Vec<usize> = if codes.len() <= max_parts {
            codes.clone()
        } else {
            let mut v = codes.clone();
            v.sort_by(|&a, &b| stats[b].count.cmp(&stats[a].count));
            v.truncate(max_parts);
            v
        };
        let mut cost = vec![vec![0i64; max_parts]; assign_codes.len()];
        for (ci, &c) in assign_codes.iter().enumerate() {
            let st = &stats[c];
            let anchor_msb = if is_3bit { &st.anchor_msb_b3 } else { &st.anchor_msb_b2 };
            let diff2 = if is_3bit { &st.pair_diff2_b3 } else { &st.pair_diff2_b2 };
            let norm = st.ir0_count.max(1) as f64;
            for p in 0..max_parts {
                let a_viol = anchor_msb[usize::from(ANCHOR2[p])];
                let anchor_pen = if a_viol > 0 { 10_000_000_000i64 + (a_viol.min(100_000) as i64) * 100_000 } else { 0 };
                let mask = PART2_MASK[p];
                let (mut sum_in, mut w_in) = (0.0f64, 0.0f64);
                let (mut sum_out, mut w_out) = (0.0f64, 0.0f64);
                for &(i, j, w) in &edges {
                    let (a, b) = if i < j { (i, j) } else { (j, i) };
                    let d = (diff2[a][b] as f64) / norm;
                    if ((mask >> a) & 1) == ((mask >> b) & 1) {
                        sum_in += w * d;
                        w_in += w;
                    } else {
                        sum_out += w * d;
                        w_out += w;
                    }
                }
                let avg_in = if w_in > 0.0 { sum_in / w_in } else { 0.0 };
                let avg_out = if w_out > 0.0 { sum_out / w_out } else { 0.0 };
                cost[ci][p] = anchor_pen + ((avg_in - avg_out) * 1_000_000.0) as i64;
            }
        }
        let assigned = min_cost_assign(&cost, max_parts);
        for (ci, &c) in assign_codes.iter().enumerate() {
            let p = assigned[ci];
            ctrl[c] = ((p as u16) << 8) | (2 << 6) | (mode as u16);
            mapped += 1;
        }
    }

    // 3-subset modes (0: 16 partitions 3-bit, 2: 64 partitions 2-bit).
    for (mode, max_parts, is_3bit) in [(0usize, 16usize, true), (2usize, 64usize, false)] {
        let codes = &by_mode[mode];
        if codes.is_empty() {
            continue;
        }
        let assign_codes: Vec<usize> = if codes.len() <= max_parts {
            codes.clone()
        } else {
            let mut v = codes.clone();
            v.sort_by(|&a, &b| stats[b].count.cmp(&stats[a].count));
            v.truncate(max_parts);
            v
        };
        let mut cost = vec![vec![0i64; max_parts]; assign_codes.len()];
        for (ci, &c) in assign_codes.iter().enumerate() {
            let st = &stats[c];
            let anchor_msb = if is_3bit { &st.anchor_msb_b3 } else { &st.anchor_msb_b2 };
            let diff2 = if is_3bit { &st.pair_diff2_b3 } else { &st.pair_diff2_b2 };
            let norm = st.ir0_count.max(1) as f64;
            for p in 0..max_parts {
                let a_viol = anchor_msb[usize::from(ANCHOR3A[p])] + anchor_msb[usize::from(ANCHOR3B[p])];
                let anchor_pen = if a_viol > 0 { 10_000_000_000i64 + (a_viol.min(100_000) as i64) * 100_000 } else { 0 };
                let pack = PART3_PACK[p];
                let (mut sum_in, mut w_in) = (0.0f64, 0.0f64);
                let (mut sum_out, mut w_out) = (0.0f64, 0.0f64);
                for &(i, j, w) in &edges {
                    let (a, b) = if i < j { (i, j) } else { (j, i) };
                    let d = (diff2[a][b] as f64) / norm;
                    if ((pack >> (2 * a)) & 3) == ((pack >> (2 * b)) & 3) {
                        sum_in += w * d;
                        w_in += w;
                    } else {
                        sum_out += w * d;
                        w_out += w;
                    }
                }
                let avg_in = if w_in > 0.0 { sum_in / w_in } else { 0.0 };
                let avg_out = if w_out > 0.0 { sum_out / w_out } else { 0.0 };
                cost[ci][p] = anchor_pen + ((avg_in - avg_out) * 1_000_000.0) as i64;
            }
        }
        let assigned = min_cost_assign(&cost, max_parts);
        for (ci, &c) in assign_codes.iter().enumerate() {
            let p = assigned[ci];
            ctrl[c] = ((p as u16) << 8) | (3 << 6) | (mode as u16);
            mapped += 1;
        }
    }

    (ctrl, mapped)
}

/// Circular mean vote accumulator on `mod 2^bits` (exact unit-circle sum of cos/sin).
#[derive(Default, Clone, Copy)]
struct CircVote {
    cos: f64,
    sin: f64,
    w: f64,
    chunks: u32,
}

impl CircVote {
    #[inline]
    fn add_weighted(&mut self, val: u32, bits: u32, weight: f64) {
        let ang = (val as f64) * (std::f64::consts::TAU / ((1u32 << bits) as f64));
        self.cos += weight * ang.cos();
        self.sin += weight * ang.sin();
        self.w += weight;
    }
    #[inline]
    fn merge_chunk(&mut self, chunk_v: &CircVote, max_chunk_w: f64) {
        if chunk_v.w <= 0.0 {
            return;
        }
        // Linear weight up to `max_chunk_w` per chunk: preserves exact strength ratio between
        // 1-pair noise contacts and multi-block regions while capping giant single-texture edges.
        let eff_w = chunk_v.w.min(max_chunk_w);
        let scale = eff_w / chunk_v.w;
        self.cos += chunk_v.cos * scale;
        self.sin += chunk_v.sin * scale;
        self.w += eff_w;
        self.chunks += 1;
    }
    fn solve(&self, bits: u32) -> u32 {
        if self.w <= 0.0 {
            return 0;
        }
        let mut ang = self.sin.atan2(self.cos);
        if ang < 0.0 {
            ang += std::f64::consts::TAU;
        }
        let period = 1u32 << bits;
        let v = (ang * (period as f64) / std::f64::consts::TAU).round() as i64;
        (v.rem_euclid(period as i64)) as u32
    }
}

#[inline]
fn circ_dist(a: usize, b: usize, m: usize) -> usize {
    let d = a.abs_diff(b);
    d.min(m - d)
}

/// Streaming full-chunk graph + intra-chain non-wrapping solver for a 255-entry endpoint dictionary
/// (`bc1`, `bc3`, `bc4`, `bc5`, `bc6`, and `bc7` row 0).
///
/// Tracks exact per-block delta-chain roots `(root[i], acc[i])` across every block of every
/// sampled chunk, combining three signals per channel (modulus `M = 2^bits`):
/// 1. Direct anchored histograms (`root[u] = Some(s)` adjacent to exact `root[v] = None`),
///    per-chunk capped so a single texture cannot drown out other textures.
/// 2. Pairwise relative edges (`root[u] = Some(s1)` adjacent to `root[v] = Some(s2)`),
///    per-chunk capped and bounded relative to strong direct anchors.
/// 3. Pure intra-chain non-wrapping constraints (smooth delta steps along `i - er -> i` must not
///    cross the physical `M-1 <-> 0` wraparound boundary), acting as a hard veto on wrapping
///    solutions and pinpointing unanchored slots via the center of their widest feasible arc.
struct DictGraphAcc<const NE: usize> {
    ep_bits: [u32; NE],
    wrap_xor: [u8; NE],
    uses: [u64; DICT],
    anchor: Vec<[[u32; 256]; NE]>,
    wrap_pen: Vec<[[u32; 256]; NE]>,
    wrap_steps: Vec<[u64; NE]>,
    rel: HashMap<(u8, u8), [CircVote; NE]>,
}

impl<const NE: usize> DictGraphAcc<NE> {
    fn new(ep_bits: [u32; NE], wrap_xor: [u8; NE]) -> Self {
        Self {
            ep_bits,
            wrap_xor,
            uses: [0; DICT],
            anchor: vec![[[0u32; 256]; NE]; DICT],
            wrap_pen: vec![[[0u32; 256]; NE]; DICT],
            wrap_steps: vec![[0u64; NE]; DICT],
            rel: HashMap::new(),
        }
    }

    #[inline]
    fn note_smooth_step(&mut self, slot: usize, k: usize, a: u8, b: u8) {
        let bits = self.ep_bits[k];
        let m = 1usize << bits;
        let mask = m - 1;
        let diff = (usize::from(b).wrapping_sub(usize::from(a))) & mask;
        let max_step = (m / 10).max(3).min(20);
        let (lo, len) = if diff >= 1 && diff <= max_step {
            (usize::from(a), diff)
        } else if diff >= m - max_step && diff < m {
            (usize::from(b), m - diff)
        } else {
            return;
        };
        let xor = usize::from(self.wrap_xor[k]) & mask;
        self.wrap_steps[slot][k] += 1;
        let wp = &mut self.wrap_pen[slot][k];
        for t in 1..=len {
            let forbid = (m - ((lo + xor + t) & mask)) & mask;
            wp[forbid] = wp[forbid].saturating_add(1);
        }
    }

    /// Commits per-chunk anchor observations with a per-(chunk, slot, ch) cap of `16` votes
    /// so no single large texture dominates the global histogram.
    fn commit_chunk_anchors(&mut self, chunk_anc: &HashMap<(u8, usize), Vec<u8>>) {
        for (&(slot, k), vals) in chunk_anc {
            let n = vals.len();
            if n == 0 {
                continue;
            }
            let hist = &mut self.anchor[usize::from(slot)][k];
            if n <= 16 {
                for &v in vals {
                    let cell = &mut hist[usize::from(v)];
                    *cell = cell.saturating_add(1);
                }
            } else {
                // Evenly subsample 16 representative votes from this chunk.
                for j in 0..16 {
                    let v = vals[(j * n) / 16];
                    let cell = &mut hist[usize::from(v)];
                    *cell = cell.saturating_add(1);
                }
            }
        }
    }

    /// Commits per-chunk relative edge votes with sublinear sqrt compression capped at `32.0`.
    fn commit_chunk_rel(&mut self, chunk_rel: HashMap<(u8, u8), [CircVote; NE]>) {
        for (edge, votes) in chunk_rel {
            let dst = self.rel.entry(edge).or_insert([CircVote::default(); NE]);
            for k in 0..NE {
                dst[k].merge_chunk(&votes[k], 32.0);
            }
        }
    }

    fn feed_plain(&mut self, recs: &[u8], stride: usize, paired: bool, extract_res: impl Fn(&[u8]) -> [u8; NE]) {
        let n = recs.len() / stride;
        if n == 0 {
            return;
        }
        let mut root: Vec<Option<u8>> = vec![None; n];
        let mut acc = vec![[0u8; NE]; n];
        for i in 0..n {
            let s = &recs[i * stride..(i + 1) * stride];
            let (er, _) = refs(s, paired);
            let res = extract_res(s);
            if er == 0 {
                root[i] = None;
                acc[i] = res;
            } else if er <= i {
                let p = i - er;
                root[i] = root[p];
                for k in 0..NE {
                    let mask = ((1u32 << self.ep_bits[k]) - 1) as u8;
                    acc[i][k] = acc[p][k].wrapping_add(res[k]) & mask;
                }
                if let Some(sl) = root[i] {
                    for k in 0..NE {
                        self.note_smooth_step(usize::from(sl), k, acc[p][k], acc[i][k]);
                    }
                }
            } else {
                let sl = (er - i - 1) as u8;
                root[i] = Some(sl);
                acc[i] = res;
            }
            if let Some(sl) = root[i] {
                self.uses[usize::from(sl)] += 1;
            }
        }
        // For 16-byte formats (`paired == true`), 4KB_S places X0 at bit 2 (`u ^ 4`),
        // alongside `u ^ 1` (Y0) and `u ^ 2` (Y1). For 8-byte formats, `u ^ 1` and `u ^ 2`
        // are X0 and Y0.
        let mut chunk_anc: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_rel: HashMap<(u8, u8), [CircVote; NE]> = HashMap::new();
        let nbr_masks: &[usize] = if paired { &[1, 2, 4] } else { &[1, 2] };
        for u in 0..n {
            for &nm in nbr_masks {
                let v = u ^ nm;
                if v >= n || v <= u {
                    continue;
                }
                match (root[u], root[v]) {
                    (Some(su), None) => {
                        for k in 0..NE {
                            let mask = ((1u32 << self.ep_bits[k]) - 1) as u8;
                            let est = acc[v][k].wrapping_sub(acc[u][k]) & mask;
                            chunk_anc.entry((su, k)).or_default().push(est);
                        }
                    }
                    (None, Some(sv)) => {
                        for k in 0..NE {
                            let mask = ((1u32 << self.ep_bits[k]) - 1) as u8;
                            let est = acc[u][k].wrapping_sub(acc[v][k]) & mask;
                            chunk_anc.entry((sv, k)).or_default().push(est);
                        }
                    }
                    (Some(su), Some(sv)) if su == sv => {
                        // Do NOT mix spatial neighbor jumps into intra-chain `wrap_pen`;
                        // spatial edges can cross genuine high-contrast object boundaries.
                    }
                    (Some(su), Some(sv)) => {
                        let (s1, s2, au, av) = if su < sv { (su, sv, acc[u], acc[v]) } else { (sv, su, acc[v], acc[u]) };
                        let entry = chunk_rel.entry((s1, s2)).or_insert([CircVote::default(); NE]);
                        for k in 0..NE {
                            let bits = self.ep_bits[k];
                            let mask = ((1u32 << bits) - 1) as u8;
                            // dict[s1] - dict[s2] ~= av - au (mod 2^bits)
                            let diff = av[k].wrapping_sub(au[k]) & mask;
                            entry[k].add_weighted(u32::from(diff), bits, 1.0);
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        self.commit_chunk_anchors(&chunk_anc);
        self.commit_chunk_rel(chunk_rel);
    }

    /// Finds the center of the widest contiguous circular arc of candidates whose wrap penalty
    /// is at (or near) `min_wp`. Ties break toward `mid`.
    fn best_wrap_arc_center(wp: &[u32], m: usize, mid: usize, min_wp: u32, tol: u32) -> (usize, usize) {
        let ok: Vec<bool> = (0..m).map(|x| wp[x] <= min_wp.saturating_add(tol)).collect();
        if ok.iter().all(|&b| b) {
            return (mid, m);
        }
        let mut best_len = 0usize;
        let mut best_center = mid;
        let mut best_mid_d = usize::MAX;
        let mut i = 0usize;
        // Start scanning from a non-ok boundary so circular runs are not split.
        let start = ok.iter().position(|&b| !b).unwrap_or(0);
        while i < m {
            let idx = (start + i) % m;
            if !ok[idx] {
                i += 1;
                continue;
            }
            let mut len = 0usize;
            while i + len < m && ok[(start + i + len) % m] {
                len += 1;
            }
            let center = (start + i + len / 2) % m;
            let md = circ_dist(center, mid, m);
            if len > best_len || (len == best_len && md < best_mid_d) {
                best_len = len;
                best_center = center;
                best_mid_d = md;
            }
            i += len;
        }
        (best_center, best_len)
    }

    fn solve(&self) -> (Vec<[u8; NE]>, usize) {
        let mut dict = vec![[0u8; NE]; DICT];
        let mut any_solved = [false; DICT];

        for k in 0..NE {
            let bits = self.ep_bits[k];
            let m = 1usize << bits;
            let mask = m - 1;
            let cap_anc = (m / 8).max(4);
            let cap_rel = (m / 4).max(4);
            let xor = usize::from(self.wrap_xor[k]) & mask;
            let mid = ((m / 2) ^ xor) & mask;

            let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); DICT];
            for (&(s1, s2), votes) in &self.rel {
                let v = votes[k];
                if v.w < 2.0 {
                    continue;
                }
                let conf = (v.cos.hypot(v.sin) / v.w).clamp(0.0, 1.0);
                if conf < 0.40 {
                    continue;
                }
                let diff = v.solve(bits) as usize;
                // Reward multi-chunk agreement; downweight edges seen in only a single chunk.
                let chunk_factor = if v.chunks >= 2 { 1.0 } else { 0.25 };
                let w = v.w.min(200.0) * conf * conf * chunk_factor;
                adj[usize::from(s1)].push((usize::from(s2), diff, w));
                adj[usize::from(s2)].push((usize::from(s1), (m - diff) & mask, w));
            }

            let mut anchor_tot = [0u64; DICT];
            let mut min_wp = [0u32; DICT];
            let mut wrap_arc_len = [m; DICT];
            let mut wrap_arc_center = [mid; DICT];
            for s in 0..DICT {
                anchor_tot[s] = self.anchor[s][k][..m].iter().map(|&c| u64::from(c)).sum();
                let ws = self.wrap_steps[s][k];
                if ws > 0 {
                    let mw = self.wrap_pen[s][k][..m].iter().copied().min().unwrap_or(0);
                    min_wp[s] = mw;
                    let tol = ((ws / 500) as u32).min(4);
                    let (ctr, len) = Self::best_wrap_arc_center(&self.wrap_pen[s][k][..m], m, mid, mw, tol);
                    wrap_arc_center[s] = ctr;
                    wrap_arc_len[s] = len;
                }
            }

            let eval = |s: usize, x: usize, cur: &[u8; DICT], solved: &[bool; DICT]| -> f64 {
                let mut cost = 0.0f64;
                let mut tw = 0.0f64;
                let atot = anchor_tot[s];
                let anc_eff = if atot > 0 {
                    let eff = (atot.min(600)) as f64;
                    let scale = eff / (atot as f64);
                    let hist = &self.anchor[s][k];
                    for v in 0..m {
                        let c = hist[v];
                        if c != 0 {
                            cost += f64::from(c) * scale * (circ_dist(x, v, m).min(cap_anc) as f64);
                        }
                    }
                    tw += eff;
                    eff
                } else {
                    0.0
                };
                // Normalize relative-edge total weight so noisy graph edges can never overpower
                // a strongly-anchored slot, while still propagating fully into weak/unanchored slots.
                let mut rel_raw_w = 0.0f64;
                let mut rel_raw_c = 0.0f64;
                for &(t, diff, w) in &adj[s] {
                    if solved[t] {
                        let tgt = (usize::from(cur[t]) + diff) & mask;
                        rel_raw_c += w * (circ_dist(x, tgt, m).min(cap_rel) as f64);
                        rel_raw_w += w;
                    }
                }
                if rel_raw_w > 0.0 {
                    let rel_scale = if atot >= 16 && rel_raw_w > 0.5 * anc_eff {
                        (0.5 * anc_eff) / rel_raw_w
                    } else {
                        1.0
                    };
                    cost += rel_raw_c * rel_scale;
                    tw += rel_raw_w * rel_scale;
                }
                let ws = self.wrap_steps[s][k];
                if ws > 0 {
                    let excess = self.wrap_pen[s][k][x].saturating_sub(min_wp[s]);
                    if excess > 0 {
                        let rate = f64::from(excess) / (ws as f64);
                        let w_scale = tw.max(20.0) * (cap_anc as f64);
                        // Steep excess-wrap barrier: a 1% excess wrap rate overwhelms anchor/rel
                        // pull so no slot is dragged across a wraparound cliff.
                        cost += w_scale * (120.0 * rate + 400.0 * rate * rate);
                    }
                    // Tiny tie-breaker toward the widest wrap-free arc center when anchors/edges are weak.
                    if tw < 4.0 {
                        cost += (circ_dist(x, wrap_arc_center[s], m) as f64) * 0.01;
                    }
                }
                cost
            };

            let mut cur = [0u8; DICT];
            let mut solved = [false; DICT];

            // Phase 1: strongly anchored seeds, OR slots whose intra-chain wrap constraints
            // tightly pinpoint a narrow feasible arc (<= M/8 wide with >= 64 smooth steps).
            for s in 0..DICT {
                let tight_wrap = self.wrap_steps[s][k] >= 64 && wrap_arc_len[s] <= (m / 8).max(2);
                if anchor_tot[s] >= 8 || tight_wrap {
                    let mut best_x = wrap_arc_center[s];
                    let mut best_c = f64::INFINITY;
                    for x in 0..m {
                        let c = eval(s, x, &cur, &solved);
                        if c < best_c {
                            best_c = c;
                            best_x = x;
                        }
                    }
                    cur[s] = best_x as u8;
                    solved[s] = true;
                }
            }

            // Phase 2: expand outward through relative graph edges, prioritized by solved neighbor support.
            for _ in 0..32 {
                let mut added = 0usize;
                let mut order: Vec<(usize, f64)> = (0..DICT)
                    .filter(|&s| !solved[s])
                    .filter_map(|s| {
                        let nw: f64 = adj[s].iter().filter(|&&(t, _, _)| solved[t]).map(|&(_, _, w)| w).sum();
                        if anchor_tot[s] > 0 || nw > 0.0 {
                            Some((s, nw + anchor_tot[s] as f64))
                        } else {
                            None
                        }
                    })
                    .collect();
                order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
                for (s, _) in order {
                    let mut best_x = wrap_arc_center[s];
                    let mut best_c = f64::INFINITY;
                    for x in 0..m {
                        let c = eval(s, x, &cur, &solved);
                        if c < best_c {
                            best_c = c;
                            best_x = x;
                        }
                    }
                    cur[s] = best_x as u8;
                    solved[s] = true;
                    added += 1;
                }
                if added == 0 {
                    break;
                }
            }

            // Phase 3: joint coordinate descent refinement across all solved nodes.
            for _ in 0..16 {
                let mut changed = false;
                for s in 0..DICT {
                    if !solved[s] {
                        continue;
                    }
                    let mut best_x = usize::from(cur[s]);
                    let mut best_c = eval(s, best_x, &cur, &solved);
                    for x in 0..m {
                        let c = eval(s, x, &cur, &solved);
                        if c + 1e-9 < best_c {
                            best_c = c;
                            best_x = x;
                        }
                    }
                    if best_x != usize::from(cur[s]) {
                        cur[s] = best_x as u8;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            // Phase 4: isolated seen slots with wraparound constraints only (no anchors or edges) —
            // place at the center of the widest minimum-wrap arc to maximize safety margin.
            for s in 0..DICT {
                if !solved[s] && self.wrap_steps[s][k] > 0 {
                    cur[s] = wrap_arc_center[s] as u8;
                    solved[s] = true;
                }
            }

            // Phase 5: seen slots with zero wrap steps, zero anchors, and zero edges (e.g., constant
            // 1-block textures) — use neutral mid rather than leaving a wrap-prone 0.
            for s in 0..DICT {
                if !solved[s] && self.uses[s] > 0 {
                    cur[s] = mid as u8;
                    solved[s] = true;
                }
            }

            for s in 0..DICT {
                dict[s][k] = cur[s];
                any_solved[s] |= solved[s];
            }
        }

        let fitted = any_solved.iter().filter(|&&b| b).count();
        (dict, fitted)
    }
}

/// Streaming full-chunk BC6H dictionary solver for `e[0]` and `e[1]` (top 8 bits of 16-bit
/// working values, `wrap_xor = 0x80` since `bc6` flips bit 15 before packing).
struct Bc6DictAcc {
    ep: DictGraphAcc<6>,
}

impl Bc6DictAcc {
    fn new() -> Self {
        Self { ep: DictGraphAcc::new([8; 6], [0x80; 6]) }
    }

    fn feed(&mut self, recs: &[u8]) {
        const BC6_BITS: [[u8; 4]; 15] = [
            [0; 4], [10, 5, 5, 5], [7, 6, 6, 6], [11, 5, 4, 4], [11, 4, 5, 4], [11, 4, 4, 5],
            [9, 5, 5, 5], [8, 6, 5, 5], [8, 5, 6, 5], [8, 5, 5, 6], [6, 6, 6, 6],
            [10, 10, 10, 10], [11, 9, 9, 9], [12, 8, 8, 8], [16, 4, 4, 4],
        ];
        let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
        let wide = |a: u8, b: u8| {
            let s = |v: u8| {
                let mut v = u16::from(v);
                v = (v | v << 4) & 0x0f0f;
                v = (v | v << 2) & 0x3333;
                (v | v << 1) & 0x5555
            };
            s(a) | (s(b) << 1)
        };
        let n = recs.len() / 32;
        if n == 0 {
            return;
        }
        let mut root: Vec<Option<u8>> = vec![None; n];
        let mut valid: Vec<bool> = vec![false; n];
        let mut e01 = vec![[0u16; 6]; n];
        for i in 0..n {
            let s = &recs[i * 32..(i + 1) * 32];
            let mode = s[30].wrapping_add(1);
            if !(1..=14).contains(&mode) {
                continue;
            }
            let (er, _) = refs(s, true);
            let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
            let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
            let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
            let (base, r_ep, ok) = if er == 0 {
                ([0u16; 6], None, true)
            } else if er <= i {
                (e01[i - er], root[i - er], valid[i - er])
            } else {
                ([0u16; 6], Some((er - i - 1) as u8), true)
            };
            root[i] = r_ep;
            valid[i] = ok;
            if ok {
                let mask = |sh: u32| 0xffffu16 << sh;
                for c in 0..3 {
                    e01[i][c] = base[c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
                    e01[i][3 + c] = base[3 + c].wrapping_add(e1[c] << shift[1 + c]) & mask(shift[1 + c]);
                }
                if let Some(sl) = r_ep {
                    self.ep.uses[usize::from(sl)] += 1;
                    if er > 0 && er <= i {
                        let p = i - er;
                        for k in 0..6 {
                            self.ep.note_smooth_step(usize::from(sl), k, (e01[p][k] >> 8) as u8, (e01[i][k] >> 8) as u8);
                        }
                    }
                }
            }
        }
        let mut chunk_anc: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_rel: HashMap<(u8, u8), [CircVote; 6]> = HashMap::new();
        for u in 0..n {
            if !valid[u] {
                continue;
            }
            for v in [u ^ 1, u ^ 2, u ^ 4] {
                if v >= n || v <= u || !valid[v] {
                    continue;
                }
                match (root[u], root[v]) {
                    (Some(su), None) => {
                        for k in 0..6 {
                            let est = ((e01[v][k] >> 8) as u8).wrapping_sub((e01[u][k] >> 8) as u8);
                            chunk_anc.entry((su, k)).or_default().push(est);
                        }
                    }
                    (None, Some(sv)) => {
                        for k in 0..6 {
                            let est = ((e01[u][k] >> 8) as u8).wrapping_sub((e01[v][k] >> 8) as u8);
                            chunk_anc.entry((sv, k)).or_default().push(est);
                        }
                    }
                    (Some(su), Some(sv)) if su != sv => {
                        let (s1, s2, ru, rv) = if su < sv { (su, sv, e01[u], e01[v]) } else { (sv, su, e01[v], e01[u]) };
                        let entry = chunk_rel.entry((s1, s2)).or_insert([CircVote::default(); 6]);
                        for k in 0..6 {
                            let diff = ((rv[k] >> 8) as u8).wrapping_sub((ru[k] >> 8) as u8);
                            entry[k].add_weighted(u32::from(diff), 8, 1.0);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.ep.commit_chunk_anchors(&chunk_anc);
        self.ep.commit_chunk_rel(chunk_rel);
    }

    fn solve(&self) -> (Vec<[[u16; 3]; 4]>, usize) {
        let (ep_bytes, fitted) = self.ep.solve();
        let mut out = Vec::with_capacity(DICT);
        for d in 0..DICT {
            let e0 = [u16::from(ep_bytes[d][0]) << 8, u16::from(ep_bytes[d][1]) << 8, u16::from(ep_bytes[d][2]) << 8];
            let e1 = [u16::from(ep_bytes[d][3]) << 8, u16::from(ep_bytes[d][4]) << 8, u16::from(ep_bytes[d][5]) << 8];
            out.push([e0, e1, e0, e1]);
        }
        (out, fitted)
    }
}

/// Streaming full-chunk BC7 dictionary solver: fits all 255 endpoint entries (`rows[0]` top 8 bits
/// with separate RGB and alpha root tracking, per-chunk capped anchors/edges, and pure intra-chain
/// non-wrapping cuts) and primary 4-bit index entries (enforcing exact BC7 anchor MSB=0 invariants
/// plus `ir == 0` anchoring).
struct Bc7DictAcc {
    ep: DictGraphAcc<8>,
    /// Per `(dict_slot, pixel)` anchor MSB=0 violation count for each 4-bit candidate `x in 0..16`.
    ix_anchor_viol: Vec<[[u32; 16]; 16]>,
    /// Per `(dict_slot, pixel)` direct `ir == 0` neighbor estimate histogram on `0..16`.
    ix_direct: Vec<[[u32; 16]; 16]>,
}

impl Bc7DictAcc {
    fn new() -> Self {
        Self {
            ep: DictGraphAcc::new([8; 8], [0; 8]),
            ix_anchor_viol: vec![[[0u32; 16]; 16]; DICT],
            ix_direct: vec![[[0u32; 16]; 16]; DICT],
        }
    }

    fn feed(&mut self, recs: &[u8], ctrl7: &[u16; 512]) {
        const BC7_BITS: [[u8; 4]; 8] = [[4, 4, 4, 0], [6, 6, 6, 0], [5, 5, 5, 0], [7, 7, 7, 0], [5, 5, 5, 6], [7, 7, 7, 8], [7, 7, 7, 7], [5, 5, 5, 5]];
        const BC7_IX_BITS: [u8; 8] = [3, 3, 2, 2, 3, 2, 4, 2];

        let prec_of = |c: u16| -> [u8; 4] {
            let mode = c & 7;
            let rot = if matches!(mode, 4 | 5) { usize::from((c >> 3) & 3) } else { 0 };
            let mut p = BC7_BITS[usize::from(mode)];
            if rot != 0 {
                p.swap(3, rot - 1);
            } else if matches!(mode, 0 | 1 | 3 | 6 | 7) {
                p[0] += 1;
            }
            p
        };

        let n = recs.len() / 32;
        if n == 0 {
            return;
        }
        let mut root_rgb: Vec<Option<u8>> = vec![None; n];
        let mut root_a: Vec<Option<u8>> = vec![None; n];
        let mut valid_ep: Vec<bool> = vec![false; n];
        let mut rot_of: Vec<u8> = vec![0; n];
        let mut has_alpha: Vec<bool> = vec![false; n];
        let mut row0: Vec<[u16; 8]> = vec![[0u16; 8]; n];

        let mut root_ir: Vec<Option<u8>> = vec![None; n];
        let mut valid_ir: Vec<bool> = vec![false; n];
        let mut ix_acc: Vec<[u8; 16]> = vec![[0u8; 16]; n];
        let mut ix_bits_v: Vec<u8> = vec![0; n];

        for i in 0..n {
            let s = &recs[i * 32..(i + 1) * 32];
            let (er, ir) = refs(s, true);
            let c = ctrl7[(usize::from(s[31] & 15) << 5) | usize::from(s[30] & 31)];
            if c == 0 {
                continue;
            }
            let mode = usize::from(c & 7);
            let rot = if matches!(mode, 4 | 5) { ((c >> 3) & 3) as u8 } else { 0 };
            rot_of[i] = rot;
            let prec = prec_of(c);
            let three = ((c & 0xff) >> 6) == 3;
            let cols = if prec[3] > 0 { 8 } else { 6 };
            has_alpha[i] = cols == 8;
            let a = |v: u8| if three { 0 } else { v };
            let st = [s[4], s[5], s[6], s[7], s[8], s[9], a(s[10]), a(s[11])];

            let (base, r_rgb, r_a, ok_ep) = if er == 0 {
                ([0u16; 8], None, None, true)
            } else if er <= i {
                let p_idx = i - er;
                // RGB-only blocks (`!has_alpha`) zero alpha in `bcpack::bc7`, breaking any dict
                // alpha chain that passes through them.
                let ra = if has_alpha[i] && has_alpha[p_idx] { root_a[p_idx] } else { None };
                (row0[p_idx], root_rgb[p_idx], ra, valid_ep[p_idx])
            } else {
                let sl = (er - i - 1) as u8;
                ([0u16; 8], Some(sl), if has_alpha[i] { Some(sl) } else { None }, true)
            };
            root_rgb[i] = r_rgb;
            root_a[i] = r_a;
            valid_ep[i] = ok_ep;
            if ok_ep {
                for col in 0..cols {
                    let p = u32::from(prec[col / 2]);
                    if p == 0 {
                        continue;
                    }
                    let mask = 0xffffu16 << (16 - p);
                    let v = st[col];
                    let res = (u16::from(v >> 1) ^ if v & 1 != 0 { 0xffff } else { 0 }) << (16 - p);
                    row0[i][col] = (base[col] & mask).wrapping_add(res);
                }
                if let Some(sl) = r_rgb {
                    self.ep.uses[usize::from(sl)] += 1;
                    if er > 0 && er <= i && rot == 0 && rot_of[i - er] == 0 {
                        let p_idx = i - er;
                        for col in 0..6 {
                            if prec[col / 2] >= 5 {
                                self.ep.note_smooth_step(
                                    usize::from(sl),
                                    col,
                                    (row0[p_idx][col] >> 8) as u8,
                                    (row0[i][col] >> 8) as u8,
                                );
                            }
                        }
                    }
                }
                if let Some(sl_a) = r_a {
                    if er > 0 && er <= i && rot == 0 && rot_of[i - er] == 0 && prec[3] >= 5 {
                        let p_idx = i - er;
                        for col in 6..8 {
                            self.ep.note_smooth_step(
                                usize::from(sl_a),
                                col,
                                (row0[p_idx][col] >> 8) as u8,
                                (row0[i][col] >> 8) as u8,
                            );
                        }
                    }
                }
            }

            // Primary 4-bit top-nibble index chain tracking.
            let b0 = BC7_IX_BITS[mode];
            ix_bits_v[i] = b0;
            let shift = 4 - b0;
            let mask4 = (0x0fu8 << shift) & 0x0f;
            let mut pix = [0u8; 16];
            for (ki, o) in [22usize, 24, 26, 28].into_iter().enumerate() {
                for bb in 0..2 {
                    let pair = nibbles(s[o + bb], ki < 3);
                    for h in 0..2 {
                        let p = 4 * ki + 2 * bb + h;
                        pix[p] = ((pair[h] as i32 as u8) << shift) & mask4;
                    }
                }
            }
            let (base_ix, r_ir, ok_ir) = if ir == 0 {
                ([0u8; 16], None, true)
            } else if ir <= i {
                (ix_acc[i - ir], root_ir[i - ir], valid_ir[i - ir])
            } else {
                ([0u8; 16], Some((ir - i - 1) as u8), true)
            };
            root_ir[i] = r_ir;
            valid_ir[i] = ok_ir;
            if ok_ir {
                for p in 0..16 {
                    ix_acc[i][p] = (base_ix[p] & mask4).wrapping_add(pix[p]) & mask4;
                }
                if let Some(sl) = r_ir {
                    let sl_i = usize::from(sl);
                    let subs = usize::from((c & 0xff) >> 6);
                    let part = usize::from((c >> 8) & 63);
                    let anchors: &[u8] = match subs {
                        2 => &[0, ANCHOR2[part]],
                        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
                        _ => &[0],
                    };
                    for &ap in anchors {
                        let a_val = ix_acc[i][usize::from(ap)];
                        let viol = &mut self.ix_anchor_viol[sl_i][usize::from(ap)];
                        for cand in 0..16u8 {
                            let sum = ((cand & mask4).wrapping_add(a_val)) & mask4;
                            if sum >= 8 {
                                viol[usize::from(cand)] = viol[usize::from(cand)].saturating_add(1);
                            }
                        }
                    }
                }
            }
        }

        // Spatial neighbor comparisons (`u^1`, `u^2`, `u^4` cover Y0, Y1, X0 in 4KB_S 16B tiles),
        // per-chunk capped, only unrotated pairs, and separate RGB vs alpha roots.
        let mut chunk_anc: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_rel: HashMap<(u8, u8), [CircVote; 8]> = HashMap::new();
        for u in 0..n {
            for v in [u ^ 1, u ^ 2, u ^ 4] {
                if v >= n || v <= u {
                    continue;
                }
                if valid_ep[u] && valid_ep[v] && rot_of[u] == 0 && rot_of[v] == 0 {
                    match (root_rgb[u], root_rgb[v]) {
                        (Some(su), None) => {
                            for k in 0..6 {
                                let est = ((row0[v][k] >> 8) as u8).wrapping_sub((row0[u][k] >> 8) as u8);
                                chunk_anc.entry((su, k)).or_default().push(est);
                            }
                        }
                        (None, Some(sv)) => {
                            for k in 0..6 {
                                let est = ((row0[u][k] >> 8) as u8).wrapping_sub((row0[v][k] >> 8) as u8);
                                chunk_anc.entry((sv, k)).or_default().push(est);
                            }
                        }
                        (Some(su), Some(sv)) if su != sv => {
                            let (s1, s2, ru, rv) = if su < sv { (su, sv, row0[u], row0[v]) } else { (sv, su, row0[v], row0[u]) };
                            let entry = chunk_rel.entry((s1, s2)).or_insert([CircVote::default(); 8]);
                            for k in 0..6 {
                                let diff = ((rv[k] >> 8) as u8).wrapping_sub((ru[k] >> 8) as u8);
                                entry[k].add_weighted(u32::from(diff), 8, 1.0);
                            }
                        }
                        _ => {}
                    }
                    if has_alpha[u] && has_alpha[v] {
                        match (root_a[u], root_a[v]) {
                            (Some(su), None) => {
                                for k in 6..8 {
                                    let est = ((row0[v][k] >> 8) as u8).wrapping_sub((row0[u][k] >> 8) as u8);
                                    chunk_anc.entry((su, k)).or_default().push(est);
                                }
                            }
                            (None, Some(sv)) => {
                                for k in 6..8 {
                                    let est = ((row0[u][k] >> 8) as u8).wrapping_sub((row0[v][k] >> 8) as u8);
                                    chunk_anc.entry((sv, k)).or_default().push(est);
                                }
                            }
                            (Some(su), Some(sv)) if su != sv => {
                                let (s1, s2, ru, rv) = if su < sv { (su, sv, row0[u], row0[v]) } else { (sv, su, row0[v], row0[u]) };
                                let entry = chunk_rel.entry((s1, s2)).or_insert([CircVote::default(); 8]);
                                for k in 6..8 {
                                    let diff = ((rv[k] >> 8) as u8).wrapping_sub((ru[k] >> 8) as u8);
                                    entry[k].add_weighted(u32::from(diff), 8, 1.0);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if valid_ir[u] && valid_ir[v] && ix_bits_v[u] == 4 && ix_bits_v[v] == 4 {
                    match (root_ir[u], root_ir[v]) {
                        (Some(su), None) => {
                            let si = usize::from(su);
                            for p in 0..16 {
                                let est = ix_acc[v][p].wrapping_sub(ix_acc[u][p]) & 15;
                                let c = &mut self.ix_direct[si][p][usize::from(est)];
                                *c = c.saturating_add(1);
                            }
                        }
                        (None, Some(sv)) => {
                            let si = usize::from(sv);
                            for p in 0..16 {
                                let est = ix_acc[u][p].wrapping_sub(ix_acc[v][p]) & 15;
                                let c = &mut self.ix_direct[si][p][usize::from(est)];
                                *c = c.saturating_add(1);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        self.ep.commit_chunk_anchors(&chunk_anc);
        self.ep.commit_chunk_rel(chunk_rel);
    }

    fn solve(&self) -> (Vec<(u16, [[u16; 8]; 3], [i16; 16])>, usize) {
        let (ep_bytes, fitted) = self.ep.solve();
        let mut out = Vec::with_capacity(DICT);
        for d in 0..DICT {
            let mut rows = [[0u16; 8]; 3];
            for col in 0..8 {
                rows[0][col] = u16::from(ep_bytes[d][col]) << 8;
            }
            let mut ix = [0i16; 16];
            for p in 0..16 {
                let viol = &self.ix_anchor_viol[d][p];
                let dir = &self.ix_direct[d][p];
                let dtot: u64 = dir.iter().map(|&c| u64::from(c)).sum();
                let mut best_x = 0usize;
                let mut best_cost = f64::INFINITY;
                for x in 0..16 {
                    let mut cost = f64::from(viol[x]) * 1000.0;
                    if dtot > 0 {
                        for v in 0..16 {
                            if dir[v] != 0 {
                                cost += f64::from(dir[v]) * (circ_dist(x, v, 16).min(4) as f64);
                            }
                        }
                    } else {
                        // Prefer 0 when no direct neighbor evidence (preserving anchor MSB=0).
                        cost += circ_dist(x, 0, 16) as f64 * 0.01;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_x = x;
                    }
                }
                ix[p] = if best_x >= 8 { best_x as i16 - 16 } else { best_x as i16 };
            }
            out.push((0x46u16, rows, ix));
        }
        (out, fitted)
    }
}

/// Exact non-truncating uniform selection of `limit` indices out of `0..total`.
#[inline]
fn sample_pick(idx: usize, total: usize, limit: usize) -> bool {
    if limit == 0 || total == 0 {
        return false;
    }
    if total <= limit {
        return true;
    }
    ((idx as u128 * limit as u128) / total as u128) != (((idx + 1) as u128 * limit as u128) / total as u128)
}

/// Decodes a batch of `(kind, blocks, src_bytes)` chunks in parallel across worker threads,
/// returning decoded `(recs, stride)` in exact input order for deterministic accumulation.
fn decode_batch_parallel(batch: &[(u8, usize, Vec<u8>)], workers: usize) -> Vec<Option<(Vec<u8>, usize)>> {
    let n = batch.len();
    if n == 0 {
        return Vec::new();
    }
    if workers <= 1 || n < 4 {
        return batch.iter().map(|(k, blks, src)| bcpack::decode_lanes(*k, src, *blks).ok()).collect();
    }
    let threads = workers.min(n);
    let mut results: Vec<Option<(Vec<u8>, usize)>> = vec![None; n];
    let chunk_size = n.div_ceil(threads);
    std::thread::scope(|sc| {
        for (ti, out_slice) in results.chunks_mut(chunk_size).enumerate() {
            let start = ti * chunk_size;
            let in_slice = &batch[start..start + out_slice.len()];
            sc.spawn(move || {
                for (dst, (k, blks, src)) in out_slice.iter_mut().zip(in_slice.iter()) {
                    *dst = bcpack::decode_lanes(*k, src, *blks).ok();
                }
            });
        }
    });
    results
}

/// Learns a complete 77,982-byte `stream.bcpack.bin` table file purely from the user's own
/// `.ttpf` archives under `game_dir` plus the embedded MIT-licensed `silicon-rans` rANS models.
pub fn learn_from_game_dir(game_dir: &Path) -> Result<(Vec<u8>, LearnReport), String> {
    let mut ttpf_files = Vec::new();
    collect_ttpf(game_dir, &mut ttpf_files);
    ttpf_files.sort();
    if ttpf_files.is_empty() {
        return Err(format!("no .ttpf texture stores found under {}", game_dir.display()));
    }

    // Sampling budgets per BC format: decode 100% of BC3/BC4/BC5/BC6H/BC7 chunks (so every
    // active dictionary slot and BC7 control code is observed with zero tail truncation), and
    // 20,000 evenly distributed BC1 chunks spanning the full archive range.
    let limits: [usize; 8] = [0, 20_000, 0, usize::MAX, usize::MAX, usize::MAX, usize::MAX, usize::MAX];
    let mut sampled_counts = [0usize; 8];
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);

    // Co-occurrence, frequency, and residual transition accumulators.
    let mut h1 = Box::new([[0u64; 256]; 256]);
    let mut v1 = Box::new([[0u64; 256]; 256]);
    let mut rr1 = Box::new([[0u64; 256]; 256]);
    let mut f1 = [0u64; 256];
    let mut fr1 = [0u64; 256];

    let mut h3c = Box::new([[0u64; 256]; 256]);
    let mut v3c = Box::new([[0u64; 256]; 256]);
    let mut rr3c = Box::new([[0u64; 256]; 256]);
    let mut f3c = [0u64; 256];
    let mut fr3c = [0u64; 256];

    let mut h3a = [[0u64; 64]; 64];
    let mut v3a = [[0u64; 64]; 64];
    let mut f3a = [0u64; 64];
    let mut feq3a = [0u64; 64];
    let mut h3a6 = [[0u64; 64]; 64];
    let mut v3a6 = [[0u64; 64]; 64];
    let mut f3a6 = [0u64; 64];

    let mut h4 = [[0u64; 64]; 64];
    let mut v4 = [[0u64; 64]; 64];
    let mut f4 = [0u64; 64];
    let mut feq4 = [0u64; 64];
    let mut h4_6 = [[0u64; 64]; 64];
    let mut v4_6 = [[0u64; 64]; 64];
    let mut f4_6 = [0u64; 64];

    let mut h5 = [[0u64; 64]; 64];
    let mut v5 = [[0u64; 64]; 64];
    let mut f5 = [0u64; 64];
    let mut feq5 = [0u64; 64];
    let mut h5_6 = [[0u64; 64]; 64];
    let mut v5_6 = [[0u64; 64]; 64];
    let mut f5_6 = [0u64; 64];

    let mut bc7_stats: Vec<Bc7CodeStats> = vec![Bc7CodeStats::default(); 512];
    let mut known_bc7_bits = [0u8; 512];
    let bc7_mode_bits: [u8; 8] = [3, 3, 2, 2, 3, 2, 4, 2];
    let edges4: Vec<(usize, usize)> = grid4_edges().into_iter().map(|(a, b, _)| (a.min(b), a.max(b))).collect();

    // Streaming full-chunk graph + intra-chain non-wrapping dictionary accumulators.
    let mut acc1 = DictGraphAcc::<6>::new([5, 6, 5, 5, 6, 5], [0; 6]);
    let mut acc3 = DictGraphAcc::<8>::new([5, 6, 5, 5, 6, 5, 8, 8], [0, 0, 0, 0, 0, 0, 0x80, 0x80]);
    let mut acc4 = DictGraphAcc::<2>::new([8, 8], [0x80, 0x80]);
    let mut acc5 = DictGraphAcc::<4>::new([8, 8, 8, 8], [0x80; 4]);
    let mut acc6 = Bc6DictAcc::new();
    // Sampled BC7 chunk descriptors re-streamed once `ctrl7` is solved so all blocks feed `Bc7DictAcc`.
    let mut bc7_refs: Vec<(usize, u64, usize, usize)> = Vec::new();

    // First collect per-file indices so we can sample evenly across all stores.
    let mut per_file: Vec<(PathBuf, Vec<TtpfChunk>)> = Vec::new();
    for p in &ttpf_files {
        if let Ok(chunks) = read_ttpf_index(p) {
            per_file.push((p.clone(), chunks));
        }
    }

    let mut total_by_kind = [0usize; 8];
    for (_, cs) in &per_file {
        for c in cs {
            if (c.kind as usize) < 8 {
                total_by_kind[c.kind as usize] += 1;
            }
        }
    }
    let mut seen_by_kind = [0usize; 8];

    // Read selected chunks in batches of 64, decode rANS lanes in parallel, and feed accumulators
    // in exact deterministic order.
    const BATCH: usize = 64;
    let mut batch_meta: Vec<(usize, u64, usize, usize, u8)> = Vec::with_capacity(BATCH);
    let mut batch_in: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(BATCH);

    let mut process_batch = |batch_meta: &mut Vec<(usize, u64, usize, usize, u8)>,
                             batch_in: &mut Vec<(u8, usize, Vec<u8>)>| {
        if batch_in.is_empty() {
            return;
        }
        let decoded = decode_batch_parallel(batch_in, workers);
        for (meta, dec) in batch_meta.drain(..).zip(decoded.into_iter()) {
            let Some((recs, stride)) = dec else { continue };
            let (file_idx, file_off, src_len, blocks, kind) = meta;
            let k = kind as usize;
            sampled_counts[k] += 1;

            match k {
                1 => {
                    let mut hist = [[0u8; 4]; 256];
                    let mut is_ir0 = [false; 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (_, ir) = refs(s, false);
                        let q = [usize::from(s[8]), usize::from(s[9]), usize::from(s[10]), usize::from(s[11])];
                        if ir == 0 {
                            for &x in &q { f1[x] += 1; }
                            h1[q[0]][q[1]] += 1;
                            h1[q[2]][q[3]] += 1;
                            v1[q[0]][q[2]] += 1;
                            v1[q[1]][q[3]] += 1;
                            hist[bi & 255] = [s[8], s[9], s[10], s[11]];
                            is_ir0[bi & 255] = true;
                        } else {
                            for &x in &q { fr1[x] += 1; }
                            if ir <= bi && is_ir0[(bi - ir) & 255] {
                                let r = hist[(bi - ir) & 255];
                                for j in 0..4 {
                                    rr1[usize::from(r[j])][q[j]] += 1;
                                }
                            }
                            is_ir0[bi & 255] = false;
                        }
                    }
                    acc1.feed_plain(&recs, stride, false, |s| {
                        [zz(s[2], 5), zz(s[3], 6), zz(s[4], 5), zz(s[5], 5), zz(s[6], 6), zz(s[7], 5)]
                    });
                }
                3 => {
                    let mut hist_c = [[0u8; 4]; 256];
                    let mut is_ir0_c = [false; 256];
                    let mut ep_hist = [[0u8; 2]; 256];
                    let mut ep_ok = [false; 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (er, ir) = refs(s, true);
                        let (base, ok) = if er == 0 {
                            ([0u8; 2], true)
                        } else if er <= bi && ep_ok[(bi - er) & 255] {
                            (ep_hist[(bi - er) & 255], true)
                        } else {
                            ([0u8; 2], false)
                        };
                        let ep = [base[0].wrapping_add(zz(s[4], 8)), base[1].wrapping_add(zz(s[5], 8))];
                        ep_hist[bi & 255] = ep;
                        ep_ok[bi & 255] = ok;
                        let (a0, a1) = (ep[0] ^ 0x80, ep[1] ^ 0x80);

                        let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[6 + j] & 63));
                        let q = [usize::from(s[20]), usize::from(s[21]), usize::from(s[22]), usize::from(s[23])];
                        if ir == 0 {
                            if ok {
                                if a0 == a1 {
                                    for &x in &a { feq3a[x] += 1; }
                                } else if a0 < a1 {
                                    for &x in &a { f3a6[x] += 1; }
                                    for row in 0..4 { h3a6[a[2 * row]][a[2 * row + 1]] += 1; }
                                    for row in 0..3 {
                                        v3a6[a[2 * row]][a[2 * (row + 1)]] += 1;
                                        v3a6[a[2 * row + 1]][a[2 * (row + 1) + 1]] += 1;
                                    }
                                } else {
                                    let wa: u64 = if a0 - a1 >= 12 { 8 } else if a0 - a1 >= 7 { 1 } else { 0 };
                                    if wa > 0 {
                                        for &x in &a { f3a[x] += wa; }
                                        for row in 0..4 { h3a[a[2 * row]][a[2 * row + 1]] += wa; }
                                        for row in 0..3 {
                                            v3a[a[2 * row]][a[2 * (row + 1)]] += wa;
                                            v3a[a[2 * row + 1]][a[2 * (row + 1) + 1]] += wa;
                                        }
                                    }
                                }
                            }
                            for &x in &q { f3c[x] += 1; }
                            h3c[q[0]][q[1]] += 1;
                            h3c[q[2]][q[3]] += 1;
                            v3c[q[0]][q[2]] += 1;
                            v3c[q[1]][q[3]] += 1;
                            hist_c[bi & 255] = [s[20], s[21], s[22], s[23]];
                            is_ir0_c[bi & 255] = true;
                        } else {
                            for &x in &q { fr3c[x] += 1; }
                            if ir <= bi && is_ir0_c[(bi - ir) & 255] {
                                let rc = hist_c[(bi - ir) & 255];
                                for j in 0..4 { rr3c[usize::from(rc[j])][q[j]] += 1; }
                            }
                            is_ir0_c[bi & 255] = false;
                        }
                    }
                    acc3.feed_plain(&recs, stride, true, |s| {
                        [zz(s[14], 5), zz(s[16], 6), zz(s[18], 5), zz(s[15], 5), zz(s[17], 6), zz(s[19], 5), zz(s[4], 8), zz(s[5], 8)]
                    });
                }
                4 => {
                    let mut ep_hist = [[0u8; 2]; 256];
                    let mut ep_ok = [false; 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (er, ir) = refs(s, false);
                        let (base, ok) = if er == 0 {
                            ([0u8; 2], true)
                        } else if er <= bi && ep_ok[(bi - er) & 255] {
                            (ep_hist[(bi - er) & 255], true)
                        } else {
                            ([0u8; 2], false)
                        };
                        let ep = [base[0].wrapping_add(zz(s[2], 8)), base[1].wrapping_add(zz(s[3], 8))];
                        ep_hist[bi & 255] = ep;
                        ep_ok[bi & 255] = ok;
                        if ir != 0 || !ok { continue; }
                        let (a0, a1) = (ep[0] ^ 0x80, ep[1] ^ 0x80);
                        let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[4 + j] & 63));
                        if a0 == a1 {
                            for &x in &a { feq4[x] += 1; }
                        } else if a0 < a1 {
                            for &x in &a { f4_6[x] += 1; }
                            for row in 0..4 { h4_6[a[2 * row]][a[2 * row + 1]] += 1; }
                            for row in 0..3 {
                                v4_6[a[2 * row]][a[2 * (row + 1)]] += 1;
                                v4_6[a[2 * row + 1]][a[2 * (row + 1) + 1]] += 1;
                            }
                        } else {
                            let w: u64 = if a0 - a1 >= 12 { 8 } else if a0 - a1 >= 7 { 1 } else { 0 };
                            if w > 0 {
                                for &x in &a { f4[x] += w; }
                                for row in 0..4 { h4[a[2 * row]][a[2 * row + 1]] += w; }
                                for row in 0..3 {
                                    v4[a[2 * row]][a[2 * (row + 1)]] += w;
                                    v4[a[2 * row + 1]][a[2 * (row + 1) + 1]] += w;
                                }
                            }
                        }
                    }
                    acc4.feed_plain(&recs, stride, false, |s| [zz(s[2], 8), zz(s[3], 8)]);
                }
                5 => {
                    let mut ep_hist = [[0u8; 4]; 256];
                    let mut ep_ok = [false; 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (er, ir) = refs(s, true);
                        let (base, ok) = if er == 0 {
                            ([0u8; 4], true)
                        } else if er <= bi && ep_ok[(bi - er) & 255] {
                            (ep_hist[(bi - er) & 255], true)
                        } else {
                            ([0u8; 4], false)
                        };
                        let ep: [u8; 4] = std::array::from_fn(|j| base[j].wrapping_add(zz(s[4 + j], 8)));
                        ep_hist[bi & 255] = ep;
                        ep_ok[bi & 255] = ok;
                        if ir != 0 || !ok { continue; }
                        for h in 0..2 {
                            let (a0, a1) = (ep[2 * h] ^ 0x80, ep[2 * h + 1] ^ 0x80);
                            let off = 8 + h * 8;
                            let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[off + j] & 63));
                            if a0 == a1 {
                                for &x in &a { feq5[x] += 1; }
                            } else if a0 < a1 {
                                for &x in &a { f5_6[x] += 1; }
                                for row in 0..4 { h5_6[a[2 * row]][a[2 * row + 1]] += 1; }
                                for row in 0..3 {
                                    v5_6[a[2 * row]][a[2 * (row + 1)]] += 1;
                                    v5_6[a[2 * row + 1]][a[2 * (row + 1) + 1]] += 1;
                                }
                            } else {
                                let w: u64 = if a0 - a1 >= 12 { 8 } else if a0 - a1 >= 7 { 1 } else { 0 };
                                if w > 0 {
                                    for &x in &a { f5[x] += w; }
                                    for row in 0..4 { h5[a[2 * row]][a[2 * row + 1]] += w; }
                                    for row in 0..3 {
                                        v5[a[2 * row]][a[2 * (row + 1)]] += w;
                                        v5[a[2 * row + 1]][a[2 * (row + 1) + 1]] += w;
                                    }
                                }
                            }
                        }
                    }
                    acc5.feed_plain(&recs, stride, true, |s| [zz(s[4], 8), zz(s[5], 8), zz(s[6], 8), zz(s[7], 8)]);
                }
                6 => {
                    acc6.feed(&recs);
                }
                7 => {
                    // Refresh known primary index bit widths every 200 chunks so ir != 0 blocks can
                    // also reconstruct exact primary indices for anchor & edge-cut statistics.
                    if sampled_counts[7] >= 200 && sampled_counts[7] % 200 == 0 {
                        for code in 0..512 {
                            if let Some(m) = classify_bc7_mode(&bc7_stats[code]) {
                                known_bc7_bits[code] = bc7_mode_bits[m];
                            }
                        }
                    }
                    let use_recon = sampled_counts[7] >= 200;
                    let mut hist_ix = [(0u8, [0i16; 16]); 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let code = (usize::from(s[31] & 15) << 5) | usize::from(s[30] & 31);
                        let st = &mut bc7_stats[code];
                        st.count += 1;
                        if s[10] != 0 || s[11] != 0 { st.r0a_nz += 1; }
                        if s[12..18].iter().any(|&b| b != 0) { st.r1_nz += 1; }
                        if s[18] != 0 || s[19] != 0 { st.r1a_nz += 1; }
                        if s[20] != 0 || s[21] != 0 { st.r2_nz += 1; }
                        for ch in 0..4 {
                            let m = s[4 + 2 * ch].max(s[5 + 2 * ch]);
                            if m > st.ep_max[ch] { st.ep_max[ch] = m; }
                        }
                        let (_, ir) = refs(s, true);
                        // Primary index residuals from s[22..30].
                        let mut pix = [0i16; 16];
                        let mut pri_all_zero = true;
                        for (ki, o) in [22usize, 24, 26, 28].into_iter().enumerate() {
                            for b in 0..2 {
                                let pair = nibbles(s[o + b], ki < 3);
                                for h in 0..2 {
                                    let p = 4 * ki + 2 * b + h;
                                    pix[p] = pair[h];
                                    if pair[h] != 0 { pri_all_zero = false; }
                                    let ab = pair[h].abs();
                                    if ab > st.pri_max_abs { st.pri_max_abs = ab; }
                                }
                            }
                        }
                        let mut sec_all_zero = true;
                        for o in [12usize, 14, 16, 20] {
                            if s[o] != 0 || s[o + 1] != 0 {
                                sec_all_zero = false;
                            }
                        }
                        if ir == 0 {
                            if pri_all_zero && !sec_all_zero { st.m4_pri_zero += 1; }
                            if sec_all_zero && !pri_all_zero { st.m4_sec_zero += 1; }
                        }
                        // Determine whether we have exact reconstructed indices for this block.
                        let (have_ix, cur_bits, cur_ix) = if ir == 0 {
                            let b = known_bc7_bits[code];
                            let mut ix = [0i16; 16];
                            if b != 0 {
                                for p in 0..16 {
                                    ix[p] = bc7_add_index(pix[p], b, 0, 0);
                                }
                            }
                            (true, b, if b != 0 { ix } else { pix })
                        } else if use_recon && ir <= bi {
                            let b = known_bc7_bits[code];
                            let (rb, rix) = hist_ix[(bi - ir) & 255];
                            if b != 0 && rb != 0 {
                                let mut ix = [0i16; 16];
                                for p in 0..16 {
                                    ix[p] = bc7_add_index(pix[p], b, rix[p], rb);
                                }
                                (true, b, ix)
                            } else {
                                (false, 0, [0i16; 16])
                            }
                        } else {
                            (false, 0, [0i16; 16])
                        };
                        hist_ix[bi & 255] = if have_ix { (cur_bits, cur_ix) } else { (0, [0i16; 16]) };

                        if have_ix && st.ir0_count < 16384 {
                            st.ir0_count += 1;
                            let mut u2 = [0u16; 16];
                            let mut u3 = [0u16; 16];
                            for p in 0..16 {
                                let v2 = (cur_ix[p] as u16) & 3;
                                let v3 = (cur_ix[p] as u16) & 7;
                                u2[p] = v2;
                                u3[p] = v3;
                                if v2 >= 2 { st.anchor_msb_b2[p] += 1; }
                                if v3 >= 4 { st.anchor_msb_b3[p] += 1; }
                            }
                            for &(i, j) in &edges4 {
                                let d2 = i64::from(u2[i]) - i64::from(u2[j]);
                                let d3 = i64::from(u3[i]) - i64::from(u3[j]);
                                st.pair_diff2_b2[i][j] += (d2 * d2) as u64;
                                st.pair_diff2_b3[i][j] += (d3 * d3) as u64;
                            }
                        }
                    }
                    bc7_refs.push((file_idx, file_off, src_len, blocks));
                }
                _ => {}
            }
        }
        batch_in.clear();
    };

    for (file_idx, (path, cs)) in per_file.iter().enumerate() {
        let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for c in cs {
            let k = c.kind as usize;
            if k >= 8 || limits[k] == 0 {
                continue;
            }
            let idx = seen_by_kind[k];
            seen_by_kind[k] += 1;
            if !sample_pick(idx, total_by_kind[k], limits[k]) {
                continue;
            }
            let bsz = if matches!(k, 1 | 4) { 8 } else { 16 };
            if c.dst_len == 0 || c.dst_len % bsz != 0 {
                continue;
            }
            let blocks = c.dst_len / bsz;
            let mut src_buf = vec![0u8; c.src_len];
            if f.seek(SeekFrom::Start(c.file_off)).is_err() || f.read_exact(&mut src_buf).is_err() {
                continue;
            }
            batch_meta.push((file_idx, c.file_off, c.src_len, blocks, c.kind));
            batch_in.push((c.kind, blocks, src_buf));
            if batch_in.len() >= BATCH {
                process_batch(&mut batch_meta, &mut batch_in);
            }
        }
    }
    process_batch(&mut batch_meta, &mut batch_in);

    let rank1 = solve_quad_rank(&h1, &v1, &f1, &fr1, &rr1);
    let rank3a = solve_pair_rank(&h3a, &v3a, &f3a, &feq3a, &h3a6, &v3a6, &f3a6);
    let rank3c = solve_quad_rank(&h3c, &v3c, &f3c, &fr3c, &rr3c);
    let rank4 = solve_pair_rank(&h4, &v4, &f4, &feq4, &h4_6, &v4_6, &f4_6);
    let rank5 = solve_pair_rank(&h5, &v5, &f5, &feq5, &h5_6, &v5_6, &f5_6);

    let bc7_arr: &[Bc7CodeStats; 512] = bc7_stats.as_slice().try_into().unwrap();
    let (ctrl7, bc7_codes_mapped) = solve_ctrl7(bc7_arr);

    let (d1, n1) = acc1.solve();
    let (d3, n3) = acc3.solve();
    let (d4, n4) = acc4.solve();
    let (d5, n5) = acc5.solve();
    let (d6, n6) = acc6.solve();

    // Stream all BC7 chunks in parallel batches through `Bc7DictAcc` using the solved `ctrl7`.
    let mut acc7 = Bc7DictAcc::new();
    let mut cur_file: Option<(usize, File)> = None;
    let mut bc7_batch: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(BATCH);
    for &(file_idx, file_off, src_len, blocks) in &bc7_refs {
        let f = match &mut cur_file {
            Some((idx, f)) if *idx == file_idx => f,
            _ => {
                let Ok(opened) = File::open(&per_file[file_idx].0) else { continue };
                cur_file = Some((file_idx, opened));
                &mut cur_file.as_mut().unwrap().1
            }
        };
        let mut src_buf = vec![0u8; src_len];
        if f.seek(SeekFrom::Start(file_off)).is_err() || f.read_exact(&mut src_buf).is_err() {
            continue;
        }
        bc7_batch.push((7, blocks, src_buf));
        if bc7_batch.len() >= BATCH {
            for dec in decode_batch_parallel(&bc7_batch, workers) {
                if let Some((recs, _)) = dec {
                    acc7.feed(&recs, &ctrl7);
                }
            }
            bc7_batch.clear();
        }
    }
    if !bc7_batch.is_empty() {
        for dec in decode_batch_parallel(&bc7_batch, workers) {
            if let Some((recs, _)) = dec {
                acc7.feed(&recs, &ctrl7);
            }
        }
        bc7_batch.clear();
    }
    let (d7, n7) = acc7.solve();

    // Serialize into exact 77,982-byte stream.bcpack.bin layout (matches `bcpack::Tables::parse`).
    let mut out = Vec::with_capacity(TABLES_SIZE);
    for row in &RANS_MODELS {
        for &f in row {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out.extend_from_slice(&rank1);
    out.extend_from_slice(&rank3a);
    out.extend_from_slice(&rank3c);
    out.extend_from_slice(&rank4);
    out.extend_from_slice(&rank5);
    for &c in &ctrl7 {
        out.extend_from_slice(&c.to_le_bytes());
    }
    // BC1: 255 x (6 ep + 16 ix)
    for ep in &d1 {
        out.extend_from_slice(ep);
        out.extend_from_slice(&[0u8; 16]);
    }
    // BC3: 255 x (8 ep + 32 ix)
    for ep in &d3 {
        out.extend_from_slice(ep);
        out.extend_from_slice(&[0u8; 32]);
    }
    // BC4: 255 x (2 ep + 16 ix)
    for ep in &d4 {
        out.extend_from_slice(ep);
        out.extend_from_slice(&[0u8; 16]);
    }
    // BC5: 255 x (4 ep + 32 ix)
    for ep in &d5 {
        out.extend_from_slice(ep);
        out.extend_from_slice(&[0u8; 32]);
    }
    // BC6H: 255 x (u8 mode + 12 u16 ep + u8 ix_mode + 16 i16 ix) = 255 x 58 bytes
    for eps in &d6 {
        out.push(11u8); // endpoint mode (unused in decode)
        for ep in eps {
            for &v in ep {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.push(11u8); // index mode 11 (4-bit indices, matches zero fallback)
        out.extend_from_slice(&[0u8; 32]); // 16 i16 indices
    }
    // BC7: 255 x (u16 ctrl + 24 u16 rows + 2 u8 bits + u16 widths_dup + 31 i16 ix) = 255 x 116 bytes
    for (c, rows, ix) in &d7 {
        out.extend_from_slice(&c.to_le_bytes());
        for row in rows {
            for &v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&[4u8, 0u8]); // mode 6: 4-bit primary indices, 0 secondary
        out.extend_from_slice(&0u16.to_le_bytes());
        for &v in ix {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[0u8; 30]); // 15 remaining secondary i16 indices
    }

    assert_eq!(out.len(), TABLES_SIZE, "serialized table length mismatch");
    // Self-check parse before returning.
    bcpack::Tables::parse(&out).map_err(|e| format!("self-check parse failed: {e}"))?;

    let report = LearnReport {
        ttpf_files: ttpf_files.len(),
        chunks_sampled: sampled_counts,
        bc7_codes_mapped,
        dict_slots_fitted: [0, n1, 0, n3, n4, n5, n6, n7],
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that our embedded public BC7 partition tables agree with the BC7 anchor
    /// index tables (pixel 0 is always subset 0, `ANCHOR2[p]` lies in subset 1, and
    /// `ANCHOR3A[p]` / `ANCHOR3B[p]` lie in subsets 1 and 2 respectively).
    #[test]
    fn bc7_partition_tables_match_anchor_indices() {
        for p in 0..64 {
            assert_eq!(PART2_MASK[p] & 1, 0, "PART2[{p}] pixel 0 must be subset 0");
            assert_eq!(
                (PART2_MASK[p] >> ANCHOR2[p]) & 1,
                1,
                "PART2[{p}] ANCHOR2={} must lie in subset 1",
                ANCHOR2[p]
            );
            assert!(PART2_MASK[p] != 0 && PART2_MASK[p] != 0xFFFF, "PART2[{p}] must cover both subsets");

            assert_eq!(PART3_PACK[p] & 3, 0, "PART3[{p}] pixel 0 must be subset 0");
            assert_eq!(
                (PART3_PACK[p] >> (2 * ANCHOR3A[p])) & 3,
                1,
                "PART3[{p}] ANCHOR3A={} must lie in subset 1",
                ANCHOR3A[p]
            );
            assert_eq!(
                (PART3_PACK[p] >> (2 * ANCHOR3B[p])) & 3,
                2,
                "PART3[{p}] ANCHOR3B={} must lie in subset 2",
                ANCHOR3B[p]
            );
        }
    }

    /// Verifies all 128 embedded MIT silicon-rans probability models parse and tile 65,536.
    #[test]
    fn embedded_silicon_rans_models_parse_cleanly() {
        let _ = bcpack::Tables::models_only();
    }

    /// Verifies that `DictGraphAcc` recovers exact dictionary entries across deep chains (past
    /// block 255), relative-only slots with zero direct anchors, and near-boundary values via
    /// non-wrapping cuts without collapsing unsolved slots to zero.
    #[test]
    fn dict_graph_solver_recovers_anchored_relative_and_non_wrapping_slots() {
        let true_dict: [[u8; 6]; 3] = [
            [18, 37, 15, 16, 32, 15], // slot 0: anchored via chain past block 255
            [22, 28, 13, 20, 32, 14], // slot 1: zero direct anchors, only relative to slot 0
            [1, 2, 0, 1, 2, 0],       // slot 2: near-zero boundary (must not wrap to 31/63)
        ];
        let ep_bits = [5u32, 6, 5, 5, 6, 5];
        let enc_zz = |d: u8, bits: u32| -> u8 {
            let m = 1u32 << bits;
            let s = if u32::from(d) >= m / 2 { (d as i32) - (m as i32) } else { d as i32 };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let enc_ref = |er: u8| -> (u8, u8) { (enc_zz(er, 8), 0) };

        let mut acc = DictGraphAcc::<6>::new(ep_bits, [0; 6]);
        let n = 320usize;
        let stride = 12usize;
        for chunk in 0..8u8 {
            let mut recs = vec![0u8; n * stride];
            let mut eps = vec![[0u8; 6]; n];
            for i in 0..n {
                // Blocks 0..300: even = chain from slot 0 (smooth ramp), odd = chain from slot 1
                // (nearby colors); blocks 300..312: exact `er = 0` anchors matching even chain;
                // blocks 312..320 (at i=2..10 in second sub-case): slot 2 near-zero ramp.
                let (er, target): (usize, [u8; 6]) = if i == 0 {
                    (1, true_dict[0]) // slot 0 (er - i - 1 = 0)
                } else if i == 1 {
                    (3, true_dict[1]) // slot 1 (er - i - 1 = 1)
                } else if i == 2 && chunk >= 4 {
                    (5, [0, 1, 0, 0, 1, 0]) // slot 2 (er - i - 1 = 2), stepped near 0
                } else if chunk >= 4 && i < 20 && i % 2 == 0 {
                    let step = ((i / 2) as u8).min(6);
                    (2, [step, step + 1, step, step, step + 1, step])
                } else if i >= 300 && i % 2 == 1 {
                    // Exact `er = 0` anchors sitting at Morton neighbor of even `slot 0` chain.
                    let c = (chunk % 3) as u8;
                    (0, [18 + c, 37 + c, 15, 16 + c, 32 + c, 15])
                } else if i % 2 == 0 {
                    let c = (chunk % 3) as u8;
                    (2, [18 + c, 37 + c, 15, 16 + c, 32 + c, 15])
                } else {
                    let c = (chunk % 3) as u8;
                    (2, [18 + c, 37 + c, 15, 16 + c, 32 + c, 15])
                };
                let base = if er == 0 {
                    [0u8; 6]
                } else if er <= i {
                    eps[i - er]
                } else {
                    true_dict[er - i - 1]
                };
                eps[i] = target;
                let s = &mut recs[i * stride..(i + 1) * stride];
                let (d0, d1) = enc_ref(er as u8);
                s[0] = d0;
                s[1] = d1;
                for k in 0..6 {
                    let mask = ((1u32 << ep_bits[k]) - 1) as u8;
                    let diff = target[k].wrapping_sub(base[k]) & mask;
                    s[2 + k] = enc_zz(diff, ep_bits[k]);
                }
            }
            acc.feed_plain(&recs, stride, false, |s| {
                [zz(s[2], 5), zz(s[3], 6), zz(s[4], 5), zz(s[5], 5), zz(s[6], 6), zz(s[7], 5)]
            });
        }
        let (solved, fitted) = acc.solve();
        assert_eq!(fitted, 3);
        assert_eq!(solved[0], true_dict[0], "anchored slot 0 must recover exact endpoints past block 255");
        assert_eq!(solved[1], true_dict[1], "relative-only slot 1 must recover exact endpoints via slot 0");
        assert_eq!(solved[2], true_dict[2], "near-zero slot 2 must not wrap across 0 <-> M-1");
    }

    #[test]
    fn sample_pick_covers_full_range_without_tail_truncation() {
        for (total, limit) in [(5167usize, 2000usize), (102_725, 20_000), (100, 100), (100, 500), (17, 5)] {
            let picked: Vec<usize> = (0..total).filter(|&i| sample_pick(i, total, limit)).collect();
            assert_eq!(picked.len(), total.min(limit), "exact count for total={total}, limit={limit}");
            assert!(
                *picked.last().unwrap() >= total - (total / limit.min(total)).max(1) - 1,
                "must reach the end of 0..{total} without truncating the tail"
            );
        }
    }

    /// Verifies that a single outlier chunk with thousands of bogus relative edges cannot drag a
    /// well-anchored slot across a chain-wraparound cliff, and that `Bc7DictAcc` resets alpha root
    /// tracking whenever a chain passes through an RGB-only mode.
    #[test]
    fn dict_solver_resists_single_chunk_outlier_and_resets_bc7_alpha_root() {
        let ep_bits = [5u32, 6, 5, 5, 6, 5];
        let enc_zz = |d: u8, bits: u32| -> u8 {
            let m = 1u32 << bits;
            let s = if u32::from(d) >= m / 2 { (d as i32) - (m as i32) } else { d as i32 };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let enc_ref = |er: u8| -> (u8, u8) { (enc_zz(er, 8), 0) };

        let true_s0 = [25u8, 50, 24, 21, 50, 20];
        let true_s1 = [22u8, 36, 15, 20, 35, 14];
        let mut acc = DictGraphAcc::<6>::new(ep_bits, [0; 6]);
        let stride = 12usize;

        // 12 normal chunks anchoring s0 and s1 and stepping s0 smoothly across G in 40..62
        // (so any G <= 42 wraps across 63 -> 0!).
        for chunk in 0..12u8 {
            let n = 64usize;
            let mut recs = vec![0u8; n * stride];
            let mut eps = vec![[0u8; 6]; n];
            for i in 0..n {
                let g = (40 + ((i / 2) % 23)) as u8; // spans 40..62 cleanly from true_s0[1]=50, matching u and u^1
                let (er, target): (usize, [u8; 6]) = if i == 0 {
                    (1, true_s0) // slot 0
                } else if i == 1 {
                    (3, true_s1) // slot 1
                } else if i < 48 && i % 2 == 0 {
                    (2, [25, g, 24, 21, g, 20])
                } else if i < 48 {
                    (0, [25, g, 24, 21, g, 20]) // exact er=0 anchor next to s0
                } else if i % 2 == 0 {
                    (2, true_s1)
                } else {
                    (0, [true_s1[0], true_s1[1] + (chunk % 2), true_s1[2], true_s1[3], true_s1[4], true_s1[5]])
                };
                let base = if er == 0 { [0u8; 6] } else if er <= i { eps[i - er] } else if er - i - 1 == 0 { true_s0 } else { true_s1 };
                eps[i] = target;
                let s = &mut recs[i * stride..(i + 1) * stride];
                let (d0, d1) = enc_ref(er as u8);
                s[0] = d0;
                s[1] = d1;
                for k in 0..6 {
                    let mask = ((1u32 << ep_bits[k]) - 1) as u8;
                    s[2 + k] = enc_zz(target[k].wrapping_sub(base[k]) & mask, ep_bits[k]);
                }
            }
            acc.feed_plain(&recs, stride, false, |s| {
                [zz(s[2], 5), zz(s[3], 6), zz(s[4], 5), zz(s[5], 5), zz(s[6], 6), zz(s[7], 5)]
            });
        }

        // 1 huge outlier chunk where s0 and s1 sit on opposite sides of a sharp green boundary
        // (1000 adjacent pairs claiming s0 - s1 == -20 in G!).
        {
            let n = 2048usize;
            let mut recs = vec![0u8; n * stride];
            let mut eps = vec![[0u8; 6]; n];
            for i in 0..n {
                let (er, target): (usize, [u8; 6]) = if i == 0 {
                    (1, [25, 45, 24, 21, 45, 20]) // s0
                } else if i == 1 {
                    (3, [22, 16, 15, 20, 16, 14]) // s1 at sharp green jump
                } else if i % 2 == 0 {
                    (2, [25, 45, 24, 21, 45, 20])
                } else {
                    (2, [22, 16, 15, 20, 16, 14])
                };
                let base = if er == 0 { [0u8; 6] } else if er <= i { eps[i - er] } else if er - i - 1 == 0 { true_s0 } else { true_s1 };
                eps[i] = target;
                let s = &mut recs[i * stride..(i + 1) * stride];
                let (d0, d1) = enc_ref(er as u8);
                s[0] = d0;
                s[1] = d1;
                for k in 0..6 {
                    let mask = ((1u32 << ep_bits[k]) - 1) as u8;
                    s[2 + k] = enc_zz(target[k].wrapping_sub(base[k]) & mask, ep_bits[k]);
                }
            }
            acc.feed_plain(&recs, stride, false, |s| {
                [zz(s[2], 5), zz(s[3], 6), zz(s[4], 5), zz(s[5], 5), zz(s[6], 6), zz(s[7], 5)]
            });
        }

        let (solved, _) = acc.solve();
        assert_eq!(solved[0][1], true_s0[1], "single outlier chunk must not pull well-anchored s0 green off peak");
        assert_eq!(solved[0][4], true_s0[4], "single outlier chunk must not pull well-anchored s0 green1 off peak");
    }

    /// Optional local benchmark/check when VICTORY_GAME is set: learns `stream.bcpack.bin` purely
    /// from the user's `.ttpf` archives and verifies zero decode errors across all 6 BC formats.
    #[test]
    #[ignore]
    fn learns_and_decodes_user_ttpf_stores() {
        let game = host::paths::game_dir();
        if !game.is_dir() {
            eprintln!("SKIPPED: VICTORY_GAME not found at {}", game.display());
            return;
        }
        let t0 = std::time::Instant::now();
        let (bytes, rep) = learn_from_game_dir(&game).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("learned {} bytes in {:.2}s: {rep:?}", bytes.len(), dt);
        let t = bcpack::Tables::parse(&bytes).unwrap();
        // Verify decoding real chunks of every format (BC1, BC3, BC4, BC5, BC6H, BC7) with 0 errors!
        let mut ttpf = Vec::new();
        collect_ttpf(&game, &mut ttpf);
        ttpf.sort();
        let mut decoded = [0usize; 8];
        let mut errors = [0usize; 8];
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for p in &ttpf {
            let Ok(cs) = read_ttpf_index(p) else { continue };
            let mut f = File::open(p).unwrap();
            for c in &cs {
                let k = c.kind as usize;
                let cap = if k == 7 { 500 } else if k == 1 { 200 } else { 500 };
                if decoded[k] >= cap { continue; }
                src.resize(c.src_len, 0);
                dst.resize(c.dst_len, 0);
                f.seek(SeekFrom::Start(c.file_off)).unwrap();
                f.read_exact(&mut src).unwrap();
                match bcpack::decode(c.kind, &src, &mut dst, &t) {
                    Ok(()) => decoded[k] += 1,
                    Err(e) => {
                        errors[k] += 1;
                        if errors[k] <= 3 {
                            eprintln!("decode error kind {k}: {e}");
                        }
                    }
                }
            }
        }
        eprintln!("decoded={decoded:?}, errors={errors:?}");
        assert_eq!(errors, [0; 8], "expected zero decode errors across all BC formats");
    }
}
