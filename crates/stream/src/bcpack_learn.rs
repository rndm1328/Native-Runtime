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
/// first and falling back to constant-block (`a0 == a1`) identity (`0`) only when 6-step blocks are absent.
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

    // Precompute 64x64 pairwise scores for 8-step linear fallback.
    let mut sh = [[0i64; 64]; 64];
    let mut sv = [[0i64; 64]; 64];
    let mut u_int = [0i64; 64];

    for u in 0..64 {
        let (u0, u1) = unpack(u);
        let di = i64::from(u0.abs_diff(u1));
        u_int[u] = if di == 0 { 6 } else { 3 - di * 2 };
        for v in 0..64 {
            let (v0, v1) = unpack(v);
            let dh = i64::from(u1.abs_diff(v0));
            sh[u][v] = if dh == 0 { 6 } else { 3 - dh * 2 };
            let dv0 = i64::from(u0.abs_diff(v0));
            let dv1 = i64::from(u1.abs_diff(v1));
            sv[u][v] = (if dv0 == 0 { 4 } else { 2 - dv0 * 2 }) + (if dv1 == 0 { 4 } else { 2 - dv1 * 2 });
        }
    }

    let mut row_h = [0u64; 64];
    let mut row_v = [0u64; 64];
    let mut row_hv = [0u64; 64];
    let mut tot_hv = 0u64;
    for a in 0..64 {
        for b in 0..64 {
            let wh = h_co[a][b];
            let wv = v_co[a][b];
            row_h[a] += wh;
            row_h[b] += wh;
            row_v[a] += wv;
            row_v[b] += wv;
            row_hv[a] += wh + wv;
            row_hv[b] += wh + wv;
            tot_hv += wh + wv;
        }
    }
    let max_f0 = f0.iter().copied().max().unwrap_or(0);
    let max_rhv = row_hv.iter().copied().max().unwrap_or(0) as f64;
    let active_syms: Vec<usize> = (0..64).filter(|&s| f0[s] > 0 && row_hv[s] > 0).collect();

    // Stage 1: Exact Held-Karp Constant-8 Chain + EM-PMI Hungarian when enough symbols are active.
    let mut map = [0usize; 64];
    let solved_em = if tot_hv > 0 && active_syms.len() >= 8 {
        // Consider all non-negligible symbols (>= max_f0 / 10_000) so rarer interior constant
        // pairs in skewed alpha distributions (like BC3 alpha) are never truncated out, while
        // bounded Bayesian smoothing blocks tiny-sample noise without crushing valid interior pairs.
        let min_f = (max_f0 / 10_000).max(1);
        let mut cand_c: Vec<usize> = active_syms.iter().copied().filter(|&s| f0[s] >= min_f).collect();
        if cand_c.len() < 8 {
            cand_c = active_syms.clone();
        }
        let smooth = (max_rhv * 0.00005).clamp(16.0, 200.0);
        // Constant pairs (k, k) repeat cleanly horizontally (h[a][a] high), whereas non-constant
        // horizontal-edge pairs (a, b) with a != b rarely self-transition horizontally.
        cand_c.sort_by(|&a, &b| {
            let ra = (2.0 * h_co[a][a] as f64 + 0.5 * v_co[a][a] as f64)
                / (row_h[a] as f64 + 0.25 * row_v[a] as f64 + smooth);
            let rb = (2.0 * h_co[b][b] as f64 + 0.5 * v_co[b][b] as f64)
                / (row_h[b] as f64 + 0.25 * row_v[b] as f64 + smooth);
            rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
        });
        let c8: [usize; 8] = std::array::from_fn(|i| cand_c[i]);
        let tot_hv_f = tot_hv.max(1) as f64;
        // 2-hop transition profile cosine similarity across all 64 symbols complements direct 1-hop PMI
        // when constant pairs transition primarily through intermediate ramp pairs.
        let mut prof8 = [[0.0f64; 64]; 8];
        let mut norm8_p = [0.0f64; 8];
        for i in 0..8 {
            let ci = c8[i];
            let mut n2 = 0.0;
            for m in 0..64 {
                if m == ci {
                    continue;
                }
                let w = (h_co[ci][m] + h_co[m][ci] + v_co[ci][m] + v_co[m][ci]) as f64;
                prof8[i][m] = w;
                n2 += w * w;
            }
            norm8_p[i] = n2.sqrt().max(1e-12);
        }
        let mut pmi8 = [[0.0f64; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let sab = (h_co[c8[i]][c8[j]] + h_co[c8[j]][c8[i]] + v_co[c8[i]][c8[j]] + v_co[c8[j]][c8[i]]) as f64;
                let pa = (row_hv[c8[i]] as f64) / (2.0 * tot_hv_f);
                let pb = (row_hv[c8[j]] as f64) / (2.0 * tot_hv_f);
                let pmi = ((sab / (2.0 * tot_hv_f) + 1e-12) / (pa * pb + 1e-12)).ln();
                let dot: f64 = (0..64).map(|m| prof8[i][m] * prof8[j][m]).sum();
                let cos2 = dot / (norm8_p[i] * norm8_p[j]);
                pmi8[i][j] = pmi + 4.0 * cos2;
            }
        }
        // Held-Karp exact DP for maximum-weight Hamiltonian path on the 8 constant pairs.
        let mut dp = [[f64::NEG_INFINITY; 8]; 256];
        let mut par = [[255usize; 8]; 256];
        for i in 0..8 {
            dp[1 << i][i] = 0.0;
        }
        for mask in 1..256usize {
            for last in 0..8 {
                if dp[mask][last] == f64::NEG_INFINITY {
                    continue;
                }
                for nxt in 0..8 {
                    if mask & (1 << nxt) != 0 {
                        continue;
                    }
                    let v = dp[mask][last] + pmi8[last][nxt];
                    if v > dp[mask | (1 << nxt)][nxt] {
                        dp[mask | (1 << nxt)][nxt] = v;
                        par[mask | (1 << nxt)][nxt] = last;
                    }
                }
            }
        }
        let mut end = (0..8)
            .max_by(|&a, &b| dp[255][a].partial_cmp(&dp[255][b]).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        let mut chain = [0usize; 8];
        let mut m = 255usize;
        for pos in (0..8).rev() {
            chain[pos] = c8[end];
            let prev = par[m][end];
            m ^= 1 << end;
            end = prev;
        }

        // Bootstrap 64x64 Hungarian assignment from directional PMI to C0..C7.
        let mut cost64 = vec![vec![0i64; 64]; 64];
        for s in 0..64 {
            let fs = row_hv[s].max(1) as f64;
            let mut p0_sc = [0.0f64; 8];
            let mut p1_sc = [0.0f64; 8];
            for v in 0..8 {
                let ck = chain[v];
                let fc = row_hv[ck].max(1) as f64;
                let l = ((h_co[ck][s] as f64 + 0.5) / (fc * fs)).ln();
                let r = ((h_co[s][ck] as f64 + 0.5) / (fc * fs)).ln();
                let vt = ((v_co[ck][s] as f64 + v_co[s][ck] as f64 + 0.5) / (2.0 * fc * fs)).ln();
                p0_sc[v] = l + 0.7 * vt;
                p1_sc[v] = r + 0.7 * vt;
            }
            let conf = (f0[s] as f64 + 1.0).ln();
            for u in 0..64 {
                let (a, b) = (u & 7, u >> 3);
                let sc = p0_sc[a] + p1_sc[b] - 0.15 * (a.abs_diff(b) as f64);
                cost64[s][u] = -(sc * conf * 100_000.0) as i64;
            }
        }
        let a0 = min_cost_assign(&cost64, 64);
        for s in 0..64 {
            map[s] = a0[s];
        }

        // 12 iterations of 8x8 EM-PMI Hungarian with learned horizontal/vertical transition kernels
        // and internal pair smoothness prior.
        let norm8 = |mat: &[[f64; 8]; 8]| -> [[f64; 8]; 8] {
            let mut tot = 0.0;
            let mut r = [0.0; 8];
            let mut c = [0.0; 8];
            for i in 0..8 {
                for j in 0..8 {
                    tot += mat[i][j];
                    r[i] += mat[i][j];
                    c[j] += mat[i][j];
                }
            }
            let mut out = [[0.0; 8]; 8];
            for i in 0..8 {
                for j in 0..8 {
                    out[i][j] = ((mat[i][j] * tot) / (r[i] * c[j])).ln();
                }
            }
            out
        };
        for _it in 0..12 {
            let mut ah = [[0.5f64; 8]; 8];
            let mut av = [[0.5f64; 8]; 8];
            for a in 0..64 {
                let (a0, a1) = (map[a] & 7, map[a] >> 3);
                for b in 0..64 {
                    let (b0, b1) = (map[b] & 7, map[b] >> 3);
                    let wh = h_co[a][b] as f64;
                    if wh > 0.0 {
                        ah[a1][b0] += wh;
                    }
                    let wv = v_co[a][b] as f64;
                    if wv > 0.0 {
                        av[a0][b0] += wv;
                        av[a1][b1] += wv;
                    }
                }
            }
            let lh = norm8(&ah);
            let lv = norm8(&av);
            for s in 0..64 {
                let (mut nl, mut nr) = ([0.0; 8], [0.0; 8]);
                let (mut nt0, mut nt1, mut nb0, mut nb1) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
                let (mut wl, mut wr, mut wt, mut wb) = (0.0, 0.0, 0.0, 0.0);
                for t in 0..64 {
                    let (t0, t1) = (map[t] & 7, map[t] >> 3);
                    if h_co[t][s] > 0 {
                        let w = h_co[t][s] as f64;
                        nl[t1] += w;
                        wl += w;
                    }
                    if h_co[s][t] > 0 {
                        let w = h_co[s][t] as f64;
                        nr[t0] += w;
                        wr += w;
                    }
                    if v_co[t][s] > 0 {
                        let w = v_co[t][s] as f64;
                        nt0[t0] += w;
                        nt1[t1] += w;
                        wt += w;
                    }
                    if v_co[s][t] > 0 {
                        let w = v_co[s][t] as f64;
                        nb0[t0] += w;
                        nb1[t1] += w;
                        wb += w;
                    }
                }
                let mut sc0 = [0.0f64; 8];
                let mut sc1 = [0.0f64; 8];
                for x in 0..8 {
                    for y in 0..8 {
                        if wl > 0.0 {
                            sc0[x] += (nl[y] / wl) * lh[y][x];
                        }
                        if wr > 0.0 {
                            sc1[x] += (nr[y] / wr) * lh[x][y];
                        }
                        if wt > 0.0 {
                            sc0[x] += (nt0[y] / wt) * lv[y][x];
                            sc1[x] += (nt1[y] / wt) * lv[y][x];
                        }
                        if wb > 0.0 {
                            sc0[x] += (nb0[y] / wb) * lv[x][y];
                            sc1[x] += (nb1[y] / wb) * lv[x][y];
                        }
                    }
                }
                let conf = (f0[s] as f64 + 1.0).ln();
                for u in 0..64 {
                    let (a, b) = (u & 7, u >> 3);
                    let sc = sc0[a] + sc1[b] + 0.40 * lh[a][b];
                    cost64[s][u] = -(sc * conf * 100_000.0) as i64;
                }
            }
            let asg = min_cost_assign(&cost64, 64);
            let mut changed = false;
            for s in 0..64 {
                if map[s] != asg[s] {
                    map[s] = asg[s];
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        true
    } else {
        false
    };

    if !solved_em {
        // Fallback 2-opt hill climb for tiny/synthetic inputs with fewer than 8 active symbols.
        let mut unary = [[0i64; 64]; 64];
        for s in 0..64 {
            let w0 = f0[s] as i64;
            for v in 0..64 {
                unary[s][v] = w0 * u_int[v];
            }
        }
        let mut vals: Vec<usize> = (0..64).collect();
        vals.sort_by_key(|&v| {
            let (a, b) = unpack(v);
            let diff = a.abs_diff(b);
            let edge = a.min(7 - a) + b.min(7 - b);
            (diff, edge, a, b)
        });
        let mut syms: Vec<usize> = (0..64).collect();
        syms.sort_by(|&a, &b| f0[b].cmp(&f0[a]).then(a.cmp(&b)));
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
        for _iter in 0..40 {
            let mut improved = false;
            for a in 0..64 {
                for b in (a + 1)..64 {
                    let (va, vb) = (map[a], map[b]);
                    let cross_before = (h_co[a][b] as i64) * sh[va][vb]
                        + (h_co[b][a] as i64) * sh[vb][va]
                        + (v_co[a][b] as i64) * sv[va][vb]
                        + (v_co[b][a] as i64) * sv[vb][va];
                    let before = contrib(a, va, &map) + contrib(b, vb, &map) - cross_before;
                    map.swap(a, b);
                    let cross_after = (h_co[a][b] as i64) * sh[vb][va]
                        + (h_co[b][a] as i64) * sh[va][vb]
                        + (v_co[a][b] as i64) * sv[vb][va]
                        + (v_co[b][a] as i64) * sv[va][vb];
                    let after = contrib(a, vb, &map) + contrib(b, va, &map) - cross_after;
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
    }

    // Stage 2: break the exact `x <-> 7 - x` 8-step reflection symmetry.
    // In 6-step mode (`a0 < a1`), `POS6` has 7 adjacent pairs: 3 are reflection-invariant
    // (`(0,1)`, `(3,4)`, `(7,6)`), 1 collides with sharp `0.0 <-> 1.0` cutout edges (`(1,2)` is
    // the reflection of `(6,5)`), and 3 (`(0,5)`, `(2,3)`, `(4,7)`) are strictly asymmetric
    // true-orientation signals across both smooth 6-step ramps and binary cutout masks.
    let is_pure_pos6_adj = |a: u8, b: u8| -> bool {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        matches!((lo, hi), (0, 5) | (2, 3) | (4, 7))
    };
    let mut flipped = [0usize; 64];
    for s in 0..64 {
        let (a, b) = unpack(map[s]);
        flipped[s] = usize::from(7 - a) | (usize::from(7 - b) << 3);
    }
    let sum_f6: u64 = f6.iter().sum();
    let score_f6 = |cur: &[usize; 64]| -> i128 {
        let mut sc = 0i128;
        for a in 0..64 {
            let (u0, u1) = unpack(cur[a]);
            if is_pure_pos6_adj(u0, u1) {
                sc += i128::from(f6[a]);
            }
            for b in 0..64 {
                if h6[a][b] == 0 && v6[a][b] == 0 {
                    continue;
                }
                let (v0, v1) = unpack(cur[b]);
                if h6[a][b] != 0 && is_pure_pos6_adj(u1, v0) {
                    sc += i128::from(h6[a][b]);
                }
                if v6[a][b] != 0 {
                    let sv = i128::from(is_pure_pos6_adj(u0, v0)) + i128::from(is_pure_pos6_adj(u1, v1));
                    if sv != 0 {
                        sc += i128::from(v6[a][b]) * sv;
                    }
                }
            }
        }
        sc
    };
    let use_flipped = if sum_f6 >= 64 {
        let s_map = score_f6(&map);
        let s_flip = score_f6(&flipped);
        if s_map != s_flip {
            s_flip > s_map
        } else {
            let eq_map: u64 = (0..64).filter(|&s| map[s] == 0).map(|s| f_eq[s]).sum();
            let eq_flip: u64 = (0..64).filter(|&s| flipped[s] == 0).map(|s| f_eq[s]).sum();
            eq_flip > eq_map
        }
    } else {
        let eq_map: u64 = (0..64).filter(|&s| map[s] == 0).map(|s| f_eq[s]).sum();
        let eq_flip: u64 = (0..64).filter(|&s| flipped[s] == 0).map(|s| f_eq[s]).sum();
        eq_flip > eq_map
    };
    let best_map = if use_flipped { flipped } else { map };

    let mut out = [0u8; 64];
    for s in 0..64 {
        let (a, b) = unpack(best_map[s]);
        out[s] = (b << 4) | a;
    }
    out
}

/// Solves a 256-entry 2x2 BC1 quad rank table (`rank1`, `rank3c`) purely from `ir == 0` spatial
/// co-occurrence (`h_co`, `v_co`, diagonal corner `d1_co`, `d2_co`), `ir == 0` constant-endpoint
/// (`c0 == c1`) identity votes (`f_eq`), and `ir != 0` modular residual statistics (`f_res`, `ref_res`).
/// Byte encoding: `p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)` (`p0=(0,0), p1=(1,0), p2=(0,1), p3=(1,1)`).
#[allow(clippy::too_many_arguments)]
fn solve_quad_rank(
    h_co: &[[u64; 256]; 256],
    v_co: &[[u64; 256]; 256],
    d1_co: &[[u64; 256]; 256],
    d2_co: &[[u64; 256]; 256],
    f0: &[u64; 256],
    f_eq: &[u64; 256],
    f_res: &[u64; 256],
    ref_res: &[[u64; 256]; 256],
) -> [u8; 256] {
    let sum_fr_raw: u64 = f_res.iter().sum();
    let sum_eq_raw: u64 = f_eq.iter().sum();

    let mut row_hv = [0u64; 256];
    let mut tot_hv = 0u64;
    let mut tot_d = 0u64;
    for a in 0..256 {
        for b in 0..256 {
            let wh = h_co[a][b];
            let wv = v_co[a][b];
            row_hv[a] += wh + wv;
            row_hv[b] += wh + wv;
            tot_hv += wh + wv;
            tot_d += d1_co[a][b] + d2_co[a][b];
        }
    }
    let active_f0 = (0..256).filter(|&s| f0[s] > 0 && row_hv[s] > 0).count();

    let mut best_map = [0u8; 256];

    if tot_hv > 0 && active_f0 >= 16 {
        // Stage 1: Identify the 4 constant quads (highest self-transition fraction among the top 16
        // most frequent symbols) and order them along the 0-1-2-3 ramp by pairwise PMI.
        let mut top16: Vec<usize> = (0..256).filter(|&s| f0[s] > 0 && row_hv[s] > 0).collect();
        top16.sort_by(|&a, &b| f0[b].cmp(&f0[a]).then(a.cmp(&b)));
        top16.truncate(16);
        let max_rhv = row_hv.iter().copied().max().unwrap_or(0) as f64;
        let smooth = (max_rhv * 0.001).max(4.0);
        top16.sort_by(|&a, &b| {
            let ra = (h_co[a][a] + v_co[a][a]) as f64 / (row_hv[a] as f64 + smooth);
            let rb = (h_co[b][b] + v_co[b][b]) as f64 / (row_hv[b] as f64 + smooth);
            rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
        });
        let c4 = [top16[0], top16[1], top16[2], top16[3]];
        let tot_hv_f = tot_hv.max(1) as f64;
        let mut prof4 = vec![[0.0f64; 256]; 4];
        let mut norm4_p = [0.0f64; 4];
        for i in 0..4 {
            let ci = c4[i];
            let mut n2 = 0.0;
            for m in 0..256 {
                if m == ci {
                    continue;
                }
                let w = (h_co[ci][m] + h_co[m][ci] + v_co[ci][m] + v_co[m][ci]) as f64;
                prof4[i][m] = w;
                n2 += w * w;
            }
            norm4_p[i] = n2.sqrt().max(1e-12);
        }
        let mut pair_sc = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let (a, b) = (c4[i], c4[j]);
                let sab = (h_co[a][b] + h_co[b][a] + v_co[a][b] + v_co[b][a]) as f64;
                let pa = (row_hv[a] as f64) / (2.0 * tot_hv_f);
                let pb = (row_hv[b] as f64) / (2.0 * tot_hv_f);
                let pmi = ((sab / (2.0 * tot_hv_f) + 1e-12) / (pa * pb + 1e-12)).ln();
                let dot: f64 = (0..256).map(|m| prof4[i][m] * prof4[j][m]).sum();
                let cos2 = dot / (norm4_p[i] * norm4_p[j]);
                pair_sc[i][j] = pmi + 4.0 * cos2;
            }
        }
        const PERMS4: [[usize; 4]; 24] = [
            [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
            [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
            [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
            [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
        ];
        let mut best_c = c4;
        let mut best_p_sc = f64::NEG_INFINITY;
        for pr in PERMS4 {
            let sc = pair_sc[pr[0]][pr[1]] + pair_sc[pr[1]][pr[2]] + pair_sc[pr[2]][pr[3]]
                - 0.5 * (pair_sc[pr[0]][pr[2]] + pair_sc[pr[1]][pr[3]] + pair_sc[pr[0]][pr[3]]);
            if sc > best_p_sc {
                best_p_sc = sc;
                best_c = [c4[pr[0]], c4[pr[1]], c4[pr[2]], c4[pr[3]]];
            }
        }
        let rev_c = if sum_fr_raw > 0 {
            f_res[best_c[3]] > f_res[best_c[0]]
        } else {
            f_eq[best_c[3]] > f_eq[best_c[0]]
        };
        if rev_c {
            best_c.reverse();
        }

        // Bootstrap 256x256 Hungarian assignment from directional & corner PMI with C0..C3.
        let mut p_score = vec![[[0.0f64; 4]; 4]; 256];
        for s in 0..256 {
            let fs = row_hv[s].max(1) as f64;
            for v in 0..4 {
                let ck = best_c[v];
                let fc = row_hv[ck].max(1) as f64;
                let l_pmi = ((h_co[ck][s] as f64 + 0.5) / (fc * fs)).ln();
                let r_pmi = ((h_co[s][ck] as f64 + 0.5) / (fc * fs)).ln();
                let t_pmi = ((v_co[ck][s] as f64 + 0.5) / (fc * fs)).ln();
                let b_pmi = ((v_co[s][ck] as f64 + 0.5) / (fc * fs)).ln();
                if tot_d > 0 {
                    let c0_pmi = ((d1_co[ck][s] as f64 + 0.5) / (fc * fs)).ln();
                    let c3_pmi = ((d1_co[s][ck] as f64 + 0.5) / (fc * fs)).ln();
                    let c1_pmi = ((d2_co[ck][s] as f64 + 0.5) / (fc * fs)).ln();
                    let c2_pmi = ((d2_co[s][ck] as f64 + 0.5) / (fc * fs)).ln();
                    p_score[s][0][v] = l_pmi + t_pmi + 0.8 * c0_pmi;
                    p_score[s][1][v] = r_pmi + t_pmi + 0.8 * c1_pmi;
                    p_score[s][2][v] = l_pmi + b_pmi + 0.8 * c2_pmi;
                    p_score[s][3][v] = r_pmi + b_pmi + 0.8 * c3_pmi;
                } else {
                    p_score[s][0][v] = l_pmi + t_pmi;
                    p_score[s][1][v] = r_pmi + t_pmi;
                    p_score[s][2][v] = l_pmi + b_pmi;
                    p_score[s][3][v] = r_pmi + b_pmi;
                }
            }
        }
        let mut cost256 = vec![vec![0i64; 256]; 256];
        for s in 0..256 {
            let conf = (f0[s] as f64 + 1.0).ln();
            for u in 0..256 {
                let up = [u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3];
                let sc = p_score[s][0][up[0]] + p_score[s][1][up[1]] + p_score[s][2][up[2]] + p_score[s][3][up[3]];
                cost256[s][u] = -(sc * conf * 100_000.0) as i64;
            }
        }
        let assign0 = min_cost_assign(&cost256, 256);
        for s in 0..256 {
            best_map[s] = assign0[s] as u8;
        }

        // 12 iterations of 16x16 Edge-Pair EM-PMI + Diagonal Corner + Learned Internal Hungarian.
        let norm_pmi4 = |mat: &[[f64; 4]; 4]| -> [[f64; 4]; 4] {
            let mut tot = 0.0;
            let mut r = [0.0; 4];
            let mut c = [0.0; 4];
            for i in 0..4 {
                for j in 0..4 {
                    tot += mat[i][j];
                    r[i] += mat[i][j];
                    c[j] += mat[i][j];
                }
            }
            let mut out = [[0.0; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    out[i][j] = ((mat[i][j] * tot) / (r[i] * c[j])).ln();
                }
            }
            out
        };
        let norm_pmi16 = |mat: &[[f64; 16]; 16]| -> [[f64; 16]; 16] {
            let mut tot = 0.0;
            let mut r = [0.0; 16];
            let mut c = [0.0; 16];
            for i in 0..16 {
                for j in 0..16 {
                    tot += mat[i][j];
                    r[i] += mat[i][j];
                    c[j] += mat[i][j];
                }
            }
            let mut out = [[0.0; 16]; 16];
            for i in 0..16 {
                for j in 0..16 {
                    out[i][j] = ((mat[i][j] * tot) / (r[i] * c[j])).ln();
                }
            }
            out
        };

        for _it in 0..12 {
            let mut adj_h = [[1.0f64; 4]; 4];
            let mut adj_v = [[1.0f64; 4]; 4];
            let mut adj_d = [[1.0f64; 4]; 4];
            let mut pair_h = [[0.25f64; 16]; 16];
            let mut pair_v = [[0.25f64; 16]; 16];
            for a in 0..256 {
                let ma = usize::from(best_map[a]);
                let ap = [ma & 3, (ma >> 2) & 3, (ma >> 4) & 3, (ma >> 6) & 3];
                let a_re = ap[1] | (ap[3] << 2);
                let a_be = ap[2] | (ap[3] << 2);
                for b in 0..256 {
                    let mb = usize::from(best_map[b]);
                    let bp = [mb & 3, (mb >> 2) & 3, (mb >> 4) & 3, (mb >> 6) & 3];
                    let wh = h_co[a][b] as f64;
                    if wh > 0.0 {
                        adj_h[ap[1]][bp[0]] += wh;
                        adj_h[ap[3]][bp[2]] += wh;
                        pair_h[a_re][bp[0] | (bp[2] << 2)] += wh;
                    }
                    let wv = v_co[a][b] as f64;
                    if wv > 0.0 {
                        adj_v[ap[2]][bp[0]] += wv;
                        adj_v[ap[3]][bp[1]] += wv;
                        pair_v[a_be][bp[0] | (bp[1] << 2)] += wv;
                    }
                    let wd1 = d1_co[a][b] as f64;
                    if wd1 > 0.0 {
                        adj_d[ap[3]][bp[0]] += wd1;
                    }
                    let wd2 = d2_co[a][b] as f64;
                    if wd2 > 0.0 {
                        adj_d[ap[2]][bp[1]] += wd2;
                    }
                }
            }
            let lh = norm_pmi4(&adj_h);
            let lv = norm_pmi4(&adj_v);
            let ld = norm_pmi4(&adj_d);
            let lph = norm_pmi16(&pair_h);
            let lpv = norm_pmi16(&pair_v);

            for s in 0..256 {
                let mut nl_p = [0.0f64; 16];
                let mut nr_p = [0.0f64; 16];
                let mut nt_p = [0.0f64; 16];
                let mut nb_p = [0.0f64; 16];
                let mut n_c = [[0.0f64; 4]; 4];
                let (mut wl, mut wr, mut wt, mut wb, mut wc) = (0.0, 0.0, 0.0, 0.0, [0.0; 4]);
                for t in 0..256 {
                    let mt = usize::from(best_map[t]);
                    let tp = [mt & 3, (mt >> 2) & 3, (mt >> 4) & 3, (mt >> 6) & 3];
                    if h_co[t][s] > 0 { let w = h_co[t][s] as f64; nl_p[tp[1] | (tp[3] << 2)] += w; wl += w; }
                    if h_co[s][t] > 0 { let w = h_co[s][t] as f64; nr_p[tp[0] | (tp[2] << 2)] += w; wr += w; }
                    if v_co[t][s] > 0 { let w = v_co[t][s] as f64; nt_p[tp[2] | (tp[3] << 2)] += w; wt += w; }
                    if v_co[s][t] > 0 { let w = v_co[s][t] as f64; nb_p[tp[0] | (tp[1] << 2)] += w; wb += w; }
                    if d1_co[t][s] > 0 { let w = d1_co[t][s] as f64; n_c[0][tp[3]] += w; wc[0] += w; }
                    if d2_co[t][s] > 0 { let w = d2_co[t][s] as f64; n_c[1][tp[2]] += w; wc[1] += w; }
                    if d2_co[s][t] > 0 { let w = d2_co[s][t] as f64; n_c[2][tp[1]] += w; wc[2] += w; }
                    if d1_co[s][t] > 0 { let w = d1_co[s][t] as f64; n_c[3][tp[0]] += w; wc[3] += w; }
                }
                let mut edge_l = [0.0f64; 16];
                let mut edge_r = [0.0f64; 16];
                let mut edge_t = [0.0f64; 16];
                let mut edge_b = [0.0f64; 16];
                for e in 0..16 {
                    for y in 0..16 {
                        if wl > 0.0 { edge_l[e] += (nl_p[y] / wl) * lph[y][e]; }
                        if wr > 0.0 { edge_r[e] += (nr_p[y] / wr) * lph[e][y]; }
                        if wt > 0.0 { edge_t[e] += (nt_p[y] / wt) * lpv[y][e]; }
                        if wb > 0.0 { edge_b[e] += (nb_p[y] / wb) * lpv[e][y]; }
                    }
                }
                let mut corn_sc = [[0.0f64; 4]; 4];
                for c in 0..4 {
                    if wc[c] > 0.0 {
                        for x in 0..4 {
                            for y in 0..4 {
                                corn_sc[c][x] += (n_c[c][y] / wc[c]) * ld[x][y];
                            }
                        }
                    }
                }
                let conf = (f0[s] as f64 + 1.0).ln();
                for u in 0..256 {
                    let up = [u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3];
                    let ext = edge_l[up[0] | (up[2] << 2)]
                        + edge_r[up[1] | (up[3] << 2)]
                        + edge_t[up[0] | (up[1] << 2)]
                        + edge_b[up[2] | (up[3] << 2)]
                        + 0.5 * (corn_sc[0][up[0]] + corn_sc[1][up[1]] + corn_sc[2][up[2]] + corn_sc[3][up[3]]);
                    let int_sc = 0.25 * (lh[up[0]][up[1]] + lh[up[2]][up[3]] + lv[up[0]][up[2]] + lv[up[1]][up[3]]);
                    cost256[s][u] = -((ext + int_sc) * conf * 100_000.0) as i64;
                }
            }
            let assign = min_cost_assign(&cost256, 256);
            let mut changed = false;
            for s in 0..256 {
                let v = assign[s] as u8;
                if best_map[s] != v {
                    best_map[s] = v;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    } else {
        // Fallback 2-opt solver for tiny/synthetic tables with fewer than 16 active symbols.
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
        let sum_fr: u64 = sum_fr_raw.max(1);
        let res_scale = ((sum_f0 as f64) / (sum_fr as f64)).clamp(0.25, 4.0);
        let mut unary = vec![[0i64; 256]; 256];
        for s in 0..256 {
            let w0 = f0[s] as i64;
            let wr = ((f_res[s] as f64) * res_scale) as i64;
            for v in 0..256 {
                unary[s][v] = w0 * u_int[v] + wr * u_res[v];
            }
        }
        let zero_sym = if sum_fr_raw > 0 {
            (0..256).max_by_key(|&s| f_res[s]).unwrap_or(0)
        } else if sum_eq_raw > 0 {
            (0..256).max_by_key(|&s| f_eq[s]).unwrap_or(0)
        } else {
            0
        };
        let mut vals: Vec<u8> = (1..=255u8).collect();
        vals.sort_by_key(|&q| {
            let p = [q & 3, (q >> 2) & 3, (q >> 4) & 3, (q >> 6) & 3];
            let internal = p[0].abs_diff(p[1]) + p[2].abs_diff(p[3]) + p[0].abs_diff(p[2]) + p[1].abs_diff(p[3]);
            (internal, p[0], p[1], p[2], p[3])
        });
        let mut syms: Vec<usize> = (0..256).filter(|&s| s != zero_sym).collect();
        syms.sort_by(|&a, &b| f0[b].cmp(&f0[a]).then(a.cmp(&b)));
        best_map[zero_sym] = 0;
        for (&s, &v) in syms.iter().zip(vals.iter()) {
            best_map[s] = v;
        }
        let active: Vec<usize> = (0..256).filter(|&s| f0[s] > 0 || f_res[s] > 0).collect();
        let contrib = |s: usize, val: usize, cur: &[u8; 256]| -> i64 {
            let mut acc = unary[s][val];
            for t in 0..256 {
                let tv = if t == s { val } else { usize::from(cur[t]) };
                if h_co[s][t] > 0 { acc += (h_co[s][t] as i64) * i64::from(sh[val * 256 + tv]); }
                if v_co[s][t] > 0 { acc += (v_co[s][t] as i64) * i64::from(sv[val * 256 + tv]); }
                if ref_res[s][t] > 0 { acc += ((ref_res[s][t] as f64) * res_scale) as i64 * i64::from(srr[val * 256 + tv]); }
                if t != s {
                    if h_co[t][s] > 0 { acc += (h_co[t][s] as i64) * i64::from(sh[tv * 256 + val]); }
                    if v_co[t][s] > 0 { acc += (v_co[t][s] as i64) * i64::from(sv[tv * 256 + val]); }
                    if ref_res[t][s] > 0 { acc += ((ref_res[t][s] as f64) * res_scale) as i64 * i64::from(srr[tv * 256 + val]); }
                }
            }
            acc
        };
        for _pass in 0..12 {
            let mut changed = false;
            for ia in 0..active.len() {
                let a = active[ia];
                for ib in (ia + 1)..active.len() {
                    let b = active[ib];
                    let (va, vb) = (usize::from(best_map[a]), usize::from(best_map[b]));
                    let before = contrib(a, va, &best_map) + contrib(b, vb, &best_map);
                    best_map.swap(a, b);
                    let after = contrib(a, vb, &best_map) + contrib(b, va, &best_map);
                    if after > before {
                        changed = true;
                    } else {
                        best_map.swap(a, b);
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Stage 2: break the exact `x <-> 3 - x` (`q ^ 0xff`) reflection symmetry of 2-bit spatial
    // co-occurrence using constant-endpoint (`c0 == c1`, always code 0 -> quad 0x00) and `ir != 0`
    // zero-residual (quad 0x00) votes.
    let orient_score = |cur: &[u8; 256]| -> i128 {
        let mut sc = 0i128;
        if sum_fr_raw > 0 {
            let r0: u64 = (0..256).filter(|&s| cur[s] == 0x00).map(|s| f_res[s]).sum();
            let r3: u64 = (0..256).filter(|&s| cur[s] == 0xff).map(|s| f_res[s]).sum();
            sc += (i128::from(r0) - i128::from(r3)) * 4;
        }
        if sum_eq_raw > 0 {
            let e0: u64 = (0..256).filter(|&s| cur[s] == 0x00).map(|s| f_eq[s]).sum();
            let e3: u64 = (0..256).filter(|&s| cur[s] == 0xff).map(|s| f_eq[s]).sum();
            sc += i128::from(e0) - i128::from(e3);
        }
        sc
    };
    let flipped: [u8; 256] = std::array::from_fn(|s| best_map[s] ^ 0xff);
    if orient_score(&flipped) > orient_score(&best_map) {
        best_map = flipped;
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
    /// Mode 4 index-selection vote: primary vs secondary all-zero on ir == 0 blocks (fallback).
    m4_pri_zero: u64,
    m4_sec_zero: u64,
    /// Mode 4 exact `er == 0`-rooted endpoint spread per channel: 5-bit and 6-bit linear diffs
    /// (`|e0 - e1|` scaled to 0..255), cleanly separating `sel = 1` (3-bit on the 3 non-rotated
    /// channels -> `oth_spread > rot_spread`) from `sel = 0` (`rot_spread > oth_spread`).
    m4_rot_spread: u64,
    m4_oth_spread: u64,
    m4_spread_cnt: u64,
    /// On `ir == 0` / exact-chain blocks: count of times pixel `p` had MSB set for 2-bit (`u2 >= 2`) and 3-bit (`u3 >= 4`).
    anchor_msb_b2: [u64; 16],
    anchor_msb_b3: [u64; 16],
    /// On dict-rooted (`ir > i`) blocks (Pass 3 refinement for rare codes): soft anchor MSB violation counts.
    dict_anchor_msb_b2: [u64; 16],
    dict_anchor_msb_b3: [u64; 16],
    /// On exact + Pass-3 dict-rooted blocks: pairwise sum of squared unsigned primary index diffs
    /// `sum (u[p] - u[q])^2` for 2-bit (`u = x & 3`) and 3-bit (`u = x & 7`) modes.
    pair_diff2_b2: [[u64; 16]; 16],
    pair_diff2_b3: [[u64; 16]; 16],
    ir0_count: u64,
    dict_count: u64,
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
            m4_rot_spread: 0,
            m4_oth_spread: 0,
            m4_spread_cnt: 0,
            anchor_msb_b2: [0; 16],
            anchor_msb_b3: [0; 16],
            dict_anchor_msb_b2: [0; 16],
            dict_anchor_msb_b3: [0; 16],
            pair_diff2_b2: [[0; 16]; 16],
            pair_diff2_b3: [[0; 16]; 16],
            ir0_count: 0,
            dict_count: 0,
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
            let score_sel1 = |c: usize| -> f64 {
                let st = &stats[c];
                if st.m4_spread_cnt >= 16 {
                    // sel = 1 assigns 3-bit indices to the 3 non-rotated channels and 2-bit to the
                    // single rotated channel, so blocks choose sel = 1 when oth_spread > rot_spread.
                    (st.m4_oth_spread as f64 - st.m4_rot_spread as f64) / (st.m4_spread_cnt as f64)
                } else {
                    let denom = (st.m4_pri_zero + st.m4_sec_zero).max(1) as f64;
                    (st.m4_sec_zero as f64 - st.m4_pri_zero as f64) / denom
                }
            };
            if pair.len() == 2 {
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
                    let sel = u16::from(score_sel1(c) >= 0.0);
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
            let dict_msb = if is_3bit { &st.dict_anchor_msb_b3 } else { &st.dict_anchor_msb_b2 };
            let diff2 = if is_3bit { &st.pair_diff2_b3 } else { &st.pair_diff2_b2 };
            let norm = (st.ir0_count + st.dict_count).max(1) as f64;
            for p in 0..max_parts {
                let a_viol = anchor_msb[usize::from(ANCHOR2[p])];
                let anchor_pen = if a_viol > 0 { 10_000_000_000i64 + (a_viol.min(100_000) as i64) * 100_000 } else { 0 };
                let dict_pen = if st.dict_count >= 4 {
                    let rate = (dict_msb[usize::from(ANCHOR2[p])] as f64) / (st.dict_count as f64);
                    (((rate - 0.05).max(0.0)) * 50_000_000.0) as i64
                } else {
                    0
                };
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
                cost[ci][p] = anchor_pen + dict_pen + ((avg_in - avg_out) * 1_000_000.0) as i64;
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
            let dict_msb = if is_3bit { &st.dict_anchor_msb_b3 } else { &st.dict_anchor_msb_b2 };
            let diff2 = if is_3bit { &st.pair_diff2_b3 } else { &st.pair_diff2_b2 };
            let norm = (st.ir0_count + st.dict_count).max(1) as f64;
            for p in 0..max_parts {
                let a_viol = anchor_msb[usize::from(ANCHOR3A[p])] + anchor_msb[usize::from(ANCHOR3B[p])];
                let anchor_pen = if a_viol > 0 { 10_000_000_000i64 + (a_viol.min(100_000) as i64) * 100_000 } else { 0 };
                let dict_pen = if st.dict_count >= 4 {
                    let rate_a = (dict_msb[usize::from(ANCHOR3A[p])] as f64) / (st.dict_count as f64);
                    let rate_b = (dict_msb[usize::from(ANCHOR3B[p])] as f64) / (st.dict_count as f64);
                    ((((rate_a - 0.05).max(0.0) + (rate_b - 0.05).max(0.0)) * 50_000_000.0)) as i64
                } else {
                    0
                };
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
                cost[ci][p] = anchor_pen + dict_pen + ((avg_in - avg_out) * 1_000_000.0) as i64;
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
    pairs: &'static [(usize, usize)],
    uses: [u64; DICT],
    anchor: Vec<[[u32; 256]; NE]>,
    wrap_pen: Vec<[[u32; 256]; NE]>,
    wrap_steps: Vec<[u64; NE]>,
    rel: HashMap<(u8, u8), [CircVote; NE]>,
    pair_votes: Vec<Vec<CircVote>>,
}

impl<const NE: usize> DictGraphAcc<NE> {
    fn new(ep_bits: [u32; NE], wrap_xor: [u8; NE], pairs: &'static [(usize, usize)]) -> Self {
        Self {
            ep_bits,
            wrap_xor,
            pairs,
            uses: [0; DICT],
            anchor: vec![[[0u32; 256]; NE]; DICT],
            wrap_pen: vec![[[0u32; 256]; NE]; DICT],
            wrap_steps: vec![[0u64; NE]; DICT],
            rel: HashMap::new(),
            pair_votes: vec![vec![CircVote::default(); pairs.len()]; DICT],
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

    /// Commits per-chunk anchor observations with a per-(chunk, slot, ch) cap of `32` votes
    /// so no single large texture dominates the global histogram.
    fn commit_chunk_anchors(&mut self, chunk_anc: &HashMap<(u8, usize), Vec<u8>>) {
        const CAP: usize = 32;
        for (&(slot, k), vals) in chunk_anc {
            let n = vals.len();
            if n == 0 {
                continue;
            }
            let hist = &mut self.anchor[usize::from(slot)][k];
            if n <= CAP {
                for &v in vals {
                    let cell = &mut hist[usize::from(v)];
                    *cell = cell.saturating_add(1);
                }
            } else {
                // Evenly subsample CAP representative votes from this chunk.
                for j in 0..CAP {
                    let v = vals[(j * n) / CAP];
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

    /// Commits per-chunk intra-block `(ep0, ep1)` pair-difference votes capped at `16.0` per chunk.
    fn commit_chunk_pairs(&mut self, chunk_pairs: &HashMap<u8, Vec<CircVote>>) {
        for (&slot, votes) in chunk_pairs {
            let dst = &mut self.pair_votes[usize::from(slot)];
            for (pi, v) in votes.iter().enumerate() {
                dst[pi].merge_chunk(v, 16.0);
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
        let mut chunk_pairs: HashMap<u8, Vec<CircVote>> = HashMap::new();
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
                if !self.pairs.is_empty() {
                    let pv = chunk_pairs.entry(sl).or_insert_with(|| vec![CircVote::default(); self.pairs.len()]);
                    for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                        let bits = self.ep_bits[a];
                        let mask = ((1u32 << bits) - 1) as u8;
                        // dict[sl][a] - dict[sl][b] ~= acc[i][b] - acc[i][a] (mod 2^bits)
                        let diff = acc[i][b].wrapping_sub(acc[i][a]) & mask;
                        pv[pi].add_weighted(u32::from(diff), bits, 1.0);
                    }
                }
            }
        }
        self.commit_chunk_pairs(&chunk_pairs);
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
        let mut ch_adj: Vec<Vec<Vec<(usize, usize, f64)>>> = Vec::with_capacity(NE);
        let mut ch_anchor_tot: Vec<[u64; DICT]> = Vec::with_capacity(NE);
        let mut ch_strong_anc: Vec<[bool; DICT]> = Vec::with_capacity(NE);
        let mut ch_min_wp: Vec<[u32; DICT]> = Vec::with_capacity(NE);
        let mut ch_wrap_center: Vec<[usize; DICT]> = Vec::with_capacity(NE);
        let mut ch_solved: Vec<[bool; DICT]> = Vec::with_capacity(NE);

        let wrap_pen_cost = |s: usize, k: usize, x: usize, min_w: u32, strong_anc: bool, tw: f64, cap_anc: usize| -> f64 {
            let ws = self.wrap_steps[s][k];
            if ws == 0 {
                return 0.0;
            }
            let excess = self.wrap_pen[s][k][x].saturating_sub(min_w);
            if excess == 0 {
                return 0.0;
            }
            let rate = f64::from(excess) / (ws as f64);
            if !strong_anc {
                // Unanchored or flat/noisy-anchored slot: intra-chain non-wrapping constraints act
                // as a strong barrier so the slot locks onto the wrap-free arc.
                let w_scale = tw.max(20.0) * (cap_anc as f64);
                w_scale * (120.0 * rate + 400.0 * rate * rate)
            } else {
                // Sharply anchored slot: scale gently with `tw` so a clear anchor peak resists
                // occasional intentional modular wraps (`rate <= ~4%`) regardless of slot count,
                // while still blocking catastrophic wrap cliffs (`rate >= ~10%`) on bimodal peaks.
                let w_scale = tw.max(20.0) * (cap_anc as f64);
                w_scale * (3.0 * rate + 40.0 * rate * rate)
            }
        };

        for k in 0..NE {
            let bits = self.ep_bits[k];
            let m = 1usize << bits;
            let mask = m - 1;
            let cap_anc = (m / 8).max(4);
            let cap_rel = cap_anc;
            let peak_rad = (m / 32).max(1);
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
            let mut strong_anc = [false; DICT];
            let mut min_wp = [0u32; DICT];
            let mut wrap_arc_len = [m; DICT];
            let mut wrap_arc_center = [mid; DICT];
            for s in 0..DICT {
                let hist = &self.anchor[s][k][..m];
                let tot: u64 = hist.iter().map(|&c| u64::from(c)).sum();
                anchor_tot[s] = tot;
                if tot >= 24 {
                    let mut best_win = 0u64;
                    for c in 0..m {
                        let mut win = u64::from(hist[c]);
                        for d in 1..=peak_rad {
                            win += u64::from(hist[(c + d) & mask]) + u64::from(hist[(c + m - d) & mask]);
                        }
                        if win > best_win {
                            best_win = win;
                        }
                    }
                    strong_anc[s] = best_win >= 24 && (best_win as f64) / (tot as f64) >= 0.26;
                }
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
                let s_anc = strong_anc[s];
                let anc_eff = if atot > 0 {
                    let eff = (atot.min(1200)) as f64;
                    let scale = eff / (atot as f64);
                    let hist = &self.anchor[s][k];
                    for v in 0..m {
                        let c = hist[v];
                        if c != 0 {
                            let d = circ_dist(x, v, m);
                            let kd = (d.min(cap_anc) as f64) + 0.5 * (d.min(3) as f64);
                            cost += f64::from(c) * scale * kd;
                        }
                    }
                    tw += eff;
                    eff
                } else {
                    0.0
                };
                // Normalize relative-edge total weight so noisy graph edges can never overpower
                // a sharply-anchored slot, while still propagating fully into weak/unanchored slots.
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
                    let rel_cap = if s_anc { 0.25 * anc_eff } else if atot >= 16 { 0.5 * anc_eff } else { rel_raw_w };
                    let rel_scale = if rel_raw_w > rel_cap { rel_cap / rel_raw_w } else { 1.0 };
                    cost += rel_raw_c * rel_scale;
                    tw += rel_raw_w * rel_scale;
                }
                cost += wrap_pen_cost(s, k, x, min_wp[s], s_anc, tw, cap_anc);
                if self.wrap_steps[s][k] > 0 && tw < 4.0 {
                    cost += (circ_dist(x, wrap_arc_center[s], m) as f64) * 0.01;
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
            ch_adj.push(adj);
            ch_anchor_tot.push(anchor_tot);
            ch_strong_anc.push(strong_anc);
            ch_min_wp.push(min_wp);
            ch_wrap_center.push(wrap_arc_center);
            ch_solved.push(solved);
        }

        // Phase 6: joint intra-block `(ep0, ep1)` pair-consistency refinement so weakly anchored
        // channels align with their partner endpoint rather than drifting independently.
        if !self.pairs.is_empty() {
            for _ in 0..8 {
                let mut changed = false;
                for s in 0..DICT {
                    if !any_solved[s] {
                        continue;
                    }
                    for k in 0..NE {
                        if !ch_solved[k][s] {
                            continue;
                        }
                        let bits = self.ep_bits[k];
                        let m = 1usize << bits;
                        let mask = m - 1;
                        let cap_anc = (m / 8).max(4);
                        let cap_rel = cap_anc;
                        let atot = ch_anchor_tot[k][s];
                        let s_anc = ch_strong_anc[k][s];
                        let anc_eff = (atot.min(1200)) as f64;
                        // Gather intra-block pair targets touching channel `k`.
                        let mut p_targets: Vec<(usize, f64)> = Vec::new();
                        for (pi, &(a, b)) in self.pairs.iter().enumerate() {
                            if a != k && b != k {
                                continue;
                            }
                            let partner = if a == k { b } else { a };
                            if !ch_solved[partner][s] {
                                continue;
                            }
                            let v = self.pair_votes[s][pi];
                            if v.w < 4.0 {
                                continue;
                            }
                            let conf = (v.cos.hypot(v.sin) / v.w).clamp(0.0, 1.0);
                            if conf < 0.45 {
                                continue;
                            }
                            let diff = v.solve(bits) as usize;
                            // pair_votes[pi] estimates dict[a] - dict[b] (mod m).
                            let tgt = if a == k {
                                (usize::from(dict[s][partner]) + diff) & mask
                            } else {
                                (usize::from(dict[s][partner]) + m - diff) & mask
                            };
                            let mut w = v.w.min(120.0) * conf * conf;
                            let pair_cap = if s_anc { 0.20 * anc_eff } else if atot >= 16 { 0.35 * anc_eff } else { w };
                            if w > pair_cap {
                                w = pair_cap;
                            }
                            p_targets.push((tgt, w));
                        }
                        if p_targets.is_empty() {
                            continue;
                        }
                        let eval_joint = |x: usize| -> f64 {
                            let mut cost = 0.0f64;
                            let mut tw = 0.0f64;
                            if atot > 0 {
                                let scale = anc_eff / (atot as f64);
                                let hist = &self.anchor[s][k];
                                for v in 0..m {
                                    let c = hist[v];
                                    if c != 0 {
                                        let d = circ_dist(x, v, m);
                                        let kd = (d.min(cap_anc) as f64) + 0.5 * (d.min(3) as f64);
                                        cost += f64::from(c) * scale * kd;
                                    }
                                }
                                tw += anc_eff;
                            }
                            let mut rel_raw_w = 0.0f64;
                            let mut rel_raw_c = 0.0f64;
                            for &(t, diff, w) in &ch_adj[k][s] {
                                if ch_solved[k][t] {
                                    let tgt = (usize::from(dict[t][k]) + diff) & mask;
                                    rel_raw_c += w * (circ_dist(x, tgt, m).min(cap_rel) as f64);
                                    rel_raw_w += w;
                                }
                            }
                            if rel_raw_w > 0.0 {
                                let rel_cap = if s_anc { 0.25 * anc_eff } else if atot >= 16 { 0.5 * anc_eff } else { rel_raw_w };
                                let rel_scale = if rel_raw_w > rel_cap { rel_cap / rel_raw_w } else { 1.0 };
                                cost += rel_raw_c * rel_scale;
                                tw += rel_raw_w * rel_scale;
                            }
                            for &(tgt, w) in &p_targets {
                                cost += w * (circ_dist(x, tgt, m).min(cap_rel) as f64);
                                tw += w;
                            }
                            cost += wrap_pen_cost(s, k, x, ch_min_wp[k][s], s_anc, tw, cap_anc);
                            if self.wrap_steps[s][k] > 0 && tw < 4.0 {
                                cost += (circ_dist(x, ch_wrap_center[k][s], m) as f64) * 0.01;
                            }
                            cost
                        };
                        let mut best_x = usize::from(dict[s][k]);
                        let mut best_c = eval_joint(best_x);
                        for x in 0..m {
                            let c = eval_joint(x);
                            if c + 1e-9 < best_c {
                                best_c = c;
                                best_x = x;
                            }
                        }
                        if best_x != usize::from(dict[s][k]) {
                            dict[s][k] = best_x as u8;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let fitted = any_solved.iter().filter(|&&b| b).count();
        (dict, fitted)
    }
}

/// The 24 orthogonal 4x4 grid pixel edges `(p, q)` used for BC6H and BC7 intra-block index smoothness.
const ORTHO4_EDGES: [(usize, usize); 24] = [
    (0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11), (12, 13), (13, 14), (14, 15),
    (0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (7, 11), (8, 12), (9, 13), (10, 14), (11, 15),
];

/// Precision-separated 4x4 primary index dictionary solver shared by BC6H (`zero_pref = 8`) and
/// BC7 (`zero_pref = 0`). Keeps 4-bit (mod 16), 3-bit (mod 8), and 2-bit (mod 4) constraints
/// separate so lower-precision modes never bias lower bits of higher-precision modes.
struct IxDictAcc {
    zero_pref: usize,
    anchor_viol: Vec<[[u32; 16]; 16]>,
    direct_b4: Vec<[[u32; 16]; 16]>,
    direct_b3: Vec<[[u32; 8]; 16]>,
    edge_b4: Vec<[[u32; 16]; 24]>,
    edge_b3: Vec<[[u32; 8]; 24]>,
    edge_b2: Vec<[[u32; 4]; 24]>,
}

impl IxDictAcc {
    fn new(zero_pref: usize) -> Self {
        Self {
            zero_pref,
            anchor_viol: vec![[[0u32; 16]; 16]; DICT],
            direct_b4: vec![[[0u32; 16]; 16]; DICT],
            direct_b3: vec![[[0u32; 8]; 16]; DICT],
            edge_b4: vec![[[0u32; 16]; 24]; DICT],
            edge_b3: vec![[[0u32; 8]; 24]; DICT],
            edge_b2: vec![[[0u32; 4]; 24]; DICT],
        }
    }

    #[inline]
    fn feed_anchor(&mut self, sl: usize, ap: usize, a_val: u8, min_b: u8, b0: u8, viol_lt_8: bool) {
        let mask_min = (0x0fu8 << (4 - min_b)) & 0x0f;
        let mask4 = (0x0fu8 << (4 - b0)) & 0x0f;
        let viol = &mut self.anchor_viol[sl][ap];
        for cand in 0..16u8 {
            let sum = ((cand & mask_min).wrapping_add(a_val)) & mask4;
            let bad = if viol_lt_8 { sum < 8 } else { sum >= 8 };
            if bad {
                viol[usize::from(cand)] = viol[usize::from(cand)].saturating_add(1);
            }
        }
    }

    #[inline]
    fn feed_edge(&mut self, sl: usize, ei: usize, acc_p: u8, acc_q: u8, min_b: u8, b0: u8, w: u32) {
        if min_b == 4 && b0 == 4 {
            let diff = acc_q.wrapping_sub(acc_p) & 15;
            let cell = &mut self.edge_b4[sl][ei][usize::from(diff)];
            *cell = cell.saturating_add(w);
        } else if min_b == 3 && b0 == 3 {
            let diff3 = (acc_q.wrapping_sub(acc_p) >> 1) & 7;
            let cell = &mut self.edge_b3[sl][ei][usize::from(diff3)];
            *cell = cell.saturating_add(w);
        } else if min_b == 2 && b0 == 2 {
            let diff2 = (acc_q.wrapping_sub(acc_p) >> 2) & 3;
            let cell = &mut self.edge_b2[sl][ei][usize::from(diff2)];
            *cell = cell.saturating_add(w);
        }
    }

    #[inline]
    fn feed_direct(&mut self, sl: usize, acc_dict: &[u8; 16], acc_ir0: &[u8; 16], min_b: u8, b0: u8) {
        if min_b == 4 && b0 == 4 {
            for p in 0..16 {
                let est = acc_ir0[p].wrapping_sub(acc_dict[p]) & 15;
                let cell = &mut self.direct_b4[sl][p][usize::from(est)];
                *cell = cell.saturating_add(1);
            }
        } else if min_b == 3 && b0 == 3 {
            for p in 0..16 {
                let est3 = (acc_ir0[p].wrapping_sub(acc_dict[p]) >> 1) & 7;
                let cell = &mut self.direct_b3[sl][p][usize::from(est3)];
                *cell = cell.saturating_add(1);
            }
        }
    }

    fn build_inc() -> [Vec<(usize, usize, bool)>; 16] {
        let mut inc: [Vec<(usize, usize, bool)>; 16] = Default::default();
        for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
            inc[p].push((ei, q, true));
            inc[q].push((ei, p, false));
        }
        inc
    }

    fn solve_slot(&self, d: usize, inc: &[Vec<(usize, usize, bool)>; 16]) -> [i16; 16] {
        let mut et4 = [0u64; 24];
        let mut et3 = [0u64; 24];
        let mut et2 = [0u64; 24];
        for ei in 0..24 {
            et4[ei] = self.edge_b4[d][ei].iter().map(|&c| u64::from(c)).sum();
            et3[ei] = self.edge_b3[d][ei].iter().map(|&c| u64::from(c)).sum();
            et2[ei] = self.edge_b2[d][ei].iter().map(|&c| u64::from(c)).sum();
        }
        let mut dt4 = [0u64; 16];
        let mut dt3 = [0u64; 16];
        let mut has_b4 = [false; 16];
        for p in 0..16 {
            dt4[p] = self.direct_b4[d][p].iter().map(|&c| u64::from(c)).sum();
            dt3[p] = self.direct_b3[d][p].iter().map(|&c| u64::from(c)).sum();
            has_b4[p] = dt4[p] > 0 || inc[p].iter().any(|&(ei, _, _)| et4[ei] > 0);
        }

        let mut dir4_sharp = [0.15f64; 16];
        let mut dir3_sharp = [0.15f64; 16];
        for p in 0..16 {
            if dt4[p] > 0 {
                let d4 = &self.direct_b4[d][p];
                let mut best_w = 0u32;
                for c in 0..16 {
                    let w = d4[c].saturating_add(d4[(c + 1) & 15]).saturating_add(d4[(c + 15) & 15]);
                    if w > best_w { best_w = w; }
                }
                let frac = f64::from(best_w) / (dt4[p] as f64);
                dir4_sharp[p] = ((frac - 3.0 / 16.0) / 0.45).clamp(0.10, 1.0);
            }
            if dt3[p] > 0 {
                let d3 = &self.direct_b3[d][p];
                let mut best_w = 0u32;
                for c in 0..8 {
                    let w = d3[c].saturating_add(d3[(c + 1) & 7]).saturating_add(d3[(c + 7) & 7]);
                    if w > best_w { best_w = w; }
                }
                let frac = f64::from(best_w) / (dt3[p] as f64);
                dir3_sharp[p] = ((frac - 3.0 / 8.0) / 0.35).clamp(0.10, 1.0);
            }
        }

        let pixel_unary = |p: usize, x: usize| -> f64 {
            let mut cost = f64::from(self.anchor_viol[d][p][x]) * 10_000.0;
            // Scale inter-block direct anchors by peak sharpness above uniform noise so unanimous
            // direct anchors remain authoritative while flat/noisy inter-block votes defer to edges.
            if dt4[p] > 0 {
                let eff = (dt4[p].min(400)) as f64 * (1.25 * dir4_sharp[p]);
                let scale = eff / (dt4[p] as f64);
                let dir = &self.direct_b4[d][p];
                for v in 0..16 {
                    if dir[v] != 0 {
                        cost += f64::from(dir[v]) * scale * (circ_dist(x, v, 16).min(4) as f64);
                    }
                }
            }
            if dt3[p] > 0 {
                let eff = (dt3[p].min(200)) as f64 * (1.25 * dir3_sharp[p]);
                let scale = eff / (dt3[p] as f64);
                let dir = &self.direct_b3[d][p];
                let x3 = x >> 1;
                for v in 0..8 {
                    if dir[v] != 0 {
                        cost += f64::from(dir[v]) * scale * (circ_dist(x3, v, 8).min(3) as f64) * 2.0;
                    }
                }
            }
            if dt4[p] == 0 && dt3[p] == 0 {
                cost += (circ_dist(x, self.zero_pref, 16) as f64) * 0.01;
            }
            if !has_b4[p] {
                cost += ((x & 1) as f64) * 0.001;
            }
            cost
        };

        let edge_cost = |ei: usize, dp: usize, dq: usize| -> f64 {
            let mut c = 0.0f64;
            if et4[ei] > 0 {
                let diff = (dp + 16 - dq) & 15;
                let eff = (et4[ei].min(400)) as f64;
                let scale = eff / (et4[ei] as f64);
                let hist = &self.edge_b4[d][ei];
                for v in 0..16 {
                    if hist[v] != 0 {
                        c += f64::from(hist[v]) * scale * (circ_dist(diff, v, 16).min(4) as f64);
                    }
                }
            }
            if et3[ei] > 0 {
                let diff3 = ((dp >> 1) + 8 - (dq >> 1)) & 7;
                let eff = (et3[ei].min(200)) as f64;
                let scale = eff / (et3[ei] as f64);
                let hist = &self.edge_b3[d][ei];
                for v in 0..8 {
                    if hist[v] != 0 {
                        c += f64::from(hist[v]) * scale * (circ_dist(diff3, v, 8).min(3) as f64) * 2.0;
                    }
                }
            }
            if et2[ei] > 0 {
                let diff2 = ((dp >> 2) + 4 - (dq >> 2)) & 3;
                let eff = (et2[ei].min(100)) as f64;
                let scale = eff / (et2[ei] as f64);
                let hist = &self.edge_b2[d][ei];
                for v in 0..4 {
                    if hist[v] != 0 {
                        c += f64::from(hist[v]) * scale * (circ_dist(diff2, v, 4).min(2) as f64) * 2.0;
                    }
                }
            }
            c
        };

        // Build two complementary initializations: (1) maximum-confidence spanning tree rooted at
        // universal anchor pixel 0 (prevents coordinate-descent islands when direct votes are noisy)
        // and (2) independent per-pixel unary init; refine both and keep the lower total cost.
        let mut edge_conf = [0.0f64; 24];
        for ei in 0..24 {
            let mut c = 0.0;
            if et4[ei] > 0 {
                let pk = self.edge_b4[d][ei].iter().copied().max().unwrap_or(0) as f64;
                c += (pk / (et4[ei] as f64)) * ((et4[ei] as f64 + 1.0).ln());
            }
            if et3[ei] > 0 {
                let pk = self.edge_b3[d][ei].iter().copied().max().unwrap_or(0) as f64;
                c += 0.5 * (pk / (et3[ei] as f64)) * ((et3[ei] as f64 + 1.0).ln());
            }
            if et2[ei] > 0 {
                let pk = self.edge_b2[d][ei].iter().copied().max().unwrap_or(0) as f64;
                c += 0.25 * (pk / (et2[ei] as f64)) * ((et2[ei] as f64 + 1.0).ln());
            }
            edge_conf[ei] = c;
        }
        let mut init_tree = [self.zero_pref; 16];
        let mut placed = [false; 16];
        {
            let mut best_x = self.zero_pref;
            let mut best_c = f64::INFINITY;
            for x in 0..16 {
                let c = pixel_unary(0, x);
                if c < best_c {
                    best_c = c;
                    best_x = x;
                }
            }
            init_tree[0] = best_x;
            placed[0] = true;
        }
        for _ in 1..16 {
            let mut next_p = None;
            let mut best_e = -1.0f64;
            for p in 0..16 {
                if placed[p] {
                    continue;
                }
                let mut e_sum = 0.0;
                for &(ei, nb, _) in &inc[p] {
                    if placed[nb] {
                        e_sum += edge_conf[ei];
                    }
                }
                if e_sum > best_e {
                    best_e = e_sum;
                    next_p = Some(p);
                }
            }
            let p = next_p.unwrap_or_else(|| (0..16).find(|&q| !placed[q]).unwrap());
            let mut best_x = self.zero_pref;
            let mut best_c = f64::INFINITY;
            for x in 0..16 {
                let mut c = pixel_unary(p, x);
                for &(ei, nb, is_first) in &inc[p] {
                    if placed[nb] {
                        c += if is_first { edge_cost(ei, x, init_tree[nb]) } else { edge_cost(ei, init_tree[nb], x) };
                    }
                }
                if c < best_c {
                    best_c = c;
                    best_x = x;
                }
            }
            init_tree[p] = best_x;
            placed[p] = true;
        }
        let mut init_unary = [self.zero_pref; 16];
        for p in 0..16 {
            let mut best_x = self.zero_pref;
            let mut best_c = f64::INFINITY;
            for x in 0..16 {
                let c = pixel_unary(p, x);
                if c < best_c {
                    best_c = c;
                    best_x = x;
                }
            }
            init_unary[p] = best_x;
        }

        let total_ix_cost = |cand: &[usize; 16]| -> f64 {
            let mut tot = 0.0f64;
            for p in 0..16 {
                tot += pixel_unary(p, cand[p]);
            }
            for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                tot += edge_cost(ei, cand[p], cand[q]);
            }
            tot
        };

        let refine = |mut cand: [usize; 16]| -> ([usize; 16], f64) {
            for _sweep in 0..16 {
                let mut changed = false;
                for p in 0..16 {
                    let mut best_x = cand[p];
                    let mut best_c = pixel_unary(p, best_x)
                        + inc[p]
                            .iter()
                            .map(|&(ei, nb, is_first)| if is_first { edge_cost(ei, best_x, cand[nb]) } else { edge_cost(ei, cand[nb], best_x) })
                            .sum::<f64>();
                    for x in 0..16 {
                        if x == cand[p] {
                            continue;
                        }
                        let c = pixel_unary(p, x)
                            + inc[p]
                                .iter()
                                .map(|&(ei, nb, is_first)| if is_first { edge_cost(ei, x, cand[nb]) } else { edge_cost(ei, cand[nb], x) })
                                .sum::<f64>();
                        if c + 1e-9 < best_c {
                            best_c = c;
                            best_x = x;
                        }
                    }
                    if best_x != cand[p] {
                        cand[p] = best_x;
                        changed = true;
                    }
                }
                let mut best_all = cand;
                let mut best_all_c = total_ix_cost(&cand);
                for shift in 1..16 {
                    let mut shifted = [0usize; 16];
                    for p in 0..16 {
                        shifted[p] = (cand[p] + shift) & 15;
                    }
                    let sc = total_ix_cost(&shifted);
                    if sc + 1e-9 < best_all_c {
                        best_all_c = sc;
                        best_all = shifted;
                    }
                }
                if best_all != cand {
                    cand = best_all;
                    changed = true;
                }
                if !changed {
                    break;
                }
            }
            let c = total_ix_cost(&cand);
            (cand, c)
        };

        let (cand_t, cost_t) = refine(init_tree);
        let (cand_u, cost_u) = refine(init_unary);
        let cur = if cost_u + 1e-9 < cost_t { cand_u } else { cand_t };

        let mut ix = [0i16; 16];
        for p in 0..16 {
            ix[p] = if cur[p] >= 8 { cur[p] as i16 - 16 } else { cur[p] as i16 };
        }
        ix
    }
}

/// Streaming full-chunk BC6H dictionary solver for `e[0]` and `e[1]` (top 8 bits of 16-bit
/// working values, `wrap_xor = 0x80` since `bc6` flips bit 15 before packing) and primary 4-bit
/// index entries (enforcing exact BC6H anchor MSB=0 invariants, intra-block 4x4 smoothness, and
/// direct `ir == 0` neighbor anchoring).
struct Bc6DictAcc {
    ep: DictGraphAcc<6>,
    ix: IxDictAcc,
}

impl Bc6DictAcc {
    fn new() -> Self {
        Self {
            ep: DictGraphAcc::new([8; 6], [0x80; 6], &[(0, 3), (1, 4), (2, 5)]),
            ix: IxDictAcc::new(8),
        }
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

        let mut root_ir: Vec<Option<u8>> = vec![None; n];
        let mut valid_ir: Vec<bool> = vec![false; n];
        let mut ix_acc: Vec<[u8; 16]> = vec![[0u8; 16]; n];
        let mut ix_bits_v: Vec<u8> = vec![0; n];
        let mut ix_min_b: Vec<u8> = vec![4; n];

        for i in 0..n {
            let s = &recs[i * 32..(i + 1) * 32];
            let mode = s[30].wrapping_add(1);
            if !(1..=14).contains(&mode) {
                continue;
            }
            let (er, ir) = refs(s, true);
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

            // Primary 4-bit top-nibble index chain tracking for BC6H (modes 1..=10: 3-bit 2-subset,
            // modes 11..=14: 4-bit 1-subset). Because `bcpack::bc6` adds `1 << (bits - 1)` before
            // packing, anchor MSB=0 corresponds to `sum >= 8` (violation when `sum < 8`).
            let two = mode < 11;
            let b0 = if two { 3u8 } else { 4u8 };
            ix_bits_v[i] = b0;
            let sh_ix = 4 - b0;
            let mask4 = (0x0fu8 << sh_ix) & 0x0f;
            let mut pix = [0u8; 16];
            for k in 0..8 {
                let pair = nibbles(s[22 + k], k < 6);
                for h in 0..2 {
                    pix[2 * k + h] = ((pair[h] as i32 as u8) << sh_ix) & mask4;
                }
            }
            let (base_ix, r_ir, min_b, ok_ir) = if ir == 0 {
                ([0u8; 16], None, b0, true)
            } else if ir <= i {
                let p_idx = i - ir;
                let ok_i = valid_ir[p_idx] && (root_ir[p_idx].is_none() || b0 >= ix_bits_v[p_idx]);
                (ix_acc[p_idx], root_ir[p_idx], ix_min_b[p_idx].min(b0), ok_i)
            } else {
                ([0u8; 16], Some((ir - i - 1) as u8), b0, true)
            };
            root_ir[i] = r_ir;
            ix_min_b[i] = min_b;
            valid_ir[i] = ok_ir;
            if ok_ir {
                for p in 0..16 {
                    ix_acc[i][p] = (base_ix[p] & mask4).wrapping_add(pix[p]) & mask4;
                }
                if let Some(sl) = r_ir {
                    let sl_i = usize::from(sl);
                    let part = usize::from(s[31] & 31);
                    let anchors: &[u8] = if two { &[0, ANCHOR2[part]] } else { &[0] };
                    for &ap in anchors {
                        self.ix.feed_anchor(sl_i, usize::from(ap), ix_acc[i][usize::from(ap)], min_b, b0, true);
                    }
                    if !two {
                        for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                            self.ix.feed_edge(sl_i, ei, ix_acc[i][p], ix_acc[i][q], min_b, b0, 1);
                        }
                    } else {
                        let pmask = PART2_MASK[part];
                        for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                            if ((pmask >> p) & 1) == ((pmask >> q) & 1) {
                                self.ix.feed_edge(sl_i, ei, ix_acc[i][p], ix_acc[i][q], min_b, b0, 1);
                            }
                        }
                    }
                }
            }
        }
        let mut chunk_anc: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_rel: HashMap<(u8, u8), [CircVote; 6]> = HashMap::new();
        let mut chunk_pairs: HashMap<u8, Vec<CircVote>> = HashMap::new();
        for u in 0..n {
            if valid[u] {
                if let Some(sl) = root[u] {
                    let pv = chunk_pairs.entry(sl).or_insert_with(|| vec![CircVote::default(); 3]);
                    for c in 0..3 {
                        let diff = ((e01[u][3 + c] >> 8) as u8).wrapping_sub((e01[u][c] >> 8) as u8);
                        pv[c].add_weighted(u32::from(diff), 8, 1.0);
                    }
                }
            }
            for v in [u ^ 1, u ^ 2, u ^ 4] {
                if v >= n || v <= u {
                    continue;
                }
                if valid[u] && valid[v] {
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
                if valid_ir[u] && valid_ir[v] && ix_bits_v[u] == ix_bits_v[v] {
                    match (root_ir[u], root_ir[v]) {
                        (Some(su), None) => self.ix.feed_direct(usize::from(su), &ix_acc[u], &ix_acc[v], ix_min_b[u], ix_bits_v[u]),
                        (None, Some(sv)) => self.ix.feed_direct(usize::from(sv), &ix_acc[v], &ix_acc[u], ix_min_b[v], ix_bits_v[v]),
                        _ => {}
                    }
                }
            }
        }
        self.ep.commit_chunk_anchors(&chunk_anc);
        self.ep.commit_chunk_rel(chunk_rel);
        self.ep.commit_chunk_pairs(&chunk_pairs);
    }

    fn solve(&self) -> (Vec<([[u16; 3]; 4], [i16; 16])>, usize) {
        let (ep_bytes, fitted) = self.ep.solve();
        let inc = IxDictAcc::build_inc();
        let mut out = Vec::with_capacity(DICT);
        for d in 0..DICT {
            let e0 = [u16::from(ep_bytes[d][0]) << 8, u16::from(ep_bytes[d][1]) << 8, u16::from(ep_bytes[d][2]) << 8];
            let e1 = [u16::from(ep_bytes[d][3]) << 8, u16::from(ep_bytes[d][4]) << 8, u16::from(ep_bytes[d][5]) << 8];
            let ix = self.ix.solve_slot(d, &inc);
            out.push(([e0, e1, e0, e1], ix));
        }
        (out, fitted)
    }
}

/// Streaming full-chunk BC7 dictionary solver: fits all 255 endpoint entries (`rows[0]` top 8 bits
/// in logical un-rotated RGBA order across all rotations `rot = 0..3`, with separate RGB and alpha
/// root tracking, low-spread swap-immune anchors prioritizing >= 6-bit precision, intra-block
/// `(ep0, ep1)` pair coupling, per-chunk capped anchors/edges, and bounded intra-chain non-wrapping)
/// and precision-separated primary 4-bit index entries.
struct Bc7DictAcc {
    ep: DictGraphAcc<8>,
    ix: IxDictAcc,
    /// Fallback per-slot anchor histograms from all-zero (`[0; 6]` / `[0; 8]`) `er == 0` blocks,
    /// kept separate from primary anchors so UV-gutter black padding never poisons non-black slots
    /// and only consulted in `solve()` if a slot lacks both non-zero anchors and wrap constraints.
    zero_anc: Vec<[[u32; 256]; 8]>,
}

impl Bc7DictAcc {
    fn new() -> Self {
        Self {
            ep: DictGraphAcc::new([8; 8], [0; 8], &[(0, 1), (2, 3), (4, 5), (6, 7)]),
            ix: IxDictAcc::new(0),
            zero_anc: vec![[[0u32; 256]; 8]; DICT],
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
        let mut has_alpha: Vec<bool> = vec![false; n];
        let mut ep_prec: Vec<[u8; 4]> = vec![[0u8; 4]; n];
        let mut row0: Vec<[u16; 8]> = vec![[0u16; 8]; n];

        let mut root_ir: Vec<Option<u8>> = vec![None; n];
        let mut valid_ir: Vec<bool> = vec![false; n];
        let mut ix_acc: Vec<[u8; 16]> = vec![[0u8; 16]; n];
        let mut ix_bits_v: Vec<u8> = vec![0; n];
        let mut ix_min_b: Vec<u8> = vec![4; n];
        let mut chunk_pairs: HashMap<u8, Vec<CircVote>> = HashMap::new();

        for i in 0..n {
            let s = &recs[i * 32..(i + 1) * 32];
            let (er, ir) = refs(s, true);
            let c = ctrl7[(usize::from(s[31] & 15) << 5) | usize::from(s[30] & 31)];
            if c == 0 {
                continue;
            }
            let mode = usize::from(c & 7);
            let prec = prec_of(c);
            ep_prec[i] = prec;
            let subs = usize::from((c & 0xff) >> 6);
            let three = subs == 3;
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
                // `bcpack::bc7` keeps `ep.rows[0]` in un-rotated `[R0,R1,G0,G1,B0,B1,A0,A1]` order
                // for every rotation `rot = 0..3`, so all rotations contribute directly.
                if let Some(sl) = r_rgb {
                    self.ep.uses[usize::from(sl)] += 1;
                    let pv = chunk_pairs.entry(sl).or_insert_with(|| vec![CircVote::default(); 4]);
                    for ch in 0..3 {
                        if prec[ch] >= 5 {
                            let diff = ((row0[i][2 * ch + 1] >> 8) as u8).wrapping_sub((row0[i][2 * ch] >> 8) as u8);
                            pv[ch].add_weighted(u32::from(diff), 8, 1.0);
                        }
                    }
                    if er > 0 && er <= i {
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
                    if prec[3] >= 5 {
                        let pv = chunk_pairs.entry(sl_a).or_insert_with(|| vec![CircVote::default(); 4]);
                        let diff = ((row0[i][7] >> 8) as u8).wrapping_sub((row0[i][6] >> 8) as u8);
                        pv[3].add_weighted(u32::from(diff), 8, 1.0);
                        if er > 0 && er <= i {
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
            }

            // Primary 4-bit top-nibble index chain tracking.
            // To remain bit-exact against `bcpack::add_index` with `dict.bits[0] = 4`, track the
            // chain's minimum bit-width `min_b` and invalidate chains that narrow after an addition
            // (`b0 < ix_bits_v[p]`), which could otherwise lose a carry from the dropped LSBs.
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
            let (base_ix, r_ir, min_b, ok_ir) = if ir == 0 {
                ([0u8; 16], None, b0, true)
            } else if ir <= i {
                let p_idx = i - ir;
                let ok = valid_ir[p_idx] && (root_ir[p_idx].is_none() || b0 >= ix_bits_v[p_idx]);
                (ix_acc[p_idx], root_ir[p_idx], ix_min_b[p_idx].min(b0), ok)
            } else {
                ([0u8; 16], Some((ir - i - 1) as u8), b0, true)
            };
            root_ir[i] = r_ir;
            ix_min_b[i] = min_b;
            valid_ir[i] = ok_ir;
            if ok_ir {
                for p in 0..16 {
                    ix_acc[i][p] = (base_ix[p] & mask4).wrapping_add(pix[p]) & mask4;
                }
                if let Some(sl) = r_ir {
                    let sl_i = usize::from(sl);
                    let part = usize::from((c >> 8) & 63);
                    let anchors: &[u8] = match subs {
                        2 => &[0, ANCHOR2[part]],
                        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
                        _ => &[0],
                    };
                    for &ap in anchors {
                        self.ix.feed_anchor(sl_i, usize::from(ap), ix_acc[i][usize::from(ap)], min_b, b0, false);
                    }
                    // Precision-separated intra-block orthogonal smoothness on same-subset pixel pairs.
                    match subs {
                        1 => {
                            for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                                self.ix.feed_edge(sl_i, ei, ix_acc[i][p], ix_acc[i][q], min_b, b0, 1);
                            }
                        }
                        2 => {
                            let pmask = PART2_MASK[part];
                            for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                                if ((pmask >> p) & 1) == ((pmask >> q) & 1) {
                                    self.ix.feed_edge(sl_i, ei, ix_acc[i][p], ix_acc[i][q], min_b, b0, 1);
                                }
                            }
                        }
                        3 => {
                            let pack = PART3_PACK[part];
                            for (ei, &(p, q)) in ORTHO4_EDGES.iter().enumerate() {
                                if ((pack >> (2 * p)) & 3) == ((pack >> (2 * q)) & 3) {
                                    self.ix.feed_edge(sl_i, ei, ix_acc[i][p], ix_acc[i][q], min_b, b0, 1);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Spatial neighbor comparisons (`u^1`, `u^2`, `u^4`):
        // - Only accept swap-immune low-spread (`|v0 - v1| <= 24`) `er == 0`-rooted neighbors,
        //   because BC7 endpoints `(ep0, ep1)` are unordered (controlled by pixel-0 anchor MSB=0)
        //   and high-spread contacts create tight false peaks shifted by +/-|v0 - v1|.
        // - Separate all-zero UV-gutter `er == 0` blocks into `zero_anc` so black UV padding
        //   adjacent to skin/albedo UV islands never poisons non-black dictionary slots.
        // - Apply unbiased quantization centering (`((1 << (8 - p_anc)) - 1) / 2`) and weight
        //   high-precision contacts (`p_min >= 7`: 4x, `p_min == 6`: 2x, `p_min <= 5`: 1x) so
        //   lower-precision modes never bias 7/8-bit slots downward.
        let mut chunk_anc_low: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_anc_zero: HashMap<(u8, usize), Vec<u8>> = HashMap::new();
        let mut chunk_rel: HashMap<(u8, u8), [CircVote; 8]> = HashMap::new();
        let mut push_anc = |sl: u8, ch: usize, dict_r: &[u16; 8], anc_r: &[u16; 8], p_dict: u8, p_anc: u8| {
            let k0 = 2 * ch;
            let k1 = 2 * ch + 1;
            let v0 = (anc_r[k0] >> 8) as u8;
            let v1 = (anc_r[k1] >> 8) as u8;
            if v0.abs_diff(v1) > 24 {
                return;
            }
            let bias: u8 = if p_anc < 8 { (((1u16 << (8 - p_anc)) - 1) / 2) as u8 } else { 0 };
            let est0 = v0.wrapping_sub((dict_r[k0] >> 8) as u8).wrapping_add(bias);
            let est1 = v1.wrapping_sub((dict_r[k1] >> 8) as u8).wrapping_add(bias);
            let ra_zero = if ch < 3 {
                anc_r[0..6].iter().all(|&x| (x >> 8) == 0)
            } else {
                anc_r.iter().all(|&x| (x >> 8) == 0)
            };
            if ra_zero {
                chunk_anc_zero.entry((sl, k0)).or_default().push(est0);
                chunk_anc_zero.entry((sl, k1)).or_default().push(est1);
            } else {
                let p_min = p_dict.min(p_anc);
                let copies = if p_min >= 7 { 4 } else if p_min == 6 { 2 } else { 1 };
                let e0 = chunk_anc_low.entry((sl, k0)).or_default();
                for _ in 0..copies {
                    e0.push(est0);
                }
                let e1 = chunk_anc_low.entry((sl, k1)).or_default();
                for _ in 0..copies {
                    e1.push(est1);
                }
            }
        };
        for u in 0..n {
            for v in [u ^ 1, u ^ 2, u ^ 4] {
                if v >= n || v <= u {
                    continue;
                }
                if valid_ep[u] && valid_ep[v] {
                    match (root_rgb[u], root_rgb[v]) {
                        (Some(su), None) => {
                            for ch in 0..3 {
                                push_anc(su, ch, &row0[u], &row0[v], ep_prec[u][ch], ep_prec[v][ch]);
                            }
                        }
                        (None, Some(sv)) => {
                            for ch in 0..3 {
                                push_anc(sv, ch, &row0[v], &row0[u], ep_prec[v][ch], ep_prec[u][ch]);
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
                                push_anc(su, 3, &row0[u], &row0[v], ep_prec[u][3], ep_prec[v][3]);
                            }
                            (None, Some(sv)) => {
                                push_anc(sv, 3, &row0[v], &row0[u], ep_prec[v][3], ep_prec[u][3]);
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
                if valid_ir[u] && valid_ir[v] && ix_bits_v[u] == ix_bits_v[v] && ix_bits_v[u] >= 3 {
                    match (root_ir[u], root_ir[v]) {
                        (Some(su), None) => self.ix.feed_direct(usize::from(su), &ix_acc[u], &ix_acc[v], ix_min_b[u], ix_bits_v[u]),
                        (None, Some(sv)) => self.ix.feed_direct(usize::from(sv), &ix_acc[v], &ix_acc[u], ix_min_b[v], ix_bits_v[v]),
                        _ => {}
                    }
                }
            }
        }
        self.ep.commit_chunk_anchors(&chunk_anc_low);
        for (&(sl, k), vals) in &chunk_anc_zero {
            let len = vals.len();
            if len == 0 {
                continue;
            }
            let hist = &mut self.zero_anc[usize::from(sl)][k];
            const ZERO_CAP: usize = 16;
            if len <= ZERO_CAP {
                for &v in vals {
                    hist[usize::from(v)] = hist[usize::from(v)].saturating_add(1);
                }
            } else {
                for j in 0..ZERO_CAP {
                    let v = vals[(j * len) / ZERO_CAP];
                    hist[usize::from(v)] = hist[usize::from(v)].saturating_add(1);
                }
            }
        }
        self.ep.commit_chunk_rel(chunk_rel);
        self.ep.commit_chunk_pairs(&chunk_pairs);
    }

    fn solve(&mut self) -> (Vec<(u16, [[u16; 8]; 3], [i16; 16])>, usize) {
        // Consult all-zero UV-gutter anchors only for slots/channels that have neither non-zero
        // low-spread anchors nor intra-chain wrap constraints (e.g. solid black 1-block slots).
        for s in 0..DICT {
            for k in 0..8 {
                let primary_tot: u64 = self.ep.anchor[s][k].iter().map(|&c| u64::from(c)).sum();
                if primary_tot < 8 && self.ep.wrap_steps[s][k] < 64 {
                    for v in 0..256 {
                        let z = self.zero_anc[s][k][v];
                        if z != 0 {
                            self.ep.anchor[s][k][v] = self.ep.anchor[s][k][v].saturating_add(z);
                        }
                    }
                }
            }
        }
        let (ep_bytes, fitted) = self.ep.solve();
        let inc = IxDictAcc::build_inc();
        let mut out = Vec::with_capacity(DICT);
        for d in 0..DICT {
            let mut rows = [[0u16; 8]; 3];
            for col in 0..8 {
                rows[0][col] = u16::from(ep_bytes[d][col]) << 8;
            }
            let ix = self.ix.solve_slot(d, &inc);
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
    // 50,000 evenly distributed BC1 chunks spanning the full archive range.
    let limits: [usize; 8] = [0, 50_000, 0, usize::MAX, usize::MAX, usize::MAX, usize::MAX, usize::MAX];
    let mut sampled_counts = [0usize; 8];
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);

    // Co-occurrence, frequency, constant-endpoint, and residual transition accumulators.
    let mut h1 = Box::new([[0u64; 256]; 256]);
    let mut v1 = Box::new([[0u64; 256]; 256]);
    let mut d1_1 = Box::new([[0u64; 256]; 256]);
    let mut d2_1 = Box::new([[0u64; 256]; 256]);
    let mut rr1 = Box::new([[0u64; 256]; 256]);
    let mut f1 = [0u64; 256];
    let mut feq1 = [0u64; 256];
    let mut fr1 = [0u64; 256];

    let mut h3c = Box::new([[0u64; 256]; 256]);
    let mut v3c = Box::new([[0u64; 256]; 256]);
    let mut d1_3c = Box::new([[0u64; 256]; 256]);
    let mut d2_3c = Box::new([[0u64; 256]; 256]);
    let mut rr3c = Box::new([[0u64; 256]; 256]);
    let mut f3c = [0u64; 256];
    let mut feq3c = [0u64; 256];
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
    let mut known_bc7_mode = [255u8; 512];
    let mut known_bc7_prec = [[0u8; 4]; 512];
    let mut known_bc7_rot_ch = [3u8; 512];
    let bc7_mode_bits: [u8; 8] = [3, 3, 2, 2, 3, 2, 4, 2];
    const BC7_EP_BITS: [[u8; 4]; 8] = [[4, 4, 4, 0], [6, 6, 6, 0], [5, 5, 5, 0], [7, 7, 7, 0], [5, 5, 5, 6], [7, 7, 7, 8], [7, 7, 7, 7], [5, 5, 5, 5]];
    let edges4: Vec<(usize, usize)> = grid4_edges().into_iter().map(|(a, b, _)| (a.min(b), a.max(b))).collect();

    // Streaming full-chunk graph + intra-chain non-wrapping dictionary accumulators.
    let mut acc1 = DictGraphAcc::<6>::new([5, 6, 5, 5, 6, 5], [0; 6], &[(0, 3), (1, 4), (2, 5)]);
    let mut acc3 = DictGraphAcc::<8>::new([5, 6, 5, 5, 6, 5, 8, 8], [0, 0, 0, 0, 0, 0, 0x80, 0x80], &[(0, 3), (1, 4), (2, 5), (6, 7)]);
    let mut acc4 = DictGraphAcc::<2>::new([8, 8], [0x80, 0x80], &[(0, 1)]);
    let mut acc5 = DictGraphAcc::<4>::new([8, 8, 8, 8], [0x80; 4], &[(0, 1), (2, 3)]);
    let mut acc6 = Bc6DictAcc::new();
    // Sampled BC3/BC4/BC5 chunk descriptors re-streamed once `d3/d4/d5` are solved so 100% of
    // `ir == 0` blocks (including dict-rooted `er > i` chains) classify cleanly as 8-step vs 6-step.
    let mut bc345_refs: Vec<(usize, u64, usize, usize, u8)> = Vec::new();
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
                    let mut ep_hist = [[0u8; 6]; 256];
                    let mut ep_ok = [false; 256];
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (er, ir) = refs(s, false);
                        let (base_ep, ok) = if er == 0 {
                            ([0u8; 6], true)
                        } else if er <= bi && ep_ok[(bi - er) & 255] {
                            (ep_hist[(bi - er) & 255], true)
                        } else {
                            ([0u8; 6], false)
                        };
                        let ep = [
                            base_ep[0].wrapping_add(zz(s[2], 5)) & 31,
                            base_ep[1].wrapping_add(zz(s[3], 6)) & 63,
                            base_ep[2].wrapping_add(zz(s[4], 5)) & 31,
                            base_ep[3].wrapping_add(zz(s[5], 5)) & 31,
                            base_ep[4].wrapping_add(zz(s[6], 6)) & 63,
                            base_ep[5].wrapping_add(zz(s[7], 5)) & 31,
                        ];
                        ep_hist[bi & 255] = ep;
                        ep_ok[bi & 255] = ok;
                        let q = [usize::from(s[8]), usize::from(s[9]), usize::from(s[10]), usize::from(s[11])];
                        if ir == 0 {
                            for &x in &q { f1[x] += 1; }
                            if ok && ep[0] == ep[3] && ep[1] == ep[4] && ep[2] == ep[5] {
                                for &x in &q { feq1[x] += 1; }
                            }
                            h1[q[0]][q[1]] += 1;
                            h1[q[2]][q[3]] += 1;
                            v1[q[0]][q[2]] += 1;
                            v1[q[1]][q[3]] += 1;
                            d1_1[q[0]][q[3]] += 1;
                            d2_1[q[1]][q[2]] += 1;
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
                    for (bi, s) in recs.chunks_exact(stride).enumerate() {
                        let (_, ir) = refs(s, true);
                        let q = [usize::from(s[20]), usize::from(s[21]), usize::from(s[22]), usize::from(s[23])];
                        if ir == 0 {
                            for &x in &q { f3c[x] += 1; }
                            h3c[q[0]][q[1]] += 1;
                            h3c[q[2]][q[3]] += 1;
                            v3c[q[0]][q[2]] += 1;
                            v3c[q[1]][q[3]] += 1;
                            d1_3c[q[0]][q[3]] += 1;
                            d2_3c[q[1]][q[2]] += 1;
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
                    bc345_refs.push((file_idx, file_off, src_len, blocks, 3));
                }
                4 => {
                    acc4.feed_plain(&recs, stride, false, |s| [zz(s[2], 8), zz(s[3], 8)]);
                    bc345_refs.push((file_idx, file_off, src_len, blocks, 4));
                }
                5 => {
                    acc5.feed_plain(&recs, stride, true, |s| [zz(s[4], 8), zz(s[5], 8), zz(s[6], 8), zz(s[7], 8)]);
                    bc345_refs.push((file_idx, file_off, src_len, blocks, 5));
                }
                6 => {
                    acc6.feed(&recs);
                }
                7 => {
                    // Refresh known primary index bit widths and per-code endpoint precisions
                    // every 100 chunks so ir != 0 blocks reconstruct exact primary indices and
                    // er == 0-rooted Mode 4 blocks measure exact rotated vs non-rotated endpoint spreads.
                    if sampled_counts[7] >= 100 && sampled_counts[7] % 100 == 0 {
                        for code in 0..512 {
                            if let Some(m) = classify_bc7_mode(&bc7_stats[code]) {
                                known_bc7_bits[code] = bc7_mode_bits[m];
                                known_bc7_mode[code] = m as u8;
                                let mut prec = BC7_EP_BITS[m];
                                if matches!(m, 4 | 5) {
                                    let st = &bc7_stats[code];
                                    let rot_ch = [3usize, 0, 1, 2]
                                        .into_iter()
                                        .max_by_key(|&ch| st.ep_max[ch])
                                        .unwrap_or(3);
                                    known_bc7_rot_ch[code] = rot_ch as u8;
                                    if rot_ch != 3 {
                                        prec.swap(3, rot_ch);
                                    }
                                } else if matches!(m, 0 | 1 | 3 | 6 | 7) {
                                    prec[0] += 1;
                                }
                                known_bc7_prec[code] = prec;
                            }
                        }
                    }
                    let use_recon = sampled_counts[7] >= 100;
                    let mut hist_ix = [(0u8, [0i16; 16]); 256];
                    let mut hist_ep = [(false, [0u16; 8]); 256];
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
                        let (er, ir) = refs(s, true);
                        // Track exact er == 0-rooted row0 endpoints to determine Mode 4 sel bit cleanly.
                        if use_recon {
                            let km = known_bc7_mode[code];
                            let prec = known_bc7_prec[code];
                            let (ep_ok, base) = if km >= 8 {
                                (false, [0u16; 8])
                            } else if er == 0 {
                                (true, [0u16; 8])
                            } else if er <= bi && hist_ep[(bi - er) & 255].0 {
                                (true, hist_ep[(bi - er) & 255].1)
                            } else {
                                (false, [0u16; 8])
                            };
                            if ep_ok {
                                let three = matches!(km, 0 | 2);
                                let a = |v: u8| if three { 0 } else { v };
                                let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], a(s[10]), a(s[11])];
                                let mut r0 = [0u16; 8];
                                let cols = if prec[3] > 0 { 8 } else { 6 };
                                for col in 0..cols {
                                    let p = u32::from(prec[col / 2]);
                                    if p == 0 { continue; }
                                    let mask = 0xffffu16 << (16 - p);
                                    let v = st0[col];
                                    let res = (u16::from(v >> 1) ^ if v & 1 != 0 { 0xffff } else { 0 }) << (16 - p);
                                    r0[col] = (base[col] & mask).wrapping_add(res);
                                }
                                hist_ep[bi & 255] = (true, r0);
                                if km == 4 {
                                    let rot_ch = usize::from(known_bc7_rot_ch[code]);
                                    let mut rs = 0u64;
                                    let mut os = 0u64;
                                    for ch in 0..4 {
                                        let d = u64::from(((r0[2 * ch] >> 8) as u8).abs_diff((r0[2 * ch + 1] >> 8) as u8));
                                        if ch == rot_ch { rs = d; } else { os = os.max(d); }
                                    }
                                    st.m4_rot_spread += rs;
                                    st.m4_oth_spread += os;
                                    st.m4_spread_cnt += 1;
                                }
                            } else {
                                hist_ep[bi & 255] = (false, [0u16; 8]);
                            }
                        }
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

    let (d1, n1) = acc1.solve();
    let (d3, n3) = acc3.solve();
    let (d4, n4) = acc4.solve();
    let (d5, n5) = acc5.solve();
    let (d6, n6) = acc6.solve();

    // Pass 2A: Re-stream BC3/BC4/BC5 chunks using the solved `d3/d4/d5` endpoint dictionaries so
    // 100% of `ir == 0` blocks (including dict-rooted `er > i` chains) classify cleanly as 8-step
    // (`a0 > a1`), 6-step (`a0 < a1`), or constant (`a0 == a1`).
    {
        let mut cur_file: Option<(usize, File)> = None;
        let mut b345_meta: Vec<u8> = Vec::with_capacity(BATCH);
        let mut b345_in: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(BATCH);
        let feed_pair_half = |a0: u8,
                              a1: u8,
                              exact: bool,
                              a: &[usize; 8],
                              feq: &mut [u64; 64],
                              f8: &mut [u64; 64],
                              h8: &mut [[u64; 64]; 64],
                              v8: &mut [[u64; 64]; 64],
                              f6: &mut [u64; 64],
                              h6: &mut [[u64; 64]; 64],
                              v6: &mut [[u64; 64]; 64]| {
            if a0 == a1 {
                if exact {
                    for &x in a { feq[x] += 1; }
                }
            } else if a0 < a1 {
                // Require high contrast on dict-rooted blocks so small dict endpoint errors never
                // misclassify 8-step/constant blocks into the 6-step orientation breaker.
                let gap = a1 - a0;
                let w6: u64 = if exact {
                    if gap >= 12 { 8 } else { 1 }
                } else if gap >= 16 {
                    4
                } else {
                    0
                };
                if w6 > 0 {
                    for &x in a { f6[x] += w6; }
                    for row in 0..4 { h6[a[2 * row]][a[2 * row + 1]] += w6; }
                    for row in 0..3 {
                        v6[a[2 * row]][a[2 * (row + 1)]] += w6;
                        v6[a[2 * row + 1]][a[2 * (row + 1) + 1]] += w6;
                    }
                }
            } else {
                let gap = a0 - a1;
                let w: u64 = if exact {
                    if gap >= 12 { 8 } else if gap >= 7 { 1 } else { 0 }
                } else if gap >= 16 {
                    8
                } else {
                    0
                };
                if w > 0 {
                    for &x in a { f8[x] += w; }
                    for row in 0..4 { h8[a[2 * row]][a[2 * row + 1]] += w; }
                    for row in 0..3 {
                        v8[a[2 * row]][a[2 * (row + 1)]] += w;
                        v8[a[2 * row + 1]][a[2 * (row + 1) + 1]] += w;
                    }
                }
            }
        };
        let mut flush_b345 = |meta: &mut Vec<u8>, batch: &mut Vec<(u8, usize, Vec<u8>)>| {
            if batch.is_empty() {
                return;
            }
            for (kind, dec) in meta.drain(..).zip(decode_batch_parallel(batch, workers).into_iter()) {
                let Some((recs, stride)) = dec else { continue };
                match kind {
                    3 => {
                        let mut ep_hist = [[0u8; 8]; 256];
                        let mut ep_ex = [false; 256];
                        for (bi, s) in recs.chunks_exact(stride).enumerate() {
                            let (er, ir) = refs(s, true);
                            let (base, ex) = if er == 0 {
                                ([0u8; 8], true)
                            } else if er <= bi {
                                (ep_hist[(bi - er) & 255], ep_ex[(bi - er) & 255])
                            } else {
                                (d3[er - bi - 1], false)
                            };
                            let ep = [
                                base[0].wrapping_add(zz(s[14], 5)) & 31,
                                base[1].wrapping_add(zz(s[16], 6)) & 63,
                                base[2].wrapping_add(zz(s[18], 5)) & 31,
                                base[3].wrapping_add(zz(s[15], 5)) & 31,
                                base[4].wrapping_add(zz(s[17], 6)) & 63,
                                base[5].wrapping_add(zz(s[19], 5)) & 31,
                                base[6].wrapping_add(zz(s[4], 8)),
                                base[7].wrapping_add(zz(s[5], 8)),
                            ];
                            ep_hist[bi & 255] = ep;
                            ep_ex[bi & 255] = ex;
                            if ir != 0 { continue; }
                            if ex && ep[0] == ep[3] && ep[1] == ep[4] && ep[2] == ep[5] {
                                for j in 0..4 { feq3c[usize::from(s[20 + j])] += 1; }
                            }
                            let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[6 + j] & 63));
                            feed_pair_half(ep[6] ^ 0x80, ep[7] ^ 0x80, ex, &a, &mut feq3a, &mut f3a, &mut h3a, &mut v3a, &mut f3a6, &mut h3a6, &mut v3a6);
                        }
                    }
                    4 => {
                        let mut ep_hist = [[0u8; 2]; 256];
                        let mut ep_ex = [false; 256];
                        for (bi, s) in recs.chunks_exact(stride).enumerate() {
                            let (er, ir) = refs(s, false);
                            let (base, ex) = if er == 0 {
                                ([0u8; 2], true)
                            } else if er <= bi {
                                (ep_hist[(bi - er) & 255], ep_ex[(bi - er) & 255])
                            } else {
                                (d4[er - bi - 1], false)
                            };
                            let ep = [base[0].wrapping_add(zz(s[2], 8)), base[1].wrapping_add(zz(s[3], 8))];
                            ep_hist[bi & 255] = ep;
                            ep_ex[bi & 255] = ex;
                            if ir != 0 { continue; }
                            let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[4 + j] & 63));
                            feed_pair_half(ep[0] ^ 0x80, ep[1] ^ 0x80, ex, &a, &mut feq4, &mut f4, &mut h4, &mut v4, &mut f4_6, &mut h4_6, &mut v4_6);
                        }
                    }
                    5 => {
                        let mut ep_hist = [[0u8; 4]; 256];
                        let mut ep_ex = [false; 256];
                        for (bi, s) in recs.chunks_exact(stride).enumerate() {
                            let (er, ir) = refs(s, true);
                            let (base, ex) = if er == 0 {
                                ([0u8; 4], true)
                            } else if er <= bi {
                                (ep_hist[(bi - er) & 255], ep_ex[(bi - er) & 255])
                            } else {
                                (d5[er - bi - 1], false)
                            };
                            let ep: [u8; 4] = std::array::from_fn(|j| base[j].wrapping_add(zz(s[4 + j], 8)));
                            ep_hist[bi & 255] = ep;
                            ep_ex[bi & 255] = ex;
                            if ir != 0 { continue; }
                            for h in 0..2 {
                                let off = 8 + h * 8;
                                let a: [usize; 8] = std::array::from_fn(|j| usize::from(s[off + j] & 63));
                                feed_pair_half(ep[2 * h] ^ 0x80, ep[2 * h + 1] ^ 0x80, ex, &a, &mut feq5, &mut f5, &mut h5, &mut v5, &mut f5_6, &mut h5_6, &mut v5_6);
                            }
                        }
                    }
                    _ => {}
                }
            }
            batch.clear();
        };
        for &(file_idx, file_off, src_len, blocks, kind) in &bc345_refs {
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
            b345_meta.push(kind);
            b345_in.push((kind, blocks, src_buf));
            if b345_in.len() >= BATCH {
                flush_b345(&mut b345_meta, &mut b345_in);
            }
        }
        flush_b345(&mut b345_meta, &mut b345_in);
    }

    let rank1 = solve_quad_rank(&h1, &v1, &d1_1, &d2_1, &f1, &feq1, &fr1, &rr1);
    let rank3a = solve_pair_rank(&h3a, &v3a, &f3a, &feq3a, &h3a6, &v3a6, &f3a6);
    let rank3c = solve_quad_rank(&h3c, &v3c, &d1_3c, &d2_3c, &f3c, &feq3c, &fr3c, &rr3c);
    let rank4 = solve_pair_rank(&h4, &v4, &f4, &feq4, &h4_6, &v4_6, &f4_6);
    let rank5 = solve_pair_rank(&h5, &v5, &f5, &feq5, &h5_6, &v5_6, &f5_6);

    let (mut ctrl7, mut bc7_codes_mapped) = solve_ctrl7(bc7_stats.as_slice().try_into().unwrap());

    // Pass 2B: Stream all BC7 chunks in parallel batches through `Bc7DictAcc` using initial `ctrl7`.
    let mut acc7 = Bc7DictAcc::new();
    {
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
    }
    let (d7, n7) = acc7.solve();

    // Pass 3: Refine rare multi-subset BC7 partition codes (`ir0_count < 4096`) by adding
    // dict-rooted (`ir > bi`) blocks reconstructed with the solved `d7` primary index dictionary.
    let need_refine: [bool; 512] = std::array::from_fn(|code| {
        ctrl7[code] != 0 && matches!(ctrl7[code] & 7, 0 | 1 | 2 | 3 | 7) && bc7_stats[code].ir0_count < 4096
    });
    if need_refine.iter().any(|&b| b) {
        let mut cur_file: Option<(usize, File)> = None;
        let mut bc7_batch: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(BATCH);
        let mut feed_refine = |recs: &[u8], stride: usize| {
            let mut hist_ix = [(0u8, false, [0i16; 16]); 256];
            for (bi, s) in recs.chunks_exact(stride).enumerate() {
                let code = (usize::from(s[31] & 15) << 5) | usize::from(s[30] & 31);
                let c = ctrl7[code];
                if c == 0 {
                    hist_ix[bi & 255] = (0, false, [0i16; 16]);
                    continue;
                }
                let b = bc7_mode_bits[usize::from(c & 7)];
                let (_, ir) = refs(s, true);
                let mut pix = [0i16; 16];
                for (ki, o) in [22usize, 24, 26, 28].into_iter().enumerate() {
                    for bb in 0..2 {
                        let pair = nibbles(s[o + bb], ki < 3);
                        for h in 0..2 {
                            pix[4 * ki + 2 * bb + h] = pair[h];
                        }
                    }
                }
                let (have_ix, from_dict, cur_ix) = if ir == 0 {
                    let mut ix = [0i16; 16];
                    for p in 0..16 { ix[p] = bc7_add_index(pix[p], b, 0, 0); }
                    (true, false, ix)
                } else if ir <= bi {
                    let (rb, fd, rix) = hist_ix[(bi - ir) & 255];
                    if rb != 0 {
                        let mut ix = [0i16; 16];
                        for p in 0..16 { ix[p] = bc7_add_index(pix[p], b, rix[p], rb); }
                        (true, fd, ix)
                    } else {
                        (false, false, [0i16; 16])
                    }
                } else {
                    let rix = d7[ir - bi - 1].2;
                    let mut ix = [0i16; 16];
                    for p in 0..16 { ix[p] = bc7_add_index(pix[p], b, rix[p], 4); }
                    (true, true, ix)
                };
                hist_ix[bi & 255] = if have_ix { (b, from_dict, cur_ix) } else { (0, false, [0i16; 16]) };
                if have_ix && from_dict && need_refine[code] {
                    let st = &mut bc7_stats[code];
                    if st.ir0_count + st.dict_count < 8192 {
                        st.dict_count += 1;
                        let mut u2 = [0u16; 16];
                        let mut u3 = [0u16; 16];
                        for p in 0..16 {
                            let v2 = (cur_ix[p] as u16) & 3;
                            let v3 = (cur_ix[p] as u16) & 7;
                            u2[p] = v2;
                            u3[p] = v3;
                            if v2 >= 2 { st.dict_anchor_msb_b2[p] += 1; }
                            if v3 >= 4 { st.dict_anchor_msb_b3[p] += 1; }
                        }
                        for &(i, j) in &edges4 {
                            let d2 = i64::from(u2[i]) - i64::from(u2[j]);
                            let d3 = i64::from(u3[i]) - i64::from(u3[j]);
                            st.pair_diff2_b2[i][j] += (d2 * d2) as u64;
                            st.pair_diff2_b3[i][j] += (d3 * d3) as u64;
                        }
                    }
                }
            }
        };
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
                    if let Some((recs, stride)) = dec {
                        feed_refine(&recs, stride);
                    }
                }
                bc7_batch.clear();
            }
        }
        if !bc7_batch.is_empty() {
            for dec in decode_batch_parallel(&bc7_batch, workers) {
                if let Some((recs, stride)) = dec {
                    feed_refine(&recs, stride);
                }
            }
            bc7_batch.clear();
        }
        let (refined_ctrl7, refined_mapped) = solve_ctrl7(bc7_stats.as_slice().try_into().unwrap());
        ctrl7 = refined_ctrl7;
        bc7_codes_mapped = refined_mapped;
    }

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
    for (eps, ix) in &d6 {
        out.push(11u8); // endpoint mode (unused in decode)
        for ep in eps {
            for &v in ep {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.push(11u8); // index mode 11 (4-bit indices)
        for &v in ix {
            out.extend_from_slice(&v.to_le_bytes());
        }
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

        let mut acc = DictGraphAcc::<6>::new(ep_bits, [0; 6], &[(0, 3), (1, 4), (2, 5)]);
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
        let mut acc = DictGraphAcc::<6>::new(ep_bits, [0; 6], &[(0, 3), (1, 4), (2, 5)]);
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

    /// Verifies that `solve_quad_rank` breaks the exact `q <-> q ^ 0xff` reflection symmetry
    /// using `c0 == c1` constant-endpoint votes (`f_eq`) even when `f_res` is completely empty
    /// (as in BC1, where `ir == 0` on every block).
    #[test]
    fn quad_rank_breaks_reflection_via_constant_endpoints_when_f_res_is_empty() {
        // Synthetic rank table mapping symbols 0..256 to a known permutation.
        let true_rank: [u8; 256] = std::array::from_fn(|s| (s as u8).wrapping_mul(37).wrapping_add(11));
        let mut inv = [0usize; 256];
        for (s, &v) in true_rank.iter().enumerate() {
            inv[usize::from(v)] = s;
        }
        let mut h = Box::new([[0u64; 256]; 256]);
        let mut v = Box::new([[0u64; 256]; 256]);
        let mut d1_co = Box::new([[0u64; 256]; 256]);
        let mut d2_co = Box::new([[0u64; 256]; 256]);
        let mut f0 = [0u64; 256];
        let mut feq = [0u64; 256];
        let fr = [0u64; 256];
        let rr = Box::new([[0u64; 256]; 256]);
        // Populate symmetric spatial co-occurrence from smooth 2x2 quads (0x00, 0x55, 0xaa, 0xff
        // and smooth 1-step edges), completely invariant under `q ^ 0xff`.
        for q1 in 0..256usize {
            let p1 = [q1 & 3, (q1 >> 2) & 3, (q1 >> 4) & 3, (q1 >> 6) & 3];
            let d1 = p1[0].abs_diff(p1[1]) + p1[2].abs_diff(p1[3]) + p1[0].abs_diff(p1[2]) + p1[1].abs_diff(p1[3]);
            if d1 > 2 {
                continue;
            }
            let s1 = inv[q1];
            f0[s1] += 100 >> d1;
            for q2 in 0..256usize {
                let p2 = [q2 & 3, (q2 >> 2) & 3, (q2 >> 4) & 3, (q2 >> 6) & 3];
                let d2 = p2[0].abs_diff(p2[1]) + p2[2].abs_diff(p2[3]) + p2[0].abs_diff(p2[2]) + p2[1].abs_diff(p2[3]);
                if d2 > 2 {
                    continue;
                }
                let s2 = inv[q2];
                let dh = p1[1].abs_diff(p2[0]) + p1[3].abs_diff(p2[2]);
                let dv = p1[2].abs_diff(p2[0]) + p1[3].abs_diff(p2[1]);
                let dc1 = p1[3].abs_diff(p2[0]);
                let dc2 = p1[2].abs_diff(p2[1]);
                if dh <= 1 { h[s1][s2] += 40 >> dh; }
                if dv <= 1 { v[s1][s2] += 40 >> dv; }
                if dc1 <= 1 { d1_co[s1][s2] += 40 >> dc1; }
                if dc2 <= 1 { d2_co[s1][s2] += 40 >> dc2; }
            }
        }
        // Only `feq` breaks `0x00 <-> 0xff` reflection.
        feq[inv[0x00]] = 5000;
        let solved = solve_quad_rank(&h, &v, &d1_co, &d2_co, &f0, &feq, &fr, &rr);
        assert_eq!(solved[inv[0x00]], 0x00, "constant-block quad must map to 0x00, not reflected 0xff");
        assert_eq!(solved[inv[0xff]], 0xff, "0xff must not invert onto 0x00");
        assert_eq!(solved[inv[0x55]], 0x55, "1/3 ramp must keep orientation");
        assert_eq!(solved[inv[0xaa]], 0xaa, "2/3 ramp must keep orientation");
    }

    /// Verifies that `solve_ctrl7` uses `er == 0`-rooted Mode 4 endpoint spreads (`oth_spread` vs
    /// `rot_spread`) to assign `sel = 0` vs `sel = 1` cleanly even when `m4_sec_zero` is noisy.
    #[test]
    fn ctrl7_mode4_sel_uses_endpoint_spread_over_noisy_zero_counts() {
        let mut stats: Vec<Bc7CodeStats> = vec![Bc7CodeStats::default(); 512];
        // Pair of Mode 4 rot=1 codes (R channel widest: ep_max[0] == 63).
        // Code 10 has rot_spread >> oth_spread (must be sel = 0) despite higher noisy m4_sec_zero.
        stats[10].count = 100_000;
        stats[10].r0a_nz = 50_000;
        stats[10].r1_nz = 80_000;
        stats[10].pri_max_abs = 4;
        stats[10].ep_max = [63, 31, 31, 31];
        stats[10].m4_pri_zero = 1;
        stats[10].m4_sec_zero = 50;
        stats[10].m4_rot_spread = 115 * 1000;
        stats[10].m4_oth_spread = 70 * 1000;
        stats[10].m4_spread_cnt = 1000;

        // Code 20 has oth_spread >> rot_spread (must be sel = 1).
        stats[20].count = 200_000;
        stats[20].r0a_nz = 100_000;
        stats[20].r1_nz = 160_000;
        stats[20].pri_max_abs = 4;
        stats[20].ep_max = [63, 31, 31, 31];
        stats[20].m4_pri_zero = 5;
        stats[20].m4_sec_zero = 20;
        stats[20].m4_rot_spread = 65 * 1000;
        stats[20].m4_oth_spread = 105 * 1000;
        stats[20].m4_spread_cnt = 1000;

        let arr: &[Bc7CodeStats; 512] = stats.as_slice().try_into().unwrap();
        let (ctrl7, mapped) = solve_ctrl7(arr);
        assert_eq!(mapped, 2);
        assert_eq!(ctrl7[10], (1 << 6) | (1 << 3) | 4, "rot_spread > oth_spread must get sel = 0");
        assert_eq!(ctrl7[20], (1 << 6) | (1 << 5) | (1 << 3) | 4, "oth_spread > rot_spread must get sel = 1");
    }

    /// Verifies that `Bc7DictAcc` recovers rotated Mode 4 endpoints (`rot != 0`) and solves
    /// primary 4-bit dictionary indices across Mode 4 blocks using anchor MSB=0 + 4x4 smoothness.
    #[test]
    fn bc7_dict_recovers_rotated_mode4_endpoints_and_intra_block_indices() {
        let mut ctrl7 = [0u16; 512];
        // Code 1: Mode 4, rot = 1 (prec = [6, 5, 5, 5]), sel = 1.
        ctrl7[1] = (1 << 6) | (1 << 5) | (1 << 3) | 4;
        let true_r0: [u8; 8] = [128, 124, 144, 136, 96, 88, 240, 240];
        let true_ix: [u8; 16] = [2, 4, 6, 8, 2, 4, 6, 8, 4, 6, 8, 10, 4, 6, 8, 10]; // even (3-bit top)

        let enc_zz = |d: u16, bits: u32| -> u8 {
            let m = 1u32 << bits;
            let v = (u32::from(d) >> (16 - bits)) & (m - 1);
            let s = if v >= m / 2 { v as i32 - m as i32 } else { v as i32 };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let enc_nib4 = |v: i16| -> u8 {
            let s = if v >= 8 { v - 16 } else if v < -8 { v + 16 } else { v };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let pack_pair = |a: i16, b: i16, odd_first: bool| -> u8 {
            let (even, odd) = if odd_first { (enc_nib4(b), enc_nib4(a)) } else { (enc_nib4(a), enc_nib4(b)) };
            interleave(even, odd)
        };
        let enc_ref_pair = |er: u8, ir: u8| -> [u8; 4] {
            let d_mod = er.wrapping_sub(ir);
            let s = if d_mod >= 128 { d_mod as i32 - 256 } else { d_mod as i32 };
            let dz = if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 };
            let un_even = |x: u8| (x & 1) | ((x >> 1) & 2) | ((x >> 2) & 4) | ((x >> 3) & 8);
            [un_even(dz), un_even(dz >> 1), un_even(ir), un_even(ir >> 1)]
        };

        let mut acc = Bc7DictAcc::new();
        let prec = [6u32, 5, 5, 5];
        for chunk in 0..8u8 {
            let n = 32usize;
            let mut recs = vec![0u8; n * 32];
            let mut ep_h = vec![[0u16; 8]; n];
            let mut ix_h = vec![[0u8; 16]; n];
            for i in 0..n {
                // Even blocks: rooted in dict slot 0; odd blocks: exact er=0 / ir=0 anchors.
                let (er, ir): (usize, usize) = if i == 0 { (1, 1) } else if i % 2 == 0 { (2, 2) } else { (0, 0) };
                let off = (chunk * 8 + ((i / 2) as u8) * 4) & 31;
                let target_ep: [u16; 8] = [
                    u16::from(true_r0[0].wrapping_add(off) & 0xfc) << 8,
                    u16::from(true_r0[1].wrapping_add(off) & 0xfc) << 8,
                    u16::from(true_r0[2].wrapping_add(off) & 0xf8) << 8,
                    u16::from(true_r0[3].wrapping_add(off) & 0xf8) << 8,
                    u16::from(true_r0[4].wrapping_add(off) & 0xf8) << 8,
                    u16::from(true_r0[5].wrapping_add(off) & 0xf8) << 8,
                    u16::from(true_r0[6] & 0xf8) << 8,
                    u16::from(true_r0[7] & 0xf8) << 8,
                ];
                // Smooth 3-bit block with anchor pixel 0 in {0, 2, 4, 6} (MSB=0).
                let base_pix = (((chunk as usize + i / 2) & 3) * 2) as u8;
                let target_ix: [u8; 16] = std::array::from_fn(|p| {
                    if p == 0 { base_pix } else { (base_pix + ((p & 3) as u8) * 2).min(14) }
                });
                let base_ep = if er == 0 {
                    [0u16; 8]
                } else if er <= i {
                    ep_h[i - er]
                } else {
                    std::array::from_fn(|k| u16::from(true_r0[k]) << 8)
                };
                let base_ix = if ir == 0 {
                    [0u8; 16]
                } else if ir <= i {
                    ix_h[i - ir]
                } else {
                    true_ix
                };
                ep_h[i] = target_ep;
                ix_h[i] = target_ix;
                let s = &mut recs[i * 32..(i + 1) * 32];
                let rp = enc_ref_pair(er as u8, ir as u8);
                s[0..4].copy_from_slice(&rp);
                s[30] = 1;
                s[31] = 0;
                for col in 0..8 {
                    let p = prec[col / 2];
                    let mask = 0xffffu16 << (16 - p);
                    let diff = target_ep[col].wrapping_sub(base_ep[col] & mask);
                    s[4 + col] = enc_zz(diff, p);
                }
                for (ki, o) in [22usize, 24, 26, 28].into_iter().enumerate() {
                    for bb in 0..2 {
                        let p0 = 4 * ki + 2 * bb;
                        let d0 = ((target_ix[p0].wrapping_sub(base_ix[p0]) & 0x0e) >> 1) as i16;
                        let d1 = ((target_ix[p0 + 1].wrapping_sub(base_ix[p0 + 1]) & 0x0e) >> 1) as i16;
                        let d0 = if d0 >= 4 { d0 - 8 } else { d0 };
                        let d1 = if d1 >= 4 { d1 - 8 } else { d1 };
                        s[o + bb] = pack_pair(d0, d1, ki < 3);
                    }
                }
            }
            acc.feed(&recs, &ctrl7);
        }
        let (solved, fitted) = acc.solve();
        assert_eq!(fitted, 1);
        let (_, rows, ix) = solved[0];
        for col in 0..8 {
            let got = (rows[0][col] >> 8) as u8;
            assert!(
                got.abs_diff(true_r0[col]) <= 8,
                "rotated mode 4 col {col}: got {got}, expected ~{}",
                true_r0[col]
            );
        }
        // Top 3 bits of every primary index pixel must match `true_ix` cleanly!
        for p in 0..16 {
            let got_u = (ix[p] as u8) & 0x0e;
            assert_eq!(got_u, true_ix[p] & 0x0e, "pixel {p} top 3 bits must match true_ix");
        }
    }

    /// Verifies that `DictGraphAcc` keeps a strongly anchored near-zero slot (`x = 0`) pinned on
    /// its exact anchor peak even when ~3% of intra-chain steps intentionally wrap across `0 <-> 255`.
    #[test]
    fn dict_graph_strong_anchor_resists_intentional_modular_wrap() {
        let mut acc = DictGraphAcc::<1>::new([8], [0], &[]);
        acc.uses[0] = 5000;
        // Strong direct anchor peak right at 0 (400 votes at 0, small spread around 0..4).
        acc.anchor[0][0][0] = 400;
        acc.anchor[0][0][2] = 60;
        acc.anchor[0][0][4] = 30;
        // 3,000 smooth steps, of which 90 (~3%) intentionally step across 0 <-> 252..255.
        for _ in 0..2910 {
            acc.note_smooth_step(0, 0, 10, 14);
        }
        for _ in 0..90 {
            acc.note_smooth_step(0, 0, 252, 4);
        }
        let (solved, fitted) = acc.solve();
        assert_eq!(fitted, 1);
        assert_eq!(solved[0][0], 0, "strongly anchored x=0 slot must not be pushed away by <=3% modular wraps");
    }

    /// Verifies that `Bc6DictAcc` recovers exact 4-bit primary indices using BC6H's offset anchor
    /// invariant (`sum < 8` is a violation because `bcpack::bc6` adds `1 << (bits - 1)`).
    #[test]
    fn bc6_dict_recovers_primary_indices_with_offset_anchor_invariant() {
        let true_ix: [i16; 16] = [-6, -5, -4, -3, -6, -5, -4, -3, -5, -4, -3, -2, -5, -4, -3, -2];
        let enc_nib4 = |v: i16| -> u8 {
            let s = if v >= 8 { v - 16 } else if v < -8 { v + 16 } else { v };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let pack_pair = |a: i16, b: i16, odd_first: bool| -> u8 {
            let (even, odd) = if odd_first { (enc_nib4(b), enc_nib4(a)) } else { (enc_nib4(a), enc_nib4(b)) };
            interleave(even, odd)
        };
        let enc_ref_pair = |er: u8, ir: u8| -> [u8; 4] {
            let d_mod = er.wrapping_sub(ir);
            let s = if d_mod >= 128 { d_mod as i32 - 256 } else { d_mod as i32 };
            let dz = if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 };
            let un_even = |x: u8| (x & 1) | ((x >> 1) & 2) | ((x >> 2) & 4) | ((x >> 3) & 8);
            [un_even(dz), un_even(dz >> 1), un_even(ir), un_even(ir >> 1)]
        };

        let mut acc = Bc6DictAcc::new();
        for chunk in 0..8u8 {
            let n = 32usize;
            let mut recs = vec![0u8; n * 32];
            let mut ix_h = vec![[0i16; 16]; n];
            for i in 0..n {
                let ir: usize = if i == 0 { 1 } else if i % 2 == 0 { 2 } else { 0 };
                // Valid 4-bit BC6H signed indices with anchor pixel 0 in -8..=-1 (so v+8 in 0..8).
                let anchor0 = -8i16 + i16::from((chunk + (i as u8 / 2)) & 7);
                let target_ix: [i16; 16] = std::array::from_fn(|p| {
                    if p == 0 { anchor0 } else { (anchor0 + (p & 3) as i16).min(7) }
                });
                let base_ix = if ir == 0 { [0i16; 16] } else if ir <= i { ix_h[i - ir] } else { true_ix };
                ix_h[i] = target_ix;
                let s = &mut recs[i * 32..(i + 1) * 32];
                let rp = enc_ref_pair(0, ir as u8);
                s[0..4].copy_from_slice(&rp);
                s[30] = 10; // mode = 10 + 1 = 11 (1-subset 4-bit)
                s[31] = 0;
                for k in 0..8 {
                    let p0 = 2 * k;
                    let d0 = ((target_ix[p0] - base_ix[p0]) & 15) as i16;
                    let d1 = ((target_ix[p0 + 1] - base_ix[p0 + 1]) & 15) as i16;
                    let d0 = if d0 >= 8 { d0 - 16 } else { d0 };
                    let d1 = if d1 >= 8 { d1 - 16 } else { d1 };
                    s[22 + k] = pack_pair(d0, d1, k < 6);
                }
            }
            acc.feed(&recs);
        }
        let (solved, _) = acc.solve();
        assert_eq!(solved[0].1, true_ix, "BC6H index dict must recover exact 4-bit signed indices");
    }

    /// Verifies that `solve_pair_rank` breaks `x <-> 7 - x` reflection using 6-step (`a0 < a1`)
    /// brightness order (`POS6`) even when constant `a0 == a1` blocks (`f_eq`) vote for `7` instead of `0`.
    #[test]
    fn pair_rank_prefers_6step_orientation_over_noisy_constant_votes() {
        const POS6: [u8; 8] = [1, 2, 3, 4, 5, 0, 7, 6];
        let perm: [u8; 64] = std::array::from_fn(|s| ((s * 13 + 7) & 63) as u8);
        let mut inv = [0usize; 64];
        for (s, &v) in perm.iter().enumerate() {
            inv[usize::from(v)] = s;
        }
        let mut h = [[0u64; 64]; 64];
        let mut v = [[0u64; 64]; 64];
        let mut f0 = [0u64; 64];
        let mut h6 = [[0u64; 64]; 64];
        let mut v6 = [[0u64; 64]; 64];
        let mut f6 = [0u64; 64];
        let mut feq = [0u64; 64];
        for u in 0..64usize {
            let (u0, u1) = ((u & 7) as u8, (u >> 3) as u8);
            let s1 = inv[u];
            if u0.abs_diff(u1) <= 1 {
                f0[s1] += if u0 == u1 { 400 } else { 100 };
                for w in 0..64usize {
                    let (w0, w1) = ((w & 7) as u8, (w >> 3) as u8);
                    if w0.abs_diff(w1) > 1 { continue; }
                    let s2 = inv[w];
                    let dh = u1.abs_diff(w0);
                    let dv = u0.abs_diff(w0) + u1.abs_diff(w1);
                    if dh <= 1 { h[s1][s2] += 40 >> dh; }
                    if dv <= 1 { v[s1][s2] += 40 >> dv; }
                }
            }
            let (p0, p1) = (POS6[usize::from(u0)], POS6[usize::from(u1)]);
            if p0.abs_diff(p1) <= 1 {
                f6[s1] += if p0 == p1 { 100 } else { 30 };
                for w in 0..64usize {
                    let (q0, q1) = (POS6[w & 7], POS6[w >> 3]);
                    if q0.abs_diff(q1) > 1 { continue; }
                    let s2 = inv[w];
                    let dh6 = p1.abs_diff(q0);
                    let dv6 = p0.abs_diff(q0) + p1.abs_diff(q1);
                    if dh6 <= 1 { h6[s1][s2] += 20 >> dh6; }
                    if dv6 <= 1 { v6[s1][s2] += 20 >> dv6; }
                }
            }
        }
        // Misleading `f_eq` voting for `(7, 7)` (as happens on BC5 constant blocks).
        feq[inv[63]] = 10_000;
        let solved = solve_pair_rank(&h, &v, &f0, &feq, &h6, &v6, &f6);
        assert_eq!(solved[inv[0]], 0x00, "6-step POS6 must lock (0,0) orientation over misleading f_eq");
        assert_eq!(solved[inv[63]], 0x77, "6-step POS6 must lock (7,7) orientation over misleading f_eq");
    }

    /// Verifies that `Bc7DictAcc` ignores high-spread (`|v0 - v1| > 24`) `er == 0` blocks (which
    /// suffer arbitrary BC7 `ep0 <-> ep1` endpoint swaps) and separates all-zero UV-gutter blocks
    /// so warm mid-tone skin/albedo slots stay pinned on their true endpoints.
    #[test]
    fn bc7_dict_rejects_high_spread_and_zero_uv_gutter_anchors() {
        let mut ctrl7 = [0u16; 512];
        // Code 1: Mode 6 (1 subset, prec = [8, 7, 7, 7]).
        ctrl7[1] = (1 << 6) | 6;
        let true_r0: [u8; 8] = [128, 126, 126, 124, 88, 86, 254, 254];
        let prec = [8u32, 7, 7, 7];
        let enc_zz = |d: u16, bits: u32| -> u8 {
            let m = 1u32 << bits;
            let v = (u32::from(d) >> (16 - bits)) & (m - 1);
            let s = if v >= m / 2 { v as i32 - m as i32 } else { v as i32 };
            if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 }
        };
        let enc_ref_pair = |er: u8, ir: u8| -> [u8; 4] {
            let d_mod = er.wrapping_sub(ir);
            let s = if d_mod >= 128 { d_mod as i32 - 256 } else { d_mod as i32 };
            let dz = if s >= 0 { (s as u8) << 1 } else { (((-s - 1) as u8) << 1) | 1 };
            let un_even = |x: u8| (x & 1) | ((x >> 1) & 2) | ((x >> 2) & 4) | ((x >> 3) & 8);
            [un_even(dz), un_even(dz >> 1), un_even(ir), un_even(ir >> 1)]
        };

        let mut acc = Bc7DictAcc::new();
        // 6 poisoning chunks: dict slot 0 next to high-spread swapped er==0 blocks AND all-zero UV gutters.
        for chunk in 0..6u8 {
            let n = 32usize;
            let mut recs = vec![0u8; n * 32];
            let mut ep_h = vec![[0u16; 8]; n];
            for i in 0..n {
                let is_dict = i % 2 == 0;
                let er = if is_dict { if i == 0 { 1 } else { 2 } } else { 0 };
                let target: [u8; 8] = if is_dict {
                    let step = ((i / 2) as u8) * 4;
                    [
                        true_r0[0].wrapping_add(step), true_r0[1].wrapping_add(step),
                        true_r0[2].wrapping_add(step), true_r0[3].wrapping_add(step),
                        true_r0[4].wrapping_add(step), true_r0[5].wrapping_add(step),
                        254, 254,
                    ]
                } else if chunk < 3 {
                    // High-spread swapped er==0 blocks (|v0 - v1| = 180 >> 24).
                    [38, 218, 16, 240, 10, 200, 254, 254]
                } else {
                    // All-zero UV-gutter padding blocks.
                    [0, 0, 0, 0, 0, 0, 0, 0]
                };
                let target_u16: [u16; 8] = std::array::from_fn(|c| {
                    let mask = 0xffffu16 << (16 - prec[c / 2]);
                    (u16::from(target[c]) << 8) & mask
                });
                let base = if er == 0 {
                    [0u16; 8]
                } else if er <= i {
                    ep_h[i - er]
                } else {
                    std::array::from_fn(|c| u16::from(true_r0[c]) << 8)
                };
                ep_h[i] = target_u16;
                let s = &mut recs[i * 32..(i + 1) * 32];
                s[0..4].copy_from_slice(&enc_ref_pair(er as u8, 0));
                s[30] = 1;
                for col in 0..8 {
                    let p = prec[col / 2];
                    let mask = 0xffffu16 << (16 - p);
                    s[4 + col] = enc_zz(target_u16[col].wrapping_sub(base[col] & mask), p);
                }
            }
            acc.feed(&recs, &ctrl7);
        }
        // 1 clean chunk with non-zero low-spread anchors matching true_r0.
        {
            let n = 16usize;
            let mut recs = vec![0u8; n * 32];
            let mut ep_h = vec![[0u16; 8]; n];
            for i in 0..n {
                let er = if i % 2 == 0 { if i == 0 { 1 } else { 2 } } else { 0 };
                let step = ((i / 2) as u8) * 2;
                let target: [u8; 8] = [
                    true_r0[0].wrapping_add(step), true_r0[1].wrapping_add(step),
                    true_r0[2].wrapping_add(step), true_r0[3].wrapping_add(step),
                    true_r0[4].wrapping_add(step), true_r0[5].wrapping_add(step),
                    254, 254,
                ];
                let target_u16: [u16; 8] = std::array::from_fn(|c| {
                    let mask = 0xffffu16 << (16 - prec[c / 2]);
                    (u16::from(target[c]) << 8) & mask
                });
                let base = if er == 0 {
                    [0u16; 8]
                } else if er <= i {
                    ep_h[i - er]
                } else {
                    std::array::from_fn(|c| u16::from(true_r0[c]) << 8)
                };
                ep_h[i] = target_u16;
                let s = &mut recs[i * 32..(i + 1) * 32];
                s[0..4].copy_from_slice(&enc_ref_pair(er as u8, 0));
                s[30] = 1;
                for col in 0..8 {
                    let p = prec[col / 2];
                    let mask = 0xffffu16 << (16 - p);
                    s[4 + col] = enc_zz(target_u16[col].wrapping_sub(base[col] & mask), p);
                }
            }
            acc.feed(&recs, &ctrl7);
        }
        let (solved, _) = acc.solve();
        let rows = solved[0].1;
        for col in 0..8 {
            let got = (rows[0][col] >> 8) as u8;
            assert!(
                got.abs_diff(true_r0[col]) <= 4,
                "col {col}: got {got}, expected ~{} (poisoned by high-spread/zero UV-gutter anchors)",
                true_r0[col]
            );
        }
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
