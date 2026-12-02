//! The console texture layout and its conversion to the PC's (row-major) layout.
//!
//! The console's layouts are AMD's GFX10 (RDNA 2) swizzles as AMD's address library describes
//! them (addrlib, MIT licence, Copyright (c) 2007-2024 Advanced Micro Devices, Inc.; files
//! gfx10SwizzlePattern.h, gfx10addrlib.cpp, addrlib2.cpp, addrtypes.h). A level is cut into
//! blocks of 2^n bytes laid out in row-major order; inside a block each address bit (above the
//! bytes of one element) is one bit of the element's x or y coordinate. With no XOR terms an
//! element's offset in its block is a column term plus a row term, so a level converts with two
//! small tables. That the console's swizzle mode numbers are addrlib's AddrSwizzleMode (5 =
//! 4KB_S, 10 = 64KB_D) is inferred; the game's own textures match 4KB_S at every level.
//! Only the library's constants are used here (the bit rows, the tail slots and limits); the
//! address computation is this crate's own. Rows not checked against the game's textures are
//! counted when a texture uses them (`checked`).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The source of one address bit: bit k of the element's x, y or z (z in a volume's blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bit {
    X(u8),
    Y(u8),
    Z(u8),
}

/// One swizzle pattern: elements of `bpe` bytes, a block of `bw` x `bh` x `bd` of them, the
/// element index inside the block a GF(2)-linear map of the coordinates: each element-index bit
/// the XOR of some coordinate bits (a plain mode: one each), the bits at or above the block's
/// size being the block's own coordinates (the XOR modes' pipe and bank bits, `swizzle`).
#[derive(Clone, Debug)]
pub struct Pattern {
    pub bpe: usize,
    /// Block width, height and depth in elements (depth 1 for a 2D pattern).
    pub bw: usize,
    pub bh: usize,
    pub bd: usize,
    /// Element index within the block of column x, row y and plane z of the block, XORed.
    xterm: Vec<u32>,
    yterm: Vec<u32>,
    zterm: Vec<u32>,
    /// Precomputed byte-scaled offsets within the block (`xterm * bpe`, `yterm * bpe`, and
    /// aligned run starts `xbyte[ri * r]`) for branchless block-slab detile/tile loops.
    xbyte: Vec<usize>,
    ybyte: Vec<usize>,
    xrun_byte: Vec<usize>,
    /// What bit k of the block's x, y and z coordinates XORs into the element index.
    hx: Vec<u32>,
    hy: Vec<u32>,
    hz: Vec<u32>,
    /// Precomputed periodic byte-scaled XOR LUTs (`len = 1 << h*.len()`, indexed by `b & (len - 1)`)
    /// when `h*.len() <= 12`, eliminating per-block bit-scan loops.
    hx_byte: Vec<usize>,
    hy_byte: Vec<usize>,
    hz_byte: Vec<usize>,
    /// The map read backwards: the (x, y, z) inside the block that element-index bit i alone
    /// stands for (a block at block coordinates 0).
    inv: Vec<(u32, u32, u32)>,
    /// The coordinates a mip tail's levels are placed by, element bit by element bit: the S
    /// pattern's of the block's size (every XOR mode's tail lies where 64KB_S puts it,
    /// the mode's own equation applied after: 64KB_S_X's slot 0x8000 is (128, 0), offset
    /// 0x8400; 64KB_Z_X's slot 0x2000 is (64, 0), offset 0x1400); its own for a plain mode.
    plain: Vec<(u32, u32, u32)>,
    /// The largest level a 2D mip tail takes, in elements: half the block's width and its
    /// height (S, D, R); 64KB_Z_X is smaller (64 x 128 at 1, 2 and 4 bytes an element,
    /// 64 x 64 at 8).
    pub tail_w: usize,
    pub tail_h: usize,
    /// Elements of a row whose bytes follow one another from an x that is a multiple of it:
    /// 2^k for the pattern's lowest k element bits X0..X(k-1) alone (16 bytes for 4KB_S at one
    /// byte an element; a whole 256-byte line for linear).
    run: usize,
}

impl Pattern {
    /// None when the bits are not each x, y and z bit 0.. exactly once.
    pub fn new(bpe: usize, bits: &[Bit]) -> Option<Pattern> {
        let count = |axis: fn(u8) -> Bit| bits.iter().filter(|&&b| (0..32).any(|k| b == axis(k))).count();
        let (nx, ny, nz) = (count(Bit::X), count(Bit::Y), count(Bit::Z));
        let has = |want: Bit| bits.iter().filter(|&&b| b == want).count() == 1;
        let whole = |n: usize, axis: fn(u8) -> Bit| (0..n as u8).all(|k| has(axis(k)));
        if bits.len() > 24 || !whole(nx, Bit::X) || !whole(ny, Bit::Y) || !whole(nz, Bit::Z) {
            return None;
        }
        let rows: Vec<Vec<Bit>> = bits.iter().map(|&b| vec![b]).collect();
        Pattern::of_rows(bpe, &rows, 1 << nx, 1 << ny, 1 << nz)
    }

    /// A pattern from rows: element-index bit i the XOR of `rows[i]`, a block of `bw` x `bh` x
    /// `bd` elements. None when the map from the block's own coordinate bits is not one to one.
    pub fn of_rows(bpe: usize, rows: &[Vec<Bit>], bw: usize, bh: usize, bd: usize) -> Option<Pattern> {
        if rows.len() > 24 || !bpe.is_power_of_two() || !bw.is_power_of_two() || !bh.is_power_of_two() || !bd.is_power_of_two() || bw * bh * bd != 1 << rows.len() {
            return None;
        }
        let (lx, ly, lz) = (bw.trailing_zeros() as u8, bh.trailing_zeros() as u8, bd.trailing_zeros() as u8);
        // The mask each coordinate bit XORs into the element index.
        let mask = |want: Bit| -> u32 { rows.iter().enumerate().filter(|(_, r)| r.contains(&want)).fold(0, |m, (i, _)| m | 1 << i) };
        let low = |n: u8, axis: fn(u8) -> Bit| -> Vec<u32> { (0..n).map(|k| mask(axis(k))).collect() };
        let high = |from: u8, axis: fn(u8) -> Bit| -> Vec<u32> {
            let top = rows.iter().flatten().filter_map(|&b| match (b, axis(0)) {
                (Bit::X(k), Bit::X(_)) | (Bit::Y(k), Bit::Y(_)) | (Bit::Z(k), Bit::Z(_)) => Some(k + 1),
                _ => None,
            }).max().unwrap_or(0);
            (from..top.max(from)).map(|k| mask(axis(k))).collect()
        };
        let (mx, my, mz) = (low(lx, Bit::X), low(ly, Bit::Y), low(lz, Bit::Z));
        // Invert the block's own map (Gauss-Jordan over GF(2)): columns are its coordinate bits.
        let cols: Vec<(u32, (u32, u32, u32))> = mx.iter().enumerate().map(|(k, &m)| (m, (1 << k, 0, 0)))
            .chain(my.iter().enumerate().map(|(k, &m)| (m, (0, 1 << k, 0))))
            .chain(mz.iter().enumerate().map(|(k, &m)| (m, (0, 0, 1 << k))))
            .collect();
        let n = rows.len();
        let mut basis: Vec<Option<(u32, (u32, u32, u32))>> = vec![None; n];
        for (m, c) in cols {
            let (mut m, mut c) = (m, c);
            for i in (0..n).rev() {
                if m >> i & 1 == 0 {
                    continue;
                }
                match basis[i] {
                    Some((bm, bc)) => {
                        m ^= bm;
                        c = (c.0 ^ bc.0, c.1 ^ bc.1, c.2 ^ bc.2);
                    }
                    None => {
                        basis[i] = Some((m, c));
                        break;
                    }
                }
            }
        }
        if basis.iter().any(|b| b.is_none()) {
            return None;
        }
        // Reduce to single bits, lowest first: inv[i] is what element bit i alone stands for.
        let mut inv: Vec<(u32, u32, u32)> = Vec::with_capacity(n);
        for i in 0..n {
            let (m, mut c) = basis[i].unwrap();
            for (j, d) in inv.iter().enumerate() {
                if m >> j & 1 != 0 {
                    c = (c.0 ^ d.0, c.1 ^ d.1, c.2 ^ d.2);
                }
            }
            inv.push(c);
        }
        let spread = |masks: &[u32], v: u32| masks.iter().enumerate().filter(|(k, _)| v >> k & 1 != 0).fold(0, |a, (_, &m)| a ^ m);
        let plain = inv.clone();
        let (hx, hy, hz) = (high(lx, Bit::X), high(ly, Bit::Y), high(lz, Bit::Z));
        let k = (0..n).take_while(|&i| mx.get(i) == Some(&(1 << i))).count();
        let clean = (0..k).all(|i| {
            let bit = 1u32 << i;
            mx.iter().enumerate().all(|(j, &m)| j == i || m & bit == 0) && my.iter().chain(&mz).chain(&hx).chain(&hy).chain(&hz).all(|&m| m & bit == 0)
        });
        let run = if clean { 1 << k } else { 1 };
        let xterm: Vec<u32> = (0..bw as u32).map(|v| spread(&mx, v)).collect();
        let yterm: Vec<u32> = (0..bh as u32).map(|v| spread(&my, v)).collect();
        let zterm: Vec<u32> = (0..bd as u32).map(|v| spread(&mz, v)).collect();
        let xbyte: Vec<usize> = xterm.iter().map(|&e| e as usize * bpe).collect();
        let ybyte: Vec<usize> = yterm.iter().map(|&e| e as usize * bpe).collect();
        let r_clamped = run.min(bw);
        let xrun_byte: Vec<usize> = (0..bw / r_clamped).map(|ri| xbyte[ri * r_clamped]).collect();
        let high_lut = |masks: &[u32]| -> Vec<usize> {
            if masks.len() <= 12 {
                (0..(1usize << masks.len()))
                    .map(|v| Pattern::high(masks, v) as usize * bpe)
                    .collect()
            } else {
                Vec::new()
            }
        };
        let hx_byte = high_lut(&hx);
        let hy_byte = high_lut(&hy);
        let hz_byte = high_lut(&hz);
        Some(Pattern {
            bpe,
            bw,
            bh,
            bd,
            xterm,
            yterm,
            zterm,
            xbyte,
            ybyte,
            xrun_byte,
            hx,
            hy,
            hz,
            hx_byte,
            hy_byte,
            hz_byte,
            inv,
            plain,
            tail_w: bw / 2,
            tail_h: bh,
            run,
        })
    }

    /// What block coordinate `v` on an axis XORs into the element index (`masks`: that axis's).
    #[inline]
    pub(crate) fn high(masks: &[u32], v: usize) -> u32 {
        let mut a = 0;
        for (k, &m) in masks.iter().enumerate() {
            if v >> k & 1 != 0 {
                a ^= m;
            }
        }
        a
    }

    /// The element (x, y) of the block that byte `offset` of the block falls in: the pattern
    /// read backwards (2D patterns; a block at block coordinates 0).
    pub fn at(&self, offset: usize) -> (usize, usize) {
        let (x, y, _) = self.at3(offset);
        (x, y)
    }

    /// The element (x, y, z) of the block that byte `offset` of the block falls in.
    pub fn at3(&self, offset: usize) -> (usize, usize, usize) {
        Pattern::back(&self.inv, offset / self.bpe)
    }

    /// Where byte `offset` of a mip tail's block lies in the plain coordinates its levels are
    /// placed by (`plain`; `at3` for a plain mode).
    pub fn tail_at3(&self, offset: usize) -> (usize, usize, usize) {
        Pattern::back(&self.plain, offset / self.bpe)
    }

    pub(crate) fn back(m: &[(u32, u32, u32)], e: usize) -> (usize, usize, usize) {
        let (x, y, z) = m.iter().enumerate().filter(|(i, _)| e >> i & 1 != 0).fold((0, 0, 0), |a, (_, b)| (a.0 ^ b.0, a.1 ^ b.1, a.2 ^ b.2));
        (x as usize, y as usize, z as usize)
    }

    /// Byte-scaled XOR contribution of block coordinate `bx` along X.
    #[inline(always)]
    fn hx_bytes(&self, bx: usize) -> usize {
        let n = self.hx_byte.len();
        if n > 0 {
            self.hx_byte[bx & (n - 1)]
        } else {
            Pattern::high(&self.hx, bx) as usize * self.bpe
        }
    }

    /// Byte-scaled XOR contribution of block coordinate `by` along Y.
    #[inline(always)]
    fn hy_bytes(&self, by: usize) -> usize {
        let n = self.hy_byte.len();
        if n > 0 {
            self.hy_byte[by & (n - 1)]
        } else {
            Pattern::high(&self.hy, by) as usize * self.bpe
        }
    }

    /// Byte-scaled XOR contribution of block/slice coordinate `bz` along Z.
    #[inline(always)]
    fn hz_bytes(&self, bz: usize) -> usize {
        let n = self.hz_byte.len();
        if n > 0 {
            self.hz_byte[bz & (n - 1)]
        } else {
            Pattern::high(&self.hz, bz) as usize * self.bpe
        }
    }

    /// What block plane `bz` of a volume XORs into its offsets (the XOR modes' z bits above the
    /// block), in bytes.
    #[inline]
    pub fn plane_xor(&self, bz: usize) -> usize {
        self.hz_bytes(bz)
    }

    /// Bits of the 256-byte line's elements that are x bits (the plain modes' row-pitch rule).
    fn x_bits_in_256(&self) -> usize {
        let lines = 8 - self.bpe.trailing_zeros() as usize;
        (0..self.bw.trailing_zeros() as usize).filter(|&k| self.xterm[1 << k] < 1 << lines).count()
    }

    pub fn block_bytes(&self) -> usize {
        self.bw * self.bh * self.bd * self.bpe
    }

    /// Bytes of a level of w x h elements in this layout: whole blocks.
    pub fn level_bytes(&self, w: usize, h: usize) -> usize {
        w.div_ceil(self.bw) * h.div_ceil(self.bh) * self.block_bytes()
    }

    /// Bytes of a volume level of w x h x d elements: whole blocks.
    pub fn volume_bytes(&self, w: usize, h: usize, d: usize) -> usize {
        self.level_bytes(w, h) * d.div_ceil(self.bd)
    }

    /// Byte offset of element (x, y) in a level `w` elements wide.
    #[inline]
    pub fn offset(&self, w: usize, x: usize, y: usize) -> usize {
        let (bx, by) = (x / self.bw, y / self.bh);
        let block = by * w.div_ceil(self.bw) + bx;
        let off = self.xbyte[x % self.bw] ^ self.ybyte[y % self.bh] ^ self.hx_bytes(bx) ^ self.hy_bytes(by);
        block * self.block_bytes() + off
    }

    /// Byte offset of element (x, y, z) in a volume level `w` x `h` elements: block planes of
    /// `bd` in z, each block plane's blocks in row-major order.
    #[inline]
    pub fn offset3(&self, w: usize, h: usize, x: usize, y: usize, z: usize) -> usize {
        let (bx, by, bz) = (x / self.bw, y / self.bh, z / self.bd);
        let plane = bz * w.div_ceil(self.bw) * h.div_ceil(self.bh);
        let block = plane + by * w.div_ceil(self.bw) + bx;
        let off = self.xbyte[x % self.bw]
            ^ self.ybyte[y % self.bh]
            ^ (self.zterm[z % self.bd] as usize * self.bpe)
            ^ self.hx_bytes(bx)
            ^ self.hy_bytes(by)
            ^ self.hz_bytes(bz);
        block * self.block_bytes() + off
    }
}

/// Const-generic inner block-row detile (`tiled_blk` -> `lin_base`) for fixed run width `N`.
///
/// # Safety
/// `tiled_blk` must be valid for reads up to `bb` bytes, every `xb ^ block_xor ^ yb + N <= bb`,
/// and `lin_base` must be valid for writes across `ybytes.len()` rows of stride `pitch`,
/// each writing `xruns.len() * N` bytes.
#[inline(always)]
unsafe fn detile_block_rows<const N: usize>(
    tiled_blk: *const u8,
    mut lin_row: *mut u8,
    pitch: usize,
    ybytes: &[usize],
    xruns: &[usize],
    block_xor: usize,
    bb: usize,
) {
    for &yb in ybytes {
        let row_xor = block_xor ^ yb;
        let mut lin = lin_row;
        for &xb in xruns {
            let off = xb ^ row_xor;
            debug_assert!(off + N <= bb);
            unsafe {
                let v = std::ptr::read_unaligned(tiled_blk.add(off) as *const [u8; N]);
                std::ptr::write_unaligned(lin as *mut [u8; N], v);
                lin = lin.add(N);
            }
        }
        lin_row = unsafe { lin_row.add(pitch) };
    }
}

/// Const-generic inner block-row tile (`lin_base` -> `tiled_blk`) for fixed run width `N`.
///
/// # Safety
/// `tiled_blk` must be valid for writes up to `bb` bytes, every `xb ^ block_xor ^ yb + N <= bb`,
/// and `lin_base` must be valid for reads across `ybytes.len()` rows of stride `pitch`,
/// each reading `xruns.len() * N` bytes.
#[inline(always)]
unsafe fn tile_block_rows<const N: usize>(
    tiled_blk: *mut u8,
    mut lin_row: *const u8,
    pitch: usize,
    ybytes: &[usize],
    xruns: &[usize],
    block_xor: usize,
    bb: usize,
) {
    for &yb in ybytes {
        let row_xor = block_xor ^ yb;
        let mut lin = lin_row;
        for &xb in xruns {
            let off = xb ^ row_xor;
            debug_assert!(off + N <= bb);
            unsafe {
                let v = std::ptr::read_unaligned(lin as *const [u8; N]);
                std::ptr::write_unaligned(tiled_blk.add(off) as *mut [u8; N], v);
                lin = lin.add(N);
            }
        }
        lin_row = unsafe { lin_row.add(pitch) };
    }
}

/// Block-slab 2D detiler (`by -> bx -> ly -> run`) using precomputed byte-scaled LUTs and
/// const-generic run transfers so each console block stays hot in L1d and avoids per-run
/// divisions, `Pattern::high` loops, and bounds checks.
fn detile2d(p: &Pattern, wp: usize, w: usize, h: usize, slice: usize, src: &[u8], dst: &mut [u8], pitch: usize) {
    let (bb, nbx, r) = (p.block_bytes(), wp.div_ceil(p.bw), p.run.min(p.bw));
    if p.bh == 1 && p.bd == 1 && r == p.bw {
        let row_bytes = w * p.bpe;
        let src_stride = nbx * bb;
        if row_bytes == pitch && pitch == src_stride {
            dst[..h * row_bytes].copy_from_slice(&src[..h * row_bytes]);
        } else {
            for y in 0..h {
                dst[y * pitch..][..row_bytes].copy_from_slice(&src[y * src_stride..][..row_bytes]);
            }
        }
        return;
    }
    let nby = h.div_ceil(p.bh);
    let nbx_w = w.div_ceil(p.bw);
    let need_src = ((nby - 1) * nbx + (nbx_w - 1)) * bb + bb;
    if src.len() < need_src {
        spans2d(p, wp, w, h, slice, |x, y, off, n| dst[y * pitch + x * p.bpe..][..n].copy_from_slice(&src[off..off + n]));
        return;
    }
    let sz_b = p.hz_bytes(slice);
    let run_bytes = r * p.bpe;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for by in 0..nby {
        let y0 = by * p.bh;
        let rows = (h - y0).min(p.bh);
        let ybytes = &p.ybyte[..rows];
        let hy_sz = p.hy_bytes(by) ^ sz_b;
        let block_row = by * nbx * bb;
        let lin_y0 = y0 * pitch;
        for bx in 0..nbx_w {
            let x0 = bx * p.bw;
            let bx_elems = (w - x0).min(p.bw);
            let full_runs = bx_elems / r;
            let tail_elems = bx_elems % r;
            let block_xor = hy_sz ^ p.hx_bytes(bx);
            let tiled_blk = unsafe { src_ptr.add(block_row + bx * bb) };
            let lin_base = unsafe { dst_ptr.add(lin_y0 + x0 * p.bpe) };
            if full_runs > 0 {
                let xruns = &p.xrun_byte[..full_runs];
                unsafe {
                    match run_bytes {
                        32 => detile_block_rows::<32>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        16 => detile_block_rows::<16>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        8 => detile_block_rows::<8>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        4 => detile_block_rows::<4>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        2 => detile_block_rows::<2>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        1 => detile_block_rows::<1>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        _ => {
                            let mut lin_row = lin_base;
                            for &yb in ybytes {
                                let row_xor = block_xor ^ yb;
                                let mut lin = lin_row;
                                for &xb in xruns {
                                    let off = xb ^ row_xor;
                                    debug_assert!(off + run_bytes <= bb);
                                    std::ptr::copy_nonoverlapping(tiled_blk.add(off), lin, run_bytes);
                                    lin = lin.add(run_bytes);
                                }
                                lin_row = lin_row.add(pitch);
                            }
                        }
                    }
                }
            }
            if tail_elems > 0 {
                let tail_bytes = tail_elems * p.bpe;
                let xb_tail = p.xbyte[full_runs * r];
                let lin_tail_off = full_runs * run_bytes;
                unsafe {
                    let mut lin_row = lin_base.add(lin_tail_off);
                    for &yb in ybytes {
                        let off = xb_tail ^ block_xor ^ yb;
                        debug_assert!(off + tail_bytes <= bb);
                        std::ptr::copy_nonoverlapping(tiled_blk.add(off), lin_row, tail_bytes);
                        lin_row = lin_row.add(pitch);
                    }
                }
            }
        }
    }
}

/// Block-slab 2D tiler (`by -> bx -> ly -> run`), inverse of [`detile2d`].
fn tile2d(p: &Pattern, wp: usize, w: usize, h: usize, slice: usize, src: &[u8], pitch: usize, dst: &mut [u8]) {
    let (bb, nbx, r) = (p.block_bytes(), wp.div_ceil(p.bw), p.run.min(p.bw));
    if p.bh == 1 && p.bd == 1 && r == p.bw {
        let row_bytes = w * p.bpe;
        let dst_stride = nbx * bb;
        if row_bytes == pitch && pitch == dst_stride {
            dst[..h * row_bytes].copy_from_slice(&src[..h * row_bytes]);
        } else {
            for y in 0..h {
                dst[y * dst_stride..][..row_bytes].copy_from_slice(&src[y * pitch..][..row_bytes]);
            }
        }
        return;
    }
    let nby = h.div_ceil(p.bh);
    let nbx_w = w.div_ceil(p.bw);
    let need_dst = ((nby - 1) * nbx + (nbx_w - 1)) * bb + bb;
    if dst.len() < need_dst {
        spans2d(p, wp, w, h, slice, |x, y, off, n| dst[off..off + n].copy_from_slice(&src[y * pitch + x * p.bpe..][..n]));
        return;
    }
    let sz_b = p.hz_bytes(slice);
    let run_bytes = r * p.bpe;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for by in 0..nby {
        let y0 = by * p.bh;
        let rows = (h - y0).min(p.bh);
        let ybytes = &p.ybyte[..rows];
        let hy_sz = p.hy_bytes(by) ^ sz_b;
        let block_row = by * nbx * bb;
        let lin_y0 = y0 * pitch;
        for bx in 0..nbx_w {
            let x0 = bx * p.bw;
            let bx_elems = (w - x0).min(p.bw);
            let full_runs = bx_elems / r;
            let tail_elems = bx_elems % r;
            let block_xor = hy_sz ^ p.hx_bytes(bx);
            let tiled_blk = unsafe { dst_ptr.add(block_row + bx * bb) };
            let lin_base = unsafe { src_ptr.add(lin_y0 + x0 * p.bpe) };
            if full_runs > 0 {
                let xruns = &p.xrun_byte[..full_runs];
                unsafe {
                    match run_bytes {
                        32 => tile_block_rows::<32>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        16 => tile_block_rows::<16>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        8 => tile_block_rows::<8>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        4 => tile_block_rows::<4>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        2 => tile_block_rows::<2>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        1 => tile_block_rows::<1>(tiled_blk, lin_base, pitch, ybytes, xruns, block_xor, bb),
                        _ => {
                            let mut lin_row = lin_base;
                            for &yb in ybytes {
                                let row_xor = block_xor ^ yb;
                                let mut lin = lin_row;
                                for &xb in xruns {
                                    let off = xb ^ row_xor;
                                    debug_assert!(off + run_bytes <= bb);
                                    std::ptr::copy_nonoverlapping(lin, tiled_blk.add(off), run_bytes);
                                    lin = lin.add(run_bytes);
                                }
                                lin_row = lin_row.add(pitch);
                            }
                        }
                    }
                }
            }
            if tail_elems > 0 {
                let tail_bytes = tail_elems * p.bpe;
                let xb_tail = p.xbyte[full_runs * r];
                let lin_tail_off = full_runs * run_bytes;
                unsafe {
                    let mut lin_row = lin_base.add(lin_tail_off);
                    for &yb in ybytes {
                        let off = xb_tail ^ block_xor ^ yb;
                        debug_assert!(off + tail_bytes <= bb);
                        std::ptr::copy_nonoverlapping(lin_row, tiled_blk.add(off), tail_bytes);
                        lin_row = lin_row.add(pitch);
                    }
                }
            }
        }
    }
}

/// A level from console layout (`src`, `level_bytes` long) to row-major `dst` with `pitch`
/// bytes a row of elements.
pub fn detile(p: &Pattern, src: &[u8], w: usize, h: usize, dst: &mut [u8], pitch: usize) {
    assert!(w > 0 && h > 0 && pitch >= w * p.bpe && dst.len() >= (h - 1) * pitch + w * p.bpe);
    detile2d(p, w, w, h, 0, src, dst, pitch);
}

/// A level from row-major `src` (`pitch` bytes a row) to console layout `dst`.
pub fn tile(p: &Pattern, src: &[u8], w: usize, h: usize, pitch: usize, dst: &mut [u8]) {
    assert!(dst.len() >= p.level_bytes(w, h) && src.len() >= (h - 1) * pitch + w * p.bpe);
    tile2d(p, w, w, h, 0, src, pitch, dst);
}

/// `spans` for a 2D level from block 0 (no tail, one plane), `wp` elements a row in the layout
/// (`w`, or a linear chain's wider pitch): the offsets walked block by block and run by run
/// from the pattern's terms, no division per span; a linear row (runs as wide as its blocks,
/// blocks one row high) is one span.
fn spans2d(p: &Pattern, wp: usize, w: usize, h: usize, slice: usize, mut put: impl FnMut(usize, usize, usize, usize)) {
    let (bb, nbx, r) = (p.block_bytes(), wp.div_ceil(p.bw), p.run.min(p.bw));
    let sx = Pattern::high(&p.hz, slice);
    if p.bh == 1 && p.bd == 1 && r == p.bw {
        for y in 0..h {
            put(0, y, y * nbx * bb, w * p.bpe);
        }
        return;
    }
    for y in 0..h {
        let (by, row) = (y / p.bh, (y / p.bh) * nbx * bb);
        let ye = p.yterm[y % p.bh] ^ Pattern::high(&p.hy, by) ^ sx;
        let mut x = 0;
        while x < w {
            let n = r.min(w - x);
            let bx = x / p.bw;
            let e = p.xterm[x % p.bw] ^ ye ^ Pattern::high(&p.hx, bx);
            put(x, y, row + bx * bb + e as usize * p.bpe, n * p.bpe);
            x += n;
        }
    }
}

/// Every row of a level of `w` x `h` x `d` elements as spans of bytes that follow one another in
/// the console layout: `put(x, y, z, offset, bytes)` for the elements from x on, offsets from
/// `at(x, y, z)`. An aligned run of the pattern (`Pattern::run`, counted from the block's x:
/// `ox`, a mip tail's corner) is one span; runs whose bytes adjoin are joined (a linear row is
/// one span). So a plane is copied by spans, not element by element (gate4w: Bink's planes,
/// a per-element offset on the game's video thread).
fn spans(p: &Pattern, w: usize, h: usize, d: usize, ox: usize, at: impl Fn(usize, usize, usize) -> usize, mut put: impl FnMut(usize, usize, usize, usize, usize)) {
    let r = p.run;
    for z in 0..d {
        for y in 0..h {
            let mut x = 0;
            let mut off = at(0, y, z);
            while x < w {
                let mut n = (r - (x + ox) % r).min(w - x);
                let mut next = None;
                while x + n < w {
                    let o = at(x + n, y, z);
                    if o != off + n * p.bpe {
                        next = Some(o);
                        break;
                    }
                    n += (r - (x + n + ox) % r).min(w - x - n);
                }
                put(x, y, z, off, n * p.bpe);
                x += n;
                if let Some(o) = next {
                    off = o;
                }
            }
        }
    }
}


/// addrlib's RB+ (GFX10.3) rows for the thin S and D swizzles of a 4 KiB block, from address
/// bit 0, per log2 bytes per element ("0" = a byte bit). A 256-byte block is the first eight
/// bits; a 64 KiB block adds `EXT_64K`. The D rows at 4 bytes differ on the first GFX10 parts
/// (RB+ for the console: inferred).
const S_4K: [&str; 5] = [
    "X0 X1 X2 X3 Y0 Y1 Y2 Y3 Y4 X4 Y5 X5",
    "0 X0 X1 X2 Y0 Y1 Y2 X3 Y3 X4 Y4 X5",
    "0 0 X0 X1 Y0 Y1 Y2 X2 Y3 X3 Y4 X4",
    "0 0 0 X0 Y0 Y1 X1 X2 Y2 X3 Y3 X4",
    "0 0 0 0 Y0 Y1 X0 X1 Y2 X2 Y3 X3",
];
const D_4K: [&str; 5] = [
    "X0 X1 X2 Y1 Y0 Y2 X3 Y3 Y4 X4 Y5 X5",
    "0 X0 X1 X2 Y0 Y1 Y2 X3 Y3 X4 Y4 X5",
    "0 0 X0 X1 Y0 Y1 X2 Y2 Y3 X3 Y4 X4",
    "0 0 0 X0 Y0 X1 X2 Y1 Y2 X3 Y3 X4",
    "0 0 0 0 X0 Y0 X1 Y1 Y2 X2 Y3 X3",
];
const EXT_64K: [&str; 5] = ["Y6 X6 Y7 X7", "Y5 X6 Y6 X7", "Y5 X5 Y6 X6", "Y4 X5 Y5 X6", "Y4 X4 Y5 X5"];

/// The block size (log2 bytes) and D-ness of an addrlib swizzle mode this engine reads: the
/// thin S and D modes without XOR. Linear, Z, R and the XOR (_X, _T) modes are not here.
fn mode_shape(mode: u32) -> Option<(usize, bool)> {
    Some(match mode {
        1 => (8, false),
        2 => (8, true),
        5 => (12, false),
        6 => (12, true),
        9 => (16, false),
        10 => (16, true),
        _ => return None,
    })
}

/// Linear (mode 0): rows of elements on 256-byte lines, as a pattern of one 256-byte row a
/// block (every bit an x bit), so a level's offset is `y * pitch + x * bytes`. The 256-byte
/// line is the source's word for the console (counted for streamed textures); a texture the
/// game writes through our XG agrees with it whatever the console's is.
fn linear_bits(bpe: usize) -> Option<Vec<Bit>> {
    let n = (256 / bpe).trailing_zeros() as u8;
    bpe.is_power_of_two().then(|| (0..n).map(Bit::X).collect())
}

fn gfx10_bits(mode: u32, bpe: usize) -> Option<Vec<Bit>> {
    if mode == 0 {
        return linear_bits(bpe);
    }
    let (blog, d) = mode_shape(mode)?;
    let le = bpe.trailing_zeros() as usize;
    if !bpe.is_power_of_two() || le > 4 {
        return None;
    }
    let row = if d { D_4K[le] } else { S_4K[le] };
    let all: Vec<&str> = row.split(' ').chain(EXT_64K[le].split(' ')).collect();
    all[le..blog].iter().map(|b| parse_bit(b)).collect()
}

fn parse_bit(b: &str) -> Option<Bit> {
    let k = b[1..].parse().ok()?;
    Some(match b.as_bytes()[0] {
        b'X' => Bit::X(k),
        b'Y' => Bit::Y(k),
        _ => Bit::Z(k),
    })
}

/// addrlib's rows for a volume (3D) in an S mode, which takes the thick S3 swizzle (RB+ and
/// first-GFX10 rows agree): 4 KiB, and the extra bits of a 64 KiB block.
const S3_4K: [&str; 5] = [
    "X0 X1 Z0 Y0 Z1 Y1 X2 Z2 Y2 X3 Z3 Y3",
    "0 X0 Z0 Y0 Z1 Y1 X1 Z2 Y2 X2 Z3 Y3",
    "0 0 X0 Y0 Z0 Y1 X1 Z1 Y2 X2 Z2 Y3",
    "0 0 0 X0 Z0 Y0 X1 Z1 Y1 X2 Z2 Y2",
    "0 0 0 0 Z0 Y0 X0 Z1 Y1 X1 Z2 Y2",
];
const S3_EXT_64K: [&str; 5] = ["X4 Z4 Y4 X5", "X3 Z4 Y4 X4", "X3 Z3 Y4 X4", "X3 Z3 Y3 X4", "X2 Z3 Y3 X3"];

fn gfx10_bits_3d(mode: u32, bpe: usize) -> Option<Vec<Bit>> {
    let blog = match mode {
        5 => 12,
        9 => 16,
        _ => return None,
    };
    let le = bpe.trailing_zeros() as usize;
    if !bpe.is_power_of_two() || le > 4 {
        return None;
    }
    let all: Vec<&str> = S3_4K[le].split(' ').chain(S3_EXT_64K[le].split(' ')).collect();
    all[le..blog].iter().map(|b| parse_bit(b)).collect()
}

static PATTERNS: OnceLock<Mutex<HashMap<(u32, usize, bool), Option<&'static Pattern>>>> = OnceLock::new();

fn pattern(mode: u32, bpe: usize, volume: bool) -> Option<&'static Pattern> {
    *PATTERNS.get_or_init(Default::default).lock().unwrap().entry((mode, bpe, volume)).or_insert_with(|| {
        if let Some(bits) = if volume { gfx10_bits_3d(mode, bpe) } else { gfx10_bits(mode, bpe) } {
            return Some(&*Box::leak(Box::new(Pattern::new(bpe, &bits)?)));
        }
        // The XOR modes, from the facts table.
        let le = bpe.trailing_zeros();
        let &(_, _, _, row, bw, bh, bd) = crate::swizzle::ROWS.iter().find(|r| r.0 == mode && r.1 == if volume { 4 } else { 3 } && r.2 == le)?;
        let rows: Option<Vec<Vec<Bit>>> = row.split(' ').map(|t| t.split('^').map(parse_bit).collect()).collect();
        let mut p = Pattern::of_rows(bpe, &rows?, bw, bh, bd)?;
        // Its tail is placed as the S mode of its block's size places it.
        let s_mode = match p.block_bytes() {
            4096 => Some(5),
            65536 => Some(9),
            _ => None,
        };
        let s_bits = s_mode.and_then(|m| if bd > 1 { gfx10_bits_3d(m, bpe) } else { gfx10_bits(m, bpe) });
        if let Some(sp) = s_bits.and_then(|b| Pattern::new(bpe, &b)).filter(|sp| (sp.bw, sp.bh, sp.bd) == (bw, bh, bd)) {
            p.plain = sp.inv;
        }
        if mode == 24 {
            (p.tail_w, p.tail_h) = ((bw / 2).min(64), bh.min(128));
        }
        Some(&*Box::leak(Box::new(p)))
    })
}

/// The console's pattern for a swizzle mode and element size; None for modes not read here.
pub fn console(mode: u32, bpe: usize) -> Option<&'static Pattern> {
    pattern(mode, bpe, false)
}

/// The console's pattern for a volume (3D texture) in a swizzle mode; None for modes not read
/// here (only the S modes' thick swizzle).
pub fn console_3d(mode: u32, bpe: usize) -> Option<&'static Pattern> {
    pattern(mode, bpe, true)
}

/// One level's place in a slice of a console texture: its size in elements (depth 1 but for a
/// volume), the byte span of its own bytes, and, for a level in the mip tail (the one block
/// that holds the smallest levels), its corner inside that block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    pub w: usize,
    pub h: usize,
    pub d: usize,
    pub start: usize,
    pub len: usize,
    pub tail: Option<(usize, usize)>,
    /// A volume's mip chain: laid out per block plane
    /// (`bd` elements deep), every level's plane k `zplane` bytes after its plane 0; 0 where a
    /// level's planes follow one another (a volume of one level, every 2D level). `tz`: the
    /// tail corner's depth in the tail block.
    pub zplane: usize,
    pub tz: usize,
    /// Elements a row of the level takes in the layout when more than `w` (a linear chain's
    /// levels are sized from their rounded-up dimensions); 0: `w`.
    pub pitch: usize,
    /// The array slice this copy of a 2D level stands for: the XOR modes fold the slice's
    /// bits into its blocks (64KB_S_X slice 1 is 0x1000 apart in every block). 0 in a
    /// shape's own levels; a caller reading slice k sets it on a copy.
    pub slice: usize,
}

impl Level {
    /// Byte offset of element (x, y, z) from the level's start (`start`): z a volume's depth.
    #[inline]
    pub fn offset(&self, p: &Pattern, x: usize, y: usize, z: usize) -> usize {
        let (planes, xor, z) = if self.zplane > 0 {
            (z / p.bd * self.zplane, p.plane_xor(z / p.bd), z % p.bd)
        } else if self.d == 1 {
            (0, p.plane_xor(self.slice), z)
        } else {
            (0, 0, z)
        };
        let within = match self.tail {
            None if self.d > 1 || self.zplane > 0 => p.offset3(self.w.max(self.pitch), self.h, x, y, z),
            None => p.offset(self.w.max(self.pitch), x, y),
            Some((ox, oy)) if p.bd > 1 => p.offset3(p.bw, p.bh, ox + x, oy + y, self.tz + z),
            Some((ox, oy)) => p.offset(p.bw, ox + x, oy + y),
        };
        planes + (within ^ xor)
    }
}

/// The mip tail's constants (GFX10 hardware, as AMD's address library states them; checked
/// against the game's textures for 4 KiB blocks of 8- and 16-byte elements): the smallest
/// levels share one block, a level joining it once it fits in half a block's width and a
/// block's height while no more than `room = block log2 - 4` levels remain. In the tail, its
/// k-th level (k = 0 the largest) starts at byte `TAIL_SLOT[room - 1 - k]` of the block.
// 512 KiB blocks (modes 28, 31: room 15) continue doubling.
const TAIL_SLOT: [usize; 15] = [0, 256, 512, 768, 1024, 1280, 1536, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

/// A mip chain in the console layout: the tail block at the chain's base, then the other
/// levels from the smallest to level 0, each in whole blocks. Sizes in elements. Returns the
/// levels and the chain's bytes (one slice of an array). None for a 256-byte mode with mips
/// (its chain is laid out otherwise; not read here).
pub fn chain(p: &Pattern, w: usize, h: usize, bc: bool, mips: u32) -> Option<(Vec<Level>, usize)> {
    let block = p.block_bytes();
    let size = |i: u32| level_elements(w, h, bc, i);
    if mips <= 1 {
        let (w, h) = size(0);
        let len = p.level_bytes(w, h);
        return Some((vec![Level { w, h, d: 1, start: 0, len, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 }], len));
    }
    if block == 256 {
        return Some(small_block_chain(p, w, h, bc, mips));
    }
    let room = (block.trailing_zeros() as usize).checked_sub(4).filter(|&n| n >= 8)?;
    let fits = |i: u32| {
        let (lw, lh) = size(i);
        lw <= p.tail_w && lh <= p.tail_h && (mips - i) as usize <= room
    };
    let tail_from = (0..mips).find(|&i| fits(i)).unwrap_or(mips);
    // Placed from the base up: the tail block, then the smallest outside it, level 0 last.
    let mut at = if tail_from < mips { block } else { 0 };
    let mut levels: Vec<Level> = (0..mips)
        .map(|i| {
            let (lw, lh) = size(i);
            Level { w: lw, h: lh, d: 1, start: 0, len: block, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 }
        })
        .collect();
    for i in (0..tail_from).rev() {
        let l = &mut levels[i as usize];
        l.len = p.level_bytes(l.w, l.h);
        l.start = at;
        at += l.len;
    }
    for i in tail_from..mips {
        let (x, y, _) = p.tail_at3(TAIL_SLOT[room - 1 - (i - tail_from) as usize]);
        levels[i as usize].tail = Some((x, y));
    }
    Some((levels, at))
}

/// A volume's tail in a 4 KiB thick block: its
/// k-th level (k = 0 the largest) at byte `TAIL_SLOT_3D[TAIL_ROOM_3D - 1 - k]` of the block.
const TAIL_SLOT_3D: [usize; 5] = [0, 256, 512, 768, 2048];
/// The same in a 64 KiB thick block (a BC1 64x32x16 volume's seven levels at 0x8000,
/// 0x4000, 0x1000, 0xa00, 0x900, 0x800, 0x300).
const TAIL_SLOT_3D_64K: [usize; 10] = [0, 0x100, 0x200, 0x300, 0x800, 0x900, 0xa00, 0x1000, 0x4000, 0x8000];

/// A volume's mip chain:
/// laid out per block plane (`bd` elements deep). A plane holds the tail block first (the
/// levels at most a block wide and half a block high, at most five), then the other levels'
/// planes from the smallest to level 0, each in whole blocks; the volume is as many planes as
/// level 0 has, `slice` bytes apart (a level with fewer planes leaves its place in the rest
/// unused). Sizes in elements (a block format's 4x4 blocks in x and y; depth in texels).
/// Returns the levels and the volume's bytes. None for blocks other than 4 KiB.
/// A mip chain in 256-byte blocks (256B_S, 256B_D): no mip tail, every level in whole blocks,
/// the smallest level first and level 0 last.
fn small_block_chain(p: &Pattern, w: usize, h: usize, bc: bool, mips: u32) -> (Vec<Level>, usize) {
    let mut levels: Vec<Level> = (0..mips)
        .map(|i| {
            let (lw, lh) = level_elements(w, h, bc, i);
            // Sized from the dimensions halved and rounded up (a 16-byte 200 x 120's level 4
            // is 13 x 8 elements of blocks, not 12 x 7).
            let up = |n: usize| n.div_ceil(1 << i).max(1);
            let (pw, ph) = if bc { (up(w).div_ceil(4), up(h).div_ceil(4)) } else { (up(w), up(h)) };
            Level { w: lw, h: lh, d: 1, start: 0, len: p.level_bytes(pw, ph), tail: None, zplane: 0, tz: 0, pitch: pw, slice: 0 }
        })
        .collect();
    let mut at = 0;
    for l in levels.iter_mut().rev() {
        l.start = at;
        at += l.len;
    }
    (levels, at)
}

/// A volume in a thin mode (one plane a block: 64KB_Z_X, 64KB_R_X and the like):
/// the 2D chain once a plane, planes one after another, a level
/// `d >> i` planes deep, each plane's blocks XORed by its plane (`Pattern::plane_xor`).
fn thin_volume_chain(p: &Pattern, w: usize, h: usize, d: usize, bc: bool, mips: u32) -> Option<(Vec<Level>, usize)> {
    let (mut levels, plane) = chain(p, w, h, bc, mips)?;
    for (i, l) in levels.iter_mut().enumerate() {
        l.d = (d >> i).max(1);
        l.zplane = plane;
        l.len += (l.d - 1) * plane;
    }
    Some((levels, plane * d))
}

/// A linear volume (e.g. a 32x32x36 R32 texture): planes one after another, each plane holding every level's
/// rows as the 2D linear chain lays a level out (the smallest level first, rows on 256-byte
/// lines, sized from the dimensions halved and rounded up), a level `d >> i` planes deep. One
/// level: rows of the plane, then the next plane. The whole volume is the plane's bytes times
/// the depth.
fn linear_volume_chain(p: &Pattern, w: usize, h: usize, d: usize, bc: bool, mips: u32) -> (Vec<Level>, usize) {
    let (mut levels, plane) = linear_chain(p, w, h, bc, mips);
    for (i, l) in levels.iter_mut().enumerate() {
        l.d = (d >> i).max(1);
        l.zplane = plane;
        l.len += (l.d - 1) * plane;
    }
    (levels, plane * d)
}

fn volume_chain(p: &Pattern, w: usize, h: usize, d: usize, bc: bool, mips: u32) -> Option<(Vec<Level>, usize)> {
    let block = p.block_bytes();
    let slots: &[usize] = match block {
        4096 => &TAIL_SLOT_3D,
        65536 => &TAIL_SLOT_3D_64K,
        _ => return None,
    };
    let room = slots.len();
    let size = |i: u32| {
        let (lw, lh) = level_elements(w, h, bc, i);
        (lw, lh, (d >> i).max(1))
    };
    // A level fits the tail in the block with its height halved (4 KiB blocks) or its width
    // halved (64 KiB, every element size).
    let (tw, th) = if block == 4096 { (p.bw, p.bh / 2) } else { (p.bw / 2, p.bh) };
    let fits = |i: u32| {
        let (lw, lh, _) = size(i);
        lw <= tw && lh <= th && (mips - i) as usize <= room
    };
    let tail_from = (0..mips).find(|&i| fits(i)).unwrap_or(mips);
    let mut levels: Vec<Level> = (0..mips)
        .map(|i| {
            let (lw, lh, ld) = size(i);
            Level { w: lw, h: lh, d: ld, start: 0, len: block, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 }
        })
        .collect();
    let mut at = if tail_from < mips { block } else { 0 };
    for i in (0..tail_from).rev() {
        let l = &mut levels[i as usize];
        l.start = at;
        l.len = l.w.div_ceil(p.bw) * l.h.div_ceil(p.bh) * block;
        at += l.len;
    }
    for i in tail_from..mips {
        let (x, y, z) = p.tail_at3(slots[room - 1 - (i - tail_from) as usize]);
        let l = &mut levels[i as usize];
        l.tail = Some((x, y));
        l.tz = z;
    }
    let pitch = at;
    for l in &mut levels {
        // Its span: every plane it has, the last one's own bytes.
        l.zplane = pitch;
        l.len += (l.d.div_ceil(p.bd) - 1) * pitch;
    }
    Some((levels, pitch * size(0).2.div_ceil(p.bd)))
}

/// Level `i`'s elements of a `w` x `h`-pixel texture: its pixels as Direct3D sizes a level
/// (halved, rounded down, at least 1), then 4x4 blocks rounded up for a block format.
fn level_elements(w: usize, h: usize, bc: bool, i: u32) -> (usize, usize) {
    let (w, h) = ((w >> i).max(1), (h >> i).max(1));
    if bc { (w.div_ceil(4), h.div_ceil(4)) } else { (w, h) }
}

/// A linear mip chain: the smallest level first, level 0 last, each level's rows on 256-byte
/// lines, a level sized from its dimensions halved and rounded up (37 rows: 2, 3, 5, 10, 19, 37
/// down the chain), the next level right after.
fn linear_chain(p: &Pattern, w: usize, h: usize, bc: bool, mips: u32) -> (Vec<Level>, usize) {
    let mut levels: Vec<Level> = (0..mips)
        .map(|i| {
            let (lw, lh) = level_elements(w, h, bc, i);
            let up = |n: usize| n.div_ceil(1 << i).max(1);
            let (pw, ph) = if bc { (up(w).div_ceil(4), up(h).div_ceil(4)) } else { (up(w), up(h)) };
            Level { w: lw, h: lh, d: 1, start: 0, len: p.level_bytes(pw, ph), tail: None, zplane: 0, tz: 0, pitch: pw, slice: 0 }
        })
        .collect();
    let mut at = 0;
    for l in levels.iter_mut().rev() {
        l.start = at;
        at += l.len;
    }
    (levels, at)
}

/// A level of a console texture from `src` (that level's own span, `Level::start..+len`) to
/// row-major `dst` with `pitch` bytes a row of elements and, for a volume, `slice_pitch` bytes
/// a plane.
pub fn detile_level(p: &Pattern, l: &Level, src: &[u8], dst: &mut [u8], pitch: usize, slice_pitch: usize) {
    assert!(src.len() >= l.len);
    if l.w == 0 || l.h == 0 {
        return;
    }
    assert!(pitch >= l.w * p.bpe && dst.len() >= (l.d - 1) * slice_pitch + (l.h - 1) * pitch + l.w * p.bpe);
    if l.tail.is_none() && l.d == 1 && l.zplane == 0 {
        detile2d(p, l.w.max(l.pitch), l.w, l.h, l.slice, src, dst, pitch);
        return;
    }
    let ox = l.tail.map_or(0, |t| t.0);
    spans(p, l.w, l.h, l.d, ox, |x, y, z| l.offset(p, x, y, z), |x, y, z, off, n| dst[z * slice_pitch + y * pitch + x * p.bpe..][..n].copy_from_slice(&src[off..off + n]));
}

/// A level from row-major `src` (`pitch` bytes a row of elements, `slice_pitch` a plane of a
/// volume) into its own span `dst` of a console texture (`Level::start..+len`).
pub fn tile_level(p: &Pattern, l: &Level, src: &[u8], pitch: usize, slice_pitch: usize, dst: &mut [u8]) {
    assert!(dst.len() >= l.len && (l.h == 0 || src.len() >= (l.d - 1) * slice_pitch + (l.h - 1) * pitch + l.w * p.bpe));
    if l.w == 0 || l.h == 0 {
        return;
    }
    if l.tail.is_none() && l.d == 1 && l.zplane == 0 {
        tile2d(p, l.w.max(l.pitch), l.w, l.h, l.slice, src, pitch, dst);
        return;
    }
    let ox = l.tail.map_or(0, |t| t.0);
    spans(p, l.w, l.h, l.d, ox, |x, y, z| l.offset(p, x, y, z), |x, y, z, off, n| dst[off..off + n].copy_from_slice(&src[z * slice_pitch + y * pitch + x * p.bpe..][..n]));
}

/// The (swizzle mode, element bytes, dimension) combinations with verified GFX10 console layouts
/// (including mip chains and odd dimensions). Dimension as D3D12_RESOURCE_DIMENSION: 2 1D, 3 2D,
/// 4 3D. Excludes 512 KiB modes (28, 31) whose mip chains are not read (and 64KB_Z_X has no
/// 16-byte form; 64KB_D_X has no 8- or 16-byte volume).
pub fn verified_layout(mode: u32, bpe: usize, dim: i32) -> bool {
    match dim {
        2 => matches!(mode, 0 | 24 | 27),
        3 => matches!(mode, 0 | 1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 24 | 25 | 26 | 27),
        4 => matches!(mode, 0 | 5 | 9 | 17 | 21 | 24 | 25 | 27) || (mode == 26 && bpe <= 4),
        _ => false,
    }
}

static UNCHECKED: host::Counter = host::Counter::new("stream: streamed textures in a layout taken on the source's word (rows not checked against the game's textures; the first of each logged)");

/// Counts streamed textures whose swizzle mode/element size/dimension are outside the verified
/// layout set (`verified_layout`). Textures written through our own XG address computer always
/// agree with our own layout.
fn checked(mode: u32, bpe: usize, dim: i32) {
    if verified_layout(mode, bpe, dim) {
        return;
    }
    UNCHECKED.hit();
    static SEEN: Mutex<Vec<(u32, usize, i32)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&(mode, bpe, dim)) {
        seen.push((mode, bpe, dim));
        let what = match dim {
            2 => "a 1D texture",
            4 => "a volume",
            _ => "a texture",
        };
        host::log!("stream: {what} in swizzle mode {mode} with {bpe}-byte elements: rows taken on the source's word, not checked against the game's textures");
    }
}

/// A 2D texture's or a volume's console layout, read from its description.
pub struct Shape {
    pub pattern: &'static Pattern,
    pub levels: Vec<Level>,
    /// Bytes of one slice's chain; slices follow at this stride.
    pub slice: usize,
    pub mips: u32,
    pub arrays: u32,
    /// Elements are 4x4 blocks.
    pub bc: bool,
    /// The swizzle mode, bytes an element and dimension its rows are chosen by.
    rows: (u32, usize, i32),
}

impl Shape {
    /// Whether this layout's mode, element size and dimension are in the verified GFX10 set.
    pub fn proven(&self) -> bool {
        verified_layout(self.rows.0, self.rows.1, self.rows.2)
    }

    /// A 1D texture in a swizzled mode: read as a 2D texture a row high using the verified 2D
    /// layout for that mode.
    pub fn proven_as_2d(&self) -> bool {
        self.rows.2 == 2 && self.rows.0 != 0 && verified_layout(self.rows.0, self.rows.1, 3)
    }

    /// The layout is about to read bytes from the game's files: rows not checked against the
    /// game's textures are counted (the first of each logged).
    pub fn reading_files(&self) {
        checked(self.rows.0, self.rows.1, self.rows.2);
    }

    /// From the description's fields (`dim` as D3D12_RESOURCE_DIMENSION: 2 1D, 3 2D, 4 3D;
    /// `layout` = 0x100 | the swizzle mode; for a volume, `arrays` is its depth); None for what
    /// this engine does not read: multisampling, formats without a size here, modes without a
    /// pattern here, volumes with mips. A 1D texture is laid out as a 2D one a row high (the
    /// source's word, counted).
    pub fn of(dim: i32, width: u64, height: u32, arrays: u16, mips: u16, format: u32, layout: u32, samples: u32) -> Option<Shape> {
        let s = Self::read(dim, width, height, arrays, mips, format, layout, samples);
        contract!("stream: a texture's console shape is one this engine reads", unread_shape(s.is_some(), dim, width, height, arrays, mips, format, layout, samples));
        s
    }

    fn read(dim: i32, width: u64, height: u32, arrays: u16, mips: u16, format: u32, layout: u32, samples: u32) -> Option<Shape> {
        if !(2..=4).contains(&dim) || samples > 1 || layout & !0xff != 0x100 {
            return None;
        }
        let height = if dim == 2 { 1 } else { height };
        let (bpe, bc) = element(format)?;
        let (w, h) = (width as usize, height as usize);
        let (ew, eh) = if bc { (w.div_ceil(4), h.div_ceil(4)) } else { (w, h) };
        let mode = layout & 0xff;
        if dim == 4 && mode == 0 {
            let d = arrays.max(1) as usize;
            let mips = if mips == 0 { w.max(h).max(d).max(1).ilog2() + 1 } else { mips as u32 };
            let pattern = console(0, bpe)?;
            let (levels, slice) = linear_volume_chain(pattern, w, h, d, bc, mips);
            return Some(Shape { pattern, levels, slice, mips, arrays: 1, bc, rows: (mode, bpe, dim) });
        }
        if dim == 4 {
            let pattern = console_3d(mode, bpe)?;
            let d = arrays.max(1) as usize;
            if mips != 1 && pattern.bd == 1 {
                // The 512 KiB modes' tails (modes 28 and 31) are not derived here: their chains are not read.
                if pattern.block_bytes() > 65536 {
                    return None;
                }
                let mips = if mips == 0 { w.max(h).max(d).max(1).ilog2() + 1 } else { mips as u32 };
                let (levels, slice) = thin_volume_chain(pattern, w, h, d, bc, mips)?;
                return Some(Shape { pattern, levels, slice, mips, arrays: 1, bc, rows: (mode, bpe, dim) });
            }
            if mips != 1 {
                let mips = if mips == 0 { w.max(h).max(d).max(1).ilog2() + 1 } else { mips as u32 };
                let (levels, slice) = volume_chain(pattern, w, h, d, bc, mips)?;
                return Some(Shape { pattern, levels, slice, mips, arrays: 1, bc, rows: (mode, bpe, dim) });
            }
            let len = pattern.volume_bytes(ew, eh, d);
            return Some(Shape { pattern, levels: vec![Level { w: ew, h: eh, d, start: 0, len, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 }], slice: len, mips: 1, arrays: 1, bc, rows: (mode, bpe, dim) });
        }
        let mips = if mips == 0 { w.max(h).max(1).ilog2() + 1 } else { mips as u32 };
        let pattern = console(mode, bpe)?;
        if mips > 1 && pattern.block_bytes() > 65536 {
            return None;
        }
        let (levels, slice) = if mode == 0 { linear_chain(pattern, w, h, bc, mips) } else { chain(pattern, w, h, bc, mips)? };
        Some(Shape { pattern, levels, slice, mips, arrays: arrays.max(1) as u32, bc, rows: (mode, bpe, dim) })
    }

    /// Byte offset of level `i` from the texture's base as the console's XG gives it
    /// (GetMipLevelOffsetBytes): a level's start; in a 2D mip tail, its slot in the tail block
    /// (a volume's tail levels: the block's start).
    pub fn mip_offset(&self, i: u32) -> usize {
        let l = &self.levels[i as usize];
        if l.tail.is_none() || self.rows.2 == 4 {
            return l.start;
        }
        let first = self.levels.iter().position(|l| l.tail.is_some()).unwrap_or(0);
        let room = self.pattern.block_bytes().trailing_zeros() as usize - 4;
        l.start + TAIL_SLOT[room - 1 - (i as usize - first)]
    }

    /// The element whose bytes start at byte `off` of the texture (GetTexelCoordinate): its level,
    /// x, y and depth or slice. None for a byte that starts no element.
    pub fn coordinate(&self, off: usize) -> Option<(u32, usize, usize, usize)> {
        let p = self.pattern;
        let (slice, rel) = if self.rows.2 == 4 { (0, off) } else { (off / self.slice, off % self.slice) };
        if slice >= self.arrays as usize || off % p.bpe != 0 {
            return None;
        }
        for (i, l) in self.levels.iter().enumerate() {
            if rel < l.start || rel >= l.start + l.len {
                continue;
            }
            let lv = Level { slice, ..l.clone() };
            let deep = if self.rows.2 == 4 { l.d } else { 1 };
            let at = |x: usize, y: usize, z: usize| slice * self.slice + l.start + lv.offset(p, x, y, z);
            // Outside a tail: the block's place and the element in it, read back from the map.
            if l.tail.is_none() {
                let (planes, mut within) = if l.zplane > 0 { ((rel - l.start) / l.zplane, (rel - l.start) % l.zplane) } else { (0, rel - l.start) };
                let (bb, wp) = (p.block_bytes(), l.w.max(l.pitch));
                let (nbx, nby) = (wp.div_ceil(p.bw), l.h.div_ceil(p.bh));
                let block = within / bb;
                within %= bb;
                let (bz, by, bx) = (block / (nbx * nby), block % (nbx * nby) / nbx, block % nbx);
                let bz = if l.zplane > 0 { planes } else { bz };
                let sx = if self.rows.2 == 4 { 0 } else { Pattern::high(&p.hz, slice) };
                let e = (within / p.bpe) as u32 ^ Pattern::high(&p.hx, bx) ^ Pattern::high(&p.hy, by) ^ Pattern::high(&p.hz, bz) ^ sx;
                let (x0, y0, z0) = Pattern::back(&p.inv, e as usize);
                let (x, y, z) = (bx * p.bw + x0, by * p.bh + y0, bz * p.bd + z0);
                if x < l.w && y < l.h.max(1) && z < deep && at(x, y, z) == off {
                    return Some((i as u32, x, y, if self.rows.2 == 4 { z } else { slice }));
                }
                continue;
            }
            // In a tail (a few thousand elements at most): looked for.
            for z in 0..deep {
                for y in 0..l.h.max(1) {
                    for x in 0..l.w {
                        if at(x, y, z) == off {
                            return Some((i as u32, x, y, if self.rows.2 == 4 { z } else { slice }));
                        }
                    }
                }
            }
        }
        None
    }

    /// The block's size in elements (GetSwizzlePatternInfo).
    pub fn block(&self) -> (usize, usize, usize) {
        (self.pattern.bw, self.pattern.bh, self.pattern.bd)
    }

    /// The bytes of a row of level `i` in the console layout: outside the tail, the level's
    /// width in whole blocks; in the tail, its width to the next power of two, at least a
    /// 256-byte block's width (for the layout's row-pitch field; inferred for odd sizes).
    pub fn row_pitch(&self, i: u32) -> usize {
        let p = self.pattern;
        let l = &self.levels[i as usize];
        let el = match l.tail {
            None => l.w.next_multiple_of(p.bw),
            Some(_) => {
                let wide_256 = 1usize << p.x_bits_in_256();
                l.w.next_power_of_two().max(wide_256)
            }
        };
        el * p.bpe
    }
}

/// The bytes and alignment a texture takes in the console layout, from its description's
/// fields as `Shape::of` takes them: the size the console's driver gives for it, which the
/// game places textures by. None when the layout is not read here.
/// The shape's fields named when it is not read.
#[allow(clippy::too_many_arguments)]
fn unread_shape(read: bool, dim: i32, width: u64, height: u32, arrays: u16, mips: u16, format: u32, layout: u32, samples: u32) -> Option<String> {
    (!read).then(|| format!("dimension {dim}, {width}x{height}x{arrays}, {mips} mips, format {format}, layout {layout:#x}, {samples} samples: not read"))
}

pub fn console_size(dim: i32, width: u64, height: u32, arrays: u16, mips: u16, format: u32, layout: u32, samples: u32) -> Option<(u64, u64)> {
    let s = Shape::of(dim, width, height, arrays, mips, format, layout, samples)?;
    Some(((s.slice * s.arrays as usize) as u64, s.pattern.block_bytes() as u64))
}

/// A texture's console layout from the game's description (its layout word: 0x100 | the
/// swizzle mode; 0 reads as 4KB_S, as at a streamed texture's description) and subresource
/// `sub`'s level as a copy that knows its slice. None for what is not read.
fn subresource(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, sub: u32) -> Option<(Shape, Level, usize)> {
    let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
    let s = Shape::of(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count.max(1))?;
    let (slice, level) = ((sub / s.mips) as usize, (sub % s.mips) as usize);
    if slice >= s.arrays as usize {
        return None;
    }
    let l = Level { slice, ..s.levels[level].clone() };
    let at = slice * s.slice + l.start;
    Some((s, l, at))
}

/// Read-backs (a texture the card wrote, copied back into the game's memory, where the game
/// reads console bytes): subresource `sub` of the texture the game described as `d`, as
/// linear rows (`pitch` bytes a row of elements, `plane` bytes a plane of a volume: the PC's
/// copy footprint), written into `console`, the whole texture's bytes in the console layout.
/// False when its layout is not read or the buffers are too small.
pub fn rows_to_console(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, sub: u32, rows: &[u8], pitch: usize, plane: usize, console: &mut [u8]) -> bool {
    let Some((s, l, at)) = subresource(d, sub) else { return false };
    let need = (l.d - 1) * plane + (l.h.max(1) - 1) * pitch + l.w * s.pattern.bpe;
    if rows.len() < need || console.len() < at + l.len {
        return false;
    }
    tile_level(s.pattern, &l, rows, pitch, plane, &mut console[at..at + l.len]);
    true
}

/// The other way: subresource `sub` read out of the texture's console bytes `console` as
/// linear rows into `rows` at those pitches.
pub fn console_to_rows(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, sub: u32, console: &[u8], rows: &mut [u8], pitch: usize, plane: usize) -> bool {
    let Some((s, l, at)) = subresource(d, sub) else { return false };
    let need = (l.d - 1) * plane + (l.h.max(1) - 1) * pitch + l.w * s.pattern.bpe;
    if rows.len() < need || console.len() < at + l.len {
        return false;
    }
    detile_level(s.pattern, &l, &console[at..at + l.len], rows, pitch, plane);
    true
}

/// Bytes per element of a DXGI format and whether its elements are 4x4 blocks; None for
/// formats this engine does not convert (96-bit, packed pairs, console-only).
pub fn element(format: u32) -> Option<(usize, bool)> {
    Some(match format {
        1..=4 => (16, false),
        9..=22 => (8, false),
        23..=47 | 67 | 87..=93 => (4, false),
        48..=59 | 85 | 86 | 115 => (2, false),
        60..=65 => (1, false),
        70..=72 | 79..=81 => (8, true),
        73..=78 | 82..=84 | 94..=99 => (16, true),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Bit::{X, Y};

    /// A shape this engine does not read (multisampled) is named by its fields.
    #[test]
    fn an_unread_shape_is_named() {
        assert!(Shape::of(3, 64, 64, 1, 1, 28, 0x105, 4).is_none());
        assert_eq!(unread_shape(false, 3, 64, 64, 1, 1, 28, 0x105, 4).as_deref(), Some("dimension 3, 64x64x1, 1 mips, format 28, layout 0x105, 4 samples: not read"));
        assert_eq!(unread_shape(true, 3, 64, 64, 1, 1, 28, 0x105, 1), None);
    }

    /// Spans agree with the per-element offset everywhere: every element of every level
    /// (mip tails, volumes, linear chains with odd sizes) detiled and tiled by `detile_level`
    /// and `tile_level` lands where `Level::offset` says.
    #[test]
    fn spans_agree_with_the_element_offset() {
        let mut checked = 0;
        for &(dim, w, h, d, mips) in &[(3, 300u64, 37u32, 1u16, 9u16), (3, 64, 64, 6, 7), (3, 1, 1, 1, 1), (3, 129, 3, 1, 4), (4, 40, 24, 9, 5), (4, 16, 16, 16, 1)] {
            for layout in [0x100, 0x101, 0x105, 0x106, 0x109, 0x10a, 0x111, 0x115, 0x118, 0x119, 0x11a, 0x11b] {
                for fmt in [61, 49, 28, 10, 2, 71, 98] {
                    let Some(s) = Shape::of(dim, w, h, d, mips, fmt, layout, 1) else { continue };
                    let src: Vec<u8> = (0..s.slice * s.arrays as usize).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
                    let bpe = s.pattern.bpe;
                    for l in &s.levels {
                        if l.w == 0 || l.h == 0 {
                            continue;
                        }
                        let (pitch, slice) = (l.w * bpe + 3 * bpe, (l.w * bpe + 3 * bpe) * l.h);
                        let mut dst = vec![0u8; slice * l.d];
                        detile_level(s.pattern, l, &src[l.start..], &mut dst, pitch, slice);
                        let mut back = vec![0u8; l.len];
                        tile_level(s.pattern, l, &dst, pitch, slice, &mut back);
                        for z in 0..l.d {
                            for y in 0..l.h {
                                for x in 0..l.w {
                                    let off = l.offset(s.pattern, x, y, z);
                                    let at = z * slice + y * pitch + x * bpe;
                                    assert_eq!(&dst[at..at + bpe], &src[l.start + off..][..bpe], "detile dim {dim} {w}x{h}x{d} layout {layout:#x} fmt {fmt} level {}x{}x{} ({x}, {y}, {z})", l.w, l.h, l.d);
                                    assert_eq!(&back[off..off + bpe], &src[l.start + off..][..bpe], "tile dim {dim} {w}x{h}x{d} layout {layout:#x} fmt {fmt} ({x}, {y}, {z})");
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000, "{checked} elements");
    }

    /// A Bink video frame's planes (gate4w: one 3840x2160 R8 plane and two 1920x1080 R8 planes,
    /// linear, X-581) detiled as `fill_levels` does, timed: the median of 9 frames, in ms.
    /// Also the same planes in 4KB_S, the streamed textures' mode. Run in release:
    /// `cargo test -p stream --release --lib -- --ignored bink_frame_detile_time --nocapture`.
    #[test]
    #[ignore]
    fn bink_frame_detile_time() {
        for layout in [0x100, 0x105] {
            let planes: Vec<(Shape, Vec<u8>, Vec<u8>)> = [(3840u64, 2160u32), (1920, 1080), (1920, 1080)]
                .iter()
                .map(|&(w, h)| {
                    let s = Shape::of(3, w, h, 1, 1, 61, layout, 1).unwrap();
                    let src: Vec<u8> = (0..s.slice).map(|i| (i * 7) as u8).collect();
                    let dst = vec![0u8; w as usize * h as usize];
                    (s, src, dst)
                })
                .collect();
            let mut planes = planes;
            let mut times = Vec::new();
            for _ in 0..9 {
                let t = std::time::Instant::now();
                for (s, src, dst) in planes.iter_mut() {
                    let l = &s.levels[0];
                    detile_level(s.pattern, l, &src[l.start..], dst, l.w, l.w * l.h);
                }
                times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            println!("TIMING layout {layout:#x}: a video frame's three planes detiled in {:.2} ms (median of 9; min {:.2}, max {:.2})", times[4], times[0], times[8]);
            // Every element where the per-element offset says.
            for (s, src, dst) in &planes {
                let l = &s.levels[0];
                for (y, x) in [(0, 0), (1, 17), (l.h - 1, l.w - 1), (333, 1001)] {
                    assert_eq!(dst[y * l.w + x], src[l.start + l.offset(s.pattern, x, y, 0)], "{layout:#x} ({x}, {y})");
                }
            }
        }
    }

    /// D3D12's documented 64 KiB standard swizzle for 32-bit elements (the D3D12_TEXTURE_LAYOUT
    /// page): byte offset = pdep(x * 4, 0b1010_1010_1000_1111) + pdep(y, 0b0101_0101_0111_0000).
    fn standard_32bpp() -> Pattern {
        Pattern::new(4, &[X(0), X(1), Y(0), Y(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5), Y(6), X(6)]).unwrap()
    }

    fn pdep(v: u32, mut mask: u32) -> u32 {
        let (mut out, mut k) = (0, 0);
        while mask != 0 {
            let low = mask & mask.wrapping_neg();
            if v >> k & 1 != 0 {
                out |= low;
            }
            k += 1;
            mask &= mask - 1;
        }
        out
    }

    #[test]
    fn the_documented_pattern_reads_as_documented() {
        let p = standard_32bpp();
        assert_eq!((p.bw, p.bh, p.block_bytes()), (128, 128, 65536));
        for y in 0..128 {
            for x in 0..128 {
                assert_eq!(p.offset(128, x, y) as u32, pdep(x as u32 * 4, 0xaa8f) + pdep(y as u32, 0x5570), "({x}, {y})");
            }
        }
        // Blocks follow in row-major order.
        assert_eq!(p.offset(300, 128, 0), 65536);
        assert_eq!(p.offset(300, 0, 128), 3 * 65536);
        // addrlib's 64KB_S row for 4-byte elements is the documented pattern.
        let q = console(9, 4).unwrap();
        assert_eq!((&q.xterm, &q.yterm), (&p.xterm, &p.yterm));
        assert!(Pattern::new(16, &[X(0), X(0), Y(0)]).is_none());
        assert!(Pattern::new(16, &[X(1), Y(0)]).is_none());
        assert!(console(21, 4).is_some() && console(3, 4).is_none(), "4KB_S_X from the facts table; 256B_R not a console mode");
    }

    /// addrlib's own figures for a chain: a 256 x 256 BC1 texture (64 x 64 elements of 8 bytes)
    /// in 4KB_S, 9 levels: 32 x 16-element blocks, a 16 x 16 tail from level 2 (8 levels fit a
    /// 4 KiB tail), level 1 one block row after the tail, level 0 last; tail corners from the
    /// offsets 2048, 1536, 1280, 1024, 768, 512, 256 (16 << 7, then m << 8).
    #[test]
    fn a_chain_as_addrlib_lays_it_out() {
        let p = console(5, 8).unwrap();
        assert_eq!((p.bw, p.bh), (32, 16));
        let (ls, total) = chain(p, 64, 64, false, 9).unwrap();
        assert_eq!(total, 4096 + 8192 + 32768);
        assert_eq!(ls[0], Level { w: 64, h: 64, d: 1, start: 4096 + 8192, len: 32768, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 });
        assert_eq!(ls[1], Level { w: 32, h: 32, d: 1, start: 4096, len: 8192, tail: None, zplane: 0, tz: 0, pitch: 0, slice: 0 });
        let corners: Vec<_> = ls[2..].iter().map(|l| l.tail.unwrap()).collect();
        assert_eq!(corners, [(16, 0), (8, 8), (0, 12), (0, 8), (8, 4), (8, 0), (0, 4)]);
        assert!(ls[2..].iter().all(|l| l.start == 0 && l.len == 4096));
        // One level: whole blocks, no tail. A 256-byte mode with mips is not read.
        assert_eq!(chain(p, 40, 20, false, 1).unwrap().1, 2 * 2 * 4096);
        assert!(chain(console(1, 8).unwrap(), 8, 8, false, 3).is_some(), "256B chains: no tail, levels in whole blocks");
    }

    /// A volume round-trips through the thick 4KB_S pattern (8 x 16 x 8 elements of 4 bytes a
    /// block), across block planes; a 1 x 1 x 1 volume is one block.
    #[test]
    fn a_volume_round_trips() {
        let s = Shape::of(4, 20, 9, 17, 1, 28, 0x105, 1).unwrap();
        let (p, l) = (s.pattern, &s.levels[0]);
        assert_eq!((p.bw, p.bh, p.bd, l.d), (8, 16, 8, 17));
        assert_eq!(l.len, 3 * 1 * 3 * 4096);
        let (pitch, plane) = (20 * 4 + 12, (20 * 4 + 12) * 9);
        let lin: Vec<u8> = (0..plane * 17).map(|i| (i * 7 % 251) as u8).collect();
        let mut tiled = vec![0u8; l.len];
        tile_level(p, l, &lin, pitch, plane, &mut tiled);
        let mut back = vec![0u8; plane * 17];
        detile_level(p, l, &tiled, &mut back, pitch, plane);
        for z in 0..17 {
            for y in 0..9 {
                let o = z * plane + y * pitch;
                assert_eq!(back[o..o + 80], lin[o..o + 80], "({y}, {z})");
            }
        }
        assert_eq!(Shape::of(4, 1, 1, 1, 1, 28, 0x105, 1).unwrap().slice, 4096);
        // A volume's mip chain: each level round-trips
        // through its planes: 4 planes (8 x 16 x 8-element blocks) of 32 + 8 + 4 KiB (levels
        // 0, 1, the tail).
        let s = Shape::of(4, 32, 32, 32, 6, 28, 0x105, 1).unwrap();
        assert_eq!(s.slice, (32 + 8 + 4) * 1024 * 4);
        let mut tiled = vec![0u8; s.slice];
        let lins: Vec<Vec<u8>> = s.levels.iter().enumerate().map(|(i, l)| (0..l.w * 4 * l.h * l.d).map(|k| (k * 13 + i * 31) as u8).collect()).collect();
        for (l, lin) in s.levels.iter().zip(&lins) {
            tile_level(s.pattern, l, lin, l.w * 4, l.w * 4 * l.h, &mut tiled[l.start..]);
        }
        for (l, lin) in s.levels.iter().zip(&lins) {
            let mut back = vec![0u8; lin.len()];
            detile_level(s.pattern, l, &tiled[l.start..], &mut back, l.w * 4, l.w * 4 * l.h);
            assert_eq!(&back, lin, "level {}x{}x{}", l.w, l.h, l.d);
        }
    }

    /// The sizes the game places textures by: a 1 x 1 RGBA texture of 6 slices (a cube) takes
    /// a 4 KiB block a slice; a 1D texture is a 2D one a row high.
    #[test]
    fn console_sizes() {
        assert_eq!(console_size(3, 1, 1, 6, 1, 28, 0x105, 1), Some((6 * 4096, 4096)));
        assert_eq!(console_size(3, 1, 1, 12, 1, 28, 0x105, 1), Some((12 * 4096, 4096)));
        assert_eq!(console_size(2, 256, 1, 1, 1, 29, 0x105, 1), console_size(3, 256, 1, 1, 1, 29, 0x105, 1));
        assert_eq!(console_size(2, 256, 1, 1, 1, 29, 0x105, 1), Some((8 * 4096, 4096)), "32 x 32-element blocks, a row of 8");
        assert_eq!(console_size(3, 256, 256, 1, 9, 71, 0x10a, 1).map(|s| s.1), Some(65536));
        assert!(console_size(3, 4, 4, 1, 1, 28, 0x103, 1).is_none(), "an R mode: not read");
    }

    /// Linear (0x100): rows on 256-byte lines, the smallest level first;
    /// round-trips.
    #[test]
    fn linear_reads_as_rows() {
        let s = Shape::of(3, 300, 5, 1, 3, 65, 0x100, 1).unwrap();
        let p = s.pattern;
        assert_eq!((p.bw, p.bh, p.block_bytes()), (256, 1, 256));
        assert_eq!(p.offset(300, 7, 2), 2 * 512 + 7, "pitch 512 for 300 one-byte elements");
        assert_eq!(s.levels.iter().map(|l| (l.start, l.len)).collect::<Vec<_>>(), [(1280, 512 * 5), (512, 256 * 3), (0, 512)], "levels 1 and 2 sized 150 x 3 and 75 x 2 rows (halved, rounded up)");
        let l = &s.levels[0];
        let lin: Vec<u8> = (0..300 * 5).map(|i| (i % 253) as u8).collect();
        let mut tiled = vec![0u8; l.len];
        tile_level(p, l, &lin, 300, 0, &mut tiled);
        assert_eq!(tiled[512 + 299], lin[300 + 299]);
        let mut back = vec![0u8; 300 * 5];
        detile_level(p, l, &tiled, &mut back, 300, 0);
        assert_eq!(back, lin);
        assert_eq!(console_size(3, 2048, 2048, 1, 1, 65, 0x100, 1), Some((2048 * 2048, 256)), "c-warp63's A8 2048 x 2048");
    }

    /// A texture in an unverified layout (a 512 KiB mode, read one level) is counted; a verified
    /// one (64KB_D BC1) is not.
    #[test]
    fn rows_not_checked_are_counted() {
        let before = UNCHECKED.get();
        Shape::of(3, 256, 256, 1, 9, 71, 0x10a, 1).unwrap().reading_files();
        assert_eq!(UNCHECKED.get(), before, "64KB_D is proven");
        let s = Shape::of(3, 64, 64, 1, 1, 28, 0x11c, 1).unwrap();
        assert_eq!(UNCHECKED.get(), before, "not counted until bytes from the files are read");
        s.reading_files();
        assert!(UNCHECKED.get() > before);
    }

    /// Random levels of sizes that are and are not whole blocks round-trip through the console
    /// layout, with padded row pitches, for 4 KiB and 64 KiB patterns of 8- and 16-byte elements,
    /// and the large ones through the banded threads.
    #[test]
    fn levels_round_trip() {
        let patterns = [
            standard_32bpp(),
            Pattern::new(8, &[X(0), Y(0), X(1), Y(1), X(2), Y(2), X(3), Y(3), X(4)]).unwrap(),
            Pattern::new(16, &[X(0), Y(0), X(1), Y(1), X(2), Y(2), X(3), Y(3)]).unwrap(),
            Pattern::new(16, &[Y(0), X(0), Y(1), X(1), Y(2), X(2), Y(3), X(3), Y(4), X(4), Y(5), X(5)]).unwrap(),
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for p in &patterns {
            for (w, h) in [(1, 1), (3, 5), (p.bw, p.bh), (p.bw + 1, 2 * p.bh - 1), (1000, 700), (1024, 1024)] {
                let pitch = (w * p.bpe).next_multiple_of(256);
                let linear: Vec<u8> = (0..pitch * h)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed as u8
                    })
                    .collect();
                let mut tiled = vec![0u8; p.level_bytes(w, h)];
                tile(p, &linear, w, h, pitch, &mut tiled);
                let mut back = vec![0u8; pitch * h];
                detile(p, &tiled, w, h, &mut back, pitch);
                for y in 0..h {
                    assert_eq!(back[y * pitch..][..w * p.bpe], linear[y * pitch..][..w * p.bpe], "{w}x{h}, bpe {}, row {y}", p.bpe);
                }
            }
        }
    }

    /// Block-slab `detile2d`/`tile2d` (with precomputed byte-scaled LUTs and const-generic
    /// `N`-byte transfers) matches reference `spans2d` byte-for-byte across plain and XOR modes,
    /// non-zero array slices (`hz_byte`), odd dimensions (`tail_elems != 0`), and wider pitches.
    #[test]
    fn block_slab_matches_spans2d_across_modes_slices_and_tails() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        for mode in [0u32, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27] {
            for bpe in [1usize, 2, 4, 8, 16] {
                let Some(p) = console(mode, bpe) else { continue };
                if p.bd != 1 {
                    continue;
                }
                for &(w, h, slice) in &[
                    (1usize, 1usize, 0usize),
                    (7, 5, 3),
                    (p.bw + 3, p.bh + 5, 5),
                    ((p.bw * 2).saturating_sub(1).max(1), (p.bh * 2).saturating_sub(3).max(1), 7),
                ] {
                    let wp = w + 11;
                    let pitch = (w * bpe + 19).next_multiple_of(4);
                    let tiled_len = wp.div_ceil(p.bw) * h.div_ceil(p.bh) * p.block_bytes();
                    let src_tiled: Vec<u8> = (0..tiled_len).map(|_| next()).collect();
                    let mut fast_lin = vec![0xAAu8; h * pitch];
                    let mut ref_lin = vec![0xAAu8; h * pitch];
                    detile2d(p, wp, w, h, slice, &src_tiled, &mut fast_lin, pitch);
                    spans2d(p, wp, w, h, slice, |x, y, off, n| {
                        ref_lin[y * pitch + x * bpe..][..n].copy_from_slice(&src_tiled[off..off + n]);
                    });
                    assert_eq!(fast_lin, ref_lin, "detile2d mode {mode} bpe {bpe} {w}x{h} slice {slice}");

                    let mut fast_tiled = vec![0x55u8; tiled_len];
                    let mut ref_tiled = vec![0x55u8; tiled_len];
                    tile2d(p, wp, w, h, slice, &fast_lin, pitch, &mut fast_tiled);
                    spans2d(p, wp, w, h, slice, |x, y, off, n| {
                        ref_tiled[off..off + n].copy_from_slice(&fast_lin[y * pitch + x * bpe..][..n]);
                    });
                    assert_eq!(fast_tiled, ref_tiled, "tile2d mode {mode} bpe {bpe} {w}x{h} slice {slice}");
                }
            }
        }
    }
}
