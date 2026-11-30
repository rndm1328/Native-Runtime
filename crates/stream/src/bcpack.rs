//! BCPack: the console's lossless packing of BC1 and BC3-BC7 block streams, decoded on the
//! processor. Written new for the PC from a study of the old layer's decoder (plan rule 1(b)).
//!
//! A stream has no header. It is 12 or 16 lanes of rANS-coded fragments (a header byte,
//! a length of one or two bytes, a payload) with 128 fixed models; each round every lane steps
//! once and the lanes then take at most 8 input bytes between them, in lane order. The lanes'
//! symbols make one record per block: two references (to one of the last 256 blocks, or to a
//! per-format dictionary that stands for blocks before the first) and residuals of the
//! endpoints and indices against them. The models, rank tables, BC7 control words and
//! dictionaries are the format's constants: data in `sites_dir()\stream.bcpack.bin`.

use std::fmt;
use std::hint::select_unpredictable;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICT: usize = 255;
/// rANS: a lane decodes while its state is above this and reads while below.
const LOW: u32 = 1 << 24;
const ROUND_BYTES: u32 = 8;

pub const TABLES_SIZE: usize =
    MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64 + 512 * 2 + DICT * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// One static model. Model 16g+s has g+2 buckets; bucket 0 is symbol 0 alone, bucket b > 0
/// holds 2^(b-1) symbols of one frequency. Slots tile 0..65536.
#[derive(Clone, Copy)]
struct Model {
    /// Each bucket's first slot; 65536 from the first unused bucket on.
    start: [u32; 16],
    /// The bucket of each 256-slot window's first slot.
    window: [u8; 256],
    /// Per bucket, what a decode needs: its first coded slot, its frequency, ceil(2^32 / that)
    /// (exact division of offsets below 2^16) and its first symbol. Bucket 0 is symbol 0
    /// owning slots 1 .. f0 - 1 (slot 0 is never coded), so its entries are 1, f0 - 1, 0, 0.
    /// (Sized 16 so a bucket number masked to 4 bits needs no bounds check.)
    cbase: [u32; 16],
    cfreq: [u32; 16],
    crecip: [u64; 16],
    sbase: [u32; 16],
}

#[derive(Clone, Copy, Default)]
struct Plain {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset R0 R1 G0 G1 B0 B1 A0 A1, left-aligned to 16 bits.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

pub struct Tables {
    models: Box<[Model; MODELS]>,
    rank1: [u8; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<Plain>,
    bc3: Vec<Plain>,
    bc4: Vec<Plain>,
    bc5: Vec<Plain>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
    /// For the wide step, per model and 256-slot window: the window's first bucket, and the
    /// next bucket's start << 8.
    wtab: Vec<u32>,
    /// Per model and bucket: its first coded slot, and its frequency << 16.
    btab: Vec<u32>,
}

struct Rd<'a>(&'a [u8]);

impl Rd<'_> {
    fn b<const N: usize>(&mut self) -> [u8; N] {
        let (h, t) = self.0.split_at(N);
        self.0 = t;
        h.try_into().unwrap()
    }
    fn u8(&mut self) -> u8 {
        self.b::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.b())
    }
}

static LOADED: OnceLock<Result<Tables, String>> = OnceLock::new();

impl Tables {
    /// The format's tables from the sites folder, read once.
    pub fn get() -> Result<&'static Tables, String> {
        LOADED
            .get_or_init(|| {
                let path = host::paths::sites_dir().join("stream.bcpack.bin");
                let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                Tables::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// The file: 128 x 9 u16 bucket frequencies; rank tables (BC1 256, BC3 alpha 64 and
    /// colour 256, BC4 64, BC5 64 bytes); 512 u16 BC7 control words; then 255 dictionary
    /// entries per format: BC1 6 + 16 bytes, BC3 8 + 32, BC4 2 + 16, BC5 4 + 32, BC6H (u8,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8 index widths, u16, 31 i16).
    /// Little-endian, packed.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Rd(bytes);
        let blank = Model { start: [0; 16], window: [0; 256], cbase: [0; 16], cfreq: [0; 16], crecip: [0; 16], sbase: [0; 16] };
        let mut models = Box::new([blank; MODELS]);
        for (m, md) in models.iter_mut().enumerate() {
            let mut freq = [0u32; BUCKETS];
            for f in &mut freq {
                *f = u32::from(r.u16());
            }
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                md.start[b] = at;
                if b == 0 {
                    (md.cbase[0], md.cfreq[0]) = (1, freq[0] - 1);
                } else {
                    md.cbase[b] = at;
                    md.cfreq[b] = freq[b];
                    md.crecip[b] = (1u64 << 32).div_ceil(u64::from(freq[b]));
                    md.sbase[b] = 1 << (b - 1);
                }
                at += freq[b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            md.start[used..].fill(1 << 16);
            for (w, b) in md.window.iter_mut().enumerate() {
                *b = md.start[1..].iter().filter(|&&s| s <= (w as u32) << 8).count() as u8;
            }
        }
        let mut wtab = vec![0u32; MODELS * 256];
        let mut btab = vec![0u32; MODELS * 16];
        for (m, md) in models.iter().enumerate() {
            for w in 0..256 {
                let b = usize::from(md.window[w]);
                wtab[m * 256 + w] = b as u32 | md.start[b + 1] << 8;
            }
            for b in 0..BUCKETS {
                btab[m * 16 + b] = md.cbase[b] | md.cfreq[b] << 16;
            }
        }
        let rank1 = r.b();
        let rank3a = r.b();
        let rank3c = r.b();
        let rank4 = r.b();
        let rank5 = r.b();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ne: usize, ni: usize| -> Vec<Plain> {
            (0..DICT)
                .map(|_| {
                    let mut p = Plain::default();
                    p.ep[..ne].iter_mut().for_each(|v| *v = r.u8());
                    p.ix[..ni].iter_mut().for_each(|v| *v = r.u8());
                    p
                })
                .collect()
        };
        let (bc1, bc3, bc4, bc5) = (plain(6, 16), plain(8, 32), plain(2, 16), plain(4, 32));
        let bc6 = (0..DICT)
            .map(|_| {
                r.u8(); // the endpoint entry's own mode byte: not used in decoding
                let mut ep = Bc6Ep::default();
                ep.e.iter_mut().flatten().for_each(|v| *v = r.u16());
                let mut ix = Bc6Ix { mode: r.u8(), ..Default::default() };
                ix.ix.iter_mut().for_each(|v| *v = r.u16() as i16);
                (ep, ix)
            })
            .collect();
        let bc7 = (0..DICT)
            .map(|_| {
                let mut ep = Bc7Ep { ctrl: r.u16(), ..Default::default() };
                ep.rows.iter_mut().flatten().for_each(|v| *v = r.u16());
                let mut ix = Bc7Ix { bits: [r.u8(), r.u8()], ..Default::default() };
                r.u16(); // the widths again: not used
                ix.ix.iter_mut().flatten().take(31).for_each(|v| *v = r.u16() as i16);
                (ep, ix)
            })
            .collect();
        Ok(Tables { models, rank1, rank3a, rank3c, rank4, rank5, ctrl7, bc1, bc3, bc4, bc5, bc6, bc7, wtab, btab })
    }
}

/// Lane widths (symbol bits - 1 at the full alphabet) and symbols per lane per block.
fn layout(bc: u8) -> Option<(&'static [u8], usize, usize)> {
    Some(match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1, 8),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, 16),
        7 => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
        _ => return None,
    })
}

/// Unpacks `src`, a stream of BC format `bc` (1, 3-7), into `dst`, whose length is the block
/// count. Bytes after the last one the lanes need are ignored; a stream that runs out is an
/// error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    decode_with(bc, src, dst, t, wide::available())
}

/// `decode` with the lanes' payload step wide (8 lanes an instruction) or one lane at a time.
fn decode_with(bc: u8, src: &[u8], dst: &mut [u8], t: &Tables, wide: bool) -> Result<(), Error> {
    let Some((widths, per, block)) = layout(bc) else {
        return Err(Error("unsupported BC format"));
    };
    if dst.is_empty() || dst.len() % block != 0 {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let blocks = dst.len() / block;
    let stride = widths.len() * per;
    let mut records = vec![0u8; blocks * stride];
    if wide {
        lanes::<true>(t, widths, per, blocks, &mut Slice(src, 0), &mut records)?;
    } else {
        lanes::<false>(t, widths, per, blocks, &mut Slice(src, 0), &mut records)?;
    }
    let recs = records.chunks_exact(stride);
    let out = dst.chunks_exact_mut(block);
    match bc {
        1 => plain(recs, out, &t.bc1, &W1, |s, v| {
            for (k, b) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
                v.ep[k] = zz(s[2 + k], b);
            }
            quads(&t.rank1, &s[8..12], &mut v.ix);
        }),
        3 => plain(recs, out, &t.bc3, &W3, |s, v| {
            v.ep = [zz(s[14], 5), zz(s[16], 6), zz(s[18], 5), zz(s[15], 5), zz(s[17], 6), zz(s[19], 5), zz(s[4], 8), zz(s[5], 8)];
            pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
            quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
        }),
        4 => plain(recs, out, &t.bc4, &W4, |s, v| {
            v.ep[0] = zz(s[2], 8);
            v.ep[1] = zz(s[3], 8);
            pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
        }),
        5 => plain(recs, out, &t.bc5, &W5, |s, v| {
            for k in 0..4 {
                v.ep[k] = zz(s[4 + k], 8);
            }
            pairs(&t.rank5, &s[8..24], &mut v.ix);
        }),
        6 => bc6(recs, out, &t.bc6),
        _ => bc7(recs, out, t),
    }
}

// The lanes.

/// Where the lanes' bytes come from; generic so tests can feed lanes by name.
trait Source {
    fn next(&mut self, lane: usize) -> Option<u8>;
    /// The next 8 bytes at once, when there are 8: the round's most.
    fn peek8(&self) -> Option<u64> {
        None
    }
    fn advance(&mut self, _: u32) {}
}

struct Slice<'a>(&'a [u8], usize);

impl Source for Slice<'_> {
    #[inline(always)]
    fn next(&mut self, _: usize) -> Option<u8> {
        let b = self.0.get(self.1).copied();
        self.1 += 1;
        b
    }
    #[inline(always)]
    fn peek8(&self) -> Option<u64> {
        let b = self.0.get(self.1..self.1 + 8)?;
        Some(u64::from_le_bytes(b.try_into().unwrap()))
    }
    #[inline(always)]
    fn advance(&mut self, k: u32) {
        self.1 += k as usize;
    }
}

/// All lanes as arrays, their flags as bit masks over lanes (bit j is lane j). Latch slot 16
/// takes the writes that have no lane, so the schedule has no branch on how many take a byte.
struct Lanes {
    x: [u32; 16],
    left: [u32; 16],
    /// (Words, so the wide step loads them as they are.)
    model: [u32; 16],
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: [u8; 16],
    width: [u8; 16],
    latch: [u32; 17],
    out: [u32; 16],
    /// The symbol each lane gave for the block position being filled.
    stage: [u8; 16],
    long: u16,
    reset: u16,
    payload: u16,
    has_latch: u16,
    has_out: u16,
    need: u16,
    stalled: u16,
}

impl Lanes {
    /// A lane outside its payload takes its latched header or length byte.
    fn header(&mut self, j: usize) {
        let bit = 1u16 << j;
        if self.has_latch & bit == 0 {
            return;
        }
        let b = self.latch[j] as u8;
        self.has_latch &= !bit;
        self.need |= bit;
        match self.phase[j] {
            0 => {
                // The top two bits shrink the alphabet.
                self.model[j] = u32::from((self.width[j] - (b >> 6)) * 16 + (b & 15));
                self.reset = (self.reset & !bit) | if b & 0x10 != 0 { bit } else { 0 };
                self.long = (self.long & !bit) | if b & 0x20 != 0 { bit } else { 0 };
                self.left[j] = 0;
                self.phase[j] = 1;
            }
            1 if self.long & bit != 0 => {
                self.left[j] = u32::from(b);
                self.phase[j] = 2;
            }
            1 => {
                self.left[j] = u32::from(b) + 1;
                self.phase[j] = 3;
                self.payload |= bit;
            }
            _ => {
                self.left[j] = (u32::from(b) << 8 | self.left[j]) + 257;
                self.phase[j] = 3;
                self.payload |= bit;
            }
        }
    }

    /// One step of every payload lane in `go`, with no branch on the lanes' data: a lane reads
    /// its latched byte if its state is below 2^24, then decodes a symbol if its state is above.
    /// Lanes outside `go` keep their state (every select falls back to it).
    #[inline(always)]
    fn payload(&mut self, go: u16, n: usize, t: &Tables) {
        let (mut read_m, mut dec_m, mut need_m, mut end_m) = (0u16, 0u16, 0u16, 0u16);
        for j in 0..n {
            let a = go >> j & 1 != 0;
            let latched = self.has_latch >> j & 1 != 0;
            let x0 = self.x[j];
            let read = a & latched & (x0 < LOW);
            let x1 = select_unpredictable(read, x0 << 8 | self.latch[j], x0);
            let left = self.left[j].wrapping_sub(u32::from(read));
            let dec = a & (x1 > LOW);
            let m = &t.models[(self.model[j] & 127) as usize];
            let slot = x1 & 0xffff;
            let mut b = usize::from(m.window[(slot >> 8) as usize] & 15);
            while m.start[(b + 1) & 15] <= slot {
                b = (b + 1) & 15;
            }
            // Bucket 0's entries make it symbol 0 owning slots 1.. (slot 0 wraps, as coded).
            let off = slot.wrapping_sub(m.cbase[b]);
            let q = ((u64::from(off) * m.crecip[b]) >> 32) as u32;
            let f = m.cfreq[b];
            let xd = (x1 >> 16).wrapping_mul(f).wrapping_add(off.wrapping_sub(q.wrapping_mul(f)));
            self.out[j] = select_unpredictable(dec, m.sbase[b] + q, self.out[j]);
            // A fragment that ends keeps the state from before this step's byte.
            self.x[j] = select_unpredictable(dec, xd, select_unpredictable(a & (left != 0), x1, x0));
            self.left[j] = left;
            read_m |= u16::from(read) << j;
            dec_m |= u16::from(dec) << j;
            need_m |= u16::from(a & (left != 0) & (!latched | read)) << j;
            end_m |= u16::from(a & !dec & (left == 0)) << j;
        }
        self.settle(go, read_m, dec_m, need_m, end_m);
    }

    /// The masks of a payload step, and the lanes whose fragment ended.
    #[inline(always)]
    fn settle(&mut self, go: u16, read_m: u16, dec_m: u16, need_m: u16, mut end_m: u16) {
        self.has_latch &= !read_m;
        self.has_out |= dec_m;
        self.need = (self.need & !go) | need_m;
        while end_m != 0 {
            let j = end_m.trailing_zeros() as usize;
            let bit = 1u16 << j;
            end_m &= end_m - 1;
            self.phase[j] = 0;
            self.payload &= !bit;
            if self.has_latch & bit == 0 {
                self.need |= bit;
            }
            if self.reset & bit != 0 {
                self.x[j] = 0;
            }
        }
    }
}

/// Decodes `per` symbols a block on every lane into `records` (lane j's symbols of block i at
/// `i * stride + j * per`). Each round every lane not stalled steps once; then the lanes that
/// need a byte and are not holding a symbol for the next block position take one each, in
/// lane order, at most 8 between them; a lane past the eighth taker that needs one stalls.
fn lanes<const WIDE: bool>(t: &Tables, widths: &[u8], per: usize, blocks: usize, src: &mut impl Source, records: &mut [u8]) -> Result<(), Error> {
    let n = widths.len();
    let mut l = Lanes {
        x: [0; 16],
        left: [0; 16],
        model: [0; 16],
        phase: [0; 16],
        width: [0; 16],
        latch: [0; 17],
        out: [0; 16],
        stage: [0; 16],
        long: 0,
        reset: 0,
        payload: 0,
        has_latch: 0,
        has_out: 0,
        need: 0,
        stalled: 0,
    };
    l.width[..n].copy_from_slice(widths);
    let full = ((1u32 << n) - 1) as u16;
    l.need = full;
    let stride = n * per;
    let (mut pos, mut done, mut idle, mut at) = (0usize, 0u16, 0u32, 0usize);
    let mut exhausted = false;
    while pos < blocks * per {
        // Steps use only bytes latched in earlier rounds, so lanes step in any order.
        let go = full & !l.stalled;
        let pay = go & l.payload;
        let mut slow = go & !l.payload;
        while slow != 0 {
            let j = slow.trailing_zeros() as usize;
            slow &= slow - 1;
            l.header(j);
        }
        if WIDE {
            wide::payload(&mut l, pay, t);
        } else {
            l.payload(pay, n, t);
        }
        let waiting = l.has_out & done;
        let want = l.need & !waiting;
        let mut taken = 0u32;
        let mut after = 0u16;
        if let Some(w8) = src.peek8() {
            let mut w = want;
            for i in 0..8 {
                l.latch[(w.trailing_zeros() as usize).min(16)] = (w8 >> (8 * i)) as u8 as u32;
                w &= w.wrapping_sub(1);
            }
            let got = want ^ w;
            taken = got.count_ones();
            l.has_latch |= got;
            src.advance(taken);
            if taken == ROUND_BYTES {
                after = full & !((2u32 << (15 - got.leading_zeros())) - 1) as u16;
            }
        } else {
            let mut w = want;
            while w != 0 && !exhausted {
                let j = w.trailing_zeros() as usize;
                w &= w - 1;
                match src.next(j) {
                    Some(b) => {
                        l.latch[j] = u32::from(b);
                        l.has_latch |= 1 << j;
                        taken += 1;
                        if taken == ROUND_BYTES {
                            after = full & !((2u32 << j) - 1) as u16;
                            break;
                        }
                    }
                    None => exhausted = true,
                }
            }
        }
        l.stalled = (l.need & after) | waiting;
        let give = l.has_out & !l.stalled;
        for j in 0..n {
            l.stage[j] = if give >> j & 1 != 0 { l.out[j] as u8 } else { l.stage[j] };
        }
        l.has_out &= !give;
        done |= give;
        let mut moved = give != 0;
        if done == full {
            for j in 0..n {
                records[at + j * per] = l.stage[j];
            }
            pos += 1;
            at += if pos % per == 0 { stride - per + 1 } else { 1 };
            done = 0;
            moved = true;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

/// The payload step 8 lanes at a time with AVX2: the same arithmetic as `Lanes::payload`.
mod wide {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(super) fn payload(_: &mut Lanes, _: u16, _: &Tables) {
        unreachable!("the wide step is chosen only where AVX2 is")
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) fn payload(l: &mut Lanes, go: u16, t: &Tables) {
        // SAFETY: chosen only after `available` found AVX2.
        unsafe { payload_avx2(l, go, t) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn payload_avx2(l: &mut Lanes, go: u16, t: &Tables) {
        let sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let lanes_of = |m: u16, h: usize| {
            let v = _mm256_set1_epi32(i32::from((m >> (8 * h)) as u8));
            _mm256_cmpeq_epi32(_mm256_and_si256(v, sel), sel)
        };
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi32(-1);
        let mask_of = |v: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u16;
        let (mut read_m, mut dec_m, mut need_m, mut end_m) = (0u16, 0u16, 0u16, 0u16);
        for h in 0..2 {
            let o = 8 * h;
            let a = lanes_of(go, h);
            let latched = lanes_of(l.has_latch, h);
            // SAFETY: every array has 16 words (latch 17), so o..o + 8 is inside each.
            let (x0, left0, lat, model, out0) = unsafe {
                (
                    _mm256_loadu_si256(l.x.as_ptr().add(o).cast()),
                    _mm256_loadu_si256(l.left.as_ptr().add(o).cast()),
                    _mm256_loadu_si256(l.latch.as_ptr().add(o).cast()),
                    _mm256_and_si256(_mm256_loadu_si256(l.model.as_ptr().add(o).cast()), _mm256_set1_epi32(127)),
                    _mm256_loadu_si256(l.out.as_ptr().add(o).cast()),
                )
            };
            let read = _mm256_and_si256(_mm256_and_si256(a, latched), _mm256_cmpeq_epi32(_mm256_srli_epi32(x0, 24), zero));
            let x1 = _mm256_blendv_epi8(x0, _mm256_or_si256(_mm256_slli_epi32(x0, 8), lat), read);
            let left = _mm256_add_epi32(left0, read);
            // Above 2^24: at or past it, and not equal to it.
            let high = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32(x1, 24), zero), ones);
            let dec = _mm256_and_si256(a, _mm256_andnot_si256(_mm256_cmpeq_epi32(x1, _mm256_set1_epi32(LOW as i32)), high));
            let slot = _mm256_and_si256(x1, _mm256_set1_epi32(0xffff));
            // SAFETY: model < 128 and the window < 256 index inside wtab's 128 * 256 words.
            let wv = unsafe {
                _mm256_i32gather_epi32::<4>(t.wtab.as_ptr().cast(), _mm256_add_epi32(_mm256_slli_epi32(model, 8), _mm256_srli_epi32(slot, 8)))
            };
            let mut b = _mm256_and_si256(wv, _mm256_set1_epi32(15));
            let over = _mm256_and_si256(dec, _mm256_cmpgt_epi32(_mm256_add_epi32(slot, _mm256_set1_epi32(1)), _mm256_srli_epi32(wv, 8)));
            let om = mask_of(over);
            if om != 0 {
                // A window that holds a later bucket's start (a decode in about 160): walk on.
                let (mut bb, mut ss, mut mm) = ([0u32; 8], [0u32; 8], [0u32; 8]);
                // SAFETY: 8-word stores into local arrays.
                unsafe {
                    _mm256_storeu_si256(bb.as_mut_ptr().cast(), b);
                    _mm256_storeu_si256(ss.as_mut_ptr().cast(), slot);
                    _mm256_storeu_si256(mm.as_mut_ptr().cast(), model);
                }
                for k in 0..8 {
                    if om >> k & 1 != 0 {
                        let md = &t.models[mm[k] as usize];
                        while md.start[bb[k] as usize + 1] <= ss[k] {
                            bb[k] += 1;
                        }
                    }
                }
                // SAFETY: an 8-word load of a local array.
                b = unsafe { _mm256_loadu_si256(bb.as_ptr().cast()) };
            }
            // SAFETY: model < 128 and b < 16 index inside btab's 128 * 16 words.
            let rec = unsafe { _mm256_i32gather_epi32::<4>(t.btab.as_ptr().cast(), _mm256_add_epi32(_mm256_slli_epi32(model, 4), b)) };
            let f = _mm256_srli_epi32(rec, 16);
            let off = _mm256_sub_epi32(slot, _mm256_and_si256(rec, _mm256_set1_epi32(0xffff)));
            // floor(off / f) for b > 0, where off and f are below 2^16: the correctly rounded f32
            // quotient lies within (off / f) 2^-24 < 1 / f of the true one, so it truncates
            // exactly. Bucket 0's quotient is 0.
            let q = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(off), _mm256_cvtepi32_ps(f)));
            let q = _mm256_andnot_si256(_mm256_cmpeq_epi32(b, zero), q);
            let sym = _mm256_add_epi32(_mm256_srli_epi32(_mm256_sllv_epi32(_mm256_set1_epi32(1), b), 1), q);
            let rem = _mm256_sub_epi32(off, _mm256_mullo_epi32(q, f));
            let xd = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(x1, 16), f), rem);
            let more = _mm256_andnot_si256(_mm256_cmpeq_epi32(left, zero), a);
            // A fragment that ends keeps the state from before this step's byte.
            let xn = _mm256_blendv_epi8(_mm256_blendv_epi8(x0, x1, more), xd, dec);
            let outn = _mm256_blendv_epi8(out0, sym, dec);
            // SAFETY: as for the loads.
            unsafe {
                _mm256_storeu_si256(l.x.as_mut_ptr().add(o).cast(), xn);
                _mm256_storeu_si256(l.left.as_mut_ptr().add(o).cast(), left);
                _mm256_storeu_si256(l.out.as_mut_ptr().add(o).cast(), outn);
            }
            read_m |= mask_of(read) << o;
            dec_m |= mask_of(dec) << o;
            need_m |= mask_of(_mm256_and_si256(more, _mm256_or_si256(_mm256_andnot_si256(latched, ones), read))) << o;
            end_m |= mask_of(_mm256_andnot_si256(dec, _mm256_and_si256(a, _mm256_cmpeq_epi32(left, zero)))) << o;
        }
        l.settle(go, read_m, dec_m, need_m, end_m);
    }
}

// The blocks.

/// A record's endpoint and index references.
#[inline(always)]
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired { (interleave(s[0], s[1]), interleave(s[2], s[3])) } else { (s[0], s[1]) };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
#[inline(always)]
fn interleave(a: u8, b: u8) -> u8 {
    spread4(a) | spread4(b) << 1
}

#[inline(always)]
fn spread4(v: u8) -> u8 {
    (v & 1) | (v & 2) << 1 | (v & 4) << 2 | (v & 8) << 3
}

/// Block i's reference r: 0 none, else r blocks back, and before the first block the dictionary.
#[inline(always)]
fn pick<'a, T>(i: usize, r: usize, history: &'a [T], dict: &'a [T], zero: &'a T) -> &'a T {
    if r == 0 {
        zero
    } else if r <= i {
        &history[(i - r) % HISTORY]
    } else {
        &dict[r - i - 1]
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
#[inline(always)]
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// Element widths of the plain formats: endpoints, indices.
struct Widths {
    ep: [u8; 8],
    ix: [u8; 32],
    /// References as two 4-bit lanes each (the 16-byte formats) or one byte.
    paired: bool,
}

const fn widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

const W1: Widths = widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
const W3: Widths = widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
const W4: Widths = widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
const W5: Widths = widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

fn plain<'a>(
    recs: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dict: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8], &mut Plain),
) -> Result<(), Error> {
    let mut history = [Plain::default(); HISTORY];
    let zero = Plain::default();
    for (i, (s, block)) in recs.zip(out).enumerate() {
        let (er, ir) = references(s, w.paired);
        let er = pick(i, er, &history, dict, &zero).ep;
        let ir = pick(i, ir, &history, dict, &zero).ix;
        let mut v = Plain::default();
        residual(s, &mut v);
        for k in 0..8 {
            v.ep[k] = v.ep[k].wrapping_add(er[k]) & ((1u16 << w.ep[k]) - 1) as u8;
        }
        for k in 0..32 {
            v.ix[k] = v.ix[k].wrapping_add(ir[k]) & ((1u8 << w.ix[k]) - 1);
        }
        history[i % HISTORY] = v;
        match block.len() {
            8 if w.ep[2] != 0 => bc1_color(&v.ep, &v.ix[..16], block),
            8 => bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], block),
            _ if w.ep[6] != 0 => {
                bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut block[..8]);
                bc1_color(&v.ep, &v.ix[16..], &mut block[8..]);
            }
            _ => {
                bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut block[..8]);
                bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut block[8..]);
            }
        }
    }
    Ok(())
}

/// 2-bit index residuals: a symbol per 2x2 quad.
fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        ix[base] = v & 3;
        ix[base + 1] = v >> 2 & 3;
        ix[base + 4] = v >> 4 & 3;
        ix[base + 5] = v >> 6 & 3;
    }
}

/// 3-bit index residuals: a symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

/// Indices along the endpoint line to BC1 and BC4 codes.
const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let mut bits = 0u32;
    for p in 0..16 {
        bits |= BC1_CODE[usize::from(ix[p] & 3)] << (2 * p);
    }
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// A BC4 half; endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let mut v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8;
    for p in 0..16 {
        v |= BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p);
    }
    out[..8].copy_from_slice(&v.to_le_bytes());
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
#[inline(always)]
fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| (v & 1) | (v >> 1 & 2) | (v >> 2 & 4) | (v >> 3 & 8);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first {
        [odd, even]
    } else {
        [even, odd]
    }
}

/// An index residual plus its reference, each left-aligned to 16 bits at its own width, back
/// to `bits` bits, signed.
#[inline(always)]
fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| if b == 0 || b > 16 { 0 } else { (v as u16) << (16 - b) };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 {
        0
    } else {
        sum >> (16 - bits)
    }
}

/// A little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

// BC7: the format's public tables (anchor indices, bits per mode).

const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2, 15, 15,
    6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15, 8, 15, 3, 5, 6, 10,
    8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8, 15, 3,
    15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];
/// Endpoint bits of R G B A per mode, before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [[4, 4, 4, 0], [6, 6, 6, 0], [5, 5, 5, 0], [7, 7, 7, 0], [5, 5, 5, 6], [7, 7, 7, 8], [7, 7, 7, 7], [5, 5, 5, 5]];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [[3, 0], [3, 0], [2, 0], [2, 0], [3, 2], [2, 2], [4, 0], [2, 0]];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Only modes 4 and 5 have a rotation field.
fn rotation(ctrl: u16) -> usize {
    if matches!(ctrl & 7, 4 | 5) {
        usize::from(ctrl >> 3 & 3)
    } else {
        0
    }
}

/// Channel precisions: the p-bit counts as red's lowest bit; rotation swaps alpha with the
/// rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, rotation(ctrl));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

fn bc7<'a>(recs: impl Iterator<Item = &'a [u8]>, out: impl Iterator<Item = &'a mut [u8]>, t: &Tables) -> Result<(), Error> {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    for (i, (s, block)) in recs.zip(out).enumerate() {
        let (er, ir) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let a = |v: u8| if three { 0 } else { v };
        let b3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], a(s[10]), a(s[11])],
            [s[12], s[13], s[14], s[15], s[16], s[17], a(s[18]), a(s[19])],
            [s[20], s[21], b3(s[10]), b3(s[11]), b3(s[18]), b3(s[19]), 0, 0],
        ];
        let r = &pick(i, er, &history, &t.bc7, &zero).0;
        let mut ep = Bc7Ep { ctrl, ..Default::default() };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = u32::from(prec[c / 2]);
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for row in 0..subsets {
                let v = stored[row][c];
                let res = (u16::from(v >> 1) ^ if v & 1 != 0 { 0xffff } else { 0 }) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(res);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ir, &history, &t.bc7, &zero).1;
        let mut ix = Bc7Ix { bits, ..Default::default() };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            for (k, o) in offsets.into_iter().enumerate() {
                for b in 0..2 {
                    let pair = nibbles(s[o + b], k < 3);
                    for h in 0..2 {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add_index(pair[h], bits[set], rx.ix[set][p], rx.bits[set]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        bc7_pack(&ep, &ix, prec, block);
    }
    Ok(())
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - u32::from(p)));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    if mode == 1 {
        for row in 0..subsets {
            w.put(field(row, 0, prec[0]) & 1, 1);
        }
    } else if pbits(mode) {
        for e in 0..ends {
            w.put(field(e / 2, e % 2, prec[0]) & 1, 1);
        }
    }
    let anchors: &[u8] = match subsets {
        2 => &[0, ANCHOR2[part]],
        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
        _ => &[0],
    };
    let mut indices = |set: usize| {
        let bits = u32::from(ix.bits[set]);
        for (p, &v) in ix.ix[set].iter().enumerate() {
            w.put(u64::from(v as u16), bits - u32::from(anchors.contains(&(p as u8))));
        }
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

// BC6H: the format's public mode layouts, with the console packer's order for the high base
// bits of modes 13 and 14 (ascending).

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] =
    [(0, 0), (0, 2), (1, 2), (2, 5), (6, 5), (10, 5), (14, 5), (18, 5), (22, 5), (26, 5), (30, 5), (3, 5), (7, 5), (11, 5), (15, 5)];

/// A run of the header: `len` bits of channel `ch` (0-2; 3 is the partition) of endpoint
/// `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[r(G,2,4,1), r(B,2,4,1), r(B,3,4,1), r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,5), r(G,3,4,1), r(G,2,0,4), r(G,1,0,5),
      r(B,3,0,1), r(G,3,0,4), r(B,1,0,5), r(B,3,1,1), r(B,2,0,4), r(R,2,0,5), r(B,3,2,1), r(R,3,0,5), r(B,3,3,1), D],
    &[r(G,2,5,1), r(G,3,4,1), r(G,3,5,1), r(R,0,0,7), r(B,3,0,1), r(B,3,1,1), r(B,2,4,1), r(G,0,0,7), r(B,2,5,1), r(B,3,2,1),
      r(G,2,4,1), r(B,0,0,7), r(B,3,3,1), r(B,3,5,1), r(B,3,4,1), r(R,1,0,6), r(G,2,0,4), r(G,1,0,6), r(G,3,0,4), r(B,1,0,6),
      r(B,2,0,4), r(R,2,0,6), r(R,3,0,6), D],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,5), r(R,0,10,1), r(G,2,0,4), r(G,1,0,4), r(G,0,10,1), r(B,3,0,1), r(G,3,0,4),
      r(B,1,0,4), r(B,0,10,1), r(B,3,1,1), r(B,2,0,4), r(R,2,0,5), r(B,3,2,1), r(R,3,0,5), r(B,3,3,1), D],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,4), r(R,0,10,1), r(G,3,4,1), r(G,2,0,4), r(G,1,0,5), r(G,0,10,1), r(G,3,0,4),
      r(B,1,0,4), r(B,0,10,1), r(B,3,1,1), r(B,2,0,4), r(R,2,0,4), r(B,3,0,1), r(B,3,2,1), r(R,3,0,4), r(G,2,4,1), r(B,3,3,1), D],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,4), r(R,0,10,1), r(B,2,4,1), r(G,2,0,4), r(G,1,0,4), r(G,0,10,1), r(B,3,0,1),
      r(G,3,0,4), r(B,1,0,5), r(B,0,10,1), r(B,2,0,4), r(R,2,0,4), r(B,3,1,1), r(B,3,2,1), r(R,3,0,4), r(B,3,4,1), r(B,3,3,1), D],
    &[r(R,0,0,9), r(B,2,4,1), r(G,0,0,9), r(G,2,4,1), r(B,0,0,9), r(B,3,4,1), r(R,1,0,5), r(G,3,4,1), r(G,2,0,4), r(G,1,0,5),
      r(B,3,0,1), r(G,3,0,4), r(B,1,0,5), r(B,3,1,1), r(B,2,0,4), r(R,2,0,5), r(B,3,2,1), r(R,3,0,5), r(B,3,3,1), D],
    &[r(R,0,0,8), r(G,3,4,1), r(B,2,4,1), r(G,0,0,8), r(B,3,2,1), r(G,2,4,1), r(B,0,0,8), r(B,3,3,1), r(B,3,4,1), r(R,1,0,6),
      r(G,2,0,4), r(G,1,0,5), r(B,3,0,1), r(G,3,0,4), r(B,1,0,5), r(B,3,1,1), r(B,2,0,4), r(R,2,0,6), r(R,3,0,6), D],
    &[r(R,0,0,8), r(B,3,0,1), r(B,2,4,1), r(G,0,0,8), r(G,2,5,1), r(G,2,4,1), r(B,0,0,8), r(G,3,5,1), r(B,3,4,1), r(R,1,0,5),
      r(G,3,4,1), r(G,2,0,4), r(G,1,0,6), r(G,3,0,4), r(B,1,0,5), r(B,3,1,1), r(B,2,0,4), r(R,2,0,5), r(B,3,2,1), r(R,3,0,5),
      r(B,3,3,1), D],
    &[r(R,0,0,8), r(B,3,1,1), r(B,2,4,1), r(G,0,0,8), r(B,2,5,1), r(G,2,4,1), r(B,0,0,8), r(B,3,5,1), r(B,3,4,1), r(R,1,0,5),
      r(G,3,4,1), r(G,2,0,4), r(G,1,0,5), r(B,3,0,1), r(G,3,0,4), r(B,1,0,6), r(B,2,0,4), r(R,2,0,5), r(B,3,2,1), r(R,3,0,5),
      r(B,3,3,1), D],
    &[r(R,0,0,6), r(G,3,4,1), r(B,3,0,1), r(B,3,1,1), r(B,2,4,1), r(G,0,0,6), r(G,2,5,1), r(B,2,5,1), r(B,3,2,1), r(G,2,4,1),
      r(B,0,0,6), r(G,3,5,1), r(B,3,3,1), r(B,3,5,1), r(B,3,4,1), r(R,1,0,6), r(G,2,0,4), r(G,1,0,6), r(G,3,0,4), r(B,1,0,6),
      r(B,2,0,4), r(R,2,0,6), r(R,3,0,6), D],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,10), r(G,1,0,10), r(B,1,0,10)],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,9), r(R,0,10,1), r(G,1,0,9), r(G,0,10,1), r(B,1,0,9), r(B,0,10,1)],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,8), r(R,0,10,2), r(G,1,0,8), r(G,0,10,2), r(B,1,0,8), r(B,0,10,2)],
    &[r(R,0,0,10), r(G,0,0,10), r(B,0,0,10), r(R,1,0,4), r(R,0,10,6), r(G,1,0,4), r(G,0,10,6), r(B,1,0,4), r(B,0,10,6)],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn bc6<'a>(recs: impl Iterator<Item = &'a [u8]>, out: impl Iterator<Item = &'a mut [u8]>, dict: &[(Bc6Ep, Bc6Ix)]) -> Result<(), Error> {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (Bc6Ep::default(), Bc6Ix { mode: 11, ..Default::default() });
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    // Two 8-bit symbols, the first on the even bits.
    let wide = |a: u8, b: u8| {
        let s = |v: u8| {
            let mut v = u16::from(v);
            v = (v | v << 4) & 0x0f0f;
            v = (v | v << 2) & 0x3333;
            (v | v << 1) & 0x5555
        };
        s(a) | s(b) << 1
    };
    for (i, (s, block)) in recs.zip(out).enumerate() {
        let (er, ir) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            ([s[16], s[18], s[20]].map(|v| z(v.into())), [s[17], s[19], s[21]].map(|v| z(v.into())))
        } else {
            (e0, e1)
        };
        let r = &pick(i, er, &history, dict, &zero).0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the reference is cut by
        // the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for c in 0..3 {
            ep.e[0][c] = r.e[0][c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3].iter().enumerate().take(if two { 3 } else { 1 }) {
            for c in 0..3 {
                ep.e[k + 1][c] = r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ir, &history, dict, &zero).1;
        let bits = bc6_index_bits(mode);
        let rbits = bc6_index_bits(rx.mode);
        let mut ix = Bc6Ix { mode, ..Default::default() };
        for k in 0..8 {
            let pair = nibbles(s[22 + k], k < 6);
            for h in 0..2 {
                ix.ix[2 * k + h] = add_index(pair[h], bits, rx.ix[2 * k + h], rbits);
            }
        }
        history[i % HISTORY] = (ep, ix);
        // Fields: the working value has its top bit flipped.
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put(part.into(), 5);
            } else {
                w.put(field(run.ep.into(), run.ch.into()) >> run.first, run.len.into());
            }
        }
        let anchor = if two { usize::from(ANCHOR2[usize::from(part)]) } else { 0 };
        for (p, &v) in ix.ix.iter().enumerate() {
            let short = p == 0 || p == anchor;
            let v = (v as u16).wrapping_add(1 << (bits - 1));
            w.put(v.into(), u32::from(bits) - u32::from(short));
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tables of our own: uniform models, identity ranks, control word 0x46 (mode 6) at code 0,
    /// empty dictionaries.
    fn synthetic() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77));
        t.extend(0..64u8);
        t.extend(0..=255u8);
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
        t.extend(0..64u8);
        t.extend_from_slice(&0x46u16.to_le_bytes());
        t.resize(TABLES_SIZE, 0);
        t
    }

    /// One lane's symbols as one fragment of the uniform model of its width, no reset.
    fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 { (f - 1, 1) } else { (f, u32::from(s) * f) };
            while x >= freq << 16 {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![if bytes.len() > 256 { 0x20 } else { 0 }];
        if bytes.len() > 256 {
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// Feeds each lane its own fragment (then a filler that parks it) and records the bytes in
    /// the order the schedule takes them: that is the packed stream.
    struct ByLane(Vec<std::collections::VecDeque<u8>>, Vec<u8>);

    impl Source for ByLane {
        fn next(&mut self, lane: usize) -> Option<u8> {
            let b = self.0[lane].pop_front().expect("a parked lane asked for input");
            self.1.push(b);
            Some(b)
        }
    }

    fn pack(t: &Tables, bc: u8, recs: &[Vec<u8>]) -> Vec<u8> {
        let (widths, per, _) = layout(bc).unwrap();
        let queues = (0..widths.len())
            .map(|j| {
                let syms: Vec<u8> = recs.iter().flat_map(|r| r[j * per..j * per + per].to_vec()).collect();
                let mut b = fragment(widths[j], &syms);
                b.extend([0, 1, 0, 0]);
                b.into()
            })
            .collect();
        let mut src = ByLane(queues, Vec::new());
        let mut check = vec![0; recs.concat().len()];
        lanes::<false>(t, widths, per, recs.len(), &mut src, &mut check).unwrap();
        assert_eq!(check, recs.concat());
        src.1
    }

    fn random_records(bc: u8, blocks: usize, seed: &mut u64) -> Vec<Vec<u8>> {
        let (widths, per, _) = layout(bc).unwrap();
        (0..blocks)
            .map(|_| {
                let mut r: Vec<u8> = (0..widths.len() * per)
                    .map(|k| {
                        *seed ^= *seed << 13;
                        *seed ^= *seed >> 7;
                        *seed ^= *seed << 17;
                        (*seed as u32 % (1u32 << (widths[k / per] + 1))) as u8
                    })
                    .collect();
                if bc == 7 {
                    r[30] = 0;
                    r[31] = 0;
                }
                if bc == 6 {
                    r[30] %= 14;
                }
                r
            })
            .collect()
    }

    /// Every format's lane layout round-trips through the schedule, with short and long
    /// fragments, and the packed stream then decodes through the block stage without error.
    #[test]
    fn lanes_round_trip_every_layout() {
        let t = Tables::parse(&synthetic()).unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for bc in [1, 3, 4, 5, 6, 7] {
            for blocks in [1, 2, 17, 300, 1000] {
                let recs = random_records(bc, blocks, &mut seed);
                let src = pack(&t, bc, &recs);
                let mut got = vec![0u8; recs.concat().len()];
                let (widths, per, block) = layout(bc).unwrap();
                lanes::<false>(&t, widths, per, blocks, &mut Slice(&src, 0), &mut got).unwrap();
                assert_eq!(got, recs.concat(), "BC{bc}, {blocks} blocks, one lane at a time");
                if wide::available() {
                    lanes::<true>(&t, widths, per, blocks, &mut Slice(&src, 0), &mut got).unwrap();
                }
                assert_eq!(got, recs.concat(), "BC{bc}, {blocks} blocks");
                let mut dst = vec![0u8; blocks * block];
                decode(bc, &src, &mut dst, &t).unwrap();
            }
        }
    }

    #[test]
    fn malformed_input_is_an_error() {
        let t = Tables::parse(&synthetic()).unwrap();
        let mut seed = 1u64;
        let recs = random_records(4, 64, &mut seed);
        let src = pack(&t, 4, &recs);
        let mut dst = vec![0u8; 64 * 8];
        decode(4, &src, &mut dst, &t).unwrap();
        assert!(decode(4, &src[..src.len() / 2], &mut dst, &t).is_err());
        assert!(decode(4, &[], &mut dst, &t).is_err());
        assert!(decode(4, &src, &mut dst[..12], &t).is_err());
        assert!(decode(4, &src, &mut [], &t).is_err());
        assert!(decode(4, &src, &mut vec![0u8; 65 * 8], &t).is_err());
        assert!(decode(2, &src, &mut dst, &t).is_err());
        assert!(Tables::parse(&[0; 16]).is_err());
        let mut bad = synthetic();
        bad[0] = 1;
        assert!(Tables::parse(&bad).is_err());
    }

    #[test]
    fn noise_never_panics() {
        let t = Tables::parse(&synthetic()).unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for round in 0..300 {
            let src: Vec<u8> = (0..round * 7 % 900)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            for bc in [1, 3, 4, 5, 6, 7] {
                let _ = decode(bc, &src, &mut vec![0u8; 16 * (1 + round % 40)], &t);
            }
        }
    }

    /// Bit for bit against the old layer's decoder on real texture chunks of the game's files,
    /// every BCPack format they hold. The expected outputs were made outside the repository by
    /// a throwaway harness around the old decoder.
    #[test]
    fn real_chunks_match_the_old_decoder() {
        let kinds = ["bc1", "bc3", "bc4", "bc5", "bc6", "bc7"];
        let Some(cases) = crate::cases::load("real_chunks_match_the_old_decoder", &kinds) else {
            return;
        };
        let t = Tables::get().unwrap();
        let mut per = std::collections::BTreeMap::new();
        for c in &cases {
            let src = c.source();
            let want = std::fs::read(c.expected.as_ref().unwrap()).unwrap();
            assert_eq!(want.len(), c.dst_len);
            let mut got = vec![0u8; c.dst_len];
            let bc = c.kind[2..].parse().unwrap();
            let mut narrow = vec![0u8; c.dst_len];
            decode_with(bc, &src, &mut narrow, t, false).unwrap();
            assert!(narrow == want, "{} {} at {}: the one-lane step differs from the old decoder", c.kind, c.file.display(), c.offset);
            let s = std::time::Instant::now();
            decode(bc, &src, &mut got, t).unwrap_or_else(|e| panic!("{} {} at {}: {e}", c.kind, c.file.display(), c.offset));
            let took = s.elapsed().as_secs_f64();
            assert!(got == want, "{} {} at {}: differs from the old decoder", c.kind, c.file.display(), c.offset);
            let e = per.entry(c.kind.clone()).or_insert((0, 0, 0.0));
            e.0 += 1;
            e.1 += c.dst_len;
            e.2 += took;
        }
        for (k, (n, bytes, secs)) in &per {
            eprintln!("{k}: {n} real chunks, {bytes} bytes, bit for bit, {:.1} MB/s out on one thread", *bytes as f64 / secs / 1e6);
        }
        assert_eq!(per.len(), kinds.len());
        // Every case on many threads at once, one request a thread and a buffer each, as the
        // workers run: what a worker gets while all decode (the plan's 12 MB/s was such a figure).
        let srcs: Vec<(u8, Vec<u8>, usize)> = cases.iter().map(|c| (c.kind[2..].parse().unwrap(), c.source(), c.dst_len)).collect();
        let most = srcs.iter().map(|c| c.2).max().unwrap();
        for threads in [16, std::thread::available_parallelism().unwrap().get()] {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let s = std::time::Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| {
                        let mut dst = vec![0u8; most];
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some((bc, src, n)) = srcs.get(k % srcs.len()).filter(|_| k < 4 * srcs.len()) else { break };
                            decode(*bc, src, &mut dst[..*n], t).unwrap();
                        }
                    });
                }
            });
            let bytes: usize = 4 * srcs.iter().map(|c| c.2).sum::<usize>();
            let secs = s.elapsed().as_secs_f64();
            eprintln!("all formats on {threads} threads: {:.0} MB/s out ({:.1} MB/s a thread)", bytes as f64 / secs / 1e6, bytes as f64 / secs / 1e6 / threads as f64);
        }
    }

    /// Local-only differential check and throughput benchmark against an external BCPack DLL named
    /// by `VICTORY_KIT_BCPACK`. Skips cleanly when `VICTORY_KIT_BCPACK` is unset.
    #[test]
    fn matches_and_times_the_kit_bcpack_library() {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let Ok(path) = std::env::var("VICTORY_KIT_BCPACK") else {
            eprintln!("SKIPPED: VICTORY_KIT_BCPACK not set");
            return;
        };
        if !std::path::Path::new(&path).is_file() {
            eprintln!("SKIPPED: no BCPack library at VICTORY_KIT_BCPACK");
            return;
        }
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let lib = unsafe { LoadLibraryW(windows::core::PCWSTR(wide.as_ptr())) }.expect("LoadLibraryW(VICTORY_KIT_BCPACK)");
        type CompressFn = unsafe extern "C" fn(usize, *mut usize, *mut u8, usize, *const u8, usize) -> i32;
        type DecompressFn = unsafe extern "C" fn(usize, *mut u8, usize, *const u8, usize) -> i32;
        let compress: CompressFn = unsafe { std::mem::transmute(GetProcAddress(lib, windows::core::s!("BCPackCompress")).expect("BCPackCompress")) };
        let decompress: DecompressFn = unsafe { std::mem::transmute(GetProcAddress(lib, windows::core::s!("BCPackDecompress")).expect("BCPackDecompress")) };

        let Ok(t) = Tables::get() else {
            eprintln!("SKIPPED: stream.bcpack.bin not present in sites_dir()");
            return;
        };

        // Build compressible multi-block surfaces across BC1, BC3, BC4, BC5, BC6H, and BC7, plus
        // include any local real-chunk cases if configured.
        let mut streams: Vec<(u8, String, Vec<u8>, usize)> = Vec::new();
        let blocks = 4096usize;
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let (_, _, bsz) = layout(bc).unwrap();
            let raw_len = blocks * bsz;
            let mut raw = vec![0u8; raw_len];
            for (i, blk) in raw.chunks_exact_mut(bsz).enumerate() {
                let g = (i / 4) as u8;
                let d = (i & 3) as u8;
                match bc {
                    1 | 4 => {
                        blk[0] = g;
                        blk[1] = g.wrapping_add(16);
                        blk[2..].fill(d.wrapping_mul(0x55));
                    }
                    3 | 5 => {
                        blk[0] = g;
                        blk[1] = g.wrapping_add(8);
                        blk[8] = g.wrapping_mul(3);
                        blk[9] = g.wrapping_mul(3).wrapping_add(4);
                        blk[10..].fill(d.wrapping_mul(0x11));
                    }
                    6 => {
                        // Mode 0x00 (2-bit code 0b00) with smoothly varying endpoint/index bits.
                        blk[0] = (g & 0x3c) << 2;
                        blk[1] = g >> 2;
                        blk[8..].fill(d);
                    }
                    _ => {
                        // BC7 mode 6 (bit 6 set = 0x40): 1 subset, all payload bit patterns valid.
                        blk[0] = 0x40 | ((g & 1) << 7);
                        blk[1] = g;
                        blk[2] = g.wrapping_add(4);
                        blk[3] = g.wrapping_add(8);
                        blk[12..].fill(d.wrapping_mul(0x33));
                    }
                }
            }
            let mut packed = vec![0u8; raw_len];
            let mut packed_len = 0usize;
            let hr = unsafe { compress(usize::from(bc), &mut packed_len, packed.as_mut_ptr(), packed.len(), raw.as_ptr(), raw.len()) };
            assert_eq!(hr, 0, "BC{bc} compress failed with {hr:#x}");
            assert!(packed_len > 0 && packed_len <= raw.len());
            packed.truncate(packed_len);
            streams.push((bc, format!("synthetic-bc{bc}"), packed, raw_len));
        }

        let kinds = ["bc1", "bc3", "bc4", "bc5", "bc6", "bc7"];
        if let Some(cases) = crate::cases::load("real_chunks_match_the_old_decoder", &kinds) {
            for c in cases {
                let bc: u8 = c.kind[2..].parse().unwrap();
                streams.push((bc, format!("real-{}", c.kind), c.source(), c.dst_len));
            }
        }

        let rounds = 40usize;
        let mut by_tag: std::collections::BTreeMap<String, (usize, f64, f64, f64)> = std::collections::BTreeMap::new();
        for (bc, tag, packed, dst_len) in &streams {
            let mut kit_out = vec![0u8; *dst_len];
            let mut rust_wide = vec![0u8; *dst_len];
            let mut rust_scalar = vec![0u8; *dst_len];

            let hr = unsafe { decompress(usize::from(*bc), kit_out.as_mut_ptr(), kit_out.len(), packed.as_ptr(), packed.len()) };
            assert_eq!(hr, 0, "{tag}: kit decompress failed with {hr:#x}");
            decode(*bc, packed, &mut rust_wide, t).unwrap();
            decode_with(*bc, packed, &mut rust_scalar, t, false).unwrap();
            assert_eq!(rust_wide, kit_out, "{tag}: Rust wide decode differs from kit BCPackDecompress");
            assert_eq!(rust_scalar, kit_out, "{tag}: Rust scalar decode differs from kit BCPackDecompress");

            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                let hr = unsafe { decompress(usize::from(*bc), kit_out.as_mut_ptr(), kit_out.len(), packed.as_ptr(), packed.len()) };
                assert_eq!(hr, 0);
            }
            let kit_s = t0.elapsed().as_secs_f64();

            let t1 = std::time::Instant::now();
            for _ in 0..rounds {
                decode(*bc, packed, &mut rust_wide, t).unwrap();
            }
            let wide_s = t1.elapsed().as_secs_f64();

            let t2 = std::time::Instant::now();
            for _ in 0..rounds {
                decode_with(*bc, packed, &mut rust_scalar, t, false).unwrap();
            }
            let scalar_s = t2.elapsed().as_secs_f64();

            let e = by_tag.entry(tag.clone()).or_insert((0, 0.0, 0.0, 0.0));
            e.0 += dst_len * rounds;
            e.1 += kit_s;
            e.2 += wide_s;
            e.3 += scalar_s;
        }

        for (tag, (bytes, kit_s, wide_s, scalar_s)) in &by_tag {
            let mb = *bytes as f64 / 1e6;
            eprintln!(
                "bcpack bench [{tag}]: kit {:>7.1} MB/s | rust-wide {:>7.1} MB/s ({:.2}x kit) | rust-scalar {:>7.1} MB/s",
                mb / kit_s,
                mb / wide_s,
                kit_s / wide_s,
                mb / scalar_s,
            );
        }
    }
}
