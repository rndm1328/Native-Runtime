//! Sound: the effect calls the game makes (its chad.dll imports) answered as a round trip,
//! with `VICTORY_SOUND=1`.
//! exe: X-514..X-519 (lane X, request E-07).
//!
//! The game activates DSP streams with a description {process type, options, frames a block,
//! channels, impulse response length in floats, impulse response}; the console's kit header
//! names the types: 1 a convolution of the signal with the impulse response, 2 and 3 the
//! forward and inverse Fourier transforms. The game's four streams are type 1 (run s1: 0x400
//! frames, one channel, an impulse response of 0x23800 floats): its reverbs. It then submits
//! {f32 scale at the block's start, f32 scale at its end, input block A, output block B, an
//! optional multiplier}: one block of frames x channels floats, interleaved, and waits until
//! the stream's status record {last submitted, last processed, first failed, result} says its
//! sequence number was processed before it reads B back.
//! NAMED GAP (counted): the convolution is not made. B is A as it came, so the game's reverb
//! returns the dry signal where the impulse response's tail should be.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

static ACTIVATED: host::Counter = host::Counter::new("sys: sound: DSP streams activated (the first logged with their desc)");
static ROUND_TRIPS: host::Counter = host::Counter::new("sys: sound: DSP submits answered as a copy of A into B (the effect is not known: X-519)");

/// One activated stream: the status record the game polls (+0x00 the last sequence number
/// submitted, +0x04 the last processed, +0x08 the first failed (0: none), +0x0c its error, 0 =
/// ok) and the sequence counter.
#[repr(C)]
struct Stream {
    status: [AtomicU32; 8],
    ticket: AtomicU32,
    /// What the run log shows of it, to find the stream that carries the final mix (X-523):
    /// the desc's type and channels, the submits, those whose A is not silence, and A's energy.
    kind: u32,
    channels: u32,
    /// Frames a block (the description's): a submit is frames x channels floats.
    frames: u32,
    submits: AtomicU64,
    loud: AtomicU64,
    energy: AtomicU64,
}

/// Every stream activated, in order (the log's stream numbers).
static STREAMS: Mutex<Vec<&'static Stream>> = Mutex::new(Vec::new());
static ALL_SUBMITS: AtomicU64 = AtomicU64::new(0);

/// Every 4,096 submits (about 2 s of one 48 kHz channel), one line per stream that submitted.
fn report() {
    let all = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    for (i, s) in all.iter().enumerate() {
        let n = s.submits.swap(0, Relaxed);
        if n == 0 {
            continue;
        }
        let rms = ((s.energy.swap(0, Relaxed) as f64 / 1e12) / (n as f64 * 1024.0)).sqrt();
        host::log!("sys: sound: DSP stream {i} (type {} channels {}): {n} submits, {} not silent, A rms {rms:.6}", s.kind, s.channels, s.loud.swap(0, Relaxed));
    }
}

/// XDspActivate(connection, desc, out status record, out handle) -> 0 (X-517).
pub(super) unsafe fn activate(_conn: usize, desc: *const u8, status: *mut usize, handle: *mut usize) -> i32 {
    if desc.is_null() || status.is_null() || handle.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let w = |o: usize| *(desc.add(o) as *const u32);
    let buf = std::ptr::read_unaligned(desc.add(0x14) as *const u64);
    let n = ACTIVATED.hit();
    if n <= 64 {
        host::log!("sys: sound: DSP stream {} activated: type {} options {:#x} frames {:#x} channels {} impulse response of {:#x} floats at {buf:#x}", n - 1, w(0), w(4), w(8), w(0xc), w(0x10));
    }
    let s: &'static Stream = Box::leak(Box::new(Stream { status: Default::default(), ticket: AtomicU32::new(0), kind: w(0), channels: w(0xc), frames: w(8), submits: AtomicU64::new(0), loud: AtomicU64::new(0), energy: AtomicU64::new(0) }));
    STREAMS.lock().unwrap_or_else(|e| e.into_inner()).push(s);
    *status = s.status.as_ptr() as usize;
    *handle = s as *const Stream as usize;
    0
}

/// XDspSubmitCommand(handle, {f32, f32, A, B, 0}, out ticket) -> 0 (X-518): B = A, then the
/// ticket is complete.
pub(super) unsafe fn submit(handle: usize, cmd: *const u8, ticket: *mut u32) -> i32 {
    if handle == 0 || cmd.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let s = &*(handle as *const Stream);
    let (a, b) = (std::ptr::read_unaligned(cmd.add(8) as *const u64) as usize, std::ptr::read_unaligned(cmd.add(16) as *const u64) as usize);
    // One block: frames x channels floats (the game's are 0x400 x 1 in its slot block, X-515;
    // a description without them is taken as that).
    let floats = match (s.frames as usize, s.channels as usize) {
        (f @ 1..=0x800, c @ 1..=2) => f * c,
        _ => 1024,
    };
    if a != 0 && b != 0 && a != b {
        std::ptr::copy_nonoverlapping(a as *const u8, b as *mut u8, floats * 4);
        // The block's envelope: where neither scale is 1.0, frame i is scaled by
        // begin + i * (end - begin) / frames.
        let (begin, end) = (std::ptr::read_unaligned(cmd as *const f32), std::ptr::read_unaligned(cmd.add(4) as *const f32));
        if begin != 1.0 && end != 1.0 {
            let (frames, ch) = (floats / s.channels.clamp(1, 2) as usize, s.channels.clamp(1, 2) as usize);
            let out = std::slice::from_raw_parts_mut(b as *mut f32, floats);
            for (i, frame) in out.chunks_mut(ch).enumerate() {
                let k = begin + i as f32 * (end - begin) / frames as f32;
                for x in frame {
                    *x *= k;
                }
            }
        }
        ROUND_TRIPS.hit();
        let block = std::slice::from_raw_parts(a as *const f32, floats);
        let e: f64 = block.iter().map(|&x| (x as f64) * (x as f64)).sum();
        s.submits.fetch_add(1, Relaxed);
        s.loud.fetch_add((e > 0.0) as u64, Relaxed);
        s.energy.fetch_add((e * 1e12) as u64, Relaxed);
        // Diag: the first submits whose block is not silence, with their two scales.
        static SHOWN: AtomicU32 = AtomicU32::new(0);
        if e > 0.0 && SHOWN.fetch_add(1, Relaxed) < 12 {
            host::log!("sys: sound: DSP submit: scales {begin} and {end}, a block of {floats} floats with rms {:.6}, the command's fifth word {:#x}", (e / floats as f64).sqrt(), std::ptr::read_unaligned(cmd.add(24) as *const u64));
        }
        if ALL_SUBMITS.fetch_add(1, Relaxed) % 4096 == 4095 {
            report();
        }
    }
    let t = s.ticket.fetch_add(1, Relaxed) + 1;
    if !ticket.is_null() {
        *ticket = t;
    }
    // Submitted, then processed (the answer is there when the call returns).
    s.status[0].store(t, Relaxed);
    s.status[3].store(0, Relaxed);
    s.status[1].store(t, Relaxed);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An activated stream hands back a status record; a submit copies A into B and completes
    /// its ticket there, as the game's update waits for (X-518).
    #[test]
    fn a_submit_copies_a_into_b_and_completes_its_ticket() {
        let mut desc = [0u8; 0x1c];
        desc[0] = 2;
        desc[8..12].copy_from_slice(&0x400u32.to_le_bytes());
        let (mut status, mut handle) = (0usize, 0usize);
        assert_eq!(unsafe { activate(1, desc.as_ptr(), &mut status, &mut handle) }, 0);
        let mut slot = vec![0f32; 2048];
        for (i, x) in slot[..1024].iter_mut().enumerate() {
            *x = i as f32 * 0.001;
        }
        let (a, b) = (slot.as_ptr() as u64, unsafe { slot.as_ptr().add(1024) } as u64);
        let mut cmd = [0u8; 0x20];
        cmd[0..4].copy_from_slice(&1f32.to_le_bytes());
        cmd[4..8].copy_from_slice(&1f32.to_le_bytes());
        cmd[8..16].copy_from_slice(&a.to_le_bytes());
        cmd[16..24].copy_from_slice(&b.to_le_bytes());
        let mut t = 0u32;
        for want in 1..=2 {
            assert_eq!(unsafe { submit(handle, cmd.as_ptr(), &mut t) }, 0);
            let st = unsafe { std::slice::from_raw_parts(status as *const u32, 4) };
            assert_eq!((t, st[0], st[1], st[2], st[3]), (want, want, want, 0, 0), "sequence {want} submitted and processed, none failed, no error");
        }
        assert_eq!(slot[..1024], slot[1024..], "B is A");
    }
}
