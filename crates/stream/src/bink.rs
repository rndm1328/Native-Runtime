//! Bink's decode points (Bink2Scarlett.dll, the game's own DLL): the frame buffers the game
//! registers, and the calls after which a set of planes holds a new frame. Stream converts the
//! planes of that set there, from the bytes Bink wrote, and at no other time.
//! exe: X-480 (the planes are mapped textures), X-581 (the frame-buffer struct), X-586 (+0x14 advanced at a frame's completion), X-582 (every
//! asynchronous decode ends in a Wait; one synchronous decode on the seek path), X-583 (a
//! texture slot and a map per plane; a texture over two planes converts once per plane).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

const DLL: &str = "bink2scarlett.dll";
static REGISTER: AtomicUsize = AtomicUsize::new(0);
static WAIT: AtomicUsize = AtomicUsize::new(0);
static DO_FRAME: AtomicUsize = AtomicUsize::new(0);

/// The frame-buffer struct each video registered, by Bink handle.
static FRAME_BUFFERS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Every plane registered: processor address to the Bink handle.
static PLANES: RwLock<Option<HashMap<u64, usize>>> = RwLock::new(None);

static DECODES: host::Counter = host::Counter::new("stream: Bink decodes seen (planes converted at each)");
static UNREGISTERED: host::Counter = host::Counter::new("stream: Bink decodes of a video with no frame buffers registered (nothing converted)");

/// The three wraps, before host binds the game.
pub fn wrap() {
    host::wrap_game_export(DLL, "BinkRegisterFrameBuffers", register as *const () as usize, &REGISTER);
    host::wrap_game_export(DLL, "BinkDoFrameAsyncWait", wait as *const () as usize, &WAIT);
    host::wrap_game_export(DLL, "BinkDoFrame", do_frame as *const () as usize, &DO_FRAME);
}

fn real(f: &AtomicUsize) -> usize {
    match f.load(Ordering::Acquire) {
        // Goes on as a call that did nothing (returns 0): any of the wrapped calls' shapes.
        0 => host::stop!("stream: a Bink wrapper called before host bound its real function", nothing as *const () as usize),
        a => a,
    }
}

extern "C" fn nothing() -> usize {
    0
}

/// The struct's planes of set `set`, present ones only: (processor address, pitch).
/// exe: X-581: +0 set count; sets from +0x18, 0x50 apart; 5 planes of 16 bytes each
/// {+0 u64 processor address, +8 u32 present, +0xc u32 pitch}.
///
/// # Safety
/// `fb` is a frame-buffer struct the game registered.
unsafe fn planes(fb: usize, set: u32) -> Vec<(u64, u32)> {
    let at = |off: usize| fb + 0x18 + 0x50 * set as usize + off;
    (0..5)
        .filter_map(|k| unsafe {
            let p = at(0x10 * k);
            let (addr, present, pitch) = ((p as *const u64).read_unaligned(), ((p + 8) as *const u32).read_unaligned(), ((p + 0xc) as *const u32).read_unaligned());
            (present != 0 && addr != 0).then_some((addr, pitch))
        })
        .collect()
}

extern "system" fn register(bink: usize, fb: usize) -> usize {
    let f: extern "system" fn(usize, usize) -> usize = unsafe { std::mem::transmute(real(&REGISTER)) };
    let r = f(bink, fb);
    if fb != 0 {
        let sets = unsafe { (fb as *const u32).read_unaligned() };
        let mut p = PLANES.write().unwrap();
        let p = p.get_or_insert_with(HashMap::new);
        p.retain(|_, b| *b != bink);
        for set in 0..sets {
            for (addr, _) in unsafe { planes(fb, set) } {
                p.insert(addr, bink);
            }
        }
        let mut g = FRAME_BUFFERS.lock().unwrap();
        g.retain(|&(b, _)| b != bink);
        g.push((bink, fb));
    }
    r
}

extern "system" fn wait(bink: usize, us: i32) -> usize {
    let f: extern "system" fn(usize, i32) -> usize = unsafe { std::mem::transmute(real(&WAIT)) };
    let r = f(bink, us);
    decoded(bink);
    r
}

extern "system" fn do_frame(bink: usize) -> usize {
    let f: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(real(&DO_FRAME)) };
    let r = f(bink);
    decoded(bink);
    r
}

/// The set a decode wrote, from the struct's +0x14 at the decode's return: the set AT +0x14.
/// Measured, not inferred: in runs first1, first2 and menu1 (450 decodes each) the luma of the
/// set at +0x14 changed on 403 decodes and the set before it on none (the two proof counters
/// below). X-586's reading (Bink advances +0x14 at completion, so "the one before") did not hold
/// at the Wait's return. `VICTORY_BINK_SET=before` keeps the earlier reading, for comparison only.
fn written_set(fb: usize) -> Option<u32> {
    static BEFORE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (count, idx) = unsafe { ((fb as *const u32).read_unaligned(), ((fb + 0x14) as *const u32).read_unaligned()) };
    set_for(count, idx, *BEFORE.get_or_init(|| std::env::var("VICTORY_BINK_SET").is_ok_and(|v| v == "before")))
}

/// The set of `count` that +0x14 = `idx` names: itself, or (`before`) the one before it.
fn set_for(count: u32, idx: u32, before: bool) -> Option<u32> {
    (count != 0).then(|| if before { (idx + count - 1) % count } else { idx % count })
}

static CHANGED_BEFORE: host::Counter = host::Counter::new("stream: Bink decodes whose luma changed in the set before +0x14 (converted only with VICTORY_BINK_SET=before)");
static CHANGED_AT: host::Counter = host::Counter::new("stream: Bink decodes whose luma changed in the set at +0x14 (the set converted)");

/// A sample of a set's first plane (256 words across pitch x height bytes): for the proof
/// counters only.
fn luma_sample(fb: usize, set: u32) -> Option<u64> {
    let (addr, pitch) = *unsafe { planes(fb, set) }.first()?;
    let height = unsafe { ((fb + 8) as *const u32).read_unaligned() } as u64;
    let len = pitch as u64 * height;
    if len < 8 {
        return None;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..256u64 {
        // SAFETY: inside the plane Bink writes, the game's own memory.
        let w = unsafe { ((addr + (i * len / 256).min(len - 8) & !7) as *const u64).read_unaligned() };
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
    }
    Some(h)
}

/// The proof: which candidate set's luma changed since this video's last decode.
fn prove(bink: usize, fb: usize) {
    static LAST: Mutex<Vec<(usize, u32, u64)>> = Mutex::new(Vec::new());
    let (count, idx) = unsafe { ((fb as *const u32).read_unaligned(), ((fb + 0x14) as *const u32).read_unaligned()) };
    if count < 2 {
        return;
    }
    let mut last = LAST.lock().unwrap();
    for (set, c) in [((idx + count - 1) % count, &CHANGED_BEFORE), (idx % count, &CHANGED_AT)] {
        let Some(h) = luma_sample(fb, set) else { continue };
        match last.iter_mut().find(|e| e.0 == bink && e.1 == set) {
            Some(e) if e.2 != h => {
                c.hit();
                e.2 = h;
            }
            Some(_) => {}
            None => last.push((bink, set, h)),
        }
    }
}

/// A decode ended: the set Bink just wrote is converted.
// ponytail: a catch-up step (several NextFrame/Multi/Wait in one step, X-586) converts at every
// Wait; convert once at the step's end (the game's stamp) if videos show the cost.
fn decoded(bink: usize) {
    let Some(fb) = FRAME_BUFFERS.lock().unwrap().iter().find(|&&(b, _)| b == bink).map(|&(_, f)| f) else {
        UNREGISTERED.hit();
        return;
    };
    DECODES.hit();
    prove(bink, fb);
    let Some(set) = written_set(fb) else { return };
    let addrs: Vec<u64> = unsafe { planes(fb, set) }.into_iter().map(|(a, _)| a).collect();
    crate::wire::bink_decoded(&addrs);
}

/// Whether Bink registered a plane in the processor bytes `[at, at+len)`.
pub fn is_plane(at: u64, len: u64) -> bool {
    PLANES.read().unwrap().as_ref().is_some_and(|p| p.keys().any(|&a| a >= at && a < at + len))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame-buffer struct laid out as X-581 reads it: two sets, plane 3 (alpha) absent in
    /// both; registration records every present plane, and a decode names set +0x14's.
    #[test]
    fn the_frame_buffer_struct_reads_as_the_game_fills_it() {
        let mut fb = vec![0u8; 0x18 + 0x50 * 2];
        fb[0..4].copy_from_slice(&2u32.to_le_bytes());
        for set in 0..2usize {
            for k in [0usize, 1, 2, 4] {
                let p = 0x18 + 0x50 * set + 0x10 * k;
                fb[p..p + 8].copy_from_slice(&(0x1000_0000u64 + (set as u64) * 0x10_0000 + k as u64 * 0x1000).to_le_bytes());
                fb[p + 8..p + 12].copy_from_slice(&1u32.to_le_bytes());
                fb[p + 12..p + 16].copy_from_slice(&256u32.to_le_bytes());
            }
        }
        let at = fb.as_ptr() as usize;
        let one = unsafe { planes(at, 1) };
        assert_eq!(one.iter().map(|p| p.0).collect::<Vec<_>>(), [0x1010_0000, 0x1010_1000, 0x1010_2000, 0x1010_4000], "present planes of set 1, alpha left out");
        assert!(one.iter().all(|p| p.1 == 256));
        // Registration through the wrapper, with a stand-in real function.
        extern "system" fn real_register(_: usize, _: usize) -> usize {
            7
        }
        REGISTER.store(real_register as *const () as usize, Ordering::Release);
        assert_eq!(register(0xb1, at), 7, "the real function's answer");
        assert!(is_plane(0x1000_1000, 1) && is_plane(0x100f_0000, 0x2000_0000) && !is_plane(0x1000_3000, 0x1000), "every registered plane, and only those");
        // The set converted is the one +0x14 names (the runs' proof counters: it is the set whose
        // luma changes); set 0, then set 1.
        assert_eq!(written_set(at), Some(0));
        fb[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(written_set(fb.as_ptr() as usize), Some(1));
        // The earlier reading, kept behind VICTORY_BINK_SET=before: the set before +0x14.
        assert_eq!((set_for(2, 0, true), set_for(3, 1, true), set_for(3, 4, false), set_for(0, 1, false)), (Some(1), Some(0), Some(1), None));
        // A decode of a video never registered converts nothing, counted.
        let before = UNREGISTERED.get();
        decoded(0xdead);
        assert_eq!(UNREGISTERED.get(), before + 1);
    }
}
