//! Sound: the game's XMA2 voices, decoded as the console's audio unit decodes them, with
//! `VICTORY_SOUND=1` (off: the contexts stay as the game wrote them and nothing sounds).
//! exe: X-492 (the second decode path: 64-byte contexts, 2 KiB packets, kicked through the
//! AcpHal object's third method); the unit's context words and commands as the kit's audio
//! hardware documents them.
//!
//! An XMA context (16 words in the context array the game was handed) names up to two input
//! buffers of 2 KiB packets, a ring of 256-byte output blocks the unit fills with 16-bit PCM,
//! and the block the game has read up to. Words and bit fields, as the game writes them:
//! - 0: input 0's packets (0-11), loop count (12-19; 255 for ever), valid inputs (20-21), the
//!   ring's blocks (22-26), the block the unit writes next (27-31; the unit's);
//! - 1: input 1's packets (0-11), the loop end's subframe (12-13), subframes to skip at a loop
//!   start (17-19) and at the stream's start (24-26), sample rate (27-28: 24, 32, 44.1, 48 kHz),
//!   stereo (29), "the ring has room" (31);
//! - 2: the read place in bits (0-25), error status (26-30), error (31);
//! - 3: the loop start in bits; 4: the loop end in bits (0-25), the current input (31);
//! - 5, 6: the inputs' device addresses; 7: the ring's; 9: the block the game reads next (0-4).
//! The game enables a context by command, takes what lies between the read block and the unit's
//! write block (a full ring too: 23 blocks) and tells the unit by command how many blocks it
//! took, which moves the read block on (exe: X-535); the unit fills the ring while it has room
//! and input. Each enabled context decodes on one thread of ours.
//!
//! The game plays one stream through a series of contexts: after a ring or two it disables the
//! context and enables another whose read place and skip it takes from the first (run au3: each
//! next context starts at the bit the last one's word 2 held). The real unit decodes a few
//! subframes a pass, so its read place is about where the game has listened to. Ours decodes a
//! ring ahead at once, so the read place and skip the context shows are kept those of the first
//! block the game has not taken (`sync`), not the decoder's: the next context then goes on with
//! the very next sample. Its decoder starts cold, so the frame before the place is decoded
//! first, unheard, where an earlier context walked past it (`before`): the overlap the real
//! unit carries in the buffer word 8 names.
//!
//! The context handling follows the owner's Project Neptune (`victory-hle`, GPL-3.0-or-later).
// ponytail: a context enabled again starts its decoder cold (the unit keeps overlap state in a
// buffer the game names in word 8, which is not read here); carry it if seams are audible.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock, RwLock};

use super::xma;

static ENABLED: host::Counter = host::Counter::new("sys: sound: XMA voices enabled");
static FRAMES: host::Counter = host::Counter::new("sys: sound: XMA frames decoded");
static BAD_FRAMES: host::Counter = host::Counter::new("sys: sound: XMA frames that did not decode (the first logged)");
static BLOCKS: host::Counter = host::Counter::new("sys: sound: XMA output blocks written (256 bytes of 16-bit samples each)");
static LOUD_BLOCKS: host::Counter = host::Counter::new("sys: sound: XMA output blocks holding a sample that is not 0");
static NO_MEMORY: host::Counter = host::Counter::new("sys: sound: XMA buffers whose device address is in no audio memory of ours (that input or ring is not used; the first logged)");
static DISABLED: host::Counter = host::Counter::new("sys: sound: XMA voices disabled by command");
static ENDED: host::Counter = host::Counter::new("sys: sound: XMA voices whose input ran out (the unit's 'input invalid' status set)");

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const CONTEXT_BYTES: usize = 64;
const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// Where a subframe of decoded samples came from: the bit its frame starts at in the input, and
/// which of the frame's four subframes it is.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Origin {
    bit: u32,
    sub: u8,
}

struct Voice {
    decoder: Option<xma::Decoder>,
    /// Decoded subframes waiting for the ring (128 samples a channel each), with their origins.
    subs: VecDeque<(Origin, Vec<i16>)>,
    /// Subframes still to drop (the start's or a loop's subframe skips).
    skip: usize,
    ended: bool,
    /// The bit the next frame to decode starts at: ahead of what the game has taken.
    at: usize,
    /// The decoder has decoded nothing yet (the frame before its first is decoded unheard).
    cold: bool,
    /// The origin of each block in the ring.
    ring: [Origin; 32],
    /// Diag: blocks written and frames decoded since the enable.
    blocks: u32,
    frames: u32,
}

impl Voice {
    /// A voice just enabled on `context`: at the read place and skip the game set.
    fn new(context: Context) -> Voice {
        let (at, skip) = (context.field(2, 0, 26), context.field(1, 24, 3));
        Voice { decoder: None, subs: VecDeque::new(), skip: skip as usize, ended: false, at: at as usize, cold: true, ring: [Origin { bit: at, sub: skip.min(3) as u8 }; 32], blocks: 0, frames: 0 }
    }
}

/// The frame before each frame the decoders walked past, by input address and bit: where a
/// context starts in the middle of a stream, its cold decoder is given that frame first.
static BEFORE: Mutex<Option<std::collections::HashMap<(u32, u32), u32>>> = Mutex::new(None);
fn walked(input: u32, next: usize, start: usize) {
    let mut g = lock(&BEFORE);
    let m = g.get_or_insert_with(Default::default);
    if m.len() > 1 << 18 {
        m.clear();
    }
    m.insert((input, next as u32), start as u32);
}
fn before(input: u32, start: usize) -> Option<usize> {
    lock(&BEFORE).as_ref()?.get(&(input, start as u32)).map(|&b| b as usize)
}
static PREROLLED: host::Counter = host::Counter::new("sys: sound: XMA voices enabled in the middle of a stream whose decoder was given the frame before first (unheard: the overlap the unit carries)");
static COLD: host::Counter = host::Counter::new("sys: sound: XMA voices enabled past a stream's first frame with no frame before it known (the first frame's overlap is silence)");

/// Diag: the unit's commands by kind, and the last command's frame and notification address.
static KINDS: [std::sync::atomic::AtomicU64; 32] = [const { std::sync::atomic::AtomicU64::new(0) }; 32];
static LAST: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
pub(super) fn seen(kind: u32, frame: u32, notify: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    KINDS[(kind as usize).min(31)].fetch_add(1, Relaxed);
    LAST[0].store(frame, Relaxed);
    LAST[1].store(notify, Relaxed);
}
/// Diag: "the unit's commands by kind: 5 x n, ...".
pub(super) fn seen_kinds() -> String {
    let all: Vec<String> = KINDS.iter().enumerate().map(|(k, n)| (k, n.load(std::sync::atomic::Ordering::Relaxed))).filter(|x| x.1 != 0).map(|(k, n)| format!("{k} x {n}")).collect();
    format!("the unit's commands by kind: {}", all.join(", "))
}

/// Diag: a timeline of the XMA voices: the first events and a stretch later in the run, each
/// with the context as the game and the unit left it.
fn event(index: u32, what: &str, context: Context, voice: Option<&Voice>) {
    use std::sync::atomic::Ordering::Relaxed;
    static EVENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let n = EVENTS.fetch_add(1, Relaxed);
    if !(n < 260 || (60_000..60_260).contains(&n)) {
        return;
    }
    host::log!(
        "sys: sound: XMA event {n} at {} ms: voice {index} {what} (frame {:#x}, notify {:#x}): read bit {} of {} packets at {:#x}, inputs valid {:02b} current {}, skip {} subframes, {} a pass, {} Hz index, {} channels; ring of {} blocks at {:#x}: write {} read {} valid {}; error {}/{} parser {}/{}; since enabled {} blocks {} frames, {} samples waiting",
        START.get_or_init(std::time::Instant::now).elapsed().as_millis(),
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed),
        context.field(2, 0, 26),
        context.field(0, 0, 12),
        context.get(5),
        context.field(0, 20, 2),
        context.field(4, 31, 1),
        context.field(1, 24, 3),
        context.field(1, 20, 4),
        context.field(1, 27, 2),
        context.channels(),
        context.field(0, 22, 5),
        context.get(7),
        context.field(0, 27, 5),
        context.field(9, 0, 5),
        context.field(1, 31, 1),
        context.field(2, 26, 5),
        context.field(2, 31, 1),
        context.field(3, 26, 5),
        context.field(3, 31, 1),
        voice.map_or(0, |v| v.blocks),
        voice.map_or(0, |v| v.frames),
        voice.map_or(0, |v| v.subs.len() * SAMPLES_PER_BLOCK)
    );
}

struct Xma {
    /// The context array's address.
    array: usize,
    /// One entry per context, `Some` while enabled, each with its own lock: a command for one
    /// voice never waits for another's decode (the game sends them from its mixer thread).
    voices: Vec<Mutex<Option<Voice>>>,
}

static XMA: RwLock<Xma> = RwLock::new(Xma { array: 0, voices: Vec::new() });

/// The game's XMA context array (`count` contexts of 64 bytes at `array`); 0: none any more.
pub(super) fn contexts(array: usize, count: usize) {
    let mut x = XMA.write().unwrap_or_else(|e| e.into_inner());
    x.array = array;
    x.voices = (0..if array == 0 { 0 } else { count }).map(|_| Mutex::new(None)).collect();
}

/// A context's words in the game's memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the game reads and writes it beside us, as it
        // does beside the unit.
        unsafe { self.0.add(word).read_volatile() }
    }
    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }
    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }
    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }
    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `len` bytes of audio memory at device address `a`; counted and logged when there are none.
fn bytes<'a>(a: u32, len: usize, what: &str) -> Option<&'a mut [u8]> {
    match super::device_bytes(a, len) {
        // SAFETY: `len` bytes inside one block of audio memory of ours, which the game and
        // the unit share.
        Some(p) => Some(unsafe { std::slice::from_raw_parts_mut(p, len) }),
        None => {
            if NO_MEMORY.hit() <= 8 {
                host::log!("sys: sound: XMA {what} at device address {a:#x} ({len:#x} bytes): no audio memory of ours holds it");
            }
            None
        }
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.voices.len() && self.array != 0).then(|| Context((self.array + index as usize * CONTEXT_BYTES) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else { return };
        let mut slot = lock(&self.voices[index as usize]);
        context.set_field(2, 26, 6, 0);
        ENABLED.hit();
        event(index, if slot.is_some() { "enabled (was enabled)" } else { "enabled" }, context, slot.as_ref());
        *slot = Some(Voice::new(context));
        drop(slot);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else { return };
        let was = lock(&self.voices[index as usize]).take();
        if let Some(voice) = &was {
            sync(context, voice);
        }
        DISABLED.hit();
        event(index, if was.is_some() { "disabled" } else { "disabled (was not enabled)" }, context, was.as_ref());
    }

    /// The game's read block moved on by command, which frees room in the ring.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else { return };
        // The decoder writes the same words.
        let slot = lock(&self.voices[index as usize]);
        let size = context.field(0, 22, 5).max(1);
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        if let Some(voice) = slot.as_ref() {
            sync(context, voice);
        }
        event(index, &format!("read moved on by {blocks}"), context, slot.as_ref());
        drop(slot);
        wake_decoder();
    }

    /// Every enabled context's ring filled as far as it has room.
    fn pump(&self) {
        for index in 0..self.voices.len() as u32 {
            if let (Some(context), Some(voice)) = (self.context(index), &mut *lock(&self.voices[index as usize])) {
                let before = voice.blocks;
                pump(context, voice);
                sync(context, voice);
                if voice.blocks != before {
                    event(index, &format!("{} blocks written", voice.blocks - before), context, Some(voice));
                }
            }
        }
    }
}

/// The context's read place (word 2) and skip (word 1) made those of the first block the game
/// has not taken: the ring's block at the read place, else the next subframe waiting, else the
/// decoder's own place.
fn sync(context: Context, voice: &Voice) {
    let size = context.field(0, 22, 5);
    if size == 0 {
        return;
    }
    let (write, read) = (context.field(0, 27, 5) % size, context.field(9, 0, 5) % size);
    let origin = if write != read || context.field(1, 31, 1) == 0 {
        voice.ring[read as usize]
    } else if let Some((origin, _)) = voice.subs.front() {
        *origin
    } else {
        Origin { bit: voice.at as u32, sub: voice.skip.min(3) as u8 }
    };
    context.set_field(2, 0, 26, origin.bit);
    context.set_field(1, 24, 3, origin.sub as u32);
}

fn pump(context: Context, voice: &mut Voice) {
    let size = context.field(0, 22, 5);
    if size == 0 {
        return;
    }
    // A subframe is one block a channel.
    let channels = context.channels() as u32;
    while context.field(1, 31, 1) == 1 {
        // Both blocks are the game's words too: taken modulo the ring. With room, write == read
        // is an empty ring.
        let (write, read) = (context.field(0, 27, 5) % size, context.field(9, 0, 5) % size);
        let room = if write == read { size } else { (read + size - write) % size };
        if room < channels {
            return;
        }
        // A skipped frame or an input's end can move the decoder on without samples: a few
        // empty steps at most, so a broken looping voice holds neither its lock nor the pump.
        for _ in 0..16 {
            if !voice.subs.is_empty() || !decode(context, voice) {
                break;
            }
        }
        let Some((origin, samples)) = voice.subs.pop_front() else { return };
        for (channel, block) in samples.chunks(SAMPLES_PER_BLOCK).enumerate().take(channels as usize) {
            let at = (write + channel as u32) % size;
            let Some(out) = bytes(context.get(7).wrapping_add(at * BLOCK_BYTES as u32), BLOCK_BYTES, "output ring") else { return };
            let mut loud = false;
            for (pair, sample) in out.chunks_exact_mut(2).zip(block.iter().chain(std::iter::repeat(&0))) {
                loud |= *sample != 0;
                pair.copy_from_slice(&sample.to_le_bytes());
            }
            super::XMA_LEVEL.add(out.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0));
            voice.ring[at as usize] = origin;
            voice.blocks += 1;
            BLOCKS.hit();
            if loud {
                LOUD_BLOCKS.hit();
            }
        }
        let write = (write + channels) % size;
        context.set_field(0, 27, 5, write);
        if write == read {
            // Full: nothing more until the game moves its read block on.
            context.set_field(1, 31, 1, 0);
        }
    }
}

/// The next frame of the current input decoded into `voice.subs`; false when there is nothing
/// left to decode.
fn decode(context: Context, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // The game can refill either input while the context stays enabled.
        if valid == 0 {
            return false;
        }
        voice.ended = false;
        if context.field(2, 26, 5) == INPUT_INVALID {
            context.set_field(2, 26, 6, 0);
        }
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: the overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder {
                let mut tail = Vec::new();
                decoder.flush(&mut tail);
                let origin = Origin { bit: voice.at as u32, sub: 0 };
                for chunk in tail.chunks(SAMPLES_PER_BLOCK * channels) {
                    let mut samples = chunk.to_vec();
                    samples.resize(SAMPLES_PER_BLOCK * channels, 0);
                    voice.subs.push_back((origin, samples));
                }
            }
            voice.ended = true;
            ENDED.hit();
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.subs.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        voice.at = 0;
    }
    let (address, packets) = match current {
        0 => (context.get(5) & !0x7ff, context.field(0, 0, 12)),
        _ => (context.get(6) & !0x7ff, context.field(1, 0, 12)),
    };
    let Some(data) = bytes(address, packets as usize * xma::PACKET_BYTES, "input") else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let mut at = voice.at;
    let first = at < 32;
    if first {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame(data, at) else {
        // This input is used up.
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let cold = std::mem::take(&mut voice.cold);
    voice.frames += 1;
    FRAMES.hit();
    let decoder = voice.decoder.get_or_insert_with(|| {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        xma::Decoder::new(channels, RATES[context.field(1, 27, 2) as usize])
    });
    if cold && !first {
        // The frame before, where an earlier context walked from it to this one and it still
        // ends where this one starts (the input's bytes may have been replaced since).
        match before(address, frame.start).and_then(|b| xma::read_frame(data, b)).filter(|b| b.next == Some(frame.start)) {
            Some(b) => {
                let _ = decoder.decode(&b.data, b.bits, &mut Vec::new());
                PREROLLED.hit();
            }
            None => {
                COLD.hit();
            }
        }
    }
    let mut pcm = Vec::with_capacity(xma::FRAME_SAMPLES * channels);
    if let Err(e) = decoder.decode(&frame.data, frame.bits, &mut pcm) {
        if BAD_FRAMES.hit() <= 4 {
            host::log!("sys: sound: an XMA frame at bit {at} ({} bits) did not decode: {e}", frame.bits);
        }
    }
    // Four subframes a frame, whatever the decoder made of it.
    pcm.resize(xma::FRAME_SAMPLES * channels, 0);
    if let Some(next) = frame.next {
        walked(address, next, frame.start);
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0 && (frame.start == loop_end || (frame.start < loop_end && frame.next.map_or(true, |n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    // A loop's last frame ends at its end subframe.
    let last = if looping { context.field(1, 12, 2) as usize } else { 3 };
    for (i, samples) in pcm.chunks(SAMPLES_PER_BLOCK * channels).enumerate().take(last + 1) {
        // What is still to skip is this frame's (the stream's first, or a loop's first).
        if voice.skip > 0 {
            voice.skip -= 1;
            continue;
        }
        voice.subs.push_back((Origin { bit: frame.start as u32, sub: i as u8 }, samples.to_vec()));
    }
    if looping {
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
        // The loop's own skip is of its first frame, decoded next.
        voice.skip = context.field(1, 17, 3) as usize;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    voice.at = next;
    true
}

/// The decoding thread, started at the first enabled voice, told to fill rings now.
fn wake_decoder() {
    static DECODER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    let t = DECODER.get_or_init(|| {
        std::thread::Builder::new()
            .name("sound XMA decode".into())
            .spawn(|| loop {
                XMA.read().unwrap_or_else(|e| e.into_inner()).pump();
                // A 256-byte block lasts 2.7 ms at 48 kHz mono.
                std::thread::park_timeout(std::time::Duration::from_millis(2));
            })
            .ok()
            .map(|h| h.thread().clone())
    });
    if let Some(t) = t {
        t.unpark();
    }
}

/// Runs an XMA command of the unit's (`word`: the command's words); false for another kind.
pub(super) fn command(kind: u32, word: &dyn Fn(usize) -> Option<u32>) -> bool {
    let x = XMA.read().unwrap_or_else(|e| e.into_inner());
    match kind {
        ENABLE_XMA => x.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => x.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..x.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    if kind == ENABLE_XMAS { x.enable(i) } else { x.disable(i) }
                }
            }
        }
        ADVANCE_XMA_READ => x.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the one context array, and the audio memory's device addresses with
    /// the module's other tests.
    use super::super::tests::NUMBERING as ONE;

    /// A context enabled over an input that holds no frame: the unit's "input invalid" status
    /// is set, its error bit with it, and nothing is written; a context whose buffers lie in
    /// no audio memory is left alone (counted), never read through.
    #[test]
    fn an_enabled_context_without_input_reports_it_and_one_outside_audio_memory_is_not_read() {
        let _one = lock(&ONE);
        unsafe {
            // Audio memory: 2 contexts, one 2 KiB packet of zeros (no frame starts in it), a ring.
            let mut block = 0;
            assert_eq!(super::super::alloc(&mut block, 0, 0x4000, 0, 0), 0);
            let device = super::super::map_virtual(block);
            let ctx = block as *mut u32;
            contexts(block, 2);
            let c = Context(ctx);
            // Context 0: input 0 of 1 packet, valid; a ring of 4 blocks with room; 48 kHz mono.
            c.set(0, 1 | 1 << 20 | 4 << 22);
            c.set(1, 3 << 27 | 1 << 31);
            c.set(5, device + 0x1000);
            c.set(7, device + 0x2000);
            // Context 1: the same, its buffers at device addresses of no block.
            let d = Context(ctx.add(16));
            d.set(0, 1 | 1 << 20 | 4 << 22);
            d.set(1, 3 << 27 | 1 << 31);
            d.set(5, 0xf000_0000);
            d.set(7, 0xf100_0000);
            let before = NO_MEMORY.get();
            let x = XMA.read().unwrap();
            for index in 0..2 {
                *lock(&x.voices[index]) = Some(Voice::new(Context(ctx.add(16 * index))));
            }
            x.pump();
            assert_eq!(c.field(0, 20, 2), 0, "the input with no frame is used up");
            assert_eq!((c.field(2, 26, 5), c.field(2, 31, 1)), (INPUT_INVALID, 1), "and the status says so");
            assert_eq!(c.field(0, 27, 5), 0, "nothing was written to the ring");
            assert!(NO_MEMORY.get() > before, "the context outside audio memory is counted");
            assert_eq!(d.field(0, 20, 1), 0, "its input is dropped, not read");
            drop(x);
            contexts(0, 0);
            assert_eq!(super::super::free(block), 0);
        }
    }

    /// The read place and skip a context shows are those of the first block the game has not
    /// taken, however far ahead the ring was filled: a context enabled next from those words
    /// (as the game does) goes on with the very next sample.
    #[test]
    fn a_context_shows_the_place_the_game_has_listened_to_not_the_decoders() {
        let _one = lock(&ONE);
        unsafe {
            let mut block = 0;
            assert_eq!(super::super::alloc(&mut block, 0, 0x4000, 0, 0), 0);
            let device = super::super::map_virtual(block);
            contexts(block, 1);
            let c = Context(block as *mut u32);
            // No input left; a ring of 23 blocks with room; mono; the game's place: bit 4000, skip 1.
            c.set(0, 23 << 22);
            c.set(1, 4 << 20 | 1 << 24 | 3 << 27 | 1 << 31);
            c.set(2, 4000);
            c.set(7, device + 0x1000);
            let x = XMA.read().unwrap();
            let mut voice = Voice::new(c);
            voice.ended = true;
            // Decoded ahead: 40 subframes, subframe n from frame n / 4 (at bit 1000 a frame), each
            // sample its subframe's number + 1.
            voice.subs = (0..40u32).map(|n| (Origin { bit: 4000 + 1000 * (n / 4), sub: (n % 4) as u8 }, vec![n as i16 + 1; SAMPLES_PER_BLOCK])).collect();
            *lock(&x.voices[0]) = Some(voice);
            x.pump();
            assert_eq!((c.field(0, 27, 5), c.field(1, 31, 1)), (0, 0), "the ring is full: 23 blocks");
            assert_eq!((c.field(2, 0, 26), c.field(1, 24, 3)), (4000, 0), "nothing taken yet: the first block's place");
            // The game takes 6 blocks: the place is the seventh subframe's (frame 1, subframe 2).
            assert!(command(ADVANCE_XMA_READ, &|w| Some(if w == 0 { 0 } else { 6 })));
            assert_eq!((c.field(9, 0, 5), c.field(2, 0, 26), c.field(1, 24, 3)), (6, 5000, 2));
            x.pump();
            assert_eq!(c.field(0, 27, 5), 6, "6 more blocks written, full again");
            // The rest of the ring taken (23): the place is the 30th subframe's, which the
            // disable leaves in the context for the next one.
            assert!(command(ADVANCE_XMA_READ, &|w| Some(if w == 0 { 0 } else { 23 })));
            drop(x);
            assert!(command(DISABLE_XMA, &|_| Some(0)));
            assert_eq!((c.field(2, 0, 26), c.field(1, 24, 3)), (4000 + 1000 * (29 / 4), 29 % 4), "the first sample not taken");
            let ring = std::slice::from_raw_parts((block + 0x1000) as *const i16, 23 * SAMPLES_PER_BLOCK);
            assert_eq!((ring[0], ring[5 * SAMPLES_PER_BLOCK], ring[6 * SAMPLES_PER_BLOCK]), (24, 29, 7), "blocks 0-5 hold subframes 24-29, block 6 still the seventh");
            contexts(0, 0);
            assert_eq!(super::super::free(block), 0);
        }
    }

    /// The commands by kind: enable and disable by index and by mask, a read moved on.
    #[test]
    fn the_units_commands_reach_their_contexts() {
        let _one = lock(&ONE);
        unsafe {
            let mut block = 0;
            assert_eq!(super::super::alloc(&mut block, 0, 0x1000, 0, 0), 0);
            contexts(block, 40);
            let on = |i: usize| lock(&XMA.read().unwrap().voices[i]).is_some();
            assert!(command(ENABLE_XMA, &|_| Some(3)) && on(3));
            assert!(command(DISABLE_XMA, &|_| Some(3)) && !on(3));
            // By mask: bits 1 and 33.
            assert!(command(ENABLE_XMAS, &|w| Some(2 >> (w * 0))) && on(1) && on(33));
            assert!(command(DISABLE_XMAS, &|w| Some(if w == 1 { 2 } else { 0 })) && on(1) && !on(33));
            // A ring of 8 blocks read up to block 6, moved on by 3: block 1, with room again.
            let c = Context((block + 5 * CONTEXT_BYTES) as *mut u32);
            c.set(0, 8 << 22);
            c.set(9, 6);
            assert!(command(ADVANCE_XMA_READ, &|w| Some(if w == 0 { 5 } else { 3 })));
            assert_eq!((c.field(9, 0, 5), c.field(1, 31, 1)), (1, 1));
            assert!(!command(2, &|_| Some(0)), "another kind is not ours");
            assert!(command(ENABLE_XMA, &|_| Some(4000)), "an index past the array changes nothing");
            contexts(0, 0);
            assert_eq!(super::super::free(block), 0);
        }
    }
}
