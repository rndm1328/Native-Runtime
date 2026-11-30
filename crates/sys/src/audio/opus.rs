//! Sound: the game's Opus voices decoded by Windows' in-box Opus decoder (Media Foundation),
//! with `VICTORY_SOUND=1`; off, every voice command gets an empty result (mod.rs).
//! exe: X-492..X-495, X-503 (request E-05).
//!
//! The game submits one Opus packet a command (without its u16 length prefix, at most 0x280
//! bytes) and wants 960 float samples a channel back in its voice's 0x1e00-byte output buffer:
//! from the buffer's start, a stereo packet interleaved. The record names the room there in
//! bytes at +0x34 (0xf00 for a mono packet, 0x1e00 for a stereo one: 960 frames of float a
//! channel), beside the rate (48,000.0 at +0x1c) and the frame count (960 at +0x24): read from
//! the records of run s1 (X-503 took +0x34 for the half a mono packet goes to, and every mono
//! packet was written 0xf00 bytes in, past what the game's mixer reads). The result {3, id, +0x34 bytes written}
//! hands the samples to the game's own mixer. A start resets the voice's decoder. The commands
//! run in order on one worker beside the game's threads; nothing waits on them.

use std::collections::HashMap;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Mutex, OnceLock};

use windows::core::GUID;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::*;

static DECODED: host::Counter = host::Counter::new("sys: sound: Opus packets decoded (Windows' decoder)");
static MONO: host::Counter = host::Counter::new("sys: sound: mono packets (from the buffer's start)");
static SHORT_ROOM: host::Counter = host::Counter::new("sys: sound: packets whose record gives less room than a packet's 960 frames (the first logged)");
static STEREO: host::Counter = host::Counter::new("sys: sound: stereo packets (interleaved from the buffer's start)");
static FAILED: host::Counter = host::Counter::new("sys: sound: packets not decoded (0 bytes reported; the first of each logged)");
static CUT: host::Counter = host::Counter::new("sys: sound: packets handed back short of their decoded frames (the record's first frame or frame count: preroll, or a stream's or loop's end)");
static RESETS: host::Counter = host::Counter::new("sys: sound: voice decoders reset by a start");

/// The game's output buffer per voice: two 0xf00 halves (X-493).
const OUT_BYTES: usize = 0x1e00;
/// The largest packet the game copies for a command (X-493).
const PACKET_MAX: usize = 0x280;

/// Sound is on: the decode answers the unit's commands.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SOUND").as_deref() == Ok("1"))
}

type Id = [u8; super::ID_BYTES];
fn stream(id: &Id) -> u32 {
    u32::from_le_bytes(id[4..8].try_into().unwrap())
}

enum Cmd {
    Start(Id),
    /// `room`: the output buffer's bytes, as the record names them. `first` and `frames`: the
    /// kit's firstFrameIndex and frameCount (the output is the packet's frames from `first`
    /// up to `frames`: a preroll packet names all of its frames as skipped and makes none;
    /// 0xffffffff frames: no cut). `pitch`: the record's target pitch, handed back.
    Submit { id: Id, src: usize, len: usize, out: usize, room: usize, first: usize, frames: usize, pitch: f32 },
    Stop(Id),
}

/// Takes command `cmd` (the record the game enqueues) onto the worker. True when taken; false
/// for a type the decode does not run (the silent unit answers it).
pub(super) fn enqueue(cmd: *const u8) -> bool {
    // SAFETY: the game's command record (0x38..0x40 bytes, X-493..X-495).
    let (kind, id) = unsafe { (*(cmd as *const u32), std::ptr::read_unaligned(cmd as *const Id)) };
    let c = match kind {
        1 => Cmd::Start(id),
        3 => unsafe {
            // Diag: the first submit records as the game wrote them (the fields' places are read
            // from their sizes: X-503), with the packet's first bytes.
            static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                let w: Vec<u32> = (0..16).map(|i| std::ptr::read_unaligned(cmd.add(4 * i) as *const u32)).collect();
                let src = std::ptr::read_unaligned(cmd.add(0x2c) as *const u64) as usize;
                let head: Vec<u8> = if src != 0 { std::slice::from_raw_parts(src as *const u8, 4).to_vec() } else { Vec::new() };
                host::log!("sys: sound: submit record {w:x?}; packet starts {head:x?}");
            }
            Cmd::Submit {
                id,
                pitch: std::ptr::read_unaligned(cmd.add(0x1c) as *const f32),
                first: std::ptr::read_unaligned(cmd.add(0x20) as *const u32) as usize,
                frames: std::ptr::read_unaligned(cmd.add(0x24) as *const u32) as usize,
                len: *(cmd.add(0x28) as *const u32) as usize,
                src: std::ptr::read_unaligned(cmd.add(0x2c) as *const u64) as usize,
                room: *(cmd.add(0x34) as *const u32) as usize,
                out: std::ptr::read_unaligned(cmd.add(0x38) as *const u64) as usize,
            }
        },
        5 => Cmd::Stop(id),
        _ => return false,
    };
    static WORKER: OnceLock<Mutex<Sender<Cmd>>> = OnceLock::new();
    let tx = WORKER.get_or_init(|| {
        let (tx, rx) = channel::<Cmd>();
        std::thread::Builder::new()
            .name("sound decode".into())
            .spawn(move || {
                let mut voices: HashMap<u32, Voice> = HashMap::new();
                unsafe {
                    let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
                    if let Err(e) = MFStartup(MF_VERSION, MFSTARTUP_LITE) {
                        host::log!("sys: sound: Media Foundation refused to start: {e}");
                    }
                }
                for c in rx {
                    run(&mut voices, c, &mut super::post);
                }
            })
            .expect("sys: sound: the decode worker");
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send(c);
    true
}

/// Runs one command, posting its results with `post`.
fn run(voices: &mut HashMap<u32, Voice>, c: Cmd, post: &mut dyn FnMut(super::Done)) {
    match c {
        Cmd::Start(id) => {
            if voices.remove(&stream(&id)).is_some() {
                RESETS.hit();
            }
            post(super::Done::of(id));
        }
        // The kit's Reset (type 5): the stream's decoder back in its activated state. Its one
        // result; the id is freed by the game's own Deactivate (type 2, answered in mod.rs),
        // which run bt1 shows it sends for every stream it activates (12,022 for 12,103).
        Cmd::Stop(id) => {
            voices.remove(&stream(&id));
            post(super::Done::of(id));
        }
        Cmd::Submit { id: head, src, len, out, room, first, frames, pitch } => {
            let id = stream(&head);
            let mut made = 0usize;
            let bytes = if len == 0 || len > PACKET_MAX || src == 0 || out == 0 {
                fail(&format!("voice {id}: packet of {len} bytes at {src:#x}, output {out:#x}"));
                0
            } else {
                // SAFETY: the game's packet copy and output buffer in the unit's memory (X-493).
                let packet = unsafe { std::slice::from_raw_parts(src as *const u8, len) };
                let ch = if packet[0] & 4 != 0 { 2 } else { 1 };
                // From the buffer's start, within the room the record names (never past the
                // voice's whole buffer).
                let room = room.min(OUT_BYTES);
                if room < 960 * 4 * ch as usize && SHORT_ROOM.hit() <= 4 {
                    host::log!("sys: sound: voice {id}: a {ch}-channel packet with room for {room} bytes");
                }
                let dst = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, room / 4) };
                // The whole packet is decoded (the decoder's state needs every one); what the
                // game is handed is its frames from `first` up to `frames`.
                let mut all = [0f32; 960 * 2];
                match voice(voices, id, ch).and_then(|v| v.decode(packet, &mut all)) {
                    Ok(n) => {
                        DECODED.hit();
                        let ch = ch as usize;
                        let end = (n / ch).min(frames);
                        let start = first.min(end);
                        if start != 0 || end != n / ch {
                            CUT.hit();
                        }
                        let kept = &all[start * ch..end * ch];
                        let k = kept.len().min(dst.len());
                        dst[..k].copy_from_slice(&kept[..k]);
                        made = k / ch;
                        super::OPUS_LEVEL.add(dst[..k].iter().copied());
                        if ch == 2 {
                            STEREO.hit();
                        } else {
                            MONO.hit();
                        }
                        k * 4
                    }
                    Err(e) => {
                        voices.remove(&id);
                        fail(&format!("voice {id}: {e}"));
                        0
                    }
                }
            };
            post(super::Done { id: head, frames: made as u32, bytes: bytes as u32, out: out as u64, pitch, in_len: len as u32, input: src as u64 });
        }
    }
}

fn fail(what: &str) {
    if FAILED.hit() <= 8 {
        host::log!("sys: sound: a packet not decoded: {what}");
    }
}

/// The voice's decoder for `ch` channels, made (or remade for another count) as needed.
fn voice(voices: &mut HashMap<u32, Voice>, id: u32, ch: u32) -> windows::core::Result<&mut Voice> {
    if voices.get(&id).is_none_or(|v| v.ch != ch) {
        voices.insert(id, Voice::new(ch)?);
    }
    Ok(voices.get_mut(&id).unwrap())
}

/// Windows' Opus decoder for one voice: raw packets in (no Ogg, no header), float out.
pub(super) struct Voice {
    t: IMFTransform,
    act: IMFActivate,
    ch: u32,
}

impl Drop for Voice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.act.ShutdownObject();
        }
    }
}

impl Voice {
    pub(super) fn new(ch: u32) -> windows::core::Result<Voice> {
        // MFAudioFormat_Opus: the wave-format tag 0x704F as a media subtype.
        let opus = GUID::from_values(0x0000_704F, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]);
        unsafe {
            let input = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Audio, guidSubtype: opus };
            let mut acts: *mut Option<IMFActivate> = std::ptr::null_mut();
            let mut n = 0u32;
            MFTEnumEx(MFT_CATEGORY_AUDIO_DECODER, MFT_ENUM_FLAG_ALL, Some(&input), None, &mut acts, &mut n)?;
            let all: Vec<Option<IMFActivate>> = (0..n as usize).map(|i| std::ptr::read(acts.add(i))).collect();
            CoTaskMemFree(Some(acts as *const _));
            let act = all.into_iter().flatten().next().ok_or_else(|| windows::core::Error::new(windows::Win32::Foundation::E_NOINTERFACE, "no Opus decoder on this system"))?;
            let t: IMFTransform = act.ActivateObject()?;
            let it = MFCreateMediaType()?;
            it.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
            it.SetGUID(&MF_MT_SUBTYPE, &opus)?;
            it.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, ch)?;
            it.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, 48000)?;
            t.SetInputType(0, &it, 0)?;
            let mut k = 0;
            loop {
                let ot = t.GetOutputAvailableType(0, k)?;
                if ot.GetGUID(&MF_MT_SUBTYPE)? == MFAudioFormat_Float {
                    t.SetOutputType(0, &ot, 0)?;
                    break;
                }
                k += 1;
            }
            Ok(Voice { t, act, ch })
        }
    }

    /// Decodes one packet into `dst` (interleaved floats): the floats written.
    pub(super) fn decode(&mut self, packet: &[u8], dst: &mut [f32]) -> windows::core::Result<usize> {
        unsafe {
            let mb = MFCreateMemoryBuffer(packet.len() as u32)?;
            let mut q = std::ptr::null_mut();
            mb.Lock(&mut q, None, None)?;
            std::ptr::copy_nonoverlapping(packet.as_ptr(), q, packet.len());
            mb.Unlock()?;
            mb.SetCurrentLength(packet.len() as u32)?;
            let s = MFCreateSample()?;
            s.AddBuffer(&mb)?;
            self.t.ProcessInput(0, &s, 0)?;
            let info = self.t.GetOutputStreamInfo(0)?;
            let mut n = 0;
            loop {
                let mut buf = [MFT_OUTPUT_DATA_BUFFER::default()];
                if info.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 == 0 {
                    let o = MFCreateSample()?;
                    o.AddBuffer(&MFCreateMemoryBuffer(info.cbSize.max(OUT_BYTES as u32))?)?;
                    buf[0].pSample = std::mem::ManuallyDrop::new(Some(o));
                }
                let mut status = 0u32;
                let r = self.t.ProcessOutput(0, &mut buf, &mut status);
                // Every output sample and event is released, whatever the answer (one kept a
                // packet exhausts the process: lane E's scratch decoder).
                let sample = std::mem::ManuallyDrop::take(&mut buf[0].pSample);
                drop(std::mem::ManuallyDrop::take(&mut buf[0].pEvents));
                match r {
                    Ok(()) => {
                        let Some(sample) = sample else { continue };
                        let b = sample.ConvertToContiguousBuffer()?;
                        let (mut p, mut len) = (std::ptr::null_mut(), 0u32);
                        b.Lock(&mut p, None, Some(&mut len))?;
                        let got = std::slice::from_raw_parts(p as *const f32, len as usize / 4);
                        let k = got.len().min(dst.len() - n);
                        dst[n..n + k].copy_from_slice(&got[..k]);
                        n += k;
                        b.Unlock()?;
                    }
                    Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(n),
                    Err(e) => return Err(e),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real packets from the game's audio (read from the owner's dump at test time; the case
    /// file names the entry): every packet decodes to 960 floats a channel, and the mono
    /// command writes them from the buffer's start, within the room the record names, with the
    /// result bytes the game reads.
    #[test]
    fn real_packets_decode_from_the_start_of_the_room_the_command_names() {
        let case = host::paths::sites_dir().parent().unwrap().join(r"cases\sys\opus.txt");
        let Ok(text) = std::fs::read_to_string(&case) else {
            eprintln!("no case file at {}: skipped", case.display());
            return;
        };
        // `pack file`, `offset` (hex), `size`: one mono stream's data chunk, 0x800 blocks.
        let mut kv = HashMap::new();
        for l in text.lines().filter(|l| !l.starts_with('#')) {
            let mut it = l.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                kv.insert(k.to_string(), v.to_string());
            }
        }
        let path = host::paths::game_dir().join(&kv["file"]);
        let Ok(mut f) = std::fs::File::open(&path) else {
            eprintln!("no game file at {}: skipped", path.display());
            return;
        };
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(u64::from_str_radix(kv["offset"].trim_start_matches("0x"), 16).unwrap())).unwrap();
        let mut data = vec![0u8; kv["size"].parse().unwrap()];
        f.read_exact(&mut data).unwrap();
        let mut packets = Vec::new();
        for blk in data.chunks(0x800) {
            let mut o = 0;
            while o + 2 <= blk.len() {
                let n = u16::from_le_bytes([blk[o], blk[o + 1]]) as usize;
                if n == 0 {
                    break;
                }
                packets.push(blk[o + 2..o + 2 + n].to_vec());
                o += 2 + n;
            }
        }
        assert!(packets.len() > 4, "{} packets", packets.len());
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            MFStartup(MF_VERSION, MFSTARTUP_LITE).unwrap();
        }
        let mut v = Voice::new(1).unwrap();
        let mut out = vec![0f32; OUT_BYTES / 4];
        let mut energy = 0f32;
        for p in &packets {
            let n = v.decode(p, &mut out).unwrap();
            assert_eq!(n, 960);
            energy += out[..n].iter().map(|x| x * x).sum::<f32>();
        }
        assert!(energy > 0.0, "the stream is not silence");
        // Through the command path: a start, then packet 1 with a mono record's room (0xf00 bytes).
        let unit = vec![0u8; 0x14000 + OUT_BYTES].into_boxed_slice();
        let base = Box::leak(unit).as_mut_ptr() as usize;
        let (src, outb) = (base, base + 0x14000);
        unsafe { std::ptr::copy_nonoverlapping(packets[1].as_ptr(), src as *mut u8, packets[1].len()) };
        let mut voices = HashMap::new();
        let mut posted = Vec::new();
        let mut post = |d: super::super::Done| posted.push((d.kind(), d.stream(), d.bytes));
        let id = |kind: u32| {
            let mut id = [0u8; super::super::ID_BYTES];
            id[..4].copy_from_slice(&kind.to_le_bytes());
            id[4] = 9;
            id
        };
        run(&mut voices, Cmd::Start(id(1)), &mut post);
        run(&mut voices, Cmd::Submit { id: id(3), src, len: packets[1].len(), out: outb, room: 0xf00, first: 0, frames: u32::MAX as usize, pitch: 1.0 }, &mut post);
        let written = unsafe { std::slice::from_raw_parts(outb as *const f32, OUT_BYTES / 4) };
        assert!(written[..960].iter().any(|&x| x != 0.0), "the samples are at the buffer's start");
        assert!(written[960..].iter().all(|&x| x == 0.0), "nothing past the room the record names");
        assert_eq!(posted, [(1, 9, 0), (3, 9, 3840)], "start, then submit with 960 floats' bytes");
    }
}
