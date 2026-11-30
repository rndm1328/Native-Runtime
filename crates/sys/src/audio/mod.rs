//! Audio on the PC. The game's own mixer and its WASAPI Spatial Audio output (Windows' own,
//! reached by the game through COM, X-538..X-540) are kept; what the console's audio imports
//! did is answered here: memory blocks, the Opus decode (Windows' Media Foundation decoder,
//! `opus.rs`, with `VICTORY_SOUND=1`), and the effect round trip (`dsp.rs`).
//! With the switch off, voice commands are answered with empty results (counted), so the
//! game's 256 voice ids come back and nothing sounds.
//! Named gaps:
//! - the effect the console's DSP applies (B is A, counted);
//! - XMA2 voices (no Windows decoder; E-10);
//! - the AcpHal object's other slots, which stop loudly.
//! exe: X-260..X-266 (request A-06).

mod dsp;
mod meter;
mod opus;
mod shape;
mod xma;

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

static HEAPS: host::Counter = host::Counter::new("sys: audio heaps made (PC memory)");
static ALLOCS: host::Counter = host::Counter::new("sys: audio memory blocks handed out");
static COMMANDS: host::Counter = host::Counter::new("sys: audio commands answered with empty results (VICTORY_SOUND off: no decode)");
static DSP: host::Counter = host::Counter::new("sys: audio effect calls answered (the round trip with VICTORY_SOUND=1, else nothing)");

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
    fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32;
    fn CreateEventW(attributes: usize, manual: i32, set: i32, name: usize) -> usize;
    fn SetEvent(event: usize) -> i32;
}
#[link(name = "kernelbase", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc2(process: isize, addr: usize, size: usize, kind: u32, protect: u32, params: *mut [u64; 2], count: u32) -> usize;
}

/// Diag: the level of the signal at one place of the sound path (full scale 1.0), summed until
/// the speaker meter's thread reads and logs it (`meter.rs`).
pub(super) struct Level(Mutex<(f64, f32, u64)>);
impl Level {
    pub(super) const fn new() -> Level {
        Level(Mutex::new((0.0, 0.0, 0)))
    }
    pub(super) fn add(&self, samples: impl Iterator<Item = f32>) {
        let (mut energy, mut peak, mut n) = (0f64, 0f32, 0u64);
        for x in samples {
            energy += x as f64 * x as f64;
            peak = peak.max(x.abs());
            n += 1;
        }
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *g = (g.0 + energy, g.1.max(peak), g.2 + n);
    }
    /// (rms, peak, samples) since the last call.
    pub(super) fn take(&self) -> (f64, f32, u64) {
        let (energy, peak, n) = std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()));
        (if n == 0 { 0.0 } else { (energy / n as f64).sqrt() }, peak, n)
    }
}
/// What the XMA voices wrote into the game's rings, and what the Opus voices handed back.
pub(super) static XMA_LEVEL: Level = Level::new();
pub(super) static OPUS_LEVEL: Level = Level::new();

/// Zeroed memory at any power-of-two alignment: past the 64 KiB Windows gives every
/// allocation, through VirtualAlloc2's address requirements.
fn zeroed_aligned(size: usize, align: usize) -> usize {
    if align <= 0x10000 {
        return zeroed(size);
    }
    // MEM_ADDRESS_REQUIREMENTS {lowest, highest, alignment}; MEM_EXTENDED_PARAMETER {type 1, it}.
    let mut req = [0usize, 0, align];
    let mut p = [1u64, req.as_mut_ptr() as u64];
    unsafe { VirtualAlloc2(-1, 0, size.max(1), 0x3000, 0x04, &mut p, 1) }
}

fn zeroed(size: usize) -> usize {
    unsafe { VirtualAlloc(0, size.max(1), 0x3000, 0x04) }
}

/// A token for a handle the game keeps and hands back.
fn token() -> usize {
    Box::leak(Box::new([0u64; 4])) as *const _ as usize
}

// ApuCreateHeap(size, ...) -> HRESULT.
pub(crate) unsafe extern "system" fn create_heap(size: usize, x: u32) -> i32 {
    HEAPS.hit();
    host::log!("sys: audio heap of {} MiB ({x:#x}): blocks are PC memory of their own", size >> 20);
    0
}

// ApuAlloc(out address, heap, size, alignment, kind) -> HRESULT: zeroed memory at the
// alignment asked (any power of two).
pub(crate) unsafe extern "system" fn alloc(out: *mut usize, _heap: usize, size: u32, align: u32, kind: u32) -> i32 {
    if out.is_null() || (align != 0 && !align.is_power_of_two()) {
        return 0x8007_0057u32 as i32;
    }
    let p = zeroed_aligned(size as usize, align as usize);
    if ALLOCS.hit() <= 4 {
        host::log!("sys: audio block {size:#x} bytes, alignment {align:#x}, kind {kind} at {p:#x}");
    }
    map_block(p, size as usize);
    *out = p;
    if p == 0 { 0x8007_000eu32 as i32 } else { 0 }
}

// ApuFree(address) -> HRESULT.
pub(crate) unsafe extern "system" fn free(p: usize) -> i32 {
    if p != 0 {
        unmap(p);
        VirtualFree(p, 0, 0x8000);
    }
    0
}

// AcpHalAllocateShapeContexts(contexts) -> HRESULT. The game zeroes the first 16 bytes, puts
// the count it wants at +0x10 and then clears count * 64 bytes at the pointer at +0x38; every
// pointer slot from +0x18 to +0x38 gets zeroed memory of that size.
pub(crate) unsafe extern "system" fn allocate_shape_contexts(c: *mut u8) -> i32 {
    if c.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let count = *(c.add(0x10) as *const u32) as usize;
    let mut kept = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    for off in (0x18..=0x38).step_by(8) {
        let p = zeroed(count * 64);
        map_block(p, count * 64);
        kept.push(p);
        *(c.add(off) as *mut usize) = p;
    }
    // The array at +0x38 is the XMA contexts' (the count at +0x10 is theirs: the fifth of six
    // kinds, 64 bytes each): with sound on, the decode fills what the game enables there.
    let xma = *(c.add(0x38) as *const usize);
    if opus::on() {
        shape::contexts(xma, count);
    }
    host::log!("sys: audio shape contexts: {count} ({})", if opus::on() { "XMA voices decoded" } else { "silent" });
    0
}
/// The shape-context blocks handed out, freed at release.
static SHAPES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

// AcpHalReleaseShapeContexts(): frees what allocate handed out. The game calls it with no
// arguments at audio shutdown and does not look at the result (exe: ANSWERS.tsv row
// AcpHalReleaseShapeContexts; read at its caller).
pub(crate) unsafe extern "system" fn release_shape_contexts(_c: *mut u8) -> i32 {
    shape::contexts(0, 0);
    for p in SHAPES.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        if p != 0 {
            unmap(p);
            VirtualFree(p, 0, 0x8000);
        }
    }
    0
}

// AcpHalCreate(out object): an object whose first method is (this, a, b) and third
// (this, kind, mask, -1, &size, 0), both answered success.
unsafe extern "system" fn hal_first(_this: usize, a: u32, b: u32) -> i32 {
    host::log!("sys: audio unit method 0 ({a:#x}, {b:#x})");
    0
}
// The third method is the coprocessor's command submit: (this, command, id, frame (-1: now),
// the command's words, a device address to set once done or 0). The XMA commands run on the
// contexts (`shape.rs`); every other kind is acknowledged, each kind logged once.
unsafe extern "system" fn hal_third(_this: usize, kind: u32, id: u64, frame: u32, data: *const u32, notify: u32) -> i32 {
    let word = |at: usize| (!data.is_null()).then(|| unsafe { data.add(at).read_unaligned() });
    shape::seen(kind, frame, notify);
    if !(opus::on() && shape::command(kind, &word)) {
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if kind < 64 && SEEN.fetch_or(1 << kind, std::sync::atomic::Ordering::Relaxed) & 1 << kind == 0 {
            host::log!("sys: audio unit method 2: the first command of kind {kind} (id {id:#x}, first word {:#x?}): acknowledged, nothing done", word(0));
        }
    }
    // Done at once: the word the game named is set, as the unit sets it when a command completes.
    if notify != 0 {
        if let Some(p) = device_bytes(notify, 4) {
            (p as *mut u32).write_volatile(1);
        }
    }
    0
}
pub(crate) unsafe extern "system" fn hal_release(_this: usize) -> i32 {
    0
}
// (this) only, the first call of the audio release path; the result is not read. The game then
// sets its own event and sleeps while a count it zeroed at create is above zero. Nothing writes
// that count but the zeroing (exe read: no other reference, and the pointers taken near it go
// only to AcpHalCreate and XApuConnect, ours, which write their out values alone): no wait.
pub(crate) unsafe extern "system" fn hal_stop(_this: usize) -> i32 {
    0
}
/// The AcpHal object's written methods, by slot.
pub(crate) fn hal_slot(i: usize) -> Option<usize> {
    Some(match i {
        0 => hal_first as *const () as usize,
        1 => hal_stop as *const () as usize,
        2 => hal_third as *const () as usize,
        // On the release path, just before the game drops the object; the result is not
        // read (exe: ANSWERS.tsv, AcpHal object slot 5). Nothing of ours to let go.
        5 => hal_release as *const () as usize,
        _ => return None,
    })
}
pub(crate) unsafe extern "system" fn hal_create(out: *mut usize) -> i32 {
    static OBJ: OnceLock<usize> = OnceLock::new();
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    *out = *OBJ.get_or_init(|| {
        let mut table: Vec<usize> = (0..32).map(|i| hal_slot(i).unwrap_or_else(|| host::unwritten("sys: audio unit (AcpHal object)", &format!("slot {i}")) as usize)).collect();
        host::listen_table("acphal object", &mut table);
        Box::leak(Box::new([crate::runtime::guarded_table(&table), 0])) as *const _ as usize
    });
    0
}

// XApuConnect(parameters, out {base, result-ready event}, out handle) -> HRESULT, as the kit's
// header declares it. The parameters are the game's own (packed dwords: process type, streams
// at most, commands queued a stream, the bytes the base must hold, frames an output, options:
// 8 asks for the event) and are only read. The game copies audio to base + slot * 0x280 and
// points commands at base + 0x14000 + slot * 0x1e00 (X-261).
pub(crate) unsafe extern "system" fn apu_connect(params: *const u32, data: *mut usize, handle: *mut usize) -> i32 {
    let p = |i: usize| if params.is_null() { 0 } else { unsafe { params.add(i).read_unaligned() } };
    let (process, streams, queued, length, frames, options) = (p(0), p(1), p(2), p(3), p(4), p(5));
    if !handle.is_null() {
        *handle = token();
    }
    // What the game asked for, and never less than the 256 voices' 2 MiB with room to spare.
    let bytes = (length as usize).max(4 << 20);
    if !data.is_null() {
        *data = zeroed(bytes);
        map_block(*data, bytes);
        // The event the game waits on for results, where it asked for one: set at each result
        // of a command that carries the signal option.
        let event = if options & 8 != 0 { CreateEventW(0, 0, 0, 0) } else { 0 };
        std::ptr::write_unaligned(data.add(1), event);
        READY.store(event, std::sync::atomic::Ordering::Relaxed);
    }
    if opus::on() {
        meter::start();
    }
    host::log!("sys: audio processor connected: process type {process}, at most {streams} streams, {queued} commands queued a stream, {length:#x} bytes asked for the base ({bytes:#x} given), {frames} frames an output, options {options:#x}");
    0
}
/// The result-ready event handed to the game at the connect (0: it asked for none).
static READY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) unsafe extern "system" fn apu_disconnect(_h: usize) -> i32 {
    0
}
/// The command's id as the game enqueued it (the kit's XApuCommandId, packed): type at +0,
/// stream at +4, sequence at +8, options at +0xc (1: signal the event at completion), the
/// game's context at +0x10. A result hands it back as it came.
pub(super) const ID_BYTES: usize = 0x18;
/// The result record the game hands XApuDequeueResult (the kit's XApuResult, packed): the
/// command's id at +0, state +0x18, state data +0x1c, execution time +0x24, error +0x2c,
/// output frames +0x30, output bytes +0x34 (exe: X-495), the output +0x38, the pitch +0x40,
/// input bytes +0x44, the input +0x48.
const RESULT_BYTES: usize = 0x50;

/// One result: the command's id with what its processing made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Done {
    pub id: [u8; ID_BYTES],
    /// Frames and bytes written at `out` (a submit's; 0 for the rest).
    pub frames: u32,
    pub bytes: u32,
    pub out: u64,
    pub pitch: f32,
    pub in_len: u32,
    pub input: u64,
}

impl Done {
    /// The result of a command that made no output: its id alone.
    pub(super) fn of(id: [u8; ID_BYTES]) -> Done {
        Done { id, frames: 0, bytes: 0, out: 0, pitch: 0.0, in_len: 0, input: 0 }
    }
    pub(super) fn kind(&self) -> u32 {
        u32::from_le_bytes(self.id[..4].try_into().unwrap())
    }
    pub(super) fn stream(&self) -> u32 {
        u32::from_le_bytes(self.id[4..8].try_into().unwrap())
    }
    fn record(&self) -> [u8; RESULT_BYTES] {
        let mut r = [0u8; RESULT_BYTES];
        r[..ID_BYTES].copy_from_slice(&self.id);
        r[0x30..0x34].copy_from_slice(&self.frames.to_le_bytes());
        r[0x34..0x38].copy_from_slice(&self.bytes.to_le_bytes());
        r[0x38..0x40].copy_from_slice(&self.out.to_le_bytes());
        r[0x40..0x44].copy_from_slice(&self.pitch.to_le_bytes());
        r[0x44..0x48].copy_from_slice(&self.in_len.to_le_bytes());
        r[0x48..0x50].copy_from_slice(&self.input.to_le_bytes());
        r
    }
}

/// Results waiting for the game, in command order.
static RESULTS: Mutex<VecDeque<Done>> = Mutex::new(VecDeque::new());

/// A result for the game (lane E's decode posts its own, in command order); the event the game
/// was handed is set where the command asked for it.
fn post(done: Done) {
    let signal = done.id[0xc] & 1 != 0;
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push_back(done);
    let event = READY.load(std::sync::atomic::Ordering::Relaxed);
    if signal && event != 0 {
        unsafe { SetEvent(event) };
    }
}

/// Diag: the commands by type, and the first ones as the game sent them.
static APU_KINDS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
pub(super) fn apu_kinds() -> String {
    let all: Vec<String> = APU_KINDS.iter().enumerate().map(|(k, n)| (k, n.load(std::sync::atomic::Ordering::Relaxed))).filter(|x| x.1 != 0).map(|(k, n)| format!("{k} x {n}")).collect();
    format!("the processor's commands by type: {}", all.join(", "))
}

// XApuEnqueueCommand(handle, command, 0) -> HRESULT, never checked (X-263). The command's first
// words are its type and voice id: 1 start, 3 submit, 5 stop. Nothing is played; each is
// answered as the game handles it (X-264): start {1, id}, submit {3, id}, stop {5, id} and
// {2, id}, which frees the id.
pub(crate) unsafe extern "system" fn apu_enqueue(_h: usize, cmd: *const u32, _x: usize) -> i32 {
    if cmd.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let (kind, id) = (*cmd, *cmd.add(1));
    // Diag: the commands by type, and the first 96 as they came (their id words, and a
    // submit's pitch ramp, pitch, first frame, frame count, input bytes and room).
    {
        use std::sync::atomic::Ordering::Relaxed;
        APU_KINDS[(kind as usize).min(7)].fetch_add(1, Relaxed);
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN.fetch_add(1, Relaxed) < 96 {
            let w = |i: usize| unsafe { cmd.add(i).read_unaligned() };
            let more = if kind == 3 { format!(": pitch ramp {}, pitch {}, first frame {}, frames {:#x}, input {:#x} bytes, room {:#x}", f32::from_bits(w(6)), f32::from_bits(w(7)), w(8), w(9), w(10), unsafe { (cmd as *const u8).add(0x34).cast::<u32>().read_unaligned() }) } else if kind == 1 { format!(": channels {}, start pitch {}", w(6), f32::from_bits(unsafe { (cmd as *const u8).add(0x28).cast::<u32>().read_unaligned() })) } else { String::new() };
            host::log!("sys: audio processor command type {kind} stream {id} sequence {} options {:#x}{more}", w(2), w(3));
        }
    }
    // Sound on (VICTORY_SOUND=1): lane E's decode runs start, submit and stop.
    if opus::on() && opus::enqueue(cmd as *const u8) {
        return 0;
    }
    silent(std::ptr::read_unaligned(cmd as *const [u8; ID_BYTES]));
    0
}

/// The answers without decode (sound off): each command gets the results the game handles.
fn silent(head: [u8; ID_BYTES]) {
    let done = Done::of(head);
    let (kind, id) = (done.kind(), done.stream());
    if COMMANDS.hit() <= 3 {
        host::log!("sys: audio command type {kind} voice {id} (silent)");
    }
    match kind {
        // 2 deactivate and 4 notify (the kit's five kinds: activate, deactivate, process,
        // notify, reset): one result each, as every command gets.
        // (5, the reset, is not a stop: the game's own type 2 frees the id, as with sound on.)
        1 | 2 | 3 | 4 | 5 => post(done),
        _ => {
            host::log!("sys: audio command of type {kind} (voice {id})");
            // Its plain result, as every command gets one.
            host::stop!("sys: an audio command of a type not read (X-263 names 1, 3 and 5)", post(done));
        }
    }
}
// XApuGetResultCount(handle, 0) -> how many results wait.
pub(crate) unsafe extern "system" fn apu_result_count(_h: usize, _x: usize) -> u32 {
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).len() as u32
}
// XApuDequeueResult(handle, out record) -> HRESULT: the oldest result, whole (`Done::record`).
pub(crate) unsafe extern "system" fn apu_dequeue(_h: usize, rec: *mut u32) -> i32 {
    let Some(done) = RESULTS.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
        return 0x8000_4005u32 as i32;
    };
    if !rec.is_null() {
        std::ptr::copy_nonoverlapping(done.record().as_ptr(), rec as *mut u8, RESULT_BYTES);
    }
    0
}

// ApuIsVirtualAddressValid(address, alignment) -> yes; ApuMapVirtualAddress(address) -> a
// "hardware address" the game stores (X-261) and may turn back into the pointer with
// ApuMapApuAddress(u32) -> pointer or null, which it checks (X-296). The SHAPE contexts name
// their packet and output buffers by such addresses (`shape.rs`), anywhere inside a block, so a
// block of audio memory has a range of them and a pointer inside it maps by its offset. A
// pointer in no block of ours gets a number of its own (below the blocks' range), so the way
// back is exact for it too; a freed block's range and numbers are given out again.
#[derive(Default)]
struct Mapped {
    /// Blocks by host address: (bytes, device address).
    blocks: std::collections::BTreeMap<usize, (usize, u32)>,
    /// Blocks' host address by device address.
    by_device: std::collections::BTreeMap<u32, usize>,
    /// Free device ranges, start to end.
    free_ranges: std::collections::BTreeMap<u32, u32>,
    ranges_begun: bool,
    /// Pointers in no block, by number / 0x1000 - 1: the pointer (0: free).
    all: Vec<usize>,
    by: std::collections::HashMap<usize, u32>,
    free: Vec<u32>,
}
static MAPPED: Mutex<Option<Mapped>> = Mutex::new(None);

/// Where the blocks' device ranges start: numbers below are single pointers'.
const BLOCK_BASE: u32 = 0x1000_0000;

impl Mapped {
    /// A device range for a block of `size` bytes at `host`: first fit, page aligned (a block's
    /// host address is page aligned, so offsets within a 2 KiB packet are the same on both sides).
    fn block(&mut self, host: usize, size: usize) -> bool {
        if !std::mem::replace(&mut self.ranges_begun, true) {
            self.free_ranges.insert(BLOCK_BASE, 0xffff_f000);
        }
        let Ok(size32) = u32::try_from(size.max(1).next_multiple_of(0x1000)) else { return false };
        let Some((start, end)) = self.free_ranges.iter().map(|(&s, &e)| (s, e)).find(|&(s, e)| e - s >= size32) else { return false };
        self.free_ranges.remove(&start);
        if start + size32 < end {
            self.free_ranges.insert(start + size32, end);
        }
        self.blocks.insert(host, (size, start));
        self.by_device.insert(start, host);
        true
    }

    /// The block at `host` gone: its range joins the free ones beside it.
    fn drop_block(&mut self, host: usize) {
        let Some((size, mut start)) = self.blocks.remove(&host) else { return };
        self.by_device.remove(&start);
        let mut end = start + size.max(1).next_multiple_of(0x1000) as u32;
        if let Some((&before, &before_end)) = self.free_ranges.range(..start).next_back() {
            if before_end == start {
                self.free_ranges.remove(&before);
                start = before;
            }
        }
        if let Some(after_end) = self.free_ranges.remove(&end) {
            end = after_end;
        }
        self.free_ranges.insert(start, end);
    }

    fn device_of(&self, p: usize) -> Option<u32> {
        let (&host, &(size, device)) = self.blocks.range(..=p).next_back()?;
        (p - host < size).then(|| device + (p - host) as u32)
    }

    /// The host address of device address `a` and the bytes of its block from there on.
    fn host_of(&self, a: u32) -> Option<(usize, usize)> {
        let (&device, &host) = self.by_device.range(..=a).next_back()?;
        let size = self.blocks.get(&host)?.0;
        let off = (a - device) as usize;
        (off < size).then(|| (host + off, size - off))
    }
}

/// A block of audio memory of ours at `host`: device addresses for all of it.
pub(super) fn map_block(host: usize, size: usize) {
    if host == 0 {
        return;
    }
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(Default::default).block(host, size) {
        host::stop!("sys: audio hardware addresses: no range left for a block", ());
    }
}

/// `len` bytes at device address `a`, if they lie in one block of audio memory.
pub(super) fn device_bytes(a: u32, len: usize) -> Option<*mut u8> {
    let g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let (host, room) = g.as_ref()?.host_of(a)?;
    (len <= room).then_some(host as *mut u8)
}

/// A block freed: its range and the numbers of pointers inside it go back.
fn unmap(base: usize) {
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    m.drop_block(base);
    let mut info = [0usize; 6]; // MEMORY_BASIC_INFORMATION: region size at +0x18
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualQuery(addr: usize, info: *mut [usize; 6], len: usize) -> usize;
    }
    let len = if unsafe { VirtualQuery(base, &mut info, 48) } != 0 { info[3] } else { 1 };
    let gone: Vec<usize> = m.by.keys().copied().filter(|&p| p >= base && p < base + len).collect();
    for p in gone {
        let n = m.by.remove(&p).unwrap();
        m.all[(n / 0x1000) as usize - 1] = 0;
        m.free.push(n);
    }
}
pub(crate) unsafe extern "system" fn is_valid(_p: usize, _align: u32) -> i32 {
    1
}
pub(crate) unsafe extern "system" fn map_virtual(p: usize) -> u32 {
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if let Some(a) = m.device_of(p) {
        return a;
    }
    if let Some(&n) = m.by.get(&p) {
        return n;
    }
    let n = match m.free.pop() {
        Some(n) => n,
        None => {
            if m.all.len() >= (BLOCK_BASE / 0x1000) as usize - 1 {
                // No number left: 0, which the game's ApuMapApuAddress check treats as unmapped.
                return host::stop!("sys: audio hardware addresses: every single pointer's number is in use", 0);
            }
            m.all.push(0);
            m.all.len() as u32 * 0x1000
        }
    };
    m.all[(n / 0x1000) as usize - 1] = p;
    m.by.insert(p, n);
    n
}
pub(crate) unsafe extern "system" fn map_apu(a: u32) -> usize {
    let g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else { return 0 };
    if a >= BLOCK_BASE {
        return m.host_of(a).map_or(0, |h| h.0);
    }
    let i = (a / 0x1000) as usize;
    if a % 0x1000 == 0 && i >= 1 { m.all.get(i - 1).copied().unwrap_or(0) } else { 0 }
}

// chad.dll, the DSP: connect (.., out handle), activate (0 is success), the rest succeed.
pub(crate) unsafe extern "system" fn dsp_connect(a: usize, b: u32, c: u32, limit: u32, d: u32, out: *mut usize) -> i32 {
    DSP.hit();
    if !out.is_null() {
        *out = token();
    }
    host::log!("sys: audio effect connection made");
    if opus::on() {
        // Lane E: what the connection is given (E-06: the sinks' buffer tables are thought to
        // come from it, X-510), for the XAudio2 sink.
        host::log!("sys: sound: DSP connect ({a:#x}, {b:#x}, {c}, {limit:#x}, {d}) -> {:#x}", if out.is_null() { 0 } else { *out });
    }
    0
}

// XDspActivate(connection, desc, out status, out handle) (X-517) and XDspSubmitCommand(handle,
// command, out ticket) (X-518): lane E's round trip answers them, sound on or off (B = A, the
// ticket completes): the game reads the status record it is handed and waits on its ticket, so a
// silent answer that hands back none would stop the first in-game minute (ENGINE-ASKS section 5).
pub(crate) unsafe extern "system" fn dsp_activate(conn: usize, desc: *const u8, status: *mut usize, handle: *mut usize) -> i32 {
    DSP.hit();
    dsp::activate(conn, desc, status, handle)
}
pub(crate) unsafe extern "system" fn dsp_submit(h: usize, cmd: *const u8, ticket: *mut u32) -> i32 {
    DSP.hit();
    dsp::submit(h, cmd, ticket)
}
pub(crate) unsafe extern "system" fn dsp_ok(_a: usize, _b: usize, _c: usize, _d: usize) -> i32 {
    DSP.hit();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that number hardware addresses share the numbering.
    pub(super) static NUMBERING: Mutex<()> = Mutex::new(());

    #[test]
    fn hardware_addresses_map_back_exactly() {
        let _one = NUMBERING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let (a, b) = (map_virtual(0x1_2345_0000), map_virtual(0x2_2345_0000));
            assert_ne!(a, b, "same low 32 bits, different numbers");
            assert_eq!(map_virtual(0x1_2345_0000), a);
            assert_eq!((map_apu(a), map_apu(b), map_apu(7)), (0x1_2345_0000, 0x2_2345_0000, 0));
        }
    }

    #[test]
    fn any_alignment_holds_and_a_freed_block_gives_its_number_back() {
        let _one = NUMBERING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut p = 0;
            assert_eq!(alloc(&mut p, 0, 0x3000, 0x40_0000, 0), 0);
            assert!(p != 0 && p % 0x40_0000 == 0, "4 MiB alignment: {p:#x}");
            let n = map_virtual(p + 0x100);
            assert_eq!(map_apu(n), p + 0x100);
            assert_eq!(free(p), 0);
            assert_eq!(map_apu(n), 0, "the freed block's number maps to nothing");
            let mut q = 0;
            assert_eq!(alloc(&mut q, 0, 0x1000, 0, 0), 0);
            assert_eq!(map_virtual(q + 0x100), n, "and its range is given out again");
            assert_eq!(map_apu(map_virtual(q) + 0xfff), q + 0xfff, "a pointer inside a block maps by its offset");
            assert_eq!(map_apu(map_virtual(q) + 0x1000), 0, "past the block: nothing");
            assert_eq!(free(q), 0);
            assert_eq!(alloc(&mut q, 0, 0x1000, 3, 0), 0x8007_0057u32 as i32, "not a power of two");
        }
    }

    /// Each command's result hands its id back whole (type, stream, sequence, options, the
    /// game's context), in the kit's 0x50-byte record; a submit's carries its frames, bytes,
    /// output, pitch and input at the kit's places; the event the game was handed at the
    /// connect is set by a command that asks for it. The connect only reads its parameters.
    #[test]
    fn every_voice_command_gets_the_results_the_game_handles() {
        // (The connect maps a block of audio memory.)
        let _one = NUMBERING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            // A connect that asks for the result-ready event (option 8) and 1 MiB.
            let params = [1u32, 256, 4, 0x10_0000, 960, 8];
            let before = params;
            let (mut data, mut handle) = ([0usize; 2], 0usize);
            assert_eq!(apu_connect(params.as_ptr(), data.as_mut_ptr(), &mut handle), 0);
            assert_eq!(params, before, "the game's parameters are read, not written");
            assert!(data[0] != 0 && data[1] != 0 && handle != 0, "a base, the event and a handle");
            #[link(name = "kernel32", kind = "raw-dylib")]
            extern "system" {
                fn WaitForSingleObject(h: usize, ms: u32) -> u32;
            }
            assert_eq!(WaitForSingleObject(data[1], 0), 0x102, "not set before any result");
            // The silent answers directly: with VICTORY_SOUND=1 the enqueue hands them to the decode.
            let id = |kind: u32, options: u32| {
                let mut id = [0u8; ID_BYTES];
                for (i, w) in [kind, 7, 0x1234, options].into_iter().enumerate() {
                    id[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                id[0x10..0x18].copy_from_slice(&0xfeed_face_0000_0001u64.to_le_bytes());
                id
            };
            for kind in [1u32, 3, 5] {
                silent(id(kind, 0));
            }
            assert_eq!(WaitForSingleObject(data[1], 0), 0x102, "no command asked for the signal");
            assert_eq!(apu_result_count(0, 0), 3);
            let mut rec = [0xffu32; RESULT_BYTES / 4];
            let mut got = Vec::new();
            while apu_dequeue(0, rec.as_mut_ptr()) == 0 {
                got.push((rec[0], rec[1]));
                assert_eq!((rec[2], rec[3], rec[4], rec[5]), (0x1234, 0, 1, 0xfeed_face), "sequence, options and context as they came");
                assert_eq!(rec[6..], [0; RESULT_BYTES / 4 - 6], "the rest of the record is zero");
            }
            assert_eq!(got, [(1, 7), (3, 7), (5, 7)], "one result a command");
            // A submit's result as the decode posts it, from a command with the signal option.
            post(Done { id: id(3, 1), frames: 960, bytes: 0xf00, out: 0x1_0000_2000, pitch: 1.5, in_len: 0x50, input: 0x1_0000_1000 });
            assert_eq!(WaitForSingleObject(data[1], 0), 0, "the event is set");
            assert_eq!(apu_dequeue(0, rec.as_mut_ptr()), 0);
            assert_eq!((rec[0x30 / 4], rec[0x34 / 4], rec[0x38 / 4], rec[0x3c / 4]), (960, 0xf00, 0x2000, 1), "frames, bytes and the output");
            assert_eq!((f32::from_bits(rec[0x40 / 4]), rec[0x44 / 4], rec[0x48 / 4], rec[0x4c / 4], rec[0x2c / 4]), (1.5, 0x50, 0x1000, 1, 0), "the pitch, the input, no error");
            READY.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
