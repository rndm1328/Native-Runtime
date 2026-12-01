//! Diag (`VICTORY_INDIRECT_LOG=1`): the indirect-argument census. Never on in release builds; off,
//! nothing is counted or recorded.
//!
//! Every ExecuteIndirect the card runs (indirect.rs, after its skips) is counted by key: the
//! game's return address (one of the ten wrappers, exe: X-448) and the wrapper's own caller, the
//! signature's kind, and what gfx knows of the argument buffer. For the first 8 calls of each key,
//! and the first 8 again from the door (the first frame past 1,000 draws), the call's argument
//! bytes (16, 20 or 12 by kind) are copied on the same list, right before the call, into a
//! read-back page of the list's record (passes.rs), the buffer read as a copy source through the
//! one state model (states.rs); a buffer the card cannot copy from (a read-back or write-back
//! custom heap) is read by the processor instead. Logged when
//! the submission is done (`gfx: indirect args: ...`, `HUGE` past the PC's limits), or by the
//! stall report as the card left them while it is not; `<run>.indirect.tsv` at the run's end.
//! (The console checks no count: the card reads the record as it stands; notes: i2-handback.)

use crate::indirect::Shape;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// What gfx knows of an argument buffer at the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum State {
    /// In a default or GPU-upload heap, or reserved: its state is the list's (states.rs).
    Common,
    /// An upload heap's: generic read for life.
    Upload,
    /// A read-back heap's: copy destination for life (read by the processor).
    Readback,
    /// A custom heap's (the game takes its heap properties from slot 26), with its CPU page
    /// property: write-back pages (read-back-like) are read by the processor; the others (generic
    /// read like an upload heap's, or common and promoted) copied by the card with no barrier.
    Custom(i32),
}

impl std::fmt::Display for State {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            State::Common => write!(f, "default heap"),
            State::Upload => write!(f, "upload heap"),
            State::Readback => write!(f, "read-back heap"),
            State::Custom(c) => write!(f, "custom heap (CPU pages {c})"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    site: usize,
    from: usize,
    kind: Shape,
    state: State,
}

#[derive(Default)]
struct Row {
    calls: u64,
    /// Samples taken before and after the door.
    early: u32,
    late: u32,
    /// Samples read, and the largest of each word among them.
    read: u64,
    max: [u32; 5],
    huge: u64,
}

static ROWS: Mutex<Option<HashMap<Key, Row>>> = Mutex::new(None);
static DOOR: AtomicBool = AtomicBool::new(false);
static UNREAD: host::Counter = host::Counter::new("gfx: indirect census samples not taken (no list record, no page, or a buffer neither the card nor the processor can read)");
static HUGE: host::Counter = host::Counter::new("gfx: indirect census samples past the PC's limits (HUGE in the log)");

/// 32 bytes a sample in a 4 KiB read-back page.
const SLOT: u64 = 32;
const PAGE: u64 = 4096;

enum At {
    Card(usize, u64),
    Processor(ID3D12Resource, u64),
}

struct Sample {
    key: Key,
    words: usize,
    at: At,
    late: bool,
    /// The present of a whole-frame sample (`VICTORY_INDIRECT_FRAMES`), else 0.
    frame: u64,
    /// Processor samples: the words as the submit found them (the processor's writes are done by
    /// then; the read when done may show a later frame's).
    at_submit: std::sync::OnceLock<Vec<u32>>,
}

/// A list record's census copies (passes.rs Rec).
#[derive(Default)]
pub(crate) struct Copies {
    samples: Vec<Sample>,
    /// Made fresh (zeroed), never pooled: a slot the card has not reached yet reads zero, not an
    /// older sample (the stall report reads unfinished ones).
    pages: Vec<ID3D12Resource>,
    used: u64,
    /// Read once (a recording run twice is logged once).
    read: AtomicBool,
}

impl Copies {
    /// The next sample's place: (page, offset).
    fn slot(&mut self, r: *mut c_void) -> Option<(usize, u64)> {
        let p = (self.used * SLOT / PAGE) as usize;
        if p == self.pages.len() {
            let pg = crate::passes::device_of(r).and_then(|d| crate::passes::readback(&d, PAGE))?;
            self.pages.push(pg);
        }
        let off = self.used * SLOT % PAGE;
        self.used += 1;
        Some((p, off))
    }
}

/// A draw or mesh dispatch the card will run: the door is the first frame past 1,000 of them.
pub(crate) fn draw_seen() {
    static AT: AtomicU64 = AtomicU64::new(u64::MAX);
    static N: AtomicU32 = AtomicU32::new(0);
    let p = crate::present::PRESENTS.get();
    if AT.swap(p, Relaxed) != p {
        N.store(0, Relaxed);
    }
    if N.fetch_add(1, Relaxed) == 1000 && !DOOR.swap(true, Relaxed) {
        host::log!("gfx: indirect args: the door: present {p} passed 1,000 draws (8 more samples of each key from here)");
    }
}

/// The present now if `VICTORY_INDIRECT_FRAMES` names it, else 0.
fn whole_frame() -> u64 {
    static FRAMES: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let f = FRAMES.get_or_init(|| std::env::var("VICTORY_INDIRECT_FRAMES").map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect()).unwrap_or_default());
    if f.is_empty() {
        return 0;
    }
    let p = crate::present::PRESENTS.get();
    if f.contains(&p) { p } else { 0 }
}

fn state_of(real: *mut c_void) -> State {
    let r = unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap();
    let mut p = D3D12_HEAP_PROPERTIES::default();
    if unsafe { r.GetHeapProperties(Some(&mut p), None) }.is_err() {
        return State::Common;
    }
    match p.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => State::Common,
        D3D12_HEAP_TYPE_UPLOAD => State::Upload,
        D3D12_HEAP_TYPE_READBACK => State::Readback,
        _ => State::Custom(p.CPUPageProperty.0),
    }
}

/// Whether a sample is read by the processor (the card cannot copy from the buffer): a read-back
/// heap's only (it stays a copy destination). A custom heap's, write-back pages too, is copied by
/// the card right before the call: arguments the card writes earlier in the submission are read
/// as the call reads them, not as the memory held them at submit (lane I2 round 3).
fn by_processor(state: State) -> bool {
    matches!(state, State::Readback)
}

/// Past what the PC takes: a group count over 65,535 a side or 2^22 in all, a vertex or index
/// count over 2^24.
pub(crate) fn huge(kind: Shape, w: &[u32]) -> bool {
    match kind {
        Shape::Draw | Shape::DrawIndexed => w[0] > 1 << 24,
        _ => w[..3].iter().any(|&c| c > 65535) || w[..3].iter().map(|&c| c as u64).product::<u64>() > 1 << 22,
    }
}

/// At ExecuteIndirect, right before the PC call: counted, and the first calls' arguments copied.
/// `(real, off)` is where the arguments are. Inlined, so the frames above are the game's.
#[inline(always)]
pub(crate) unsafe fn before(list: *mut c_void, kind: Shape, real: *mut c_void, off: u64) {
    if !crate::passes::census_on() || real.is_null() {
        return;
    }
    let mut f = [std::ptr::null_mut(); 2];
    unsafe { windows::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, &mut f, None) };
    unsafe { census(list, [f[0] as usize, f[1] as usize], kind, real, off) }
}

#[inline(never)]
unsafe fn census(list: *mut c_void, sites: [usize; 2], kind: Shape, real: *mut c_void, off: u64) {
    static HOOKED: std::sync::Once = std::sync::Once::new();
    HOOKED.call_once(|| host::on_write(write));
    let key = Key { site: sites[0], from: sites[1], kind, state: state_of(real) };
    let late = DOOR.load(Relaxed);
    // `VICTORY_INDIRECT_FRAMES=<present>,...`: every call of those frames is sampled (what the
    // card consumed in one whole frame: which indirect draws and dispatches ran with a count).
    let frame = whole_frame();
    let take = frame != 0 || {
        let mut g = ROWS.lock().unwrap();
        let row = g.get_or_insert_with(Default::default).entry(key).or_default();
        row.calls += 1;
        let n = if late { &mut row.late } else { &mut row.early };
        *n < 8 && {
            *n += 1;
            true
        }
    };
    let words = match kind {
        Shape::Draw => 4,
        Shape::DrawIndexed => 5,
        _ => 3,
    };
    let by_processor = by_processor(key.state);
    // Every call (pass times on): its arguments, copied by the card right before it into the
    // record's slot of the run's progress buffer, so a stall names the call the card is in.
    let last = !by_processor && crate::passes::times_on();
    if !take && !last {
        return;
    }
    if !by_processor {
        // Read as a copy source too, from the state the list holds for it (states.rs).
        crate::states::read(list, real, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
    }
    let taken = crate::passes::with_open(list, |rec| {
        if last {
            let (v, r) = unsafe { crate::pc::<crate::List>(list) };
            rec.last_call(list, v, r, kind, sites[1], real, off, words as u64 * 4);
        }
        if !take {
            return Some(());
        }
        let at = if by_processor {
            At::Processor(unsafe { ID3D12Resource::from_raw_borrowed(&real) }?.clone(), off)
        } else {
            let (v, r) = unsafe { crate::pc::<crate::List>(list) };
            let (page, at) = rec.census.slot(r)?;
            let dst = rec.census.pages[page].as_raw();
            unsafe { (v.CopyBufferRegion)(r, dst, at, real, off, words as u64 * 4) };
            At::Card(page, at)
        };
        rec.census.samples.push(Sample { key, words, at, late, frame, at_submit: Default::default() });
        Some(())
    });
    if taken.flatten().is_none() && take {
        UNREAD.hit();
    }
}

fn read(r: &ID3D12Resource, off: u64, n: usize) -> Option<Vec<u32>> {
    let mut p = std::ptr::null_mut();
    unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: off as usize, End: off as usize + n * 4 }), Some(&mut p)) }.ok()?;
    let w = (0..n).map(|i| unsafe { std::ptr::read_unaligned((p as *const u8).add(off as usize + 4 * i) as *const u32) }).collect();
    unsafe { r.Unmap(0, Some(&D3D12_RANGE::default())) };
    Some(w)
}

/// A game address as an offset in the exe (or the module it is in).
pub(crate) fn place(a: usize) -> String {
    let b = host::exe_base();
    if a == 0 {
        "?".into()
    } else if b != 0 && a >= b && a - b < 0x2000_0000 {
        format!("+{:#x}", a - b)
    } else {
        host::place(a)
    }
}

/// A record's submission is going to the queue: its processor samples read as the processor left
/// them.
pub(crate) fn submitting(c: &Copies) {
    for s in &c.samples {
        if let At::Processor(r, o) = &s.at {
            if let Some(w) = read(r, *o, s.words) {
                let _ = s.at_submit.set(w);
            }
        }
    }
}

/// One sample's words now, and its line's tail (what was read when).
fn words(c: &Copies, s: &Sample) -> Option<(Vec<u32>, String)> {
    match &s.at {
        At::Card(p, o) => read(&c.pages[*p], *o, s.words).map(|w| (w, String::new())),
        At::Processor(r, o) => {
            let w = read(r, *o, s.words)?;
            let tail = match s.at_submit.get() {
                Some(a) if *a != w => format!(" (read by the processor: {a:?} at submit, these when done)"),
                Some(_) => " (read by the processor at submit and when done)".into(),
                None => " (read by the processor when done)".into(),
            };
            Some((s.at_submit.get().cloned().unwrap_or(w), tail))
        }
    }
}

fn line(s: &Sample, w: &[u32], big: bool, tail: &str) -> String {
    format!(
        "gfx: indirect args: site {} (from {}) kind {:?} state {}: {w:?}{}{}{tail}",
        place(s.key.site),
        place(s.key.from),
        s.key.kind,
        s.key.state,
        if big { " HUGE" } else { "" },
        if s.frame != 0 { format!(" (frame {})", s.frame) } else if s.late { " (after the door)".into() } else { String::new() },
    )
}

/// A record's submission is done: its samples read and logged (`quiet`: try-locks only).
pub(crate) fn done(c: &Copies, quiet: bool) {
    if c.samples.is_empty() || c.read.swap(true, Relaxed) {
        return;
    }
    let mut g = if quiet { ROWS.try_lock().ok() } else { Some(ROWS.lock().unwrap()) };
    for s in &c.samples {
        let Some((w, tail)) = words(c, s) else {
            UNREAD.hit();
            continue;
        };
        let big = huge(s.key.kind, &w);
        if big {
            HUGE.hit();
        }
        host::log!("{}", line(s, &w, big, &tail));
        if let Some(row) = g.as_mut().and_then(|g| g.as_mut()).and_then(|m| m.get_mut(&s.key)) {
            row.read += 1;
            row.huge += big as u64;
            for (m, &x) in row.max.iter_mut().zip(&w) {
                *m = (*m).max(x);
            }
        }
    }
}

/// The stall report: a record whose submission the card has not finished, its samples as the card
/// has left them (a copy sits right before its call, so the call the card is in has its arguments
/// read; one the card has not reached reads zero). Nothing is consumed; no lock is taken.
/// Returns the words read.
pub(crate) fn peek(prefix: &str, c: &Copies) -> Vec<Vec<u32>> {
    let mut all = Vec::new();
    for s in &c.samples {
        if let Some((w, tail)) = words(c, s) {
            let big = huge(s.key.kind, &w);
            host::log!("{prefix}:   {} (its submission not finished: as the card left it){tail}", line(s, &w, big, "").trim_start_matches("gfx: "));
            all.push(w);
        }
    }
    all
}

/// `<run>.indirect.tsv`: per key, its calls, the largest words read, how many HUGE.
fn write() {
    crate::passes::collect(true);
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let Ok(g) = ROWS.try_lock() else { return };
    let mut rows: Vec<_> = g.as_ref().map(|m| m.iter().collect()).unwrap_or_default();
    rows.sort_by(|a, b| b.1.calls.cmp(&a.1.calls));
    let mut text = String::from("site\tfrom\tkind\tstate\tcalls\tsampled\tread\thuge\tlargest_words\n");
    for (k, r) in rows {
        let n = match k.kind {
            Shape::Draw => 4,
            Shape::DrawIndexed => 5,
            _ => 3,
        };
        text += &format!("{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{:?}\n", place(k.site), place(k.from), k.kind, k.state, r.calls, r.early + r.late, r.read, r.huge, &r.max[..n]);
    }
    let mut path = host::paths::logs_dir().join(run);
    path.as_mut_os_string().push(".indirect.tsv");
    let _ = std::fs::write(path, text);
}

#[cfg(test)]
mod tests {
    //! On WARP with the debug layer, through gfx's ExecuteIndirect, list_close and submit, on a
    //! direct list (Dispatch) and a compute list (the console's 0x69, X-450): dispatch arguments a
    //! compute shader writes, ones the game copies into a default-heap buffer (a copy destination
    //! in the list's state model, moved for the call by states.rs), ones in an upload heap (nine calls: eight
    //! sampled), and ones in the two custom heaps the game's slot-26 properties give (upload-like:
    //! a card copy; read-back-like: read by the processor). Each sample reads what the card ran,
    //! every dispatch runs, and no Direct3D error follows.
    use super::*;
    use crate::passes::tests::{compute, game_pipeline, uav_buffer};
    use crate::{pre_list, pre_queue, wrap, Kind, List};

    /// As the game calls it: through the table from one wrapper (exe: X-448), so the key's two
    /// places are one site and one caller each (a direct call here would be inlined, and a loop
    /// unrolled into nine places).
    #[inline(never)]
    unsafe fn wrapper(list: *mut c_void, sig: *mut c_void, args: *mut c_void, n: u32) {
        let ei: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64) = std::hint::black_box(crate::indirect::execute);
        for _ in 0..n {
            unsafe { ei(list, sig, 1, args, 0, std::ptr::null_mut(), 0) };
        }
    }

    fn body(dev: &ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE, console: u32, kind: Shape) {
        // (lane I2) Every dispatch record watched (VICTORY_WATCH_RECORDS=dispatch), through the
        // game's own entries: slot 61 names each record's block, submit copies them after the lists.
        crate::rangewatch::tests::records_on(2);
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let qo = wrap(Kind::Queue, q.clone()) as *mut c_void;
        let _ = pre_queue(qo).fence.set(f.clone());
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();

        let (wrs, writer) = compute(dev, "RWByteAddressBuffer b : register(u0);\n[numthreads(1,1,1)] void main() { b.Store3(0, uint3(2, 1, 1)); }");
        let (crs, counter_cs) = compute(dev, "RWStructuredBuffer<uint> u : register(u0);\n[numthreads(1,1,1)] void main() { InterlockedAdd(u[0], 1); }");
        let counting = game_pipeline(&counter_cs, 7);
        let by_card = uav_buffer(dev, 256);
        // A record the card writes and the game leaves a UAV (no barrier back): the call's reads
        // move it, explicitly, to indirect argument and copy source (states.rs).
        let left_uav = uav_buffer(dev, 256);
        let counter = uav_buffer(dev, 256);
        let buffer = |props: D3D12_HEAP_PROPERTIES, state: D3D12_RESOURCE_STATES| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
            r.unwrap()
        };
        let heap = |ty: D3D12_HEAP_TYPE| D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() };
        let filled = |props: D3D12_HEAP_PROPERTIES, state: D3D12_RESOURCE_STATES, w: [u32; 3]| {
            let r = buffer(props, state);
            unsafe {
                let mut p = std::ptr::null_mut();
                r.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(w.as_ptr(), p as *mut u32, 3);
                r.Unmap(0, None);
            }
            r
        };
        // The game's heap properties for an upload and a read-back heap (slot 26: custom ones), as
        // a discrete card gives them (WARP's are both write-back: it shares the processor's memory).
        let custom = |t: D3D12_HEAP_TYPE| D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: if t == D3D12_HEAP_TYPE_UPLOAD { D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE } else { D3D12_CPU_PAGE_PROPERTY_WRITE_BACK },
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let records = filled(heap(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ, [3, 1, 1]);
        let in_upload = filled(heap(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ, [1, 2, 1]);
        let in_custom_up = filled(custom(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ, [1, 1, 2]);
        let in_custom_back = filled(custom(D3D12_HEAP_TYPE_READBACK), D3D12_RESOURCE_STATE_COMMON, [4, 1, 1]);
        let copied = buffer(heap(D3D12_HEAP_TYPE_DEFAULT), D3D12_RESOURCE_STATE_COPY_DEST);
        let back = crate::passes::readback(dev, 256).unwrap();

        // The game's objects: the signature, the argument buffers (the copy target tracked as a
        // copy destination), the list.
        let sig_real: ID3D12CommandSignature = unsafe {
            let a = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let mut s: Option<ID3D12CommandSignature> = None;
            dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &a, NodeMask: 0 }, None, &mut s).unwrap();
            s.unwrap()
        };
        let sig = wrap(Kind::CmdSig, sig_real) as *mut c_void;
        crate::indirect::signature_made(sig, &[[console, 0, 0, 0]], 12);
        let obj = |r: &ID3D12Resource| wrap(Kind::Resource, r.clone()) as *mut c_void;
        let (o_card, o_copied, o_upload, o_cup, o_cback, o_left) = (obj(&by_card), obj(&copied), obj(&in_upload), obj(&in_custom_up), obj(&in_custom_back), obj(&left_uav));

        // (Pass times on too: past a key's 8 samples every call is still copied, for the stall report,
        // and none of those is logged or counted as read.)
        crate::passes::TEST.set(Some((true, true)));
        let real: List = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }.unwrap();
        let list = wrap(Kind::List, real.clone()) as *mut c_void;
        crate::passes::opened(list);
        let t = |r: &ID3D12Resource, a: D3D12_RESOURCE_STATES, b: D3D12_RESOURCE_STATES| unsafe { crate::legacy_transition(Interface::vtable(&real), real.as_raw(), r.as_raw(), a.0, b.0) };
        unsafe {
            // The card writes one record; the game copies another in.
            t(&by_card, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            real.SetComputeRootSignature(&wrs);
            real.SetPipelineState(&writer);
            real.SetComputeRootUnorderedAccessView(0, by_card.GetGPUVirtualAddress());
            real.Dispatch(1, 1, 1);
            t(&by_card, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            // (Through the model as the game's slot-26 barrier goes: states.rs game_transition.)
            let before = crate::states::game_transition(list, left_uav.as_raw(), D3D12_RESOURCE_STATE_COMMON.0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0).unwrap();
            t(&left_uav, D3D12_RESOURCE_STATES(before), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            real.SetComputeRootUnorderedAccessView(0, left_uav.GetGPUVirtualAddress());
            real.Dispatch(1, 1, 1);
            crate::states::write(list, copied.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0);
            real.CopyBufferRegion(&copied, 0, &records, 0, 12);
            t(&counter, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            real.SetComputeRootSignature(&crs);
            real.SetComputeRootUnorderedAccessView(0, counter.GetGPUVirtualAddress());
            pre_list(list).pipeline.store(counting, Relaxed);
            wrapper(list, sig, o_card, 1);
            wrapper(list, sig, o_copied, 1);
            wrapper(list, sig, o_upload, std::hint::black_box(9));
            wrapper(list, sig, o_cup, 1);
            wrapper(list, sig, o_cback, 1);
            wrapper(list, sig, o_left, 1);
            t(&counter, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            real.CopyBufferRegion(&back, 0, &counter, 0, 4);
            assert!(crate::list_close(list).is_ok());
        }
        // The stall report on a submission the card has not run (its fence never signalled): every
        // card sample reads zero (fresh pages), the processor's its words; nothing is consumed.
        let stuck: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        crate::passes::submitted(q.as_raw(), &stuck, 1, &[list], Vec::new());
        let seen = crate::passes::stall("STALL test", Some(&stuck));
        assert_eq!(seen.len(), 13, "every sample of the unfinished submission");
        assert!(seen.iter().all(|w| *w == [0, 0, 0]), "the card has run none, custom heaps' copies too: {seen:?}");
        crate::submit(qo as usize, &[list as usize]);
        crate::passes::tests::wait(&q, &f, 2);
        // Each argument buffer's record (all at +0) copied after the submission with what the card
        // left there: the card's (2, 1, 1), the copied (3, 1, 1), the upload and custom heaps'.
        let l = crate::rangewatch::record_lines(0);
        crate::rangewatch::tests::records_on(0);
        for w in ["[2, 1, 1, 0", "[3, 1, 1, 0", "[1, 2, 1, 0", "[1, 1, 2, 0", "[4, 1, 1, 0"] {
            assert!(l.iter().any(|x| x.contains("after queue") && x.contains(w)), "{kind:?}: the record {w}..: {l:#?}");
        }
        assert!(l.iter().filter(|x| x.contains("the record at +0x0 of")).count() >= 5, "{kind:?}: a block for each argument buffer: {l:#?}");
        crate::passes::collect(false);
        // (Then the stand-in submission is done too, and read no more: its record was read once.)
        unsafe { stuck.Signal(1) }.unwrap();
        crate::passes::collect(false);
        crate::passes::TEST.set(None);

        let groups = read(&back, 0, 1).unwrap()[0];
        assert_eq!(groups, 2 + 3 + 9 * 2 + 2 + 4 + 2, "every dispatch ran on its arguments");
        let g = ROWS.lock().unwrap();
        let row = |st: State| {
            let mut it = g.as_ref().unwrap().iter().filter(|(k, _)| k.state == st && k.kind == kind && k.site != 0 && k.from != 0);
            let (_, r) = it.next().unwrap_or_else(|| panic!("a row for {st}"));
            assert!(it.next().is_none(), "one key for {st}");
            (r.calls, r.early, r.read, r.max, r.huge)
        };
        let cpu = |t: D3D12_HEAP_TYPE| custom(t).CPUPageProperty.0;
        // Three keys in the default heap (three callers of the wrapper): written by the card (one
        // left a UAV), copied in by the game.
        let mut common: Vec<_> = g.as_ref().unwrap().iter().filter(|(k, _)| k.state == State::Common && k.kind == kind && k.site != 0 && k.from != 0).map(|(_, r)| (r.calls, r.early, r.read, r.max, r.huge)).collect();
        common.sort();
        assert_eq!(common, [(1, 1, 1, [2, 1, 1, 0, 0], 0), (1, 1, 1, [2, 1, 1, 0, 0], 0), (1, 1, 1, [3, 1, 1, 0, 0], 0)]);
        assert_eq!(row(State::Upload), (9, 8, 8, [1, 2, 1, 0, 0], 0), "nine calls, eight sampled");
        assert_eq!(row(State::Custom(cpu(D3D12_HEAP_TYPE_UPLOAD))), (1, 1, 1, [1, 1, 2, 0, 0], 0), "an upload-like custom heap, copied by the card");
        assert_eq!(row(State::Custom(cpu(D3D12_HEAP_TYPE_READBACK))), (1, 1, 1, [4, 1, 1, 0, 0], 0), "a read-back-like custom heap, copied by the card");
    }

    #[test]
    fn arguments_a_compute_shader_writes_are_read_back_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let errors = || crate::d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
        let was = errors();
        assert!(huge(Shape::Dispatch, &[70000, 1, 1]) && huge(Shape::Mesh, &[2048, 2048, 2]) && huge(Shape::Draw, &[(1 << 24) + 1, 1, 0, 0]));
        assert!(!huge(Shape::Console69, &[2, 1, 1]) && !huge(Shape::DrawIndexed, &[1 << 24, 1, 0, 0, 0]));
        body(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, 2, Shape::Dispatch);
        body(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE, 0x69, Shape::Console69);
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "{:?}", crate::d3d_ledger::rows_with(""));
        }
    }
}
