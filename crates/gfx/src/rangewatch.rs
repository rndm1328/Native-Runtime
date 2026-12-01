//! (lane I2, diag) `VICTORY_WATCH_RANGE=<hex address>,<bytes>[;<hex address>,<bytes>...]`: the
//! card bisect of a game record block.
//!
//! On every direct and compute list, before every draw, dispatch, mesh dispatch, indirect call
//! and copy, and at the list's close, the card copies each watched range into a read-back slot,
//! between two global barriers (everything before has finished and is visible to the copy; the
//! copy has finished before the next call). So the words change between two slots of a list
//! only by the call between them, and between a list's last slot and the next list's first only
//! by another list (another queue's), the processor, or a copy of ours that is not a game call.
//!
//! Each list's submission is kept (queue, the fence value signalled after it, its place there).
//! The stall report (once a present) walks the lists in submission order and prints every change:
//! the list (its name, as the stall lines print it), its type, queue and value, the call index,
//! the call's kind, pipeline and programs (as the pass records name them, `VICTORY_PASS_TIMES`),
//! the present, and the words that changed (old -> new). A list's first words are compared with
//! the last words of the list before it on the same queue: a change there is another queue's
//! list, the processor, or ours. Then where the card stopped copying (the first slot still
//! holding the sentinel) and the last words it copied. Our own timestamp writes into game memory
//! at a list's close have a slot of their own; our other deliveries (copy outs, stream
//! write-backs) are not in a game list, so they show as a change between lists.
//!
//! `VICTORY_WATCH_RANGE_LIGHT=1`: the light form, which adds no sync inside any game list. After
//! each ExecuteCommandLists of a game submission (sched.rs `execute`), a list of ours on the same
//! queue, in an ExecuteCommandLists of its own, copies each range once: the words as that queue
//! left them after its submission's lists (an ExecuteCommandLists' end orders what follows on its
//! queue). The report prints, per queue, each copy whose words differ from that queue's copy
//! before, with the value, the submission's lists, and the other queues' submissions copied in
//! between. A cell signal after that submission waits for the copy too (a short delay, no order
//! changed). The per-call copies are then off.
//!
//! `VICTORY_WATCH_RECORDS=dispatch` (or `=all`): the light form over every indirect call's
//! argument record instead of one block. Each dispatch's (or, with `all`, every indirect call's)
//! record names its `BLOCK`-byte block of its argument buffer at recording (indirect.rs); after
//! each submission, every block used in the last `LIVE_PRESENTS` presents is copied once, as
//! above. At a stall, the last indirect call the card began gets its record's 8 words as each copy
//! after a submission saw them, where they changed, with queue, value and lists: after which
//! submission of which queue the record took the words the card read.
//!
//! The home is the game's own memory under the address, opened for the card if it is not yet
//! (`mem::home_covering`, for a read), so a range in the write-only pool kept in PC memory
//! (`VICTORY_MEM_POOL_IN_PC=1`) is copied too. One line at the first resolution says where.
//!
//! What it changes: the per-call barriers order every call of every list it watches, and the
//! copies read the home as a copy source (states.rs), so a list that only reads the home may end
//! a batch early (`BATCH_CUTS`). A family that does not come with the bisect on is a result too:
//! a missing sync between the writer and the reader. The light form's copies read the home in an
//! ExecuteCommandLists of their own (promoted from COMMON there); while another queue writes it,
//! the debug layer may name that (error 1047), as the per-call copies did in run 32.
//!
//! ponytail: the read-back ring (`RING` bytes) is reused oldest first; a stall later than the
//! ring's reach reports only what is left of it. Size it from a run if that ever happens.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

const SENTINEL: u32 = 0x5EE0_5EE0;
/// At most this many ranges.
const MAX_RANGES: usize = 4;
/// At most this many bytes a range.
const MAX_BYTES: u64 = 64 * 1024;
/// One read-back chunk.
const CHUNK: u64 = 4 << 20;
/// The ring of chunks (64 MiB: a few presents of a world frame's calls for a record block).
const RING: usize = 16;
/// At most this many change lines a range in one report (the last ones).
const LINES: usize = 160;
/// At most this many changed words shown a line.
const SHOWN: usize = 12;
/// The light form's lists in flight a queue (more: that copy is left out, counted).
const LIGHT_LISTS: usize = 256;
/// `VICTORY_WATCH_RECORDS`: a record's block (bytes), how long a block is copied after its last
/// use (presents), and at most this many blocks a run (ids are not reused).
const BLOCK: u64 = 256;
const LIVE_PRESENTS: u64 = 8;
const MAX_BLOCKS: usize = 4096;
/// At most this many lines a record in one stall report (the last ones).
const RECORD_LINES: usize = 48;

static SNAPS: host::Counter = host::Counter::new("gfx: watched ranges copied by the card (VICTORY_WATCH_RANGE)");
static LIGHT_SKIPPED: host::Counter = host::Counter::new("gfx: watch range light copies left out (256 of ours in flight on the queue)");
static BLOCKS_LEFT: host::Counter = host::Counter::new("gfx: watch records: record blocks not watched (4,096 a run already)");

/// The ranges: (title address, bytes).
fn ranges() -> &'static [(u64, u64)] {
    static R: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    #[cfg(test)]
    if let Some(r) = TEST.lock().unwrap().as_ref() {
        return Box::leak(r.clone().into_boxed_slice());
    }
    R.get_or_init(|| std::env::var("VICTORY_WATCH_RANGE").map(|v| parse(&v)).unwrap_or_default())
}

#[cfg(test)]
static TEST: Mutex<Option<Vec<(u64, u64)>>> = Mutex::new(None);
#[cfg(test)]
static TEST_LIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
static TEST_RECORDS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `VICTORY_WATCH_RECORDS`: 0 off, 1 every indirect call's record, 2 dispatches' only.
fn records_mode() -> u8 {
    #[cfg(test)]
    return TEST_RECORDS.load(Relaxed);
    #[cfg(not(test))]
    {
        static M: OnceLock<u8> = OnceLock::new();
        *M.get_or_init(|| match std::env::var("VICTORY_WATCH_RECORDS").as_deref() {
            Ok("all") | Ok("1") => 1,
            Ok("dispatch") => 2,
            _ => 0,
        })
    }
}

/// `VICTORY_WATCH_RANGE_LIGHT=1`: one copy after each submission, none inside game lists.
fn light() -> bool {
    #[cfg(test)]
    return TEST_LIGHT.load(Relaxed);
    #[cfg(not(test))]
    {
        static L: OnceLock<bool> = OnceLock::new();
        *L.get_or_init(|| std::env::var("VICTORY_WATCH_RANGE_LIGHT").as_deref() == Ok("1"))
    }
}

fn parse(v: &str) -> Vec<(u64, u64)> {
    v.split(';')
        .filter_map(|p| {
            let (a, n) = p.split_once(',')?;
            let a = u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?;
            let n: u64 = n.trim().parse().ok()?;
            Some((a & !3, (n.min(MAX_BYTES) + 3) & !3))
        })
        .filter(|r| r.1 > 0)
        .take(MAX_RANGES)
        .collect()
}

/// A chunk of the ring: a read-back buffer, mapped for its life.
struct Chunk {
    back: ID3D12Resource,
    at: usize,
}
unsafe impl Send for Chunk {}

/// One copy: which range, where, before which call of which list (the light form: after which
/// submission of which queue: `list` 0, `name` the queue, `value` its fence value, `note` the
/// submission's lists).
struct Snap {
    range: usize,
    chunk: usize,
    off: u64,
    list: usize,
    serial: u64,
    name: String,
    ty: i32,
    call: u32,
    what: &'static str,
    pipeline: u64,
    present: u64,
    value: u64,
    note: String,
}

/// A record block of an argument buffer, and the present it was last used in.
struct Block {
    res: ID3D12Resource,
    /// Its device: a block is copied only on that device's queues.
    dev: usize,
    base: u64,
    len: u64,
    last: u64,
}

/// A recording's (last) submission.
struct Sub {
    queue: String,
    value: u64,
    /// The submission's place among all submissions (processor order), and the list's in it.
    seq: u64,
    pos: usize,
    runs: u32,
}

/// The light form's lists on one queue: our fence, its last value, the lists (with the value
/// after which their allocator is free again).
struct LightQ {
    fence: ID3D12Fence,
    next: u64,
    pool: VecDeque<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
}

#[derive(Default)]
struct State {
    /// Each range's home (resource, offset), once found.
    homes: Vec<Option<(ID3D12Resource, u64)>>,
    told: Vec<bool>,
    chunks: Vec<Chunk>,
    /// The next slot: (chunk, offset).
    cursor: (usize, u64),
    snaps: VecDeque<Snap>,
    /// Game list -> (its recording's serial, calls so far).
    lists: HashMap<usize, (u64, u32)>,
    serial: u64,
    /// Game list -> the serial of its last closed recording.
    closed: HashMap<usize, u64>,
    /// (list, serial) -> its last submission.
    subs: HashMap<(usize, u64), Sub>,
    subseq: u64,
    queues: HashMap<usize, LightQ>,
    /// (argument buffer, block start) -> its id in `block_info` (`range` MAX_RANGES + id).
    blocks: HashMap<(usize, u64), usize>,
    block_info: Vec<Block>,
}
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The per-call form is on.
fn on() -> bool {
    !ranges().is_empty() && !light()
}

fn ty_of(list: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    let (v, r) = unsafe { crate::pc::<crate::List>(list) };
    unsafe { (v.base__.GetType)(r) }
}

/// A list was created or reset: a new recording, its first slot here.
pub(crate) fn opened(list: *mut c_void) {
    if !on() || ty_of(list) == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }
    {
        let mut g = STATE.lock().unwrap();
        let s = g.get_or_insert_with(Default::default);
        s.serial += 1;
        let serial = s.serial;
        s.lists.insert(list as usize, (serial, 0));
    }
    snap(list, "start");
}

/// Before a draw, dispatch, mesh dispatch, indirect call or copy (`what`) on game list `list`.
pub(crate) fn before(list: *mut c_void, what: &'static str) {
    if on() {
        snap(list, what);
    }
}

/// At the list's close, before the PC list's.
pub(crate) fn closing(list: *mut c_void) {
    if on() {
        snap(list, "close");
        if let Some(s) = STATE.lock().unwrap().as_mut() {
            if let Some((serial, _)) = s.lists.remove(&(list as usize)) {
                s.closed.insert(list as usize, serial);
            }
        }
    }
}

/// A game submission on real queue `queue` (passes.rs, before its lists run): each list's last
/// recording gets the queue, the value signalled after it, and its place.
pub(crate) fn submitted(queue: *mut c_void, value: u64, lists: &[*mut c_void]) {
    if !on() {
        return;
    }
    let name = crate::object_name(queue);
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(Default::default);
    s.subseq += 1;
    let seq = s.subseq;
    for (pos, &l) in lists.iter().enumerate() {
        let Some(&serial) = s.closed.get(&(l as usize)) else { continue };
        let runs = s.subs.get(&(l as usize, serial)).map_or(0, |x| x.runs) + 1;
        s.subs.insert((l as usize, serial), Sub { queue: name.clone(), value, seq, pos, runs });
    }
}

/// An indirect call's record at byte `off` of real argument buffer `real` (indirect.rs, at
/// recording): its block (and the next, if the record's 32 bytes reach it) is watched.
pub(crate) fn record(real: *mut c_void, off: u64, dispatch: bool) {
    let m = records_mode();
    if m == 0 || m == 2 && !dispatch || real.is_null() {
        return;
    }
    let now = host::meter::presents();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(Default::default);
    for base in [off & !(BLOCK - 1), (off + 31) & !(BLOCK - 1)] {
        if let Some(&id) = s.blocks.get(&(real as usize, base)) {
            s.block_info[id].last = now;
            continue;
        }
        if s.block_info.len() >= MAX_BLOCKS {
            BLOCKS_LEFT.hit();
            continue;
        }
        let Some(res) = (unsafe { ID3D12Resource::from_raw_borrowed(&real) }).cloned() else { return };
        // A read-back heap cannot be a copy source.
        let mut hp = D3D12_HEAP_PROPERTIES::default();
        if unsafe { res.GetHeapProperties(Some(&mut hp), None) }.is_ok() && hp.Type == D3D12_HEAP_TYPE_READBACK {
            return;
        }
        let width = unsafe { res.GetDesc() }.Width;
        if base >= width {
            continue;
        }
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { res.GetDevice(&mut dev) }.is_err() {
            return;
        }
        let dev = dev.map_or(0, |d| d.as_raw() as usize);
        // ponytail: a block holds its buffer alive for the run (a released record buffer is still
        // copied, harmlessly); a weak hold if a run ever shows the memory.
        s.blocks.insert((real as usize, base), s.block_info.len());
        s.block_info.push(Block { res, dev, base, len: BLOCK.min(width - base) & !3, last: now });
    }
}

/// Each range's home, looked up until found (named once either way).
fn resolve(s: &mut State, rs: &[(u64, u64)]) -> Vec<(usize, ID3D12Resource, u64, u64)> {
    s.homes.resize_with(rs.len(), || None);
    s.told.resize(rs.len(), false);
    for (i, &(va, n)) in rs.iter().enumerate() {
        if s.homes[i].is_none() {
            let h = mem::home_covering(va, n, mem::Access::Read).filter(|h| h.is_buffer() && h.contiguous >= n);
            let h = h.filter(|h| {
                let mut hp = D3D12_HEAP_PROPERTIES::default();
                !(unsafe { h.resource.GetHeapProperties(Some(&mut hp), None) }.is_ok() && hp.Type == D3D12_HEAP_TYPE_READBACK)
            });
            if !s.told[i] || h.is_some() {
                let when = if light() { "after every submission (light form)" } else { "before every call" };
                match &h {
                    Some(h) => host::log!("gfx: watch range {va:#x} ({n} bytes): home {} +{:#x} of {:p}, copied by the card {when}", if h.pc == 0 { "in card memory" } else { "in PC memory" }, h.offset, h.resource.as_raw()),
                    None => host::log!("gfx: watch range {va:#x} ({n} bytes): NO HOME yet, nothing copied (asked again at every copy)"),
                }
                s.told[i] = true;
            }
            s.homes[i] = h.map(|h| (h.resource, h.offset));
        }
    }
    rs.iter().enumerate().filter_map(|(i, &(_, n))| s.homes[i].as_ref().map(|(r, o)| (i, r.clone(), *o, n))).collect()
}

/// The next ring slot for `n` bytes, filled with the sentinel: (chunk, offset, its read-back).
fn slot(s: &mut State, dev: &ID3D12Device, n: u64) -> Option<(usize, u64, ID3D12Resource)> {
    let size = n.div_ceil(256) * 256;
    if s.cursor.1 + size > CHUNK {
        s.cursor = ((s.cursor.0 + 1) % RING, 0);
    }
    let (c, o) = s.cursor;
    if o == 0 {
        // Reusing a chunk: its old slots go.
        while s.snaps.front().is_some_and(|f| f.chunk == c) {
            s.snaps.pop_front();
        }
    }
    while s.chunks.len() <= c {
        let back = crate::passes::readback(dev, CHUNK)?;
        let mut at = std::ptr::null_mut();
        unsafe { back.Map(0, None, Some(&mut at)) }.ok()?;
        s.chunks.push(Chunk { back, at: at as usize });
    }
    s.cursor.1 = o + size;
    let ch = &s.chunks[c];
    unsafe { std::slice::from_raw_parts_mut((ch.at + o as usize) as *mut u32, n as usize / 4) }.fill(SENTINEL);
    SNAPS.hit();
    Some((c, o, ch.back.clone()))
}

fn global(sync_before: D3D12_BARRIER_SYNC, sync_after: D3D12_BARRIER_SYNC, before: D3D12_BARRIER_ACCESS, after: D3D12_BARRIER_ACCESS) -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER { SyncBefore: sync_before, SyncAfter: sync_after, AccessBefore: before, AccessAfter: after }
}

unsafe fn barrier(l: &ID3D12GraphicsCommandList7, g: &D3D12_GLOBAL_BARRIER) {
    let grp = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_GLOBAL, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g } };
    unsafe { (Interface::vtable(l).Barrier)(l.as_raw(), 1, &grp) };
}

fn snap(list: *mut c_void, what: &'static str) {
    let rs = ranges();
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(Default::default);
    let Some(&mut (serial, ref mut calls)) = s.lists.get_mut(&(list as usize)) else { return };
    let call = *calls;
    *calls += 1;
    let Some(dev) = crate::passes::device_of(crate::real_of(list)) else { return };
    let plan = resolve(s, rs);
    if plan.is_empty() {
        return;
    }
    let Ok(l7) = unsafe { crate::typed::<crate::List>(list) }.cast::<ID3D12GraphicsCommandList7>() else { return };
    let p = crate::pre_list(list).pipeline.load(Relaxed);
    let pipeline = if p.is_null() { 0 } else { crate::pre_pipeline(p).number.load(Relaxed) };
    let name = crate::object_name(crate::real_of(list));
    let ty = ty_of(list).0;
    // A buffer is written only as an unordered-access view or a copy destination (query resolves
    // too); a global barrier may not name render-target or depth accesses (error 1331: a layout
    // transition), on either list type.
    let writes = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    unsafe { barrier(&l7, &global(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY, writes, D3D12_BARRIER_ACCESS_COPY_SOURCE)) };
    let (v, r) = unsafe { crate::pc::<crate::List>(list) };
    for (i, res, off, n) in plan {
        let Some((c, o, back)) = slot(s, &dev, n) else { break };
        crate::states::read(list, res.as_raw(), D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        unsafe { (v.CopyBufferRegion)(r, back.as_raw(), o, res.as_raw(), off, n) };
        s.snaps.push_back(Snap { range: i, chunk: c, off: o, list: list as usize, serial, name: name.clone(), ty, call, what, pipeline, present: host::meter::presents(), value: 0, note: String::new() });
    }
    unsafe { barrier(&l7, &global(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, writes | D3D12_BARRIER_ACCESS_COPY_SOURCE)) };
}

/// The light form: after an ExecuteCommandLists of a game submission's `lists` (real lists) on
/// `queue`, whose game fence is signalled `value` after them, one copy of each range in a list
/// of ours on the same queue.
pub(crate) fn executed(queue: &ID3D12CommandQueue, value: u64, lists: &[*mut c_void]) {
    let fixed = light() && !ranges().is_empty();
    if !fixed && records_mode() == 0 {
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { queue.GetDevice(&mut dev) }.is_err() {
        return;
    }
    let Some(dev) = dev else { return };
    let ty = unsafe { queue.GetDesc() }.Type;
    let mut g = STATE.lock().unwrap();
    let s = g.get_or_insert_with(Default::default);
    let mut plan = if fixed { resolve(s, ranges()) } else { Vec::new() };
    let now = host::meter::presents();
    let on = dev.as_raw() as usize;
    plan.extend(s.block_info.iter().enumerate().filter(|(_, b)| b.dev == on && b.last + LIVE_PRESENTS >= now && b.len > 0).map(|(id, b)| (MAX_RANGES + id, b.res.clone(), b.base, b.len)));
    if plan.is_empty() {
        return;
    }
    let key = queue.as_raw() as usize;
    let mut lq = match s.queues.remove(&key) {
        Some(q) => q,
        None => {
            let Ok(fence) = (unsafe { dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }) else { return };
            LightQ { fence, next: 0, pool: VecDeque::new() }
        }
    };
    let done = unsafe { lq.fence.GetCompletedValue() };
    let reuse = lq.pool.front().is_some_and(|f| f.2 <= done);
    let made = if reuse {
        let (a, l, _) = lq.pool.pop_front().unwrap();
        (unsafe { a.Reset() }.is_ok() && unsafe { l.Reset(&a, None) }.is_ok()).then_some((a, l))
    } else if lq.pool.len() < LIGHT_LISTS {
        let a: Option<ID3D12CommandAllocator> = unsafe { dev.CreateCommandAllocator(ty) }.ok();
        a.and_then(|a| {
            let l: Option<ID3D12GraphicsCommandList> = unsafe { dev.CreateCommandList(0, ty, &a, None) }.ok();
            l.map(|l| (a, l))
        })
    } else {
        LIGHT_SKIPPED.hit();
        None
    };
    let Some((alloc, list)) = made else {
        s.queues.insert(key, lq);
        return;
    };
    let name = crate::object_name(queue.as_raw());
    let names: Vec<String> = lists.iter().take(8).map(|&l| crate::object_name(l)).collect();
    let note = format!("{}{}", names.join(", "), if lists.len() > 8 { format!(" and {} more", lists.len() - 8) } else { String::new() });
    s.subseq += 1;
    let seq = s.subseq;
    for (i, res, off, n) in plan {
        let Some((c, o, back)) = slot(s, &dev, n) else { break };
        unsafe { list.CopyBufferRegion(&back, o, &res, off, n) };
        s.snaps.push_back(Snap { range: i, chunk: c, off: o, list: 0, serial: seq, name: name.clone(), ty: ty.0, call: 0, what: "after its submission", pipeline: 0, present: host::meter::presents(), value, note: note.clone() });
    }
    if unsafe { list.Close() }.is_ok() {
        if let Ok(cl) = list.cast::<ID3D12CommandList>() {
            unsafe { queue.ExecuteCommandLists(&[Some(cl)]) };
        }
    }
    lq.next += 1;
    let _ = unsafe { queue.Signal(&lq.fence, lq.next) };
    lq.pool.push_back((alloc, list, lq.next));
    s.queues.insert(key, lq);
}

/// The words of a slot, `None` while the card has not copied it (all sentinel).
fn words(s: &State, sn: &Snap, n: u64) -> Option<Vec<u32>> {
    let ch = s.chunks.get(sn.chunk)?;
    let w = unsafe { std::slice::from_raw_parts((ch.at + sn.off as usize) as *const u32, n as usize / 4) }.to_vec();
    (!w.iter().all(|&x| x == SENTINEL)).then_some(w)
}

fn diff(a: &[u32], b: &[u32]) -> String {
    let d: Vec<String> = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(k, (x, y))| format!("w{k} {x:#x}->{y:#x}")).collect();
    let more = d.len().saturating_sub(SHOWN);
    format!("{} word(s): {}{}", d.len(), d[..d.len().min(SHOWN)].join(", "), if more > 0 { format!(" and {more} more") } else { String::new() })
}

/// The per-call copies of range `i`: changes in submission order (`changes`), where the card
/// stopped (`stopped`), and the last copied words with the copy's place.
#[allow(clippy::type_complexity)]
fn per_call(s: &State, i: usize, n: u64) -> (Vec<String>, Vec<String>, Option<(Vec<u32>, String)>, u64) {
    // The recordings, in first-copy order, then by their submission (unsubmitted ones last).
    let mut order: Vec<(usize, u64)> = Vec::new();
    let mut by: HashMap<(usize, u64), Vec<&Snap>> = HashMap::new();
    for sn in s.snaps.iter().filter(|x| x.range == i && x.list != 0) {
        let k = (sn.list, sn.serial);
        by.entry(k).or_insert_with(|| {
            order.push(k);
            Vec::new()
        }).push(sn);
    }
    let first: HashMap<(usize, u64), usize> = order.iter().enumerate().map(|(j, &k)| (k, j)).collect();
    order.sort_by_key(|k| match s.subs.get(k) {
        Some(x) => (0, x.seq, x.pos),
        None => (1, first[k] as u64, 0),
    });
    let (mut changes, mut stopped, mut copied) = (Vec::new(), Vec::new(), 0u64);
    let mut last_on: HashMap<String, (Vec<u32>, String)> = HashMap::new();
    let mut last = None;
    for k in order {
        let sub = s.subs.get(&k);
        let queue = sub.map_or("(not submitted)".to_string(), |x| x.queue.clone());
        let tag = sub.map_or(" [not submitted]".to_string(), |x| format!(" [queue {} value {}{}]", x.queue, x.value, if x.runs > 1 { format!(", run {} times", x.runs) } else { String::new() }));
        let mut prev: Option<(Vec<u32>, &Snap)> = None;
        for sn in &by[&k] {
            let Some(w) = words(s, sn, n) else {
                stopped.push(format!("NOT COPIED YET by the card: list {}{tag} (type {}, recording {}) from call {} ({}, pipeline {}) at present {}", sn.name, sn.ty, sn.serial, sn.call, sn.what, sn.pipeline, sn.present));
                break;
            };
            copied += 1;
            match &prev {
                Some((pw, p)) if *pw != w => changes.push(if p.what == "start" {
                    format!("changed after list {}{tag} (type {}, recording {}) began, before its first call, at present {} (another queue's list, the processor, or ours): {}", p.name, p.ty, p.serial, p.present, diff(pw, &w))
                } else {
                    // A game list cut at a memory wait (sched.rs) is several PC lists: between
                    // them the lists it waited for on other queues run.
                    let cut = if p.name != sn.name { format!(" (across the cut to {}: the lists it waited for on other queues may have written it)", sn.name) } else { String::new() };
                    format!("changed by call {} ({}, pipeline {} [{}]) of list {}{tag} (type {}, recording {}) at present {}{cut}: {}", p.call, p.what, p.pipeline, crate::passes::programs_of(p.pipeline), p.name, p.ty, p.serial, p.present, diff(pw, &w))
                }),
                None => {
                    if let Some((pw, at)) = last_on.get(&queue) {
                        if *pw != w {
                            changes.push(format!("changed BETWEEN LISTS on queue {queue}, before list {}{tag} (type {}, recording {}) began, after {at} (another queue's list, the processor, or ours): {}", sn.name, sn.ty, sn.serial, diff(pw, &w)));
                        }
                    }
                }
                _ => {}
            }
            let at = format!("list {} (recording {}{}) call {}", sn.name, sn.serial, sub.map_or(String::new(), |x| format!(", value {}", x.value)), sn.call);
            last_on.insert(queue.clone(), (w.clone(), at.clone()));
            last = Some((w.clone(), format!("before call {} of list {}{tag}", sn.call, sn.name)));
            prev = Some((w, sn));
        }
    }
    (changes, stopped, last, copied)
}

/// The light form's copies of range `i`, per queue in submission order.
#[allow(clippy::type_complexity)]
fn per_submission(s: &State, i: usize, n: u64) -> (Vec<String>, Vec<String>, Option<(Vec<u32>, String)>, u64) {
    let snaps: Vec<&Snap> = s.snaps.iter().filter(|x| x.range == i && x.list == 0).collect();
    let (mut changes, mut stopped, mut copied) = (Vec::new(), Vec::new(), 0u64);
    let mut last_on: HashMap<String, (Vec<u32>, usize)> = HashMap::new();
    let mut stopped_on: Vec<String> = Vec::new();
    let mut last = None;
    for (j, sn) in snaps.iter().enumerate() {
        let Some(w) = words(s, sn, n) else {
            if !stopped_on.contains(&sn.name) {
                stopped_on.push(sn.name.clone());
                stopped.push(format!("NOT COPIED YET by the card: the copy after queue {}'s submission (value {}, lists {}) at present {}", sn.name, sn.value, sn.note, sn.present));
            }
            continue;
        };
        copied += 1;
        if let Some((pw, pj)) = last_on.get(&sn.name) {
            if *pw != w {
                let between: Vec<String> = snaps[pj + 1..j].iter().filter(|x| x.name != sn.name).map(|x| format!("{} value {}", x.name, x.value)).collect();
                changes.push(format!(
                    "changed on queue {} by its submission up to value {} (lists {}) at present {}, since its copy after value {}; other queues' submissions copied in between: [{}]: {}",
                    sn.name, sn.value, sn.note, sn.present, snaps[*pj].value, between.iter().take(8).cloned().collect::<Vec<_>>().join(", ") + if between.len() > 8 { " ..." } else { "" }, diff(pw, &w)
                ));
            }
        }
        last_on.insert(sn.name.clone(), (w.clone(), j));
        last = Some((w, format!("after queue {}'s submission up to value {}", sn.name, sn.value)));
    }
    (changes, stopped, last, copied)
}

/// The report's lines for every range (try-lock: the stall report never waits).
pub(crate) fn lines() -> Vec<String> {
    let mut out = Vec::new();
    let Ok(g) = STATE.try_lock() else { return out };
    let Some(s) = g.as_ref() else { return out };
    for (i, &(va, n)) in ranges().iter().enumerate() {
        let (changes, stopped, last, copied) = if light() { per_submission(s, i, n) } else { per_call(s, i, n) };
        out.push(format!("gfx: watch range {va:#x} ({n} bytes): {copied} copies by the card in the ring{}, {} changes{}", if light() { " (light form)" } else { "" }, changes.len(), if changes.len() > LINES { format!(" (the last {LINES} shown)") } else { String::new() }));
        let skip = changes.len().saturating_sub(LINES);
        out.extend(changes.into_iter().skip(skip).map(|c| format!("gfx: watch range {va:#x}: {c}")));
        out.extend(stopped.into_iter().map(|c| format!("gfx: watch range {va:#x}: {c}")));
        if let Some((w, at)) = last {
            out.push(format!("gfx: watch range {va:#x}: last words the card copied ({at}): {:x?}", &w[..w.len().min(256)]));
        }
    }
    out
}

/// `VICTORY_WATCH_RECORDS`: the record at byte `off` of its argument buffer (the stall's last
/// begun call): its 8 words as each copy after a submission saw them, where they changed.
pub(crate) fn record_lines(off: u64) -> Vec<String> {
    let mut out = Vec::new();
    if records_mode() == 0 {
        return out;
    }
    let Ok(g) = STATE.try_lock() else { return out };
    let Some(s) = g.as_ref() else { return out };
    for (id, b) in s.block_info.iter().enumerate().filter(|(_, b)| off >= b.base && off < b.base + b.len) {
        let at = ((off - b.base) / 4) as usize;
        let k = (8usize).min(((b.len - (off - b.base)) / 4) as usize);
        // A copy runs on its own queue after that queue's lists; another queue's work running on
        // the card at the same time may be the writer. So each change line names the copy that
        // first saw it, and the submissions whose copies the card had not made (any queue: a list
        // still running, the stalled one too) are named together, every one, not only the first.
        let (mut lines, mut prev, mut copies, mut pending) = (Vec::new(), None::<Vec<u32>>, 0u64, Vec::<String>::new());
        let flush = |lines: &mut Vec<String>, pending: &mut Vec<String>| {
            if !pending.is_empty() {
                lines.push(format!("not copied yet by the card after {} submission(s): {}", pending.len(), pending.join("; ")));
                pending.clear();
            }
        };
        for sn in s.snaps.iter().filter(|x| x.range == MAX_RANGES + id) {
            match words(s, sn, b.len) {
                None => pending.push(format!("queue {}'s up to value {} (lists {}) at present {}", sn.name, sn.value, sn.note, sn.present)),
                Some(w) => {
                    copies += 1;
                    let r = w[at..at + k].to_vec();
                    if prev.as_ref() != Some(&r) {
                        flush(&mut lines, &mut pending);
                        lines.push(format!("first seen changed by the copy after queue {}'s submission up to value {} (lists {}) at present {} (the writer: this submission or any queue's work on the card before this copy): {:x?}", sn.name, sn.value, sn.note, sn.present, r));
                    }
                    prev = Some(r);
                }
            }
        }
        flush(&mut lines, &mut pending);
        out.push(format!("gfx: watch records: the record at +{off:#x} of {:p} (block +{:#x}): {copies} copies after submissions in the ring, {} lines where its words changed{}", b.res.as_raw(), b.base, lines.len(), if lines.len() > RECORD_LINES { format!(" (the last {RECORD_LINES} shown)") } else { String::new() }));
        let skip = lines.len().saturating_sub(RECORD_LINES);
        out.extend(lines.into_iter().skip(skip).map(|l| format!("gfx: watch records: +{off:#x}: {l}")));
    }
    if out.is_empty() {
        out.push(format!("gfx: watch records: no watched block holds +{off:#x} (not a watched call's record, or past the run's {MAX_BLOCKS} blocks)"));
    }
    out
}

/// At the stall report, for its last begun indirect call's record.
pub(crate) fn record_report(prefix: &str, off: u64) {
    for l in record_lines(off) {
        host::log!("{prefix}:   {l}");
    }
}

/// At the stall report.
pub(crate) fn report(prefix: &str) {
    for l in lines() {
        host::log!("{prefix}:   {l}");
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! On WARP with the debug layer, through gfx's wrapped list and its close: a record block in
    //! game memory opened for the card (as the write-only pool kept in PC memory is), written by
    //! two dispatches and one copy, each change named by its call, a processor write between two
    //! submissions on one queue named between them, and no Direct3D error. The light form: one
    //! copy after each submission, a change named by its queue and value, the other queues'
    //! submissions in between listed.
    use super::*;
    use crate::passes::tests::compute;
    use crate::{wrap, Kind, List};

    /// (for argcensus's test, which drives the game's slot 61 and submit) `VICTORY_WATCH_RECORDS`
    /// as `m` (0 off, 2 dispatch), from a fresh state.
    pub(crate) fn records_on(m: u8) {
        *STATE.lock().unwrap() = None;
        TEST_RECORDS.store(m, Relaxed);
    }

    #[test]
    fn parse_takes_ranges() {
        assert_eq!(parse("0x1fc2cdfc30,800"), vec![(0x1fc2cdfc30, 800)]);
        assert_eq!(parse("1000,6; 0x2000,4;bad"), vec![(0x1000, 8), (0x2000, 4)]);
        assert!(parse("").is_empty());
    }

    /// Game memory opened as a heap with one buffer over it (mem's form for PC memory), set as
    /// the home of `home_va`: (its memory, the heap, the buffer).
    fn pc_home(dev: &ID3D12Device, home_va: u64) -> (usize, ID3D12Heap, ID3D12Resource) {
        let len = 1usize << 16;
        let mem_at = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, len, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) };
        let heap: ID3D12Heap = unsafe { dev.cast::<ID3D12Device3>().unwrap().OpenExistingHeapFromAddress(mem_at) }.unwrap();
        let home: ID3D12Resource = unsafe {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            r.unwrap()
        };
        mem::set_home(home_va as usize, len, &home, 0);
        (mem_at as usize, heap, home)
    }

    fn errors() -> u64 {
        crate::d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>()
    }

    /// On a direct list (the stopped lists are direct: its barriers carry the render-target,
    /// depth and resolve accesses) and on a compute list.
    #[test]
    fn the_card_names_the_call_that_changed_a_watched_range_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        body(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, 0x5400_0000_0000);
        body(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE, 0x5500_0000_0000);
    }

    fn body(dev: &ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE, home_va: u64) {
        let dev = dev.clone();
        *STATE.lock().unwrap() = None;
        TEST_LIGHT.store(false, Relaxed);
        let was = errors();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
        let (mem_at, heap, home) = pc_home(&dev, home_va);
        // The block: 16 bytes at +0x100 (words 0..3), and one range with no home.
        *TEST.lock().unwrap() = Some(vec![(home_va + 0x100, 16), (0x10, 4)]);
        let (rs, writer) = compute(&dev, "RWByteAddressBuffer b : register(u0);\n[numthreads(1,1,1)] void main() { b.Store3(0x100, uint3(0, 1, 1)); }");
        let (_, floats) = compute(&dev, "RWByteAddressBuffer b : register(u0);\n[numthreads(1,1,1)] void main() { b.Store(0x104, 0x3E701FC0); }");
        let up: ID3D12Resource = unsafe {
            let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            *(p as *mut u32).add(3) = 0x77;
            r.Unmap(0, None);
            r
        };
        let real: List = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }.unwrap();
        let list = wrap(Kind::List, real.clone()) as *mut c_void;
        opened(list);
        unsafe {
            real.SetComputeRootSignature(&rs);
            real.SetComputeRootUnorderedAccessView(0, home.GetGPUVirtualAddress());
            before(list, "dispatch");
            real.SetPipelineState(&writer);
            real.Dispatch(1, 1, 1); // call 1: (0, 1, 1)
            before(list, "dispatch");
            real.SetPipelineState(&floats);
            real.Dispatch(1, 1, 1); // call 2: word 1 = the float
            before(list, "copy");
            crate::states::write(list, home.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0);
            real.CopyBufferRegion(&home, 0x10c, &up, 12, 4); // call 3: word 3 = 0x77
            assert!(crate::list_close(list).is_ok());
            submitted(q.as_raw(), 7, &[list]);
            q.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
        }
        crate::passes::tests::wait(&q, &f, 1);
        // The processor writes word 2 between this submission and the next on the same queue.
        unsafe { std::ptr::write_volatile((mem_at + 0x108) as *mut u32, 0x55) };
        let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
        let real2: List = unsafe { dev.CreateCommandList(0, ty, &alloc2, None) }.unwrap();
        let list2 = wrap(Kind::List, real2.clone()) as *mut c_void;
        opened(list2);
        unsafe {
            assert!(crate::list_close(list2).is_ok());
            submitted(q.as_raw(), 8, &[list2]);
            q.ExecuteCommandLists(&[Some(real2.cast().unwrap())]);
        }
        crate::passes::tests::wait(&q, &f, 2);
        let l = lines();
        *TEST.lock().unwrap() = None;
        let at = |s: &str| l.iter().filter(|x| x.contains(s)).count();
        assert!(l[0].contains("9 copies by the card") && l[0].contains("4 changes"), "{ty:?} {l:#?}");
        assert!(l.iter().any(|x| x.contains(&format!("type {}", ty.0))), "{l:#?}");
        assert_eq!(at("changed by call 1 (dispatch"), 1, "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 1 (dispatch") && x.contains("value 7]") && x.contains("w1 0x0->0x1") && x.contains("w2 0x0->0x1")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 2 (dispatch") && x.contains("w1 0x1->0x3e701fc0")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 3 (copy") && x.contains("w3 0x0->0x77")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed BETWEEN LISTS on queue") && x.contains("value 8]") && x.contains("value 7) call") && x.contains("w2 0x1->0x55")), "the processor's write between the two submissions: {l:#?}");
        assert!(l.iter().any(|x| x.contains("last words") && x.contains("[0, 3e701fc0, 55, 77]")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("watch range 0x10 (4 bytes): 0 copies")), "the range with no home: {l:#?}");
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "no Direct3D error: {:?}", crate::d3d_ledger::rows_with(""));
        }
        drop(heap);
    }

    /// `VICTORY_WATCH_RECORDS=dispatch`: a dispatch's record block copied after each submission;
    /// the record's words as each copy saw them, where they changed, with queue and value; a draw's
    /// record (not a dispatch) not watched.
    #[test]
    fn every_dispatch_record_is_copied_after_each_submission_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        *STATE.lock().unwrap() = None;
        TEST_RECORDS.store(2, Relaxed);
        let was = errors();
        let (mem_at, heap, home) = pc_home(&dev, 0x5700_0000_0000);
        record(home.as_raw(), 0x100, true);
        record(home.as_raw(), 0x400, false);
        let queue = |ty| -> ID3D12CommandQueue { unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap() };
        let (qd, qc) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT), queue(D3D12_COMMAND_LIST_TYPE_COMPUTE));
        let (fd, fc): (ID3D12Fence, ID3D12Fence) = unsafe { (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()) };
        let (rs, writer) = compute(&dev, "RWByteAddressBuffer b : register(u0);\n[numthreads(1,1,1)] void main() { b.Store3(0x100, uint3(2, 1, 1)); }");
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let real: List = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        unsafe {
            real.SetComputeRootSignature(&rs);
            real.SetComputeRootUnorderedAccessView(0, home.GetGPUVirtualAddress());
            real.SetPipelineState(&writer);
            real.Dispatch(1, 1, 1);
            real.Close().unwrap();
            qd.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
        }
        executed(&qd, 3, &[real.as_raw()]);
        crate::passes::tests::wait(&qd, &fd, 1);
        // Two submissions on two more compute queues held at a wait the card cannot pass (the
        // stalled list's form): their copies are never made, and both are named, not only the first.
        let (q1, q2) = (queue(D3D12_COMMAND_LIST_TYPE_COMPUTE), queue(D3D12_COMMAND_LIST_TYPE_COMPUTE));
        // (A gate each, opened one at a time after: two queues' copies reading the home at once
        // are error 1047.)
        let (g1, g2): (ID3D12Fence, ID3D12Fence) = unsafe { (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()) };
        unsafe {
            q1.Wait(&g1, 1).unwrap();
            q2.Wait(&g2, 1).unwrap();
        }
        executed(&q1, 21, &[]);
        executed(&q2, 22, &[]);
        // The processor writes the float into the record's x, then the compute queue's copy, then
        // the direct queue's (no change).
        unsafe { std::ptr::write_volatile((mem_at + 0x100) as *mut u32, 0x3E70_2000) };
        executed(&qc, 9, &[]);
        crate::passes::tests::wait(&qc, &fc, 1);
        executed(&qd, 4, &[]);
        crate::passes::tests::wait(&qd, &fd, 2);
        let l = record_lines(0x100);
        let none = record_lines(0x400);
        TEST_RECORDS.store(0, Relaxed);
        let (f1, f2): (ID3D12Fence, ID3D12Fence) = unsafe { (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()) };
        unsafe { g1.Signal(1) }.unwrap();
        crate::passes::tests::wait(&q1, &f1, 1);
        unsafe { g2.Signal(1) }.unwrap();
        crate::passes::tests::wait(&q2, &f2, 1);
        assert!(l[0].contains("3 copies after submissions") && l[0].contains("3 lines"), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("not copied yet by the card after 2 submission(s)") && x.contains("up to value 21") && x.contains("up to value 22")), "every uncopied submission named: {l:#?}");
        assert!(l.iter().any(|x| x.contains("first seen changed by the copy after") && x.contains("any queue's work")), "a change names the copy that saw it, not a writer: {l:#?}");
        assert!(l.iter().any(|x| x.contains("up to value 3") && x.contains("[2, 1, 1, 0, 0, 0, 0, 0]")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("up to value 9") && x.contains("[3e702000, 1, 1, 0")), "the first copy with the float names the compute queue's submission: {l:#?}");
        assert!(!l.iter().any(|x| x.contains("up to value 4")), "no change after the direct queue's second: {l:#?}");
        assert!(none[0].contains("no watched block holds +0x400"), "a draw's record is not watched in dispatch mode: {none:#?}");
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "no Direct3D error: {:?}", crate::d3d_ledger::rows_with(""));
        }
        drop(heap);
    }

    /// The light form on a direct and a compute queue: no copy inside a game list; one after
    /// each submission; the change named by its queue and value, the other queue's submission in
    /// between listed.
    #[test]
    fn the_light_form_names_the_submission_after_which_the_words_changed_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        *STATE.lock().unwrap() = None;
        TEST_LIGHT.store(true, Relaxed);
        let was = errors();
        let home_va = 0x5600_0000_0000u64;
        let (mem_at, heap, home) = pc_home(&dev, home_va);
        *TEST.lock().unwrap() = Some(vec![(home_va + 0x100, 16)]);
        let queue = |ty| -> ID3D12CommandQueue { unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap() };
        let (qd, qc) = (queue(D3D12_COMMAND_LIST_TYPE_DIRECT), queue(D3D12_COMMAND_LIST_TYPE_COMPUTE));
        let (fd, fc): (ID3D12Fence, ID3D12Fence) = unsafe { (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()) };
        // A game list on the direct queue writes (0, 1, 1); the per-call form is off, so the
        // wrapped list takes no copy of ours.
        let (rs, writer) = compute(&dev, "RWByteAddressBuffer b : register(u0);\n[numthreads(1,1,1)] void main() { b.Store3(0x100, uint3(0, 1, 1)); }");
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let real: List = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        let list = wrap(Kind::List, real.clone()) as *mut c_void;
        opened(list);
        unsafe {
            real.SetComputeRootSignature(&rs);
            real.SetComputeRootUnorderedAccessView(0, home.GetGPUVirtualAddress());
            before(list, "dispatch");
            real.SetPipelineState(&writer);
            real.Dispatch(1, 1, 1);
            closing(list);
            real.Close().unwrap();
            qd.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
        }
        executed(&qd, 3, &[real.as_raw()]);
        crate::passes::tests::wait(&qd, &fd, 1);
        // The compute queue's submission (no change), then the processor writes word 2, then the
        // direct queue's next submission.
        executed(&qc, 11, &[]);
        crate::passes::tests::wait(&qc, &fc, 1);
        unsafe { std::ptr::write_volatile((mem_at + 0x108) as *mut u32, 0x55) };
        executed(&qd, 4, &[]);
        crate::passes::tests::wait(&qd, &fd, 2);
        let l = lines();
        TEST_LIGHT.store(false, Relaxed);
        *TEST.lock().unwrap() = None;
        assert!(l[0].contains("3 copies by the card in the ring (light form), 1 changes"), "only the three after the submissions: {l:#?}");
        assert!(l.iter().any(|x| x.contains("changed on queue") && x.contains("up to value 4") && x.contains("since its copy after value 3") && x.contains("value 11") && x.contains("w2 0x1->0x55")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("last words") && x.contains("[0, 1, 55, 0]")), "{l:#?}");
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "no Direct3D error: {:?}", crate::d3d_ledger::rows_with(""));
        }
        drop(heap);
    }
}
