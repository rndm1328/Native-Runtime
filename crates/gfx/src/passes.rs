//! Diag: the card's time per pass (`VICTORY_PASS_TIMES=1`), and the list records the
//! indirect-argument census (`VICTORY_INDIRECT_LOG=1`, argcensus.rs) rides on. Never on in release
//! builds; off, no record is made and nothing is written to any list.
//!
//! A record is one recording of one game list (kept by the game list: its recording may span
//! several PC lists, cut at each memory wait and value write, sched.rs; the time the card stands
//! at such a point is its own interval). On direct and
//! compute lists (copy lists have no pipelines and are not timed): a timestamp at the start (the
//! list's creation or reset), one at each draw or dispatch whose game pipeline is not the last
//! one's, and one at the end, resolved at the close into the record's read-back pages (a closed
//! list takes no commands, so "at submit" is at the close). The submission takes the records of
//! its lists; once its fence value has passed, the timestamps become intervals: each logged for a
//! submission over 100 ms on the card (its eight longest), and summed per pipeline into
//! `<run>.passes.tsv` at the run's end. The stall report names each unfinished submission's
//! pipelines in order with their calls (the record has them; the queries have no result yet).
//! Per frame: `<run>.worldpasses.tsv` (worldpasses.rs), each interval of every present over 100
//! draws on one timeline, with the gates' cells and each queue's idle time.

use crate::uses::Use;
use crate::{pre_list, pre_pipeline, real_of, List};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// Timestamps a query page holds.
const PER_PAGE: u32 = 512;
/// A mark's pipeline before the list's first draw or dispatch.
const UNSET: u64 = u64::MAX;
/// A mark's pipeline from a cut (a memory wait or a value write, sched.rs) to the next draw or
/// dispatch: the card's wait at a gate is in this interval, not in a pass's.
pub(crate) const GATE: u64 = u64::MAX - 1;

static PAGES: host::Counter = host::Counter::new("gfx: pass-time query pages made (512 timestamps each; VICTORY_PASS_TIMES)");
static UNTIMED: host::Counter = host::Counter::new("gfx: pass-time recordings left untimed (a query page could not be made)");
static SLOW: host::Counter = host::Counter::new("gfx: submissions over 100 ms on the card (their longest passes logged; VICTORY_PASS_TIMES)");

#[cfg(test)]
thread_local! {
    /// Tests: (pass times, indirect census) on this thread, over the environment.
    pub(crate) static TEST: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

/// Release builds: false at compile time, so every hook is gone there.
fn switch(cell: &OnceLock<bool>, name: &str) -> bool {
    cfg!(debug_assertions) && *cell.get_or_init(|| std::env::var(name).as_deref() == Ok("1"))
}

pub(crate) fn times_on() -> bool {
    #[cfg(test)]
    if let Some(t) = TEST.get() {
        return t.0;
    }
    static S: OnceLock<bool> = OnceLock::new();
    switch(&S, "VICTORY_PASS_TIMES")
}

pub(crate) fn census_on() -> bool {
    #[cfg(test)]
    if let Some(t) = TEST.get() {
        return t.1;
    }
    static S: OnceLock<bool> = OnceLock::new();
    switch(&S, "VICTORY_INDIRECT_LOG")
}

/// A record was ever made: every hook but `opened` acts only on records (a submit may run on a
/// queue worker).
static ANY: AtomicBool = AtomicBool::new(false);
fn any() -> bool {
    cfg!(debug_assertions) && ANY.load(Relaxed)
}

struct Page {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
}
/// Pages of records that are gone (their submissions read or never made).
static POOL: Mutex<Vec<Page>> = Mutex::new(Vec::new());

fn page(dev: &ID3D12Device) -> Option<Page> {
    if let Some(p) = POOL.lock().unwrap().pop() {
        return Some(p);
    }
    let mut heap: Option<ID3D12QueryHeap> = None;
    unsafe { dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PER_PAGE, NodeMask: 0 }, &mut heap) }.ok()?;
    let back = readback(dev, PER_PAGE as u64 * 8)?;
    PAGES.hit();
    Some(Page { heap: heap?, back })
}

/// A read-back buffer of `bytes` (copy destination for life).
pub(crate) fn readback(dev: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r) }.ok()?;
    r
}

/// The device a PC list was made on.
pub(crate) fn device_of(r: *mut c_void) -> Option<ID3D12Device> {
    let l = unsafe { List::from_raw_borrowed(&r) }?;
    let mut d: Option<ID3D12Device> = None;
    unsafe { l.GetDevice(&mut d) }.ok()?;
    d
}

/// The progress words of every record: a small read-back buffer a record, mapped for its life,
/// taken from a pool and given back when the record goes, so buffers are made only until the
/// pool holds the most records ever live at once (lanes2 and lanes3: a buffer made per
/// recording, a hundred a frame, slowed every card memory call until the load stood still; run 5:
/// one buffer for every record was written from every queue at once, error 1047 x335). A
/// record's buffer is `WORDS` words: 0 its progress word; then a ring of the last `RING` indirect
/// calls the card began (the census, argcensus.rs), 8 words each from word 8: 0-4 the call's
/// arguments, 7 its number from 1.
struct Slots {
    bufs: Vec<(ID3D12Resource, usize)>,
    free: Vec<u32>,
}
unsafe impl Send for Slots {}
static SLOTS: Mutex<Slots> = Mutex::new(Slots { bufs: Vec::new(), free: Vec::new() });
static NO_SLOT: host::Counter = host::Counter::new("gfx: pass records with no progress words (their buffer could not be made)");
static SLOT_BUFFERS: host::Counter = host::Counter::new("gfx: progress buffers made for pass records (pooled: as many as records were ever live at once)");

impl Slots {
    const RING: usize = 8;
    const WORDS: usize = 8 + 8 * Self::RING;
    /// A buffer for a record on PC list `r`, zeroed (no card copy into it is in flight: its last
    /// record is gone, so its last submission was read).
    fn take(r: *mut c_void) -> Option<u32> {
        let mut s = SLOTS.lock().unwrap();
        let slot = s.free.pop().or_else(|| {
            let buf = device_of(r).and_then(|d| readback(&d, 4 * Self::WORDS as u64))?;
            let mut p = std::ptr::null_mut();
            unsafe { buf.Map(0, None, Some(&mut p)) }.ok()?;
            SLOT_BUFFERS.hit();
            s.bufs.push((buf, p as usize));
            Some(s.bufs.len() as u32 - 1)
        });
        match slot {
            Some(i) => unsafe { std::ptr::write_bytes(s.bufs[i as usize].1 as *mut u32, 0, Self::WORDS) },
            None => {
                NO_SLOT.hit();
            }
        }
        slot
    }
    fn give_back(slot: u32) {
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).free.push(slot);
    }
    fn buffer(slot: u32) -> Option<*mut c_void> {
        SLOTS.lock().unwrap().bufs.get(slot as usize).map(|b| b.0.as_raw())
    }
    /// The record's words now (try-lock: the stall report reads it).
    fn read(slot: u32) -> Option<[u32; Self::WORDS]> {
        let g = SLOTS.try_lock().ok()?;
        g.bufs.get(slot as usize).map(|b| unsafe { std::ptr::read_volatile(b.1 as *const [u32; Self::WORDS]) })
    }
}

/// The numbers the progress marks copy from: an upload buffer of 0, 1, 2, ... (one for the run).
const NUMBERS: u32 = 1 << 16;
fn numbers(r: *mut c_void) -> Option<&'static ID3D12Resource> {
    static N: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    N.get_or_init(|| {
        let dev = device_of(r)?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: NUMBERS as u64 * 4, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut b: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut b) }.ok()?;
        let b = b?;
        let mut p = std::ptr::null_mut();
        unsafe { b.Map(0, None, Some(&mut p)) }.ok()?;
        for i in 0..NUMBERS {
            unsafe { *(p as *mut u32).add(i as usize) = i };
        }
        unsafe { b.Unmap(0, None) };
        Some(b)
    })
    .as_ref()
}

/// One interval: from its timestamp to the next, on one pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mark {
    pub(crate) pipeline: u64,
    pub(crate) draws: u32,
    pub(crate) dispatches: u32,
    pub(crate) indirect: u32,
    /// Thread groups of its direct dispatches (x * y * z, summed).
    pub(crate) groups: u64,
}

pub(crate) struct Rec {
    times: bool,
    pages: Vec<Page>,
    marks: Vec<Mark>,
    /// Timestamps written: one per mark, then the end.
    stamps: u32,
    /// Where the card is: after each timestamp the card copies that timestamp's number (from 1)
    /// into this record's word of the progress buffer (`Slots`), so a submission that never ends
    /// still says which mark the card last passed (the stall report). 0 is "not begun".
    progress: Option<u32>,
    /// The census's indirect calls (pass times on), by number: each one's mark (index), kind, the
    /// game's place it came from (the wrapper's caller: the object or arena form) and its
    /// arguments' offset in the buffer.
    calls: Vec<(usize, crate::indirect::Shape, usize, u64)>,
    /// (lane I1, `VICTORY_SLOT_TRUTH`) Per indirect call by number: its watched entries' host slots
    /// and generations at the call (only calls that read a watched entry).
    truth: Vec<(usize, crate::views::truth::Entries)>,
    pub(crate) census: crate::argcensus::Copies,
    /// (lane I2) The cuts' waits and writes: (the gate mark's index, cell, value, a wait).
    gates: Vec<(usize, usize, u64, bool)>,
}

impl Drop for Rec {
    fn drop(&mut self) {
        if let Some(slot) = self.progress.take() {
            Slots::give_back(slot);
        }
        POOL.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.pages);
    }
}

impl Rec {
    /// A timestamp at this point of the PC list `(v, r)`; false (and the record untimed from here)
    /// if no page could be had.
    fn stamp(&mut self, v: &<List as Interface>::Vtable, r: *mut c_void) -> bool {
        let (p, i) = ((self.stamps / PER_PAGE) as usize, self.stamps % PER_PAGE);
        if p == self.pages.len() {
            match device_of(r).and_then(|d| page(&d)) {
                Some(pg) => self.pages.push(pg),
                None => {
                    UNTIMED.hit();
                    self.times = false;
                    return false;
                }
            }
        }
        unsafe { (v.EndQuery)(r, self.pages[p].heap.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, i) };
        self.stamps += 1;
        // The progress mark: this timestamp's number, copied by the card at this point of the list.
        if self.progress.is_none() {
            self.progress = Slots::take(r);
        }
        if let (Some(from), Some(to)) = (numbers(r), self.progress.and_then(Slots::buffer)) {
            unsafe { (v.CopyBufferRegion)(r, to, 0, from.as_raw(), (self.stamps % NUMBERS) as u64 * 4, 4) };
        }
        true
    }

    /// An indirect call next (census, pass times on): its `bytes` of arguments at `(real, off)` and
    /// its number, copied by the card into the record's slot right before the call, so a stall
    /// reads the arguments of the last call the card began. (Each call's copies overwrite the
    /// last's; copies of one list run in order on the queue, as the progress words' do.)
    pub(crate) fn last_call(&mut self, list: *mut c_void, v: &<List as Interface>::Vtable, r: *mut c_void, kind: crate::indirect::Shape, from: usize, real: *mut c_void, off: u64, bytes: u64) {
        if self.progress.is_none() {
            self.progress = Slots::take(r);
        }
        let (Some(nums), Some(to)) = (numbers(r), self.progress.and_then(Slots::buffer)) else { return };
        self.calls.push((self.marks.len() - 1, kind, from, off));
        let t = crate::views::truth::at_call(list as usize);
        if !t.is_empty() {
            self.truth.push((self.calls.len(), t));
        }
        let at = (8 + 8 * ((self.calls.len() - 1) % Slots::RING) as u64) * 4;
        unsafe { (v.CopyBufferRegion)(r, to, at, real, off, bytes.min(20)) };
        unsafe { (v.CopyBufferRegion)(r, to, at + 28, nums.as_raw(), (self.calls.len() as u32 % NUMBERS) as u64 * 4, 4) };
    }

    /// The last indirect calls the card began, newest first (at most `Slots::RING`): each (its
    /// number from 1, its `calls` entry, arguments).
    fn last_begun(&self) -> Vec<(usize, (usize, crate::indirect::Shape, usize, u64), Vec<u32>)> {
        let Some(w) = self.progress.and_then(Slots::read) else { return Vec::new() };
        let mut out: Vec<_> = w[8..]
            .chunks(8)
            .filter_map(|e| {
                let n = e[7] as usize;
                let &c = self.calls.get(n.checked_sub(1)?)?;
                let words = match c.1 {
                    crate::indirect::Shape::Draw => 4,
                    crate::indirect::Shape::DrawIndexed => 5,
                    _ => 3,
                };
                Some((n, c, e[..words].to_vec()))
            })
            .collect();
        out.sort_by_key(|x| std::cmp::Reverse(x.0));
        out
    }

    /// What the card has passed of this recording: `None` not begun, else the mark it last passed
    /// (its index and the mark; `None` there: the end, the list is done). Read while in flight.
    fn reached(&self) -> Option<Option<(usize, Mark)>> {
        let k = Slots::read(self.progress?)?[0];
        // (Numbers wrap at NUMBERS: the stamps are fewer in every list seen.)
        (k != 0).then(|| self.marks.get(k as usize - 1).filter(|_| k < self.stamps || self.marks.len() as u32 == self.stamps).map(|m| (k as usize - 1, *m)))
    }

    /// The timestamps, read back (the submission is done).
    fn read(&self) -> Vec<u64> {
        let mut t = Vec::with_capacity(self.stamps as usize);
        for (k, pg) in self.pages.iter().enumerate() {
            let n = (self.stamps - (k as u32 * PER_PAGE).min(self.stamps)).min(PER_PAGE) as usize;
            let mut p = std::ptr::null_mut();
            if unsafe { pg.back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: n * 8 }), Some(&mut p)) }.is_err() {
                return Vec::new();
            }
            t.extend_from_slice(unsafe { std::slice::from_raw_parts(p as *const u64, n) });
            unsafe { pg.back.Unmap(0, Some(&D3D12_RANGE::default())) };
        }
        t
    }

    /// Each interval with its milliseconds (`ms` a tick), in the list's order (as `report` reads them).
    #[cfg(test)]
    pub(crate) fn intervals(&self, ms: f64) -> Vec<(Mark, f64)> {
        if !self.times {
            return Vec::new();
        }
        self.read().windows(2).zip(&self.marks).map(|(w, m)| (*m, w[1].saturating_sub(w[0]) as f64 * ms)).collect()
    }
}

enum Entry {
    Open(Rec),
    Closed(Arc<Rec>),
}
/// Records by game list.
static LISTS: Mutex<Option<HashMap<usize, Entry>>> = Mutex::new(None);

/// A list's open record, if it has one.
pub(crate) fn with_open<R>(list: *mut c_void, f: impl FnOnce(&mut Rec) -> R) -> Option<R> {
    if !any() {
        return None;
    }
    match LISTS.lock().unwrap().as_mut()?.get_mut(&(list as usize)) {
        Some(Entry::Open(r)) => Some(f(r)),
        _ => None,
    }
}

/// A list was created or reset (after the PC list's own reset): a new record, the old one left to
/// its submissions.
pub(crate) fn opened(list: *mut c_void) {
    crate::rangewatch::opened(list);
    let (times, census) = (times_on(), census_on());
    if !times && !census {
        return;
    }
    let (v, r) = unsafe { crate::pc::<List>(list) };
    if unsafe { (v.base__.GetType)(r) } == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }
    static HOOKED: std::sync::Once = std::sync::Once::new();
    HOOKED.call_once(|| host::on_write(write));
    ANY.store(true, Relaxed);
    let mut rec = Rec { times, pages: Vec::new(), marks: vec![Mark { pipeline: UNSET, draws: 0, dispatches: 0, indirect: 0, groups: 0 }], stamps: 0, progress: None, calls: Vec::new(), truth: Vec::new(), census: Default::default(), gates: Vec::new() };
    if times {
        crate::sched::before_work(list);
        rec.stamp(v, r);
    }
    LISTS.lock().unwrap().get_or_insert_with(Default::default).insert(list as usize, Entry::Open(rec));
}

/// The list's PC list ends here at a memory wait or a value write (sched.rs, before its close):
/// a timestamp, and what follows until the next draw or dispatch is the gate's interval.
pub(crate) fn cut(list: *mut c_void) {
    with_open(list, |rec| {
        let (v, r) = unsafe { crate::pc::<List>(list) };
        if rec.times && rec.marks.last().unwrap().pipeline != GATE && rec.stamp(v, r) {
            rec.marks.push(Mark { pipeline: GATE, draws: 0, dispatches: 0, indirect: 0, groups: 0 });
        }
    });
}

/// (lane I2) A cut's memory wait (`wait`) or value write on the cell at `at`, after its `cut`:
/// named on the record's gate mark.
pub(crate) fn gate(list: *mut c_void, at: usize, value: u64, wait: bool) {
    with_open(list, |rec| {
        if rec.times && rec.marks.last().unwrap().pipeline == GATE {
            rec.gates.push((rec.marks.len() - 1, at, value, wait));
        }
    });
}

/// Pipeline number -> its programs (as the census names them).
static NAMES: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

/// A draw or dispatch the card will run (after every skip), with the list's current pipeline.
pub(crate) fn call(list: *mut c_void, what: Use, indirect: bool) {
    crate::rangewatch::before(list, match (what, indirect) {
        (Use::Draw, false) => "draw",
        (Use::Dispatch, false) => "dispatch",
        (Use::Mesh, false) => "mesh dispatch",
        (Use::Draw, true) => "indirect draw",
        (Use::Dispatch, true) => "indirect dispatch",
        (Use::Mesh, true) => "indirect mesh dispatch",
    });
    if !any() {
        return;
    }
    if !matches!(what, Use::Dispatch) && census_on() {
        crate::argcensus::draw_seen();
    }
    let p = pre_list(list).pipeline.load(Relaxed);
    let n = if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) };
    let named = with_open(list, |rec| {
        if !rec.times {
            return false;
        }
        let last = rec.marks.last().unwrap().pipeline;
        let new = last != n;
        if last == UNSET {
            rec.marks.last_mut().unwrap().pipeline = n;
        } else if new {
            let (v, r) = unsafe { crate::pc::<List>(list) };
            if rec.stamp(v, r) {
                rec.marks.push(Mark { pipeline: n, draws: 0, dispatches: 0, indirect: 0, groups: 0 });
            }
        }
        let m = rec.marks.last_mut().unwrap();
        match what {
            Use::Dispatch => m.dispatches += 1,
            _ => m.draws += 1,
        }
        m.indirect += indirect as u32;
        new
    });
    if named == Some(true) && !p.is_null() {
        let mut g = NAMES.lock().unwrap();
        g.get_or_insert_with(Default::default).entry(n).or_insert_with(|| pre_pipeline(p).made().and_then(|m| m.programs.clone()).unwrap_or_default());
    }
}

/// A direct dispatch of `n` thread groups (after its `call`): added to the list's current mark.
pub(crate) fn groups(list: *mut c_void, n: u64) {
    with_open(list, |rec| rec.marks.last_mut().unwrap().groups += n);
}

/// At the list's close, before the PC list's: the end timestamp and the pages resolved.
pub(crate) fn closing(list: *mut c_void) {
    if !any() {
        return;
    }
    let (v, r) = unsafe { crate::pc::<List>(list) };
    let mut g = LISTS.lock().unwrap();
    let Some(m) = g.as_mut() else { return };
    match m.remove(&(list as usize)) {
        Some(Entry::Open(mut rec)) => {
            if rec.times && rec.stamp(v, r) {
                for (k, pg) in rec.pages.iter().enumerate() {
                    let n = (rec.stamps - k as u32 * PER_PAGE).min(PER_PAGE);
                    unsafe { (v.ResolveQueryData)(r, pg.heap.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, 0, n, pg.back.as_raw(), 0) };
                }
            }
            m.insert(list as usize, Entry::Closed(Arc::new(rec)));
        }
        Some(other) => {
            m.insert(list as usize, other);
        }
        None => {}
    }
}

struct Sub {
    fence: ID3D12Fence,
    value: u64,
    queue: String,
    /// Milliseconds a tick of the queue's timestamps.
    ms: f64,
    lists: Vec<(String, Arc<Rec>)>,
    /// (lane I2) The present it was submitted in, and the queue's calibration then.
    present: u64,
    clock: Option<crate::worldpasses::Clock>,
    /// The game's queue waits issued before it.
    waits: Vec<String>,
}
unsafe impl Send for Sub {}
static PENDING: Mutex<Vec<Sub>> = Mutex::new(Vec::new());

/// Per pipeline: (total ms, calls, longest interval ms, intervals).
static TOTALS: Mutex<Option<HashMap<u64, (f64, u64, f64, u64)>>> = Mutex::new(None);

/// A submission of `lists` to the real queue `queue`, which signals `value` on `fence` after them,
/// after the game's queue waits `waits` (worldpasses.rs's labels). Submissions done by now are
/// read first.
pub(crate) fn submitted(queue: *mut c_void, fence: &ID3D12Fence, value: u64, lists: &[*mut c_void], waits: Vec<String>) {
    crate::rangewatch::submitted(queue, value, lists);
    if !any() {
        return;
    }
    collect(false);
    let recs: Vec<(String, Arc<Rec>)> = {
        let g = LISTS.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        lists.iter().filter_map(|&l| match m.get(&(l as usize)) {
            Some(Entry::Closed(r)) => Some((crate::object_name(real_of(l)), r.clone())),
            _ => None,
        }).collect()
    };
    if recs.is_empty() {
        return;
    }
    for (_, r) in &recs {
        crate::argcensus::submitting(&r.census);
    }
    let q = unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) };
    let ms = q.and_then(|q| unsafe { q.GetTimestampFrequency() }.ok()).filter(|&f| f != 0).map_or(0.0, |f| 1e3 / f as f64);
    let clock = q.and_then(|q| crate::worldpasses::Clock::of(q, ms));
    PENDING.lock().unwrap().push(Sub { fence: fence.clone(), value, queue: crate::object_name(queue), ms, lists: recs, present: crate::worldpasses::present_now(), clock, waits });
}

/// Every submission the card is past: its intervals and census copies read, reported, summed.
/// `quiet`: try-locks only (the run's end and stall writers).
pub(crate) fn collect(quiet: bool) {
    let done: Vec<Sub> = {
        let mut p = match PENDING.try_lock() {
            Ok(p) => p,
            Err(_) if quiet => return,
            Err(_) => PENDING.lock().unwrap(),
        };
        // (A removed device completes every fence at all ones: those submissions are not done;
        // they stay for the removal's report, which says where the card was in each.)
        let (done, waiting) = std::mem::take(&mut *p).into_iter().partition(|s| {
            let v = unsafe { s.fence.GetCompletedValue() };
            v != u64::MAX && v >= s.value
        });
        *p = waiting;
        done
    };
    for s in done {
        report(&s, quiet);
    }
}

fn report(s: &Sub, quiet: bool) {
    let mut all: Vec<(&str, Mark, f64)> = Vec::new();
    let (mut first, mut last) = (u64::MAX, 0u64);
    let mut world = Vec::new();
    for (name, rec) in &s.lists {
        crate::argcensus::done(&rec.census, quiet);
        if !rec.times {
            continue;
        }
        let t = rec.read();
        if let (Some(&a), Some(&b)) = (t.first(), t.last()) {
            first = first.min(a);
            last = last.max(b);
        }
        all.extend(t.windows(2).zip(&rec.marks).map(|(w, m)| (name.as_str(), *m, w[1].saturating_sub(w[0]) as f64 * s.ms)));
        let gates = rec.gates.iter().map(|&(k, at, v, wait)| (k, if wait { format!("wait {at:#x} >= {v} (written by {})", crate::sched::writer(at)) } else { format!("write {at:#x} = {v}") })).collect();
        world.push(crate::worldpasses::ListTimes { name: name.as_str(), ticks: t, marks: &rec.marks, gates });
    }
    if let Some(c) = s.clock {
        crate::worldpasses::add(s.present, &s.queue, c, world, &s.waits, quiet);
    }
    if all.is_empty() {
        return;
    }
    if let Some(mut g) = if quiet { TOTALS.try_lock().ok() } else { Some(TOTALS.lock().unwrap()) } {
        let t = g.get_or_insert_with(Default::default);
        for (_, m, ms) in &all {
            let e = t.entry(m.pipeline).or_default();
            e.0 += ms;
            e.1 += (m.draws + m.dispatches) as u64;
            e.2 = e.2.max(*ms);
            e.3 += 1;
        }
    }
    let span = last.saturating_sub(first) as f64 * s.ms;
    if span <= 100.0 {
        return;
    }
    SLOW.hit();
    host::log!("gfx: pass time: a submission of {span:.0} ms on the card: queue {}, signal {}, {} lists, {} passes; its longest:", s.queue, s.value, s.lists.len(), all.len());
    all.sort_by(|a, b| b.2.total_cmp(&a.2));
    let names = if quiet { NAMES.try_lock().ok() } else { Some(NAMES.lock().unwrap()) };
    for (list, m, ms) in all.iter().take(8) {
        let programs = names.as_ref().and_then(|n| n.as_ref()).and_then(|n| n.get(&m.pipeline)).map_or("", |s| s.as_str());
        host::log!("gfx: pass time: list {list} pipeline {} [{programs}] {ms:.2} ms, {} draws, {} dispatches ({} groups), {} indirect", shown(m.pipeline), m.draws, m.dispatches, m.groups, m.indirect);
    }
}

/// A pipeline's programs as the census named them ("" if not named; try-lock).
pub(crate) fn programs_of(n: u64) -> String {
    NAMES.try_lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(&n).cloned())).unwrap_or_default()
}

pub(crate) fn shown(n: u64) -> String {
    match n {
        UNSET => "(no draw)".into(),
        GATE => "(at a memory wait or value write)".into(),
        _ => n.to_string(),
    }
}

/// The stall report's lines for one queue (`fence` its own): each submission the card has not
/// finished, its lists' pipelines in order with their calls, and its census samples as the card
/// left them (returned). Try-locks only.
pub(crate) fn stall(prefix: &str, fence: Option<&ID3D12Fence>) -> Vec<Vec<u32>> {
    let mut seen = Vec::new();
    let Some(f) = fence else { return seen };
    if !any() {
        return seen;
    }
    let Ok(p) = PENDING.try_lock() else {
        host::log!("{prefix}:   pass records: the lock is held");
        return seen;
    };
    // At a device removal the fence reads all ones: every submission still kept is one the card
    // had not finished when it was last read.
    let done = match unsafe { f.GetCompletedValue() } {
        u64::MAX => 0,
        v => v,
    };
    for s in p.iter().filter(|s| s.fence.as_raw() == f.as_raw() && s.value > done) {
        for (name, rec) in &s.lists {
            let passes: Vec<String> = rec.marks.iter().map(|m| format!("{} ({} draws, {} dispatches, {} indirect)", shown(m.pipeline), m.draws, m.dispatches, m.indirect)).collect();
            host::log!("{prefix}:   not finished by the card: signal {}: list {name} ran pipelines {}", s.value, if rec.times { passes.join(", ") } else { "(not timed)".into() });
            // Where the card is in this list (the progress marks).
            if rec.times {
                let names = NAMES.try_lock().ok();
                let at = match rec.reached() {
                    None => "not begun by the card".to_string(),
                    Some(None) => "done by the card".to_string(),
                    Some(Some((k, m))) => {
                        let programs = names.as_ref().and_then(|n| n.as_ref()).and_then(|n| n.get(&m.pipeline)).map_or("", |s| s.as_str());
                        format!("THE CARD IS HERE: past mark {} of {}, in or after pipeline {} [{programs}] ({} draws, {} dispatches of {} groups, {} indirect)", k + 1, rec.marks.len(), shown(m.pipeline), m.draws, m.dispatches, m.groups, m.indirect)
                    }
                };
                host::log!("{prefix}:   card progress: signal {}: list {name}: {at}", s.value);
                // The last indirect call the card began in it (census on): the one it is in, if
                // it is in an indirect call.
                if !rec.calls.is_empty() {
                    let begun = rec.last_begun();
                    if begun.is_empty() {
                        host::log!("{prefix}:   last indirect call begun by the card: signal {}: list {name}: none begun by the card", s.value);
                    }
                    for (i, (n, (k, kind, from, off), w)) in begun.into_iter().enumerate() {
                        host::log!(
                            "{prefix}:   {} indirect call begun by the card: signal {}: list {name}: call {n} of {} (in mark {} of {}, pipeline {}), kind {kind:?} from {} at +{off:#x} of its buffer: {w:?}{}",
                            if i == 0 { "last" } else { "earlier" },
                            s.value,
                            rec.calls.len(),
                            k + 1,
                            rec.marks.len(),
                            shown(rec.marks[k].pipeline),
                            crate::argcensus::place(from),
                            if crate::argcensus::huge(kind, &w) { " HUGE" } else { "" }
                        );
                        if i == 0 {
                            crate::rangewatch::record_report(prefix, off);
                            if let Some((_, t)) = rec.truth.iter().find(|x| x.0 == n) {
                                crate::views::truth::at_card(prefix, t);
                            }
                        }
                    }
                }
            }
            seen.extend(crate::argcensus::peek(prefix, &rec.census));
        }
    }
    // (lane I2) The watched programs' last inputs (VICTORY_WATCH_PROGRAM), once a present.
    static PRINTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    if PRINTED.swap(host::meter::presents(), Relaxed) != host::meter::presents() {
        crate::watch::report(prefix);
        crate::rangewatch::report(prefix);
    }
    seen
}

/// `<run>.passes.tsv`: per pipeline, its card time over the run.
fn write() {
    collect(true);
    crate::worldpasses::write();
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let (Ok(t), Ok(n)) = (TOTALS.try_lock(), NAMES.try_lock()) else { return };
    let mut rows: Vec<_> = t.as_ref().map(|t| t.iter().collect()).unwrap_or_default();
    rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    let mut text = String::from("pipeline\tprograms\ttotal_ms\tcalls\tlongest_ms\tintervals\n");
    for (p, (ms, calls, longest, k)) in rows {
        let programs = n.as_ref().and_then(|n| n.get(p)).map_or("", |s| s.as_str());
        text += &format!("{}\t{programs}\t{ms:.3}\t{calls}\t{longest:.3}\t{k}\n", shown(*p));
    }
    let mut path = host::paths::logs_dir().join(run);
    path.as_mut_os_string().push(".passes.tsv");
    let _ = std::fs::write(path, text);
}

#[cfg(test)]
pub(crate) mod tests {
    //! On WARP with the debug layer: a list of three pipelines gives three intervals, each with its
    //! calls, read once its submission is done; with the switch off the list gets no record (so no
    //! query of ours is written into it).
    use super::*;
    use crate::{wrap, Kind};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::core::s;

    pub(crate) fn compute(dev: &ID3D12Device, src: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        unsafe { D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("passes-test"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None) }.unwrap();
        let code = code.unwrap();
        let p = D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
        let d = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &p, ..Default::default() };
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        unsafe { D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
        let b = blob.unwrap();
        let rs: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())) }.unwrap();
        let pso = unsafe {
            dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                ..Default::default()
            })
        }
        .unwrap();
        (rs, pso)
    }

    pub(crate) fn uav_buffer(dev: &ID3D12Device, bytes: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    }

    /// A game pipeline object of ours over `pso`, numbered `n`.
    pub(crate) fn game_pipeline(pso: &ID3D12PipelineState, n: u64) -> *mut c_void {
        let p = wrap(Kind::Pipeline, pso.clone()) as *mut c_void;
        pre_pipeline(p).number.store(n, Relaxed);
        p
    }

    pub(crate) fn wait(q: &ID3D12CommandQueue, f: &ID3D12Fence, value: u64) {
        unsafe {
            q.Signal(f, value).unwrap();
            while f.GetCompletedValue() < value {
                std::thread::yield_now();
            }
        }
    }

    /// (lane I2) A frame of two submissions on one queue, the first cut at a memory wait: its
    /// rows are the passes in order, the gate with its cell, the idle between the two lists, and
    /// per queue the passes, gates and idle add to its span.
    #[test]
    fn a_world_frame_is_accounted_to_passes_gates_and_idle_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
        crate::name_object(&q.cast().unwrap(), "world frame test queue");
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let uav = uav_buffer(&dev, 4096);
        let progs: Vec<_> = (0..3).map(|k| compute(&dev, &format!("RWStructuredBuffer<uint> u : register(u0);\n[numthreads(1,1,1)] void main(uint3 g : SV_GroupID) {{ u[{k} * 16 + g.x] = {k}; }}"))).collect();
        let game: Vec<_> = progs.iter().zip(201..).map(|((_, p), n)| game_pipeline(p, n)).collect();
        const PRESENT: u64 = 7_000_001;
        TEST.set(Some((true, false)));
        crate::worldpasses::TEST_PRESENT.set(Some(PRESENT));
        // Two lists, two submissions: [201, cut at a wait, 202] then [203].
        for (value, which) in [(1u64, &[0usize, 1][..]), (2, &[2][..])] {
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
            let real: List = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }.unwrap();
            let list = wrap(Kind::List, real.clone()) as *mut c_void;
            opened(list);
            unsafe {
                for (i, &k) in which.iter().enumerate() {
                    if i > 0 {
                        cut(list);
                        gate(list, 0x1000, 5, true);
                    }
                    let (rs, pso) = &progs[k];
                    real.SetComputeRootSignature(rs);
                    real.SetPipelineState(pso);
                    real.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
                    pre_list(list).pipeline.store(game[k], Relaxed);
                    call(list, Use::Dispatch, false);
                    real.Dispatch(64, 1, 1);
                }
                closing(list);
                real.Close().unwrap();
                q.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
            }
            submitted(q.as_raw(), &f, value, &[list], if value == 2 { vec!["the game's wait: test".into()] } else { Vec::new() });
            wait(&q, &f, value);
        }
        collect(false);
        TEST.set(None);
        crate::worldpasses::TEST_PRESENT.set(None);
        let text = crate::worldpasses::take_all(0);
        let rows: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect::<Vec<_>>()).filter(|r| r[0] == PRESENT.to_string() && (r[1] == "world frame test queue" || r[1] == "all")).collect();
        assert!(rows.iter().all(|r| r.len() == crate::worldpasses::HEADER.split('\t').count()), "every row has the header's columns: {text}");
        let kinds: Vec<(&str, &str)> = rows.iter().filter(|r| !r[4].contains(':')).map(|r| (r[4], r[5])).collect();
        assert_eq!(kinds, [("pass", "201"), ("gate", "(at a memory wait or value write)"), ("pass", "202"), ("idle", "(idle)"), ("pass", "203")], "{text}");
        let gate = rows.iter().find(|r| r[4] == "gate").unwrap();
        assert_eq!(rows.iter().find(|r| r[4] == "idle").unwrap()[12], "the game's wait: test", "the idle before a submission names the game's queue waits before it");
        assert_eq!(gate[12], "wait 0x1000 >= 5 (written by no cell)", "the gate names its cell and its writer");
        let sum = |k: &str| rows.iter().find(|r| r[4] == k).unwrap_or_else(|| panic!("{k}: {text}"))[8].parse::<f64>().unwrap();
        let (pass, gates, idle, span) = (sum("sum:pass"), sum("sum:gate"), sum("sum:idle"), sum("sum:span"));
        assert!(pass > 0.0 && idle > 0.0, "{text}");
        assert!((pass + gates + idle - span).abs() < 0.01, "passes {pass} + gates {gates} + idle {idle} = span {span}");
        assert!((sum("frame:span") - span).abs() < 0.01, "one queue: the frame's span is the queue's");
    }

    #[test]
    fn three_pipelines_give_three_intervals_and_off_no_record_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let errors = || crate::d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
        let was = errors();
        // A direct list and a compute list (the game times both kinds of queue).
        let mut game = Vec::new();
        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
            let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
            let uav = uav_buffer(&dev, 4096);
            let progs: Vec<_> = (0..3).map(|k| compute(&dev, &format!("RWStructuredBuffer<uint> u : register(u0);\n[numthreads(1,1,1)] void main(uint3 g : SV_GroupID) {{ u[{k} * 16 + g.x] = {k}; }}"))).collect();
            game = progs.iter().zip(101..).map(|((_, p), n)| game_pipeline(p, n)).collect::<Vec<_>>();

            // Three argument records the census's last-call copies read (an upload buffer).
            let records: ID3D12Resource = unsafe {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r).unwrap();
                let r = r.unwrap();
                let mut p = std::ptr::null_mut();
                r.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping([7u32, 1, 1, 8, 1, 1, 9, 1, 1].as_ptr(), p as *mut u32, 9);
                r.Unmap(0, None);
                r
            };

            TEST.set(Some((true, false)));
            let real: List = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }.unwrap();
            let list = wrap(Kind::List, real.clone()) as *mut c_void;
            opened(list);
            unsafe {
                for (k, ((rs, pso), &g)) in progs.iter().zip(&game).enumerate() {
                    real.SetComputeRootSignature(rs);
                    real.SetPipelineState(pso);
                    real.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
                    pre_list(list).pipeline.store(g, Relaxed);
                    for j in 0..=k {
                        call(list, Use::Dispatch, k == 2);
                        if k == 2 {
                            let (v, r) = crate::pc::<List>(list);
                            with_open(list, |rec| rec.last_call(list, v, r, crate::indirect::Shape::Dispatch, 0, records.as_raw(), j as u64 * 12, 12));
                        }
                        real.Dispatch(4, 1, 1);
                    }
                }
                closing(list);
                real.Close().unwrap();
                q.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
            }
            submitted(q.as_raw(), &f, 1, &[list], Vec::new());
            wait(&q, &f, 1);
            let rec = match LISTS.lock().unwrap().as_ref().unwrap().get(&(list as usize)) {
                Some(Entry::Closed(r)) => r.clone(),
                _ => panic!("the list's record is closed at its close"),
            };
            let ms = 1e3 / unsafe { q.GetTimestampFrequency() }.unwrap() as f64;
            let iv = rec.intervals(ms);
            assert_eq!(rec.stamps, 4, "start, two changes, end");
            assert!(matches!(rec.reached(), Some(None)), "the progress mark reads the end once the card ran the list: {:?}", rec.reached());
            let d = crate::indirect::Shape::Dispatch;
            assert_eq!(rec.last_begun(), [(3, (2, d, 0, 24), vec![9, 1, 1]), (2, (2, d, 0, 12), vec![8, 1, 1]), (1, (2, d, 0, 0), vec![7, 1, 1])], "the last calls' numbers, marks, offsets and arguments, newest first, as the card copied them");
            let marks: Vec<Mark> = iv.iter().map(|x| x.0).collect();
            assert_eq!(marks, [101, 102, 103].iter().zip(1..).map(|(&p, k)| Mark { pipeline: p, draws: 0, dispatches: k, indirect: if p == 103 { 3 } else { 0 }, groups: 0 }).collect::<Vec<_>>());
            assert!(iv.iter().all(|x| x.1 >= 0.0 && x.1 < 10_000.0), "{iv:?}");
            drop(rec);
            collect(false);
            assert!(!PENDING.lock().unwrap().iter().any(|s| s.fence.as_raw() == f.as_raw()), "the done submission is read and gone");
            let t = TOTALS.lock().unwrap();
            assert!([101, 102, 103].iter().all(|p| t.as_ref().unwrap().contains_key(p)));
            drop(t);
        }

        // Off: no record, so nothing of ours goes into the list.
        TEST.set(Some((false, false)));
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let real2: List = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.unwrap();
        let list2 = wrap(Kind::List, real2.clone()) as *mut c_void;
        opened(list2);
        pre_list(list2).pipeline.store(game[0], Relaxed);
        call(list2, Use::Dispatch, false);
        closing(list2);
        assert!(!LISTS.lock().unwrap().as_ref().unwrap().contains_key(&(list2 as usize)), "switch off: no record");
        TEST.set(None);
        unsafe { real2.Close() }.unwrap();
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "{:?}", crate::d3d_ledger::rows_with(""));
        }
    }
}
