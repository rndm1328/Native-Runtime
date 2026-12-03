//! One state model for buffers (lane S): the state Direct3D 12's debug layer holds for each
//! buffer, kept per list, so every barrier gfx sends names the buffer's real before-state.
//!
//! What the layer does with buffers (measured on WARP, lane S's hand-back): a buffer starts in
//! COMMON whatever state it is made in; reads promote it from COMMON and add up; one write
//! promotes it from COMMON; a promoted or explicit state lasts to the end of the
//! ExecuteCommandLists, across its lists; then every buffer is COMMON again. Enhanced buffer
//! barriers (slot 146) do not change what it holds. So a list's buffers start in COMMON only if
//! the lists before it in the same submission left them there: each list returns every buffer it
//! moved to COMMON at its close, and inside a list every write and every game transition takes
//! its before-state from here. The console has no buffer states; the game's own windows of one
//! home share that home's one state here, so a game buffer's own idea of its state is never used.
//!
//! A buffer a list only read (promoted, never moved by a barrier nor written) is not returned:
//! a transition there is an access of its own, and the layer bars it while another queue still
//! reads the buffer (error 1047, lanes1: the compute queue's close-time return met the direct
//! queue's reads). It stays in its read state to the end of the submission, where it decays; a
//! later list in the same batch that reads it only adds to that state, and one that needs it in
//! COMMON (a write, a barrier from the model's state) starts a new ExecuteCommandLists (`joins`,
//! called by `sched::run`; one queue's submissions run in order, so nothing waits).
//!
//! Fed by the uses the layer checks: copies (source and destination), query resolves,
//! ExecuteIndirect's argument and count buffers, bound index buffers at indexed draws
//! (DrawIndexedInstanced / ExecuteIndirect(DrawIndexed)), and the game's legacy transitions
//! (slot 26). Root views are not checked by the layer, so they are not fed.

use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(test)]
pub(crate) static ERROR_TEXTS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

static WRITES_MOVED: host::Counter = host::Counter::new("gfx states: buffers moved to a write state for a write after a read or another write in their list");
static READS_MOVED: host::Counter = host::Counter::new("gfx states: buffers moved to a read state for a read after a write (or an explicit state without it) in their list");
static GAME_KEPT: host::Counter = host::Counter::new("gfx states: the game's legacy buffer transitions sent from the buffer's real state");
static GAME_SAME: host::Counter = host::Counter::new("gfx states: the game's legacy buffer transitions left out (the buffer is already there)");
static CLOSE_BACK: host::Counter = host::Counter::new("gfx states: buffers returned to COMMON at their list's close (the next list in the submission starts them there)");
static LEFT_READ: host::Counter = host::Counter::new("gfx states: buffers a list only read, left in their read state at its close (no transition: error 1047's class)");
static BATCH_CUTS: host::Counter = host::Counter::new("gfx states: submissions split before a list that needs COMMON on a buffer an earlier list in the batch left in a read state");
static FAST_READ_HITS: host::Counter = host::Counter::new("gfx states: fast-read cache hits (lock-free read check skipped bufs mutex)");
static FAST_READ_MISSES: host::Counter = host::Counter::new("gfx states: fast-read cache misses (fell through to bufs mutex)");

const WRITES: i32 = D3D12_RESOURCE_STATE_COPY_DEST.0 | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 | D3D12_RESOURCE_STATE_RESOLVE_DEST.0 | D3D12_RESOURCE_STATE_STREAM_OUT.0 | D3D12_RESOURCE_STATE_RENDER_TARGET.0 | D3D12_RESOURCE_STATE_DEPTH_WRITE.0;

/// A buffer one list has used: the state the layer holds for it at this point of the list.
struct Buf {
    real: usize,
    now: i32,
    /// `now` was set by a barrier (it does not grow by promotion).
    explicit: bool,
    /// A barrier was sent for it in this list (its start state was relied on).
    moved: bool,
    /// A buffer with a state of its own: not on an upload or read-back heap (those keep theirs for life).
    tracked: bool,
}

/// A list's buffers (in `Pre`), emptied at reset and close.
#[derive(Default)]
pub(crate) struct Bufs(Vec<Buf>);

fn tracked(real: *mut c_void) -> bool {
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&real) }) else { return false };
    if unsafe { r.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return false;
    }
    let mut p = D3D12_HEAP_PROPERTIES::default();
    // A reserved buffer has no heap properties: its own state.
    unsafe { r.GetHeapProperties(Some(&mut p), None) }.is_err() || !matches!(p.Type, D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK)
}

impl Bufs {
    fn at(&mut self, real: *mut c_void) -> Option<&mut Buf> {
        let k = match self.0.iter().position(|b| b.real == real as usize) {
            Some(k) => k,
            None => {
                self.0.push(Buf { real: real as usize, now: 0, explicit: false, moved: false, tracked: tracked(real) });
                self.0.len() - 1
            }
        };
        Some(&mut self.0[k]).filter(|b| b.tracked)
    }
}

unsafe fn transition(list: *mut c_void, real: usize, before: i32, after: i32) {
    unsafe {
        let (v, r) = crate::pc::<crate::List>(list);
        crate::legacy_transition(v, r, real as *mut c_void, before, after)
    }
}

#[inline]
fn fast_read_lookup(lp: &crate::ListPre, key: usize, bits: i32) -> bool {
    for slot in &lp.states_fast_read {
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == key
            && (slot.1.load(std::sync::atomic::Ordering::Relaxed) & bits) == bits
        {
            return true;
        }
    }
    false
}

#[inline]
fn fast_read_store(lp: &crate::ListPre, key: usize, bits: i32) {
    // Update existing entry in place so the same buffer never occupies two slots.
    for slot in &lp.states_fast_read {
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == key {
            slot.1.store(bits, std::sync::atomic::Ordering::Relaxed);
            return;
        }
    }
    // Otherwise fill the first empty slot.
    for slot in &lp.states_fast_read {
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            slot.0.store(key, std::sync::atomic::Ordering::Relaxed);
            slot.1.store(bits, std::sync::atomic::Ordering::Relaxed);
            return;
        }
    }
    // Otherwise evict round-robin.
    let idx = (lp.states_fast_read_next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 3) as usize;
    lp.states_fast_read[idx].0.store(key, std::sync::atomic::Ordering::Relaxed);
    lp.states_fast_read[idx].1.store(bits, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn fast_read_invalidate_one(lp: &crate::ListPre, key: usize) {
    for slot in &lp.states_fast_read {
        if slot.0.load(std::sync::atomic::Ordering::Relaxed) == key {
            slot.0.store(0, std::sync::atomic::Ordering::Relaxed);
            slot.1.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[inline]
fn fast_read_clear_all(lp: &crate::ListPre) {
    for slot in &lp.states_fast_read {
        slot.0.store(0, std::sync::atomic::Ordering::Relaxed);
        slot.1.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    lp.states_fast_read_next.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Before a read of `real` (a buffer or not, null allowed) as `bits` on game list `list`.
pub(crate) fn read(list: *mut c_void, real: *mut c_void, bits: i32) {
    if real.is_null() {
        return;
    }
    let lp = crate::pre_list(list);
    let key = real as usize;
    if fast_read_lookup(lp, key, bits) {
        FAST_READ_HITS.hit();
        return;
    }
    FAST_READ_MISSES.hit();
    let mut g = lp.bufs.lock().unwrap();
    let Some(b) = g.at(real) else {
        fast_read_store(lp, key, -1);
        return;
    };
    if b.now == 0 || !b.explicit && b.now & WRITES == 0 {
        // Promoted from COMMON, or adding to a promoted read.
        b.now |= bits;
        fast_read_store(lp, key, b.now);
        return;
    }
    if b.now & bits == bits && b.now & WRITES == 0 {
        fast_read_store(lp, key, b.now);
        return;
    }
    let after = if b.now & WRITES == 0 { b.now | bits } else { bits };
    READS_MOVED.hit();
    unsafe { transition(list, b.real, b.now, after) };
    (b.now, b.explicit, b.moved) = (after, true, true);
    fast_read_store(lp, key, after);
}

/// Before a write of `real` (a buffer or not, null allowed) in write state `state` on game list `list`.
pub(crate) fn write(list: *mut c_void, real: *mut c_void, state: i32) {
    if real.is_null() {
        return;
    }
    let lp = crate::pre_list(list);
    fast_read_invalidate_one(lp, real as usize);
    let mut g = lp.bufs.lock().unwrap();
    let Some(b) = g.at(real) else { return };
    if b.now == state {
        return;
    }
    if b.now == 0 {
        // One write promotes from COMMON.
        (b.now, b.explicit) = (state, false);
        return;
    }
    WRITES_MOVED.hit();
    unsafe { transition(list, b.real, b.now, state) };
    (b.now, b.explicit, b.moved) = (state, true, true);
}

/// Whether the model holds a state for `real` (a buffer not on an upload or read-back heap).
pub(crate) fn holds(list: *mut c_void, real: *mut c_void) -> bool {
    crate::pre_list(list).bufs.lock().unwrap().at(real).is_some()
}

/// The game's legacy transition of buffer `real` to `after` (slot 26): `Some(before)` to send it
/// from, `None` to leave it out (already there). A resource this model does not hold (a texture,
/// an upload or read-back buffer) is `Some(game's)`, sent as given.
pub(crate) fn game_transition(list: *mut c_void, real: *mut c_void, game_before: i32, after: i32) -> Option<i32> {
    let lp = crate::pre_list(list);
    fast_read_invalidate_one(lp, real as usize);
    let mut g = lp.bufs.lock().unwrap();
    let Some(b) = g.at(real) else { return Some(game_before) };
    if b.now == after {
        GAME_SAME.hit();
        return None;
    }
    GAME_KEPT.hit();
    let before = b.now;
    (b.now, b.explicit, b.moved) = (after, after != 0, true);
    Some(before)
}

/// Error 1047's fix (lane S, round 3; on the card in s-on: 1047 at 0): a buffer a list only read is
/// not returned at its close, and a list that needs one such in COMMON starts a new
/// ExecuteCommandLists (`joins`, from `sched::run`). On unless `VICTORY_READ_CARRY=0`, which
/// returns every buffer used at every close and splits no submission (orch before round 3).
pub(crate) fn read_carry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_READ_CARRY").as_deref() != Ok("0"))
}

/// At the close of `list`'s PC list (the game's, or a cut): every buffer it wrote or moved goes
/// back to COMMON (one barrier call); those it only read stay, and are recorded for `joins`.
pub(crate) fn close(list: *mut c_void) {
    let lp = crate::pre_list(list);
    fast_read_clear_all(lp);
    let mut g = lp.bufs.lock().unwrap();
    // Off (`VICTORY_READ_CARRY=0`): every buffer used goes back, as before.
    let on = read_carry();
    let only_read = |b: &Buf| on && !b.moved && b.now != 0 && b.now & WRITES == 0;
    let used: Vec<&Buf> = g.0.iter().filter(|b| b.tracked && (b.moved || b.now != 0)).collect();
    let back: Vec<[usize; 4]> = used.iter().filter(|b| !only_read(b) && b.now != 0).map(|b| [0, b.real, 0xffff_ffff | (b.now as u32 as usize) << 32, 0]).collect();
    let (read, needs): (Vec<&Buf>, Vec<&Buf>) = used.iter().partition(|b| only_read(b));
    LEFT_READ.add(read.len() as u64);
    let rec = (read.iter().map(|b| b.real).collect(), needs.iter().map(|b| b.real).collect());
    if on {
        CARRY.lock().unwrap().get_or_insert_with(Default::default).insert(crate::real_of(list) as usize, rec);
    }
    g.0.clear();
    if back.is_empty() {
        return;
    }
    CLOSE_BACK.add(back.len() as u64);
    unsafe {
        let (v, r) = crate::pc::<crate::List>(list);
        (v.ResourceBarrier)(r, back.len() as u32, back.as_ptr() as *const D3D12_RESOURCE_BARRIER)
    }
}

/// Per PC list (its real pointer), from its last close: the buffers it left in a read state, and
/// those it needs in COMMON at its start.
// ponytail: an entry per PC list ever closed (the pool's lists are few and reused).
#[allow(clippy::type_complexity)]
static CARRY: std::sync::Mutex<Option<std::collections::HashMap<usize, (Vec<usize>, Vec<usize>)>>> = std::sync::Mutex::new(None);

/// Whether PC list `pc` may join a batch whose earlier lists left the buffers in `left` in a read
/// state (false: it starts a new batch, and `left` is emptied); its own read buffers are added.
pub(crate) fn joins(pc: *mut c_void, left: &mut Vec<usize>) -> bool {
    let carry = CARRY.lock().unwrap();
    let Some((read, needs)) = carry.as_ref().and_then(|m| m.get(&(pc as usize))) else { return true };
    let ok = !needs.iter().any(|b| left.contains(b));
    if !ok {
        BATCH_CUTS.hit();
        left.clear();
    }
    for b in read {
        if !left.contains(b) {
            left.push(*b);
        }
    }
    ok
}

/// At the game's reset of `list`.
pub(crate) fn reset(list: *mut c_void) {
    let lp = crate::pre_list(list);
    fast_read_clear_all(lp);
    lp.bufs.lock().unwrap().0.clear();
}

/// Counters for the tests.
#[cfg(test)]
pub(crate) fn counts() -> [u64; 7] {
    [WRITES_MOVED.get(), READS_MOVED.get(), GAME_KEPT.get(), GAME_SAME.get(), CLOSE_BACK.get(), LEFT_READ.get(), BATCH_CUTS.get()]
}

#[cfg(test)]
mod fast_read_tests {
    use super::*;

    #[test]
    fn ws2_3_four_entry_fast_read_cache_hits_targeted_invalidate_and_round_robin() {
        let lp = crate::ListPre::default();
        let (a, b, c, d, e) = (0x1000usize, 0x2000usize, 0x3000usize, 0x4000usize, 0x5000usize);
        let r1 = D3D12_RESOURCE_STATE_INDEX_BUFFER.0;
        let r2 = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0;

        // Fill all 4 slots with distinct buffers and verify all 4 hit lock-free.
        fast_read_store(&lp, a, r1);
        fast_read_store(&lp, b, r1);
        fast_read_store(&lp, c, r2);
        fast_read_store(&lp, d, r1 | r2);
        assert!(fast_read_lookup(&lp, a, r1));
        assert!(fast_read_lookup(&lp, b, r1));
        assert!(fast_read_lookup(&lp, c, r2));
        assert!(fast_read_lookup(&lp, d, r1));
        assert!(fast_read_lookup(&lp, d, r2));
        assert!(!fast_read_lookup(&lp, a, r2), "missing state bit must miss");

        // Updating `a` in place adds `r2` without duplicating slots or evicting `b`/`c`/`d`.
        fast_read_store(&lp, a, r1 | r2);
        assert!(fast_read_lookup(&lp, a, r2));
        assert!(fast_read_lookup(&lp, b, r1));
        assert!(fast_read_lookup(&lp, c, r2));
        assert!(fast_read_lookup(&lp, d, r1));

        // Targeted invalidation on `b` preserves `a`, `c`, and `d`.
        fast_read_invalidate_one(&lp, b);
        assert!(!fast_read_lookup(&lp, b, r1));
        assert!(fast_read_lookup(&lp, a, r1 | r2));
        assert!(fast_read_lookup(&lp, c, r2));
        assert!(fast_read_lookup(&lp, d, r1 | r2));

        // New entry `e` claims the freed slot without evicting `a`, `c`, or `d`.
        fast_read_store(&lp, e, r1);
        assert!(fast_read_lookup(&lp, e, r1));
        assert!(fast_read_lookup(&lp, a, r1));
        assert!(fast_read_lookup(&lp, c, r2));
        assert!(fast_read_lookup(&lp, d, r1));

        // 5th distinct buffer evicts round-robin slot 0 (`a`), leaving the other 3 hot.
        fast_read_store(&lp, b, r1);
        assert!(fast_read_lookup(&lp, b, r1));
        assert!(!fast_read_lookup(&lp, a, r1));
        assert!(fast_read_lookup(&lp, e, r1));
        assert!(fast_read_lookup(&lp, c, r2));
        assert!(fast_read_lookup(&lp, d, r1));

        // Full clear on close/reset wipes all 4 slots.
        fast_read_clear_all(&lp);
        for k in [a, b, c, d, e] {
            assert!(!fast_read_lookup(&lp, k, r1));
        }
    }
}
