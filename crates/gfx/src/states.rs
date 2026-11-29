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
//! Fed by the uses the layer checks: copies (source and destination), query resolves,
//! ExecuteIndirect's argument and count buffers, and the game's legacy transitions (slot 26).
//! Root views and vertex and index buffers are not checked by the layer (nor by GPU-based
//! validation on WARP: lane S's test 2), so they are not fed.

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

const WRITES: i32 = D3D12_RESOURCE_STATE_COPY_DEST.0 | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 | D3D12_RESOURCE_STATE_RESOLVE_DEST.0 | D3D12_RESOURCE_STATE_STREAM_OUT.0 | D3D12_RESOURCE_STATE_RENDER_TARGET.0 | D3D12_RESOURCE_STATE_DEPTH_WRITE.0;

/// A buffer one list has used: the state the layer holds for it at this point of the list.
struct Buf {
    real: usize,
    now: i32,
    /// `now` was set by a barrier (it does not grow by promotion).
    explicit: bool,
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
                self.0.push(Buf { real: real as usize, now: 0, explicit: false, tracked: tracked(real) });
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

/// Before a read of `real` (a buffer or not, null allowed) as `bits` on game list `list`.
pub(crate) fn read(list: *mut c_void, real: *mut c_void, bits: i32) {
    if real.is_null() {
        return;
    }
    let mut g = crate::pre(list).bufs.lock().unwrap();
    let Some(b) = g.at(real) else { return };
    if b.now == 0 || !b.explicit && b.now & WRITES == 0 {
        // Promoted from COMMON, or adding to a promoted read.
        b.now |= bits;
        return;
    }
    if b.now & bits == bits && b.now & WRITES == 0 {
        return;
    }
    let after = if b.now & WRITES == 0 { b.now | bits } else { bits };
    READS_MOVED.hit();
    unsafe { transition(list, b.real, b.now, after) };
    (b.now, b.explicit) = (after, true);
}

/// Before a write of `real` (a buffer or not, null allowed) in write state `state` on game list `list`.
pub(crate) fn write(list: *mut c_void, real: *mut c_void, state: i32) {
    if real.is_null() {
        return;
    }
    let mut g = crate::pre(list).bufs.lock().unwrap();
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
    (b.now, b.explicit) = (state, true);
}

/// Whether the model holds a state for `real` (a buffer not on an upload or read-back heap).
pub(crate) fn holds(list: *mut c_void, real: *mut c_void) -> bool {
    crate::pre(list).bufs.lock().unwrap().at(real).is_some()
}

/// The game's legacy transition of buffer `real` to `after` (slot 26): `Some(before)` to send it
/// from, `None` to leave it out (already there). A resource this model does not hold (a texture,
/// an upload or read-back buffer) is `Some(game's)`, sent as given.
pub(crate) fn game_transition(list: *mut c_void, real: *mut c_void, game_before: i32, after: i32) -> Option<i32> {
    let mut g = crate::pre(list).bufs.lock().unwrap();
    let Some(b) = g.at(real) else { return Some(game_before) };
    if b.now == after {
        GAME_SAME.hit();
        return None;
    }
    GAME_KEPT.hit();
    let before = b.now;
    (b.now, b.explicit) = (after, after != 0);
    Some(before)
}

/// At the game's close of `list`: every buffer it moved back to COMMON, so the next list in the
/// same submission starts it there (one barrier call for all of them).
// ponytail: a barrier per buffer the list used at every close; a submit-time pass over a
// submission's lists could leave out those no later list writes.
pub(crate) fn close(list: *mut c_void) {
    let mut g = crate::pre(list).bufs.lock().unwrap();
    let back: Vec<[usize; 4]> = g.0.iter().filter(|b| b.tracked && b.now != 0).map(|b| [0, b.real, 0xffff_ffff | (b.now as u32 as usize) << 32, 0]).collect();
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

/// At the game's reset of `list`.
pub(crate) fn reset(list: *mut c_void) {
    crate::pre(list).bufs.lock().unwrap().0.clear();
}

/// Counters for the tests.
#[cfg(test)]
pub(crate) fn counts() -> [u64; 5] {
    [WRITES_MOVED.get(), READS_MOVED.get(), GAME_KEPT.get(), GAME_SAME.get(), CLOSE_BACK.get()]
}
