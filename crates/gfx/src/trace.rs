//! The per-list call trace (diag and test builds; nothing in release): the last [`KEEP`] binding
//! and draw calls of each game list, cleared at its reset, written to the log oldest first by
//! [`dump`]: at the first failure of each contract kind for a pipeline (engine/contract.rs, at
//! most 60 a run) and for every list a stall report names (lib.rs `queues_report`).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Mutex;

/// Calls kept per list.
pub(crate) const KEEP: usize = 256;

/// A traced call. `compute` says which side of the list (Direct3D 12 keeps the two apart).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum What {
    /// a: the title's root signature object, b: gfx's key of it (its blob's hash; 0 none).
    RootSignature { compute: bool },
    /// a: title root parameter, b: the game handle.
    Table { compute: bool },
    /// a: parameter | offset << 8 | count << 16, b: words 0 and 1, c: words 2 and 3.
    Constants { compute: bool },
    /// a: parameter, b: the title's address; kind 0 CBV, 1 SRV, 2 UAV.
    RootView { compute: bool, kind: u8 },
    /// a: gfx's pipeline number, b: the game object.
    Pipeline,
    /// a: vertices or indices, b: instances.
    Draw { indexed: bool },
    /// a, b, c: the groups (threads for a DispatchX in threads, b's high half its flags).
    Dispatch,
    Mesh,
    /// a: the argument shape (indirect.rs's Shape, by its order), b: at most this many commands.
    Indirect,
    /// a: the game's texture, b: the layouts sent (before | after << 32), c: its subresources
    /// word (a contract line on a texture's layout then shows whether the list moved it first).
    TextureBarrier,
    /// a: the sync words, b: the access words of a global barrier gfx sent for the game's buffer
    /// barriers on homes in PC memory.
    Global,
    Reset,
}

type Call = (What, u64, u64, u64);

/// One list's ring: the calls since its reset, and the calls of the recording before that reset.
/// The game resets and records a list again while its last run is still on the card (19,674
/// times in run base8-buffix2), so at a hang the ring since the reset is the next frame's and
/// the run the card is stuck in is the one before (run base8-buffix2: the rings of the six lists
/// of the hung submission held barriers only, none of its draws).
#[derive(Default)]
pub(crate) struct Ring(Mutex<(VecDeque<Call>, VecDeque<Call>)>);

fn on() -> bool {
    cfg!(debug_assertions)
}

fn ring<'a>(list: *mut c_void) -> &'a Ring {
    &crate::pre_list(list).trace
}

/// A call on game list `list`. A reset clears the ring first.
pub(crate) fn note(list: *mut c_void, what: What, a: u64, b: u64, c: u64) {
    if !on() || list.is_null() {
        return;
    }
    push(ring(list), what, a, b, c);
}

/// A global barrier (sync, access words) on `list`, noted; true when the list's last global had
/// the same words and no draw, dispatch, mesh or indirect call came between (diag: what joining
/// them would save; copies are not traced, so an upper bound). False when the trace is off.
pub(crate) fn global(list: *mut c_void, sync: u64, access: u64) -> bool {
    if !on() || list.is_null() {
        return false;
    }
    let r = ring(list);
    let same = {
        let q = r.0.lock().unwrap();
        let mut same = false;
        for e in q.0.iter().rev() {
            match e.0 {
                What::Global if (e.1, e.2) == (sync, access) => {
                    same = true;
                    break;
                }
                What::Draw { .. } | What::Dispatch | What::Mesh | What::Indirect | What::Reset => break,
                _ => {}
            }
        }
        same
    };
    push(r, What::Global, sync, access, 0);
    same
}

fn push(r: &Ring, what: What, a: u64, b: u64, c: u64) {
    let mut g = r.0.lock().unwrap();
    if what == What::Reset {
        g.1 = std::mem::take(&mut g.0);
    }
    let q = &mut g.0;
    if q.len() == KEEP {
        q.pop_front();
    }
    q.push_back((what, a, b, c));
}

/// Root constants' first four words packed into two (b, c of [`What::Constants`]).
pub(crate) fn words(src: *const u32, n: u32) -> (u64, u64) {
    let w = |i: u32| if i < n && !src.is_null() { (unsafe { *src.add(i as usize) }) as u64 } else { 0 };
    (w(0) | w(1) << 32, w(2) | w(3) << 32)
}

fn line(e: &Call) -> String {
    let side = |c: bool| if c { "compute" } else { "graphics" };
    let &(what, a, b, c) = e;
    match what {
        What::RootSignature { compute } => format!("{} root signature {a:#x} (key {b:#x})", side(compute)),
        What::Table { compute } => format!("{} table: parameter {a}, game handle {b:#x}", side(compute)),
        What::Constants { compute } => format!("{} constants: parameter {}, offset {}, count {}, first words {:x?}", side(compute), a & 0xff, a >> 8 & 0xff, a >> 16, [b as u32, (b >> 32) as u32, c as u32, (c >> 32) as u32]),
        What::RootView { compute, kind } => format!("{} root {}: parameter {a}, address {b:#x}", side(compute), ["CBV", "SRV", "UAV"][kind.min(2) as usize]),
        What::Pipeline => format!("pipeline {a} ({b:#x})"),
        What::Draw { indexed } => format!("{} {a} x {b}", if indexed { "indexed draw" } else { "draw" }),
        What::Dispatch => format!("dispatch {a}x{}x{c}{}", b & 0xffff_ffff, if b >> 32 != 0 { format!(" flags {:#x}", b >> 32) } else { String::new() }),
        What::Mesh => format!("mesh dispatch {a}x{b}x{c}"),
        What::Indirect => format!("ExecuteIndirect {}, at most {b}", ["Draw", "DrawIndexed", "Dispatch", "Mesh", "Console69"].get(a as usize).unwrap_or(&"?")),
        What::Global => format!("global barrier: sync {:#x} -> {:#x}, access {:#x} -> {:#x}", a as u32, a >> 32, b as u32, b >> 32),
        What::TextureBarrier => format!("texture barrier on {a:#x}: layout {} -> {}, subresources {c:#x}", b as u32 as i32, (b >> 32) as u32 as i32),
        What::Reset => "reset".into(),
    }
}

/// The ring's lines, oldest first: the recording before the reset, then the calls since it
/// (try_lock: a stall report may run while a thread holds it).
fn lines(r: &Ring) -> Option<(Vec<String>, Vec<String>)> {
    r.0.try_lock().ok().map(|q| (q.1.iter().map(line).collect(), q.0.iter().map(line).collect()))
}

/// Write list `list`'s ring to the log, oldest first, one line per call: the recording before
/// its last reset (the run a hung card may still be in), then the calls since.
pub(crate) fn dump(list: *mut c_void, why: &str) {
    if !on() || list.is_null() {
        return;
    }
    match lines(ring(list)) {
        Some((before, ls)) => {
            if !before.is_empty() {
                host::log!("gfx: trace: list {list:p} ({why}): the last {} calls of its recording before its last reset, oldest first", before.len());
                for (i, l) in before.iter().enumerate() {
                    host::log!("gfx: trace:   before {i}: {l}");
                }
            }
            host::log!("gfx: trace: list {list:p} ({why}): its last {} calls since its reset, oldest first", ls.len());
            for (i, l) in ls.iter().enumerate() {
                host::log!("gfx: trace:   {i}: {l}");
            }
        }
        None => host::log!("gfx: trace: list {list:p} ({why}): its ring is held"),
    }
}

/// Recordings kept per game list at its Closes (the last ones that held more than the reset).
const CLOSED_KEEP: usize = 4;

type Recording = Vec<(What, u64, u64, u64)>;

/// Each list's last recordings as they were at Close, by game list, newest last: the recordings
/// the card runs, kept after the game resets the list and records it again (a removal's report
/// comes frames after the faulting submission, when the ring holds a newer, often empty, one).
static CLOSED: Mutex<Option<std::collections::HashMap<usize, VecDeque<Recording>>>> = Mutex::new(None);

/// At a list's Close: keep its recording when it holds more than the reset (diag builds).
pub(crate) fn closed(list: *mut c_void) {
    if !on() || list.is_null() {
        return;
    }
    let Ok(q) = ring(list).0.try_lock() else { return };
    let kept: Recording = q.0.iter().copied().collect();
    drop(q);
    keep(list as usize, kept);
}

fn keep(list: usize, kept: Recording) {
    if kept.iter().all(|e| e.0 == What::Reset) {
        return;
    }
    let mut g = CLOSED.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Default::default).entry(list).or_default();
    if q.len() == CLOSED_KEEP {
        q.pop_front();
    }
    q.push_back(kept);
}

/// Write list `list`'s recording at its last Close to the log, oldest first.
pub(crate) fn dump_closed(list: *mut c_void, why: &str) {
    if !on() || list.is_null() {
        return;
    }
    let Ok(g) = CLOSED.try_lock() else { return host::log!("gfx: trace: list {list:p} ({why}): the closed recordings are held") };
    match g.as_ref().and_then(|m| m.get(&(list as usize))) {
        Some(rs) => {
            for (k, es) in rs.iter().enumerate() {
                host::log!("gfx: trace: list {list:p} ({why}): recording {} of its last {} at Close, {} calls, oldest first", k + 1, rs.len(), es.len());
                for (i, e) in es.iter().enumerate() {
                    host::log!("gfx: trace:   {i}: {}", line(e));
                }
            }
        }
        None => host::log!("gfx: trace: list {list:p} ({why}): no closed recording kept"),
    }
}

#[cfg(test)]
#[test]
fn closed_recordings_outlive_resets_and_empty_ones_are_not_kept() {
    for i in 0..6u64 {
        keep(7, vec![(What::Reset, 0, 0, 0), (What::Table { compute: true }, 1, i, 0)]);
        keep(7, vec![(What::Reset, 0, 0, 0)]); // an empty recording replaces none
    }
    let g = CLOSED.lock().unwrap();
    let rs = g.as_ref().unwrap().get(&7).unwrap();
    assert_eq!(rs.len(), CLOSED_KEEP, "the last ones only");
    assert_eq!(line(&rs[0][1]), "compute table: parameter 1, game handle 0x2", "oldest kept first");
    assert_eq!(line(&rs[CLOSED_KEEP - 1][1]), "compute table: parameter 1, game handle 0x5");
}

#[cfg(test)]
#[test]
fn a_ring_keeps_the_last_calls_and_a_reset_keeps_the_recording_before_it() {
    let r = Ring::default();
    for i in 0..KEEP as u64 + 10 {
        push(&r, What::Table { compute: true }, 1, i, 0);
    }
    let (before, ls) = lines(&r).unwrap();
    assert!(before.is_empty());
    assert_eq!(ls.len(), KEEP);
    assert_eq!(ls[0], "compute table: parameter 1, game handle 0xa", "oldest first, the first ten gone");
    push(&r, What::Reset, 0, 0, 0);
    let (b, c) = words([1u32, 2, 3, 4, 5].as_ptr(), 3);
    push(&r, What::Constants { compute: false }, 2 | 4 << 8 | 3 << 16, b, c);
    let (before, ls) = lines(&r).unwrap();
    assert_eq!(ls, ["reset", "graphics constants: parameter 2, offset 4, count 3, first words [1, 2, 3, 0]"]);
    assert_eq!((before.len(), before[0].as_str()), (KEEP, "compute table: parameter 1, game handle 0xa"), "the run before the reset is kept");
    push(&r, What::Reset, 0, 0, 0);
    assert_eq!(lines(&r).unwrap().0.len(), 2, "one recording back, no further");
}
