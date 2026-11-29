//! (lane I2) Diag `VICTORY_WATCH_PROGRAM=<key>[,<key>...]` (diag and test builds only): at each
//! engine draw or dispatch of a watched program (its cache key, as pipeline-uses.tsv names it), the
//! title address and byte count of every table entry its bind file says it reads, and its root
//! constants, are kept (the last use per program and set of addresses: an instance). The stall
//! report prints them with the first
//! words at each address, read by the processor.
//!
//! The processor's words at a title address need not be the card's: a buffer's home (card heaps,
//! or a custom heap of PC memory) is not always the title address's own pages (F19: zeros there
//! are no evidence). So for every entry with a buffer home the card itself copies the entry's
//! bytes (at most `CARD_BYTES`) into a read-back buffer in the list, right before the watched
//! call: "card bytes before this use". A region still holding `SENTINEL` is one the card had not
//! copied yet (it had not reached that call). Entries with no buffer home print the processor's
//! words.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// Words printed at each watched address (512: a 2 KiB constant buffer whole, the light probes' N at
/// byte 0x588).
const WORDS: usize = 512;
/// Bytes the card copies of each card-memory entry at a use.
const CARD_BYTES: u64 = 64 << 10;
/// Non-zero words listed past the first `WORDS` of a card copy (as index=value).
const PAST: usize = 1024;
/// What a read-back region holds until the card's copy lands.
const SENTINEL: u32 = 0x5EE0_5EE0;

/// One table entry a watched program read: where (its label), its title address, its bytes.
pub(crate) struct Seen {
    pub(crate) at: String,
    pub(crate) va: u64,
    pub(crate) bytes: u64,
}

struct Use {
    pipeline: u32,
    entries: Vec<Seen>,
    consts: Vec<Vec<u32>>,
    /// A direct dispatch's group counts (None: a draw or an indirect call).
    groups: Option<[u32; 3]>,
    /// The card's copies at this use: the read-back, and per entry its (offset, bytes) there and
    /// its home (resource, offset: as the census names an indirect call's record "at +off of its
    /// buffer").
    card: Option<(ID3D12Resource, Vec<Option<(u64, u64, usize, u64, u8)>>)>,
}
unsafe impl Send for Use {}

thread_local! {
    /// The direct dispatch this thread is making (list slot 63), taken by the next `keep`.
    static GROUPS: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
}

/// A direct dispatch of `x` x `y` x `z` groups is being made on this thread (diag: only when a
/// program is watched).
pub(crate) fn dispatching(x: u32, y: u32, z: u32) {
    if !keys().is_empty() {
        GROUPS.with(|g| g.set(Some([x, y, z])));
    }
}

static LAST: Mutex<Option<HashMap<String, Use>>> = Mutex::new(None);

/// The watched keys (none: the diag is off).
pub(crate) fn keys() -> &'static [String] {
    static K: OnceLock<Vec<String>> = OnceLock::new();
    K.get_or_init(|| {
        if !cfg!(debug_assertions) {
            return Vec::new();
        }
        std::env::var("VICTORY_WATCH_PROGRAM").map(|v| v.split(',').map(|k| k.trim().to_ascii_lowercase()).filter(|k| !k.is_empty()).collect()).unwrap_or_default()
    })
}

/// Whether program `key` is watched.
pub(crate) fn watched(key: &str) -> bool {
    !keys().is_empty() && keys().iter().any(|k| k == key)
}

/// Read-backs by watched program: one each, made larger when a use needs more. One replaced is
/// kept for the run (a copy into it may still be on the card).
struct Backs {
    by_key: HashMap<String, (ID3D12Resource, u64)>,
    old: Vec<ID3D12Resource>,
}
unsafe impl Send for Backs {}
static BACKS: Mutex<Option<Backs>> = Mutex::new(None);
static CARD_COPIES: host::Counter = host::Counter::new("gfx: watched entries in card memory the card copied for the watch (VICTORY_WATCH_PROGRAM)");

/// The read-back for `key` of at least `bytes`.
fn back(key: &str, dev: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let mut g = BACKS.lock().unwrap_or_else(|e| e.into_inner());
    let b = g.get_or_insert_with(|| Backs { by_key: HashMap::new(), old: Vec::new() });
    if let Some((r, cap)) = b.by_key.get(key) {
        if *cap >= bytes {
            return Some(r.clone());
        }
    }
    let r = crate::passes::readback(dev, bytes)?;
    if let Some((was, _)) = b.by_key.insert(key.to_string(), (r.clone(), bytes)) {
        b.old.push(was);
    }
    Some(r)
}

/// The card copies `plan`'s (source, source offset, bytes) into `back` one after another on the
/// PC list `(v, r)`, each region first filled with `SENTINEL`: (offset, bytes) per item.
pub(crate) fn copy_on_card(v: &<crate::List as Interface>::Vtable, r: *mut c_void, back: &ID3D12Resource, plan: &[(*mut c_void, u64, u64)]) -> Vec<(u64, u64)> {
    let mut at = Vec::with_capacity(plan.len());
    let mut off = 0u64;
    for &(_, _, n) in plan {
        at.push((off, n));
        off += n.div_ceil(256) * 256;
    }
    let mut p = std::ptr::null_mut();
    if unsafe { back.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)) }.is_ok() {
        for &(o, n) in &at {
            let w = unsafe { std::slice::from_raw_parts_mut((p as *mut u8).add(o as usize) as *mut u32, n as usize / 4) };
            w.fill(SENTINEL);
        }
        unsafe { back.Unmap(0, None) };
    }
    for (&(src, so, n), &(o, _)) in plan.iter().zip(&at) {
        unsafe { (v.CopyBufferRegion)(r, back.as_raw(), o, src, so, n) };
        CARD_COPIES.hit();
    }
    at
}

/// The card's copy at `(off, bytes)` of `back`, read now.
fn card_words(back: &ID3D12Resource, off: u64, bytes: u64) -> Option<Vec<u32>> {
    let mut p = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: off as usize, End: (off + bytes) as usize };
    unsafe { back.Map(0, Some(&range), Some(&mut p)) }.ok()?;
    let w = unsafe { std::slice::from_raw_parts((p as *const u8).add(off as usize) as *const u32, bytes as usize / 4) }.to_vec();
    unsafe { back.Unmap(0, Some(&D3D12_RANGE::default())) };
    Some(w)
}

/// A card copy as the report prints it: the first `WORDS` words, then the non-zero words past
/// them (index=value, at most `PAST`); "not copied" while it holds only the sentinel.
fn shown(w: &[u32]) -> String {
    if !w.is_empty() && w.iter().all(|&x| x == SENTINEL) {
        return "(not copied yet: the card had not reached this use)".into();
    }
    let head = &w[..w.len().min(WORDS)];
    let past: Vec<String> = w.iter().enumerate().skip(WORDS).filter(|(_, &x)| x != 0).take(PAST).map(|(i, x)| format!("{i}={x:x}")).collect();
    let more = w.iter().skip(WORDS).filter(|&&x| x != 0).count().saturating_sub(PAST);
    format!("{head:x?}; non-zero words past {WORDS} ({} of {} words): [{}]{}", w.len().saturating_sub(WORDS).min(w.len()), w.len(), past.join(", "), if more > 0 { format!(" and {more} more") } else { String::new() })
}

/// A use of watched program `key` by pipeline `pipeline` on game list `list` (0: none): its entries
/// and constants, kept; the card copies the entries in card memory right here in the list.
pub(crate) fn keep(key: &str, pipeline: u32, entries: Vec<Seen>, consts: Vec<Vec<u32>>, list: usize) {
    let groups = GROUPS.with(|g| g.take());
    // One kept use per instance: a program the game runs on several sets of buffers in a frame
    // (the shader-binning passes: five a frame) keeps the last use of each set.
    let inst = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        entries.iter().for_each(|e| e.va.hash(&mut h));
        format!("{key} (instance {:08x})", h.finish() as u32)
    };
    let card = (list != 0).then(|| card_copies(&inst, &entries, list as *mut c_void)).flatten();
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Default::default).insert(inst, Use { pipeline, entries, consts, groups, card });
}

fn card_copies(key: &str, entries: &[Seen], list: *mut c_void) -> Option<(ID3D12Resource, Vec<Option<(u64, u64, usize, u64, u8)>>)> {
    let mut plan = Vec::new();
    let mut which = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        let n = e.bytes.min(CARD_BYTES) & !3;
        if e.va == 0 || n == 0 {
            continue;
        }
        let Some(h) = mem::registered_covering(e.va, n) else { continue };
        if !h.is_buffer() || h.contiguous < n {
            continue;
        }
        // Every buffer home, card memory or PC memory: a home in PC memory need not be the title
        // address's own pages (run21b: the records' home is a custom heap with CPU pages, and the
        // processor's words at the title address were zeros in F19). A read-back heap cannot be
        // a copy source.
        let mut hp = D3D12_HEAP_PROPERTIES::default();
        if unsafe { h.resource.GetHeapProperties(Some(&mut hp), None) }.is_ok() && hp.Type == D3D12_HEAP_TYPE_READBACK {
            continue;
        }
        // Read as a copy source, from the state the list holds for it (states.rs).
        crate::states::read(list, h.resource.as_raw(), D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        plan.push((h.resource.as_raw(), h.offset, n));
        which.push((i, h.resource.as_raw() as usize, h.offset, h.pc));
    }
    if plan.is_empty() {
        return None;
    }
    let total: u64 = plan.iter().map(|p| p.2.div_ceil(256) * 256).sum();
    let dev = crate::passes::device_of(crate::real_of(list))?;
    let back = back(key, &dev, total)?;
    let (v, r) = unsafe { crate::pc::<crate::List>(list) };
    let at = copy_on_card(v, r, &back, &plan);
    let mut per = vec![None; entries.len()];
    for (&(i, res, home, pc), (o, n)) in which.iter().zip(at) {
        per[i] = Some((o, n, res, home, pc));
    }
    Some((back, per))
}

/// The words at `va` (at most `WORDS`, within `bytes`), if the processor can read them.
fn words(va: u64, bytes: u64) -> Option<Vec<u32>> {
    let n = (bytes as usize / 4).clamp(1, WORDS);
    (va != 0 && crate::readable(va as usize, n * 4)).then(|| (0..n).map(|i| unsafe { std::ptr::read_unaligned((va as usize + 4 * i) as *const u32) }).collect())
}

/// The stall report's lines: every watched program's last use (try-lock: the report never waits).
pub(crate) fn report(prefix: &str) -> usize {
    let Ok(g) = LAST.try_lock() else { return 0 };
    let Some(m) = g.as_ref() else { return 0 };
    for (key, u) in m {
        host::log!("{prefix}:   watched program {key} (pipeline {}): groups {:?}, root constants {:?}", u.pipeline, u.groups, u.consts);
        for (i, e) in u.entries.iter().enumerate() {
            let card = u.card.as_ref().and_then(|(b, per)| per[i].map(|(o, n, res, home, pc)| (b, o, n, res, home, pc)));
            let w = match card {
                Some((b, o, n, res, home, pc)) => card_words(b, o, n).map_or("(the card's copy could not be read)".to_string(), |w| format!("home {} +{home:#x} of {:p}; CARD BYTES before this use: {}", if pc == 0 { "in card memory" } else { "in PC memory" }, res as *const u8, shown(&w))),
                None => words(e.va, e.bytes).map_or("(not readable by the processor)".to_string(), |w| format!("{w:x?}")),
            };
            host::log!("{prefix}:   watched program {key}: {} at {:#x} ({} bytes): {w}", e.at, e.va, e.bytes);
        }
    }
    m.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kept use reports the words at its entries' addresses (here a buffer of this process).
    #[test]
    fn a_watched_use_reports_its_entries_words() {
        let data: Vec<u32> = (0..1024).map(|i| 0x1000 + i).collect();
        keep("feedbeef", 585, vec![Seen { at: "table 1 entry 1".into(), va: data.as_ptr() as u64, bytes: 16 }, Seen { at: "table 0 entry 36".into(), va: 0, bytes: 64 }], vec![vec![1, 2, 3]], 0);
        assert_eq!(words(data.as_ptr() as u64, 16), Some(vec![0x1000, 0x1001, 0x1002, 0x1003]));
        assert_eq!(words(data.as_ptr() as u64, 1 << 20).map(|w| w.len()), Some(WORDS), "at most 512 words");
        assert_eq!(words(data.as_ptr() as u64, 1024 * 4).map(|w| w.len()), Some(WORDS));
        assert_eq!(words(0, 64), None);
        // (The report takes the lock only if it is free, so a stall never waits; another test
        // keeping a use holds it a moment: tried until it is free.)
        assert!((0..10_000).any(|_| report("test") >= 1 || {
            std::thread::yield_now();
            false
        }));
    }

    /// The card's copy of a card-memory buffer, in the list before a later write to it: the bytes
    /// as the card had them there, not the processor's; a region the card never copied reads
    /// as not copied; words past the first 512 are listed when not zero.
    #[test]
    fn the_card_copies_a_card_buffers_bytes_at_the_use_on_warp() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let errors = || crate::d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
        let was = errors();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
        let list: crate::List = unsafe { dev.CreateCommandList(0, ty, &alloc, None) }.unwrap();
        // A card buffer of 1,024 words: i + 0x100 copied in from an upload buffer, and word 700 = 0x77.
        let words_n = 1024usize;
        let card = crate::passes::tests::uav_buffer(&dev, words_n as u64 * 4);
        let up: ID3D12Resource = unsafe {
            let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: words_n as u64 * 4, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut r).unwrap();
            let r = r.unwrap();
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).unwrap();
            let w = std::slice::from_raw_parts_mut(p as *mut u32, words_n);
            for (i, x) in w.iter_mut().enumerate() {
                *x = if i < 600 { i as u32 + 0x100 } else if i == 700 { 0x77 } else { 0 };
            }
            r.Unmap(0, None);
            r
        };
        let back = crate::passes::readback(&dev, 8192).unwrap();
        let unused = crate::passes::readback(&dev, 256).unwrap();
        unsafe {
            list.CopyBufferRegion(&card, 0, &up, 0, words_n as u64 * 4);
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(&card), Subresource: u32::MAX, StateBefore: D3D12_RESOURCE_STATE_COPY_DEST, StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE }) },
                ..Default::default()
            };
            list.ResourceBarrier(&[to_src]);
            let (v, r) = (Interface::vtable(&list), list.as_raw());
            let at = copy_on_card(v, r, &back, &[(card.as_raw(), 0, words_n as u64 * 4), (card.as_raw(), 4 * 10, 16)]);
            assert_eq!(at, [(0, 4096), (4096, 16)], "each region at a 256-byte place");
            // The sentinel in a read-back no copy reaches.
            copy_on_card(v, r, &unused, &[]);
            let mut p = std::ptr::null_mut();
            unused.Map(0, None, Some(&mut p)).unwrap();
            std::slice::from_raw_parts_mut(p as *mut u32, 4).fill(SENTINEL);
            unused.Unmap(0, None);
            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        }
        crate::passes::tests::wait(&q, &f, 1);
        let w = card_words(&back, 0, words_n as u64 * 4).unwrap();
        assert_eq!((w[0], w[599], w[600], w[700]), (0x100, 599 + 0x100, 0, 0x77), "the card's bytes");
        assert_eq!(card_words(&back, 4096, 16).unwrap(), [10 + 0x100, 11 + 0x100, 12 + 0x100, 13 + 0x100], "an entry at an offset");
        let s = shown(&w);
        assert!(s.contains("700=77") && s.contains("(512 of 1024 words)") && !s.contains("601="), "{s}");
        assert!(shown(&card_words(&unused, 0, 16).unwrap()).starts_with("(not copied yet"), "a region the card did not copy");
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "no Direct3D error: {:?}", crate::d3d_ledger::rows_with(""));
        }
    }
}
