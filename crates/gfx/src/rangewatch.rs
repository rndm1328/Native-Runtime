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
//! The stall report (once a present) walks the slots in recording order and prints every change:
//! the list (its name, as the stall lines print it), its type, the call index, the call's kind,
//! pipeline and programs (as the pass records name them, `VICTORY_PASS_TIMES`), the present, and
//! the words that changed (old -> new). Then where the card stopped copying (the first slot still
//! holding the sentinel) and the last words it copied. Our own timestamp writes into game memory
//! at a list's close have a slot of their own; our other deliveries (copy outs, stream
//! write-backs) are not in a game list, so they show as a change between lists.
//!
//! The home is the game's own memory under the address, opened for the card if it is not yet
//! (`mem::home_covering`, for a read), so a range in the write-only pool kept in PC memory
//! (`VICTORY_MEM_POOL_IN_PC=1`) is copied too. One line at the first resolution says where.
//!
//! What it changes: the barriers order every call of every list it watches, and the copies read
//! the home as a copy source (states.rs), so a list that only reads the home may end a batch
//! early (`BATCH_CUTS`). A family that does not come with the bisect on is a result too: a
//! missing sync between the writer and the reader.
//!
//! ponytail: the read-back ring (`RING` bytes) is reused oldest first; a stall later than the
//! ring's reach reports only what is left of it. Size it from a run if that ever happens.

use std::collections::VecDeque;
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

static SNAPS: host::Counter = host::Counter::new("gfx: watched ranges copied by the card (VICTORY_WATCH_RANGE)");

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

/// One copy: which range, where, before which call of which list.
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
    lists: std::collections::HashMap<usize, (u64, u32)>,
    serial: u64,
}
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn on() -> bool {
    !ranges().is_empty()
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
            s.lists.remove(&(list as usize));
        }
    }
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
                match &h {
                    Some(h) => host::log!("gfx: watch range {va:#x} ({n} bytes): home {} +{:#x} of {:p}, copied by the card before every call", if h.pc == 0 { "in card memory" } else { "in PC memory" }, h.offset, h.resource.as_raw()),
                    None => host::log!("gfx: watch range {va:#x} ({n} bytes): NO HOME yet, nothing copied (asked again at every call)"),
                }
                s.told[i] = true;
            }
            s.homes[i] = h.map(|h| (h.resource, h.offset));
        }
    }
    let plan: Vec<(usize, ID3D12Resource, u64, u64)> = rs.iter().enumerate().filter_map(|(i, &(_, n))| s.homes[i].as_ref().map(|(r, o)| (i, r.clone(), *o, n))).collect();
    if plan.is_empty() {
        return;
    }
    let Ok(l7) = unsafe { crate::typed::<crate::List>(list) }.cast::<ID3D12GraphicsCommandList7>() else { return };
    let p = crate::pre(list).pipeline.load(Relaxed);
    let pipeline = if p.is_null() { 0 } else { crate::pre(p).number.load(Relaxed) };
    let name = crate::object_name(crate::real_of(list));
    let ty = ty_of(list).0;
    // A buffer is written only as an unordered-access view or a copy destination (query resolves
    // too); a global barrier may not name render-target or depth accesses (error 1331: a layout
    // transition), on either list type.
    let writes = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    unsafe { barrier(&l7, &global(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY, writes, D3D12_BARRIER_ACCESS_COPY_SOURCE)) };
    let (v, r) = unsafe { crate::pc::<crate::List>(list) };
    for (i, res, off, n) in plan {
        let slot = n.div_ceil(256) * 256;
        if s.cursor.1 + slot > CHUNK {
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
            let Some(back) = crate::passes::readback(&dev, CHUNK) else { return };
            let mut at = std::ptr::null_mut();
            if unsafe { back.Map(0, None, Some(&mut at)) }.is_err() {
                return;
            }
            s.chunks.push(Chunk { back, at: at as usize });
        }
        s.cursor.1 = o + slot;
        let ch = &s.chunks[c];
        unsafe { std::slice::from_raw_parts_mut((ch.at + o as usize) as *mut u32, n as usize / 4) }.fill(SENTINEL);
        crate::states::read(list, res.as_raw(), D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        unsafe { (v.CopyBufferRegion)(r, ch.back.as_raw(), o, res.as_raw(), off, n) };
        SNAPS.hit();
        s.snaps.push_back(Snap { range: i, chunk: c, off: o, list: list as usize, serial, name: name.clone(), ty, call, what, pipeline, present: host::meter::presents() });
    }
    unsafe { barrier(&l7, &global(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, writes | D3D12_BARRIER_ACCESS_COPY_SOURCE)) };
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

/// The report's lines for every range (try-lock: the stall report never waits).
pub(crate) fn lines() -> Vec<String> {
    let mut out = Vec::new();
    let Ok(g) = STATE.try_lock() else { return out };
    let Some(s) = g.as_ref() else { return out };
    for (i, &(va, n)) in ranges().iter().enumerate() {
        let mut changes = Vec::new();
        let mut last: Option<(Vec<u32>, &Snap)> = None;
        let mut by_list: std::collections::HashMap<(usize, u64), (Vec<u32>, &Snap)> = Default::default();
        let mut not_reached: Vec<&Snap> = Vec::new();
        let mut copied = 0u64;
        for sn in s.snaps.iter().filter(|x| x.range == i) {
            let key = (sn.list, sn.serial);
            let Some(w) = words(s, sn, n) else {
                if !not_reached.iter().any(|x| (x.list, x.serial) == key) {
                    not_reached.push(sn);
                }
                continue;
            };
            copied += 1;
            match by_list.get(&key) {
                Some((pw, p)) if *pw != w => changes.push(if p.what == "start" {
                    format!("changed after list {} (type {}, recording {}) began, before its first call, at present {} (another queue's list, the processor, or ours): {}", p.name, p.ty, p.serial, p.present, diff(pw, &w))
                } else {
                    // A game list cut at a memory wait (sched.rs) is several PC lists: between
                    // them the lists it waited for on other queues run.
                    let cut = if p.name != sn.name { format!(" (across the cut to {}: the lists it waited for on other queues may have written it)", sn.name) } else { String::new() };
                    format!("changed by call {} ({}, pipeline {} [{}]) of list {} (type {}, recording {}) at present {}{cut}: {}", p.call, p.what, p.pipeline, crate::passes::programs_of(p.pipeline), p.name, p.ty, p.serial, p.present, diff(pw, &w))
                }),
                None => {
                    if let Some((pw, p)) = &last {
                        if *pw != w {
                            changes.push(format!(
                                "changed BETWEEN LISTS, before list {} (type {}, recording {}) began, after list {} (recording {}) call {} at present {} (another queue's list, the processor, or ours): {}",
                                sn.name, sn.ty, sn.serial, p.name, p.serial, p.call, sn.present, diff(pw, &w)
                            ));
                        }
                    }
                }
                _ => {}
            }
            by_list.insert(key, (w.clone(), sn));
            last = Some((w, sn));
        }
        out.push(format!("gfx: watch range {va:#x} ({n} bytes): {copied} copies by the card in the ring, {} changes{}", changes.len(), if changes.len() > LINES { format!(" (the last {LINES} shown)") } else { String::new() }));
        let skip = changes.len().saturating_sub(LINES);
        out.extend(changes.into_iter().skip(skip).map(|c| format!("gfx: watch range {va:#x}: {c}")));
        for sn in not_reached {
            out.push(format!("gfx: watch range {va:#x}: NOT COPIED YET by the card: list {} (type {}, recording {}) from call {} ({}, pipeline {}) at present {}", sn.name, sn.ty, sn.serial, sn.call, sn.what, sn.pipeline, sn.present));
        }
        if let Some((w, p)) = last {
            out.push(format!("gfx: watch range {va:#x}: last words the card copied (before call {} of list {}): {:x?}", p.call, p.name, &w[..w.len().min(256)]));
        }
    }
    out
}

/// At the stall report.
pub(crate) fn report(prefix: &str) {
    for l in lines() {
        host::log!("{prefix}:   {l}");
    }
}

#[cfg(test)]
mod tests {
    //! On WARP with the debug layer, through gfx's wrapped list and its close: a record block in
    //! game memory opened for the card (as the write-only pool kept in PC memory is), written by
    //! two dispatches and one copy, each change named by its call, and no Direct3D error.
    use super::*;
    use crate::passes::tests::compute;
    use crate::{wrap, Kind, List};

    #[test]
    fn parse_takes_ranges() {
        assert_eq!(parse("0x1fc2cdfc30,800"), vec![(0x1fc2cdfc30, 800)]);
        assert_eq!(parse("1000,6; 0x2000,4;bad"), vec![(0x1000, 8), (0x2000, 4)]);
        assert!(parse("").is_empty());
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
        let errors = || crate::d3d_ledger::rows_with("").iter().filter(|r| r.0 == "ERROR").map(|r| r.2).sum::<u64>();
        let was = errors();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }) }.unwrap();
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(ty) }.unwrap();
        // The home: game memory opened as a heap with one buffer over it (mem's form for PC memory).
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
            q.ExecuteCommandLists(&[Some(real.cast().unwrap())]);
        }
        crate::passes::tests::wait(&q, &f, 1);
        let l = lines();
        *TEST.lock().unwrap() = None;
        let at = |s: &str| l.iter().filter(|x| x.contains(s)).count();
        assert!(l[0].contains("6 copies by the card") && l[0].contains("3 changes"), "{ty:?} {l:#?}");
        assert!(l.iter().any(|x| x.contains(&format!("type {}", ty.0))), "{l:#?}");
        assert_eq!(at("changed by call 1 (dispatch") , 1, "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 1 (dispatch") && x.contains("w1 0x0->0x1") && x.contains("w2 0x0->0x1")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 2 (dispatch") && x.contains("w1 0x1->0x3e701fc0")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("changed by call 3 (copy") && x.contains("w3 0x0->0x77")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("last words") && x.contains("[0, 3e701fc0, 1, 77]")), "{l:#?}");
        assert!(l.iter().any(|x| x.contains("watch range 0x10 (4 bytes): 0 copies")), "the range with no home: {l:#?}");
        if crate::debug_layer_on() {
            assert_eq!(errors(), was, "no Direct3D error: {:?}", crate::d3d_ledger::rows_with(""));
        }
        drop(heap);
    }
}
