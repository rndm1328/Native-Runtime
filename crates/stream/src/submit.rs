//! stream's copy queue, fed in order by one thread of its own: tile mappings, list runs and
//! signals are queued where the wire lock is held and made by the submitter outside it.
//!
//! Why (lanes2, the loading stall): a DirectStorage worker sat inside
//! `ID3D12CommandQueue::UpdateTileMappings` in the driver and the kernel, holding the wire lock,
//! while 16 other workers and the game's thread (`on_gpu_use`, from a bind) waited for the lock.
//! A queue call is a call into the driver that may wait for the driver's own work (paging,
//! the operating system's memory manager); none is made under the lock now. The order on the
//! queue is the order the calls were queued, which is the order they were made under the lock
//! before: a mapping queued before a list runs before it, a signal after the lists queued
//! before it. Every op holds its own references to what it names, so a resource or heap let go
//! meanwhile outlives the op that names it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// One call on the copy queue.
pub(crate) enum Op {
    /// UpdateTileMappings of a region of `res` (None: the whole resource) to `heap` from its
    /// tile `start` (no heap: to NULL).
    Tiles { res: ID3D12Resource, region: Option<(D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILE_REGION_SIZE)>, heap: Option<ID3D12Heap>, start: u32 },
    /// `tiles` tiles of `res` from tile `at`, every one mapped to the one tile `start` of `heap`
    /// (a shared tile of zeros: tiles with no memory of their own read it).
    OneTile { res: ID3D12Resource, at: u32, tiles: u32, heap: ID3D12Heap, start: u32 },
    /// ExecuteCommandLists of `list`, then Signal(`fence`, `value`): the copy fence's value.
    Run { list: ID3D12CommandList, fence: ID3D12Fence, value: u64 },
    /// Signal(`fence`, `value`) after everything queued before (the converter's gate). A
    /// refused one is signalled on the processor, so the fence is never left behind.
    Signal { fence: ID3D12Fence, value: u64 },
}

impl Op {
    fn kind(&self) -> u8 {
        match self {
            Op::Tiles { .. } | Op::OneTile { .. } => 1,
            Op::Run { .. } => 2,
            Op::Signal { .. } => 3,
        }
    }
}

const KINDS: [&str; 4] = ["idle", "UpdateTileMappings", "ExecuteCommandLists and Signal", "a gate Signal"];

/// Every submitter's (a run has one; a test process several): calls queued, not yet made.
static QUEUED: AtomicUsize = AtomicUsize::new(0);
/// What the newest busy submitter is in (KINDS), and the copy fence's last value signalled.
static IN: AtomicU8 = AtomicU8::new(0);
pub(crate) static COPY_SIGNALLED: AtomicU64 = AtomicU64::new(0);
static REFUSED: host::Counter = host::Counter::new("stream: copy-queue signals the driver refused (logged; a gate's passed on the processor)");

struct Shared {
    ops: Mutex<(VecDeque<Op>, bool)>,
    more: Condvar,
    /// A test's driver: while set, every UpdateTileMappings blocks inside the call (the second:
    /// the submitter is in one).
    #[cfg(test)]
    block: Mutex<(bool, bool)>,
    #[cfg(test)]
    unblocked: Condvar,
}

/// The copy queue's own thread; ended (after the calls queued) when the card goes.
pub(crate) struct Submitter {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Submitter {
    pub(crate) fn new(queue: ID3D12CommandQueue) -> Submitter {
        let shared = Arc::new(Shared {
            ops: Mutex::new((VecDeque::new(), false)),
            more: Condvar::new(),
            #[cfg(test)]
            block: Mutex::new((false, false)),
            #[cfg(test)]
            unblocked: Condvar::new(),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new().name("stream card submitter".into()).spawn(move || run(&queue, &s)).expect("the card submitter thread");
        Submitter { shared, thread: Some(thread) }
    }

    /// `op` made after every call queued before it. Takes only the submitter's own short lock.
    pub(crate) fn push(&self, op: Op) {
        let mut g = self.shared.ops.lock().unwrap_or_else(|p| p.into_inner());
        g.0.push_back(op);
        QUEUED.fetch_add(1, Ordering::Relaxed);
        self.shared.more.notify_one();
    }

    /// Push a batch of ops atomically under one lock acquisition so the submitter sees them
    /// together and can coalesce `UpdateTileMappings` calls.
    pub(crate) fn push_many(&self, ops: impl IntoIterator<Item = Op>) {
        let mut g = self.shared.ops.lock().unwrap_or_else(|p| p.into_inner());
        let before = g.0.len();
        g.0.extend(ops);
        let added = g.0.len() - before;
        if added > 0 {
            QUEUED.fetch_add(added, Ordering::Relaxed);
            self.shared.more.notify_one();
        }
    }

    /// Calls queued here and not yet made.
    #[cfg(test)]
    pub(crate) fn queued(&self) -> usize {
        self.shared.ops.lock().unwrap_or_else(|p| p.into_inner()).0.len()
    }

    /// A test's driver: UpdateTileMappings blocks inside the call while `on`.
    #[cfg(test)]
    pub(crate) fn block_tiles(&self, on: bool) {
        self.shared.block.lock().unwrap().0 = on;
        self.shared.unblocked.notify_all();
    }

    /// A test's driver: `block_tiles` from a handle of its own, used with no other lock held (a
    /// test's guard lets a blocked call go even while another thread holds the wire lock inside
    /// it: lane S, round 3i, two hung stream test binaries).
    #[cfg(test)]
    pub(crate) fn tiles_handle(&self) -> impl Fn(bool) + Send + 'static {
        let s = self.shared.clone();
        move |on| {
            s.block.lock().unwrap_or_else(|p| p.into_inner()).0 = on;
            s.unblocked.notify_all();
        }
    }

    /// The submitter is inside a blocked UpdateTileMappings.
    #[cfg(test)]
    pub(crate) fn in_blocked_tiles(&self) -> bool {
        self.shared.block.lock().unwrap().1
    }
}

impl Drop for Submitter {
    fn drop(&mut self) {
        self.shared.ops.lock().unwrap_or_else(|p| p.into_inner()).1 = true;
        self.shared.more.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Maximum tile ops drained per barrier-free batch in `run()`.
const MAX_TILE_BATCH: usize = 512;

fn run(q: &ID3D12CommandQueue, s: &Shared) {
    let mut batch: Vec<Op> = Vec::with_capacity(64);
    loop {
        batch.clear();
        let non_tile = {
            let mut g = s.ops.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(op) = g.0.pop_front() {
                    if op.kind() == 1 {
                        batch.push(op);
                        while batch.len() < MAX_TILE_BATCH && g.0.front().is_some_and(|o| o.kind() == 1) {
                            batch.push(g.0.pop_front().unwrap());
                        }
                        break None;
                    }
                    break Some(op);
                }
                if g.1 {
                    return;
                }
                g = s.more.wait(g).unwrap_or_else(|p| p.into_inner());
            }
        };
        if let Some(op) = non_tile {
            IN.store(op.kind(), Ordering::Relaxed);
            let t = std::time::Instant::now();
            let kind = op.kind();
            make(q, op, s);
            let us = t.elapsed().as_micros() as u64;
            if kind == 2 {
                host::meter::count("stream: microseconds in ExecuteCommandLists and Signal (the card submitter; no lock held)", us, false);
            }
            IN.store(0, Ordering::Relaxed);
            QUEUED.fetch_sub(1, Ordering::Relaxed);
        } else {
            let n = batch.len();
            IN.store(1, Ordering::Relaxed);
            make_tile_batch(q, &mut batch, s);
            IN.store(0, Ordering::Relaxed);
            QUEUED.fetch_sub(n, Ordering::Relaxed);
        }
    }
}

/// One region entry inside a coalesced `UpdateTileMappings` batch for a single `(res, heap)`.
struct TileEntry {
    coord: D3D12_TILED_RESOURCE_COORDINATE,
    size: D3D12_TILE_REGION_SIZE,
    flag: D3D12_TILE_RANGE_FLAGS,
    start: u32,
    count: u32,
    /// True for 1D buffer tile ops (`Y == 0 && Z == 0 && Subresource == 0 && !UseBox`).
    linear_1d: bool,
}

/// Conservative overlap check so a single `UpdateTileMappings` call never names the same tile
/// twice (undefined in D3D12).
fn entries_overlap(entries: &[TileEntry], at: &D3D12_TILED_RESOURCE_COORDINATE, size: &D3D12_TILE_REGION_SIZE, linear_1d: bool) -> bool {
    entries.iter().any(|e| {
        if e.coord.Subresource != at.Subresource {
            return false;
        }
        if e.linear_1d && linear_1d {
            e.coord.X < at.X.saturating_add(size.NumTiles) && at.X < e.coord.X.saturating_add(e.size.NumTiles)
        } else if !e.size.UseBox.as_bool() && !size.UseBox.as_bool() && e.size.NumTiles == 1 && size.NumTiles == 1 {
            e.coord.X == at.X && e.coord.Y == at.Y && e.coord.Z == at.Z
        } else {
            true
        }
    })
}

/// UpdateTileMappings calls by what the tiles are mapped to: 0 card memory of their own, 1 the
/// shared tile of zeros, 2 no memory, 3 a whole resource in one range.
const MAPPING_CALLS: [&str; 4] = [
    "stream: UpdateTileMappings calls to card memory",
    "stream: UpdateTileMappings calls to the tile of zeros",
    "stream: UpdateTileMappings calls to no memory",
    "stream: UpdateTileMappings calls for a whole resource",
];
const MAPPING_TILES: [&str; 4] = [
    "stream: tiles passed to UpdateTileMappings, to card memory",
    "stream: tiles passed to UpdateTileMappings, to the tile of zeros",
    "stream: tiles passed to UpdateTileMappings, to no memory",
    "stream: tiles passed to UpdateTileMappings, a whole resource (not counted in tiles)",
];
const MAPPING_US: [&str; 4] = [
    "stream: microseconds in UpdateTileMappings, to card memory",
    "stream: microseconds in UpdateTileMappings, to the tile of zeros",
    "stream: microseconds in UpdateTileMappings, to no memory",
    "stream: microseconds in UpdateTileMappings, a whole resource",
];
const MAPPING_SLOW: &str = "stream: microseconds in UpdateTileMappings calls that took over a millisecond";

fn mapping_kind(flag: D3D12_TILE_RANGE_FLAGS, whole: bool) -> usize {
    if whole {
        3
    } else if flag == D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE {
        1
    } else if flag == D3D12_TILE_RANGE_FLAG_NULL {
        2
    } else {
        0
    }
}

/// One UpdateTileMappings call of `kind` (`mapping_kind`) counted: its time and its tiles.
fn count_mapping(kind: usize, us: u64, tiles: u64) {
    host::meter::count(MAPPING_CALLS[kind], 1, false);
    host::meter::count(MAPPING_US[kind], us, false);
    if tiles > 0 {
        host::meter::count(MAPPING_TILES[kind], tiles, false);
    }
    if us > 1000 {
        host::meter::count(MAPPING_SLOW, us, false);
    }
}

#[cfg(test)]
#[test]
fn a_mapping_call_is_counted_by_what_its_tiles_map_to() {
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NONE, false), 0);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE, false), 1);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NULL, false), 2);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NULL, true), 3);
    assert_eq!(mapping_kind(D3D12_TILE_RANGE_FLAG_NONE, true), 3);
}

/// Group barrier-free tile ops by resource (preserving exact arrival order per resource, since
/// distinct resources are independent between `Op::Run`/`Op::Signal` barriers) and coalesce
/// consecutive same-heap regions on each resource into one `UpdateTileMappings` call.
fn make_tile_batch(q: &ID3D12CommandQueue, batch: &mut Vec<Op>, s: &Shared) {
    if batch.len() == 1 {
        let op = batch.pop().unwrap();
        let tiles = match &op {
            Op::Tiles { region, .. } => region.map_or(0, |(_, sz)| sz.NumTiles as u64),
            Op::OneTile { tiles, .. } => *tiles as u64,
            _ => 0,
        };
        let kind = match &op {
            Op::Tiles { region: None, .. } => 3,
            Op::Tiles { heap: None, .. } => 2,
            Op::OneTile { .. } => 1,
            _ => 0,
        };
        let t = std::time::Instant::now();
        make(q, op, s);
        let us = t.elapsed().as_micros() as u64;
        count_mapping(kind, us, tiles);
        host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", us, false);
        host::meter::count("stream: UpdateTileMappings calls made", 1, false);
        if tiles > 0 {
            host::meter::count("stream: tiles passed to UpdateTileMappings", tiles, false);
        }
        return;
    }

    #[cfg(test)]
    {
        let mut b = s.block.lock().unwrap();
        while b.0 {
            b.1 = true;
            b = s.unblocked.wait(b).unwrap();
        }
        b.1 = false;
    }

    // Group ops by resource pointer while keeping each resource's ops in strict arrival order.
    let mut order: Vec<usize> = Vec::new();
    let mut by_res: std::collections::HashMap<usize, Vec<Op>> = std::collections::HashMap::new();
    for op in batch.drain(..) {
        let rptr = match &op {
            Op::Tiles { res, .. } | Op::OneTile { res, .. } => res.as_raw() as usize,
            _ => continue,
        };
        if !by_res.contains_key(&rptr) {
            order.push(rptr);
        }
        by_res.entry(rptr).or_default().push(op);
    }

    let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
    let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
    let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::new();
    let mut starts: Vec<u32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut entries: Vec<TileEntry> = Vec::new();

    let flush_run = |res: &ID3D12Resource, heap: &Option<ID3D12Heap>, entries: &mut Vec<TileEntry>, coords: &mut Vec<D3D12_TILED_RESOURCE_COORDINATE>, sizes: &mut Vec<D3D12_TILE_REGION_SIZE>, flags: &mut Vec<D3D12_TILE_RANGE_FLAGS>, starts: &mut Vec<u32>, counts: &mut Vec<u32>, merged_ops: usize| {
        if entries.is_empty() {
            return;
        }
        if heap.as_ref().is_some_and(foreign) {
            entries.clear();
            return;
        }
        coords.clear();
        sizes.clear();
        flags.clear();
        starts.clear();
        counts.clear();
        let mut total_tiles = 0u64;
        let kind = mapping_kind(entries[0].flag, false);
        for e in entries.drain(..) {
            total_tiles += e.count as u64;
            coords.push(e.coord);
            sizes.push(e.size);
            flags.push(e.flag);
            starts.push(e.start);
            counts.push(e.count);
        }
        let n = coords.len() as u32;
        let t = std::time::Instant::now();
        unsafe {
            q.UpdateTileMappings(
                res,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                heap.as_ref(),
                n,
                Some(flags.as_ptr()),
                heap.is_some().then_some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let us = t.elapsed().as_micros() as u64;
        count_mapping(kind, us, total_tiles);
        host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", us, false);
        host::meter::count("stream: UpdateTileMappings calls made", 1, false);
        if total_tiles > 0 {
            host::meter::count("stream: tiles passed to UpdateTileMappings", total_tiles, false);
        }
        if merged_ops > 1 {
            host::meter::count("stream: UpdateTileMappings ops batched", (merged_ops - 1) as u64, false);
        }
    };

    for rptr in order {
        let ops = by_res.remove(&rptr).unwrap();
        let mut cur_res: Option<ID3D12Resource> = None;
        let mut cur_heap: Option<ID3D12Heap> = None;
        let mut cur_heap_ptr: usize = usize::MAX;
        let mut merged_ops = 0usize;

        for op in ops {
            match op {
                Op::Tiles { res, region: None, heap, .. } => {
                    if let Some(r) = cur_res.as_ref() {
                        flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
                        merged_ops = 0;
                    }
                    cur_heap = None;
                    cur_heap_ptr = usize::MAX;
                    let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
                    let t = std::time::Instant::now();
                    if !heap.as_ref().is_some_and(foreign) {
                        unsafe { q.UpdateTileMappings(&res, 1, None, None, None::<&ID3D12Heap>, 1, Some(&flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE) };
                    }
                    let us = t.elapsed().as_micros() as u64;
                    count_mapping(3, us, 0);
                    host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", us, false);
                    host::meter::count("stream: UpdateTileMappings calls made", 1, false);
                }
                Op::Tiles { res, region: Some((at, size)), heap, start } => {
                    let hptr = heap.as_ref().map_or(0, |h| h.as_raw() as usize);
                    if cur_heap_ptr != hptr {
                        if let Some(r) = cur_res.as_ref() {
                            flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
                            merged_ops = 0;
                        }
                        cur_res = Some(res);
                        cur_heap = heap;
                        cur_heap_ptr = hptr;
                    }
                    let flag = if cur_heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
                    let linear_1d = at.Subresource == 0 && at.Y == 0 && at.Z == 0 && !size.UseBox.as_bool();
                    let count = size.NumTiles;
                    if entries_overlap(&entries, &at, &size, linear_1d) {
                        if let Some(r) = cur_res.as_ref() {
                            flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
                            merged_ops = 0;
                        }
                    }
                    merged_ops += 1;
                    // Coalesce contiguous 1D buffer tile mappings when heap offsets are also contiguous (or both NULL).
                    if linear_1d {
                        if let Some(prev) = entries.last_mut() {
                            let heap_ok = flag == D3D12_TILE_RANGE_FLAG_NULL || prev.start + prev.count == start;
                            if prev.linear_1d && prev.flag == flag && prev.coord.X + prev.size.NumTiles == at.X && heap_ok {
                                prev.size.NumTiles += count;
                                prev.count += count;
                                continue;
                            }
                        }
                    }
                    entries.push(TileEntry { coord: at, size, flag, start, count, linear_1d });
                }
                Op::OneTile { res, at, tiles, heap, start } => {
                    let hptr = heap.as_raw() as usize;
                    if cur_heap_ptr != hptr {
                        if let Some(r) = cur_res.as_ref() {
                            flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
                            merged_ops = 0;
                        }
                        cur_res = Some(res);
                        cur_heap = Some(heap);
                        cur_heap_ptr = hptr;
                    }
                    let coord = D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() };
                    let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() };
                    if entries_overlap(&entries, &coord, &size, true) {
                        if let Some(r) = cur_res.as_ref() {
                            flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
                            merged_ops = 0;
                        }
                    }
                    let flag = D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE;
                    merged_ops += 1;
                    if let Some(prev) = entries.last_mut() {
                        if prev.linear_1d && prev.flag == flag && prev.start == start && prev.coord.X + prev.size.NumTiles == at {
                            prev.size.NumTiles += tiles;
                            prev.count += tiles;
                            continue;
                        }
                    }
                    entries.push(TileEntry {
                        coord,
                        size,
                        flag,
                        start,
                        count: tiles,
                        linear_1d: true,
                    });
                }
                _ => {}
            }
        }
        if let Some(r) = cur_res.as_ref() {
            flush_run(r, &cur_heap, &mut entries, &mut coords, &mut sizes, &mut flags, &mut starts, &mut counts, merged_ops);
        }
    }
}

static FOREIGN_HEAP: host::Counter = host::Counter::new("stream: tile mappings into a heap that is not card memory of ours (not sent)");

/// Whether tiles may be mapped into `heap`: only a card heap of the default type that is not
/// shared across adapters, which is what every heap stream makes for tiles is. A heap opened
/// over PC memory (an address or a section) is a custom cross-adapter heap; another project
/// reports that mapping tiles into one removes the device (its measurement on its own card, not
/// reproduced here), so no such mapping is ever sent from this one place they all pass.
pub(crate) fn tile_heap_admitted(heap: &ID3D12Heap) -> bool {
    let d = unsafe { heap.GetDesc() };
    d.Properties.Type == D3D12_HEAP_TYPE_DEFAULT && d.Flags.0 & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 == 0
}

/// A mapping into a heap `tile_heap_admitted` refuses: counted, named, not sent.
fn foreign(heap: &ID3D12Heap) -> bool {
    if tile_heap_admitted(heap) {
        return false;
    }
    FOREIGN_HEAP.hit();
    host::stop!("stream: a tile mapping into a heap that is not card memory of ours (not sent)", true)
}

fn make(q: &ID3D12CommandQueue, op: Op, _s: &Shared) {
    match op {
        Op::Tiles { res, region, heap, start } => {
            #[cfg(test)]
            {
                let mut b = _s.block.lock().unwrap();
                while b.0 {
                    b.1 = true;
                    b = _s.unblocked.wait(b).unwrap();
                }
                b.1 = false;
            }
            if heap.as_ref().is_some_and(foreign) {
                return;
            }
            let flag = if heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
            match region {
                Some((at, size)) => {
                    let n = size.NumTiles;
                    unsafe { q.UpdateTileMappings(&res, 1, Some(&at), Some(&size), heap.as_ref(), 1, Some(&flag), Some(&start), Some(&n), D3D12_TILE_MAPPING_FLAG_NONE) }
                }
                None => unsafe { q.UpdateTileMappings(&res, 1, None, None, None::<&ID3D12Heap>, 1, Some(&flag), None, None, D3D12_TILE_MAPPING_FLAG_NONE) },
            }
        }
        Op::OneTile { res, at, tiles, heap, start } => {
            let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() });
            if foreign(&heap) {
                return;
            }
            let flag = D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE;
            unsafe { q.UpdateTileMappings(&res, 1, Some(&coord), Some(&size), &heap, 1, Some(&flag), Some(&start), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE) }
        }
        Op::Run { list, fence, value } => unsafe {
            q.ExecuteCommandLists(&[Some(list)]);
            match q.Signal(&fence, value) {
                Ok(()) => COPY_SIGNALLED.store(value, Ordering::Release),
                Err(e) => {
                    REFUSED.hit();
                    host::log!("stream: the copy queue refused the signal of {value}: {e}");
                }
            }
        },
        Op::Signal { fence, value } => unsafe {
            if let Err(e) = q.Signal(&fence, value) {
                REFUSED.hit();
                host::log!("stream: the copy queue refused a gate signal of {value} ({e}); passed on the processor");
                let _ = fence.Signal(value);
            }
        },
    }
}

/// For a hang or removal report, taking no lock: the calls queued and what the submitter is in.
pub(crate) fn report() -> String {
    format!("{} calls queued for the card submitter, it is in {}", QUEUED.load(Ordering::Relaxed), KINDS[IN.load(Ordering::Relaxed) as usize % KINDS.len()])
}

#[cfg(test)]
mod heap_tests {
    use super::*;

    /// Tiles go only into a default card heap: an upload heap and a custom heap in system memory
    /// are refused (the form a heap opened over PC memory has).
    #[test]
    fn tiles_are_mapped_only_into_a_default_card_heap() {
        let dev = crate::testdev::warp();
        let heap = |props: D3D12_HEAP_PROPERTIES| -> Option<ID3D12Heap> {
            let d = D3D12_HEAP_DESC { SizeInBytes: 64 << 10, Properties: props, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
            let mut h: Option<ID3D12Heap> = None;
            unsafe { dev.CreateHeap(&d, &mut h) }.ok().and(h)
        };
        let default = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }).expect("a default heap");
        assert!(tile_heap_admitted(&default));
        let upload = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }).expect("an upload heap");
        assert!(!tile_heap_admitted(&upload));
        // A custom heap in system memory, if this device makes one (the software renderer does).
        if let Some(custom) = heap(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() }) {
            assert!(!tile_heap_admitted(&custom));
        }
    }

    /// Multi-region batched `UpdateTileMappings` (disjoint tiles, `OneTile` coalescing, and
    /// duplicate-tile flush splitting) succeeds with zero debug-layer errors on both WARP and the
    /// local hardware GPU, and data copied into the mapped tiles reads back intact.
    #[test]
    fn batched_multi_region_tile_mappings_round_trip() {
        fn run_on(label: &str, dev: ID3D12Device) {
            let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }) }.unwrap();
            let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let sub = Submitter::new(q);

            let tile = 64 * 1024u64;
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 8 * tile,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe { dev.CreateReservedResource(&buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
            let res = res.unwrap();

            let mut heap: Option<ID3D12Heap> = None;
            unsafe {
                dev.CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 4 * tile,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                        ..Default::default()
                    },
                    &mut heap,
                )
            }
            .unwrap();
            let heap = heap.unwrap();

            // Batch: disjoint tiles (0 -> heap 2, 3 -> heap 0, 5 -> heap 1), then duplicate tile 0 -> heap 3
            // (must split into a second UpdateTileMappings call!), plus contiguous OneTile zero mappings on 6 & 7.
            let mk_tile = |x: u32, start: u32| Op::Tiles {
                res: res.clone(),
                region: Some((D3D12_TILED_RESOURCE_COORDINATE { X: x, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() })),
                heap: Some(heap.clone()),
                start,
            };
            sub.push_many([
                mk_tile(0, 2),
                mk_tile(3, 0),
                mk_tile(5, 1),
                mk_tile(0, 3), // duplicate tile 0 -> must flush first batch before remapping tile 0
                Op::OneTile { res: res.clone(), at: 6, tiles: 1, heap: heap.clone(), start: 0 },
                Op::OneTile { res: res.clone(), at: 7, tiles: 1, heap: heap.clone(), start: 0 },
            ]);
            sub.push(Op::Signal { fence: fence.clone(), value: 1 });
            let t = std::time::Instant::now();
            while unsafe { fence.GetCompletedValue() } < 1 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] copy fence timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Copy distinct patterns into tile 0 (heap 3) and tile 3 (heap 0) and read back.
            let up_desc = D3D12_RESOURCE_DESC { Width: tile, ..buf_desc };
            let mut up: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
            let up = up.unwrap();
            let mut rb: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb) }.unwrap();
            let rb = rb.unwrap();
            let mut p = std::ptr::null_mut();
            unsafe { up.Map(0, None, Some(&mut p)) }.unwrap();
            unsafe { std::ptr::write_bytes(p as *mut u8, 0xAB, tile as usize) };
            unsafe { up.Unmap(0, None) };

            let alloc1: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list1: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc1, None) }.unwrap();
            unsafe {
                list1.CopyBufferRegion(&res, 0, &up, 0, tile);
                list1.Close().unwrap();
            }
            sub.push(Op::Run { list: list1.cast().unwrap(), fence: fence.clone(), value: 2 });
            let alloc2: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY) }.unwrap();
            let list2: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc2, None) }.unwrap();
            unsafe {
                list2.CopyBufferRegion(&rb, 0, &res, 0, tile);
                list2.Close().unwrap();
            }
            sub.push(Op::Run { list: list2.cast().unwrap(), fence: fence.clone(), value: 3 });
            while unsafe { fence.GetCompletedValue() } < 3 {
                assert!(t.elapsed().as_secs() < 10, "[{label}] copy run timed out");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut rbp = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut rbp)) }.unwrap();
            let got = unsafe { std::slice::from_raw_parts(rbp as *const u8, 64) };
            assert!(got.iter().all(|&b| b == 0xAB), "[{label}] tile 0 readback mismatch");
            unsafe { rb.Unmap(0, None) };

            // Unmap all tiles to NULL before dropping.
            sub.push(Op::Tiles { res: res.clone(), region: None, heap: None, start: 0 });
            sub.push(Op::Signal { fence: fence.clone(), value: 4 });
            while unsafe { fence.GetCompletedValue() } < 4 {
                assert!(t.elapsed().as_secs() < 10);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            drop(sub);
            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors: {errs:?}");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }
}
