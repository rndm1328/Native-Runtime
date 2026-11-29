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

fn run(q: &ID3D12CommandQueue, s: &Shared) {
    loop {
        let op = {
            let mut g = s.ops.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(op) = g.0.pop_front() {
                    break op;
                }
                if g.1 {
                    return;
                }
                g = s.more.wait(g).unwrap_or_else(|p| p.into_inner());
            }
        };
        IN.store(op.kind(), Ordering::Relaxed);
        let t = std::time::Instant::now();
        let kind = op.kind();
        make(q, op, s);
        let us = t.elapsed().as_micros() as u64;
        match kind {
            1 => host::meter::count("stream: microseconds in UpdateTileMappings (the card submitter; no lock held)", us, false),
            2 => host::meter::count("stream: microseconds in ExecuteCommandLists and Signal (the card submitter; no lock held)", us, false),
            _ => {}
        }
        IN.store(0, Ordering::Relaxed);
        QUEUED.fetch_sub(1, Ordering::Relaxed);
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
}
