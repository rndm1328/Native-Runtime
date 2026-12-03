//! The game's view table and the game-slot to host-slot remap (PLAN section 6).
//!
//! exe: X-230..X-241
//! The game's shader-visible view heap is its own memory (p1 | p2 | p3, the last part a ring of
//! table chunks), with 1,245,184 slots of 32-byte console records; the driver allows 1,000,000.
//! Beside it sits one real shader-visible heap of host slots. A ring slot maps by its offset into
//! a host ring of the same size at the top of the host heap, so a table bound from the ring is a
//! contiguous host range. Any other slot gets a host slot at its first write and keeps it (the
//! game never frees persistent slots, X-237).
//!
//! A shader-visible heap cannot be read by the processor, not even by a descriptor copy, so every
//! host slot also lives in a CPU-only mirror heap: views are written and copied there, and each
//! written slot is then copied into the shader-visible heap.

use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

pub(crate) mod flat; // I1: VICTORY_DESC_FLAT, flat per-handle records & interned TwinSrc
mod ring; // lane I2: host ring chunks given per game chunk, freed by the card
pub(crate) mod truth; // lane I1 r3k: VICTORY_SLOT_TRUTH, the game's record against the host slot

/// The console's descriptor record (X-241): game slots are this far apart.
pub(crate) const RECORD: usize = 32;
/// The host heap's slots: what the card allows a shader-visible view heap (OPTIONS19), at most
/// The host heap's slots: what the card allows a shader-visible view heap (OPTIONS19), at most
/// 2^21 (the engine slot table's reach); where the card does not say, the largest the driver
/// makes, tried from 2^21 down to 1,000,000 (the tier's guaranteed floor). The game's ring alone
/// takes most of 1,000,000, so at that size the game's other slots share what is left with gfx's
/// own views (gate5i ran out). Sized once, on the device the first caller has (the remainder
/// table at device creation, before gfx's device is registered).
pub(crate) fn host_slots() -> u32 {
    host_slots_on(None)
}

pub(crate) fn host_slots_on(dev: Option<&ID3D12Device>) -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        let held = crate::device();
        let Some(dev) = dev.or(held.as_ref()) else {
            host::log!("gfx: the host view heap sized with no device (1,000,000)");
            return 1_000_000;
        };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        let said = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &mut o as *mut _ as *mut _, std::mem::size_of_val(&o) as u32) }.is_ok();
        let max = if said { o.MaxViewDescriptorHeapSize } else { 0 };
        let n = if max != 0 {
            max.clamp(1_000_000, 1 << 21)
        } else {
            [1u32 << 21, 1_310_720, 1 << 20, 1_000_000]
                .into_iter()
                .find(|&n| {
                    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: n, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
                    let made = n == 1_000_000 || unsafe { dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&d) }.is_ok();
                    if !made {
                        host::log!("gfx: a view heap of {n} slots refused by the driver");
                    }
                    made
                })
                .unwrap()
        };
        host::log!("gfx: the card allows a view heap of {max} slots (OPTIONS19 {}; 0: not said); host heap of {n}", if said { "answered" } else { "not supported" });
        n
    })
}

pub(crate) struct Views {
    pub(crate) base: usize,
    slots: usize,
    /// Cloned once at creation so hot paths (`copy_descriptor`) never lock or AddRef `crate::device()`.
    dev: ID3D12Device,
    pub(crate) host: ID3D12DescriptorHeap,
    host_cpu: usize,
    /// Kept alive: the handles above point into it.
    _mirror: ID3D12DescriptorHeap,
    mirror_cpu: usize,
    host_gpu: u64,
    incr: usize,
    /// Game slot -> host slot + 1 (0: none yet).
    map: Box<[AtomicU32]>,
    next: AtomicU32,
    /// The ring's game slots [lo, hi), once known.
    ring: OnceLock<(usize, usize)>,
    /// Fast lock-free ring slot bounds (`ring_hi == 0` until `set_view_ring` runs).
    ring_lo: std::sync::atomic::AtomicUsize,
    ring_hi: std::sync::atomic::AtomicUsize,
    /// When the ring is unfolded (`host_ring == b - a` and `chunks` is `None`), equals
    /// `(host_slots() - host_ring) + 1` (`0` = not yet set or folded ring).
    ring_unfolded_base_plus1: AtomicU32,
    /// The host ring's slots (a whole number of the game's chunks; the game ring's size where
    /// it fits): game ring slot i is host ring slot i mod this.
    host_ring: OnceLock<usize>,
    /// Per host ring chunk: the game chunk last written there + 1, and the present it was (the
    /// fixed fold, `VICTORY_RING_FOLD=1`).
    chunk_owner: OnceLock<Box<[std::sync::atomic::AtomicU64]>>,
    /// (lane I2) A folded ring's host chunks, given per game chunk at its first use (ring.rs).
    chunks: OnceLock<ring::Chunks>,
    /// The slot table (t2 in REMAINDER_SPACE, agreed with lane D): one u32 per game slot, the host
    /// slot behind it (u32::MAX: none yet), for legacy lifter programs that index the view heap directly.
    /// Omitted in engine runs (outside unit tests) where `engine::SLOT_TABLE[REMAP]` owns remapping.
    slot_table: Option<ID3D12Resource>,
    slot_ptr: usize,
    /// Host slots gfx has put a view in (a bit each): a copy from one it never wrote hands the
    /// card a stale or never-made descriptor.
    written: Box<[std::sync::atomic::AtomicU64]>,
    /// Per host slot: `(by, when)` co-located in one 8-byte pair so `publish_resolved_inner`
    /// hits a single cacheline. `by` = game slot + 1 (0: none/gfx's own); `when` = present + 1.
    by_when: Box<[(AtomicU32, AtomicU32)]>,
    /// Per host slot: the host slot of its raw twin + 1 (0: none yet), given at the first buffer
    /// view there that is not raw and kept with the slot (a twin changes when its slot does, so a
    /// list in flight never reads a twin another slot took).
    twins: Box<[AtomicU32]>,
    /// Per host slot: seqlock state `(seq << 30) | tid` for `mirror_cpu[twins[hs] - 1]` on
    /// persistent slots (`tid == 0` while being written or released). Enables lock-free, tear-free
    /// `persistent -> ring` twin copies (`VICTORY_DESC_TWIN_COPY=1`).
    twin_mirror_state: Box<[std::sync::atomic::AtomicU64]>,
    /// Shadow-only ground truth (`VICTORY_DESC_TWIN_COPY=shadow`): per twin host slot `th`, the
    /// exact `tid` last materialized into `mirror_cpu[th]` (0 when released). Lazily allocated
    /// only in `Shadow` mode so `Off`/`On` pay zero memory.
    twin_shadow_tid: OnceLock<Box<[AtomicU32]>>,
    /// Per game slot, one byte: `KEPT_NONE` iff `engine::SlotShadow::pending_id == 0`, else `KEPT_CLEAN` (the
    /// kept view needed no remake when it was stored) or `KEPT_DUE` (it did: a null view, or one
    /// whose texture's home changed). A byte each, so a store is a plain store: the inlined copy
    /// makes no locked instruction between its stores to write-combined memory when a slot's
    /// kind changes. Lets `engine::fill_holes` skip `SlotShadow` loads on all buffer slots.
    /// `KEPT_DUE` may be set where the slot's view is not due (a store raced a check): the slot
    /// is then looked at one by one, which reads `SlotShadow::pending_id` and decides. It is never clear
    /// where a block's stamp (`slot_kept_blocks`) says the block was checked.
    slot_kept: Box<[std::sync::atomic::AtomicU8]>,
    /// Per 64 game slots: `(invalidations << 32) | stamp`. `stamp` is the low half of
    /// `pending::due_epoch()` at which a check of the block's bytes found no slot due (0: not
    /// known). A kept view turns due with no store to its slot only when its texture's home
    /// changes, which moves the epoch: a stamp of another epoch is checked again. A store of a
    /// due view into the block clears the stamp and counts an invalidation, so a check that
    /// read the bytes before that store cannot stamp the block after it (`block_clean_slow`).
    slot_kept_blocks: Box<[std::sync::atomic::AtomicU64]>,
    /// Diag-only flat owner table per game slot: `(owner, dim + 1)` (`0` dim = unset). Replaces
    /// 278M+ `OWNERS` shard mutex locks on `copy_record` / view creation in diag builds.
    #[cfg(debug_assertions)]
    slot_owners: Box<[(std::sync::atomic::AtomicUsize, AtomicU32)]>,
    /// (lane I2) Host slots below the ring given back (a twin whose slot's view needs none now),
    /// each with the present it was given back at: taken again only `SPARE_AFTER` presents later,
    /// when no list in flight can still read it (X-715: the game reuses a ring chunk once the
    /// fence of its last submission has passed, about two frames).
    spare: std::sync::Mutex<std::collections::VecDeque<(u32, u64)>>,
    /// Dedicated quarantine queue for retired immutable COW host slots (`VICTORY_DESC_ALIAS`),
    /// kept separate from `spare` to eliminate lock contention with `gfx-twin-gc` and preserve
    /// deterministic legacy twin-spare recycling.
    cow_spare: std::sync::Mutex<std::collections::VecDeque<(u32, u64)>>,
    /// Strong reference count per immutable COW host slot below `ring_base` (`0` = not a live COW
    /// slot / in quarantine; `>= 1` = owned by that many persistent table or CPU-only heap slots;
    /// ring slots alias via `SLOT_TABLE[REMAP]` without bumping `slot_refs` and rely on the
    /// `SPARE_AFTER`-present quarantine when the last strong owner releases the slot).
    slot_refs: Box<[AtomicU32]>,
}

/// `Views::slot_kept`: the slot keeps no view; one that needed no remake when stored; one that is due.
const KEPT_NONE: u8 = 0;
const KEPT_CLEAN: u8 = 1;
const KEPT_DUE: u8 = 2;
/// `Views::slot_kept_blocks`: the stamp half.
const KEPT_STAMP: u64 = 0xffff_ffff;

/// Presents a given-back host slot waits before it is taken again (lists in flight: two frames).
const SPARE_AFTER: u64 = 3;
/// Tests: presents added to the count (the meter counts none without a window).
#[cfg(test)]
pub(crate) static TEST_PRESENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn presents_now() -> u64 {
    #[cfg(test)]
    return host::meter::presents() + TEST_PRESENTS.load(Relaxed);
    #[cfg(not(test))]
    host::meter::presents()
}
pub(crate) static TWINS_GIVEN_BACK: host::Counter = host::Counter::new("gfx: raw twin host slots given back (their slot's view needs no twin now)");
pub(crate) static SPARES_TAKEN: host::Counter = host::Counter::new("gfx: given-back host slots taken again (three presents later)");

static UNWRITTEN_SOURCES: host::Counter = host::Counter::new("gfx: descriptor copies from a game slot gfx never made a view in (a record the game wrote itself; the card gets a stale or never-made descriptor)");

static VIEWS: OnceLock<Views> = OnceLock::new();
static RING_REUSED_SOON: host::Counter = host::Counter::new("gfx: host ring chunks taken by another game chunk within two presents (a list in flight may read the new views)");
static PERSISTENT: host::Counter = host::Counter::new("gfx: game view slots given a host slot");

pub(crate) fn get() -> Option<&'static Views> {
    VIEWS.get()
}

/// Make the host heap for the game's view table at `base` with `slots` game slots.
pub(crate) fn make(dev: &ID3D12Device, base: usize, slots: usize) -> windows::core::Result<&'static Views> {
    host_slots_on(Some(dev));
    crate::card::view_table(slots, host_slots());
    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: host_slots(), Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
    let host: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&d) }?;
    mem::ledger::descriptors("gfx: the view table's heap", &host);
    let mirror: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, ..d }) }?;
    let (slot_table, slot_ptr) = if !crate::engine::on() || cfg!(test) {
        let (props, init_state, _) = mem::gpu_upload_heap(dev);
        let tdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: slots as u64 * 4, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut table: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &tdesc, init_state, None, &mut table) }?;
        let slot_table = table.unwrap();
        let mut slot_ptr = std::ptr::null_mut();
        unsafe { slot_table.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut slot_ptr)) }?;
        unsafe { std::ptr::write_bytes(slot_ptr as *mut u8, 0xff, slots * 4) };
        (Some(slot_table), slot_ptr as usize)
    } else {
        (None, 0)
    };
    let v = Views {
        base,
        slots,
        dev: dev.clone(),
        host_cpu: unsafe { host.GetCPUDescriptorHandleForHeapStart() }.ptr,
        host_gpu: unsafe { host.GetGPUDescriptorHandleForHeapStart() }.ptr,
        mirror_cpu: unsafe { mirror.GetCPUDescriptorHandleForHeapStart() }.ptr,
        _mirror: mirror,
        incr: unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize,
        host,
        map: (0..slots).map(|_| AtomicU32::new(0)).collect(),
        next: AtomicU32::new(0),
        ring: OnceLock::new(),
        ring_lo: std::sync::atomic::AtomicUsize::new(0),
        ring_hi: std::sync::atomic::AtomicUsize::new(0),
        ring_unfolded_base_plus1: AtomicU32::new(0),
        host_ring: OnceLock::new(),
        chunk_owner: OnceLock::new(),
        chunks: OnceLock::new(),
        slot_table,
        slot_ptr,
        written: (0..host_slots().div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        by_when: (0..host_slots()).map(|_| (AtomicU32::new(0), AtomicU32::new(0))).collect(),
        twins: (0..host_slots()).map(|_| AtomicU32::new(0)).collect(),
        twin_mirror_state: (0..host_slots()).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        twin_shadow_tid: OnceLock::new(),
        slot_kept: (0..slots).map(|_| std::sync::atomic::AtomicU8::new(KEPT_NONE)).collect(),
        slot_kept_blocks: (0..slots.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        #[cfg(debug_assertions)]
        slot_owners: (0..slots).map(|_| (std::sync::atomic::AtomicUsize::new(0), AtomicU32::new(0))).collect(),
        spare: Default::default(),
        cow_spare: Default::default(),
        slot_refs: (0..host_slots()).map(|_| AtomicU32::new(0)).collect(),
    };
    if VIEWS.set(v).is_err() {
        host::stop!("gfx: a second placed view heap (the first kept: the second's handles reach no view)", ());
    }
    host::log!("gfx: the game's view table at {base:#x}, {slots} slots, beside a host heap of {}", host_slots());
    Ok(VIEWS.get().unwrap())
}

/// The game's ring chunk in slots (X-715): tables are cut inside one, and a chunk is used again
/// only once the fence of its last submission has passed. READ from the game at the ring's naming
/// (`ring_chunk`), never ours: 0 until then. (It was a constant 8,192, 256 KiB, inferred from the
/// 27 MiB total; the game's is 128 KiB, 4,096 records, 216 chunks: two game chunks with their own
/// fences shared one host chunk, the odd one's retirement unread: run 40's 1,791 "no ring chunk's
/// start".)
static CHUNK_SLOTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The game's ring chunk in slots (0 before the ring is named).
pub(crate) fn chunk() -> usize {
    CHUNK_SLOTS.load(Relaxed)
}

/// (lane I2, F32) The game's ring chunk, read where the game keeps it: site `view_ring_chunk`
/// (gfx.sites.txt, X-715), the u32 chunk bytes then the u32 chunk count the ring is made of
/// (copied there from the game's settings, +0x158 of its 0x1e8-byte block: 0x20000 and 216). The
/// slots of one chunk, if they are whole records and the count of them is the ring's `bytes`.
fn ring_chunk(bytes: usize) -> Result<usize, String> {
    // (tests: the game's 128 KiB chunks over the test's ring; the view table is one a process)
    #[cfg(test)]
    return chunk_of(0x20000, bytes / 0x20000, bytes);
    #[cfg(not(test))]
    {
        let at = site("view_ring_chunk").ok_or("no view_ring_chunk in sites gfx.sites.txt")?;
        let (Some(size), Some(count)) = (read::<u32>(at), read::<u32>(at + 4)) else { return Err(format!("view_ring_chunk {at:#x} not readable")) };
        chunk_of(size as usize, count as usize, bytes)
    }
}

/// The slots of a chunk of `size` bytes, `count` of them making a ring of `bytes`.
fn chunk_of(size: usize, count: usize, bytes: usize) -> Result<usize, String> {
    if size == 0 || size % RECORD != 0 || size.checked_mul(count) != Some(bytes) {
        return Err(format!("the game's ring chunk ({size:#x} bytes x {count}) is not whole records making the ring's {bytes:#x} bytes"));
    }
    Ok(size / RECORD)
}

/// The view table's game address range: `[start, end)` (None before it is made).
pub(crate) fn view_table_bounds() -> Option<(usize, usize)> {
    let v = get()?;
    Some((v.base, v.base + v.slots * RECORD))
}

/// The ring's game addresses: [start, end) (None before it is named).
pub(crate) fn ring_bounds() -> Option<(usize, usize)> {
    let v = get()?;
    let &(a, b) = v.ring.get()?;
    Some((v.base + a * RECORD, v.base + b * RECORD))
}
/// Host slots kept beside the game's own for gfx's views (directory, null, ray tracing, twins).
const OWN_RESERVE: usize = 65_536;

/// The host ring for a game ring of `n` slots in chunks of `chunk` slots beside `others` slots
/// kept elsewhere, in a host heap of `host`: `n` where it fits, else the most whole game chunks
/// that divide its chunk count.
pub(crate) fn ring_size(n: usize, chunk: usize, others: usize, host: usize) -> Option<usize> {
    let room = host.saturating_sub(others + OWN_RESERVE);
    if n <= room {
        return Some(n);
    }
    let c = (chunk > 0 && n % chunk == 0).then_some(n / chunk)?;
    (1..=c).rev().find(|d| c % d == 0 && d * chunk <= room).map(|d| d * chunk)
}

static RING_LO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RING_HI: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RING_FOLDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fast lock-free check whether game descriptor handle `game` lies inside the transient view ring.
#[inline]
pub(crate) fn is_ring_handle(game: usize) -> bool {
    let hi = RING_HI.load(Relaxed);
    hi != 0 && game >= RING_LO.load(Relaxed) && game < hi
}

/// The ring part of the game's view table: `bytes` from game address `lo`. Its slots map by offset
/// into a host ring at the top of the host heap: the game ring's size where the heap holds it
/// beside the game's other slots, else a whole divisor of its chunks (the 3080's 1,000,000 hold
/// 108 of the game's 216; the chunk is the game's, read: `ring_chunk`): game chunk k is host chunk
/// k mod that (with VICTORY_RING_FOLD=1; else given per use, ring.rs), so a table stays contiguous and
/// the chunks in flight (the game takes them in ring order, about two frames' worth) never share
/// one; a host chunk taken again within two presents is counted and logged.
pub fn set_view_ring(lo: usize, bytes: usize) {
    let Some(v) = get() else { return host::stop!("gfx: the view ring named before the view table exists (no ring)", ()) };
    let (a, b) = ((lo - v.base) / RECORD, (lo - v.base + bytes) / RECORD);
    let n = b - a;
    let chunk = match ring_chunk(bytes) {
        Ok(c) => c,
        Err(e) => {
            host::log!("gfx: {e}");
            return host::stop!("gfx: the view ring's chunk could not be read from the game (no ring: its slots get host slots one by one)", ());
        }
    };
    CHUNK_SLOTS.store(chunk, Relaxed);
    host::log!("gfx: the game's ring chunk: {} bytes ({chunk} records), {} chunks (read from the game, X-715)", chunk * RECORD, n / chunk);
    let r = ring_size(n, chunk, v.slots.saturating_sub(n) + v.next.load(Relaxed) as usize, host_slots() as usize);
    let Some(r) = r.filter(|_| b <= v.slots) else {
        host::log!("gfx: view ring slots [{a}, {b}) of {}; {} persistent host slots taken", v.slots, v.next.load(Relaxed));
        return host::stop!("gfx: the view ring does not fit the host heap (no ring: its slots get host slots one by one)", ());
    };
    if v.ring.set((a, b)).is_err() {
        return host::stop!("gfx: the view ring named twice (the first kept)", ());
    }
    let _ = v.host_ring.set(r);
    let _ = v.chunk_owner.set((0..r.div_ceil(chunk)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect());
    // (lane I2) A folded ring: host chunks given per game chunk as it is used (its slot-table
    // entries then); the fixed fold with VICTORY_RING_FOLD=1.
    let folded = r < n && std::env::var("VICTORY_RING_FOLD").as_deref() != Ok("1");
    if folded {
        // As many host chunks as the game has, the heap's room permitting (`GameTokens::room`).
        let _ = v.chunks.set(ring::Chunks::new(n / chunk, (n / chunk).min(host_slots() as usize / chunk)));
        RING_FOLDED.store(true, Release);
        host::log!("gfx: view ring host chunks given per game chunk at its first use, taken back once no list in flight bound them");
    } else if r == n {
        v.ring_unfolded_base_plus1.store((host_slots() - r as u32) + 1, Relaxed);
    }
    v.ring_lo.store(a, Relaxed);
    v.ring_hi.store(b, Release);
    if !folded && v.slot_ptr != 0 {
        for s in a..b {
            unsafe { *(v.slot_ptr as *mut u32).add(s) = v.in_ring(s).unwrap() };
        }
    }
    host::log!("gfx: view ring = game slots [{a}, {b}) -> host slots [{}, {}) ({} game chunks on {} host chunks)", host_slots() as usize - r, host_slots(), n / chunk, r / chunk);
    RING_LO.store(lo, Relaxed);
    RING_HI.store(lo.saturating_add(bytes), Release);
    mem::census::range("gfx: the game's view table ring", lo, bytes);
}

/// Switch mode for direct `persistent -> ring` twin descriptor copy (`VICTORY_DESC_TWIN_COPY=shadow|1|0`,
/// default `1` on; `0` disables direct copy and falls back to `materialize_twin`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TwinCopyMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

static TWIN_COPY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static TWIN_COPIED: host::Counter = host::Counter::new("gfx: raw twins copied directly from persistent source mirror slot (VICTORY_DESC_TWIN_COPY=1)");
static TWIN_COPY_SHADOW_CHECKED: host::Counter = host::Counter::new("gfx: VICTORY_DESC_TWIN_COPY=shadow persistent->ring twin copies validated");
static TWIN_COPY_SHADOW_MISMATCHES: host::Counter = host::Counter::new("gfx: VICTORY_DESC_TWIN_COPY=shadow semantic/ownership mismatches (must be 0)");
static TWIN_COPY_RACES: host::Counter = host::Counter::new("gfx: VICTORY_DESC_TWIN_COPY concurrent source-change fallbacks to materialize_twin");

/// Direct `src -> host_cpu[dhs]` single `CopyDescriptorsSimple` for transient ring destinations
/// (skips the intermediate `mirror_cpu[dhs]` write when `!truth::on()`; opt-out `VICTORY_DESC_DIRECT_RING=0`).
static DIRECT_RING_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static RING_DIRECT_COPIES: host::Counter = host::Counter::new("gfx: ring descriptor copies written directly to shader-visible host slot (single CopyDescriptorsSimple)");
static RING_COPY_SRC_HITS: host::Counter = host::Counter::new("gfx: CopyDescriptors reading from a ring descriptor slot");
static RING_SRC_AFTER_DIRECT: host::Counter = host::Counter::new("gfx: descriptor copies reading from a ring slot while direct ring copy is active (must stay 0)");

#[inline]
fn direct_ring_copy() -> bool {
    let v = DIRECT_RING_MODE.load(Relaxed);
    if v != 0 {
        return v == 2;
    }
    let on = !matches!(std::env::var("VICTORY_DESC_DIRECT_RING").ok().as_deref(), Some("0") | Some("off") | Some("false"));
    DIRECT_RING_MODE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn twin_copy_mode() -> TwinCopyMode {
    let v = TWIN_COPY_MODE.load(Relaxed);
    if v != 0 {
        return match v {
            2 => TwinCopyMode::Shadow,
            3 => TwinCopyMode::On,
            _ => TwinCopyMode::Off,
        };
    }
    let m = match std::env::var("VICTORY_DESC_TWIN_COPY").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => TwinCopyMode::Off,
        Some("shadow") => TwinCopyMode::Shadow,
        _ => TwinCopyMode::On,
    };
    let enc = match m {
        TwinCopyMode::Off => 1,
        TwinCopyMode::Shadow => 2,
        TwinCopyMode::On => 3,
    };
    TWIN_COPY_MODE.store(enc, Relaxed);
    m
}

#[cfg(test)]
pub(crate) fn test_set_twin_copy_mode(m: TwinCopyMode) -> TwinCopyMode {
    let prev = twin_copy_mode();
    let enc = match m {
        TwinCopyMode::Off => 1,
        TwinCopyMode::Shadow => 2,
        TwinCopyMode::On => 3,
    };
    TWIN_COPY_MODE.store(enc, SeqCst);
    prev
}

#[cfg(test)]
pub(crate) fn test_twin_copy_counters() -> (u64, u64, u64, u64) {
    (TWIN_COPIED.get(), TWIN_COPY_SHADOW_CHECKED.get(), TWIN_COPY_SHADOW_MISMATCHES.get(), TWIN_COPY_RACES.get())
}

/// Switch mode for shared immutable raw-twin host slots owned by `flat::TWIN_INTERN`
/// (`VICTORY_SHARED_TWIN=0|shadow|1`, default `1` on): deduplicates raw buffer twins across all
/// `cpu_heap -> ring`, `persistent -> ring`, and `ring -> ring` copies by pointing
/// `SLOT_TABLE[TWIN + ds]` at the single immutable host slot owned by `TwinSlot`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SharedTwinMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

static SHARED_TWIN_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static SHARED_TWINS_MADE: host::Counter = host::Counter::new("gfx: shared immutable raw-twin host slots created once per unique TwinKey (VICTORY_SHARED_TWIN=1)");
static SHARED_TWIN_HITS: host::Counter = host::Counter::new("gfx: raw-twin publications served from an existing shared immutable host slot (zero CreateSRV/CopyDescriptorsSimple)");
static SHARED_TWIN_FALLBACKS: host::Counter = host::Counter::new("gfx: shared raw-twin allocations that fell back to per-slot materialize_twin (host-slot headroom guard)");
static SHARED_TWIN_SHADOW_CHECKED: host::Counter = host::Counter::new("gfx: VICTORY_SHARED_TWIN=shadow shared raw-twin publications validated");
static SHARED_TWIN_SHADOW_MISMATCHES: host::Counter = host::Counter::new("gfx: VICTORY_SHARED_TWIN=shadow mismatches (must be 0)");
static SHARED_TWINS_RETURNED: host::Counter = host::Counter::new("gfx: shared immutable raw-twin host slots recycled after GC grace");

#[inline]
fn shared_twin_mode() -> SharedTwinMode {
    let v = SHARED_TWIN_MODE.load(Relaxed);
    if v != 0 {
        return match v {
            2 => SharedTwinMode::Shadow,
            3 => SharedTwinMode::On,
            _ => SharedTwinMode::Off,
        };
    }
    let m = match std::env::var("VICTORY_SHARED_TWIN").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => SharedTwinMode::Off,
        Some("shadow") => SharedTwinMode::Shadow,
        _ => SharedTwinMode::On,
    };
    let enc = match m {
        SharedTwinMode::Off => 1,
        SharedTwinMode::Shadow => 2,
        SharedTwinMode::On => 3,
    };
    SHARED_TWIN_MODE.store(enc, Relaxed);
    m
}

#[cfg(test)]
pub(crate) fn test_set_shared_twin_mode(m: SharedTwinMode) -> SharedTwinMode {
    let prev = shared_twin_mode();
    let enc = match m {
        SharedTwinMode::Off => 1,
        SharedTwinMode::Shadow => 2,
        SharedTwinMode::On => 3,
    };
    SHARED_TWIN_MODE.store(enc, SeqCst);
    prev
}

#[cfg(test)]
pub(crate) fn test_shared_twin_counters() -> (u64, u64, u64, u64, u64) {
    (
        SHARED_TWINS_MADE.get(),
        SHARED_TWIN_HITS.get(),
        SHARED_TWIN_SHADOW_CHECKED.get(),
        SHARED_TWIN_SHADOW_MISMATCHES.get(),
        SHARED_TWINS_RETURNED.get(),
    )
}

/// Whether free host slots below the ring are running low enough to accelerate `gfx-twin-gc`.
#[inline]
pub(super) fn shared_twin_pressure() -> bool {
    get().is_some_and(|v| v.ring_base().saturating_sub(v.next.load(Relaxed)) < 131_072)
}

/// Return expired shared raw-twin host slots to `Views::spare` (already past GC's 4-present
/// `deferred_drop` grace window, so immediately reusable without starving persistent slots).
pub(super) fn give_back_shared_twin_slots(slots: &[u32]) {
    let Some(v) = get() else { return };
    let ready_at = presents_now().saturating_sub(SPARE_AFTER);
    let mut sp = v.spare.lock().unwrap_or_else(|e| e.into_inner());
    for &th in slots {
        if let Some(st) = v.twin_shadow_tid.get() {
            st[th as usize].store(0, Release);
        }
        crate::descdiag::d5_clear_twin(th);
        sp.push_back((th, ready_at));
        SHARED_TWINS_RETURNED.hit();
    }
}

/// Switch mode for COW `SLOT_TABLE[REMAP]` descriptor aliasing (`VICTORY_DESC_ALIAS=off|shadow|on`,
/// default `on`):
/// - Persistent view-table and CPU-only CBV/SRV/UAV heap writes materialize directly into fresh
///   refcounted immutable shader-visible host slots (`slot_refs[hs] >= 1`), retiring overwritten
///   slots through `Views::spare` with `SPARE_AFTER`-present quarantine once `slot_refs` drops to 0.
/// - `{persistent, cpu_heap} -> ring` copies point `SLOT_TABLE[REMAP + ds]` at `shs` with zero
///   `CopyDescriptorsSimple(1)` and zero `REMAINDERS` writes.
/// - `{persistent, cpu_heap} -> {persistent, cpu_heap}` copies retain `slot_refs[shs]` and share
///   `shs` with zero `CopyDescriptorsSimple(1)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DescAliasMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

static DESC_ALIAS_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DESC_ALIAS_PERSISTENT_HITS: host::Counter = host::Counter::new("gfx: persistent->ring descriptor copies aliased via SLOT_TABLE[REMAP] (zero CopyDescriptorsSimple)");
static DESC_ALIAS_HEAP_HITS: host::Counter = host::Counter::new("gfx: cpu_heap->ring descriptor copies aliased via SLOT_TABLE[REMAP] (zero CopyDescriptorsSimple)");
static DESC_ALIAS_RETAIN_HITS: host::Counter = host::Counter::new("gfx: persistent/cpu_heap descriptor copies refcount-aliased (zero CopyDescriptorsSimple)");
static DESC_ALIAS_COW_ALLOCS: host::Counter = host::Counter::new("gfx: immutable COW shader-visible host slots allocated (VICTORY_DESC_ALIAS=on)");
static DESC_ALIAS_COW_RETIRED: host::Counter = host::Counter::new("gfx: immutable COW shader-visible host slots retired after refcount reached 0");
static DESC_ALIAS_FALLBACKS: host::Counter = host::Counter::new("gfx: COW descriptor alias fallbacks to CopyDescriptorsSimple (headroom guard, pre-table view, or unwritten source)");
static DESC_ALIAS_SHADOW_CHECKED: host::Counter = host::Counter::new("gfx: VICTORY_DESC_ALIAS=shadow aliased descriptor sources validated");
static DESC_ALIAS_SHADOW_MISMATCHES: host::Counter = host::Counter::new("gfx: VICTORY_DESC_ALIAS=shadow mismatches (must be 0)");

#[inline]
pub(crate) fn desc_alias_mode() -> DescAliasMode {
    let v = DESC_ALIAS_MODE.load(Relaxed);
    if v != 0 {
        return match v {
            2 => DescAliasMode::Shadow,
            3 => DescAliasMode::On,
            _ => DescAliasMode::Off,
        };
    }
    let m = match std::env::var("VICTORY_DESC_ALIAS").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => DescAliasMode::Off,
        Some("shadow") => DescAliasMode::Shadow,
        _ => DescAliasMode::On,
    };
    let enc = match m {
        DescAliasMode::Off => 1,
        DescAliasMode::Shadow => 2,
        DescAliasMode::On => 3,
    };
    DESC_ALIAS_MODE.store(enc, Relaxed);
    m
}

#[cfg(test)]
pub(crate) fn test_set_desc_alias_mode(m: DescAliasMode) -> DescAliasMode {
    let prev = desc_alias_mode();
    let enc = match m {
        DescAliasMode::Off => 1,
        DescAliasMode::Shadow => 2,
        DescAliasMode::On => 3,
    };
    DESC_ALIAS_MODE.store(enc, SeqCst);
    prev
}

#[cfg(test)]
pub(crate) fn test_desc_alias_counters() -> (u64, u64, u64, u64, u64, u64, u64, u64) {
    (
        DESC_ALIAS_PERSISTENT_HITS.get(),
        DESC_ALIAS_HEAP_HITS.get(),
        DESC_ALIAS_RETAIN_HITS.get(),
        DESC_ALIAS_COW_ALLOCS.get(),
        DESC_ALIAS_COW_RETIRED.get(),
        DESC_ALIAS_FALLBACKS.get(),
        DESC_ALIAS_SHADOW_CHECKED.get(),
        DESC_ALIAS_SHADOW_MISMATCHES.get(),
    )
}

#[inline]
fn cow_active() -> bool {
    desc_alias_mode() != DescAliasMode::Off
        && flat::mode() == flat::FlatMode::On
        && crate::engine::on()
        && !crate::draw_facts_wanted()
}

#[inline]
fn alias_on() -> bool {
    desc_alias_mode() == DescAliasMode::On
        && flat::mode() == flat::FlatMode::On
        && crate::engine::on()
        && !crate::draw_facts_wanted()
}

/// Per-thread contiguous 256-slot COW slab + batched retire/release cache: restores 64-byte WC
/// write-combining across `host_cpu` and `REMAINDERS` while amortizing `Views::cow_spare` locks
/// and clustering `slot_refs` decrements; unit tests keep single-slot deterministic behavior.
#[cfg(not(test))]
const COW_BATCH: usize = 256;
#[cfg(test)]
const COW_BATCH: usize = 1;
const COW_RELEASE_BATCH: usize = 64;

struct CowTls {
    /// Active ascending contiguous slab `[slab_cur, slab_end)` taken from `Views::next`.
    slab_cur: u32,
    slab_end: u32,
    /// Recycled ready slots sorted descending so `pop()` yields ascending WC-friendly addresses.
    free: Vec<u32>,
    retire_at: u64,
    retire: Vec<u32>,
    /// Deferred `release_cow_slot` queue flushed in sorted batches of 64 for cacheline locality.
    pending_release: Vec<u32>,
}

impl CowTls {
    fn new() -> Self {
        Self {
            slab_cur: 0,
            slab_end: 0,
            free: Vec::new(),
            retire_at: 0,
            retire: Vec::new(),
            pending_release: Vec::new(),
        }
    }
}

impl Drop for CowTls {
    fn drop(&mut self) {
        let Some(v) = VIEWS.get() else { return };
        let now = presents_now();
        if !self.pending_release.is_empty() {
            let mut released = Vec::new();
            for hs in self.pending_release.drain(..) {
                if v.dec_cow_slot_ref(hs) {
                    released.push(hs);
                }
            }
            if !released.is_empty() {
                let mut sp = v.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
                for hs in released {
                    sp.push_back((hs, now));
                }
            }
        }
        if self.slab_cur == self.slab_end && self.free.is_empty() && self.retire.is_empty() {
            return;
        }
        let ready_at = now.saturating_sub(SPARE_AFTER);
        let mut sp = v.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
        for hs in self.slab_cur..self.slab_end {
            sp.push_back((hs, ready_at));
        }
        self.slab_cur = 0;
        self.slab_end = 0;
        for hs in self.free.drain(..) {
            sp.push_back((hs, ready_at));
        }
        let at = self.retire_at;
        for hs in self.retire.drain(..) {
            sp.push_back((hs, at));
        }
    }
}

#[cfg(not(test))]
const SHARED_TWIN_BATCH: usize = 32;
#[cfg(test)]
const SHARED_TWIN_BATCH: usize = 1;

struct SharedTwinTls {
    free: Vec<u32>,
}

impl Drop for SharedTwinTls {
    fn drop(&mut self) {
        if self.free.is_empty() {
            return;
        }
        let Some(v) = VIEWS.get() else { return };
        let ready_at = presents_now().saturating_sub(SPARE_AFTER);
        let mut sp = v.spare.lock().unwrap_or_else(|e| e.into_inner());
        for th in self.free.drain(..) {
            sp.push_back((th, ready_at));
        }
    }
}

thread_local! {
    static COW_TLS: std::cell::RefCell<CowTls> = std::cell::RefCell::new(CowTls::new());
    static SHARED_TWIN_TLS: std::cell::RefCell<SharedTwinTls> = const { std::cell::RefCell::new(SharedTwinTls { free: Vec::new() }) };
}

impl Views {
    #[inline]
    fn slot_of(&self, game: usize) -> Option<usize> {
        (game >= self.base && game < self.base + self.slots * RECORD).then(|| (game - self.base) / RECORD)
    }
    #[inline]
    fn in_ring(&self, s: usize) -> Option<u32> {
        let hi = self.ring_hi.load(Acquire);
        if hi == 0 {
            return None;
        }
        let lo = self.ring_lo.load(Relaxed);
        if s < lo || s >= hi {
            return None;
        }
        let base_p1 = self.ring_unfolded_base_plus1.load(Relaxed);
        if base_p1 != 0 {
            return Some((base_p1 - 1) + (s - lo) as u32);
        }
        self.in_ring_folded(s, lo)
    }
    #[cold]
    fn in_ring_folded(&self, s: usize, a: usize) -> Option<u32> {
        let r = *self.host_ring.get()?;
        let i = s - a;
        match self.chunks.get() {
            None => Some((host_slots() as usize - r + i % r) as u32),
            Some(c) => Some((chunk_start(self.host_chunk(c, i / chunk())) + i % chunk()) as u32),
        }
    }
    /// (lane I2) The host chunk of game ring chunk `g`, given at its first use: the slot table's
    /// entries for its slots are written then (before anyone else sees the chunk).
    fn host_chunk(&self, c: &ring::Chunks, g: usize) -> usize {
        let a = self.ring.get().unwrap().0;
        c.host_of(g, &GameTokens, &|g, h| {
            if self.slot_ptr != 0 {
                let first = chunk_start(h);
                for i in 0..chunk() {
                    unsafe { *(self.slot_ptr as *mut u32).add(a + g * chunk() + i) = (first + i) as u32 };
                }
            }
        })
    }
    /// The first host slot of the ring (the persistent slots and gfx's own end below it). With
    /// host chunks given per game chunk, the ring is as many chunks as it has now (ring.rs).
    #[inline]
    fn ring_base(&self) -> u32 {
        let base_p1 = self.ring_unfolded_base_plus1.load(Relaxed);
        if base_p1 != 0 {
            return base_p1 - 1;
        }
        self.ring_base_slow()
    }
    #[cold]
    fn ring_base_slow(&self) -> u32 {
        match self.chunks.get() {
            Some(c) => (host_slots() as usize - c.count() * chunk()) as u32,
            None => host_slots() - self.host_ring.get().copied().unwrap_or(0) as u32,
        }
    }
    /// A write into ring slot `s`: its game chunk takes its host chunk; one taken from another
    /// game chunk within two presents may still be read by a list in flight (counted, logged).
    #[inline]
    fn chunk_written(&self, s: usize) {
        if !RING_FOLDED.load(Relaxed) {
            return;
        }
        let (Some(&(a, b)), Some(&r), Some(owners)) = (self.ring.get(), self.host_ring.get(), self.chunk_owner.get()) else { return };
        if r == b - a || !(a..b).contains(&s) {
            return;
        }
        if let Some(c) = self.chunks.get() {
            return c.written((s - a) / chunk());
        }
        let g = ((s - a) / chunk()) as u64;
        let o = &owners[(s - a) % r / chunk()];
        let w = o.load(Relaxed);
        if w >> 40 == g + 1 {
            return;
        }
        let now = host::meter::presents();
        o.store((g + 1) << 40 | now & ((1 << 40) - 1), Relaxed);
        if w != 0 && now.saturating_sub(w & ((1 << 40) - 1)) < 2 && RING_REUSED_SOON.hit() <= 8 {
            host::log!("gfx: host ring chunk {} taken by game chunk {g} from game chunk {} within two presents (present {now}): a list in flight may read the new views", (s - a) % r / chunk(), (w >> 40) - 1);
        }
    }
    /// A host slot below the ring: a given-back one old enough, else the next never used; None
    /// when both run out.
    fn take_slot(&self) -> Option<u32> {
        let now = presents_now();
        {
            let mut s = self.spare.lock().unwrap_or_else(|e| e.into_inner());
            if s.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                SPARES_TAKEN.hit();
                return s.pop_front().map(|x| x.0);
            }
        }
        let n = self.next.fetch_add(1, SeqCst);
        (n < self.ring_base()).then_some(n)
    }
    #[inline]
    fn is_ring_slot(&self, s: usize) -> bool {
        let hi = self.ring_hi.load(Acquire);
        hi != 0 && s >= self.ring_lo.load(Relaxed) && s < hi
    }
    /// Lazily allocated shadow ground-truth table (`VICTORY_DESC_TWIN_COPY=shadow` only).
    fn shadow_twin_tid(&self) -> &[AtomicU32] {
        self.twin_shadow_tid.get_or_init(|| (0..host_slots()).map(|_| AtomicU32::new(0)).collect())
    }
    /// Host slot `h` (below the ring) is free from now on.
    fn give_back(&self, h: u32) {
        if let Some(st) = self.twin_shadow_tid.get() {
            st[h as usize].store(0, Release);
        }
        crate::descdiag::d5_clear_twin(h);
        self.spare.lock().unwrap_or_else(|e| e.into_inner()).push_back((h, presents_now()));
    }
    /// Allocate a fresh immutable COW host slot below `ring_base` with `slot_refs[hs] = 1`,
    /// preserving `32,768` slots of headroom for legacy persistent / internal views. Uses a
    /// per-thread contiguous 256-slot slab + sorted recycled batch in non-test builds so writes
    /// into `host_cpu` and `REMAINDERS` stream sequentially across 64-byte WC lines.
    fn take_slot_for_cow(&self) -> Option<u32> {
        let got = if COW_BATCH == 1 {
            let now = presents_now();
            let from_spare = {
                let mut s = self.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
                if s.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                    SPARES_TAKEN.hit();
                    s.pop_front().map(|x| x.0)
                } else {
                    None
                }
            };
            match from_spare {
                Some(h) => Some(h),
                None => {
                    let limit = self.ring_base().saturating_sub(32_768);
                    if self.next.load(Relaxed) >= limit {
                        let mut s = self.spare.lock().unwrap_or_else(|e| e.into_inner());
                        if s.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                            SPARES_TAKEN.hit();
                            s.pop_front().map(|x| x.0)
                        } else {
                            None
                        }
                    } else {
                        let n = self.next.fetch_add(1, SeqCst);
                        (n < self.ring_base()).then_some(n)
                    }
                }
            }
        } else {
            COW_TLS.with(|cell| {
                let mut tls = cell.borrow_mut();
                if tls.slab_cur < tls.slab_end {
                    let h = tls.slab_cur;
                    tls.slab_cur = h + 1;
                    return Some(h);
                }
                if let Some(h) = tls.free.pop() {
                    return Some(h);
                }
                let now = presents_now();
                {
                    let mut sp = self.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
                    let mut popped = 0u64;
                    while tls.free.len() < COW_BATCH && sp.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                        if let Some((h, _)) = sp.pop_front() {
                            tls.free.push(h);
                            popped += 1;
                        }
                    }
                    if popped != 0 {
                        SPARES_TAKEN.add(popped);
                        // Sort descending so `pop()` yields ascending WC-friendly host slots.
                        tls.free.sort_unstable_by(|a, b| b.cmp(a));
                    }
                }
                if let Some(h) = tls.free.pop() {
                    return Some(h);
                }
                let rb = self.ring_base();
                let limit = rb.saturating_sub(32_768);
                let cur = self.next.load(Relaxed);
                if cur + COW_BATCH as u32 <= limit {
                    let base = self.next.fetch_add(COW_BATCH as u32, SeqCst);
                    let end = base.saturating_add(COW_BATCH as u32).min(rb);
                    if base < end {
                        tls.slab_cur = base + 1;
                        tls.slab_end = end;
                        return Some(base);
                    }
                } else if cur < limit {
                    let n = self.next.fetch_add(1, SeqCst);
                    if n < rb {
                        return Some(n);
                    }
                } else {
                    let mut sp = self.spare.lock().unwrap_or_else(|e| e.into_inner());
                    let mut popped = 0u64;
                    while tls.free.len() < COW_BATCH && sp.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                        if let Some((h, _)) = sp.pop_front() {
                            tls.free.push(h);
                            popped += 1;
                        }
                    }
                    if popped != 0 {
                        SPARES_TAKEN.add(popped);
                        tls.free.sort_unstable_by(|a, b| b.cmp(a));
                    }
                }
                tls.free.pop()
            })
        };
        let hs = got?;
        debug_assert_eq!(self.slot_refs[hs as usize].load(Relaxed), 0);
        self.slot_refs[hs as usize].store(1, Release);
        DESC_ALIAS_COW_ALLOCS.hit();
        Some(hs)
    }
    /// Lock-free strong retain of an existing immutable COW host slot (`inc_if_nonzero`).
    /// Returns `false` if the slot is not a live COW slot or just transitioned to `0`.
    #[inline]
    fn try_retain_slot(&self, hs: u32) -> bool {
        let r = &self.slot_refs[hs as usize];
        let mut cur = r.load(Acquire);
        while cur != 0 {
            match r.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire) {
                Ok(_) => return true,
                Err(now) => cur = now,
            }
        }
        false
    }
    /// Decrement `slot_refs[hs]` by 1 and perform slot-level cleanup when it transitions `1 -> 0`.
    /// Returns `true` iff `hs` must be pushed into the `cow_spare` quarantine queue.
    #[inline]
    fn dec_cow_slot_ref(&self, hs: u32) -> bool {
        let r = &self.slot_refs[hs as usize];
        let mut cur = r.load(Acquire);
        while cur != 0 {
            match r.compare_exchange_weak(cur, cur - 1, AcqRel, Acquire) {
                Ok(_) => {
                    if cur == 1 {
                        if shared_twin_mode() != SharedTwinMode::On && self.twins[hs as usize].load(Relaxed) != 0 {
                            self.release_twin_slot(hs, false);
                        }
                        if let Some(st) = self.twin_shadow_tid.get() {
                            st[hs as usize].store(0, Release);
                        }
                        if crate::descdiag::on() {
                            crate::descdiag::d5_clear_twin(hs);
                        }
                        DESC_ALIAS_COW_RETIRED.hit();
                        return true;
                    }
                    return false;
                }
                Err(now) => cur = now,
            }
        }
        false
    }
    /// Release one strong reference on a COW host slot; retires it into quarantine when the count
    /// reaches `0`. Safe no-op if `slot_refs[hs]` is already `0` (e.g., a legacy non-COW slot).
    /// In non-test builds, batches up to 64 releases in TLS and sorts them before decrementing
    /// `slot_refs` for cacheline locality.
    #[inline]
    fn release_cow_slot(&self, hs: u32) {
        if COW_BATCH == 1 {
            if self.dec_cow_slot_ref(hs) {
                self.cow_spare.lock().unwrap_or_else(|e| e.into_inner()).push_back((hs, presents_now()));
            }
            return;
        }
        COW_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            tls.pending_release.push(hs);
            if tls.pending_release.len() < COW_RELEASE_BATCH {
                return;
            }
            self.flush_cow_releases(&mut tls);
        });
    }
    #[cold]
    fn flush_cow_releases(&self, tls: &mut CowTls) {
        tls.pending_release.sort_unstable();
        let now = presents_now();
        if !tls.retire.is_empty() && tls.retire_at != now {
            let at = tls.retire_at;
            let mut sp = self.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
            for old in tls.retire.drain(..) {
                sp.push_back((old, at));
            }
        }
        if tls.retire.is_empty() {
            tls.retire_at = now;
        }
        for i in 0..tls.pending_release.len() {
            let hs = tls.pending_release[i];
            if self.dec_cow_slot_ref(hs) {
                tls.retire.push(hs);
            }
        }
        tls.pending_release.clear();
        if tls.retire.len() >= COW_BATCH {
            let at = tls.retire_at;
            let mut sp = self.cow_spare.lock().unwrap_or_else(|e| e.into_inner());
            for old in tls.retire.drain(..) {
                sp.push_back((old, at));
            }
        }
    }
    /// The host slot currently backing game slot `s` for shader reads (`SLOT_TABLE[REMAP]` for
    /// aliased ring slots, else `in_ring(s)` or `map[s]`). Never allocates.
    #[inline]
    fn effective_host_slot(&self, s: usize) -> Option<u32> {
        if self.is_ring_slot(s) {
            if alias_on() {
                if let Some(remapped) = crate::engine::slot_remap_of(s) {
                    return Some(remapped);
                }
            }
            return self.in_ring(s);
        }
        self.map[s].load(Acquire).checked_sub(1)
    }
    /// Fast path to resolve a shared immutable raw-twin host slot without touching `self.twins`.
    #[inline]
    fn resolve_shared_twin_fast(&self, dev: &ID3D12Device, tid: u32, va: u64) -> Option<u32> {
        if !crate::engine::raw_twins() || tid == 0 {
            return None;
        }
        if let Some((th, hit)) = flat::get_or_init_twin_host_slot(tid, |td| {
            self.materialize_shared_twin(dev, td, Some(va))
        }) {
            if hit {
                SHARED_TWIN_HITS.hit();
            }
            return Some(th);
        }
        None
    }
    /// The host slot of a game slot, given at its first use.
    fn host_slot(&self, s: usize) -> u32 {
        if let Some(h) = self.in_ring(s) {
            return h;
        }
        let m = self.map[s].load(Acquire);
        if m != 0 {
            return m - 1;
        }
        let cap = self.ring_base();
        let Some(n) = self.take_slot() else {
            // ponytail: one spill slot past the cap (views there overwrite each other); a second
            // host heap if the count is ever reached. Twins are given back (`give_back`), so only
            // live game slots and live twins count against the cap.
            return host::stop!("gfx: more live game views than the driver's 1,000,000 host slots hold (the last slot shared)", cap.saturating_sub(1));
        };
        match self.map[s].compare_exchange(0, n + 1, AcqRel, Acquire) {
            Ok(_) => {
                PERSISTENT.hit();
                // X-506..508 watch: slots the game hands out itself from a ring gfx does not
                // know would show here as a steady rise per frame.
                host::meter::count("gfx: game view slots outside the known ring given a host slot", 1, false);
                if self.slot_ptr != 0 {
                    unsafe { *(self.slot_ptr as *mut u32).add(s) = n };
                }
                n
            }
            Err(other) => other - 1,
        }
    }
    /// A host slot of its own holding a null view, for what the engine's slot table maps no game
    /// slot to (engine.rs).
    /// `raw`: a null raw buffer view (what a raw twin reads), else a null 2D texture.
    pub(crate) fn null_slot(&self, dev: &ID3D12Device, raw: bool) -> u32 {
        let n = self.next.fetch_add(1, SeqCst);
        let d = if raw {
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() } },
            }
        } else {
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            }
        };
        for base in [self.host_cpu, self.mirror_cpu] {
            unsafe { dev.CreateShaderResourceView(None, Some(&d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + n as usize * self.incr }) };
        }
        n
    }
    /// The game slot index of a game address in the table.
    pub(crate) fn game_slot(&self, game: usize) -> Option<usize> {
        self.slot_of(game)
    }
    /// The game table's base address (a view table's user-data value is its offset from here).
    pub(crate) fn base(&self) -> usize {
        self.base
    }
    /// The mirror (CPU-only) handle for a game CPU address in the table: where views are written.
    pub(crate) fn host_cpu(&self, game: usize) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.slot_of(game).map(|s| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + self.host_slot(s) as usize * self.incr })
    }
    /// The host slot behind a game address in the table.
    pub(crate) fn slot_at(&self, game: usize) -> Option<u32> {
        self.slot_of(game).map(|s| self.host_slot(s))
    }
    #[inline]
    fn mark(&self, h: u32) {
        let w = &self.written[h as usize / 64];
        let bit = 1u64 << (h % 64);
        if (w.load(Relaxed) & bit) == 0 {
            w.fetch_or(bit, Relaxed);
        }
    }
    #[inline]
    fn slot_twin_id(&self, s: usize) -> u32 {
        crate::engine::slot_twin_id(s)
    }
    #[inline]
    fn slot_pending_id(&self, s: usize) -> u32 {
        crate::engine::slot_pending_id(s)
    }
    /// After `SlotShadow::pending_id` took `pid`: the slot's byte, and for a view that is due the
    /// block's stamp. The byte is stored before `needs_check` is read: a home change that
    /// marks `pid` after that read moves `pending::due_epoch()` after its mark, so the next
    /// check of the block finds this byte and reads the mark.
    #[inline]
    fn set_slot_kept(&self, s: usize, pid: u32) {
        let b = &self.slot_kept[s];
        let want = if pid == 0 { KEPT_NONE } else { KEPT_CLEAN };
        if b.load(Relaxed) != want {
            b.store(want, Release);
        }
        if pid != 0 && crate::pending::needs_check(pid) {
            self.slot_kept_due(s);
            crate::pending::bump_change_epoch();
        }
    }
    /// Slot `s` keeps a view that is due: its byte first, then the block's stamp cleared and
    /// an invalidation counted in one step (a check in flight then fails to stamp the block).
    #[cold]
    fn slot_kept_due(&self, s: usize) {
        self.slot_kept[s].store(KEPT_DUE, Release);
        let st = &self.slot_kept_blocks[s >> 6];
        let mut v = st.load(Acquire);
        while let Err(now) = st.compare_exchange_weak(v, ((v >> 32).wrapping_add(1)) << 32, AcqRel, Acquire) {
            v = now;
        }
    }
    #[inline]
    fn set_slot_pending_id(&self, s: usize, pid: u32) {
        if crate::engine::set_slot_pending_id(s, pid) {
            self.set_slot_kept(s, pid);
        }
    }
    fn was_written(&self, h: u32) -> bool {
        self.written[h as usize / 64].load(Relaxed) & (1 << (h % 64)) != 0
    }
    /// Publish using `self.dev` if `game` lies in the view table (returns `true` if handled).
    #[inline]
    pub(crate) fn publish_own(&self, game: usize) -> bool {
        let Some(s) = self.slot_of(game) else { return false };
        let hs = self.host_slot(s);
        let _ = self.publish_resolved_inner(&self.dev, game, s, hs, None, None, None, None);
        true
    }
    /// Same as `publish`, when game slot `s` and host slot `hs` are already resolved.
    #[inline]
    fn publish_resolved(&self, dev: &ID3D12Device, game: usize, s: usize, hs: u32) {
        let _ = self.publish_resolved_inner(dev, game, s, hs, None, None, None, None);
    }
    /// Same as `publish_resolved`, passing already-loaded flat `twin_id`, `va`, optional
    /// persistent source `(ss, shs)` for direct twin descriptor copying (`VICTORY_DESC_TWIN_COPY`),
    /// and optional direct CPU descriptor source handle (bypassing the intermediate mirror write).
    /// Returns `true` when `by[hs]` was already owned by `s` (prior facts/stride on `s` match `hs`).
    #[inline]
    fn publish_resolved_with_twin(
        &self,
        dev: &ID3D12Device,
        game: usize,
        s: usize,
        hs: u32,
        twin_id: u32,
        va: u64,
        src_persistent: Option<(usize, u32)>,
        direct_src: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) -> bool {
        self.publish_resolved_inner(dev, game, s, hs, Some(twin_id), Some(va), src_persistent, direct_src)
    }
    #[inline]
    fn publish_resolved_inner(
        &self,
        dev: &ID3D12Device,
        game: usize,
        s: usize,
        hs: u32,
        known_twin_id: Option<u32>,
        known_va: Option<u64>,
        src_persistent: Option<(usize, u32)>,
        direct_src: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) -> bool {
        let diag = crate::descdiag::on();
        let sample = diag && crate::descdiag::sampling_copy_parts();
        if diag {
            crate::descdiag::count_part_call(crate::descdiag::Part::PublishNoTwin);
            crate::descdiag::count_part_call(crate::descdiag::Part::ViewsTwin);
        }
        let t_pub0 = sample.then(host::frames::qpc);
        self.chunk_written(s);
        self.mark(hs);
        let bw = &self.by_when[hs as usize];
        let want_by = s as u32 + 1;
        let by_unchanged = bw.0.load(Relaxed) == want_by;
        if !by_unchanged {
            bw.0.store(want_by, Relaxed);
        }
        let want_when = host::meter::presents() as u32 + 1;
        if bw.1.load(Relaxed) != want_when {
            bw.1.store(want_when, Relaxed);
        }
        let t_tw0 = sample.then(host::frames::qpc);
        let twin = self.twin(dev, game, hs, s, known_twin_id, known_va, src_persistent);
        let t_tw1 = sample.then(host::frames::qpc);
        crate::engine::slot_mapped(s, hs, twin);
        let h = hs as usize * self.incr;
        let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + h };
        let from = direct_src.unwrap_or(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + h });
        unsafe { dev.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        let truth_twin = (shared_twin_mode() != SharedTwinMode::On).then_some(twin).flatten();
        truth::published(game, hs, truth_twin);
        if let (Some(p0), Some(tw0), Some(tw1)) = (t_pub0, t_tw0, t_tw1) {
            let p1 = host::frames::qpc();
            let twin_dt = tw1.saturating_sub(tw0);
            let pub_dt = tw0.saturating_sub(p0).saturating_add(p1.saturating_sub(tw1));
            crate::descdiag::record_sampled_ticks(crate::descdiag::Part::ViewsTwin, twin_dt);
            crate::descdiag::record_sampled_ticks(crate::descdiag::Part::PublishNoTwin, pub_dt);
        }
        by_unchanged
    }
    /// Pure headroom predicate for [`retain_ring_twin`]: `ring_base` already excludes the host
    /// ring (`host_slots - host_ring`), and `next` already counts all allocated persistent and
    /// retained-twin slots below the ring. On wide heaps (`>= 2M` slots, e.g. 2^21), retain ring
    /// twins while at least `65,536` free slots remain below `ring_base`; once headroom drops to
    /// `<= 65,536`, fall back to returning twins to `self.spare` with the 3-present quarantine.
    #[inline]
    pub(crate) fn retain_ring_twin_for(is_ring: bool, host_slots: usize, ring_base: u32, next: u32) -> bool {
        is_ring && host_slots >= 2_000_000 && ring_base.saturating_sub(next) > 65_536
    }
    /// Whether a transient ring slot should retain its attached twin host slot instead of
    /// returning it to `self.spare`. Narrow 1M heaps, `VICTORY_SLOT_TRUTH`, and persistent slots
    /// always return twins to `self.spare` with the 3-present quarantine.
    #[inline]
    fn retain_ring_twin(&self, is_ring: bool) -> bool {
        if truth::on() {
            return false;
        }
        Self::retain_ring_twin_for(is_ring, self.twins.len(), self.ring_base(), self.next.load(Relaxed))
    }
    #[inline]
    fn release_twin_slot(&self, hs: u32, is_ring: bool) {
        if !is_ring {
            let next_seq = (self.twin_mirror_state[hs as usize].load(Relaxed) >> 30).wrapping_add(1);
            self.twin_mirror_state[hs as usize].store(next_seq << 30, SeqCst);
        }
        if self.retain_ring_twin(is_ring) {
            return;
        }
        if self.twins[hs as usize].load(Relaxed) != 0 {
            if let Some(th) = self.twins[hs as usize].swap(0, AcqRel).checked_sub(1) {
                TWINS_GIVEN_BACK.hit();
                self.give_back(th);
            }
        }
    }
    #[inline]
    fn ensure_twin_slot(&self, hs: u32) -> Option<u32> {
        match self.twins[hs as usize].load(Acquire) {
            0 => {
                let Some(n) = self.take_slot() else {
                    return host::stop!("gfx: no host slot left for a raw twin (the slot's own view read raw)", None);
                };
                TWIN_SLOTS.hit();
                self.twins[hs as usize].store(n + 1, Release);
                Some(n)
            }
            n => Some(n - 1),
        }
    }
    fn materialize_twin(&self, dev: &ID3D12Device, hs: u32, s: usize, tid: u32, td: flat::TwinData, known_va: Option<u64>) -> Option<u32> {
        let is_ring = self.is_ring_slot(s);
        let busy_seq = if !is_ring {
            // Invalidate any concurrent persistent->ring reader before modifying `mirror_cpu[th]`.
            let next_seq = (self.twin_mirror_state[hs as usize].load(Relaxed) >> 30).wrapping_add(1);
            self.twin_mirror_state[hs as usize].store(next_seq << 30, SeqCst);
            next_seq
        } else {
            0
        };
        let th = self.ensure_twin_slot(hs)?;
        let va = known_va.unwrap_or_else(|| if crate::engine::on() { crate::engine::slot_address_of(s) } else { 0 });
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + th as usize * self.incr };
        let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + th as usize * self.incr };
        let res_raw = td.res_raw as *mut std::ffi::c_void;
        let _twin_scope = if crate::descdiag::on() {
            crate::descdiag::d5_note_twin(th, td.res_raw, td.first, td.n, td.rem, td.uav);
            Some(crate::descdiag::enter_twin_scope(va))
        } else {
            None
        };
        // On a ring slot under I2 bypass (and with slot-truth and twin-copy shadow off), create
        // directly into the shader-visible host slot to eliminate the redundant mirror->host
        // CopyDescriptorsSimple. Persistent slots always keep `mirror_cpu[th]` populated so
        // `persistent -> ring` direct twin copies and `VICTORY_SLOT_TRUTH` can read them safely.
        let direct_host = is_ring && !truth::on() && twin_copy_mode() != TwinCopyMode::Shadow && crate::viewcache::will_bypass_raw_buf(va);
        let target = if direct_host { to } else { at };
        if td.uav {
            crate::viewcache::raw_buf_uav(dev, res_raw, td.first, td.n, target, va);
        } else {
            crate::viewcache::raw_buf_srv(dev, res_raw, td.first, td.n, target, va);
        }
        drop(_twin_scope);
        if !direct_host {
            unsafe { dev.CopyDescriptorsSimple(1, to, at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        }
        self.mark(th);
        let want_by = s as u32 + 1;
        if self.by_when[th as usize].0.load(Relaxed) != want_by {
            self.by_when[th as usize].0.store(want_by, Relaxed);
        }
        if twin_copy_mode() == TwinCopyMode::Shadow && !direct_host {
            self.shadow_twin_tid()[th as usize].store(tid, Release);
        }
        if !is_ring && tid != 0 {
            let ready = (busy_seq.wrapping_add(1) << 30) | (tid as u64 & 0x3FFF_FFFF);
            self.twin_mirror_state[hs as usize].store(ready, Release);
        }
        if let Some(r) = REMAINDERS.get() {
            r.write_rem(th as usize, td.rem);
            r.write_facts(th as usize, td.facts());
        }
        TWINS_MADE.hit();
        Some(th)
    }
    /// Fast path (`VICTORY_DESC_TWIN_COPY=1`): when copying from a persistent table slot whose
    /// raw twin is already materialized in `mirror_cpu[src_th]`, copy the 32-byte descriptor
    /// directly without touching `viewcache` (no shard lock, no hash lookup, no driver create).
    /// Protected by a lock-free generation-tagged seqlock (`twin_mirror_state[shs]`) so any
    /// concurrent mutation or release of the persistent source falls back cleanly to `materialize_twin`.
    fn try_copy_persistent_twin(
        &self,
        dev: &ID3D12Device,
        hs: u32,
        s: usize,
        tid: u32,
        td: flat::TwinData,
        shs: u32,
    ) -> Option<u32> {
        let st0 = self.twin_mirror_state[shs as usize].load(Acquire);
        if (st0 as u32 & 0x3FFF_FFFF) != tid {
            return None;
        }
        let src_th_enc = self.twins[shs as usize].load(Acquire);
        if src_th_enc == 0 {
            return None;
        }
        let src_th = src_th_enc - 1;
        let is_ring = self.is_ring_slot(s);
        let busy_seq = if !is_ring {
            let next_seq = (self.twin_mirror_state[hs as usize].load(Relaxed) >> 30).wrapping_add(1);
            self.twin_mirror_state[hs as usize].store(next_seq << 30, SeqCst);
            next_seq
        } else {
            0
        };
        let th = self.ensure_twin_slot(hs)?;
        let src_at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + src_th as usize * self.incr };
        let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + th as usize * self.incr };
        let keep_mirror = !is_ring || truth::on();
        unsafe {
            dev.CopyDescriptorsSimple(1, to, src_at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            if keep_mirror {
                let dst_at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + th as usize * self.incr };
                dev.CopyDescriptorsSimple(1, dst_at, src_at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
        }
        std::sync::atomic::fence(Acquire);
        if self.twin_mirror_state[shs as usize].load(Acquire) != st0 || self.twins[shs as usize].load(Acquire) != src_th_enc {
            TWIN_COPY_RACES.hit();
            return None;
        }
        if !is_ring {
            let ready = (busy_seq.wrapping_add(1) << 30) | (tid as u64 & 0x3FFF_FFFF);
            self.twin_mirror_state[hs as usize].store(ready, Release);
        }
        if truth::on() {
            let dst_at = self.mirror_cpu + th as usize * self.incr;
            let null = td.res_raw == 0 || td.n == 0;
            truth::host_view(dst_at, if null { 0 } else { td.res_raw }, td.first * 4, td.n as u64 * 4);
        }
        if crate::descdiag::on() {
            crate::descdiag::d5_note_twin(th, td.res_raw, td.first, td.n, td.rem, td.uav);
        }
        self.mark(th);
        let want_by = s as u32 + 1;
        if self.by_when[th as usize].0.load(Relaxed) != want_by {
            self.by_when[th as usize].0.store(want_by, Relaxed);
        }
        if let Some(r) = REMAINDERS.get() {
            r.write_rem(th as usize, td.rem);
            r.write_facts(th as usize, td.facts());
        }
        TWINS_MADE.hit();
        TWIN_COPIED.hit();
        Some(th)
    }
    /// Allocate a host slot for a shared immutable `TwinSlot`, reusing ready spares first and
    /// preserving `65,536` free slots below `ring_base` so persistent slots are never starved.
    /// Uses a per-thread 32-slot batch cache in non-test builds to amortize `self.spare` locks.
    fn take_slot_for_shared_twin(&self) -> Option<u32> {
        if SHARED_TWIN_BATCH == 1 {
            let now = presents_now();
            {
                let mut s = self.spare.lock().unwrap_or_else(|e| e.into_inner());
                if s.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                    SPARES_TAKEN.hit();
                    return s.pop_front().map(|x| x.0);
                }
            }
            let limit = self.ring_base().saturating_sub(65_536);
            if self.next.load(Relaxed) >= limit {
                return None;
            }
            let n = self.next.fetch_add(1, SeqCst);
            return (n < self.ring_base()).then_some(n);
        }
        SHARED_TWIN_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            if let Some(h) = tls.free.pop() {
                return Some(h);
            }
            let now = presents_now();
            {
                let mut sp = self.spare.lock().unwrap_or_else(|e| e.into_inner());
                let mut popped = 0u64;
                while tls.free.len() < SHARED_TWIN_BATCH && sp.front().is_some_and(|&(_, at)| at + SPARE_AFTER <= now) {
                    if let Some((h, _)) = sp.pop_front() {
                        tls.free.push(h);
                        popped += 1;
                    }
                }
                if popped != 0 {
                    SPARES_TAKEN.add(popped);
                }
            }
            if tls.free.is_empty() {
                let rb = self.ring_base();
                let limit = rb.saturating_sub(65_536);
                let cur = self.next.load(Relaxed);
                if cur + SHARED_TWIN_BATCH as u32 <= limit {
                    let base = self.next.fetch_add(SHARED_TWIN_BATCH as u32, SeqCst);
                    let end = base.saturating_add(SHARED_TWIN_BATCH as u32).min(rb);
                    for h in (base..end).rev() {
                        tls.free.push(h);
                    }
                } else if cur < limit {
                    let n = self.next.fetch_add(1, SeqCst);
                    if n < rb {
                        tls.free.push(n);
                    }
                }
            }
            tls.free.pop()
        })
    }
    /// Materialize a shared immutable raw-twin descriptor ONCE directly in `host_cpu[th]` (called
    /// single-flight by `flat::get_or_init_twin_host_slot`).
    fn materialize_shared_twin(&self, dev: &ID3D12Device, td: flat::TwinData, known_va: Option<u64>) -> Option<u32> {
        let Some(th) = self.take_slot_for_shared_twin() else {
            SHARED_TWIN_FALLBACKS.hit();
            return None;
        };
        TWIN_SLOTS.hit();
        let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + th as usize * self.incr };
        let res_raw = td.res_raw as *mut std::ffi::c_void;
        let va = known_va.unwrap_or(0);
        let _twin_scope = if crate::descdiag::on() {
            crate::descdiag::d5_note_twin(th, td.res_raw, td.first, td.n, td.rem, td.uav);
            Some(crate::descdiag::enter_twin_scope(va))
        } else {
            None
        };
        if td.uav {
            crate::viewcache::raw_buf_uav(dev, res_raw, td.first, td.n, to, va);
        } else {
            crate::viewcache::raw_buf_srv(dev, res_raw, td.first, td.n, to, va);
        }
        drop(_twin_scope);
        self.mark(th);
        if self.by_when[th as usize].0.load(Relaxed) != 0 {
            self.by_when[th as usize].0.store(0, Relaxed);
        }
        if let Some(r) = REMAINDERS.get() {
            r.write_rem(th as usize, td.rem);
            r.write_facts(th as usize, td.facts());
        }
        truth::shared_twin_made(th);
        TWINS_MADE.hit();
        SHARED_TWINS_MADE.hit();
        Some(th)
    }
    /// The raw twin of the view just written at game handle `game` (host slot `hs`, game slot `s`):
    /// for a buffer view that is not raw, a raw view of the same bytes in the twin host slot of
    /// `hs`, with its remainder and facts there (the program reads both by the host slot it reads).
    fn twin(
        &self,
        dev: &ID3D12Device,
        game: usize,
        hs: u32,
        s: usize,
        known_twin_id: Option<u32>,
        known_va: Option<u64>,
        src_persistent: Option<(usize, u32)>,
    ) -> Option<u32> {
        if !crate::engine::raw_twins() {
            return None;
        }
        let is_ring = self.is_ring_slot(s);
        match flat::mode() {
            flat::FlatMode::On => {
                let tid = known_twin_id.unwrap_or_else(|| self.slot_twin_id(s));
                let st_mode = shared_twin_mode();
                if tid == 0 {
                    if st_mode != SharedTwinMode::On || self.twins[hs as usize].load(Relaxed) != 0 {
                        self.release_twin_slot(hs, is_ring);
                    }
                    return None;
                }
                match st_mode {
                    SharedTwinMode::On => {
                        if let Some((th, hit)) = flat::get_or_init_twin_host_slot(tid, |td| {
                            self.materialize_shared_twin(dev, td, known_va)
                        }) {
                            if hit {
                                SHARED_TWIN_HITS.hit();
                            }
                            return Some(th);
                        }
                    }
                    SharedTwinMode::Shadow => {
                        let Some(td) = flat::get_twin(tid) else {
                            self.release_twin_slot(hs, is_ring);
                            return None;
                        };
                        let out = self.materialize_twin(dev, hs, s, tid, td, known_va);
                        if let Some((sh_th, _)) = flat::get_or_init_twin_host_slot(tid, |td_s| {
                            self.materialize_shared_twin(dev, td_s, known_va)
                        }) {
                            SHARED_TWIN_SHADOW_CHECKED.hit();
                            let ok = self.was_written(sh_th)
                                && REMAINDERS.get().is_none_or(|r| r.read_rem(sh_th as usize) == td.rem)
                                && flat::get_twin(tid) == Some(td);
                            if !ok && SHARED_TWIN_SHADOW_MISMATCHES.hit() <= 16 {
                                host::log!(
                                    "gfx: VICTORY_SHARED_TWIN=shadow MISMATCH slot={s} tid={tid:#x} sh_th={sh_th} written={}",
                                    self.was_written(sh_th)
                                );
                            }
                        }
                        return out;
                    }
                    SharedTwinMode::Off => {}
                }
                let Some(td) = flat::get_twin(tid) else {
                    self.release_twin_slot(hs, is_ring);
                    return None;
                };
                if let Some((ss, shs)) = src_persistent {
                    match twin_copy_mode() {
                        TwinCopyMode::On => {
                            if let Some(th) = self.try_copy_persistent_twin(dev, hs, s, tid, td, shs) {
                                return Some(th);
                            }
                        }
                        TwinCopyMode::Shadow => {
                            let st0 = self.twin_mirror_state[shs as usize].load(Acquire);
                            let src_th_enc = self.twins[shs as usize].load(Acquire);
                            let out = self.materialize_twin(dev, hs, s, tid, td, known_va);
                            if let (Some(dst_th), true) = (out, (st0 as u32 & 0x3FFF_FFFF) == tid && src_th_enc != 0) {
                                let src_th = src_th_enc - 1;
                                // Validate through D3D12 (never dereference opaque D3D12_CPU_DESCRIPTOR_HANDLE
                                // pointers, which hold D3D12SDKLayers metadata under debug layer and
                                // driver-private padding bytes on AMD):
                                // 1. Confirm `src_th` was materialized with the exact same `TwinData` and
                                //    is still owned by `ss` (zero stale/reused slot).
                                // 2. Exercise `CopyDescriptorsSimple` into the ring mirror slot (after
                                //    `host_cpu[dst_th]` already holds the standard `materialize_twin`
                                //    output) so D3D12SDKLayers validates `src_at` as a live descriptor.
                                let written = self.was_written(src_th);
                                let owner = self.by_when[src_th as usize].0.load(Acquire);
                                let actual_tid = self.shadow_twin_tid()[src_th as usize].load(Acquire);
                                let actual_td = flat::get_twin(actual_tid);
                                if is_ring {
                                    let src_at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + src_th as usize * self.incr };
                                    let dst_at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + dst_th as usize * self.incr };
                                    unsafe { dev.CopyDescriptorsSimple(1, dst_at, src_at, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
                                }
                                std::sync::atomic::fence(Acquire);
                                if self.twin_mirror_state[shs as usize].load(Acquire) == st0 && self.twins[shs as usize].load(Acquire) == src_th_enc {
                                    TWIN_COPY_SHADOW_CHECKED.hit();
                                    // `actual_tid == 0` only if `src_th` was populated before shadow mode
                                    // was toggled mid-test; in a live `VICTORY_DESC_TWIN_COPY=shadow` run,
                                    // every materialized twin populates `shadow_twin_tid`.
                                    let td_ok = actual_tid == tid || actual_td == Some(td) || (cfg!(test) && actual_tid == 0);
                                    if (!written || owner != ss as u32 + 1 || !td_ok) && TWIN_COPY_SHADOW_MISMATCHES.hit() <= 16 {
                                        host::log!(
                                            "gfx: VICTORY_DESC_TWIN_COPY=shadow MISMATCH src_slot={ss} dst_slot={s} src_th={src_th} tid={tid:#x} actual_tid={actual_tid:#x} owner={owner} written={written}"
                                        );
                                    }
                                }
                            }
                            return out;
                        }
                        TwinCopyMode::Off => {}
                    }
                }
                self.materialize_twin(dev, hs, s, tid, td, known_va)
            }
            flat::FlatMode::Shadow => {
                let flat_td = flat::get_twin(self.slot_twin_id(s));
                let old_td = if twin_maybe(game) {
                    twin_shard(game).get(&game).map(TwinSrc::as_data)
                } else {
                    None
                };
                if old_td != flat_td {
                    flat::note_mismatch("Views::twin", game, || format!("old={old_td:?} flat={flat_td:?}"));
                }
                match old_td {
                    Some(td) => self.materialize_twin(dev, hs, s, 0, td, known_va),
                    None => {
                        self.release_twin_slot(hs, is_ring);
                        None
                    }
                }
            }
            flat::FlatMode::Off => {
                if !twin_maybe(game) {
                    self.release_twin_slot(hs, is_ring);
                    return None;
                }
                let g = twin_shard(game);
                let Some(t) = g.get(&game) else {
                    // (lane I2) This view needs no twin (raw, structured: raw in its own slot, a texture,
                    // null): a twin the slot had is given back.
                    self.release_twin_slot(hs, is_ring);
                    return None;
                };
                let td = t.as_data();
                // Keep shard guard across materialize_twin in Off mode (identical to pre-I1 COM lifetime).
                let out = self.materialize_twin(dev, hs, s, 0, td, known_va);
                drop(g);
                out
            }
        }
    }
    /// The facts of the raw twin behind game handle `game` (None: it has none; a raw read there
    /// reads the slot's own view).
    fn twin_facts(&self, game: usize) -> Option<[u32; FACT_WORDS]> {
        let s = self.slot_of(game)?;
        if flat::mode() == flat::FlatMode::On {
            let tid = self.slot_twin_id(s);
            if tid == 0 {
                return None;
            }
            if let Some(th) = flat::twin_host_slot(tid) {
                return REMAINDERS
                    .get()
                    .filter(|r| r.has_facts_shadow())
                    .map(|r| r.read_facts(th as usize))
                    .or_else(|| flat::get_twin(tid).map(|td| td.facts()));
            }
        }
        let h = self.in_ring(s).or_else(|| self.map[s].load(Acquire).checked_sub(1))?;
        let th = self.twins[h as usize].load(Acquire).checked_sub(1)?;
        // A twin is the slot's only while the slot's view has one.
        let has_twin = match flat::mode() {
            flat::FlatMode::On => flat::get_twin(self.slot_twin_id(s)).is_some(),
            flat::FlatMode::Shadow => {
                let old = twin_maybe(game) && twin_shard(game).contains_key(&game);
                let new = flat::get_twin(self.slot_twin_id(s)).is_some();
                if old != new {
                    flat::note_mismatch("twin_facts", game, || format!("old={old} flat={new}"));
                }
                old
            }
            flat::FlatMode::Off => twin_maybe(game) && twin_shard(game).contains_key(&game),
        };
        if !has_twin {
            return None;
        }
        REMAINDERS.get().map(|r| r.read_facts(th as usize))
    }
    /// The host GPU handle for a table bound at a game GPU handle (the game's GPU handles equal
    /// its CPU addresses here: slot 10 answers the same start as slot 9). Tables are ring slots
    /// (X-240); a table anywhere else would not be contiguous on the host.
    /// The host slot a table bound at a game address starts at (a ring slot), for the remainders.
    pub(crate) fn table_start(&self, game: u64) -> Option<u32> {
        self.in_ring(self.slot_of(game as usize)?)
    }
    pub(crate) fn host_table(&self, game: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let s = self.slot_of(game as usize)?;
        match self.in_ring(s) {
            Some(h) => Some(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.host_gpu + h as u64 * self.incr as u64 }),
            None => {
                host::log!("gfx: a descriptor table bound at game slot {s}, outside the view ring");
                host::stop!("gfx: a descriptor table outside the view ring (no contiguous host range; not bound)", None)
            }
        }
    }
}

/// What the raw twin of a buffer view that is not raw is a view of: `n` 4-byte words of `res`
/// from word `first`, its start `rem` bytes below the title's (a raw view starts on 16 bytes).
pub(crate) struct TwinSrc {
    pub(crate) res: ID3D12Resource,
    pub(crate) first: u64,
    pub(crate) n: u32,
    pub(crate) rem: u32,
    pub(crate) uav: bool,
}
unsafe impl Send for TwinSrc {}

impl TwinSrc {
    #[allow(dead_code)]
    fn facts(&self) -> [u32; FACT_WORDS] {
        // A raw buffer: 4-byte elements, R32_TYPELESS, the identity mapping, the raw flag.
        [1 | (self.uav as u32) << 8, 4, self.n, self.n * 4, 39, 0x1688, 1, 0]
    }
    #[inline]
    fn as_data(&self) -> flat::TwinData {
        flat::TwinData {
            res_raw: windows::core::Interface::as_raw(&self.res) as usize,
            first: self.first,
            n: self.n,
            rem: self.rem,
            uav: self.uav,
        }
    }
    fn copy(&self) -> Self {
        TwinSrc { res: self.res.clone(), ..*self }
    }
}

// --- Shards for the maps keyed by game handle ---------------------------------------------------
// Every view made and every descriptor copy passes the twin map, and copies to or from the game's
// CPU-only heaps pass the side map, on all of the game's recording threads at once. With one lock
// a map those threads took turns. Each map is cut into shards by the handle's hash, each shard
// with its own lock on its own cache line; no call holds two shard locks at once.

/// Shards a handle-keyed map is cut into (a power of two).
const SHARDS: usize = 256;

/// The hash of a game handle. Handles are records apart, so their low bits say nothing: a
/// multiply spreads them upward and the halves are swapped, so the map's bucket bits (the low
/// ones) and its tag bits (the top seven) both come from mixed bits, and `shard_of` reads eight
/// bits neither of them uses in a map of under 2^24 buckets.
#[inline]
fn handle_hash(game: usize) -> u64 {
    (game as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32)
}
#[inline]
fn shard_of(game: usize) -> usize {
    (handle_hash(game) >> 24) as usize & (SHARDS - 1)
}

/// The hasher of the handle-keyed maps: `handle_hash` for a handle (SipHash's 20 ns a lookup is
/// time under a shard's lock).
#[derive(Default, Clone, Copy)]
pub(crate) struct HandleHasher(u64);
impl std::hash::Hasher for HandleHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = handle_hash(n);
    }
}
type HandleMap<V> = std::collections::HashMap<usize, V, std::hash::BuildHasherDefault<HandleHasher>>;

/// One shard: a map behind its own lock, alone on its cache line.
#[repr(align(64))]
struct Shard<V>(std::sync::Mutex<HandleMap<V>>);
impl<V> Shard<V> {
    const fn new() -> Self {
        Shard(std::sync::Mutex::new(HandleMap::with_hasher(std::hash::BuildHasherDefault::new())))
    }
    /// The shard's map, locked: `taken` counts every lock, `waited` those another thread held.
    #[inline]
    fn lock(&self, taken: &'static host::Counter, waited: &'static host::Counter) -> std::sync::MutexGuard<'_, HandleMap<V>> {
        taken.hit();
        match self.0.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                waited.hit();
                self.0.lock().unwrap_or_else(|e| e.into_inner())
            }
        }
    }
}

/// By game handle (a slot of the view table, or a handle in one of the game's CPU-only heaps,
/// which the game copies into the table): what the raw twin of the view written there covers. A
/// handle whose view is anything else (a raw or constant-buffer view, a texture, a null view) has
/// no entry: its twin is its own view. In shards by the handle (`shard_of`).
static TWIN_SRC: [Shard<TwinSrc>; SHARDS] = [const { Shard::new() }; SHARDS];
static TWIN_LOCKS: host::Counter = host::Counter::new("gfx: twin map shard locks taken (views made, descriptor copies and publishes that passed the filter)");
static TWIN_WAITS: host::Counter = host::Counter::new("gfx: twin map shard locks that waited (another thread held the shard)");
/// Locks a finer filter would save: the handle shared a filter bucket with a twin's, or was the
/// other end of a copy, and had no entry.
static TWIN_EMPTY: host::Counter = host::Counter::new("gfx: twin map shard locks taken by a descriptor copy for a handle with no entry (nothing read, nothing changed)");
#[inline]
fn twin_shard(game: usize) -> std::sync::MutexGuard<'static, HandleMap<TwinSrc>> {
    TWIN_SRC[shard_of(game)].lock(&TWIN_LOCKS, &TWIN_WAITS)
}
/// Partitioned two-hash counted atomic filter for `TWIN_SRC`: `set_twin(_, None)`, `carry_twin`,
/// and `Views::twin` skip the shard's lock unless a handle hits occupied buckets in both halves
/// (`b0` from low mixed bits, `b1` from high mixed bits of `handle_hash`), cutting false-positive
/// shard locks from ring/stride alignment collisions.
static TWIN_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const TWIN_HALF: usize = 1 << 21;
const TWIN_MARKS: usize = TWIN_HALF * 2;
static TWIN_MARK: [AtomicU32; TWIN_MARKS] = [const { AtomicU32::new(0) }; TWIN_MARKS];

pub(crate) fn gauge_twins() {
    let n = if flat::mode() == flat::FlatMode::On {
        flat::intern_live()
    } else {
        TWIN_LIVE.load(Relaxed)
    };
    host::meter::gauge("gfx: raw twin sources live in twin map", n as f64);
}

/// Set or clear the 32-bit interned `pending_id` of `game` (view table or CPU-only heap).
/// Returns `true` if `game` lives in the view table or an ordinary heap, `false` for fallback.
#[inline]
pub(crate) fn flat_set_pending_id(game: usize, pid: u32) -> bool {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            v.set_slot_pending_id(s, pid);
            return true;
        }
    }
    if let Some(rec) = crate::heap_flat_record(game) {
        rec.set_pending_id(pid);
        return true;
    }
    false
}

/// Read the 32-bit interned `pending_id` of `game`, or `None` if outside table and ordinary heaps.
#[inline]
pub(crate) fn flat_get_pending_id(game: usize) -> Option<u32> {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            return Some(v.slot_pending_id(s));
        }
    }
    crate::heap_flat_record(game).map(|rec| rec.read_pending_id())
}

#[inline]
fn flat_get_state(game: usize) -> Option<(u32, u32)> {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            return Some(crate::engine::slot_meta_pair(s));
        }
    }
    crate::heap_flat_record(game).map(|rec| (rec.read_twin_id(), rec.read_pending_id()))
}

#[inline]
fn flat_get_twin_id(game: usize) -> Option<u32> {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            return Some(v.slot_twin_id(s));
        }
    }
    crate::heap_flat_record(game).map(|rec| rec.read_twin_id())
}

#[inline]
pub(crate) fn flat_get_o3_tracked(game: usize) -> Option<bool> {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            return Some(crate::engine::slot_o3_tracked(s));
        }
    }
    crate::heap_flat_record(game).map(|rec| rec.o3_tracked())
}

#[inline]
pub(crate) fn flat_set_o3_tracked(game: usize, tracked: bool) -> bool {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            crate::engine::set_slot_o3_tracked(s, tracked);
            return true;
        }
    }
    if let Some(rec) = crate::heap_flat_record(game) {
        rec.set_o3_tracked(tracked);
        return true;
    }
    false
}

#[inline]
fn flat_set_twin_id(game: usize, tid: u32) -> bool {
    let tid = tid & flat::TWIN_ID_MASK;
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            crate::engine::set_slot_twin_id(s, tid);
            return true;
        }
    }
    if let Some(rec) = crate::heap_flat_record(game) {
        rec.write_twin_id(tid);
        return true;
    }
    false
}

#[inline]
fn twin_buckets(game: usize) -> (usize, usize) {
    let h = handle_hash(game);
    let b0 = (h as usize) & (TWIN_HALF - 1);
    let b1 = TWIN_HALF + (((h >> 32) as usize) & (TWIN_HALF - 1));
    (b0, b1)
}
#[inline]
fn twin_maybe(game: usize) -> bool {
    if TWIN_LIVE.load(Relaxed) == 0 {
        return false;
    }
    let (b0, b1) = twin_buckets(game);
    TWIN_MARK[b0].load(Acquire) != 0 && TWIN_MARK[b1].load(Acquire) != 0
}
#[inline]
fn twin_insert(m: &mut HandleMap<TwinSrc>, game: usize, t: TwinSrc) {
    if m.insert(game, t).is_none() {
        let (b0, b1) = twin_buckets(game);
        TWIN_MARK[b0].fetch_add(1, Release);
        TWIN_MARK[b1].fetch_add(1, Release);
        TWIN_LIVE.fetch_add(1, Relaxed);
    }
}
#[inline]
fn twin_remove(m: &mut HandleMap<TwinSrc>, game: usize) -> bool {
    let removed = m.remove(&game).is_some();
    if removed {
        let (b0, b1) = twin_buckets(game);
        TWIN_MARK[b0].fetch_sub(1, Release);
        TWIN_MARK[b1].fetch_sub(1, Release);
        TWIN_LIVE.fetch_sub(1, Relaxed);
    }
    removed
}

static TWINS_MADE: host::Counter = host::Counter::new("gfx: raw twins made for buffer views that are not raw (programs read them as raw bytes)");
static TWIN_SLOTS: host::Counter = host::Counter::new("gfx: host slots given to raw twins");

/// The view at game handle `game` has a raw twin over `t` (None: its twin is its own view). Set
/// by every view maker before its view is shown (`publish` makes the twin).
pub(crate) fn set_twin(game: usize, t: Option<TwinSrc>) {
    match flat::mode() {
        flat::FlatMode::On => {
            if t.is_none() {
                match flat_get_state(game) {
                    Some((tid, pid)) => {
                        if pid != 0 {
                            crate::pending::forget(game);
                        }
                        let t_o3 = crate::descdiag::forget_view_begin();
                        crate::o3::forget_view(game);
                        crate::descdiag::forget_view_end(t_o3);
                        if crate::engine::raw_twins() && tid != 0 {
                            let _ = flat_set_twin_id(game, 0);
                        }
                    }
                    None => {
                        flat::FLAT_FALLBACKS.hit();
                        crate::pending::forget(game);
                        let t_o3 = crate::descdiag::forget_view_begin();
                        crate::o3::forget_view(game);
                        crate::descdiag::forget_view_end(t_o3);
                        if crate::engine::raw_twins() && twin_maybe(game) {
                            twin_remove(&mut twin_shard(game), game);
                        }
                    }
                }
                return;
            }
            if !crate::engine::raw_twins() {
                return;
            }
            let ts = t.unwrap();
            if flat_get_twin_id(game).is_some() {
                let tid = flat::intern_twin(ts);
                let _ = flat_set_twin_id(game, tid);
            } else {
                flat::FLAT_FALLBACKS.hit();
                twin_insert(&mut twin_shard(game), game, ts);
            }
        }
        flat::FlatMode::Shadow => {
            if t.is_none() {
                if let Some((_, pid)) = flat_get_state(game) {
                    if pid == 0 && crate::pending::is_tracked(game) {
                        if flat_get_pending_id(game).unwrap_or(0) != 0 {
                            flat::SHADOW_PENDING_RACES.hit();
                        } else {
                            flat::note_mismatch("set_twin:pending", game, || "flat pending=0 while pending tracks handle".into());
                        }
                    }
                }
                crate::pending::forget(game);
                let t_o3 = crate::descdiag::forget_view_begin();
                crate::o3::forget_view(game);
                crate::descdiag::forget_view_end(t_o3);
            }
            if !crate::engine::raw_twins() {
                return;
            }
            match t {
                Some(ts) => {
                    let tid = flat::intern_twin(ts.copy());
                    let _ = flat_set_twin_id(game, tid);
                    twin_insert(&mut twin_shard(game), game, ts);
                }
                None => {
                    let _ = flat_set_twin_id(game, 0);
                    if twin_maybe(game) {
                        twin_remove(&mut twin_shard(game), game);
                    }
                }
            }
        }
        flat::FlatMode::Off => {
            // Every view maker starts here with None: a view kept at the slot (pending.rs) is replaced.
            if t.is_none() {
                crate::pending::forget(game);
                let t_o3 = crate::descdiag::forget_view_begin();
                crate::o3::forget_view(game);
                crate::descdiag::forget_view_end(t_o3);
            }
            if !crate::engine::raw_twins() {
                return;
            }
            if t.is_none() && !twin_maybe(game) {
                return;
            }
            let mut m = twin_shard(game);
            match t {
                Some(t) => twin_insert(&mut m, game, t),
                None => {
                    twin_remove(&mut m, game);
                }
            }
        }
    }
}

/// Borrowed fast path for `raw_twin`: avoids COM AddRef/Release on dedup hits in `FlatMode::On`.
#[inline]
pub(crate) fn set_twin_borrowed(game: usize, res: &ID3D12Resource, first: u64, n: u32, rem: u32, uav: bool) {
    if !crate::engine::raw_twins() {
        return;
    }
    if flat::mode() == flat::FlatMode::On {
        if flat_get_twin_id(game).is_some() {
            let tid = flat::intern_twin_borrowed(res, first, n, rem, uav);
            let _ = flat_set_twin_id(game, tid);
            return;
        }
    }
    set_twin(game, Some(TwinSrc { res: res.clone(), first, n, rem, uav }));
}

/// A descriptor copy from game handle `src` to `dst` carries the twin's source with it.
pub(crate) fn carry_twin(dst: usize, src: usize) {
    match flat::mode() {
        flat::FlatMode::On => {
            if let (Some((src_tid, src_pid)), Some((dst_tid, dst_pid))) = (flat_get_state(src), flat_get_state(dst)) {
                let t_pend = crate::descdiag::copy_sub_begin(crate::descdiag::Part::PendingCarry);
                if src_pid != dst_pid {
                    let _ = flat_set_pending_id(dst, src_pid);
                }
                if dst_tid != src_tid {
                    if src_tid != 0 {
                        flat::touch_twin(src_tid);
                    }
                    let _ = flat_set_twin_id(dst, src_tid);
                }
                crate::descdiag::copy_sub_end(crate::descdiag::Part::PendingCarry, t_pend);

                let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
                crate::o3::carry_view(dst, src);
                crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);
                return;
            }
            flat::FLAT_FALLBACKS.hit();
        }
        flat::FlatMode::Shadow => {
            let ss = flat_get_state(src);
            let ds = flat_get_state(dst);
            let t_pend = crate::descdiag::copy_sub_begin(crate::descdiag::Part::PendingCarry);
            if let (Some((_, sp)), Some((_, dp))) = (ss, ds) {
                if sp == 0 && dp == 0 && (crate::pending::is_tracked(src) || crate::pending::is_tracked(dst)) {
                    if flat_get_pending_id(src).unwrap_or(0) != 0 || flat_get_pending_id(dst).unwrap_or(0) != 0 {
                        flat::SHADOW_PENDING_RACES.hit();
                    } else {
                        flat::note_mismatch("carry_twin:pending", dst, || {
                            format!("src={src:#x} flat_any=false while pending tracks src or dst")
                        });
                    }
                }
            }
            let _ = crate::pending::carry(dst, src);
            crate::descdiag::copy_sub_end(crate::descdiag::Part::PendingCarry, t_pend);

            let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
            crate::o3::carry_view(dst, src);
            crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);

            if !crate::engine::raw_twins() {
                return;
            }
            let t_tw = crate::descdiag::copy_sub_begin(crate::descdiag::Part::CarryTwin);
            if let Some((src_tid, _)) = ss {
                let flat_src = flat::get_twin(src_tid);
                let old_src = if twin_maybe(src) {
                    twin_shard(src).get(&src).map(TwinSrc::as_data)
                } else {
                    None
                };
                if old_src != flat_src {
                    flat::note_mismatch("carry_twin:src", src, || {
                        format!("dst={dst:#x} old={old_src:?} flat={flat_src:?}")
                    });
                }
                let _ = flat_set_twin_id(dst, src_tid);
            }
            if twin_maybe(src) || twin_maybe(dst) {
                twin_carry(dst, src);
            }
            crate::descdiag::copy_sub_end(crate::descdiag::Part::CarryTwin, t_tw);
            return;
        }
        flat::FlatMode::Off => {}
    }

    // Off path (or rare out-of-heap fallback): every descriptor copy passes here.
    let t_pend = crate::descdiag::copy_sub_begin(crate::descdiag::Part::PendingCarry);
    crate::pending::carry(dst, src);
    crate::descdiag::copy_sub_end(crate::descdiag::Part::PendingCarry, t_pend);

    let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
    crate::o3::carry_view(dst, src);
    crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);

    if !crate::engine::raw_twins() {
        return;
    }
    let t_tw = crate::descdiag::copy_sub_begin(crate::descdiag::Part::CarryTwin);
    if twin_maybe(src) || twin_maybe(dst) {
        twin_carry(dst, src);
    }
    crate::descdiag::copy_sub_end(crate::descdiag::Part::CarryTwin, t_tw);
}

/// `dst` takes a copy of `src`'s twin source, or loses its own when `src` has none. The source's
/// shard is read and let go before the destination's is taken (never two shard locks at once): a
/// view made at `src` by another thread between the two lands after this copy, as if the copy
/// had been made first.
fn twin_carry(dst: usize, src: usize) {
    let t = if twin_maybe(src) {
        let m = twin_shard(src);
        let t = m.get(&src).map(TwinSrc::copy);
        if t.is_none() {
            TWIN_EMPTY.hit();
        } else {
            crate::descdiag::count_twin_clone();
        }
        t
    } else {
        None
    };
    match t {
        Some(t) => twin_insert(&mut twin_shard(dst), dst, t),
        None if twin_maybe(dst) => {
            if !twin_remove(&mut twin_shard(dst), dst) {
                TWIN_EMPTY.hit();
            }
        }
        None => {}
    }
}

/// Whether a raw twin's source is recorded for game handle `game` (diag: the contract's form line).
pub(crate) fn twin_src(game: usize) -> bool {
    match flat::mode() {
        flat::FlatMode::On => match flat_get_twin_id(game) {
            Some(tid) => flat::get_twin(tid).is_some(),
            None => twin_maybe(game) && twin_shard(game).contains_key(&game),
        },
        flat::FlatMode::Shadow => {
            let old = twin_maybe(game) && twin_shard(game).contains_key(&game);
            if let Some(tid) = flat_get_twin_id(game) {
                let new = flat::get_twin(tid).is_some();
                if old != new {
                    flat::note_mismatch("twin_src", game, || format!("old={old} flat={new}"));
                }
            }
            old
        }
        flat::FlatMode::Off => twin_maybe(game) && twin_shard(game).contains_key(&game),
    }
}

/// (lane I2) A table bound at game handle `game` on game list `_list`: in a folded ring, its game
/// chunk gets its host chunk now if it has none (a bind before any write: counted when the chunk's
/// views were given back since they were written).
pub(crate) fn bound(_list: *mut std::ffi::c_void, game: u64) {
    if !RING_FOLDED.load(Relaxed) {
        return;
    }
    let Some(v) = get() else { return };
    let (Some(c), Some(&(a, b))) = (v.chunks.get(), v.ring.get()) else { return };
    let Some(s) = v.slot_of(game as usize).filter(|s| (a..b).contains(s)) else { return };
    let g = (s - a) / chunk();
    v.host_chunk(c, g);
    if c.lost(g) && ring::LOST_BOUND.hit() <= 8 {
        host::log!("gfx: a table bound at game slot {s} (game ring chunk {g}) whose host chunk was given back since its views were written");
    }
}

// --- (lane I2) The game's chunk retirements (exe: X-249, X-251, X-256, X-715) -----------------
// A retired record (0x58 bytes, X-715): +0x10 the chunk's address in the game's view table,
// +0x18 its token (queue byte << 56 | 56-bit fence value; -1: no submission used it), +0x24 its
// count of takes, +0x38 the next record of the retired list.

/// The game addresses gfx reads at run time, from `gfx.sites.txt` beside the patch lists (outside
/// the tree): one per line, `<name> <address> # <ledger id>`.
pub(crate) fn site(name: &str) -> Option<usize> {
    let text = std::fs::read_to_string(host::paths::sites_dir().join("gfx.sites.txt")).ok()?;
    let line = text.lines().find(|l| l.split_whitespace().next() == Some(name))?;
    usize::from_str_radix(line.split_whitespace().nth(1)?.trim_start_matches("0x"), 16).ok()
}

/// Per game fence object: the largest value the game asked a queue to signal on it (slot 16).
static SIGNALLED: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);

/// (lane I2) The game asked a queue to signal `fence` with `value` (queue slot 16).
pub(crate) fn signalled(fence: *mut std::ffi::c_void, value: u64) {
    let mut g = SIGNALLED.lock().unwrap_or_else(|e| e.into_inner());
    let v = g.get_or_insert_with(Default::default).entry(fence as usize).or_insert(0);
    *v = (*v).max(value);
}

/// A word of the game's chunk records or fence table. Those live as long as the device (the
/// records are one fixed pool, X-715; the table and its wrappers are made at device setup), so
/// each 4 KiB page is asked of Windows once: a VirtualQuery per read, on the game's retiring thread
/// at every retirement and sweep, contended with every map and unmap for the address-space lock,
/// held the game's frames (run 16: that thread in VirtualQuery in all six stall reports, the
/// other game threads waiting on it).
static PAGES: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);

fn read<T: Copy>(at: usize) -> Option<T> {
    let n = std::mem::size_of::<T>();
    let pages = (at >> 12)..=((at + n - 1) >> 12);
    let ok = {
        let mut g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let known = g.get_or_insert_with(Default::default);
        pages.clone().all(|p| known.contains(&p)) || {
            let ok = crate::readable(at, n);
            PAGE_CHECKS.hit();
            if ok {
                known.extend(pages);
            }
            ok
        }
    };
    ok.then(|| unsafe { std::ptr::read_unaligned(at as *const T) })
}
static RETIRE_CALLS: host::Counter = host::Counter::new("gfx: retirement hook calls (gfx_chunk_retired, on the game's render thread)");
// ponytail: known pages are never dropped (the records and table live until the device goes);
// drop them at device release if one ever does before exit.
static PAGE_CHECKS: host::Counter = host::Counter::new("gfx: pages of the game's chunk records and fence table checked readable (once a page)");

/// The game's fence object for queue byte `byte` (X-256: the fence table's entry + 0x10), if it is
/// one the game signals through a queue (gfx's own fence then).
fn fence_of(byte: u64) -> Option<usize> {
    static TABLE: OnceLock<Option<usize>> = OnceLock::new();
    let Some(table) = *TABLE.get_or_init(|| {
        let t = site("fence_table");
        if t.is_none() {
            host::log!("gfx: no fence_table in sites gfx.sites.txt: retired ring chunks' tokens cannot be read (only -1 ones come back)");
        }
        t
    }) else {
        return None;
    };
    let f = read::<usize>(read::<usize>(table + 8 * (byte as usize & 0xff))? + 0x10)?;
    let known = SIGNALLED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&f));
    if !known && FENCE_UNKNOWN.hit() <= 4 {
        host::log!("gfx: queue byte {byte}'s fence {f:#x} is no fence the game signals through a queue (its tokens are not read)");
    }
    known.then_some(f)
}
static FENCE_UNKNOWN: host::Counter = host::Counter::new("gfx: retirement tokens whose queue's fence is not one the game signals (not read)");

/// The game's records and fences, as `ring::Chunks` asks of them.
struct GameTokens;
impl ring::Tokens for GameTokens {
    fn done(&self, t: u64) -> bool {
        // The real fence's value only: the game's slot 8 entry would also deliver every queue's
        // finished values and copies out (`deliver_all`), at each pending record of each sweep.
        fence_of(t >> 56).is_some_and(|f| ring::reached(unsafe { crate::typed::<windows::Win32::Graphics::Direct3D12::ID3D12Fence>(f as *mut std::ffi::c_void).GetCompletedValue() }, t))
    }
    fn coming(&self, t: u64) -> bool {
        let Some(f) = fence_of(t >> 56) else { return false };
        SIGNALLED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&f).copied()).is_some_and(|v| ring::reached(v, t))
    }
    fn takes(&self, rec: usize) -> Option<u32> {
        read::<u32>(rec + 0x24)
    }
    fn room(&self, chunks: usize) -> bool {
        let Some(v) = get() else { return false };
        let bottom = v.next.load(SeqCst) as usize;
        let fits = bottom <= (host_slots() as usize).saturating_sub(chunks * chunk());
        if !fits && NO_ROOM.hit() <= 4 {
            host::log!("gfx: the host ring cannot grow to {chunks} chunks: the persistent slots, twins and gfx's own reach host slot {bottom} of {}", host_slots());
        }
        fits
    }
}
static NO_ROOM: host::Counter = host::Counter::new("gfx: host ring growths refused (the bottom's slots reach the new boundary)");

/// The first host slot of host ring chunk `h` (chunks from the top of the heap down).
fn chunk_start(h: usize) -> usize {
    host_slots() as usize - (h + 1) * chunk()
}

/// (lane I2) Site `gfx_chunk_retired`: called after each of the game's three retirement calls
/// (X-251) with their arguments (queue byte, held list, retired list, token). Each record of the
/// retired list (by +0x38) is read for its chunk, token and takes: its own token, not the
/// argument (records no submission used get -1). A pop on another thread may unlink a record
/// meanwhile and end the walk early: such a chunk keeps its host chunk until the game takes it
/// again (later, never too early).
pub(crate) unsafe extern "system" fn chunk_retired(_returned: usize, _queue: usize, _held: usize, retired: usize, _token: usize) {
    // On the game's render thread (X-715's retirements): 1-in-64 sampled `ours` accounting (I5).
    let _ours = crate::ours_sampled(118, "chunk_retired");
    RETIRE_CALLS.hit();
    let Some(v) = get() else { return };
    let (Some(c), Some(&(a, b))) = (v.chunks.get(), v.ring.get()) else { return };
    let k = chunk();
    let out = walk(retired, 4 * c.game_chunks(), &|at| v.slot_of(at).and_then(|s| chunk_at(s, a, b, k)));
    c.retired(&out, &GameTokens);
}

/// The game ring chunk whose first slot is `s` (ring slots [a, b) in chunks of `chunk` slots):
/// None for a slot inside a chunk or outside the ring.
fn chunk_at(s: usize, a: usize, b: usize, chunk: usize) -> Option<usize> {
    ((a..b).contains(&s) && chunk > 0 && (s - a) % chunk == 0).then(|| (s - a) / chunk)
}

/// The retired list from record `rec` (by +0x38, at most `limit`): (game chunk, record, takes,
/// token) of each record whose chunk `chunk_of` names.
fn walk(mut rec: usize, limit: usize, chunk_of: &dyn Fn(usize) -> Option<usize>) -> Vec<(usize, usize, u32, u64)> {
    let mut out = Vec::new();
    let mut seen = 0;
    while rec != 0 && seen < limit {
        seen += 1;
        let (Some(chunk), Some(token), Some(takes)) = (read::<usize>(rec + 0x10), read::<u64>(rec + 0x18), read::<u32>(rec + 0x24)) else { break };
        match chunk_of(chunk) {
            Some(g) => out.push((g, rec, takes, token)),
            None => {
                if NOT_RING.hit() <= 4 {
                    host::log!("gfx: a retired record's chunk {chunk:#x} is no ring chunk's start");
                }
            }
        }
        let Some(next) = read::<usize>(rec + 0x38) else { break };
        rec = next;
    }
    out
}

#[cfg(test)]
mod retire_tests {
    /// Records as the game lays them out (X-715): the walk follows +0x38 and reads +0x10, +0x18 and
    /// +0x24; a chunk that is no ring chunk is left out; a loop ends at the limit.
    #[test]
    fn the_retired_list_is_read_from_the_records() {
        let mut recs = vec![[0u64; 11]; 3];
        let base = recs.as_mut_ptr() as usize;
        let at = |i: usize| base + i * 88;
        for (i, (chunk, token, takes)) in [(0x1000u64, 1u64 << 56 | 7, 3u64), (0x9999, 5, 1), (0x3000, u64::MAX, 2)].into_iter().enumerate() {
            recs[i][2] = chunk;
            recs[i][3] = token;
            recs[i][4] = takes << 32; // +0x20 users (low half), +0x24 takes (high half)
            recs[i][7] = if i < 2 { at(i + 1) as u64 } else { 0 };
        }
        let chunk_of = |c: usize| (c % 0x1000 == 0).then_some(c / 0x1000);
        let got = super::walk(at(0), 16, &chunk_of);
        assert_eq!(got, vec![(1, at(0), 3, 1 << 56 | 7), (3, at(2), 2, u64::MAX)]);
        recs[2][7] = at(0) as u64;
        assert_eq!(super::walk(at(0), 7, &chunk_of).len(), 5, "a loop in the list ends at the limit");
    }

    /// (F32) The ring's chunk is the game's words, checked against the ring: 0x20000 bytes x 216
    /// is 4,096 records each over the 27 MiB ring; words that are not whole records, or whose
    /// count is not the ring, are refused (no ring, a stop: never a size of ours).
    #[test]
    fn the_ring_chunk_is_read_from_the_games_words() {
        let ring = 884_736 * super::RECORD;
        assert_eq!(super::chunk_of(0x20000, 216, ring), Ok(4096));
        assert!(super::chunk_of(0x20000, 108, ring).is_err(), "a count that is not the ring");
        assert!(super::chunk_of(0x20010, 216, ring).is_err());
        assert!(super::chunk_of(0, 216, ring).is_err());
    }

    /// (F32) With the game's 4,096-slot chunks every 128 KiB chunk start is its own game chunk, the
    /// odd ones too (with 8,192 they were "no ring chunk's start": run 40's 1,791, their
    /// retirements unread); a slot inside a chunk or outside the ring is none.
    #[test]
    fn every_128_kib_chunk_start_is_its_own_game_chunk() {
        let (a, b) = (1000, 1000 + 216 * 4096);
        for k in 0..216 {
            assert_eq!(super::chunk_at(a + k * 4096, a, b, 4096), Some(k));
        }
        assert_eq!(super::chunk_at(a + 4096 + 1, a, b, 4096), None, "inside chunk 1");
        assert_eq!(super::chunk_at(b, a, b, 4096), None, "past the ring");
        assert_eq!(super::chunk_at(a + 4096, a, b, 8192), None, "the old size: the odd chunk unread");
        assert_eq!(super::chunk_at(a, a, b, 0), None, "no chunk read yet");
    }

    /// (F32) The retired list walked over 216 chunks: every record's chunk named, in order, at the
    /// hook's limit (4 x the game's chunks).
    #[test]
    fn the_retired_list_walk_names_all_216_chunks() {
        let n = 216;
        let mut recs = vec![[0u64; 11]; n];
        let base = recs.as_mut_ptr() as usize;
        let at = |i: usize| base + i * 88;
        let ring = 0x24f7_0000usize;
        for i in 0..n {
            let k = (i * 7) % n; // retired in another order than the ring's
            recs[i][2] = (ring + k * 0x20000) as u64;
            recs[i][3] = 1 << 56 | (100 + i) as u64;
            recs[i][4] = 1 << 32;
            recs[i][7] = if i + 1 < n { at(i + 1) as u64 } else { 0 };
        }
        let chunk_of = |c: usize| c.checked_sub(ring).filter(|o| o % super::RECORD == 0).and_then(|o| super::chunk_at(o / super::RECORD, 0, n * 4096, 4096));
        let got = super::walk(at(0), 4 * n, &chunk_of);
        assert_eq!(got.len(), n, "every record");
        assert!(got.iter().enumerate().all(|(i, &(g, rec, takes, token))| g == (i * 7) % n && rec == at(i) && takes == 1 && token == 1 << 56 | (100 + i) as u64));
        let mut gs: Vec<usize> = got.iter().map(|x| x.0).collect();
        gs.sort();
        gs.dedup();
        assert_eq!(gs.len(), n, "216 distinct game chunks");
    }

    /// The records' pages are asked of Windows once, not at every read; an unreadable address is
    /// still refused.
    #[test]
    fn a_records_page_is_remembered_readable_after_its_first_check() {
        let rec = Box::new([0x5au8; 64]);
        let at = rec.as_ptr() as usize;
        let known = || super::PAGES.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(at >> 12)));
        assert_eq!(super::read::<u8>(at), Some(0x5a));
        assert!(known(), "the page is known readable after its first check");
        for k in 0..32 {
            assert_eq!(super::read::<u8>(at + k), Some(0x5a), "read from the known page");
        }
        assert_eq!(super::read::<u64>(8), None, "below 64 KiB: never readable");
        assert!(!super::PAGES.lock().unwrap().as_ref().unwrap().contains(&0), "an unreadable page is not kept");
    }
}
static NOT_RING: host::Counter = host::Counter::new("gfx: retired records whose chunk is no ring chunk's start (left alone)");

/// The facts of the raw twin behind game handle `game`, for the contract check (None: none).
pub(crate) fn twin_facts(game: usize) -> Option<[u32; FACT_WORDS]> {
    get()?.twin_facts(game)
}

/// The remainder of the raw twin behind game handle `game` (what a program reading the twin's
/// host slot adds), for the tests.
#[cfg(test)]
pub(crate) fn twin_remainder(game: usize) -> Option<u32> {
    let v = get()?;
    let s = v.slot_of(game)?;
    if flat::mode() == flat::FlatMode::On {
        let tid = v.slot_twin_id(s);
        if tid != 0 {
            if let Some(th) = flat::twin_host_slot(tid) {
                return REMAINDERS.get().map(|r| r.read_rem(th as usize));
            }
        }
    }
    let h = v.in_ring(s).or_else(|| v.map[s].load(Acquire).checked_sub(1))?;
    let th = v.twins[h as usize].load(Acquire).checked_sub(1)?;
    REMAINDERS.get().map(|r| r.read_rem(th as usize))
}

/// A view of gfx's own in a persistent host slot (lane D's heap-indexed programs read it): its
/// host slot. No resource for a ray-tracing structure's view (its address is in `d`).
pub(crate) fn own_view(res: Option<&ID3D12Resource>, d: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<u32> {
    let v = get()?;
    let dev = crate::device()?;
    let n = v.next.fetch_add(1, SeqCst);
    let cap = v.ring_base();
    if n >= cap {
        return host::stop!("gfx: more live views than the driver's 1,000,000 host slots hold (none made)", None);
    }
    let at = n as usize * v.incr;
    v.mark(n);
    unsafe {
        dev.CreateShaderResourceView(res, Some(d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + at });
        dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.host_cpu + at }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + at }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    Some(n)
}

impl Views {
    /// A raw unordered-access view of gfx's own in a host slot of its own (title memory by
    /// address, memdir.rs): over `res` from 4-byte element `first`, `n` of them; None: a null one.
    pub(crate) fn own_uav(&self, dev: &ID3D12Device, res: Option<(&ID3D12Resource, u64, u32)>) -> Option<u32> {
        let n = self.next.fetch_add(1, SeqCst);
        let cap = self.ring_base();
        if n >= cap {
            return host::stop!("gfx: more live views than the driver's 1,000,000 host slots hold (none made) ", None);
        }
        let (r, first, count) = res.map_or((None, 0, 0), |(r, f, c)| (Some(r), f, c));
        let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: count, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() } },
        };
        let at = n as usize * self.incr;
        self.mark(n);
        unsafe {
            dev.CreateUnorderedAccessView(r, None, Some(&d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + at });
            dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + at }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + at }, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
        Some(n)
    }
}

impl Views {
    /// Snapshot of unfolded ring geometry `(ring_lo_slot, ring_hi_slot, host_ring_base)` for tight
    /// slice-level `fill_holes` scans without per-slot `OnceLock` reads.
    #[inline]
    pub(crate) fn unfolded_ring_geom(&self) -> Option<(usize, usize, u32)> {
        let hi = self.ring_hi.load(Acquire);
        if hi == 0 {
            return None;
        }
        let base_p1 = self.ring_unfolded_base_plus1.load(Relaxed);
        (base_p1 != 0).then(|| (self.ring_lo.load(Relaxed), hi, base_p1 - 1))
    }
    /// Fast per-slot `(pending_id, holds_own)` check for `engine::fill_holes` given pre-resolved
    /// game slot `s` and optional `unfolded_ring_geom()`.
    #[inline]
    pub(crate) fn slot_hole_check(&self, s: usize, unfolded: Option<(usize, usize, u32)>) -> (u32, bool) {
        let pid = if self.slot_kept[s].load(Acquire) != KEPT_NONE { self.slot_pending_id(s) } else { 0 };
        match unfolded {
            Some((a, b, host_base)) if s >= a && s < b => {
                // Unfolded ring: host slot `h` belongs exclusively to game slot `s` forever.
                let h = host_base + (s - a) as u32;
                (pid, self.was_written(h))
            }
            Some(_) => {
                // Persistent slot: `map[s]` is assigned permanently to `s` once allocated.
                let own = self.map[s].load(Acquire).checked_sub(1).is_some_and(|h| self.was_written(h));
                (pid, own)
            }
            None => {
                let h = self.in_ring(s).or_else(|| self.map[s].load(Acquire).checked_sub(1));
                let own = h.is_some_and(|h| self.was_written(h) && self.by_when[h as usize].0.load(Relaxed) == s as u32 + 1);
                (pid, own)
            }
        }
    }
    /// Fast block-level check for a contiguous unfolded ring range `[s_start, s_start + count)`:
    /// returns `true` iff every slot in the range is already written (`own`) and keeps no view
    /// that is due (`pending_id == 0`, or `pending::needs_check` of it false): the slots
    /// `fill_holes` would do nothing at. A kept view that needs no remake leaves its range clean.
    #[inline]
    pub(crate) fn ring_range_clean(&self, s_start: usize, count: usize, a: usize, b: usize, host_base: u32) -> bool {
        if count == 0 {
            return true;
        }
        let Some(s_end) = s_start.checked_add(count) else { return false };
        if s_start < a || s_end > b {
            return false;
        }
        // Each 64-slot block's stamp: checked at this epoch, no slot of it due. The epoch is read
        // before any byte, so a home change after this read leaves a stamp of an older epoch.
        let stamp = crate::pending::due_epoch() & KEPT_STAMP;
        let mut s = s_start;
        while s < s_end {
            let blk = s >> 6;
            let st = self.slot_kept_blocks[blk].load(Acquire);
            if (stamp == 0 || st & KEPT_STAMP != stamp) && !self.block_clean_slow(blk, st, stamp, s_start, s_end) {
                return false;
            }
            s = (blk + 1) << 6;
        }
        // Check `written` bitmap word-by-word.
        let mut h = (host_base as usize) + (s_start - a);
        let h_end = h + count;
        while h < h_end {
            let bit_off = h & 63;
            let take = (64 - bit_off).min(h_end - h);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit_off };
            if (self.written[h >> 6].load(Relaxed) & mask) != mask {
                return false;
            }
            h += take;
        }
        true
    }
    /// Block `blk` has no stamp of this epoch (`st`: its word as read): every slot of it is
    /// looked at. A slot is due when its byte says so, or when it keeps a view whose
    /// `pending::needs_check` is true by now (its texture's home changed after the store: the
    /// byte is made `KEPT_DUE`). With none due, the block takes `stamp`, unless a due view was
    /// stored into it since `st` was read (the compare fails on the invalidation count).
    /// Returns whether no slot of the block inside `[from, to)` is due.
    #[cold]
    fn block_clean_slow(&self, blk: usize, st: u64, stamp: u64, from: usize, to: usize) -> bool {
        let (lo, hi) = (blk << 6, ((blk + 1) << 6).min(self.slots));
        let (mut block_due, mut range_due) = (false, false);
        for j in lo..hi {
            let due = match self.slot_kept[j].load(Acquire) {
                KEPT_NONE => false,
                KEPT_CLEAN => {
                    let due = crate::pending::needs_check(crate::engine::slot_pending_id(j));
                    if due {
                        self.slot_kept[j].store(KEPT_DUE, Release);
                    }
                    due
                }
                _ => true,
            };
            if due {
                block_due = true;
                range_due |= j >= from && j < to;
            }
        }
        if !block_due && stamp != 0 {
            let _ = self.slot_kept_blocks[blk].compare_exchange(st, st & !KEPT_STAMP | stamp, AcqRel, Relaxed);
        }
        !range_due
    }
    /// Tests: slot `s`'s kept byte and its block's stamp half.
    #[cfg(test)]
    pub(crate) fn test_kept(&self, s: usize) -> (u8, u64) {
        (self.slot_kept[s].load(Acquire), self.slot_kept_blocks[s >> 6].load(Acquire) & KEPT_STAMP)
    }
    /// Tests: what `ring_range_clean` must answer, slot by slot from `SlotShadow::pending_id` and the written
    /// bits alone (no byte, no stamp).
    #[cfg(test)]
    pub(crate) fn test_range_clean_by_slot(&self, s_start: usize, count: usize, a: usize, host_base: u32) -> bool {
        (s_start..s_start + count).all(|s| !crate::pending::needs_check(crate::engine::slot_pending_id(s)) && self.was_written(host_base + (s - a) as u32))
    }
    /// Number of game slots in the view table.
    #[inline]
    pub(crate) fn slots_len(&self) -> usize {
        self.slots
    }
    /// Whether the host slot behind game handle `game` holds that slot's own view (None: not in
    /// the table). Gives no slot a host slot.
    pub(crate) fn holds_own(&self, game: usize) -> Option<bool> {
        let s = self.slot_of(game)?;
        if let Some(h) = self.in_ring(s) {
            if !cfg!(debug_assertions) && !RING_FOLDED.load(Relaxed) {
                return Some(self.was_written(h));
            }
            return Some(self.was_written(h) && self.by_when[h as usize].0.load(Relaxed) == s as u32 + 1);
        }
        // Persistent slots never fold with other game slots and may share an immutable COW host
        // slot via refcounting (`VICTORY_DESC_ALIAS`), so `map[s]` + `written` is authoritative.
        Some(self.map[s].load(Acquire).checked_sub(1).is_some_and(|h| self.was_written(h)))
    }
}

/// Deferred flat view metadata recorded by a CBV/SRV/UAV view maker before [`ViewWrite::Drop`]
/// publishes the descriptor atomically.
#[derive(Clone, Copy)]
struct PendingMeta {
    rem: u32,
    facts: [u32; FACT_WORDS],
    va: u64,
    twin_id: u32,
}

enum WriteTarget {
    Ring { v: &'static Views, s: usize, dhs: u32 },
    PersistentCow { v: &'static Views, s: usize, new_hs: u32 },
    PersistentShadow { v: &'static Views, s: usize, new_hs: u32 },
    PersistentPlain { v: &'static Views, s: usize, hs: u32 },
    CpuHeapCow { v: &'static Views, rec: &'static flat::FlatRecord, new_hs: u32 },
    CpuHeapShadow { v: &'static Views, real_cpu: usize, rec: &'static flat::FlatRecord, new_hs: u32 },
    CpuHeapPlain { real_cpu: usize, rec: &'static flat::FlatRecord },
    Outside,
}

/// Unified destination acquisition and atomic COW publish guard for the five CBV/SRV/UAV view
/// makers (`dev_create_cbv/srv/uav`, `dev_view_at`, `dev_uav_at`).
pub(crate) struct ViewWrite {
    game: usize,
    target: WriteTarget,
    meta: Option<PendingMeta>,
}

impl ViewWrite {
    /// Acquire the destination CPU descriptor handle for CBV/SRV/UAV creation at game handle `game`.
    /// When `forget_prior` is true (`FlatMode::On`), fuses `pending::forget(game)` and
    /// `o3::forget_view(game)` into the same single `slot_of` / `heap_lookup` + `SlotShadow` /
    /// `FlatRecord` cacheline touch (zero redundant handle lookups and zero bloom-filter probes).
    /// When `VICTORY_DESC_ALIAS=on`, persistent table slots and CPU-only CBV/SRV/UAV heap slots
    /// allocate a fresh immutable shader-visible host slot so the view maker writes straight into
    /// `Views::host` with zero subsequent `CopyDescriptorsSimple` on alias copies.
    #[inline]
    pub(crate) fn begin_for_write(game: usize, forget_prior: bool) -> Self {
        let cow = cow_active();
        let mode = if cow { desc_alias_mode() } else { DescAliasMode::Off };
        if let Some(v) = get() {
            if let Some(s) = v.slot_of(game) {
                if forget_prior {
                    let (pid_cleared, was_o3) = crate::engine::clear_slot_for_write(s);
                    if pid_cleared {
                        v.set_slot_kept(s, 0);
                    }
                    if was_o3 {
                        let t_o3 = crate::descdiag::forget_view_begin();
                        crate::o3::forget_view_known(game, true);
                        crate::descdiag::forget_view_end(t_o3);
                    }
                }
                if let Some(dhs) = v.in_ring(s) {
                    return Self { game, target: WriteTarget::Ring { v, s, dhs }, meta: None };
                }
                if cow {
                    if let Some(new_hs) = v.take_slot_for_cow() {
                        let target = if mode == DescAliasMode::On {
                            WriteTarget::PersistentCow { v, s, new_hs }
                        } else {
                            WriteTarget::PersistentShadow { v, s, new_hs }
                        };
                        return Self { game, target, meta: None };
                    }
                    DESC_ALIAS_FALLBACKS.hit();
                }
                let hs = v.host_slot(s);
                return Self { game, target: WriteTarget::PersistentPlain { v, s, hs }, meta: None };
            }
        }
        if let Some((real_cpu, rec, is_cbv_srv_uav)) = crate::heap_lookup_typed(game) {
            if forget_prior {
                rec.set_pending_id(0);
                if rec.o3_tracked() {
                    let t_o3 = crate::descdiag::forget_view_begin();
                    crate::o3::forget_view_known(game, true);
                    crate::descdiag::forget_view_end(t_o3);
                }
            }
            if cow && is_cbv_srv_uav {
                if let Some(v) = get() {
                    if let Some(new_hs) = v.take_slot_for_cow() {
                        let target = if mode == DescAliasMode::On {
                            WriteTarget::CpuHeapCow { v, rec, new_hs }
                        } else {
                            WriteTarget::CpuHeapShadow { v, real_cpu, rec, new_hs }
                        };
                        return Self { game, target, meta: None };
                    }
                    DESC_ALIAS_FALLBACKS.hit();
                }
            }
            return Self { game, target: WriteTarget::CpuHeapPlain { real_cpu, rec }, meta: None };
        }
        if forget_prior {
            crate::pending::forget(game);
            let t_o3 = crate::descdiag::forget_view_begin();
            crate::o3::forget_view(game);
            crate::descdiag::forget_view_end(t_o3);
        }
        if host::go_on("gfx: a descriptor handle outside our heaps and the game's view table (the view or its use left out)") {
            host::log!("gfx: descriptor handle {game:#x} is in none of our heaps");
        }
        Self { game, target: WriteTarget::Outside, meta: None }
    }

    /// Destination `D3D12_CPU_DESCRIPTOR_HANDLE` to pass to `viewcache::*`.
    #[inline]
    pub(crate) fn dest(&self) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let ptr = match self.target {
            WriteTarget::Ring { v, dhs, .. } => v.mirror_cpu + dhs as usize * v.incr,
            WriteTarget::PersistentCow { v, new_hs, .. } | WriteTarget::CpuHeapCow { v, new_hs, .. } => {
                v.host_cpu + new_hs as usize * v.incr
            }
            WriteTarget::PersistentShadow { v, new_hs, .. } => v.mirror_cpu + new_hs as usize * v.incr,
            WriteTarget::PersistentPlain { v, hs, .. } => v.mirror_cpu + hs as usize * v.incr,
            WriteTarget::CpuHeapShadow { real_cpu, .. } | WriteTarget::CpuHeapPlain { real_cpu, .. } => real_cpu,
            WriteTarget::Outside => return None,
        };
        Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
    }

    /// Whether `game` resides in one of the game's ordinary CPU-only heaps (no re-lookup needed).
    #[inline]
    pub(crate) fn is_cpu_heap(&self) -> bool {
        matches!(
            self.target,
            WriteTarget::CpuHeapCow { .. } | WriteTarget::CpuHeapShadow { .. } | WriteTarget::CpuHeapPlain { .. }
        )
    }

    /// Record fused flat metadata to be published atomically when this guard drops. Returns
    /// `false` in `FlatMode::Off`/`Shadow` or for `Outside` handles so callers can run legacy setters.
    #[inline]
    pub(crate) fn set_meta(&mut self, rem: u32, facts: [u32; FACT_WORDS], va: u64, twin_id: u32) -> bool {
        if flat::mode() != flat::FlatMode::On || matches!(self.target, WriteTarget::Outside) {
            return false;
        }
        self.meta = Some(PendingMeta { rem, facts, va, twin_id });
        true
    }
}

impl Drop for ViewWrite {
    fn drop(&mut self) {
        let eng = crate::engine::on();
        let rems = REMAINDERS.get();
        let keep_facts = rems.is_none_or(Remainders::has_facts_shadow);
        match self.target {
            WriteTarget::PersistentCow { v, s, new_hs } | WriteTarget::PersistentShadow { v, s, new_hs } => {
                let m = self.meta.unwrap_or(PendingMeta { rem: 0, facts: [0; FACT_WORDS], va: 0, twin_id: 0 });
                let is_shadow = matches!(self.target, WriteTarget::PersistentShadow { .. });
                if is_shadow {
                    let h = new_hs as usize * v.incr;
                    let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.host_cpu + h };
                    let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + h };
                    unsafe { v.dev.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
                }
                if let Some(r) = rems {
                    r.write_rem(new_hs as usize, m.rem);
                    if keep_facts {
                        r.write_facts(new_hs as usize, m.facts);
                    }
                }
                v.mark(new_hs);
                let bw = &v.by_when[new_hs as usize];
                bw.0.store(s as u32 + 1, Relaxed);
                bw.1.store(host::meter::presents() as u32 + 1, Relaxed);
                let tid = m.twin_id & flat::TWIN_ID_MASK;
                let st_on = shared_twin_mode() == SharedTwinMode::On;
                let twin = if st_on {
                    v.resolve_shared_twin_fast(&v.dev, tid, m.va).or_else(|| {
                        if tid != 0 {
                            v.twin(&v.dev, self.game, new_hs, s, Some(tid), Some(m.va), None)
                        } else {
                            None
                        }
                    })
                } else {
                    if crate::engine::raw_twins() {
                        crate::engine::set_slot_twin_id(s, tid);
                    }
                    v.twin(&v.dev, self.game, new_hs, s, Some(tid), Some(m.va), None)
                };
                let stride = crate::engine::encode_stride_word(&m.facts);
                let store_tid = if crate::engine::raw_twins() { tid } else { 0 };
                let cached_tw = if st_on && store_tid != 0 { twin.map_or(0, |t| t + 1) } else { 0 };
                let _ = crate::engine::write_persistent_slot_fused(
                    s,
                    new_hs,
                    twin,
                    stride,
                    if eng { m.va } else { 0 },
                    store_tid,
                    cached_tw,
                    None,
                );
                if truth::on() {
                    truth::made_with(self.game, m.va, m.facts);
                    let pub_twin = (!st_on).then_some(twin).flatten();
                    truth::published(self.game, new_hs, pub_twin);
                }
                if v.slot_ptr != 0 {
                    unsafe { *(v.slot_ptr as *mut u32).add(s) = new_hs };
                }
                let prev = v.map[s].swap(new_hs + 1, AcqRel);
                if prev == 0 {
                    PERSISTENT.hit();
                    host::meter::count("gfx: game view slots outside the known ring given a host slot", 1, false);
                } else {
                    v.release_cow_slot(prev - 1);
                }
                crate::descdiag::commit_made_view_id(self.game);
            }
            WriteTarget::CpuHeapCow { v, rec, new_hs } => {
                let m = self.meta.unwrap_or(PendingMeta { rem: 0, facts: [0; FACT_WORDS], va: 0, twin_id: 0 });
                if let Some(r) = rems {
                    r.write_rem(new_hs as usize, m.rem);
                    if keep_facts {
                        r.write_facts(new_hs as usize, m.facts);
                    }
                }
                v.mark(new_hs);
                if truth::on() {
                    truth::made_with(self.game, m.va, m.facts);
                    truth::published(self.game, new_hs, None);
                }
                let va = if eng { m.va } else { 0 };
                let prev = if keep_facts {
                    rec.write_copy_with_host(m.rem, m.facts, va, m.twin_id, new_hs + 1, 0)
                } else {
                    let stride = crate::engine::encode_stride_word(&m.facts);
                    rec.write_copy_with_host_compact(m.rem, stride, va, m.twin_id, new_hs + 1, 0)
                };
                if prev != 0 {
                    v.release_cow_slot(prev - 1);
                }
                crate::descdiag::commit_made_view_id(self.game);
            }
            WriteTarget::CpuHeapShadow { v, real_cpu, rec, new_hs } => {
                let m = self.meta.unwrap_or(PendingMeta { rem: 0, facts: [0; FACT_WORDS], va: 0, twin_id: 0 });
                let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.host_cpu + new_hs as usize * v.incr };
                let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: real_cpu };
                unsafe { v.dev.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
                if let Some(r) = rems {
                    r.write_rem(new_hs as usize, m.rem);
                    if keep_facts {
                        r.write_facts(new_hs as usize, m.facts);
                    }
                }
                v.mark(new_hs);
                let bw = &v.by_when[new_hs as usize];
                bw.0.store(0, Relaxed);
                bw.1.store(host::meter::presents() as u32 + 1, Relaxed);
                if truth::on() {
                    truth::copy_host_view(new_hs, self.game);
                    truth::made_with(self.game, m.va, m.facts);
                    truth::published(self.game, new_hs, None);
                }
                let va = if eng { m.va } else { 0 };
                let prev = if keep_facts {
                    rec.write_copy_with_host(m.rem, m.facts, va, m.twin_id, new_hs + 1, 0)
                } else {
                    let stride = crate::engine::encode_stride_word(&m.facts);
                    rec.write_copy_with_host_compact(m.rem, stride, va, m.twin_id, new_hs + 1, 0)
                };
                if prev != 0 {
                    v.release_cow_slot(prev - 1);
                }
                crate::descdiag::commit_made_view_id(self.game);
            }
            WriteTarget::Ring { v, s, dhs } | WriteTarget::PersistentPlain { v, s, hs: dhs } => {
                if let Some(m) = self.meta {
                    if let Some(r) = rems {
                        r.write_rem(dhs as usize, m.rem);
                        crate::engine::slot_facts(s, &m.facts);
                        r.write_facts(dhs as usize, m.facts);
                    } else {
                        crate::engine::slot_facts(s, &m.facts);
                    }
                    if eng {
                        crate::engine::slot_address(s, m.va);
                    }
                    let tid = m.twin_id & flat::TWIN_ID_MASK;
                    if crate::engine::raw_twins() {
                        crate::engine::set_slot_twin_id(s, tid);
                    }
                    crate::descdiag::commit_made_view_id(self.game);
                    truth::made_with(self.game, m.va, m.facts);
                    let _ = v.publish_resolved_with_twin(&v.dev, self.game, s, dhs, tid, m.va, None, None);
                } else {
                    crate::descdiag::commit_made_view_id(self.game);
                    truth::made(self.game);
                    v.publish_resolved(&v.dev, self.game, s, dhs);
                }
            }
            WriteTarget::CpuHeapPlain { rec, .. } => {
                if let Some(m) = self.meta {
                    let va = if eng { m.va } else { 0 };
                    let prev = if keep_facts {
                        rec.write_copy_with_host(m.rem, m.facts, va, m.twin_id, 0, 0)
                    } else {
                        let stride = crate::engine::encode_stride_word(&m.facts);
                        rec.write_copy_with_host_compact(m.rem, stride, va, m.twin_id, 0, 0)
                    };
                    if prev != 0 {
                        if let Some(v) = get() {
                            v.release_cow_slot(prev - 1);
                        }
                    }
                    crate::descdiag::commit_made_view_id(self.game);
                    truth::made_with(self.game, m.va, m.facts);
                } else {
                    crate::descdiag::commit_made_view_id(self.game);
                    truth::made(self.game);
                }
            }
            WriteTarget::Outside => {
                crate::descdiag::commit_made_view_id(self.game);
                truth::made(self.game);
            }
        }
    }
}

/// The table at game handle `base`: its first `n` entries (at most 32) that hold a view of their
/// own, each with the present it was written at, and the present now. Which entries the game laid
/// out at this address and in which lap: a run of entries written this present is the table the
/// game filled; entries from older presents are an earlier lap's.
pub(crate) fn table_laps(base: usize, n: u32) -> String {
    let Some(v) = get() else { return String::new() };
    let mut s = String::new();
    for i in 0..n.min(32) as usize {
        let game = base + i * RECORD;
        if v.holds_own(game) != Some(true) {
            continue;
        }
        let Some(h) = v.slot_of(game).and_then(|g| v.in_ring(g).or_else(|| v.map[g].load(Acquire).checked_sub(1))) else { continue };
        let w = v.by_when[h as usize].1.load(Relaxed);
        s += &format!("{}{i}@{}", if s.is_empty() { "" } else { " " }, w.saturating_sub(1));
    }
    format!("entries with a view of their own (entry@present written): [{s}], present now {}", host::meter::presents())
}

/// Whether game handle `game` holds a view of its own: written by gfx and not since taken by
/// another game slot sharing its host slot (None: not in the view table).
pub(crate) fn holds_own(game: usize) -> Option<bool> {
    get()?.holds_own(game)
}

pub(crate) static NULLS_FILLED: host::Counter = host::Counter::new("gfx: table entries a program reads given a null view (never written, or their host slot another slot's)");

/// A null view at game handle `game` of what the program reads there (a raw buffer, or a texture
/// of view dimension `dim`; `uav` an unordered one): a hole in a table reads zeros, never a stale
/// or never-made descriptor.
pub(crate) fn fill_null(dev: &ID3D12Device, game: usize, uav: bool, dim: u32) {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let Some(v) = get() else { return };
    let Some(s) = v.slot_of(game) else { return };
    let write_null = |h: D3D12_CPU_DESCRIPTOR_HANDLE| unsafe {
        if uav {
            let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, ..Default::default() };
            if (2..=10).contains(&dim) {
                // Cube views are arrays of slices to an unordered view.
                d.ViewDimension = D3D12_UAV_DIMENSION(if dim >= 9 { 5 } else { dim as i32 });
                d.Format = DXGI_FORMAT_R32_FLOAT;
                *(&mut d.Anonymous as *mut _ as *mut [u32; 4]) = [0, 0, 1, 0];
            } else {
                d.Anonymous.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            }
            dev.CreateUnorderedAccessView(None, None, Some(&d), h);
        } else {
            let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
            if (2..=10).contains(&dim) {
                d.ViewDimension = D3D12_SRV_DIMENSION(dim as i32);
                d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                // Every texture form's first words: most detailed mip 0, one level, slice 0, one.
                *(&mut d.Anonymous as *mut _ as *mut [u32; 4]) = [0, 1, 0, 1];
            } else {
                d.Anonymous.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            }
            dev.CreateShaderResourceView(None, Some(&d), h);
        }
    };
    NULLS_FILLED.hit();
    set_twin(game, None);
    if !v.is_ring_slot(s) && cow_active() {
        if let Some(new_hs) = v.take_slot_for_cow() {
            let off = new_hs as usize * v.incr;
            if desc_alias_mode() == DescAliasMode::On {
                write_null(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.host_cpu + off });
            } else {
                let mir = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + off };
                write_null(mir);
                unsafe {
                    dev.CopyDescriptorsSimple(
                        1,
                        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.host_cpu + off },
                        mir,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
            if let Some(r) = REMAINDERS.get() {
                r.write_rem(new_hs as usize, 0);
                if r.has_facts_shadow() {
                    r.write_facts(new_hs as usize, [0; FACT_WORDS]);
                }
            }
            v.mark(new_hs);
            v.by_when[new_hs as usize].0.store(s as u32 + 1, Relaxed);
            v.by_when[new_hs as usize].1.store(host::meter::presents() as u32 + 1, Relaxed);
            crate::engine::slot_facts(s, &[0; FACT_WORDS]);
            crate::engine::slot_address(s, 0);
            truth::own(new_hs);
            if v.slot_ptr != 0 {
                unsafe { *(v.slot_ptr as *mut u32).add(s) = new_hs };
            }
            let prev = v.map[s].swap(new_hs + 1, AcqRel);
            crate::engine::slot_mapped(s, new_hs, None);
            if prev == 0 {
                PERSISTENT.hit();
                host::meter::count("gfx: game view slots outside the known ring given a host slot", 1, false);
            } else {
                v.release_cow_slot(prev - 1);
            }
            set_owner(game, 0, dim);
            crate::texdump::clear(game);
            return;
        }
        DESC_ALIAS_FALLBACKS.hit();
    }
    let hs = v.host_slot(s);
    write_null(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + hs as usize * v.incr });
    v.publish_resolved(dev, game, s, hs);
    truth::own(hs);
    if let Some(r) = REMAINDERS.get() {
        r.write_rem(hs as usize, 0);
        r.write_facts(hs as usize, [0; FACT_WORDS]);
    }
    crate::engine::slot_facts(s, &[0; FACT_WORDS]);
    set_address(game, 0);
    set_owner(game, 0, dim);
    crate::texdump::clear(game);
}

/// The slot table's GPU address, for the root SRV at t2.
pub(crate) fn slot_table_va() -> Option<u64> {
    get()?.slot_table.as_ref().map(|t| unsafe { t.GetGPUVirtualAddress() })
}

/// The host slot behind a game slot, for the converted shaders' remap (lane D).
pub fn host_slot_of(game_slot: usize) -> Option<u32> {
    let v = get()?;
    (game_slot < v.slots).then(|| v.host_slot(game_slot))
}

/// One 32-byte descriptor copy the game makes inline (its six copy sites, patched by `host` to
/// call this): game CPU address `dst` takes the view at game CPU address `src`.
///
/// # Safety
/// Both are addresses inside the game's view table.
pub unsafe extern "system" fn copy_descriptor(dst: usize, src: usize) {
    let _ours = crate::ours_sampled(120, "copy_descriptor");
    let desc_outer = crate::descdiag::enter_copy(false);
    copy_descriptor_with_guard(dst, src, desc_outer);
}

/// Fused single-pass CBV/SRV/UAV descriptor copy callable from `dev_copy_descriptors_simple`
/// without double-metering `ours_sampled`.
#[inline]
pub(crate) fn copy_descriptor_fused(dst: usize, src: usize) {
    let desc_outer = crate::descdiag::enter_copy(false);
    copy_descriptor_with_guard(dst, src, desc_outer);
}

/// Handle a `cpu_heap -> cpu_heap` CBV/SRV/UAV copy in `dev_copy_descriptors_simple`.
/// Returns `true` when COW refcount-aliasing handled the copy without `CopyDescriptorsSimple`;
/// returns `false` when the caller should execute `CopyDescriptorsSimple` (clearing any stale
/// `host_slot` on `dst` first).
pub(crate) fn copy_cpu_heap_cbv_srv_uav(dst: usize, src: usize) -> bool {
    if !cow_active() {
        return false;
    }
    let Some(v) = get() else { return false };
    let (Some((_, dst_rec)), Some((_, src_rec))) = (crate::heap_lookup(dst), crate::heap_lookup(src)) else {
        return false;
    };
    let keep_facts = REMAINDERS.get().is_none_or(Remainders::has_facts_shadow);
    if alias_on() {
        for _ in 0..4 {
            let snap = src_rec.read();
            let Some(shs) = snap.host_slot.checked_sub(1).filter(|&h| v.was_written(h)) else {
                break;
            };
            if v.try_retain_slot(shs) {
                let src_o3 = src_rec.o3_tracked();
                let dst_o3 = dst_rec.o3_tracked();
                dst_rec.set_pending_id(snap.pending_id);
                if snap.twin_id != 0 {
                    flat::touch_twin(snap.twin_id);
                }
                let prev = if keep_facts {
                    dst_rec.write_copy_with_host(snap.rem, snap.facts, snap.va, snap.twin_id, shs + 1, snap.twin_hs)
                } else {
                    dst_rec.write_copy_with_host_compact(snap.rem, snap.facts[0], snap.va, snap.twin_id, shs + 1, snap.twin_hs)
                };
                if prev != 0 {
                    v.release_cow_slot(prev - 1);
                }
                crate::o3::carry_view_known(dst, src, src_o3, dst_o3);
                truth::copied_tag_only(dst, src);
                carry_owner(dst, src);
                crate::texdump::copied(dst, src);
                crate::descdiag::d5_carry_only(dst, src);
                DESC_ALIAS_RETAIN_HITS.hit();
                return true;
            }
        }
    }
    let prev = dst_rec.swap_host_slot(0);
    if prev != 0 {
        v.release_cow_slot(prev - 1);
    }
    false
}

/// Helper: publish an aliased `{persistent, cpu_heap} -> ring` copy into ring slot `ds` with zero
/// `CopyDescriptorsSimple(1)`, zero `REMAINDERS` writes, and one 32-byte `SlotShadow` touch.
#[inline]
#[allow(clippy::too_many_arguments)]
fn alias_copy_to_ring(
    v: &Views,
    dev: &ID3D12Device,
    dst: usize,
    src: usize,
    ds: usize,
    dhs: u32,
    shs: u32,
    src_tid: u32,
    src_cached_tw: u32,
    src_pid: u32,
    src_va: u64,
    src_stride: u32,
    src_facts: [u32; FACT_WORDS],
    src_o3: bool,
    keep_facts: bool,
    src_persistent: Option<(usize, u32)>,
    src_rec: Option<&flat::FlatRecord>,
) {
    let diag = crate::descdiag::on();
    let sample = diag && crate::descdiag::sampling_copy_parts();
    if diag {
        crate::descdiag::count_part_call(crate::descdiag::Part::PublishNoTwin);
        crate::descdiag::count_part_call(crate::descdiag::Part::ViewsTwin);
    }
    let t_pub0 = sample.then(host::frames::qpc);
    v.chunk_written(ds);
    v.mark(dhs);
    if cfg!(debug_assertions) || RING_FOLDED.load(Relaxed) {
        let bw = &v.by_when[dhs as usize];
        let want_by = ds as u32 + 1;
        if bw.0.load(Relaxed) != want_by {
            bw.0.store(want_by, Relaxed);
        }
        let want_when = host::meter::presents() as u32 + 1;
        if bw.1.load(Relaxed) != want_when {
            bw.1.store(want_when, Relaxed);
        }
    }
    let t_tw0 = sample.then(host::frames::qpc);
    let twin = if shared_twin_mode() == SharedTwinMode::On {
        if src_tid == 0 {
            None
        } else if src_cached_tw != 0 {
            SHARED_TWIN_HITS.hit();
            Some(src_cached_tw - 1)
        } else {
            match v.resolve_shared_twin_fast(dev, src_tid, src_va) {
                Some(th) => {
                    if let Some(rec) = src_rec {
                        rec.try_cache_twin_hs(src_tid, th);
                    } else if let Some((ss, _)) = src_persistent {
                        crate::engine::cache_slot_twin_hs(ss, src_tid, th);
                    }
                    Some(th)
                }
                None => v.twin(dev, dst, dhs, ds, Some(src_tid), Some(src_va), src_persistent),
            }
        }
    } else {
        v.twin(dev, dst, dhs, ds, Some(src_tid), Some(src_va), src_persistent)
    };
    let t_tw1 = sample.then(host::frames::qpc);
    let stride_w = if keep_facts { crate::engine::encode_stride_word(&src_facts) } else { src_stride };
                let (pid_changed, dst_o3) = crate::engine::write_ring_slot_fused(ds, shs, twin, stride_w, src_va, src_tid, src_pid);
    if pid_changed {
        v.set_slot_kept(ds, src_pid);
    }
    if (src_o3 | dst_o3) && !mem::o3::skip_ring_views() {
        let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
        crate::o3::carry_view_known(dst, src, src_o3, dst_o3);
        crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);
    }
    truth::copied_tag_only(dst, src);
    if let (Some(p0), Some(tw0), Some(tw1)) = (t_pub0, t_tw0, t_tw1) {
        let p1 = host::frames::qpc();
        let twin_dt = tw1.saturating_sub(tw0);
        let pub_dt = tw0.saturating_sub(p0).saturating_add(p1.saturating_sub(tw1));
        crate::descdiag::record_sampled_ticks(crate::descdiag::Part::ViewsTwin, twin_dt);
        crate::descdiag::record_sampled_ticks(crate::descdiag::Part::PublishNoTwin, pub_dt);
    }
    carry_owner(dst, src);
    crate::texdump::copied(dst, src);
}

#[inline]
fn finish_copy_diag(
    v: &Views,
    dst: usize,
    src: usize,
    dst_res: Option<(usize, u32)>,
    src_res: Option<(usize, u32)>,
    desc_outer: crate::descdiag::CopyOuterGuard,
) {
    // Stop CopyWhole timer BEFORE post-copy D2/D5 bookkeeping so D5 never inflates D1.
    desc_outer.finish();
    if crate::descdiag::on() {
        let kind = |res: Option<(usize, u32)>| match res {
            Some((s, _)) if v.is_ring_slot(s) => crate::descdiag::EndpointKind::Ring,
            Some(_) => crate::descdiag::EndpointKind::Persistent,
            None => crate::descdiag::EndpointKind::CpuHeap,
        };
        crate::descdiag::count_copy_endpoints(kind(src_res), kind(dst_res));
        crate::descdiag::d5_note_copy(dst, dst_res.map(|(_, h)| h), src, src_res.map(|(_, h)| h));
    }
}

#[inline]
fn copy_descriptor_with_guard(dst: usize, src: usize, desc_outer: crate::descdiag::CopyOuterGuard) {
    let Some(v) = get() else { return host::stop!("gfx: a descriptor copy before the view table exists (left out)", ()) };
    let dev = &v.dev;
    let dst_slot = v.slot_of(dst);
    let src_slot = v.slot_of(src);
    let dst_heap = if dst_slot.is_none() {
        let t0 = crate::descdiag::in_heaps_begin();
        let h = crate::heap_lookup(dst);
        crate::descdiag::in_heaps_end(t0);
        h
    } else {
        None
    };
    let src_heap = if src_slot.is_none() {
        let t0 = crate::descdiag::in_heaps_begin();
        let h = crate::heap_lookup(src);
        crate::descdiag::in_heaps_end(t0);
        h
    } else {
        None
    };
    if (dst_slot.is_none() && dst_heap.is_none()) || (src_slot.is_none() && src_heap.is_none()) {
        host::log!("gfx: descriptor copy {src:#x} -> {dst:#x} outside the view table");
        return host::stop!("gfx: a descriptor copy outside the view table (left out)", ());
    }

    let rems = REMAINDERS.get();
    let eng = crate::engine::on();
    let flat_on = flat::mode() == flat::FlatMode::On;
    let keep_facts = rems.is_none_or(Remainders::has_facts_shadow);
    let src_is_ring = src_slot.is_some_and(|ss| v.is_ring_slot(ss));
    if src_is_ring {
        RING_COPY_SRC_HITS.hit();
    }

    // Phase 2C (`VICTORY_DESC_ALIAS=on`): zero-`CopyDescriptorsSimple` COW slot aliasing across
    // all `{persistent, cpu_heap} -> {ring, persistent, cpu_heap}` copy paths.
    if alias_on() {
        let dst_ring_hs = dst_slot.and_then(|ds| v.in_ring(ds).map(|dhs| (ds, dhs)));

        if let (Some((ds, dhs)), false) = (dst_ring_hs, src_is_ring) {
            match (src_slot, src_heap) {
                (Some(ss), _) => {
                    if let Some(shs) = v.map[ss].load(Acquire).checked_sub(1).filter(|&h| v.was_written(h)) {
                        let (src_stride, src_va, src_tid, src_pid, src_cached_tw, src_o3) = crate::engine::read_slot_copy_meta(ss);
                        let src_facts = if keep_facts {
                            rems.map_or([0; FACT_WORDS], |r| r.read_facts(shs as usize))
                        } else {
                            [0; FACT_WORDS]
                        };
                        alias_copy_to_ring(
                            v, dev, dst, src, ds, dhs, shs, src_tid, src_cached_tw, src_pid, src_va, src_stride, src_facts,
                            src_o3, keep_facts, Some((ss, shs)), None,
                        );
                        DESC_ALIAS_PERSISTENT_HITS.hit();
                        finish_copy_diag(v, dst, src, Some((ds, dhs)), Some((ss, shs)), desc_outer);
                        return;
                    }
                }
                (None, Some((_, src_rec))) => {
                    let t_sr = crate::descdiag::copy_sub_begin(crate::descdiag::Part::SideRead);
                    if !keep_facts {
                        let (hs_enc, src_cached_tw, src_va, src_tid, src_pid, src_stride, src_o3) = src_rec.read_alias_compact();
                        crate::descdiag::copy_sub_end(crate::descdiag::Part::SideRead, t_sr);
                        if let Some(shs) = hs_enc.checked_sub(1).filter(|&h| v.was_written(h)) {
                            alias_copy_to_ring(
                                v, dev, dst, src, ds, dhs, shs, src_tid, src_cached_tw, src_pid, src_va, src_stride,
                                [0; FACT_WORDS], src_o3, false, None, Some(src_rec),
                            );
                            DESC_ALIAS_HEAP_HITS.hit();
                            finish_copy_diag(v, dst, src, Some((ds, dhs)), None, desc_outer);
                            return;
                        }
                    } else {
                        let snap = src_rec.read();
                        let src_o3 = src_rec.o3_tracked();
                        crate::descdiag::copy_sub_end(crate::descdiag::Part::SideRead, t_sr);
                        if let Some(shs) = snap.host_slot.checked_sub(1).filter(|&h| v.was_written(h)) {
                            alias_copy_to_ring(
                                v, dev, dst, src, ds, dhs, shs, snap.twin_id, snap.twin_hs, snap.pending_id, snap.va, 0,
                                snap.facts, src_o3, true, None, Some(src_rec),
                            );
                            DESC_ALIAS_HEAP_HITS.hit();
                            finish_copy_diag(v, dst, src, Some((ds, dhs)), None, desc_outer);
                            return;
                        }
                    }
                    DESC_ALIAS_FALLBACKS.hit();
                }
                (None, None) => unreachable!(),
            }
        } else if !src_is_ring {
            // `{persistent, cpu_heap} -> {persistent, cpu_heap}`: refcount-alias `shs` without
            // copying descriptors (`slot_refs[shs] += 1`).
            match (dst_slot, dst_heap) {
                (Some(ds), _) => {
                    for _ in 0..4 {
                        let (shs_opt, src_facts, src_stride, src_va, src_tid, src_pid, src_cached_tw, src_o3) = match (src_slot, src_heap) {
                            (Some(ss), _) => {
                                let shs_opt = v.map[ss].load(Acquire).checked_sub(1).filter(|&h| v.was_written(h));
                                let (stride, va, tid, pid, cached_tw, o3) = crate::engine::read_slot_copy_meta(ss);
                                let facts = if keep_facts {
                                    shs_opt.and_then(|shs| rems.map(|r| r.read_facts(shs as usize))).unwrap_or([0; FACT_WORDS])
                                } else {
                                    [0; FACT_WORDS]
                                };
                                (shs_opt, facts, stride, va, tid, pid, cached_tw, o3)
                            }
                            (None, Some((_, src_rec))) => {
                                let snap = src_rec.read();
                                let shs_opt = snap.host_slot.checked_sub(1).filter(|&h| v.was_written(h));
                                let stride = if keep_facts { 0 } else { snap.facts[0] };
                                (shs_opt, snap.facts, stride, snap.va, snap.twin_id, snap.pending_id, snap.twin_hs, src_rec.o3_tracked())
                            }
                            (None, None) => unreachable!(),
                        };
                        let Some(shs) = shs_opt else { break };
                        if src_tid != 0 && shared_twin_mode() != SharedTwinMode::On {
                            break;
                        }
                        if v.try_retain_slot(shs) {
                            let twin = if src_tid == 0 {
                                None
                            } else if src_cached_tw != 0 {
                                SHARED_TWIN_HITS.hit();
                                Some(src_cached_tw - 1)
                            } else {
                                match v.resolve_shared_twin_fast(dev, src_tid, src_va) {
                                    Some(th) => Some(th),
                                    None => {
                                        v.release_cow_slot(shs);
                                        break;
                                    }
                                }
                            };
                            let stride_w = if keep_facts { crate::engine::encode_stride_word(&src_facts) } else { src_stride };
                            let dst_cached_tw = twin.map_or(0, |t| t + 1);
                            let (pid_changed, dst_o3) = crate::engine::write_persistent_slot_fused(ds, shs, twin, stride_w, src_va, src_tid, dst_cached_tw, Some(src_pid));
                            if pid_changed {
                                v.set_slot_kept(ds, src_pid);
                            }
                            crate::o3::carry_view_known(dst, src, src_o3, dst_o3);
                            truth::copied_tag_only(dst, src);
                            if v.slot_ptr != 0 {
                                unsafe { *(v.slot_ptr as *mut u32).add(ds) = shs };
                            }
                            let prev = v.map[ds].swap(shs + 1, AcqRel);
                            if prev == 0 {
                                PERSISTENT.hit();
                                host::meter::count("gfx: game view slots outside the known ring given a host slot", 1, false);
                            } else {
                                v.release_cow_slot(prev - 1);
                            }
                            carry_owner(dst, src);
                            crate::texdump::copied(dst, src);
                            DESC_ALIAS_RETAIN_HITS.hit();
                            finish_copy_diag(v, dst, src, Some((ds, shs)), src_slot.map(|ss| (ss, shs)), desc_outer);
                            return;
                        }
                    }
                }
                (None, Some((_, dst_rec))) => {
                    for _ in 0..4 {
                        let (shs_opt, src_rem, src_facts, src_stride, src_va, src_tid, src_pid, src_cached_tw, src_o3) = match (src_slot, src_heap) {
                            (Some(ss), _) => {
                                let shs_opt = v.map[ss].load(Acquire).checked_sub(1).filter(|&h| v.was_written(h));
                                let (stride, va, tid, pid, cached_tw, o3) = crate::engine::read_slot_copy_meta(ss);
                                let rem = shs_opt.and_then(|shs| rems.map(|r| r.read_rem(shs as usize))).unwrap_or(0);
                                let facts = if keep_facts {
                                    shs_opt.and_then(|shs| rems.map(|r| r.read_facts(shs as usize))).unwrap_or([0; FACT_WORDS])
                                } else {
                                    [0; FACT_WORDS]
                                };
                                (shs_opt, rem, facts, stride, va, tid, pid, cached_tw, o3)
                            }
                            (None, Some((_, src_rec))) => {
                                let snap = src_rec.read();
                                let shs_opt = snap.host_slot.checked_sub(1).filter(|&h| v.was_written(h));
                                let stride = if keep_facts { 0 } else { snap.facts[0] };
                                (shs_opt, snap.rem, snap.facts, stride, snap.va, snap.twin_id, snap.pending_id, snap.twin_hs, src_rec.o3_tracked())
                            }
                            (None, None) => unreachable!(),
                        };
                        let Some(shs) = shs_opt else { break };
                        if v.try_retain_slot(shs) {
                            let dst_o3 = dst_rec.o3_tracked();
                            dst_rec.set_pending_id(src_pid);
                            if src_tid != 0 {
                                flat::touch_twin(src_tid);
                            }
                            let prev = if keep_facts {
                                dst_rec.write_copy_with_host(src_rem, src_facts, src_va, src_tid, shs + 1, src_cached_tw)
                            } else {
                                dst_rec.write_copy_with_host_compact(src_rem, src_stride, src_va, src_tid, shs + 1, src_cached_tw)
                            };
                            if prev != 0 {
                                v.release_cow_slot(prev - 1);
                            }
                            crate::o3::carry_view_known(dst, src, src_o3, dst_o3);
                            truth::copied_tag_only(dst, src);
                            carry_owner(dst, src);
                            crate::texdump::copied(dst, src);
                            DESC_ALIAS_RETAIN_HITS.hit();
                            finish_copy_diag(v, dst, src, None, src_slot.map(|ss| (ss, shs)), desc_outer);
                            return;
                        }
                    }
                }
                (None, None) => unreachable!(),
            }
        }
    }

    // Standard / Shadow / fallback path. If COW is active and `dst` is a persistent table slot,
    // allocate a fresh COW host slot instead of mutating a published slot in place.
    let mut dst_cow_swap: Option<(usize, u32)> = None;
    let dst_res = dst_slot.map(|ds| {
        if let Some(dhs) = v.in_ring(ds) {
            (ds, dhs)
        } else if cow_active() {
            if let Some(new_dhs) = v.take_slot_for_cow() {
                dst_cow_swap = Some((ds, new_dhs));
                (ds, new_dhs)
            } else {
                DESC_ALIAS_FALLBACKS.hit();
                (ds, v.host_slot(ds))
            }
        } else {
            (ds, v.host_slot(ds))
        }
    });
    let src_res = src_slot.map(|ss| (ss, v.host_slot(ss)));
    let d = match (dst_res, dst_heap) {
        (Some((_, hs)), _) => D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + hs as usize * v.incr },
        (None, Some((ptr, _))) => D3D12_CPU_DESCRIPTOR_HANDLE { ptr },
        (None, None) => unreachable!(),
    };
    let s = match (src_res, src_heap) {
        (Some((_, hs)), _) => {
            // A source in the table that gfx never made a view in: the game wrote that record itself
            // (the constants function's no-call path writes card address + tag and size + tag, X-569).
            if !v.was_written(hs) {
                if UNWRITTEN_SOURCES.hit() <= 8 {
                    let rec: [u64; 4] = unsafe { std::ptr::read_unaligned(src as *const [u64; 4]) };
                    host::log!("gfx: a descriptor copy {src:#x} -> {dst:#x} from a slot gfx never wrote; the game's record there: {rec:x?}");
                }
            }
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: v.mirror_cpu + hs as usize * v.incr }
        }
        (None, Some((ptr, _))) => D3D12_CPU_DESCRIPTOR_HANDLE { ptr },
        (None, None) => unreachable!(),
    };
    let dst_is_ring = dst_res.is_some_and(|(ds, _)| v.is_ring_slot(ds));
    // Direct ring copy: transient ring slots are never read back as descriptor copy sources (0 of
    // 139M live copies), so copy `s -> host_cpu[dhs]` in a single `CopyDescriptorsSimple` inside
    // `publish_resolved_inner` instead of copying `s -> mirror_cpu[dhs] -> host_cpu[dhs]`.
    let direct_ring = flat_on && dst_is_ring && !src_is_ring && !truth::on() && !crate::draw_facts_wanted() && direct_ring_copy();
    if src_is_ring && direct_ring_copy() && RING_SRC_AFTER_DIRECT.hit() <= 8 {
        host::log!("gfx: descriptor copy reading from ring slot {src:#x} -> {dst:#x} while direct ring copy is active");
    }
    if !direct_ring {
        let t_mir = crate::descdiag::copy_sub_begin(crate::descdiag::Part::CopyMirror);
        unsafe { dev.CopyDescriptorsSimple(1, d, s, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        crate::descdiag::copy_sub_end(crate::descdiag::Part::CopyMirror, t_mir);
        crate::viewcache::live::copied(d.ptr, s.ptr);
    } else {
        RING_DIRECT_COPIES.hit();
    }

    if flat_on {
        // I1 fused single-pass flat copy: zero SIDE locks, zero TWIN_SRC locks, co-located
        // metadata in `SlotShadow`, zero COM AddRef, zero LOCK CMPXCHG,
        // and publishes before writing WC upload-heap tables so publish_no_twin never stalls on
        // write-combining fill buffers.
        let (src_rem, src_facts, src_stride, src_va, src_tid, src_pid, shadow_shs) = match (src_res, src_heap) {
            (Some((ss, shs)), _) => {
                let (stride, va, tid, pid, _, _) = crate::engine::read_slot_copy_meta(ss);
                let facts = if keep_facts {
                    rems.map_or([0; FACT_WORDS], |r| r.read_facts(shs as usize))
                } else {
                    [0; FACT_WORDS]
                };
                (
                    rems.map_or(0, |r| r.read_rem(shs as usize)),
                    facts,
                    stride,
                    if eng { va } else { 0 },
                    tid,
                    pid,
                    (!src_is_ring && v.was_written(shs)).then_some(shs),
                )
            }
            (None, Some((_, src_rec))) => {
                let t_sr = crate::descdiag::copy_sub_begin(crate::descdiag::Part::SideRead);
                let snap = src_rec.read();
                crate::descdiag::copy_sub_end(crate::descdiag::Part::SideRead, t_sr);
                let stride = if keep_facts { 0 } else { snap.facts[0] };
                (
                    snap.rem,
                    snap.facts,
                    stride,
                    snap.va,
                    snap.twin_id,
                    snap.pending_id,
                    snap.host_slot.checked_sub(1),
                )
            }
            (None, None) => unreachable!(),
        };
        // `VICTORY_DESC_ALIAS=shadow`: validate that the immutable COW host slot behind `src`
        // matches the non-aliased copy's metadata and live refcount.
        if desc_alias_mode() == DescAliasMode::Shadow && eng && !crate::draw_facts_wanted() && dst_is_ring && !src_is_ring {
            if let Some(shs) = shadow_shs {
                DESC_ALIAS_SHADOW_CHECKED.hit();
                let written = v.was_written(shs);
                let refs = v.slot_refs[shs as usize].load(Acquire);
                let rem_ok = rems.is_none_or(|r| r.read_rem(shs as usize) == src_rem);
                let facts_ok = !keep_facts || rems.is_none_or(|r| r.read_facts(shs as usize) == src_facts);
                if (!written || refs == 0 || !rem_ok || !facts_ok) && DESC_ALIAS_SHADOW_MISMATCHES.hit() <= 16 {
                    host::log!(
                        "gfx: VICTORY_DESC_ALIAS=shadow MISMATCH src={src:#x} dst={dst:#x} shs={shs} written={written} refs={refs} rem_ok={rem_ok} facts_ok={facts_ok}"
                    );
                }
            }
        }
        match (dst_res, dst_heap) {
            (Some((ds, dhs)), _) => {
                let t_pend = crate::descdiag::copy_sub_begin(crate::descdiag::Part::PendingCarry);
                if crate::engine::set_slot_pending_id(ds, src_pid) {
                    v.set_slot_kept(ds, src_pid);
                }
                crate::engine::set_slot_twin_id(ds, src_tid);
                crate::descdiag::copy_sub_end(crate::descdiag::Part::PendingCarry, t_pend);

                if !dst_is_ring || !mem::o3::skip_ring_views() {
                    let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
                    crate::o3::carry_view(dst, src);
                    crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);
                }

                // Write REMAINDERS/facts into `dhs` BEFORE publishing `dst_cow_swap` so any
                // concurrent reader of `v.map[ds]` observes complete metadata.
                if dst_cow_swap.is_some() {
                    match rems {
                        Some(r) => {
                            r.write_rem(dhs as usize, src_rem);
                            if keep_facts {
                                r.write_facts(dhs as usize, src_facts);
                                crate::engine::slot_facts(ds, &src_facts);
                            } else {
                                crate::engine::slot_stride(ds, src_stride);
                            }
                        }
                        None => crate::engine::slot_stride(ds, 0),
                    }
                    if eng {
                        crate::engine::slot_address(ds, src_va);
                    }
                }

                truth::copied(dst, src);
                let src_persistent = src_res.filter(|&(ss, _)| !v.is_ring_slot(ss));
                let direct_src = direct_ring.then_some(s);
                let by_unchanged = v.publish_resolved_with_twin(dev, dst, ds, dhs, src_tid, src_va, src_persistent, direct_src);

                if let Some((swap_ds, new_dhs)) = dst_cow_swap {
                    if v.slot_ptr != 0 {
                        unsafe { *(v.slot_ptr as *mut u32).add(swap_ds) = new_dhs };
                    }
                    let prev = v.map[swap_ds].swap(new_dhs + 1, AcqRel);
                    if prev == 0 {
                        PERSISTENT.hit();
                        host::meter::count("gfx: game view slots outside the known ring given a host slot", 1, false);
                    } else {
                        v.release_cow_slot(prev - 1);
                    }
                } else {
                    match rems {
                        Some(r) => {
                            r.write_rem(dhs as usize, src_rem);
                            if keep_facts {
                                let facts_changed = r.write_facts(dhs as usize, src_facts);
                                if !by_unchanged || facts_changed {
                                    crate::engine::slot_facts(ds, &src_facts);
                                }
                            } else {
                                crate::engine::slot_stride(ds, src_stride);
                            }
                        }
                        None => crate::engine::slot_stride(ds, 0),
                    }
                    if eng {
                        crate::engine::slot_address(ds, src_va);
                    }
                }
            }
            (None, Some((_, dst_rec))) => {
                let t_pend = crate::descdiag::copy_sub_begin(crate::descdiag::Part::PendingCarry);
                dst_rec.set_pending_id(src_pid);
                if src_tid != 0 {
                    flat::touch_twin(src_tid);
                }
                if cow_active() {
                    let prev = if keep_facts {
                        dst_rec.write_copy_with_host(src_rem, src_facts, src_va, src_tid, 0, 0)
                    } else {
                        dst_rec.write_copy_with_host_compact(src_rem, src_stride, src_va, src_tid, 0, 0)
                    };
                    if prev != 0 {
                        v.release_cow_slot(prev - 1);
                    }
                } else if keep_facts {
                    dst_rec.write_copy(src_rem, src_facts, src_va, src_tid);
                } else {
                    dst_rec.write_copy_compact(src_rem, src_stride, src_va, src_tid);
                }
                crate::descdiag::copy_sub_end(crate::descdiag::Part::PendingCarry, t_pend);

                let t_o3 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::O3CarryView);
                crate::o3::carry_view(dst, src);
                crate::descdiag::copy_sub_end(crate::descdiag::Part::O3CarryView, t_o3);

                truth::copied(dst, src);
            }
            (None, None) => unreachable!(),
        }
    } else {
        carry_twin(dst, src);
        truth::copied(dst, src);
        if let Some((ds, dhs)) = dst_res {
            v.publish_resolved(dev, dst, ds, dhs);
        }
        // What gfx keeps beside the source's view (remainder, facts, title address): from the tables
        // for a table slot, from the side map (one shard lock for all three) for a handle outside it.
        let from = match src_res {
            Some((ss, shs)) => Side {
                rem: rems.map_or(0, |r| r.read_rem(shs as usize)),
                facts: rems.map_or([0; FACT_WORDS], |r| r.read_facts(shs as usize)),
                va: if eng { crate::engine::slot_address_of(ss) } else { 0 },
            },
            None if rems.is_some() || eng => side_read(src),
            None => Side::default(),
        };
        match dst_res {
            Some((ds, dhs)) => {
                match rems {
                    Some(r) => {
                        r.write_rem(dhs as usize, from.rem);
                        crate::engine::slot_facts(ds, &from.facts);
                        r.write_facts(dhs as usize, from.facts);
                    }
                    None => crate::engine::slot_facts(ds, &[0; FACT_WORDS]),
                }
                if eng {
                    crate::engine::slot_address(ds, from.va);
                }
            }
            None if rems.is_some() || eng => {
                side_write(dst, |s| {
                    if rems.is_some() {
                        s.rem = from.rem;
                        s.facts = from.facts;
                    }
                    if eng {
                        s.va = from.va;
                    }
                });
                if flat::mode() == flat::FlatMode::Shadow {
                    if let Some((_, dst_rec)) = dst_heap {
                        if rems.is_some() {
                            dst_rec.write_rem(from.rem);
                            dst_rec.write_facts(from.facts);
                        }
                        if eng {
                            dst_rec.write_va(from.va);
                        }
                    }
                }
            }
            None => {}
        }
    }
    carry_owner(dst, src);
    crate::texdump::copied(dst, src);
    finish_copy_diag(v, dst, src, dst_res, src_res, desc_outer);
}

// --- Constant-buffer remainders (agreed with lane D) -------------------------------------------
// Every constant buffer is a raw buffer view over its home, its start aligned down to 16 bytes.
// The 0, 4, 8 or 12 bytes it was aligned down by sit in one u32 per host slot, which converted
// shaders add to every constant read. The table is a root SRV the game's root signatures get as
// their last parameter, at register t0 in this space.
pub const REMAINDER_SPACE: u32 = 900;

struct Remainders {
    _buf: ID3D12Resource,
    buf_va: u64,
    ptr: usize,
    /// Cached CPU shadow of `_buf` (GPU_UPLOAD/UPLOAD heap is write-combined; never read from `ptr`).
    rem_shadow: Box<[AtomicU32]>,
    /// The view facts GPU buffer (t1 in REMAINDER_SPACE): only allocated for legacy lifter runs
    /// (`!engine::on()`); `xlate` engine shaders never bind or read `_facts`.
    _facts: Option<ID3D12Resource>,
    facts_va: u64,
    facts_ptr: usize,
    /// Cached CPU shadow of `_facts`: allocated when `!engine::on()`, under `cfg!(test)`, or when
    /// contract/diagnostic consumers (`VICTORY_CONTRACT`, `VICTORY_DRAW_FACTS`, `texdump`, etc.) read facts.
    facts_shadow: Option<Box<[[AtomicU32; FACT_WORDS]]>>,
}

impl Remainders {
    #[inline]
    fn has_facts_shadow(&self) -> bool {
        self.facts_shadow.is_some()
    }
    #[inline]
    fn write_rem(&self, h: usize, rem: u32) {
        let s = &self.rem_shadow[h];
        if s.load(Relaxed) == rem {
            return;
        }
        s.store(rem, Relaxed);
        unsafe { *(self.ptr as *mut u32).add(h) = rem };
    }
    #[inline]
    fn read_rem(&self, h: usize) -> u32 {
        self.rem_shadow[h].load(Relaxed)
    }
    #[inline]
    fn write_facts(&self, h: usize, f: [u32; FACT_WORDS]) -> bool {
        let Some(shadow) = self.facts_shadow.as_deref() else {
            return false;
        };
        // Facts hold a view's shape, not its address: a slot that takes a view of the shape it
        // held (the same pass's table, frame after frame) makes no store to the write-combined table.
        let s = &shadow[h];
        let mut same = true;
        for i in 0..FACT_WORDS {
            if s[i].load(Relaxed) != f[i] {
                s[i].store(f[i], Relaxed);
                same = false;
            }
        }
        if same {
            return false;
        }
        if self.facts_ptr != 0 {
            unsafe { *(self.facts_ptr as *mut [u32; FACT_WORDS]).add(h) = f };
        }
        true
    }
    #[inline]
    fn read_facts(&self, h: usize) -> [u32; FACT_WORDS] {
        let Some(shadow) = self.facts_shadow.as_deref() else {
            return [0; FACT_WORDS];
        };
        let s = &shadow[h];
        std::array::from_fn(|i| s[i].load(Relaxed))
    }
}

/// u32s per host slot in the view facts table (agreed with lane D). What a converted shader needs
/// of a view that a Direct3D 12 view hides, filled by gfx from the view's description:
/// word 0: kind (0 none, 1 buffer, 2 texture, 3 constant buffer) | 0x100 for an unordered view;
/// a buffer: 1 element bytes, 2 element count, 3 byte size, 4 DXGI format, 5 component mapping,
/// 6 flags (1 raw, 2 structured); a texture: 1 DXGI format, 2 width, 3 height, 4 depth or array
/// size, 5 mip levels in the view, 6 most detailed mip (an unordered view: its mip slice),
/// 7 component mapping.
pub const FACT_WORDS: usize = 8;
unsafe impl Send for Remainders {}
unsafe impl Sync for Remainders {}
static REMAINDERS: OnceLock<Remainders> = OnceLock::new();

/// Make the remainder table (one u32 per host slot, in ReBAR GPU upload memory when supported).
pub(crate) fn make_remainders(dev: &ID3D12Device) -> windows::core::Result<()> {
    host_slots_on(Some(dev));
    let n = host_slots() as usize;
    let (props, init_state, vram) = mem::gpu_upload_heap(dev);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: n as u64 * 4, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, init_state, None, &mut buf) }?;
    let buf = buf.unwrap();
    mem::ledger::resource("gfx: the remainder table", &buf);
    let mut ptr = std::ptr::null_mut();
    unsafe { buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)) }?;
    unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, n * 4) };
    let need_facts_gpu = !crate::engine::on();
    let need_facts_shadow = cfg!(test) || need_facts_gpu || crate::engine::contract::on() || crate::views_facts_needed();
    let (facts, facts_va, facts_ptr) = if need_facts_gpu {
        let fdesc = D3D12_RESOURCE_DESC { Width: n as u64 * FACT_WORDS as u64 * 4, ..desc };
        let mut f: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &fdesc, init_state, None, &mut f) }?;
        let f = f.unwrap();
        mem::ledger::resource("gfx: the view facts table", &f);
        let mut fptr = std::ptr::null_mut();
        unsafe { f.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut fptr)) }?;
        unsafe { std::ptr::write_bytes(fptr as *mut u8, 0, n * FACT_WORDS * 4) };
        let va = unsafe { f.GetGPUVirtualAddress() };
        (Some(f), va, fptr as usize)
    } else {
        (None, 0, 0)
    };
    let rem_shadow: Box<[AtomicU32]> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let facts_shadow = need_facts_shadow.then(|| (0..n).map(|_| std::array::from_fn(|_| AtomicU32::new(0))).collect());
    let buf_va = unsafe { buf.GetGPUVirtualAddress() };
    host::log!(
        "gfx: the remainder table: {} MiB ({}); view facts GPU={} shadow={}",
        (n * 4) >> 20,
        if vram { "GPU upload VRAM" } else { "upload RAM" },
        need_facts_gpu,
        need_facts_shadow
    );
    let _ = REMAINDERS.set(Remainders { _buf: buf, buf_va, ptr: ptr as usize, rem_shadow, _facts: facts, facts_va, facts_ptr, facts_shadow });
    Ok(())
}

/// The view facts table's GPU address, for the root SRV at t1 (None in engine mode).
pub(crate) fn facts_va() -> Option<u64> {
    REMAINDERS.get().filter(|r| r.facts_va != 0).map(|r| r.facts_va)
}

/// What gfx keeps beside a view at a handle outside the view table (the game's CPU-only heaps):
/// its remainder, its facts and, in engine runs, the title address a buffer view starts at. A
/// copy into the table carries them.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Side {
    rem: u32,
    facts: [u32; FACT_WORDS],
    va: u64,
}
/// By game handle, in shards by the handle (`shard_of`). Entries stay (the game's CPU-only heaps
/// live as long as the device).
static SIDE: [Shard<Side>; SHARDS] = [const { Shard::new() }; SHARDS];
/// Entries in all of `SIDE` (0: no read needs a lock).
static SIDE_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SIDE_LOCKS: host::Counter = host::Counter::new("gfx: side map shard locks taken (views and copies at handles outside the view table)");
static SIDE_WAITS: host::Counter = host::Counter::new("gfx: side map shard locks that waited (another thread held the shard)");

/// Reads a filter by handle would answer with no lock.
static SIDE_EMPTY: host::Counter = host::Counter::new("gfx: side map shard locks taken by a read of a handle with nothing kept (zeros read)");
/// What is kept for handle `game` (nothing kept: zeros).
#[inline]
fn side_read(game: usize) -> Side {
    let t0 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::SideRead);
    let out = match flat::mode() {
        flat::FlatMode::On => match crate::heap_flat_record(game) {
            Some(rec) => {
                let snap = rec.read();
                Side { rem: snap.rem, facts: snap.facts, va: snap.va }
            }
            None => {
                flat::FLAT_FALLBACKS.hit();
                side_read_map(game)
            }
        },
        flat::FlatMode::Shadow => {
            let old = side_read_map(game);
            if let Some(rec) = crate::heap_flat_record(game) {
                let snap = rec.read();
                let new = Side { rem: snap.rem, facts: snap.facts, va: snap.va };
                if old != new {
                    flat::note_mismatch("side_read", game, || format!("old={old:?} flat={new:?}"));
                }
            }
            old
        }
        flat::FlatMode::Off => side_read_map(game),
    };
    crate::descdiag::copy_sub_end(crate::descdiag::Part::SideRead, t0);
    out
}

#[inline]
fn side_read_map(game: usize) -> Side {
    if SIDE_LIVE.load(Relaxed) == 0 {
        return Side::default();
    }
    let kept = SIDE[shard_of(game)].lock(&SIDE_LOCKS, &SIDE_WAITS).get(&game).copied();
    if kept.is_none() {
        SIDE_EMPTY.hit();
    }
    kept.unwrap_or_default()
}

/// Change what is kept for handle `game` (`change` sees zeros for a handle with nothing kept):
/// the parts it leaves alone stay.
#[inline]
fn side_write(game: usize, change: impl FnOnce(&mut Side)) {
    let t0 = crate::descdiag::copy_sub_begin(crate::descdiag::Part::SideWrite);
    let mut m = SIDE[shard_of(game)].lock(&SIDE_LOCKS, &SIDE_WAITS);
    let e = match m.entry(game) {
        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => {
            SIDE_LIVE.fetch_add(1, Relaxed);
            v.insert(Side::default())
        }
    };
    change(e);
    drop(m);
    crate::descdiag::copy_sub_end(crate::descdiag::Part::SideWrite, t0);
}

#[inline]
fn side_write_va(game: usize, va: u64) {
    match flat::mode() {
        flat::FlatMode::On => match crate::heap_flat_record(game) {
            Some(rec) => rec.write_va(va),
            None => {
                flat::FLAT_FALLBACKS.hit();
                side_write(game, |s| s.va = va);
            }
        },
        flat::FlatMode::Shadow => {
            side_write(game, |s| s.va = va);
            if let Some(rec) = crate::heap_flat_record(game) {
                rec.write_va(va);
            }
        }
        flat::FlatMode::Off => side_write(game, |s| s.va = va),
    }
}

#[inline]
fn side_write_facts(game: usize, f: [u32; FACT_WORDS]) {
    let keep = REMAINDERS.get().is_none_or(Remainders::has_facts_shadow);
    match flat::mode() {
        flat::FlatMode::On => match crate::heap_flat_record(game) {
            Some(rec) => {
                if keep {
                    rec.write_facts(f);
                } else {
                    rec.write_stride(crate::engine::encode_stride_word(&f));
                }
            }
            None => {
                flat::FLAT_FALLBACKS.hit();
                side_write(game, |s| s.facts = f);
            }
        },
        flat::FlatMode::Shadow => {
            side_write(game, |s| s.facts = f);
            if let Some(rec) = crate::heap_flat_record(game) {
                rec.write_facts(f);
            }
        }
        flat::FlatMode::Off => side_write(game, |s| s.facts = f),
    }
}

#[inline]
fn side_write_rem(game: usize, rem: u32) {
    match flat::mode() {
        flat::FlatMode::On => match crate::heap_flat_record(game) {
            Some(rec) => rec.write_rem(rem),
            None => {
                flat::FLAT_FALLBACKS.hit();
                side_write(game, |s| s.rem = rem);
            }
        },
        flat::FlatMode::Shadow => {
            side_write(game, |s| s.rem = rem);
            if let Some(rec) = crate::heap_flat_record(game) {
                rec.write_rem(rem);
            }
        }
        flat::FlatMode::Off => side_write(game, |s| s.rem = rem),
    }
}

/// Snapshot of every handle currently recorded in `SIDE` (exit-only D2 audit for I1 precondition).
pub(crate) fn side_keys_snapshot() -> Vec<usize> {
    let mut out = Vec::with_capacity(SIDE_LIVE.load(Relaxed));
    for shard in &SIDE {
        let m = shard.0.lock().unwrap_or_else(|e| e.into_inner());
        out.extend(m.keys().copied());
    }
    out
}

/// Engine runs: the title address the buffer view at game address `game` starts at (0: none).
pub(crate) fn set_address(game: usize, va: u64) {
    if !crate::engine::on() {
        return;
    }
    match get().and_then(|v| v.slot_of(game)) {
        Some(s) => crate::engine::slot_address(s, va),
        None => side_write_va(game, va),
    }
}
pub(crate) fn address(game: usize) -> u64 {
    if !crate::engine::on() {
        return 0;
    }
    match get().and_then(|v| v.slot_of(game)) {
        Some(s) => crate::engine::slot_address_of(s),
        None => side_read(game).va,
    }
}

/// Set the facts of the view at game address `game`.
pub(crate) fn set_facts(game: usize, f: [u32; FACT_WORDS]) {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            crate::engine::slot_facts(s, &f);
            if let Some(r) = REMAINDERS.get() {
                r.write_facts(v.host_slot(s) as usize, f);
            }
            return;
        }
    }
    if REMAINDERS.get().is_some() {
        side_write_facts(game, f);
    }
}
pub(crate) fn facts(game: usize) -> [u32; FACT_WORDS] {
    match (get(), REMAINDERS.get()) {
        (Some(v), Some(r)) => match v.slot_of(game) {
            Some(s) => v.effective_host_slot(s).map_or([0; FACT_WORDS], |h| r.read_facts(h as usize)),
            None => side_read(game).facts,
        },
        _ => [0; FACT_WORDS],
    }
}

/// The remainder table's GPU address, for the root SRV.
pub(crate) fn remainders_va() -> Option<u64> {
    REMAINDERS.get().map(|r| r.buf_va)
}

/// Set the remainder of the view at game address `game`.
pub(crate) fn set_remainder(game: usize, rem: u32) {
    if let (Some(v), Some(r)) = (get(), REMAINDERS.get()) {
        match v.slot_at(game) {
            Some(h) => r.write_rem(h as usize, rem),
            None => side_write_rem(game, rem),
        }
    }
}
pub(crate) fn remainder(game: usize) -> u32 {
    match (get(), REMAINDERS.get()) {
        (Some(v), Some(r)) => match v.slot_of(game) {
            Some(s) => v.effective_host_slot(s).map_or(0, |h| r.read_rem(h as usize)),
            None => side_read(game).rem,
        },
        _ => 0,
    }
}

static RECORDS: host::Counter = host::Counter::new("gfx: inlined descriptor copies (the game's six sites)");

// exe: X-241
/// The patch at each of the game's six inlined copies: `VMOVUPS ymm0,[src]; VMOVUPS [off+base],ymm0`
/// becomes this call with the site's registers. It makes the same 32-byte copy in game memory (the
/// game reads its records back), then the copy between the host slots behind them.
///
/// # Safety
/// Called by the patched sites only, with the registers they name.
pub(crate) unsafe extern "system" fn copy_record(src: usize, off: usize, base: usize, _: usize) {
    let _ours = crate::ours_sampled(119, "copy_record");
    let desc_outer = crate::descdiag::enter_copy(true);
    let dst = base + off;
    RECORDS.hit();
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, RECORD) };
    copy_descriptor_with_guard(dst, src, desc_outer);
    crate::descdiag::maybe_burn();
}

/// A descriptor copy between game handles carries what gfx keeps beside the view: its twin, title
/// address, remainder, facts and owner, wherever either end is (a handle in a CPU-only heap keeps
/// them in SIDE): a view staged through CPU-only heaps reaches the table with all of them.
pub(crate) fn copy_remainder(dst: usize, src: usize) {
    carry_twin(dst, src);
    set_address(dst, address(src));
    set_remainder(dst, remainder(src));
    set_facts(dst, facts(src));
    carry_owner(dst, src);
    crate::texdump::copied(dst, src);
}

// --- Owners (diag builds) ----------------------------------------------------------------------
// The object a view at a game handle was made over (a game resource, or a real resource | 1 for a
// view at an address), carried by copies: what the first draws of each pipeline log.
// With it, the view's Direct3D 12 view dimension (0 a constant buffer), for the contract check.
// Stored flat per slot on `Views::slot_owners` and `HeapEntry::owners` (lock-free, zero HashMap)
// with sharded fallback only for handles outside both.
#[cfg(debug_assertions)]
static OWNERS: [Shard<(usize, u32)>; SHARDS] = [const { Shard::new() }; SHARDS];

#[cfg(debug_assertions)]
#[inline]
fn owner_slot(game: usize) -> Option<&'static (std::sync::atomic::AtomicUsize, AtomicU32)> {
    if let Some(v) = get() {
        if let Some(s) = v.slot_of(game) {
            return Some(&v.slot_owners[s]);
        }
    }
    crate::heap_owner_slot(game)
}

#[cfg(debug_assertions)]
#[inline]
fn owner_shard(game: usize) -> std::sync::MutexGuard<'static, HandleMap<(usize, u32)>> {
    OWNERS[shard_of(game)].0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Diag: the view at game handle `game` was made over `owner`, of view dimension `dim`.
#[inline]
pub(crate) fn set_owner(game: usize, owner: usize, dim: u32) {
    #[cfg(debug_assertions)]
    {
        if let Some(slot) = owner_slot(game) {
            slot.0.store(owner, Relaxed);
            slot.1.store(dim.wrapping_add(1), Release);
            return;
        }
        owner_shard(game).insert(game, (owner, dim));
    }
    #[cfg(not(debug_assertions))]
    let _ = (game, owner, dim);
}
/// Diag: the view dimension of the view at game handle `game` (None: unknown).
#[inline]
pub(crate) fn dim(game: usize) -> Option<u32> {
    #[cfg(debug_assertions)]
    {
        if let Some(slot) = owner_slot(game) {
            let enc = slot.1.load(Acquire);
            return (enc != 0).then(|| enc.wrapping_sub(1));
        }
        return owner_shard(game).get(&game).map(|e| e.1);
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = game;
        None
    }
}
/// Whether gfx put a view in the host slot behind game handle `game` (None: not in the table).
pub(crate) fn written(game: usize) -> Option<bool> {
    let v = get()?;
    v.slot_at(game).map(|h| v.was_written(h))
}
#[inline]
fn carry_owner(dst: usize, src: usize) {
    #[cfg(debug_assertions)]
    {
        if let (Some(s_slot), Some(d_slot)) = (owner_slot(src), owner_slot(dst)) {
            let enc = s_slot.1.load(Acquire);
            if enc != 0 {
                d_slot.0.store(s_slot.0.load(Relaxed), Relaxed);
                d_slot.1.store(enc, Release);
            } else if d_slot.1.load(Relaxed) != 0 {
                d_slot.1.store(0, Release);
            }
            return;
        }
        let entry = match owner_slot(src) {
            Some(s_slot) => {
                let enc = s_slot.1.load(Acquire);
                (enc != 0).then(|| (s_slot.0.load(Relaxed), enc.wrapping_sub(1)))
            }
            None => owner_shard(src).get(&src).copied(),
        };
        if let Some(d_slot) = owner_slot(dst) {
            match entry {
                Some((o, d)) => {
                    d_slot.0.store(o, Relaxed);
                    d_slot.1.store(d.wrapping_add(1), Release);
                }
                None => d_slot.1.store(0, Release),
            }
            return;
        }
        let mut dg = owner_shard(dst);
        match entry {
            Some(o) => { dg.insert(dst, o); }
            None => { dg.remove(&dst); }
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = (dst, src);
}
/// Diag: what the view at game handle `game` was made over (0: unknown).
#[inline]
pub(crate) fn owner(game: usize) -> usize {
    #[cfg(debug_assertions)]
    {
        if let Some(slot) = owner_slot(game) {
            return if slot.1.load(Acquire) != 0 { slot.0.load(Relaxed) } else { 0 };
        }
        return owner_shard(game).get(&game).map(|e| e.0).unwrap_or(0);
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = game;
        0
    }
}

#[cfg(test)]
/// A slot-table entry, for the tests.
pub(crate) fn slot_table_entry(s: usize) -> u32 {
    get().filter(|v| v.slot_ptr != 0).map_or(u32::MAX, |v| unsafe { *(v.slot_ptr as *const u32).add(s) })
}

#[cfg(test)]
mod opt_tests {
    use super::*;

    /// The partitioned two-hash counted filter for `TWIN_SRC` tracks inserts, updates, single-half
    /// non-collisions, full two-bucket collisions, and removals accurately, and `twin_carry` skips
    /// locking an unmarked destination when `src` was a filter collision with no twin entry.
    #[test]
    fn twin_filter_tracks_collisions_and_removals() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let c = 0x9e37_79b9_7f4a_7c15u64;
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
        }
        assert_eq!(c.wrapping_mul(inv), 1);
        let from_hash = |h: u64| h.rotate_right(32).wrapping_mul(inv) as usize;

        let a = 0x7fff_1234_0000usize + 137 * RECORD;
        let ha = handle_hash(a);
        // Shares both (b0, b1) buckets with `a`, differing only in bits above TWIN_HALF in each half.
        let b = from_hash(ha ^ (1u64 << 25) ^ (1u64 << 57));
        // Shares only b0 or only b1 with `a`: must NOT pass `twin_maybe`.
        let only_b0 = from_hash(ha ^ (19u64 << 37));
        let only_b1 = from_hash(ha ^ (23u64 << 5));
        let unmarked_dst = from_hash(ha ^ (31u64 << 5) ^ (37u64 << 37));

        assert_ne!(a, b);
        assert_eq!(twin_buckets(a), twin_buckets(b));
        assert_eq!(twin_buckets(a).0, twin_buckets(only_b0).0);
        assert_ne!(twin_buckets(a).1, twin_buckets(only_b0).1);
        assert_ne!(twin_buckets(a).0, twin_buckets(only_b1).0);
        assert_eq!(twin_buckets(a).1, twin_buckets(only_b1).1);

        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let res = crate::passes::tests::uav_buffer(&dev, 256);
        let mk = |first| TwinSrc { res: res.clone(), first, n: 16, rem: 0, uav: false };

        let (b0, b1) = twin_buckets(a);
        let base_0 = TWIN_MARK[b0].load(Acquire);
        let base_1 = TWIN_MARK[b1].load(Acquire);

        let mut map: HandleMap<TwinSrc> = HandleMap::default();
        twin_insert(&mut map, a, mk(1));
        assert!(twin_maybe(a));
        assert!(twin_maybe(b), "full two-bucket collision reports maybe");
        if TWIN_MARK[twin_buckets(only_b0).1].load(Acquire) == 0 {
            assert!(!twin_maybe(only_b0), "single-half b0 collision rejected by b1");
        }
        if TWIN_MARK[twin_buckets(only_b1).0].load(Acquire) == 0 {
            assert!(!twin_maybe(only_b1), "single-half b1 collision rejected by b0");
        }
        assert_eq!(TWIN_MARK[b0].load(Acquire) - base_0, 1);
        assert_eq!(TWIN_MARK[b1].load(Acquire) - base_1, 1);

        // Overwriting an existing key does not double-increment either bucket counter.
        twin_insert(&mut map, a, mk(2));
        assert_eq!(TWIN_MARK[b0].load(Acquire) - base_0, 1);
        assert_eq!(TWIN_MARK[b1].load(Acquire) - base_1, 1);

        // Inserting colliding key increments both halves to +2.
        twin_insert(&mut map, b, mk(3));
        assert_eq!(TWIN_MARK[b0].load(Acquire) - base_0, 2);
        assert_eq!(TWIN_MARK[b1].load(Acquire) - base_1, 2);

        // Removing `a` leaves both halves at +1 so `b` stays visible.
        assert!(twin_remove(&mut map, a));
        assert_eq!(TWIN_MARK[b0].load(Acquire) - base_0, 1);
        assert_eq!(TWIN_MARK[b1].load(Acquire) - base_1, 1);
        assert!(twin_maybe(b));

        // Removing missing key returns false and does not underflow.
        assert!(!twin_remove(&mut map, a));
        assert_eq!(TWIN_MARK[b0].load(Acquire) - base_0, 1);

        // Removing `b` restores both halves to their baseline.
        assert!(twin_remove(&mut map, b));
        assert_eq!(TWIN_MARK[b0].load(Acquire), base_0);
        assert_eq!(TWIN_MARK[b1].load(Acquire), base_1);

        // Verify `twin_carry(unmarked_dst, b)` when `a` is live in TWIN_SRC and `b` is empty:
        // `b` collides with `a` in the filter, so `src` shard is checked once, while unmarked `dst`
        // is NOT locked at all.
        twin_insert(&mut twin_shard(a), a, mk(7));
        if !twin_maybe(unmarked_dst) {
            let locks_before = TWIN_LOCKS.get();
            let empty_before = TWIN_EMPTY.get();
            twin_carry(unmarked_dst, b);
            assert_eq!(TWIN_LOCKS.get() - locks_before, 1, "only src shard locked, unmarked dst skipped");
            assert_eq!(TWIN_EMPTY.get() - empty_before, 1, "only src counted empty");
        }
        assert!(twin_remove(&mut twin_shard(a), a));
        gauge_twins();
    }

    /// Handles a record apart (a ring chunk's worth) land on every shard about evenly, and
    /// inside one shard their hashes still differ in the bits a map reads for its buckets (the
    /// low ones) and its tags (the top seven).
    #[test]
    fn handles_a_record_apart_spread_over_the_shards() {
        let base = 0x1_0000_0000usize;
        let mut per = [0usize; SHARDS];
        let mut low = std::collections::HashSet::new();
        let mut top = std::collections::HashSet::new();
        for i in 0..16 * 4096 {
            let h = base + i * RECORD;
            per[shard_of(h)] += 1;
            if shard_of(h) == 0 {
                low.insert(handle_hash(h) & 0xff);
                top.insert(handle_hash(h) >> 57);
            }
        }
        let (least, most) = (per.iter().min().unwrap(), per.iter().max().unwrap());
        assert!(*least >= 128 && *most <= 512, "65,536 handles over 256 shards: 256 each, got {least}..{most}");
        assert!(low.len() >= 128, "bucket bits inside one shard: {} of 256 values", low.len());
        assert!(top.len() >= 64, "tag bits inside one shard: {} of 128 values", top.len());
    }

    /// The side map keeps a handle's remainder, facts and title address apart: writing one
    /// leaves the others, a handle never written reads zeros, and other handles are untouched.
    #[test]
    fn the_side_map_keeps_each_part_through_the_others_writes() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let a = 0x7ffe_5678_0000usize + 11 * RECORD;
        let b = a + RECORD;
        assert_eq!(side_read(a), Side::default());
        side_write(a, |s| s.rem = 12);
        side_write(a, |s| s.va = 0x1_2345_6780);
        assert_eq!(side_read(a), Side { rem: 12, facts: [0; FACT_WORDS], va: 0x1_2345_6780 });
        side_write(a, |s| s.facts = [1, 2, 3, 4, 5, 6, 7, 8]);
        side_write(a, |s| s.rem = 4);
        assert_eq!(side_read(a), Side { rem: 4, facts: [1, 2, 3, 4, 5, 6, 7, 8], va: 0x1_2345_6780 });
        assert_eq!(side_read(b), Side::default(), "the next handle has nothing");
        assert!(SIDE_LIVE.load(Relaxed) >= 1);
    }

    /// Eight threads write and read the side map at once, each over handles of its own that
    /// fall on every shard: every write is read back, none lost to another thread's.
    #[test]
    fn the_side_map_takes_writes_from_many_threads() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let base = 0x7ffd_0000_0000usize;
        let threads: Vec<_> = (0..8usize)
            .map(|t| {
                std::thread::spawn(move || {
                    let mine = |i: usize| base + (t * 4096 + i) * RECORD;
                    for round in 0..4u32 {
                        for i in 0..4096 {
                            side_write(mine(i), |s| {
                                s.rem = round * 4;
                                s.va = (t * 4096 + i) as u64;
                            });
                        }
                        for i in 0..4096 {
                            let s = side_read(mine(i));
                            assert_eq!((s.rem, s.va), (round * 4, (t * 4096 + i) as u64));
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(side_read(base + (3 * 4096 + 77) * RECORD).va, (3 * 4096 + 77) as u64);
    }

    /// A descriptor copy carries the twin's source from one shard to another, a copy from a
    /// handle with none takes the destination's away, and four threads carrying at once (each
    /// over handles of its own) lose nothing; the filter's count ends where it began.
    #[test]
    fn a_twin_is_carried_between_shards_from_many_threads() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new().stack_size(1 << 20).spawn(|| crate::make_device().unwrap()).unwrap().join().unwrap();
        let res = crate::passes::tests::uav_buffer(&dev, 256);
        let base = 0x7ffc_0000_0000usize;
        let (src, dst) = (base, base + 5 * RECORD);
        assert_ne!(shard_of(src), shard_of(dst), "the two handles are on different shards");
        let held = |h: usize| twin_shard(h).get(&h).map(|t| (t.first, t.n, t.rem, t.uav));
        twin_insert(&mut twin_shard(src), src, TwinSrc { res: res.clone(), first: 9, n: 16, rem: 4, uav: true });
        twin_carry(dst, src);
        assert_eq!(held(dst), Some((9, 16, 4, true)), "the copy took the source's twin");
        assert_eq!(held(src), Some((9, 16, 4, true)), "the source keeps its own");
        assert!(twin_maybe(dst));
        twin_carry(dst, base + 9 * RECORD);
        assert_eq!(held(dst), None, "a copy from a handle with no twin takes the destination's away");
        twin_remove(&mut twin_shard(src), src);
        assert_eq!(held(src), None);

        let threads: Vec<_> = (1..5usize)
            .map(|t| {
                let res = TwinSrc { res: res.clone(), first: t as u64, n: 8, rem: 0, uav: false };
                std::thread::spawn(move || {
                    let mine = |i: usize| base + (t * 8192 + i) * RECORD;
                    twin_insert(&mut twin_shard(mine(0)), mine(0), res);
                    for i in 1..2048 {
                        twin_carry(mine(i), mine(i - 1));
                    }
                    for i in 0..2048 {
                        let m = twin_shard(mine(i));
                        assert_eq!(m.get(&mine(i)).map(|x| x.first), Some(t as u64), "thread {t}'s handle {i}");
                    }
                    // A copy from past the chain's end (no twin there) clears each in turn.
                    for i in 0..2048 {
                        twin_carry(mine(i), mine(4000));
                    }
                    for i in 0..2048 {
                        assert!(twin_shard(mine(i)).get(&mine(i)).is_none());
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(TWIN_LOCKS.get() > 0);
    }

    /// I5: `ours_sampled` samples 1-in-64 calls cleanly, respects `IN_GFX` nesting without
    /// double-counting, and flushes scaled nanoseconds through `host::meter::add_ours_ns`.
    #[test]
    fn ours_sampled_times_one_in_64_and_respects_reentrancy() {
        std::thread::spawn(|| {
            let mut timed = 0u32;
            for _ in 0..256 {
                let g = crate::ours_sampled(119, "copy_record");
                if g.is_timed() {
                    timed += 1;
                }
            }
            assert_eq!(timed, 4, "256 calls at 1-in-64 must time exactly 4 samples");
            // Next call (n = 256) is timed; while held, a nested call even on a multiple of 64 must skip.
            let outer = crate::ours_sampled(119, "copy_record");
            assert!(outer.is_timed());
            for _ in 0..64 {
                let inner = crate::ours_sampled(120, "copy_descriptor");
                assert!(!inner.is_timed(), "nested ours_sampled must skip while IN_GFX is set");
            }
            drop(outer);
            host::meter::flush_ours_local();
        })
        .join()
        .unwrap();
    }

    /// I1: side metadata, twin carry, and pending flag semantics match across `Off`, `Shadow`,
    /// and `On` modes on registered CPU-only heap handles, with zero `SIDE_LOCKS` / `TWIN_LOCKS`
    /// taken in `On` mode and zero shadow mismatches in `Shadow` mode.
    #[test]
    fn flat_side_and_twin_match_old_across_off_shadow_on() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        crate::use_warp();
        let dev = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(|| crate::make_device().unwrap())
            .unwrap()
            .join()
            .unwrap();
        let res = crate::passes::tests::uav_buffer(&dev, 512);
        let res_raw = windows::core::Interface::as_raw(&res) as usize;

        let prev_eng = crate::engine::TEST_ENGINE.replace(true);
        for (round, mode) in [flat::FlatMode::Off, flat::FlatMode::Shadow, flat::FlatMode::On].into_iter().enumerate() {
            let base = 0x7ff0_0000_0000usize + round * 0x10_0000;
            crate::test_register_heap(base, 64, RECORD);
            let a = base + 2 * RECORD;
            let b = base + 5 * RECORD;
            let c = base + 9 * RECORD;
            let prev = flat::test_set_mode(mode);
            let mm0 = flat::SHADOW_MISMATCHES.get();
            let fb0 = flat::FLAT_FALLBACKS.get();
            let sl0 = SIDE_LOCKS.get();
            let tl0 = TWIN_LOCKS.get();

            // Side metadata writes and reads.
            assert_eq!(side_read(a), Side::default());
            side_write_rem(a, 12);
            side_write_va(a, 0x1234_5670);
            side_write_facts(a, [1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(side_read(a), Side { rem: 12, facts: [1, 2, 3, 4, 5, 6, 7, 8], va: 0x1234_5670 });
            assert_eq!(side_read(b), Side::default());

            // Twin intern/set/carry/clear on heap handles (TEST_ENGINE forces raw_twins=true).
            set_twin(a, Some(TwinSrc { res: res.clone(), first: 16, n: 8, rem: 4, uav: false }));
            assert!(twin_src(a));
            assert!(!twin_src(b));
            carry_twin(b, a);
            assert!(twin_src(b), "mode={mode:?}: copy carried twin to b");
            if mode != flat::FlatMode::Off {
                let td = flat::get_twin(flat_get_twin_id(b).unwrap()).unwrap();
                assert_eq!(td, flat::TwinData { res_raw, first: 16, n: 8, rem: 4, uav: false });
            }
            carry_twin(b, c);
            assert!(!twin_src(b), "mode={mode:?}: copy from non-twin cleared b");
            set_twin(a, None);
            assert!(!twin_src(a));

            // Pending flag propagation: keep on `a` -> carry to `b` -> clear via carry from `c`.
            crate::pending::keep(a, Default::default(), [0; 6], false);
            assert!(crate::pending::kept(a));
            carry_twin(b, a);
            assert!(crate::pending::kept(b), "mode={mode:?}: pending carried from a to b");
            carry_twin(b, c);
            assert!(!crate::pending::kept(b), "mode={mode:?}: non-pending copy cleared b");
            set_twin(a, None);
            assert!(!crate::pending::kept(a), "mode={mode:?}: set_twin(None) forgot pending on a");

            assert_eq!(flat::SHADOW_MISMATCHES.get(), mm0, "mode={mode:?} had shadow mismatches");
            if mode == flat::FlatMode::On {
                assert_eq!(flat::FLAT_FALLBACKS.get(), fb0, "On mode hit unexpected fallback on heap handle");
                assert_eq!(SIDE_LOCKS.get(), sl0, "On mode must take 0 SIDE shard locks on heap handles");
                assert_eq!(TWIN_LOCKS.get(), tl0, "On mode must take 0 TWIN shard locks on heap handles");
            }
            flat::test_set_mode(prev);
        }
        crate::engine::TEST_ENGINE.set(prev_eng);
    }

    /// NVIDIA's D3D12 shader-visible CBV/SRV/UAV heap cap is 1,000,000 descriptors (vs 2^21 on
    /// RDNA), smaller than the 1,245,184-slot view table. Verify that `ring_size` folds below the
    /// 1M cap with persistent + reserve headroom, dynamic `ring::Chunks` cycles all 216 game chunks
    /// through valid host slots in `[bottom, 1_000_000)` with zero concurrent aliasing or bottom
    /// overlap, and fixed-fold offsets stay strictly in bounds.
    #[test]
    fn nvidia_1m_view_heap_folds_ring_strictly_below_cap_without_bottom_overlap() {
        use std::cell::Cell;
        use std::collections::{HashMap, HashSet};

        const NVIDIA_HOST: usize = 1_000_000;
        const AMD_HOST: usize = 1 << 21;
        const TABLE_SLOTS: usize = 1_245_184;
        const CHUNK: usize = 4_096;
        const GAME_CHUNKS: usize = 216;
        const RING_SLOTS: usize = GAME_CHUNKS * CHUNK; // 884,736
        const PERSISTENT_SLOTS: usize = TABLE_SLOTS - RING_SLOTS; // 360,448

        // At AMD's 2^21 cap the full ring fits unfolded; at NVIDIA's 1M cap it folds to a divisor.
        assert_eq!(ring_size(RING_SLOTS, CHUNK, PERSISTENT_SLOTS, AMD_HOST), Some(RING_SLOTS));
        let folded = ring_size(RING_SLOTS, CHUNK, PERSISTENT_SLOTS, NVIDIA_HOST).expect("folded ring fits 1M heap");
        assert!(folded < RING_SLOTS, "1M heap must trigger ring folding (got {folded})");
        assert_eq!(folded % CHUNK, 0);
        assert_eq!(GAME_CHUNKS % (folded / CHUNK), 0);
        assert!(NVIDIA_HOST - folded >= PERSISTENT_SLOTS + OWN_RESERVE, "folded ring must leave persistent + OWN_RESERVE headroom");

        // Fixed-fold (`VICTORY_RING_FOLD=1`) maps every game ring slot into [NVIDIA_HOST - folded, NVIDIA_HOST).
        for i in [0usize, 1, CHUNK - 1, CHUNK, folded - 1, folded, RING_SLOTS - 1] {
            let hs = NVIDIA_HOST - folded + (i % folded);
            assert!(hs >= NVIDIA_HOST - folded && hs < NVIDIA_HOST, "fixed-fold host slot {hs} out of [{}..{NVIDIA_HOST})", NVIDIA_HOST - folded);
        }

        // Dynamic chunk ring (`ring::Chunks`, the default folded path) cycled across all 216 game
        // chunks with realistic bottom usage (persistent + live raw twins + gfx reserve).
        const BOTTOM_SLOTS: usize = 260_000;
        struct CapModel {
            completed: Cell<u64>,
            handed: Cell<u64>,
        }
        impl ring::Tokens for CapModel {
            fn done(&self, t: u64) -> bool {
                ring::reached(self.completed.get(), t)
            }
            fn coming(&self, t: u64) -> bool {
                ring::reached(self.handed.get(), t)
            }
            fn takes(&self, _rec: usize) -> Option<u32> {
                Some(1)
            }
            fn room(&self, chunks: usize) -> bool {
                BOTTOM_SLOTS <= NVIDIA_HOST.saturating_sub(chunks * CHUNK)
            }
        }

        let max_host_chunks = GAME_CHUNKS.min(NVIDIA_HOST / CHUNK);
        let chunks = ring::Chunks::new(GAME_CHUNKS, max_host_chunks);
        let model = CapModel { completed: Cell::new(0), handed: Cell::new(0) };
        let max_fit_chunks = (NVIDIA_HOST - BOTTOM_SLOTS) / CHUNK;
        assert!(max_fit_chunks < GAME_CHUNKS, "test must force chunk recycling under 1M cap");

        let mut live: HashMap<usize, usize> = HashMap::new();
        let slot_table: Vec<AtomicU32> = (0..RING_SLOTS).map(|_| AtomicU32::new(u32::MAX)).collect();
        let mut token = 1u64;

        // Allocate all 216 game chunks in rolling windows of 96 concurrent live chunks, retiring
        // and completing older chunks so host chunks recycle cleanly below 1,000,000.
        for g in 0..GAME_CHUNKS {
            if live.len() >= 96 {
                let oldest = g - 96;
                let t = token;
                token += 1;
                model.handed.set(t);
                model.completed.set(t);
                chunks.retired(&[(oldest, 0x1000 + oldest * 88, 1, t)], &model);
                live.remove(&oldest);
            }
            let h = chunks.host_of(g, &model, &|gg, hh| {
                let first = NVIDIA_HOST - (hh + 1) * CHUNK;
                for i in 0..CHUNK {
                    slot_table[gg * CHUNK + i].store((first + i) as u32, Relaxed);
                }
            });
            let first = NVIDIA_HOST - (h + 1) * CHUNK;
            let last = first + CHUNK;
            assert!(first >= BOTTOM_SLOTS, "host chunk {h} [{first}, {last}) overlapped bottom slots ({BOTTOM_SLOTS})");
            assert!(last <= NVIDIA_HOST, "host chunk {h} [{first}, {last}) exceeded 1M heap cap");
            assert!(!live.values().any(|&other_h| other_h == h), "concurrent game chunks aliased host chunk {h}");
            live.insert(g, h);
        }

        // Every live chunk has distinct host slots, and every slot in the ring table was populated < 1M.
        let unique_hosts: HashSet<usize> = live.values().copied().collect();
        assert_eq!(unique_hosts.len(), live.len());
        assert!(slot_table.iter().all(|hs| {
            let v = hs.load(Relaxed) as usize;
            v >= BOTTOM_SLOTS && v < NVIDIA_HOST
        }));

        // Retire all remaining live chunks and verify top-down shrink releases host chunks back to 0.
        let remaining: Vec<_> = live.keys().copied().map(|g| {
            let t = token;
            token += 1;
            model.handed.set(t);
            model.completed.set(t);
            (g, 0x1000 + g * 88, 1u32, t)
        }).collect();
        chunks.retired(&remaining, &model);
        assert_eq!(chunks.count(), 0, "all retired chunks must shrink back to 0");
    }

    /// Sharded `OWNERS` preserves exact `set_owner` / `carry_owner` / `owner` / `dim` behavior
    /// across both same-shard and cross-shard handle pairs.
    #[test]
    fn sharded_owners_track_and_carry_across_shards() {
        let a = 0x5500_0000usize;
        let b = 0x5500_0020usize; // adjacent slot (different shard)
        let c = a + SHARDS * RECORD; // likely different or same shard depending on hash
        set_owner(a, 0xDEAD_BEEF, 4);
        assert_eq!(owner(a), 0xDEAD_BEEF);
        assert_eq!(dim(a), Some(4));

        carry_owner(b, a);
        assert_eq!(owner(b), 0xDEAD_BEEF);
        assert_eq!(dim(b), Some(4));

        carry_owner(c, b);
        assert_eq!(owner(c), 0xDEAD_BEEF);
        assert_eq!(dim(c), Some(4));

        // Carrying from an unowned source removes the destination entry.
        let unowned = 0x5500_FFC0usize;
        carry_owner(b, unowned);
        assert_eq!(owner(b), 0);
        assert_eq!(dim(b), None);

        // Self-carry (guaranteed same shard) keeps the entry intact.
        carry_owner(a, a);
        assert_eq!(owner(a), 0xDEAD_BEEF);
        assert_eq!(dim(a), Some(4));
    }

    /// Regression test for the `retain_ring_twin` double-counted `ring_len` bug: on an unfolded
    /// 2^21-slot host heap (`ring_base = 2_097_152 - 884_736 = 1_212_416`), ring-slot raw twins
    /// must be retained whenever `ring_base - next > 65_536` (avoiding millions of `spare.lock()`
    /// round-trips), and stop retaining once `next` approaches `ring_base - 65_536`, for non-ring
    /// slots, or on smaller heaps.
    #[test]
    fn retain_ring_twin_for_triggers_on_unfolded_2m_heap_with_headroom() {
        const HOST_2M: usize = 1 << 21; // 2,097,152
        const RING_LEN: u32 = 884_736;
        const RING_BASE: u32 = (HOST_2M as u32) - RING_LEN; // 1,212,416

        // Typical steady-state bottom usage (~301k persistent + twins): plenty of headroom -> retain.
        assert!(Views::retain_ring_twin_for(true, HOST_2M, RING_BASE, 301_802));
        // Just above the 65,536 safety margin -> still retains.
        assert!(Views::retain_ring_twin_for(true, HOST_2M, RING_BASE, RING_BASE - 65_537));
        // At or inside the 65,536 safety margin -> stops retaining so `spare` recycles slots.
        assert!(!Views::retain_ring_twin_for(true, HOST_2M, RING_BASE, RING_BASE - 65_536));
        assert!(!Views::retain_ring_twin_for(true, HOST_2M, RING_BASE, RING_BASE));
        // Non-ring slots never use ring-twin retention (they still recycle via `spare`).
        assert!(!Views::retain_ring_twin_for(false, HOST_2M, RING_BASE, 301_802));
        // Smaller (1M) heaps do not retain ring twins.
        assert!(!Views::retain_ring_twin_for(true, 1_000_000, 700_000, 100_000));
    }
}
