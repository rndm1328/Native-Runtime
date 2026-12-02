//! Shared tier-2 aliasing heaps for overlapping twinned depth textures and their colour UAV twins
//! (opt-in via `VICTORY_DEPTH_ALIAS=1`; default off).
//!
//! When multiple depth-stencil textures of different shapes are created over the same virtual
//! address slot (for example cube, 2D, and array-slice views of a shadow-atlas slot), allocating
//! each parent depth texture and its colour twin as independent committed resources pays `N`x
//! VRAM for both parents and twins.
//!
//! This module pairs each anchored virtual-address chunk with two separate tier-2 `DEFAULT`
//! `ID3D12Heap`s — one for parent depth textures (`"the game's resources"`) and one for their
//! single-plane colour UAV twins (`"gfx: depth twins"`). Separating the parent and twin heaps
//! guarantees a depth texture and its own colour twin never alias each other during
//! `depth <-> twin` sync copies, while overlapping sibling shapes at the same virtual address
//! alias cleanly in both heaps. A per-chunk interval check forbids placing any resource whose PC
//! `GetResourceAllocationInfo3` footprint would overlap any distinct sibling virtual address,
//! falling back to committed allocation whenever that invariant cannot be satisfied.
//!
//! Aliasing ownership and re-initialisation are tracked strictly in **submission order** (never
//! mutated globally at multi-threaded command-list record time):
//! - During recording, each PC command list tracks intra-list ownership (`ListAliasRec`):
//!   - First touch of an aliased resource on unowned local pages is recorded in `first_uses` for
//!     submission-order resolution in `layouts::fixup`.
//!   - Switching between overlapping siblings *within the same list* triggers an immediate inline
//!     re-initialisation (`UNDEFINED -> DEPTH_STENCIL_WRITE` with `DISCARD` for depth parents,
//!     `UNDEFINED -> UNORDERED_ACCESS` for colour twins).
//! - At submission (`layouts::fixup`, serialised globally under `layouts::ORDER`), `first_uses` is
//!   checked against `SUBMITTED_OWNERS` (even when the queue is `held`), emitting whole-resource
//!   `UNDEFINED + DISCARD` (depth) or `UNDEFINED` (twin) before the list whenever another sibling
//!   owns those heap pages, and waiting on evicted siblings' queue stamps across queues.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Bound;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::{Interface, HRESULT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::twin;

const ALIGN_64K: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
const DEFAULT_CHUNK_BYTES: u64 = 64 << 20;
const TAIL_GUARD_MAX: u64 = 9 << 20;

static HEAPS_MADE: host::Counter = host::Counter::new("gfx: shared depth-alias heap pairs made (depth + colour twin, VICTORY_DEPTH_ALIAS=1)");
static PLACED: host::Counter = host::Counter::new("gfx: twinned depth textures placed with their twin on shared depth-alias heaps (VICTORY_DEPTH_ALIAS=1)");
static FALLBACK_OVERLAP: host::Counter = host::Counter::new("gfx: twinned depth textures kept committed (VICTORY_DEPTH_ALIAS=1): PC allocation would overlap distinct VA");
static FALLBACK_OTHER: host::Counter = host::Counter::new("gfx: twinned depth textures kept committed (VICTORY_DEPTH_ALIAS=1): unaligned, oversized, multi-plane or heap unavailable");
pub(crate) static ALIAS_REINITS: host::Counter = host::Counter::new("gfx: aliased depth textures re-initialised with UNDEFINED+DISCARD on activation (VICTORY_DEPTH_ALIAS=1)");
pub(crate) static TWIN_REINITS: host::Counter = host::Counter::new("gfx: aliased depth twins synchronised with UNDEFINED barrier on activation (VICTORY_DEPTH_ALIAS=1)");
pub(crate) static INTRA_REINITS: host::Counter = host::Counter::new("gfx: aliased depth/twin intra-list re-initialisations emitted inline (VICTORY_DEPTH_ALIAS=1)");
pub(crate) static COMPUTE_INTRA_SKIP: host::Counter = host::Counter::new("gfx: aliased depth intra-list re-initialisations skipped on non-direct command list (VICTORY_DEPTH_ALIAS=1)");
pub(crate) static GLOBAL_FLUSHES: host::Counter = host::Counter::new("gfx: global cache-flush barriers emitted ahead of aliased depth/twin activation (VICTORY_DEPTH_ALIAS=1)");
pub(crate) static CROSS_QUEUE_WAITS: host::Counter = host::Counter::new("gfx: cross-queue fence waits emitted for evicted aliased depth/twin siblings (VICTORY_DEPTH_ALIAS=1)");

/// Emit a full GPU cache flush and execution barrier (`D3D12_GLOBAL_BARRIER` with `SYNC_ALL ->
/// SYNC_ALL`, `ACCESS_COMMON -> ACCESS_COMMON`) immediately before activating an aliased resource.
///
/// Under Enhanced Barriers, a `LayoutBefore = UNDEFINED, AccessBefore = NO_ACCESS` texture
/// barrier on the newly-activated resource does not flush dirty DB/HTILE/UAV/L2 lines belonging
/// to the evicted overlapping sibling. Issuing this global barrier in its own `Barrier()` call
/// drains all prior writes on the active queue before the new resource's metadata/data is touched.
pub(crate) fn emit_global_flush(list: &ID3D12GraphicsCommandList7) {
    GLOBAL_FLUSHES.hit();
    let gb = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &gb },
    };
    unsafe { list.Barrier(&[group]) };
}

/// Fast-path count of live placed depth+twin resources tracked here. When 0, hot barrier paths
/// pay only a single atomic load.
static LIVE_RESOURCES: AtomicUsize = AtomicUsize::new(0);
/// Fast-path count of PC lists that currently hold a `ListAliasRec`.
static LIST_ALIAS_LIVE: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static TEST_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0 = env, 1 = off, 2 = on
#[cfg(test)]
static TEST_ANY_VA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TEST_CHUNK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn test_set_config(enabled: Option<bool>, any_va: bool, chunk_bytes: u64) {
    TEST_ENABLED.store(
        match enabled {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Release,
    );
    TEST_ANY_VA.store(any_va, Release);
    TEST_CHUNK_BYTES.store(chunk_bytes, Release);
}

pub(crate) fn on() -> bool {
    #[cfg(test)]
    match TEST_ENABLED.load(Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DEPTH_ALIAS").as_deref() == Ok("1"))
}

fn chunk_bytes() -> u64 {
    #[cfg(test)]
    {
        let custom = TEST_CHUNK_BYTES.load(Acquire);
        if custom != 0 {
            return custom;
        }
    }
    DEFAULT_CHUNK_BYTES
}

fn va_eligible(va: u64) -> bool {
    if va == 0 || va % ALIGN_64K != 0 {
        return false;
    }
    #[cfg(test)]
    if TEST_ANY_VA.load(Acquire) {
        return true;
    }
    mem::region_what_at(va as usize) == "write-only pool"
}

/// Whether `(va, d)` should attempt paired depth+twin placement on shared aliasing heaps.
pub(crate) fn wants_pair(va: u64, d: &D3D12_RESOURCE_DESC1) -> bool {
    if !on() || !crate::layouts::on() || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 {
        return false;
    }
    if twin::plane_count(d.Format) != 1 {
        return false;
    }
    va_eligible(va)
}

/// Immutable heap-page span and role for a placed depth parent or colour twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AliasSpan {
    pub(crate) heap_raw: usize,
    pub(crate) lo_page: u32,
    pub(crate) hi_page: u32,
    pub(crate) is_depth: bool,
}

impl AliasSpan {
    #[inline]
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.heap_raw == other.heap_raw && self.lo_page < other.hi_page && other.lo_page < self.hi_page
    }
}

#[derive(Clone)]
struct SlotSpan {
    /// Per-live-resource PC allocation sizes (`alloc.SizeInBytes`) placed at this VA.
    alloc_sizes: Vec<u64>,
    /// End byte offset inside the heap (`offset + max(alloc_sizes)`).
    alloc_end: u64,
}

struct Chunk {
    id: u64,
    va_base: u64,
    /// Exclusive upper VA bound allowed to be placed into this chunk (<= `va_base + bytes`).
    va_limit: u64,
    bytes: u64,
    depth_heap: ID3D12Heap,
    twin_heap: ID3D12Heap,
    depth_slots: BTreeMap<u64, SlotSpan>,
    twin_slots: BTreeMap<u64, SlotSpan>,
    /// Highest VA end (`va + max_alloc`) currently covered by any placed slot in this chunk.
    max_placed_end_va: u64,
    live_pairs: usize,
}
unsafe impl Send for Chunk {}

#[derive(Clone, Copy)]
struct ResMeta {
    chunk_id: u64,
    va: u64,
    alloc_size: u64,
    span: AliasSpan,
}

struct PoolState {
    dev_raw: usize,
    tier2: Option<bool>,
    next_id: u64,
    chunks: Vec<Chunk>,
    by_res: BTreeMap<usize, ResMeta>,
}

impl PoolState {
    const fn new() -> Self {
        Self {
            dev_raw: 0,
            tier2: None,
            next_id: 1,
            chunks: Vec::new(),
            by_res: BTreeMap::new(),
        }
    }
}

static POOL: Mutex<PoolState> = Mutex::new(PoolState::new());

/// Per-PC-list recording state for aliased depth parents and colour twins.
#[derive(Clone)]
pub(crate) struct AliasFirstUse {
    pub(crate) real: usize,
    pub(crate) span: AliasSpan,
    pub(crate) expected_layout: u32,
    pub(crate) already_reinit: bool,
}

#[derive(Clone, Default)]
pub(crate) struct ListAliasRec {
    pub(crate) first_uses: Vec<AliasFirstUse>,
    /// Final intra-list page ownership per heap (`heap_raw -> page_index -> owner_real`).
    pub(crate) local_pages: HashMap<usize, Vec<usize>>,
    /// Distinct aliased resources touched by this list (stamped in `layouts::STAMPS`).
    pub(crate) touched_reals: Vec<usize>,
}

const LIST_SHARDS: usize = 32;
#[repr(align(64))]
struct ListAliasShard(Mutex<Option<HashMap<usize, Arc<ListAliasRec>>>>);
impl ListAliasShard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}
static LIST_ALIAS: [ListAliasShard; LIST_SHARDS] = [const { ListAliasShard::new() }; LIST_SHARDS];

#[inline]
fn list_shard(pc: usize) -> &'static Mutex<Option<HashMap<usize, Arc<ListAliasRec>>>> {
    let h = (pc as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59;
    &LIST_ALIAS[h as usize & (LIST_SHARDS - 1)].0
}

/// Submission-order heap page owners: `heap_raw -> page_index -> current_owner_real` (`0` = none).
/// Accessed strictly under `layouts::ORDER` during `layouts::fixup`, plus cleanup on deferred
/// resource release and device reset (never nested with `POOL`).
static SUBMITTED_OWNERS: Mutex<Option<HashMap<usize, Vec<usize>>>> = Mutex::new(None);

/// Submission-time aliasing resolution returned to `layouts::fixup`.
pub(crate) struct SubmitAliasPlan {
    /// Resources needing whole-resource re-init before the list: `(real, is_depth, expected_layout)`.
    pub(crate) reinits: Vec<(usize, bool, u32)>,
    /// Distinct previous owners evicted from their shared heap pages by this list (for cross-queue
    /// `STAMPS` waits in `layouts::run_across`).
    pub(crate) evicted: Vec<usize>,
}

fn check_tier2(dev: &ID3D12Device) -> bool {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            &mut opts as *mut _ as *mut c_void,
            std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0
}

/// Verify that placing a resource of `alloc_size` bytes at `va` (`off = va - va_base`) never
/// overlaps the PC heap footprint of ANY distinct VA (`other_va != va`) in `slots`.
/// Same-VA siblings (`other_va == va`) are the only resources permitted to alias in `depth_alias`.
fn slot_fits(slots: &BTreeMap<u64, SlotSpan>, va_base: u64, va: u64, alloc_size: u64) -> bool {
    let off = va - va_base;
    let end = off.saturating_add(alloc_size);
    // Scan every predecessor VA (`prev_va < va`): no earlier slot's PC footprint may cross `off`
    // (scanning all predecessors catches a large earlier slot spanning across a smaller middle VA).
    for (_, prev) in slots.range(..va) {
        if prev.alloc_end > off {
            return false;
        }
    }
    // Check immediate successor VA (`next_va > va`): our PC footprint must not cross `next_va`.
    if let Some((&next_va, _)) = slots.range((Bound::Excluded(va), Bound::Unbounded)).next() {
        let next_off = next_va - va_base;
        if end > next_off {
            return false;
        }
    }
    true
}

fn record_slot(slots: &mut BTreeMap<u64, SlotSpan>, va_base: u64, va: u64, alloc_size: u64) {
    let off = va - va_base;
    let end = off.saturating_add(alloc_size);
    slots
        .entry(va)
        .and_modify(|s| {
            s.alloc_sizes.push(alloc_size);
            s.alloc_end = s.alloc_end.max(end);
        })
        .or_insert_with(|| SlotSpan { alloc_sizes: vec![alloc_size], alloc_end: end });
}

fn remove_slot(slots: &mut BTreeMap<u64, SlotSpan>, va_base: u64, va: u64, alloc_size: u64) {
    if let Some(s) = slots.get_mut(&va) {
        if let Some(pos) = s.alloc_sizes.iter().position(|&sz| sz == alloc_size) {
            s.alloc_sizes.swap_remove(pos);
        } else {
            s.alloc_sizes.pop();
        }
        if s.alloc_sizes.is_empty() {
            slots.remove(&va);
        } else {
            let max_sz = s.alloc_sizes.iter().copied().max().unwrap_or(0);
            s.alloc_end = (va - va_base).saturating_add(max_sz);
        }
    }
}

fn recompute_max_placed_end_va(c: &mut Chunk) {
    let max_end_off = c
        .depth_slots
        .values()
        .chain(c.twin_slots.values())
        .map(|s| s.alloc_end)
        .max()
        .unwrap_or(0);
    c.max_placed_end_va = c.va_base.saturating_add(max_end_off);
}

fn make_default_heap(dev: &ID3D12Device, bytes: u64, ledger_owner: &'static str) -> Option<ID3D12Heap> {
    let hd = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: ALIGN_64K,
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut h: Option<ID3D12Heap> = None;
    match unsafe { dev.CreateHeap(&hd, &mut h) } {
        Ok(()) => h.map(|h| {
            mem::ledger::heap(ledger_owner, &h);
            h
        }),
        Err(e) => {
            host::log!("gfx: shared depth-alias heap ({} MiB, {ledger_owner}) refused: {e}", bytes >> 20);
            None
        }
    }
}

/// Reset per-list and submission-order aliasing tables when the D3D12 device changes (tests).
pub(crate) fn reset_submit_state() {
    for shard in &LIST_ALIAS {
        if let Some(m) = shard.0.lock().unwrap().as_mut() {
            m.clear();
        }
    }
    LIST_ALIAS_LIVE.store(0, Release);
    if let Some(m) = SUBMITTED_OWNERS.lock().unwrap().as_mut() {
        m.clear();
    }
}

/// Attempt to create a twinned depth parent and its single-plane colour twin as placed resources
/// on paired tier-2 `DEFAULT` aliasing heaps anchored to `va`.
///
/// On `Ok(Some((depth_raw, twin)))`, both resources are already registered in `SHARED_AREA_SPANS`
/// and this module's span table, and `layouts::made` has been called on the twin (`depth_raw`'s
/// layout is registered by `dev_create_at` as usual). On `Ok(None)`, the caller falls back cleanly
/// to standard committed allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_create_pair(
    dev: &ID3D12Device10,
    va: u64,
    _game_len: u64,
    depth_desc: &D3D12_RESOURCE_DESC1,
    depth_layout: D3D12_BARRIER_LAYOUT,
    depth_clear: *const D3D12_CLEAR_VALUE,
    depth_casts: &[DXGI_FORMAT],
) -> Result<Option<(*mut c_void, twin::Twin)>, HRESULT> {
    let Some((plane, twin_fmt)) = twin::single_plane_of(depth_desc.Format) else {
        FALLBACK_OTHER.hit();
        return Ok(None);
    };
    let twin_desc = D3D12_RESOURCE_DESC1 {
        Format: twin_fmt,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Alignment: 0,
        ..*depth_desc
    };
    let dev_base: ID3D12Device = match dev.cast() {
        Ok(d) => d,
        Err(_) => {
            FALLBACK_OTHER.hit();
            return Ok(None);
        }
    };
    let depth_alloc = crate::allocation_of(&dev_base, &[*depth_desc]);
    let twin_alloc = crate::allocation_of(&dev_base, &[twin_desc]);
    let max_alloc = depth_alloc.SizeInBytes.max(twin_alloc.SizeInBytes);
    let cap = chunk_bytes();
    if depth_alloc.SizeInBytes == u64::MAX
        || twin_alloc.SizeInBytes == u64::MAX
        || depth_alloc.Alignment == 0
        || twin_alloc.Alignment == 0
        || max_alloc == 0
        || max_alloc > cap
    {
        FALLBACK_OTHER.hit();
        return Ok(None);
    }

    let mut reset_needed = false;
    let mut st = POOL.lock().unwrap();
    let dev_raw = dev_base.as_raw() as usize;
    if st.dev_raw != dev_raw {
        st.dev_raw = dev_raw;
        st.tier2 = Some(check_tier2(&dev_base));
        st.chunks.clear();
        st.by_res.clear();
        LIVE_RESOURCES.store(0, Release);
        reset_needed = true;
    }
    if st.tier2 != Some(true) {
        drop(st);
        if reset_needed {
            reset_submit_state();
        }
        FALLBACK_OTHER.hit();
        return Ok(None);
    }

    // Tail headroom guard for unseen VAs: when a smaller shape (e.g. cube) arrives first at a VA,
    // leave room for larger sibling shapes at the same VA so all shapes stay in the same chunk.
    let tail_guard = max_alloc.saturating_mul(21).div_ceil(8).min(TAIL_GUARD_MAX).max(max_alloc);

    // 1. Check if `va` is already placed in an existing chunk (must reuse that chunk or fall back).
    let existing_va_chunk = st.chunks.iter().position(|c| c.depth_slots.contains_key(&va));
    let chunk_idx = if let Some(idx) = existing_va_chunk {
        let c = &st.chunks[idx];
        let off = va - c.va_base;
        if off % depth_alloc.Alignment != 0
            || off % twin_alloc.Alignment != 0
            || off.saturating_add(depth_alloc.SizeInBytes) > c.bytes
            || off.saturating_add(twin_alloc.SizeInBytes) > c.bytes
        {
            drop(st);
            if reset_needed {
                reset_submit_state();
            }
            FALLBACK_OTHER.hit();
            return Ok(None);
        }
        if !slot_fits(&c.depth_slots, c.va_base, va, depth_alloc.SizeInBytes)
            || !slot_fits(&c.twin_slots, c.va_base, va, twin_alloc.SizeInBytes)
        {
            drop(st);
            if reset_needed {
                reset_submit_state();
            }
            FALLBACK_OVERLAP.hit();
            return Ok(None);
        }
        idx
    } else if let Some(idx) = st.chunks.iter().position(|c| {
        if va < c.va_base || va >= c.va_limit {
            return false;
        }
        let off = va - c.va_base;
        let avail = c.va_limit - va;
        off % depth_alloc.Alignment == 0
            && off % twin_alloc.Alignment == 0
            && max_alloc <= avail
            && tail_guard.min(c.bytes) <= avail
    }) {
        let c = &st.chunks[idx];
        if !slot_fits(&c.depth_slots, c.va_base, va, depth_alloc.SizeInBytes)
            || !slot_fits(&c.twin_slots, c.va_base, va, twin_alloc.SizeInBytes)
        {
            drop(st);
            if reset_needed {
                reset_submit_state();
            }
            FALLBACK_OVERLAP.hit();
            return Ok(None);
        }
        idx
    } else {
        // 2. Allocate a new chunk anchored at `va`, ensuring no overlap with existing chunks.
        let mut insert_at = st.chunks.len();
        for (i, c) in st.chunks.iter().enumerate() {
            if c.va_base > va {
                insert_at = i;
                break;
            }
        }
        if insert_at > 0 {
            let prev = &mut st.chunks[insert_at - 1];
            if va < prev.max_placed_end_va {
                drop(st);
                if reset_needed {
                    reset_submit_state();
                }
                FALLBACK_OVERLAP.hit();
                return Ok(None);
            }
            if va < prev.va_limit {
                prev.va_limit = va;
            }
        }
        let mut new_bytes = cap;
        if insert_at < st.chunks.len() {
            let next_base = st.chunks[insert_at].va_base;
            let room = next_base.saturating_sub(va) & !(ALIGN_64K - 1);
            if room < max_alloc {
                drop(st);
                if reset_needed {
                    reset_submit_state();
                }
                FALLBACK_OVERLAP.hit();
                return Ok(None);
            }
            new_bytes = new_bytes.min(room);
        }
        let Some(depth_heap) = make_default_heap(&dev_base, new_bytes, "the game's resources") else {
            drop(st);
            if reset_needed {
                reset_submit_state();
            }
            FALLBACK_OTHER.hit();
            return Ok(None);
        };
        let Some(twin_heap) = make_default_heap(&dev_base, new_bytes, "gfx: depth twins") else {
            drop(depth_heap);
            drop(st);
            if reset_needed {
                reset_submit_state();
            }
            FALLBACK_OTHER.hit();
            return Ok(None);
        };
        let id = st.next_id;
        st.next_id += 1;
        HEAPS_MADE.hit();
        host::log!(
            "gfx: shared depth-alias heap pair #{id} anchored at {va:#x}: {} MiB depth + {} MiB twin (VICTORY_DEPTH_ALIAS=1)",
            new_bytes >> 20,
            new_bytes >> 20
        );
        st.chunks.insert(
            insert_at,
            Chunk {
                id,
                va_base: va,
                va_limit: va.saturating_add(new_bytes),
                bytes: new_bytes,
                depth_heap,
                twin_heap,
                depth_slots: BTreeMap::new(),
                twin_slots: BTreeMap::new(),
                max_placed_end_va: va,
                live_pairs: 0,
            },
        );
        insert_at
    };

    let c = &mut st.chunks[chunk_idx];
    let offset = va - c.va_base;
    let cast_ptr = if depth_casts.is_empty() { std::ptr::null() } else { depth_casts.as_ptr() };

    let mut depth_raw = std::ptr::null_mut();
    let hr_d = unsafe {
        (Interface::vtable(dev).CreatePlacedResource2)(
            dev.as_raw(),
            c.depth_heap.as_raw(),
            offset,
            depth_desc,
            depth_layout,
            depth_clear,
            depth_casts.len() as u32,
            cast_ptr,
            &ID3D12Resource::IID,
            &mut depth_raw,
        )
    };
    if hr_d.is_err() || depth_raw.is_null() {
        drop(st);
        if reset_needed {
            reset_submit_state();
        }
        FALLBACK_OTHER.hit();
        return Ok(None);
    }

    let mut twin_raw = std::ptr::null_mut();
    let hr_t = unsafe {
        (Interface::vtable(dev).CreatePlacedResource2)(
            dev.as_raw(),
            c.twin_heap.as_raw(),
            offset,
            &twin_desc,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            std::ptr::null(),
            0,
            std::ptr::null(),
            &ID3D12Resource::IID,
            &mut twin_raw,
        )
    };
    if hr_t.is_err() || twin_raw.is_null() {
        unsafe { drop(ID3D12Resource::from_raw(depth_raw)) };
        drop(st);
        if reset_needed {
            reset_submit_state();
        }
        FALLBACK_OTHER.hit();
        return Ok(None);
    }

    record_slot(&mut c.depth_slots, c.va_base, va, depth_alloc.SizeInBytes);
    record_slot(&mut c.twin_slots, c.va_base, va, twin_alloc.SizeInBytes);
    c.max_placed_end_va = c.max_placed_end_va.max(va.saturating_add(max_alloc));
    c.live_pairs += 1;

    let chunk_id = c.id;
    let depth_heap_raw = c.depth_heap.as_raw() as usize;
    let twin_heap_raw = c.twin_heap.as_raw() as usize;
    let depth_lo = (offset >> 16) as u32;
    let depth_hi = offset.saturating_add(depth_alloc.SizeInBytes).div_ceil(ALIGN_64K) as u32;
    let twin_lo = (offset >> 16) as u32;
    let twin_hi = offset.saturating_add(twin_alloc.SizeInBytes).div_ceil(ALIGN_64K) as u32;

    st.by_res.insert(
        depth_raw as usize,
        ResMeta {
            chunk_id,
            va,
            alloc_size: depth_alloc.SizeInBytes,
            span: AliasSpan { heap_raw: depth_heap_raw, lo_page: depth_lo, hi_page: depth_hi, is_depth: true },
        },
    );
    st.by_res.insert(
        twin_raw as usize,
        ResMeta {
            chunk_id,
            va,
            alloc_size: twin_alloc.SizeInBytes,
            span: AliasSpan { heap_raw: twin_heap_raw, lo_page: twin_lo, hi_page: twin_hi, is_depth: false },
        },
    );
    LIVE_RESOURCES.store(st.by_res.len(), Release);
    drop(st);
    if reset_needed {
        reset_submit_state();
    }

    crate::shared_area_add(depth_raw as usize, depth_heap_raw, offset, depth_alloc.SizeInBytes);
    crate::shared_area_add(twin_raw as usize, twin_heap_raw, offset, twin_alloc.SizeInBytes);
    crate::layouts::made(twin_raw, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32);

    let twin_res = unsafe { ID3D12Resource::from_raw(twin_raw) };
    let tw = twin::from_placed_plane(plane, twin_fmt, twin_res, depth_desc);
    PLACED.hit();
    Ok(Some((depth_raw, tw)))
}

#[inline]
pub(crate) fn any_live() -> bool {
    LIVE_RESOURCES.load(Acquire) != 0
}

pub(crate) fn span_of(real: usize) -> Option<AliasSpan> {
    if !any_live() {
        return None;
    }
    POOL.lock().unwrap().by_res.get(&real).map(|m| m.span)
}

pub(crate) fn is_tracked(real: usize) -> bool {
    span_of(real).is_some()
}

pub(crate) fn is_aliased_depth(real: usize) -> bool {
    span_of(real).is_some_and(|s| s.is_depth)
}

/// Whether `reals` contains any two distinct `depth_alias`-tracked resources whose heap spans overlap.
pub(crate) fn has_overlapping_pair(reals: &[usize]) -> bool {
    if !any_live() || reals.len() < 2 {
        return false;
    }
    let st = POOL.lock().unwrap();
    let mut seen: Vec<(usize, AliasSpan)> = Vec::new();
    for &r in reals {
        let Some(m) = st.by_res.get(&r) else { continue };
        for &(prev_r, prev_s) in &seen {
            if prev_r != r && prev_s.overlaps(&m.span) {
                return true;
            }
        }
        if !seen.iter().any(|&(pr, _)| pr == r) {
            seen.push((r, m.span));
        }
    }
    false
}

/// Clear per-list alias tracking when PC list `pc` starts a fresh recording (`layouts::begin`).
pub(crate) fn begin_list(pc: usize) {
    if LIST_ALIAS_LIVE.load(Acquire) == 0 {
        return;
    }
    let mut g = list_shard(pc).lock().unwrap();
    if let Some(m) = g.as_mut() {
        if m.remove(&pc).is_some() {
            LIST_ALIAS_LIVE.fetch_sub(1, Release);
        }
    }
}

/// Record a touch of `depth_alias`-managed resource `real` on PC list `pc`.
///
/// Returns `Some((span, intra_reinit_needed))` if `real` is tracked by `depth_alias`, or `None`
/// otherwise:
/// - `intra_reinit_needed == true` means a different overlapping sibling ALREADY ran earlier in
///   THIS command list `pc`, so the caller must emit an inline `UNDEFINED (+ DISCARD for depth)`
///   re-initialisation barrier right now (and `real` is NOT added to `first_uses`).
/// - `intra_reinit_needed == false` means either `real` already owns these pages in `pc`, or this
///   is `real`'s first touch on unowned pages in `pc` (recorded in `first_uses` for submit-time
///   resolution in `layouts::fixup`).
pub(crate) fn record_touch(pc: usize, real: usize, expected_layout: u32, already_reinit: bool) -> Option<(AliasSpan, bool)> {
    let span = span_of(real)?;
    let mut g = list_shard(pc).lock().unwrap();
    let map = g.get_or_insert_with(Default::default);
    let fresh_list = !map.contains_key(&pc);
    let rec = Arc::make_mut(map.entry(pc).or_default());
    if fresh_list {
        LIST_ALIAS_LIVE.fetch_add(1, Release);
    }

    let pages = rec.local_pages.entry(span.heap_raw).or_default();
    let (lo, hi) = (span.lo_page as usize, span.hi_page as usize);
    if pages.len() < hi {
        pages.resize(hi, 0);
    }
    let mut had_other = false;
    let mut all_self = true;
    for slot in &mut pages[lo..hi] {
        let old = *slot;
        if old != real {
            all_self = false;
            if old != 0 {
                had_other = true;
            }
            *slot = real;
        }
    }
    if !rec.touched_reals.contains(&real) {
        rec.touched_reals.push(real);
    }
    if had_other {
        INTRA_REINITS.hit();
        return Some((span, true));
    }
    if !all_self && !rec.first_uses.iter().any(|u| u.real == real) {
        rec.first_uses.push(AliasFirstUse { real, span, expected_layout, already_reinit });
    }
    Some((span, false))
}

/// Snapshot of PC list `pc`'s alias record for `layouts::fixup`.
pub(crate) fn list_rec(pc: usize) -> Option<Arc<ListAliasRec>> {
    if LIST_ALIAS_LIVE.load(Acquire) == 0 {
        return None;
    }
    list_shard(pc).lock().unwrap().as_ref().and_then(|m| m.get(&pc).cloned())
}

/// Resolve `rec` against submission-order heap ownership under `layouts::ORDER` and update
/// `SUBMITTED_OWNERS` to `rec`'s final page ownership.
pub(crate) fn resolve_at_submit(rec: &ListAliasRec) -> SubmitAliasPlan {
    let mut reinits: Vec<(usize, bool, u32)> = Vec::new();
    let mut evicted: Vec<usize> = Vec::new();
    let mut g = SUBMITTED_OWNERS.lock().unwrap();
    let owners = g.get_or_insert_with(Default::default);

    // 1. Check every `first_use`: if `u.real` does not own ALL of its heap pages in submission
    // order (never initialised or evicted by another sibling), schedule pre-list re-init (unless
    // the list's own first barrier already performs whole-resource UNDEFINED+DISCARD).
    for u in &rec.first_uses {
        let pages = owners.entry(u.span.heap_raw).or_default();
        let (lo, hi) = (u.span.lo_page as usize, u.span.hi_page as usize);
        if pages.len() < hi {
            pages.resize(hi, 0);
        }
        let mut owned_all = true;
        for &slot in &pages[lo..hi] {
            if slot != u.real {
                owned_all = false;
                if slot != 0 && !evicted.contains(&slot) {
                    evicted.push(slot);
                }
            }
        }
        if !owned_all && !u.already_reinit {
            if u.span.is_depth {
                ALIAS_REINITS.hit();
            } else {
                TWIN_REINITS.hit();
            }
            reinits.push((u.real, u.span.is_depth, u.expected_layout));
        }
    }

    // 2. Apply `rec.local_pages` (the list's final page ownership after all intra-list switches)
    // atomically onto `SUBMITTED_OWNERS` and collect any further evicted prior owners.
    for (&heap_raw, local) in &rec.local_pages {
        let pages = owners.entry(heap_raw).or_default();
        if pages.len() < local.len() {
            pages.resize(local.len(), 0);
        }
        for (idx, &owner) in local.iter().enumerate() {
            if owner != 0 {
                let old = pages[idx];
                if old != 0 && old != owner && !evicted.contains(&old) {
                    evicted.push(old);
                }
                pages[idx] = owner;
            }
        }
    }

    SubmitAliasPlan { reinits, evicted }
}

/// Unregister a released placed depth parent or colour twin **after GPU completion** (called from
/// `Held::drop` on `gfx-dropper` while `ID3D12Resource` COM refs are still held, preventing ABA
/// address reuse). If its chunk's live pair count drops to zero, returns the chunk's
/// `[depth_heap, twin_heap]` so the caller drops them after the placed resources drop.
pub(crate) fn on_resource_released(real: usize) -> Vec<ID3D12Heap> {
    if !any_live() {
        return Vec::new();
    }
    let mut retired_heaps = Vec::new();
    let mut retired_heap_raws: Vec<usize> = Vec::new();
    let meta = {
        let mut st = POOL.lock().unwrap();
        let Some(meta) = st.by_res.remove(&real) else {
            return Vec::new();
        };
        LIVE_RESOURCES.store(st.by_res.len(), Release);
        if let Some(pos) = st.chunks.iter().position(|c| c.id == meta.chunk_id) {
            let empty = {
                let c = &mut st.chunks[pos];
                let va_base = c.va_base;
                if meta.span.is_depth {
                    remove_slot(&mut c.depth_slots, va_base, meta.va, meta.alloc_size);
                    c.live_pairs = c.live_pairs.saturating_sub(1);
                } else {
                    remove_slot(&mut c.twin_slots, va_base, meta.va, meta.alloc_size);
                }
                recompute_max_placed_end_va(c);
                c.live_pairs == 0 && c.depth_slots.is_empty() && c.twin_slots.is_empty()
            };
            if empty {
                let c = st.chunks.remove(pos);
                retired_heap_raws.push(c.depth_heap.as_raw() as usize);
                retired_heap_raws.push(c.twin_heap.as_raw() as usize);
                retired_heaps.push(c.depth_heap);
                retired_heaps.push(c.twin_heap);
            }
        }
        meta
    };

    // Clean `SUBMITTED_OWNERS` off `POOL` lock (strict lock order: never nested).
    if let Some(owners) = SUBMITTED_OWNERS.lock().unwrap().as_mut() {
        for h in retired_heap_raws {
            owners.remove(&h);
        }
        if let Some(pages) = owners.get_mut(&meta.span.heap_raw) {
            let lo = (meta.span.lo_page as usize).min(pages.len());
            let hi = (meta.span.hi_page as usize).min(pages.len());
            for slot in &mut pages[lo..hi] {
                if *slot == real {
                    *slot = 0;
                }
            }
        }
    }

    if meta.span.is_depth {
        crate::dsv_aliased_forget_res(real);
    }

    retired_heaps
}

#[cfg(test)]
pub(crate) fn test_stats() -> (usize, u64, u64, u64) {
    let st = POOL.lock().unwrap();
    (st.chunks.len(), PLACED.get(), FALLBACK_OVERLAP.get(), ALIAS_REINITS.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_fits_rejects_distinct_va_pc_overrun_and_multi_predecessor_span() {
        let va_base = 0x10_0000_0000u64;
        let mut slots: BTreeMap<u64, SlotSpan> = BTreeMap::new();
        // Place a large 8 MiB allocation at va_base + 0.
        record_slot(&mut slots, va_base, va_base, 8 << 20);
        // Same-VA sibling aliases cleanly.
        assert!(slot_fits(&slots, va_base, va_base, 8 << 20));
        // Distinct VA inside the 8 MiB footprint (e.g. +4 MiB) MUST be rejected even when
        // game_len == alloc_size (regression for the old `P && !P` dead-code bug).
        assert!(!slot_fits(&slots, va_base, va_base + (4 << 20), 2 << 20));
        // Distinct VA at +8 MiB (disjoint) fits cleanly.
        assert!(slot_fits(&slots, va_base, va_base + (8 << 20), 2 << 20));
        record_slot(&mut slots, va_base, va_base + (8 << 20), 2 << 20);
        // Successor check: placing a 3 MiB sibling at +8 MiB overruns +10 MiB if something sits at +10 MiB.
        assert!(slot_fits(&slots, va_base, va_base + (10 << 20), 1 << 20));
        record_slot(&mut slots, va_base, va_base + (10 << 20), 1 << 20);
        assert!(!slot_fits(&slots, va_base, va_base + (8 << 20), 3 << 20));

        // Multi-predecessor overrun: large slot at 0 (16 MiB) + small slot at 1 MiB (64 KiB, forced
        // into map to simulate an anomalous intermediate entry) -> slot at 4 MiB still sees 0's 16 MiB!
        let mut multi: BTreeMap<u64, SlotSpan> = BTreeMap::new();
        record_slot(&mut multi, va_base, va_base, 16 << 20);
        record_slot(&mut multi, va_base, va_base + (1 << 20), 64 << 10);
        assert!(!slot_fits(&multi, va_base, va_base + (4 << 20), 64 << 10));

        // Removal recomputes alloc_end accurately when the larger sibling leaves.
        let mut shrunk: BTreeMap<u64, SlotSpan> = BTreeMap::new();
        record_slot(&mut shrunk, va_base, va_base, 8 << 20);
        record_slot(&mut shrunk, va_base, va_base, 2 << 20);
        assert!(!slot_fits(&shrunk, va_base, va_base + (4 << 20), 1 << 20));
        remove_slot(&mut shrunk, va_base, va_base, 8 << 20);
        assert!(slot_fits(&shrunk, va_base, va_base + (4 << 20), 1 << 20));
    }
}
