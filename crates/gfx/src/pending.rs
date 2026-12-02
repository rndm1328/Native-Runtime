//! Texture views the game makes at a GPU address before a texture is there (slots 70, 71),
//! or over a texture whose home at that address is later replaced by `stream`.
//!
//! Each distinct `(resource desc, view desc + addr, uav, is_null, addr_epoch)` is interned once
//! into a lock-free chunked slab (`PendingSlot`) keyed by a non-zero 32-bit `pending_id` (`0` =
//! none), stored directly per slot in `Views::slot_pending_id` / `FlatRecord::pending`.
//!
//! - Descriptor copies (`copy_record`, 140M+ calls/run) propagate the 32-bit `pending_id` with a
//!   single atomic load/store (zero global locks, zero `BTreeMap`/`HashSet` updates).
//! - `homes_changed(va, len)` only takes a shared read lock on `ADDR_EPOCHS` (unique texture
//!   addresses only, never handles or ring copies) and advances each overlapped odd epoch to even,
//!   immediately invalidating every persistent, CPU-heap, and ring copy of that address in O(1).
//! - `due(game, now)` (draw-time `fill_holes`) checks `pending_id` and the address's atomic epoch
//!   lock-free in ~2 ns; only genuinely null or invalidated slots touch `CHECKED`.
// exe: X-334, X-335, X-336

use std::cell::UnsafeCell;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, Once, RwLock};
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;

/// What the game asked at slot 70 or 71: the description of what lies at the address, its
/// 40-byte view description followed by the u64 address, and which slot.
#[derive(Clone, Copy)]
pub(crate) struct Pending {
    pub res: D3D12_RESOURCE_DESC,
    pub view: [u64; 6],
    pub uav: bool,
    /// The present it was last checked at (u64::MAX: not yet).
    #[allow(dead_code)]
    checked: u64,
    /// Made over a texture whose home at the address changed since: made again (over what is
    /// there, or null) at the next check whatever lies there.
    pub replaced: bool,
}

impl Pending {
    pub fn addr(&self) -> u64 {
        self.view[5]
    }
}

pub(crate) static MADE_NULL: host::Counter = host::Counter::new("gfx: texture views made null at an address with no texture yet, kept to be made again (slots 70, 71)");
pub(crate) static REPLACED: host::Counter = host::Counter::new("gfx: texture views made over a texture whose home at their address changed since, kept to be made again before a draw reads them");
pub(crate) static REMADE: host::Counter = host::Counter::new("gfx: texture views made again over the texture now at their address (null until it was there)");

// --- Per-address odd/even atomic epochs -------------------------------------------------------
// Even epoch: no `made_over` view has captured this epoch yet.
// Odd epoch:  at least one `made_over` view captured this epoch (`snap_epoch`).
// `homes_changed` advances odd -> even (invalidating all views holding `snap_epoch` without
// double-counting repeated `homes_changed` calls before a new `made_over`).

struct AddrWatch {
    epoch: AtomicU64,
    pids: Mutex<Vec<u32>>,
}

static ADDR_EPOCHS: RwLock<BTreeMap<u64, &'static AddrWatch>> = RwLock::new(BTreeMap::new());
static ADDR_EPOCH_LIVE: AtomicUsize = AtomicUsize::new(0);
/// 1-bit-per-`pid` L1-resident bitmap indicating whether `pid` is null or its texture home was
/// replaced (`needs_check(pid)` is a single bit test with zero 128-byte slab copy or heap chase).
static NEEDS_CHECK_BITS: [AtomicU64; (MAX_SLOTS as usize) / 64] = [const { AtomicU64::new(0) }; (MAX_SLOTS as usize) / 64];
/// Global monotonic epoch bumped whenever any null placeholder is created, any tracked texture
/// home is replaced (`homes_changed`), or an active (null/replaced) pending id is copied into a
/// view-table slot. Allows `engine::fill_holes` on unfolded rings to skip clean tables in O(1).
static CHANGE_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn change_epoch() -> u64 {
    CHANGE_EPOCH.load(Acquire)
}

#[inline]
pub(crate) fn bump_change_epoch() {
    CHANGE_EPOCH.fetch_add(1, Release);
}

/// Moved after `needs_check` turned true for an id that views may hold already (a texture's
/// home changed: `homes_changed`, and `made_over`'s late mark). An id marked before it is
/// handed out (a null view's) moves nothing: the slot that takes it reads the mark at its store.
/// What `views` keeps per block of slots ("no slot here is due") holds for one value of this.
static DUE_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn due_epoch() -> u64 {
    DUE_EPOCH.load(Acquire)
}

/// After the marks of one change (never before them: a check that reads the new epoch must
/// find the marks).
#[inline]
fn bump_due_epoch() {
    DUE_EPOCH.fetch_add(1, AcqRel);
}

#[inline]
fn mark_needs_check(pid: u32) {
    if let Some(idx) = pid.checked_sub(1).map(|i| i as usize).filter(|&i| i < MAX_SLOTS as usize) {
        let word = &NEEDS_CHECK_BITS[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (word.load(Relaxed) & bit) == 0 {
            word.fetch_or(bit, Release);
        }
    }
}

#[inline]
pub(crate) fn needs_check(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let idx = (pid - 1) as usize;
    idx < MAX_SLOTS as usize && ((NEEDS_CHECK_BITS[idx >> 6].load(Acquire) >> (idx & 63)) & 1 != 0)
}

fn addr_watch_for(addr: u64) -> &'static AddrWatch {
    if let Some(&watch) = ADDR_EPOCHS.read().unwrap_or_else(|e| e.into_inner()).get(&addr) {
        return watch;
    }
    let mut g = ADDR_EPOCHS.write().unwrap_or_else(|e| e.into_inner());
    let watch = *g.entry(addr).or_insert_with(|| {
        Box::leak(Box::new(AddrWatch { epoch: AtomicU64::new(0), pids: Mutex::new(Vec::new()) }))
    });
    ADDR_EPOCH_LIVE.store(g.len(), Relaxed);
    watch
}

#[inline]
fn capture_made_over_epoch(cell: &'static AtomicU64) -> u64 {
    loop {
        let e = cell.load(Acquire);
        if (e & 1) == 1 {
            return e;
        }
        if cell.compare_exchange_weak(e, e.wrapping_add(1), AcqRel, Acquire).is_ok() {
            return e.wrapping_add(1);
        }
    }
}

// --- Lock-free interned PendingSlot slab ------------------------------------------------------

#[derive(Clone, Copy)]
struct PendingSlot {
    res: D3D12_RESOURCE_DESC,
    view: [u64; 6],
    uav: bool,
    is_null: bool,
    /// Leaked `&'static AtomicU64` from `ADDR_EPOCHS` (null for `is_null == true`).
    epoch_cell: *const AtomicU64,
    /// Odd epoch captured at `made_over` time (0 for `is_null == true`).
    snap_epoch: u64,
}
unsafe impl Send for PendingSlot {}
unsafe impl Sync for PendingSlot {}

const fn zero_slot() -> PendingSlot {
    PendingSlot {
        res: D3D12_RESOURCE_DESC {
            Dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION(0),
            Alignment: 0,
            Width: 0,
            Height: 0,
            DepthOrArraySize: 0,
            MipLevels: 0,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(0),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 0, Quality: 0 },
            Layout: windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_LAYOUT(0),
            Flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(0),
        },
        view: [0; 6],
        uav: false,
        is_null: false,
        epoch_cell: std::ptr::null(),
        snap_epoch: 0,
    }
}

impl PendingSlot {
    #[inline]
    fn is_replaced(&self) -> bool {
        if self.is_null || self.epoch_cell.is_null() {
            return false;
        }
        // SAFETY: `epoch_cell` is a leaked `&'static AtomicU64` from `ADDR_EPOCHS`.
        unsafe { (*self.epoch_cell).load(Acquire) != self.snap_epoch }
    }
}

const CHUNK_SIZE: usize = 1024;
const MAX_CHUNKS: usize = 1024;
const MAX_SLOTS: u32 = (CHUNK_SIZE * MAX_CHUNKS) as u32;

struct Chunk([UnsafeCell<PendingSlot>; CHUNK_SIZE]);
unsafe impl Sync for Chunk {}

static CHUNKS: [AtomicPtr<Chunk>; MAX_CHUNKS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_CHUNKS];
static NEXT_SLOT: AtomicU32 = AtomicU32::new(0);

#[inline]
fn get_slot(pid: u32) -> Option<PendingSlot> {
    let idx = pid.checked_sub(1)? as usize;
    let ci = idx / CHUNK_SIZE;
    if ci >= MAX_CHUNKS {
        return None;
    }
    let ptr = CHUNKS[ci].load(Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `pid` is published with Release only after `slot` at `idx` is written once and
    // becomes immutable for the lifetime of the process.
    Some(unsafe { *(*ptr).0[idx % CHUNK_SIZE].get() })
}

fn alloc_slot(slot: PendingSlot) -> u32 {
    let idx = NEXT_SLOT.fetch_add(1, Relaxed);
    if idx >= MAX_SLOTS {
        return host::stop!("gfx: pending texture-view intern table full (1,048,576 entries; entry omitted)", 0);
    }
    let ci = idx as usize / CHUNK_SIZE;
    let mut ptr = CHUNKS[ci].load(Acquire);
    if ptr.is_null() {
        let boxed = Box::new(Chunk([const { UnsafeCell::new(zero_slot()) }; CHUNK_SIZE]));
        let raw = Box::into_raw(boxed);
        match CHUNKS[ci].compare_exchange(std::ptr::null_mut(), raw, AcqRel, Acquire) {
            Ok(_) => ptr = raw,
            Err(existing) => {
                unsafe { drop(Box::from_raw(raw)) };
                ptr = existing;
            }
        }
    }
    // SAFETY: `idx` is uniquely claimed by this thread via `NEXT_SLOT.fetch_add(1)`, and no
    // reader can observe `idx + 1` until after this write completes and is published with Release.
    let is_null = slot.is_null;
    unsafe { *(*ptr).0[idx as usize % CHUNK_SIZE].get() = slot };
    let pid = idx + 1;
    if is_null {
        mark_needs_check(pid);
    }
    pid
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PendingKey {
    dim: i32,
    alignment: u64,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: i32,
    sample_count: u32,
    sample_quality: u32,
    layout: i32,
    flags: i32,
    view: [u64; 6],
    uav: bool,
    is_null: bool,
    snap_epoch: u64,
}

impl PendingKey {
    #[inline]
    fn from_desc(res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool, is_null: bool, snap_epoch: u64) -> Self {
        Self {
            dim: res.Dimension.0,
            alignment: res.Alignment,
            width: res.Width,
            height: res.Height,
            depth: res.DepthOrArraySize,
            mips: res.MipLevels,
            format: res.Format.0,
            sample_count: res.SampleDesc.Count,
            sample_quality: res.SampleDesc.Quality,
            layout: res.Layout.0,
            flags: res.Flags.0,
            view,
            uav,
            is_null,
            snap_epoch,
        }
    }
}

#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(0x517cc1b727220a95);
            i += 1;
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
}

const DEDUP_SHARDS: usize = 64;
type DedupMap = HashMap<PendingKey, u32, BuildHasherDefault<FxHasher>>;

#[repr(align(64))]
struct DedupShard(Mutex<Option<DedupMap>>);

impl DedupShard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}

static DEDUP: [DedupShard; DEDUP_SHARDS] = [const { DedupShard::new() }; DEDUP_SHARDS];

fn intern(res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool, is_null: bool, epoch_cell: *const AtomicU64, snap_epoch: u64) -> (u32, bool) {
    let key = PendingKey::from_desc(res, view, uav, is_null, snap_epoch);
    let mut h = FxHasher::default();
    key.hash(&mut h);
    let shard = (h.finish() as usize) & (DEDUP_SHARDS - 1);
    let mut g = DEDUP[shard].0.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if let Some(&pid) = m.get(&key) {
        return (pid, false);
    }
    let pid = alloc_slot(PendingSlot { res, view, uav, is_null, epoch_cell, snap_epoch });
    if pid != 0 {
        m.insert(key, pid);
    }
    (pid, pid != 0)
}

// --- Fallback handle -> pid map (handles outside both view table and ordinary heaps) ----------

static FALLBACK_LIVE: AtomicUsize = AtomicUsize::new(0);
static FALLBACK_MAP: Mutex<Option<HashMap<usize, u32, BuildHasherDefault<crate::views::HandleHasher>>>> = Mutex::new(None);

#[inline]
fn store_pid(game: usize, pid: u32) {
    if crate::views::flat_set_pending_id(game, pid) {
        return;
    }
    let mut g = FALLBACK_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if pid == 0 {
        m.remove(&game);
    } else {
        m.insert(game, pid);
    }
    FALLBACK_LIVE.store(m.len(), Relaxed);
}

#[inline]
fn load_pid(game: usize) -> u32 {
    if let Some(pid) = crate::views::flat_get_pending_id(game) {
        return pid;
    }
    if FALLBACK_LIVE.load(Relaxed) == 0 {
        return 0;
    }
    FALLBACK_MAP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&game).copied())
        .unwrap_or(0)
}

/// Per-handle last-checked present for active null / replaced views only (untouched on normal
/// live textures and non-pending buffers).
static CHECKED: Mutex<Option<HashMap<usize, (u32, u64), BuildHasherDefault<crate::views::HandleHasher>>>> = Mutex::new(None);

/// The null view just made at game handle `game` waits for a texture at its address.
pub(crate) fn keep(game: usize, res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool) {
    MADE_NULL.hit();
    let (pid, _) = intern(res, view, uav, true, std::ptr::null(), 0);
    store_pid(game, pid);
    bump_change_epoch();
}

/// The view just made at game handle `game` is over the texture at its address.
pub(crate) fn made_over(game: usize, res: D3D12_RESOURCE_DESC, view: [u64; 6], uav: bool) {
    static LISTEN: Once = Once::new();
    LISTEN.call_once(|| mem::on_homes_changed(homes_changed));
    let addr = view[5];
    let watch = addr_watch_for(addr);
    let snap_epoch = capture_made_over_epoch(&watch.epoch);
    let (pid, fresh) = intern(res, view, uav, false, &watch.epoch as *const AtomicU64, snap_epoch);
    if fresh {
        {
            let mut ps = watch.pids.lock().unwrap_or_else(|e| e.into_inner());
            ps.push(pid);
        }
        // Close the race window if `homes_changed` bumped `watch.epoch` before we pushed `pid`.
        if watch.epoch.load(Acquire) != snap_epoch {
            mark_needs_check(pid);
            bump_due_epoch();
        }
    }
    store_pid(game, pid);
}

/// mem: the homes over `[va, va+len)` changed (any thread, some holding stream's lock): advance
/// every overlapped texture address's odd epoch to even so all views made over those addresses
/// (persistent, CPU-heap, and ring copies alike) become due to be remade at their next draw check.
fn homes_changed(va: usize, len: usize) {
    if ADDR_EPOCH_LIVE.load(Relaxed) == 0 {
        return;
    }
    let (lo, hi) = (va as u64, va.saturating_add(len) as u64);
    let mut moved = 0usize;
    {
        let g = ADDR_EPOCHS.read().unwrap_or_else(|e| e.into_inner());
        for (_, &watch) in g.range(lo..hi) {
            let mut flipped = false;
            loop {
                let e = watch.epoch.load(Acquire);
                if (e & 1) == 0 {
                    break;
                }
                if watch.epoch.compare_exchange_weak(e, e.wrapping_add(1), AcqRel, Acquire).is_ok() {
                    moved += 1;
                    flipped = true;
                    break;
                }
            }
            if flipped {
                let mut ps = watch.pids.lock().unwrap_or_else(|e| e.into_inner());
                for pid in ps.drain(..) {
                    mark_needs_check(pid);
                }
            }
        }
    }
    if moved > 0 {
        REPLACED.add(moved as u64);
        bump_due_epoch();
        bump_change_epoch();
    }
}

/// A fresh write at `game` (a view made there): what was kept there is gone.
#[inline]
pub(crate) fn forget(game: usize) {
    store_pid(game, 0);
}

/// A descriptor copy `src` -> `dst`: carry `src`'s pending id to `dst` (or clear `dst` when
/// `src` is not pending). Used by non-fused copy paths (`FlatMode::Off`/`Shadow`, fallback).
#[inline]
pub(crate) fn carry(dst: usize, src: usize) -> bool {
    let pid = load_pid(src);
    store_pid(dst, pid);
    pid != 0
}

/// The view kept at `game`, if it is null or its texture's home changed since it was made, and
/// it was not already checked at present `now` (marked checked).
#[inline]
pub(crate) fn due(game: usize, now: u64) -> Option<Pending> {
    let pid = load_pid(game);
    if pid == 0 {
        return None;
    }
    let slot = get_slot(pid)?;
    let replaced = slot.is_replaced();
    if !slot.is_null && !replaced {
        return None;
    }
    due_slow(game, pid, slot, now, replaced)
}

#[cold]
fn due_slow(game: usize, pid: u32, slot: PendingSlot, now: u64, replaced: bool) -> Option<Pending> {
    let mut g = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.get(&game) == Some(&(pid, now)) {
        return None;
    }
    m.insert(game, (pid, now));
    Some(Pending {
        res: slot.res,
        view: slot.view,
        uav: slot.uav,
        checked: now,
        replaced,
    })
}

/// Whether `game` currently tracks a pending/over texture view (for I1 shadow verification).
#[inline]
pub(crate) fn is_tracked(game: usize) -> bool {
    load_pid(game) != 0
}

/// Whether a view at `game` is noted as made over the live texture at its address (not yet replaced).
#[cfg(test)]
pub(crate) fn noted(game: usize) -> bool {
    let Some(slot) = get_slot(load_pid(game)) else { return false };
    !slot.is_null && !slot.is_replaced()
}

/// Whether a view is kept at `game` (either null or replaced by a home change).
#[cfg(test)]
pub(crate) fn kept(game: usize) -> bool {
    let Some(slot) = get_slot(load_pid(game)) else { return false };
    slot.is_null || slot.is_replaced()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_epoch_invalidation_and_copy_propagation_are_idempotent() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        let addr: u64 = 0x7_DEAD_BEEF_0000;
        let h1: usize = 0x1_0000_1000;
        let h2: usize = 0x1_0000_2000;
        let res = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            ..Default::default()
        };
        let view = [0, 0, 0, 0, 0, addr];

        forget(h1);
        forget(h2);
        made_over(h1, res, view, false);
        assert!(noted(h1) && !kept(h1));
        assert!(!needs_check(load_pid(h1)), "live noted texture view must have needs_check == false");
        assert!(due(h1, 100).is_none(), "live noted texture view is not due for remake");

        // Carry propagates the same pending_id to h2.
        carry(h2, h1);
        assert!(noted(h2) && !kept(h2));

        // First homes_changed invalidates the address epoch once, marking BOTH h1 and h2 replaced.
        let r0 = REPLACED.get();
        homes_changed(addr as usize, 0x10000);
        assert_eq!(REPLACED.get(), r0 + 1, "single epoch flip covers all copied views");
        assert!(kept(h1) && !noted(h1));
        assert!(kept(h2) && !noted(h2));
        assert!(needs_check(load_pid(h1)), "homes_changed must flip needs_check bitmap to true");
        assert!(needs_check(load_pid(h2)), "copied view sharing pid sees needs_check == true");

        // Second homes_changed with no new live views at `addr` is a no-op.
        homes_changed(addr as usize, 0x10000);
        assert_eq!(REPLACED.get(), r0 + 1, "repeated homes_changed is idempotent");

        // `due` returns Some once per present and throttles within the same present.
        let p = due(h1, 100).expect("replaced view is due");
        assert!(p.replaced && p.addr() == addr);
        assert!(due(h1, 100).is_none(), "throttled within the same present");
        assert!(due(h1, 101).is_some(), "due again on the next present");

        // `forget` detaches the handle cleanly.
        forget(h1);
        forget(h2);
        assert!(!is_tracked(h1) && !is_tracked(h2));
    }
}
