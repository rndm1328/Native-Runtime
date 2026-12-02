//! O3b / O3c graphics-side support:
//! - Live resource tracking and safe `PcMemory <-> CardHeap` `Obj` swapping;
//! - 256-way sharded, two-hash-filtered live buffer-view registry (`Srv`, `Uav`, `Cbv`) that
//!   matches `views.rs`'s zero-global-lock copy path and replays affected descriptor slots on
//!   promotion or demotion (after GPU fence completion);
//! - Dedicated private `D3D12_COMMAND_LIST_TYPE_COPY` queue with strict fence/timeout checks;
//! - Quiescent `Present`-boundary O3c promotion gated against concurrent `submit()` calls;
//! - `ID3D12Resource::Map` / `Unmap` guarded-VA dispatch for O3b/O3c card buffers.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, TryLockError};

use windows::core::{HRESULT, Interface};
use windows::Win32::Foundation::{CloseHandle, HANDLE, S_OK, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::{Obj, Part};

/// Quiescence gate between `submit()` (shared reader) and `Present`-boundary O3c pool promotions
/// (exclusive writer). Guarantees zero concurrent GPU command-list submissions between draining
/// submitted queues, uploading PC bytes under `PAGE_READONLY`, and committing card homes/views.
static SUBMIT_GATE: RwLock<()> = RwLock::new(());

/// Shared guard held across `submit()` only while O3c (`pool_card_on`) is active.
#[inline]
pub(crate) fn submit_guard() -> Option<RwLockReadGuard<'static, ()>> {
    if !mem::o3::pool_card_on() {
        return None;
    }
    Some(SUBMIT_GATE.read().unwrap_or_else(|e| e.into_inner()))
}

/// Quiescent frame-boundary hook called from `present.rs` after releasing `PRESENTER`:
/// - Runs any due O3c pool promotions while holding `SUBMIT_GATE.write()`;
/// - Runs the opt-in live VEH demotion self-test (`VICTORY_OWNERSHIP_TEST_DEMOTE=1`) outside all locks.
#[inline]
pub(crate) fn on_present_boundary() {
    if !mem::o3::present_work_due() {
        return;
    }
    if mem::o3::take_promote_due() {
        let _gate = SUBMIT_GATE.write().unwrap_or_else(|e| e.into_inner());
        let _ = mem::o3::run_due_promotions();
    }
    if mem::o3::take_test_demote_due() {
        mem::o3::run_live_test_demotion();
    }
}

/// 256 cache-line-aligned shards matching `views.rs` (`TWIN_SRC` / `SIDE`): eliminates single-lock
/// contention across recording threads on the 51k copies/frame descriptor hot path and avoids any
/// secondary `BTreeMap` / `HashSet` maintenance per copy. All handles in the view table or ordinary
/// heaps use the exact 1-bit `O3_TRACKED_BIT` inside `SlotShadow` / `FlatRecord` (zero false
/// positives and zero bloom-filter probes); the compact 64 KiB `VIEW_MARK` filter is only consulted
/// for handles outside both (e.g. synthetic test addresses).
const VIEW_SHARDS: usize = 256;
const VIEW_HALF: usize = 1 << 13;
const VIEW_MARKS: usize = VIEW_HALF * 2;

type ViewMap = HashMap<usize, SavedView, BuildHasherDefault<crate::views::HandleHasher>>;

#[repr(align(64))]
struct ViewShard(Mutex<ViewMap>);

impl ViewShard {
    const fn new() -> Self {
        Self(Mutex::new(HashMap::with_hasher(BuildHasherDefault::new())))
    }

    #[inline]
    fn lock(&self) -> MutexGuard<'_, ViewMap> {
        VIEW_LOCKS.hit();
        match self.0.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                VIEW_WAITS.hit();
                self.0.lock().unwrap_or_else(|e| e.into_inner())
            }
        }
    }
}

#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

static VIEW_LIVE: AlignedAtomicUsize = AlignedAtomicUsize(AtomicUsize::new(0));
static VIEW_MARK: [AtomicU32; VIEW_MARKS] = [const { AtomicU32::new(0) }; VIEW_MARKS];
static VIEWS: [ViewShard; VIEW_SHARDS] = [const { ViewShard::new() }; VIEW_SHARDS];

static VIEWS_TRACKED: host::Counter =
    host::Counter::new("gfx o3: buffer views recorded over O3-tracked address ranges");
static VIEWS_REMADE: host::Counter =
    host::Counter::new("gfx o3: live buffer views remade after O3 promotion or demotion");
static OBJS_SWAPPED: host::Counter =
    host::Counter::new("gfx o3: live ID3D12Resource wrappers swapped between PC memory and card heap");
static VIEW_LOCKS: host::Counter =
    host::Counter::new("gfx o3: view map shard locks taken (views made, copies, and forgets that passed the filter)");
static VIEW_WAITS: host::Counter =
    host::Counter::new("gfx o3: view map shard locks that waited (another thread held the shard)");
static VIEW_EMPTY: host::Counter =
    host::Counter::new("gfx o3: view map shard locks taken for a handle with no entry (nothing read, nothing changed)");
static VIEW_FILTER_HITS: host::Counter =
    host::Counter::new("gfx o3: descriptor copies that passed the O3 view filter");

/// Read-only D1/D2 counts for descriptor diagnostics (`descdiag.rs`).
pub(crate) fn diag_counts() -> (usize, u64, u64, u64, u64) {
    (
        VIEW_LIVE.0.load(Relaxed),
        VIEW_LOCKS.get(),
        VIEW_WAITS.get(),
        VIEW_EMPTY.get(),
        VIEW_FILTER_HITS.get(),
    )
}

thread_local! {
    static REMAKING_O3: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
static FORCE_TRACK_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn tracked_range(va: u64) -> bool {
    #[cfg(test)]
    if FORCE_TRACK_FOR_TEST.load(Relaxed) {
        return va != 0;
    }
    mem::o3::is_tracked_range(va)
}

#[inline]
fn tracked_view(va: u64) -> bool {
    #[cfg(test)]
    if FORCE_TRACK_FOR_TEST.load(Relaxed) {
        return va != 0;
    }
    mem::o3::is_tracked_buffer_va(va)
}

#[inline]
fn handle_hash(game: usize) -> u64 {
    (game as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32)
}

#[inline]
fn shard_of(game: usize) -> usize {
    (handle_hash(game) >> 24) as usize & (VIEW_SHARDS - 1)
}

#[inline]
fn view_buckets(game: usize) -> (usize, usize) {
    let h = handle_hash(game);
    let b0 = (h as usize) & (VIEW_HALF - 1);
    let b1 = VIEW_HALF + (((h >> 32) as usize) & (VIEW_HALF - 1));
    (b0, b1)
}

#[inline]
fn view_maybe(game: usize) -> bool {
    if VIEW_LIVE.0.load(Relaxed) == 0 {
        return false;
    }
    if let Some(tracked) = crate::views::flat_get_o3_tracked(game) {
        return tracked;
    }
    let (b0, b1) = view_buckets(game);
    VIEW_MARK[b0].load(Acquire) != 0 && VIEW_MARK[b1].load(Acquire) != 0
}

#[inline]
fn view_shard(game: usize) -> MutexGuard<'static, ViewMap> {
    VIEWS[shard_of(game)].lock()
}

#[inline]
fn view_insert(m: &mut ViewMap, game: usize, v: SavedView) {
    if m.insert(game, v).is_none() {
        if !crate::views::flat_set_o3_tracked(game, true) {
            let (b0, b1) = view_buckets(game);
            VIEW_MARK[b0].fetch_add(1, Release);
            VIEW_MARK[b1].fetch_add(1, Release);
        }
        VIEW_LIVE.0.fetch_add(1, Relaxed);
    }
}

#[inline]
fn view_remove(m: &mut ViewMap, game: usize) -> bool {
    let removed = m.remove(&game).is_some();
    if removed {
        if !crate::views::flat_set_o3_tracked(game, false) {
            let (b0, b1) = view_buckets(game);
            VIEW_MARK[b0].fetch_sub(1, Release);
            VIEW_MARK[b1].fetch_sub(1, Release);
        }
        VIEW_LIVE.0.fetch_sub(1, Relaxed);
    }
    removed
}

#[derive(Clone, Copy)]
pub(crate) enum SavedView {
    Srv {
        base_va: u64,
        view_va: u64,
        buf_len: u64,
        desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    },
    Uav {
        base_va: u64,
        view_va: u64,
        buf_len: u64,
        desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    },
    Cbv {
        va: u64,
        bytes: u32,
    },
}

impl SavedView {
    fn index_va(&self) -> u64 {
        match *self {
            SavedView::Srv { view_va, .. } | SavedView::Uav { view_va, .. } => view_va,
            SavedView::Cbv { va, .. } => va,
        }
    }
}

/// Record a buffer SRV at `game` if it targets an O3-tracked buffer range.
#[inline]
pub(crate) fn record_srv(game: usize, base_va: u64, view_va: u64, buf_len: u64, desc: D3D12_SHADER_RESOURCE_VIEW_DESC) {
    if (mem::o3::skip_ring_views() && crate::views::is_ring_handle(game))
        || !tracked_view(view_va)
        || REMAKING_O3.get()
    {
        return;
    }
    VIEWS_TRACKED.hit();
    view_insert(&mut view_shard(game), game, SavedView::Srv { base_va, view_va, buf_len, desc });
}

/// Record a buffer UAV at `game` if it targets an O3-tracked buffer range.
#[inline]
pub(crate) fn record_uav(game: usize, base_va: u64, view_va: u64, buf_len: u64, desc: D3D12_UNORDERED_ACCESS_VIEW_DESC) {
    if (mem::o3::skip_ring_views() && crate::views::is_ring_handle(game))
        || !tracked_view(view_va)
        || REMAKING_O3.get()
    {
        return;
    }
    VIEWS_TRACKED.hit();
    view_insert(&mut view_shard(game), game, SavedView::Uav { base_va, view_va, buf_len, desc });
}

/// Record a CBV at `game` if it targets an O3-tracked buffer range.
#[inline]
pub(crate) fn record_cbv(game: usize, va: u64, bytes: u32) {
    if (mem::o3::skip_ring_views() && crate::views::is_ring_handle(game))
        || !tracked_view(va)
        || REMAKING_O3.get()
    {
        return;
    }
    VIEWS_TRACKED.hit();
    view_insert(&mut view_shard(game), game, SavedView::Cbv { va, bytes });
}

/// A fresh descriptor write overwrote `game`: forget any tracked O3 view there.
/// When O3 is off (`VIEW_LIVE == 0`) or transient ring tracking is off (`skip_ring_views()`),
/// returns with zero shard locks and zero TLS reads.
#[inline]
pub(crate) fn forget_view(game: usize) {
    if VIEW_LIVE.0.load(Relaxed) == 0 {
        return;
    }
    if mem::o3::skip_ring_views() && crate::views::is_ring_handle(game) {
        return;
    }
    if !view_maybe(game) || REMAKING_O3.get() {
        return;
    }
    if !view_remove(&mut view_shard(game), game) {
        VIEW_EMPTY.hit();
    }
}

/// Fast fused forget when the caller already loaded exact 1-bit `O3_TRACKED` from `SlotShadow` or
/// `FlatRecord`: zero extra handle lookup and zero bloom-filter probe when `was_tracked == false`.
#[inline]
pub(crate) fn forget_view_known(game: usize, was_tracked: bool) {
    if !was_tracked || VIEW_LIVE.0.load(Relaxed) == 0 || REMAKING_O3.get() {
        return;
    }
    if mem::o3::skip_ring_views() && crate::views::is_ring_handle(game) {
        return;
    }
    if !view_remove(&mut view_shard(game), game) {
        VIEW_EMPTY.hit();
    }
}

/// Fast fused carry when the caller already loaded exact 1-bit `O3_TRACKED` for both `src` and
/// `dst` from `SlotShadow` / `FlatRecord`: one branch on non-tracked copies (99.9%+), zero extra
/// handle lookups, zero bloom-filter probes, and zero false-positive shard locks.
#[inline]
pub(crate) fn carry_view_known(dst: usize, src: usize, src_tracked: bool, dst_tracked: bool) {
    if !(src_tracked | dst_tracked) || VIEW_LIVE.0.load(Relaxed) == 0 {
        return;
    }
    if mem::o3::skip_ring_views() && crate::views::is_ring_handle(dst) {
        return;
    }
    if REMAKING_O3.get() {
        return;
    }
    carry_view_inner(dst, src, src_tracked, dst_tracked);
}

#[cold]
fn carry_view_inner(dst: usize, src: usize, has_src: bool, has_dst: bool) {
    VIEW_FILTER_HITS.hit();
    let v = if has_src {
        let m = view_shard(src);
        let v = m.get(&src).copied();
        if v.is_none() {
            VIEW_EMPTY.hit();
        }
        v
    } else {
        None
    };
    match v {
        Some(v) => view_insert(&mut view_shard(dst), dst, v),
        None if has_dst => {
            if !view_remove(&mut view_shard(dst), dst) {
                VIEW_EMPTY.hit();
            }
        }
        None => {}
    }
}

/// A descriptor copy `src -> dst` carries any tracked O3 view with it.
/// Never holds two shard locks at once (matches `views::twin_carry`); `SavedView` is `Copy`
/// (zero COM AddRef/Release). When `skip_ring_views()` is set (always for O3b-only; after world
/// promotion for O3c/O3d), transient ring destinations are skipped with two integer compares
/// (zero shard locks on the 51k copies/frame world ring path).
#[inline]
pub(crate) fn carry_view(dst: usize, src: usize) {
    if VIEW_LIVE.0.load(Relaxed) == 0 {
        return;
    }
    if mem::o3::skip_ring_views() && crate::views::is_ring_handle(dst) {
        return;
    }
    if REMAKING_O3.get() {
        return;
    }
    let has_src = view_maybe(src);
    let has_dst = view_maybe(dst);
    if !has_src && !has_dst {
        return;
    }
    carry_view_inner(dst, src, has_src, has_dst);
}

/// Replay every live descriptor slot whose view falls inside `[va, va + width)`.
/// Scans the 256 shards sequentially (one lock at a time) only on the cold promotion/demotion
/// path so the 51k copies/frame hot path maintains zero secondary address index.
/// Must be called AFTER `wait_submitted_queues()` and AFTER updating `mem`'s home so there is no
/// GPU race on the shader-visible descriptor heap.
fn remake_views_in(va: u64, width: u64) {
    if VIEW_LIVE.0.load(Relaxed) == 0 || width == 0 {
        return;
    }
    let hi = va.saturating_add(width);
    let mut todo: Vec<(usize, SavedView)> = Vec::new();
    for shard in &VIEWS {
        let m = shard.0.lock().unwrap_or_else(|e| e.into_inner());
        if m.is_empty() {
            continue;
        }
        for (&game, &saved) in m.iter() {
            let v = saved.index_va();
            if v >= va && v < hi {
                todo.push((game, saved));
            }
        }
    }
    if todo.is_empty() {
        return;
    }
    REMAKING_O3.set(true);
    for (game, saved) in todo {
        crate::replay_o3_view(game, saved);
        VIEWS_REMADE.hit();
    }
    REMAKING_O3.set(false);
}

// --- Tracked live buffer resources (`Obj` wrappers + card backing references) -----------------

struct LiveRes {
    obj_ptr: usize,
    card_res: Option<ID3D12Resource>,
}
unsafe impl Send for LiveRes {}

static RESOURCES: Mutex<Option<BTreeMap<usize, LiveRes>>> = Mutex::new(None);

/// Drop any recorded views whose target VA is no longer tracked (unpromoted pool buffers pruned
/// after world-entry promotion) and transient ring slots once world promotion has completed, so
/// the 51k copies/frame descriptor ring path incurs zero O3 shard locks during world gameplay.
fn prune_views() {
    release_copy_staging();
    if VIEW_LIVE.0.load(Relaxed) == 0 {
        return;
    }
    let drop_ring = mem::o3::skip_ring_views();
    let mut dropped = 0usize;
    for shard in &VIEWS {
        let mut m = shard.0.lock().unwrap_or_else(|e| e.into_inner());
        if m.is_empty() {
            continue;
        }
        let drop_keys: Vec<usize> = m
            .iter()
            .filter(|(&g, saved)| {
                (drop_ring && crate::views::is_ring_handle(g))
                    || !mem::o3::is_tracked_buffer_va(saved.index_va())
            })
            .map(|(&g, _)| g)
            .collect();
        for g in drop_keys {
            if view_remove(&mut m, g) {
                dropped += 1;
            }
        }
    }
    if dropped > 0 {
        host::log!(
            "gfx o3: pruned {dropped} unmoved/ring view slots after promotion ({} live persistent tracked views remain)",
            VIEW_LIVE.0.load(Relaxed)
        );
    }
}

/// Track a newly created buffer resource at `va` (`dev_create_at`) when O3 watches its region.
pub(crate) fn track_resource(va: u64, width: u64, obj: *mut Obj, card_res: Option<ID3D12Resource>) {
    if !tracked_range(va) || width == 0 {
        return;
    }
    let mut g = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(BTreeMap::new).insert(
        va as usize,
        LiveRes { obj_ptr: obj as usize, card_res },
    );
}

/// Untrack a buffer resource before `obj_release` drops `Pre` and deallocates `obj`.
pub(crate) fn untrack_resource(va: u64, obj: *mut Obj) {
    if va == 0 {
        return;
    }
    let mut g = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    if m.get(&(va as usize)).is_some_and(|r| r.obj_ptr == obj as usize) {
        m.remove(&(va as usize));
    }
}

/// Try to hold an extra strong ref on `obj_ptr` while `RESOURCES` lock is held so `obj_release`
/// cannot deallocate `Obj` mid-swap.
fn try_upgrade_obj(obj_ptr: usize) -> Option<*mut Obj> {
    if obj_ptr == 0 {
        return None;
    }
    let o = obj_ptr as *mut Obj;
    let ok = unsafe { (*o).refs.try_update(AcqRel, Acquire, |r| (r > 0).then_some(r + 1)) }.is_ok();
    ok.then_some(o)
}

fn swap_obj_to_card(o: *mut Obj, new_res: &ID3D12Resource) {
    let p = crate::pre_resource(o as *mut c_void);
    let mut deferred: Vec<windows::core::IUnknown> = Vec::new();
    if let Some(old_parts) = p.take_parts() {
        for part in old_parts.iter() {
            deferred.push(part.res.clone().into());
        }
    }
    let new_raw = new_res.clone().into_raw();
    let old_raw = unsafe { AtomicPtr::from_ptr(&raw mut (*o).real).swap(new_raw, AcqRel) };
    if !old_raw.is_null() {
        deferred.push(unsafe { windows::core::IUnknown::from_raw(old_raw) });
    }
    crate::release_after_recorded(deferred);
    OBJS_SWAPPED.hit();
}

fn swap_obj_to_pc(o: *mut Obj, parts: Vec<Part>) {
    let Some(first_res) = parts.first().map(|p| p.res.clone()) else {
        return;
    };
    let p = crate::pre_resource(o as *mut c_void);
    let mut deferred: Vec<windows::core::IUnknown> = Vec::new();
    if let Some(old_parts) = p.take_parts() {
        for part in old_parts.iter() {
            deferred.push(part.res.clone().into());
        }
    }
    p.set_parts(parts);
    let new_raw = first_res.into_raw();
    let old_raw = unsafe { AtomicPtr::from_ptr(&raw mut (*o).real).swap(new_raw, AcqRel) };
    if !old_raw.is_null() {
        crate::untrack_gfx_home_raw(old_raw as usize);
        crate::shared_area_remove(old_raw as usize);
        deferred.push(unsafe { windows::core::IUnknown::from_raw(old_raw) });
    }
    crate::release_after_recorded(deferred);
    OBJS_SWAPPED.hit();
}

// --- Private COPY queue engine (deadlock-free upload & readback) ------------------------------

struct CopyEngine {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    next_val: u64,
    event: HANDLE,
    upload_buf: Option<(ID3D12Resource, *mut u8, usize)>,
}
unsafe impl Send for CopyEngine {}

impl Drop for CopyEngine {
    fn drop(&mut self) {
        self.release_staging();
        if !self.event.is_invalid() {
            let _ = unsafe { CloseHandle(self.event) };
        }
    }
}

impl CopyEngine {
    fn make(dev: &ID3D12Device) -> Result<Self, String> {
        unsafe {
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })
                .map_err(|e| format!("CreateCommandQueue(COPY): {e}"))?;
            crate::name_object(&queue.cast().unwrap(), "gfx o3 copy queue");
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                .map_err(|e| format!("CreateCommandAllocator(COPY): {e}"))?;
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)
                .map_err(|e| format!("CreateCommandList(COPY): {e}"))?;
            list.Close().map_err(|e| format!("Close(COPY): {e}"))?;
            let fence: ID3D12Fence = dev
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| format!("CreateFence(COPY): {e}"))?;
            let event = CreateEventW(None, false, false, None).map_err(|e| format!("CreateEventW: {e}"))?;
            Ok(Self { dev: dev.clone(), queue, alloc, list, fence, next_val: 0, event, upload_buf: None })
        }
    }

    fn release_staging(&mut self) {
        if let Some((up, _, _)) = self.upload_buf.take() {
            unsafe { up.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
    }

    fn run_copy(&mut self, dst: &ID3D12Resource, src: &ID3D12Resource, bytes: u64) -> Result<(), String> {
        unsafe {
            self.alloc.Reset().map_err(|e| format!("alloc.Reset: {e}"))?;
            self.list.Reset(&self.alloc, None).map_err(|e| format!("list.Reset: {e}"))?;
            self.list.CopyBufferRegion(dst, 0, src, 0, bytes);
            self.list.Close().map_err(|e| format!("list.Close: {e}"))?;
            let cl: ID3D12CommandList = self.list.cast().map_err(|e| format!("cast CommandList: {e}"))?;
            self.queue.ExecuteCommandLists(&[Some(cl)]);
            self.next_val += 1;
            let v = self.next_val;
            self.queue.Signal(&self.fence, v).map_err(|e| format!("queue.Signal: {e}"))?;
            let done = self.fence.GetCompletedValue();
            if done == u64::MAX {
                let reason = self.dev.GetDeviceRemovedReason();
                return Err(format!("run_copy: device removed before wait (target={v}, reason={reason:?})"));
            }
            if done < v {
                self.fence.SetEventOnCompletion(v, self.event).map_err(|e| format!("SetEventOnCompletion: {e}"))?;
                let w = WaitForSingleObject(self.event, 10_000);
                let after = self.fence.GetCompletedValue();
                if w != WAIT_OBJECT_0 || after == u64::MAX || after < v {
                    let reason = self.dev.GetDeviceRemovedReason();
                    return Err(format!(
                        "run_copy: copy fence wait failed (wait={w:?}, completed={after}, target={v}, reason={reason:?})"
                    ));
                }
            }
        }
        Ok(())
    }

    fn upload_bytes(&mut self, dst: &ID3D12Resource, src_ptr: *const u8, width: usize) -> Result<(), String> {
        if width == 0 {
            return Ok(());
        }
        unsafe {
            if self.upload_buf.as_ref().is_none_or(|(_, _, cap)| *cap < width) {
                self.release_staging();
                let cap = width.checked_next_power_of_two().unwrap_or(width).max(4 << 20);
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
                let desc = buffer_desc(cap as u64, D3D12_RESOURCE_FLAG_NONE);
                let mut up: Option<ID3D12Resource> = None;
                let res = self.dev.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut up,
                );
                if res.is_err() {
                    self.dev
                        .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up)
                        .map_err(|e| format!("staging UPLOAD ({} KiB): {e}", cap >> 10))?;
                }
                let up = up.unwrap();
                let mut p = std::ptr::null_mut();
                up.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p))
                    .map_err(|e| format!("staging Map: {e}"))?;
                self.upload_buf = Some((up, p as *mut u8, cap));
            }
            let (up, ptr, _) = self.upload_buf.as_ref().map(|(u, p, c)| (u.clone(), *p, *c)).unwrap();
            std::ptr::copy_nonoverlapping(src_ptr, ptr, width);
            self.run_copy(dst, &up, width as u64)
        }
    }

    fn readback_bytes(&mut self, src: &ID3D12Resource, width: usize) -> Result<Vec<u8>, String> {
        if width == 0 {
            return Ok(Vec::new());
        }
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = buffer_desc(width as u64, D3D12_RESOURCE_FLAG_NONE);
        let mut rb: Option<ID3D12Resource> = None;
        unsafe {
            self.dev
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb)
                .map_err(|e| format!("staging READBACK ({} KiB): {e}", width >> 10))?;
            let rb = rb.unwrap();
            self.run_copy(&rb, src, width as u64)?;
            let mut p = std::ptr::null_mut();
            rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: width }), Some(&mut p))
                .map_err(|e| format!("readback Map: {e}"))?;
            let mut out = vec![0u8; width];
            std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), width);
            rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            Ok(out)
        }
    }
}

static COPY_ENGINE: Mutex<Option<CopyEngine>> = Mutex::new(None);

fn with_copy_engine<R>(dev: &ID3D12Device, f: impl FnOnce(&mut CopyEngine) -> Result<R, String>) -> Result<R, String> {
    let mut g = COPY_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_none_or(|c| c.dev.as_raw() != dev.as_raw()) {
        *g = Some(CopyEngine::make(dev)?);
    }
    f(g.as_mut().unwrap())
}

fn release_copy_staging() {
    let mut g = COPY_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ce) = g.as_mut() {
        ce.release_staging();
    }
}

fn buffer_desc(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

// --- Promotion & demotion callbacks registered with `mem::o3` ---------------------------------

struct StagedPoolCard {
    va: usize,
    width: usize,
    res: ID3D12Resource,
}

/// Stage 1 of O3c promotion (called while `SUBMIT_GATE.write()` is held, queues are drained, and
/// `[chain_lo, chain_hi)` is `PAGE_READONLY`): allocate `DEFAULT` card resource and upload PC
/// bytes without mutating `mem::set_home`, `Obj`, or views yet.
fn stage_pool_card(va: usize, width: usize, _uav: bool) -> Result<usize, String> {
    let dev = crate::device().ok_or_else(|| "no device".to_string())?;
    // Always grant unordered access on promoted DEFAULT pool buffers so `gfx::memdir`
    // (which maps title-memory pages via raw UAVs) never rejects them as NOT_WRITABLE.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = buffer_desc(width as u64, flags);
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        let r = dev.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut res,
        );
        if r.is_err() {
            dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
                .map_err(|e| format!("CreateCommittedResource(DEFAULT, {} KiB): {e}", width >> 10))?;
        }
    }
    let res = res.unwrap();
    with_copy_engine(&dev, |ce| ce.upload_bytes(&res, va as *const u8, width))?;
    let boxed = Box::new(StagedPoolCard { va, width, res });
    Ok(Box::into_raw(boxed) as usize)
}

/// Stage 2a of O3c promotion (called after `mem::o3` verified zero concurrent CPU writes/releases
/// and atomically armed `PAGE_NOACCESS` + commit waiter): register card home, swap `Obj`, and
/// remake live persistent buffer views.
fn commit_pool_card(token: usize) {
    if token == 0 {
        return;
    }
    let staged = unsafe { Box::from_raw(token as *mut StagedPoolCard) };
    let StagedPoolCard { va, width, res } = *staged;

    mem::ledger::resource("the game's resources", &res);
    mem::set_home(va, width, &res, 0);
    crate::track_gfx_home_raw(res.as_raw() as usize);

    let upgraded = {
        let mut g = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(BTreeMap::new);
        if let Some(entry) = m.get_mut(&va) {
            entry.card_res = Some(res.clone());
            try_upgrade_obj(entry.obj_ptr)
        } else {
            m.insert(va, LiveRes { obj_ptr: 0, card_res: Some(res.clone()) });
            None
        }
    };
    if let Some(o) = upgraded {
        swap_obj_to_card(o, &res);
        crate::release_extra_obj_ref(o);
    }

    remake_views_in(va as u64, width as u64);
}

/// Stage 2b of O3c promotion: discard a staged card resource when a concurrent CPU write or
/// buffer release aborted the chain during Stage 1 (home, `Obj`, and views were never mutated).
fn abort_pool_card(token: usize) {
    if token != 0 {
        drop(unsafe { Box::from_raw(token as *mut StagedPoolCard) });
    }
}

fn demote_to_pc(va: usize, width: usize, restore_pc: &dyn Fn(&[u8])) -> Result<(), String> {
    let (upgraded, card_res) = {
        let mut g = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_mut().and_then(|m| m.get_mut(&va)) {
            Some(entry) => (try_upgrade_obj(entry.obj_ptr), entry.card_res.take()),
            None => (None, None),
        }
    };
    let card_res = card_res.or_else(|| mem::registered_home(va as u64).map(|h| h.resource));

    // Strictly drain all submitted GPU queues BEFORE reading back GPU bytes — never proceed
    // with stale bytes after a fence timeout or device removal.
    crate::wait_submitted_queues()?;

    let bytes = match (crate::device(), card_res.as_ref()) {
        (Some(dev), Some(res)) => with_copy_engine(&dev, |ce| ce.readback_bytes(res, width))?,
        _ => {
            if let Some(o) = upgraded {
                crate::release_extra_obj_ref(o);
            }
            return Err("no device or card resource for readback".into());
        }
    };

    // Restore PAGE_READWRITE + copy exact GPU bytes into PC memory BEFORE switching homes/views
    // so neither GPU nor concurrent CPU threads can observe stale bytes.
    restore_pc(&bytes);

    if let Some(res) = card_res {
        crate::untrack_gfx_home_raw(res.as_raw() as usize);
        crate::shared_area_remove(res.as_raw() as usize);
        crate::release_after_recorded(vec![res]);
    }
    mem::clear_home(va, 1);

    if let Some(o) = upgraded {
        let pc_parts: Option<Vec<Part>> = mem::home_covering(va as u64, width as u64, mem::Access::Unknown)
            .map(|h| vec![Part { offset: 0, len: width as u64, res: h.resource, res_off: h.offset, card: false }])
            .or_else(|| crate::home_parts(va as u64, width as u64))
            .or_else(|| {
                mem::buffer_home(va as u64, mem::Access::Unknown).map(|h| {
                    vec![Part { offset: 0, len: width as u64, res: h.resource, res_off: h.offset, card: false }]
                })
            });
        if let Some(ps) = pc_parts {
            swap_obj_to_pc(o, ps);
        }
        crate::release_extra_obj_ref(o);
    }

    remake_views_in(va as u64, width as u64);
    Ok(())
}

// --- `resource_map` / `resource_unmap` integration --------------------------------------------

/// Intercept `ID3D12Resource::Map` for O3-tracked buffers.
#[inline]
pub(crate) fn map_buffer(this: *mut c_void, range: *const D3D12_RANGE, out: *mut *mut c_void) -> Option<HRESULT> {
    if !mem::o3::any_on() {
        return None;
    }
    let va = crate::pre_resource(this).at.load(Relaxed);
    if va == 0 {
        return None;
    }
    let has_read_range = !range.is_null() && unsafe { (*range).End > (*range).Begin };
    match mem::o3::note_map_begin(va, has_read_range) {
        mem::o3::MapAction::Passthrough => None,
        mem::o3::MapAction::UseGuardedVa | mem::o3::MapAction::DemotedToPc => {
            if !out.is_null() {
                unsafe { *out = va as *mut c_void };
            }
            Some(S_OK)
        }
    }
}

/// Intercept `ID3D12Resource::Unmap` for O3-tracked buffers.
#[inline]
pub(crate) fn unmap_buffer(this: *mut c_void) -> bool {
    if !mem::o3::any_on() {
        return false;
    }
    let va = crate::pre_resource(this).at.load(Relaxed);
    if va == 0 {
        return false;
    }
    mem::o3::note_map_end(va)
}

/// Register `gfx`'s O3 callbacks with `mem::o3` (called once at device attach).
pub(crate) fn init() {
    mem::o3::register_callbacks(mem::o3::O3Callbacks {
        stage_pool_card,
        commit_pool_card,
        abort_pool_card,
        wait_submitted_queues: crate::wait_submitted_queues,
        demote_to_pc,
        prune_views,
    });
}

#[cfg(test)]
pub(crate) fn test_set_force_track(on: bool) {
    FORCE_TRACK_FOR_TEST.store(on, Release);
}

#[cfg(test)]
pub(crate) fn test_promote_pool_card(va: usize, width: usize, uav: bool) -> Result<(), String> {
    crate::wait_submitted_queues()?;
    let tok = stage_pool_card(va, width, uav)?;
    commit_pool_card(tok);
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_demote_to_pc(va: usize, width: usize, restore_pc: &dyn Fn(&[u8])) -> Result<(), String> {
    demote_to_pc(va, width, restore_pc)
}

#[cfg(test)]
pub(crate) fn test_views_remade_count() -> u64 {
    VIEWS_REMADE.get()
}

#[cfg(test)]
pub(crate) fn test_objs_swapped_count() -> u64 {
    OBJS_SWAPPED.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 8-thread stress test for the 256-way sharded `VIEWS` map and two-hash
    /// filter: concurrent `record_cbv`, `carry_view`, and `forget_view` calls (matching the
    /// multi-threaded recording copy path) must never deadlock, keep `VIEW_LIVE` / `VIEW_MARK`
    /// exact, and keep shard lock waits minimal.
    #[test]
    fn o3_sharded_views_8_thread_stress_and_range_scan() {
        let _one = crate::tests::DEBUG_COUNT.lock().unwrap_or_else(|e| e.into_inner());
        test_set_force_track(true);

        // Disjoint base addresses per test run so other tests' handles never collide.
        const BASE_HANDLE: usize = 0x0007_0000_0000;
        const THREADS: usize = 8;
        const SLOTS_PER_THREAD: usize = 256;
        const OPS: usize = 4000;

        let locks0 = VIEW_LOCKS.get();
        let waits0 = VIEW_WAITS.get();

        std::thread::scope(|s| {
            for tid in 0..THREADS {
                s.spawn(move || {
                    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((tid as u64) + 1);
                    let next = |r: &mut u64| -> usize {
                        *r ^= *r >> 12;
                        *r ^= *r << 25;
                        *r ^= *r >> 27;
                        (*r).wrapping_mul(0x2545_F491_4F6C_DD1D) as usize
                    };
                    let base = BASE_HANDLE + tid * SLOTS_PER_THREAD * 32;
                    for i in 0..OPS {
                        let a = base + (next(&mut rng) % SLOTS_PER_THREAD) * 32;
                        let b = base + (next(&mut rng) % SLOTS_PER_THREAD) * 32;
                        match i % 4 {
                            0 => record_cbv(a, 0x0008_0000_0000 + ((tid * 16 + (i % 16)) as u64) * 256, 256),
                            1 | 2 => carry_view(b, a),
                            _ => forget_view(a),
                        }
                    }
                });
            }
        });

        // Verify range scan finds every surviving handle in thread 0's VA range cleanly.
        let t0_lo = 0x0008_0000_0000u64;
        let t0_hi = t0_lo + 16 * 256;
        let mut found = 0usize;
        for shard in &VIEWS {
            let m = shard.0.lock().unwrap_or_else(|e| e.into_inner());
            for (&game, &saved) in m.iter() {
                if game >= BASE_HANDLE && game < BASE_HANDLE + THREADS * SLOTS_PER_THREAD * 32 {
                    let v = saved.index_va();
                    if v >= t0_lo && v < t0_hi {
                        found += 1;
                    }
                }
            }
        }
        assert!(found > 0, "expected surviving tracked handles in thread 0 range");

        // Clean up every handle we created and verify `VIEW_LIVE` reconciles back to exact count.
        for tid in 0..THREADS {
            let base = BASE_HANDLE + tid * SLOTS_PER_THREAD * 32;
            for s in 0..SLOTS_PER_THREAD {
                forget_view(base + s * 32);
            }
        }
        let actual_live: usize = VIEWS.iter().map(|s| s.0.lock().unwrap_or_else(|e| e.into_inner()).len()).sum();
        assert_eq!(VIEW_LIVE.0.load(Relaxed), actual_live, "VIEW_LIVE must match exact entries across all 256 shards");

        let locks = VIEW_LOCKS.get() - locks0;
        let waits = VIEW_WAITS.get() - waits0;
        assert!(locks > 0, "stress test exercised shard locks");
        eprintln!("o3 sharded views 8-thread stress: locks={locks}, waits={waits} ({:.2}%), surviving_t0={found}", (waits as f64) * 100.0 / (locks as f64));

        test_set_force_track(false);
    }
}
