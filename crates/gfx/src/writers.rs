//! The last submission that wrote or moved each texture: the queue's fence and the value it
//! reaches after that submission, so a processor read of a texture the card writes waits for
//! exactly that work (stream's read-back), not for the whole queue.
//!
//! What a list does to a texture is noted where gfx sees it, per PC list (the real list a game
//! list's calls go to at the time): a barrier naming it (slots 26 and 146), a copy or resolve into
//! it, a render-target or depth view bound (slot 50) or cleared (slots 52 and 51). At a
//! submission's own signal (`sched::ran`) every texture its lists noted gets that (fence, value).
//! Not seen: writes through unordered-access views in descriptor tables or root slots (a dispatch
//! names no resource); the game barriers such a texture before another use, and that barrier is
//! seen, but a lock with no barrier between the writing dispatch and it is not covered.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, MutexGuard, RwLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
use windows::core::Interface;

const LIST_SHARDS: usize = 32;

#[derive(Default)]
struct ListWrites {
    all: Vec<usize>,
    win: Vec<usize>,
}

#[repr(align(64))]
struct ListShard(Mutex<Option<HashMap<usize, ListWrites>>>);

/// Real resources each real list wrote or moved, since its reset (sharded by list pointer so
/// concurrent render threads never contend on a single mutex during `list_enhanced_barriers`).
static LISTS: [ListShard; LIST_SHARDS] = [const { ListShard(Mutex::new(None)) }; LIST_SHARDS];
/// Number of open PC lists currently carrying at least one streaming window part in `ListWrites::win`.
static WIN_LISTS_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// Each real resource's latest writing submission per queue fence:
/// `(fence_raw, fence, value, sync_wait_val)`, where `sync_wait_val` is the highest primary
/// copy-queue fence value that submission waited on before executing.
#[allow(clippy::type_complexity)]
static LAST: Mutex<Option<HashMap<usize, Vec<(usize, ID3D12Fence, u64, u64)>>>> = Mutex::new(None);
static LAST_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Real resources behind real target and depth view handles: `(real_res, read_only_dsv)`.
static VIEWS: RwLock<Option<HashMap<usize, (usize, bool)>>> = RwLock::new(None);

/// Registered streaming window buffer parts: `(va_lo, va_hi, res_raw)`.
static WINDOW_PARTS: RwLock<Vec<(u64, u64, usize)>> = RwLock::new(Vec::new());
static WIN_VA_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static WIN_VA_MAX: AtomicU64 = AtomicU64::new(0);
static WIN_RAW_MIN: AtomicUsize = AtomicUsize::new(usize::MAX);
static WIN_RAW_MAX: AtomicUsize = AtomicUsize::new(0);
static WIN_RES_COUNT: AtomicUsize = AtomicUsize::new(0);
/// 512-bit (single cache line) lock-free Bloom filter over registered window-part raw pointers,
/// rejecting >96% of in-range non-window resources in `is_window_part_raw` with zero lock RMWs.
#[repr(align(64))]
struct WinBloom([AtomicU64; 8]);
static WIN_RAW_BLOOM: WinBloom = WinBloom([const { AtomicU64::new(0) }; 8]);

#[inline(always)]
fn win_bloom_bits(raw: usize) -> (usize, u64, usize, u64) {
    let h1 = (raw as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let h2 = h1.rotate_right(32).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let b1 = (h1 >> 55) as usize;
    let b2 = (h2 >> 55) as usize;
    (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
}
/// Serializes cross-queue window-part submissions between `gfx::queue_execute` (only for
/// submissions whose lists actually write a window part) and `stream::submit` (only for ops
/// targeting a window part), so `q_sync`'s `UpdateTileMappings`/`CopyBufferRegion` fence
/// publications are strictly ordered before subsequent game-queue writes without ever adding
/// a reverse `q_sync -> game queue` dependency.
static WINDOW_PART_GATE: Mutex<()> = Mutex::new(());
/// Latest copy-queue fence `(fence_raw, fence, value)` signalled after a `UpdateTileMappings` or
/// `CopyBufferRegion` on each window part, so a subsequent game-queue write inserts a GPU-side
/// `Queue::Wait` without CPU blocking.
#[allow(clippy::type_complexity)]
static WIN_SYNC: Mutex<Option<HashMap<usize, Vec<(usize, ID3D12Fence, u64)>>>> = Mutex::new(None);
static WIN_SYNC_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Register a streaming window reserved buffer part covering game VA `[va, va + len)`.
pub fn register_window_part(va: u64, len: u64, res: &ID3D12Resource) {
    let raw = res.as_raw() as usize;
    let hi = va.saturating_add(len);
    let mut g = WINDOW_PARTS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = g.iter_mut().find(|(_, _, r)| *r == raw) {
        *existing = (va, hi, raw);
    } else {
        g.push((va, hi, raw));
    }
    let (w1, m1, w2, m2) = win_bloom_bits(raw);
    WIN_RAW_BLOOM.0[w1].fetch_or(m1, Release);
    WIN_RAW_BLOOM.0[w2].fetch_or(m2, Release);
    WIN_RAW_MIN.fetch_min(raw, Release);
    WIN_RAW_MAX.fetch_max(raw, Release);
    WIN_VA_MIN.fetch_min(va, Release);
    WIN_VA_MAX.fetch_max(hi, Release);
    WIN_RES_COUNT.store(g.len(), Release);
}

/// Remove a streaming window reserved buffer part (and any pending sync fence entries for it).
pub fn unregister_window_part(res: &ID3D12Resource) {
    let raw = res.as_raw() as usize;
    {
        let mut g = WINDOW_PARTS.write().unwrap_or_else(|e| e.into_inner());
        g.retain(|&(_, _, r)| r != raw);
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        let (mut rlo, mut rhi) = (usize::MAX, 0usize);
        let mut bloom = [0u64; 8];
        for &(a, b, r) in g.iter() {
            lo = lo.min(a);
            hi = hi.max(b);
            rlo = rlo.min(r);
            rhi = rhi.max(r);
            let (w1, m1, w2, m2) = win_bloom_bits(r);
            bloom[w1] |= m1;
            bloom[w2] |= m2;
        }
        WIN_VA_MIN.store(lo, Release);
        WIN_VA_MAX.store(hi, Release);
        WIN_RAW_MIN.store(rlo, Release);
        WIN_RAW_MAX.store(rhi, Release);
        for i in 0..8 {
            WIN_RAW_BLOOM.0[i].store(bloom[i], Release);
        }
        WIN_RES_COUNT.store(g.len(), Release);
    }
    if WIN_LISTS_ACTIVE.load(Acquire) > 0 {
        for shard in &LISTS {
            let mut g = shard.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = g.as_mut() {
                for entry in m.values_mut() {
                    if !entry.win.is_empty() {
                        entry.win.retain(|&r| r != raw);
                        if entry.win.is_empty() {
                            WIN_LISTS_ACTIVE.fetch_sub(1, Release);
                        }
                    }
                }
            }
        }
    }
    let mut sg = WIN_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = sg.as_mut() {
        m.remove(&raw);
        WIN_SYNC_COUNT.store(m.len(), Release);
    }
}

/// Fast lock-free check whether real resource `raw` is a registered streaming window part.
#[inline]
pub(crate) fn is_window_part_raw(raw: usize) -> bool {
    if WIN_RES_COUNT.load(Acquire) == 0 {
        return false;
    }
    if raw < WIN_RAW_MIN.load(Acquire) || raw > WIN_RAW_MAX.load(Acquire) {
        return false;
    }
    let (w1, m1, w2, m2) = win_bloom_bits(raw);
    if (WIN_RAW_BLOOM.0[w1].load(Acquire) & m1) == 0 || (WIN_RAW_BLOOM.0[w2].load(Acquire) & m2) == 0 {
        return false;
    }
    let g = WINDOW_PARTS.read().unwrap_or_else(|e| e.into_inner());
    g.iter().any(|(_, _, r)| *r == raw)
}

/// Fast check whether `res` is a registered streaming window part.
#[inline]
pub fn is_window_part(res: &ID3D12Resource) -> bool {
    is_window_part_raw(res.as_raw() as usize)
}

/// Lock the cross-queue window-part ordering gate.
#[inline]
pub fn lock_window_part_gate() -> MutexGuard<'static, ()> {
    WINDOW_PART_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// External crates (`rt`) record that real command list `list` writes real resource `res`.
#[inline]
pub fn note_list_write(list: *mut c_void, res: *mut c_void) {
    touch(list, res);
}

/// Fast 1-ns VA range check: if `game_va` lies inside the registered streaming window, record
/// every window part covering `game_va` as written by real command list `list`.
#[inline]
pub fn note_list_window_write(list: *mut c_void, game_va: u64) {
    if list.is_null() || game_va == 0 {
        return;
    }
    let lo = WIN_VA_MIN.load(Relaxed);
    let hi = WIN_VA_MAX.load(Relaxed);
    if game_va < lo || game_va >= hi {
        return;
    }
    let mut hits = [0usize; 4];
    let mut n = 0usize;
    {
        let g = WINDOW_PARTS.read().unwrap_or_else(|e| e.into_inner());
        for &(a, b, r) in g.iter() {
            if game_va >= a && game_va < b && n < hits.len() {
                hits[n] = r;
                n += 1;
            }
        }
    }
    if n > 0 {
        touch_window_batch(list, &hits[..n]);
    }
}

/// Record (under `WINDOW_PART_GATE`) that a copy-queue op (`UpdateTileMappings` or
/// `CopyBufferRegion`) touched window part `res` and signalled `(fence, value)`.
pub fn note_window_part_sync(res: &ID3D12Resource, fence: &ID3D12Fence, value: u64) {
    let r = res.as_raw() as usize;
    let fkey = fence.as_raw() as usize;
    let mut g = WIN_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    let entry = m.entry(r).or_default();
    if let Some(pos) = entry.iter().position(|(k, ..)| *k == fkey) {
        if entry[pos].2 < value {
            entry[pos].2 = value;
        }
    } else {
        entry.push((fkey, fence.clone(), value));
    }
    WIN_SYNC_COUNT.store(m.len(), Release);
}

/// Collect any registered window-part raw pointers written by any list in `lists`.
pub(crate) fn window_parts_touched(lists: &[*mut c_void]) -> Vec<usize> {
    if WIN_LISTS_ACTIVE.load(Acquire) == 0 || WIN_RES_COUNT.load(Acquire) == 0 || lists.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &l in lists {
        let key = l as usize;
        let g = LISTS[shard_idx(key)].0.lock().unwrap();
        if let Some(entry) = g.as_ref().and_then(|m| m.get(&key)) {
            for &r in &entry.win {
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
    }
    out
}

/// Return any still-in-flight copy-queue fences (`GetCompletedValue() < value`) covering `parts`.
pub(crate) fn pending_window_part_syncs(parts: &[usize]) -> Vec<(ID3D12Fence, u64)> {
    if WIN_SYNC_COUNT.load(Acquire) == 0 || parts.is_empty() {
        return Vec::new();
    }
    let g = WIN_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else { return Vec::new() };
    let mut out: Vec<(usize, ID3D12Fence, u64)> = Vec::new();
    for &r in parts {
        let Some(entries) = m.get(&r) else { continue };
        for (fk, f, v) in entries {
            let done = unsafe { f.GetCompletedValue() };
            if done < *v && done != u64::MAX {
                if let Some(e) = out.iter_mut().find(|(k, ..)| k == fk) {
                    e.2 = e.2.max(*v);
                } else {
                    out.push((*fk, f.clone(), *v));
                }
            }
        }
    }
    out.into_iter().map(|(_, f, v)| (f, v)).collect()
}

#[inline]
fn shard_idx(list: usize) -> usize {
    (list.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize & (LIST_SHARDS - 1)
}

#[inline]
fn insert_unique(v: &mut Vec<usize>, r: usize) {
    if !v.contains(&r) {
        v.push(r);
    }
}

/// Real list `list` writes or moves real resource `res`.
pub(crate) fn touch(list: *mut c_void, res: *mut c_void) {
    if list.is_null() || res.is_null() {
        return;
    }
    let l = list as usize;
    let r = res as usize;
    let is_win = is_window_part_raw(r);
    let mut g = LISTS[shard_idx(l)].0.lock().unwrap();
    let entry = g.get_or_insert_with(HashMap::new).entry(l).or_default();
    insert_unique(&mut entry.all, r);
    if is_win {
        let was_empty = entry.win.is_empty();
        insert_unique(&mut entry.win, r);
        if was_empty {
            WIN_LISTS_ACTIVE.fetch_add(1, Release);
        }
    }
}

/// Record known streaming window parts directly into both `all` and `win` for `list`.
fn touch_window_batch(list: *mut c_void, parts: &[usize]) {
    if list.is_null() || parts.is_empty() {
        return;
    }
    let l = list as usize;
    let mut g = LISTS[shard_idx(l)].0.lock().unwrap();
    let entry = g.get_or_insert_with(HashMap::new).entry(l).or_default();
    let was_empty = entry.win.is_empty();
    for &r in parts {
        if r != 0 {
            insert_unique(&mut entry.all, r);
            insert_unique(&mut entry.win, r);
        }
    }
    if was_empty && !entry.win.is_empty() {
        WIN_LISTS_ACTIVE.fetch_add(1, Release);
    }
}

/// Batch version of [`touch`] for `list_enhanced_barriers`: acquires the list's shard lock once
/// per barrier call instead of once per barrier entry.
pub(crate) fn touch_batch(list: *mut c_void, resources: &[usize]) {
    if list.is_null() || resources.is_empty() {
        return;
    }
    // Check window-part membership outside `LISTS[shard]` so `WINDOW_PARTS` and `LISTS` never nest.
    let mut win_stack = [0usize; 8];
    let mut win_len = 0usize;
    let mut win_overflow = Vec::new();
    if WIN_RES_COUNT.load(Acquire) != 0 {
        for &r in resources {
            if r != 0 && is_window_part_raw(r) {
                if win_len < win_stack.len() {
                    win_stack[win_len] = r;
                    win_len += 1;
                } else {
                    win_overflow.push(r);
                }
            }
        }
    }
    let l = list as usize;
    let mut g = LISTS[shard_idx(l)].0.lock().unwrap();
    let entry = g.get_or_insert_with(HashMap::new).entry(l).or_default();
    for &r in resources {
        if r != 0 {
            insert_unique(&mut entry.all, r);
        }
    }
    if win_len > 0 {
        let was_empty = entry.win.is_empty();
        for &r in win_stack[..win_len].iter().chain(win_overflow.iter()) {
            insert_unique(&mut entry.win, r);
        }
        if was_empty && !entry.win.is_empty() {
            WIN_LISTS_ACTIVE.fetch_add(1, Release);
        }
    }
}

/// A target or depth view made at real handle `h` over real resource `res` (null: a null view).
pub(crate) fn view(h: usize, res: *mut c_void) {
    view_with_ro(h, res, false);
}

/// Like [`view`], recording whether a depth-stencil view was created read-only
/// (`D3D12_DSV_FLAG_READ_ONLY_DEPTH`, plus `READ_ONLY_STENCIL` for planar depth).
pub(crate) fn view_with_ro(h: usize, res: *mut c_void, read_only_dsv: bool) {
    let mut g = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if res.is_null() {
        m.remove(&h);
    } else {
        m.insert(h, (res as usize, read_only_dsv));
    }
}

/// Look up `(real_resource, read_only_dsv)` for a real RTV/DSV descriptor handle.
#[inline]
pub(crate) fn view_info(h: usize) -> Option<(usize, bool)> {
    let g = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    g.as_ref()?.get(&h).copied()
}

/// Real list `list` writes through the views at real handles `hs` (bound or cleared).
pub(crate) fn through(list: *mut c_void, hs: &[usize]) {
    let mut stack = [0usize; 9];
    let mut overflow = Vec::new();
    let mut n = 0usize;
    {
        let g = VIEWS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = g.as_ref() {
            for h in hs {
                if let Some(&(r, _)) = m.get(h) {
                    if n < stack.len() {
                        stack[n] = r;
                        n += 1;
                    } else {
                        overflow.push(r);
                    }
                }
            }
        }
    }
    if n > 0 {
        touch_batch(list, &stack[..n]);
    }
    if !overflow.is_empty() {
        touch_batch(list, &overflow);
    }
}

/// A game list's PC lists start again: what they noted goes.
pub(crate) fn reset(lists: &[*mut c_void]) {
    for &l in lists {
        let key = l as usize;
        if let Some(m) = LISTS[shard_idx(key)].0.lock().unwrap().as_mut() {
            if let Some(removed) = m.remove(&key) {
                if !removed.win.is_empty() {
                    WIN_LISTS_ACTIVE.fetch_sub(1, Release);
                }
            }
        }
    }
}

/// After a submission's own signal: what its lists noted was last written there.
/// `sync_wait_val` is the highest primary copy-queue fence value this submission waited on
/// before executing (0 if none).
pub(crate) fn ran(lists: &[*mut c_void], fence: &ID3D12Fence, value: u64, sync_wait_val: u64) {
    let mut stack = [0usize; 64];
    let mut stack_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    for &l in lists {
        let key = l as usize;
        let g = LISTS[shard_idx(key)].0.lock().unwrap();
        if let Some(entry) = g.as_ref().and_then(|m| m.get(&key)) {
            for &r in &entry.all {
                if stack_len < stack.len() {
                    stack[stack_len] = r;
                    stack_len += 1;
                } else {
                    overflow.push(r);
                }
            }
        }
    }
    if stack_len == 0 {
        return;
    }
    let fkey = fence.as_raw() as usize;
    let mut g = LAST.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    for &r in stack[..stack_len].iter().chain(overflow.iter()) {
        let entry = m.entry(r).or_default();
        if let Some(pos) = entry.iter().position(|(k, ..)| *k == fkey) {
            if entry[pos].2 < value {
                entry[pos].2 = value;
                entry[pos].3 = sync_wait_val;
            }
            // Keep the most recently written queue last so `last_write` returns it.
            let last_idx = entry.len() - 1;
            if pos != last_idx {
                entry.swap(pos, last_idx);
            }
        } else {
            entry.push((fkey, fence.clone(), value, sync_wait_val));
        }
    }
    LAST_COUNT.store(m.len(), Release);
}

/// The last submission that wrote or moved `res` (the real resource): its queue's fence and the
/// value that fence reaches after it. None: no submission gfx saw did.
pub fn last_write(res: &ID3D12Resource) -> Option<(ID3D12Fence, u64)> {
    if LAST_COUNT.load(Acquire) == 0 {
        return None;
    }
    LAST.lock()
        .unwrap()
        .as_ref()?
        .get(&(res.as_raw() as usize))?
        .last()
        .map(|(_, f, v, _)| (f.clone(), *v))
}

/// Every still-in-flight writing submission on `res` across all game queues (`GetCompletedValue()
/// < value` and device not removed), together with each submission's `sync_wait_val`.
pub fn last_writes_with_sync(res: &ID3D12Resource) -> Vec<(ID3D12Fence, u64, u64)> {
    if LAST_COUNT.load(Acquire) == 0 {
        return Vec::new();
    }
    let g = LAST.lock().unwrap();
    let Some(entries) = g.as_ref().and_then(|m| m.get(&(res.as_raw() as usize))) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (_, f, v, sw) in entries {
        let done = unsafe { f.GetCompletedValue() };
        if done < *v && done != u64::MAX {
            out.push((f.clone(), *v, *sw));
        }
    }
    out
}

/// Every still-in-flight writing submission on `res` across all game queues (`GetCompletedValue()
/// < value` and device not removed). Empty when no game queue has pending writes on `res`.
pub fn last_writes(res: &ID3D12Resource) -> Vec<(ID3D12Fence, u64)> {
    last_writes_with_sync(res).into_iter().map(|(f, v, _)| (f, v)).collect()
}

// ponytail: entries stay after a resource's release; one made later at the same address waits at
// most for a value its queue has passed or will pass (no wrong bytes, no hang). Forget at
// release if the table's size shows.

#[cfg(test)]
mod tests {
    use super::*;

    /// A list's notes reach its texture at the submission's signal; a later submission whose
    /// lists did not touch it leaves it; a reset list's notes go; a view's writes reach its
    /// resource.
    #[test]
    fn the_last_writing_submission_is_kept_per_texture() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first();
        let f: ID3D12Fence = unsafe {
            let x: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = x.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap().CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()
        };
        let (a, b, tex, other) = (0x1000usize as *mut c_void, 0x2000usize as *mut c_void, 0x9000usize as *mut c_void, 0x9100usize as *mut c_void);
        touch(a, tex);
        ran(&[a], &f, 5, 0);
        let got = LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).and_then(|v| v.last()).map(|(_, _, v, _)| *v);
        assert_eq!(got, Some(5));
        touch(b, other);
        ran(&[b], &f, 6, 0);
        assert_eq!(LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).and_then(|v| v.last()).map(|(_, _, v, _)| *v), Some(5), "a later submission that did not touch it");
        reset(&[a]);
        ran(&[a], &f, 7, 0);
        assert_eq!(LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).and_then(|v| v.last()).map(|(_, _, v, _)| *v), Some(5), "a reset list's notes go");
        view(0x77, tex);
        through(a, &[0x77]);
        ran(&[a], &f, 8, 42);
        let rec = LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).and_then(|v| v.last()).map(|(_, _, v, sw)| (*v, *sw));
        assert_eq!(rec, Some((8, 42)), "a write through its view records fence value and sync wait value");
    }

    /// Registered streaming window parts track both directions of cross-queue ordering:
    /// `note_list_window_write` -> `window_parts_touched` -> `last_writes_with_sync`, and
    /// `note_window_part_sync` -> `pending_window_part_syncs` clearing once the copy fence passes.
    #[test]
    fn window_part_bidirectional_sync_tracking() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first();
        let (dev, f_game, f_copy): (ID3D12Device, ID3D12Fence, ID3D12Fence) = unsafe {
            let x: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = x.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            let dev = d.unwrap();
            let f1 = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let f2 = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            (dev, f1, f2)
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 65_536,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut part: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut part) }.unwrap();
        let part = part.unwrap();

        let va_base = 0x79_0000_0000u64;
        register_window_part(va_base, 65_536, &part);
        assert!(is_window_part(&part));

        let list = 0x3333_0000usize as *mut c_void;
        // Outside window range: ignored.
        note_list_window_write(list, 0x1000);
        assert!(window_parts_touched(&[list]).is_empty());

        // Inside window range: touches `part`.
        note_list_window_write(list, va_base + 0x120);
        let touched = window_parts_touched(&[list]);
        assert_eq!(touched, vec![part.as_raw() as usize]);

        // Direction 1: game queue submits write with sync_wait_val = 7.
        ran(&[list], &f_game, 3, 7);
        let ws = last_writes_with_sync(&part);
        assert_eq!(ws.len(), 1);
        assert_eq!((ws[0].1, ws[0].2), (3, 7));
        unsafe { f_game.Signal(3) }.unwrap();
        assert!(last_writes_with_sync(&part).is_empty());

        // Direction 2: copy queue signals utm/copy fence on `part`.
        note_window_part_sync(&part, &f_copy, 9);
        let syncs = pending_window_part_syncs(&touched);
        assert_eq!(syncs.len(), 1);
        assert_eq!(syncs[0].1, 9);
        unsafe { f_copy.Signal(9) }.unwrap();
        assert!(pending_window_part_syncs(&touched).is_empty());
        reset(&[list]);
        assert!(window_parts_touched(&[list]).is_empty());

        // Direct resource-level `touch` and `touch_batch` also feed `window_parts_touched`,
        // and `unregister_window_part` cleans up Bloom/range filters and active-list state.
        let list2 = 0x3334_0000usize as *mut c_void;
        let non_win = 0xdead_beefusize as *mut c_void;
        touch_batch(list2, &[non_win as usize, part.as_raw() as usize]);
        assert!(!is_window_part_raw(non_win as usize));
        assert_eq!(window_parts_touched(&[list2]), vec![part.as_raw() as usize]);
        unregister_window_part(&part);
        assert!(!is_window_part(&part));
        assert!(window_parts_touched(&[list2]).is_empty());
        reset(&[list2]);
    }
}
