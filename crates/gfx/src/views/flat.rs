//! I1 (`VICTORY_DESC_FLAT=shadow|1|0`, default `1`): flat per-handle descriptor metadata and
//! interned raw-twin source table.
//!
//! Replaces the 256-shard `SIDE` and `TWIN_SRC` hash maps (plus per-copy COM AddRef/Release on
//! `TwinSrc` and `pending` bucket scans on non-pending handles) with:
//! - One cache-line-aligned 64-byte seqlock `FlatRecord` per slot of every ordinary CPU-only heap
//!   (`rem`, `facts`, `va`, `twin_id`, `pending`);
//! - One `AtomicU32` `slot_twin` array and one L2-resident 1-bit `slot_pending` bitmap per
//!   view-table slot (beside the existing remainder, facts, and address arrays);
//! - One chunked, lock-free-read intern table (`TWIN_INTERN`) mapping `(res, first, n, rem, uav)`
//!   to a 30-bit generation-tagged `twin_id` (`0` = none), owning the COM `ID3D12Resource` ref so
//!   descriptor copies carry only a `u32` with zero locks and zero AddRef/Release, reclaimed by an
//!   off-thread two-scan mark-and-sweep GC (`gfx-twin-gc`).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{TwinSrc, FACT_WORDS};

/// Switch mode for `VICTORY_DESC_FLAT=shadow|1|0` (default `1`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FlatMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

static MODE_CACHE: AtomicU8 = AtomicU8::new(0);

#[inline]
pub(crate) fn mode() -> FlatMode {
    let v = MODE_CACHE.load(Relaxed);
    if v != 0 {
        return match v {
            2 => FlatMode::Shadow,
            3 => FlatMode::On,
            _ => FlatMode::Off,
        };
    }
    let m = match std::env::var("VICTORY_DESC_FLAT").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => FlatMode::Off,
        Some("shadow") => FlatMode::Shadow,
        _ => FlatMode::On,
    };
    let enc = match m {
        FlatMode::Off => 1,
        FlatMode::Shadow => 2,
        FlatMode::On => 3,
    };
    MODE_CACHE.store(enc, Relaxed);
    m
}

#[cfg(test)]
pub(crate) fn test_set_mode(m: FlatMode) -> FlatMode {
    let prev = mode();
    let enc = match m {
        FlatMode::Off => 1,
        FlatMode::Shadow => 2,
        FlatMode::On => 3,
    };
    MODE_CACHE.store(enc, SeqCst);
    prev
}

/// Bits 0..30: generation-tagged interned `TwinSrc` id (`0` = no raw twin).
pub(crate) const TWIN_ID_MASK: u32 = 0x3FFF_FFFF;
/// Bit 31 of `FlatRecord::twin_id` / `engine::SlotShadow::twin_id`: exact 1-bit indicator that
/// `o3::VIEWS` currently holds a `SavedView` for this handle (replaces 8 MiB bloom filter probes).
pub(crate) const O3_TRACKED_BIT: u32 = 1 << 31;

const TWIN_IDX_MASK: u32 = 0x000F_FFFF; // 20 bits: up to 1,048,575 live unique twin entries
const TWIN_GEN_SHIFT: u32 = 20; // 10 bits: generations 1..=1023 (never 0)
const TWIN_GEN_MAX: u32 = 1023;

pub(crate) static SHADOW_MISMATCHES: host::Counter = host::Counter::new(
    "gfx: I1 flat-descriptor shadow mismatches (old map vs flat record; must be 0)",
);
pub(crate) static SHADOW_PENDING_RACES: host::Counter = host::Counter::new(
    "gfx: I1 shadow benign concurrent pending::keep/made_over races between flat read and pending check",
);
pub(crate) static FLAT_FALLBACKS: host::Counter = host::Counter::new(
    "gfx: I1 flat-descriptor handles outside view table and ordinary heaps (fell back to old map; expected 0)",
);

#[inline]
pub(crate) fn note_mismatch(op: &str, game: usize, detail: impl FnOnce() -> String) {
    if SHADOW_MISMATCHES.hit() <= 32 {
        host::log!("gfx flat shadow MISMATCH [{op}] handle={game:#x}: {}", detail());
    }
}

/// Coherent snapshot of a CPU-only heap handle's flat record.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct FlatSnapshot {
    pub(crate) rem: u32,
    pub(crate) facts: [u32; FACT_WORDS],
    pub(crate) va: u64,
    pub(crate) twin_id: u32,
    pub(crate) pending_id: u32,
    /// Immutable COW shader-visible host slot + 1 (`0` = none / plain CPU-only descriptor).
    pub(crate) host_slot: u32,
    /// Cached shared immutable raw-twin host slot + 1 (`0` = uncached/none).
    pub(crate) twin_hs: u32,
}

/// One 64-byte cache-line-aligned seqlock record per handle in an ordinary CPU-only heap.
///
/// Every payload field is stored as an atomic so concurrent optimistic readers and writers have
/// zero Rust/C++20 data-race UB while compiling to plain loads/stores on x86-64. Writers serialize
/// on `ver`'s low bit (odd = write in progress; even = consistent). `pending` stores the 32-bit
/// interned `pending_id` (`0` = none) in its own word so pending transitions never contend with
/// seqlock metadata writes. `host_slot` and `twin_hs` occupy the final 8 bytes of the 64-byte line.
/// When `facts_shadow` is retired (normal engine mode), `facts[0]` stores the pre-encoded
/// `SLOT_TABLE[STRIDES]` word directly.
#[repr(C, align(64))]
pub(crate) struct FlatRecord {
    ver: AtomicU32,
    rem: AtomicU32,
    twin_id: AtomicU32,
    pending: AtomicU32,
    va: AtomicU64,
    facts: [AtomicU32; FACT_WORDS],
    host_slot: AtomicU32,
    twin_hs: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<FlatRecord>() == 64);

impl FlatRecord {
    pub(crate) const fn new() -> Self {
        Self {
            ver: AtomicU32::new(0),
            rem: AtomicU32::new(0),
            twin_id: AtomicU32::new(0),
            pending: AtomicU32::new(0),
            va: AtomicU64::new(0),
            facts: [const { AtomicU32::new(0) }; FACT_WORDS],
            host_slot: AtomicU32::new(0),
            twin_hs: AtomicU32::new(0),
        }
    }

    #[inline]
    fn lock_write(&self) -> u32 {
        loop {
            let v = self.ver.load(Relaxed) & !1;
            if self.ver.compare_exchange_weak(v, v.wrapping_add(1), Acquire, Relaxed).is_ok() {
                return v;
            }
            std::hint::spin_loop();
        }
    }

    #[inline]
    fn unlock_write(&self, even_ver: u32) {
        self.ver.store(even_ver.wrapping_add(2), Release);
    }

    /// Optimistic lock-free seqlock read: retries while `ver` is odd or changes across the read,
    /// guaranteeing the reader always observes one whole write.
    #[inline]
    pub(crate) fn read(&self) -> FlatSnapshot {
        loop {
            let v0 = self.ver.load(Acquire);
            if (v0 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let rem = self.rem.load(Relaxed);
            let twin_id = self.twin_id.load(Relaxed) & TWIN_ID_MASK;
            let va = self.va.load(Relaxed);
            let facts = std::array::from_fn(|i| self.facts[i].load(Relaxed));
            let host_slot = self.host_slot.load(Relaxed);
            let twin_hs = self.twin_hs.load(Relaxed);
            std::sync::atomic::fence(Acquire);
            if self.ver.load(Relaxed) == v0 {
                let pending_id = self.pending.load(Acquire);
                return FlatSnapshot { rem, facts, va, twin_id, pending_id, host_slot, twin_hs };
            }
            std::hint::spin_loop();
        }
    }

    /// Compact seqlock read for the hot aliased `cpu_heap -> ring` path when `facts_shadow` is
    /// retired: `facts[0]` holds the pre-encoded `SLOT_TABLE[STRIDES]` word directly.
    /// Returns `(host_slot, twin_hs, va, twin_id, pending_id, stride, o3_tracked)`.
    #[inline]
    pub(crate) fn read_alias_compact(&self) -> (u32, u32, u64, u32, u32, u32, bool) {
        loop {
            let v0 = self.ver.load(Acquire);
            if (v0 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let host_slot = self.host_slot.load(Relaxed);
            let twin_hs = self.twin_hs.load(Relaxed);
            let tid_raw = self.twin_id.load(Relaxed);
            let va = self.va.load(Relaxed);
            let stride = self.facts[0].load(Relaxed);
            std::sync::atomic::fence(Acquire);
            if self.ver.load(Relaxed) == v0 {
                let pending_id = self.pending.load(Acquire);
                return (
                    host_slot,
                    twin_hs,
                    va,
                    tid_raw & TWIN_ID_MASK,
                    pending_id,
                    stride,
                    (tid_raw & O3_TRACKED_BIT) != 0,
                );
            }
            std::hint::spin_loop();
        }
    }

    /// Exact 1-bit `O3_TRACKED` flag for this handle (single Relaxed/Acquire load, zero bloom filter).
    #[inline]
    pub(crate) fn o3_tracked(&self) -> bool {
        (self.twin_id.load(Acquire) & O3_TRACKED_BIT) != 0
    }

    /// Set or clear bit 31 (`O3_TRACKED_BIT`) coherently under the seqlock so concurrent `write_*`
    /// calls can never lose the flag update.
    #[inline]
    pub(crate) fn set_o3_tracked(&self, tracked: bool) {
        let cur = self.twin_id.load(Relaxed);
        if ((cur & O3_TRACKED_BIT) != 0) == tracked {
            return;
        }
        let v = self.lock_write();
        let now = self.twin_id.load(Relaxed);
        let next = if tracked { now | O3_TRACKED_BIT } else { now & !O3_TRACKED_BIT };
        self.twin_id.store(next, Relaxed);
        self.unlock_write(v);
    }

    /// Single-word atomic read of `twin_id`.
    #[inline]
    pub(crate) fn read_twin_id(&self) -> u32 {
        self.twin_id.load(Acquire) & TWIN_ID_MASK
    }

    /// Relaxed read of `twin_id` for the background mark-and-sweep GC root scan.
    #[inline]
    pub(crate) fn read_twin_id_relaxed(&self) -> u32 {
        self.twin_id.load(Relaxed) & TWIN_ID_MASK
    }

    /// Single-word atomic read of `pending_id` (`0` = none; independent of seqlock).
    #[inline]
    pub(crate) fn read_pending_id(&self) -> u32 {
        self.pending.load(Acquire)
    }

    #[inline]
    fn store_tid_preserve_hi(&self, twin_id: u32) {
        let hi = self.twin_id.load(Relaxed) & !TWIN_ID_MASK;
        self.twin_id.store(hi | (twin_id & TWIN_ID_MASK), Relaxed);
    }

    /// Write side metadata + `twin_id` coherently under seqlock without touching `pending` or `host_slot`.
    #[inline]
    pub(crate) fn write_copy(&self, rem: u32, facts: [u32; FACT_WORDS], va: u64, twin_id: u32) {
        let v = self.lock_write();
        self.rem.store(rem, Relaxed);
        self.store_tid_preserve_hi(twin_id);
        self.va.store(va, Relaxed);
        for i in 0..FACT_WORDS {
            self.facts[i].store(facts[i], Relaxed);
        }
        self.twin_hs.store(0, Relaxed);
        self.unlock_write(v);
    }

    /// Compact variant of `write_copy` when `facts_shadow` is retired: writes pre-encoded `stride`
    /// into `facts[0]` directly without touching `facts[1..8]`.
    #[inline]
    pub(crate) fn write_copy_compact(&self, rem: u32, stride: u32, va: u64, twin_id: u32) {
        let v = self.lock_write();
        self.rem.store(rem, Relaxed);
        self.store_tid_preserve_hi(twin_id);
        self.va.store(va, Relaxed);
        self.facts[0].store(stride, Relaxed);
        self.twin_hs.store(0, Relaxed);
        self.unlock_write(v);
    }

    /// Write side metadata + `twin_id` + `host_slot` + `twin_hs` coherently under seqlock,
    /// returning the previous `host_slot` (`old_hs + 1`, or `0` if none) so the caller can release it.
    #[inline]
    pub(crate) fn write_copy_with_host(
        &self,
        rem: u32,
        facts: [u32; FACT_WORDS],
        va: u64,
        twin_id: u32,
        host_slot: u32,
        twin_hs: u32,
    ) -> u32 {
        let v = self.lock_write();
        let prev = self.host_slot.load(Relaxed);
        self.rem.store(rem, Relaxed);
        self.store_tid_preserve_hi(twin_id);
        self.va.store(va, Relaxed);
        for i in 0..FACT_WORDS {
            self.facts[i].store(facts[i], Relaxed);
        }
        self.host_slot.store(host_slot, Relaxed);
        self.twin_hs.store(twin_hs, Relaxed);
        self.unlock_write(v);
        prev
    }

    /// Compact variant of `write_copy_with_host` when `facts_shadow` is retired: stores pre-encoded
    /// `stride` directly into `facts[0]`, skipping the 8-word facts loop.
    #[inline]
    pub(crate) fn write_copy_with_host_compact(
        &self,
        rem: u32,
        stride: u32,
        va: u64,
        twin_id: u32,
        host_slot: u32,
        twin_hs: u32,
    ) -> u32 {
        let v = self.lock_write();
        let prev = self.host_slot.load(Relaxed);
        self.rem.store(rem, Relaxed);
        self.store_tid_preserve_hi(twin_id);
        self.va.store(va, Relaxed);
        self.facts[0].store(stride, Relaxed);
        self.host_slot.store(host_slot, Relaxed);
        self.twin_hs.store(twin_hs, Relaxed);
        self.unlock_write(v);
        prev
    }

    /// Lazily cache `th + 1` in `twin_hs` under the seqlock iff `twin_id` still equals `expected_tid`.
    #[inline]
    pub(crate) fn try_cache_twin_hs(&self, expected_tid: u32, th: u32) {
        let expected = expected_tid & TWIN_ID_MASK;
        if expected == 0 {
            return;
        }
        let v = self.lock_write();
        if (self.twin_id.load(Relaxed) & TWIN_ID_MASK) == expected {
            self.twin_hs.store(th + 1, Relaxed);
        }
        self.unlock_write(v);
    }

    /// Replace only `host_slot` under seqlock, returning the previous `host_slot`.
    #[inline]
    pub(crate) fn swap_host_slot(&self, host_slot: u32) -> u32 {
        let v = self.lock_write();
        let prev = self.host_slot.load(Relaxed);
        self.host_slot.store(host_slot, Relaxed);
        self.unlock_write(v);
        prev
    }

    #[inline]
    pub(crate) fn write_rem(&self, rem: u32) {
        let v = self.lock_write();
        self.rem.store(rem, Relaxed);
        self.unlock_write(v);
    }

    #[inline]
    pub(crate) fn write_facts(&self, facts: [u32; FACT_WORDS]) {
        let v = self.lock_write();
        for i in 0..FACT_WORDS {
            self.facts[i].store(facts[i], Relaxed);
        }
        self.unlock_write(v);
    }

    #[inline]
    pub(crate) fn write_stride(&self, stride: u32) {
        let v = self.lock_write();
        self.facts[0].store(stride, Relaxed);
        self.unlock_write(v);
    }

    #[inline]
    pub(crate) fn write_va(&self, va: u64) {
        let v = self.lock_write();
        self.va.store(va, Relaxed);
        self.unlock_write(v);
    }

    /// Replace `twin_id` coherently under seqlock without touching `pending`.
    #[inline]
    pub(crate) fn write_twin_id(&self, twin_id: u32) {
        let v = self.lock_write();
        self.store_tid_preserve_hi(twin_id);
        self.twin_hs.store(0, Relaxed);
        self.unlock_write(v);
    }

    /// Set or clear `pending_id` directly (plain Release store).
    #[inline]
    pub(crate) fn set_pending_id(&self, pid: u32) {
        if self.pending.load(Relaxed) != pid {
            self.pending.store(pid, Release);
        }
    }
}

// --- Interned TwinSrc table --------------------------------------------------------------------

/// Lock-free read payload of an interned `TwinSrc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct TwinData {
    pub(crate) res_raw: usize,
    pub(crate) first: u64,
    pub(crate) n: u32,
    pub(crate) rem: u32,
    pub(crate) uav: bool,
}

impl TwinData {
    #[inline]
    pub(crate) fn facts(&self) -> [u32; FACT_WORDS] {
        [1 | (self.uav as u32) << 8, 4, self.n, self.n * 4, 39, 0x1688, 1, 0]
    }
}

/// Sentinel stored in `TwinSlot::host_slot` while one thread initializes its shared shader-visible
/// host descriptor slot on first use.
const HOST_SLOT_BUSY: u32 = u32::MAX;

#[repr(C, align(64))]
struct TwinSlot {
    ver: AtomicU32,
    gen: AtomicU32,
    n: AtomicU32,
    rem: AtomicU32,
    uav: AtomicU32,
    /// Shared immutable shader-visible host slot (`0` = unmaterialized, `HOST_SLOT_BUSY` = single-flight
    /// creating, `th + 1` = ready). Returned to `Views::spare` only by GC after `deferred_drop` grace.
    host_slot: AtomicU32,
    res_raw: AtomicUsize,
    first: AtomicU64,
    used: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<TwinSlot>() == 64);

impl TwinSlot {
    const fn new() -> Self {
        Self {
            ver: AtomicU32::new(0),
            gen: AtomicU32::new(0),
            n: AtomicU32::new(0),
            rem: AtomicU32::new(0),
            uav: AtomicU32::new(0),
            host_slot: AtomicU32::new(0),
            res_raw: AtomicUsize::new(0),
            first: AtomicU64::new(0),
            used: AtomicU64::new(0),
        }
    }

    /// Called exclusively under `TWIN_OWNER` lock.
    fn write(&self, gen: u32, d: TwinData, now: u64) {
        let v = self.ver.load(Relaxed);
        self.ver.store(v.wrapping_add(1), Release);
        std::sync::atomic::fence(Release);
        self.gen.store(gen, Relaxed);
        self.res_raw.store(d.res_raw, Relaxed);
        self.first.store(d.first, Relaxed);
        self.n.store(d.n, Relaxed);
        self.rem.store(d.rem, Relaxed);
        self.uav.store(d.uav as u32, Relaxed);
        self.host_slot.store(0, Relaxed);
        self.used.store(now, Relaxed);
        self.ver.store(v.wrapping_add(2), Release);
    }

    /// Invalidate slot and extract any shared host slot for deferred return (called under `TWIN_OWNER`
    /// lock when retiring an entry unreachable across two GC scans).
    fn clear_and_take_host_slot(&self) -> Option<u32> {
        while self.host_slot.load(Acquire) == HOST_SLOT_BUSY {
            std::hint::spin_loop();
        }
        let v = self.ver.load(Relaxed);
        self.ver.store(v.wrapping_add(1), Release);
        std::sync::atomic::fence(Release);
        self.gen.store(0, Relaxed);
        self.res_raw.store(0, Relaxed);
        let prev = self.host_slot.swap(0, AcqRel);
        self.ver.store(v.wrapping_add(2), Release);
        (prev != 0 && prev != HOST_SLOT_BUSY).then(|| prev - 1)
    }

    /// Lock-free fast read of an already-materialized shared host slot (`th`), stamping `used = now`.
    #[inline]
    fn read_ready_host_slot(&self, expected_gen: u32, now: u64) -> Option<u32> {
        loop {
            let v0 = self.ver.load(Acquire);
            if (v0 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let gen = self.gen.load(Relaxed);
            if gen != expected_gen {
                std::sync::atomic::fence(Acquire);
                if self.ver.load(Relaxed) == v0 {
                    return None;
                }
                continue;
            }
            let hs = self.host_slot.load(Acquire);
            std::sync::atomic::fence(Acquire);
            if self.ver.load(Relaxed) == v0 {
                if hs != 0 && hs != HOST_SLOT_BUSY {
                    if self.used.load(Relaxed) != now {
                        self.used.store(now, Relaxed);
                    }
                    return Some(hs - 1);
                }
                return None;
            }
            std::hint::spin_loop();
        }
    }

    #[inline]
    fn read(&self, expected_gen: u32, now: u64) -> Option<TwinData> {
        loop {
            let v0 = self.ver.load(Acquire);
            if (v0 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let gen = self.gen.load(Relaxed);
            if gen != expected_gen {
                std::sync::atomic::fence(Acquire);
                if self.ver.load(Relaxed) == v0 {
                    return None;
                }
                continue;
            }
            let res_raw = self.res_raw.load(Relaxed);
            let first = self.first.load(Relaxed);
            let n = self.n.load(Relaxed);
            let rem = self.rem.load(Relaxed);
            let uav = self.uav.load(Relaxed) != 0;
            std::sync::atomic::fence(Acquire);
            if self.ver.load(Relaxed) == v0 {
                if self.used.load(Relaxed) != now {
                    self.used.store(now, Relaxed);
                }
                return (res_raw != 0).then_some(TwinData { res_raw, first, n, rem, uav });
            }
            std::hint::spin_loop();
        }
    }
}

const CHUNK_SIZE: usize = 1024;
const MAX_CHUNKS: usize = 1024;
static TWIN_CHUNKS: [AtomicPtr<[TwinSlot; CHUNK_SIZE]>; MAX_CHUNKS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_CHUNKS];

type TwinKey = (usize, u64, u32, u32, bool);

#[derive(Default)]
struct TwinFxHasher(u64);
impl Hasher for TwinFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
}

const TWIN_DEDUP_SHARDS: usize = 64;
type TwinDedupMap = HashMap<TwinKey, u32, BuildHasherDefault<TwinFxHasher>>;

#[repr(align(64))]
struct TwinDedupShard(Mutex<Option<TwinDedupMap>>);
impl TwinDedupShard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}

/// 64-way sharded dedup lookup in front of `TWIN_OWNER`: dedup hits across recording threads take
/// only one shard mutex with zero global `TWIN_OWNER` contention and zero COM AddRef/Release.
/// Canonical lock order whenever both are held: `TWIN_DEDUP[shard]` BEFORE `TWIN_OWNER`.
static TWIN_DEDUP: [TwinDedupShard; TWIN_DEDUP_SHARDS] = [const { TwinDedupShard::new() }; TWIN_DEDUP_SHARDS];

#[inline]
fn twin_dedup_shard(key: &TwinKey) -> usize {
    let mut h = TwinFxHasher::default();
    key.hash(&mut h);
    (h.finish() as usize) & (TWIN_DEDUP_SHARDS - 1)
}

#[derive(Default)]
struct TwinOwner {
    /// Per slot: `(gen, key, resource, unmarked_since)` where `unmarked_since == 0` while live/marked,
    /// or the first GC scan present where the slot was unreachable (`!marked && used < scan_start`).
    owned: Vec<Option<(u32, TwinKey, ID3D12Resource, u64)>>,
    free: Vec<(u32, u32)>,
    /// Deferred retirement past the 4-present grace window: `(retired_at, idx, next_gen, res, shared_host_slot)`.
    deferred_drop: Vec<(u64, u32, u32, ID3D12Resource, Option<u32>)>,
    live: usize,
}

static TWIN_OWNER: Mutex<Option<TwinOwner>> = Mutex::new(None);
static TWIN_INTERN_LIVE: AtomicUsize = AtomicUsize::new(0);
static TWIN_OWNED_LEN: AtomicUsize = AtomicUsize::new(0);
static TWIN_DEFERRED_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn pack_twin_id(idx: u32, gen: u32) -> u32 {
    ((gen & TWIN_GEN_MAX) << TWIN_GEN_SHIFT) | ((idx + 1) & TWIN_IDX_MASK)
}

#[inline]
fn unpack_twin_id(id: u32) -> Option<(usize, u32)> {
    let raw = id & TWIN_ID_MASK;
    if raw == 0 {
        return None;
    }
    let idx = (raw & TWIN_IDX_MASK).checked_sub(1)? as usize;
    let gen = (raw >> TWIN_GEN_SHIFT) & TWIN_GEN_MAX;
    (gen != 0).then_some((idx, gen))
}

#[inline]
fn twin_slot(idx: usize) -> Option<&'static TwinSlot> {
    let ci = idx / CHUNK_SIZE;
    if ci >= MAX_CHUNKS {
        return None;
    }
    let ptr = TWIN_CHUNKS[ci].load(Acquire);
    if ptr.is_null() {
        return None;
    }
    // SAFETY: chunks are leaked static boxes initialized before their pointer is published with Release.
    Some(unsafe { &(*ptr)[idx % CHUNK_SIZE] })
}

fn ensure_twin_slot(idx: usize) -> Option<&'static TwinSlot> {
    let ci = idx / CHUNK_SIZE;
    if ci >= MAX_CHUNKS {
        return None;
    }
    let mut ptr = TWIN_CHUNKS[ci].load(Acquire);
    if ptr.is_null() {
        let boxed: Box<[TwinSlot; CHUNK_SIZE]> =
            Box::new(std::array::from_fn(|_| TwinSlot::new()));
        let raw = Box::into_raw(boxed);
        TWIN_CHUNKS[ci].store(raw, Release);
        ptr = raw;
    }
    Some(unsafe { &(*ptr)[idx % CHUNK_SIZE] })
}

/// Intern `(res, first, n, rem, uav)` into the twin table, returning its generation-tagged
/// `twin_id` (non-zero). Dedup hits take only 1 of 64 shards and perform zero COM AddRef/Release;
/// `res` is cloned only on a miss.
pub(crate) fn intern_twin_borrowed(res: &ID3D12Resource, first: u64, n: u32, rem: u32, uav: bool) -> u32 {
    #[cfg(test)]
    let _table = test_table::shared();
    let res_raw = Interface::as_raw(res) as usize;
    let key: TwinKey = (res_raw, first, n, rem, uav);
    let now = super::presents_now();
    let shard = twin_dedup_shard(&key);
    let mut dg = TWIN_DEDUP[shard].0.lock().unwrap_or_else(|e| e.into_inner());
    let dm = dg.get_or_insert_with(Default::default);
    if let Some(&id) = dm.get(&key) {
        if let Some((idx, _)) = unpack_twin_id(id) {
            if let Some(slot) = twin_slot(idx) {
                if slot.used.load(Relaxed) != now {
                    slot.used.store(now, Release);
                }
            }
        }
        return id;
    }
    let id = {
        let mut g = TWIN_OWNER.lock().unwrap_or_else(|e| e.into_inner());
        let o = g.get_or_insert_with(TwinOwner::default);
        let (idx, gen) = match o.free.pop() {
            Some(pair) => pair,
            None => {
                let idx = o.owned.len() as u32;
                if idx as usize >= MAX_CHUNKS * CHUNK_SIZE || idx >= TWIN_IDX_MASK {
                    return host::stop!(
                        "gfx: interned raw-twin table full (1,048,575 live twins; twin omitted)",
                        0
                    );
                }
                o.owned.push(None);
                TWIN_OWNED_LEN.store(o.owned.len(), Release);
                (idx, 1u32)
            }
        };
        let Some(slot) = ensure_twin_slot(idx as usize) else {
            return 0;
        };
        let id = pack_twin_id(idx, gen);
        slot.write(gen, TwinData { res_raw, first, n, rem, uav }, now);
        o.owned[idx as usize] = Some((gen, key, res.clone(), 0));
        o.live += 1;
        TWIN_INTERN_LIVE.store(o.live, Relaxed);
        id
    };
    dm.insert(key, id);
    id
}

/// Intern `t` into the twin table, returning its generation-tagged `twin_id` (non-zero).
/// Called only at view creation (`set_twin`), never on descriptor copies.
pub(crate) fn intern_twin(t: TwinSrc) -> u32 {
    intern_twin_borrowed(&t.res, t.first, t.n, t.rem, t.uav)
}

/// Lock-free lookup of an interned `TwinSrc` by its 30-bit `twin_id`.
#[inline]
pub(crate) fn get_twin(twin_id: u32) -> Option<TwinData> {
    let (idx, gen) = unpack_twin_id(twin_id)?;
    let slot = twin_slot(idx)?;
    slot.read(gen, super::presents_now())
}

/// Lock-free lookup of a `twin_id`'s already-materialized shared shader-visible host slot (`th`).
#[inline]
pub(crate) fn twin_host_slot(twin_id: u32) -> Option<u32> {
    let (idx, gen) = unpack_twin_id(twin_id)?;
    let slot = twin_slot(idx)?;
    slot.read_ready_host_slot(gen, super::presents_now())
}

/// Lock-free fast path + single-flight initializer for a `twin_id`'s shared immutable shader-visible
/// host slot. Returns `Some((host_slot, was_hit))` (`was_hit == true` means zero driver calls and
/// zero WC writes; `was_hit == false` means `init` materialized the descriptor once).
#[inline]
pub(crate) fn get_or_init_twin_host_slot<F>(twin_id: u32, mut init: F) -> Option<(u32, bool)>
where
    F: FnMut(TwinData) -> Option<u32>,
{
    let (idx, gen) = unpack_twin_id(twin_id)?;
    let slot = twin_slot(idx)?;
    let now = super::presents_now();
    if let Some(th) = slot.read_ready_host_slot(gen, now) {
        return Some((th, true));
    }
    // Slow path: read TwinData (also stamps `used = now`, keeping slot alive for GC) and single-flight init.
    let td = slot.read(gen, now)?;
    loop {
        match slot.host_slot.compare_exchange(0, HOST_SLOT_BUSY, AcqRel, Acquire) {
            Ok(_) => {
                // Re-verify generation after winning CAS in case GC retired this slot right before `used = now`.
                if slot.gen.load(Acquire) != gen {
                    slot.host_slot.store(0, Release);
                    return None;
                }
                match init(td) {
                    Some(th) => {
                        slot.host_slot.store(th + 1, Release);
                        return Some((th, false));
                    }
                    None => {
                        slot.host_slot.store(0, Release);
                        return None;
                    }
                }
            }
            Err(HOST_SLOT_BUSY) => {
                std::hint::spin_loop();
                if slot.gen.load(Acquire) != gen {
                    return None;
                }
            }
            Err(cur) => {
                if slot.gen.load(Acquire) != gen {
                    return None;
                }
                if cur != 0 {
                    return Some((cur - 1, true));
                }
            }
        }
    }
}

/// Refresh `slot.used` for a `twin_id` copied into a CPU-only heap (or via API copy) without
/// calling `get_twin`, ensuring the background mark-and-sweep GC always sees active copies.
#[inline]
pub(crate) fn touch_twin(twin_id: u32) {
    let Some((idx, _)) = unpack_twin_id(twin_id) else { return };
    let Some(slot) = twin_slot(idx) else { return };
    let now = super::presents_now();
    if slot.used.load(Relaxed) != now {
        slot.used.store(now, Relaxed);
    }
}

/// Number of currently live entries in the interned twin table (for gauges and tests).
pub(crate) fn intern_live() -> usize {
    TWIN_INTERN_LIVE.load(Relaxed)
}

/// Called once per Present from `viewcache::frame_done()`. Never locks `TWIN_OWNER` on the
/// Present thread: wakes the background `gfx-twin-gc` thread every 32 presents to mark reachable
/// `twin_id`s across `Views::slot_twin` and all ordinary descriptor heaps, retiring unreachable
/// entries (including transient views on long-lived buffers like the graphics heap) after two
/// consecutive unmarked scans (~64 presents) and handing released resources to `gfx-vc-reaper`.
pub(crate) fn maybe_gc_twins(now: u64) {
    if mode() == FlatMode::Off {
        return;
    }
    let mark_mask = if super::shared_twin_pressure() { 7 } else { 31 };
    let want_mark = (now & mark_mask) == 0 && TWIN_INTERN_LIVE.load(Relaxed) > 0;
    let want_drain = (now & 3) == 0 && TWIN_DEFERRED_COUNT.load(Relaxed) > 0;
    if !want_mark && !want_drain {
        return;
    }
    #[cfg(test)]
    {
        run_twin_gc_pass(now, want_mark);
    }
    #[cfg(not(test))]
    {
        static TX: std::sync::OnceLock<std::sync::mpsc::SyncSender<(u64, bool)>> =
            std::sync::OnceLock::new();
        let tx = TX.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(u64, bool)>(4);
            let _ = std::thread::Builder::new()
                .name("gfx-twin-gc".into())
                .spawn(move || {
                    while let Ok((mut present, mut do_mark)) = rx.recv() {
                        // Coalesce queued ticks so background GC never builds a backlog.
                        while let Ok((p2, m2)) = rx.try_recv() {
                            present = p2;
                            do_mark |= m2;
                        }
                        run_twin_gc_pass(present, do_mark);
                    }
                });
            tx
        });
        let _ = tx.try_send((now, want_mark));
    }
}

/// Two-phase mark-and-sweep GC pass for `TWIN_INTERN`.
///
/// Phase 1 (off-lock): scans `Views::slot_twin` and every ordinary heap's `FlatRecord::twin_id`
/// into a local bitset. Phase 2 (under `TWIN_OWNER`):
/// - Drains `deferred_drop` entries past the 4-present grace period and recycles `(idx, gen+1)`.
/// - For each `idx < cap`: clears `unmarked_since` if marked or touched since `scan_start`;
///   otherwise stamps `unmarked_since = scan_start` on first miss, and retires the slot once a
///   second scan at least 32 presents later still finds it unmarked and untouched (`used < since`).
fn run_twin_gc_pass(now: u64, do_mark: bool) {
    #[cfg(test)]
    let _table = test_table::shared();
    let mut marked: Vec<u64> = Vec::new();
    let mut cap = 0usize;
    let scan_start = super::presents_now().max(now);
    if do_mark {
        cap = TWIN_OWNED_LEN.load(Acquire);
        if cap > 0 {
            marked.resize(cap.div_ceil(64), 0u64);
            let mut mark_tid = |tid: u32| {
                if let Some((idx, _)) = unpack_twin_id(tid) {
                    if idx < cap {
                        marked[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
            };
            if let Some(v) = super::get() {
                crate::engine::visit_slot_twin_ids(v.slots_len(), &mut mark_tid);
            }
            crate::visit_heap_flat_twin_ids(mark_tid);
        }
    }

    let mut to_drop: Vec<ID3D12Resource> = Vec::new();
    let mut to_free_host_slots: Vec<u32> = Vec::new();
    let mut candidates: Vec<(usize, u32, TwinKey, u64)> = Vec::new();
    {
        let mut g = TWIN_OWNER.lock().unwrap_or_else(|e| e.into_inner());
        let Some(o) = g.as_mut() else { return };
        // Stage 1: release deferred resources and shared host slots past the 4-present grace window.
        let mut i = 0;
        while i < o.deferred_drop.len() {
            if scan_start >= o.deferred_drop[i].0.saturating_add(4) {
                let (_, idx, next_gen, res, retired_hs) = o.deferred_drop.swap_remove(i);
                o.free.push((idx, next_gen));
                to_drop.push(res);
                if let Some(th) = retired_hs {
                    to_free_host_slots.push(th);
                }
            } else {
                i += 1;
            }
        }
        // Stage 2a: collect retirement candidates (release `TWIN_OWNER` before acquiring any
        // `TWIN_DEDUP[shard]` so canonical lock order `TWIN_DEDUP[shard] -> TWIN_OWNER` holds).
        if do_mark && cap > 0 {
            let limit = cap.min(o.owned.len());
            for idx in 0..limit {
                let is_marked = (marked[idx >> 6] & (1u64 << (idx & 63))) != 0;
                if let Some(entry) = o.owned[idx].as_mut() {
                    let used = twin_slot(idx).map_or(0, |s| s.used.load(Acquire));
                    if is_marked || used >= scan_start {
                        entry.3 = 0;
                    } else if entry.3 == 0 {
                        entry.3 = scan_start;
                    } else if scan_start >= entry.3.saturating_add(32) && used < entry.3 {
                        candidates.push((idx, entry.0, entry.1, entry.3));
                    } else if used >= entry.3 {
                        entry.3 = 0;
                    }
                }
            }
        }
        TWIN_DEFERRED_COUNT.store(o.deferred_drop.len(), Relaxed);
    }
    // Stage 2b: retire candidates grouped by dedup shard, holding `TWIN_DEDUP[shard] -> TWIN_OWNER`
    // and re-checking `used < since` after unpublishing from `TWIN_DEDUP` so a concurrent hit
    // on `intern_twin_borrowed` is never retired out from under its caller.
    if !candidates.is_empty() {
        let mut by_shard: [Vec<(usize, u32, TwinKey, u64)>; TWIN_DEDUP_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for c in candidates {
            by_shard[twin_dedup_shard(&c.2)].push(c);
        }
        for (shard, batch) in by_shard.into_iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            let mut dg = TWIN_DEDUP[shard].0.lock().unwrap_or_else(|e| e.into_inner());
            let mut g = TWIN_OWNER.lock().unwrap_or_else(|e| e.into_inner());
            let Some(o) = g.as_mut() else { continue };
            for (idx, gen, key, since) in batch {
                let expected_id = pack_twin_id(idx as u32, gen);
                let still_unused = twin_slot(idx).map_or(0, |s| s.used.load(Acquire)) < since;
                if !still_unused {
                    if let Some(Some(entry)) = o.owned.get_mut(idx) {
                        if entry.0 == gen {
                            entry.3 = 0;
                        }
                    }
                    continue;
                }
                if let Some(dm) = dg.as_mut() {
                    if dm.get(&key).copied() == Some(expected_id) {
                        dm.remove(&key);
                    }
                }
                if let Some(Some(entry)) = o.owned.get(idx) {
                    if entry.0 != gen {
                        continue;
                    }
                }
                if let Some((g_cur, _, res, _)) = o.owned[idx].take() {
                    let retired_hs = twin_slot(idx).and_then(|slot| slot.clear_and_take_host_slot());
                    let next_gen = if g_cur >= TWIN_GEN_MAX { 1 } else { g_cur + 1 };
                    o.deferred_drop.push((scan_start, idx as u32, next_gen, res, retired_hs));
                    o.live = o.live.saturating_sub(1);
                }
            }
            TWIN_INTERN_LIVE.store(o.live, Relaxed);
            TWIN_DEFERRED_COUNT.store(o.deferred_drop.len(), Relaxed);
        }
    }
    if !to_free_host_slots.is_empty() {
        super::give_back_shared_twin_slots(&to_free_host_slots);
    }
    crate::viewcache::drop_evicted_resources(to_drop);
}

/// The intern table is one for the process, and the tests run side by side: any test's intern
/// takes a slot another test's sweep freed, and any test's sweep retires what another left
/// unreferenced. A test that proves which slot a release frees and who gets it next takes the
/// table alone for that; every intern and sweep of the others waits meanwhile.
#[cfg(test)]
mod test_table {
    use std::cell::Cell;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    static TABLE: RwLock<()> = RwLock::new(());
    thread_local! {
        /// The calling thread holds the table alone (its own interns and sweeps go straight on).
        static ALONE: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn shared() -> Option<RwLockReadGuard<'static, ()>> {
        (!ALONE.get()).then(|| TABLE.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) struct Alone(#[allow(dead_code)] RwLockWriteGuard<'static, ()>);

    pub(super) fn alone() -> Alone {
        let g = TABLE.write().unwrap_or_else(|e| e.into_inner());
        ALONE.set(true);
        Alone(g)
    }

    impl Drop for Alone {
        fn drop(&mut self) {
            ALONE.set(false);
        }
    }
}

#[cfg(test)]
pub(crate) fn sweep_twins_for_test(now: u64, do_mark: bool) {
    let prev = test_set_mode(FlatMode::On);
    run_twin_gc_pass(now, do_mark);
    test_set_mode(prev);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// I1 stress test: 8 threads with fixed deterministic seeds and fixed operation count
    /// concurrently write and read shared `FlatRecord` slots; every read must observe a coherent
    /// write (zero torn tuples across `rem`, `facts`, `va`, and `twin_id`).
    #[test]
    fn seqlock_eight_threads_no_torn_records() {
        const SLOTS: usize = 16;
        const OPS: u32 = 40_000;
        let records: &'static [FlatRecord] =
            Box::leak((0..SLOTS).map(|_| FlatRecord::new()).collect::<Vec<_>>().into_boxed_slice());

        let threads: Vec<_> = (0..8u32)
            .map(|tid| {
                std::thread::spawn(move || {
                    let mut state = 0x9e37_79b9_u64.wrapping_mul((tid + 1) as u64) ^ 0x1234_5678;
                    let mut next = || -> u32 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (state >> 32) as u32
                    };
                    let mut reads = 0u32;
                    for step in 0..OPS {
                        let slot = (next() as usize) % SLOTS;
                        if (step & 1) == 0 {
                            // Writer: encode tag `k` coherently across all 4 fields.
                            let k = (tid << 20) | (step + 1);
                            let facts = std::array::from_fn(|i| k.wrapping_add(i as u32 * 17));
                            let va = ((k as u64) << 24) | (k as u64);
                            let twin_id = k & TWIN_ID_MASK;
                            records[slot].write_copy(k, facts, va, twin_id);
                        } else {
                            // Reader: every field must agree on the same tag `k` (or all zeros initially).
                            let s = records[slot].read();
                            reads += 1;
                            if s.rem == 0 {
                                assert_eq!(s.facts, [0; FACT_WORDS], "torn zero read on facts");
                                assert_eq!(s.va, 0, "torn zero read on va");
                                assert_eq!(s.twin_id, 0, "torn zero read on twin_id");
                            } else {
                                let k = s.rem;
                                let expected_facts = std::array::from_fn(|i| k.wrapping_add(i as u32 * 17));
                                let expected_va = ((k as u64) << 24) | (k as u64);
                                let expected_tid = k & TWIN_ID_MASK;
                                assert_eq!(s.facts, expected_facts, "torn facts for tag {k:#x}");
                                assert_eq!(s.va, expected_va, "torn va for tag {k:#x}");
                                assert_eq!(s.twin_id, expected_tid, "torn twin_id for tag {k:#x}");
                            }
                        }
                    }
                    reads
                })
            })
            .collect();

        let total_reads: u32 = threads.into_iter().map(|t| t.join().unwrap()).sum();
        assert_eq!(total_reads, 8 * (OPS / 2));
    }

    /// I1 intern-table test: identical `TwinSrc` values deduplicate to the same 32-bit ID,
    /// `get_twin` returns exact fields lock-free, releasing the external resource and sweeping
    /// invalidates the stale ID (ABA-safe via generation bump), and the freed slot index is handed
    /// out again with `gen + 1`. It has the table alone (`test_table`): the sweeps retire what the
    /// other tests left unreferenced too, so the freed slot is one of those the next interns get,
    /// in the table's order, not always the first.
    #[test]
    fn twin_intern_dedup_and_id_reuse_after_release() {
        let dev = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(|| crate::make_device().unwrap())
            .unwrap()
            .join()
            .unwrap();
        let res_a = crate::passes::tests::uav_buffer(&dev, 512);
        let res_b = crate::passes::tests::uav_buffer(&dev, 512);
        let raw_a = Interface::as_raw(&res_a) as usize;
        let raw_b = Interface::as_raw(&res_b) as usize;
        let _alone = test_table::alone();

        let id1 = intern_twin(TwinSrc { res: res_a.clone(), first: 12, n: 32, rem: 4, uav: false });
        let id1_dup = intern_twin(TwinSrc { res: res_a.clone(), first: 12, n: 32, rem: 4, uav: false });
        assert_ne!(id1, 0);
        assert_eq!(id1, id1_dup, "identical TwinSrc must deduplicate to the same id");
        assert_eq!(
            get_twin(id1),
            Some(TwinData { res_raw: raw_a, first: 12, n: 32, rem: 4, uav: false })
        );

        let (idx1, gen1) = unpack_twin_id(id1).unwrap();
        // Keep `res_a` alive externally (`com_refs >= 2`, matching long-lived graphics heap):
        // mark-and-sweep GC must STILL reclaim `id1` once no descriptor handle references it.
        let t1 = super::super::presents_now() + 10;
        sweep_twins_for_test(t1, true);
        assert!(get_twin(id1).is_some(), "first unmarked scan must not retire yet (2-scan grace)");
        // Wait: `get_twin` above refreshed `used`; advance past both grace scans cleanly.
        let t2 = super::super::presents_now() + 20;
        sweep_twins_for_test(t2, true);
        sweep_twins_for_test(t2 + 32, true);
        assert_eq!(get_twin(id1), None, "two consecutive unmarked scans must retire unreachable twin");

        // Advance past the 4-present deferred-drop grace period: drain recycles `(idx1, gen1+1)`.
        sweep_twins_for_test(t2 + 37, false);

        // Fresh TwinSrc values take the freed slot indices: one of them the released one, with an
        // incremented generation (at most one intern per slot the table has, before it grows).
        let slots = TWIN_OWNED_LEN.load(Acquire) as u64;
        let again = (0..=slots).find_map(|k| {
            let id = intern_twin(TwinSrc { res: res_b.clone(), first: 24 + 4 * k, n: 64, rem: 8, uav: true });
            let (idx, gen) = unpack_twin_id(id).unwrap();
            (idx == idx1).then_some((id, gen, k))
        });
        let (id2, gen2, k) = again.expect("intern table must reuse released slot index");
        assert_eq!(gen2, gen1 + 1, "reused slot must bump generation to reject stale ids");
        assert_eq!(get_twin(id1), None, "stale id1 must stay invalid after slot reuse");
        assert_eq!(
            get_twin(id2),
            Some(TwinData { res_raw: raw_b, first: 24 + 4 * k, n: 64, rem: 8, uav: true })
        );
        drop(res_a);
    }

    /// Reachable twins referenced by an ordinary descriptor heap's `FlatRecord` are never evicted
    /// even across many GC cycles; once the handle overwrites its `twin_id`, two GC cycles reclaim
    /// the entry even while the underlying buffer stays alive (`com_refs >= 2`).
    #[test]
    fn twin_gc_preserves_reachable_handles_and_reclaims_unreferenced_long_lived_buffers() {
        let dev = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(|| crate::make_device().unwrap())
            .unwrap()
            .join()
            .unwrap();
        let res = crate::passes::tests::uav_buffer(&dev, 512);
        let base = 0x7ff5_0000_0000usize;
        crate::test_register_heap(base, 8, super::super::RECORD);
        let rec = crate::heap_flat_record(base + super::super::RECORD).unwrap();

        let id = intern_twin(TwinSrc { res: res.clone(), first: 40, n: 16, rem: 0, uav: false });
        rec.write_twin_id(id);

        let t0 = super::super::presents_now() + 100;
        for step in 0..5u64 {
            sweep_twins_for_test(t0 + step * 64, true);
        }
        assert!(get_twin(id).is_some(), "reachable handle must survive repeated GC passes");

        // Overwrite handle with 0 (no twin): two consecutive scans must reclaim `id` even though
        // `res` is still owned by this test (`com_refs >= 2`).
        rec.write_twin_id(0);
        let t1 = super::super::presents_now() + 500;
        sweep_twins_for_test(t1, true);
        sweep_twins_for_test(t1 + 32, true);
        assert_eq!(get_twin(id), None, "unreferenced twin on long-lived buffer must be reclaimed");
        sweep_twins_for_test(t1 + 37, false);
        drop(res);
    }

    #[test]
    fn flat_record_compact_stride_and_cached_twin_hs() {
        let rec = FlatRecord::new();
        let stride = crate::engine::encode_stride_parts(16, 42);
        let prev = rec.write_copy_with_host_compact(4, stride, 0x1000_2000, 0x1234, 77, 0);
        assert_eq!(prev, 0);
        assert_eq!(rec.read_alias_compact(), (77, 0, 0x1000_2000, 0x1234, 0, stride, false));
        // Mismatched twin_id must NOT cache a stale twin_hs.
        rec.try_cache_twin_hs(0x9999, 555);
        assert_eq!(rec.read_alias_compact().1, 0);
        // Matching twin_id caches `th + 1`.
        rec.try_cache_twin_hs(0x1234, 555);
        assert_eq!(rec.read_alias_compact(), (77, 556, 0x1000_2000, 0x1234, 0, stride, false));
        // O3_TRACKED bit survives compact writes and surfaces in read_alias_compact.
        rec.set_o3_tracked(true);
        assert!(rec.o3_tracked());
        assert!(rec.read_alias_compact().6);
        // Overwriting with a new twin_id clears twin_hs while preserving O3_TRACKED.
        let prev2 = rec.write_copy_with_host_compact(0, 0, 0x2000_0000, 0x5678, 88, 0);
        assert_eq!(prev2, 77);
        assert_eq!(rec.read_alias_compact(), (88, 0, 0x2000_0000, 0x5678, 0, 0, true));
        rec.set_o3_tracked(false);
        assert!(!rec.o3_tracked());
    }
}
