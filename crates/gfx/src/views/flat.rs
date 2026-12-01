//! I1 (`VICTORY_DESC_FLAT=shadow|1|0`, default `0`): flat per-handle descriptor metadata and
//! interned raw-twin source table.
//!
//! Replaces the 256-shard `SIDE` and `TWIN_SRC` hash maps (plus per-copy COM AddRef/Release on
//! `TwinSrc` and `pending` bucket scans on non-pending handles) with:
//! - One cache-line-aligned 64-byte seqlock `FlatRecord` per slot of every ordinary CPU-only heap
//!   (`rem`, `facts`, `va`, `meta`);
//! - One `AtomicU32` `meta` word per view-table slot (beside the existing remainder, facts, and
//!   address arrays);
//! - One chunked, lock-free-read intern table (`TWIN_INTERN`) mapping `(res, first, n, rem, uav)`
//!   to a 30-bit generation-tagged `twin_id` (`0` = none), owning the COM `ID3D12Resource` ref so
//!   descriptor copies carry only a `u32` with zero locks and zero AddRef/Release.

use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{TwinSrc, FACT_WORDS};

/// Switch mode for `VICTORY_DESC_FLAT=shadow|1|0` (default `0`).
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
        Some("1") | Some("on") | Some("true") => FlatMode::On,
        Some("shadow") => FlatMode::Shadow,
        _ => FlatMode::Off,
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
    pub(crate) pending: bool,
}

/// One 64-byte cache-line-aligned seqlock record per handle in an ordinary CPU-only heap.
///
/// Every payload field is stored as an atomic so concurrent optimistic readers and writers have
/// zero Rust/C++20 data-race UB while compiling to plain loads/stores on x86-64. Writers serialize
/// on `ver`'s low bit (odd = write in progress; even = consistent). `pending` lives in its own
/// word, managed exclusively under `(OVER, KEPT)` locks in `pending.rs`, so `copy_descriptor` and
/// `set_twin` never contend or CAS with pending transitions.
#[repr(C, align(64))]
pub(crate) struct FlatRecord {
    ver: AtomicU32,
    rem: AtomicU32,
    twin_id: AtomicU32,
    pending: AtomicU32,
    va: AtomicU64,
    facts: [AtomicU32; FACT_WORDS],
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
            let twin_id = self.twin_id.load(Relaxed);
            let va = self.va.load(Relaxed);
            let facts = std::array::from_fn(|i| self.facts[i].load(Relaxed));
            std::sync::atomic::fence(Acquire);
            if self.ver.load(Relaxed) == v0 {
                let pending = self.pending.load(Acquire) != 0;
                return FlatSnapshot { rem, facts, va, twin_id, pending };
            }
            std::hint::spin_loop();
        }
    }

    /// Single-word atomic read of `twin_id`.
    #[inline]
    pub(crate) fn read_twin_id(&self) -> u32 {
        self.twin_id.load(Acquire)
    }

    /// Single-word atomic read of `pending` (independent of seqlock).
    #[inline]
    pub(crate) fn read_pending(&self) -> bool {
        self.pending.load(Acquire) != 0
    }

    /// Write side metadata + `twin_id` coherently under seqlock without touching `pending`.
    #[inline]
    pub(crate) fn write_copy(&self, rem: u32, facts: [u32; FACT_WORDS], va: u64, twin_id: u32) {
        let v = self.lock_write();
        self.rem.store(rem, Relaxed);
        self.twin_id.store(twin_id & TWIN_ID_MASK, Relaxed);
        self.va.store(va, Relaxed);
        for i in 0..FACT_WORDS {
            self.facts[i].store(facts[i], Relaxed);
        }
        self.unlock_write(v);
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
    pub(crate) fn write_va(&self, va: u64) {
        let v = self.lock_write();
        self.va.store(va, Relaxed);
        self.unlock_write(v);
    }

    /// Replace `twin_id` coherently under seqlock without touching `pending`.
    #[inline]
    pub(crate) fn write_twin_id(&self, twin_id: u32) {
        let v = self.lock_write();
        self.twin_id.store(twin_id & TWIN_ID_MASK, Relaxed);
        self.unlock_write(v);
    }

    /// Set or clear `pending` directly (plain Release store; managed under `(OVER, KEPT)` locks).
    #[inline]
    pub(crate) fn set_pending(&self, on: bool) {
        self.pending.store(on as u32, Release);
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

#[repr(C, align(64))]
struct TwinSlot {
    ver: AtomicU32,
    gen: AtomicU32,
    n: AtomicU32,
    rem: AtomicU32,
    uav: AtomicU32,
    _pad: u32,
    res_raw: AtomicUsize,
    first: AtomicU64,
    used: AtomicU64,
}

impl TwinSlot {
    const fn new() -> Self {
        Self {
            ver: AtomicU32::new(0),
            gen: AtomicU32::new(0),
            n: AtomicU32::new(0),
            rem: AtomicU32::new(0),
            uav: AtomicU32::new(0),
            _pad: 0,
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
        self.used.store(now, Relaxed);
        self.ver.store(v.wrapping_add(2), Release);
    }

    /// Invalidate slot (called under `TWIN_OWNER` lock when retiring an entry).
    fn clear(&self) {
        let v = self.ver.load(Relaxed);
        self.ver.store(v.wrapping_add(1), Release);
        std::sync::atomic::fence(Release);
        self.gen.store(0, Relaxed);
        self.res_raw.store(0, Relaxed);
        self.ver.store(v.wrapping_add(2), Release);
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
struct TwinOwner {
    dedup: HashMap<TwinKey, u32>,
    owned: Vec<Option<(u32, TwinKey, ID3D12Resource)>>,
    free: Vec<(u32, u32)>,
    deferred_drop: Vec<(u64, u32, u32, ID3D12Resource)>,
    live: usize,
}

static TWIN_OWNER: Mutex<Option<TwinOwner>> = Mutex::new(None);
static TWIN_INTERN_LIVE: AtomicUsize = AtomicUsize::new(0);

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

#[inline]
fn com_refs(r: &ID3D12Resource) -> u32 {
    unsafe {
        let v = Interface::vtable(r);
        (v.base__.base__.base__.base__.AddRef)(r.as_raw());
        (v.base__.base__.base__.base__.Release)(r.as_raw())
    }
}

/// Intern `t` into the twin table, returning its generation-tagged `twin_id` (non-zero).
/// Called only at view creation (`set_twin`), never on descriptor copies.
pub(crate) fn intern_twin(t: TwinSrc) -> u32 {
    let res_raw = Interface::as_raw(&t.res) as usize;
    let key: TwinKey = (res_raw, t.first, t.n, t.rem, t.uav);
    let now = super::presents_now();
    let mut g = TWIN_OWNER.lock().unwrap_or_else(|e| e.into_inner());
    let o = g.get_or_insert_with(TwinOwner::default);
    if let Some(&id) = o.dedup.get(&key) {
        if let Some((idx, _)) = unpack_twin_id(id) {
            if let Some(slot) = twin_slot(idx) {
                if slot.used.load(Relaxed) != now {
                    slot.used.store(now, Relaxed);
                }
            }
        }
        return id;
    }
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
            (idx, 1u32)
        }
    };
    let Some(slot) = ensure_twin_slot(idx as usize) else {
        return 0;
    };
    let id = pack_twin_id(idx, gen);
    slot.write(gen, TwinData { res_raw, first: t.first, n: t.n, rem: t.rem, uav: t.uav }, now);
    o.owned[idx as usize] = Some((gen, key, t.res));
    o.dedup.insert(key, id);
    o.live += 1;
    TWIN_INTERN_LIVE.store(o.live, Relaxed);
    id
}

/// Lock-free lookup of an interned `TwinSrc` by its 30-bit `twin_id`.
#[inline]
pub(crate) fn get_twin(twin_id: u32) -> Option<TwinData> {
    let (idx, gen) = unpack_twin_id(twin_id)?;
    let slot = twin_slot(idx)?;
    slot.read(gen, super::presents_now())
}

/// Number of currently live entries in the interned twin table (for gauges and tests).
pub(crate) fn intern_live() -> usize {
    TWIN_INTERN_LIVE.load(Relaxed)
}

/// Reclaim one slice (`slice` of `slices`) of interned twin entries whose `ID3D12Resource` has no
/// other owner (`refs == 1`) and has not been used for >64 presents. Freed resources past the
/// 4-present grace window are handed to `viewcache`'s async reaper thread so `Present` never
/// stalls on `D3DKMTDestroyAllocation`, and their slot index is recycled with `gen + 1`.
pub(crate) fn sweep_twins_slice(now: u64, slice: usize, slices: usize) {
    if mode() == FlatMode::Off || slices == 0 {
        return;
    }
    let mut to_drop: Vec<ID3D12Resource> = Vec::new();
    {
        let mut g = TWIN_OWNER.lock().unwrap_or_else(|e| e.into_inner());
        let Some(o) = g.as_mut() else { return };
        // Stage 1: release deferred resources past the 4-present grace window and recycle their IDs.
        let mut i = 0;
        while i < o.deferred_drop.len() {
            if now >= o.deferred_drop[i].0.saturating_add(4) {
                let (_, idx, next_gen, res) = o.deferred_drop.swap_remove(i);
                o.free.push((idx, next_gen));
                to_drop.push(res);
            } else {
                i += 1;
            }
        }
        // Stage 2: retire live entries in this slice with sole-owner COM ref and age > 64 presents.
        let mut idx = slice % slices;
        while idx < o.owned.len() {
            let retire = match o.owned[idx].as_ref() {
                Some((_, _, res)) => {
                    let used = twin_slot(idx).map_or(0, |s| s.used.load(Relaxed));
                    now.saturating_sub(used) > 64 && com_refs(res) == 1
                }
                None => false,
            };
            if retire {
                if let Some((gen, key, res)) = o.owned[idx].take() {
                    o.dedup.remove(&key);
                    if let Some(slot) = twin_slot(idx) {
                        slot.clear();
                    }
                    let next_gen = if gen >= TWIN_GEN_MAX { 1 } else { gen + 1 };
                    o.deferred_drop.push((now, idx as u32, next_gen, res));
                    o.live = o.live.saturating_sub(1);
                }
            }
            idx += slices;
        }
        TWIN_INTERN_LIVE.store(o.live, Relaxed);
    }
    crate::viewcache::drop_evicted_resources(to_drop);
}

#[cfg(test)]
pub(crate) fn sweep_twins(now: u64) {
    let prev = test_set_mode(FlatMode::On);
    sweep_twins_slice(now, 0, 1);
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
    /// invalidates the stale ID (ABA-safe via generation bump), and a subsequent insert reuses the
    /// freed slot index with `gen + 1`.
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

        let id1 = intern_twin(TwinSrc { res: res_a.clone(), first: 12, n: 32, rem: 4, uav: false });
        let id1_dup = intern_twin(TwinSrc { res: res_a.clone(), first: 12, n: 32, rem: 4, uav: false });
        assert_ne!(id1, 0);
        assert_eq!(id1, id1_dup, "identical TwinSrc must deduplicate to the same id");
        assert_eq!(
            get_twin(id1),
            Some(TwinData { res_raw: raw_a, first: 12, n: 32, rem: 4, uav: false })
        );

        let (idx1, gen1) = unpack_twin_id(id1).unwrap();
        // Drop external reference to `res_a`: intern table is now the sole COM owner (`refs == 1`).
        drop(res_a);

        // Advance past the 64-present age threshold: first sweep retires `id1` into deferred drop.
        let now = super::super::presents_now() + 70;
        sweep_twins(now);
        assert_eq!(get_twin(id1), None, "retired twin id must no longer resolve");

        // Advance past the 4-present deferred-drop grace period: second sweep recycles `(idx1, gen1+1)`.
        sweep_twins(now + 5);

        // Interning a fresh TwinSrc must reuse the freed slot index with an incremented generation.
        let id2 = intern_twin(TwinSrc { res: res_b.clone(), first: 24, n: 64, rem: 8, uav: true });
        let (idx2, gen2) = unpack_twin_id(id2).unwrap();
        assert_eq!(idx2, idx1, "intern table must reuse released slot index");
        assert_eq!(gen2, gen1 + 1, "reused slot must bump generation to reject stale ids");
        assert_eq!(get_twin(id1), None, "stale id1 must stay invalid after slot reuse");
        assert_eq!(
            get_twin(id2),
            Some(TwinData { res_raw: raw_b, first: 24, n: 64, rem: 8, uav: true })
        );
    }

    /// Incremental 64-slice sweep only retires entries matching `idx % slices == slice`, keeping
    /// per-present work bounded without stalling a single frame.
    #[test]
    fn sweep_twins_slice_reclaims_only_its_slice() {
        let dev = std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(|| crate::make_device().unwrap())
            .unwrap()
            .join()
            .unwrap();
        let res = crate::passes::tests::uav_buffer(&dev, 512);
        let id = intern_twin(TwinSrc { res, first: 40, n: 16, rem: 0, uav: false });
        let (idx, _) = unpack_twin_id(id).unwrap();
        let slice = idx % 64;
        let other_slice = (slice + 1) % 64;
        let now = super::super::presents_now() + 70;
        let prev = test_set_mode(FlatMode::On);
        sweep_twins_slice(now, other_slice, 64);
        assert!(get_twin(id).is_some(), "sweeping a different slice must not retire idx={idx}");
        sweep_twins_slice(now, slice, 64);
        assert_eq!(get_twin(id), None, "sweeping idx's own slice must retire it");
        sweep_twins_slice(now + 5, other_slice, 64);
        test_set_mode(prev);
    }
}
