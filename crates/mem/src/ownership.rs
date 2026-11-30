//! Unified per-range memory ownership record (O1 / O2 / O4 / O5).
//!
//! Keeps one authoritative table in `mem` for every card-visible title memory range:
//! - region class, byte length, range kind, and current backing location (`PcMemory`, `PcOpened`,
//!   `GpuUpload`, `CardHeap`);
//! - GPU writes (`host::GPU_WRITE_HOOK`, count and kind bitmask);
//! - CPU reads and writes observed by `bufguard`, split by caller group (`game`, `ours`, `other`)
//!   for both lifetime (`ever`) and steady-state world (`world`), plus guard coverage status and
//!   periodic re-arm count;
//! - working-set touches observed by `bufdetect` (total 4 KiB pages vs. pages strictly inside the
//!   guard's exclusive interior `[guard_lo, guard_hi)` so boundary-page sharing is separated from
//!   true disagreements);
//! - slow-form PC-memory bind counts (`homes.rs::slow_bind`) broken down by derived owner class
//!   (O4, lock-free on the hot bind path).
//!
//! Enabled by `VICTORY_OWNERSHIP=1`, or automatically whenever `VICTORY_BUF_READ_DETECT=1` or
//! `VICTORY_BUF_GUARD` is enabled. When all three are off, every hook short-circuits on one
//! relaxed atomic load (zero overhead, zero behavior change).
//!
//! **Lock order:** `OWNERSHIP` and `SLOW_INDEX` are strict leaf locks. Nothing inside this module
//! calls `mem::STATE`, `homes`, `bufdetect`, `bufguard`, `gfx`, or `stream` while holding either
//! lock. `write_report()` flushes `bufguard` and `bufdetect` *before* taking `OWNERSHIP`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Once, RwLock};

use crate::homes::Access;
use crate::resources::ResourceHome;
use crate::Kind;

const SMALL_BYTES: usize = 64 << 10;
const ONE_MIB: usize = 1 << 20;

/// Where a range's bytes currently live on this PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    PcMemory,
    PcOpened,
    GpuUpload,
    CardHeap,
}

impl Location {
    pub fn as_str(self) -> &'static str {
        match self {
            Location::PcMemory => "pc-memory",
            Location::PcOpened => "pc-opened",
            Location::GpuUpload => "gpu-upload",
            Location::CardHeap => "card-heap",
        }
    }
}

/// What kind of memory range a record represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    Buffer,
    CardResultsRegion,
    WriteCombinedPiece,
    RingBlock,
    StreamingWindow,
}

impl RangeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RangeKind::Buffer => "buffer",
            RangeKind::CardResultsRegion => "card-results-region",
            RangeKind::WriteCombinedPiece => "wc-piece",
            RangeKind::RingBlock => "ring-block",
            RangeKind::StreamingWindow => "streaming-window",
        }
    }
}

/// Derived ownership classification for a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum OwnerClass {
    GpuOnly = 0,
    CpuWriteOnly = 1,
    CpuReadback = 2,
    CpuReadWrite = 3,
    CpuTouched = 4,
    Unknown = 5,
}

impl OwnerClass {
    pub const COUNT: usize = 6;
    pub const ALL: [OwnerClass; Self::COUNT] = [
        OwnerClass::GpuOnly,
        OwnerClass::CpuWriteOnly,
        OwnerClass::CpuReadback,
        OwnerClass::CpuReadWrite,
        OwnerClass::CpuTouched,
        OwnerClass::Unknown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            OwnerClass::GpuOnly => "gpu-only",
            OwnerClass::CpuWriteOnly => "cpu-write-only",
            OwnerClass::CpuReadback => "cpu-readback",
            OwnerClass::CpuReadWrite => "cpu-read-write",
            OwnerClass::CpuTouched => "cpu-touched",
            OwnerClass::Unknown => "unknown",
        }
    }
}

/// Why `bufguard` is or is not watching a buffer (for O2 reconciliation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardStatus {
    NotEnabled,
    Pending,
    Guarded,
    SkippedSmall,
    SkippedFiltered,
    SkippedNotOpened,
    SkippedNestedArena,
    SkippedNoInterior,
    SkippedNotGpuWritten,
    ProtectFailed,
}

impl GuardStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            GuardStatus::NotEnabled => "off",
            GuardStatus::Pending => "pending",
            GuardStatus::Guarded => "guarded",
            GuardStatus::SkippedSmall => "skip-small",
            GuardStatus::SkippedFiltered => "skip-filtered",
            GuardStatus::SkippedNotOpened => "skip-not-opened",
            GuardStatus::SkippedNestedArena => "skip-nested-arena",
            GuardStatus::SkippedNoInterior => "skip-no-interior",
            GuardStatus::SkippedNotGpuWritten => "skip-not-gpu-written",
            GuardStatus::ProtectFailed => "protect-failed",
        }
    }
}

/// Buffer-by-buffer reconciliation verdict between `bufdetect` and `bufguard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconcile {
    SingleInstrument,
    AgreeUntouched,
    AgreeTouched,
    DetectorOnlyBoundary,
    GuardSkipped(GuardStatus),
    DetectorNotWatched,
    DisagreeGuardMissed,
    DisagreeDetectorMissed,
}

impl Reconcile {
    pub fn as_str(self) -> &'static str {
        match self {
            Reconcile::SingleInstrument => "single-instrument",
            Reconcile::AgreeUntouched => "agree-untouched",
            Reconcile::AgreeTouched => "agree-touched",
            Reconcile::DetectorOnlyBoundary => "detector-boundary-only",
            Reconcile::GuardSkipped(GuardStatus::SkippedSmall) => "guard-skip-small",
            Reconcile::GuardSkipped(GuardStatus::SkippedFiltered) => "guard-skip-filtered",
            Reconcile::GuardSkipped(GuardStatus::SkippedNotOpened) => "guard-skip-not-opened",
            Reconcile::GuardSkipped(GuardStatus::SkippedNestedArena) => "guard-skip-nested-arena",
            Reconcile::GuardSkipped(GuardStatus::SkippedNoInterior) => "guard-skip-no-interior",
            Reconcile::GuardSkipped(GuardStatus::SkippedNotGpuWritten) => "guard-skip-not-gpu-written",
            Reconcile::GuardSkipped(GuardStatus::ProtectFailed) => "guard-protect-failed",
            Reconcile::GuardSkipped(_) => "guard-pending",
            Reconcile::DetectorNotWatched => "detector-not-watched",
            Reconcile::DisagreeGuardMissed => "DISAGREE-guard-missed",
            Reconcile::DisagreeDetectorMissed => "DISAGREE-detector-missed",
        }
    }
}

/// Guard observation snapshot pushed out-of-lock from `bufguard::tick` / `flush_to_ownership`.
#[derive(Clone, Debug)]
pub(crate) struct GuardSync {
    pub va: usize,
    pub len: usize,
    pub what: &'static str,
    pub uav_flag: bool,
    pub gpu_write_mask: u8,
    pub live: bool,
    pub status: GuardStatus,
    pub guard_lo: usize,
    pub guard_hi: usize,
    pub rearm_count: u32,
    pub armed_world: bool,
    pub ever_reads: [u64; 3],
    pub ever_writes: [u64; 3],
    pub world_reads: [u64; 3],
    pub world_writes: [u64; 3],
    pub last_touch_secs: f64,
}

/// Detector observation snapshot pushed out-of-lock from `bufdetect::tick` / `flush_to_ownership`.
#[derive(Clone, Debug)]
pub(crate) struct DetectSync {
    pub va: usize,
    pub len: usize,
    pub what: &'static str,
    pub uav_flag: bool,
    pub gpu_write_mask: u8,
    pub live: bool,
    pub dropped_initial: bool,
    pub dropped_world: bool,
    pub pinned: bool,
    pub total_pages: u32,
    pub ever_touched_pages: u32,
    pub world_touched_pages: u32,
    /// 4 KiB page addresses that returned to the working set in world (empty when 0 touched).
    pub world_touched_addrs: Vec<usize>,
    pub last_touch_secs: f64,
}

/// Card-results 64 KiB page summary pushed out-of-lock from `bufdetect::tick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardResultsDetectSync {
    pub untouched_bytes: u64,
    pub touched_bytes: u64,
    pub pinned_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct RangeRecord {
    pub va: usize,
    pub len: usize,
    pub kind: RangeKind,
    pub class: &'static str,
    pub location: Location,
    pub live: bool,
    pub uav_flag: bool,
    pub gpu_writes: u64,
    pub gpu_write_kinds: u8,
    pub guard_status: GuardStatus,
    pub guard_lo: usize,
    pub guard_hi: usize,
    pub guard_rearms: u32,
    pub guard_armed_world: bool,
    pub cpu_reads_ever: [u64; 3],
    pub cpu_writes_ever: [u64; 3],
    pub cpu_reads_world: [u64; 3],
    pub cpu_writes_world: [u64; 3],
    pub detect_watched: bool,
    pub detect_world_dropped: bool,
    pub detect_pinned: bool,
    pub detect_pages: u32,
    pub detect_ever_pages: u32,
    pub detect_world_pages: u32,
    pub detect_interior_world_pages: u32,
    pub last_touch_secs: f64,
    /// Per-range slow-form bind counters (`[Read, Write, Unknown]`), shared with `SLOW_INDEX`.
    slow_binds: Arc<[AtomicU64; 3]>,
}

impl RangeRecord {
    fn new(va: usize, len: usize, kind: RangeKind, class: &'static str, location: Location, uav_flag: bool) -> Self {
        Self {
            va,
            len,
            kind,
            class,
            location,
            live: true,
            uav_flag,
            gpu_writes: 0,
            gpu_write_kinds: 0,
            guard_status: GuardStatus::NotEnabled,
            guard_lo: 0,
            guard_hi: 0,
            guard_rearms: 0,
            guard_armed_world: false,
            cpu_reads_ever: [0; 3],
            cpu_writes_ever: [0; 3],
            cpu_reads_world: [0; 3],
            cpu_writes_world: [0; 3],
            detect_watched: false,
            detect_world_dropped: false,
            detect_pinned: false,
            detect_pages: 0,
            detect_ever_pages: 0,
            detect_world_pages: 0,
            detect_interior_world_pages: 0,
            last_touch_secs: 0.0,
            slow_binds: Arc::new([const { AtomicU64::new(0) }; 3]),
        }
    }

    pub fn is_gpu_written(&self) -> bool {
        self.uav_flag || self.gpu_write_kinds != 0 || self.gpu_writes > 0
    }

    pub fn guard_world_reads(&self) -> u64 {
        self.cpu_reads_world.iter().sum()
    }

    pub fn guard_world_writes(&self) -> u64 {
        self.cpu_writes_world.iter().sum()
    }

    pub fn guard_ever_reads(&self) -> u64 {
        self.cpu_reads_ever.iter().sum()
    }

    pub fn guard_ever_writes(&self) -> u64 {
        self.cpu_writes_ever.iter().sum()
    }

    /// Derive the owner class from whichever instruments have observed this range.
    pub fn owner_class(&self, in_world: bool) -> OwnerClass {
        if self.kind == RangeKind::WriteCombinedPiece || self.kind == RangeKind::RingBlock {
            return if self.location == Location::GpuUpload {
                OwnerClass::CpuWriteOnly
            } else {
                OwnerClass::Unknown
            };
        }
        if self.location == Location::CardHeap {
            return OwnerClass::GpuOnly;
        }
        if self.guard_status == GuardStatus::Guarded {
            let (r, w) = if in_world && self.guard_armed_world {
                (self.guard_world_reads(), self.guard_world_writes())
            } else {
                (self.guard_ever_reads(), self.guard_ever_writes())
            };
            return match (r > 0, w > 0) {
                (false, false) => OwnerClass::GpuOnly,
                (false, true) => OwnerClass::CpuWriteOnly,
                (true, false) => OwnerClass::CpuReadback,
                (true, true) => OwnerClass::CpuReadWrite,
            };
        }
        if self.detect_watched && !self.detect_pinned {
            let touched = if in_world && self.detect_world_dropped {
                self.detect_world_pages > 0
            } else {
                self.detect_ever_pages > 0
            };
            return if touched { OwnerClass::CpuTouched } else { OwnerClass::GpuOnly };
        }
        if self.location == Location::GpuUpload {
            return OwnerClass::CpuWriteOnly;
        }
        OwnerClass::Unknown
    }

    /// Reconcile `bufdetect` and `bufguard` for this buffer when both instruments are enabled.
    pub fn reconcile(&self, in_world: bool, detect_on: bool, guard_on: bool) -> Reconcile {
        if !detect_on || !guard_on || self.kind != RangeKind::Buffer || !self.is_gpu_written() {
            return Reconcile::SingleInstrument;
        }
        if self.guard_status != GuardStatus::Guarded {
            return Reconcile::GuardSkipped(self.guard_status);
        }
        if !self.detect_watched || self.detect_pinned {
            return Reconcile::DetectorNotWatched;
        }
        let g_touched = if in_world && self.guard_armed_world {
            self.guard_world_reads() + self.guard_world_writes() > 0
        } else {
            self.guard_ever_reads() + self.guard_ever_writes() > 0
        };
        let d_touched = if in_world && self.detect_world_dropped {
            self.detect_world_pages > 0
        } else {
            self.detect_ever_pages > 0
        };
        match (d_touched, g_touched) {
            (false, false) => Reconcile::AgreeUntouched,
            (true, true) => Reconcile::AgreeTouched,
            (true, false) => {
                // If we know the guard's exclusive interior `[guard_lo, guard_hi)` and every page
                // `bufdetect` saw return fell strictly outside it, the disagreement is explained
                // by 4 KiB boundary-page / neighbor sharing.
                if in_world && self.detect_world_dropped && self.guard_hi > self.guard_lo && self.detect_interior_world_pages == 0 {
                    Reconcile::DetectorOnlyBoundary
                } else {
                    Reconcile::DisagreeGuardMissed
                }
            }
            (false, true) => Reconcile::DisagreeDetectorMissed,
        }
    }

    fn slow_bind_counts(&self) -> [u64; 3] {
        [
            self.slow_binds[0].load(Ordering::Relaxed),
            self.slow_binds[1].load(Ordering::Relaxed),
            self.slow_binds[2].load(Ordering::Relaxed),
        ]
    }
}

/// Hot-path read-mostly lookup entry for O4 slow-bind classification.
#[derive(Clone)]
struct SlowEntry {
    end: usize,
    owner: u8,
    binds: Arc<[AtomicU64; 3]>,
}

/// Snapshot summary of the ownership table.
#[derive(Clone, Debug, Default)]
pub struct OwnershipSummary {
    pub live_ranges: usize,
    pub bytes_by_owner: [u64; OwnerClass::COUNT],
    pub count_by_owner: [usize; OwnerClass::COUNT],
    pub small_count: usize,
    pub small_bytes: u64,
    pub small_by_owner: [(usize, u64); OwnerClass::COUNT],
    pub large_unknown_count: usize,
    pub large_unknown_bytes: u64,
    pub caller_world_reads: [u64; 3],
    pub caller_world_writes: [u64; 3],
    pub caller_ever_reads: [u64; 3],
    pub caller_ever_writes: [u64; 3],
    pub card_results_sync: CardResultsDetectSync,
    pub reconcile_counts: [usize; 12],
    pub reconcile_bytes: [u64; 12],
    pub demotions: u64,
}

// Reconcile bucket indices for `OwnershipSummary`.
pub(crate) const REC_AGREE_UNTOUCHED: usize = 0;
pub(crate) const REC_AGREE_TOUCHED: usize = 1;
pub(crate) const REC_BOUNDARY_ONLY: usize = 2;
pub(crate) const REC_SKIP_SMALL: usize = 3;
pub(crate) const REC_SKIP_FILTERED: usize = 4;
pub(crate) const REC_SKIP_NOT_OPENED: usize = 5;
pub(crate) const REC_SKIP_NESTED: usize = 6;
pub(crate) const REC_SKIP_NO_INTERIOR: usize = 7;
pub(crate) const REC_SKIP_OTHER: usize = 8;
pub(crate) const REC_DETECTOR_NOT_WATCHED: usize = 9;
pub(crate) const REC_DISAGREE_GUARD_MISSED: usize = 10;
pub(crate) const REC_DISAGREE_DETECT_MISSED: usize = 11;

fn rec_bucket(r: Reconcile) -> Option<usize> {
    Some(match r {
        Reconcile::SingleInstrument => return None,
        Reconcile::AgreeUntouched => REC_AGREE_UNTOUCHED,
        Reconcile::AgreeTouched => REC_AGREE_TOUCHED,
        Reconcile::DetectorOnlyBoundary => REC_BOUNDARY_ONLY,
        Reconcile::GuardSkipped(GuardStatus::SkippedSmall) => REC_SKIP_SMALL,
        Reconcile::GuardSkipped(GuardStatus::SkippedFiltered) => REC_SKIP_FILTERED,
        Reconcile::GuardSkipped(GuardStatus::SkippedNotOpened) => REC_SKIP_NOT_OPENED,
        Reconcile::GuardSkipped(GuardStatus::SkippedNestedArena) => REC_SKIP_NESTED,
        Reconcile::GuardSkipped(GuardStatus::SkippedNoInterior) => REC_SKIP_NO_INTERIOR,
        Reconcile::GuardSkipped(_) => REC_SKIP_OTHER,
        Reconcile::DetectorNotWatched => REC_DETECTOR_NOT_WATCHED,
        Reconcile::DisagreeGuardMissed => REC_DISAGREE_GUARD_MISSED,
        Reconcile::DisagreeDetectorMissed => REC_DISAGREE_DETECT_MISSED,
    })
}

#[derive(Default)]
struct OwnershipTable {
    records: Vec<RangeRecord>,
    /// Live buffer records keyed by base `va` -> index in `records`.
    live_buffers: BTreeMap<usize, usize>,
    /// Live non-buffer ranges (card-results regions, WC pieces, ring blocks, streaming window)
    /// keyed by `(va, kind as u8)` -> index in `records`.
    live_regions: BTreeMap<(usize, u8), usize>,
    max_buf_len: usize,
    opened_regions: Vec<(usize, usize)>,
    wc_ranges: Vec<(usize, usize)>,
    card_results_detect: CardResultsDetectSync,
}

impl OwnershipTable {
    fn is_wc(&self, va: usize, len: usize) -> bool {
        self.wc_ranges.iter().any(|&(b, s)| va >= b && va.saturating_add(len) <= b.saturating_add(s))
    }

    fn is_opened(&self, va: usize, len: usize) -> bool {
        self.opened_regions.iter().any(|&(b, s)| va >= b && va.saturating_add(len) <= b.saturating_add(s))
    }

    fn upsert_buffer(&mut self, va: usize, len: usize, uav_flag: bool, what: &'static str, initial_loc: Location) -> usize {
        self.max_buf_len = self.max_buf_len.max(len);
        if let Some(&old) = self.live_buffers.get(&va) {
            if self.records[old].len == len && self.records[old].class == what {
                let r = &mut self.records[old];
                r.uav_flag |= uav_flag;
                if initial_loc != Location::PcMemory {
                    r.location = initial_loc;
                }
                return old;
            }
            self.records[old].live = false;
        }
        let loc = if initial_loc != Location::PcMemory {
            initial_loc
        } else if self.is_wc(va, len) {
            Location::GpuUpload
        } else if self.is_opened(va, len) {
            Location::PcOpened
        } else {
            Location::PcMemory
        };
        let idx = self.records.len();
        self.records.push(RangeRecord::new(va, len, RangeKind::Buffer, what, loc, uav_flag));
        self.live_buffers.insert(va, idx);
        idx
    }

    fn upsert_region(&mut self, va: usize, len: usize, kind: RangeKind, class: &'static str, loc: Location) -> usize {
        let key = (va, kind as u8);
        if let Some(&idx) = self.live_regions.get(&key) {
            let r = &mut self.records[idx];
            r.len = r.len.max(len);
            r.location = loc;
            r.live = true;
            return idx;
        }
        let idx = self.records.len();
        self.records.push(RangeRecord::new(va, len, kind, class, loc, false));
        self.live_regions.insert(key, idx);
        idx
    }
}

static ENABLED: AtomicU8 = AtomicU8::new(0);
static OWNERSHIP: RwLock<Option<OwnershipTable>> = RwLock::new(None);
/// Read-mostly lookup map `va -> SlowEntry` for O4 hot-path slow-bind classification.
static SLOW_INDEX: RwLock<BTreeMap<usize, SlowEntry>> = RwLock::new(BTreeMap::new());
/// Slow-form binds by `(OwnerClass + 1 for region-only/untracked, Access)`:
/// buckets `0..6` = `OwnerClass`, bucket `6` = untracked/outside live buffers.
const SLOW_BUCKET_UNTRACKED: usize = OwnerClass::COUNT;
static SLOW_BY_OWNER: [[AtomicU64; 3]; OwnerClass::COUNT + 1] =
    [const { [const { AtomicU64::new(0) }; 3] }; OwnerClass::COUNT + 1];
/// Total demotions triggered by O3 fault-driven fallbacks (standing metric O5; 0 in O1/O2).
static DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static REGISTER_EXIT: Once = Once::new();

#[inline]
pub fn on() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_OWNERSHIP").as_deref() == Ok("1")
                || crate::bufdetect::on()
                || crate::bufguard::on();
            ENABLED.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            v
        }
    }
}

/// Register the exit writer and GPU write hook when ownership tracking is enabled.
pub(crate) fn start() {
    if !on() {
        return;
    }
    let _ = host::GPU_WRITE_HOOK.set(crate::note_gpu_write);
    REGISTER_EXIT.call_once(|| host::on_write(write_report));
    host::log!(
        "mem: unified ownership record active (detect={}, guard={}; report -> logs\\<run>.ownership.tsv)",
        crate::bufdetect::on(),
        crate::bufguard::on()
    );
}

/// Record an O3 fault-driven demotion (standing metric O5).
pub fn note_demotion() {
    DEMOTIONS.fetch_add(1, Ordering::Relaxed);
    host::meter::gauge("mem: ownership demotions", DEMOTIONS.load(Ordering::Relaxed) as f64);
}

/// Update a demoted O3 buffer's location back to `PcOpened` in the ownership table (if active).
pub(crate) fn note_demoted_location(va: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_mut() else { return };
    if let Some(&idx) = t.live_buffers.get(&va) {
        t.records[idx].location = Location::PcOpened;
    }
    let end = va.saturating_add(len);
    t.wc_ranges.retain(|&(b, s)| !(b == va && b.saturating_add(s) == end));
}

pub fn demotions() -> u64 {
    DEMOTIONS.load(Ordering::Relaxed)
}

fn rebuild_slow_index_from(t: &OwnershipTable, in_world: bool) {
    let mut map = BTreeMap::new();
    for (&va, &idx) in &t.live_buffers {
        let r = &t.records[idx];
        if r.live && r.len != 0 {
            map.insert(
                va,
                SlowEntry {
                    end: va.saturating_add(r.len),
                    owner: r.owner_class(in_world) as u8,
                    binds: r.slow_binds.clone(),
                },
            );
        }
    }
    *SLOW_INDEX.write().unwrap_or_else(|e| e.into_inner()) = map;
}

/// Record a newly created region (`virtual_alloc`). Tracks card-results regions and the
/// streaming GPU window in the ownership table.
pub(crate) fn region_made(base: usize, size: usize, kind: Kind, what: &'static str) {
    if !on() || size == 0 {
        return;
    }
    let rk = if kind == Kind::CardResults {
        Some(RangeKind::CardResultsRegion)
    } else if what == "streaming GPU window" {
        Some(RangeKind::StreamingWindow)
    } else {
        None
    };
    let Some(rk) = rk else { return };
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(OwnershipTable::default);
    t.upsert_region(base, size, rk, what, Location::PcMemory);
}

/// Record a card-visible buffer created by the game (`resources::buffer_made`).
pub(crate) fn buffer_made(va: usize, len: usize, uav_flag: bool, what: &'static str, home: &ResourceHome) {
    if !on() || len == 0 {
        return;
    }
    let loc = match home {
        ResourceHome::Card => Location::CardHeap,
        ResourceHome::Upload { .. } => Location::GpuUpload,
        ResourceHome::PcMemory => Location::PcMemory,
    };
    let entry = {
        let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(OwnershipTable::default);
        let idx = t.upsert_buffer(va, len, uav_flag, what, loc);
        let r = &t.records[idx];
        SlowEntry {
            end: va.saturating_add(len),
            owner: r.owner_class(host::meter::world_secs().is_some()) as u8,
            binds: r.slow_binds.clone(),
        }
    };
    SLOW_INDEX.write().unwrap_or_else(|e| e.into_inner()).insert(va, entry);
}

/// Mark a buffer released (`resources::resource_released`).
pub(crate) fn buffer_released(va: usize) {
    if !on() {
        return;
    }
    {
        let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = g.as_mut() {
            if let Some(idx) = t.live_buffers.remove(&va) {
                t.records[idx].live = false;
            }
        }
    }
    SLOW_INDEX.write().unwrap_or_else(|e| e.into_inner()).remove(&va);
}

/// Retire ranges inside a `VirtualFree`'d span `[addr, addr + len)`.
pub(crate) fn range_freed(addr: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let mut removed = Vec::new();
    {
        let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = g.as_mut() {
            let bkeys: Vec<usize> = t.live_buffers.range(addr..end).map(|(&k, _)| k).collect();
            for k in bkeys {
                if let Some(idx) = t.live_buffers.remove(&k) {
                    t.records[idx].live = false;
                }
                removed.push(k);
            }
            let rkeys: Vec<(usize, u8)> = t.live_regions.keys().copied().filter(|&(va, _)| va >= addr && va < end).collect();
            for k in rkeys {
                if let Some(idx) = t.live_regions.remove(&k) {
                    t.records[idx].live = false;
                }
            }
        }
    }
    if !removed.is_empty() {
        let mut idx = SLOW_INDEX.write().unwrap_or_else(|e| e.into_inner());
        for k in removed {
            idx.remove(&k);
        }
    }
}

/// Record a write-combined GPU upload range (`card::write_combined_range` — covers write-only
/// pool, uncached commits, placeholder-area pieces, graphics heap on card, and ring blocks).
pub(crate) fn note_write_combined(base: usize, size: usize, kind: RangeKind, class: &'static str) {
    if !on() || size == 0 {
        return;
    }
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(OwnershipTable::default);
    if !t.wc_ranges.contains(&(base, size)) {
        t.wc_ranges.push((base, size));
    }
    t.upsert_region(base, size, kind, class, Location::GpuUpload);
    let end = base.saturating_add(size);
    for (&b_va, &idx) in t.live_buffers.range(base..end) {
        let r = &mut t.records[idx];
        if b_va.saturating_add(r.len) <= end && r.location != Location::CardHeap {
            r.location = Location::GpuUpload;
        }
    }
}

/// Record a ring block allocation (`ring.rs::place`).
pub(crate) fn note_ring_block(base: usize, size: usize, on_card: bool) {
    if !on() || size == 0 {
        return;
    }
    let loc = if on_card { Location::GpuUpload } else { Location::PcMemory };
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(OwnershipTable::default);
    if on_card && !t.wc_ranges.contains(&(base, size)) {
        t.wc_ranges.push((base, size));
    }
    t.upsert_region(base, size, RangeKind::RingBlock, "ring block", loc);
}

/// Record that a PC memory region was opened as a D3D12 heap (`homes.rs::opened`).
pub(crate) fn note_opened_region(base: usize, size: usize) {
    if !on() || size == 0 {
        return;
    }
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(OwnershipTable::default);
    if !t.opened_regions.contains(&(base, size)) {
        t.opened_regions.push((base, size));
    }
    let end = base.saturating_add(size);
    for (&b_va, &idx) in t.live_buffers.range(base..end) {
        let r = &mut t.records[idx];
        if b_va < end && r.location == Location::PcMemory {
            r.location = Location::PcOpened;
        }
    }
    for (&(r_va, _), &idx) in &t.live_regions {
        if r_va >= base && r_va < end && t.records[idx].location == Location::PcMemory {
            t.records[idx].location = Location::PcOpened;
        }
    }
}

/// Record a registered home (`homes.rs::set_home` / `set_outer_home`) so buffers homed on the
/// card reflect `CardHeap` / `GpuUpload` in the ownership table.
pub(crate) fn note_home_set(va: usize, len: usize, on_card: bool) {
    if !on() || len == 0 {
        return;
    }
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_mut() else { return };
    let loc = if !on_card {
        Location::PcOpened
    } else if t.is_wc(va, len) {
        Location::GpuUpload
    } else {
        Location::CardHeap
    };
    let end = va.saturating_add(len);
    for (&b_va, &idx) in t.live_buffers.range(va..end) {
        let r = &mut t.records[idx];
        if b_va.saturating_add(r.len) <= end {
            r.location = loc;
        }
    }
}

/// Record a GPU write targeting `[va, va + len)` (`host::GPU_WRITE_HOOK` / `mem::note_gpu_write`).
pub(crate) fn note_gpu_write(va: u64, len: u64, kind: u8) {
    if !on() || va == 0 {
        return;
    }
    let va = va as usize;
    let span = (len as usize).max(4096).min(256 << 20);
    let bit = 1u8 << kind.min(7);
    let now_s = host::meter::since_launch();
    let mut g = OWNERSHIP.write().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_mut() else { return };
    if t.max_buf_len == 0 {
        return;
    }
    for (&b_va, &idx) in t.live_buffers.range(..va.saturating_add(span)).rev() {
        if va.saturating_sub(b_va) >= t.max_buf_len {
            break;
        }
        let r = &mut t.records[idx];
        if b_va.saturating_add(r.len) <= va {
            continue;
        }
        r.gpu_writes = r.gpu_writes.saturating_add(1);
        r.gpu_write_kinds |= bit;
        if now_s > r.last_touch_secs {
            r.last_touch_secs = now_s;
        }
    }
}

/// Push a batch of `bufguard` observations into the unified ownership table (called out-of-lock).
pub(crate) fn sync_guard_batch(items: &[GuardSync], in_world: bool) {
    sync_guard_batch_opt(items, in_world, false);
}

pub(crate) fn try_sync_guard_batch(items: &[GuardSync], in_world: bool) {
    sync_guard_batch_opt(items, in_world, true);
}

fn sync_guard_batch_opt(items: &[GuardSync], in_world: bool, try_only: bool) {
    if !on() || items.is_empty() {
        return;
    }
    let mut g = if try_only {
        match OWNERSHIP.try_write() {
            Ok(g) => g,
            Err(_) => return,
        }
    } else {
        OWNERSHIP.write().unwrap_or_else(|e| e.into_inner())
    };
    let t = g.get_or_insert_with(OwnershipTable::default);
    for item in items {
        let idx = if let Some(&i) = t.live_buffers.get(&item.va) {
            i
        } else if item.live {
            t.upsert_buffer(item.va, item.len, item.uav_flag, item.what, Location::PcOpened)
        } else {
            continue;
        };
        let r = &mut t.records[idx];
        r.uav_flag |= item.uav_flag;
        r.gpu_write_kinds |= item.gpu_write_mask;
        r.guard_status = item.status;
        r.guard_lo = item.guard_lo;
        r.guard_hi = item.guard_hi;
        r.guard_rearms = item.rearm_count;
        r.guard_armed_world = item.armed_world;
        r.cpu_reads_ever = item.ever_reads;
        r.cpu_writes_ever = item.ever_writes;
        r.cpu_reads_world = item.world_reads;
        r.cpu_writes_world = item.world_writes;
        if item.status == GuardStatus::Guarded && r.location == Location::PcMemory {
            r.location = Location::PcOpened;
        }
        if item.last_touch_secs > r.last_touch_secs {
            r.last_touch_secs = item.last_touch_secs;
        }
    }
    if !try_only {
        rebuild_slow_index_from(t, in_world);
    }
}

/// Push a batch of `bufdetect` observations into the unified ownership table (called out-of-lock).
pub(crate) fn sync_detect_batch(items: &[DetectSync], cr: CardResultsDetectSync, in_world: bool) {
    sync_detect_batch_opt(items, cr, in_world, false);
}

pub(crate) fn try_sync_detect_batch(items: &[DetectSync], cr: CardResultsDetectSync, in_world: bool) {
    sync_detect_batch_opt(items, cr, in_world, true);
}

fn sync_detect_batch_opt(items: &[DetectSync], cr: CardResultsDetectSync, in_world: bool, try_only: bool) {
    if !on() {
        return;
    }
    let mut g = if try_only {
        match OWNERSHIP.try_write() {
            Ok(g) => g,
            Err(_) => return,
        }
    } else {
        OWNERSHIP.write().unwrap_or_else(|e| e.into_inner())
    };
    let t = g.get_or_insert_with(OwnershipTable::default);
    t.card_results_detect = cr;
    for item in items {
        let idx = if let Some(&i) = t.live_buffers.get(&item.va) {
            i
        } else if item.live {
            t.upsert_buffer(item.va, item.len, item.uav_flag, item.what, Location::PcMemory)
        } else {
            continue;
        };
        let r = &mut t.records[idx];
        r.uav_flag |= item.uav_flag;
        r.gpu_write_kinds |= item.gpu_write_mask;
        r.detect_watched = item.dropped_initial;
        r.detect_world_dropped = item.dropped_world;
        r.detect_pinned = item.pinned;
        r.detect_pages = item.total_pages;
        r.detect_ever_pages = item.ever_touched_pages;
        r.detect_world_pages = item.world_touched_pages;
        if r.guard_hi > r.guard_lo {
            r.detect_interior_world_pages = item
                .world_touched_addrs
                .iter()
                .filter(|&&p| p >= r.guard_lo && p < r.guard_hi)
                .count() as u32;
        } else {
            r.detect_interior_world_pages = item.world_touched_pages;
        }
        if item.last_touch_secs > r.last_touch_secs {
            r.last_touch_secs = item.last_touch_secs;
        }
    }
    if !try_only {
        rebuild_slow_index_from(t, in_world);
    }
}

/// Update card-results untouched/touched/pinned totals from O3a (`cardtrim`) when `bufdetect`
/// is not active. Non-blocking (`try_write`) so it never contends with exit reporting.
pub(crate) fn sync_card_results(cr: CardResultsDetectSync) {
    if !on() {
        return;
    }
    if let Ok(mut g) = OWNERSHIP.try_write() {
        let t = g.get_or_insert_with(OwnershipTable::default);
        t.card_results_detect = cr;
    }
}

/// O4: Record one slow-form bind of PC memory at `va` (`homes.rs::slow_bind`).
/// Hot path: single shared `RwLock::read()` + atomic increment (never takes `OWNERSHIP`).
#[inline]
pub(crate) fn note_slow_bind(va: usize, access: Access) {
    if !on() {
        return;
    }
    let a = access as usize;
    let bucket = {
        let g = SLOW_INDEX.read().unwrap_or_else(|e| e.into_inner());
        match g.range(..=va).next_back() {
            Some((_, e)) if va < e.end => {
                e.binds[a].fetch_add(1, Ordering::Relaxed);
                (e.owner as usize).min(OwnerClass::COUNT - 1)
            }
            _ => SLOW_BUCKET_UNTRACKED,
        }
    };
    SLOW_BY_OWNER[bucket][a].fetch_add(1, Ordering::Relaxed);
}

/// O4: Slow-form PC-memory binds broken down by ownership class:
/// `"gpu-only r/w/u (total); cpu-write-only ...; outside-buffers ..."` (empty when none).
pub fn slow_by_owner_line() -> String {
    let mut parts = Vec::new();
    for (i, row) in SLOW_BY_OWNER.iter().enumerate() {
        let r = row[0].load(Ordering::Relaxed);
        let w = row[1].load(Ordering::Relaxed);
        let u = row[2].load(Ordering::Relaxed);
        let tot = r + w + u;
        if tot == 0 {
            continue;
        }
        let name = if i < OwnerClass::COUNT {
            OwnerClass::ALL[i].as_str()
        } else {
            "outside-tracked-buffers"
        };
        parts.push(format!("{name} {tot} (R {r}, W {w}, U {u})"));
    }
    parts.join("; ")
}

/// Compute aggregate ownership, caller-group, and reconciliation summary.
pub fn summarize(in_world: bool, detect_on: bool, guard_on: bool) -> OwnershipSummary {
    let g = OWNERSHIP.read().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_ref() else {
        return OwnershipSummary { demotions: demotions(), ..Default::default() };
    };
    summarize_table(t, in_world, detect_on, guard_on)
}

fn summarize_table(t: &OwnershipTable, in_world: bool, detect_on: bool, guard_on: bool) -> OwnershipSummary {
    let mut sum = OwnershipSummary { demotions: demotions(), ..Default::default() };
    sum.card_results_sync = t.card_results_detect;
    for r in t.records.iter().filter(|r| r.live) {
        sum.live_ranges += 1;
        // Virtual reservation containers (`CardResultsRegion` and `StreamingWindow`) stay in the
        // TSV for visibility, while their committed buffers and 64 KiB `card_results_sync` pages
        // carry the byte accounting so reservations never inflate `unknown` or double-count.
        if matches!(r.kind, RangeKind::CardResultsRegion | RangeKind::StreamingWindow) {
            continue;
        }
        let oc = r.owner_class(in_world);
        let ci = oc as usize;
        let bytes = r.len as u64;
        // Avoid double-counting a buffer whose bytes already sit inside a recorded WC upload piece.
        let inside_wc_piece = r.kind == RangeKind::Buffer && t.is_wc(r.va, r.len);
        if !inside_wc_piece {
            sum.count_by_owner[ci] += 1;
            sum.bytes_by_owner[ci] += bytes;
        }
        if r.kind == RangeKind::Buffer && r.len < SMALL_BYTES {
            sum.small_count += 1;
            sum.small_bytes += bytes;
            sum.small_by_owner[ci].0 += 1;
            sum.small_by_owner[ci].1 += bytes;
        }
        if r.kind == RangeKind::Buffer && r.len >= ONE_MIB && oc == OwnerClass::Unknown {
            sum.large_unknown_count += 1;
            sum.large_unknown_bytes += bytes;
        }
        for s in 0..3 {
            sum.caller_ever_reads[s] += r.cpu_reads_ever[s];
            sum.caller_ever_writes[s] += r.cpu_writes_ever[s];
            sum.caller_world_reads[s] += r.cpu_reads_world[s];
            sum.caller_world_writes[s] += r.cpu_writes_world[s];
        }
        if let Some(rb) = rec_bucket(r.reconcile(in_world, detect_on, guard_on)) {
            sum.reconcile_counts[rb] += 1;
            sum.reconcile_bytes[rb] += bytes;
        }
    }
    sum
}

/// Publish O5 standing gauges for bytes by owner class and demotions.
pub(crate) fn publish_gauges(in_world: bool) {
    if !on() {
        return;
    }
    let s = summarize(in_world, crate::bufdetect::on(), crate::bufguard::on());
    publish_gauges_from(&s);
}

fn publish_gauges_from(s: &OwnershipSummary) {
    let mb = |b: u64| (b >> 20) as f64;
    host::meter::gauge("mem: ownership gpu-only MB", mb(s.bytes_by_owner[OwnerClass::GpuOnly as usize]));
    host::meter::gauge("mem: ownership cpu-write-only MB", mb(s.bytes_by_owner[OwnerClass::CpuWriteOnly as usize]));
    host::meter::gauge("mem: ownership cpu-readback MB", mb(s.bytes_by_owner[OwnerClass::CpuReadback as usize]));
    host::meter::gauge("mem: ownership cpu-read-write MB", mb(s.bytes_by_owner[OwnerClass::CpuReadWrite as usize]));
    host::meter::gauge("mem: ownership cpu-touched MB", mb(s.bytes_by_owner[OwnerClass::CpuTouched as usize]));
    host::meter::gauge("mem: ownership unknown MB", mb(s.bytes_by_owner[OwnerClass::Unknown as usize]));
    host::meter::gauge("mem: ownership card-results untouched MB", mb(s.card_results_sync.untouched_bytes));
    host::meter::gauge("mem: ownership card-results touched MB", mb(s.card_results_sync.touched_bytes));
    host::meter::gauge("mem: ownership demotions", s.demotions as f64);
}

/// Format the TSV contents for `logs\<run>.ownership.tsv`.
fn format_tsv(t: &OwnershipTable, in_world: bool, detect_on: bool, guard_on: bool) -> String {
    let mut out = String::with_capacity(t.records.len().saturating_mul(160) + 512);
    out.push_str(
        "va\tbytes\tkind\tregion_class\tlocation\tlive\towner_class\tuav\tgpu_writes\tgpu_write_kinds\tguard_status\tguard_rearms\tcpu_r_game\tcpu_r_ours\tcpu_r_other\tcpu_w_game\tcpu_w_ours\tcpu_w_other\tcpu_r_world_game\tcpu_r_world_ours\tcpu_r_world_other\tcpu_w_world_game\tcpu_w_world_ours\tcpu_w_world_other\tdetect_watched\tdetect_pinned\tdetect_pages\tdetect_world_pages\tdetect_interior_world_pages\treconcile\tslow_binds_r\tslow_binds_w\tslow_binds_u\tlast_touch_s\n",
    );
    let mut rows: Vec<&RangeRecord> = t.records.iter().collect();
    rows.sort_unstable_by_key(|r| (std::cmp::Reverse(r.live), std::cmp::Reverse(r.len), r.va));
    for r in rows {
        let oc = r.owner_class(in_world);
        let rec = r.reconcile(in_world, detect_on, guard_on);
        let sb = r.slow_bind_counts();
        let _ = writeln!(
            out,
            "{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}",
            r.va,
            r.len,
            r.kind.as_str(),
            r.class,
            r.location.as_str(),
            r.live as u8,
            oc.as_str(),
            r.uav_flag as u8,
            r.gpu_writes,
            r.gpu_write_kinds,
            r.guard_status.as_str(),
            r.guard_rearms,
            r.cpu_reads_ever[0],
            r.cpu_reads_ever[1],
            r.cpu_reads_ever[2],
            r.cpu_writes_ever[0],
            r.cpu_writes_ever[1],
            r.cpu_writes_ever[2],
            r.cpu_reads_world[0],
            r.cpu_reads_world[1],
            r.cpu_reads_world[2],
            r.cpu_writes_world[0],
            r.cpu_writes_world[1],
            r.cpu_writes_world[2],
            r.detect_watched as u8,
            r.detect_pinned as u8,
            r.detect_pages,
            r.detect_world_pages,
            r.detect_interior_world_pages,
            rec.as_str(),
            sb[0],
            sb[1],
            sb[2],
            r.last_touch_secs,
        );
    }
    out
}

/// Format the one-line log summary (and optional reconciliation / O4 slow-bind lines).
fn summary_lines(s: &OwnershipSummary, detect_on: bool, guard_on: bool) -> Vec<String> {
    let mb = |b: u64| b >> 20;
    let by_owner: Vec<String> = OwnerClass::ALL
        .iter()
        .map(|&c| {
            let i = c as usize;
            format!("{} {} MB ({})", c.as_str(), mb(s.bytes_by_owner[i]), s.count_by_owner[i])
        })
        .collect();
    let mut lines = vec![format!(
        "mem ownership: {} live ranges -> {} | under-64K {} ({} KiB) | >=1MiB unknown {} ({} MB) | caller world R/W: game {}/{}, ours {}/{}, other {}/{} | card-results 64K untouched {} MB / touched {} MB (pinned {} MB) | demotions {}",
        s.live_ranges,
        by_owner.join(", "),
        s.small_count,
        s.small_bytes >> 10,
        s.large_unknown_count,
        mb(s.large_unknown_bytes),
        s.caller_world_reads[0],
        s.caller_world_writes[0],
        s.caller_world_reads[1],
        s.caller_world_writes[1],
        s.caller_world_reads[2],
        s.caller_world_writes[2],
        mb(s.card_results_sync.untouched_bytes),
        mb(s.card_results_sync.touched_bytes),
        mb(s.card_results_sync.pinned_bytes),
        s.demotions,
    )];
    if detect_on && guard_on {
        lines.push(format!(
            "mem ownership reconcile: agree-untouched {} ({} MB), agree-touched {} ({} MB), boundary-only {} ({} MB), guard-skipped[small {} ({} KiB), filtered {} ({} MB), not-opened {} ({} MB), nested {} ({} MB), no-interior {} ({} KiB), other {}], detector-not-watched {} ({} MB), DISAGREE guard-missed {} ({} MB), detector-missed {} ({} MB)",
            s.reconcile_counts[REC_AGREE_UNTOUCHED],
            mb(s.reconcile_bytes[REC_AGREE_UNTOUCHED]),
            s.reconcile_counts[REC_AGREE_TOUCHED],
            mb(s.reconcile_bytes[REC_AGREE_TOUCHED]),
            s.reconcile_counts[REC_BOUNDARY_ONLY],
            mb(s.reconcile_bytes[REC_BOUNDARY_ONLY]),
            s.reconcile_counts[REC_SKIP_SMALL],
            s.reconcile_bytes[REC_SKIP_SMALL] >> 10,
            s.reconcile_counts[REC_SKIP_FILTERED],
            mb(s.reconcile_bytes[REC_SKIP_FILTERED]),
            s.reconcile_counts[REC_SKIP_NOT_OPENED],
            mb(s.reconcile_bytes[REC_SKIP_NOT_OPENED]),
            s.reconcile_counts[REC_SKIP_NESTED],
            mb(s.reconcile_bytes[REC_SKIP_NESTED]),
            s.reconcile_counts[REC_SKIP_NO_INTERIOR],
            s.reconcile_bytes[REC_SKIP_NO_INTERIOR] >> 10,
            s.reconcile_counts[REC_SKIP_OTHER],
            s.reconcile_counts[REC_DETECTOR_NOT_WATCHED],
            mb(s.reconcile_bytes[REC_DETECTOR_NOT_WATCHED]),
            s.reconcile_counts[REC_DISAGREE_GUARD_MISSED],
            mb(s.reconcile_bytes[REC_DISAGREE_GUARD_MISSED]),
            s.reconcile_counts[REC_DISAGREE_DETECT_MISSED],
            mb(s.reconcile_bytes[REC_DISAGREE_DETECT_MISSED]),
        ));
    }
    let slow = slow_by_owner_line();
    if !slow.is_empty() {
        lines.push(format!("mem ownership slow-form binds by owner: {slow}"));
    }
    lines
}

/// Write `logs\<run>.ownership.tsv` and log summary lines (`host::on_write`).
/// Uses non-blocking `try_lock` on instrument mutexes so a background thread terminated mid-tick
/// by `ExitProcess` never blocks exit output (`OWNERSHIP` already holds the last 0.5 s tick).
pub(crate) fn write_report() {
    if !on() {
        return;
    }
    let in_world = host::meter::world_secs().is_some();
    crate::bufguard::try_flush_to_ownership(in_world);
    crate::bufdetect::try_flush_to_ownership(in_world);

    let (detect_on, guard_on) = (crate::bufdetect::on(), crate::bufguard::on());
    let (sum, tsv) = {
        let Ok(g) = OWNERSHIP.try_read() else {
            host::log!("mem: ownership report skipped (table locked at exit)");
            return;
        };
        let Some(t) = g.as_ref() else { return };
        let sum = summarize_table(t, in_world, detect_on, guard_on);
        let tsv = format_tsv(t, in_world, detect_on, guard_on);
        (sum, tsv)
    };
    publish_gauges_from(&sum);
    for line in summary_lines(&sum, detect_on, guard_on) {
        host::log!("{line}");
    }
    let dir = host::paths::logs_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{}.ownership.tsv", host::run_name()));
    if let Err(e) = std::fs::write(&path, tsv) {
        host::log!("mem: ownership report {}: {e}", path.display());
    } else {
        host::log!("mem: ownership report written to {} ({} live ranges)", path.display(), sum.live_ranges);
    }
}

#[cfg(test)]
pub(crate) fn reset_for_test() -> u8 {
    let prev = ENABLED.swap(2, Ordering::SeqCst);
    *OWNERSHIP.write().unwrap() = Some(OwnershipTable::default());
    SLOW_INDEX.write().unwrap().clear();
    for row in &SLOW_BY_OWNER {
        for c in row {
            c.store(0, Ordering::Relaxed);
        }
    }
    DEMOTIONS.store(0, Ordering::Relaxed);
    prev
}

#[cfg(test)]
pub(crate) fn restore_for_test(prev: u8) {
    *OWNERSHIP.write().unwrap() = None;
    SLOW_INDEX.write().unwrap().clear();
    ENABLED.store(prev, Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset_ownership() -> u8 {
        reset_for_test()
    }

    fn restore_ownership(prev: u8) {
        restore_for_test(prev);
    }

    #[test]
    fn ownership_table_classifies_reconciles_and_counts_slow_binds_by_owner() {
        let _serial = crate::serial();
        let prev = reset_ownership();

        // 1) GPU-only 2 MiB buffer in placeholder area: both guard and detector agree untouched.
        let va_gpu = 0x2000_0000usize;
        buffer_made(va_gpu, 2 << 20, true, "write-only placeholder area", &ResourceHome::PcMemory);
        note_opened_region(va_gpu, 4 << 20);
        note_gpu_write(va_gpu as u64, 4096, 0);

        // 2) Boundary-only disagreement: 2 MiB buffer in write-only pool where detector saw a touch
        //    on the first 4 KiB page (outside guard_lo), while guard saw 0 faults on interior.
        let va_bnd = 0x3000_0000usize;
        buffer_made(va_bnd, 2 << 20, true, "write-only pool", &ResourceHome::PcMemory);

        // 3) CPU-write-only 1 MiB buffer: both agree touched, caller split separates game vs ours.
        let va_wo = 0x4000_0000usize;
        buffer_made(va_wo, 1 << 20, true, "write-only pool", &ResourceHome::PcMemory);

        // 4) Small 16 KiB buffer skipped by guard (<64 KiB), watched by detector.
        let va_sm = 0x5000_0000usize;
        buffer_made(va_sm, 16 << 10, true, "write-only pool", &ResourceHome::PcMemory);

        // 5) Placeholder-area WC piece and ring block on GPU upload heap.
        note_write_combined(0x6000_0000, 32 << 20, RangeKind::WriteCombinedPiece, "write-only placeholder area");
        note_ring_block(0x7000_0000, 64 << 20, true);

        sync_guard_batch(
            &[
                GuardSync {
                    va: va_gpu,
                    len: 2 << 20,
                    what: "write-only placeholder area",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    status: GuardStatus::Guarded,
                    guard_lo: va_gpu + 4096,
                    guard_hi: va_gpu + (2 << 20) - 4096,
                    rearm_count: 3,
                    armed_world: true,
                    ever_reads: [0, 0, 0],
                    ever_writes: [0, 0, 0],
                    world_reads: [0, 0, 0],
                    world_writes: [0, 0, 0],
                    last_touch_secs: 90.0,
                },
                GuardSync {
                    va: va_bnd,
                    len: 2 << 20,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    status: GuardStatus::Guarded,
                    guard_lo: va_bnd + 4096,
                    guard_hi: va_bnd + (2 << 20) - 4096,
                    rearm_count: 3,
                    armed_world: true,
                    ever_reads: [0, 0, 0],
                    ever_writes: [0, 0, 0],
                    world_reads: [0, 0, 0],
                    world_writes: [0, 0, 0],
                    last_touch_secs: 0.0,
                },
                GuardSync {
                    va: va_wo,
                    len: 1 << 20,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    status: GuardStatus::Guarded,
                    guard_lo: va_wo,
                    guard_hi: va_wo + (1 << 20),
                    rearm_count: 3,
                    armed_world: true,
                    ever_reads: [0, 0, 0],
                    ever_writes: [4, 1, 2],
                    world_reads: [0, 0, 0],
                    world_writes: [3, 0, 1],
                    last_touch_secs: 95.0,
                },
                GuardSync {
                    va: va_sm,
                    len: 16 << 10,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 0,
                    live: true,
                    status: GuardStatus::SkippedSmall,
                    guard_lo: 0,
                    guard_hi: 0,
                    rearm_count: 0,
                    armed_world: false,
                    ever_reads: [0; 3],
                    ever_writes: [0; 3],
                    world_reads: [0; 3],
                    world_writes: [0; 3],
                    last_touch_secs: 0.0,
                },
            ],
            true,
        );

        sync_detect_batch(
            &[
                DetectSync {
                    va: va_gpu,
                    len: 2 << 20,
                    what: "write-only placeholder area",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    dropped_initial: true,
                    dropped_world: true,
                    pinned: false,
                    total_pages: 512,
                    ever_touched_pages: 0,
                    world_touched_pages: 0,
                    world_touched_addrs: Vec::new(),
                    last_touch_secs: 0.0,
                },
                DetectSync {
                    va: va_bnd,
                    len: 2 << 20,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    dropped_initial: true,
                    dropped_world: true,
                    pinned: false,
                    total_pages: 512,
                    ever_touched_pages: 1,
                    world_touched_pages: 1,
                    // Touch strictly on page 0 (`va_bnd`), outside `[guard_lo, guard_hi)`!
                    world_touched_addrs: vec![va_bnd],
                    last_touch_secs: 60.0,
                },
                DetectSync {
                    va: va_wo,
                    len: 1 << 20,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    live: true,
                    dropped_initial: true,
                    dropped_world: true,
                    pinned: false,
                    total_pages: 256,
                    ever_touched_pages: 4,
                    world_touched_pages: 2,
                    world_touched_addrs: vec![va_wo + 4096, va_wo + 8192],
                    last_touch_secs: 95.0,
                },
                DetectSync {
                    va: va_sm,
                    len: 16 << 10,
                    what: "write-only pool",
                    uav_flag: true,
                    gpu_write_mask: 0,
                    live: true,
                    dropped_initial: true,
                    dropped_world: true,
                    pinned: false,
                    total_pages: 4,
                    ever_touched_pages: 0,
                    world_touched_pages: 0,
                    world_touched_addrs: Vec::new(),
                    last_touch_secs: 0.0,
                },
            ],
            CardResultsDetectSync { untouched_bytes: 740 << 20, touched_bytes: 200 << 20, pinned_bytes: 4 << 20 },
            true,
        );

        // O4 slow binds across different owner classes + untracked region.
        note_slow_bind(va_gpu + 64, Access::Read);
        note_slow_bind(va_gpu + 128, Access::Write);
        note_slow_bind(va_wo + 32, Access::Read);
        note_slow_bind(0x9999_0000, Access::Unknown);

        let sum = summarize(true, true, true);
        assert_eq!(sum.live_ranges, 6);
        assert_eq!(sum.small_count, 1);
        assert_eq!(sum.small_bytes, 16 << 10);
        assert_eq!(sum.large_unknown_count, 0, "no >=1 MiB buffer left unclassified");
        assert_eq!(sum.reconcile_counts[REC_AGREE_UNTOUCHED], 1);
        assert_eq!(sum.reconcile_counts[REC_BOUNDARY_ONLY], 1);
        assert_eq!(sum.reconcile_counts[REC_AGREE_TOUCHED], 1);
        assert_eq!(sum.reconcile_counts[REC_SKIP_SMALL], 1);
        assert_eq!(sum.reconcile_counts[REC_DISAGREE_GUARD_MISSED], 0);
        assert_eq!(sum.caller_world_writes, [3, 0, 1]);

        let slow = slow_by_owner_line();
        assert!(slow.contains("gpu-only 2 (R 1, W 1, U 0)"), "{slow}");
        assert!(slow.contains("cpu-write-only 1 (R 1, W 0, U 0)"), "{slow}");
        assert!(slow.contains("outside-tracked-buffers 1 (R 0, W 0, U 1)"), "{slow}");

        let tsv = {
            let g = OWNERSHIP.read().unwrap();
            format_tsv(g.as_ref().unwrap(), true, true, true)
        };
        assert!(tsv.contains("detector-boundary-only"), "{tsv}");
        assert!(tsv.contains("agree-untouched"), "{tsv}");
        assert!(tsv.contains("ring-block"), "{tsv}");
        assert!(tsv.contains("wc-piece"), "{tsv}");

        restore_ownership(prev);
    }

    #[test]
    fn ownership_flags_true_interior_disagreement() {
        let _serial = crate::serial();
        let prev = reset_ownership();

        let va = 0x2800_0000usize;
        buffer_made(va, 2 << 20, true, "write-only pool", &ResourceHome::PcMemory);
        sync_guard_batch(
            &[GuardSync {
                va,
                len: 2 << 20,
                what: "write-only pool",
                uav_flag: true,
                gpu_write_mask: 1,
                live: true,
                status: GuardStatus::Guarded,
                guard_lo: va + 4096,
                guard_hi: va + (2 << 20) - 4096,
                rearm_count: 2,
                armed_world: true,
                ever_reads: [0; 3],
                ever_writes: [0; 3],
                world_reads: [0; 3],
                world_writes: [0; 3],
                last_touch_secs: 0.0,
            }],
            true,
        );
        sync_detect_batch(
            &[DetectSync {
                va,
                len: 2 << 20,
                what: "write-only pool",
                uav_flag: true,
                gpu_write_mask: 1,
                live: true,
                dropped_initial: true,
                dropped_world: true,
                pinned: false,
                total_pages: 512,
                ever_touched_pages: 1,
                world_touched_pages: 1,
                // Touch strictly INSIDE `[guard_lo, guard_hi)` while guard saw 0 faults!
                world_touched_addrs: vec![va + 8192],
                last_touch_secs: 70.0,
            }],
            CardResultsDetectSync::default(),
            true,
        );

        let sum = summarize(true, true, true);
        assert_eq!(sum.reconcile_counts[REC_DISAGREE_GUARD_MISSED], 1);
        assert_eq!(sum.reconcile_counts[REC_BOUNDARY_ONLY], 0);

        restore_ownership(prev);
    }
}
