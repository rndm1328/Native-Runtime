//! O3b / O3c: Ownership-driven card-heap placement with fault-driven demotion.
//!
//! Both moves are opt-in (default off) and share one deterministic safety contract:
//! - Every moved buffer's title address range keeps `PAGE_NOACCESS` protection on 100% of its
//!   4 KiB pages and drops those pages from the process working set.
//! - Pool promotions (O3c) run at a quiescent `Present` frame boundary under `gfx::o3::SUBMIT_GATE`
//!   after strictly draining all GPU queues, while keeping the promoted pages `PAGE_READONLY`
//!   during upload so any concurrent CPU write traps, aborts promotion, and preserves every byte.
//! - Any unexpected CPU access after promotion traps in our Vectored Exception Handler, logs the
//!   caller, strictly drains GPU queues and reads back the current GPU bytes into a temporary
//!   buffer *while the range is still `PAGE_NOACCESS`*, restores `PAGE_READWRITE`, copies the exact
//!   GPU bytes into PC memory, reverts the home/resource/views back to PC memory, increments
//!   `ownership::note_demotion()`, and permanently excludes that VA for the rest of the run.
//!
//! Switches (default off):
//! - `VICTORY_OWNERSHIP_AREA_CARD=1` (O3b): `write-only placeholder area` UAV buffers -> section's
//!   shared tier-2 `DEFAULT` card heap (committed fallback for scattered runs).
//! - `VICTORY_OWNERSHIP_POOL_CARD=1` (O3c): `write-only pool` observed-clean GPU-only buffers
//!   (>= 64 KiB, exact 4 KiB-page-exclusive or 4 KiB-aligned 0-gap gpu-only chains) -> `DEFAULT`
//!   card heaps at world settle, respecting >= 256 MiB VRAM headroom. Auto-skipped when the whole
//!   pool is already on card (`VICTORY_MEM_POOL_IN_PC=0`).
//! - `VICTORY_OWNERSHIP_POOL_STATIC=1` (O3c static): opt-in extension of O3c that also promotes
//!   settled (>= 5 s) observed-clean GPU-read-only (`!gpu_written`, 0 CPU reads/writes) buffers
//!   >= 64 KiB in `write-only pool` onto `DEFAULT` card heaps using the same `PAGE_READONLY`
//!   upload + `PAGE_NOACCESS` VEH write/read demotion safety net.
//! - `VICTORY_OWNERSHIP_O3=1` (or comma list `b,c,static` / `all`): umbrella switch.
//! - `VICTORY_OWNERSHIP_TEST_DEMOTE=1`: opt-in diagnostic self-test that triggers one real CPU
//!   read fault on a live moved O3c/O3b buffer in world play to verify VEH demotion end-to-end.
//!
//! **Lock order:** `O3` is a leaf lock — never held across `drop_from_working_set`,
//! `in_working_set`, `mem::STATE`, `homes`, `bufguard`, `bufdetect`, `ownership`, logging, or
//! `gfx` callbacks. (`VirtualProtect` runs atomically under `O3.write()` alongside `s.pages`.)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{
    VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_NOACCESS,
    PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
};

use crate::pages::PAGE;

const SYS_PAGE: usize = 4096;
const MIN_POOL_BYTES: usize = 64 << 10;
const MIN_VRAM_HEADROOM: u64 = 256 << 20;
const TICK_EVERY: Duration = Duration::from_millis(500);
const WORLD_PROMOTE_SETTLE_SECS: f64 = 2.0;
const PROMOTE_POLL_EVERY: Duration = Duration::from_secs(15);
const PROMOTE_PRESENT_BUDGET: Duration = Duration::from_millis(4);
const NEW_BUF_SETTLE: Duration = Duration::from_secs(5);
const MAX_TRIM_RUN_PAGES: usize = 512; // 32 MiB per VirtualUnlock call

#[cfg(test)]
static TEST_MAX_CHAINS_PER_PASS: AtomicUsize = AtomicUsize::new(0);

const BIT_AREA_CARD: u8 = 1 << 0;
const BIT_POOL_CARD: u8 = 1 << 1;
const BIT_POOL_STATIC: u8 = 1 << 2;

/// Cached switch bitmask: `0` = uninitialized, `0x80 | bits` = initialized.
static FLAGS_CACHE: AtomicU8 = AtomicU8::new(0);
/// Cached `VICTORY_OWNERSHIP_TEST_DEMOTE=1` flag (`0` = uninit, `1` = off, `2` = on).
static TEST_DEMOTE_CACHE: AtomicU8 = AtomicU8::new(0);
/// Number of currently armed 4 KiB pages across `O3::pages` (fast-path VEH bypass when 0).
static GUARDED_PAGES: AtomicUsize = AtomicUsize::new(0);
/// Number of `PageMode::Promoting` 4 KiB pages currently in Stage 1 `PAGE_READONLY` upload
/// (zero 99.99% of runtime; lets `range_freed` / `buffer_released` / `pool_buffer_made` skip
/// promoting-page checks in O(1)).
static PROMOTING_PAGES: AtomicUsize = AtomicUsize::new(0);
static WORLD_PROMOTED: AtomicBool = AtomicBool::new(false);
/// Signals `gfx::o3::on_present_boundary()` to run a quiescent frame-boundary O3c promotion pass.
static PROMOTE_DUE: AtomicBool = AtomicBool::new(false);
/// Signals `gfx::o3::on_present_boundary()` to trigger the opt-in live VEH demotion self-test once.
static TEST_DEMOTE_DUE: AtomicBool = AtomicBool::new(false);
static TEST_DEMOTE_DONE: AtomicBool = AtomicBool::new(false);

/// Whether `gfx::o3` should skip tracking transient shader-visible descriptor ring slots
/// (`views::is_ring_handle`) on the 51k copies/frame hot path:
/// - Immediately `true` when only O3b is active (O3b places area buffers on the card at creation
///   time and never runs mid-flight promotion passes, so transient ring slots never need remaking);
/// - Becomes `true` for O3c once the world-entry promotion pass completes (or immediately when
///   `VICTORY_MEM_POOL_IN_PC=0` skips pool promotion).
#[inline]
pub fn skip_ring_views() -> bool {
    WORLD_PROMOTED.load(Ordering::Acquire) || (flags() & BIT_POOL_CARD) == 0
}

/// Fast lock-free check called once per `Present` boundary.
#[inline]
pub fn present_work_due() -> bool {
    PROMOTE_DUE.load(Ordering::Acquire) || TEST_DEMOTE_DUE.load(Ordering::Acquire)
}

#[inline]
pub fn take_promote_due() -> bool {
    PROMOTE_DUE.swap(false, Ordering::AcqRel)
}

#[inline]
pub fn take_test_demote_due() -> bool {
    TEST_DEMOTE_DUE.swap(false, Ordering::AcqRel)
}
/// Lock-free region bounds `[base, end)` for fast buffer-view tracking filter in `gfx`.
static AREA_LO: AtomicUsize = AtomicUsize::new(0);
static AREA_HI: AtomicUsize = AtomicUsize::new(0);
static POOL_LO: AtomicUsize = AtomicUsize::new(0);
static POOL_HI: AtomicUsize = AtomicUsize::new(0);
static STARTED: Once = Once::new();
static REGISTER_EXIT: Once = Once::new();
static NEXT_CHAIN_ID: AtomicU64 = AtomicU64::new(1);

// Standing counters.
static AREA_MOVED: host::Counter =
    host::Counter::new("mem: o3b placeholder-area UAV buffers moved to card heap (VICTORY_OWNERSHIP_AREA_CARD=1)");
static AREA_SKIPPED_NONZERO: host::Counter =
    host::Counter::new("mem: o3b placeholder-area UAV buffers kept in PC memory (non-zero resident bytes at creation)");
static POOL_CARD_PROMOTED: host::Counter =
    host::Counter::new("mem: o3c write-only pool GPU-only buffers promoted to card heap (VICTORY_OWNERSHIP_POOL_CARD=1)");
static POOL_STATIC_PROMOTED: host::Counter =
    host::Counter::new("mem: o3c write-only pool static read-only buffers promoted to card heap (VICTORY_OWNERSHIP_POOL_STATIC=1)");
static POOL_CARD_BUDGET_SKIP: host::Counter =
    host::Counter::new("mem: o3c write-only pool promotions deferred (under 256 MiB VRAM headroom)");
static PROMOTE_ABORTED_WRITE: host::Counter =
    host::Counter::new("mem: o3c pool promotions aborted safely on concurrent CPU write or release during READONLY upload");
static DEMOTED_BY_FAULT: host::Counter =
    host::Counter::new("mem: o3 moved buffers demoted back to PC memory by CPU page fault");
static DEMOTE_WAIT_HITS: host::Counter =
    host::Counter::new("mem: o3 concurrent CPU faults that waited on an in-flight demotion or promotion commit");
static PROTECT_FAILED: host::Counter =
    host::Counter::new("mem: o3 VirtualProtect calls refused by Windows");
static PAGES_TRIMMED: host::Counter =
    host::Counter::new("mem: o3 moved-buffer 64 KiB pages dropped from working set");

fn parse_umbrella(val: &str) -> u8 {
    let mut bits = 0u8;
    for tok in val.split(|c: char| c == ',' || c == '+' || c.is_ascii_whitespace()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => {}
            "1" | "all" => bits |= BIT_AREA_CARD | BIT_POOL_CARD,
            "b" | "o3b" | "area" | "area-card" => bits |= BIT_AREA_CARD,
            "c" | "o3c" | "pool" | "pool-card" => bits |= BIT_POOL_CARD,
            "static" | "pool-static" | "o3c-static" => bits |= BIT_POOL_CARD | BIT_POOL_STATIC,
            _ => {}
        }
    }
    bits
}

#[inline]
fn flags() -> u8 {
    let v = FLAGS_CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v & 0x7f;
    }
    let mut bits = 0u8;
    if let Ok(s) = std::env::var("VICTORY_OWNERSHIP_O3") {
        bits |= parse_umbrella(&s);
    }
    if std::env::var("VICTORY_OWNERSHIP_AREA_CARD").as_deref() == Ok("1") {
        bits |= BIT_AREA_CARD;
    }
    if std::env::var("VICTORY_OWNERSHIP_POOL_CARD").as_deref() == Ok("1") {
        bits |= BIT_POOL_CARD;
    }
    if std::env::var("VICTORY_OWNERSHIP_POOL_STATIC").as_deref() == Ok("1") {
        bits |= BIT_POOL_CARD | BIT_POOL_STATIC;
    }
    FLAGS_CACHE.store(0x80 | bits, Ordering::Relaxed);
    bits
}

#[inline]
fn test_demote_on() -> bool {
    let v = TEST_DEMOTE_CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let on = std::env::var("VICTORY_OWNERSHIP_TEST_DEMOTE").as_deref() == Ok("1");
    TEST_DEMOTE_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// O3b enabled (`VICTORY_OWNERSHIP_AREA_CARD=1`).
#[inline]
pub fn area_card_on() -> bool {
    flags() & BIT_AREA_CARD != 0
}

/// O3c enabled (`VICTORY_OWNERSHIP_POOL_CARD=1`), skipped automatically if the entire write-only
/// pool already lives on GPU upload heaps (`VICTORY_MEM_POOL_IN_PC=0`).
#[inline]
pub fn pool_card_on() -> bool {
    (flags() & BIT_POOL_CARD != 0) && crate::card::in_pc()
}

/// Opt-in static read-only O3c extension (`VICTORY_OWNERSHIP_POOL_STATIC=1`): also promotes
/// settled (>= 5 s) observed-clean `!gpu_written` buffers >= 64 KiB in `write-only pool`.
#[inline]
pub fn pool_static_on() -> bool {
    (flags() & BIT_POOL_STATIC != 0) && crate::card::in_pc()
}

/// Whether any O3 move switch (O3b or O3c) is enabled.
#[inline]
pub fn any_on() -> bool {
    area_card_on() || pool_card_on()
}

/// Whether `write-only pool` must be backed by a pagefile section (`map_section_into_placeholder`)
/// so `VirtualProtect(PAGE_NOACCESS)` works cleanly on the game's view while the card reads the
/// separate `open_section` view.
#[inline]
pub(crate) fn wants_pool_section_backing() -> bool {
    pool_card_on()
}

/// Record the virtual bounds of `"write-only placeholder area"` or `"write-only pool"` at
/// `virtual_alloc` so `is_tracked_range` / `range_overlaps_tracked` are 2-instruction lock-free checks.
pub(crate) fn note_region_bounds(what: &str, base: usize, size: usize) {
    if size == 0 {
        return;
    }
    let end = base.saturating_add(size);
    match what {
        "write-only placeholder area" => {
            if AREA_HI.load(Ordering::Acquire) == 0 {
                AREA_LO.store(base, Ordering::Relaxed);
                AREA_HI.store(end, Ordering::Release);
            } else {
                AREA_LO.fetch_min(base, Ordering::Relaxed);
                AREA_HI.fetch_max(end, Ordering::Release);
            }
        }
        "write-only pool" => {
            if POOL_HI.load(Ordering::Acquire) == 0 {
                POOL_LO.store(base, Ordering::Relaxed);
                POOL_HI.store(end, Ordering::Release);
            } else {
                POOL_LO.fetch_min(base, Ordering::Relaxed);
                POOL_HI.fetch_max(end, Ordering::Release);
            }
        }
        _ => {}
    }
}

/// Lock-free range overlap test for `range_freed`, `on_map_events`, and `buffer_released`:
/// returns `false` immediately for any range outside O3's tracked regions (such as streaming
/// windows, textures, or coherent pools). Conservatively returns `true` if a switch is enabled
/// before its region bounds are recorded (e.g. isolated unit tests).
#[inline]
fn range_overlaps_tracked(lo: usize, hi: usize) -> bool {
    if hi <= lo {
        return false;
    }
    let f = flags();
    if f == 0 {
        return false;
    }
    if f & BIT_AREA_CARD != 0 {
        let a_hi = AREA_HI.load(Ordering::Acquire);
        if a_hi == 0 || (hi > AREA_LO.load(Ordering::Relaxed) && lo < a_hi) {
            return true;
        }
    }
    if (f & BIT_POOL_CARD != 0) && crate::card::in_pc() {
        let p_hi = POOL_HI.load(Ordering::Acquire);
        if p_hi == 0 || (hi > POOL_LO.load(Ordering::Relaxed) && lo < p_hi) {
            return true;
        }
    }
    false
}

/// Lock-free hot-path check for `gfx` buffer-view tracking: returns `true` only when an O3 move
/// switch is active AND `va` lies inside a region that switch can promote or demote.
#[inline]
pub fn is_tracked_range(va: u64) -> bool {
    let f = flags();
    if f == 0 {
        return false;
    }
    let a = va as usize;
    if f & BIT_AREA_CARD != 0 {
        let hi = AREA_HI.load(Ordering::Acquire);
        if hi != 0 && a >= AREA_LO.load(Ordering::Relaxed) && a < hi {
            return true;
        }
    }
    if (f & BIT_POOL_CARD != 0) && crate::card::in_pc() {
        let hi = POOL_HI.load(Ordering::Acquire);
        if hi != 0 && a >= POOL_LO.load(Ordering::Relaxed) && a < hi {
            return true;
        }
    }
    false
}

/// Narrower check for `gfx` buffer-view recording (`record_srv`/`record_uav`/`record_cbv`):
/// rejects everything outside tracked regions with two relaxed loads, and inside `AREA`/`POOL`
/// accepts only addresses belonging to a currently moved buffer or an active (non-pruned)
/// startup-observation candidate. Keeps sub-64 KiB and unpromoted pool buffers out of `VIEWS`
/// so the 51k copies/frame descriptor hot path does not track unmovable pool buffers.
pub fn is_tracked_buffer_va(va: u64) -> bool {
    if !is_tracked_range(va) {
        return false;
    }
    let a = va as usize;
    let g = O3.read().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_ref() else { return false };
    if let Some((&b, m)) = s.moved.range(..=a).next_back() {
        if a < b.saturating_add(m.width) {
            return true;
        }
    }
    if let Some((&b, o)) = s.observing.range(..=a).next_back() {
        if a < b.saturating_add(o.width) && !o.view_pruned && !s.demoted.contains(&b) {
            return true;
        }
    }
    false
}

/// Which O3 move placed a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    AreaCard,
    PoolCard,
}

impl MoveKind {
    pub fn as_str(self) -> &'static str {
        match self {
            MoveKind::AreaCard => "o3b-area-card",
            MoveKind::PoolCard => "o3c-pool-card",
        }
    }
}

/// Action returned to `gfx::resource_map` when mapping a buffer resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapAction {
    /// Normal behavior (not an O3-moved buffer).
    Passthrough,
    /// O3b/O3c `DEFAULT` card buffer: return the buffer's title VA while keeping full-range
    /// `PAGE_NOACCESS` armed so pointer-query `Map()` calls that never dereference memory do not
    /// trigger false demotions, while any actual CPU byte access instantaneously traps and demotes.
    UseGuardedVa,
    /// O3-moved buffer just finished an in-flight demotion or commit wait: return its title VA.
    DemotedToPc,
}

/// Callbacks registered once by `gfx` at device creation (keeps lower crate `mem` decoupled
/// from `gfx`).
#[derive(Clone, Copy)]
pub struct O3Callbacks {
    /// Stage 1 of O3c promotion (while chain pages are `PAGE_READONLY` and GPU queues are drained
    /// under `SUBMIT_GATE.write()`): allocate `DEFAULT` card resource and upload `[va, va + width)`
    /// without mutating homes, `Obj`, or views yet. Returns opaque token for `commit` / `abort`.
    pub stage_pool_card: fn(va: usize, width: usize, uav: bool) -> Result<usize, String>,
    /// Stage 2a of O3c promotion (after `mem::o3` verified zero concurrent writes/releases and
    /// armed `PAGE_NOACCESS` + commit waiter): register card home, swap `Obj`, and remake views.
    pub commit_pool_card: fn(token: usize),
    /// Stage 2b of O3c promotion: discard a staged card resource when Stage 1 was aborted by a
    /// concurrent CPU write or buffer release (no home, `Obj`, or view was touched).
    pub abort_pool_card: fn(token: usize),
    /// Drain all submitted GPU queues strictly (returns `Err` on fence timeout or device removal).
    pub wait_submitted_queues: fn() -> Result<(), String>,
    /// Demote a moved O3 buffer back to PC memory:
    /// 1) strictly drains all queues and reads back `[0, width)` bytes into a temporary buffer;
    /// 2) calls `restore_pc(&bytes)` (unprotects `va` to `PAGE_READWRITE` + copies exact bytes);
    /// 3) clears the card home, swaps the resource wrapper back to PC memory, and remakes views.
    pub demote_to_pc: fn(va: usize, width: usize, restore_pc: &dyn Fn(&[u8])) -> Result<(), String>,
    /// Prune any live recorded views in `gfx::o3` whose VA is no longer tracked by
    /// `is_tracked_buffer_va` (called once after the world-entry promotion pass).
    pub prune_views: fn(),
}

static CALLBACKS: RwLock<Option<O3Callbacks>> = RwLock::new(None);

/// Register `gfx`'s promotion/demotion callbacks (called once at device creation).
pub fn register_callbacks(cb: O3Callbacks) {
    *CALLBACKS.write().unwrap_or_else(|e| e.into_inner()) = Some(cb);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageMode {
    /// Startup pool observation: `NOACCESS` -> `READONLY` -> `READWRITE` (no demotion).
    Observing { held: u8 },
    /// O3c Stage 1 upload: pages held `PAGE_READONLY`; any CPU write traps, restores RW, and
    /// aborts promotion cleanly with zero lost bytes.
    Promoting,
    /// Live moved buffer: ANY CPU touch triggers fault-driven demotion.
    Moved,
}

const OBS_NOACCESS: u8 = 0;
const OBS_READONLY: u8 = 1;
const OBS_OPEN: u8 = 2;

#[derive(Clone, Copy)]
struct GuardPage {
    va: usize,
    mode: PageMode,
}

struct DemoteWaiter {
    done: Mutex<bool>,
    cvar: Condvar,
}

impl DemoteWaiter {
    fn new() -> Arc<Self> {
        Arc::new(Self { done: Mutex::new(false), cvar: Condvar::new() })
    }
    fn wait(&self) {
        let mut g = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*g {
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    fn finish(&self) {
        let mut g = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *g = true;
        self.cvar.notify_all();
    }
}

struct MovedBuf {
    va: usize,
    width: usize,
    guard_lo: usize,
    guard_hi: usize,
    kind: MoveKind,
    /// Multi-buffer 0-gap chain id (`0` for standalone 4K/64K-aligned buffers).
    chain_id: u64,
    /// True when promoted as a settled GPU-read-only (`!gpu_written`) static pool buffer
    /// (`VICTORY_OWNERSHIP_POOL_STATIC=1`).
    is_static: bool,
}

struct PoolObsBuf {
    va: usize,
    width: usize,
    uav: bool,
    gpu_written: bool,
    created: Instant,
    guard_lo: usize,
    guard_hi: usize,
    armed: bool,
    reads: u64,
    writes: u64,
    view_pruned: bool,
}

#[derive(Default)]
struct O3State {
    /// Live moved buffers (O3b / O3c), keyed by base `va`.
    moved: BTreeMap<usize, MovedBuf>,
    /// Buffers currently in the middle of GPU->CPU readback demotion or Stage 2a promotion commit:
    /// `va -> (guard_lo, guard_hi, waiter)`.
    demoting: BTreeMap<usize, (usize, usize, Arc<DemoteWaiter>)>,
    /// Permanent per-run demotion set: any VA here stays in PC memory for the rest of the run.
    demoted: HashSet<usize>,
    /// Pool buffer VAs written or released during Stage 1 (`PAGE_READONLY`) upload: forces clean
    /// abort of the chain in Stage 2 with zero lost writes.
    promoting_aborted: HashSet<usize>,
    /// Active Stage 1 `PAGE_READONLY` chain range `[chain_lo, chain_hi)` while a promotion upload
    /// is in flight (`None` at all other times, avoiding any scan of `s.pages`).
    promoting_chain: Option<(usize, usize)>,
    /// Active 4 KiB guarded pages (`page_addr -> GuardPage`), used by `o3_veh`.
    pages: HashMap<usize, GuardPage>,
    /// Live `write-only pool` buffers >= 64 KiB currently being observed for O3c promotion.
    observing: BTreeMap<usize, PoolObsBuf>,
    /// All live `write-only pool` buffers (`va -> width`, including `< 64 KiB`) for exact 4 KiB
    /// neighbor-page exclusivity computation.
    pool_live: BTreeMap<usize, usize>,
    max_pool_len: usize,
    last_promote_poll: Option<Instant>,
    world_promoted_once: bool,
}

static O3: RwLock<Option<O3State>> = RwLock::new(None);

fn install_veh() {
    static HANDLER: Once = Once::new();
    HANDLER.call_once(|| unsafe {
        crate::residue::our_image();
        AddVectoredExceptionHandler(1, Some(o3_veh));
    });
}

fn protect_chunks(lo: usize, hi: usize, prot: PAGE_PROTECTION_FLAGS) -> Vec<(usize, usize)> {
    if prot == PAGE_NOACCESS && hi > lo {
        crate::source_regions::invalidate(lo, hi - lo);
    }
    let mut ok_ranges = Vec::new();
    let mut at = lo;
    while at < hi {
        // Never span a 64 KiB placeholder view boundary in one VirtualProtect call.
        let next_64k = (at & !(PAGE - 1)).saturating_add(PAGE);
        let end = hi.min(next_64k);
        let mut old = PAGE_PROTECTION_FLAGS(0);
        if unsafe { VirtualProtect(at as _, end - at, prot, &mut old) }.is_ok() {
            ok_ranges.push((at, end));
        } else {
            PROTECT_FAILED.hit();
        }
        at = end;
    }
    ok_ranges
}

fn unprotect_chunks(lo: usize, hi: usize) {
    let _ = protect_chunks(lo, hi, PAGE_READWRITE);
}

fn trim_64k_range(lo: usize, hi: usize) {
    let first = lo.next_multiple_of(PAGE);
    let last = hi & !(PAGE - 1);
    if last <= first {
        return;
    }
    let addrs: Vec<usize> = (first..last).step_by(PAGE).collect();
    if addrs.is_empty() {
        return;
    }
    let runs = crate::release::runs_of(addrs, MAX_TRIM_RUN_PAGES);
    let mut trimmed = 0u64;
    for (va, n) in runs {
        if crate::drop_from_working_set(va, n * PAGE) {
            trimmed += n as u64;
        }
    }
    if trimmed > 0 {
        PAGES_TRIMMED.add(trimmed);
    }
}

fn page_protection(va: usize) -> (bool, PAGE_PROTECTION_FLAGS) {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of_val(&m)) };
    (n != 0 && m.State == MEM_COMMIT, m.Protect)
}

/// Check whether `[va, va + byte_len)` in the placeholder area currently has any resident
/// (in-working-set) mapped page holding non-zero bytes. Never faults untouched pages into RAM.
pub(crate) fn has_resident_nonzero_bytes(va: usize, byte_len: usize) -> bool {
    if byte_len == 0 {
        return false;
    }
    let first_64k = va & !(PAGE - 1);
    let end = va.saturating_add(byte_len);
    let last_64k = end.next_multiple_of(PAGE);
    let addrs: Vec<usize> = (first_64k..last_64k).step_by(PAGE).collect();
    let resident = crate::in_working_set(&addrs);
    for (page_va, is_res) in addrs.into_iter().zip(resident) {
        if !is_res {
            continue;
        }
        if crate::pages::view_at_cached(page_va).is_none() {
            continue;
        }
        let scan_lo = page_va.max(va);
        let scan_hi = page_va.saturating_add(PAGE).min(end);
        let slice = unsafe { std::slice::from_raw_parts(scan_lo as *const u8, scan_hi - scan_lo) };
        let (head, mid, tail) = unsafe { slice.align_to::<u64>() };
        if head.iter().any(|&b| b != 0) || mid.iter().any(|&w| w != 0) || tail.iter().any(|&b| b != 0) {
            if AREA_SKIPPED_NONZERO.hit() <= 8 {
                host::log!(
                    "mem o3b: keeping placeholder-area UAV buffer at {va:#x} ({} KiB) in PC memory (non-zero resident bytes at {page_va:#x})",
                    byte_len >> 10
                );
            }
            return true;
        }
    }
    false
}

/// Whether `va` has been demoted back to PC memory during this run.
pub fn is_demoted(va: usize) -> bool {
    let g = O3.read().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|s| s.demoted.contains(&va))
}

/// O3b eligibility check at `resources::buffer_made` for `"write-only placeholder area"`.
pub(crate) fn wants_area_card(va: usize, byte_len: usize, uav: bool) -> bool {
    if !area_card_on() || !uav || byte_len == 0 || is_demoted(va) {
        return false;
    }
    !has_resident_nonzero_bytes(va, byte_len)
}

/// Arm full-range `PAGE_NOACCESS` guard + working-set trim on an O3b placeholder-area buffer
/// immediately after `gfx` placed it on a card heap and called `mem::set_home`.
pub fn arm_area_card(va: u64, width: u64, alloc_len: u64) {
    if !area_card_on() || width == 0 {
        return;
    }
    let va = va as usize;
    let width = width as usize;
    let guard_lo = va & !(SYS_PAGE - 1);
    let guard_hi = va.saturating_add((alloc_len as usize).max(width).next_multiple_of(SYS_PAGE));
    if guard_hi <= guard_lo {
        return;
    }
    install_veh();

    // Perform `s.pages` registration and `VirtualProtect(PAGE_NOACCESS)` atomically under
    // `O3.write()` so no concurrent `buffer_released` / `o3_veh` can observe an armed PTE without
    // a matching `s.pages` entry (or vice versa).
    let armed_bytes: usize = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(O3State::default);
        if s.demoted.contains(&va) {
            return;
        }
        if let Some(old) = s.moved.remove(&va) {
            unprotect_chunks(old.guard_lo, old.guard_hi);
            remove_pages_locked(s, old.guard_lo, old.guard_hi, old.va);
        }
        let armed_ranges = protect_chunks(guard_lo, guard_hi, PAGE_NOACCESS);
        let armed_bytes: usize = armed_ranges.iter().map(|&(a, b)| b - a).sum();
        if armed_bytes > 0 {
            for &(a, b) in &armed_ranges {
                for p in (a..b).step_by(SYS_PAGE) {
                    s.pages.insert(p, GuardPage { va, mode: PageMode::Moved });
                }
            }
            s.moved.insert(
                va,
                MovedBuf { va, width, guard_lo, guard_hi, kind: MoveKind::AreaCard, chain_id: 0, is_static: false },
            );
            GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
        }
        armed_bytes
    };

    if armed_bytes > 0 {
        trim_64k_range(guard_lo, guard_hi);
        AREA_MOVED.hit();
        publish_gauges();
    }
}

fn remove_pages_locked(s: &mut O3State, lo: usize, hi: usize, va: usize) {
    if hi <= lo {
        return;
    }
    for p in (lo..hi).step_by(SYS_PAGE) {
        if s.pages.get(&p).is_some_and(|e| e.va == va) {
            s.pages.remove(&p);
        }
    }
    GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
}

/// Record a newly created PC-memory `write-only pool` buffer for O3c/O3d observation and neighbor
/// tracking (`resources::buffer_made`).
pub(crate) fn pool_buffer_made(va: usize, byte_len: usize, uav: bool) {
    if !wants_pool_section_backing() || byte_len == 0 {
        return;
    }
    let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(O3State::default);
    // If any previously-armed `Observing` or `Promoting` guard page overlaps this new buffer's
    // 4 KiB pages (e.g., recycled VA or newly-allocated neighbor sharing a 4 KiB boundary), disarm
    // it atomically to PAGE_READWRITE before removing it from `s.pages`.
    let p_lo = va & !(SYS_PAGE - 1);
    let p_hi = va.saturating_add(byte_len).next_multiple_of(SYS_PAGE);
    let mut disarmed = false;
    if PROMOTING_PAGES.load(Ordering::Acquire) > 0 {
        if let Some((c_lo, c_hi)) = s.promoting_chain {
            let ov_lo = p_lo.max(c_lo);
            let ov_hi = p_hi.min(c_hi);
            let mut promo_removed = 0usize;
            for p in (ov_lo..ov_hi).step_by(SYS_PAGE) {
                if let Some(gp) = s.pages.get(&p).copied() {
                    if gp.mode == PageMode::Promoting {
                        let mut old = PAGE_PROTECTION_FLAGS(0);
                        let _ = unsafe { VirtualProtect(p as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
                        s.pages.remove(&p);
                        s.promoting_aborted.insert(gp.va);
                        promo_removed += 1;
                        disarmed = true;
                    }
                }
            }
            if promo_removed > 0 {
                PROMOTING_PAGES.fetch_sub(promo_removed, Ordering::AcqRel);
            }
        }
    }
    if !s.observing.is_empty() && s.max_pool_len > 0 {
        let mut obs_overlaps = Vec::new();
        for (&o_va, obs) in s.observing.range(..p_hi).rev() {
            if p_lo.saturating_sub(o_va) >= s.max_pool_len {
                break;
            }
            if obs.guard_hi > obs.guard_lo && obs.guard_hi > p_lo && obs.guard_lo < p_hi {
                obs_overlaps.push((p_lo.max(obs.guard_lo), p_hi.min(obs.guard_hi)));
            }
        }
        for (ov_lo, ov_hi) in obs_overlaps {
            for p in (ov_lo..ov_hi).step_by(SYS_PAGE) {
                if s.pages.get(&p).is_some_and(|gp| matches!(gp.mode, PageMode::Observing { .. })) {
                    let mut old = PAGE_PROTECTION_FLAGS(0);
                    let _ = unsafe { VirtualProtect(p as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
                    s.pages.remove(&p);
                    disarmed = true;
                }
            }
        }
    }
    if disarmed {
        GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
    }
    s.pool_live.insert(va, byte_len);
    s.max_pool_len = s.max_pool_len.max(byte_len);
    if byte_len < MIN_POOL_BYTES || s.demoted.contains(&va) || s.moved.contains_key(&va) {
        return;
    }
    s.observing.insert(
        va,
        PoolObsBuf {
            va,
            width: byte_len,
            uav,
            gpu_written: uav,
            created: Instant::now(),
            guard_lo: 0,
            guard_hi: 0,
            armed: false,
            reads: 0,
            writes: 0,
            view_pruned: false,
        },
    );
}

/// Record a GPU write targeting `[va, va + len)` for O3c pool observation (`note_gpu_write`).
pub(crate) fn note_gpu_write(va: u64, len: u64) {
    if !wants_pool_section_backing() || va == 0 {
        return;
    }
    let va = va as usize;
    let hi = POOL_HI.load(Ordering::Acquire);
    if hi != 0 && (va < POOL_LO.load(Ordering::Relaxed) || va >= hi) {
        return;
    }
    let span = (len as usize).max(SYS_PAGE).min(256 << 20);
    let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_mut() else { return };
    if s.observing.is_empty() || s.max_pool_len == 0 {
        return;
    }
    let end = va.saturating_add(span);
    for (&b_va, b) in s.observing.range_mut(..end).rev() {
        if va.saturating_sub(b_va) >= s.max_pool_len {
            break;
        }
        if b_va.saturating_add(b.width) <= va {
            continue;
        }
        b.gpu_written = true;
    }
}

/// Called from `gfx::resource_map` before mapping a buffer resource at `va`.
/// Lock-free fast-reject outside O3-tracked regions (`is_tracked_range`), and shared `O3.read()`
/// on the common path so concurrent `Map` calls never serialize on a global write lock.
pub fn note_map_begin(va: u64, has_read_range: bool) -> MapAction {
    if !is_tracked_range(va) {
        return MapAction::Passthrough;
    }
    let va = va as usize;
    enum MapLookup {
        Moved,
        Wait(Arc<DemoteWaiter>),
        MarkObsRead,
        Passthrough,
    }
    let lookup = {
        let g = O3.read().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_ref() else { return MapAction::Passthrough };
        if let Some((_, _, w)) = s.demoting.get(&va) {
            MapLookup::Wait(w.clone())
        } else if s.moved.contains_key(&va) {
            MapLookup::Moved
        } else if has_read_range && s.observing.contains_key(&va) {
            MapLookup::MarkObsRead
        } else {
            MapLookup::Passthrough
        }
    };
    match lookup {
        MapLookup::Passthrough => MapAction::Passthrough,
        MapLookup::Wait(w) => {
            DEMOTE_WAIT_HITS.hit();
            w.wait();
            MapAction::DemotedToPc
        }
        MapLookup::MarkObsRead => {
            // Cold startup-only path: exclude buffers mapped with read intent from O3c promotion.
            let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
            if let Some(obs) = g.as_mut().and_then(|s| s.observing.get_mut(&va)) {
                obs.reads = obs.reads.saturating_add(1);
            }
            MapAction::Passthrough
        }
        // O3b / O3c `DEFAULT` card buffers already guard 100% of `[va, va + width)` with
        // `PAGE_NOACCESS`: return the title VA without eagerly demoting so pointer-query `Map()`
        // calls that never touch a byte stay on the card with 0 demotions, while any actual CPU
        // read or write through the mapped pointer traps immediately in `o3_veh` and demotes.
        MapLookup::Moved => MapAction::UseGuardedVa,
    }
}

/// Called from `gfx::resource_unmap` when unmapping a buffer resource at `va`.
/// Returns `true` if `va` is currently O3-managed on a card heap (so `gfx` must NOT call
/// D3D12 `Unmap` on the underlying `DEFAULT` resource).
/// Lock-free fast-reject outside tracked regions and shared `O3.read()` inside.
pub fn note_map_end(va: u64) -> bool {
    if !is_tracked_range(va) {
        return false;
    }
    let va = va as usize;
    let g = O3.read().unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .is_some_and(|s| s.moved.contains_key(&va) || s.demoting.contains_key(&va))
}

/// Disarm and retire any O3 tracking for the buffer released at `va` (`resources::resource_released`).
/// Returns `true` if `va` was currently moved onto a card heap by O3 (so the caller clears its
/// registered home too).
pub(crate) fn buffer_released(va: usize) -> bool {
    if !any_on() || !range_overlaps_tracked(va, va.saturating_add(1)) {
        return false;
    }
    // Always restore PAGE_READWRITE BEFORE removing `s.pages` while holding `O3.write()` so no
    // concurrent thread can fault on a PAGE_NOACCESS / PAGE_READONLY page missing from `s.pages`.
    let (was_moved, siblings_to_demote): (bool, Vec<usize>) = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return false };
        if let Some(w) = s.pool_live.remove(&va) {
            if PROMOTING_PAGES.load(Ordering::Acquire) > 0 {
                if let Some((c_lo, c_hi)) = s.promoting_chain {
                    let p_lo = (va & !(SYS_PAGE - 1)).max(c_lo);
                    let p_hi = va.saturating_add(w).next_multiple_of(SYS_PAGE).min(c_hi);
                    let mut promo_removed = 0usize;
                    for p in (p_lo..p_hi).step_by(SYS_PAGE) {
                        if s.pages.get(&p).is_some_and(|e| e.va == va && e.mode == PageMode::Promoting) {
                            let mut old = PAGE_PROTECTION_FLAGS(0);
                            let _ = unsafe { VirtualProtect(p as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
                            s.pages.remove(&p);
                            promo_removed += 1;
                        }
                    }
                    if promo_removed > 0 {
                        s.promoting_aborted.insert(va);
                        PROMOTING_PAGES.fetch_sub(promo_removed, Ordering::AcqRel);
                        GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                    }
                }
            }
        }
        let mut siblings = Vec::new();
        let mut was_moved = false;
        if let Some(obs) = s.observing.remove(&va) {
            if obs.guard_hi > obs.guard_lo {
                unprotect_chunks(obs.guard_lo, obs.guard_hi);
                remove_pages_locked(s, obs.guard_lo, obs.guard_hi, va);
            }
        }
        if let Some(m) = s.moved.remove(&va) {
            was_moved = true;
            unprotect_chunks(m.guard_lo, m.guard_hi);
            remove_pages_locked(s, m.guard_lo, m.guard_hi, va);
            // If this buffer was part of a multi-buffer 0-gap chain, any remaining sibling that
            // shared an unaligned 4 KiB boundary page must be demoted cleanly so its boundary
            // page cannot be left unguarded after this range is reused.
            if m.chain_id != 0 {
                for (&other_va, other) in &s.moved {
                    if other.chain_id == m.chain_id {
                        siblings.push(other_va);
                    }
                }
            }
        }
        (was_moved, siblings)
    };
    let had_siblings = !siblings_to_demote.is_empty();
    for sib in siblings_to_demote {
        demote_va(sib, 0, false, 0, "chain-sibling-released", false);
    }
    if was_moved || had_siblings {
        publish_gauges();
    }
    was_moved
}

/// Disarm any O3 guards overlapping a freed or unmapped range `[addr, addr + len)`.
pub(crate) fn range_freed(addr: usize, len: usize) {
    if !any_on() || len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    if !range_overlaps_tracked(addr, end) {
        return;
    }
    let moved_changed = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return };

        let pkeys: Vec<usize> = s.pool_live.range(..end).filter(|(&k, &w)| k.saturating_add(w) > addr).map(|(&k, _)| k).collect();
        for k in pkeys {
            s.pool_live.remove(&k);
        }

        if PROMOTING_PAGES.load(Ordering::Acquire) > 0 {
            if let Some((c_lo, c_hi)) = s.promoting_chain {
                let ov_lo = (addr & !(SYS_PAGE - 1)).max(c_lo);
                let ov_hi = end.next_multiple_of(SYS_PAGE).min(c_hi);
                let mut promo_removed = 0usize;
                for p in (ov_lo..ov_hi).step_by(SYS_PAGE) {
                    if let Some(gp) = s.pages.get(&p).copied() {
                        if gp.mode == PageMode::Promoting {
                            let mut old = PAGE_PROTECTION_FLAGS(0);
                            let _ = unsafe { VirtualProtect(p as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
                            s.pages.remove(&p);
                            s.promoting_aborted.insert(gp.va);
                            promo_removed += 1;
                        }
                    }
                }
                if promo_removed > 0 {
                    PROMOTING_PAGES.fetch_sub(promo_removed, Ordering::AcqRel);
                    GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                }
            }
        }

        let okeys: Vec<usize> = s.observing.range(..end).filter(|(&k, b)| k.saturating_add(b.width) > addr).map(|(&k, _)| k).collect();
        for k in okeys {
            if let Some(obs) = s.observing.remove(&k) {
                if obs.guard_hi > obs.guard_lo {
                    unprotect_chunks(obs.guard_lo, obs.guard_hi);
                    remove_pages_locked(s, obs.guard_lo, obs.guard_hi, k);
                }
            }
        }

        let mkeys: Vec<usize> = s.moved.range(..end).filter(|(&k, m)| k.saturating_add(m.width) > addr).map(|(&k, _)| k).collect();
        let moved_changed = !mkeys.is_empty();
        for k in mkeys {
            if let Some(m) = s.moved.remove(&k) {
                unprotect_chunks(m.guard_lo, m.guard_hi);
                remove_pages_locked(s, m.guard_lo, m.guard_hi, k);
            }
        }
        moved_changed
    };
    if moved_changed {
        publish_gauges();
    }
}

/// Handle `MapEvent::Unmapped` (disarms any O3b/O3c guard under unmapped pages; lock-free skip
/// for streaming windows and every region outside O3's tracked bounds).
pub(crate) fn on_map_events(ev: &[crate::MapEvent]) {
    if !any_on() || ev.is_empty() {
        return;
    }
    for e in ev {
        if let crate::MapEvent::Unmapped { va, len } = *e {
            if len != 0 && range_overlaps_tracked(va, va.saturating_add(len)) {
                range_freed(va, len);
            }
        }
    }
}

/// Execute a synchronous, concurrency-safe demotion of moved buffer `va` back to PC memory.
///
/// Order of operations guarantees zero race window:
/// 1. Atomically transition `moved -> demoting` and register a `DemoteWaiter` (while `[guard_lo,
///    guard_hi)` stays `PAGE_NOACCESS`).
/// 2. Outside all locks, call `cb.demote_to_pc(va, width, wc_ptr, &restore_pc)` which waits for
///    all GPU queues, reads back GPU bytes into a heap buffer, calls `restore_pc(&bytes)` to
///    `VirtualProtect(PAGE_READWRITE)` + `memcpy` into `va`, and then clears the card home,
///    swaps the resource wrapper, and remakes all live buffer views!
/// 3. Clear `demoting`, wake any concurrent faulting threads, log the finding, and record the
///    standing `ownership::note_demotion()` metric.
fn demote_va(va: usize, fault_off: usize, is_write: bool, rip: usize, reason: &str, count_fault: bool) -> bool {
    enum Step {
        NotMoved,
        Wait(Arc<DemoteWaiter>),
        Own {
            va: usize,
            width: usize,
            guard_lo: usize,
            guard_hi: usize,
            kind: MoveKind,
            waiter: Arc<DemoteWaiter>,
            siblings: Vec<usize>,
        },
    }

    let step = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return false };
        if let Some((_, _, waiter)) = s.demoting.get(&va) {
            Step::Wait(waiter.clone())
        } else if let Some(m) = s.moved.remove(&va) {
            remove_pages_locked(s, m.guard_lo, m.guard_hi, va);
            s.demoted.insert(va);
            let waiter = DemoteWaiter::new();
            s.demoting.insert(va, (m.guard_lo, m.guard_hi, waiter.clone()));
            let siblings: Vec<usize> = if m.chain_id != 0 {
                s.moved.iter().filter(|(_, o)| o.chain_id == m.chain_id).map(|(&k, _)| k).collect()
            } else {
                Vec::new()
            };
            Step::Own {
                va: m.va,
                width: m.width,
                guard_lo: m.guard_lo,
                guard_hi: m.guard_hi,
                kind: m.kind,
                waiter,
                siblings,
            }
        } else {
            Step::NotMoved
        }
    };

    match step {
        Step::NotMoved => false,
        Step::Wait(w) => {
            DEMOTE_WAIT_HITS.hit();
            w.wait();
            true
        }
        Step::Own { va, width, guard_lo, guard_hi, kind, waiter, siblings } => {
            let restored = AtomicBool::new(false);
            let restore_pc = |bytes: &[u8]| {
                unprotect_chunks(guard_lo, guard_hi);
                let n = bytes.len().min(width);
                if n > 0 {
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, n) };
                }
                restored.store(true, Ordering::Release);
            };

            let cb = *CALLBACKS.read().unwrap_or_else(|e| e.into_inner());
            let res = match cb {
                Some(cb) => (cb.demote_to_pc)(va, width, &restore_pc),
                None => {
                    // Unit tests without a live gfx callback still restore PC access cleanly.
                    unprotect_chunks(guard_lo, guard_hi);
                    crate::homes::clear_home_at(va);
                    restored.store(true, Ordering::Release);
                    Ok(())
                }
            };
            if !restored.load(Ordering::Acquire) {
                unprotect_chunks(guard_lo, guard_hi);
            }

            {
                let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = g.as_mut() {
                    s.demoting.remove(&va);
                }
            }
            waiter.finish();

            if count_fault {
                DEMOTED_BY_FAULT.hit();
            }
            crate::ownership::note_demotion();
            crate::ownership::note_demoted_location(va, width);
            publish_gauges();

            let src_name = if rip != 0 {
                ["game", "ours", "other"][crate::watch::source(rip) as usize]
            } else {
                "api"
            };
            let place = if rip != 0 { host::place(rip) } else { reason.to_string() };
            match res {
                Ok(()) => host::log!(
                    "mem o3: DEMOTED {} buffer at {va:#x} ({} KiB) back to PC memory on {} +off {fault_off:#x} by {place} ({src_name}, {reason})",
                    kind.as_str(),
                    width >> 10,
                    if is_write { "W" } else { "R" }
                ),
                Err(e) => {
                    host::log!(
                        "mem o3: FATAL demotion readback failed for {} buffer at {va:#x} ({} KiB) on {} +off {fault_off:#x} by {place} ({src_name}, {reason}): {e}",
                        kind.as_str(),
                        width >> 10,
                        if is_write { "W" } else { "R" }
                    );
                    host::stop!(
                        "mem o3: GPU fence or readback failed during fault-driven demotion (cannot guarantee exact PC bytes)",
                        ()
                    );
                }
            }

            // Demote any multi-buffer chain sibling that shared a 4 KiB boundary page.
            for sib in siblings {
                demote_va(sib, 0, false, 0, "chain-sibling-demoted", false);
            }
            true
        }
    }
}

unsafe extern "system" fn o3_veh(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0)
        || r.NumberParameters < 2
        || r.ExceptionInformation[0] > 1
    {
        return 0;
    }
    let is_write = r.ExceptionInformation[0] == 1;
    let at = r.ExceptionInformation[1];
    // Fast-reject non-O3 faults (such as bufguard/census/streaming VEH) without locking `O3`.
    // Never skip `s.pages` on `GUARDED_PAGES == 0` when `at` falls in a tracked O3 range: a
    // concurrent `arm_pool_observers` / `register_moved_area` / `promote_pool_chain` may have
    // just called `VirtualProtect` under `O3.write()` before publishing `GUARDED_PAGES`, or a
    // concurrent `demote_va` / `buffer_released` may be in flight.
    if GUARDED_PAGES.load(Ordering::Acquire) == 0 && !range_overlaps_tracked(at, at.saturating_add(1)) {
        return 0;
    }
    let page = at & !(SYS_PAGE - 1);
    let rip = r.ExceptionAddress as usize;

    enum Action {
        NotOurs,
        Wait(Arc<DemoteWaiter>),
        Demote(usize, usize),
        Retry,
    }

    let action = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return 0 };
        if let Some(gp) = s.pages.get_mut(&page) {
            let va = gp.va;
            match gp.mode {
                PageMode::Moved => Action::Demote(va, at.saturating_sub(va)),
                PageMode::Promoting => {
                    if is_write {
                        // Concurrent CPU write during Stage 1 `PAGE_READONLY` upload:
                        // restore PAGE_READWRITE, abort promotion for this VA, permanently exclude
                        // it, and let the writer complete cleanly with zero lost bytes.
                        let mut old = PAGE_PROTECTION_FLAGS(0);
                        if unsafe { VirtualProtect(page as _, SYS_PAGE, PAGE_READWRITE, &mut old) }.is_ok() {
                            s.pages.remove(&page);
                            s.promoting_aborted.insert(va);
                            s.demoted.insert(va);
                            PROMOTING_PAGES.fetch_sub(1, Ordering::AcqRel);
                            GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                            Action::Retry
                        } else {
                            PROTECT_FAILED.hit();
                            Action::NotOurs
                        }
                    } else {
                        // Stale TLB read fault racing NOACCESS -> READONLY: page is already RO.
                        Action::Retry
                    }
                }
                PageMode::Observing { held } => {
                    // Upgrade PTE protection atomically while holding `O3.write()` so concurrent
                    // faulting threads on the same page can neither observe a stale PAGE_NOACCESS
                    // PTE nor downgrade PAGE_READWRITE back to PAGE_READONLY.
                    let next = match (held, is_write) {
                        (OBS_NOACCESS, false) => Some((PAGE_READONLY, OBS_READONLY)),
                        (OBS_NOACCESS | OBS_READONLY, true) => Some((PAGE_READWRITE, OBS_OPEN)),
                        _ => None,
                    };
                    match next {
                        Some((prot, new_held)) => {
                            let mut old = PAGE_PROTECTION_FLAGS(0);
                            if unsafe { VirtualProtect(page as _, SYS_PAGE, prot, &mut old) }.is_ok() {
                                gp.mode = PageMode::Observing { held: new_held };
                                if let Some(obs) = s.observing.get_mut(&va) {
                                    if is_write {
                                        obs.writes = obs.writes.saturating_add(1);
                                    } else {
                                        obs.reads = obs.reads.saturating_add(1);
                                    }
                                }
                                Action::Retry
                            } else {
                                PROTECT_FAILED.hit();
                                Action::NotOurs
                            }
                        }
                        None => Action::Retry,
                    }
                }
            }
        } else if let Some((_, _, w)) = s.demoting.values().find(|&&(lo, hi, _)| at >= lo && at < hi) {
            Action::Wait(w.clone())
        } else {
            // If another thread just finished disarming this page (Observing -> RW on release)
            // after our fault occurred, the PTE is already accessible and we can retry cleanly.
            let (committed, now) = page_protection(page);
            if committed && (now == PAGE_READWRITE || (!is_write && now == PAGE_READONLY)) && range_overlaps_tracked(at, at.saturating_add(1)) {
                Action::Retry
            } else {
                Action::NotOurs
            }
        }
    };

    match action {
        Action::NotOurs => 0,
        Action::Retry => -1,
        Action::Wait(w) => {
            DEMOTE_WAIT_HITS.hit();
            w.wait();
            -1
        }
        Action::Demote(va, off) => {
            if demote_va(va, off, is_write, rip, "veh-fault", true) {
                -1
            } else {
                // Another thread just finished demoting it — verify page is now accessible.
                let (committed, now) = page_protection(page);
                if committed && (now == PAGE_READWRITE || (!is_write && now == PAGE_READONLY)) {
                    -1
                } else {
                    0
                }
            }
        }
    }
}

/// Compute the exclusive 4 KiB interior `[lo, hi)` of `va..va+width` against all other live
/// `write-only pool` buffers in `s.pool_live`.
fn exclusive_pool_interior(s: &O3State, va: usize, width: usize) -> Option<(usize, usize)> {
    let mut lo = va.next_multiple_of(SYS_PAGE);
    let mut hi = va.saturating_add(width) & !(SYS_PAGE - 1);
    if hi <= lo {
        return None;
    }
    for (&o_va, &o_len) in s.pool_live.range(..hi).rev() {
        if o_va == va {
            continue;
        }
        if lo.saturating_sub(o_va) >= s.max_pool_len {
            break;
        }
        let o_lo = o_va & !(SYS_PAGE - 1);
        let o_hi = o_va.saturating_add(o_len).next_multiple_of(SYS_PAGE);
        if o_hi <= lo || o_lo >= hi {
            continue;
        }
        if o_lo <= lo && o_hi >= hi {
            return None;
        }
        if o_lo <= lo {
            lo = o_hi.min(hi);
        } else if o_hi >= hi {
            hi = o_lo.max(lo);
        } else {
            // Another buffer sits strictly inside `[lo, hi)`.
            return None;
        }
    }
    (hi > lo).then_some((lo, hi))
}

/// Arm lightweight startup observation guards on `Observing` `write-only pool` buffers (when
/// `bufguard` is not already watching them).
fn arm_pool_observers(require_opened: bool) {
    if crate::bufguard::on() {
        return;
    }
    let to_arm: Vec<usize> = {
        let g = O3.read().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_ref() else { return };
        s.observing
            .values()
            .filter(|b| !b.armed && b.reads == 0 && b.writes == 0)
            .map(|b| b.va)
            .collect()
    };
    if to_arm.is_empty() {
        return;
    }
    install_veh();
    for va in to_arm {
        if require_opened && !crate::homes::is_opened(va) {
            continue;
        }
        // Re-validate live exclusivity and execute `VirtualProtect(PAGE_NOACCESS)` + `s.pages`
        // insertion atomically under `O3.write()` so `buffer_released` or `pool_buffer_made` can
        // never race between registering `s.pages` and changing PTE protections.
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return };
        let Some(width) = s
            .observing
            .get(&va)
            .filter(|obs| !obs.armed && obs.reads == 0 && obs.writes == 0)
            .map(|obs| obs.width)
        else {
            continue;
        };
        // A chain being promoted stays in `observing`, unarmed, from the read-only arming until
        // its commit or abort, and its pages are in the promoting state: the copying thread reads
        // them, and a read fault on such a page is retried as it stands. Arming it here would
        // make those pages no-access under that state, and the copy would fault for ever.
        if s.promoting_chain.is_some_and(|(c_lo, c_hi)| va < c_hi && va.saturating_add(width) > c_lo) {
            continue;
        }
        let Some((lo, hi)) = exclusive_pool_interior(s, va, width) else {
            continue;
        };
        let armed_ranges = protect_chunks(lo, hi, PAGE_NOACCESS);
        let armed_bytes: usize = armed_ranges.iter().map(|&(a, b)| b - a).sum();
        if armed_bytes == 0 {
            continue;
        }
        for &(a, b) in &armed_ranges {
            for p in (a..b).step_by(SYS_PAGE) {
                s.pages.entry(p).or_insert(GuardPage { va, mode: PageMode::Observing { held: OBS_NOACCESS } });
            }
        }
        if let Some(obs) = s.observing.get_mut(&va) {
            obs.guard_lo = lo;
            obs.guard_hi = hi;
            obs.armed = true;
        }
        GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
    }
}

/// Group sorted untouched GPU-written buffers `(va, width, uav)` into minimal 0-gap contiguous
/// chains whose combined `[chain_lo, chain_hi)` is exact 4 KiB-aligned at BOTH ends and overlaps
/// no non-chain live pool buffer. Cutting at every internal 4 KiB boundary ensures a standalone
/// 4K-aligned buffer is never dropped because of an adjacent unaligned neighbor and minimizes
/// sibling blast radius on release or demotion.
pub(crate) fn exact_4k_chains(
    candidates: &[(usize, usize, bool)],
    all_live: &BTreeMap<usize, usize>,
) -> Vec<Vec<(usize, usize, bool)>> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut sorted = candidates.to_vec();
    sorted.sort_unstable_by_key(|&(va, _, _)| va);

    let mut out = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && sorted[j - 1].0.saturating_add(sorted[j - 1].1) == sorted[j].0 {
            j += 1;
        }
        let mut k = i;
        while k < j {
            if sorted[k].0 % SYS_PAGE != 0 {
                k += 1;
                continue;
            }
            let mut end_idx = k;
            let mut found = None;
            while end_idx < j {
                let hi = sorted[end_idx].0.saturating_add(sorted[end_idx].1);
                if hi % SYS_PAGE == 0 && hi > sorted[k].0 {
                    found = Some(end_idx + 1);
                    break;
                }
                end_idx += 1;
            }
            if let Some(next_k) = found {
                let chain = &sorted[k..next_k];
                let lo = chain[0].0;
                let hi = chain[chain.len() - 1].0.saturating_add(chain[chain.len() - 1].1);
                let chain_set: HashSet<usize> = chain.iter().map(|&(va, _, _)| va).collect();
                let clean = all_live.range(..hi).all(|(&o_va, &o_len)| {
                    chain_set.contains(&o_va) || o_va.saturating_add(o_len) <= lo || o_va >= hi
                });
                if clean {
                    out.push(chain.to_vec());
                }
                k = next_k;
            } else {
                break;
            }
        }
        i = j;
    }
    // Promote largest chains first so big buffers win VRAM headroom first.
    out.sort_unstable_by_key(|c| std::cmp::Reverse(c.iter().map(|x| x.1).sum::<usize>()));
    out
}

/// Diagnostic audit of live `write-only pool` O3c candidates and skip reasons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PoolAudit {
    pub live_pool_count: usize,
    pub live_pool_bytes: u64,
    pub small_count: usize,
    pub small_bytes: u64,
    pub static_clean_count: usize,
    pub static_clean_bytes: u64,
    pub static_clean_4k_count: usize,
    pub static_clean_4k_bytes: u64,
    pub gpu_written_clean_count: usize,
    pub gpu_written_clean_bytes: u64,
    pub gpu_written_non4k_count: usize,
    pub gpu_written_non4k_bytes: u64,
    pub cpu_read_count: usize,
    pub cpu_read_bytes: u64,
    pub cpu_write_only_count: usize,
    pub cpu_write_only_bytes: u64,
    pub unarmed_count: usize,
    pub unarmed_bytes: u64,
}

fn audit_pool_snapshot(
    obs: &[(usize, usize, bool, bool, bool, u64, u64)],
    live: &BTreeMap<usize, usize>,
    bg_on: bool,
) -> PoolAudit {
    let mut a = PoolAudit::default();
    for &w in live.values() {
        a.live_pool_count += 1;
        a.live_pool_bytes += w as u64;
        if w < MIN_POOL_BYTES {
            a.small_count += 1;
            a.small_bytes += w as u64;
        }
    }
    let mut static_cands: Vec<(usize, usize, bool)> = Vec::new();
    let mut gpu_cands: Vec<(usize, usize, bool)> = Vec::new();
    for &(va, width, uav, gpu_written, armed, reads, writes) in obs {
        let (bg_r, bg_w, bg_watched) = if bg_on {
            match crate::bufguard::observed_stats(va) {
                Some((r, w)) => (r, w, true),
                None => (0, 0, false),
            }
        } else {
            (0, 0, false)
        };
        let watched = armed || bg_watched;
        let total_r = reads.saturating_add(bg_r);
        let total_w = writes.saturating_add(bg_w);
        if total_r > 0 {
            a.cpu_read_count += 1;
            a.cpu_read_bytes += width as u64;
        } else if total_w > 0 {
            a.cpu_write_only_count += 1;
            a.cpu_write_only_bytes += width as u64;
        } else if !watched {
            a.unarmed_count += 1;
            a.unarmed_bytes += width as u64;
        } else if gpu_written {
            a.gpu_written_clean_count += 1;
            a.gpu_written_clean_bytes += width as u64;
            gpu_cands.push((va, width, uav));
        } else {
            a.static_clean_count += 1;
            a.static_clean_bytes += width as u64;
            static_cands.push((va, width, uav));
        }
    }
    if !static_cands.is_empty() {
        let chains = exact_4k_chains(&static_cands, live);
        for c in &chains {
            for &(_, w, _) in c {
                a.static_clean_4k_count += 1;
                a.static_clean_4k_bytes += w as u64;
            }
        }
    }
    if !gpu_cands.is_empty() {
        let chains = exact_4k_chains(&gpu_cands, live);
        let mut ok_cnt = 0usize;
        let mut ok_bytes = 0u64;
        for c in &chains {
            for &(_, w, _) in c {
                ok_cnt += 1;
                ok_bytes += w as u64;
            }
        }
        a.gpu_written_non4k_count = a.gpu_written_clean_count.saturating_sub(ok_cnt);
        a.gpu_written_non4k_bytes = a.gpu_written_clean_bytes.saturating_sub(ok_bytes);
    }
    a
}

/// Take a lock-light snapshot of `O3State` and compute [`PoolAudit`] outside `O3` (so `O3` stays a
/// strict leaf lock and never nests `bufguard` or logging).
pub(crate) fn snapshot_pool_audit() -> Option<PoolAudit> {
    let bg_on = crate::bufguard::on();
    let (obs, live) = {
        let g = O3.try_read().ok()?;
        let s = g.as_ref()?;
        let obs: Vec<(usize, usize, bool, bool, bool, u64, u64)> = s
            .observing
            .values()
            .filter(|b| !s.demoted.contains(&b.va) && !s.moved.contains_key(&b.va))
            .map(|b| (b.va, b.width, b.uav, b.gpu_written, b.armed, b.reads, b.writes))
            .collect();
        (obs, s.pool_live.clone())
    };
    Some(audit_pool_snapshot(&obs, &live, bg_on))
}

fn log_pool_audit(tag: &str, a: &PoolAudit) {
    host::log!(
        "mem o3c audit ({tag}): live pool {} ({} MB) | <64K {} ({} MB) | static-clean {} ({} MB, exact-4K {} / {} MB) | gpu-clean-rem {} ({} MB, non-4K {} / {} MB) | cpu-read {} ({} MB) | cpu-write-only {} ({} MB) | unarmed {} ({} MB)",
        a.live_pool_count,
        a.live_pool_bytes >> 20,
        a.small_count,
        a.small_bytes >> 20,
        a.static_clean_count,
        a.static_clean_bytes >> 20,
        a.static_clean_4k_count,
        a.static_clean_4k_bytes >> 20,
        a.gpu_written_clean_count,
        a.gpu_written_clean_bytes >> 20,
        a.gpu_written_non4k_count,
        a.gpu_written_non4k_bytes >> 20,
        a.cpu_read_count,
        a.cpu_read_bytes >> 20,
        a.cpu_write_only_count,
        a.cpu_write_only_bytes >> 20,
        a.unarmed_count,
        a.unarmed_bytes >> 20,
    );
}

/// Snapshot eligible `write-only pool` O3c candidates and group them into exact 4 KiB-exclusive
/// 0-gap chains. Also returns the set of candidate VAs that are static read-only (`!gpu_written`,
/// eligible only when `VICTORY_OWNERSHIP_POOL_STATIC=1`). Runs outside `SUBMIT_GATE` and before
/// any GPU queue drain.
fn snapshot_pool_chains(now: Instant, ws: f64) -> (Vec<Vec<(usize, usize, bool)>>, HashSet<usize>) {
    let bg_on = crate::bufguard::on();
    let allow_static = pool_static_on();
    let (pool_cands, static_vas, live_snap): (Vec<(usize, usize, bool)>, HashSet<usize>, BTreeMap<usize, usize>) = {
        let g = O3.read().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_ref() else { return (Vec::new(), HashSet::new()) };
        let mut c_cands = Vec::new();
        let mut s_vas = HashSet::new();
        for b in s.observing.values() {
            if s.demoted.contains(&b.va) || s.moved.contains_key(&b.va) || b.view_pruned {
                continue;
            }
            let age = now.saturating_duration_since(b.created);
            if age < NEW_BUF_SETTLE
                && ws < WORLD_PROMOTE_SETTLE_SECS + 1.0
                && !b.armed
                && !bg_on
            {
                continue;
            }
            let (bg_r, bg_w, bg_watched) = if bg_on {
                match crate::bufguard::observed_stats(b.va) {
                    Some((r, w)) => (r, w, true),
                    None => (0, 0, false),
                }
            } else {
                (0, 0, false)
            };
            let watched = b.armed || bg_watched;
            if !watched {
                continue;
            }
            let total_r = b.reads.saturating_add(bg_r);
            let total_w = b.writes.saturating_add(bg_w);
            if total_r != 0 || total_w != 0 {
                continue;
            }
            if b.gpu_written {
                c_cands.push((b.va, b.width, b.uav));
            } else if allow_static && age >= NEW_BUF_SETTLE {
                c_cands.push((b.va, b.width, b.uav));
                s_vas.insert(b.va);
            }
        }
        (c_cands, s_vas, s.pool_live.clone())
    };
    if pool_cands.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    (exact_4k_chains(&pool_cands, &live_snap), static_vas)
}

/// Whether at least one chain in `chains` fits within the current VRAM headroom reserve.
fn any_chain_fits_headroom(chains: &[Vec<(usize, usize, bool)>]) -> bool {
    if chains.is_empty() {
        return false;
    }
    let Some(headroom) = crate::budget::card_headroom() else {
        return true;
    };
    chains.iter().any(|chain| {
        let bytes: u64 = chain.iter().map(|x| x.1 as u64).sum();
        headroom >= bytes.saturating_add(MIN_VRAM_HEADROOM)
    })
}

/// Periodic background check (called after `world_promoted_once` every `PROMOTE_POLL_EVERY`):
/// returns `true` only if at least one exact-4K chain can actually be promoted (so `Present`
/// should take `SUBMIT_GATE.write()` and run `run_due_promotions`). Otherwise advances
/// `last_promote_poll` and prunes any newly-settled views right on the background thread without
/// stalling `Present` or draining GPU queues.
pub(crate) fn poll_periodic_promotion_work(now: Instant, ws: f64) -> bool {
    let (chains, _) = snapshot_pool_chains(now, ws);
    if any_chain_fits_headroom(&chains) {
        return true;
    }
    let newly_pruned = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let Some(s) = g.as_mut() else { return false };
        s.last_promote_poll = Some(now);
        let mut pruned = false;
        for b in s.observing.values_mut() {
            if !b.view_pruned && now.saturating_duration_since(b.created) >= NEW_BUF_SETTLE {
                b.view_pruned = true;
                pruned = true;
            }
        }
        pruned
    };
    if newly_pruned {
        if let Some(cb) = *CALLBACKS.read().unwrap_or_else(|e| e.into_inner()) {
            (cb.prune_views)();
        }
    }
    false
}

/// Execute one quiescent O3c pool-promotion pass (called from `gfx::o3::on_present_boundary()`
/// while `SUBMIT_GATE.write()` is held so zero GPU command lists can race the upload/swap).
pub fn run_due_promotions() -> usize {
    run_due_promotions_inner(Instant::now(), host::meter::world_secs())
}

/// Core O3c promotion engine (separated from `Present` hook for deterministic unit tests).
///
/// Zero-loss protocol:
/// 1. Compute exact 4 KiB-exclusive chains BEFORE draining any GPU queues (empty polls cost 0).
/// 2. Drain all submitted GPU queues strictly (`cb.wait_submitted_queues`) before touching any chain.
/// 3. Hold `[chain_lo, chain_hi)` at `PAGE_READONLY` (`PageMode::Promoting`) while Stage 1 reads PC
///    bytes into the staged `DEFAULT` card resource — any concurrent CPU write traps in `o3_veh`,
///    restores `PAGE_READWRITE`, records `promoting_aborted`, and lets the write finish cleanly.
/// 4. Atomically verify `!aborted && all_live_still`, arm `PAGE_NOACCESS` (`PageMode::Moved`), and
///    install a `DemoteWaiter` in `s.demoting` under `O3.write()` BEFORE calling `commit_pool_card`,
///    so any CPU touch during home/`Obj`/view commit waits cleanly until commit completes.
pub(crate) fn run_due_promotions_inner(now: Instant, world_secs: Option<f64>) -> usize {
    if !pool_card_on() {
        return 0;
    }
    let Some(ws) = world_secs else {
        return 0;
    };
    if ws < WORLD_PROMOTE_SETTLE_SECS {
        return 0;
    }
    let Some(cb) = *CALLBACKS.read().unwrap_or_else(|e| e.into_inner()) else {
        return 0;
    };

    let should_run = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(O3State::default);
        !s.world_promoted_once
            || s.last_promote_poll.is_none_or(|t| now.saturating_duration_since(t) >= PROMOTE_POLL_EVERY)
    };
    if !should_run {
        return 0;
    }

    let (chains, static_vas) = snapshot_pool_chains(now, ws);
    let mut promoted_c = 0usize;
    let mut promoted_static = 0usize;
    let mut promoted_chains = 0usize;
    let mut spent_vram = 0u64;
    let mut deferred_more = false;

    if any_chain_fits_headroom(&chains) {
        // Strictly drain every submitted GPU queue once before staging any chain (while
        // `SUBMIT_GATE.write()` blocks concurrent submits, no new GPU writes can arrive).
        if let Err(e) = (cb.wait_submitted_queues)() {
            host::log!("mem o3c: skipping promotion pass (GPU queue drain failed: {e})");
            return 0;
        }
        install_veh();
        let pass_t0 = Instant::now();
        #[cfg(test)]
        let test_cap = TEST_MAX_CHAINS_PER_PASS.load(Ordering::Relaxed);

        for (idx, chain) in chains.iter().enumerate() {
            let over_budget = promoted_chains > 0 && {
                let time_hit = pass_t0.elapsed() >= PROMOTE_PRESENT_BUDGET;
                #[cfg(test)]
                let cap_hit = test_cap > 0 && promoted_chains >= test_cap;
                #[cfg(not(test))]
                let cap_hit = false;
                time_hit || cap_hit
            };
            if over_budget {
                let more_fit = match crate::budget::card_headroom() {
                    None => true,
                    Some(headroom) => chains[idx..].iter().any(|rem| {
                        let rb: u64 = rem.iter().map(|x| x.1 as u64).sum();
                        headroom >= spent_vram.saturating_add(rb).saturating_add(MIN_VRAM_HEADROOM)
                    }),
                };
                if more_fit {
                    deferred_more = true;
                    break;
                }
            }

            let chain_bytes: u64 = chain.iter().map(|x| x.1 as u64).sum();
            if let Some(headroom) = crate::budget::card_headroom() {
                if headroom < spent_vram.saturating_add(chain_bytes).saturating_add(MIN_VRAM_HEADROOM) {
                    POOL_CARD_BUDGET_SKIP.hit();
                    continue;
                }
            }
            let chain_id = if chain.len() > 1 {
                NEXT_CHAIN_ID.fetch_add(1, Ordering::Relaxed)
            } else {
                0
            };
            let chain_lo = chain[0].0;
            let chain_hi = chain[chain.len() - 1].0 + chain[chain.len() - 1].1;

            // Phase 1: Atomically switch `[chain_lo, chain_hi)` from `Observing` to
            // `PAGE_READONLY` (`PageMode::Promoting`) under `O3.write()`.
            let armed_ro = {
                let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
                let Some(s) = g.as_mut() else { break };
                let still_eligible = chain.iter().all(|&(va, _, _)| {
                    s.pool_live.contains_key(&va)
                        && !s.demoted.contains(&va)
                        && !s.moved.contains_key(&va)
                        && s.observing.get(&va).is_some_and(|obs| obs.reads == 0 && obs.writes == 0)
                });
                if !still_eligible {
                    false
                } else {
                    for &(va, _, _) in chain {
                        s.promoting_aborted.remove(&va);
                        if let Some(obs) = s.observing.get_mut(&va) {
                            if obs.guard_hi > obs.guard_lo {
                                let (lo, hi) = (obs.guard_lo, obs.guard_hi);
                                obs.guard_lo = 0;
                                obs.guard_hi = 0;
                                obs.armed = false;
                                remove_pages_locked(s, lo, hi, va);
                            }
                        }
                    }
                    let ro_ranges = protect_chunks(chain_lo, chain_hi, PAGE_READONLY);
                    let ok = ro_ranges.iter().map(|&(a, b)| b - a).sum::<usize>() == chain_hi - chain_lo;
                    if ok {
                        let mut promo_added = 0usize;
                        for &(va, width, _) in chain {
                            let p_lo = va & !(SYS_PAGE - 1);
                            let p_hi = va.saturating_add(width).next_multiple_of(SYS_PAGE);
                            for p in (p_lo..p_hi).step_by(SYS_PAGE) {
                                if let std::collections::hash_map::Entry::Vacant(v) = s.pages.entry(p) {
                                    v.insert(GuardPage { va, mode: PageMode::Promoting });
                                    promo_added += 1;
                                }
                            }
                        }
                        s.promoting_chain = Some((chain_lo, chain_hi));
                        if promo_added > 0 {
                            PROMOTING_PAGES.fetch_add(promo_added, Ordering::Release);
                        }
                        GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                        true
                    } else {
                        unprotect_chunks(chain_lo, chain_hi);
                        false
                    }
                }
            };
            if !armed_ro {
                continue;
            }
            for &(va, _, _) in chain {
                crate::bufguard::buffer_released(va);
                crate::bufdetect::buffer_released(va);
            }

            // Phase 2: Allocate `DEFAULT` card resource and upload PC bytes while `[chain_lo,
            // chain_hi)` is `PAGE_READONLY` (reads succeed; any CPU write traps and aborts).
            let mut staged_tokens = Vec::with_capacity(chain.len());
            let mut stage_ok = true;
            for &(va, width, uav) in chain {
                match (cb.stage_pool_card)(va, width, uav) {
                    Ok(tok) => staged_tokens.push(tok),
                    Err(e) => {
                        host::log!("mem o3c: pool buffer at {va:#x} ({} KiB) stayed in PC memory: {e}", width >> 10);
                        stage_ok = false;
                        break;
                    }
                }
            }

            // Phase 3: Atomically verify zero concurrent CPU writes/releases and arm
            // `PAGE_NOACCESS` (`PageMode::Moved`) + commit waiter BEFORE swapping homes/views.
            let commit_waiter: Option<Arc<DemoteWaiter>> = {
                let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
                let Some(s) = g.as_mut() else { break };
                let clean = stage_ok
                    && chain.iter().all(|&(va, _, _)| {
                        s.pool_live.contains_key(&va) && !s.promoting_aborted.contains(&va)
                    });
                let mut armed_commit = None;
                let mut promo_cleared = 0usize;
                if clean {
                    let na_ranges = protect_chunks(chain_lo, chain_hi, PAGE_NOACCESS);
                    let na_ok = na_ranges.iter().map(|&(a, b)| b - a).sum::<usize>() == chain_hi - chain_lo;
                    if na_ok {
                        let waiter = DemoteWaiter::new();
                        for &(va, width, _) in chain {
                            s.observing.remove(&va);
                            s.promoting_aborted.remove(&va);
                            let p_lo = va & !(SYS_PAGE - 1);
                            let p_hi = va.saturating_add(width).next_multiple_of(SYS_PAGE);
                            for p in (p_lo..p_hi).step_by(SYS_PAGE) {
                                let cur = s.pages.get(&p).copied();
                                if cur.is_none_or(|e| e.mode == PageMode::Promoting) {
                                    if cur.is_some_and(|e| e.mode == PageMode::Promoting) {
                                        promo_cleared += 1;
                                    }
                                    s.pages.insert(p, GuardPage { va, mode: PageMode::Moved });
                                }
                            }
                            s.moved.insert(
                                va,
                                MovedBuf {
                                    va,
                                    width,
                                    guard_lo: p_lo,
                                    guard_hi: p_hi,
                                    kind: MoveKind::PoolCard,
                                    chain_id,
                                    is_static: static_vas.contains(&va),
                                },
                            );
                            s.demoting.insert(va, (p_lo, p_hi, waiter.clone()));
                        }
                        GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                        armed_commit = Some(waiter);
                    }
                }
                if armed_commit.is_none() {
                    // Clean abort: restore any remaining `Promoting` pages to `PAGE_READWRITE`
                    // without touching any page already restored by a faulting writer.
                    for p in (chain_lo..chain_hi).step_by(SYS_PAGE) {
                        if s.pages.get(&p).is_some_and(|e| e.mode == PageMode::Promoting) {
                            let mut old = PAGE_PROTECTION_FLAGS(0);
                            let _ = unsafe { VirtualProtect(p as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
                            s.pages.remove(&p);
                            promo_cleared += 1;
                        }
                    }
                    for &(va, _, _) in chain {
                        s.promoting_aborted.remove(&va);
                    }
                    GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
                }
                s.promoting_chain = None;
                if promo_cleared > 0 {
                    PROMOTING_PAGES.fetch_sub(promo_cleared, Ordering::AcqRel);
                }
                armed_commit
            };

            let Some(waiter) = commit_waiter else {
                for tok in staged_tokens {
                    (cb.abort_pool_card)(tok);
                }
                if stage_ok {
                    PROMOTE_ABORTED_WRITE.hit();
                    host::log!(
                        "mem o3c: aborted promotion of {} buffer(s) at {chain_lo:#x} ({} KiB) on concurrent CPU write/release (bytes preserved in PC memory)",
                        chain.len(),
                        chain_bytes >> 10
                    );
                }
                continue;
            };

            // Phase 4: Commit card homes, `Obj` wrappers, and persistent buffer views while any
            // concurrent CPU touch sleeps on `waiter`, then wake waiters and trim 64 KiB pages.
            for tok in staged_tokens {
                (cb.commit_pool_card)(tok);
            }
            {
                let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
                if let Some(s) = g.as_mut() {
                    for &(va, _, _) in chain {
                        s.demoting.remove(&va);
                    }
                }
            }
            waiter.finish();

            trim_64k_range(chain_lo, chain_hi);
            for &(va, _, _) in chain {
                POOL_CARD_PROMOTED.hit();
                if static_vas.contains(&va) {
                    POOL_STATIC_PROMOTED.hit();
                    promoted_static += 1;
                }
                promoted_c += 1;
            }
            promoted_chains += 1;
            spent_vram = spent_vram.saturating_add(chain_bytes);
        }
    }

    if deferred_more {
        // Re-arm `PROMOTE_DUE` immediately so remaining chains promote across the next `Present`
        // boundaries in bounded <= 4 ms slices without stalling a single frame for 100+ ms.
        PROMOTE_DUE.store(true, Ordering::Release);
        if promoted_c > 0 {
            publish_gauges();
            let (a_cnt, a_b, c_cnt, c_b, dem) = live_totals();
            host::log!(
                "mem o3: frame-budgeted promotion slice moved +{promoted_c} pool-card (continuing next present) | live: o3b {a_cnt} ({} MB), o3c {c_cnt} ({} MB) | demotions {dem}",
                a_b >> 20,
                c_b >> 20,
            );
        }
        return promoted_c;
    }

    // Mark world promotion complete and prune unpromoted pool buffers + transient ring slots from
    // `gfx::o3::VIEWS` so world-frame ring copies take zero O3 shard locks.
    let first_world_done = !WORLD_PROMOTED.swap(true, Ordering::Release);
    let mut newly_pruned = first_world_done;
    {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = g.as_mut() {
            s.world_promoted_once = true;
            s.last_promote_poll = Some(now);
            for b in s.observing.values_mut() {
                if !b.view_pruned && now.saturating_duration_since(b.created) >= NEW_BUF_SETTLE {
                    b.view_pruned = true;
                    newly_pruned = true;
                }
            }
        }
    }
    if newly_pruned {
        (cb.prune_views)();
    }

    if promoted_c > 0 {
        publish_gauges();
        let (a_cnt, a_b, c_cnt, c_b, dem) = live_totals();
        host::log!(
            "mem o3: world promotion pass moved +{promoted_c} pool-card (static +{promoted_static}) | live: o3b {a_cnt} ({} MB), o3c {c_cnt} ({} MB) | demotions {dem}",
            a_b >> 20,
            c_b >> 20,
        );
    }
    if first_world_done {
        if let Some(audit) = snapshot_pool_audit() {
            log_pool_audit("world-entry", &audit);
        }
    }
    promoted_c
}

/// Opt-in live fault-driven demotion self-test (`VICTORY_OWNERSHIP_TEST_DEMOTE=1`, default off):
/// called once at a quiescent `Present` boundary outside all locks to trigger one real CPU read
/// fault on a live promoted O3c (or O3b) buffer and verify the full VEH -> queue drain -> GPU
/// readback -> `PAGE_READWRITE` restore -> home/`Obj`/view revert path live in world play.
pub fn run_live_test_demotion() {
    if !test_demote_on() || TEST_DEMOTE_DONE.swap(true, Ordering::AcqRel) {
        return;
    }
    let target: Option<(usize, usize, MoveKind)> = {
        let g = O3.read().unwrap_or_else(|e| e.into_inner());
        g.as_ref().and_then(|s| {
            s.moved
                .values()
                .find(|m| m.kind == MoveKind::PoolCard)
                .or_else(|| s.moved.values().next())
                .map(|m| (m.va, m.width, m.kind))
        })
    };
    let Some((va, width, kind)) = target else {
        host::log!("mem o3: VICTORY_OWNERSHIP_TEST_DEMOTE=1 skipped (no live moved O3 buffers)");
        return;
    };
    host::log!(
        "mem o3: VICTORY_OWNERSHIP_TEST_DEMOTE=1 triggering live VEH read fault at {va:#x} ({} KiB, {})",
        width >> 10,
        kind.as_str()
    );
    let first_byte = unsafe { std::ptr::read_volatile(va as *const u8) };
    host::log!(
        "mem o3: VICTORY_OWNERSHIP_TEST_DEMOTE=1 live VEH demotion completed at {va:#x} (demoted={}, first byte={first_byte:#04x}, demotions={})",
        is_demoted(va),
        crate::ownership::demotions()
    );
}

fn live_totals() -> (usize, u64, usize, u64, u64) {
    let g = O3.read().unwrap_or_else(|e| e.into_inner());
    let (mut ac, mut ab, mut cc, mut cb) = (0usize, 0u64, 0usize, 0u64);
    if let Some(s) = g.as_ref() {
        for m in s.moved.values() {
            match m.kind {
                MoveKind::AreaCard => {
                    ac += 1;
                    ab += m.width as u64;
                }
                MoveKind::PoolCard => {
                    cc += 1;
                    cb += m.width as u64;
                }
            }
        }
    }
    (ac, ab, cc, cb, crate::ownership::demotions())
}

fn publish_gauges() {
    let (_, ab, _, cb, dem) = live_totals();
    if area_card_on() {
        host::meter::gauge("mem: o3b area card buffers MB", (ab >> 20) as f64);
    }
    if pool_card_on() {
        host::meter::gauge("mem: o3c pool card buffers MB", (cb >> 20) as f64);
    }
    host::meter::gauge("mem: ownership demotions", dem as f64);
}

fn write_exit_summary() {
    if !any_on() {
        return;
    }
    let Ok(g) = O3.try_read() else {
        return;
    };
    let (mut ac, mut ab, mut cc, mut cb, mut sc, mut sb, mut dem_set) = (0usize, 0u64, 0usize, 0u64, 0usize, 0u64, 0usize);
    if let Some(s) = g.as_ref() {
        dem_set = s.demoted.len();
        for m in s.moved.values() {
            match m.kind {
                MoveKind::AreaCard => {
                    ac += 1;
                    ab += m.width as u64;
                }
                MoveKind::PoolCard => {
                    cc += 1;
                    cb += m.width as u64;
                    if m.is_static {
                        sc += 1;
                        sb += m.width as u64;
                    }
                }
            }
        }
    }
    drop(g);
    host::log!(
        "mem o3 summary: live o3b-area-card {ac} ({} MB), o3c-pool-card {cc} ({} MB, static {sc} / {} MB) | demotions {} ({dem_set} unique VAs) | trimmed {} 64K pages ({} MB)",
        ab >> 20,
        cb >> 20,
        sb >> 20,
        crate::ownership::demotions(),
        PAGES_TRIMMED.get(),
        (PAGES_TRIMMED.get() * PAGE as u64) >> 20,
    );
    if pool_card_on() {
        if let Some(audit) = snapshot_pool_audit() {
            log_pool_audit("exit", &audit);
        }
    }
}

/// Start O3 exit reporting and the background observation/scheduling thread (`budget::start`).
/// The background thread arms startup observers and flags `PROMOTE_DUE` / `TEST_DEMOTE_DUE`;
/// actual O3c promotion runs on a quiescent `Present` boundary via `gfx::o3::on_present_boundary`.
pub(crate) fn start() {
    if !any_on() {
        return;
    }
    REGISTER_EXIT.call_once(|| host::on_write(write_exit_summary));
    host::log!(
        "mem o3 active: area_card={}, pool_card={}, pool_static={} (pool_in_pc={}, test_demote={})",
        area_card_on(),
        pool_card_on(),
        pool_static_on(),
        crate::card::in_pc(),
        test_demote_on(),
    );
    if !wants_pool_section_backing() {
        WORLD_PROMOTED.store(true, Ordering::Release);
        if !test_demote_on() {
            return;
        }
    }
    STARTED.call_once(|| {
        std::thread::Builder::new()
            .name("mem o3".into())
            .spawn(move || loop {
                std::thread::sleep(TICK_EVERY);
                if wants_pool_section_backing() {
                    arm_pool_observers(true);
                    if let Some(ws) = host::meter::world_secs() {
                        if ws >= WORLD_PROMOTE_SETTLE_SECS {
                            let now = Instant::now();
                            let (first_pass, periodic_due) = {
                                let g = O3.read().unwrap_or_else(|e| e.into_inner());
                                match g.as_ref() {
                                    None => (true, false),
                                    Some(s) if !s.world_promoted_once => (true, false),
                                    Some(s) => (
                                        false,
                                        s.last_promote_poll
                                            .is_none_or(|t| now.saturating_duration_since(t) >= PROMOTE_POLL_EVERY),
                                    ),
                                }
                            };
                            if first_pass || (periodic_due && poll_periodic_promotion_work(now, ws)) {
                                PROMOTE_DUE.store(true, Ordering::Release);
                            }
                        }
                    }
                }
                if test_demote_on()
                    && !TEST_DEMOTE_DONE.load(Ordering::Acquire)
                    && WORLD_PROMOTED.load(Ordering::Acquire)
                {
                    if let Some(ws) = host::meter::world_secs() {
                        if ws >= WORLD_PROMOTE_SETTLE_SECS + 1.0 {
                            TEST_DEMOTE_DUE.store(true, Ordering::Release);
                        }
                    }
                }
            })
            .expect("the mem o3 thread");
    });
}

#[cfg(test)]
pub(crate) fn set_flags_for_test(bits: u8) -> u8 {
    FLAGS_CACHE.swap(0x80 | (bits & 0x7f), Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) fn restore_flags_for_test(prev: u8) {
    FLAGS_CACHE.store(prev, Ordering::SeqCst);
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    let to_unprotect: Vec<(usize, usize)> = {
        let mut g = O3.write().unwrap_or_else(|e| e.into_inner());
        let mut unp = Vec::new();
        if let Some(s) = g.take() {
            for m in s.moved.values() {
                unp.push((m.guard_lo, m.guard_hi));
            }
            for obs in s.observing.values() {
                if obs.guard_hi > obs.guard_lo {
                    unp.push((obs.guard_lo, obs.guard_hi));
                }
            }
        }
        GUARDED_PAGES.store(0, Ordering::SeqCst);
        PROMOTING_PAGES.store(0, Ordering::SeqCst);
        WORLD_PROMOTED.store(false, Ordering::SeqCst);
        PROMOTE_DUE.store(false, Ordering::SeqCst);
        TEST_DEMOTE_DUE.store(false, Ordering::SeqCst);
        TEST_DEMOTE_DONE.store(false, Ordering::SeqCst);
        unp
    };
    for (lo, hi) in to_unprotect {
        unprotect_chunks(lo, hi);
    }
    *CALLBACKS.write().unwrap_or_else(|e| e.into_inner()) = None;
    TEST_MAX_CHAINS_PER_PASS.store(0, Ordering::SeqCst);
    AREA_LO.store(0, Ordering::SeqCst);
    AREA_HI.store(0, Ordering::SeqCst);
    POOL_LO.store(0, Ordering::SeqCst);
    POOL_HI.store(0, Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE};

    static MOCK_GPU_DATA: Mutex<Option<Vec<u8>>> = Mutex::new(None);
    static MOCK_DEMOTE_CALLS: AtomicU64 = AtomicU64::new(0);
    static MOCK_STAGE_CALLS: AtomicU64 = AtomicU64::new(0);
    static MOCK_COMMIT_CALLS: AtomicU64 = AtomicU64::new(0);
    static MOCK_ABORT_CALLS: AtomicU64 = AtomicU64::new(0);
    static MOCK_WAIT_QUEUES_CALLS: AtomicU64 = AtomicU64::new(0);
    static MOCK_WRITE_DURING_STAGE_VA: AtomicUsize = AtomicUsize::new(0);

    fn mock_stage_card(va: usize, width: usize, _uav: bool) -> Result<usize, String> {
        MOCK_STAGE_CALLS.fetch_add(1, Ordering::SeqCst);
        // Verify Stage 1 can read PC bytes cleanly under `PAGE_READONLY`.
        let _ = unsafe { std::ptr::read_volatile(va as *const u64) };
        // Optionally simulate a racing CPU write mid-upload on a targeted buffer!
        if MOCK_WRITE_DURING_STAGE_VA.load(Ordering::SeqCst) == va && width >= 16 {
            unsafe { std::ptr::write_volatile((va + 8) as *mut u64, 0xFACE_B00C_DEAD_C0DE) };
        }
        Ok(va)
    }

    fn mock_commit_card(_token: usize) {
        MOCK_COMMIT_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    fn mock_abort_card(_token: usize) {
        MOCK_ABORT_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    fn mock_wait_queues() -> Result<(), String> {
        MOCK_WAIT_QUEUES_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn mock_demote(_va: usize, width: usize, restore_pc: &dyn Fn(&[u8])) -> Result<(), String> {
        MOCK_DEMOTE_CALLS.fetch_add(1, Ordering::SeqCst);
        let bytes = MOCK_GPU_DATA.lock().unwrap().clone().unwrap_or_else(|| vec![0xA5u8; width]);
        restore_pc(&bytes);
        Ok(())
    }

    #[test]
    fn o3b_fault_driven_demotion_restores_gpu_bytes_and_excludes_re_move() {
        let _serial = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_AREA_CARD);
        let prev_own = crate::ownership::reset_for_test();
        MOCK_DEMOTE_CALLS.store(0, Ordering::SeqCst);

        let len = 2 * PAGE; // 128 KiB
        let ptr = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let va = ptr as usize;

        // Seed distinct GPU bytes that live on the card and must arrive intact at demotion.
        let mut gpu_bytes = vec![0u8; len];
        gpu_bytes[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        gpu_bytes[PAGE..PAGE + 8].copy_from_slice(&0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes());
        *MOCK_GPU_DATA.lock().unwrap() = Some(gpu_bytes);

        register_callbacks(O3Callbacks {
            stage_pool_card: mock_stage_card,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {},
        });

        assert!(wants_area_card(va, len, true));
        arm_area_card(va as u64, len as u64, len as u64);
        assert!(GUARDED_PAGES.load(Ordering::Acquire) >= len / SYS_PAGE);

        // Concurrent CPU reads on two threads must both see exact GPU-restored bytes with 1 demotion!
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b2 = barrier.clone();
        let t = std::thread::spawn(move || {
            b2.wait();
            unsafe { std::ptr::read_volatile((va + PAGE) as *const u64) }
        });
        barrier.wait();
        let w0 = unsafe { std::ptr::read_volatile(va as *const u64) };
        let w1 = t.join().unwrap();

        assert_eq!(w0, 0x1122_3344_5566_7788, "CPU fault restored exact GPU bytes at offset 0");
        assert_eq!(w1, 0xCAFE_BABE_DEAD_BEEF, "concurrent CPU thread waited cleanly and saw GPU bytes at +64K");
        assert_eq!(MOCK_DEMOTE_CALLS.load(Ordering::SeqCst), 1, "demote callback ran exactly once");
        assert_eq!(crate::ownership::demotions(), 1, "standing demotion counter incremented");
        assert!(is_demoted(va), "VA permanently excluded for rest of run");
        assert!(!wants_area_card(va, len, true), "demoted VA is never moved again");

        unsafe { let _ = VirtualFree(ptr, 0, MEM_RELEASE); }
        reset_for_test();
        crate::ownership::restore_for_test(prev_own);
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3c_observe_readonly_promote_abort_on_concurrent_write_and_demote() {
        let _serial = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        let prev_own = crate::ownership::reset_for_test();
        MOCK_DEMOTE_CALLS.store(0, Ordering::SeqCst);
        MOCK_STAGE_CALLS.store(0, Ordering::SeqCst);
        MOCK_COMMIT_CALLS.store(0, Ordering::SeqCst);
        MOCK_ABORT_CALLS.store(0, Ordering::SeqCst);
        MOCK_WRITE_DURING_STAGE_VA.store(0, Ordering::SeqCst);

        let pool_len = 1 << 20;
        let pool_ptr = unsafe { VirtualAlloc(None, pool_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, pool_len);

        register_callbacks(O3Callbacks {
            stage_pool_card: mock_stage_card,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {},
        });

        // 1) Standalone 4K-aligned untouched GPU-only buffer (64 KiB) -> O3c promoted cleanly.
        let va_c_single = base;
        pool_buffer_made(va_c_single, PAGE, true);

        // 2) Contiguous 0-gap chain of two sub-4K-split GPU-only buffers (>= 64 KiB each)
        //    totaling exact 192 KiB -> O3c promoted cleanly!
        let va_c_chain0 = base + 2 * PAGE;
        let len_c_chain0 = PAGE + 0x400; // ends mid-4K page
        let va_c_chain1 = va_c_chain0 + len_c_chain0;
        let len_c_chain1 = 2 * PAGE - 0x400; // >= 64 KiB, chain ends on exact 4K line!
        pool_buffer_made(va_c_chain0, len_c_chain0, true);
        pool_buffer_made(va_c_chain1, len_c_chain1, true);

        // 3) Unaligned buffer sharing a boundary 4K page with a small neighbor -> NOT O3c eligible!
        let va_c_unaligned = base + 6 * PAGE + 0x400;
        pool_buffer_made(va_c_unaligned, PAGE, true);
        pool_buffer_made(base + 6 * PAGE, 0x400, false);

        // 4) Untouched candidate that suffers a concurrent CPU write DURING Stage 1 READONLY upload:
        //    must abort promotion cleanly with zero lost bytes!
        let va_c_raced = base + 8 * PAGE;
        pool_buffer_made(va_c_raced, PAGE, true);
        MOCK_WRITE_DURING_STAGE_VA.store(va_c_raced, Ordering::SeqCst);

        // 5) Buffer mapped with read-range during startup -> excluded from O3c!
        let va_c_readmapped = base + 10 * PAGE;
        pool_buffer_made(va_c_readmapped, PAGE, true);

        // Arm startup observers (no promotion yet before world entry).
        let t0 = Instant::now();
        arm_pool_observers(false);
        assert_eq!(run_due_promotions_inner(t0, None), 0);

        // Map with read-range excludes `va_c_readmapped`; Map outside tracked range is lock-free passthrough.
        assert_eq!(note_map_begin(0x1000, true), MapAction::Passthrough);
        assert!(!note_map_end(0x1000));
        assert_eq!(note_map_begin(va_c_readmapped as u64, true), MapAction::Passthrough);
        assert!(!note_map_end(va_c_readmapped as u64));

        // Quiescent world-entry promotion:
        let promoted = run_due_promotions_inner(t0 + Duration::from_secs(6), Some(3.0));
        assert_eq!(promoted, 3, "standalone + 2-member chain promoted; raced/unaligned/read-mapped excluded");
        assert_eq!(MOCK_STAGE_CALLS.load(Ordering::SeqCst), 4, "4 buffers entered Stage 1 (3 clean + 1 raced)");
        assert_eq!(MOCK_COMMIT_CALLS.load(Ordering::SeqCst), 3, "only the 3 un-raced buffers committed");
        assert_eq!(MOCK_ABORT_CALLS.load(Ordering::SeqCst), 1, "raced buffer cleanly aborted in Stage 2");
        assert_eq!(PROMOTING_PAGES.load(Ordering::SeqCst), 0, "all Promoting pages cleaned up after commit/abort");

        // Verify the racing CPU write during PAGE_READONLY upload survived intact in PC memory!
        assert!(is_demoted(va_c_raced), "raced buffer permanently excluded after abort");
        assert_eq!(
            unsafe { std::ptr::read_volatile((va_c_raced + 8) as *const u64) },
            0xFACE_B00C_DEAD_C0DE,
            "CPU write during Stage 1 READONLY upload must never be lost"
        );

        // Pointer-query Map() on a promoted O3c buffer returns UseGuardedVa without demoting;
        // actual CPU read through the returned pointer still traps via PAGE_NOACCESS and demotes.
        let mut gpu_bytes = vec![0u8; PAGE];
        gpu_bytes[0..8].copy_from_slice(&0xA5A5_5A5A_CAFE_BABEu64.to_le_bytes());
        *MOCK_GPU_DATA.lock().unwrap() = Some(gpu_bytes);
        assert_eq!(note_map_begin(va_c_single as u64, true), MapAction::UseGuardedVa);
        assert!(note_map_end(va_c_single as u64), "Unmap on moved O3c buffer must suppress D3D12 Unmap");
        assert!(!is_demoted(va_c_single), "pointer-query Map() without dereference must not demote O3c");
        let v_single = unsafe { std::ptr::read_volatile(va_c_single as *const u64) };
        assert_eq!(v_single, 0xA5A5_5A5A_CAFE_BABE, "actual CPU dereference after Map() demotes with GPU bytes");
        assert!(is_demoted(va_c_single));

        // Releasing one member of the 0-gap chain demotes its remaining sibling cleanly!
        let dem_before = crate::ownership::demotions();
        buffer_released(va_c_chain0);
        assert_eq!(crate::ownership::demotions(), dem_before + 1, "releasing chain member demoted its boundary-sharing sibling");
        assert!(is_demoted(va_c_chain1));

        MOCK_WRITE_DURING_STAGE_VA.store(0, Ordering::SeqCst);
        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        crate::ownership::restore_for_test(prev_own);
        restore_flags_for_test(prev);
    }

    #[test]
    fn exact_4k_chains_splits_at_4k_boundaries_around_unaligned_neighbors() {
        let base = 0x1000_0000usize;
        let len_a = 90 * 1024 * 1024; // exact 4K-to-4K standalone buffer
        let va_a = base;
        let va_b = va_a + len_a; // 0-gap after A, ends off 4K
        let len_b = 12 * 1024 * 1024 + 0x280;
        let va_c = va_b + len_b; // starts off 4K, ends on 4K -> pairs with B
        let len_c = 128 * 1024 - 0x280;
        let va_d = va_c + len_c; // exact 4K-to-4K standalone buffer after chain B+C
        let len_d = 64 * 1024;
        let va_e = va_d + len_d; // 0-gap after D, ends off 4K with no partner -> dropped
        let len_e = 64 * 1024 + 0x200;

        let cands = vec![
            (va_a, len_a, true),
            (va_b, len_b, true),
            (va_c, len_c, true),
            (va_d, len_d, true),
            (va_e, len_e, true),
        ];
        let mut live = BTreeMap::new();
        for &(va, l, _) in &cands {
            live.insert(va, l);
        }
        let chains = exact_4k_chains(&cands, &live);
        assert_eq!(chains.len(), 3, "A standalone, B+C minimal chain, D standalone; E dropped");
        assert_eq!(chains[0], vec![(va_a, len_a, true)]);
        assert_eq!(chains[1], vec![(va_b, len_b, true), (va_c, len_c, true)]);
        assert_eq!(chains[2], vec![(va_d, len_d, true)]);
    }

    /// Concurrency regression test for the exact `arm_pool_observers` / `buffer_released` /
    /// multi-thread `o3_veh` `Observing` upgrade race: 4 reader/writer threads hammer a pool of
    /// 16 buffers while 2 control threads repeatedly arm observers and release/recreate buffers.
    /// Must complete with zero unhandled access violations and leave all pages PAGE_READWRITE.
    #[test]
    fn o3_concurrent_observe_arm_fault_and_release_never_crashes() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        reset_for_test();

        const BUFS: usize = 16;
        let total = BUFS * PAGE;
        let pool_ptr = unsafe { VirtualAlloc(None, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, total);

        for i in 0..BUFS {
            pool_buffer_made(base + i * PAGE, PAGE, true);
        }

        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            // 4 threads concurrently reading & writing across all 16 buffers while guards arm/disarm.
            for tid in 0..4usize {
                s.spawn(move || {
                    let mut x = (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    for iter in 0..2000usize {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let b = (x as usize >> 32) % BUFS;
                        let off = ((x as usize >> 16) % (PAGE / 8)) * 8;
                        let p = (base + b * PAGE + off) as *mut u64;
                        if iter % 3 == 0 {
                            let _ = unsafe { std::ptr::read_volatile(p) };
                        } else {
                            unsafe { std::ptr::write_volatile(p, x) };
                        }
                    }
                });
            }
            // Control thread 1: repeatedly arm pool observers.
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    arm_pool_observers(false);
                }
            });
            // Control thread 2: repeatedly release and recreate buffers.
            s.spawn(|| {
                for round in 0..200usize {
                    let b = round % BUFS;
                    let va = base + b * PAGE;
                    buffer_released(va);
                    pool_buffer_made(va, PAGE, true);
                }
                stop.store(true, Ordering::Relaxed);
            });
        });

        for i in 0..BUFS {
            buffer_released(base + i * PAGE);
        }
        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3_skip_ring_views_immediate_for_area_only_and_after_promote_for_pool() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_AREA_CARD);
        assert!(
            skip_ring_views(),
            "O3b-only never runs mid-flight promotion and must skip transient ring view tracking immediately"
        );
        let _ = set_flags_for_test(BIT_AREA_CARD | BIT_POOL_CARD);
        assert!(
            !skip_ring_views(),
            "O3c tracks ring views during startup until world-entry promotion finishes"
        );
        WORLD_PROMOTED.store(true, Ordering::Release);
        assert!(
            skip_ring_views(),
            "O3c must skip transient ring view tracking once world-entry promotion finishes"
        );
        reset_for_test();
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3_range_freed_skips_untracked_and_never_scans_moved_pages() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_AREA_CARD | BIT_POOL_CARD);

        let area_base = 0x1_0000_0000usize;
        let area_size = 0x4000_0000usize; // 1 GiB
        let pool_base = 0x2_0000_0000usize;
        let pool_size = 0x4000_0000usize; // 1 GiB
        note_region_bounds("write-only placeholder area", area_base, area_size);
        note_region_bounds("write-only pool", pool_base, pool_size);

        // Seed 150,000 live Moved 4 KiB pages (~586 MiB) to mirror live O3b+O3c state.
        {
            let mut g = O3.write().unwrap();
            let s = g.get_or_insert_with(O3State::default);
            s.pages.reserve(150_000);
            for i in 0..150_000usize {
                s.pages.insert(area_base + i * SYS_PAGE, GuardPage { va: area_base, mode: PageMode::Moved });
            }
            GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
        }

        // 20,000 untracked streaming-window unmaps + 2,000 non-overlapping tracked-region frees
        // must finish in O(1) per call without scanning `s.pages`.
        let untracked_events: Vec<crate::MapEvent> = (0..20_000usize)
            .map(|i| crate::MapEvent::Unmapped { va: 0x5_0000_0000 + i * PAGE, len: PAGE })
            .collect();
        let t0 = Instant::now();
        on_map_events(&untracked_events);
        for i in 0..2_000usize {
            range_freed(pool_base + i * PAGE, PAGE);
        }
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(250),
            "range_freed/on_map_events regressed to O(N) s.pages scan: took {elapsed:?}"
        );

        // Now verify `range_freed` DOES disarm & abort an active `Promoting` chain overlap!
        let promo_ptr = unsafe { VirtualAlloc(None, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!promo_ptr.is_null());
        let p_va = promo_ptr as usize;
        note_region_bounds("write-only pool", p_va, PAGE);
        {
            let mut g = O3.write().unwrap();
            let s = g.as_mut().unwrap();
            let _ = protect_chunks(p_va, p_va + PAGE, PAGE_READONLY);
            let mut added = 0usize;
            for p in (p_va..p_va + PAGE).step_by(SYS_PAGE) {
                s.pages.insert(p, GuardPage { va: p_va, mode: PageMode::Promoting });
                added += 1;
            }
            s.promoting_chain = Some((p_va, p_va + PAGE));
            PROMOTING_PAGES.fetch_add(added, Ordering::Release);
            GUARDED_PAGES.store(s.pages.len(), Ordering::Release);
        }
        range_freed(p_va, PAGE);
        assert_eq!(PROMOTING_PAGES.load(Ordering::SeqCst), 0, "range_freed must decrement PROMOTING_PAGES to 0");
        {
            let g = O3.read().unwrap();
            let s = g.as_ref().unwrap();
            assert!(s.promoting_aborted.contains(&p_va), "overlapping range_freed must mark promoting_aborted");
            for p in (p_va..p_va + PAGE).step_by(SYS_PAGE) {
                assert!(!s.pages.contains_key(&p), "promoting page must be removed from s.pages");
            }
        }
        // Writing to restored range must succeed without faulting.
        unsafe { std::ptr::write_volatile(p_va as *mut u64, 0x1234_5678) };

        unsafe { let _ = VirtualFree(promo_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
    }

    static REARM_SEEN_PROT: AtomicUsize = AtomicUsize::new(0);

    fn stage_while_the_observer_tick_runs(va: usize, _width: usize, _uav: bool) -> Result<usize, String> {
        // The 500 ms tick's work, landing while the chain is read-only for the copy.
        arm_pool_observers(false);
        let (committed, prot) = page_protection(va);
        REARM_SEEN_PROT.store(if committed { prot.0 as usize } else { usize::MAX }, Ordering::SeqCst);
        Ok(va)
    }

    #[test]
    fn o3c_observer_tick_leaves_a_chain_being_promoted_readable() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        // The tick's observers are the ones under test: they stand down when the other pool
        // guard is on, whatever the environment or an earlier test left.
        let prev_guard = crate::bufguard::swap_filter_for_test(0x80);
        MOCK_COMMIT_CALLS.store(0, Ordering::SeqCst);
        REARM_SEEN_PROT.store(0, Ordering::SeqCst);

        let pool_ptr = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, 2 * PAGE);
        register_callbacks(O3Callbacks {
            stage_pool_card: stage_while_the_observer_tick_runs,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {},
        });

        pool_buffer_made(base, PAGE, true);
        arm_pool_observers(false);
        assert_eq!(run_due_promotions_inner(Instant::now() + Duration::from_secs(6), Some(3.0)), 1);
        // A chain being copied is read by the copying thread, and a read of a page in the
        // promoting state is retried as it stands: the page must still be readable.
        assert_eq!(
            REARM_SEEN_PROT.load(Ordering::SeqCst),
            PAGE_READONLY.0 as usize,
            "the observer tick changed the protection of a chain that is being promoted"
        );
        assert_eq!(MOCK_COMMIT_CALLS.load(Ordering::SeqCst), 1);

        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
        crate::bufguard::swap_filter_for_test(prev_guard);
    }

    #[test]
    fn o3c_periodic_poll_skips_queue_drain_when_no_exact_4k_chains() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        MOCK_WAIT_QUEUES_CALLS.store(0, Ordering::SeqCst);
        MOCK_STAGE_CALLS.store(0, Ordering::SeqCst);

        let pool_len = 4 * PAGE;
        let pool_ptr = unsafe { VirtualAlloc(None, pool_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, pool_len);

        register_callbacks(O3Callbacks {
            stage_pool_card: mock_stage_card,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {},
        });

        // Unaligned GPU-written buffer sharing a 4 KiB boundary page with a small neighbor:
        // enters `pool_cands` but `exact_4k_chains` yields 0 chains.
        pool_buffer_made(base, 0x400, false);
        pool_buffer_made(base + 0x400, PAGE, true);
        arm_pool_observers(false);

        let t0 = Instant::now();
        let promoted = run_due_promotions_inner(t0 + Duration::from_secs(6), Some(3.0));
        assert_eq!(promoted, 0);
        assert_eq!(
            MOCK_WAIT_QUEUES_CALLS.load(Ordering::SeqCst),
            0,
            "run_due_promotions_inner must not drain GPU queues when exact_4k_chains is empty"
        );
        assert!(
            !poll_periodic_promotion_work(t0 + Duration::from_secs(25), 22.0),
            "periodic background poll must not arm PROMOTE_DUE when exact_4k_chains is empty"
        );
        assert_eq!(MOCK_WAIT_QUEUES_CALLS.load(Ordering::SeqCst), 0);

        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3c_promotion_budget_slices_chains_and_rearms_promote_due() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        MOCK_WAIT_QUEUES_CALLS.store(0, Ordering::SeqCst);
        MOCK_STAGE_CALLS.store(0, Ordering::SeqCst);
        MOCK_COMMIT_CALLS.store(0, Ordering::SeqCst);
        static PRUNE_CALLS: AtomicU64 = AtomicU64::new(0);
        PRUNE_CALLS.store(0, Ordering::SeqCst);

        // 3 disjoint exact-4K chains separated by 64 KiB gaps.
        let pool_len = 6 * PAGE;
        let pool_ptr = unsafe { VirtualAlloc(None, pool_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, pool_len);

        register_callbacks(O3Callbacks {
            stage_pool_card: mock_stage_card,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {
                PRUNE_CALLS.fetch_add(1, Ordering::SeqCst);
            },
        });

        pool_buffer_made(base, PAGE, true);
        pool_buffer_made(base + 2 * PAGE, PAGE, true);
        pool_buffer_made(base + 4 * PAGE, PAGE, true);
        arm_pool_observers(false);

        TEST_MAX_CHAINS_PER_PASS.store(1, Ordering::SeqCst);
        let t0 = Instant::now() + Duration::from_secs(6);

        // Slice 1: promotes 1 chain, leaves WORLD_PROMOTED false, and re-arms PROMOTE_DUE.
        assert_eq!(run_due_promotions_inner(t0, Some(3.0)), 1);
        assert!(!WORLD_PROMOTED.load(Ordering::Acquire), "WORLD_PROMOTED must remain false while chains remain");
        assert!(take_promote_due(), "deferred chains must re-arm PROMOTE_DUE for the next Present");
        assert_eq!(PRUNE_CALLS.load(Ordering::SeqCst), 0);

        // Slice 2: promotes 2nd chain, re-arms PROMOTE_DUE again.
        assert_eq!(run_due_promotions_inner(t0 + Duration::from_millis(33), Some(3.03)), 1);
        assert!(!WORLD_PROMOTED.load(Ordering::Acquire));
        assert!(take_promote_due());
        assert_eq!(PRUNE_CALLS.load(Ordering::SeqCst), 0);

        // Slice 3: promotes 3rd (final) chain, marks WORLD_PROMOTED, and prunes views once.
        assert_eq!(run_due_promotions_inner(t0 + Duration::from_millis(66), Some(3.06)), 1);
        assert!(WORLD_PROMOTED.load(Ordering::Acquire), "final slice must set WORLD_PROMOTED");
        assert!(!take_promote_due(), "no remaining chains: PROMOTE_DUE must stay clear");
        assert_eq!(PRUNE_CALLS.load(Ordering::SeqCst), 1, "prune_views must fire once on completion");
        assert_eq!(MOCK_COMMIT_CALLS.load(Ordering::SeqCst), 3);

        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3c_audit_classifies_static_clean_cpu_touched_non4k_and_small_buckets() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);

        let pool_len = 16 * PAGE;
        let pool_ptr = unsafe { VirtualAlloc(None, pool_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, pool_len);

        // 1) Small (< 64 KiB) buffer -> small bucket only.
        pool_buffer_made(base, 0x400, false);
        // 2) Unaligned GPU-written buffer sharing boundary 4K page with small buffer -> gpu_written_non4k.
        pool_buffer_made(base + 0x400, PAGE, true);
        // 3) Clean 4K-aligned static (!gpu_written) buffer -> static_clean + static_clean_4k.
        pool_buffer_made(base + 3 * PAGE, 2 * PAGE, false);
        // 4) CPU-read static buffer -> cpu_read.
        let va_read = base + 6 * PAGE;
        pool_buffer_made(va_read, PAGE, false);
        // 5) CPU-write-only static buffer -> cpu_write_only.
        let va_write = base + 8 * PAGE;
        pool_buffer_made(va_write, PAGE, false);

        arm_pool_observers(false);

        // Trigger one read on va_read and one write on va_write via armed Observing guards.
        let _ = unsafe { std::ptr::read_volatile(va_read as *const u64) };
        unsafe { std::ptr::write_volatile(va_write as *mut u64, 0x55AA_1234) };

        // 6) Newly added buffer not yet armed -> unarmed bucket.
        pool_buffer_made(base + 10 * PAGE, PAGE, false);

        let a = snapshot_pool_audit().expect("audit snapshot available");
        assert_eq!(a.live_pool_count, 6);
        assert_eq!(a.small_count, 1);
        assert_eq!(a.small_bytes, 0x400);
        assert_eq!(a.static_clean_count, 1);
        assert_eq!(a.static_clean_bytes, (2 * PAGE) as u64);
        assert_eq!(a.static_clean_4k_count, 1);
        assert_eq!(a.static_clean_4k_bytes, (2 * PAGE) as u64);
        assert_eq!(a.gpu_written_clean_count, 1);
        assert_eq!(a.gpu_written_non4k_count, 1);
        assert_eq!(a.gpu_written_non4k_bytes, PAGE as u64);
        assert_eq!(a.cpu_read_count, 1);
        assert_eq!(a.cpu_read_bytes, PAGE as u64);
        assert_eq!(a.cpu_write_only_count, 1);
        assert_eq!(a.cpu_write_only_bytes, PAGE as u64);
        assert_eq!(a.unarmed_count, 1);
        assert_eq!(a.unarmed_bytes, PAGE as u64);

        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        restore_flags_for_test(prev);
    }

    #[test]
    fn o3c_static_pool_promotion_promotes_settled_readonly_and_demotes_on_cpu_write() {
        let _s = crate::serial();
        crate::card::set_in_pc();
        reset_for_test();
        let prev = set_flags_for_test(BIT_POOL_CARD);
        let prev_own = crate::ownership::reset_for_test();
        MOCK_DEMOTE_CALLS.store(0, Ordering::SeqCst);
        MOCK_STAGE_CALLS.store(0, Ordering::SeqCst);
        MOCK_COMMIT_CALLS.store(0, Ordering::SeqCst);
        MOCK_ABORT_CALLS.store(0, Ordering::SeqCst);
        MOCK_WRITE_DURING_STAGE_VA.store(0, Ordering::SeqCst);

        let pool_len = 8 * PAGE;
        let pool_ptr = unsafe { VirtualAlloc(None, pool_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!pool_ptr.is_null());
        let base = pool_ptr as usize;
        note_region_bounds("write-only pool", base, pool_len);

        register_callbacks(O3Callbacks {
            stage_pool_card: mock_stage_card,
            commit_pool_card: mock_commit_card,
            abort_pool_card: mock_abort_card,
            wait_submitted_queues: mock_wait_queues,
            demote_to_pc: mock_demote,
            prune_views: || {},
        });

        let va_static = base;
        let va_static_dirty = base + 2 * PAGE;
        unsafe {
            std::ptr::write_volatile(va_static as *mut u64, 0x1111_2222_3333_4444);
            std::ptr::write_volatile(va_static_dirty as *mut u64, 0x9999_8888_7777_6666);
        }
        // Both are !uav / !gpu_written static buffers.
        pool_buffer_made(va_static, PAGE, false);
        pool_buffer_made(va_static_dirty, PAGE, false);
        arm_pool_observers(false);

        // Touch va_static_dirty during observation so it is excluded even with BIT_POOL_STATIC.
        unsafe { std::ptr::write_volatile(va_static_dirty as *mut u64, 0xDEAD_BEEF) };

        let t0 = Instant::now();
        // 1) Without BIT_POOL_STATIC: 0 static buffers promoted.
        assert_eq!(run_due_promotions_inner(t0 + Duration::from_secs(6), Some(3.0)), 0);

        // Reset world_promoted_once + view_pruned and enable BIT_POOL_STATIC.
        {
            let mut g = O3.write().unwrap();
            let s = g.as_mut().unwrap();
            s.world_promoted_once = false;
            s.last_promote_poll = None;
            for b in s.observing.values_mut() {
                b.view_pruned = false;
            }
        }
        WORLD_PROMOTED.store(false, Ordering::SeqCst);
        let _ = set_flags_for_test(BIT_POOL_CARD | BIT_POOL_STATIC);

        // 2) Before NEW_BUF_SETTLE (5 s): static buffers stay unpromoted even when armed.
        assert_eq!(run_due_promotions_inner(t0 + Duration::from_secs(2), Some(3.0)), 0);
        {
            let mut g = O3.write().unwrap();
            let s = g.as_mut().unwrap();
            s.world_promoted_once = false;
            s.last_promote_poll = None;
        }
        WORLD_PROMOTED.store(false, Ordering::SeqCst);

        // 3) After NEW_BUF_SETTLE: observed-clean va_static promotes cleanly; dirty buffer excluded.
        let static_before = POOL_STATIC_PROMOTED.get();
        let promoted = run_due_promotions_inner(t0 + Duration::from_secs(6), Some(3.0));
        assert_eq!(promoted, 1, "only settled observed-clean static buffer promoted");
        assert_eq!(POOL_STATIC_PROMOTED.get(), static_before + 1);
        assert_eq!(MOCK_COMMIT_CALLS.load(Ordering::SeqCst), 1);

        // 4) Unexpected CPU write to promoted static buffer traps via VEH, demotes cleanly, and
        //    preserves the newly written CPU bytes alongside GPU-restored bytes.
        let mut gpu_bytes = vec![0x3Cu8; PAGE];
        gpu_bytes[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        *MOCK_GPU_DATA.lock().unwrap() = Some(gpu_bytes);
        unsafe { std::ptr::write_volatile((va_static + 16) as *mut u64, 0xCAFE_F00D_1234_5678) };
        assert!(is_demoted(va_static), "CPU write demoted static O3c buffer back to PC memory");
        assert_eq!(MOCK_DEMOTE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(unsafe { std::ptr::read_volatile(va_static as *const u64) }, 0x1111_2222_3333_4444);
        assert_eq!(unsafe { std::ptr::read_volatile((va_static + 16) as *const u64) }, 0xCAFE_F00D_1234_5678);

        // Verify parse_umbrella accepts `static` without turning it on in `1`/`all`.
        assert_eq!(parse_umbrella("1") & BIT_POOL_STATIC, 0);
        assert_eq!(parse_umbrella("all") & BIT_POOL_STATIC, 0);
        assert_ne!(parse_umbrella("b,c,static") & BIT_POOL_STATIC, 0);

        unsafe { let _ = VirtualFree(pool_ptr, 0, MEM_RELEASE); }
        reset_for_test();
        crate::ownership::restore_for_test(prev_own);
        restore_flags_for_test(prev);
    }
}
