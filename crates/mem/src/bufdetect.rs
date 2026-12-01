//! Working-set detector for GPU-written game buffers in PC memory (`VICTORY_BUF_READ_DETECT=1`).
//!
//! Removes watched buffers' pages from the process's working set (`drop_from_working_set`,
//! `VirtualUnlock`) and polls `in_working_set` (`K32QueryWorkingSetEx`) twice a second on its own
//! thread. Zero page-protection changes, zero byte moves.
//!
//! Hardware rule verified on RX 9070 XT (`card_opened_buffer_gpu_write_and_cpu_read_detection`):
//! both `OpenExistingHeapFromAddress` and `OpenExistingHeapFromFileMapping` drop to 0 valid pages
//! after `drop_from_working_set`, stay at 0 valid pages across a GPU `CopyBufferRegion` write over
//! PCIe/GART, and return to valid as soon as the processor reads the page. Any page that stays
//! valid right after `drop_from_working_set` (e.g. locked elsewhere) is marked `pinned` and kept
//! apart from processor touches.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::ownership::{CardResultsDetectSync, DetectSync};
use crate::pages::PAGE;

const SYS_PAGE: usize = 4096;
const ONE_MIB: usize = 1 << 20;
/// Settling delay after a buffer is created or first GPU-written before its initial working-set drop.
const CREATE_SETTLE: Duration = Duration::from_millis(1000);
/// Poll interval (2 Hz).
const POLL_EVERY: Duration = Duration::from_millis(500);
/// Cap on 4 KiB pages queried per single buffer so one multi-GiB arena never stalls a 2 Hz poll.
const MAX_PAGES_PER_BUFFER: usize = 16384;

static POLLS: host::Counter = host::Counter::new("mem: bufdetect: 2 Hz working-set polls taken (VICTORY_BUF_READ_DETECT=1)");
static POLL_MS: host::Counter = host::Counter::new("mem: bufdetect: milliseconds spent in 2 Hz working-set polls");
static DROPS: host::Counter = host::Counter::new("mem: bufdetect: VirtualUnlock range drops issued");
static WRITE_NOTES: host::Counter = host::Counter::new("mem: bufdetect: GPU buffer write notifications recorded (distinct 64 KiB page/kind pairs)");

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[inline]
pub fn on() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let v = std::env::var("VICTORY_BUF_READ_DETECT").as_deref() == Ok("1");
            ENABLED.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            v
        }
    }
}

#[derive(Clone)]
struct WatchedBuf {
    va: usize,
    len: usize,
    what: &'static str,
    uav_flag: bool,
    gpu_write_mask: u8,
    created: Instant,
    created_in_world: bool,
    live: bool,
    dropped_initial: bool,
    dropped_world: bool,
    addrs: Vec<usize>,
    pinned: Vec<bool>,
    ever_back: Vec<bool>,
    world_back: Vec<bool>,
    world_polls_seen: u32,
    last_touch_secs: f64,
}

impl WatchedBuf {
    fn is_gpu_written(&self) -> bool {
        self.uav_flag || self.gpu_write_mask != 0
    }

    /// Watch all GPU-written buffers plus any `>= 1 MiB` buffer when the unified ownership table
    /// is active (O2 gate: no buffer `>= 1 MiB` left unclassified).
    fn should_watch(&self) -> bool {
        self.is_gpu_written() || (crate::ownership::on() && self.len >= ONE_MIB)
    }

    fn ever_touched_pages(&self) -> usize {
        self.ever_back.iter().zip(&self.pinned).filter(|&(&b, &p)| b && !p).count()
    }

    fn unpinned_count(&self) -> usize {
        self.pinned.iter().filter(|&&p| !p).count()
    }

    fn all_pinned(&self) -> bool {
        !self.addrs.is_empty() && self.unpinned_count() == 0
    }

    fn touched_ever(&self) -> bool {
        self.ever_back.iter().zip(&self.pinned).any(|(&b, &p)| b && !p)
    }

    fn touched_in_world(&self) -> bool {
        self.world_back.iter().zip(&self.pinned).any(|(&b, &p)| b && !p)
    }

    fn world_touched_pages(&self) -> usize {
        self.world_back.iter().zip(&self.pinned).filter(|&(&b, &p)| b && !p).count()
    }
}

/// 64 KiB page outside any `buffer_made` resource where a GPU write or `CardResults` region sits.
struct RawPage {
    what: &'static str,
    gpu_write_mask: u8,
    card_results: bool,
    created: Instant,
    created_in_world: bool,
    dropped_initial: bool,
    dropped_world: bool,
    pinned: bool,
    ever_back: bool,
    world_back: bool,
}

#[derive(Default)]
struct State {
    pc_buffers_seen: usize,
    max_buf_len: usize,
    buffers: Vec<WatchedBuf>,
    live_by_va: BTreeMap<usize, usize>,
    raw_pages: HashMap<usize, RawPage>,
    world_reset_done: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Fast read-mostly filter `(page_idx_64k -> kind_mask)` so hot render threads never lock `STATE`
/// repeatedly for the same 64 KiB page and write kind.
static SEEN_WRITES: RwLock<Option<HashMap<usize, u8>>> = RwLock::new(None);

fn sample_addrs(va: usize, len: usize) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let lo = va & !(SYS_PAGE - 1);
    let hi = va.saturating_add(len).next_multiple_of(SYS_PAGE);
    let total = (hi - lo) / SYS_PAGE;
    let step = total.div_ceil(MAX_PAGES_PER_BUFFER).max(1);
    (0..total).step_by(step).map(|i| lo + i * SYS_PAGE).collect()
}

/// Record a game `ID3D12Resource` buffer homed in PC memory.
pub(crate) fn buffer_made(va: usize, byte_len: usize, uav_flag: bool, what: &'static str) {
    if !on() || byte_len == 0 {
        return;
    }
    let addrs = sample_addrs(va, byte_len);
    let n = addrs.len();
    let in_world = host::meter::world_secs().is_some();
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(Default::default);
    s.pc_buffers_seen += 1;
    s.max_buf_len = s.max_buf_len.max(byte_len);
    if let Some(&old) = s.live_by_va.get(&va) {
        s.buffers[old].live = false;
    }
    // Clear fast-path write cache under this buffer so a subsequent GPU write tags this new buffer.
    if let Some(m) = SEEN_WRITES.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for p in (va & !(PAGE - 1)..va.saturating_add(byte_len)).step_by(PAGE) {
            m.remove(&(p / PAGE));
        }
    }
    let idx = s.buffers.len();
    s.buffers.push(WatchedBuf {
        va,
        len: byte_len,
        what,
        uav_flag,
        gpu_write_mask: 0,
        created: Instant::now(),
        created_in_world: in_world,
        live: true,
        dropped_initial: false,
        dropped_world: false,
        addrs,
        pinned: vec![false; n],
        ever_back: vec![false; n],
        world_back: vec![false; n],
        world_polls_seen: 0,
        last_touch_secs: 0.0,
    });
    s.live_by_va.insert(va, idx);
}

/// Mark a PC-memory buffer released (`resource_released`).
pub(crate) fn buffer_released(va: usize) {
    if !on() {
        return;
    }
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = g.as_mut() {
        if let Some(idx) = s.live_by_va.remove(&va) {
            s.buffers[idx].live = false;
        }
    }
}

/// Forget live buffers and raw pages inside a `VirtualFree`'d range `[addr, addr + len)`.
pub(crate) fn range_freed(addr: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = g.as_mut() {
        let keys: Vec<usize> = s.live_by_va.range(addr..end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(idx) = s.live_by_va.remove(&k) {
                s.buffers[idx].live = false;
            }
        }
        s.raw_pages.retain(|&p, _| p < addr || p >= end);
    }
}

/// Record a `CardResults` region (`coherent pool`, `graphics read-write commit`) so every 64 KiB
/// page of it is watched even where the game makes no `ID3D12Resource` buffer.
pub(crate) fn card_results_region(base: usize, size: usize, what: &'static str) {
    if !on() || size == 0 {
        return;
    }
    let in_world = host::meter::world_secs().is_some();
    let now = Instant::now();
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(Default::default);
    for off in (0..size).step_by(PAGE) {
        let p = base + off;
        s.raw_pages.entry(p).or_insert(RawPage {
            what,
            gpu_write_mask: 0,
            card_results: true,
            created: now,
            created_in_world: in_world,
            dropped_initial: false,
            dropped_world: false,
            pinned: false,
            ever_back: false,
            world_back: false,
        });
    }
}

/// Record a GPU write to PC memory `[va, va + len)` (`kind`: 0 UAV view, 1 root UAV, 2 copy dest,
/// 3 query resolve, 4 `homes.rs` `Access::Write` slow-form lookup).
pub fn note_gpu_write(va: u64, len: u64, kind: u8) {
    if !on() || va == 0 {
        return;
    }
    let va = va as usize;
    let bit = 1u8 << kind.min(7);
    let first_page = va / PAGE;
    // Fast read-only check for single-page / unsized writes already noted with `bit`.
    if len <= PAGE as u64 {
        if let Some(m) = SEEN_WRITES.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if m.get(&first_page).is_some_and(|&mask| mask & bit != 0) {
                return;
            }
        }
    }
    let span = (len as usize).max(SYS_PAGE).min(256 << 20);
    {
        let mut sw = SEEN_WRITES.write().unwrap_or_else(|e| e.into_inner());
        let m = sw.get_or_insert_with(Default::default);
        let mut any_new = false;
        for p in (va & !(PAGE - 1)..va.saturating_add(span)).step_by(PAGE) {
            let e = m.entry(p / PAGE).or_default();
            if *e & bit == 0 {
                *e |= bit;
                any_new = true;
            }
        }
        if !any_new {
            return;
        }
    }
    WRITE_NOTES.hit();
    let in_world = host::meter::world_secs().is_some();
    let now = Instant::now();
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(Default::default);
    let mut covered = false;
    for (&b_va, &idx) in s.live_by_va.range(..va.saturating_add(span)).rev() {
        if va.saturating_sub(b_va) >= s.max_buf_len {
            break;
        }
        let b = &mut s.buffers[idx];
        if b_va + b.len <= va {
            continue;
        }
        b.gpu_write_mask |= bit;
        if va >= b_va && va.saturating_add(span) <= b_va + b.len {
            covered = true;
        }
    }
    if covered {
        return;
    }
    let Some(r) = crate::region_at(va) else { return };
    if crate::resources::card_only(r.what) {
        return;
    }
    let lo = (va & !(PAGE - 1)).max(r.base);
    let hi = va.saturating_add(span).min(r.base + r.size);
    for p in (lo..hi).step_by(PAGE) {
        let e = s.raw_pages.entry(p).or_insert(RawPage {
            what: r.what,
            gpu_write_mask: 0,
            card_results: r.kind == crate::Kind::CardResults,
            created: now,
            created_in_world: in_world,
            dropped_initial: false,
            dropped_world: false,
            pinned: false,
            ever_back: false,
            world_back: false,
        });
        e.gpu_write_mask |= bit;
    }
}

fn drop_and_check_pinned(ranges: &[(usize, usize)], addrs: &[usize]) -> Vec<bool> {
    for &(va, len) in ranges {
        if len != 0 {
            DROPS.hit();
            crate::drop_from_working_set(va, len);
        }
    }
    crate::in_working_set(addrs)
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Summary {
    pub pc_bufs_seen: usize,
    pub retired_gpu_bufs: usize,
    pub gpu_bufs_total: usize,
    pub gpu_bufs_mb: u64,
    pub gpu_bufs_pinned: usize,
    pub gpu_bufs_pinned_mb: u64,
    pub gpu_bufs_unpinned: usize,
    pub gpu_bufs_unpinned_mb: u64,
    pub gpu_bufs_untouched_world: usize,
    pub gpu_bufs_untouched_world_mb: u64,
    pub gpu_bufs_touched_world: usize,
    pub gpu_bufs_touched_world_mb: u64,
    pub gpu_bufs_untouched_ever: usize,
    pub gpu_bufs_untouched_ever_mb: u64,
}

fn build_detect_sync(s: &State, in_world: bool) -> (Vec<DetectSync>, CardResultsDetectSync) {
    let mut items = Vec::with_capacity(s.buffers.len());
    for b in &s.buffers {
        if !b.dropped_initial {
            continue;
        }
        let world_touched_pages = b.world_touched_pages();
        let world_touched_addrs = if world_touched_pages > 0 {
            b.addrs
                .iter()
                .zip(&b.world_back)
                .zip(&b.pinned)
                .filter_map(|((&addr, &wb), &pin)| (wb && !pin).then_some(addr))
                .collect()
        } else {
            Vec::new()
        };
        items.push(DetectSync {
            va: b.va,
            len: b.len,
            what: b.what,
            uav_flag: b.uav_flag,
            gpu_write_mask: b.gpu_write_mask,
            live: b.live,
            dropped_initial: b.dropped_initial,
            dropped_world: b.dropped_world,
            pinned: b.all_pinned(),
            total_pages: b.unpinned_count() as u32,
            ever_touched_pages: b.ever_touched_pages() as u32,
            world_touched_pages: world_touched_pages as u32,
            world_touched_addrs,
            last_touch_secs: b.last_touch_secs,
        });
    }
    let mut cr = CardResultsDetectSync::default();
    for rp in s.raw_pages.values().filter(|rp| rp.dropped_initial && rp.card_results) {
        let touched = rp.world_back || (!in_world && rp.ever_back);
        if rp.pinned {
            cr.pinned_bytes += PAGE as u64;
        } else if touched {
            cr.touched_bytes += PAGE as u64;
        } else {
            cr.untouched_bytes += PAGE as u64;
        }
    }
    (items, cr)
}

/// Push current `bufdetect` observations into `crate::ownership` (strict lock order: drops `STATE`
/// before calling `ownership::sync_detect_batch`). `try_flush_to_ownership` uses `try_lock` for
/// exit callbacks so a thread terminated mid-poll during `ExitProcess` never stalls exit output.
#[allow(dead_code)]
pub(crate) fn flush_to_ownership(in_world: bool) {
    flush_to_ownership_opt(in_world, false);
}

pub(crate) fn try_flush_to_ownership(in_world: bool) {
    flush_to_ownership_opt(in_world, true);
}

fn flush_to_ownership_opt(in_world: bool, try_only: bool) {
    if !on() || !crate::ownership::on() {
        return;
    }
    let snapshot = if try_only {
        match STATE.try_lock() {
            Ok(g) => g.as_ref().map(|s| build_detect_sync(s, in_world)),
            Err(_) => None,
        }
    } else {
        let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|s| build_detect_sync(s, in_world))
    };
    if let Some((items, cr)) = snapshot {
        if try_only {
            crate::ownership::try_sync_detect_batch(&items, cr, in_world);
        } else {
            crate::ownership::sync_detect_batch(&items, cr, in_world);
        }
    }
}

fn tick(now: Instant, in_world: bool) -> (Summary, String, Option<String>) {
    let t0 = Instant::now();
    let (drop_buf_idxs, drop_raw_keys, world_reset_now) = {
        let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(Default::default);
        let reset = in_world && !s.world_reset_done;
        if reset {
            s.world_reset_done = true;
        }
        let mut bi = Vec::new();
        for (i, b) in s.buffers.iter().enumerate() {
            if !b.live || !b.should_watch() {
                continue;
            }
            let ready = now.saturating_duration_since(b.created) >= CREATE_SETTLE;
            if (!b.dropped_initial && ready) || (reset && b.dropped_initial && !b.dropped_world) {
                bi.push((i, b.va, b.len, b.addrs.clone(), reset));
            }
        }
        let mut rk = Vec::new();
        for (&p, rp) in &s.raw_pages {
            if !rp.card_results && rp.gpu_write_mask == 0 {
                continue;
            }
            let ready = now.saturating_duration_since(rp.created) >= CREATE_SETTLE;
            if (!rp.dropped_initial && ready) || (reset && rp.dropped_initial && !rp.dropped_world) {
                rk.push(p);
            }
        }
        rk.sort_unstable();
        (bi, rk, reset)
    };

    let mut buf_pinned_updates: Vec<(usize, Vec<bool>, bool)> = Vec::with_capacity(drop_buf_idxs.len());
    for (i, va, len, addrs, is_world_reset) in drop_buf_idxs {
        if crate::region_at(va).is_some() {
            let pinned = drop_and_check_pinned(&[(va, len)], &addrs);
            buf_pinned_updates.push((i, pinned, is_world_reset));
        }
    }

    let raw_pinned_updates: Vec<(usize, bool)> = if !drop_raw_keys.is_empty() {
        let runs = crate::release::runs_of(drop_raw_keys.clone(), 512);
        for (va, n) in runs {
            DROPS.hit();
            crate::drop_from_working_set(va, n * PAGE);
        }
        let pinned = crate::in_working_set(&drop_raw_keys);
        drop_raw_keys.into_iter().zip(pinned).collect()
    } else {
        Vec::new()
    };

    let (poll_bufs, poll_raws) = {
        let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.as_mut().unwrap();
        for (i, pinned, is_world_reset) in buf_pinned_updates {
            let b = &mut s.buffers[i];
            b.pinned = pinned;
            b.dropped_initial = true;
            if is_world_reset || b.created_in_world || in_world {
                b.dropped_world = true;
            }
        }
        for (p, pin) in raw_pinned_updates {
            if let Some(rp) = s.raw_pages.get_mut(&p) {
                rp.pinned = pin;
                rp.dropped_initial = true;
                if world_reset_now || rp.created_in_world || in_world {
                    rp.dropped_world = true;
                }
            }
        }
        let mut pb: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, b) in s.buffers.iter().enumerate() {
            if b.live && b.dropped_initial && b.should_watch() && !b.all_pinned() {
                let all_seen = in_world && b.dropped_world && b.world_back.iter().zip(&b.pinned).all(|(&wb, &p)| p || wb);
                if !all_seen || b.world_polls_seen < 4 {
                    pb.push((i, b.addrs.clone()));
                }
            }
        }
        let pr: Vec<usize> = s
            .raw_pages
            .iter()
            .filter(|(_, rp)| rp.dropped_initial && !rp.pinned && !(in_world && rp.dropped_world && rp.world_back))
            .map(|(&p, _)| p)
            .collect();
        (pb, pr)
    };

    let mut flat_addrs: Vec<usize> = Vec::new();
    for (_, a) in &poll_bufs {
        flat_addrs.extend_from_slice(a);
    }
    let raw_start = flat_addrs.len();
    flat_addrs.extend_from_slice(&poll_raws);
    let valid = if flat_addrs.is_empty() { Vec::new() } else { crate::in_working_set(&flat_addrs) };

    let now_s = host::meter::since_launch();
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.as_mut().unwrap();
    let mut cursor = 0;
    for (i, a) in poll_bufs {
        let slice = &valid[cursor..cursor + a.len()];
        cursor += a.len();
        let b = &mut s.buffers[i];
        let mut any_ever = false;
        let mut any_world = false;
        for ((eb, wb), (&pin, &v)) in b.ever_back.iter_mut().zip(&mut b.world_back).zip(b.pinned.iter().zip(slice)) {
            if v && !pin {
                if !*eb {
                    any_ever = true;
                }
                *eb = true;
                if in_world && b.dropped_world {
                    if !*wb {
                        any_world = true;
                    }
                    *wb = true;
                }
            }
        }
        if any_world {
            b.world_polls_seen += 1;
        }
        if (any_ever || any_world) && now_s > b.last_touch_secs {
            b.last_touch_secs = now_s;
        }
    }
    for (&p, &v) in poll_raws.iter().zip(&valid[raw_start..]) {
        if v {
            if let Some(rp) = s.raw_pages.get_mut(&p) {
                if !rp.pinned {
                    rp.ever_back = true;
                    if in_world && rp.dropped_world {
                        rp.world_back = true;
                    }
                }
            }
        }
    }

    let mut sum = Summary { pc_bufs_seen: s.pc_buffers_seen, ..Default::default() };
    let mut by_class: BTreeMap<&'static str, (usize, u64, usize, u64, usize, u64)> = BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut pinned_bytes = 0u64;
    let mut unpinned_bytes = 0u64;
    let mut untouched_world_bytes = 0u64;
    let mut touched_world_bytes = 0u64;
    let mut untouched_ever_bytes = 0u64;
    let mut top_untouched: Vec<(usize, &'static str, bool, u8)> = Vec::new();
    let mut top_touched: Vec<(usize, &'static str, usize, usize)> = Vec::new();

    for b in s.buffers.iter().filter(|b| b.dropped_initial && b.is_gpu_written()) {
        if !b.live {
            sum.retired_gpu_bufs += 1;
            continue;
        }
        let bytes = b.len as u64;
        sum.gpu_bufs_total += 1;
        total_bytes += bytes;
        let cls = by_class.entry(b.what).or_default();
        if b.all_pinned() {
            sum.gpu_bufs_pinned += 1;
            pinned_bytes += bytes;
            cls.4 += 1;
            cls.5 += bytes;
        } else {
            sum.gpu_bufs_unpinned += 1;
            unpinned_bytes += bytes;
            cls.0 += 1;
            cls.1 += bytes;
            if !b.touched_ever() {
                sum.gpu_bufs_untouched_ever += 1;
                untouched_ever_bytes += bytes;
            }
            if !b.touched_in_world() {
                sum.gpu_bufs_untouched_world += 1;
                untouched_world_bytes += bytes;
                cls.2 += 1;
                cls.3 += bytes;
                top_untouched.push((b.len, b.what, b.uav_flag, b.gpu_write_mask));
            } else {
                sum.gpu_bufs_touched_world += 1;
                touched_world_bytes += bytes;
                top_touched.push((b.len, b.what, b.world_touched_pages(), b.unpinned_count()));
            }
        }
    }
    sum.gpu_bufs_mb = total_bytes >> 20;
    sum.gpu_bufs_pinned_mb = pinned_bytes >> 20;
    sum.gpu_bufs_unpinned_mb = unpinned_bytes >> 20;
    sum.gpu_bufs_untouched_world_mb = untouched_world_bytes >> 20;
    sum.gpu_bufs_touched_world_mb = touched_world_bytes >> 20;
    sum.gpu_bufs_untouched_ever_mb = untouched_ever_bytes >> 20;

    let (mut cr_pin, mut cr_untouched, mut cr_touched) = (0u64, 0u64, 0u64);
    let mut gw_by_class: BTreeMap<&'static str, (u64, u64, u64)> = BTreeMap::new();
    for rp in s.raw_pages.values().filter(|rp| rp.dropped_initial) {
        let touched = rp.world_back || (!in_world && rp.ever_back);
        if rp.card_results {
            if rp.pinned {
                cr_pin += PAGE as u64;
            } else if touched {
                cr_touched += PAGE as u64;
            } else {
                cr_untouched += PAGE as u64;
            }
        }
        if rp.gpu_write_mask != 0 {
            let entry = gw_by_class.entry(rp.what).or_default();
            if rp.pinned {
                entry.0 += PAGE as u64;
            } else if touched {
                entry.2 += PAGE as u64;
            } else {
                entry.1 += PAGE as u64;
            }
        }
    }

    let sync_snap = crate::ownership::on().then(|| build_detect_sync(s, in_world));
    drop(g);
    if let Some((items, cr)) = sync_snap {
        crate::ownership::sync_detect_batch(&items, cr, in_world);
        crate::ownership::publish_gauges(in_world);
    }

    let ms = t0.elapsed().as_millis() as u64;
    POLLS.hit();
    POLL_MS.add(ms);

    let cls_str: Vec<String> = by_class
        .into_iter()
        .map(|(w, (un_n, un_b, ut_n, ut_b, pn_n, pn_b))| {
            format!("{w}: untouched {ut_n}/{un_n} ({} of {} KiB, pinned {pn_n}/{} MB)", ut_b >> 10, un_b >> 10, pn_b >> 20)
        })
        .collect();
    let gw_str: Vec<String> = gw_by_class
        .into_iter()
        .map(|(w, (pin, unt, tch))| format!("{w} untouched {} MB / touched {} MB (pinned {} MB)", unt >> 20, tch >> 20, pin >> 20))
        .collect();
    let line = format!(
        "mem bufdetect at {:.0} s ({}; {} PC buffers made, {} retired GPU-written): live GPU-written buffers watched {} ({} MB), pinned {} ({} MB), unpinned {} ({} MB) -> NEVER touched after startup {} of {} ({} MB; never touched ever {} / {} MB), touched {} ({} MB) [{}]; card-results 64K pages untouched {} MB / touched {} MB (pinned {} MB); ad-hoc GPU-written 64K pages [{}] ({ms} ms)",
        host::meter::since_launch(),
        if in_world { "world" } else { "startup" },
        sum.pc_bufs_seen,
        sum.retired_gpu_bufs,
        sum.gpu_bufs_total,
        sum.gpu_bufs_mb,
        sum.gpu_bufs_pinned,
        sum.gpu_bufs_pinned_mb,
        sum.gpu_bufs_unpinned,
        sum.gpu_bufs_unpinned_mb,
        sum.gpu_bufs_untouched_world,
        sum.gpu_bufs_unpinned,
        sum.gpu_bufs_untouched_world_mb,
        sum.gpu_bufs_untouched_ever,
        sum.gpu_bufs_untouched_ever_mb,
        sum.gpu_bufs_touched_world,
        sum.gpu_bufs_touched_world_mb,
        cls_str.join("; "),
        cr_untouched >> 20,
        cr_touched >> 20,
        cr_pin >> 20,
        gw_str.join("; "),
    );

    top_untouched.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    top_touched.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    let detail = (!top_untouched.is_empty() || !top_touched.is_empty()).then(|| {
        let u_list: Vec<String> = top_untouched.iter().take(10).map(|&(l, w, uav, m)| format!("{} KiB ({w}, uav={uav}, writes={m:#x})", l >> 10)).collect();
        let t_list: Vec<String> = top_touched.iter().take(10).map(|&(l, w, tp, up)| format!("{} KiB ({w}, {tp}/{up} pages)", l >> 10)).collect();
        format!("mem bufdetect largest untouched: [{}]; largest touched: [{}]", u_list.join(", "), t_list.join(", "))
    });
    (sum, line, detail)
}

pub(crate) fn start() {
    if !on() {
        return;
    }
    let _ = host::GPU_WRITE_HOOK.set(crate::note_gpu_write);
    host::log!("mem: GPU-written buffer working-set detector on (2 Hz, world reset at first world present; VICTORY_BUF_READ_DETECT=1)");
    for r in crate::regions().into_iter().filter(|r| r.kind == crate::Kind::CardResults) {
        card_results_region(r.base, r.size, r.what);
    }
    std::thread::Builder::new()
        .name("mem bufdetect".into())
        .spawn(move || {
            for round in 0u64.. {
                std::thread::sleep(POLL_EVERY);
                let in_world = host::meter::world_secs().is_some();
                let (sum, line, detail) = tick(Instant::now(), in_world);
                host::meter::gauge("mem: bufdetect GPU-written buffers watched", sum.gpu_bufs_total as f64);
                host::meter::gauge("mem: bufdetect GPU-written buffers unpinned", sum.gpu_bufs_unpinned as f64);
                host::meter::gauge("mem: bufdetect GPU-written buffers never touched after startup", sum.gpu_bufs_untouched_world as f64);
                host::meter::gauge("mem: bufdetect GPU-written buffers never touched after startup MB", sum.gpu_bufs_untouched_world_mb as f64);
                host::meter::gauge("mem: bufdetect GPU-written buffers touched after startup", sum.gpu_bufs_touched_world as f64);
                host::meter::gauge("mem: bufdetect GPU-written buffers touched after startup MB", sum.gpu_bufs_touched_world_mb as f64);
                if round % 20 == 19 {
                    host::log!("{line}");
                    if let Some(d) = detail {
                        host::log!("{d}");
                    }
                }
            }
        })
        .expect("the mem bufdetect thread");
}

#[cfg(test)]
pub(crate) fn reset_for_test() -> u8 {
    let prev = ENABLED.swap(2, Ordering::SeqCst);
    *STATE.lock().unwrap() = Some(State::default());
    *SEEN_WRITES.write().unwrap() = None;
    prev
}

#[cfg(test)]
pub(crate) fn restore_for_test(prev: u8) {
    *STATE.lock().unwrap() = None;
    *SEEN_WRITES.write().unwrap() = None;
    ENABLED.store(prev, Ordering::SeqCst);
}

#[cfg(test)]
pub(crate) fn tick_for_test(now: Instant, in_world: bool) -> Summary {
    tick(now, in_world).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::Interface;
    use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Memory::*;

    fn placed_uav_buffer(dev: &ID3D12Device, heap: &ID3D12Heap, size: u64) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    }

    fn gpu_write_page1(dev: &ID3D12Device, dst: &ID3D12Resource) {
        unsafe {
            let qdesc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&qdesc).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let up_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SYS_PAGE as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut src: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &up_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut src,
            )
            .unwrap();
            let src = src.unwrap();
            let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            src.Map(0, None, Some(&mut ptr)).unwrap();
            std::slice::from_raw_parts_mut(ptr as *mut u8, SYS_PAGE).fill(0x5a);
            src.Unmap(0, None);

            list.CopyBufferRegion(dst, PAGE as u64, &src, 0, SYS_PAGE as u64);
            list.Close().unwrap();
            let lists = [Some(list.cast::<ID3D12CommandList>().unwrap())];
            queue.ExecuteCommandLists(&lists);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn probe_opened_heaps(warp: bool) {
        let _serial = crate::serial();
        let dev: ID3D12Device3 = crate::card::probe::device(warp).cast().unwrap();
        let size = 4 * PAGE;

        let va = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        unsafe { std::slice::from_raw_parts_mut(va as *mut u8, size) }.fill(0x11);
        let heap_addr: ID3D12Heap = unsafe { dev.OpenExistingHeapFromAddress(va as _) }.unwrap();
        let buf_addr = placed_uav_buffer(&dev.cast::<ID3D12Device>().unwrap(), &heap_addr, size as u64);
        let dropped_ok = crate::drop_from_working_set(va, size);
        let addrs: Vec<usize> = (va..va + size).step_by(SYS_PAGE).collect();
        let after_drop = crate::in_working_set(&addrs);
        let pinned_addr = after_drop.iter().filter(|&&b| b).count();
        gpu_write_page1(&dev.cast::<ID3D12Device>().unwrap(), &buf_addr);
        let after_gpu = crate::in_working_set(&addrs);
        let after_gpu_valid = after_gpu.iter().filter(|&&b| b).count();
        let read_byte = unsafe { std::ptr::read_volatile((va + PAGE) as *const u8) };
        assert_eq!(read_byte, 0x5a, "GPU write into OpenExistingHeapFromAddress visible to CPU");
        let after_cpu = crate::in_working_set(&addrs);
        println!(
            "[{}] OpenExistingHeapFromAddress: drop_ok={dropped_ok}, valid after drop={pinned_addr}/{}, valid after GPU write={after_gpu_valid}/{}, page1 valid after CPU read={}",
            if warp { "WARP" } else { "CARD" },
            addrs.len(),
            addrs.len(),
            after_cpu[PAGE / SYS_PAGE],
        );
        assert_eq!(pinned_addr, 0, "address-opened heap pages drop cleanly from the working set");
        assert!(after_cpu[PAGE / SYS_PAGE], "CPU read brings the page back into the working set");
        drop(buf_addr);
        drop(heap_addr);
        unsafe { VirtualFree(va as _, 0, MEM_RELEASE) }.unwrap();

        let sec = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, size as u32, None) }.unwrap();
        let view = unsafe { MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, size) }.Value as usize;
        assert_ne!(view, 0);
        unsafe { std::slice::from_raw_parts_mut(view as *mut u8, size) }.fill(0x22);
        let heap_sec: ID3D12Heap = unsafe { dev.OpenExistingHeapFromFileMapping(sec) }.unwrap();
        let buf_sec = placed_uav_buffer(&dev.cast::<ID3D12Device>().unwrap(), &heap_sec, size as u64);
        let sec_drop_ok = crate::drop_from_working_set(view, size);
        let sec_addrs: Vec<usize> = (view..view + size).step_by(SYS_PAGE).collect();
        let sec_after_drop = crate::in_working_set(&sec_addrs);
        let sec_pinned = sec_after_drop.iter().filter(|&&b| b).count();
        gpu_write_page1(&dev.cast::<ID3D12Device>().unwrap(), &buf_sec);
        let sec_after_gpu = crate::in_working_set(&sec_addrs);
        let sec_after_gpu_valid = sec_after_gpu.iter().filter(|&&b| b).count();
        let sec_byte = unsafe { std::ptr::read_volatile((view + PAGE) as *const u8) };
        assert_eq!(sec_byte, 0x5a, "GPU write into OpenExistingHeapFromFileMapping visible to CPU");
        let sec_after_cpu = crate::in_working_set(&sec_addrs);
        println!(
            "[{}] OpenExistingHeapFromFileMapping: drop_ok={sec_drop_ok}, valid after drop={sec_pinned}/{}, valid after GPU write={sec_after_gpu_valid}/{}, page1 valid after CPU read={}",
            if warp { "WARP" } else { "CARD" },
            sec_addrs.len(),
            sec_addrs.len(),
            sec_after_cpu[PAGE / SYS_PAGE],
        );
        assert_eq!(sec_pinned, 0, "section view pages drop cleanly from the working set");
        assert!(sec_after_cpu[PAGE / SYS_PAGE], "CPU read brings the section page back into the working set");
        drop(buf_sec);
        drop(heap_sec);
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as _ }) }.unwrap();
        unsafe { CloseHandle(sec) }.unwrap();
    }

    #[test]
    fn warp_opened_buffer_gpu_write_and_cpu_read_detection() {
        probe_opened_heaps(true);
    }

    #[test]
    #[ignore]
    fn card_opened_buffer_gpu_write_and_cpu_read_detection() {
        probe_opened_heaps(false);
    }

    /// Hardware probe: whether the pages of a section opened as a heap at a view of our own are held
    /// in physical memory by the open itself, or only by the working-set entries of its views.
    /// Windows' available and modified-list bytes are read at each step: a page that leaves every
    /// working set and is free to go shows in one of the two; a page held by the kernel shows in
    /// neither until the heap is let go (the control step).
    #[test]
    #[ignore]
    fn card_opened_section_view_trim_physical_memory() {
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows::Win32::System::Threading::GetCurrentProcess;
        let _serial = crate::serial();
        let dev0 = crate::card::probe::device(false);
        let dev: ID3D12Device3 = dev0.cast().unwrap();
        let luid = unsafe { dev0.GetAdapterLuid() };
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
        let adapter: IDXGIAdapter3 = unsafe { factory.EnumAdapterByLuid(luid) }.unwrap();
        let size: usize = 2 << 30;
        let touched = size / 4;
        let mb = |b: u64| (b >> 20) as i64;

        let sec = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE | SEC_COMMIT, (size as u64 >> 32) as u32, size as u32, None) }.unwrap();
        let game = unsafe { MapViewOfFile(sec, FILE_MAP_ALL_ACCESS, 0, 0, size) }.Value as usize;
        assert_ne!(game, 0);
        // The game's view: the first quarter written (each 4 KiB page its number), the rest never touched.
        for i in 0..touched / SYS_PAGE {
            unsafe { std::ptr::write_volatile((game + i * SYS_PAGE) as *mut u64, 0xa500_0000_0000_0000 | i as u64) };
        }
        unsafe { std::slice::from_raw_parts_mut((game + 2 * PAGE) as *mut u8, SYS_PAGE) }.fill(0xc3);

        let resident = |va: usize| -> i64 {
            if va == 0 {
                return -1;
            }
            let addrs: Vec<usize> = (va..va + size).step_by(16 * SYS_PAGE).collect();
            let n = crate::in_working_set(&addrs).iter().filter(|&&b| b).count();
            (n * 100 / addrs.len()) as i64
        };
        let drop_all = |va: usize| -> bool {
            let mut ok = true;
            for at in (va..va + size).step_by(32 << 20) {
                ok &= crate::drop_from_working_set(at, (32 << 20).min(va + size - at));
            }
            ok
        };
        let mut base: Option<i64> = None;
        let mut measure = |label: &str, view: usize| -> i64 {
            std::thread::sleep(Duration::from_millis(400));
            let out = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", "$m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory; \"$($m.AvailableBytes) $($m.ModifiedPageListBytes)\""])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            let v: Vec<u64> = text.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            assert_eq!(v.len(), 2, "counters read: {text:?}");
            let mut pmc = PROCESS_MEMORY_COUNTERS::default();
            let _ = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, size_of::<PROCESS_MEMORY_COUNTERS>() as u32) };
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut info) }.unwrap();
            let sum = mb(v[0]) + mb(v[1]);
            let b = *base.get_or_insert(sum);
            println!(
                "{label:<46} available {:>6} MB, modified {:>5} MB, sum vs start {:>+6} MB | process working set {:>5} MB, card shared segment {:>5} MB | resident: game view {:>3}%, our view {:>3}%",
                mb(v[0]),
                mb(v[1]),
                sum - b,
                mb(pmc.WorkingSetSize as u64),
                mb(info.CurrentUsage),
                resident(game),
                resident(view),
            );
            sum - b
        };

        let s0 = measure("0 section made, a quarter written", 0);
        let v = unsafe { MapViewOfFile3(sec, Some(GetCurrentProcess()), None, 0, 0, VIRTUAL_ALLOCATION_TYPE(0), PAGE_READWRITE.0, None) };
        let view = v.Value as usize;
        assert_ne!(view, 0);
        let s0b = measure("1 our view mapped (not opened)", view);
        let heap: ID3D12Heap = unsafe { dev.OpenExistingHeapFromAddress(v.Value) }.unwrap();
        let buf = placed_uav_buffer(&dev0, &heap, size as u64);
        let s1 = measure("2 opened as a heap at our view, buffer placed", view);
        let ok_view = drop_all(view);
        let s2 = measure("3 our view dropped from the working set", view);
        let ok_game = drop_all(game);
        let s3 = measure("4 the game's view dropped too", view);

        // The card reads the page the processor wrote, and writes one, with no view holding either.
        let got = unsafe {
            let d = &dev0;
            let queue: ID3D12CommandQueue = d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SYS_PAGE as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut back: Option<ID3D12Resource> = None;
            d.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back).unwrap();
            let back = back.unwrap();
            list.CopyBufferRegion(&back, 0, &buf, 2 * PAGE as u64, SYS_PAGE as u64);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let fence: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u8, SYS_PAGE).to_vec();
            back.Unmap(0, None);
            got
        };
        gpu_write_page1(&dev0, &buf);
        let card_read_ok = got.iter().all(|&b| b == 0xc3);
        let s4 = measure("5 card read one page and wrote one", view);
        let (game_after_card, view_after_card) = (resident(game), resident(view));

        drop(buf);
        drop(heap);
        std::thread::sleep(Duration::from_millis(1500));
        let s5 = measure("6 buffer and heap let go (control)", view);
        let card_write_seen = unsafe { std::ptr::read_volatile((game + PAGE) as *const u8) } == 0x5a;
        let bytes_kept = (0..touched / SYS_PAGE).step_by(97).filter(|i| !(PAGE / SYS_PAGE..PAGE / SYS_PAGE + 1).contains(i) && *i != 2 * PAGE / SYS_PAGE).all(|i| unsafe { std::ptr::read_volatile((game + i * SYS_PAGE) as *const u64) } == 0xa500_0000_0000_0000 | i as u64);
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as _ }) }.unwrap();
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: game as _ }) }.unwrap();
        unsafe { CloseHandle(sec) }.unwrap();
        let s6 = measure("7 views unmapped, section closed", 0);
        println!(
            "drops accepted: our view {ok_view}, game view {ok_game}; card read the processor's bytes: {card_read_ok}; processor read the card's write: {card_write_seen}; other bytes kept: {bytes_kept}; resident after the card's work: game view {game_after_card}%, our view {view_after_card}%"
        );
        println!(
            "sum (available + modified) vs start, MB: mapped {:+}, opened {:+}, our view dropped {:+}, both dropped {:+}, after card work {:+}, heap let go {:+}, closed {:+}",
            s0b - s0,
            s1 - s0,
            s2 - s0,
            s3 - s0,
            s4 - s0,
            s5 - s0,
            s6 - s0
        );
        assert!(card_read_ok && card_write_seen && bytes_kept);
    }

    #[test]
    fn detector_separates_untouched_and_cpu_touched_buffers_after_startup() {
        let _serial = crate::serial();
        let base = unsafe { VirtualAlloc(None, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 4 * PAGE) }.fill(0x33);
        {
            let mut s = crate::state();
            s.regions.push(crate::Region {
                base,
                size: 4 * PAGE,
                ty: 0x20003000,
                flags: 0x183,
                protect: 0x22004,
                kind: crate::Kind::CardResults,
                home: crate::Home::Plain,
                what: "coherent pool",
            });
            crate::sync_regions_cache(&s.regions);
        }
        *STATE.lock().unwrap() = Some(State::default());
        let now = Instant::now();
        let addrs_a = sample_addrs(base, PAGE);
        let addrs_b = sample_addrs(base + PAGE, PAGE);
        {
            let mut g = STATE.lock().unwrap();
            let st = g.as_mut().unwrap();
            for (k, (va, addrs)) in [(base, addrs_a), (base + PAGE, addrs_b)].into_iter().enumerate() {
                let n = addrs.len();
                st.max_buf_len = PAGE;
                st.buffers.push(WatchedBuf {
                    va,
                    len: PAGE,
                    what: "coherent pool",
                    uav_flag: true,
                    gpu_write_mask: 1,
                    created: now - Duration::from_secs(5),
                    created_in_world: false,
                    live: true,
                    dropped_initial: false,
                    dropped_world: false,
                    addrs,
                    pinned: vec![false; n],
                    ever_back: vec![false; n],
                    world_back: vec![false; n],
                    world_polls_seen: 0,
                    last_touch_secs: 0.0,
                });
                st.live_by_va.insert(va, k);
            }
        }
        let (sum0, _, _) = tick(now, false);
        assert_eq!((sum0.gpu_bufs_unpinned, sum0.gpu_bufs_untouched_ever), (2, 2));
        let _ = unsafe { std::ptr::read_volatile(base as *const u8) };
        let (sum1, _, _) = tick(now + Duration::from_millis(500), false);
        assert_eq!(sum1.gpu_bufs_untouched_ever, 1, "buffer A was touched during startup");

        let (sum2, _, _) = tick(now + Duration::from_secs(1), true);
        assert_eq!((sum2.gpu_bufs_untouched_world, sum2.gpu_bufs_touched_world), (2, 0));

        let _ = unsafe { std::ptr::read_volatile((base + PAGE + 128) as *const u8) };
        let (sum3, _, _) = tick(now + Duration::from_millis(1500), true);
        assert_eq!((sum3.gpu_bufs_untouched_world, sum3.gpu_bufs_touched_world), (1, 1));

        // Releasing buffer A retires it from live summary counts without double-counting.
        {
            let mut g = STATE.lock().unwrap();
            let st = g.as_mut().unwrap();
            st.live_by_va.remove(&base);
            st.buffers[0].live = false;
        }
        let (sum4, _, _) = tick(now + Duration::from_secs(2), true);
        assert_eq!((sum4.gpu_bufs_total, sum4.retired_gpu_bufs), (1, 1));

        *STATE.lock().unwrap() = None;
        {
            let mut s = crate::state();
            s.regions.retain(|r| r.base != base);
            crate::sync_regions_cache(&s.regions);
        }
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn gpu_write_hook_tags_non_uav_and_enclosing_buffers_only() {
        let _serial = crate::serial();
        let prev_enabled = ENABLED.swap(2, Ordering::SeqCst);
        let base = unsafe { VirtualAlloc(None, 6 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        {
            let mut s = crate::state();
            s.regions.push(crate::Region {
                base,
                size: 6 * PAGE,
                ty: 0x20003000,
                flags: 0x183,
                protect: 0x22004,
                kind: crate::Kind::CardResults,
                home: crate::Home::Plain,
                what: "coherent pool",
            });
            crate::sync_regions_cache(&s.regions);
        }
        *STATE.lock().unwrap() = Some(State::default());
        *SEEN_WRITES.write().unwrap() = None;

        // Enclosing 4-page non-UAV buffer, inner 1-page non-UAV sub-buffer, and separate unwritten 1-page buffer.
        buffer_made(base, 4 * PAGE, false, "coherent pool");
        buffer_made(base + PAGE, PAGE, false, "coherent pool");
        buffer_made(base + 5 * PAGE, PAGE, false, "coherent pool");

        // GPU copy write at page 3 (past the inner sub-buffer) must still tag the enclosing 4-page buffer.
        let _ = host::GPU_WRITE_HOOK.set(crate::note_gpu_write);
        (host::GPU_WRITE_HOOK.get().unwrap())((base + 3 * PAGE) as u64, 128, 2);

        {
            let g = STATE.lock().unwrap();
            let st = g.as_ref().unwrap();
            assert!(st.buffers[0].is_gpu_written(), "enclosing buffer tagged past shorter inner buffer");
            assert_eq!(st.buffers[0].gpu_write_mask, 1 << 2);
            assert!(!st.buffers[1].is_gpu_written(), "disjoint inner buffer stays unwritten");
            assert!(!st.buffers[2].is_gpu_written(), "unwritten coherent-pool buffer is not marked GPU-written");
        }

        *STATE.lock().unwrap() = None;
        *SEEN_WRITES.write().unwrap() = None;
        ENABLED.store(prev_enabled, Ordering::SeqCst);
        {
            let mut s = crate::state();
            s.regions.retain(|r| r.base != base);
            crate::sync_regions_cache(&s.regions);
        }
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }
}
