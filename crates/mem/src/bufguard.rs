//! Diagnostic read-vs-write page guard for GPU-written game buffers in PC memory
//! (`VICTORY_BUF_GUARD=<filter>`, default off).
//!
//! Unlike `bufdetect` (which uses `VirtualUnlock` and cannot tell a CPU read from a CPU write),
//! `bufguard` places `PAGE_NOACCESS` guards on the 4 KiB exclusive interior pages of GPU-written
//! buffers once their PC region/section has been opened for the card (`homes::is_opened`):
//! - First CPU **read** faults (`ExceptionInformation[0] == 0`) -> records buffer offset, source
//!   (`game`/`ours`/`other`), and faulting RIP, upgrades that 4 KiB page to `PAGE_READONLY`, and
//!   resumes execution.
//! - First CPU **write** faults (`ExceptionInformation[0] == 1`) -> records offset, source, and
//!   RIP, upgrades that 4 KiB page to `PAGE_READWRITE`, and resumes execution.
//! - Keyed to the first world present (`host::meter::world_secs()`): re-arms at world start (0 s
//!   of world, separating startup init from steady-state world) and periodically every 30 s of
//!   world (`VICTORY_BUF_GUARD_REARM_SECS`, default 30) while accumulating world stats so a late
//!   CPU read on a page previously opened by a CPU write is still caught.
//!
//! Pushes per-buffer observations and exact skip reasons into `crate::ownership` out of lock for
//! O1/O2 reconciliation against `bufdetect`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualProtect, VirtualQuery,
    MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER,
    MEM_REPLACE_PLACEHOLDER, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::ownership::{GuardStatus, GuardSync};

const SYS_PAGE: usize = 4096;
const TICK_EVERY: Duration = Duration::from_millis(500);
const DEFAULT_REARM_SECS: f64 = 30.0;
const DEFAULT_GRAPHICS_CHUNK_KB: usize = 4096; // 4 MiB/tick -> full 174 MiB swept in ~22 s with <0.1 ms GUARD lock holds
const MAX_RIPS_PER_PHASE: usize = 8;
const MAX_PART_RIPS: usize = 16;

const PFLAG_ARMED: u8 = 1 << 0;
const PFLAG_READ_GAME: u8 = 1 << 1;
const PFLAG_READ_OURS: u8 = 1 << 2;
const PFLAG_READ_OTHER: u8 = 1 << 3;
const PFLAG_WRITE_GAME: u8 = 1 << 4;
const PFLAG_WRITE_OURS: u8 = 1 << 5;
const PFLAG_WRITE_OTHER: u8 = 1 << 6;
const PFLAG_READ_ANY: u8 = PFLAG_READ_GAME | PFLAG_READ_OURS | PFLAG_READ_OTHER;
const PFLAG_WRITE_ANY: u8 = PFLAG_WRITE_GAME | PFLAG_WRITE_OURS | PFLAG_WRITE_OTHER;

const HELD_NOACCESS: u8 = 0;
const HELD_READONLY: u8 = 1;
const HELD_OPEN: u8 = 2;

const FILTER_POOL: u8 = 1 << 0;
const FILTER_AREA: u8 = 1 << 1;
const FILTER_COHERENT: u8 = 1 << 2;
const FILTER_GRAPHICS: u8 = 1 << 3;

static READ_FAULTS: host::Counter = host::Counter::new("mem: bufguard: first CPU read faults on guarded GPU-written buffer pages");
static WRITE_FAULTS: host::Counter = host::Counter::new("mem: bufguard: first CPU write faults on guarded GPU-written buffer pages");
static AGAIN: host::Counter = host::Counter::new("mem: bufguard: concurrent faults on a page another thread had just opened");
static ARMED_PAGES: host::Counter = host::Counter::new("mem: bufguard: 4 KiB pages armed with PAGE_NOACCESS");
static PROTECT_FAILED: host::Counter = host::Counter::new("mem: bufguard: VirtualProtect calls refused by Windows");
static WORLD_REARMS: host::Counter = host::Counter::new("mem: bufguard: world re-arm epochs triggered");
static REARM_MS: host::Counter = host::Counter::new("mem: bufguard: milliseconds spent arming and re-arming guarded pages");
static REARM_VP_CALLS: host::Counter = host::Counter::new("mem: bufguard: VirtualProtect calls issued during arm and re-arm passes");

/// Cached filter bitmask: `0` = uninitialized, `0x80` = off, `0x80 | mask` = enabled with `mask`.
static FILTER_CACHE: AtomicU8 = AtomicU8::new(0);
static IN_WORLD: AtomicBool = AtomicBool::new(false);

fn parse_filter(val: &str) -> u8 {
    let mut mask = 0u8;
    for tok in val.split(|c: char| c == ',' || c == '+' || c.is_ascii_whitespace()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" => {}
            // Default `=1` excludes `graphics heap` (descriptor tables and constants): arming
            // `PAGE_NOACCESS` on that live 174 MiB heap stalled present 1 on Win11. Use `all` or
            // `graphics` explicitly to include it.
            "1" => mask |= FILTER_POOL | FILTER_AREA | FILTER_COHERENT,
            "all" => mask |= FILTER_POOL | FILTER_AREA | FILTER_COHERENT | FILTER_GRAPHICS,
            "write-only-pool" | "pool" => mask |= FILTER_POOL,
            "area" | "placeholder" | "write-only-placeholder-area" => mask |= FILTER_AREA,
            "coherent" | "card-results" | "cardresults" => mask |= FILTER_COHERENT,
            "graphics" | "graphics-heap" => mask |= FILTER_GRAPHICS,
            _ => {}
        }
    }
    mask
}

#[inline]
fn filter_mask() -> u8 {
    let v = FILTER_CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v & 0x7f;
    }
    let mask = std::env::var("VICTORY_BUF_GUARD").ok().map_or(0, |s| parse_filter(&s));
    FILTER_CACHE.store(0x80 | mask, Ordering::Relaxed);
    mask
}

/// Tests of other modules: set the cached filter (`0x80` = off) and get the previous value back.
#[cfg(test)]
pub(crate) fn swap_filter_for_test(v: u8) -> u8 {
    FILTER_CACHE.swap(v, Ordering::SeqCst)
}

#[inline]
pub fn on() -> bool {
    filter_mask() != 0
}

fn min_bytes() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_BUF_GUARD_MIN_KB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .saturating_mul(1024)
            .max(SYS_PAGE)
    })
}

fn rearm_secs() -> f64 {
    static SECS: OnceLock<f64> = OnceLock::new();
    *SECS.get_or_init(|| {
        std::env::var("VICTORY_BUF_GUARD_REARM_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 1.0)
            .unwrap_or(DEFAULT_REARM_SECS)
    })
}

fn graphics_chunk_bytes() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("VICTORY_BUF_GUARD_CHUNK_KB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_GRAPHICS_CHUNK_KB)
            .saturating_mul(1024)
            .max(crate::pages::PAGE)
            .next_multiple_of(crate::pages::PAGE)
    })
}

#[inline]
fn is_graphics_heap(what: &str) -> bool {
    what.starts_with("graphics heap")
}

fn matches_region(mask: u8, what: &str) -> bool {
    match what {
        "write-only pool" => mask & FILTER_POOL != 0,
        "write-only placeholder area" => mask & FILTER_AREA != 0,
        "coherent pool" | "graphics read-write commit" => mask & FILTER_COHERENT != 0,
        s if s.starts_with("graphics heap") => mask & FILTER_GRAPHICS != 0,
        // Never guard streaming pool views / GPU windows (DirectStorage / kernel I/O targets).
        _ => false,
    }
}

/// Regions backed by a pagefile section when `VICTORY_BUF_GUARD` watches them: `base -> HANDLE`.
/// Hardware probe (`card_opened_buffer_page_guard_gpu_write_and_cpu_rw_trap`) proved Windows
/// refuses `VirtualProtect` on `OpenExistingHeapFromAddress` (ERROR_INVALID_PARAMETER `0x57`),
/// whereas `OpenExistingHeapFromFileMapping` accepts `PAGE_NOACCESS`/`PAGE_READONLY` cleanly
/// while GPU DMA over GART continues uninterrupted.
static SECTION_BACKING: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Whether a `Plain` / `WriteOnlyPool` region of class `what` should be backed by a pagefile
/// section so `bufguard` can open it via `OpenExistingHeapFromFileMapping` and use `VirtualProtect`.
pub(crate) fn wants_section_backing(what: &str) -> bool {
    let mask = filter_mask();
    mask != 0 && matches_region(mask, what)
}

/// Map a newly created pagefile section of `size` bytes into the Windows placeholder at `va`
/// (`MEM_REPLACE_PLACEHOLDER`) and record its handle for `homes.rs::region_home`.
pub(crate) fn map_section_into_placeholder(va: usize, size: usize) -> bool {
    let h = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE | SEC_COMMIT,
            ((size as u64) >> 32) as u32,
            size as u32,
            None,
        )
    };
    let Ok(h) = h else {
        return false;
    };
    let view = unsafe {
        MapViewOfFile3(
            h,
            Some(GetCurrentProcess()),
            Some(va as _),
            0,
            size,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE.0,
            None,
        )
    };
    if view.Value as usize != va {
        let _ = unsafe { CloseHandle(h) };
        return false;
    }
    SECTION_BACKING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(va, h.0 as usize);
    true
}

/// Section handle backing `base`, if `map_section_into_placeholder` allocated it.
pub(crate) fn section_for(base: usize) -> Option<usize> {
    SECTION_BACKING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&base).copied())
}

/// Lifetime `(reads, writes)` observed by `bufguard` for a live guarded buffer at `va`
/// (used by O3c/O3d when `VICTORY_BUF_GUARD` is also enabled so both never double-protect).
pub(crate) fn observed_stats(va: usize) -> Option<(u64, u64)> {
    if !on() {
        return None;
    }
    let g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let t = g.as_ref()?;
    let &idx = t.live_by_va.get(&va)?;
    let b = t.buffers.get(idx)?;
    if !b.live || b.status != GuardStatus::Guarded {
        return None;
    }
    let reads: u64 = b.ever.read_src.iter().map(|&x| x as u64).sum();
    let writes: u64 = b.ever.write_src.iter().map(|&x| x as u64).sum();
    Some((reads, writes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    GpuOnly,
    CpuWriteOnly,
    CpuReadback,
    CpuReadWrite,
}

#[derive(Clone, Copy, Debug)]
struct RipSample {
    rip: usize,
    is_write: bool,
    src: u8,
    offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct PhaseStats {
    read_pages: u32,
    write_pages: u32,
    read_src: [u32; 3],
    write_src: [u32; 3],
    min_read_off: usize,
    max_read_off: usize,
    min_write_off: usize,
    max_write_off: usize,
    rips: [RipSample; MAX_RIPS_PER_PHASE],
    rip_count: u8,
}

impl Default for PhaseStats {
    fn default() -> Self {
        Self {
            read_pages: 0,
            write_pages: 0,
            read_src: [0; 3],
            write_src: [0; 3],
            min_read_off: usize::MAX,
            max_read_off: 0,
            min_write_off: usize::MAX,
            max_write_off: 0,
            rips: [RipSample { rip: 0, is_write: false, src: 0, offset: 0 }; MAX_RIPS_PER_PHASE],
            rip_count: 0,
        }
    }
}

impl PhaseStats {
    fn record(&mut self, is_write: bool, src: usize, offset: usize, rip: usize) {
        let s = src.min(2);
        if is_write {
            self.write_pages = self.write_pages.saturating_add(1);
            self.write_src[s] = self.write_src[s].saturating_add(1);
            self.min_write_off = self.min_write_off.min(offset);
            self.max_write_off = self.max_write_off.max(offset);
        } else {
            self.read_pages = self.read_pages.saturating_add(1);
            self.read_src[s] = self.read_src[s].saturating_add(1);
            self.min_read_off = self.min_read_off.min(offset);
            self.max_read_off = self.max_read_off.max(offset);
        }
        let n = self.rip_count as usize;
        for i in 0..n {
            if self.rips[i].rip == rip && self.rips[i].is_write == is_write {
                return;
            }
        }
        if n < MAX_RIPS_PER_PHASE {
            self.rips[n] = RipSample { rip, is_write, src: s as u8, offset };
            self.rip_count = (n + 1) as u8;
        }
    }

    fn class(&self) -> Class {
        match (self.read_pages > 0, self.write_pages > 0) {
            (false, false) => Class::GpuOnly,
            (false, true) => Class::CpuWriteOnly,
            (true, false) => Class::CpuReadback,
            (true, true) => Class::CpuReadWrite,
        }
    }
}

#[derive(Clone, Copy)]
struct PageEntry {
    buf_idx: u32,
    held: u8,
}

#[derive(Clone, Copy, Debug)]
struct PartRip {
    rip: usize,
    src: u8,
    offset: usize,
    hits: u32,
}

#[derive(Clone, Debug)]
struct PartBreakdown {
    base: usize,
    end: usize,
    what: &'static str,
    read_src: [u64; 3],
    write_src: [u64; 3],
    min_read_off: usize,
    max_read_off: usize,
    min_write_off: usize,
    max_write_off: usize,
    read_rips: Vec<PartRip>,
    write_rips: Vec<PartRip>,
}

impl PartBreakdown {
    fn new(base: usize, end: usize, what: &'static str) -> Self {
        Self {
            base,
            end,
            what,
            read_src: [0; 3],
            write_src: [0; 3],
            min_read_off: usize::MAX,
            max_read_off: 0,
            min_write_off: usize::MAX,
            max_write_off: 0,
            read_rips: Vec::new(),
            write_rips: Vec::new(),
        }
    }

    fn record(&mut self, is_write: bool, src: usize, offset: usize, rip: usize) {
        let s = src.min(2);
        let rips = if is_write {
            self.write_src[s] = self.write_src[s].saturating_add(1);
            self.min_write_off = self.min_write_off.min(offset);
            self.max_write_off = self.max_write_off.max(offset);
            &mut self.write_rips
        } else {
            self.read_src[s] = self.read_src[s].saturating_add(1);
            self.min_read_off = self.min_read_off.min(offset);
            self.max_read_off = self.max_read_off.max(offset);
            &mut self.read_rips
        };
        if let Some(e) = rips.iter_mut().find(|r| r.rip == rip) {
            e.hits = e.hits.saturating_add(1);
            return;
        }
        if rips.len() < MAX_PART_RIPS {
            rips.push(PartRip { rip, src: s as u8, offset, hits: 1 });
        }
    }
}

#[derive(Clone, Debug)]
struct GraphicsBreakdown {
    base: usize,
    page_flags: Vec<u8>,
    parts: Vec<PartBreakdown>,
    sweeps_completed: u32,
}

impl GraphicsBreakdown {
    fn new(lo: usize, hi: usize, fallback_what: &'static str, regions: &[crate::Region]) -> Self {
        let mut parts: Vec<PartBreakdown> = regions
            .iter()
            .filter(|r| r.home == crate::Home::Part && r.base < hi && r.base.saturating_add(r.size) > lo)
            .map(|r| {
                let plo = r.base.max(lo);
                let phi = r.base.saturating_add(r.size).min(hi);
                PartBreakdown::new(plo, phi, r.what)
            })
            .collect();
        parts.sort_by_key(|p| p.base);
        if parts.is_empty() {
            parts.push(PartBreakdown::new(lo, hi, fallback_what));
        }
        Self {
            base: lo,
            page_flags: vec![0u8; hi.saturating_sub(lo) / SYS_PAGE],
            parts,
            sweeps_completed: 0,
        }
    }

    fn mark_armed(&mut self, page: usize) {
        if page >= self.base {
            let i = (page - self.base) / SYS_PAGE;
            if let Some(f) = self.page_flags.get_mut(i) {
                *f |= PFLAG_ARMED;
            }
        }
    }

    fn record_fault(&mut self, at: usize, is_write: bool, src: usize, rip: usize) {
        let page = at & !(SYS_PAGE - 1);
        if page >= self.base {
            let i = (page - self.base) / SYS_PAGE;
            if let Some(f) = self.page_flags.get_mut(i) {
                let bit = match (is_write, src.min(2)) {
                    (false, 0) => PFLAG_READ_GAME,
                    (false, 1) => PFLAG_READ_OURS,
                    (false, _) => PFLAG_READ_OTHER,
                    (true, 0) => PFLAG_WRITE_GAME,
                    (true, 1) => PFLAG_WRITE_OURS,
                    (true, _) => PFLAG_WRITE_OTHER,
                };
                *f |= bit;
            }
        }
        if let Some(p) = self.parts.iter_mut().find(|p| at >= p.base && at < p.end) {
            p.record(is_write, src, at - p.base, rip);
        }
    }

    fn format_lines(&self, total_armed_pages: usize) -> Vec<String> {
        let total_pages = self.page_flags.len();
        let mut out = Vec::with_capacity(self.parts.len() * 3 + 1);
        out.push(format!(
            "mem bufguard graphics-heap parts (world, sweeps {}, armed {}/{} pages = {} MB):",
            self.sweeps_completed,
            total_armed_pages,
            total_pages,
            (total_armed_pages * SYS_PAGE) >> 20,
        ));
        let fmt_rips = |rips: &[PartRip], tag: char| -> String {
            let mut sorted = rips.to_vec();
            sorted.sort_unstable_by_key(|r| std::cmp::Reverse(r.hits));
            sorted
                .into_iter()
                .take(6)
                .map(|r| {
                    format!(
                        "{}x {tag}@{}({}+off {:#x})",
                        r.hits,
                        host::place(r.rip),
                        ["game", "ours", "other"][r.src as usize],
                        r.offset
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        for p in &self.parts {
            let i0 = p.base.saturating_sub(self.base) / SYS_PAGE;
            let i1 = (p.end.saturating_sub(self.base) / SYS_PAGE).min(self.page_flags.len());
            let mut armed = 0usize;
            let mut gpu_only = 0usize;
            let mut cpu_wo = 0usize;
            let mut cpu_ro = 0usize;
            let mut cpu_rw = 0usize;
            for &f in &self.page_flags[i0..i1] {
                if f & PFLAG_ARMED == 0 {
                    continue;
                }
                armed += 1;
                match (f & PFLAG_READ_ANY != 0, f & PFLAG_WRITE_ANY != 0) {
                    (false, false) => gpu_only += 1,
                    (false, true) => cpu_wo += 1,
                    (true, false) => cpu_ro += 1,
                    (true, true) => cpu_rw += 1,
                }
            }
            let mb = |pg: usize| (pg * SYS_PAGE) as f64 / (1024.0 * 1024.0);
            let r_off = if p.min_read_off <= p.max_read_off {
                format!("{:#x}..{:#x}", p.min_read_off, p.max_read_off)
            } else {
                "none".into()
            };
            let w_off = if p.min_write_off <= p.max_write_off {
                format!("{:#x}..{:#x}", p.min_write_off, p.max_write_off)
            } else {
                "none".into()
            };
            out.push(format!(
                "  - {} ({} MB, armed {}/{} pages): gpu-only {} ({:.1} MB), cpu-wo {} ({:.1} MB), cpu-ro {} ({:.1} MB), cpu-rw {} ({:.1} MB) | faults R(g/o/x) {}/{}/{}, W(g/o/x) {}/{}/{} | read_off {} | write_off {}",
                p.what,
                (p.end - p.base) >> 20,
                armed,
                i1.saturating_sub(i0),
                gpu_only,
                mb(gpu_only),
                cpu_wo,
                mb(cpu_wo),
                cpu_ro,
                mb(cpu_ro),
                cpu_rw,
                mb(cpu_rw),
                p.read_src[0],
                p.read_src[1],
                p.read_src[2],
                p.write_src[0],
                p.write_src[1],
                p.write_src[2],
                r_off,
                w_off,
            ));
            if !p.read_rips.is_empty() {
                out.push(format!("      read RIPs: [{}]", fmt_rips(&p.read_rips, 'R')));
            }
            if !p.write_rips.is_empty() {
                out.push(format!("      write RIPs: [{}]", fmt_rips(&p.write_rips, 'W')));
            }
        }
        out
    }
}

struct GuardedBuf {
    va: usize,
    len: usize,
    what: &'static str,
    uav_flag: bool,
    gpu_write_mask: u8,
    live: bool,
    status: GuardStatus,
    armed_initial: bool,
    armed_world: bool,
    last_rearm_epoch: u32,
    rearm_count: u32,
    guard_lo: usize,
    guard_hi: usize,
    /// Next VA for chunked arming/re-arming (`graphics heap*` buffers); `0` when idle.
    chunk_cursor: usize,
    /// Optional per-part R/W breakdown for `graphics heap*` buffers.
    graphics: Option<GraphicsBreakdown>,
    ever: PhaseStats,
    world: PhaseStats,
    last_seen_faults: u64,
    last_touch_secs: f64,
}

impl GuardedBuf {
    fn is_gpu_written(&self) -> bool {
        self.uav_flag || self.gpu_write_mask != 0
    }

    fn armed_pages(&self) -> usize {
        self.guard_hi.saturating_sub(self.guard_lo) / SYS_PAGE
    }

    fn refresh_last_touch(&mut self, now_secs: f64) {
        let total = (self.ever.read_pages as u64).saturating_add(self.ever.write_pages as u64);
        if total > self.last_seen_faults {
            self.last_seen_faults = total;
            if now_secs > self.last_touch_secs {
                self.last_touch_secs = now_secs;
            }
        }
    }

    fn to_sync(&self) -> GuardSync {
        let u32_to_u64 = |a: [u32; 3]| [a[0] as u64, a[1] as u64, a[2] as u64];
        GuardSync {
            va: self.va,
            len: self.len,
            what: self.what,
            uav_flag: self.uav_flag,
            gpu_write_mask: self.gpu_write_mask,
            live: self.live,
            status: self.status,
            guard_lo: self.guard_lo,
            guard_hi: self.guard_hi,
            rearm_count: self.rearm_count,
            armed_world: self.armed_world,
            ever_reads: u32_to_u64(self.ever.read_src),
            ever_writes: u32_to_u64(self.ever.write_src),
            world_reads: u32_to_u64(self.world.read_src),
            world_writes: u32_to_u64(self.world.write_src),
            last_touch_secs: self.last_touch_secs,
        }
    }
}

#[derive(Default)]
struct GuardTable {
    buffers: Vec<GuardedBuf>,
    live_by_va: BTreeMap<usize, usize>,
    max_buf_len: usize,
    pages: HashMap<usize, PageEntry>,
    world_epoch: u32,
}

static GUARD: Mutex<Option<GuardTable>> = Mutex::new(None);
static REGISTER_EXIT: Once = Once::new();

fn install_veh() {
    static HANDLER: Once = Once::new();
    HANDLER.call_once(|| unsafe {
        crate::residue::our_image();
        // Install with first = 1 (after host::crash::install) so guarded buffer faults are
        // settled before crash::first_chance sees them.
        AddVectoredExceptionHandler(1, Some(bufguard_hit));
    });
}

fn protect(va: usize, len: usize, p: PAGE_PROTECTION_FLAGS) -> bool {
    if p == PAGE_NOACCESS {
        crate::source_regions::invalidate(va, len);
    }
    let mut old = PAGE_PROTECTION_FLAGS(0);
    unsafe { VirtualProtect(va as _, len, p, &mut old) }.is_ok()
}

fn protection(va: usize) -> (bool, PAGE_PROTECTION_FLAGS) {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of_val(&m)) };
    (n != 0 && m.State == MEM_COMMIT, m.Protect)
}

unsafe extern "system" fn bufguard_hit(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0)
        || r.NumberParameters < 2
        || r.ExceptionInformation[0] > 1
    {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let is_write = r.ExceptionInformation[0] == 1;
    let at = r.ExceptionInformation[1];
    let page = at & !(SYS_PAGE - 1);
    let rip = r.ExceptionAddress as usize;
    let src = crate::watch::source(rip);
    let in_world = IN_WORLD.load(Ordering::Relaxed);

    let Ok(mut g) = GUARD.lock() else { return 0 };
    let Some(t) = g.as_mut() else { return 0 };
    let Some(&entry) = t.pages.get(&page) else { return 0 };

    let next = match (entry.held, is_write) {
        (HELD_NOACCESS, false) => Some((PAGE_READONLY, HELD_READONLY)),
        (HELD_NOACCESS | HELD_READONLY, true) => Some((PAGE_READWRITE, HELD_OPEN)),
        _ => None,
    };

    let Some((prot, new_held)) = next else {
        drop(g);
        let (committed, now) = protection(page);
        if committed && (now == PAGE_READWRITE || (!is_write && now == PAGE_READONLY)) {
            AGAIN.hit();
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
        return 0;
    };

    if !protect(page, SYS_PAGE, prot) {
        t.pages.remove(&page);
        PROTECT_FAILED.hit();
        return 0;
    }

    if let Some(e) = t.pages.get_mut(&page) {
        e.held = new_held;
    }
    if let Some(b) = t.buffers.get_mut(entry.buf_idx as usize) {
        let off = at.saturating_sub(b.va);
        b.ever.record(is_write, src, off, rip);
        if in_world && b.armed_world {
            b.world.record(is_write, src, off, rip);
            if let Some(gb) = b.graphics.as_mut() {
                gb.record_fault(at, is_write, src, rip);
            }
        }
    }
    drop(g);

    if is_write {
        WRITE_FAULTS.hit();
    } else {
        READ_FAULTS.hit();
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

/// Disarm all guarded 4 KiB pages owned by buffer `idx`, restoring `PAGE_READWRITE`.
fn disarm_buffer(t: &mut GuardTable, idx: usize) {
    let (lo, hi) = {
        let b = &mut t.buffers[idx];
        let r = (b.guard_lo, b.guard_hi);
        b.guard_lo = 0;
        b.guard_hi = 0;
        r
    };
    if hi <= lo {
        return;
    }
    let idx_u32 = idx as u32;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let flush = |start: &mut usize, len: &mut usize| {
        if *len != 0 {
            let _ = protect(*start, *len, PAGE_READWRITE);
            *start = 0;
            *len = 0;
        }
    };
    for p in (lo..hi).step_by(SYS_PAGE) {
        let owned = t.pages.get(&p).is_some_and(|e| e.buf_idx == idx_u32);
        if !owned {
            flush(&mut run_start, &mut run_len);
            continue;
        }
        let e = t.pages.remove(&p).unwrap();
        if e.held != HELD_OPEN {
            let same_chunk = (p & !(crate::pages::PAGE - 1)) == (run_start & !(crate::pages::PAGE - 1));
            if run_len != 0 && run_start + run_len == p && same_chunk {
                run_len += SYS_PAGE;
            } else {
                flush(&mut run_start, &mut run_len);
                run_start = p;
                run_len = SYS_PAGE;
            }
        } else {
            flush(&mut run_start, &mut run_len);
        }
    }
    flush(&mut run_start, &mut run_len);
}

/// Record a PC-memory buffer created by the game (`resources::buffer_made`).
/// Tracks all PC-memory buffers (including skipped ones) so `crate::ownership` gets exact skip
/// reasons for O2 reconciliation against `bufdetect`.
pub(crate) fn buffer_made(va: usize, byte_len: usize, uav_flag: bool, what: &'static str) {
    let mask = filter_mask();
    if mask == 0 || byte_len == 0 {
        return;
    }
    let init_status = if !matches_region(mask, what) {
        GuardStatus::SkippedFiltered
    } else if byte_len < min_bytes() {
        GuardStatus::SkippedSmall
    } else {
        GuardStatus::Pending
    };
    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(Default::default);
    t.max_buf_len = t.max_buf_len.max(byte_len);
    if let Some(&old) = t.live_by_va.get(&va) {
        t.buffers[old].live = false;
        disarm_buffer(t, old);
    }
    let idx = t.buffers.len();
    t.buffers.push(GuardedBuf {
        va,
        len: byte_len,
        what,
        uav_flag,
        gpu_write_mask: 0,
        live: true,
        status: init_status,
        armed_initial: false,
        armed_world: false,
        last_rearm_epoch: 0,
        rearm_count: 0,
        guard_lo: 0,
        guard_hi: 0,
        chunk_cursor: 0,
        graphics: None,
        ever: PhaseStats::default(),
        world: PhaseStats::default(),
        last_seen_faults: 0,
        last_touch_secs: 0.0,
    });
    t.live_by_va.insert(va, idx);
}

/// Disarm and retire a buffer when released (`resources::resource_released`).
pub(crate) fn buffer_released(va: usize) {
    if !on() {
        return;
    }
    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.as_mut() {
        if let Some(idx) = t.live_by_va.remove(&va) {
            t.buffers[idx].live = false;
            disarm_buffer(t, idx);
        }
    }
}

/// Unmap and close any `map_section_into_placeholder` backing in `[addr, addr + len)` on a
/// `MEM_RELEASE` free (`lib.rs::freed` / `card.rs::release`), preserving the reservation
/// placeholder so the caller's subsequent `VirtualFree(..., MEM_RELEASE)` succeeds cleanly even
/// when `bufguard` itself is off or slab heaps still hold separate views of the section.
pub(crate) fn release_section_backing(addr: usize, len: usize) {
    if len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let dead: Vec<(usize, usize)> = {
        let mut g = SECTION_BACKING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_mut() else { return };
        let keys: Vec<usize> = m.keys().copied().filter(|&b| b >= addr && b < end).collect();
        keys.into_iter().filter_map(|b| m.remove(&b).map(|h| (b, h))).collect()
    };
    for (b, h) in dead {
        unsafe {
            let _ = UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS { Value: b as _ },
                MEM_PRESERVE_PLACEHOLDER,
            );
            let _ = CloseHandle(HANDLE(h as _));
        }
    }
}

/// Disarm and retire any buffers inside a `VirtualFree`'d range `[addr, addr + len)`.
pub(crate) fn range_freed(addr: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let end = addr.saturating_add(len);
    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.as_mut() {
        let keys: Vec<usize> = t.live_by_va.range(addr..end).map(|(&k, _)| k).collect();
        for k in keys {
            if let Some(idx) = t.live_by_va.remove(&k) {
                t.buffers[idx].live = false;
                disarm_buffer(t, idx);
            }
        }
        // Also strip any page entries still inside `[addr, end)` before Windows frees the range.
        let stale: Vec<usize> = t.pages.keys().copied().filter(|&p| p >= addr && p < end).collect();
        for p in stale {
            if let Some(e) = t.pages.remove(&p) {
                if e.held != HELD_OPEN {
                    let _ = protect(p, SYS_PAGE, PAGE_READWRITE);
                }
            }
        }
    }
}

/// Record a GPU write targeting `[va, va + len)` (`host::GPU_WRITE_HOOK` / `homes.rs`).
pub fn note_gpu_write(va: u64, len: u64, kind: u8) {
    if !on() || va == 0 {
        return;
    }
    let va = va as usize;
    let span = (len as usize).max(SYS_PAGE).min(256 << 20);
    let bit = 1u8 << kind.min(7);
    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_mut() else { return };
    if t.max_buf_len == 0 {
        return;
    }
    for (&b_va, &idx) in t.live_by_va.range(..va.saturating_add(span)).rev() {
        if va.saturating_sub(b_va) >= t.max_buf_len {
            break;
        }
        let b = &mut t.buffers[idx];
        if b_va + b.len <= va {
            continue;
        }
        b.gpu_write_mask |= bit;
    }
}

/// Compute the 4 KiB-aligned interior `[lo, hi)` wholly inside `[va, va + len)` and not
/// overlapping any other live buffer's 4 KiB pages, or the exact `GuardStatus` skip reason.
fn exclusive_interior(t: &GuardTable, idx: usize) -> Result<(usize, usize), GuardStatus> {
    let b = &t.buffers[idx];
    let mut lo = b.va.next_multiple_of(SYS_PAGE);
    let mut hi = b.va.saturating_add(b.len) & !(SYS_PAGE - 1);
    if hi <= lo {
        return Err(GuardStatus::SkippedNoInterior);
    }
    // Trim away any 4 KiB page that overlaps another live buffer (neighbor or sub-buffer).
    for (&o_va, &o_idx) in t.live_by_va.range(..hi).rev() {
        if o_idx == idx {
            continue;
        }
        if lo.saturating_sub(o_va) >= t.max_buf_len {
            break;
        }
        let o = &t.buffers[o_idx];
        let o_lo = o_va & !(SYS_PAGE - 1);
        let o_hi = o_va.saturating_add(o.len).next_multiple_of(SYS_PAGE);
        if o_hi <= lo || o_lo >= hi {
            continue;
        }
        // If another buffer covers our interior, trim from the nearer end; if nested completely, skip.
        if o_lo <= lo && o_hi >= hi {
            return Err(GuardStatus::SkippedNoInterior);
        }
        if o_lo <= lo {
            lo = o_hi.min(hi);
        } else if o_hi >= hi {
            hi = o_lo.max(lo);
        } else {
            // Another buffer sits strictly inside `[lo, hi)`: skip this enclosing arena to avoid
            // trapping sub-allocations on a mixed arena.
            return Err(GuardStatus::SkippedNestedArena);
        }
    }
    if hi <= lo { Err(GuardStatus::SkippedNoInterior) } else { Ok((lo, hi)) }
}

/// Arm or re-arm buffer `idx` over `[lo, hi)` with `PAGE_NOACCESS`. Caller holds `GUARD`.
/// Returns `(newly_armed_pages, already_armed_pages, virtual_protect_calls)`.
fn arm_buffer(t: &mut GuardTable, idx: usize, lo: usize, hi: usize, target_epoch: u32) -> (usize, usize, usize) {
    if hi <= lo {
        t.buffers[idx].status = GuardStatus::SkippedNoInterior;
        return (0, 0, 0);
    }
    if t.buffers[idx].guard_hi > t.buffers[idx].guard_lo
        && (t.buffers[idx].guard_lo != lo || t.buffers[idx].guard_hi != hi)
    {
        disarm_buffer(t, idx);
    }
    install_veh();
    let idx_u32 = idx as u32;
    // Register page entries BEFORE calling VirtualProtect so a concurrent thread faulting
    // immediately after VirtualProtect already sees the entry in `t.pages`. Pages already held
    // at `HELD_NOACCESS` for this buffer need no redundant VirtualProtect syscall.
    let mut already_armed = 0usize;
    let mut to_protect = Vec::new();
    for p in (lo..hi).step_by(SYS_PAGE) {
        match t.pages.get(&p) {
            Some(e) if e.buf_idx == idx_u32 && e.held == HELD_NOACCESS => {
                already_armed += 1;
            }
            None => {
                t.pages.insert(p, PageEntry { buf_idx: idx_u32, held: HELD_NOACCESS });
                to_protect.push(p);
            }
            Some(e) if e.buf_idx == idx_u32 => {
                t.pages.insert(p, PageEntry { buf_idx: idx_u32, held: HELD_NOACCESS });
                to_protect.push(p);
            }
            Some(_) => {}
        }
    }
    // Protect contiguous runs capped to 64 KiB (`PAGE`) chunks so VirtualProtect never spans
    // across two adjacent `MapViewOfFile3` placeholder views (separate VADs); roll back any chunk
    // Windows refuses to protect.
    let mut newly_armed = 0usize;
    let mut vp_calls = 0usize;
    let mut i = 0;
    while i < to_protect.len() {
        let start = to_protect[i];
        let chunk = start & !(crate::pages::PAGE - 1);
        let mut j = i + 1;
        while j < to_protect.len()
            && to_protect[j] == start + (j - i) * SYS_PAGE
            && (to_protect[j] & !(crate::pages::PAGE - 1)) == chunk
        {
            j += 1;
        }
        let run_pages = j - i;
        vp_calls += 1;
        if protect(start, run_pages * SYS_PAGE, PAGE_NOACCESS) {
            newly_armed += run_pages;
        } else {
            PROTECT_FAILED.hit();
            for &p in &to_protect[i..j] {
                t.pages.remove(&p);
            }
        }
        i = j;
    }
    let total_armed = already_armed + newly_armed;
    let b = &mut t.buffers[idx];
    if total_armed > 0 {
        b.guard_lo = lo;
        b.guard_hi = hi;
        b.armed_initial = true;
        b.status = GuardStatus::Guarded;
        if target_epoch >= 1 && !b.armed_world {
            // First world entry: start world counters clean while keeping lifetime (`ever`) intact.
            b.world = PhaseStats::default();
            b.armed_world = true;
        }
        b.last_rearm_epoch = target_epoch;
        b.rearm_count = b.rearm_count.saturating_add(1);
        if newly_armed > 0 {
            ARMED_PAGES.add(newly_armed as u64);
        }
    } else {
        b.status = GuardStatus::ProtectFailed;
    }
    (newly_armed, already_armed, vp_calls)
}

/// Arm or re-arm one 64 KiB-capped subrange `[sub_lo, sub_hi)` of a chunked `graphics heap*`
/// buffer whose full interior is `[lo, hi)`. Caller holds `GUARD` only for this single subrange
/// (~0.02 ms), preventing lock stalls on concurrent render-thread faults.
fn arm_buffer_subrange(
    t: &mut GuardTable,
    idx: usize,
    lo: usize,
    hi: usize,
    sub_lo: usize,
    sub_hi: usize,
    target_epoch: u32,
) -> (usize, usize, usize) {
    if sub_hi <= sub_lo || hi <= lo {
        return (0, 0, 0);
    }
    install_veh();
    let idx_u32 = idx as u32;
    let mut already_armed = 0usize;
    let mut to_protect = Vec::new();
    for p in (sub_lo..sub_hi).step_by(SYS_PAGE) {
        match t.pages.get(&p) {
            Some(e) if e.buf_idx == idx_u32 && e.held == HELD_NOACCESS => {
                already_armed += 1;
            }
            None => {
                t.pages.insert(p, PageEntry { buf_idx: idx_u32, held: HELD_NOACCESS });
                to_protect.push(p);
            }
            Some(e) if e.buf_idx == idx_u32 => {
                t.pages.insert(p, PageEntry { buf_idx: idx_u32, held: HELD_NOACCESS });
                to_protect.push(p);
            }
            Some(_) => {}
        }
    }
    let mut newly_armed = 0usize;
    let mut vp_calls = 0usize;
    let mut armed_ok: Vec<usize> = Vec::with_capacity(to_protect.len() + already_armed);
    if already_armed > 0 {
        for p in (sub_lo..sub_hi).step_by(SYS_PAGE) {
            if t.pages.get(&p).is_some_and(|e| e.buf_idx == idx_u32 && e.held == HELD_NOACCESS) && !to_protect.contains(&p) {
                armed_ok.push(p);
            }
        }
    }
    let mut i = 0;
    while i < to_protect.len() {
        let start = to_protect[i];
        let chunk = start & !(crate::pages::PAGE - 1);
        let mut j = i + 1;
        while j < to_protect.len()
            && to_protect[j] == start + (j - i) * SYS_PAGE
            && (to_protect[j] & !(crate::pages::PAGE - 1)) == chunk
        {
            j += 1;
        }
        let run_pages = j - i;
        vp_calls += 1;
        if protect(start, run_pages * SYS_PAGE, PAGE_NOACCESS) {
            newly_armed += run_pages;
            armed_ok.extend_from_slice(&to_protect[i..j]);
        } else {
            PROTECT_FAILED.hit();
            for &p in &to_protect[i..j] {
                t.pages.remove(&p);
            }
        }
        i = j;
    }
    let b = &mut t.buffers[idx];
    if !armed_ok.is_empty() {
        b.guard_lo = lo;
        b.guard_hi = hi;
        b.armed_initial = true;
        b.status = GuardStatus::Guarded;
        if target_epoch >= 1 && !b.armed_world {
            b.world = PhaseStats::default();
            b.armed_world = true;
        }
        if let Some(gb) = b.graphics.as_mut() {
            for p in armed_ok {
                gb.mark_armed(p);
            }
        }
        if newly_armed > 0 {
            ARMED_PAGES.add(newly_armed as u64);
        }
    }
    (newly_armed, already_armed, vp_calls)
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Summary {
    pub live_guarded: usize,
    pub live_mb: u64,
    pub gpu_only: usize,
    pub gpu_only_mb: u64,
    pub write_only: usize,
    pub write_only_mb: u64,
    pub readback: usize,
    pub readback_mb: u64,
    pub read_write: usize,
    pub read_write_mb: u64,
    pub small_skipped: usize,
    pub small_skipped_kb: u64,
    pub world_epoch: u32,
    pub caller_reads: [u64; 3],
    pub caller_writes: [u64; 3],
}

fn summarize(in_world: bool) -> (Summary, String, Vec<String>) {
    summarize_opt(in_world, false)
}

fn summarize_opt(in_world: bool, try_only: bool) -> (Summary, String, Vec<String>) {
    let g = if try_only {
        match GUARD.try_lock() {
            Ok(g) => g,
            Err(_) => return (Summary::default(), String::new(), Vec::new()),
        }
    } else {
        GUARD.lock().unwrap_or_else(|e| e.into_inner())
    };
    let Some(t) = g.as_ref() else {
        return (Summary::default(), String::new(), Vec::new());
    };
    let mut sum = Summary { world_epoch: t.world_epoch, ..Default::default() };
    let (mut live_b, mut go_b, mut wo_b, mut rb_b, mut rw_b, mut small_b) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut by_class: BTreeMap<&'static str, [(usize, u64); 4]> = BTreeMap::new();
    let mut read_samples: Vec<(usize, &'static str, Class, u32, u32, usize, usize, usize, usize, Vec<RipSample>)> = Vec::new();
    let mut write_only_samples: Vec<(usize, &'static str, u32, usize, usize, usize, Vec<RipSample>)> = Vec::new();
    let mut graphics_lines: Vec<String> = Vec::new();

    for b in t.buffers.iter().filter(|b| b.live && b.is_gpu_written()) {
        if let Some(gb) = b.graphics.as_ref() {
            let armed = gb.page_flags.iter().filter(|&&f| f & PFLAG_ARMED != 0).count();
            if armed > 0 {
                graphics_lines.extend(gb.format_lines(armed));
            }
        }
        if b.status == GuardStatus::SkippedSmall {
            sum.small_skipped += 1;
            small_b += b.len as u64;
            continue;
        }
        if !b.armed_initial || b.status != GuardStatus::Guarded {
            continue;
        }
        let st = if in_world && b.armed_world { &b.world } else { &b.ever };
        for s in 0..3 {
            sum.caller_reads[s] += st.read_src[s] as u64;
            sum.caller_writes[s] += st.write_src[s] as u64;
        }
        let cls = st.class();
        let bytes = b.len as u64;
        sum.live_guarded += 1;
        live_b += bytes;
        let row = by_class.entry(b.what).or_default();
        let ci = match cls {
            Class::GpuOnly => {
                sum.gpu_only += 1;
                go_b += bytes;
                0
            }
            Class::CpuWriteOnly => {
                sum.write_only += 1;
                wo_b += bytes;
                write_only_samples.push((
                    b.len,
                    b.what,
                    st.write_pages,
                    b.armed_pages(),
                    st.min_write_off,
                    st.max_write_off,
                    st.rips[..st.rip_count as usize].to_vec(),
                ));
                1
            }
            Class::CpuReadback => {
                sum.readback += 1;
                rb_b += bytes;
                read_samples.push((
                    b.len,
                    b.what,
                    cls,
                    st.read_pages,
                    st.write_pages,
                    b.armed_pages(),
                    st.min_read_off,
                    st.max_read_off,
                    b.va,
                    st.rips[..st.rip_count as usize].to_vec(),
                ));
                2
            }
            Class::CpuReadWrite => {
                sum.read_write += 1;
                rw_b += bytes;
                read_samples.push((
                    b.len,
                    b.what,
                    cls,
                    st.read_pages,
                    st.write_pages,
                    b.armed_pages(),
                    st.min_read_off,
                    st.max_read_off,
                    b.va,
                    st.rips[..st.rip_count as usize].to_vec(),
                ));
                3
            }
        };
        row[ci].0 += 1;
        row[ci].1 += bytes;
    }
    drop(g);

    sum.live_mb = live_b >> 20;
    sum.gpu_only_mb = go_b >> 20;
    sum.write_only_mb = wo_b >> 20;
    sum.readback_mb = rb_b >> 20;
    sum.read_write_mb = rw_b >> 20;
    sum.small_skipped_kb = small_b >> 10;

    let cls_parts: Vec<String> = by_class
        .into_iter()
        .map(|(w, r)| {
            format!(
                "{w}: gpu-only {} ({} MB), cpu-wo {} ({} MB), readback {} ({} MB), rw {} ({} MB)",
                r[0].0, r[0].1 >> 20, r[1].0, r[1].1 >> 20, r[2].0, r[2].1 >> 20, r[3].0, r[3].1 >> 20
            )
        })
        .collect();
    let line = format!(
        "mem bufguard at {:.0} s ({}, epoch {}): {} live guarded GPU-written buffers ({} MB) -> gpu-only {} ({} MB), cpu-write-only {} ({} MB), cpu-readback {} ({} MB), cpu-read-write {} ({} MB) | callers R/W game {}/{}, ours {}/{}, other {}/{} | under-min skipped {} ({} KiB) [{}]",
        host::meter::since_launch(),
        if in_world { "world" } else { "startup" },
        sum.world_epoch,
        sum.live_guarded,
        sum.live_mb,
        sum.gpu_only,
        sum.gpu_only_mb,
        sum.write_only,
        sum.write_only_mb,
        sum.readback,
        sum.readback_mb,
        sum.read_write,
        sum.read_write_mb,
        sum.caller_reads[0],
        sum.caller_writes[0],
        sum.caller_reads[1],
        sum.caller_writes[1],
        sum.caller_reads[2],
        sum.caller_writes[2],
        sum.small_skipped,
        sum.small_skipped_kb,
        cls_parts.join("; "),
    );

    let mut details = Vec::new();
    let fmt_rips = |rips: &[RipSample]| -> String {
        rips.iter()
            .take(4)
            .map(|r| format!("{}@{}({}+off {:#x})", if r.is_write { "W" } else { "R" }, host::place(r.rip), ["game", "ours", "other"][r.src as usize], r.offset))
            .collect::<Vec<_>>()
            .join(", ")
    };
    read_samples.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    if !read_samples.is_empty() {
        let items: Vec<String> = read_samples
            .iter()
            .take(8)
            .map(|(len, w, cls, rp, wp, ap, rlo, rhi, _va, rips)| {
                format!(
                    "{} KiB ({w}, {:?}, R {rp}/{ap} W {wp}/{ap}, read_off {rlo:#x}..{rhi:#x}, [{}])",
                    len >> 10,
                    cls,
                    fmt_rips(rips)
                )
            })
            .collect();
        details.push(format!("mem bufguard CPU-read buffers: {}", items.join("; ")));
    }
    write_only_samples.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    if !write_only_samples.is_empty() {
        let items: Vec<String> = write_only_samples
            .iter()
            .take(8)
            .map(|(len, w, wp, ap, wlo, whi, rips)| {
                format!(
                    "{} KiB ({w}, W {wp}/{ap}, write_off {wlo:#x}..{whi:#x}, [{}])",
                    len >> 10,
                    fmt_rips(rips)
                )
            })
            .collect();
        details.push(format!("mem bufguard CPU-write-only buffers: {}", items.join("; ")));
    }
    details.extend(graphics_lines);
    (sum, line, details)
}

fn snapshot_guard_sync(try_only: bool) -> Option<Vec<GuardSync>> {
    let now_s = host::meter::since_launch();
    let mut g = if try_only {
        match GUARD.try_lock() {
            Ok(g) => g,
            Err(_) => return None,
        }
    } else {
        GUARD.lock().unwrap_or_else(|e| e.into_inner())
    };
    let Some(t) = g.as_mut() else { return Some(Vec::new()) };
    for b in &mut t.buffers {
        b.refresh_last_touch(now_s);
    }
    Some(t.buffers.iter().map(GuardedBuf::to_sync).collect())
}

/// Push current `bufguard` observations into `crate::ownership` (strict lock order: drops `GUARD`
/// before calling `ownership::sync_guard_batch`). When `try_only` is true (exit report), skips
/// if `GUARD` is held by another/terminated thread rather than blocking.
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
    if let Some(items) = snapshot_guard_sync(try_only) {
        if try_only {
            crate::ownership::try_sync_guard_batch(&items, in_world);
        } else {
            crate::ownership::sync_guard_batch(&items, in_world);
        }
    }
}

fn tick(world_secs: Option<f64>, require_opened: bool) -> (Summary, String, Vec<String>) {
    tick_with_period_and_chunk(world_secs, rearm_secs(), graphics_chunk_bytes(), require_opened)
}

#[cfg(test)]
fn tick_with_period(world_secs: Option<f64>, rearm_period: f64, require_opened: bool) -> (Summary, String, Vec<String>) {
    tick_with_period_and_chunk(world_secs, rearm_period, graphics_chunk_bytes(), require_opened)
}

fn tick_with_period_and_chunk(
    world_secs: Option<f64>,
    rearm_period: f64,
    chunk_bytes: usize,
    require_opened: bool,
) -> (Summary, String, Vec<String>) {
    let in_world = world_secs.is_some();
    IN_WORLD.store(in_world, Ordering::Relaxed);
    let target_epoch: u32 = match world_secs {
        None => 0,
        Some(ws) => 1 + (ws.max(0.0) / rearm_period.max(1.0)) as u32,
    };
    let mask = filter_mask();
    let min_b = min_bytes();
    let now_s = host::meter::since_launch();
    let (candidates, epoch_advanced): (Vec<(usize, usize, bool)>, bool) = {
        let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(Default::default);
        let advanced = target_epoch > t.world_epoch;
        if advanced {
            t.world_epoch = target_epoch;
            if target_epoch >= 1 {
                WORLD_REARMS.hit();
            }
        }
        let mut out = Vec::new();
        for (i, b) in t.buffers.iter_mut().enumerate() {
            b.refresh_last_touch(now_s);
            if !b.live {
                continue;
            }
            if !b.is_gpu_written() {
                b.status = GuardStatus::SkippedNotGpuWritten;
                continue;
            }
            if !matches_region(mask, b.what) {
                b.status = GuardStatus::SkippedFiltered;
                continue;
            }
            if b.len < min_b {
                b.status = GuardStatus::SkippedSmall;
                continue;
            }
            let chunked = is_graphics_heap(b.what);
            // Defer guarding the 174 MiB graphics heap until world entry so boot / present 1 is never stalled.
            if chunked && !in_world {
                continue;
            }
            if !b.armed_initial || b.last_rearm_epoch < target_epoch || (chunked && b.chunk_cursor != 0) {
                out.push((i, b.va, chunked));
            }
        }
        (out, advanced)
    };

    if !candidates.is_empty() || (epoch_advanced && target_epoch >= 1) {
        let t_pass = Instant::now();
        let mut bufs_processed = 0usize;
        let mut total_newly_armed = 0usize;
        let mut total_already_armed = 0usize;
        let mut total_vp_calls = 0usize;
        let mut max_lock_ms = 0.0f64;
        let mut sweep_logs: Vec<Vec<String>> = Vec::new();

        for (idx, va, chunked) in candidates {
            if require_opened && !crate::homes::is_opened(va) {
                let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_mut() {
                    if let Some(b) = t.buffers.get_mut(idx) {
                        if b.live && !b.armed_initial {
                            b.status = GuardStatus::SkippedNotOpened;
                        }
                    }
                }
                continue;
            }
            if chunked {
                // Snapshot regions outside GUARD (strict lock order: never call mem::STATE under GUARD).
                let regions_snap = crate::regions();
                let plan: Option<(usize, usize, usize, usize)> = {
                    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(t) = g.as_mut() else { continue };
                    if !t.buffers.get(idx).is_some_and(|b| b.live) {
                        None
                    } else {
                        let range = if t.buffers[idx].guard_hi > t.buffers[idx].guard_lo {
                            Ok((t.buffers[idx].guard_lo, t.buffers[idx].guard_hi))
                        } else {
                            exclusive_interior(t, idx)
                        };
                        match range {
                            Ok((lo, hi)) => {
                                let b = &mut t.buffers[idx];
                                if b.graphics.is_none() {
                                    b.graphics = Some(GraphicsBreakdown::new(lo, hi, b.what, &regions_snap));
                                }
                                let cur = if b.chunk_cursor >= lo && b.chunk_cursor < hi { b.chunk_cursor } else { lo };
                                let slice_hi = cur.saturating_add(chunk_bytes.max(crate::pages::PAGE)).min(hi);
                                Some((lo, hi, cur, slice_hi))
                            }
                            Err(status) => {
                                if t.buffers[idx].guard_hi > t.buffers[idx].guard_lo {
                                    disarm_buffer(t, idx);
                                }
                                t.buffers[idx].armed_initial = false;
                                t.buffers[idx].chunk_cursor = 0;
                                t.buffers[idx].status = status;
                                None
                            }
                        }
                    }
                };
                let Some((lo, hi, cur, slice_hi)) = plan else { continue };
                let mut step_lo = cur;
                while step_lo < slice_hi {
                    let step_hi = step_lo.saturating_add(crate::pages::PAGE).min(slice_hi);
                    let t_lock = Instant::now();
                    let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(t) = g.as_mut() {
                        if t.buffers.get(idx).is_some_and(|b| b.live) {
                            let (newly, already, vp) =
                                arm_buffer_subrange(t, idx, lo, hi, step_lo, step_hi, target_epoch);
                            total_newly_armed += newly;
                            total_already_armed += already;
                            total_vp_calls += vp;
                        } else {
                            break;
                        }
                    }
                    drop(g);
                    max_lock_ms = max_lock_ms.max(t_lock.elapsed().as_secs_f64() * 1e3);
                    step_lo = step_hi;
                }
                bufs_processed += 1;
                let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_mut() {
                    if let Some(b) = t.buffers.get_mut(idx) {
                        if b.live {
                            if slice_hi < hi {
                                b.chunk_cursor = slice_hi;
                            } else {
                                b.chunk_cursor = 0;
                                b.last_rearm_epoch = target_epoch;
                                b.rearm_count = b.rearm_count.saturating_add(1);
                                if let Some(gb) = b.graphics.as_mut() {
                                    gb.sweeps_completed = gb.sweeps_completed.saturating_add(1);
                                    let armed = gb.page_flags.iter().filter(|&&f| f & PFLAG_ARMED != 0).count();
                                    sweep_logs.push(gb.format_lines(armed));
                                }
                            }
                        }
                    }
                }
                continue;
            }
            let t_lock = Instant::now();
            let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_mut() else { continue };
            if !t.buffers.get(idx).is_some_and(|b| b.live) {
                continue;
            }
            match exclusive_interior(t, idx) {
                Ok((lo, hi)) => {
                    let (newly, already, vp) = arm_buffer(t, idx, lo, hi, target_epoch);
                    bufs_processed += 1;
                    total_newly_armed += newly;
                    total_already_armed += already;
                    total_vp_calls += vp;
                }
                Err(status) => {
                    if t.buffers[idx].guard_hi > t.buffers[idx].guard_lo {
                        disarm_buffer(t, idx);
                    }
                    t.buffers[idx].armed_initial = false;
                    t.buffers[idx].status = status;
                }
            }
            drop(g);
            max_lock_ms = max_lock_ms.max(t_lock.elapsed().as_secs_f64() * 1e3);
        }

        let elapsed_ms = t_pass.elapsed().as_secs_f64() * 1e3;
        REARM_MS.add(elapsed_ms.round() as u64);
        REARM_VP_CALLS.add(total_vp_calls as u64);
        host::meter::gauge("mem: bufguard last rearm ms", elapsed_ms);
        host::meter::gauge("mem: bufguard last rearm worst lock ms", max_lock_ms);
        if (epoch_advanced && target_epoch >= 1) || elapsed_ms >= 5.0 {
            let phase = match world_secs {
                Some(ws) => format!("epoch {target_epoch}, world {ws:.1} s"),
                None => "startup".into(),
            };
            host::log!(
                "mem bufguard arm/rearm at {:.2} s ({phase}): {bufs_processed} buffers, {total_newly_armed} pages VirtualProtected in {total_vp_calls} calls ({total_already_armed} already NOACCESS) in {elapsed_ms:.2} ms (worst GUARD lock {max_lock_ms:.2} ms)",
                host::meter::since_launch()
            );
        }
        for lines in sweep_logs {
            for line in lines {
                host::log!("{line}");
            }
        }
    }
    flush_to_ownership(in_world);
    summarize(in_world)
}

fn write_report() {
    let (_, line, details) = summarize_opt(IN_WORLD.load(Ordering::Relaxed), true);
    if !line.is_empty() {
        host::log!("{line}");
        for d in details {
            host::log!("{d}");
        }
    }
}

pub(crate) fn start() {
    if !on() {
        return;
    }
    let _ = host::GPU_WRITE_HOOK.set(crate::note_gpu_write);
    REGISTER_EXIT.call_once(|| host::on_write(write_report));
    let period = rearm_secs();
    let mask = filter_mask();
    host::log!(
        "mem: GPU-written buffer read-vs-write guard on (VICTORY_BUF_GUARD filter={mask:#x}, min={} KiB, world re-arm every {period:.0} s from first world present{})",
        min_bytes() >> 10,
        if mask & FILTER_GRAPHICS != 0 {
            format!(", graphics-heap chunk={} KiB world-only", graphics_chunk_bytes() >> 10)
        } else {
            String::new()
        }
    );
    std::thread::Builder::new()
        .name("mem bufguard".into())
        .spawn(move || {
            for round in 0u64.. {
                std::thread::sleep(TICK_EVERY);
                let (sum, line, details) = tick(host::meter::world_secs(), true);
                host::meter::gauge("mem: bufguard live guarded GPU-written buffers", sum.live_guarded as f64);
                host::meter::gauge("mem: bufguard GPU-only buffers MB", sum.gpu_only_mb as f64);
                host::meter::gauge("mem: bufguard CPU-write-only buffers MB", sum.write_only_mb as f64);
                host::meter::gauge("mem: bufguard CPU-readback buffers MB", sum.readback_mb as f64);
                host::meter::gauge("mem: bufguard CPU-read-write buffers MB", sum.read_write_mb as f64);
                if round % 20 == 19 && !line.is_empty() {
                    host::log!("{line}");
                    for d in details {
                        host::log!("{d}");
                    }
                }
            }
        })
        .expect("the mem bufguard thread");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages::PAGE;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Memory::*;

    fn reset_guard(mask: u8) -> u8 {
        let prev = FILTER_CACHE.swap(0x80 | mask, Ordering::SeqCst);
        IN_WORLD.store(false, Ordering::SeqCst);
        let mut g = GUARD.lock().unwrap();
        if let Some(t) = g.as_mut() {
            for idx in 0..t.buffers.len() {
                disarm_buffer(t, idx);
            }
        }
        *g = Some(GuardTable::default());
        prev
    }

    fn restore_guard(prev: u8) {
        let mut g = GUARD.lock().unwrap();
        if let Some(t) = g.as_mut() {
            for idx in 0..t.buffers.len() {
                disarm_buffer(t, idx);
            }
        }
        *g = None;
        FILTER_CACHE.store(prev, Ordering::SeqCst);
        IN_WORLD.store(false, Ordering::SeqCst);
    }

    #[test]
    fn parse_filter_excludes_graphics_heap_by_default() {
        let m1 = parse_filter("1");
        assert!(matches_region(m1, "write-only pool"));
        assert!(matches_region(m1, "write-only placeholder area"));
        assert!(matches_region(m1, "coherent pool"));
        assert!(!matches_region(m1, "graphics heap part (tables and constants)"));

        let mall = parse_filter("all");
        assert!(matches_region(mall, "graphics heap part (tables and constants)"));
        assert!(matches_region(parse_filter("graphics"), "graphics heap part (tables and constants)"));
        assert_eq!(parse_filter("0"), 0);
        assert_eq!(parse_filter("off"), 0);
    }

    #[test]
    fn guard_separates_cpu_reads_writes_offsets_and_rips() {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_POOL);
        let size = 4 * PAGE;
        let base = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) }.fill(0x22);

        // 4 distinct 64 KiB buffers in write-only pool:
        // 0: GPU-only (untouched), 1: CPU-write-only, 2: CPU-readback, 3: CPU-read-write.
        for i in 0..4 {
            buffer_made(base + i * PAGE, PAGE, true, "write-only pool");
        }
        let (sum0, _, _) = tick(None, false);
        assert_eq!((sum0.live_guarded, sum0.gpu_only), (4, 4));

        // Startup touches: write buf 1, read buf 2, read+write buf 3.
        unsafe { std::ptr::write_volatile((base + PAGE + 0x40) as *mut u8, 0xaa) };
        let r2 = unsafe { std::ptr::read_volatile((base + 2 * PAGE + 0x100) as *const u8) };
        assert_eq!(r2, 0x22);
        let r3 = unsafe { std::ptr::read_volatile((base + 3 * PAGE + 0x200) as *const u8) };
        assert_eq!(r3, 0x22);
        unsafe { std::ptr::write_volatile((base + 3 * PAGE + 0x208) as *mut u8, 0xbb) };
        assert_eq!(unsafe { std::ptr::read_volatile((base + 3 * PAGE + 0x208) as *const u8) }, 0xbb);

        let (sum1, _, _) = summarize(false);
        assert_eq!(
            (sum1.gpu_only, sum1.write_only, sum1.readback, sum1.read_write),
            (1, 1, 1, 1),
            "startup phase separates all four classes"
        );
        {
            let g = GUARD.lock().unwrap();
            let t = g.as_ref().unwrap();
            assert_eq!((t.buffers[1].ever.min_write_off, t.buffers[1].ever.max_write_off), (0x40, 0x40));
            assert_eq!((t.buffers[2].ever.min_read_off, t.buffers[2].ever.max_read_off), (0x100, 0x100));
            assert_eq!((t.buffers[3].ever.min_read_off, t.buffers[3].ever.max_write_off), (0x200, 0x208));
            assert!(t.buffers[2].ever.rip_count >= 1);
            assert!(t.buffers[3].ever.rip_count >= 2);
        }

        // First world present (0 s of world) re-arms all 4 buffers cleanly; now only buf 2 is read in world.
        let (sum2, _, _) = tick(Some(0.0), false);
        assert_eq!(sum2.gpu_only, 4, "world reset starts clean");
        let _ = unsafe { std::ptr::read_volatile((base + 2 * PAGE + 0x300) as *const u8) };
        let (sum3, _, _) = summarize(true);
        assert_eq!((sum3.gpu_only, sum3.readback), (3, 1));

        // Releasing buf 0 disarms its PAGE_NOACCESS pages cleanly so CPU reads don't fault.
        buffer_released(base);
        let (_, prot) = protection(base);
        assert_eq!(prot, PAGE_READWRITE, "release restores PAGE_READWRITE");

        restore_guard(prev);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn guard_periodic_world_rearm_catches_late_read_after_earlier_write() {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_POOL);
        let base = unsafe { VirtualAlloc(None, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, PAGE) }.fill(0x11);

        buffer_made(base, PAGE, true, "write-only pool");
        let (s0, _, _) = tick_with_period(None, 30.0, false);
        assert_eq!((s0.live_guarded, s0.gpu_only, s0.world_epoch), (1, 1, 0));

        // Epoch 1 (0 s world): untouched pages stay NOACCESS (0 extra VirtualProtect calls).
        let vp_before_e1 = REARM_VP_CALLS.get();
        let (s1, _, _) = tick_with_period(Some(0.0), 30.0, false);
        assert_eq!((s1.gpu_only, s1.world_epoch), (1, 1));
        assert_eq!(REARM_VP_CALLS.get(), vp_before_e1, "untouched pages skip VirtualProtect on re-arm");
        // Now a CPU write opens page 0 to PAGE_READWRITE -> CpuWriteOnly.
        unsafe { std::ptr::write_volatile((base + 0x40) as *mut u8, 0xaa) };
        let (s1_after, _, _) = summarize(true);
        assert_eq!((s1_after.write_only, s1_after.read_write), (1, 0));
        assert_eq!(protection(base).1, PAGE_READWRITE);

        // Still inside epoch 1 (15 s world): does not re-arm yet.
        let (s1_mid, _, _) = tick_with_period(Some(15.0), 30.0, false);
        assert_eq!((s1_mid.write_only, s1_mid.world_epoch), (1, 1));
        assert_eq!(protection(base).1, PAGE_READWRITE);

        // Epoch 2 (30 s world): re-arms ONLY the opened page 0 (1 VirtualProtect call) while KEEPING epoch-1 write count!
        let vp_before_e2 = REARM_VP_CALLS.get();
        let (s2, _, _) = tick_with_period(Some(30.0), 30.0, false);
        assert_eq!((s2.write_only, s2.read_write, s2.world_epoch), (1, 0, 2), "epoch 2 preserves earlier world writes");
        assert_eq!(REARM_VP_CALLS.get(), vp_before_e2 + 1, "re-arm VirtualProtects only the opened page");
        assert_eq!(protection(base).1, PAGE_NOACCESS, "epoch 2 re-arms opened page back to PAGE_NOACCESS");

        // Now a late CPU read on the same page faults and promotes CpuWriteOnly -> CpuReadWrite.
        let got = unsafe { std::ptr::read_volatile((base + 0x40) as *const u8) };
        assert_eq!(got, 0xaa);
        let (s2_after, _, _) = summarize(true);
        assert_eq!((s2_after.write_only, s2_after.read_write), (0, 1), "late read caught after periodic re-arm");

        restore_guard(prev);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn guard_records_exact_skip_reasons_for_ownership_reconciliation() {
        let _serial = crate::serial();
        let prev_g = reset_guard(FILTER_POOL);
        let prev_o = crate::ownership::reset_for_test();
        let base = unsafe { VirtualAlloc(None, 6 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);

        // 0: small (< 64 KiB) UAV buffer -> SkippedSmall
        let va_small = base;
        // 1: filtered region (`streaming GPU window`) UAV buffer -> SkippedFiltered
        let va_filt = base + PAGE;
        // 2+3: enclosing arena + nested sub-buffer -> arena gets SkippedNestedArena
        let va_arena = base + 2 * PAGE;
        let va_inner = base + 3 * PAGE;

        crate::ownership::buffer_made(va_small, 16 << 10, true, "write-only pool", &crate::resources::ResourceHome::PcMemory);
        buffer_made(va_small, 16 << 10, true, "write-only pool");
        crate::ownership::buffer_made(va_filt, PAGE, true, "streaming GPU window", &crate::resources::ResourceHome::PcMemory);
        buffer_made(va_filt, PAGE, true, "streaming GPU window");
        crate::ownership::buffer_made(va_arena, 4 * PAGE, true, "write-only pool", &crate::resources::ResourceHome::PcMemory);
        buffer_made(va_arena, 4 * PAGE, true, "write-only pool");
        crate::ownership::buffer_made(va_inner, PAGE, false, "write-only pool", &crate::resources::ResourceHome::PcMemory);
        buffer_made(va_inner, PAGE, false, "write-only pool");

        let (gsum, _, _) = tick(Some(0.0), false);
        assert_eq!(gsum.live_guarded, 0);
        assert_eq!(gsum.small_skipped, 1);
        assert_eq!(gsum.small_skipped_kb, 16);

        let osum = crate::ownership::summarize(true, true, true);
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_SKIP_SMALL], 1);
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_SKIP_FILTERED], 1);
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_SKIP_NESTED], 1);

        restore_guard(prev_g);
        crate::ownership::restore_for_test(prev_o);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn guard_and_detector_agree_simultaneously_on_same_buffer() {
        let _serial = crate::serial();
        let prev_g = reset_guard(FILTER_POOL);
        let prev_d = crate::bufdetect::reset_for_test();
        let prev_o = crate::ownership::reset_for_test();

        let base = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 2 * PAGE) }.fill(0x44);
        {
            let mut s = crate::state();
            s.regions.push(crate::Region {
                base,
                size: 2 * PAGE,
                ty: 0x20003000,
                flags: 0x283,
                protect: 0x2404,
                kind: crate::Kind::PerFrame,
                home: crate::Home::WriteOnlyPool,
                what: "write-only pool",
            });
            crate::sync_regions_cache(&s.regions);
        }

        let va_a = base;
        let va_b = base + PAGE;
        for va in [va_a, va_b] {
            crate::ownership::buffer_made(va, PAGE, true, "write-only pool", &crate::resources::ResourceHome::PcMemory);
            crate::bufdetect::buffer_made(va, PAGE, true, "write-only pool");
            buffer_made(va, PAGE, true, "write-only pool");
        }

        // Settle bufdetect (> 1 s) and arm bufguard, then enter world together.
        let now = std::time::Instant::now() + Duration::from_secs(5);
        let _ = crate::bufdetect::tick_for_test(now, false);
        let _ = tick(None, false);
        let _ = crate::bufdetect::tick_for_test(now + Duration::from_millis(500), true);
        let _ = tick(Some(0.0), false);
        // Verify VirtualUnlock did not disturb PAGE_NOACCESS.
        assert_eq!(protection(va_a).1, PAGE_NOACCESS);
        assert_eq!(protection(va_b).1, PAGE_NOACCESS);

        // Touch only buffer B in world (write).
        unsafe { std::ptr::write_volatile((va_b + 0x100) as *mut u8, 0x99) };
        let _ = crate::bufdetect::tick_for_test(now + Duration::from_secs(1), true);
        flush_to_ownership(true);

        let osum = crate::ownership::summarize(true, true, true);
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_AGREE_UNTOUCHED], 1, "untouched buffer agrees across guard + detector");
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_AGREE_TOUCHED], 1, "written buffer agrees across guard + detector");
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_DISAGREE_GUARD_MISSED], 0);
        assert_eq!(osum.reconcile_counts[crate::ownership::REC_DISAGREE_DETECT_MISSED], 0);

        restore_guard(prev_g);
        crate::bufdetect::restore_for_test(prev_d);
        crate::ownership::restore_for_test(prev_o);
        {
            let mut s = crate::state();
            s.regions.retain(|r| r.base != base);
            crate::sync_regions_cache(&s.regions);
        }
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn guard_arms_and_disarms_across_separate_64k_section_views() {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_AREA);
        let total = 2 * PAGE;
        // Reserve a 128 KiB placeholder, split into two 64 KiB placeholders, and map two separate
        // MapViewOfFile3 views (two distinct VADs, mirroring write-only placeholder area).
        let base = unsafe {
            VirtualAlloc2(
                None,
                None,
                total,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS.0,
                None,
            )
        } as usize;
        assert_ne!(base, 0);
        unsafe { VirtualFree(base as _, PAGE, VIRTUAL_FREE_TYPE(MEM_RELEASE.0 | MEM_PRESERVE_PLACEHOLDER.0)) }.unwrap();
        let sec = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE | SEC_COMMIT, 0, total as u32, None)
        }
        .unwrap();
        let v0 = unsafe {
            MapViewOfFile3(sec, Some(GetCurrentProcess()), Some(base as _), 0, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE.0, None)
        };
        let v1 = unsafe {
            MapViewOfFile3(sec, Some(GetCurrentProcess()), Some((base + PAGE) as _), PAGE as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE.0, None)
        };
        assert_eq!(v0.Value as usize, base);
        assert_eq!(v1.Value as usize, base + PAGE);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, total) }.fill(0x33);

        let fails_before = PROTECT_FAILED.get();
        buffer_made(base, total, true, "write-only placeholder area");
        let (sum0, _, _) = tick(None, false);
        assert_eq!(sum0.live_guarded, 1, "buffer spanning two 64 KiB MapViewOfFile3 views must arm");
        assert_eq!(PROTECT_FAILED.get(), fails_before, "64 KiB chunking must not cross VAD boundaries");
        assert_eq!(protection(base).1, PAGE_NOACCESS);
        assert_eq!(protection(base + PAGE).1, PAGE_NOACCESS);

        assert_eq!(unsafe { std::ptr::read_volatile((base + 0x10) as *const u8) }, 0x33);
        unsafe { std::ptr::write_volatile((base + PAGE + 0x20) as *mut u8, 0x99) };
        let (sum1, _, _) = summarize(false);
        assert_eq!(sum1.read_write, 1);

        buffer_released(base);
        assert_eq!(protection(base).1, PAGE_READWRITE, "disarm restores view 0");
        assert_eq!(protection(base + PAGE).1, PAGE_READWRITE, "disarm restores view 1");

        restore_guard(prev);
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as _ }) }.unwrap();
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: (base + PAGE) as _ }) }.unwrap();
        unsafe { CloseHandle(sec) }.unwrap();
    }

    #[test]
    fn guard_skips_enclosing_arena_with_nested_subbuffer() {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_POOL);
        let size = 4 * PAGE;
        let base = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);

        buffer_made(base, 4 * PAGE, true, "write-only pool");
        buffer_made(base + PAGE, PAGE, false, "write-only pool");
        let (sum, _, _) = tick(None, false);
        assert_eq!(sum.live_guarded, 0, "enclosing arena containing a nested buffer is not guarded");

        restore_guard(prev);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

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

    fn probe_guarded_opened_heaps(warp: bool) {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_POOL | FILTER_AREA);
        let dev: ID3D12Device3 = crate::card::probe::device(warp).cast().unwrap();
        let size = 4 * PAGE;
        let tag = if warp { "WARP" } else { "CARD" };

        let try_prot = |label: &str, addr: usize, p: PAGE_PROTECTION_FLAGS| -> bool {
            let mut old = PAGE_PROTECTION_FLAGS(0);
            let res = unsafe { VirtualProtect(addr as _, SYS_PAGE, p, &mut old) };
            let ok = res.is_ok();
            let err = if ok { 0 } else { unsafe { windows::Win32::Foundation::GetLastError().0 } };
            println!("[{tag}] {label} VirtualProtect({:#x}): ok={ok} err={err:#x} old={:#x}", p.0, old.0);
            if ok {
                let _ = unsafe { VirtualProtect(addr as _, SYS_PAGE, PAGE_READWRITE, &mut old) };
            }
            ok
        };

        // 1. OpenExistingHeapFromAddress
        let va = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        unsafe { std::slice::from_raw_parts_mut(va as *mut u8, size) }.fill(0x11);
        let heap_addr: ID3D12Heap = unsafe { dev.OpenExistingHeapFromAddress(va as _) }.unwrap();
        let buf_addr = placed_uav_buffer(&dev.cast::<ID3D12Device>().unwrap(), &heap_addr, size as u64);
        let addr_noaccess = try_prot("OpenExistingHeapFromAddress NOACCESS", va, PAGE_NOACCESS);
        let _addr_ro = try_prot("OpenExistingHeapFromAddress READONLY", va, PAGE_READONLY);
        let _addr_guard = try_prot("OpenExistingHeapFromAddress PAGE_GUARD", va, PAGE_READWRITE | PAGE_GUARD);
        if addr_noaccess {
            buffer_made(va, size, true, "write-only pool");
            let (s0, _, _) = tick(None, false);
            assert_eq!(s0.live_guarded, 1);
            gpu_write_page1(&dev.cast::<ID3D12Device>().unwrap(), &buf_addr);
            let (s_gpu, _, _) = summarize(false);
            let byte = unsafe { std::ptr::read_volatile((va + PAGE) as *const u8) };
            assert_eq!(byte, 0x5a);
            let (s_rd, _, _) = summarize(false);
            unsafe { std::ptr::write_volatile((va + PAGE + 8) as *mut u8, 0x7b) };
            let (s_rw, _, _) = summarize(false);
            println!(
                "[{tag}] OpenExistingHeapFromAddress full: byte={byte:#x} after_gpu={s_gpu:?} after_rd={s_rd:?} after_rw={s_rw:?}"
            );
            buffer_released(va);
        }
        drop(buf_addr);
        drop(heap_addr);
        unsafe { VirtualFree(va as _, 0, MEM_RELEASE) }.unwrap();

        // 2. Placeholder replaced by pagefile section + OpenExistingHeapFromFileMapping
        //    (the exact mechanism bufguard uses for write-only pool & coherent pool).
        let view = unsafe {
            VirtualAlloc2(
                None,
                None,
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS.0,
                None,
            )
        } as usize;
        assert_ne!(view, 0);
        assert!(map_section_into_placeholder(view, size), "map_section_into_placeholder must succeed");
        let sec = HANDLE(section_for(view).expect("section recorded") as _);
        unsafe { std::slice::from_raw_parts_mut(view as *mut u8, size) }.fill(0x22);
        let heap_sec: ID3D12Heap = unsafe { dev.OpenExistingHeapFromFileMapping(sec) }.unwrap();
        let buf_sec = placed_uav_buffer(&dev.cast::<ID3D12Device>().unwrap(), &heap_sec, size as u64);
        let sec_noaccess = try_prot("OpenExistingHeapFromFileMapping NOACCESS", view, PAGE_NOACCESS);
        let _sec_ro = try_prot("OpenExistingHeapFromFileMapping READONLY", view, PAGE_READONLY);
        let _sec_guard = try_prot("OpenExistingHeapFromFileMapping PAGE_GUARD", view, PAGE_READWRITE | PAGE_GUARD);
        if sec_noaccess {
            buffer_made(view, size, true, "write-only pool");
            let (s1, _, _) = tick(None, false);
            assert_eq!(s1.live_guarded, 1);
            gpu_write_page1(&dev.cast::<ID3D12Device>().unwrap(), &buf_sec);
            let (s_sec_gpu, _, _) = summarize(false);
            let sec_byte = unsafe { std::ptr::read_volatile((view + PAGE) as *const u8) };
            assert_eq!(sec_byte, 0x5a);
            let (s_sec_rd, _, _) = summarize(false);
            unsafe { std::ptr::write_volatile((view + PAGE + 8) as *mut u8, 0x7c) };
            let (s_sec_rw, _, _) = summarize(false);
            println!(
                "[{tag}] OpenExistingHeapFromFileMapping (placeholder section) full: byte={sec_byte:#x} after_gpu={s_sec_gpu:?} after_rd={s_sec_rd:?} after_rw={s_sec_rw:?}"
            );
            assert_eq!(s_sec_gpu.gpu_only, 1, "GPU DMA into section heap must not trip CPU guard");
            assert_eq!(s_sec_rd.readback, 1);
            assert_eq!(s_sec_rw.read_write, 1);
            buffer_released(view);
        }
        drop(buf_sec);
        drop(heap_sec);
        range_freed(view, size);
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as _ }) }.unwrap();
        restore_guard(prev);
        assert!(sec_noaccess, "section view must accept PAGE_NOACCESS");
    }

    #[test]
    fn guard_chunks_graphics_heap_in_world_and_breaks_down_subparts() {
        let _serial = crate::serial();
        let prev = reset_guard(FILTER_GRAPHICS);
        let len = 3 * PAGE; // 192 KiB = three 64 KiB sub-parts
        let base = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, len) }.fill(0x55);

        let parts = [
            (base, PAGE, "graphics heap part (tables and constants)"),
            (base + PAGE, PAGE, "graphics heap part (write-combined)"),
            (base + 2 * PAGE, PAGE, "graphics heap part (cached)"),
        ];
        {
            let mut s = crate::state();
            for &(p_base, p_len, p_what) in &parts {
                s.regions.push(crate::Region {
                    base: p_base,
                    size: p_len,
                    ty: 0x2040_6000,
                    flags: 0x27,
                    protect: 0x2004,
                    kind: crate::Kind::PerFrame,
                    home: crate::Home::Part,
                    what: p_what,
                });
            }
            crate::sync_regions_cache(&s.regions);
        }

        buffer_made(base, len, true, "graphics heap part (tables and constants)");

        // Startup: graphics heap must NOT be armed yet (never stalls boot / present 1).
        let (s_boot, _, _) = tick_with_period_and_chunk(None, 30.0, PAGE, false);
        assert_eq!(s_boot.live_guarded, 0, "graphics heap must stay unarmed during startup");
        assert_eq!(protection(base).1, PAGE_READWRITE);

        // World entry: arm in 64 KiB chunks across 3 ticks (1 chunk/tick).
        let _ = tick_with_period_and_chunk(Some(0.5), 30.0, PAGE, false);
        assert_eq!(protection(base).1, PAGE_NOACCESS, "chunk 0 must be armed after tick 1");
        assert_eq!(protection(base + PAGE).1, PAGE_READWRITE, "chunk 1 must not be armed yet");

        let _ = tick_with_period_and_chunk(Some(1.0), 30.0, PAGE, false);
        assert_eq!(protection(base + PAGE).1, PAGE_NOACCESS, "chunk 1 must be armed after tick 2");
        assert_eq!(protection(base + 2 * PAGE).1, PAGE_READWRITE, "chunk 2 must not be armed yet");

        let _ = tick_with_period_and_chunk(Some(1.5), 30.0, PAGE, false);
        assert_eq!(protection(base + 2 * PAGE).1, PAGE_NOACCESS, "chunk 2 must be armed after tick 3");

        // Part 0 (tables and constants): read page 0, write page 1.
        assert_eq!(unsafe { std::ptr::read_volatile(base as *const u8) }, 0x55);
        unsafe { std::ptr::write_volatile((base + SYS_PAGE) as *mut u8, 0xAA) };
        // Part 1 (write-combined): write pages 0 and 1 only (never read).
        unsafe { std::ptr::write_volatile((base + PAGE) as *mut u8, 0xBB) };
        unsafe { std::ptr::write_volatile((base + PAGE + SYS_PAGE) as *mut u8, 0xCC) };
        // Part 2 (cached): untouched.

        // Sweep 2 (epoch 2 at 31 s): re-arms all 3 chunks; read part 0 page 1 to prove write->read becomes cpu-rw.
        let _ = tick_with_period_and_chunk(Some(31.0), 30.0, PAGE, false);
        let _ = tick_with_period_and_chunk(Some(31.5), 30.0, PAGE, false);
        let _ = tick_with_period_and_chunk(Some(32.0), 30.0, PAGE, false);
        assert_eq!(unsafe { std::ptr::read_volatile((base + SYS_PAGE) as *const u8) }, 0xAA);

        let (_, _, details) = summarize(true);
        let joined = details.join("\n");
        assert!(joined.contains("mem bufguard graphics-heap parts (world, sweeps 2, armed 48/48 pages"), "{joined}");
        assert!(joined.contains("graphics heap part (tables and constants)"), "{joined}");
        assert!(joined.contains("gpu-only 14 (0.1 MB), cpu-wo 0 (0.0 MB), cpu-ro 1 (0.0 MB), cpu-rw 1 (0.0 MB)"), "{joined}");
        assert!(joined.contains("graphics heap part (write-combined)"), "{joined}");
        assert!(joined.contains("gpu-only 14 (0.1 MB), cpu-wo 2 (0.0 MB), cpu-ro 0 (0.0 MB), cpu-rw 0 (0.0 MB)"), "{joined}");
        assert!(joined.contains("graphics heap part (cached)"), "{joined}");
        assert!(joined.contains("gpu-only 16 (0.1 MB), cpu-wo 0 (0.0 MB), cpu-ro 0 (0.0 MB), cpu-rw 0 (0.0 MB)"), "{joined}");
        assert!(joined.contains("read RIPs:"), "{joined}");
        assert!(joined.contains("write RIPs:"), "{joined}");

        buffer_released(base);
        {
            let mut s = crate::state();
            s.regions.retain(|r| r.base < base || r.base >= base + len);
            crate::sync_regions_cache(&s.regions);
        }
        restore_guard(prev);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn warp_opened_buffer_page_guard_gpu_write_and_cpu_rw_trap() {
        probe_guarded_opened_heaps(true);
    }

    #[test]
    #[ignore]
    fn card_opened_buffer_page_guard_gpu_write_and_cpu_rw_trap() {
        probe_guarded_opened_heaps(false);
    }
}
