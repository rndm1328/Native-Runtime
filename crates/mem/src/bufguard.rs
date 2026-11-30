//! Diagnostic read-vs-write page guard for GPU-written game buffers in PC memory
//! (`VICTORY_BUF_GUARD=<filter>`, default off).
//!
//! Unlike `bufdetect` (which uses `VirtualUnlock` and cannot tell a CPU read from a CPU write),
//! `bufguard` places one-shot `PAGE_NOACCESS` guards on the 4 KiB interior pages of GPU-written
//! buffers once their PC region/section has been opened for the card (`homes::is_opened`):
//! - First CPU **read** faults (`ExceptionInformation[0] == 0`) -> records buffer offset, source
//!   (`game`/`ours`/`other`), and faulting RIP, upgrades that 4 KiB page to `PAGE_READONLY`, and
//!   resumes execution.
//! - First CPU **write** faults (`ExceptionInformation[0] == 1`) -> records offset, source, and
//!   RIP, upgrades that 4 KiB page to `PAGE_READWRITE`, and resumes execution.
//! - One world reset at `WORLD_AT_SECS` (45 s) re-arms live guarded buffers once so startup init
//!   writes are separated from steady-state world reads/writes.
//!
//! Every 10 seconds and at exit (`host::on_write`), live guarded buffers are classified into:
//! - `GPU-only` (0 reads, 0 writes)
//! - `CPU-write-only` (0 reads, >0 writes)
//! - `CPU-readback` (>0 reads, 0 writes)
//! - `CPU-read-write` (>0 reads, >0 writes)
//! along with byte-offset spans and symbolized `exe+offset` faulting RIPs.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT,
    MEM_REPLACE_PLACEHOLDER, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
};
use windows::Win32::System::Threading::GetCurrentProcess;

const SYS_PAGE: usize = 4096;
const TICK_EVERY: Duration = Duration::from_millis(500);
const WORLD_AT_SECS: f64 = 45.0;
const MAX_RIPS_PER_PHASE: usize = 8;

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

struct GuardedBuf {
    va: usize,
    len: usize,
    what: &'static str,
    uav_flag: bool,
    gpu_write_mask: u8,
    live: bool,
    armed_initial: bool,
    armed_world: bool,
    guard_lo: usize,
    guard_hi: usize,
    ever: PhaseStats,
    world: PhaseStats,
}

impl GuardedBuf {
    fn is_gpu_written(&self) -> bool {
        self.uav_flag || self.gpu_write_mask != 0
    }

    fn armed_pages(&self) -> usize {
        self.guard_hi.saturating_sub(self.guard_lo) / SYS_PAGE
    }
}

#[derive(Default)]
struct GuardTable {
    buffers: Vec<GuardedBuf>,
    live_by_va: BTreeMap<usize, usize>,
    max_buf_len: usize,
    pages: HashMap<usize, PageEntry>,
    world_reset_done: bool,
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
pub(crate) fn buffer_made(va: usize, byte_len: usize, uav_flag: bool, what: &'static str) {
    let mask = filter_mask();
    if mask == 0 || byte_len == 0 || !matches_region(mask, what) {
        return;
    }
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
        armed_initial: false,
        armed_world: false,
        guard_lo: 0,
        guard_hi: 0,
        ever: PhaseStats::default(),
        world: PhaseStats::default(),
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
    drop(g);
    if let Some(m) = SECTION_BACKING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let dead: Vec<usize> = m.keys().copied().filter(|&b| b >= addr && b < end).collect();
        for b in dead {
            if let Some(h) = m.remove(&b) {
                let _ = unsafe { CloseHandle(HANDLE(h as _)) };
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
/// overlapping any other live buffer's 4 KiB pages.
fn exclusive_interior(t: &GuardTable, idx: usize) -> (usize, usize) {
    let b = &t.buffers[idx];
    let mut lo = b.va.next_multiple_of(SYS_PAGE);
    let mut hi = b.va.saturating_add(b.len) & !(SYS_PAGE - 1);
    if hi <= lo {
        return (0, 0);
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
            return (0, 0);
        }
        if o_lo <= lo {
            lo = o_hi.min(hi);
        } else if o_hi >= hi {
            hi = o_lo.max(lo);
        } else {
            // Another buffer sits strictly inside `[lo, hi)`: skip this enclosing arena to avoid
            // trapping sub-allocations on a mixed arena.
            return (0, 0);
        }
    }
    if hi <= lo { (0, 0) } else { (lo, hi) }
}

/// Arm buffer `idx` over `[lo, hi)` with `PAGE_NOACCESS`. Caller holds `GUARD`.
fn arm_buffer(t: &mut GuardTable, idx: usize, lo: usize, hi: usize, is_world: bool) -> usize {
    if hi <= lo {
        return 0;
    }
    install_veh();
    let idx_u32 = idx as u32;
    // Register page entries BEFORE calling VirtualProtect so a concurrent thread faulting
    // immediately after VirtualProtect already sees the entry in `t.pages`.
    let mut newly_registered = Vec::new();
    for p in (lo..hi).step_by(SYS_PAGE) {
        if t.pages.get(&p).is_none_or(|e| e.buf_idx == idx_u32) {
            t.pages.insert(p, PageEntry { buf_idx: idx_u32, held: HELD_NOACCESS });
            newly_registered.push(p);
        }
    }
    if newly_registered.is_empty() {
        return 0;
    }
    // Protect contiguous runs capped to 64 KiB (`PAGE`) chunks so VirtualProtect never spans
    // across two adjacent `MapViewOfFile3` placeholder views (separate VADs); roll back any chunk
    // Windows refuses to protect.
    let mut armed = 0usize;
    let mut i = 0;
    while i < newly_registered.len() {
        let start = newly_registered[i];
        let chunk = start & !(crate::pages::PAGE - 1);
        let mut j = i + 1;
        while j < newly_registered.len()
            && newly_registered[j] == start + (j - i) * SYS_PAGE
            && (newly_registered[j] & !(crate::pages::PAGE - 1)) == chunk
        {
            j += 1;
        }
        let run_pages = j - i;
        if protect(start, run_pages * SYS_PAGE, PAGE_NOACCESS) {
            armed += run_pages;
        } else {
            PROTECT_FAILED.hit();
            for &p in &newly_registered[i..j] {
                t.pages.remove(&p);
            }
        }
        i = j;
    }
    let b = &mut t.buffers[idx];
    if armed > 0 {
        b.guard_lo = lo;
        b.guard_hi = hi;
        b.armed_initial = true;
        if is_world {
            b.armed_world = true;
        }
        ARMED_PAGES.add(armed as u64);
    }
    armed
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
}

fn summarize(in_world: bool) -> (Summary, String, Vec<String>) {
    let g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_ref() else {
        return (Summary::default(), String::new(), Vec::new());
    };
    let mut sum = Summary::default();
    let (mut live_b, mut go_b, mut wo_b, mut rb_b, mut rw_b) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut by_class: BTreeMap<&'static str, [(usize, u64); 4]> = BTreeMap::new();
    let mut read_samples: Vec<(usize, &'static str, Class, u32, u32, usize, usize, usize, usize, Vec<RipSample>)> = Vec::new();
    let mut write_only_samples: Vec<(usize, &'static str, u32, usize, usize, usize, Vec<RipSample>)> = Vec::new();

    for b in t.buffers.iter().filter(|b| b.live && b.armed_initial) {
        let st = if in_world && b.armed_world { &b.world } else { &b.ever };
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
        "mem bufguard at {:.0} s ({}): {} live guarded GPU-written buffers ({} MB) -> gpu-only {} ({} MB), cpu-write-only {} ({} MB), cpu-readback {} ({} MB), cpu-read-write {} ({} MB) [{}]",
        host::meter::since_launch(),
        if in_world { "world" } else { "startup" },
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
    (sum, line, details)
}

fn tick(in_world: bool, require_opened: bool) -> (Summary, String, Vec<String>) {
    IN_WORLD.store(in_world, Ordering::Relaxed);
    let min_b = min_bytes();
    let candidates: Vec<(usize, usize, bool)> = {
        let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(Default::default);
        let reset = in_world && !t.world_reset_done;
        if reset {
            t.world_reset_done = true;
        }
        let mut out = Vec::new();
        for (i, b) in t.buffers.iter().enumerate() {
            if !b.live || b.len < min_b || !b.is_gpu_written() {
                continue;
            }
            if !b.armed_initial || (reset && b.armed_initial && !b.armed_world) {
                out.push((i, b.va, in_world || reset));
            }
        }
        out
    };

    for (idx, va, is_world) in candidates {
        if require_opened && !crate::homes::is_opened(va) {
            continue;
        }
        let mut g = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = g.as_mut() else { continue };
        if !t.buffers.get(idx).is_some_and(|b| b.live) {
            continue;
        }
        let (lo, hi) = exclusive_interior(t, idx);
        if hi > lo {
            arm_buffer(t, idx, lo, hi, is_world);
        }
    }
    summarize(in_world)
}

fn write_report() {
    let (_, line, details) = summarize(IN_WORLD.load(Ordering::Relaxed));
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
    host::log!(
        "mem: GPU-written buffer read-vs-write guard on (VICTORY_BUF_GUARD filter={:#x}, min={} KiB, world reset at {WORLD_AT_SECS:.0} s)",
        filter_mask(),
        min_bytes() >> 10
    );
    std::thread::Builder::new()
        .name("mem bufguard".into())
        .spawn(move || {
            for round in 0u64.. {
                std::thread::sleep(TICK_EVERY);
                let in_world = host::meter::since_launch() >= WORLD_AT_SECS;
                let (sum, line, details) = tick(in_world, true);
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
        let (sum0, _, _) = tick(false, false);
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

        // World reset re-arms all 4 buffers once; now only buf 2 is read in world.
        let (sum2, _, _) = tick(true, false);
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
        let (sum0, _, _) = tick(false, false);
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
        let (sum, _, _) = tick(false, false);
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
            let (s0, _, _) = tick(false, false);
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
            let (s1, _, _) = tick(false, false);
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
    fn warp_opened_buffer_page_guard_gpu_write_and_cpu_rw_trap() {
        probe_guarded_opened_heaps(true);
    }

    #[test]
    #[ignore]
    fn card_opened_buffer_page_guard_gpu_write_and_cpu_rw_trap() {
        probe_guarded_opened_heaps(false);
    }
}
