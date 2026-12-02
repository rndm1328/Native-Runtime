//! The streaming pool's two windows, as lane E's `stream` sees them: map and unmap events per
//! window in tiles and pool page indices, built from mem's own map events.
//!
//! The windows are the pair the boot makes (a processor-only page window and a GPU window of
//! the same size, made one after the other, exe: X-74); the pool is the one physical-page
//! allocation with flags 0x380 (exe: X-76).

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

use crate::pages::PAGE;
use crate::MapEvent;

/// Flags of the streaming pool's physical-page allocation (exe: X-76).
pub(crate) const POOL_PAGE_FLAGS: u64 = 0x380;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolWindows {
    /// The processor window's base.
    pub cpu: usize,
    /// The GPU window's base (the game's GPU addresses of the pool's resources).
    pub gpu: usize,
    /// Each window's size.
    pub window: usize,
    /// The pool's section (`mem::section`).
    pub section: usize,
    /// The pool's pages.
    pub pages: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolView {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolEvent {
    /// Tiles `tile..` of `view` now show pool pages `pages` (indices in the pool).
    Mapped { view: PoolView, tile: u32, pages: Vec<u32> },
    /// `n` tiles from `tile` of `view` show no page any more.
    Unmapped { view: PoolView, tile: u32, n: u32 },
}

#[derive(Default)]
struct Known {
    /// The last processor-only page window made, waiting for its GPU twin.
    /// (base, size, the thread that made it): the boot makes both on one thread, back to back.
    cpu: std::collections::HashMap<std::thread::ThreadId, (usize, usize)>,
    pair: Option<(usize, usize, usize)>,
    pool: Option<(usize, u32)>,
}

static KNOWN: Mutex<Option<Known>> = Mutex::new(None);
static LISTENERS: RwLock<Vec<fn(&PoolEvent)>> = RwLock::new(Vec::new());
static BATCH_LISTENERS: RwLock<Vec<fn(&[PoolEvent])>> = RwLock::new(Vec::new());
static POOL_CACHE_SEC: AtomicUsize = AtomicUsize::new(0);
static POOL_CACHE_FIRST: AtomicU64 = AtomicU64::new(0);
static POOL_CACHE_PAGES: AtomicU32 = AtomicU32::new(0);
static POOL_CACHE_OWN: AtomicUsize = AtomicUsize::new(0);
static GPU_WIN_BASE: AtomicUsize = AtomicUsize::new(0);
static GPU_WIN_SIZE: AtomicUsize = AtomicUsize::new(0);
static CPU_WIN_BASE: AtomicUsize = AtomicUsize::new(0);
static CPU_WIN_SIZE: AtomicUsize = AtomicUsize::new(0);
static GPU_WIN_VEH: std::sync::Once = std::sync::Once::new();
pub(crate) static GPU_WIN_FAULT_MATERIALIZED: host::Counter = host::Counter::new("mem: virtual-only GPU-window pages faulted in on unexpected processor access (safety net)");
static GPU_WIN_FAULT_RACED: host::Counter = host::Counter::new("mem: virtual-only GPU-window concurrent faults resolved by peer materialization");
static GPU_WIN_FAULT_UNHANDLED: host::Counter = host::Counter::new("mem: GPU-window access faults left unhandled (unmapped or inaccessible)");
static FOREIGN: host::Counter = host::Counter::new("mem: pages of another allocation mapped in the streaming windows");
static POOL_EVENTS: host::Counter = host::Counter::new("mem: streaming pool events");

/// Deferred `UnmapViewOfFile2` on the separate processor-only streaming page window (`w.cpu`):
/// unmaps update logical mappings and notify `stream` immediately while leaving the OS section
/// view parked until a conflicting remap, section close, or region release (avoiding synchronous
/// cross-core TLB shootdowns during streaming bursts). On by default; set
/// `VICTORY_MEM_DEFER_CPU_UNMAP=0` to restore eager `UnmapViewOfFile2` on `w.cpu`. It stays on
/// under `VICTORY_POOL_RELEASE=trim`: the trim is told of each parked span (`release::parked`) and
/// drops it from the working set on its own thread, with no unmap.
pub(crate) fn defer_cpu_unmap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_DEFER_CPU_UNMAP").as_deref() != Ok("0"))
}

/// Whether `[va, va + len)` lies inside the separate processor-only streaming page window (`w.cpu`
/// when `w.cpu != w.gpu`, lock-free). GPU resources and acceleration structures never live there.
#[inline]
pub(crate) fn is_cpu_only_window(va: usize, len: usize) -> bool {
    let base = CPU_WIN_BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    let size = CPU_WIN_SIZE.load(Ordering::Relaxed);
    va >= base && va.checked_add(len).is_some_and(|end| end <= base + size)
}

/// Whether `[va, va + len)` lies inside the separate processor-only streaming page window with
/// deferred `UnmapViewOfFile2` active (lock-free).
#[inline]
pub(crate) fn is_deferred_cpu_window(va: usize, len: usize) -> bool {
    if !defer_cpu_unmap_on() || crate::bufguard::on() || crate::residue::is_active() {
        return false;
    }
    is_cpu_only_window(va, len)
}

/// Virtual-only GPU window (no Windows `MapViewOfFile3` / `UnmapViewOfFile2` for the CPU-no-access
/// `streaming GPU window` when separate from the processor window). On by default; set
/// `VICTORY_MEM_GPU_WINDOW_REAL_MAP=1` to restore real Windows mappings on the GPU window.
pub(crate) fn gpu_window_virtual_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_GPU_WINDOW_REAL_MAP").as_deref() != Ok("1"))
}

/// Whether the streaming GPU window is currently active in virtual-only mode.
pub fn gpu_window_virtual_only_active() -> bool {
    GPU_WIN_BASE.load(Ordering::Acquire) != 0
}

/// Whether `[va, va + len)` lies inside the virtual-only streaming GPU window (lock-free).
#[inline]
pub(crate) fn is_virtual_gpu_window(va: usize, len: usize) -> bool {
    let base = GPU_WIN_BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    let size = GPU_WIN_SIZE.load(Ordering::Relaxed);
    va >= base && va.checked_add(len).is_some_and(|end| end <= base + size)
}

unsafe extern "system" fn gpu_window_fault(info: *mut windows::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    let rec = unsafe { &*(*info).ExceptionRecord };
    if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_va = rec.ExceptionInformation[1];
    let base = GPU_WIN_BASE.load(Ordering::Acquire);
    if base == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let size = GPU_WIN_SIZE.load(Ordering::Relaxed);
    if fault_va < base || fault_va >= base + size {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if crate::state_owned_by_current_thread() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let tile_va = fault_va & !(PAGE - 1);
    let write = rec.ExceptionInformation[0] != 0;
    match crate::state().pages.materialize_virtual_tile(tile_va, fault_va, write) {
        crate::pages::MaterializeOutcome::Materialized => {
            if GPU_WIN_FAULT_MATERIALIZED.hit() <= 16 {
                let rip = unsafe { (*(*info).ContextRecord).Rip };
                host::log!("mem: virtual-only GPU-window fault at {fault_va:#x} (RIP {rip:#x}, write={write}): materialized real view");
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
        crate::pages::MaterializeOutcome::AlreadyReady => {
            GPU_WIN_FAULT_RACED.hit();
            EXCEPTION_CONTINUE_EXECUTION
        }
        crate::pages::MaterializeOutcome::Unhandled(reason) => {
            if GPU_WIN_FAULT_UNHANDLED.hit() <= 16 {
                let rip = unsafe { (*(*info).ContextRecord).Rip };
                host::log!("mem: GPU-window fault at {fault_va:#x} (RIP {rip:#x}, write={write}) NOT materialized: {reason}");
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
}

fn install_gpu_window_veh(base: usize, size: usize) {
    if !gpu_window_virtual_only() {
        return;
    }
    GPU_WIN_VEH.call_once(|| unsafe {
        windows::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(gpu_window_fault));
    });
    GPU_WIN_SIZE.store(size, Ordering::Relaxed);
    GPU_WIN_BASE.store(base, Ordering::Release);
}

pub(crate) fn clear_virtual_gpu_window_if_in(addr: usize, len: usize) {
    let base = GPU_WIN_BASE.load(Ordering::Acquire);
    if base != 0 {
        let size = GPU_WIN_SIZE.load(Ordering::Relaxed);
        if addr < base + size && addr + len > base {
            GPU_WIN_BASE.store(0, Ordering::Release);
        }
    }
    let cbase = CPU_WIN_BASE.load(Ordering::Acquire);
    if cbase != 0 {
        let csize = CPU_WIN_SIZE.load(Ordering::Relaxed);
        if addr < cbase + csize && addr + len > cbase {
            CPU_WIN_BASE.store(0, Ordering::Release);
        }
    }
}

pub(crate) fn invalidate_pool_cache(section: usize) {
    if POOL_CACHE_OWN.load(Ordering::Acquire) != 0 && POOL_CACHE_SEC.load(Ordering::Relaxed) == section {
        POOL_CACHE_OWN.store(0, Ordering::Release);
    }
}

/// The base of mem's own view of the pool's section `section`, without the state lock: known once
/// `pool_page_bytes` has read a page of it (a section in one piece, its own view mapped).
pub(crate) fn pool_own_view(section: usize) -> Option<usize> {
    let own = POOL_CACHE_OWN.load(Ordering::Acquire);
    (own != 0 && POOL_CACHE_SEC.load(Ordering::Relaxed) == section).then_some(own)
}

/// Called for every region mem makes.
pub(crate) fn region_made(what: &str, base: usize, size: usize) {
    let me = std::thread::current().id();
    let mut g = KNOWN.lock().unwrap();
    let k = g.get_or_insert_with(Default::default);
    match what {
        "processor-only page window" => {
            k.cpu.insert(me, (base, size));
        }
        "streaming GPU window" => match k.cpu.remove(&me).filter(|c| c.1 == size) {
            Some((c, _)) => {
                k.pair = Some((c, base, size));
                if c != base {
                    CPU_WIN_SIZE.store(size, Ordering::Relaxed);
                    CPU_WIN_BASE.store(c, Ordering::Release);
                    install_gpu_window_veh(base, size);
                } else {
                    CPU_WIN_BASE.store(0, Ordering::Release);
                    GPU_WIN_BASE.store(0, Ordering::Release);
                }
            }
            None => host::log!("mem: a streaming GPU window with no processor-only twin of its size made just before on its thread"),
        },
        // The twins are made back to back (exe: X-74): anything between ends the wait.
        _ => {
            k.cpu.remove(&me);
        }
    }
}

/// Called for every physical-page allocation.
pub(crate) fn pages_made(flags: u64, section: usize, count: u64) {
    if flags == POOL_PAGE_FLAGS {
        POOL_CACHE_OWN.store(0, Ordering::Release);
        KNOWN.lock().unwrap().get_or_insert_with(Default::default).pool = Some((section, count as u32));
    }
}

/// The streaming pool's two windows, once the pair and the pool both exist.
pub fn pool_windows() -> Option<PoolWindows> {
    let g = KNOWN.lock().unwrap();
    let k = g.as_ref()?;
    let ((cpu, gpu, window), (section, pages)) = (k.pair?, k.pool?);
    Some(PoolWindows { cpu, gpu, window, section, pages })
}

/// Whether section `id` is the streaming pool's (known from its allocation on, windows or not).
pub(crate) fn is_pool_section(id: usize) -> bool {
    KNOWN.lock().unwrap().as_ref().and_then(|k| k.pool).is_some_and(|(sec, _)| sec == id)
}

/// Call `f` for every map and unmap in the streaming pool's windows, outside mem's lock.
pub fn on_pool(f: fn(&PoolEvent)) {
    LISTENERS.write().unwrap().push(f);
}

/// Call `f` once per map/unmap/scatter batch with all resulting pool events in order, outside mem's lock.
pub fn on_pool_batch(f: fn(&[PoolEvent])) {
    BATCH_LISTENERS.write().unwrap().push(f);
}

/// A game page number to its index in the streaming pool.
pub fn pool_page(page: u64) -> Option<u32> {
    let w = pool_windows()?;
    let (sec, off) = crate::page_of(page)?;
    (sec == w.section).then(|| (off / PAGE as u64) as u32)
}

/// The game page number of the streaming pool's page `index` (the inverse of `pool_page`), for
/// calls that name pool pages by index (copy-queue page mappings): map it with `mem::map_pages`.
pub fn pool_page_number(index: u32) -> Option<u64> {
    let w = pool_windows()?;
    crate::pages::page_number_cached(w.section, index as u64)
}

/// A processor pointer to the streaming pool's 64 KiB page `index`, through mem's own view of
/// the pool section (or its card copy if moved to a card heap via `CARD_PAGES`). Lock-free on
/// the common path once the pool section's own view is mapped.
pub fn pool_page_bytes(index: u32) -> Option<*mut u8> {
    let own = POOL_CACHE_OWN.load(Ordering::Acquire);
    if own != 0 {
        let pages = POOL_CACHE_PAGES.load(Ordering::Relaxed);
        if index >= pages {
            return None;
        }
        let first = POOL_CACHE_FIRST.load(Ordering::Relaxed);
        let pn = (first + index as u64) << 4;
        if let Some(card_ptr) = crate::card_page_bytes(pn) {
            return Some(card_ptr);
        }
        return Some((own + (index as usize) * PAGE) as *mut u8);
    }
    let w = pool_windows()?;
    let (pn, ptr) = {
        let mut s = crate::state();
        let pn = s.pages.page_number(w.section, index as u64)?;
        let ptr = s.pages.page_bytes(pn)?;
        if let Some((first, pages, own)) = s.pages.pool_cache_info(w.section) {
            POOL_CACHE_SEC.store(w.section, Ordering::Relaxed);
            POOL_CACHE_FIRST.store(first, Ordering::Relaxed);
            POOL_CACHE_PAGES.store(pages, Ordering::Relaxed);
            POOL_CACHE_OWN.store(own, Ordering::Release);
        }
        (pn, ptr)
    };
    if let Some(card_ptr) = crate::card_page_bytes(pn) {
        return Some(card_ptr);
    }
    Some(ptr)
}

/// mem's map events to pool events.
pub(crate) fn translate(ev: &[MapEvent]) {
    let l: Vec<fn(&PoolEvent)> = LISTENERS.read().unwrap().clone(); // called with no lock of mem's held
    let bl: Vec<fn(&[PoolEvent])> = BATCH_LISTENERS.read().unwrap().clone();
    let Some(w) = pool_windows() else { return };
    let serving = SERVING.with(|s| s.get());
    let view_of = |va: usize| {
        if w.cpu == w.gpu && va >= w.cpu && va < w.cpu + w.window {
            Some((serving.unwrap_or(PoolView::Cpu), ((va - w.cpu) / PAGE) as u32))
        } else if va >= w.cpu && va < w.cpu + w.window {
            Some((PoolView::Cpu, ((va - w.cpu) / PAGE) as u32))
        } else if va >= w.gpu && va < w.gpu + w.window {
            Some((PoolView::Gpu, ((va - w.gpu) / PAGE) as u32))
        } else {
            None
        }
    };
    let mut out = Vec::with_capacity(ev.len());
    for e in ev {
        let p = match *e {
            MapEvent::Mapped { va, len, section, offset } => {
                let Some((view, tile)) = view_of(va) else { continue };
                if section != w.section {
                    FOREIGN.hit();
                    continue;
                }
                let first = (offset / PAGE as u64) as u32;
                if view == PoolView::Gpu {
                    crate::resident::pages_mapped_for_card(first, (len / PAGE) as u32);
                }
                crate::release::pool_mapped(view, tile, first, (len / PAGE) as u32);
                PoolEvent::Mapped { view, tile, pages: (first..first + (len / PAGE) as u32).collect() }
            }
            MapEvent::Unmapped { va, len } => {
                let Some((view, tile)) = view_of(va) else { continue };
                crate::release::pool_unmapped(view, tile, (len / PAGE) as u32);
                PoolEvent::Unmapped { view, tile, n: (len / PAGE) as u32 }
            }
        };
        out.push(p);
    }
    if runs_on() {
        out = joined(out);
    }
    if !out.is_empty() {
        POOL_EVENTS.add(out.len() as u64);
        if !l.is_empty() {
            for p in &out {
                for f in l.iter() {
                    f(p);
                }
            }
        }
        for f in bl.iter() {
            f(&out);
        }
    }
}

// ---- One window for both views (the game's own single-window layout; exe: B-14, X-140, X-141) ----
//
// The boot asks for a processor window and a GPU window of the same pages. On PC they are one
// view: the GPU window's reservation answers the processor window's base. The game then skips
// its card-to-processor readback (list slot 62) and its address translations between the windows
// become no-ops. Each 64 KiB tile holds one page at a time, and the streamer maps it through
// either window or both (exe: B-14). So mem keeps, per tile, which views have it mapped: the
// first map shows the page; a second view's map of the same page only tells stream; the page goes
// when the last view unmaps it. A second view mapping a different page is counted (B-14 says
// never) and shown. Two windows by default; `VICTORY_MEM_ONE_POOL_WINDOW=1` makes them one.

/// One window for both views.
pub(crate) fn one_window() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Off by default: b-toc1 showed the game map another page through one view while the other
    // still held the tile, and its archive table read through the remapped page (the gate3a trap).
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_ONE_POOL_WINDOW").as_deref() == Ok("1"))
}

/// The GPU window's base when it shares the processor window: that window, if it waits for a
/// twin of this size.
pub(crate) fn twin(size: usize) -> Option<usize> {
    if !one_window() {
        return None;
    }
    let g = KNOWN.lock().unwrap();
    let me = std::thread::current().id();
    g.as_ref()?.cpu.get(&me).filter(|c| c.1 == size).map(|c| c.0)
}

/// Per tile of the shared window: the views that map it (bit 0 processor, bit 1 GPU) and its page.
static SHARED: Mutex<Option<std::collections::HashMap<u32, (u8, u64)>>> = Mutex::new(None);
static SECOND_VIEW: host::Counter = host::Counter::new("mem: shared pool window: a second view's map of a tile's page (stream told, nothing remapped)");
static KEPT: host::Counter = host::Counter::new("mem: shared pool window: unmaps kept while the other view still maps the tile");
static DIFFERENT: host::Counter = host::Counter::new("mem: shared pool window: a view mapped a page other than the one the other view maps there (remapped: that view now sees it)");
static REMAPPED: host::Counter = host::Counter::new("mem: shared pool window: a view mapped another page over its own (replaced, as the console does)");

thread_local! {
    /// The view whose call is being served, for the real events it causes.
    static SERVING: std::cell::Cell<Option<PoolView>> = const { std::cell::Cell::new(None) };
}

/// What to do for one page of a map or unmap through `view`: `true` when mem maps or unmaps it
/// for real (its events then carry `view`), `false` when only stream is told (`told`).
/// A change only stream hears of: (view, tile, the page for a map; none for an unmap).
pub(crate) type Told = (PoolView, u32, Option<u64>);

pub(crate) fn shared_step(va: usize, page: Option<u64>, view: PoolView, told: &mut Vec<Told>) -> bool {
    let Some(w) = pool_windows().filter(|w| w.cpu == w.gpu && va >= w.cpu && va < w.cpu + w.window) else {
        return true;
    };
    let tile = ((va - w.cpu) / PAGE) as u32;
    let bit = if view == PoolView::Cpu { 1u8 } else { 2 };
    let mut g = SHARED.lock().unwrap();
    let t = g.get_or_insert_with(Default::default).entry(tile).or_insert((0, 0));
    match page {
        Some(p) if t.0 != 0 && t.1 == p => {
            t.0 |= bit;
            SECOND_VIEW.hit();
            told.push((view, tile, Some(p)));
            false
        }
        Some(p) => {
            // The other view holds the tile's page: one window cannot show both. B-14 says never.
            if t.0 & !bit != 0 {
                if DIFFERENT.hit() <= 8 {
                    host::log!("mem: shared pool window: tile {tile} shows page {:#x} (views {:#b}), the {view:?} view maps {p:#x} on thread {:?}", t.1, t.0, std::thread::current().id());
                }
                *t = (bit, p);
            } else {
                if t.0 != 0 {
                    REMAPPED.hit();
                }
                *t = (t.0 | bit, p);
            }
            true
        }
        None if t.0 & !bit != 0 => {
            t.0 &= !bit;
            KEPT.hit();
            told.push((view, tile, None));
            false
        }
        None => {
            t.0 = 0;
            true
        }
    }
}

/// Serve `f` as `view`'s call (its real map events carry that view).
pub(crate) fn serving<R>(view: PoolView, f: impl FnOnce() -> R) -> R {
    SERVING.with(|s| s.set(Some(view)));
    let r = f();
    SERVING.with(|s| s.set(None));
    r
}

static JOINED: host::Counter = host::Counter::new("mem: streaming pool events joined into the event of the tile before (VICTORY_POOL_EVENT_RUNS=1)");

/// `VICTORY_POOL_EVENT_RUNS=1`: what one map call changed in the streaming windows is told in runs
/// of tiles (`joined`), not a piece or a tile at a time. Off by default.
fn runs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_POOL_EVENT_RUNS").as_deref() == Ok("1"))
}

/// `ev` in its order, each event joined into the one before it when it is the same view's, the
/// same kind's (pages shown, or none) and starts at the tile after the other's last: a listener
/// sees the same tiles change in the same order, in fewer events.
fn joined(ev: Vec<PoolEvent>) -> Vec<PoolEvent> {
    let mut out: Vec<PoolEvent> = Vec::with_capacity(ev.len().min(16));
    for e in ev {
        match (out.last_mut(), &e) {
            (Some(PoolEvent::Mapped { view: v, tile: t, pages }), PoolEvent::Mapped { view, tile, pages: more }) if v == view && *t as u64 + pages.len() as u64 == *tile as u64 => {
                pages.extend_from_slice(more);
                JOINED.hit();
            }
            (Some(PoolEvent::Unmapped { view: v, tile: t, n }), PoolEvent::Unmapped { view, tile, n: more }) if v == view && *t as u64 + *n as u64 == *tile as u64 => {
                *n += more;
                JOINED.hit();
            }
            _ => out.push(e),
        }
    }
    out
}

/// The events of `told`, in its order, one a tile; with `runs`, joined (`joined`). `index` is
/// `pool_page`; a page of another allocation is counted and left out.
fn events_of(told: Vec<Told>, runs: bool, index: impl Fn(u64) -> Option<u32>) -> Vec<PoolEvent> {
    let mut out: Vec<PoolEvent> = Vec::with_capacity(told.len());
    for (view, tile, page) in told {
        out.push(match page {
            Some(pg) => match index(pg) {
                Some(i) => PoolEvent::Mapped { view, tile, pages: vec![i] },
                None => {
                    FOREIGN.hit();
                    continue;
                }
            },
            None => PoolEvent::Unmapped { view, tile, n: 1 },
        });
    }
    if runs {
        joined(out)
    } else {
        out
    }
}

#[cfg(test)]
#[test]
fn a_calls_changes_are_told_in_runs_of_tiles() {
    use PoolView::{Cpu, Gpu};
    // Page numbers stand for themselves, less 100; 7 is another allocation's.
    let index = |p: u64| (p != 7).then(|| (p - 100) as u32);
    let told: Vec<Told> = vec![
        (Gpu, 4, Some(110)),
        (Gpu, 5, Some(130)),
        (Gpu, 6, Some(120)),
        (Gpu, 8, Some(121)),
        (Gpu, 9, None),
        (Gpu, 10, None),
        (Cpu, 11, None),
        (Cpu, 12, Some(140)),
        (Cpu, 13, Some(7)),
        (Cpu, 14, Some(141)),
        (Cpu, 13, Some(142)),
    ];
    // Off: an event a tile, as before.
    let each = events_of(told.clone(), false, index);
    assert_eq!(each.len(), 10, "one event a tile; the other allocation's page is left out");
    assert_eq!(each[0], PoolEvent::Mapped { view: Gpu, tile: 4, pages: vec![10] });
    assert_eq!(each[4], PoolEvent::Unmapped { view: Gpu, tile: 9, n: 1 });
    // On: neighbours of one view and one kind joined, in order.
    let runs = events_of(told, true, index);
    assert_eq!(
        runs,
        vec![
            PoolEvent::Mapped { view: Gpu, tile: 4, pages: vec![10, 30, 20] },
            PoolEvent::Mapped { view: Gpu, tile: 8, pages: vec![21] },
            PoolEvent::Unmapped { view: Gpu, tile: 9, n: 2 },
            PoolEvent::Unmapped { view: Cpu, tile: 11, n: 1 },
            PoolEvent::Mapped { view: Cpu, tile: 12, pages: vec![40] },
            PoolEvent::Mapped { view: Cpu, tile: 14, pages: vec![41] },
            PoolEvent::Mapped { view: Cpu, tile: 13, pages: vec![42] },
        ],
        "a gap, another view, another kind, a page left out and a step back each start an event"
    );
    // The tiles and pages told are the same either way.
    let flat = |ev: &[PoolEvent]| -> Vec<(PoolView, u32, Option<u32>)> {
        ev.iter()
            .flat_map(|e| match e {
                PoolEvent::Mapped { view, tile, pages } => pages.iter().enumerate().map(|(k, &p)| (*view, tile + k as u32, Some(p))).collect::<Vec<_>>(),
                PoolEvent::Unmapped { view, tile, n } => (0..*n).map(|k| (*view, tile + k, None)).collect(),
            })
            .collect()
    };
    assert_eq!(flat(&each), flat(&runs));
    // Events of several tiles each (a map call outside the shared window) join the same way.
    let pieces = vec![
        PoolEvent::Mapped { view: Gpu, tile: 0, pages: vec![3, 4] },
        PoolEvent::Mapped { view: Gpu, tile: 2, pages: vec![9] },
        PoolEvent::Unmapped { view: Gpu, tile: 3, n: 2 },
        PoolEvent::Unmapped { view: Gpu, tile: 5, n: 1 },
        PoolEvent::Mapped { view: Gpu, tile: 7, pages: vec![1] },
    ];
    let whole = joined(pieces.clone());
    assert_eq!(whole, vec![PoolEvent::Mapped { view: Gpu, tile: 0, pages: vec![3, 4, 9] }, PoolEvent::Unmapped { view: Gpu, tile: 3, n: 3 }, PoolEvent::Mapped { view: Gpu, tile: 7, pages: vec![1] }]);
    assert_eq!(flat(&pieces), flat(&whole));
}

#[cfg(test)]
#[test]
fn on_pool_batch_receives_all_events_of_one_translate_call_together() {
    let _serial = crate::serial();
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<Vec<PoolEvent>>> = Mutex::new(Vec::new());
    fn cap(ev: &[PoolEvent]) {
        SEEN.lock().unwrap().push(ev.to_vec());
    }
    // Exercise `dispatch_batch` directly without mutating process-global `KNOWN` (which other
    // parallel `mem` tests bind to real placeholder windows).
    on_pool_batch(cap);
    SEEN.lock().unwrap().clear();
    let sample = vec![
        PoolEvent::Mapped { view: PoolView::Cpu, tile: 2, pages: vec![0, 1] },
        PoolEvent::Unmapped { view: PoolView::Cpu, tile: 2, n: 1 },
    ];
    let bl: Vec<fn(&[PoolEvent])> = BATCH_LISTENERS.read().unwrap().clone();
    for f in bl {
        f(&sample);
    }
    let batches = SEEN.lock().unwrap().clone();
    assert_eq!(batches.len(), 1, "one batch dispatch invokes batch listener once");
    assert_eq!(batches[0], sample);
}

/// Tell stream what a shared-window call changed only in its books (no mem lock held).
pub(crate) fn tell(told: Vec<Told>) {
    if told.is_empty() {
        return;
    }
    let l: Vec<fn(&PoolEvent)> = LISTENERS.read().unwrap().clone(); // called with no lock of mem's held
    let bl: Vec<fn(&[PoolEvent])> = BATCH_LISTENERS.read().unwrap().clone();
    let out = events_of(told, runs_on(), pool_page);
    if !out.is_empty() {
        POOL_EVENTS.add(out.len() as u64);
        if !l.is_empty() {
            for p in &out {
                for f in l.iter() {
                    f(p);
                }
            }
        }
        for f in bl.iter() {
            f(&out);
        }
    }
}

/// The shared window's book for the tile holding `va`: (tile, views bits, page), if `va` is in it.
pub(crate) fn shared_book(va: usize) -> Option<(u32, Option<(u8, u64)>)> {
    let w = pool_windows().filter(|w| w.cpu == w.gpu && va >= w.cpu && va < w.cpu + w.window)?;
    let tile = ((va - w.cpu) / PAGE) as u32;
    Some((tile, SHARED.lock().unwrap().as_ref().and_then(|m| m.get(&tile).copied())))
}
