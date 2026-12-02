//! mem: the 12 console memory functions and the four kinds of memory (PLAN section 5).
//!
//! Every region the game asks for is homed at its own call, from the class it declares
//! (allocation type, flags, protection), and kept in one table with its kind and its home:
//! - processor-only reservations and commits, and the coherent pools (read-back memory: the card
//!   writes, the processor reads), are plain Windows memory, committed whole; the write-only
//!   uncached commit is a GPU upload heap from the start (`card::commit_on_card`);
//! - every region that takes physical pages later is a real Windows placeholder, and physical
//!   pages are pages of a section, mapped as views exactly where the game maps them (`pages`);
//! - the write-only pool sits in the window [4 GiB, 2^37) and moves onto two processor-writable
//!   card heaps at the same address once `gfx` hands down the device (`card`).
//! Anything outside the table is answered so the game goes on (`gap!`: host's stop that goes on);
//! strict runs (`VICTORY_STRICT=1`) and tests stop there instead.
//!
//! **Lock order (mem and its callers).** mem's locks are leaves: mem never calls out while
//! holding one, so any caller (stream with its wire lock, gfx with its own) may call any mem
//! function. Map listeners (`on_map`) and pool listeners (`on_pool`) are called from a copy of
//! their list, with no mem lock held, after the state lock is released. A home's resource that
//! is dropped (`set_home`, `clear_home`, `set_outer_home`, `clear_outer_home`) is dropped after
//! the homes lock is released, so gfx's deferred release can take gfx's locks. The tests
//! `a_listener_that_locks_does_not_stall_a_thread_holding_its_lock` and
//! `a_released_home_does_not_stall_a_lookup_from_the_release_hooks_lock_holder` stall on any
//! change that breaks this.

/// Something mem has no full answer for: host's stop that goes on (`WENT ON <name>`, counted;
/// `VICTORY_STRICT=1` and mem's own tests stop), then the caller gives the answer.
macro_rules! gap {
    ($name:literal) => {
        host::stop!($name, ())
    };
}

mod budget;
mod bufdetect;
mod bufguard;
mod card;
mod cardtrim;
mod coherent_mirror;
mod contract;
mod gh_mirror;
mod homes;
mod opened;
pub mod ledger;
pub mod o3;
pub mod residency;
mod honest;
pub mod ownership;
mod pages;
mod release;
mod resident;
mod source_regions;
pub use source_regions::{is_committed_readable, is_direct_readable};
mod residue;
mod resources;
mod ring;
mod space;
mod streaming;
pub mod census;
mod watch;
mod viewed;

pub use budget::{prepare_ram_log, ram_error_line, set_streamed};
pub use card::{attach_device, gpu_upload_heap, in_write_only_pool, internal_gpu_upload_on, supports_gpu_upload, write_combined, write_combined_range, write_only_heaps, WINDOW};
pub use coherent_mirror::{
    bind_vb_ib as coherent_vb_ib_gpu, discard_list as coherent_mirror_discard_list,
};

/// Flush CPU-cached -> VRAM mirrors (`gh_mirror` dirty 4 KiB pages and `coherent_mirror`
/// dirty static + pending dynamic VB/IB slices for `list_ids`) immediately before
/// `ExecuteCommandLists`.
pub fn flush_mirrors(
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
    list_ids: &[usize],
) {
    gh_mirror::flush();
    coherent_mirror::flush(fence, value, list_ids);
}

/// Record a GPU write targeting `[va, va + len)` (`kind`: 0 UAV view, 1 root UAV, 2 copy dest,
/// 3 query resolve, 4 `homes.rs` `Access::Write` slow-form lookup) for any enabled detector/guard.
pub fn note_gpu_write(va: u64, len: u64, kind: u8) {
    coherent_mirror::note_non_bind_access(va as usize, len as usize, Access::Write);
    bufdetect::note_gpu_write(va, len, kind);
    bufguard::note_gpu_write(va, len, kind);
    ownership::note_gpu_write(va, len, kind);
    o3::note_gpu_write(va, len);
}
pub use homes::{aligned_home, outer_filled, has_any_texture_home, has_texture_home, buffer_home, buffer_homes, known_buffer_homes, known_covering, home_covering_for_dir, card_reads, card_reads_lent, on_homes_changed, registered_covering, registered_home, clear_home, clear_home_if, clear_outer_home, gpu_address, gpu_at, home, home_covering, home_covering_lent, home_for, home_gen, set_home, set_outer_home, set_outer_home_filled, set_outer_homes_filled, set_release_later, slow_line, Access, GpuHome, HomeLent, Use};
pub use pages::{MapEvent, PAGE};
pub use resources::{area_shared_fallback, area_shared_home, area_shared_placed, area_shared_twinned, buffer_made, live_resource_at, resource_made, resource_released, resource_spans, AreaFallback, ResourceHome, Span};
pub use release::{drop_from_working_set, pool_page_in_window, pool_page_in_window_now, pool_page_wholly, pool_page_window_filled};
pub use resident::in_working_set;
pub use residue::{graphics_page_sent, read_census_holds};
pub use viewed::viewed;
pub use ring::{chunk_handed, ring_address, ring_flush, ring_home};
pub use streaming::{gpu_window_virtual_only_active, on_pool, on_pool_batch, pool_page, pool_page_bytes, pool_page_number, pool_windows, PoolEvent, PoolView, PoolWindows};

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use windows::Win32::Foundation::{GetLastError, HANDLE};
use windows::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
use windows::Win32::System::Memory::*;
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// The four kinds of PLAN section 5. Nothing else exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 1: sent to the card once at arrival (the streaming pool's graphics pages).
    StaticAsset = 1,
    /// 2: per-frame data the processor writes and never reads back.
    PerFrame = 2,
    /// 3: results the card makes for the processor, read after a fence.
    CardResults = 3,
    /// 4: processor-only.
    ProcessorOnly = 4,
}

/// Where a region's bytes live on this PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// Plain Windows memory, committed whole at the call.
    Plain,
    /// A Windows placeholder; pages arrive as section views.
    Placeholder,
    /// A part the game cut out of a placeholder of ours and re-declared (bookkeeping only).
    Part,
    /// The write-only pool: PC memory in its window until the device comes, then card heaps.
    WriteOnlyPool,
}

#[derive(Clone, Copy)]
struct Class {
    ty: u32,
    flags: u64,
    protect: u32,
    kind: Kind,
    home: Home,
    what: &'static str,
}

const fn class(ty: u32, flags: u64, protect: u32, kind: Kind, home: Home, what: &'static str) -> Class {
    Class { ty, flags, protect, kind, home, what }
}

use Home::*;
use Kind::*;

/// Every class the game declares, as (allocation type, flags, page protection): the console's own
/// constants as the game passes them (exe: X-70, X-74..X-76, B-01.13-15). A class not here stops the start.
const CLASSES: &[Class] = &[
    class(0x20402000, 0x21, 0x4, ProcessorOnly, Placeholder, "processor-only page window"),
    class(0x20402000, 0x3, 0x801, StaticAsset, Placeholder, "streaming GPU window"),
    class(0x20402000, 0x23, 0x2004, StaticAsset, Placeholder, "streaming pool view"),
    class(0x20402000, 0x23, 0x2404, PerFrame, Placeholder, "write-only placeholder area"),
    class(0x20003000, 0x183, 0x22004, CardResults, Plain, "coherent pool"),
    class(0x20003000, 0x283, 0x2404, PerFrame, WriteOnlyPool, "write-only pool"),
    class(0x20003000, 0x283, 0x2004, CardResults, Plain, "graphics read-write commit"),
    class(0x20401000, 0x283, 0x42404, PerFrame, Plain, "write-only commit, uncached"),
    class(0x20403000, 0x181, 0x4, ProcessorOnly, Plain, "processor-only commit"),
    class(0x42000, 0x7, 0x1, PerFrame, Placeholder, "graphics heap"),
    class(0x20406000, 0x27, 0x1004, PerFrame, Part, "graphics heap part (GPU read-only)"),
    class(0x20406000, 0x27, 0x1404, PerFrame, Part, "graphics heap part (GPU read-only, write-combined)"),
    class(0x20406000, 0x27, 0x8404, PerFrame, Part, "graphics heap part (tables and constants)"),
    class(0x20406000, 0x27, 0x2404, PerFrame, Part, "graphics heap part (write-combined)"),
    class(0x20406000, 0x27, 0x2004, PerFrame, Part, "graphics heap part (cached)"),
];

/// Tests that reserve memory run one at a time: a move onto the card frees a range for a moment,
/// and another test's allocation landing there would take its address.
#[cfg(test)]
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    static S: Mutex<()> = Mutex::new(());
    static DBG: std::sync::Once = std::sync::Once::new();
    let g = S.lock().unwrap_or_else(|e| e.into_inner());
    // Enable the D3D12 debug layer once before any test creates a process-singleton WARP device;
    // calling `EnableDebugLayer` later after `attach_device` holds a live `ID3D12Device` removes it.
    DBG.call_once(|| unsafe {
        let mut dbg: Option<windows::Win32::Graphics::Direct3D12::ID3D12Debug> = None;
        if windows::Win32::Graphics::Direct3D12::D3D12GetDebugInterface(&mut dbg).is_ok() {
            if let Some(d) = dbg {
                d.EnableDebugLayer();
            }
        }
    });
    g
}

/// Number of known console memory classes (`CLASSES.len()`).
pub const CLASS_COUNT: usize = CLASSES.len();

/// The index of a class by its name (the slow-form counts), or the table's length when unknown.
pub(crate) fn class_index(what: &str) -> usize {
    CLASSES.iter().position(|c| c.what == what).unwrap_or(CLASSES.len())
}

/// Human-readable name of memory class index `k`.
pub fn class_name(k: usize) -> &'static str {
    CLASSES.get(k).map_or("unknown class", |c| c.what)
}

/// Compact class index (`0..CLASS_COUNT`, or `CLASS_COUNT` if outside mem's regions) of `va`.
#[inline]
pub fn class_index_at(va: usize) -> u8 {
    region_meta_at(va).map_or(CLASS_COUNT as u8, |(_, _, _, k, _)| k.min(CLASS_COUNT as u8))
}

/// Human-readable region class name at `va`, or `"none"` if `va` lies outside mem's regions.
#[inline]
pub fn region_what_at(va: usize) -> &'static str {
    region_meta_at(va).map_or("none", |(_, _, _, k, _)| class_name(k as usize))
}

/// Whether `va` lies inside a CPU-cached `coherent pool` region (used to route tiny 48-byte
/// ray-tracing transforms through `Unpack::plain` instead of pinning 2 MiB PC slabs).
#[inline]
pub fn is_coherent_pool(va: u64) -> bool {
    region_what_at(va as usize) == "coherent pool"
}

/// Lock-free view-cache bypass class tags for `gfx::viewcache` (I2, fixed table from D4):
/// - `1`: `"graphics heap part (tables and constants)"`
/// - `2`: `"graphics heap part (write-combined)"`
/// - `3`: `"streaming GPU window"`
/// - `0`: all other classes (kept cached)
pub const BYPASS_CLASS_NONE: u8 = 0;
pub const BYPASS_CLASS_GH_TABLES: u8 = 1;
pub const BYPASS_CLASS_GH_WC: u8 = 2;
pub const BYPASS_CLASS_STREAM_WIN: u8 = 3;

static BYPASS_BOUNDS: [(AtomicUsize, AtomicUsize); 3] = [
    (AtomicUsize::new(0), AtomicUsize::new(0)),
    (AtomicUsize::new(0), AtomicUsize::new(0)),
    (AtomicUsize::new(0), AtomicUsize::new(0)),
];
static BYPASS_OVERFLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WO_PLACEHOLDER_BOUNDS: (AtomicUsize, AtomicUsize) = (AtomicUsize::new(0), AtomicUsize::new(0));
static WO_PLACEHOLDER_OVERFLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lock-free check whether `va` lies inside `"write-only placeholder area"` (`viewed.rs` hot path).
#[inline]
pub(crate) fn in_write_only_placeholder(va: usize) -> bool {
    if !WO_PLACEHOLDER_OVERFLOW.load(Ordering::Acquire) {
        let hi = WO_PLACEHOLDER_BOUNDS.1.load(Ordering::Acquire);
        return hi != 0 && va >= WO_PLACEHOLDER_BOUNDS.0.load(Ordering::Relaxed) && va < hi;
    }
    region_at(va).is_some_and(|r| r.what == "write-only placeholder area")
}

#[inline]
fn bypass_tag_for_name(what: &str) -> u8 {
    match what {
        "graphics heap part (tables and constants)" => BYPASS_CLASS_GH_TABLES,
        "graphics heap part (write-combined)" => BYPASS_CLASS_GH_WC,
        "streaming GPU window" => BYPASS_CLASS_STREAM_WIN,
        _ => BYPASS_CLASS_NONE,
    }
}

/// Lock-free classification of `va` into the three D4 single-use dynamic buffer memory classes
/// (`BYPASS_CLASS_*`), or `BYPASS_CLASS_NONE`. Takes zero locks in the normal 1-region-per-class
/// layout (3 relaxed/acquire range checks).
#[inline]
pub fn view_cache_bypass_class(va: usize) -> u8 {
    if va == 0 {
        return BYPASS_CLASS_NONE;
    }
    if !BYPASS_OVERFLOW.load(Ordering::Acquire) {
        for (idx, (lo, hi)) in BYPASS_BOUNDS.iter().enumerate() {
            let h = hi.load(Ordering::Acquire);
            if h != 0 && va >= lo.load(Ordering::Relaxed) && va < h {
                return (idx as u8) + 1;
            }
        }
        return BYPASS_CLASS_NONE;
    }
    let k = class_index_at(va) as usize;
    CLASSES.get(k).map_or(BYPASS_CLASS_NONE, |c| bypass_tag_for_name(c.what))
}

/// Flags bit 2: the region must lie below 4 GiB (exe: B-01.16).
const FLAG_32BIT: u64 = 0x4;

/// One region the game asked for.
#[derive(Clone, Debug)]
pub struct Region {
    pub base: usize,
    pub size: usize,
    pub ty: u32,
    pub flags: u64,
    pub protect: u32,
    pub kind: Kind,
    pub home: Home,
    pub what: &'static str,
}

struct State {
    regions: Vec<Region>,
    pages: pages::Pages,
}

static STATE: Mutex<State> = Mutex::new(State { regions: Vec::new(), pages: pages::Pages::new() });
static LISTENERS: RwLock<Vec<fn(&MapEvent)>> = RwLock::new(Vec::new());
/// Called with (address, bytes) after every decommit or release the game makes (`freed`).
static FREE_LISTENERS: RwLock<Vec<fn(usize, usize)>> = RwLock::new(Vec::new());
static HOOKS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub(crate) static GROWTH: host::Counter = host::Counter::new("mem: table growth");
static REGIONS: host::Counter = host::Counter::new("mem: regions made");
static GONE_UNSEEN: host::Counter = host::Counter::new("mem: regions the game released with its own VirtualFree");
static FREED: host::Counter = host::Counter::new("mem: game VirtualFree calls over memory of ours (regions and homes forgotten at once)");
static FREED_HOMES: host::Counter = host::Counter::new("mem: homes and opened heaps forgotten at a game VirtualFree");

/// The game's own `VirtualFree(addr, size, kind)`, before host passes it to Windows (the address
/// can come back at once): what mem holds there goes now, not when a new region lands on it.
/// A release (0x8000) forgets the regions in the range (size 0: the region at `addr`) and every
/// home over it; a decommit (0x4000) forgets the homes over the range (the bytes are gone), the
/// region stays. Placeholder splits and joins (0x1, 0x2) are mirrored in `Pages`'s placeholder map.
pub fn freed(addr: usize, size: usize, kind: u32) {
    const COALESCE: u32 = 0x1;
    const PRESERVE: u32 = 0x2;
    const DECOMMIT: u32 = 0x4000;
    const RELEASE: u32 = 0x8000;
    if addr == 0 {
        return;
    }
    if kind & PRESERVE != 0 {
        state().pages.note_external_split(addr, size);
        return;
    }
    if kind & COALESCE != 0 {
        state().pages.note_external_coalesce(addr, size);
        return;
    }
    if kind & (RELEASE | DECOMMIT) == 0 {
        return;
    }
    // The state lock and the homes' locks are taken one after the other, never nested (the
    // homes' lookups take the state lock under theirs).
    let (len, regions_gone) = freed_range(addr, size, kind & RELEASE != 0);
    // Free listeners: every decommit or release, with no lock of mem's held (a copy of the list).
    if len != 0 {
        source_regions::invalidate(addr, len);
        coherent_mirror::unregister_region(addr, len);
        gh_mirror::range_freed(addr, len);
        card::range_freed(addr, len);
        cardtrim::range_freed(addr, len);
        bufdetect::range_freed(addr, len);
        bufguard::range_freed(addr, len);
        if kind & RELEASE != 0 {
            bufguard::release_section_backing(addr, len);
        }
        o3::range_freed(addr, len);
        ownership::range_freed(addr, len);
        let l: Vec<fn(usize, usize)> = FREE_LISTENERS.read().unwrap_or_else(|e| e.into_inner()).clone();
        for f in l {
            f(addr, len);
        }
    } else if size != 0 {
        source_regions::invalidate(addr, size);
    }
    if len == 0 || (regions_gone == 0 && !homes::any_over(addr, len)) {
        return;
    }
    FREED.hit();
    FREED_HOMES.add(homes::forget_range(addr, len) as u64);
}

/// Read-mostly mirror of `State::regions` so hot lookups (`region_at`) never contend on `STATE`.
static REGIONS_CACHE: RwLock<Vec<Region>> = RwLock::new(Vec::new());
/// Compact hot metadata mirror of `State::regions`: `(base, size, home, class_idx, card_only)`
/// so `homes::region_home` and `homes::gpu_at` never clone `Region` or scan class-name strings.
static REGIONS_META: RwLock<Vec<(usize, usize, Home, u8, bool)>> = RwLock::new(Vec::new());

/// Fast read-only lookup of the smallest `mem`-tracked region `(base, size)` containing `va`.
pub(crate) fn region_bounds_at(va: usize) -> Option<(usize, usize)> {
    let m = REGIONS_META.read().unwrap_or_else(|e| e.into_inner());
    m.iter()
        .filter(|&&(base, size, ..)| size != 0 && va >= base && va < base.saturating_add(size))
        .min_by_key(|&&(_, size, ..)| size)
        .map(|&(base, size, ..)| (base, size))
}

fn sync_regions_cache(regions: &[Region]) {
    {
        let mut c = REGIONS_CACHE.write().unwrap_or_else(|e| e.into_inner());
        c.clear();
        c.extend_from_slice(regions);
    }
    let mut m = REGIONS_META.write().unwrap_or_else(|e| e.into_inner());
    m.clear();
    let mut bounds = [(0usize, 0usize); 3];
    let mut overflow = false;
    let mut wo_bounds = (0usize, 0usize);
    let mut wo_overflow = false;
    for r in regions {
        m.push((r.base, r.size, r.home, class_index(r.what).min(31) as u8, resources::card_only(r.what)));
        let tag = bypass_tag_for_name(r.what);
        if tag != BYPASS_CLASS_NONE && r.size != 0 {
            let slot = &mut bounds[(tag - 1) as usize];
            if slot.1 == 0 {
                *slot = (r.base, r.base.saturating_add(r.size));
            } else {
                overflow = true;
            }
        }
        if r.what == "write-only placeholder area" && r.size != 0 {
            if wo_bounds.1 == 0 {
                wo_bounds = (r.base, r.base.saturating_add(r.size));
            } else {
                wo_overflow = true;
            }
        }
    }
    // Publish `overflow` first if set, or update bounds then clear `overflow`.
    if overflow {
        BYPASS_OVERFLOW.store(true, Ordering::Release);
    }
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        BYPASS_BOUNDS[i].1.store(0, Ordering::Release);
        BYPASS_BOUNDS[i].0.store(lo, Ordering::Relaxed);
        BYPASS_BOUNDS[i].1.store(hi, Ordering::Release);
    }
    if !overflow {
        BYPASS_OVERFLOW.store(false, Ordering::Release);
    }
    if wo_overflow {
        WO_PLACEHOLDER_OVERFLOW.store(true, Ordering::Release);
    }
    WO_PLACEHOLDER_BOUNDS.1.store(0, Ordering::Release);
    WO_PLACEHOLDER_BOUNDS.0.store(wo_bounds.0, Ordering::Relaxed);
    WO_PLACEHOLDER_BOUNDS.1.store(wo_bounds.1, Ordering::Release);
    if !wo_overflow {
        WO_PLACEHOLDER_OVERFLOW.store(false, Ordering::Release);
    }
}

/// Compact metadata of the smallest region holding `va`: `(base, size, home, class_idx, card_only)`.
#[inline]
pub(crate) fn region_meta_at(va: usize) -> Option<(usize, usize, Home, u8, bool)> {
    let m = REGIONS_META.read().unwrap_or_else(|e| e.into_inner());
    m.iter().filter(|&&(base, size, ..)| va >= base && va < base + size).min_by_key(|&&(_, size, ..)| size).copied()
}

/// The bytes a free covers (a release of size 0 is the whole region at `addr`) and the regions
/// it removed from the table.
fn freed_range(addr: usize, size: usize, release: bool) -> (usize, usize) {
    {
        let mut s = state();
        let len = match (release, size) {
            (true, 0) => s.regions.iter().filter(|r| r.base == addr).map(|r| r.size).max().unwrap_or(0),
            _ => size,
        };
        let before = s.regions.len();
        if release && len != 0 {
            s.pages.drain_deferred_cpu_views_in(addr, len);
            s.pages.unregister_placeholder(addr, len);
            streaming::clear_virtual_gpu_window_if_in(addr, len);
            s.regions.retain(|o| o.base + o.size <= addr || o.base >= addr + len);
            if s.regions.len() != before {
                sync_regions_cache(&s.regions);
            }
        }
        (len, before - s.regions.len())
    }
}
static PAGE_SIZE_ASKED: host::Counter = host::Counter::new("mem: commits asked on large or 64 KiB pages, served on 4 KiB pages");
static MAP_CALLS: host::Counter = host::Counter::new("mem: XMemMapPhysicalPages calls");
static SHOWN_ON_CARD: host::Counter = host::Counter::new("mem: pages mapped into card ranges, their bytes copied in");
static SHOWN_TWICE: host::Counter = host::Counter::new("mem: pages shown both on the card and in PC memory (two copies: writes to one are not seen in the other)");

/// Pages shown in card ranges by copy: address -> page, and page -> address.
static CARD_PAGES: std::sync::RwLock<(std::collections::BTreeMap<usize, u64>, std::collections::BTreeMap<u64, usize>)> =
    std::sync::RwLock::new((std::collections::BTreeMap::new(), std::collections::BTreeMap::new()));
static CARD_PAGES_COUNT: AtomicUsize = AtomicUsize::new(0);
static CARD_PAGES_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static CARD_PAGES_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn sync_card_pages_meta(c: &(std::collections::BTreeMap<usize, u64>, std::collections::BTreeMap<u64, usize>)) {
    let min = c.1.keys().next().copied().unwrap_or(u64::MAX);
    let max = c.1.keys().next_back().copied().unwrap_or(0);
    CARD_PAGES_MIN.store(min, Ordering::Relaxed);
    CARD_PAGES_MAX.store(max, Ordering::Relaxed);
    CARD_PAGES_COUNT.store(c.1.len(), Ordering::Release);
}

#[inline]
pub(crate) fn card_page_bytes(page: u64) -> Option<*mut u8> {
    if CARD_PAGES_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if page < CARD_PAGES_MIN.load(Ordering::Relaxed) || page > CARD_PAGES_MAX.load(Ordering::Relaxed) {
        return None;
    }
    CARD_PAGES.read().unwrap().1.get(&page).map(|&at| at as *mut u8)
}

/// A map into a range on the card (a GPU upload heap mapped at the game's address): each page's
/// bytes are copied in once, as their arrival, and the page's own pointer (`page_bytes`) is the
/// card copy from then on, so DirectStorage writes land where the card reads.
fn show_on_card(va: usize, pages: &[u64]) -> bool {
    for (i, &pg) in pages.iter().enumerate() {
        let at = va + i * PAGE;
        let Some(src) = state().pages.page_bytes(pg) else { return false };
        unsafe { std::ptr::copy_nonoverlapping(src, at as *mut u8, PAGE) };
        let mut c = CARD_PAGES.write().unwrap();
        if let Some(old) = c.0.insert(at, pg) {
            c.1.remove(&old);
        }
        c.1.insert(pg, at);
        sync_card_pages_meta(&c);
    }
    SHOWN_ON_CARD.add(pages.len() as u64);
    true
}

/// An unmap in a card range: the bytes stay on the card; the pages are no longer shown there.
fn card_pages_gone(va: usize, len: usize) {
    let mut c = CARD_PAGES.write().unwrap();
    let gone: Vec<(usize, u64)> = c.0.range(va..va + len).map(|(&a, &p)| (a, p)).collect();
    for (a, p) in gone {
        c.0.remove(&a);
        c.1.remove(&p);
    }
    sync_card_pages_meta(&c);
}

/// Count pages mapped in PC memory that are also shown on the card.
fn shown_twice(_s: &State, va: usize, pages: &[u64]) {
    if CARD_PAGES_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let c = CARD_PAGES.read().unwrap();
    for &pg in pages {
        if let Some(&at) = c.1.get(&pg) {
            if SHOWN_TWICE.hit() <= 8 {
                host::log!("mem: page {pg:#x} is shown on the card at {at:#x} and now mapped in PC memory at {va:#x}: two copies");
            }
        }
    }
}
static SCATTER_CALLS: host::Counter = host::Counter::new("mem: XMemMapPhysicalPagesScatter calls");
static SCATTER_ENTRIES: host::Counter = host::Counter::new("mem: XMemMapPhysicalPagesScatter entries");
static SCATTER_RUNS: host::Counter = host::Counter::new("mem: XMemMapPhysicalPagesScatter contiguous runs dispatched");
static QUESTIONS: host::Counter = host::Counter::new("mem: memory questions answered");
static TRANSFERS: host::Counter = host::Counter::new("mem: XMemTransferMemory (nothing to move: PC memory is one pool)");
static ALLOC_BEFORE_HOOKS: host::Counter = host::Counter::new("mem: XMemAlloc before the hook table was handed down");
static DEFAULT_ALLOCS: host::Counter = host::Counter::new("mem: XMemAllocDefault");

/// Per-site timing for `mem::STATE`: (file, line, takes, held_ns, waited_ns, waits_over_1ms, waits_over_1ms_ns).
#[allow(clippy::type_complexity)]
static STATE_HOLDS: Mutex<Vec<(&'static str, u32, u64, u64, u64, u64, u64)>> = Mutex::new(Vec::new());
static STATE_HOLDS_REG: std::sync::Once = std::sync::Once::new();

/// Thread ID currently holding `STATE`, or 0 when unlocked. Used by VEH handlers to avoid
/// re-entering or waiting on `STATE`-guarded work from a thread that already owns `STATE`.
static STATE_OWNER_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[inline]
pub(crate) fn state_owned_by_current_thread() -> bool {
    let owner = STATE_OWNER_TID.load(Ordering::Acquire);
    owner != 0 && owner == unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

#[inline]
pub(crate) fn state_is_held() -> bool {
    STATE_OWNER_TID.load(Ordering::Acquire) != 0
}

struct StateGuard {
    guard: std::mem::ManuallyDrop<std::sync::MutexGuard<'static, State>>,
    file: &'static str,
    line: u32,
    taken: std::time::Instant,
    waited_ns: u64,
}

impl std::ops::Deref for StateGuard {
    type Target = State;
    fn deref(&self) -> &State {
        &self.guard
    }
}

impl std::ops::DerefMut for StateGuard {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.guard
    }
}

impl Drop for StateGuard {
    fn drop(&mut self) {
        let held_ns = self.taken.elapsed().as_nanos() as u64;
        STATE_OWNER_TID.store(0, Ordering::Release);
        // Release `STATE` first so meter/table locks never nest inside `STATE`.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.guard) };
        let waited_ns = self.waited_ns;
        host::frames::add_mem_lock_us(held_ns / 1000, waited_ns / 1000);
        host::meter::count("mem: state lock waited, microseconds", waited_ns / 1000, false);
        host::meter::count("mem: state lock held, microseconds", held_ns / 1000, false);
        let long = u64::from(waited_ns >= 1_000_000);
        let long_ns = if long != 0 { waited_ns } else { 0 };
        let mut h = STATE_HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        match h.iter_mut().find(|e| e.0 == self.file && e.1 == self.line) {
            Some(e) => {
                e.2 += 1;
                e.3 += held_ns;
                e.4 += waited_ns;
                e.5 += long;
                e.6 += long_ns;
            }
            None => h.push((self.file, self.line, 1, held_ns, waited_ns, long, long_ns)),
        }
    }
}

fn write_state_holds() {
    let Ok(mut h) = STATE_HOLDS.try_lock().map(|g| g.clone()) else { return };
    h.sort_by_key(|e| std::cmp::Reverse(e.3));
    for (file, line, takes, held, waited, long, long_ns) in h.into_iter().take(24) {
        if held >= 1_000_000 || waited >= 1_000_000 {
            host::log!(
                "mem: state lock at {file}:{line}: {takes} takes, held {} ms, others waited {} ms to take it there; {long} waits past 1 ms, {} ms in them",
                held / 1_000_000,
                waited / 1_000_000,
                long_ns / 1_000_000
            );
        }
    }
}

#[track_caller]
fn state() -> StateGuard {
    STATE_HOLDS_REG.call_once(|| host::on_write(write_state_holds));
    let loc = std::panic::Location::caller();
    let start = std::time::Instant::now();
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    STATE_OWNER_TID.store(unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Release);
    let now = std::time::Instant::now();
    let waited_ns = (now - start).as_nanos() as u64;
    StateGuard { guard: std::mem::ManuallyDrop::new(guard), file: loc.file(), line: loc.line(), taken: now, waited_ns }
}

/// The game's return address, for the log.
#[inline(always)]
fn caller() -> usize {
    let mut f = [std::ptr::null_mut(); 1];
    unsafe { RtlCaptureStackBackTrace(1, &mut f, None) };
    f[0] as usize
}

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

fn fire(ev: Vec<MapEvent>) {
    if ev.is_empty() {
        return;
    }
    // Listeners run with no lock of mem's held (a copy of the list): they take their own.
    let l: Vec<fn(&MapEvent)> = LISTENERS.read().unwrap_or_else(|e| e.into_inner()).clone();
    for e in &ev {
        for f in l.iter() {
            f(e);
        }
    }
    streaming::translate(&ev);
    resources::count(&ev);
    o3::on_map_events(&ev);
    viewed::mapped(&ev);
    watch::mapped(&ev);
    census::mapped(&ev);
}

impl State {
    /// The smallest region holding `[va, va+len)`.
    fn region(&self, va: usize, len: usize) -> Option<&Region> {
        self.regions.iter().filter(|r| va >= r.base && va + len <= r.base + r.size).min_by_key(|r| r.size)
    }

    fn record(&mut self, r: Region) {
        if r.home != Part {
            // Anything we still hold there was released by the game's own VirtualFree, which goes
            // straight to Windows: forget it now, including any stale streaming-window bounds or
            // placeholder tracking left behind at the reused address range.
            let before = self.regions.len();
            self.regions.retain(|o| o.base + o.size <= r.base || o.base >= r.base + r.size);
            if before > self.regions.len() {
                GONE_UNSEEN.add((before - self.regions.len()) as u64);
                self.pages.drain_deferred_cpu_views_in(r.base, r.size);
                self.pages.unregister_placeholder(r.base, r.size);
                streaming::clear_virtual_gpu_window_if_in(r.base, r.size);
            }
        }
        if self.regions.len() == self.regions.capacity() {
            GROWTH.hit();
        }
        REGIONS.hit();
        let (r_base, r_size) = (r.base, r.size);
        self.regions.push(r);
        sync_regions_cache(&self.regions);
        homes::invalidate_fast_gh_if_overlaps(r_base, r_size);
    }
}

static GPU_WINDOW_FALLBACK: host::Counter = host::Counter::new("mem: GPU-accessible 64-bit allocations that fell back above 128 GiB (the title-memory directory ceiling)");

/// Reserve (a placeholder) or commit `size` bytes, below 4 GiB when asked, or inside `[4 GiB, 128 GiB)`
/// for GPU-accessible 64-bit pools so gfx's by-address title-memory page directory (`2^21` 64 KiB
/// pages = 128 GiB) covers them without clamping to its sentinel slot.
fn reserve(size: usize, below_4g: bool, gpu_window: bool, placeholder: bool) -> usize {
    let (ty, prot) = if placeholder { (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS) } else { (MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    if below_4g {
        // Place `< 4 GiB` placeholders (such as the graphics heap, whose console-WC sub-range
        // moves onto a fenced `GPU_UPLOAD` heap) in the upper half `[2 GiB, 4 GiB)` first so
        // bottom-up `VirtualAlloc(NULL, ...)` allocations from background threads / drivers land
        // in low relief pockets below it rather than racing for the freed placeholder window.
        if placeholder && size <= 0x8000_0000 {
            let mut req = MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: 0x8000_0000usize as _,
                HighestEndingAddress: 0xFFFF_FFFFusize as _,
                ..Default::default()
            };
            let mut p = [address_requirements(&mut req)];
            let at = unsafe { VirtualAlloc2(None, None, size, ty, prot.0, Some(&mut p[..])) as usize };
            if at != 0 {
                return at;
            }
        }
        let mut req = MEM_ADDRESS_REQUIREMENTS { HighestEndingAddress: 0xFFFF_FFFFusize as _, ..Default::default() };
        let mut p = [address_requirements(&mut req)];
        return unsafe { VirtualAlloc2(None, None, size, ty, prot.0, Some(&mut p[..])) as usize };
    }
    if gpu_window {
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: card::WINDOW.0 as _,
            HighestEndingAddress: (card::WINDOW.1 - 1) as _,
            ..Default::default()
        };
        let mut p = [address_requirements(&mut req)];
        let at = unsafe { VirtualAlloc2(None, None, size, ty, prot.0, Some(&mut p[..])) as usize };
        if at != 0 {
            return at;
        }
        GPU_WINDOW_FALLBACK.hit();
        host::log!("mem: GPU-accessible reservation of {} MiB did not fit in [{:#x}, {:#x}): falling back to unconstrained VA", size >> 20, card::WINDOW.0, card::WINDOW.1);
    }
    unsafe { VirtualAlloc2(None, None, size, ty, prot.0, None) as usize }
}

pub(crate) fn address_requirements(req: &mut MEM_ADDRESS_REQUIREMENTS) -> MEM_EXTENDED_PARAMETER {
    let mut p = MEM_EXTENDED_PARAMETER::default();
    p.Anonymous1._bitfield = MemExtendedParameterAddressRequirements.0 as u64;
    p.Anonymous2.Pointer = req as *mut _ as _;
    p
}

// ---- the 12 imports of xmem.dll (signatures: exe X-70..X-73, B-01.3, B-01.6-8) ----

pub(crate) extern "system" fn virtual_alloc(addr: usize, size: usize, ty: u32, flags: u64, protect: u32) -> usize {
    let from = caller();
    let c = match CLASSES.iter().find(|c| c.ty == ty && c.flags == flags && c.protect == protect) {
        Some(&c) => c,
        None => {
            host::log!("mem: XMemVirtualAlloc({addr:#x}, {size:#x}, type {ty:#x}, flags {flags:#x}, protect {protect:#x}) from {from:#x}: class not known: plain PC memory");
            gap!("mem: XMemVirtualAlloc: a class outside the table");
            class(ty, flags, protect, Kind::ProcessorOnly, Plain, "class not known (plain PC memory)")
        }
    };
    let size = round_up(size, PAGE);
    if addr != 0 && c.home != Part {
        host::log!("mem: XMemVirtualAlloc at {addr:#x} for a {} from {from:#x}: plain PC memory there, or the console's failure", c.what);
        gap!("mem: XMemVirtualAlloc: a new region at a given address");
        let at = unsafe { VirtualAlloc(Some(addr as _), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        if at != addr {
            return 0;
        }
        state().record(Region { base: at, size, ty, flags, protect, kind: c.kind, home: Plain, what: c.what });
        return at;
    }
    // The streaming GPU window shares the processor window's view (`streaming::one_window`).
    if c.what == "streaming GPU window" {
        if let Some(b) = streaming::twin(size) {
            host::log!("mem: {} {} MiB answered with the processor window at {b:#x}: one view of the pool (VICTORY_MEM_ONE_POOL_WINDOW=0 keeps two), from {from:#x}", c.what, size >> 20);
            streaming::region_made(c.what, b, size);
            census::region(c.what, b, size);
            ownership::region_made(b, size, c.kind, c.what);
            return b;
        }
    }
    if ty & 0x2000_0000 != 0 && c.home != Placeholder && c.home != Part {
        PAGE_SIZE_ASKED.hit();
    }
    let gpu_window = c.kind != ProcessorOnly || streaming::one_window();
    let base = match c.home {
        Placeholder => reserve(size, flags & FLAG_32BIT != 0, gpu_window, true),
        // Processor-written, card-read: card memory from the start (a GPU upload heap).
        Plain if c.what == "write-only commit, uncached" => card::commit_on_card(size, flags & FLAG_32BIT != 0).unwrap_or_else(|| reserve(size, flags & FLAG_32BIT != 0, gpu_window, false)),
        Plain if bufguard::wants_section_backing(c.what) || homes::wants_slab_section_backing(c.what, size) => {
            let ph = reserve(size, flags & FLAG_32BIT != 0, gpu_window, true);
            if ph != 0 && bufguard::map_section_into_placeholder(ph, size) {
                ph
            } else {
                if ph != 0 {
                    let _ = unsafe { VirtualFree(ph as _, 0, MEM_RELEASE) };
                }
                reserve(size, flags & FLAG_32BIT != 0, gpu_window, false)
            }
        }
        Plain => reserve(size, flags & FLAG_32BIT != 0, gpu_window, false),
        WriteOnlyPool => card::write_only_pool(size),
        Part => {
            // The console turns the part into a 64 KiB-page reservation; on Windows it stays the
            // placeholder the game's own split left, so pages can be mapped into it.
            if state().region(addr, size).is_none_or(|r| r.home != Placeholder) {
                host::log!("mem: XMemVirtualAlloc: a {} at {addr:#x} outside our placeholders, from {from:#x}: the console's failure", c.what);
                gap!("mem: XMemVirtualAlloc: a part outside our placeholders");
                return 0;
            }
            addr
        }
    };
    if base == 0 {
        host::log!("mem: XMemVirtualAlloc: {} MiB {} refused by Windows: {:?}, from {from:#x}", size >> 20, c.what, unsafe { GetLastError() });
        return 0;
    }
    host::log!("mem: {} {} MiB at {base:#x}: kind {}, {:?} (type {ty:#x} flags {flags:#x} protect {protect:#x}) from {from:#x}", c.what, size >> 20, c.kind as u8, c.home);
    if contract::due("XMemVirtualAlloc", from) {
        contract::check("1.9 a region on 64 KiB", from, "base and size multiples of 64 KiB (X-555)", base % PAGE == 0 && size % PAGE == 0, || format!("{} at {base:#x}, {size:#x} bytes", c.what));
        contract::check("5.3 below 4 GiB", from, "flag bit 2: the region below 4 GiB (B-01.16)", flags & FLAG_32BIT == 0 || base + size <= 1 << 32, || format!("{} at {base:#x}", c.what));
    }
    {
        let mut s = state();
        s.record(Region { base, size, ty, flags, protect, kind: c.kind, home: c.home, what: c.what });
        if c.home == Placeholder {
            s.pages.register_placeholder(base, size);
        }
    }
    if c.kind == Kind::CardResults {
        bufdetect::card_results_region(base, size, c.what);
        cardtrim::region_made(base, size);
    }
    if c.what == "coherent pool" {
        coherent_mirror::register_region(base, size, bufguard::section_for(base).is_some());
    }
    ownership::region_made(base, size, c.kind, c.what);
    o3::note_region_bounds(c.what, base, size);
    streaming::region_made(c.what, base, size);
    census::region(c.what, base, size);
    base
}

pub(crate) unsafe extern "system" fn allocate_physical_pages(flags: u64, count: *mut u64, out: *mut u64) -> i32 {
    let n = unsafe { *count };
    let got = state().pages.alloc(flags, n);
    match got {
        Some(v) => {
            if contract::on() {
                let site = caller();
                if contract::due("XMemAllocatePhysicalPages", site) {
                    let bad = v.iter().find(|&&x| x & 0xf != 0 || x >= 1 << 25);
                    contract::check("1.4 page values in the 21-bit field", site, "multiples of 16 below 2^25 (X-76)", bad.is_none(), || format!("page {:#x}", bad.unwrap()));
                }
            }
            if let Some(&first) = v.first() {
                streaming::pages_made(flags, page_of(first).unwrap().0, n);
            }
            host::log!("mem: {n} physical pages ({} MiB) flags {flags:#x}: numbers {:#x}.. from {:#x}", (n as usize * PAGE) >> 20, v.first().copied().unwrap_or(0), caller());
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len()) };
            1 // exactly 1: one caller tests `== 1` (exe: X-71)
        }
        None => {
            unsafe { *count = 0 };
            0
        }
    }
}

unsafe extern "system" fn free_physical_pages(count: u64, pages: *const u64) -> i32 {
    let p = unsafe { std::slice::from_raw_parts(pages, count as usize) };
    let unknown = state().pages.free(p);
    if unknown != 0 {
        host::log!("mem: XMemFreePhysicalPages: {unknown} of {count} pages not ours, from {:#x}", caller());
    }
    1
}

/// Contracts 1.1 and 1.9 at a map: each address on a 64 KiB page inside a region of ours, each
/// page one of ours or 0 (an unmap). First calls per site only (`contract`).
fn check_maps(call: &'static str, site: usize, vas: &mut dyn Iterator<Item = usize>, pages: Option<&[u64]>) {
    if !contract::due(call, site) {
        return;
    }
    let vas: Vec<usize> = vas.collect();
    let off = vas.iter().find(|&&v| v % PAGE != 0);
    contract::check("1.9 a map on a 64 KiB page", site, "every address a multiple of 64 KiB", off.is_none(), || format!("{call} at {:#x}", off.unwrap()));
    let outside = vas.iter().find(|&&v| region_at(v).is_none());
    contract::check("1.1 a map inside a region of ours", site, "every address in a region the game made", outside.is_none(), || format!("{call} at {:#x}, in no region", outside.unwrap()));
    let stranger = pages.and_then(|p| p.iter().find(|&&x| x != 0 && page_of(x).is_none()).copied());
    contract::check("1.1 a page of ours", site, "every page one XMemAllocatePhysicalPages gave, or 0", stranger.is_none(), || format!("{call} page {:#x}", stranger.unwrap()));
}

/// Map (or with `pages` null, unmap) `count` pages at `va`.
unsafe extern "system" fn map_physical_pages(va: usize, count: u64, pages: *const u64) -> usize {
    MAP_CALLS.hit();
    let p = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, count as usize) });
    if contract::on() {
        check_maps("XMemMapPhysicalPages", caller(), &mut (0..count as usize).map(|i| va + i * PAGE), p);
    }
    if map_as(PoolView::Cpu, va, count as usize, p) { va } else { 0 }
}

/// A map or unmap through one view: in the shared streaming window page by page (`streaming::
/// shared_step`), elsewhere as it is.
fn map_as(view: PoolView, va: usize, count: usize, pages: Option<&[u64]>) -> bool {
    let shared = streaming::pool_windows().is_some_and(|w| w.cpu == w.gpu && va >= w.cpu && va < w.cpu + w.window);
    if !shared {
        return map_pages_inner(va, count, pages);
    }
    let mut told = Vec::new();
    let ok = streaming::serving(view, || {
        let mut ok = true;
        for i in 0..count {
            let at = va + i * PAGE;
            let p = pages.map(|p| &p[i..i + 1]);
            if streaming::shared_step(at, p.map(|p| p[0]), view, &mut told) {
                ok &= map_pages_inner(at, 1, p);
            }
        }
        ok
    });
    streaming::tell(told);
    ok
}

fn map_pages_inner(va: usize, count: usize, pages: Option<&[u64]>) -> bool {
    // The graphics heap goes onto the card before the first page is mapped into it.
    if pages.is_some() && region_at(va).is_some_and(|r| r.home == Part) && !resources::on_card(va, count * PAGE) {
        resources::graphics_heap_mapped(Some(va));
    }
    // Asked before the state lock (it takes the move's own locks).
    let lay_out = pages.is_some()
        && region_at(va).is_some_and(|r| r.home == Part)
        && regions().iter().find(|r| r.home == Placeholder && va >= r.base && va < r.base + r.size).is_some_and(|gh| !resources::graphics_heap_moved(gh.base, gh.size));
    let mut ev = Vec::new();
    let ok = {
        let mut s = state();
        match pages {
            Some(p) if resources::on_card(va, p.len() * PAGE) => {
                drop(s);
                return show_on_card(va, p);
            }
            None if resources::on_card(va, count * PAGE) => {
                drop(s);
                card_pages_gone(va, count * PAGE);
                return true;
            }
            Some(p) => {
                shown_twice(&s, va, p);
                // The graphics heap's parts: their pages laid out in one section by address, so
                // one buffer over the section reads three parts as one (exe: X-416). Only while
                // the heap is in PC memory (the =0 fallback, or a move the driver refused): a
                // moved heap's card-read parts are a card buffer already, and the parts still
                // mapped here are read by the processor alone (X-566..X-585).
                if lay_out {
                    if let Some(gh) = s.regions.iter().find(|r| r.home == Placeholder && va >= r.base && va < r.base + r.size).cloned() {
                        s.pages.lay_out(va, p, gh.base, gh.size);
                    }
                }
                s.pages.map(va, p, &mut ev)
            }
            None => {
                s.pages.unmap(va, count * PAGE, &mut ev);
                if let Some(r) = s.region(va, count * PAGE).cloned() {
                    s.pages.coalesce(r.base, r.size);
                }
                true
            }
        }
    };
    fire(ev);
    if ok && pages.is_some() {
        resources::graphics_heap_mapped(Some(va));
    }
    ok
}

/// One page per entry; a page of 0 (or no page array) unmaps that entry (exe: X-73).
/// Strictly ascending contiguous VA runs of the same kind (unmap or map) are batched into one
/// `Pages::unmap` / `Pages::map` call while preserving exact per-address order across duplicates
/// and interleaved maps/unmaps.
unsafe extern "system" fn map_physical_pages_scatter(vas: *const u64, count: usize, pages: *const u64) -> i32 {
    SCATTER_CALLS.hit();
    SCATTER_ENTRIES.add(count as u64);
    let vas = unsafe { std::slice::from_raw_parts(vas, count) };
    if contract::on() {
        let p = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, count) });
        check_maps("XMemMapPhysicalPagesScatter", caller(), &mut vas.iter().map(|&v| v as usize), p);
    }
    let mut ev = Vec::new();
    let mut ok = true;
    let mut told = Vec::new();
    let w = streaming::pool_windows().filter(|w| w.cpu == w.gpu);
    let is_shared = |va: usize| w.is_some_and(|w| va >= w.cpu && va < w.cpu + w.window);
    let page_at_idx = |i: usize| if pages.is_null() { 0 } else { unsafe { *pages.add(i) } };
    {
        let mut s = state();
        let mut i = 0;
        while i < count {
            let start_va = vas[i] as usize;
            let page = page_at_idx(i);
            if is_shared(start_va) {
                SCATTER_RUNS.hit();
                if streaming::shared_step(start_va, (page != 0).then_some(page), PoolView::Cpu, &mut told) {
                    if resources::on_card(start_va, PAGE) {
                        drop(s);
                        if page == 0 {
                            card_pages_gone(start_va, PAGE);
                        } else {
                            ok &= show_on_card(start_va, &[page]);
                        }
                        s = state();
                    } else if page == 0 {
                        s.pages.unmap(start_va, PAGE, &mut ev);
                    } else {
                        shown_twice(&s, start_va, &[page]);
                        ok &= s.pages.map(start_va, &[page], &mut ev);
                    }
                }
                i += 1;
                continue;
            }
            if resources::on_card(start_va, PAGE) {
                SCATTER_RUNS.hit();
                drop(s);
                if page == 0 {
                    card_pages_gone(start_va, PAGE);
                } else {
                    ok &= show_on_card(start_va, &[page]);
                }
                s = state();
                i += 1;
                continue;
            }
            if page == 0 {
                let mut j = i + 1;
                while j < count {
                    let next_va = vas[j] as usize;
                    if page_at_idx(j) != 0
                        || start_va.checked_add((j - i) * PAGE) != Some(next_va)
                        || is_shared(next_va)
                        || resources::on_card(next_va, PAGE)
                    {
                        break;
                    }
                    j += 1;
                }
                SCATTER_RUNS.hit();
                s.pages.unmap(start_va, (j - i) * PAGE, &mut ev);
                i = j;
            } else {
                let mut j = i + 1;
                while j < count {
                    let next_va = vas[j] as usize;
                    if page_at_idx(j) == 0
                        || start_va.checked_add((j - i) * PAGE) != Some(next_va)
                        || is_shared(next_va)
                        || resources::on_card(next_va, PAGE)
                    {
                        break;
                    }
                    j += 1;
                }
                SCATTER_RUNS.hit();
                let run_pages = unsafe { std::slice::from_raw_parts(pages.add(i), j - i) };
                shown_twice(&s, start_va, run_pages);
                ok &= s.pages.map(start_va, run_pages, &mut ev);
                i = j;
            }
        }
    }
    streaming::serving(PoolView::Cpu, || fire(ev));
    streaming::tell(told);
    ok as i32
}

type AllocFn = unsafe extern "system" fn(usize, u64) -> *mut c_void;
type FreeFn = unsafe extern "system" fn(*mut c_void, u64);

/// Entry `i` of the hook table: handed down, or read from the title's export once the exe is
/// mapped (a table of relocated pointers: entry 0 alloc, 1 free; exe: X-5, X-252).
fn hook(i: usize) -> usize {
    let h = HOOKS[i].load(Ordering::Acquire);
    if h != 0 {
        return h;
    }
    let Some(table) = host::exe_export("__XMemAllocationHooks__") else { return 0 };
    let t = table as *const usize;
    set_allocation_hooks(unsafe { *t }, unsafe { *t.add(1) });
    HOOKS[i].load(Ordering::Acquire)
}

/// The console's XMemAlloc goes through the title's exported hook table (exe: B-01.9, X-5).
unsafe extern "system" fn alloc(size: usize, attrs: u64) -> *mut c_void {
    match hook(0) {
        0 => {
            if ALLOC_BEFORE_HOOKS.hit() == 1 {
                host::log!("mem: XMemAlloc before the hook table was handed down: XMemAllocDefault, from {:#x}", caller());
            }
            unsafe { alloc_default(size, attrs) }
        }
        f => unsafe { std::mem::transmute::<usize, AllocFn>(f)(size, attrs) },
    }
}

unsafe extern "system" fn free(p: *mut c_void, attrs: u64) {
    match hook(1) {
        0 => unsafe { free_default(p, attrs) },
        f => unsafe { std::mem::transmute::<usize, FreeFn>(f)(p, attrs) },
    }
}

// ponytail: one VirtualAlloc per block (64 KiB granularity, alignment up to 64 KiB). Only the few
// allocator ids the title's hooks leave to the system reach here; a heap if a count shows many.
unsafe extern "system" fn alloc_default(size: usize, _attrs: u64) -> *mut c_void {
    DEFAULT_ALLOCS.hit();
    unsafe { VirtualAlloc(None, size.max(1), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }
}

unsafe extern "system" fn free_default(p: *mut c_void, _attrs: u64) {
    if !p.is_null() {
        unsafe {
            let _ = VirtualFree(p, 0, MEM_RELEASE);
        }
    }
}

/// This process's commit charge in bytes (PROCESS_MEMORY_COUNTERS_EX.PrivateUsage): beside the machine's
/// free commit on the frame line, it says who took the memory when a run ends with none left.
pub(crate) fn process_commit() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        faults: u32,
        sizes: [usize; 9],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // -1 is the current process's pseudo handle; sizes[8] is PrivateUsage.
    if unsafe { K32GetProcessMemoryInfo(-1, &mut c, c.cb) } == 0 {
        return 0;
    }
    c.sizes[8] as u64
}

fn status() -> MEMORYSTATUSEX {
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    unsafe {
        let _ = GlobalMemoryStatusEx(&mut m);
    }
    m
}

/// Console XMEM_WORKING_SET_STATISTICS (0x78 bytes): the game hands a zeroed buffer of
/// that size.
#[repr(C)]
#[derive(Default)]
pub(crate) struct WorkingSet {
    pub(crate) game_limit: u64,
    pub(crate) game_used: u64,
    pub(crate) tools_limit: u64,
    pub(crate) tools_used: u64,
    pub(crate) stack_used: u32,
    pub(crate) physical_pages: u32,
    pub(crate) gpu_optimal: [u64; 4],
    pub(crate) kernel_pool_used: u32,
    pub(crate) kernel_pool_limit: u32,
    pub(crate) direct_storage_used: u32,
    pub(crate) frame_preserve: u32,
    pub(crate) game_used_peak: u64,
    pub(crate) page_tables: [u32; 2],
    pub(crate) reserved: [u64; 2],
}

/// The kernel pool's limit we answer: fixed, so the game's headroom test (16 MiB, X-422) passes.
const KERNEL_POOL_LIMIT: u32 = 256 << 20;

static WS_CALLS: host::Counter = host::Counter::new("mem: XMemGetWorkingSetStatistics calls (every one; by selector and calling module in the named counts)");

/// The named count of a statistics call: one per selector and calling module (`place` is
/// `module+offset`; the offset is left out), made once and kept.
fn ws_count_name(selector: u32, place: &str) -> &'static str {
    static NAMES: Mutex<Vec<(u32, String, &'static str)>> = Mutex::new(Vec::new());
    let module = place.split('+').next().unwrap_or(place);
    let mut n = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(x) = n.iter().find(|x| x.0 == selector && x.1 == module) {
        return x.2;
    }
    let name: &'static str = Box::leak(format!("mem: XMemGetWorkingSetStatistics calls, selector {selector:#x}, from {module}").into_boxed_str());
    n.push((selector, module.to_string(), name));
    name
}

#[cfg(test)]
#[test]
fn statistics_calls_are_named_by_selector_and_module() {
    let a = ws_count_name(0x11, "some.dll+0x1234");
    assert_eq!(a, "mem: XMemGetWorkingSetStatistics calls, selector 0x11, from some.dll");
    assert!(std::ptr::eq(a, ws_count_name(0x11, "some.dll+0x99")), "one name per selector and module");
    assert_ne!(a, ws_count_name(0x12, "some.dll+0x1234"));
    assert_ne!(a, ws_count_name(0x11, "other.exe+0x1234"));
}

/// Populates each working-set statistics field from this PC: the game's limit and use are physical memory
/// (the device-removed handler wants 100 MiB free); there is no tools partition (0 of 0);
/// the kernel pool has a fixed limit with nothing used; the physical page count and the peak are ours.
unsafe extern "system" fn working_set_statistics(selector: u32, out: *mut u64) -> i32 {
    static PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let m = status();
    let used = m.ullTotalPhys - m.ullAvailPhys;
    let ws = WorkingSet {
        game_limit: m.ullTotalPhys,
        game_used: used,
        physical_pages: state().pages.allocated() as u32,
        kernel_pool_limit: KERNEL_POOL_LIMIT,
        game_used_peak: PEAK.fetch_max(used, Ordering::Relaxed).max(used),
        ..Default::default()
    };
    unsafe { std::ptr::write_unaligned(out as *mut WorkingSet, ws) };
    WS_CALLS.hit();
    host::meter::count(ws_count_name(selector, &host::place(caller())), 1, false);
    if QUESTIONS.hit() <= 16 {
        host::log!("mem: XMemGetWorkingSetStatistics({selector:#x}) from {:#x}: physical {} of {} MiB in use, no tools partition", caller(), used >> 20, m.ullTotalPhys >> 20);
    }
    1
}

/// True: the PC's memory is one pool, so what the console's tools partition would lend is
/// already the title's. The one caller breaks into the debugger on 0 (exe: B-01.8).
extern "system" fn is_tools_mem_available() -> i32 {
    if QUESTIONS.hit() <= 16 {
        host::log!("mem: XMemIsToolsMemAvailable from {:#x}: yes (PC memory is one pool)", caller());
    }
    1
}

extern "system" fn transfer_memory(dir: u32, bytes: u64) -> i32 {
    if TRANSFERS.hit() <= 16 {
        host::log!("mem: XMemTransferMemory({dir}, {} MiB) from {:#x}: nothing to move", bytes >> 20, caller());
    }
    1
}

/// Console XMEM_BASIC_INFORMATION: Windows' MEMORY_BASIC_INFORMATION (its 0x30 bytes, the
/// partition id in the console's padding), then the XMem flags and the tag.
#[repr(C)]
pub(crate) struct BasicInformation {
    pub(crate) base: usize,
    pub(crate) allocation_base: usize,
    pub(crate) allocation_protect: u32,
    pub(crate) region_size: usize,
    pub(crate) state: u32,
    pub(crate) protect: u32,
    pub(crate) ty: u32,
    pub(crate) flags: u64,
    pub(crate) tag_code: u32,
    pub(crate) tag: [u8; 4],
}

static QUERIED: host::Counter = host::Counter::new("mem: XMemVirtualQuery calls (committed memory outside our regions reported as graphics memory)");

// XMemVirtualQuery(process, address, info) -> BOOL (XboxBvhBuilder.dll imports it,
// asking about its own allocations). Windows' answer for the address, then the XMem flags: the
// class flags of a region of ours, and for other committed memory graphics memory (3, the old
// layer's answer: every page here is reachable by the card), no tag.
extern "system" fn virtual_query(process: usize, addr: usize, info: *mut BasicInformation) -> i32 {
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualQueryEx(process: usize, addr: usize, info: *mut BasicInformation, len: usize) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const GRAPHICS: u64 = 3;
    QUERIED.hit();
    if info.is_null() || unsafe { VirtualQueryEx(process, addr, info, 0x30) } == 0 {
        return 0;
    }
    let i = unsafe { &mut *info };
    let ours = state().regions.iter().find(|r| addr >= r.base && addr < r.base + r.size).map(|r| r.flags);
    i.flags = ours.unwrap_or(if i.state == MEM_COMMIT { GRAPHICS } else { 0 });
    i.tag_code = 0;
    i.tag = [0; 4];
    1
}

macro_rules! export {
    ($name:literal, $f:expr) => {
        host::Export { dll: "xmem.dll", name: $name, addr: $f as *const c_void }
    };
}

type SiteFn = unsafe extern "system" fn(usize, usize, usize, usize, usize);

static EXPORTS: [host::Export; 16] = [
    // Patch sites of `sites\mem.patches.txt`, called by host after the original call.
    host::Export { dll: "site", name: "mem_chunk_pop_a", addr: ring::chunk_popped as SiteFn as *const c_void },
    host::Export { dll: "site", name: "mem_chunk_pop_b", addr: ring::chunk_popped as SiteFn as *const c_void },
    host::Export { dll: "site", name: "mem_area_pages", addr: resources::area_pages_picked as unsafe extern "system" fn(usize, usize, usize, usize) as *const c_void },
    export!("XMemAlloc", alloc as AllocFn),
    export!("XMemAllocDefault", alloc_default as AllocFn),
    export!("XMemAllocatePhysicalPages", allocate_physical_pages as unsafe extern "system" fn(u64, *mut u64, *mut u64) -> i32),
    export!("XMemFree", free as FreeFn),
    export!("XMemFreeDefault", free_default as FreeFn),
    export!("XMemFreePhysicalPages", free_physical_pages as unsafe extern "system" fn(u64, *const u64) -> i32),
    export!("XMemGetWorkingSetStatistics", working_set_statistics as unsafe extern "system" fn(u32, *mut u64) -> i32),
    export!("XMemIsToolsMemAvailable", is_tools_mem_available as extern "system" fn() -> i32),
    export!("XMemMapPhysicalPages", map_physical_pages as unsafe extern "system" fn(usize, u64, *const u64) -> usize),
    export!("XMemMapPhysicalPagesScatter", map_physical_pages_scatter as unsafe extern "system" fn(*const u64, usize, *const u64) -> i32),
    export!("XMemTransferMemory", transfer_memory as extern "system" fn(u32, u64) -> i32),
    export!("XMemVirtualAlloc", virtual_alloc as extern "system" fn(usize, usize, u32, u64, u32) -> usize),
    export!("XMemVirtualQuery", virtual_query as extern "system" fn(usize, usize, *mut BasicInformation) -> i32),
];

/// The console-only imports this crate answers (the 13 of xmem.dll), and its patch sites, for
/// the binder in `host`.
pub fn exports() -> host::Exports {
    host::set_describer(describe);
    // The game's own VirtualFree comes here first (host's override), then goes to Windows.
    let _ = host::FREE_HOOK.set(freed);
    if bufdetect::on() || bufguard::on() || ownership::on() || o3::pool_card_on() {
        let _ = host::GPU_WRITE_HOOK.set(note_gpu_write);
    }
    &EXPORTS
}

/// What mem knows of `va` (host's diag probes, other crates' logs): its region, the page shown there, and in the
/// shared streaming window the tile's book (views mapping it, the page they map).
pub fn describe(va: usize) -> String {
    let region = region_at(va).map_or("in no region of ours".to_string(), |r| format!("{} at {:#x} ({} KiB, {:?})", r.what, r.base, r.size >> 10, r.home));
    let page = page_at(va).map_or("no page mapped".to_string(), |(sec, off)| {
        let pool = streaming::pool_windows().filter(|w| w.section == sec).map_or(String::new(), |_| format!(", pool page {}", off / PAGE as u64));
        format!("section {sec} offset {off:#x}{pool}")
    });
    let tile = streaming::shared_book(va).map_or(String::new(), |(t, b)| match b {
        Some((views, p)) => format!("; shared window tile {t}: views {views:#b}, book page {p:#x}"),
        None => format!("; shared window tile {t}: no book entry"),
    });
    format!("{region}; {page}{tile}")
}

// ---- for host, gfx and stream ----

/// Set the hook table's entries 0 (alloc) and 1 (free) by hand (tests). Otherwise mem reads the
/// title's `__XMemAllocationHooks__` itself at the first call once the exe is mapped (exe: B-01.9);
/// before that XMemAlloc goes to XMemAllocDefault, counted.
pub fn set_allocation_hooks(alloc: usize, free: usize) {
    HOOKS[0].store(alloc, Ordering::Release);
    HOOKS[1].store(free, Ordering::Release);
}

/// XMemAlloc as the console's own runtime calls it: through the title's hook table, so the
/// title's allocator (and any callback it pushed around the call) answers. For `gfx` making
/// objects whose memory the console runtime takes this way (the view heap, lane C).
pub fn xmem_alloc(size: usize, attrs: u64) -> *mut c_void {
    unsafe { alloc(size, attrs) }
}

/// XMemFree as the console runtime calls it, through the title's hook table.
pub fn xmem_free(p: *mut c_void, attrs: u64) {
    unsafe { free(p, attrs) }
}

/// Call `f` after every map and unmap, outside our lock (lane E: the streaming pool's windows).
pub fn on_map(f: fn(&MapEvent)) {
    LISTENERS.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

/// Call `f(address, bytes)` after every decommit or release the game makes, outside our lock
/// (`stream`'s cache of ranges known readable).
pub fn on_free(f: fn(usize, usize)) {
    FREE_LISTENERS.write().unwrap_or_else(|e| e.into_inner()).push(f);
}

/// One map or unmap step inside a batched GPU-view page mapping call (`map_gpu_page_ops`).
pub enum PageMapOp {
    Map { va: usize, pages: Vec<u64> },
    Unmap { va: usize, count: usize },
}

/// Apply a sequence of GPU-view page map/unmap operations under a single `mem::state()` hold
/// (when not in shared single-window mode) and dispatch one coalesced `fire(ev)` / `on_pool_batch`
/// notification afterward, preserving exact per-address order.
pub fn map_gpu_page_ops(ops: &[PageMapOp]) -> bool {
    if ops.is_empty() {
        return true;
    }
    let shared_win = streaming::pool_windows().filter(|w| w.cpu == w.gpu);
    if shared_win.is_some() {
        let mut ok = true;
        for op in ops {
            match op {
                PageMapOp::Map { va, pages } => ok &= map_as(PoolView::Gpu, *va, pages.len(), Some(pages)),
                PageMapOp::Unmap { va, count } => {
                    map_as(PoolView::Gpu, *va, *count, None);
                }
            }
        }
        return ok;
    }
    let mut ev = Vec::new();
    let mut ok = true;
    let mut mapped_vas = Vec::new();
    let mut coalesce_regions: Vec<(usize, usize)> = Vec::new();
    {
        let mut s = state();
        for op in ops {
            match op {
                PageMapOp::Map { va, pages } => {
                    if pages.is_empty() {
                        continue;
                    }
                    let bytes = pages.len() * PAGE;
                    if resources::on_card(*va, bytes) {
                        drop(s);
                        ok &= show_on_card(*va, pages);
                        s = state();
                        continue;
                    }
                    let is_part = s.regions.iter().filter(|r| *va >= r.base && *va < r.base + r.size).min_by_key(|r| r.size).is_some_and(|r| r.home == Part);
                    if is_part {
                        drop(s);
                        ok &= map_pages_inner(*va, pages.len(), Some(pages));
                        s = state();
                        continue;
                    }
                    shown_twice(&s, *va, pages);
                    let m_ok = s.pages.map(*va, pages, &mut ev);
                    ok &= m_ok;
                    if m_ok {
                        mapped_vas.push(*va);
                    }
                }
                PageMapOp::Unmap { va, count } => {
                    if *count == 0 {
                        continue;
                    }
                    let bytes = *count * PAGE;
                    if resources::on_card(*va, bytes) {
                        drop(s);
                        card_pages_gone(*va, bytes);
                        s = state();
                        continue;
                    }
                    s.pages.unmap(*va, bytes, &mut ev);
                    if !streaming::is_virtual_gpu_window(*va, bytes) {
                        if let Some(r) = s.region(*va, bytes) {
                            let pair = (r.base, r.size);
                            if !coalesce_regions.contains(&pair) {
                                coalesce_regions.push(pair);
                            }
                        }
                    }
                }
            }
        }
        for (base, size) in coalesce_regions {
            s.pages.coalesce(base, size);
        }
    }
    fire(ev);
    for va in mapped_vas {
        if region_at(va).is_some_and(|r| r.home == Part) {
            resources::graphics_heap_mapped(Some(va));
        }
    }
    ok
}

/// Map `pages` (numbers from XMemAllocatePhysicalPages) at `va`, as the game's own call does.
/// For `stream` answering CopyPageMappings into the GPU window.
pub fn map_pages(va: usize, pages: &[u64]) -> bool {
    map_as(PoolView::Gpu, va, pages.len(), Some(pages))
}

pub fn unmap_pages(va: usize, count: usize) {
    map_as(PoolView::Gpu, va, count, None);
}

/// The section and byte offset showing at `va`, if a page is mapped there.
pub fn page_at(va: usize) -> Option<(usize, u64)> {
    state().pages.page_at(va)
}

/// Fast read-mirror lookup (`VIEWS_CACHE`, no `STATE` mutex): returns `Some((section, offset))` if
/// `va` is currently backed by a mapped physical-page view (`Placeholder` or `Part`, including the
/// virtual-only streaming GPU window), or `None` for plain committed regions and unmapped addresses.
pub fn mapped_page_backing(va: usize) -> Option<(usize, u64)> {
    pages::page_backing_cached(va)
}

/// Zero-syscall copy of `[va, va + dst.len())` from `mem`'s permanent per-section views (`s.own`)
/// when every page in the range is mapped in `VIEWS_CACHE` (including virtual-only streaming GPU
/// window views) and its section's own view is active. Holds `SECTIONS_CACHE.read()` across the
/// copy so concurrent section closes cannot unmap `s.own` mid-read. Returns `false` if any page
/// is unmapped or has no active own view (caller falls back cleanly).
pub fn read_mapped_bytes(va: usize, dst: &mut [u8]) -> bool {
    pages::read_mapped_bytes_cached(va, dst)
}

/// Zero-copy, zero-syscall visitor over contiguous slices of `[va, va + len)` backed by `mem`'s
/// permanent per-section views (`s.own`). Invokes `f` zero times and returns `false` if any page
/// is unmapped or has no active own view.
pub fn visit_mapped_bytes<F: FnMut(&[u8])>(va: usize, len: usize, f: F) -> bool {
    pages::visit_mapped_bytes_cached(va, len, f)
}

/// Whether `[va, va + len)` lies inside the separate processor-only streaming page window (`w.cpu`
/// when `w.cpu != w.gpu`, lock-free).
pub fn is_cpu_only_window(va: usize, len: usize) -> bool {
    streaming::is_cpu_only_window(va, len)
}

/// A processor pointer to the 64 KiB page `page`, wherever (or whether) the game maps it:
/// through mem's own view of its section. For DirectStorage destinations given as page lists.
pub fn page_bytes(page: u64) -> Option<*mut u8> {
    if let Some(at) = card_page_bytes(page) {
        return Some(at);
    }
    match pages::page_bytes_cached(page)? {
        Ok(ptr) => Some(ptr),
        Err(()) => state().pages.page_bytes(page),
    }
}

/// The section and byte offset of a page number.
pub fn page_of(page: u64) -> Option<(usize, u64)> {
    pages::lookup_cached(page)
}

/// The section behind a section id (to open it as a Direct3D 12 heap), and the flags it was made with.
pub fn section(id: usize) -> Option<(HANDLE, u64)> {
    let s = state();
    Some((s.pages.section_handle(id)?, s.pages.section_flags(id)?))
}

/// The smallest region holding `va`.
pub fn region_at(va: usize) -> Option<Region> {
    let c = REGIONS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    c.iter().filter(|r| va >= r.base && va + 1 <= r.base + r.size).min_by_key(|r| r.size).cloned()
}

pub fn regions() -> Vec<Region> {
    REGIONS_CACHE.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// What memory holds now, by kind (plan 17.2, gate 4).
pub(crate) struct Figures {
    /// PC memory held by kind 1..=4: commits, and live pages by the region they show in.
    pub pc: [usize; 4],
    /// Live pages shown in no region (e.g. under a piece moved onto the card).
    pub pages_nowhere: usize,
    /// Kind 2 on GPU upload heaps: the write-only pool (and whether it is card memory), the
    /// placeholder area's pieces, the ring's blocks.
    pub pool: (usize, bool),
    pub pieces: usize,
    pub ring: usize,
}

pub(crate) fn figures() -> Figures {
    let pool = card::pool_bytes();
    let (mut pieces, ring) = (resources::piece_bytes(), ring::block_bytes());
    let regs = regions();
    let (mut pc, pages_nowhere) = pages::bytes_by_kind_cached(|va| {
        regs.iter().filter(|r| va >= r.base && va + 1 <= r.base + r.size).min_by_key(|r| r.size).map(|r| r.kind as usize)
    });
    for r in &regs {
        match r.home {
            // A commit on its own card heap counts with the card pieces.
            Plain if card::commit_on_card_at(r.base) => pieces += r.size,
            Plain => pc[r.kind as usize - 1] += r.size,
            WriteOnlyPool if pool.0 == 0 => pc[r.kind as usize - 1] += r.size,
            _ => {}
        }
    }
    Figures { pc, pages_nowhere, pool, pieces, ring }
}

#[cfg(test)]
#[test]
fn gpu_window_reservation_fits_below_128_gib() {
    let base = reserve(4 << 20, false, true, true);
    assert!(base >= card::WINDOW.0 && base + (4 << 20) <= card::WINDOW.1, "expected GPU reservation in [{:#x}, {:#x}), got {base:#x}", card::WINDOW.0, card::WINDOW.1);
    let _ = unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
}

/// The memory line (gate 4): reserved and held bytes by kind. Only the four kinds can appear.
pub fn memory_line() -> String {
    let s = state();
    let mut k = [(0usize, 0usize, 0usize); 4];
    for r in s.regions.iter().filter(|r| r.home != Part) {
        let held = match r.home {
            Placeholder => s.pages.mapped_bytes_in(r.base, r.size),
            _ => r.size,
        };
        let e = &mut k[r.kind as usize - 1];
        *e = (e.0 + 1, e.1 + r.size, e.2 + held);
    }
    let names = ["static assets", "per-frame writes", "card results", "processor-only"];
    let parts: Vec<String> =
        k.iter().zip(names).enumerate().map(|(i, (e, n))| format!("{} {n}: {} regions, {} MiB reserved, {} MiB held", i + 1, e.0, e.1 >> 20, e.2 >> 20)).collect();
    format!("mem: {}; write-only pool {}", parts.join(" | "), card::pool_line())
}

#[cfg(test)]
mod tests;
