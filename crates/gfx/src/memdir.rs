//! Title memory by address (lane H's contract, scratch\port\TITLE-MEMORY.md): engine programs
//! that read and write the title's memory at raw 40-bit addresses (the console's ray walks and
//! structure builders) find it through a directory of 64 KiB pages (root SRV t254 in space 1):
//! entry p names a view (raw unordered access over the home of the page, at view-heap index
//! BASE + n under the slot remap) and the page's byte offset in it. View 0 is a null view. A page
//! no entry names is noted by the program in the faults buffer (root UAV u253): gfx reads it at
//! the next frame's first such bind and names the page from `mem`'s homes, for the frames after.
//! In the native port nothing is copied: the views are of the homes themselves.
//!
//! (lane H) Every page of every buffer home `mem` holds is named ahead: when the directory is
//! made, and at every change of the homes (`mem::on_homes_changed`), so a program's first read
//! of a page finds its bytes. A fault then means a page no registered home held (the slow form,
//! or none at all): still named from it, and counted per second as a defect to look at.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The directory's entries (each 64 KiB of the title's 128 GiB of addresses).
const PAGES: usize = 1 << 21;
/// The game slot index of view 0 (the null view): past the game's own 1,245,184 slots, inside the
/// slot table's 2^21 remap entries.
pub(crate) const BASE: u32 = (1 << 21) - 65536;
/// Views at most (each a home buffer, or a 4 GiB window of one).
const VIEWS: u32 = 65535;
/// Dwords of the faults buffer (RT_DWORDS of the `.bind`'s `memory` line; the larger wins).
const FAULT_DWORDS: usize = 16384;

struct Dir {
    _dir: ID3D12Resource,
    dir_ptr: usize,
    dir_va: u64,
    _faults: ID3D12Resource,
    faults_ptr: usize,
    faults_va: u64,
    /// The views and what names them (one lock with the entries' writes).
    views: Mutex<Views>,
    /// The highest view number made (the programs' bound).
    count: AtomicU32,
    /// Makes view `n` (game slot BASE + n) over `bytes` of a home from byte `first` (tests: none).
    make_view: fn(&ID3D12Resource, u64, u64, u32) -> bool,
    /// Lets a view's home go (tests: at once).
    release: fn(ID3D12Resource, u32),
    /// Defers clearing `[page, expected]` back to `[0, 0]` until recorded GPU lists finish (tests: at once).
    defer_unname: fn(&Dir, Vec<(u64, [u32; 2])>),
}
/// (lane H) The directory's views: each over a home (or a 4 GiB window of it), held while an
/// entry names it. When none does, the home goes to gfx's deferred release and the number comes
/// back for reuse once every list recorded until then has run.
struct Views {
    by_key: HashMap<(usize, u64), u32>,
    /// By view number: (key, the home, entries naming it).
    slots: Vec<Option<((usize, u64), ID3D12Resource, u32)>>,
    /// Cached host-RAM shadow of the 16 MiB GPU directory so `set_entry` / `rename` / `page_in`
    /// never read back from write-combined `D3D12_HEAP_TYPE_GPU_UPLOAD` VRAM.
    shadow: Box<[[u32; 2]]>,
}

impl Views {
    fn new() -> Self {
        Self {
            by_key: HashMap::new(),
            slots: Vec::new(),
            shadow: vec![[0u32; 2]; PAGES].into_boxed_slice(),
        }
    }
}
/// View numbers free for reuse (their last lists have run).
static FREE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static FREED: host::Counter = host::Counter::new("gfx: title-memory views let go when no page named their home any more");

/// Page `page`'s entry set to `new`, the views' counts kept (the views' lock held).
/// Returns `true` if the entry changed.
fn set_entry(d: &Dir, v: &mut Views, page: u64, new: [u32; 2]) -> bool {
    let slot = &mut v.shadow[page as usize];
    let old = *slot;
    if old == new {
        return false;
    }
    *slot = new;
    unsafe { *(d.dir_ptr as *mut [u32; 2]).add(page as usize) = new };
    if new[0] != 0 {
        if let Some(Some(s)) = v.slots.get_mut(new[0] as usize) {
            s.2 += 1;
        }
    }
    if old[0] != 0 {
        let n = old[0] as usize;
        let gone = match v.slots.get_mut(n) {
            Some(Some(s)) => {
                s.2 -= 1;
                s.2 == 0
            }
            _ => false,
        };
        if gone {
            let (key, res, _) = v.slots[n].take().unwrap();
            v.by_key.remove(&key);
            FREED.hit();
            (d.release)(res, n as u32);
        }
    }
    true
}

/// A home let go after the lists that may read it, then its number free again.
fn release_view(r: ID3D12Resource, n: u32) {
    crate::release_after_recorded_then(vec![r], Box::new(move || FREE.lock().unwrap_or_else(|e| e.into_inner()).push(n)));
}

/// Defer clearing removed directory pages until every recorded list has completed on the GPU,
/// preventing in-flight lists from reading zeroes on a resource freed on the CPU.
fn defer_unname_live(_d: &Dir, pages: Vec<(u64, [u32; 2])>) {
    if pages.is_empty() {
        return;
    }
    crate::release_after_recorded_then(
        Vec::<ID3D12Resource>::new(),
        Box::new(move || {
            if let Some(d) = DIR.get().and_then(|o| o.as_ref()) {
                apply_unname(d, &pages);
            }
        }),
    );
}

fn apply_unname(d: &Dir, pages: &[(u64, [u32; 2])]) {
    let _one = NAMING.lock().unwrap_or_else(|e| e.into_inner());
    for &(page, expected) in pages {
        if mem::known_covering(page << 16, 1 << 16).is_some() {
            continue;
        }
        let mut v = d.views.lock().unwrap_or_else(|e| e.into_inner());
        if v.shadow[page as usize] == expected && set_entry(d, &mut v, page, [0, 0]) {
            UNNAMED.hit();
        }
    }
}

unsafe impl Send for Dir {}
unsafe impl Sync for Dir {}

static DIR: OnceLock<Option<Dir>> = OnceLock::new();

static PAGED: host::Counter = host::Counter::new("gfx: title-memory pages named in the directory from the programs' faults (pages no registered home held when named ahead)");
static AHEAD: host::Counter = host::Counter::new("gfx: title-memory pages named ahead from mem's homes (the directory's making, every home change)");
static UNNAMED: host::Counter = host::Counter::new("gfx: title-memory pages unnamed when no registered home held them any more");
static VIEWS_FULL: host::Counter = host::Counter::new("gfx: title-memory pages left unnamed: the directory's views are all taken");
/// Per second in the meter: the pages the programs faulted on (with every home named ahead, 0).
const FAULTED: &str = "gfx: title-memory pages faulted (named from no registered home: a defect)";
/// One namer at a time (a set and a clear of one page must not cross).
static NAMING: Mutex<()> = Mutex::new(());
static NO_HOME: host::Counter = host::Counter::new("gfx: title-memory pages a program asked for with no buffer home holding all 64 KiB (left out: it reads zeros)");
static NOT_WRITABLE: host::Counter = host::Counter::new("gfx: title-memory pages whose home takes no unordered access (left out: it reads zeros)");
static SINK: host::Counter = host::Counter::new("gfx: title-memory fault sink words found set (a page the directory lacked, its number lost)");
static FAULT_FRAMES: host::Counter = host::Counter::new("gfx: frames whose title-memory faults named pages (the programs read zeros there that frame)");
static ALREADY_MAPPED: host::Counter = host::Counter::new("gfx: title-memory fault slots whose page was already named when read (in-flight latency or view-count race)");
static SIBLINGS_NAMED: host::Counter = host::Counter::new("gfx: title-memory sibling pages named proactively from a faulted slab or home");
static UNSERVED_LINES: AtomicU32 = AtomicU32::new(0);
static DIAG_LINES: AtomicU32 = AtomicU32::new(0);

/// Opt-in fault breakdown (`VICTORY_MEMDIR_DIAG=1`): logs both served and unserved faults with
/// region class, existing directory entry, view count, source home, and shader site.
fn diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEMDIR_DIAG").as_deref() == Ok("1"))
}

/// A buffer the processor maps and the card reads (and writes when `uav == true`).
/// Read-only GPU buffers (`!uav`: `_dir`, `empty_registry`) live in ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`
/// VRAM when supported; GPU-written/CPU-read buffers (`uav`: `_faults`) stay in cached L0 RAM.
fn buffer(dev: &ID3D12Device, bytes: u64, uav: bool) -> Option<(ID3D12Resource, usize, u64, bool)> {
    let gpu_upload = !uav && mem::internal_gpu_upload_on() && mem::supports_gpu_upload(dev);
    let props = if gpu_upload {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() }
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.ok()?;
    let r = r?;
    mem::ledger::resource("gfx: the memory directory", &r);
    let mut p = std::ptr::null_mut();
    unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)) }.ok()?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes as usize) };
    let va = unsafe { r.GetGPUVirtualAddress() };
    Some((r, p as usize, va, gpu_upload))
}

fn dir() -> Option<&'static Dir> {
    DIR.get_or_init(|| {
        let dev = crate::device()?;
        let (d, dir_ptr, dir_va, dir_vram) = buffer(&dev, PAGES as u64 * 8, false)?;
        let (f, faults_ptr, faults_va, _) = buffer(&dev, FAULT_DWORDS as u64 * 4, true)?;
        // View 0: reads zeros, drops writes.
        let null = crate::views::get()?.own_uav(&dev, None)?;
        crate::engine::slot_mapped(BASE as usize, null, None);
        host::log!(
            "gfx: the title-memory directory: {} MiB ({}), null view at game slot {BASE} (host slot {null})",
            (PAGES * 8) >> 20,
            if dir_vram { "GPU upload VRAM" } else { "system memory" }
        );
        Some(Dir {
            _dir: d,
            dir_ptr,
            dir_va,
            _faults: f,
            faults_ptr,
            faults_va,
            views: Mutex::new(Views::new()),
            count: AtomicU32::new(0),
            make_view: real_view,
            release: release_view,
            defer_unname: defer_unname_live,
        })
    })
    .as_ref()
    .inspect(|d| {
        static AHEAD_ONCE: std::sync::Once = std::sync::Once::new();
        AHEAD_ONCE.call_once(|| {
            mem::on_homes_changed(homes_changed);
            name_all(d);
        });
    })
}

/// View `n` over a home, at game slot BASE + n.
fn real_view(r: &ID3D12Resource, first: u64, bytes: u64, n: u32) -> bool {
    let (Some(dev), Some(views)) = (crate::device(), crate::views::get()) else { return false };
    let Some(hs) = views.own_uav(&dev, Some((r, first / 4, (bytes / 4) as u32))) else { return false };
    crate::engine::slot_mapped((BASE + n) as usize, hs, None);
    true
}

/// Every page of every known buffer home (registered + already-opened PC slabs/sections), named.
fn name_all(d: &Dir) {
    let t = std::time::Instant::now();
    let homes = mem::known_buffer_homes();
    for &(va, len) in &homes {
        rename(d, va, len);
    }
    host::log!("gfx: title-memory pages named ahead: {} over {} homes in {:.1} ms ({} views)", AHEAD.get(), homes.len(), t.elapsed().as_secs_f64() * 1e3, d.count.load(Acquire));
}

/// Home changes since the last bind (mem tells them from any thread, some holding stream's
/// lock): named at the next bind of a program that reads title memory, before it runs.
static PENDING: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ANY_PENDING: AtomicBool = AtomicBool::new(false);
/// Non-zero while any thread is executing `sync_bind` (`rename_pending` / `read_faults`),
/// ensuring concurrent `bind()` callers do not snapshot a stale `d.count`.
static NAMING_BUSY: AtomicU32 = AtomicU32::new(0);

fn homes_changed(va: usize, len: usize) {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((va, len));
    ANY_PENDING.store(true, Release);
}

#[cfg(test)]
fn rename_pending(d: &Dir) {
    if !ANY_PENDING.swap(false, AcqRel) {
        return;
    }
    let to_unname = {
        let _one = NAMING.lock().unwrap_or_else(|e| e.into_inner());
        drain_pending_locked(d)
    };
    (d.defer_unname)(d, to_unname);
}

fn drain_pending_locked(d: &Dir) -> Vec<(u64, [u32; 2])> {
    let mut to_unname = Vec::new();
    loop {
        let ranges = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            break;
        }
        for (va, len) in ranges {
            rename_locked(d, va, len, &mut to_unname);
        }
    }
    to_unname
}

/// The pages over `[va, va+len)` named again from known homes (registered + already-opened),
/// or queued for deferred unnaming where none holds a page now.
fn rename(d: &Dir, va: usize, len: usize) {
    if len == 0 {
        return;
    }
    let to_unname = {
        let _one = NAMING.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        rename_locked(d, va, len, &mut out);
        out
    };
    (d.defer_unname)(d, to_unname);
}

fn rename_locked(d: &Dir, va: usize, len: usize, to_unname: &mut Vec<(u64, [u32; 2])>) {
    if len == 0 {
        return;
    }
    let (first, last) = ((va >> 16) as u64, ((va + len - 1) >> 16) as u64);
    for page in first..=last.min(PAGES as u64 - 2) {
        match mem::known_covering(page << 16, 1 << 16) {
            Some(h) => {
                if let Ok(true) = name(d, page, &h) {
                    AHEAD.hit();
                }
            }
            None => {
                let v = d.views.lock().unwrap_or_else(|e| e.into_inner());
                let e = v.shadow[page as usize];
                if e != [0, 0] {
                    to_unname.push((page, e));
                }
            }
        }
    }
}

/// (lane F) The game slots of rt's structure views, the 65,536 below the directory's: native ray
/// tracing's registry (root SRV t249) names them and the slot remap gives each its host slot.
const STRUCTURE_BASE: u32 = BASE - 65536;

/// A ray-tracing structure view of card address `va` (rt's top-level structures, for the engine
/// programs' ray queries): its game slot. Never released.
// ponytail: one view per structure address for the run; rt asks again only when a structure
// moves, so 65,536 is far past a run's count (named stop if not).
pub fn structure_view(va: u64) -> Option<u32> {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Relaxed);
    if n >= 65536 {
        return host::stop!("gfx: more than 65,536 ray-tracing structure views (none made)", None);
    }
    let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: va } },
    };
    let host = crate::views::own_view(None, &d)?;
    crate::engine::slot_mapped((STRUCTURE_BASE + n) as usize, host, None);
    Some(STRUCTURE_BASE + n)
}

/// (lane F) rt's registry of structures by title address, the root SRV t249 of the engine
/// programs that trace (0: none yet).
static RT_TABLE: AtomicU64 = AtomicU64::new(0);

/// rt's registry, its current version's card address.
pub fn set_rt_table(va: u64) {
    RT_TABLE.store(va, Relaxed);
}

pub(crate) fn rt_table() -> u64 {
    RT_TABLE.load(Relaxed)
}

/// (lane F) The registry a tracing program reads before rt made one: its count 0, so every
/// lookup finds nothing and no ray is traced. A root SRV has no bounds and an unset one is
/// whatever the card reads at address 0 (a page fault, the device removed); this is what t249
/// names until the first build. 64 KiB of zeros: the lookup reads bytes 0-40.
pub(crate) fn empty_rt_table() -> Option<u64> {
    // Kept for the run (the resource is never released).
    static EMPTY: OnceLock<Option<u64>> = OnceLock::new();
    *EMPTY.get_or_init(|| empty_registry(&crate::device()?).map(|(r, va)| (std::mem::forget(r), va).1))
}

pub(crate) fn empty_registry(dev: &ID3D12Device) -> Option<(ID3D12Resource, u64)> {
    buffer(dev, 1 << 16, false).map(|(r, _, va, _)| (r, va))
}

/// At a bind of a program reading title memory: (directory address, faults address, view
/// count), the faults since the last frame turned into pages first.
pub(crate) fn bind() -> Option<(u64, u64, u32)> {
    let d = dir()?;
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = host::meter::presents();
    if ANY_PENDING.load(Acquire) || LAST.load(Relaxed) != now || NAMING_BUSY.load(Acquire) != 0 {
        struct BusyGuard;
        impl Drop for BusyGuard {
            fn drop(&mut self) {
                NAMING_BUSY.fetch_sub(1, AcqRel);
            }
        }
        NAMING_BUSY.fetch_add(1, AcqRel);
        let _busy = BusyGuard;
        let to_unname = {
            let _one = NAMING.lock().unwrap_or_else(|e| e.into_inner());
            let mut unname = if ANY_PENDING.swap(false, AcqRel) {
                drain_pending_locked(d)
            } else {
                Vec::new()
            };
            if LAST.swap(now, AcqRel) != now {
                read_faults_locked(d);
                if ANY_PENDING.swap(false, AcqRel) {
                    unname.extend(drain_pending_locked(d));
                }
            }
            unname
        };
        drop(_busy);
        (d.defer_unname)(d, to_unname);
    }
    Some((d.dir_va, d.faults_va, d.count.load(Acquire)))
}

/// The pages the programs found missing: named from mem's homes, the words cleared. Lane H's
/// notes (xlate `memory_use`): slot p in 1..4095 holds the page at dword p, (program tag << 2 |
/// what) at p + 4096 (what: 1 a ray structure node, 2 data at a computed address, 3 a spilled
/// program's root view) and the instruction's byte offset at p + 8192. Plain stores: the last
/// writer of a slot wins, so the page is taken from the slot, not from its index.
// ponytail: read while the card may still write (hints: a page seen late is named a frame later).
fn read_faults_locked(d: &Dir) {
    let f = unsafe { std::slice::from_raw_parts_mut(d.faults_ptr as *mut u32, 12288) };
    if f[0] != 0 {
        SINK.hit();
        f[0] = 0;
    }
    let diag = diag_on();
    let mut any = false;
    let mut faulted = 0;
    for p in 1..4096 {
        let (page, note, site) = (f[p], f[p + 4096], f[p + 8192]);
        if page == 0 {
            continue;
        }
        any = true;
        faulted += 1;
        let existing = if (page as usize) < PAGES {
            d.views.lock().unwrap_or_else(|e| e.into_inner()).shadow[page as usize]
        } else {
            [0, 0]
        };
        let res = page_in_locked(d, page as u64, existing);
        if diag && DIAG_LINES.fetch_add(1, Relaxed) < 256 {
            let va = (page as usize) << 16;
            let reg = mem::region_what_at(va);
            let kind = ["?", "ray-node", "computed-va", "spilled-root"][(note & 3) as usize];
            let status = match res {
                Ok(src) => src,
                Err(why) => why,
            };
            host::log!(
                "gfx: memdir-diag fault page={page:#x} va={va:#x} region={reg} existing=[{},{:#x}] views={} status={status} pipeline={} ({kind}) site={site:#x}",
                existing[0],
                existing[1],
                d.count.load(Acquire),
                note >> 2
            );
        }
        if let Err(why) = res {
            if UNSERVED_LINES.fetch_add(1, Relaxed) < 16 {
                host::log!("gfx: title-memory page {page:#x} ({why}) asked by pipeline {} ({}) at byte {site:#x} of its program", note >> 2, ["?", "a ray structure node", "data at a computed address", "a spilled program's root view"][(note & 3) as usize]);
            }
        }
    }
    f[1..].fill(0);
    host::meter::count(FAULTED, faulted, false);
    if any {
        FAULT_FRAMES.hit();
    }
}

/// A page named in the directory (along with any unnamed sibling pages in the same newly-opened
/// slab or home span), or why not. Caller holds `NAMING`.
fn page_in_locked(d: &Dir, page: u64, existing: [u32; 2]) -> Result<&'static str, &'static str> {
    if page as usize >= PAGES - 1 {
        return Err("past the directory");
    }
    if existing[0] != 0 {
        ALREADY_MAPPED.hit();
        return Ok("ALREADY");
    }
    let Some((h, span_base, span_len, src)) = mem::home_covering_for_dir(page << 16, 1 << 16) else {
        NO_HOME.hit();
        return Err("no buffer home holds all of it");
    };
    let _ = name(d, page, &h)?;
    PAGED.hit();
    // Eagerly populate unnamed sibling 64 KiB pages within the same resolved slab/home span
    // (capped at 256 MiB so an OUTER 4 GiB window is never rescanned on a single fault).
    if span_len > (1 << 16) && span_len <= (256 << 20) {
        let first = (span_base.next_multiple_of(1 << 16) >> 16) as u64;
        let end = span_base.saturating_add(span_len);
        if end >= (1 << 16) {
            let last = (((end - (1 << 16)) >> 16) as u64).min(PAGES as u64 - 2);
            for sib in first..=last {
                if sib == page {
                    continue;
                }
                let already = d.views.lock().unwrap_or_else(|e| e.into_inner()).shadow[sib as usize][0] != 0;
                if already {
                    continue;
                }
                if let Some(sh) = mem::known_covering(sib << 16, 1 << 16) {
                    if let Ok(true) = name(d, sib, &sh) {
                        AHEAD.hit();
                        SIBLINGS_NAMED.hit();
                    }
                }
            }
        }
    }
    Ok(src)
}

/// Page `page` named in the directory as the bytes of home `h`, or why not.
/// Returns `Ok(true)` if the directory entry changed.
fn name(d: &Dir, page: u64, h: &mem::GpuHome) -> Result<bool, &'static str> {
    let rd = unsafe { h.resource.GetDesc() };
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        NOT_WRITABLE.hit();
        return Err("its home takes no unordered access");
    }
    // A view holds at most 4 GiB: one per 4 GiB window of its home, the page's bytes inside it.
    let window = h.offset >> 32;
    if (h.offset & 0xffff_ffff) + (1 << 16) > 1 << 32 {
        NO_HOME.hit();
        return Err("across a 4 GiB window of its home");
    }
    let key = (windows::core::Interface::as_raw(&h.resource) as usize, window);
    let mut v = d.views.lock().unwrap_or_else(|e| e.into_inner());
    let n = match v.by_key.get(&key) {
        Some(&n) => n,
        None => {
            let reuse = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let n = reuse.unwrap_or(d.count.load(Acquire) + 1);
            if n > VIEWS {
                if VIEWS_FULL.hit() == 1 {
                    host::log!("gfx: the title-memory directory's {VIEWS} views are all taken: pages of further homes stay unnamed (counted)");
                }
                return Err("past the directory's views");
            }
            let first = window << 32;
            let bytes = (rd.Width - first).min(1 << 32);
            if !(d.make_view)(&h.resource, first, bytes, n) {
                if let Some(n) = reuse {
                    FREE.lock().unwrap_or_else(|e| e.into_inner()).push(n);
                }
                return Err("its view could not be made");
            }
            if v.slots.len() <= n as usize {
                v.slots.resize(n as usize + 1, None);
            }
            v.slots[n as usize] = Some((key, h.resource.clone(), 0));
            v.by_key.insert(key, n);
            if reuse.is_none() {
                d.count.store(n, Release);
            }
            host::meter::gauge("gfx: title-memory directory views live", v.by_key.len() as f64);
            n
        }
    };
    Ok(set_entry(d, &mut v, page, [n, (h.offset & 0xffff_ffff) as u32]))
}

#[cfg(test)]
mod tests {
    /// The directory and the faults buffer: processor-mapped, the faults one with unordered
    /// access (the card writes it, the processor reads it), on WARP.
    #[test]
    fn the_directory_buffers_are_made_on_warp() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first(); // the debug layer turned on after a device exists removes it (lib.rs)
        let dev: ID3D12Device = unsafe {
            crate::debug_first(); // before any device of the process (lib.rs debug_first)
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        use super::*;
        let (_d, p, va, _) = buffer(&dev, PAGES as u64 * 8, false).expect("the directory");
        assert!(p != 0 && va != 0);
        let (_f, p, va, _) = buffer(&dev, FAULT_DWORDS as u64 * 4, true).expect("the faults buffer, with unordered access");
        assert!(p != 0 && va != 0);
    }

    /// (lane H) Pages named ahead from mem's homes, on WARP: a buffer home of three whole pages
    /// and part of a fourth is named page by page (view, byte offset in it) with no fault; the
    /// part page, which no home holds whole, is not; mem tells every change (set, clear), and a
    /// cleared home's pages are unnamed; an enclosing home named again under them takes over.
    #[test]
    fn pages_are_named_ahead_from_mems_homes_on_warp() {
        use super::*;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first(); // the debug layer turned on after a device exists removes it (lib.rs)
        let dev: ID3D12Device = unsafe {
            crate::debug_first(); // before any device of the process (lib.rs debug_first)
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let home = |bytes: u64| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        };
        // mem tells every change.
        static TOLD: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
        fn told(va: usize, len: usize) {
            TOLD.lock().unwrap().push((va, len));
        }
        mem::on_homes_changed(told);
        fn no_view(_: &ID3D12Resource, _: u64, _: u64, _: u32) -> bool {
            true
        }
        fn let_go(_: ID3D12Resource, n: u32) {
            FREE.lock().unwrap().push(n);
        }
        fn unname_now(d: &Dir, pages: Vec<(u64, [u32; 2])>) {
            apply_unname(d, &pages);
        }
        let (dir_res, dir_ptr, dir_va, _) = buffer(&dev, PAGES as u64 * 8, false).expect("the directory");
        let (faults_res, faults_ptr, faults_va, _) = buffer(&dev, FAULT_DWORDS as u64 * 4, true).expect("the faults buffer");
        let d = Dir {
            _dir: dir_res,
            dir_ptr,
            dir_va,
            _faults: faults_res,
            faults_ptr,
            faults_va,
            views: Mutex::new(Views::new()),
            count: AtomicU32::new(0),
            make_view: no_view,
            release: let_go,
            defer_unname: unname_now,
        };
        let entry = |p: u64| unsafe { *(d.dir_ptr as *const [u32; 2]).add(p as usize) };
        // A home at page P + its first 0x400 bytes skipped (the game's address 0x400 into the buffer).
        let va: usize = 0x12_3450_0000;
        let p = (va >> 16) as u64;
        let r = home(4 << 16);
        mem::set_home(va, 3 << 16 | 0x8000, &r, 0x400);
        assert!(TOLD.lock().unwrap().contains(&(va, 3 << 16 | 0x8000)), "mem told the set");
        let (ahead, faults) = (AHEAD.get(), PAGED.get());
        rename(&d, va, 3 << 16 | 0x8000);
        for k in 0..3 {
            assert_eq!(entry(p + k), [1, 0x400 + (k as u32) * 0x10000], "page {k}: view 1, its bytes' offset in the home");
        }
        assert_eq!(entry(p + 3), [0, 0], "the part page: no home holds all of it");
        assert_eq!(entry(p - 1), [0, 0]);
        assert_eq!(AHEAD.get() - ahead, 3);
        assert_eq!(PAGED.get(), faults, "no fault named any of it");
        let f = unsafe { std::slice::from_raw_parts(d.faults_ptr as *const u32, 12288) };
        assert!(f.iter().all(|&w| w == 0), "no fault word set");
        // A second home in another resource: its own view.
        let r2 = home(1 << 16);
        mem::set_home(va + (8 << 16), 1 << 16, &r2, 0);
        rename(&d, va + (8 << 16), 1 << 16);
        assert_eq!(entry(p + 8), [2, 0]);
        // Cleared: told, and its pages unnamed.
        let unnamed = UNNAMED.get();
        mem::clear_home(va, 3 << 16 | 0x8000);
        assert!(TOLD.lock().unwrap().iter().filter(|t| **t == (va, 3 << 16 | 0x8000)).count() >= 2, "mem told the clear");
        rename(&d, va, 3 << 16 | 0x8000);
        assert!((0..3).all(|k| entry(p + k) == [0, 0]));
        assert_eq!(UNNAMED.get() - unnamed, 3);
        // An enclosing home over all of it: named from that one now (the inner one still wins at P + 8).
        let r3 = home(16 << 16);
        mem::set_outer_home(va, 16 << 16, &r3, 0);
        // (as mem tells it: queued, named at the next bind)
        homes_changed(va, 16 << 16);
        assert_eq!(entry(p + 1), [0, 0], "not before the bind");
        rename_pending(&d);
        assert_eq!(entry(p + 1), [1, 0x10000], "view 1 freed by the clear, its number reused");
        assert_eq!(entry(p + 8), [2, 0], "the inner home still wins its page");
        mem::clear_outer_home(va);
        mem::clear_home(va + (8 << 16), 1 << 16);
        rename(&d, va, 16 << 16);
        assert!((0..16).all(|k| entry(p + k) == [0, 0]));
        assert_eq!(d.count.load(Relaxed), 2, "one view a home resource, numbers reused once free");
        // Every view let go once no page named it; the numbers come back.
        assert!(d.views.lock().unwrap().by_key.is_empty(), "no home held");
        let mut free = FREE.lock().unwrap().clone();
        free.sort();
        assert_eq!(free, [1, 2]);
        // A new home takes a freed number, not a new one.
        let r4 = home(1 << 16);
        mem::set_home(va, 1 << 16, &r4, 0);
        rename(&d, va, 1 << 16);
        assert!(entry(p)[0] <= 2 && entry(p)[0] >= 1, "{:?}", entry(p));
        assert_eq!(d.count.load(Relaxed), 2);
        mem::clear_home(va, 1 << 16);
        rename(&d, va, 1 << 16);
    }

    #[test]
    fn deferred_unname_preserves_inflight_and_skips_stale_after_replace() {
        use super::*;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first();
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let home = |bytes: u64| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        };
        static QUEUED: Mutex<Vec<Vec<(u64, [u32; 2])>>> = Mutex::new(Vec::new());
        fn defer_collect(_d: &Dir, pages: Vec<(u64, [u32; 2])>) {
            if !pages.is_empty() {
                QUEUED.lock().unwrap().push(pages);
            }
        }
        fn no_view(_: &ID3D12Resource, _: u64, _: u64, _: u32) -> bool { true }
        fn no_release(_: ID3D12Resource, _: u32) {}
        let (dir_res, dir_ptr, dir_va, _) = buffer(&dev, PAGES as u64 * 8, false).unwrap();
        let (faults_res, faults_ptr, faults_va, _) = buffer(&dev, FAULT_DWORDS as u64 * 4, true).unwrap();
        let d = Dir {
            _dir: dir_res, dir_ptr, dir_va, _faults: faults_res, faults_ptr, faults_va,
            views: Mutex::new(Views::new()), count: AtomicU32::new(0),
            make_view: no_view, release: no_release, defer_unname: defer_collect,
        };
        let entry = |p: u64| unsafe { *(d.dir_ptr as *const [u32; 2]).add(p as usize) };
        let va: usize = 0x12_4000_0000;
        let p = (va >> 16) as u64;
        let r1 = home(2 << 16);
        mem::set_home(va, 2 << 16, &r1, 0);
        rename(&d, va, 2 << 16);
        let e0 = entry(p);
        let e1 = entry(p + 1);
        assert_ne!(e0[0], 0);
        assert_ne!(e1[0], 0);

        // Clearing the home queues a deferred unname without immediately zeroing in-flight entries.
        mem::clear_home(va, 2 << 16);
        rename(&d, va, 2 << 16);
        assert_eq!(entry(p), e0, "in-flight page 0 kept alive until deferred release");
        assert_eq!(entry(p + 1), e1, "in-flight page 1 kept alive until deferred release");

        // Replace page 0 with a new home before the deferred callback fires.
        let r2 = home(1 << 16);
        mem::set_home(va, 1 << 16, &r2, 0);
        rename(&d, va, 1 << 16);
        let e0_new = entry(p);
        assert_ne!(e0_new, e0);

        // Now fire the stale deferred unname: page 0 must keep r2, page 1 must become [0, 0].
        let batches = std::mem::take(&mut *QUEUED.lock().unwrap());
        for b in batches {
            apply_unname(&d, &b);
        }
        assert_eq!(entry(p), e0_new, "stale deferred unname did not clobber replaced page 0");
        assert_eq!(entry(p + 1), [0, 0], "deferred unname cleared unreplaced page 1");
        mem::clear_home(va, 1 << 16);
    }

    #[test]
    fn page_in_eagerly_names_whole_span_and_skips_already_mapped() {
        use super::*;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first();
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let home = |bytes: u64| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
            r.unwrap()
        };
        fn no_view(_: &ID3D12Resource, _: u64, _: u64, _: u32) -> bool { true }
        fn no_release(_: ID3D12Resource, _: u32) {}
        fn unname_now(d: &Dir, pages: Vec<(u64, [u32; 2])>) { apply_unname(d, &pages); }
        let (dir_res, dir_ptr, dir_va, _) = buffer(&dev, PAGES as u64 * 8, false).unwrap();
        let (faults_res, faults_ptr, faults_va, _) = buffer(&dev, FAULT_DWORDS as u64 * 4, true).unwrap();
        let d = Dir {
            _dir: dir_res, dir_ptr, dir_va, _faults: faults_res, faults_ptr, faults_va,
            views: Mutex::new(Views::new()), count: AtomicU32::new(0),
            make_view: no_view, release: no_release, defer_unname: unname_now,
        };
        let entry = |p: u64| unsafe { *(d.dir_ptr as *const [u32; 2]).add(p as usize) };
        let va: usize = 0x12_5000_0000;
        let p = (va >> 16) as u64;
        let r = home(4 << 16);
        mem::set_home(va, 4 << 16, &r, 0);

        // Fault on page p+1 without calling rename first: all 4 pages of the span are populated.
        let sibs_before = SIBLINGS_NAMED.get();
        let res = {
            let _one = NAMING.lock().unwrap();
            page_in_locked(&d, p + 1, [0, 0])
        };
        assert_eq!(res, Ok("INNER"));
        for k in 0..4 {
            assert_eq!(entry(p + k)[1], (k as u32) * 0x10000, "page {k} named eagerly");
            assert_ne!(entry(p + k)[0], 0);
        }
        assert!(SIBLINGS_NAMED.get() - sibs_before >= 3, "sibling pages named proactively");

        // Faulting again on an already-mapped page hits ALREADY_MAPPED without re-paging.
        let already_before = ALREADY_MAPPED.get();
        let existing = entry(p + 2);
        let res2 = {
            let _one = NAMING.lock().unwrap();
            page_in_locked(&d, p + 2, existing)
        };
        assert_eq!(res2, Ok("ALREADY"));
        assert_eq!(ALREADY_MAPPED.get(), already_before + 1);
        mem::clear_home(va, 4 << 16);
    }
}
