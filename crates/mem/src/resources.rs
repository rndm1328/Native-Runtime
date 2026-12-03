//! Resources the game makes over the write-only placeholder area (PLAN section 5, second
//! bullet). Each gets its home at its making, from its own creation flags:
//! - a render target, depth target or shader-written resource goes to an ordinary card heap,
//!   which `gfx` makes (`ResourceHome::Card`; it registers it with `mem::set_home`);
//! - anything else is written by the processor. The area moves onto the card in pieces: the
//!   first processor-written resource in a piece moves the whole piece onto one GPU upload heap
//!   mapped at the game's own address, the pages' bytes carried over, and every later resource
//!   in the piece is a sub-range of it (`ResourceHome::Upload`). The orchestrator's decision
//!   (2026-11-27): small resources do not stay in PC memory read over the bus, and a heap lands
//!   at a chosen address from 32 MiB (card probe `card_small_heaps`: 24 MiB and less are cut
//!   from memory the driver already holds; 32, 48, 64 and 256 MiB land in their hole).
//!
//! **Theory** (gate 5): pages do not move under a live resource or a moved piece. Counted: page
//! maps and unmaps under a live resource; page maps into a moved piece (a stub: the page cannot
//! show there); pieces moved and bytes carried.

use std::collections::BTreeMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::*;

use crate::pages::PAGE;
use crate::MapEvent;

/// The pieces the placeholder area moves onto the card in, from the start of its region.
pub(crate) const PIECE: usize = 32 << 20;

#[derive(Clone, Debug)]
pub enum ResourceHome {
    /// Make it in an ordinary card heap and register it with `mem::set_home`.
    Card,
    /// It lives in this GPU upload heap from `offset` (textures may be placed in it), seen
    /// whole by `buffer`; the game's address shows the same bytes.
    Upload { heap: ID3D12Heap, buffer: ID3D12Resource, offset: u64 },
    /// PC memory read by the card (the slow form; every bind counted by `mem::home_for`): not in a
    /// range of ours on the card, or the card could not take it. Its home is `mem::home`.
    PcMemory,
}

/// Why a placeholder-area target fell back from `area_shared_home` to a committed resource in `gfx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AreaFallback {
    Multisampled,
    LargerOrUnaligned,
}

/// A piece of a split resource (`resource_spans`): `len` bytes from `offset` in the game's resource.
#[derive(Clone, Debug)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
    /// `PcMemory` (`mem::home`, the slow form) or `Card` (gfx makes a default-heap resource and
    /// registers it).
    pub home: ResourceHome,
}

static SPLIT: host::Counter = host::Counter::new("mem: game resources split over several parts");

/// One game resource laid over several regions of ours with different homes, for `gfx` when
/// `resource_made` answers `PcMemory`: one resource per span behind the one game object, views
/// and binds resolved by offset. The graphics heap is one card home (`graphics_heap_mapped`), so
/// a resource over it is not split; this remains only for the fallback with the heap in PC
/// memory (`VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=0`). `None` when one home covers the range (or it
/// is not all ours). Spans are in address order and cover the range.
pub fn resource_spans(va: u64, len: u64) -> Option<Vec<Span>> {
    let (va, len) = (va as usize, len as usize);
    // One home already covers it (the graphics heap on the card, an active unified `gh_mirror`,
    // or laid out by address in the fallback): nothing to split.
    if crate::gh_mirror::contains_whole(va, len) {
        return None;
    }
    if on_card(va, len) && PIECES.lock().unwrap().range(..=va).next_back().is_some_and(|(&b, p)| va + len <= b + p.len) {
        return None;
    }
    if crate::pages::view_at_cached(va).is_some_and(|(_, _, left)| left >= len) {
        return None;
    }
    let mut parts: Vec<crate::Region> = crate::regions().into_iter().filter(|r| r.home == crate::Home::Part && r.base < va + len && r.base + r.size > va).collect();
    if parts.len() < 2 {
        return None;
    }
    parts.sort_by_key(|r| r.base);
    let mut at = va;
    let mut spans = Vec::new();
    for r in &parts {
        if r.base > at {
            return None; // a gap no part of ours covers
        }
        let end = (r.base + r.size).min(va + len);
        let home = ResourceHome::PcMemory;
        spans.push(Span { offset: (at - va) as u64, len: (end - at) as u64, home });
        at = end;
    }
    if at < va + len {
        return None;
    }
    SPLIT.hit();
    host::log!(
        "mem: a resource of {} KiB at {va:#x} split over {} parts: {}",
        len >> 10,
        spans.len(),
        spans.iter().map(|s| format!("+{:#x} {} KiB {}", s.offset, s.len >> 10, if matches!(s.home, ResourceHome::Card) { "card" } else { "PC memory (slow form)" })).collect::<Vec<_>>().join(", ")
    );
    Some(spans)
}

struct Piece {
    len: usize,
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
}
unsafe impl Send for Piece {}

/// Live resources: base -> (length, a target with a card resource of gfx's).
static LIVE: Mutex<BTreeMap<usize, (usize, bool)>> = Mutex::new(BTreeMap::new());
/// Buffers the card writes given a card home of their own over scattered pages (`card_written`):
/// base -> one sample of the PC bytes under each 64 KiB page at the making, read again at the
/// release to see whether anything wrote them meanwhile.
static CARD_WRITTEN: Mutex<BTreeMap<usize, Vec<Option<u64>>>> = Mutex::new(BTreeMap::new());

/// The live placeholder-area resource whose range holds `va`: (base, length, homed on the card).
pub fn live_resource_at(va: u64) -> Option<(u64, u64, bool)> {
    let va = va as usize;
    LIVE.lock().unwrap().range(..=va).next_back().filter(|(&b, &(l, _))| va < b + l).map(|(&b, &(l, t))| (b as u64, l as u64, t))
}
/// Pieces moved onto the card: base -> piece. They stay for the game's run.
static PIECES: Mutex<BTreeMap<usize, Piece>> = Mutex::new(BTreeMap::new());

/// Bytes of the placeholder area now on GPU upload heaps.
pub(crate) fn piece_bytes() -> usize {
    PIECES.lock().unwrap().values().map(|p| p.len).sum()
}

/// The pieces' processor addresses and lengths (each is mapped at the game's own address).
pub(crate) fn piece_ranges() -> Vec<(usize, usize)> {
    PIECES.lock().unwrap().iter().map(|(&lo, p)| (lo, p.len)).collect()
}

const POOL_TARGETS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0);
static POOL_TO_CARD: host::Counter = host::Counter::new("mem: write-only pool resources the card writes, homed in a card heap (the pool in PC memory)");
static KEPT_IN_PC: host::Counter = host::Counter::new("mem: placeholder-area resources kept in PC memory opened for the card (VICTORY_MEM_POOL_IN_PC=1: no fenced heaps)");
static MADE: host::Counter = host::Counter::new("mem: placeholder-area resources made");
static TO_CARD: host::Counter = host::Counter::new("mem: placeholder-area resources homed in a card heap (targets, shader-written)");
static IN_PIECE: host::Counter = host::Counter::new("mem: placeholder-area resources homed in a piece on the card");
static PIECES_MOVED: host::Counter = host::Counter::new("mem: placeholder-area pieces moved onto GPU upload heaps");
pub(crate) static BYTES_CARRIED: host::Counter = host::Counter::new("mem: placeholder-area bytes carried onto the card");
static UPLOAD_FAILED: host::Counter = host::Counter::new("mem: placeholder-area pieces the card could not take (their resources stay in PC memory: slow form)");
static CARD_WRITTEN_HOMES: host::Counter = host::Counter::new("mem: buffers the card writes over scattered pages of the area kept in PC memory, given a card home of their whole length (one memory for every view, resource and bind over them)");
static CARD_WRITTEN_BYTES_BEFORE: host::Counter = host::Counter::new("mem: card-homed buffers over scattered pages with bytes in PC memory at their making (not carried: the card home starts empty)");
static CARD_WRITTEN_PC_CHANGED: host::Counter = host::Counter::new("mem: card-homed buffers over scattered pages whose PC bytes changed while they lived (the processor, or the card through a view made before, wrote where their readers no longer look)");
static STRADDLES: host::Counter = host::Counter::new("mem: placeholder-area resources reaching past a moved piece (left in PC memory: slow form)");
static SHARED: host::Counter = host::Counter::new("mem: placeholder-area resources sharing addresses with a live one");
static MAPS_UNDER: host::Counter = host::Counter::new("mem: page maps and unmaps under a live placeholder-area resource (theory: 0)");
static AREA_SHARED_HEAPS: host::Counter = host::Counter::new("mem: shared card heaps made for placeholder-area targets (VICTORY_AREA_SHARED=1)");
static AREA_SHARED_PLACED: host::Counter = host::Counter::new("mem: placeholder-area targets placed in the shared card heap (VICTORY_AREA_SHARED=1)");
static AREA_SHARED_TWINNED: host::Counter = host::Counter::new("mem: placeholder-area targets in the shared card heap whose depth twin stays a separate committed resource");
static AREA_FALLBACK_SCATTERED: host::Counter = host::Counter::new("mem: placeholder-area targets given a committed resource (VICTORY_AREA_SHARED=1): scattered or unmapped page run");
static AREA_FALLBACK_MSAA: host::Counter = host::Counter::new("mem: placeholder-area targets given a committed resource (VICTORY_AREA_SHARED=1): multisampled");
static AREA_FALLBACK_LARGER: host::Counter = host::Counter::new("mem: placeholder-area targets given a committed resource (VICTORY_AREA_SHARED=1): PC allocation larger than run or unaligned");
static AREA_FALLBACK_HEAP: host::Counter = host::Counter::new("mem: placeholder-area targets given a committed resource (VICTORY_AREA_SHARED=1): shared heap unavailable or tier 1");

#[derive(Clone)]
struct SharedHeap(ID3D12Heap, u64);
unsafe impl Send for SharedHeap {}

/// Per physical section id: `Some(SharedHeap)` once made, `None` if refused or tier 1.
static SHARED_HEAPS: Mutex<BTreeMap<usize, Option<SharedHeap>>> = Mutex::new(BTreeMap::new());
/// Live target base addresses placed on a shared area heap: `va -> (sec, heap_bytes)`.
static SHARED_TARGETS: Mutex<BTreeMap<usize, (usize, u64)>> = Mutex::new(BTreeMap::new());
/// Live placeholder-area texture targets eligible for `area_shared_home`: `va -> rounded_len`.
static AREA_TARGET_CANDS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

fn area_shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AREA_SHARED").as_deref() == Ok("1"))
}

pub fn area_shared_placed() {
    AREA_SHARED_PLACED.hit();
}

pub fn area_shared_twinned() {
    AREA_SHARED_TWINNED.hit();
}

pub fn area_shared_fallback(va: u64, kind: AreaFallback) {
    SHARED_TARGETS.lock().unwrap().remove(&(va as usize));
    match kind {
        AreaFallback::Multisampled => {
            AREA_FALLBACK_MSAA.hit();
        }
        AreaFallback::LargerOrUnaligned => {
            AREA_FALLBACK_LARGER.hit();
        }
    }
}

/// M3 (`VICTORY_AREA_SHARED=1`) & O3b (`VICTORY_OWNERSHIP_AREA_CARD=1`): if `va` was just
/// recorded as an eligible placeholder-area texture target or UAV buffer, returns
/// `(heap, offset, run_bytes)` in the section's shared tier-2 `DEFAULT` card heap so `gfx`
/// can place it with `CreatePlacedResource2`.
pub fn area_shared_home(va: u64) -> Option<(ID3D12Heap, u64, u64)> {
    if !area_shared_on() && !crate::o3::area_card_on() {
        return None;
    }
    let va = va as usize;
    let len = AREA_TARGET_CANDS.lock().unwrap().remove(&va)?;
    try_shared_area(va, len)
}

fn try_shared_area(va: usize, len: usize) -> Option<(ID3D12Heap, u64, u64)> {
    let Some((sec, off, left)) = crate::pages::view_at_cached(va) else {
        AREA_FALLBACK_SCATTERED.hit();
        return None;
    };
    if left < len {
        AREA_FALLBACK_SCATTERED.hit();
        return None;
    }
    if off % PAGE as u64 != 0 {
        AREA_FALLBACK_LARGER.hit();
        return None;
    };
    if let Some(cached) = SHARED_HEAPS.lock().unwrap().get(&sec).cloned() {
        return match cached {
            Some(SharedHeap(heap, hb)) if off.saturating_add(len as u64) <= hb => {
                SHARED_TARGETS.lock().unwrap().insert(va, (sec, hb));
                Some((heap, off, len as u64))
            }
            Some(_) => {
                AREA_FALLBACK_LARGER.hit();
                None
            }
            None => {
                AREA_FALLBACK_HEAP.hit();
                None
            }
        };
    }
    let Some(dev) = crate::card::device0() else {
        AREA_FALLBACK_HEAP.hit();
        return None;
    };
    let sec_pages = crate::state().pages.section_pages(sec).unwrap_or(0);
    if sec_pages == 0 {
        AREA_FALLBACK_HEAP.hit();
        return None;
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let tier2 = unsafe {
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut _, size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32)
    }
    .is_ok()
        && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let hb = sec_pages * PAGE as u64;
    let made = if tier2 {
        let hd = D3D12_HEAP_DESC {
            SizeInBytes: hb,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut h: Option<ID3D12Heap> = None;
        match unsafe { dev.CreateHeap(&hd, &mut h) } {
            Ok(()) => h.map(|h| {
                crate::ledger::heap("the game's resources", &h);
                AREA_SHARED_HEAPS.hit();
                host::log!("mem: placeholder-area shared card heap for section {sec}: {} MiB (VICTORY_AREA_SHARED=1)", hb >> 20);
                SharedHeap(h, hb)
            }),
            Err(e) => {
                host::log!("mem: placeholder-area shared card heap ({} MiB) refused: {e}", hb >> 20);
                None
            }
        }
    } else {
        host::log!("mem: placeholder-area shared card heap skipped: resource heap tier {}", opts.ResourceHeapTier.0);
        None
    };
    let mut g = SHARED_HEAPS.lock().unwrap();
    let entry = g.entry(sec).or_insert(made).clone();
    drop(g);
    match entry {
        Some(SharedHeap(heap, hb)) if off.saturating_add(len as u64) <= hb => {
            SHARED_TARGETS.lock().unwrap().insert(va, (sec, hb));
            Some((heap, off, len as u64))
        }
        Some(_) => {
            AREA_FALLBACK_LARGER.hit();
            None
        }
        None => {
            AREA_FALLBACK_HEAP.hit();
            None
        }
    }
}

fn piece_home(p: &Piece, base: usize, va: usize) -> ResourceHome {
    ResourceHome::Upload { heap: p.heap.clone(), buffer: p.buffer.clone(), offset: (va - base) as u64 }
}

/// The game made a resource of `len` bytes at `va` with `flags`.
pub fn resource_made(va: u64, len: u64, flags: D3D12_RESOURCE_FLAGS) -> ResourceHome {
    made(va, len, flags, false)
}

/// `resource_made` for a buffer. In the write-only pool kept in PC memory a buffer the card
/// writes stays a window of the pool's opened buffer (which carries unordered access): the game
/// views such a buffer past its own length (gate5g: element 32 of a 128-byte one), so a card
/// heap of its own size cannot hold its views.
pub fn buffer_made(va: u64, len: u64, flags: D3D12_RESOURCE_FLAGS) -> ResourceHome {
    let out = made(va, len, flags, true);
    let uav = flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    if matches!(out, ResourceHome::PcMemory) || crate::ownership::on() {
        let reg = crate::region_at(va as usize);
        let what = reg.as_ref().map_or("outside mem regions", |r| r.what);
        crate::ownership::buffer_made(va as usize, len as usize, uav, what, &out);
        if matches!(out, ResourceHome::PcMemory) {
            if let Some(r) = &reg {
                crate::homes::note_buffer_span(r.base, r.size, va as usize - r.base, len as usize);
            }
            crate::bufdetect::buffer_made(va as usize, len as usize, uav, what);
            crate::bufguard::buffer_made(va as usize, len as usize, uav, what);
            if what == "write-only pool" {
                crate::o3::pool_buffer_made(va as usize, len as usize, uav);
            }
        }
    }
    out
}

fn made(va: u64, raw_len: u64, flags: D3D12_RESOURCE_FLAGS, buffer: bool) -> ResourceHome {
    let (va, len) = (va as usize, (raw_len as usize).div_ceil(PAGE) * PAGE);
    let r = match crate::region_at(va) {
        Some(r) if r.what == "write-only placeholder area" && va + len <= r.base + r.size => r,
        Some(r) if card_only(r.what) && va + len <= r.base + r.size => {
            TO_CARD.hit();
            return ResourceHome::Card;
        }
        // Card-written / rendered textures placed inside `write-only pool` always get a dedicated
        // card heap of their own (whether the pool is in PC memory or on GPU_UPLOAD heaps: a
        // buffer heap cannot back RT/DS/UAV textures, and routing them here keeps them out of
        // `IN_PLACE_TEXTURES` aliasing hazards).
        Some(r) if !buffer && r.home == crate::Home::WriteOnlyPool && flags.0 & POOL_TARGETS.0 != 0 => {
            POOL_TO_CARD.hit();
            LIVE.lock().unwrap().insert(va, (len, true));
            return ResourceHome::Card;
        }
        _ => {
            // Whole inside a unified `gh_mirror` range or a range already on the card (the
            // graphics heap's one buffer): its home.
            if let Some((heap, buffer, offset)) = crate::gh_mirror::vram_home(va, len) {
                IN_PIECE.hit();
                return ResourceHome::Upload { heap, buffer, offset };
            }
            let pieces = PIECES.lock().unwrap();
            return match pieces.range(..=va).next_back().filter(|(&b, p)| va + len <= b + p.len) {
                Some((&b, p)) => {
                    IN_PIECE.hit();
                    piece_home(p, b, va)
                }
                None => ResourceHome::PcMemory,
            };
        }
    };
    MADE.hit();
    let targets = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // A texture the card writes gets a card heap of its own. A buffer stays a window of the area
    // unless scattered (`wants_card_home`) or O3b (`VICTORY_OWNERSHIP_AREA_CARD=1`) moves
    // GPU-only UAV placeholder-area buffers onto the section's shared tier-2 card heap.
    let target = flags.0 & targets.0 != 0 && !buffer;
    let uav = flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    let o3_area = buffer && crate::o3::wants_area_card(va, raw_len as usize, uav);
    let card_written = buffer && !o3_area && wants_card_home(flags, crate::card::in_pc(), va, len);
    let target = target || card_written || o3_area;
    if card_written {
        card_written_made(va, len);
    }
    {
        let mut live = LIVE.lock().unwrap();
        if let Some((&b, &(l, _))) = live.range(..va + len).next_back().filter(|(&b, &(l, _))| b + l > va) {
            if SHARED.hit() <= 16 {
                host::log!("mem: a resource of {} KiB at {va:#x} shares addresses with the live one at {b:#x} ({} KiB)", len >> 10, l >> 10);
            }
        }
        live.insert(va, (len, target));
    }
    if target {
        TO_CARD.hit();
        if (!card_written && !o3_area && area_shared_on()) || o3_area {
            AREA_TARGET_CANDS.lock().unwrap().insert(va, len);
        }
        return ResourceHome::Card;
    }
    // In a piece already on the card?
    {
        let pieces = PIECES.lock().unwrap();
        if let Some((&b, p)) = pieces.range(..=va).next_back().filter(|(&b, p)| va < b + p.len) {
            if va + len <= b + p.len {
                IN_PIECE.hit();
                return piece_home(p, b, va);
            }
        }
        if pieces.range(va..va + len).next().is_some() || pieces.range(..va).next_back().is_some_and(|(&b, p)| b + p.len > va) {
            STRADDLES.hit();
            // A limit of ours: pieces cannot merge, since a released heap's address comes back
            // only some time later (the driver's deferred free); moving whole regions instead
            // would cost card memory for space the game never uses.
            if STRADDLES.get() <= 16 {
                host::log!("mem: a placeholder-area resource of {} KiB at {va:#x} reaches past a moved piece: PC memory (slow form)", len >> 10);
            }
            return ResourceHome::PcMemory;
        }
    }
    if crate::card::in_pc() {
        KEPT_IN_PC.hit();
        return ResourceHome::PcMemory;
    }
    // Move the pieces it touches, as one heap.
    let lo = r.base + (va - r.base) / PIECE * PIECE;
    let hi = (r.base + (va + len - r.base).div_ceil(PIECE) * PIECE).min(r.base + r.size);
    match to_upload(lo, hi - lo, false) {
        Ok((heap, buffer)) => {
            PIECES_MOVED.hit();
            IN_PIECE.hit();
            crate::set_home(lo, hi - lo, &buffer, 0);
            let p = Piece { len: hi - lo, heap, buffer };
            let home = piece_home(&p, lo, va);
            PIECES.lock().unwrap().insert(lo, p);
            home
        }
        Err(why) => {
            if UPLOAD_FAILED.hit() <= 16 {
                host::log!("mem: placeholder-area piece of {} MiB at {lo:#x} stays in PC memory (slow form): {why}", (hi - lo) >> 20);
            }
            ResourceHome::PcMemory
        }
    }
}

/// The game dropped the resource made at `va`. A moved piece stays on the card (the driver
/// frees a heap's memory only some time after its last reference goes, and the game re-makes
/// its resources at the same addresses), so only the resource's own record goes; for a target,
/// gfx's registered home goes too (release gfx's resource first).
pub fn resource_released(va: u64) {
    let va = va as usize;
    let o3_moved = crate::o3::buffer_released(va);
    crate::bufdetect::buffer_released(va);
    crate::bufguard::buffer_released(va);
    crate::ownership::buffer_released(va);
    let gone = LIVE.lock().unwrap().remove(&va);
    if let Some(before) = CARD_WRITTEN.lock().unwrap().remove(&va) {
        if samples(va, before.len() * PAGE) != before && CARD_WRITTEN_PC_CHANGED.hit() <= 16 {
            host::log!("mem: the PC bytes under the card-homed buffer at {va:#x} ({} KiB) changed while it lived", (before.len() * PAGE) >> 10);
        }
    }
    if matches!(gone, Some((_, true))) || o3_moved {
        AREA_TARGET_CANDS.lock().unwrap().remove(&va);
        SHARED_TARGETS.lock().unwrap().remove(&va);
        TARGETS.lock().unwrap().remove(&va);
        crate::homes::clear_home_at(va);
    }
}

/// A target made in the placeholder area whose home is a card resource of gfx's: the bytes of its
/// address run (the area's pages under it), what the card holds for it, its size and samples.
#[derive(Clone, Copy)]
struct Target {
    run: usize,
    card: u64,
    shared: Option<(usize, u64)>,
    width: u64,
    height: u32,
    samples: u32,
}

/// The live placeholder-area targets with a card resource, by address.
static TARGETS: Mutex<BTreeMap<usize, Target>> = Mutex::new(BTreeMap::new());

/// `set_home`'s word of every registered home: a card resource set at the address of a live
/// placeholder-area target is that target's memory on the card.
pub(crate) fn homed(va: usize, r: &ID3D12Resource) {
    let Some((run, true)) = LIVE.lock().unwrap().get(&va).copied() else { return };
    if !crate::region_at(va).is_some_and(|x| x.what == "write-only placeholder area") {
        return;
    }
    let d = unsafe { r.GetDesc() };
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return;
    }
    // A reserved resource has no memory of its own to ask for (its heaps' owner counts it).
    let own = d.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE && d.Layout != D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE;
    let card = match crate::ledger::device_of(r).filter(|_| own) {
        Some(dev) => Some(unsafe { dev.GetResourceAllocationInfo(0, &[d]) }.SizeInBytes).filter(|&n| n != u64::MAX).unwrap_or(0),
        None => 0,
    };
    let shared = SHARED_TARGETS.lock().unwrap().get(&va).copied();
    TARGETS.lock().unwrap().insert(va, Target { run, card, shared, width: d.Width, height: d.Height, samples: d.SampleDesc.Count });
}

/// What the placeholder-area targets hold on the card beside what the console holds for them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TargetFigures {
    /// Targets live now, and the card bytes of their resources.
    pub count: usize,
    pub card: u64,
    /// The bytes of their address runs, each counted (separate memory at the console's sizes).
    pub runs: u64,
    /// The bytes of the distinct area pages under them (the console's figure: pages are shared
    /// across lifetime groups), and the bytes of runs with no page mapped under them now.
    pub distinct: u64,
    pub unmapped: u64,
    /// Targets whose card resource is larger than their run, and by how many bytes in all.
    pub larger: usize,
    pub larger_by: u64,
    /// Targets whose run is not one run of the section's pages; multisampled targets.
    pub scattered: usize,
    pub multisampled: usize,
    /// Card bytes by size, most first: (width, height, bytes, how many).
    pub sizes: Vec<(u64, u32, i64, i64)>,
}

/// The figures of `targets` given what backs an address (`view_at`: section, offset, bytes
/// contiguous from there in both the address space and the section).
fn figures_of(targets: &[(usize, Target)], view_at: impl Fn(usize) -> Option<(usize, u64, usize)>) -> TargetFigures {
    let mut f = TargetFigures { count: targets.len(), ..Default::default() };
    let mut spans: Vec<(usize, u64, u64)> = Vec::new();
    let mut sizes: BTreeMap<(u64, u32), (i64, i64)> = BTreeMap::new();
    let mut shared_heaps: BTreeMap<usize, u64> = BTreeMap::new();
    for &(va, t) in targets {
        match t.shared {
            Some((sec, hb)) => {
                shared_heaps.insert(sec, hb);
            }
            None => {
                f.card += t.card;
            }
        }
        f.runs += t.run as u64;
        if t.card > t.run as u64 {
            f.larger += 1;
            f.larger_by += t.card - t.run as u64;
        }
        f.multisampled += (t.samples > 1) as usize;
        let e = sizes.entry((t.width, t.height)).or_default();
        *e = (e.0 + t.card as i64, e.1 + 1);
        // The section runs under its address run.
        let (mut at, end, mut pieces) = (va, va + t.run, 0);
        while at < end {
            match view_at(at) {
                Some((sec, off, left)) => {
                    let n = left.min(end - at).max(1);
                    spans.push((sec, off, off + n as u64));
                    pieces += 1;
                    at += n;
                }
                None => {
                    let n = (PAGE - at % PAGE).min(end - at);
                    f.unmapped += n as u64;
                    at += n;
                }
            }
        }
        f.scattered += (pieces > 1) as usize;
    }
    // The union of the spans, section by section.
    spans.sort_unstable();
    let mut last: Option<(usize, u64)> = None;
    for (sec, lo, hi) in spans {
        let from = match last {
            Some((s, end)) if s == sec => lo.max(end),
            _ => lo,
        };
        if hi > from {
            f.distinct += hi - from;
            last = Some((sec, hi));
        }
    }
    f.card += shared_heaps.values().sum::<u64>();
    f.sizes = sizes.into_iter().map(|((w, h), (b, n))| (w, h, b, n)).collect();
    f.sizes.sort_by_key(|x| -x.2);
    f
}

/// The placeholder-area targets' figures now (the pages under them read from the views' mirror,
/// one short read lock a lookup: no map call waits behind the count).
pub(crate) fn target_figures() -> TargetFigures {
    let targets: Vec<(usize, Target)> = TARGETS.lock().unwrap().iter().map(|(&va, &t)| (va, t)).collect();
    figures_of(&targets, crate::pages::view_at_cached)
}

/// The figures as gauges (MB and counts).
pub(crate) fn target_gauges(f: &TargetFigures) -> [(&'static str, f64); 9] {
    let mb = |b: u64| (b >> 20) as f64;
    [
        ("mem: area targets on the card", f.count as f64),
        ("mem: area targets card MB", mb(f.card)),
        ("mem: area targets address runs MB", mb(f.runs)),
        ("mem: area targets distinct area pages MB", mb(f.distinct)),
        ("mem: area targets runs with no page under them MB", mb(f.unmapped)),
        ("mem: area targets larger on the card than their run", f.larger as f64),
        ("mem: area targets larger on the card than their run, MB over", mb(f.larger_by)),
        ("mem: area targets over scattered pages", f.scattered as f64),
        ("mem: area targets multisampled", f.multisampled as f64),
    ]
}

/// The figures in words, for the log.
pub(crate) fn target_line(f: &TargetFigures) -> String {
    let mb = |b: u64| b >> 20;
    format!(
        "mem: area targets: {} on the card in {} MB, over address runs of {} MB on {} MB of distinct area pages ({} MB of runs with no page mapped); {} larger on the card than their run by {} MB in all; {} over scattered pages; {} multisampled; by size: {}",
        f.count, mb(f.card), mb(f.runs), mb(f.distinct), mb(f.unmapped), f.larger, mb(f.larger_by), f.scattered, f.multisampled, crate::ledger::size_line(&f.sizes, 12)
    )
}

#[cfg(test)]
mod target_tests {
    use super::*;

    /// Targets that share pages are counted once in the distinct figure; a run over two section
    /// runs is scattered; a run with no page is named; a card resource larger than its run is counted.
    #[test]
    fn targets_sharing_area_pages_are_counted_once() {
        let t = |run: usize, card: u64, w: u64, samples: u32| Target { run, card, shared: None, width: w, height: 8, samples };
        // Addresses from 0x10_0000 show section 3 from offset 0, one run of 4 pages; from 0x20_0000
        // the same section's pages 1 and 2 (shared with the first); from 0x30_0000 page 5 then
        // page 0 (scattered); from 0x40_0000 nothing.
        let view_at = |va: usize| -> Option<(usize, u64, usize)> {
            let p = PAGE;
            match va {
                a if (0x10_0000..0x10_0000 + 4 * p).contains(&a) => Some((3, (a - 0x10_0000) as u64, 0x10_0000 + 4 * p - a)),
                a if (0x20_0000..0x20_0000 + 2 * p).contains(&a) => Some((3, (p + a - 0x20_0000) as u64, 0x20_0000 + 2 * p - a)),
                a if (0x30_0000..0x30_0000 + p).contains(&a) => Some((3, (5 * p + a - 0x30_0000) as u64, 0x30_0000 + p - a)),
                a if (0x30_0000 + p..0x30_0000 + 2 * p).contains(&a) => Some((3, (a - 0x30_0000 - p) as u64, 0x30_0000 + 2 * p - a)),
                _ => None,
            }
        };
        let p = PAGE as u64;
        let targets = [(0x10_0000, t(4 * PAGE, 4 * p, 64, 1)), (0x20_0000, t(2 * PAGE, 3 * p, 32, 4)), (0x30_0000, t(2 * PAGE, 2 * p, 64, 1)), (0x40_0000, t(PAGE, p, 16, 1))];
        let f = figures_of(&targets, view_at);
        assert_eq!((f.count, f.card, f.runs), (4, 10 * p, 9 * p));
        assert_eq!(f.distinct, 5 * p, "pages 0 to 3 once, and page 5");
        assert_eq!(f.unmapped, p);
        assert_eq!((f.larger, f.larger_by), (1, p), "the second: 3 pages on the card over a run of 2");
        assert_eq!((f.scattered, f.multisampled), (1, 1));
        assert_eq!(f.sizes, vec![(64, 8, 6 * p as i64, 2), (32, 8, 3 * p as i64, 1), (16, 8, p as i64, 1)]);
        assert!(target_line(&f).contains("4 on the card"));
        assert_eq!(figures_of(&[], view_at), TargetFigures::default());
    }

    #[test]
    fn shared_area_targets_count_their_shared_heap_once() {
        let p = PAGE as u64;
        let view_at = |va: usize| Some((7usize, (va % (8 * PAGE)) as u64, 4 * PAGE));
        let targets = [
            (0x10_0000, Target { run: 4 * PAGE, card: 4 * p, shared: Some((7, 8 * p)), width: 64, height: 8, samples: 1 }),
            (0x20_0000, Target { run: 4 * PAGE, card: 4 * p, shared: Some((7, 8 * p)), width: 64, height: 8, samples: 1 }),
            (0x30_0000, Target { run: 2 * PAGE, card: 3 * p, shared: None, width: 32, height: 8, samples: 1 }),
        ];
        let f = figures_of(&targets, view_at);
        assert_eq!(f.card, 8 * p + 3 * p, "shared heap of 8 pages counted once plus 3-page committed fallback");
        assert_eq!(f.runs, 10 * p);
    }

    fn run_shared_heap_aliased_targets_roundtrip(warp: bool) {
        use windows::core::Interface;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

        let _serial = crate::serial();
        let dev = crate::card::probe::device(warp);
        let dev10: ID3D12Device10 = dev.cast().expect("ID3D12Device10 for enhanced barriers");
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        unsafe {
            dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut _, size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32)
                .unwrap();
        }
        assert!(opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0, "tier 2 required");

        let hd = D3D12_HEAP_DESC {
            SizeInBytes: 4 * PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&hd, &mut heap_opt) }.unwrap();
        let heap = heap_opt.unwrap();

        let desc_a = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let desc_b = D3D12_RESOURCE_DESC1 {
            Format: DXGI_FORMAT_R16G16B16A16_UNORM,
            ..desc_a
        };
        // Both targets placed at offset 0 of the SAME shared tier-2 DEFAULT heap!
        let mut rt_a: Option<ID3D12Resource> = None;
        let mut rt_b: Option<ID3D12Resource> = None;
        unsafe {
            dev10.CreatePlacedResource2(&heap, 0, &desc_a, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut rt_a).unwrap();
            dev10.CreatePlacedResource2(&heap, 0, &desc_b, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut rt_b).unwrap();
        }
        let (rt_a, rt_b) = (rt_a.unwrap(), rt_b.unwrap());

        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .unwrap();
        let rtv_inc = unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
        let rtv_a = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + rtv_inc };
        unsafe {
            dev.CreateRenderTargetView(&rt_a, None, rtv_a);
            dev.CreateRenderTargetView(&rt_b, None, rtv_b);
        }

        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64 * 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let rb_props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut rb_a: Option<ID3D12Resource> = None;
        let mut rb_b: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&rb_props, D3D12_HEAP_FLAG_NONE, &rb_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_a).unwrap();
            dev.CreateCommittedResource(&rb_props, D3D12_HEAP_FLAG_NONE, &rb_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_b).unwrap();
        }
        let (rb_a, rb_b) = (rb_a.unwrap(), rb_b.unwrap());

        let q: ID3D12CommandQueue = unsafe {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        }
        .unwrap();
        let ca: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let cl: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca, None) }.unwrap();
        let cl7: ID3D12GraphicsCommandList7 = cl.cast().unwrap();

        let tex_barrier = |res: &ID3D12Resource, sb: D3D12_BARRIER_SYNC, sa: D3D12_BARRIER_SYNC, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS, lb: D3D12_BARRIER_LAYOUT, la: D3D12_BARRIER_LAYOUT, discard: bool| {
            let b = D3D12_TEXTURE_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                LayoutBefore: lb,
                LayoutAfter: la,
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
                Flags: if discard { D3D12_TEXTURE_BARRIER_FLAG_DISCARD } else { D3D12_TEXTURE_BARRIER_FLAG_NONE },
            };
            unsafe {
                cl7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &b },
                }]);
            }
            let mut b = b;
            unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
        };

        // Pass 1: activate rt_a (UNDEFINED -> RENDER_TARGET + DISCARD), clear [1, 0, 0, 1], copy to rb_a, park -> UNDEFINED.
        tex_barrier(&rt_a, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET, true);
        unsafe { cl.ClearRenderTargetView(rtv_a, &[1.0, 0.0, 0.0, 1.0], None) };
        tex_barrier(&rt_a, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE, false);
        let mut fp_a = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let d_a = unsafe { rt_a.GetDesc() };
        unsafe { dev.GetCopyableFootprints(&d_a, 0, 1, 0, Some(&mut fp_a), None, None, None) };
        let dst_a = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb_a.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp_a } };
        let src_a = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt_a.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        unsafe { cl.CopyTextureRegion(&dst_a, 0, 0, 0, &src_a, None) };
        let (mut dst_a, mut src_a) = (dst_a, src_a);
        unsafe {
            std::mem::ManuallyDrop::drop(&mut dst_a.pResource);
            std::mem::ManuallyDrop::drop(&mut src_a.pResource);
        }
        tex_barrier(&rt_a, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED, false);

        // Pass 2: activate aliased rt_b at the SAME heap offset 0 (UNDEFINED -> RENDER_TARGET + DISCARD), clear [0, 1, 0, 1], copy to rb_b, park -> UNDEFINED.
        tex_barrier(&rt_b, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET, true);
        unsafe { cl.ClearRenderTargetView(rtv_b, &[0.0, 1.0, 0.0, 1.0], None) };
        tex_barrier(&rt_b, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE, false);
        let mut fp_b = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let d_b = unsafe { rt_b.GetDesc() };
        unsafe { dev.GetCopyableFootprints(&d_b, 0, 1, 0, Some(&mut fp_b), None, None, None) };
        let dst_b = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb_b.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp_b } };
        let src_b = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt_b.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        unsafe { cl.CopyTextureRegion(&dst_b, 0, 0, 0, &src_b, None) };
        let (mut dst_b, mut src_b) = (dst_b, src_b);
        unsafe {
            std::mem::ManuallyDrop::drop(&mut dst_b.pResource);
            std::mem::ManuallyDrop::drop(&mut src_b.pResource);
        }
        tex_barrier(&rt_b, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED, false);

        // Pass 3: re-activate rt_a again after rt_b overwrote offset 0, clearing to [0, 0, 1, 1] and copying to rb_a!
        tex_barrier(&rt_a, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET, true);
        unsafe { cl.ClearRenderTargetView(rtv_a, &[0.0, 0.0, 1.0, 1.0], None) };
        tex_barrier(&rt_a, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE, false);
        let dst_a2 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb_a.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 32 * 1024, ..fp_a } } };
        let src_a2 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt_a.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        unsafe { cl.CopyTextureRegion(&dst_a2, 0, 0, 0, &src_a2, None) };
        let (mut dst_a2, mut src_a2) = (dst_a2, src_a2);
        unsafe {
            std::mem::ManuallyDrop::drop(&mut dst_a2.pResource);
            std::mem::ManuallyDrop::drop(&mut src_a2.pResource);
        }

        unsafe { cl.Close() }.unwrap();
        let list: ID3D12CommandList = cl.cast().unwrap();
        unsafe { q.ExecuteCommandLists(&[Some(list)]) };
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let ev = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        unsafe {
            q.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }

        let mut pa = std::ptr::null_mut();
        unsafe { rb_a.Map(0, None, Some(&mut pa)) }.unwrap();
        let px_a1 = unsafe { *(pa as *const [u8; 4]) };
        let px_a2 = unsafe { *((pa as *const u8).add(32 * 1024) as *const [u8; 4]) };
        unsafe { rb_a.Unmap(0, None) };

        let mut pb = std::ptr::null_mut();
        unsafe { rb_b.Map(0, None, Some(&mut pb)) }.unwrap();
        let px_b = unsafe { *(pb as *const [u16; 4]) };
        unsafe { rb_b.Unmap(0, None) };

        assert_eq!(px_a1, [255, 0, 0, 255], "pass 1 rt_a read back red");
        assert_eq!(px_b, [0, 65535, 0, 65535], "pass 2 rt_b read back green over same heap offset");
        assert_eq!(px_a2, [0, 0, 255, 255], "pass 3 rt_a read back blue after re-acquiring aliased offset");
    }

    #[test]
    fn warp_shared_area_aliased_targets_roundtrip() {
        run_shared_heap_aliased_targets_roundtrip(true);
    }

    #[test]
    #[ignore]
    fn card_shared_area_aliased_targets_roundtrip() {
        run_shared_heap_aliased_targets_roundtrip(false);
    }

    /// O3b + O3d hardware/WARP contract probe with the D3D12 debug layer enabled:
    /// 1. Tier-2 `DEFAULT` shared heap holding BOTH a `Texture2D` render target AND a UAV `Buffer`
    ///    placed at offset 0 (the exact O3b `section 0` aliasing layout):
    ///    RT clear red -> readback -> park UNDEFINED -> aliased UAV buffer write & readback via
    ///    enhanced buffer barriers -> RT re-acquire (UNDEFINED -> RENDER_TARGET + DISCARD) ->
    ///    clear blue -> readback, with 0 D3D12 debug-layer errors.
    /// 2. When the adapter supports `D3D12_HEAP_TYPE_GPU_UPLOAD` (O3d on Windows 11 + ReBAR),
    ///    creates a committed `GPU_UPLOAD` + `ALLOW_UNORDERED_ACCESS` buffer, permanently maps it,
    ///    writes bytes via the WC pointer, copies via GPU to a readback buffer, and verifies exact
    ///    bytes with 0 D3D12 debug-layer errors.
    fn run_shared_heap_aliased_texture_and_buffer_roundtrip(warp: bool) {
        use windows::core::Interface;
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let _serial = crate::serial();
        let dev = crate::card::probe::device(warp);
        let iq: Option<ID3D12InfoQueue> = dev.cast().ok();
        let error_count = || -> u64 {
            let Some(q) = iq.as_ref() else { return 0 };
            let n = unsafe { q.GetNumStoredMessagesAllowedByRetrievalFilter() };
            let mut errs = 0u64;
            for i in 0..n {
                let mut len = 0usize;
                if unsafe { q.GetMessage(i, None, &mut len) }.is_ok() && len > 0 {
                    let mut buf = vec![0u8; len];
                    let msg = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
                    if unsafe { q.GetMessage(i, Some(msg), &mut len) }.is_ok() {
                        let sev = unsafe { (*msg).Severity };
                        if sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION {
                            errs += 1;
                            let text = unsafe {
                                std::ffi::CStr::from_ptr((*msg).pDescription as *const i8)
                                    .to_string_lossy()
                                    .into_owned()
                            };
                            eprintln!("D3D12 debug error ({:?}): {text}", unsafe { (*msg).ID });
                        }
                    }
                }
            }
            errs
        };
        if let Some(q) = iq.as_ref() {
            unsafe { q.ClearStoredMessages() };
        }

        let dev10: ID3D12Device10 = dev.cast().expect("ID3D12Device10 for enhanced barriers");
        let hd = D3D12_HEAP_DESC {
            SizeInBytes: 4 * PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap_opt: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&hd, &mut heap_opt) }.unwrap();
        let heap = heap_opt.unwrap();

        let rt_desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };

        // Place BOTH render-target texture and UAV buffer at offset 0 of the same tier-2 heap.
        let mut rt_opt: Option<ID3D12Resource> = None;
        let mut buf_opt: Option<ID3D12Resource> = None;
        unsafe {
            dev10.CreatePlacedResource2(&heap, 0, &rt_desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut rt_opt).unwrap();
            dev10.CreatePlacedResource2(&heap, 0, &buf_desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buf_opt).unwrap();
        }
        let (rt, buf) = (rt_opt.unwrap(), buf_opt.unwrap());

        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .unwrap();
        let rtv = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe { dev.CreateRenderTargetView(&rt, None, rtv) };

        let plain_buf = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut up_buf: Option<ID3D12Resource> = None;
        let mut rb_rt: Option<ID3D12Resource> = None;
        let mut rb_buf: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &plain_buf, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up_buf).unwrap();
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &plain_buf, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_rt).unwrap();
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &plain_buf, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_buf).unwrap();
        }
        let (up_buf, rb_rt, rb_buf) = (up_buf.unwrap(), rb_rt.unwrap(), rb_buf.unwrap());

        unsafe {
            let mut p = std::ptr::null_mut();
            up_buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)).unwrap();
            let words = std::slice::from_raw_parts_mut(p as *mut u32, PAGE / 4);
            for (i, w) in words.iter_mut().enumerate() {
                *w = 0xB03B_0000u32 ^ (i as u32);
            }
            up_buf.Unmap(0, None);
        }

        let q: ID3D12CommandQueue = unsafe {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        }
        .unwrap();
        let ca: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let cl: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca, None) }.unwrap();
        let cl7: ID3D12GraphicsCommandList7 = cl.cast().unwrap();

        let tex_barrier = |res: &ID3D12Resource, sb: D3D12_BARRIER_SYNC, sa: D3D12_BARRIER_SYNC, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS, lb: D3D12_BARRIER_LAYOUT, la: D3D12_BARRIER_LAYOUT, discard: bool| {
            let b = D3D12_TEXTURE_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                LayoutBefore: lb,
                LayoutAfter: la,
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
                Flags: if discard { D3D12_TEXTURE_BARRIER_FLAG_DISCARD } else { D3D12_TEXTURE_BARRIER_FLAG_NONE },
            };
            unsafe {
                cl7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &b },
                }]);
            }
            let mut b = b;
            unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
        };
        let buf_barrier = |res: &ID3D12Resource, sb: D3D12_BARRIER_SYNC, sa: D3D12_BARRIER_SYNC, ab: D3D12_BARRIER_ACCESS, aa: D3D12_BARRIER_ACCESS| {
            let b = D3D12_BUFFER_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Offset: 0,
                Size: u64::MAX,
            };
            unsafe {
                cl7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &b },
                }]);
            }
            let mut b = b;
            unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
        };

        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let d_rt = unsafe { rt.GetDesc() };
        unsafe { dev.GetCopyableFootprints(&d_rt, 0, 1, 0, Some(&mut fp), None, None, None) };

        // Pass 1: RT clear red, copy out to rb_rt +0, park RT -> UNDEFINED.
        tex_barrier(&rt, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET, true);
        unsafe { cl.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None) };
        tex_barrier(&rt, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE, false);
        let mut dst1 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb_rt.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let mut src1 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        unsafe {
            cl.CopyTextureRegion(&dst1, 0, 0, 0, &src1, None);
            std::mem::ManuallyDrop::drop(&mut dst1.pResource);
            std::mem::ManuallyDrop::drop(&mut src1.pResource);
        }
        tex_barrier(&rt, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_UNDEFINED, false);

        // Pass 2: Aliased UAV buffer at offset 0 of the same heap!
        buf_barrier(&buf, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST);
        unsafe { cl.CopyBufferRegion(&buf, 0, &up_buf, 0, PAGE as u64) };
        buf_barrier(&buf, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE);
        unsafe { cl.CopyBufferRegion(&rb_buf, 0, &buf, 0, PAGE as u64) };
        buf_barrier(&buf, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS);

        // Pass 3: Re-activate RT over the overwritten offset 0 with DISCARD, clear blue, read back at +32 KiB.
        tex_barrier(&rt, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_RENDER_TARGET, true);
        unsafe { cl.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], None) };
        tex_barrier(&rt, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE, false);
        let mut dst2 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rb_rt.clone())), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 32 * 1024, ..fp } } };
        let mut src2 = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::ManuallyDrop::new(Some(rt.clone())), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        unsafe {
            cl.CopyTextureRegion(&dst2, 0, 0, 0, &src2, None);
            std::mem::ManuallyDrop::drop(&mut dst2.pResource);
            std::mem::ManuallyDrop::drop(&mut src2.pResource);
        }

        // Optional Pass 4 (hardware with ReBAR): verify O3d `GPU_UPLOAD` + `ALLOW_UNORDERED_ACCESS`
        // buffer roundtrip on the same device.
        let mut rb_o3d: Option<ID3D12Resource> = None;
        let mut _o3d_buf_keep: Option<ID3D12Resource> = None;
        let gpu_upload_ok = crate::card::supports_gpu_upload(&dev);
        if gpu_upload_ok {
            let o3d_desc = D3D12_RESOURCE_DESC {
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..plain_buf
            };
            let mut o3d_buf: Option<ID3D12Resource> = None;
            unsafe {
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &o3d_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut o3d_buf,
                )
                .unwrap();
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &plain_buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_o3d,
                )
                .unwrap();
            }
            let o3d_buf = o3d_buf.unwrap();
            unsafe {
                let mut wc = std::ptr::null_mut();
                o3d_buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut wc)).unwrap();
                let words = std::slice::from_raw_parts_mut(wc as *mut u32, PAGE / 4);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = 0xD03D_0000u32 ^ (i as u32);
                }
                cl.CopyBufferRegion(rb_o3d.as_ref().unwrap(), 0, &o3d_buf, 0, PAGE as u64);
                o3d_buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
            _o3d_buf_keep = Some(o3d_buf);
        }

        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let ev: HANDLE = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        unsafe { cl.Close() }.unwrap();
        let list: ID3D12CommandList = cl.cast().unwrap();
        unsafe { q.ExecuteCommandLists(&[Some(list)]) };
        let errs_after_exec = error_count();
        assert_eq!(errs_after_exec, 0, "ExecuteCommandLists produced D3D12 debug errors");
        unsafe {
            q.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
        }

        unsafe {
            let mut prt = std::ptr::null_mut();
            rb_rt.Map(0, None, Some(&mut prt)).unwrap();
            assert_eq!(*(prt as *const [u8; 4]), [255, 0, 0, 255], "pass 1 RT red");
            assert_eq!(*((prt as *const u8).add(32 * 1024) as *const [u8; 4]), [0, 0, 255, 255], "pass 3 RT blue after buffer aliasing");
            rb_rt.Unmap(0, None);

            let mut pbuf = std::ptr::null_mut();
            rb_buf.Map(0, None, Some(&mut pbuf)).unwrap();
            let got = std::slice::from_raw_parts(pbuf as *const u32, PAGE / 4);
            assert_eq!(got[0], 0xB03B_0000, "pass 2 aliased UAV buffer word 0");
            assert_eq!(got[PAGE / 4 - 1], 0xB03B_0000 ^ ((PAGE / 4 - 1) as u32), "pass 2 aliased UAV buffer last word");
            rb_buf.Unmap(0, None);

            if let Some(rb_o3d) = rb_o3d {
                let mut po3d = std::ptr::null_mut();
                rb_o3d.Map(0, None, Some(&mut po3d)).unwrap();
                let got = std::slice::from_raw_parts(po3d as *const u32, PAGE / 4);
                assert_eq!(got[0], 0xD03D_0000, "pass 4 GPU_UPLOAD+UAV word 0");
                assert_eq!(got[PAGE / 4 - 1], 0xD03D_0000 ^ ((PAGE / 4 - 1) as u32), "pass 4 GPU_UPLOAD+UAV last word");
                rb_o3d.Unmap(0, None);
            }
        }

        assert_eq!(error_count(), 0, "shared-heap RT+buffer aliasing & GPU_UPLOAD probe produced D3D12 debug errors");
    }

    #[test]
    fn warp_shared_area_aliased_texture_and_buffer_roundtrip() {
        run_shared_heap_aliased_texture_and_buffer_roundtrip(true);
    }

    #[test]
    #[ignore]
    fn card_shared_area_aliased_texture_and_buffer_roundtrip() {
        run_shared_heap_aliased_texture_and_buffer_roundtrip(false);
    }
}

static AREA_RUNS: host::Counter = host::Counter::new("mem: placeholder-area records given one contiguous run of the pool's pages (the game's planner, patched: one memory run under one address run)");
static AREA_SCATTERED: host::Counter = host::Counter::new("mem: placeholder-area records given scattered pages (no free run long enough: the game's own pick; their views are cut in PC memory)");

/// Patch site `mem_area_pages` (`sites\mem.patches.txt`, inline-call with r13 r14 rsi rbx;
/// exe: B-01.14, X-71): the placeholder area's planner gives each record (a transient
/// resource with an address range of its own) `count` of the pool's pages, marking them in its
/// table of `total` bytes (1 = in use in this lifetime group), and writes their indices to `out`.
/// The game takes the first free page after a turning cursor, page by page, so a record's pages
/// lie scattered in the pool's one section and a view over it is cut in PC memory (row G, C21).
/// Here a record takes the shortest free run that holds it (best fit), so its address run is one
/// run of the section; with none, the game's own way (free pages in order, index 0 when none is
/// free, unmarked). The pages are the same pool's, aliased across lifetime groups as the game
/// plans, so the memory used is the console's. The cursor is not moved (it only speeds the
/// game's search).
pub(crate) unsafe extern "system" fn area_pages_picked(out: usize, table: usize, count: usize, total: usize) {
    let (out, t) = unsafe { (std::slice::from_raw_parts_mut(out as *mut u64, count), std::slice::from_raw_parts_mut(table as *mut u8, total)) };
    pick_run(out, t);
}

fn pick_run(out: &mut [u64], t: &mut [u8]) {
    let count = out.len();
    let mut best: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < t.len() {
        if t[i] != 0 {
            i += 1;
            continue;
        }
        let s = i;
        while i < t.len() && t[i] == 0 {
            i += 1;
        }
        if i - s >= count && best.is_none_or(|b| i - s < b.1) {
            best = Some((s, i - s));
            if i - s == count {
                break;
            }
        }
    }
    match best {
        Some((s, _)) => {
            AREA_RUNS.hit();
            for (k, o) in out.iter_mut().enumerate() {
                t[s + k] = 1;
                *o = (s + k) as u64;
            }
        }
        None => {
            if AREA_SCATTERED.hit() <= 8 {
                host::log!("mem: a placeholder-area record of {count} pages found no free run in {} (taking scattered pages)", t.len());
            }
            let mut j = 0;
            for o in out.iter_mut() {
                while j < t.len() && t[j] != 0 {
                    j += 1;
                }
                *o = if j < t.len() {
                    t[j] = 1;
                    j as u64
                } else {
                    0
                };
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn pick_run_for_test(out: &mut [u64], t: &mut [u8]) {
    pick_run(out, t)
}

/// Round 3m form (a), row G: `[va, va+len)` does not lie in one run of contiguous section pages
/// (the game maps the area's physical pages in an order of its own), so in PC memory it is
/// several homes: a view over it is cut to the first (C21), and its resource is split into parts.
fn scattered(va: usize, len: usize) -> bool {
    crate::state().pages.view_at(va).is_some_and(|(_, _, left)| left < len)
}

/// Round 3m form (a): a buffer the card writes, in the area kept in PC memory, over scattered
/// pages and under no registered home, gets a card home of its whole length. Every view, the
/// resource's parts and every bind over it then resolve to that one memory; a buffer in one run
/// of pages stays a window of the area (X-703: the game views small buffers past their length).
pub(crate) fn wants_card_home(flags: D3D12_RESOURCE_FLAGS, in_pc: bool, va: usize, len: usize) -> bool {
    flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 && in_pc && scattered(va, len) && !crate::homes::any_inner(va, len)
}

/// One sample (the first 8 bytes) of each mapped 64 KiB page of `[va, va+len)`.
fn samples(va: usize, len: usize) -> Vec<Option<u64>> {
    (0..len / PAGE)
        .map(|i| {
            let p = va + i * PAGE;
            crate::state().pages.view_at(p).map(|_| unsafe { std::ptr::read_volatile(p as *const u64) })
        })
        .collect()
}

/// A buffer the card writes given a card home over scattered pages: counted, and its PC bytes
/// sampled (any not zero were written before the making and are not in the card home).
// ponytail: checked at the release only; a buffer that lives to the end is never checked again.
fn card_written_made(va: usize, len: usize) {
    CARD_WRITTEN_HOMES.hit();
    let s = samples(va, len);
    if s.iter().any(|x| x.is_some_and(|x| x != 0)) && CARD_WRITTEN_BYTES_BEFORE.hit() <= 16 {
        host::log!("mem: the card-homed buffer at {va:#x} ({} KiB) has bytes in PC memory at its making", len >> 10);
    }
    CARD_WRITTEN.lock().unwrap().insert(va, s);
}

/// Whether `[va, va+len)` touches a piece on the card or a unified `gh_mirror` range
/// (a map there copies bytes in via `show_on_card`).
pub(crate) fn on_card(va: usize, len: usize) -> bool {
    if crate::gh_mirror::contains(va, len) {
        return true;
    }
    let pieces = PIECES.lock().unwrap();
    pieces.range(..va + len).next_back().is_some_and(|(&b, p)| b + p.len > va)
}

/// Card heap backing a moved placeholder-area or graphics-heap piece covering `va`:
/// `(piece_base, piece_len, heap, phase0_buf_raw)`. All moved pieces live on `D3D12_HEAP_TYPE_GPU_UPLOAD`.
pub(crate) fn piece_heap_at(va: usize) -> Option<(usize, usize, ID3D12Heap, usize)> {
    use windows::core::Interface;
    if let Some(hit) = crate::gh_mirror::heap_at(va) {
        return Some(hit);
    }
    let pieces = PIECES.lock().unwrap();
    let (&base, p) = pieces.range(..=va).next_back()?;
    (va < base + p.len).then(|| (base, p.len, p.heap.clone(), p.buffer.as_raw() as usize))
}

/// Count every map or unmap that lands under a live resource.
pub(crate) fn count(ev: &[MapEvent]) {
    let live = LIVE.lock().unwrap();
    if live.is_empty() {
        return;
    }
    for e in ev {
        let (MapEvent::Mapped { va, len, .. } | MapEvent::Unmapped { va, len }) = *e;
        if live.range(..va + len).next_back().is_some_and(|(&b, &(l, _))| b + l > va) {
            MAPS_UNDER.hit();
        }
    }
}

/// Release every placeholder piece in `[va, va+len)` (the game's unmapped pages leave the range
/// cut into pieces), cutting the pieces that reach outside it first.
fn free_range(va: usize, len: usize) {
    let end = va + len;
    let mut at = va;
    while at < end {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (piece, piece_end) = (m.AllocationBase as usize, at + m.RegionSize);
        if piece < at {
            crate::pages::split(at, piece_end - at);
        }
        if piece_end > end {
            crate::pages::split(at, end - at);
        }
        crate::card::release(at);
        at = piece_end.min(end);
    }
}

/// The graphics heap on the card: from its tables-and-constants part to its end, the span of the
/// game's one buffer (exe: X-216, X-416), on one GPU upload heap at the game's own address, so
/// that buffer is one card buffer. The parts below it hold only descriptor slots of the view table
/// (exe: X-231), which the processor writes and reads and the card never reads (gfx translates
/// them), so they stay PC memory. The tables part is the game's chunk ring (exe: X-566..X-571):
/// constants, immediate vertices and per-thread instance data the card reads, interleaved with
/// the descriptor tables the game fills from the slot records below; only our own translation
/// reads those tables back, which belongs at the game's table fill (lane C), not in a split of
/// this range. It moves at the first map into any part, once the game
/// has declared parts over the whole placeholder (its splits are its own VirtualFree calls, which
/// would fail on a card heap's mapping), or at `attach_device` if the device comes later, bytes
/// carried. Pages mapped into it afterwards are shown by copying their bytes in (`show_on_card`).
/// `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=0` is the fallback that leaves it in PC memory.
/// Homes made over the range before the move would go stale: one stops the run.
pub(crate) fn graphics_heap_mapped(at: Option<usize>) {
    if !graphics_heap_goes_to_card() && !crate::gh_mirror::on() {
        return;
    }
    if crate::card::device0().is_none() {
        return; // before the device: `attach_device` calls this again
    }
    let regions = crate::regions();
    let done = GH_DONE.lock().unwrap().clone();
    // The heap being mapped into, or (at the device) every one not yet moved.
    let heaps: Vec<crate::Region> = regions.iter().filter(|r| r.what == "graphics heap" && !done.contains(&r.base) && at.is_none_or(|a| a >= r.base && a < r.base + r.size)).cloned().collect();
    for gh in heaps {
        move_graphics_heap(&regions, &gh);
    }
}

fn move_graphics_heap(regions: &[crate::Region], gh: &crate::Region) {
    let (base, gh_hi) = (gh.base, gh.base + gh.size);
    let lo = regions.iter().find(|r| r.what == "graphics heap part (tables and constants)" && r.base >= base && r.base < gh_hi).map_or(base, |r| r.base);
    let use_mirror = crate::gh_mirror::on();
    let hi = if use_mirror || graphics_heap_cached_on_card() {
        gh_hi
    } else {
        regions.iter().find(|r| r.what == "graphics heap part (cached)" && r.base > lo && r.base < gh_hi).map_or(gh_hi, |r| r.base)
    };
    let declared: usize = regions.iter().filter(|r| r.home == crate::Home::Part && r.base >= base && r.base + r.size <= gh_hi).map(|r| r.size).sum();
    if declared != gh.size {
        if WAITING.hit() == 1 {
            host::log!("mem: the graphics heap waits for its parts: {} of {} MiB declared", declared >> 20, gh.size >> 20);
        }
        return;
    }
    if !GH_DONE.lock().unwrap().insert(base) {
        return;
    }
    let stale = crate::homes::homes_over(lo, hi - lo);
    if stale > 0 {
        host::log!("mem: {stale} homes were made over the graphics heap at {lo:#x} before its move");
        gap!("mem: homes over the graphics heap made before it moved onto the card");
        return; // it stays in PC memory (the slow form): those homes stay right
    }
    let t0 = std::time::Instant::now();
    if use_mirror {
        let cached_class = crate::class_index("graphics heap part (cached)").min(31) as u8;
        match to_gh_mirror(lo, hi - lo, cached_class) {
            Ok((vram_res, binding)) => {
                crate::set_home(lo, hi - lo, &vram_res, 0);
                crate::homes::publish_mirrored_fast_gh(lo, hi - lo, &vram_res, binding);
                GRAPHICS_HEAP_ON_CARD.hit();
                host::log!(
                    "mem: the graphics heap's unified {} MiB at {lo:#x}..{hi:#x} moved to CPU-cached MEM_WRITE_WATCH + GPU_UPLOAD VRAM mirror in {:.0} ms (zero fence, zero split truncation)",
                    (hi - lo) >> 20,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
            }
            Err(why) => {
                GRAPHICS_HEAP_REFUSED.hit();
                host::log!("mem: unified graphics heap mirror ({} MiB at {lo:#x}) fell back to PC memory: {why}", (hi - lo) >> 20);
            }
        }
        return;
    }
    match to_upload(lo, hi - lo, true) {
        Ok((heap, buffer)) => {
            PIECES.lock().unwrap().insert(lo, Piece { len: hi - lo, heap, buffer: buffer.clone() });
            crate::set_home(lo, hi - lo, &buffer, 0);
            crate::homes::publish_card_fast_gh(lo, hi - lo, &buffer);
            GRAPHICS_HEAP_ON_CARD.hit();
            host::log!(
                "mem: the graphics heap's {} MiB from its tables part at {lo:#x}..{hi:#x} moved onto a GPU upload heap at the game's address in {:.0} ms{}",
                (hi - lo) >> 20,
                t0.elapsed().as_secs_f64() * 1e3,
                if hi < gh_hi { format!(" (cached {} MiB kept in CPU-cached PC RAM)", (gh_hi - hi) >> 20) } else { String::new() },
            );
        }
        Err(why) => {
            GRAPHICS_HEAP_REFUSED.hit();
            host::log!("mem: the graphics heap's {} MiB at {lo:#x} stays in PC memory (slow form): {why}", (hi - lo) >> 20)
        }
    }
}

/// Move `[va, va + len)` of `graphics heap` onto unified CPU-cached `MEM_WRITE_WATCH` private RAM
/// paired with an unfenced `GPU_UPLOAD` ReBAR VRAM mirror and an `OpenExistingHeapFromAddress`
/// UAV fallback. Restores the placeholder and mapped pages intact on failure.
fn to_gh_mirror(
    va: usize,
    len: usize,
    cached_class: u8,
) -> Result<(ID3D12Resource, std::sync::Arc<crate::gh_mirror::MirrorBinding>), String> {
    let dev = crate::card::device0().ok_or("no device yet")?;
    if crate::card::upload_heap_type(&dev) != D3D12_HEAP_TYPE_GPU_UPLOAD {
        return Err("no GPU upload heaps on this adapter".into());
    }
    crate::watch::moving(va, len);
    crate::census::opening(va, len);
    let mut ev = Vec::new();
    let carried: Vec<(usize, usize, u64, Vec<u8>)> = {
        let mut s = crate::state();
        let c = (0..len / PAGE)
            .filter_map(|i| {
                let at = va + i * PAGE;
                let (sec, off) = s.pages.page_at(at)?;
                Some((at, sec, off, unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) }.to_vec()))
            })
            .collect();
        s.pages.unmap(va, len, &mut ev);
        c
    };
    crate::fire(ev);
    let carried_bytes: Vec<(usize, Vec<u8>)> = carried.iter().map(|(at, .., b)| (*at, b.clone())).collect();
    free_range(va, len);
    crate::state().pages.unregister_placeholder(va, len);
    match crate::gh_mirror::install_at(&dev, va, len, cached_class, &carried_bytes, false) {
        Ok((vram_res, binding)) => {
            if !carried.is_empty() {
                BYTES_CARRIED.add((carried.len() * PAGE) as u64);
            }
            crate::watch::moved(va, len);
            crate::census::remade(va, len);
            Ok((vram_res, binding))
        }
        Err(why) => {
            let back = unsafe {
                VirtualAlloc2(None, Some(va as _), len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS.0, None) as usize
            };
            if back != va {
                gap!("mem: gh_mirror fallback lost graphics heap placeholder address");
                return Err(format!("{why}; placeholder could not be restored"));
            }
            let mut ev = Vec::new();
            {
                let mut s = crate::state();
                s.pages.register_placeholder(va, len);
                for &(at, sec, off, _) in &carried {
                    s.pages.map_run(at, PAGE, sec, off, &mut ev);
                }
            }
            crate::fire(ev);
            Err(why)
        }
    }
}

/// Graphics heaps already moved (or tried), by base.
static GH_DONE: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
static WAITING: host::Counter = host::Counter::new("mem: graphics heap maps before all its parts were declared (it waits in PC memory)");
#[cfg(test)]
pub(crate) fn graphics_heap_refused() -> u64 {
    GRAPHICS_HEAP_REFUSED.get()
}

static GRAPHICS_HEAP_REFUSED: host::Counter = host::Counter::new("mem: the graphics heap's one buffer REFUSED by the card, left in PC memory (slow form)");
/// Whether the graphics heap's card-read parts go onto the card (the default) rather than stay in
/// PC memory (`VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=0`).
/// A commit of a class only the card uses. The game makes one resource over each, a depth
/// target, and the processor never writes it: its making skips the initial-data copy and keeps no
/// processor pointer (exe: read by lane B, to be validated (B-12)). Its home is that resource,
/// made on the card; the PC commit only holds the address.
pub(crate) fn card_only(what: &str) -> bool {
    what == "graphics read-write commit"
}

#[cfg(test)]
static TEST_GH_ON_CARD: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

#[cfg(test)]
pub(crate) struct GraphicsHeapModeGuard(i8);

#[cfg(test)]
impl Drop for GraphicsHeapModeGuard {
    fn drop(&mut self) {
        TEST_GH_ON_CARD.store(self.0, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
pub(crate) fn force_graphics_heap_on_card(on: bool) -> GraphicsHeapModeGuard {
    let prev = TEST_GH_ON_CARD.swap(if on { 1 } else { 0 }, std::sync::atomic::Ordering::AcqRel);
    GraphicsHeapModeGuard(prev)
}

/// Whether the graphics heap's card-read parts (`tables and constants` + `write-combined` +
/// `cached`, 174 MiB contiguous) move directly onto a `GPU_UPLOAD` heap (default `false`: keeps
/// all 185 MiB unified in CPU-cached PC memory on lock-free `FAST_GH` so the title's single
/// 174 MiB global buffer views are never split-truncated and CPU reads of `cached` stay fast;
/// set `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=1` to place all 174 MiB on `GPU_UPLOAD`, or
/// `VICTORY_MEM_GH_MIRROR=1` for the opt-in unified `MEM_WRITE_WATCH` + `GPU_UPLOAD` mirror).
pub(crate) fn graphics_heap_goes_to_card() -> bool {
    #[cfg(test)]
    {
        let ov = TEST_GH_ON_CARD.load(std::sync::atomic::Ordering::Acquire);
        if ov >= 0 {
            return ov != 0;
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD").as_deref() == Ok("1"))
}

/// Whether `graphics heap part (cached)` (100 MiB) stays unified with `tables and constants` +
/// `write-combined` when `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=1` moves the graphics heap onto
/// `GPU_UPLOAD`. Default `true`: splitting `cached` off truncates the title's 174 MiB global
/// buffer SRV/UAV at +74 MiB (`TYPED_CLAMPED`), dropping geometry and data stored in `cached`.
/// Set `VICTORY_MEM_GRAPHICS_HEAP_CACHED_ON_CARD=0` only for explicit split diagnostics.
pub(crate) fn graphics_heap_cached_on_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_GRAPHICS_HEAP_CACHED_ON_CARD").as_deref() != Ok("0"))
}

/// Whether the graphics heap at `base` has moved its card-read parts onto the card.
pub(crate) fn graphics_heap_moved(base: usize, size: usize) -> bool {
    GH_DONE.lock().unwrap().contains(&base)
        && (PIECES.lock().unwrap().range(base..base + size).next().is_some()
            || crate::gh_mirror::contains(base, size))
}

static GRAPHICS_HEAP_ON_CARD: host::Counter = host::Counter::new("mem: the graphics heap's one buffer moved onto a GPU upload heap");

/// A test stands in for the process allocating while the fence walks (`WHILE_FENCED`, tied to
/// the test's thread).
#[cfg(test)]
pub(crate) static WHILE_FENCED: Mutex<Option<(std::thread::ThreadId, Box<dyn FnOnce() + Send>)>> = Mutex::new(None);
#[cfg(test)]
fn while_fenced() {
    let mut g = WHILE_FENCED.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_some_and(|w| w.0 == std::thread::current().id()) {
        let f = g.take().unwrap().1;
        drop(g);
        f();
    }
}

fn to_upload(va: usize, len: usize, allow_when_pool_in_pc: bool) -> Result<(ID3D12Heap, ID3D12Resource), String> {
    if !allow_when_pool_in_pc && crate::card::in_pc() {
        return Err("VICTORY_MEM_POOL_IN_PC=1: no fenced card heaps".into());
    }
    let dev = crate::card::device0().ok_or("no device yet")?;
    let ty = crate::card::upload_heap_type(&dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        return Err("no GPU upload heaps on this adapter".into());
    }
    // The pages under it now: (address, section, offset), and their bytes.
    crate::watch::moving(va, len);
    crate::census::opening(va, len);
    let mut ev = Vec::new();
    let carried: Vec<(usize, usize, u64, Vec<u8>)> = {
        let mut s = crate::state();
        let c = (0..len / PAGE)
            .filter_map(|i| {
                let at = va + i * PAGE;
                let (sec, off) = s.pages.page_at(at)?;
                Some((at, sec, off, unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) }.to_vec()))
            })
            .collect();
        s.pages.unmap(va, len, &mut ev);
        c
    };
    crate::fire(ev);
    // Every other hole of its size fenced while the range is still our placeholder (the fence walks
    // the whole address space: milliseconds), then the range out of it and free, the only hole of
    // its size, for the heap. Freed only for CreateHeap and taken back before the fences go, so
    // the process's other allocations (a new thread's stack: mem's test abort, w-r3o) cannot take
    // it during the walk. A narrowing, not a closing: one made during CreateHeap itself (the
    // driver's one-time wait at the first fenced heap is 15 s on the card) still can; placement
    // before the game holds the range closes that (w-r3o).
    let fenced = crate::card::fence(len, va, len);
    #[cfg(test)]
    while_fenced();
    free_range(va, len);
    crate::state().pages.unregister_placeholder(va, len);
    let made = crate::card::make_heap(&dev, ty, len, D3D12_HEAP_FLAG_NONE);
    let release = |fenced: Vec<usize>| {
        for f in fenced {
            crate::card::release(f);
        }
    };
    match made {
        Ok((heap, res, p, _)) if p == va => {
            release(fenced);
            for (at, .., b) in &carried {
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), *at as *mut u8, PAGE) };
            }
            if !carried.is_empty() {
                BYTES_CARRIED.add((carried.len() * PAGE) as u64);
            }
            crate::watch::moved(va, len);
            crate::census::remade(va, len);
            crate::card::write_combined_range(va, len);
            let what = crate::region_at(va).map_or("write-only placeholder area", |r| r.what);
            crate::ownership::note_write_combined(va, len, crate::ownership::RangeKind::WriteCombinedPiece, what);
            Ok((heap, res))
        }
        other => {
            let why = match other {
                Ok((.., p, _)) => format!("the heap mapped at {p:#x}"),
                Err(e) => e.to_string(),
            };
            // Back to a placeholder with the same pages, the fences still up.
            let back = unsafe { VirtualAlloc2(None, Some(va as _), len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS.0, None) as usize };
            let err = unsafe { windows::Win32::Foundation::GetLastError() };
            release(fenced);
            if back != va {
                // What holds the range now (w-r3o: a new thread's stack in mem's test abort).
                let mut m = MEMORY_BASIC_INFORMATION::default();
                let held = unsafe { VirtualQuery(Some(va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
                host::log!("mem: the placeholder at {va:#x} could not be taken back ({err:?}; at its start now: state {:#x}, type {:#x}, {} KiB from {:#x}): {why}", if held { m.State.0 } else { 0 }, if held { m.Type.0 } else { 0 }, m.RegionSize >> 10, m.AllocationBase as usize);
                gap!("mem: a placeholder-area range lost its address");
                return Err(format!("{why}; the placeholder could not be taken back"));
            }
            let mut ev = Vec::new();
            {
                let mut s = crate::state();
                s.pages.register_placeholder(va, len);
                for &(at, sec, off, _) in &carried {
                    s.pages.map_run(at, PAGE, sec, off, &mut ev);
                }
            }
            crate::fire(ev);
            Err(why)
        }
    }
}

#[cfg(test)]
mod probe {
    //! Fences the address space, so it runs alone: `cargo test -p mem --lib resources::probe -- --ignored --test-threads=1 --nocapture`.
    use super::*;
    use crate::PAGE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    /// The graphics heap's one buffer onto a GPU upload heap at the game's address (switch on):
    /// a small graphics heap below 4 GiB, its parts mapped out of order, markers carried.
    #[test]
    #[ignore]
    fn warp_graphics_heap_on_card() {
        let _gh = force_graphics_heap_on_card(true);
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        crate::attach_device(&dev);
        const M: usize = 1 << 20;
        let gh = crate::virtual_alloc(0, 56 * M, 0x42000, 0x7, 0x1);
        assert!(gh != 0 && gh + 56 * M <= 1 << 32);
        for (at, len) in [(0, 8 * M), (8 * M, 8 * M), (16 * M, 24 * M)] {
            assert!(crate::pages::split(gh + at, len));
        }
        let parts = [(0, 8 * M, 0x1004), (8 * M, 8 * M, 0x8404), (16 * M, 24 * M, 0x2404), (40 * M, 16 * M, 0x2004)];
        for &(at, len, p) in &parts {
            assert_eq!(crate::virtual_alloc(gh + at, len, 0x20406000, 0x27, p), gh + at);
        }
        let mut n = (56 * M / PAGE) as u64;
        let mut pg = vec![0u64; n as usize];
        assert_eq!(unsafe { crate::allocate_physical_pages(0x280, &mut n, pg.as_mut_ptr()) }, 1);
        // A page's bytes written before it is mapped (as DirectStorage would) arrive with the map.
        unsafe { *(crate::page_bytes(pg[0]).unwrap() as *mut u64) = 0xcafe };
        // The game's order: cached, write-combined, the first part, then the tables last.
        let not_laid_out = crate::pages::NOT_LAID_OUT.get();
        let mut used = 0;
        for i in [3, 2, 0, 1] {
            let (at, len, _) = parts[i];
            let k = len / PAGE;
            assert!(crate::map_pages(gh + at, &pg[used..used + k]));
            if used == 0 {
                assert_eq!(GRAPHICS_HEAP_ON_CARD.get(), 1, "moved at the first map");
            }
            used += k;
        }
        let h = crate::home((gh + 8 * M) as u64).expect("a home");
        assert_eq!(h.contiguous, 48 * M as u64, "one contiguous card buffer covering tables + write-combined + cached");
        assert_eq!(h.pc, 0, "tables + write-combined + cached live on one GPU_UPLOAD heap when moved");
        assert_eq!(unsafe { h.resource.GetDesc() }.Width, 48 * M as u64);
        assert!(!on_card(gh, 8 * M), "the descriptor slots below it stay PC memory");
        assert!(on_card(gh + 40 * M, 16 * M), "cached stays unified with tables+wc so whole-heap views are never truncated");
        assert_eq!(crate::pages::NOT_LAID_OUT.get(), not_laid_out, "a moved heap's PC-memory parts need no layout (none refused)");
        assert_eq!(unsafe { *((gh + 40 * M + 8) as *const u64) }, 0, "a fresh page");
        assert_eq!(unsafe { *((gh + 40 * M) as *const u64) }, 0xcafe, "the first page mapped (cached part) carries its bytes");
        assert_eq!(crate::home((gh + 8 * M + 8) as u64).map(|x| x.offset), Some(8));
        // Lookup into cached hits the same contiguous card buffer on lock-free FAST_GH.
        let hl = crate::home_covering_lent((gh + 40 * M + 0x100) as u64, 256, crate::Access::Read).expect("cached lent via unified FAST_GH");
        assert_eq!((hl.offset, hl.contiguous, hl.pc), ((32 * M + 0x100) as u64, (16 * M - 0x100) as u64, 0));
        // A buffer spanning tables + write-combined + cached is NOT split across disjoint homes.
        assert!(resource_spans((gh + 8 * M) as u64, (48 * M) as u64).is_none(), "unified card buffer must not split whole-heap views");
        // 64 KiB phase aliases work on the GPU_UPLOAD graphics heap for 12-byte typed views.
        let ah = crate::aligned_home((gh + 8 * M + 0x20020) as u64, 12).expect("phase 1 alias on GPU_UPLOAD graphics heap");
        assert_eq!(ah.offset, 0x10020);
        assert_eq!(ah.offset % 12, 0);
        assert_eq!(ah.pc, 0);
    }

    #[test]
    fn graphics_heap_defaults_keep_whole_heap_contiguous() {
        let _s = crate::serial();
        if std::env::var_os("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD").is_none() {
            assert!(!graphics_heap_goes_to_card(), "graphics heap defaults to unified CPU-cached PC RAM");
        }
        if std::env::var_os("VICTORY_MEM_GRAPHICS_HEAP_CACHED_ON_CARD").is_none() {
            assert!(graphics_heap_cached_on_card(), "explicit GPU_UPLOAD graphics heap keeps cached unified (no 74 MiB split truncation)");
        }
    }

    #[test]
    #[ignore]
    fn warp_resources() {
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        crate::attach_device(&dev);
        // 32 MiB: smaller heaps are cut from memory the driver already holds (`card_small_heaps`, WARP alike).
        const BIG: usize = 32 << 20;
        let ph = crate::virtual_alloc(0, 4 * BIG, 0x20402000, 0x23, 0x2404);
        let mut n = 8u64;
        let mut p = vec![0u64; 8];
        assert_eq!(unsafe { crate::allocate_physical_pages(0x280, &mut n, p.as_mut_ptr()) }, 1);
        assert!(crate::map_pages(ph, &p));
        unsafe { *((ph + PAGE + 24) as *mut u64) = 0xcafe };

        // A small processor-written resource moves its whole piece onto the card, bytes carried.
        assert_eq!(PIECE, BIG);
        let (moved, carried) = (PIECES_MOVED.get(), BYTES_CARRIED.get());
        let t = std::time::Instant::now();
        let ResourceHome::Upload { heap, buffer, offset } = resource_made((ph + PAGE) as u64, 2 * PAGE as u64, D3D12_RESOURCE_FLAG_NONE) else { panic!("not moved") };
        println!("piece moved onto the card in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(offset, PAGE as u64);
        assert_eq!(unsafe { heap.GetDesc() }.SizeInBytes, BIG as u64);
        assert_eq!((PIECES_MOVED.get(), BYTES_CARRIED.get()), (moved + 1, carried + 8 * PAGE as u64));
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        assert_eq!(crate::home(ph as u64).map(|h| h.gpu), Some(unsafe { buffer.GetGPUVirtualAddress() }));
        assert_eq!(crate::page_at(ph), None, "the game's pages are gone from the piece");
        // A later resource in the piece is a sub-range of it: no new heap.
        assert!(matches!(resource_made((ph + 5 * PAGE) as u64, 100, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0x50000, .. }));
        assert_eq!(PIECES_MOVED.get(), moved + 1);
        drop((heap, buffer));
        // A map into it shows the page by copying its bytes in; the page's pointer is then the card copy.
        unsafe { *(crate::page_bytes(p[0]).unwrap() as *mut u64) = 0xbeef };
        assert!(crate::map_pages(ph, &p[..1]));
        assert_eq!(unsafe { *(ph as *const u64) }, 0xbeef, "the page's bytes copied onto the card");
        assert_eq!(crate::page_bytes(p[0]), Some(ph as *mut u8), "its pointer is the card copy");

        // A render target: an ordinary card heap (gfx's); a map under it is counted.
        assert!(matches!(resource_made((ph + 2 * BIG) as u64, PAGE as u64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), ResourceHome::Card));
        let before = MAPS_UNDER.get();
        assert!(crate::map_pages(ph + 2 * BIG, &p[2..3]));
        assert_eq!(MAPS_UNDER.get(), before + 1, "the map under the target");

        // Dropped: the range stays on the card, and the resource made there again gets it back.
        resource_released((ph + PAGE) as u64);
        assert!(on_card(ph, PAGE));
        assert!(matches!(resource_made((ph + PAGE) as u64, 2 * PAGE as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0x10000, .. }));
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        // A dropped target leaves no trace.
        resource_released((ph + 2 * BIG) as u64);
        assert!(!on_card(ph + 2 * BIG, PAGE));
        assert!(matches!(resource_made(0x1234_0000, PAGE as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::PcMemory));
    }
}
