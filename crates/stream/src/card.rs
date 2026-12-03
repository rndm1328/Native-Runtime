//! The card side of the pool: a range's bytes copied once into a card buffer, which then is
//! the range's home (`mem::set_home`), so every later use of its game GPU address reads the
//! card copy. The upload runs on a copy queue of our own; its fence and value go to `wait`
//! (gfx's wait before the next submit on every queue, agreed with lane C), so no list of the
//! game reads the copy before it is there and nothing on the processor waits. Upload buffers and
//! freed card buffers are kept until the copy queue has passed them.
//!
//! A texture the game describes in the window is a card texture at once (its home, so gfx's
//! views find it), reserved: a level gets card memory only when its bytes arrive, is converted
//! from the console layout then, and gives the memory back when its pages leave the GPU view.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::layout::{self, Level, Pattern};
use crate::pool::Card;
use crate::runs::Runs;

static SENT: host::Counter = host::Counter::new("stream: ranges copied to the card");
static SENT_BYTES: host::Counter = host::Counter::new("stream: bytes copied to the card");
static FREED: host::Counter = host::Counter::new("stream: card copies freed");
static FAILED: host::Counter = host::Counter::new("stream: card copies refused by Direct3D 12");
static HEAPS_BY_WORKERS: host::Counter = host::Counter::new("stream: tile heaps made by a send's worker without the wire lock (its levels needed more tiles than were free)");
static PREMADE: host::Counter = host::Counter::new("stream: card textures of a texture description made without the wire lock");
static PREMADE_UNUSED: host::Counter = host::Counter::new("stream: card textures made without the wire lock and not used (the address described otherwise meanwhile)");
static TEX_MADE: host::Counter = host::Counter::new("stream: streamed textures made on the card (reserved: memory per level)");
static TEX_WHOLE: host::Counter = host::Counter::new("stream: streamed textures made whole (arrays, or reserved refused: memory for every level at once)");
/// What reached the card for each texture address, by route: gfx's question at a black frame
/// ("was the texture behind this bound view ever filled, by which route, how many bytes").
/// Per address: (times, bytes) for each of `ROUTES`. A leaf lock: nothing is called under it.
static FILLS: std::sync::Mutex<std::collections::BTreeMap<u64, [(u32, u64); 6]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
const ROUTES: [&str; 6] = [
    "made from the game's description in the pool",
    "made as a processor-written texture",
    "levels converted from the pool",
    "XG rows copied",
    "processor maps converted",
    "XG copies found no texture of ours (their console bytes converted only if the texture is described after them)",
];
pub(crate) const MADE_POOL: usize = 0;
pub(crate) const MADE_WRITTEN: usize = 1;
const FILL_LEVELS: usize = 2;
const FILL_ROWS: usize = 3;
const FILL_MAPPED: usize = 4;
pub(crate) const XG_NO_TEXTURE: usize = 5;

enum FillOp {
    Note(u64, usize, u64),
    Drain(std::sync::mpsc::Sender<()>),
}

fn fill_tx() -> &'static std::sync::mpsc::Sender<FillOp> {
    static TX: std::sync::OnceLock<std::sync::mpsc::Sender<FillOp>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<FillOp>();
        let _ = std::thread::Builder::new().name("stream fill diag".into()).spawn(move || {
            let apply = |f: &mut std::collections::BTreeMap<u64, [(u32, u64); 6]>, va: u64, route: usize, bytes: u64| {
                let r = f.entry(va).or_default();
                if route == XG_NO_TEXTURE && r[XG_NO_TEXTURE].0 == 0 {
                    XG_FIRST.hit();
                }
                if route == MADE_WRITTEN && r[XG_NO_TEXTURE].0 > 0 && r[MADE_WRITTEN].0 == 0 {
                    XG_THEN_MADE.hit();
                }
                let e = &mut r[route];
                e.0 += 1;
                e.1 += bytes;
            };
            while let Ok(op) = rx.recv() {
                match op {
                    FillOp::Drain(ack) => {
                        let _ = ack.send(());
                    }
                    FillOp::Note(va, route, bytes) => {
                        let mut f = FILLS.lock().unwrap_or_else(|e| e.into_inner());
                        apply(&mut f, va, route, bytes);
                        let mut acks = Vec::new();
                        while let Ok(next) = rx.try_recv() {
                            match next {
                                FillOp::Drain(ack) => acks.push(ack),
                                FillOp::Note(v, rt, b) => apply(&mut f, v, rt, b),
                            }
                        }
                        drop(f);
                        for ack in acks {
                            let _ = ack.send(());
                        }
                    }
                }
            }
        });
        tx
    })
}

pub(crate) fn note_fill(va: u64, route: usize, bytes: u64) {
    let _ = fill_tx().send(FillOp::Note(va, route, bytes));
    // The ledger's fill kinds: streamed ranges, XG rows, processor maps, XG copies before any
    // texture, conversions at a written texture's view.
    if let Some(kind) = match route {
        FILL_LEVELS => Some(0),
        FILL_ROWS => Some(1),
        FILL_MAPPED => Some(2),
        XG_NO_TEXTURE => Some(3),
        MADE_WRITTEN => Some(4),
        _ => None,
    } {
        crate::ledger::arrived(va, kind, bytes);
    }
}

/// A description's fields for the texture ledger: dim, width, height, depth or slices, levels,
/// format, layout word.
pub(crate) fn desc_tuple<D: DescFields>(d: &D) -> (i32, u64, u32, u16, u16, i32, i32) {
    d.fields()
}

pub(crate) trait DescFields {
    fn fields(&self) -> (i32, u64, u32, u16, u16, i32, i32);
}

impl DescFields for D3D12_RESOURCE_DESC1 {
    fn fields(&self) -> (i32, u64, u32, u16, u16, i32, i32) {
        (self.Dimension.0, self.Width, self.Height, self.DepthOrArraySize, self.MipLevels, self.Format.0, self.Layout.0)
    }
}

impl DescFields for D3D12_RESOURCE_DESC {
    fn fields(&self) -> (i32, u64, u32, u16, u16, i32, i32) {
        (self.Dimension.0, self.Width, self.Height, self.DepthOrArraySize, self.MipLevels, self.Format.0, self.Layout.0)
    }
}

fn proof(s: &layout::Shape) -> crate::ledger::Proof {
    if s.proven() {
        crate::ledger::Proof::Verified
    } else if s.proven_as_2d() {
        crate::ledger::Proof::VerifiedAs2D
    } else {
        crate::ledger::Proof::SourceWord
    }
}

static XG_FIRST: host::Counter = host::Counter::new("xg: addresses XG copied into before any card texture of ours was there");
static XG_THEN_MADE: host::Counter = host::Counter::new("xg: of those, made at their view afterwards from the console bytes the copy wrote (the rest never reach the card)");

/// One line on the texture at game address `va` (a bound view's resource): what stream made
/// there and what it filled, by route; for an address stream never saw, the nearest one below.
pub fn fill_report(va: u64) -> String {
    let (ack_tx, ack_rx) = std::sync::mpsc::channel();
    if fill_tx().send(FillOp::Drain(ack_tx)).is_ok() {
        let _ = ack_rx.recv_timeout(std::time::Duration::from_millis(250));
    }
    let f = FILLS.lock().unwrap();
    let say = |at: u64, r: &[(u32, u64); 6]| {
        let parts: Vec<String> = r.iter().zip(ROUTES).filter(|(x, _)| x.0 > 0).map(|(x, name)| format!("{name} {} times, {} bytes", x.0, x.1)).collect();
        format!("stream: texture {at:#x}: {}", parts.join("; "))
    };
    match f.get(&va) {
        Some(r) => say(va, r),
        None => match f.range(..va).next_back() {
            Some((&at, r)) => format!("stream: texture {va:#x}: never made or filled by stream (nearest below: {})", say(at, r)),
            None => format!("stream: texture {va:#x}: never made or filled by stream"),
        },
    }
}

static LEVELS_SENT: host::Counter = host::Counter::new("stream: texture levels converted from the console layout and copied to the card");
static TILES_MAPPED: host::Counter = host::Counter::new("stream: 64 KiB card tiles given to arrived texture levels");
static QUEUED: host::Counter = host::Counter::new("stream: sends converted and copied on a stream worker, outside the pool's lock");
/// Copies a batch holds before it is submitted.
const BATCH: u32 = 64;
/// A sync copy batch is open (wire's flusher and `before_submits` flush it).
pub static BATCH_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A background texture copy batch is open (wire's flusher and `before_submits` flush it).
pub static TEX_BATCH_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A priority (actively bound / described) texture copy is in the open `q_tex` batch, so
/// `before_submits` flushes `q_tex` immediately rather than waiting for the 4 ms flusher tick.
pub static TEX_PRIORITY_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Texture NULL unmaps were queued since the last `unmap_fence` signal (wire's flusher signals it).
pub static UNMAP_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BATCHES: host::Counter = host::Counter::new("stream: copy-queue submissions (batches)");
static BATCHED: host::Counter = host::Counter::new("stream: copy jobs submitted in batches");
static TEX_BATCHES: host::Counter = host::Counter::new("stream: background texture copy-queue submissions (batches)");
static TEX_PACE_WAITS: host::Counter = host::Counter::new("stream: background texture workers paced for tex copy-queue headroom");
static TEX_PACE_US: host::Counter = host::Counter::new("stream: microseconds background texture workers waited in tex_pace (off wire lock)");

/// Per-batch auto-flush thresholds on the background texture copy queue (`q_tex`) so a single
/// streaming batch never queues hundreds of megabytes or thousands of tile updates at once,
/// without fragmenting normal streaming into tiny batches.
const TEX_BATCH_COPIES: u32 = 128;
const TEX_BATCH_TILES: u32 = 512;
const TEX_BATCH_TILE_OPS: u32 = 128;
const TEX_BATCH_BYTES: u64 = 16 << 20;

/// Maximum in-flight work allowed on `q_tex` before `convert_batch` workers pause off `wire_lock`.
/// Sized so small flusher batches never trip pacing during steady-state streaming, while
/// mega-bursts stay bounded so game queues waiting on `q_tex.fence` never stall behind deep backlogs.
/// Progress invariant: always allows work through when `in_flight` is empty so a single texture
/// larger than any cap can never deadlock.
const TEX_MAX_IN_FLIGHT_BATCHES: usize = 8;
const TEX_MAX_IN_FLIGHT_TILES: u64 = 768;
const TEX_MAX_IN_FLIGHT_TILE_OPS: u64 = 256;
const TEX_MAX_IN_FLIGHT_BYTES: u64 = 32 << 20;

/// Higher emergency caps for priority (actively view-described) texture batches so visible
/// textures never stall behind speculative background streaming arrivals on `q_tex`.
const TEX_PRIORITY_MAX_IN_FLIGHT_BATCHES: usize = 16;
const TEX_PRIORITY_MAX_IN_FLIGHT_TILES: u64 = 2048;
const TEX_PRIORITY_MAX_IN_FLIGHT_TILE_OPS: u64 = 768;
const TEX_PRIORITY_MAX_IN_FLIGHT_BYTES: u64 = 64 << 20;

fn batching() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_COPY_BATCH").map_or(true, |v| v != "0"))
}

/// Dedicated background COPY queue for texture NULL unmaps (`VICTORY_UNMAP_QUEUE=0` disables).
pub(crate) fn unmap_queue_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UNMAP_QUEUE").as_deref() != Ok("0"))
}

/// Dedicated COPY queue for background streamed texture uploads (`VICTORY_TEX_QUEUE=0` disables).
pub(crate) fn tex_queue_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TEX_QUEUE").as_deref() != Ok("0"))
}

/// Backpressure pacing on `q_tex` (`VICTORY_TEX_PACING=0` disables; requires `tex_queue_on`).
pub(crate) fn tex_pacing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tex_queue_on() && std::env::var("VICTORY_TEX_PACING").as_deref() != Ok("0"))
}

/// Background 0-VRAM reserved-shell pre-warmer (`VICTORY_SHELL_PREWARM=0` disables).
pub(crate) fn shell_prewarm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHELL_PREWARM").as_deref() != Ok("0"))
}

/// At least one reserved texture shape dropped to or below half its warm-pool target:
/// `wire`'s background pre-warmer wakes up to mint 0-VRAM shells off `wire_lock`.
pub static SHELLS_LOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PREWARM_THREAD: std::sync::OnceLock<std::thread::Thread> = std::sync::OnceLock::new();

pub(crate) fn register_prewarm_thread(thread: std::thread::Thread) {
    let _ = PREWARM_THREAD.set(thread);
}

fn wake_prewarmer() {
    SHELLS_LOW.store(true, std::sync::atomic::Ordering::Release);
    if let Some(t) = PREWARM_THREAD.get() {
        t.unpark();
    }
}

static HEAPS_INLINE: host::Counter = host::Counter::new("stream: tile heaps made inline, under the wire lock (none was made ahead)");
static HEAPS_AHEAD: host::Counter = host::Counter::new("stream: tile heaps made ahead, off the wire lock (e3)");
/// A take left the tiles low: wire's flusher makes a heap ahead.
pub static HEAPS_LOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The gauge name for figure `what` of heap kind `kind` (made once each).
fn heap_gauge(kind: &'static str, what: &'static str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<(&'static str, &'static str, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut n = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, g)) = n.iter().find(|x| x.0 == kind && x.1 == what) {
        return g;
    }
    let g: &'static str = Box::leak(format!("stream: card heaps for {kind}: {what} MB").into_boxed_str());
    n.push((kind, what, g));
    g
}

/// The gauge name for the number of heaps of kind `kind` that are `what` (made once each).
fn heap_count_gauge(kind: &'static str, what: &'static str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<(&'static str, &'static str, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut n = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, _, g)) = n.iter().find(|x| x.0 == kind && x.1 == what) {
        return g;
    }
    let g: &'static str = Box::leak(format!("stream: card heaps for {kind}: heaps {what}").into_boxed_str());
    n.push((kind, what, g));
    g
}

/// A card heap of `tiles` 64 KiB tiles, in mem's ledger as stream's.
pub fn make_heap(device: &ID3D12Device, tiles: u64, flags: D3D12_HEAP_FLAGS) -> windows::core::Result<ID3D12Heap> {
    let d = D3D12_HEAP_DESC {
        SizeInBytes: tiles * 65536,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Flags: flags,
        ..Default::default()
    };
    let mut h: Option<ID3D12Heap> = None;
    unsafe { device.CreateHeap(&d, &mut h) }.inspect_err(|e| {
        host::log!("stream: CreateHeap failed HRESULT {:#010x}, requested {} bytes, flags {:#x}", e.code().0 as u32, d.SizeInBytes, flags.0);
    })?;
    let h = h.unwrap();
    mem::ledger::heap("stream: tile heaps", &h);
    Ok(h)
}

/// The flags of the two kinds of tile heap: textures' and the window's.
pub const TEXTURE_TILES: D3D12_HEAP_FLAGS = D3D12_HEAP_FLAGS(D3D12_HEAP_FLAG_DENY_BUFFERS.0 | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES.0);
pub const WINDOW_HEAP: D3D12_HEAP_FLAGS = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;

/// A small-texture heap: 16 MiB in 4 KiB units (4× finer than 64 MiB so emptied heaps drain).
const SMALL_CHUNK: u64 = 4096;
/// Maximum size (in 64 KiB tiles) of a non-reserved streamed texture placed at 64 KiB alignment
/// inside a shared `placed_heaps` chunk (8 MiB = 128 tiles; larger falls back to committed
/// so oversized arrays/volumes free 100% immediately on drop without pinning a shared heap).
const PLACED_MAX_TILES: u64 = 128;
static SMALL_MADE: host::Counter = host::Counter::new("stream: small streamed textures placed at 4 KiB in shared heaps (no 64 KiB tile per level)");
static PLACED_MADE: host::Counter = host::Counter::new("stream: non-reserved streamed textures placed at 64 KiB in shared heaps (no CreateCommittedResource3)");
static PLACED_2D_MADE: host::Counter = host::Counter::new("stream: 2D streamed textures placed at 64 KiB in shared heaps (bypassed reserved + UpdateTileMappings)");
static PLACED_2D_REUSED: host::Counter = host::Counter::new("stream: 2D streamed textures placed in a free run of a heap already held while the card's headroom was short (no new card memory)");
static PRE_HEAP_MADE: host::Counter = host::Counter::new("stream: shared texture heaps made off wire_lock via Pre::Heap (small/placed)");
static FINISH_HEAP_OFFLOCK: host::Counter = host::Counter::new("stream: texture tile heaps made off wire_lock before convert_batch finish");
static HEAP_RACE_SAVED: host::Counter = host::Counter::new("stream: duplicate off-lock CreateHeap calls avoided by single-flight re-check");
static RETIRE_MARKS_COALESCED: host::Counter = host::Counter::new("stream: retire entries sharing a coalesced card mark");
static SLOT_RECYCLER_HIT_SYNC: host::Counter = host::Counter::new("stream: sync copy slots served from off-lock SlotRecycler");
static SLOT_RECYCLER_HIT_TEX: host::Counter = host::Counter::new("stream: tex copy slots served from off-lock SlotRecycler");
static SLOT_FALLBACK_SYNC_RESET: host::Counter = host::Counter::new("stream: SlotRecycler misses on sync queue falling back to inline Reset under wire lock");
static SLOT_FALLBACK_SYNC_CREATE: host::Counter = host::Counter::new("stream: SlotRecycler misses on sync queue falling back to inline Create under wire lock");
static SLOT_FALLBACK_TEX_RESET: host::Counter = host::Counter::new("stream: SlotRecycler misses on tex queue falling back to inline Reset under wire lock");
static SLOT_FALLBACK_TEX_CREATE: host::Counter = host::Counter::new("stream: SlotRecycler misses on tex queue falling back to inline Create under wire lock");

/// Which shared card-heap pool an off-lock `CreateHeap` serves (indexes `wire`'s single-flight
/// serializer so at most one thread per kind creates a 64 MiB heap at a time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeapKind {
    Tile = 0,
    Window = 1,
    Small = 2,
    Placed = 3,
}

fn small_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SMALL_TEXTURES").map_or(true, |v| v != "0"))
}

/// Pool non-reserved streamed textures (arrays, cubemaps, 3D volumes, non-4K small textures)
/// at 64 KiB alignment via `CreatePlacedResource2` inside 64 MiB shared heaps (`VICTORY_PLACED_TEXTURES=0` disables).
fn placed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PLACED_TEXTURES").as_deref() != Ok("0"))
}

/// `VICTORY_PLACED_2D_TILES=<n>`, when set.
fn placed_2d_override() -> Option<u64> {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| std::env::var("VICTORY_PLACED_2D_TILES").ok().and_then(|v| v.parse::<u64>().ok()))
}

/// The cap of [`placed_2d_max_tiles`] with full headroom (512 KiB).
const PLACED_2D_FULL: u64 = 8;

/// Whether a 2D texture the headroom rule turns down is still placed where a heap already held
/// has a free run for it (`VICTORY_PLACED_2D_REUSE=0`: off). The rule saves card memory by not
/// making new heaps; a free run of a held heap is card memory spent already, and the other way
/// for the texture is a reserved resource with a tile-mapping call for each of its levels and
/// one more when it goes. In a run that panned for 250 s the card's headroom sat at the rule's
/// 1.2 GiB line: placing stopped for 90 s with 720 MB free inside the held heaps, and the tile
/// mapping time went from about 0.2 s a second to 0.4-0.9.
fn placed_2d_reuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PLACED_2D_REUSE").as_deref() != Ok("0"))
}

#[cfg(test)]
thread_local! {
    /// The card's `(used, budget)` for [`placed_2d_max_tiles`] in a test.
    static TEST_CARD_INFO: std::cell::Cell<Option<Option<(u64, u64)>>> = const { std::cell::Cell::new(None) };
}

/// Maximum 64 KiB tile count for placing 2D single-slice streamed textures directly in shared
/// `placed_heaps` instead of creating reserved resources + `UpdateTileMappings` (`0` disables).
/// Explicit `VICTORY_PLACED_2D_TILES=<n>` overrides both single-mip and multi-mip textures.
/// By default, single-mip (`MipLevels <= 1`) 2D textures allow up to `8` tiles (512 KiB), and
/// multi-mip (`MipLevels > 1`) 2D textures scale cleanly with local VRAM headroom: `8` tiles
/// (512 KiB) when >= 2.5 GiB free (or in tests before the budget loop runs), `4` tiles (256 KiB)
/// when 1.2..2.5 GiB free, and `0` below 1.2 GiB or while `OVER_BUDGET` is active. Combined with
/// `MostDetailedMip` gating on placed 2D textures, this bypasses 40-60% of `CreateReservedResource2`
/// and texture `UpdateTileMappings` calls with zero extra upper-mip copy work.
fn placed_2d_max_tiles(mips: u16) -> u64 {
    if let Some(n) = placed_2d_override() {
        return n;
    }
    if mips <= 1 {
        return PLACED_2D_FULL;
    }
    #[cfg(test)]
    let info = TEST_CARD_INFO.with(|c| c.get()).unwrap_or_else(mem::residency::card_memory_info);
    #[cfg(not(test))]
    let info = mem::residency::card_memory_info();
    match info {
        Some((used, budget)) => {
            let free = budget.saturating_sub(used);
            if free >= 2_500 << 20 {
                8
            } else if free >= 1_200 << 20 {
                4
            } else {
                0
            }
        }
        None => 8,
    }
}
static EVICTED_ON_UNMAP: host::Counter = host::Counter::new("stream: streamed textures evicted when their base tile left the GPU view with 0 held ranges");
static PHANTOM_MIPS_GATED: host::Counter = host::Counter::new("stream: upper mip ranges gated by MostDetailedMip (VICTORY_MIP_GATE=0: off)");
static PHANTOM_MIPS_UNLOCKED: host::Counter = host::Counter::new("stream: gated upper mip ranges unlocked lazily by a finer view");
static RESERVED_ARRAYS_MADE: host::Counter = host::Counter::new("stream: multi-mip 2D texture arrays and cubemaps made reserved (memory per level/slice)");

/// Whether `MostDetailedMip` gates upper-mip range registration on reserved streamed textures
/// (`VICTORY_MIP_GATE=0` disables; default enabled).
#[inline]
fn mip_gate_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MIP_GATE").as_deref() != Ok("0"))
}

static STALE_JOBS: host::Counter = host::Counter::new("stream: sends dropped at their finish (the range was freed or sent again meanwhile)");
static UNKNOWN_AS_4KB_S: host::Counter = host::Counter::new("stream: streamed textures with Layout UNKNOWN read as 4KB_S (inferred from the game's texture sizes)");
static WRITTEN_MADE: host::Counter = host::Counter::new("stream: processor-written textures made on the card (outside the streaming window)");
static OVERLAPPED: host::Counter = host::Counter::new("stream: processor-written textures dropped for a newer one over their span");
static FOREIGN: host::Counter = host::Counter::new("stream: processor-written textures registered over another card texture's home");
static REWRITES: host::Counter = host::Counter::new("stream: levels of processor-written textures converted again (XG copies, processor maps)");
static MAPPED: host::Counter = host::Counter::new("stream: textures the processor maps, converted at each unmap (X-484) and, for Bink's planes, at each decode (X-480, X-582)");
static OWN_PLANES: host::Counter = host::Counter::new("stream: Bink planes that are textures of stream's own (converted from the plane's bytes, outside the lock)");
static MAPPED_FRAMES: host::Counter = host::Counter::new("stream: Bink planes converted at a decode (the set just decoded, X-581)");
static NOT_BINK: host::Counter = host::Counter::new("stream: mapped textures that are no Bink plane (converted at their unmap only: a write after the unmap does not reach the card)");
static MAPPED_GONE: host::Counter = host::Counter::new("stream: mapped textures no longer converted (their address's home is no longer theirs: released)");
static GFX_ROWS: host::Counter = host::Counter::new("stream: XG row copies into a texture gfx made itself, put straight onto its resource");
/// Whether a description at an address is of the texture already made there (card description
/// `old`, the game's size, dimension and slices `game`): a view (slots 70, 71) describes the
/// same texture with its own mips and a format of its family (typeless, X-349). Another size, a
/// format of another family (gate4y: a BC1 texture described where a BC7 one of the same size
/// was, error 28 then device removal) or more levels than were made is a new texture.
/// The tiles subresources `subs` of reserved texture `t` still need (none for one that is not
/// reserved): each standard level without memory, and each array slice's packed levels once if
/// that slice has no packed heap yet.
fn tiles_needed(t: &Tex, subs: &[u32]) -> u64 {
    if !t.reserved {
        return 0;
    }
    let mips = t.desc.MipLevels as u32;
    let std_mips = t.packed.NumStandardMips as u32;
    let mut packed_counted: Vec<u32> = Vec::new();
    subs.iter()
        .map(|&sub| {
            if sub % mips >= std_mips {
                let slice = sub / mips;
                if !t.packed_heaps.contains_key(&slice) && !packed_counted.contains(&slice) {
                    packed_counted.push(slice);
                    t.packed.NumTilesForPackedMips as u64
                } else {
                    0
                }
            } else if t.heaps.contains_key(&sub) {
                0
            } else {
                let s = t.tiling[sub as usize];
                s.WidthInTiles as u64 * s.HeightInTiles as u64 * s.DepthInTiles as u64
            }
        })
        .sum()
}

fn same_texture(old: &D3D12_RESOURCE_DESC, game: (u64, u32, i32, u16), new_game: (u64, u32, i32, u16), d: &D3D12_RESOURCE_DESC1) -> bool {
    let family = d.Format == old.Format || gfx::castable_formats(old.Format, false).contains(&d.Format);
    game == new_game && family && (d.MipLevels == 0 || d.MipLevels <= old.MipLevels)
}

/// The level m from which description `d` (game size `new_game`) is the chain of the 2D texture
/// already made there (`t`; lane I1: the game's view maker describes a partially resident
/// texture from its most-detailed resident level m: width >> m, height >> m, levels - m, at the
/// same base), when its levels are the very bytes of the texture's levels m and on (a chain
/// whose first level is in the mip tail is laid out otherwise, `layout.rs`: not the same).
fn sub_chain(t: &Tex, new_game: (u64, u32, i32, u16), d: &D3D12_RESOURCE_DESC1) -> Option<u32> {
    let (w, h, dim, slices) = t.game;
    if dim != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 || new_game.2 != dim || new_game.3 != slices {
        return None;
    }
    let family = d.Format == t.desc.Format || gfx::castable_formats(t.desc.Format, false).contains(&d.Format);
    let m = (1..t.desc.MipLevels as u32).find(|&m| (w >> m).max(1) == new_game.0 && (h >> m).max(1) == new_game.1)?;
    let n = if d.MipLevels == 0 { t.desc.MipLevels as u32 - m } else { d.MipLevels as u32 };
    if !family || n + m > t.desc.MipLevels as u32 {
        return None;
    }
    let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
    let sub = layout::Shape::of(d.Dimension.0, d.Width, d.Height, slices, n as u16, d.Format.0 as u32, layout, d.SampleDesc.Count)?;
    let same = sub.levels.iter().zip(&t.levels[m as usize..]).all(|(l, f)| (l.w, l.h, l.start, l.len, l.tail) == (f.w, f.h, f.start, f.len, f.tail));
    if !same {
        SUB_CHAIN_OTHER.hit();
    }
    same.then_some(m)
}

static SUB_CHAINS: host::Counter = host::Counter::new("stream: descriptions of the chain from a most-detailed resident level, answered by the texture already made (gfx's view starts that many levels in)");
static SUB_CHAIN_OTHER: host::Counter = host::Counter::new("stream: descriptions of a chain from a level in the mip tail (laid out otherwise: made anew)");
static REMADE: host::Counter =host::Counter::new("stream: textures made anew at an address whose texture was of another format family or fewer levels (the old one dropped)");
static EVICTED_WRITES: host::Counter = host::Counter::new("stream: processor writes to a streamed texture whose levels are all evicted (nothing converted)");
static STREAMED_WRITES: host::Counter = host::Counter::new("stream: streamed textures the processor wrote, converted again from the pool's bytes at the unmap (the files' levels and the game's writes)");
static CONVERTED_AT_MAP: host::Counter = host::Counter::new("stream: mapped textures converted at their first map (bytes written before it)");
static MAPPED_WRITES: host::Counter = host::Counter::new("stream: levels of gfx-made textures converted after a processor map wrote them (X-393)");
static TILES_FREED: host::Counter = host::Counter::new("stream: 64 KiB card tiles taken back from unmapped texture levels");

/// One submission's own objects, reused once the queue has passed its fence value.
struct Slot {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Released when the slot is reused: the upload buffer and card buffers freed meanwhile.
    held: Vec<windows::core::IUnknown>,
    value: u64,
}

/// The fields of a description `texture_premake`'s answer depends on.
type DescKey = (u64, u32, i32, u16, u16, i32, i32, i32, u32);
fn desc_key(d: &D3D12_RESOURCE_DESC1) -> DescKey {
    (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0, d.Flags.0, d.SampleDesc.Count)
}

/// The descriptions a card answered "the texture is there already" (`Pre::Nothing`), by address,
/// along with the finest `min_mip` already processed for each `DescKey`, until the texture at the
/// address changes: read without the wire lock by wire's texture uses.
#[derive(Clone, Default)]
pub(crate) struct Known(std::sync::Arc<std::sync::RwLock<BTreeMap<u64, Vec<(DescKey, u32)>>>>);

impl Known {
    /// Whether description `d` at `va` was already answered "there already" at `min_mip` or finer
    /// and the texture there has not changed since.
    pub(crate) fn has(&self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32) -> bool {
        let k = desc_key(d);
        self.0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&va)
            .is_some_and(|v| v.iter().any(|&(dk, seen_mip)| dk == k && min_mip >= seen_mip))
    }
    fn note(&self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32) {
        let mut g = self.0.write().unwrap_or_else(|e| e.into_inner());
        let v = g.entry(va).or_default();
        let k = desc_key(d);
        if let Some(entry) = v.iter_mut().find(|(dk, _)| *dk == k) {
            entry.1 = entry.1.min(min_mip);
        } else if v.len() < 16 {
            v.push((k, min_mip));
        }
    }
    /// Replace any prior cached descriptions at `va` with `[(d, min_mip)]` under a single write lock.
    fn replace(&self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32) {
        let mut g = self.0.write().unwrap_or_else(|e| e.into_inner());
        let k = desc_key(d);
        match g.get_mut(&va) {
            Some(v) => {
                v.clear();
                v.push((k, min_mip));
            }
            None => {
                g.insert(va, vec![(k, min_mip)]);
            }
        }
    }
    fn forget(&self, va: u64) {
        self.0.write().unwrap_or_else(|e| e.into_inner()).remove(&va);
    }
    /// Forget cached descriptions whose texture base lies in `lo..hi` (called when `mem`'s homes
    /// change, e.g. a release or buffer placement clears `TEXTURE_BASES`).
    pub(crate) fn forget_range(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let mut g = self.0.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = g.range(lo..hi).map(|(&k, _)| k).collect();
        for k in keys {
            g.remove(&k);
        }
    }
}

static REHOMED: host::Counter = host::Counter::new("stream: streamed textures re-registered in mem after another home cleared them");
static REHOME_SKIPPED_FOREIGN: host::Counter = host::Counter::new("stream: stale streamed textures dropped instead of overwriting a live foreign texture home at the same address");

/// Key for pooling retired reserved textures (`ID3D12Resource` virtual-address shells with 0 VRAM).
/// Normalizes `Format` to its canonical castable class (`gfx::canonical_cast_format`) so
/// `BC1_UNORM`/`BC1_SRGB`/`BC4` and `BC2`/`BC3`/`BC5`/`BC6H`/`BC7` share one pool without format
/// fragmentation while remaining 100% copy- and SRV-cast-compatible via `pCastableFormats`.
pub(crate) type ReservedKey = (u64, u32, u16, u16, i32, u32, i32);
#[inline]
fn reserved_desc(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC { Format: gfx::canonical_cast_format(d.Format), ..*d }
}
fn reserved_key(d: &D3D12_RESOURCE_DESC) -> ReservedKey {
    let f = gfx::canonical_cast_format(d.Format).0;
    (d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, f, d.SampleDesc.Count, d.Flags.0)
}
const MAX_RESERVED_POOL: usize = 12288;
/// Strict pre-warm ceiling strictly below `MAX_RESERVED_POOL` so background pre-warming never
/// collides with or thrashes against FIFO eviction of retired shells, and stops post-burst
/// over-minting tails. 0-VRAM shells cost only virtual address metadata.
const MAX_PREWARM_POOL: usize = 4096;
/// Maximum pre-warmed 0-VRAM shells held per canonical shape (proportional to historical demand).
const MAX_PREWARM_PER_SHAPE: usize = 512;
/// Shells minted per background pre-warm pass during active streaming bursts before depositing
/// into `free_reserved` so fresh shells become available quickly.
pub(crate) const PREWARM_BATCH: usize = 16;
/// Larger batch size when WDDM is uncontended (menu/idle window) so hot shapes finish warming
/// ahead of world load.
pub(crate) const PREWARM_BATCH_IDLE: usize = 32;

struct ReservedDemand {
    desc: D3D12_RESOURCE_DESC,
    seen: u32,
    seed_target: usize,
    failed: bool,
}

/// Deterministic warm-pool target per `ReservedKey` scaled proportionally to runtime observation
/// count. Every tier step satisfies `prev <= next / 2` so crossing a tier boundary automatically
/// trips `note_reserved_seen`'s `have <= target / 2` wakeup hysteresis.
fn prewarm_target(seen: u32) -> usize {
    if seen >= 2000 {
        512
    } else if seen >= 800 {
        256
    } else if seen >= 300 {
        128
    } else if seen >= 100 {
        64
    } else if seen >= 48 {
        32
    } else if seen >= 16 {
        12
    } else if seen >= 4 {
        4
    } else if seen >= 2 {
        2
    } else {
        0
    }
}

/// Count of live `PreMakeKind::Reserved` calls executing `CreateReservedResource2` right now.
/// `prewarmer()` backs off while > 0 so background minting never contends on the WDDM adapter
/// lock with game-thread or urgent streaming texture creates.
static PREMAKE_RESERVED_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PREWARM_BACKOFFS: host::Counter = host::Counter::new("stream: prewarmer backoff sleeps yielding WDDM lock to active game/UTM work");

pub(crate) fn premake_reserved_active() -> bool {
    PREMAKE_RESERVED_ACTIVE.load(std::sync::atomic::Ordering::Acquire) > 0
}

pub(crate) fn note_prewarm_backoff() {
    PREWARM_BACKOFFS.hit();
}

struct PremakeReservedGuard;
impl PremakeReservedGuard {
    fn enter() -> Self {
        PREMAKE_RESERVED_ACTIVE.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self
    }
}
impl Drop for PremakeReservedGuard {
    fn drop(&mut self) {
        PREMAKE_RESERVED_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) const RESERVED_SHELLS_FILE: &str = "reserved-shells.tsv";
const MAX_PERSISTED_SHELL_SHAPES: usize = 64;

/// Parse persisted canonical reserved shell shapes from `<cache_dir>\reserved-shells.tsv`.
pub(crate) fn read_reserved_shells(path: &std::path::Path) -> Vec<(D3D12_RESOURCE_DESC, usize)> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line in text.lines().skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() < 9 {
            continue;
        }
        let Ok(dim) = c[0].parse::<i32>() else { continue };
        let Ok(width) = c[1].parse::<u64>() else { continue };
        let Ok(height) = c[2].parse::<u32>() else { continue };
        let Ok(depth) = c[3].parse::<u16>() else { continue };
        let Ok(mips) = c[4].parse::<u16>() else { continue };
        let Ok(fmt) = c[5].parse::<i32>() else { continue };
        let Ok(samples) = c[6].parse::<u32>() else { continue };
        let Ok(flags) = c[7].parse::<i32>() else { continue };
        let Ok(target) = c[8].parse::<usize>() else { continue };
        let seen_target = c.get(9).and_then(|s| s.parse::<u32>().ok()).map_or(0, prewarm_target);
        let eff_target = target.max(seen_target).min(MAX_PREWARM_PER_SHAPE);
        if width == 0 || height == 0 || depth == 0 || mips == 0 || samples == 0 || eff_target == 0 {
            continue;
        }
        let d = reserved_desc(&D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION(dim),
            Width: width,
            Height: height,
            DepthOrArraySize: depth,
            MipLevels: mips,
            Format: DXGI_FORMAT(fmt),
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAGS(flags),
            ..Default::default()
        });
        out.push((d, eff_target));
        if out.len() >= MAX_PERSISTED_SHELL_SHAPES {
            break;
        }
    }
    out
}

/// Write the top canonical reserved shell shapes seen this run to `<cache_dir>\reserved-shells.tsv`
/// so the next run can pre-warm 0-VRAM shells during the idle menu window before world load.
pub(crate) fn write_reserved_shells_to(path: &std::path::Path, rows: &[(D3D12_RESOURCE_DESC, u32)]) -> std::io::Result<()> {
    use std::io::Write;
    let mut ranked: Vec<(D3D12_RESOURCE_DESC, u32, usize)> = rows
        .iter()
        .filter_map(|&(d, seen)| {
            let t = prewarm_target(seen);
            (t > 0).then_some((reserved_desc(&d), seen, t))
        })
        .collect();
    if ranked.is_empty() {
        return Ok(());
    }
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.Width.cmp(&a.0.Width)));
    ranked.truncate(MAX_PERSISTED_SHELL_SHAPES);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("tsv.tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    f.write_all(b"dim\twidth\theight\tdepth\tmips\tformat\tsamples\tflags\ttarget\tseen\n")?;
    for (d, seen, target) in ranked {
        writeln!(
            f,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.SampleDesc.Count, d.Flags.0, target, seen
        )?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}
const PERIODIC_MAX_TEX_ITEMS: usize = 16;
const PERIODIC_MAX_WIN_TILES: usize = 64;
const OVER_BUDGET_MAX_TEX_ITEMS: usize = 32;
const OVER_BUDGET_MAX_WIN_TILES: usize = 128;
/// Maximum wall-clock time a periodic or over-budget compaction pass may hold `wire_lock`.
const COMPACT_LOCK_BUDGET: std::time::Duration = std::time::Duration::from_micros(750);
static RESERVED_REUSED: host::Counter = host::Counter::new("stream: reserved textures reused from pool (no CreateReservedResource2)");
static RESERVED_CREATED: host::Counter = host::Counter::new("stream: reserved textures created via CreateReservedResource2 (pool miss)");
static RESERVED_PREWARMED: host::Counter = host::Counter::new("stream: reserved texture shells pre-warmed off-lock (0 VRAM)");
static COMMITTED_PREMADE: host::Counter = host::Counter::new("stream: non-reserved textures created via CreateCommittedResource3 (arrays/3D/non-reserved premade)");
static COM_DROPS_QUEUED: host::Counter = host::Counter::new("stream: COM objects queued for off-lock drop");
static COM_DROPS_OVER_1MS: host::Counter = host::Counter::new("stream: COM object drops over 1 ms (off wire lock)");
static COMPACT_SHELLS_PREMADE: host::Counter = host::Counter::new("stream: compaction scratch shells pre-created off the wire lock");
static COMPACT_SHELLS_INLINE: host::Counter = host::Counter::new("stream: compaction scratch shells created under the wire lock");
static COMPACT_SHELLS_SKIPPED: host::Counter = host::Counter::new("stream: compaction items skipped due to scratch shell pool miss (avoided inline CreateReservedResource2 under wire lock)");
static COMPACT_BUDGET_PAUSED: host::Counter = host::Counter::new("stream: compaction passes paused at wire-lock time budget");

enum DropItem {
    One(windows::core::IUnknown),
    Many(Vec<windows::core::IUnknown>),
    Sync(std::sync::mpsc::Sender<()>),
}

// SAFETY: Direct3D 12 COM objects (`ID3D12Heap`, `ID3D12Resource`, `IUnknown`) are free-threaded
// and may be released on any thread.
unsafe impl Send for DropItem {}

/// Dedicated background thread that calls `IUnknown::Release()` on retired `ID3D12Heap`s,
/// `ID3D12Resource`s, and `Slot::held` objects outside `wire_lock`.
struct Dropper {
    tx: Option<std::sync::mpsc::Sender<DropItem>>,
    pending: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Dropper {
    fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<DropItem>();
        let pending = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let p = pending.clone();
        let handle = std::thread::Builder::new()
            .name("stream com drop".into())
            .spawn(move || {
                while let Ok(item) = rx.recv() {
                    match item {
                        DropItem::One(u) => {
                            let t = std::time::Instant::now();
                            drop(u);
                            let us = t.elapsed().as_micros() as u64;
                            p.fetch_sub(1, std::sync::atomic::Ordering::Release);
                            host::meter::count("stream: microseconds dropping COM objects (off wire lock)", us, false);
                            if us >= 1000 {
                                COM_DROPS_OVER_1MS.hit();
                            }
                        }
                        DropItem::Many(v) => {
                            let n = v.len();
                            let t = std::time::Instant::now();
                            drop(v);
                            let us = t.elapsed().as_micros() as u64;
                            p.fetch_sub(n, std::sync::atomic::Ordering::Release);
                            host::meter::count("stream: microseconds dropping COM objects (off wire lock)", us, false);
                            if us >= 1000 {
                                COM_DROPS_OVER_1MS.hit();
                            }
                        }
                        DropItem::Sync(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .expect("stream com drop thread");
        Self { tx: Some(tx), pending, handle: Some(handle) }
    }

    fn send_one(&self, u: windows::core::IUnknown) {
        if let Some(tx) = &self.tx {
            self.pending.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            COM_DROPS_QUEUED.hit();
            if let Err(std::sync::mpsc::SendError(DropItem::One(u))) = tx.send(DropItem::One(u)) {
                self.pending.fetch_sub(1, std::sync::atomic::Ordering::Release);
                drop(u);
            }
        } else {
            drop(u);
        }
    }

    fn send_many(&self, v: Vec<windows::core::IUnknown>) {
        let n = v.len();
        if n == 0 {
            return;
        }
        if let Some(tx) = &self.tx {
            self.pending.fetch_add(n, std::sync::atomic::Ordering::AcqRel);
            COM_DROPS_QUEUED.add(n as u64);
            if let Err(std::sync::mpsc::SendError(DropItem::Many(v))) = tx.send(DropItem::Many(v)) {
                self.pending.fetch_sub(n, std::sync::atomic::Ordering::Release);
                drop(v);
            }
        } else {
            drop(v);
        }
    }

    fn pending(&self) -> usize {
        self.pending.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Blocks until every drop queued before this call has completed on the dropper thread.
    fn drain(&self) {
        if let Some(tx) = &self.tx {
            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
            if tx.send(DropItem::Sync(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
    }
}

// SAFETY: D3D12 command allocators and command lists may be moved across threads with external
// synchronization (a `Slot` is owned exclusively by one thread/queue at a time).
unsafe impl Send for Slot {}

/// Off-lock background copy-slot pool: resets fence-completed `Slot`s (`alloc.Reset` +
/// `list.Reset`) and proactively creates spare `Slot`s completely outside `wire_lock`, so
/// `new_slot()` and `slot_tex()` pop ready-to-record slots in O(1) without calling D3D12 under
/// `wire_lock`. Sized per queue (WS5.3) to absorb `q_sync` bursts without falling back to inline
/// `CreateCommandAllocator`/`CreateCommandList` under `wire_lock`.
const READY_SLOT_TARGET_SYNC: usize = 8;
const READY_SLOT_TARGET_TEX: usize = 4;
const READY_SLOT_CAP_SYNC: usize = 32;
const READY_SLOT_CAP_TEX: usize = 16;
const SLOT_LOW_WATER_SYNC: usize = 6;
const SLOT_LOW_WATER_TEX: usize = 4;
const SLOT_TOTAL_CAP_SYNC: usize = 64;
const SLOT_TOTAL_CAP_TEX: usize = 32;

enum SlotJob {
    Reset { tex: bool, slot: Slot },
    Create { tex: bool },
    Sync(std::sync::mpsc::Sender<()>),
}

struct SlotRecycler {
    tx: Option<std::sync::mpsc::Sender<SlotJob>>,
    ready_sync: std::sync::Arc<std::sync::Mutex<VecDeque<Slot>>>,
    ready_tex: std::sync::Arc<std::sync::Mutex<VecDeque<Slot>>>,
    pending_create_sync: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    pending_create_tex: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    handle: Option<std::thread::JoinHandle<()>>,
}

// SAFETY: All inner handles are `Send` (`ID3D12Device` is free-threaded, `Slot` is `Send`).
unsafe impl Send for SlotRecycler {}

fn create_copy_slot(device: &ID3D12Device, tex: bool) -> windows::core::Result<Slot> {
    let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
    let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)? };
    let n = COPY_LISTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    unsafe {
        let name = if tex { format!("stream tex copy {n}") } else { format!("stream copy {n}") };
        let _ = list.SetName(&windows::core::HSTRING::from(name));
    }
    Ok(Slot { alloc, list, held: Vec::new(), value: 0 })
}

impl SlotRecycler {
    fn new(device: ID3D12Device, has_tex: bool) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<SlotJob>();
        let ready_sync = std::sync::Arc::new(std::sync::Mutex::new(VecDeque::new()));
        let ready_tex = std::sync::Arc::new(std::sync::Mutex::new(VecDeque::new()));
        let pending_create_sync = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pending_create_tex = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rs = ready_sync.clone();
        let rt = ready_tex.clone();
        let pcs = pending_create_sync.clone();
        let pct = pending_create_tex.clone();
        struct DevSend(ID3D12Device);
        // SAFETY: `ID3D12Device` is free-threaded.
        unsafe impl Send for DevSend {}
        let dev = DevSend(device);
        let handle = std::thread::Builder::new()
            .name("stream slot reset".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        SlotJob::Reset { tex, mut slot } => {
                            let t = std::time::Instant::now();
                            let ok = unsafe {
                                slot.alloc.Reset().and_then(|()| slot.list.Reset(&slot.alloc, None))
                            }.is_ok();
                            host::meter::count("stream: microseconds resetting/creating copy slots (off wire lock)", t.elapsed().as_micros() as u64, false);
                            if ok {
                                slot.value = 0;
                                let (q, cap) = if tex { (&rt, READY_SLOT_CAP_TEX) } else { (&rs, READY_SLOT_CAP_SYNC) };
                                let mut g = q.lock().unwrap_or_else(|e| e.into_inner());
                                if g.len() < cap {
                                    g.push_back(slot);
                                }
                            }
                        }
                        SlotJob::Create { tex } => {
                            let t = std::time::Instant::now();
                            let made = create_copy_slot(&dev.0, tex);
                            host::meter::count("stream: microseconds resetting/creating copy slots (off wire lock)", t.elapsed().as_micros() as u64, false);
                            let pc = if tex { &pct } else { &pcs };
                            pc.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                            if let Ok(slot) = made {
                                let (q, cap) = if tex { (&rt, READY_SLOT_CAP_TEX) } else { (&rs, READY_SLOT_CAP_SYNC) };
                                let mut g = q.lock().unwrap_or_else(|e| e.into_inner());
                                if g.len() < cap {
                                    g.push_back(slot);
                                }
                            }
                        }
                        SlotJob::Sync(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .expect("stream slot reset thread");
        let sr = Self {
            tx: Some(tx),
            ready_sync,
            ready_tex,
            pending_create_sync,
            pending_create_tex,
            handle: Some(handle),
        };
        // Proactively pre-seed ready copy slots off-lock so early bursts hit the pool at once.
        for _ in 0..READY_SLOT_TARGET_SYNC {
            sr.request_create(false);
        }
        if has_tex {
            for _ in 0..READY_SLOT_TARGET_TEX {
                sr.request_create(true);
            }
        }
        sr
    }

    fn request_create(&self, tex: bool) {
        let Some(tx) = &self.tx else { return };
        let pc = if tex { &self.pending_create_tex } else { &self.pending_create_sync };
        pc.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        if tx.send(SlotJob::Create { tex }).is_err() {
            pc.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }

    fn pop_ready(&self, tex: bool) -> Option<Slot> {
        let q = if tex { &self.ready_tex } else { &self.ready_sync };
        q.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
    }

    fn recycle(&self, tex: bool, slot: Slot) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(SlotJob::Reset { tex, slot });
        }
    }

    fn ensure_depth(&self, tex: bool, in_flight: usize) {
        let (q, pc, low, total_cap) = if tex {
            (&self.ready_tex, &self.pending_create_tex, SLOT_LOW_WATER_TEX, SLOT_TOTAL_CAP_TEX)
        } else {
            (&self.ready_sync, &self.pending_create_sync, SLOT_LOW_WATER_SYNC, SLOT_TOTAL_CAP_SYNC)
        };
        let ready = q.lock().unwrap_or_else(|e| e.into_inner()).len();
        let mut pending = pc.load(std::sync::atomic::Ordering::Acquire);
        while ready + pending < low && in_flight + ready + pending < total_cap {
            self.request_create(tex);
            pending += 1;
        }
    }

    fn drain(&self) {
        if let Some(tx) = &self.tx {
            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
            if tx.send(SlotJob::Sync(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
        self.ready_sync.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.ready_tex.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Drop for SlotRecycler {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.ready_sync.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.ready_tex.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Drop for Dropper {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Work planned under `wire_lock` for a periodic compaction pass so missing scratch shells can be
/// created off-lock on the maintainer thread before `run_periodic_compact` executes.
pub(crate) struct CompactPlan {
    pub device: ID3D12Device,
    pub shells: Vec<D3D12_RESOURCE_DESC>,
    pub need_win_buf: bool,
    pub do_tex: bool,
    pub do_win: bool,
}

/// Fence watermarks across all three copy queues (`q_sync`, `q_tex`, `q_unmap`).
#[derive(Clone, Copy, Default, Debug)]
struct FenceVals {
    sync: u64,
    tex: u64,
    unmap: u64,
}

impl FenceVals {
    #[inline]
    fn passed(self, sync_done: u64, tex_done: u64, unmap_done: u64) -> bool {
        self.sync <= sync_done && self.tex <= tex_done && self.unmap <= unmap_done
    }
}

#[derive(Default)]
struct TexPacerState {
    /// Flushed batches `(val, tiles, tile_ops, bytes)` not yet observed complete on `fence`.
    in_flight: VecDeque<(u64, u64, u64, u64)>,
    cur_tiles: u64,
    cur_tile_ops: u64,
    cur_bytes: u64,
    open_tiles: u64,
    open_tile_ops: u64,
    open_bytes: u64,
}

/// Off-`wire_lock` backpressure controller for the background streamed texture queue (`q_tex`).
pub(crate) struct TexPacer {
    fence: ID3D12Fence,
    state: std::sync::Mutex<TexPacerState>,
}

// SAFETY: `ID3D12Fence` is free-threaded; `state` is mutex-protected.
unsafe impl Send for TexPacer {}
unsafe impl Sync for TexPacer {}

struct ThreadEvent(Option<windows::Win32::Foundation::HANDLE>);
impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(h) };
        }
    }
}

thread_local! {
    static PACE_EVENT: ThreadEvent = ThreadEvent(unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.ok());
}

fn wait_fence_value(fence: &ID3D12Fence, target: u64) {
    if unsafe { fence.GetCompletedValue() } >= target {
        return;
    }
    let ev = PACE_EVENT.with(|e| e.0);
    if let Some(ev) = ev {
        if unsafe { fence.SetEventOnCompletion(target, ev) }.is_ok() {
            while unsafe { fence.GetCompletedValue() } < target {
                let r = unsafe { windows::Win32::System::Threading::WaitForSingleObject(ev, 1000) };
                if r == windows::Win32::Foundation::WAIT_OBJECT_0 {
                    break;
                }
            }
            return;
        }
    }
    while unsafe { fence.GetCompletedValue() } < target {
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

impl TexPacer {
    fn new(fence: ID3D12Fence) -> Self {
        Self { fence, state: std::sync::Mutex::new(TexPacerState::default()) }
    }

    fn note_open(&self, tiles: u64, tile_ops: u64, bytes: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.open_tiles = st.open_tiles.saturating_add(tiles);
        st.open_tile_ops = st.open_tile_ops.saturating_add(tile_ops);
        st.open_bytes = st.open_bytes.saturating_add(bytes);
    }

    fn note_flushed(&self, val: u64, tiles: u64, tile_ops: u64, bytes: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.open_tiles = 0;
        st.open_tile_ops = 0;
        st.open_bytes = 0;
        self.prune_locked(&mut st);
        st.in_flight.push_back((val, tiles, tile_ops, bytes));
        st.cur_tiles = st.cur_tiles.saturating_add(tiles);
        st.cur_tile_ops = st.cur_tile_ops.saturating_add(tile_ops);
        st.cur_bytes = st.cur_bytes.saturating_add(bytes);
    }

    fn prune_locked(&self, st: &mut TexPacerState) {
        let done = unsafe { self.fence.GetCompletedValue() };
        while st.in_flight.front().is_some_and(|&(v, ..)| v <= done) {
            let (_, tiles, tile_ops, bytes) = st.in_flight.pop_front().unwrap();
            st.cur_tiles = st.cur_tiles.saturating_sub(tiles);
            st.cur_tile_ops = st.cur_tile_ops.saturating_sub(tile_ops);
            st.cur_bytes = st.cur_bytes.saturating_sub(bytes);
        }
    }

    /// Pause the calling background worker off `wire_lock` until `q_tex` has headroom below its
    /// in-flight caps. Never blocks when `in_flight` is empty (guaranteed forward progress).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn wait_for_headroom(&self, flush_open: impl Fn()) {
        self.wait_for_headroom_for(false, flush_open);
    }

    /// Priority-aware headroom check: `priority == true` (actively view-described textures) uses
    /// higher emergency caps so live views never stall behind speculative background prefetch.
    pub(crate) fn wait_for_headroom_for(&self, priority: bool, flush_open: impl Fn()) {
        let (max_batches, max_tiles, max_tile_ops, max_bytes) = if priority {
            (
                TEX_PRIORITY_MAX_IN_FLIGHT_BATCHES,
                TEX_PRIORITY_MAX_IN_FLIGHT_TILES,
                TEX_PRIORITY_MAX_IN_FLIGHT_TILE_OPS,
                TEX_PRIORITY_MAX_IN_FLIGHT_BYTES,
            )
        } else {
            (
                TEX_MAX_IN_FLIGHT_BATCHES,
                TEX_MAX_IN_FLIGHT_TILES,
                TEX_MAX_IN_FLIGHT_TILE_OPS,
                TEX_MAX_IN_FLIGHT_BYTES,
            )
        };
        loop {
            let action = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                self.prune_locked(&mut st);
                let over = st.in_flight.len() >= max_batches
                    || st.cur_tiles.saturating_add(st.open_tiles) >= max_tiles
                    || st.cur_tile_ops.saturating_add(st.open_tile_ops) >= max_tile_ops
                    || st.cur_bytes.saturating_add(st.open_bytes) >= max_bytes;
                if !over {
                    None
                } else if st.in_flight.is_empty() {
                    if st.open_tiles > 0 || st.open_bytes > 0 {
                        Some(0u64) // flush open batch first
                    } else {
                        None // progress invariant
                    }
                } else {
                    Some(st.in_flight.front().unwrap().0)
                }
            };
            match action {
                None => return,
                Some(0) => flush_open(),
                Some(target) => {
                    let t = std::time::Instant::now();
                    wait_fence_value(&self.fence, target);
                    let us = t.elapsed().as_micros() as u64;
                    TEX_PACE_WAITS.hit();
                    TEX_PACE_US.add(us);
                    host::frames::add_tex_pace_wait_us(us);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.prune_locked(&mut st);
        st.in_flight.len()
    }
}

/// Dedicated background COPY queue for streamed texture tile maps, mip uploads, and texture compaction.
struct TexQueue {
    sub: crate::submit::Submitter,
    fence: ID3D12Fence,
    value: u64,
    slots: VecDeque<Slot>,
    open: Option<Slot>,
    batched: u32,
    open_wait: bool,
    open_class: u16,
    open_tiles: u32,
    open_tile_ops: u32,
    open_bytes: u64,
    open_since: Option<std::time::Instant>,
    open_res: Vec<usize>,
    open_unknown: bool,
    tile_buf: Vec<crate::submit::Op>,
    dropped: Vec<windows::core::IUnknown>,
    retire_uploads: VecDeque<(u64, Run)>,
    waited_sync: u64,
    waited_unmap: u64,
    pacer: std::sync::Arc<TexPacer>,
}

/// Dedicated background COPY queue for texture NULL unmaps (never waited on by game queues).
struct UnmapQueue {
    sub: crate::submit::Submitter,
    fence: ID3D12Fence,
    value: u64,
    dirty: bool,
    tile_buf: Vec<crate::submit::Op>,
    waited_sync: u64,
    waited_tex: u64,
    /// Deferred cross-queue watermarks accumulated while `tile_buf` batches NULL unmaps;
    /// re-checked and emitted once right before draining `tile_buf` in `flush_unmap_signal`.
    pending_sync: u64,
    pending_tex: u64,
}

/// Retire entries produced during the current `wire_lock` hold, waiting to share a single
/// `gfx::card_mark()` minted once at `D3dCard::flush_hold_marks()` (called in `WireGuard::drop`
/// before releasing `LIVE`, and at the start of `reclaim()`).
///
/// Invariants:
/// 1. Every `mem::clear_home` / unmap runs BEFORE its retire entry is staged here, so the mark
///    taken at `flush_hold_marks()` is strictly after every home clear and unmap.
/// 2. Staged entries are not visible in `retire_*` until `flush_hold_marks()` stamps them with a
///    `CardMark`, so `reclaim()` never consumes an entry before its mark exists.
/// 3. One mark taken at or after a set of frees makes every entry wait at least as long as a
///    per-entry mark (never shorter).
#[derive(Default)]
struct HoldRetire {
    tiles: Vec<(FenceVals, bool, Run)>,
    pages: Vec<(u64, Run)>,
    small: Vec<(FenceVals, Run)>,
    placed: Vec<(FenceVals, Run)>,
    reserved: Vec<(FenceVals, ReservedKey, ID3D12Resource)>,
}

impl HoldRetire {
    #[inline]
    fn is_empty(&self) -> bool {
        self.tiles.is_empty()
            && self.pages.is_empty()
            && self.small.is_empty()
            && self.placed.is_empty()
            && self.reserved.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.tiles.len() + self.pages.len() + self.small.len() + self.placed.len() + self.reserved.len()
    }
}

pub struct D3dCard {
    /// Descriptions answered "there already" (`Known`), dropped when the texture at their
    /// address is made, made anew or dropped.
    known: Known,
    /// The sync copy queue's calls, made in order by a thread of its own outside the wire lock
    /// (first, so it ends, after the calls queued, before the lists and heaps they name go).
    sub: crate::submit::Submitter,
    /// Dedicated background queue for streamed texture uploads (`VICTORY_TEX_QUEUE=0` disables).
    tex: Option<TexQueue>,
    /// Dedicated background queue for texture NULL unmaps (`VICTORY_UNMAP_QUEUE=0` disables).
    unmap: Option<UnmapQueue>,
    /// Buffered tile ops flushed to `sub` together before any `Run`/`Signal` barrier or at the
    /// end of a wire call so the submitter can coalesce `UpdateTileMappings` calls.
    tile_buf: Vec<crate::submit::Op>,
    /// Highest cross-queue fence values already `WaitComplete`d on `q_sync`.
    sync_waited_tex: u64,
    sync_waited_unmap: u64,
    /// Highest cross-queue fence values already GPU-waited (`Op::QueueWait`) on `q_sync`.
    sync_gpu_waited_tex: u64,
    sync_gpu_waited_unmap: u64,
    /// Last instant `staging` held >= 2 chunks in flight, plus idle grace before releasing chunk #2.
    staging_last_over1: Option<std::time::Instant>,
    staging_idle_grace: std::time::Duration,
    /// Retired reserved texture shells (all tiles already mapped NULL) waiting for the copy fences
    /// and card mark before returning to `free_reserved`.
    retire_reserved: VecDeque<(FenceVals, gfx::CardMark, ReservedKey, ID3D12Resource)>,
    /// Free reserved texture shells (0 VRAM) ready for instant reuse by `ReservedKey`.
    free_reserved: HashMap<ReservedKey, Vec<ID3D12Resource>>,
    /// FIFO eviction order for `free_reserved` so one-off startup shapes never wedge the pool.
    free_reserved_order: VecDeque<ReservedKey>,
    free_reserved_count: usize,
    /// Dynamically observed reserved-texture shapes and use counts driving 0-VRAM pre-warming.
    reserved_seen: HashMap<ReservedKey, ReservedDemand>,
    /// Small textures' heaps, in 4 KiB units, and runs going back after the card's last use.
    small_tiles: Runs,
    small_heaps: Vec<Option<ID3D12Heap>>,
    /// Cached `GetResourceAllocationInfo` results for 4 KiB small-texture eligibility by
    /// `(Dimension, ReservedKey)` so 1D/2D/3D textures with matching sizes never alias.
    small_fits_cache: HashMap<(i32, ReservedKey), Option<u64>>,
    /// Small textures placed (`VICTORY_SMALL_TEXTURES`; a test of reserved levels turns it off).
    small_ok: bool,
    /// Non-reserved whole textures (arrays, cubemaps, 3D volumes) placed at 64 KiB alignment in
    /// shared 64 MiB heaps via `CreatePlacedResource2` instead of per-resource `CreateCommittedResource3`.
    placed_tiles: Runs,
    placed_heaps: Vec<Option<ID3D12Heap>>,
    placed_fits_cache: HashMap<(i32, ReservedKey), Option<u64>>,
    placed_ok: bool,
    /// Cached console texture layout shapes (`layout::Shape::of`) by shape key so churning
    /// streamed textures avoid recomputing mip tables and allocating `Vec<Level>` under `wire_lock`.
    shape_cache: HashMap<(i32, u64, u32, u16, u16, u32, u32, u32), Option<(&'static Pattern, std::sync::Arc<[Level]>, usize, u32, crate::ledger::Proof)>>,
    /// Cached `ID3D12Device::GetResourceTiling` results by `(Dimension, ReservedKey)` so repeated
    /// reserved textures avoid calling into Direct3D under `wire_lock`.
    tiling_cache: HashMap<(i32, ReservedKey), (D3D12_PACKED_MIP_INFO, Vec<D3D12_SUBRESOURCE_TILING>)>,
    /// This card's own share of MAPPED_FRAMES, NOT_BINK and MAPPED_WRITES (the counters are the
    /// process's; tests read these beside other tests' cards).
    mapped_seen: [u64; 3],
    /// This card's own share of STALE_JOBS (tests read it beside other tests' cards).
    stale_jobs: u64,
    /// This card's own share of HEAPS_INLINE (tests read it beside other tests' cards).
    #[cfg(test)]
    heaps_inline: std::sync::atomic::AtomicU64,
    retire_small: VecDeque<(FenceVals, gfx::CardMark, Run)>,
    retire_placed: VecDeque<(FenceVals, gfx::CardMark, Run)>,
    /// The batch being recorded (its value already taken: `value`), submitted by `flush_sync`.
    open: Option<Slot>,
    batched: u32,
    /// Whether any copy in `open` requires the game's queues to wait on `self.fence` once flushed.
    open_wait: bool,
    /// Diagnostic work-class bitmask and tile count accumulated in `open`.
    open_class: u16,
    open_tiles: u32,
    /// When the open batch was opened (the flusher's watch logs one left open too long).
    open_since: Option<std::time::Instant>,
    /// Resources and window tiles touched by copies in `open`; `open_unknown` forces a flush on
    /// any unmap (used for compaction or if the tracked lists hit capacity).
    open_res: Vec<usize>,
    open_win_tiles: Vec<u32>,
    open_win_parts: Vec<ID3D12Resource>,
    open_unknown: bool,
    device: ID3D12Device,
    fence: ID3D12Fence,
    /// Every queue that runs the game's lists waits for (fence, value) before its next lists.
    wait: fn(&ID3D12Fence, u64),
    value: u64,
    slots: VecDeque<Slot>,
    /// Card copies by range id: (game GPU address, length, buffer, the fence value after which
    /// it is the range's home; 0 once it is).
    copies: HashMap<u64, (u64, u64, ID3D12Resource, u64)>,
    /// Buffer copies submitted whose fence has not passed (range, value): no queue waits for
    /// them; each becomes its range's home once the copy queue has passed it (`settle`).
    pending: Vec<(u64, u64)>,
    /// Freed copies waiting for the next submission's fence.
    dropped: Vec<windows::core::IUnknown>,
    /// Bytes of the copies held (what stream has on the card), in console bytes.
    pub on_card: u64,
    /// Sends for a stream worker (`take_queued`): (range, GPU address, length, ticket). Nothing
    /// is converted or copied where the pool's lock is held; see `Job`.
    queued: Vec<(u64, u64, u64, u64)>,
    /// The latest send of each range: a job finishes only if its range was not sent again or
    /// freed since it began.
    tickets: HashMap<u64, u64>,
    ticket: u64,
    /// Streamed textures by game address, and the pool ranges over their levels.
    textures: HashMap<u64, Tex>,
    /// Streamed textures (`source.is_none()`) indexed by their 64 KiB base tile VA for O(1)
    /// eviction when that base tile leaves the GPU view (`tile_unmapped`).
    tex_by_base_tile: HashMap<u64, Vec<u64>>,
    /// Range IDs of textures evicted inside `free_levels` / `tile_unmapped`, drained by
    /// `Pool::map` / `Pool::unmap` immediately so dead ranges leave `Pool::ranges`/`by_tile`
    /// before any subsequent send in the same batch.
    evicted_pending: Vec<u64>,
    tex_ranges: HashMap<u64, TexRange>,
    /// Ranges of textures dropped since the last `take_forgotten`: wire takes them out of the
    /// pool, so no send names them again.
    forgotten: Vec<u64>,
    /// Textures the processor maps and writes (X-478, X-480), by game address.
    mapped: HashMap<u64, Mapped>,
    /// Card memory for reserved textures: tile runs from a few large heaps.
    tiles: Runs,
    /// None: given up once wholly free (`Runs::release_empty`).
    tile_heaps: Vec<Option<ID3D12Heap>>,
    /// O(1) per-chunk live 64 KiB tile counts and `(va, TexSlot)` reverse-index for `tile_heaps`,
    /// eliminating full `self.textures` scans during compaction planning and evacuation.
    tex_chunk_live: Vec<u64>,
    tex_chunk_items: Vec<HashSet<(u64, TexSlot)>>,
    /// Staging: byte runs from a few large upload buffers, mapped for good, behind a lock of
    /// their own (a stream worker takes a job's staging without the wire lock).
    staging: SharedStaging,
    /// Runs given back once the copy queues pass their values: (fences, card mark, tiles, run).
    retire: VecDeque<(FenceVals, gfx::CardMark, bool, Run)>,
    /// Staging runs given back once the sync copy queue passes a value: (value, run). Only
    /// stream's copy lists read staging, so no card mark (the game's lists) is waited for.
    retire_uploads: VecDeque<(u64, Run)>,
    /// Staging runs of uploads dropped unsubmitted.
    orphans: Orphans,
    /// The streaming GPU window as one card buffer (audit A4), once made.
    window: Option<Window>,
    /// Card memory for window tiles: tile runs from heaps that hold buffers.
    page_tiles: Runs,
    page_heaps: Vec<Option<ID3D12Heap>>,
    /// Sticky preferred `page_tiles` chunk so sequential 1-tile window arrivals coalesce into one
    /// `ID3D12Heap` instead of splitting `UpdateTileMappings` across fragmented heaps.
    last_page_chunk: Option<usize>,
    /// Shared per-card WDDM priority coordinator across `q_sync`, `q_tex`, `q_unmap`, and shell pre-warmer.
    urgent_gate: std::sync::Arc<crate::submit::UrgentGate>,
    /// Window tiles whose bytes are to be copied, for a stream worker: (tile, generation,
    /// pool page, first byte, end byte in the tile).
    page_queue: Vec<(u32, u64, u32, u64, u64)>,
    /// Window tiles' card memory given back once the copy queue passes a value and the card is
    /// past every game list recorded before (they may read the tiles).
    retire_pages: VecDeque<(u64, gfx::CardMark, Run)>,
    /// Retire entries accumulated during the current `wire_lock` hold, stamped together with one
    /// shared `gfx::CardMark` at `flush_hold_marks()`.
    hold_retire: HoldRetire,
    #[cfg(test)]
    hold_marks_minted: u64,
    #[cfg(test)]
    hold_entries_coalesced: u64,
    /// Lazy 64 MiB reserved scratch buffer for card-to-card window tile compaction (0 VRAM).
    compact_buf: Option<ID3D12Resource>,
    /// Last steady-state compaction check (`VICTORY_HEAP_COMPACT=1`).
    last_compact: Option<std::time::Instant>,
    /// Last over-budget `give_spares_with_drops` compaction that moved 0 tiles (500 ms backoff).
    last_empty_compact: Option<std::time::Instant>,
    /// Alternates periodic compaction micro-slices between texture heaps (`false`) and window
    /// heaps (`true`) when both need work so neither starves the other.
    compact_turn: bool,
    /// Guard against re-entrant `compact_heaps` when `compact_heaps` allocates a copy `slot()`.
    compacting: bool,
    /// Off-lock copy-slot recycler (resets and creates copy allocators/lists off `wire_lock`).
    slot_recycler: SlotRecycler,
    /// Dedicated background thread releasing retired COM objects off `wire_lock`.
    /// Must be last so it joins after `sub`/`tex`/`unmap` and all card resources are torn down.
    dropper: Dropper,
}

/// In tests: the debug layer said nothing against this card's calls (checked when the card
/// goes, after its queued calls are made; not while a test is already failing).
/// The card goes once all of its copy queues have run every call made for it: queues, lists and
/// allocators are not released while the card still runs them (debug layer, errors 921 and 552).
impl Drop for D3dCard {
    fn drop(&mut self) {
        let _ = self.flush();
        // Signal and drain all active copy queues (sync, tex, unmap).
        self.value += 1;
        self.signal_after(&self.fence.clone(), self.value);
        if let Some(t) = self.tex.as_mut() {
            if !t.tile_buf.is_empty() {
                t.sub.push_many(t.tile_buf.drain(..));
            }
            t.value += 1;
            t.sub.push(crate::submit::Op::Signal { fence: t.fence.clone(), value: t.value });
        }
        if let Some(u) = self.unmap.as_mut() {
            if !u.tile_buf.is_empty() {
                u.sub.push_many(u.tile_buf.drain(..));
            }
            u.value += 1;
            u.dirty = false;
            u.sub.push(crate::submit::Op::Signal { fence: u.fence.clone(), value: u.value });
        }
        wait_fence_value(&self.fence, self.value);
        if let Some(t) = self.tex.as_ref() {
            wait_fence_value(&t.fence, t.value);
        }
        if let Some(u) = self.unmap.as_ref() {
            wait_fence_value(&u.fence, u.value);
        }
        // Drain off-lock slot recycler and COM drops before checking debug-layer errors in tests.
        self.slot_recycler.drain();
        self.slots.clear();
        if let Some(t) = self.tex.as_mut() {
            t.slots.clear();
        }
        self.dropper.drain();
        #[cfg(test)]
        {
            let e = crate::testdev::errors(&self.device);
            if !std::thread::panicking() {
                assert!(e.is_empty(), "the debug layer: {e:#?}");
            }
        }
    }
}

/// A run of a `Runs`: (chunk, start, length).
type Run = (usize, u64, u64);

/// The streaming GPU window as reserved card buffers, a part at most the card's per-resource
/// size, each registered as mem's outer home over its span: every window address resolves to
/// `part + offset`, described or not. A window tile gets card memory when bytes that are no
/// texture's land in it (copied once, on the copy queue), and gives it back when its page leaves
/// the GPU view. A tile with no card memory of its own reads zeros (counted where binds resolve):
/// it is mapped to the window's one tile of zeros (`zeros`), not left unmapped.
struct Window {
    /// Each part's first window tile and tiles (parts overlap: `make_window`).
    spans: Vec<(u64, u64)>,
    parts: Vec<ID3D12Resource>,
    /// Card memory of each window tile that has some.
    runs: HashMap<u32, Run>,
    /// O(1) per-chunk reverse-index of live window tiles in `page_heaps`, eliminating full
    /// `w.runs` scans during window heap compaction planning and evacuation.
    chunk_tiles: Vec<HashSet<u32>>,
    /// Each tile's generation: a copy begun for an older one is dropped.
    gens: HashMap<u32, u64>,
    /// This window's bits of tiles with card memory (`window_filled`).
    filled: &'static Filled,
    /// The zeros every tile with no memory of its own is mapped to: a heap of `zero_run` tiles
    /// that such tiles are mapped to in runs, or of one tile every one is mapped to (None: the
    /// old form, such tiles unmapped). A reserved buffer's unmapped tile is promised to read zeros, but a
    /// program's read of one did not come back on an RX 9070 XT: the driver's own report of runs
    /// x1 and x2 (Radeon GPU Detective) has every wave of the decoration bake's mesh program
    /// standing at one scalar buffer load through a descriptor of the view table, no page fault,
    /// until Windows reset the card.
    zeros: Option<ID3D12Heap>,
    /// The tiles of `zeros`: `ZERO_RUN`, or 1 when a heap of that size was refused.
    zero_run: u32,
    /// Per-tile bitmap of tiles known to have been zero-mapped on demand or on `window_out`
    /// (all 1s when `VICTORY_WINDOW_ZERO_TILE=eager`).
    zeroed: Box<[u64]>,
}

impl Drop for Window {
    fn drop(&mut self) {
        for p in &self.parts {
            gfx::unregister_window_part(p);
        }
    }
}

impl Window {
    /// Every part holding window tile `tile`, with the tile's index in it (two in an overlap).
    fn holding(&self, tile: u32) -> Vec<(&ID3D12Resource, u32)> {
        let t = tile as u64;
        self.spans.iter().zip(&self.parts).filter(|((at, n), _)| (*at..at + n).contains(&t)).map(|((at, _), p)| (p, (t - at) as u32)).collect()
    }

    /// Window tile `tile`, held by `part` at its tile `at`, mapped to `zeros`: in runs, or to
    /// the one tile.
    fn to_zeros(&self, part: &ID3D12Resource, at: u32, tile: u32, zeros: &ID3D12Heap) -> crate::submit::Op {
        if self.zero_run > 1 {
            // (the part's first window tile: `tile - at`)
            crate::submit::Op::Zeros { res: part.clone(), at, tiles: 1, heap: zeros.clone(), run: self.zero_run, first: (tile - at) % self.zero_run }
        } else {
            crate::submit::Op::OneTile { res: part.clone(), at, tiles: 1, heap: zeros.clone(), start: 0 }
        }
    }

    #[inline]
    fn is_zeroed(&self, tile: u32) -> bool {
        self.zeroed.get(tile as usize / 64).is_some_and(|w| (w >> (tile % 64)) & 1 != 0)
    }

    #[inline]
    fn set_zeroed(&mut self, tile: u32, on: bool) {
        if let Some(w) = self.zeroed.get_mut(tile as usize / 64) {
            let b = 1u64 << (tile % 64);
            if on { *w |= b; } else { *w &= !b; }
        }
    }

    #[inline]
    fn index_add(&mut self, chunk: usize, tile: u32) {
        if self.chunk_tiles.len() <= chunk {
            self.chunk_tiles.resize_with(chunk + 1, HashSet::new);
        }
        self.chunk_tiles[chunk].insert(tile);
    }

    #[inline]
    fn index_remove(&mut self, chunk: usize, tile: u32) {
        if let Some(set) = self.chunk_tiles.get_mut(chunk) {
            set.remove(&tile);
        }
    }
}

pub(crate) static WINDOW_ZEROED: host::Counter = host::Counter::new("stream: window tiles mapped to the window's tile of zeros (at the window's creation, and when a tile's own memory goes back)");
static WINDOW_ZEROED_ON_DEMAND: host::Counter = host::Counter::new("stream: window tiles zero-mapped on demand at bind (before idle sweep reached them)");
static OPEN_FLUSH_AVOIDED: host::Counter = host::Counter::new("stream: open copy batch flushes avoided on unmap (resource/tile not in open batch)");
static DROP_EMPTY_SKIPPED: host::Counter = host::Counter::new("stream: reserved texture drops with 0 mapped tiles (skipped flush and whole-NULL)");
/// The tiles of a window's heap of zeros: 32 MiB of card memory, so that the tiles with no
/// memory of their own are mapped in runs of 512 and not one by one (`submit::zero_runs` has
/// the reason and the measurement).
const ZERO_RUN: u32 = 512;
/// On unless `VICTORY_WINDOW_ZERO_TILE=0` (a window tile with no memory of its own left unmapped, as before).
fn zero_tile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_ZERO_TILE").as_deref() != Ok("0"))
}
/// Opt-in fallback `VICTORY_WINDOW_ZERO_TILE=eager`: map all window tiles synchronously at
/// `make_window` instead of lazy on-demand + paced idle background sweep.
fn zero_tile_eager() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_ZERO_TILE").as_deref() == Ok("eager"))
}
static WINDOW_PARTS: host::Counter = host::Counter::new("stream: card buffers over the streaming window (its outer home; parts the card's per-resource size)");
static WINDOW_TILES: host::Counter = host::Counter::new("stream: window tiles given card memory (bytes that are no texture's arrived in them)");
static WINDOW_TILES_BACK: host::Counter = host::Counter::new("stream: window tiles whose card memory went back (their page left the GPU view)");
pub(crate) static WINDOW_BYTES: host::Counter = host::Counter::new("stream: bytes copied into the window buffer");
static BUFFER_BY_WINDOW: host::Counter = host::Counter::new("stream: buffer ranges answered by the window buffer (no copy of their own)");

/// Whether each window tile has card memory: one bit a tile, read by binds without a lock. One
/// per window, leaked, in a list newest first (a run makes one window; a test process several,
/// each card setting its own window's bits: one shared map let one card's tiles show in
/// another's window, which failed `the_window_is_one_card_buffer_filled_at_arrival` beside the
/// wire test's window).
pub(crate) struct Filled {
    base: u64,
    size: u64,
    bits: Box<[std::sync::atomic::AtomicU64]>,
    /// One bit a tile, set lock-free whenever a buffer bind reads a filled window tile via
    /// `window_range_all_filled` or `window_filled`, and cleared when the tile leaves GPU view
    /// or changes page. Prevents texture-description deduplication from releasing a window tile
    /// that an active buffer bind already read on the lock-free fast path.
    bound: Box<[std::sync::atomic::AtomicU64]>,
    /// Per tile: copies of arrived bytes queued for a worker and not yet recorded on the copy
    /// queue (until then no queue of the game's waits for them).
    queued: Box<[std::sync::atomic::AtomicU32]>,
    /// Per tile: lock-free generation incremented in `window_out()` so `convert_pages()` skips
    /// reclaimed/stale tiles BEFORE allocating staging, `memcpy`ing, or taking `wire_lock`.
    tile_gen: Box<[std::sync::atomic::AtomicU32]>,
    /// Per tile: `COPIES_QUEUED` sequence number of this tile's latest queued window copy, used
    /// by monotonic `BOUND_WANT_SEQ` so concurrent submissions never race on `SETTLE_ASKED`.
    tile_seq: Box<[std::sync::atomic::AtomicU64]>,
    /// Diag, per tile: why it has no card memory (pool.rs `WHY_*`).
    why: Box<[std::sync::atomic::AtomicU8]>,
    /// Per tile: a bind found it without card memory and asked for it (`WANTED`), until its
    /// state changes.
    asked: Box<[std::sync::atomic::AtomicBool]>,
    next: *const Filled,
}
// SAFETY: the bits are atomics; `next` is set once, before the node is shared, and never freed.
unsafe impl Sync for Filled {}

static FILLED: std::sync::atomic::AtomicPtr<Filled> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// A new window's bits, joined to the list.
fn new_filled(base: u64, size: u64, words: usize) -> &'static Filled {
    use std::sync::atomic::Ordering::*;
    let node: &'static mut Filled = Box::leak(Box::new(Filled {
        base,
        size,
        bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        bound: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        queued: (0..words * 64).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
        tile_gen: (0..words * 64).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
        tile_seq: (0..words * 64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        why: (0..words * 64).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
        asked: (0..words * 64).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
        next: std::ptr::null(),
    }));
    let mut head = FILLED.load(Acquire);
    loop {
        node.next = head;
        match FILLED.compare_exchange(head, node as *mut Filled, AcqRel, Acquire) {
            Ok(_) => return node,
            Err(h) => head = h,
        }
    }
}

/// The newest window holding `va`.
fn filled_at(va: u64) -> Option<&'static Filled> {
    // SAFETY: nodes are leaked and never freed.
    let mut at = unsafe { FILLED.load(std::sync::atomic::Ordering::Acquire).as_ref() };
    while let Some(f) = at {
        if va >= f.base && va < f.base + f.size {
            return Some(f);
        }
        at = unsafe { f.next.as_ref() };
    }
    None
}

fn set_filled(f: &Filled, t: u32, on: bool) {
    if let Some(a) = f.asked.get(t as usize) {
        a.store(false, std::sync::atomic::Ordering::Release);
    }
    let (Some(word), b) = (f.bits.get(t as usize / 64), 1u64 << (t % 64)) else { return };
    if on {
        word.fetch_or(b, std::sync::atomic::Ordering::Release);
    } else {
        word.fetch_and(!b, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn set_bound_tile(f: &Filled, t: u32, on: bool) {
    let (Some(word), b) = (f.bound.get(t as usize / 64), 1u64 << (t % 64)) else { return };
    if on {
        if (word.load(std::sync::atomic::Ordering::Relaxed) & b) == 0 {
            word.fetch_or(b, std::sync::atomic::Ordering::Release);
        }
    } else if (word.load(std::sync::atomic::Ordering::Relaxed) & b) != 0 {
        word.fetch_and(!b, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn is_bound_tile(f: &Filled, t: u32) -> bool {
    f.bound
        .get(t as usize / 64)
        .is_some_and(|w| (w.load(std::sync::atomic::Ordering::Acquire) >> (t % 64)) & 1 != 0)
}

/// Lock-free check whether every 64 KiB tile in `[va, va + len)` lies inside the active
/// streaming window buffer and currently has card memory (`Filled::bits` all 1). Returns `false`
/// when no window buffer exists (`VICTORY_WINDOW_BUFFER=0` or pre-device), when the span extends
/// past the window (so the slow path records `PAST_WINDOW`), or when any tile lacks card memory.
/// Because `window_bytes` increments `COPIES_QUEUED` and `f.queued[t]` before setting
/// `Filled::bits` with `Release`, any `Acquire` read that observes all bits set is guaranteed to
/// see pending copies in `settle_window_copies` before GPU submission.
pub(crate) fn window_range_all_filled(va: u64, len: u64) -> bool {
    let Some(f) = filled_at(va) else { return false };
    if len == 0 {
        return true;
    }
    let Some(end) = va.checked_add(len) else { return false };
    if end > f.base + f.size {
        return false;
    }
    let first = ((va - f.base) / crate::pool::TILE) as usize;
    let last = ((end - f.base).div_ceil(crate::pool::TILE)) as usize;
    if first >= last || last > f.bits.len() * 64 {
        return false;
    }
    let mut t = first;
    while t < last {
        let w = t / 64;
        let bit_lo = t % 64;
        let count = (last - t).min(64 - bit_lo);
        let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit_lo };
        if (f.bits[w].load(std::sync::atomic::Ordering::Acquire) & mask) != mask {
            return false;
        }
        t += count;
    }
    // Mark every bound tile so texture-description deduplication never yanks a buffer-read tile.
    let mut t = first;
    while t < last {
        let w = t / 64;
        let bit_lo = t % 64;
        let count = (last - t).min(64 - bit_lo);
        let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit_lo };
        if (f.bound[w].load(std::sync::atomic::Ordering::Relaxed) & mask) != mask {
            f.bound[w].fetch_or(mask, std::sync::atomic::Ordering::Release);
        }
        t += count;
    }
    for idx in first..last {
        if f.queued.get(idx).is_some_and(|q| q.load(std::sync::atomic::Ordering::Acquire) != 0) {
            let seq = f.tile_seq.get(idx).map_or(0, |s| s.load(std::sync::atomic::Ordering::Acquire));
            if seq > 0 {
                BOUND_WANT_SEQ.fetch_max(seq, std::sync::atomic::Ordering::AcqRel);
            }
            if settle_at_binds() {
                SETTLE_ASKED.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }
    true
}

/// Whether the window address `va` has card memory behind it (true outside every window).
pub fn window_filled(va: u64) -> bool {
    let Some(f) = filled_at(va) else { return true };
    let t = (va - f.base) / crate::pool::TILE;
    let filled = f.bits[t as usize / 64].load(std::sync::atomic::Ordering::Acquire) >> (t % 64) & 1 != 0;
    // Asked at every bind into the window (mem's homes): a tile with card memory whose arrived
    // bytes are still queued for a worker is read by the card as that memory stood before.
    if filled {
        set_bound_tile(f, t as u32, true);
        let q = f.queued.get(t as usize).map_or(0, |q| q.load(std::sync::atomic::Ordering::Acquire));
        if q != 0 {
            let seq = f.tile_seq.get(t as usize).map_or(0, |s| s.load(std::sync::atomic::Ordering::Acquire));
            if seq > 0 {
                BOUND_WANT_SEQ.fetch_max(seq, std::sync::atomic::Ordering::AcqRel);
            }
            SETTLE_ASKED.store(true, std::sync::atomic::Ordering::Release);
        }
        if q != 0 && BOUND_UNCOPIED.hit() <= 48 {
            host::log!("stream: a bind at {va:#x} (window tile {t}) while {q} copies of its arrived bytes are queued and not recorded: the card reads the tile's memory as it stood (present {})", host::meter::presents());
        }
    } else {
        let why = f.why.get(t as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed)) as usize;
        UNFILLED_WHY[why.min(UNFILLED_WHY.len() - 1)].hit();
        // Asked once per state of the tile: filled from its page (or zero-mapped on demand if
        // unbacked and not yet swept) before the next submission (`take_wanted`, wire's
        // before-submit step).
        if (fill_at_bind() || zero_tile_on()) && f.asked.get(t as usize).is_some_and(|a| !a.swap(true, std::sync::atomic::Ordering::AcqRel)) {
            WANTED.lock().unwrap_or_else(|e| e.into_inner()).push(f.base + t * crate::pool::TILE);
            WANTED_ASKED.hit();
        }
    }
    filled
}
/// Window tiles a bind found without card memory, by address, until wire fills them.
static WANTED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
static WANTED_ASKED: host::Counter = host::Counter::new("stream: window tiles a bind found with no card memory, asked for before the next submission");
/// The tiles asked for since the last call.
pub(crate) fn take_wanted() -> Vec<u64> {
    std::mem::take(&mut *WANTED.lock().unwrap_or_else(|e| e.into_inner()))
}
/// On unless `VICTORY_WINDOW_FILL_AT_BIND=0` (a bind into a window tile with no card memory reads zeros, as before).
pub(crate) fn fill_at_bind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_FILL_AT_BIND").as_deref() != Ok("0"))
}
/// Binds into window tiles with no card memory, by why the tile has none (pool.rs `WHY_*`).
static UNFILLED_WHY: [host::Counter; 6] = [
    host::Counter::new("stream: binds into a window tile with no card memory: the tile was never mapped"),
    host::Counter::new("stream: binds into a window tile with no card memory: in the GPU view, no bytes ever arrived in its page (bytes there are the processor's own writes)"),
    host::Counter::new("stream: binds into a window tile with no card memory: in the GPU view, mapped with a page bytes had arrived in before this mapping (they were not copied at the new mapping)"),
    host::Counter::new("stream: binds into a window tile with no card memory: its arrived bytes were all described textures'"),
    host::Counter::new("stream: binds into a window tile with no card memory: the tile left the GPU view"),
    host::Counter::new("stream: binds into a window tile with no card memory: the tile is mapped for the processor only"),
];
static BOUND_UNCOPIED: host::Counter = host::Counter::new("stream: binds into a window tile whose arrived bytes are queued for a worker and not yet recorded on the copy queue (no queue waits for them: the card reads the tile's memory as it stood)");
/// Window copies queued for a worker since the start, and those a worker has recorded (or found
/// stale): `settle_window_copies` waits for the second to reach what the first was.
static COPIES_QUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COPIES_RECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETTLED: host::Counter = host::Counter::new("stream: game submissions that waited for window copies queued before them to be recorded (the lists read the arrived bytes)");
static SETTLE_US: host::Counter = host::Counter::new("stream: microseconds game submissions waited for queued window copies to be recorded");

static SETTLE_CV: (std::sync::Mutex<()>, std::sync::Condvar) = (std::sync::Mutex::new(()), std::sync::Condvar::new());
static SETTLE_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Monotonic highest `COPIES_QUEUED` sequence number touched by any bound window tile or `WANTED`
/// fill, eliminating multi-queue races where one submission's `SETTLE_ASKED.swap(false)` could
/// clear another concurrent submission's settle requirement.
static BOUND_WANT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNSETTLED_AT_SUBMIT: host::Counter = host::Counter::new("stream: game submissions reaching GPU submit while a bound window copy remained unrecorded");

/// Diagnostic check called right after `before_submits()` flushes open batches.
pub(crate) fn check_settled_at_submit() {
    let want = BOUND_WANT_SEQ.load(std::sync::atomic::Ordering::Acquire);
    if want > COPIES_RECORDED.load(std::sync::atomic::Ordering::SeqCst) {
        UNSETTLED_AT_SUBMIT.hit();
    }
}

/// gfx's `before_submits`: wait for every window copy queued before now (or up to monotonic
/// `BOUND_WANT_SEQ` when `VICTORY_WINDOW_SETTLE_AT_BINDS=1`) to be recorded on the copy queue
/// before the game's lists are submitted. Uses a Condvar woken by `CopyBatchEnded::drop` (with
/// `SeqCst` ordering between `SETTLE_WAITERS` and `COPIES_RECORDED` to prevent missed wakeups).
pub fn settle_window_copies() {
    use std::sync::atomic::Ordering::{Acquire, AcqRel, Release, SeqCst};
    if !settle_on() {
        return;
    }
    let at_binds = settle_at_binds();
    let want = if at_binds {
        let bw = BOUND_WANT_SEQ.load(Acquire);
        let asked = SETTLE_ASKED.swap(false, AcqRel);
        if bw == 0 && !settle_due(asked, true) {
            SETTLES_NOT_ASKED.hit();
            return;
        }
        if bw > 0 { bw } else { COPIES_QUEUED.load(Acquire) }
    } else {
        SETTLE_ASKED.store(false, Release);
        COPIES_QUEUED.load(Acquire)
    };
    if COPIES_RECORDED.load(SeqCst) >= want {
        return;
    }
    SETTLED.hit();
    let t = std::time::Instant::now();
    let mut said = 0;
    SETTLE_WAITERS.fetch_add(1, SeqCst);
    let mut g = SETTLE_CV.0.lock().unwrap_or_else(|e| e.into_inner());
    while COPIES_RECORDED.load(SeqCst) < want {
        let (ng, _) = SETTLE_CV.1.wait_timeout(g, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner());
        g = ng;
        if t.elapsed().as_secs() > said {
            said = t.elapsed().as_secs();
            host::log!("stream: a game submission has waited {said} s for window copies to be recorded ({} of {want})", COPIES_RECORDED.load(SeqCst));
        }
    }
    drop(g);
    SETTLE_WAITERS.fetch_sub(1, SeqCst);
    let us = t.elapsed().as_micros() as u64;
    SETTLE_US.add(us);
    host::frames::add_settle_wait_us(us);
}
/// A bind read a window tile whose copy was still queued, or a tile was filled at a bind, since
/// the last settle.
static SETTLE_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SETTLES_NOT_ASKED: host::Counter = host::Counter::new("stream: game submissions that did not wait for window copies: no bind since the last wait read a tile with a copy queued (VICTORY_WINDOW_SETTLE_AT_BINDS=1)");

/// A tile was filled at a bind (wire's before-submit step): the submission waits for its copy.
pub(crate) fn settle_ask() {
    let q = COPIES_QUEUED.load(std::sync::atomic::Ordering::Acquire);
    if q > 0 {
        BOUND_WANT_SEQ.fetch_max(q, std::sync::atomic::Ordering::AcqRel);
    }
    SETTLE_ASKED.store(true, std::sync::atomic::Ordering::Release);
}

/// Whether this submission waits for the queued copies: always in the first form; with the wait
/// at binds only when one asked.
fn settle_due(asked: bool, at_binds: bool) -> bool {
    asked || !at_binds
}

fn settle_at_binds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_SETTLE_AT_BINDS").as_deref() == Ok("1"))
}

/// A worker's batch of window copies has ended, however it ended (recorded, stale, refused,
/// dropped): held by the worker for the batch's length (`wire::convert_pages`). Guarantees both
/// `COPIES_RECORDED` and every unfinished tile's `queued` counter are updated once on drop.
pub(crate) struct CopyBatchEnded {
    filled: Option<&'static Filled>,
    tiles: Vec<(u32, bool)>,
}
impl CopyBatchEnded {
    #[cfg(test)]
    pub(crate) fn new(tiles: impl IntoIterator<Item = u32>) -> Self {
        Self::new_with_filled(None, tiles)
    }
    pub(crate) fn new_with_filled(filled: Option<&'static Filled>, tiles: impl IntoIterator<Item = u32>) -> Self {
        Self { filled, tiles: tiles.into_iter().map(|t| (t, false)).collect() }
    }
    pub(crate) fn mark_tile_done(&mut self, idx: usize) {
        self.tiles[idx].1 = true;
    }
}
impl Drop for CopyBatchEnded {
    fn drop(&mut self) {
        let f = self.filled.or_else(|| unsafe { FILLED.load(std::sync::atomic::Ordering::Acquire).as_ref() });
        for &(tile, done) in &self.tiles {
            if !done {
                // Worker skipped stale tile off-lock or exited early before finish_page:
                // decrement this window's queued count for `tile`.
                if let Some(f) = f {
                    queued_change(f, tile, false);
                }
            }
        }
        COPIES_RECORDED.fetch_add(self.tiles.len() as u64, std::sync::atomic::Ordering::SeqCst);
        if SETTLE_WAITERS.load(std::sync::atomic::Ordering::SeqCst) != 0 {
            let _g = SETTLE_CV.0.lock().unwrap_or_else(|e| e.into_inner());
            SETTLE_CV.1.notify_all();
        }
    }
}

/// On unless `VICTORY_WINDOW_SETTLE=0` (submissions do not wait for queued window copies, as before).
fn settle_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_SETTLE").as_deref() != Ok("0"))
}

fn queued_change(f: &Filled, t: u32, up: bool) {
    if up {
        let seq = COPIES_QUEUED.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        if let Some(ts) = f.tile_seq.get(t as usize) {
            ts.store(seq, std::sync::atomic::Ordering::Release);
        }
        if is_bound_tile(f, t) {
            BOUND_WANT_SEQ.fetch_max(seq, std::sync::atomic::Ordering::AcqRel);
        }
    }
    if let Some(q) = f.queued.get(t as usize) {
        if up {
            q.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        } else {
            let _ = q.try_update(std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire, |v| v.checked_sub(1));
        }
    }
}

/// The window buffer is the default; `VICTORY_WINDOW_BUFFER=0` keeps a card copy per bound
/// buffer range (the earlier form, until a card run passes).
pub fn window_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WINDOW_BUFFER").map_or(true, |v| v != "0"))
}

/// Tiles in a new heap of card memory (16 MiB = 256 × 64 KiB tiles, 4× finer than 64 MiB so
/// pinned tiles strand 4× less VRAM and sparse heaps drain back to Windows), bytes in a new
/// upload buffer (64 MiB); a larger request gets a piece its own size.
/// One tile heap: 32 MiB (512 × 64 KiB tiles) to halve active heap counts and slash
/// `UpdateTileMappings` heap-change batch splits while keeping compaction responsive.
const TILE_CHUNK: u64 = 512;
const UPLOAD_CHUNK: u64 = 64 << 20;
static TILE_HEAPS: host::Counter = host::Counter::new("stream: card heaps made for streamed textures' tiles (16 MiB, more as needed)");
static SPARES_GIVEN: host::Counter = host::Counter::new("stream: bytes of wholly free card heaps released over the card's budget (the spares too)");
static COMPACT_PASSES: host::Counter = host::Counter::new("stream: heap compaction passes run (VICTORY_HEAP_COMPACT=0: off)");
static COMPACT_TEX_HEAPS: host::Counter = host::Counter::new("stream: texture tile heaps chosen for compaction");
static COMPACT_TEX_TILES: host::Counter = host::Counter::new("stream: texture 64 KiB tiles moved by heap compaction");
static COMPACT_WIN_HEAPS: host::Counter = host::Counter::new("stream: window tile heaps chosen for compaction");
static COMPACT_WIN_TILES: host::Counter = host::Counter::new("stream: window 64 KiB tiles moved by heap compaction");

fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_COMPACT").as_deref() != Ok("0"))
}
/// When mem last asked for card memory back (over Windows' budget): no heap is made ahead
/// for 2 s after.
pub static OVER_BUDGET: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
static STAGING_GIVEN_BACK: host::Counter = host::Counter::new("stream: staging chunks given back once wholly free (one spare kept)");
static GAVE_WAY: host::Counter = host::Counter::new("stream: textures of ours dropped where the game made a target, depth or shader-written texture (its memory reused)");
static HEAPS_GIVEN_UP: host::Counter = host::Counter::new("stream: card tile heaps released once wholly free (one spare kept)");
static UPLOAD_CHUNKS: host::Counter = host::Counter::new("stream: upload buffers made for staging (64 MiB, more as needed)");

/// A texture the processor maps: its resource (gfx's), the game's description, and where the
/// processor writes its console bytes (`len` of them).
struct Mapped {
    res: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    cpu: u64,
    len: usize,
    /// Counted as no Bink plane once (`NOT_BINK`).
    counted: bool,
}

/// A send's work: made with the pool's lock held (`D3dCard::begin`), filled from the range's
/// console bytes without it (`fill`, on a stream worker: the detiling, or a buffer's copy), and
/// put on the copy queue with it again (`D3dCard::finish`), unless its range was freed or sent
/// again meanwhile. No game thread waits behind a conversion.
pub struct Job {
    range: u64,
    ticket: u64,
    len: u64,
    up: Upload,
    what: What,
}

impl Job {
    /// Target texture address for grouping multi-mip uploads in `convert_batch` so all mips of
    /// one reserved texture land consecutively in the same `q_tex` batch and coalesce into one
    /// `UpdateTileMappings` call.
    pub(crate) fn tex_group_key(&self) -> u64 {
        match &self.what {
            What::Levels { va, .. } | What::Whole { va, .. } | What::Rows { va, .. } => *va,
            What::Buffer { .. } | What::Page { .. } => 0,
        }
    }
}

enum What {
    /// `heap`: a tile heap the worker made without the lock when the levels need more tiles than
    /// were free at the plan (added at the finish, before the levels get memory).
    Levels { va: u64, subs: Vec<u32>, res: ID3D12Resource, desc: D3D12_RESOURCE_DESC, pattern: &'static Pattern, levels: std::sync::Arc<[Level]>, heap: Option<(ID3D12Heap, u64)> },
    Buffer { gpu: u64, dst: ID3D12Resource },
    /// Bytes of a window tile, copied into the window buffer at the tile's place.
    Page { tile: u32, gen: u64, lo: u64 },
    /// Every subresource of a mapped texture from its console bytes (a Bink decode).
    Whole { va: u64, res: ID3D12Resource, desc: D3D12_RESOURCE_DESC, pattern: &'static Pattern, levels: std::sync::Arc<[Level]>, subs: Vec<u32>, slice: usize },
    /// One subresource's linear rows (an XG copy): no console layout on the way.
    /// `gfx_desc: Some(_)` marks a copy directly into a texture `gfx` made itself.
    Rows { va: u64, sub: u32, res: ID3D12Resource, bytes: usize, gfx_desc: Option<D3D12_RESOURCE_DESC> },
}

/// An upload buffer, mapped, and the footprints of the subresources it holds (none: a buffer's).
struct Upload {
    /// The chunk the run is in, and the run (footprint offsets are from the chunk's start).
    buf: ID3D12Resource,
    run: Run,
    at: *mut u8,
    len: usize,
    fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    /// Where the run goes if the upload is dropped unsubmitted (a job dropped anywhere): the
    /// card takes it back at its next reclaim. None once submitted.
    back: Option<Orphans>,
}

type Orphans = std::sync::Arc<std::sync::Mutex<Vec<Run>>>;

/// The staging allocator: upload chunks and the byte runs in them. Its lock is taken alone (a
/// worker making a job's staging) or inside the wire lock (reclaim, the game threads' uploads),
/// never the other way round, and only for the runs' bookkeeping: a chunk is made without it.
struct Staging {
    uploads: Runs,
    /// None: given back once wholly free (`Runs::release_empties`).
    chunks: Vec<Option<(ID3D12Resource, usize)>>,
}

// SAFETY: the chunks' mappings are addresses written by one job at a time (its run); Direct3D 12
// objects may be used from any thread.
unsafe impl Send for Staging {}

type SharedStaging = std::sync::Arc<std::sync::Mutex<Staging>>;

#[cfg(test)]
pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(std::thread::ThreadId, Box<dyn FnOnce() + Send>)>> = std::sync::Mutex::new(None);
#[cfg(test)]
pub(crate) static HOLD_PREMAKE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static AT_HELD_PREMAKE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static HOLD_STAGING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static AT_HELD_STAGING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `len` bytes of staging, from an upload chunk (made if none has room), placed at the
/// alignment texture footprints need. A new chunk (the driver's create and map, which can take
/// milliseconds) is made without the staging lock, one at a time (`MAKING`): a taker that finds
/// none free waits for the chunk being made and takes from it.
// ponytail: upload chunks are never given back (as before the split); release empty ones if the
// staging high-water mark ever matters.
fn stage(device: &ID3D12Device, staging: &SharedStaging, orphans: &Orphans, len: u64, mut fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, rows: Vec<u32>) -> windows::core::Result<Upload> {
    // A test stands in for a driver that blocks while staging is made, on stream's workers only.
    #[cfg(test)]
    if HOLD_STAGING.load(std::sync::atomic::Ordering::Acquire) && std::thread::current().name().is_some_and(|n| n.starts_with("stream worker") || n.starts_with("stream urgent")) {
        AT_HELD_STAGING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        while HOLD_STAGING.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        AT_HELD_STAGING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
    static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let n = len.max(1);
    let align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;
    let mut making = None;
    loop {
        let size = {
            let mut s = staging.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((c, start)) = s.uploads.take(n, align) {
                let (buf, p) = s.chunks[c].clone().expect("a run's chunk is held while the run is");
                drop(s);
                for fp in &mut fps {
                    fp.Offset += start;
                }
                return Ok(Upload { buf, run: (c, start, n), at: (p + start as usize) as *mut u8, len: len as usize, fps, rows, back: Some(orphans.clone()) });
            }
            s.uploads.chunk_for(n)
        };
        // None free: the maker's turn first, then a look again (the chunk another taker was
        // making may hold this run).
        if making.is_none() {
            making = Some(MAKING.lock().unwrap_or_else(|e| e.into_inner()));
            continue;
        }
        let buf = buffer(device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut p = std::ptr::null_mut();
        unsafe { buf.Map(0, None, Some(&mut p))? };
        UPLOAD_CHUNKS.hit();
        // A test stands in for what may happen while the chunk is made: a run coming back.
        #[cfg(test)]
        {
            let mut w = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
            if w.as_ref().is_some_and(|x| x.0 == std::thread::current().id()) {
                let f = w.take().unwrap().1;
                drop(w);
                f();
            }
        }
        let mut s = staging.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks.push(Some((buf.clone(), p as usize)));
        let c = s.uploads.add(size);
        debug_assert_eq!(c + 1, s.chunks.len(), "a chunk's run index is its place in the chunks");
        // Taken in the same hold: a reclaim between would find the new chunk wholly free and give
        // it back. (orchestrator, run 23: the run may come from ANOTHER chunk, one whose run came
        // back while this chunk was being made: `take` gives the first that fits. It is as good;
        // the new chunk then stays free for the next taker or goes back at a reclaim.)
        let _ = c;
        let (c, start) = s.uploads.take(n, align).expect("a new chunk holds the run");
        let (buf, p) = s.chunks[c].clone().expect("a run's chunk is held while the run is");
        drop(s);
        for fp in &mut fps {
            fp.Offset += start;
        }
        return Ok(Upload { buf, run: (c, start, n), at: (p + start as usize) as *mut u8, len: len as usize, fps, rows, back: Some(orphans.clone()) });
    }
}

/// A committed card texture, castable to every format of its size class (the console views a
/// texture in any format of the same size: gfx::castable_formats).
fn make_committed(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let cast = gfx::castable_formats(desc.Format, desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0);
    let d1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension, Alignment: desc.Alignment, Width: desc.Width, Height: desc.Height, DepthOrArraySize: desc.DepthOrArraySize, MipLevels: desc.MipLevels,
        Format: desc.Format, SampleDesc: desc.SampleDesc, Layout: desc.Layout, Flags: desc.Flags, ..Default::default()
    };
    let dev: ID3D12Device10 = device.cast()?;
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &d1, D3D12_BARRIER_LAYOUT_COMMON, None, None, (!cast.is_empty()).then_some(&cast[..]), &mut r)? };
    let r = r.unwrap();
    Ok(r)
}

pub(crate) fn make_reserved(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<ID3D12Resource> {
    let rd = reserved_desc(desc);
    let d = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..rd };
    let cast = gfx::castable_formats(rd.Format, rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0);
    let dev: ID3D12Device12 = device.cast()?;
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateReservedResource2(&d, D3D12_BARRIER_LAYOUT_COMMON, None, None, (!cast.is_empty()).then_some(&cast[..]), &mut r) }
        .inspect_err(|e| host::log!("stream: CreateReservedResource2 failed HRESULT {:#010x}, requested {}x{}x{} texture, {} mips, format {}", e.code().0 as u32, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0))?;
    Ok(r.unwrap())
}

pub(crate) fn make_compact_buf(device: &ID3D12Device) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TILE_CHUNK * crate::pool::TILE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)? };
    Ok(r.unwrap())
}

/// The card's description of a game texture description (stream's textures: no flags, the
/// layout the card chooses, every level when the game gives 0).
fn card_desc(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    let (w, h) = (d.Width as usize, d.Height as usize);
    let mips = if d.MipLevels == 0 { w.max(h).max(1).ilog2() + 1 } else { d.MipLevels as u32 };
    D3D12_RESOURCE_DESC {
        Dimension: d.Dimension,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize.max(1),
        MipLevels: mips as u16,
        Format: d.Format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: d.SampleDesc.Count.max(1), Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    }
}

/// What a texture description needs (`D3dCard::texture_premake`).
pub enum Pre {
    /// Nothing: the texture is there.
    Nothing,
    /// All of it under the lock (a target the game makes; a pooled reserved shell; a small or
    /// 64 KiB placed texture whose shared heap already has a free run).
    Here,
    /// A shared 64 MiB `TEXTURE_TILES` heap (`small_heaps` or `placed_heaps`) must be created
    /// off `wire_lock` before placing the texture under `wire_lock`.
    Heap(PreHeap),
    /// A card texture to make without the lock first.
    Make(PreMake),
}

/// Shared texture heap creation plan executed off `wire_lock` before placing a small or 64 KiB
/// non-reserved texture under `wire_lock`.
pub struct PreHeap {
    device: ID3D12Device,
    tiles: u64,
    /// Required contiguous units (`4 KiB` when `!placed`, `64 KiB` tiles when `placed`) for
    /// single-flight re-check after acquiring `HEAP_MAKING`.
    need: u64,
    placed: bool,
}

// SAFETY: Direct3D 12 devices are free-threaded.
unsafe impl Send for PreHeap {}

impl PreHeap {
    pub(crate) fn kind(&self) -> HeapKind {
        if self.placed { HeapKind::Placed } else { HeapKind::Small }
    }

    pub(crate) fn is_placed(&self) -> bool {
        self.placed
    }

    /// Re-check under `wire_lock` (after acquiring `HEAP_MAKING`) whether another thread already
    /// installed a heap that satisfies `self.need`. Returns `None` if no new heap is needed.
    pub(crate) fn recheck_needed(&self, card: &D3dCard) -> Option<(ID3D12Device, u64)> {
        if self.placed {
            card.placed_heap_needed_for(self.need)
        } else {
            card.small_heap_needed_for(self.need)
        }
    }

    /// Allocate the 64 MiB `TEXTURE_TILES` heap off `wire_lock`.
    pub fn make(self) -> Option<(ID3D12Heap, u64, bool)> {
        Self::make_with(&self.device, self.tiles, self.placed)
    }

    /// Allocate a shared 64 MiB `TEXTURE_TILES` heap off `wire_lock` for a verified `(dev, tiles)`.
    pub(crate) fn make_with(device: &ID3D12Device, tiles: u64, placed: bool) -> Option<(ID3D12Heap, u64, bool)> {
        let t = std::time::Instant::now();
        let h = make_heap(device, tiles, TEXTURE_TILES).ok()?;
        let us = t.elapsed().as_micros() as u64;
        host::meter::count("stream: microseconds making shared texture heaps via Pre::Heap (off wire lock)", us, false);
        PRE_HEAP_MADE.hit();
        Some((h, tiles, placed))
    }
}

enum PreMakeKind {
    Reserved,
    Committed,
    /// Outside-window processor-written texture: checks `readable()`, creates committed resource,
    /// allocates staging, and detiles all subresources completely off `wire_lock`.
    CommittedWritten {
        va: u64,
        len: u64,
        slice: usize,
        pattern: &'static Pattern,
        levels: std::sync::Arc<[Level]>,
        subs: Vec<u32>,
        staging: SharedStaging,
        orphans: Orphans,
    },
    SmallPlaced { heap: ID3D12Heap, run: Run },
    Placed64k { heap: ID3D12Heap, run: Run },
}

pub struct PreMake {
    device: ID3D12Device,
    desc: D3D12_RESOURCE_DESC,
    kind: PreMakeKind,
}

enum PremadeKind {
    Reserved(ID3D12Resource),
    Committed(ID3D12Resource),
    CommittedWritten { res: ID3D12Resource, upload: Upload, subs: Vec<u32> },
    NotReadable,
    SmallPlaced { res: Option<ID3D12Resource>, run: Run },
    Placed64k { res: Option<ID3D12Resource>, run: Run },
}

/// A card texture made without the lock, for `D3dCard::texture_with`.
pub struct Premade {
    desc: D3D12_RESOURCE_DESC,
    kind: PremadeKind,
}

// SAFETY: Direct3D 12 objects may be used from any thread.
unsafe impl Send for PreMake {}
unsafe impl Send for Premade {}

impl PreMake {
    /// The card texture made, with no lock of ours held. None when Direct3D refused a
    /// reserved/committed texture (made again under the lock, where a refusal is logged). For
    /// placed textures, always returns `Some(Premade)` carrying the reserved heap run so
    /// `texture_with` returns the run on failure or race.
    pub fn make(self) -> Option<Premade> {
        // A test stands in for a driver that blocks while it makes the texture.
        #[cfg(test)]
        if HOLD_PREMAKE.load(std::sync::atomic::Ordering::Acquire) && std::thread::current().name() == Some("held premake") {
            AT_HELD_PREMAKE.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            while HOLD_PREMAKE.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            AT_HELD_PREMAKE.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
        let t = std::time::Instant::now();
        match self.kind {
            PreMakeKind::Reserved => {
                let _active = PremakeReservedGuard::enter();
                RESERVED_CREATED.hit();
                let res = make_reserved(&self.device, &self.desc);
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("stream: microseconds making card textures of descriptions (outside the wire lock)", us, false);
                host::meter::count("stream: microseconds in CreateReservedResource2 (PreMake, outside the wire lock)", us, false);
                res.ok().map(|r| Premade { desc: self.desc, kind: PremadeKind::Reserved(r) })
            }
            PreMakeKind::Committed => {
                COMMITTED_PREMADE.hit();
                let res = make_committed(&self.device, &self.desc);
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("stream: microseconds making card textures of descriptions (outside the wire lock)", us, false);
                host::meter::count("stream: microseconds in CreateCommittedResource3 (PreMake, outside the wire lock)", us, false);
                res.ok().map(|r| Premade { desc: self.desc, kind: PremadeKind::Committed(r) })
            }
            PreMakeKind::CommittedWritten { va, len, slice, pattern, levels, subs, staging, orphans } => {
                if !readable(va, len) {
                    return Some(Premade { desc: self.desc, kind: PremadeKind::NotReadable });
                }
                COMMITTED_PREMADE.hit();
                let res = match make_committed(&self.device, &self.desc) {
                    Ok(r) => r,
                    Err(_) => return None,
                };
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("stream: microseconds making card textures of descriptions (outside the wire lock)", us, false);
                host::meter::count("stream: microseconds in CreateCommittedResource3 (PreMake, outside the wire lock)", us, false);
                let (fps, rows, total) = footprints_of(&self.device, &self.desc, &subs);
                let up = match stage(&self.device, &staging, &orphans, total, fps, rows) {
                    Ok(up) => up,
                    Err(_) => return Some(Premade { desc: self.desc, kind: PremadeKind::Committed(res) }),
                };
                let mips = self.desc.MipLevels as u32;
                let staged = unsafe { crate::readback::stage_wc_bytes(va as usize, len as usize) };
                let bytes = match staged.as_deref() {
                    Some(buf) => buf,
                    None => unsafe { std::slice::from_raw_parts(va as *const u8, len as usize) },
                };
                fill_levels(&up, &self.desc, pattern, &levels, &subs, &|sub| {
                    let start = (sub / mips) as usize * slice + levels[(sub % mips) as usize].start;
                    &bytes[start..]
                });
                Some(Premade { desc: self.desc, kind: PremadeKind::CommittedWritten { res, upload: up, subs } })
            }
            PreMakeKind::SmallPlaced { heap, run } => {
                let d = D3D12_RESOURCE_DESC { Alignment: 4096, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..self.desc };
                let cast = gfx::castable_formats(d.Format, false);
                let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: 4096, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
                let made = (|| -> windows::core::Result<ID3D12Resource> {
                    let dev: ID3D12Device10 = self.device.cast()?;
                    let mut r: Option<ID3D12Resource> = None;
                    unsafe { dev.CreatePlacedResource2(&heap, run.1 * 4096, &d1, D3D12_BARRIER_LAYOUT_COMMON, None, (!cast.is_empty()).then_some(&cast[..]), &mut r)? };
                    Ok(r.unwrap())
                })();
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("stream: microseconds making card textures of descriptions (outside the wire lock)", us, false);
                host::meter::count("stream: microseconds in CreatePlacedResource2 (PreMake, outside the wire lock)", us, false);
                let res = match made {
                    Ok(r) => {
                        SMALL_MADE.hit();
                        Some(r)
                    }
                    Err(e) => {
                        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                            host::log!("stream: a small texture ({}x{} format {}) not placed off-lock: {e}", d.Width, d.Height, d.Format.0);
                        }
                        None
                    }
                };
                Some(Premade { desc: self.desc, kind: PremadeKind::SmallPlaced { res, run } })
            }
            PreMakeKind::Placed64k { heap, run } => {
                let d = D3D12_RESOURCE_DESC { Alignment: 0, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..self.desc };
                let cast = gfx::castable_formats(d.Format, false);
                let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: 0, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
                let made = (|| -> windows::core::Result<ID3D12Resource> {
                    let dev: ID3D12Device10 = self.device.cast()?;
                    let mut r: Option<ID3D12Resource> = None;
                    unsafe { dev.CreatePlacedResource2(&heap, run.1 * 65536, &d1, D3D12_BARRIER_LAYOUT_COMMON, None, (!cast.is_empty()).then_some(&cast[..]), &mut r)? };
                    Ok(r.unwrap())
                })();
                let us = t.elapsed().as_micros() as u64;
                host::meter::count("stream: microseconds making card textures of descriptions (outside the wire lock)", us, false);
                host::meter::count("stream: microseconds in CreatePlacedResource2 (PreMake, outside the wire lock)", us, false);
                let res = match made {
                    Ok(r) => {
                        PLACED_MADE.hit();
                        Some(r)
                    }
                    Err(e) => {
                        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                            host::log!("stream: a placed texture ({}x{}x{} dim {} format {}) not placed off-lock: {e}", d.Width, d.Height, d.DepthOrArraySize, d.Dimension.0, d.Format.0);
                        }
                        None
                    }
                };
                Some(Premade { desc: self.desc, kind: PremadeKind::Placed64k { res, run } })
            }
        }
    }
}

/// A send's plan, made under the wire lock (its ticket or tile generation checked, its
/// texture's description read): its staging and card buffer are made from it without the lock
/// (`make`). `finish` and `finish_page` check the ticket and generation again, as they do for
/// the fill.
pub struct Plan {
    range: u64,
    ticket: u64,
    len: u64,
    device: ID3D12Device,
    staging: SharedStaging,
    orphans: Orphans,
    kind: Kind,
}

enum Kind {
    /// `heap_tiles`: a tile heap of this many tiles to make (the levels need more than are free).
    Levels { desc: D3D12_RESOURCE_DESC, subs: Vec<u32>, what: What, heap_tiles: Option<u64> },
    Buffer { gpu: u64 },
    Page(What),
}

/// Whole-texture upload plan (Bink planes, processor-mapped textures, unmap writes): captures
/// footprints and target metadata under `wire_lock`, then allocates staging (`stage()`) completely
/// off `wire_lock` so 64 MiB upload-buffer creation never blocks game threads behind `wire_lock`.
pub struct WholePlan {
    device: ID3D12Device,
    staging: SharedStaging,
    orphans: Orphans,
    va: u64,
    total: u64,
    job_len: u64,
    fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    what: What,
    pub(crate) cpu: u64,
    pub(crate) cpu_len: usize,
    label: &'static str,
}

// SAFETY: Direct3D 12 devices, resources, and SharedStaging are thread-safe.
unsafe impl Send for WholePlan {}

impl WholePlan {
    /// Allocate staging off `wire_lock` and materialize a fillable `Job`.
    pub fn make(self) -> Option<(Job, u64, usize)> {
        let t = std::time::Instant::now();
        let up = match stage(&self.device, &self.staging, &self.orphans, self.total, self.fps, self.rows) {
            Ok(up) => up,
            Err(e) => {
                FAILED.hit();
                host::log!("stream: an upload for {} {:#x} refused: {e}", self.label, self.va);
                return None;
            }
        };
        host::meter::count("stream: microseconds making sends' staging (workers, outside the wire lock)", t.elapsed().as_micros() as u64, false);
        Some((Job { range: 0, ticket: 0, len: self.job_len, up, what: self.what }, self.cpu, self.cpu_len))
    }
}

/// Linear-row XG upload plan: captures footprints under `wire_lock`, then allocates staging off
/// `wire_lock` in `make()`.
pub struct RowsPlan {
    device: ID3D12Device,
    staging: SharedStaging,
    orphans: Orphans,
    va: u64,
    total: u64,
    fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    what: What,
}

// SAFETY: Direct3D 12 devices, resources, and SharedStaging are thread-safe.
unsafe impl Send for RowsPlan {}

impl RowsPlan {
    pub fn make(self) -> Option<Job> {
        let t = std::time::Instant::now();
        let up = match stage(&self.device, &self.staging, &self.orphans, self.total, self.fps, self.rows) {
            Ok(up) => up,
            Err(e) => {
                FAILED.hit();
                host::log!("stream: an upload for written texture {:#x} refused: {e}", self.va);
                return None;
            }
        };
        host::meter::count("stream: microseconds making sends' staging (workers, outside the wire lock)", t.elapsed().as_micros() as u64, false);
        Some(Job { range: 0, ticket: 0, len: self.total, up, what: self.what })
    }
}

// SAFETY: as Job's.
unsafe impl Send for Plan {}

/// Handles cloned once per `report()` so workers can build window-copy staging plans without
/// taking the wire lock before `finish_page` (which still validates tile generation and mapping).
#[derive(Clone)]
pub(crate) struct PagePlanCtx {
    device: ID3D12Device,
    staging: SharedStaging,
    orphans: Orphans,
    filled: Option<&'static Filled>,
}
// SAFETY: Direct3D 12 devices, `&'static Filled` (atomics), and Arc<Mutex<...>> staging/orphans are Send.
unsafe impl Send for PagePlanCtx {}

impl PagePlanCtx {
    pub(crate) fn same_card(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.staging, &other.staging)
    }

    pub(crate) fn filled(&self) -> Option<&'static Filled> {
        self.filled
    }

    /// Lock-free check whether `tile`'s generation still matches `gen` before staging/`memcpy`.
    #[inline]
    pub(crate) fn is_tile_gen_current(&self, tile: u32, gen: u64) -> bool {
        self.filled.is_none_or(|f| {
            f.tile_gen
                .get(tile as usize)
                .is_none_or(|g| g.load(std::sync::atomic::Ordering::Acquire) == gen as u32)
        })
    }

    pub(crate) fn plan(&self, tile: u32, gen: u64, lo: u64, hi: u64) -> Plan {
        Plan {
            range: 0,
            ticket: 0,
            len: hi - lo,
            device: self.device.clone(),
            staging: self.staging.clone(),
            orphans: self.orphans.clone(),
            kind: Kind::Page(What::Page { tile, gen, lo }),
        }
    }
}

impl Plan {
    /// The job's staging (and a buffer's card copy) made, with no lock of ours held. None when
    /// Direct3D 12 refused.
    pub fn make(self) -> Option<Job> {
        let t = std::time::Instant::now();
        let Plan { range, ticket, len, device, staging, orphans, kind } = self;
        let made = match kind {
            Kind::Levels { desc, subs, mut what, heap_tiles } => {
                // A heap the levels' tiles need, made here and not inline under the lock
                // (CreateHeap of 64 MiB takes milliseconds; the game's takes would wait behind it).
                if let (Some(n), What::Levels { heap, .. }) = (heap_tiles, &mut what) {
                    *heap = make_heap(&device, n, TEXTURE_TILES).ok().map(|h| (h, n));
                    HEAPS_BY_WORKERS.hit();
                }
                let (fps, rows, total) = footprints_of(&device, &desc, &subs);
                stage(&device, &staging, &orphans, total, fps, rows).map(|up| (up, what))
            }
            Kind::Buffer { gpu } => buffer(&device, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_STATE_COMMON).and_then(|dst| Ok((stage(&device, &staging, &orphans, len, Vec::new(), Vec::new())?, What::Buffer { gpu, dst }))),
            Kind::Page(what) => stage(&device, &staging, &orphans, len, Vec::new(), Vec::new()).map(|up| (up, what)),
        };
        host::meter::count("stream: microseconds making sends' staging (workers, outside the wire lock)", t.elapsed().as_micros() as u64, false);
        match made {
            Ok((up, what)) => Some(Job { range, ticket, len, up, what }),
            Err(e) => {
                FAILED.hit();
                host::log!("stream: staging or a card copy of {len} bytes refused: {e}");
                None
            }
        }
    }
}

/// Footprints of subresources `subs` of `desc` in one upload buffer, and its size.
fn footprints_of(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, subs: &[u32]) -> (Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, Vec<u32>, u64) {
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs.len()];
    let mut rows = vec![0u32; subs.len()];
    let mut total = 0u64;
    for (k, &sub) in subs.iter().enumerate() {
        let mut size = 0u64;
        unsafe { device.GetCopyableFootprints(desc, sub, 1, 0, Some(&mut fps[k]), Some(&mut rows[k]), None, Some(&mut size)) };
        total = total.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64);
        fps[k].Offset = total;
        total += size;
    }
    (fps, rows, total)
}

impl Upload {
    /// Submitted: its run is retired with the submission instead.
    fn submitted(&mut self) {
        self.back = None;
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        if let Some(b) = self.back.take() {
            b.lock().unwrap().push(self.run);
        }
    }
}

// SAFETY: the upload buffer's mapping is written by one worker between `begin` and `finish`;
// Direct3D 12 objects may be used from any thread.
unsafe impl Send for Job {}

impl Job {
    /// The range's console bytes (`src`, its whole length) into the upload buffer.
    pub fn fill(&mut self, src: &[u8]) {
        match &self.what {
            // A range starts at its level (or its slice's tail block, whose levels start at 0);
            // a mipped volume's one range at the volume, each level at its start.
            What::Levels { desc, pattern, levels, subs, .. } => {
                let whole = levels.first().is_some_and(|l| l.zplane > 0);
                let mips = desc.MipLevels as u32;
                fill_levels(&self.up, desc, pattern, levels, subs, &|sub| if whole { &src[levels[(sub % mips) as usize].start..] } else { src })
            }
            // SAFETY: the mapping is `len` bytes, the job's own.
            What::Buffer { .. } => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.up.at, self.up.len.min(src.len())) },
            What::Whole { desc, pattern, levels, subs, slice, .. } => {
                let mips = desc.MipLevels as u32;
                fill_levels(&self.up, desc, pattern, levels, subs, &|sub| &src[(sub / mips) as usize * slice + levels[(sub % mips) as usize].start..]);
            }
            // SAFETY: the run is `len` bytes, the job's own.
            What::Page { .. } => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.up.at, self.up.len.min(src.len())) },
            What::Rows { .. } => unreachable!("rows are filled by fill_rows"),
        }
    }

    /// Linear rows (`pitch` bytes apart, `plane` bytes a plane of a volume) into the
    /// subresource's footprint.
    ///
    /// # Safety
    /// `src` holds every row of the level at those pitches.
    pub unsafe fn fill_rows(&mut self, src: *const u8, pitch: usize, plane: usize) {
        let What::Rows { bytes, .. } = self.what else { unreachable!("fill_rows on a job that is not rows") };
        let (fp, rows) = (&self.up.fps[0], self.up.rows[0] as usize);
        let (row, depth) = (fp.Footprint.RowPitch as usize, fp.Footprint.Depth as usize);
        for z in 0..depth {
            for y in 0..rows {
                // SAFETY: the footprint is inside the mapping; the caller vouches for `src`.
                unsafe { std::ptr::copy_nonoverlapping(src.add(z * plane + y * pitch), self.up.at.add(fp.Offset as usize - self.up.run.1 as usize + (z * rows + y) * row), bytes) };
            }
        }
    }
}

/// Subresources `subs` from console bytes (`span(sub)`) detiled into `up` at their footprints.
fn fill_levels<'a>(up: &Upload, desc: &D3D12_RESOURCE_DESC, pattern: &Pattern, levels: &[Level], subs: &[u32], span: &dyn Fn(u32) -> &'a [u8]) {
    let mips = desc.MipLevels as u32;
    let bc = layout::element(desc.Format.0 as u32).is_some_and(|e| e.1);
    // SAFETY: the run is `len` bytes of the chunk's mapping, written only here until its copy
    // is recorded; footprint offsets are from the chunk's start.
    let all = unsafe { std::slice::from_raw_parts_mut(up.at, up.len) };
    let base = up.run.1 as usize;
    for (k, &sub) in subs.iter().enumerate() {
        let l = &levels[(sub % mips) as usize];
        let (fp, rows) = (&up.fps[k], up.rows[k] as usize);
        let pitch = fp.Footprint.RowPitch as usize;
        // The PC's element counts of this level (its footprint) bound the console's.
        let fw = if bc { (fp.Footprint.Width as usize).div_ceil(4) } else { fp.Footprint.Width as usize };
        let lvl = Level { w: l.w.min(fw), h: l.h.min(rows), slice: (sub / mips) as usize, ..l.clone() };
        layout::detile_level(pattern, &lvl, &span(sub)[..l.len], &mut all[fp.Offset as usize - base..], pitch, pitch * rows);
    }
}

/// Identifies either one standard tiled subresource or one array slice's packed-mip region
/// inside `tex_chunk_items` (for O(1) compaction reverse indexing).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum TexSlot {
    Std(u32),
    Packed(u32),
}

/// A streamed texture: its card resource and where its levels lie in the console bytes.
struct Tex {
    res: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    /// Its size, dimension and slices as the game described them: another at the same address is a new texture.
    game: (u64, u32, i32, u16),
    len: u64,
    /// Byte stride of one array slice in console layout (`len / slices`).
    slice_bytes: u64,
    /// Lowest mip level unlocked so far by `MostDetailedMip` (`0` for non-reserved/volume textures).
    min_mip_seen: u32,
    pattern: &'static Pattern,
    levels: std::sync::Arc<[Level]>,
    reserved: bool,
    tiling: Vec<D3D12_SUBRESOURCE_TILING>,
    packed: D3D12_PACKED_MIP_INFO,
    /// Card memory of each standard subresource that has its bytes, and per-slice packed levels
    /// with the subresources keeping each slice's packed heap alive.
    heaps: HashMap<u32, Vec<Run>>,
    packed_heaps: HashMap<u32, Vec<Run>>,
    packed_by: HashMap<u32, HashSet<u32>>,
    /// A texture the game writes itself: the buffer and offset its console bytes are read from.
    /// A texture the game writes itself: the processor address its console bytes are read at.
    source: Option<u64>,
    /// The pool ranges over its levels.
    ranges: Vec<u64>,
    /// A small texture placed in a shared heap at 4 KiB alignment: its run of 4 KiB units.
    small: Option<Run>,
    /// A non-reserved whole texture placed in a shared heap at 64 KiB alignment: its run of 64 KiB tiles.
    placed: Option<Run>,
    /// Last fence value on each copy queue that wrote or tile-mapped `self.res` (for cross-queue
    /// `Op::WaitComplete` ordering).
    last_sync_val: u64,
    last_tex_val: u64,
    last_unmap_val: u64,
    /// True once this streamed texture's 64 KiB base tile has left the GPU view (`tile_unmapped`);
    /// cleared if the base tile maps back into GPU view (`tile_mapped_gpu`). When true and 0 of
    /// `self.ranges` remain `held`, the texture is evicted immediately.
    base_unmapped: bool,
}

/// A pool range over a texture: subresources whose console bytes are the range's bytes.
struct TexRange {
    tex: u64,
    subs: Vec<u32>,
    len: u64,
    held: bool,
    /// Held once and freed since (its pages left the GPU view): evicted.
    evicted: bool,
}

// SAFETY: Direct3D 12 devices, queues and resources may be used from any thread; the card is
// used under the pool's lock.
unsafe impl Send for D3dCard {}

/// Only stream still holds `r` (gfx released the game's object): its reference count, read as
/// an AddRef answers it, is ours plus the one just taken.
fn only_ours(r: &ID3D12Resource) -> bool {
    unsafe {
        let raw = r.as_raw();
        let n = (Interface::vtable(r).base__.base__.base__.base__.AddRef)(raw);
        (Interface::vtable(r).base__.base__.base__.base__.Release)(raw);
        n <= 2
    }
}

/// Every byte of `[va, va+len)` is committed and readable by the processor. A moment's answer:
/// the game's memory is not under the wire lock, so asking under it is no safer than outside it.
pub(crate) fn readable(va: u64, len: u64) -> bool {
    let t = std::time::Instant::now();
    // In the pool's processor window every tile under the bytes holds a page in the processor's
    // view (pool.rs keeps the bits at each map and unmap): readable, with no query. Asked of
    // Windows a 64 KiB mapping at a time, a processor-written texture in the pool cost about
    // 3 ms a check (run at1: 102 s of 300 s on the game's threads at their unmaps).
    if let Some((base, size, bits)) = POOL_CPU.get() {
        if tiles_mapped(bits, *base, *size, va, len) {
            FROM_POOL.hit();
            host::meter::count("stream: microseconds checking the game's bytes are readable", t.elapsed().as_micros() as u64, false);
            return true;
        }
    }
    if mem::in_write_only_pool(va as usize, len as usize) {
        FROM_WO_POOL.hit();
        host::meter::count("stream: microseconds checking the game's bytes are readable", t.elapsed().as_micros() as u64, false);
        return true;
    }
    let r = readable_now(va, len);
    let us = t.elapsed().as_micros() as u64;
    host::meter::count("stream: microseconds checking the game's bytes are readable", us, false);
    // Diag: what the checks that ask Windows cost (how many, over how many bytes, and the slow ones).
    ASKED.hit();
    ASKED_KIB.add(len.div_ceil(1024));
    if us >= 2000 && SLOW_ASKS.hit() <= 24 {
        host::log!("stream: a readable check of {len} bytes at {va:#x} took {us} us over {} mappings", QUERIES.with(|q| q.get()));
    }
    r
}
static ASKED: host::Counter = host::Counter::new("stream: readable checks that asked Windows (outside the pool's processor window, or a tile not mapped)");
static ASKED_KIB: host::Counter = host::Counter::new("stream: KiB those checks covered");
static ASKED_QUERIES: host::Counter = host::Counter::new("stream: mappings those checks walked (one query each)");
static SLOW_ASKS: host::Counter = host::Counter::new("stream: readable checks that took 2 ms or more (the first 24 logged)");
thread_local! {
    /// The queries of this thread's last check.
    static QUERIES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

static FROM_POOL: host::Counter = host::Counter::new("stream: readable checks answered from the pool's own map (every tile under the bytes in the processor's view: no query)");
static FROM_WO_POOL: host::Counter = host::Counter::new("stream: readable checks answered from the write-only pool range (end-to-end mapped: no query, no WC PCIe read)");
/// The pool's processor window (base, size) and its tiles' bits (`pool::Pool::cpu_bits`).
static POOL_CPU: std::sync::OnceLock<(u64, u64, std::sync::Arc<[std::sync::atomic::AtomicU64]>)> = std::sync::OnceLock::new();

/// wire, when the pool is made: where its processor window is and its tiles' bits. A switch,
/// `VICTORY_READABLE_FROM_POOL=0`: every check asks Windows, as before.
pub(crate) fn set_pool_cpu(base: u64, size: u64, bits: std::sync::Arc<[std::sync::atomic::AtomicU64]>) {
    if std::env::var("VICTORY_READABLE_FROM_POOL").as_deref() != Ok("0") {
        let _ = POOL_CPU.set((base, size, bits));
    }
}

/// Whether `[va, va+len)` lies in the window `[base, base+size)` with the bit of every tile under
/// it set. False for an empty span, one outside the window, or any tile's bit clear.
fn tiles_mapped(bits: &[std::sync::atomic::AtomicU64], base: u64, size: u64, va: u64, len: u64) -> bool {
    if len == 0 || va < base || va - base > size || len > size - (va - base) {
        return false;
    }
    let (first, last) = ((va - base) / crate::pool::TILE, (va - base + len - 1) / crate::pool::TILE);
    (first..=last).all(|t| bits.get(t as usize / 64).is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) >> (t % 64) & 1 != 0))
}

/// Whether every byte of `[va, va+len)` can be read now: Windows probes 1 byte in each 4 KiB
/// page overlapping `[va, va+len)` via `ReadProcessMemory`. Because Windows commit and protection
/// flags are strictly 4 KiB page-granular, probing 1 byte per page is identical in safety to
/// copying every byte while avoiding 4,096x PCIe read amplification on write-combined `GPU_UPLOAD`
/// VRAM (~20 MB/s on full 64 KiB copies). A query of the region instead (`readable_by_query`,
/// `VICTORY_READABLE_COPY=0`) costs what the whole run of like pages after the address is long:
/// the kernel walks it to give the region's size, and in the game's title memory, committed in
/// runs of gigabytes, one query of 4 KiB took 6 to 20 ms.
fn readable_now(va: u64, len: u64) -> bool {
    static COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*COPY.get_or_init(|| std::env::var("VICTORY_READABLE_COPY").as_deref() != Ok("0")) {
        return readable_by_query(va, len);
    }
    if len == 0 {
        return true;
    }
    if mem::is_committed_readable(va as usize, len as usize) {
        return true;
    }
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows::Win32::System::Threading::GetCurrentProcess;
    const SYS_PAGE: u64 = 4096;
    let Some(end) = va.checked_add(len) else { return false };
    let proc = unsafe { GetCurrentProcess() };
    let mut byte = 0u8;
    let mut at = va;
    let mut held = false;
    while at < end {
        let mut got = 0usize;
        // SAFETY: 1-byte probe by the kernel into our own stack byte; an unreadable page fails.
        let ok = unsafe { ReadProcessMemory(proc, at as *const _, &mut byte as *mut u8 as *mut _, 1, Some(&mut got)) }.is_ok() && got == 1;
        if !ok {
            if mem::read_census_holds(at as usize) {
                held = true;
            } else {
                return false;
            }
        }
        let Some(next) = (at & !(SYS_PAGE - 1)).checked_add(SYS_PAGE) else { break };
        at = next;
    }
    if held {
        CENSUS_HELD.hit();
    }
    true
}

static CENSUS_HELD: host::Counter = host::Counter::new("stream: readable checks over pages only mem's read census held closed (answered readable: a read there is served)");

fn readable_by_query(va: u64, len: u64) -> bool {
    use windows::Win32::System::Memory::*;
    let (mut at, end) = (va as usize, (va + len) as usize);
    QUERIES.with(|q| q.set(0));
    while at < end {
        ASKED_QUERIES.hit();
        QUERIES.with(|q| q.set(q.get() + 1));
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as *const _), &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        let readable = m.State == MEM_COMMIT && m.Protect.0 & (PAGE_READONLY.0 | PAGE_READWRITE.0 | PAGE_WRITECOPY.0 | PAGE_EXECUTE_READ.0 | PAGE_EXECUTE_READWRITE.0) != 0 && m.Protect.0 & PAGE_GUARD.0 == 0;
        if !readable {
            return false;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    true
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)? };
    let r = r.unwrap();
    mem::ledger::resource("stream: buffers", &r);
    Ok(r)
}

static COPY_FENCE: std::sync::OnceLock<ID3D12Fence> = std::sync::OnceLock::new();
static TEX_FENCE: std::sync::OnceLock<ID3D12Fence> = std::sync::OnceLock::new();
static UNMAP_FENCE: std::sync::OnceLock<ID3D12Fence> = std::sync::OnceLock::new();
static SYNC_SUB_STATS: std::sync::Mutex<Option<crate::submit::SubmitterStats>> = std::sync::Mutex::new(None);
static TEX_SUB_STATS: std::sync::Mutex<Option<crate::submit::SubmitterStats>> = std::sync::Mutex::new(None);
static UNMAP_SUB_STATS: std::sync::Mutex<Option<crate::submit::SubmitterStats>> = std::sync::Mutex::new(None);
static COPY_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// stream's copy queues for a hang or removal report, taking no blocking lock: each fence's
/// completed value, the last value signalled, queued ops, and current submitter phase.
pub fn copy_queue_report() -> String {
    let Some(f) = COPY_FENCE.get() else { return "stream copy queue: not made".into() };
    let fmt_q = |label: &str, f: &ID3D12Fence, stats: &std::sync::Mutex<Option<crate::submit::SubmitterStats>>, fallback_sig: Option<u64>| {
        let done = unsafe { f.GetCompletedValue() };
        let st = stats.try_lock().ok().and_then(|g| g.as_ref().and_then(|s| s.report()));
        match st {
            Some((q, kind, sig, utm_us)) => format!(
                "{label}: fence {done} of {sig}{} ({q} queued, in {kind}, utm {:.1}ms)",
                if done < sig { " (in flight)" } else { "" },
                utm_us as f64 / 1000.0,
            ),
            None => {
                let sig = fallback_sig.unwrap_or(0);
                format!("{label}: fence {done} of {sig}{}", if done < sig { " (in flight)" } else { "" })
            }
        }
    };
    let mut parts = vec![fmt_q("sync", f, &SYNC_SUB_STATS, Some(crate::submit::COPY_SIGNALLED.load(std::sync::atomic::Ordering::Acquire)))];
    if let Some(tf) = TEX_FENCE.get() {
        parts.push(fmt_q("tex", tf, &TEX_SUB_STATS, None));
    }
    if let Some(uf) = UNMAP_FENCE.get() {
        parts.push(fmt_q("unmap", uf, &UNMAP_SUB_STATS, None));
    }
    format!("stream copy queues [{}], {} lists; {}", parts.join("; "), COPY_LISTS.load(std::sync::atomic::Ordering::Relaxed), crate::submit::report())
}

/// Bounded drain of all stream copy-queue fences (`sync`, `tex`, `unmap`) on shutdown, taking no
/// wire lock so shutdown can never deadlock behind an in-flight streaming thread.
pub(crate) fn quiesce_on_close() {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    let Ok(ev) = (unsafe { CreateEventW(None, false, false, None) }) else { return };
    let budget_end = std::time::Instant::now() + std::time::Duration::from_millis(300);
    let wait_one = |fence: &ID3D12Fence, stats: &std::sync::Mutex<Option<crate::submit::SubmitterStats>>, fallback_sig: Option<u64>| {
        let rem = budget_end.saturating_duration_since(std::time::Instant::now()).as_millis() as u32;
        if rem == 0 {
            return;
        }
        let sig = stats
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|s| s.report()).map(|(_, _, sig, _)| sig))
            .or(fallback_sig)
            .unwrap_or(0);
        if sig > 0 && unsafe { fence.GetCompletedValue() } < sig && unsafe { fence.SetEventOnCompletion(sig, ev) }.is_ok() {
            unsafe { WaitForSingleObject(ev, rem) };
        }
    };
    if let Some(f) = COPY_FENCE.get() {
        wait_one(f, &SYNC_SUB_STATS, Some(crate::submit::COPY_SIGNALLED.load(std::sync::atomic::Ordering::Acquire)));
    }
    if let Some(tf) = TEX_FENCE.get() {
        wait_one(tf, &TEX_SUB_STATS, None);
    }
    if let Some(uf) = UNMAP_FENCE.get() {
        wait_one(uf, &UNMAP_SUB_STATS, None);
    }
    let _ = unsafe { CloseHandle(ev) };
}

/// What a copy command recorded into `D3dCard::open` touches, so unmaps only flush the open
/// batch when a copy in it actually references that resource or window tile (`Unknown` forces a
/// conservative flush).
enum OpenTouch {
    Res(usize),
    WinTile(u32),
    Unknown,
}

impl D3dCard {
    pub fn new(device: ID3D12Device, wait: fn(&ID3D12Fence, u64)) -> windows::core::Result<D3dCard> {
        let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })? };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        // Named, so a device removal record shows them (lane C).
        unsafe {
            let _ = queue.SetName(windows::core::w!("stream copy queue"));
            let _ = fence.SetName(windows::core::w!("stream copy fence"));
        }
        let urgent_gate = std::sync::Arc::new(crate::submit::UrgentGate::default());
        let sub = crate::submit::Submitter::new_with_gate(queue, "stream card submitter", true, true, true, Some(urgent_gate.clone()));
        let _ = COPY_FENCE.set(fence.clone());
        if let Ok(mut g) = SYNC_SUB_STATS.lock() {
            *g = Some(sub.stats());
        }
        host::frames::register_copy_fence(fence.as_raw() as usize, host::frames::COPY_QUEUE_SYNC);

        let tex = if tex_queue_on() {
            let tq: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })? };
            let tf: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe {
                let _ = tq.SetName(windows::core::w!("stream tex copy queue"));
                let _ = tf.SetName(windows::core::w!("stream tex copy fence"));
            }
            let tsub = crate::submit::Submitter::new_with_gate(tq, "stream tex submitter", false, false, false, Some(urgent_gate.clone()));
            let _ = TEX_FENCE.set(tf.clone());
            if let Ok(mut g) = TEX_SUB_STATS.lock() {
                *g = Some(tsub.stats());
            }
            host::frames::register_copy_fence(tf.as_raw() as usize, host::frames::COPY_QUEUE_TEX);
            let pacer = std::sync::Arc::new(TexPacer::new(tf.clone()));
            Some(TexQueue {
                sub: tsub,
                fence: tf,
                value: 0,
                slots: VecDeque::new(),
                open: None,
                batched: 0,
                open_wait: false,
                open_class: 0,
                open_tiles: 0,
                open_tile_ops: 0,
                open_bytes: 0,
                open_since: None,
                open_res: Vec::new(),
                open_unknown: false,
                tile_buf: Vec::new(),
                dropped: Vec::new(),
                retire_uploads: VecDeque::new(),
                waited_sync: 0,
                waited_unmap: 0,
                pacer,
            })
        } else {
            None
        };

        let unmap = if unmap_queue_on() {
            let uq: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })? };
            let uf: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
            unsafe {
                let _ = uq.SetName(windows::core::w!("stream unmap copy queue"));
                let _ = uf.SetName(windows::core::w!("stream unmap copy fence"));
            }
            let usub = crate::submit::Submitter::new_with_gate(uq, "stream unmap submitter", false, true, false, Some(urgent_gate.clone()));
            let _ = UNMAP_FENCE.set(uf.clone());
            if let Ok(mut g) = UNMAP_SUB_STATS.lock() {
                *g = Some(usub.stats());
            }
            Some(UnmapQueue {
                sub: usub,
                fence: uf,
                value: 0,
                dirty: false,
                tile_buf: Vec::new(),
                waited_sync: 0,
                waited_tex: 0,
                pending_sync: 0,
                pending_tex: 0,
            })
        } else {
            None
        };

        let has_tex = tex.is_some();
        let slot_recycler = SlotRecycler::new(device.clone(), has_tex);
        Ok(D3dCard { sub, tex, unmap, tile_buf: Vec::new(), sync_waited_tex: 0, sync_waited_unmap: 0, sync_gpu_waited_tex: 0, sync_gpu_waited_unmap: 0, staging_last_over1: None, staging_idle_grace: std::time::Duration::from_secs(10), retire_reserved: VecDeque::new(), free_reserved: HashMap::new(), free_reserved_order: VecDeque::new(), free_reserved_count: 0, reserved_seen: HashMap::new(), open: None, batched: 0, open_wait: false, open_class: 0, open_tiles: 0, open_since: None, open_res: Vec::new(), open_win_tiles: Vec::new(), open_win_parts: Vec::new(), open_unknown: false, device, fence, wait, value: 0, slots: VecDeque::new(), copies: HashMap::new(), dropped: Vec::new(), on_card: 0, textures: HashMap::new(), tex_by_base_tile: HashMap::new(), evicted_pending: Vec::new(), tex_ranges: HashMap::new(), forgotten: Vec::new(), queued: Vec::new(), tickets: HashMap::new(), ticket: 0, pending: Vec::new(), mapped: HashMap::new(), tiles: Runs::new(TILE_CHUNK), tile_heaps: Vec::new(), tex_chunk_live: Vec::new(), tex_chunk_items: Vec::new(), staging: std::sync::Arc::new(std::sync::Mutex::new(Staging { uploads: Runs::new(UPLOAD_CHUNK), chunks: Vec::new() })), retire: VecDeque::new(), retire_uploads: VecDeque::new(), orphans: Default::default(), window: None, page_tiles: Runs::new(TILE_CHUNK), page_heaps: Vec::new(), last_page_chunk: None, urgent_gate, page_queue: Vec::new(), retire_pages: VecDeque::new(), hold_retire: HoldRetire::default(), #[cfg(test)] hold_marks_minted: 0, #[cfg(test)] hold_entries_coalesced: 0, compact_buf: None, last_compact: None, last_empty_compact: None, compact_turn: false, compacting: false, small_tiles: Runs::new(SMALL_CHUNK), small_heaps: Vec::new(), small_fits_cache: HashMap::new(), small_ok: small_on(), placed_tiles: Runs::new(TILE_CHUNK), placed_heaps: Vec::new(), placed_fits_cache: HashMap::new(), placed_ok: placed_on(), shape_cache: HashMap::new(), tiling_cache: HashMap::new(), mapped_seen: [0; 3], stale_jobs: 0, #[cfg(test)] heaps_inline: std::sync::atomic::AtomicU64::new(0), retire_small: VecDeque::new(), retire_placed: VecDeque::new(), known: Known::default(), slot_recycler, dropper: Dropper::new() })
    }

    pub(crate) fn urgent_gate(&self) -> std::sync::Arc<crate::submit::UrgentGate> {
        self.urgent_gate.clone()
    }

    /// Backpressure pacer for the live background texture copy queue, if enabled.
    pub(crate) fn tex_pacer(&self) -> Option<std::sync::Arc<TexPacer>> {
        self.tex.as_ref().map(|t| t.pacer.clone())
    }

    /// A slot whose last submission the sync queue has passed, or a new one. Every caller declares
    /// what its copy touches so unmaps on unrelated resources/tiles avoid flushing the open batch.
    fn slot(&mut self, touch: OpenTouch) -> windows::core::Result<Slot> {
        let s = if let Some(s) = self.open.take() {
            s
        } else {
            let mut s = self.new_slot()?;
            self.value += 1;
            s.value = self.value;
            self.open_wait = false;
            self.open_class = 0;
            self.open_tiles = 0;
            self.open_since = Some(std::time::Instant::now());
            host::frames::copy_batch_opened(host::frames::COPY_QUEUE_SYNC, s.value, host::frames::qpc());
            s
        };
        if !self.open_unknown {
            match touch {
                OpenTouch::Res(ptr) => {
                    if !self.open_res.contains(&ptr) {
                        if self.open_res.len() >= 128 {
                            self.open_unknown = true;
                        } else {
                            self.open_res.push(ptr);
                        }
                    }
                }
                OpenTouch::WinTile(tile) => {
                    if !self.open_win_tiles.contains(&tile) {
                        if self.open_win_tiles.len() >= 128 {
                            self.open_unknown = true;
                        } else {
                            self.open_win_tiles.push(tile);
                        }
                    }
                }
                OpenTouch::Unknown => self.open_unknown = true,
            }
        }
        Ok(s)
    }

    fn flush_if_open_res(&mut self, res: &ID3D12Resource) {
        if self.open.is_some() {
            if self.open_unknown || self.open_res.contains(&(res.as_raw() as usize)) {
                let _ = self.flush_sync();
            } else {
                OPEN_FLUSH_AVOIDED.hit();
            }
        }
    }

    fn flush_if_open_tex_res(&mut self, res: &ID3D12Resource) {
        let need = self.tex.as_ref().is_some_and(|t| {
            t.open.is_some() && (t.open_unknown || t.open_res.contains(&(res.as_raw() as usize)))
        });
        if need {
            let _ = self.flush_tex();
        } else if self.tex.as_ref().is_some_and(|t| t.open.is_some()) {
            OPEN_FLUSH_AVOIDED.hit();
        }
    }

    fn flush_if_open_win_tile(&mut self, tile: u32) {
        if self.open.is_some() {
            if self.open_unknown || self.open_win_tiles.contains(&tile) {
                let _ = self.flush_sync();
            } else {
                OPEN_FLUSH_AVOIDED.hit();
            }
        }
    }

    /// Ensure `q_unmap` (or `q_sync` if `q_unmap` is disabled) does not call `UpdateTileMappings`
    /// on `res` until prior work at `(sync_val, tex_val)` on other queues has completed.
    ///
    /// With `q_unmap` active, cross-queue watermarks are deferred onto `(pending_sync, pending_tex)`
    /// and checked once when `flush_unmap_signal` drains `u.tile_buf` as a single batch: this avoids
    /// prematurely splitting open `q_sync`/`q_tex` copy batches, avoids shattering `q_unmap` batches
    /// with per-texture `Op::WaitComplete`, and lets `prune_superseded` drop subresource NULLs
    /// followed by a whole-resource drop in the same batch.
    fn ensure_unmap_after(&mut self, res: &ID3D12Resource, mut sync_val: u64, mut tex_val: u64) {
        if self.unmap.is_none() {
            self.flush_if_open_res(res);
            self.ensure_sync_after(res, tex_val, 0);
            return;
        }
        let raw = res.as_raw() as usize;
        if let Some(s) = self.open.as_ref() {
            if self.open_unknown || self.open_res.contains(&raw) {
                sync_val = sync_val.max(s.value);
            }
        }
        if let Some(t) = self.tex.as_ref() {
            if let Some(s) = t.open.as_ref() {
                if t.open_unknown || t.open_res.contains(&raw) {
                    tex_val = tex_val.max(s.value);
                }
            }
        }
        let u = self.unmap.as_mut().unwrap();
        u.pending_sync = u.pending_sync.max(sync_val);
        u.pending_tex = u.pending_tex.max(tex_val);
    }

    /// Ensure `q_tex` does not write or tile-map `res` until prior work at `(sync_val, unmap_val)`
    /// on `q_sync` / `q_unmap` has completed.
    fn ensure_tex_after(&mut self, res: &ID3D12Resource, sync_val: u64, unmap_val: u64) {
        if self.tex.is_none() {
            self.ensure_sync_after(res, 0, unmap_val);
            return;
        }
        if sync_val > 0 && self.open.as_ref().is_some_and(|s| s.value == sync_val) {
            let _ = self.flush_sync();
        } else if sync_val > 0 {
            self.flush_if_open_res(res);
        }
        if unmap_val > 0 && self.unmap.as_ref().is_some_and(|u| u.value < unmap_val) {
            self.flush_unmap_signal();
        }
        let t = self.tex.as_mut().unwrap();
        if sync_val > t.waited_sync {
            if unsafe { self.fence.GetCompletedValue() } >= sync_val {
                t.waited_sync = sync_val;
            } else {
                if !t.tile_buf.is_empty() {
                    t.sub.push_many(t.tile_buf.drain(..));
                }
                t.sub.push(crate::submit::Op::WaitComplete { fence: self.fence.clone(), value: sync_val });
                t.waited_sync = sync_val;
            }
        }
        if let Some(u) = self.unmap.as_ref() {
            if unmap_val > t.waited_unmap {
                if unsafe { u.fence.GetCompletedValue() } >= unmap_val {
                    t.waited_unmap = unmap_val;
                } else {
                    if !t.tile_buf.is_empty() {
                        t.sub.push_many(t.tile_buf.drain(..));
                    }
                    t.sub.push(crate::submit::Op::WaitComplete { fence: u.fence.clone(), value: unmap_val });
                    t.waited_unmap = unmap_val;
                }
            }
        }
    }

    /// Ensure `q_sync` does not write or tile-map `res` until prior work at `(tex_val, unmap_val)`
    /// on `q_tex` / `q_unmap` has completed.
    fn ensure_sync_after(&mut self, res: &ID3D12Resource, tex_val: u64, unmap_val: u64) {
        if tex_val > 0 && self.tex.as_ref().is_some_and(|t| t.open.as_ref().is_some_and(|s| s.value == tex_val)) {
            let _ = self.flush_tex();
        } else if tex_val > 0 {
            self.flush_if_open_tex_res(res);
        }
        if unmap_val > 0 && self.unmap.as_ref().is_some_and(|u| u.value < unmap_val) {
            self.flush_unmap_signal();
        }
        if let Some(tf) = self.tex.as_ref().map(|t| t.fence.clone()) {
            if tex_val > self.sync_waited_tex {
                if unsafe { tf.GetCompletedValue() } >= tex_val {
                    self.sync_waited_tex = tex_val;
                } else {
                    self.flush_sync_tiles();
                    self.sub.push(crate::submit::Op::WaitComplete { fence: tf, value: tex_val });
                    self.sync_waited_tex = tex_val;
                }
            }
        }
        if let Some(uf) = self.unmap.as_ref().map(|u| u.fence.clone()) {
            if unmap_val > self.sync_waited_unmap {
                if unsafe { uf.GetCompletedValue() } >= unmap_val {
                    self.sync_waited_unmap = unmap_val;
                } else {
                    self.flush_sync_tiles();
                    self.sub.push(crate::submit::Op::WaitComplete { fence: uf, value: unmap_val });
                    self.sync_waited_unmap = unmap_val;
                }
            }
        }
    }

    /// Ensure `q_sync`'s upcoming GPU command-list copy (`CopyTextureRegion`, no
    /// `UpdateTileMappings`) executes after prior work at `(tex_val, unmap_val)` on `q_tex` /
    /// `q_unmap` using GPU-side `Op::QueueWait` (`ID3D12CommandQueue::Wait`) so `q_sync`'s CPU
    /// submitter thread is never head-of-line blocked behind background `q_tex` batches.
    fn ensure_sync_copy_after(&mut self, res: &ID3D12Resource, tex_val: u64, unmap_val: u64) {
        if tex_val > 0 && self.tex.as_ref().is_some_and(|t| t.open.as_ref().is_some_and(|s| s.value == tex_val)) {
            let _ = self.flush_tex();
        } else if tex_val > 0 {
            self.flush_if_open_tex_res(res);
        }
        if unmap_val > 0 && self.unmap.as_ref().is_some_and(|u| u.value < unmap_val) {
            self.flush_unmap_signal();
        }
        let waited_tex = self.sync_waited_tex.max(self.sync_gpu_waited_tex);
        if let Some(tf) = self.tex.as_ref().map(|t| t.fence.clone()) {
            if tex_val > waited_tex {
                if unsafe { tf.GetCompletedValue() } >= tex_val {
                    self.sync_gpu_waited_tex = tex_val;
                } else {
                    self.flush_sync_tiles();
                    self.sub.push(crate::submit::Op::QueueWait { fence: tf, value: tex_val });
                    self.sync_gpu_waited_tex = tex_val;
                }
            }
        }
        let waited_unmap = self.sync_waited_unmap.max(self.sync_gpu_waited_unmap);
        if let Some(uf) = self.unmap.as_ref().map(|u| u.fence.clone()) {
            if unmap_val > waited_unmap {
                if unsafe { uf.GetCompletedValue() } >= unmap_val {
                    self.sync_gpu_waited_unmap = unmap_val;
                } else {
                    self.flush_sync_tiles();
                    self.sub.push(crate::submit::Op::QueueWait { fence: uf, value: unmap_val });
                    self.sync_gpu_waited_unmap = unmap_val;
                }
            }
        }
    }

    fn new_slot(&mut self) -> windows::core::Result<Slot> {
        self.reclaim();
        if let Some(s) = self.slot_recycler.pop_ready(false) {
            SLOT_RECYCLER_HIT_SYNC.hit();
            self.slot_recycler.ensure_depth(false, self.slots.len());
            return Ok(s);
        }
        let done = unsafe { self.fence.GetCompletedValue() };
        if self.slots.front().is_some_and(|s| s.value <= done) {
            let mut s = self.slots.pop_front().unwrap();
            if !s.held.is_empty() {
                self.dropper.send_many(std::mem::take(&mut s.held));
            }
            SLOT_FALLBACK_SYNC_RESET.hit();
            let t = std::time::Instant::now();
            let res = unsafe {
                s.alloc.Reset()?;
                s.list.Reset(&s.alloc, None)
            };
            host::meter::count("stream: microseconds in slot alloc/list Reset or Create (under the wire lock)", t.elapsed().as_micros() as u64, false);
            res?;
            self.slot_recycler.ensure_depth(false, self.slots.len());
            return Ok(s);
        }
        SLOT_FALLBACK_SYNC_CREATE.hit();
        let t = std::time::Instant::now();
        let s = create_copy_slot(&self.device, false)?;
        host::meter::count("stream: microseconds in slot alloc/list Reset or Create (under the wire lock)", t.elapsed().as_micros() as u64, false);
        self.slot_recycler.ensure_depth(false, self.slots.len());
        Ok(s)
    }

    fn slot_tex(&mut self, touch: OpenTouch) -> windows::core::Result<Slot> {
        if self.tex.as_ref().expect("slot_tex called without TexQueue").open.is_none() {
            self.reclaim();
        }
        let device = &self.device;
        let dropper = &self.dropper;
        let slot_recycler = &self.slot_recycler;
        let tq = self.tex.as_mut().expect("slot_tex called without TexQueue");
        let s = if let Some(s) = tq.open.take() {
            s
        } else {
            let mut s = if let Some(s) = slot_recycler.pop_ready(true) {
                SLOT_RECYCLER_HIT_TEX.hit();
                slot_recycler.ensure_depth(true, tq.slots.len());
                s
            } else {
                let done = unsafe { tq.fence.GetCompletedValue() };
                let s = if tq.slots.front().is_some_and(|s| s.value <= done) {
                    let mut s = tq.slots.pop_front().unwrap();
                    if !s.held.is_empty() {
                        dropper.send_many(std::mem::take(&mut s.held));
                    }
                    SLOT_FALLBACK_TEX_RESET.hit();
                    let tm = std::time::Instant::now();
                    let res = unsafe {
                        s.alloc.Reset()?;
                        s.list.Reset(&s.alloc, None)
                    };
                    host::meter::count("stream: microseconds in slot alloc/list Reset or Create (under the wire lock)", tm.elapsed().as_micros() as u64, false);
                    res?;
                    s
                } else {
                    SLOT_FALLBACK_TEX_CREATE.hit();
                    let tm = std::time::Instant::now();
                    let s = create_copy_slot(device, true)?;
                    host::meter::count("stream: microseconds in slot alloc/list Reset or Create (under the wire lock)", tm.elapsed().as_micros() as u64, false);
                    s
                };
                slot_recycler.ensure_depth(true, tq.slots.len());
                s
            };
            tq.value += 1;
            s.value = tq.value;
            tq.open_wait = false;
            tq.open_class = 0;
            tq.open_tiles = 0;
            tq.open_tile_ops = 0;
            tq.open_bytes = 0;
            tq.open_since = Some(std::time::Instant::now());
            host::frames::copy_batch_opened(host::frames::COPY_QUEUE_TEX, s.value, host::frames::qpc());
            s
        };
        if !tq.open_unknown {
            match touch {
                OpenTouch::Res(ptr) => {
                    if !tq.open_res.contains(&ptr) {
                        if tq.open_res.len() >= 128 {
                            tq.open_unknown = true;
                        } else {
                            tq.open_res.push(ptr);
                        }
                    }
                }
                OpenTouch::WinTile(_) | OpenTouch::Unknown => tq.open_unknown = true,
            }
        }
        Ok(s)
    }

    /// Runs a slot's list on `q_sync`, signals, and keeps `upload` and the copies dropped
    /// meanwhile until the queue passes the value.
    #[cfg(test)]
    fn submit(&mut self, s: Slot, upload: ID3D12Resource, wait: bool) -> windows::core::Result<()> {
        self.submit_class(s, upload, wait, 0)
    }

    fn submit_class(&mut self, s: Slot, upload: ID3D12Resource, wait: bool, class: u16) -> windows::core::Result<()> {
        let t = std::time::Instant::now();
        let r = self.submit_now(s, upload, wait, class);
        host::meter::count("stream: microseconds submitting copies (under the wire lock)", t.elapsed().as_micros() as u64, false);
        r
    }

    /// The copies recorded in `s` join the open sync batch: submitted at BATCH copies, before a
    /// tile is mapped away, before a gate ticket passes, at `before_submits`, and by wire's
    /// flusher within about a millisecond. The game's queues wait for the batch's value only once
    /// `flush_sync()` has handed `Op::Run` to the submitter, preventing unflushed-batch GPU stalls.
    fn submit_now(&mut self, mut s: Slot, upload: ID3D12Resource, wait: bool, class: u16) -> windows::core::Result<()> {
        self.open_wait |= wait;
        self.open_class |= class;
        s.held.push(upload.into());
        s.held.append(&mut self.dropped);
        self.batched += 1;
        self.open = Some(s);
        BATCH_OPEN.store(true, std::sync::atomic::Ordering::Release);
        if self.batched >= BATCH || !batching() {
            self.flush_sync()?;
        }
        Ok(())
    }

    /// Join `s` into `q_tex`'s open batch and auto-flush once any per-batch cap (copies, tiles,
    /// tile ops, or upload bytes) is reached. Returns the `tex_fence` value covering this copy.
    fn submit_tex(&mut self, mut s: Slot, upload: ID3D12Resource, dst: &ID3D12Resource, wait: bool, priority: bool, class: u16, bytes: u64) -> windows::core::Result<u64> {
        let val = s.value;
        let should_flush = {
            let tq = self.tex.as_mut().expect("submit_tex without TexQueue");
            tq.open_wait |= wait;
            tq.open_class |= class;
            tq.open_bytes = tq.open_bytes.saturating_add(bytes);
            tq.pacer.note_open(0, 0, bytes);
            s.held.push(upload.into());
            s.held.push(dst.clone().into());
            s.held.append(&mut tq.dropped);
            tq.batched += 1;
            tq.open = Some(s);
            TEX_BATCH_OPEN.store(true, std::sync::atomic::Ordering::Release);
            if priority {
                TEX_PRIORITY_OPEN.store(true, std::sync::atomic::Ordering::Release);
            }
            tq.batched >= TEX_BATCH_COPIES
                || tq.open_tiles >= TEX_BATCH_TILES
                || tq.open_tile_ops >= TEX_BATCH_TILE_OPS
                || tq.open_bytes >= TEX_BATCH_BYTES
                || !batching()
        };
        if should_flush {
            self.flush_tex()?;
        }
        Ok(val)
    }

    /// Buffer a tile mapping op on `q_sync`.
    #[inline]
    fn push_tile(&mut self, op: crate::submit::Op) {
        self.tile_buf.push(op);
    }

    /// Buffer a texture NULL unmap op on `q_unmap` (or `q_sync` if `VICTORY_UNMAP_QUEUE=0`).
    /// Returns the `unmap_fence` value that will cover this unmap (`0` when `q_unmap` is disabled).
    #[inline]
    fn push_unmap_tile(&mut self, op: crate::submit::Op) -> u64 {
        let Some(u) = self.unmap.as_mut() else {
            self.push_tile(op);
            return 0;
        };
        u.tile_buf.push(op);
        u.dirty = true;
        UNMAP_DIRTY.store(true, std::sync::atomic::Ordering::Release);
        let ret = u.value + 1;
        if u.tile_buf.len() >= 1024 {
            self.flush_unmap_signal();
        }
        ret
    }

    fn flush_sync_tiles(&mut self) {
        if !self.tile_buf.is_empty() {
            self.sub.push_many(self.tile_buf.drain(..));
        }
    }

    /// Hand buffered tile ops on `q_sync` (and idle `q_tex`) to their submitters atomically.
    /// Keeps `q_tex` tile ops buffered while a `q_tex` copy batch is open, and keeps `q_unmap`
    /// NULL unmaps buffered until `flush_unmap_signal()` so subresource/whole NULLs coalesce
    /// into one batch behind a single cross-queue fence check.
    pub fn flush_tiles(&mut self) {
        self.flush_sync_tiles();
        if let Some(t) = self.tex.as_mut() {
            if t.open.is_none() && !t.tile_buf.is_empty() {
                t.sub.push_many(t.tile_buf.drain(..));
            }
        }
    }

    /// Flush `q_sync`'s open batch and register its game-queue fence wait AFTER `Op::Run` is
    /// queued. Clears `BATCH_OPEN` under `wire_lock`.
    pub fn flush_sync(&mut self) -> windows::core::Result<()> {
        self.flush_sync_tiles();
        let Some(s) = self.open.take() else {
            BATCH_OPEN.store(false, std::sync::atomic::Ordering::Release);
            return Ok(());
        };
        self.open_res.clear();
        self.open_win_tiles.clear();
        let window_parts = std::mem::take(&mut self.open_win_parts);
        self.open_unknown = false;
        let need_wait = std::mem::take(&mut self.open_wait);
        let class = std::mem::take(&mut self.open_class);
        let tiles = std::mem::take(&mut self.open_tiles);
        if let Some(t) = self.open_since.take() {
            host::meter::count("stream: microseconds copy batches stayed open", t.elapsed().as_micros() as u64, false);
        }
        BATCHES.hit();
        let copies = self.batched;
        BATCHED.add(copies as u64);
        self.batched = 0;
        let val = s.value;
        host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_SYNC, val, host::frames::qpc(), class, copies.min(u16::MAX as u32) as u16, tiles);
        self.sub.push(crate::submit::Op::CloseAndRun { list: s.list.clone(), fence: self.fence.clone(), value: val, window_parts });
        self.slots.push_back(s);
        if need_wait {
            (self.wait)(&self.fence, val);
        }
        // Clear AFTER registering the game-queue fence wait so `before_submits()` never observes
        // `BATCH_OPEN == false` before `(self.wait)` has populated every queue's `waits`.
        BATCH_OPEN.store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Flush `q_tex`'s open batch and register its game-queue fence wait AFTER `Op::Run` is
    /// queued. Clears `TEX_PRIORITY_OPEN` and `TEX_BATCH_OPEN` under `wire_lock`.
    pub fn flush_tex(&mut self) -> windows::core::Result<()> {
        let Some(tq) = self.tex.as_mut() else {
            TEX_PRIORITY_OPEN.store(false, std::sync::atomic::Ordering::Release);
            TEX_BATCH_OPEN.store(false, std::sync::atomic::Ordering::Release);
            return Ok(());
        };
        if !tq.tile_buf.is_empty() {
            tq.sub.push_many(tq.tile_buf.drain(..));
        }
        let Some(s) = tq.open.take() else {
            TEX_PRIORITY_OPEN.store(false, std::sync::atomic::Ordering::Release);
            TEX_BATCH_OPEN.store(false, std::sync::atomic::Ordering::Release);
            return Ok(());
        };
        tq.open_res.clear();
        tq.open_unknown = false;
        let need_wait = std::mem::take(&mut tq.open_wait);
        let class = std::mem::take(&mut tq.open_class);
        let tiles = std::mem::take(&mut tq.open_tiles);
        let tile_ops = std::mem::take(&mut tq.open_tile_ops);
        let bytes = std::mem::take(&mut tq.open_bytes);
        if let Some(t) = tq.open_since.take() {
            host::meter::count("stream: microseconds tex copy batches stayed open", t.elapsed().as_micros() as u64, false);
        }
        TEX_BATCHES.hit();
        let copies = tq.batched;
        BATCHED.add(copies as u64);
        tq.batched = 0;
        let val = s.value;
        host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_TEX, val, host::frames::qpc(), class, copies.min(u16::MAX as u32) as u16, tiles);
        tq.sub.push(crate::submit::Op::CloseAndRun { list: s.list.clone(), fence: tq.fence.clone(), value: val, window_parts: Vec::new() });
        tq.pacer.note_flushed(val, tiles as u64, tile_ops as u64, bytes);
        let fence = tq.fence.clone();
        tq.slots.push_back(s);
        if need_wait {
            (self.wait)(&fence, val);
        }
        // Clear AFTER registering the game-queue fence wait so `before_submits()` never skips
        // `wire_lock` before `(self.wait)` has populated every queue's `waits`.
        TEX_PRIORITY_OPEN.store(false, std::sync::atomic::Ordering::Release);
        TEX_BATCH_OPEN.store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Flush buffered NULL unmaps on `q_unmap` behind one coalesced cross-queue fence check
    /// and emit one coalesced `Op::Signal` if dirty.
    pub fn flush_unmap_signal(&mut self) {
        let Some((ps, pt, any_work)) = self.unmap.as_ref().map(|u| (u.pending_sync, u.pending_tex, !u.tile_buf.is_empty() || u.dirty)) else {
            UNMAP_DIRTY.store(false, std::sync::atomic::Ordering::Release);
            return;
        };
        if !any_work {
            if let Some(u) = self.unmap.as_mut() {
                u.pending_sync = 0;
                u.pending_tex = 0;
            }
            UNMAP_DIRTY.store(false, std::sync::atomic::Ordering::Release);
            return;
        }
        if ps > 0 && self.open.as_ref().is_some_and(|s| s.value <= ps) {
            let _ = self.flush_sync();
        }
        if pt > 0 && self.tex.as_ref().is_some_and(|t| t.open.as_ref().is_some_and(|s| s.value <= pt)) {
            let _ = self.flush_tex();
        }
        let tex_fence = self.tex.as_ref().map(|t| t.fence.clone());
        let u = self.unmap.as_mut().unwrap();
        if ps > u.waited_sync {
            if unsafe { self.fence.GetCompletedValue() } >= ps {
                u.waited_sync = ps;
            } else {
                u.sub.push(crate::submit::Op::WaitComplete { fence: self.fence.clone(), value: ps });
                u.waited_sync = ps;
            }
        }
        u.pending_sync = 0;
        if let Some(tf) = tex_fence {
            if pt > u.waited_tex {
                if unsafe { tf.GetCompletedValue() } >= pt {
                    u.waited_tex = pt;
                } else {
                    u.sub.push(crate::submit::Op::WaitComplete { fence: tf, value: pt });
                    u.waited_tex = pt;
                }
            }
        }
        u.pending_tex = 0;
        if !u.tile_buf.is_empty() {
            u.sub.push_many(u.tile_buf.drain(..));
        }
        if u.dirty {
            u.dirty = false;
            u.value += 1;
            let val = u.value;
            u.sub.push(crate::submit::Op::Signal { fence: u.fence.clone(), value: val });
        }
        UNMAP_DIRTY.store(false, std::sync::atomic::Ordering::Release);
    }

    /// Flush all copy queues (`q_sync`, `q_tex`, and `q_unmap`).
    pub fn flush(&mut self) -> windows::core::Result<()> {
        self.flush_sync()?;
        self.flush_tex()?;
        self.flush_unmap_signal();
        Ok(())
    }

    /// Buffer copies whose fence has passed become their ranges' homes. Called at every entry
    /// into the pool (wire), so a bind after the copy finds the card copy; before it, the range
    /// is read where the game wrote it.
    pub fn settle(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let t = std::time::Instant::now();
        self.settle_now();
        host::meter::count("stream: microseconds settling finished copies (under the wire lock)", t.elapsed().as_micros() as u64, false);
    }

    fn settle_now(&mut self) {
        let done = unsafe { self.fence.GetCompletedValue() };
        let copies = &mut self.copies;
        self.pending.retain(|&(range, at)| {
            if at > done {
                return true;
            }
            if let Some(c) = copies.get_mut(&range).filter(|c| c.3 == at) {
                mem::set_home(c.0 as usize, c.1 as usize, &c.2, 0);
                c.3 = 0;
            }
            false
        });
    }

    /// The sends queued since the last call, for stream workers: each is `begin`, `Job::fill`
    /// and `finish`.
    pub fn take_queued(&mut self) -> Vec<(u64, u64, u64, u64)> {
        std::mem::take(&mut self.queued)
    }

    /// Footprints of subresources `subs` of `desc` in one upload buffer, and its size.
    fn footprints(&self, desc: &D3D12_RESOURCE_DESC, subs: &[u32]) -> (Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, Vec<u32>, u64) {
        footprints_of(&self.device, desc, subs)
    }

    /// `len` bytes of staging (`stage`), for the callers that make it under the wire lock.
    fn upload_buffer(&mut self, len: u64, fps: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, rows: Vec<u32>) -> windows::core::Result<Upload> {
        let t = std::time::Instant::now();
        let r = stage(&self.device, &self.staging, &self.orphans, len, fps, rows);
        host::meter::count("stream: microseconds making uploads (under the wire lock)", t.elapsed().as_micros() as u64, false);
        r
    }

    fn plan_of(&self, range: u64, ticket: u64, len: u64, kind: Kind) -> Plan {
        Plan { range, ticket, len, device: self.device.clone(), staging: self.staging.clone(), orphans: self.orphans.clone(), kind }
    }

    /// Makes the window buffer over the streaming GPU window `[base, base+size)` and registers
    /// it as mem's outer home, in parts the card's per-resource size allows (halved again if
    /// the driver refuses a part).
    pub fn make_window(&mut self, base: u64, size: u64) -> windows::core::Result<()> {
        let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
        let bits = match unsafe { self.device.CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &mut va as *mut _ as *mut _, std::mem::size_of_val(&va) as u32) } {
            Ok(()) => va.MaxGPUVirtualAddressBitsPerResource.clamp(16, 63),
            Err(_) => 32,
        };
        let tile = crate::pool::TILE;
        // Half the per-resource range: the software renderer reports 32 bits yet refuses a
        // reserved buffer of the whole 2^32 bytes (E_OUTOFMEMORY), so the probe below never has
        // to fail; on the card (40 bits) the window is far below either.
        // And at most 8 GiB a part: a buffer view's first element must fit 32 bits (Direct3D
        // error 31 on a raw view 18 GiB into one 24 GiB buffer, then the device is removed), which
        // 8 GiB keeps for every element of 2 bytes or more.
        // ponytail: a 1-byte typed view past 4 GiB of a part still fails; halve again if one shows.
        // Parts overlap by an eighth of a part when there is more than one (each maps the next
        // part's first tiles too, the same card memory): a buffer up to that size across a part
        // boundary lies whole in one part, so a view of it is one real resource (gfx's "buffer
        // view across homes" stop, X-416).
        // ponytail: an eighth of 8 GiB (1 GiB); a game buffer larger than that across a boundary
        // still stops; widen the overlap if one shows.
        // 4 GiB, not 8: the card's limit is the view's first BYTE in 32 bits, whatever the element
        // (gate4x: a structured view, stride 16, first element 293,625,856 = byte 4.7 GiB of an
        // 8 GiB part: error 31, 279 times, then the device was removed).
        // One tile under 4 GiB, not 4 GiB: a raw view of 127 elements ending 4 bytes below the top of a
        // part of exactly 2^32 bytes was refused (error 31, present 2163 of run base3-d3ddebug, then
        // the device removed), though it starts and ends inside 32 bits. On the software renderer
        // views at the very end of buffers one and two tiles under 4 GiB are accepted (the probe in
        // gfx's viewcache.rs). Seen on the card on 2026-11-29: two runs with the debug layer on drew 215 and 160 world
        // frames with no error 31.
        // 512 MiB parts (64 MiB overlap = 1/8) stay well inside D3D12's 32-bit buffer-view byte
        // offset limit and cut cross-queue false sharing 8x when async compute writes in-place
        // structures while the copy queue maps or fills unrelated streaming window tiles.
        let mut part = (size.min(1u64 << (bits - 1)).min(512 << 20) / tile).max(1) * tile;
        let spans = |part: u64| -> Vec<(u64, u64)> {
            if size <= part {
                return vec![(0, size)];
            }
            let stride = (part - (part / 8 / tile).max(1) * tile).max(tile);
            let mut v = vec![];
            let mut at = 0;
            loop {
                let len = part.min(size - at);
                v.push((at, len));
                if at + len >= size {
                    break v;
                }
                at += stride;
            }
        };
        let parts = loop {
            let made: windows::core::Result<Vec<ID3D12Resource>> = spans(part)
                .into_iter()
                .enumerate()
                .map(|(k, (_, len))| {
                    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_UNKNOWN, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
                    // Unordered access: the game makes shader-written buffer views inside the window
                    // (gate5b: error 340 on one at present 3151, then the device was removed).
                    let mut r: Option<ID3D12Resource> = None;
                    unsafe { self.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }
                        .inspect_err(|e| host::log!("stream: CreateReservedResource failed HRESULT {:#010x}, requested {len} buffer bytes", e.code().0 as u32))?;
                    let res = r.unwrap();
                    let _ = unsafe { res.SetName(&windows::core::HSTRING::from(format!("stream window part {k}"))) };
                    Ok(res)
                })
                .collect();
            match made {
                Ok(p) => break p,
                Err(e) if part > 256 * tile => {
                    host::log!("stream: a window part of {} MiB refused ({e}); halved", part >> 20);
                    part = (part / 2 / tile).max(1) * tile;
                }
                Err(e) => return Err(e),
            }
        };
        let spans = spans(part);
        host::log!("stream: the streaming window is {} card buffer(s) of {} MiB, {} MiB apart (the card's resources hold {bits} address bits)", parts.len(), part >> 20, spans.get(1).map_or(part, |s| s.0) >> 20);
        let homes: Vec<(usize, usize, ID3D12Resource)> = spans.iter().zip(&parts).map(|(&(at, len), r)| {
            WINDOW_PARTS.hit();
            gfx::register_window_part(base + at, len, r);
            // (for a page fault's address: which part, if any, it lies in)
            host::log!("stream: a window part for {:#x}..{:#x} at card address {:#x}", base + at, base + at + len, unsafe { r.GetGPUVirtualAddress() });
            ((base + at) as usize, len as usize, r.clone())
        }).collect();
        mem::set_outer_homes_filled(&homes, window_filled);
        let words = (size / tile).div_ceil(64) as usize;
        let filled = new_filled(base, size, words);
        // The zeros: a heap of `ZERO_RUN` tiles (a new heap's memory is zero), every tile of every
        // part mapped to it, in runs, before anything can bind the window. Refused (the card is
        // short of 32 MiB): a heap of one tile, every tile mapped to it, as it was.
        let mut zero_run = ZERO_RUN;
        let zeros: Option<ID3D12Heap> = if zero_tile_on() {
            let made = |tiles: u32| {
                let hd = D3D12_HEAP_DESC {
                    SizeInBytes: tiles as u64 * tile,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
                };
                let mut h: Option<ID3D12Heap> = None;
                unsafe { self.device.CreateHeap(&hd, &mut h) }.map(|()| h)
            };
            match made(ZERO_RUN) {
                Ok(h) => h,
                Err(e) => {
                    host::log!("stream: the window's zeros as a heap of {ZERO_RUN} tiles refused ({e}): one tile, every tile mapped to it");
                    zero_run = 1;
                    match made(1) {
                        Ok(h) => h,
                        Err(e) => {
                            host::log!("stream: the window's tile of zeros refused: {e}");
                            host::stop!("stream: no heap for the window's tile of zeros (tiles with no memory left unmapped)", None)
                        }
                    }
                }
            }
        } else {
            None
        };
        let mut zeroed = vec![0u64; words].into_boxed_slice();
        if let Some(z) = &zeros {
            if zero_tile_eager() {
                zeroed.fill(!0u64);
                for (&(at, len), part) in spans.iter().zip(&parts) {
                    let tiles = (len / tile) as u32;
                    let first = ((at / tile) % zero_run as u64) as u32;
                    self.push_tile(if zero_run > 1 {
                        crate::submit::Op::Zeros { res: part.clone(), at: 0, tiles, heap: z.clone(), run: zero_run, first }
                    } else {
                        crate::submit::Op::OneTile { res: part.clone(), at: 0, tiles, heap: z.clone(), start: 0 }
                    });
                    WINDOW_ZEROED.add(tiles as u64);
                }
            } else {
                // Default: register parts for paced idle background zero-tile sweep so startup
                // never stalls the copy queue behind 442k tile updates; any unfilled tile bound
                // before the sweep reaches it is zero-mapped on demand in `before_submits`.
                for (&(at, len), part) in spans.iter().zip(&parts) {
                    let tiles = (len / tile) as u32;
                    self.push_tile(crate::submit::Op::ZeroSweepInit { res: part.clone(), tiles, heap: z.clone(), run: zero_run, first: ((at / tile) % zero_run as u64) as u32 });
                }
            }
            self.flush_tiles();
        }
        self.window = Some(Window { spans: spans.iter().map(|&(at, len)| (at / tile, len / tile)).collect(), parts, runs: HashMap::new(), chunk_tiles: Vec::new(), gens: HashMap::new(), filled, zeros, zero_run, zeroed });
        Ok(())
    }

    /// Whether this card backs the streaming window with a single reserved window buffer (true by
    /// default; false before `make_window` or under `VICTORY_WINDOW_BUFFER=0`).
    pub(crate) fn has_window(&self) -> bool {
        self.window.is_some()
    }

    /// Record that `q_sync`'s open copy batch touches window buffer `part`, so `submit.rs`
    /// orders it against any in-flight game-queue GPU writes right at execution time under
    /// `WINDOW_PART_GATE` (closing record-to-submit TOCTOU races that trigger ERROR 1047).
    fn note_open_win_part(&mut self, part: &ID3D12Resource) {
        let raw = part.as_raw();
        if !self.open_win_parts.iter().any(|p| p.as_raw() == raw) {
            self.open_win_parts.push(part.clone());
        }
    }

    /// Ensure an unfilled window tile at `va` is mapped to the shared zero tile on demand (before
    /// the idle background sweep reaches it). Returns `true` if a new mapping op was queued.
    pub fn ensure_window_zeroed(&mut self, va: u64) -> bool {
        let ops: Vec<crate::submit::Op> = {
            let Some(w) = self.window.as_mut() else { return false };
            let Some(z) = w.zeros.as_ref() else { return false };
            if va < w.filled.base || va >= w.filled.base + w.filled.size {
                return false;
            }
            let tile = ((va - w.filled.base) / crate::pool::TILE) as u32;
            if w.runs.contains_key(&tile) || w.is_zeroed(tile) {
                return false;
            }
            let ops: Vec<crate::submit::Op> = w.holding(tile).into_iter().map(|(p, at)| w.to_zeros(p, at, tile, z)).collect();
            w.set_zeroed(tile, true);
            ops
        };
        self.tile_buf.extend(ops);
        WINDOW_ZEROED_ON_DEMAND.hit();
        WINDOW_ZEROED.hit();
        true
    }

    /// Flush buffered tile ops and register a copy-queue fence wait so the game's next submission
    /// waits for those tile mappings to complete.
    pub fn fence_tiles(&mut self) {
        if self.open.is_some() {
            self.open_wait = true;
            self.open_class |= host::frames::COPY_CLASS_FENCE_TILES;
            let _ = self.flush_sync();
        } else {
            self.value += 1;
            let val = self.value;
            host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_SYNC, val, host::frames::qpc(), host::frames::COPY_CLASS_FENCE_TILES, 0, 0);
            self.signal_after(&self.fence.clone(), val);
            (self.wait)(&self.fence, val);
        }
    }

    /// One tile of card memory for the window, from a heap that holds buffers.
    fn page_run(&mut self) -> windows::core::Result<Run> {
        if let Some((c, s)) = self.page_tiles.take_prefer(1, 1, self.last_page_chunk) {
            self.last_page_chunk = Some(c);
            if self.page_tiles.free_now() < TILE_CHUNK / 2 {
                HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
            }
            return Ok((c, s, 1));
        }
        let size = self.page_tiles.chunk_for(1);
        self.page_heaps.push(Some(self.heap_of(size, WINDOW_HEAP)?));
        TILE_HEAPS.hit();
        let c = self.page_tiles.add(size);
        let (c2, s) = self.page_tiles.take_prefer(1, 1, Some(c)).filter(|r| r.0 == c).expect("a new heap holds the tile");
        self.last_page_chunk = Some(c2);
        Ok((c2, s, 1))
    }

    /// The window copies queued since the last call, for stream workers.
    pub fn take_page_queue(&mut self) -> Vec<(u32, u64, u32, u64, u64)> {
        std::mem::take(&mut self.page_queue)
    }

    /// Context for workers to build window-page staging plans outside the wire lock.
    pub(crate) fn page_plan_ctx(&self) -> PagePlanCtx {
        PagePlanCtx {
            device: self.device.clone(),
            staging: self.staging.clone(),
            orphans: self.orphans.clone(),
            filled: self.window.as_ref().map(|w| w.filled),
        }
    }

    /// Microseconds the current open `q_sync` copy batch has been open (0 if none).
    #[inline]
    pub(crate) fn sync_open_elapsed_us(&self) -> u64 {
        self.open_since.map_or(0, |t| t.elapsed().as_micros() as u64)
    }

    /// The pool's lock held: staging for bytes `lo..hi` of window tile `tile`, at generation
    /// `gen`. None when the tile has moved on.
    pub fn begin_page(&mut self, tile: u32, gen: u64, lo: u64, hi: u64) -> Option<Job> {
        self.plan_page(tile, gen, lo, hi)?.make()
    }

    /// The pool's lock held: `begin_page`'s check, its staging left to `Plan::make` (on the
    /// worker, without the lock).
    pub fn plan_page(&mut self, tile: u32, gen: u64, lo: u64, hi: u64) -> Option<Plan> {
        let w = self.window.as_ref()?;
        if *w.gens.get(&tile).unwrap_or(&0) != gen || !w.runs.contains_key(&tile) {
            queued_change(w.filled, tile, false);
            self.stale_job();
            return None;
        }
        Some(self.plan_of(0, 0, hi - lo, Kind::Page(What::Page { tile, gen, lo })))
    }

    /// The pool's lock held again: filled bytes copied into the window buffer at the tile's
    /// place, unless the tile moved on meanwhile. The game's queues wait for the copy (one wait
    /// per fence, at the largest value): the window is one home, with no per-range visibility.
    /// Returns `true` if the tile's `queued` counter was decremented (false only when no window
    /// exists, so `CopyEnded::drop` knows whether it still needs to decrement).
    pub fn finish_page(&mut self, mut j: Job) -> bool {
        let What::Page { tile, gen, lo } = j.what else { unreachable!("finish_page on a job that is not a page") };
        let Some(filled) = self.window.as_ref().map(|w| w.filled) else { return false };
        let stale = {
            let w = self.window.as_ref().unwrap();
            *w.gens.get(&tile).unwrap_or(&0) != gen || !w.runs.contains_key(&tile)
        };
        if stale {
            self.stale_job();
            queued_change(filled, tile, false);
            return true;
        }
        let (part, at) = self.window.as_ref().unwrap().holding(tile).first().map(|&(p, k)| (p.clone(), k as u64 * crate::pool::TILE + lo)).expect("every window tile is in a part");
        let r = (|| -> windows::core::Result<()> {
            let s = self.slot(OpenTouch::WinTile(tile))?;
            self.note_open_win_part(&part);
            let val = s.value;
            unsafe { s.list.CopyBufferRegion(&part, at, &j.up.buf, j.up.run.1, j.len) };
            self.submit_class(s, j.up.buf.clone(), true, host::frames::COPY_CLASS_WIN_PAGE)?;
            j.up.submitted();
            self.retire_uploads.push_back((val, j.up.run));
            Ok(())
        })();
        match r {
            Ok(()) => {
                WINDOW_BYTES.add(j.len);
            }
            Err(e) => {
                FAILED.hit();
                host::log!("stream: a copy into window tile {tile} refused: {e}");
            }
        }
        // Decrement after `submit` has recorded the copy and registered the fence wait so a
        // waiter in `settle_window_copies` never wakes before the copy is on the copy queue.
        queued_change(filled, tile, false);
        true
    }

    /// Runs of tiles and staging whose last use the copy queues have passed go back.
    /// Retired COM objects (`ID3D12Heap`, staging `ID3D12Resource`, evicted reserved shells) are
    /// handed to `self.dropper` so `IUnknown::Release()` never runs under `wire_lock`.
    fn reclaim(&mut self) {
        let t = std::time::Instant::now();
        // Stamp any retire entries produced earlier in this lock hold with one shared `CardMark`
        // before inspecting or draining the retire queues (no entry is consumable without a mark).
        self.flush_hold_marks();
        // If `q_unmap` has un-signalled NULL unmaps and the oldest retirement entry has already
        // passed its card mark and is actually ready to reclaim once `q_unmap` signals, emit one
        // coalesced signal (avoids chopping `q_unmap` with barriers while CardMarks are still live).
        if let Some(u) = self.unmap.as_ref() {
            if u.dirty {
                let need = self.retire.front().is_some_and(|r| r.1.passed() && r.0.unmap > u.value)
                    || self.retire_reserved.front().is_some_and(|r| r.1.passed() && r.0.unmap > u.value);
                if need {
                    self.flush_unmap_signal();
                }
            }
        }
        let orphaned = std::mem::take(&mut *self.orphans.lock().unwrap());
        let sync_done = unsafe { self.fence.GetCompletedValue() };
        let need_tex_done = self.tex.as_ref().is_some_and(|tq| !tq.retire_uploads.is_empty())
            || !self.retire.is_empty()
            || !self.retire_small.is_empty()
            || !self.retire_placed.is_empty()
            || !self.retire_reserved.is_empty();
        let tex_done = if need_tex_done {
            self.tex.as_ref().map_or(u64::MAX, |tq| unsafe { tq.fence.GetCompletedValue() })
        } else {
            u64::MAX
        };
        let need_unmap_done = !self.retire.is_empty()
            || !self.retire_small.is_empty()
            || !self.retire_placed.is_empty()
            || !self.retire_reserved.is_empty();
        let unmap_done = if need_unmap_done {
            self.unmap.as_ref().map_or(u64::MAX, |u| unsafe { u.fence.GetCompletedValue() })
        } else {
            u64::MAX
        };
        while self.retire_pages.front().is_some_and(|r| r.0 <= sync_done && r.1.passed()) {
            let (_, _, (c, s, n)) = self.retire_pages.pop_front().unwrap();
            self.page_tiles.give(c, s, n);
        }
        let mut drop_batch: Vec<windows::core::IUnknown> = Vec::new();
        let have_ready_uploads = !orphaned.is_empty()
            || self.retire_uploads.front().is_some_and(|r| r.0 <= sync_done)
            || self.tex.as_ref().is_some_and(|tq| tq.retire_uploads.front().is_some_and(|r| r.0 <= tex_done));
        let mut staging_touched = false;
        let mut staging_guard = if have_ready_uploads {
            Some(self.staging.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };
        if let Some(staging) = staging_guard.as_mut() {
            for (c, s, n) in orphaned {
                staging.uploads.give(c, s, n);
                staging_touched = true;
            }
            while self.retire_uploads.front().is_some_and(|r| r.0 <= sync_done) {
                let (_, (c, s, n)) = self.retire_uploads.pop_front().unwrap();
                staging.uploads.give(c, s, n);
                staging_touched = true;
            }
            if let Some(tq) = self.tex.as_mut() {
                while tq.retire_uploads.front().is_some_and(|r| r.0 <= tex_done) {
                    let (_, (c, s, n)) = tq.retire_uploads.pop_front().unwrap();
                    staging.uploads.give(c, s, n);
                    staging_touched = true;
                }
            }
        }
        while self.retire.front().is_some_and(|r| r.0.passed(sync_done, tex_done, unmap_done) && r.1.passed()) {
            let (_, _, tile, (c, s, n)) = self.retire.pop_front().unwrap();
            if tile {
                self.tiles.give(c, s, n);
            } else {
                let staging = staging_guard.get_or_insert_with(|| self.staging.lock().unwrap_or_else(|e| e.into_inner()));
                staging.uploads.give(c, s, n);
                staging_touched = true;
            }
        }
        // Staging chunks wholly free go back but one: what is held follows what is in flight, and
        // shrinks when a burst is over (run 20: 183 chunks of 64 MiB kept, the machine out of
        // commit). Every run in them came back at its copy's fence: the copy queue is done with
        // them, and a job's own reference keeps a chunk until the job drops.
        if staging_touched {
            if let Some(staging) = staging_guard.as_mut() {
                let (held, empty) = staging.uploads.chunk_counts();
                if held > 1 {
                    if held.saturating_sub(empty) >= 2 || self.staging_last_over1.is_none() {
                        self.staging_last_over1 = Some(std::time::Instant::now());
                    }
                } else {
                    self.staging_last_over1 = None;
                }
                let keep = if !self.staging_idle_grace.is_zero()
                    && self.staging_last_over1.is_some_and(|t| t.elapsed() < self.staging_idle_grace)
                {
                    2
                } else {
                    1
                };
                for (c, _) in staging.uploads.release_empties(keep) {
                    if let Some((res, _)) = staging.chunks[c].take() {
                        drop_batch.push(res.into());
                    }
                    STAGING_GIVEN_BACK.hit();
                }
            }
        }
        drop(staging_guard);
        // Heaps wholly free go (their tiles were mapped away and the card is past every use).
        for c in self.tiles.release_empty() {
            if let Some(h) = self.tile_heaps[c].take() {
                drop_batch.push(h.into());
            }
            HEAPS_GIVEN_UP.hit();
        }
        for c in self.page_tiles.release_empty() {
            if let Some(h) = self.page_heaps[c].take() {
                drop_batch.push(h.into());
            }
            HEAPS_GIVEN_UP.hit();
        }
        while self.retire_small.front().is_some_and(|r| r.0.passed(sync_done, tex_done, unmap_done) && r.1.passed()) {
            let (_, _, (c, s, n)) = self.retire_small.pop_front().unwrap();
            self.small_tiles.give(c, s, n);
        }
        while self.retire_placed.front().is_some_and(|r| r.0.passed(sync_done, tex_done, unmap_done) && r.1.passed()) {
            let (_, _, (c, s, n)) = self.retire_placed.pop_front().unwrap();
            self.placed_tiles.give(c, s, n);
        }
        while self.retire_reserved.front().is_some_and(|r| r.0.passed(sync_done, tex_done, unmap_done) && r.1.passed()) {
            let (_, _, key, res) = self.retire_reserved.pop_front().unwrap();
            self.push_free_reserved(key, res, &mut drop_batch);
        }
        for c in self.small_tiles.release_empty() {
            if let Some(h) = self.small_heaps[c].take() {
                drop_batch.push(h.into());
            }
            HEAPS_GIVEN_UP.hit();
        }
        for c in self.placed_tiles.release_empty() {
            if let Some(h) = self.placed_heaps[c].take() {
                drop_batch.push(h.into());
            }
            HEAPS_GIVEN_UP.hit();
        }
        // Pop fence-completed copy slots, drain their `held` COM refs to `drop_batch`, and hand
        // the slots to `slot_recycler` to `Reset()` off `wire_lock` before the next batch needs them.
        while self.slots.front().is_some_and(|s| s.value <= sync_done) {
            let mut s = self.slots.pop_front().unwrap();
            if !s.held.is_empty() {
                drop_batch.append(&mut s.held);
            }
            self.slot_recycler.recycle(false, s);
        }
        if let Some(tq) = self.tex.as_mut() {
            let td = if tex_done != u64::MAX { tex_done } else { unsafe { tq.fence.GetCompletedValue() } };
            while tq.slots.front().is_some_and(|s| s.value <= td) {
                let mut s = tq.slots.pop_front().unwrap();
                if !s.held.is_empty() {
                    drop_batch.append(&mut s.held);
                }
                self.slot_recycler.recycle(true, s);
            }
        }
        if self.open.is_none() && sync_done >= self.value && !self.dropped.is_empty() {
            drop_batch.append(&mut self.dropped);
        }
        if !drop_batch.is_empty() {
            self.dropper.send_many(drop_batch);
        }
        host::meter::count("stream: microseconds in reclaim() (under the wire lock)", t.elapsed().as_micros() as u64, false);
    }

    /// Proactive periodic reclaim invoked by `wire`'s maintainer thread under `try_lock` so
    /// evacuated heaps return to Windows promptly even when streaming goes quiet.
    pub(crate) fn tick_reclaim(&mut self) {
        let any = !self.hold_retire.is_empty()
            || !self.retire.is_empty()
            || !self.retire_pages.is_empty()
            || !self.retire_small.is_empty()
            || !self.retire_placed.is_empty()
            || !self.retire_reserved.is_empty()
            || !self.retire_uploads.is_empty()
            || !self.dropped.is_empty()
            || self.tex.as_ref().is_some_and(|tq| !tq.retire_uploads.is_empty());
        if any {
            self.reclaim();
        }
    }

    /// Push a 0-VRAM reserved shell into `free_reserved`, enforcing `MAX_RESERVED_POOL` via FIFO
    /// eviction and bounding `free_reserved_order` against stale popped keys.
    fn push_free_reserved(&mut self, key: ReservedKey, res: ID3D12Resource, drop_batch: &mut Vec<windows::core::IUnknown>) {
        while self.free_reserved_count >= MAX_RESERVED_POOL {
            let Some(old_k) = self.free_reserved_order.pop_front() else { break };
            if let Some(v) = self.free_reserved.get_mut(&old_k) {
                if let Some(evicted) = v.pop() {
                    self.free_reserved_count -= 1;
                    drop_batch.push(evicted.into());
                }
                if v.is_empty() {
                    self.free_reserved.remove(&old_k);
                }
            }
        }
        self.free_reserved.entry(key).or_default().push(res);
        self.free_reserved_order.push_back(key);
        self.free_reserved_count += 1;
        if self.free_reserved_order.len() > MAX_RESERVED_POOL * 2 {
            let mut rem: HashMap<ReservedKey, usize> = self.free_reserved.iter().map(|(&k, v)| (k, v.len())).collect();
            let mut compacted = VecDeque::with_capacity(self.free_reserved_count);
            for &k in self.free_reserved_order.iter().rev() {
                if let Some(left) = rem.get_mut(&k) {
                    if *left > 0 {
                        *left -= 1;
                        compacted.push_front(k);
                    }
                }
            }
            self.free_reserved_order = compacted;
        }
    }

    /// Record runtime usage of reserved shape `desc` and wake the background 0-VRAM pre-warmer
    /// whenever this shape's pool count is at or below half its target.
    fn note_reserved_seen(&mut self, desc: &D3D12_RESOURCE_DESC) {
        let rd = reserved_desc(desc);
        let key = reserved_key(&rd);
        let entry = self.reserved_seen.entry(key).or_insert(ReservedDemand { desc: rd, seen: 0, seed_target: 0, failed: false });
        entry.seen = entry.seen.saturating_add(1);
        if entry.failed || !shell_prewarm_on() || self.free_reserved_count >= MAX_PREWARM_POOL {
            return;
        }
        let target = prewarm_target(entry.seen).max(entry.seed_target);
        if target == 0 {
            return;
        }
        let have = self.free_reserved.get(&key).map_or(0, Vec::len);
        if have <= target / 2 {
            wake_prewarmer();
        }
    }

    /// Seed `reserved_seen` with persisted canonical shapes from the prior run's
    /// `reserved-shells.tsv` so the idle menu pre-warmer mints 0-VRAM shells ahead of world load.
    pub(crate) fn seed_reserved_shells(&mut self, rows: Vec<(D3D12_RESOURCE_DESC, usize)>) -> usize {
        if !shell_prewarm_on() || rows.is_empty() {
            return 0;
        }
        let mut seeded = 0usize;
        for (desc, target) in rows {
            let rd = reserved_desc(&desc);
            let key = reserved_key(&rd);
            let entry = self.reserved_seen.entry(key).or_insert(ReservedDemand { desc: rd, seen: 0, seed_target: 0, failed: false });
            let t = target.min(MAX_PREWARM_PER_SHAPE);
            if t > entry.seed_target {
                entry.seed_target = t;
                seeded += 1;
            }
        }
        if seeded > 0 {
            wake_prewarmer();
        }
        seeded
    }

    /// Snapshot runtime-observed canonical reserved shapes (for persisting `reserved-shells.tsv`
    /// off `wire_lock` at exit).
    pub(crate) fn snapshot_reserved_seen(&self) -> Vec<(D3D12_RESOURCE_DESC, u32)> {
        self.reserved_seen
            .values()
            .filter(|d| !d.failed && d.seen >= 2)
            .map(|d| (d.desc, d.seen))
            .collect()
    }

    /// Snapshot up to `max_shells` 0-VRAM reserved shells to mint off `wire_lock` on the
    /// background pre-warmer thread. Returns `(device, batch, has_more)` where `has_more` tells
    /// the caller whether additional pre-warm deficit remains beyond this batch.
    pub(crate) fn plan_shell_prewarm(&self, max_shells: usize) -> Option<(ID3D12Device, Vec<(ReservedKey, D3D12_RESOURCE_DESC, usize)>, bool)> {
        if !shell_prewarm_on() || max_shells == 0 || self.free_reserved_count >= MAX_PREWARM_POOL {
            return None;
        }
        let mut budget = (MAX_PREWARM_POOL - self.free_reserved_count).min(max_shells);
        let mut needy: Vec<(ReservedKey, D3D12_RESOURCE_DESC, usize, usize, u32)> = Vec::new();
        let mut total_deficit = 0usize;
        for (&k, demand) in &self.reserved_seen {
            if demand.failed {
                continue;
            }
            let target = prewarm_target(demand.seen).max(demand.seed_target);
            if target == 0 {
                continue;
            }
            let have = self.free_reserved.get(&k).map_or(0, Vec::len);
            if have < target {
                let deficit = target - have;
                total_deficit += deficit;
                needy.push((k, demand.desc, have, deficit, demand.seen.max(demand.seed_target as u32)));
            }
        }
        if needy.is_empty() {
            return None;
        }
        needy.sort_unstable_by(|a, b| (a.2 == 0).cmp(&(b.2 == 0)).reverse().then_with(|| b.4.cmp(&a.4)).then_with(|| b.3.cmp(&a.3)));
        let mut allocated = vec![0usize; needy.len()];
        // Round 1: spread up to 4 shells per needy shape so multiple drained hot shapes regain
        // immediate cushion in a single ~5 ms batch.
        for (i, item) in needy.iter().enumerate() {
            if budget == 0 {
                break;
            }
            let take = item.3.min(4).min(budget);
            allocated[i] = take;
            budget -= take;
        }
        // Round 2: use any remaining batch budget in priority order.
        for (i, item) in needy.iter().enumerate() {
            if budget == 0 {
                break;
            }
            let take = (item.3 - allocated[i]).min(budget);
            allocated[i] += take;
            budget -= take;
        }
        let mut taken_total = 0usize;
        let mut out = Vec::new();
        for (i, (k, desc, _, _, _)) in needy.into_iter().enumerate() {
            if allocated[i] > 0 {
                taken_total += allocated[i];
                out.push((k, desc, allocated[i]));
            }
        }
        if out.is_empty() {
            return None;
        }
        let has_more = total_deficit > taken_total && self.free_reserved_count + taken_total < MAX_PREWARM_POOL;
        Some((self.device.clone(), out, has_more))
    }

    /// Deposit 0-VRAM reserved shells minted off `wire_lock` by the background pre-warmer and
    /// mark any refused shapes as `failed` so they are never retried.
    pub(crate) fn add_prewarmed_shells(&mut self, shells: Vec<(ReservedKey, ID3D12Resource)>, failed: Vec<ReservedKey>) {
        for k in failed {
            if let Some(d) = self.reserved_seen.get_mut(&k) {
                d.failed = true;
            }
        }
        let mut drop_batch = Vec::new();
        for (k, res) in shells {
            if self.free_reserved_count >= MAX_RESERVED_POOL {
                drop_batch.push(res.into());
                continue;
            }
            self.push_free_reserved(k, res, &mut drop_batch);
            RESERVED_PREWARMED.hit();
        }
        if !drop_batch.is_empty() {
            self.dropper.send_many(drop_batch);
        }
    }

    /// Whether `desc` is eligible for PC Direct3D 12 4 KiB small-resource placement alignment
    /// (mip 0 fits in at most 16 standard 4 KiB tiles, non-MSAA, non-RT/DS), checked before
    /// `GetResourceAllocationInfo` so large textures never spam debug-layer warning 1380.
    fn small_eligible(desc: &D3D12_RESOURCE_DESC) -> bool {
        if desc.SampleDesc.Count > 1
            || desc.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0
        {
            return false;
        }
        let Some((bpe, bc)) = layout::element(desc.Format.0 as u32) else { return false };
        let (ew, eh) = if bc {
            (desc.Width.div_ceil(4), (desc.Height as u64).div_ceil(4))
        } else {
            (desc.Width, desc.Height as u64)
        };
        let tiles = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            let (tw, th, td) = match bpe {
                1 => (16u64, 16u64, 16u64),
                2 => (16, 16, 8),
                4 => (16, 8, 8),
                8 => (8, 8, 8),
                16 => (8, 8, 4),
                _ => return false,
            };
            ew.div_ceil(tw)
                .saturating_mul(eh.div_ceil(th))
                .saturating_mul((desc.DepthOrArraySize.max(1) as u64).div_ceil(td))
        } else {
            let (tw, th) = match bpe {
                1 => (64u64, 64u64),
                2 => (64, 32),
                4 => (32, 32),
                8 => (32, 16),
                16 => (16, 16),
                _ => return false,
            };
            let slices = desc.DepthOrArraySize.max(1) as u64;
            ew.div_ceil(tw).saturating_mul(eh.div_ceil(th)).saturating_mul(slices)
        };
        // A multi-mip texture whose mip 0 already occupies all 16 tiles exceeds 64 KiB total.
        if desc.MipLevels != 1 { tiles < 16 } else { tiles <= 16 }
    }

    /// The 4 KiB units a small texture takes, when the card allows the small alignment for it
    /// (all of it in 64 KiB). Cached by `(Dimension, ReservedKey)` so repeated views do not call
    /// `GetResourceAllocationInfo` under `wire_lock` and 1D/2D/3D descriptors never alias.
    fn small_fits(&mut self, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
        if !self.small_ok || !Self::small_eligible(desc) {
            return None;
        }
        let key = (desc.Dimension.0, reserved_key(desc));
        if let Some(&cached) = self.small_fits_cache.get(&key) {
            return cached;
        }
        let d = D3D12_RESOURCE_DESC { Alignment: 4096, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..*desc };
        let info = unsafe { self.device.GetResourceAllocationInfo(0, &[d]) };
        let units = (info.Alignment == 4096 && info.SizeInBytes != u64::MAX && info.SizeInBytes <= 65536).then(|| info.SizeInBytes.div_ceil(4096));
        self.small_fits_cache.insert(key, units);
        units
    }

    /// A placed texture at 4 KiB alignment in a small-texture heap, when the card allows the
    /// small alignment for it (all of it in 64 KiB): the resource and its run.
    fn small(&mut self, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Resource, Run)> {
        let units = self.small_fits(desc)?;
        let d = D3D12_RESOURCE_DESC { Alignment: 4096, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..*desc };
        let (c, at) = match self.small_tiles.take(units, 1) {
            Some(r) => {
                if self.small_tiles.free_now() < SMALL_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                r
            }
            None => {
                let size = self.small_tiles.chunk_for(units);
                let h = self.heap_of(size.div_ceil(16), TEXTURE_TILES).ok()?;
                self.small_heaps.push(Some(h));
                self.small_tiles.add(size.div_ceil(16) * 16);
                if self.small_tiles.free_now() < SMALL_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                self.small_tiles.take(units, 1)?
            }
        };
        let cast = gfx::castable_formats(d.Format, false);
        let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: 4096, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
        let made = (|| -> windows::core::Result<ID3D12Resource> {
            let dev: ID3D12Device10 = self.device.cast()?;
            let heap = self.small_heaps[c].as_ref().expect("a run's heap is held while the run is");
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreatePlacedResource2(heap, at * 4096, &d1, D3D12_BARRIER_LAYOUT_COMMON, None, (!cast.is_empty()).then_some(&cast[..]), &mut r)? };
            Ok(r.unwrap())
        })();
        match made {
            Ok(r) => {
                SMALL_MADE.hit();
                Some((r, (c, at, units)))
            }
            Err(e) => {
                self.small_tiles.give(c, at, units);
                host::log!("stream: small texture placement failed HRESULT {:#010x}, requested {} bytes ({}x{}, format {})", e.code().0 as u32, units as u64 * 4096, d.Width, d.Height, d.Format.0);
                None
            }
        }
    }

    /// Number of 64 KiB tiles a non-reserved whole texture (array, cubemap, 3D volume, or
    /// non-4K small texture) needs when placed at 64 KiB alignment in a shared `placed_heaps`
    /// chunk. Cached by `(Dimension, ReservedKey)` so repeated descriptions do not call
    /// `GetResourceAllocationInfo` under `wire_lock`.
    fn placed_fits(&mut self, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
        if !self.placed_ok
            || desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            || desc.SampleDesc.Count > 1
            || desc.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0
        {
            return None;
        }
        let key = (desc.Dimension.0, reserved_key(desc));
        if let Some(&cached) = self.placed_fits_cache.get(&key) {
            return cached;
        }
        let d = D3D12_RESOURCE_DESC { Alignment: 0, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..*desc };
        let info = unsafe { self.device.GetResourceAllocationInfo(0, &[d]) };
        let tiles = (info.SizeInBytes != u64::MAX && info.SizeInBytes > 0 && info.Alignment <= 65536)
            .then(|| info.SizeInBytes.div_ceil(65536))
            .filter(|&t| t <= PLACED_MAX_TILES);
        self.placed_fits_cache.insert(key, tiles);
        tiles
    }

    /// Whether a 2D single-slice streamed texture should be placed directly in `placed_heaps`
    /// (bypassing reserved resource + `UpdateTileMappings` map/unmap overhead) rather than
    /// tiled on demand. Disabled while `OVER_BUDGET` is active so VRAM headroom stays protected.
    /// The tiles, and whether the texture is placed only because a heap already held has a
    /// free run for it ([`placed_2d_reuse_on`]): the headroom rule turned it down. Such a
    /// placement makes no heap: it is taken only while the free tiles stay at or above the line
    /// under which a heap is made ahead (`placed_heap_wanted`).
    fn small_2d_placed_fit(&mut self, desc: &D3D12_RESOURCE_DESC) -> Option<(u64, bool)> {
        if OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| t.elapsed().as_secs() < 2) {
            return None;
        }
        let max = placed_2d_max_tiles(desc.MipLevels);
        if max != 0 {
            if let Some(tiles) = self.placed_fits(desc).filter(|&t| t <= max) {
                return Some((tiles, false));
            }
        }
        if placed_2d_override().is_some() || !placed_2d_reuse_on() {
            return None;
        }
        let tiles = self.placed_fits(desc).filter(|&t| t <= PLACED_2D_FULL)?;
        (self.placed_tiles.can_take(tiles, 1) && self.placed_tiles.free_now() >= TILE_CHUNK / 2 + tiles).then_some((tiles, true))
    }

    /// Place a non-reserved whole texture at 64 KiB alignment in a shared `placed_heaps` chunk via
    /// `CreatePlacedResource2`, avoiding per-texture WDDM `CreateCommittedResource3` residency
    /// stalls. Returns the resource and its 64 KiB tile run.
    fn placed(&mut self, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Resource, Run)> {
        let tiles = self.placed_fits(desc)?;
        let d = D3D12_RESOURCE_DESC { Alignment: 0, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..*desc };
        let (c, at) = match self.placed_tiles.take(tiles, 1) {
            Some(r) => {
                if self.placed_tiles.free_now() < TILE_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                r
            }
            None => {
                let size = self.placed_tiles.chunk_for(tiles);
                let h = self.heap_of(size, TEXTURE_TILES).ok()?;
                self.placed_heaps.push(Some(h));
                self.placed_tiles.add(size);
                if self.placed_tiles.free_now() < TILE_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                self.placed_tiles.take(tiles, 1)?
            }
        };
        let cast = gfx::castable_formats(d.Format, false);
        let d1 = D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: 0, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() };
        let made = (|| -> windows::core::Result<ID3D12Resource> {
            let dev: ID3D12Device10 = self.device.cast()?;
            let heap = self.placed_heaps[c].as_ref().expect("a run's heap is held while the run is");
            let mut r: Option<ID3D12Resource> = None;
            unsafe { dev.CreatePlacedResource2(heap, at * 65536, &d1, D3D12_BARRIER_LAYOUT_COMMON, None, (!cast.is_empty()).then_some(&cast[..]), &mut r)? };
            Ok(r.unwrap())
        })();
        match made {
            Ok(r) => {
                PLACED_MADE.hit();
                Some((r, (c, at, tiles)))
            }
            Err(e) => {
                self.placed_tiles.give(c, at, tiles);
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    host::log!("stream: a placed texture ({}x{}x{} dim {} format {}) not placed: {e}", d.Width, d.Height, d.DepthOrArraySize, d.Dimension.0, d.Format.0);
                }
                None
            }
        }
    }

    /// Stamp every retire entry staged during the current `wire_lock` hold with one shared
    /// `gfx::CardMark` and move them into their real retire queues. Safe because every
    /// `mem::clear_home` and tile unmap in this hold ran before this mark is taken, so sharing one
    /// later mark can only make entries wait as long or longer (never shorter).
    pub(crate) fn flush_hold_marks(&mut self) {
        if self.flush_hold_marks_from(gfx::card_mark) {
            #[cfg(test)]
            {
                self.hold_marks_minted += 1;
            }
        }
    }

    fn flush_hold_marks_from(&mut self, make_mark: impl FnOnce() -> gfx::CardMark) -> bool {
        let n = self.hold_retire.len();
        if n == 0 {
            return false;
        }
        let mark = make_mark();
        if n > 1 {
            let extra = (n - 1) as u64;
            RETIRE_MARKS_COALESCED.add(extra);
            #[cfg(test)]
            {
                self.hold_entries_coalesced += extra;
            }
        }
        for (fences, tile, run) in self.hold_retire.tiles.drain(..) {
            self.retire.push_back((fences, mark.clone(), tile, run));
        }
        for (val, run) in self.hold_retire.pages.drain(..) {
            self.retire_pages.push_back((val, mark.clone(), run));
        }
        for (fences, run) in self.hold_retire.small.drain(..) {
            self.retire_small.push_back((fences, mark.clone(), run));
        }
        for (fences, run) in self.hold_retire.placed.drain(..) {
            self.retire_placed.push_back((fences, mark.clone(), run));
        }
        for (fences, key, res) in self.hold_retire.reserved.drain(..) {
            self.retire_reserved.push_back((fences, mark.clone(), key, res));
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn has_pending_hold_retire(&self) -> bool {
        !self.hold_retire.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn hold_marks_minted(&self) -> u64 {
        self.hold_marks_minted
    }

    /// A tile run given back after every copy queue that touched it has passed its fence and
    /// every list of the game's recorded so far has run (they may read the tiles). Staging runs
    /// wait on `retire_uploads` for the copy queue only so upload memory returns promptly.
    #[cfg(test)]
    fn retire_run(&mut self, tile: bool, run: Run) {
        if tile {
            self.hold_retire.tiles.push((FenceVals { sync: self.value + 1, tex: 0, unmap: 0 }, tile, run));
        } else {
            self.retire_uploads.push_back((self.value + 1, run));
        }
    }

    fn retire_tile_fences(&mut self, fences: FenceVals, run: Run) {
        self.hold_retire.tiles.push((fences, true, run));
    }

    /// A card resource of ours let go: kept to the copy queue's next fence (`dropped`) and until
    /// every game list recorded so far has run (gfx's deferred release).
    fn let_go(&mut self, r: ID3D12Resource) {
        gfx::release_after_recorded(vec![r.clone()]);
        self.dropped.push(r.into());
    }

    /// The pool's lock held: the objects queued send `ticket` needs, made (the card copy of a
    /// buffer, the upload buffer, the texture's description). None when the range is gone or
    /// was sent again since (the later send's job has it), or Direct3D 12 refused.
    pub fn begin(&mut self, range: u64, gpu: u64, len: u64, ticket: u64) -> Option<Job> {
        self.plan(range, gpu, len, ticket)?.make()
    }

    /// Currently free 64 KiB tiles in the texture tile-heap pool (for multi-job batch planning).
    pub fn tiles_free_now(&self) -> u64 {
        self.tiles.free_now()
    }

    /// Before calling `finish(j)` under `wire_lock`: if `j` is a reserved-texture level job whose
    /// unmapped subresources need more 64 KiB tiles than `self.tiles.free_now()` (counting any
    /// heap already carried inside `j`), returns `(device, chunk_tiles)` so the caller can drop
    /// `wire_lock`, allocate the 64 MiB heap off-lock, and add it before calling `finish(j)`.
    pub fn tile_heap_needed_for(&self, j: &Job) -> Option<(ID3D12Device, u64)> {
        if self.tickets.get(&j.range) != Some(&j.ticket) {
            return None;
        }
        let What::Levels { va, subs, heap, .. } = &j.what else { return None };
        let t = self.textures.get(va)?;
        if !t.reserved {
            return None;
        }
        let need = tiles_needed(t, subs);
        let free = self.tiles.free_now().saturating_add(heap.as_ref().map_or(0, |h| h.1));
        (need > free).then(|| (self.device.clone(), self.tiles.chunk_for(need - free)))
    }

    /// Count a texture tile heap created off `wire_lock` right before `convert_batch` `finish`.
    pub fn note_finish_heap_offlock() {
        FINISH_HEAP_OFFLOCK.hit();
    }

    /// Count a duplicate off-lock `CreateHeap` avoided after single-flight re-check.
    pub fn note_heap_race_saved() {
        HEAP_RACE_SAVED.hit();
    }

    /// Re-check whether `small_tiles` still lacks a contiguous run of `units` 4 KiB blocks.
    pub(crate) fn small_heap_needed_for(&self, units: u64) -> Option<(ID3D12Device, u64)> {
        (!self.small_tiles.can_take(units, 1))
            .then(|| (self.device.clone(), self.small_tiles.chunk_for(units).div_ceil(16)))
    }

    /// Re-check whether `placed_tiles` still lacks a contiguous run of `tiles` 64 KiB blocks.
    pub(crate) fn placed_heap_needed_for(&self, tiles: u64) -> Option<(ID3D12Device, u64)> {
        (!self.placed_tiles.can_take(tiles, 1))
            .then(|| (self.device.clone(), self.placed_tiles.chunk_for(tiles)))
    }

    /// Plan a queued send without attaching an un-serialized off-lock tile heap (used by
    /// `convert_batch`, which allocates needed tile heaps through single-flight `HEAP_MAKING`
    /// right before `finish` so parallel workers never create duplicate 64 MiB heaps).
    pub fn plan_no_heap(&mut self, range: u64, gpu: u64, len: u64, ticket: u64) -> Option<Plan> {
        if self.tickets.get(&range) != Some(&ticket) {
            self.stale_job();
            return None;
        }
        let kind = match self.tex_ranges.get(&range) {
            Some(r) => {
                let t = &self.textures[&r.tex];
                Kind::Levels { desc: t.desc, subs: r.subs.clone(), what: What::Levels { va: r.tex, subs: r.subs.clone(), res: t.res.clone(), desc: t.desc, pattern: t.pattern, levels: t.levels.clone(), heap: None }, heap_tiles: None }
            }
            None => Kind::Buffer { gpu },
        };
        Some(self.plan_of(range, ticket, len, kind))
    }

    /// The pool's lock held: `begin`'s check and the texture's description read; the footprints,
    /// staging and a buffer's card copy are left to `Plan::make` (on the worker, without the lock).
    pub fn plan(&mut self, range: u64, gpu: u64, len: u64, ticket: u64) -> Option<Plan> {
        let mut free = self.tiles.free_now();
        self.plan_with_budget(range, gpu, len, ticket, &mut free)
    }

    /// Like `plan`, tracking cumulative tile demand across a multi-job batch in `free_budget` so
    /// a batch whose aggregate demand exceeds currently free tiles allocates a heap off `wire_lock`
    /// instead of hitting an inline `CreateHeap` under `wire_lock` during `finish`.
    pub fn plan_with_budget(&mut self, range: u64, gpu: u64, len: u64, ticket: u64, free_budget: &mut u64) -> Option<Plan> {
        if self.tickets.get(&range) != Some(&ticket) {
            self.stale_job();
            return None;
        }
        let kind = match self.tex_ranges.get(&range) {
            Some(r) => {
                let t = &self.textures[&r.tex];
                let need = tiles_needed(t, &r.subs);
                let heap_tiles = if need > *free_budget {
                    let chunk = self.tiles.chunk_for(need - *free_budget);
                    *free_budget = free_budget.saturating_add(chunk).saturating_sub(need);
                    Some(chunk)
                } else {
                    *free_budget -= need;
                    None
                };
                Kind::Levels { desc: t.desc, subs: r.subs.clone(), what: What::Levels { va: r.tex, subs: r.subs.clone(), res: t.res.clone(), desc: t.desc, pattern: t.pattern, levels: t.levels.clone(), heap: None }, heap_tiles }
            }
            None => Kind::Buffer { gpu },
        };
        Some(self.plan_of(range, ticket, len, kind))
    }

    /// The pool's lock held again: a filled job goes on the copy queue, unless its range was
    /// freed or sent again meanwhile (then it is dropped: nothing of it reached the card).
    pub fn finish(&mut self, j: Job) {
        self.finish_with_priority(j, true);
    }

    /// Like [`finish`], indicating whether this texture upload belongs to an actively bound
    /// priority batch (`priority == true` sets `TEX_PRIORITY_OPEN` so `before_submits` flushes
    /// `q_tex` immediately; `false` lets speculative background arrivals coalesce on the flusher).
    pub fn finish_with_priority(&mut self, j: Job, priority: bool) {
        if self.tickets.get(&j.range) != Some(&j.ticket) {
            self.stale_job();
            return;
        }
        let r = match j.what {
            What::Levels { va, subs, res, heap, .. } => {
                if let Some((h, n)) = heap {
                    self.add_heap(h, n, false);
                }
                self.finish_levels(j.range, va, &subs, &res, j.up, priority)
            }
            What::Buffer { gpu, dst } => self.finish_buffer(j.range, gpu, j.len, dst, j.up),
            What::Whole { .. } | What::Rows { .. } | What::Page { .. } => unreachable!("finished by finish_whole, finish_rows and finish_page"),
        };
        if let Err(e) = r {
            FAILED.hit();
            host::log!("stream: a card copy of {} bytes refused: {e}", j.len);
        }
    }

    /// Plan Bink-plane uploads under `wire_lock` without allocating staging (staging allocation
    /// runs off `wire_lock` in `WholePlan::make()` so 64 MiB upload-buffer creation never blocks
    /// game threads behind `wire_lock`).
    pub fn plan_planes(&mut self, planes: &[u64]) -> Vec<WholePlan> {
        // A plane's address is in its texture's bytes (the game adds the map range's offset).
        let vas: Vec<u64> = self.mapped.iter().filter(|(_, m)| planes.iter().any(|&p| p >= m.cpu && p < m.cpu + m.len as u64)).map(|(&va, _)| va).collect();
        let mut plans = Vec::new();
        for va in vas {
            let m = &self.mapped[&va];
            if only_ours(&m.res) {
                MAPPED_GONE.hit();
                self.mapped.remove(&va);
                continue;
            }
            let (res, d, cpu, len) = (m.res.clone(), m.desc, m.cpu, m.len);
            if self.textures.contains_key(&va) {
                OWN_PLANES.hit();
                plans.extend(self.plan_wrote(va, cpu, &res, &d));
                continue;
            }
            let pdesc = unsafe { res.GetDesc() };
            let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
            let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize.max(1), pdesc.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count) else { continue };
            let subs: Vec<u32> = (0..shape.mips * shape.arrays).collect();
            let (fps, rows, total) = self.footprints(&pdesc, &subs);
            plans.push(WholePlan {
                device: self.device.clone(),
                staging: self.staging.clone(),
                orphans: self.orphans.clone(),
                va,
                total,
                job_len: total,
                fps,
                rows,
                what: What::Whole { va, res, desc: pdesc, pattern: shape.pattern, levels: shape.levels.into(), subs, slice: shape.slice },
                cpu,
                cpu_len: len,
                label: "Bink plane",
            });
        }
        plans
    }

    /// The pool's lock held: uploads for the mapped textures whose bytes are at processor
    /// addresses `planes` (the set Bink just decoded), each with its console bytes' address
    /// and length. A texture of stream's own there converts here (none is known).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn begin_planes(&mut self, planes: &[u64]) -> Vec<(Job, u64, usize)> {
        self.plan_planes(planes).into_iter().filter_map(WholePlan::make).collect()
    }

    /// The pool's lock held again: a filled plane copied in, unless gfx released it meanwhile.
    /// The bytes at processor address `at` were not readable when a conversion went to read
    /// them: the mapped texture there is converted no more (as when the check was made under the
    /// lock).
    pub fn not_readable(&mut self, at: u64) {
        let vas: Vec<u64> = self.mapped.iter().filter(|(_, m)| m.cpu == at).map(|(&va, _)| va).collect();
        for va in vas {
            self.mapped.remove(&va);
            crate::ledger::note(va, "the processor wrote it; its bytes are not all readable (not converted)");
        }
    }

    pub fn finish_whole(&mut self, j: Job) -> bool {
        let What::Whole { va, res, subs, .. } = j.what else { unreachable!("finish_whole on a job that is not a whole texture") };
        if !self.mapped.get(&va).is_some_and(|m| m.res == res) && !self.textures.get(&va).is_some_and(|t| t.res == res) {
            self.stale_job();
            return false;
        }
        if let Some((lt, lu)) = self.textures.get(&va).filter(|t| t.res == res).map(|t| (t.last_tex_val, t.last_unmap_val)) {
            self.ensure_sync_copy_after(&res, lt, lu);
        }
        let len = j.len;
        match self.copy_levels_class(&res, &subs, j.up, host::frames::COPY_CLASS_PROC_TEX) {
            Ok(val) => {
                if let Some(t) = self.textures.get_mut(&va).filter(|t| t.res == res) {
                    t.last_sync_val = t.last_sync_val.max(val);
                }
                MAPPED_FRAMES.hit();
                self.mapped_seen[0] += 1;
                note_fill(va, FILL_MAPPED, len);
                true
            }
            Err(e) => {
                FAILED.hit();
                host::log!("stream: texture {va:#x} written by the processor refused: {e}");
                false
            }
        }
    }

    /// Plan an XG linear-row upload under `wire_lock` without allocating staging (staging
    /// allocation runs off `wire_lock` in `RowsPlan::make()`).
    pub fn plan_rows(&mut self, va: u64, sub: u32) -> Option<RowsPlan> {
        let t = self.textures.get(&va).filter(|t| t.source.is_some())?;
        let (mips, slices) = (t.desc.MipLevels as u32, if t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { t.desc.DepthOrArraySize.max(1) as u32 });
        if sub >= mips * slices {
            return None;
        }
        let l = &t.levels[(sub % mips) as usize];
        let (res, desc, bpe) = (t.res.clone(), t.desc, t.pattern.bpe);
        let (fps, rows, total) = self.footprints(&desc, &[sub]);
        let bc = layout::element(desc.Format.0 as u32).is_some_and(|e| e.1);
        let fw = if bc { (fps[0].Footprint.Width as usize).div_ceil(4) } else { fps[0].Footprint.Width as usize };
        let bytes = l.w.min(fw) * bpe;
        Some(RowsPlan {
            device: self.device.clone(),
            staging: self.staging.clone(),
            orphans: self.orphans.clone(),
            va,
            total,
            fps,
            rows,
            what: What::Rows { va, sub, res, bytes, gfx_desc: None },
        })
    }

    /// Plan an XG linear-row upload into a texture `gfx` made itself (`res` at `va`) under
    /// `wire_lock` without allocating staging or copying rows (both run off `wire_lock` in
    /// `RowsPlan::make()` + `Job::fill_rows()`, then `finish_rows()` records `CopyTextureRegion`).
    pub fn plan_rows_gfx(&mut self, va: u64, res: &ID3D12Resource, sub: u32) -> Option<RowsPlan> {
        let desc = unsafe { res.GetDesc() };
        let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { desc.DepthOrArraySize.max(1) as u32 };
        let (bpe, bc) = layout::element(desc.Format.0 as u32)?;
        if sub >= desc.MipLevels as u32 * slices {
            return None;
        }
        let (fps, rows, total) = self.footprints(&desc, &[sub]);
        let fw = if bc { (fps[0].Footprint.Width as usize).div_ceil(4) } else { fps[0].Footprint.Width as usize };
        Some(RowsPlan {
            device: self.device.clone(),
            staging: self.staging.clone(),
            orphans: self.orphans.clone(),
            va,
            total,
            fps,
            rows,
            what: What::Rows { va, sub, res: res.clone(), bytes: fw * bpe, gfx_desc: Some(desc) },
        })
    }

    /// The pool's lock held: an upload for subresource `sub` of the processor-written texture
    /// at `va` (an XG copy of linear rows). None when no card texture of ours is there.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn begin_rows(&mut self, va: u64, sub: u32) -> Option<Job> {
        self.plan_rows(va, sub)?.make()
    }

    /// The XG computer copied linear rows into subresource `sub` of a texture gfx made itself at
    /// `va` (its resource `res`; no texture of stream's there): the rows go straight onto it, no
    /// console layout on the way (gate4u: a 128x72 R32 texture of 7 levels filled by XG copies
    /// that reached nothing on the card). False when its format or subresource is not read.
    ///
    /// # Safety
    /// `src` holds every row of that level at those pitches, for the length of the call.
    #[cfg_attr(not(test), allow(dead_code))]
    pub unsafe fn rows_into_gfx(&mut self, va: u64, res: &ID3D12Resource, sub: u32, src: *const u8, pitch: usize, plane: usize) -> bool {
        let Some(plan) = self.plan_rows_gfx(va, res, sub) else { return false };
        let Some(mut job) = plan.make() else { return false };
        // SAFETY: the caller vouches for `src`.
        unsafe { job.fill_rows(src, pitch, plane) };
        self.finish_rows(job)
    }

    /// The pool's lock held again: filled rows copied in, unless the texture was replaced.
    pub fn finish_rows(&mut self, j: Job) -> bool {
        let What::Rows { va, sub, res, gfx_desc, .. } = j.what else { unreachable!("finish_rows on a job that is not rows") };
        let len = j.len;
        if let Some(desc) = gfx_desc {
            return match self.copy_levels(&res, &[sub], j.up) {
                Ok(()) => {
                    GFX_ROWS.hit();
                    crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(&desc), 0, crate::ledger::Proof::None);
                    crate::ledger::note(va, "gfx's own texture, filled by XG row copies");
                    note_fill(va, FILL_ROWS, len);
                    true
                }
                Err(e) => {
                    FAILED.hit();
                    host::log!("stream: rows of gfx's texture {va:#x} refused: {e}");
                    false
                }
            };
        }
        if !self.textures.get(&va).is_some_and(|t| t.res == res) {
            self.stale_job();
            return false;
        }
        match self.copy_levels(&res, &[sub], j.up) {
            Ok(()) => {
                REWRITES.hit();
                note_fill(va, FILL_ROWS, len);
                true
            }
            Err(e) => {
                FAILED.hit();
                host::log!("stream: rows of written texture {va:#x} refused: {e}");
                false
            }
        }
    }

    fn finish_buffer(&mut self, range: u64, gpu: u64, len: u64, dst: ID3D12Resource, mut up: Upload) -> windows::core::Result<()> {
        let s = self.slot(OpenTouch::Res(dst.as_raw() as usize))?;
        let val = s.value;
        // A buffer in the common state is promoted to a copy destination by the copy and decays
        // back to common when the submission ends, ready for any queue to read.
        unsafe { s.list.CopyBufferRegion(&dst, 0, &up.buf, up.run.1, len) };
        self.submit_class(s, up.buf.clone(), false, host::frames::COPY_CLASS_BUFFER)?;
        up.submitted();
        self.retire_uploads.push_back((val, up.run));
        SENT.hit();
        SENT_BYTES.add(len);
        self.copies.insert(range, (gpu, len, dst, val));
        self.pending.push((range, val));
        self.on_card += len;
        Ok(())
    }

    fn finish_levels(&mut self, range: u64, va: u64, subs: &[u32], res: &ID3D12Resource, up: Upload, priority: bool) -> windows::core::Result<()> {
        let (reserved, last_sync, last_unmap) = {
            let t = &self.textures[&va];
            (t.reserved, t.last_sync_val, t.last_unmap_val)
        };
        let on_tex = self.tex.is_some();
        if on_tex {
            self.ensure_tex_after(res, last_sync, last_unmap);
        } else {
            self.ensure_sync_after(res, 0, last_unmap);
        }
        if reserved {
            // On the copy queue before the copy: the tiles are mapped when it writes them.
            for &sub in subs {
                self.give_memory_on(va, sub, on_tex)?;
            }
        }
        let len = up.len as u64;
        if on_tex {
            let val = self.copy_levels_on_tex(res, subs, up, priority)?;
            if let Some(t) = self.textures.get_mut(&va) {
                t.last_tex_val = t.last_tex_val.max(val);
            }
        } else {
            let val = self.copy_levels_class(res, subs, up, host::frames::COPY_CLASS_TEX_LEVELS)?;
            if let Some(t) = self.textures.get_mut(&va) {
                t.last_sync_val = t.last_sync_val.max(val);
            }
        }
        note_fill(va, FILL_LEVELS, len);
        let r = self.tex_ranges.get_mut(&range).unwrap();
        if !r.held {
            r.held = true;
            r.evicted = false;
            self.on_card += r.len;
            crate::ledger::held(va, r.len as i64);
        }
        Ok(())
    }

    /// The card texture for a texture the game describes at `va` (the base of the whole
    /// texture, X-376; D3D12_RESOURCE_DESC1 with the console's layout, X-346..X-349), made at
    /// once and registered as the address's home. Returns its ranges for the pool, (GPU
    /// address, length, id), ids from `id`: each level outside the mip tail, and each slice's
    /// tail block. Nothing for a texture gfx makes itself (render target, depth, unordered
    /// access) or one already made.
    pub fn texture(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1, id: &mut dyn FnMut(u64, u64) -> u64) -> Vec<(u64, u64, u64)> {
        self.texture_with(va, d, id, None)
    }

    /// The wire lock held, for a texture description at `va`: what `texture` will do. Nothing
    /// (the texture is there already), a card texture to make without the lock first (`Make`:
    /// its creation, CreateReservedResource or CreateCommittedResource, is what held the lock
    /// in a game thread's description: run 17, 13.8 s at that site), or all of it here.
    /// This card's `Known` (shared: wire reads it without the lock).
    pub(crate) fn known(&self) -> Known {
        self.known.clone()
    }

    /// Read-only residency summary for a streamed texture at `va`, used by `gfx`'s opt-in
    /// draw-input texture diagnostic (`VICTORY_DUMP_DRAW_TEX`).
    pub fn texture_diag(&self, va: u64) -> Option<String> {
        let t = self.textures.get(&va)?;
        let (mut held_n, mut ev_n) = (0u32, 0u32);
        let (mut held_mask, mut ev_mask) = (0u64, 0u64);
        for &rid in &t.ranges {
            if let Some(r) = self.tex_ranges.get(&rid) {
                if r.held {
                    held_n += 1;
                    for &s in &r.subs {
                        if s < 64 {
                            held_mask |= 1u64 << s;
                        }
                    }
                }
                if r.evicted {
                    ev_n += 1;
                    for &s in &r.subs {
                        if s < 64 {
                            ev_mask |= 1u64 << s;
                        }
                    }
                }
            }
        }
        let mut mapped_mask = 0u64;
        for &s in t.heaps.keys() {
            if s < 64 {
                mapped_mask |= 1u64 << s;
            }
        }
        Some(format!(
            "res={} mips={} ranges={} held={} ev={} hmask={:#x} emask={:#x} map={:#x} pack={} src={} small={} placed={}",
            t.reserved as u8,
            t.desc.MipLevels,
            t.ranges.len(),
            held_n,
            ev_n,
            held_mask,
            ev_mask,
            mapped_mask,
            !t.packed_heaps.is_empty() as u8,
            t.source.is_some() as u8,
            t.small.is_some() as u8,
            t.placed.is_some() as u8,
        ))
    }

    /// Publish `(va, d, min_mip)` into `Known` and re-check `mem::has_texture_home(va, res)` afterward
    /// so a concurrent `mem::clear_home` + `on_homes_changed` callback can never race ahead of `note`
    /// and leave a stale lock-free `Known` entry behind.
    fn note_known_if_homed(&self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32, res: &ID3D12Resource) {
        self.known.note(va, d, min_mip);
        if !mem::has_texture_home(va, res) {
            self.known.forget(va);
        }
    }

    fn note_known_replace_if_homed(&self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32, res: &ID3D12Resource) {
        self.known.replace(va, d, min_mip);
        if !mem::has_texture_home(va, res) {
            self.known.forget(va);
        }
    }

    /// Cached `layout::Shape::of` lookup so repeated streamed texture shapes avoid recomputing
    /// mip layouts and allocating `Vec<Level>` under `wire_lock`.
    fn cached_shape(&mut self, dim: i32, w: u64, h: u32, arrays: u16, mips: u16, fmt: u32, layout: u32, samples: u32) -> Option<(&'static Pattern, std::sync::Arc<[Level]>, usize, u32, crate::ledger::Proof)> {
        let key = (dim, w, h, arrays, mips, fmt, layout, samples);
        if let Some(hit) = self.shape_cache.get(&key) {
            return hit.clone();
        }
        let val = layout::Shape::of(dim, w, h, arrays, mips, fmt, layout, samples).map(|s| {
            s.reading_files();
            let p = proof(&s);
            let levels: std::sync::Arc<[Level]> = s.levels.into();
            (s.pattern, levels, s.slice, s.arrays, p)
        });
        if self.shape_cache.len() < 4096 {
            self.shape_cache.insert(key, val.clone());
        }
        val
    }

    /// Return any unconsumed off-lock `Premade` (releasing its reserved `small_tiles` /
    /// `placed_tiles` run and dropping the unused `ID3D12Resource`).
    fn return_premade(&mut self, premade: Option<Premade>) {
        let Some(p) = premade else { return };
        match p.kind {
            PremadeKind::Reserved(r) | PremadeKind::Committed(r) => {
                self.dropper.send_one(r.into());
            }
            PremadeKind::CommittedWritten { res, upload, .. } => {
                drop(upload);
                self.dropper.send_one(res.into());
            }
            PremadeKind::NotReadable => {}
            PremadeKind::SmallPlaced { res, run: (c, at, units) } => {
                drop(res);
                self.small_tiles.give(c, at, units);
            }
            PremadeKind::Placed64k { res, run: (c, at, tiles) } => {
                drop(res);
                self.placed_tiles.give(c, at, tiles);
            }
        }
    }

    pub fn texture_premake(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1) -> Pre {
        self.texture_premake_mip(va, d, 0)
    }

    pub fn texture_premake_mip(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32) -> Pre {
        if d.Flags.0 & 7 != 0 {
            return Pre::Here;
        }
        let game = (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1));
        if let Some(t) = self.textures.get(&va) {
            let same = same_texture(&t.desc, t.game, game, d);
            let sub_m = if same { None } else { sub_chain(t, game, d) };
            if same || sub_m.is_some() {
                let eff_min = if mip_gate_on() {
                    sub_m.unwrap_or(0).saturating_add(min_mip).min(t.desc.MipLevels.saturating_sub(1) as u32)
                } else {
                    0
                };
                if (t.reserved || t.placed.is_some()) && eff_min < t.min_mip_seen {
                    return Pre::Here;
                }
                if mem::has_texture_home(va, &t.res) {
                    self.note_known_if_homed(va, d, min_mip, &t.res);
                    return Pre::Nothing;
                }
                return Pre::Here;
            }
        }
        let desc = card_desc(d);
        if let Some(units) = self.small_fits(&desc) {
            if let Some((c, at)) = self.small_tiles.take(units, 1) {
                if self.small_tiles.free_now() < SMALL_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                let heap = self.small_heaps[c].as_ref().expect("a run's heap is held while the run is").clone();
                return Pre::Make(PreMake {
                    device: self.device.clone(),
                    desc,
                    kind: PreMakeKind::SmallPlaced { heap, run: (c, at, units) },
                });
            }
            return Pre::Heap(PreHeap {
                device: self.device.clone(),
                tiles: self.small_tiles.chunk_for(units).div_ceil(16),
                need: units,
                placed: false,
            });
        }
        let reservable_2d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && (desc.DepthOrArraySize == 1 || desc.MipLevels > 1);
        // (Whether a 2D texture is placed only for a free run of a held heap: counted where its
        // run is taken, here for one made ahead and in `texture` for one made there.)
        let fit_2d = if reservable_2d { self.small_2d_placed_fit(&desc) } else { None };
        let placed_tiles = if reservable_2d { fit_2d.map(|(tiles, _)| tiles) } else { self.placed_fits(&desc) };
        if reservable_2d && placed_tiles.is_none() {
            if self.free_reserved.get(&reserved_key(&desc)).is_some_and(|v| !v.is_empty()) {
                return Pre::Here;
            }
            return Pre::Make(PreMake { device: self.device.clone(), desc: reserved_desc(&desc), kind: PreMakeKind::Reserved });
        }
        if let Some(tiles) = placed_tiles {
            if let Some((c, at)) = self.placed_tiles.take(tiles, 1) {
                if self.placed_tiles.free_now() < TILE_CHUNK / 2 {
                    HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
                }
                if fit_2d.is_some_and(|(_, reused)| reused) {
                    PLACED_2D_REUSED.hit();
                }
                let heap = self.placed_heaps[c].as_ref().expect("a run's heap is held while the run is").clone();
                return Pre::Make(PreMake {
                    device: self.device.clone(),
                    desc,
                    kind: PreMakeKind::Placed64k { heap, run: (c, at, tiles) },
                });
            }
            return Pre::Heap(PreHeap {
                device: self.device.clone(),
                tiles: self.placed_tiles.chunk_for(tiles),
                need: tiles,
                placed: true,
            });
        }
        Pre::Make(PreMake { device: self.device.clone(), desc, kind: PreMakeKind::Committed })
    }

    /// `texture`, with a card texture made without the lock (`premade`), used if it is what
    /// this description needs here and now (else let go, and made here).
    pub fn texture_with(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1, id: &mut dyn FnMut(u64, u64) -> u64, premade: Option<Premade>) -> Vec<(u64, u64, u64)> {
        self.texture_with_mip(va, d, 0, id, premade)
    }

    pub fn texture_with_mip(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1, min_mip: u32, id: &mut dyn FnMut(u64, u64) -> u64, mut premade: Option<Premade>) -> Vec<(u64, u64, u64)> {
        if d.Flags.0 & 7 != 0 {
            self.return_premade(premade);
            crate::ledger::made(va, crate::ledger::Route::CardWritten, desc_tuple(d), 0, crate::ledger::Proof::None);
            self.give_way(va);
            return Vec::new();
        }
        let game = (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1));
        let existing = self.textures.get(&va).and_then(|t| {
            let same = same_texture(&t.desc, t.game, game, d);
            let sub_m = if same { None } else { sub_chain(t, game, d) };
            (same || sub_m.is_some()).then(|| {
                let eff_min = if mip_gate_on() {
                    sub_m.unwrap_or(0).saturating_add(min_mip).min(t.desc.MipLevels.saturating_sub(1) as u32)
                } else {
                    0
                };
                (sub_m.is_some(), eff_min, t.len as usize, t.res.clone())
            })
        });
        if let Some((sub, eff_min, len, res)) = existing {
            self.return_premade(premade);
            if sub {
                SUB_CHAINS.hit();
            }
            if !mem::has_texture_home(va, &res) {
                if mem::has_any_texture_home(va) {
                    // Another crate (e.g. gfx's render target / composite texture) now owns
                    // `va`: never clobber its home with our stale streamed texture.
                    REHOME_SKIPPED_FOREIGN.hit();
                    self.drop_texture_inner(va, false);
                    return Vec::new();
                }
                mem::set_home(va as usize, len, &res, 0);
                REHOMED.hit();
            }
            // Lazily unlock any upper mip ranges previously gated by a coarser `MostDetailedMip`.
            let mut unlocked = Vec::new();
            if let Some(t) = self.textures.get_mut(&va) {
                if (t.reserved || t.placed.is_some()) && eff_min < t.min_mip_seen {
                    let old_min = t.min_mip_seen;
                    t.min_mip_seen = eff_min;
                    let mips = t.levels.len() as u32;
                    let slices = t.desc.DepthOrArraySize.max(1) as u32;
                    let slice_bytes = t.slice_bytes;
                    let volume = t.levels.first().is_some_and(|l| l.zplane > 0);
                    if !volume {
                        for a in 0..slices {
                            let base = va + a as u64 * slice_bytes;
                            for i in eff_min..old_min.min(mips) {
                                let l = &t.levels[i as usize];
                                if l.tail.is_none() {
                                    let gpu = base + l.start as u64;
                                    let rlen = l.len as u64;
                                    let r = id(gpu, rlen);
                                    unlocked.push((gpu, rlen, r));
                                    t.ranges.push(r);
                                    self.tex_ranges.insert(
                                        r,
                                        TexRange { tex: va, subs: vec![a * mips + i], len: rlen, held: false, evicted: false },
                                    );
                                    PHANTOM_MIPS_UNLOCKED.hit();
                                }
                            }
                        }
                    }
                }
            }
            self.note_known_if_homed(va, d, min_mip, &res);
            return unlocked;
        }
        if self.textures.contains_key(&va) {
            REMADE.hit();
        }
        self.drop_texture(va);
        let (w, h, arrays) = (d.Width as usize, d.Height as usize, d.DepthOrArraySize.max(1));
        let mips = if d.MipLevels == 0 { w.max(h).max(1).ilog2() + 1 } else { d.MipLevels as u32 };
        // exe: X-348, X-376, X-396. The game's own texture path passes Layout 0 (UNKNOWN) for a
        // swizzled texture; the bytes are in the header's mode (byte +8), which this call does
        // not carry. Every streamed texture of the game's measured (about 990) is 4KB_S, so
        // UNKNOWN reads as that (inferred, counted).
        let layout = match d.Layout.0 as u32 {
            0 => {
                UNKNOWN_AS_4KB_S.hit();
                0x105
            }
            l => l,
        };
        let read = self.cached_shape(d.Dimension.0, d.Width, d.Height, arrays, mips as u16, d.Format.0 as u32, layout, d.SampleDesc.Count).map(|(pattern, levels, slice, slices, p)| {
            (pattern, (levels, slice), slices, p)
        });
        let desc = card_desc(d);
        debug_assert_eq!((desc.DepthOrArraySize, desc.MipLevels as u32), (arrays, mips));
        let Some((pattern, (levels, slice), slices, proven)) = read else {
            self.return_premade(premade);
            crate::ledger::made(va, crate::ledger::Route::Streamed, desc_tuple(d), 0, crate::ledger::Proof::NotRead);
            host::log!("stream: texture at {va:#x} not read: dim {} {}x{}x{} levels {} format {} layout {:#x} samples {}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0, d.SampleDesc.Count);
            host::stub!("stream: a streamed texture whose layout or format is not read (an empty card texture is its home)");
            if let Ok(t) = self.committed(&desc) {
                mem::set_home(va as usize, 1, &t, 0);
                self.let_go(t);
            }
            return Vec::new();
        };
        let len = slice as u64 * slices as u64;
        // Consume a matching off-lock `SmallPlaced` / `Placed64k` texture before falling back to
        // inline placement under `wire_lock`.
        let offered = premade.is_some();
        let mut premade_used = false;
        let small = match premade.take() {
            Some(Premade { desc: pd, kind: PremadeKind::SmallPlaced { res: Some(r), run } }) if pd == desc => {
                premade_used = true;
                Some((r, run))
            }
            Some(Premade { kind: PremadeKind::SmallPlaced { res, run: (c, at, units) }, .. }) => {
                drop(res);
                self.small_tiles.give(c, at, units);
                self.small(&desc)
            }
            other => {
                premade = other;
                self.small(&desc)
            }
        };
        let reservable_2d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && (slices == 1 || mips > 1);
        // A texture made ahead in a placed run is used as it is: the run is its own already, and
        // the question asked again (headroom may have moved, the run is no longer free) would turn
        // it down and waste both.
        let premade_2d = matches!(&premade, Some(Premade { desc: pd, kind: PremadeKind::Placed64k { res: Some(_), .. } }) if *pd == desc);
        let fit_2d = if small.is_none() && reservable_2d && !premade_2d { self.small_2d_placed_fit(&desc) } else { None };
        let small_2d_placed = small.is_none() && reservable_2d && (premade_2d || fit_2d.is_some());
        let want_reserved = small.is_none() && reservable_2d && !small_2d_placed;
        let placed = if small.is_none() && !want_reserved {
            let p = match premade.take() {
                Some(Premade { desc: pd, kind: PremadeKind::Placed64k { res: Some(r), run } }) if pd == desc => {
                    premade_used = true;
                    Some((r, run))
                }
                Some(Premade { kind: PremadeKind::Placed64k { res, run: (c, at, tiles) }, .. }) => {
                    drop(res);
                    self.placed_tiles.give(c, at, tiles);
                    self.placed(&desc)
                }
                other => {
                    premade = other;
                    self.placed(&desc)
                }
            };
            if p.is_some() && small_2d_placed {
                PLACED_2D_MADE.hit();
                if fit_2d.is_some_and(|(_, reused)| reused) {
                    PLACED_2D_REUSED.hit();
                }
            }
            p
        } else {
            None
        };
        // Reserved or committed texture made off-lock, if still wanted here; else return any
        // leftover `premade` cleanly (releasing its run if it was a placed variant).
        let mut premade_rc: Option<ID3D12Resource> = None;
        if let Some(p) = premade.take() {
            match p.kind {
                PremadeKind::Reserved(r) if reserved_key(&p.desc) == reserved_key(&desc) && small.is_none() && placed.is_none() && want_reserved => {
                    premade_used = true;
                    premade_rc = Some(r);
                }
                PremadeKind::Committed(r) if p.desc == desc && small.is_none() && placed.is_none() && !want_reserved => {
                    premade_used = true;
                    premade_rc = Some(r);
                }
                other => {
                    self.return_premade(Some(Premade { desc: p.desc, kind: other }));
                }
            }
        }
        if premade_used {
            PREMADE.hit();
        } else if offered {
            PREMADE_UNUSED.hit();
        }
        let reserved = if want_reserved {
            premade_rc.take().or_else(|| {
                let k = reserved_key(&desc);
                if let Some(res) = self.free_reserved.get_mut(&k).and_then(Vec::pop) {
                    self.free_reserved_count -= 1;
                    RESERVED_REUSED.hit();
                    Some(res)
                } else {
                    RESERVED_CREATED.hit();
                    self.reserved(&desc).ok()
                }
            })
        } else {
            None
        };
        let small_run = small.as_ref().map(|s| s.1);
        let placed_run = placed.as_ref().map(|s| s.1);
        let committed = premade_rc.take().map(|res| {
            mem::ledger::resource("stream: textures", &res);
            Ok(res)
        });
        let (res, reserved) = match (small, placed, reserved) {
            (Some((r, _)), _, _) => (r, false),
            (None, Some((r, _)), _) => (r, false),
            (None, None, Some(r)) => (r, true),
            (None, None, None) => match committed.unwrap_or_else(|| self.committed(&desc)) {
                Ok(r) => (r, false),
                Err(e) => {
                    FAILED.hit();
                    crate::ledger::made(va, crate::ledger::Route::Streamed, desc_tuple(d), len, proven);
                    crate::ledger::note(va, "the card refused the texture");
                    host::log!("stream: texture at {va:#x} ({w}x{h} format {}) refused: {e}", d.Format.0);
                    return Vec::new();
                }
            },
        };
        if reserved {
            TEX_MADE.hit();
            if slices > 1 {
                RESERVED_ARRAYS_MADE.hit();
            }
            self.note_reserved_seen(&desc);
        } else {
            TEX_WHOLE.hit();
        }
        let (mips, subs) = (levels.len() as u32, levels.len() as u32 * slices);
        let t0 = std::time::Instant::now();
        let (tiling, packed) = if reserved {
            let tkey = (desc.Dimension.0, reserved_key(&desc));
            if let Some((cached_packed, cached_tiling)) = self.tiling_cache.get(&tkey) {
                (cached_tiling.clone(), *cached_packed)
            } else {
                let mut tiling = vec![D3D12_SUBRESOURCE_TILING::default(); subs as usize];
                let mut packed = D3D12_PACKED_MIP_INFO::default();
                let mut n = subs;
                unsafe { self.device.GetResourceTiling(&res, None, Some(&mut packed), None, Some(&mut n), 0, tiling.as_mut_ptr()) };
                if self.tiling_cache.len() < 4096 {
                    self.tiling_cache.insert(tkey, (packed, tiling.clone()));
                }
                (tiling, packed)
            }
        } else {
            (Vec::new(), D3D12_PACKED_MIP_INFO::default())
        };
        let t1 = std::time::Instant::now();
        mem::set_home(va as usize, len as usize, &res, 0);
        host::meter::count("stream: a texture description under the wire lock, microseconds: of the first, the tiling asked of Direct3D", (t1 - t0).as_micros() as u64, false);
        host::meter::count("stream: a texture description under the wire lock, microseconds: of the first, the home set (mem, and gfx's views at the address)", t1.elapsed().as_micros() as u64, false);
        let block = pattern.block_bytes() as u64;
        let mut ranges = Vec::new();
        // A volume's mip chain lies in block planes, every level's planes among the others'
        // (layout::volume_chain): one range of the whole volume carries all its levels.
        let volume = levels.first().is_some_and(|l| l.zplane > 0);
        let init_min_mip = if (reserved || placed_run.is_some()) && !volume && mip_gate_on() {
            min_mip.min(mips.saturating_sub(1))
        } else {
            0
        };
        if volume {
            let r = id(va, len);
            ranges.push((va, len, r));
            self.tex_ranges.insert(r, TexRange { tex: va, subs: (0..mips).collect(), len, held: false, evicted: false });
        }
        for a in (0..slices).filter(|_| !volume) {
            let base = va + a as u64 * slice as u64;
            let tail: Vec<u32> = (0..mips).filter(|&i| levels[i as usize].tail.is_some()).map(|i| a * mips + i).collect();
            if !tail.is_empty() {
                let r = id(base, block);
                ranges.push((base, block, r));
                self.tex_ranges.insert(r, TexRange { tex: va, subs: tail, len: block, held: false, evicted: false });
            }
            for (i, l) in levels.iter().enumerate().filter(|(_, l)| l.tail.is_none()) {
                if (i as u32) < init_min_mip {
                    PHANTOM_MIPS_GATED.hit();
                    continue;
                }
                let gpu = base + l.start as u64;
                let r = id(gpu, l.len as u64);
                ranges.push((gpu, l.len as u64, r));
                self.tex_ranges.insert(r, TexRange { tex: va, subs: vec![a * mips + i as u32], len: l.len as u64, held: false, evicted: false });
            }
        }
        let ids = ranges.iter().map(|r| r.2).collect();
        note_fill(va, MADE_POOL, len);
        crate::ledger::made(va, crate::ledger::Route::Streamed, desc_tuple(d), len, proven);
        let homed_res = res.clone();
        let tex_desc = if reserved { reserved_desc(&desc) } else { desc };
        self.textures.insert(va, Tex { res, desc: tex_desc, game, len, slice_bytes: slice as u64, min_mip_seen: init_min_mip, pattern, levels, reserved, tiling, packed, heaps: HashMap::new(), packed_heaps: HashMap::new(), packed_by: HashMap::new(), source: None, ranges: ids, small: small_run, placed: placed_run, last_sync_val: 0, last_tex_val: 0, last_unmap_val: 0, base_unmapped: false });
        let base_tile = va & !(crate::pool::TILE - 1);
        self.tex_by_base_tile.entry(base_tile).or_default().push(va);
        self.note_known_replace_if_homed(va, d, min_mip, &homed_res);
        ranges
    }

    #[inline]
    fn tex_index_add(&mut self, va: u64, slot: TexSlot, runs: &[Run]) {
        for &(c, _, k) in runs {
            if self.tex_chunk_live.len() <= c {
                self.tex_chunk_live.resize(c + 1, 0);
                self.tex_chunk_items.resize_with(c + 1, HashSet::new);
            }
            self.tex_chunk_live[c] = self.tex_chunk_live[c].saturating_add(k);
            self.tex_chunk_items[c].insert((va, slot));
        }
    }

    #[inline]
    fn tex_index_remove(&mut self, va: u64, slot: TexSlot, runs: &[Run]) {
        for &(c, _, k) in runs {
            if let Some(live) = self.tex_chunk_live.get_mut(c) {
                *live = live.saturating_sub(k);
            }
            if let Some(items) = self.tex_chunk_items.get_mut(c) {
                items.remove(&(va, slot));
            }
        }
    }

    /// Evict a streamed texture whose base tile left the GPU view and which has 0 held ranges,
    /// queueing its forgotten range IDs in `evicted_pending` for immediate `Pool::forget`.
    fn evict_unmapped_texture(&mut self, va: u64) {
        let Some(ids) = self.textures.get(&va).map(|t| t.ranges.clone()) else { return };
        EVICTED_ON_UNMAP.hit();
        self.drop_texture(va);
        self.evicted_pending.extend(ids);
    }

    /// A card texture, castable to every format of its size class (the console views a texture
    /// in any format of the same size: gfx::castable_formats).
    fn committed(&self, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<ID3D12Resource> {
        let r = make_committed(&self.device, desc)?;
        mem::ledger::resource("stream: textures", &r);
        Ok(r)
    }

    /// A reserved card texture (memory per level), castable as `committed`.
    fn reserved(&self, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<ID3D12Resource> {
        make_reserved(&self.device, desc)
    }

    /// The game makes a target, depth or shader-written texture at `va`, where a texture of
    /// ours is (the game reused the memory): ours goes, and with it the address's home, so gfx
    /// makes the game's resource with its flags. Run 21: gfx took our 1024x1024 format 28
    /// texture (no target flag) for the game's render target there; its view was made null and a
    /// clear on it removed the run (Direct3D 646).
    fn give_way(&mut self, va: u64) {
        if self.textures.contains_key(&va) {
            GAVE_WAY.hit();
            self.drop_texture(va);
        }
    }

    /// A texture at `va` replaced by another: its ranges are forgotten (`take_forgotten`), its
    /// memory goes at the next fence.
    fn drop_texture(&mut self, va: u64) {
        self.drop_texture_inner(va, true);
    }

    fn drop_texture_inner(&mut self, va: u64, clear_mem: bool) {
        self.known.forget(va);
        let Some(t) = self.textures.remove(&va) else { return };
        if t.source.is_none() {
            let base_tile = va & !(crate::pool::TILE - 1);
            if let Some(v) = self.tex_by_base_tile.get_mut(&base_tile) {
                v.retain(|&x| x != va);
                if v.is_empty() {
                    self.tex_by_base_tile.remove(&base_tile);
                }
            }
        }
        crate::ledger::released(va);
        for &id in &t.ranges {
            if let Some(r) = self.tex_ranges.remove(&id).filter(|r| r.held) {
                self.on_card -= r.len;
            }
            self.tickets.remove(&id);
            self.forgotten.push(id);
        }
        if clear_mem {
            mem::clear_home(va as usize, t.len as usize);
        }
        let mut retire_fences = FenceVals {
            sync: t.last_sync_val,
            tex: t.last_tex_val,
            unmap: t.last_unmap_val,
        };
        if t.reserved {
            if t.heaps.is_empty() && t.packed_heaps.is_empty() {
                DROP_EMPTY_SKIPPED.hit();
                if t.last_sync_val > 0 {
                    self.flush_if_open_res(&t.res);
                }
                if t.last_tex_val > 0 {
                    self.flush_if_open_tex_res(&t.res);
                }
            } else {
                // Every tile mapped away first: its heap may be given up before the resource goes
                // (after any copy into `t.res` on `q_sync` or `q_tex` has completed).
                self.ensure_unmap_after(&t.res, t.last_sync_val, t.last_tex_val);
                let uval = self.push_unmap_tile(crate::submit::Op::Tiles {
                    res: t.res.clone(),
                    region: None,
                    heap: None,
                    start: 0,
                    linear_span: None,
                });
                if uval != 0 {
                    retire_fences.unmap = retire_fences.unmap.max(uval);
                } else {
                    retire_fences.sync = retire_fences.sync.max(self.value + 1);
                }
            }
            if self.retire_reserved.len() + self.hold_retire.reserved.len() < MAX_RESERVED_POOL {
                self.hold_retire.reserved.push((retire_fences, reserved_key(&t.desc), t.res));
            } else {
                self.let_go(t.res);
            }
        } else {
            if t.last_sync_val > 0 {
                self.flush_if_open_res(&t.res);
            }
            if t.last_tex_val > 0 {
                self.flush_if_open_tex_res(&t.res);
            }
            self.let_go(t.res);
        }
        if let Some(run) = t.small {
            self.hold_retire.small.push((retire_fences, run));
        }
        if let Some(run) = t.placed {
            self.hold_retire.placed.push((retire_fences, run));
        }
        for (sub, runs) in t.heaps {
            self.tex_index_remove(va, TexSlot::Std(sub), &runs);
            for run in runs {
                self.retire_tile_fences(retire_fences, run);
            }
        }
        for (slice, runs) in t.packed_heaps {
            self.tex_index_remove(va, TexSlot::Packed(slice), &runs);
            for run in runs {
                self.retire_tile_fences(retire_fences, run);
            }
        }
    }

    /// Subresource-local tile coordinate at linear tile offset `off` within `sub`.
    /// Standard mips use 3D `(X, Y, Z)` within `(w, h, d)` of `sub`; packed mips use
    /// `(X = off, Y = 0, Z = 0)` on the first packed subresource (D3D12 spec).
    fn tile_coord(sub: u32, packed: bool, w: u32, h: u32, off: u32) -> D3D12_TILED_RESOURCE_COORDINATE {
        if packed {
            D3D12_TILED_RESOURCE_COORDINATE { X: off, Y: 0, Z: 0, Subresource: sub }
        } else {
            let w = w.max(1);
            let h = h.max(1);
            let wh = w * h;
            D3D12_TILED_RESOURCE_COORDINATE { X: off % w, Y: (off / w) % h, Z: off / wh, Subresource: sub }
        }
    }

    #[cfg(test)]
    fn map_tiles(&mut self, res: &ID3D12Resource, sub: u32, packed: bool, w: u32, h: u32, n: u32, runs: Option<&[Run]>) {
        self.map_tiles_on(res, sub, packed, w, h, n, runs, false, false);
    }

    /// Card memory for `n` tiles of `res` subresource `sub` (standard mip of width `w` x height `h`
    /// tiles, or packed mip region when `packed`): the pieces `runs`, in order (None: take it back
    /// on the same queue `on_tex` when `use_unmap_q` is false, or on `q_unmap` when true).
    /// Returns the `unmap_fence` value covering the unmap when routed to `q_unmap` (0 otherwise).
    fn map_tiles_on(
        &mut self,
        res: &ID3D12Resource,
        sub: u32,
        packed: bool,
        w: u32,
        h: u32,
        n: u32,
        runs: Option<&[Run]>,
        on_tex: bool,
        use_unmap_q: bool,
    ) -> u64 {
        if n == 0 {
            return 0;
        }
        let Some(runs) = runs else {
            let at = D3D12_TILED_RESOURCE_COORDINATE { X: 0, Y: 0, Z: 0, Subresource: sub };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: n, ..Default::default() };
            let op = crate::submit::Op::Tiles {
                res: res.clone(),
                region: Some((at, size)),
                heap: None,
                start: 0,
                linear_span: Some((0, n)),
            };
            if use_unmap_q {
                return self.push_unmap_tile(op);
            }
            if on_tex {
                if let Some(tq) = self.tex.as_mut() {
                    tq.tile_buf.push(op);
                    return 0;
                }
            }
            self.flush_if_open_res(res);
            self.push_tile(op);
            return 0;
        };
        let mut off = 0u32;
        let run_count = runs.len() as u32;
        for &(c, s, k) in runs {
            let k = k as u32;
            let at = Self::tile_coord(sub, packed, w, h, off);
            let size = D3D12_TILE_REGION_SIZE { NumTiles: k, ..Default::default() };
            let heap = self.tile_heaps[c].clone().expect("a run's heap is held while the run is");
            let op = crate::submit::Op::Tiles {
                res: res.clone(),
                region: Some((at, size)),
                heap: Some(heap),
                start: s as u32,
                linear_span: Some((off, off + k)),
            };
            if on_tex {
                if let Some(tq) = self.tex.as_mut() {
                    tq.tile_buf.push(op);
                } else {
                    self.push_tile(op);
                }
            } else {
                self.push_tile(op);
            }
            off += k;
        }
        debug_assert_eq!(off, n);
        if on_tex {
            if let Some(tq) = self.tex.as_mut() {
                tq.open_tiles = tq.open_tiles.saturating_add(n);
                tq.open_tile_ops = tq.open_tile_ops.saturating_add(run_count);
                tq.pacer.note_open(n as u64, run_count as u64, 0);
            } else {
                self.open_tiles = self.open_tiles.saturating_add(n);
            }
        } else {
            self.open_tiles = self.open_tiles.saturating_add(n);
        }
        0
    }

    /// `n` tiles of card memory in pieces from the lowest tile heaps (one made if too few are
    /// free): no tile is left unused between levels, and high heaps empty out to be given up.
    #[cfg_attr(not(test), allow(dead_code))]
    fn tile_run(&mut self, n: u32) -> windows::core::Result<Vec<Run>> {
        self.tile_run_prefer(n, None)
    }

    /// Like `tile_run`, preferring `prefer_chunk` when it is non-draining and has room so
    /// multiple mip levels of the same reserved texture share one `ID3D12Heap`.
    fn tile_run_prefer(&mut self, n: u32, prefer_chunk: Option<usize>) -> windows::core::Result<Vec<Run>> {
        let n = n as u64;
        if let Some(p) = self.tiles.take_pieces_prefer(n, prefer_chunk) {
            if self.tiles.free_now() < TILE_CHUNK / 2 {
                HEAPS_LOW.store(true, std::sync::atomic::Ordering::Release);
            }
            return Ok(p);
        }
        let size = self.tiles.chunk_for(n - self.tiles.free_now());
        self.tile_heaps.push(Some(self.heap(size)?));
        TILE_HEAPS.hit();
        self.tiles.add(size);
        self.tex_chunk_live.push(0);
        self.tex_chunk_items.push(HashSet::new());
        Ok(self.tiles.take_pieces(n).expect("a new heap holds the rest"))
    }

    fn heap(&self, tiles: u64) -> windows::core::Result<ID3D12Heap> {
        self.heap_of(tiles, TEXTURE_TILES)
    }

    fn heap_of(&self, tiles: u64, flags: D3D12_HEAP_FLAGS) -> windows::core::Result<ID3D12Heap> {
        HEAPS_INLINE.hit();
        #[cfg(test)]
        self.heaps_inline.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        make_heap(&self.device, tiles, flags)
    }

    /// e3: what heaps to make ahead (off the lock, by wire's flusher): (device, tile heap
    /// tiles if the texture tiles run low, window heap tiles if the window's run low). Low is
    /// under half a heap free, so a heap made ahead never meets another wholly free one and is
    /// never given straight back (`release_empty` keeps the lowest empty heap).
    pub fn heaps_wanted(&self) -> (ID3D12Device, Option<u64>, Option<u64>) {
        let over = OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| t.elapsed().as_secs() < 2);
        let low = |r: &Runs, any: bool| (!over && any && r.free_now() < TILE_CHUNK / 2).then(|| r.chunk_for(1));
        (self.device.clone(), low(&self.tiles, !self.tile_heaps.is_empty()), low(&self.page_tiles, self.window.is_some()))
    }

    /// Small-texture heap to make ahead off `wire_lock` (returned in 64 KiB tiles) when
    /// `small_tiles` drops below half a 64 MiB chunk.
    pub fn small_heap_wanted(&self) -> Option<(ID3D12Device, u64)> {
        let over = OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| t.elapsed().as_secs() < 2);
        (!over && self.small_ok && !self.small_heaps.is_empty() && self.small_tiles.free_now() < SMALL_CHUNK / 2)
            .then(|| (self.device.clone(), self.small_tiles.chunk_for(1).div_ceil(16)))
    }

    /// 64 KiB placed-texture heap to make ahead off `wire_lock` (returned in 64 KiB tiles) when
    /// `placed_tiles` drops below half a 64 MiB chunk.
    pub fn placed_heap_wanted(&self) -> Option<(ID3D12Device, u64)> {
        let over = OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| t.elapsed().as_secs() < 2);
        (!over && self.placed_ok && !self.placed_heaps.is_empty() && self.placed_tiles.free_now() < TILE_CHUNK / 2)
            .then(|| (self.device.clone(), self.placed_tiles.chunk_for(1)))
    }

    /// Over the card's budget (mem's giver, on the flusher): every wholly free heap goes, the
    /// spares too (texture tiles, the window's, small textures'). A heap is wholly free only
    /// when every run in it came back, and a run comes back only once the copy queue and the
    /// game's lists are past its last use (`reclaim`): no mapped tile, no placed texture, no
    /// copy in flight. Returns `(bytes_released, dropped_heaps)` so callers can drop the
    /// `ID3D12Heap` COM objects outside the wire lock.
    /// Over the card's budget (mem's giver, on the flusher): releases every wholly free heap
    /// immediately (returned so the caller drops `ID3D12Heap`s off `wire_lock`) and optionally
    /// plans a bounded over-budget compaction pass so missing scratch shells are created off-lock
    /// before `run_over_budget_compact`.
    pub(crate) fn give_spares_and_plan_compact(&mut self) -> (u64, Vec<ID3D12Heap>, Option<CompactPlan>) {
        let (bytes, dropped) = self.release_all_free_heaps();
        let plan = if compact_on() && !self.compacting && self.last_empty_compact.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(500)) {
            self.last_compact = Some(std::time::Instant::now());
            let shells = self.plan_compact_shells(2, 3, 0, OVER_BUDGET_MAX_TEX_ITEMS);
            let need_win_buf = self.window.is_some() && self.compact_buf.is_none();
            Some(CompactPlan { device: self.device.clone(), shells, need_win_buf, do_tex: true, do_win: true })
        } else {
            None
        };
        (bytes, dropped, plan)
    }

    /// Runs a bounded over-budget compaction pass after the flusher pre-created any missing
    /// scratch shells off `wire_lock`, setting a 500 ms backoff if 0 tiles moved.
    pub(crate) fn run_over_budget_compact(&mut self, premade_shells: Vec<(D3D12_RESOURCE_DESC, ID3D12Resource)>, premade_buf: Option<ID3D12Resource>) -> u64 {
        self.install_premade_compact(premade_shells, premade_buf);
        let moved = self.compact_heaps_bounded(2, 3, 0, OVER_BUDGET_MAX_TEX_ITEMS, OVER_BUDGET_MAX_WIN_TILES, true, true, false, Some(COMPACT_LOCK_BUDGET));
        if moved == 0 {
            self.last_empty_compact = Some(std::time::Instant::now());
        } else {
            self.last_empty_compact = None;
        }
        moved
    }

    fn release_all_free_heaps(&mut self) -> (u64, Vec<ID3D12Heap>) {
        self.reclaim();
        // What the heaps hold unused at this ask, before anything goes (a line every five seconds).
        static LINE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        let mut line = LINE.lock().unwrap_or_else(|e| e.into_inner());
        if line.is_none_or(|t| t.elapsed().as_secs() >= 5) {
            *line = Some(std::time::Instant::now());
            host::log!("stream: over the card's budget, tile heaps: {}", self.fill_line());
        }
        drop(line);
        let mut bytes = 0;
        let mut dropped = Vec::new();
        for (c, n) in self.tiles.release_empties(0) {
            if let Some(h) = self.tile_heaps[c].take() {
                dropped.push(h);
            }
            bytes += n * crate::pool::TILE;
        }
        for (c, n) in self.page_tiles.release_empties(0) {
            if let Some(h) = self.page_heaps[c].take() {
                dropped.push(h);
            }
            bytes += n * crate::pool::TILE;
        }
        for (c, n) in self.small_tiles.release_empties(0) {
            if let Some(h) = self.small_heaps[c].take() {
                dropped.push(h);
            }
            bytes += n * 4096;
        }
        for (c, n) in self.placed_tiles.release_empties(0) {
            if let Some(h) = self.placed_heaps[c].take() {
                dropped.push(h);
            }
            bytes += n * crate::pool::TILE;
        }
        SPARES_GIVEN.add(bytes);
        (bytes, dropped)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn give_spares_with_drops(&mut self) -> (u64, Vec<ID3D12Heap>) {
        self.give_spares_inner(compact_on())
    }

    fn give_spares_inner(&mut self, do_compact: bool) -> (u64, Vec<ID3D12Heap>) {
        let (bytes, dropped) = self.release_all_free_heaps();
        if do_compact && !self.compacting && self.last_empty_compact.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(500)) {
            self.last_compact = Some(std::time::Instant::now());
            let moved = self.compact_heaps(4, 3, 0);
            if moved == 0 {
                self.last_empty_compact = Some(std::time::Instant::now());
            } else {
                self.last_empty_compact = None;
            }
        }
        (bytes, dropped)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn give_spares(&mut self) -> u64 {
        self.give_spares_with_drops().0
    }

    /// Take or (when `allow_inline` is true) create one 0-VRAM reserved texture destination shell
    /// matching `desc` for card-to-card compaction (copying directly from the live `t.res` into
    /// `dst` cuts scratch shells and `UpdateTileMappings` in half). Bounded background passes
    /// pass `allow_inline = false` so a shell pool miss skips the item instead of calling
    /// `CreateReservedResource2` under `wire_lock`.
    fn take_compact_shell(&mut self, desc: &D3D12_RESOURCE_DESC, allow_inline: bool) -> windows::core::Result<Option<ID3D12Resource>> {
        let k = reserved_key(desc);
        if let Some(res) = self.free_reserved.get_mut(&k).and_then(Vec::pop) {
            self.free_reserved_count -= 1;
            RESERVED_REUSED.hit();
            return Ok(Some(res));
        }
        if !allow_inline {
            COMPACT_SHELLS_SKIPPED.hit();
            return Ok(None);
        }
        RESERVED_CREATED.hit();
        COMPACT_SHELLS_INLINE.hit();
        Ok(Some(self.reserved(desc)?))
    }

    /// Map destination scratch reserved shell `dst` onto `new_runs` prior to `CopyTextureRegion`.
    /// Separated from `submit.rs` so tile-mapping calls stay in standalone helpers.
    #[allow(clippy::too_many_arguments)]
    fn map_compact_tex_scratch(
        &mut self,
        dst: &ID3D12Resource,
        target_sub: u32,
        packed: bool,
        w: u32,
        h: u32,
        n: u32,
        new_runs: &[Run],
        on_tex: bool,
    ) {
        self.map_tiles_on(dst, target_sub, packed, w, h, n, Some(new_runs), on_tex, false);
    }

    /// Remap live texture `res` onto `new_runs` and unmap scratch destination shell `dst` after
    /// the copy batch.
    #[allow(clippy::too_many_arguments)]
    fn remap_compacted_tex(
        &mut self,
        res: &ID3D12Resource,
        dst: &ID3D12Resource,
        target_sub: u32,
        packed: bool,
        w: u32,
        h: u32,
        n: u32,
        new_runs: &[Run],
        on_tex: bool,
    ) {
        self.map_tiles_on(res, target_sub, packed, w, h, n, Some(new_runs), on_tex, false);
        self.map_tiles_on(dst, target_sub, packed, w, h, n, None, on_tex, false);
    }

    /// Map tiles `0..moves.len()` of `scratch` onto the destination window tile runs.
    fn map_compact_win_scratch(&mut self, scratch: &ID3D12Resource, moves: &[(u32, Run, Run)]) {
        for (i, &(_, _, new_run)) in moves.iter().enumerate() {
            let heap = self.page_heaps[new_run.0].clone().expect("a tile's heap is held while it is");
            let coord = D3D12_TILED_RESOURCE_COORDINATE { X: i as u32, ..Default::default() };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
            self.push_tile(crate::submit::Op::Tiles { res: scratch.clone(), region: Some((coord, size)), heap: Some(heap), start: new_run.1 as u32, linear_span: None });
        }
    }

    /// Remap every window part holding each moved tile onto its new run and unmap `scratch`.
    fn remap_compacted_win_tiles(&mut self, scratch: &ID3D12Resource, moves: &[(u32, Run, Run)]) {
        let ops: Vec<crate::submit::Op> = if let Some(w) = self.window.as_ref() {
            let mut ops = Vec::with_capacity(moves.len() * 2);
            for &(tile, _, new_run) in moves {
                let heap = self.page_heaps[new_run.0].clone().expect("a tile's heap is held while it is");
                for (part, at) in w.holding(tile) {
                    let coord = D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() };
                    let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
                    ops.push(crate::submit::Op::Tiles { res: part.clone(), region: Some((coord, size)), heap: Some(heap.clone()), start: new_run.1 as u32, linear_span: None });
                }
            }
            ops
        } else {
            Vec::new()
        };
        for op in ops {
            self.push_tile(op);
        }
        self.push_tile(crate::submit::Op::Tiles { res: scratch.clone(), region: None, heap: None, start: 0, linear_span: None });
    }

    /// Plans a periodic steady-state compaction pass for wire's maintainer thread so any missing
    /// scratch `ID3D12Resource` shells can be created outside `wire_lock` before
    /// `run_periodic_compact` runs. Returns `None` if compaction is off, within its adaptive
    /// cooldown (150 ms while draining or fragmented, 1 s otherwise), or no heap is compactable.
    pub(crate) fn plan_periodic_compact(&mut self) -> Option<CompactPlan> {
        if !compact_on() {
            return None;
        }
        self.plan_periodic_compact_inner()
    }

    fn plan_compact_shells(&self, max_heaps: usize, max_used_quarters: u64, keep_free: u64, max_tex_items: usize) -> Vec<D3D12_RESOURCE_DESC> {
        let evac = self.tiles.peek_compact_candidates(&self.tex_chunk_live, max_heaps, max_used_quarters, keep_free);
        if evac.is_empty() {
            return Vec::new();
        }
        let mut items: Vec<(u64, TexSlot)> = Vec::new();
        for &c in &evac {
            if let Some(set) = self.tex_chunk_items.get(c) {
                items.extend(set.iter().copied());
            }
        }
        items.sort_unstable();
        items.dedup();
        items.truncate(max_tex_items);
        let mut needed: HashMap<ReservedKey, (usize, D3D12_RESOURCE_DESC)> = HashMap::new();
        for (va, slot) in items {
            let Some(t) = self.textures.get(&va) else { continue };
            let n = match slot {
                TexSlot::Std(sub) => {
                    let s = t.tiling[sub as usize];
                    s.WidthInTiles * s.HeightInTiles as u32 * s.DepthInTiles as u32
                }
                TexSlot::Packed(_) => t.packed.NumTilesForPackedMips,
            };
            if n == 0 {
                continue;
            }
            let k = reserved_key(&t.desc);
            needed.entry(k).or_insert((0, t.desc)).0 += 1;
        }
        let mut shells = Vec::new();
        for (k, (want, desc)) in needed {
            let have = self.free_reserved.get(&k).map_or(0, Vec::len);
            for _ in have..want {
                shells.push(desc);
            }
        }
        shells
    }

    fn window_live_counts(&self) -> Vec<u64> {
        let mut live = vec![0u64; self.page_tiles.chunk_len()];
        let Some(w) = self.window.as_ref() else { return live };
        let any_queued = COPIES_RECORDED.load(std::sync::atomic::Ordering::Acquire) < COPIES_QUEUED.load(std::sync::atomic::Ordering::Acquire);
        for (c, set) in w.chunk_tiles.iter().enumerate() {
            if c >= live.len() || set.is_empty() {
                continue;
            }
            if any_queued
                && set.iter().any(|&tile| {
                    w.filled.queued.get(tile as usize).map_or(0, |q| q.load(std::sync::atomic::Ordering::Acquire)) != 0
                })
            {
                live[c] = u64::MAX;
            } else {
                live[c] = set.len() as u64;
            }
        }
        live
    }

    fn install_premade_compact(&mut self, premade_shells: Vec<(D3D12_RESOURCE_DESC, ID3D12Resource)>, premade_buf: Option<ID3D12Resource>) {
        let mut drop_batch = Vec::new();
        for (desc, res) in premade_shells {
            let k = reserved_key(&desc);
            self.push_free_reserved(k, res, &mut drop_batch);
            COMPACT_SHELLS_PREMADE.hit();
        }
        if !drop_batch.is_empty() {
            self.dropper.send_many(drop_batch);
        }
        if let Some(buf) = premade_buf {
            if self.compact_buf.is_none() {
                self.compact_buf = Some(buf);
            } else {
                self.dropper.send_one(buf.into());
            }
        }
    }

    fn plan_periodic_compact_inner(&mut self) -> Option<CompactPlan> {
        if self.compacting {
            return None;
        }
        let tf = self.tiles.fill();
        let wf = self.page_tiles.fill();
        let tex_draining = self.tiles.has_active_draining(&self.tex_chunk_live);
        let win_draining = self.window.as_ref().is_some_and(|w| {
            self.page_tiles.has_active_draining_fn(|c| w.chunk_tiles.get(c).map_or(0, HashSet::len) as u64)
        });
        let active = tex_draining || win_draining || (tf.quarters[0] + tf.quarters[1] >= 2) || (wf.quarters[0] + wf.quarters[1] >= 2);
        let cooldown = if active { std::time::Duration::from_millis(150) } else { std::time::Duration::from_millis(1000) };
        if self.last_compact.is_some_and(|t| t.elapsed() < cooldown) {
            return None;
        }
        let tex_sparse = tex_draining || ((tf.quarters[0] + tf.quarters[1] > 0) && tf.partly_free >= 2 * TILE_CHUNK);
        let win_sparse = self.window.is_some()
            && (win_draining || ((wf.quarters[0] + wf.quarters[1] > 0) && wf.partly_free >= 2 * TILE_CHUNK));
        if !tex_sparse && !win_sparse {
            return None;
        }
        let tex_ready = tex_sparse && !self.tiles.peek_compact_candidates(&self.tex_chunk_live, 1, 2, TILE_CHUNK).is_empty();
        let win_ready = win_sparse && {
            let wlive = self.window_live_counts();
            !self.page_tiles.peek_compact_candidates(&wlive, 1, 2, TILE_CHUNK / 2).is_empty()
        };
        if !tex_ready && !win_ready {
            return None;
        }
        // Alternate texture and window micro-slices when both need work so neither starves the other.
        let (do_tex, do_win) = match (tex_ready, win_ready) {
            (true, true) => {
                let win_turn = self.compact_turn;
                self.compact_turn = !self.compact_turn;
                (!win_turn, win_turn)
            }
            (t, w) => (t, w),
        };
        self.last_compact = Some(std::time::Instant::now());
        let shells = if do_tex { self.plan_compact_shells(1, 2, TILE_CHUNK, PERIODIC_MAX_TEX_ITEMS) } else { Vec::new() };
        let need_win_buf = do_win && self.compact_buf.is_none();
        Some(CompactPlan { device: self.device.clone(), shells, need_win_buf, do_tex, do_win })
    }

    /// Installs scratch shells/buffer pre-created off-lock by the maintainer and runs a bounded
    /// steady-state compaction micro-slice (`max_heaps = 1`, `PERIODIC_MAX_TEX_ITEMS` subresources
    /// or `PERIODIC_MAX_WIN_TILES` window tiles, no inline shell creation, <= `COMPACT_LOCK_BUDGET`).
    pub(crate) fn run_periodic_compact(
        &mut self,
        premade_shells: Vec<(D3D12_RESOURCE_DESC, ID3D12Resource)>,
        premade_buf: Option<ID3D12Resource>,
        do_tex: bool,
        do_win: bool,
    ) -> u64 {
        self.install_premade_compact(premade_shells, premade_buf);
        self.compact_heaps_bounded(1, 2, TILE_CHUNK, PERIODIC_MAX_TEX_ITEMS, PERIODIC_MAX_WIN_TILES, do_tex, do_win, false, Some(COMPACT_LOCK_BUDGET))
    }

    /// Evacuate up to `max_heaps` emptiest partly-used texture and window tile heaps into fuller
    /// ones on `stream`'s copy queue (`VICTORY_HEAP_COMPACT=1`), retiring old runs behind the copy
    /// fence and `gfx::card_mark()` so no in-flight copy or game read is overtaken. Returns total
    /// 64 KiB tiles moved.
    pub fn compact_heaps(&mut self, max_heaps: usize, max_used_quarters: u64, keep_free: u64) -> u64 {
        self.compact_heaps_bounded(max_heaps, max_used_quarters, keep_free, usize::MAX, usize::MAX, true, true, true, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn compact_heaps_bounded(
        &mut self,
        max_heaps: usize,
        max_used_quarters: u64,
        keep_free: u64,
        max_tex_items: usize,
        max_win_tiles: usize,
        do_tex: bool,
        do_win: bool,
        allow_inline_create: bool,
        max_hold: Option<std::time::Duration>,
    ) -> u64 {
        if self.compacting || max_heaps == 0 || (!do_tex && !do_win) {
            return 0;
        }
        let t = std::time::Instant::now();
        self.compacting = true;
        let tex_moved = if do_tex {
            self.compact_texture_heaps(max_heaps, max_used_quarters, keep_free, max_tex_items, allow_inline_create, t, max_hold).unwrap_or(0)
        } else {
            0
        };
        let win_moved = if !do_win {
            0
        } else if do_tex && max_hold.is_some_and(|lim| t.elapsed() >= lim || crate::wire::game_waiting()) {
            COMPACT_BUDGET_PAUSED.hit();
            0
        } else {
            self.compact_window_heaps(max_heaps, max_used_quarters, keep_free / 2, max_win_tiles, allow_inline_create, t, max_hold).unwrap_or(0)
        };
        if tex_moved + win_moved > 0 {
            COMPACT_PASSES.hit();
        }
        self.compacting = false;
        host::meter::count("stream: microseconds in compact_heaps() (under the wire lock)", t.elapsed().as_micros() as u64, false);
        tex_moved + win_moved
    }

    fn compact_texture_heaps(
        &mut self,
        max_heaps: usize,
        max_used_quarters: u64,
        keep_free: u64,
        max_items: usize,
        allow_inline_create: bool,
        started: std::time::Instant,
        max_hold: Option<std::time::Duration>,
    ) -> windows::core::Result<u64> {
        let evac = self.tiles.compact_candidates(&self.tex_chunk_live, max_heaps, max_used_quarters, keep_free);
        if evac.is_empty() {
            return Ok(0);
        }
        COMPACT_TEX_HEAPS.add(evac.len() as u64);
        let on_tex = self.tex.is_some();
        // Flush any open batch on our target queue first so copies into `old_runs` run before our copy.
        if on_tex {
            self.flush_tex()?;
        } else {
            self.flush_sync()?;
        }

        // Collect subresources / packed tails touching `evac` via O(1) reverse-index.
        let mut items: Vec<(u64, TexSlot)> = Vec::new();
        for &c in &evac {
            if let Some(set) = self.tex_chunk_items.get(c) {
                items.extend(set.iter().copied());
            }
        }
        items.sort_unstable();
        items.dedup();
        items.truncate(max_items);

        struct TexMove {
            va: u64,
            slot: TexSlot,
            res: ID3D12Resource,
            desc: D3D12_RESOURCE_DESC,
            dst: ID3D12Resource,
            target_sub: u32,
            packed: bool,
            w: u32,
            h: u32,
            n: u32,
            old_runs: Vec<Run>,
            new_runs: Vec<Run>,
        }
        let mut planned: Vec<TexMove> = Vec::with_capacity(items.len());
        let mut no_dest_space = false;
        for (va, slot) in items {
            if !planned.is_empty() && max_hold.is_some_and(|lim| started.elapsed() >= lim || crate::wire::game_waiting()) {
                COMPACT_BUDGET_PAUSED.hit();
                break;
            }
            let Some((res, desc, target_sub, packed, w, h, n, copy_end, old_runs, last_sync, last_unmap)) = self.textures.get(&va).and_then(|t| match slot {
                TexSlot::Std(sub) => {
                    let old = t.heaps.get(&sub)?.clone();
                    let s = t.tiling[sub as usize];
                    let n = s.WidthInTiles * s.HeightInTiles as u32 * s.DepthInTiles as u32;
                    Some((t.res.clone(), t.desc, sub, false, s.WidthInTiles, s.HeightInTiles as u32, n, sub + 1, old, t.last_sync_val, t.last_unmap_val))
                }
                TexSlot::Packed(slice) => {
                    let old = t.packed_heaps.get(&slice)?.clone();
                    let mips = t.desc.MipLevels as u32;
                    let ts = slice * mips + t.packed.NumStandardMips as u32;
                    let n = t.packed.NumTilesForPackedMips;
                    Some((t.res.clone(), t.desc, ts, true, n, 1, n, (slice + 1) * mips, old, t.last_sync_val, t.last_unmap_val))
                }
            }) else {
                continue;
            };
            if n == 0 {
                continue;
            }
            let Some(dst) = (match self.take_compact_shell(&desc, allow_inline_create) {
                Ok(shell) => shell,
                Err(_) => break,
            }) else {
                continue;
            };
            let Some(new_runs) = self.tiles.take_pieces_for_compact(n as u64, &evac) else {
                // Return unused scratch shell straight back to the pool.
                let k = reserved_key(&desc);
                let mut drop_batch = Vec::new();
                self.push_free_reserved(k, dst, &mut drop_batch);
                if !drop_batch.is_empty() {
                    self.dropper.send_many(drop_batch);
                }
                no_dest_space = true;
                break;
            };
            if on_tex {
                self.ensure_tex_after(&res, last_sync, last_unmap);
            } else {
                self.ensure_sync_after(&res, 0, last_unmap);
            }
            self.map_compact_tex_scratch(&dst, target_sub, packed, w, h, n, &new_runs, on_tex);
            let mut s = if on_tex { self.slot_tex(OpenTouch::Unknown)? } else { self.slot(OpenTouch::Unknown)? };
            for m in target_sub..copy_end {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&dst) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: m },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&res) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: m },
                };
                unsafe { s.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None) };
            }
            s.held.push(res.clone().into());
            s.held.push(dst.clone().into());
            if on_tex {
                let need_flush = {
                    let tq = self.tex.as_mut().unwrap();
                    tq.open_class |= host::frames::COPY_CLASS_COMPACT;
                    s.held.append(&mut tq.dropped);
                    tq.batched += 1;
                    tq.open = Some(s);
                    tq.batched >= TEX_BATCH_COPIES
                };
                if need_flush {
                    self.flush_tex()?;
                }
            } else {
                self.open_class |= host::frames::COPY_CLASS_COMPACT;
                s.held.append(&mut self.dropped);
                self.batched += 1;
                self.open = Some(s);
                if self.batched >= BATCH {
                    self.flush_sync()?;
                }
            }
            planned.push(TexMove { va, slot, res, desc, dst, target_sub, packed, w, h, n, old_runs, new_runs });
        }
        if planned.is_empty() {
            // Only release the draining pin if destination heaps had zero space for the first item;
            // keep `draining` sticky on shell-pool misses so the next pass pre-creates shells and
            // finishes evacuating this heap without new allocations refilling it.
            if no_dest_space {
                for &c in &evac {
                    self.tiles.unmark_draining(c);
                }
            }
            return Ok(0);
        }
        if on_tex {
            self.flush_tex()?;
        } else {
            self.flush_sync()?;
        }
        let mut moved_tiles = 0u64;
        for m in &planned {
            self.remap_compacted_tex(&m.res, &m.dst, m.target_sub, m.packed, m.w, m.h, m.n, &m.new_runs, on_tex);
            moved_tiles += m.n as u64;
        }
        let (val, retire_fences) = if on_tex {
            let (val, fence) = {
                let tq = self.tex.as_mut().unwrap();
                if !tq.tile_buf.is_empty() {
                    tq.sub.push_many(tq.tile_buf.drain(..));
                }
                tq.value += 1;
                let val = tq.value;
                host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_TEX, val, host::frames::qpc(), host::frames::COPY_CLASS_COMPACT, 0, moved_tiles.min(u32::MAX as u64) as u32);
                tq.sub.push(crate::submit::Op::Signal { fence: tq.fence.clone(), value: val });
                (val, tq.fence.clone())
            };
            (self.wait)(&fence, val);
            (val, FenceVals { sync: 0, tex: val, unmap: 0 })
        } else {
            self.value += 1;
            let val = self.value;
            host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_SYNC, val, host::frames::qpc(), host::frames::COPY_CLASS_COMPACT, 0, moved_tiles.min(u32::MAX as u64) as u32);
            self.signal_after(&self.fence.clone(), val);
            (self.wait)(&self.fence, val);
            (val, FenceVals { sync: val, tex: 0, unmap: 0 })
        };
        for m in planned {
            self.tex_index_remove(m.va, m.slot, &m.old_runs);
            self.tex_index_add(m.va, m.slot, &m.new_runs);
            if let Some(t) = self.textures.get_mut(&m.va) {
                match m.slot {
                    TexSlot::Std(sub) => {
                        t.heaps.insert(sub, m.new_runs);
                    }
                    TexSlot::Packed(slice) => {
                        t.packed_heaps.insert(slice, m.new_runs);
                    }
                }
                if on_tex {
                    t.last_tex_val = t.last_tex_val.max(val);
                } else {
                    t.last_sync_val = t.last_sync_val.max(val);
                }
            }
            if self.retire_reserved.len() + self.hold_retire.reserved.len() < MAX_RESERVED_POOL {
                self.hold_retire.reserved.push((retire_fences, reserved_key(&m.desc), m.dst));
            } else {
                self.let_go(m.dst);
            }
            for old in m.old_runs {
                self.hold_retire.tiles.push((retire_fences, true, old));
            }
        }
        // Keep `evac` chunks marked `draining` across bounded micro-slices so new allocations
        // cannot refill them before subsequent passes finish evacuating their remaining items.
        COMPACT_TEX_TILES.add(moved_tiles);
        Ok(moved_tiles)
    }

    fn ensure_compact_buf(&mut self, allow_inline_create: bool) -> windows::core::Result<Option<ID3D12Resource>> {
        if let Some(b) = &self.compact_buf {
            return Ok(Some(b.clone()));
        }
        if !allow_inline_create {
            return Ok(None);
        }
        let r = make_compact_buf(&self.device)?;
        self.compact_buf = Some(r.clone());
        Ok(Some(r))
    }

    fn compact_window_heaps(
        &mut self,
        max_heaps: usize,
        max_used_quarters: u64,
        keep_free: u64,
        max_tiles: usize,
        allow_inline_create: bool,
        started: std::time::Instant,
        max_hold: Option<std::time::Duration>,
    ) -> windows::core::Result<u64> {
        if self.window.is_none() {
            return Ok(0);
        }
        let live = self.window_live_counts();
        let evac = self.page_tiles.compact_candidates(&live, max_heaps, max_used_quarters, keep_free);
        if evac.is_empty() {
            return Ok(0);
        }
        COMPACT_WIN_HEAPS.add(evac.len() as u64);
        let Some(scratch) = self.ensure_compact_buf(allow_inline_create)? else {
            return Ok(0);
        };
        self.flush_sync()?;
        let mut tiles: Vec<(u32, Run)> = Vec::new();
        if let Some(w) = self.window.as_ref() {
            for &c in &evac {
                if let Some(set) = w.chunk_tiles.get(c) {
                    for &tile in set {
                        if let Some(&run) = w.runs.get(&tile) {
                            tiles.push((tile, run));
                        }
                    }
                }
            }
        }
        tiles.sort_unstable_by_key(|x| x.0);
        tiles.truncate(max_tiles);

        let chunk_size = if max_hold.is_some() { 64usize } else { TILE_CHUNK as usize };
        let mut total_moved = 0u64;
        let mut no_dest_space = false;
        for chunk in tiles.chunks(chunk_size) {
            if total_moved > 0 && max_hold.is_some_and(|lim| started.elapsed() >= lim || crate::wire::game_waiting()) {
                COMPACT_BUDGET_PAUSED.hit();
                break;
            }
            let mut moves: Vec<(u32, Run, Run)> = Vec::with_capacity(chunk.len());
            for &(tile, old_run) in chunk {
                let Some((nc, ns)) = self.page_tiles.take_one_for_compact(&evac) else {
                    no_dest_space = true;
                    break;
                };
                moves.push((tile, old_run, (nc, ns, 1)));
            }
            if moves.is_empty() {
                break;
            }
            self.map_compact_win_scratch(&scratch, &moves);
            let src_parts: Vec<ID3D12Resource> = {
                let w = self.window.as_ref().unwrap();
                let mut ps: Vec<ID3D12Resource> = Vec::new();
                for &(tile, _, _) in &moves {
                    if let Some(&(p, _)) = w.holding(tile).first() {
                        if !ps.iter().any(|x| x.as_raw() == p.as_raw()) {
                            ps.push(p.clone());
                        }
                    }
                }
                ps
            };
            let mut s = self.slot(OpenTouch::Unknown)?;
            for part in &src_parts {
                self.note_open_win_part(part);
            }
            self.open_class |= host::frames::COPY_CLASS_COMPACT;
            {
                let w = self.window.as_ref().unwrap();
                for (i, &(tile, _, _)) in moves.iter().enumerate() {
                    let (part, at) = w.holding(tile).first().map(|&(p, k)| (p.clone(), k as u64 * crate::pool::TILE)).expect("window tile in a part");
                    unsafe { s.list.CopyBufferRegion(&scratch, i as u64 * crate::pool::TILE, &part, at, crate::pool::TILE) };
                }
            }
            s.held.push(scratch.clone().into());
            s.held.append(&mut self.dropped);
            self.batched += 1;
            self.open = Some(s);
            self.flush_sync()?;

            self.remap_compacted_win_tiles(&scratch, &moves);
            self.value += 1;
            let val = self.value;
            host::frames::copy_batch_flushed(host::frames::COPY_QUEUE_SYNC, val, host::frames::qpc(), host::frames::COPY_CLASS_COMPACT, 0, moves.len() as u32);
            self.signal_after(&self.fence.clone(), val);
            (self.wait)(&self.fence, val);
            let w = self.window.as_mut().unwrap();
            for (tile, old_run, new_run) in moves {
                w.index_remove(old_run.0, tile);
                w.index_add(new_run.0, tile);
                w.runs.insert(tile, new_run);
                self.hold_retire.pages.push((val, old_run));
                total_moved += 1;
            }
        }
        if total_moved == 0 && no_dest_space {
            for &c in &evac {
                self.page_tiles.unmark_draining(c);
            }
        }
        COMPACT_WIN_TILES.add(total_moved);
        Ok(total_moved)
    }

    /// Once a second (wire's flusher, the lock tried, never waited for): card memory held against
    /// used, by heap kind, and the runs waiting to come back, split by what they wait for.
    pub fn gauge_heaps(&self) {
        let sync_done = unsafe { self.fence.GetCompletedValue() };
        let tex_done = self.tex.as_ref().map_or(u64::MAX, |tq| unsafe { tq.fence.GetCompletedValue() });
        let unmap_done = self.unmap.as_ref().map_or(u64::MAX, |u| unsafe { u.fence.GetCompletedValue() });
        let staging = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        let (held, empty) = staging.uploads.chunk_counts();
        host::meter::gauge("stream: staging chunks held (64 MiB, more for a larger run)", held as f64);
        host::meter::gauge("stream: staging chunks in flight (a run in them not back)", (held - empty) as f64);
        host::meter::gauge("stream: COM objects waiting in off-lock drop queue", self.dropper.pending() as f64);
        host::meter::gauge("gfx: oldest card mark not passed, seconds (stream's tile runs wait for marks)", gfx::oldest_unpassed_mark_secs());
        let mb = |units: u64, unit: u64| (units * unit >> 20) as f64;
        let tile = crate::pool::TILE;
        let staging_waiting: u64 = self.retire_uploads.iter().map(|r| r.1 .2).sum::<u64>()
            + self.tex.as_ref().map_or(0, |tq| tq.retire_uploads.iter().map(|r| r.1 .2).sum::<u64>());
        let hold_tex: u64 = self.hold_retire.tiles.iter().map(|r| r.2 .2).sum();
        let hold_win: u64 = self.hold_retire.pages.iter().map(|r| r.1 .2).sum();
        let hold_small: u64 = self.hold_retire.small.iter().map(|r| r.1 .2).sum();
        let hold_placed: u64 = self.hold_retire.placed.iter().map(|r| r.1 .2).sum();
        // (held, free) of a kind; (waiting, of them past the copy fence: on a card mark) of its queue.
        let kinds: [(&'static str, &Runs, u64, (u64, u64)); 5] = [
            ("textures", &self.tiles, tile, self.retire.iter().fold((hold_tex, 0), |a, r| (a.0 + r.3 .2, a.1 + if r.0.passed(sync_done, tex_done, unmap_done) && !r.1.passed() { r.3 .2 } else { 0 }))),
            ("window", &self.page_tiles, tile, self.retire_pages.iter().fold((hold_win, 0), |a, r| (a.0 + r.2 .2, a.1 + if r.0 <= sync_done && !r.1.passed() { r.2 .2 } else { 0 }))),
            ("small textures", &self.small_tiles, 4096, self.retire_small.iter().fold((hold_small, 0), |a, r| (a.0 + r.2 .2, a.1 + if r.0.passed(sync_done, tex_done, unmap_done) && !r.1.passed() { r.2 .2 } else { 0 }))),
            ("placed textures", &self.placed_tiles, tile, self.retire_placed.iter().fold((hold_placed, 0), |a, r| (a.0 + r.2 .2, a.1 + if r.0.passed(sync_done, tex_done, unmap_done) && !r.1.passed() { r.2 .2 } else { 0 }))),
            ("staging", &staging.uploads, 1, (staging_waiting, 0)),
        ];
        for (kind, runs, unit, (waiting, on_mark)) in kinds {
            let (held, free) = (runs.held(), runs.free_now());
            let used = held.saturating_sub(free + waiting);
            host::meter::gauge(heap_gauge(kind, "held"), mb(held, unit));
            host::meter::gauge(heap_gauge(kind, "in use"), mb(used, unit));
            host::meter::gauge(heap_gauge(kind, "free"), mb(free, unit));
            host::meter::gauge(heap_gauge(kind, "coming back"), mb(waiting, unit));
            host::meter::gauge(heap_gauge(kind, "coming back, past the copy fence, waiting for a card mark"), mb(on_mark, unit));
            // What a heap that is not wholly free holds unused (it cannot be released as it is),
            // and the heaps by how much of them is used.
            let f = runs.fill();
            host::meter::gauge(heap_gauge(kind, "free inside heaps not wholly free"), mb(f.partly_free, unit));
            host::meter::gauge(heap_gauge(kind, "in wholly free heaps"), mb(f.empty_units, unit));
            for (q, what) in ["under a quarter used", "a quarter to a half used", "a half to three quarters used", "over three quarters used"].into_iter().enumerate() {
                host::meter::gauge(heap_count_gauge(kind, what), f.quarters[q] as f64);
            }
        }
    }

    /// The tile heaps in words, for the log when the card is over its budget: by kind, MB held,
    /// free, free inside heaps not wholly free, and the heaps by used quarter.
    pub fn fill_line(&self) -> String {
        let tile = crate::pool::TILE;
        [("textures", &self.tiles, tile), ("window", &self.page_tiles, tile), ("small textures", &self.small_tiles, 4096), ("placed textures", &self.placed_tiles, tile)]
            .into_iter()
            .map(|(kind, runs, unit)| {
                let (f, mb) = (runs.fill(), |units: u64| units * unit >> 20);
                format!(
                    "{kind} held {} MB, free {} MB, of it {} MB inside {} heaps not wholly free (by used quarter {:?}) and {} MB in {} wholly free",
                    mb(runs.held()),
                    mb(runs.free_now()),
                    mb(f.partly_free),
                    f.quarters.iter().sum::<usize>(),
                    f.quarters,
                    mb(f.empty_units),
                    f.empty
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Before a take that may give up to `n` window tiles card memory (a DirectStorage arrival, a
    /// map into the GPU view): the device and a heap's tiles when fewer are free, for wire to make
    /// the heap without the lock and add it (`add_heap`), so `page_run` makes none inline.
    pub fn window_heap_wanted(&self, n: u64) -> Option<(ID3D12Device, u64)> {
        let free = self.page_tiles.free_now();
        (self.window.is_some() && free < n).then(|| (self.device.clone(), self.page_tiles.chunk_for(n - free)))
    }

    /// A heap made ahead joins the tile heaps (`pages`: the window's).
    pub fn add_heap(&mut self, h: ID3D12Heap, tiles: u64, pages: bool) {
        HEAPS_AHEAD.hit();
        if pages {
            self.page_heaps.push(Some(h));
            self.page_tiles.add(tiles);
        } else {
            self.tile_heaps.push(Some(h));
            self.tiles.add(tiles);
            self.tex_chunk_live.push(0);
            self.tex_chunk_items.push(HashSet::new());
        }
    }

    /// A small-texture heap made ahead off `wire_lock` (`tiles` in 64 KiB units) joins `small_tiles`.
    pub fn add_small_heap(&mut self, h: ID3D12Heap, tiles: u64) {
        HEAPS_AHEAD.hit();
        self.small_heaps.push(Some(h));
        self.small_tiles.add(tiles * 16);
    }

    /// A 64 KiB placed-texture heap made ahead off `wire_lock` (`tiles` in 64 KiB units) joins `placed_tiles`.
    pub fn add_placed_heap(&mut self, h: ID3D12Heap, tiles: u64) {
        HEAPS_AHEAD.hit();
        self.placed_heaps.push(Some(h));
        self.placed_tiles.add(tiles);
    }

    /// Gives a reserved texture's subresource card memory if it has none (the packed levels
    /// share one piece), mapping tiles on `q_tex` when `on_tex` is true or `q_sync` otherwise.
    fn give_memory_on(&mut self, va: u64, sub: u32, on_tex: bool) -> windows::core::Result<()> {
        let t = std::time::Instant::now();
        let r = self.give_memory_now(va, sub, on_tex);
        host::meter::count("stream: microseconds giving tiles (heaps made, tiles mapped; under the wire lock)", t.elapsed().as_micros() as u64, false);
        r
    }

    fn give_memory_now(&mut self, va: u64, sub: u32, on_tex: bool) -> windows::core::Result<()> {
        let t = &self.textures[&va];
        let mips = t.desc.MipLevels as u32;
        let slice = sub / mips;
        let packed = sub % mips >= t.packed.NumStandardMips as u32;
        let (target_sub, w, h, n) = if packed {
            (slice * mips + t.packed.NumStandardMips as u32, t.packed.NumTilesForPackedMips, 1, t.packed.NumTilesForPackedMips)
        } else {
            let s = t.tiling[sub as usize];
            (sub, s.WidthInTiles, s.HeightInTiles as u32, s.WidthInTiles * s.HeightInTiles as u32 * s.DepthInTiles as u32)
        };
        if n == 0 {
            return Ok(());
        }
        if (packed && !t.packed_heaps.contains_key(&slice)) || (!packed && !t.heaps.contains_key(&sub)) {
            let prefer_chunk = t
                .packed_heaps
                .get(&slice)
                .or_else(|| t.packed_heaps.values().next())
                .or_else(|| t.heaps.values().next())
                .and_then(|r| r.first().map(|&(c, ..)| c));
            let res = t.res.clone();
            let run = self.tile_run_prefer(n, prefer_chunk)?;
            self.map_tiles_on(&res, target_sub, packed, w, h, n, Some(&run), on_tex, false);
            TILES_MAPPED.add(n as u64);
            self.tex_index_add(va, if packed { TexSlot::Packed(slice) } else { TexSlot::Std(sub) }, &run);
            let t = self.textures.get_mut(&va).unwrap();
            if packed {
                t.packed_heaps.insert(slice, run);
            } else {
                t.heaps.insert(sub, run);
            }
        }
        if packed {
            self.textures.get_mut(&va).unwrap().packed_by.entry(slice).or_default().insert(sub);
        }
        Ok(())
    }

    /// Converts subresources `subs` of texture `va` from the console layout (`span(sub)`: the
    /// bytes from the start of that level's span) into an upload buffer and copies them in.
    fn upload_levels<'a>(&mut self, va: u64, subs: &[u32], span: &dyn Fn(u32) -> &'a [u8]) -> windows::core::Result<()> {
        let t = &self.textures[&va];
        let (res, desc, pattern, levels) = (t.res.clone(), t.desc, t.pattern, t.levels.clone());
        self.convert_into(&res, &desc, pattern, &levels, subs, span)
    }

    /// Subresources `subs` of card texture `res` (described `desc`) from console bytes in
    /// `pattern`'s layout, levels placed as `levels`, each sub's bytes from `span(sub)`, here
    /// and now (textures the processor writes; streamed levels go through `Job`).
    fn convert_into<'a>(&mut self, res: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC, pattern: &Pattern, levels: &[Level], subs: &[u32], span: &dyn Fn(u32) -> &'a [u8]) -> windows::core::Result<()> {
        let (fps, rows, total) = self.footprints(desc, subs);
        let up = self.upload_buffer(total, fps, rows)?;
        self.copy_levels(res, subs, {
            fill_levels(&up, desc, pattern, levels, subs, span);
            up
        })
    }

    /// A filled upload of subresources `subs` copied into `res` on `q_sync`.
    fn copy_levels(&mut self, res: &ID3D12Resource, subs: &[u32], up: Upload) -> windows::core::Result<()> {
        self.copy_levels_class(res, subs, up, host::frames::COPY_CLASS_PROC_TEX)?;
        Ok(())
    }

    fn copy_levels_class(&mut self, res: &ID3D12Resource, subs: &[u32], mut up: Upload, class: u16) -> windows::core::Result<u64> {
        let mut s = self.slot(OpenTouch::Res(res.as_raw() as usize))?;
        let val = s.value;
        for (k, &sub) in subs.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(res) }, Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            let from = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(&up.buf) }, Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: up.fps[k] } };
            unsafe { s.list.CopyTextureRegion(&dst, 0, 0, 0, &from, None) };
        }
        s.held.push(res.clone().into());
        self.submit_class(s, up.buf.clone(), true, class)?;
        up.submitted();
        self.retire_uploads.push_back((val, up.run));
        LEVELS_SENT.add(subs.len() as u64);
        Ok(val)
    }

    /// A filled upload of background streamed texture subresources copied into `res` on `q_tex`.
    fn copy_levels_on_tex(&mut self, res: &ID3D12Resource, subs: &[u32], mut up: Upload, priority: bool) -> windows::core::Result<u64> {
        let s = self.slot_tex(OpenTouch::Res(res.as_raw() as usize))?;
        for (k, &sub) in subs.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(res) }, Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            let from = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(&up.buf) }, Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: up.fps[k] } };
            unsafe { s.list.CopyTextureRegion(&dst, 0, 0, 0, &from, None) };
        }
        let bytes = up.len as u64;
        let val = self.submit_tex(s, up.buf.clone(), res, true, priority, host::frames::COPY_CLASS_TEX_LEVELS, bytes)?;
        up.submitted();
        if let Some(tq) = self.tex.as_mut() {
            tq.retire_uploads.push_back((val, up.run));
        }
        LEVELS_SENT.add(subs.len() as u64);
        Ok(val)
    }

    /// Pre-make plan for an outside-window processor-written texture so `readable()`,
    /// `CreateCommittedResource3`, staging allocation, and console->linear detiling all run
    /// outside `wire_lock`.
    pub fn texture_written_premake(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1) -> Pre {
        if d.Flags.0 & 7 != 0 {
            return Pre::Here;
        }
        if self.textures.get(&va).is_some_and(|t| t.game == (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1))) {
            return Pre::Nothing;
        }
        let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
        let arrays = d.DepthOrArraySize.max(1);
        let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, arrays, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count) else {
            return Pre::Here;
        };
        let len = (shape.slice * shape.arrays as usize) as u64;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: arrays,
            MipLevels: shape.mips as u16,
            Format: d.Format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let subs: Vec<u32> = (0..shape.mips * shape.arrays).collect();
        Pre::Make(PreMake {
            device: self.device.clone(),
            desc,
            kind: PreMakeKind::CommittedWritten {
                va,
                len,
                slice: shape.slice,
                pattern: shape.pattern,
                levels: shape.levels.into(),
                subs,
                staging: self.staging.clone(),
                orphans: self.orphans.clone(),
            },
        })
    }

    /// Install an outside-window processor-written texture, using an off-lock `premade` resource
    /// and pre-detiled upload when available so no D3D12 creation or CPU detiling runs under
    /// `wire_lock`.
    pub fn texture_written_with(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1, premade: Option<Premade>) -> bool {
        if d.Flags.0 & 7 != 0 {
            self.return_premade(premade);
            crate::ledger::made(va, crate::ledger::Route::CardWritten, desc_tuple(d), 0, crate::ledger::Proof::None);
            self.give_way(va);
            return false;
        }
        if self.textures.get(&va).is_some_and(|t| t.game == (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1))) {
            self.return_premade(premade);
            return false;
        }
        let layout = if d.Layout.0 == 0 {
            UNKNOWN_AS_4KB_S.hit();
            0x105
        } else {
            d.Layout.0 as u32
        };
        let arrays = d.DepthOrArraySize.max(1);
        let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, arrays, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count) else {
            self.return_premade(premade);
            host::log!("stream: written texture at {va:#x} not read: dim {} {}x{}x{} levels {} format {} layout {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0);
            crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), 0, crate::ledger::Proof::NotRead);
            host::stub!("stream: a processor-written texture whose layout or format is not read (left without a texture home)");
            return false;
        };
        let len = (shape.slice * shape.arrays as usize) as u64;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: arrays,
            MipLevels: shape.mips as u16,
            Format: d.Format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let (res, pre_upload) = match premade {
            Some(Premade { kind: PremadeKind::NotReadable, .. }) => {
                host::log!("stream: written texture at {va:#x}: its {len} bytes are not all readable at the address");
                crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), len, proof(&shape));
                crate::ledger::note(va, "its bytes are not all readable at its address (not made)");
                host::stub!("stream: a processor-written texture whose bytes are not all readable at its address (not made)");
                return false;
            }
            Some(Premade { desc: pd, kind: PremadeKind::CommittedWritten { res, upload, subs } }) if pd == desc => {
                (res, Some((upload, subs)))
            }
            other => {
                self.return_premade(other);
                return self.texture_written(va, d);
            }
        };
        let over: Vec<u64> = self.textures.iter().filter(|(&k, t)| k != va && k < va + len && va < k + t.len).map(|(&k, _)| k).collect();
        for k in over {
            OVERLAPPED.hit();
            self.drop_texture(k);
        }
        self.drop_texture(va);
        if let Some(h) = mem::home(va).filter(|h| unsafe { h.resource.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            FOREIGN.hit();
            let o = unsafe { h.resource.GetDesc() };
            host::log!("stream: written texture at {va:#x} ({}x{}x{} format {} levels {}) over another card texture's home (offset {:#x}: dim {} {}x{}x{} format {} levels {} flags {:#x}, gfx's): that home gives way in the span", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels, h.offset, o.Dimension.0, o.Width, o.Height, o.DepthOrArraySize, o.Format.0, o.MipLevels, o.Flags.0);
        }
        WRITTEN_MADE.hit();
        crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), len, proof(&shape));
        note_fill(va, MADE_WRITTEN, len);
        self.known.forget(va);
        self.textures.insert(va, Tex { res: res.clone(), desc, game: (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1)), len, slice_bytes: shape.slice as u64, min_mip_seen: 0, pattern: shape.pattern, levels: shape.levels.into(), reserved: false, tiling: Vec::new(), packed: D3D12_PACKED_MIP_INFO::default(), heaps: HashMap::new(), packed_heaps: HashMap::new(), packed_by: HashMap::new(), source: Some(va), ranges: Vec::new(), small: None, placed: None, last_sync_val: 0, last_tex_val: 0, last_unmap_val: 0, base_unmapped: false });
        if let Some((up, subs)) = pre_upload {
            match self.copy_levels_class(&res, &subs, up, host::frames::COPY_CLASS_PROC_TEX) {
                Ok(val) => {
                    if let Some(t) = self.textures.get_mut(&va) {
                        t.last_sync_val = t.last_sync_val.max(val);
                    }
                }
                Err(e) => {
                    FAILED.hit();
                    host::log!("stream: written texture at {va:#x} copy refused: {e}");
                    return false;
                }
            }
        }
        mem::set_home(va as usize, len as usize, &res, 0);
        self.on_card += len;
        true
    }

    /// A texture the game writes itself (outside the streaming window: the write-only pool),
    /// described at a view: a card texture of the description's dimension, made whole,
    /// converted at once from the game's bytes at the address (the pool's processor mapping:
    /// mem maps the pool's heaps at the game's own addresses), and registered as the address's
    /// home. The address's home is never read from (it may be a card texture). Returns whether
    /// it was made (false when already made, gfx's own, or not read).
    pub fn texture_written(&mut self, va: u64, d: &D3D12_RESOURCE_DESC1) -> bool {
        if d.Flags.0 & 7 != 0 {
            crate::ledger::made(va, crate::ledger::Route::CardWritten, desc_tuple(d), 0, crate::ledger::Proof::None);
            self.give_way(va);
            return false;
        }
        if self.textures.get(&va).is_some_and(|t| t.game == (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1))) {
            return false;
        }
        let layout = if d.Layout.0 == 0 {
            UNKNOWN_AS_4KB_S.hit();
            0x105
        } else {
            d.Layout.0 as u32
        };
        let arrays = d.DepthOrArraySize.max(1);
        let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, arrays, d.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count) else {
            host::log!("stream: written texture at {va:#x} not read: dim {} {}x{}x{} levels {} format {} layout {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0);
            crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), 0, crate::ledger::Proof::NotRead);
            host::stub!("stream: a processor-written texture whose layout or format is not read (left without a texture home)");
            return false;
        };
        let len = (shape.slice * shape.arrays as usize) as u64;
        if !readable(va, len) {
            host::log!("stream: written texture at {va:#x}: its {len} bytes are not all readable at the address");
            crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), len, proof(&shape));
            crate::ledger::note(va, "its bytes are not all readable at its address (not made)");
            host::stub!("stream: a processor-written texture whose bytes are not all readable at its address (not made)");
            return false;
        }
        // Earlier textures of ours over this span (placed by other sizes) give way.
        let over: Vec<u64> = self.textures.iter().filter(|(&k, t)| k != va && k < va + len && va < k + t.len).map(|(&k, _)| k).collect();
        for k in over {
            OVERLAPPED.hit();
            self.drop_texture(k);
        }
        self.drop_texture(va);
        if let Some(h) = mem::home(va).filter(|h| unsafe { h.resource.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            FOREIGN.hit();
            // Not one of stream's (those over the span were dropped above, their homes cleared):
            // gfx's own (a target or shader-written texture the game placed there), which keeps
            // its resource and its base's home; only lookups in this span now find the new one.
            let o = unsafe { h.resource.GetDesc() };
            host::log!("stream: written texture at {va:#x} ({}x{}x{} format {} levels {}) over another card texture's home (offset {:#x}: dim {} {}x{}x{} format {} levels {} flags {:#x}, gfx's): that home gives way in the span", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels, h.offset, o.Dimension.0, o.Width, o.Height, o.DepthOrArraySize, o.Format.0, o.MipLevels, o.Flags.0);
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: arrays,
            MipLevels: shape.mips as u16,
            Format: d.Format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let res = match self.committed(&desc) {
            Ok(r) => r,
            Err(e) => {
                FAILED.hit();
                host::log!("stream: written texture at {va:#x} refused: {e}");
                return false;
            }
        };
        WRITTEN_MADE.hit();
        crate::ledger::made(va, crate::ledger::Route::ProcessorWritten, desc_tuple(d), len, proof(&shape));
        note_fill(va, MADE_WRITTEN, len);
        self.known.forget(va);
        self.textures.insert(va, Tex { res: res.clone(), desc, game: (d.Width, d.Height, d.Dimension.0, d.DepthOrArraySize.max(1)), len, slice_bytes: shape.slice as u64, min_mip_seen: 0, pattern: shape.pattern, levels: shape.levels.into(), reserved: false, tiling: Vec::new(), packed: D3D12_PACKED_MIP_INFO::default(), heaps: HashMap::new(), packed_heaps: HashMap::new(), packed_by: HashMap::new(), source: Some(va), ranges: Vec::new(), small: None, placed: None, last_sync_val: 0, last_tex_val: 0, last_unmap_val: 0, base_unmapped: false });
        let all: Vec<u32> = (0..shape.mips * shape.arrays).collect();
        if !self.convert_source(va, &all) {
            return false;
        }
        mem::set_home(va as usize, len as usize, &res, 0);
        self.on_card += len;
        true
    }

    /// Subresources of a processor-written texture written again (the XG computer's copies):
    /// converted again from its source. False when `va` is no such texture.
    pub fn rewrite(&mut self, va: u64, subs: &[u32]) -> bool {
        let done = self.convert_source(va, subs);
        if done {
            REWRITES.add(subs.len() as u64);
            let len = self.textures.get(&va).map_or(0, |t| t.len);
            note_fill(va, FILL_MAPPED, len);
        }
        done
    }

    /// The processor wrote a mapped texture at game address `va`, its console bytes at processor
    /// address `cpu` (X-480): every subresource is to be converted again. The pool's lock held,
    /// an upload of them is made (a reserved texture given its tiles); the caller fills it from
    /// the bytes at the returned address and length without the lock, and `finish_whole` copies
    /// it in. A streamed texture of stream's own converts from the pool's bytes at `cpu` (the
    /// files' levels and the game's writes), a processor-written one from its source, one gfx
    /// made (`res`, the game's description `d`) from the bytes at `cpu`. None when not converted.
    /// Re-check whether a reserved texture at `va` needs a new 64 KiB texture tile heap before
    /// `plan_wrote()` runs under `wire_lock`, so `CreateHeap` runs off-lock via `HEAP_MAKING[Tile]`.
    pub fn tile_heap_needed_for_mapped(&self, va: u64) -> Option<(ID3D12Device, u64)> {
        let t = self.textures.get(&va)?;
        if !t.reserved || t.source.is_some() {
            return None;
        }
        let arrays = if t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { t.desc.DepthOrArraySize.max(1) as u32 };
        let mut subs: Vec<u32> = (0..t.desc.MipLevels as u32 * arrays).collect();
        let ranges: Vec<_> = t.ranges.iter().filter_map(|id| self.tex_ranges.get(id)).collect();
        let held: HashSet<u32> = ranges.iter().filter(|r| r.held).flat_map(|r| r.subs.iter().copied()).collect();
        let evicted: HashSet<u32> = ranges.iter().filter(|r| r.evicted).flat_map(|r| r.subs.iter().copied()).collect();
        subs.retain(|s| held.contains(s) || !evicted.contains(s));
        let need = tiles_needed(t, &subs);
        (need > self.tiles.free_now()).then(|| (self.device.clone(), self.tiles.chunk_for(need)))
    }

    /// Plan a whole-texture processor write under `wire_lock` without allocating staging (staging
    /// allocation runs off `wire_lock` in `WholePlan::make()`).
    pub fn plan_wrote(&mut self, va: u64, cpu: u64, res: &ID3D12Resource, d: &D3D12_RESOURCE_DESC) -> Option<WholePlan> {
        let (res, desc, pattern, levels, len, at, reserved) = match self.textures.get(&va) {
            Some(t) => (t.res.clone(), t.desc, t.pattern, t.levels.clone(), t.len as usize, t.source.unwrap_or(cpu), t.reserved && t.source.is_none()),
            None => {
                let pdesc = unsafe { res.GetDesc() };
                let layout = if d.Layout.0 == 0 {
                    UNKNOWN_AS_4KB_S.hit();
                    0x105
                } else {
                    d.Layout.0 as u32
                };
                let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize.max(1), pdesc.MipLevels, d.Format.0 as u32, layout, d.SampleDesc.Count) else {
                    host::log!("stream: mapped texture at {va:#x} not read: dim {} {}x{}x{} levels {} format {} layout {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0);
                    host::stub!("stream: a mapped texture whose layout or format is not read (not converted)");
                    return None;
                };
                (res.clone(), pdesc, shape.pattern, shape.levels.into(), shape.slice * shape.arrays as usize, cpu, false)
            }
        };
        // Readable or not is asked where the bytes are read, outside the wire lock
        // (`wire::fill_and_finish_plans`).
        let arrays = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { desc.DepthOrArraySize.max(1) as u32 };
        let mut subs: Vec<u32> = (0..desc.MipLevels as u32 * arrays).collect();
        if reserved {
            let t = &self.textures[&va];
            let ranges: Vec<_> = t.ranges.iter().filter_map(|id| self.tex_ranges.get(id)).collect();
            let held: HashSet<u32> = ranges.iter().filter(|r| r.held).flat_map(|r| r.subs.iter().copied()).collect();
            let evicted: HashSet<u32> = ranges.iter().filter(|r| r.evicted).flat_map(|r| r.subs.iter().copied()).collect();
            subs.retain(|s| held.contains(s) || !evicted.contains(s));
            if subs.is_empty() {
                EVICTED_WRITES.hit();
                return None;
            }
            if let Some((lt, lu)) = self.textures.get(&va).map(|t| (t.last_tex_val, t.last_unmap_val)) {
                self.ensure_sync_after(&res, lt, lu);
            }
            for &sub in &subs {
                if let Err(e) = self.give_memory_on(va, sub, false) {
                    FAILED.hit();
                    host::log!("stream: the texture at {va:#x} the processor wrote refused: {e}");
                    return None;
                }
            }
        }
        let (fps, rows, total) = self.footprints(&desc, &subs);
        match self.textures.get(&va).map(|t| t.source.is_none()) {
            Some(true) => { STREAMED_WRITES.hit(); }
            Some(false) => { REWRITES.add(subs.len() as u64); }
            None => {
                MAPPED_WRITES.add(subs.len() as u64);
                self.mapped_seen[2] += subs.len() as u64;
            }
        }
        let slice = len / arrays as usize;
        Some(WholePlan {
            device: self.device.clone(),
            staging: self.staging.clone(),
            orphans: self.orphans.clone(),
            va,
            total,
            job_len: len as u64,
            fps,
            rows,
            what: What::Whole { va, res, desc, pattern, levels, subs, slice },
            cpu: at,
            cpu_len: len,
            label: "processor-written texture",
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn begin_wrote(&mut self, va: u64, cpu: u64, res: &ID3D12Resource, d: &D3D12_RESOURCE_DESC) -> Option<(Job, u64, usize)> {
        self.plan_wrote(va, cpu, res, d)?.make()
    }


    /// The processor maps the texture at game address `va` (gfx's `res`, the game's description
    /// `d`), its console bytes at processor address `cpu`: converted at each unmap and, for a
    /// Bink plane, at each decode of its set (`plan_mapped_frame`, `plan_planes`; X-480, X-581).
    pub fn plan_texture_mapped(&mut self, va: u64, cpu: u64, res: &ID3D12Resource, d: &D3D12_RESOURCE_DESC) -> Option<WholePlan> {
        if self.mapped.get(&va).is_some_and(|m| m.res == *res) {
            return None;
        }
        let layout = if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 };
        let mips = unsafe { res.GetDesc() }.MipLevels;
        let Some(shape) = layout::Shape::of(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize.max(1), mips, d.Format.0 as u32, layout, d.SampleDesc.Count) else {
            host::log!("stream: mapped texture at {va:#x} not read: dim {} {}x{}x{} format {} layout {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Layout.0);
            crate::ledger::made(va, crate::ledger::Route::ProcessorMapped, desc_tuple(d), 0, crate::ledger::Proof::NotRead);
            host::stub!("stream: a mapped texture whose layout or format is not read (not converted)");
            return None;
        };
        MAPPED.hit();
        crate::ledger::made(va, crate::ledger::Route::ProcessorMapped, desc_tuple(d), (shape.slice * shape.arrays as usize) as u64, proof(&shape));
        self.mapped.insert(va, Mapped { res: res.clone(), desc: *d, cpu, len: shape.slice * shape.arrays as usize, counted: false });
        if self.textures.get(&va).is_some_and(|t| t.source.is_none()) {
            return None;
        }
        let p = self.plan_wrote(va, cpu, res, d)?;
        CONVERTED_AT_MAP.hit();
        Some(p)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn texture_mapped(&mut self, va: u64, cpu: u64, res: &ID3D12Resource, d: &D3D12_RESOURCE_DESC) -> Option<(Job, u64, usize)> {
        self.plan_texture_mapped(va, cpu, res, d)?.make()
    }

    /// Plan unmap/once-a-frame conversions under `wire_lock` without allocating staging (staging
    /// allocation runs off `wire_lock` in `WholePlan::make()`).
    pub fn plan_mapped_frame(&mut self, only: Option<u64>, planes: &dyn Fn(u64, u64) -> bool) -> Vec<WholePlan> {
        let mut plans = Vec::new();
        let vas: Vec<u64> = self.mapped.keys().copied().filter(|&va| only.is_none_or(|o| o == va)).collect();
        for va in vas {
            let m = self.mapped.get_mut(&va).unwrap();
            if only_ours(&m.res) {
                MAPPED_GONE.hit();
                self.mapped.remove(&va);
                continue;
            }
            if only.is_none() {
                if !m.counted && !planes(m.cpu, m.len as u64) {
                    m.counted = true;
                    NOT_BINK.hit();
                    self.mapped_seen[1] += 1;
                }
                continue;
            }
            let (res, desc, cpu) = (m.res.clone(), m.desc, m.cpu);
            plans.extend(self.plan_wrote(va, cpu, &res, &desc));
        }
        plans
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn mapped_frame(&mut self, only: Option<u64>, planes: &dyn Fn(u64, u64) -> bool) -> Vec<(Job, u64, usize)> {
        self.plan_mapped_frame(only, planes).into_iter().filter_map(WholePlan::make).collect()
    }

    /// Converts subresources of a processor-written texture from its source.
    fn convert_source(&mut self, va: u64, subs: &[u32]) -> bool {
        let Some(t) = self.textures.get(&va) else { return false };
        let Some(at) = t.source else { return false };
        let (mips, stride) = (t.desc.MipLevels as u32, (t.len / t.desc.DepthOrArraySize.max(1) as u64) as usize);
        let starts: Vec<usize> = subs.iter().map(|&s| (s / mips) as usize * stride + t.levels[(s % mips) as usize].start).collect();
        if !readable(at, t.len) {
            host::stub!("stream: a processor-written texture's bytes no longer readable at its address (not converted)");
            return false;
        }
        // SAFETY: checked readable just now; the game's own bytes at its own address.
        let whole = unsafe { std::slice::from_raw_parts(at as *const u8, t.len as usize) };
        let r = self.upload_levels(va, subs, &|sub| {
            let k = subs.iter().position(|&s| s == sub).unwrap();
            &whole[starts[k]..]
        });
        if let Err(e) = r {
            FAILED.hit();
            host::log!("stream: written texture {va:#x} refused: {e}");
            return false;
        }
        true
    }

    /// A texture range's pages left the GPU view: its subresources give their card memory back.
    fn free_levels(&mut self, range: u64) {
        let Some(r) = self.tex_ranges.get_mut(&range) else { return };
        if !r.held {
            return;
        }
        r.held = false;
        r.evicted = true;
        let (va, subs, len) = (r.tex, r.subs.clone(), r.len);
        self.on_card -= len;
        crate::ledger::held(va, -(len as i64));
        FREED.hit();
        let should_evict = |textures: &HashMap<u64, Tex>, tex_ranges: &HashMap<u64, TexRange>| -> bool {
            textures.get(&va).is_some_and(|t| {
                t.source.is_none()
                    && t.base_unmapped
                    && t.ranges.iter().all(|id| !tex_ranges.get(id).is_some_and(|r| r.held))
            })
        };
        let reserved = self.textures.get(&va).is_some_and(|t| t.reserved);
        if !reserved {
            if should_evict(&self.textures, &self.tex_ranges) {
                self.evict_unmapped_texture(va);
            }
            return;
        }
        let (res, last_sync, last_tex, back) = {
            let t = self.textures.get_mut(&va).unwrap();
            let mips = t.desc.MipLevels as u32;
            let mut back = Vec::new();
            for sub in subs {
                if sub % mips >= t.packed.NumStandardMips as u32 {
                    let slice = sub / mips;
                    let empty = if let Some(set) = t.packed_by.get_mut(&slice) {
                        set.remove(&sub);
                        set.is_empty()
                    } else {
                        false
                    };
                    if empty {
                        t.packed_by.remove(&slice);
                        if let Some(h) = t.packed_heaps.remove(&slice) {
                            back.push((TexSlot::Packed(slice), slice * mips + t.packed.NumStandardMips as u32, true, t.packed.NumTilesForPackedMips, 1, t.packed.NumTilesForPackedMips, h));
                        }
                    }
                } else if let Some(h) = t.heaps.remove(&sub) {
                    let s = t.tiling[sub as usize];
                    back.push((TexSlot::Std(sub), sub, false, s.WidthInTiles, s.HeightInTiles as u32, s.WidthInTiles * s.HeightInTiles as u32 * s.DepthInTiles as u32, h));
                }
            }
            (t.res.clone(), t.last_sync_val, t.last_tex_val, back)
        };
        if !back.is_empty() {
            self.ensure_unmap_after(&res, last_sync, last_tex);
        }
        let mut max_uval = 0u64;
        for (slot, target_sub, packed, w, h, n, runs) in back {
            self.tex_index_remove(va, slot, &runs);
            let uval = self.map_tiles_on(&res, target_sub, packed, w, h, n, None, false, true);
            max_uval = max_uval.max(uval);
            let fences = if uval != 0 {
                FenceVals { sync: last_sync, tex: last_tex, unmap: uval }
            } else {
                FenceVals { sync: self.value + 1, tex: last_tex, unmap: 0 }
            };
            TILES_FREED.add(n as u64);
            for run in runs {
                self.retire_tile_fences(fences, run);
            }
        }
        if max_uval != 0 {
            if let Some(t) = self.textures.get_mut(&va) {
                t.last_unmap_val = t.last_unmap_val.max(max_uval);
            }
        }
        if should_evict(&self.textures, &self.tex_ranges) {
            self.evict_unmapped_texture(va);
        }
    }

    /// Card tiles a texture holds now (tests and the scorecard).
    pub fn tiles_held(&self, va: u64) -> u32 {
        let Some(t) = self.textures.get(&va) else { return 0 };
        let std: u32 = t.heaps.keys().map(|&s| t.tiling[s as usize].WidthInTiles * t.tiling[s as usize].HeightInTiles as u32).sum();
        std + (t.packed_heaps.len() as u32) * t.packed.NumTilesForPackedMips
    }

    /// Ranges of textures dropped since the last call, for wire to take out of the pool.
    pub fn take_forgotten(&mut self) -> Vec<u64> {
        self.evicted_pending.clear();
        std::mem::take(&mut self.forgotten)
    }

    /// Whether `range` is a texture range of ours now.
    pub fn has_range(&self, range: u64) -> bool {
        self.tex_ranges.contains_key(&range)
    }

    /// The card copy of a range, if it has one (tests and the scorecard).
    pub fn copy_of(&self, range: u64) -> Option<&ID3D12Resource> {
        self.copies.get(&range).map(|c| &c.2)
    }

    /// `fence` signalled to `value` on the sync copy queue after every call queued before (the
    /// converter's gate, after the copies it submitted).
    pub fn signal_after(&mut self, fence: &ID3D12Fence, value: u64) {
        self.flush_sync_tiles();
        self.sub.push(crate::submit::Op::Signal { fence: fence.clone(), value });
    }

    /// The open batch (oldest of sync or background tex): (its fence value, how long it has been
    /// open, its copies, the value its queue has passed).
    pub fn open_batch(&self) -> Option<(u64, std::time::Duration, u32, u64)> {
        let sync_open = self.open.as_ref().map(|s| {
            (s.value, self.open_since.map_or(std::time::Duration::ZERO, |t| t.elapsed()), self.batched, unsafe { self.fence.GetCompletedValue() })
        });
        let tex_open = self.tex.as_ref().and_then(|tq| {
            tq.open.as_ref().map(|s| {
                (s.value, tq.open_since.map_or(std::time::Duration::ZERO, |t| t.elapsed()), tq.batched, unsafe { tq.fence.GetCompletedValue() })
            })
        });
        match (sync_open, tex_open) {
            (Some(a), Some(b)) => Some(if a.1 >= b.1 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// A test's driver that blocks in every UpdateTileMappings of this card's sync queue until let go.
    #[cfg(test)]
    pub(crate) fn submitter(&self) -> &crate::submit::Submitter {
        &self.sub
    }

    fn stale_job(&mut self) {
        STALE_JOBS.hit();
        self.stale_jobs += 1;
    }

    pub fn idle(&self) -> bool {
        let sync_idle = self.open.is_none() && unsafe { self.fence.GetCompletedValue() >= self.value };
        let tex_idle = self.tex.as_ref().is_none_or(|tq| tq.open.is_none() && unsafe { tq.fence.GetCompletedValue() >= tq.value });
        let unmap_idle = self.unmap.as_ref().is_none_or(|u| !u.dirty && unsafe { u.fence.GetCompletedValue() >= u.value });
        sync_idle && tex_idle && unmap_idle
    }
}

impl Card for D3dCard {
    /// Queued for a stream worker (wire): only the range and its place are kept here; the bytes
    /// are read by the worker, through mem's own view of the pool's pages.
    fn send_range(&mut self, range: u64, gpu: u64, len: u64) {
        if self.window.is_some() && !self.tex_ranges.contains_key(&range) {
            BUFFER_BY_WINDOW.hit();
            return;
        }
        if !self.tex_ranges.contains_key(&range) {
            // The old copy holds the old bytes: the range is read where the game wrote it
            // until the new copy has passed its fence.
            self.free_copy(range);
        }
        self.ticket += 1;
        self.tickets.insert(range, self.ticket);
        QUEUED.hit();
        self.queued.push((range, gpu, len, self.ticket));
    }

    fn is_texture(&self, range: u64) -> bool {
        self.tex_ranges.contains_key(&range)
    }

    /// Bytes `lo..hi` of window tile `tile` (pool page `page`) arrived: the tile gets card
    /// memory if it has none, and a worker copies the bytes in.
    fn window_bytes(&mut self, tile: u32, page: u32, lo: u64, hi: u64) {
        let Some(w) = self.window.as_ref() else { return };
        let mut newly_filled = false;
        if !w.runs.contains_key(&tile) {
            let run = match self.page_run() {
                Ok(r) => r,
                Err(e) => {
                    FAILED.hit();
                    host::log!("stream: card memory for window tile {tile} refused: {e}");
                    return;
                }
            };
            let (heap, offset, parts_at) = {
                let w = self.window.as_mut().unwrap();
                let heap = self.page_heaps[run.0].clone().expect("a tile's heap is held while it is");
                let offset = run.1 as u32;
                let parts_at: Vec<(ID3D12Resource, u32)> = w.holding(tile).into_iter().map(|(p, at)| (p.clone(), at)).collect();
                w.runs.insert(tile, run);
                w.index_add(run.0, tile);
                w.set_zeroed(tile, false);
                (heap, offset, parts_at)
            };
            // The same card memory in every part holding the tile.
            for (part, at) in parts_at {
                let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() });
                self.tile_buf.push(crate::submit::Op::Tiles { res: part, region: Some((coord, size)), heap: Some(heap.clone()), start: offset, linear_span: None });
            }
            newly_filled = true;
            WINDOW_TILES.hit();
            self.on_card += crate::pool::TILE;
        }
        let w = self.window.as_ref().unwrap();
        let gen = *w.gens.get(&tile).unwrap_or(&0);
        // Publish `COPIES_QUEUED` and per-tile `queued` before setting `Filled::bits` (Release)
        // so lock-free readers observing `bits == 1` also observe the queued copy before submit.
        queued_change(w.filled, tile, true);
        if newly_filled {
            set_filled(w.filled, tile, true);
        }
        // Widen partial sub-tile arrivals on a freshly mapped VRAM tile to the full 64 KiB page
        // so the newly allocated tile never retains uninitialized VRAM bytes outside `lo..hi`.
        let (copy_lo, copy_hi) = if newly_filled { (0, crate::pool::TILE) } else { (lo, hi) };
        self.page_queue.push((tile, gen, page, copy_lo, copy_hi));
    }

    /// Window tile `tile` left the GPU view: its card memory goes back once the queue passes
    /// the next submission, and copies begun for it are dropped.
    fn window_holds(&self, tile: u32) -> bool {
        self.window.as_ref().is_some_and(|w| w.runs.contains_key(&tile))
    }

    fn window_was_bound(&self, tile: u32) -> bool {
        self.window.as_ref().is_some_and(|w| is_bound_tile(w.filled, tile))
    }

    fn window_clear_bound(&mut self, tile: u32) {
        if let Some(f) = self.window.as_ref().map(|w| w.filled) {
            set_bound_tile(f, tile, false);
        }
    }

    fn window_why(&mut self, tile: u32, why: u8) {
        if let Some(f) = self.window.as_ref().map(|w| w.filled) {
            if let Some(c) = f.why.get(tile as usize) {
                c.store(why, std::sync::atomic::Ordering::Relaxed);
            }
            // The tile's state changed: a bind may ask for it again.
            if let Some(a) = f.asked.get(tile as usize) {
                a.store(false, std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn window_out(&mut self, tile: u32) {
        let Some(w) = self.window.as_mut() else { return };
        let new_gen = {
            let g = w.gens.entry(tile).or_insert(0);
            *g += 1;
            *g
        };
        if let Some(tg) = w.filled.tile_gen.get(tile as usize) {
            tg.store(new_gen as u32, std::sync::atomic::Ordering::Release);
        }
        let Some(run) = w.runs.remove(&tile) else { return };
        w.index_remove(run.0, tile);
        // After any copy into `tile` recorded in the open batch (a copy of the old page must not
        // land on the tile's next memory or on the shared zero tile).
        self.flush_if_open_win_tile(tile);
        let (ops, zeroed_count, filled) = {
            let Some(w) = self.window.as_mut() else { return };
            let (ops, zeroed_count) = match &w.zeros {
                // Back to the tile of zeros: never unmapped (a read of it must come back).
                Some(z) => {
                    let ops: Vec<crate::submit::Op> = w.holding(tile).into_iter().map(|(p, at)| w.to_zeros(p, at, tile, z)).collect();
                    let n = ops.len() as u64;
                    w.set_zeroed(tile, true);
                    (ops, n)
                }
                None => {
                    let ops: Vec<crate::submit::Op> = w.holding(tile).into_iter().map(|(p, at)| {
                        let (coord, size) = (D3D12_TILED_RESOURCE_COORDINATE { X: at, ..Default::default() }, D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() });
                        crate::submit::Op::Tiles { res: p.clone(), region: Some((coord, size)), heap: None, start: 0, linear_span: None }
                    }).collect();
                    (ops, 0)
                }
            };
            (ops, zeroed_count, w.filled)
        };
        self.tile_buf.extend(ops);
        if zeroed_count > 0 {
            WINDOW_ZEROED.add(zeroed_count);
        }
        set_filled(filled, tile, false);
        WINDOW_TILES_BACK.hit();
        self.on_card -= crate::pool::TILE;
        self.hold_retire.pages.push((self.value + 1, run));
    }

    fn tile_unmapped(&mut self, tile_va: u64) -> Vec<u64> {
        let base_tile = tile_va & !(crate::pool::TILE - 1);
        if let Some(cands) = self.tex_by_base_tile.get(&base_tile).cloned() {
            for va in cands {
                let drop_now = if let Some(t) = self.textures.get_mut(&va) {
                    if t.source.is_none() {
                        t.base_unmapped = true;
                        t.ranges.iter().all(|id| !self.tex_ranges.get(id).is_some_and(|r| r.held))
                    } else {
                        false
                    }
                } else {
                    false
                };
                if drop_now {
                    self.evict_unmapped_texture(va);
                }
            }
        }
        std::mem::take(&mut self.evicted_pending)
    }

    fn tile_mapped_gpu(&mut self, tile_va: u64) {
        let base_tile = tile_va & !(crate::pool::TILE - 1);
        if let Some(cands) = self.tex_by_base_tile.get(&base_tile) {
            for &va in cands {
                if let Some(t) = self.textures.get_mut(&va) {
                    t.base_unmapped = false;
                }
            }
        }
    }

    fn free(&mut self, range: u64) {
        self.tickets.remove(&range);
        if self.tex_ranges.contains_key(&range) {
            return self.free_levels(range);
        }
        self.free_copy(range);
    }
}

impl D3dCard {
    fn free_copy(&mut self, range: u64) {
        if let Some((gpu, len, buf, at)) = self.copies.remove(&range) {
            FREED.hit();
            self.on_card -= len;
            if at == 0 {
                mem::clear_home(gpu as usize, len as usize);
            }
            // The game may still have lists in flight that read it.
            self.let_go(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gate4y: a BC1 description where a BC7 texture of the same size was is a new texture; a
    /// view in its own family with fewer levels is the same one.
    #[test]
    fn a_description_of_another_family_is_a_new_texture() {
        let old = D3D12_RESOURCE_DESC { Width: 2048, Height: 2048, MipLevels: 10, Format: DXGI_FORMAT(99), ..Default::default() };
        let g = (2048, 2048, 3, 1);
        let d = |fmt, mips| D3D12_RESOURCE_DESC1 { Width: 2048, Height: 2048, MipLevels: mips, Format: DXGI_FORMAT(fmt), ..Default::default() };
        assert!(same_texture(&old, g, g, &d(99, 10)));
        assert!(same_texture(&old, g, g, &d(98, 4)), "BC7 unorm view of a BC7 srgb texture");
        assert!(same_texture(&old, g, g, &d(99, 0)));
        assert!(!same_texture(&old, g, g, &d(71, 10)), "BC1 where BC7 was");
        assert!(!same_texture(&old, g, g, &d(99, 11)), "more levels than were made");
        assert!(!same_texture(&old, g, (1024, 1024, 3, 1), &d(99, 10)));
    }

    /// The game's half of the sub-chain view (lane I1, GFX10's order from the base: the tail,
    /// then the smallest levels, level 0 last), by stream's GFX10 model (`layout.rs`): the chain
    /// from a level m outside the full chain's mip tail has its levels at the very bytes of the
    /// full chain's levels m and on (one card texture answers both); a chain whose first level
    /// is in the tail packs that tail otherwise (other places in the tail block).
    #[test]
    fn a_sub_chain_at_the_same_base_is_the_full_chains_levels_above_the_tail() {
        // BC1 1024 and 512 (the commonest views in lanes1), BC7, RGBA8, 4KB_S and 64KB_S.
        let mut differ = Vec::new();
        for (w, h, mips, fmt, layout) in [(1024u64, 1024u32, 11u16, 71u32, 0x105u32), (512, 512, 10, 71, 0x105), (2048, 2048, 12, 98, 0x105), (256, 128, 9, 28, 0x105), (1024, 1024, 11, 71, 0x109)] {
            let full = layout::Shape::of(3, w, h, 1, mips, fmt, layout, 1).unwrap();
            for m in 1..mips as u32 {
                let sub = layout::Shape::of(3, (w >> m).max(1), (h >> m).max(1), 1, mips - m as u16, fmt, layout, 1).unwrap();
                let same = sub.levels.iter().enumerate().all(|(j, l)| {
                    let f = &full.levels[j + m as usize];
                    (l.w, l.h, l.start, l.len, l.tail) == (f.w, f.h, f.start, f.len, f.tail)
                });
                let in_tail = full.levels[m as usize].tail.is_some();
                if !in_tail {
                    assert!(same, "{w}x{h} format {fmt} layout {layout:#x}: the chain from {m}, above the tail");
                }
                if !same {
                    differ.push((w, fmt, layout, m));
                }
            }
        }
        // 1024² BC1 4KB_S from level 5 (32²) is one such (stream's model: its tail block packs
        // the chain's levels at other places); sub_chain compares level by level, not by this.
        assert!(differ.contains(&(1024, 71, 0x105, 5)), "{differ:?}");
    }

    /// The sub-chain view at the card (lane I1's 3,022 "made anew" in lanes1): a 1024² BC1
    /// texture described again from level 2 (256², 9 levels) and from every level it has there
    /// keeps its card texture; from a level in the mip tail (32², level 5) it is made anew.
    #[test]
    fn a_view_of_the_chain_from_a_resident_level_keeps_the_texture() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let (_mem, va) = game_memory();
        let d = |w: u64, mips| D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w, Height: w as u32, DepthOrArraySize: 1, MipLevels: mips, Format: DXGI_FORMAT(71), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        let mut ids = 0u64;
        assert!(!card.texture(va, &d(1024, 11), &mut |_, _| { ids += 1; ids }).is_empty());
        let res = card.textures[&va].res.clone();
        for (w, mips) in [(256, 9), (256, 0), (512, 10)] {
            assert!(card.texture(va, &d(w, mips), &mut |_, _| unreachable!("kept: nothing to describe")).is_empty(), "{w} from its level");
            assert_eq!(card.textures[&va].res, res, "{w}: the full texture kept");
        }
        assert!(!card.texture(va, &d(32, 6), &mut |_, _| { ids += 1; ids }).is_empty(), "from a level in the tail: made anew");
        assert_eq!(card.textures[&va].desc.Width, 32);
        mem::clear_home(va as usize, 1 << 20);
    }

    use crate::pool::{Pool, View, TILE};

    fn warp() -> ID3D12Device {
        crate::testdev::warp()
    }

    /// Memory of this process standing in for the game's write-only pool: the game's bytes at
    /// the game's own address.
    fn game_memory() -> (&'static mut [u8], u64) {
        let m: &'static mut [u8] = Box::leak(vec![0u8; 1 << 20].into_boxed_slice());
        let va = m.as_ptr() as u64;
        (m, va)
    }

    pub(super) fn wait_idle(card: &mut D3dCard) {
        card.flush().unwrap();
        let t = std::time::Instant::now();
        while !card.idle() {
            assert!(t.elapsed().as_secs() < 60);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Row B (run 19): staging comes back when the copy queue passes its value, though a tile
    /// run ahead of it waits for a card mark that has not passed (a list of the game's still open).
    /// In one queue with the tiles, the staging stood behind the mark: 188 chunks of 64 MiB.
    #[test]
    fn staging_comes_back_at_the_copy_fence_while_tiles_wait_for_their_card_mark() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let tile = card.tile_run(1).unwrap()[0];
        let (mark, pass) = gfx::card_mark_until();
        card.retire.push_back((FenceVals::default(), mark, true, tile));
        let mut up = card.upload_buffer(4096, Vec::new(), Vec::new()).unwrap();
        up.submitted();
        card.retire_run(false, up.run);
        drop(up);
        card.value += 1;
        card.signal_after(&card.fence.clone(), card.value);
        wait_idle(&mut card);
        card.reclaim();
        { let s = card.staging.lock().unwrap(); assert_eq!(s.uploads.free_units(), s.uploads.total(), "the staging is back at the copy fence"); }
        assert!(card.tiles.free_units() < card.tiles.total(), "the tile waits for its card mark");
        card.gauge_heaps();
        pass();
        card.reclaim();
        assert_eq!(card.tiles.free_units(), card.tiles.total(), "the tile is back once the mark passed");
    }

    /// Run 21: the game makes a render target where a streamed texture of ours (same shape, no
    /// flags) is: ours goes with its home, so gfx makes the game's resource with its flags; its
    /// ranges are forgotten (DirectStorage bytes there are the game's target's now).
    #[test]
    fn a_game_target_made_over_a_streamed_texture_takes_its_address() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let (_, va) = game_memory();
        let va = va.next_multiple_of(65536);
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 1024, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        let mut next = 0;
        let ranges = card.texture(va, &d, &mut |_, _| {
            next += 1;
            next
        });
        assert!(!ranges.is_empty() && card.textures.contains_key(&va), "a streamed texture of ours");
        let ours = card.textures[&va].res.clone();
        assert!(mem::home(va).is_some_and(|h| h.resource.as_raw() == ours.as_raw()), "and the address's home");
        let target = D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..d };
        assert!(card.texture(va, &target, &mut |_, _| 0).is_empty());
        assert!(!card.textures.contains_key(&va), "ours went");
        assert!(mem::home(va).is_none_or(|h| h.resource.as_raw() != ours.as_raw()), "and its home: gfx makes the game's");
        assert_eq!(card.take_forgotten().len(), ranges.len(), "its ranges are forgotten");
    }

    /// w-r3k: a send whose levels need more tiles than are free makes the tile heap on its
    /// worker (in `Plan::make`, without the lock), and the finish adds it before the levels get
    /// memory: no heap is made inline under the lock.
    #[test]
    fn a_sends_worker_makes_the_tile_heap_its_levels_need() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let (_, va) = game_memory();
        let va = va.next_multiple_of(65536);
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1024, Height: 1024, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        let mut next = 0;
        let ranges = card.texture(va, &d, &mut |_, _| {
            next += 1;
            next
        });
        assert!(card.textures[&va].reserved, "a reserved texture (memory per level)");
        let (gpu, len, id) = ranges[0];
        card.send(id, gpu, &vec![0u8; len as usize]);
        let (range, gpu, len, ticket) = card.take_queued()[0];
        assert!(card.tile_heaps.is_empty(), "no tile heap yet");
        let job = card.begin(range, gpu, len, ticket).unwrap();
        assert!(matches!(&job.what, What::Levels { heap: Some(_), .. }), "the worker made the heap");
        assert!(card.tile_heaps.is_empty(), "none made under the lock");
        card.finish(job);
        assert_eq!(card.tile_heaps.len(), 1, "the worker's heap, none made inline");
        assert!(card.tiles_held(va) > 0, "the level got its tiles from it");
    }

    /// w-r3l: a take that may give more window tiles card memory than are free asks for a window
    /// heap first (made without the lock by wire); once added, it asks for none.
    #[test]
    fn a_window_heap_is_asked_for_ahead_of_a_take_that_needs_it() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        assert!(card.window_heap_wanted(4).is_none(), "no window, no heap");
        let (_, va) = game_memory();
        card.make_window(va.next_multiple_of(1 << 20), 64 << 20).unwrap();
        let (dev, tiles) = card.window_heap_wanted(4).expect("no window tiles free: a heap asked for");
        assert!(tiles >= 4);
        card.add_heap(make_heap(&dev, tiles, WINDOW_HEAP).unwrap(), tiles, true);
        assert!(card.window_heap_wanted(4).is_none(), "enough free now");
        assert_eq!(card.window_heap_wanted(tiles + 1).map(|w| w.1), Some(card.page_tiles.chunk_for(1)), "only the shortfall");
    }

    /// Run 23's panic, by class: a staging run comes back (into chunk 0) while a taker that found
    /// none free is making chunk 1. The taker gets a run (the first that fits, chunk 0's), the
    /// new chunk stays free, and every run is accounted for: given back, all of both chunks is
    /// free again.
    #[test]
    fn a_run_given_back_while_a_chunk_is_made_is_taken_and_none_is_lost() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let whole = UPLOAD_CHUNK;
        let mut a = card.upload_buffer(whole, Vec::new(), Vec::new()).unwrap();
        a.submitted();
        let run_a = a.run;
        drop(a);
        assert_eq!(card.staging.lock().unwrap().uploads.chunk_counts(), (1, 0), "chunk 0 wholly taken");
        // While the next taker makes chunk 1, chunk 0's run comes back (a reclaim's give).
        let staging = card.staging.clone();
        *WHILE_MAKING.lock().unwrap() = Some((std::thread::current().id(), Box::new(move || {
            staging.lock().unwrap().uploads.give(run_a.0, run_a.1, run_a.2);
        })));
        let mut b = card.upload_buffer(whole, Vec::new(), Vec::new()).expect("the taker gets a run");
        assert!(WHILE_MAKING.lock().unwrap().is_none(), "the run came back while the chunk was made");
        assert_eq!(b.run.0, run_a.0, "the first run that fits: chunk 0's");
        assert_eq!(card.staging.lock().unwrap().uploads.chunk_counts(), (2, 1), "chunk 1 made and left free");
        // Writing through the taker's mapping lands in its own chunk's bytes.
        unsafe { std::ptr::write_bytes(b.at, 0xab, 16) };
        b.submitted();
        let run_b = b.run;
        drop(b);
        let s = card.staging.clone();
        let mut s = s.lock().unwrap();
        s.uploads.give(run_b.0, run_b.1, run_b.2);
        assert_eq!(s.uploads.free_units(), s.uploads.total(), "no run lost: both chunks wholly free");
    }

    /// w-r3j: 1,000 sends of 8 MiB in sequence, the copy queue passing every 16 of them: the
    /// staging chunks held never pass those in flight and one spare. Then a burst of 64 with the
    /// queue held (8 chunks in flight): once it has run, the chunks go back to one (run 20 kept
    /// 183 of 64 MiB).
    #[test]
    fn staging_chunks_held_follow_those_in_flight_and_go_back_after_a_burst() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        card.staging_idle_grace = std::time::Duration::ZERO;
        let send = |card: &mut D3dCard| {
            let mut up = card.upload_buffer(8 << 20, Vec::new(), Vec::new()).unwrap();
            up.submitted();
            card.retire_run(false, up.run);
        };
        let pass = |card: &mut D3dCard| {
            card.value += 1;
            card.signal_after(&card.fence.clone(), card.value);
            wait_idle(card);
            card.reclaim();
        };
        let counts = |card: &D3dCard| card.staging.lock().unwrap().uploads.chunk_counts();
        let mut most = 0;
        for k in 0..1000 {
            send(&mut card);
            let (held, empty) = counts(&card);
            assert!(held <= (held - empty) + 1, "send {k}: {held} chunks held, {} in flight", held - empty);
            most = most.max(held);
            if k % 16 == 15 {
                pass(&mut card);
            }
        }
        assert!(most <= 3, "16 sends of 8 MiB in flight fit in 2 chunks and a spare: {most}");
        for _ in 0..64 {
            send(&mut card);
        }
        assert!(counts(&card).0 >= 8, "the burst held its chunks while in flight");
        pass(&mut card);
        assert_eq!(counts(&card).0, 1, "after the burst, one spare chunk");
        card.gauge_heaps();
    }

    /// What wire's workers do with the queued sends, here at once (each range's bytes at `view`).
    fn drain(card: &mut D3dCard, view: &dyn Fn(u64) -> *const u8) {
        for (range, gpu, len, ticket) in card.take_queued() {
            if let Some(mut j) = card.begin(range, gpu, len, ticket) {
                j.fill(unsafe { std::slice::from_raw_parts(view(gpu), len as usize) });
                card.finish(j);
            }
        }
    }

    /// Every subresource of `res`, read back, rows packed tight (`row` bytes of `rows` each).
    pub(super) fn read_back(card: &mut D3dCard, res: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC, subs: u32) -> Vec<Vec<u8>> {
        wait_idle(card);
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
        let (mut rows, mut row, mut total) = (vec![0u32; subs as usize], vec![0u64; subs as usize], 0u64);
        unsafe { card.device.GetCopyableFootprints(desc, 0, subs, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row.as_mut_ptr()), Some(&mut total)) };
        let back = buffer(&card.device, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        let s = card.slot(OpenTouch::Unknown).unwrap();
        for (k, fp) in fps.iter().enumerate() {
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(res) }, Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(&back) }, Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            unsafe { s.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
        }
        card.submit(s, back.clone(), true).unwrap();
        wait_idle(card);
        let mut out = Vec::new();
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let all = std::slice::from_raw_parts(p.cast::<u8>(), total as usize);
            for (k, fp) in fps.iter().enumerate() {
                let mut v = Vec::new();
                for r in 0..rows[k] as usize * fp.Footprint.Depth as usize {
                    v.extend_from_slice(&all[fp.Offset as usize + r * fp.Footprint.RowPitch as usize..][..row[k] as usize]);
                }
                out.push(v);
            }
            back.Unmap(0, None);
        }
        out
    }

    /// Real textures of the game, from their own chunks (zlib and BCPack) through the pool to
    /// card textures on the software renderer, checked level by level against an independent
    /// reading (numpy, from addrlib's rules, outside the repository: `textures.txt` and
    /// `<name>.levels.out` in the case folder). The textures lie end to end, so neighbours share
    /// 64 KiB tiles. A level with no bytes has no card memory; each level's arrival gives it its
    /// own; unmapping takes it all back.
    #[test]
    fn real_textures_reach_the_card_level_by_level() {
        let dir = crate::cases::dir();
        let (Ok(list), true) = (std::fs::read_to_string(dir.join("textures.txt")), host::paths::game_dir().is_dir()) else {
            eprintln!("SKIPPED real_textures_reach_the_card_level_by_level: no textures.txt in {} or no game folder", dir.display());
            return;
        };
        let device = warp();
        let mut card = D3dCard::new(device, |_, _| {}).unwrap();
        // Reserved levels are what this checks: no small texture placed whole.
        card.small_ok = false;
        let (base, window) = (0x7_4000_0000u64, 16 * TILE);
        let mut mem_bytes = vec![0u8; window as usize];
        let mut pool = Pool::new(base, window, 16);
        let tables = crate::bcpack::Tables::get().unwrap();
        let mut ids = 0u64;
        let mut texs = Vec::new();
        let mut off = 0usize;
        for line in list.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let f: Vec<&str> = line.split('\t').collect();
            let (name, file, w, h, fmt, mips) = (f[0], host::paths::game_dir().join(f[1]), f[2].parse::<u64>().unwrap(), f[3].parse::<u32>().unwrap(), f[4].parse::<i32>().unwrap(), f[5].parse::<u16>().unwrap());
            let mut bytes = Vec::new();
            for c in f[6].split(',') {
                let n: Vec<usize> = c.split(':').map(|x| x.parse().unwrap()).collect();
                let src = crate::cases::Case { kind: String::new(), file: file.clone(), offset: n[1] as u64, src_len: n[2], dst_len: n[3], expected: None }.source();
                let mut dst = vec![0u8; n[3]];
                match n[0] {
                    0 => dst.copy_from_slice(&src[..n[3]]),
                    8 => assert_eq!(host::inflate::zlib(&src, &mut dst).unwrap().1, n[3], "{name}"),
                    k => crate::bcpack::decode(k as u8, &src, &mut dst, tables).unwrap(),
                }
                bytes.extend_from_slice(&dst);
            }
            if off + bytes.len() > window as usize {
                eprintln!("{name}: past the test window, left out");
                continue;
            }
            mem_bytes[off..off + bytes.len()].copy_from_slice(&bytes);
            let expected = std::fs::read(dir.join(format!("{name}.levels.out"))).unwrap();
            texs.push((name.to_string(), base + off as u64, bytes.len(), w, h, fmt, mips, expected));
            off = (off + bytes.len()).next_multiple_of(4096);
        }
        assert!(!texs.is_empty());
        let view = |gpu: u64| -> *const u8 { mem_bytes[(gpu - base) as usize..].as_ptr() };
        pool.map(0, &(0..16).collect::<Vec<u32>>(), View::Gpu, &view, &mut card);
        let mut all_ranges = Vec::new();
        for (name, va, _, w, h, fmt, mips, _) in &texs {
            let d = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: *w,
                Height: *h,
                DepthOrArraySize: 1,
                MipLevels: *mips,
                Format: DXGI_FORMAT(*fmt),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let ranges = card.texture(*va, &d, &mut |_, _| {
                ids += 1;
                ids
            });
            assert!(!ranges.is_empty(), "{name}");
            assert!(card.texture(*va, &d, &mut |_, _| unreachable!()).is_empty(), "described twice: made once");
            for &(gpu, len, id) in &ranges {
                pool.describe(id, gpu, len, &view, &mut card);
            }
            assert_eq!(card.tiles_held(*va), 0, "{name}: described, no bytes, no memory");
            let home = mem::home(*va).unwrap();
            assert_eq!((home.resource.as_raw(), home.offset), (card.textures[va].res.as_raw(), 0), "{name}: the texture is its address's home");
            all_ranges.push(ranges);
        }
        // Level 0 of the first texture alone (it is its last range): only its tiles.
        let (first_va, first_ranges) = (texs[0].1, &all_ranges[0]);
        let (gpu0, len0, _) = *first_ranges.last().unwrap();
        pool.arrived_span(gpu0 - base, len0, &view, &mut card);
        assert_eq!(card.tiles_held(first_va), 0, "queued, not converted where it arrived");
        drain(&mut card, &view);
        let level0 = card.tiles_held(first_va);
        assert!(level0 > 0, "level 0 got memory");
        // Every other range, smallest levels first, texture by texture.
        for (k, ranges) in all_ranges.iter().enumerate() {
            for &(gpu, len, _) in ranges {
                pool.arrived_span(gpu - base, len, &view, &mut card);
            }
            drain(&mut card, &view);
            if k == 0 {
                assert!(card.tiles_held(first_va) > level0, "the other levels got their own");
                // The next texture shares a tile with this one, but has no bytes yet.
                if texs.len() > 1 {
                    assert_eq!(card.tiles_held(texs[1].1), 0, "a neighbour's bytes are not this texture's");
                }
            }
        }
        wait_idle(&mut card);
        for (name, va, len, _, _, _, mips, expected) in &texs {
            let (res, desc) = (card.textures[va].res.clone(), card.textures[va].desc);
            let levels = read_back(&mut card, &res, &desc, *mips as u32);
            let mut at = 0;
            for (i, got) in levels.iter().enumerate() {
                let want = &expected[at..at + got.len()];
                assert!(got == want, "{name}: level {i} ({} bytes) differs from the independent reading", got.len());
                at += got.len();
            }
            assert_eq!(at, expected.len(), "{name}: every level compared");
            eprintln!("{name}: {mips} levels, {len} console bytes, {} card tiles: as read", card.tiles_held(*va));
        }
        assert_eq!(card.on_card, texs.iter().map(|t| t.2 as u64).sum::<u64>(), "on_card counts console bytes");
        // Leaving the GPU view takes every level's memory back.
        pool.unmap(0, 16, View::Gpu, &mut card);
        for t in &texs {
            assert_eq!(card.tiles_held(t.1), 0, "{}: unmapped, no memory", t.0);
        }
        assert_eq!(card.on_card, 0);
        // Sub-allocated: one heap held every texture's tiles, one upload buffer the staging, and
        // every run comes back once the queue has passed the next submission.
        assert_eq!((card.tile_heaps.len(), card.staging.lock().unwrap().chunks.iter().flatten().count()), (1, 1));
        card.value += 1;
        card.signal_after(&card.fence.clone(), card.value);
        wait_idle(&mut card);
        card.reclaim();
        assert_eq!(card.tiles.free_units(), card.tiles.total(), "every tile run back");
        { let s = card.staging.lock().unwrap(); assert_eq!(s.uploads.free_units(), s.uploads.total(), "every staging run back"); }
        // A job dropped anywhere without its finish gives its staging back.
        // Re-describe texs[0] after the full unmap evicted it (Step 3A).
        let (name, va, len, w, h, fmt, mips, _) = &texs[0];
        let d_orig = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: *w, Height: *h, DepthOrArraySize: 1, MipLevels: *mips, Format: DXGI_FORMAT(*fmt), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        pool.map(0, &(0..16).collect::<Vec<u32>>(), View::Gpu, &view, &mut card);
        let re_ranges = card.texture(*va, &d_orig, &mut |_, _| { ids += 1; ids });
        let _ = card.take_forgotten();
        for &(gpu, rlen, id) in &re_ranges {
            pool.describe(id, gpu, rlen, &view, &mut card);
        }
        let (gpu, rlen, _) = re_ranges[0];
        pool.arrived_span(gpu - base, rlen, &view, &mut card);
        let (range, gpu, rlen, ticket) = card.take_queued()[0];
        drop(card.begin(range, gpu, rlen, ticket).unwrap());
        card.reclaim();
        { let s = card.staging.lock().unwrap(); assert_eq!(s.uploads.free_units(), s.uploads.total(), "a dropped job's staging back"); }
        // Bytes before the description: the description converts nothing on its own thread;
        // the ranges are queued for a worker, which converts them. (A texture of another shape at
        // the same address is a new one; the chain from a level of the old one is not, see
        // `a_view_of_the_chain_from_a_resident_level_keeps_the_texture`.)
        pool.arrived_span(va - base, *len as u64, &view, &mut card);
        card.take_queued();
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: *w / 2, Height: *h, DepthOrArraySize: 1, MipLevels: *mips - 1, Format: DXGI_FORMAT(*fmt), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0), ..Default::default() };
        let (unknown, sent) = (UNKNOWN_AS_4KB_S.get(), LEVELS_SENT.get());
        let (described, old_ranges) = (pool.ranges(), re_ranges.len());
        let ranges = card.texture(*va, &d, &mut |_, _| {
            ids += 1;
            ids
        });
        // What wire does: the replaced texture's ranges leave the pool before the new ones come.
        let gone = card.take_forgotten();
        assert_eq!(gone.len(), old_ranges, "{name}: every range of the replaced texture forgotten");
        for id in gone {
            pool.forget(id);
        }
        assert_eq!(pool.ranges(), described - old_ranges);
        for (gpu, len, id) in ranges {
            pool.describe(id, gpu, len, &view, &mut card);
        }
        assert!(!card.queued.is_empty(), "{name}: complete at its description, queued for a worker");
        assert_eq!(card.tiles_held(*va), 0, "nothing converted on the describing thread");
        assert_eq!(UNKNOWN_AS_4KB_S.get(), unknown + 1, "Layout UNKNOWN read as 4KB_S, counted");
        drain(&mut card, &view);
        assert!(card.tiles_held(*va) > 0 && LEVELS_SENT.get() > sent, "the worker step converted them");
        mem::clear_home(0, 0);
    }

    /// A texture the game writes itself, console-tiled, at an address whose home is already
    /// another card texture (not mappable: a default-heap texture over the span): a view makes
    /// the card texture from the game's bytes at the address, never from the home, and it
    /// becomes the address's home; a level written again is converted again.
    /// c-warp68's case, smaller: a linear A8 texture gfx made over game memory (its own card
    /// home), mapped and written by the processor. Its unmap converts it (a held map's writes,
    /// X-484); once a frame converts nothing; as a Bink plane it converts at a decode of its set
    /// (X-581), outside the lock; released (home gone), it is dropped.
    #[test]
    fn a_mapped_texture_is_converted_at_its_unmap_and_at_a_bink_decode() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (mapped, va) = game_memory();
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 300, Height: 5, DepthOrArraySize: 1, MipLevels: 3, Format: DXGI_FORMAT_A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x100), Flags: D3D12_RESOURCE_FLAGS(0x300000), ..Default::default() };
        let pdesc = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Flags: D3D12_RESOURCE_FLAG_NONE, ..d };
        let res = card.committed(&pdesc).unwrap();
        let shape = layout::Shape::of(3, 300, 5, 1, 3, 65, 0x100, 1).unwrap();
        let fill = |mapped: &mut [u8], seed: u8| -> Vec<Vec<u8>> {
            shape.levels.iter().map(|l| {
                let lin: Vec<u8> = (0..l.w * l.h).map(|i| (i as u8).wrapping_mul(13).wrapping_add(seed)).collect();
                layout::tile_level(shape.pattern, l, &lin, l.w, 0, &mut mapped[l.start..]);
                lin
            }).collect()
        };
        // gfx holds the game's object (here `res` itself); placed anywhere, not only as a home.
        // Converted at its first map too (what the game wrote before it).
        let at_map = card.texture_mapped(va, va, &res, &d);
        assert!(at_map.is_some(), "converted at its first map");
        assert_eq!(card.mapped.len(), 1);
        let lin = fill(mapped, 1);
        let finish = |card: &mut D3dCard, jobs: Vec<(Job, u64, usize)>| {
            for (mut j, cpu, len) in jobs {
                j.fill(unsafe { std::slice::from_raw_parts(cpu as *const u8, len) });
                assert!(card.finish_whole(j));
            }
        };
        let jobs = card.mapped_frame(Some(va), &|_, _| false);
        assert_eq!(jobs.len(), 1, "an unmap begins one conversion");
        finish(&mut card, jobs);
        wait_idle(&mut card);
        assert!(read_back(&mut card, &res, &pdesc, 3) == lin, "converted at its unmap, every level");
        let [_, not_bink, writes] = card.mapped_seen;
        fill(mapped, 50);
        assert!(card.mapped_frame(None, &|_, _| false).is_empty());
        assert!(card.mapped_frame(None, &|_, _| false).is_empty());
        assert_eq!(card.mapped_seen[2], writes, "nothing converted once a frame");
        assert_eq!(card.mapped_seen[1], not_bink + 1, "no Bink plane: counted once");
        // A decode of its set: converted from its bytes, the lock's part apart from the fill.
        let lin = fill(mapped, 77);
        let frames = card.mapped_seen[0];
        assert!(card.begin_planes(&[va + 4096]).is_empty(), "another plane's address");
        let jobs = card.begin_planes(&[va + 16]);
        assert_eq!(jobs.len(), 1);
        finish(&mut card, jobs);
        assert_eq!(card.mapped_seen[0], frames + 1);
        wait_idle(&mut card);
        assert!(read_back(&mut card, &res, &pdesc, 3) == lin, "converted at the decode");
        drop(at_map);
        drop(res);
        assert!(card.mapped_frame(None, &|_, _| true).is_empty());
        assert!(card.mapped.is_empty(), "released by gfx: dropped");
    }

    /// lanes2's `:665` site: nothing asks whether the game's bytes are readable where the wire
    /// lock is held. An unmap of a mapped texture whose bytes are gone (made unreadable here)
    /// still begins its conversion; the check where the bytes are read (wire's fill, outside the
    /// lock) finds it, and the mapped texture is converted no more.
    #[test]
    fn an_unreadable_mapped_texture_is_found_where_its_bytes_are_read() {
        use windows::Win32::System::Memory::*;
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let at = unsafe { VirtualAlloc(None, 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert!(at != 0);
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 300, Height: 5, DepthOrArraySize: 1, MipLevels: 3, Format: DXGI_FORMAT_A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x100), Flags: D3D12_RESOURCE_FLAGS(0x300000), ..Default::default() };
        let pdesc = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Flags: D3D12_RESOURCE_FLAG_NONE, ..d };
        let res = card.committed(&pdesc).unwrap();
        drop(card.texture_mapped(at, at, &res, &d));
        let mut was = PAGE_PROTECTION_FLAGS(0);
        unsafe { VirtualProtect(at as *const _, 1 << 16, PAGE_NOACCESS, &mut was) }.unwrap();
        let jobs = card.mapped_frame(Some(at), &|_, _| false);
        assert_eq!(jobs.len(), 1, "begun with no readability asked under the lock");
        let (cpu, len) = (jobs[0].1, jobs[0].2);
        assert!(!readable(cpu, len as u64), "found where the bytes are read");
        drop(jobs);
        card.not_readable(cpu);
        assert!(card.mapped.is_empty() && card.mapped_frame(Some(at), &|_, _| false).is_empty(), "converted no more");
        unsafe { VirtualProtect(at as *const _, 1 << 16, PAGE_READWRITE, &mut was) }.unwrap();
    }

    /// gate5h: a streamed (reserved) texture the game described in the pool but no file fills,
    /// written by the processor (a Bink plane): every level converts at the write, though no
    /// range of it was ever held; a level evicted since its range was held is left out.
    #[test]
    fn a_processor_write_converts_levels_no_file_filled() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (mapped, va) = game_memory();
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 3, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        let mut ids = 0u64;
        assert!(!card.texture(va, &d, &mut |_, _| { ids += 1; ids }).is_empty());
        let t = &card.textures[&va];
        if !t.reserved {
            eprintln!("SKIPPED: the device made no reserved texture");
            mem::clear_home(0, 0);
            return;
        }
        let (res, desc) = (t.res.clone(), t.desc);
        let shape = layout::Shape::of(3, 256, 256, 1, 3, 61, 0x105, 1).unwrap();
        let fill = |mapped: &mut [u8], seed: u8| -> Vec<Vec<u8>> {
            shape.levels.iter().map(|l| {
                let lin: Vec<u8> = (0..l.w * l.h).map(|i| (i as u8).wrapping_mul(29).wrapping_add(seed)).collect();
                layout::tile_level(shape.pattern, l, &lin, l.w, 0, &mut mapped[l.start..]);
                lin
            }).collect()
        };
        let lin = fill(mapped, 5);
        let finish = |card: &mut D3dCard, j: Option<(Job, u64, usize)>| {
            let (mut j, cpu, len) = j.expect("a conversion begun");
            j.fill(unsafe { std::slice::from_raw_parts(cpu as *const u8, len) });
            assert!(card.finish_whole(j));
        };
        let j = card.begin_wrote(va, va, &res, &desc.clone());
        finish(&mut card, j);
        wait_idle(&mut card);
        assert!(read_back(&mut card, &res, &desc, 3) == lin, "every level converted, none ever held");
        // Level 0's range held, then evicted: a write leaves it out, the others convert.
        let id = *card.textures[&va].ranges.iter().find(|id| card.tex_ranges[*id].subs.contains(&0)).unwrap();
        card.tex_ranges.get_mut(&id).unwrap().evicted = true;
        let evicted_subs = card.tex_ranges[&id].subs.clone();
        let j = card.begin_wrote(va, va, &res, &desc.clone());
        match &j {
            Some((Job { what: What::Whole { subs, .. }, .. }, _, _)) => assert!(subs.iter().all(|s| !evicted_subs.contains(s)), "evicted levels left out: {subs:?}"),
            Some(_) => unreachable!(),
            None => assert!(evicted_subs.len() == 3, "all evicted"),
        }
        mem::clear_home(0, 0);
    }

    /// e1: copies recorded into one open batch, against one submission each (what every finish
    /// did before), on WARP: the time a copy holds the caller (the wire lock in a run), and the
    /// texture's bytes the same either way.
    #[test]
    fn batched_copies_cost_less_than_one_submission_each() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let res = card.committed(&d).unwrap();
        let shape = layout::Shape::of(3, 64, 64, 1, 1, 61, 0x100, 1).unwrap();
        let bytes: Vec<u8> = (0..shape.slice).map(|i| (i * 7) as u8).collect();
        let n = 512u32;
        let run = |card: &mut D3dCard, each: bool| -> f64 {
            let t = std::time::Instant::now();
            for _ in 0..n {
                card.convert_into(&res, &d, &shape.pattern, &shape.levels, &[0], &|_| &bytes[..]).unwrap();
                if each {
                    card.flush().unwrap();
                }
            }
            let per = t.elapsed().as_nanos() as f64 / n as f64 / 1000.0;
            wait_idle(card);
            per
        };
        let (each, batched) = (run(&mut card, true), run(&mut card, false));
        eprintln!("a 4 KiB texture copy: {each:.1} us submitted alone, {batched:.1} us in a batch of {BATCH} (WARP)");
        let lin: Vec<u8> = {
            let mut v = vec![0u8; 64 * 64];
            layout::detile_level(shape.pattern, &shape.levels[0], &bytes, &mut v, 64, 0);
            v
        };
        assert!(read_back(&mut card, &res, &d, 1)[0] == lin, "the batched copies' bytes");
        assert!(batched < each, "{batched} us batched against {each} us alone");
    }

    /// e3: tiles taken until under half a heap is free ask for a heap ahead; one made off the
    /// card's lock and added serves the next takes with no heap made inline.
    /// Over budget: a heap holding one live tile is never released, nor one whose last tile
    /// waits for a copy in flight; once that copy's fence passes, the heap goes, the spare too.
    #[test]
    fn over_budget_only_wholly_free_heaps_are_released() {
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let _full = card.tile_run(TILE_CHUNK as u32).unwrap();
        let one = card.tile_run(1).unwrap();
        assert_eq!(card.tile_heaps.iter().filter(|h| h.is_some()).count(), 2);
        // The second heap's free tiles are inside a heap that is not wholly free: held, unused,
        // and not releasable as they are (what moving its one tile away would give back).
        let f = card.tiles.fill();
        assert_eq!((f.empty, f.partly_free, f.quarters), (0, TILE_CHUNK - 1, [1, 0, 0, 1]));
        let held_mb = (2 * TILE_CHUNK * crate::pool::TILE) >> 20;
        let free_mb = ((TILE_CHUNK - 1) * crate::pool::TILE) >> 20;
        let want_prefix = format!(
            "textures held {held_mb} MB, free {free_mb} MB, of it {free_mb} MB inside 2 heaps not wholly free (by used quarter [1, 0, 0, 1]) and 0 MB in 0 wholly free; window held 0 MB"
        );
        assert!(card.fill_line().starts_with(&want_prefix), "{}", card.fill_line());
        assert_eq!(card.give_spares(), 0, "a heap with one live tile stays");
        assert!(card.tile_heaps.iter().all(|h| h.is_some()));
        // Its tile let go behind a copy not yet passed (the fence's next value).
        card.retire_run(true, one[0]);
        assert_eq!(card.give_spares(), 0, "a heap whose tile a copy in flight may touch stays");
        assert!(card.tile_heaps[1].is_some());
        unsafe { card.fence.Signal(card.value + 1) }.unwrap();
        let mut freed = 0;
        for _ in 0..200 {
            freed += card.give_spares();
            if freed > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(freed, TILE_CHUNK * crate::pool::TILE, "the wholly free heap, the spare, goes");
        assert!(card.tile_heaps[1].is_none() && card.tile_heaps[0].is_some(), "the heap with live tiles stays");
    }

    #[test]
    fn tile_heaps_are_made_ahead_when_tiles_run_low() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        assert_eq!(card.heaps_wanted().1, None, "no heap yet: nothing to keep ahead of");
        card.tile_run(1).unwrap();
        assert_eq!(card.heaps_wanted().1, None, "a heap nearly all free");
        HEAPS_LOW.store(false, std::sync::atomic::Ordering::Release);
        card.tile_run((TILE_CHUNK / 2) as u32).unwrap();
        assert!(HEAPS_LOW.load(std::sync::atomic::Ordering::Acquire), "the take marked the tiles low");
        let (dev, tiles, _) = card.heaps_wanted();
        let n = tiles.expect("a heap wanted");
        let h = make_heap(&dev, n, TEXTURE_TILES).unwrap();
        card.add_heap(h, n, false);
        assert_eq!(card.heaps_wanted().1, None, "enough free again");
        let inline = HEAPS_INLINE.get();
        card.tile_run((TILE_CHUNK / 2) as u32).unwrap();
        assert_eq!(HEAPS_INLINE.get(), inline, "served by the heap made ahead");
    }

    /// A small streamed texture is placed at 4 KiB in a shared heap, not reserved (no 64 KiB
    /// tile per level); its bytes convert into it; dropped, its run goes back once the card is
    /// past it, and a large texture is still reserved.
    #[test]
    fn small_textures_are_placed_at_4_kib() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (_mapped, va) = game_memory();
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x100), ..Default::default() };
        let mut ids = 0u64;
        card.texture(va, &d, &mut |_, _| { ids += 1; ids });
        let t = &card.textures[&va];
        if t.small.is_none() {
            eprintln!("SKIPPED: the device gave no 4 KiB alignment");
            mem::clear_home(0, 0);
            return;
        }
        assert!(!t.reserved, "placed, not reserved");
        let (res, desc) = (t.res.clone(), t.desc);
        let shape = layout::Shape::of(3, 64, 64, 1, 1, 61, 0x100, 1).unwrap();
        let bytes: Vec<u8> = (0..shape.slice).map(|i| (i * 11) as u8).collect();
        card.convert_into(&res, &desc, &shape.pattern, &shape.levels, &[0], &|_| &bytes[..]).unwrap();
        wait_idle(&mut card);
        let mut lin = vec![0u8; 64 * 64];
        layout::detile_level(shape.pattern, &shape.levels[0], &bytes, &mut lin, 64, 0);
        assert!(read_back(&mut card, &res, &desc, 1)[0] == lin, "its bytes on the card");
        drop(res);
        let free = card.small_tiles.free_units();
        // Described again at another format family: the old one dropped, its run retired.
        let d2 = D3D12_RESOURCE_DESC1 { Format: DXGI_FORMAT_R16_UNORM, ..d };
        card.texture(va, &d2, &mut |_, _| { ids += 1; ids });
        card.flush_hold_marks();
        assert_eq!(card.retire_small.len(), 1, "the old run retired");
        let big = va + 0x40000;
        let d3 = D3D12_RESOURCE_DESC1 { Width: 1024, Height: 1024, MipLevels: 1, ..d };
        card.texture(big, &d3, &mut |_, _| { ids += 1; ids });
        assert!(card.textures[&big].small.is_none(), "a large texture is not small");
        wait_idle(&mut card);
        let t = std::time::Instant::now();
        while !card.retire_small.is_empty() {
            assert!(t.elapsed().as_secs() < 20, "the run never went back");
            // A copy to move the queue's fence past the retire point, then reclaim.
            card.convert_into(&res_of(&card, big), &card.textures[&big].desc.clone(), &shape.pattern, &shape.levels, &[], &|_| &bytes[..]).ok();
            wait_idle(&mut card);
            card.reclaim();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let _ = free;
        assert_eq!(card.small_tiles.total() - card.small_tiles.free_units(), card.textures[&va].small.unwrap().2, "only the new texture's run is in use: the old one is free again");
        mem::clear_home(0, 0);
    }

    fn res_of(card: &D3dCard, va: u64) -> ID3D12Resource {
        card.textures[&va].res.clone()
    }

    /// A copy left in the open batch does NOT register a game-queue fence wait until `flush()`
    /// hands `Op::Run` to the submitter (eliminating Stage A unflushed GPU stalls); once flushed,
    /// the wait is registered with the batch's value and a game queue waiting on it completes.
    #[test]
    fn a_queue_waiting_on_an_open_batch_runs_once_it_is_submitted() {
        static WAITS: Mutex<Vec<(ID3D12Fence, u64)>> = Mutex::new(Vec::new());
        fn wait(f: &ID3D12Fence, v: u64) {
            WAITS.lock().unwrap().push((f.clone(), v));
        }
        use std::sync::Mutex;
        let device = warp();
        // The game's queue and its mark are made before the card, so a failing check drops the
        // card first: its drop submits the batch the queue waits for, and the test fails instead
        // of hanging in the queue's release (lane S, r3j).
        let game: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let ran: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut card = D3dCard::new(device.clone(), wait).unwrap();
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let res = card.committed(&d).unwrap();
        let shape = layout::Shape::of(3, 64, 64, 1, 1, 61, 0x100, 1).unwrap();
        let bytes = vec![7u8; shape.slice];
        let before = WAITS.lock().unwrap().len();
        card.convert_into(&res, &d, &shape.pattern, &shape.levels, &[0], &|_| &bytes[..]).unwrap();
        let (bv, _, n, _) = card.open_batch().expect("the copy is in the open batch");
        assert_eq!(n, 1);
        assert_eq!(WAITS.lock().unwrap().len(), before, "no game-queue wait is registered before flush()");
        card.flush().unwrap();
        assert!(card.open_batch().is_none());
        let (fence, v) = WAITS.lock().unwrap().last().cloned().expect("flush registered the batch's wait");
        assert_eq!(v, bv, "the value waited for is the flushed batch's");
        unsafe {
            game.Wait(&fence, v).unwrap();
            game.Signal(&ran, 1).unwrap();
        }
        let t = std::time::Instant::now();
        while unsafe { ran.GetCompletedValue() } < 1 {
            assert!(t.elapsed().as_secs() < 10, "the game's queue never ran after the batch's submission");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The cost of one unmap conversion with no lock contention, ea1's case: a 2048x2048 A8
    /// linear texture gfx made and the game writes through a map (4 MiB). Begin (under the
    /// lock), fill (outside it) and finish (under it), each timed.
    #[test]
    fn an_unmap_conversion_costs() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let m: &'static mut [u8] = Box::leak(vec![0u8; 4 << 20].into_boxed_slice());
        let va = m.as_ptr() as u64;
        let d = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 2048, Height: 2048, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x100), Flags: D3D12_RESOURCE_FLAGS(0x300000), ..Default::default() };
        let pdesc = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Flags: D3D12_RESOURCE_FLAG_NONE, ..d };
        let res = card.committed(&pdesc).unwrap();
        drop(card.texture_mapped(va, va, &res, &d));
        let n = 20u32;
        let (mut begin, mut fill, mut finish) = (0f64, 0f64, 0f64);
        for k in 0..n {
            m.iter_mut().step_by(4096).for_each(|b| *b = k as u8);
            let t0 = std::time::Instant::now();
            let jobs = card.mapped_frame(Some(va), &|_, _| false);
            let t1 = std::time::Instant::now();
            let filled: Vec<Job> = jobs.into_iter().map(|(mut j, cpu, len)| {
                j.fill(unsafe { std::slice::from_raw_parts(cpu as *const u8, len) });
                j
            }).collect();
            let t2 = std::time::Instant::now();
            for j in filled {
                assert!(card.finish_whole(j));
            }
            card.flush().unwrap();
            let t3 = std::time::Instant::now();
            begin += (t1 - t0).as_secs_f64();
            fill += (t2 - t1).as_secs_f64();
            finish += (t3 - t2).as_secs_f64();
            wait_idle(&mut card);
        }
        let ms = |x: f64| x * 1000.0 / n as f64;
        eprintln!("an unmap conversion of 4 MiB: begin {:.2} ms, fill {:.2} ms, finish {:.2} ms (WARP, no contention)", ms(begin), ms(fill), ms(finish));
    }

    /// 1-byte-per-4KiB probing catches an unreadable middle or tail page and handles unaligned spans.
    #[test]
    fn readable_probing_catches_noaccess_middle_page_and_handles_unaligned_spans() {
        use windows::Win32::System::Memory::*;
        let len = 4 * 4096usize;
        let at = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(at != 0);
        assert!(readable(at as u64, len as u64));
        assert!(readable((at + 137) as u64, (len - 200) as u64));
        assert!(readable(at as u64, 0));

        // Mark page 2 (middle) PAGE_NOACCESS: any span touching it must fail, spans before/after pass.
        let mut old = PAGE_PROTECTION_FLAGS(0);
        unsafe { VirtualProtect((at + 2 * 4096) as *const _, 4096, PAGE_NOACCESS, &mut old) }.unwrap();
        assert!(!readable(at as u64, len as u64));
        assert!(!readable((at + 4096 + 500) as u64, 4096), "unaligned span crossing into PAGE_NOACCESS must fail");
        assert!(readable((at + 100) as u64, (2 * 4096 - 100) as u64), "span ending right before PAGE_NOACCESS must pass");
        assert!(readable((at + 3 * 4096 + 17) as u64, 100), "span after PAGE_NOACCESS must pass");

        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }.unwrap();
    }

    /// What `readable` costs over 4 MiB that the system holds as 1,024 regions of a page each
    /// (the pool in PC memory is mapped page by page).
    #[test]
    fn readable_over_page_regions_costs() {
        use windows::Win32::System::Memory::*;
        let len = 4usize << 20;
        let at = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(at != 0);
        let mut old = PAGE_PROTECTION_FLAGS(0);
        for k in (0..len / 4096).step_by(2) {
            unsafe { VirtualProtect((at + k * 4096) as *const _, 4096, PAGE_READONLY, &mut old) }.unwrap();
        }
        let t = std::time::Instant::now();
        for _ in 0..10 {
            assert!(readable(at as u64, len as u64));
        }
        eprintln!("readable over 4 MiB in 1,024 regions: {:.2} ms a call", t.elapsed().as_secs_f64() * 100.0);
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }.unwrap();
    }

    #[test]
    fn a_written_texture_is_converted_at_its_view_and_again_at_a_rewrite() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (mapped, pool_va) = game_memory();
        let at = 8192usize;
        let other = card.committed(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() }).unwrap();
        mem::set_home(pool_va as usize + 4096, 1 << 16, &other, 0);
        let foreign = FOREIGN.get();
        let shape = layout::Shape::of(3, 256, 256, 1, 9, 71, 0x105, 1).unwrap();
        let mut seed = 3u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (seed >> 23) as u8
                })
                .collect()
        };
        let mut lin: Vec<Vec<u8>> = shape.levels.iter().map(|l| noise(l.w * l.h * 8)).collect();
        for (l, data) in shape.levels.iter().zip(&lin) {
            layout::tile_level(shape.pattern, l, data, l.w * 8, 0, &mut mapped[at + l.start..]);
        }
        let va = pool_va + at as u64;
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 9, Format: DXGI_FORMAT_BC1_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), Flags: D3D12_RESOURCE_FLAGS(0x300000), ..Default::default() };
        assert!(card.texture_written(va, &d));
        assert!(FOREIGN.get() > foreign, "over another card texture's home, counted");
        assert!(!card.texture_written(va, &d), "made once");
        let home = mem::home(va).unwrap();
        assert_eq!((home.resource.as_raw(), home.offset), (card.textures[&va].res.as_raw(), 0));
        wait_idle(&mut card);
        let (res, desc) = (card.textures[&va].res.clone(), card.textures[&va].desc);
        assert!(read_back(&mut card, &res, &desc, 9) == lin, "every level as written");
        // Level 1 and a tail level written again.
        for i in [1usize, 4] {
            let l = &shape.levels[i];
            lin[i] = noise(l.w * l.h * 8);
            layout::tile_level(shape.pattern, l, &lin[i], l.w * 8, 0, &mut mapped[at + l.start..]);
        }
        assert!(card.rewrite(va, &[1, 4]));
        assert!(!card.rewrite(va + 4096, &[0]), "no texture there");
        wait_idle(&mut card);
        assert!(read_back(&mut card, &res, &desc, 9) == lin, "rewritten levels converted again");
        // An XG copy's linear rows go in as they are (a standard level and a tail level).
        for i in [2usize, 5] {
            let l = &shape.levels[i];
            lin[i] = noise(l.w * l.h * 8);
            let mut j = card.begin_rows(va, i as u32).unwrap();
            unsafe { j.fill_rows(lin[i].as_ptr(), l.w * 8, 0) };
            card.finish_rows(j);
        }
        assert!(card.begin_rows(va + 4096, 0).is_none(), "no texture of ours there");
        wait_idle(&mut card);
        assert!(read_back(&mut card, &res, &desc, 9) == lin, "rows copied in as they are");
        mem::clear_home(pool_va as usize, 1 << 20);
        // Unreadable bytes: not made, no crash.
        assert!(!card.texture_written(0x10, &d));
    }

    /// A volume the game writes itself (a 3D texture in 4KB_S, the thick swizzle): made at its
    /// view from its tiled bytes and read back plane by plane.
    #[test]
    fn a_written_volume_reads_back() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (mapped, va) = game_memory();
        let shape = layout::Shape::of(4, 20, 9, 17, 1, 28, 0x105, 1).unwrap();
        let l = &shape.levels[0];
        let lin: Vec<u8> = (0..20 * 4 * 9 * 17).map(|i| (i * 13 % 253) as u8).collect();
        layout::tile_level(shape.pattern, l, &lin, 80, 80 * 9, &mut mapped[..l.len]);
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, Width: 20, Height: 9, DepthOrArraySize: 17, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        assert!(card.texture_written(va, &d));
        wait_idle(&mut card);
        let (res, desc) = (card.textures[&va].res.clone(), card.textures[&va].desc);
        assert!(read_back(&mut card, &res, &desc, 1)[0] == lin, "every plane as written");
        mem::clear_home(va as usize, 1 << 20);
    }

    /// A 1D texture the game writes itself (laid out as a 2D one a row high): made at its view
    /// and read back.
    #[test]
    fn a_written_1d_texture_reads_back() {
        let device = warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let (mapped, va) = game_memory();
        let shape = layout::Shape::of(2, 256, 1, 1, 1, 29, 0x105, 1).unwrap();
        let l = &shape.levels[0];
        let lin: Vec<u8> = (0..256 * 4).map(|i| (i * 31 % 241) as u8).collect();
        layout::tile_level(shape.pattern, l, &lin, 1024, 0, &mut mapped[..l.len]);
        let d = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT(0x105), ..Default::default() };
        assert_eq!(crate::wire::console_size(&d), Some((l.len as u64, 4096)));
        assert!(card.texture_written(va, &d));
        wait_idle(&mut card);
        let (res, desc) = (card.textures[&va].res.clone(), card.textures[&va].desc);
        assert!(read_back(&mut card, &res, &desc, 1)[0] == lin);
        mem::clear_home(va as usize, 1 << 20);
    }

    /// A description answered "there already" is known at its address, in each form it came in,
    /// until the texture there changes.
    #[test]
    fn a_known_description_lasts_until_its_texture_changes() {
        let d = |w: u64, mips: u16| D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w, Height: 256, DepthOrArraySize: 1, MipLevels: mips, Format: DXGI_FORMAT_BC1_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let k = Known::default();
        assert!(!k.has(0x1000, &d(256, 9), 0));
        k.note(0x1000, &d(256, 9), 0);
        k.note(0x1000, &d(128, 8), 0);
        assert!(k.has(0x1000, &d(256, 9), 0) && k.has(0x1000, &d(128, 8), 0), "the whole chain and a chain from a resident level");
        assert!(!k.has(0x1000, &d(256, 8), 0) && !k.has(0x2000, &d(256, 9), 0), "another description, another address");
        let shared = k.clone();
        k.forget(0x1000);
        assert!(!shared.has(0x1000, &d(256, 9), 0) && !shared.has(0x1000, &d(128, 8), 0), "forgotten in every clone");
    }

    /// The wait for queued window copies: at every submission in the first form; with the wait at
    /// binds, only when a bind asked for it.
    #[test]
    fn a_submission_waits_for_window_copies_when_a_bind_asked() {
        assert!(settle_due(false, false) && settle_due(true, false), "the first form: every submission");
        assert!(settle_due(true, true), "a bind asked");
        assert!(!settle_due(false, true), "no bind read a tile with a copy queued: no wait");
    }

    /// A span is answered from the pool's bits only when it lies in the window and every tile
    /// under it is mapped for the processor.
    #[test]
    fn a_span_is_mapped_when_every_tile_under_it_is() {
        use std::sync::atomic::AtomicU64;
        let bits: Vec<AtomicU64> = vec![AtomicU64::new(0b0110), AtomicU64::new(1)];
        let (base, size, tile) = (0x10_0000_0000u64, 70 * crate::pool::TILE, crate::pool::TILE);
        assert!(tiles_mapped(&bits, base, size, base + tile, 2 * tile), "tiles 1 and 2");
        assert!(tiles_mapped(&bits, base, size, base + tile + 5, tile), "inside tiles 1 and 2");
        assert!(tiles_mapped(&bits, base, size, base + 64 * tile, tile), "tile 64, the second word");
        assert!(!tiles_mapped(&bits, base, size, base, tile), "tile 0 is not mapped");
        assert!(!tiles_mapped(&bits, base, size, base + 2 * tile, tile + 1), "tile 3 is not mapped");
        assert!(!tiles_mapped(&bits, base, size, base - tile, tile) && !tiles_mapped(&bits, base, size, base + 69 * tile, 2 * tile), "outside the window");
        assert!(!tiles_mapped(&bits, base, size, base + tile, 0) && !tiles_mapped(&bits, base, size, u64::MAX - 4, 8), "empty, or past the end of memory");
    }

    /// What wire's workers do with the queued window copies, here at once (page `p`'s bytes at
    /// `mem[p * TILE..]`).
    fn drain_pages(card: &mut D3dCard, mem: &[u8]) {
        for (tile, gen, page, lo, hi) in card.take_page_queue() {
            if let Some(mut j) = card.begin_page(tile, gen, lo, hi) {
                let at = page as usize * TILE as usize;
                j.fill(&mem[at + lo as usize..at + hi as usize]);
                card.finish_page(j);
            }
        }
    }

    /// The window tests one at a time (they share mem's homes at their window bases).
    pub(super) static WINDOW_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Two cards' windows at once (the wire test's beside a card test's, orch 4622301's failure
    /// of `the_window_is_one_card_buffer_filled_at_arrival`): a tile given card memory in the
    /// older window shows there and not in the newer one, which has none. One map for the newest
    /// window let the older card's tile show in the newer window and read the older one as
    /// filled everywhere.
    #[test]
    fn each_window_keeps_its_own_filled_tiles() {
        let (a_base, b_base, window) = (0x6_1000_0000u64, 0x6_3000_0000u64, 4 * TILE);
        let mut a = D3dCard::new(warp(), |_, _| {}).unwrap();
        a.make_window(a_base, window).unwrap();
        let mut b = D3dCard::new(warp(), |_, _| {}).unwrap();
        b.make_window(b_base, window).unwrap();
        let bytes = vec![7u8; window as usize];
        let view = |g: u64| -> *const u8 { bytes[(g - a_base) as usize..].as_ptr() };
        let mut pool = Pool::new(a_base, window, 4);
        pool.map(0, &[0], View::Gpu, &view, &mut a);
        pool.arrived_span(0x100, 100, &view, &mut a);
        assert!(window_filled(a_base), "the older window's tile has card memory");
        assert!(!window_filled(b_base), "the newer window has none");
        assert!(!window_filled(a_base + TILE), "nor the older window's other tiles");
        pool.unmap(0, 1, View::Both, &mut a);
        assert!(!window_filled(a_base));
        mem::clear_outer_home(a_base as usize);
        mem::clear_outer_home(b_base as usize);
    }

    /// A window larger than a part (the software renderer's parts are 2 GiB: its resources hold
    /// 32 address bits) is parts that overlap by an eighth: a buffer across the first part's end
    /// has one home covering it (gfx's views stay one resource), and bytes of a tile in the
    /// overlap are the same card memory in both parts.
    #[test]
    fn window_parts_overlap_across_their_boundaries() {
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let (base, window) = (0x10_0000_0000u64, 5u64 << 30);
        card.make_window(base, window).unwrap();
        let w = card.window.as_ref().unwrap();
        assert!(w.parts.len() > 1, "{:?}", w.spans);
        let (stride, part) = (w.spans[1].0 * TILE, w.spans[0].1 * TILE);
        assert!(part > stride && w.spans.last().map(|(a, n)| (a + n) * TILE) == Some(window));
        // A 128 KiB buffer across part 0's stride: covered by part 0, which holds it whole.
        let at = base + stride - 64 * 1024;
        let h = mem::home_covering(at, 128 * 1024, mem::Access::Unknown).unwrap();
        assert_eq!((h.resource.as_raw(), h.offset), (w.parts[0].as_raw(), stride - 64 * 1024));
        assert!(h.contiguous >= 128 * 1024);
        // A tile in the overlap gets card memory once, mapped in both parts.
        let tile = (stride / TILE) as u32 + 1;
        assert_eq!(w.holding(tile).len(), 2);
        let mem_bytes: Vec<u8> = (0..TILE as usize).map(|i| (i % 253) as u8 | 1).collect();
        card.window_bytes(tile, 0, 0, TILE);
        drain_pages(&mut card, &mem_bytes);
        wait_idle(&mut card);
        let w = card.window.as_ref().unwrap();
        let both: Vec<Vec<u8>> = w.holding(tile).iter().map(|&(p, k)| (p.clone(), k)).collect::<Vec<_>>().into_iter().map(|(p, k)| read_part(&mut card, &p, k as u64 * TILE, 4096)).collect();
        assert_eq!(both[0], mem_bytes[..4096]);
        assert_eq!(both[1], mem_bytes[..4096]);
        mem::clear_outer_home(base as usize);
    }

    /// `len` bytes of window part `part` from byte `off`, read back.
    fn read_part(card: &mut D3dCard, part: &ID3D12Resource, off: u64, len: u64) -> Vec<u8> {
        let back = buffer(&card.device, D3D12_HEAP_TYPE_READBACK, len, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        // A list of its own: the part was a copy's destination in the open batch, and a buffer
        // stays in that state to the list's end (debug layer, error 538).
        card.flush().unwrap();
        let s = card.slot(OpenTouch::Unknown).unwrap();
        unsafe { s.list.CopyBufferRegion(&back, 0, part, off, len) };
        card.submit(s, back.clone(), true).unwrap();
        wait_idle(card);
        let mut p = std::ptr::null_mut();
        unsafe {
            back.Map(0, None, Some(&mut p)).unwrap();
            let v = std::slice::from_raw_parts(p.cast::<u8>(), len as usize).to_vec();
            back.Unmap(0, None);
            v
        }
    }

    /// `len` bytes of the window buffer from window offset `off`, read back.
    fn read_window(card: &mut D3dCard, off: u64, len: u64) -> Vec<u8> {
        let w = card.window.as_ref().unwrap();
        let (part, at) = w.holding((off / TILE) as u32)[0];
        let (part, part_off) = (part.clone(), at as u64 * TILE + off % TILE);
        let back = buffer(&card.device, D3D12_HEAP_TYPE_READBACK, len, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        card.flush().unwrap();
        let s = card.slot(OpenTouch::Unknown).unwrap();
        unsafe { s.list.CopyBufferRegion(&back, 0, &part, part_off, len) };
        card.submit(s, back.clone(), true).unwrap();
        wait_idle(card);
        let mut p = std::ptr::null_mut();
        unsafe {
            back.Map(0, None, Some(&mut p)).unwrap();
            let v = std::slice::from_raw_parts(p.cast::<u8>(), len as usize).to_vec();
            back.Unmap(0, None);
            v
        }
    }

    /// On the software renderer: the streaming window as one card buffer, mem's outer home of
    /// every window address. A tile with no bytes has no card memory and reads zeros; arrived
    /// bytes are copied once into their tile and read back at their window offset; a bound
    /// buffer range has no copy of its own; bytes that came while a tile was the processor's only
    /// reach the window when it enters the GPU view; a copy begun before an unmap is dropped;
    /// a clear of homes at the window's base keeps its home.
    #[test]
    fn the_window_is_one_card_buffer_filled_at_arrival() {
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut card = D3dCard::new(warp(), |_, _| {}).unwrap();
        let (base, window) = (0x7_9000_0000u64, 16 * TILE);
        card.make_window(base, window).unwrap();
        let mut pool = Pool::new(base, window, 16);
        let mut bytes = vec![0u8; window as usize];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8 | 1;
        }
        let view = |g: u64| -> *const u8 { bytes[(g - base) as usize..].as_ptr() };
        let home = mem::home(base + 100).unwrap();
        assert_eq!((home.resource.as_raw(), home.offset), (card.window.as_ref().unwrap().parts[0].as_raw(), 100), "the window's outer home");
        assert!(!window_filled(base), "no bytes, no card memory");
        // Tiles 0-3 in the GPU view; a bound range is answered by the window, no copy of its own.
        pool.map(0, &[0, 1, 2, 3], View::Gpu, &view, &mut card);
        let by_window = BUFFER_BY_WINDOW.get();
        pool.describe(1, base + 0x100, 5000, &view, &mut card);
        pool.arrived_span(0x100, 5000, &view, &mut card);
        assert!(BUFFER_BY_WINDOW.get() > by_window && card.copy_of(1).is_none() && card.take_queued().is_empty());
        drain_pages(&mut card, &bytes);
        assert!(window_filled(base) && !window_filled(base + 3 * TILE));
        assert!(read_window(&mut card, 0x100, 5000) == bytes[0x100..0x100 + 5000], "arrived bytes at their window offset");
        assert!(read_window(&mut card, 3 * TILE, 4096).iter().all(|&b| b == 0), "a tile with no bytes reads zeros");
        // (it is mapped to the window's tile of zeros, as every tile was at the window's creation)
        assert!(card.window.as_ref().unwrap().zeros.is_some() && WINDOW_ZEROED.get() >= 4, "tiles with no memory of their own are mapped to the tile of zeros");
        let w = card.window.as_ref().unwrap();
        assert_eq!((unsafe { w.zeros.as_ref().unwrap().GetDesc() }.SizeInBytes, w.zero_run), (ZERO_RUN as u64 * TILE, ZERO_RUN), "the zeros are a heap of a run, mapped in runs");
        // Bytes while tile 5 is the processor's only; the GPU view later gets them.
        pool.map(5, &[5], View::Cpu, &view, &mut card);
        pool.arrived_span(5 * TILE, TILE, &view, &mut card);
        assert!(card.page_queue.is_empty(), "not in the GPU view: nothing copied");
        pool.map(5, &[5], View::Gpu, &view, &mut card);
        drain_pages(&mut card, &bytes);
        assert!(read_window(&mut card, 5 * TILE, TILE) == bytes[5 * TILE as usize..6 * TILE as usize], "copied when it entered the GPU view");
        // A copy begun, then the tile leaves the GPU view: dropped at its finish; memory back.
        pool.arrived_span(2 * TILE, 4096, &view, &mut card);
        let (tile, gen, _, lo, hi) = card.take_page_queue()[0];
        let mut j = card.begin_page(tile, gen, lo, hi).unwrap();
        let stale = card.stale_jobs;
        pool.unmap(2, 1, View::Gpu, &mut card);
        j.fill(&bytes[2 * TILE as usize..][..4096]);
        card.finish_page(j);
        assert_eq!(card.stale_jobs, stale + 1);
        assert!(!window_filled(base + 2 * TILE));
        // A clear of homes at the window's base keeps its outer home (mem's clears are inner).
        mem::clear_home(base as usize, 4096);
        assert!(mem::home(base + 8).is_some_and(|h| h.offset == 8), "the window's home kept");
        pool.unmap(0, 16, View::Both, &mut card);
        drain_pages(&mut card, &bytes);
        mem::clear_outer_home(base as usize);
    }

    /// On the software renderer: a range's bytes reach a card buffer, which becomes its home;
    /// freeing clears the home. Read back through a copy to a read-back buffer.
    #[test]
    fn a_range_lands_on_the_card_and_becomes_its_home() {
        let device = crate::testdev::warp();
        static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut card = D3dCard::new(device.clone(), |_, v| WAITS.store(v, std::sync::atomic::Ordering::Relaxed)).unwrap();
        let bytes: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let va = 0x7_1234_0000u64;
        let view = |g: u64| -> *const u8 { bytes[(g - va) as usize..].as_ptr() };
        card.send(7, va, &bytes);
        assert!(card.copy_of(7).is_none(), "queued, not copied where it was sent");
        drain(&mut card, &view);
        let copy = card.copy_of(7).unwrap().clone();
        assert_eq!(WAITS.load(std::sync::atomic::Ordering::Relaxed), 0, "no queue of the game's waits for a buffer copy");
        assert!(mem::home(va + 100).is_none(), "not its home before its fence has passed");
        wait_idle(&mut card);
        card.settle();
        let home = mem::home(va + 100).unwrap();
        assert_eq!((home.resource.as_raw(), home.offset), (copy.as_raw(), 100), "its home once the fence has passed");

        // Read the card copy back.
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes.len() as u64, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        let s = card.slot(OpenTouch::Unknown).unwrap();
        unsafe {
            s.list.CopyBufferRegion(&back, 0, &copy, 0, bytes.len() as u64);
            s.list.Close().unwrap();
            card.value += 1;
            card.sub.push(crate::submit::Op::Run { list: s.list.cast::<ID3D12CommandList>().unwrap(), fence: card.fence.clone(), value: card.value, window_parts: Vec::new() });
        }
        let t = std::time::Instant::now();
        while !card.idle() {
            assert!(t.elapsed().as_secs() < 20);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            assert!(std::slice::from_raw_parts(p.cast::<u8>(), bytes.len()) == &bytes[..]);
            back.Unmap(0, None);
        }
        // A second send drops the old copy at once (the range is read where the game wrote it);
        // a job begun before a newer send is dropped at its finish; a free clears the home.
        card.send(7, va, &bytes[..1000]);
        assert!(card.copy_of(7).is_none() && mem::home(va).is_none());
        let (range, gpu, len, ticket) = card.take_queued()[0];
        let mut old = card.begin(range, gpu, len, ticket).unwrap();
        card.send(7, va, &bytes[..1000]);
        drain(&mut card, &view);
        let stale = card.stale_jobs;
        old.fill(&bytes[..1000]);
        card.finish(old);
        assert_eq!(card.stale_jobs, stale + 1, "a job begun before a newer send is dropped at its finish");
        assert_ne!(card.copy_of(7).unwrap().as_raw(), copy.as_raw());
        assert_eq!(card.on_card, 1000);
        // Two sends queued before either begins: only the later one is copied.
        card.send(7, va, &bytes[..1000]);
        card.send(7, va, &bytes[..1000]);
        drain(&mut card, &view);
        assert_eq!(card.stale_jobs, stale + 2, "the earlier of two queued sends begins nothing");
        assert!(card.copy_of(7).is_some());
        assert_eq!(card.on_card, 1000);
        card.free(7);
        assert!(card.copy_of(7).is_none());
        assert_eq!(card.on_card, 0);
        mem::clear_home(0, 0);
    }

    /// A streamed texture whose home in `mem` was cleared (e.g. an overlapping resource release
    /// or buffer placement) is NOT falsely answered as `Pre::Nothing` by `texture_premake` and
    /// re-registers its home in `mem` on the next `texture_with` call.
    #[test]
    fn rehomes_streamed_texture_after_mem_clear_home() {
        let device = crate::testdev::warp();
        let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
        let va = 0x7_5678_0000u64;
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 1u64;
        card.texture(va, &d, &mut |_, _| {
            let id = next;
            next += 1;
            id
        });
        assert!(matches!(card.texture_premake(va, &d), Pre::Nothing));
        assert!(card.known().has(va, &d, 0));

        // Simulate another home clearing `TEXTURE_BASES` at `va` and forgetting `Known`.
        mem::clear_home(va as usize, 0x10000);
        card.known().forget_range(va, va + 0x10000);
        assert!(!card.known().has(va, &d, 0));
        assert!(matches!(card.texture_premake(va, &d), Pre::Here), "cleared home must not short-circuit as Pre::Nothing");

        let before = REHOMED.get();
        card.texture(va, &d, &mut |_, _| 99);
        assert_eq!(REHOMED.get(), before + 1);
        let h = mem::home(va).expect("texture home restored");
        assert_eq!(unsafe { h.resource.GetDesc() }.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
        assert_eq!(h.offset, 0);
        assert!(card.known().has(va, &d, 0));

        // Now simulate a foreign crate (`gfx`) placing its own render target at `va`:
        // `stream` MUST NOT clobber the foreign texture home; instead it drops its stale entry.
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut foreign: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &rt_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut foreign,
            )
        }
        .unwrap();
        let foreign = foreign.unwrap();
        mem::set_home(va as usize, 0x10000, &foreign, 0);
        card.known().forget_range(va, va + 0x10000);
        let skipped = REHOME_SKIPPED_FOREIGN.get();
        card.texture(va, &d, &mut |_, _| 100);
        assert_eq!(REHOME_SKIPPED_FOREIGN.get(), skipped + 1, "must yield to foreign texture home");
        assert!(mem::has_texture_home(va, &foreign), "foreign texture home must remain intact");

        mem::clear_home(va as usize, 0x10000);
        card.drop_texture(va);
    }

    /// Fix 3A: `small_fits` rejects large 2D/3D textures before calling `GetResourceAllocationInfo`
    /// with 4 KiB alignment (preventing D3D12 warning 1380), while still allowing small <= 64 KiB
    /// textures to pack at 4 KiB alignment.
    #[test]
    fn small_fits_filters_large_textures_without_warning_1380() {
        let device = crate::testdev::warp();
        let mut card = D3dCard::new(device, |_, _| {}).unwrap();
        let d2 = |w: u64, h: u32, mips: u16, fmt: DXGI_FORMAT| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let d3 = |w: u64, h: u32, d: u16, fmt: DXGI_FORMAT| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: w,
            Height: h,
            DepthOrArraySize: d,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // Large shapes that previously spammed warning 1380 must be filtered before D3D12.
        assert!(!D3dCard::small_eligible(&d2(512, 512, 10, DXGI_FORMAT_BC1_UNORM)));
        assert!(!D3dCard::small_eligible(&d2(512, 512, 10, DXGI_FORMAT_BC7_UNORM)));
        assert!(!D3dCard::small_eligible(&d2(1024, 2048, 12, DXGI_FORMAT_BC6H_UF16)));
        assert!(!D3dCard::small_eligible(&d3(17, 17, 17, DXGI_FORMAT_R16G16B16A16_FLOAT)));
        assert!(!D3dCard::small_eligible(&d3(32, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM)));
        assert!(card.small_fits(&d2(512, 512, 10, DXGI_FORMAT_BC1_UNORM)).is_none());
        assert!(card.small_fits(&d3(17, 17, 17, DXGI_FORMAT_R16G16B16A16_FLOAT)).is_none());
        // Small textures still qualify and pack cleanly at 4 KiB alignment.
        assert!(D3D12_RESOURCE_DIMENSION_TEXTURE2D == d2(64, 64, 1, DXGI_FORMAT_BC1_UNORM).Dimension);
        assert!(D3D12_RESOURCE_DIMENSION_TEXTURE2D == d2(128, 128, 1, DXGI_FORMAT_BC7_UNORM).Dimension);
        assert!(D3dCard::small_eligible(&d2(64, 64, 1, DXGI_FORMAT_BC1_UNORM)));
        assert!(D3dCard::small_eligible(&d2(128, 128, 1, DXGI_FORMAT_BC7_UNORM)));
        assert!(card.small_fits(&d2(64, 64, 1, DXGI_FORMAT_BC1_UNORM)).is_some());
    }

    /// Reserved 2D textures must pass subresource-local `(X, Y, Z, Subresource)` coordinates to
    /// `UpdateTileMappings` (standard mips: `off % w, off / w, Subresource = sub`; packed mips:
    /// `X = off, Y = 0, Z = 0, Subresource = first_packed`). Verifies byte-for-byte GPU round-trip
    /// across fragmented multi-run mip 0 (`1 + 2 + 1` tiles wrapping across rows), standard mip 1,
    /// and the packed mip tail on both WARP and the hardware GPU when available.
    #[test]
    fn reserved_texture_tile_coords_round_trip() {
        // Pure coordinate checks.
        let c0 = D3dCard::tile_coord(0, false, 2, 2, 0);
        assert_eq!((c0.X, c0.Y, c0.Z, c0.Subresource), (0, 0, 0, 0));
        let c1 = D3dCard::tile_coord(0, false, 2, 2, 1);
        assert_eq!((c1.X, c1.Y, c1.Z, c1.Subresource), (1, 0, 0, 0));
        let c2 = D3dCard::tile_coord(0, false, 2, 2, 2);
        assert_eq!((c2.X, c2.Y, c2.Z, c2.Subresource), (0, 1, 0, 0));
        let c3 = D3dCard::tile_coord(0, false, 2, 2, 3);
        assert_eq!((c3.X, c3.Y, c3.Z, c3.Subresource), (1, 1, 0, 0));
        let cm1 = D3dCard::tile_coord(1, false, 1, 1, 0);
        assert_eq!((cm1.X, cm1.Y, cm1.Z, cm1.Subresource), (0, 0, 0, 1));
        let cp = D3dCard::tile_coord(2, true, 1, 1, 0);
        assert_eq!((cp.X, cp.Y, cp.Z, cp.Subresource), (0, 0, 0, 2));

        fn verify_on(label: &str, device: ID3D12Device) {
            let mut card = D3dCard::new(device.clone(), |_, _| {}).unwrap();
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 8,
                Format: DXGI_FORMAT_BC7_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }.unwrap();
            let res = res.unwrap();
            let mut tiling = vec![D3D12_SUBRESOURCE_TILING::default(); 8];
            let mut packed = D3D12_PACKED_MIP_INFO::default();
            let mut n_sub = 8u32;
            unsafe { device.GetResourceTiling(&res, None, Some(&mut packed), None, Some(&mut n_sub), 0, tiling.as_mut_ptr()) };
            eprintln!(
                "[{label}] 512x512 BC7 m=8: std_mips={} packed_mips={} packed_tiles={} m0={}x{} m1={}x{}",
                packed.NumStandardMips,
                packed.NumPackedMips,
                packed.NumTilesForPackedMips,
                tiling[0].WidthInTiles,
                tiling[0].HeightInTiles,
                tiling[1].WidthInTiles,
                tiling[1].HeightInTiles,
            );
            assert!(packed.NumStandardMips >= 2);
            let m0_w = tiling[0].WidthInTiles;
            let m0_h = tiling[0].HeightInTiles as u32;
            let m0_n = m0_w * m0_h;
            assert_eq!(m0_n, 4, "512x512 BC7 mip 0 is 2x2 = 4 tiles");

            // Allocate two separate tile heaps and split mip 0 across 3 fragmented runs (1 + 2 + 1)
            // so run 1 starts at (X=1, Y=0) and wraps onto (X=0, Y=1), and run 2 starts at (X=1, Y=1).
            let h0 = card.heap(4).unwrap();
            let h1 = card.heap(4).unwrap();
            card.tile_heaps.push(Some(h0));
            card.tile_heaps.push(Some(h1));
            let c0 = card.tile_heaps.len() - 2;
            let c1 = card.tile_heaps.len() - 1;
            let frag_m0: Vec<Run> = vec![(c0, 0, 1), (c1, 0, 2), (c0, 2, 1)];
            card.map_tiles(&res, 0, false, m0_w, m0_h, m0_n, Some(&frag_m0));

            let m1_w = tiling[1].WidthInTiles;
            let m1_h = tiling[1].HeightInTiles as u32;
            let m1_n = m1_w * m1_h;
            card.map_tiles(&res, 1, false, m1_w, m1_h, m1_n, Some(&[(c0, 3, m1_n as u64)]));

            if packed.NumPackedMips > 0 {
                let first_packed = packed.NumStandardMips as u32;
                let pn = packed.NumTilesForPackedMips;
                card.map_tiles(&res, first_packed, true, pn, 1, pn, Some(&[(c1, 2, pn as u64)]));
            } else {
                let m7_w = tiling[7].WidthInTiles;
                let m7_h = tiling[7].HeightInTiles as u32;
                let m7_n = m7_w * m7_h;
                card.map_tiles(&res, 7, false, m7_w, m7_h, m7_n, Some(&[(c1, 2, m7_n as u64)]));
            }

            // Upload distinct non-zero byte patterns into mip 0, mip 1, and tail mip 7.
            let check_subs = [0u32, 1u32, 7u32];
            let (fps, rows, total) = card.footprints(&desc, &check_subs);
            let up = card.upload_buffer(total, fps.clone(), rows.clone()).unwrap();
            let mut expected: Vec<Vec<u8>> = Vec::new();
            let all = unsafe { std::slice::from_raw_parts_mut(up.at, up.len) };
            let up_base = up.run.1 as usize;
            for (k, &sub) in check_subs.iter().enumerate() {
                let fp = &up.fps[k];
                let pitch = fp.Footprint.RowPitch as usize;
                let n_rows = rows[k] as usize;
                let row_bytes = ((fp.Footprint.Width.max(4) + 3) / 4 * 16) as usize;
                let mut exp = vec![0u8; row_bytes * n_rows];
                let off = fp.Offset as usize - up_base;
                for r in 0..n_rows {
                    let v = ((sub as usize * 53 + r * 7 + 0x21) & 0xff) as u8 | 1;
                    let row_dst = &mut all[off + r * pitch..off + r * pitch + row_bytes];
                    for x in 0..row_bytes {
                        let b = v ^ ((x & 0x1f) as u8);
                        row_dst[x] = b;
                        exp[r * row_bytes + x] = b;
                    }
                }
                expected.push(exp);
            }
            card.copy_levels(&res, &check_subs, up).unwrap();
            card.flush().unwrap();

            // Read back mip 0, mip 1, and tail mip 7 on the same copy queue and verify every row.
            let mut rb_buf: Option<ID3D12Resource> = None;
            let bd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &bd,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_buf,
                )
            }
            .unwrap();
            let rb_buf = rb_buf.unwrap();
            let slot = card.slot(OpenTouch::Unknown).unwrap();
            for (k, &sub) in check_subs.iter().enumerate() {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&rb_buf) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fps[k] },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&res) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                };
                unsafe { slot.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
            }
            card.submit(slot, rb_buf.clone(), false).unwrap();
            card.flush().unwrap();
            let wait_val = card.value;
            let ev = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.unwrap();
            unsafe {
                card.fence.SetEventOnCompletion(wait_val, ev).unwrap();
                windows::Win32::System::Threading::WaitForSingleObject(ev, 10_000);
                let _ = windows::Win32::Foundation::CloseHandle(ev);
            }
            let mut ptr = std::ptr::null_mut();
            unsafe { rb_buf.Map(0, None, Some(&mut ptr)) }.unwrap();
            for (k, &sub) in check_subs.iter().enumerate() {
                let fp = &fps[k];
                let pitch = fp.Footprint.RowPitch as usize;
                let n_rows = rows[k] as usize;
                let row_bytes = ((fp.Footprint.Width.max(4) + 3) / 4 * 16) as usize;
                let got = unsafe { std::slice::from_raw_parts((ptr as *const u8).add(fp.Offset as usize), (n_rows - 1) * pitch + row_bytes) };
                let mut mismatches = 0usize;
                for r in 0..n_rows {
                    for x in 0..row_bytes {
                        if got[r * pitch + x] != expected[k][r * row_bytes + x] {
                            mismatches += 1;
                        }
                    }
                }
                eprintln!("[{label}] sub {sub} ({}x{}, {n_rows} rows x {row_bytes} B): mismatches={mismatches}", fp.Footprint.Width, fp.Footprint.Height);
                assert_eq!(mismatches, 0, "[{label}] subresource {sub} readback mismatch");
            }
            unsafe { rb_buf.Unmap(0, None) };
        }

        verify_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                verify_on("HW-GPU", dev);
            }
        }
    }
}


#[cfg(test)]
mod fill_tests {
    use super::*;

    /// fill_report names each route with its times and bytes, and for an address stream never
    /// saw, the nearest one below.
    #[test]
    fn fill_report_names_routes_and_the_nearest_address_below() {
        let va = 0x7777_0000_0000u64;
        note_fill(va, MADE_POOL, 4096);
        note_fill(va, FILL_LEVELS, 1000);
        note_fill(va, FILL_LEVELS, 24);
        note_fill(va, XG_NO_TEXTURE, 0);
        let r = fill_report(va);
        assert!(r.contains("made from the game's description in the pool 1 times, 4096 bytes"), "{r}");
        assert!(r.contains("levels converted from the pool 2 times, 1024 bytes"), "{r}");
        assert!(r.contains("XG copies found no texture of ours"), "{r}");
        assert!(!r.contains("XG rows copied"), "{r}");
        assert!(fill_report(va + 0x100).contains("never made or filled by stream (nearest below: stream: texture 0x777700000000"));
    }

    /// Global Condvar settle waits until all queued window copies finish (`CopyBatchEnded::drop`)
    /// and wakes promptly without polling sleep overshoot.
    #[test]
    fn condvar_global_settle_wakes_promptly_on_copy_end() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // Baseline global counters in case an earlier D3dCard-only unit test drove
        // `window_bytes` + `take_page_queue` directly without `wire`'s `CopyBatchEnded` guard.
        let base_q = COPIES_QUEUED.load(std::sync::atomic::Ordering::SeqCst);
        COPIES_RECORDED.store(base_q, std::sync::atomic::Ordering::SeqCst);
        let base = 0x5555_0000_0000u64;
        let f = new_filled(base, 4 * crate::pool::TILE, 1);
        set_filled(f, 0, true);
        set_filled(f, 1, true);
        // Queue 2 window copies and release them from another thread via CopyBatchEnded.
        queued_change(f, 0, true);
        queued_change(f, 1, true);
        let ended = CopyBatchEnded::new([0u32, 1u32]);
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done2 = done.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            done2.store(true, std::sync::atomic::Ordering::Release);
            drop(ended);
        });
        let t0 = std::time::Instant::now();
        settle_window_copies();
        assert!(done.load(std::sync::atomic::Ordering::Acquire), "settle must wait until queued copies finish");
        assert!(t0.elapsed().as_millis() < 500, "settle must wake promptly via Condvar");
        h.join().unwrap();
    }

    /// Dropped reserved textures retire into `free_reserved` once their fence and card mark pass
    /// and are reused without calling `CreateReservedResource2` again.
    #[test]
    fn reserved_texture_pool_reuses_retired_shell() {
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        let va1 = 0x6666_0000_0000u64;
        let va2 = va1 + 0x0100_0000;
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut ids = 0u64;
        card.texture(va1, &d, &mut |_, _| { ids += 1; ids });
        assert!(card.textures[&va1].reserved);
        assert_eq!(card.tiling_cache.len(), 1, "first reserved texture caches GetResourceTiling result");
        card.drop_texture(va1);
        card.flush_hold_marks();
        assert_eq!(card.retire_reserved.len(), 1);
        // Advance copy fence past retire point and reclaim.
        card.value += 1;
        card.signal_after(&card.fence.clone(), card.value);
        let t = std::time::Instant::now();
        while unsafe { card.fence.GetCompletedValue() } < card.value {
            assert!(t.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        card.reclaim();
        assert_eq!(card.free_reserved_count, 1, "retired reserved shell returned to pool");
        assert!(matches!(card.texture_premake(va2, &d), Pre::Here), "pooled shape skips PreMake");
        let before = RESERVED_REUSED.get();
        card.texture(va2, &d, &mut |_, _| { ids += 1; ids });
        assert_eq!(RESERVED_REUSED.get(), before + 1, "second texture reused pooled reserved shell");
        assert_eq!(card.free_reserved_count, 0);
        assert_eq!(card.tiling_cache.len(), 1, "second texture reused cached GetResourceTiling entry");
        mem::clear_home(0, 0);
    }

    /// M2 (`compact_heaps`): evacuates the emptiest partly-used texture and window tile heaps into
    /// fuller ones on `stream`'s copy queue, preserving both settled bytes and an unsubmitted
    /// open-batch copy in flight (`!overtaken`), then releases the emptied 64 MiB heaps cleanly
    /// with 0 D3D12 debug-layer errors.
    #[test]
    fn compaction_preserves_texture_and_window_bytes_and_in_flight_copies() {
        use super::tests::{read_back, wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        let src_slice: &'static mut [u8] = Box::leak(vec![0u8; 6 << 20].into_boxed_slice());
        let pool_va = src_slice.as_ptr() as u64;

        // --- 1. Reserved textures across two partly-used heaps, with an open-batch rewrite in flight ---
        let d1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut ids = 0u64;
        // Put two real textures (32 live tiles) into heap 0 so heap 0 is fuller, and one real
        // texture `va` (16 live tiles) into heap 1 so heap 1 is emptier and chosen for evacuation.
        let va_keep0 = pool_va;
        let va_keep1 = pool_va + (2 << 20);
        let va = pool_va + (4 << 20);
        let r_keep0 = card.texture(va_keep0, &d1, &mut |_, _| { ids += 1; ids });
        let r_keep1 = card.texture(va_keep1, &d1, &mut |_, _| { ids += 1; ids });
        let ranges = card.texture(va, &d1, &mut |_, _| { ids += 1; ids });
        let tex_res = card.textures[&va].res.clone();
        let tex_desc = card.textures[&va].desc;

        let h0 = card.heap(TILE_CHUNK).unwrap();
        let h1 = card.heap(TILE_CHUNK).unwrap();
        card.add_heap(h0, TILE_CHUNK, false);
        card.add_heap(h1, TILE_CHUNK, false);

        src_slice.fill(0x33);
        for rs in [&r_keep0, &r_keep1] {
            let m0 = rs.iter().find(|&&(_, _, id)| card.tex_ranges[&id].subs.contains(&0)).copied().unwrap();
            card.send(m0.2, m0.0, &src_slice[..m0.1 as usize]);
        }
        for (rid, gpu, len, ticket) in card.take_queued() {
            let mut j = card.begin(rid, gpu, len, ticket).unwrap();
            j.fill(&src_slice[..len as usize]);
            card.finish(j);
        }
        // Temporarily exhaust heap 0's remaining tiles so `va`'s mip 0 lands in heap 1, then return them!
        let hold_rest0 = card.tiles.take_pieces(TILE_CHUNK - 32).unwrap();
        let r0 = ranges.iter().find(|&&(_, _, id)| card.tex_ranges[&id].subs.contains(&0)).copied().unwrap();
        card.send(r0.2, r0.0, &src_slice[..r0.1 as usize]);
        for (rid, gpu, len, ticket) in card.take_queued() {
            let mut j = card.begin(rid, gpu, len, ticket).unwrap();
            j.fill(&src_slice[..len as usize]);
            card.finish(j);
        }
        wait_idle(&mut card);
        assert_eq!(card.textures[&va].heaps[&0][0].0, 1, "mip 0 initially lives in heap 1");
        for &(c, s, k) in &hold_rest0 {
            card.tiles.give(c, s, k);
        }

        // Now record an in-flight update (pattern 0x77) into `card.open` WITHOUT flushing or waiting!
        src_slice.fill(0x77);
        card.send(r0.2, r0.0, &src_slice[..r0.1 as usize]);
        for (rid, gpu, len, ticket) in card.take_queued() {
            let mut j = card.begin(rid, gpu, len, ticket).unwrap();
            j.fill(&src_slice[..len as usize]);
            card.finish(j);
        }
        assert!(card.open_batch().is_some(), "rewrite to 0x77 is sitting in the open batch in flight");

        // --- 2. Window tiles across two partly-used window heaps, with an open-batch write in flight ---
        let win_base = 0x7777_0000_0000u64;
        card.make_window(win_base, 16 * crate::pool::TILE).unwrap();
        let wh0 = make_heap(&dev, TILE_CHUNK, WINDOW_HEAP).unwrap();
        let wh1 = make_heap(&dev, TILE_CHUNK, WINDOW_HEAP).unwrap();
        card.add_heap(wh0, TILE_CHUNK, true);
        card.add_heap(wh1, TILE_CHUNK, true);
        // Put two real window tiles (0 and 1) into window heap 0 so heap 0 is fuller (2 live > 1 live).
        card.window_bytes(0, 0, 0, crate::pool::TILE);
        card.window_bytes(1, 0, 0, crate::pool::TILE);
        for (tile, gen, _, lo, hi) in card.take_page_queue() {
            let mut j = card.begin_page(tile, gen, lo, hi).unwrap();
            j.fill(&vec![0x11u8; crate::pool::TILE as usize]);
            assert!(card.finish_page(j));
        }
        let win_rest0 = card.page_tiles.take_pieces(TILE_CHUNK - 2).unwrap();

        // Map window tile 3 into window heap 1, write 0x22, then leave an in-flight rewrite 0x99 in `card.open`!
        card.window_bytes(3, 0, 0, crate::pool::TILE);
        for (tile, gen, _, lo, hi) in card.take_page_queue() {
            let mut j = card.begin_page(tile, gen, lo, hi).unwrap();
            j.fill(&vec![0x22u8; crate::pool::TILE as usize]);
            assert!(card.finish_page(j));
        }
        wait_idle(&mut card);
        assert_eq!(card.window.as_ref().unwrap().runs[&3].0, 1, "window tile 3 initially lives in window heap 1");
        for &(c, s, k) in &win_rest0 {
            card.page_tiles.give(c, s, k);
        }

        // Leave an unsubmitted copy of 0x99 into window tile 3 in `card.open` right as compaction runs!
        card.window_bytes(3, 0, 0, crate::pool::TILE);
        for (tile, gen, _, lo, hi) in card.take_page_queue() {
            let mut j = card.begin_page(tile, gen, lo, hi).unwrap();
            j.fill(&vec![0x99u8; crate::pool::TILE as usize]);
            assert!(card.finish_page(j));
        }
        assert!(card.open_batch().is_some());

        // --- 3. Compact both texture heaps and window heaps while both 0x77 and 0x99 are in flight! ---
        let moved = card.compact_heaps(4, 3, 0);
        assert_eq!(moved, 16 + 1, "16 texture tiles + 1 window tile evacuated from heap 1 into heap 0");
        assert_eq!(card.textures[&va].heaps[&0][0].0, 0, "mip 0 moved into fuller heap 0");
        assert_eq!(card.window.as_ref().unwrap().runs[&3].0, 0, "window tile 3 moved into fuller window heap 0");

        wait_idle(&mut card);
        let freed = card.give_spares();
        assert_eq!(freed, 2 * TILE_CHUNK * crate::pool::TILE, "both evacuated 64 MiB heaps (texture + window) released");
        assert!(card.tile_heaps[1].is_none() && card.page_heaps[1].is_none());

        // Verify texture mip 0 holds the in-flight 0x77 bytes (not stale 0x33, not zeros).
        let got_tex = read_back(&mut card, &tex_res, &tex_desc, 1);
        assert!(got_tex[0].iter().all(|&b| b == 0x77), "texture mip 0 preserved in-flight 0x77 across compaction");

        // Verify window tile 3 holds the in-flight 0x99 bytes via GPU readback.
        let win_part = card.window.as_ref().unwrap().parts[0].clone();
        let rb = buffer(&dev, D3D12_HEAP_TYPE_READBACK, crate::pool::TILE, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
        {
            let s = card.slot(OpenTouch::Unknown).unwrap();
            unsafe { s.list.CopyBufferRegion(&rb, 0, &win_part, 3 * crate::pool::TILE, crate::pool::TILE) };
            let dummy_up = buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ).unwrap();
            card.submit(s, dummy_up, false).unwrap();
            card.flush().unwrap();
        }
        wait_idle(&mut card);
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        unsafe { rb.Map(0, None, Some(&mut p)) }.unwrap();
        let win_bytes = unsafe { std::slice::from_raw_parts(p as *const u8, crate::pool::TILE as usize) };
        assert!(win_bytes.iter().all(|&b| b == 0x99), "window tile 3 preserved in-flight 0x99 across compaction");
        unsafe { rb.Unmap(0, None) };

        mem::clear_outer_home(win_base as usize);
        mem::clear_home(0, 0);
    }

    /// Lazy on-demand zero-mapping (`ensure_window_zeroed` + `fence_tiles`), targeted open-batch
    /// flushing (`window_out` / `drop_texture` avoid flushing when `open` touches a different
    /// tile/resource, and DO flush when `open` touches the same one), and empty reserved texture
    /// drops skipping both flush and whole-NULL.
    #[test]
    fn lazy_zero_on_demand_and_targeted_open_flush() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        use crate::pool::TILE;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        static LAST_WAIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LAST_WAIT.store(0, std::sync::atomic::Ordering::SeqCst);
        let mut card = D3dCard::new(crate::testdev::warp(), |_, v| {
            LAST_WAIT.store(v, std::sync::atomic::Ordering::SeqCst);
        })
        .unwrap();
        let (base, window) = (0x7_a000_0000u64, 8 * TILE);
        card.make_window(base, window).unwrap();

        // 1. On-demand zero-mapping queues once for an unfilled tile, skips a second ask, and
        //    skips a tile that already has card memory.
        assert!(card.ensure_window_zeroed(base + 3 * TILE), "first ask queues zero map");
        assert!(!card.ensure_window_zeroed(base + 3 * TILE), "second ask is already zeroed");
        card.fence_tiles();
        assert!(LAST_WAIT.load(std::sync::atomic::Ordering::SeqCst) >= 1, "fence_tiles registered wait");

        // Give window tiles 0 and 1 card memory.
        card.window_bytes(0, 0, 0, TILE);
        card.window_bytes(1, 1, 0, TILE);
        assert!(!card.ensure_window_zeroed(base), "filled tile 0 is not zero-mapped");

        // Record a copy into window tile 0 into `card.open` (stays open since batched < BATCH).
        let (tile, gen, _, lo, hi) = card.take_page_queue()[0];
        assert_eq!(tile, 0);
        let mut j = card.begin_page(tile, gen, lo, hi).unwrap();
        j.fill(&vec![0x55u8; TILE as usize]);
        assert!(card.finish_page(j));
        assert!(card.open.is_some(), "open copy batch holds tile 0 copy");

        // 2. Unmapping an UNRELATED window tile (1) must NOT flush `card.open`.
        let avoided_before = OPEN_FLUSH_AVOIDED.get();
        card.window_out(1);
        assert!(card.open.is_some(), "window_out(1) did not flush open batch touching only tile 0");
        assert!(OPEN_FLUSH_AVOIDED.get() > avoided_before);

        // 3. Dropping an EMPTY reserved texture (0 tiles mapped) must skip flush & whole-NULL.
        let tex_va = 0x7_b000_0000u64;
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 0u64;
        let ranges = card.texture(tex_va, &td, &mut |_, _| {
            next += 1;
            next
        });
        assert!(!ranges.is_empty() && card.textures[&tex_va].reserved);
        let empty_before = DROP_EMPTY_SKIPPED.get();
        card.drop_texture(tex_va);
        assert!(card.open.is_some(), "dropping 0-tile reserved texture left open batch intact");
        assert!(DROP_EMPTY_SKIPPED.get() > empty_before);

        // 4. Unmapping window tile 0 (which IS in `card.open`) MUST flush `card.open` first!
        card.window_out(0);
        assert!(card.open.is_none(), "window_out(0) flushed open batch touching tile 0");

        wait_idle(&mut card);
        mem::clear_outer_home(base as usize);
    }

    /// Off-lock COM dropper drains retired heaps/slots cleanly off `wire_lock`, `reclaim()` no
    /// longer triggers periodic compaction inline, two-phase `plan_periodic_compact` +
    /// `run_periodic_compact` pre-creates scratch shells off-lock with zero inline shell creation,
    /// and `give_spares_with_drops` backs off for 500 ms after an empty compaction pass.
    #[test]
    fn off_lock_dropper_and_flusher_periodic_compact() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        use crate::pool::TILE;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = false;
        card.placed_ok = false;

        // 1. Off-lock dropper: send a resource and drain; pending returns to 0 and counter advances.
        let drops_before = COM_DROPS_QUEUED.get();
        let tmp = buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, 4096, D3D12_RESOURCE_STATE_GENERIC_READ).unwrap();
        card.dropper.send_one(tmp.into());
        card.dropper.drain();
        assert_eq!(card.dropper.pending(), 0, "dropper drained all queued COM objects");
        assert!(COM_DROPS_QUEUED.get() >= drops_before + 1);

        // 2. Set up 7 partly-used texture heaps: heaps 0..5 each hold a 512x512 RGBA8 texture
        //    (16 tiles live), and heap 6 holds a 256x256 RGBA8 texture (4 tiles live). Add each
        //    heap right before populating it so `reclaim()` never frees unused empty spares.
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let td_full = D3D12_RESOURCE_DESC1 { Width: 512, Height: 512, ..td };
        let mut next = 0u64;
        let mut fillers = Vec::new();
        for idx in 0..6u64 {
            let h = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
            card.add_heap(h, TILE_CHUNK, false);
            let va_h = 0x7_c100_0000u64 + (idx << 24);
            let ranges_h = card.texture(va_h, &td_full, &mut |_, _| {
                next += 1;
                next
            });
            let r = ranges_h[0];
            let src_h = vec![0x55u8; r.1 as usize];
            card.send(r.2, r.0, &src_h);
            for (rid, gpu, len, ticket) in card.take_queued() {
                let mut j = card.begin(rid, gpu, len, ticket).unwrap();
                j.fill(&src_h);
                card.finish(j);
            }
            assert_eq!(card.textures[&va_h].heaps[&0][0].0, idx as usize, "texture landed in heap {idx}");
            fillers.push(card.tiles.take_pieces(TILE_CHUNK - 16).unwrap());
        }
        // Place the 256x256 (4-tile) target texture into heap 6.
        let h6 = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
        card.add_heap(h6, TILE_CHUNK, false);
        let va = 0x7_c000_0000u64;
        let ranges = card.texture(va, &td, &mut |_, _| {
            next += 1;
            next
        });
        let r0 = ranges[0];
        let src = vec![0x42u8; r0.1 as usize];
        card.send(r0.2, r0.0, &src);
        for (rid, gpu, len, ticket) in card.take_queued() {
            let mut j = card.begin(rid, gpu, len, ticket).unwrap();
            j.fill(&src);
            card.finish(j);
        }
        card.flush().unwrap();
        wait_idle(&mut card);
        assert_eq!(card.textures[&va].heaps[&0][0].0, 6, "target texture landed in heap 6");
        for run_vec in fillers {
            for (c, s, k) in run_vec {
                card.tiles.give(c, s, k);
            }
        }
        // Verify `reclaim()` does NOT trigger compaction even when sparse!
        let passes_before = COMPACT_PASSES.get();
        card.reclaim();
        assert_eq!(COMPACT_PASSES.get(), passes_before, "reclaim() must not run periodic compaction inline");

        // 3. Two-phase periodic compaction: plan under lock, create 1 destination shell off-lock
        //    (copying directly from live `t.res -> dst`), run bounded micro-slice pass.
        let plan = card.plan_periodic_compact_inner().expect("sparse heaps trigger periodic compact plan");
        assert_eq!(plan.shells.len(), 1, "plan requested exactly 1 destination scratch shell for the 1 subresource");
        let (do_tex, do_win) = (plan.do_tex, plan.do_win);
        let premade_shells: Vec<_> = plan.shells.into_iter().map(|d| (d, make_reserved(&plan.device, &d).unwrap())).collect();
        let premade_buf = plan.need_win_buf.then(|| make_compact_buf(&plan.device).unwrap());

        let premade_before = COMPACT_SHELLS_PREMADE.get();
        let inline_before = COMPACT_SHELLS_INLINE.get();
        let moved = card.run_periodic_compact(premade_shells, premade_buf, do_tex, do_win);
        assert_eq!(moved, 4, "evacuated 4 tiles from heap 6 into fuller heap 0");
        assert_eq!(card.textures[&va].heaps[&0][0].0, 0, "texture moved into heap 0");
        assert_eq!(COMPACT_SHELLS_PREMADE.get(), premade_before + 1, "counted 1 premade destination shell");
        assert_eq!(COMPACT_SHELLS_INLINE.get(), inline_before, "zero inline scratch shells created under lock");
        // Cooldown prevents an immediate second periodic plan within the adaptive cooldown window.
        assert!(card.plan_periodic_compact_inner().is_none(), "cooldown holds back immediate re-plan");

        // 4. `give_spares_inner(true)` backoff when compaction moves 0 tiles: set up fresh card
        //    with nothing compactable and verify `last_empty_compact` is set.
        let mut card2 = D3dCard::new(dev, |_, _| {}).unwrap();
        let _ = card2.give_spares_inner(true);
        assert!(card2.last_empty_compact.is_some(), "empty compaction sets 500 ms backoff timestamp");

        wait_idle(&mut card);
        let _ = TILE;
        mem::clear_home(0, 0);
    }

    /// Verifies the full three-queue copy architecture (`q_sync`, `q_tex`, `q_unmap`) and
    /// `TexPacer` backpressure on both WARP and the local RX 9070 XT GPU with D3D12 Debug Layer:
    /// - `finish_levels` runs on `q_tex` and registers `tex_fence` ONLY once flushed (0 Stage A).
    /// - Cross-queue transitions `q_tex` -> `q_unmap` (`free_levels`) -> `q_tex` -> `q_sync`
    ///   (`begin_wrote`/`finish_whole`) -> `q_tex` -> `q_unmap` (`drop_texture`) preserve exact
    ///   texel data with zero D3D12 Error 1047 or other debug-layer errors.
    /// - `TexPacer::wait_for_headroom` bounds in-flight batches and never deadlocks even without
    ///   `wire`'s background flusher thread.
    #[test]
    fn tex_queue_unmap_queue_and_pacer_cross_queue_round_trip() {
        use crate::card::tests::{read_back, wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());

        static SEEN_WAITS: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());
        fn record_wait(f: &ID3D12Fence, v: u64) {
            SEEN_WAITS.lock().unwrap().push((f.as_raw() as usize, v));
        }

        fn run_on(label: &str, dev: ID3D12Device) {
            SEEN_WAITS.lock().unwrap().clear();
            let mut card = D3dCard::new(dev, record_wait).unwrap();
            card.small_ok = false;
            card.placed_ok = false;
            assert!(card.tex.is_some(), "[{label}] q_tex enabled by default");
            assert!(card.unmap.is_some(), "[{label}] q_unmap enabled by default");
            let sync_ptr = card.fence.as_raw() as usize;
            let tex_ptr = card.tex.as_ref().unwrap().fence.as_raw() as usize;
            assert_ne!(sync_ptr, tex_ptr);

            let va = 0x7_d000_0000u64;
            let td = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let mut next = 0u64;
            let ranges = card.texture(va, &td, &mut |_, _| {
                next += 1;
                next
            });
            let (gpu, len, rid) = ranges[0];
            let res = card.textures[&va].res.clone();
            let desc = card.textures[&va].desc;

            // 1) Stream mip 0 on q_tex (0x33): wait must NOT fire until flush_tex().
            let src1 = vec![0x33u8; len as usize];
            card.send(rid, gpu, &src1);
            for (r, g, l, tk) in card.take_queued() {
                let mut j = card.begin(r, g, l, tk).unwrap();
                j.fill(&src1);
                card.finish(j);
            }
            assert!(SEEN_WAITS.lock().unwrap().is_empty(), "[{label}] q_tex wait must not register before flush_tex");
            assert!(card.open.is_none(), "[{label}] finish_levels stayed off q_sync");
            assert!(card.tex.as_ref().unwrap().open.is_some(), "[{label}] finish_levels opened q_tex batch");
            card.flush_tex().unwrap();
            let waits = SEEN_WAITS.lock().unwrap().clone();
            assert_eq!(waits.len(), 1, "[{label}] flush_tex registered 1 tex_fence wait");
            assert_eq!(waits[0].0, tex_ptr, "[{label}] wait is on tex_fence, not sync_fence");

            // 2) Immediately evict mip 0 via free_levels (routes to q_unmap with Op::WaitComplete on tex_fence).
            card.free(rid);
            assert!(card.textures[&va].last_unmap_val >= 1, "[{label}] free_levels recorded q_unmap watermark");

            // 3) Immediately re-stream mip 0 on q_tex (0x77): must wait for q_unmap before remapping!
            let src2 = vec![0x77u8; len as usize];
            card.send(rid, gpu, &src2);
            for (r, g, l, tk) in card.take_queued() {
                let mut j = card.begin(r, g, l, tk).unwrap();
                j.fill(&src2);
                card.finish(j);
            }
            card.flush_tex().unwrap();

            // 4) CPU-write the SAME streamed texture via begin_wrote + finish_whole (on q_sync, 0xBB):
            //    must wait for q_tex before writing on q_sync!
            let cpu_buf: &'static mut [u8] = Box::leak(vec![0xBBu8; len as usize].into_boxed_slice());
            let d0 = D3D12_RESOURCE_DESC {
                Dimension: td.Dimension,
                Width: td.Width,
                Height: td.Height,
                DepthOrArraySize: td.DepthOrArraySize,
                MipLevels: td.MipLevels,
                Format: td.Format,
                SampleDesc: td.SampleDesc,
                Layout: td.Layout,
                ..Default::default()
            };
            let (mut whole_job, _, _) = card.begin_wrote(va, cpu_buf.as_ptr() as u64, &res, &d0).unwrap();
            whole_job.fill(cpu_buf);
            assert!(card.finish_whole(whole_job));
            card.flush_sync().unwrap();
            assert!(card.textures[&va].last_sync_val >= 1, "[{label}] finish_whole recorded q_sync watermark");

            // 5) Stream mip 0 one more time on q_tex (0xEE): must wait for q_sync, and readback must be 0xEE.
            let src3 = vec![0xEEu8; len as usize];
            card.send(rid, gpu, &src3);
            for (r, g, l, tk) in card.take_queued() {
                let mut j = card.begin(r, g, l, tk).unwrap();
                j.fill(&src3);
                card.finish(j);
            }
            let got = read_back(&mut card, &res, &desc, 1);
            assert!(got[0].iter().all(|&b| b == 0xEE), "[{label}] final readback mismatch: got {:#x}", got[0][0]);

            // 6) TexPacer backpressure: push 4 bursts on q_tex and invoke wait_for_headroom with
            //    no background flusher thread -> must never deadlock and leaves in_flight bounded.
            let pacer = card.tex_pacer().unwrap();
            for iter in 0..4u8 {
                let data = vec![0x10 + iter; len as usize];
                card.send(rid, gpu, &data);
                for (r, g, l, tk) in card.take_queued() {
                    let mut j = card.begin(r, g, l, tk).unwrap();
                    j.fill(&data);
                    card.finish(j);
                }
                card.flush_tex().unwrap();
                let flushed = std::cell::RefCell::new(&mut card);
                pacer.wait_for_headroom(|| {
                    let _ = flushed.borrow_mut().flush_tex();
                });
                assert!(pacer.in_flight_count() <= TEX_MAX_IN_FLIGHT_BATCHES, "[{label}] in_flight exceeded cap");
            }

            // 7) Drop texture -> q_unmap whole-NULL -> wait_idle -> reclaim -> Drop checks 0 debug errors.
            card.drop_texture(va);
            wait_idle(&mut card);
            card.reclaim();
            mem::clear_home(0, 0);
            eprintln!("[{label}] three-queue (sync/tex/unmap) + TexPacer round-trip OK, 0 debug errors");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// Bounded background compaction (`run_periodic_compact` / `run_over_budget_compact`) must
    /// skip items whose scratch shells are missing from `free_reserved` instead of calling
    /// `CreateReservedResource2` inline under `wire_lock`.
    #[test]
    fn bounded_compaction_skips_pool_miss_without_inline_create() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = false;
        card.placed_ok = false;

        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let td_full = D3D12_RESOURCE_DESC1 { Width: 512, Height: 512, ..td };
        let mut next = 0u64;
        let mut fillers = Vec::new();
        for idx in 0..2u64 {
            let h = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
            card.add_heap(h, TILE_CHUNK, false);
            let va_h = 0x7_e100_0000u64 + (idx << 24);
            let rs = card.texture(va_h, if idx == 0 { &td_full } else { &td }, &mut |_, _| {
                next += 1;
                next
            });
            let r = rs[0];
            let src = vec![0x21u8; r.1 as usize];
            card.send(r.2, r.0, &src);
            for (rid, gpu, len, tk) in card.take_queued() {
                let mut j = card.begin(rid, gpu, len, tk).unwrap();
                j.fill(&src);
                card.finish(j);
            }
            if idx == 0 {
                fillers.push(card.tiles.take_pieces(TILE_CHUNK - 16).unwrap());
            }
        }
        wait_idle(&mut card);
        for run_vec in fillers {
            for (c, s, k) in run_vec {
                card.tiles.give(c, s, k);
            }
        }
        // Pass NO premade shells to `run_over_budget_compact` with an empty `free_reserved` pool.
        let inline_before = COMPACT_SHELLS_INLINE.get();
        let skipped_before = COMPACT_SHELLS_SKIPPED.get();
        let moved = card.run_over_budget_compact(Vec::new(), None);
        assert_eq!(moved, 0, "skipped item when pool lacked scratch shells");
        assert_eq!(COMPACT_SHELLS_INLINE.get(), inline_before, "zero inline CreateReservedResource2 under wire_lock");
        assert!(COMPACT_SHELLS_SKIPPED.get() > skipped_before, "counted pool-miss skip");
        mem::clear_home(0, 0);
    }

    /// Verifies:
    /// 1) `texture_with` immediately notes newly created textures in `Known` (skipping a second `wire_lock`).
    /// 2) `small_fits` caches `GetResourceAllocationInfo` per shape, and low `small_tiles` requests
    ///    off-lock pre-allocation via `small_heap_wanted` / `add_small_heap`.
    /// 3) `slot_tex` only invokes `reclaim()` when opening a new batch, not on every copy in an open batch.
    #[test]
    fn known_note_small_heap_prealloc_and_slot_tex_reclaim_once_per_batch() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        let va = 0x7_e200_0000u64;
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 1u64;
        card.texture(va, &d, &mut |_, _| {
            let id = next;
            next += 1;
            id
        });
        assert!(card.known().has(va, &d, 0), "newly created texture must immediately hit Known");

        // Verify small_fits cache + small_heap_wanted / add_small_heap.
        let small_desc = card_desc(&d);
        let units = card.small_fits(&small_desc);
        assert!(card.small_fits_cache.contains_key(&(small_desc.Dimension.0, reserved_key(&small_desc))), "small_fits populated cache");
        assert_eq!(card.small_fits(&small_desc), units, "cached small_fits matches");
        if card.small_heaps.is_empty() {
            let h = make_heap(&dev, SMALL_CHUNK / 16, TEXTURE_TILES).unwrap();
            card.add_small_heap(h, SMALL_CHUNK / 16);
        }
        assert!(card.small_heap_wanted().is_none(), "full small heap does not request another");
        let drain = card.small_tiles.take(SMALL_CHUNK / 2 + 16, 1).unwrap();
        assert!(card.small_heap_wanted().is_some(), "small_tiles below half requests off-lock heap");
        let (sdev, tiles) = card.small_heap_wanted().unwrap();
        let h2 = make_heap(&sdev, tiles, TEXTURE_TILES).unwrap();
        card.add_small_heap(h2, tiles);
        assert!(card.small_heap_wanted().is_none(), "after add_small_heap small_tiles is above low water");
        card.small_tiles.give(drain.0, drain.1, SMALL_CHUNK / 2 + 16);

        // Verify slot_tex skips reclaim() while appending to an already-open batch, and runs it on a new batch.
        if card.tex.is_some() {
            let s1 = card.slot_tex(OpenTouch::Unknown).unwrap();
            card.tex.as_mut().unwrap().open = Some(s1);
            // Push a synthetic already-completed upload entry (`fence val 0 <= completed 0`) into retire_uploads.
            card.retire_uploads.push_back((0, (0, 0, 0)));
            let s2 = card.slot_tex(OpenTouch::Unknown).unwrap();
            assert_eq!(card.retire_uploads.len(), 1, "slot_tex must NOT call reclaim() when batch is already open");
            card.tex.as_mut().unwrap().open = Some(s2);
            card.flush_tex().unwrap();
            // Now opening a fresh batch calls reclaim() once.
            let _s3 = card.slot_tex(OpenTouch::Unknown).unwrap();
            assert_eq!(card.retire_uploads.len(), 0, "slot_tex calls reclaim() when opening a new batch");
            card.tex.as_mut().unwrap().open = Some(_s3);
            card.flush_tex().unwrap();
        }
        mem::clear_home(0, 0);
    }

    /// Regression tests for Audit Bugs B & C:
    /// 1) `small_fits_cache` distinguishes 2D vs 3D descriptors with identical `(W, H, Depth, Mips, Format)`.
    /// 2) `note_known_if_homed` immediately forgets `(va)` if its `mem` home was cleared concurrently.
    #[test]
    fn small_fits_cache_distinguishes_dimension_and_known_double_check() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 16,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let d3 = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..base };
        assert_eq!(reserved_key(&base), reserved_key(&d3), "same ReservedKey, different Dimension");
        let _ = card.small_fits(&base);
        let _ = card.small_fits(&d3);
        assert!(card.small_fits_cache.contains_key(&(base.Dimension.0, reserved_key(&base))));
        assert!(card.small_fits_cache.contains_key(&(d3.Dimension.0, reserved_key(&d3))));
        assert_eq!(card.small_fits_cache.len(), 2, "2D array and 3D volume must occupy distinct cache entries");

        // Bug C: `note_known_if_homed` keeps entry when homed, forgets entry if unhomed.
        let va = 0x7_e210_0000u64;
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 1u64;
        card.texture(va, &td, &mut |_, _| {
            let id = next;
            next += 1;
            id
        });
        let res = card.textures[&va].res.clone();
        assert!(card.known().has(va, &td, 0));
        // Simulate concurrent clear_home without on_homes_changed having run after note.
        mem::clear_home(va as usize, 1);
        card.known.forget(va);
        card.note_known_if_homed(va, &td, 0, &res);
        assert!(!card.known().has(va, &td, 0), "note_known_if_homed must not leave stale entry when mem home is gone");
        mem::clear_home(0, 0);
    }

    /// Regression test for Audit Bug A: an open `q_tex` batch sets `TEX_BATCH_OPEN` without
    /// registering a premature fence wait, and `flush_tex()` clears `TEX_BATCH_OPEN` and
    /// registers the exact `(tex_fence, val)` wait after `Op::Run`.
    #[test]
    fn flush_tex_clears_open_flag_and_defers_wait_until_flush() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        fn record_wait(_: &ID3D12Fence, val: u64) {
            WAITS.store(val, std::sync::atomic::Ordering::Release);
        }
        WAITS.store(0, std::sync::atomic::Ordering::Release);
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, record_wait).unwrap();
        if card.tex.is_none() {
            return;
        }
        card.small_ok = false;
        let va = 0x7_e220_0000u64;
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 1u64;
        let ranges = card.texture(va, &td, &mut |_, _| {
            let id = next;
            next += 1;
            id
        });
        let (gpu, len, rid) = ranges[0];
        let src = vec![0x33u8; len as usize];
        card.send(rid, gpu, &src);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&src);
            card.finish(j);
        }
        assert!(TEX_BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire), "open q_tex batch must set TEX_BATCH_OPEN");
        assert_eq!(WAITS.load(std::sync::atomic::Ordering::Acquire), 0, "unflushed q_tex batch must not register premature wait");
        card.flush_tex().unwrap();
        assert!(!TEX_BATCH_OPEN.load(std::sync::atomic::Ordering::Acquire), "flush_tex must clear TEX_BATCH_OPEN");
        assert!(WAITS.load(std::sync::atomic::Ordering::Acquire) > 0, "flush_tex must register wait after Op::Run");
        wait_idle(&mut card);
        mem::clear_home(0, 0);
    }

    /// Deterministic 0-VRAM reserved-shell pre-warmer:
    /// - One-off shapes (`seen == 1`) are never pre-warmed.
    /// - Repeated shapes (`seen >= 2`) ramp smoothly and satisfy `prev_target <= new_target / 2`.
    /// - Pre-warmed shells satisfy `texture_premake` -> `Pre::Here` and reuse via `free_reserved`
    ///   without calling `CreateReservedResource2` on the game thread.
    /// - Refused shapes (`failed`) are never retried; round-1 allocation spreads across empty shapes.
    #[test]
    fn shell_prewarm_ramps_reuses_respects_failed_and_spreads_batch() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // Verify tier hysteresis invariant mathematically.
        let tiers = [0usize, 2, 4, 12, 32, 64, 128, 256, 512];
        for w in tiers.windows(2) {
            assert!(w[0] <= w[1] / 2, "tier step {} -> {} must trip <= target/2 hysteresis", w[0], w[1]);
        }
        assert_eq!(prewarm_target(1), 0);
        assert_eq!(prewarm_target(2), 2);
        assert_eq!(prewarm_target(4), 4);
        assert_eq!(prewarm_target(16), 12);
        assert_eq!(prewarm_target(48), 32);
        assert_eq!(prewarm_target(64), 32);
        assert_eq!(prewarm_target(100), 64);
        assert_eq!(prewarm_target(256), 64);
        assert_eq!(prewarm_target(300), 128);
        assert_eq!(prewarm_target(800), 256);
        assert_eq!(prewarm_target(1024), 256);
        assert_eq!(prewarm_target(2000), 512);
        assert_eq!(prewarm_target(4238), 512);

        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = false;
        card.placed_ok = false;
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let desc = card_desc(&td);
        let key = reserved_key(&desc);
        let mut next = 1u64;
        // 1st sight (`seen == 1`): not pre-warmed.
        card.texture(0x7_e230_0000, &td, &mut |_, _| { next += 1; next });
        assert!(card.plan_shell_prewarm(PREWARM_BATCH).is_none(), "one-off shape must not be prewarmed");

        // 2nd sight (`seen == 2`): target becomes 2.
        card.texture(0x7_e231_0000, &td, &mut |_, _| { next += 1; next });
        let (pdev, items, has_more) = card.plan_shell_prewarm(PREWARM_BATCH).expect("seen==2 requests 2 shells");
        assert!(!has_more);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].0, key);
        assert_eq!(items[0].2, 2);

        // Mint off-lock and deposit.
        let minted: Vec<_> = (0..items[0].2).map(|_| (key, make_reserved(&pdev, &items[0].1).unwrap())).collect();
        card.add_prewarmed_shells(minted, Vec::new());
        assert_eq!(card.free_reserved_count, 2);
        assert!(card.plan_shell_prewarm(PREWARM_BATCH).is_none(), "full warm bucket needs no refill");

        // 3rd sight must hit `Pre::Here` (no PreMake::make on game thread) and reuse from pool.
        assert!(matches!(card.texture_premake(0x7_e232_0000, &td), Pre::Here), "prewarmed shape must return Pre::Here");
        let reused_before = RESERVED_REUSED.get();
        let created_before = RESERVED_CREATED.get();
        card.texture(0x7_e232_0000, &td, &mut |_, _| { next += 1; next });
        assert_eq!(RESERVED_REUSED.get(), reused_before + 1, "reused prewarmed shell");
        assert_eq!(RESERVED_CREATED.get(), created_before, "no inline CreateReservedResource2");
        assert_eq!(card.free_reserved_count, 1);

        // Refill plan asks for the 1 consumed shell; marking shape failed stops all retries.
        let (_, refill, _) = card.plan_shell_prewarm(PREWARM_BATCH).expect("refill after pop");
        assert_eq!(refill[0].2, 1);
        card.add_prewarmed_shells(Vec::new(), vec![key]);
        assert!(card.plan_shell_prewarm(PREWARM_BATCH).is_none(), "failed shape must not be retried");

        // Round-1 fairness: 4 empty hot shapes sharing a PREWARM_BATCH=16 pass each get 4 shells.
        card.reserved_seen.clear();
        card.free_reserved.clear();
        card.free_reserved_count = 0;
        for i in 0..4u32 {
            let mut d = desc;
            d.Width = 256 * (i as u64 + 1);
            card.reserved_seen.insert(reserved_key(&d), ReservedDemand { desc: d, seen: 256 + i, seed_target: 0, failed: false });
        }
        let (_, batch, has_more) = card.plan_shell_prewarm(PREWARM_BATCH).expect("4 empty shapes");
        assert!(has_more, "4x32 deficit exceeds batch of 16");
        assert_eq!(batch.len(), 4, "all 4 empty shapes receive shells in first batch");
        for (_, _, count) in batch {
            assert_eq!(count, 4, "round-1 spreads 4 shells to each empty shape");
        }
        mem::clear_home(0, 0);
    }

    /// Multi-job `plan_with_budget` accounts for cumulative tile demand across jobs in a batch so
    /// aggregate demand exceeding `free_now` requests an off-lock heap rather than hitting an
    /// inline `CreateHeap` under `wire_lock` during `finish`.
    #[test]
    fn plan_with_budget_tracks_cumulative_tile_demand() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = false;

        // Add one heap and drain it down to 6 free tiles. Each 512x512 RGBA8 mip-0 texture needs
        // 16 tiles (or 4 tiles for 256x256 RGBA8 = 256 KiB -> 4 tiles). Two 256x256 RGBA8 textures
        // need 4 + 4 = 8 tiles: each fits in 6 individually, but together they exceed 6!
        let h = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
        card.add_heap(h, TILE_CHUNK, false);
        let held = card.tiles.take_pieces(TILE_CHUNK - 6).unwrap();
        assert_eq!(card.tiles_free_now(), 6);

        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut next = 1u64;
        let r1 = card.texture(0x7_e240_0000, &td, &mut |_, _| { next += 1; next })[0];
        let r2 = card.texture(0x7_e241_0000, &td, &mut |_, _| { next += 1; next })[0];
        let src = vec![0x44u8; r1.1 as usize];
        card.send(r1.2, r1.0, &src);
        card.send(r2.2, r2.0, &src);
        let queued = card.take_queued();
        assert_eq!(queued.len(), 2);

        let mut budget = card.tiles_free_now();
        let mut plans = Vec::new();
        for (rid, gpu, len, tk) in queued {
            plans.push(card.plan_with_budget(rid, gpu, len, tk, &mut budget).unwrap());
        }
        // Build jobs off-lock (2nd plan must allocate the extra heap off-lock), then finish both
        // under lock and assert zero inline `CreateHeap`s occurred.
        let jobs: Vec<_> = plans.into_iter().map(|p| {
            let mut j = p.make().unwrap();
            j.fill(&src);
            j
        }).collect();
        let inline_before = card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed);
        for j in jobs {
            card.finish(j);
        }
        assert_eq!(card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed), inline_before, "cumulative budget planning must avoid inline CreateHeap");
        wait_idle(&mut card);
        for (c, s, k) in held {
            card.tiles.give(c, s, k);
        }
        mem::clear_home(0, 0);
    }

    /// Pass 4: Non-reserved streamed textures (2D arrays/cubemaps and 3D volumes) are placed at
    /// 64 KiB alignment in shared `placed_heaps` via `CreatePlacedResource2` (zero
    /// `CreateCommittedResource3`, zero inline `CreateHeap`), execute copy uploads cleanly under
    /// the D3D12 Debug Layer on both WARP and HW GPU, retire their runs back to `placed_tiles`,
    /// and request proactive off-lock heaps via `placed_heap_wanted`.
    #[test]
    fn placed_64k_textures_preheap_roundtrip_and_retire() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());

        fn run_on(label: &str, dev: ID3D12Device) {
            let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
            card.small_ok = true;
            card.placed_ok = true;

            let cube = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 6,
                MipLevels: 1,
                Format: DXGI_FORMAT_BC7_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let vol = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                Width: 17,
                Height: 17,
                DepthOrArraySize: 17,
                MipLevels: 1,
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };

            let va_cube = 0x7_e250_0000u64;
            let va_vol = 0x7_e260_0000u64;
            let inline_before = card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed);
            let committed_before = COMMITTED_PREMADE.get();
            let placed_before = PLACED_MADE.get();

            // 1) Empty `placed_heaps` returns `Pre::Heap` (off-lock 64 MiB heap), not `Pre::Make`.
            let pre_heap = match card.texture_premake(va_cube, &cube) {
                Pre::Heap(h) => h,
                _ => panic!("[{label}] empty placed_heaps must return Pre::Heap for 2D array"),
            };
            let (h, tiles, is_placed) = pre_heap.make().expect("PreHeap::make succeeded");
            assert!(is_placed, "[{label}] expected placed heap kind");
            card.add_placed_heap(h, tiles);

            // 2) Now `texture_premake` returns `Pre::Make` (off-lock CreatePlacedResource2) for
            // both cube and 3D volume, and an unused/raced premade returns its heap run cleanly.
            let pm_cube = match card.texture_premake(va_cube, &cube) {
                Pre::Make(m) => m,
                _ => panic!("[{label}] cube must hit Pre::Make (off-lock Placed64k)"),
            };
            let pm_race = match card.texture_premake(va_cube, &cube) {
                Pre::Make(m) => m,
                _ => panic!("[{label}] racing cube must hit Pre::Make"),
            };
            let pm_vol = match card.texture_premake(va_vol, &vol) {
                Pre::Make(m) => m,
                _ => panic!("[{label}] 3D vol must hit Pre::Make (off-lock Placed64k)"),
            };
            let made_cube = pm_cube.make();
            let made_race = pm_race.make();
            let made_vol = pm_vol.make();

            let mut next = 1u64;
            let ranges = card.texture_with(va_cube, &cube, &mut |_, _| { next += 1; next }, made_cube);
            // Passing the raced premade for the already-installed texture must free its reserved run.
            card.texture_with(va_cube, &cube, &mut |_, _| { next += 1; next }, made_race);
            card.texture_with(va_vol, &vol, &mut |_, _| { next += 1; next }, made_vol);
            assert!(card.textures[&va_cube].placed.is_some(), "[{label}] cube placed in shared heap");
            assert!(card.textures[&va_vol].placed.is_some(), "[{label}] 3D vol placed in shared heap");
            assert_eq!(PLACED_MADE.get(), placed_before + 3, "[{label}] counted 3 off-lock placed textures (incl. raced)");
            assert_eq!(COMMITTED_PREMADE.get(), committed_before, "[{label}] zero CreateCommittedResource3");
            assert_eq!(card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed), inline_before, "[{label}] zero inline CreateHeap");

            // 3) Upload bytes into the placed cubemap slice 0 and flush cleanly.
            let (gpu, len, rid) = ranges[0];
            let src = vec![0x55u8; len as usize];
            card.send(rid, gpu, &src);
            for (r, g, l, tk) in card.take_queued() {
                let mut j = card.begin(r, g, l, tk).unwrap();
                j.fill(&src);
                card.finish(j);
            }
            wait_idle(&mut card);

            // 4) Drop both placed textures -> retire_placed -> reclaim returns all tiles.
            let used_before = card.placed_tiles.held() - card.placed_tiles.free_now();
            assert!(used_before > 0);
            card.drop_texture(va_cube);
            card.drop_texture(va_vol);
            card.flush_hold_marks();
            assert_eq!(card.retire_placed.len(), 2, "[{label}] both placed runs queued for retire");
            wait_idle(&mut card);
            card.reclaim();
            assert!(card.retire_placed.is_empty(), "[{label}] retired placed runs returned");
            assert_eq!(card.placed_tiles.free_now(), card.placed_tiles.held(), "[{label}] all placed tiles freed");

            // 5) Proactive `placed_heap_wanted` triggers below half a chunk.
            assert!(card.placed_heap_wanted().is_none(), "[{label}] full placed heap needs no ahead heap");
            let drain = card.placed_tiles.take(TILE_CHUNK / 2 + 1, 1).unwrap();
            let (pdev, ptiles) = card.placed_heap_wanted().expect("below half requests ahead placed heap");
            let h2 = make_heap(&pdev, ptiles, TEXTURE_TILES).unwrap();
            card.add_placed_heap(h2, ptiles);
            assert!(card.placed_heap_wanted().is_none(), "[{label}] above low water after add_placed_heap");
            card.placed_tiles.give(drain.0, drain.1, TILE_CHUNK / 2 + 1);
            mem::clear_home(0, 0);
            eprintln!("[{label}] placed 64K array+3D round-trip OK");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// Pass 4: Both `small()` (via `Pre::Heap`) and `convert_batch` `finish` (via
    /// `tile_heap_needed_for`) allocate needed 64 MiB heaps off `wire_lock`, resulting in zero
    /// inline `CreateHeap` calls under `wire_lock`.
    #[test]
    fn small_preheap_and_finish_tile_heap_offlock_avoid_inline_create() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = true;

        // 1) Small texture with empty `small_heaps` returns `Pre::Heap(placed=false)`.
        let small_d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let va_s = 0x7_e270_0000u64;
        let inline_before = card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed);
        let pre_heap = match card.texture_premake(va_s, &small_d) {
            Pre::Heap(h) => h,
            _ => panic!("empty small_heaps must return Pre::Heap"),
        };
        let (h, tiles, is_placed) = pre_heap.make().unwrap();
        assert!(!is_placed, "expected small heap kind");
        card.add_small_heap(h, tiles);
        let pm_s = match card.texture_premake(va_s, &small_d) {
            Pre::Make(m) => m,
            _ => panic!("small texture with free heap must return Pre::Make (off-lock SmallPlaced)"),
        };
        let pm_s_race = match card.texture_premake(va_s, &small_d) {
            Pre::Make(m) => m,
            _ => panic!("racing small texture must return Pre::Make"),
        };
        let made_s = pm_s.make();
        let made_s_race = pm_s_race.make();
        let mut next = 1u64;
        card.texture_with(va_s, &small_d, &mut |_, _| { next += 1; next }, made_s);
        let free_before_race = card.small_tiles.free_now();
        card.texture_with(va_s, &small_d, &mut |_, _| { next += 1; next }, made_s_race);
        assert!(card.small_tiles.free_now() > free_before_race, "raced SmallPlaced premade returned its 4 KiB units");
        assert!(card.textures[&va_s].small.is_some());
        assert_eq!(card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed), inline_before, "small Pre::Heap avoided inline CreateHeap");

        // 2) `tile_heap_needed_for` catches post-plan tile exhaustion before `finish(job)`.
        card.small_ok = false;
        card.placed_ok = false;
        let h_tile = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
        card.add_heap(h_tile, TILE_CHUNK, false);
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let va_r = 0x7_e280_0000u64;
        let (gpu, len, rid) = card.texture(va_r, &td, &mut |_, _| { next += 1; next })[0];
        let src = vec![0x77u8; len as usize];
        card.send(rid, gpu, &src);
        let (r, g, l, tk) = card.take_queued()[0];
        // Plan while plenty of tiles are free (so `job.heap` is None).
        let plan = card.plan(r, g, l, tk).unwrap();
        let mut job = plan.make().unwrap();
        job.fill(&src);
        // Simulate concurrent worker draining `self.tiles` down to 1 tile before `finish`.
        let drained = card.tiles.take_pieces(TILE_CHUNK - 1).unwrap();
        assert_eq!(card.tiles_free_now(), 1);
        let (hdev, need_tiles) = card.tile_heap_needed_for(&job).expect("tile_heap_needed_for detects shortage");
        let h_extra = make_heap(&hdev, need_tiles, TEXTURE_TILES).unwrap();
        card.add_heap(h_extra, need_tiles, false);
        assert!(card.tile_heap_needed_for(&job).is_none(), "shortage cleared after add_heap");
        let inline_before_fin = card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed);
        card.finish(job);
        assert_eq!(card.heaps_inline.load(std::sync::atomic::Ordering::Relaxed), inline_before_fin, "finish ran with 0 inline CreateHeap");
        wait_idle(&mut card);
        for (c, s, k) in drained {
            card.tiles.give(c, s, k);
        }
        mem::clear_home(0, 0);
    }

    /// Pass 5 regression tests (WARP + RX 9070 XT D3D12 Debug Layer):
    /// 1) `PreHeap::recheck_needed` returns `None` once another thread installs a heap (single-flight).
    /// 2) `plan_no_heap` never allocates a tile heap inside `Plan::make`.
    /// 3) `plan_texture_mapped` / `plan_mapped_frame` defer staging allocation completely off-lock
    ///    into `WholePlan::make()`, and `finish_whole` runs cross-queue `Op::QueueWait` cleanly.
    /// 4) Staging idle grace shrinks huge bursts (8 -> 2) immediately, keeps chunk #2 warm within
    ///    the grace window (preventing create/destroy thrash), and shrinks 2 -> 1 after expiry.
    #[test]
    fn single_flight_recheck_offlock_whole_plan_and_staging_grace() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());

        fn run_on(label: &str, dev: ID3D12Device) {
            let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
            card.small_ok = true;
            card.placed_ok = true;

            // 1) PreHeap::recheck_needed single-flight check.
            let cube = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 6,
                MipLevels: 1,
                Format: DXGI_FORMAT_BC7_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let pre_h = match card.texture_premake(0x7_e300_0000, &cube) {
                Pre::Heap(h) => h,
                _ => panic!("[{label}] expected Pre::Heap when placed_heaps is empty"),
            };
            assert!(pre_h.recheck_needed(&card).is_some(), "[{label}] still needed before install");
            let (pdev, ptiles) = pre_h.recheck_needed(&card).unwrap();
            let h = make_heap(&pdev, ptiles, TEXTURE_TILES).unwrap();
            card.add_placed_heap(h, ptiles);
            assert!(pre_h.recheck_needed(&card).is_none(), "[{label}] recheck sees heap installed by peer");

            // 2) plan_no_heap attaches no heap to Plan::make.
            card.small_ok = false;
            let td = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let mut next = 1u64;
            let va_r = 0x7_e310_0000u64;
            let (gpu, len, rid) = card.texture(va_r, &td, &mut |_, _| { next += 1; next })[0];
            let src = vec![0x31u8; len as usize];
            card.send(rid, gpu, &src);
            let (r, g, l, tk) = card.take_queued()[0];
            let plan = card.plan_no_heap(r, g, l, tk).unwrap();
            let job = plan.make().unwrap();
            assert!(matches!(job.what, What::Levels { heap: None, .. }), "[{label}] plan_no_heap carries no heap");
            drop(job);
            card.reclaim();

            // 3) plan_texture_mapped does NOT allocate staging under lock; WholePlan::make() does
            //    off-lock, and finish_whole executes cleanly with Op::QueueWait after q_tex.
            let mut card2 = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
            let va_m = 0x7_e320_0000u64;
            let md = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let res_m = card2.committed(&D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..md }).unwrap();
            let cpu_buf = vec![0x66u8; 64 * 64 * 4];
            let wp = card2.plan_texture_mapped(va_m, cpu_buf.as_ptr() as u64, &res_m, &md).expect("plan_texture_mapped");
            assert_eq!(card2.staging.lock().unwrap().chunks.len(), 0, "[{label}] zero staging allocated under lock");
            let (mut wjob, _, _) = wp.make().expect("WholePlan::make off-lock");
            assert_eq!(card2.staging.lock().unwrap().chunks.len(), 1, "[{label}] staging allocated off-lock");
            wjob.fill(&cpu_buf);
            assert!(card2.finish_whole(wjob), "[{label}] finish_whole succeeded");
            wait_idle(&mut card2);

            // 4) Staging idle grace shrinks 8 -> 2 immediately, holds 2 during grace, shrinks 2 -> 1 after.
            let mut card3 = D3dCard::new(dev, |_, _| {}).unwrap();
            for _ in 0..64 {
                let mut up = card3.upload_buffer(8 << 20, Vec::new(), Vec::new()).unwrap();
                up.submitted();
                card3.retire_run(false, up.run);
            }
            assert!(card3.staging.lock().unwrap().uploads.chunk_counts().0 >= 8);
            card3.value += 1;
            card3.signal_after(&card3.fence.clone(), card3.value);
            wait_idle(&mut card3);
            card3.reclaim();
            assert_eq!(card3.staging.lock().unwrap().uploads.chunk_counts().0, 2, "[{label}] burst shrinks immediately to 2 warm chunks");
            // Second reclaim within grace window keeps chunk #2 warm.
            let mut up = card3.upload_buffer(4096, Vec::new(), Vec::new()).unwrap();
            up.submitted();
            card3.retire_run(false, up.run);
            card3.value += 1;
            card3.signal_after(&card3.fence.clone(), card3.value);
            wait_idle(&mut card3);
            card3.reclaim();
            assert_eq!(card3.staging.lock().unwrap().uploads.chunk_counts().0, 2, "[{label}] chunk #2 held warm during grace");
            // Once grace expires, shrinks back down to 1 chunk.
            card3.staging_idle_grace = std::time::Duration::ZERO;
            let mut up2 = card3.upload_buffer(4096, Vec::new(), Vec::new()).unwrap();
            up2.submitted();
            card3.retire_run(false, up2.run);
            card3.value += 1;
            card3.signal_after(&card3.fence.clone(), card3.value);
            wait_idle(&mut card3);
            card3.reclaim();
            assert_eq!(card3.staging.lock().unwrap().uploads.chunk_counts().0, 1, "[{label}] shrinks to 1 after grace expires");

            mem::clear_home(0, 0);
            eprintln!("[{label}] Pass 5 single-flight + WholePlan off-lock + staging grace OK");
        }

        run_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                run_on("HW-GPU", dev);
            }
        }
    }

    /// Pass 6: verify lock-free `window_range_all_filled` across single-word, cross-64-tile-word,
    /// full-64-tile-word, unmapped, and past-window spans without acquiring `wire_lock`.
    #[test]
    fn window_range_all_filled_handles_multiword_spans_unmaps_and_past_window() {
        let base = 0x9_8000_0000u64;
        let tiles = 132u64;
        let size = tiles * crate::pool::TILE;
        let f = new_filled(base, size, tiles.div_ceil(64) as usize);

        assert!(!window_range_all_filled(base - crate::pool::TILE, crate::pool::TILE), "before window");
        assert!(window_range_all_filled(base, 0), "zero-length inside window");
        assert!(!window_range_all_filled(base, crate::pool::TILE), "unfilled tile 0");

        // Fill tiles 60..130 (spans words 0, 1, and 2 including the entire middle 64-tile word 1).
        for t in 60..130u32 {
            set_filled(f, t, true);
        }
        assert!(window_range_all_filled(base + 60 * crate::pool::TILE + 128, 70 * crate::pool::TILE - 256), "cross-word filled span");
        assert!(window_range_all_filled(base + 64 * crate::pool::TILE, 64 * crate::pool::TILE), "exact full 64-tile word");
        assert!(!window_range_all_filled(base + 59 * crate::pool::TILE, 2 * crate::pool::TILE), "leading unfilled tile");
        assert!(!window_range_all_filled(base + 129 * crate::pool::TILE, 2 * crate::pool::TILE), "trailing unfilled tile");
        assert!(!window_range_all_filled(base + 128 * crate::pool::TILE, 8 * crate::pool::TILE), "past end of window falls back");

        // Unmapping an interior tile immediately invalidates the lock-free check.
        set_filled(f, 95, false);
        assert!(!window_range_all_filled(base + 60 * crate::pool::TILE, 70 * crate::pool::TILE), "interior unmap detected");
        assert!(window_range_all_filled(base + 60 * crate::pool::TILE, 35 * crate::pool::TILE), "sub-range before unmap still filled");
        assert!(window_range_all_filled(base + 96 * crate::pool::TILE, 34 * crate::pool::TILE), "sub-range after unmap still filled");
    }

    #[test]
    fn small_2d_textures_within_tile_cap_use_placed_heaps_with_zero_utm() {
        let mut card = D3dCard::new(crate::testdev::warp(), |_, _| {}).unwrap();
        card.placed_ok = true;
        let mut ids = 0u64;
        // Single-mip 512x512 BC1 (128 KiB = 2 tiles <= 8-tile single-mip cap) -> placed in `placed_heaps`, 0 tile heaps!
        let va_single_mip = 0x7100_0000_0000u64;
        let d_single_mip = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        card.texture(va_single_mip, &d_single_mip, &mut |_, _| { ids += 1; ids });
        assert!(!card.textures[&va_single_mip].reserved, "single-mip 128 KiB 2D texture placed instead of reserved");
        assert!(card.textures[&va_single_mip].placed.is_some(), "allocated in placed_heaps");
        assert!(card.tile_heaps.is_empty(), "zero reserved tile heaps allocated");

        // Multi-mip 512x512 BC1 (3 mips = 3 tiles <= 8-tile cap when headroom allows) -> placed in
        // `placed_heaps` WITH `MostDetailedMip` gating preserved so phantom upper mips aren't copied!
        let va_multi_mip = 0x7150_0000_0000u64;
        let d_multi_mip = D3D12_RESOURCE_DESC1 { MipLevels: 3, ..d_single_mip };
        let gated_ranges = card.texture_with_mip(va_multi_mip, &d_multi_mip, 1, &mut |_, _| { ids += 1; ids }, None);
        assert!(!card.textures[&va_multi_mip].reserved, "multi-mip 3-tile 2D texture placed in placed_heaps");
        assert!(card.textures[&va_multi_mip].placed.is_some());
        assert_eq!(card.textures[&va_multi_mip].min_mip_seen, 1, "MostDetailedMip=1 gates mip 0 on placed 2D");
        assert_eq!(gated_ranges.len(), 2, "only mips 1..3 registered initially");
        let unlocked = card.texture_with_mip(va_multi_mip, &d_multi_mip, 0, &mut |_, _| { ids += 1; ids }, None);
        assert_eq!(unlocked.len(), 1, "finer view lazily unlocks mip 0 on placed 2D");
        assert_eq!(card.textures[&va_multi_mip].min_mip_seen, 0);

        // 1024x1024 RGBA8 (4 MiB = 64 tiles > cap) -> stays reserved.
        let va_big_2d = 0x7200_0000_0000u64;
        let d_big_2d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        card.texture(va_big_2d, &d_big_2d, &mut |_, _| { ids += 1; ids });
        assert!(card.textures[&va_big_2d].reserved, "4 MiB 2D texture stays reserved");
        assert!(card.textures[&va_big_2d].placed.is_none());

        // Dropping the placed 2D texture retires its placed run cleanly without any UpdateTileMappings.
        card.drop_texture(va_single_mip);
        card.flush_hold_marks();
        assert_eq!(card.retire_placed.len(), 1);
        mem::clear_home(0, 0);
    }

    /// Deferred `q_unmap` buffering must:
    /// 1) Keep NULL unmaps buffered across `flush_tiles()` without prematurely flushing an open `q_tex` batch.
    /// 2) Let `flush_unmap_signal()` flush any open `q_tex` batch, wait once, and hand subresource + whole NULLs
    ///    together so `prune_superseded` collapses them cleanly.
    /// 3) Flush `q_unmap` on-demand when a texture is re-streamed before the periodic unmap timer fires.
    #[test]
    fn deferred_unmap_batches_across_flush_tiles_and_orders_cross_queue_reuse() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        let mut ids = 0u64;

        // Large 2D reserved texture (> 4-tile cap): 1024x1024 RGBA8, 2 mips.
        let va = 0x7300_0000_0000u64;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 2,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let ranges = card.texture(va, &desc, &mut |_, _| { ids += 1; ids });
        assert!(card.textures[&va].reserved, "1024x1024 RGBA8 stays reserved");
        assert!(ranges.len() >= 2, "two distinct mip ranges");

        // Stream both mip 0 and mip 1 on q_tex and leave q_tex's batch open.
        let (gpu0, len0, rid0) = ranges[0];
        let payload0 = vec![0x5Au8; len0 as usize];
        card.send(rid0, gpu0, &payload0);
        let (gpu1, len1, rid1) = ranges[1];
        let payload1 = vec![0xA5u8; len1 as usize];
        card.send(rid1, gpu1, &payload1);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).expect("begin job");
            j.fill(if r == rid0 { &payload0 } else { &payload1 });
            card.finish(j);
        }
        assert!(card.tex.as_ref().unwrap().open.is_some(), "q_tex batch stays open");

        // Free mip 0: must NOT prematurely flush q_tex's open batch and must keep op in u.tile_buf across flush_tiles().
        card.free(rid0);
        assert!(card.tex.as_ref().unwrap().open.is_some(), "free_levels did not prematurely split open q_tex batch");
        card.flush_tiles();
        assert_eq!(card.unmap.as_ref().unwrap().tile_buf.len(), 1, "flush_tiles preserved buffered q_unmap op");
        assert!(card.unmap.as_ref().unwrap().pending_tex >= 1, "deferred q_tex watermark recorded");

        // Drop texture while mip 1 is still mapped: whole-resource NULL joins the same u.tile_buf batch!
        card.drop_texture(va);
        assert_eq!(card.unmap.as_ref().unwrap().tile_buf.len(), 2, "subresource NULL + whole NULL buffered together");

        // Flushing unmap signal flushes q_tex, orders cross-queue completion, and drains both ops in one batch.
        card.flush_unmap_signal();
        assert!(card.unmap.as_ref().unwrap().tile_buf.is_empty());
        assert_eq!(card.unmap.as_ref().unwrap().pending_tex, 0);
        assert!(card.tex.as_ref().unwrap().open.is_none(), "flush_unmap_signal flushed dependent open q_tex batch");

        wait_idle(&mut card);
        mem::clear_home(0, 0);
    }

    /// Step 3A: Unmapping a streamed texture's base tile from the GPU view evicts `placed_2d`,
    /// `small_4k`, `empty` (never-arrived), and `reserved` textures cleanly, purges their ranges
    /// from `Pool`, preserves textures undergoing mip down-res (mip 0 unmapped while base stays
    /// mapped), handles reverse-order unmaps (base unmapped first, then mip 0), and never drops
    /// a neighboring texture whose base tile is still mapped even if the evicted texture's
    /// unmapped upper mips spanned across the neighbor's base VA.
    /// With the card's headroom under the rule's line, a multi-mip 2D texture is still placed
    /// where a heap already held has a free run for it, and makes no heap; not once the free
    /// tiles would fall under the line a heap is made ahead at, and not over the budget.
    #[test]
    fn a_2d_texture_short_of_headroom_is_placed_in_a_free_run_of_a_held_heap() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        card.small_ok = true;
        card.placed_ok = true;
        *OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let base = 0x7_e000_0000u64;
        let mut next_id = 0u64;
        // 512x512 BC1 with its whole chain: under 512 KiB, more than one level.
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let gib = 1u64 << 30;
        // Plenty of headroom: placed, and the first heap is made.
        TEST_CARD_INFO.with(|c| c.set(Some(Some((4 * gib, 16 * gib)))));
        let va0 = base;
        card.texture(va0, &desc, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va0].placed.is_some(), "placed with headroom");
        let heaps = card.placed_heaps.len();
        let (made, reused) = (PLACED_2D_MADE.get(), PLACED_2D_REUSED.get());
        // 1 GiB of headroom, under the 1.2 GiB line: the rule says no, the held heap has room.
        TEST_CARD_INFO.with(|c| c.set(Some(Some((15 * gib, 16 * gib)))));
        assert_eq!(placed_2d_max_tiles(desc.MipLevels), 0, "the headroom rule turns it down");
        let d0: D3D12_RESOURCE_DESC = card.textures[&va0].desc;
        assert!(matches!(card.small_2d_placed_fit(&d0), Some((_, true))), "a free run of the held heap takes it");
        let va1 = base + 0x10_0000;
        card.texture(va1, &desc, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va1].placed.is_some(), "placed short of headroom");
        assert_eq!(card.placed_heaps.len(), heaps, "no heap made for it");
        assert_eq!((PLACED_2D_MADE.get(), PLACED_2D_REUSED.get()), (made + 1, reused + 1));
        // Over the budget: not placed.
        *OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        assert!(card.small_2d_placed_fit(&d0).is_none(), "not while over the budget");
        *OVER_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // The free tiles at the line a heap is made ahead at: the texture would take them under it.
        let spare = card.placed_tiles.free_now() - TILE_CHUNK / 2;
        let held = card.placed_tiles.take(spare, 1).expect("the rest of the heap above the line");
        assert!(card.small_2d_placed_fit(&d0).is_none(), "not under the line a heap is made ahead at");
        card.placed_tiles.give(held.0, held.1, spare);
        assert!(card.small_2d_placed_fit(&d0).is_some());
        TEST_CARD_INFO.with(|c| c.set(None));
    }

    #[test]
    fn unmap_evicts_dead_streamed_textures_and_preserves_downres_and_packed_neighbors() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        use crate::pool::{Pool, View, TILE};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        card.small_ok = true;
        card.placed_ok = true;

        let base = 0x7_f000_0000u64;
        let n_tiles = 48usize;
        let mem_bytes = vec![0x44u8; n_tiles * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem_bytes[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, n_tiles as u64 * TILE, n_tiles as u32);
        pool.map(0, &(0..n_tiles as u32).collect::<Vec<_>>(), View::Gpu, &view, &mut card);
        let mut next_id = 0u64;

        // 1. Single-mip placed_2d texture at tile 0 (512x512 BC1 = 128 KiB = 2 tiles), filled.
        let va_p2d = base;
        let d_p2d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let r_p2d = card.texture(va_p2d, &d_p2d, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va_p2d].placed.is_some());
        for &(g, l, id) in &r_p2d {
            pool.describe(id, g, l, &view, &mut card);
        }
        pool.arrived_span(0, 2 * TILE, &view, &mut card);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&mem_bytes[(g - base) as usize..][..l as usize]);
            card.finish(j);
        }

        // 2. Empty (never-arrived) placed_2d texture at tile 4.
        let va_empty = base + 4 * TILE;
        let r_empty = card.texture(va_empty, &d_p2d, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va_empty].placed.is_some());
        for &(g, l, id) in &r_empty {
            pool.describe(id, g, l, &view, &mut card);
        }

        // 3. Small 4 KiB texture at tile 8 (64x64 BC7 = 4 KiB).
        let va_small = base + 8 * TILE;
        let d_small = D3D12_RESOURCE_DESC1 {
            Width: 64,
            Height: 64,
            Format: DXGI_FORMAT_BC7_UNORM,
            ..d_p2d
        };
        let r_small = card.texture(va_small, &d_small, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va_small].small.is_some());
        for &(g, l, id) in &r_small {
            pool.describe(id, g, l, &view, &mut card);
        }
        pool.arrived_span(8 * TILE, TILE, &view, &mut card);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&mem_bytes[(g - base) as usize..][..l as usize]);
            card.finish(j);
        }

        // 4. Multi-mip reserved texture at tile 12 (1024x1024 BC7 = 11 mips, spans > 16 tiles)
        //    plus a neighboring small texture rooted at tile 13 (inside T4's nominal span!).
        let va_res = base + 12 * TILE;
        let d_res = D3D12_RESOURCE_DESC1 {
            Width: 1024,
            Height: 1024,
            MipLevels: 11,
            Format: DXGI_FORMAT_BC7_UNORM,
            ..d_p2d
        };
        let r_res = card.texture(va_res, &d_res, &mut |_, _| { next_id += 1; next_id });
        assert!(card.textures[&va_res].reserved);
        for &(g, l, id) in &r_res {
            pool.describe(id, g, l, &view, &mut card);
        }
        let va_neighbor = base + 13 * TILE;
        let r_nbr = card.texture(va_neighbor, &d_small, &mut |_, _| { next_id += 1; next_id });
        for &(g, l, id) in &r_nbr {
            pool.describe(id, g, l, &view, &mut card);
        }
        // Only T4's mip tail (tile 12) and mip 0 (top tile of T4) arrive, plus neighbor at tile 13.
        let mip0 = r_res.iter().find(|&&(_, _, id)| card.tex_ranges[&id].subs.contains(&0)).copied().unwrap();
        let tail = r_res.iter().find(|&&(_, _, id)| card.tex_ranges[&id].subs.iter().any(|&s| s >= 6)).copied().unwrap();
        pool.arrived_span(tail.0 - base, tail.1, &view, &mut card);
        pool.arrived_span(mip0.0 - base, mip0.1, &view, &mut card);
        pool.arrived_span(13 * TILE, TILE, &view, &mut card);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&mem_bytes[(g - base) as usize..][..l as usize]);
            card.finish(j);
        }

        // Unmap placed_2d (tile 0), empty placed_2d (tile 4), and small_4k (tile 8): ALL 3 evicted!
        pool.unmap(0, 2, View::Both, &mut card);
        pool.unmap(4, 2, View::Both, &mut card);
        pool.unmap(8, 1, View::Both, &mut card);
        assert!(!card.textures.contains_key(&va_p2d), "filled placed_2d evicted on unmap");
        assert!(!card.textures.contains_key(&va_empty), "empty placed_2d evicted on unmap");
        assert!(!card.textures.contains_key(&va_small), "small_4k evicted on unmap");
        wait_idle(&mut card);
        card.reclaim();
        assert_eq!(card.placed_tiles.free_units(), card.placed_tiles.total(), "all placed_2d runs reclaimed");

        // Mip down-res on T4: unmapping mip 0's tiles while base tile 12 stays mapped MUST keep T4!
        let mip0_first_tile = ((mip0.0 - base) / TILE) as u32;
        let mip0_n_tiles = ((mip0.0 + mip0.1 - base).div_ceil(TILE) as u32) - mip0_first_tile;
        assert!(mip0_first_tile > 13);
        pool.unmap(mip0_first_tile, mip0_n_tiles, View::Gpu, &mut card);
        assert!(card.textures.contains_key(&va_res), "mip down-res keeps reserved texture while base tile mapped");

        // Re-map and re-stream mip 0, then test REVERSE-ORDER unmap: unmap base tile 12 FIRST!
        pool.map(mip0_first_tile, &(mip0_first_tile..mip0_first_tile + mip0_n_tiles).collect::<Vec<_>>(), View::Gpu, &view, &mut card);
        pool.arrived_span(mip0.0 - base, mip0.1, &view, &mut card);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&mem_bytes[(g - base) as usize..][..l as usize]);
            card.finish(j);
        }
        assert!(card.tex_ranges[&mip0.2].held, "mip 0 is held before reverse-order unmap");
        pool.unmap(12, 1, View::Both, &mut card);
        assert!(card.textures.contains_key(&va_res), "reverse-order unmap keeps T4 while mip 0 is still held");
        assert!(card.textures[&va_res].base_unmapped, "base_unmapped marked pending");
        assert!(card.textures.contains_key(&va_neighbor), "neighbor at tile 13 untouched");
        // Now unmap mip 0: last held range clears -> T4 immediately evicts, while neighbor stays!
        pool.unmap(mip0_first_tile, mip0_n_tiles, View::Both, &mut card);
        assert!(!card.textures.contains_key(&va_res), "T4 evicted once last held range cleared");
        assert!(card.textures.contains_key(&va_neighbor), "neighbor at tile 13 STILL alive after T4 evicted");
        // Only neighbor's range remains in Pool!
        assert_eq!(pool.ranges(), r_nbr.len(), "every evicted texture range purged from Pool");

        wait_idle(&mut card);
        mem::clear_home(0, 0);
    }

    /// Step 3C: Progressive micro-slice compaction copies directly `t.res -> dst` (1 shell, no
    /// redundant `src`), preserves sticky `draining` across bounded 1-item micro-slices, packs
    /// into fuller heaps, preserves exact texel data on readback, and empties/reclaims the heap.
    #[test]
    fn micro_slice_compaction_keeps_sticky_draining_and_preserves_texels() {
        use crate::card::tests::{read_back, wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
        card.small_ok = false;
        card.placed_ok = false;

        let td_small = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let td_big = D3D12_RESOURCE_DESC1 { Width: 512, Height: 512, ..td_small };
        let mut next = 0u64;

        // Heap 0: 16 tiles live (fuller). Heap 1: three 4-tile textures (12 tiles live, emptier).
        let h0 = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
        card.add_heap(h0, TILE_CHUNK, false);
        let va0 = 0x7_f100_0000u64;
        let r0 = card.texture(va0, &td_big, &mut |_, _| { next += 1; next })[0];
        let src0 = vec![0x11u8; r0.1 as usize];
        card.send(r0.2, r0.0, &src0);
        for (r, g, l, tk) in card.take_queued() {
            let mut j = card.begin(r, g, l, tk).unwrap();
            j.fill(&src0);
            card.finish(j);
        }
        let filler0 = card.tiles.take_pieces(TILE_CHUNK - 16).unwrap();

        let h1 = make_heap(&dev, TILE_CHUNK, TEXTURE_TILES).unwrap();
        card.add_heap(h1, TILE_CHUNK, false);
        let mut targets = Vec::new();
        for k in 0..3u64 {
            let va = 0x7_f200_0000u64 + (k << 20);
            let r = card.texture(va, &td_small, &mut |_, _| { next += 1; next })[0];
            let pat = 0x41u8 + k as u8;
            let src = vec![pat; r.1 as usize];
            card.send(r.2, r.0, &src);
            for (rid, g, l, tk) in card.take_queued() {
                let mut j = card.begin(rid, g, l, tk).unwrap();
                j.fill(&src);
                card.finish(j);
            }
            assert_eq!(card.textures[&va].heaps[&0][0].0, 1, "target {k} landed in heap 1");
            targets.push((va, pat, card.textures[&va].res.clone(), card.textures[&va].desc));
        }
        wait_idle(&mut card);
        for (c, s, k) in filler0 {
            card.tiles.give(c, s, k);
        }
        assert_eq!(card.tex_chunk_live[0], 16);
        assert_eq!(card.tex_chunk_live[1], 12);

        // Run 3 bounded 1-item micro-slices (max_tex_items = 1): heap 1 stays sticky-draining
        // across every slice until all 3 items (12 tiles) move into heap 0!
        for slice in 0..3 {
            let moved = card.compact_heaps_bounded(1, 2, 0, 1, 0, true, false, true, None);
            assert_eq!(moved, 4, "slice {slice} moved exactly 1 texture (4 tiles)");
            if slice < 2 {
                assert!(card.tiles.has_active_draining(&card.tex_chunk_live), "heap 1 remains sticky draining after partial slice {slice}");
            }
        }
        assert_eq!(card.tex_chunk_live[1], 0, "heap 1 completely evacuated");
        assert_eq!(card.tex_chunk_live[0], 28, "heap 0 absorbed all 12 tiles");
        wait_idle(&mut card);
        let freed = card.give_spares();
        assert_eq!(freed, TILE_CHUNK * crate::pool::TILE, "emptied heap 1 released to Windows");
        assert!(card.tile_heaps[1].is_none());

        // Verify exact texel contents of all 3 moved textures via GPU readback!
        for (va, pat, res, desc) in targets {
            assert_eq!(card.textures[&va].heaps[&0][0].0, 0);
            let got = read_back(&mut card, &res, &desc, 1);
            assert!(got[0].iter().all(|&b| b == pat), "texture {va:#x} preserved exact bytes {pat:#x} after direct t.res->dst compaction");
        }
        mem::clear_home(0, 0);
    }

    #[test]
    fn most_detailed_mip_gates_upper_mips_and_unlocks_lazily() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        card.small_ok = false;
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 11,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let va = 0x7_f300_0000u64;
        let mut next = 1u64;
        let gated0 = PHANTOM_MIPS_GATED.get();
        let unlocked0 = PHANTOM_MIPS_UNLOCKED.get();

        // Describe with MostDetailedMip = 2: mips 0 and 1 must be gated (not registered in tex_ranges).
        let ranges_init = card.texture_with_mip(va, &td, 2, &mut |_, _| { next += 1; next }, None);
        assert!(card.textures[&va].reserved, "1024x1024 BC7 11-mip is reserved");
        assert_eq!(card.textures[&va].min_mip_seen, 2);
        assert_eq!(PHANTOM_MIPS_GATED.get(), gated0 + 2, "mips 0 and 1 gated");
        assert!(
            ranges_init.iter().all(|&(_, _, id)| card.tex_ranges[&id].subs.iter().all(|&s| s >= 2)),
            "no mip < 2 registered while min_mip_seen == 2"
        );
        assert!(card.known.has(va, &td, 2), "Known hits at min_mip >= 2");
        assert!(card.known.has(va, &td, 4), "Known hits at coarser min_mip == 4");
        assert!(!card.known.has(va, &td, 0), "Known misses at finer min_mip == 0");
        assert!(matches!(card.texture_premake_mip(va, &td, 3), Pre::Nothing), "coarser premake short-circuits");
        assert!(matches!(card.texture_premake_mip(va, &td, 0), Pre::Here), "finer premake enters lazy unlock");

        // Finer view (MostDetailedMip = 0) lazily unlocks exactly mips 0 and 1.
        let unlocked = card.texture_with_mip(va, &td, 0, &mut |_, _| { next += 1; next }, None);
        assert_eq!(unlocked.len(), 2, "exactly mips 0 and 1 unlocked");
        assert_eq!(card.textures[&va].min_mip_seen, 0);
        assert_eq!(PHANTOM_MIPS_UNLOCKED.get(), unlocked0 + 2);
        let mut subs: Vec<u32> = unlocked.iter().flat_map(|&(_, _, id)| card.tex_ranges[&id].subs.iter().copied()).collect();
        subs.sort_unstable();
        assert_eq!(subs, vec![0, 1]);
        assert!(card.known.has(va, &td, 0), "Known now hits at min_mip == 0");
        assert!(matches!(card.texture_premake_mip(va, &td, 0), Pre::Nothing));
        mem::clear_home(0, 0);
    }

    #[test]
    fn reserved_multimip_2d_array_maps_per_slice_packed_tails_and_compacts() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());

        fn verify_on(label: &str, dev: ID3D12Device) {
            let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
            let cube_desc = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 6,
                MipLevels: 10,
                Format: DXGI_FORMAT_BC7_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let va = 0x7_f400_0000u64;
            let mut next = 1u64;
            let arrays_before = RESERVED_ARRAYS_MADE.get();
            let ranges = card.texture_with_mip(va, &cube_desc, 0, &mut |_, _| { next += 1; next }, None);
            assert!(card.textures[&va].reserved, "[{label}] 512x512x6 10-mip cubemap must route to reserved");
            assert_eq!(RESERVED_ARRAYS_MADE.get(), arrays_before + 1);
            assert_eq!(card.tiles_held(va), 0, "[{label}] reserved cubemap allocates 0 tiles until slices arrive");

            let mips = card.textures[&va].desc.MipLevels as u32;
            let std_mips = card.textures[&va].packed.NumStandardMips as u32;
            let packed_tiles = card.textures[&va].packed.NumTilesForPackedMips;
            let has_packed = card.textures[&va].packed.NumPackedMips > 0 && packed_tiles > 0;
            eprintln!(
                "[{label}] 512x512x6 BC7 m={mips}: std_mips={std_mips} packed_mips={} packed_tiles={packed_tiles}",
                card.textures[&va].packed.NumPackedMips
            );

            // Pick each slice's console mip-tail range (subresource mips - 1) and slice 3 mip 0,
            // leaving slices 1, 2, 4, 5 completely unmapped.
            let find_range = |slice: u32, want_tail: bool| -> (u64, u64, u64) {
                let target_mip = if want_tail { mips - 1 } else { 0 };
                ranges
                    .iter()
                    .copied()
                    .find(|&(_, _, id)| card.tex_ranges[&id].subs.contains(&(slice * mips + target_mip)))
                    .expect("matching slice range")
            };
            let r_s0_tail = find_range(0, true);
            let r_s3_tail = find_range(3, true);
            let r_s3_m0 = find_range(3, false);

            for (r, pat) in [(r_s0_tail, 0x21u8), (r_s3_tail, 0x33u8), (r_s3_m0, 0x5Au8)] {
                let src = vec![pat; r.1 as usize];
                card.send(r.2, r.0, &src);
                for (rid, g, l, tk) in card.take_queued() {
                    let mut j = card.begin(rid, g, l, tk).unwrap();
                    j.fill(&src);
                    card.finish(j);
                }
            }
            wait_idle(&mut card);

            let s3_m0_tiles = {
                let s = card.textures[&va].tiling[(3 * mips) as usize];
                s.WidthInTiles * s.HeightInTiles as u32
            };
            if has_packed {
                assert!(card.textures[&va].packed_heaps.contains_key(&0), "[{label}] slice 0 has packed heap");
                assert!(card.textures[&va].packed_heaps.contains_key(&3), "[{label}] slice 3 has independent packed heap");
                assert!(!card.textures[&va].packed_heaps.contains_key(&1), "[{label}] unmapped slice 1 holds no packed heap");
                assert_eq!(card.tiles_held(va), s3_m0_tiles + 2 * packed_tiles, "[{label}] only mapped slice 0/3 tiles held");
            } else {
                // WARP reports all mips as standard 1x1 tiles (no packed mip region).
                let tail_sub_tiles = |rid: u64| -> u32 {
                    card.tex_ranges[&rid]
                        .subs
                        .iter()
                        .map(|&sub| {
                            let s = card.textures[&va].tiling[sub as usize];
                            s.WidthInTiles * s.HeightInTiles as u32
                        })
                        .sum()
                };
                assert_eq!(card.tiles_held(va), s3_m0_tiles + tail_sub_tiles(r_s0_tail.2) + tail_sub_tiles(r_s3_tail.2));
                assert!(card.textures[&va].heaps.keys().all(|&sub| sub / mips == 0 || sub / mips == 3));
            }

            // Free slice 0 tail: slice 3 tail and mip 0 must remain intact!
            let tiles_after_s0_free = if has_packed {
                s3_m0_tiles + packed_tiles
            } else {
                s3_m0_tiles + card.tex_ranges[&r_s3_tail.2].subs.len() as u32
            };
            card.free(r_s0_tail.2);
            wait_idle(&mut card);
            if has_packed {
                assert!(!card.textures[&va].packed_heaps.contains_key(&0), "[{label}] slice 0 packed heap freed");
                assert!(card.textures[&va].packed_heaps.contains_key(&3), "[{label}] slice 3 packed heap untouched");
            } else {
                assert!(card.textures[&va].heaps.keys().all(|&sub| sub / mips == 3), "[{label}] slice 0 tail freed cleanly");
            }
            assert_eq!(card.tiles_held(va), tiles_after_s0_free, "[{label}] exact tile count after freeing slice 0");

            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors on reserved multi-mip cubemap: {errs:?}");
            mem::clear_home(0, 0);
        }

        verify_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                verify_on("HW-GPU", dev);
            }
        }
    }

    /// Phase 0.1 regression test: `flush_sync` and `flush_tex` must keep `BATCH_OPEN` /
    /// `TEX_BATCH_OPEN` published as `true` until AFTER `(self.wait)(&fence, val)` returns,
    /// so `before_submits()` never skips `wire_lock` before the copy-fence wait is registered.
    #[test]
    fn flush_clears_open_flag_after_wait_callback() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use crate::card::tests::WINDOW_TESTS;
        static SAW_SYNC_TRUE: AtomicBool = AtomicBool::new(false);
        static SAW_TEX_TRUE: AtomicBool = AtomicBool::new(false);
        static WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn observe_wait(_: &ID3D12Fence, _: u64) {
            WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
            if BATCH_OPEN.load(Ordering::Acquire) {
                SAW_SYNC_TRUE.store(true, Ordering::SeqCst);
            }
            if TEX_BATCH_OPEN.load(Ordering::Acquire) {
                SAW_TEX_TRUE.store(true, Ordering::SeqCst);
            }
        }
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        SAW_SYNC_TRUE.store(false, Ordering::SeqCst);
        SAW_TEX_TRUE.store(false, Ordering::SeqCst);
        WAIT_CALLS.store(0, Ordering::SeqCst);
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, observe_wait).unwrap();

        // Trigger a texture copy on q_tex and flush_tex().
        let td = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let va = 0x7_f500_0000u64;
        let mut next = 1u64;
        let r = card.texture(va, &td, &mut |_, _| { next += 1; next })[0];
        let src = vec![0x55u8; r.1 as usize];
        card.send(r.2, r.0, &src);
        for (rid, g, l, tk) in card.take_queued() {
            let mut j = card.begin(rid, g, l, tk).unwrap();
            j.fill(&src);
            card.finish(j);
        }
        assert!(TEX_BATCH_OPEN.load(Ordering::Acquire) || BATCH_OPEN.load(Ordering::Acquire), "batch open before flush");
        let _ = card.flush_tex();
        let _ = card.flush_sync();
        assert!(WAIT_CALLS.load(Ordering::SeqCst) > 0, "wait callback fired");
        assert!(SAW_TEX_TRUE.load(Ordering::SeqCst) || SAW_SYNC_TRUE.load(Ordering::SeqCst), "open flag stayed true during wait callback");
        assert!(!BATCH_OPEN.load(Ordering::Acquire), "BATCH_OPEN cleared after wait callback");
        assert!(!TEX_BATCH_OPEN.load(Ordering::Acquire), "TEX_BATCH_OPEN cleared after wait callback");
        mem::clear_home(0, 0);
    }

    /// Phase 1.2 regression test: castable-compatible reserved formats (`BC1_UNORM`,
    /// `BC1_UNORM_SRGB`, `BC4_UNORM`) share one canonical `ReservedKey`, reuse retired shells
    /// across formats without calling `CreateReservedResource2`, and copy + create typed SRVs
    /// cleanly with 0 D3D12 debug-layer errors.
    #[test]
    fn canonical_castable_reserved_shell_reuse_across_srgb_and_bc4() {
        use crate::card::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());

        fn verify_on(label: &str, dev: ID3D12Device) {
            let mut card = D3dCard::new(dev.clone(), |_, _| {}).unwrap();
            let make_desc = |fmt| D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1024,
                Height: 1024,
                DepthOrArraySize: 1,
                MipLevels: 4,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT(0x105),
                ..Default::default()
            };
            let d_bc1 = make_desc(DXGI_FORMAT_BC1_UNORM);
            let d_srgb = make_desc(DXGI_FORMAT_BC1_UNORM_SRGB);
            let d_bc4 = make_desc(DXGI_FORMAT_BC4_UNORM);
            let mut ids = 0u64;

            // Create and retire a BC1_UNORM reserved shell.
            let va1 = 0x7_f600_0000u64;
            card.texture(va1, &d_bc1, &mut |_, _| { ids += 1; ids });
            assert!(card.textures[&va1].reserved, "[{label}] 1024x1024 BC1 is reserved");
            card.drop_texture(va1);
            wait_idle(&mut card);
            card.reclaim();
            assert_eq!(card.free_reserved_count, 1, "[{label}] BC1 shell retired to pool");

            // Reuse as BC1_UNORM_SRGB, copy mip 0, and verify SRV creation with BC1_UNORM_SRGB.
            let va2 = 0x7_f610_0000u64;
            assert!(matches!(card.texture_premake(va2, &d_srgb), Pre::Here), "[{label}] BC1_SRGB hits canonical shell pool");
            let reused0 = RESERVED_REUSED.get();
            let r_srgb = card.texture(va2, &d_srgb, &mut |_, _| { ids += 1; ids })[0];
            assert_eq!(RESERVED_REUSED.get(), reused0 + 1, "[{label}] BC1_SRGB reused BC1_UNORM shell");
            let src = vec![0x3Cu8; r_srgb.1 as usize];
            card.send(r_srgb.2, r_srgb.0, &src);
            for (rid, g, l, tk) in card.take_queued() {
                let mut j = card.begin(rid, g, l, tk).unwrap();
                j.fill(&src);
                card.finish(j);
            }
            wait_idle(&mut card);

            // Create real BC1_UNORM_SRGB SRV on the canonical shell to verify castable list.
            let heap: ID3D12DescriptorHeap = unsafe {
                dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
            .unwrap();
            let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
            let stride = unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
            let srv_srgb = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_BC1_UNORM_SRGB,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 4, ..Default::default() },
                },
            };
            unsafe { dev.CreateShaderResourceView(&card.textures[&va2].res, Some(&srv_srgb), base) };

            // Retire and reuse the exact same shell as BC4_UNORM.
            card.drop_texture(va2);
            wait_idle(&mut card);
            card.reclaim();
            assert_eq!(card.free_reserved_count, 1, "[{label}] shell returned after BC1_SRGB");
            let va3 = 0x7_f620_0000u64;
            let reused1 = RESERVED_REUSED.get();
            let r_bc4 = card.texture(va3, &d_bc4, &mut |_, _| { ids += 1; ids })[0];
            assert_eq!(RESERVED_REUSED.get(), reused1 + 1, "[{label}] BC4_UNORM reused canonical 8B BC shell");
            let src4 = vec![0xA5u8; r_bc4.1 as usize];
            card.send(r_bc4.2, r_bc4.0, &src4);
            for (rid, g, l, tk) in card.take_queued() {
                let mut j = card.begin(rid, g, l, tk).unwrap();
                j.fill(&src4);
                card.finish(j);
            }
            wait_idle(&mut card);
            let srv_bc4 = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_BC4_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 4, ..Default::default() },
                },
            };
            unsafe {
                dev.CreateShaderResourceView(
                    &card.textures[&va3].res,
                    Some(&srv_bc4),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + stride },
                )
            };

            let errs = crate::testdev::errors(&dev);
            assert!(errs.is_empty(), "[{label}] debug layer errors on canonical shell reuse: {errs:?}");
            mem::clear_home(0, 0);
        }

        verify_on("WARP", crate::testdev::warp());
        let mut hw: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut hw) }.is_ok() {
            if let Some(dev) = hw {
                verify_on("HW-GPU", dev);
            }
        }
    }

    /// Phase 3.1/3.2 regression test: `window_out()` increments lock-free `Filled::tile_gen`,
    /// `PagePlanCtx::is_tile_gen_current()` immediately detects the stale tile off `wire_lock`,
    /// and dropping `CopyBatchEnded::new_with_filled` clears `queued` and advances
    /// `COPIES_RECORDED` so `settle_window_copies()` never hangs.
    #[test]
    fn stale_tile_gen_skips_off_lock_and_advances_recorded() {
        use std::sync::atomic::Ordering;
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        let base = 0x7_f700_0000u64;
        let size = 4 * crate::pool::TILE;
        card.make_window(base, size).unwrap();
        let tile = 1u32;

        // Queue a fill for tile 1, grab PagePlanCtx and CopyBatchEnded token.
        card.window_bytes(tile, 0, 0, crate::pool::TILE);
        let batch = card.take_page_queue();
        assert_eq!(batch.len(), 1);
        let (b_tile, b_gen, _page, _lo, _hi) = batch[0];
        let f = card.window.as_ref().unwrap().filled;
        let ctx = card.page_plan_ctx();
        let token = CopyBatchEnded::new_with_filled(Some(f), [b_tile]);
        assert!(ctx.is_tile_gen_current(b_tile, b_gen), "tile gen current before window_out");
        assert!(f.queued[b_tile as usize].load(Ordering::Acquire) >= 1);

        // Reclaim the tile (simulating Pool::describe() -> window_out before worker runs memcpy).
        card.window_out(b_tile);
        assert!(!ctx.is_tile_gen_current(b_tile, b_gen), "tile gen stale immediately after window_out");

        // Worker drops the batch off-lock without touching wire_lock or memcpy.
        let recorded_before = COPIES_RECORDED.load(Ordering::SeqCst);
        drop(token);
        assert_eq!(f.queued[b_tile as usize].load(Ordering::Acquire), 0, "queued count decremented off-lock");
        assert!(COPIES_RECORDED.load(Ordering::SeqCst) > recorded_before, "COPIES_RECORDED advanced on off-lock stale skip");
        mem::clear_home(0, 0);
    }

    /// Phase 4.1 regression test: `write_reserved_shells_to` / `read_reserved_shells` round-trips
    /// canonical shapes cleanly, `seed_reserved_shells` schedules pre-warming before any runtime
    /// `seen`, and `PremakeReservedGuard` tracks active game `CreateReservedResource2` calls for
    /// WDDM backoff.
    #[test]
    fn reserved_shells_tsv_round_trip_and_premake_backoff() {
        use crate::card::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!premake_reserved_active());
        {
            let _g = PremakeReservedGuard::enter();
            assert!(premake_reserved_active());
        }
        assert!(!premake_reserved_active());

        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 11,
            Format: DXGI_FORMAT_BC1_UNORM_SRGB,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!("victory_reserved_shells_test_{}.tsv", std::process::id()));
        write_reserved_shells_to(&path, &[(d, 128)]).unwrap();
        let loaded = read_reserved_shells(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0.Format, DXGI_FORMAT_BC1_UNORM, "canonicalized on persist/load");
        assert_eq!(loaded[0].1, 64, "seen=128 maps to target 64");

        // Legacy persisted TSV with old target=32 upgrades immediately from its `seen` column.
        let legacy_path = std::env::temp_dir().join(format!("victory_reserved_shells_legacy_{}.tsv", std::process::id()));
        std::fs::write(
            &legacy_path,
            "dim\twidth\theight\tdepth\tmips\tformat\tsamples\tflags\ttarget\tseen\n3\t1024\t1024\t1\t9\t71\t1\t0\t32\t4238\n",
        )
        .unwrap();
        let upgraded = read_reserved_shells(&legacy_path);
        let _ = std::fs::remove_file(&legacy_path);
        assert_eq!(upgraded.len(), 1);
        assert_eq!(upgraded[0].1, 512, "legacy target=32 upgrades to 512 from seen=4238");

        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        assert_eq!(card.seed_reserved_shells(loaded), 1);
        let (_, plan, has_more) = card.plan_shell_prewarm(PREWARM_BATCH).expect("seeded shape plans prewarm immediately");
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].2, PREWARM_BATCH);
        assert!(has_more);
        mem::clear_home(0, 0);
    }

    #[test]
    fn tex_pacer_priority_passes_above_background_caps() {
        let dev = crate::testdev::warp();
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let pacer = TexPacer::new(fence.clone());
        // Saturate background tile-op cap without reaching the priority emergency cap.
        pacer.note_flushed(1, TEX_MAX_IN_FLIGHT_TILES, TEX_MAX_IN_FLIGHT_TILE_OPS, TEX_MAX_IN_FLIGHT_BYTES);
        // Priority batch must pass through immediately without waiting on fence value 1.
        let t0 = std::time::Instant::now();
        pacer.wait_for_headroom_for(true, || panic!("priority batch must not flush when below priority cap"));
        assert!(t0.elapsed() < std::time::Duration::from_millis(50), "priority batch unexpectedly blocked");
        // Complete fence 1 so background batch also passes cleanly.
        unsafe { fence.Signal(1) }.unwrap();
        pacer.wait_for_headroom_for(false, || {});
        assert_eq!(pacer.in_flight_count(), 0);
    }

    /// WS5.1 Step 1: multiple retire entries queued within one hold (across reserved shells,
    /// placed textures, texture tile runs, and window pages) mint **exactly one** `CardMark`,
    /// share that exact `CardMark` state, cannot be reclaimed before `flush_hold_marks()` or
    /// before the shared mark passes, and reclaim together once it passes.
    #[test]
    fn hold_retire_coalesces_to_one_card_mark_and_blocks_reclaim_until_flushed_and_passed() {
        use super::tests::{wait_idle, WINDOW_TESTS};
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        let va1 = 0x7770_0000_0000u64;
        let va2 = va1 + 0x0200_0000;
        let va_placed = va1 + 0x0400_0000;
        let d_res = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let d_cube = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 128,
            DepthOrArraySize: 6,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut ids = 0u64;
        card.texture(va1, &d_res, &mut |_, _| { ids += 1; ids });
        card.texture(va2, &d_res, &mut |_, _| { ids += 1; ids });
        card.texture(va_placed, &d_cube, &mut |_, _| { ids += 1; ids });
        assert!(card.textures[&va1].reserved && card.textures[&va2].reserved);
        assert!(card.textures[&va_placed].placed.is_some());

        let r1 = card.tile_run(1).unwrap()[0];
        let r2 = card.tile_run(1).unwrap()[0];
        let coalesced_before = RETIRE_MARKS_COALESCED.get();

        // Queue 5 retire entries across 3 distinct queues in one hold: NO mark minted yet, and
        // NO entry is visible in any real retire queue.
        card.drop_texture(va1);
        card.drop_texture(va2);
        card.drop_texture(va_placed);
        card.retire_tile_fences(FenceVals::default(), r1);
        card.retire_tile_fences(FenceVals::default(), r2);

        assert_eq!(card.hold_marks_minted, 0, "no card_mark called while entries are staged");
        assert!(card.retire.is_empty(), "tile runs must not enter retire queue before flush_hold_marks");
        assert!(card.retire_reserved.is_empty(), "reserved shells must not enter retire queue before flush_hold_marks");
        assert!(card.retire_placed.is_empty(), "placed runs must not enter retire queue before flush_hold_marks");
        assert_eq!(card.hold_retire.len(), 5);

        // Flush once with a controllable `CardMark`: factory must be invoked exactly ONCE.
        let (mark, pass) = gfx::card_mark_until();
        let mut mark_calls = 0usize;
        card.flush_hold_marks_from(|| {
            mark_calls += 1;
            mark
        });
        assert_eq!(mark_calls, 1, "all 5 entries in one hold must mint exactly 1 CardMark");
        assert!(card.hold_retire.is_empty());
        assert_eq!(card.hold_entries_coalesced, 4);
        assert!(RETIRE_MARKS_COALESCED.get() >= coalesced_before + 4);
        assert_eq!(card.retire_reserved.len(), 2);
        assert_eq!(card.retire_placed.len(), 1);
        assert_eq!(card.retire.len(), 2);

        // Even once all copy fences finish, nothing reclaims while the shared mark has not passed.
        wait_idle(&mut card);
        card.reclaim();
        assert_eq!(card.retire_reserved.len(), 2, "reserved shells wait for shared mark");
        assert_eq!(card.retire_placed.len(), 1, "placed run waits for shared mark");
        assert_eq!(card.retire.len(), 2, "tile runs wait for shared mark");
        assert!(card.tiles.free_now() < card.tiles.held());

        // Passing the single mark flips every entry across all queues simultaneously.
        pass();
        assert!(card.retire_reserved.iter().all(|e| e.1.passed()), "reserved entries share the same mark");
        assert!(card.retire_placed.iter().all(|e| e.1.passed()), "placed entry shares the same mark");
        assert!(card.retire.iter().all(|e| e.1.passed()), "tile entries share the same mark");

        card.reclaim();
        assert!(card.retire_reserved.is_empty());
        assert!(card.retire_placed.is_empty());
        assert!(card.retire.is_empty());
        assert_eq!(card.free_reserved_count, 2);
        assert_eq!(card.tiles.free_now(), card.tiles.held());
        assert_eq!(card.placed_tiles.free_now(), card.placed_tiles.held());
        mem::clear_home(0, 0);
    }

    /// WS5.1 Step 1 invariant check: `mem::clear_home` always completes strictly BEFORE the
    /// coalesced `CardMark` is minted, and calling `reclaim()` directly auto-flushes staged entries
    /// with a single mark.
    #[test]
    fn clear_home_runs_before_hold_card_mark_is_minted_and_reclaim_flushes_staged() {
        use super::tests::WINDOW_TESTS;
        let _one = WINDOW_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();
        let va1 = 0x7780_0000_0000u64;
        let va2 = va1 + 0x0200_0000;
        let va3 = va1 + 0x0400_0000;
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x105),
            ..Default::default()
        };
        let mut ids = 0u64;
        card.texture(va1, &d, &mut |_, _| { ids += 1; ids });
        card.texture(va2, &d, &mut |_, _| { ids += 1; ids });
        assert!(mem::home(va1).is_some() && mem::home(va2).is_some());

        card.drop_texture(va1);
        card.drop_texture(va2);
        assert!(mem::home(va1).is_none() && mem::home(va2).is_none(), "homes cleared before any mark is taken");
        assert_eq!(card.hold_marks_minted, 0);
        assert!(card.retire_reserved.is_empty());

        let mut verified_before_mark = false;
        card.flush_hold_marks_from(|| {
            assert!(mem::home(va1).is_none(), "va1 home must be cleared before mark mint");
            assert!(mem::home(va2).is_none(), "va2 home must be cleared before mark mint");
            verified_before_mark = true;
            gfx::card_mark()
        });
        assert!(verified_before_mark);
        assert_eq!(card.retire_reserved.len(), 2);

        // Calling `reclaim()` directly while entries are staged flushes them with exactly 1 mark.
        card.texture(va3, &d, &mut |_, _| { ids += 1; ids });
        assert!(mem::home(va3).is_some());
        card.drop_texture(va3);
        assert!(mem::home(va3).is_none());
        assert_eq!(card.hold_marks_minted, 0);
        card.reclaim();
        assert_eq!(card.hold_marks_minted, 1, "reclaim() must flush staged entries with 1 mark");
        assert!(card.hold_retire.is_empty());
        // Flushing an empty staging buffer must not mint another mark.
        card.flush_hold_marks();
        assert_eq!(card.hold_marks_minted, 1);
        mem::clear_home(0, 0);
    }

    /// I3: `SlotRecycler` fallback counters record inline `Create` misses under `wire_lock` when
    /// the ready pools are drained, and hit counters record ready-pool hits once refilled.
    #[test]
    fn slot_recycler_counters_track_hits_and_inline_fallbacks() {
        let dev = crate::testdev::warp();
        let mut card = D3dCard::new(dev, |_, _| {}).unwrap();

        // Drain pre-seeded slots once so both `ready_sync` and `ready_tex` start empty.
        card.slot_recycler.drain();
        let sync_create_before = SLOT_FALLBACK_SYNC_CREATE.get();
        let s_sync = card.new_slot().unwrap();
        assert!(SLOT_FALLBACK_SYNC_CREATE.get() > sync_create_before, "sync miss must increment inline Create counter");
        drop(s_sync);

        let has_tex = card.tex.is_some();
        if has_tex {
            let tex_create_before = SLOT_FALLBACK_TEX_CREATE.get();
            let s_tex = card.slot_tex(OpenTouch::Unknown).unwrap();
            assert!(SLOT_FALLBACK_TEX_CREATE.get() > tex_create_before, "tex miss must increment inline Create counter");
            drop(s_tex);
        }

        // Wait for `ensure_depth`'s off-lock background creations to populate `ready_sync` (and
        // `ready_tex` when enabled), then confirm pops increment the ready-pool hit counters.
        let t = std::time::Instant::now();
        while card.slot_recycler.ready_sync.lock().unwrap().is_empty()
            || (has_tex && card.slot_recycler.ready_tex.lock().unwrap().is_empty())
        {
            assert!(t.elapsed().as_secs() < 5, "SlotRecycler did not refill ready pools");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let sync_hit_before = SLOT_RECYCLER_HIT_SYNC.get();
        let _s_hit = card.new_slot().unwrap();
        assert!(SLOT_RECYCLER_HIT_SYNC.get() > sync_hit_before, "ready pop must increment sync hit counter");
        if has_tex {
            let tex_hit_before = SLOT_RECYCLER_HIT_TEX.get();
            let _t_hit = card.slot_tex(OpenTouch::Unknown).unwrap();
            assert!(SLOT_RECYCLER_HIT_TEX.get() > tex_hit_before, "ready pop must increment tex hit counter");
        }

        // WS5.3: even with >= 16 sync submissions in flight, ensure_depth tops up ready_sync to
        // SLOT_LOW_WATER_SYNC off-lock instead of stalling behind the old 16-slot cap.
        card.slot_recycler.drain();
        card.slot_recycler.ensure_depth(false, 20);
        let t2 = std::time::Instant::now();
        while card.slot_recycler.ready_sync.lock().unwrap().len() < SLOT_LOW_WATER_SYNC {
            assert!(t2.elapsed().as_secs() < 5, "SlotRecycler did not refill sync pool above in_flight=20");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
