//! The core: the game's build requests done as Direct3D 12 builds on the real device and list.
//! Every structure is ours, keyed by the game's destination address. Nothing is written there,
//! except with native ray tracing's images on ([`images`]): then each destination gets the
//! console-form image the game's own walks read (`xlate::nativert`), and the top levels are
//! listed in a registry the engine programs' ray queries find our structure by.

use std::collections::BTreeMap;
use std::ffi::c_void;

use windows::core::{s, Interface, HRESULT};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use xlate::nativert as img;

/// Native ray tracing's images (`VICTORY_NATIVE_RT=1`, or `check`: the engine's switch for the
/// same layer): off, nothing at the game's destinations changes.
pub fn images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_RT").is_some_and(|v| v == "1" || v == "check"))
}

// The vertex pass (image.hlsl) writes these words itself.
const _: () = assert!(img::TRIANGLE_ID == 9 && img::MARKER[0] == 0x544E_5256 && img::MARKER[1] == 0x8A3C_5E71 && img::BLAS_POINTER == 5 && img::NEXT_POINTER == 37 && img::INSTANCE_PARENT_AT == 116);

static IMAGES: host::Counter = host::Counter::new("rt: images written at a destination (whole: a new structure or new counts)");
static IMAGE_NODES: host::Counter = host::Counter::new("rt: image vertex passes (a bottom level's triangle nodes, every build and refit)");
static IMAGE_NO_HOME: host::Counter = host::Counter::new("rt: images not written: the destination has no card buffer with unordered access holding all of it (the structure reads empty)");
static IMAGE_NO_ROOM: host::Counter = host::Counter::new("rt: rehydrate images not written: larger than the stored blob leaves at the destination (the structure reads empty)");
static SIDE_IMAGES: host::Counter = host::Counter::new("rt: bottom-level images placed in side pool (rehydrate blob or destination lacked room)");
static SIDE_IMAGES_WIN: host::Counter = host::Counter::new("rt: bottom-level images routed to side pool to avoid writing into streaming window parts");
static POOL_REUSED: host::Counter = host::Counter::new("rt: structure pool allocations served from fence-recycled in-chunk free list");
static IMAGE_COPIES: host::Counter = host::Counter::new("rt: images copied with a compaction or clone");
static NO_VIEW: host::Counter = host::Counter::new("rt: top levels left out of the registry: gfx made no view of our structure (its rays find nothing)");
static IMAGE_STRIDE: host::Counter = host::Counter::new("rt: image geometry with a vertex stride of 0x8000 or more (the console's flag bits?), read as given");
static IMAGE_INDEX_FORMAT: host::Counter = host::Counter::new("rt: image geometry with an index format other than 16- or 32-bit, read as 32-bit");
static HEADERS: host::Counter = host::Counter::new("rt: top-level image headers made (one per distinct instance count, kept on the card)");
static REGISTRY: host::Counter = host::Counter::new("rt: native ray-tracing registry versions (top levels by game address)");

static BUILDS: host::Counter = host::Counter::new("rt: builds");
static REFITS: host::Counter = host::Counter::new("rt: refits");
static REFIT_REBUILT: host::Counter = host::Counter::new("rt: refit made a full build (source missing or not updatable)");
static REFIT_RELOCATED: host::Counter = host::Counter::new("rt: update promoted to full build in a larger slot (driver ResultDataMaxSizeInBytes exceeded source slot size)");
static FLAGS_DROPPED: host::Counter = host::Counter::new("rt: build flags outside Direct3D 12 dropped");
static STREAMS: host::Counter = host::Counter::new("rt: build-quality hint records with no Direct3D 12 counterpart ignored");
static POST_DEST_MISSING: host::Counter = host::Counter::new("rt: postbuild destination has no home");
static POST_TYPE_IGNORED: host::Counter = host::Counter::new("rt: postbuild type not answered");
static GEOM_MISSING: host::Counter = host::Counter::new("rt: geometry address has no home (geometry left empty)");
static INST_SRC_MISSING: host::Counter = host::Counter::new("rt: instance descriptions have no home");
static INST_LAYOUT: host::Counter = host::Counter::new("rt: instance array of pointers not answered");
static INST_NOT_FOUND: host::Counter = host::Counter::new("rt: instances naming a structure we never built");
static COPIES: host::Counter = host::Counter::new("rt: compaction copies");
static COPY_MODE: host::Counter = host::Counter::new("rt: copy mode serialize, deserialize or visualize not answered");
static COPY_SRC_MISSING: host::Counter = host::Counter::new("rt: copy source never built");
static COMPACT_NOT_READY: host::Counter = host::Counter::new("rt: compacted size not ready (copy sized as source)");
static REHYD_FOUND: host::Counter = host::Counter::new("rt: rehydrates whose geometry was found");
static REHYD_MISSING: host::Counter = host::Counter::new("rt: rehydrates whose geometry was not found");
// exe: X-87 needs a run: does the description beside a stored blob carry live geometry?
static REHYD_GEOM_PTR: host::Counter = host::Counter::new("rt: rehydrate bottom levels with a geometry pointer");
static REHYD_VB: host::Counter = host::Counter::new("rt: rehydrate bottom levels whose first vertex address is not 0");
static REHYD_IB: host::Counter = host::Counter::new("rt: rehydrate bottom levels whose first index address is not 0");
static EVICTED: host::Counter = host::Counter::new("rt: structures evicted by a new one over their range");
static EVICTED_UNMAPPED: host::Counter = host::Counter::new("rt: structures evicted when their game memory was unmapped or freed");
static TOP_SAMPLED: host::Counter = host::Counter::new("rt: top levels of 64 instances or more built");
static EVICTED_PLANNED: host::Counter = host::Counter::new("rt: builds not recorded: a later description of the same batch was placed over their destination");
static GROWTH: host::Counter = host::Counter::new("rt: buffer growth");
static SCRATCH_TRIMMED: host::Counter = host::Counter::new("rt: idle scratch buffers trimmed (VRAM reclaimed)");
static SCRATCH_TRIMMED_KB: host::Counter = host::Counter::new("rt: idle scratch KiB trimmed (VRAM reclaimed)");
static UPLOAD_GROWTH: host::Counter = host::Counter::new("rt: upload pool slab allocations (misses)");
static UPLOAD_SPARES_WARMED: host::Counter = host::Counter::new("rt: upload pool slabs pre-warmed asynchronously off recording threads");
static UPLOAD_TRIMMED: host::Counter = host::Counter::new("rt: idle upload slabs trimmed (VRAM reclaimed)");
static UPLOAD_TRIMMED_KB: host::Counter = host::Counter::new("rt: idle upload KiB trimmed (VRAM reclaimed)");
static READBACK_GROWTH: host::Counter = host::Counter::new("rt: readback pool buffer allocations (misses)");
static POOL_CHUNKS: host::Counter = host::Counter::new("rt: structure pool chunks made");
static TABLE_VERSIONS: host::Counter = host::Counter::new("rt: geometry table or key snapshot versions sent to the card");

const PERFORM_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
const ALLOW_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
const ALLOW_COMPACTION: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
const FAST_TRACE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0;
const FAST_BUILD: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0;
static ROLE: host::Counter = host::Counter::new("rt: build flags chosen by role (VICTORY_RT_ROLE_FLAGS)");

/// Plan 16A, build choices by role, off unless `VICTORY_RT_ROLE_FLAGS` is set (gate 6 measures
/// it): a bottom level the game refits is built for fast tracing; top levels, rebuilt every
/// frame, for fast tracing (`trace`, the default when on) or fast building (`build`). The same
/// rule applies to the refit as to its build, so their flags stay equal as updates require.
/// Compaction stays the game's own (it copies what it never refits).
fn role_flags(flags: i32, tlas: bool) -> i32 {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(mode) = MODE.get_or_init(|| std::env::var("VICTORY_RT_ROLE_FLAGS").ok()) else { return flags };
    let speed = if tlas && mode == "build" { FAST_BUILD } else { FAST_TRACE };
    let out = if tlas || flags & ALLOW_UPDATE != 0 { flags & !(FAST_TRACE | FAST_BUILD) | speed } else { flags };
    if out != flags {
        ROLE.hit();
    }
    out
}

/// The six build flags of Direct3D 12 ray tracing tier 1.1.
const BUILD_FLAGS: i32 = 0x3f;
const ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

// exe: X-82 (0x50 stride, postbuild count and records), X-86 and X-88 (the callers fill the
// standard parts); the hint records after them are request F-01's own reading (inferred).
/// The console's batched build description (0x50 bytes): the standard build description, the
/// postbuild requests of the standard build call, then build-quality hint records that Direct3D
/// 12 has no counterpart for (its build flags carry the choices it does have).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BatchedDesc2 {
    pub desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    pub num_postbuild: u32,
    pub postbuild: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    pub stream_bytes: u64,
    pub stream: *const u8,
}

/// Where the game's bytes live on the card: (game address, byte count) to the real GPU address.
/// The call is also the bind: `rt::mem_home` tells stream of the range first, so bytes that
/// arrived in the streaming pool reach the card before the build reads them.
pub type Home<'a> = &'a dyn Fn(u64, u64) -> Option<u64>;

use crate::stage;
use crate::valid::{self, index_bytes};

/// One entry of the per-geometry table (48 bytes), the game's own values from its description.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GeometryEntry {
    pub vertex_buffer: u64,
    pub vertex_stride: u32,
    pub vertex_format: u32,
    pub index_buffer: u64,
    pub index_format: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub flags: u32,
    pub transform: u64,
}
/// Per-instance table entry: the game's 64-byte instance description, then the geometry base of
/// its structure and whether we found it.
pub const INSTANCE_ENTRY: u64 = 80;

/// A bottom-level console image hosted in our side-image pool (`memdir`-mapped unused title VA
/// range) when the game's destination (such as a rehydrate stored blob) lacks room or UAV access.
#[derive(Clone, Copy)]
struct SideAlloc {
    chunk: usize,
    off: u64,
    card_va: u64,
    title_va: u64,
    size: u64,
}

struct Structure {
    /// Where it lives in the structure pools: the chunk's index, byte offset, and which pool
    /// (1: the one for builds the game asked a compacted size of).
    chunk: usize,
    off: u64,
    short: bool,
    va: u64,
    /// Our buffer's capacity.
    size: u64,
    /// The game's range we know it reserved at the key (what it was told), for eviction.
    span: u64,
    /// Mapped physical-page `(section, offset)` at `key` when placed (`None` for plain commits).
    backing: Option<(usize, u64)>,
    tlas: bool,
    updatable: bool,
    geom: (u32, u32),
    /// Top level: the latest per-instance table buffer (for non-image walks) and its capacity.
    instance_table: Option<(ID3D12Resource, u64)>,
    /// Compacted byte size cell populated on GPU fence completion (`cell`), plus a non-owning
    /// `Weak<ReadbackBlock>` + `slot` fallback if `copy(COMPACT)` runs after GPU completion but
    /// before the release callback has harvested the read-back buffer. Never pins `ReadbackBlock`.
    compacted: Option<(std::sync::Arc<std::sync::atomic::AtomicU64>, std::sync::Weak<ReadbackBlock>, u32)>,
    /// The image whose fixed part is written at the key ([`images`]): its shape (a top level's
    /// instance count with bit 63, a bottom level's hash of its geometry), its bytes, and any
    /// side-pool allocation when the image lives outside `key`.
    image: Option<(u64, u64, Option<SideAlloc>)>,
    /// A top level's structure view for the registry: (our address it shows, its game slot).
    view: Option<(u64, u32)>,
}

/// One destination's image work, recorded after the builds.
struct ImagePlan {
    /// The image's card address (the destination's home).
    dest: u64,
    /// Backing D3D12 resource when written in place into a game buffer home (e.g. a streaming
    /// window part), so `gfx::writers` tracks the writing submission across queues.
    dest_res: Option<ID3D12Resource>,
    /// What is written from the image's start on a new shape: a bottom level's root and prefix
    /// table, made on the processor once; a top level's header and tree, made once per instance
    /// count and kept on the card ([`Builder::headers`]).
    fixed: Option<Fixed>,
    /// A bottom level's vertex passes, one per geometry with primitives.
    verts: Vec<Vert>,
    /// A top level's instance records' card address (the patch pass writes them).
    records: Option<u64>,
    bytes: u64,
}

enum Fixed {
    /// Processor-made bytes; with a top level's count, kept on the card for that count after.
    Bytes(Vec<u8>, Option<u32>),
    /// A card buffer's address and bytes (a top level's header for a count made before).
    Card(u64, u64),
}

/// One geometry's vertex pass: image.hlsl's constants, and its vertex, index and transform
/// buffers' card addresses (4-aligned; the remainder is in the constants).
struct Vert {
    k: [u32; 12],
    vb: u64,
    ib: u64,
    tr: u64,
}

/// A geometry's primitive count, as the image lays it out.
unsafe fn prims(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        let t = &d.Anonymous.Triangles;
        if t.IndexFormat == DXGI_FORMAT_UNKNOWN { t.VertexCount / 3 } else { t.IndexCount / 3 }
    } else {
        d.Anonymous.AABBs.AABBCount as u32
    }
}

/// The image's bytes for the game's inputs, and a bottom level's (primitives, flags) a geometry.
unsafe fn image_shape(inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> (u64, Vec<(u32, u32)>) {
    if inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        return (img::tlas_image_size(inputs.NumDescs), Vec::new());
    }
    let g: Vec<(u32, u32)> = game_geometry(inputs).iter().map(|d| (prims(d), d.Flags.0 as u32)).collect();
    let n: Vec<u32> = g.iter().map(|x| x.0).collect();
    (img::blas_image_size(&n), g)
}

/// The room a rehydrate's destination has for an image: the stored blob's deserialized size
/// (Direct3D 12's serialized header), less what of the blob lies before it when the
/// destination is inside the blob; 0 when the header cannot be read.
unsafe fn blob_room(blob: u64, dest: u64) -> u64 {
    let n = std::mem::size_of::<D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER>();
    if !gfx::readable(blob as usize, n) {
        return 0;
    }
    let h = std::ptr::read_unaligned(blob as *const D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER);
    let mut room = h.DeserializedSizeInBytes;
    let end = blob.saturating_add(h.SerializedSizeInBytesIncludingHeader);
    if dest >= blob && dest < end {
        room = room.min(end - dest);
    }
    room
}

/// Thread groups of 64 for `n` threads, as image.hlsl reads them (x at most 65,535).
fn groups(n: u64) -> (u32, u32) {
    let g = n.div_ceil(64);
    (g.min(65535) as u32, g.div_ceil(65535) as u32)
}

struct Mapped {
    buf: ID3D12Resource,
    ptr: *mut u8,
}

/// A default-heap UAV buffer returned to [`ScratchPool`] only after every recorded command list
/// and in-flight queue referencing it has completed on the GPU.
struct SendBuf {
    buf: ID3D12Resource,
    size: u64,
}
unsafe impl Send for SendBuf {}

struct ScratchEntry {
    buf: SendBuf,
    returned_present: u64,
}

struct ScratchPoolState {
    free: Vec<ScratchEntry>,
    bytes: u64,
    first_active_present: Option<u64>,
    last_trim_present: u64,
}

/// Pool of fence-retired default-heap UAV buffers (per-call build scratch, per-call top-level
/// instance descriptions, per-call postbuild UAVs, and per-instance tables). Giving every
/// `build_spans` call its own buffers eliminates cross-queue scratch overwrites and D3D12
/// simultaneous multi-queue write conflicts (error 1047) while keeping steady-state allocations
/// at zero. Excess burst capacity above [`Self::DECAY_FLOOR_BYTES`] decays after
/// [`Self::DECAY_IDLE_PRESENTS`] idle presents (default on; opt out with
/// Monotonic wall-clock milliseconds since first RT pool use, keeping idle decay at a constant
/// real-time duration (6 s idle, 1 s scan cadence) regardless of frame rate (30 / 60 / 120 / VRR).
fn decay_clock_ms() -> u64 {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// A default-heap UAV buffer pool: recycles scratch buffers across frames so steady-state runs
/// allocate zero buffers per frame. Excess burst capacity above [`Self::DECAY_FLOOR_BYTES`]
/// decays after [`Self::DECAY_IDLE_MS`] idle wall-clock milliseconds (default on; opt out with
/// `VICTORY_RT_SCRATCH_DECAY=0`).
struct ScratchPool {
    free: std::sync::Mutex<ScratchPoolState>,
    bytes_hint: std::sync::atomic::AtomicU64,
    last_trim_hint: std::sync::atomic::AtomicU64,
}

impl ScratchPool {
    const MAX_BYTES: u64 = 160 << 20;
    const MAX_BUFS: usize = 512;
    const DECAY_FLOOR_BYTES: u64 = 32 << 20;
    const DECAY_IDLE_MS: u64 = 6_000;
    const DECAY_SCAN_INTERVAL_MS: u64 = 1_000;

    fn decay_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_RT_SCRATCH_DECAY").as_deref() != Ok("0"))
    }

    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            free: std::sync::Mutex::new(ScratchPoolState {
                free: Vec::new(),
                bytes: 0,
                first_active_present: None,
                last_trim_present: 0,
            }),
            bytes_hint: std::sync::atomic::AtomicU64::new(0),
            last_trim_hint: std::sync::atomic::AtomicU64::new(0),
        })
    }

    unsafe fn take(&self, dev: &ID3D12Device5, need: u64) -> Option<(ID3D12Resource, u64)> {
        self.take_at(dev, need, decay_clock_ms())
    }

    unsafe fn take_at(&self, dev: &ID3D12Device5, need: u64, now: u64) -> Option<(ID3D12Resource, u64)> {
        let need = align(need).max(256);
        let ceiling = need.saturating_mul(4).max(1 << 20);
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if g.first_active_present.is_none() {
                g.first_active_present = Some(now);
            }
            // Prefer smallest fitting buffer, breaking ties by MRU (`Reverse(returned_present)`)
            // so the steady-state working set stays hot while excess burst buffers age out.
            if let Some((idx, _)) = g
                .free
                .iter()
                .enumerate()
                .filter(|(_, e)| e.buf.size >= need && e.buf.size <= ceiling)
                .min_by_key(|(_, e)| (e.buf.size, std::cmp::Reverse(e.returned_present)))
            {
                let e = g.free.swap_remove(idx);
                g.bytes -= e.buf.size;
                self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
                return Some((e.buf.buf, e.buf.size));
            }
        }
        let alloc = if need <= 4 << 20 { need.next_power_of_two().max(64 << 10) } else { need.next_multiple_of(4 << 20) };
        let buf = buffer_unzeroed(dev, &heap(D3D12_HEAP_TYPE_DEFAULT), alloc, true, D3D12_RESOURCE_STATE_COMMON)?;
        GROWTH.hit();
        Some((buf, alloc))
    }

    fn give_back(&self, bufs: Vec<SendBuf>) {
        self.give_back_at(bufs, decay_clock_ms(), Self::decay_on());
    }

    fn give_back_at(&self, bufs: Vec<SendBuf>, now: u64, decay: bool) {
        let mut evicted = Vec::new();
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            for b in bufs {
                if g.free.len() < Self::MAX_BUFS && g.bytes.saturating_add(b.size) <= Self::MAX_BYTES {
                    g.bytes += b.size;
                    g.free.push(ScratchEntry { buf: b, returned_present: now });
                } else {
                    evicted.push(b);
                }
            }
            if decay && g.bytes > Self::DECAY_FLOOR_BYTES && now.saturating_sub(g.last_trim_present) >= Self::DECAY_SCAN_INTERVAL_MS {
                Self::trim_locked(&mut g, now, Self::DECAY_FLOOR_BYTES, Self::DECAY_IDLE_MS, &mut evicted);
                self.last_trim_hint.store(g.last_trim_present, std::sync::atomic::Ordering::Relaxed);
            }
            self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
        }
        // Drop evicted GPU-idle COM buffers outside the mutex lock.
        drop(evicted);
    }

    fn maybe_trim_idle(&self) {
        if !Self::decay_on() {
            return;
        }
        let now = decay_clock_ms();
        if self.bytes_hint.load(std::sync::atomic::Ordering::Relaxed) <= Self::DECAY_FLOOR_BYTES
            || now.saturating_sub(self.last_trim_hint.load(std::sync::atomic::Ordering::Relaxed)) < Self::DECAY_SCAN_INTERVAL_MS
        {
            return;
        }
        self.trim_idle_at(now, Self::DECAY_FLOOR_BYTES, Self::DECAY_IDLE_MS);
    }

    fn trim_idle_at(&self, now: u64, floor_bytes: u64, idle_presents: u64) {
        let mut evicted = Vec::new();
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            Self::trim_locked(&mut g, now, floor_bytes, idle_presents, &mut evicted);
            self.last_trim_hint.store(g.last_trim_present, std::sync::atomic::Ordering::Relaxed);
            self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
        }
        drop(evicted);
    }

    fn trim_locked(g: &mut ScratchPoolState, now: u64, floor_bytes: u64, idle_presents: u64, evicted: &mut Vec<SendBuf>) {
        let Some(active_since) = g.first_active_present else {
            return;
        };
        g.last_trim_present = now;
        if g.bytes <= floor_bytes {
            return;
        }
        // Collect indices of buffers idle for >= `idle_presents` since both their return and the
        // pool's first active RT use (so pre-warmed buffers never decay before world entry).
        let mut cands: Vec<(usize, u64, u64)> = g
            .free
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let effective = e.returned_present.max(active_since);
                (now.saturating_sub(effective) >= idle_presents).then_some((i, effective, e.buf.size))
            })
            .collect();
        if cands.is_empty() {
            return;
        }
        // Evict oldest idle buffers first, largest-first on equal age, stopping once at/below floor.
        cands.sort_unstable_by_key(|&(_, eff, sz)| (eff, std::cmp::Reverse(sz)));
        let mut drop_flags = vec![false; g.free.len()];
        let mut remaining = g.bytes;
        let mut trimmed_count = 0u64;
        let mut trimmed_bytes = 0u64;
        for (idx, _, sz) in cands {
            if remaining <= floor_bytes {
                break;
            }
            drop_flags[idx] = true;
            remaining -= sz;
            trimmed_count += 1;
            trimmed_bytes += sz;
        }
        if trimmed_count == 0 {
            return;
        }
        let mut i = 0usize;
        let old = std::mem::take(&mut g.free);
        g.free.reserve(old.len() - trimmed_count as usize);
        for e in old {
            if drop_flags[i] {
                evicted.push(e.buf);
            } else {
                g.free.push(e);
            }
            i += 1;
        }
        g.bytes = remaining;
        SCRATCH_TRIMMED.add(trimmed_count);
        SCRATCH_TRIMMED_KB.add(trimmed_bytes >> 10);
    }
}

/// Wakeup signal for the single persistent `BELOW_NORMAL` RT pre-warmer thread (replaces per-roll
/// `std::thread::spawn` inside `RT_PLACE` and handles both pool spare chunks and `UploadPool`
/// slab refills off recording threads).
struct PrewarmSignal {
    state: std::sync::Mutex<(bool, bool)>, // (pending, closed)
    cv: std::sync::Condvar,
}

impl PrewarmSignal {
    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            state: std::sync::Mutex::new((false, false)),
            cv: std::sync::Condvar::new(),
        })
    }

    fn wake(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !g.1 && !g.0 {
            g.0 = true;
            self.cv.notify_one();
        }
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = true;
        self.cv.notify_all();
    }
}

/// Owned handle on `Builder` that closes the persistent RT pre-warmer thread when `Builder` drops.
struct PrewarmerHandle(std::sync::Arc<PrewarmSignal>);
impl Drop for PrewarmerHandle {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Persistently-mapped upload-heap slab returned to [`UploadPool`] once the last `Arc<UploadSlab>`
/// drops (strictly after every CPU holder and GPU command list referencing it has completed).
struct SendUpload {
    buf: ID3D12Resource,
    ptr: *mut u8,
    va: u64,
    size: u64,
}
unsafe impl Send for SendUpload {}

struct UploadEntry {
    buf: SendUpload,
    returned_present: u64,
}

struct UploadPoolState {
    free: Vec<UploadEntry>,
    bytes: u64,
    first_active_present: Option<u64>,
    last_trim_present: u64,
}

struct UploadPool {
    free: std::sync::Mutex<UploadPoolState>,
    bytes_hint: std::sync::atomic::AtomicU64,
    last_trim_hint: std::sync::atomic::AtomicU64,
    refill: std::sync::Mutex<Option<std::sync::Weak<PrewarmSignal>>>,
}

impl UploadPool {
    const MAX_BYTES: u64 = 160 << 20;
    const MAX_SLABS: usize = 128;
    const DECAY_FLOOR_BYTES: u64 = 32 << 20;
    const DECAY_IDLE_MS: u64 = 6_000;
    const DECAY_SCAN_INTERVAL_MS: u64 = 1_000;
    /// Minimum free slabs maintained asynchronously for hot 16 MiB unpacked and 4 MiB arena tiers.
    const REFILL_16M_TARGET: usize = 2;
    const REFILL_4M_TARGET: usize = 2;

    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            free: std::sync::Mutex::new(UploadPoolState {
                free: Vec::new(),
                bytes: 0,
                first_active_present: None,
                last_trim_present: 0,
            }),
            bytes_hint: std::sync::atomic::AtomicU64::new(0),
            last_trim_hint: std::sync::atomic::AtomicU64::new(0),
            refill: std::sync::Mutex::new(None),
        })
    }

    fn set_refill_signal(&self, sig: &std::sync::Arc<PrewarmSignal>) {
        *self.refill.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::downgrade(sig));
    }

    fn wake_refill(&self) {
        if let Some(w) = self.refill.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if let Some(sig) = w.upgrade() {
                sig.wake();
            }
        }
    }

    /// Next slab size needing asynchronous refill (when below target and within `MAX_BYTES` headroom).
    fn next_refill_size(&self) -> Option<u64> {
        let g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut c16 = 0usize;
        let mut c4 = 0usize;
        for e in &g.free {
            if e.buf.size == 16 << 20 {
                c16 += 1;
            } else if e.buf.size == 4 << 20 {
                c4 += 1;
            }
        }
        if c16 < Self::REFILL_16M_TARGET && g.bytes.saturating_add(16 << 20) <= Self::MAX_BYTES && g.free.len() < Self::MAX_SLABS {
            return Some(16 << 20);
        }
        if c4 < Self::REFILL_4M_TARGET && g.bytes.saturating_add(4 << 20) <= Self::MAX_BYTES && g.free.len() < Self::MAX_SLABS {
            return Some(4 << 20);
        }
        None
    }

    unsafe fn take(self: &std::sync::Arc<Self>, dev: &ID3D12Device5, need: u64) -> Option<std::sync::Arc<UploadSlab>> {
        self.take_at(dev, need, decay_clock_ms())
    }

    unsafe fn take_at(self: &std::sync::Arc<Self>, dev: &ID3D12Device5, need: u64, now: u64) -> Option<std::sync::Arc<UploadSlab>> {
        let need = align(need).max(256);
        let ceiling = need.saturating_mul(4).max(256 << 10);
        let mut should_wake = false;
        let hit = {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if g.first_active_present.is_none() {
                g.first_active_present = Some(now);
            }
            if let Some((idx, _)) = g
                .free
                .iter()
                .enumerate()
                .filter(|(_, e)| e.buf.size >= need && e.buf.size <= ceiling)
                .min_by_key(|(_, e)| (e.buf.size, std::cmp::Reverse(e.returned_present)))
            {
                let e = g.free.swap_remove(idx);
                g.bytes -= e.buf.size;
                self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
                if e.buf.size == 16 << 20 || e.buf.size == 4 << 20 {
                    let rem = g.free.iter().filter(|x| x.buf.size == e.buf.size).count();
                    should_wake = rem <= 1;
                }
                Some(e.buf)
            } else {
                None
            }
        };
        if let Some(s) = hit {
            if should_wake {
                self.wake_refill();
            }
            return Some(std::sync::Arc::new(UploadSlab {
                buf: Some(s.buf),
                ptr: s.ptr,
                va: s.va,
                size: s.size,
                pool: std::sync::Arc::clone(self),
            }));
        }
        let alloc = if need <= 4 << 20 { need.next_power_of_two().max(256 << 10) } else { need.next_multiple_of(4 << 20) };
        let _stage = stage::enter(stage::RT_ALLOC);
        let (hp, st) = upload_heap(dev);
        let buf = buffer_unzeroed(dev, &hp, alloc, false, st)?;
        UPLOAD_GROWTH.hit();
        let mut ptr = std::ptr::null_mut();
        if buf.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
            return host::stop!("rt: a pooled upload slab could not be mapped", None);
        }
        let va = buf.GetGPUVirtualAddress();
        if alloc == 16 << 20 || alloc == 4 << 20 {
            self.wake_refill();
        }
        Some(std::sync::Arc::new(UploadSlab {
            buf: Some(buf),
            ptr: ptr as *mut u8,
            va,
            size: alloc,
            pool: std::sync::Arc::clone(self),
        }))
    }

    fn give_back(&self, s: SendUpload) {
        self.give_back_at(s, decay_clock_ms(), ScratchPool::decay_on());
    }

    fn give_back_at(&self, s: SendUpload, now: u64, decay: bool) {
        let mut evicted = Vec::new();
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if g.free.len() < Self::MAX_SLABS && g.bytes.saturating_add(s.size) <= Self::MAX_BYTES {
                g.bytes += s.size;
                g.free.push(UploadEntry { buf: s, returned_present: now });
            } else {
                evicted.push(s);
            }
            if decay && g.bytes > Self::DECAY_FLOOR_BYTES && now.saturating_sub(g.last_trim_present) >= Self::DECAY_SCAN_INTERVAL_MS {
                Self::trim_locked(&mut g, now, Self::DECAY_FLOOR_BYTES, Self::DECAY_IDLE_MS, &mut evicted);
                self.last_trim_hint.store(g.last_trim_present, std::sync::atomic::Ordering::Relaxed);
            }
            self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
        }
        drop(evicted);
    }

    fn maybe_trim_idle(&self) {
        if !ScratchPool::decay_on() {
            return;
        }
        let now = decay_clock_ms();
        if self.bytes_hint.load(std::sync::atomic::Ordering::Relaxed) <= Self::DECAY_FLOOR_BYTES
            || now.saturating_sub(self.last_trim_hint.load(std::sync::atomic::Ordering::Relaxed)) < Self::DECAY_SCAN_INTERVAL_MS
        {
            return;
        }
        self.trim_idle_at(now, Self::DECAY_FLOOR_BYTES, Self::DECAY_IDLE_MS);
    }

    fn trim_idle_at(&self, now: u64, floor_bytes: u64, idle_presents: u64) {
        let mut evicted = Vec::new();
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            Self::trim_locked(&mut g, now, floor_bytes, idle_presents, &mut evicted);
            self.last_trim_hint.store(g.last_trim_present, std::sync::atomic::Ordering::Relaxed);
            self.bytes_hint.store(g.bytes, std::sync::atomic::Ordering::Relaxed);
        }
        drop(evicted);
    }

    fn trim_locked(g: &mut UploadPoolState, now: u64, floor_bytes: u64, idle_presents: u64, evicted: &mut Vec<SendUpload>) {
        let Some(active_since) = g.first_active_present else {
            return;
        };
        g.last_trim_present = now;
        if g.bytes <= floor_bytes {
            return;
        }
        let mut cands: Vec<(usize, u64, u64)> = g
            .free
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let effective = e.returned_present.max(active_since);
                (now.saturating_sub(effective) >= idle_presents).then_some((i, effective, e.buf.size))
            })
            .collect();
        if cands.is_empty() {
            return;
        }
        cands.sort_unstable_by_key(|&(_, eff, sz)| (eff, std::cmp::Reverse(sz)));
        let mut drop_flags = vec![false; g.free.len()];
        let mut remaining = g.bytes;
        let mut trimmed_count = 0u64;
        let mut trimmed_bytes = 0u64;
        for (idx, _, sz) in cands {
            if remaining <= floor_bytes {
                break;
            }
            drop_flags[idx] = true;
            remaining -= sz;
            trimmed_count += 1;
            trimmed_bytes += sz;
        }
        if trimmed_count == 0 {
            return;
        }
        let mut i = 0usize;
        let old = std::mem::take(&mut g.free);
        g.free.reserve(old.len() - trimmed_count as usize);
        for e in old {
            if drop_flags[i] {
                evicted.push(e.buf);
            } else {
                g.free.push(e);
            }
            i += 1;
        }
        g.bytes = remaining;
        UPLOAD_TRIMMED.add(trimmed_count);
        UPLOAD_TRIMMED_KB.add(trimmed_bytes >> 10);
    }
}

struct UploadSlab {
    buf: Option<ID3D12Resource>,
    ptr: *mut u8,
    va: u64,
    size: u64,
    pool: std::sync::Arc<UploadPool>,
}
unsafe impl Send for UploadSlab {}
unsafe impl Sync for UploadSlab {}

impl Drop for UploadSlab {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.give_back(SendUpload { buf, ptr: self.ptr, va: self.va, size: self.size });
        }
    }
}

/// Bump-allocating sub-allocator over [`UploadSlab`]s for read-only per-build/per-table upload
/// data (`flush_rows`, `snapshot`, `flush_registry`, and transient `write_images` fixed bytes).
/// Bytes carved from a slab are never overwritten until the slab's last `Arc` drops after every
/// referencing GPU fence completes.
struct UploadArena {
    cur: Option<(std::sync::Arc<UploadSlab>, u64)>,
    slab_min: u64,
}

impl UploadArena {
    fn new(slab_min: u64) -> Self {
        Self { cur: None, slab_min }
    }

    unsafe fn alloc(
        &mut self,
        dev: &ID3D12Device5,
        pool: &std::sync::Arc<UploadPool>,
        data: &[u8],
        retired: &mut Vec<std::sync::Arc<UploadSlab>>,
    ) -> Option<(std::sync::Arc<UploadSlab>, u64)> {
        let need = (data.len() as u64).max(16).next_multiple_of(16);
        if self.cur.as_ref().is_none_or(|(s, used)| s.size - *used < need) {
            let slab = pool.take(dev, need.max(self.slab_min))?;
            if let Some((old, _)) = self.cur.replace((slab, 0)) {
                retired.push(old);
            }
        }
        let (slab, used) = self.cur.as_mut().unwrap();
        let off = *used;
        if !data.is_empty() {
            std::ptr::copy_nonoverlapping(data.as_ptr(), slab.ptr.add(off as usize), data.len());
        }
        *used += need;
        Some((std::sync::Arc::clone(slab), slab.va + off))
    }
}

struct SendReadback {
    buf: ID3D12Resource,
    ptr: *mut u8,
    size: u64,
}
unsafe impl Send for SendReadback {}

/// Pool of persistently-mapped read-back buffers returned when the last `Arc<ReadbackBlock>` drops.
struct ReadbackPool {
    free: std::sync::Mutex<(Vec<SendReadback>, u64)>,
}

impl ReadbackPool {
    const MAX_BYTES: u64 = 16 << 20;
    const MAX_BUFS: usize = 512;

    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { free: std::sync::Mutex::new((Vec::new(), 0)) })
    }

    unsafe fn take(self: &std::sync::Arc<Self>, dev: &ID3D12Device5, need: u64) -> Option<std::sync::Arc<ReadbackBlock>> {
        let need = align(need).max(256);
        let ceiling = need.saturating_mul(4).max(4096);
        {
            let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((idx, _)) = g.0.iter().enumerate().filter(|(_, b)| b.size >= need && b.size <= ceiling).min_by_key(|(_, b)| b.size) {
                let b = g.0.swap_remove(idx);
                g.1 -= b.size;
                std::ptr::write_bytes(b.ptr, 0, need as usize);
                return Some(std::sync::Arc::new(ReadbackBlock {
                    buf: Some(b.buf),
                    ptr: b.ptr,
                    size: b.size,
                    pool: std::sync::Arc::clone(self),
                }));
            }
        }
        let alloc = need.next_power_of_two().max(4096);
        let m = mapped(dev, &heap(D3D12_HEAP_TYPE_READBACK), alloc, false, D3D12_RESOURCE_STATE_COPY_DEST)?;
        READBACK_GROWTH.hit();
        Some(std::sync::Arc::new(ReadbackBlock {
            buf: Some(m.buf),
            ptr: m.ptr,
            size: alloc,
            pool: std::sync::Arc::clone(self),
        }))
    }

    fn give_back(&self, b: SendReadback) {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if g.0.len() < Self::MAX_BUFS && g.1.saturating_add(b.size) <= Self::MAX_BYTES {
            g.1 += b.size;
            g.0.push(b);
        }
    }
}

/// Per-call read-back buffer holding slot 0 (instance misses u32) and slots `1..` (u64 compacted
/// sizes). Each `build_spans` call that writes postbuild/miss data owns its own pair of GPU and
/// read-back buffers so concurrent queues never race on shared state transitions or copies.
struct ReadbackBlock {
    buf: Option<ID3D12Resource>,
    ptr: *mut u8,
    size: u64,
    pool: std::sync::Arc<ReadbackPool>,
}
unsafe impl Send for ReadbackBlock {}
unsafe impl Sync for ReadbackBlock {}

impl Drop for ReadbackBlock {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.give_back(SendReadback { buf, ptr: self.ptr, size: self.size });
        }
    }
}

impl ReadbackBlock {
    fn buf(&self) -> &ID3D12Resource {
        self.buf.as_ref().expect("ReadbackBlock live")
    }
    unsafe fn read_u64(&self, slot: u32) -> u64 {
        std::ptr::read_volatile((self.ptr as *const u64).add(slot as usize))
    }
    /// The instance misses counted in the low half of `slot`.
    unsafe fn read_misses(&self, slot: u32) -> u32 {
        std::ptr::read_volatile((self.ptr as *const u32).add(2 * slot as usize))
    }
}

/// One call's slots of a read-back block awaiting GPU fence completion. Owned exclusively by
/// `Builder` (standalone tests) or the fence-completion callback (`drain_for_release`) so
/// `Structure` never pins the underlying `ID3D12Resource`. The calls of one list recording share
/// a block ([`Shared`]): each has its own entry here, with its own slots.
struct PendingReadback {
    rb: std::sync::Arc<ReadbackBlock>,
    any_patch: bool,
    /// The slot of the call's miss counter (its first slot).
    miss_slot: u32,
    misses_harvested: bool,
    /// The block's slots holding compacted sizes, and the cells they go to.
    compacted: Vec<(u32, std::sync::Arc<std::sync::atomic::AtomicU64>)>,
}

thread_local! {
    /// The list recording the calling thread's builder call records in (gfx's number; 0: not known).
    static RECORDING: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The calling thread's builder calls record in list recording `id` (gfx's `list_recording`) while
/// this lives: no other recording of any list has the number, and a buffer handed over for release
/// in it outlives all of it. Such calls share buffers ([`Shared`]); with no number (0) every call
/// takes its own.
pub struct InRecording(u64);

pub fn in_recording(id: u64) -> InRecording {
    InRecording(RECORDING.replace(id))
}

impl Drop for InRecording {
    fn drop(&mut self) {
        RECORDING.set(self.0);
    }
}

static SCRATCH_SHARED: host::Counter = host::Counter::new("rt: build calls whose scratch was their list recording's own (none taken from the pool)");
static POST_SHARED: host::Counter = host::Counter::new("rt: build calls whose size reports went into their list recording's own buffers (none taken from the pools)");

/// What the calls of one list recording share. Every build call begins with a barrier on all
/// unordered access, so on one list the builds of one call are done before the next call's begin:
/// the next call may use the same scratch. Its size reports go into further slots of one card
/// buffer and one read-back block. Each buffer was handed over for release when it was taken, in
/// its recording, so it stays until that recording has run; after that only another recording's
/// entry can name it.
struct Shared {
    recording: u64,
    /// The builds' scratch: its card address and bytes.
    scratch: Option<(u64, u64)>,
    /// The size reports' card buffer and read-back block, their slots (8 bytes each), and how
    /// many are taken.
    post: Option<(ID3D12Resource, std::sync::Arc<ReadbackBlock>, u32, u32)>,
}

/// One call's size reports: `slots` slots from `base` of a card buffer the builds write and of the
/// read-back block they are copied to.
struct Post {
    gpu: ID3D12Resource,
    rb: std::sync::Arc<ReadbackBlock>,
    base: u32,
    slots: u32,
    /// The call's own buffers (no recording known): the card buffer's capacity, to give it back.
    own: Option<u64>,
}

pub struct Builder {
    dev: ID3D12Device5,
    map: BTreeMap<u64, Structure>,
    scratch_pool: std::sync::Arc<ScratchPool>,
    upload_pool: std::sync::Arc<UploadPool>,
    upload_arena: UploadArena,
    header_arena: UploadArena,
    readback_pool: std::sync::Arc<ReadbackPool>,
    retired_uav: Vec<SendBuf>,
    retired_uploads: Vec<std::sync::Arc<UploadSlab>>,
    retired: Vec<ID3D12Resource>,
    /// Per-call read-back blocks awaiting GPU completion (`rt::release` hands them to
    /// `gfx::release_after_recorded_then` to harvest misses & compacted sizes and immediately
    /// recycle the `ReadbackBlock`; standalone tests keep them alive and harvest lazily).
    pending_readbacks: Vec<PendingReadback>,
    /// The buffers of the latest list recordings that made builder calls ([`in_recording`]).
    shared: Vec<Shared>,
    /// The per-geometry table: the processor's rows (free ranges reused), and the card's version,
    /// sub-allocated from a persistently-mapped upload slab (`GENERIC_READ`, immediately visible
    /// to every queue) and replaced on change.
    rows: Vec<GeometryEntry>,
    rows_free: Vec<(u32, u32)>,
    rows_changed: bool,
    geo: (std::sync::Arc<UploadSlab>, u64),
    /// The key snapshot the instance pass reads, in a pooled upload slab (`GENERIC_READ`,
    /// immediately visible to every queue regardless of command-list execution order), replaced
    /// on change: (slab, its address, rows).
    keys_last: Option<(std::sync::Arc<UploadSlab>, u64, u32)>,
    /// Reusable scratch buffer for `snapshot()` to avoid per-rebuild `Vec` heap allocations.
    snapshot_rows: Vec<[u64; 4]>,
    /// [0] structures that stay; [1] builds the game asked a compacted size of: it copies each to
    /// a compacted one and gives the memory to the next build, so they go together and their
    /// chunks empty. Both reuse freed ranges in place once the card's fence clears them.
    pool: [Pool; 2],
    /// Side-image pool for bottom-level console images that do not fit in the game's destination
    /// (such as rehydrated static world BLASes whose stored blob is smaller than our uncompressed
    /// 64-byte-per-triangle image). Mapped into `memdir` at `[0x18_0000_0000 .. 0x1E_0000_0000)`.
    side_images: Pool,
    /// 256 bytes of zeros in upload memory (`GENERIC_READ`), used to zero per-call miss counters.
    zeros: ID3D12Resource,
    /// 256 bytes of NaN: the inactive primitive a geometry left out becomes ([`valid::emptied`]).
    nan: Mapped,
    unpacked: Unpacked,
    /// Diag: why a destination holds no structure of ours (the last reason), for the sampled
    /// top levels' instances that name none.
    lost: std::collections::HashMap<u64, &'static str>,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// image.hlsl's passes: copy, vertices, compacted.
    image_pso: [ID3D12PipelineState; 3],
    /// The registry ([`images`]): top levels by game address to (game slot of our view, instance
    /// count); its card version (in a pooled upload slab, replaced on change), and whether it changed.
    registered: BTreeMap<u64, (u32, u32)>,
    registry: Option<std::sync::Arc<UploadSlab>>,
    registry_changed: bool,
    /// Top-level image headers and trees in upload memory (`GENERIC_READ`, immediately visible to
    /// every queue), sub-allocated out of `header_arena` by instance count.
    headers: std::collections::HashMap<u32, (std::sync::Arc<UploadSlab>, u64)>,
    /// A structure no ray hits, for instances naming one we never built; built synchronously once
    /// in `Builder::new` so it is complete on the card before any command list references it.
    empty: ID3D12Resource,
    /// Persistent `BELOW_NORMAL` background pre-warmer for pool spares and upload slabs.
    _prewarmer: Option<PrewarmerHandle>,
}
unsafe impl Send for Builder {}

fn heap(t: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() }
}

unsafe fn transition(list: &ID3D12GraphicsCommandList4, r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::transmute_copy(r),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    list.ResourceBarrier(&[b]);
}

/// A buffer, or None when the device refuses it (the run goes on: the work that needed it is
/// skipped, its structure reads empty).
unsafe fn buffer(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    buffer_with(dev, hp, D3D12_HEAP_FLAG_NONE, size, uav, state, true)
}

unsafe fn buffer_unzeroed(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    buffer_with(dev, hp, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, size, uav, state, true)
}

unsafe fn buffer_with(
    dev: &ID3D12Device5,
    hp: &D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    size: u64,
    uav: bool,
    state: D3D12_RESOURCE_STATES,
    on_frame_thread: bool,
) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    if on_frame_thread {
        host::frames::add_rt_alloc();
    }
    let _stage = stage::enter(stage::RT_ALLOC);
    let res = dev.CreateCommittedResource(hp, heap_flags, &desc, state, None, &mut r);
    let res = if res.is_err() && heap_flags != D3D12_HEAP_FLAG_NONE {
        dev.CreateCommittedResource(hp, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
    } else {
        res
    };
    if let Err(e) = res {
        host::log!("rt: buffer of {size} bytes refused by the device: {e}");
        return host::stop!("rt: the device refused a buffer", None);
    }
    let r = r?;
    mem::ledger::resource("rt: acceleration structures and scratch", &r);
    // Diag: a name the debug layer's messages carry (which buffer of ours a message is about).
    if cfg!(debug_assertions) {
        let kind = match hp.Type {
            D3D12_HEAP_TYPE_GPU_UPLOAD => "gpu-upload",
            D3D12_HEAP_TYPE_UPLOAD => "upload",
            D3D12_HEAP_TYPE_READBACK => "read-back",
            _ => "card",
        };
        let _ = r.SetName(&windows::core::HSTRING::from(format!("rt: {kind} buffer of {size} bytes{}", if uav { ", written by the card" } else { "" })));
    }
    Some(r)
}

/// CPU-written, GPU-read heap for RT upload slabs, geometry headers, and the RT registry:
/// ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` VRAM when supported and enabled, else L0 `UPLOAD`.
fn upload_heap(dev: &ID3D12Device5) -> (D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_STATES) {
    let Ok(d0) = windows::core::Interface::cast::<ID3D12Device>(dev) else {
        return (heap(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ);
    };
    let (hp, st, _) = mem::gpu_upload_heap(&d0);
    (hp, st)
}

unsafe fn mapped(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<Mapped> {
    let _stage = stage::enter(stage::RT_ALLOC);
    let buf = buffer(dev, hp, size, uav, state)?;
    let mut ptr = std::ptr::null_mut();
    if buf.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
        return host::stop!("rt: a buffer of ours could not be mapped", None);
    }
    std::ptr::write_bytes(ptr as *mut u8, 0, size as usize);
    Some(Mapped { buf, ptr: ptr as *mut u8 })
}

/// Insert `[off, off + len)` into a coalesced free-range map (`offset -> len`), merging any
/// adjacent left or right free neighbor.
fn insert_free(free: &mut BTreeMap<u64, u64>, mut off: u64, mut len: u64) {
    if len == 0 {
        return;
    }
    if let Some((&poff, &plen)) = free.range(..off).next_back() {
        if poff + plen == off {
            free.remove(&poff);
            off = poff;
            len += plen;
        }
    }
    if let Some(&nlen) = free.get(&(off + len)) {
        free.remove(&(off + len));
        len += nlen;
    }
    free.insert(off, len);
}

/// Find every existing key in a strictly non-overlapping interval map (`k1 + span1 <= k2`) whose
/// range `[k, k + span_of(v))` intersects `[key, end)` in `O(log N + K)` time instead of scanning
/// `..end`.
fn overlapping_keys<V>(map: &BTreeMap<u64, V>, key: u64, end: u64, span_of: impl Fn(&V) -> u64) -> Vec<u64> {
    let mut dead = Vec::new();
    if let Some((&pk, pv)) = map.range(..key).next_back() {
        if pk.saturating_add(span_of(pv)) > key {
            dead.push(pk);
        }
    }
    for (&k, _) in map.range(key..end) {
        dead.push(k);
    }
    dead
}

struct PoolChunk {
    buf: ID3D12Resource,
    va: u64,
    title_va: u64,
    size: u64,
    used: u64,
    free: BTreeMap<u64, u64>,
}

/// Card memory for structures or side images: large buffers carved at 256-byte alignment, with
/// fence-recycled in-chunk free-list reuse so long-lived allocations do not pin fragmented 64 MiB
/// chunks indefinitely. A chunk is released (after the card is past the lists recorded so far)
/// once nothing in it lives and it is no longer the tail chunk being carved.
static POOL_SPARES_WARMED: host::Counter = host::Counter::new("rt: pool chunks pre-warmed asynchronously off recording threads");
static POOL_SPARES_USED: host::Counter = host::Counter::new("rt: pool chunk allocations served from pre-warmed background spares");

struct Pool {
    chunks: Vec<Option<PoolChunk>>,
    head: u64,
    chunk_min: u64,
    state: D3D12_RESOURCE_STATES,
    heap_flags: D3D12_HEAP_FLAGS,
    /// Non-zero for the side-image pool: next unused title VA inside `memdir` (128 GiB window).
    next_title_va: u64,
    title_limit: u64,
    /// Ranges freed during the current call, waiting for `drain_for_release` to attach them to
    /// `gfx::release_after_recorded_then` before pushing into `recycled`.
    freed_pending: Vec<(usize, u64, u64)>,
    /// Empty side-image chunks' `(title_va, size)` awaiting GPU completion before `mem::clear_home`.
    clear_homes_pending: Vec<(u64, u64)>,
    /// Ranges whose GPU fence has completed and are safe to reuse in place.
    recycled: std::sync::Arc<std::sync::Mutex<Vec<(usize, u64, u64)>>>,
    /// Pre-warmed `chunk_min` card buffers allocated off recording threads so chunk growth never
    /// blocks `build_spans` in `CreateCommittedResource`.
    spare: std::sync::Arc<std::sync::Mutex<Vec<SendBuf>>>,
    spare_target: usize,
    warming: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Shared persistent pre-warmer signal when owned by `Builder` (zero OS thread spawns on roll).
    prewarmer: Option<std::sync::Arc<PrewarmSignal>>,
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.title_limit != 0 {
            for c in self.chunks.drain(..).flatten() {
                if c.title_va != 0 {
                    mem::clear_home(c.title_va as usize, c.size as usize);
                }
            }
            for (tva, sz) in self.clear_homes_pending.drain(..) {
                mem::clear_home(tva as usize, sz as usize);
            }
        }
    }
}

impl Pool {
    /// Each new acceleration-structure chunk holds at least 32 MiB.
    const AS_CHUNK: u64 = 32 << 20;
    /// Each new side-image chunk holds at least 32 MiB (64 KiB page aligned for `memdir`).
    const SIDE_CHUNK: u64 = 32 << 20;
    /// Unused title VA window inside `memdir`'s 128 GiB table (`[96 GiB .. 120 GiB)`).
    const SIDE_TITLE_BASE: u64 = 0x18_0000_0000;
    const SIDE_TITLE_LIMIT: u64 = 0x1E_0000_0000;

    fn new_as_with_spares(spare_target: usize) -> Self {
        Self {
            chunks: Vec::new(),
            head: 0,
            chunk_min: Self::AS_CHUNK,
            state: D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            heap_flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            next_title_va: 0,
            title_limit: 0,
            freed_pending: Vec::new(),
            clear_homes_pending: Vec::new(),
            recycled: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            spare: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            spare_target,
            warming: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            prewarmer: None,
        }
    }

    #[cfg(test)]
    fn new_as() -> Self {
        Self::new_as_with_spares(1)
    }

    fn new_side() -> Self {
        Self {
            chunks: Vec::new(),
            head: 0,
            chunk_min: Self::SIDE_CHUNK,
            state: D3D12_RESOURCE_STATE_COMMON,
            heap_flags: D3D12_HEAP_FLAG_NONE,
            next_title_va: Self::SIDE_TITLE_BASE,
            title_limit: Self::SIDE_TITLE_LIMIT,
            freed_pending: Vec::new(),
            clear_homes_pending: Vec::new(),
            recycled: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            spare: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            spare_target: 1,
            warming: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            prewarmer: None,
        }
    }

    /// Request asynchronous spare refill up to `spare_target`. When owned by `Builder`, wakes the
    /// persistent `BELOW_NORMAL` RT pre-warmer thread with zero OS thread spawns; standalone unit
    /// tests without a `Builder` fall back to a one-shot background thread.
    fn warm_spare(&self, dev: &ID3D12Device5) {
        use std::sync::atomic::Ordering::*;
        if self.spare_target == 0 {
            return;
        }
        if let Some(sig) = self.prewarmer.as_ref() {
            if self.spare.lock().unwrap_or_else(|e| e.into_inner()).len() < self.spare_target {
                sig.wake();
            }
            return;
        }
        if self.spare.lock().unwrap_or_else(|e| e.into_inner()).len() >= self.spare_target {
            return;
        }
        if self.warming.compare_exchange(false, true, AcqRel, Relaxed).is_err() {
            return;
        }
        let weak_spare = std::sync::Arc::downgrade(&self.spare);
        let warming = std::sync::Arc::clone(&self.warming);
        let dev_c = dev.clone();
        let chunk_min = self.chunk_min;
        let state = self.state;
        let heap_flags = self.heap_flags;
        let target = self.spare_target;
        let spawned = std::thread::Builder::new().name("rt-pool-warm".into()).spawn(move || {
            struct ClearWarm(std::sync::Arc<std::sync::atomic::AtomicBool>);
            impl Drop for ClearWarm {
                fn drop(&mut self) {
                    self.0.store(false, std::sync::atomic::Ordering::Release);
                }
            }
            let _guard = ClearWarm(warming);
            unsafe {
                let _ = windows::Win32::System::Threading::SetThreadPriority(
                    windows::Win32::System::Threading::GetCurrentThread(),
                    windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                );
            }
            while let Some(spare_arc) = weak_spare.upgrade() {
                if spare_arc.lock().unwrap_or_else(|e| e.into_inner()).len() >= target {
                    break;
                }
                drop(spare_arc);
                let Some(buf) = (unsafe { buffer_with(&dev_c, &heap(D3D12_HEAP_TYPE_DEFAULT), heap_flags, chunk_min, true, state, false) }) else {
                    break;
                };
                let Some(spare_arc) = weak_spare.upgrade() else {
                    break;
                };
                let mut g = spare_arc.lock().unwrap_or_else(|e| e.into_inner());
                if g.len() < target {
                    g.push(SendBuf { buf, size: chunk_min });
                    POOL_SPARES_WARMED.hit();
                } else {
                    break;
                }
            }
        });
        if spawned.is_err() {
            self.warming.store(false, Release);
        }
    }

    fn drain_recycled(&mut self) {
        let mut ready = self.recycled.lock().unwrap_or_else(|e| e.into_inner());
        for (k, off, size) in ready.drain(..) {
            if let Some(Some(c)) = self.chunks.get_mut(k) {
                insert_free(&mut c.free, off, size);
            }
        }
        // If the tail chunk is completely empty and all carved ranges have returned from GPU fences,
        // reset its bump cursor so it can serve fresh large allocations without retiring.
        if let Some(Some(c)) = self.chunks.last_mut() {
            if c.used == 0 && self.head != 0 && c.free.get(&0) == Some(&self.head) {
                self.head = 0;
                c.free.clear();
            }
        }
    }

    /// Take pending freed ranges and deferred `mem::clear_home` calls for fence-gated recycling.
    fn take_release_work(&mut self) -> (std::sync::Arc<std::sync::Mutex<Vec<(usize, u64, u64)>>>, Vec<(usize, u64, u64)>, Vec<(u64, u64)>) {
        (self.recycled.clone(), std::mem::take(&mut self.freed_pending), std::mem::take(&mut self.clear_homes_pending))
    }

    unsafe fn alloc(&mut self, dev: &ID3D12Device5, size: u64, retired: &mut Vec<ID3D12Resource>) -> Option<(usize, u64, u64, u64)> {
        self.drain_recycled();
        // First try best-fit reuse from any live chunk's fence-cleared free list.
        let mut best: Option<(usize, u64, u64)> = None;
        for (k, slot) in self.chunks.iter().enumerate() {
            let Some(c) = slot.as_ref() else { continue };
            for (&off, &len) in &c.free {
                if len >= size && best.map_or(true, |b| len < b.2) {
                    best = Some((k, off, len));
                    if len == size {
                        break;
                    }
                }
            }
            if best.is_some_and(|b| b.2 == size) {
                break;
            }
        }
        if let Some((k, off, len)) = best {
            let c = self.chunks[k].as_mut().unwrap();
            c.free.remove(&off);
            if len > size {
                c.free.insert(off + size, len - size);
            }
            c.used += size;
            POOL_REUSED.hit();
            let title_va = if c.title_va != 0 { c.title_va + off } else { 0 };
            return Some((k, off, c.va + off, title_va));
        }

        let fits = matches!(self.chunks.last(), Some(Some(c)) if self.head + size <= c.size);
        if !fits {
            let last = self.chunks.len().wrapping_sub(1);
            if matches!(self.chunks.last(), Some(Some(c)) if c.used == 0) {
                let dead = self.chunks[last].take().unwrap();
                if dead.title_va != 0 {
                    self.clear_homes_pending.push((dead.title_va, dead.size));
                }
                retired.push(dead.buf);
            }
            let n = if self.title_limit != 0 { size.max(self.chunk_min).next_multiple_of(1 << 16) } else { size.max(self.chunk_min) };
            let title_va = if self.title_limit != 0 {
                let mut tva = self.next_title_va;
                while tva + n <= self.title_limit && mem::registered_covering(tva, n).is_some() {
                    tva += n;
                }
                if tva + n > self.title_limit {
                    tva = Self::SIDE_TITLE_BASE;
                    while tva + n <= self.next_title_va && mem::registered_covering(tva, n).is_some() {
                        tva += n;
                    }
                    if tva + n > self.title_limit || mem::registered_covering(tva, n).is_some() {
                        return host::stop!("rt: side-image title VA window exhausted", None);
                    }
                }
                tva
            } else {
                0
            };
            let popped_spare = if n == self.chunk_min {
                self.spare.lock().unwrap_or_else(|e| e.into_inner()).pop().map(|sb| sb.buf)
            } else {
                None
            };
            let b = match popped_spare {
                Some(buf) => {
                    POOL_SPARES_USED.hit();
                    buf
                }
                None => buffer_with(dev, &heap(D3D12_HEAP_TYPE_DEFAULT), self.heap_flags, n, true, self.state, true)?,
            };
            self.warm_spare(dev);
            let va = b.GetGPUVirtualAddress();
            if title_va != 0 {
                mem::set_home(title_va as usize, n as usize, &b, 0);
                self.next_title_va = title_va + n;
                if cfg!(debug_assertions) || POOL_CHUNKS.get() < 4 {
                    host::log!("rt: a side-image pool chunk at card {va:#x}, title {title_va:#x} ({n:#x} bytes)");
                }
            } else if cfg!(debug_assertions) || POOL_CHUNKS.get() < 4 {
                host::log!("rt: a structure pool chunk at card address {va:#x} ({n:#x} bytes)");
            }
            self.chunks.push(Some(PoolChunk { buf: b, va, title_va, size: n, used: 0, free: BTreeMap::new() }));
            self.head = 0;
            POOL_CHUNKS.hit();
        }
        let k = self.chunks.len() - 1;
        let c = self.chunks[k].as_mut().unwrap();
        let off = self.head;
        let va = c.va + off;
        let title_va = if c.title_va != 0 { c.title_va + off } else { 0 };
        self.head += size;
        c.used += size;
        let should_prewarm = self.head >= c.size / 2;
        if should_prewarm {
            self.warm_spare(dev);
        }
        Some((k, off, va, title_va))
    }

    fn free(&mut self, k: usize, off: u64, size: u64, retired: &mut Vec<ID3D12Resource>) {
        let Some(c) = self.chunks[k].as_mut() else { return };
        c.used -= size;
        if c.used == 0 && k + 1 != self.chunks.len() {
            let dead = self.chunks[k].take().unwrap();
            if dead.title_va != 0 {
                self.clear_homes_pending.push((dead.title_va, dead.size));
            }
            retired.push(dead.buf);
        } else {
            self.freed_pending.push((k, off, size));
        }
    }
}

/// A slice of plain values as its bytes.
fn bytes<T: Copy>(x: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }
}

fn align(v: u64) -> u64 {
    (v + ALIGN - 1) & !(ALIGN - 1)
}

unsafe fn uav_barrier(list: &ID3D12GraphicsCommandList4) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
    };
    list.ResourceBarrier(&[b]);
}

static BUILD_NOTES: host::Counter = host::Counter::new("rt: builds handed to the card (the first 160 logged with every card address and size they name)");
static BUILD_NOTES_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Diag: one build as the card gets it, logged for the first 160: its destination, source and
/// scratch, and every range its geometry or instances name, by card address and length. A page
/// fault's address (the removal report, or the driver's own report) is looked up among these: in
/// a range, just past one, or in none (runs ao1, rt1, ru1: the card faulted in the second batch
/// of bottom-level builds at an address in no resource).
unsafe fn build_note(list: &ID3D12GraphicsCommandList4, d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, scratch: u64) {
    BUILD_NOTES.hit();
    if BUILD_NOTES_LOGGED.load(std::sync::atomic::Ordering::Relaxed) >= 160
        || BUILD_NOTES_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 160
    {
        return;
    }
    let i = &d.Inputs;
    let top = i.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    let mut text = format!(
        "rt: build {} on list {:p}: {} flags {:#x}, destination {:#x}, source {:#x}, scratch {:#x} (+{scratch:#x})",
        BUILD_NOTES.get(),
        windows::core::Interface::as_raw(list),
        if top { "top level" } else { "bottom level" },
        i.Flags.0,
        d.DestAccelerationStructureData,
        d.SourceAccelerationStructureData,
        d.ScratchAccelerationStructureData
    );
    if top {
        text += &format!("; {} instances at {:#x} (+{:#x})", i.NumDescs, i.Anonymous.InstanceDescs, i.NumDescs as u64 * 64);
    } else {
        for (k, g) in slice(i.Anonymous.pGeometryDescs, i.NumDescs).iter().enumerate().take(8) {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                let t = &g.Anonymous.Triangles;
                text += &format!(
                    "; geometry {k}: {} vertices of {} bytes (format {}) at {:#x} (+{:#x}), {} indices (format {}) at {:#x} (+{:#x}), transform {:#x}",
                    t.VertexCount,
                    t.VertexBuffer.StrideInBytes,
                    t.VertexFormat.0,
                    t.VertexBuffer.StartAddress,
                    t.VertexCount as u64 * t.VertexBuffer.StrideInBytes,
                    t.IndexCount,
                    t.IndexFormat.0,
                    t.IndexBuffer,
                    t.IndexCount as u64 * index_bytes(t.IndexFormat),
                    t.Transform3x4
                );
            } else {
                let a = &g.Anonymous.AABBs;
                text += &format!("; geometry {k}: {} boxes of {} bytes at {:#x}", a.AABBCount, a.AABBs.StrideInBytes, a.AABBs.StartAddress);
            }
        }
        if i.NumDescs > 8 {
            text += &format!("; and {} more", i.NumDescs - 8);
        }
    }
    host::log!("{text}");
}

unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 { &[] } else { std::slice::from_raw_parts(p, n as usize) }
}

/// The game's geometry descriptions, whichever layout it used.
unsafe fn game_geometry(inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> Vec<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let n = inputs.NumDescs;
    if inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
        slice(inputs.Anonymous.pGeometryDescs, n).to_vec()
    } else {
        slice(inputs.Anonymous.ppGeometryDescs, n).iter().map(|p| **p).collect()
    }
}

static INDEX_CHECKED: host::Counter = host::Counter::new("rt: geometries whose indices were read from the game's memory and all name a vertex within the count");
static INDEX_PAST: host::Counter = host::Counter::new("rt: geometries with an index at or past the vertex count the game names (the first 32 logged)");
static COUNT_RAISED: host::Counter = host::Counter::new("rt: geometries whose vertex count was raised to cover their largest index (the game's builder reads a vertex by its index, whatever the count)");
static INDEX_UNREAD: host::Counter = host::Counter::new("rt: geometries whose indices could not be read from the game's memory (not checked)");

/// DIAGNOSTIC `VICTORY_RT_INDEX_GUARD=1`: a geometry with an index past the vertex count the game
/// names is left empty, in place of the count raised to cover it.
fn index_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_INDEX_GUARD").as_deref() == Ok("1"))
}

/// The largest of `count` indices of `bytes` bytes each in `data`.
fn largest_index(data: &[u8], bytes: usize, count: usize) -> u32 {
    data.chunks_exact(bytes).take(count).map(|c| if bytes == 2 { u16::from_le_bytes([c[0], c[1]]) as u32 } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }).max().unwrap_or(0)
}

/// The largest index the index buffer at game address `at` holds, read from the game's own
/// memory. None when there is nothing to read or the bytes cannot be read (counted). Each
/// (address, count, format) is read once: a refit names the same indices again. One at or past
/// `vertices` is counted and the first are logged.
unsafe fn index_top(at: u64, format: DXGI_FORMAT, count: u32, vertices: u32) -> Option<u32> {
    let bytes = match format {
        DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R16_TYPELESS => 2usize,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS => 4,
        _ => return None,
    };
    if at == 0 || count == 0 {
        return None;
    }
    let _stage = stage::enter(stage::RT_UNPACK);
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<(u64, u32, usize), u32>>> = std::sync::Mutex::new(None);
    let key = (at, count, bytes);
    if let Some(&top) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)) {
        return Some(top);
    }
    let Some(data) = read_game(at, count as usize * bytes) else {
        INDEX_UNREAD.hit();
        return None;
    };
    let top = largest_index(&data, bytes, count as usize);
    if top >= vertices {
        if INDEX_PAST.hit() <= 32 {
            let low = data.chunks_exact(bytes).map(|c| if bytes == 2 { u16::from_le_bytes([c[0], c[1]]) as u32 } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }).min().unwrap_or(0);
            host::log!("rt: a geometry of {count} indices ({bytes} bytes each) at {at:#x} holds indices {low} to {top}, with {vertices} vertices named");
        }
    } else {
        INDEX_CHECKED.hit();
    }
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() < 1 << 16 {
        m.insert(key, top);
    }
    Some(top)
}

static STRIDE_HIGH: host::Counter = host::Counter::new("rt: geometry strides with bits above the ones the game's builder steps by (taken as it takes them)");
static TURNED: host::Counter = host::Counter::new("rt: triangle geometries with bit 15 of the stride set (a cluster stream's triangles turned round)");

/// The stride as the game's builder takes it, before anything sizes a range by it or the card
/// gets it (the PC takes all 64 bits). Boxes: the low 32 bits (the console's documentation of
/// the description). Triangles: the low 15 bits, and bit 15 says a cluster stream's triangles are
/// turned round ([`crate::packed::stride`]): returned.
unsafe fn stride32(d: &mut D3D12_RAYTRACING_GEOMETRY_DESC) -> bool {
    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        let s = &mut d.Anonymous.Triangles.VertexBuffer.StrideInBytes;
        let (stride, turned) = crate::packed::stride(*s);
        if *s != stride {
            if turned { TURNED.hit() } else { STRIDE_HIGH.hit() };
            *s = stride;
        }
        return turned;
    }
    let s = &mut d.Anonymous.AABBs.AABBs.StrideInBytes;
    if *s > u32::MAX as u64 {
        STRIDE_HIGH.hit();
        *s &= u32::MAX as u64;
    }
    false
}

static DIRECT_READS: host::Counter = host::Counter::new("rt: game memory reads served by direct copy via mem::source_regions (ReadProcessMemory skipped)");
static POOL_DIRECT_READS: host::Counter = host::Counter::new("rt: game memory reads served via mem::read_mapped_bytes (streaming/section direct copy, ReadProcessMemory skipped)");
static REFIT_ZERO_COPY_HASH: host::Counter = host::Counter::new("rt: packed geometry refit hashes verified in-place without copy or ReadProcessMemory");

/// Translate a streaming-pool GPU window address to its CPU-window twin when applicable.
#[inline]
fn game_cpu_addr(at: u64) -> u64 {
    match mem::pool_windows() {
        Some(w) if at >= w.gpu as u64 && at - (w.gpu as u64) < w.window as u64 => w.cpu as u64 + (at - w.gpu as u64),
        _ => at,
    }
}

/// Copy `dst.len()` bytes of the game's memory at game address `at` into `dst`, preferring
/// zero-syscall direct reads through `mem`'s permanent per-section views (`read_mapped_bytes`)
/// and persistent committed-region cache (`is_direct_readable`), falling back to
/// `ReadProcessMemory` only for uncached or non-section memory.
unsafe fn read_game_into(at: u64, dst: &mut [u8]) -> bool {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows::Win32::System::Threading::GetCurrentProcess;
    if dst.is_empty() {
        return true;
    }
    let cpu = game_cpu_addr(at);
    let _stage = stage::enter(stage::RT_READ);
    if mem::read_mapped_bytes(at as usize, dst) || (cpu != at && mem::read_mapped_bytes(cpu as usize, dst)) {
        POOL_DIRECT_READS.hit();
        return true;
    }
    if mem::is_direct_readable(cpu as usize, dst.len()) {
        // SAFETY: `mem::is_direct_readable` verified committed, readable, non-WC memory in a
        // persistent `mem`-tracked region outside the dynamic streaming-pool windows.
        std::ptr::copy_nonoverlapping(cpu as *const u8, dst.as_mut_ptr(), dst.len());
        DIRECT_READS.hit();
        return true;
    }
    let mut got = 0usize;
    // SAFETY: a copy by the kernel into our own buffer; an unreadable source fails the call.
    ReadProcessMemory(GetCurrentProcess(), cpu as *const _, dst.as_mut_ptr() as *mut _, dst.len(), Some(&mut got)).is_ok() && got == dst.len()
}

/// Compute `hash128` over `len` bytes of game memory at `at`, hashing in-place directly out of
/// `mem`'s permanent per-section views (`visit_mapped_bytes`) or persistent committed memory with
/// zero copies and zero syscalls; falls back to `ReadProcessMemory` into `scratch` otherwise.
unsafe fn hash_game_in_place(at: u64, len: usize, scratch: &mut Vec<u8>) -> Option<(u64, u64)> {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return Some(hash128(&[]));
    }
    let cpu = game_cpu_addr(at);
    let _stage = stage::enter(stage::RT_READ);
    let mut h = Hash128::new(len);
    if mem::visit_mapped_bytes(at as usize, len, |s| h.update(s)) {
        REFIT_ZERO_COPY_HASH.hit();
        return Some(h.finish());
    }
    if cpu != at {
        let mut h2 = Hash128::new(len);
        if mem::visit_mapped_bytes(cpu as usize, len, |s| h2.update(s)) {
            REFIT_ZERO_COPY_HASH.hit();
            return Some(h2.finish());
        }
    }
    if mem::is_direct_readable(cpu as usize, len) {
        // SAFETY: verified committed, readable, non-WC persistent `mem`-tracked region.
        let slice = std::slice::from_raw_parts(cpu as *const u8, len);
        REFIT_ZERO_COPY_HASH.hit();
        return Some(hash128(slice));
    }
    scratch.resize(len, 0);
    let mut got = 0usize;
    if ReadProcessMemory(GetCurrentProcess(), cpu as *const _, scratch.as_mut_ptr() as *mut _, len, Some(&mut got)).is_ok() && got == len {
        Some(hash128(scratch))
    } else {
        None
    }
}

/// `len` bytes of the game's memory at game address `at`, as the processor reads them (a
/// streaming-pool address through the pool's processor window). None when they cannot be read.
unsafe fn read_game(at: u64, len: usize) -> Option<Vec<u8>> {
    let mut data = vec![0u8; len];
    read_game_into(at, &mut data).then_some(data)
}

static UNPACKED_INDEX: host::Counter = host::Counter::new("rt: geometries whose cluster stream (index format R16_TYPELESS) was unpacked into 16-bit indices for the card");
static UNPACKED_VERTEX: host::Counter = host::Counter::new("rt: geometries whose quantized vertices (vertex format R32G32_FLOAT) were unpacked into floats for the card");
static UNPACKED_AGAIN: host::Counter = host::Counter::new("rt: packed geometry found unpacked on the card already (the same bytes at the same place: a refit)");
static UNPACK_REFUSED: host::Counter = host::Counter::new("rt: geometries left out: packed indices or vertices that could not be read or do not hold what the description counts");
static UNPACK_WRONG: host::Counter = host::Counter::new("rt: triangles of cluster streams made empty (a cluster or pool entry the stream does not hold)");
static PLAIN_SENT: host::Counter = host::Counter::new("rt: ranges a build reads with no card buffer at their address, sent to the card from the processor's memory");
static UNPACKED_BYTES: host::Counter = host::Counter::new("rt: bytes of unpacked geometry sent to the card");

/// Prior full unpacked slabs retained alongside the active slab so slab rollovers do not wipe
/// cached static geometry (`UNPACKED_KEPT_SLABS` × 16 MiB = 32 MiB warm history).
const UNPACKED_KEPT_SLABS: usize = 2;

/// Geometry the processor unpacked ([`crate::packed`]), where the card reads it: pooled
/// upload-heap slabs carved in order and never written again once carved. Keeps a small rolling
/// ring of prior slabs so refits stay cached across 16 MiB slab boundaries; evicted slabs return
/// to [`UploadPool`] once the card is past the lists recorded so far.
#[derive(Default)]
struct Unpacked {
    /// Active slab: `(slab_gen, slab, bytes carved)`.
    chunk: Option<(u64, std::sync::Arc<UploadSlab>, u64)>,
    /// Recently rolled slabs still pinned in `seen` (FIFO; capped at `UNPACKED_KEPT_SLABS`).
    kept: std::collections::VecDeque<(u64, std::sync::Arc<UploadSlab>)>,
    next_gen: u64,
    /// What live slabs hold: `(kind, game address, counts)` -> `(slab_gen, src_len, hash128,
    /// card_va, max_vertex_index)`.
    seen: std::collections::HashMap<(u8, u64, u64), (u64, usize, (u64, u64), u64, u32)>,
    /// Reusable read buffer for misses and fallback reads (zero per-call allocs).
    scratch: Vec<u8>,
    /// Reusable unpacked index buffer (zero per-geometry `Vec<u16>` allocs).
    scratch_u16: Vec<u16>,
    /// Reusable unpacked position buffer (zero per-geometry `Vec<f32>` allocs).
    scratch_f32: Vec<f32>,
}

const UNPACKED_CHUNK: u64 = 16 << 20;

/// What [`translate`] unpacks with: the store and what taking a slab needs.
struct Unpack<'a> {
    dev: &'a ID3D12Device5,
    pool: &'a std::sync::Arc<UploadPool>,
    store: &'a mut Unpacked,
    retired_uploads: &'a mut Vec<std::sync::Arc<UploadSlab>>,
}

/// Streaming 128-bit word-at-a-time content digest producing bit-exact results to [`hash128`]
/// across arbitrary chunk splits (for zero-copy refit validation over multi-page section views).
struct Hash128 {
    h1: u64,
    h2: u64,
    tail: [u8; 8],
    tail_len: usize,
}

impl Hash128 {
    const M1: u64 = 0x9E37_79B9_7F4A_7C15;
    const M2: u64 = 0xBF58_476D_1CE4_E5B9;
    const M3: u64 = 0x94D0_49BB_1331_11EB;

    #[inline]
    fn new(total_len: usize) -> Self {
        Self {
            h1: (total_len as u64).wrapping_mul(Self::M1) ^ 0xA076_1D64_78BD_642F,
            h2: (total_len as u64).wrapping_mul(Self::M2) ^ 0xE703_7ED1_A0B4_28DB,
            tail: [0u8; 8],
            tail_len: 0,
        }
    }

    #[inline]
    fn mix_word(&mut self, w: u64) {
        self.h1 = (self.h1 ^ w).wrapping_mul(Self::M1);
        self.h1 ^= self.h1 >> 31;
        self.h2 = (self.h2.rotate_left(17) ^ w.wrapping_mul(Self::M3)).wrapping_mul(Self::M2);
    }

    #[inline]
    fn update(&mut self, mut data: &[u8]) {
        if self.tail_len > 0 {
            let take = (8 - self.tail_len).min(data.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&data[..take]);
            self.tail_len += take;
            data = &data[take..];
            if self.tail_len == 8 {
                let w = u64::from_le_bytes(self.tail);
                self.tail_len = 0;
                self.mix_word(w);
            }
        }
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            self.mix_word(w);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    #[inline]
    fn finish(mut self) -> (u64, u64) {
        if self.tail_len > 0 {
            self.tail[self.tail_len..].fill(0);
            let w = u64::from_le_bytes(self.tail);
            self.h1 = (self.h1 ^ w).wrapping_mul(Self::M1);
            self.h2 = (self.h2.rotate_left(17) ^ w.wrapping_mul(Self::M3)).wrapping_mul(Self::M2);
        }
        self.h1 ^= self.h1 >> 30;
        self.h1 = self.h1.wrapping_mul(Self::M2);
        self.h1 ^= self.h1 >> 27;
        self.h1 = self.h1.wrapping_mul(Self::M3);
        self.h1 ^= self.h1 >> 31;
        self.h2 ^= self.h2 >> 30;
        self.h2 = self.h2.wrapping_mul(Self::M3);
        self.h2 ^= self.h2 >> 27;
        self.h2 = self.h2.wrapping_mul(Self::M1);
        self.h2 ^= self.h2 >> 31;
        (self.h1, self.h2)
    }
}

/// Fast 128-bit word-at-a-time content digest for RT geometry refit cache validation.
#[inline]
fn hash128(data: &[u8]) -> (u64, u64) {
    let mut h = Hash128::new(data.len());
    h.update(data);
    h.finish()
}

impl Unpack<'_> {
    /// Ensure active slab has room for `need` bytes, rolling slabs via `UploadPool` while
    /// retaining up to `UNPACKED_KEPT_SLABS` prior slabs in `seen` so static geometry stays hot.
    unsafe fn ensure_slab(&mut self, need: u64) -> Option<()> {
        if self.store.chunk.as_ref().map_or(true, |(_, s, used)| s.size - *used < need) {
            let size = need.max(UNPACKED_CHUNK);
            let slab = self.pool.take(self.dev, size)?;
            self.store.next_gen = self.store.next_gen.wrapping_add(1);
            let gen = self.store.next_gen;
            if let Some((old_gen, old_slab, _)) = self.store.chunk.replace((gen, slab, 0)) {
                self.store.kept.push_back((old_gen, old_slab));
                while self.store.kept.len() > UNPACKED_KEPT_SLABS {
                    if let Some((evicted_gen, evicted_slab)) = self.store.kept.pop_front() {
                        self.retired_uploads.push(evicted_slab);
                        self.store.seen.retain(|_, v| v.0 != evicted_gen);
                    }
                }
            }
        }
        Some(())
    }

    /// Copy `self.store.scratch_u16` onto the card without aliasing `&mut self.store`.
    unsafe fn put_u16(&mut self, key: (u8, u64, u64), src_len: usize, digest: (u64, u64), meta: u32) -> Option<u64> {
        let len = std::mem::size_of_val(self.store.scratch_u16.as_slice());
        let need = (len as u64).max(16).next_multiple_of(16);
        self.ensure_slab(need)?;
        let Unpacked { chunk, seen, scratch_u16, .. } = &mut *self.store;
        let (gen, slab, used) = chunk.as_mut().unwrap();
        let at = *used;
        std::ptr::copy_nonoverlapping(scratch_u16.as_ptr() as *const u8, slab.ptr.add(at as usize), len);
        *used += need;
        UNPACKED_BYTES.add(len as u64);
        let va = slab.va + at;
        seen.insert(key, (*gen, src_len, digest, va, meta));
        Some(va)
    }

    /// Copy `self.store.scratch_f32` onto the card without aliasing `&mut self.store`.
    unsafe fn put_f32(&mut self, key: (u8, u64, u64), src_len: usize, digest: (u64, u64)) -> Option<u64> {
        let len = std::mem::size_of_val(self.store.scratch_f32.as_slice());
        let need = (len as u64).max(16).next_multiple_of(16);
        self.ensure_slab(need)?;
        let Unpacked { chunk, seen, scratch_f32, .. } = &mut *self.store;
        let (gen, slab, used) = chunk.as_mut().unwrap();
        let at = *used;
        std::ptr::copy_nonoverlapping(scratch_f32.as_ptr() as *const u8, slab.ptr.add(at as usize), len);
        *used += need;
        UNPACKED_BYTES.add(len as u64);
        let va = slab.va + at;
        seen.insert(key, (*gen, src_len, digest, va, 0));
        Some(va)
    }

    /// Copy `self.store.scratch` onto the card without aliasing `&mut self.store`.
    unsafe fn put_scratch(&mut self, key: (u8, u64, u64), digest: (u64, u64)) -> Option<u64> {
        let len = self.store.scratch.len();
        let need = (len as u64).max(16).next_multiple_of(16);
        self.ensure_slab(need)?;
        let Unpacked { chunk, seen, scratch, .. } = &mut *self.store;
        let (gen, slab, used) = chunk.as_mut().unwrap();
        let at = *used;
        std::ptr::copy_nonoverlapping(scratch.as_ptr(), slab.ptr.add(at as usize), len);
        *used += need;
        UNPACKED_BYTES.add(len as u64);
        let va = slab.va + at;
        seen.insert(key, (*gen, len, digest, va, 0));
        Some(va)
    }

    /// The card address of plain 16-bit indices for the cluster stream at game address `at`
    /// (`triangles` of them), and the largest vertex they name. None: not readable, or not a
    /// stream holding that many triangles.
    unsafe fn indices(&mut self, at: u64, triangles: u32, turned: bool) -> Option<(u64, u32)> {
        let _stage = stage::enter(stage::RT_UNPACK);
        let key = (turned as u8, at, u64::from(triangles));
        // Refit fast path: hash directly in-place over mem's permanent section view (zero copy / zero syscall).
        if let Some(&(_, expected_len, cached_hash, va, top)) = self.store.seen.get(&key) {
            if hash_game_in_place(at, expected_len, &mut self.store.scratch) == Some(cached_hash) {
                UNPACKED_AGAIN.hit();
                return Some((va, top));
            }
        }
        let mut head = [0u8; 12];
        if !read_game_into(at, &mut head) {
            return None;
        }
        let (_, _, pool_at) = crate::packed::stream_head(&head)?;
        self.store.scratch.resize(pool_at, 0);
        if !read_game_into(at, &mut self.store.scratch) {
            return None;
        }
        let entries = crate::packed::pool_entries(&self.store.scratch, triangles as usize)?;
        let total_len = pool_at.checked_add(entries.checked_mul(2)?)?;
        self.store.scratch.resize(total_len, 0);
        if !read_game_into(at + pool_at as u64, &mut self.store.scratch[pool_at..]) {
            return None;
        }
        let digest = hash128(&self.store.scratch);
        let (top, wrong) = crate::packed::indices_into(&self.store.scratch, triangles as usize, turned, &mut self.store.scratch_u16)?;
        let n = u64::from(wrong.cluster + wrong.pool);
        if n != 0 {
            UNPACK_WRONG.add(n);
            if UNPACK_WRONG.get() - n < 16 {
                host::log!("rt: the cluster stream at {at:#x} ({triangles} triangles): {wrong:?} made empty");
            }
        }
        UNPACKED_INDEX.hit();
        Some((self.put_u16(key, total_len, digest, top)?, top))
    }

    /// The card address of a copy of the `len` bytes at game address `at`, as the processor holds
    /// them: for a range a build reads that no card buffer homes (the game's memory there is
    /// homed by nothing, or by a texture). None: not readable.
    unsafe fn plain(&mut self, at: u64, len: u64) -> Option<u64> {
        if len > 64 << 20 {
            return None;
        }
        let _stage = stage::enter(stage::RT_UNPACK);
        let n = len as usize;
        let key = (3, at, len);
        if let Some(&(_, clen, chash, va, _)) = self.store.seen.get(&key) {
            if clen == n && hash_game_in_place(at, n, &mut self.store.scratch) == Some(chash) {
                UNPACKED_AGAIN.hit();
                return Some(va);
            }
        }
        self.store.scratch.resize(n, 0);
        if !read_game_into(at, &mut self.store.scratch) {
            return None;
        }
        let digest = hash128(&self.store.scratch);
        PLAIN_SENT.hit();
        self.put_scratch(key, digest)
    }

    /// The card address of three floats a vertex for the `count` quantized vertices `stride`
    /// bytes apart at game address `at` (their header lies just before them). None: not readable.
    unsafe fn positions(&mut self, at: u64, stride: u64, count: u32) -> Option<u64> {
        let _stage = stage::enter(stage::RT_UNPACK);
        let hdr_at = at.checked_sub(crate::packed::HEADER as u64)?;
        let data_len = if count == 0 { 0 } else { (count as usize - 1).checked_mul(stride as usize)?.checked_add(8)? };
        let total_len = crate::packed::HEADER.checked_add(data_len)?;
        let key = (2, at, u64::from(count) << 32 | stride);
        if let Some(&(_, clen, chash, va, _)) = self.store.seen.get(&key) {
            if clen == total_len && hash_game_in_place(hdr_at, total_len, &mut self.store.scratch) == Some(chash) {
                UNPACKED_AGAIN.hit();
                return Some(va);
            }
        }
        self.store.scratch.resize(total_len, 0);
        // Header lies immediately before the vertex data: read both in one contiguous read.
        if !read_game_into(hdr_at, &mut self.store.scratch) {
            return None;
        }
        let digest = hash128(&self.store.scratch);
        crate::packed::positions_into(
            &self.store.scratch[..crate::packed::HEADER],
            &self.store.scratch[crate::packed::HEADER..],
            stride as usize,
            count as usize,
            &mut self.store.scratch_f32,
        )?;
        UNPACKED_VERTEX.hit();
        self.put_f32(key, total_len, digest)
    }
}

static GAME_GEOMETRY: host::Counter = host::Counter::new("rt: triangle geometries the game named in builds");

/// The game's geometry with every address moved to its home. A geometry whose addresses have
/// no home is left empty (its index keeps its place). Returns the table entries and the misses.
unsafe fn translate(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home, nan: u64, unpack: &mut Unpack) -> (Vec<GeometryEntry>, u32) {
    let mut entries = Vec::with_capacity(g.len());
    let mut missing = 0;
    for d in g.iter_mut() {
        // Diag: the first geometries as the game names them, before anything is changed.
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && GAME_GEOMETRY.hit() <= 64 {
            let t = &d.Anonymous.Triangles;
            host::log!(
                "rt: a geometry as the game names it: flags {:#x}, index format {} count {} at {:#x}, vertex format {} count {} stride {:#x} at {:#x}, transform {:#x}",
                d.Flags.0,
                t.IndexFormat.0,
                t.IndexCount,
                t.IndexBuffer,
                t.VertexFormat.0,
                t.VertexCount,
                t.VertexBuffer.StrideInBytes,
                t.VertexBuffer.StartAddress,
                t.Transform3x4
            );
        }
        d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(d.Flags.0 & 3);
        let turned = stride32(d);
        // The two forms only the game's builder reads (`packed`), by the formats that name them
        // there, before those become the PC's.
        let triangles = d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        let clustered = triangles && d.Anonymous.Triangles.IndexFormat == DXGI_FORMAT_R16_TYPELESS && d.Anonymous.Triangles.IndexBuffer != 0;
        let quantized = triangles && d.Anonymous.Triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT && d.Anonymous.Triangles.VertexBuffer.StartAddress != 0;
        // The PC's formats first (they size the index range); none: left out, named.
        let formed = valid::form(d);
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            let t = &mut d.Anonymous.Triangles;
            entries.push(GeometryEntry {
                vertex_buffer: t.VertexBuffer.StartAddress,
                vertex_stride: t.VertexBuffer.StrideInBytes as u32,
                vertex_format: t.VertexFormat.0 as u32,
                index_buffer: t.IndexBuffer,
                index_format: t.IndexFormat.0 as u32,
                vertex_count: t.VertexCount,
                index_count: t.IndexCount,
                flags: d.Flags.0 as u32,
                transform: t.Transform3x4,
            });
            // Diag, and a guard on a switch: the largest index the game's own bytes hold against
            // the vertex count the description gives. The card reads vertex[index] with no bound.
            // Packed forms: unpacked by the processor from the game's memory into bytes of ours
            // on the card (already a card address: no home is looked up for them).
            let mut refused = false;
            // The largest vertex the indices name. The game's builder reads a vertex by its index
            // and is told no vertex count at all (its kernels' constants hold none), so the game
            // names counts below its indices (a part of a larger buffer); the card is told a count
            // that covers them, and the range looked up below is that long.
            let named = t.VertexCount;
            let mut top = None;
            let ib_ours = if clustered && formed {
                t.IndexCount -= t.IndexCount % 3;
                let found = unpack.indices(t.IndexBuffer, t.IndexCount / 3, turned);
                refused |= found.is_none();
                top = found.map(|f| f.1).filter(|_| t.IndexCount != 0);
                if top.is_some_and(|i| i >= named) {
                    INDEX_PAST.hit();
                }
                found.map(|f| f.0)
            } else {
                if formed && !clustered {
                    top = index_top(t.IndexBuffer, t.IndexFormat, t.IndexCount, named);
                }
                None
            };
            let past = top.is_some_and(|i| i >= named);
            if past && !index_guard() {
                COUNT_RAISED.hit();
                t.VertexCount = top.unwrap() + 1;
            }
            let vb_ours = if quantized && formed && !refused {
                let va = unpack.positions(t.VertexBuffer.StartAddress, t.VertexBuffer.StrideInBytes, t.VertexCount);
                refused |= va.is_none();
                if va.is_some() {
                    t.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                    t.VertexBuffer.StrideInBytes = 12;
                }
                va
            } else {
                None
            };
            // A range with no card buffer at its address (no home, a texture's, a shorter one) is
            // sent from the processor's memory: what the card writes has a buffer's home.
            let mut at = |a: u64, len: u64| home(a, len).or_else(|| unpack.plain(a, len));
            let vb = if refused { None } else { vb_ours.or_else(|| at(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes)) };
            let ib = if refused {
                None
            } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
                Some(0)
            } else {
                ib_ours.or_else(|| at(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)))
            };
            let (vb, ib) = if past && index_guard() { (None, None) } else { (vb, ib) };
            let tr = if t.Transform3x4 == 0 {
                Some(0)
            } else if mem::is_coherent_pool(t.Transform3x4) {
                // Coherent pool is CPU-cached RAM; copy 48-byte transforms into GPU_UPLOAD unpack
                // storage instead of opening 2 MiB PC slabs for 48 bytes.
                unpack.plain(t.Transform3x4, 48).or_else(|| home(t.Transform3x4, 48))
            } else {
                at(t.Transform3x4, 48)
            };
            match (vb, ib, tr) {
                _ if !formed => valid::emptied(d, nan),
                _ if refused => {
                    UNPACK_REFUSED.hit();
                    valid::emptied(d, nan);
                }
                (Some(vb), Some(ib), Some(tr)) => {
                    t.VertexBuffer.StartAddress = vb;
                    t.IndexBuffer = ib;
                    t.Transform3x4 = tr;
                    valid::geometry(d, nan);
                }
                _ => {
                    missing += 1;
                    valid::emptied(d, nan);
                }
            }
        } else {
            let a = &mut d.Anonymous.AABBs;
            entries.push(GeometryEntry { vertex_buffer: a.AABBs.StartAddress, vertex_stride: a.AABBs.StrideInBytes as u32, vertex_count: a.AABBCount as u32, flags: d.Flags.0 as u32, ..Default::default() });
            match home(a.AABBs.StartAddress, a.AABBCount * a.AABBs.StrideInBytes) {
                Some(va) => {
                    a.AABBs.StartAddress = va;
                    valid::geometry(d, nan);
                }
                None => {
                    missing += 1;
                    valid::emptied(d, nan);
                }
            }
        }
    }
    GEOM_MISSING.add(missing as u64);
    (entries, missing)
}

/// One build as it will be recorded.
struct Planned {
    desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    _geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    post: Vec<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>,
    /// The game's compacted-size request, emitted after the builds: a build may ask for each
    /// type once, and that one is ours.
    emit: Option<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>,
    /// Whether this build writes our compacted-size slot.
    ours: bool,
    scratch: u64,
    /// Top level: (game instance descriptions' home, count, our per-instance table VA).
    patch: Option<(u64, u32, u64)>,
    /// Game VAs of postbuild/emit destinations written by this build, so `gfx::writers` tracks
    /// writes that land inside a streaming window part.
    post_game_vas: Vec<u64>,
    key: u64,
    image: Option<ImagePlan>,
}

/// Whether an RT image may be written in-place into `res`: bottom-level images never write into
/// streaming window parts (which are owned by `stream`'s copy queue for `UpdateTileMappings` and
/// `CopyBufferRegion`), routing instead to `side_images` to eliminate cross-queue write hazards.
#[inline]
fn allow_in_place_image(tlas: bool, res: &ID3D12Resource) -> bool {
    if !tlas && gfx::is_window_part(res) {
        SIDE_IMAGES_WIN.hit();
        return false;
    }
    true
}

impl Builder {
    /// None (the run goes on with no builder: every structure reads empty) when the device
    /// refuses our programs or buffers.
    pub fn new(dev: ID3D12Device5) -> Option<Builder> {
        unsafe {
            let compile = |src: &str, entry: windows::core::PCSTR| -> Option<ID3DBlob> {
                let mut code: Option<ID3DBlob> = None;
                let mut err: Option<ID3DBlob> = None;
                if D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("rt"), None, None, entry, s!("cs_5_1"), 0, 0, &mut code, Some(&mut err)).is_err() {
                    let e = err.map(|e| String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned());
                    host::log!("rt: {}: {e:?}", entry.display());
                    return host::stop!("rt: a shader of the builder's did not compile", None);
                }
                code
            };
            let p = |t, reg| D3D12_ROOT_PARAMETER {
                ParameterType: t,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            // 0 constants b0, 1-3 t0-t2, 4-7 u0-u3 (`P_*`).
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 12 } },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                p(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                p(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                p(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
                p(D3D12_ROOT_PARAMETER_TYPE_UAV, 3),
            ];
            let rs = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            if D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).is_err() {
                return host::stop!("rt: the builder's root signature was refused", None);
            }
            let blob = blob?;
            let Ok(root) = dev.CreateRootSignature::<ID3D12RootSignature>(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())) else {
                return host::stop!("rt: the builder's root signature was refused", None);
            };
            let pso_of = |code: Option<ID3DBlob>| -> Option<ID3D12PipelineState> {
                let code = code?;
                let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                    ..Default::default()
                };
                let pso = dev.CreateComputePipelineState::<ID3D12PipelineState>(&pd);
                drop(std::mem::ManuallyDrop::into_inner(pd.pRootSignature));
                match pso {
                    Ok(p) => Some(p),
                    Err(_) => host::stop!("rt: a program of the builder's was refused by the device", None),
                }
            };
            let pso = pso_of(compile(include_str!("patch.hlsl"), s!("main")))?;
            let image = include_str!("image.hlsl");
            let [a, b, c] = [s!("copy"), s!("vertices"), s!("compacted")].map(|e| pso_of(compile(image, e)));
            let image_pso = [a?, b?, c?];
            let empty = build_empty_sync(&dev, &root, [&pso, &image_pso[0], &image_pso[1], &image_pso[2]])?;
            let (uhp, ust) = upload_heap(&dev);
            let zeros = mapped(&dev, &uhp, 256, false, ust)?.buf;
            let upload_pool = UploadPool::new();
            let mut upload_arena = UploadArena::new(4 << 20);
            let mut retired_uploads = Vec::new();
            let geo = upload_arena.alloc(&dev, &upload_pool, &[0u8; 256], &mut retired_uploads)?;
            let mut b = Builder {
                geo,
                zeros,
                nan: {
                    let m = mapped(&dev, &uhp, 256, false, ust)?;
                    std::slice::from_raw_parts_mut(m.ptr as *mut f32, 64).fill(f32::NAN);
                    m
                },
                unpacked: Unpacked::default(),
                lost: Default::default(),
                dev,
                map: BTreeMap::new(),
                scratch_pool: ScratchPool::new(),
                upload_pool,
                upload_arena,
                header_arena: UploadArena::new(256 << 10),
                readback_pool: ReadbackPool::new(),
                retired_uav: Vec::new(),
                retired_uploads,
                retired: Vec::new(),
                pending_readbacks: Vec::new(),
                shared: Vec::new(),
                rows: Vec::new(),
                rows_free: Vec::new(),
                rows_changed: false,
                keys_last: None,
                snapshot_rows: Vec::new(),
                pool: [Pool::new_as_with_spares(2), Pool::new_as_with_spares(1)],
                side_images: Pool::new_side(),
                root,
                pso,
                image_pso,
                registered: BTreeMap::new(),
                registry: None,
                // An empty registry first, so a program that traces always has one bound.
                registry_changed: images(),
                headers: Default::default(),
                empty,
                _prewarmer: None,
            };
            b.flush_registry();
            b.start_background_prewarm();
            Some(b)
        }
    }

    /// Start the single persistent `BELOW_NORMAL` RT pre-warmer thread: pre-warms AS/side-image
    /// spare chunks plus scratch, upload, and readback pools ahead of world entry, then sleeps on
    /// its condvar and refills pool spares + hot `UploadPool` tiers on demand with zero OS thread
    /// spawns on recording threads.
    fn start_background_prewarm(&mut self) {
        if std::env::var("VICTORY_RT_PREWARM").as_deref() == Ok("0") {
            return;
        }
        let sig = PrewarmSignal::new();
        self.pool[0].prewarmer = Some(std::sync::Arc::clone(&sig));
        self.pool[1].prewarmer = Some(std::sync::Arc::clone(&sig));
        self.side_images.prewarmer = Some(std::sync::Arc::clone(&sig));
        self.upload_pool.set_refill_signal(&sig);
        self._prewarmer = Some(PrewarmerHandle(std::sync::Arc::clone(&sig)));

        let dev_c = self.dev.clone();
        let weak_scratch = std::sync::Arc::downgrade(&self.scratch_pool);
        let weak_upload = std::sync::Arc::downgrade(&self.upload_pool);
        let weak_readback = std::sync::Arc::downgrade(&self.readback_pool);
        let pool_specs = [
            (
                std::sync::Arc::downgrade(&self.pool[0].spare),
                self.pool[0].chunk_min,
                self.pool[0].state,
                self.pool[0].heap_flags,
                self.pool[0].spare_target,
            ),
            (
                std::sync::Arc::downgrade(&self.pool[1].spare),
                self.pool[1].chunk_min,
                self.pool[1].state,
                self.pool[1].heap_flags,
                self.pool[1].spare_target,
            ),
            (
                std::sync::Arc::downgrade(&self.side_images.spare),
                self.side_images.chunk_min,
                self.side_images.state,
                self.side_images.heap_flags,
                self.side_images.spare_target,
            ),
        ];
        let _ = std::thread::Builder::new().name("rt-prewarmer".into()).spawn(move || unsafe {
            let _ = windows::Win32::System::Threading::SetThreadPriority(
                windows::Win32::System::Threading::GetCurrentThread(),
                windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
            );
            let closed = || sig.state.lock().unwrap_or_else(|e| e.into_inner()).1;
            let refill_pools = || {
                for (weak_spare, chunk_min, state, heap_flags, target) in &pool_specs {
                    loop {
                        if closed() {
                            return false;
                        }
                        let Some(spare_arc) = weak_spare.upgrade() else {
                            return false;
                        };
                        if spare_arc.lock().unwrap_or_else(|e| e.into_inner()).len() >= *target {
                            break;
                        }
                        drop(spare_arc);
                        let Some(buf) = buffer_with(&dev_c, &heap(D3D12_HEAP_TYPE_DEFAULT), *heap_flags, *chunk_min, true, *state, false) else {
                            break;
                        };
                        let Some(spare_arc) = weak_spare.upgrade() else {
                            return false;
                        };
                        let mut g = spare_arc.lock().unwrap_or_else(|e| e.into_inner());
                        if g.len() < *target {
                            g.push(SendBuf { buf, size: *chunk_min });
                            POOL_SPARES_WARMED.hit();
                        } else {
                            break;
                        }
                    }
                }
                true
            };

            // Phase 1: initial pool spares so the very first world-entry chunks hit spares.
            if !refill_pools() {
                return;
            }
            // Phase 2: one-time scratch, upload (4x16 MiB + 6x4 MiB + 4x256 KiB = 89 MiB), and readback boot pre-warm.
            const SCRATCH_TIERS: &[(u64, usize)] = &[
                (64 << 10, 64),
                (256 << 10, 24),
                (1 << 20, 12),
                (4 << 20, 4),
                (16 << 20, 1),
            ];
            for &(sz, count) in SCRATCH_TIERS {
                for _ in 0..count {
                    if closed() || weak_scratch.strong_count() == 0 {
                        return;
                    }
                    let Some(buf) = buffer_with(&dev_c, &heap(D3D12_HEAP_TYPE_DEFAULT), D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, sz, true, D3D12_RESOURCE_STATE_COMMON, false) else {
                        break;
                    };
                    let Some(sp) = weak_scratch.upgrade() else {
                        return;
                    };
                    sp.give_back(vec![SendBuf { buf, size: sz }]);
                }
            }
            let (uhp, ust) = upload_heap(&dev_c);
            const UPLOAD_BOOT_TIERS: &[u64] = &[
                16 << 20, 16 << 20, 16 << 20, 16 << 20,
                4 << 20, 4 << 20, 4 << 20, 4 << 20, 4 << 20, 4 << 20,
                256 << 10, 256 << 10, 256 << 10, 256 << 10,
            ];
            for &sz in UPLOAD_BOOT_TIERS {
                if closed() || weak_upload.strong_count() == 0 {
                    return;
                }
                let Some(buf) = buffer_with(&dev_c, &uhp, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, sz, false, ust, false) else {
                    break;
                };
                let mut ptr = std::ptr::null_mut();
                if buf.Map(0, None, Some(&mut ptr)).is_ok() && !ptr.is_null() {
                    let va = buf.GetGPUVirtualAddress();
                    let Some(up) = weak_upload.upgrade() else {
                        return;
                    };
                    up.give_back(SendUpload { buf, ptr: ptr as *mut u8, va, size: sz });
                    UPLOAD_SPARES_WARMED.hit();
                }
            }
            for _ in 0..64 {
                if closed() || weak_readback.strong_count() == 0 {
                    return;
                }
                let Some(buf) = buffer_with(&dev_c, &heap(D3D12_HEAP_TYPE_READBACK), D3D12_HEAP_FLAG_NONE, 4096, false, D3D12_RESOURCE_STATE_COPY_DEST, false) else {
                    break;
                };
                let mut ptr = std::ptr::null_mut();
                if buf.Map(0, None, Some(&mut ptr)).is_ok() && !ptr.is_null() {
                    std::ptr::write_bytes(ptr as *mut u8, 0, 4096);
                    let Some(rp) = weak_readback.upgrade() else {
                        return;
                    };
                    rp.give_back(SendReadback { buf, ptr: ptr as *mut u8, size: 4096 });
                }
            }

            // Phase 3: persistent demand-driven refill loop for pool spares and hot upload slabs.
            loop {
                {
                    let mut g = sig.state.lock().unwrap_or_else(|e| e.into_inner());
                    while !g.0 && !g.1 {
                        g = sig.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    if g.1 {
                        return;
                    }
                    g.0 = false;
                }
                if !refill_pools() {
                    return;
                }
                while let Some(sz) = weak_upload.upgrade().and_then(|up| up.next_refill_size()) {
                    if closed() {
                        return;
                    }
                    let Some(buf) = buffer_with(&dev_c, &uhp, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, sz, false, ust, false) else {
                        break;
                    };
                    let mut ptr = std::ptr::null_mut();
                    if buf.Map(0, None, Some(&mut ptr)).is_ok() && !ptr.is_null() {
                        let va = buf.GetGPUVirtualAddress();
                        let Some(up) = weak_upload.upgrade() else {
                            return;
                        };
                        up.give_back(SendUpload { buf, ptr: ptr as *mut u8, va, size: sz });
                        UPLOAD_SPARES_WARMED.hit();
                    }
                }
            }
        });
    }

    /// The registry's new version to the card (in a pooled upload slab the card reads, never
    /// written again: the old slab is retired after the lists recorded so far), if it changed.
    /// Header [count, 0, 0, 0], then 64 bytes a top level sorted by game address: address (2
    /// dwords), the game slot of our structure's view, the instance count, the image's address (2).
    unsafe fn flush_registry(&mut self) {
        if !std::mem::take(&mut self.registry_changed) {
            return;
        }
        let _stage = stage::enter(stage::RT_TABLES);
        let mut w: Vec<u32> = vec![self.registered.len() as u32, 0, 0, 0];
        for (&k, &(slot, n)) in &self.registered {
            w.extend([k as u32, (k >> 32) as u32, slot, n, k as u32, (k >> 32) as u32]);
            w.extend([0; 10]);
        }
        let Some((slab, va)) = self.upload_arena.alloc(&self.dev, &self.upload_pool, bytes(&w), &mut self.retired_uploads) else {
            self.registry_changed = true;
            return;
        };
        gfx::set_rt_table(va);
        if let Some(old) = self.registry.replace(slab) {
            self.retire_upload(old);
        }
        REGISTRY.hit();
    }

    /// A top level with its image written goes in the registry, with a view of our structure.
    unsafe fn register(&mut self, key: u64, count: u32) {
        let s = self.map.get_mut(&key).unwrap();
        let slot = match s.view {
            Some((va, slot)) if va == s.va => slot,
            _ => match gfx::structure_view(s.va) {
                Some(slot) => slot,
                None => {
                    NO_VIEW.hit();
                    return;
                }
            },
        };
        s.view = Some((s.va, slot));
        if self.registered.insert(key, (slot, count)) != Some((slot, count)) {
            self.registry_changed = true;
        }
    }

    fn unregister(&mut self, key: u64) {
        if self.registered.remove(&key).is_some() {
            self.registry_changed = true;
        }
    }

    /// The PC driver's own sizes for the game's inputs.
    pub fn prebuild(&self, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
        let mut i = *inputs;
        if i.Flags.0 & !BUILD_FLAGS != 0 {
            FLAGS_DROPPED.hit();
        }
        i.Flags.0 &= BUILD_FLAGS;
        // The PC's formats (gate6a's 1162: index format 53); a geometry with none counts as empty.
        let blas = i.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        let mut g = if blas { unsafe { game_geometry(&i) } } else { Vec::new() };
        if blas {
            for d in &mut g {
                unsafe {
                    // Sizes ask only counts of the card, but the query is checked like a build:
                    // the stride and the quantized form as the build will hand them over.
                    stride32(d);
                    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && d.Anonymous.Triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT {
                        d.Anonymous.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                        d.Anonymous.Triangles.VertexBuffer.StrideInBytes = 12;
                    }
                    if !valid::form(d) {
                        valid::emptied(d, self.nan.buf.GetGPUVirtualAddress());
                    }
                }
            }
            i.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            i.Anonymous.pGeometryDescs = g.as_ptr();
        }
        let mut info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO = Default::default();
        unsafe { self.sizes(&i, &mut info) };
        // The game sizes the destination from this: the image must fit there too.
        if images() {
            info.ResultDataMaxSizeInBytes = info.ResultDataMaxSizeInBytes.max(unsafe { image_shape(inputs) }.0);
        }
        info
    }

    /// The driver's sizes for inputs as the card will get them.
    unsafe fn sizes(&self, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, info: &mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) {
        let _stage = stage::enter(stage::RT_SIZES);
        self.dev.GetRaytracingAccelerationStructurePrebuildInfo(inputs, info);
    }

    /// Our structure's GPU address for a game destination address.
    pub fn structure(&self, game: u64) -> Option<u64> {
        self.map.get(&game).map(|s| s.va)
    }
    /// A top-level structure's per-instance table (`INSTANCE_ENTRY` bytes per instance).
    pub fn instance_table(&self, game: u64) -> Option<u64> {
        self.map.get(&game)?.instance_table.as_ref().map(|i| unsafe { i.0.GetGPUVirtualAddress() })
    }
    /// The per-geometry table (`GeometryEntry`), indexed by an instance's geometry base plus the
    /// committed geometry index. Flushes pending row updates lazily on demand so BLAS builds and
    /// compaction copies never pay for redundant full-table upload copies when no shader reads it.
    pub fn geometry_table(&mut self) -> u64 {
        unsafe { self.flush_rows() };
        self.geo.1
    }
    fn retire_upload(&mut self, slab: std::sync::Arc<UploadSlab>) {
        if self.retired_uploads.last().is_none_or(|prev| !std::sync::Arc::ptr_eq(prev, &slab)) {
            self.retired_uploads.push(slab);
        }
    }
    /// Buffers no longer ours to use; release them once the card is past the lists recorded so far.
    pub fn drain_retired(&mut self) -> Vec<ID3D12Resource> {
        let mut out = std::mem::take(&mut self.retired);
        out.extend(self.retired_uav.drain(..).map(|b| b.buf));
        self.retired_uploads.clear();
        self.pending_readbacks.clear();
        out
    }
    /// Live runtime release: retired one-shot buffers plus an optional fence-completion callback
    /// that recycles per-call UAV buffers back to `scratch_pool`, harvests per-call miss counts
    /// and compacted sizes into lightweight atomics before dropping `ReadbackBlock`s back to
    /// `readback_pool`, returns upload slabs to `upload_pool`, returns freed pool/side-image
    /// subranges to their coalescing free lists, and clears emptied side-image homes strictly
    /// after every list and queue referencing them has finished.
    pub fn drain_for_release(&mut self) -> (Vec<ID3D12Resource>, Option<Box<dyn FnOnce() + Send>>) {
        self.scratch_pool.maybe_trim_idle();
        self.upload_pool.maybe_trim_idle();
        let retired = std::mem::take(&mut self.retired);
        let uavs = std::mem::take(&mut self.retired_uav);
        let uploads = std::mem::take(&mut self.retired_uploads);
        let readbacks = std::mem::take(&mut self.pending_readbacks);
        let p0 = self.pool[0].take_release_work();
        let p1 = self.pool[1].take_release_work();
        let ps = self.side_images.take_release_work();
        if uavs.is_empty() && uploads.is_empty() && readbacks.is_empty() && p0.1.is_empty() && p1.1.is_empty() && ps.1.is_empty() && ps.2.is_empty() {
            return (retired, None);
        }
        let pool = self.scratch_pool.clone();
        let cb: Box<dyn FnOnce() + Send> = Box::new(move || {
            for pr in readbacks {
                if pr.any_patch && !pr.misses_harvested {
                    INST_NOT_FOUND.add(unsafe { pr.rb.read_misses(pr.miss_slot) } as u64);
                }
                for (slot, cell) in pr.compacted {
                    let sz = unsafe { pr.rb.read_u64(slot) };
                    if sz != 0 {
                        cell.store(sz, std::sync::atomic::Ordering::Release);
                    }
                }
                // `pr.rb` drops here. A call's own block returns to `ReadbackPool` at once; a
                // list recording's block returns when its other calls' entries and the
                // recording's `Shared` entry are gone too.
            }
            drop(uploads);
            pool.give_back(uavs);
            for (dst, ranges, clears) in [p0, p1, ps] {
                if !ranges.is_empty() {
                    dst.lock().unwrap_or_else(|e| e.into_inner()).extend(ranges);
                }
                for (tva, sz) in clears {
                    mem::clear_home(tva as usize, sz as usize);
                }
            }
        });
        (retired, Some(cb))
    }

    unsafe fn evict_overlapped(&mut self, k: u64, key: u64, span: u64, tlas: bool) {
        if EVICTED.hit() <= 16 {
            let s = &self.map[&k];
            host::log!("rt: the structure at {k:#x} (span {:#x}, {}) is evicted by one placed at {key:#x} (span {span:#x}, {})", s.span, if s.tlas { "top level" } else { "bottom level" }, if tlas { "top level" } else { "bottom level" });
        }
        if self.lost.len() < 1 << 16 {
            self.lost.insert(k, "evicted by a structure placed over its range");
        }
        self.drop_key(k);
    }

    /// Reclaim acceleration structures (and their side-pool images and geometry rows) whose game
    /// virtual memory was unmapped (`is_free == false`) or released (`is_free == true`).
    pub fn evict_unmapped(&mut self, ranges: &[(u64, u64, bool)]) {
        for &(va, len, is_free) in ranges {
            if len == 0 {
                continue;
            }
            let end = va.saturating_add(len);
            let dead = overlapping_keys(&self.map, va, end, |s| s.span);
            for k in dead {
                let stale = if is_free {
                    true
                } else if let Some(old_backing) = self.map[&k].backing {
                    let probe = va.max(k);
                    mem::mapped_page_backing(probe as usize).is_none()
                        || mem::mapped_page_backing(k as usize) != Some(old_backing)
                } else {
                    false
                };
                if stale {
                    EVICTED_UNMAPPED.hit();
                    if self.lost.len() < 1 << 16 {
                        self.lost.insert(k, "evicted when its game memory was unmapped or freed");
                    }
                    unsafe { self.drop_key(k) };
                }
            }
        }
    }

    /// The structure keyed at `key`, with room for `size` bytes: the one already there if it fits,
    /// else a new one, after evicting every structure whose game range meets [key, key + span).
    unsafe fn place(&mut self, key: u64, size: u64, span: u64, tlas: bool, short: bool) -> Option<&mut Structure> {
        let _stage = stage::enter(stage::RT_PLACE);
        let end = key.saturating_add(span.max(1));
        let backing = mem::mapped_page_backing(key as usize);
        let fits = matches!(self.map.get(&key), Some(s) if s.size >= size && s.tlas == tlas);
        if fits {
            // Preserve the strict non-overlapping interval invariant if `span` grew at `key`.
            let old_end = key.saturating_add(self.map[&key].span.max(1));
            if end > old_end {
                let dead: Vec<u64> = self
                    .map
                    .range((std::ops::Bound::Excluded(key), std::ops::Bound::Excluded(end)))
                    .map(|(&k, _)| k)
                    .collect();
                for k in dead {
                    self.evict_overlapped(k, key, span, tlas);
                }
            }
            let s = self.map.get_mut(&key).unwrap();
            s.span = span;
            s.backing = backing;
            return Some(s);
        }
        let dead = overlapping_keys(&self.map, key, end, |s| s.span);
        for k in dead {
            if k != key {
                self.evict_overlapped(k, key, span, tlas);
            } else {
                self.drop_key(k);
            }
        }
        self.lost.remove(&key);
        // Pre-size top-level structures with growth headroom so instance-count growth rarely
        // relocates `s.va` while an earlier command list is still recording against the registry,
        // without wasting megabytes per small top-level structure.
        let size = align(if tlas { size.saturating_add(size >> 1).max(64 << 10) } else { size });
        let (chunk, off, va, _) = self.pool[short as usize].alloc(&self.dev, size, &mut self.retired)?;
        self.map.insert(key, Structure { chunk, off, short, va, size, span, backing, tlas, updatable: false, geom: (0, 0), instance_table: None, compacted: None, image: None, view: None });
        if !tlas {
            self.keys_changed();
        }
        Some(self.map.get_mut(&key).unwrap())
    }

    /// The structure at `key` gone: its pool range, table rows, compacted-size ref, side image and
    /// registry entry freed, its buffers retired after the lists recorded so far.
    unsafe fn drop_key(&mut self, k: u64) {
        let Some(s) = self.map.remove(&k) else { return };
        self.geo_free(s.geom);
        self.unregister(k);
        self.pool[s.short as usize].free(s.chunk, s.off, s.size, &mut self.retired);
        if let Some((_, _, Some(side))) = s.image {
            self.side_images.free(side.chunk, side.off, side.size, &mut self.retired);
        }
        if let Some((tb, cap)) = s.instance_table {
            self.retired_uav.push(SendBuf { buf: tb, size: cap });
        }
        if !s.tlas {
            self.keys_changed();
        }
    }

    /// Diag: a few top levels' instance descriptions read from the game's memory: how many name a
    /// structure of ours, and why the others name none.
    unsafe fn sample_instances(&mut self, at: u64, n: u32) {
        if n < 64 || ![40, 200, 600, 1200, 2400].contains(&TOP_SAMPLED.hit()) {
            return;
        }
        let Some(d) = read_game(at, n as usize * 64) else { return };
        let mut why: BTreeMap<&'static str, (u32, u64)> = BTreeMap::new();
        let mut ours = 0;
        for i in d.chunks_exact(64) {
            let k = u64::from_le_bytes(i[56..64].try_into().unwrap());
            if self.map.contains_key(&k) {
                ours += 1;
            } else {
                let w = if k == 0 { "address 0" } else { self.lost.get(&k).copied().unwrap_or("never named as a destination of a build, copy or stored structure") };
                let e = why.entry(w).or_insert((0, k));
                e.0 += 1;
            }
        }
        host::log!("rt: a top level of {n} instances: {ours} name a structure of ours; the others: {}", why.iter().map(|(w, (c, k))| format!("{c} {w} (one at {k:#x})")).collect::<Vec<_>>().join("; "));
    }

    unsafe fn harvest_misses(&mut self) {
        // Only non-empty in standalone tests that do not call `drain_for_release`: harvest any
        // non-zero GPU-written miss counts without dropping `rb` prematurely (a concurrently
        // recorded list on another queue may not have been submitted yet).
        for pr in &mut self.pending_readbacks {
            if pr.any_patch && !pr.misses_harvested {
                let m = pr.rb.read_misses(pr.miss_slot);
                if m != 0 {
                    INST_NOT_FOUND.add(m as u64);
                    pr.misses_harvested = true;
                }
            }
        }
    }

    /// The calling thread's list recording's entry (the oldest of `KEPT` forgotten for a new
    /// one); None when the recording is not known.
    fn shared(&mut self) -> Option<&mut Shared> {
        const KEPT: usize = 16;
        let id = RECORDING.get();
        if id == 0 {
            return None;
        }
        match self.shared.iter().position(|s| s.recording == id) {
            Some(k) => self.shared.get_mut(k),
            None => {
                if self.shared.len() >= KEPT {
                    self.shared.remove(0);
                }
                self.shared.push(Shared { recording: id, scratch: None, post: None });
                self.shared.last_mut()
            }
        }
    }

    /// `bytes` of scratch for one call's builds: its card address. In a known list recording the
    /// recording's own scratch when it holds them (a larger one is taken when it does not, the
    /// old one staying until the recording has run); else a buffer of the call's own.
    unsafe fn scratch(&mut self, bytes: u64) -> Option<u64> {
        /// A recording's first scratch holds at least this, so its later calls fit.
        const FIRST: u64 = 1 << 20;
        /// A larger one is at least twice the last, up to this.
        const DOUBLED_TO: u64 = 64 << 20;
        let held = self.shared().map(|s| s.scratch);
        let want = match held {
            Some(Some((va, size))) if size >= bytes => {
                SCRATCH_SHARED.hit();
                return Some(va);
            }
            Some(Some((_, size))) => bytes.max((size * 2).min(DOUBLED_TO)),
            Some(None) => bytes.max(FIRST),
            None => bytes,
        };
        let (buf, cap) = self.scratch_pool.take(&self.dev, want)?;
        let va = buf.GetGPUVirtualAddress();
        self.retired_uav.push(SendBuf { buf, size: cap });
        if let Some(s) = self.shared() {
            s.scratch = Some((va, cap));
        }
        Some(va)
    }

    /// `slots` slots for one call's size reports. In a known list recording the next of the
    /// recording's own card buffer and read-back block (new ones when they are full, the old
    /// staying until the recording has run); else buffers of the call's own.
    unsafe fn post_slots(&mut self, slots: u32) -> Option<Post> {
        /// A recording's buffers hold at least this many slots.
        const SLOTS: u32 = 512;
        if let Some(Some((gpu, rb, room, taken))) = self.shared().map(|s| s.post.as_mut()) {
            if *taken + slots <= *room {
                let base = *taken;
                *taken += slots;
                POST_SHARED.hit();
                return Some(Post { gpu: gpu.clone(), rb: rb.clone(), base, slots, own: None });
            }
        }
        let known = RECORDING.get() != 0;
        let room = if known { slots.max(SLOTS) } else { slots };
        let bytes = (room as u64 * 8).max(256);
        let (gpu, cap) = self.scratch_pool.take(&self.dev, bytes)?;
        let Some(rb) = self.readback_pool.take(&self.dev, bytes) else {
            self.retired_uav.push(SendBuf { buf: gpu, size: cap });
            return None;
        };
        if !known {
            return Some(Post { gpu, rb, base: 0, slots, own: Some(cap) });
        }
        // The read-back block is held by the recording's entry and by each call's
        // `PendingReadback` until that call's slots are harvested.
        self.retired_uav.push(SendBuf { buf: gpu.clone(), size: cap });
        if let Some(s) = self.shared() {
            s.post = Some((gpu.clone(), rb.clone(), room, slots));
        }
        Some(Post { gpu, rb, base: 0, slots, own: None })
    }

    /// `span`: the game's reservation at the destination when known otherwise (rehydrate);
    /// `room`: what the destination holds for an image when the game did not size it from our
    /// prebuild answer (rehydrate).
    unsafe fn plan(&mut self, d: &BatchedDesc2, home: Home, span: Option<u64>, room: Option<u64>) -> Option<Planned> {
        let key = d.desc.DestAccelerationStructureData;
        let shape = images().then(|| image_shape(&d.desc.Inputs));
        let mut inputs = d.desc.Inputs;
        if inputs.Flags.0 & !BUILD_FLAGS != 0 {
            FLAGS_DROPPED.hit();
        }
        let mut flags = inputs.Flags.0 & BUILD_FLAGS;
        let tlas = inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        if d.stream_bytes != 0 {
            STREAMS.hit();
        }
        let mut post = Vec::new();
        let mut emit = None;
        let mut post_game_vas = Vec::new();
        let mut want_compact = false;
        for pb in slice(d.postbuild, d.num_postbuild) {
            let t = pb.InfoType;
            if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE
                || t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION
                || t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE
            {
                want_compact |= t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
                let bytes = if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION { 16 } else { 8 };
                match home(pb.DestBuffer, bytes) {
                    Some(va) => {
                        post_game_vas.push(pb.DestBuffer);
                        let pd = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: va, InfoType: t };
                        if t == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE { emit = Some(pd) } else { post.push(pd) }
                    }
                    None => {
                        POST_DEST_MISSING.hit();
                    }
                }
            } else {
                POST_TYPE_IGNORED.hit();
            }
        }
        let game_flags = flags;
        if want_compact {
            flags |= ALLOW_COMPACTION;
        }
        flags = role_flags(flags, tlas);

        let mut geoms = Vec::new();
        let mut entries = Vec::new();
        let mut patch_src = None;
        if tlas {
            if inputs.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY {
                INST_LAYOUT.hit();
                inputs.NumDescs = 0;
            } else if inputs.NumDescs != 0 {
                self.sample_instances(inputs.Anonymous.InstanceDescs, inputs.NumDescs);
                match home(inputs.Anonymous.InstanceDescs, inputs.NumDescs as u64 * 64) {
                    Some(va) => patch_src = Some(va),
                    None => {
                        INST_SRC_MISSING.hit();
                        inputs.NumDescs = 0;
                    }
                }
            }
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.Anonymous.InstanceDescs = 0;
        } else {
            geoms = game_geometry(&inputs);
            let nan = self.nan.buf.GetGPUVirtualAddress();
            entries = translate(
                &mut geoms,
                home,
                nan,
                &mut Unpack { dev: &self.dev, pool: &self.upload_pool, store: &mut self.unpacked, retired_uploads: &mut self.retired_uploads },
            )
            .0;
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.Anonymous.pGeometryDescs = geoms.as_ptr();
        }

        let src_key = d.desc.SourceAccelerationStructureData;
        let mut src_va = 0;
        let mut src_size = 0;
        let mut span = span;
        if flags & PERFORM_UPDATE != 0 {
            match self.map.get(&src_key) {
                Some(s) if s.updatable && s.tlas == tlas => {
                    src_va = s.va;
                    src_size = s.size;
                }
                _ => {
                    REFIT_REBUILT.hit();
                    flags &= !PERFORM_UPDATE;
                    // The game asked for a refit: what it holds at the destination is what it
                    // held before, not what a full build's sizes would have told it (a compacted
                    // copy is about half of that, and a span past it evicts the neighbours).
                    span = span.or(self.map.get(&key).map(|s| s.span));
                }
            }
        }
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags);
        let mut info = Default::default();
        self.sizes(&inputs, &mut info);
        // Always reserve at least what the driver reports for this build (`ResultDataMaxSizeInBytes`).
        // A compacted copy, rehydrated source, or growing top-level structure can have a recorded
        // slot smaller than `ResultDataMaxSizeInBytes`; sizing an out-of-place update from `src.size`
        // alone or blindly reusing an undersized in-place slot writes past the slot (D3D12 error 1158).
        // Promote undersized updates to a full build into a properly sized slot (preserving the
        // destination's game-address span on in-place relocation so game neighbors are never evicted).
        if flags & PERFORM_UPDATE != 0 && src_size < info.ResultDataMaxSizeInBytes.max(ALIGN) {
            REFIT_RELOCATED.hit();
            flags &= !PERFORM_UPDATE;
            src_va = 0;
            inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags);
            info = Default::default();
            self.sizes(&inputs, &mut info);
            if src_key == key {
                span = span.or(self.map.get(&key).map(|s| s.span));
            }
        }
        let update = flags & PERFORM_UPDATE != 0;
        let required = info.ResultDataMaxSizeInBytes.max(ALIGN);
        let size = if update && src_key != key { required.max(src_size) } else { required };
        let scratch = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        // What the game was told for its own inputs (it sized its allocation from that).
        let span = span.unwrap_or_else(|| {
            let told = if game_flags == flags {
                info.ResultDataMaxSizeInBytes
            } else {
                let mut g = inputs;
                g.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(game_flags & !PERFORM_UPDATE);
                let mut gi = Default::default();
                self.sizes(&g, &mut gi);
                gi.ResultDataMaxSizeInBytes
            };
            told.max(shape.as_ref().map_or(0, |s| s.0))
        });

        let n = inputs.NumDescs;
        let dev = self.dev.clone();
        let reuse_in_place = update && src_key == key && self.map.get(&key).is_some_and(|s| s.size >= size);
        let s = if reuse_in_place { self.map.get_mut(&key).unwrap() } else { self.place(key, size, span, tlas, want_compact)? };
        s.updatable = flags & ALLOW_UPDATE != 0;
        let (va, slot_size, slot_short, slot_chunk, slot_off, old_geom) = (s.va, s.size, s.short, s.chunk, s.off, s.geom);
        debug_assert!(
            slot_size >= info.ResultDataMaxSizeInBytes,
            "rt: destination slot ({slot_size:#x}) smaller than driver ResultDataMaxSizeInBytes ({:#x})",
            info.ResultDataMaxSizeInBytes
        );
        debug_assert!(
            self.pool[slot_short as usize].chunks[slot_chunk].as_ref().is_some_and(|c| slot_off + info.ResultDataMaxSizeInBytes <= c.size),
            "rt: destination build range [{slot_off:#x}, {:#x}) exceeds pool chunk",
            slot_off + info.ResultDataMaxSizeInBytes
        );
        let mut patch = None;
        if tlas {
            if let Some(src) = patch_src {
                // Dedicated per-build instance table (previous one retired until GPU finishes) so
                // overlapping frames/queues never overwrite each other's per-instance table.
                let (tb, tcap) = self.scratch_pool.take(&dev, (n as u64 * INSTANCE_ENTRY).max(256))?;
                let tva = tb.GetGPUVirtualAddress();
                let s = self.map.get_mut(&key).unwrap();
                if let Some((old, ocap)) = s.instance_table.replace((tb, tcap)) {
                    self.retired_uav.push(SendBuf { buf: old, size: ocap });
                }
                patch = Some((src, n, tva));
            }
        } else {
            let old = old_geom;
            let geom = if old.1 >= n {
                old
            } else {
                self.geo_free(old);
                self.keys_changed();
                (self.geo_alloc(n), n)
            };
            self.map.get_mut(&key).unwrap().geom = geom;
            let at = &mut self.rows[geom.0 as usize..geom.0 as usize + entries.len()];
            if bytes(at) != bytes(&entries) {
                at.copy_from_slice(&entries);
                self.rows_changed = true;
            }
        }
        if update { REFITS.hit() } else { BUILDS.hit() };
        let image = shape.and_then(|sh| self.image_plan(key, tlas, n, sh, &geoms, room));
        Some(Planned {
            desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: va, Inputs: inputs, SourceAccelerationStructureData: src_va, ScratchAccelerationStructureData: 0 },
            _geoms: geoms,
            post,
            emit,
            ours: want_compact,
            scratch,
            patch,
            post_game_vas,
            key,
            image,
        })
    }

    /// The image at `key` for a build of `n` instances (top level) or of `geoms` (bottom level,
    /// as translated: card addresses, emptied where memory was not found) with `shape`; None (and
    /// a top level out of the registry) when the destination cannot hold it. Bottom-level images
    /// that exceed a rehydrate blob's room or lack a writable buffer home at `key` are hosted in
    /// our `memdir`-mapped side-image pool and pointed to by `patch.hlsl` in each instance record.
    unsafe fn image_plan(&mut self, key: u64, tlas: bool, n: u32, shape: (u64, Vec<(u32, u32)>), geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], room: Option<u64>) -> Option<ImagePlan> {
        let _stage = stage::enter(stage::RT_IMAGE);
        let (bytes, shape) = shape;
        let bytes = if tlas { img::tlas_image_size(n) } else { bytes };
        let old_image = self.map[&key].image;
        let old_side = old_image.and_then(|(_, _, side)| side);
        let refuse = |b: &mut Self, c: &'static host::Counter| {
            c.hit();
            b.unregister(key);
            if let Some((_, _, side)) = b.map.get_mut(&key).unwrap().image.take() {
                if let Some(a) = side {
                    b.side_images.free(a.chunk, a.off, a.size, &mut b.retired);
                }
                if !tlas {
                    b.keys_changed();
                }
            }
            None
        };
        let fits_in_place = room.map_or(true, |r| r >= bytes);
        let in_place = if fits_in_place {
            crate::dest_home_res(key, bytes).filter(|(_, res)| allow_in_place_image(tlas, res))
        } else {
            None
        };
        let (dest, dest_res, side) = match in_place {
            Some((va, res)) => {
                if let Some(a) = old_side {
                    self.side_images.free(a.chunk, a.off, a.size, &mut self.retired);
                    if !tlas {
                        self.keys_changed();
                    }
                }
                (va, Some(res), None)
            }
            None if !tlas => {
                let need = align(bytes);
                let reuse = old_side.filter(|a| a.size >= need);
                let alloc = match reuse {
                    Some(a) => a,
                    None => {
                        if let Some(a) = old_side {
                            self.side_images.free(a.chunk, a.off, a.size, &mut self.retired);
                        }
                        let Some((chunk, off, card_va, title_va)) = self.side_images.alloc(&self.dev, need, &mut self.retired) else {
                            return refuse(self, if !fits_in_place { &IMAGE_NO_ROOM } else { &IMAGE_NO_HOME });
                        };
                        SIDE_IMAGES.hit();
                        self.keys_changed();
                        SideAlloc { chunk, off, card_va, title_va, size: need }
                    }
                };
                (alloc.card_va, None, Some(alloc))
            }
            None => {
                if let Some(r) = room.filter(|&r| r < bytes) {
                    crate::contract::found(crate::contract::Kind::ImageRoom, 1, || format!("rehydrate Dest {key:#x}: an image of {bytes:#x} bytes, the stored blob leaves {r:#x}"));
                    return refuse(self, &IMAGE_NO_ROOM);
                }
                crate::contract::found(crate::contract::Kind::ImageRoom, 0, || format!("Dest {key:#x}: an image of {bytes:#x} bytes, no card buffer with unordered access holding it"));
                return refuse(self, &IMAGE_NO_HOME);
            }
        };
        let sig = if tlas {
            1 << 63 | u64::from(n)
        } else {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            shape.hash(&mut h);
            h.finish() & !(1 << 63)
        };
        if !tlas && old_image.is_none() {
            self.keys_changed();
        }
        let new = old_image.map(|(os, ob, oside)| (os, ob, oside.map(|a| a.card_va))) != Some((sig, bytes, side.map(|a| a.card_va)));
        let fixed = new.then(|| {
            IMAGES.hit();
            if tlas {
                let len = img::instance_offset(n, 0);
                if let Some(&(_, hva)) = self.headers.get(&n) {
                    return Fixed::Card(hva, len);
                }
                let mut v = vec![0u8; len as usize];
                img::write_tlas_header(&mut v, n);
                Fixed::Bytes(v, Some(n))
            } else {
                let mut v = vec![0u8; img::first_triangle_byte(shape.len()) as usize];
                img::write_blas_root(&mut v, &shape);
                Fixed::Bytes(v, None)
            }
        });
        let s = self.map.get_mut(&key).unwrap();
        s.image = Some((sig, bytes, side));
        let mut verts = Vec::new();
        if !tlas {
            let mut node = img::first_triangle_byte(shape.len());
            for (g, (&(prims, flags), d)) in shape.iter().zip(geoms).enumerate() {
                if prims == 0 {
                    continue;
                }
                let mut k = [0u32; 12];
                k[0] = prims;
                k[7] = node as u32;
                k[8] = (g as u32) << 8 | (flags & 0x7F);
                let (mut vb, mut ib, mut tr) = (dest, dest, dest);
                let nan = self.nan.buf.GetGPUVirtualAddress();
                if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && d.Anonymous.Triangles.VertexBuffer.StartAddress != 0 && d.Anonymous.Triangles.VertexBuffer.StartAddress != nan {
                    let t = &d.Anonymous.Triangles;
                    if t.VertexBuffer.StrideInBytes >= 0x8000 {
                        IMAGE_STRIDE.hit();
                    }
                    if ![DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT].contains(&t.IndexFormat) {
                        IMAGE_INDEX_FORMAT.hit();
                    }
                    k[1] = t.VertexBuffer.StrideInBytes as u32;
                    k[2] = t.VertexFormat.0 as u32;
                    k[4] = (t.VertexBuffer.StartAddress & 3) as u32;
                    vb = t.VertexBuffer.StartAddress & !3;
                    if t.IndexFormat != DXGI_FORMAT_UNKNOWN {
                        k[3] = index_bytes(t.IndexFormat) as u32;
                        k[5] = (t.IndexBuffer & 3) as u32;
                        ib = t.IndexBuffer & !3;
                    }
                    if t.Transform3x4 != 0 {
                        k[6] = 1;
                        tr = t.Transform3x4;
                    }
                    k[9] = t.VertexCount;
                    k[10] = 1;
                }
                verts.push(Vert { k, vb, ib, tr });
                node += 64 * u64::from(prims);
            }
        }
        let records = (tlas && n != 0).then(|| dest + img::instance_offset(n, 0));
        Some(ImagePlan { dest, dest_res, fixed, verts, records, bytes })
    }

    /// The key snapshot no longer matches: the next instance pass makes a new one.
    fn keys_changed(&mut self) {
        if let Some((old, ..)) = self.keys_last.take() {
            self.retire_upload(old);
        }
    }

    /// `n` rows of the geometry table: the first free range that holds them, else new rows.
    // ponytail: first fit, no merging of neighbouring free ranges; a sorted free map if the
    // table's high-water mark keeps climbing over a session.
    fn geo_alloc(&mut self, n: u32) -> u32 {
        if let Some(k) = self.rows_free.iter().position(|f| f.1 >= n) {
            let (base, len) = self.rows_free[k];
            if len == n {
                self.rows_free.swap_remove(k);
            } else {
                self.rows_free[k] = (base + n, len - n);
            }
            return base;
        }
        let base = self.rows.len() as u32;
        self.rows.resize(self.rows.len() + n as usize, GeometryEntry::default());
        base
    }

    fn geo_free(&mut self, (base, n): (u32, u32)) {
        if n != 0 {
            self.rows_free.push((base, n));
        }
    }

    /// The geometry table's rows to the card, if any changed.
    unsafe fn flush_rows(&mut self) {
        if std::mem::take(&mut self.rows_changed) {
            let _stage = stage::enter(stage::RT_TABLES);
            let Some(g) = self.upload_arena.alloc(&self.dev, &self.upload_pool, bytes(&self.rows), &mut self.retired_uploads) else {
                self.rows_changed = true;
                return;
            };
            TABLE_VERSIONS.hit();
            let (old, _) = std::mem::replace(&mut self.geo, g);
            self.retire_upload(old);
        }
    }

    /// The sorted (game address, our address, geometry base) table of every bottom-level
    /// structure, made once per change in a pooled read-only upload slab (`GENERIC_READ`).
    unsafe fn snapshot(&mut self) -> Option<(u64, u32)> {
        if let Some((_, va, n)) = self.keys_last {
            return Some((va, n));
        }
        let _stage = stage::enter(stage::RT_TABLES);
        // With images, a bottom level without one is not listed: its instances get the empty
        // structure and mask 0 (counted), not candidates in a structure the game's walk would
        // test whatever bytes lie at the destination for.
        self.snapshot_rows.clear();
        let need_image = images();
        for (&k, s) in &self.map {
            if !s.tlas && (!need_image || s.image.is_some()) {
                let img_sh8 = s.image.and_then(|(_, _, side)| side.map(|a| a.title_va >> 8)).unwrap_or(0);
                self.snapshot_rows.push([k, s.va, s.geom.0 as u64, img_sh8]);
            }
        }
        let (slab, va) = self.upload_arena.alloc(&self.dev, &self.upload_pool, bytes(&self.snapshot_rows), &mut self.retired_uploads)?;
        TABLE_VERSIONS.hit();
        let at = (va, self.snapshot_rows.len() as u32);
        if let Some((old, ..)) = self.keys_last.replace((slab, at.0, at.1)) {
            self.retire_upload(old);
        }
        Some(at)
    }

    /// One batched build call: each description is one build or refit, in order. Returns whether
    /// the list's compute state was changed (the instance pass ran).
    pub unsafe fn build_batched(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home) -> bool {
        self.build_spans(list, descs, home, None, None)
    }

    unsafe fn build_spans(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home, span: Option<u64>, rooms: Option<&[u64]>) -> bool {
        self.harvest_misses();
        let plans: Vec<Planned> = descs.iter().enumerate().filter_map(|(i, d)| self.plan(d, home, span, rooms.map(|r| r[i]))).collect();
        if plans.is_empty() {
            self.flush_registry();
            return false;
        }
        for p in &plans {
            if p.image.is_some() && p.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL && self.map.contains_key(&p.key) {
                self.register(p.key, p.desc.Inputs.NumDescs);
            }
        }
        let _stage = stage::enter(stage::RT_RECORD);
        let total: u64 = plans.iter().map(|p| align(p.scratch)).sum();
        let Some(scratch) = self.scratch(total) else {
            self.flush_registry();
            return false;
        };
        let any_patch = plans.iter().any(|p| self.map.contains_key(&p.key) && p.patch.is_some());
        let compact_count = plans.iter().filter(|p| self.map.contains_key(&p.key) && p.ours).count() as u32;
        let call_post = if any_patch || compact_count != 0 {
            let Some(post) = self.post_slots(1 + compact_count) else {
                self.flush_registry();
                return false;
            };
            // Zero the call's first slot (its miss counter) and leave the buffer explicitly in
            // UNORDERED_ACCESS so the trailing UAV -> COPY_SOURCE transition is always valid
            // regardless of which builds run. Every transition is explicit: a recording's buffer
            // serves several calls of one list, each from COMMON and back to it.
            transition(list, &post.gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            list.CopyBufferRegion(&post.gpu, post.base as u64 * 8, &self.zeros, 0, 8);
            transition(list, &post.gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            Some(post)
        } else {
            None
        };
        // The call's slots: slot 0 its miss counter, the compacted sizes from slot 1.
        let post_va = call_post.as_ref().map_or(0, |c| c.gpu.GetGPUVirtualAddress() + c.base as u64 * 8);
        // Earlier work on structures or geometry buffers this call reads on this list.
        uav_barrier(list);
        let mut off = 0;
        let mut next_compact_slot = 0u32;
        let mut bottom_before = false;
        let mut patched = false;
        let mut emits = Vec::new();
        let mut images = Vec::new();
        let mut compacted = Vec::new();
        let mut call_compacted = Vec::new();
        for mut p in plans {
            // A later description of this batch was placed over this one's range (`place` evicts
            // what a new structure overlaps): its structure is gone, so nothing of it is recorded.
            if !self.map.contains_key(&p.key) {
                EVICTED_PLANNED.hit();
                self.lost.insert(p.key, "evicted by a later description of its own batch");
                continue;
            }
            let tlas = p.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            if tlas && bottom_before {
                uav_barrier(list);
                bottom_before = false;
            }
            if let Some((src, n, table)) = p.patch {
                // No key list or instance buffer: this top level is not built this time (it keeps
                // what it held).
                let Some((keys, entries)) = self.snapshot() else { continue };
                let Some((ours_buf, ours_cap)) = self.scratch_pool.take(&self.dev, (n as u64 * 64).max(256)) else { continue };
                let ours = ours_buf.GetGPUVirtualAddress();
                p.desc.Inputs.Anonymous.InstanceDescs = ours;
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.pso);
                let e = self.empty.GetGPUVirtualAddress();
                let rec = p.image.as_ref().and_then(|i| i.records);
                if rec.is_some() {
                    if let Some(res) = p.image.as_ref().and_then(|i| i.dest_res.as_ref()) {
                        gfx::note_list_write(list.as_raw(), res.as_raw());
                    }
                }
                let k = [n, entries, e as u32, (e >> 32) as u32, u32::from(rec.is_some()), 0, 0, 0, 0, 0, 0, 0];
                list.SetComputeRoot32BitConstants(0, 12, k.as_ptr() as *const c_void, 0);
                list.SetComputeRootShaderResourceView(1, src);
                list.SetComputeRootShaderResourceView(2, keys);
                list.SetComputeRootShaderResourceView(3, src);
                list.SetComputeRootUnorderedAccessView(4, ours);
                list.SetComputeRootUnorderedAccessView(5, table);
                list.SetComputeRootUnorderedAccessView(6, post_va);
                list.SetComputeRootUnorderedAccessView(7, rec.unwrap_or(post_va));
                list.Dispatch(n.div_ceil(64), 1, 1);
                // Transition `ours_buf` from UAV write to NON_PIXEL_SHADER_RESOURCE before
                // BuildRaytracingAccelerationStructure reads it as InstanceDescs.
                transition(list, &ours_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                uav_barrier(list);
                self.retired_uav.push(SendBuf { buf: ours_buf, size: ours_cap });
                patched = true;
            }
            let compact_slot = if p.ours {
                next_compact_slot += 1;
                let slot = next_compact_slot;
                p.post.push(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: post_va + slot as u64 * 8,
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                });
                if let Some(post) = &call_post {
                    // The slot in the block: the call's slots start at `post.base`.
                    let at = post.base + slot;
                    let cell = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
                    call_compacted.push((at, std::sync::Arc::clone(&cell)));
                    self.map.get_mut(&p.key).unwrap().compacted = Some((cell, std::sync::Arc::downgrade(&post.rb), at));
                }
                Some(slot)
            } else {
                None
            };
            p.desc.ScratchAccelerationStructureData = scratch + off;
            off += align(p.scratch);
            // Nothing that breaks Direct3D 12's rules reaches the card: the structure is dropped
            // (instances naming it are left out), its image and size report with it.
            if !valid::build(&p.desc) {
                self.lost.insert(p.key, "its build broke a Direct3D 12 rule");
                self.drop_key(p.key);
                continue;
            }
            for &gva in &p.post_game_vas {
                gfx::note_list_window_write(list.as_raw(), gva);
            }
            build_note(list, &p.desc, p.scratch);
            list.BuildRaytracingAccelerationStructure(&p.desc, if p.post.is_empty() { None } else { Some(&p.post) });
            bottom_before |= !tlas;
            // With an image, the game is told the larger of the compacted size and the image's
            // (image.hlsl's `compacted`, from our own slot), so a compacted copy holds the image.
            match (p.emit, &p.image, compact_slot) {
                (Some(e), Some(im), Some(slot)) => compacted.push((e.DestBuffer, slot, im.bytes)),
                (Some(e), ..) => emits.push((e, p.desc.DestAccelerationStructureData)),
                _ => {}
            }
            images.extend(p.image);
        }
        if !emits.is_empty() {
            uav_barrier(list);
            for (e, va) in emits {
                list.EmitRaytracingAccelerationStructurePostbuildInfo(&e, &[va]);
            }
        }
        if !images.is_empty() || !compacted.is_empty() {
            self.write_images(list, &images, &compacted, post_va);
            patched = true;
        }
        if let Some(post) = call_post {
            // Copy this call's own postbuild/miss values to their slots of the read-back block;
            // return to COMMON for the recording's next call, or before recycling via
            // `retired_uav` once the card finishes.
            let (at, bytes) = (post.base as u64 * 8, post.slots as u64 * 8);
            transition(list, &post.gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(post.rb.buf(), at, &post.gpu, at, bytes);
            transition(list, &post.gpu, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            if let Some(cap) = post.own {
                self.retired_uav.push(SendBuf { buf: post.gpu, size: cap });
            }
            self.pending_readbacks.push(PendingReadback {
                rb: post.rb,
                any_patch,
                miss_slot: post.base,
                misses_harvested: false,
                compacted: call_compacted,
            });
        }
        self.flush_registry();
        patched
    }

    /// Records the image passes ([`images`]) on `list`: each image's processor-made bytes, each
    /// bottom level's vertex passes, then each compacted size the game is told: (its home, our
    /// slot, the image's bytes). The builds' results and our slots are complete first.
    unsafe fn write_images(&mut self, list: &ID3D12GraphicsCommandList4, images: &[ImagePlan], compacted: &[(u64, u32, u64)], post_va: u64) {
        let _stage = stage::enter(stage::RT_IMAGE);
        uav_barrier(list);
        list.SetComputeRootSignature(&self.root);
        for im in images {
            let src = match &im.fixed {
                None => None,
                Some(Fixed::Card(va, len)) => Some((*va, *len)),
                Some(Fixed::Bytes(f, None)) => {
                    let Some((slab, va)) = self.upload_arena.alloc(&self.dev, &self.upload_pool, f, &mut self.retired_uploads) else { continue };
                    self.retire_upload(slab);
                    Some((va, f.len() as u64))
                }
                Some(Fixed::Bytes(f, Some(n))) => {
                    // One header per instance count, sub-allocated from a dedicated read-only
                    // upload arena so every queue sees it immediately without per-count committed
                    // D3D12 resource allocations.
                    let va = match self.headers.get(n) {
                        Some(&(_, hva)) => hva,
                        None => {
                            let Some((slab, hva)) = self.header_arena.alloc(&self.dev, &self.upload_pool, f, &mut self.retired_uploads) else { continue };
                            self.headers.insert(*n, (slab, hva));
                            HEADERS.hit();
                            hva
                        }
                    };
                    Some((va, f.len() as u64))
                }
            };
            if src.is_some() || !im.verts.is_empty() {
                if let Some(res) = im.dest_res.as_ref() {
                    gfx::note_list_write(list.as_raw(), res.as_raw());
                }
            }
            if let Some((va, len)) = src {
                self.pass(list, 0, [(len / 16) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [va; 3], im.dest, len / 16);
            }
            for v in &im.verts {
                IMAGE_NODES.hit();
                self.pass(list, 1, v.k, [v.vb, v.ib, v.tr], im.dest, u64::from(v.k[0]));
            }
        }
        for &(at, slot, bytes) in compacted {
            list.SetComputeRootUnorderedAccessView(5, post_va);
            self.pass(list, 2, [slot, bytes as u32, (bytes >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0], [at; 3], at, 1);
        }
        uav_barrier(list);
    }

    /// One image.hlsl pass (`which`: 0 copy, 1 vertices, 2 compacted) of `threads` threads.
    unsafe fn pass(&self, list: &ID3D12GraphicsCommandList4, which: usize, k: [u32; 12], t: [u64; 3], u0: u64, threads: u64) {
        list.SetPipelineState(&self.image_pso[which]);
        list.SetComputeRoot32BitConstants(0, 12, k.as_ptr() as *const c_void, 0);
        for (i, a) in t.iter().enumerate() {
            list.SetComputeRootShaderResourceView(1 + i as u32, *a);
        }
        list.SetComputeRootUnorderedAccessView(4, u0);
        let (x, y) = if which == 2 { (1, 1) } else { groups(threads) };
        list.Dispatch(x, y, 1);
    }

    /// Copies, as Direct3D 12 takes them: `COMPACT` to the compacted size, `CLONE` at the source's
    /// size. Serialize and deserialize write or read a game buffer in the driver's own format;
    /// they wait for a counter to show them. With images, the source's image is copied too
    /// (images do not depend on where they lie). Returns whether the list's compute state changed.
    pub unsafe fn copy(&mut self, list: &ID3D12GraphicsCommandList4, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) -> bool {
        let compact = mode == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT;
        if !compact && mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE {
            COPY_MODE.hit();
            return false;
        }
        let Some(s) = self.map.get(&src) else {
            COPY_SRC_MISSING.hit();
            if self.lost.len() < 1 << 16 {
                self.lost.insert(dest, "a copy of a structure we do not have");
            }
            return false;
        };
        let (va, mut size, span, tlas, geom, image, updatable) = (s.va, s.size, s.span, s.tlas, s.geom, s.image, s.updatable);
        let compacted = if compact {
            s.compacted.as_ref().map_or(0, |(cell, weak_rb, slot)| {
                let v = cell.load(std::sync::atomic::Ordering::Acquire);
                if v != 0 {
                    v
                } else if let Some(rb) = weak_rb.upgrade() {
                    rb.read_u64(*slot)
                } else {
                    cell.load(std::sync::atomic::Ordering::Acquire)
                }
            })
        } else {
            0
        };
        if compact && compacted == 0 {
            COMPACT_NOT_READY.hit();
        } else if compact {
            size = compacted;
        }
        // The game sized the copy's destination from the compacted size we told it.
        let Some(d) = self.place(dest, size, if compacted == 0 { span } else { compacted }, tlas, false) else { return false };
        // A copy of a structure that allows updates allows them (Direct3D 12 keeps the build's
        // flags in the copy): the game refits its compacted copies in place.
        d.updatable = updatable;
        let (dva, mine) = (d.va, d.geom);
        // The copy gets table entries of its own: the source's range is the source key's, and a
        // later build at that key rewrites it.
        if !tlas && geom.1 != 0 {
            let base = if mine.1 >= geom.1 {
                mine.0
            } else {
                self.geo_free(mine);
                self.geo_alloc(geom.1)
            };
            self.rows.copy_within(geom.0 as usize..(geom.0 + geom.1) as usize, base as usize);
            self.rows_changed = true;
            self.map.get_mut(&dest).unwrap().geom = (base, geom.1.max(mine.1));
            self.keys_changed();
        }
        if !valid::copy(dva, va) {
            self.drop_key(dest);
            return false;
        }
        {
            let _stage = stage::enter(stage::RT_RECORD);
            list.CopyRaytracingAccelerationStructure(dva, va, mode);
        }
        COPIES.hit();
        let _stage = stage::enter(stage::RT_IMAGE);
        let Some((sig, bytes, src_side)) = image else { return false };
        let from = src_side.map(|a| a.card_va).or_else(|| crate::dest_home(src, bytes));
        let old_dest_side = self.map[&dest].image.and_then(|(_, _, side)| side);
        let to_in_place = crate::dest_home_res(dest, bytes).filter(|(_, res)| allow_in_place_image(tlas, res));
        let (from, to, to_res, dst_side) = match (from, to_in_place) {
            (Some(f), Some((t, res))) => {
                if let Some(a) = old_dest_side {
                    self.side_images.free(a.chunk, a.off, a.size, &mut self.retired);
                    if !tlas {
                        self.keys_changed();
                    }
                }
                (f, t, Some(res), None)
            }
            (Some(f), None) if !tlas => {
                let need = align(bytes);
                let alloc = match old_dest_side.filter(|a| a.size >= need) {
                    Some(a) => a,
                    None => {
                        if let Some(a) = old_dest_side {
                            self.side_images.free(a.chunk, a.off, a.size, &mut self.retired);
                        }
                        let Some((chunk, off, card_va, title_va)) = self.side_images.alloc(&self.dev, need, &mut self.retired) else {
                            IMAGE_NO_HOME.hit();
                            self.unregister(dest);
                            if self.map.get_mut(&dest).unwrap().image.take().is_some() {
                                self.keys_changed();
                            }
                            return false;
                        };
                        SIDE_IMAGES.hit();
                        self.keys_changed();
                        SideAlloc { chunk, off, card_va, title_va, size: need }
                    }
                };
                (f, alloc.card_va, None, Some(alloc))
            }
            _ => {
                IMAGE_NO_HOME.hit();
                self.unregister(dest);
                if let Some((_, _, side)) = self.map.get_mut(&dest).unwrap().image.take() {
                    if let Some(a) = side {
                        self.side_images.free(a.chunk, a.off, a.size, &mut self.retired);
                    }
                    if !tlas {
                        self.keys_changed();
                    }
                }
                return false;
            }
        };
        IMAGE_COPIES.hit();
        let prev = self.map.get_mut(&dest).unwrap().image.replace((sig, bytes, dst_side));
        if (prev.is_none() || prev.and_then(|p| p.2.map(|a| a.title_va)) != dst_side.map(|a| a.title_va)) && !tlas {
            self.keys_changed();
        }
        if tlas {
            self.register(dest, sig as u32);
        }
        if let Some(res) = to_res.as_ref() {
            gfx::note_list_write(list.as_raw(), res.as_raw());
        }
        uav_barrier(list);
        list.SetComputeRootSignature(&self.root);
        self.pass(list, 0, [(bytes / 16) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [from; 3], to, bytes / 16);
        uav_barrier(list);
        self.flush_registry();
        true
    }

    /// Structures arriving from disk, rebuilt from the geometry in the descriptions the game
    /// passes beside each stored blob. `blobs` (or each description's source, when it is null)
    /// is the stored blob's processor address, checked for presence: a request without one is refused.
    /// Also returns whether the list's compute state changed (the image passes ran).
    pub unsafe fn rehydrate(&mut self, list: &ID3D12GraphicsCommandList4, descs: &[D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC], blobs: *const u64, home: Home) -> (HRESULT, bool) {
        for (i, d) in descs.iter().enumerate() {
            let blob = if blobs.is_null() { d.SourceAccelerationStructureData } else { *blobs.add(i) };
            if blob == 0 || d.DestAccelerationStructureData == 0 {
                return (E_INVALIDARG, false);
            }
        }
        let mut batch = Vec::new();
        let mut rooms = Vec::new();
        for (i, d) in descs.iter().enumerate() {
            let inputs = &d.Inputs;
            if inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL && inputs.NumDescs != 0 && !inputs.Anonymous.pGeometryDescs.is_null() {
                REHYD_GEOM_PTR.hit();
                if let Some(g) = game_geometry(inputs).first() {
                    if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                        let t = &g.Anonymous.Triangles;
                        if t.VertexBuffer.StartAddress != 0 { REHYD_VB.hit(); }
                        if t.IndexBuffer != 0 { REHYD_IB.hit(); }
                    }
                }
            }
            let found = inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
                && inputs.NumDescs != 0
                && !inputs.Anonymous.pGeometryDescs.is_null()
                && {
                    let mut g = game_geometry(inputs);
                    g.iter().all(|g| g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES || g.Anonymous.Triangles.VertexCount != 0)
                        && translate_probe(&mut g, home)
                };
            if found {
                REHYD_FOUND.hit();
            } else {
                REHYD_MISSING.hit();
                if self.lost.len() < 1 << 16 {
                    self.lost.insert(d.DestAccelerationStructureData, if inputs.NumDescs == 0 || inputs.Anonymous.pGeometryDescs.is_null() { "a stored structure whose description names no geometry" } else { "a stored structure none of whose geometry was found" });
                }
            }
            if found {
                let mut b = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: 0, ..*d };
                b.Inputs.Flags.0 &= !PERFORM_UPDATE;
                batch.push(BatchedDesc2 { desc: b, num_postbuild: 0, postbuild: std::ptr::null(), stream_bytes: 0, stream: std::ptr::null() });
                let blob = if blobs.is_null() { d.SourceAccelerationStructureData } else { *blobs.add(i) };
                rooms.push(blob_room(blob, d.DestAccelerationStructureData));
            }
        }
        // The game sized each destination from the stored console blob, which we do not know:
        // only the alignment is sure, so a rebuild evicts nothing beside it.
        let changed = self.build_spans(list, &batch, home, Some(ALIGN), Some(&rooms));
        (HRESULT(0), changed)
    }
}

static FIRST_USES: host::Counter = host::Counter::new("rt: kinds of builder work done once at the builder's making (the driver's first use of each is then not in a frame's call)");

/// Whether the builder's making does each kind of its work once (`VICTORY_RT_PREWARM=0`: not).
fn first_uses_on() -> bool {
    std::env::var("VICTORY_RT_PREWARM").as_deref() != Ok("0")
}

/// Each kind of work a world's frames record, done once on the builder's own list over the empty
/// structure's triangle: bottom-level builds with the flags the game's builds carry and a
/// compacted size written, their refits, a size report after the build, a compacting copy and a
/// clone, top levels of one instance and their refits, and one thread group of each pass of ours
/// (their counts 0: nothing is read or written). A driver that makes its own programs for a kind
/// of work at the first call of that kind does it here. Measured on the card with its program
/// cache empty (`a_build_calls_stages_on_the_card`): the first build that reports a compacted
/// size took 650 ms inside the recording call, the first top level 370 ms, the first compacting
/// copy 54 ms. `kept`: what the list names, to outlive its run. None: a buffer was refused (the
/// work so far stays recorded and valid).
unsafe fn first_uses(
    dev: &ID3D12Device5,
    list: &ID3D12GraphicsCommandList4,
    geometry: &[D3D12_RAYTRACING_GEOMETRY_DESC; 1],
    read: u64,
    empty: u64,
    root: &ID3D12RootSignature,
    passes: [&ID3D12PipelineState; 4],
    kept: &mut Vec<ID3D12Resource>,
) -> Option<()> {
    let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
    let structure = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    // One build or refit of `inputs`: its structure's address. A barrier first: the work before
    // it (the empty structure, the build a refit or a copy reads) is done.
    let build = |inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, source: u64, report: Option<u64>, kept: &mut Vec<ID3D12Resource>| -> Option<u64> {
        let mut info = Default::default();
        dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let dest = match source {
            0 => {
                let b = buffer(dev, &dh, info.ResultDataMaxSizeInBytes, true, structure)?;
                let va = b.GetGPUVirtualAddress();
                kept.push(b);
                va
            }
            va => va,
        };
        let scratch = buffer(dev, &dh, info.ScratchDataSizeInBytes.max(info.UpdateScratchDataSizeInBytes), true, D3D12_RESOURCE_STATE_COMMON)?;
        let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC { DestAccelerationStructureData: dest, Inputs: inputs, SourceAccelerationStructureData: source, ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress() };
        kept.push(scratch);
        let post = report.map(|at| [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: at, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }]);
        uav_barrier(list);
        list.BuildRaytracingAccelerationStructure(&d, post.as_ref().map(|p| &p[..]));
        FIRST_USES.hit();
        Some(dest)
    };
    // The size reports' buffer, also what the passes of ours are given to write.
    let reports = buffer(dev, &dh, 256, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let report = reports.GetGPUVirtualAddress();
    kept.push(reports);
    let bottom = |flags: i32| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometry.as_ptr() },
    };
    let mut compactable = 0;
    for speed in [FAST_TRACE, FAST_BUILD] {
        compactable = build(bottom(ALLOW_COMPACTION | speed), 0, Some(report), kept)?;
        let updatable = build(bottom(ALLOW_COMPACTION | ALLOW_UPDATE | speed), 0, Some(report + 8), kept)?;
        build(bottom(ALLOW_COMPACTION | ALLOW_UPDATE | PERFORM_UPDATE | speed), updatable, None, kept)?;
    }
    uav_barrier(list);
    list.EmitRaytracingAccelerationStructurePostbuildInfo(&D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: report + 16, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE }, &[compactable]);
    let mut info = Default::default();
    dev.GetRaytracingAccelerationStructurePrebuildInfo(&bottom(ALLOW_COMPACTION | FAST_BUILD), &mut info);
    for mode in [D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE] {
        let copy = buffer(dev, &dh, info.ResultDataMaxSizeInBytes, true, structure)?;
        list.CopyRaytracingAccelerationStructure(copy.GetGPUVirtualAddress(), compactable, mode);
        kept.push(copy);
        FIRST_USES.hit();
    }
    // One instance of the empty structure: an identity transform, mask 0xff.
    let (uhp, ust) = upload_heap(dev);
    let instance = mapped(dev, &uhp, 256, false, ust)?;
    let mut words = [0u32; 16];
    (words[0], words[5], words[10]) = (1f32.to_bits(), 1f32.to_bits(), 1f32.to_bits());
    words[12] = 0xff << 24;
    (words[14], words[15]) = (empty as u32, (empty >> 32) as u32);
    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, instance.ptr, 64);
    let instances = instance.buf.GetGPUVirtualAddress();
    kept.push(instance.buf);
    let top = |flags: i32| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances },
    };
    for speed in [0, FAST_TRACE, FAST_BUILD] {
        build(top(speed), 0, None, kept)?;
        let updatable = build(top(ALLOW_UPDATE | speed), 0, None, kept)?;
        build(top(ALLOW_UPDATE | PERFORM_UPDATE | speed), updatable, None, kept)?;
    }
    // The passes of ours: every count 0, so each thread returns at its first test (the compacted
    // size pass has none: it writes 8 bytes of the reports' buffer).
    uav_barrier(list);
    list.SetComputeRootSignature(root);
    for pass in passes {
        list.SetPipelineState(pass);
        list.SetComputeRoot32BitConstants(0, 12, [0u32; 12].as_ptr() as *const c_void, 0);
        for k in 1..=3 {
            list.SetComputeRootShaderResourceView(k, read);
        }
        for k in 4..=7 {
            list.SetComputeRootUnorderedAccessView(k, report);
        }
        list.Dispatch(1, 1, 1);
        FIRST_USES.hit();
    }
    Some(())
}

/// One degenerate triangle at the origin: a valid structure that no ray hits, built synchronously
/// once in `Builder::new` so it is complete on the card before any command list on any queue
/// references it. The same list then does each kind of the builder's work once ([`first_uses`]).
unsafe fn build_empty_sync(dev: &ID3D12Device5, root: &ID3D12RootSignature, passes: [&ID3D12PipelineState; 4]) -> Option<ID3D12Resource> {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    let vb = buffer(dev, &heap(D3D12_HEAP_TYPE_DEFAULT), 256, false, D3D12_RESOURCE_STATE_COMMON)?;
    let g = [D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                VertexCount: 3,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb.GetGPUVirtualAddress(), StrideInBytes: 12 },
                ..Default::default()
            },
        },
    }];
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: g.as_ptr() },
        ..Default::default()
    };
    let mut info = Default::default();
    dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
    let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
    let s = buffer(dev, &dh, info.ResultDataMaxSizeInBytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
    let sc = buffer(dev, &dh, info.ScratchDataSizeInBytes, true, D3D12_RESOURCE_STATE_COMMON)?;
    let qd = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    let Ok(queue): Result<ID3D12CommandQueue, _> = dev.CreateCommandQueue(&qd) else {
        return host::stop!("rt: could not create init queue for empty structure", None);
    };
    let Ok(alloc): Result<ID3D12CommandAllocator, _> = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) else {
        return host::stop!("rt: could not create init allocator for empty structure", None);
    };
    let Ok(list): Result<ID3D12GraphicsCommandList4, _> = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) else {
        return host::stop!("rt: could not create init list for empty structure", None);
    };
    let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: s.GetGPUVirtualAddress(),
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: sc.GetGPUVirtualAddress(),
    };
    list.BuildRaytracingAccelerationStructure(&d, None);
    let mut kept = Vec::new();
    if first_uses_on() {
        let _ = first_uses(dev, &list, &g, vb.GetGPUVirtualAddress(), s.GetGPUVirtualAddress(), root, passes, &mut kept);
    }
    if list.Close().is_err() {
        return host::stop!("rt: could not close init list for empty structure", None);
    }
    let cmd: ID3D12CommandList = list.into();
    queue.ExecuteCommandLists(&[Some(cmd)]);
    let Ok(fence): Result<ID3D12Fence, _> = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) else {
        return host::stop!("rt: could not create init fence for empty structure", None);
    };
    if queue.Signal(&fence, 1).is_err() {
        return host::stop!("rt: could not signal init fence for empty structure", None);
    }
    if fence.GetCompletedValue() < 1 {
        let Ok(ev) = CreateEventW(None, false, false, None) else {
            return host::stop!("rt: could not create init event for empty structure", None);
        };
        let _ = fence.SetEventOnCompletion(1, ev);
        WaitForSingleObject(ev, INFINITE);
        let _ = CloseHandle(ev);
    }
    Some(s)
}

/// Whether the build that follows would find any geometry of the description (no counting: the
/// build counts): a range the card can be given, by a home or from the processor's memory. One
/// geometry found is enough: the build leaves out the others one by one.
unsafe fn translate_probe(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home) -> bool {
    g.iter_mut().for_each(|d| {
        stride32(d);
    });
    let there = |a: u64, len: u64| home(a, len).is_some() || read_game(a, len.min(64) as usize).is_some();
    g.iter().any(|d| {
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            let t = &d.Anonymous.Triangles;
            there(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes) && (t.IndexFormat == DXGI_FORMAT_UNKNOWN || there(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)))
        } else {
            let a = &d.Anonymous.AABBs;
            home(a.AABBs.StartAddress, a.AABBCount * a.AABBs.StrideInBytes).is_some()
        }
    })
}

#[cfg(test)]
mod index_tests {
    /// The largest index of a buffer, in both index sizes, over the count given only.
    #[test]
    fn the_largest_index_is_found_in_both_sizes() {
        let w: Vec<u8> = [3u16, 7, 2, 900].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(super::largest_index(&w, 2, 4), 900);
        assert_eq!(super::largest_index(&w, 2, 3), 7, "only the indices the description counts");
        let d: Vec<u8> = [5u32, 70000, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(super::largest_index(&d, 4, 3), 70000);
        assert_eq!(super::largest_index(&[], 2, 0), 0);
    }

    /// A stride's high bits are not the game's builder's: 0x1_0000_000c is a stride of 12 for
    /// triangles (whose bit 15 is a flag: 0x8008 is 8, turned) and boxes keep their low 32 bits.
    #[test]
    fn a_stride_is_what_the_games_builder_steps_by() {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut t = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        t.Anonymous.Triangles.VertexBuffer.StrideInBytes = 0x1_0000_000c;
        let mut b = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS, ..Default::default() };
        b.Anonymous.AABBs.AABBs.StrideInBytes = 0xffff_ffff_0000_0018;
        let mut k = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        k.Anonymous.Triangles.VertexBuffer.StrideInBytes = 16;
        unsafe {
            assert!(!super::stride32(&mut t));
            assert!(!super::stride32(&mut b));
            assert!(!super::stride32(&mut k));
            let mut f = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
            f.Anonymous.Triangles.VertexBuffer.StrideInBytes = 0x8008;
            assert!(super::stride32(&mut f));
            assert_eq!(f.Anonymous.Triangles.VertexBuffer.StrideInBytes, 8);
            assert_eq!(t.Anonymous.Triangles.VertexBuffer.StrideInBytes, 12);
            assert_eq!(b.Anonymous.AABBs.AABBs.StrideInBytes, 0x18);
            assert_eq!(k.Anonymous.Triangles.VertexBuffer.StrideInBytes, 16);
        }
    }

    /// Root SRVs have no hardware bounds check: verify FXC emits explicit branches around every
    /// raw load in `image.hlsl::vertices` and `patch.hlsl::main` instead of flattening ternaries
    /// into speculative out-of-bounds loads (e.g. 32-bit index loads past a 16-bit index buffer).
    #[test]
    fn root_srv_loads_are_branched_not_speculative() {
        use std::ffi::c_void;
        use windows::core::{s, PCSTR};
        use windows::Win32::Graphics::Direct3D::{
            Fxc::{D3DCompile, D3DDisassemble},
            ID3DBlob,
        };
        let disasm = |src: &str, entry: PCSTR| -> String {
            unsafe {
                let mut code: Option<ID3DBlob> = None;
                let mut err: Option<ID3DBlob> = None;
                D3DCompile(src.as_ptr() as *const c_void, src.len(), s!("rt"), None, None, entry, s!("cs_5_1"), 0, 0, &mut code, Some(&mut err))
                    .unwrap_or_else(|e| {
                        let msg = err.map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize())).into_owned());
                        panic!("D3DCompile failed ({e}): {msg:?}");
                    });
                let code = code.unwrap();
                let text = D3DDisassemble(code.GetBufferPointer(), code.GetBufferSize(), 0, PCSTR::null()).unwrap();
                String::from_utf8_lossy(std::slice::from_raw_parts(text.GetBufferPointer() as *const u8, text.GetBufferSize())).into_owned()
            }
        };
        // Track branch/switch nesting depth: every root-SRV load in `vertices` (`t0`, `t1`, `t2`)
        // must execute at nesting depth >= 2 (guarded by `k10 != 0` / `ok` and its format/flag
        // selector), never unconditionally at top level.
        let asm = disasm(include_str!("image.hlsl"), s!("vertices"));
        let mut depth = 0i32;
        let mut t0_min = i32::MAX;
        let mut t1_min = i32::MAX;
        let mut t2_min = i32::MAX;
        let mut t1_branches = std::collections::BTreeSet::new();
        let mut branch_id = 0usize;
        let mut stack: Vec<usize> = Vec::new();
        for raw in asm.lines() {
            let line = raw.trim();
            if line.starts_with("if_") || line.starts_with("switch ") {
                depth += 1;
                branch_id += 1;
                stack.push(branch_id);
            } else if line == "else" || line.starts_with("case ") || line == "default" {
                branch_id += 1;
                if let Some(top) = stack.last_mut() {
                    *top = branch_id;
                }
            } else if line == "endif" || line == "endswitch" {
                depth -= 1;
                stack.pop();
            } else if line.starts_with("ld_raw") {
                if line.contains(", T0[0]") || line.contains(", t0") {
                    t0_min = t0_min.min(depth);
                }
                if line.contains(", T1[1]") || line.contains(", t1") {
                    t1_min = t1_min.min(depth);
                    if let Some(&b) = stack.last() {
                        t1_branches.insert(b);
                    }
                }
                if line.contains(", T2[2]") || line.contains(", t2") {
                    t2_min = t2_min.min(depth);
                }
            }
        }
        assert!(t1_min >= 2 && t1_min != i32::MAX, "t1 index loads must be guarded by both k10 and k3 branches (min depth {t1_min}):\n{asm}");
        assert_eq!(t1_branches.len(), 2, "16-bit and 32-bit t1 index loads must live in separate branch arms, not flattened together:\n{asm}");
        assert!(t0_min >= 2 && t0_min != i32::MAX, "t0 vertex loads must be guarded by ok and switch(k2) (min depth {t0_min}):\n{asm}");
        assert!(t2_min >= 2 && t2_min != i32::MAX, "t2 transform loads must be guarded by ok and k6 != 0 (min depth {t2_min}):\n{asm}");

        let copy_asm = disasm(include_str!("image.hlsl"), s!("copy"));
        let ret_pos = copy_asm.find("retc_").or_else(|| copy_asm.find("\n  ret")).unwrap_or(usize::MAX);
        let ld_pos = copy_asm.find("ld_raw").unwrap_or(0);
        assert!(ret_pos < ld_pos, "copy must early-return before loading t0 when i >= k0:\n{copy_asm}");

        let patch_asm = disasm(include_str!("patch.hlsl"), s!("main"));
        let mut pdepth = 0i32;
        let mut keys_min = i32::MAX;
        let mut rec_min = i32::MAX;
        for raw in patch_asm.lines() {
            let line = raw.trim();
            if line.starts_with("if_") || line.starts_with("loop") {
                pdepth += 1;
            } else if line == "endif" || line == "endloop" {
                pdepth -= 1;
            } else if line.starts_with("ld_raw") && (line.contains(", T1[1]") || line.contains(", t1")) {
                keys_min = keys_min.min(pdepth);
            } else if line.starts_with("store_raw") && (line.contains("U3[3]") || line.contains("u3")) {
                rec_min = rec_min.min(pdepth);
            }
        }
        assert!(keys_min >= 1 && keys_min != i32::MAX, "patch keys loads must be guarded by loop/branch (min depth {keys_min}):\n{patch_asm}");
        assert!(rec_min >= 1 && rec_min != i32::MAX, "patch rec stores must be guarded by records != 0 (min depth {rec_min}):\n{patch_asm}");
    }

    #[test]
    fn insert_free_coalesces_left_right_and_middle() {
        let mut m = std::collections::BTreeMap::new();
        super::insert_free(&mut m, 256, 256);
        super::insert_free(&mut m, 768, 256);
        assert_eq!(m.len(), 2);
        // Bridging range [512, 768) merges both neighbors into [256, 1024).
        super::insert_free(&mut m, 512, 256);
        assert_eq!(m.len(), 1);
        assert_eq!(m.get(&256), Some(&768));
        // Extending left from [0, 256) merges into [0, 1024).
        super::insert_free(&mut m, 0, 256);
        assert_eq!(m.len(), 1);
        assert_eq!(m.get(&0), Some(&1024));
    }

    #[test]
    fn overlapping_keys_matches_linear_scan_and_preserves_disjoint_invariant() {
        let mut map: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let key = (next() % 200) * 16;
            let span = ((next() % 12) + 1) * 16;
            let end = key + span;
            let linear: Vec<u64> = map.range(..end).filter(|&(&k, &s)| k == key || k + s > key).map(|(&k, _)| k).collect();
            let fast = super::overlapping_keys(&map, key, end, |&s| s);
            assert_eq!(fast, linear, "O(log N) overlap query must match linear scan for [{key:#x}, {end:#x})");
            for k in fast {
                map.remove(&k);
            }
            map.insert(key, span);
            // Verify strict non-overlapping invariant across every consecutive pair.
            let mut prev_end = 0u64;
            for (&k, &s) in &map {
                assert!(k >= prev_end, "disjoint invariant violated: prev_end={prev_end:#x} > key={k:#x}");
                prev_end = k + s;
            }
        }
    }

    #[test]
    fn upload_pool_arena_and_readback_pool_recycle_on_last_arc_drop() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        unsafe {
            // UploadPool + UploadArena: sub-allocates from 1 slab, rolls over, and recycles the
            // first slab back into the pool as soon as its last Arc drops.
            let pool = super::UploadPool::new();
            let mut arena = super::UploadArena::new(4 << 20);
            let mut retired = Vec::new();
            let (s1, va1) = arena.alloc(&dev, &pool, &[0xAAu8; 64], &mut retired).unwrap();
            let (s2, va2) = arena.alloc(&dev, &pool, &[0xBBu8; 64], &mut retired).unwrap();
            assert!(std::sync::Arc::ptr_eq(&s1, &s2), "small uploads share the active slab");
            assert_eq!(va2, va1 + 64);
            // Force a rollover with a >4 MiB allocation; old slab goes to `retired`.
            let big = vec![0xCCu8; (4 << 20) + 16];
            let (s3, _) = arena.alloc(&dev, &pool, &big, &mut retired).unwrap();
            assert!(!std::sync::Arc::ptr_eq(&s1, &s3));
            assert_eq!(retired.len(), 1);
            assert!(pool.free.lock().unwrap().free.is_empty(), "slab stays live while Arcs exist");
            let old_va = s1.va;
            drop(s1);
            drop(s2);
            drop(retired);
            assert_eq!(pool.free.lock().unwrap().free.len(), 1, "slab returns to UploadPool on last Arc drop");
            let reused = pool.take(&dev, 4 << 20).unwrap();
            assert_eq!(reused.va, old_va, "UploadPool must reuse recycled slab without reallocation");

            // ReadbackPool: recycles block on last Arc drop and zeroes requested range on reuse.
            let rb_pool = super::ReadbackPool::new();
            let b1 = rb_pool.take(&dev, 256).unwrap();
            let ptr1 = b1.ptr;
            std::ptr::write_volatile(b1.ptr as *mut u32, 0x1234_5678);
            let b1_clone = std::sync::Arc::clone(&b1);
            drop(b1);
            assert!(rb_pool.free.lock().unwrap().0.is_empty(), "ReadbackBlock stays live while cloned");
            drop(b1_clone);
            assert_eq!(rb_pool.free.lock().unwrap().0.len(), 1, "ReadbackBlock returns to pool on last drop");
            let b2 = rb_pool.take(&dev, 256).unwrap();
            assert_eq!(b2.ptr, ptr1, "ReadbackPool must reuse recycled block");
            assert_eq!(b2.read_misses(0), 0, "reused ReadbackBlock must be zeroed");

            // Unpack cache: single-read positions & plain hit on unchanged bytes and detect in-place mutation.
            let mut store = super::Unpacked::default();
            let mut retired_u = Vec::new();
            let mut unpack = super::Unpack { dev: &dev, pool: &pool, store: &mut store, retired_uploads: &mut retired_u };
            let mut raw_buf = [0x11u8; 64];
            let raw_va = raw_buf.as_mut_ptr() as u64;
            let p1 = unpack.plain(raw_va, 64).expect("first plain upload");
            let p2 = unpack.plain(raw_va, 64).expect("cached plain refit");
            assert_eq!(p1, p2, "unchanged plain buffer hits Unpacked cache");
            std::ptr::write_volatile(&mut raw_buf[31], raw_buf[31] ^ 0xFF);
            let p3 = unpack.plain(raw_va, 64).expect("mutated plain upload");
            assert_ne!(p3, p1, "in-place mutation must invalidate Unpacked cache entry");
            std::hint::black_box(&raw_buf);
            assert_ne!(super::hash128(&[0u8; 17]), super::hash128(&[0u8; 18]), "hash128 distinguishes lengths");
        }
    }

    #[test]
    fn pool_consumes_prewarmed_spare_chunk_and_refills_asynchronously() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let mut pool = super::Pool::new_as();
        pool.chunk_min = 64 << 10; // 64 KiB test chunk so WARP test runs in < 5 ms.
        let used0 = super::POOL_SPARES_USED.get();
        pool.warm_spare(&dev);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while pool.spare.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(pool.spare.lock().unwrap().len(), 1, "background prewarmer must populate spare chunk");

        let mut retired = Vec::new();
        let alloc = unsafe { pool.alloc(&dev, 1024, &mut retired) };
        assert!(alloc.is_some());
        assert_eq!(super::POOL_SPARES_USED.get(), used0 + 1, "Pool::alloc must consume pre-warmed spare chunk");

        // Consuming the spare immediately triggers an async refill for the next chunk rollover.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while pool.spare.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(pool.spare.lock().unwrap().len(), 1, "Pool::alloc must trigger async spare refill");
    }

    #[test]
    fn evict_unmapped_reclaims_only_structures_whose_mapped_backing_left() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let Some(mut b) = super::Builder::new(dev) else { return };
        unsafe {
            // Plain/synthetic key (`backing == None`) survives unmap (`is_free == false`) and only leaves on `is_free == true`.
            b.place(0x4000_0000, 1024, 1024, false, false).unwrap();
            assert!(b.structure(0x4000_0000).is_some());
            b.evict_unmapped(&[(0x4000_0000, 0x10000, false)]);
            assert!(b.structure(0x4000_0000).is_some(), "plain-backed structure must ignore page-unmap events");
            b.evict_unmapped(&[(0x4000_0000, 0x10000, true)]);
            assert!(b.structure(0x4000_0000).is_none(), "freed region must evict structure");

            // Page-backed structure with recorded `backing = Some((99, 0))` where `mapped_page_backing` is now `None` is evicted.
            let s = b.place(0x5000_0000, 1024, 256, false, false).unwrap();
            s.backing = Some((99, 0));
            let before = super::EVICTED_UNMAPPED.get();
            b.evict_unmapped(&[(0x5000_0000, 0x10000, false)]);
            assert!(b.structure(0x5000_0000).is_none(), "unmapped page-backed structure must be reclaimed");
            assert_eq!(super::EVICTED_UNMAPPED.get(), before + 1);
        }
    }

    #[test]
    fn compacted_size_recycles_readback_block_on_fence_without_pinning_structure() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let Some(mut b) = super::Builder::new(dev.clone()) else { return };
        unsafe {
            // Isolate `readback_pool` from background prewarm so we observe exact 0 -> 1 recycling.
            b.readback_pool = super::ReadbackPool::new();
            let rb = b.readback_pool.take(&dev, 256).expect("readback block");
            let rb_ptr = rb.ptr;
            // Simulate GPU writing compacted size 0x4200 into slot 1.
            std::ptr::write_volatile((rb.ptr as *mut u64).add(1), 0x4200);

            let cell = Arc::new(AtomicU64::new(0));
            let s = b.place(0x6000_0000, 0x8000, 0x8000, false, true).unwrap();
            s.compacted = Some((Arc::clone(&cell), Arc::downgrade(&rb), 1));
            b.pending_readbacks.push(super::PendingReadback {
                rb,
                any_patch: false,
                miss_slot: 0,
                misses_harvested: false,
                compacted: vec![(1, Arc::clone(&cell))],
            });

            let (_, cb) = b.drain_for_release();
            let cb = cb.expect("drain_for_release emits harvest/recycle callback");

            // Before `cb` runs: `ReadbackBlock` is held by `cb`, and `Weak::upgrade` reads 0x4200.
            assert!(b.readback_pool.free.lock().unwrap().0.is_empty(), "block stays live while cb awaits fence");
            let (_, ref weak, slot) = b.map[&0x6000_0000].compacted.as_ref().unwrap();
            assert_eq!(weak.upgrade().unwrap().read_u64(*slot), 0x4200);

            // Simulate GPU fence completion: `cb` copies 0x4200 into `cell` and recycles `rb`
            // immediately even though `Structure` at 0x6000_0000 remains live in `b.map`.
            cb();
            assert_eq!(cell.load(Ordering::Acquire), 0x4200, "fence callback harvested compacted size into cell");
            assert_eq!(
                b.readback_pool.free.lock().unwrap().0.len(),
                1,
                "live Structure must not pin ReadbackBlock after fence completion"
            );

            // Reusing and zeroing the recycled ReadbackBlock never corrupts the live Structure's compacted size.
            let rb2 = b.readback_pool.take(&dev, 256).expect("reused readback block");
            assert_eq!(rb2.ptr, rb_ptr, "ReadbackPool reused the exact recycled block");
            assert_eq!(rb2.read_u64(1), 0, "reused block slot was zeroed");
            let (ref live_cell, ref live_weak, _) = b.map[&0x6000_0000].compacted.as_ref().unwrap();
            assert!(live_weak.upgrade().is_none(), "Weak ref dropped once fence callback recycled block");
            assert_eq!(live_cell.load(Ordering::Acquire), 0x4200, "Structure retains exact compacted size");
        }
    }

    #[test]
    fn scratch_pool_decays_idle_burst_buffers_to_floor_with_mru_protection() {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12CreateDevice, ID3D12Device5, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
        };
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let pool = super::ScratchPool::new();
        let floor = 128 << 10; // 128 KiB test floor
        let idle_win = 180u64;
        let trimmed0 = super::SCRATCH_TRIMMED.get();
        let kb0 = super::SCRATCH_TRIMMED_KB.get();

        unsafe {
            // 1. Simulate background prewarm at present 0: 4 x 64 KiB = 256 KiB.
            let mut pre = Vec::new();
            for _ in 0..4 {
                let b = super::buffer_unzeroed(&dev, &super::heap(D3D12_HEAP_TYPE_DEFAULT), 64 << 10, true, D3D12_RESOURCE_STATE_COMMON).unwrap();
                pre.push(super::SendBuf { buf: b, size: 64 << 10 });
            }
            pool.give_back_at(pre, 0, true);
            // Before any active RT use (`first_active_present == None`), menu presents must never decay prewarmed buffers.
            pool.trim_idle_at(700, floor, idle_win);
            assert_eq!(pool.free.lock().unwrap().bytes, 256 << 10, "prewarmed buffers survive idle menu");

            // 2. World entry burst at present 708: take 1 buffer (sets `first_active_present = 708`) and add 2 burst 64 KiB buffers.
            let (hot_buf, hot_sz) = pool.take_at(&dev, 64 << 10, 708).unwrap();
            let hot_raw = hot_buf.as_raw();
            let b1 = super::buffer_unzeroed(&dev, &super::heap(D3D12_HEAP_TYPE_DEFAULT), 64 << 10, true, D3D12_RESOURCE_STATE_COMMON).unwrap();
            let b2 = super::buffer_unzeroed(&dev, &super::heap(D3D12_HEAP_TYPE_DEFAULT), 64 << 10, true, D3D12_RESOURCE_STATE_COMMON).unwrap();
            pool.give_back_at(
                vec![
                    super::SendBuf { buf: hot_buf, size: hot_sz },
                    super::SendBuf { buf: b1, size: 64 << 10 },
                    super::SendBuf { buf: b2, size: 64 << 10 },
                ],
                708,
                false,
            );
            assert_eq!(pool.free.lock().unwrap().bytes, 384 << 10, "burst retained 6 x 64 KiB = 384 KiB");

            // 3. Steady state: repeatedly take and return ONE 64 KiB buffer at presents 750, 800, 850.
            //    MRU selection must keep reusing the same hot buffer so the other 5 age out cleanly.
            for p in [750u64, 800, 850] {
                let (b, sz) = pool.take_at(&dev, 64 << 10, p).unwrap();
                if p > 750 {
                    assert_eq!(b.as_raw(), hot_raw, "MRU must keep reusing the hot buffer");
                }
                pool.give_back_at(vec![super::SendBuf { buf: b, size: sz }], p, false);
            }
            // At present 850 (142 presents after 708 < 180): nothing decays yet.
            pool.trim_idle_at(850, floor, idle_win);
            assert_eq!(pool.free.lock().unwrap().bytes, 384 << 10, "buffers younger than idle window stay warm");

            // 4. At present 890 (182 presents after 708 >= 180): the 5 idle buffers are eligible,
            //    so trimming drops 4 of them down to the 128 KiB floor (keeping hot_buf + 1 warm buffer).
            pool.trim_idle_at(890, floor, idle_win);
            {
                let g = pool.free.lock().unwrap();
                assert_eq!(g.bytes, floor, "excess burst trimmed exactly down to floor");
                assert_eq!(g.free.len(), 2, "2 x 64 KiB buffers remain (floor)");
                assert!(g.free.iter().any(|e| e.buf.buf.as_raw() == hot_raw), "hot MRU buffer preserved");
            }
            assert_eq!(super::SCRATCH_TRIMMED.get(), trimmed0 + 4);
            assert_eq!(super::SCRATCH_TRIMMED_KB.get(), kb0 + 256);

            // 5. Further idle time never trims below the warm floor.
            pool.trim_idle_at(2000, floor, idle_win);
            assert_eq!(pool.free.lock().unwrap().bytes, floor, "pool never trims below steady-state floor");
        }
    }

    #[test]
    fn bottom_level_images_avoid_streaming_window_parts() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut dev).unwrap();
            let dev = dev.unwrap();

            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 65_536,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut win_part: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut win_part).unwrap();
            let win_part = win_part.unwrap();
            let mut regular: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut regular,
            )
            .unwrap();
            let regular = regular.unwrap();

            gfx::register_window_part(0x9a_0000_0000, 65_536, &win_part);
            let before = super::SIDE_IMAGES_WIN.get();
            assert!(!super::allow_in_place_image(false, &win_part), "BLAS image over a streaming window part must route to side_images");
            assert_eq!(super::SIDE_IMAGES_WIN.get(), before + 1);
            assert!(super::allow_in_place_image(true, &win_part), "TLAS is not rerouted by the BLAS window-part check");
            assert!(super::allow_in_place_image(false, &regular), "regular writable buffer stays in-place");
        }
    }

    #[test]
    fn streaming_hash128_matches_contiguous_across_splits() {
        let data: Vec<u8> = (0..137u32).map(|i| (i.wrapping_mul(37).wrapping_add(13) & 0xff) as u8).collect();
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 137] {
            let expected = super::hash128(&data[..len]);
            for step in [1usize, 3, 5, 7, 8, 9, 13, 32] {
                let mut h = super::Hash128::new(len);
                for chunk in data[..len].chunks(step) {
                    h.update(chunk);
                }
                assert_eq!(h.finish(), expected, "streaming Hash128 mismatch for len={len}, step={step}");
            }
        }
    }

    #[test]
    fn upload_pool_idle_decay_and_unpacked_ring_retention() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let pool = super::UploadPool::new();
        let floor = 512 << 10;
        let idle_win = 180;
        unsafe {
            // 1. Pre-warm 4 x 256 KiB slabs at present 0 -> survive menu before first active take.
            let (hp, st) = super::upload_heap(&dev);
            for _ in 0..4 {
                let buf = super::buffer_unzeroed(&dev, &hp, 256 << 10, false, st).unwrap();
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).unwrap();
                let va = buf.GetGPUVirtualAddress();
                pool.give_back_at(super::SendUpload { buf, ptr: ptr as *mut u8, va, size: 256 << 10 }, 0, true);
            }
            pool.trim_idle_at(500, floor, idle_win);
            assert_eq!(pool.free.lock().unwrap().bytes, 1 << 20, "prewarmed upload slabs survive idle menu");

            // 2. Active take at present 600 sets first_active_present; stamp return at present 750
            //    so MRU selection picks it over the older present-0 slabs and idle decay preserves it.
            let hot = pool.take_at(&dev, 256 << 10, 600).unwrap();
            let hot_va = hot.va;
            drop(hot);
            pool.free.lock().unwrap().free.last_mut().unwrap().returned_present = 750;
            let hot2 = pool.take_at(&dev, 256 << 10, 760).unwrap();
            assert_eq!(hot2.va, hot_va, "MRU upload slab reused");
            drop(hot2);
            pool.free.lock().unwrap().free.last_mut().unwrap().returned_present = 760;
            pool.trim_idle_at(800, floor, idle_win);
            {
                let g = pool.free.lock().unwrap();
                assert_eq!(g.bytes, floor, "idle upload slabs decay down to floor");
                assert!(g.free.iter().any(|e| e.buf.va == hot_va), "hot MRU upload slab preserved");
            }

            // 3. Unpacked 2-slab ring retention: entries in slab 1 stay cached after rolling into slab 2 & 3,
            //    and evict cleanly when slab 4 pushes slab 1 out of the 2-slab kept ring.
            let mut store = super::Unpacked::default();
            let mut retired = Vec::new();
            let mut unpack = super::Unpack { dev: &dev, pool: &pool, store: &mut store, retired_uploads: &mut retired };
            let buf_a = [0x21u8; 64];
            let va_a = unpack.plain(buf_a.as_ptr() as u64, 64).unwrap();
            assert_eq!(unpack.store.kept.len(), 0);
            // Force 2 slab rolls (slab 1 -> kept[0], slab 2 -> kept[1], slab 3 active): buf_a still cached!
            unpack.store.chunk.as_mut().unwrap().2 = super::UNPACKED_CHUNK;
            let buf_b = [0x22u8; 64];
            let _ = unpack.plain(buf_b.as_ptr() as u64, 64).unwrap();
            unpack.store.chunk.as_mut().unwrap().2 = super::UNPACKED_CHUNK;
            let buf_c = [0x23u8; 64];
            let _ = unpack.plain(buf_c.as_ptr() as u64, 64).unwrap();
            assert_eq!(unpack.store.kept.len(), super::UNPACKED_KEPT_SLABS);
            assert_eq!(unpack.plain(buf_a.as_ptr() as u64, 64).unwrap(), va_a, "slab 1 entry stays hot across 2 slab rolls");
            assert!(unpack.retired_uploads.is_empty(), "slabs in kept ring are not retired yet");

            // One more roll (slab 4 active) evicts slab 1 into `retired` and drops its `seen` entry.
            unpack.store.chunk.as_mut().unwrap().2 = super::UNPACKED_CHUNK;
            let buf_d = [0x24u8; 64];
            let _ = unpack.plain(buf_d.as_ptr() as u64, 64).unwrap();
            assert_eq!(unpack.retired_uploads.len(), 1, "oldest slab retired once past kept ring");
            let va_a2 = unpack.plain(buf_a.as_ptr() as u64, 64).unwrap();
            assert_ne!(va_a2, va_a, "evicted slab 1 entry re-uploads cleanly into active slab");
        }
    }

    #[test]
    fn lazy_geometry_table_flush_and_tlas_snapshot_preservation() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device5};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let dev: ID3D12Device5 = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory1().expect("CreateDXGIFactory1");
            let adapter: IDXGIAdapter1 = f.EnumWarpAdapter().expect("EnumWarpAdapter");
            let mut d: Option<ID3D12Device5> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).expect("D3D12CreateDevice WARP");
            d.unwrap()
        };
        let Some(mut b) = super::Builder::new(dev) else { return };
        unsafe {
            // 1. `geometry_table()` flushes `rows` lazily only when dirty.
            let initial_va = b.geo.1;
            let base = b.geo_alloc(2);
            b.rows[base as usize].flags = 0x1234;
            b.rows_changed = true;
            assert_eq!(b.geo.1, initial_va, "rows_changed does not eagerly upload before query");
            let flushed_va = b.geometry_table();
            assert_ne!(flushed_va, initial_va, "geometry_table() flushes dirty rows on demand");
            assert!(!b.rows_changed);
            assert_eq!(b.geometry_table(), flushed_va, "clean geometry_table() does not re-upload");

            // 2. TLAS `place` / `drop_key` preserve cached BLAS `keys_last` snapshot; BLAS changes invalidate it.
            b.place(0x7000_0000, 1024, 1024, false, false).unwrap();
            let snap1 = b.snapshot().expect("initial snapshot");
            assert!(b.keys_last.is_some());

            b.place(0x8000_0000, 1024, 1024, true, false).unwrap();
            assert!(b.keys_last.is_some(), "TLAS place must not invalidate BLAS key snapshot");
            assert_eq!(b.snapshot(), Some(snap1));

            b.drop_key(0x8000_0000);
            assert!(b.keys_last.is_some(), "TLAS drop_key must not invalidate BLAS key snapshot");
            assert_eq!(b.snapshot(), Some(snap1));

            b.place(0x7100_0000, 1024, 1024, false, false).unwrap();
            assert!(b.keys_last.is_none(), "BLAS place must invalidate BLAS key snapshot");
            let snap2 = b.snapshot().expect("rebuilt snapshot");
            assert_ne!(snap2.0, snap1.0);
        }
    }
}
