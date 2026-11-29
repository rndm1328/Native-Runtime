//! The core: the game's build requests done as Direct3D 12 builds on the real device and list.
//! Every structure is ours, keyed by the game's destination address. Nothing is written there,
//! except with native ray tracing's images on ([`images`]): then each destination gets the
//! console-form image the game's own walks read (`xlate::nativert`), and the top levels are
//! listed in a registry the engine programs' ray queries find our structure by.

use std::collections::BTreeMap;
use std::ffi::c_void;

use windows::core::{s, HRESULT};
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
static IMAGE_COPIES: host::Counter = host::Counter::new("rt: images copied with a compaction or clone");
static NO_VIEW: host::Counter = host::Counter::new("rt: top levels left out of the registry: gfx made no view of our structure (its rays find nothing)");
static IMAGE_STRIDE: host::Counter = host::Counter::new("rt: image geometry with a vertex stride of 0x8000 or more (the console's flag bits?), read as given");
static IMAGE_INDEX_FORMAT: host::Counter = host::Counter::new("rt: image geometry with an index format other than 16- or 32-bit, read as 32-bit");
static HEADERS: host::Counter = host::Counter::new("rt: top-level image headers made (one per distinct instance count, kept on the card)");
static REGISTRY: host::Counter = host::Counter::new("rt: native ray-tracing registry versions (top levels by game address)");

static BUILDS: host::Counter = host::Counter::new("rt: builds");
static REFITS: host::Counter = host::Counter::new("rt: refits");
static REFIT_REBUILT: host::Counter = host::Counter::new("rt: refit made a full build (source missing or not updatable)");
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
static GROWTH: host::Counter = host::Counter::new("rt: buffer growth");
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

struct Structure {
    /// Where it lives in the structure pool: the chunk's index.
    chunk: usize,
    va: u64,
    /// Our buffer's capacity.
    size: u64,
    /// The game's range we know it reserved at the key (what it was told), for eviction.
    span: u64,
    tlas: bool,
    updatable: bool,
    geom: (u32, u32),
    /// Top level: our instance descriptions and the per-instance table, and their capacity.
    instances: Option<(ID3D12Resource, ID3D12Resource, u32)>,
    /// Slot in `post` holding our own copy of the compacted size.
    post_slot: Option<u32>,
    /// The image whose fixed part is written at the key ([`images`]): its shape (a top level's
    /// instance count with bit 63, a bottom level's hash of its geometry), and its bytes.
    image: Option<(u64, u64)>,
    /// A top level's structure view for the registry: (our address it shows, its game slot).
    view: Option<(u64, u32)>,
}

/// One destination's image work, recorded after the builds.
struct ImagePlan {
    /// The image's card address (the destination's home).
    dest: u64,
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

pub struct Builder {
    dev: ID3D12Device5,
    map: BTreeMap<u64, Structure>,
    scratch: Option<(ID3D12Resource, u64)>,
    retired: Vec<ID3D12Resource>,
    /// The per-geometry table: the processor's rows (free ranges reused), and the card's version,
    /// a default-heap buffer replaced whole when a row changes. A version the card may still read
    /// is never written: the old one is released after the card is past the lists recorded so far.
    rows: Vec<GeometryEntry>,
    rows_free: Vec<(u32, u32)>,
    rows_changed: bool,
    geo: ID3D12Resource,
    /// The key snapshot the instance pass reads, in its own default-heap buffer, replaced (and
    /// the old one released the same way) on change: (buffer, its address, rows).
    keys_last: Option<(ID3D12Resource, u64, u32)>,
    post_free: Vec<u32>,
    pool: Pool,
    /// What the card writes for us: [0] instance misses, then u64 slots of compacted sizes.
    /// Written in a default-heap buffer, copied to read-back memory at the end of each call that
    /// wrote it, read by the processor after the game's own fence (memory kind 3).
    post_gpu: ID3D12Resource,
    post_rb: Mapped,
    /// 256 bytes of NaN: the inactive primitive a geometry left out becomes ([`valid::emptied`]).
    nan: Mapped,
    post_cap: u32,
    post_used: u32,
    misses_seen: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// image.hlsl's passes: copy, vertices, compacted.
    image_pso: [ID3D12PipelineState; 3],
    /// The registry ([`images`]): top levels by game address to (game slot of our view, instance
    /// count); its card version (an upload buffer, replaced whole on change), and whether it changed.
    registered: BTreeMap<u64, (u32, u32)>,
    registry: Option<ID3D12Resource>,
    registry_changed: bool,
    /// Top-level image headers and trees on the card, by instance count: a count seen before
    /// costs a card copy, never the processor.
    // ponytail: one buffer per distinct count for the run; an LRU if a counter shows many counts.
    headers: std::collections::HashMap<u32, ID3D12Resource>,
    /// A structure no ray hits, for instances naming one we never built: (structure, its
    /// vertices and scratch), built on the first list that needs it.
    empty: Option<(ID3D12Resource, [ID3D12Resource; 2])>,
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

const POST_SLOTS: u32 = 8192;

/// A buffer, or None when the device refuses it (the run goes on: the work that needed it is
/// skipped, its structure reads empty).
unsafe fn buffer(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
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
    if let Err(e) = dev.CreateCommittedResource(hp, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) {
        host::log!("rt: buffer of {size} bytes refused by the device: {e}");
        return host::stop!("rt: the device refused a buffer", None);
    }
    let r = r?;
    mem::ledger::resource("rt: acceleration structures and scratch", &r);
    Some(r)
}

unsafe fn mapped(dev: &ID3D12Device5, hp: &D3D12_HEAP_PROPERTIES, size: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> Option<Mapped> {
    let buf = buffer(dev, hp, size, uav, state)?;
    let mut ptr = std::ptr::null_mut();
    if buf.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
        return host::stop!("rt: a buffer of ours could not be mapped", None);
    }
    std::ptr::write_bytes(ptr as *mut u8, 0, size as usize);
    Some(Mapped { buf, ptr: ptr as *mut u8 })
}

/// Card memory for structures: large buffers carved at the structure alignment, so a structure
/// is a range, not an allocation of its own. A chunk is released (after the card is past the
/// lists recorded so far) once nothing in it lives and it is no longer the one being carved.
// ponytail: freed ranges are not reused inside a chunk, so a chunk pinned by a few long-lived
// structures stays whole; a free list released by gfx's fence if the pool's bytes keep climbing.
#[derive(Default)]
struct Pool {
    /// (buffer, its address, size, bytes still in use); None once released.
    chunks: Vec<Option<(ID3D12Resource, u64, u64, u64)>>,
    /// The chunk being carved and its next free byte.
    head: u64,
}

impl Pool {
    /// Each new chunk holds at least this much, or the structure asking, whichever is larger.
    const CHUNK: u64 = 64 << 20;

    unsafe fn alloc(&mut self, dev: &ID3D12Device5, size: u64, retired: &mut Vec<ID3D12Resource>) -> Option<(usize, u64)> {
        let fits = matches!(self.chunks.last(), Some(Some(c)) if self.head + size <= c.2);
        if !fits {
            let last = self.chunks.len().wrapping_sub(1);
            if matches!(self.chunks.last(), Some(Some(c)) if c.3 == 0) {
                retired.push(self.chunks[last].take().unwrap().0);
            }
            let n = size.max(Self::CHUNK);
            let b = buffer(dev, &heap(D3D12_HEAP_TYPE_DEFAULT), n, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
            let va = b.GetGPUVirtualAddress();
            host::log!("rt: a structure pool chunk at card address {va:#x} ({n:#x} bytes)");
            self.chunks.push(Some((b, va, n, 0)));
            self.head = 0;
            POOL_CHUNKS.hit();
        }
        let k = self.chunks.len() - 1;
        let c = self.chunks[k].as_mut().unwrap();
        let va = c.1 + self.head;
        self.head += size;
        c.3 += size;
        Some((k, va))
    }

    fn free(&mut self, k: usize, size: u64, retired: &mut Vec<ID3D12Resource>) {
        let c = self.chunks[k].as_mut().unwrap();
        c.3 -= size;
        if c.3 == 0 && k + 1 != self.chunks.len() {
            retired.push(self.chunks[k].take().unwrap().0);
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

/// Diag: one build as the card gets it, logged for the first 160: its destination, source and
/// scratch, and every range its geometry or instances name, by card address and length. A page
/// fault's address (the removal report, or the driver's own report) is looked up among these: in
/// a range, just past one, or in none (runs ao1, rt1, ru1: the card faulted in the second batch
/// of bottom-level builds at an address in no resource).
unsafe fn build_note(list: &ID3D12GraphicsCommandList4, d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, scratch: u64) {
    if BUILD_NOTES.hit() > 160 {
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
static INDEX_PAST: host::Counter = host::Counter::new("rt: geometries with an index at or past their vertex count (the card would read a vertex outside the range the build names: the first 32 logged)");
static INDEX_UNREAD: host::Counter = host::Counter::new("rt: geometries whose indices could not be read from the game's memory (not checked)");

/// `VICTORY_RT_INDEX_GUARD=1`: a geometry with an index past its vertex count is left empty (not
/// the default until a card run has shown what the count finds).
fn index_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_INDEX_GUARD").as_deref() == Ok("1"))
}

/// The largest of `count` indices of `bytes` bytes each in `data`.
fn largest_index(data: &[u8], bytes: usize, count: usize) -> u32 {
    data.chunks_exact(bytes).take(count).map(|c| if bytes == 2 { u16::from_le_bytes([c[0], c[1]]) as u32 } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }).max().unwrap_or(0)
}

/// Whether the index buffer at game address `at` holds an index at or past `vertices`, read from
/// the game's own memory (a streaming-pool address through the pool's processor window). False
/// when there is nothing to check or the bytes cannot be read (counted). Each (address, counts,
/// format) is read once: a refit names the same indices again.
unsafe fn indices_past(at: u64, format: DXGI_FORMAT, count: u32, vertices: u32) -> bool {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows::Win32::System::Threading::GetCurrentProcess;
    let bytes = match format {
        DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R16_TYPELESS => 2usize,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS => 4,
        _ => return false,
    };
    if at == 0 || count == 0 || vertices == 0 {
        return false;
    }
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<(u64, u32, u32, usize), bool>>> = std::sync::Mutex::new(None);
    let key = (at, count, vertices, bytes);
    if let Some(&r) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)) {
        return r;
    }
    // Where the processor reads the address: the pool's processor window for a pool address.
    let cpu = match mem::pool_windows() {
        Some(w) if at >= w.gpu as u64 && at - (w.gpu as u64) < w.window as u64 => w.cpu as u64 + (at - w.gpu as u64),
        _ => at,
    };
    let len = count as usize * bytes;
    let mut data = vec![0u8; len];
    let mut got = 0usize;
    // SAFETY: a copy by the kernel into our own buffer; an unreadable source fails the call.
    if ReadProcessMemory(GetCurrentProcess(), cpu as *const _, data.as_mut_ptr() as *mut _, len, Some(&mut got)).is_err() || got != len {
        INDEX_UNREAD.hit();
        return false;
    }
    let top = largest_index(&data, bytes, count as usize);
    let past = top >= vertices;
    if past {
        if INDEX_PAST.hit() <= 32 {
            // Diag: how many are past, the smallest, and the first values as the game's memory holds them.
            let all: Vec<u32> = data.chunks_exact(bytes).map(|c| if bytes == 2 { u16::from_le_bytes([c[0], c[1]]) as u32 } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }).collect();
            let over = all.iter().filter(|&&i| i >= vertices).count();
            let low = all.iter().copied().min().unwrap_or(0);
            let first_over = all.iter().position(|&i| i >= vertices).unwrap_or(0);
            host::log!(
                "rt: a geometry of {count} indices ({bytes} bytes each) at {at:#x} holds index {top}, with {vertices} vertices named: {over} at or past it (the first is index number {first_over}), smallest {low}; the first values {:x?}; the last {:x?}",
                &all[..all.len().min(36)],
                &all[all.len().saturating_sub(12)..]
            );
        }
    } else {
        INDEX_CHECKED.hit();
    }
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() < 1 << 16 {
        m.insert(key, past);
    }
    past
}

static STRIDE_HIGH: host::Counter = host::Counter::new("rt: geometry strides with bits above the low 32 set (the console uses the low 32 only: taken so)");

/// The console uses only the low 32 bits of a geometry's stride (its documentation of the
/// triangle description says so); the PC takes all 64. The stride is cut to its low 32 bits
/// before anything sizes a range by it or the card gets it.
unsafe fn stride32(d: &mut D3D12_RAYTRACING_GEOMETRY_DESC) {
    let s = if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES { &mut d.Anonymous.Triangles.VertexBuffer.StrideInBytes } else { &mut d.Anonymous.AABBs.AABBs.StrideInBytes };
    if *s > u32::MAX as u64 {
        STRIDE_HIGH.hit();
        *s &= u32::MAX as u64;
    }
}

static GAME_GEOMETRY: host::Counter = host::Counter::new("rt: triangle geometries the game named in builds");

/// The game's geometry with every address moved to its home. A geometry whose addresses have
/// no home is left empty (its index keeps its place). Returns the table entries and the misses.
unsafe fn translate(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home, nan: u64) -> (Vec<GeometryEntry>, u32) {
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
        stride32(d);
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
            let past = indices_past(t.IndexBuffer, t.IndexFormat, t.IndexCount, t.VertexCount);
            let vb = home(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes);
            let ib = if t.IndexFormat == DXGI_FORMAT_UNKNOWN { Some(0) } else { home(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)) };
            let (vb, ib) = if past && index_guard() { (None, None) } else { (vb, ib) };
            let tr = if t.Transform3x4 == 0 { Some(0) } else { home(t.Transform3x4, 48) };
            match (vb, ib, tr) {
                _ if !formed => valid::emptied(d, nan),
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
    /// Top level: (game instance descriptions' home, count, our descriptions, our table).
    patch: Option<(u64, u32, u64, u64)>,
    key: u64,
    image: Option<ImagePlan>,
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
            let mut b = Builder {
                geo: buffer(&dev, &heap(D3D12_HEAP_TYPE_DEFAULT), 256, false, D3D12_RESOURCE_STATE_COMMON)?,
                post_gpu: buffer(&dev, &heap(D3D12_HEAP_TYPE_DEFAULT), POST_SLOTS as u64 * 8, true, D3D12_RESOURCE_STATE_COMMON)?,
                post_rb: mapped(&dev, &heap(D3D12_HEAP_TYPE_READBACK), POST_SLOTS as u64 * 8, false, D3D12_RESOURCE_STATE_COPY_DEST)?,
                nan: {
                    let m = mapped(&dev, &heap(D3D12_HEAP_TYPE_UPLOAD), 256, false, D3D12_RESOURCE_STATE_GENERIC_READ)?;
                    std::slice::from_raw_parts_mut(m.ptr as *mut f32, 64).fill(f32::NAN);
                    m
                },
                post_cap: POST_SLOTS,
                dev,
                map: BTreeMap::new(),
                scratch: None,
                retired: Vec::new(),
                rows: Vec::new(),
                rows_free: Vec::new(),
                rows_changed: false,
                keys_last: None,
                post_free: Vec::new(),
                pool: Pool::default(),
                post_used: 1,
                misses_seen: 0,
                root,
                pso,
                image_pso,
                registered: BTreeMap::new(),
                registry: None,
                // An empty registry first, so a program that traces always has one bound.
                registry_changed: images(),
                headers: Default::default(),
                empty: None,
            };
            b.flush_registry();
            Some(b)
        }
    }

    /// The registry's new version to the card (an upload buffer the card reads, never written
    /// again: the old one is released after the lists recorded so far), if it changed. Header
    /// [count, 0, 0, 0], then 64 bytes a top level sorted by game address: address (2 dwords),
    /// the game slot of our structure's view, the instance count, the image's address (2).
    unsafe fn flush_registry(&mut self) {
        if !std::mem::take(&mut self.registry_changed) {
            return;
        }
        let mut w: Vec<u32> = vec![self.registered.len() as u32, 0, 0, 0];
        for (&k, &(slot, n)) in &self.registered {
            w.extend([k as u32, (k >> 32) as u32, slot, n, k as u32, (k >> 32) as u32]);
            w.extend([0; 10]);
        }
        let Some(m) = mapped(&self.dev, &heap(D3D12_HEAP_TYPE_UPLOAD), w.len() as u64 * 4, false, D3D12_RESOURCE_STATE_GENERIC_READ) else {
            self.registry_changed = true;
            return;
        };
        std::ptr::copy_nonoverlapping(w.as_ptr() as *const u8, m.ptr, w.len() * 4);
        gfx::set_rt_table(m.buf.GetGPUVirtualAddress());
        if let Some(old) = self.registry.replace(m.buf) {
            self.retired.push(old);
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
                    if !valid::form(d) {
                        valid::emptied(d, self.nan.buf.GetGPUVirtualAddress());
                    }
                }
            }
            i.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            i.Anonymous.pGeometryDescs = g.as_ptr();
        }
        let mut info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO = Default::default();
        unsafe { self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&i, &mut info) };
        // The game sizes the destination from this: the image must fit there too.
        if images() {
            info.ResultDataMaxSizeInBytes = info.ResultDataMaxSizeInBytes.max(unsafe { image_shape(inputs) }.0);
        }
        info
    }

    /// Our structure's GPU address for a game destination address.
    pub fn structure(&self, game: u64) -> Option<u64> {
        self.map.get(&game).map(|s| s.va)
    }
    /// A top-level structure's per-instance table (`INSTANCE_ENTRY` bytes per instance).
    pub fn instance_table(&self, game: u64) -> Option<u64> {
        self.map.get(&game)?.instances.as_ref().map(|i| unsafe { i.1.GetGPUVirtualAddress() })
    }
    /// The per-geometry table (`GeometryEntry`), indexed by an instance's geometry base plus the
    /// committed geometry index.
    pub fn geometry_table(&self) -> u64 {
        unsafe { self.geo.GetGPUVirtualAddress() }
    }
    /// Buffers no longer ours to use; release them once the card is past the lists recorded so far.
    pub fn drain_retired(&mut self) -> Vec<ID3D12Resource> {
        std::mem::take(&mut self.retired)
    }

    /// The structure keyed at `key`, with room for `size` bytes: the one already there if it fits,
    /// else a new one, after evicting every structure whose game range meets [key, key + span).
    unsafe fn place(&mut self, key: u64, size: u64, span: u64, tlas: bool) -> Option<&mut Structure> {
        let fits = matches!(self.map.get(&key), Some(s) if s.size >= size && s.tlas == tlas);
        if !fits {
            let end = key + span.max(1);
            let dead: Vec<u64> = self.map.range(..end).filter(|(k, s)| **k == key || **k + s.span > key).map(|(k, _)| *k).collect();
            for k in dead {
                if k != key {
                    EVICTED.hit();
                }
                self.drop_key(k);
            }
            let size = align(size);
            let (chunk, va) = self.pool.alloc(&self.dev, size, &mut self.retired)?;
            self.map.insert(key, Structure { chunk, va, size, span, tlas, updatable: false, geom: (0, 0), instances: None, post_slot: None, image: None, view: None });
            self.keys_changed();
        }
        let s = self.map.get_mut(&key).unwrap();
        s.span = span;
        Some(s)
    }

    /// The structure at `key` gone: its pool range, table rows, compacted-size slot and registry
    /// entry freed, its buffers retired after the lists recorded so far.
    unsafe fn drop_key(&mut self, k: u64) {
        let Some(s) = self.map.remove(&k) else { return };
        self.geo_free(s.geom);
        self.post_free.extend(s.post_slot);
        self.unregister(k);
        self.pool.free(s.chunk, s.size, &mut self.retired);
        if let Some((a, b, _)) = s.instances {
            self.retired.extend([a, b]);
        }
        self.keys_changed();
    }

    unsafe fn harvest_misses(&mut self) {
        let now = std::ptr::read_volatile(self.post_rb.ptr as *const u32);
        INST_NOT_FOUND.add(now.wrapping_sub(self.misses_seen) as u64);
        self.misses_seen = now;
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
            entries = translate(&mut geoms, home, self.nan.buf.GetGPUVirtualAddress()).0;
            inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            inputs.Anonymous.pGeometryDescs = geoms.as_ptr();
        }

        let src_key = d.desc.SourceAccelerationStructureData;
        let mut src_va = 0;
        if flags & PERFORM_UPDATE != 0 {
            match self.map.get(&src_key) {
                Some(s) if s.updatable && s.tlas == tlas => src_va = s.va,
                _ => {
                    REFIT_REBUILT.hit();
                    flags &= !PERFORM_UPDATE;
                }
            }
        }
        let update = flags & PERFORM_UPDATE != 0;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags);
        let mut info = Default::default();
        self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let size = if update && src_key != key { self.map[&src_key].size } else { info.ResultDataMaxSizeInBytes };
        let scratch = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        // What the game was told for its own inputs (it sized its allocation from that).
        let span = span.unwrap_or_else(|| {
            let told = if game_flags == flags {
                size
            } else {
                let mut g = inputs;
                g.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(game_flags & !PERFORM_UPDATE);
                let mut gi = Default::default();
                self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&g, &mut gi);
                gi.ResultDataMaxSizeInBytes
            };
            told.max(shape.as_ref().map_or(0, |s| s.0))
        });

        let n = inputs.NumDescs;
        let dev = self.dev.clone();
        let s = if update && src_key == key { self.map.get_mut(&key).unwrap() } else { self.place(key, size, span, tlas)? };
        s.updatable = flags & ALLOW_UPDATE != 0;
        let va = s.va;
        let mut patch = None;
        if tlas {
            if s.instances.as_ref().map_or(true, |i| i.2 < n) {
                let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
                let st = D3D12_RESOURCE_STATE_COMMON;
                let old = s.instances.replace((buffer(&dev, &dh, n as u64 * 64, true, st)?, buffer(&dev, &dh, n as u64 * INSTANCE_ENTRY, true, st)?, n.max(1)));
                if let Some((a, b, _)) = old {
                    GROWTH.hit();
                    self.retired.extend([a, b]);
                }
            }
            let s = self.map.get_mut(&key).unwrap();
            let (a, b, _) = s.instances.as_ref().unwrap();
            let ours = a.GetGPUVirtualAddress();
            inputs.Anonymous.InstanceDescs = ours;
            if let Some(src) = patch_src {
                patch = Some((src, n, ours, b.GetGPUVirtualAddress()));
            }
        } else {
            let old = s.geom;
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
        if want_compact {
            let slot = match self.map[&key].post_slot {
                Some(slot) => slot,
                None => self.post_alloc(),
            };
            self.map.get_mut(&key).unwrap().post_slot = Some(slot);
            post.push(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC { DestBuffer: self.post_gpu.GetGPUVirtualAddress() + slot as u64 * 8, InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE });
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
            key,
            image,
        })
    }

    /// The image at `key` for a build of `n` instances (top level) or of `geoms` (bottom level,
    /// as translated: card addresses, emptied where memory was not found) with `shape`; None (and
    /// a top level out of the registry) when the destination cannot hold it.
    unsafe fn image_plan(&mut self, key: u64, tlas: bool, n: u32, shape: (u64, Vec<(u32, u32)>), geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], room: Option<u64>) -> Option<ImagePlan> {
        let (bytes, shape) = shape;
        let bytes = if tlas { img::tlas_image_size(n) } else { bytes };
        let refuse = |b: &mut Self, c: &'static host::Counter| {
            c.hit();
            b.unregister(key);
            if b.map.get_mut(&key).unwrap().image.take().is_some() && !tlas {
                b.keys_changed();
            }
            None
        };
        if let Some(r) = room.filter(|&r| r < bytes) {
            crate::contract::found(crate::contract::Kind::ImageRoom, 1, || format!("rehydrate Dest {key:#x}: an image of {bytes:#x} bytes, the stored blob leaves {r:#x}"));
            return refuse(self, &IMAGE_NO_ROOM);
        }
        let Some(dest) = crate::dest_home(key, bytes) else {
            // The game sized the destination from our prebuild, which counts the image.
            crate::contract::found(crate::contract::Kind::ImageRoom, 0, || format!("Dest {key:#x}: an image of {bytes:#x} bytes, no card buffer with unordered access holding it"));
            return refuse(self, &IMAGE_NO_HOME);
        };
        let sig = if tlas {
            1 << 63 | u64::from(n)
        } else {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            shape.hash(&mut h);
            h.finish() & !(1 << 63)
        };
        if !tlas && self.map[&key].image.is_none() {
            self.keys_changed();
        }
        let s = self.map.get_mut(&key).unwrap();
        let new = s.image != Some((sig, bytes));
        let fixed = new.then(|| {
            IMAGES.hit();
            if tlas {
                let len = img::instance_offset(n, 0);
                if let Some(h) = self.headers.get(&n) {
                    return Fixed::Card(h.GetGPUVirtualAddress(), len);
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
        s.image = Some((sig, bytes));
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
                if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && d.Anonymous.Triangles.VertexBuffer.StartAddress != 0 {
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
        Some(ImagePlan { dest, fixed, verts, records, bytes })
    }

    /// One degenerate triangle at the origin: a valid structure that no ray hits.
    unsafe fn build_empty(&mut self, list: &ID3D12GraphicsCommandList4) -> Option<()> {
        let vb = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), 256, false, D3D12_RESOURCE_STATE_COMMON)?;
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
        self.dev.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let dh = heap(D3D12_HEAP_TYPE_DEFAULT);
        let s = buffer(&self.dev, &dh, info.ResultDataMaxSizeInBytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)?;
        let sc = buffer(&self.dev, &dh, info.ScratchDataSizeInBytes, true, D3D12_RESOURCE_STATE_COMMON)?;
        let d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: s.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: sc.GetGPUVirtualAddress(),
        };
        list.BuildRaytracingAccelerationStructure(&d, None);
        self.empty = Some((s, [vb, sc]));
        Some(())
    }

    /// The key snapshot no longer matches: the next instance pass makes a new one.
    fn keys_changed(&mut self) {
        if let Some((old, ..)) = self.keys_last.take() {
            self.retired.push(old);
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

    /// u64 slots after the miss counter (which takes slot 0): a freed one first, else the next;
    /// room is made by `post_room`.
    unsafe fn post_alloc(&mut self) -> u32 {
        if let Some(slot) = self.post_free.pop() {
            return slot;
        }
        let slot = self.post_used;
        self.post_used += 1;
        assert!(self.post_used <= self.post_cap);
        slot
    }

    /// `data` in a new default-heap buffer, copied on `list` from an upload buffer that is
    /// released once the card is past this list. Neither is ever written again, so nothing the
    /// card may still read changes under it.
    // ponytail: two committed buffers per change of a table; a staging ring if a counter shows
    // changes every frame.
    unsafe fn upload(&mut self, list: &ID3D12GraphicsCommandList4, data: &[u8]) -> Option<ID3D12Resource> {
        let n = data.len() as u64;
        let dst = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), n, false, D3D12_RESOURCE_STATE_COMMON)?;
        if n != 0 {
            let st = mapped(&self.dev, &heap(D3D12_HEAP_TYPE_UPLOAD), n, false, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len());
            // A buffer in the common state is promoted to the copy's state, then handed back to
            // common, so the passes that read it promote it to theirs.
            list.CopyBufferRegion(&dst, 0, &st.buf, 0, n);
            transition(list, &dst, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            self.retired.push(st.buf);
        }
        Some(dst)
    }

    /// The geometry table's rows to the card, on `list`, if any changed.
    unsafe fn flush_rows(&mut self, list: &ID3D12GraphicsCommandList4) {
        if std::mem::take(&mut self.rows_changed) {
            let rows = std::mem::take(&mut self.rows);
            let g = self.upload(list, bytes(&rows));
            let Some(g) = g else {
                self.rows = rows;
                self.rows_changed = true;
                return;
            };
            TABLE_VERSIONS.hit();
            self.rows = rows;
            self.retired.push(std::mem::replace(&mut self.geo, g));
        }
    }

    /// Room for `more` slots, the card's values carried into the larger buffer on `list`.
    unsafe fn post_room(&mut self, list: &ID3D12GraphicsCommandList4, more: u32) -> bool {
        let need = self.post_used + more;
        if need <= self.post_cap {
            return true;
        }
        GROWTH.hit();
        let cap = need.max(self.post_cap * 2);
        let (Some(gpu), Some(rb)) = (buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), cap as u64 * 8, true, D3D12_RESOURCE_STATE_COMMON), mapped(&self.dev, &heap(D3D12_HEAP_TYPE_READBACK), cap as u64 * 8, false, D3D12_RESOURCE_STATE_COPY_DEST)) else {
            return false;
        };
        std::ptr::copy_nonoverlapping(self.post_rb.ptr, rb.ptr, self.post_cap as usize * 8);
        list.CopyBufferRegion(&gpu, 0, &self.post_gpu, 0, self.post_cap as u64 * 8);
        transition(list, &gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        self.retired.push(std::mem::replace(&mut self.post_gpu, gpu));
        self.retired.push(std::mem::replace(&mut self.post_rb, rb).buf);
        self.post_cap = cap;
        true
    }

    /// The sorted (game address, our address, geometry base) table of every bottom-level
    /// structure, made once per change on `list` (the previous one released as `upload` says).
    unsafe fn snapshot(&mut self, list: &ID3D12GraphicsCommandList4) -> Option<(u64, u32)> {
        if let Some((_, va, n)) = self.keys_last {
            return Some((va, n));
        }
        // With images, a bottom level without one is not listed: its instances get the empty
        // structure and mask 0 (counted), not candidates in a structure the game's walk would
        // test whatever bytes lie at the destination for.
        let rows: Vec<[u64; 4]> = self.map.iter().filter(|(_, s)| !s.tlas && (!images() || s.image.is_some())).map(|(k, s)| [*k, s.va, s.geom.0 as u64, 0]).collect();
        let b = self.upload(list, bytes(&rows))?;
        TABLE_VERSIONS.hit();
        let at = (b.GetGPUVirtualAddress(), rows.len() as u32);
        if let Some((old, ..)) = self.keys_last.replace((b, at.0, at.1)) {
            self.retired.push(old);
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
        let any_top = descs.iter().any(|d| d.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
        if any_top && self.empty.is_none() && self.build_empty(list).is_none() {
            return false;
        }
        let compactions = descs.iter().map(|d| slice(d.postbuild, d.num_postbuild).iter().filter(|p| p.InfoType == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE).count() as u32).sum();
        if !self.post_room(list, compactions) {
            return false;
        }
        let plans: Vec<Planned> = descs.iter().enumerate().filter_map(|(i, d)| self.plan(d, home, span, rooms.map(|r| r[i]))).collect();
        if plans.is_empty() {
            self.flush_registry();
            return false;
        }
        for p in &plans {
            if p.image.is_some() && p.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
                self.register(p.key, p.desc.Inputs.NumDescs);
            }
        }
        let total: u64 = plans.iter().map(|p| align(p.scratch)).sum();
        if self.scratch.as_ref().map_or(true, |s| s.1 < total) {
            let size = total.max(self.scratch.as_ref().map_or(0, |s| s.1 * 2));
            let Some(b) = buffer(&self.dev, &heap(D3D12_HEAP_TYPE_DEFAULT), size, true, D3D12_RESOURCE_STATE_COMMON) else {
                self.flush_registry();
                return false;
            };
            host::log!("rt: the scratch buffer at card address {:#x} ({size:#x} bytes)", b.GetGPUVirtualAddress());
            if let Some((old, _)) = self.scratch.replace((b, size)) {
                GROWTH.hit();
                self.retired.push(old);
            }
        }
        let scratch = self.scratch.as_ref().unwrap().0.GetGPUVirtualAddress();
        // Earlier work on the scratch and on structures this call reads.
        uav_barrier(list);
        let mut off = 0;
        let mut bottom_before = false;
        let mut patched = false;
        let mut emits = Vec::new();
        let mut post_written = false;
        let mut images = Vec::new();
        let mut compacted = Vec::new();
        for mut p in plans {
            post_written |= p.patch.is_some() || p.ours;
            let tlas = p.desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            if tlas && bottom_before {
                uav_barrier(list);
                bottom_before = false;
            }
            if let Some((src, n, ours, table)) = p.patch {
                // No key list (a refused buffer): this top level is not built this time (it keeps what
                // it held).
                let Some((keys, entries)) = self.snapshot(list) else { continue };
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.pso);
                let e = self.empty.as_ref().unwrap().0.GetGPUVirtualAddress();
                let rec = p.image.as_ref().and_then(|i| i.records);
                let k = [n, entries, e as u32, (e >> 32) as u32, u32::from(rec.is_some()), 0, 0, 0, 0, 0, 0, 0];
                let post = self.post_gpu.GetGPUVirtualAddress();
                list.SetComputeRoot32BitConstants(0, 12, k.as_ptr() as *const c_void, 0);
                list.SetComputeRootShaderResourceView(1, src);
                list.SetComputeRootShaderResourceView(2, keys);
                list.SetComputeRootShaderResourceView(3, src);
                list.SetComputeRootUnorderedAccessView(4, ours);
                list.SetComputeRootUnorderedAccessView(5, table);
                list.SetComputeRootUnorderedAccessView(6, post);
                list.SetComputeRootUnorderedAccessView(7, rec.unwrap_or(post));
                list.Dispatch(n.div_ceil(64), 1, 1);
                uav_barrier(list);
                patched = true;
            }
            p.desc.ScratchAccelerationStructureData = scratch + off;
            off += align(p.scratch);
            // Nothing that breaks Direct3D 12's rules reaches the card: the structure is dropped
            // (instances naming it are left out), its image and size report with it.
            if !valid::build(&p.desc) {
                self.drop_key(p.key);
                continue;
            }
            build_note(list, &p.desc, p.scratch);
            list.BuildRaytracingAccelerationStructure(&p.desc, if p.post.is_empty() { None } else { Some(&p.post) });
            bottom_before |= !tlas;
            // With an image, the game is told the larger of the compacted size and the image's
            // (image.hlsl's `compacted`, from our own slot), so a compacted copy holds the image.
            let ours = self.map[&p.key].post_slot.filter(|_| p.ours);
            match (p.emit, &p.image, ours) {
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
            self.write_images(list, &images, &compacted);
            patched = true;
        }
        if post_written {
            // The card's values to read-back memory; the buffer back to common for the next call.
            transition(list, &self.post_gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&self.post_rb.buf, 0, &self.post_gpu, 0, self.post_used as u64 * 8);
            transition(list, &self.post_gpu, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        self.flush_rows(list);
        self.flush_registry();
        patched
    }

    /// Records the image passes ([`images`]) on `list`: each image's processor-made bytes, each
    /// bottom level's vertex passes, then each compacted size the game is told: (its home, our
    /// slot, the image's bytes). The builds' results and our slots are complete first.
    unsafe fn write_images(&mut self, list: &ID3D12GraphicsCommandList4, images: &[ImagePlan], compacted: &[(u64, u32, u64)]) {
        uav_barrier(list);
        list.SetComputeRootSignature(&self.root);
        for im in images {
            let src = match &im.fixed {
                None => None,
                Some(Fixed::Card(va, len)) => Some((*va, *len)),
                Some(Fixed::Bytes(f, None)) => {
                    let Some(st) = mapped(&self.dev, &heap(D3D12_HEAP_TYPE_UPLOAD), f.len() as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ) else { continue };
                    std::ptr::copy_nonoverlapping(f.as_ptr(), st.ptr, f.len());
                    let va = st.buf.GetGPUVirtualAddress();
                    self.retired.push(st.buf);
                    Some((va, f.len() as u64))
                }
                Some(Fixed::Bytes(f, Some(n))) => {
                    let Some(b) = self.upload(list, f) else { continue };
                    let va = b.GetGPUVirtualAddress();
                    self.headers.insert(*n, b);
                    HEADERS.hit();
                    Some((va, f.len() as u64))
                }
            };
            if let Some((va, len)) = src {
                self.pass(list, 0, [(len / 16) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [va; 3], im.dest, len / 16);
            }
            for v in &im.verts {
                IMAGE_NODES.hit();
                self.pass(list, 1, v.k, [v.vb, v.ib, v.tr], im.dest, u64::from(v.k[0]));
            }
        }
        for &(at, slot, bytes) in compacted {
            list.SetComputeRootUnorderedAccessView(5, self.post_gpu.GetGPUVirtualAddress());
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
            return false;
        };
        let (va, mut size, span, tlas, geom, slot, image) = (s.va, s.size, s.span, s.tlas, s.geom, s.post_slot, s.image);
        let compacted = if compact { slot.map_or(0, |i| std::ptr::read_volatile((self.post_rb.ptr as *const u64).add(i as usize))) } else { 0 };
        if compact && compacted == 0 {
            COMPACT_NOT_READY.hit();
        } else {
            size = compacted;
        }
        // The game sized the copy's destination from the compacted size we told it.
        let Some(d) = self.place(dest, size, if compacted == 0 { span } else { compacted }, tlas) else { return false };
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
        list.CopyRaytracingAccelerationStructure(dva, va, mode);
        self.flush_rows(list);
        COPIES.hit();
        let Some((sig, bytes)) = image else { return false };
        let (Some(from), Some(to)) = (crate::dest_home(src, bytes), crate::dest_home(dest, bytes)) else {
            IMAGE_NO_HOME.hit();
            self.unregister(dest);
            if self.map.get_mut(&dest).unwrap().image.take().is_some() {
                self.keys_changed();
            }
            return false;
        };
        IMAGE_COPIES.hit();
        if self.map.get_mut(&dest).unwrap().image.replace((sig, bytes)).is_none() && !tlas {
            self.keys_changed();
        }
        if tlas {
            self.register(dest, sig as u32);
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
            if found { REHYD_FOUND.hit() } else { REHYD_MISSING.hit() };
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

/// Whether every address of the geometry has a home (no counting: the build that follows counts).
unsafe fn translate_probe(g: &mut [D3D12_RAYTRACING_GEOMETRY_DESC], home: Home) -> bool {
    g.iter_mut().for_each(|d| stride32(d));
    g.iter().all(|d| {
        if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
            let t = &d.Anonymous.Triangles;
            home(t.VertexBuffer.StartAddress, t.VertexCount as u64 * t.VertexBuffer.StrideInBytes).is_some()
                && (t.IndexFormat == DXGI_FORMAT_UNKNOWN || home(t.IndexBuffer, t.IndexCount as u64 * index_bytes(t.IndexFormat)).is_some())
                && (t.Transform3x4 == 0 || home(t.Transform3x4, 48).is_some())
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

    /// A stride's high 32 bits are not the console's: 0x1_0000_000c is a stride of 12, for
    /// triangles and for boxes; a stride within 32 bits is kept.
    #[test]
    fn a_stride_is_its_low_32_bits() {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut t = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        t.Anonymous.Triangles.VertexBuffer.StrideInBytes = 0x1_0000_000c;
        let mut b = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS, ..Default::default() };
        b.Anonymous.AABBs.AABBs.StrideInBytes = 0xffff_ffff_0000_0018;
        let mut k = D3D12_RAYTRACING_GEOMETRY_DESC { Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, ..Default::default() };
        k.Anonymous.Triangles.VertexBuffer.StrideInBytes = 16;
        unsafe {
            super::stride32(&mut t);
            super::stride32(&mut b);
            super::stride32(&mut k);
            assert_eq!(t.Anonymous.Triangles.VertexBuffer.StrideInBytes, 12);
            assert_eq!(b.Anonymous.AABBs.AABBs.StrideInBytes, 0x18);
            assert_eq!(k.Anonymous.Triangles.VertexBuffer.StrideInBytes, 16);
        }
    }
}
