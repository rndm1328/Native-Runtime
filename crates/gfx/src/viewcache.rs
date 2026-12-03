//! Views made once, as a PC renderer makes them: each distinct (kind, resource, description) is
//! created once into a processor-only heap of ours and copied to wherever the game writes it
//! after that. A copy costs a small fraction of a create (the load probe: 0.04 us against
//! 1.8 us on the software renderer). `VICTORY_VIEW_CACHE=0` makes every view directly instead.
//!
//! An entry holds a reference on its resources, so their addresses cannot be reused under it.
//! Each present sweeps one of the 64 shards (`frame_done`), letting go of entries whose resources
//! only the cache still holds or that were not used in the last 64 presents (views of per-frame
//! data at addresses that do not come back) and reusing their slots without a 64-present stall.

use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const CHUNK: u32 = 1 << 14;
const SHARDS: usize = 64;

/// Fast non-cryptographic hasher for internal `Key` lookups (no SipHash overhead on 56-byte keys).
#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(0x517cc1b727220a95);
            i += 1;
        }
        self.0 = h;
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[inline]
fn shard_of(key: &Key) -> usize {
    // Mix all 5 descriptor words (including buffer `FirstElement` in `key.3[2]` and `NumElements`
    // in `key.3[3]`) so views over one large shared heap resource spread evenly across all shards
    // instead of piling onto a single shard mutex and sweep.
    let mut h = (key.1 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ ((key.0 as u64) << 1)
        ^ (key.2 as u64).rotate_left(7)
        ^ key.3[0]
        ^ key.3[1].rotate_left(13)
        ^ key.3[2].rotate_left(29)
        ^ key.3[3].rotate_left(43)
        ^ key.3[4].rotate_left(53);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    ((h >> 32) as usize) & (SHARDS - 1)
}

#[inline]
fn cache_view_id(gen: u32, shard: usize, slot: u32) -> u64 {
    // Bit 63 is reserved for direct/bypass view IDs; 25-bit gen + 6-bit shard + 32-bit (slot+1).
    (((gen as u64) & 0x01ff_ffff) << 38) | (((shard as u64) & 0x3f) << 32) | (slot as u64 + 1)
}

#[inline]
fn key_hash(key: &Key) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(key.0);
    h.write_usize(key.1);
    h.write_usize(key.2);
    for w in key.3 {
        h.write_u64(w);
    }
    h.finish()
}

static HITS: host::Counter = host::Counter::new("gfx: views copied from the view cache (made before)");
static MADE: host::Counter = host::Counter::new("gfx: views made into the view cache (first of their kind)");
static FREED: host::Counter = host::Counter::new("gfx: view cache entries let go (resources released, or unused for 64 presents)");
static BYPASSED: host::Counter = host::Counter::new("gfx: views made straight at destination, bypassing the view cache (VICTORY_VIEW_CACHE_BYPASS=1)");
static BYPASS_SHADOW: host::Counter = host::Counter::new("gfx: views that would bypass the view cache (VICTORY_VIEW_CACHE_BYPASS=shadow: bypass form also made into scratch slot)");

/// I2 (`VICTORY_VIEW_CACHE_BYPASS=shadow|1|0`, default `1`): bypass the view cache for the
/// single-use dynamic buffer classes proven by D4 (`>=85%` single-use, `77.8%` of all misses).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BypassMode {
    Off = 0,
    Shadow = 1,
    On = 2,
}

static BYPASS_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
pub(crate) fn bypass_mode() -> BypassMode {
    let v = BYPASS_CACHE.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0 {
        return match v {
            2 => BypassMode::Shadow,
            3 => BypassMode::On,
            _ => BypassMode::Off,
        };
    }
    let m = match std::env::var("VICTORY_VIEW_CACHE_BYPASS").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => BypassMode::Off,
        Some("shadow") => BypassMode::Shadow,
        _ => BypassMode::On,
    };
    let enc = match m {
        BypassMode::Off => 1,
        BypassMode::Shadow => 2,
        BypassMode::On => 3,
    };
    BYPASS_CACHE.store(enc, std::sync::atomic::Ordering::Relaxed);
    m
}

/// Fixed class table derived from D4 (`desc_d0.viewcache.tsv`):
/// - `srv_at` buffer views in `graphics heap part (tables and constants)` (91.3% single-use),
///   `graphics heap part (write-combined)` (85.2% single-use), or `streaming GPU window` (99.8% single-use);
/// - `cbv` buffer views in `graphics heap part (tables and constants)` (91.7% single-use) or
///   `streaming GPU window` (100% single-use).
/// High-reuse classes (`cbv | write-combined` 98.8% hit, `srv_at | cached` 77.9% hit, textures,
/// null views) remain cached. Raw twins do not, whatever their class and however often one is
/// used again (`raw_twin_bypass`): the card makes a raw buffer view in 33 ns, and a view found
/// in the cache cost about 115 ns of the call (its shard's lock, the lookup, the copy).
#[inline]
pub(crate) fn should_bypass_class(from_cbv: bool, bypass_cls: u8) -> bool {
    if from_cbv {
        matches!(bypass_cls, mem::BYPASS_CLASS_GH_TABLES | mem::BYPASS_CLASS_STREAM_WIN)
    } else {
        matches!(
            bypass_cls,
            mem::BYPASS_CLASS_GH_TABLES | mem::BYPASS_CLASS_GH_WC | mem::BYPASS_CLASS_STREAM_WIN
        )
    }
}

#[inline]
fn should_bypass(from_cbv: bool, va: u64) -> bool {
    match bypass_mode() {
        BypassMode::Off => false,
        // On hardware, direct buffer descriptor creation (~35-50 ns) is 4-6x faster than a
        // viewcache hit (~222 ns: shard lock + HashMap lookup + CopyDescriptorsSimple(1)) and
        // bypassing all buffer views eliminates 98.7% of viewcache sweep pressure.
        BypassMode::On => true,
        BypassMode::Shadow => va != 0 && should_bypass_class(from_cbv, mem::view_cache_bypass_class(va as usize)),
    }
}

/// Whether a raw twin of a buffer is made past the cache (in shadow mode: also made in the
/// scratch slot): in every mode but off, in every memory class.
#[inline]
fn raw_twin_bypass(res: *mut c_void) -> bool {
    !res.is_null() && bypass_mode() != BypassMode::Off
}

/// Whether a raw buffer twin takes the direct bypass path: under `BypassMode::On`, always.
#[inline]
pub(crate) fn will_bypass_raw_buf(_va: u64) -> bool {
    bypass_mode() == BypassMode::On
}

/// Per-thread CPU-only scratch descriptor slot for `VICTORY_VIEW_CACHE_BYPASS=shadow` so the
/// bypass form is validated by Direct3D without overwriting the cached destination handle.
fn shadow_scratch_handle(dev: &ID3D12Device) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    const SLOTS: u32 = 256;
    struct ScratchHeap {
        dev_raw: usize,
        _heap: ID3D12DescriptorHeap,
        base: usize,
        incr: usize,
        next: u32,
    }
    unsafe impl Send for ScratchHeap {}
    static HEAPS: Mutex<Vec<ScratchHeap>> = Mutex::new(Vec::new());
    thread_local! {
        static MY_SLOT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }
    let raw = dev.as_raw() as usize;
    let (cached_dev, cached_ptr) = MY_SLOT.get();
    if cached_dev == raw && cached_ptr != 0 {
        return Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cached_ptr });
    }
    let mut g = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = if let Some(e) = g.iter_mut().find(|e| e.dev_raw == raw) {
        e
    } else {
        let heap: ID3D12DescriptorHeap = unsafe {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .ok()?;
        let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let incr = unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        g.push(ScratchHeap { dev_raw: raw, _heap: heap, base, incr, next: 0 });
        g.last_mut().unwrap()
    };
    let idx = entry.next % SLOTS;
    entry.next = entry.next.wrapping_add(1);
    let ptr = entry.base + idx as usize * entry.incr;
    MY_SLOT.set((raw, ptr));
    Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
}

#[cfg(test)]
pub(crate) fn test_set_bypass_mode(mode: BypassMode) -> BypassMode {
    let prev = bypass_mode();
    let enc = match mode {
        BypassMode::Off => 1,
        BypassMode::Shadow => 2,
        BypassMode::On => 3,
    };
    BYPASS_CACHE.store(enc, std::sync::atomic::Ordering::SeqCst);
    prev
}

#[cfg(test)]
pub(crate) fn test_counters() -> (u64, u64, u64, u64) {
    (HITS.get(), MADE.get(), BYPASSED.get(), BYPASS_SHADOW.get())
}

/// (kind: 0 SRV, 1 UAV, 2 CBV; resource; counter; the description's bytes, 0 for none).
type Key = (u8, usize, usize, [u64; 5]);

struct Entry {
    slot: u32,
    /// Diagnostic generation (D5, non-zero under `VICTORY_DESC_DIAG=1`).
    gen: u32,
    /// Diagnostic use count since insertion (D4, incremented under `VICTORY_DESC_DIAG=1`).
    uses: u32,
    /// Compact D4 `(origin, shape, mem_class)` tag (under `VICTORY_DESC_DIAG=1`).
    diag_tag: u16,
    /// The present it was last used at.
    used: u64,
    _res: Option<ID3D12Resource>,
    _counter: Option<ID3D12Resource>,
}

#[derive(Default)]
struct Cache {
    map: FxMap<Key, Entry>,
    heaps: Vec<(ID3D12DescriptorHeap, usize)>,
    next: u32,
    next_gen: u32,
    free: Vec<u32>,
    incr: usize,
}

static CACHE: [Mutex<Option<Cache>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
/// Last-swept live entry count per shard so incremental 1-shard sweeps report an accurate total.
static SHARD_KEPT: [std::sync::atomic::AtomicU64; SHARDS] = [const { std::sync::atomic::AtomicU64::new(0) }; SHARDS];
static PRESENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VIEW_CACHE").as_deref() != Ok("0"))
}

/// Pack the active fields of an SRV description into 5 canonical `u64` words with zero
/// uninitialized struct-padding or union-tail bytes (eliminates UB and spurious cache misses).
fn srv_words(d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> [u64; 5] {
    let Some(d) = d else { return [0; 5] };
    let w0 = (d.Format.0 as u32 as u64) | ((d.ViewDimension.0 as u32 as u64) << 32);
    let w1 = d.Shader4ComponentMapping as u64;
    let (w2, w3, w4) = unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                (
                    b.FirstElement,
                    (b.NumElements as u64) | ((b.StructureByteStride as u64) << 32),
                    b.Flags.0 as u32 as u64,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let t = d.Anonymous.Texture1D;
                ((t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32), t.ResourceMinLODClamp.to_bits() as u64, 0)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                (
                    (t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32),
                    (t.FirstArraySlice as u64) | ((t.ArraySize as u64) << 32),
                    t.ResourceMinLODClamp.to_bits() as u64,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                (
                    (t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32),
                    (t.PlaneSlice as u64) | ((t.ResourceMinLODClamp.to_bits() as u64) << 32),
                    0,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                (
                    (t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32),
                    (t.FirstArraySlice as u64) | ((t.ArraySize as u64) << 32),
                    (t.PlaneSlice as u64) | ((t.ResourceMinLODClamp.to_bits() as u64) << 32),
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS => (d.Anonymous.Texture2DMS.UnusedField_NothingToDefine as u64, 0, 0),
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                ((t.FirstArraySlice as u64) | ((t.ArraySize as u64) << 32), 0, 0)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                ((t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32), t.ResourceMinLODClamp.to_bits() as u64, 0)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = d.Anonymous.TextureCube;
                ((t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32), t.ResourceMinLODClamp.to_bits() as u64, 0)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = d.Anonymous.TextureCubeArray;
                (
                    (t.MostDetailedMip as u64) | ((t.MipLevels as u64) << 32),
                    (t.First2DArrayFace as u64) | ((t.NumCubes as u64) << 32),
                    t.ResourceMinLODClamp.to_bits() as u64,
                )
            }
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE => (d.Anonymous.RaytracingAccelerationStructure.Location, 0, 0),
            _ => (0, 0, 0),
        }
    };
    [w0, w1, w2, w3, w4]
}

/// Pack the active fields of a UAV description into 5 canonical `u64` words with zero
/// uninitialized struct-padding or union-tail bytes.
fn uav_words(d: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> [u64; 5] {
    let Some(d) = d else { return [0; 5] };
    let w0 = (d.Format.0 as u32 as u64) | ((d.ViewDimension.0 as u32 as u64) << 32);
    let (w1, w2, w3, w4) = unsafe {
        match d.ViewDimension {
            D3D12_UAV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                (
                    b.FirstElement,
                    (b.NumElements as u64) | ((b.StructureByteStride as u64) << 32),
                    b.CounterOffsetInBytes,
                    b.Flags.0 as u32 as u64,
                )
            }
            D3D12_UAV_DIMENSION_TEXTURE1D => (d.Anonymous.Texture1D.MipSlice as u64, 0, 0, 0),
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                ((t.MipSlice as u64) | ((t.FirstArraySlice as u64) << 32), t.ArraySize as u64, 0, 0)
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                ((t.MipSlice as u64) | ((t.PlaneSlice as u64) << 32), 0, 0, 0)
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                (
                    (t.MipSlice as u64) | ((t.FirstArraySlice as u64) << 32),
                    (t.ArraySize as u64) | ((t.PlaneSlice as u64) << 32),
                    0,
                    0,
                )
            }
            D3D12_UAV_DIMENSION_TEXTURE2DMS => (d.Anonymous.Texture2DMS.UnusedField_NothingToDefine as u64, 0, 0, 0),
            D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                ((t.FirstArraySlice as u64) | ((t.ArraySize as u64) << 32), 0, 0, 0)
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                ((t.MipSlice as u64) | ((t.FirstWSlice as u64) << 32), t.WSize as u64, 0, 0)
            }
            _ => (0, 0, 0, 0),
        }
    };
    [w0, w1, w2, w3, w4]
}

/// Pack the active fields of an Agility 1.621.0 byte-offset SRV description into 5 canonical
/// `u64` words. Uses `ViewDimension = 12` in `w0 >> 32`, disjoint from standard buffer views (1).
pub(crate) fn srv_byte_offset_words(d: &crate::card::D3D12ShaderResourceViewDescByteOffset) -> [u64; 5] {
    let b = d.buffer_byte_offset;
    [
        (d.format.0 as u32 as u64) | ((d.view_dimension.0 as u32 as u64) << 32),
        (d.shader_4_component_mapping as u64) | ((b.flags.0 as u32 as u64) << 32),
        b.offset,
        b.size,
        b.structure_byte_stride as u64,
    ]
}

/// Pack the active fields of an Agility 1.621.0 48-byte UAV byte-offset description into 5
/// canonical `u64` words. Uses `ViewDimension = 9` in `w0 >> 32`, disjoint from standard buffer
/// views (1).
pub(crate) fn uav_byte_offset_words(d: &crate::card::D3D12UnorderedAccessViewDescByteOffset) -> [u64; 5] {
    let b = d.buffer_byte_offset;
    [
        (d.format.0 as u32 as u64) | ((d.view_dimension.0 as u32 as u64) << 32),
        b.offset,
        b.size,
        b.counter_offset_in_bytes,
        (b.structure_byte_stride as u64) | ((b.flags.0 as u32 as u64) << 32),
    ]
}

/// Standard null buffer SRV fallback for an empty (`size == 0`) or misfit byte-offset SRV.
/// Never emits `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` with `Size == 0`, because in D3D12
/// `Size == 0` means "through the end of the buffer", not empty.
pub(crate) fn null_srv_from_byte_offset(
    d: &crate::card::D3D12ShaderResourceViewDescByteOffset,
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: null_format(d.format),
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: d.shader_4_component_mapping,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: 0,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    }
}

/// Standard null buffer UAV fallback for an empty (`size == 0`) or misfit byte-offset UAV.
/// Never emits `D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET` with `Size == 0`. Also substitutes
/// `R8G8B8A8_UNORM` for 96-bit `R32G32B32_*` formats (5..=8), which D3D12 rejects for any typed
/// UAV including null views (debug layer error 342).
pub(crate) fn null_uav_from_byte_offset(
    d: &crate::card::D3D12UnorderedAccessViewDescByteOffset,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let fmt = if matches!(d.format.0, 0 | 5..=8) {
        windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        d.format
    };
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 0,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    }
}

fn owned(p: *mut c_void) -> Option<ID3D12Resource> {
    unsafe { ID3D12Resource::from_raw_borrowed(&p) }.cloned()
}

/// DIAGNOSTIC (with `VICTORY_DRAW_FACTS`): which real resource the view at each descriptor handle
/// was made over, carried by descriptor copies, and which real resources Direct3D has destroyed
/// since (a tracker object set as private data on the resource is released when it is). A draw
/// through a descriptor whose resource is destroyed reads freed card memory.
pub(crate) mod live {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering::AcqRel};
    use std::sync::Mutex;
    use windows::core::{Interface, GUID, HRESULT};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    static AT: Mutex<Option<HashMap<usize, (usize, u64)>>> = Mutex::new(None);
    static GONE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
    static DESTROYED: host::Counter = host::Counter::new("gfx: DIAGNOSTIC resources with views destroyed by Direct3D (tracked with VICTORY_DRAW_FACTS)");
    const MARK: GUID = GUID::from_u128(0x7b1f6c3a_52d4_4e0b_9a61_0d4c1e7f2a90);

    #[repr(C)]
    struct Tracker {
        vtbl: *const windows::core::IUnknown_Vtbl,
        refs: AtomicU32,
        res: usize,
    }
    unsafe extern "system" fn query(this: *mut c_void, _iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // (only IUnknown is ever asked of it)
        unsafe {
            add_ref(this);
            *out = this;
        }
        HRESULT(0)
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        unsafe { (*(this as *const Tracker)).refs.fetch_add(1, AcqRel) + 1 }
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let left = unsafe { (*(this as *const Tracker)).refs.fetch_sub(1, AcqRel) - 1 };
        if left == 0 {
            let t = unsafe { Box::from_raw(this as *mut Tracker) };
            if let Ok(mut g) = GONE.lock() {
                g.get_or_insert_with(Default::default).insert(t.res);
            }
            DESTROYED.hit();
        }
        left
    }
    static VTBL: windows::core::IUnknown_Vtbl = windows::core::IUnknown_Vtbl { QueryInterface: query, AddRef: add_ref, Release: release };

    /// A view over `res` (null: a null view) was made at descriptor handle `at`.
    pub(crate) fn made(at: usize, res: *mut c_void) {
        if !crate::draw_facts_wanted() {
            return;
        }
        AT.lock().unwrap().get_or_insert_with(Default::default).insert(at, (res as usize, host::meter::presents()));
        let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&res) }) else { return };
        // (the address may have held a destroyed resource before: this one is alive)
        if let Some(g) = GONE.lock().unwrap().as_mut() {
            g.remove(&(res as usize));
        }
        let mut n = 0u32;
        if unsafe { r.GetPrivateData(&MARK, &mut n, None) }.is_ok() {
            return;
        }
        let t = Box::into_raw(Box::new(Tracker { vtbl: &VTBL, refs: AtomicU32::new(1), res: res as usize }));
        // SAFETY: a COM object of ours with IUnknown's three methods; the resource takes its own reference.
        let unk = unsafe { windows::core::IUnknown::from_raw(t as *mut c_void) };
        let _ = unsafe { r.SetPrivateDataInterface(&MARK, &unk) };
    }
    /// The descriptor at `src` was copied to `dst`.
    pub(crate) fn copied(dst: usize, src: usize) {
        if !crate::draw_facts_wanted() {
            return;
        }
        let mut g = AT.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        match m.get(&src).copied() {
            Some(e) => m.insert(dst, e),
            None => m.remove(&dst),
        };
    }
    /// What the view at descriptor handle `at` was made over: (the resource, the present it was
    /// made at, whether Direct3D has destroyed that resource since). None: no view recorded.
    pub(crate) fn of(at: usize) -> Option<(usize, u64, bool)> {
        let (res, when) = AT.lock().unwrap().as_ref()?.get(&at).copied()?;
        let gone = GONE.lock().unwrap().as_ref().is_some_and(|g| g.contains(&res));
        Some((res, when, gone))
    }
}

/// Make a view straight at `dest` (bypassing `CACHE`, no key, no lock, no second copy, no sweep).
#[inline]
fn view_direct(dest: D3D12_CPU_DESCRIPTOR_HANDLE, diag: bool, make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, bool)) {
    if diag {
        thread_local! {
            static LOCAL_DIRECT_ID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        static THREAD_PREFIX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let sample = crate::descdiag::vc_should_sample();
        let t0 = sample.then(host::frames::qpc);
        make(dest, true);
        if let Some(t0) = t0 {
            crate::descdiag::record_sampled_ticks(crate::descdiag::Part::VcMissCreate, host::frames::qpc().saturating_sub(t0));
        }
        crate::descdiag::count_part_call(crate::descdiag::Part::VcMissCreate);
        // Set bit 63 + per-thread 23-bit prefix + 40-bit local counter (zero global LOCK XADD).
        let id = LOCAL_DIRECT_ID.with(|c| {
            let cur = c.get();
            let next = if cur == 0 {
                let p = THREAD_PREFIX.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0x7f_ffff;
                (1u64 << 63) | (p << 40) | 1
            } else {
                cur.wrapping_add(1)
            };
            c.set(next);
            next
        });
        crate::descdiag::set_last_view_id(id);
    } else {
        make(dest, true);
    }
}

/// The view at `key` copied to `dest`, made with `make` into the cache the first time.
fn view(
    dev: &ID3D12Device,
    key: Key,
    res: *mut c_void,
    counter: *mut c_void,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    shape: crate::descdiag::ViewShape,
    bypass: bool,
    make: impl Fn(D3D12_CPU_DESCRIPTOR_HANDLE, bool),
) {
    live::made(dest.ptr, res);
    let diag = crate::descdiag::on();
    if !on() {
        return view_direct(dest, diag, make);
    }
    if bypass {
        match bypass_mode() {
            BypassMode::On => {
                BYPASSED.hit();
                return view_direct(dest, diag, make);
            }
            BypassMode::Shadow => {
                BYPASS_SHADOW.hit();
                if let Some(scratch) = shadow_scratch_handle(dev) {
                    make(scratch, false);
                }
            }
            BypassMode::Off => {}
        }
    }
    let sample = if diag { crate::descdiag::vc_should_sample() } else { false };
    let shard = shard_of(&key);
    let mut g = if diag {
        match CACHE[shard].try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let tw0 = host::frames::qpc();
                let g = CACHE[shard].lock().unwrap_or_else(|e| e.into_inner());
                crate::descdiag::record_exact_ticks(crate::descdiag::Part::VcLockWait, host::frames::qpc().saturating_sub(tw0));
                g
            }
        }
    } else {
        CACHE[shard].lock().unwrap()
    };
    let t0 = sample.then(host::frames::qpc);
    let c = g.get_or_insert_with(|| Cache { incr: unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize, ..Default::default() });
    let now = PRESENTS.load(std::sync::atomic::Ordering::Relaxed);
    let mut is_hit = false;
    let mut mk_ticks = 0u64;
    let slot = match c.map.get_mut(&key) {
        Some(e) => {
            HITS.hit();
            e.used = now;
            if diag {
                is_hit = true;
                e.uses = e.uses.saturating_add(1);
                crate::descdiag::vc_note_hit(e.diag_tag);
                crate::descdiag::set_last_view_id(cache_view_id(e.gen, shard, e.slot));
            }
            e.slot
        }
        None => {
            let slot = match c.free.pop() {
                Some(s) => s,
                None => {
                    let s = c.next;
                    if s / CHUNK == c.heaps.len() as u32 {
                        let h: ID3D12DescriptorHeap = match unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: CHUNK, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 }) } {
                            Ok(h) => {
                                mem::ledger::descriptors("gfx: view cache heaps", &h);
                                h
                            }
                            Err(e) => {
                                host::log!("gfx: a view cache heap failed: {e}");
                                drop(g);
                                return make(dest, true);
                            }
                        };
                        let start = unsafe { h.GetCPUDescriptorHandleForHeapStart() }.ptr;
                        c.heaps.push((h, start));
                    }
                    c.next += 1;
                    s
                }
            };
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: c.heaps[(slot / CHUNK) as usize].1 + (slot % CHUNK) as usize * c.incr };
            let t_mk0 = sample.then(host::frames::qpc);
            make(at, true);
            if let Some(t_mk0) = t_mk0 {
                mk_ticks = host::frames::qpc().saturating_sub(t_mk0);
            }
            MADE.hit();
            let (diag_tag, gen) = if diag {
                let tag = crate::descdiag::current_vc_tag(shape, res.is_null());
                crate::descdiag::vc_note_miss(tag, key_hash(&key));
                c.next_gen = c.next_gen.wrapping_add(1);
                if c.next_gen == 0 {
                    c.next_gen = 1;
                }
                let gen = c.next_gen;
                crate::descdiag::set_last_view_id(cache_view_id(gen, shard, slot));
                (tag, gen)
            } else {
                (0, 0)
            };
            c.map.insert(key, Entry { slot, gen, uses: 1, diag_tag, used: now, _res: owned(res), _counter: owned(counter) });
            slot
        }
    };
    let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: c.heaps[(slot / CHUNK) as usize].1 + (slot % CHUNK) as usize * c.incr };
    unsafe { dev.CopyDescriptorsSimple(1, dest, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    if diag {
        if is_hit {
            crate::descdiag::count_part_call(crate::descdiag::Part::VcHit);
            if let Some(t0) = t0 {
                crate::descdiag::record_sampled_ticks(crate::descdiag::Part::VcHit, host::frames::qpc().saturating_sub(t0));
            }
        } else {
            crate::descdiag::count_part_call(crate::descdiag::Part::VcMissCreate);
            crate::descdiag::count_part_call(crate::descdiag::Part::VcMissRest);
            if let Some(t0) = t0 {
                let total = host::frames::qpc().saturating_sub(t0);
                crate::descdiag::record_sampled_ticks(crate::descdiag::Part::VcMissCreate, mk_ticks);
                crate::descdiag::record_sampled_ticks(crate::descdiag::Part::VcMissRest, total.saturating_sub(mk_ticks));
            }
        }
    }
}

pub(crate) static OTHER_FAMILY: host::Counter = host::Counter::new("gfx: views in a format of another family than their texture (made null: the texture at the address is not the one the view describes)");

/// Whether a view in format `f` can be made on texture `res`: its own format, none, or one of the
/// formats the texture was made castable to. A BC1 view of a BC7 texture is the game's new
/// texture at an address that still holds the old one (gate4y: error 28, then device removal).
pub(crate) fn format_fits(res: *mut c_void, f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    let d = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() });
    format_fits_desc(d.as_ref(), f)
}

fn format_fits_desc(d: Option<&D3D12_RESOURCE_DESC>, f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    let Some(d) = d else { return true };
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || f.0 == 0 || f == d.Format {
        return true;
    }
    let depth = d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
    // lane H: the two-plane depth formats take no cast list; their planes' own formats are one
    // family (D32S8 19-22, D24S8 44-47: the game's depth and stencil reads of its 1440p targets).
    let ok = crate::castable_formats(d.Format, depth).contains(&f) || crate::planar(d.Format) && crate::planar(f) && (d.Format.0 <= 22) == (f.0 <= 22);
    if !ok && OTHER_FAMILY.hit() <= 4 {
        host::log!("gfx: a view in format {} on a texture of format {} ({}x{}, {} levels): made null", f.0, d.Format.0, d.Width, d.Height, d.MipLevels);
    }
    ok
}

/// Whether a view in the game's format `f` over texture `res` can be made, the format taken as
/// the view paths take it (`format_fits`). For a view made again over a texture replaced at its
/// address (w-r3n): the unordered path does not check the format itself.
pub(crate) fn in_class(res: *mut c_void, f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, srv: bool) -> bool {
    let d = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() });
    let f = crate::packed_view(res, crate::pcrange::format(f, if srv { "a shader-resource view" } else { "an unordered-access view" }));
    format_fits_desc(d.as_ref(), texture_view_format_desc(d.as_ref(), f, srv))
}

/// Whether real resource `d` is a texture with a single plane, or no resource at all (a null
/// view has one plane: the game's stencil-plane view of a texture gfx answers null).
fn one_plane_desc(d: Option<&D3D12_RESOURCE_DESC>) -> bool {
    d.is_none_or(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !crate::planar(d.Format))
}

static NO_FORMAT: host::Counter = host::Counter::new("gfx: texture views with no format, given the texture's");
static OUT_OF_CLASS: host::Counter = host::Counter::new("gfx: texture views in a format outside the texture's cast class (counted: the PC may refuse them)");
static DENIED: host::Counter = host::Counter::new("gfx: shader-resource views of a texture made to deny them (null)");

/// A texture view's format as the PC takes it: none is the texture's own; a depth format read by
/// a shader is its colour reading (R32_FLOAT, R16_UNORM, the depth plane of the two-plane ones);
/// an sRGB one written by a shader is its linear twin (the PC writes no sRGB views). A format
/// outside the texture's cast class is counted and named.
fn texture_view_format_desc(r: Option<&D3D12_RESOURCE_DESC>, f: DXGI_FORMAT, srv: bool) -> DXGI_FORMAT {
    let Some(r) = r.filter(|r| r.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) else { return f };
    let f = match f.0 {
        0 => {
            NO_FORMAT.hit();
            r.Format
        }
        40 if srv => DXGI_FORMAT(41),
        55 if srv => DXGI_FORMAT(56),
        20 if srv => DXGI_FORMAT(21),
        45 if srv => DXGI_FORMAT(46),
        29 if !srv => DXGI_FORMAT(28),
        91 if !srv => DXGI_FORMAT(87),
        93 if !srv => DXGI_FORMAT(88),
        _ => f,
    };
    let planar_same = crate::planar(r.Format) && crate::planar(f) && (r.Format.0 <= 22) == (f.0 <= 22);
    if f != r.Format && !planar_same && !crate::textures::castable_formats(r.Format, r.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0).contains(&f) && OUT_OF_CLASS.hit() <= 16 {
        host::log!("gfx: a {} view in format {} of a texture in format {}", if srv { "shader-resource" } else { "unordered-access" }, f.0, r.Format.0);
    }
    f
}

static CUBE_AS_2D: host::Counter = host::Counter::new("gfx: DIAGNOSTIC cube-array views made 2D-array views of their faces (VICTORY_CUBE_ARRAY_AS_2D=1: never a default)");
pub(crate) static FACES: host::Counter = host::Counter::new("gfx: cube-array views of a depth texture made 2D-array views of its faces (the light programs read their shadow cubes' faces as array slices: the contract's row expected 5, found 10)");
/// Whether a cube-array view of a texture with resource flags `flags`, format `format`, and
/// `mip_levels` is read by its faces as a 2D array: depth textures / depth-family formats
/// (shadow cubes), plus single-mip BC7 probe arrays (the light/probe shaders read their faces
/// as Texture2DArray, expected 5, found 10).
pub(crate) fn read_by_faces(flags: i32, format: DXGI_FORMAT, mip_levels: u16) -> bool {
    // R32G8X24, R32, R24G8 and R16: typeless, depth and the one-channel readings;
    // BC7_TYPELESS (97), BC7_UNORM (98), BC7_UNORM_SRGB (99) single-mip probe arrays.
    flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        || matches!(format.0, 19..=22 | 39..=41 | 44..=47 | 53 | 55 | 56)
        || (mip_levels == 1 && matches!(format.0, 97..=99))
}
fn cube_array_as_2d() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CUBE_ARRAY_AS_2D").as_deref() == Ok("1"))
}

/// A shader-resource view (None: the resource's default view).
pub(crate) fn srv(dev: &ID3D12Device, res: *mut c_void, d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    srv_inner(dev, res, d, dest, false, None);
}

/// Like [`srv`], reusing the caller's cached PC `D3D12_RESOURCE_DESC` to avoid a COM `GetDesc()`.
pub(crate) fn srv_with_desc(
    dev: &ID3D12Device,
    res: *mut c_void,
    rdesc: Option<D3D12_RESOURCE_DESC>,
    d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    srv_inner(dev, res, d, dest, false, rdesc);
}

/// A buffer shader-resource view at title address `va` (`from_cbv`: originated in `make_cbv`,
/// else `dev_view_at`/`dev_srv`; `max_bytes`: `Some(limit)` when the caller already verified `res`
/// is a buffer of at least `limit` bytes — `None` falls back to `srv_inner`'s `GetDesc()`).
///
/// Under `BypassMode::On` with `max_bytes.is_some() && !res.is_null()`, takes the direct
/// `buf_srv_direct` fast path: zero `ID3D12Resource::GetDesc()` COM call, zero texture checks,
/// zero 64-bit `DIV` on in-bounds views, zero shard mutex, and `MAKING.set` guarded behind
/// `debug_layer_on()`.
#[inline]
pub(crate) fn srv_buf(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    va: u64,
    from_cbv: bool,
    max_bytes: Option<u64>,
) {
    let bypass = !res.is_null() && should_bypass(from_cbv, va);
    if let Some(limit) = max_bytes {
        if !res.is_null() && ((bypass && bypass_mode() == BypassMode::On) || !on()) {
            return buf_srv_direct(dev, res, d, dest, limit);
        }
    }
    srv_inner(dev, res, Some(d), dest, bypass, None);
}

/// Direct buffer SRV creation for validated buffer views (skips `GetDesc()`, texture checks,
/// in-bounds 64-bit `DIV`, and viewcache shard locking).
#[inline]
fn buf_srv_direct(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    max_bytes: u64,
) {
    let mut desc = *d;
    desc.Format = crate::pcrange::format(desc.Format, "a shader-resource view");
    let b = unsafe { &mut desc.Anonymous.Buffer };
    crate::pcrange::buffer_view_flags(b.Flags.0, "a shader-resource view");
    let is_raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if is_raw && (b.FirstElement & 3) != 0 {
        OFF_LINE.hit();
        b.FirstElement &= !3;
    }
    let elem = if is_raw {
        4
    } else if b.StructureByteStride != 0 {
        b.StructureByteStride as u64
    } else {
        crate::format_bytes(desc.Format.0 as u32).unwrap_or(0)
    };
    if elem != 0 && b.FirstElement.saturating_add(b.NumElements as u64).saturating_mul(elem) > max_bytes {
        PAST_END.hit();
        b.NumElements = (max_bytes / elem).saturating_sub(b.FirstElement) as u32;
    }
    let empty = b.NumElements == 0;
    if crate::views::truth::on() {
        crate::views::truth::host_view(
            dest.ptr,
            if empty { 0 } else { res as usize },
            b.FirstElement * elem,
            b.NumElements as u64 * elem,
        );
    }
    live::made(dest.ptr, res);
    BYPASSED.hit();
    let dbg = crate::debug_layer_on();
    view_direct(dest, crate::descdiag::on(), |at, count_empty| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a buffer shader-resource view", srv_words(Some(&desc)))));
        }
        if empty && (!count_empty || EMPTY.hit() > 0) {
            let n = null_srv(&desc);
            (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), std::ptr::null_mut(), &n as *const _, at);
        } else {
            (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), res, &desc as *const _, at);
        }
        if dbg {
            MAKING.set(None);
        }
    });
}

/// Agility 1.621.0 byte-offset buffer SRV (`D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET = 12`).
/// Supports direct bypass (`BypassMode::On` with known `max_bytes`) and view-cache / shadow modes.
/// An empty (`size == 0`), null-resource, or out-of-bounds-to-zero view ALWAYS emits a standard
/// `D3D12_SRV_DIMENSION_BUFFER` null view (never `BUFFER_BYTE_OFFSET` with `Size == 0`).
pub(crate) fn srv_buf_byte_offset(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: &crate::card::D3D12ShaderResourceViewDescByteOffset,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    va: u64,
    from_cbv: bool,
    max_bytes: Option<u64>,
) {
    let mut desc = *d;
    desc.format = crate::pcrange::format(desc.format, "a byte-offset shader-resource view");
    crate::pcrange::buffer_view_flags(desc.buffer_byte_offset.flags.0, "a byte-offset shader-resource view");
    let is_raw = desc.buffer_byte_offset.flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let elem = if is_raw {
        4
    } else if desc.buffer_byte_offset.structure_byte_stride != 0 {
        desc.buffer_byte_offset.structure_byte_stride as u64
    } else {
        crate::format_bytes(desc.format.0 as u32).unwrap_or(0)
    };
    let bypass = !res.is_null() && should_bypass(from_cbv, va);
    if let Some(limit) = max_bytes {
        if !res.is_null() && ((bypass && bypass_mode() == BypassMode::On) || !on()) {
            let b = &mut desc.buffer_byte_offset;
            if b.size > 0 && b.offset.saturating_add(b.size) > limit {
                PAST_END.hit();
                let avail = limit.saturating_sub(b.offset);
                b.size = if elem != 0 { (avail / elem) * elem } else { avail };
            }
            let empty = b.size == 0;
            if crate::views::truth::on() {
                crate::views::truth::host_view(
                    dest.ptr,
                    if empty { 0 } else { res as usize },
                    if empty { 0 } else { b.offset },
                    b.size,
                );
            }
            live::made(dest.ptr, res);
            BYPASSED.hit();
            let dbg = crate::debug_layer_on();
            view_direct(dest, crate::descdiag::on(), |at, count_empty| unsafe {
                if dbg {
                    MAKING.set(Some((res as usize, "a byte-offset buffer shader-resource view", srv_byte_offset_words(&desc))));
                }
                if empty && (!count_empty || EMPTY.hit() > 0) {
                    let n = null_srv_from_byte_offset(&desc);
                    (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), std::ptr::null_mut(), &n as *const _, at);
                } else {
                    (Interface::vtable(dev).CreateShaderResourceView)(
                        dev.as_raw(),
                        res,
                        (&desc as *const crate::card::D3D12ShaderResourceViewDescByteOffset).cast(),
                        at,
                    );
                }
                if dbg {
                    MAKING.set(None);
                }
            });
            return;
        }
    }
    let rdesc = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() });
    let denied = rdesc.is_some_and(|r| r.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0);
    if denied {
        DENIED.hit();
    }
    let res = if denied { std::ptr::null_mut() } else { res };
    let rdesc = if denied { None } else { rdesc };
    let is_buf = fits_desc(rdesc.as_ref(), D3D12_SRV_DIMENSION_BUFFER.0);
    if let Some(r) = rdesc.filter(|r| r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        let b = &mut desc.buffer_byte_offset;
        if b.size > 0 && b.offset.saturating_add(b.size) > r.Width {
            PAST_END.hit();
            let avail = r.Width.saturating_sub(b.offset);
            b.size = if elem != 0 { (avail / elem) * elem } else { avail };
        }
    }
    let empty = res.is_null() || !is_buf || desc.buffer_byte_offset.size == 0;
    if crate::views::truth::on() {
        crate::views::truth::host_view(
            dest.ptr,
            if empty { 0 } else { res as usize },
            if empty { 0 } else { desc.buffer_byte_offset.offset },
            if empty { 0 } else { desc.buffer_byte_offset.size },
        );
    }
    let shape = match rdesc {
        None => crate::descdiag::ViewShape::Null,
        Some(r) if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => crate::descdiag::ViewShape::Buf,
        Some(_) => crate::descdiag::ViewShape::Tex,
    };
    let words = srv_byte_offset_words(&desc);
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a byte-offset buffer shader-resource view", words)));
        }
        let null_empty = desc.buffer_byte_offset.size == 0 && (!count_empty || EMPTY.hit() > 0);
        if res.is_null() || !is_buf || null_empty {
            let n = null_srv_from_byte_offset(&desc);
            (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), std::ptr::null_mut(), &n as *const _, at);
        } else {
            (Interface::vtable(dev).CreateShaderResourceView)(
                dev.as_raw(),
                res,
                (&desc as *const crate::card::D3D12ShaderResourceViewDescByteOffset).cast(),
                at,
            );
        }
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (0, res as usize, 0, words);
    view(dev, key, res, std::ptr::null_mut(), dest, shape, bypass, make);
}

/// Fast path for a raw-buffer twin SRV (`R32_TYPELESS`, `RAW`) whose `res` is already validated
/// and bounds-clamped as a buffer in `raw_twin`. Skips `GetDesc()` and texture-format checks,
/// and is made straight at `dest` under I2 (`VICTORY_VIEW_CACHE_BYPASS`), past the cache.
pub(crate) fn raw_buf_srv(
    dev: &ID3D12Device,
    res: *mut c_void,
    first: u64,
    n: u32,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    _va: u64,
) {
    let first = if first % 4 != 0 {
        OFF_LINE.hit();
        first & !3
    } else {
        first
    };
    let d = crate::raw_srv(first, n);
    if crate::views::truth::on() {
        let null = res.is_null() || n == 0;
        crate::views::truth::host_view(dest.ptr, if null { 0 } else { res as usize }, first * 4, n as u64 * 4);
    }
    let bypass = raw_twin_bypass(res);
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a raw-twin shader-resource view", srv_words(Some(&d)))));
        }
        let null = n == 0 && (!count_empty || EMPTY.hit() > 0);
        let (r, desc) = if null || res.is_null() {
            (std::ptr::null_mut(), crate::raw_srv(0, 0))
        } else {
            (res, d)
        };
        (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), r, &desc as *const _, at);
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (0, res as usize, 0, srv_words(Some(&d)));
    view(dev, key, res, std::ptr::null_mut(), dest, crate::descdiag::ViewShape::Buf, bypass, make);
}

/// Fast path for a raw-buffer twin UAV (`R32_TYPELESS`, `RAW`) whose `res` is already validated
/// and bounds-clamped as a buffer in `raw_twin`. Skips `GetDesc()` and texture-format checks,
/// and is made straight at `dest` under I2 (`VICTORY_VIEW_CACHE_BYPASS`), past the cache.
pub(crate) fn raw_buf_uav(
    dev: &ID3D12Device,
    res: *mut c_void,
    first: u64,
    n: u32,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    _va: u64,
) {
    let d = crate::raw_uav(first, n);
    if crate::views::truth::on() {
        let null = res.is_null() || n == 0;
        crate::views::truth::host_view(dest.ptr, if null { 0 } else { res as usize }, first * 4, n as u64 * 4);
    }
    let bypass = raw_twin_bypass(res);
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a raw-twin unordered-access view", uav_words(Some(&d)))));
        }
        let null = n == 0 && (!count_empty || EMPTY.hit() > 0);
        let (r, desc) = if null || res.is_null() {
            (std::ptr::null_mut(), crate::raw_uav(0, 0))
        } else {
            (res, d)
        };
        (Interface::vtable(dev).CreateUnorderedAccessView)(dev.as_raw(), r, std::ptr::null_mut(), &desc as *const _, at);
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (1, res as usize, 0, uav_words(Some(&d)));
    view(dev, key, res, std::ptr::null_mut(), dest, crate::descdiag::ViewShape::Buf, bypass, make);
}

#[cfg(test)]
pub(crate) fn test_srv_with_bypass(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    bypass: bool,
) {
    srv_inner(dev, res, Some(d), dest, bypass, None);
}

fn srv_inner(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    bypass: bool,
    rdesc_hint: Option<D3D12_RESOURCE_DESC>,
) {
    // Reuse caller's cached `ResourcePre::pc_desc` when available; else query `GetDesc()` once.
    let rdesc = rdesc_hint.or_else(|| unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() }));
    // A texture made to deny shader reads (the console's hint) takes no view: a null one.
    let denied = rdesc.is_some_and(|r| r.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0);
    if denied {
        DENIED.hit();
    }
    // lane H: shader reads of a depth texture with a twin (they read the depth side).
    if crate::twin::ANY.load(std::sync::atomic::Ordering::Relaxed) && crate::twin::of(res as usize).is_some() && crate::twin::READS.hit() <= 8 {
        host::log!("gfx: a shader-resource view in format {} on a depth texture with a twin ({:?})", d.map_or(0, |d| d.Format.0), rdesc.map(|r| (r.Width, r.Height, r.DepthOrArraySize, r.Format.0)));
    }
    let d = d.map(|d| {
        let f = crate::packed_view(res, crate::pcrange::format(d.Format, "a shader-resource view"));
        let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER { f } else { texture_view_format_desc(rdesc.as_ref(), f, true) }, ..*d };
        // A cube-array view of a depth texture is made a 2D-array view of the same faces. The
        // console's light programs read their shadow cubes as a
        // 2D array of faces (the contract's "another dimension" row: expected 5, found 10),
        // which the console's hardware allows and the PC does not define: the lights' shadow
        // reads then return what the card pleases. A program that read such a view as cubes
        // would read it wrong from here on (the contract check names it: expected 10, found 5).
        // DIAGNOSTIC `VICTORY_CUBE_ARRAY_AS_2D=1`: every cube-array view, a test of that reading.
        if d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY && (cube_array_as_2d() || rdesc.is_some_and(|r| read_by_faces(r.Flags.0, r.Format, r.MipLevels))) {
            let c = unsafe { d.Anonymous.TextureCubeArray };
            let slices = rdesc.map_or(0, |r| r.DepthOrArraySize as u32);
            let size = if c.NumCubes == u32::MAX { slices.saturating_sub(c.First2DArrayFace) } else { c.NumCubes.saturating_mul(6).min(slices.saturating_sub(c.First2DArrayFace)) };
            if size != 0 {
                if cube_array_as_2d() {
                    CUBE_AS_2D.hit();
                } else if FACES.hit() <= 4 {
                    host::log!("gfx: a cube-array view made a 2D-array view of its faces: {:?}, view format {}, slices {}..{}", rdesc.map(|r| (r.Width, r.Height, r.DepthOrArraySize, r.Format.0)), d.Format.0, c.First2DArrayFace, c.First2DArrayFace + size);
                }
                d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: c.MostDetailedMip, MipLevels: c.MipLevels, FirstArraySlice: c.First2DArrayFace, ArraySize: size, PlaneSlice: 0, ResourceMinLODClamp: c.ResourceMinLODClamp };
            }
        }
        // Diag: the cube-array views left as they are, by texture (which ones the game makes).
        if d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY {
            static SEEN: std::sync::Mutex<Vec<(u64, u32, u16, i32, i32)>> = std::sync::Mutex::new(Vec::new());
            if let Some(r) = rdesc {
                let key = (r.Width, r.Height, r.DepthOrArraySize, r.Format.0, d.Format.0);
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 12 && !seen.contains(&key) {
                    seen.push(key);
                    host::log!("gfx: a cube-array view kept as cubes: texture {}x{}x{} format {} flags {:#x}, view format {}", r.Width, r.Height, r.DepthOrArraySize, r.Format.0, r.Flags.0, d.Format.0);
                }
            }
        }
        // A second plane asked of a texture with one (the console's stencil views: error 344).
        if one_plane_desc(rdesc.as_ref()) {
            unsafe {
                if d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D {
                    d.Anonymous.Texture2D.PlaneSlice = 0;
                } else if d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
                    d.Anonymous.Texture2DArray.PlaneSlice = 0;
                }
            }
        }
        if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
            let b = unsafe { &mut d.Anonymous.Buffer };
            let elem = if b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { crate::format_bytes(d.Format.0 as u32).unwrap_or(0) };
            // A raw view must start on a 16-byte line on the PC (error 31, then the device is
            // removed: gate5n, 9 views 8 bytes off). Started at the line below, counted: the
            // shader reads up to 12 bytes early there until the remainder reaches it (lane C).
            if b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 && b.FirstElement % 4 != 0 {
                OFF_LINE.hit();
                b.FirstElement &= !3;
            }
            fit_buffer_desc(rdesc.as_ref(), b.FirstElement, &mut b.NumElements, elem);
        }
        d
    });
    if let Some(v) = d.filter(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        crate::pcrange::buffer_view_flags(unsafe { v.Anonymous.Buffer }.Flags.0, "a shader-resource view");
    }
    let d = d.as_ref();
    let res = if denied && d.is_some() { std::ptr::null_mut() } else { res };
    let rdesc = if denied && d.is_some() { None } else { rdesc };
    if crate::views::truth::on() {
        let null = d.is_some_and(|d| !fits_desc(rdesc.as_ref(), d.ViewDimension.0) || !format_fits_desc(rdesc.as_ref(), d.Format) || (d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && unsafe { d.Anonymous.Buffer.NumElements } == 0));
        let (first, bytes) = d.filter(|d| d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER).map_or((0, 0), |d| {
            let b = unsafe { d.Anonymous.Buffer };
            let elem = if b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { crate::format_bytes(d.Format.0 as u32).unwrap_or(0) };
            (b.FirstElement * elem, b.NumElements as u64 * elem)
        });
        crate::views::truth::host_view(dest.ptr, if null { 0 } else { res as usize }, first, bytes);
    }
    let shape = match rdesc {
        None => crate::descdiag::ViewShape::Null,
        Some(r) if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => crate::descdiag::ViewShape::Buf,
        Some(_) => crate::descdiag::ViewShape::Tex,
    };
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a shader-resource view", srv_words(d))));
        }
        let null = d
            .filter(|d| {
                !fits_desc(rdesc.as_ref(), d.ViewDimension.0)
                    || !format_fits_desc(rdesc.as_ref(), d.Format)
                    || (d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER
                        && d.Anonymous.Buffer.NumElements == 0
                        && (!count_empty || EMPTY.hit() > 0))
            })
            .map(null_srv);
        let (r, d) = match &null {
            Some(n) => (std::ptr::null_mut(), Some(n)),
            None => (res, d),
        };
        (Interface::vtable(dev).CreateShaderResourceView)(dev.as_raw(), r, d.map_or(std::ptr::null(), |d| d as *const _), at);
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (0, res as usize, 0, srv_words(d));
    view(dev, key, res, std::ptr::null_mut(), dest, shape, bypass, make);
}

thread_local! {
    /// The view this thread is making (real resource, kind, description words): named when the
    /// debug layer refuses it.
    static MAKING: std::cell::Cell<Option<(usize, &'static str, [u64; 5])>> = const { std::cell::Cell::new(None) };
}

/// What the debug layer's error was about, when this thread is making a view: the view's
/// description words and its resource's description.
pub(crate) fn making() -> Option<String> {
    let (res, what, w) = MAKING.get()?;
    let r = unsafe { ID3D12Resource::from_raw_borrowed(&(res as *mut c_void)) }.map(|r| {
        let d = unsafe { r.GetDesc() };
        format!("dim {} {}x{}x{} levels {} format {} flags {:#x} layout {}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, d.Layout.0)
    });
    Some(format!("{what}: description words {w:x?} (format, dimension, mapping, then the dimension's fields) on resource {res:#x}: {}", r.unwrap_or_else(|| "none".into())))
}

/// The console takes a buffer view of no elements; the PC removes the device for one (gate5i:
/// error 345 on a structured view of 0 elements).
static OFF_LINE: host::Counter = host::Counter::new("gfx: raw buffer views off the 16-byte line started at the line below (the PC refuses them)");
static EMPTY: host::Counter = host::Counter::new("gfx: buffer views of 0 elements (null views: the PC refuses them)");

/// The console reads 0 past a buffer view's end; the PC refuses a view that runs past its
/// buffer (gate5g: error 31, then the device removed). The element count is cut to what the
/// buffer holds: none when the view starts past its end (then a null view, below).
pub(crate) static PAST_END: host::Counter = host::Counter::new("gfx: buffer views running past their buffer's end (cut to it: the PC refuses them)");

fn fit_buffer_desc(d: Option<&D3D12_RESOURCE_DESC>, first: u64, n: &mut u32, elem: u64) {
    let Some(d) = d else { return };
    if elem == 0 || d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return;
    }
    let have = (d.Width / elem).saturating_sub(first);
    if *n as u64 > have {
        PAST_END.hit();
        *n = have as u32;
    }
}

/// A misfit view's null form. A structured buffer view (a stride, no format) becomes a typed one:
/// the PC refuses a format beside a stride (errors 28 and 342, then the device is removed).
fn null_srv(d: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut n = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: null_format(d.Format), ..*d };
    if n.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
        n.Anonymous.Buffer.StructureByteStride = 0;
    }
    n
}
fn null_uav(d: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut n = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: null_format(d.Format), ..*d };
    if n.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
        n.Anonymous.Buffer.StructureByteStride = 0;
        n.Anonymous.Buffer.CounterOffsetInBytes = 0;
    }
    n
}
/// A null view needs a format: the view's own, or RGBA8 for none.
fn null_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    if f.0 == 0 { windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM } else { f }
}

static MISFITS: host::Counter = host::Counter::new("gfx: views whose dimension does not fit the resource handed to the driver (made null)");

/// Whether a view of dimension `view` (SRV and UAV numbering agree up to 8: 1 buffer, 2-3 1D,
/// 4-7 2D, 8 3D; SRV 9-10 cube) fits the real resource `res` the driver gets. Checked here, where
/// every view is made, because the resource can be another than the game's (a stream-made
/// texture, a split resource's part): a misfit is logged once per shape and made null.
fn fits_desc(d: Option<&D3D12_RESOURCE_DESC>, view: i32) -> bool {
    let Some(d) = d else { return true };
    let ok = match view {
        1 => d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER,
        2 | 3 => d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        4..=7 => d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8 => d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        9 | 10 => d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize >= 6,
        _ => false,
    };
    if !ok {
        MISFITS.hit();
        static SEEN: Mutex<Vec<(i32, i32, u16)>> = Mutex::new(Vec::new());
        let shape = (view, d.Dimension.0, d.DepthOrArraySize);
        let mut seen = SEEN.lock().unwrap();
        if !seen.contains(&shape) {
            seen.push(shape);
            host::log!("gfx: a view of dimension {view} on a resource of dimension {} ({}x{}x{} format {} flags {:#x}) made null; {}; from {}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Flags.0, making().unwrap_or_default(), host::callers(6));
        }
    }
    ok
}

/// A render-target (`depth` false) or depth-stencil view of dimension `view` fits `res`: the
/// resource lets the view kind and has the dimension the view names. A void call that fails
/// validation removes the device, so a misfit is logged once per shape and made null instead.
pub(crate) fn target_fits(res: *mut c_void, view: i32, depth: bool) -> bool {
    let d = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() });
    target_fits_desc(d.as_ref(), view, depth)
}

/// Like [`target_fits`], reusing a cached `D3D12_RESOURCE_DESC` to avoid a COM `GetDesc()`.
pub(crate) fn target_fits_desc(d: Option<&D3D12_RESOURCE_DESC>, view: i32, depth: bool) -> bool {
    let Some(d) = d else { return true };
    let flag = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
    let dim = match (depth, view) {
        (false, 1) => D3D12_RESOURCE_DIMENSION_BUFFER,
        (false, 2 | 3) | (true, 1 | 2) => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        (false, 4..=7) | (true, 3..=6) => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        (false, 8) => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        _ => D3D12_RESOURCE_DIMENSION_UNKNOWN,
    };
    let ok = d.Flags.0 & flag.0 != 0 && (view == 0 || d.Dimension == dim);
    if !ok {
        MISFITS.hit();
        static SEEN: Mutex<Vec<(bool, i32, i32, i32)>> = Mutex::new(Vec::new());
        let shape = (depth, view, d.Dimension.0, d.Flags.0);
        let mut seen = SEEN.lock().unwrap();
        if !seen.contains(&shape) {
            seen.push(shape);
            host::log!("gfx: a {} view of dimension {view} on a resource of dimension {} ({}x{}x{} format {} flags {:#x}) made null; from {}", if depth { "depth-stencil" } else { "render-target" }, d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Flags.0, host::callers(6));
        }
    }
    ok
}

/// An unordered-access view (None: the resource's default view).
pub(crate) fn uav(dev: &ID3D12Device, res: *mut c_void, counter: *mut c_void, d: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    uav_inner(dev, res, counter, d, dest, false, None);
}

/// Like [`uav`], reusing the caller's cached PC `D3D12_RESOURCE_DESC` to avoid a COM `GetDesc()`.
pub(crate) fn uav_with_desc(
    dev: &ID3D12Device,
    res: *mut c_void,
    rdesc: Option<D3D12_RESOURCE_DESC>,
    counter: *mut c_void,
    d: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    uav_inner(dev, res, counter, d, dest, false, rdesc);
}

/// A buffer unordered-access view at title address `va`: bypasses the view cache and `GetDesc()`
/// under `BypassMode::On` when `max_bytes.is_some() && !res.is_null() && counter.is_null()`.
#[inline]
pub(crate) fn uav_buf(
    dev: &ID3D12Device,
    res: *mut c_void,
    counter: *mut c_void,
    d: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    va: u64,
    max_bytes: Option<u64>,
) {
    let bypass = !res.is_null() && counter.is_null() && should_bypass(true, va);
    if let Some(limit) = max_bytes {
        if !res.is_null() && counter.is_null() && ((bypass && bypass_mode() == BypassMode::On) || !on()) {
            return buf_uav_direct(dev, res, d, dest, limit);
        }
    }
    uav_inner(dev, res, counter, Some(d), dest, bypass, None);
}

/// Direct buffer UAV creation for validated buffer views (skips `GetDesc()`, texture checks,
/// in-bounds 64-bit `DIV`, and viewcache shard locking).
#[inline]
fn buf_uav_direct(
    dev: &ID3D12Device,
    res: *mut c_void,
    d: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    max_bytes: u64,
) {
    let mut desc = *d;
    desc.Format = crate::pcrange::format(desc.Format, "an unordered-access view");
    let b = unsafe { &mut desc.Anonymous.Buffer };
    crate::pcrange::buffer_view_flags(b.Flags.0, "an unordered-access view");
    let is_raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let elem = if is_raw {
        4
    } else if b.StructureByteStride != 0 {
        b.StructureByteStride as u64
    } else {
        crate::format_bytes(desc.Format.0 as u32).unwrap_or(0)
    };
    if elem != 0 && b.FirstElement.saturating_add(b.NumElements as u64).saturating_mul(elem) > max_bytes {
        PAST_END.hit();
        b.NumElements = (max_bytes / elem).saturating_sub(b.FirstElement) as u32;
    }
    let empty = b.NumElements == 0;
    if crate::views::truth::on() {
        crate::views::truth::host_view(
            dest.ptr,
            if empty { 0 } else { res as usize },
            b.FirstElement * elem,
            b.NumElements as u64 * elem,
        );
    }
    live::made(dest.ptr, res);
    BYPASSED.hit();
    let dbg = crate::debug_layer_on();
    view_direct(dest, crate::descdiag::on(), |at, count_empty| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a buffer unordered-access view", uav_words(Some(&desc)))));
        }
        if empty && (!count_empty || EMPTY.hit() > 0) {
            let n = null_uav(&desc);
            (Interface::vtable(dev).CreateUnorderedAccessView)(dev.as_raw(), std::ptr::null_mut(), std::ptr::null_mut(), &n as *const _, at);
        } else {
            (Interface::vtable(dev).CreateUnorderedAccessView)(dev.as_raw(), res, std::ptr::null_mut(), &desc as *const _, at);
        }
        if dbg {
            MAKING.set(None);
        }
    });
}

/// Agility 1.621.0 byte-offset buffer UAV (`D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET = 9`, 48-byte
/// descriptor). Supports direct bypass (`BypassMode::On` with known `max_bytes`) and view-cache /
/// shadow modes. An empty (`size == 0`), null-resource, or out-of-bounds-to-zero view ALWAYS emits
/// a standard `D3D12_UAV_DIMENSION_BUFFER` null view (never `BUFFER_BYTE_OFFSET` with `Size == 0`).
pub(crate) fn uav_buf_byte_offset(
    dev: &ID3D12Device,
    res: *mut c_void,
    counter: *mut c_void,
    d: &crate::card::D3D12UnorderedAccessViewDescByteOffset,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    va: u64,
    max_bytes: Option<u64>,
) {
    let mut desc = *d;
    desc.format = crate::pcrange::format(desc.format, "a byte-offset unordered-access view");
    crate::pcrange::buffer_view_flags(desc.buffer_byte_offset.flags.0, "a byte-offset unordered-access view");
    let is_raw = desc.buffer_byte_offset.flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let elem = if is_raw {
        4
    } else if desc.buffer_byte_offset.structure_byte_stride != 0 {
        desc.buffer_byte_offset.structure_byte_stride as u64
    } else {
        crate::format_bytes(desc.format.0 as u32).unwrap_or(0)
    };
    let bypass = !res.is_null() && counter.is_null() && should_bypass(true, va);
    if let Some(limit) = max_bytes {
        if !res.is_null() && counter.is_null() && ((bypass && bypass_mode() == BypassMode::On) || !on()) {
            let b = &mut desc.buffer_byte_offset;
            if b.size > 0 && b.offset.saturating_add(b.size) > limit {
                PAST_END.hit();
                let avail = limit.saturating_sub(b.offset);
                b.size = if elem != 0 { (avail / elem) * elem } else { avail };
            }
            let empty = b.size == 0;
            if crate::views::truth::on() {
                crate::views::truth::host_view(
                    dest.ptr,
                    if empty { 0 } else { res as usize },
                    if empty { 0 } else { b.offset },
                    b.size,
                );
            }
            live::made(dest.ptr, res);
            BYPASSED.hit();
            let dbg = crate::debug_layer_on();
            view_direct(dest, crate::descdiag::on(), |at, count_empty| unsafe {
                if dbg {
                    MAKING.set(Some((res as usize, "a byte-offset buffer unordered-access view", uav_byte_offset_words(&desc))));
                }
                if empty && (!count_empty || EMPTY.hit() > 0) {
                    let n = null_uav_from_byte_offset(&desc);
                    (Interface::vtable(dev).CreateUnorderedAccessView)(
                        dev.as_raw(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &n as *const _,
                        at,
                    );
                } else {
                    (Interface::vtable(dev).CreateUnorderedAccessView)(
                        dev.as_raw(),
                        res,
                        std::ptr::null_mut(),
                        (&desc as *const crate::card::D3D12UnorderedAccessViewDescByteOffset).cast(),
                        at,
                    );
                }
                if dbg {
                    MAKING.set(None);
                }
            });
            return;
        }
    }
    let rdesc = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() });
    let is_buf = fits_desc(rdesc.as_ref(), D3D12_UAV_DIMENSION_BUFFER.0);
    if let Some(r) = rdesc.filter(|r| r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        let b = &mut desc.buffer_byte_offset;
        if b.size > 0 && b.offset.saturating_add(b.size) > r.Width {
            PAST_END.hit();
            let avail = r.Width.saturating_sub(b.offset);
            b.size = if elem != 0 { (avail / elem) * elem } else { avail };
        }
    }
    let empty = res.is_null() || !is_buf || desc.buffer_byte_offset.size == 0;
    if crate::views::truth::on() {
        crate::views::truth::host_view(
            dest.ptr,
            if empty { 0 } else { res as usize },
            if empty { 0 } else { desc.buffer_byte_offset.offset },
            if empty { 0 } else { desc.buffer_byte_offset.size },
        );
    }
    let shape = match rdesc {
        None => crate::descdiag::ViewShape::Null,
        Some(r) if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => crate::descdiag::ViewShape::Buf,
        Some(_) => crate::descdiag::ViewShape::Tex,
    };
    let words = uav_byte_offset_words(&desc);
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "a byte-offset buffer unordered-access view", words)));
        }
        let null_empty = desc.buffer_byte_offset.size == 0 && (!count_empty || EMPTY.hit() > 0);
        if res.is_null() || !is_buf || null_empty {
            let n = null_uav_from_byte_offset(&desc);
            (Interface::vtable(dev).CreateUnorderedAccessView)(
                dev.as_raw(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &n as *const _,
                at,
            );
        } else {
            (Interface::vtable(dev).CreateUnorderedAccessView)(
                dev.as_raw(),
                res,
                counter,
                (&desc as *const crate::card::D3D12UnorderedAccessViewDescByteOffset).cast(),
                at,
            );
        }
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (1, res as usize, counter as usize, words);
    view(dev, key, res, counter, dest, shape, bypass, make);
}

fn uav_inner(
    dev: &ID3D12Device,
    res: *mut c_void,
    counter: *mut c_void,
    d: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    bypass: bool,
    rdesc_hint: Option<D3D12_RESOURCE_DESC>,
) {
    let rdesc = rdesc_hint.or_else(|| unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() }));
    let d = d.map(|d| {
        let f = crate::packed_view(res, crate::pcrange::format(d.Format, "an unordered-access view"));
        let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER { f } else { texture_view_format_desc(rdesc.as_ref(), f, false) }, ..*d };
        if one_plane_desc(rdesc.as_ref()) {
            unsafe {
                if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
                    d.Anonymous.Texture2D.PlaneSlice = 0;
                } else if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY {
                    d.Anonymous.Texture2DArray.PlaneSlice = 0;
                }
            }
        }
        if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
            let b = unsafe { &mut d.Anonymous.Buffer };
            let elem = if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { crate::format_bytes(d.Format.0 as u32).unwrap_or(0) };
            fit_buffer_desc(rdesc.as_ref(), b.FirstElement, &mut b.NumElements, elem);
        }
        d
    });
    if let Some(v) = d.filter(|v| v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        crate::pcrange::buffer_view_flags(unsafe { v.Anonymous.Buffer }.Flags.0, "an unordered-access view");
    }
    let d = d.as_ref();
    if crate::views::truth::on() {
        let null = d.is_some_and(|d| !(d.ViewDimension.0 <= 8 && fits_desc(rdesc.as_ref(), d.ViewDimension.0)) || (d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER && unsafe { d.Anonymous.Buffer.NumElements } == 0));
        let (first, bytes) = d.filter(|d| d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER).map_or((0, 0), |d| {
            let b = unsafe { d.Anonymous.Buffer };
            let elem = if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { crate::format_bytes(d.Format.0 as u32).unwrap_or(0) };
            (b.FirstElement * elem, b.NumElements as u64 * elem)
        });
        crate::views::truth::host_view(dest.ptr, if null { 0 } else { res as usize }, first, bytes);
    }
    let shape = match rdesc {
        None => crate::descdiag::ViewShape::Null,
        Some(r) if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => crate::descdiag::ViewShape::Buf,
        Some(_) => crate::descdiag::ViewShape::Tex,
    };
    let dbg = crate::debug_layer_on();
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, count_empty: bool| unsafe {
        if dbg {
            MAKING.set(Some((res as usize, "an unordered-access view", uav_words(d))));
        }
        // A format outside the texture's cast class is null, as for shader-resource views (w-r3o:
        // the unordered path made it, an invalid view on the PC).
        let null = d.filter(|d| !(d.ViewDimension.0 <= 8 && fits_desc(rdesc.as_ref(), d.ViewDimension.0)) || !format_fits_desc(rdesc.as_ref(), d.Format) || (d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER && d.Anonymous.Buffer.NumElements == 0 && (!count_empty || EMPTY.hit() > 0))).map(null_uav);
        let (r, c, d) = match &null { Some(n) => (std::ptr::null_mut(), std::ptr::null_mut(), Some(n)), None => (res, counter, d) };
        (Interface::vtable(dev).CreateUnorderedAccessView)(dev.as_raw(), r, c, d.map_or(std::ptr::null(), |d| d as *const _), at);
        if dbg {
            MAKING.set(None);
        }
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let key = (1, res as usize, counter as usize, uav_words(d));
    view(dev, key, res, counter, dest, shape, bypass, make);
}

/// A constant-buffer view of `bytes` (rounded up to 256) at card address `gpu` in `res`.
pub(crate) fn cbv(dev: &ID3D12Device, res: *mut c_void, gpu: u64, bytes: u32, dest: D3D12_CPU_DESCRIPTOR_HANDLE) {
    cbv_inner(dev, res, gpu, bytes, dest, false);
}

/// A constant-buffer view at title address `va`: bypasses the view cache for the D4 single-use
/// dynamic buffer classes when `VICTORY_VIEW_CACHE_BYPASS` is enabled.
#[inline]
pub(crate) fn cbv_at(dev: &ID3D12Device, res: *mut c_void, gpu: u64, bytes: u32, dest: D3D12_CPU_DESCRIPTOR_HANDLE, va: u64) {
    let bypass = !res.is_null() && should_bypass(true, va);
    cbv_inner(dev, res, gpu, bytes, dest, bypass);
}

fn cbv_inner(dev: &ID3D12Device, res: *mut c_void, gpu: u64, bytes: u32, dest: D3D12_CPU_DESCRIPTOR_HANDLE, bypass: bool) {
    let d = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: gpu, SizeInBytes: bytes.max(1).next_multiple_of(256) };
    // A constant-buffer view off the 256-byte line or over 64 KiB fails validation, and a void
    // call that fails removes the device: made null instead, counted and logged once.
    let d = if gpu % 256 != 0 || d.SizeInBytes > 65536 {
        MISFITS.hit();
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| host::log!("gfx: a constant-buffer view at {gpu:#x} of {} bytes (off the 256-byte line or over 64 KiB) made null; from {}", d.SizeInBytes, host::callers(6)));
        D3D12_CONSTANT_BUFFER_VIEW_DESC::default()
    } else {
        d
    };
    if crate::views::truth::on() {
        let base = unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map_or(0, |r| unsafe { r.GetGPUVirtualAddress() });
        let live = d.BufferLocation != 0 && base != 0;
        crate::views::truth::host_view(dest.ptr, if live { res as usize } else { 0 }, if live { d.BufferLocation - base } else { 0 }, d.SizeInBytes as u64);
    }
    let make = |at: D3D12_CPU_DESCRIPTOR_HANDLE, _count_empty: bool| unsafe {
        (Interface::vtable(dev).CreateConstantBufferView)(dev.as_raw(), &d, at);
    };
    if bypass && bypass_mode() == BypassMode::On {
        live::made(dest.ptr, res);
        BYPASSED.hit();
        return view_direct(dest, crate::descdiag::on(), make);
    }
    let shape = if res.is_null() { crate::descdiag::ViewShape::Null } else { crate::descdiag::ViewShape::Buf };
    let key = (2, res as usize, 0, [gpu, d.SizeInBytes as u64, 0, 0, 0]);
    view(dev, key, res, std::ptr::null_mut(), dest, shape, bypass, make);
}

/// Drop evicted resource references off the Present thread and outside shard locks so a
/// sole-owner `ID3D12Resource::Release` (`D3DKMTDestroyAllocation`) never stalls `Present`.
pub(crate) fn drop_evicted_resources(dead: Vec<ID3D12Resource>) {
    if dead.is_empty() {
        return;
    }
    #[cfg(test)]
    {
        drop(dead);
    }
    #[cfg(not(test))]
    {
        static TX: std::sync::OnceLock<std::sync::mpsc::Sender<Vec<ID3D12Resource>>> = std::sync::OnceLock::new();
        let tx = TX.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<ID3D12Resource>>();
            let _ = std::thread::Builder::new()
                .name("gfx-vc-reaper".into())
                .spawn(move || {
                    while let Ok(batch) = rx.recv() {
                        drop(batch);
                    }
                });
            tx
        });
        let _ = tx.send(dead);
    }
}

/// Texture-view eviction age in presents: 64 presents (~2.1 s) at 30 fps, scaled linearly with
/// target FPS (128 at 60 fps, 256 at 120/unlocked) so wall-clock retention stays ~2 s.
#[inline]
fn max_age_presents(fps_hint: u32) -> u64 {
    ((64u64 * fps_hint as u64 + 15) / 30).clamp(64, 512)
}

/// At each present, sweep one shard (`(now - 1) % SHARDS`) using the FPS-scaled age window and
/// sole-owner resource policy. Amortizes eviction across presents instead of stalling every 64th.
pub(crate) fn frame_done() {
    let now = PRESENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let shard_idx = ((now - 1) as usize) & (SHARDS - 1);
    let max_age = max_age_presents(crate::fps::target_fps_hint());
    let diag = crate::descdiag::on();
    let t0 = diag.then(host::frames::qpc);
    let refs = |r: &Option<ID3D12Resource>| {
        r.as_ref().map_or(2, |r| unsafe {
            let v = Interface::vtable(r);
            (v.base__.base__.base__.base__.AddRef)(r.as_raw());
            (v.base__.base__.base__.base__.Release)(r.as_raw())
        })
    };
    let mut freed = 0u64;
    let mut kept_shard = 0u64;
    let mut dead_res: Vec<ID3D12Resource> = Vec::new();
    {
        let mut g = CACHE[shard_idx].lock().unwrap();
        if let Some(c) = g.as_mut() {
            let mut gone = Vec::new();
            c.map.retain(|k, e| {
                let keep = now.saturating_sub(e.used) <= max_age && refs(&e._res) > 1 && refs(&e._counter) > 1;
                if !keep {
                    if diag {
                        crate::descdiag::vc_note_evict(e.diag_tag, key_hash(k), e.uses);
                    }
                    if let Some(r) = e._res.take() {
                        dead_res.push(r);
                    }
                    if let Some(r) = e._counter.take() {
                        dead_res.push(r);
                    }
                    gone.push(e.slot);
                }
                keep
            });
            freed = gone.len() as u64;
            kept_shard = c.map.len() as u64;
            c.free.extend(gone);
        }
    }
    drop_evicted_resources(dead_res);
    crate::views::flat::maybe_gc_twins(now);
    SHARD_KEPT[shard_idx].store(kept_shard, std::sync::atomic::Ordering::Relaxed);
    if freed > 0 {
        FREED.add(freed);
    }
    if let Some(t0) = t0 {
        let total_kept: u64 = SHARD_KEPT.iter().map(|s| s.load(std::sync::atomic::Ordering::Relaxed)).sum();
        crate::descdiag::record_sweep(now, host::frames::qpc().saturating_sub(t0), freed, total_kept);
    }
}

#[cfg(test)]
pub(crate) fn test_total_entries() -> usize {
    CACHE.iter().map(|s| s.lock().unwrap().as_ref().map_or(0, |c| c.map.len())).sum()
}

#[cfg(test)]
pub(crate) fn test_occupied_shards() -> usize {
    CACHE.iter().filter(|s| s.lock().unwrap().as_ref().is_some_and(|c| !c.map.is_empty())).count()
}

#[cfg(test)]
#[test]
fn view_cache_age_scales_with_target_fps() {
    assert_eq!(max_age_presents(30), 64);
    assert_eq!(max_age_presents(40), 85);
    assert_eq!(max_age_presents(60), 128);
    assert_eq!(max_age_presents(120), 256);
    assert_eq!(max_age_presents(240), 512);
}

/// A probe, not a test of ours: one raw buffer view on the software renderer under the debug
/// layer, sized by PROBE_WIDTH / PROBE_FIRST / PROBE_N (hex), and what Direct3D says of it. A
/// refused view removes the process's one WARP device, so it is run alone, one process a shape:
/// `cargo test --profile diag -p gfx -- --ignored --nocapture view_end_probe`.
#[cfg(test)]
mod view_end_probe {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;

    #[test]
    #[ignore = "a probe: its view may remove the device; run alone"]
    fn view_end_probe() {
        let get = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(d);
        let (width, first, n) = (get("PROBE_WIDTH", 1 << 32), get("PROBE_FIRST", 0x3fff_ff80), get("PROBE_N", 0x7f) as u32);
        crate::debug_first();
        unsafe {
            let x: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            // The software renderer only. On 2026-11-29 a variant of this probe on the real card froze the
            // whole PC within seconds (hard restart needed). Never point this at the card.
            let a: IDXGIAdapter = x.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            let d = d.unwrap();
            let q: ID3D12InfoQueue = d.cast().unwrap();
            let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            let how = match d.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) {
                Ok(()) => "reserved".to_string(),
                Err(e) => {
                    d.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                    format!("committed (reserved refused: {e})")
                }
            };
            let r = r.unwrap();
            let h: ID3D12DescriptorHeap = d.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, ..Default::default() }).unwrap();
            let v = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_SRV_DIMENSION_BUFFER, Shader4ComponentMapping: 0x1688,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
            };
            let before = q.GetNumStoredMessages();
            d.CreateShaderResourceView(&r, Some(&v), h.GetCPUDescriptorHandleForHeapStart());
            let mut said = Vec::new();
            for i in before..q.GetNumStoredMessages() {
                let mut len = 0;
                let _ = q.GetMessage(i, None, &mut len);
                let mut b = vec![0u64; len.div_ceil(8)];
                let m = b.as_mut_ptr() as *mut D3D12_MESSAGE;
                if q.GetMessage(i, Some(m), &mut len).is_ok() {
                    said.push(format!("{} {}: {}", (*m).Severity.0, (*m).ID.0, String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength)).chars().take(160).collect::<String>()));
                }
            }
            eprintln!("PROBE width {width:#x} ({how}) first {first:#x} n {n:#x} last byte {:#x}: removed {:?}; messages {}", first * 4 + n as u64 * 4 - 1, d.GetDeviceRemovedReason().err().map(|e| e.code().0 as u32), if said.is_empty() { "none".into() } else { said.join(" | ") });
        }
    }
}
