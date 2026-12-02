//! rt: the ray-tracing builder's 7 functions answered with hardware ray tracing.
//!
//! The builder DLL the game ships is never loaded. Its 7 imported names (C++ members of
//! `XboxBvhBuilder`; on x64 a member takes `this` as its first argument) are answered here.
//! The game's objects (its device, its lists) are `gfx`'s, and its GPU addresses are `mem`'s
//! homes; the answers resolve them there and call the core in `at`, which takes the real objects.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

use windows::core::HRESULT;
use windows::Win32::Graphics::Direct3D12::*;

pub mod builder;
pub mod contract;
pub mod packed;
pub mod stage;
pub mod valid;
pub use builder::{images, BatchedDesc2, Builder, GeometryEntry, Home, INSTANCE_ENTRY};

static CURRENT: AtomicPtr<Mutex<Builder>> = AtomicPtr::new(std::ptr::null_mut());
static MEM_HOOKS: std::sync::Once = std::sync::Once::new();
static HAS_PENDING_UNMAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PENDING_UNMAPS: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());

fn queue_unmap(va: usize, len: usize, is_free: bool) {
    if len == 0 || CURRENT.load(Ordering::Acquire).is_null() || mem::is_cpu_only_window(va, len) {
        return;
    }
    let (va64, len64) = (va as u64, len as u64);
    let mut g = PENDING_UNMAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(last) = g.last_mut() {
        if last.2 == is_free && last.0.saturating_add(last.1) == va64 {
            last.1 = last.1.saturating_add(len64);
            HAS_PENDING_UNMAPS.store(true, Ordering::Release);
            return;
        }
    }
    if g.len() < 1 << 18 {
        g.push((va64, len64, is_free));
        HAS_PENDING_UNMAPS.store(true, Ordering::Release);
    }
}

fn on_mem_map(e: &mem::MapEvent) {
    if let mem::MapEvent::Unmapped { va, len } = *e {
        queue_unmap(va, len, false);
    }
}

fn on_mem_free(va: usize, len: usize) {
    queue_unmap(va, len, true);
}

fn drain_pending_unmaps(b: &mut Builder) {
    if HAS_PENDING_UNMAPS.swap(false, Ordering::Acquire) {
        let _stage = stage::enter(stage::RT_EVICT);
        let ranges = std::mem::take(&mut *PENDING_UNMAPS.lock().unwrap_or_else(|e| e.into_inner()));
        if !ranges.is_empty() {
            b.evict_unmapped(&ranges);
        }
    }
}
static KNOBS: host::Counter = host::Counter::new("rt: build option with no Direct3D 12 counterpart (64-bit Morton codes)");
static SHORT_HOME: host::Counter = host::Counter::new("rt: home shorter than the range a build reads");
static TEXTURE_HOME: host::Counter = host::Counter::new("rt: ranges a build reads whose home is a texture (no card address there: sent from the processor's memory, or the geometry left out)");

/// `bytes` bytes at game GPU address `game`, where the card reads them (`mem`'s home). A build
/// is a bind: stream is told of the range first (through gfx, as for a view), so bytes that
/// arrived in the streaming pool get their card copy before the home is looked up. A home that
/// is still shorter than the range leaves that geometry empty, and is named in the log, never
/// silently.
pub fn mem_home(game: u64, bytes: u64) -> Option<u64> {
    let _stage = stage::enter(stage::RT_HOME);
    gfx::tell_buffer_use(game, bytes);
    let h = mem::home(game)?;
    // gate6a: a texture's home has card address 0, and a build reading it faults the card.
    if !h.is_buffer() {
        TEXTURE_HOME.hit();
        if TEXTURE_HOME.get() <= 16 {
            host::log!("rt: the home at {game:#x} is a texture (no card address): the {bytes:#x} bytes a build reads there come from the processor's memory if it holds them");
        }
        return None;
    }
    if h.contiguous < bytes {
        SHORT_HOME.hit();
        if SHORT_HOME.get() <= 16 {
            host::log!("rt: the home at {game:#x} holds {:#x} of the {bytes:#x} bytes a build reads: that geometry is left empty", h.contiguous);
        }
        return None;
    }
    Some(h.gpu)
}

static DEST_NOT_WRITABLE: host::Counter = host::Counter::new("rt: image destinations whose home is no buffer the card writes (unordered access, not a structure-only buffer) holding the whole image");

/// The card address and backing resource of `bytes` bytes at game destination `game` that a pass
/// of ours writes (an image, `builder::images`): `mem`'s home holding them all as one buffer with
/// unordered access.
pub fn dest_home_res(game: u64, bytes: u64) -> Option<(u64, ID3D12Resource)> {
    let _stage = stage::enter(stage::RT_HOME);
    let h = mem::home_covering(game, bytes, mem::Access::Write)?;
    let f = unsafe { h.resource.GetDesc() }.Flags.0;
    let ok = h.is_buffer() && h.contiguous >= bytes && f & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 && f & D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE.0 == 0;
    if !ok {
        DEST_NOT_WRITABLE.hit();
    }
    ok.then_some((h.gpu, h.resource))
}

/// The card address of `bytes` bytes at game destination `game` that a pass of ours writes (an
/// image, `builder::images`): `mem`'s home holding them all as one buffer with unordered access.
pub fn dest_home(game: u64, bytes: u64) -> Option<u64> {
    dest_home_res(game, bytes).map(|(gpu, _)| gpu)
}

/// The builder, if one was made (none: every structure reads empty, the run goes on).
fn with<R>(f: impl FnOnce(&mut Builder) -> R) -> Option<R> {
    let b = CURRENT.load(Ordering::Acquire);
    if b.is_null() {
        return host::stop!("rt: builder used before it was made", None);
    }
    let t = std::time::Instant::now();
    let mut g = unsafe { &*b }.lock().unwrap_or_else(|e| e.into_inner());
    let wait_us = t.elapsed().as_micros() as u64;
    if wait_us > 0 {
        host::frames::add_rt_lock_wait_us(wait_us);
    }
    Some(f(&mut g))
}

/// Our structure's GPU address for a game destination address.
pub fn structure(game: u64) -> Option<u64> {
    with(|b| b.structure(game)).flatten()
}
/// A top-level structure's per-instance table.
pub fn instance_table(game: u64) -> Option<u64> {
    with(|b| b.instance_table(game)).flatten()
}
/// The per-geometry table (0 with no builder).
pub fn geometry_table() -> u64 {
    with(|b| b.geometry_table()).unwrap_or(0)
}

/// The real list behind the game's, or None (the call is skipped: the run goes on).
unsafe fn list(p: *mut c_void) -> Option<ID3D12GraphicsCommandList4> {
    let _stage = stage::enter(stage::RT_LIST);
    match gfx::real_list4(p) {
        Some(l) => Some(l),
        None => host::stop!("rt: a list that is not one of gfx's", None),
    }
}

// The 7 answers. `this` is the game's storage for the builder object (0x18 bytes, which the game
// never reads itself): we keep one pointer there and zero the rest.

unsafe extern "system" fn ctor(this: *mut c_void, device: *mut c_void, _no_validation: bool) -> *mut c_void {
    match gfx::real_device5(device) {
        Some(d) => at::make(this, d),
        // No builder: the object holds nothing, every call after is answered as for no builder.
        None => {
            (this as *mut [usize; 3]).write([0; 3]);
            host::stop!("rt: the builder's device is not gfx's", ())
        }
    }
    this
}

unsafe extern "system" fn dtor(this: *mut c_void) {
    let words = this as *mut *mut Mutex<Builder>;
    let b = words.read();
    words.write(std::ptr::null_mut());
    if !b.is_null() {
        if CURRENT.compare_exchange(b, std::ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire).is_ok() {
            HAS_PENDING_UNMAPS.store(false, Ordering::Release);
            PENDING_UNMAPS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        drop(Box::from_raw(b));
    }
}

/// The builder in the game's object, or None (none was made: the call is answered as for no
/// structures, the run goes on).
unsafe fn this_builder<'a>(this: *mut c_void) -> Option<std::sync::MutexGuard<'a, Builder>> {
    let b = (this as *const *const Mutex<Builder>).read();
    if b.is_null() {
        return host::stop!("rt: builder used before it was made", None);
    }
    let _stage = stage::enter(stage::RT_LOCK);
    Some((*b).lock().unwrap_or_else(|e| e.into_inner()))
}

unsafe extern "system" fn build_batched(this: *mut c_void, game_list: *mut c_void, count: u32, descs: *const BatchedDesc2) {
    if count == 0 || descs.is_null() {
        return;
    }
    let call = stage::Call::begin();
    let Some(l) = list(game_list) else { return };
    let _recording = builder::in_recording(gfx::list_recording(game_list));
    if at::build(this, &l, std::slice::from_raw_parts(descs, count as usize), &mem_home) {
        restore_compute(game_list);
    }
    release(this);
    call.report();
}

/// The game's compute state put back on its list after a pass of ours.
unsafe fn restore_compute(game_list: *mut c_void) {
    let _stage = stage::enter(stage::RT_LIST);
    gfx::restore_compute(game_list);
}

/// Buffers no longer ours go to gfx, which releases (or recycles) them once the card is past
/// the lists recorded so far.
unsafe fn release(this: *mut c_void) {
    if let Some(mut b) = this_builder(this) {
        let _stage = stage::enter(stage::RT_RELEASE);
        let (retired, then) = b.drain_for_release();
        match then {
            Some(cb) => gfx::release_after_recorded_then(retired, cb),
            None => gfx::release_after_recorded(retired),
        }
    }
}

unsafe extern "system" fn prebuild(this: *mut c_void, inputs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, _stream: *const c_void, out: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) {
    if out.is_null() {
        return host::stop!("rt: prebuild sizes asked for with nowhere to put them", ());
    }
    let call = stage::Call::begin();
    let zero = Default::default();
    let i = if inputs.is_null() { &zero } else { &*inputs };
    *out = match this_builder(this) {
        Some(b) => b.prebuild(i),
        // No builder: sizes that make valid allocations (nothing is built in them).
        None => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO { ResultDataMaxSizeInBytes: 256, ScratchDataSizeInBytes: 256, UpdateScratchDataSizeInBytes: 256 },
    };
    call.report();
}

unsafe extern "system" fn copy(this: *mut c_void, game_list: *mut c_void, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) {
    let call = stage::Call::begin();
    let Some(l) = list(game_list) else { return };
    if at::copy(this, &l, dest, src, mode) {
        restore_compute(game_list);
    }
    release(this);
    call.report();
}

unsafe extern "system" fn rehydrate(this: *mut c_void, game_list: *mut c_void, count: u32, descs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, blobs: *const u64) -> HRESULT {
    if count == 0 || descs.is_null() {
        return HRESULT(0);
    }
    let call = stage::Call::begin();
    // The game goes on only on S_OK: a skipped call answers it (its structures read empty).
    let Some(l) = list(game_list) else { return HRESULT(0) };
    let _recording = builder::in_recording(gfx::list_recording(game_list));
    let (hr, changed) = at::rehydrate(this, &l, std::slice::from_raw_parts(descs, count as usize), blobs, &mem_home);
    if changed {
        restore_compute(game_list);
    }
    release(this);
    call.report();
    hr
}

/// The answers' core, on real objects: what the exports call once gfx has resolved the game's
/// device or list. Public so the proofs can drive it on the software renderer.
pub mod at {
    use super::*;

    /// The constructor: one pointer to our builder in the game's object, the rest zeroed.
    pub unsafe fn make(this: *mut c_void, dev: ID3D12Device5) {
        let words = this as *mut *mut c_void;
        // DIAGNOSTIC `VICTORY_RT_OFF=1`: no builder at all, so every build, copy and rehydrate is
        // answered as for none and no structure reaches the card (rays find nothing).
        let off = std::env::var("VICTORY_RT_OFF").as_deref() == Ok("1");
        if off {
            host::log!("rt: DIAGNOSTIC VICTORY_RT_OFF=1: no builder, no structure is built");
        }
        let Some(b) = (if off { None } else { Builder::new(dev) }) else {
            // No builder (its programs or buffers refused, counted): calls are answered as for none.
            (this as *mut [usize; 3]).write([0; 3]);
            return;
        };
        let b = Box::into_raw(Box::new(Mutex::new(b)));
        words.write(b as *mut c_void);
        words.add(1).write(std::ptr::null_mut());
        words.add(2).write(std::ptr::null_mut());
        HAS_PENDING_UNMAPS.store(false, Ordering::Release);
        PENDING_UNMAPS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        MEM_HOOKS.call_once(|| {
            mem::on_map(on_mem_map);
            mem::on_free(on_mem_free);
        });
        CURRENT.store(b, Ordering::Release);
        host::log!("rt: builder made");
    }
    /// One batched build call; true when the list's compute state must be put back.
    pub unsafe fn build(this: *mut c_void, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home) -> bool {
        if contract::on() {
            for d in descs {
                contract::report(contract::build_mismatches(d));
            }
        }
        this_builder(this).is_some_and(|mut b| {
            drain_pending_unmaps(&mut b);
            b.build_batched(list, descs, home)
        })
    }
    /// One copy; true when the list's compute state must be put back.
    pub unsafe fn copy(this: *mut c_void, list: &ID3D12GraphicsCommandList4, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) -> bool {
        if contract::on() {
            contract::report(contract::copy_mismatch(mode, dest, src).into_iter().collect());
        }
        this_builder(this).is_some_and(|mut b| {
            drain_pending_unmaps(&mut b);
            b.copy(list, dest, src, mode)
        })
    }
    /// One rehydrate call: its result, and whether the list's compute state must be put back.
    pub unsafe fn rehydrate(this: *mut c_void, list: &ID3D12GraphicsCommandList4, descs: &[D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC], blobs: *const u64, home: Home) -> (HRESULT, bool) {
        if contract::on() {
            for d in descs {
                contract::report(contract::rehydrate_mismatches(d));
            }
        }
        this_builder(this).map_or((HRESULT(0), false), |mut b| {
            drain_pending_unmaps(&mut b);
            b.rehydrate(list, descs, blobs, home)
        })
    }
}

unsafe extern "system" fn morton64(_this: *mut c_void, _on: bool) {
    KNOBS.hit();
}

const DLL: &str = "XboxBvhBuilder.dll";

macro_rules! export {
    ($name:literal, $f:expr) => {
        host::Export { dll: DLL, name: $name, addr: $f as *const c_void }
    };
}

static EXPORTS: [host::Export; 7] = [
    export!("??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z", ctor as unsafe extern "system" fn(_, _, _) -> _),
    export!("??1XboxBvhBuilder@@QEAA@XZ", dtor as unsafe extern "system" fn(_)),
    export!("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z", build_batched as unsafe extern "system" fn(_, _, _, _)),
    export!("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z", prebuild as unsafe extern "system" fn(_, _, _, _)),
    export!("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z", copy as unsafe extern "system" fn(_, _, _, _, _)),
    export!("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z", rehydrate as unsafe extern "system" fn(_, _, _, _, _) -> _),
    export!("?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z", morton64 as unsafe extern "system" fn(_, _)),
];

/// The console-only imports this crate answers, for the binder in `host`.
// exe: X-101, X-80 (the seven names, thiscall), X-81 (object of 0x18 bytes), X-84 (prebuild).
pub fn exports() -> host::Exports {
    &EXPORTS
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_console_layout_is_0x50_bytes() {
        assert_eq!(std::mem::size_of::<super::BatchedDesc2>(), 0x50);
        // X-82: the postbuild count at +0x30, its 16-byte records' pointer at +0x38; the hint
        // records' size and pointer at +0x40 / +0x48.
        use std::mem::offset_of;
        assert_eq!([offset_of!(super::BatchedDesc2, num_postbuild), offset_of!(super::BatchedDesc2, postbuild), offset_of!(super::BatchedDesc2, stream_bytes), offset_of!(super::BatchedDesc2, stream)], [0x30, 0x38, 0x40, 0x48]);
        assert_eq!(std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>(), 16);
        assert_eq!(std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC>(), 0x30);
        assert_eq!(std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC>(), 0x38);
        assert_eq!(std::mem::size_of::<super::GeometryEntry>(), 48);
    }
}
