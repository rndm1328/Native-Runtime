//! Textures in `gfx` (lane E's file, lent to lane C): the formats a texture may be viewed in,
//! views of every dimension over the card's textures, and the list's texture copies.
//!
//! The console views any texture in any format of the same size (a 32-bit target read as
//! R9G9B9E5, a BC1 texture copied as 64-bit blocks). Direct3D 12 allows that only for formats
//! named at creation (relaxed format casting, a castable-format list), so every texture is made
//! castable to its format's whole size class.

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Formats of one size class: the same bytes an element (or a 4x4 block), so the console casts
/// between them freely. Depth formats keep to their own family (a depth target is not cast to
/// colour formats on Direct3D 12); packed-pair and video formats are not cast.
const CLASSES: &[&[i32]] = &[
    // 128 bits
    &[1, 2, 3, 4],
    // 96 bits
    &[5, 6, 7, 8],
    // 64 bits
    &[9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    // 32 bits: R10G10B10A2, R11G11B10, R8G8B8A8, R16G16, R32 (not D32), R9G9B9E5, B8G8R8A8/X8
    &[23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 67, 87, 88, 89, 90, 91, 92, 93],
    // 32-bit depth families
    &[39, 40, 41],
    // 16 bits: R8G8, R16 (not D16), B5G6R5, B5G5R5A1, B4G4R4A4
    &[48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 85, 86, 115],
    // 16-bit depth family
    &[53, 55, 56],
    // 8 bits
    &[60, 61, 62, 63, 64, 65],
    // 8-byte blocks: BC1, BC4
    &[70, 71, 72, 79, 80, 81],
    // 16-byte blocks: BC2, BC3, BC5, BC6H, BC7
    &[73, 74, 75, 76, 77, 78, 82, 83, 84, 94, 95, 96, 97, 98, 99],
];

const DEPTH: [i32; 4] = [20, 40, 45, 55];

/// The formats a texture of `format` is made castable to: its whole size class, or for a depth
/// format (or a depth-stencil texture, `depth`) its depth family. Empty for formats outside the
/// classes, among them the depth-stencil formats with stencil (D32S8, D24S8: planar, they take
/// no castable list at all): the texture is then made with no list (`None`; an empty list is
/// refused for them too).
pub fn castable_formats(format: DXGI_FORMAT, depth: bool) -> Vec<DXGI_FORMAT> {
    let f = format.0;
    let depthy = depth || DEPTH.contains(&f);
    CLASSES
        .iter()
        .filter(|c| c.contains(&f))
        .find(|c| c.iter().any(|x| DEPTH.contains(x)) == depthy)
        .map(|c| c.iter().map(|&x| DXGI_FORMAT(x)).collect())
        .unwrap_or_default()
}

/// Canonical concrete non-depth format representing `format`'s castable size class so reserved
/// texture shells pool across all castable siblings (`BC1_UNORM`/`BC1_SRGB`/`BC4`,
/// `BC2`/`BC3`/`BC5`/`BC6H`/`BC7`, 32-bit/16-bit/8-bit color) without format-key fragmentation.
/// Formats outside non-depth castable classes (including depth/stencil) return themselves.
pub fn canonical_cast_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    let f = format.0;
    if DEPTH.contains(&f) {
        return format;
    }
    match f {
        1..=4 => DXGI_FORMAT(2),       // 128-bit -> R32G32B32A32_FLOAT
        5..=8 => DXGI_FORMAT(6),       // 96-bit  -> R32G32B32_FLOAT
        9..=18 => DXGI_FORMAT(10),     // 64-bit  -> R16G16B16A16_FLOAT
        23..=39 | 41..=43 | 67 | 87..=93 => DXGI_FORMAT(28), // 32-bit color -> R8G8B8A8_UNORM
        48..=54 | 56..=59 | 85 | 86 | 115 => DXGI_FORMAT(56), // 16-bit color -> R16_UNORM
        60..=65 => DXGI_FORMAT(61),    // 8-bit color -> R8_UNORM
        70..=72 | 79..=81 => DXGI_FORMAT(71), // 8B BC (BC1/BC4) -> BC1_UNORM
        73..=78 | 82..=84 | 94..=99 => DXGI_FORMAT(98), // 16B BC (BC2/3/5/6H/7) -> BC7_UNORM
        _ => format,
    }
}

use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::OnceLock;

use windows::core::HRESULT;
use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D12::*;

use super::{device, part_at, pc, pre_resource, real_of, typed, List};

static COPIES: host::Counter = host::Counter::new("gfx: texture copies (list slot 85, CopyTextureRegion + 1)");
static WHOLE: host::Counter = host::Counter::new("gfx: whole-resource copies (list slot 86, CopyResource + 1)");
static FOOTPRINTS: host::Counter = host::Counter::new("gfx: texture copies with a buffer footprint in game memory (offset moved onto its part)");
static UNALIGNED: host::Counter = host::Counter::new("gfx: texture copies whose footprint is off Direct3D 12's 512/256 lines (unrestricted pitch)");

/// The card copies a footprint at any offset and pitch (D3D12 options 13); the console's
/// footprints come from XG's layout and keep no PC alignment.
fn unrestricted_pitch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(dev) = device() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS13::default();
        let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &mut o as *mut _ as _, std::mem::size_of_val(&o) as u32) }.is_ok() && o.UnrestrictedBufferTextureCopyPitchSupported.as_bool();
        host::log!("gfx: unrestricted buffer-texture copy pitch: {ok}");
        ok
    })
}

/// A copy location with the real resource: a texture's own, or for a footprint in a game buffer
/// the part its bytes are in, the footprint's offset moved onto that part. None: a copy gfx
/// cannot make (counted; left out).
unsafe fn real_location(l: *const D3D12_TEXTURE_COPY_LOCATION) -> Option<D3D12_TEXTURE_COPY_LOCATION> {
    let mut c = unsafe { std::ptr::read(l) };
    let game = unsafe { *(&c.pResource as *const _ as *const *mut c_void) };
    if c.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
        FOOTPRINTS.hit();
        let f = unsafe { &mut c.Anonymous.PlacedFootprint };
        let (real, off, left) = part_at(game, f.Offset);
        let bytes = f.Footprint.RowPitch as u64 * f.Footprint.Height as u64 * f.Footprint.Depth as u64;
        if left < bytes {
            host::log!("gfx: a footprint of {bytes} bytes at {:#x} with {left} left in its part", f.Offset);
            std::mem::forget(c);
            return host::stop!("gfx: a texture copy footprint across a split buffer's parts (the copy left out)", None);
        }
        f.Offset = off;
        if (off % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64 != 0 || f.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0) && {
            UNALIGNED.hit();
            !unrestricted_pitch()
        } {
            host::log!("gfx: footprint at {off:#x}, pitch {}", f.Footprint.RowPitch);
            std::mem::forget(c);
            return host::stop!("gfx: a texture copy footprint off the 512/256 lines on a card without unrestricted pitch (the copy left out)", None);
        }
        unsafe { *(&mut c.pResource as *mut _ as *mut *mut c_void) = real };
    } else {
        unsafe { *(&mut c.pResource as *mut _ as *mut *mut c_void) = real_of(game) };
    }
    Some(c)
}

// exe: X-463
/// List slot 85: (dst LOCATION*, x, y, z, src LOCATION*, BOX* or NULL, u32 0), CopyTextureRegion
/// with one trailing word.
pub(crate) unsafe extern "system" fn list_copy_texture_region_85(this: *mut c_void, dst: *const D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, src: *const D3D12_TEXTURE_COPY_LOCATION, bx: *const D3D12_BOX, _zero: u32) {
    let _ours = crate::ours_at(115, "list_copy_texture_region_85");
    crate::sched::before_work(this);
    COPIES.hit();
    crate::still_home(unsafe { *(dst as *const *mut c_void) }, "a texture copy (slot 85) into");
    crate::still_home(unsafe { *(src as *const *mut c_void) }, "a texture copy (slot 85) from");
    unsafe {
        let (d, s) = (real_location(dst), real_location(src));
        let (v, r) = pc::<List>(this);
        if let (Some(d), Some(s)) = (&d, &s) {
            if !crate::copy_unlike(d, s) {
                crate::note_placed_footprint_copy(dst);
                let raw = |l: &D3D12_TEXTURE_COPY_LOCATION| l.pResource.as_ref().map_or(std::ptr::null_mut(), |p| windows::core::Interface::as_raw(p));
                let (dr, sr) = (raw(d), raw(s));
                crate::states::read(this, sr, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
                crate::states::write(this, dr, D3D12_RESOURCE_STATE_COPY_DEST.0);
                crate::writers::touch(r, dr);
                crate::invalidate_twin_state(this, dr as usize);
                crate::clear_twin_dsw_leave(this, sr as usize);
                crate::note_list_alias_command(this, sr as usize, D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32);
                crate::note_list_alias_command(this, dr as usize, D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32);
                if !crate::depth_alias::is_tracked(dr as usize) {
                    crate::note_shared_area_barrier(dr as usize);
                }
                (v.CopyTextureRegion)(r, d, x, y, z, s, bx);
            }
        }
        // The locations hold the real resources without a reference of their own.
        std::mem::forget(d);
        std::mem::forget(s);
    }
}

// exe: X-463
/// List slot 86: (dst, src, u32 flags), CopyResource with the console's flags word.
pub(crate) unsafe extern "system" fn list_copy_resource_86(this: *mut c_void, dst: *mut c_void, src: *mut c_void, flags: u32) {
    let _ours = crate::ours_at(116, "list_copy_resource_86");
    WHOLE.hit();
    // exe: X-710. The console's in-place copy (flag 0x10: rebuild a depth texture's compression
    // after a full-screen pass) has no PC form, and the PC refuses a copy onto itself: nothing
    // to do (the PC keeps its own depth compression). Counted; the first logged with the
    // texture's recorded layout and whether it has a twin (lane H: did the twin's sync back
    // come first).
    if dst == src {
        if SELF_COPIES.hit() <= 8 {
            host::log!("gfx: a copy of {dst:p} onto itself, flags {flags:#x} (left out): recorded layout {:?}, twin {}", crate::texture_layout(dst), crate::twin::of(real_of(dst) as usize).is_some());
        }
        return;
    }
    if crate::is_split(dst) || crate::is_split(src) {
        host::stop!("gfx: a whole-resource copy of a resource in parts (left out)", return);
    }
    crate::still_home(dst, "a resource copy (slot 86) into");
    crate::still_home(src, "a resource copy (slot 86) from");
    if crate::resources_unlike(real_of(dst), real_of(src)) {
        return;
    }
    crate::sched::before_work(this);
    crate::note_whole_buffer_copy(dst);
    let (dr, sr) = (real_of(dst), real_of(src));
    crate::note_list_alias_command(this, sr as usize, D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32);
    crate::note_list_alias_command(this, dr as usize, D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32);
    if !crate::depth_alias::is_tracked(dr as usize) {
        crate::note_shared_area_barrier(dr as usize);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        crate::states::read(this, sr, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        crate::states::write(this, dr, D3D12_RESOURCE_STATE_COPY_DEST.0);
        crate::writers::touch(r, dr);
        crate::invalidate_twin_state(this, dr as usize);
        crate::clear_twin_dsw_leave(this, sr as usize);
        (v.CopyResource)(r, dr, sr);
    }
}

pub(crate) static SELF_COPIES: host::Counter = host::Counter::new("gfx: whole-resource copies of a resource onto itself (the console's depth compression rebuild: left out, the PC refuses them)");
static TEXTURE_MAPS: host::Counter =host::Counter::new("gfx: textures the processor maps (X-393, X-478), answered with their game address");
static CARD_WRITTEN_MAPS: host::Counter = host::Counter::new("gfx: processor maps of textures the card writes (read back by stream)");
static TEXTURE_UNMAPS: host::Counter = host::Counter::new("gfx: texture unmaps (stream converts what changed: held maps, X-483)");

/// Stream's side of textures the processor writes: (game address, the real resource, the game's
/// description) at a map; and at an unmap (that texture) and once a frame (None: all of them),
/// to convert what changed.
type Mapped = fn(u64, &ID3D12Resource, &D3D12_RESOURCE_DESC);
static PROCESSOR_TEXTURES: OnceLock<(Mapped, fn(Option<u64>))> = OnceLock::new();

/// Stream registers how textures the processor maps are kept on the card.
pub fn on_processor_textures(mapped: Mapped, frame: fn(Option<u64>)) {
    if PROCESSOR_TEXTURES.set((mapped, frame)).is_err() {
        host::stop!("gfx: on_processor_textures registered twice (the first kept)", ());
    }
}

/// Stream's read-back of a texture the card writes, at the processor's map: (game address, the
/// real resource, the game's description, the layout gfx last put it in); true when the
/// texture's console bytes are in the game's memory.
/// The last argument is the lock's mode from the game's record (X-704: 1 reads, 2 writes; 0
/// unknown).
type ReadBack = fn(u64, &ID3D12Resource, &D3D12_RESOURCE_DESC, u32, u32) -> bool;
static READ_BACK: OnceLock<ReadBack> = OnceLock::new();
/// Stream's copy of the game's console bytes back onto the card at an unmap of a texture the
/// card writes (a map that wrote it): (game address, real resource, game description, layout).
type WriteBack = fn(u64, &ID3D12Resource, &D3D12_RESOURCE_DESC, u32);
static WRITE_BACK: OnceLock<WriteBack> = OnceLock::new();

/// Stream registers how a card-written texture the processor wrote through a map goes back.
pub fn on_texture_write_back(f: WriteBack) {
    if WRITE_BACK.set(f).is_err() {
        host::stop!("gfx: on_texture_write_back registered twice");
    }
}

/// Stream registers how a texture the card writes is read back into the game's memory.
pub fn on_texture_read_back(f: ReadBack) {
    if READ_BACK.set(f).is_err() {
        host::stop!("gfx: on_texture_read_back registered twice (the first kept)", ());
    }
}

/// Stream's read-back of game texture `o` (its card bytes into the game's memory at its address,
/// in the console layout); false with none registered or a failed one.
pub(crate) fn read_back(o: *mut c_void) -> bool {
    let p = pre_resource(o);
    let (at, Some(d)) = (p.at.load(Relaxed), p.game_desc().map(|g| g.0)) else { return false };
    let l = crate::texture_layout(o).unwrap_or(0);
    let r = unsafe { typed::<ID3D12Resource>(o) };
    READ_BACK.get().is_some_and(|f| f(at, r, &d, l, 1))
}

/// Once a frame (after a present): stream converts the mapped textures whose bytes changed.
pub(crate) fn frame() {
    if let Some((_, f)) = PROCESSOR_TEXTURES.get() {
        f(None);
    }
}

// exe: X-393, X-478, X-480
/// Resource slot 8 on a texture: the game maps subresource 0 with a byte range, adds the
/// range's offset itself and moves the pointer into its processor window, so the answer is the
/// texture's game address, byte 0 (its console bytes stay in game memory). The map is only an
/// address query: Bink keeps the pointer and writes every frame after the unmap, so stream is
/// told of the texture here and converts what changed once a frame. A texture the GPU writes
/// would need its card bytes back in the console layout first.
/// Processor memory of its own for a mapped texture with no game address: the texture's
/// allocation size, once per texture (kept for the run).
fn scratch(this: *mut c_void) -> usize {
    static S: std::sync::Mutex<Option<std::collections::HashMap<usize, usize>>> = std::sync::Mutex::new(None);
    *S.lock().unwrap().get_or_insert_with(Default::default).entry(this as usize).or_insert_with(|| {
        let bytes = crate::device().map_or(1 << 20, |d| unsafe { d.GetResourceAllocationInfo(0, &[typed::<ID3D12Resource>(this).GetDesc()]) }.SizeInBytes as usize).max(4096);
        unsafe { windows::Win32::System::Memory::VirtualAlloc(None, bytes, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) as usize }
    })
}

pub(crate) unsafe fn map(this: *mut c_void, sub: u32, range: *const D3D12_RANGE, out: *mut *mut c_void) -> HRESULT {
    TEXTURE_MAPS.hit();
    let p = pre_resource(this);
    let at = p.at.load(Relaxed);
    let Some(d) = p.game_desc().map(|g| g.0).filter(|_| at != 0) else {
        host::log!("gfx: the processor maps a texture (subresource {sub}) made with no game address");
        return host::stop!("gfx: the processor maps a texture with no game address (no console bytes to point at; memory of its own)", {
            if !out.is_null() {
                unsafe { *out = scratch(this) as *mut c_void };
            }
            S_OK
        });
    };
    if sub != 0 {
        host::log!("gfx: the processor maps subresource {sub} of the texture at {at:#x}");
        host::stop!("gfx: the processor maps a texture's subresource other than 0 (X-478 maps 0 with a byte range; answered at the texture's address)", ());
    }
    if d.Flags.0 & 7 != 0 {
        // The first few (X-704: which of the lock's callers reads it): the callers, and the
        // game's lock record behind `out` (its engine object at +0x30, subresource +0x38,
        // mode +0x3c) read before the answer is written.
        if CARD_WRITTEN_MAPS.hit() <= 16 {
            let rec = (!out.is_null()).then(|| unsafe { let r = out as *const u8; (*(r.add(0x30) as *const u64), *(r.add(0x38) as *const u32), *(r.add(0x3c) as *const u32)) });
            host::log!("gfx: the processor maps the texture at {at:#x} (dim {} {}x{}x{} format {} levels {} layout {:#x}), range {:?}, flags {:#x}; record (object, sub, mode) {rec:x?}; callers {}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels, d.Layout.0, (!range.is_null()).then(|| unsafe { ((*range).Begin, (*range).End) }), d.Flags.0, host::callers(4));
        }
        // Its card bytes copied back into the game's memory in the console layout (stream); a
        // failed one goes on with what that memory holds.
        let res = unsafe { typed::<ID3D12Resource>(this) };
        let mode = if out.is_null() { 0 } else { unsafe { *((out as *const u8).add(0x3c) as *const u32) } };
        if !READ_BACK.get().is_some_and(|f| f(at, res, &d, crate::texture_layout(this).unwrap_or(u32::MAX), mode)) {
            host::stop!("gfx: the processor maps a texture the GPU writes and its read-back failed (the game reads its memory's old bytes)", ());
        }
        if !out.is_null() {
            unsafe { *out = at as *mut c_void };
        }
        return S_OK;
    }
    let Some((mapped, _)) = PROCESSOR_TEXTURES.get() else {
        return host::stop!("gfx: the processor maps a texture and no conversion is registered (stream's on_processor_textures; its bytes stay in the game's memory)", {
            if !out.is_null() {
                unsafe { *out = at as *mut c_void };
            }
            S_OK
        });
    };
    mapped(at, unsafe { typed::<ID3D12Resource>(this) }, &d);
    if !out.is_null() {
        unsafe { *out = at as *mut c_void };
    }
    S_OK
}

// exe: X-479, X-480, X-483
/// Resource slot 9 on a texture: the game's written range is always NULL. A held map (written
/// while held) ends here, so stream converts what changed; an address-only map (Bink) writes
/// after it, which the once-a-frame conversion takes.
pub(crate) unsafe fn unmap(this: *mut c_void, _sub: u32, _range: *const D3D12_RANGE) {
    TEXTURE_UNMAPS.hit();
    let p = pre_resource(this);
    if let Some(d) = p.game_desc().map(|g| g.0).filter(|d| d.Flags.0 & 7 != 0) {
        // Read back at its map; what the map wrote goes back to the card (stream knows the
        // map's mode).
        if let Some(f) = WRITE_BACK.get() {
            f(p.at.load(Relaxed), unsafe { typed::<ID3D12Resource>(this) }, &d, crate::texture_layout(this).unwrap_or(u32::MAX));
        }
        return;
    }
    if let Some((_, f)) = PROCESSOR_TEXTURES.get() {
        f(Some(p.at.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;

    fn warp() -> ID3D12Device10 {
        unsafe {
            crate::debug_first();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap().cast().unwrap()
        }
    }

    /// Every class's every format is accepted in a castable list on WARP, for a plain texture
    /// and with each class's usual flags (render target and unordered access for colour, depth
    /// for the depth families); and the live case of lane C's c-warp56 (an R32_UINT texture read
    /// as R9G9B9E5) makes its view without an error.
    #[test]
    fn every_class_is_castable_on_warp() {
        let dev = warp();
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        for class in CLASSES {
            let f = DXGI_FORMAT(class[0]);
            let depth = class.iter().any(|x| DEPTH.contains(x));
            let list = castable_formats(f, depth);
            assert!(!list.is_empty(), "{class:?}");
            let bc = (70..=99).contains(&class[0]);
            let flags = if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else if bc || class[0] == 5 { D3D12_RESOURCE_FLAG_NONE } else { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
            let base = list.iter().copied().find(|x| ![1, 9, 19, 23, 27, 33, 39, 44, 48, 53, 60, 70, 73, 79, 82, 94, 97].contains(&x.0)).unwrap_or(f);
            let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: base, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default() };
            let mut res: Option<ID3D12Resource> = None;
            if unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, None, &mut res) }.is_err() {
                // WARP makes no D32S8 or D24S8 texture at all, list or not.
                eprintln!("class {class:?}: {} with flags {:#x} not made on this device; skipped", base.0, flags.0);
                continue;
            }
            let r = unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&list), &mut res) };
            assert!(r.is_ok(), "class {class:?} as {} with flags {:#x}: {r:?}", base.0, flags.0);
        }
        // The live case.
        let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default() };
        let list = castable_formats(DXGI_FORMAT_R32_UINT, false);
        assert!(list.contains(&DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource3(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&list), &mut res) }.unwrap();
        let heap: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }) }.unwrap();
        let v = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } } };
        unsafe { dev.CreateShaderResourceView(res.as_ref(), Some(&v), heap.GetCPUDescriptorHandleForHeapStart()) };
        assert!(unsafe { dev.GetDeviceRemovedReason() }.is_ok());
        assert!(castable_formats(DXGI_FORMAT_D32_FLOAT, false).contains(&DXGI_FORMAT_R32_FLOAT), "depth keeps to its family");
        assert!(!castable_formats(DXGI_FORMAT_D32_FLOAT, false).contains(&DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!castable_formats(DXGI_FORMAT_R32_FLOAT, true).contains(&DXGI_FORMAT_R8G8B8A8_UNORM), "a depth target of R32 keeps to the D32 family");
        assert!(castable_formats(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, true).is_empty() && castable_formats(DXGI_FORMAT_D24_UNORM_S8_UINT, true).is_empty(), "stencil formats: no list");
    }

    static MAPS: std::sync::Mutex<Vec<(u64, i32)>> = std::sync::Mutex::new(Vec::new());

    /// Slots 8 and 9 on a texture made at a game address: Map answers the address, byte 0
    /// (X-478's shape: subresource 0 with a byte range), and tells stream of the texture with the
    /// game's description; Unmap asks stream to convert that texture's changes.
    #[test]
    fn a_texture_map_answers_its_address_and_tells_stream() {
        on_processor_textures(|at, _res, d| MAPS.lock().unwrap().push((at, d.Layout.0)), |at| MAPS.lock().unwrap().push((at.unwrap_or(0), -1)));
        let dev = warp();
        let desc = D3D12_RESOURCE_DESC1 { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource3(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_BARRIER_LAYOUT_COMMON, None, None, None, &mut res) }.unwrap();
        let o = super::super::wrap(super::super::Kind::Resource, res.unwrap()) as *mut c_void;
        let at = 0x1f90710000u64;
        pre_resource(o).at.store(at, Relaxed);
        pre_resource(o).set_game_desc(super::super::GameDesc::of1(&D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT(0x100), Flags: D3D12_RESOURCE_FLAGS(0x300000), ..desc }));
        let mut out = std::ptr::null_mut();
        assert_eq!(unsafe { map(o, 0, &D3D12_RANGE { Begin: 1024, End: 2048 }, &mut out) }, S_OK);
        assert_eq!(out as u64, at, "byte 0: the game adds the offset");
        unsafe { unmap(o, 0, std::ptr::null()) };
        assert_eq!(*MAPS.lock().unwrap(), [(at, 0x100), (at, -1)], "mapped, then converted at the unmap");
    }
}

#[cfg(test)]
mod copies {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;

    fn buffer(dev: &ID3D12Device, heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
        r.unwrap()
    }

    fn loc_sub(r: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(r) }, Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } }
    }

    fn loc_fp(r: &ID3D12Resource, offset: u64, w: u32, h: u32, pitch: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: w, Height: h, Depth: 1, RowPitch: pitch } };
        D3D12_TEXTURE_COPY_LOCATION { pResource: unsafe { std::mem::transmute_copy(r) }, Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } }
    }

    /// What slot 85 relies on: the card copies between a texture and a buffer footprint at an
    /// offset and pitch off Direct3D 12's 512/256 lines (the console's XG footprints), both ways,
    /// read back.
    #[test]
    fn unaligned_footprints_copy_both_ways_on_warp() {
        let dev = unsafe {
            crate::debug_first();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        let (w, h, pitch, off) = (20u32, 7u32, 84u32, 100u64);
        let src = buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, 4096, D3D12_RESOURCE_STATE_GENERIC_READ);
        let back = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 4096, D3D12_RESOURCE_STATE_COPY_DEST);
        let lin: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
        unsafe {
            let mut p = std::ptr::null_mut();
            src.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(lin.as_ptr(), p.cast::<u8>(), 4096);
            src.Unmap(0, None);
        }
        let td = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w as u64, Height: h, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let a: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None) }.unwrap();
        unsafe {
            // buffer (offset 100, pitch 84) -> texture -> buffer (offset 3000 + 4, pitch 92)
            l.CopyTextureRegion(&loc_sub(&tex, 0), 0, 0, 0, &loc_fp(&src, off, w, h, pitch), None);
            let b = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(&tex), Subresource: 0, StateBefore: D3D12_RESOURCE_STATE_COPY_DEST, StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE }) }, ..Default::default() };
            l.ResourceBarrier(&[b]);
            l.CopyTextureRegion(&loc_fp(&back, 3004, w, h, 92), 0, 0, 0, &loc_sub(&tex, 0), None);
            l.Close().unwrap();
            q.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&f, 1).unwrap();
            let t = std::time::Instant::now();
            while f.GetCompletedValue() < 1 {
                assert!(t.elapsed().as_secs() < 20);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(dev.GetDeviceRemovedReason().is_ok());
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let out = std::slice::from_raw_parts(p.cast::<u8>(), 4096);
            for y in 0..h as usize {
                let row = (w * 4) as usize;
                assert_eq!(out[3004 + y * 92..][..row], lin[off as usize + y * pitch as usize..][..row], "row {y}");
            }
            back.Unmap(0, None);
        }
    }
}
