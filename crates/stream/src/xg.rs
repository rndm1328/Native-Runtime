//! The console's texture-layout library (xg_xs.dll), answered from the same GFX10 rules
//! `layout` reads streamed textures with, so what the game computes and what stream converts
//! agree. exe: X-101 (the two imports), X-389..X-396 (their shapes, as lane X read them).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::layout::{self, Level, Shape};

type Hr = i32;
const S_OK: Hr = 0;
const E_INVALIDARG: Hr = 0x8007_0057u32 as i32;
const E_NOTIMPL: Hr = 0x8000_4001u32 as i32;

static SUGGESTED: host::Counter = host::Counter::new("xg: swizzle modes suggested (4KB_S: the game's streamed textures are all 4KB_S, inferred)");
static COMPUTERS: host::Counter = host::Counter::new("xg: texture computers made");
static NO_FORMAT: host::Counter = host::Counter::new("xg: texture computers made for a description without a format (laid out as one byte per element; the first logged)");
static NOT_READ: host::Counter = host::Counter::new("xg: texture computers refused (a description layout does not read)");
static LAYOUTS: host::Counter = host::Counter::new("xg: layouts filled (slot +0x10)");
static COPIES: host::Counter = host::Counter::new("xg: levels copied into the console layout (slot +0x40)");
static READS: host::Counter = host::Counter::new("xg: levels read back out of the console layout into rows (slot +0x48, X-598)");
static OFFSETS: host::Counter = host::Counter::new("xg: texel element offsets answered (slot +0x30)");
static OUTSIDE: host::Counter = host::Counter::new("xg: texel element offsets asked outside the texture (answered 0; the first logged)");
static TILINGS: host::Counter = host::Counter::new("xg: tilings answered (slot +0x50)");

/// The description XG takes: the 0x34 bytes of D3D12_RESOURCE_DESC (X-390).
unsafe fn desc(d: *const c_void) -> D3D12_RESOURCE_DESC {
    unsafe { std::ptr::read_unaligned(d.cast()) }
}

/// DXGI_FORMAT_R8_UNORM: one byte per element.
const ONE_BYTE: u32 = 61;

/// A description without a format (DXGI_FORMAT_UNKNOWN) is laid out as one byte per element.
/// The caller of this library need not look at the answer of `XGCreateTextureComputer` before
/// it calls the computer through its out pointer, so a description `layout` can give a shape
/// to gets a computer, not a refusal: with none made the call goes through whatever the out
/// pointer held. Counted and logged where the computer is made (`NO_FORMAT`).
fn shape(d: &D3D12_RESOURCE_DESC) -> Option<Shape> {
    let format = match d.Format.0 as u32 {
        0 => ONE_BYTE,
        f => f,
    };
    Shape::of(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, format, d.Layout.0 as u32, d.SampleDesc.Count)
}

/// exe: X-389. `HRESULT (desc being built, 0, u32* Layout)`: called only when the texture's
/// header leaves the mode to XG; XG writes the final Layout itself. 4KB_S (0x105): the mode
/// every streamed texture of the game's is in.
pub extern "system" fn suggest_swizzle_mode(d: *const c_void, _flags: u32, out: *mut u32) -> Hr {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if SUGGESTED.hit() <= 4 && !d.is_null() {
        let d = unsafe { desc(d) };
        host::log!("xg: mode suggested for dim {} {}x{}x{} levels {} format {} flags {:#x}: 4KB_S", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0);
    }
    unsafe { *out = 0x105 };
    S_OK
}

#[repr(C)]
struct Computer {
    vtbl: *const [*const c_void; 16],
    refs: AtomicU32,
    shape: Shape,
    format: u32,
}

macro_rules! slot_stop {
    ($name:literal) => {{
        // Goes on as E_NOTIMPL (a slot of the interface no call of the game's has reached).
        extern "system" fn f() -> Hr {
            crate::stub_called($name);
            host::stop!($name, 0x8000_4001u32 as Hr)
        }
        f as *const c_void
    }};
}

struct VTable([*const c_void; 16]);
unsafe impl Sync for VTable {}
unsafe impl Send for VTable {}

// +0x00 AddRef, +0x08 Release, +0x10 GetResourceLayout, +0x30 GetTexelElementOffsetBytes,
// +0x40 and +0x48 subresource copies, +0x50 GetResourceTiling.
const SLOTS: [*const c_void; 16] = [
    add_ref as *const c_void,
    release as *const c_void,
    get_layout as *const c_void,
    size_bytes as *const c_void,
    base_alignment as *const c_void,
    mip_offset as *const c_void,
    element_offset as *const c_void,
    coordinate as *const c_void,
    copy_into as *const c_void,
    copy_level as *const c_void,
    tiling as *const c_void,
    view_descriptor as *const c_void,
    is_tiled as *const c_void,
    pattern_info as *const c_void,
    slot_stop!("xg: texture computer slot +0x70"),
    slot_stop!("xg: texture computer slot +0x78"),
];

/// The table through the call listener (`host::listen_table`).
fn vtbl() -> &'static VTable {
    static T: std::sync::OnceLock<VTable> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut u = SLOTS.map(|p| p as usize);
        host::listen_table("xg texture computer", &mut u);
        VTable(u.map(|p| p as *const c_void))
    })
}

/// exe: X-377, X-390. `HRESULT (desc, computer** out)`.
pub extern "system" fn create_texture_computer(d: *const c_void, out: *mut *mut c_void) -> Hr {
    if d.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let d = unsafe { desc(d) };
    let shape = match shape(&d) {
        Some(s) => s,
        None => {
            NOT_READ.hit();
            host::log!("xg: computer for dim {} {}x{}x{} levels {} format {} layout {:#x} samples {}: not read", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0, d.SampleDesc.Count);
            // Goes on answering as the linear layout of the same texture (its sizes and offsets
            // are wrong for the console's mode, so its bytes show wrong): named in the ledger.
            let linear = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT(0x100), SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..d };
            let Some(s) = host::stop!("xg: a texture computer for a description whose layout is not read", shape(&linear)) else {
                return E_INVALIDARG;
            };
            s
        }
    };
    if d.Format.0 == 0 && NO_FORMAT.hit() == 1 {
        host::log!("xg: computer for dim {} {}x{}x{} levels {} layout {:#x} without a format: laid out as one byte per element", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Layout.0);
    }
    COMPUTERS.hit();
    let c = Box::new(Computer { vtbl: &vtbl().0, refs: AtomicU32::new(1), shape, format: d.Format.0 as u32 });
    unsafe { *out = Box::into_raw(c).cast() };
    S_OK
}

unsafe fn this<'a>(p: *mut c_void) -> &'a Computer {
    unsafe { &*p.cast::<Computer>() }
}

extern "system" fn add_ref(p: *mut c_void) -> u32 {
    unsafe { this(p) }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release(p: *mut c_void) -> u32 {
    let left = unsafe { this(p) }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: made by `Box::into_raw` in create_texture_computer; the last reference is gone.
        drop(unsafe { Box::from_raw(p.cast::<Computer>()) });
    }
    left
}

/// +0x18 (GetResourceSizeBytes): the texture's bytes in the console layout.
extern "system" fn size_bytes(p: *mut c_void) -> u64 {
    let s = &unsafe { this(p) }.shape;
    (s.slice * s.arrays as usize) as u64
}

/// +0x20 (GetResourceBaseAlignmentBytes): a block's bytes (linear's 256-byte line).
extern "system" fn base_alignment(p: *mut c_void) -> u64 {
    unsafe { this(p) }.shape.pattern.block_bytes() as u64
}

/// +0x28 (GetMipLevelOffsetBytes(plane, level)): the level's byte offset
/// (`Shape::mip_offset`); 0 for a plane or level the texture does not have.
extern "system" fn mip_offset(p: *mut c_void, plane: u32, mip: u32) -> u64 {
    let s = &unsafe { this(p) }.shape;
    if plane != 0 || mip >= s.mips {
        return 0;
    }
    s.mip_offset(mip) as u64
}

/// +0x38 (GetTexelCoordinate(offset, plane, level, x, y, z or slice, sample out)): the element
/// whose bytes start at `offset`; E_INVALIDARG for one inside the texture that starts none, or
/// outside it.
extern "system" fn coordinate(p: *mut c_void, off: u64, plane: *mut u32, mip: *mut u32, x: *mut u64, y: *mut u32, z: *mut u32, sample: *mut u32) -> Hr {
    let s = &unsafe { this(p) }.shape;
    let Some((m, cx, cy, cz)) = usize::try_from(off).ok().and_then(|o| s.coordinate(o)) else { return E_INVALIDARG };
    // SAFETY: each out pointer is the caller's or null.
    unsafe {
        for (out, v) in [(plane, 0u32), (mip, m), (y, cy as u32), (z, cz as u32), (sample, 0)] {
            if !out.is_null() {
                *out = v;
            }
        }
        if !x.is_null() {
            *x = cx as u64;
        }
    }
    S_OK
}

static VIEW_DESCRIPTORS: host::Counter = host::Counter::new("xg: texture view descriptors asked of a computer (+0x58: not made here, E_NOTIMPL)");

/// +0x58 (GetTextureViewDescriptor(plane, 8 dwords out)): the console's view descriptor of the
/// texture. Not needed yet (no run has asked; views go through gfx's descriptors): zeros and
/// E_NOTIMPL, counted and the first logged.
extern "system" fn view_descriptor(p: *mut c_void, plane: u32, out: *mut [u32; 8]) -> Hr {
    let c = unsafe { this(p) };
    if VIEW_DESCRIPTORS.hit() == 1 {
        host::log!("xg: a view descriptor of plane {plane} asked of a computer (format {}, {} levels x {} slices): not made", c.format, c.shape.mips, c.shape.arrays);
    }
    if !out.is_null() {
        unsafe { *out = [0; 8] };
    }
    E_NOTIMPL
}

/// +0x60 (IsTiledResource): false; a description reaches the computer without XG's tiled flag.
extern "system" fn is_tiled(_p: *mut c_void) -> bool {
    false
}

/// +0x68 (GetSwizzlePatternInfo(plane, out)): the block's size in elements; equation index
/// sentinel 0xffffffff.
extern "system" fn pattern_info(p: *mut c_void, plane: u32, out: *mut [u32; 4]) -> Hr {
    if plane != 0 || out.is_null() {
        return E_INVALIDARG;
    }
    let (bw, bh, bd) = unsafe { this(p) }.shape.block();
    unsafe { *out = [u32::MAX, bw as u32, bh as u32, bd as u32] };
    S_OK
}

/// +0x30 (GetTexelElementOffsetBytes): (plane, level, x, y, z or slice, sample,
/// bit position out): the byte offset of element (x, y) of the level from the texture's base, in
/// the console layout; z is the depth of a volume, the slice of an array. Elements are blocks
/// for BC formats. The bit position is 0 (every format here is whole bytes an element). Outside
/// the texture: 0, as the old layer answered.
extern "system" fn element_offset(p: *mut c_void, plane: u32, mip: u32, x: u64, y: u32, z: u32, sample: u32, bit: *mut u32) -> u64 {
    let s = &unsafe { this(p) }.shape;
    if !bit.is_null() {
        unsafe { bit.write(0) };
    }
    let (x, y, z) = (x as usize, y as usize, z as usize);
    let at = s.levels.get(mip as usize).filter(|l| plane == 0 && sample == 0 && x < l.w && y < l.h.max(1) && z < if l.d > 1 { l.d } else { s.arrays as usize }).map(|l| {
        // A volume's z is in the level (its planes); an array's the slice.
        let (slice, z) = if l.d > 1 || l.zplane > 0 { (0, z) } else { (z, 0) };
        (slice * s.slice + l.start + Level { slice, ..l.clone() }.offset(s.pattern, x, y, z)) as u64
    });
    match at {
        Some(at) => {
            OFFSETS.hit();
            at
        }
        None => {
            if OUTSIDE.hit() == 1 {
                host::log!("xg: offset of element ({x}, {y}, {z}) sample {sample} plane {plane} level {mip} of a texture of {} levels x {} slices: outside", s.mips, s.arrays);
            }
            0
        }
    }
}

/// The layout struct's places (X-378, X-393): planes from +0x18, 0x6c8 apart; a plane is a
/// 0x38-byte header (+0x10: the slice stride) and 15 level entries of 0x70 (+0x00 size, +0x08
/// offset in the slice, +0x10 2D slice size, +0x1c row pitch).
const PLANE: usize = 0x18;
const PLANE_BYTES: usize = 0x6c8;
const LEVEL: usize = 0x38;
const LEVEL_BYTES: usize = 0x70;

/// Fills plane 0 of the layout (the game reads no other field; the rest is zero).
extern "system" fn get_layout(p: *mut c_void, out: *mut u8) -> Hr {
    let c = unsafe { this(p) };
    LAYOUTS.hit();
    let s = &c.shape;
    unsafe {
        std::ptr::write_bytes(out, 0, PLANE + PLANE_BYTES);
        let plane = out.add(PLANE);
        plane.add(0x10).cast::<u64>().write_unaligned(s.slice as u64);
        for (i, l) in s.levels.iter().enumerate().take(15) {
            let e = plane.add(LEVEL + i * LEVEL_BYTES);
            e.cast::<u64>().write_unaligned(l.len as u64);
            e.add(0x08).cast::<u64>().write_unaligned(l.start as u64);
            e.add(0x10).cast::<u64>().write_unaligned(l.len as u64);
            e.add(0x1c).cast::<u32>().write_unaligned(s.row_pitch(i as u32) as u32);
        }
    }
    S_OK
}

/// A subresource's level, slice and the level span's offset from the texture's base.
fn place(s: &Shape, sub: u32) -> Option<(usize, usize)> {
    let (slice, level) = (sub / s.mips, sub % s.mips);
    (slice < s.arrays).then(|| (sub as usize, slice as usize * s.slice + s.levels[level as usize].start))
}

/// Subresource `sub`'s level, as a copy that knows its slice (`Level::slice`).
fn level_of(s: &Shape, sub: usize) -> Level {
    let (slice, level) = (sub / s.mips as usize, sub % s.mips as usize);
    Level { slice, ..s.levels[level].clone() }
}

/// Writes linear `src` (`pitch` bytes a row of elements, `plane` bytes a plane of a volume)
/// as level `level` at `dst`, the start of that level's span.
fn write(s: &Shape, sub: usize, dst: *mut u8, src: *const u8, pitch: usize, plane: usize) {
    let l = &level_of(s, sub);
    let src = unsafe { std::slice::from_raw_parts(src, (l.d - 1) * plane + (l.h.max(1) - 1) * pitch + l.w * s.pattern.bpe) };
    let dst = unsafe { std::slice::from_raw_parts_mut(dst, l.len) };
    layout::tile_level(s.pattern, l, src, pitch, plane, dst);
    COPIES.hit();
}

/// +0x40 (X-391): (texture base, plane 0, subresource, linear source, row pitch, slice pitch):
/// the subresource written into its place in the whole texture. The row pitch is the bytes
/// of a row of elements (block rows for BC: inferred from the game's x4).
extern "system" fn copy_into(p: *mut c_void, base: *mut u8, plane: u32, sub: u32, src: *const u8, row_pitch: u32, slice_pitch: u32) -> Hr {
    let c = unsafe { this(p) };
    let Some((level, off)) = place(&c.shape, sub).filter(|_| plane == 0) else {
        host::log!("xg: copy of plane {plane} subresource {sub} into a texture of {} levels x {} slices", c.shape.mips, c.shape.arrays);
        return host::stop!("xg: a copy into a plane or subresource the texture does not have", E_INVALIDARG);
    };
    // ponytail: the console bytes are still written into the game's memory, since a texture
    // whose view comes later, or a processor map of it, converts from them; drop the write once
    // every conversion of a written texture takes rows, or lane X shows nothing reads them.
    write(&c.shape, level, unsafe { base.add(off) }, src, row_pitch as usize, slice_pitch as usize);
    // SAFETY: the game's source holds the level at its pitches for the call.
    unsafe { crate::wire::xg_rows(base as u64, sub, src, row_pitch as usize, slice_pitch as usize) };
    S_OK
}

/// +0x48 (CopyFromSubresource): (linear destination, plane 0,
/// subresource, sample (a 32-bit UINT32: the slot's upper half is not the game's; 0, single
/// sample),
/// the texture's console bytes, row pitch, slice pitch): the level read out of its place in the
/// texture as rows at those pitches. The game reads them on the processor (and copies them on
/// into its own buffer). The source is the texture's base, as +0x40's destination is
/// (inferred from +0x40 and XG's pair of copies).
extern "system" fn copy_level(p: *mut c_void, dst: *mut u8, plane: u32, sub: u32, sample: u32, src: *const u8, row_pitch: u32, slice_pitch: u32) -> Hr {
    let c = unsafe { this(p) };
    let Some((level, off)) = place(&c.shape, sub).filter(|_| plane == 0) else {
        host::log!("xg: read of plane {plane} subresource {sub} from a texture of {} levels x {} slices", c.shape.mips, c.shape.arrays);
        return host::stop!("xg: a read of a plane or subresource the texture does not have", E_INVALIDARG);
    };
    if sample != 0 {
        host::log!("xg: read of subresource {sub} sample {sample}");
        return host::stop!("xg: a read of one sample of a multisampled texture (not read yet)", E_NOTIMPL);
    }
    let s = &c.shape;
    let l = &level_of(s, level);
    let (pitch, plane) = (row_pitch as usize, slice_pitch as usize);
    // SAFETY: the game's texture bytes hold the level at its place; its buffer holds every row
    // at the pitches it passes.
    let (from, to) = unsafe {
        (
            std::slice::from_raw_parts(src.add(off), l.len),
            std::slice::from_raw_parts_mut(dst, (l.d - 1) * plane + (l.h.max(1) - 1) * pitch + l.w * s.pattern.bpe),
        )
    };
    layout::detile_level(s.pattern, l, from, to, pitch, plane);
    READS.hit();
    S_OK
}

/// +0x50 (X-392): GetResourceTiling's shape, in 64 KiB tiles: the tail block is the packed
/// levels, the others one entry each. A texture whose blocks are not 64 KiB has no tiling.
extern "system" fn tiling(p: *mut c_void, total: *mut u32, packed: *mut D3D12_PACKED_MIP_INFO, tile: *mut D3D12_TILE_SHAPE, count: *mut u32, first: u32, out: *mut D3D12_SUBRESOURCE_TILING) -> Hr {
    let c = unsafe { this(p) };
    let s = &c.shape;
    let pat = s.pattern;
    if pat.block_bytes() != 64 << 10 {
        host::log!("xg: tiling asked of a texture with {}-byte blocks", pat.block_bytes());
        return host::stop!("xg: a tiling of a texture whose blocks are not 64 KiB", E_INVALIDARG);
    }
    TILINGS.hit();
    let tiles = |bytes: usize| (bytes >> 16) as u32;
    let standard = s.levels.iter().filter(|l| l.tail.is_none()).count();
    let in_tail = s.levels.len() - standard;
    let k = if s.bc { 4 } else { 1 };
    unsafe {
        if !total.is_null() {
            *total = tiles(s.slice) * s.arrays;
        }
        if !packed.is_null() {
            *packed = D3D12_PACKED_MIP_INFO { NumStandardMips: standard as u8, NumPackedMips: in_tail as u8, NumTilesForPackedMips: u32::from(in_tail > 0), StartTileIndexInOverallResource: 0 };
        }
        if !tile.is_null() {
            *tile = D3D12_TILE_SHAPE { WidthInTexels: (pat.bw * k) as u32, HeightInTexels: (pat.bh * k) as u32, DepthInTexels: 1 };
        }
        if !count.is_null() && !out.is_null() {
            let want = (*count).min(s.mips * s.arrays - first.min(s.mips * s.arrays));
            for j in 0..want {
                let sub = first + j;
                let (level, off) = place(s, sub).unwrap();
                let l = &level_of(s, level);
                *out.add(j as usize) = if l.tail.is_some() {
                    D3D12_SUBRESOURCE_TILING { WidthInTiles: 0, HeightInTiles: 0, DepthInTiles: 0, StartTileIndexInOverallResource: u32::MAX }
                } else {
                    D3D12_SUBRESOURCE_TILING { WidthInTiles: l.w.div_ceil(pat.bw) as u32, HeightInTiles: l.h.div_ceil(pat.bh) as u16, DepthInTiles: 1, StartTileIndexInOverallResource: tiles(off) }
                };
            }
            *count = want;
        }
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn bc1(w: u64, h: u32, mips: u16, layout: i32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(layout),
            ..Default::default()
        }
    }

    unsafe fn slot<F>(c: *mut c_void, at: usize) -> F {
        unsafe { std::mem::transmute_copy(&(*(*c.cast::<*const [*const c_void; 16]>()))[at / 8]) }
    }

    /// As the game uses it: the layout's level offsets and sizes are the chain stream reads
    /// streamed bytes with; a level copied in with +0x40 at its offset reads back through
    /// `layout` as the same linear rows; +0x48 reads a level back out as those rows.
    #[test]
    fn the_computer_agrees_with_the_streamed_layout() {
        let mut mode = 0u32;
        let d = bc1(256, 256, 9, 0);
        assert_eq!(suggest_swizzle_mode((&d as *const D3D12_RESOURCE_DESC).cast(), 0, &mut mode), S_OK);
        assert_eq!(mode, 0x105);
        let d = bc1(256, 256, 9, mode as i32);
        let mut c = std::ptr::null_mut();
        assert_eq!(create_texture_computer((&d as *const D3D12_RESOURCE_DESC).cast(), &mut c), S_OK);
        let mut lay = vec![0u8; PLANE + PLANE_BYTES];
        unsafe {
            let get: extern "system" fn(*mut c_void, *mut u8) -> Hr = slot(c, 0x10);
            assert_eq!(get(c, lay.as_mut_ptr()), S_OK);
        }
        let at = |o: usize| u64::from_le_bytes(lay[o..o + 8].try_into().unwrap());
        let level = |i: usize, f: usize| PLANE + LEVEL + i * LEVEL_BYTES + f;
        let (levels, slice) = layout::chain(layout::console(5, 8).unwrap(), 64, 64, false, 9).unwrap();
        assert_eq!(at(PLANE + 0x10), slice as u64);
        for (i, l) in levels.iter().enumerate() {
            assert_eq!((at(level(i, 0)), at(level(i, 8))), (l.len as u64, l.start as u64), "level {i}");
        }
        // Level 0 is 64 x 64 elements in 32-element-wide blocks: a 256-byte pitch.
        assert_eq!(u32::from_le_bytes(lay[level(0, 0x1c)..][..4].try_into().unwrap()), 64 * 8);

        let mut tex = vec![0u8; slice];
        let mut seed = 7u32;
        let lin: Vec<Vec<u8>> = levels
            .iter()
            .map(|l| {
                (0..l.w * l.h * 8)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 24) as u8
                    })
                    .collect()
            })
            .collect();
        unsafe {
            let copy: extern "system" fn(*mut c_void, *mut u8, u32, u32, *const u8, u32, u32) -> Hr = slot(c, 0x40);
            for (i, l) in levels.iter().enumerate() {
                assert_eq!(copy(c, tex.as_mut_ptr(), 0, i as u32, lin[i].as_ptr(), (l.w * 8) as u32, 0), S_OK);
            }
        }
        let p = layout::console(5, 8).unwrap();
        for (i, l) in levels.iter().enumerate() {
            let mut back = vec![0u8; l.w * l.h * 8];
            layout::detile_level(p, l, &tex[l.start..l.start + l.len], &mut back, l.w * 8, 0);
            assert!(back == lin[i], "level {i} round trip");
        }
        // +0x48: each level read back out of the texture as rows, at a wider pitch than its own.
        for (i, l) in levels.iter().enumerate() {
            let pitch = l.w * 8 + 16;
            let mut rows = vec![0xeeu8; (l.h - 1) * pitch + l.w * 8];
            unsafe {
                let read: extern "system" fn(*mut c_void, *mut u8, u32, u32, usize, *const u8, u32, u32) -> Hr = slot(c, 0x48);
                assert_eq!(read(c, rows.as_mut_ptr(), 0, i as u32, 0, tex.as_ptr(), pitch as u32, 0), S_OK);
            }
            for y in 0..l.h {
                assert!(rows[y * pitch..][..l.w * 8] == lin[i][y * l.w * 8..][..l.w * 8], "level {i} row {y} read back");
            }
        }
        unsafe {
            let rel: extern "system" fn(*mut c_void) -> u32 = slot(c, 0x08);
            rel(c);
        }
    }

    /// +0x00 and +0x30: a second reference keeps the computer past one release; element offsets
    /// are where +0x40 put each element (the level's start, its slice, the pattern), 0 outside.
    #[test]
    fn references_and_element_offsets() {
        let d = D3D12_RESOURCE_DESC { DepthOrArraySize: 3, ..bc1(256, 256, 9, 0x105) };
        let mut c = std::ptr::null_mut();
        assert_eq!(create_texture_computer((&d as *const D3D12_RESOURCE_DESC).cast(), &mut c), S_OK);
        let s = shape(&d).unwrap();
        type Offset = extern "system" fn(*mut c_void, u32, u32, u64, u32, u32, u32, *mut u32) -> u64;
        let (add, rel, off): (extern "system" fn(*mut c_void) -> u32, extern "system" fn(*mut c_void) -> u32, Offset) = unsafe { (slot(c, 0x00), slot(c, 0x08), slot(c, 0x30)) };
        assert_eq!(add(c), 2);
        assert_eq!(rel(c), 1);
        // Mark every element of every level and slice with its own index, written through +0x40,
        // and find each again at the offset +0x30 gives.
        let mut tex = vec![0u8; s.slice * 3];
        let copy: extern "system" fn(*mut c_void, *mut u8, u32, u32, *const u8, u32, u32) -> Hr = unsafe { slot(c, 0x40) };
        for z in 0..3u32 {
            for (i, l) in s.levels.iter().enumerate() {
                let lin: Vec<u8> = (0..l.w * l.h).flat_map(|e| ((e as u64) << 16 | (z as u64) << 8 | i as u64).to_le_bytes()).collect();
                assert_eq!(copy(c, tex.as_mut_ptr(), 0, z * s.mips + i as u32, lin.as_ptr(), (l.w * 8) as u32, 0), S_OK);
            }
        }
        let mut bit = 7;
        for z in 0..3u32 {
            for (i, l) in s.levels.iter().enumerate() {
                for (x, y) in [(0, 0), (l.w - 1, 0), (0, l.h - 1), (l.w - 1, l.h - 1), (l.w / 2, l.h / 3)] {
                    let at = off(c, 0, i as u32, x as u64, y as u32, z, 0, &mut bit) as usize;
                    let want = ((y * l.w + x) as u64) << 16 | (z as u64) << 8 | i as u64;
                    assert_eq!(u64::from_le_bytes(tex[at..at + 8].try_into().unwrap()), want, "level {i} slice {z} element ({x}, {y})");
                    assert_eq!(bit, 0);
                }
            }
        }
        let l0 = &s.levels[0];
        assert_eq!(off(c, 0, 0, l0.w as u64, 0, 0, 0, std::ptr::null_mut()), 0, "past the level's width");
        assert_eq!(off(c, 0, 0, 0, 0, 3, 0, std::ptr::null_mut()), 0, "past the last slice");
        assert_eq!(off(c, 0, 9, 0, 0, 0, 0, std::ptr::null_mut()), 0, "past the last level");
        assert_eq!(off(c, 1, 0, 0, 0, 0, 0, std::ptr::null_mut()), 0, "a plane it does not have");
        assert_eq!(rel(c), 0);
    }

    /// A description without a format still gets a computer (one byte per element), and the
    /// computer answers its layout and its 64 KiB tiling: a 1x1 one-dimensional texture is one
    /// packed tail.
    #[test]
    fn a_description_without_a_format_still_gets_a_computer() {
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            Width: 1,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(0x10a),
            ..Default::default()
        };
        let mut c = std::ptr::null_mut();
        assert_eq!(create_texture_computer((&d as *const D3D12_RESOURCE_DESC).cast(), &mut c), S_OK);
        assert!(!c.is_null());
        let (mut total, mut packed, mut tile, mut count) = (0u32, D3D12_PACKED_MIP_INFO::default(), D3D12_TILE_SHAPE::default(), 1u32);
        let mut subs = [D3D12_SUBRESOURCE_TILING::default(); 1];
        unsafe {
            let f: extern "system" fn(*mut c_void, *mut u32, *mut D3D12_PACKED_MIP_INFO, *mut D3D12_TILE_SHAPE, *mut u32, u32, *mut D3D12_SUBRESOURCE_TILING) -> Hr = slot(c, 0x50);
            assert_eq!(f(c, &mut total, &mut packed, &mut tile, &mut count, 0, subs.as_mut_ptr()), S_OK);
        }
        assert!(total >= 1, "{total} tiles");
        unsafe {
            let rel: extern "system" fn(*mut c_void) -> u32 = slot(c, 0x08);
            assert_eq!(rel(c), 0);
        }
    }

    /// +0x50 on a 64 KiB texture (the game's tiled textures are 0x10a, X-348): one entry per
    /// level outside the tail, tile starts from the level offsets, the tail as the packed
    /// levels at tile 0.
    #[test]
    fn a_64k_tiling() {
        let d = bc1(2048, 2048, 12, 0x10a);
        let mut c = std::ptr::null_mut();
        assert_eq!(create_texture_computer((&d as *const D3D12_RESOURCE_DESC).cast(), &mut c), S_OK);
        let s = shape(&d).unwrap();
        let (mut total, mut packed, mut tile, mut count) = (0u32, D3D12_PACKED_MIP_INFO::default(), D3D12_TILE_SHAPE::default(), 16u32);
        let mut subs = [D3D12_SUBRESOURCE_TILING::default(); 16];
        unsafe {
            let f: extern "system" fn(*mut c_void, *mut u32, *mut D3D12_PACKED_MIP_INFO, *mut D3D12_TILE_SHAPE, *mut u32, u32, *mut D3D12_SUBRESOURCE_TILING) -> Hr = slot(c, 0x50);
            assert_eq!(f(c, &mut total, &mut packed, &mut tile, &mut count, 0, subs.as_mut_ptr()), S_OK);
        }
        assert_eq!(total as usize, s.slice >> 16);
        // 64 KiB of 8-byte elements: 128 x 64 elements, 512 x 256 texels.
        assert_eq!((tile.WidthInTexels, tile.HeightInTexels), (512, 256));
        assert_eq!(count, 12);
        assert_eq!(packed.NumStandardMips as usize + packed.NumPackedMips as usize, 12);
        assert_eq!((subs[0].WidthInTiles, subs[0].HeightInTiles, subs[0].StartTileIndexInOverallResource as usize), (4, 8, s.levels[0].start >> 16));
        assert_eq!(subs[11].StartTileIndexInOverallResource, u32::MAX);
        unsafe {
            let rel: extern "system" fn(*mut c_void) -> u32 = slot(c, 0x08);
            rel(c);
        }
    }
}
