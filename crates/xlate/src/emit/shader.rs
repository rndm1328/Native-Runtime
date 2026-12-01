//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) pass bits.
/// (After VIctory 4243a96a.)
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// Dwords of the [`SLOT_STRIDES`] buffer's strides: heap indices are
/// clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Where the [`SLOT_STRIDES`] buffer's second table begins (bytes): two
/// dwords per view heap slot, the title address of the buffer view (or
/// ray-tracing structure) there, low 32 bits first; 0 for anything else.
/// Read by a program that takes the address out of a descriptor it picks
/// at a computed index and walks the memory behind it.
pub const VIEW_ADDRESSES: u32 = SLOT_STRIDES_COUNT * 4;
/// Bytes of the whole [`SLOT_STRIDES`] buffer (without the remap table).
pub const SLOT_STRIDES_BYTES: u32 = VIEW_ADDRESSES + SLOT_STRIDES_COUNT * 8;
/// `VICTORY_SLOT_REMAP=1` ([`slot_remap`]): after the view addresses in the
/// [`SLOT_STRIDES`] buffer, one dword per shader view index (the title's slot as shaders
/// compute it, then our dynamic slots after the title heap's count): the host view-heap slot
/// that index reads, the null slot where none is mapped. The buffer is
/// [`SLOT_REMAP_BYTES`] long then (layout agreed with the picture lane).
pub const SLOT_REMAP: u32 = SLOT_STRIDES_BYTES;
/// The [`SLOT_STRIDES`] buffer's length with [`SLOT_REMAP`].
pub const SLOT_REMAP_BYTES: u32 = SLOT_REMAP + SLOT_STRIDES_COUNT * 4;
/// With [`slot_remap`] and raw twins ([`set_raw_views`], which must then be
/// [`SLOT_STRIDES_COUNT`]): the raw twin of view index `i` is index `SLOT_STRIDES_COUNT + i`,
/// remapped like any view by a second run of [`SLOT_STRIDES_COUNT`] dwords right after the
/// first (the host slot of index `i`'s raw view, the null slot where none). The buffer is
/// this long then. Without it the twins of a heap of 1,245,184 title slots would lie past any
/// host heap.
pub const SLOT_REMAP_TWIN_BYTES: u32 = SLOT_REMAP_BYTES + SLOT_STRIDES_COUNT * 4;

#[cfg(test)]
thread_local! {
    /// Tests: [`remainders`] on for this thread's translations (off otherwise: the test hosts
    /// bind root views by place).
    pub(super) static TEST_REMAINDERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`slot_remap`] on for this thread's translations, whatever the switch says.
    pub(super) static TEST_SLOT_REMAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`count_unmade`] on for this thread's translations.
    pub(super) static TEST_COUNT_UNMADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`bvh_census`] on for this thread's translations.
    pub(super) static TEST_BVH_CENSUS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`page_marks_root`] on for this thread's translations.
    pub(super) static TEST_PAGE_MARKS_ROOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`read_marks`] on for this thread's translations.
    pub(super) static TEST_READ_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: [`ray_log`] on, and for every program, for this thread's translations.
    pub(super) static TEST_RAY_LOG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_SLOT_REMAP=1` (off by default): a view picked from the heap by index reads the
/// host slot the [`SLOT_REMAP`] table gives for that index, instead of the index clamped to
/// the host heap's null slot, so title slots past NVIDIA's 1,000,000 views reach their views.
/// Samplers are not remapped; raw twins of buffer views are, through the table's second run
/// ([`SLOT_REMAP_TWIN_BYTES`]); strides and view addresses are still read at the shader's own index. Part of
/// the translation: the shader cache keys on it when set.
pub fn slot_remap() -> bool {
    #[cfg(test)]
    if TEST_SLOT_REMAP.get() {
        return true;
    }
    match SLOT_REMAP_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOT_REMAP").is_some_and(|v| v == "1"))
}

/// [`slot_remap`] as set in code (0: the switch's, 1 off, 2 on).
static SLOT_REMAP_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// [`constants_raw`] as set in code (0: the switch's, 1 off, 2 on).
static CONSTANTS_RAW_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`slot_remap`] for every translation from now on, whatever the switch says (a cache's
/// marker, `crate::cache`).
pub fn set_slot_remap(on: bool) {
    SLOT_REMAP_SET.store(1 + u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// Sets [`constants_raw`] for every translation from now on, whatever the switch says.
pub fn set_constants_raw(on: bool) {
    CONSTANTS_RAW_SET.store(1 + u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// [`fp16_rtz`] as set in code (0: the switch's, 1 off, 2 on).
static FP16_RTZ_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    /// Tests: [`fp16_rtz`] on for this thread's translations.
    pub(super) static TEST_FP16_RTZ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_FP16_RTZ=1` (off by default: a host that does not set [`USER_FP16_TARGETS`] refuses
/// the word): a pixel program's colour exports to a target the console exports as FP16_ABGR
/// (the driver's per-format export variant, X-680) are rounded toward zero to 16-bit floats, as
/// the console's `v_cvt_pkrtz_f16_f32` does; the host's own rounding (to nearest even) then has
/// nothing to round. Each channel: NaN and infinity as they are, a finite value past 65,504 the
/// largest 16-bit float of its sign, smaller ones truncated to the 16-bit floats' steps (their
/// denormals kept, `float_mode` 192). Exact for a blended target too: the console blends the
/// truncated value. Part of the translation: the cache's marker carries it (`fp16_rtz`).
pub fn fp16_rtz() -> bool {
    #[cfg(test)]
    if TEST_FP16_RTZ.get() {
        return true;
    }
    match FP16_RTZ_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FP16_RTZ").is_ok_and(|v| v.trim() == "1"))
}

/// Sets [`fp16_rtz`] for every translation from now on, whatever the switch says.
pub fn set_fp16_rtz(on: bool) {
    FP16_RTZ_SET.store(1 + u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_COUNT_UNMADE=1` with [`slot_remap`] (off by default; a counting run: one atomic add
/// per view picked from the heap): every pick that reads nothing of the title's adds 1 to
/// dword 0 of the root UAV `u<SLOT_UNMADE>`, which the host binds at a dword of the program's
/// own (`victory-gpu` `unmade`): its [`SLOT_REMAP`] entry is the null slot (no host slot yet:
/// a live view not made, or nothing there; the table's last entry, which no index reaches
/// but past the title's and our dynamic slots, says which slot that is), or it carries
/// [`UNMADE_BIT`] (a host slot kept while the title slot is null). Counted only: what the pick
/// reads is unchanged (the bit is masked off). Part of the translation: the shader cache keys
/// on it when set. (guards lane, ZERO-AUDIT M1)
pub fn count_unmade() -> bool {
    #[cfg(test)]
    if TEST_COUNT_UNMADE.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| slot_remap() && std::env::var_os("VICTORY_COUNT_UNMADE").is_some_and(|v| v == "1"))
}

/// In a [`SLOT_REMAP`] entry, with [`count_unmade`] only: the host slot it names reads null
/// now (kept for the title slot while it is null). Host slots stay below 2^31.
pub const UNMADE_BIT: u32 = 1 << 31;

/// See [`count_unmade`].
pub const SLOT_UNMADE: u8 = 252;

/// `VICTORY_BVH_CENSUS=1` (off by default; a diag counting run, its timings void): every ray
/// node test adds 1 to one of the [`CENSUS_DWORDS`] dwords of the root UAV
/// `u<SLOT_BVH_CENSUS>` by what it found (`intersect.rs`, [`CENSUS_WHAT`]), which the host
/// binds at the program's own dwords (`victory-gpu` `census`). Counted only: what the test
/// returns is unchanged. Part of the translation: the shader cache keys on it when set. Ours.
pub fn bvh_census() -> bool {
    #[cfg(test)]
    if TEST_BVH_CENSUS.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_CENSUS").is_some_and(|v| v == "1"))
}

/// See [`bvh_census`].
pub const SLOT_BVH_CENSUS: u8 = 251;
/// Dwords of each program's census ([`bvh_census`]).
pub const CENSUS_DWORDS: u32 = 8;
/// What each census dword counts, by its index: node tests of a box node with a child entered;
/// of a box node the ray leaves with none (where a ray's walk down that branch ends); of a
/// triangle hit; of a triangle missed; of any node in a page of title memory with no copy (it
/// read zeros); of an instance or procedural node.
pub const CENSUS_WHAT: [&str; 7] =
    ["box entered", "box none", "triangle hit", "triangle missed", "no copy", "other kind", "walks at the loop cap"];
/// The census dword of traversal loops stopped by `VICTORY_RT_LOOP_CAP` (`super::rt_loop_cap`),
/// one a wave.
pub const CENSUS_LOOP_CAP: u32 = 6;

/// `VICTORY_RAY_LOG=1` (off by default; a diag run, its timings void): the ray node tests of the
/// program `VICTORY_RAY_CAPTURE_PROGRAM` names (a hash or its start; `3592426e3e9142d8` unset)
/// can write what they were given and what they returned to the root UAV `u<SLOT_RAY_LOG>`, for
/// a walk of the same rays on the processor (`bvh.rs`) against the memory lane's capture of the
/// arenas (`VICTORY_RAY_CAPTURE`). The host binds there a buffer whose [`RAY_LOG_HEADER`]
/// dwords say what to log: the most records it holds, the thread group (x, y, z) whose tests
/// are logged, then the count of records taken (added to by each test, so past the most held
/// it says how many there were); a buffer that holds none logs nothing (`victory-gpu`
/// `raylog`: the capture's bind gets one that holds records, every other bind one that holds
/// none). Each record is [`RAY_LOG_RECORD`] dwords: the thread's flat index in its group, the
/// test's byte offset in the title's program, its 12 operand dwords as given (node pointer,
/// with the 64-bit form's high dword, extent, origin, direction, inverse direction; the 32-bit
/// form's 11 and a 0), its 4 results, and 2 zeros. A thread's records are in the order it
/// made them. Logged only: what the test returns is unchanged. Part of the translation: the
/// shader cache keys on it when set. Ours.
pub fn ray_log() -> bool {
    #[cfg(test)]
    if TEST_RAY_LOG.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAY_LOG").is_some_and(|v| v == "1"))
}

/// The program [`ray_log`] logs: `VICTORY_RAY_CAPTURE_PROGRAM` lower-cased, or
/// `3592426e3e9142d8`.
pub fn ray_log_program() -> &'static str {
    static PROGRAM: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PROGRAM.get_or_init(|| {
        std::env::var("VICTORY_RAY_CAPTURE_PROGRAM")
            .map(|v| v.trim().to_ascii_lowercase())
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "3592426e3e9142d8".to_owned())
    })
}

/// See [`ray_log`].
pub const SLOT_RAY_LOG: u8 = 248;
/// Dwords before the records ([`ray_log`]): the most held, group x, y, z, the count taken,
/// three zeros.
pub const RAY_LOG_HEADER: u32 = 8;
/// Dwords of each record ([`ray_log`]).
pub const RAY_LOG_RECORD: u32 = 20;

// ported idea from Marvisak/VIctory cd94d3538 (GPL-3.0-or-later)
/// `VICTORY_PAGE_MARKS=1` (off by default): every store and atomic through a buffer view of a
/// table or the heap sets, in the root UAV `u<SLOT_PAGE_MARKS>` ([`PAGE_MARK_BYTES`]), the bit
/// of each 64 KiB title page ([`MEMORY_PAGES`]) its first and last byte lie in (the view's title
/// address from [`VIEW_ADDRESSES`] plus the access's byte), each only where still clear. Where
/// the page cannot be told (no address, a slot past the table, a typed view of no stride, an
/// address past the pages), bit 0 of the dword after the pages ("page" `MEMORY_PAGES`): the
/// host is not to trust the marks. The host compares only the marked pages of what shaders
/// were declared to write (`victory-gpu` `shadow.rs`). Part of the translation: the shader
/// cache keys on it when set; off, translations are as before. `VICTORY_PAGE_MARKS=check`
/// translates the same and the host still compares every piece, counting those that differ
/// with their bit clear.
pub fn page_marks() -> bool {
    #[cfg(test)]
    if TEST_PAGE_MARKS_ROOT.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_MARKS").is_some_and(|v| v == "1" || v == "check"))
}

/// See [`page_marks`]. A shader that marks every write through such views has it in its
/// written root UAVs too (`HostShader::written_root_uavs`); one where some write goes
/// unmarked has it in its root UAVs only.
/// (Not 251: the ray hit census has it, [`SLOT_BVH_CENSUS`].)
pub const SLOT_PAGE_MARKS: u8 = 250;
/// Bytes of the [`SLOT_PAGE_MARKS`] buffer: a bit per page, then the dword of the bit that
/// says the marks are not to be trusted.
pub const PAGE_MARK_BYTES: u32 = MEMORY_PAGES / 8 + 4;

/// `VICTORY_PAGE_MARKS_ROOT=1` with [`page_marks`] (off by default): stores and atomics through
/// the title's root UAVs mark their pages too, the title address of the view's byte 0 coming
/// from the host ([`USER_ROOT_MARK`]). A shader all of whose root-UAV stores are marked has
/// [`PAGE_MARKS_ROOT_FLAG`] in its written root UAVs, and the host may then compare only the
/// marked pages of its root views (memory lane, `draw.rs`). Part of the translation: the shader
/// cache keys on it when set. Ours (translator lane, page marks phase 2).
pub fn page_marks_root() -> bool {
    #[cfg(test)]
    if TEST_PAGE_MARKS_ROOT.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| page_marks() && std::env::var_os("VICTORY_PAGE_MARKS_ROOT").is_some_and(|v| v == "1"))
}

/// In a shader's written root UAVs ([`page_marks_root`]): every store and atomic through a root
/// UAV of the title's is marked. Not a slot: ours start at [`SLOT_READ_MARKS`], the title's are
/// its few root parameters (below it).
pub const PAGE_MARKS_ROOT_FLAG: u8 = 247;

// ported idea from Marvisak/VIctory 52d14b109 (GPL-3.0-or-later): shader read marks.
/// `VICTORY_READ_MARKS=1` (off by default): every image instruction that reads a texture view a
/// table or the heap gives sets the bit of that view's title heap index in the root UAV
/// `u<SLOT_READ_MARKS>` ([`READ_MARK_BITS`] bits, a dword per 32 slots), a load first and an
/// atomic or only where the bit is still clear: the heap slots shaders sample, for the
/// textures lane's card room (`victory-gpu` `resource::read_marks`, which binds, harvests and
/// clears the bitmap). Unordered texture views and samplers are not marked. Part of the
/// translation: the shader cache keys on it when set. Ours (translator lane).
pub fn read_marks() -> bool {
    #[cfg(test)]
    if TEST_READ_MARKS.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READ_MARKS").is_some_and(|v| v == "1"))
}

/// See [`read_marks`]. The lowest of our own root slots: a root UAV below it is the title's.
/// (Not 249: native ray tracing's table, `SLOT_RT_TABLE`.)
pub const SLOT_READ_MARKS: u8 = 246;
/// Heap slots [`read_marks`] can mark: an index at or past it marks nothing.
pub const READ_MARK_BITS: u32 = 1 << 21;

/// `RootType::Other` code of a user-data dword the host computes ([`page_marks_root`]): the low
/// 32 bits of the title address of byte 0 of the raw view the host binds for the root UAV of
/// root parameter `slot` (the root view's address less [`USER_VIEW_BIAS`]: the shader's bytes
/// through the view already hold the bias); [`USER_ROOT_MARK`] + 1: its bits from 32 up.
pub const USER_ROOT_MARK: u32 = 0x10a;

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet; with [`MEMORY_READ_ONLY`]: stores there are dropped) and the page's
///   byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   dword 0 of kind [`USER_MEMORY_BASE`]; dword 1 is the last copy number
///   prepared for the bind, and a greater number is taken as no copy
///   (DexNom/VIctory 921d8d3b); slot `base` itself reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// (lane G) The root UAV `u<MESH_TWIN_UAV>` in [`ROOT_CBV_SPACE`] a mesh program's compute
/// twin writes its outputs to ([`super::translate_mesh_as_compute`]): the two counts at byte 0,
/// output row k of vertex i as 16 bytes at `16 + (i * rows + k) * 16`, primitive i's three
/// indices at `16 + max_vertices * rows * 16 + 16 * i` and 1 at 12 bytes on where it is culled.
pub const MESH_TWIN_UAV: u8 = 245;

/// (lane G, with lane C's gfx 11fff0e) The remainder table: a root SRV `t<SLOT_REMAINDERS>` in
/// [`ROOT_CBV_SPACE`], one dword per host view-heap slot, the 0, 4, 8 or 12 bytes a raw view's
/// start lies below the title's address (the PC takes raw views only from a 16-byte line). Every
/// byte offset into a raw view made from a title descriptor adds it ([`Shader::raw_rem`]).
pub const SLOT_REMAINDERS: u8 = 244;

/// (lane G) The root UAV a thread stopped by its step budget counts itself in (dword 0), with
/// `VICTORY_STEP_BUDGET_COUNT=1` only ([`super::step_budget_count`]).
pub const SLOT_STEP_BUDGET: u8 = 243;

/// Whether raw views of title descriptors add their [`SLOT_REMAINDERS`] remainder: always,
/// but in this crate's unit tests where one asks for it.
pub fn remainders() -> bool {
    #[cfg(test)]
    return TEST_REMAINDERS.get();
    #[cfg(not(test))]
    true
}
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// In a directory entry's first dword: shaders do not store there by address
/// (a title buffer the structure builder has not been given to write).
pub const MEMORY_READ_ONLY: u32 = 1 << 31;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
// Native ray tracing (`super::native_rt`), ported from our own night base
// (batch-night): its registry and its counters.
/// The registry of native ray tracing (`super::native_rt`): the root SRV `t<SLOT_RT_TABLE>`
/// in [`ROOT_CBV_SPACE`], a raw buffer of a 16-byte header (`count`) and `count` 64-byte
/// entries sorted by their 40-bit key (dwords 0-1: the title address of a TLAS image), dword 2
/// the view-heap index of the host TLAS's acceleration-structure view
/// (`scratch/nativedxr/CONTRACT.md`). t249 here, not night's t251: on this base 251 is the
/// census ([`SLOT_BVH_CENSUS`]) and 250 the page marks ([`SLOT_PAGE_MARKS`]).
pub const SLOT_RT_TABLE: u8 = 249;
/// Dwords of the [`SLOT_FAULTS`] buffer for verify mode of native ray tracing: rays compared,
/// committed distances that differ, hit or miss that differ. After the buffer's three runs of
/// [`MEMORY_FAULTS`] dwords (the pages, who noted them, where); the host makes the buffer
/// [`RT_DWORDS`] dwords.
pub const RT_VERIFY_RAYS: u32 = 3 * MEMORY_FAULTS;
/// See [`RT_VERIFY_RAYS`].
pub const RT_VERIFY_T: u32 = RT_VERIFY_RAYS + 1;
/// See [`RT_VERIFY_RAYS`].
pub const RT_VERIFY_HIT: u32 = RT_VERIFY_RAYS + 2;
/// `VICTORY_NATIVE_RT_COUNT` ([`super::native_rt_count`]): node tests answered from the ray
/// query, after [`RT_VERIFY_HIT`].
pub const RT_COUNT_NATIVE: u32 = RT_VERIFY_RAYS + 3;
/// Node tests left to the console's test. See [`RT_COUNT_NATIVE`].
pub const RT_COUNT_CONSOLE: u32 = RT_VERIFY_RAYS + 4;
/// Traces started (`TraceRayInline`). See [`RT_COUNT_NATIVE`].
pub const RT_COUNT_TRACES: u32 = RT_VERIFY_RAYS + 5;
/// Verify mode by program (`VICTORY_NATIVE_RT=check`): for each of the first
/// [`RT_VERIFY_PROGRAMS`] programs checked ([`super::verified_programs`] names them in order),
/// [`RT_VERIFY_EACH`] dwords: rays compared; both hit, distances differ by at most 1 %; both
/// hit, more; both hit, the query's nearer; both miss, distances differ; a hit in the title's
/// walk only; a hit in the query only; rays with no image in the registry (not compared).
pub const RT_VERIFY_BY_PROGRAM: u32 = RT_VERIFY_RAYS + 8;
/// See [`RT_VERIFY_BY_PROGRAM`].
pub const RT_VERIFY_PROGRAMS: u32 = 64;
/// See [`RT_VERIFY_BY_PROGRAM`].
pub const RT_VERIFY_EACH: u32 = 8;
/// Lanes whose structure descriptor the redirect pointed at an image (second images), and
/// lanes it found none for. See [`RT_COUNT_NATIVE`].
pub const RT_COUNT_REDIRECTED: u32 = RT_VERIFY_RAYS + 6;
/// See [`RT_COUNT_REDIRECTED`].
pub const RT_COUNT_NOT_REDIRECTED: u32 = RT_VERIFY_RAYS + 7;
/// (translator lane) `VICTORY_RT_AFTERHIT=check` by program, after the verify counters:
/// [`super::RT_AFTERHIT_EACH`] dwords for each of [`super::afterhit_programs`].
pub const RT_AFTERHIT_BY_PROGRAM: u32 = RT_VERIFY_BY_PROGRAM + RT_VERIFY_PROGRAMS * RT_VERIFY_EACH;
/// With [`RT_COUNT_REDIRECTED`]: the last key (dwords 0-1, a 40-bit structure address) the
/// redirect found no image for.
pub const RT_REDIRECT_MISS: u32 = RT_AFTERHIT_BY_PROGRAM + super::RT_AFTERHIT_PROGRAMS * super::RT_AFTERHIT_EACH;
/// The [`SLOT_FAULTS`] buffer's dwords in all.
pub const RT_DWORDS: u32 = RT_REDIRECT_MISS + 2;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address in the root view of root parameter `slot`;
/// [`USER_ROOT_ADDRESS`] + 1: its bits from 32 up. Programs with a spilled
/// user-data table (the ray-tracing structure builder's) reach what their
/// root views name as title memory by address ([`SLOT_MEMORY`]): a root view
/// has no size, and the host's copy of what it names may end in the middle of
/// it (a structure of megabytes crosses the 4 MiB windows).
pub const USER_ROOT_ADDRESS: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]).
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;
// ported from myokex/victory 892d2598 (GPL-3.0-or-later), as our batch-night had it. Not 0x105:
// that is USER_ROOT_ADDRESS + 1, a root view's high dword, which the host
// then answered with 0 (`host_word` asks for the group base first), so every
// spilled program's root views lost their high dword (runs 82d-86d: the
// tracers walked 0x0b620000 for the builder's 0x100b620000, the house dark).
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x107;
/// `RootType::Other` code of a user-data dword the host sets at a draw: a
/// bit per colour target that the title made R9G9B9E5 (67) and the host
/// holds in its 16-bit float stand-in. Asked for by pixel programs only
/// with [`e5_export`] on.
pub const USER_E5_TARGETS: u32 = 0x108;
/// `RootType::Other` code of a user-data dword the host sets at a draw: the low 32 bits of the
/// draw's screen-door mask (the console's `PA_SC_AA_MASK`: 16 sample bits for each pixel of a
/// 2x2 quad, pixel (x & 1, y & 1) at bit 16 * ((y & 1) * 2 + (x & 1)); all ones: no fade);
/// [`USER_QUAD_MASK`] + 1: its bits from 32 up. Asked for by the quad-mask form of a pixel
/// program ([`quad_mask`]), which writes its pixel's 16 bits as `SV_Coverage`.
pub const USER_QUAD_MASK: u32 = 0x10c;
/// `RootType::Other` code of a user-data dword the host sets at a draw: a bit per colour target
/// (bit n: target n) that the console exports as FP16_ABGR, the driver's export variant for the
/// title's format of that target (X-680; the table is the driver's, not the host format's: an
/// R9G9B9E5 target held as 16-bit float is not one unless the console's is). 0: none. Asked for
/// by pixel programs with colour exports only with [`fp16_rtz`] on.
pub const USER_FP16_TARGETS: u32 = 0x10e;
/// `RootType::Other` code of the user-data dwords the host sets at a dispatch the title counts in
/// threads (the console's `DispatchX` with `USE_THREAD_DIMENSIONS`, 0x20, X-699): the metadata's
/// `dword` 0, 1, 2 say which of x, y, z, each the count of threads along it that run (u32::MAX:
/// all of every group). Asked for by the thread-count form of a compute program
/// ([`thread_count`]), whose threads past the counts are not launched.
pub const USER_DISPATCH_THREADS: u32 = 0x10f;
/// (lane G, with lane C's gfx) `RootType::Other` code of a user-data dword the host sets at a
/// bind, one for each title root view the program reads or writes (the metadata's `slot`: its
/// root parameter): the bytes from the view's bound address to the end of the memory behind it
/// (0: none; the host then binds the view at 16 zero bytes of its own). A load through the view
/// past them reads 0, a store or atomic is dropped ([`Shader::root_limit`]): no program reaches
/// memory a root view does not cover, whatever its data.
pub const USER_ROOT_LIMIT: u32 = 0x110;

thread_local! {
    static QUAD_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether pixel programs translated on this thread now take their quad-mask form
/// ([`USER_QUAD_MASK`]). A second form, not a switch on every program: a pixel program that
/// writes `SV_Coverage` loses early depth testing on the host, so only the title's faded draws
/// should pay for it (the host picks the form where the draw's mask is not all ones).
pub fn quad_mask() -> bool {
    QUAD_MASK.get()
}

thread_local! {
    static THREAD_COUNT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether compute programs translated on this thread now take their thread-count form
/// ([`USER_DISPATCH_THREADS`]): the console runs a dispatch counted in threads as whole groups
/// less the last group's threads past the counts, which it never launches. Those threads return
/// at entry, or, in a program whose group waits at barriers, stay for the barriers and do nothing
/// else (no memory, no part in ballots and wave reductions). A second form: the host picks it for
/// such a dispatch whose counts are not whole groups.
pub fn thread_count() -> bool {
    THREAD_COUNT.get()
}

/// `f` with [`thread_count`] on for this thread.
pub fn with_thread_count<T>(f: impl FnOnce() -> T) -> T {
    let was = THREAD_COUNT.replace(true);
    let r = f();
    THREAD_COUNT.set(was);
    r
}

/// `f` with [`quad_mask`] on for this thread.
pub fn with_quad_mask<T>(f: impl FnOnce() -> T) -> T {
    let was = QUAD_MASK.replace(true);
    let r = f();
    QUAD_MASK.set(was);
    r
}
// Host-computed codes that take two (lo, hi) must not meet another code.
const _: () = assert!(
    USER_GROUP_BASE != USER_ROOT_ADDRESS + 1
        && USER_DISPATCH_THREADS_X != USER_ROOT_ADDRESS + 1
        && USER_GROUP_BASE != USER_VIEW_ADDRESS + 1
        && USER_VIEW_BIAS != USER_VIEW_ADDRESS + 1
        && USER_GROUP_BASE != USER_DISPATCH_THREADS_X
        && USER_E5_TARGETS != USER_ROOT_ADDRESS + 1
        && USER_E5_TARGETS != USER_VIEW_ADDRESS + 1
        && USER_E5_TARGETS != USER_GROUP_BASE
        && USER_E5_TARGETS != USER_DISPATCH_THREADS_X
        && USER_E5_TARGETS != USER_VIEW_BIAS
        && USER_FP16_TARGETS != USER_QUAD_MASK + 1
        && USER_FP16_TARGETS != USER_ROOT_MARK + 1
        && USER_DISPATCH_THREADS != USER_QUAD_MASK + 1
        && USER_DISPATCH_THREADS != USER_ROOT_MARK + 1
);

thread_local! {
    /// For a test's thread alone: [`e5_export`].
    pub(crate) static E5_EXPORT_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_E5_EXPORT` (off by default): what a pixel program does with the
/// colour it exports to a target the title made R9G9B9E5 (67), which the
/// host holds as 16-bit float RGBA ([`USER_E5_TARGETS`] says which at each
/// draw). The console's target stores min(x, 65,408) for each of red, green
/// and blue, and 0 for NaN and anything below 0; the stand-in keeps
/// negatives and NaN, and turns more than 65,504 into infinity or 65,504.
/// - `paint` (1): a pixel whose red, green or blue the console would not
///   store as it is is exported in a colour of 4,096 that says why: green a
///   NaN, magenta an infinity, yellow a finite value over 65,408, blue one
///   below 0 (in that order when a pixel has several);
/// - `all` (2): every pixel exported to such a target is cyan (that the
///   path is taken at all);
/// - `clamp` (3): red, green and blue stored as the console's target would
///   (exact for a target that does not blend: a blend sums after the export).
/// [`e5_export`] as set in code (0: the switch's, else the mode + 1).
static E5_EXPORT_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`e5_export`]'s mode (0 off, 1 paint, 2 all, 3 clamp) for every translation from now on,
/// whatever the switch says (a cache's marker, `crate::cache`).
pub fn set_e5_export(mode: u8) {
    E5_EXPORT_SET.store(mode.min(3) + 1, std::sync::atomic::Ordering::Relaxed);
}

pub fn e5_export() -> u8 {
    #[cfg(test)]
    if let Some(mode) = E5_EXPORT_HERE.get() {
        return mode;
    }
    if let n @ 1.. = E5_EXPORT_SET.load(std::sync::atomic::Ordering::Relaxed) {
        return n - 1;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_E5_EXPORT").as_deref().map(str::trim) {
        Ok("paint") => 1,
        Ok("all") => 2,
        Ok("clamp") => 3,
        _ => 0,
    })
}

#[cfg(test)]
mod host_word_tests {
    use super::*;

    /// Every dword the host computes has a code of its own: the two-dword
    /// ones take theirs and the next.
    #[test]
    fn host_word_codes_are_apart() {
        let mut codes = vec![
            USER_MEMORY_BASE,
            USER_VIEW_ADDRESS,
            USER_VIEW_ADDRESS + 1,
            USER_VIEW_BIAS,
            USER_ROOT_ADDRESS,
            USER_ROOT_ADDRESS + 1,
            USER_DISPATCH_THREADS_X,
            USER_GROUP_BASE,
            USER_E5_TARGETS,
            USER_ROOT_MARK,
            USER_ROOT_MARK + 1,
            USER_QUAD_MASK,
            USER_QUAD_MASK + 1,
            USER_FP16_TARGETS,
            USER_DISPATCH_THREADS,
        ];
        let n = codes.len();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), n, "two host words share a code: {codes:x?}");
    }
}

/// A `HostShader::written_table_uavs` entry that stands for every table
/// entry: a store through a handle whose entry is not known.
pub const TABLE_UAVS_ALL: (u8, u32) = (u8::MAX, u32::MAX);

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// `[earlydepthstencil]`: the depth and stencil test (and write) before the pixel program.
    /// No feature bit of its own in SFI0.
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    /// Native 16-bit types (`half`, `i16`): DXIL metadata bits LowPrecisionPresent (5)
    /// and UseNativeLowPrecision (23), SFI0 bit 18 (`0x4_0000`).
    pub const NATIVE_16BIT_OPS: u64 = (1 << 5) | (1 << 23);
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
    /// Inline ray queries (DXR 1.1; native ray tracing, after our own night base).
    pub const RAYTRACING: u64 = 1 << 25;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where the host's raw twins of its buffer views start in its view heaps (0: there are none).
///
/// A buffer a shader picks from the heap by an index it computes is read as raw bytes whatever
/// view the title has there, and the index comes from data: a record of a mesh long gone, a list
/// entry nothing wrote. On AMD a raw load through a view that is not raw (typed, structured, a
/// constant buffer's) has no end: it reads whatever lies there, up to 4 GiB on, and loses the
/// device where nothing does; and a texture's descriptor read as a buffer's is a wild address.
/// So the host keeps, for slot `i`, a raw view of the same bytes at this place + `i` (a constant
/// buffer view of a constant buffer in a title slot, a null raw view of everything else), and
/// shaders translated while this is set read picked buffers there, and tables' buffers that they
/// read as raw bytes.
/// A power of two above every slot index.
static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static RAW_VIEWS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`RAW_VIEWS`].
pub fn set_raw_views(first: u32) {
    debug_assert!(first == 0 || first.is_power_of_two());
    RAW_VIEWS.store(first, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`constants_raw`].
    pub(crate) static CONSTANTS_RAW_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Renderer port 5 (`VICTORY_PORT_CBV=1`; off by default): constant buffers are read as raw
/// bytes, a table's through the raw twin of its slot ([`raw_views`]), a root one as a root SRV,
/// so the host can give the card the title's bytes where they are (16-byte aligned, which a
/// constant buffer view cannot take) instead of a copy made at every submission. The host's
/// views must follow: the twin of every constant buffer's slot a raw view of its bytes. Part of
/// the translation: the shader cache keys on the switch.
pub fn constants_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = CONSTANTS_RAW_HERE.get() {
        return on;
    }
    match CONSTANTS_RAW_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CBV").is_ok_and(|v| v.trim() == "1"))
}

/// See [`RAW_VIEWS`]: where shaders translated now read the buffers they pick (0: in place).
pub fn raw_views() -> u32 {
    #[cfg(test)]
    if let Some(first) = RAW_VIEWS_HERE.get() {
        return first;
    }
    RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// (lane G) A mesh shader made as its compute twin ([`super::translate_mesh_as_compute`]):
    /// its output ops store to the root UAV `u<MESH_TWIN_UAV>` instead.
    pub mesh_twin: bool,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Whether they are globally coherent (the structure builder's, with
    /// `VICTORY_BVH_ROOT_COHERENT`): set before any is made.
    pub root_uavs_coherent: bool,
    /// The thread's ray query (native ray tracing), allocated in the entry block.
    pub ray_query: Option<V>,
    /// Of those, the root parameters some op other than a load or a size
    /// query takes the handle of (stores, atomics): written.
    // ported from DexNom/VIctory bc3cd4b0 (GPL-3.0-or-later): `written_root_uavs`.
    pub written_root_uavs: Vec<u8>,
    /// Descriptor-table entries (root parameter, dword offset of the
    /// descriptor in the table) some op other than a load or a size query
    /// takes a handle of: written. [`TABLE_UAVS_ALL`] for a handle whose
    /// entry is not known (a heap, a choice): all of them.
    pub written_table_uavs: Vec<(u8, u32)>,
    /// The table entry of each heap handle made from a descriptor
    /// ([`TABLE_UAVS_ALL`] where not known).
    pub handle_entry: std::collections::HashMap<V, (u8, u32)>,
    /// (lane G) The remainder ([`SLOT_REMAINDERS`]) of each raw view handle made from a title
    /// descriptor, which [`Self::op`] adds to its raw accesses' byte offsets.
    pub raw_rem: std::collections::HashMap<V, V>,
    /// (lane G) The bytes behind each title root view handle ([`USER_ROOT_LIMIT`]): loads
    /// through it past them read 0 ([`Self::op`]), stores and atomics are guarded by the
    /// lowering ([`Self::in_limit`]).
    pub root_limit: std::collections::HashMap<V, V>,
    /// [`page_marks`]: the shader's own view heap index of each buffer view handle made from a
    /// descriptor; of those, the handles stores or atomics take, and the handles whose
    /// writes were marked.
    pub view_index: std::collections::HashMap<V, V>,
    pub view_written: std::collections::HashSet<V>,
    pub view_marked: std::collections::HashSet<V>,
    /// [`page_marks_root`]: the root-UAV handle the last mark was made for, and whether a store
    /// or atomic through a root UAV of the title's came without its mark just before it.
    pub root_marked_last: Option<V>,
    pub root_unmarked: bool,
    /// [`read_marks`]: the title heap index of each texture view handle made from a
    /// descriptor, and the indices of those an image instruction being lowered took.
    pub texture_index: std::collections::HashMap<V, V>,
    pub texture_reads: Vec<V>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// (lane I2) The console program's own LDS allocation, in dwords, when the translator keeps
    /// scratch of its own after it (`lds_dwords` then larger): the program's accesses are bounded
    /// by this, as the console bounds them by the allocation (a write past it dropped, a read 0),
    /// so they never reach the translator's words. None: the whole array is the program's.
    pub program_lds_dwords: Option<u32>,
    /// Lane H: wave operations emulated over the group in LDS (`group_lanes`), at this scratch
    /// dword; `group_all` whether every thread of the group runs the block being lowered;
    /// `group_bad` why the form cannot be used.
    pub group_lanes: Option<u32>,
    pub group_all: bool,
    pub group_bad: Option<&'static str>,
    /// The IR block being lowered, and those whose wave operations lacked threads.
    pub group_ir: usize,
    pub group_need: Vec<usize>,
    /// Wave operations emulated so far (capped: `group_lanes::OP_CAP`).
    pub group_ops: u32,
    /// The next emulated wave prefix is inclusive (the console's scan without its last shift).
    pub group_inclusive: bool,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            mesh_twin: false,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_uavs_coherent: false,
            ray_query: None,
            written_root_uavs: Vec::new(),
            written_table_uavs: Vec::new(),
            handle_entry: std::collections::HashMap::new(),
            raw_rem: std::collections::HashMap::new(),
            root_limit: std::collections::HashMap::new(),
            view_index: std::collections::HashMap::new(),
            view_written: std::collections::HashSet::new(),
            view_marked: std::collections::HashSet::new(),
            root_marked_last: None,
            root_unmarked: false,
            texture_index: std::collections::HashMap::new(),
            texture_reads: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            program_lds_dwords: None,
            group_lanes: None,
            group_all: false,
            group_bad: None,
            group_ir: 0,
            group_need: Vec::new(),
            group_ops: 0,
            group_inclusive: false,
            lds: None,
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        // (lane G) a geometry program's LDS is the thread's own (`crate::legacy_gs`)
        let g = if self.geometry.is_some() { self.m.private_global("lds", arr) } else { self.m.global("lds", arr, 3) };
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        // (lane G) A raw access through a title raw view: its byte offset (argument 1; an atomic
        // operation's, 2) moved by the view's remainder.
        let moved;
        let args = match (opcode, args.first().and_then(|h| self.raw_rem.get(h)).copied()) {
            (139 | 140 | 79 | 78, Some(rem)) => {
                let k = if opcode == 78 { 2 } else { 1 };
                let mut a = args.to_vec();
                a[k] = self.m.bin(block, super::bitcode::Bin::Add, a[k], rem);
                moved = a;
                &moved[..]
            }
            _ => args,
        };
        // (lane G) A load through a title root view: within the bytes behind it, or 0 (read at
        // the view's first byte, which the host keeps readable, and dropped).
        if opcode == 139
            && let Some(&limit) = args.first().and_then(|h| self.root_limit.get(h))
            && let Some(mask) = args.get(3).and_then(|&m| self.m.int_value(m))
        {
            let bytes = 4 * (mask as u32 & 0xF).count_ones().max(1);
            let ok = self.in_limit(block, args[1], bytes, limit);
            let zero = self.m.i32(0);
            let mut a = args.to_vec();
            a[1] = self.m.select(block, ok, a[1], zero);
            let limit_key = self.root_limit.remove(&a[0]);
            let r = self.op(block, name, attr, ret, opcode, &a);
            if let Some(l) = limit_key {
                self.root_limit.insert(a[0], l);
            }
            let fields: Vec<V> = (0..5)
                .map(|i| {
                    let x = self.m.extract(block, r, i);
                    if i == 4 {
                        return x;
                    }
                    // (every raw load here is `rawBufferLoad.f32`)
                    let z = self.m.f32(0);
                    self.m.select(block, ok, x, z)
                })
                .collect();
            self.m.fold(r, fields);
            return r;
        }
        // (lane G) A row of a title root CBV (without renderer port 5): within the bytes behind
        // it, or 0 (row 0 read and dropped).
        if opcode == 59
            && let Some(&limit) = args.first().and_then(|h| self.root_limit.get(h))
        {
            use super::bitcode::Bin;
            let k4 = self.m.i32(4);
            let byte = self.m.bin(block, Bin::Shl, args[1], k4);
            let ok = self.in_limit(block, byte, 16, limit);
            let zero = self.m.i32(0);
            let row = self.m.select(block, ok, args[1], zero);
            let h = args[0];
            let l = self.root_limit.remove(&h);
            let r = self.op(block, name, attr, ret, opcode, &[h, row]);
            if let Some(l) = l {
                self.root_limit.insert(h, l);
            }
            let fields: Vec<V> = (0..4)
                .map(|i| {
                    let x = self.m.extract(block, r, i);
                    let z = if name.ends_with(".f32") { self.m.f32(0) } else { self.m.i32(0) };
                    self.m.select(block, ok, x, z)
                })
                .collect();
            self.m.fold(r, fields);
            return r;
        }
        if self.mesh_twin && matches!(opcode, 168 | 169 | 171 | 172) {
            return self.twin_store(block, name, opcode, args);
        }
        // Lane H: the host's wave and quad operations, emulated over the group.
        if let Some(slot) = self.group_lanes
            && matches!(opcode, 110..=123 | 135)
        {
            return self.group_wave(block, name, ret, opcode, args, slot);
        }
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        // ported from DexNom/VIctory bc3cd4b0 (GPL-3.0-or-later): a root
        // UAV handle passed to anything but bufferLoad (68), getDimensions
        // (72) or rawBufferLoad (139) is written through.
        if !matches!(opcode, 68 | 72 | 139)
            && let Some(first) = args.first()
            && let Some(&(slot, _)) = self.root_uavs.iter().find(|(_, h)| h == first)
            && !self.written_root_uavs.contains(&slot)
        {
            self.written_root_uavs.push(slot);
        }
        // The same for descriptor-table entries (`VICTORY_TABLE_UAV_WRITES`):
        // a handle made from a descriptor passed to anything but a load
        // (textureLoad 66 too) or a size query is written through.
        if !matches!(opcode, 66 | 68 | 72 | 139)
            && let Some(first) = args.first()
            && let Some(&entry) = self.handle_entry.get(first)
            && !self.written_table_uavs.contains(&entry)
        {
            self.written_table_uavs.push(entry);
        }
        // `page_marks`: the buffer views written through, to be checked against those marked
        // (`Lower::mark_view_write`).
        if matches!(opcode, 69 | 78 | 79 | 140)
            && let Some(&first) = args.first()
            && self.view_index.contains_key(&first)
        {
            self.view_written.insert(first);
        }
        // `page_marks_root`: a store or atomic through a root UAV of the title's, marked just
        // before it (`Lower::mark_view_write`) or not.
        if matches!(opcode, 69 | 78 | 79 | 140)
            && let Some(&first) = args.first()
            && self.root_uavs.iter().any(|&(slot, h)| h == first && slot < SLOT_READ_MARKS)
            && self.root_marked_last != Some(first)
        {
            self.root_unmarked = true;
        }
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// (lane G) Whether `bytes` bytes at byte `at` lie within `limit` bytes: `at` below
    /// `limit - (bytes - 1)`, none where `limit` is less than `bytes`.
    pub fn in_limit(&mut self, block: usize, at: V, bytes: u32, limit: V) -> V {
        use super::bitcode::{Bin, pred};
        let (k, less, zero) = (self.m.i32(bytes), self.m.i32(bytes - 1), self.m.i32(0));
        let short = self.m.cmp(block, pred::IULT, limit, k);
        let room = self.m.bin(block, Bin::Sub, limit, less);
        let room = self.m.select(block, short, zero, room);
        self.m.cmp(block, pred::IULT, at, room)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // 0x4000: globally coherent, as the declaration below says.
        let coherent = if self.root_uavs_coherent { 0x4000 } else { 0 };
        let h = self.annotate(block, h, 11 | 0x1000 | coherent, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_at(block, index, sampler, nonuniform, props, false, false)
    }

    /// [`Shader::heap_handle`]; `bounded`: the index is inside the host's heap already
    /// ([`raw_views`]).
    pub fn heap_handle_at(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        bounded: bool,
        title: bool,
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (the raw twins of buffer views lie past it: such an index comes bounded)
        let limit = if bounded { 0 } else { VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed) };
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && slot_remap() {
            // `VICTORY_SLOT_REMAP`: v = min(index, entries - 1), the host slot is the table's
            // dword v (the null slot where nothing is mapped, so no clamp is needed past it).
            // A raw twin's index comes bounded in the second run ([`SLOT_REMAP_TWIN_BYTES`]).
            let i32t = self.t.i32;
            let last = self.m.i32(if bounded { 2 * SLOT_STRIDES_COUNT - 1 } else { SLOT_STRIDES_COUNT - 1 });
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            let two = self.m.i32(2);
            let at = self.m.bin(block, super::bitcode::Bin::Shl, v, two);
            let first = self.m.i32(SLOT_REMAP);
            let at = self.m.bin(block, super::bitcode::Bin::Add, at, first);
            let table = self.root_srv_handle(SLOT_STRIDES);
            let (undef, mask, align) = (self.m.undef(i32t), self.m.i8(1), self.m.i32(4));
            let res = self.t.res_ret;
            let loaded = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[table, at, undef, mask, align]);
            let word = self.m.extract(block, loaded, 0);
            let entry = self.m.cast(block, super::bitcode::Cast::Bitcast, word, i32t);
            if count_unmade() {
                // `count_unmade`: 1 where the entry is the null slot (the table's last entry)
                // or carries `UNMADE_BIT`, else 0, added without a branch (the caller's block
                // goes on after this handle); the pick reads the slot without the bit.
                let at_null = self.m.i32(SLOT_REMAP + (SLOT_STRIDES_COUNT - 1) * 4);
                let null = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[table, at_null, undef, mask, align]);
                let null = self.m.extract(block, null, 0);
                let null = self.m.cast(block, super::bitcode::Cast::Bitcast, null, i32t);
                let low = self.m.i32(!UNMADE_BIT);
                let slot = self.m.bin(block, super::bitcode::Bin::And, entry, low);
                let flagged = self.m.cmp(block, super::bitcode::pred::NE, slot, entry);
                let is_null = self.m.cmp(block, super::bitcode::pred::EQ, slot, null);
                let unmade = self.m.bin(block, super::bitcode::Bin::Or, flagged, is_null);
                let (one, zero) = (self.m.i32(1), self.m.i32(0));
                let add = self.m.select(block, unmade, one, zero);
                let sink = self.root_uav_handle(SLOT_UNMADE);
                let iu = self.m.undef(i32t);
                // atomicBinOp: Add (0) at byte 0 of the raw buffer.
                self.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[sink, zero, zero, iu, iu, add]);
                slot
            } else {
                entry
            }
        } else if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        let h = self.annotate(block, h, props.0, props.1);
        // (lane G) A raw view of a title descriptor: its remainder, by the host slot it reads.
        if title && !sampler && props.0 & 0xFF == 11 && remainders() {
            let i32t = self.t.i32;
            let table = self.root_srv_handle(SLOT_REMAINDERS);
            let two = self.m.i32(2);
            let at = self.m.bin(block, super::bitcode::Bin::Shl, index, two);
            let (undef, mask, align) = (self.m.undef(i32t), self.m.i8(1), self.m.i32(4));
            let res = self.t.res_ret;
            let r = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[table, at, undef, mask, align]);
            let r = self.m.extract(block, r, 0);
            let rem = self.m.cast(block, super::bitcode::Cast::Bitcast, r, i32t);
            self.raw_rem.insert(h, rem);
        }
        h
    }

    /// The finished container.
    /// (lane G) A mesh output op of the compute twin, as stores to [`MESH_TWIN_UAV`]
    /// (`storePrimitiveOutput` is dropped: the layout has no primitive values).
    fn twin_store(&mut self, block: usize, name: &str, opcode: u32, args: &[V]) -> V {
        use super::bitcode::Bin;
        let void = self.t.void;
        let h = self.root_uav_handle(MESH_TWIN_UAV);
        let rows = self.outputs.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
        let max_vertices = self.mesh.map_or(0, |m| m.max_vertices);
        let i32t = self.t.i32;
        let iu = self.m.undef(i32t);
        let align = self.m.i32(4);
        let store = |s: &mut Self, at: V, vals: [V; 4], mask: u8, f32: bool| {
            let mask = s.m.i8(mask);
            let (name, ty) = if f32 { ("rawBufferStore.f32", s.t.f32) } else { ("rawBufferStore.i32", s.t.i32) };
            let u = s.m.undef(ty);
            let vals = vals.map(|v| if s.m.type_of(v) == ty { v } else { u });
            s.op(block, name, super::bitcode::Attr::NoUnwind, void, 140, &[h, at, iu, vals[0], vals[1], vals[2], vals[3], mask, align]);
        };
        match opcode {
            168 => {
                let z = self.m.i32(0);
                store(self, z, [args[0], args[1], iu, iu], 0b11, false);
            }
            169 => {
                let base = self.m.i32(16 + max_vertices * rows * 16);
                let k16 = self.m.i32(16);
                let at = self.m.bin(block, Bin::Mul, args[0], k16);
                let at = self.m.bin(block, Bin::Add, at, base);
                let z = self.m.i32(0);
                let a = self.m.bin(block, Bin::Or, args[1], args[2]);
                let a = self.m.bin(block, Bin::Or, a, args[3]);
                let culled = self.m.cmp(block, super::bitcode::pred::EQ, a, z);
                let culled = self.m.cast(block, super::bitcode::Cast::ZExt, culled, i32t);
                store(self, at, [args[1], args[2], args[3], culled], 0b1111, false);
            }
            171 => {
                let id = self.m.int_value(args[0]).unwrap_or(0) as usize;
                let col = self.m.int_value(args[2]).unwrap_or(0) as u32;
                let row = self.outputs.get(id).and_then(|e| e.row).unwrap_or(0);
                let n = self.m.i32(rows);
                let at = self.m.bin(block, Bin::Mul, args[4], n);
                let k = self.m.i32(row);
                let at = self.m.bin(block, Bin::Add, at, k);
                let k16 = self.m.i32(16);
                let at = self.m.bin(block, Bin::Mul, at, k16);
                let off = self.m.i32(16 + 4 * (u32::from(self.outputs.get(id).map_or(0, |e| e.col)) + col));
                let at = self.m.bin(block, Bin::Add, at, off);
                store(self, at, [args[3], iu, iu, iu], 1, name.ends_with(".f32"));
            }
            _ => {}
        }
        self.m.undef(void)
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.mesh_twin {
            // the twin is a compute program of the mesh program's group
            self.mesh = None;
            self.outputs.clear();
            self.prims.clear();
        }
        // (lane G) The thread's step budget over every loop (`super::step_budget`).
        let budget = super::step_budget(self.threads.is_some() && self.mesh.is_none() && !self.pixel);
        if budget != 0
            && let Some((stop, edges)) = self.m.step_budget(budget)
        {
            // (a load, an add, a store and a compare a back edge; the counter set at the entry)
            super::lower::cost_budget(edges, 4 * edges + 1);
            let void = self.t.void;
            if self.pixel {
                let t = self.m.bool(true);
                self.op(stop, "discard", Attr::NoUnwind, void, 82, &[t]);
            }
            if super::step_budget_count() {
                let i32t = self.t.i32;
                let sink = self.root_uav_handle(SLOT_STEP_BUDGET);
                let (zero, one, iu) = (self.m.i32(0), self.m.i32(1), self.m.undef(i32t));
                // atomicBinOp: Add (0) at byte 0.
                self.op(stop, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[sink, zero, zero, iu, iu, one]);
            }
        }
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            super::lower::cost_after(self.m.live_count());
            let used = self.m.usage();
            for (flag, used) in [
                (flags::ROVS, used.rovs),
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::NATIVE_16BIT_OPS, used.native_16bit),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        if self.m.guard_buffer_dimensions() {
            self.flags |= flags::WAVE_OPS;
        }
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap (VIctory a1a2077a).
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if !self.root_uavs.is_empty() && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let coherent = self.m.bool(self.root_uavs_coherent);
                let coherent = self.m.md_value(coherent);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(coherent),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        if self.pixel {
            container::same_mode_per_row(&mut self.inputs, true);
        } else {
            container::same_mode_per_row(&mut self.outputs, false);
        }
        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("victory");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::NATIVE_16BIT_OPS != 0 {
            features |= 0x4_0000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::RAYTRACING != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}
