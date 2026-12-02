//! The pipeline library and the warm-up at load (lane C's design, `scratch\port\C-pipeline-library.md`;
//! built by lane B, reviewed by lane C).
//!
//! - **The key** of a pipeline is a 128-bit hash of what gfx hands Direct3D 12, in content terms:
//!   the stream with every pointer field zeroed, plus what the pointers point to (the root
//!   signature's blob, each stage's converted program, the input layout's elements with their
//!   semantic names). It does not move when pointers move.
//! - **The in-run map** holds a pipeline only while the warm-up has made it and the game has not
//!   asked for it yet: the first ask takes it out. A game-made pipeline is never held (the game
//!   releases its pipelines; a reference here would keep each alive for the run), so a repeat is
//!   loaded from the library again, counted. Repeats are rare (gate runs: 53,159 made, 53,152
//!   distinct): the warm-up is the win.
//! - **On disk** (`cache_dir/pipelines/`):
//!   - `library-<vendor>-<device>.bin`, one per adapter (the card's and the software
//!     renderer's never displace each other): a 64-byte header (adapter vendor, device, subsystem, revision, driver
//!     version), the keys the library holds (a count, then 16 bytes each), then the serialized
//!     `ID3D12PipelineLibrary1`. A header of another adapter or driver, or a library Direct3D 12
//!     refuses, is renamed `.old` and a fresh library starts. Only a key the library holds is
//!     loaded: a cold miss never asks the driver (it warns for every name it lacks).
//!   - `warm-bound.tsv` (`WARM`): every key asked for, the last list's first and this run's new
//!     ones after; with pipelines made at their first bind (later.rs) these are the pipelines
//!     lists bound or made ahead (the name moved: an older `warm.tsv` of every description is
//!     not read)
//!     (a short run keeps a longer run's keys; a stale row is dropped), each with what rebuilds it
//!     without the game: the stream with pointers zeroed, the root blob (`roots/<hash>.bin`), and
//!     each program (`programs/<hash>.bin`), each written once.
//! - **A flusher thread** writes both every 30 s once there is something new, and again at exit
//!   (`host::on_write`). A store and a serialize share one lock.
//! - **The warm-up**, at device creation: workers (cores − 2, idle priority) rebuild every row of
//!   the last run's `warm-bound.tsv`. Each is loaded from the library, or made and stored there, then put
//!   in the map. A row whose root or program file is gone is dropped as stale.
//! - **The switches**:
//!   - `VICTORY_PIPELINE_CACHE=off`: pipelib does nothing (no files, no warm-up, no keys or
//!     counts); every pipeline is made directly.
//!   - `VICTORY_PIPELINE_LIBRARY=on|off|auto` (default `auto`): controls whether
//!     `ID3D12PipelineLibrary1` is used. `auto` bypasses the library (and its `ONE_AT_A_TIME`
//!     mutex) on AMD (`0x1002`) adapters reporting `D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE`,
//!     creating pipelines directly in parallel against the driver's disk cache.
//!   - `VICTORY_PIPELINE_WARMUP=0|1|auto` (default `auto` = ON): controls background warm-up and
//!     `warm-bound.tsv` / `programs/*.bin` retention. `auto` keeps warm-up ON (including on AMD
//!     driver-managed cache bypass, where warming ~2k bound rows takes <1 s and cuts world-entry
//!     pipeline waits 3–4×); `0`/`off` disables warm-up and routes AMD bypass onto the zero-retention
//!     fast path.
//!   - `VICTORY_WARMUP_DRAIN_PRESENTS=<N>` (default `2400`) / `VICTORY_WARMUP_RETAIN=1`: when
//!     warm-up is active, drains unclaimed warm-up PSOs from `MAP` once `warm_up` finishes and
//!     `presents >= N` (2400 presents lets both title screen and world entry claim warmed PSOs
//!     before reclaiming any leftover unused rows).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

// The stream's fields (exe: X-160): the root signature's pointer, each stage's {pointer, length},
// and the input layout's {pointer, count}.
const ROOT_PTR: usize = 0x08;
const STAGE_FIELDS: [usize; 5] = [0x18, 0x30, 0x48, 0x60, 0x78];
const LAYOUT_PTR: usize = 0x268;
const LAYOUT_COUNT: usize = 0x270;
const ELEMENT: usize = 32; // D3D12_INPUT_ELEMENT_DESC

/// The stream's padding (X-160 with Direct3D 12's subobject alignment): bytes no field owns, which
/// the key must not see (they hold whatever was on the stack). After each pointer-holding
/// subobject's type; each blend target's write mask (+37..+40 of its 40 bytes); the end of the
/// blend description; the depth-stencil description's two stencil masks and its end; the sample
/// description's end; the input layout's count.
fn padding() -> impl Iterator<Item = std::ops::Range<usize>> {
    let after_type = [0x00usize, 0x10, 0x28, 0x40, 0x58, 0x70, 0x260].into_iter().map(|t| t + 4..t + 8);
    let blend = (0..8).map(|i| 0x8c + 8 + 40 * i + 37..0x8c + 8 + 40 * i + 40);
    after_type.chain(blend).chain([0x1d4..0x1d8, 0x214 + 18..0x214 + 20, 0x24c..0x250, 0x25c..0x260, 0x274..0x278])
}

static ASKED: host::Counter = host::Counter::new("gfx: pipelines asked (pipeline library)");
static DISTINCT: host::Counter = host::Counter::new("gfx: distinct pipeline keys this run");
static MAP_HITS: host::Counter = host::Counter::new("gfx: pipelines answered from the warm-up (taken out of the in-run map)");
static REPEATS: host::Counter = host::Counter::new("gfx: pipelines asked again this run (loaded or made again: game-made ones are not held)");
static LOADED: host::Counter = host::Counter::new("gfx: pipelines loaded from the pipeline library");
static MADE: host::Counter = host::Counter::new("gfx: pipelines made and stored in the pipeline library");
static UNKEYED: host::Counter = host::Counter::new("gfx: pipelines with a root signature pipelib was not told of (made directly, not stored)");
static WARMED: host::Counter = host::Counter::new("gfx: pipelines rebuilt by the warm-up");
static STALE: host::Counter = host::Counter::new("gfx: warm-list rows dropped as stale (root or program file gone, or the rebuild refused)");
static WARM_SKIPPED_BYPASS: host::Counter = host::Counter::new("gfx: pipeline creates on AMD driver-managed cache fast path (zero WARM/MAP/programs/*.bin retention)");
static WARM_MAP_DRAINED: host::Counter = host::Counter::new("gfx: unclaimed warm-up PSOs drained from MAP after boot window (VICTORY_WARMUP_DRAIN_PRESENTS)");

static WARM_ENABLED: AtomicBool = AtomicBool::new(true);
static WARMUP_DONE: AtomicBool = AtomicBool::new(false);
static WARM_MAP_DRAINED_ONCE: AtomicBool = AtomicBool::new(false);
static WARM_MAP_LIVE: AtomicUsize = AtomicUsize::new(0);
static WARM_ROWS_LIVE: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static TEST_WARM_OVERRIDE: Mutex<Option<bool>> = Mutex::new(None);

/// Pure predicate for whether `pipelib` warm-up / `warm-bound.tsv` / `programs/*.bin` retention
/// runs:
/// - Explicit `VICTORY_PIPELINE_WARMUP=1|on|true` forces warm-up on.
/// - Explicit `VICTORY_PIPELINE_WARMUP=0|off|false` forces warm-up off (enabling the zero-retention
///   AMD bypass fast path when `LIB_BYPASSED` is true).
/// - Unset / `auto`: ON by default (paired A/B showed warming ~2k bound rows takes <1 s on AMD
///   `DxcCache` and cuts world-entry pipeline waits 3–4×, while `drain_unclaimed_warm` reclaims
///   any unused PSOs after world entry).
fn warm_policy_for(override_val: Option<&str>, _bypassed: bool) -> bool {
    if let Some(v) = override_val {
        match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" => return true,
            "0" | "off" | "false" => return false,
            _ => {}
        }
    }
    true
}

/// Pure threshold parser for [`drain_unclaimed_warm`]:
/// - Default (unset / empty): `None` (retain warmed PSOs for the whole run; draining mid-session
///   evicts pre-warmed PSOs that are bound later in gameplay and triggers multi-hundred-ms driver
///   compile stalls).
/// - `VICTORY_WARMUP_RETAIN=1|on|true` disables draining (returns `None`).
/// - `VICTORY_WARMUP_DRAIN_PRESENTS=<N>` (with `N > 0`) opts in to draining unclaimed PSOs once
///   `presents >= N`; `0|off|never|false` disables draining.
fn warm_drain_threshold(retain_env: Option<&str>, drain_env: Option<&str>) -> Option<u64> {
    if let Some(v) = retain_env {
        if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true") {
            return None;
        }
    }
    match drain_env.map(str::trim) {
        None | Some("") => None,
        Some(s) if matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "never" | "false") => None,
        Some(s) => s.parse::<u64>().ok().filter(|&n| n > 0),
    }
}

fn warm_active() -> bool {
    if !files_on() {
        return false;
    }
    #[cfg(test)]
    {
        if let Some(v) = *TEST_WARM_OVERRIDE.lock().unwrap() {
            return v;
        }
        return true;
    }
    #[cfg(not(test))]
    WARM_ENABLED.load(Relaxed)
}

/// Fast path when `ID3D12PipelineLibrary1` is bypassed, warm-up is off, and we are not running
/// `--prebuild`: bypasses `graphics_key`/`compute_key` DXIL hashing, `WARM`, `MAP`, `ROOTS`,
/// and `programs/*.bin` / `roots/*.bin` writes completely.
fn bypass_warm_fast_path() -> bool {
    LIB_BYPASSED.load(Relaxed) && !warm_active() && !prebuilding()
}

/// Publish pipelib live-retention gauges to the per-second performance meter (`tallies_to_meter`).
pub(crate) fn metrics_to_meter() {
    host::meter::gauge("gfx: pipelib warm map live PSOs", WARM_MAP_LIVE.load(Relaxed) as f64);
    host::meter::gauge("gfx: pipelib WARM rows held", WARM_ROWS_LIVE.load(Relaxed) as f64);
}

fn drain_map_now() -> usize {
    let mut g = MAP.lock().unwrap();
    let n = g.as_ref().map_or(0, HashMap::len);
    if let Some(m) = g.as_mut() {
        m.clear();
        m.shrink_to_fit();
    }
    WARM_MAP_LIVE.store(0, Relaxed);
    if n > 0 {
        WARM_MAP_DRAINED.add(n as u64);
    }
    n
}

fn drain_unclaimed_warm_with(presents: u64, thresh: Option<u64>) {
    if WARM_MAP_DRAINED_ONCE.load(Relaxed) || WARM_MAP_LIVE.load(Relaxed) == 0 || !WARMUP_DONE.load(Relaxed) {
        return;
    }
    let Some(thresh) = thresh else { return };
    if presents < thresh || WARM_MAP_DRAINED_ONCE.swap(true, Relaxed) {
        return;
    }
    let drained = drain_map_now();
    if drained > 0 {
        host::log!("gfx: drained {drained} unclaimed warm-up PSOs from MAP at present {presents} (threshold {thresh}; set VICTORY_WARMUP_RETAIN=1 to keep)");
    }
}

/// Called once per present (`present.rs`): when warm-up is active and has finished rebuilding its
/// list, drains any remaining unclaimed PSOs out of `MAP` if an explicit
/// `VICTORY_WARMUP_DRAIN_PRESENTS=<N>` threshold was configured (default: retain for the whole run).
pub(crate) fn drain_unclaimed_warm(presents: u64) {
    if WARM_MAP_DRAINED_ONCE.load(Relaxed) || WARM_MAP_LIVE.load(Relaxed) == 0 || !WARMUP_DONE.load(Relaxed) {
        return;
    }
    #[cfg(test)]
    let thresh = warm_drain_threshold(
        std::env::var("VICTORY_WARMUP_RETAIN").ok().as_deref(),
        std::env::var("VICTORY_WARMUP_DRAIN_PRESENTS").ok().as_deref(),
    );
    #[cfg(not(test))]
    let thresh = {
        static THRESH: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        *THRESH.get_or_init(|| {
            warm_drain_threshold(
                std::env::var("VICTORY_WARMUP_RETAIN").ok().as_deref(),
                std::env::var("VICTORY_WARMUP_DRAIN_PRESENTS").ok().as_deref(),
            )
        })
    };
    drain_unclaimed_warm_with(presents, thresh);
}

/// Files in use (the switch). Tests use files only in their own folder (`TEST_DIR`).
fn files_on() -> bool {
    #[cfg(test)]
    return TEST_DIR.lock().unwrap().is_some();
    #[cfg(not(test))]
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(not(test))]
    *ON.get_or_init(|| std::env::var("VICTORY_PIPELINE_CACHE").as_deref() != Ok("off"))
}

/// Deterministic 64-bit scope folder name (`amd-<16hex>`) for an engine shader cache marker
/// (line 1 of `index.tsv`). Keeps pipeline libraries, warm lists, root/program blobs, and
/// `driver-faults.txt` strictly isolated per shader cache and immune to legacy flat `pipelines\`.
pub(crate) fn cache_scope(marker: &str) -> String {
    let trimmed = marker.trim();
    if trimmed.is_empty() {
        return "amd-unmarked".to_string();
    }
    let mut h0: u64 = 0x811c_9dc5;
    let mut h1: u64 = 0x9e37_79b9;
    for &b in trimmed.as_bytes() {
        h0 = ((h0 ^ u64::from(b)) * 0x0100_0193) & 0xFFFF_FFFF;
        h1 = ((h1 ^ u64::from(b ^ 0x5A)) * 0x0100_0193) & 0xFFFF_FFFF;
    }
    format!("amd-{h0:08x}{h1:08x}")
}

/// Resolves the shader-cache-scoped pipeline directory `<cache_root>\pipelines\amd-<16hex>`.
pub(crate) fn scoped_dir(cache_root: &Path, engine_cache_root: &Path, engine_on: bool) -> PathBuf {
    let index = if engine_on {
        engine_cache_root.join("shader").join("index.tsv")
    } else {
        cache_root.join("shader").join("index.tsv")
    };
    let marker = crate::engine::first_line(&index);
    let scope = if engine_on {
        cache_scope(&marker)
    } else {
        format!("lifter-{}", cache_scope(&marker))
    };
    cache_root.join("pipelines").join(scope)
}

fn dir() -> PathBuf {
    #[cfg(test)]
    if let Some(d) = TEST_DIR.lock().unwrap().clone() {
        return d;
    }
    static SCOPED: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    SCOPED
        .get_or_init(|| {
            let d = scoped_dir(
                &host::paths::cache_dir(),
                &host::paths::engine_cache_dir(),
                crate::engine::on(),
            );
            host::log!("gfx: pipeline cache directory: {}", d.display());
            d
        })
        .clone()
}
#[cfg(test)]
static TEST_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

// ---- the key ----

/// Two FNV-1a 64 passes with different offset bases: 128 bits, stable across builds and runs.
#[derive(Clone, Copy)]
struct Hasher(u64, u64);
impl Hasher {
    fn new() -> Self {
        Hasher(0xcbf2_9ce4_8422_2325, 0x84222325_cbf29ce4 ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn feed(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x100_0000_01b3);
            self.1 = (self.1 ^ x as u64).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
    }
    fn finish(self) -> u128 {
        (self.0 as u128) << 64 | self.1 as u128
    }
}

fn hash(b: &[u8]) -> u128 {
    let mut h = Hasher::new();
    h.feed(&(b.len() as u64).to_le_bytes());
    h.feed(b);
    h.finish()
}

fn hex(k: u128) -> String {
    format!("{k:032x}")
}

/// Root signatures by their real object's address: the blob's hash.
static ROOTS: Mutex<Option<HashMap<usize, u128>>> = Mutex::new(None);

/// A root signature was made from `blob`: remember its content by the real object's address,
/// and keep the blob for the warm-up (skipped on the AMD driver-cache bypass fast path).
pub(crate) fn root_made(real: usize, blob: &[u8]) -> u128 {
    let k = hash(blob);
    if !files_on() || bypass_warm_fast_path() {
        return k;
    }
    ROOTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(real, k);
    if warm_active() {
        write_once(&dir().join("roots").join(format!("{}.bin", hex(k))), blob);
    }
    k
}

fn root_of(real: usize) -> Option<u128> {
    ROOTS.lock().unwrap().as_ref()?.get(&real).copied()
}

fn write_once(p: &Path, b: &[u8]) {
    if !p.exists() {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, b).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
}

fn word(s: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(s[o..o + 8].try_into().unwrap())
}

/// An input element's semantic name and its other six fields.
type Element = (String, [u32; 6]);

/// What rebuilds a pipeline without the game.
#[derive(Clone)]
struct Row {
    compute: bool,
    root: u128,
    /// Graphics: (stage field offset, program hash); compute: one, at offset 0.
    stages: Vec<(usize, u128)>,
    layout: Vec<Element>,
    /// Graphics: the stream with its pointer fields zeroed.
    stream: Vec<u8>,
}

/// A graphics stream's key and row, with borrowed `(hash, ptr, len)` spans for the programs
/// to keep on first sight (zero DXIL `Vec<u8>` clones). `None`: the root is unknown.
fn graphics_key(s: &[u8]) -> Option<(u128, Row, Vec<(u128, usize, usize)>)> {
    let root = root_of(word(s, ROOT_PTR) as usize)?;
    Some(keyed(s, root, &hash, true))
}

/// A stream's key with its root's key `root`, each program named by `ident`; its program spans
/// returned when `keep` without copying DXIL bytes.
fn keyed(s: &[u8], root: u128, ident: &dyn Fn(&[u8]) -> u128, keep: bool) -> (u128, Row, Vec<(u128, usize, usize)>) {
    let mut canon = s.to_vec();
    canon[ROOT_PTR..ROOT_PTR + 8].fill(0);
    if canon.len() >= 0x2b0 {
        for r in padding() {
            canon[r].fill(0);
        }
    }
    let mut h = Hasher::new();
    h.feed(b"graphics");
    h.feed(&root.to_le_bytes());
    let (mut stages, mut programs) = (Vec::new(), Vec::new());
    for f in STAGE_FIELDS {
        let (p, len) = (word(s, f) as usize, word(s, f + 8) as usize);
        canon[f..f + 8].fill(0);
        if p != 0 && len != 0 {
            let b = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
            let k = ident(b);
            h.feed(&(f as u64).to_le_bytes());
            h.feed(&k.to_le_bytes());
            stages.push((f, k));
            if keep {
                programs.push((k, p, len));
            }
        }
    }
    let mut layout = Vec::new();
    if s.len() >= LAYOUT_COUNT + 4 {
        let (p, n) = (word(s, LAYOUT_PTR) as usize, u32::from_le_bytes(s[LAYOUT_COUNT..LAYOUT_COUNT + 4].try_into().unwrap()) as usize);
        canon[LAYOUT_PTR..LAYOUT_PTR + 8].fill(0);
        for i in 0..if p == 0 { 0 } else { n } {
            let e = unsafe { std::slice::from_raw_parts((p + i * ELEMENT) as *const u8, ELEMENT) };
            let name_p = word(e, 0) as *const std::ffi::c_char;
            let name = if name_p.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(name_p) }.to_string_lossy().into_owned() };
            let f: [u32; 6] = std::array::from_fn(|k| u32::from_le_bytes(e[8 + 4 * k..12 + 4 * k].try_into().unwrap()));
            h.feed(name.as_bytes());
            h.feed(&[0]);
            h.feed(&e[8..]);
            layout.push((name, f));
        }
    }
    h.feed(&canon);
    (h.finish(), Row { compute: false, root, stages, layout, stream: canon }, programs)
}

// ---- the game's descriptions and the bound list ----

/// A console container's name: its digest (the 16 bytes after its magic) and length; the
/// whole content for one without a digest.
fn container_name(c: &[u8]) -> u128 {
    match c.get(4..20) {
        Some(d) if d.iter().any(|&b| b != 0) => u128::from_le_bytes(d.try_into().unwrap()) ^ (c.len() as u128) << 64,
        _ => hash(c),
    }
}

/// The key of a graphics description as the game gave it (slot 86: its stream, root key
/// `root`): the same across runs, named by its containers (no conversion needed).
pub(crate) fn game_graphics_key(s: &[u8], root: u64) -> u128 {
    keyed(s, root as u128, &container_name, false).0
}

/// Content hash of only the graphics stream's shader stages (ignoring blend, rasterizer, depth,
/// RT format, and root state), used to pre-warm parked exact-shader-combo state siblings when one
/// variant is first bound. Returns `0` when no shader stages are present.
pub(crate) fn game_graphics_stage_combo(s: &[u8]) -> u64 {
    let mut h = Hasher::new();
    let mut any = false;
    for f in STAGE_FIELDS {
        if f + 16 > s.len() {
            continue;
        }
        let (p, len) = (word(s, f) as usize, word(s, f + 8) as usize);
        if p != 0 && len != 0 {
            let b = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
            let k = container_name(b);
            h.feed(&(f as u64).to_le_bytes());
            h.feed(&k.to_le_bytes());
            any = true;
        }
    }
    if !any {
        return 0;
    }
    let v = h.finish();
    let folded = (v as u64) ^ ((v >> 64) as u64);
    if folded == 0 { 1 } else { folded }
}

/// The same for a compute description (slot 62).
pub(crate) fn game_compute_key(cs: &[u8], root: u64) -> u128 {
    let mut h = Hasher::new();
    h.feed(b"game compute");
    h.feed(&root.to_le_bytes());
    h.feed(&container_name(cs).to_le_bytes());
    h.finish()
}

/// The descriptions lists bound: (an earlier run's, this run's and theirs, changed since the
/// last write). `bound.tsv` beside the warm list.
struct Bound {
    before: HashSet<u128>,
    all: HashSet<u128>,
    dirty: bool,
}
static BOUND: Mutex<Option<Bound>> = Mutex::new(None);

/// The warm list's file.
const WARM_FILE: &str = "warm-bound.tsv";
/// Shader-cache marker matching the rows in [`WARM_FILE`]. When the shader cache is rebuilt or
/// switched, `warm-bound.tsv`'s DXIL hashes no longer match the new cache, so stale rows are
/// cleared automatically instead of being rebuilt on every boot.
const WARM_MARKER_FILE: &str = "warm-marker.txt";

fn current_shader_marker() -> Option<String> {
    let (mode, first) = if crate::engine::on() {
        ("engine", crate::engine::index_header().trim().to_string())
    } else {
        let index = host::paths::cache_dir().join("shader").join("index.tsv");
        ("lifter", crate::engine::first_line(&index).trim().to_string())
    };
    (!first.is_empty()).then(|| format!("{mode}\t{first}"))
}

/// Checks `WARM_MARKER_FILE` in `pipelines_dir` against `current`. When the marker changed (or
/// was absent while an older `warm-bound.tsv` existed), removes the stale `warm-bound.tsv` and
/// records `current`. Returns `true` when an existing `warm-bound.tsv` was cleared.
fn sync_warm_marker(pipelines_dir: &Path, current: &str) -> bool {
    let current = current.trim();
    if current.is_empty() {
        return false;
    }
    let marker_path = pipelines_dir.join(WARM_MARKER_FILE);
    if std::fs::read_to_string(&marker_path).is_ok_and(|s| s.trim() == current) {
        return false;
    }
    let warm_path = pipelines_dir.join(WARM_FILE);
    let cleared = warm_path.exists() && std::fs::remove_file(&warm_path).is_ok();
    let _ = std::fs::create_dir_all(pipelines_dir);
    let tmp = marker_path.with_extension("txt.tmp");
    if std::fs::write(&tmp, format!("{current}\n")).is_ok() {
        let _ = std::fs::rename(&tmp, &marker_path);
    }
    cleared
}

fn bound<T>(f: impl FnOnce(&mut Bound) -> T) -> T {
    let mut g = BOUND.lock().unwrap();
    let b = g.get_or_insert_with(|| {
        let before: HashSet<u128> = if files_on() {
            std::fs::read_to_string(dir().join("bound.tsv")).unwrap_or_default().lines().skip(1).filter_map(unhex).collect()
        } else {
            HashSet::new()
        };
        Bound { all: before.clone(), before, dirty: false }
    });
    f(b)
}

/// An earlier run bound the description `key`: it is made ahead.
pub(crate) fn bound_before(key: u128) -> bool {
    bound(|b| b.before.contains(&key))
}

/// Tests that reset or seed the bound list hold this.
#[cfg(test)]
pub(crate) static BOUND_TESTS: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn bound_before_for_tests(key: u128) {
    bound(|b| {
        b.before.insert(key);
    })
}

/// A list bound the description `key` (its first bind this run).
pub(crate) fn bound_now(key: u128) {
    bound(|b| {
        if b.all.insert(key) {
            b.dirty = true;
        }
    })
}

fn bound_text() -> Option<String> {
    let mut g = BOUND.try_lock().ok()?;
    let b = g.as_mut().filter(|b| b.dirty)?;
    b.dirty = false;
    let mut keys: Vec<u128> = b.all.iter().copied().collect();
    keys.sort_unstable();
    Some(std::iter::once("key".to_string()).chain(keys.into_iter().map(hex)).map(|l| l + "\n").collect())
}

fn compute_key(root: u128, cs: &[u8]) -> (u128, Row) {
    let k = hash(cs);
    let mut h = Hasher::new();
    h.feed(b"compute");
    h.feed(&root.to_le_bytes());
    h.feed(&k.to_le_bytes());
    (h.finish(), Row { compute: true, root, stages: vec![(0, k)], layout: Vec::new(), stream: Vec::new() })
}

// ---- the in-run map and the warm list ----

static MAP: Mutex<Option<HashMap<u128, ID3D12PipelineState>>> = Mutex::new(None);
/// Keys observed with `asked > 1` in the previous run's `warm-bound.tsv`. Retaining these in
/// `MAP` across asks (COM `AddRef`) eliminates hundreds of redundant `CreatePipelineState` calls
/// when `ID3D12PipelineLibrary1` is bypassed, while single-use PSOs (`prev_asked <= 1`) are
/// still removed on first `take()` so memory overhead stays minimal.
static REPEAT_KEYS: Mutex<Option<HashSet<u128>>> = Mutex::new(None);
static REPEAT_MAP_HITS: host::Counter = host::Counter::new("gfx: repeat pipeline asks served directly from warm MAP (no CreatePipelineState)");

fn is_repeat_key(key: u128) -> bool {
    REPEAT_KEYS.lock().unwrap().as_ref().is_some_and(|s| s.contains(&key))
}

#[derive(Clone)]
pub(crate) struct DeferredWarm {
    key: u128,
    row: Row,
}

thread_local! {
    static SPECULATIVE_FADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_DEFERRED_FADE: std::cell::RefCell<Option<DeferredWarm>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` in speculative-fade mode: `pipelib::graphics` still hits `MAP`/library/driver cache,
/// but defers persisting the row into `warm-bound.tsv` until a real faded draw binds it.
pub(crate) fn with_speculative_fade<R>(f: impl FnOnce() -> R) -> (R, Option<DeferredWarm>) {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            SPECULATIVE_FADE.set(self.0);
        }
    }
    LAST_DEFERRED_FADE.with(|slot| *slot.borrow_mut() = None);
    let _g = Guard(SPECULATIVE_FADE.replace(true));
    let out = f();
    let deferred = LAST_DEFERRED_FADE.with(|slot| slot.borrow_mut().take());
    (out, deferred)
}

/// Persist a previously deferred speculative fade PSO into `warm-bound.tsv` once a real faded
/// draw actually uses it. `by_off` supplies `(stage_field_offset, dxil_bytes)` pairs.
pub(crate) fn record_deferred_warm(d: DeferredWarm, by_off: &[(usize, &[u8])]) {
    if !prebuilding() && warm_active() {
        let mut progs: Vec<(u128, &[u8])> = Vec::with_capacity(d.row.stages.len());
        for &(off, hash) in &d.row.stages {
            if let Some(&(_, bytes)) = by_off.iter().find(|&&(o, _)| o == off) {
                progs.push((hash, bytes));
            }
        }
        asked(d.key, &d.row, &progs);
    }
}

#[derive(Default)]
struct Warm {
    order: Vec<u128>,
    /// `(row, first_present_this_run, asked_this_run, prev_first_present, prev_asked)`.
    rows: HashMap<u128, (Row, u64, u64, u64, u64)>,
    dirty: bool,
}
static WARM: Mutex<Option<Warm>> = Mutex::new(None);
static PROGRAMS_KEPT: Mutex<Option<HashSet<u128>>> = Mutex::new(None);

fn asked(key: u128, row: &Row, programs: &[(u128, &[u8])]) {
    ASKED.hit();
    // Speculative exact-combo sibling pre-warms populate the driver's disk cache and live wrapper
    // object without bloating `warm-bound.tsv` with rows the game may never bind.
    if !warm_active() || crate::later::is_sibling_job() {
        return;
    }
    if SPECULATIVE_FADE.get() {
        LAST_DEFERRED_FADE.with(|slot| *slot.borrow_mut() = Some(DeferredWarm { key, row: row.clone() }));
        return;
    }
    let mut g = WARM.lock().unwrap();
    let w = g.get_or_insert_with(Default::default);
    let e = w.rows.entry(key).or_insert_with(|| {
        w.order.push(key);
        (row.clone(), 0, 0, 0, 0)
    });
    if e.2 == 0 {
        DISTINCT.hit();
        e.1 = host::meter::presents();
    }
    e.2 += 1;
    if e.2 > 1 {
        REPEATS.hit();
    }
    w.dirty = true;
    WARM_ROWS_LIVE.store(w.rows.len(), Relaxed);
    drop(g);
    let mut kept = PROGRAMS_KEPT.lock().unwrap();
    let kept = kept.get_or_insert_with(HashSet::new);
    for (k, b) in programs {
        if kept.insert(*k) {
            write_once(&dir().join("programs").join(format!("{}.bin", hex(*k))), b);
        }
    }
}

/// The warm-up's pipeline for `key`: single-use PSOs (`prev_asked <= 1`) are taken out of `MAP`,
/// while repeat PSOs (`prev_asked > 1`) stay in `MAP` and return a COM `AddRef` clone.
fn take(key: u128) -> Option<ID3D12PipelineState> {
    let repeat = is_repeat_key(key);
    let mut g = MAP.lock().unwrap();
    let m = g.as_mut()?;
    if repeat {
        let hit = m.get(&key).cloned();
        if hit.is_some() {
            REPEAT_MAP_HITS.hit();
        }
        hit
    } else {
        let removed = m.remove(&key);
        if removed.is_some() {
            WARM_MAP_LIVE.store(m.len(), Relaxed);
        }
        removed
    }
}

/// A warm-up pipeline into the map, unless it is a single-use pipeline the game asked for already
/// this run (held here it would never be taken). Repeat keys (`prev_asked > 1`) still enter `MAP`
/// so subsequent asks this run hit `MAP` without recompiling.
fn keep_warmed(key: u128, p: &ID3D12PipelineState) {
    let repeat = is_repeat_key(key);
    let mut m = MAP.lock().unwrap();
    if !repeat && WARM.lock().unwrap().as_ref().is_some_and(|w| w.rows.get(&key).is_some_and(|r| r.2 > 0)) {
        return;
    }
    let map = m.get_or_insert_with(HashMap::new);
    map.insert(key, p.clone());
    WARM_MAP_LIVE.store(map.len(), Relaxed);
}

// ---- the library ----

struct Lib {
    lib: ID3D12PipelineLibrary1,
    header: [u8; 64],
    /// The keys stored in `lib`: from the file, and each store since.
    held: HashSet<u128>,
    /// The serialized blob the library was opened from: Direct3D 12 reads it for the library's life.
    _blob: Vec<u8>,
    dirty: bool,
}
unsafe impl Send for Lib {}
/// The library; its lock is the one store and serialize share.
static LIB: Mutex<Option<Lib>> = Mutex::new(None);
/// True when the adapter's own driver-managed disk shader cache handles DXIL caching directly,
/// so `ID3D12PipelineLibrary1` (and its global `ONE_AT_A_TIME` mutex) is bypassed and pipelines
/// are created in parallel directly on the device.
static LIB_BYPASSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Pure predicate for [`bypass_library`], testable without depending on shell environment.
fn bypass_library_for(override_val: Option<&str>, vendor: u32, driver_managed: bool) -> bool {
    if let Some(v) = override_val {
        match v.trim().to_ascii_lowercase().as_str() {
            "on" | "1" | "true" => return false,
            "off" | "0" | "false" => return true,
            _ => {}
        }
    }
    vendor == 0x1002 && driver_managed
}

/// Whether to bypass `ID3D12PipelineLibrary1` for `dev`:
/// - `VICTORY_PIPELINE_LIBRARY=on|1|true`: always use the pipeline library.
/// - `VICTORY_PIPELINE_LIBRARY=off|0|false`: always bypass the pipeline library.
/// - Default (`auto` / unset): bypass on AMD (`0x1002`) adapters reporting
///   `D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE`, where `ID3D12PipelineLibrary1` stores
///   only small metadata stubs for DXIL shaders while `ONE_AT_A_TIME` serializes all workers.
fn bypass_library(dev: &ID3D12Device, h: &[u8; 64]) -> bool {
    let override_val = std::env::var("VICTORY_PIPELINE_LIBRARY").ok();
    let vendor = u32::from_le_bytes(h[8..12].try_into().unwrap());
    let mut feat = D3D12_FEATURE_DATA_SHADER_CACHE::default();
    let ok = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_CACHE,
            &mut feat as *mut _ as *mut _,
            std::mem::size_of_val(&feat) as u32,
        )
    }
    .is_ok();
    let driver_managed = ok && (feat.SupportFlags.0 & D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE.0) != 0;
    bypass_library_for(override_val.as_deref(), vendor, driver_managed)
}

// 4 (VAMDPB04): fork-exclusive magic so legacy Victory library-*.bin files can never cross-load.
const MAGIC: &[u8; 8] = b"VAMDPB04";

/// This machine's header: magic, adapter vendor, device, subsystem, revision, driver version.
fn header(dev: &ID3D12Device) -> [u8; 64] {
    let mut h = [0u8; 64];
    h[..8].copy_from_slice(MAGIC);
    let a: Option<(DXGI_ADAPTER_DESC1, i64)> = (|| unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let a: IDXGIAdapter1 = f.EnumAdapterByLuid(dev.GetAdapterLuid()).ok()?;
        Some((a.GetDesc1().ok()?, a.CheckInterfaceSupport(&IDXGIDevice::IID).unwrap_or(0)))
    })();
    if let Some((d, driver)) = a {
        for (i, v) in [d.VendorId, d.DeviceId, d.SubSysId, d.Revision].into_iter().enumerate() {
            h[8 + 4 * i..12 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        h[24..32].copy_from_slice(&driver.to_le_bytes());
    }
    h
}

fn name(key: u128) -> Vec<u16> {
    hex(key).encode_utf16().chain([0]).collect()
}

/// This adapter's library file (vendor and device from the header).
fn lib_file(h: &[u8; 64]) -> PathBuf {
    let id = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
    dir().join(format!("library-{:04x}-{:04x}.bin", id(8), id(12)))
}

/// Open this adapter's library, or start a fresh one (another driver, or a file Direct3D 12
/// refuses: renamed `.old`). Returns `None` and sets `LIB_BYPASSED` when the adapter's driver
/// shader cache is used directly in parallel.
fn open(dev: &ID3D12Device) -> Option<Lib> {
    let h = header(dev);
    if bypass_library(dev, &h) {
        LIB_BYPASSED.store(true, std::sync::atomic::Ordering::Relaxed);
        let vid = u32::from_le_bytes(h[8..12].try_into().unwrap());
        let did = u32::from_le_bytes(h[12..16].try_into().unwrap());
        host::log!("gfx: pipeline library bypassed on {vid:04x}:{did:04x} (driver-managed shader cache, parallel pipeline creates; VICTORY_PIPELINE_LIBRARY=on to force library)");
        return None;
    }
    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
    let dev1: ID3D12Device1 = dev.cast().ok()?;
    let path = lib_file(&h);
    let file = std::fs::read(&path).ok();
    if let Some(f) = file.filter(|f| f.len() >= 72) {
        let n = u64::from_le_bytes(f[64..72].try_into().unwrap()) as usize;
        let keys_end = 72usize.saturating_add(n.saturating_mul(16));
        if f[..64] == h && f.len() >= keys_end {
            let held = f[72..keys_end].chunks_exact(16).map(|k| u128::from_le_bytes(k.try_into().unwrap())).collect();
            let blob = f[keys_end..].to_vec();
            match unsafe { dev1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&blob) } {
                Ok(lib) => return Some(Lib { lib, header: h, held, _blob: blob, dirty: false }),
                Err(e) => host::log!("gfx: the pipeline library {} was refused ({e}): starting a fresh one (the old one kept as .old)", path.display()),
            }
        } else {
            host::log!("gfx: the pipeline library {} is for another adapter or driver: starting a fresh one (the old one kept as .old)", path.display());
        }
        let _ = std::fs::rename(&path, path.with_extension("old"));
    }
    let lib = unsafe { dev1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&[]) }.ok()?;
    Some(Lib { lib, header: h, held: HashSet::new(), _blob: Vec::new(), dirty: false })
}

static LOAD_MISSES: host::Counter = host::Counter::new("gfx: pipeline library loads that failed for a key it holds (theory: 0)");

/// The library's calls one at a time (load, store, serialize). Loads on many threads from a library
/// opened from its file end the process in the runtime (pass 2 of the prebuild, with and without
/// the debug layer: an access violation within 30 s; one at a time, 220,076 loads, none refused).
/// ponytail: loads wait behind a serialize (about 2 s for 400 MB), which runs only after a pipeline was made.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// `key`'s pipeline from the library, only if the library holds it.
fn load<T>(key: u128, f: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<T>) -> Option<T> {
    if LIB_BYPASSED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // A library busy storing or serializing is a miss (the pipeline is made), never a wait: the
    // game's threads do not stand behind the driver's work under the library's lock (gate4a's
    // 30-second stall stood in this lock while the driver compiled).
    // With pipelines made on workers (later.rs) only workers load: they wait their turn (a miss
    // would compile what the library holds; c-async1: 100,007 busy misses with 16 workers). The
    // prebuild waits too (its first cold build made 154,042 for 56,675 keys).
    let t_lib = std::time::Instant::now();
    let g = if crate::later::on() || prebuilding() {
        LIB.lock().unwrap()
    } else {
        match LIB.try_lock() {
            Ok(g) => g,
            Err(_) => {
                BUSY.hit();
                return None;
            }
        }
    };
    let lib = g.as_ref().filter(|l| l.held.contains(&key)).map(|l| l.lib.clone())?;
    drop(g);
    let lib_wait = t_lib.elapsed();
    let n = name(key);
    let t0 = std::time::Instant::now();
    let (r, turn) = {
        let _one = ONE_AT_A_TIME.lock().unwrap();
        let turn = t0.elapsed();
        (f(&lib, PCWSTR(n.as_ptr())).ok(), turn)
    };
    if r.is_none() {
        LOAD_MISSES.hit();
    }
    spent("load", key, lib_wait + turn, t0.elapsed() - turn);
    r
}

/// Pipelines inside Direct3D's create call now: (unique id, key, since when, the thread, said already).
static MAKING: Mutex<Vec<(u64, u128, std::time::Instant, u32, bool)>> = Mutex::new(Vec::new());
static NEXT_MAKING_ID: AtomicU64 = AtomicU64::new(1);
static LONG_MAKES: host::Counter = host::Counter::new("gfx: pipelines over 5 s inside the driver's compiler (each logged with its key and the worker's stack)");

/// A make from its start to its end (dropped): the watcher names one that stays over 5 s.
struct Making(u64);
fn making(key: u128) -> Making {
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            for (_, key, since, tid, said) in MAKING.lock().unwrap().iter_mut() {
                if !*said && since.elapsed().as_secs() >= 5 {
                    *said = true;
                    LONG_MAKES.hit();
                    host::log!("gfx: pipeline {} has been inside the driver's compiler for 5 s on thread {tid} (its programs: the row of this key in the warm list): {}", hex(*key), host::thread_stack(*tid, 48).unwrap_or_default());
                }
            }
        });
    });
    let id = NEXT_MAKING_ID.fetch_add(1, Relaxed);
    MAKING.lock().unwrap().push((id, key, std::time::Instant::now(), unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }, false));
    Making(id)
}
impl Drop for Making {
    fn drop(&mut self) {
        let mut g = MAKING.lock().unwrap();
        if let Some(i) = g.iter().position(|m| m.0 == self.0) {
            let (_, key, since, _, said) = g.swap_remove(i);
            if said {
                host::log!("gfx: pipeline {} left the driver's compiler after {:.1} s", hex(key), since.elapsed().as_secs_f64());
            }
        }
    }
}

static TURN_MS: host::Counter = host::Counter::new("gfx: milliseconds pipeline workers waited their turn at the pipeline library (its lock and the one-at-a-time lock)");
static LOAD_MS: host::Counter = host::Counter::new("gfx: milliseconds inside the pipeline library's loads (Direct3D and the driver)");
static MAKE_MS: host::Counter = host::Counter::new("gfx: milliseconds inside pipelines made anew (Direct3D and the driver's compiler)");
static SLOW: host::Counter = host::Counter::new("gfx: pipeline loads or makes that took over 100 ms, their turn included (the first 96 logged)");

/// Where a pipeline's time went: `turn` waiting for the library, `work` inside Direct3D and the
/// driver (`what`: a load or a make). Totals in whole milliseconds; the slow ones logged.
fn spent(what: &str, key: u128, turn: std::time::Duration, work: std::time::Duration) {
    if prebuilding() {
        return;
    }
    static US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
    let add = |i: usize, c: &'static host::Counter, d: std::time::Duration| {
        let us = d.as_micros() as u64;
        let before = US[i].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        c.add((before + us) / 1000 - before / 1000);
    };
    add(0, &TURN_MS, turn);
    add(if what == "load" { 1 } else { 2 }, if what == "load" { &LOAD_MS } else { &MAKE_MS }, work);
    if (turn + work).as_millis() > 100 {
        SLOW.hit();
        if SLOW.get() <= 96 {
            host::log!("gfx: pipeline {} {what}: {:.0} ms waiting its turn, {:.0} ms in Direct3D and the driver", hex(key), turn.as_secs_f64() * 1000.0, work.as_secs_f64() * 1000.0);
        }
    }
}

#[cfg(test)]
fn holds(key: u128) -> bool {
    LIB.lock().unwrap().as_ref().is_some_and(|l| l.held.contains(&key))
}

/// Pipelines to store that found the library busy: the flusher stores them.
static PENDING: Mutex<Vec<(u128, ID3D12PipelineState)>> = Mutex::new(Vec::new());
static BUSY: host::Counter = host::Counter::new("gfx: pipeline library busy at a load or store (a load made anew, a store left to the flusher)");

fn store(key: u128, p: &ID3D12PipelineState) {
    if LIB_BYPASSED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if prebuilding() {
        if let Some(l) = LIB.lock().unwrap().as_mut() {
            store_in(l, key, p);
        }
        return;
    }
    let Ok(mut g) = LIB.try_lock() else {
        BUSY.hit();
        PENDING.lock().unwrap().push((key, p.clone()));
        return;
    };
    // The warm-up's idle-priority workers hold the lock at normal priority (no inversion with
    // the game's threads under a loaded processor).
    let _normal = Normal::now();
    if let Some(l) = g.as_mut() {
        store_in(l, key, p);
    }
}

fn store_in(l: &mut Lib, key: u128, p: &ID3D12PipelineState) {
    let n = name(key);
    if !l.held.contains(&key) && unsafe {
        let _one = ONE_AT_A_TIME.lock().unwrap();
        l.lib.StorePipeline(PCWSTR(n.as_ptr()), p)
    }
    .is_ok()
    {
        l.held.insert(key);
        l.dirty = true;
    }
}

/// This thread at normal priority until dropped (from below normal only).
struct Normal(Option<i32>);
impl Normal {
    fn now() -> Normal {
        use windows::Win32::System::Threading::*;
        let t = unsafe { GetCurrentThread() };
        let p = unsafe { GetThreadPriority(t) };
        Normal((p < THREAD_PRIORITY_NORMAL.0 && unsafe { SetThreadPriority(t, THREAD_PRIORITY_NORMAL) }.is_ok()).then_some(p))
    }
}
impl Drop for Normal {
    fn drop(&mut self) {
        use windows::Win32::System::Threading::*;
        if let Some(p) = self.0 {
            let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(p)) };
        }
    }
}

// ---- the two kinds of pipeline ----

/// A graphics pipeline from gfx's stream (the game's layout, X-160, with the real root signature
/// and the converted programs in place): from the map, the library, or `make` (then stored).
pub(crate) fn graphics(stream: &mut [u8], make: impl FnOnce(&D3D12_PIPELINE_STATE_STREAM_DESC) -> windows::core::Result<ID3D12PipelineState>) -> windows::core::Result<ID3D12PipelineState> {
    // The bytes no field owns, zeroed in what Direct3D 12 sees too: both a pipeline library and
    // the driver's own disk shader cache hash/compare the stream, so stack leftovers in padding
    // gaps would miss otherwise identical pipelines.
    if stream.len() >= 0x2b0 {
        for r in padding() {
            stream[r].fill(0);
        }
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: stream.len(), pPipelineStateSubobjectStream: stream.as_mut_ptr() as *mut _ };
    if !files_on() {
        return make(&desc);
    }
    if bypass_warm_fast_path() {
        ASKED.hit();
        WARM_SKIPPED_BYPASS.hit();
        let t0 = std::time::Instant::now();
        let p = {
            let _m = making(0);
            make(&desc)?
        };
        spent("make", 0, std::time::Duration::ZERO, t0.elapsed());
        MADE.hit();
        return Ok(p);
    }
    let Some((key, row, prog_spans)) = graphics_key(stream) else {
        UNKEYED.hit();
        return make(&desc);
    };
    if !prebuilding() {
        if warm_active() {
            let progs: Vec<(u128, &[u8])> = prog_spans
                .iter()
                .map(|&(k, p, len)| (k, unsafe { std::slice::from_raw_parts(p as *const u8, len) }))
                .collect();
            asked(key, &row, &progs);
        } else {
            ASKED.hit();
        }
    }
    if let Some(p) = take(key) {
        MAP_HITS.hit();
        return Ok(p);
    }
    let p = match load(key, |l, n| unsafe { l.LoadPipeline::<_, ID3D12PipelineState>(n, &desc) }) {
        Some(p) => {
            LOADED.hit();
            p
        }
        _ => {
            let t0 = std::time::Instant::now();
            let p = {
                let _m = making(key);
                make(&desc)?
            };
            spent("make", key, std::time::Duration::ZERO, t0.elapsed());
            MADE.hit();
            made_in_prebuild(key);
            store(key, &p);
            p
        }
    };
    Ok(p)
}

/// A compute pipeline (slot 62's standard description, `cs` its converted program): from the
/// map, the library, or `make` (then stored).
pub(crate) fn compute(desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC, cs: &[u8], make: impl FnOnce(&D3D12_COMPUTE_PIPELINE_STATE_DESC) -> windows::core::Result<ID3D12PipelineState>) -> windows::core::Result<ID3D12PipelineState> {
    if !files_on() {
        return make(desc);
    }
    if bypass_warm_fast_path() {
        ASKED.hit();
        WARM_SKIPPED_BYPASS.hit();
        let t0 = std::time::Instant::now();
        let p = {
            let _m = making(0);
            make(desc)?
        };
        spent("make", 0, std::time::Duration::ZERO, t0.elapsed());
        MADE.hit();
        return Ok(p);
    }
    let real = desc.pRootSignature.as_ref().map_or(0, |r| r.as_raw() as usize);
    let Some(root) = root_of(real) else {
        UNKEYED.hit();
        return make(desc);
    };
    let (key, row) = compute_key(root, cs);
    if !prebuilding() {
        if warm_active() {
            asked(key, &row, &[(row.stages[0].1, cs)]);
        } else {
            ASKED.hit();
        }
    }
    if let Some(p) = take(key) {
        MAP_HITS.hit();
        return Ok(p);
    }
    let p = match load(key, |l, n| unsafe { l.LoadComputePipeline::<_, ID3D12PipelineState>(n, desc) }) {
        Some(p) => {
            LOADED.hit();
            p
        }
        _ => {
            let t0 = std::time::Instant::now();
            let p = {
                let _m = making(key);
                make(desc)?
            };
            spent("make", key, std::time::Duration::ZERO, t0.elapsed());
            MADE.hit();
            made_in_prebuild(key);
            store(key, &p);
            p
        }
    };
    Ok(p)
}

// ---- writing ----

/// Stream `warm-bound.tsv` directly through a `BufWriter` to avoid multi-megabyte monolithic
/// `String` spikes during periodic flushes.
fn write_warm_tsv(path: &Path, w: &Warm) -> std::io::Result<()> {
    use std::fmt::Write as _;
    use std::io::Write;
    let tmp = path.with_extension("tsv.tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    f.write_all(b"key\tkind\tfirst_present\tasked\troot\tstages\tlayout\tstream\n")?;
    let mut hex_buf = String::new();
    for k in &w.order {
        let (r, first, n, prev_first, prev_n) = &w.rows[k];
        let (out_first, out_n) = if *n > 0 { (*first, *n) } else { (*prev_first, *prev_n) };
        write!(f, "{:032x}\t{}\t{out_first}\t{out_n}\t{:032x}\t", k, if r.compute { "compute" } else { "graphics" }, r.root)?;
        for (i, (o, h)) in r.stages.iter().enumerate() {
            if i > 0 {
                f.write_all(b";")?;
            }
            write!(f, "{o:#x}:{h:032x}")?;
        }
        f.write_all(b"\t")?;
        for (i, (name, fields)) in r.layout.iter().enumerate() {
            if i > 0 {
                f.write_all(b";")?;
            }
            write!(f, "{name},{},{},{},{},{},{}", fields[0], fields[1], fields[2], fields[3], fields[4], fields[5])?;
        }
        f.write_all(b"\t")?;
        hex_buf.clear();
        for &b in &r.stream {
            let _ = write!(hex_buf, "{b:02x}");
        }
        f.write_all(hex_buf.as_bytes())?;
        f.write_all(b"\n")?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Write the warm list, bound list, and serialize the library, each when something changed.
pub(crate) fn flush() {
    if !files_on() {
        return;
    }
    let d = dir();
    let _ = std::fs::create_dir_all(&d);
    if let Ok(mut g) = WARM.try_lock() {
        if let Some(w) = g.as_mut().filter(|w| w.dirty) {
            if write_warm_tsv(&d.join(WARM_FILE), w).is_ok() {
                w.dirty = false;
            }
        }
    }
    if let Some(t) = bound_text() {
        let path = d.join("bound.tsv");
        let tmp = path.with_extension("tsv.tmp");
        if std::fs::write(&tmp, t).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
    if !LIB_BYPASSED.load(Relaxed) {
        if let Ok(mut g) = LIB.try_lock() {
            let _normal = Normal::now();
            if let Some(l) = g.as_mut() {
                for (k, p) in std::mem::take(&mut *PENDING.lock().unwrap()) {
                    store_in(l, k, &p);
                }
            }
            if let Some(l) = g.as_mut().filter(|l| l.dirty) {
                let one = ONE_AT_A_TIME.lock().unwrap();
                let mut b = vec![0u8; unsafe { l.lib.GetSerializedSize() }];
                let written = unsafe { l.lib.Serialize(&mut b) }.is_ok();
                drop(one);
                if written {
                    let mut f = l.header.to_vec();
                    f.extend_from_slice(&(l.held.len() as u64).to_le_bytes());
                    for k in &l.held {
                        f.extend_from_slice(&k.to_le_bytes());
                    }
                    f.extend_from_slice(&b);
                    let path = lib_file(&l.header);
                    let tmp = path.with_extension("bin.tmp");
                    if std::fs::write(&tmp, f).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                        l.dirty = false;
                    }
                }
            }
        }
    }
}

// ---- the start and the warm-up ----

/// At device creation: open the library, start the flusher, and warm up from the last run's list
/// when warm-up is enabled.
pub(crate) fn start(dev: &ID3D12Device) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let mut first = false;
    ONCE.call_once(|| first = true);
    // Tests drive the library themselves (a game-start test's device would warm and flush
    // into another test's folder).
    if !first || cfg!(test) {
        return;
    }
    if !files_on() {
        WARM_ENABLED.store(false, Relaxed);
        host::log!("gfx: pipeline library off (VICTORY_PIPELINE_CACHE=off): no files, no warm-up");
        return;
    }
    if let Some(m) = current_shader_marker() {
        if sync_warm_marker(&dir(), &m) {
            host::log!("gfx: pipeline warm-up list ({WARM_FILE}) cleared (shader cache marker changed; will refill this run)");
        }
    }
    *LIB.lock().unwrap() = open(dev);
    host::on_write(flush);
    std::thread::spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(30));
        flush();
    });
    let bypassed = LIB_BYPASSED.load(Relaxed);
    let warmup_env = std::env::var("VICTORY_PIPELINE_WARMUP").ok();
    let warm = warm_policy_for(warmup_env.as_deref(), bypassed);
    WARM_ENABLED.store(warm, Relaxed);
    if !warm {
        if bypassed && warmup_env.is_none() {
            host::log!("gfx: pipeline warm-up off by default (driver-managed shader cache active; zero WARM/MAP/programs/*.bin retention; set VICTORY_PIPELINE_WARMUP=1 to force)");
        } else {
            host::log!("gfx: pipeline warm-up off (VICTORY_PIPELINE_WARMUP={:?})", warmup_env.as_deref().unwrap_or("0"));
        }
        return;
    }
    let warm_path = dir().join(WARM_FILE);
    let dev = dev.clone();
    std::thread::Builder::new()
        .name("gfx pipelib warmup".into())
        .spawn(move || {
            let t = std::time::Instant::now();
            let mut entries = read_warm_entries(&warm_path);
            seed_entries(&entries);
            sort_warm_entries(&mut entries);
            let n = entries.len();
            let rows: Vec<(u128, Row)> = entries.into_iter().map(|e| (e.key, e.row)).collect();
            let (warmed, stale) = warm_up(&dev, rows);
            host::log!("gfx: pipeline warm-up: {warmed} of {n} rows rebuilt, {stale} stale, in {:.1} s", t.elapsed().as_secs_f64());
        })
        .expect("gfx pipelib warmup thread");
}

fn unhex(s: &str) -> Option<u128> {
    u128::from_str_radix(s, 16).ok()
}

struct WarmEntry {
    key: u128,
    row: Row,
    first_present: u64,
    prev_asked: u64,
}

fn read_warm_entries(p: &Path) -> Vec<WarmEntry> {
    let Ok(t) = std::fs::read_to_string(p) else { return Vec::new() };
    t.lines()
        .skip(1)
        .filter_map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            if c.len() < 8 {
                return None;
            }
            let first_present = c[2].parse::<u64>().unwrap_or(0);
            let prev_asked = c[3].parse::<u64>().unwrap_or(0);
            let stages = c[5].split(';').filter(|x| !x.is_empty()).map(|x| {
                let (o, h) = x.split_once(':')?;
                Some((usize::from_str_radix(o.trim_start_matches("0x"), 16).ok()?, unhex(h)?))
            });
            let layout = c[6].split(';').filter(|x| !x.is_empty()).map(|x| {
                let mut it = x.split(',');
                let name = it.next()?.to_string();
                let f: Vec<u32> = it.map(|v| v.parse().ok()).collect::<Option<_>>()?;
                Some((name, f.try_into().ok()?))
            });
            let stream = (0..c[7].len() / 2).map(|i| u8::from_str_radix(&c[7][2 * i..2 * i + 2], 16).ok()).collect::<Option<Vec<u8>>>()?;
            Some(WarmEntry {
                key: unhex(c[0])?,
                row: Row { compute: c[1] == "compute", root: unhex(c[4])?, stages: stages.collect::<Option<_>>()?, layout: layout.collect::<Option<_>>()?, stream },
                first_present,
                prev_asked,
            })
        })
        .collect()
}

/// Order warm-up rows by `first_present` ascending (putting rows with unknown/0 first_present
/// after known early-frame rows, preserving relative order on ties) so title/menu and early
/// world-entry PSOs land in `MAP` first.
fn sort_warm_entries(entries: &mut [WarmEntry]) {
    entries.sort_by_key(|e| (e.first_present == 0, e.first_present));
}

#[cfg(test)]
fn read_warm(p: &Path) -> Vec<(u128, Row)> {
    read_warm_entries(p).into_iter().map(|e| (e.key, e.row)).collect()
}

/// The last list's rows start this run's list (not asked yet), so they are written again; also
/// populates `REPEAT_KEYS` for keys with `prev_asked > 1`.
fn seed_entries(entries: &[WarmEntry]) {
    let mut repeats = HashSet::new();
    {
        let mut g = WARM.lock().unwrap();
        let w = g.get_or_insert_with(Default::default);
        for e in entries {
            if e.prev_asked > 1 {
                repeats.insert(e.key);
            }
            if !w.rows.contains_key(&e.key) {
                w.order.push(e.key);
                w.rows.insert(e.key, (e.row.clone(), 0, 0, e.first_present, e.prev_asked));
            }
        }
        WARM_ROWS_LIVE.store(w.rows.len(), Relaxed);
    }
    let mut rg = REPEAT_KEYS.lock().unwrap();
    let set = rg.get_or_insert_with(HashSet::new);
    set.extend(repeats);
}

#[cfg(test)]
fn seed(rows: &[(u128, Row)]) {
    let entries: Vec<WarmEntry> = rows
        .iter()
        .map(|(k, r)| WarmEntry { key: *k, row: r.clone(), first_present: 0, prev_asked: 0 })
        .collect();
    seed_entries(&entries);
}

/// Scoped `ID3D12InfoQueue` storage filter denying known-benign PSO warm-up warning IDs while
/// keeping all `ERROR` and `CORRUPTION` severities enabled. Eliminates debug-layer stack-walk
/// overhead across thousands of warm-up PSO builds.
struct WarmupInfoFilter(Option<ID3D12InfoQueue>);
impl WarmupInfoFilter {
    fn push(dev: &ID3D12Device) -> Self {
        let Ok(iq) = dev.cast::<ID3D12InfoQueue>() else { return Self(None) };
        let mut deny_ids = [
            D3D12_MESSAGE_ID(1477),
            D3D12_MESSAGE_ID(679),
            D3D12_MESSAGE_ID(680),
            D3D12_MESSAGE_ID(974),
        ];
        let mut filter = D3D12_INFO_QUEUE_FILTER::default();
        filter.DenyList.NumIDs = deny_ids.len() as u32;
        filter.DenyList.pIDList = deny_ids.as_mut_ptr();
        if unsafe { iq.PushStorageFilter(&filter) }.is_ok() {
            Self(Some(iq))
        } else {
            Self(None)
        }
    }
}
impl Drop for WarmupInfoFilter {
    fn drop(&mut self) {
        if let Some(iq) = self.0.take() {
            unsafe { iq.PopStorageFilter() };
        }
    }
}

/// Rebuild each row on worker threads at idle priority, into the map: (rebuilt, stale; stale
/// rows not asked this run leave the list). Pre-builds unique root signatures once (lock-free
/// worker lookups) and memoizes `programs/*.bin` bytes for the duration of `warm_up`.
fn warm_up(dev: &ID3D12Device, rows: Vec<(u128, Row)>) -> (u64, u64) {
    WARMUP_DONE.store(false, Relaxed);
    WARM_MAP_DRAINED_ONCE.store(false, Relaxed);
    let _info_filter = WarmupInfoFilter::push(dev);
    let (warmed, stale) = (AtomicU64::new(0), AtomicU64::new(0));
    let gone = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let d = dir();
    // Pre-create all unique root signatures once before the worker loop so workers do lock-free
    // HashMap lookups with zero mutex contention.
    let mut roots: HashMap<u128, ID3D12RootSignature> = HashMap::new();
    let mut unique_roots: HashSet<u128> = HashSet::new();
    for (_, row) in &rows {
        if unique_roots.insert(row.root) {
            if let Ok(blob) = std::fs::read(d.join("roots").join(format!("{}.bin", hex(row.root)))) {
                if let Ok(r) = crate::errors_expected(|| unsafe { dev.CreateRootSignature::<ID3D12RootSignature>(0, &blob) }) {
                    root_made(r.as_raw() as usize, &blob);
                    roots.insert(row.root, r);
                }
            }
        }
    }
    let progs_cache: std::sync::RwLock<HashMap<u128, Option<std::sync::Arc<[u8]>>>> = std::sync::RwLock::new(HashMap::new());
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = (cpus / 2).clamp(2, 8);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| {
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
                }
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some((key, row)) = rows.get(i) else { break };
                    // A refused rebuild is a stale row, not a debug-layer stop.
                    match crate::errors_expected(|| rebuild(dev, &d, &roots, &progs_cache, *key, row)) {
                        Some(p) => {
                            WARMED.hit();
                            warmed.fetch_add(1, Relaxed);
                            keep_warmed(*key, &p);
                        }
                        None => {
                            STALE.hit();
                            stale.fetch_add(1, Relaxed);
                            gone.lock().unwrap().push(*key);
                        }
                    }
                }
            });
        }
    });
    drop(progs_cache);
    drop(roots);
    let gone: HashSet<u128> = gone.into_inner().unwrap().into_iter().collect();
    if !gone.is_empty() {
        if let Some(w) = WARM.lock().unwrap().as_mut() {
            w.rows.retain(|k, r| !gone.contains(k) || r.2 > 0);
            let rows = &w.rows;
            w.order.retain(|k| rows.contains_key(k));
            w.dirty = true;
            WARM_ROWS_LIVE.store(w.rows.len(), Relaxed);
        }
    }
    WARMUP_DONE.store(true, Relaxed);
    (warmed.into_inner(), stale.into_inner())
}

fn load_program_cached(
    d: &Path,
    cache: &std::sync::RwLock<HashMap<u128, Option<std::sync::Arc<[u8]>>>>,
    h: u128,
) -> Option<std::sync::Arc<[u8]>> {
    if let Some(hit) = cache.read().unwrap().get(&h) {
        return hit.clone();
    }
    let bytes: Option<std::sync::Arc<[u8]>> = std::fs::read(d.join("programs").join(format!("{}.bin", hex(h)))).ok().map(Into::into);
    let mut w = cache.write().unwrap();
    w.entry(h).or_insert_with(|| bytes).clone()
}

/// One row's pipeline, made again from its files: from the library, or made and stored.
fn rebuild(
    dev: &ID3D12Device,
    d: &Path,
    roots: &HashMap<u128, ID3D12RootSignature>,
    progs_cache: &std::sync::RwLock<HashMap<u128, Option<std::sync::Arc<[u8]>>>>,
    key: u128,
    row: &Row,
) -> Option<ID3D12PipelineState> {
    let root = roots.get(&row.root)?.clone();
    let progs: Vec<std::sync::Arc<[u8]>> = row.stages.iter().map(|(_, h)| load_program_cached(d, progs_cache, *h)).collect::<Option<_>>()?;
    if row.compute {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root)),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: progs[0].as_ptr() as *const _, BytecodeLength: progs[0].len() },
            ..Default::default()
        };
        let p = match load(key, |l, n| unsafe { l.LoadComputePipeline::<_, ID3D12PipelineState>(n, &desc) }) {
            Some(p) => Some(p),
            None => unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.ok().inspect(|p| store(key, p)),
        };
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        return p;
    }
    // The stream's pointers put back: the root, each program, the input layout.
    let mut s = row.stream.clone();
    if s.len() < LAYOUT_COUNT + 4 {
        return None;
    }
    s[ROOT_PTR..ROOT_PTR + 8].copy_from_slice(&(root.as_raw() as u64).to_le_bytes());
    for ((f, _), b) in row.stages.iter().zip(&progs) {
        s[*f..*f + 8].copy_from_slice(&(b.as_ptr() as u64).to_le_bytes());
    }
    let names: Vec<std::ffi::CString> = row.layout.iter().map(|(n, _)| std::ffi::CString::new(n.as_str()).unwrap_or_default()).collect();
    let mut elements = vec![0u8; row.layout.len() * ELEMENT];
    for (i, ((_, f), nm)) in row.layout.iter().zip(&names).enumerate() {
        let e = &mut elements[i * ELEMENT..(i + 1) * ELEMENT];
        e[..8].copy_from_slice(&(nm.as_ptr() as u64).to_le_bytes());
        for (k, v) in f.iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
    }
    if !row.layout.is_empty() {
        s[LAYOUT_PTR..LAYOUT_PTR + 8].copy_from_slice(&(elements.as_ptr() as u64).to_le_bytes());
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: s.len(), pPipelineStateSubobjectStream: s.as_mut_ptr() as *mut _ };
    let p = match load(key, |l, n| unsafe { l.LoadPipeline::<_, ID3D12PipelineState>(n, &desc) }) {
        Some(p) => Some(p),
        None => {
            let dev2: ID3D12Device2 = dev.cast().ok()?;
            unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(&desc) }.ok().inspect(|p| store(key, p))
        }
    };
    drop(root);
    p
}

// ---- the prebuild ----

/// Set while the prebuild runs: a store waits for the library's lock (the game's try-lock would
/// park tens of thousands of live pipelines for the flusher).
static PREBUILDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn prebuilding() -> bool {
    PREBUILDING.load(std::sync::atomic::Ordering::Relaxed)
}

/// The keys the prebuild made (not loaded): written beside the library as `prebuild-made.txt`.
static PREBUILD_MADE: Mutex<Vec<u128>> = Mutex::new(Vec::new());
fn made_in_prebuild(key: u128) {
    if prebuilding() {
        PREBUILD_MADE.lock().unwrap().push(key);
    }
}

/// One recorded description (`<run>.pipelines.tsv`, programs.rs `describe`): the game's stream
/// with its pointers zeroed, each stage's container (name, digest, hash), the input layout.
struct Description {
    root_key: u64,
    stages: Vec<(String, [u8; 16], String)>,
    layout: Vec<Element>,
    stream: Vec<u8>,
}

/// One description per pipeline: a run's first column hashes the stream with its padding, so
/// the same pipeline comes back under many keys (85 lists, 2,437,666 rows, 56,675 pipelines);
/// rows are told apart by their fields with the padding zeroed.
fn read_descriptions(lists: &[PathBuf], seen: &mut HashSet<u128>) -> Vec<Description> {
    let mut out = Vec::new();
    for p in lists {
        let Ok(t) = std::fs::read_to_string(p) else {
            host::log!("gfx: prebuild: {} not read", p.display());
            continue;
        };
        for l in t.lines().skip(1) {
            let c: Vec<&str> = l.split('\t').collect();
            if c.len() < 6 {
                continue;
            }
            let stages = c[3].split(';').filter(|x| !x.is_empty()).filter_map(|x| {
                let mut it = x.split(':');
                let (name, d, h) = (it.next()?, it.next()?, it.next()?);
                let d: [u8; 16] = (0..16).map(|i| u8::from_str_radix(d.get(2 * i..2 * i + 2)?, 16).ok()).collect::<Option<Vec<u8>>>()?.try_into().ok()?;
                Some((name.to_string(), d, h.to_string()))
            });
            let layout = c[4].split(';').filter(|x| !x.is_empty()).filter_map(|x| {
                let mut it = x.split(',');
                let name = it.next()?.to_string();
                let f: Vec<u32> = it.map(|v| v.parse().ok()).collect::<Option<_>>()?;
                Some((name, f.try_into().ok()?))
            });
            let stream = (0..c[5].len() / 2).map(|i| u8::from_str_radix(&c[5][2 * i..2 * i + 2], 16).ok()).collect::<Option<Vec<u8>>>().map(|mut s| {
                if s.len() >= 0x2b0 {
                    for r in padding() {
                        s[r].fill(0);
                    }
                }
                s
            });
            let fresh = stream.as_ref().is_some_and(|s| seen.insert(hash(&[c[2].as_bytes(), b"\t", c[3].as_bytes(), b"\t", c[4].as_bytes(), b"\t", s].concat())));
            if !fresh {
                continue;
            }
            if let (Some(root_key), Some(stream)) = (u64::from_str_radix(c[2], 16).ok(), stream) {
                out.push(Description { root_key, stages: stages.collect(), layout: layout.collect(), stream });
            }
        }
    }
    out
}

/// The game's own pipeline list (X-684/685: platform:/shaders/v2.d3d12PipelineCache, the shader
/// cache's `index.tsv`: key, code, stage, code bytes, layout bytes, uses, layout hash, records):
/// the container of every compute record (stage 7: what slot 67 makes), and each graphics
/// record's containers (stages 0-6).
struct Store {
    compute: Vec<String>,
    graphics: HashMap<u64, Vec<String>>,
}

fn read_store(text: &str) -> Store {
    let mut st = Store { compute: Vec::new(), graphics: HashMap::new() };
    let mut seen = HashSet::new();
    for l in text.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 8 || f[6] == "-" {
            continue;
        }
        if f[2] == "7" {
            if seen.insert(f[6]) {
                st.compute.push(f[6].to_string());
            }
        } else {
            for r in f[7].split(',').filter_map(|r| u64::from_str_radix(r, 16).ok()) {
                st.graphics.entry(r).or_default().push(f[6].to_string());
            }
        }
    }
    st
}

/// The store's graphics records whose every container a recorded description names (their
/// programs have been seen made through slot 86), and the ids of the rest, sorted.
fn store_cover(st: &Store, rows: &[Description]) -> (usize, Vec<u64>) {
    let named: HashSet<&str> = rows.iter().flat_map(|d| d.stages.iter().map(|s| s.2.as_str())).collect();
    let mut rest: Vec<u64> = st.graphics.iter().filter(|(_, hs)| !hs.iter().all(|h| named.contains(h.as_str()))).map(|(&r, _)| r).collect();
    rest.sort();
    (st.graphics.len() - rest.len(), rest)
}

/// The card's own memory in use by this process (DXGI's local segment).
fn card_in_use(dev: &ID3D12Device) -> u64 {
    (|| unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let a: IDXGIAdapter3 = f.EnumAdapterByLuid(dev.GetAdapterLuid()).ok()?;
        let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i).ok()?;
        Some(i.CurrentUsage)
    })()
    .unwrap_or(0)
}

/// The program stages' places in the game's stream (programs.rs STAGES: {type, pointer, length}).
fn stage_place(name: &str) -> Option<usize> {
    Some(match name {
        "VS" => 0x10,
        "PS" => 0x28,
        "DS" => 0x40,
        "HS" => 0x58,
        "GS" => 0x70,
        _ => return None,
    })
}

/// The prebuild, before the game ever starts (`victory-prebuild`): every description the lists
/// hold, replayed through gfx's own pipeline path (`programs::make` / `make_compute`, the game's
/// calls' code) on all cores, so each pipeline is built under the very key a run asks for, then
/// stored in this cache's library (`cache_dir/pipelines`). The containers come from the shader
/// cache (`shader/containers/<hash>.dxbc`), checked against the recorded digest. Needs the
/// engine path (`VICTORY_SHADERS=engine`: the lifter's pipelines take the game's root signature)
/// and a diag build with `VICTORY_MISSING_PROGRAMS=skip` (a refused description is counted).
/// Takes a description out of the prebuild's in-flight table when its build ends, however it ends.
struct Out<'a>(&'a Mutex<HashMap<usize, (std::time::Instant, bool, u32)>>, usize);
impl Drop for Out<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().remove(&self.1);
    }
}

pub(crate) fn prebuild(dev: &ID3D12Device, lists: &[PathBuf]) -> (String, bool) {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    if !crate::engine::on() {
        return ("prebuild: VICTORY_SHADERS=engine is required (the lifter's pipelines need the game's root signatures)".into(), false);
    }
    if std::env::var_os("VICTORY_RUN").is_some() {
        return ("prebuild: VICTORY_RUN is set: the replay would write over that run's pipelines.tsv".into(), false);
    }
    PREBUILDING.store(true, Relaxed);
    let t0 = std::time::Instant::now();
    let single_thread = std::env::var("VICTORY_PREBUILD_THREADS").as_deref() == Ok("1");
    let popup_title = if single_thread {
        "Please wait — isolating driver pipeline"
    } else {
        "Please wait — building pipelines"
    };
    let popup = host::progress::Popup::open(popup_title, "Reading recorded pipeline lists...");
    *LIB.lock().unwrap() = open(dev);
    if let Some(m) = current_shader_marker() {
        if sync_warm_marker(&dir(), &m) {
            host::log!("gfx: prebuild: cleared stale {WARM_FILE} (shader cache marker changed)");
        }
    }
    let bypassed = LIB_BYPASSED.load(Relaxed);
    let held_before = LIB.lock().unwrap().as_ref().map_or(0, |l| l.held.len());
    let mut rows = read_descriptions(lists, &mut HashSet::new());
    if bypassed {
        host::log!("gfx: prebuild: {} descriptions read in {:.1} s; warming driver-managed shader cache in parallel (pipeline library bypassed)", rows.len(), t0.elapsed().as_secs_f64());
    } else {
        host::log!("gfx: prebuild: {} descriptions read in {:.1} s; the library holds {held_before}", rows.len(), t0.elapsed().as_secs_f64());
    }
    let native_shader = host::paths::cache_dir().join("shader");
    let containers = native_shader.join("containers");
    let native_index = native_shader.join("index.tsv");
    if !containers.is_dir() || !native_index.is_file() {
        host::log!(
            "gfx: prebuild: {} or {} missing (run `shader-tool extract` and `shader-tool containers` into VICTORY_CACHE, or scripts/build-cache.ps1)",
            containers.display(),
            native_index.display()
        );
    }
    // The game's own list: every compute record's container, as slot 67 makes it (the engine
    // program and its root signature; no run needed), beside the descriptions' compute ones.
    let store = read_store(&std::fs::read_to_string(&native_index).unwrap_or_default());
    let (covered, uncovered) = store_cover(&store, &rows);
    let _ = std::fs::write(dir().join("prebuild-store-uncovered.txt"), uncovered.iter().map(|r| format!("{r:016x}\n")).collect::<String>());
    let described: HashSet<String> = rows.iter().filter(|d| d.stages.len() == 1 && d.stages[0].0 == "CS").map(|d| d.stages[0].2.clone()).collect();
    let (mut store_compute, mut store_missing) = (0, 0);
    for h in store.compute.iter().filter(|h| !described.contains(*h)) {
        match std::fs::read(containers.join(format!("{h}.dxbc"))).ok().and_then(|b| b.get(4..20).map(|d| <[u8; 16]>::try_from(d).unwrap())) {
            Some(digest) => {
                rows.push(Description { root_key: 0, stages: vec![("CS".into(), digest, h.clone())], layout: Vec::new(), stream: Vec::new() });
                store_compute += 1;
            }
            None => store_missing += 1,
        }
    }
    host::log!(
        "gfx: prebuild: the store: {} compute records' containers ({store_compute} not in the descriptions, added; {store_missing} with no container in the cache); {} graphics records, {covered} with every program in a description, {} not (prebuild-store-uncovered.txt)",
        store.compute.len(),
        store.graphics.len(),
        uncovered.len()
    );
    let cache: Mutex<HashMap<String, Option<std::sync::Arc<Vec<u8>>>>> = Mutex::new(HashMap::new());
    let container = |hash: &str, digest: &[u8; 16]| -> Option<std::sync::Arc<Vec<u8>>> {
        if let Some(c) = cache.lock().unwrap().get(hash) {
            return c.clone();
        }
        let c = std::fs::read(containers.join(format!("{hash}.dxbc"))).ok().filter(|b| b.get(4..20) == Some(&digest[..])).map(std::sync::Arc::new);
        cache.lock().unwrap().insert(hash.to_string(), c.clone());
        c
    };
    let (made0, loaded0, unkeyed0, miss0) = (MADE.get(), LOADED.get(), UNKEYED.get(), LOAD_MISSES.get());
    let (built, refused, no_container) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let next = AtomicUsize::new(0);
    // VICTORY_PREBUILD_THREADS=<n>: the builders (default: one per processor). With 1, every
    // description is named before its build, so the last one named is the one a driver fault or
    // a build that never ends belongs to.
    let workers = std::env::var("VICTORY_PREBUILD_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let name_each = workers == 1;
    // VICTORY_PREBUILD_SKIP=<file>: program hashes, one a line, whose descriptions are left out
    // and counted: programs this card's driver faults on or never ends compiling (found with
    // VICTORY_PREBUILD_THREADS=1; the same programs fault in a run).
    let skip: HashSet<String> = std::env::var_os("VICTORY_PREBUILD_SKIP").and_then(|f| std::fs::read_to_string(f).ok()).map(|t| t.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()).unwrap_or_default();
    // VICTORY_PREBUILD_ONLY=<file>: program hashes, one a line: only the descriptions naming one
    // of them are built (to try a program the driver's compiler faulted on, alone, in a process
    // of its own).
    let only: HashSet<String> = std::env::var_os("VICTORY_PREBUILD_ONLY").and_then(|f| std::fs::read_to_string(f).ok()).map(|t| t.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()).unwrap_or_default();
    let skipped = AtomicU64::new(0);
    let mut marks = Mutex::new(Vec::new());
    // VICTORY_PREBUILD_HOLD=1: every pipeline built is held to the end and the card memory in use
    // is read before and after (what the driver keeps on the card per pipeline the game holds).
    let hold = std::env::var("VICTORY_PREBUILD_HOLD").as_deref() == Ok("1");
    let held_now: Mutex<Vec<ID3D12PipelineState>> = Mutex::new(Vec::new());
    let card_before = card_in_use(dev);
    let t1 = std::time::Instant::now();
    // The descriptions being built now and since when: one whose build has not ended in 10 s is
    // named once (a compile that never ends holds its worker for good, here and in a run).
    let total_rows = rows.len() as u64;
    popup.update(
        popup_title,
        &host::progress::format_progress("Compiling pipelines", 0, total_rows, 0),
        0,
        total_rows,
    );
    let in_flight: Mutex<HashMap<usize, (std::time::Instant, bool, u32)>> = Mutex::new(HashMap::new());
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|sc| {
        sc.spawn(|| {
            let mut ticks = 0u64;
            while !done.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(500));
                ticks += 1;
                let processed = built.load(Relaxed) + refused.load(Relaxed) + no_container.load(Relaxed) + skipped.load(Relaxed);
                let elapsed = t1.elapsed().as_secs();
                popup.update(
                    popup_title,
                    &host::progress::format_progress("Compiling pipelines", processed, total_rows, elapsed),
                    processed,
                    total_rows,
                );
                if ticks % 20 == 0 && total_rows > 0 {
                    let pct = (processed.min(total_rows) * 100) / total_rows;
                    host::log!("gfx: prebuild: progress {processed}/{total_rows} ({pct}%, {elapsed}s)");
                }
                for (i, (since, said, tid)) in in_flight.lock().unwrap().iter_mut() {
                    if !*said && since.elapsed().as_secs() >= 10 {
                        *said = true;
                        let d = &rows[*i];
                        host::log!("gfx: prebuild: description {i} not built in 10 s: root key {:016x}, stages {}", d.root_key, d.stages.iter().map(|(n, _, h)| format!("{n}:{h}")).collect::<Vec<_>>().join(" "));
                        host::log!("gfx: prebuild:   its thread {tid}: {}", host::thread_stack(*tid, 28).unwrap_or_default());
                    }
                }
            }
        });
        let work = || {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(d) = rows.get(i) else { break };
                if !only.is_empty() && !d.stages.iter().any(|(_, _, h)| only.contains(h)) {
                    continue;
                }
                if d.stages.iter().any(|(_, _, h)| skip.contains(h)) {
                    skipped.fetch_add(1, Relaxed);
                    host::log!("gfx: prebuild: description {i} left out (VICTORY_PREBUILD_SKIP names one of its programs): {}", d.stages.iter().map(|(n, _, h)| format!("{n}:{h}")).collect::<Vec<_>>().join(" "));
                    continue;
                }
                in_flight.lock().unwrap().insert(i, (std::time::Instant::now(), false, unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }));
                let _out = Out(&in_flight, i);
                if name_each {
                    host::log!("gfx: prebuild: building {i}: root key {:016x}, stages {}", d.root_key, d.stages.iter().map(|(n, _, h)| format!("{n}:{h}")).collect::<Vec<_>>().join(" "));
                }
                let progs: Option<Vec<(String, std::sync::Arc<Vec<u8>>)>> = d.stages.iter().map(|(n, dg, h)| Some((n.clone(), container(h, dg)?))).collect();
                let Some(progs) = progs else {
                    no_container.fetch_add(1, Relaxed);
                    continue;
                };
                let made = if progs.len() == 1 && progs[0].0 == "CS" {
                    crate::errors_expected(|| crate::programs::make_compute(dev, &progs[0].1, None, d.root_key)).ok()
                } else {
                    let mut s = d.stream.clone();
                    if s.len() < LAYOUT_COUNT + 4 || progs.iter().any(|(n, _)| stage_place(n).is_none()) {
                        refused.fetch_add(1, Relaxed);
                        continue;
                    }
                    for (n, c) in &progs {
                        let at = stage_place(n).unwrap();
                        s[at + 8..at + 16].copy_from_slice(&(c.as_ptr() as u64).to_le_bytes());
                        s[at + 16..at + 24].copy_from_slice(&(c.len() as u64).to_le_bytes());
                    }
                    let names: Vec<std::ffi::CString> = d.layout.iter().map(|(n, _)| std::ffi::CString::new(n.as_str()).unwrap_or_default()).collect();
                    let mut elements = vec![0u8; d.layout.len() * ELEMENT];
                    for (k, ((_, f), nm)) in d.layout.iter().zip(&names).enumerate() {
                        let e = &mut elements[k * ELEMENT..(k + 1) * ELEMENT];
                        e[..8].copy_from_slice(&(nm.as_ptr() as u64).to_le_bytes());
                        for (j, v) in f.iter().enumerate() {
                            e[8 + 4 * j..12 + 4 * j].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    if !d.layout.is_empty() {
                        s[LAYOUT_PTR..LAYOUT_PTR + 8].copy_from_slice(&(elements.as_ptr() as u64).to_le_bytes());
                    }
                    let res = crate::errors_expected(|| crate::programs::make(dev, &s, std::ptr::null_mut(), d.root_key)).ok();
                    if res.is_some() {
                        if let Some(fade) = crate::programs::take_fade() {
                            let _ = crate::errors_expected(|| fade.make_on(dev));
                        }
                    } else {
                        let _ = crate::programs::take_fade();
                    }
                    let _ = crate::programs::take_engine();
                    let _ = crate::programs::take_variants();
                    let _ = crate::programs::take_bounded();
                    let _ = crate::programs::take_programs();
                    res
                };
                let ok = made.is_some();
                if let (Some(p), true) = (made, hold) {
                    held_now.lock().unwrap().push(p);
                }
                if ok {
                    let n = built.fetch_add(1, Relaxed) + 1;
                    // The library written as the work goes: a driver fault later loses at most
                    // these (the next prebuild loads what was written).
                    if !bypassed && n % 200 == 0 {
                        flush();
                    }
                    if n % 1000 == 0 {
                        marks.lock().unwrap().push((n, t1.elapsed().as_secs_f64()));
                    }
                } else {
                    refused.fetch_add(1, Relaxed);
                    if workers == 1 {
                        let reason = unsafe { dev.GetDeviceRemovedReason() };
                        if reason.is_err() {
                            host::log!("CRASH prebuild: device removed ({reason:?})");
                            eprintln!("CRASH prebuild: device removed ({reason:?})");
                            std::process::exit(3);
                        }
                    }
                }
            })
        };
        let hs: Vec<_> = (0..workers).map(|_| work()).collect();
        for h in hs {
            let _ = h.join();
        }
        done.store(true, Relaxed);
    });
    let removed = unsafe { dev.GetDeviceRemovedReason() };
    let build_s = t1.elapsed().as_secs_f64();
    host::log!("gfx: prebuild: {} descriptions left out by VICTORY_PREBUILD_SKIP ({} programs named)", skipped.load(Relaxed), skip.len());
    if hold {
        let n = held_now.lock().unwrap().len();
        let after = card_in_use(dev);
        host::log!("gfx: prebuild: card memory in use {} MB before, {} MB holding {n} pipelines ({:.1} MB per thousand)", card_before >> 20, after >> 20, (after.saturating_sub(card_before) >> 20) as f64 * 1000.0 / n.max(1) as f64);
        held_now.lock().unwrap().clear();
        host::log!("gfx: prebuild: card memory in use {} MB with them let go", card_in_use(dev) >> 20);
    }
    if bypassed {
        host::log!("gfx: prebuild: built in {build_s:.1} s; flushing metadata (pipeline library bypassed)");
    } else {
        host::log!("gfx: prebuild: built in {build_s:.1} s; writing the library");
    }
    let made_keys: String = PREBUILD_MADE.lock().unwrap().iter().map(|k| hex(*k) + "\n").collect();
    let _ = std::fs::write(dir().join("prebuild-made.txt"), made_keys);
    popup.update(popup_title, "Saving pipeline cache to disk...", total_rows, total_rows);
    let t2 = std::time::Instant::now();
    flush();
    let flush_s = t2.elapsed().as_secs_f64();
    if bypassed {
        host::log!("gfx: prebuild: metadata flushed in {flush_s:.1} s (pipeline library bypassed)");
    } else {
        host::log!("gfx: prebuild: library written in {flush_s:.1} s");
    }
    let held = LIB.lock().unwrap().as_ref().map_or(0, |l| l.held.len());
    let size = LIB.lock().unwrap().as_ref().and_then(|l| std::fs::metadata(lib_file(&l.header)).ok()).map_or(0, |m| m.len());
    let (made, loaded, unkeyed, misses) = (MADE.get() - made0, LOADED.get() - loaded0, UNKEYED.get() - unkeyed0, LOAD_MISSES.get() - miss0);
    let marks = std::mem::take(marks.get_mut().unwrap());
    let per_k: Vec<String> = marks.windows(2).map(|w| format!("{:.1}", w[1].1 - w[0].1)).collect();
    PREBUILDING.store(false, Relaxed);
    let removed_note = if removed.is_err() {
        host::log!("gfx: prebuild: device removed ({removed:?}) during build");
        format!("\n  DEVICE REMOVED: {removed:?}")
    } else {
        String::new()
    };
    let flush_part = if bypassed {
        format!("flush {flush_s:.1} s (library bypassed)")
    } else {
        format!("library write {flush_s:.1} s")
    };
    let cache_line = if bypassed {
        "cache: driver-managed shader cache (pipeline library bypassed; parallel creates)".to_string()
    } else {
        format!("library: {held_before} keys before, {held} after, {:.1} MB", size as f64 / 1048576.0)
    };
    (format!(
        "prebuild: {} descriptions from {} lists on {workers} threads, engine cache {}\n  built {} (made {made}, loaded from the library {loaded}), refused {}, container missing {}, unkeyed {unkeyed}, held but refused at load {misses}\n  build {build_s:.1} s ({:.1} s per thousand), {flush_part}, total {:.1} s\n  {cache_line}\n  seconds per thousand, in order: {}{removed_note}",
        rows.len(),
        lists.len(),
        crate::engine::dir().display(),
        built.load(Relaxed),
        refused.load(Relaxed),
        no_container.load(Relaxed),
        build_s * 1000.0 / built.load(Relaxed).max(1) as f64,
        t0.elapsed().as_secs_f64(),
        per_k.join(" "),
    ), removed.is_ok())
}

#[cfg(test)]
mod tests;
