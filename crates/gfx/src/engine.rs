//! The xlate engine's programs (Decision 9): every game container translated offline into
//! `<engine cache>\shader\dxil\<digest>.dxil` with a `.bind` that says what the program expects
//! the host to bind (the old translator's contract, top of crates/xlate/src/emit/mod.rs, in lane
//! D's text form). This file is the gfx side: which programs, and the root signature each
//! pipeline of them gets.
//!
//! - **Choice, per run:** `VICTORY_SHADERS=engine` makes every pipeline from engine programs;
//!   `lifter` (the default) keeps lane D's lifter cache. Not per pipeline: the two read views in
//!   different forms from the same game slots (the lifter raw views with a remainder, the engine
//!   real constant-buffer views and the title's buffer views), so one run serves one form. A
//!   pipeline with a stage the engine lacks is skipped and counted.
//! - **Lookup:** the container's digest; lane A's override folder first, then the engine cache.
//! - **Root signature, per pipeline,** from its stages' `.bind`: user data as 32-bit root
//!   constants at b0 in space 0 (one parameter per stage, that stage's visibility), the slot
//!   table at t255 in space 1, the title's root views at b/t/u<i> in space 1 (i the title's root
//!   parameter index), immediate samplers as static samplers s<n> in space 0 (the stage's
//!   visibility), and both heaps indexed directly.

pub(crate) mod contract;

use std::collections::{HashMap, HashSet, VecDeque};
use crate::places::{self, Slot, DWORDS};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

static ENGINE_PIPELINES: host::Counter = host::Counter::new("gfx: pipelines made from engine programs (VICTORY_SHADERS=engine)");
static ENGINE_MISSING: host::Counter = host::Counter::new("gfx: containers with no engine program in the cache (each once; its pipelines are skipped)");
static BIND_REFUSED: host::Counter = host::Counter::new("gfx: engine programs whose binding (.bind) gfx refuses (named in the log)");
static PAIRS_USED: host::Counter = host::Counter::new("gfx: mesh pipelines made with lane G's mesh-pixel pairs");
static PACKED_PAIRED: host::Counter = host::Counter::new("gfx: pipelines refused: a packed mesh program drawn with a pixel program (lane G: none expected)");
static MESH_FORM: host::Counter = host::Counter::new("gfx: pipelines skipped: an engine program whose form is not its place's (vertex, mesh, pixel)");
static OVERRIDES_USED: host::Counter = host::Counter::new("gfx: engine programs taken from the override folder");

#[cfg(test)]
thread_local! {
    /// Tests: this thread runs as an engine run with the cache's raw twins (`raw_views`), whatever
    /// the switches say (the slot table and the view makers' engine forms).
    pub(crate) static TEST_ENGINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VICTORY_SHADERS=engine`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    {
        if TEST_ENGINE.get() {
            return true;
        }
        return matches!(std::env::var("VICTORY_SHADERS").as_deref(), Ok("engine" | "auto"));
    }
    #[cfg(not(test))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| match std::env::var("VICTORY_SHADERS").as_deref() {
            Ok("lifter") => false,
            Ok("auto") => {
                host::log!("gfx: VICTORY_SHADERS=auto runs as engine: the choice is per run (engine.rs says why)");
                true
            }
            _ => true,
        })
    }
}

/// Read only the first line of a text file without reading the entire file into memory
/// (e.g. a 20+ MiB `index.tsv` whose settings header sits on line 1).
pub(crate) fn first_line(path: &std::path::Path) -> String {
    use std::io::BufRead;
    let Ok(f) = std::fs::File::open(path) else { return String::new() };
    let mut line = String::new();
    let _ = std::io::BufReader::new(f).read_line(&mut line);
    while line.ends_with(['\n', '\r']) {
        line.pop();
    }
    line
}

/// The engine cache's shader folder and cached line 1 of its `index.tsv`.
fn dir_and_header() -> &'static (std::path::PathBuf, String) {
    static D: OnceLock<(std::path::PathBuf, String)> = OnceLock::new();
    D.get_or_init(|| {
        let d = host::paths::engine_cache_dir().join("shader");
        let first = first_line(&d.join("index.tsv"));
        let has = |w: &str| first.split('\t').any(|x| x == w);
        let req_runtime = format!("runtime={}", xlate::RUNTIME_ID);
        let req_ver = format!("xlate={}", xlate::TRANSLATOR_VERSION);
        if !cfg!(test) && !(has("engine=container") && has("slot_remap=1") && has(&req_runtime) && has(&req_ver)) {
            host::log!(
                "gfx: incompatible or legacy engine shader cache at {} (first line {:?}; requires engine=container, {req_runtime}, {req_ver}, slot_remap=1). Shaders from previous Victory projects are incompatible — rebuild with .\\scripts\\build-cache.ps1 -RtFastMiss",
                d.display(),
                first
            );
            host::stop!("gfx: incompatible or legacy engine shader cache (rebuild with scripts/build-cache.ps1)");
        }
        (d, first)
    })
}

/// The engine cache's shader folder (`host::paths::engine_cache_dir()\shader`).
/// Its `index.tsv` line 1 MUST carry `engine=container`, `slot_remap=1`,
/// `runtime=native-runtime-amd`, and the matching `xlate=<version>` so caches from legacy/other
/// Victory projects can never cross-pollinate this fork.
pub(crate) fn dir() -> std::path::PathBuf {
    dir_and_header().0.clone()
}

/// Cached line 1 of the engine shader cache's `index.tsv` (read once via `first_line`).
pub(crate) fn index_header() -> &'static str {
    &dir_and_header().1
}

/// Renderer port 5 (the cache's marker `port_cbv=1`, lane D): programs read constant buffers as
/// raw bytes, a table's through the raw twin of its slot (the slot table's second remap run), a
/// root one as a root SRV at the title's address. gfx makes constant-buffer views raw views of
/// the title's bytes (16-byte lines, as the console takes them) and maps each twin to its slot's
/// own host slot.
pub(crate) fn port_cbv() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| on() && index_header().split('\t').any(|x| x == "port_cbv=1"))
}

/// The cache's raw twins (its marker `raw_views=2097152`, xlate `raw_twin`): a program reads every
/// buffer it reads as raw bytes through a table or from the heap at the twin of its slot, the
/// slot table's second remap run. gfx makes the twin of a slot whose view is not raw a raw view of
/// the same bytes (views.rs), so the slot's own view keeps the title's form for the programs that
/// read it typed or structured.
pub(crate) fn raw_twins() -> bool {
    #[cfg(test)]
    if TEST_ENGINE.get() {
        return true;
    }
    static R: OnceLock<bool> = OnceLock::new();
    *R.get_or_init(|| {
        let needle = format!("raw_views={ENTRIES}");
        on() && index_header().split('\t').any(|x| x == needle)
    })
}

/// The slot table has the twin run (port 5's constant buffers, or the raw twins).
#[inline]
fn twin_run() -> bool {
    #[cfg(test)]
    return port_cbv() || raw_twins();
    #[cfg(not(test))]
    {
        static TR: AtomicU8 = AtomicU8::new(0);
        let v = TR.load(Relaxed);
        if v != 0 {
            return v == 2;
        }
        let r = port_cbv() || raw_twins();
        TR.store(if r { 2 } else { 1 }, Relaxed);
        r
    }
}

/// One user-data dword: its place, and the root parameter (and dword in it) that fills it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct User {
    pub dword: u32,
    pub param: u8,
    pub kind: UserKind,
    pub in_param: u32,
}

/// What a user dword holds.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum UserKind {
    /// The title's 32-bit constants of the parameter, dword `in_param`.
    Constants,
    /// A descriptor table: its first descriptor's byte offset in its heap in the console's
    /// sizes (index x 32 for views, x 16 for samplers).
    Table,
    /// The number of the dispatch's first thread group in x (the engine's group base, 0x107):
    /// the PC dispatches at most 65,535 groups, so a larger dispatch runs in parts.
    GroupBase,
    /// The title address of the buffer view at byte `in_param` x 4 of the parameter's table
    /// (the engine's view address, 0x101 low dword, 0x102 the bits from 32 up).
    ViewAddress { high: bool },
    /// The list's screen-door mask (slot 142; the engine's quad mask, 0x10c low dword, 0x10d
    /// high), read by the fade form of a pixel program.
    QuadMask { high: bool },
    /// Title memory by address (0x100; memdir.rs): `in_param` 0 the view heap index of view 0,
    /// 1 the views valid for this bind, 2 a program tag.
    MemoryBase,
    /// The colour targets the console exports as FP16_ABGR, bit n for target n (the engine's
    /// 0x10e, lane D's X-680 round-toward-zero).
    Fp16Targets,
    /// Lane D's USER_DISPATCH_THREADS (0x10f): `in_param` 0..2 the thread counts of a DispatchX
    /// in threads (X-699), u32::MAX for any other dispatch (all run).
    DispatchThreads,
    /// Lane G's USER_ROOT_LIMIT (0x110): the bytes behind the root view at title root parameter
    /// `param`, to the end of its home (0: none; the view is then the sink buffer).
    RootLimit,
}

/// What a program reads through one binding (a `view` line, lanes D and G): the contract check's
/// expectation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Expect {
    /// The title root parameter (a table's, or the root view's own number).
    pub param: u8,
    pub entry: Entry,
    pub access: Access,
    /// Direct3D 12's view dimension for a texture (2 tex1d .. 10 cubearray), else 1 (a buffer).
    pub dim: u32,
    pub form: Form,
    /// Bytes an element (0: unknown or raw).
    pub elem: u32,
    /// The most bytes from the view's start the program touches, where static (0: not static).
    pub reach: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Entry {
    /// Index in the parameter's descriptor table (iew entry: byte offset / 32).
    Table(u32),
    Root,
    /// Picked from the heap by a value in data.
    Heap,
    /// Picked from the parameter's table at an offset the program computes (lane D).
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Access {
    Srv,
    Uav,
    Cbv,
}

/// A buffer's form (Texture for a texture).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Form {
    Raw,
    Typed,
    Structured,
    Texture,
}

fn expect(w: &[&str], line: &str) -> Result<Expect, String> {
    let bad = || format!("bad line {line:?}");
    let n = |i: usize| w.get(i).and_then(|x| x.parse::<u32>().ok()).ok_or_else(bad);
    let entry = match w.get(2).copied() {
        Some("root") => Entry::Root,
        Some("heap") => Entry::Heap,
        Some("any") => Entry::Any,
        _ => Entry::Table(n(2)?),
    };
    let access = match w.get(3).copied() {
        Some("srv") => Access::Srv,
        Some("uav") => Access::Uav,
        Some("cbv") => Access::Cbv,
        _ => return Err(bad()),
    };
    let (form, dim) = match w.get(4).copied() {
        Some("raw") => (Form::Raw, 1),
        Some("typed") => (Form::Typed, 1),
        Some("structured") => (Form::Structured, 1),
        Some(t) => (Form::Texture, match t {
            "tex1d" => 2,
            "tex1darray" => 3,
            "tex2d" => 4,
            "tex2darray" => 5,
            "tex2dms" => 6,
            "tex2dmsarray" => 7,
            "tex3d" => 8,
            "cube" => 9,
            "cubearray" => 10,
            _ => return Err(bad()),
        }),
        None => return Err(bad()),
    };
    Ok(Expect { param: n(1)? as u8, entry, access, dim, form, elem: n(5)?, reach: n(6)? })
}

/// A program's `.bind`.
#[derive(Default, Debug, Clone)]
pub(crate) struct Bind {
    /// Monotonic non-zero identity assigned by `parse()` (0 for `Bind::default()`). Combined
    /// with per-stage shader visibility, this uniquely identifies an immutable `Arc<Bind>` tuple
    /// for `Layout` deduplication without risking false collisions between shaders that serialize
    /// to identical root-signature bytes with different `User` meanings.
    pub id: u64,
    /// The program's container digest (its cache key), for the contract check's lines.
    pub key: String,
    /// What the program reads through each binding (`view` lines; empty in caches before them).
    pub expects: Vec<Expect>,
    /// Descriptor tables' reachable entries (`table <param> <count>`; 0 unknown).
    pub tables: Vec<(u8, u32)>,
    /// Precomputed explicit table entries from `expects`: `(param, entry_idx, uav, dim)`.
    pub fill_explicit: Vec<(u8, u32, bool, u32)>,
    /// Precomputed contiguous uncovered ranges from `tables` (clamped to 4,096):
    /// `(param, start, end)` half-open, each filled as a raw SRV (`uav = false, dim = 1`).
    pub fill_ranges: Vec<(u8, u32, u32)>,
    /// Per table parameter with named entries: `(param, first, last + 1)` of `fill_explicit`'s
    /// entries there. `fill_holes` checks the span whole first (`Views::ring_range_clean`):
    /// with every slot of it holding its own view and none due, no named entry needs a look.
    pub fill_spans: Vec<(u8, u32, u32)>,
    pub stage: String,
    pub user_dwords: u32,
    pub user: Vec<User>,
    pub samplers: Vec<(u32, D3D12_STATIC_SAMPLER_DESC)>,
    pub root_cbv: Vec<u8>,
    pub root_srv: Vec<u8>,
    pub root_uav: Vec<u8>,
    /// The program may write one of the title's views: a `view` line of unordered access, a root
    /// UAV below the translator's own registers written through (or whose line does not say), or
    /// no `view` lines at all (a cache before them). Its only results beside its targets and
    /// depth. Not `table_uav_write`: xlate names there every table entry a handle of which goes
    /// to anything but a load, a sampled texture too (its copy-back's safe side).
    pub writes_views: bool,
    /// Title memory by address (lane H's `memory` line): directory root SRV, faults root UAV.
    pub memory: Option<(u8, u8)>,
}

impl Bind {
    /// Precompute compact per-bind `fill_holes` descriptors (`fill_explicit` + uncovered
    /// contiguous `fill_ranges`, clamped to 4,096 entries per table), shared across every
    /// pipeline referencing this `Arc<Bind>`.
    pub(crate) fn compute_fills(&mut self) {
        self.fill_explicit.clear();
        self.fill_ranges.clear();
        self.fill_spans.clear();
        for e in &self.expects {
            if let Entry::Table(i) = e.entry {
                self.fill_explicit.push((e.param, i, e.access == Access::Uav, e.dim));
                match self.fill_spans.iter_mut().find(|s| s.0 == e.param) {
                    Some(s) => (s.1, s.2) = (s.1.min(i), s.2.max(i.saturating_add(1))),
                    None => self.fill_spans.push((e.param, i, i.saturating_add(1))),
                }
            }
        }
        let mut covered = Vec::new();
        for &(param, n) in &self.tables {
            // The first 4,096 entries (bindless ranges are heap-indexed); a raw SRV where no
            // `view` line names the entry's kind.
            let limit = n.min(4096);
            if limit == 0 {
                continue;
            }
            covered.clear();
            for e in &self.expects {
                if e.param == param {
                    if let Entry::Table(i) = e.entry {
                        if i < limit {
                            covered.push(i);
                        }
                    }
                }
            }
            covered.sort_unstable();
            covered.dedup();
            let mut cur = 0u32;
            for &c in &covered {
                if cur < c {
                    self.fill_ranges.push((param, cur, c));
                }
                cur = c + 1;
            }
            if cur < limit {
                self.fill_ranges.push((param, cur, limit));
            }
        }
        self.fill_explicit.shrink_to_fit();
        self.fill_ranges.shrink_to_fit();
        self.fill_spans.shrink_to_fit();
    }
}

static NEXT_BIND_ID: AtomicU64 = AtomicU64::new(1);

/// The slot table's root SRV register (the old translator's SLOT_STRIDES).
pub(crate) const SLOT_TABLE: u8 = 255;
/// Native ray tracing's registry's root SRV register (the engine's SLOT_RT_TABLE; rt's table).
pub(crate) const RT_TABLE: u8 = 249;
/// The remainder table's root SRV register (t244 space 1; xlate holds 245..=255): one u32 per host slot, the 0, 4, 8 or
/// 12 bytes a raw view's start was moved down to its 16-byte line by (the PC takes raw views only
/// from a 16-byte line); a program adds it to its offsets in that view (lane G).
pub(crate) const REMAINDERS: u8 = 244;

pub(crate) fn parse(text: &str) -> Result<Bind, String> {
    let mut b = Bind { id: NEXT_BIND_ID.fetch_add(1, Relaxed), ..Bind::default() };
    for line in text.lines() {
        let w: Vec<&str> = line.split('\t').collect();
        let n = |i: usize| w.get(i).and_then(|x| x.parse::<u32>().ok()).ok_or_else(|| format!("bad line {line:?}"));
        let f = |i: usize| w.get(i).and_then(|x| x.parse::<f32>().ok()).ok_or_else(|| format!("bad line {line:?}"));
        match w[0] {
            "xlate" | "table_uav_write" | "threads" | "" => {}
            "stage" => b.stage = w.get(1).copied().unwrap_or_default().to_string(),
            "spaces" => {
                if w[1..] != ["0", "1", "0"] {
                    return Err(format!("register spaces {:?} (gfx binds user data and samplers in space 0, root views in space 1)", &w[1..]));
                }
            }
            "user_dwords" => b.user_dwords = n(1)?,
            "user" => {
                let kind = match w.get(3).copied() {
                    Some("Table") => UserKind::Table,
                    Some("Constants") => UserKind::Constants,
                    Some("Other(263)") => UserKind::GroupBase,
                    Some("Other(257)") => UserKind::ViewAddress { high: false },
                    Some("Other(258)") => UserKind::ViewAddress { high: true },
                    Some("Other(268)") => UserKind::QuadMask { high: false },
                    Some("Other(269)") => UserKind::QuadMask { high: true },
                    Some("Other(270)") => UserKind::Fp16Targets,
                    Some("Other(271)") => UserKind::DispatchThreads,
                    Some("Other(256)") => UserKind::MemoryBase,
                    Some("Other(272)") => UserKind::RootLimit,
                    other => return Err(format!("user data of kind {other:?}")),
                };
                b.user.push(User { dword: n(1)?, param: n(2)? as u8, kind, in_param: n(4)? });
            }
            "sampler" => b.samplers.push((n(1)?, D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(n(2)? as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(n(3)? as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(n(4)? as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(n(5)? as i32),
                MipLODBias: f(6)?,
                MaxAnisotropy: n(7)?.clamp(1, 16),
                ComparisonFunc: crate::pcrange::comparison(n(8)?.max(1)),
                BorderColor: D3D12_STATIC_BORDER_COLOR(n(9)?.min(2) as i32),
                MinLOD: f(10)?,
                MaxLOD: f(11)?,
                ShaderRegister: n(1)?,
                ..Default::default()
            })),
            "root_cbv" => b.root_cbv.push(n(1)? as u8),
            "root_srv" => b.root_srv.push(n(1)? as u8),
            "root_uav" => {
                b.root_uav.push(n(1)? as u8);
                b.writes_views |= n(1)? < REMAINDERS as u32 && w.get(2) != Some(&"0");
            }
            "view" => b.expects.push(expect(&w, line)?),
            "table" => b.tables.push((n(1)? as u8, n(2)?)),
            // memory <directory slot> <pages> <page bytes> <read-only bit> <faults slot> <faults dwords>
            "memory" => {
                if (n(2)?, n(3)?) != (1 << 21, 1 << 16) || n(6)? > 16384 {
                    return Err(format!("a title-memory directory gfx does not make: {line:?}"));
                }
                b.memory = Some((n(1)? as u8, n(5)? as u8));
            }
            other => return Err(format!("a .bind item gfx does not bind yet: {other} ({line:?})")),
        }
    }
    b.writes_views |= b.expects.is_empty() || b.expects.iter().any(|e| e.access == Access::Uav);
    b.compute_fills();
    Ok(b)
}

/// Reference to a stage's DXIL bytecode without pinning it permanently in RAM: cache-backed
/// shaders store only their short relative path inside `shader.pack` and resolve through the
/// bounded hot DXIL cache (`DxilHotCache`); overrides, lifter stages, and tests hold inline bytes.
#[derive(Clone)]
pub(crate) enum DxilRef {
    CacheRel(String),
    Inline(Arc<[u8]>),
}

impl From<Vec<u8>> for DxilRef {
    fn from(v: Vec<u8>) -> Self {
        DxilRef::Inline(v.into())
    }
}

impl From<Arc<[u8]>> for DxilRef {
    fn from(a: Arc<[u8]>) -> Self {
        DxilRef::Inline(a)
    }
}

impl From<&[u8]> for DxilRef {
    fn from(s: &[u8]) -> Self {
        DxilRef::Inline(s.into())
    }
}

impl DxilRef {
    pub(crate) fn resolve(&self) -> Option<Arc<[u8]>> {
        match self {
            DxilRef::Inline(b) => Some(b.clone()),
            DxilRef::CacheRel(rel) => load_dxil_cached(rel),
        }
    }
    pub(crate) fn is_cache_rel(&self) -> bool {
        matches!(self, DxilRef::CacheRel(_))
    }
}

static DXIL_CACHE_HITS: host::Counter = host::Counter::new("gfx: engine DXIL hot cache hits (served without reloading from shader.pack)");
static DXIL_CACHE_LOADS: host::Counter = host::Counter::new("gfx: engine DXIL hot cache first loads from shader.pack / loose files");
static DXIL_CACHE_RELOADS: host::Counter = host::Counter::new("gfx: engine DXIL hot cache reloads after bounded eviction");
static DXIL_CACHE_EVICTIONS: host::Counter = host::Counter::new("gfx: engine DXIL hot cache evictions (VICTORY_DXIL_CACHE_MB)");
static DXIL_CACHE_IDLE_TRIMS: host::Counter = host::Counter::new("gfx: engine DXIL hot cache idle trims after pipeline compilation bursts");
static DXIL_CACHE_BYTES: AtomicUsize = AtomicUsize::new(0);
static DXIL_CACHE_ENTRIES: AtomicUsize = AtomicUsize::new(0);

const DXIL_IDLE_CACHE_BYTES: usize = 16 * 1024 * 1024;

fn hash_rel(rel: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    rel.hash(&mut h);
    h.finish()
}

fn parse_dxil_cache_budget(val: Option<&str>) -> usize {
    const DEFAULT_MB: usize = 256;
    match val.map(str::trim) {
        None | Some("") => DEFAULT_MB * 1024 * 1024,
        Some(s) if s.eq_ignore_ascii_case("unbounded") || s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("unlimited") => usize::MAX,
        Some(s) => match s.parse::<usize>() {
            Ok(0) => 0,
            Ok(mb) => mb.saturating_mul(1024 * 1024),
            Err(_) => DEFAULT_MB * 1024 * 1024,
        },
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CacheLoadKind {
    Hit,
    FirstLoad,
    Reload,
}

/// Bounded hot DXIL cache with `Weak<[u8]>` deduplication for in-flight references.
/// Keeps at most `budget` bytes pinned strongly in FIFO order; evicted shaders reload
/// transparently from `shader.pack` (or loose files) if ever needed again (e.g. a deferred
/// `Fade`, `Variants`, or `Bounded` compilation).
struct DxilHotCache {
    budget: usize,
    explicit_budget: bool,
    bytes: usize,
    hot: HashMap<String, Arc<[u8]>>,
    order: VecDeque<String>,
    weak: HashMap<String, Weak<[u8]>>,
    ever_loaded: HashSet<u64>,
}

impl DxilHotCache {
    fn new(budget: usize, explicit_budget: bool) -> Self {
        Self {
            budget,
            explicit_budget,
            bytes: 0,
            hot: HashMap::new(),
            order: VecDeque::new(),
            weak: HashMap::new(),
            ever_loaded: HashSet::new(),
        }
    }

    fn trim_to(&mut self, target_bytes: usize) -> u64 {
        let mut evicted = 0u64;
        while self.bytes > target_bytes {
            let Some(old) = self.order.pop_front() else { break };
            if let Some(old_arc) = self.hot.remove(&old) {
                self.bytes = self.bytes.saturating_sub(old_arc.len());
                drop(old_arc);
                evicted += 1;
                if self.weak.get(&old).is_some_and(|w| w.strong_count() == 0) {
                    self.weak.remove(&old);
                }
            }
        }
        if evicted > 0 {
            self.weak.retain(|_, w| w.strong_count() > 0);
            let keep_cap = self.hot.len().max(256);
            self.hot.shrink_to(keep_cap);
            self.order.shrink_to(keep_cap);
            self.weak.shrink_to(self.weak.len().max(256));
        }
        evicted
    }

    #[cfg(test)]
    fn entries_for_test(&self) -> usize {
        self.hot.len()
    }

    /// Fast lookup under the lock without doing I/O.
    fn get_hit(&mut self, rel: &str) -> Option<Arc<[u8]>> {
        if let Some(a) = self.hot.get(rel) {
            return Some(a.clone());
        }
        if let Some(a) = self.weak.get(rel).and_then(Weak::upgrade) {
            self.pin_if_fits(rel, &a);
            return Some(a);
        }
        None
    }

    fn pin_if_fits(&mut self, rel: &str, arc: &Arc<[u8]>) -> u64 {
        let len = arc.len();
        if self.budget == 0 || len > self.budget || self.hot.contains_key(rel) {
            return 0;
        }
        let mut evicted = 0u64;
        while self.bytes.saturating_add(len) > self.budget {
            let Some(old) = self.order.pop_front() else { break };
            if let Some(old_arc) = self.hot.remove(&old) {
                self.bytes = self.bytes.saturating_sub(old_arc.len());
                drop(old_arc);
                evicted += 1;
                if self.weak.get(&old).is_some_and(|w| w.strong_count() == 0) {
                    self.weak.remove(&old);
                }
            }
        }
        self.hot.insert(rel.to_string(), arc.clone());
        self.order.push_back(rel.to_string());
        self.bytes = self.bytes.saturating_add(len);
        evicted
    }

    /// Insert freshly loaded bytes, deduplicating against any concurrent loader.
    fn insert_loaded(&mut self, rel: &str, bytes: Vec<u8>) -> (Arc<[u8]>, CacheLoadKind, u64) {
        if let Some(existing) = self.get_hit(rel) {
            return (existing, CacheLoadKind::Hit, 0);
        }
        let arc: Arc<[u8]> = bytes.into();
        let reloaded = !self.ever_loaded.insert(hash_rel(rel));
        self.weak.insert(rel.to_string(), Arc::downgrade(&arc));
        let evicted = self.pin_if_fits(rel, &arc);
        if self.weak.len() > self.hot.len().saturating_add(4096) {
            self.weak.retain(|_, w| w.strong_count() > 0);
        }
        let kind = if reloaded { CacheLoadKind::Reload } else { CacheLoadKind::FirstLoad };
        (arc, kind, evicted)
    }

    /// Load `rel` using `loader` outside the lock when `self` is behind a mutex.
    fn load_with<F>(mutex: &Mutex<Self>, rel: &str, loader: F) -> Option<(Arc<[u8]>, CacheLoadKind, u64, usize, usize)>
    where
        F: FnOnce(&str) -> Option<Vec<u8>>,
    {
        {
            let mut g = mutex.lock().unwrap();
            if let Some(a) = g.get_hit(rel) {
                let (bytes, entries) = (g.bytes, g.hot.len());
                return Some((a, CacheLoadKind::Hit, 0, bytes, entries));
            }
        }
        let raw = loader(rel)?;
        let mut g = mutex.lock().unwrap();
        let (arc, kind, evicted) = g.insert_loaded(rel, raw);
        let (bytes, entries) = (g.bytes, g.hot.len());
        Some((arc, kind, evicted, bytes, entries))
    }
}

fn dxil_cache() -> &'static Mutex<DxilHotCache> {
    static CACHE: OnceLock<Mutex<DxilHotCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let raw = std::env::var("VICTORY_DXIL_CACHE_MB").ok();
        let explicit_budget = raw.as_deref().is_some_and(|s| !s.trim().is_empty());
        let budget = parse_dxil_cache_budget(raw.as_deref());
        if !cfg!(test) {
            if budget == usize::MAX {
                host::log!("gfx: engine DXIL hot cache budget: unbounded (VICTORY_DXIL_CACHE_MB)");
            } else {
                host::log!("gfx: engine DXIL hot cache budget: {} MiB (VICTORY_DXIL_CACHE_MB)", budget >> 20);
            }
        }
        Mutex::new(DxilHotCache::new(budget, explicit_budget))
    })
}

/// Trim the DXIL hot cache down to `16 MiB` once background pipeline workers have gone idle
/// after a compilation burst (unless `VICTORY_DXIL_CACHE_MB` was explicitly configured).
pub(crate) fn trim_idle_dxil_cache() {
    let (evicted, bytes, entries) = {
        let mut g = dxil_cache().lock().unwrap();
        if g.explicit_budget || g.bytes <= DXIL_IDLE_CACHE_BYTES {
            return;
        }
        let evicted = g.trim_to(DXIL_IDLE_CACHE_BYTES);
        (evicted, g.bytes, g.hot.len())
    };
    if evicted > 0 {
        DXIL_CACHE_EVICTIONS.add(evicted);
        DXIL_CACHE_IDLE_TRIMS.hit();
        DXIL_CACHE_BYTES.store(bytes, Relaxed);
        DXIL_CACHE_ENTRIES.store(entries, Relaxed);
    }
}

fn load_dxil_cached(rel: &str) -> Option<Arc<[u8]>> {
    let (arc, kind, evicted, bytes, entries) = DxilHotCache::load_with(dxil_cache(), rel, cache_read_rel)?;
    match kind {
        CacheLoadKind::Hit => {
            DXIL_CACHE_HITS.hit();
        }
        CacheLoadKind::FirstLoad => {
            DXIL_CACHE_LOADS.hit();
        }
        CacheLoadKind::Reload => {
            DXIL_CACHE_RELOADS.hit();
        }
    }
    if evicted > 0 {
        DXIL_CACHE_EVICTIONS.add(evicted);
    }
    DXIL_CACHE_BYTES.store(bytes, Relaxed);
    DXIL_CACHE_ENTRIES.store(entries, Relaxed);
    Some(arc)
}

/// An engine program: its resolved DXIL, its reloadable DXIL reference, and what it binds.
#[derive(Clone)]
pub(crate) struct Program {
    pub dxil: Arc<[u8]>,
    pub dxil_ref: DxilRef,
    pub bind: Arc<Bind>,
    pub key: String,
}

/// What the permanent program maps keep per container/path: metadata + reloadable `DxilRef`
/// (no permanent strong `Arc<[u8]>` for `shader.pack` shaders).
#[derive(Clone)]
struct CachedProgram {
    dxil: DxilRef,
    bind: Arc<Bind>,
    key: String,
}

impl CachedProgram {
    fn resolve(&self) -> Result<Program, String> {
        let dxil = self.dxil.resolve().ok_or_else(|| format!("engine program {}: DXIL missing from cache", self.key))?;
        Ok(Program { dxil, dxil_ref: self.dxil.clone(), bind: self.bind.clone(), key: self.key.clone() })
    }
}

/// The engine program for a game container (None: not translated, or a `.bind` gfx cannot bind,
/// logged once).
pub(crate) fn program(container: &[u8]) -> Result<Program, String> {
    let key = shader::overrides::digest(container).ok_or("not a program container")?;
    static C: Mutex<Option<HashMap<String, Result<CachedProgram, String>>>> = Mutex::new(None);
    let cached = C.lock().unwrap().get_or_insert_with(HashMap::new).get(&key).cloned();
    if let Some(p) = cached {
        return p.and_then(|cp| cp.resolve());
    }
    let profile = match shader::container::kind(container).map(|k| k.0) {
        Some(k) => format!("{k}_6_6"),
        None => String::new(),
    };
    let dxil_rel = format!("dxil/{key}.dxil");
    let bind_rel = format!("dxil/{key}.bind");
    let cached_bind = || cache_read_rel(&bind_rel);
    let (dxil, bind): (Option<(Arc<[u8]>, DxilRef)>, Option<Vec<u8>>) = match shader::overrides::find(&key, &profile) {
        Some(o) => {
            OVERRIDES_USED.hit();
            let d = o.dxil;
            (Some((d.clone(), DxilRef::Inline(d))), o.bind.map(|b| b.to_vec()).or_else(cached_bind))
        }
        None => (load_dxil_cached(&dxil_rel).map(|d| (d, DxilRef::CacheRel(dxil_rel.clone()))), cached_bind()),
    };
    // Not in the offline cache: translated here, on a pipeline worker, and written into it.
    let (dxil, bind) = match (dxil, bind) {
        (None, _) | (_, None) if crate::later::on_worker() && !pair_forms_only(&key) && translate_here(container, &key) => {
            (load_dxil_cached(&dxil_rel).map(|d| (d, DxilRef::CacheRel(dxil_rel.clone()))), cached_bind())
        }
        x => x,
    };
    let (entry, out): (Result<CachedProgram, String>, Result<Program, String>) = match (dxil, bind) {
        (Some((dxil, dxil_ref)), Some(b)) => match parse(&String::from_utf8_lossy(&b)) {
            Ok(bind) => {
                let bind = Arc::new(Bind { key: key.clone(), ..bind });
                let cp = CachedProgram { dxil: dxil_ref.clone(), bind: bind.clone(), key: key.clone() };
                let p = Program { dxil, dxil_ref, bind, key: key.clone() };
                (Ok(cp), Ok(p))
            }
            Err(e) => {
                host::log!("gfx: engine program {key}: {e}");
                BIND_REFUSED.hit();
                let err = format!("engine program {key}: its binding refused: {e}");
                (Err(err.clone()), Err(err))
            }
        },
        _ if pair_forms_only(&key) => {
            let err = format!("mesh program {key} has pair or packed forms only (index: {})", result(&key).unwrap_or_default());
            (Err(err.clone()), Err(err))
        }
        _ => {
            ENGINE_MISSING.hit();
            // Its bytes for the next offline build, kept strictly inside this fork's exclusive engine cache root.
            let d = host::paths::engine_cache_dir().join("extra-containers");
            let written = std::fs::create_dir_all(&d).is_ok() && std::fs::write(d.join(format!("{key}.dxbc")), container).is_ok();
            host::log!("gfx: container {key} ({} bytes, profile {profile:?}, pipeline {}) has no engine program; its bytes written for the offline build: {written}", container.len(), crate::programs::last_number());
            let err = format!("no engine program for container {key}");
            (Err(err.clone()), Err(err))
        }
    };
    C.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, entry);
    out
}

static TRANSLATED_HERE: host::Counter = host::Counter::new("gfx: programs translated at run time: not in the offline cache (0 after one run)");
static TRANSLATE_REFUSED: host::Counter = host::Counter::new("gfx: programs the conversion engine refused at run time (named in the log)");

/// A container the offline cache lacks, translated with the cache's own settings (its marker) by
/// the conversion engine and its files written into the cache, its list lines appended: the next
/// run finds it there. `VICTORY_TRANSLATE_MISSES=0`: not translated.
fn translate_here(container: &[u8], key: &str) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_TRANSLATE_MISSES").as_deref() != Ok("0")) {
        return false;
    }
    let marker = index_header();
    let t = std::time::Instant::now();
    match xlate::cache_files(container, marker) {
        Ok(files) => {
            static LISTS: Mutex<()> = Mutex::new(());
            let d = dir();
            let (lists, programs): (Vec<_>, Vec<_>) = files.iter().cloned().partition(|(path, _)| path.ends_with(".tsv"));
            let _g = LISTS.lock().unwrap();
            // Into the cache's pack (one writer at a time: lane D's contract), or loose files
            // where it has none; then the list lines.
            if let Err(e) = xlate::cachepack::add(&d, &programs) {
                host::log!("gfx: container {key}: its programs not added to the cache: {e}");
            }
            for (path, bytes) in &lists {
                use std::io::Write;
                let _ = std::fs::OpenOptions::new().append(true).create(true).open(d.join(path)).and_then(|mut f| f.write_all(bytes));
            }
            TRANSLATED_HERE.hit();
            host::log!("gfx: container {key} translated at run time ({} files, {:.0} ms): written into the cache", files.len(), t.elapsed().as_secs_f64() * 1000.0);
            true
        }
        Err(e) => {
            TRANSLATE_REFUSED.hit();
            host::log!("gfx: container {key}: the conversion engine refuses it at run time: {e}");
            false
        }
    }
}

/// A file of the shader cache by cache-relative forward-slash path: from its pack (opened once)
/// or, where the cache has none, the loose file.
fn cache_read_rel(rel: &str) -> Option<Vec<u8>> {
    xlate::cachepack::read(&dir(), rel)
}

/// Cached metadata (`CachedProgram`) for `<rel_base>.dxil` and `<rel_base>.bind` (None: not
/// present in the cache). Does not pin DXIL bytes permanently.
fn files_cached(rel_base: &str, key: &str) -> Option<Result<CachedProgram, String>> {
    static C: Mutex<Option<HashMap<String, Option<Result<CachedProgram, String>>>>> = Mutex::new(None);
    if let Some(p) = C.lock().unwrap().get_or_insert_with(HashMap::new).get(rel_base) {
        return p.clone();
    }
    let bind_rel = format!("{rel_base}.bind");
    let dxil_rel = format!("{rel_base}.dxil");
    // Read `.bind` first (~1 KiB); absent `.qm` / `.ps` pairs bail before touching `.dxil`.
    let p = cache_read_rel(&bind_rel).and_then(|b| {
        load_dxil_cached(&dxil_rel)?;
        Some(parse(&String::from_utf8_lossy(&b)).map(|bind| CachedProgram {
            dxil: DxilRef::CacheRel(dxil_rel),
            bind: Arc::new(Bind { key: key.to_string(), ..bind }),
            key: key.to_string(),
        }).map_err(|e| {
            host::log!("gfx: engine program {rel_base}: {e}");
            BIND_REFUSED.hit();
            format!("engine program {rel_base}: its binding refused: {e}")
        }))
    });
    C.lock().unwrap().get_or_insert_with(HashMap::new).insert(rel_base.to_string(), p.clone());
    p
}

/// A program from the cache files `<rel_base>.dxil` and `<rel_base>.bind` (None: not there),
/// resolved through the bounded hot DXIL cache.
fn files(rel_base: &str, key: &str) -> Option<Result<Program, String>> {
    files_cached(rel_base, key).map(|r| r.and_then(|cp| cp.resolve()))
}

/// Lane G's mesh-pixel pairs (index result `pairs N`): mesh program `m` for pixel program `p`,
/// and the pixel program that replaces `p` for that pipeline alone, if there is one.
fn pair(m: &str, p: &str) -> Option<(Result<Program, String>, Option<Result<Program, String>>)> {
    let ms = files(&format!("meshpairs/{m}.{p}.ms"), m)?;
    Some((ms, files(&format!("meshpairs/{m}.{p}.ps"), p)))
}

/// Whether the index gives a program only as lane G's pairs or packed form (no plain one).
fn pair_forms_only(key: &str) -> bool {
    result(key).is_some_and(|r| r.starts_with("pairs") || r == "packed")
}

static NO_PAIR: host::Counter = host::Counter::new("gfx: pipelines whose pairs-only mesh program has no pair for their pixel program (refused: a miss to report)");

/// The index's result column for pair/packed programs (`pairs N`, `packed`). Streamed once via
/// `BufReader::lines()` without holding the 20+ MiB `index.tsv` or ~74k `"ok"` rows in RAM.
fn result(key: &str) -> Option<String> {
    static R: OnceLock<HashMap<String, String>> = OnceLock::new();
    R.get_or_init(|| {
        use std::io::BufRead;
        let mut out = HashMap::new();
        let Ok(f) = std::fs::File::open(dir().join("index.tsv")) else { return out };
        for line in std::io::BufReader::new(f).lines().skip(2).flatten() {
            let mut cols = line.split('\t');
            let Some(k) = cols.next() else { continue };
            let Some(res) = cols.nth(5) else { continue };
            if res.starts_with("pairs") || res == "packed" {
                out.insert(k.to_string(), res.to_string());
            }
        }
        out
    }).get(key).cloned()
}

struct FadeBuild {
    stream: Vec<u8>,
    stages: Vec<(usize, DxilRef)>,
    _names: Vec<std::ffi::CString>,
    _elements: Vec<u8>,
}

/// A pipeline's fade form (lane D's quad-mask pixel programs, `<key>.qm`): the stream with the
/// fade program and its root signature in place, made into a pipeline at the first faded draw.
/// Build inputs (`FadeBuild`) are dropped immediately once `make()` decides the pipeline.
pub(crate) struct Fade {
    build: Mutex<Option<FadeBuild>>,
    pub root: ID3D12RootSignature,
    pub layout: Arc<Layout>,
    made: OnceLock<Option<ID3D12PipelineState>>,
    /// Handed to the workers already (`make_ahead`).
    ahead: std::sync::atomic::AtomicBool,
    /// Deferred `warm-bound.tsv` row captured when `make_ahead_bg` compiled this fade form
    /// speculatively; persisted only if a real faded draw actually calls `Fade::pipeline()`.
    has_deferred_warm: std::sync::atomic::AtomicBool,
    deferred_warm: Mutex<Option<(crate::pipelib::DeferredWarm, Vec<(usize, DxilRef)>)>>,
}
unsafe impl Send for Fade {}
unsafe impl Sync for Fade {}

/// A made pipeline's final stream with the input layout copied out of the game's memory (it may
/// not outlive the call): (stream, names, elements), the stream pointing at the copies.
fn owned_stream(s: &[u8]) -> (Vec<u8>, Vec<std::ffi::CString>, Vec<u8>) {
    let mut stream = s.to_vec();
    let w = |o: usize| u64::from_le_bytes(stream[o..o + 8].try_into().unwrap()) as usize;
    let (p, n) = (w(0x268), u32::from_le_bytes(stream[0x270..0x274].try_into().unwrap()) as usize);
    let mut elements = if p == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p as *const u8, n * 32) }.to_vec() };
    let names: Vec<std::ffi::CString> = (0..elements.len() / 32).map(|i| {
        let at = u64::from_le_bytes(elements[i * 32..i * 32 + 8].try_into().unwrap()) as *const std::ffi::c_char;
        if at.is_null() { std::ffi::CString::default() } else { unsafe { std::ffi::CStr::from_ptr(at) }.to_owned() }
    }).collect();
    for (i, nm) in names.iter().enumerate() {
        elements[i * 32..i * 32 + 8].copy_from_slice(&(nm.as_ptr() as u64).to_le_bytes());
    }
    if p != 0 {
        stream[0x268..0x270].copy_from_slice(&(elements.as_ptr() as u64).to_le_bytes());
    }
    (stream, names, elements)
}

/// A graphics pipeline's variants in other colour target formats (the old layer's row 83): the
/// console draws into targets of formats its pipeline does not name (an R10G10B10A2 pipeline
/// into R11G11B10); the PC needs them named (error 613). Made at the first draw that needs one.
/// Stores lightweight `DxilRef` stage handles (no permanent per-pipeline DXIL pinning) and
/// resolves bytecode through `DxilHotCache` only when a variant is actually compiled.
pub(crate) struct Variants {
    stream: Vec<u8>,
    stages: Vec<(usize, DxilRef)>,
    _names: Vec<std::ffi::CString>,
    _elements: Vec<u8>,
    /// The root signature the stream names, held (the game may let go of it first).
    _root: Option<ID3D12RootSignature>,
    made: std::sync::Mutex<Vec<([u32; 8], Option<ID3D12PipelineState>)>>,
}
unsafe impl Send for Variants {}
unsafe impl Sync for Variants {}

static VARIANTS_MADE: host::Counter = host::Counter::new("gfx: pipeline variants in the target formats a draw binds (made at its first draw)");
static VARIANTS_REFUSED: host::Counter = host::Counter::new("gfx: pipeline variants in bound target formats Direct3D 12 refused (those draws in the pipeline's own)");
static VARIANTS_DXIL_RELOADS: host::Counter = host::Counter::new("gfx: pipeline variant builds that resolved DXIL on demand (no permanent per-pipeline DXIL copy)");

impl Variants {
    pub(crate) fn new(s: &[u8], stages: Vec<(usize, DxilRef)>) -> Variants {
        let (mut stream, names, elements) = owned_stream(s);
        // Zero shader bytecode pointers so `stream` never carries stale raw addresses after
        // transient DXIL buffers drop; `get()` re-hydrates pointers from `stages` on demand.
        for &(off, _) in &stages {
            if off + 8 <= stream.len() {
                stream[off..off + 8].fill(0);
            }
        }
        let root = u64::from_le_bytes(stream[8..16].try_into().unwrap()) as *mut std::ffi::c_void;
        let root = unsafe { ID3D12RootSignature::from_raw_borrowed(&root) }.cloned();
        Variants { stream, stages, _names: names, _elements: elements, _root: root, made: Default::default() }
    }
    /// The pipeline with colour target formats `formats` (the PC's numbers; 0 keeps the
    /// pipeline's own), made at the first ask.
    // ponytail: made on the game's thread at the draw (a few ms, once per variant); queue on
    // the workers like the fade form if a run shows many.
    pub(crate) fn get(&self, formats: [u32; 8]) -> Option<ID3D12PipelineState> {
        let mut m = self.made.lock().unwrap();
        if let Some((_, p)) = m.iter().find(|v| v.0 == formats) {
            return p.clone();
        }
        let mut s = self.stream.clone();
        let mut keep: Vec<Arc<[u8]>> = Vec::with_capacity(self.stages.len());
        let mut used_cache_rel = false;
        for (off, dxil_ref) in &self.stages {
            let Some(bytes) = dxil_ref.resolve() else {
                m.push((formats, None));
                return None;
            };
            used_cache_rel |= dxil_ref.is_cache_rel();
            if *off + 16 <= s.len() {
                s[*off..*off + 8].copy_from_slice(&(bytes.as_ptr() as u64).to_le_bytes());
                s[*off + 8..*off + 16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            }
            keep.push(bytes);
        }
        if used_cache_rel {
            VARIANTS_DXIL_RELOADS.hit();
        }
        let n = u32::from_le_bytes(s[0x2a4..0x2a8].try_into().unwrap()).min(8) as usize;
        for (i, &f) in formats.iter().enumerate().take(n) {
            if f != 0 {
                s[0x284 + 4 * i..0x288 + 4 * i].copy_from_slice(&f.to_le_bytes());
            }
        }
        let t_var = std::time::Instant::now();
        let made = crate::device().and_then(|d| d.cast::<ID3D12Device2>().ok()).and_then(|dev2| {
            match crate::errors_expected(|| crate::pipelib::graphics(&mut s, |desc| unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) })) {
                Ok(p) => {
                    VARIANTS_MADE.hit();
                    Some(p)
                }
                Err(e) => {
                    if VARIANTS_REFUSED.hit() <= 4 {
                        host::log!("gfx: a pipeline variant in target formats {formats:?} refused: {e} ({})", crate::last_debug_error());
                    }
                    None
                }
            }
        });
        host::frames::add_pso_wait_us(t_var.elapsed().as_micros() as u64);
        drop(keep);
        m.push((formats, made.clone()));
        made
    }
}

/// What `stream` gives for a pipeline whose pixel program has a fade form.
pub(crate) type FadePlan = (ID3D12RootSignature, Arc<Layout>, DxilRef);

static FADE_FORMS: host::Counter = host::Counter::new("gfx: fade forms of pipelines made (by a worker from the first bind, or at their first faded draw)");
static FADE_REFUSED: host::Counter = host::Counter::new("gfx: fade forms of pipelines Direct3D 12 refused (those faded draws drawn solid)");
static FADE_AHEAD: host::Counter = host::Counter::new("gfx: fade forms handed to the workers at their pipeline's first bind (VICTORY_FADE_AHEAD=0: none)");
static FADE_AT_DRAW: host::Counter = host::Counter::new("gfx: faded draws that found their fade form not made yet (made it, or waited for the worker making it)");
static FADE_AT_DRAW_MS: host::Counter = host::Counter::new("gfx: milliseconds faded draws spent making or waiting for their fade form (on the drawing thread)");
static FADE_AT_DRAW_US: AtomicU64 = AtomicU64::new(0);
static FADE_BUILD_DROPPED: host::Counter = host::Counter::new("gfx: fade build inputs (stream, input layout, stage refs) released after decision");

impl Fade {
    /// From the made pipeline's final stream (X-160 offsets): a copy with the fade program ref
    /// and root, and the input layout copied out of the game's memory (it may not outlive the call).
    pub(crate) fn new(s: &[u8], stages: &[(usize, DxilRef)], plan: FadePlan) -> Fade {
        let (root, layout, dxil) = plan;
        let (mut stream, names, elements) = owned_stream(s);
        stream[8..16].copy_from_slice(&(root.as_raw() as u64).to_le_bytes());
        let mut fade_stages: Vec<(usize, DxilRef)> = stages.to_vec();
        if let Some(ps) = fade_stages.iter_mut().find(|(off, _)| *off == 0x30) {
            ps.1 = dxil;
        } else {
            fade_stages.push((0x30, dxil));
        }
        for &(off, _) in &fade_stages {
            if off + 8 <= stream.len() {
                stream[off..off + 8].fill(0);
            }
        }
        Fade {
            build: Mutex::new(Some(FadeBuild { stream, stages: fade_stages, _names: names, _elements: elements })),
            root,
            layout,
            made: OnceLock::new(),
            ahead: std::sync::atomic::AtomicBool::new(false),
            has_deferred_warm: std::sync::atomic::AtomicBool::new(false),
            deferred_warm: Mutex::new(None),
        }
    }
    /// Flush any deferred speculative fade warm-list entry now that a real faded draw bound it.
    fn note_used(&self) {
        if !self.has_deferred_warm.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        if let Some((deferred, stage_refs)) = self.deferred_warm.lock().unwrap().take() {
            self.has_deferred_warm.store(false, std::sync::atomic::Ordering::Release);
            let resolved: Vec<(usize, Arc<[u8]>)> = stage_refs
                .into_iter()
                .filter_map(|(off, r)| r.resolve().map(|b| (off, b)))
                .collect();
            let refs: Vec<(usize, &[u8])> = resolved.iter().map(|(off, b)| (*off, b.as_ref())).collect();
            crate::pipelib::record_deferred_warm(deferred, &refs);
        }
    }
    /// The fade pipeline, for a faded draw, which waits for it (None: refused, counted). A faded
    /// draw is never drawn solid while its form is being made (run 16: 139 such draws, every one
    /// with a fade form made later; lane I1's rule for a draw's own pipeline). Made by a worker
    /// from the pipeline's first bind (`make_ahead`); a draw that comes first makes it, or waits
    /// for the worker that has begun, and that time is counted.
    pub(crate) fn pipeline(self: &Arc<Self>) -> Option<&ID3D12PipelineState> {
        if let Some(p) = self.made.get() {
            self.note_used();
            return p.as_ref();
        }
        // Drop any unstarted queued background job before compiling inline so no worker duplicates work.
        let _ = crate::later::take(Arc::as_ptr(self) as usize);
        let t = std::time::Instant::now();
        let p = self.make();
        let us = t.elapsed().as_micros() as u64;
        host::frames::add_pso_wait_us(us);
        FADE_AT_DRAW.hit();
        let before = FADE_AT_DRAW_US.fetch_add(us, Relaxed);
        FADE_AT_DRAW_MS.add((before + us) / 1000 - before / 1000);
        self.note_used();
        p
    }
    /// The pipeline was bound for the first time: its fade form goes to the workers, behind the
    /// pipelines draws wait for, so the first faded draw finds it made (a cold form costs the
    /// driver's compiler half a second or more: six on the drawing thread made one 3 s frame).
    /// If it was already queued at background priority (`make_ahead_bg`), promotes it to urgent.
    /// Once per form. `VICTORY_FADE_AHEAD=0`: as before, made at the first faded draw.
    #[allow(dead_code)]
    pub(crate) fn make_ahead(self: &Arc<Self>) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("VICTORY_FADE_AHEAD").as_deref() != Ok("0")) || !crate::later::on() {
            return;
        }
        if self.made.get().is_some() {
            return;
        }
        if self.ahead.swap(true, std::sync::atomic::Ordering::AcqRel) {
            // Already queued (e.g. from `make_ahead_bg`): promote it ahead of background work.
            let _ = crate::later::urge(Arc::as_ptr(self) as usize);
            return;
        }
        FADE_AHEAD.hit();
        let f = self.clone();
        crate::later::push(Arc::as_ptr(self) as usize, Box::new(move || {
            f.make();
        }));
    }
    /// Queue this fade form immediately on the urgent queue (dedicated urgent workers).
    #[allow(dead_code)]
    pub(crate) fn make_ahead_urgent(self: &Arc<Self>) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("VICTORY_FADE_AHEAD").as_deref() != Ok("0")) || !crate::later::on() {
            return;
        }
        if self.made.get().is_some() {
            return;
        }
        if self.ahead.swap(true, std::sync::atomic::Ordering::AcqRel) {
            let _ = crate::later::urge(Arc::as_ptr(self) as usize);
            return;
        }
        FADE_AHEAD.hit();
        let f = self.clone();
        crate::later::push_urgent(Arc::as_ptr(self) as usize, Box::new(move || {
            f.make();
        }));
    }
    /// Speculatively queue this fade form at lowest (`background`) worker priority once its
    /// `bound_before` primary pipeline finishes building ahead, so fade forms are compiled during
    /// idle worker time before the first faded draw without ever delaying any primary pipeline.
    pub(crate) fn make_ahead_bg(self: &Arc<Self>) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("VICTORY_FADE_AHEAD").as_deref() != Ok("0")) || !crate::later::on() {
            return;
        }
        if self.made.get().is_some() || self.ahead.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        FADE_AHEAD.hit();
        let f = self.clone();
        crate::later::push_bg(Arc::as_ptr(self) as usize, Box::new(move || {
            f.make_speculative();
        }));
    }
    /// Compile this fade form directly on `dev` (used by `--prebuild` to warm fade PSOs into the
    /// driver's disk cache and pipeline library ahead of live runs).
    pub(crate) fn make_on(&self, dev: &ID3D12Device) -> Option<&ID3D12PipelineState> {
        self.make_with(Some(dev), false)
    }
    /// Tests: whether its pipeline is decided (made or refused).
    #[cfg(test)]
    pub(crate) fn decided(&self) -> bool {
        self.made.get().is_some()
    }
    /// Tests: whether build inputs are still held (false immediately after `make()`).
    #[cfg(test)]
    pub(crate) fn has_build_inputs(&self) -> bool {
        self.build.lock().unwrap().is_some()
    }
    /// Tests: (forms handed to the workers, faded draws that found theirs not made).
    #[cfg(test)]
    pub(crate) fn counts() -> (u64, u64) {
        (FADE_AHEAD.get(), FADE_AT_DRAW.get())
    }
    fn make(&self) -> Option<&ID3D12PipelineState> {
        self.make_with(None, false)
    }
    fn make_speculative(&self) -> Option<&ID3D12PipelineState> {
        self.make_with(None, true)
    }
    fn make_with(&self, explicit_dev: Option<&ID3D12Device>, speculative: bool) -> Option<&ID3D12PipelineState> {
        self.made.get_or_init(|| {
            let b = self.build.lock().unwrap().take()?;
            FADE_BUILD_DROPPED.hit();
            let dev = match explicit_dev {
                Some(d) => d.clone(),
                None => crate::device()?,
            };
            let dev2: ID3D12Device2 = dev.cast().ok()?;
            let FadeBuild { mut stream, stages, _names, _elements } = b;
            let mut keep: Vec<Arc<[u8]>> = Vec::with_capacity(stages.len());
            for (off, dxil_ref) in &stages {
                let bytes = dxil_ref.resolve()?;
                if *off + 16 <= stream.len() {
                    stream[*off..*off + 8].copy_from_slice(&(bytes.as_ptr() as u64).to_le_bytes());
                    stream[*off + 8..*off + 16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                }
                keep.push(bytes);
            }
            let (create_res, deferred) = if speculative {
                crate::pipelib::with_speculative_fade(|| {
                    crate::errors_expected(|| crate::pipelib::graphics(&mut stream, |desc| unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) }))
                })
            } else {
                (
                    crate::errors_expected(|| crate::pipelib::graphics(&mut stream, |desc| unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) })),
                    None,
                )
            };
            let res = match create_res {
                Ok(p) => {
                    FADE_FORMS.hit();
                    if let Some(d) = deferred {
                        *self.deferred_warm.lock().unwrap() = Some((d, stages));
                        self.has_deferred_warm.store(true, std::sync::atomic::Ordering::Release);
                    }
                    Some(p)
                }
                Err(e) => {
                    if FADE_REFUSED.hit() <= 4 {
                        host::log!("gfx: a fade form refused: {e} ({})", crate::last_debug_error());
                    }
                    None
                }
            };
            drop(keep);
            drop(_elements);
            drop(_names);
            res
        }).as_ref()
    }
}

/// Where a pipeline's root arguments go in its engine root signature.
#[derive(Default, Debug)]
pub(crate) struct Layout {
    /// Per stage with user data: (root parameter, the stage's user dwords, its count).
    pub user: Vec<(u32, Vec<User>, u32)>,
    /// The slot table's root parameter.
    pub slots: Option<u32>,
    /// The title's root views: (title root parameter, kind 0 CBV 1 SRV 2 UAV, our root parameter).
    pub views: Vec<(u8, u8, u32)>,
    /// Title memory by address: our root parameters of the directory and the faults buffer.
    pub memory: Option<(u32, u32)>,
    /// Native ray tracing's registry: our root parameter.
    pub rt: Option<u32>,
    /// The remainder table: our root parameter.
    pub remainders: Option<u32>,
    /// The stages' bindings, shared across pipelines via `Arc<Bind>`, for the contract check
    /// and compact per-bind `fill_holes` (`fill_explicit` + `fill_ranges`).
    pub binds: Vec<Arc<Bind>>,
    /// Precomputed bitmask of title parameters (< 64) read by this layout's user data or root views.
    pub reads_mask: u64,
    /// Precomputed bitmasks for O(1) unchanged-state skipping in `before_draw_in_place` / `fill_holes`.
    pub views_mask: u64,
    pub views_has_uav: bool,
    pub user_tables_mask: u64,
    pub user_consts_mask: u64,
    pub user_has_view_addr: bool,
    pub user_has_root_limit: bool,
    /// Dynamic user-data kinds present: bit 0 GroupBase, 1 QuadMask, 2 Fp16Targets,
    /// 3 DispatchThreads, 4 MemoryBase.
    pub user_has_dynamic: u8,
    pub fill_params_mask: u64,
    pub fill_params_overflow: bool,
    /// True if any stage's `Bind` has non-empty `fill_explicit` or `fill_ranges` (fast skip in
    /// `fill_holes` without duplicating per-pipeline flattened entry tables).
    pub has_fills: bool,
    /// A number no other layout of the process has (the contract's shape: a freed layout's
    /// address is taken again by another).
    pub id: u64,
}

static LAYOUT_CACHE_HITS: host::Counter = host::Counter::new("gfx: engine Layout cache hits (shared Arc<Layout> across identical stage binds)");
static LAYOUT_CACHE_MISSES: host::Counter = host::Counter::new("gfx: engine Layout cache misses (new Layout built)");
static UNIQUE_LAYOUTS: AtomicUsize = AtomicUsize::new(0);
static UNIQUE_ROOTS: AtomicUsize = AtomicUsize::new(0);

/// Publish engine cache sizes to the per-second performance meter (`tallies_to_meter`).
pub(crate) fn metrics_to_meter() {
    host::meter::gauge("gfx: engine DXIL hot cache MB", DXIL_CACHE_BYTES.load(Relaxed) as f64 / (1024.0 * 1024.0));
    host::meter::gauge("gfx: engine DXIL hot cache entries", DXIL_CACHE_ENTRIES.load(Relaxed) as f64);
    host::meter::gauge("gfx: engine unique Layouts cached", UNIQUE_LAYOUTS.load(Relaxed) as f64);
    host::meter::gauge("gfx: engine unique RootSignatures cached", UNIQUE_ROOTS.load(Relaxed) as f64);
}

/// The engine root signature for a pipeline's stages `(visibility, &Bind)`. Convenience wrapper
/// for tests; production pipelines call `root_signature_arc` to avoid cloning `Bind` and to
/// deduplicate `Arc<Layout>` across pipelines sharing identical stages.
#[cfg(test)]
pub(crate) fn root_signature(dev: &ID3D12Device, stages: &[(D3D12_SHADER_VISIBILITY, &Bind)]) -> Result<(ID3D12RootSignature, Arc<Layout>), String> {
    let owned: Vec<(D3D12_SHADER_VISIBILITY, Arc<Bind>)> = stages
        .iter()
        .map(|&(vis, b)| {
            let mut copy = b.clone();
            if copy.fill_explicit.is_empty() && copy.fill_ranges.is_empty() && (!copy.expects.is_empty() || !copy.tables.is_empty()) {
                copy.compute_fills();
            }
            (vis, Arc::new(copy))
        })
        .collect();
    root_signature_inner(dev, &owned, false)
}

/// The engine root signature and shared `Arc<Layout>` for immutable cached stage `Arc<Bind>`s.
/// Deduplicates `Arc<Layout>` via `Weak<Layout>` keyed on `(dev, [(vis, bind.id), ...])`, so
/// two distinct shaders with identical serialized root-signature bytes but different `User`
/// meanings NEVER collide, while pipelines sharing identical stages share one `Arc<Layout>`
/// without cloning `Bind` or re-serializing the root signature.
pub(crate) fn root_signature_arc(dev: &ID3D12Device, stages: &[(D3D12_SHADER_VISIBILITY, Arc<Bind>)]) -> Result<(ID3D12RootSignature, Arc<Layout>), String> {
    root_signature_inner(dev, stages, true)
}

fn root_signature_inner(dev: &ID3D12Device, stages: &[(D3D12_SHADER_VISIBILITY, Arc<Bind>)], cache_layout: bool) -> Result<(ID3D12RootSignature, Arc<Layout>), String> {
    type LayoutKey = (usize, Vec<(i32, u64)>);
    static LAYOUTS: Mutex<Option<HashMap<LayoutKey, (ID3D12RootSignature, Weak<Layout>)>>> = Mutex::new(None);
    static LAYOUT_INSERTS: AtomicUsize = AtomicUsize::new(0);
    let dev_key = dev.as_raw() as usize;
    let layout_key = (cache_layout && !stages.is_empty() && stages.iter().all(|(_, b)| b.id != 0)).then(|| {
        (dev_key, stages.iter().map(|(vis, b)| (vis.0, b.id)).collect::<Vec<_>>())
    });
    if let Some(ref k) = layout_key {
        let mut g = LAYOUTS.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        if let Some((r, w)) = m.get(k) {
            if let Some(l) = w.upgrade() {
                LAYOUT_CACHE_HITS.hit();
                return Ok((r.clone(), l));
            }
        }
    }

    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut statics: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();
    static IDS: AtomicU64 = AtomicU64::new(1);
    let mut layout = Layout { id: IDS.fetch_add(1, Relaxed), ..Layout::default() };
    let mut dwords = 0;
    for (vis, b) in stages {
        let vis = *vis;
        if b.user_dwords > 0 {
            layout.user.push((params.len() as u32, b.user.clone(), b.user_dwords));
            dwords += b.user_dwords;
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: b.user_dwords } },
                ShaderVisibility: vis,
            });
        }
        for &(_, s) in &b.samplers {
            statics.push(D3D12_STATIC_SAMPLER_DESC { ShaderVisibility: vis, ..s });
        }
    }
    let mut views: Vec<(u8, u8)> = Vec::new();
    for (_, b) in stages {
        for (kind, list) in [(0u8, &b.root_cbv), (1, &b.root_srv), (2, &b.root_uav)] {
            for &i in list.iter() {
                if !views.contains(&(i, kind)) {
                    views.push((i, kind));
                }
            }
        }
    }
    let memory = stages.iter().find_map(|(_, b)| b.memory);
    let (mut dir_p, mut faults_p) = (None, None);
    for (i, kind) in views {
        let ty = [D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV][kind as usize];
        if kind == 1 && i == SLOT_TABLE {
            layout.slots = Some(params.len() as u32);
        } else if kind == 1 && i == RT_TABLE {
            layout.rt = Some(params.len() as u32);
        } else if kind == 1 && i == REMAINDERS {
            layout.remainders = Some(params.len() as u32);
        } else if memory.is_some_and(|m| kind == 1 && i == m.0) {
            dir_p = Some(params.len() as u32);
        } else if memory.is_some_and(|m| kind == 2 && i == m.1) {
            faults_p = Some(params.len() as u32);
        } else {
            layout.views.push((i, kind, params.len() as u32));
        }
        dwords += 2;
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: ty,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: i as u32, RegisterSpace: 1, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    layout.memory = dir_p.zip(faults_p);
    layout.binds = stages.iter().map(|(_, b)| b.clone()).collect();
    layout.reads_mask = layout
        .user
        .iter()
        .flat_map(|u| &u.1)
        .filter(|u| matches!(u.kind, UserKind::Table | UserKind::ViewAddress { .. } | UserKind::Constants))
        .map(|u| u.param)
        .chain(layout.views.iter().map(|v| v.0))
        .filter(|&p| p < 64)
        .fold(0u64, |b, p| b | 1 << p);
    for &(gp, kind, _) in &layout.views {
        if gp < 64 {
            layout.views_mask |= 1u64 << gp;
        }
        if kind == 2 {
            layout.views_has_uav = true;
        }
    }
    for (_, users, _) in &layout.user {
        for u in users {
            match u.kind {
                UserKind::Table => {
                    if u.param < 64 {
                        layout.user_tables_mask |= 1u64 << u.param;
                    }
                }
                UserKind::Constants => {
                    if u.param < 64 {
                        layout.user_consts_mask |= 1u64 << u.param;
                    }
                }
                UserKind::ViewAddress { .. } => layout.user_has_view_addr = true,
                UserKind::RootLimit => layout.user_has_root_limit = true,
                UserKind::GroupBase => layout.user_has_dynamic |= 1 << 0,
                UserKind::QuadMask { .. } => layout.user_has_dynamic |= 1 << 1,
                UserKind::Fp16Targets => layout.user_has_dynamic |= 1 << 2,
                UserKind::DispatchThreads => layout.user_has_dynamic |= 1 << 3,
                UserKind::MemoryBase => layout.user_has_dynamic |= 1 << 4,
            }
        }
    }
    for b in &layout.binds {
        for &(param, _, _, _) in &b.fill_explicit {
            if param < 64 {
                layout.fill_params_mask |= 1u64 << param;
            } else {
                layout.fill_params_overflow = true;
            }
        }
        for &(param, _, _) in &b.fill_ranges {
            if param < 64 {
                layout.fill_params_mask |= 1u64 << param;
            } else {
                layout.fill_params_overflow = true;
            }
        }
    }
    layout.has_fills = layout.binds.iter().any(|b| !b.fill_explicit.is_empty() || !b.fill_ranges.is_empty());
    if memory.is_some() && layout.memory.is_none() {
        return Err("a title-memory program without its directory and faults views".into());
    }
    if dwords > 64 {
        // ponytail: user data past the 64-dword root goes to a root constant buffer of a per-draw
        // page; not needed by the boot pipelines.
        return Err(format!("{dwords} root dwords (Direct3D 12 allows 64)"));
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: statics.len() as u32,
                pStaticSamplers: statics.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAGS(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT.0 | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED.0 | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED.0),
            },
        },
    };
    let (mut blob, mut err) = (None, None);
    if let Err(e) = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err)) } {
        let why = err.map(|e| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize())).into_owned() }).unwrap_or_default();
        return Err(format!("the engine root signature: {e} {why}"));
    }
    let blob = blob.ok_or("no root signature blob")?;
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) };
    // The root signature is shared by (device, serialized bytes); distinct `Bind`s with identical
    // bytes never share a `Layout` (the layout key includes every stage's unique `Bind.id`).
    static MADE: Mutex<Option<HashMap<(usize, Vec<u8>), ID3D12RootSignature>>> = Mutex::new(None);
    let r = {
        let mut g = MADE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        if let Some(r) = m.get(&(dev_key, bytes.to_vec())) {
            r.clone()
        } else {
            let r: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, bytes) }.map_err(|e| format!("the engine root signature: {e}"))?;
            crate::pipelib::root_made(r.as_raw() as usize, bytes);
            m.insert((dev_key, bytes.to_vec()), r.clone());
            UNIQUE_ROOTS.store(m.len(), Relaxed);
            r
        }
    };
    LAYOUT_CACHE_MISSES.hit();
    let arc_layout = Arc::new(layout);
    if let Some(k) = layout_key {
        let mut g = LAYOUTS.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        if let Some((existing_r, w)) = m.get(&k) {
            if let Some(existing_l) = w.upgrade() {
                return Ok((existing_r.clone(), existing_l));
            }
        }
        m.insert(k, (r.clone(), Arc::downgrade(&arc_layout)));
        if LAYOUT_INSERTS.fetch_add(1, Relaxed).is_multiple_of(256) {
            m.retain(|_, (_, w)| w.strong_count() > 0);
        }
        UNIQUE_LAYOUTS.store(m.len(), Relaxed);
    }
    Ok((r, arc_layout))
}

/// A pipeline from engine programs: the stream with each stage's engine DXIL and the engine root
/// signature in place (X-160 offsets), the rect geometry program for a rect pipeline. Err names
/// why there is none (counted).
pub(crate) fn stream(
    dev: &ID3D12Device,
    s: &mut [u8],
    stages: &[(usize, &'static str, &[u8])],
    keep: &mut Vec<Arc<[u8]>>,
    stage_refs: &mut Vec<(usize, DxilRef)>,
) -> Result<(ID3D12RootSignature, Arc<Layout>, Option<FadePlan>), String> {
    let mut progs = Vec::new();
    let pixel = stages.iter().find(|x| x.0 == 0x28).and_then(|x| shader::overrides::digest(x.2));
    let mut pair_ps = None;
    for &(off, stage, c) in stages {
        let key = shader::overrides::digest(c);
        // A mesh program the index gives only in pairs (lane G's `pairs N`): straight to its pair
        // for this pixel program (it has no plain form to look for first).
        let pairs_only = off == 0x10 && key.as_deref().and_then(result).is_some_and(|r| r.starts_with("pairs"));
        let p = match (pairs_only, key.as_deref(), pixel.as_deref()) {
            (true, Some(m), Some(px)) => match pair(m, px) {
                Some((ms, ps)) => {
                    PAIRS_USED.hit();
                    pair_ps = ps;
                    ms.map_err(|e| format!("{stage}: {e}"))?
                }
                None => {
                    NO_PAIR.hit();
                    return Err(format!("{stage}: no mesh pair of program {m} for pixel program {px} (a miss to report)"));
                }
            },
            _ => match program(c) {
            Ok(p) => {
                // Lane G: a mesh program packed for no pixel program (none in the store draws it).
                if off == 0x10 && pixel.is_some() && key.as_deref().and_then(result).as_deref() == Some("packed") {
                    PACKED_PAIRED.hit();
                    return Err(format!("{stage}: mesh program {} is packed (lane G: no pixel program draws it), here with pixel program {}: a miss to report", key.clone().unwrap_or_default(), pixel.clone().unwrap_or_default()));
                }
                p
            }
            // A mesh program with no program of its own: lane G's pair for this pixel program.
            Err(e) => match (off == 0x10, key.as_deref(), pixel.as_deref()) {
                (true, Some(m), Some(px)) => match pair(m, px) {
                    Some((ms, ps)) => {
                        PAIRS_USED.hit();
                        pair_ps = ps;
                        ms.map_err(|e| format!("{stage}: {e}"))?
                    }
                    None => return Err(format!("{stage}: {e} (and no mesh pair with pixel program {px})")),
                },
                _ => return Err(format!("{stage}: {e}")),
            },
            },
        };
        // The program's form must be its place's: a vertex one at a vertex subobject (1), a mesh
        // one at a mesh subobject (the console's 0x18, the PC's 0x19), pixel at the pixel place.
        let number = u32::from_le_bytes(s[off..off + 4].try_into().unwrap());
        let fits = match p.bind.stage.as_str() {
            "Vs" => off == 0x10 && number == 1,
            "Ms" => off == 0x10 && matches!(number, 0x18 | 0x19),
            "Ps" => off == 0x28,
            // Lane G's legacy geometry programs (0535c90): the title's vertex program feeds them.
            "Gs" => off == 0x70,
            _ => false,
        };
        if !fits {
            MESH_FORM.hit();
            return Err(format!("{stage}: an engine program in {} form at a place of subobject {number:#x}", p.bind.stage));
        }
        progs.push((off, stage, p));
    }
    let paired = pair_ps.is_some();
    if let Some(ps) = pair_ps {
        let ps = ps.map_err(|e| format!("PS: {e}"))?;
        if let Some(x) = progs.iter_mut().find(|x| x.0 == 0x28) {
            x.2 = ps;
        }
    }
    // The stage by its subobject number at its place (the console's: a mesh pipeline puts its
    // mesh program at the vertex place as 0x18 and its amplification program at the hull place
    // as 0x17, before pcrange moves them to the PC's numbers).
    let vis = |off: usize| match u32::from_le_bytes(s[off..off + 4].try_into().unwrap()) {
        1 => D3D12_SHADER_VISIBILITY_VERTEX,
        2 => D3D12_SHADER_VISIBILITY_PIXEL,
        3 => D3D12_SHADER_VISIBILITY_DOMAIN,
        4 => D3D12_SHADER_VISIBILITY_HULL,
        0x18 | 0x19 if off == 0x10 => D3D12_SHADER_VISIBILITY_MESH,
        0x17 | 0x18 => D3D12_SHADER_VISIBILITY_AMPLIFICATION,
        _ => D3D12_SHADER_VISIBILITY_GEOMETRY,
    };
    let binds: Vec<(D3D12_SHADER_VISIBILITY, Arc<Bind>)> = progs.iter().map(|(off, _, p)| (vis(*off), p.bind.clone())).collect();
    let (root, layout) = root_signature_arc(dev, &binds)?;
    // Lane D's fade form of the pixel program (`<key>.qm`), with its own root signature: made
    // into a pipeline at the first draw with a screen-door mask. A pair's own pixel program has
    // none. Uses `files_cached` so `.qm` DXIL is never pinned permanently.
    let fade = progs
        .iter()
        .find(|x| x.0 == 0x28)
        .filter(|_| !paired)
        .and_then(|(_, _, p)| files_cached(&format!("dxil/{}.qm", p.key), &p.key))
        .and_then(|q| q.ok())
        .and_then(|q| {
            let binds: Vec<(D3D12_SHADER_VISIBILITY, Arc<Bind>)> = progs
                .iter()
                .map(|(off, _, p)| (vis(*off), if *off == 0x28 { q.bind.clone() } else { p.bind.clone() }))
                .collect();
            root_signature_arc(dev, &binds).ok().map(|(r, l)| (r, l, q.dxil))
        });
    for (off, _, p) in &progs {
        s[off + 8..off + 16].copy_from_slice(&(p.dxil.as_ptr() as u64).to_le_bytes());
        s[off + 16..off + 24].copy_from_slice(&(p.dxil.len() as u64).to_le_bytes());
        keep.push(p.dxil.clone());
        stage_refs.push((off + 8, p.dxil_ref.clone()));
    }
    s[8..16].copy_from_slice(&(root.as_raw() as u64).to_le_bytes());
    ENGINE_PIPELINES.hit();
    Ok((root, layout, fade))
}

static ENGINE_COMPUTE: host::Counter = host::Counter::new("gfx: compute pipelines made from engine programs (VICTORY_SHADERS=engine)");

/// A compute pipeline's engine program: its root signature, layout and DXIL.
pub(crate) fn compute(dev: &ID3D12Device, cs: &[u8]) -> Result<(ID3D12RootSignature, Arc<Layout>, Arc<[u8]>), String> {
    let p = program(cs).map_err(|e| format!("CS: {e}"))?;
    if p.bind.stage != "Cs" {
        MESH_FORM.hit();
        return Err(format!("CS: an engine program in {} form", p.bind.stage));
    }
    let (root, layout) = root_signature_arc(dev, &[(D3D12_SHADER_VISIBILITY_ALL, p.bind.clone())])?;
    ENGINE_COMPUTE.hit();
    Ok((root, layout, p.dxil))
}

static BOUNDED_FORMS: host::Counter = host::Counter::new("gfx: bounded (.tc) forms of compute pipelines made (DispatchX in threads with a partial last group)");
static BOUNDED_REFUSED: host::Counter = host::Counter::new("gfx: bounded (.tc) forms refused (those dispatches run their last group whole)");
static BOUNDED_BUILD_DROPPED: host::Counter = host::Counter::new("gfx: bounded compute build inputs (stage ref, bind) released after decision");

/// Lane D's bounded form of a compute program (`<key>.tc.dxil` and `.tc.bind`: the DispatchX
/// thread counts as user data, `Other(271)`, and threads past them do nothing, as the console
/// masks them): made at its first partial dispatch, on a worker. Build inputs (`DxilRef`,
/// `Arc<Bind>`) are dropped immediately once `make()` decides the pipeline.
pub(crate) struct Bounded {
    build: Mutex<Option<(DxilRef, Arc<Bind>)>>,
    made: OnceLock<Option<(ID3D12PipelineState, ID3D12RootSignature, Arc<Layout>)>>,
}
unsafe impl Send for Bounded {}
unsafe impl Sync for Bounded {}

impl Bounded {
    /// The bounded form of `cs`'s engine program, if lane D made one.
    pub(crate) fn of(cs: &[u8]) -> Option<Arc<Bounded>> {
        Self::from_key(&shader::overrides::digest(cs)?)
    }
    /// The bounded form named `key` in the engine cache.
    pub(crate) fn from_key(key: &str) -> Option<Arc<Bounded>> {
        Self::files(key, ".tc")
    }
    /// `key`'s program with `form` (".tc": bounded; "": the plain one, for comparison).
    /// Cached with negative misses (so absent `.tc` forms don't re-probe disk) and `Weak<Bounded>`
    /// deduplication across pipelines sharing the same compute shader.
    pub(crate) fn files(key: &str, form: &str) -> Option<Arc<Bounded>> {
        static CACHE: Mutex<Option<HashMap<(String, String), Option<Weak<Bounded>>>>> = Mutex::new(None);
        let ck = (key.to_string(), form.to_string());
        {
            let mut g = CACHE.lock().unwrap();
            let m = g.get_or_insert_with(HashMap::new);
            if let Some(entry) = m.get(&ck) {
                match entry {
                    None => return None,
                    Some(w) => {
                        if let Some(a) = w.upgrade() {
                            return Some(a);
                        }
                    }
                }
            }
        }
        let bind_rel = format!("dxil/{key}{form}.bind");
        let dxil_rel = format!("dxil/{key}{form}.dxil");
        let built = cache_read_rel(&bind_rel).and_then(|b| {
            load_dxil_cached(&dxil_rel)?;
            let bind = parse(&String::from_utf8_lossy(&b)).ok()?;
            let bind = Arc::new(Bind { key: key.to_string(), ..bind });
            Some(Arc::new(Bounded {
                build: Mutex::new(Some((DxilRef::CacheRel(dxil_rel), bind))),
                made: OnceLock::new(),
            }))
        });
        let mut g = CACHE.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        if let Some(Some(w)) = m.get(&ck) {
            if let Some(a) = w.upgrade() {
                return Some(a);
            }
        }
        m.insert(ck, built.as_ref().map(Arc::downgrade));
        built
    }
    /// Tests: a bounded form of `dxil` with binding `bind`.
    #[cfg(test)]
    pub(crate) fn raw(dxil: &[u8], bind: Bind) -> Arc<Bounded> {
        Arc::new(Bounded {
            build: Mutex::new(Some((DxilRef::Inline(dxil.into()), Arc::new(bind)))),
            made: OnceLock::new(),
        })
    }
    /// Its pipeline, root and layout, made at the first partial dispatch, which waits for it
    /// (None: refused, counted). A partial dispatch never runs the plain form, whose threads past
    /// the count would run, while the bounded one is being made (the fade form's class).
    pub(crate) fn pipeline(self: &Arc<Self>) -> Option<&(ID3D12PipelineState, ID3D12RootSignature, Arc<Layout>)> {
        if let Some(p) = self.made.get() {
            return p.as_ref();
        }
        let t = std::time::Instant::now();
        let p = self.make();
        host::frames::add_pso_wait_us(t.elapsed().as_micros() as u64);
        p
    }
    /// Tests: whether its pipeline is decided (made or refused).
    #[cfg(test)]
    pub(crate) fn decided(&self) -> bool {
        self.made.get().is_some()
    }
    /// Tests: whether build inputs are still held (false immediately after `make()`).
    #[cfg(test)]
    pub(crate) fn has_build_inputs(&self) -> bool {
        self.build.lock().unwrap().is_some()
    }
    #[cfg(test)]
    pub(crate) fn made_now(&self) -> bool {
        self.make().is_some()
    }
    fn make(&self) -> Option<&(ID3D12PipelineState, ID3D12RootSignature, Arc<Layout>)> {
        self.made.get_or_init(|| {
            let (dxil_ref, bind) = self.build.lock().unwrap().take()?;
            BOUNDED_BUILD_DROPPED.hit();
            let dev = crate::device()?;
            let dxil = dxil_ref.resolve()?;
            let made = root_signature_arc(&dev, &[(D3D12_SHADER_VISIBILITY_ALL, bind)]).and_then(|(root, layout)| {
                let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
                    ..Default::default()
                };
                let r = crate::errors_expected(|| crate::pipelib::compute(&d, &dxil, |d| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(d) }));
                let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
                r.map(|p| (p, root, layout)).map_err(|e| e.to_string())
            });
            drop(dxil);
            match made {
                Ok(m) => {
                    BOUNDED_FORMS.hit();
                    Some(m)
                }
                Err(e) => {
                    if BOUNDED_REFUSED.hit() <= 4 {
                        host::log!("gfx: a bounded compute form refused: {e}");
                    }
                    None
                }
            }
        }).as_ref()
    }
}

/// Whether the console exports a colour target of this title format as FP16_ABGR (lane X's
/// export-format table, X-692: the class never depends on blend or alpha to coverage).
pub(crate) fn fp16_export(f: u32) -> bool {
    matches!(f,
        // 8-bit UNORM and SNORM, sRGB and BGRA/BGRX included
        28 | 29 | 31 | 49 | 51 | 61 | 63 | 87 | 88 | 91 | 93
        // R10G10B10A2_UNORM, R11G11B10_FLOAT, R9G9B9E5, B5G6R5, B5G5R5A1, B4G4R4A4, A8, R10G10B10_XR_BIAS
        | 24 | 26 | 67 | 85 | 86 | 115 | 65 | 89
        // 16-bit FLOAT
        | 10 | 34 | 54
        // the console's own
        | 100 | 101 | 103 | 111..=117 | 189)
}

/// A graphics stream's FP16-exported colour targets, bit n for target n, from its title formats
/// (X-160: formats at +0x284, count at +0x2a4; blend at +0x88, target 0's factors at +0x9c..):
/// with dual-source blending target 1 takes target 0's format.
pub(crate) fn fp16_targets(s: &[u8]) -> u32 {
    if s.len() < 0x2a8 {
        return 0;
    }
    let w = |o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
    let n = w(0x2a4).min(8) as usize;
    let mut bits = (0..n).filter(|&i| fp16_export(w(0x284 + 4 * i))).fold(0, |b, i| b | 1 << i);
    // D3D12_BLEND_SRC1_COLOR..INV_SRC1_ALPHA (16..19) in target 0's colour or alpha factors.
    let dual = [0x9c, 0xa0, 0xa8, 0xac].iter().any(|&o| (16..=19).contains(&w(o)));
    if dual && n > 0 {
        bits = bits & !2 | (bits & 1) << 1;
    }
    bits
}

#[cfg(test)]
#[test]
fn fp16_targets_by_title_format_and_dual_source() {
    let mut s = vec![0u8; 0x2b0];
    let put = |s: &mut Vec<u8>, o: usize, v: u32| s[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut s, 0x2a4, 3);
    put(&mut s, 0x284, 28); // RGBA8 unorm: FP16
    put(&mut s, 0x288, 2); // RGBA32 float: not
    put(&mut s, 0x28c, 10); // RGBA16 float: FP16
    assert_eq!(fp16_targets(&s), 0b101);
    put(&mut s, 0xa0, 17); // target 0 blends with INV_SRC1_COLOR: target 1 takes target 0's format
    assert_eq!(fp16_targets(&s), 0b111);
}

/// The engine cache's rect geometry program for a vertex program (its rectgs.tsv by digest),
/// returning both the transient resolved bytes and a reloadable `DxilRef`.
pub(crate) fn rect_gs(vs: &[u8]) -> Option<(Arc<[u8]>, DxilRef)> {
    static M: OnceLock<HashMap<String, String>> = OnceLock::new();
    let m = M.get_or_init(|| {
        use std::io::BufRead;
        let Ok(f) = std::fs::File::open(dir().join("rectgs.tsv")) else { return HashMap::new() };
        std::io::BufReader::new(f)
            .lines()
            .flatten()
            .filter_map(|l| l.split_once('\t').map(|(v, g)| (v.to_string(), g.to_string())))
            .collect()
    });
    let g = m.get(&shader::overrides::digest(vs)?)?;
    let rel = format!("rectgs/{g}.dxil");
    let bytes = load_dxil_cached(&rel)?;
    Some((bytes, DxilRef::CacheRel(rel)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_bind_parses() {
        let b = super::parse("xlate\t2\tabc\nstage\tPs\nspaces\t0\t1\t0\nuser_dwords\t12\nuser\t8\t0\tTable\t0\nsampler\t0\t85\t1\t1\t1\t0\t4\t1\t0\t0\t12\nroot_srv\t255\ntable_uav_write\t0\t8\n").unwrap();
        assert_eq!((b.stage.as_str(), b.user_dwords, b.user.len(), b.samplers.len(), b.root_srv.as_slice()), ("Ps", 12, 1, 1, &[255u8][..]));
        assert!(b.user[0].kind == super::UserKind::Table && b.user[0].dword == 8 && b.user[0].param == 0);
        let u = super::parse("user\t5\t0\tOther(263)\t0\nuser\t6\t1\tOther(258)\t8\n").unwrap();
        assert_eq!((u.user[0].kind, u.user[1].kind, u.user[1].in_param), (super::UserKind::GroupBase, super::UserKind::ViewAddress { high: true }, 8));
        let m = super::parse("user\t5\t0\tOther(256)\t1\nmemory\t254\t2097152\t65536\t2147483648\t253\t13194\n").unwrap();
        assert_eq!((m.user[0].kind, m.user[0].in_param, m.memory), (super::UserKind::MemoryBase, 1, Some((254, 253))));
        assert!(super::parse("memory\t254\t1024\t65536\t2147483648\t253\t13194\n").is_err(), "a directory of another shape is named");
        let q = super::parse("user\t9\t0\tOther(268)\t0\nuser\t10\t0\tOther(269)\t0\n").unwrap();
        assert_eq!((q.user[0].kind, q.user[1].kind), (super::UserKind::QuadMask { high: false }, super::UserKind::QuadMask { high: true }));
        assert_eq!(b.samplers[0].1.MaxLOD, 12.0);
        assert!(super::parse("root_view\t0\t1\t2\t3\t4\n").is_err(), "an item gfx cannot bind is named");
        // Lane S, round 3f: what slot 75's forced Z order can change (view writes).
        // The shape of run 19's impostor (PS_OctaVsplit): sampled textures named by
        // `table_uav_write`, no view of unordered access.
        let w = |t: &str| super::parse(t).unwrap().writes_views;
        let read = "stage\tPs\ntable_uav_write\t255\t4294967295\ntable_uav_write\t1\t64\nview\t1\t8\tsrv\ttex2d\t0\t0\nview\t0\t55\tsrv\traw\t0\t1524\n";
        assert!(!w(read), "a program that only reads its views");
        assert!(w(&format!("{read}view\t1\t9\tuav\ttex2d\t0\t0\n")), "a view of unordered access");
        assert!(!w(&format!("{read}root_uav\t3\t0\n")), "a root view only read");
        assert!(w(&format!("{read}root_uav\t3\t1\n")), "a root view written");
        assert!(w(&format!("{read}root_uav\t3\n")), "a root view whose line does not say");
        assert!(!w(&format!("{read}root_uav\t250\t1\n")), "the translator's own marks");
        assert!(w("stage\tPs\n"), "no view lines: not known");
        // The remainder table (t244) is a root SRV of its own, beside the slot table.
        let r = super::parse("root_srv\t255\nroot_srv\t244\n").unwrap();
        assert_eq!(r.root_srv, vec![255, super::REMAINDERS]);
    }

    #[test]
    fn compact_bind_fills_match_naive_reference() {
        let text = "\
            stage\tPs\n\
            table\t0\t0\n\
            table\t1\t10\n\
            table\t2\t4096\n\
            table\t3\t8192\n\
            view\t1\t0\tsrv\ttex2d\t0\t0\n\
            view\t1\t1\tuav\traw\t0\t0\n\
            view\t1\t5\tsrv\tstructured\t16\t0\n\
            view\t1\t5\tsrv\ttyped\t4\t0\n\
            view\t1\t9\tuav\ttex3d\t0\t0\n\
            view\t3\t5000\tsrv\traw\t0\t0\n\
            view\t3\t4095\tuav\traw\t0\t0\n\
            view\t4\theap\tsrv\traw\t0\t0\n\
            view\t4\troot\tsrv\traw\t0\t0\n";
        let b = super::parse(text).unwrap();

        // Naive reference implementation (the previous Layout::fill_entries flattening loop).
        let mut expected: Vec<(u8, u32, bool, u32)> = Vec::new();
        for e in &b.expects {
            if let super::Entry::Table(i) = e.entry {
                expected.push((e.param, i, e.access == super::Access::Uav, e.dim));
            }
        }
        for &(param, n) in &b.tables {
            for i in 0..n.min(4096) {
                if !b.expects.iter().any(|e| e.param == param && e.entry == super::Entry::Table(i)) {
                    expected.push((param, i, false, 1));
                }
            }
        }

        // Expand compact per-Bind representation and verify exact order and contents.
        let mut actual: Vec<(u8, u32, bool, u32)> = b.fill_explicit.clone();
        for &(param, start, end) in &b.fill_ranges {
            for i in start..end {
                actual.push((param, i, false, 1));
            }
        }
        assert_eq!(actual, expected, "compact fill_explicit + fill_ranges must expand identically to naive fill_entries");
        // Table 1 uncovered: 2..5 and 6..9; table 2 uncovered: 0..4096 (single range!); table 3 uncovered: 0..4095 (single range!).
        assert_eq!(b.fill_ranges, vec![(1, 2, 5), (1, 6, 9), (2, 0, 4096), (3, 0, 4095)]);
        // The named entries' span per table: table 1's entries 0..=9, table 3's 4095..=5000
        // (every named entry lies inside its table's span; tables with none have no span).
        assert_eq!(b.fill_spans, vec![(1, 0, 10), (3, 4095, 5001)]);
        for &(param, i, _, _) in &b.fill_explicit {
            assert!(b.fill_spans.iter().any(|&(p, first, end)| p == param && (first..end).contains(&i)), "named entry {param}/{i} inside a span");
        }
    }

    #[test]
    fn dxil_hot_cache_enforces_budget_dedups_weak_and_counts_reloads() {
        use std::sync::{Arc, Mutex};
        assert_eq!(super::parse_dxil_cache_budget(None), 256 * 1024 * 1024);
        assert_eq!(super::parse_dxil_cache_budget(Some("")), 256 * 1024 * 1024);
        assert_eq!(super::parse_dxil_cache_budget(Some("0")), 0);
        assert_eq!(super::parse_dxil_cache_budget(Some("16")), 16 * 1024 * 1024);
        assert_eq!(super::parse_dxil_cache_budget(Some("unbounded")), usize::MAX);
        assert_eq!(super::parse_dxil_cache_budget(Some("INF")), usize::MAX);

        let cache = Mutex::new(super::DxilHotCache::new(100, false));
        let load = |rel: &str, len: usize, tag: u8| {
            super::DxilHotCache::load_with(&cache, rel, |_| Some(vec![tag; len])).unwrap()
        };

        // First loads fit inside 100-byte budget.
        let (a1, k1, ev1, b1, n1) = load("dxil/a.dxil", 60, 1);
        assert_eq!((k1, ev1, b1, n1), (super::CacheLoadKind::FirstLoad, 0, 60, 1));
        let (a2, k2, ev2, b2, n2) = load("dxil/a.dxil", 60, 99);
        assert_eq!((k2, ev2, b2, n2), (super::CacheLoadKind::Hit, 0, 60, 1));
        assert!(Arc::ptr_eq(&a1, &a2));

        // Second item evicts first from hot map while keeping `bytes <= budget`.
        let (b_arc, kb, evb, bb, nb) = load("dxil/b.dxil", 60, 2);
        assert_eq!((kb, evb, bb, nb), (super::CacheLoadKind::FirstLoad, 1, 60, 1));

        // Because `a1` is still strongly held by caller, `Weak` upgrades and hits WITHOUT reloading!
        let (a3, k3, _, _, _) = load("dxil/a.dxil", 60, 77);
        assert_eq!(k3, super::CacheLoadKind::Hit);
        assert!(Arc::ptr_eq(&a1, &a3));

        // Drop all external references to `a` and evict it via `c` + `d`.
        drop((a1, a2, a3, b_arc));
        let (_, _, _, bytes_c, _) = load("dxil/c.dxil", 60, 3);
        let (_, _, _, bytes_d, _) = load("dxil/d.dxil", 60, 4);
        assert!(bytes_c <= 100 && bytes_d <= 100);

        // Reloading `a` after eviction & drop counts as a `Reload`.
        let (a_reloaded, kr, _, bytes_r, _) = load("dxil/a.dxil", 60, 1);
        assert_eq!(kr, super::CacheLoadKind::Reload);
        assert!(bytes_r <= 100);
        drop(a_reloaded);

        // Oversized item (> budget) succeeds without violating budget or wiping existing hot entry.
        let (big, kbig, evbig, bytes_big, entries_big) = load("dxil/big.dxil", 250, 5);
        assert_eq!((kbig, evbig, big.len()), (super::CacheLoadKind::FirstLoad, 0, 250));
        assert!(bytes_big <= 100 && entries_big == 1);
        drop(big);

        // Idle trim evicts hot entries down to target without disturbing subsequent reloads.
        {
            let mut g = cache.lock().unwrap();
            assert_eq!(g.entries_for_test(), 1);
            let ev_trim = g.trim_to(0);
            assert_eq!((ev_trim, g.bytes, g.entries_for_test()), (1, 0, 0));
        }
        let (_, k_after_trim, _, bytes_after_trim, _) = load("dxil/d.dxil", 60, 4);
        assert_eq!(k_after_trim, super::CacheLoadKind::Reload);
        assert_eq!(bytes_after_trim, 60);

        // Budget 0 keeps zero pinned bytes while still deduplicating live concurrent refs via Weak.
        let zero = Mutex::new(super::DxilHotCache::new(0, true));
        let (z1, kz1, _, bz1, nz1) = super::DxilHotCache::load_with(&zero, "dxil/z.dxil", |_| Some(vec![7; 64])).unwrap();
        assert_eq!((kz1, bz1, nz1), (super::CacheLoadKind::FirstLoad, 0, 0));
        let (z2, kz2, _, bz2, nz2) = super::DxilHotCache::load_with(&zero, "dxil/z.dxil", |_| Some(vec![8; 64])).unwrap();
        assert_eq!((kz2, bz2, nz2), (super::CacheLoadKind::Hit, 0, 0));
        assert!(Arc::ptr_eq(&z1, &z2));
    }

    #[test]
    fn root_signature_arc_deduplicates_identical_binds_and_rejects_user_collisions() {
        use std::sync::Arc;
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device, D3D12_SHADER_VISIBILITY_PIXEL};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIAdapter, IDXGIFactory4, DXGI_CREATE_FACTORY_FLAGS};

        let dev: ID3D12Device = unsafe {
            crate::debug_first();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };

        // Two distinct shaders with identical serialized root-signature bytes (user_dwords=2,
        // root_srv 255) but DIFFERENT User dword meanings (Table vs Constants).
        let bind_a = Arc::new(super::parse("stage\tPs\nuser_dwords\t2\nuser\t0\t0\tTable\t0\nroot_srv\t255\n").unwrap());
        let bind_b = Arc::new(super::parse("stage\tPs\nuser_dwords\t2\nuser\t0\t1\tConstants\t3\nroot_srv\t255\n").unwrap());
        assert_ne!(bind_a.id, bind_b.id);

        let hits0 = super::LAYOUT_CACHE_HITS.get();
        let (rs_a1, l_a1) = super::root_signature_arc(&dev, &[(D3D12_SHADER_VISIBILITY_PIXEL, bind_a.clone())]).unwrap();
        let (rs_a2, l_a2) = super::root_signature_arc(&dev, &[(D3D12_SHADER_VISIBILITY_PIXEL, bind_a.clone())]).unwrap();
        assert!(Arc::ptr_eq(&l_a1, &l_a2), "identical (vis, Arc<Bind>) must share Arc<Layout>");
        assert_eq!(rs_a1.as_raw(), rs_a2.as_raw(), "shared root signature");
        assert!(super::LAYOUT_CACHE_HITS.get() > hits0, "Layout cache hit must be counted");

        let (rs_b, l_b) = super::root_signature_arc(&dev, &[(D3D12_SHADER_VISIBILITY_PIXEL, bind_b.clone())]).unwrap();
        assert_eq!(rs_a1.as_raw(), rs_b.as_raw(), "identical root-sig bytes share ID3D12RootSignature");
        assert!(!Arc::ptr_eq(&l_a1, &l_b), "distinct Bind User meanings must NEVER collide in Layout cache");
        assert_ne!(l_a1.id, l_b.id);
        assert_eq!(l_a1.user[0].1[0].kind, super::UserKind::Table);
        assert_eq!(l_b.user[0].1[0].kind, super::UserKind::Constants);
    }

    #[test]
    fn first_line_reads_only_header_without_trailing_crlf() {
        let p = std::env::temp_dir().join(format!("engine-first-line-{}.tsv", std::process::id()));
        std::fs::write(&p, "engine=container\truntime=native-runtime-amd\r\nrow2\tignored\n").unwrap();
        assert_eq!(super::first_line(&p), "engine=container\truntime=native-runtime-amd");
        let _ = std::fs::remove_file(&p);
        assert_eq!(super::first_line(&p), "");
    }
}

// --- The list side -------------------------------------------------------------------------------
// In engine runs the title's root signature and root arguments are not handed to the PC list
// (the PC list holds the engine root signature of the pipeline that draws): they are kept per
// list, and every draw writes them into its pipeline's layout.

static PARAMS_PAST_64: host::Counter = host::Counter::new("gfx: title root arguments at a parameter past 63 (a root signature has at most 64: dropped)");

/// Values by title root parameter (a root signature has at most 64), with the set ones' bits.
struct Params {
    set: u64,
    v: [u64; 64],
}
impl Default for Params {
    fn default() -> Self {
        Params { set: 0, v: [0; 64] }
    }
}

fn set(m: &mut Params, param: u32, v: u64) {
    if param >= 64 {
        PARAMS_PAST_64.hit();
        return;
    }
    m.set |= 1 << param;
    m.v[param as usize] = v;
}

fn get(m: &Params, param: u32) -> Option<u64> {
    (param < 64 && m.set >> param & 1 != 0).then(|| m.v[param as usize])
}

/// A list's title root arguments (graphics).
#[derive(Default)]
pub(crate) struct ListState {
    /// By title root parameter (a root signature has at most 64): set bits, then the values.
    tables: Params,
    consts: Vec<Vec<u32>>,
    views: Params,
    /// The last draw's user data, its buffers kept for the next (`before_draw`).
    pub user_buf: Vec<(u32, Vec<u32>)>,
    /// The last draw's root views scratch buffer, kept for the next (`before_draw`).
    pub views_buf: Vec<(u8, u32, u8, u64, u64, u32)>,
    /// The engine root signature on the PC list now (its pointer; 0: none).
    root: usize,
    /// Last bound `(param, va)` for the immutable slot/remainder/RT/memory tables under `root`.
    last_slots: Option<(u32, u64)>,
    last_remainders: Option<(u32, u64)>,
    last_rt: Option<(u32, u64)>,
    last_memory: Option<(u32, u64, u32, u64)>,
    /// Last user-data constant payloads bound on the PC list under `root`, indexed by stage slot;
    /// bit `i` of `last_user_valid` is 1 while entry `i` matches what the PC list currently holds.
    last_user: Vec<(u32, Vec<u32>)>,
    last_user_valid: u64,
    /// Last `(our_param, kind, gpu_va)` bound on the PC list under `root`; bit `i` of
    /// `last_views_valid` is 1 while entry `i` matches what the PC list currently holds.
    last_bound_views: Vec<(u32, u8, u64)>,
    last_views_valid: u64,
    /// O(1) unchanged-draw cache for `before_draw_in_place` when `layout.id == last_layout_id`.
    last_layout_id: u64,
    last_views_home_gen: u64,
    last_views_all_aligned: bool,
    last_group_base: u32,
    last_quad_mask: u64,
    last_fp16: u32,
    last_threads: [u32; 3],
    last_memory_views: u32,
    last_program: u32,
    /// Bitmasks of title root parameters (< 64) modified since the last draw on `last_layout_id`.
    tables_dirty_since_draw: u64,
    consts_dirty_since_draw: u64,
    views_dirty_since_draw: u64,
    /// Fast 8-entry inline `fill_holes` cache on unfolded rings: `(layout_id, fill_tables_hash, epoch)`.
    fill_clean: [(u64, u64, u64); 8],
    fill_clean_next: u8,
    /// The dispatch part's first group in x (UserKind::GroupBase).
    pub group_base: u32,
    /// The draw's screen-door mask (UserKind::QuadMask; all ones: none).
    pub quad_mask: u64,
    /// The drawing pipeline's FP16-exported targets (UserKind::Fp16Targets).
    pub fp16: u32,
    /// Title memory at this bind (memdir.rs): directory, faults, view count.
    pub memory: Option<(u64, u64, u32)>,
    /// The pipeline's number, the tag title-memory faults carry (k=2, under 2^30).
    pub program: u32,
    /// The thread counts of the DispatchX being made (UserKind::DispatchThreads; all MAX: none).
    pub threads: [u32; 3],
    /// The DispatchX being made runs the pipeline's bounded form (`Bounded`).
    pub bounded: bool,
    /// The title root signature set last on this side of the list (its object; 0: none since
    /// the reset) and its places (None: none, or one with no place map: arguments by parameter).
    sig: usize,
    map: Option<Arc<[Slot]>>,
    /// The user data by place (places.rs), made at the first bind.
    store: Option<Box<Store>>,
    /// By parameter of the signature now: values read from a place written under an earlier
    /// signature (right: the console reads the same), and from a place another kind of argument
    /// wrote (the console reads those dwords as this argument).
    carried: u64,
    other: u64,
    /// The game list, for the contract check's call traces (trace.rs).
    pub list: usize,
}

/// One side's user data by place: each dword's value, what wrote it (0: nothing since the
/// list's reset; else places::TABLE, CONSTANTS, VIEW), and a table handle's high half (the
/// console keeps 32 bits at a table's place, the heap gives the rest).
struct Store {
    dw: [u32; DWORDS],
    hi: [u32; DWORDS],
    who: [u8; DWORDS],
}

static SIGNATURE_CHANGES: host::Counter = host::Counter::new("gfx: engine title root signatures changed on a list (its root arguments kept by place, as the console keeps them)");
static PLACES_CARRIED: host::Counter = host::Counter::new("gfx: engine draws reading a root argument through a place written under an earlier root signature (right by the console's place map)");
static PLACES_OTHER: host::Counter = host::Counter::new("gfx: engine draws reading a root argument at a place another kind of argument wrote (the console reads those dwords as it)");
static PLACED_LATE: host::Counter = host::Counter::new("gfx: lists with root arguments bound before a root signature with places, placed by the first one");
static PARAMS_PAST_SIGNATURE: host::Counter = host::Counter::new("gfx: title root arguments bound at a parameter the root signature set does not have (no place: kept by parameter only)");

impl ListState {
    /// The list records on a new PC list (sched.rs, a cut): the engine root signature is set
    /// again at the next draw.
    pub(crate) fn new_pc_list(&mut self) {
        self.root = 0;
        self.last_slots = None;
        self.last_remainders = None;
        self.last_rt = None;
        self.last_memory = None;
        self.last_user_valid = 0;
        self.last_views_valid = 0;
        self.last_layout_id = 0;
        self.tables_dirty_since_draw = !0;
        self.consts_dirty_since_draw = !0;
        self.views_dirty_since_draw = !0;
        self.fill_clean = [(0, 0, 0); 8];
        self.fill_clean_next = 0;
    }
    /// Set{Compute,Graphics}RootSignature (eager map form, used by tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn signature(&mut self, s: usize, map: Option<Arc<[Slot]>>) {
        self.signature_lazy(s, || map);
    }
    /// Set{Compute,Graphics}RootSignature with lazy `map` lookup so repeated binds of the same
    /// signature avoid cloning `Arc<[Slot]>`. The console's rule (xgs12_10.dll, both functions):
    /// the list takes the signature's parameter-to-place map and writes the heap bases at its
    /// places; no root argument is cleared, each later bind is written at the place the signature
    /// then current gives its parameter, and a draw reads each parameter at its place under the
    /// signature set now. So a change keeps the user data and reads the new signature's
    /// parameters out of it.
    pub(crate) fn signature_lazy(&mut self, s: usize, map: impl FnOnce() -> Option<Arc<[Slot]>>) {
        if s == self.sig {
            return;
        }
        if self.sig != 0 {
            SIGNATURE_CHANGES.hit();
        }
        self.sig = s;
        let had = std::mem::replace(&mut self.map, map()).is_some();
        (self.carried, self.other) = (0, 0);
        let Some(m) = self.map.clone() else { return };
        if had {
            self.heap_bases(&m);
            return self.read_places(&m);
        }
        // Bound with no places so far (before the list's first signature): placed by this one.
        let mut late = false;
        for (q, sl) in m.iter().enumerate().take(64).filter(|(_, s)| s.kind != places::HEAP) {
            let at = sl.place as usize;
            match sl.kind {
                places::TABLE => if let Some(h) = get(&self.tables, q as u32) {
                    self.write(at, &[h as u32], places::TABLE, (h >> 32) as u32);
                    late = true;
                },
                places::VIEW => if let Some(a) = get(&self.views, q as u32) {
                    self.write(at, &[a as u32, (a >> 32) as u32], places::VIEW, 0);
                    late = true;
                },
                _ => if let Some(c) = self.consts.get(q).filter(|c| !c.is_empty()).cloned() {
                    self.write(at, &c, places::CONSTANTS, 0);
                    late = true;
                },
            }
        }
        if late {
            PLACED_LATE.hit();
        }
        self.heap_bases(&m);
    }
    /// The heap bases the console writes at the signature's own places at every set (its
    /// SetDynamicResourcesToShaderInputs): a later parameter read there reads one.
    fn heap_bases(&mut self, m: &[Slot]) {
        for sl in m.iter().filter(|s| s.kind == places::HEAP) {
            self.write(sl.place as usize, &[0], places::HEAP, 0);
        }
    }
    /// The parameters of signature map `m`, read out of the user data by place.
    fn read_places(&mut self, m: &[Slot]) {
        let base_hi = crate::views::get().map_or(0, |v| (v.base() as u64 >> 32) as u32);
        let Self { store, tables, views, consts, carried, other, tables_dirty_since_draw, consts_dirty_since_draw, views_dirty_since_draw, .. } = self;
        *tables = Params::default();
        *views = Params::default();
        *tables_dirty_since_draw = !0;
        *consts_dirty_since_draw = !0;
        *views_dirty_since_draw = !0;
        consts.iter_mut().for_each(Vec::clear);
        let Some(st) = store else { return };
        for (q, sl) in m.iter().enumerate().take(64).filter(|(_, s)| s.kind != places::HEAP) {
            let p = sl.place as usize;
            let at = |i: usize| (p + i < DWORDS && st.who[p + i] != 0).then(|| (st.dw[p + i], st.who[p + i], st.hi[p + i]));
            let bit = 1u64 << q;
            match sl.kind {
                places::TABLE => if let Some((w, who, hi)) = at(0) {
                    let hi = if who == places::TABLE { hi } else {
                        *other |= bit;
                        base_hi
                    };
                    set(tables, q as u32, (hi as u64) << 32 | w as u64);
                    *carried |= bit;
                },
                places::VIEW => if let (Some((lo, a, _)), Some((hi, b, _))) = (at(0), at(1)) {
                    if a != places::VIEW || b != places::VIEW {
                        *other |= bit;
                    }
                    set(views, q as u32, (hi as u64) << 32 | lo as u64);
                    *carried |= bit;
                },
                _ => {
                    // The constants written from the place on (one nothing wrote ends them).
                    let n = (0..sl.n as usize).take_while(|&i| at(i).is_some()).count();
                    if n > 0 {
                        if consts.len() <= q {
                            consts.resize_with(q + 1, Vec::new);
                        }
                        consts[q].extend_from_slice(&st.dw[p..p + n]);
                        if st.who[p..p + n].iter().any(|&w| w != places::CONSTANTS) {
                            *other |= bit;
                        }
                        *carried |= bit;
                    }
                }
            }
        }
    }
    /// `words` at place `at` (a bind under the signature now).
    fn write(&mut self, at: usize, words: &[u32], who: u8, hi: u32) {
        let st = self.store.get_or_insert_with(|| Box::new(Store { dw: [0; DWORDS], hi: [0; DWORDS], who: [0; DWORDS] }));
        for (i, &w) in words.iter().enumerate().filter(|(i, _)| at + i < DWORDS) {
            (st.dw[at + i], st.who[at + i], st.hi[at + i]) = (w, who, hi);
        }
    }
    /// A bind at `param`: its place under the signature now (None: no places, or no such
    /// parameter, counted); it is no longer carried.
    fn bound(&mut self, param: u32) -> Option<usize> {
        if param < 64 {
            self.carried &= !(1 << param);
            self.other &= !(1 << param);
        }
        let m = self.map.as_ref()?;
        match m.get(param as usize).filter(|s| s.kind != places::HEAP) {
            Some(sl) => Some(sl.place as usize),
            None => {
                PARAMS_PAST_SIGNATURE.hit();
                None
            }
        }
    }
    /// The parameters read through a place an earlier signature's bind wrote.
    pub(crate) fn carried_bits(&self) -> u64 {
        self.carried
    }
    /// The parameters read at a place another kind of argument wrote.
    pub(crate) fn other_bits(&self) -> u64 {
        self.other
    }
    pub(crate) fn reset(&mut self) {
        let (mut consts, user_buf, views_buf, last_user, last_bound_views, mut store) = (
            std::mem::take(&mut self.consts),
            std::mem::take(&mut self.user_buf),
            std::mem::take(&mut self.views_buf),
            std::mem::take(&mut self.last_user),
            std::mem::take(&mut self.last_bound_views),
            self.store.take(),
        );
        consts.iter_mut().for_each(Vec::clear);
        if let Some(st) = store.as_mut() {
            st.who = [0; DWORDS];
        }
        *self = ListState {
            consts,
            user_buf,
            views_buf,
            last_user,
            last_bound_views,
            store,
            tables_dirty_since_draw: !0,
            consts_dirty_since_draw: !0,
            views_dirty_since_draw: !0,
            ..ListState::default()
        };
    }
    pub(crate) fn table(&mut self, param: u32, h: u64) {
        if get(&self.tables, param) != Some(h) {
            if param < 64 {
                self.tables_dirty_since_draw |= 1u64 << param;
            } else {
                self.tables_dirty_since_draw = !0;
            }
        }
        set(&mut self.tables, param, h);
        if let Some(at) = self.bound(param) {
            self.write(at, &[h as u32], places::TABLE, (h >> 32) as u32);
        }
    }
    /// The game handle of the table the title bound at root parameter `param`.
    pub(crate) fn table_of(&self, param: u32) -> Option<u64> {
        get(&self.tables, param)
    }
    pub(crate) fn constants(&mut self, param: u32, n: u32, src: *const u32, off: u32) {
        let p = param as usize;
        if self.consts.len() <= p {
            self.consts.resize_with(p + 1, Vec::new);
        }
        let v = &mut self.consts[p];
        let end = (off + n) as usize;
        let words = unsafe { std::slice::from_raw_parts(src, n as usize) };
        let changed = if v.len() < end {
            v.resize(end, 0);
            v[off as usize..end].copy_from_slice(words);
            true
        } else if &v[off as usize..end] != words {
            v[off as usize..end].copy_from_slice(words);
            true
        } else {
            false
        };
        if changed {
            if param < 64 {
                self.consts_dirty_since_draw |= 1u64 << param;
            } else {
                self.consts_dirty_since_draw = !0;
            }
        }
        if let Some(at) = self.bound(param) {
            self.write(at + off as usize, words, places::CONSTANTS, 0);
        }
    }
    pub(crate) fn view(&mut self, param: u32, addr: u64) {
        if get(&self.views, param) != Some(addr) {
            if param < 64 {
                self.views_dirty_since_draw |= 1u64 << param;
            } else {
                self.views_dirty_since_draw = !0;
            }
        }
        set(&mut self.views, param, addr);
        if let Some(at) = self.bound(param) {
            self.write(at, &[addr as u32, (addr >> 32) as u32], places::VIEW, 0);
        }
    }
    /// The census: each root view the title bound, its game address and first four words.
    pub(crate) fn views_text(&self) -> String {
        (0..64u32).filter_map(|p| get(&self.views, p).map(|a| (p, a))).map(|(p, a)| {
            let words = if crate::readable(a as usize, 16) { format!(" {:?}", unsafe { std::ptr::read_unaligned(a as *const [f32; 4]) }) } else { String::new() };
            format!("root {p} at {a:#x}{words}")
        }).collect::<Vec<_>>().join(", ")
    }
}

static MEMORY_UNMADE: host::Counter = host::Counter::new("gfx: title-memory binds with no directory (it could not be made: the program reads zeros)");
static VIEWS_UNSET: host::Counter = host::Counter::new("gfx: engine draws with a root view at a place nothing on the list wrote (the sink buffer, limit 0: the program reads 0 there)");
static RT_TABLE_UNSET: host::Counter = host::Counter::new("gfx: engine draws that trace with no ray-tracing registry yet (t249 the empty one: no ray traced)");
static TABLES_UNSET: host::Counter = host::Counter::new("gfx: engine draws with a user-data table at a place nothing on the list wrote (0 given)");
static SAMPLER_TABLES: host::Counter = host::Counter::new("gfx: engine user-data sampler tables");

/// The user-data value of a table bound at game handle `h`: a view table's first descriptor's
/// byte offset in the title's heap (slot x 32); a sampler table's (its real handle) slot x 16.
fn table_value(h: u64) -> u32 {
    if let Some(v) = crate::views::get().filter(|v| v.game_slot(h as usize).is_some()) {
        return (h as usize - v.base()) as u32;
    }
    SAMPLER_TABLES.hit();
    let (start, incr) = crate::sampler_heap_gpu().unwrap_or((0, 1));
    (h.saturating_sub(start) / incr.max(1) * 16) as u32
}

/// What a draw of an engine pipeline puts on the PC list (the caller makes the calls): its root
/// signature when it is not there yet, each stage's user data, the slot table, the root views
/// (title parameter, our parameter, kind 0 CBV 1 SRV 2 UAV, the title's address, its card address,
/// the bytes behind it).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Apply {
    pub root: Option<ID3D12RootSignature>,
    pub user: Vec<(u32, Vec<u32>)>,
    pub slots: Option<(u32, u64)>,
    pub views: Vec<(u8, u32, u8, u64, u64, u32)>,
    /// Title memory: (directory parameter, its address, faults parameter, its address).
    pub memory: Option<(u32, u64, u32, u64)>,
    /// Native ray tracing's registry: (parameter, its address).
    pub rt: Option<(u32, u64)>,
    /// The remainder table: (parameter, its address).
    pub remainders: Option<(u32, u64)>,
}

/// Metadata returned by [`before_draw_in_place`]: computed `user_buf` and `views_buf` stay on
/// `ListState` (avoiding `mem::take`, `give_back` second lock, and `ID3D12RootSignature::clone`)
/// and bitmasks identify which user-constant / root-view slots actually changed on the PC list.
pub(crate) struct ApplyInPlace {
    pub root_raw: *mut std::ffi::c_void,
    pub slots: Option<(u32, u64)>,
    pub memory: Option<(u32, u64, u32, u64)>,
    pub rt: Option<(u32, u64)>,
    pub remainders: Option<(u32, u64)>,
    pub user_dirty: u64,
    pub views_dirty: u64,
}

static ENGINE_VIEWS_CACHED: host::Counter = host::Counter::new("gfx: engine draws reusing cached root views (mem::home_gen unchanged)");
static ENGINE_USER_CACHED: host::Counter = host::Counter::new("gfx: engine draws reusing cached user data (no inputs changed)");

/// Populate `st.user_buf` and `st.views_buf` in place and return only the PC-list root bindings
/// that changed since the previous draw under the active root signature.
pub(crate) fn before_draw_in_place(st: &mut ListState, root: &ID3D12RootSignature, layout: &Layout) -> ApplyInPlace {
    st.memory = layout.memory.and_then(|_| crate::memdir::bind());
    if layout.memory.is_some() && st.memory.is_none() {
        MEMORY_UNMADE.hit();
    }
    let root_ptr = root.as_raw();
    let new_root = st.root != root_ptr as usize;
    if new_root {
        st.root = root_ptr as usize;
        st.last_slots = None;
        st.last_remainders = None;
        st.last_rt = None;
        st.last_memory = None;
        st.last_user_valid = 0;
        st.last_views_valid = 0;
    }
    let same_layout = !new_root && layout.id != 0 && st.last_layout_id == layout.id;
    let cur_home_gen = mem::home_gen();
    let views_clean = same_layout
        && st.last_views_all_aligned
        && cur_home_gen == st.last_views_home_gen
        && (st.views_dirty_since_draw & layout.views_mask) == 0
        && layout.views.len() <= 64
        && st.views_buf.len() == layout.views.len();
    // The root views first: their card addresses and the bytes behind each (RootLimit). One the
    // title had not bound is the sink buffer with 0 bytes (a program's read there gives 0).
    // (title parameter, our parameter, kind, title address, card address, bytes behind it)
    let _part_views = crate::part_sampled(210, "part engine: views");
    let mut views = std::mem::take(&mut st.views_buf);
    let mut views_dirty = 0u64;
    if views_clean {
        if !layout.views.is_empty() {
            ENGINE_VIEWS_CACHED.hit();
            if layout.views_has_uav {
                for &(_, _, kind, a, _, limit) in &views {
                    if kind == 2 && a != 0 && limit != 0 {
                        crate::bufwrites::record(a, limit as u64, crate::bufwrites::KIND_ROOT_UAV);
                    }
                }
            }
        }
    } else {
        views.clear();
        let mut all_aligned = true;
        if st.last_bound_views.len() < layout.views.len() {
            st.last_bound_views.resize(layout.views.len(), (0, 0, 0));
        }
        for (vi, &(gp, kind, i)) in layout.views.iter().enumerate() {
            let access = if kind == 2 { mem::Access::Write } else { mem::Access::Read };
            let entry = match get(&st.views, gp as u32).filter(|&a| a != 0) {
                Some(a) => {
                    let (gpu, limit) = crate::root_view(a, access);
                    if kind == 2 && limit != 0 {
                        crate::bufwrites::record(a, limit as u64, crate::bufwrites::KIND_ROOT_UAV);
                    }
                    (gp, i, kind, a, gpu, limit)
                }
                None => {
                    VIEWS_UNSET.hit();
                    (gp, i, kind, 0, crate::sink_va(), 0)
                }
            };
            let aligned = !(kind == 0 && entry.4 % 256 != 0);
            all_aligned &= aligned;
            let key = (i, kind, entry.4);
            let unchanged = !new_root
                && vi < 64
                && (st.last_views_valid >> vi) & 1 != 0
                && st.last_bound_views[vi] == key
                && aligned;
            if !unchanged {
                if vi < 64 {
                    st.last_bound_views[vi] = key;
                    st.last_views_valid |= 1u64 << vi;
                    views_dirty |= 1u64 << vi;
                }
            }
            views.push(entry);
        }
        if layout.views.len() < 64 {
            st.last_views_valid &= (1u64 << layout.views.len()) - 1;
        }
        st.last_views_home_gen = cur_home_gen;
        st.last_views_all_aligned = all_aligned;
    }
    drop(_part_views);
    let _part_user = crate::part_sampled(211, "part engine: user");
    let cur_mem_views = st.memory.map_or(0, |m| m.2);
    let dyn_mask = layout.user_has_dynamic;
    let dyn_unchanged = (dyn_mask == 0)
        || (((dyn_mask & (1 << 0)) == 0 || st.group_base == st.last_group_base)
            && ((dyn_mask & (1 << 1)) == 0 || st.quad_mask == st.last_quad_mask)
            && ((dyn_mask & (1 << 2)) == 0 || st.fp16 == st.last_fp16)
            && ((dyn_mask & (1 << 3)) == 0 || st.threads == st.last_threads)
            && ((dyn_mask & (1 << 4)) == 0
                || (cur_mem_views == st.last_memory_views && st.program == st.last_program)));
    let user_clean = same_layout
        && !layout.user_has_view_addr
        && (st.tables_dirty_since_draw & layout.user_tables_mask) == 0
        && (st.consts_dirty_since_draw & layout.user_consts_mask) == 0
        && (views_dirty == 0 || !layout.user_has_root_limit)
        && dyn_unchanged
        && layout.user.len() <= 64
        && st.user_buf.len() == layout.user.len();
    let mut user = std::mem::take(&mut st.user_buf);
    let mut user_dirty = 0u64;
    if user_clean {
        if !layout.user.is_empty() {
            ENGINE_USER_CACHED.hit();
        }
    } else {
        let limit_of = |param: u8| views.iter().find(|v| v.0 == param).map_or(0, |v| v.5);
        user.resize_with(layout.user.len(), Default::default);
        user.truncate(layout.user.len());
        if st.last_user.len() < layout.user.len() {
            st.last_user.resize_with(layout.user.len(), Default::default);
        }
        for (ui, ((param, users, n), (p, vals))) in layout.user.iter().zip(user.iter_mut()).enumerate() {
            *p = *param;
            vals.clear();
            vals.resize(*n as usize, 0);
            for u in users {
                let table = || get(&st.tables, u.param as u32).or_else(|| {
                    TABLES_UNSET.hit();
                    None
                });
                let v = match u.kind {
                    UserKind::Table => table().map_or(0, table_value),
                    UserKind::Constants => st.consts.get(u.param as usize).and_then(|c| c.get(u.in_param as usize)).copied().unwrap_or(0),
                    UserKind::GroupBase => st.group_base,
                    UserKind::QuadMask { high } => if high { (st.quad_mask >> 32) as u32 } else { st.quad_mask as u32 },
                    UserKind::Fp16Targets => st.fp16,
                    UserKind::DispatchThreads => st.threads.get(u.in_param as usize).copied().unwrap_or(u32::MAX),
                    UserKind::RootLimit => limit_of(u.param),
                    UserKind::MemoryBase => match u.in_param {
                        0 => crate::memdir::BASE,
                        1 => cur_mem_views,
                        _ => st.program,
                    },
                    UserKind::ViewAddress { high } => {
                        let a = table().map_or(0, |h| crate::views::address(h as usize + u.in_param as usize * 4));
                        if high { (a >> 32) as u32 } else { a as u32 }
                    }
                };
                if let Some(x) = vals.get_mut(u.dword as usize) {
                    *x = v;
                }
            }
            let unchanged = !new_root
                && ui < 64
                && (st.last_user_valid >> ui) & 1 != 0
                && st.last_user[ui].0 == *p
                && st.last_user[ui].1.as_slice() == vals.as_slice();
            if !unchanged {
                if ui < 64 {
                    st.last_user[ui].0 = *p;
                    st.last_user[ui].1.clear();
                    st.last_user[ui].1.extend_from_slice(vals);
                    st.last_user_valid |= 1u64 << ui;
                    user_dirty |= 1u64 << ui;
                }
            }
        }
        if layout.user.len() < 64 {
            st.last_user_valid &= (1u64 << layout.user.len()) - 1;
        }
    }
    if same_layout {
        st.views_dirty_since_draw &= !layout.views_mask;
        st.tables_dirty_since_draw &= !layout.user_tables_mask;
        st.consts_dirty_since_draw &= !layout.user_consts_mask;
    } else {
        st.last_layout_id = layout.id;
        st.views_dirty_since_draw = 0;
        st.tables_dirty_since_draw = 0;
        st.consts_dirty_since_draw = 0;
    }
    st.last_group_base = st.group_base;
    st.last_quad_mask = st.quad_mask;
    st.last_fp16 = st.fp16;
    st.last_threads = st.threads;
    st.last_memory_views = cur_mem_views;
    st.last_program = st.program;
    // Every root parameter the layout declares is bound (a root view has no bounds: one left
    // unset reads whatever the card finds at its address, a page fault and the device removed):
    // the real table, else zeros (a read-only zero buffer for what is read; the sink for the
    // faults buffer, written).
    let memory_val = layout.memory.map(|(dp, fp)| match st.memory {
        Some((dv, fv, _)) => (dp, dv, fp, fv),
        None => (dp, zero_va(), fp, crate::sink_va()),
    });
    let memory = if memory_val != st.last_memory {
        st.last_memory = memory_val;
        memory_val
    } else {
        None
    };
    let rt_val = layout.rt.and_then(|i| match crate::memdir::rt_table() {
        0 => {
            RT_TABLE_UNSET.hit();
            crate::memdir::empty_rt_table().map(|va| (i, va))
        }
        va => Some((i, va)),
    });
    let rt = if rt_val != st.last_rt {
        st.last_rt = rt_val;
        rt_val
    } else {
        None
    };
    // The title parameters the programs read, against those read through an earlier
    // signature's place or another kind's.
    let reads = layout.reads_mask;
    if st.carried & reads != 0 {
        PLACES_CARRIED.hit();
    }
    if st.other & reads != 0 {
        PLACES_OTHER.hit();
    }
    drop(_part_user);
    contract::check(st, layout, &views);
    {
        let _part_fh = crate::part_sampled(212, "part engine: fill_holes");
        fill_holes(st, layout);
    }
    let remainders_val = layout.remainders.map(|i| {
        (i, crate::views::remainders_va().unwrap_or_else(|| {
            ROOTS_ZERO.hit();
            zero_va()
        }))
    });
    let remainders = if remainders_val != st.last_remainders {
        st.last_remainders = remainders_val;
        remainders_val
    } else {
        None
    };
    let slots_val = layout.slots.map(|i| {
        (i, slot_table().map_or_else(|| {
            ROOTS_ZERO.hit();
            zero_va()
        }, |t| t.2))
    });
    let slots = if slots_val != st.last_slots {
        st.last_slots = slots_val;
        slots_val
    } else {
        None
    };
    st.user_buf = user;
    st.views_buf = views;
    ApplyInPlace {
        root_raw: if new_root { root_ptr } else { std::ptr::null_mut() },
        slots,
        memory,
        rt,
        remainders,
        user_dirty,
        views_dirty,
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn before_draw(st: &mut ListState, root: &ID3D12RootSignature, layout: &Layout) -> Apply {
    let meta = before_draw_in_place(st, root, layout);
    let user = std::mem::take(&mut st.user_buf);
    let views = std::mem::take(&mut st.views_buf);
    st.last_layout_id = 0;
    Apply {
        root: (!meta.root_raw.is_null()).then(|| root.clone()),
        user,
        slots: meta.slots,
        views,
        memory: meta.memory,
        rt: meta.rt,
        remainders: meta.remainders,
    }
}

static ROOTS_ZERO: host::Counter = host::Counter::new("gfx: engine root tables bound at the zero buffer (the slot or remainder table not made yet)");

/// A read-only buffer of zeros as large as the largest table a root SRV names (the slot table):
/// what a declared root SRV with nothing of its own reads.
fn zero_va() -> u64 {
    static Z: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    Z.get_or_init(|| {
        let dev = crate::device()?;
        let width = (bytes() as u64).max(crate::views::host_slots() as u64 * 4).next_multiple_of(1 << 16);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.ok()?;
        host::log!("gfx: the zero buffer for unset root tables: {} MiB", width >> 20);
        r
    })
    .as_ref()
    .map_or(0, |r| unsafe { r.GetGPUVirtualAddress() })
}

static HOLES: host::Counter = host::Counter::new("gfx: engine draws whose programs read a table entry with no view of its own (given a null view)");
pub(crate) static NULLS_ZERO_RECORD: host::Counter = host::Counter::new("gfx: null views given at entries whose game record is zero (the console reads a null descriptor there too)");
pub(crate) static NULLS_MADE_HERE: host::Counter = host::Counter::new("gfx: null views given at entries where the game made a view through the API (its host slot another's since, or a retaken ring chunk: the console reads that view there, a lost view)");
pub(crate) static NULLS_READS_ZERO: host::Counter = host::Counter::new("gfx: null views given at entries whose game record is not zero but reads as a null descriptor on the console (a buffer of 0 records, or only its first dword set: the game's free-list link)");
pub(crate) static NULLS_GAME_RECORD: host::Counter = host::Counter::new("gfx: null views given at entries whose game record is a console descriptor gfx never saw made (decoded in the log: a lost view)");

/// What the console reads through a game record gfx made no view for (`fill_holes`), by the
/// GFX10 descriptor rules (RDNA 2 ISA): 0 a zero record; 1 a record that reads as null there
/// too; 2 a descriptor that reads memory. A buffer descriptor's dword 2 is its record count: 0
/// puts every access out of range (0). An image descriptor needs its format and size (dword 1
/// up): a record with only dword 0 set (all 10 non-zero records among run 32's 32 logged fills:
/// 0x1f40, 0xe60c, 0x10f1f..., in shape the game's free-list links of X-548) has format 0 and
/// type 0, and reads 0 as either kind.
pub(crate) fn console_record(rec: [u64; 4], buffer: bool) -> u8 {
    let d = |i: usize| (rec[i / 2] >> (32 * (i % 2))) as u32;
    if rec == [0; 4] {
        0
    } else if (1..8).all(|i| d(i) == 0) || (buffer && d(2) == 0) {
        1
    } else {
        2
    }
}

/// A console descriptor's fields for the log (`console_record` 2): a buffer's base, stride,
/// record count and dword 3; an image's base (256-byte units), format, width, height and type.
fn decoded(rec: [u64; 4], buffer: bool) -> String {
    let d = |i: usize| (rec[i / 2] >> (32 * (i % 2))) as u32;
    if buffer {
        format!("buffer base {:#x} stride {} records {} dword3 {:#x}", d(0) as u64 | (d(1) as u64 & 0xffff) << 32, d(1) >> 16 & 0x3fff, d(2), d(3))
    } else {
        format!("image base {:#x} format {} width {} height {} type {}", (d(0) as u64 | (d(1) as u64 & 0xff) << 32) << 8, d(1) >> 20 & 0x1ff, (d(1) >> 30 | (d(2) & 0xfff) << 2) + 1, (d(2) >> 14 & 0x3fff) + 1, d(3) >> 28)
    }
}

#[cold]
fn fill_hole_slow(
    views: &crate::views::Views,
    dev: &mut Option<ID3D12Device>,
    filled: &mut bool,
    game: usize,
    param: u8,
    i: u32,
    uav: bool,
    dim: u32,
    key: &str,
) {
    if dev.is_none() {
        *dev = crate::device();
    }
    let Some(d) = dev.as_ref() else { return };
    // What the console reads there: the game's own 32-byte record at the slot. Zero is
    // a null descriptor on the console too (reads give 0, as our null view); bytes are
    // a record gfx never saw made (the game wrote it itself) or another slot's.
    // SAFETY: a slot of the view table (`slot_hole_check` verified `s < slots`), the game's own memory.
    let rec: [u64; 4] = unsafe { std::ptr::read_unaligned(game as *const [u64; 4]) };
    let buffer = dim <= 1;
    // (r3k) gfx writes nothing into the game's records, so where the game made a view
    // through the API (this handle has one on record, or a tag with VICTORY_SLOT_TRUTH)
    // the record is zero here but the console's holds that view's descriptor: a lost
    // view, whatever the bytes say. Only the rest are judged by the record.
    let made_here = crate::views::dim(game).is_some() || crate::views::truth::is_tag(&unsafe { std::mem::transmute::<[u64; 4], [u32; 8]>(rec) });
    let kind = if made_here { 3 } else { console_record(rec, buffer) };
    [&NULLS_ZERO_RECORD, &NULLS_READS_ZERO, &NULLS_GAME_RECORD, &NULLS_MADE_HERE][kind as usize].hit();
    // A lost view: what the console's descriptor names (the first 32).
    static LOST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if kind == 2 && LOST.load(Relaxed) < 32 && LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
        host::log!("gfx: a console descriptor gfx never saw made at table {param} entry {i} of program {key}: {} (record {rec:x?})", decoded(rec, buffer));
    }
    // Which programs and entries (the next run names the passes): the first 32.
    static NAMED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if NAMED.load(Relaxed) < 32 && NAMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
        host::log!("gfx: a null view given at table {param} entry {i} ({}; game slot {:?}, the game's record {rec:x?}) of program {key}", if crate::views::written(game) == Some(true) { "its host slot taken by another game slot" } else { "never written" }, views.game_slot(game));
    }
    crate::views::fill_null(d, game, uav, dim);
    *filled = true;
}

#[inline]
fn fill_hole_entry(
    views: &crate::views::Views,
    unfolded: Option<(usize, usize, u32)>,
    base: usize,
    slots: usize,
    dev: &mut Option<ID3D12Device>,
    filled: &mut bool,
    any_active_pending: &mut bool,
    now: u64,
    h: u64,
    param: u8,
    i: u32,
    uav: bool,
    dim: u32,
    key: &str,
) {
    let game = (h as usize).wrapping_add(i as usize * crate::views::RECORD);
    let Some(off) = game.checked_sub(base) else { return };
    let s = off / crate::views::RECORD;
    if s >= slots {
        return;
    }
    let (mut pid, mut own) = views.slot_hole_check(s, unfolded);
    if pid != 0 && crate::pending::needs_check(pid) {
        if crate::remake_pending(game, now) {
            (pid, own) = views.slot_hole_check(s, unfolded);
        }
        if pid != 0 && crate::pending::needs_check(pid) {
            *any_active_pending = true;
        }
    }
    if !own {
        fill_hole_slow(views, dev, filled, game, param, i, uav, dim, key);
    }
}

#[inline]
fn fill_tables_hash(tables: &Params, mut mask: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    while mask != 0 {
        let p = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let val = if (tables.set >> p) & 1 != 0 { tables.v[p] } else { 0 };
        h ^= ((p as u64) + 1) ^ val.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// The longest span of a table's named entries `fill_holes` checks whole before its entries.
const NAMED_SPAN_MOST: u32 = 256;

/// Every table entry the stages' bind files say their programs read (`view` lines and `table`
/// counts) holds a view of its own; one that does not (never written, or its host slot since
/// another slot's) is given a null view of the program's kind before the draw.
fn fill_holes(st: &mut ListState, layout: &Layout) {
    if !layout.has_fills {
        return;
    }
    let Some(views) = crate::views::get() else { return };
    let unfolded = views.unfolded_ring_geom();
    #[cfg(test)]
    let by_block = !TEST_FILL_BY_SLOT.get();
    #[cfg(not(test))]
    let by_block = true;
    let epoch = crate::pending::change_epoch();
    let cacheable = unfolded.is_some() && !layout.fill_params_overflow && layout.id != 0;
    let thash = if cacheable { fill_tables_hash(&st.tables, layout.fill_params_mask) } else { 0 };
    // On an unfolded 2M heap (`host_ring == game_ring`), `holds_own` transitions monotonically
    // `false -> true` and never reverts. Check the 8-entry inline `(layout_id, tables_hash, epoch)`
    // cache so alternating pipelines with unchanged fill tables skip the scan in O(1).
    if cacheable {
        let key = (layout.id, thash, epoch);
        if st.fill_clean.contains(&key) {
            return;
        }
    }
    let base = views.base();
    let slots = views.slots_len();
    let mut dev: Option<ID3D12Device> = None;
    let mut filled = false;
    let mut any_active_pending = false;
    let now = host::meter::presents();
    for b in &layout.binds {
        // The named entries of each table as one span first: where every slot of the span holds
        // a view of its own and none is due, the loop below would do nothing at any entry (a
        // table not bound is skipped there too). A span with a slot between the named entries
        // that is not so only sends the draw through the loop, as before.
        let named_clean = by_block
            && !b.fill_spans.is_empty()
            && unfolded.is_some_and(|(a, b_hi, host_base)| {
                b.fill_spans.iter().all(|&(param, first, end)| match get(&st.tables, param as u32) {
                    None => true,
                    // (A span far longer than its named entries is not worth reading whole.)
                    Some(_) if end - first > NAMED_SPAN_MOST => false,
                    Some(h) => (h as usize)
                        .wrapping_add(first as usize * crate::views::RECORD)
                        .checked_sub(base)
                        .is_some_and(|off| views.ring_range_clean(off / crate::views::RECORD, (end - first) as usize, a, b_hi, host_base)),
                })
            });
        let mut last_param = u8::MAX;
        let mut last_h: Option<u64> = None;
        for &(param, i, uav, dim) in if named_clean { &[][..] } else { &b.fill_explicit[..] } {
            if param != last_param {
                last_param = param;
                last_h = get(&st.tables, param as u32);
            }
            let Some(h) = last_h else { continue };
            fill_hole_entry(views, unfolded, base, slots, &mut dev, &mut filled, &mut any_active_pending, now, h, param, i, uav, dim, &b.key);
        }
        for &(param, start, end) in &b.fill_ranges {
            let Some(h) = get(&st.tables, param as u32) else { continue };
            if let Some((a, b_hi, host_base)) = unfolded.filter(|_| by_block) {
                let first_game = (h as usize).wrapping_add(start as usize * crate::views::RECORD);
                if let Some(off) = first_game.checked_sub(base) {
                    let s0 = off / crate::views::RECORD;
                    let cnt = end.saturating_sub(start) as usize;
                    if views.ring_range_clean(s0, cnt, a, b_hi, host_base) {
                        continue;
                    }
                }
            }
            for i in start..end {
                fill_hole_entry(views, unfolded, base, slots, &mut dev, &mut filled, &mut any_active_pending, now, h, param, i, false, 1, &b.key);
            }
        }
    }
    if filled {
        HOLES.hit();
    }
    if cacheable && !any_active_pending {
        let idx = st.fill_clean_next as usize & 7;
        st.fill_clean[idx] = (layout.id, thash, epoch);
        st.fill_clean_next = st.fill_clean_next.wrapping_add(1);
    }
}

/// Tests: `fill_holes` as a draw calls it (the card cost and profile tests, and the protocol test).
#[cfg(test)]
pub(crate) fn test_fill_holes(st: &mut ListState, layout: &Layout) {
    fill_holes(st, layout)
}

#[cfg(test)]
thread_local! {
    /// Tests: `fill_holes` looks at every named and declared entry one by one (no span, no
    /// block): what the protocol test holds the block-level check against.
    pub(crate) static TEST_FILL_BY_SLOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// --- The slot table (the old translator's SLOT_STRIDES at t255 in space 1) ------------------------
// 2^21 stride dwords (bits 0..29 the bytes per element of the buffer view at that game slot, bit
// 31 an integer format, bit 30 a signed one), 2^21 title addresses (qwords, 0 here: only programs
// that walk the memory behind a picked descriptor read them), then 2^21 remap dwords: the host
// slot each game slot reads, a null view where none is mapped. Indexed by the game slot.

const ENTRIES: usize = 1 << 21;
const STRIDES: usize = 0;
const REMAP: usize = ENTRIES * 4 + ENTRIES * 8;
/// Port 5: the twin run, the host slot of each game slot's raw twin.
const TWIN: usize = REMAP + ENTRIES * 4;

fn bytes() -> usize {
    TWIN + if twin_run() { ENTRIES * 4 } else { 0 }
}

static TABLE: OnceLock<Option<(ID3D12Resource, usize, u64)>> = OnceLock::new();
static TABLE_PTR: AtomicUsize = AtomicUsize::new(0);

fn slot_table() -> Option<&'static (ID3D12Resource, usize, u64)> {
    if !on() {
        return None;
    }
    TABLE.get_or_init(|| {
        let dev = crate::device()?;
        let views = crate::views::get()?;
        let (props, init_state, vram) = mem::gpu_upload_heap(&dev);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes() as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, init_state, None, &mut r) }.ok()?;
        let r = r?;
        mem::ledger::resource("gfx: the engine slot table", &r);
        let mut p = std::ptr::null_mut();
        unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)) }.ok()?;
        let null = views.null_slot(&dev, false);
        unsafe {
            std::ptr::write_bytes(p as *mut u8, 0, REMAP);
            std::slice::from_raw_parts_mut((p as usize + REMAP) as *mut u32, ENTRIES).fill(null);
            if twin_run() {
                std::slice::from_raw_parts_mut((p as usize + TWIN) as *mut u32, ENTRIES).fill(views.null_slot(&dev, true));
            }
        }
        host::log!(
            "gfx: the engine slot table: {} MiB ({}), null view at host slot {null}, port 5 {}",
            bytes() >> 20,
            if vram { "GPU upload VRAM" } else { "upload RAM" },
            port_cbv()
        );
        let va = unsafe { r.GetGPUVirtualAddress() };
        TABLE_PTR.store(p as usize, Release);
        Some((r, p as usize, va))
    })
    .as_ref()
}

/// Fast lock-free mapped base pointer of `SLOT_TABLE` (0 if engine mode is off or table not made).
#[inline]
fn table_ptr() -> Option<usize> {
    #[cfg(test)]
    if !on() {
        return None;
    }
    let p = TABLE_PTR.load(Acquire);
    if p != 0 {
        return Some(p);
    }
    slot_table().map(|t| t.1)
}

/// Fused 32-byte (half-cacheline) per-game-slot CPU shadow of `SLOT_TABLE` (`remap`, `twin`,
/// `stride`, `va`) plus descriptor metadata (`twin_id`, `pending_id`, `cached_twin`). Collapses
/// five separate arrays (5 cachelines + 4 `OnceLock` checks) into one 32-byte AoS record.
///
/// Bits 0..30 of `twin_id` hold the interned `TwinSrc` id (`flat::TWIN_ID_MASK`); bit 31 is
/// reserved for the `O3_TRACKED` flag.
#[repr(C, align(32))]
pub(crate) struct SlotShadow {
    /// `SLOT_TABLE[REMAP + game]` + 1 (`0` = unset).
    pub(crate) remap: AtomicU32,
    /// `SLOT_TABLE[TWIN + game]` + 1 (`0` = unset).
    pub(crate) twin: AtomicU32,
    /// `SLOT_TABLE[STRIDES + game]` + 1 (`0` = unset).
    pub(crate) stride: AtomicU32,
    /// Bits 0..30: interned `twin_id` (`0` = none). Bit 31: `O3_TRACKED`.
    pub(crate) twin_id: AtomicU32,
    /// Interned `pending_id` (`0` = none).
    pub(crate) pending_id: AtomicU32,
    /// Cached shared immutable raw-twin host slot + 1 (`0` = uncached/none), valid iff
    /// `(twin_id & TWIN_ID_MASK) != 0` and `VICTORY_SHARED_TWIN=1`.
    pub(crate) cached_twin: AtomicU32,
    /// `SLOT_TABLE[ADDRESSES + game]` (title buffer VA, `0` = not a buffer view).
    pub(crate) va: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<SlotShadow>() == 32);

struct ShadowStorage(*mut SlotShadow);
unsafe impl Send for ShadowStorage {}
unsafe impl Sync for ShadowStorage {}

static SHADOW_PTR: AtomicPtr<SlotShadow> = AtomicPtr::new(std::ptr::null_mut());
static SHADOW_OWNER: OnceLock<ShadowStorage> = OnceLock::new();

#[cold]
fn shadows_init() -> &'static [SlotShadow] {
    let storage = SHADOW_OWNER.get_or_init(|| {
        let layout = std::alloc::Layout::array::<SlotShadow>(ENTRIES).expect("SlotShadow layout");
        // SAFETY: `SlotShadow` is `#[repr(C, align(32))]` composed strictly of atomic integers
        // whose all-zero bit pattern is valid (`0`), and OS zeroed virtual pages are demand-paged.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut SlotShadow };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        ShadowStorage(ptr)
    });
    SHADOW_PTR.store(storage.0, Release);
    unsafe { std::slice::from_raw_parts(storage.0, ENTRIES) }
}

#[inline]
fn shadows() -> &'static [SlotShadow] {
    let p = SHADOW_PTR.load(Acquire);
    if !p.is_null() {
        // SAFETY: `SHADOW_PTR` is published with Release only after `ENTRIES` zeroed elements exist for `'static`.
        return unsafe { std::slice::from_raw_parts(p, ENTRIES) };
    }
    shadows_init()
}

#[inline]
fn shadows_if_init() -> Option<&'static [SlotShadow]> {
    let p = SHADOW_PTR.load(Acquire);
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, ENTRIES) })
}

#[inline]
fn u32_shadow_changed(s: &AtomicU32, v: u32) -> bool {
    let enc = v.wrapping_add(1);
    if enc != 0 && s.load(Relaxed) == enc {
        return false;
    }
    s.store(enc, Relaxed);
    true
}

/// Update `sh.twin_id` low 30 bits (preserving bit 31 `O3_TRACKED`) and update `sh.cached_twin`
/// (`new_cached_tw`: `th + 1` or `0` to clear). Returns whether `O3_TRACKED` was set on this slot.
#[inline]
fn store_twin_id_and_cache(sh: &SlotShadow, tid: u32, new_cached_tw: u32) -> bool {
    let tid = tid & crate::views::flat::TWIN_ID_MASK;
    let cur = sh.twin_id.load(Relaxed);
    let tracked = (cur & crate::views::flat::O3_TRACKED_BIT) != 0;
    if (cur & crate::views::flat::TWIN_ID_MASK) != tid {
        // Clear any old cached_twin before publishing the new twin_id so a concurrent reader can
        // never observe (new_tid, old_cached_twin).
        if sh.cached_twin.load(Relaxed) != 0 {
            sh.cached_twin.store(0, Release);
        }
        if !tracked {
            // Fast path (99.9%): bit 31 is 0 and `o3::prune_views` only clears 1->0, so a plain
            // Release store cannot lose any concurrent flag update.
            sh.twin_id.store(tid, Release);
        } else {
            // Rare tracked slot: update bits 0..30 atomically so a concurrent `o3::prune_views`
            // clearing bit 31 is never clobbered.
            let _ = sh.twin_id.fetch_update(Release, Relaxed, |v| {
                Some((v & !crate::views::flat::TWIN_ID_MASK) | tid)
            });
        }
        if new_cached_tw != 0 {
            sh.cached_twin.store(new_cached_tw, Release);
        }
    } else if new_cached_tw != 0 && sh.cached_twin.load(Relaxed) != new_cached_tw {
        sh.cached_twin.store(new_cached_tw, Release);
    }
    tracked
}

/// Exact 1-bit `O3_TRACKED` flag on game slot `game`.
#[inline]
pub(crate) fn slot_o3_tracked(game: usize) -> bool {
    if game >= ENTRIES {
        return false;
    }
    let Some(s) = shadows_if_init() else { return false };
    (s[game].twin_id.load(Acquire) & crate::views::flat::O3_TRACKED_BIT) != 0
}

/// Set or clear bit 31 (`O3_TRACKED`) on game slot `game` atomically.
#[inline]
pub(crate) fn set_slot_o3_tracked(game: usize, tracked: bool) {
    if game >= ENTRIES {
        return;
    }
    let sh = &shadows()[game].twin_id;
    let cur = sh.load(Relaxed);
    if ((cur & crate::views::flat::O3_TRACKED_BIT) != 0) == tracked {
        return;
    }
    if tracked {
        sh.fetch_or(crate::views::flat::O3_TRACKED_BIT, Release);
    } else {
        sh.fetch_and(!crate::views::flat::O3_TRACKED_BIT, Release);
    }
}

/// Single-cacheline preparation for `ViewWrite::begin`: clears `pending_id` to 0 iff non-zero
/// and reads `O3_TRACKED` in one `SlotShadow` touch. Returns `(pid_cleared, was_o3_tracked)`.
#[inline]
pub(crate) fn clear_slot_for_write(game: usize) -> (bool, bool) {
    if game >= ENTRIES {
        return (false, false);
    }
    let Some(s) = shadows_if_init() else { return (false, false) };
    let sh = &s[game];
    let pid_cleared = if sh.pending_id.load(Relaxed) != 0 {
        sh.pending_id.store(0, Release);
        true
    } else {
        false
    };
    let o3_tracked = (sh.twin_id.load(Acquire) & crate::views::flat::O3_TRACKED_BIT) != 0;
    (pid_cleared, o3_tracked)
}

/// Read a game slot's interned `twin_id` (`0` = none).
#[inline]
pub(crate) fn slot_twin_id(game: usize) -> u32 {
    if game >= ENTRIES {
        return 0;
    }
    let Some(s) = shadows_if_init() else { return 0 };
    s[game].twin_id.load(Acquire) & crate::views::flat::TWIN_ID_MASK
}

/// Read a game slot's interned `pending_id` (`0` = none).
#[inline]
pub(crate) fn slot_pending_id(game: usize) -> u32 {
    if game >= ENTRIES {
        return 0;
    }
    let Some(s) = shadows_if_init() else { return 0 };
    s[game].pending_id.load(Acquire)
}

/// Read a game slot's `(twin_id, pending_id)` pair from one cacheline.
#[inline]
pub(crate) fn slot_meta_pair(game: usize) -> (u32, u32) {
    if game >= ENTRIES {
        return (0, 0);
    }
    let Some(s) = shadows_if_init() else { return (0, 0) };
    let sh = &s[game];
    (sh.twin_id.load(Acquire) & crate::views::flat::TWIN_ID_MASK, sh.pending_id.load(Acquire))
}

/// Set a game slot's interned `twin_id`, clearing any stale `cached_twin` when `tid` changes.
#[inline]
pub(crate) fn set_slot_twin_id(game: usize, tid: u32) {
    if game >= ENTRIES {
        return;
    }
    store_twin_id_and_cache(&shadows()[game], tid, 0);
}

/// Set a game slot's interned `pending_id`; returns `true` iff the stored value changed.
#[inline]
pub(crate) fn set_slot_pending_id(game: usize, pid: u32) -> bool {
    if game >= ENTRIES {
        return false;
    }
    let slot = &shadows()[game].pending_id;
    if slot.load(Relaxed) != pid {
        slot.store(pid, Release);
        return true;
    }
    false
}

/// Fused single-cacheline read of all source metadata for a persistent-table copy:
/// returns `(stride, va, twin_id, pending_id, cached_twin_plus1, o3_tracked)`.
#[inline]
pub(crate) fn read_slot_copy_meta(game: usize) -> (u32, u64, u32, u32, u32, bool) {
    if game >= ENTRIES {
        return (0, 0, 0, 0, 0, false);
    }
    let Some(s) = shadows_if_init() else { return (0, 0, 0, 0, 0, false) };
    let sh = &s[game];
    let stride_enc = sh.stride.load(Relaxed);
    let stride = if stride_enc == 0 { 0 } else { stride_enc.wrapping_sub(1) };
    let va = sh.va.load(Relaxed);
    let tid_raw = sh.twin_id.load(Acquire);
    let tid = tid_raw & crate::views::flat::TWIN_ID_MASK;
    let o3_tracked = (tid_raw & crate::views::flat::O3_TRACKED_BIT) != 0;
    let pid = sh.pending_id.load(Acquire);
    let cached_tw = sh.cached_twin.load(Acquire);
    (stride, va, tid, pid, cached_tw, o3_tracked)
}

/// Lazily cache `th + 1` on a persistent game slot's `SlotShadow` iff its `twin_id` still matches.
#[inline]
pub(crate) fn cache_slot_twin_hs(game: usize, expected_tid: u32, th: u32) {
    if game >= ENTRIES {
        return;
    }
    let expected = expected_tid & crate::views::flat::TWIN_ID_MASK;
    if expected == 0 {
        return;
    }
    let sh = &shadows()[game];
    if (sh.twin_id.load(Acquire) & crate::views::flat::TWIN_ID_MASK) == expected {
        sh.cached_twin.store(th + 1, Release);
    }
}

/// Fused single-cacheline update for an aliased ring destination (`alias_copy_to_ring`): updates
/// `pending_id`, `twin_id`, `remap`, `twin`, `stride`, and `va` in one `SlotShadow` line and
/// performs conditional WC stores into `SLOT_TABLE`. Returns `(pid_changed, dst_o3_tracked)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_ring_slot_fused(
    game: usize,
    host: u32,
    twin: Option<u32>,
    stride: u32,
    va: u64,
    tid: u32,
    pid: u32,
) -> (bool, bool) {
    if game >= ENTRIES {
        return (false, false);
    }
    let sh = &shadows()[game];
    let pid_changed = if sh.pending_id.load(Relaxed) != pid {
        sh.pending_id.store(pid, Release);
        true
    } else {
        false
    };
    let dst_o3 = store_twin_id_and_cache(sh, tid, 0);
    if let Some(base) = table_ptr() {
        if u32_shadow_changed(&sh.remap, host) {
            unsafe { *((base + REMAP) as *mut u32).add(game) = host };
        }
        if twin_run() {
            let tw = twin.unwrap_or(host);
            if u32_shadow_changed(&sh.twin, tw) {
                unsafe { *((base + TWIN) as *mut u32).add(game) = tw };
            }
        }
        if u32_shadow_changed(&sh.stride, stride) {
            unsafe { *((base + STRIDES) as *mut u32).add(game) = stride };
        }
        if sh.va.load(Relaxed) != va {
            sh.va.store(va, Relaxed);
            unsafe { *((base + ENTRIES * 4) as *mut u64).add(game) = va };
        }
    }
    (pid_changed, dst_o3)
}

/// Fused single-cacheline update for a persistent game slot publish or copy: updates `stride`,
/// `va`, `twin_id`, `cached_twin`, optional `pending_id`, `remap`, and `twin` in one `SlotShadow`
/// line and performs conditional WC stores into `SLOT_TABLE`. Returns `(pid_changed, dst_o3_tracked)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_persistent_slot_fused(
    game: usize,
    host: u32,
    twin: Option<u32>,
    stride: u32,
    va: u64,
    tid: u32,
    cached_tw: u32,
    pid: Option<u32>,
) -> (bool, bool) {
    if game >= ENTRIES {
        return (false, false);
    }
    let sh = &shadows()[game];
    let pid_changed = if let Some(p) = pid {
        if sh.pending_id.load(Relaxed) != p {
            sh.pending_id.store(p, Release);
            true
        } else {
            false
        }
    } else {
        false
    };
    let dst_o3 = store_twin_id_and_cache(sh, tid, cached_tw);
    if let Some(base) = table_ptr() {
        if u32_shadow_changed(&sh.stride, stride) {
            unsafe { *((base + STRIDES) as *mut u32).add(game) = stride };
        }
        if sh.va.load(Relaxed) != va {
            sh.va.store(va, Relaxed);
            unsafe { *((base + ENTRIES * 4) as *mut u64).add(game) = va };
        }
        if u32_shadow_changed(&sh.remap, host) {
            unsafe { *((base + REMAP) as *mut u32).add(game) = host };
        }
        if twin_run() {
            let tw = twin.unwrap_or(host);
            if u32_shadow_changed(&sh.twin, tw) {
                unsafe { *((base + TWIN) as *mut u32).add(game) = tw };
            }
        }
    }
    (pid_changed, dst_o3)
}

/// Scan every live game slot's `twin_id` for the background `gfx-twin-gc` mark pass.
pub(crate) fn visit_slot_twin_ids(limit: usize, mut f: impl FnMut(u32)) {
    let Some(s) = shadows_if_init() else { return };
    for sh in &s[..limit.min(ENTRIES)] {
        let tid = sh.twin_id.load(Relaxed) & crate::views::flat::TWIN_ID_MASK;
        if tid != 0 {
            f(tid);
        }
    }
}

/// A game slot's buffer view now starts at title address `va` (0: not a buffer view).
#[inline]
pub(crate) fn slot_address(game: usize, va: u64) {
    if game >= ENTRIES || !on() {
        return;
    }
    let slot = &shadows()[game].va;
    if slot.load(Relaxed) == va {
        return;
    }
    slot.store(va, Relaxed);
    if let Some(base) = table_ptr() {
        unsafe { *((base + ENTRIES * 4) as *mut u64).add(game) = va };
    }
}

#[inline]
pub(crate) fn slot_address_of(game: usize) -> u64 {
    if game >= ENTRIES || !on() {
        return 0;
    }
    let Some(s) = shadows_if_init() else { return 0 };
    s[game].va.load(Relaxed)
}

/// A game slot got host slot `host` (views.rs, at every write and copy), and `twin` the raw twin
/// of a buffer view that is not raw (None: the twin is the slot's own view, raw where a twin is
/// read: constant-buffer views made raw, the title's raw buffer views).
#[inline]
pub(crate) fn slot_mapped(game: usize, host: u32, twin: Option<u32>) {
    if let Some(base) = table_ptr().filter(|_| game < ENTRIES) {
        let sh = &shadows()[game];
        if u32_shadow_changed(&sh.remap, host) {
            unsafe { *((base + REMAP) as *mut u32).add(game) = host };
        }
        if twin_run() {
            let tw = twin.unwrap_or(host);
            if u32_shadow_changed(&sh.twin, tw) {
                unsafe { *((base + TWIN) as *mut u32).add(game) = tw };
            }
        }
    }
}

/// The slot table's two runs for game slot `game`: (its host slot, its twin's): for tests and the
/// slot-truth check (lane I1; the cfg(test) here broke every non-test build of orch 309cf11..: runs 37 and 38
/// ran an older exe).
pub(crate) fn slot_entries(game: usize) -> Option<(u32, u32)> {
    let t = slot_table().filter(|_| game < ENTRIES && twin_run())?;
    Some(unsafe { (*((t.1 + REMAP) as *const u32).add(game), *((t.1 + TWIN) as *const u32).add(game)) })
}

/// CPU-cached read of `SLOT_TABLE[REMAP + game]` (`None` if unset or outside range): avoids
/// reading write-combined `GPU_UPLOAD` memory.
#[inline]
pub(crate) fn slot_remap_of(game: usize) -> Option<u32> {
    if game >= ENTRIES || !on() {
        return None;
    }
    let s = shadows_if_init()?;
    let enc = s[game].remap.load(Acquire);
    (enc != 0).then(|| enc.wrapping_sub(1))
}

/// Pre-encode a buffer view's `(elem_bytes, dxgi_format)` into the single `u32` stride/format
/// word stored in `SLOT_TABLE[STRIDES + game]`.
#[inline]
pub(crate) fn encode_stride_parts(elem: u32, fmt: u32) -> u32 {
    let (int, signed) = format_kind(fmt);
    (elem & ((1 << 30) - 1)) | (int as u32) << 31 | (signed as u32) << 30
}

/// Pre-encode a view's `FACT_WORDS` into the single `u32` stride/format word stored in
/// `SLOT_TABLE[STRIDES + game]`.
#[inline]
pub(crate) fn encode_stride_word(f: &[u32]) -> u32 {
    if f[0] & 0xff == 1 {
        encode_stride_parts(f[1], f[4])
    } else {
        0
    }
}

/// Synthesize a minimal `FACT_WORDS` whose `encode_stride_word` round-trips to `w`, for rare
/// `persistent -> cpu_heap` copies when `facts_shadow` is retired in engine mode.
#[inline]
pub(crate) fn decode_stride_word_to_facts(w: u32) -> [u32; crate::views::FACT_WORDS] {
    if w == 0 {
        return [0; crate::views::FACT_WORDS];
    }
    let elem = w & ((1 << 30) - 1);
    let int = (w >> 31) != 0;
    let signed = ((w >> 30) & 1) != 0;
    let fmt = if int {
        if signed { 43 } else { 42 } // DXGI_FORMAT_R32_SINT / DXGI_FORMAT_R32_UINT
    } else {
        0
    };
    [1, elem, 0, 0, fmt, 0, 0, 0]
}

/// Read the cached stride/format word for game slot `game` (0 if unset).
#[inline]
pub(crate) fn slot_stride_of(game: usize) -> u32 {
    if game >= ENTRIES || !on() {
        return 0;
    }
    let Some(s) = shadows_if_init() else { return 0 };
    let enc = s[game].stride.load(Relaxed);
    if enc == 0 { 0 } else { enc.wrapping_sub(1) }
}

/// Store a pre-encoded stride/format word directly into `SLOT_TABLE[STRIDES + game]`.
#[inline]
pub(crate) fn slot_stride(game: usize, w: u32) {
    let Some(base) = table_ptr().filter(|_| game < ENTRIES) else { return };
    if u32_shadow_changed(&shadows()[game].stride, w) {
        unsafe { *((base + STRIDES) as *mut u32).add(game) = w };
    }
}

/// A game slot's view facts (views.rs): its buffer stride and integer-ness for the slot table.
pub(crate) fn slot_facts(game: usize, f: &[u32]) {
    slot_stride(game, encode_stride_word(f));
}

/// Whether a DXGI format is an integer one, and signed (the slot table's bits 31 and 30).
fn format_kind(f: u32) -> (bool, bool) {
    match f {
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 => (true, false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => (true, true),
        _ => (false, false),
    }
}

#[cfg(test)]
mod list_state_tests {
    use super::ListState;
    use crate::places::{of, CONSTANTS, TABLE, VIEW};
    use std::sync::Arc;

    fn gfx(kinds: &[(u8, u32)]) -> Option<Arc<[crate::places::Slot]>> {
        Some(of(kinds, 0).graphics)
    }

    #[test]
    fn a_signature_with_the_same_places_reads_what_the_last_one_bound() {
        let mut st = ListState::default();
        let a = [(TABLE, 1), (VIEW, 2), (CONSTANTS, 2)];
        st.signature(0x100, gfx(&a));
        st.table(0, 0x7_0000_00a0);
        st.view(1, 0xb0_0000_00c0);
        st.constants(2, 2, [7u32, 8].as_ptr(), 0);
        assert_eq!((st.carried_bits(), st.other_bits()), (0, 0));
        // The same signature again: nothing changes.
        st.signature(0x100, gfx(&a));
        assert_eq!(st.carried_bits(), 0);
        // Another signature, the same places for its first three parameters, a fourth after them.
        st.signature(0x200, gfx(&[(TABLE, 1), (VIEW, 2), (CONSTANTS, 2), (TABLE, 1)]));
        assert_eq!((st.table_of(0), super::get(&st.views, 1), st.consts[2].as_slice()), (Some(0x7_0000_00a0), Some(0xb0_0000_00c0), &[7u32, 8][..]));
        assert_eq!((st.carried_bits(), st.other_bits()), (0b111, 0), "read through carried places, all of their own kind");
        assert_eq!(st.table_of(3), None, "a place nothing wrote");
        st.table(0, 0x7_0000_00a8);
        assert_eq!(st.carried_bits(), 0b110, "bound again: its own");
    }

    #[test]
    fn a_signature_with_other_places_reads_each_parameter_at_its_own_place() {
        let mut st = ListState::default();
        // A: constants x2 at 8, 9 and a table at 10.
        st.signature(0x100, gfx(&[(CONSTANTS, 2), (TABLE, 1)]));
        st.constants(0, 2, [0x11u32, 0x22].as_ptr(), 0);
        st.table(1, 0x7_0000_0400);
        // B: tables at 8, 9, 10: its parameter 2 is A's parameter 1; its 0 and 1 read A's
        // constants' dwords as tables (the heap's high half).
        st.signature(0x200, gfx(&[(TABLE, 1), (TABLE, 1), (TABLE, 1)]));
        assert_eq!(st.table_of(2), Some(0x7_0000_0400));
        assert_eq!((st.table_of(0).map(|h| h as u32), st.table_of(1).map(|h| h as u32)), (Some(0x11), Some(0x22)));
        assert_eq!((st.carried_bits(), st.other_bits()), (0b111, 0b011));
        // C: a root view at 8, 9 (the constants' dwords), constants x3 at 10..12: one written.
        st.signature(0x300, gfx(&[(VIEW, 2), (CONSTANTS, 3)]));
        assert_eq!(super::get(&st.views, 0), Some(0x22_0000_0011));
        assert_eq!(st.consts[1].as_slice(), &[0x400u32][..], "a table's dword, then two nothing wrote");
        assert_eq!(st.other_bits(), 0b11);
        // Back to A: its own values again (nothing was written meanwhile).
        st.signature(0x100, gfx(&[(CONSTANTS, 2), (TABLE, 1)]));
        assert_eq!((st.consts[0].as_slice(), st.table_of(1), st.other_bits()), (&[0x11u32, 0x22][..], Some(0x7_0000_0400), 0));
    }

    #[test]
    fn a_heap_base_the_signature_set_wrote_is_another_kind_to_a_later_parameter() {
        let mut st = ListState::default();
        // A: one table at 8 and, with the view heap indexed directly, its base at 9.
        st.signature(0x100, Some(of(&[(TABLE, 1)], 0x400).graphics));
        st.table(0, 0x7_0000_00a0);
        // B: two tables, at 8 and 9: the second reads A's heap base.
        st.signature(0x200, gfx(&[(TABLE, 1), (TABLE, 1)]));
        assert_eq!((st.carried_bits(), st.other_bits()), (0b11, 0b10));
        // A parameter past B's own (its heap base place) is no parameter: kept by number only.
        st.signature(0x300, Some(of(&[(TABLE, 1)], 0x400).graphics));
        st.table(1, 0x7_0000_00b0);
        assert_eq!(st.table_of(1), Some(0x7_0000_00b0));
    }

    #[test]
    fn compute_places_and_the_spill_are_kept_the_same_way() {
        let mut st = ListState::default();
        let mut kinds = vec![(TABLE, 1); 11];
        kinds.push((VIEW, 2)); // compute: past the registers, at 16
        let cs = of(&kinds, 0).compute;
        assert_eq!(cs[11].place, 16);
        st.signature(0x100, Some(cs));
        st.view(11, 0x1234_5678_9abc);
        let mut k2 = vec![(TABLE, 1); 12];
        k2.push((VIEW, 2)); // its view at 16 too
        st.signature(0x200, Some(of(&k2, 0).compute));
        assert_eq!(super::get(&st.views, 12), Some(0x1234_5678_9abc));
        assert_eq!(st.table_of(11), None, "place 15 nothing wrote (the view went to the spill)");
    }

    #[test]
    fn binds_before_a_signature_with_places_are_placed_by_it_and_a_reset_clears_all() {
        let mut st = ListState::default();
        st.table(1, 0xa0);
        st.signature(0x100, gfx(&[(TABLE, 1), (TABLE, 1)]));
        assert_eq!(st.table_of(1), Some(0xa0));
        st.signature(0x200, gfx(&[(TABLE, 1), (TABLE, 1)]));
        assert_eq!(st.table_of(1), Some(0xa0), "placed at 9 by the first signature");
        // A signature with no place map keeps the arguments by parameter.
        st.signature(0x300, None);
        assert_eq!(st.table_of(1), Some(0xa0));
        st.reset();
        assert_eq!((st.table_of(1), st.carried_bits()), (None, 0));
        st.signature(0x100, gfx(&[(TABLE, 1), (TABLE, 1)]));
        st.signature(0x200, gfx(&[(TABLE, 1), (TABLE, 1)]));
        assert_eq!(st.table_of(1), None, "the reset cleared the places");
    }

    #[test]
    fn signature_lazy_skips_repeat_and_new_pc_list_clears_root_bind_dedup_caches() {
        let mut st = ListState::default();
        let mut calls = 0usize;
        let a = [(TABLE, 1), (VIEW, 2)];
        st.signature_lazy(0x500, || {
            calls += 1;
            gfx(&a)
        });
        assert_eq!(calls, 1);
        // Repeating the same signature pointer must not invoke `map_fn` again.
        st.signature_lazy(0x500, || {
            calls += 1;
            gfx(&a)
        });
        assert_eq!(calls, 1);
        // Switching to a different signature invokes `map_fn` once.
        st.signature_lazy(0x600, || {
            calls += 1;
            gfx(&a)
        });
        assert_eq!(calls, 2);

        // Simulate bound root-dedup state and clean fill_holes cache, then verify `new_pc_list`
        // invalidates all per-PC-list D3D12 bindings while preserving title bindings.
        st.table(0, 0x7_0000_00a0);
        st.last_rt = Some((4, 0x1000));
        st.last_memory = Some((5, 0x2000, 6, 0x3000));
        st.last_user_valid = 0b111;
        st.last_views_valid = 0b101;
        st.last_layout_id = 99;
        st.fill_clean[0] = (99, 1234, 42);
        st.new_pc_list();
        assert_eq!(st.table_of(0), Some(0x7_0000_00a0), "title table binding survives PC list cut");
        assert_eq!(st.last_rt, None);
        assert_eq!(st.last_memory, None);
        assert_eq!(st.last_user_valid, 0);
        assert_eq!(st.last_views_valid, 0);
        assert_eq!(st.last_layout_id, 0);
        assert_eq!(st.fill_clean[0], (0, 0, 0));

        // Binding a table sets its dirty bit only when the handle actually changes.
        st.tables_dirty_since_draw = 0;
        st.table(0, 0x7_0000_00a0);
        assert_eq!(st.tables_dirty_since_draw, 0, "identical table rebind must not set dirty bit");
        st.table(0, 0x7_0000_00c0);
        assert_eq!(st.tables_dirty_since_draw, 1, "changed table handle sets its param dirty bit");

        // Constants and views also track per-param changes cleanly.
        let c1 = [1u32, 2, 3];
        st.consts_dirty_since_draw = 0;
        st.constants(2, 3, c1.as_ptr(), 0);
        assert_eq!(st.consts_dirty_since_draw, 1 << 2);
        st.consts_dirty_since_draw = 0;
        st.constants(2, 3, c1.as_ptr(), 0);
        assert_eq!(st.consts_dirty_since_draw, 0, "identical constants rebind must not set dirty bit");
        st.views_dirty_since_draw = 0;
        st.view(3, 0x1000_0000);
        assert_eq!(st.views_dirty_since_draw, 1 << 3);
        st.views_dirty_since_draw = 0;
        st.view(3, 0x1000_0000);
        assert_eq!(st.views_dirty_since_draw, 0, "identical view rebind must not set dirty bit");

        // fill_tables_hash distinguishes distinct table bindings on masked params and ignores others.
        let h1 = super::fill_tables_hash(&st.tables, 1 << 0);
        st.table(5, 0x9_0000_0000);
        assert_eq!(super::fill_tables_hash(&st.tables, 1 << 0), h1, "unmasked param must not alter hash");
        st.table(0, 0x7_0000_00e0);
        assert_ne!(super::fill_tables_hash(&st.tables, 1 << 0), h1, "masked param change must alter hash");
    }

    #[test]
    fn pending_change_epoch_bumps_on_keep_and_needs_check_distinguishes_null_slots() {
        let e0 = crate::pending::change_epoch();
        crate::pending::bump_change_epoch();
        let e1 = crate::pending::change_epoch();
        assert!(e1 > e0);
        // Unknown id 0 never needs a fill_holes remake check.
        assert!(!crate::pending::needs_check(0));
    }

    #[test]
    fn stride_word_round_trips_through_synthesized_facts() {
        for elem in [0u32, 4, 12, 16, 64, 256] {
            for flags in [0u32, 1 << 31, (1 << 31) | (1 << 30)] {
                let w = elem | flags;
                let f = super::decode_stride_word_to_facts(w);
                assert_eq!(super::encode_stride_word(&f), w, "round-trip failed for w={w:#x}");
            }
        }
    }
}
