//! Pipelines (device slot 86, X-160) and the converted programs they need (lane D's cache).
//!
//! The game builds a Direct3D 12 pipeline stream at fixed offsets; its root signature is one of
//! our objects and each stage is the console's program container. gfx swaps in the real root
//! signature and each stage's converted program, and makes the pipeline.
//!
//! A stage whose program is not converted yet is a named stop. Diag builds have one other path
//! (the orchestrator's decision, 2026-11-27): with `VICTORY_MISSING_PROGRAMS=skip` the pipeline is
//! a game object with no real pipeline behind it, valid for every other call, and the draws and
//! dispatches made with it are skipped, counted per frame and in total. Each missing program is
//! written once, in order of first use with its use counts, to `<run>.missing-programs.tsv`:
//! lane D's work list in the order the game needs programs.
//!
//! What a skipped draw still does: everything around it runs for real (state, binds, barriers,
//! clears, copies, queries begun and ended, presents); the draw itself reads nothing and writes
//! nothing. (Indirect draws are not written yet: they stop by name.)

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// The stream's stage fields (X-160): offset of each subobject, its name.
const STAGES: [(usize, &str); 5] = [(0x10, "VS"), (0x28, "PS"), (0x40, "DS"), (0x58, "HS"), (0x70, "GS")];

/// A pipeline stream copied out of the game's call with what it points at (each stage's
/// container, the input layout and its names), for making it after the call returns.
pub(crate) struct Owned {
    s: Vec<u8>,
    _blobs: Vec<std::sync::Arc<[u8]>>,
    _names: Vec<std::ffi::CString>,
    _elements: Vec<u8>,
}
unsafe impl Send for Owned {}

impl Owned {
    pub(crate) fn new(stream: &[u8]) -> Owned {
        let mut s = stream.to_vec();
        let word = |s: &[u8], o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap()) as usize;
        let mut blobs = Vec::new();
        for (off, _) in STAGES {
            let (p, len) = (word(&s, off + 8), word(&s, off + 16));
            if p != 0 && len != 0 {
                let b = kept_container(unsafe { std::slice::from_raw_parts(p as *const u8, len) });
                s[off + 8..off + 16].copy_from_slice(&(b.as_ptr() as u64).to_le_bytes());
                blobs.push(b);
            }
        }
        let (mut elements, mut names) = (Vec::new(), Vec::new());
        if s.len() >= 0x274 && word(&s, 0x268) != 0 {
            let n = u32::from_le_bytes(s[0x270..0x274].try_into().unwrap()) as usize;
            elements = unsafe { std::slice::from_raw_parts(word(&s, 0x268) as *const u8, n * 32) }.to_vec();
            names = (0..n).map(|i| {
                let at = u64::from_le_bytes(elements[i * 32..i * 32 + 8].try_into().unwrap()) as *const std::ffi::c_char;
                if at.is_null() { std::ffi::CString::default() } else { unsafe { std::ffi::CStr::from_ptr(at) }.to_owned() }
            }).collect();
            for (i, nm) in names.iter().enumerate() {
                elements[i * 32..i * 32 + 8].copy_from_slice(&(nm.as_ptr() as u64).to_le_bytes());
            }
            s[0x268..0x270].copy_from_slice(&(elements.as_ptr() as u64).to_le_bytes());
        }
        Owned { s, _blobs: blobs, _names: names, _elements: elements }
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.s
    }
}

/// One copy of each container the descriptions waiting for their first bind name (73,820
/// descriptions name about 16,000), by digest and length.
pub(crate) fn kept_container(c: &[u8]) -> std::sync::Arc<[u8]> {
    let d = digest(c);
    if d == [0; 16] {
        return c.into();
    }
    // Weak: a container no waiting description names is given back.
    static KEPT: Mutex<Option<std::collections::HashMap<([u8; 16], usize), std::sync::Weak<[u8]>>>> = Mutex::new(None);
    let mut g = KEPT.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    if let Some(a) = m.get(&(d, c.len())).and_then(|w| w.upgrade()) {
        return a;
    }
    let a: std::sync::Arc<[u8]> = c.into();
    m.insert((d, c.len()), std::sync::Arc::downgrade(&a));
    a
}

pub(crate) static PIPELINES: host::Counter = host::Counter::new("gfx: pipelines made (slot 86)");
/// Globally unique, monotonic pipeline ID sequence (`host::Counter::hit` shards across threads past 64).
static NEXT_PIPELINE: AtomicU64 = AtomicU64::new(0);

fn next_pipeline_number() -> u64 {
    PIPELINES.hit();
    NEXT_PIPELINE.fetch_add(1, Relaxed) + 1
}
pub(crate) static MISSING_PIPELINES: host::Counter = host::Counter::new("gfx: pipelines with a program missing (made with no real pipeline: skip mode)");
static DRIVER_FAULTS: host::Counter = host::Counter::new("gfx: pipelines not made: the driver's compiler faults on a program of theirs (VICTORY_DRIVER_FAULTS names it; their draws and dispatches are left out and counted)");

/// The program hashes of a fault list: one a line, anything after the hash on its line ignored.
pub(crate) fn faults_from(text: &str) -> std::collections::HashSet<String> {
    text.lines().filter_map(|l| l.split_whitespace().next()).filter(|h| h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit())).map(|h| h.to_ascii_lowercase()).collect()
}

/// `VICTORY_DRIVER_FAULTS=<file>`: programs (container hashes, as a description names them) on
/// which this card's driver compiler ends the process (an access violation inside the driver,
/// on whichever worker compiles them: found by the prebuild, one program a process). A pipeline
/// with one of them is not handed to the driver; it is recorded like a refused one.
fn driver_fault(progs: &[(&'static str, [u8; 16], usize, &[u8])]) -> Option<String> {
    static LIST: std::sync::OnceLock<std::collections::HashSet<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| std::env::var_os("VICTORY_DRIVER_FAULTS").and_then(|f| std::fs::read_to_string(f).ok()).map(|t| faults_from(&t)).unwrap_or_default());
    if list.is_empty() {
        return None;
    }
    progs.iter().filter_map(|(_, _, _, c)| shader::container::hash(c).map(|h| hex(&h))).find(|h| list.contains(h))
}

/// A pipeline left unmade for [`driver_fault`]: counted, the first 16 logged, recorded.
fn faulted(n: u64, progs: &[(&'static str, [u8; 16], usize, &[u8])], h: String) -> Lacks {
    if DRIVER_FAULTS.hit() <= 16 {
        host::log!("gfx: pipeline {n} not made: the driver's compiler faults on its program {h} (VICTORY_DRIVER_FAULTS)");
    }
    if !skip_missing() {
        host::stop!("gfx: a pipeline with a program the driver's compiler faults on (diag: VICTORY_MISSING_PROGRAMS=skip)", ());
    }
    record(n, progs, Some(format!("the driver's compiler faults on program {h}")))
}

pub(crate) static REFUSED_PIPELINES: host::Counter = host::Counter::new("gfx: pipelines Direct3D 12 refused with converted programs (made with no real pipeline: skip mode)");
pub(crate) static SKIPPED_DRAWS: host::Counter = host::Counter::new("gfx: draws skipped (program missing)");
pub(crate) static SKIPPED_DISPATCHES: host::Counter = host::Counter::new("gfx: dispatches skipped (program missing)");

/// A pipeline lacking a program or refused is made with no real pipeline and its draws skipped
/// (counted): always in a run (the owner's bar: nothing of ours ends a run); a stop with
/// `VICTORY_STRICT=1` and in the unit tests, unless `VICTORY_MISSING_PROGRAMS=skip`.
pub(crate) fn skip_missing() -> bool {
    if cfg!(test) {
        return std::env::var("VICTORY_MISSING_PROGRAMS").is_ok_and(|v| v == "skip");
    }
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_MISSING_PROGRAMS").is_ok_and(|v| v == "skip") || !host::strict())
}

/// The converted program for a stage's container (lane D's cache, keyed by the container's HASH).
fn converted(container: &[u8]) -> Option<std::sync::Arc<[u8]>> {
    cache_matches_constants();
    shader::cache::dxil_for(container)
}

/// The converted programs and gfx's binds must agree on constants (lane D): the cache's index
/// says `constants=real` in its first line when its programs read `cbuffer`s, and gfx binds real
/// constant buffers only under `VICTORY_REAL_CONSTANTS=1`. A mismatch is a named stop, once.
fn cache_matches_constants() {
    static DONE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        let index = host::paths::cache_dir().join("shader").join("index.tsv");
        let first = crate::engine::first_line(&index);
        let cache_real = first.split(['\t', ' ']).any(|w| w == "constants=real");
        // Root constants by parameter index (roots.rs ROOT_CONST_SPACE): programs converted before
        // read them at their container's own register and would be refused or read wrong. (Not in
        // gfx's tests, which use the machine's cache only for programs they skip.)
        if !cfg!(test) && !first.split(['\t', ' ']).any(|w| w == "rootconst=index") {
            host::log!("gfx: the shader cache's index ({}) does not say rootconst=index in its first line", index.display());
            host::stop!("gfx: the shader cache reads root constants by register, gfx binds them by parameter index (convert again)", ());
        }
        // Static samplers from the sampler heap's table (lane D's statics.tsv): programs converted
        // before read them at register(s, space) and need root-signature static samplers gfx
        // does not add.
        if !cfg!(test) && !first.split(['\t', ' ']).any(|w| w == "samplers=heap") {
            host::log!("gfx: the shader cache's index ({}) does not say samplers=heap in its first line", index.display());
            host::stop!("gfx: the shader cache reads static samplers by register, gfx gives them from the sampler heap (convert again)", ());
        }
        if cache_real != crate::real_constants() {
            host::log!("gfx: the shader cache's programs read constants as {} ({}), gfx binds them as {} (VICTORY_REAL_CONSTANTS)", if cache_real { "real constant buffers" } else { "raw views" }, index.display(), if crate::real_constants() { "real constant buffers" } else { "raw views" });
            host::stop!("gfx: the shader cache and gfx's constant-buffer form disagree (convert again, or set VICTORY_REAL_CONSTANTS to match)", ());
        }
    });
}

/// A missing program, as the work list writes it.
struct Missing {
    stage: &'static str,
    digest: [u8; 16],
    bytes: usize,
    /// Lane D's key, or why there is none ("variants:N" until D-04, "-" not in the store).
    key: String,
    /// The container's HASH chunk (lane D's store layout hash), hex.
    hash: String,
    first_pipeline: u64,
    pipelines: u64,
    draws: u64,
    /// Pipelines Direct3D 12 refused with this program converted (a linkage or binding fault in
    /// the conversion, not a missing one).
    refused: u64,
    /// The last refusal's reason (the debug layer's error text, or the HRESULT).
    reason: String,
}
static MISSING: Mutex<Vec<Missing>> = Mutex::new(Vec::new());

/// A container's digest (the 16 bytes after its magic): the work list's name for it.
fn digest(c: &[u8]) -> [u8; 16] {
    let mut d = [0; 16];
    if c.len() >= 20 {
        d.copy_from_slice(&c[4..20]);
    }
    d
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Write the work list: `<run>.missing-programs.tsv`, in order of first use.
fn write_list(m: &[Missing]) {
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let mut text = String::from("order\tstage\tcontainer_digest\tcontainer_bytes\tfirst_pipeline\tpipelines\tdraws_skipped\tcache_key\tcontainer_hash\trefused\trefusal\n");
    for (i, x) in m.iter().enumerate() {
        text += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", i + 1, x.stage, hex(&x.digest), x.bytes, x.first_pipeline, x.pipelines, x.draws, x.key, x.hash, x.refused, x.reason.replace(['\t', '\n'], " "));
    }
    let mut p = host::paths::logs_dir().join(&run);
    p.as_mut_os_string().push(".missing-programs.tsv");
    if let Err(e) = std::fs::write(&p, text) {
        host::log!("gfx: {}: {e}", p.display());
    }
}

/// Bytes of a DXGI vertex format (the ones the lifter's fetch table has); None for others.
fn format_bytes(f: u32) -> Option<u32> {
    Some(match f {
        2 => 16,
        6 => 12,
        10 | 16 => 8,
        24 | 28 | 87 | 30 | 34 | 36 | 37 | 41 | 42 => 4,
        49 => 2,
        61 | 62 => 1,
        _ => return None,
    })
}

/// The game pipeline's own state: the work list rows of its missing programs.
pub(crate) struct Lacks(pub Vec<usize>);

/// A graphics pipeline ready to make: the final stream (the engine's or the lifter's programs, the
/// PC's values, the rect geometry program), what it points at, and the engine's layouts.
pub(crate) struct Prepared<'a> {
    pub n: u64,
    pub stream: Vec<u8>,
    pub keep: Vec<std::sync::Arc<[u8]>>,
    pub stage_refs: Vec<(usize, crate::engine::DxilRef)>,
    all: Vec<(&'static str, [u8; 16], usize, &'a [u8])>,
    pub engine: Option<(ID3D12RootSignature, std::sync::Arc<crate::engine::Layout>)>,
    fade: Option<crate::engine::FadePlan>,
    /// The colour targets the console exports as FP16 (engine.rs fp16_targets).
    fp16: u32,
}

/// Slot 86's work: the real pipeline, or (skip mode) the rows of the programs it lacks.
pub(crate) fn make(dev: &ID3D12Device, stream: &[u8], real_root: *mut std::ffi::c_void, root_key: u64) -> Result<ID3D12PipelineState, Lacks> {
    let p = prepare(dev, stream, real_root, root_key)?;
    create(dev, p)
}

/// The game's stream made ready for the PC (lane B's prebuild makes it with pipelib the same way).
pub(crate) fn prepare<'a>(dev: &ID3D12Device, stream: &'a [u8], real_root: *mut std::ffi::c_void, root_key: u64) -> Result<Prepared<'a>, Lacks> {
    let n = next_pipeline_number();
    LAST.set(n);
    describe(n, stream, root_key);
    let mut s = stream.to_vec();
    let word = |s: &[u8], o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
    s[8..16].copy_from_slice(&(real_root as u64).to_le_bytes());
    let mut keep = Vec::new();
    let mut stage_refs = Vec::new();
    let mut lacks = Vec::new();
    let mut all = Vec::new();
    // Lane D: the stages are picked together (a container can stand for several compiled
    // variants): the vertex one by the input layout's (slot, byte offset, format) per element
    // (+0x260: {type, pointer, count}; D3D12_INPUT_ELEMENT_DESC), the others by sharing a
    // console pipeline record with it.
    let mut elems = Vec::new();
    if s.len() >= 0x274 {
        let (p, count) = (word(&s, 0x268) as usize, u32::from_le_bytes(s[0x270..0x274].try_into().unwrap()) as usize);
        for k in 0..if p == 0 { 0 } else { count } {
            let e = unsafe { std::slice::from_raw_parts((p + k * 32) as *const u8, 32) };
            let u = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
            elems.push((u(16), u(20), u(12)));
        }
        // D3D12_APPEND_ALIGNED_ELEMENT: right after the slot's previous element (lane C's review).
        let mut end = std::collections::HashMap::new();
        for e in elems.iter_mut() {
            if e.1 == u32::MAX {
                e.1 = end.get(&e.0).copied().unwrap_or(u32::MAX);
            }
            let next = format_bytes(e.2).filter(|_| e.1 != u32::MAX).map_or(u32::MAX, |n| e.1 + n);
            end.insert(e.0, next);
        }
    }
    let present: Vec<(usize, &'static str, &[u8])> = STAGES.iter().filter_map(|&(off, stage)| {
        let (p, len) = (word(&s, off + 8) as usize, word(&s, off + 16) as usize);
        (p != 0 && len != 0).then(|| (off, stage, unsafe { std::slice::from_raw_parts(p as *const u8, len) }))
    }).collect();
    // VICTORY_SHADERS=engine: every stage's engine program and the engine root signature
    // (engine.rs); the lifter's cache is not read.
    let mut fade = None;
    let engine = if crate::engine::on() {
        let every: Vec<_> = present.iter().map(|&(_, st, c)| (st, digest(c), c.len(), c)).collect();
        match crate::engine::stream(dev, &mut s, &present, &mut keep, &mut stage_refs) {
            Ok((root, layout, f)) => {
                all = every;
                fade = f;
                Some((root, layout))
            }
            Err(why) => {
                if MISSING_PIPELINES.hit() <= 8 {
                    host::log!("gfx: pipeline {n}: {why}");
                }
                if !skip_missing() {
                    host::stop!("gfx: a pipeline whose programs the engine does not have (diag: VICTORY_MISSING_PROGRAMS=skip)", ());
                }
                return Err(record(n, &every, Some(why)));
            }
        }
    } else {
        cache_matches_constants();
        None
    };
    let keys = if engine.is_some() { vec![None::<String>; present.len()] } else { shader::cache::pipeline_keys(&present.iter().map(|x| x.2).collect::<Vec<_>>(), &elems) };
    let mut vs_key = None;
    for (&(off, stage, c), key) in present.iter().zip(keys).filter(|_| engine.is_none()) {
        if stage == "VS" {
            vs_key = key.clone();
        }
        let len = c.len();
        all.push((stage, digest(c), len, c));
        match key.and_then(|k| shader::cache::dxil_by_key(&k)) {
            Some(dxil) => {
                s[off + 8..off + 16].copy_from_slice(&(dxil.as_ptr() as u64).to_le_bytes());
                s[off + 16..off + 24].copy_from_slice(&(dxil.len() as u64).to_le_bytes());
                stage_refs.push((off + 8, crate::engine::DxilRef::Inline(dxil.clone())));
                keep.push(dxil);
            }
            None => lacks.push((stage, digest(c), len, c)),
        }
    }
    if !lacks.is_empty() {
        if !skip_missing() {
            for (stage, d, len, _) in &lacks {
                host::log!("gfx: pipeline {n}: {stage} program not converted (container {}, {len} bytes)", hex(d));
            }
            host::stop!("gfx: a pipeline whose program is not converted yet (diag: VICTORY_MISSING_PROGRAMS=skip)", ());
        }
        MISSING_PIPELINES.hit();
        host::meter::count("gfx: pipelines with a program missing", 1, false);
        return Err(record(n, &lacks, None));
    }
    // Every enum field the PC takes from a fixed set (pcrange). A rect-list pipeline is made as a
    // triangle one with lane D's geometry program in the GS field (+0x70), which turns each
    // three-vertex rect into a four-vertex strip.
    match crate::pcrange::stream(&mut s, &elems.iter().map(|e| e.2).collect::<Vec<_>>()) {
        Ok(false) => {}
        Ok(true) => match if engine.is_some() {
            present.iter().find(|x| x.1 == "VS").and_then(|x| crate::engine::rect_gs(x.2))
        } else {
            vs_key.as_deref().and_then(shader::cache::rect_gs).map(|gs| (gs.clone(), crate::engine::DxilRef::Inline(gs)))
        } {
            Some((gs, gs_ref)) => {
                s[0x78..0x80].copy_from_slice(&(gs.as_ptr() as u64).to_le_bytes());
                s[0x80..0x88].copy_from_slice(&(gs.len() as u64).to_le_bytes());
                keep.push(gs);
                stage_refs.push((0x78, gs_ref));
                RECT_GS.hit();
            }
            None => {
                if RECT_NO_GS.hit() <= 4 {
                    host::log!("gfx: pipeline {n}: a rect-list pipeline whose vertex program ({vs_key:?}) has no geometry program in rectgs.tsv: one triangle per rect");
                }
            }
        },
        Err(why) => {
            host::log!("gfx: pipeline {n}: {why}");
            if !skip_missing() {
                host::stop!("gfx: a pipeline with a value the PC lacks", ());
            }
            REFUSED_PIPELINES.hit();
            return Err(record(n, &all, Some(why)));
        }
    }
    let fp16 = crate::engine::fp16_targets(stream);
    Ok(Prepared { n, stream: s, keep, stage_refs, all, engine, fade, fp16 })
}

/// A prepared pipeline made: from the warm-up, the library, or the driver (then stored).
pub(crate) fn create(dev: &ID3D12Device, p: Prepared) -> Result<ID3D12PipelineState, Lacks> {
    let Prepared { n, stream: mut s, keep, stage_refs, all, engine, fade, fp16 } = p;
    if let Some(h) = driver_fault(&all) {
        return Err(faulted(n, &all, h));
    }
    let Ok(dev2) = dev.cast::<ID3D12Device2>() else {
        return host::stop!("gfx: the device has no pipeline streams (ID3D12Device2; the pipeline made with none)", Err(record(n, &all, Some("no ID3D12Device2".into()))));
    };
    // Build the fade form handle BEFORE compiling the solid pipeline so cold/urged pipelines
    // compile solid + fade in parallel across workers (halving first-use faded draw stalls) and
    // `bound_before` pipelines queue fade forms at background priority without waiting on solid.
    let fade_arc = fade.map(|f| std::sync::Arc::new(crate::engine::Fade::new(&s, &stage_refs, f)));
    if let Some(ref f) = fade_arc {
        if crate::later::on() && crate::later::on_worker() && !crate::later::is_sibling_job() {
            if crate::later::is_urgent_job() {
                f.make_ahead_urgent();
            } else {
                f.make_ahead_bg();
            }
        }
    }
    // From the warm-up, the pipeline library, or made (and stored).
    let res = match crate::errors_expected(|| crate::pipelib::graphics(&mut s, |desc| unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) })) {
        Ok(p) => {
            name(&p, n);
            LAST_ENGINE.set(engine);
            LAST_FADE.set(fade_arc);
            LAST_VARIANTS.set(Some(std::sync::Arc::new(crate::engine::Variants::new(&s, stage_refs))));
            LAST_FP16.set(fp16);
            LAST_PROGRAMS.set(Some(all.iter().map(|(st, d, len, _)| format!("{st} {} ({len} bytes)", hex(d))).collect::<Vec<_>>().join(", ")));
            Ok(p)
        }
        Err(e) => {
            if let Some(ref f) = fade_arc {
                let _ = crate::later::forget(std::sync::Arc::as_ptr(f) as usize);
            }
            host::log!("gfx: pipeline {n} failed: {e}");
            let why = match crate::last_debug_error() {
                t if t.is_empty() => e.to_string(),
                t => t,
            };
            if !skip_missing() {
                host::stop!("gfx: a pipeline Direct3D 12 refused", ());
            }
            // Skip mode: as a pipeline lacking its programs, each of them listed as refused.
            REFUSED_PIPELINES.hit();
            host::meter::count("gfx: pipelines refused with converted programs", 1, false);
            Err(record(n, &all, Some(why)))
        }
    };
    drop(keep);
    res
}

static RECT_GS: host::Counter = host::Counter::new("gfx: rect-list pipelines given their geometry program (the 4th corner)");
static RECT_NO_GS: host::Counter = host::Counter::new("gfx: rect-list pipelines with no geometry program (one triangle per rect)");

thread_local! {
    static LAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The engine root signature and layout of the pipeline this thread made last (None: lifter).
    static LAST_ENGINE: std::cell::Cell<Option<(ID3D12RootSignature, std::sync::Arc<crate::engine::Layout>)>> = const { std::cell::Cell::new(None) };
    static LAST_FADE: std::cell::Cell<Option<std::sync::Arc<crate::engine::Fade>>> = const { std::cell::Cell::new(None) };
    static LAST_THREADS: std::cell::Cell<[u32; 3]> = const { std::cell::Cell::new([0; 3]) };
    static LAST_BOUNDED: std::cell::Cell<Option<std::sync::Arc<crate::engine::Bounded>>> = const { std::cell::Cell::new(None) };
    static LAST_VARIANTS: std::cell::Cell<Option<std::sync::Arc<crate::engine::Variants>>> = const { std::cell::Cell::new(None) };
    static LAST_PROGRAMS: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
    static LAST_FP16: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// The engine root signature and layout of the pipeline this thread made last, once.
/// The made pipeline's programs, for the census (stage, container digest, bytes).
pub(crate) fn take_fp16() -> u32 {
    LAST_FP16.take()
}

pub(crate) fn take_programs() -> Option<String> {
    LAST_PROGRAMS.take()
}

pub(crate) fn take_variants() -> Option<std::sync::Arc<crate::engine::Variants>> {
    LAST_VARIANTS.take()
}

/// The made compute pipeline's bounded (.tc) form, if its program has one.
pub(crate) fn take_bounded() -> Option<std::sync::Arc<crate::engine::Bounded>> {
    LAST_BOUNDED.take()
}

/// The made compute pipeline's group size ([0; 3]: none known).
pub(crate) fn take_threads() -> [u32; 3] {
    LAST_THREADS.take()
}

pub(crate) fn take_fade() -> Option<std::sync::Arc<crate::engine::Fade>> {
    LAST_FADE.take()
}

pub(crate) fn take_engine() -> Option<(ID3D12RootSignature, std::sync::Arc<crate::engine::Layout>)> {
    LAST_ENGINE.take()
}
/// The number of the pipeline this thread made last (its labels).
pub(crate) fn last_number() -> u64 {
    LAST.get()
}

/// A real pipeline's name, for the debug layer and capture tools.
fn name(p: &ID3D12PipelineState, n: u64) {
    if cfg!(debug_assertions) {
        let w: Vec<u16> = format!("game pipeline {n}").encode_utf16().chain([0]).collect();
        let _ = unsafe { p.SetName(windows::core::PCWSTR(w.as_ptr())) };
    }
}

/// The pipeline descriptions the game asks for, one line per distinct one, in
/// `<run>.pipelines.tsv`, so the library of real pipelines can be built ahead of a run. A line:
/// key, first pipeline, root signature key, per stage the container digest and hash, the input
/// layout, and the 0x2b0-byte stream (X-160) with its pointers zeroed.
static DESCRIBED: Mutex<Option<(std::collections::HashSet<u64>, Option<std::fs::File>)>> = Mutex::new(None);
pub(crate) static DESCRIPTIONS: host::Counter = host::Counter::new("gfx: distinct pipeline descriptions recorded (<run>.pipelines.tsv)");

fn write_description(text: String) {
    use std::hash::{Hash, Hasher};
    use std::io::Write;
    // The key leaves out the first field (the pipeline's number).
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.split_once('\t').map_or("", |(_, rest)| rest).hash(&mut h);
    let key = h.finish();
    let mut g = DESCRIBED.lock().unwrap();
    let (seen, file) = g.get_or_insert_with(|| {
        let f = std::env::var_os("VICTORY_RUN").and_then(|run| {
            let mut p = host::paths::logs_dir().join(run);
            p.as_mut_os_string().push(".pipelines.tsv");
            let mut f = std::fs::File::create(&p).ok()?;
            let _ = f.write_all(b"key\tfirst_pipeline\troot_key\tstages\tinput_layout\tstream\n");
            Some(f)
        });
        (std::collections::HashSet::new(), f)
    });
    if !seen.insert(key) {
        return;
    }
    DESCRIPTIONS.hit();
    if let Some(f) = file {
        let _ = writeln!(f, "{key:016x}\t{text}");
    }
}

fn describe(n: u64, stream: &[u8], root_key: u64) {
    let word = |o: usize| u64::from_le_bytes(stream[o..o + 8].try_into().unwrap());
    let mut s = stream.to_vec();
    s[8..16].fill(0);
    let mut stages = String::new();
    for (off, stage) in STAGES {
        let (p, len) = (word(off + 8) as usize, word(off + 16) as usize);
        s[off + 8..off + 16].fill(0);
        if p != 0 && len != 0 {
            let c = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
            stages += &format!("{stage}:{}:{};", hex(&digest(c)), shader::container::hash(c).map_or("-".into(), |h| hex(&h)));
        }
    }
    // The input layout (+0x260: {type, pointer, count}): its elements, semantic names read out.
    let mut layout = String::new();
    if stream.len() >= 0x274 {
        let (p, count) = (word(0x268) as usize, u32::from_le_bytes(stream[0x270..0x274].try_into().unwrap()) as usize);
        s[0x268..0x270].fill(0);
        for k in 0..if p == 0 { 0 } else { count } {
            let e = unsafe { std::slice::from_raw_parts((p + k * 32) as *const u8, 32) };
            let name_p = u64::from_le_bytes(e[0..8].try_into().unwrap()) as *const std::ffi::c_char;
            let name = if name_p.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(name_p) }.to_string_lossy().into_owned() };
            let u = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap());
            layout += &format!("{name},{},{},{},{},{},{};", u(8), u(12), u(16), u(20), u(24), u(28));
        }
    }
    crate::leave_out_note(n, &stages);
    crate::uses::stages(n, &stages); // lane H
    write_description(format!("{n}\t{root_key:016x}\t{stages}\t{layout}\t{}", hex(&s)));
}

fn describe_compute(n: u64, cs: &[u8], root_key: u64) {
    let stages = format!("CS:{}:{};", hex(&digest(cs)), shader::container::hash(cs).map_or("-".into(), |h| hex(&h)));
    crate::uses::stages(n, &stages); // lane H
    write_description(format!("{n}\t{root_key:016x}\t{stages}\t\t"));
}

/// Add a pipeline's programs to the work list (as missing, or as converted but refused); their rows.
fn record(n: u64, progs: &[(&'static str, [u8; 16], usize, &[u8])], refused: Option<String>) -> Lacks {
    let mut m = MISSING.lock().unwrap();
    let mut rows = Vec::new();
    for &(stage, d, len, c) in progs {
        let i = match m.iter().position(|x| x.digest == d && x.stage == stage) {
            Some(i) => i,
            None => {
                let key = match shader::cache::keys_for(c).as_slice() {
                    [k] => k.clone(),
                    [] => "-".into(),
                    ks => format!("variants:{}", ks.len()),
                };
                let hash = shader::container::hash(c).map_or("-".into(), |h| hex(&h));
                m.push(Missing { stage, digest: d, bytes: len, key, hash, first_pipeline: n, pipelines: 0, draws: 0, refused: 0, reason: String::new() });
                m.len() - 1
            }
        };
        m[i].pipelines += 1;
        if let Some(why) = &refused {
            m[i].refused += 1;
            m[i].reason = why.clone();
        }
        rows.push(i);
    }
    // Rewritten at most once a second here, and at presents: rewriting the whole file at every
    // such pipeline, under this lock, held the game's pipeline threads for over 30 s in the
    // burst of about 26,000 after the first frame (the card runs' stall). A stop within the
    // second loses that second's counts.
    static WRITTEN: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut w = WRITTEN.lock().unwrap();
    if w.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0) {
        *w = Some(std::time::Instant::now());
        write_list(&m);
    }
    Lacks(rows)
}

/// A compute pipeline (slot 62's standard description): the real one, or (skip mode) its lack.
pub(crate) fn make_compute(dev: &ID3D12Device, cs: &[u8], real_root: Option<ID3D12RootSignature>, root_key: u64) -> Result<ID3D12PipelineState, Lacks> {
    let n = next_pipeline_number();
    LAST.set(n);
    describe_compute(n, cs, root_key);
    let entry = [("CS", digest(cs), cs.len(), cs)];
    if let Some(h) = driver_fault(&entry) {
        return Err(faulted(n, &entry, h));
    }
    // VICTORY_SHADERS=engine: the engine program and its root signature (engine.rs).
    if crate::engine::on() {
        let made = crate::engine::compute(dev, cs).and_then(|(root, layout, dxil)| {
            let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
                ..Default::default()
            };
            let r = crate::errors_expected(|| crate::pipelib::compute(&d, &dxil, |d| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(d) }));
            let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
            // Its group size (DispatchX with thread counts: list slot 80).
            LAST_THREADS.set(shader::container::chunk(&dxil, b"PSV0").and_then(shader::sig::psv_numthreads).unwrap_or([0; 3]));
            r.map(|p| (p, root, layout)).map_err(|e| match crate::last_debug_error() {
                t if t.is_empty() => e.to_string(),
                t => t,
            })
        });
        return match made {
            Ok((p, root, layout)) => {
                if let Some(h) = shader::container::hash(cs) {
                    crate::cbwatch::made(p.as_raw() as usize, &hex(&h), &layout);
                }
                LAST_ENGINE.set(Some((root, layout)));
                LAST_BOUNDED.set(crate::engine::Bounded::of(cs));
                LAST_PROGRAMS.set(Some(format!("CS {} ({} bytes)", hex(&entry[0].1), cs.len())));
                Ok(p)
            }
            Err(why) => {
                if MISSING_PIPELINES.hit() <= 8 {
                    host::log!("gfx: compute pipeline {n}: {why}");
                }
                if !skip_missing() {
                    host::stop!("gfx: a compute pipeline whose engine program is missing or refused (diag: VICTORY_MISSING_PROGRAMS=skip)", ());
                }
                Err(record(n, &entry, Some(why)))
            }
        };
    }
    let Some(dxil) = converted(cs) else {
        if !skip_missing() {
            host::log!("gfx: compute pipeline {n}: CS program not converted (container {}, {} bytes)", hex(&digest(cs)), cs.len());
            host::stop!("gfx: a pipeline whose program is not converted yet (diag: VICTORY_MISSING_PROGRAMS=skip)", ());
        }
        MISSING_PIPELINES.hit();
        host::meter::count("gfx: pipelines with a program missing", 1, false);
        return Err(record(n, &entry, None));
    };
    let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(real_root),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let r = crate::errors_expected(|| crate::pipelib::compute(&d, &dxil, |d| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(d) }));
    let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
    match r {
        Ok(p) => Ok(p),
        Err(e) => {
            host::log!("gfx: compute pipeline {n} failed: {e}");
            if !skip_missing() {
                host::stop!("gfx: a pipeline Direct3D 12 refused", ());
            }
            let why = match crate::last_debug_error() {
                t if t.is_empty() => e.to_string(),
                t => t,
            };
            REFUSED_PIPELINES.hit();
            host::meter::count("gfx: pipelines refused with converted programs", 1, false);
            Err(record(n, &entry, Some(why)))
        }
    }
}

static FRAME_DRAWS: AtomicU64 = AtomicU64::new(0);
static FRAME_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// A draw or dispatch skipped with a pipeline that lacks programs.
pub(crate) fn skipped(lacks: &Lacks, dispatch: bool) {
    // Lane A's meter: work the console did that this frame did not (left out), per second and in
    // the scorecard's completeness row.
    if dispatch {
        SKIPPED_DISPATCHES.hit();
        FRAME_DISPATCHES.fetch_add(1, Relaxed);
        host::meter::count("gfx: dispatches skipped (program missing)", 1, true);
    } else {
        SKIPPED_DRAWS.hit();
        FRAME_DRAWS.fetch_add(1, Relaxed);
        host::meter::count("gfx: draws skipped (program missing)", 1, true);
    }
    let mut m = MISSING.lock().unwrap();
    for &i in &lacks.0 {
        m[i].draws += 1;
    }
}

/// At each present: the frame's skips, a line a second while any happen, the work list's counts.
pub(crate) fn frame_done() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let (d, c) = (FRAME_DRAWS.swap(0, Relaxed), FRAME_DISPATCHES.swap(0, Relaxed));
    if d + c == 0 && MISSING_PIPELINES.get() == 0 {
        return;
    }
    let mut last = LAST.lock().unwrap();
    if last.is_some_and(|t| t.elapsed().as_secs_f64() < 1.0) {
        return;
    }
    *last = Some(std::time::Instant::now());
    let m = MISSING.lock().unwrap();
    host::log!(
        "gfx: this frame {d} draws and {c} dispatches skipped (program missing); in all {} draws, {} dispatches, {} pipelines, {} programs missing",
        SKIPPED_DRAWS.get(), SKIPPED_DISPATCHES.get(), MISSING_PIPELINES.get(), m.len()
    );
    write_list(&m);
}

#[cfg(test)]
/// The work list as (stage, pipelines, draws skipped), for the tests.
pub(crate) fn missing_rows() -> Vec<(&'static str, u64, u64)> {
    MISSING.lock().unwrap().iter().map(|m| (m.stage, m.pipelines, m.draws)).collect()
}

#[cfg(test)]
#[test]
fn pipeline_numbers_are_globally_unique_across_threads() {
    use std::collections::HashSet;
    const THREADS: usize = 8;
    const PER_THREAD: usize = 128;
    let handles: Vec<_> = (0..THREADS)
        .map(|_| std::thread::spawn(|| (0..PER_THREAD).map(|_| next_pipeline_number()).collect::<Vec<_>>()))
        .collect();
    let mut seen = HashSet::with_capacity(THREADS * PER_THREAD);
    for h in handles {
        for id in h.join().unwrap() {
            assert!(id > 0);
            assert!(seen.insert(id), "duplicate pipeline number {id}");
        }
    }
    assert_eq!(seen.len(), THREADS * PER_THREAD);
}
