//! The pipeline library on the software renderer: one pipeline for a repeated stream, the key
//! stable when pointers move and new when one program byte changes, the library round trip
//! through its file, a fresh library for another adapter's header, and the warm list rebuilding
//! pipelines without the game.

use super::*;
use std::ffi::CString;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Dxgi::Common::*;

fn warp() -> ID3D12Device {
    unsafe {
        crate::debug_first(); // before any device of the process (lib.rs debug_first)
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    }
}

fn compile(src: &str, target: windows::core::PCSTR) -> Vec<u8> {
    let mut code: Option<ID3DBlob> = None;
    unsafe { D3DCompile(src.as_ptr() as *const _, src.len(), windows::core::s!("t"), None, None, windows::core::s!("main"), target, 0, 0, &mut code, None) }.unwrap();
    let c = code.unwrap();
    unsafe { std::slice::from_raw_parts(c.GetBufferPointer() as *const u8, c.GetBufferSize()) }.to_vec()
}

fn bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// A stream in the game's layout (X-160): subobject types at fixed offsets, pointer-holding
/// contents at +8, the rest at +4.
fn stream(root: &ID3D12RootSignature, vs: &[u8], ps: &[u8], elements: &[u8], count: u32) -> Vec<u8> {
    let mut s = vec![0u8; 0x2b0];
    let mut put = |o: usize, b: &[u8]| s[o..o + b.len()].copy_from_slice(b);
    put(0x00, &0u32.to_le_bytes());
    put(0x08, &(root.as_raw() as u64).to_le_bytes());
    for (o, t, code) in [(0x10, 1u32, vs), (0x28, 2, ps)] {
        put(o, &t.to_le_bytes());
        put(o + 8, &(code.as_ptr() as u64).to_le_bytes());
        put(o + 16, &(code.len() as u64).to_le_bytes());
    }
    for (o, t) in [(0x40, 3u32), (0x58, 4), (0x70, 5)] {
        put(o, &t.to_le_bytes());
    }
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC { SrcBlend: D3D12_BLEND_ONE, DestBlend: D3D12_BLEND_ZERO, BlendOp: D3D12_BLEND_OP_ADD, SrcBlendAlpha: D3D12_BLEND_ONE, DestBlendAlpha: D3D12_BLEND_ZERO, BlendOpAlpha: D3D12_BLEND_OP_ADD, LogicOp: D3D12_LOGIC_OP_NOOP, RenderTargetWriteMask: 0xf, ..Default::default() };
    assert_eq!(std::mem::size_of::<D3D12_BLEND_DESC>(), 0x148);
    put(0x88, &8u32.to_le_bytes());
    put(0x8c, bytes(&blend));
    put(0x1d8, &9u32.to_le_bytes());
    put(0x1dc, &u32::MAX.to_le_bytes());
    let rast = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() };
    put(0x1e0, &10u32.to_le_bytes());
    put(0x1e4, bytes(&rast));
    assert_eq!(std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>(), 56);
    put(0x210, &0x15u32.to_le_bytes());
    put(0x214, bytes(&D3D12_DEPTH_STENCIL_DESC1::default()));
    put(0x250, &0x11u32.to_le_bytes());
    put(0x254, bytes(&DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }));
    put(0x260, &0x0cu32.to_le_bytes());
    put(0x268, &(elements.as_ptr() as u64).to_le_bytes());
    put(0x270, &count.to_le_bytes());
    put(0x278, &0x0eu32.to_le_bytes());
    put(0x27c, &(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0 as u32).to_le_bytes());
    let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
    rt.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(std::mem::size_of::<D3D12_RT_FORMAT_ARRAY>(), 36);
    put(0x280, &0x0fu32.to_le_bytes());
    put(0x284, bytes(&rt));
    put(0x2a8, &0x10u32.to_le_bytes());
    s
}

/// One input element (POSITION, float3) naming `name`.
fn element(name: &CString) -> Vec<u8> {
    let e = D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(name.as_ptr() as *const u8), Format: DXGI_FORMAT_R32G32B32_FLOAT, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, ..Default::default() };
    assert_eq!(std::mem::size_of::<D3D12_INPUT_ELEMENT_DESC>(), ELEMENT);
    bytes(&e).to_vec()
}

static PIPELIB_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn the_library_keys_stores_reloads_and_warms_pipelines() {
    let _guard = PIPELIB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("pipelib-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    *TEST_DIR.lock().unwrap() = Some(d.clone());
    *PROGRAMS_KEPT.lock().unwrap() = None;
    let dev = warp();
    let desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let blob = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }.to_vec();
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &blob) }.unwrap();
    root_made(root.as_raw() as usize, &blob);
    let vs = compile("float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1); }", windows::core::s!("vs_5_1"));
    let ps = compile("float4 main() : SV_Target { return 1; }", windows::core::s!("ps_5_1"));
    let cs = compile("[numthreads(1,1,1)] void main() {}", windows::core::s!("cs_5_1"));
    let pos = CString::new("POSITION").unwrap();
    let el = element(&pos);
    *LIB.lock().unwrap() = open(&dev);
    assert!(LIB.lock().unwrap().is_some(), "WARP has pipeline libraries");

    // One pipeline for a repeated stream.
    let made = std::sync::atomic::AtomicU32::new(0);
    let dev2: ID3D12Device2 = dev.cast().unwrap();
    let mk = |desc: &D3D12_PIPELINE_STATE_STREAM_DESC| {
        made.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(desc) }
    };
    let mut s1 = stream(&root, &vs, &ps, &el, 1);
    // A cold library: the first ask is never a load (the driver warns for every name it lacks),
    // it is made and stored; the repeat is loaded.
    let (loaded0, misses) = (LOADED.get(), LOAD_MISSES.get());
    let k = graphics_key(&s1).unwrap().0;
    assert!(!holds(k));
    let p1 = graphics(&mut s1, mk).unwrap();
    assert!(holds(k) && LOADED.get() == loaded0, "made and stored, not loaded");
    let (loaded, repeats) = (LOADED.get(), REPEATS.get());
    let p2 = graphics(&mut s1.clone(), mk).unwrap();
    assert_eq!(made.load(std::sync::atomic::Ordering::SeqCst), 1, "a repeat is loaded from the library, not made again");
    assert_eq!((LOADED.get() - loaded, REPEATS.get() - repeats, LOAD_MISSES.get() - misses), (1, 1, 0));
    // A twin with other leftovers in the bytes no field owns: the same key, and loaded, not
    // refused (what Direct3D 12 compares has its padding zeroed too).
    let mut twin = s1.clone();
    for r in padding() {
        twin[r].fill(0x5a);
    }
    assert_eq!(graphics_key(&twin).unwrap().0, k);
    let loaded = LOADED.get();
    graphics(&mut twin, mk).unwrap();
    assert_eq!((made.load(std::sync::atomic::Ordering::SeqCst), LOADED.get() - loaded, LOAD_MISSES.get() - misses), (1, 1, 0), "a padding twin loads");
    // The miss counter can fire: a key the library is said to hold but does not.
    let ps9 = compile("float4 main() : SV_Target { return 0.5; }", windows::core::s!("ps_5_1"));
    let mut s9 = stream(&root, &vs, &ps9, &el, 1);
    let k9 = graphics_key(&s9).unwrap().0;
    LIB.lock().unwrap().as_mut().unwrap().held.insert(k9);
    crate::errors_expected(|| graphics(&mut s9, mk)).unwrap();
    assert_eq!(LOAD_MISSES.get() - misses, 1, "a held key the library refuses is counted");
    assert!(MAP.lock().unwrap().as_ref().is_none_or(|m| m.is_empty()), "a game-made pipeline is not held");

    // The key: stable when pointers move, new when one program byte changes.
    let k1 = graphics_key(&s1).unwrap().0;
    let (vs2, ps2, pos2) = (vs.clone(), ps.clone(), CString::new("POSITION").unwrap());
    let el2 = element(&pos2);
    let s2 = stream(&root, &vs2, &ps2, &el2, 1);
    assert_ne!(word(&s1, 0x18), word(&s2, 0x18));
    assert_eq!(graphics_key(&s2).unwrap().0, k1, "the same content at new addresses");
    let mut s4 = s2.clone();
    for r in padding() {
        s4[r].fill(0xcc); // what a stack leaves in padding
    }
    assert_eq!(graphics_key(&s4).unwrap().0, k1, "padding is not content");
    let mut ps3 = ps.clone();
    *ps3.last_mut().unwrap() ^= 1;
    assert_ne!(graphics_key(&stream(&root, &vs, &ps3, &el, 1)).unwrap().0, k1, "one program byte changed");

    // A compute pipeline the same way.
    let cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const _, BytecodeLength: cs.len() }, ..Default::default() };
    let c1 = compute(&cdesc, &cs, |d| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(d) }).unwrap();
    let kc = compute_key(root_of(root.as_raw() as usize).unwrap(), &cs).0;

    // The library round-trips through its file: a fresh map, the library reopened, the pipeline loaded.
    flush();
    let file = lib_file(&header(&dev));
    assert!(file.exists() && d.join(WARM_FILE).exists());
    *MAP.lock().unwrap() = None;
    *LIB.lock().unwrap() = open(&dev);
    let loaded = LOADED.get();
    let p3 = graphics(&mut s1, |_| panic!("made again: not loaded from the library")).unwrap();
    assert_eq!(LOADED.get(), loaded + 1);
    drop((p1, p2, p3, c1));

    // The warm list rebuilds both without the game: a fresh map and a fresh root registry, the
    // rows read back from the file, one stale row (its root file gone) dropped.
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    // A key the game asked for already this run is not warmed into the map: a fresh run's list.
    *WARM.lock().unwrap() = None;
    let mut rows = read_warm(&d.join(WARM_FILE));
    rows.retain(|r| r.0 != k9); // the miss-counter probe's row
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), [k1, kc], "both rows, in order of first use");
    seed(&rows);
    let mut stale = rows[0].1.clone();
    stale.root ^= 1;
    rows.push((1, stale));
    assert_eq!(warm_up(&dev, rows), (2, 1), "both rebuilt, the stale row dropped");
    let held = |k| MAP.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&k));
    assert!(held(k1) && held(kc), "both warmed into the map");
    let hits = MAP_HITS.get();
    // (The root registry was rebuilt from the warm-up's own root object; the game's root object
    // is registered again when the game makes it.)
    root_made(root.as_raw() as usize, &blob);
    let _ = graphics(&mut stream(&root, &vs2, &ps2, &el2, 1), |_| panic!("not warmed")).unwrap();
    assert!(MAP_HITS.get() > hits, "a warmed pipeline is a map hit");
    assert!(!held(k1) && held(kc), "the first ask takes the warmed pipeline out of the map");
    // This run asked only k1, but its list keeps the last list's kc (and the probe's k9 row).
    flush();
    assert_eq!(read_warm(&d.join(WARM_FILE)).iter().map(|r| r.0).filter(|&k| k != k9).collect::<Vec<_>>(), [k1, kc], "a short run keeps the last list's rows");
    // Asked already: the warm-up keeps its rebuild out of the map.
    warm_up(&dev, read_warm(&d.join(WARM_FILE)).into_iter().filter(|r| r.0 == k1).collect());
    assert!(!held(k1), "a pipeline the game asked for is not warmed into the map");

    // Another adapter's library is a file of its own, left alone; another driver's header in
    // this adapter's file starts a fresh library, the old file kept.
    flush();
    let other = d.join("library-ffff-ffff.bin");
    std::fs::write(&other, b"another adapter").unwrap();
    let mut f = std::fs::read(&file).unwrap();
    f[24] ^= 0xff; // the driver version
    std::fs::write(&file, f).unwrap();
    *LIB.lock().unwrap() = open(&dev);
    assert!(file.with_extension("old").exists(), "the other driver's library set aside");
    assert_eq!(std::fs::read(&other).unwrap(), b"another adapter", "another adapter's file untouched");
    assert!(!holds(k1), "a fresh library holds nothing");
    let _ = std::mem::ManuallyDrop::into_inner(cdesc.pRootSignature);
    // The bound list: a first bind written for the next run, read back there as bound before.
    let _b = BOUND_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    *BOUND.lock().unwrap() = None;
    let kb = game_compute_key(&cs, 99);
    assert!(!bound_before(kb));
    bound_now(kb);
    flush();
    assert!(std::fs::read_to_string(d.join("bound.tsv")).unwrap().contains(&hex(kb)));
    *BOUND.lock().unwrap() = None;
    assert!(bound_before(kb), "the next run makes it ahead");
    *BOUND.lock().unwrap() = None;
    *TEST_DIR.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&d);
}

/// The prebuild reads programs.rs's description lines back field for field: the root key, each
/// stage's name, digest and hash, the input layout's elements, the stream (its padding zeroed);
/// a pipeline seen before, under any first column and with any padding, is read once.
#[test]
fn recorded_descriptions_read_back_for_the_prebuild() {
    let d = std::env::temp_dir().join(format!("pipelib-pre-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    let digest = "000102030405060708090a0b0c0d0e0f";
    let line = format!("00000000000000aa\t7\t00000000000000bb\tVS:{digest}:{}:;PS:{digest}:{}:;\tPOSITION,0,6,0,0,0,0;TEXCOORD,1,16,0,12,0,0;\t{}\n", "11".repeat(16), "22".repeat(16), "ab".repeat(0x2b0));
    let a = d.join("a.pipelines.tsv");
    // The same pipeline again under another first column, with other bytes in a padding gap.
    let pad = padding().next().unwrap();
    let mut twin = line.replacen("00000000000000aa", "00000000000000ad", 1);
    let at = twin.rfind('\t').unwrap() + 1 + 2 * pad.start;
    twin.replace_range(at..at + 2, "cd");
    std::fs::write(&a, format!("key\tfirst_pipeline\troot_key\tstages\tinput_layout\tstream\n{line}{}{twin}", line.replacen("00000000000000aa", "00000000000000ac", 1).replacen("\t7\t00000000000000bb", "\t9\t00000000000000cc", 1))).unwrap();
    let rows = read_descriptions(&[a.clone(), a], &mut HashSet::new());
    let _ = std::fs::remove_dir_all(&d);
    assert_eq!(rows.len(), 2, "two pipelines: the twin and the second list's copies read once");
    let r = &rows[0];
    assert_eq!(r.root_key, 0xbb);
    let want: [u8; 16] = std::array::from_fn(|i| i as u8);
    assert_eq!(r.stages.iter().map(|(n, dg, h)| (n.as_str(), *dg, h.len())).collect::<Vec<_>>(), [("VS", want, 32), ("PS", want, 32)]);
    assert_eq!(r.layout, [("POSITION".to_string(), [0, 6, 0, 0, 0, 0]), ("TEXCOORD".to_string(), [1, 16, 0, 12, 0, 0])]);
    let gaps: Vec<_> = padding().flatten().collect();
    assert!(r.stream.len() == 0x2b0 && r.stream.iter().enumerate().all(|(i, &b)| b == if gaps.contains(&i) { 0 } else { 0xab }));
    assert_eq!(rows[1].root_key, 0xcc);
    assert_eq!((stage_place("VS"), stage_place("GS"), stage_place("CS")), (Some(0x10), Some(0x70), None));
}

#[test]
fn a_games_description_key_names_its_containers_not_their_addresses() {
    // Two containers with digests, and the same bytes again elsewhere.
    let c = |tag: u8| {
        let mut v = b"DXBC".to_vec();
        v.extend([tag; 16]);
        v.extend([0u8; 40]);
        v
    };
    let (vs, ps) = (c(1), c(2));
    let (vs2, ps2) = (vs.clone(), ps.clone());
    let name = CString::new("POSITION").unwrap();
    let name2 = CString::new("POSITION").unwrap();
    let (e, e2) = (element(&name), element(&name2));
    let raw = |vs: &[u8], ps: &[u8], e: &[u8]| {
        let mut s = vec![0u8; 0x2b0];
        let mut put = |o: usize, v: u64| s[o..o + 8].copy_from_slice(&v.to_le_bytes());
        put(0x08, 0x1234);
        put(0x18, vs.as_ptr() as u64);
        put(0x20, vs.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        put(0x268, e.as_ptr() as u64);
        s[0x270] = 1;
        s
    };
    let k = game_graphics_key(&raw(&vs, &ps, &e), 7);
    assert_eq!(k, game_graphics_key(&raw(&vs2, &ps2, &e2), 7), "pointers moved: the same key");
    assert_ne!(k, game_graphics_key(&raw(&vs, &ps, &e), 8), "another root");
    assert_ne!(k, game_graphics_key(&raw(&ps, &vs, &e), 7), "programs swapped");
    // Exact shader-stage combo ignores non-shader state and root signature, but distinguishes shaders.
    let mut s_state = raw(&vs, &ps, &e);
    s_state[0x90] ^= 0x01; // different blend/rasterizer state byte
    let c1 = game_graphics_stage_combo(&raw(&vs, &ps, &e));
    assert_ne!(c1, 0);
    assert_eq!(c1, game_graphics_stage_combo(&raw(&vs2, &ps2, &e2)), "pointers moved: same stage combo");
    assert_eq!(c1, game_graphics_stage_combo(&s_state), "different raster/blend state: same stage combo");
    assert_ne!(c1, game_graphics_stage_combo(&raw(&ps, &vs, &e)), "swapped shader stages: different combo");
    assert_ne!(game_compute_key(&vs, 7), game_compute_key(&ps, 7));
    assert_eq!(game_compute_key(&vs, 7), game_compute_key(&vs2, 7));
    // A first bind is written for the next run.
    let _b = BOUND_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    bound_now(k);
    assert!(bound(|b| b.all.contains(&k) && !b.before.contains(&k)), "kept for bound.tsv, not made ahead this run");
}

/// The game's own list (index.tsv): compute records' containers once each; a graphics record is
/// covered only when a description names every one of its containers.
#[test]
fn the_stores_list_gives_compute_containers_and_graphics_cover() {
    let text = "key\tcode\tstage\tcode_bytes\tlayout_bytes\tuses\tlayout_hash\trecords\n\
        a\t0\t7\t1\t1\t1\tc1\t10\n\
        b\t1\t7\t1\t1\t1\tc1\t11\n\
        c\t2\t7\t1\t1\t1\t-\t12\n\
        d\t3\t0\t1\t1\t1\tv1\t20,21\n\
        e\t4\t1\t1\t1\t1\tp1\t20\n\
        f\t5\t1\t1\t1\t1\tp2\t21\n";
    let st = super::read_store(text);
    assert_eq!(st.compute, ["c1"]);
    assert_eq!(st.graphics.len(), 2);
    let d = |hs: &[&str]| super::Description { root_key: 0, stages: hs.iter().map(|h| ("VS".to_string(), [0; 16], h.to_string())).collect(), layout: Vec::new(), stream: Vec::new() };
    let (covered, rest) = super::store_cover(&st, &[d(&["v1", "p1"])]);
    assert_eq!((covered, rest), (1, vec![0x21]));
}

#[test]
fn bypass_library_predicate_handles_vendor_flag_and_overrides() {
    assert!(bypass_library_for(None, 0x1002, true), "AMD + DRIVER_MANAGED_CACHE bypasses by default");
    assert!(!bypass_library_for(None, 0x1002, false), "AMD without DRIVER_MANAGED_CACHE keeps library");
    assert!(!bypass_library_for(None, 0x1414, true), "WARP keeps library by default");
    assert!(!bypass_library_for(None, 0x10de, true), "non-AMD keeps library by default");
    assert!(!bypass_library_for(Some("on"), 0x1002, true), "explicit on forces library");
    assert!(!bypass_library_for(Some("1"), 0x1002, true), "explicit 1 forces library");
    assert!(bypass_library_for(Some("off"), 0x1414, false), "explicit off forces bypass");
    assert!(bypass_library_for(Some("0"), 0x1414, false), "explicit 0 forces bypass");
    assert!(bypass_library_for(Some("auto"), 0x1002, true), "explicit auto uses default heuristic");
}

#[test]
fn warm_policy_and_drain_threshold_predicates() {
    assert!(warm_policy_for(None, true), "AMD bypass defaults warm-up ON (paired A/B: <1 s warm-up, 3-4x fewer waits)");
    assert!(warm_policy_for(Some("auto"), true), "explicit auto on AMD bypass keeps warm-up ON");
    assert!(warm_policy_for(None, false), "library mode defaults warm-up ON");
    assert!(warm_policy_for(Some("auto"), false), "explicit auto in library mode keeps warm-up ON");
    assert!(warm_policy_for(Some("1"), true), "explicit 1 forces warm-up ON in bypass");
    assert!(warm_policy_for(Some("on"), true), "explicit on forces warm-up ON in bypass");
    assert!(warm_policy_for(Some("true"), true), "explicit true forces warm-up ON in bypass");
    assert!(!warm_policy_for(Some("0"), true), "explicit 0 disables warm-up in bypass (zero-retention fast path)");
    assert!(!warm_policy_for(Some("0"), false), "explicit 0 forces warm-up OFF in library mode");
    assert!(!warm_policy_for(Some("off"), false), "explicit off forces warm-up OFF in library mode");
    assert!(!warm_policy_for(Some("false"), false), "explicit false forces warm-up OFF in library mode");

    assert_eq!(warm_drain_threshold(None, None), None);
    assert_eq!(warm_drain_threshold(None, Some("")), None);
    assert_eq!(warm_drain_threshold(None, Some("120")), Some(120));
    assert_eq!(warm_drain_threshold(None, Some("0")), None);
    assert_eq!(warm_drain_threshold(None, Some("off")), None);
    assert_eq!(warm_drain_threshold(None, Some("never")), None);
    assert_eq!(warm_drain_threshold(Some("1"), Some("120")), None);
    assert_eq!(warm_drain_threshold(Some("true"), None), None);
}

/// When `ID3D12PipelineLibrary1` is bypassed (e.g. AMD driver-managed shader cache):
/// 1. With `VICTORY_PIPELINE_WARMUP=0` (`warm_active() == false`), pipelines are created directly
///    in parallel without acquiring `ONE_AT_A_TIME`, with ZERO `WARM` / `MAP` / `programs/*.bin` /
///    `roots/*.bin` retention, while `bound.tsv` still flushes normally.
/// 2. With default warm-up (`warm_active() == true`), `warm-bound.tsv` streams via `write_warm_tsv`,
///    `warm_up` populates `MAP`, and `drain_unclaimed_warm` deterministically reclaims unclaimed
///    PSOs once presents pass the drain threshold (`2400`).
#[test]
fn driver_cache_bypass_runs_parallel_without_library_lock() {
    let _guard = PIPELIB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _b = BOUND_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    let d = std::env::temp_dir().join(format!("pipelib-bypass-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    *TEST_DIR.lock().unwrap() = Some(d.clone());
    *TEST_WARM_OVERRIDE.lock().unwrap() = Some(false);
    *LIB.lock().unwrap() = None;
    *MAP.lock().unwrap() = None;
    *WARM.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    *BOUND.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    WARM_MAP_LIVE.store(0, Relaxed);
    WARM_ROWS_LIVE.store(0, Relaxed);
    WARMUP_DONE.store(false, Relaxed);
    WARM_MAP_DRAINED_ONCE.store(false, Relaxed);
    PENDING.lock().unwrap().clear();

    let dev = warp();
    let h = header(&dev);
    let warp_vendor = u32::from_le_bytes(h[8..12].try_into().unwrap());
    assert!(!bypass_library_for(None, warp_vendor, true), "WARP must keep using ID3D12PipelineLibrary1 by default");

    // Part 1: AMD driver-managed cache bypass mode with warm-up OFF (VICTORY_PIPELINE_WARMUP=0).
    LIB_BYPASSED.store(true, Relaxed);
    assert!(!warm_active(), "explicit warm-up OFF selects zero-retention fast path");
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut rs_blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None) }.unwrap();
    let rs_blob = rs_blob.unwrap();
    let rs_bytes = unsafe { std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize()) }.to_vec();
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &rs_bytes) }.unwrap();
    root_made(root.as_raw() as usize, &rs_bytes);
    let cs = std::sync::Arc::new(compile("[numthreads(1,1,1)] void main() {}", windows::core::s!("cs_5_1")));
    let kb = game_compute_key(&cs, 42);
    bound_now(kb);

    // Hold ONE_AT_A_TIME on this thread while 4 worker threads create pipelines through pipelib
    // under a bounded timeout: fails cleanly instead of hanging if a regression acquires the lock.
    {
        let _hold_one = ONE_AT_A_TIME.lock().unwrap();
        let (loaded0, skipped0) = (LOADED.get(), WARM_SKIPPED_BYPASS.get());
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..4 {
            let (dev_c, root_c, cs_c, tx_c) = (dev.clone(), root.clone(), cs.clone(), tx.clone());
            std::thread::spawn(move || {
                let cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root_c)),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs_c.as_ptr() as *const _, BytecodeLength: cs_c.len() },
                    ..Default::default()
                };
                let ok = compute(&cdesc, &cs_c, |desc| unsafe { dev_c.CreateComputePipelineState::<ID3D12PipelineState>(desc) }).is_ok();
                let _ = std::mem::ManuallyDrop::into_inner(cdesc.pRootSignature);
                let _ = tx_c.send(ok);
            });
        }
        for i in 0..4 {
            let ok = rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("worker {i} blocked on ONE_AT_A_TIME in bypass mode"));
            assert!(ok, "direct compute create must succeed while ONE_AT_A_TIME is held");
        }
        assert_eq!(LOADED.get(), loaded0, "bypass mode must not load from ID3D12PipelineLibrary1");
        assert_eq!(WARM_SKIPPED_BYPASS.get() - skipped0, 4, "all 4 creates must take the bypass fast path");
        assert!(PENDING.lock().unwrap().is_empty(), "bypass mode must not queue PENDING stores");
        flush();
    }

    assert!(WARM.lock().unwrap().as_ref().is_none_or(|w| w.rows.is_empty()), "warm-up OFF bypass holds zero WARM rows");
    assert!(MAP.lock().unwrap().as_ref().is_none_or(|m| m.is_empty()), "warm-up OFF bypass holds zero MAP PSOs");
    assert_eq!((WARM_MAP_LIVE.load(Relaxed), WARM_ROWS_LIVE.load(Relaxed)), (0, 0));
    assert!(!d.join(WARM_FILE).exists(), "warm-up OFF bypass must not write warm-bound.tsv");
    assert!(!d.join("programs").exists(), "warm-up OFF bypass must not duplicate programs/*.bin");
    assert!(!d.join("roots").exists(), "warm-up OFF bypass must not write roots/*.bin");
    assert!(!lib_file(&h).exists(), "library-*.bin must not be written when library is bypassed");
    assert!(d.join("bound.tsv").exists(), "bound.tsv must still flush in warm-up OFF bypass mode");

    // Part 2: Default warm-up ON in bypass mode + deterministic MAP drain at present 2400.
    *TEST_WARM_OVERRIDE.lock().unwrap() = None;
    assert!(warm_active());
    root_made(root.as_raw() as usize, &rs_bytes);
    let cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const _, BytecodeLength: cs.len() },
        ..Default::default()
    };
    assert!(compute(&cdesc, &cs, |desc| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(desc) }).is_ok());
    let _ = std::mem::ManuallyDrop::into_inner(cdesc.pRootSignature);
    flush();
    assert!(d.join(WARM_FILE).exists(), "default warm-up must stream warm-bound.tsv");

    *WARM.lock().unwrap() = None;
    *MAP.lock().unwrap() = None;
    WARM_MAP_LIVE.store(0, Relaxed);
    let rows = read_warm(&d.join(WARM_FILE));
    assert_eq!(rows.len(), 1);
    let (warmed, stale) = warm_up(&dev, rows.clone());
    assert_eq!((warmed, stale), (1, 0), "warm_up must rebuild compute row in bypass mode");
    assert_eq!(WARM_MAP_LIVE.load(Relaxed), 1, "warmed PSO counted in live gauge");
    assert!(WARMUP_DONE.load(Relaxed), "warm_up marks completion for drain gating");

    // Default (None) retains warmed PSOs across presents; an explicit opt-in threshold drains deterministically.
    let drained0 = WARM_MAP_DRAINED.get();
    drain_unclaimed_warm(10_000);
    assert_eq!(WARM_MAP_LIVE.load(Relaxed), 1, "default policy must retain warmed MAP PSOs");
    drain_unclaimed_warm_with(2399, Some(2400));
    assert_eq!(WARM_MAP_LIVE.load(Relaxed), 1, "below opt-in threshold MAP must not drain yet");
    drain_unclaimed_warm_with(2400, Some(2400));
    assert_eq!(WARM_MAP_LIVE.load(Relaxed), 0, "at opt-in threshold unclaimed MAP PSOs must drain");
    assert_eq!(WARM_MAP_DRAINED.get(), drained0 + 1, "drained PSO count recorded");
    assert!(take(rows[0].0).is_none(), "drained PSO is no longer retained in MAP");

    *TEST_WARM_OVERRIDE.lock().unwrap() = None;
    LIB_BYPASSED.store(false, Relaxed);
    *WARM.lock().unwrap() = None;
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    *BOUND.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    WARM_MAP_LIVE.store(0, Relaxed);
    WARM_ROWS_LIVE.store(0, Relaxed);
    WARMUP_DONE.store(false, Relaxed);
    WARM_MAP_DRAINED_ONCE.store(false, Relaxed);
    *TEST_DIR.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&d);
}

/// Hardware test on the real GPU (RX 9070 XT): verifies AMD `DRIVER_MANAGED_CACHE` triggers
/// `bypass_library`, `open()` leaves `LIB` empty, and 16 threads create pipelines in parallel
/// without acquiring `ONE_AT_A_TIME`.
#[test]
#[ignore]
fn card_driver_cache_bypass_and_parallel_creates() {
    let _guard = PIPELIB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter1 = f.EnumAdapters1(0).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let h = header(&dev);
    let vendor = u32::from_le_bytes(h[8..12].try_into().unwrap());
    let mut feat = D3D12_FEATURE_DATA_SHADER_CACHE::default();
    unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_CACHE,
            &mut feat as *mut _ as *mut _,
            std::mem::size_of_val(&feat) as u32,
        )
    }
    .unwrap();
    let driver_managed = feat.SupportFlags.0 & D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE.0 != 0;
    println!("[CARD] vendor={vendor:#06x} shader_cache_flags={:#x} driver_managed={driver_managed}", feat.SupportFlags.0);
    assert_eq!(vendor, 0x1002, "hardware test expects an AMD adapter");
    assert!(driver_managed, "AMD adapter must report D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE");
    assert!(bypass_library_for(None, vendor, driver_managed));
    if std::env::var_os("VICTORY_PIPELINE_LIBRARY").is_none() {
        let opened = open(&dev);
        assert!(opened.is_none(), "AMD driver-managed cache must bypass ID3D12PipelineLibrary1");
        assert!(LIB_BYPASSED.load(std::sync::atomic::Ordering::Relaxed));
    }

    let rs_desc = D3D12_ROOT_SIGNATURE_DESC::default();
    let mut rs_blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None) }.unwrap();
    let rs_blob = rs_blob.unwrap();
    let rs_bytes = unsafe { std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize()) };
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, rs_bytes) }.unwrap();
    let cs = std::sync::Arc::new(compile("[numthreads(64,1,1)] void main() {}", windows::core::s!("cs_5_1")));

    let _hold_one = ONE_AT_A_TIME.lock().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let t0 = std::time::Instant::now();
    for _ in 0..16 {
        let (dev_c, root_c, cs_c, tx_c) = (dev.clone(), root.clone(), cs.clone(), tx.clone());
        std::thread::spawn(move || {
            for _ in 0..4 {
                let cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root_c.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs_c.as_ptr() as *const _, BytecodeLength: cs_c.len() },
                    ..Default::default()
                };
                let _: ID3D12PipelineState = unsafe { dev_c.CreateComputePipelineState(&cdesc) }.unwrap();
                let _ = std::mem::ManuallyDrop::into_inner(cdesc.pRootSignature);
            }
            let _ = tx_c.send(());
        });
    }
    for i in 0..16 {
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("card worker {i} timed out while ONE_AT_A_TIME was held"));
    }
    println!("[CARD] 16-thread 64x parallel CreateComputePipelineState (ONE_AT_A_TIME held): {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn warm_marker_clears_stale_warm_list_on_shader_cache_change() {
    let d = std::env::temp_dir().join(format!("pipelib-warm-marker-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let warm = d.join(WARM_FILE);
    std::fs::write(&warm, "key\tkind\tfirst_present\tasked\troot\tstages\tlayout\tstream\n").unwrap();

    // Existing warm-bound.tsv with no marker file is cleared once and stamped.
    assert!(sync_warm_marker(&d, "engine\tsource=aaa\trdna=0"));
    assert!(!warm.exists());

    // Refilled warm-bound.tsv on the same marker is preserved.
    std::fs::write(&warm, "key\tkind\tfirst_present\tasked\troot\tstages\tlayout\tstream\n").unwrap();
    assert!(!sync_warm_marker(&d, "engine\tsource=aaa\trdna=0"));
    assert!(warm.exists());

    // Switching/rebuilding the shader cache clears the stale warm-bound.tsv again.
    assert!(sync_warm_marker(&d, "engine\tsource=bbb\trdna=15"));
    assert!(!warm.exists());
    assert_eq!(std::fs::read_to_string(d.join(WARM_MARKER_FILE)).unwrap().trim(), "engine\tsource=bbb\trdna=15");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn scoped_pipeline_dir_isolates_per_shader_cache_marker() {
    let s_empty = cache_scope("");
    assert_eq!(s_empty, "amd-unmarked");
    let m1 = "engine=container\truntime=native-runtime-amd\txlate=2\tsource=aaa\tslot_remap=1";
    let m2 = "engine=container\truntime=native-runtime-amd\txlate=2\tsource=bbb\tslot_remap=1";
    let s1 = cache_scope(m1);
    let s2 = cache_scope(m2);
    assert!(s1.starts_with("amd-") && s1.len() == 20);
    assert_eq!(s1, cache_scope(&format!("{m1}\r\n")));
    assert_ne!(s1, s2);

    let root = std::env::temp_dir().join(format!("pipelib-scope-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let cache = root.join("cache");
    let eng = root.join("engine-cache");
    std::fs::create_dir_all(eng.join("shader")).unwrap();
    std::fs::write(eng.join("shader\\index.tsv"), format!("{m1}\n")).unwrap();
    let d1 = scoped_dir(&cache, &eng, true);
    assert_eq!(d1, cache.join("pipelines").join(&s1));
    assert_ne!(d1, cache.join("pipelines"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn repeat_keys_stay_in_warm_map_and_sort_orders_by_first_present() {
    let _guard = PIPELIB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("pipelib-repeat-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    *TEST_DIR.lock().unwrap() = Some(d.clone());
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *WARM.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    *LIB.lock().unwrap() = None;

    let dev = warp();
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let blob = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }.to_vec();
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &blob) }.unwrap();
    root_made(root.as_raw() as usize, &blob);
    let vs = compile("float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1); }", windows::core::s!("vs_5_1"));
    let ps_rep = compile("float4 main() : SV_Target { return float4(1, 0, 0, 1); }", windows::core::s!("ps_5_1"));
    let ps_once = compile("float4 main() : SV_Target { return float4(0, 1, 0, 1); }", windows::core::s!("ps_5_1"));
    let pos = CString::new("POSITION").unwrap();
    let el = element(&pos);
    let dev2: ID3D12Device2 = dev.cast().unwrap();
    let mut s_rep = stream(&root, &vs, &ps_rep, &el, 1);
    let mut s_once = stream(&root, &vs, &ps_once, &el, 1);
    let k_rep = graphics_key(&s_rep).unwrap().0;
    let k_once = graphics_key(&s_once).unwrap().0;

    // Ask k_rep twice (prev_asked = 2) and k_once once (prev_asked = 1), then flush.
    let _ = graphics(&mut s_rep.clone(), |d| unsafe { dev2.CreatePipelineState(d) }).unwrap();
    let _ = graphics(&mut s_rep.clone(), |d| unsafe { dev2.CreatePipelineState(d) }).unwrap();
    let _ = graphics(&mut s_once.clone(), |d| unsafe { dev2.CreatePipelineState(d) }).unwrap();
    // Stamp distinct first_present values in WARM before flushing to test sort order.
    if let Some(w) = WARM.lock().unwrap().as_mut() {
        w.rows.get_mut(&k_rep).unwrap().1 = 250;
        w.rows.get_mut(&k_once).unwrap().1 = 10;
        w.dirty = true;
    }
    flush();

    // Simulate next run with LIB bypassed (AMD driver-managed cache mode): read_warm_entries,
    // sort by first_present, seed_entries, warm_up.
    LIB_BYPASSED.store(true, std::sync::atomic::Ordering::Relaxed);
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *WARM.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    let mut entries = read_warm_entries(&d.join(WARM_FILE));
    assert_eq!(entries.len(), 2);
    sort_warm_entries(&mut entries);
    assert_eq!(entries[0].key, k_once, "earlier first_present (10) warms before later (250)");
    assert_eq!(entries[1].key, k_rep);
    assert_eq!(entries[1].prev_asked, 2);
    seed_entries(&entries);
    assert!(is_repeat_key(k_rep), "prev_asked > 1 registered in REPEAT_KEYS");
    assert!(!is_repeat_key(k_once), "prev_asked == 1 is single-use");
    let rows: Vec<(u128, Row)> = entries.into_iter().map(|e| (e.key, e.row)).collect();
    assert_eq!(warm_up(&dev, rows), (2, 0));
    root_made(root.as_raw() as usize, &blob);

    // Repeat key hits MAP twice with 0 CreatePipelineState calls and stays retained in MAP.
    let rep_hits0 = REPEAT_MAP_HITS.get();
    let _ = graphics(&mut s_rep.clone(), |_| panic!("first repeat ask must hit MAP")).unwrap();
    let _ = graphics(&mut s_rep, |_| panic!("second repeat ask must hit MAP without compiling")).unwrap();
    assert_eq!(REPEAT_MAP_HITS.get(), rep_hits0 + 2);
    assert!(MAP.lock().unwrap().as_ref().unwrap().contains_key(&k_rep));

    // Single-use key hits MAP once and is removed to bound memory.
    let _ = graphics(&mut s_once, |_| panic!("single-use ask must hit MAP")).unwrap();
    assert!(!MAP.lock().unwrap().as_ref().unwrap().contains_key(&k_once));

    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *WARM.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    *TEST_DIR.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn speculative_fade_defers_warm_persistence_until_recorded() {
    let _guard = PIPELIB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    LIB_BYPASSED.store(false, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("pipelib-fade-defer-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    *TEST_DIR.lock().unwrap() = Some(d.clone());
    *MAP.lock().unwrap() = None;
    *REPEAT_KEYS.lock().unwrap() = None;
    *WARM.lock().unwrap() = None;
    *ROOTS.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    *LIB.lock().unwrap() = None;

    let dev = warp();
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    let blob = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }.to_vec();
    let root: ID3D12RootSignature = unsafe { dev.CreateRootSignature(0, &blob) }.unwrap();
    root_made(root.as_raw() as usize, &blob);
    let vs = compile("float4 main(float3 p : POSITION) : SV_Position { return float4(p, 1); }", windows::core::s!("vs_5_1"));
    let ps = compile("float4 main() : SV_Target { return float4(0.2, 0.3, 0.4, 1); }", windows::core::s!("ps_5_1"));
    let pos = CString::new("POSITION").unwrap();
    let el = element(&pos);
    let dev2: ID3D12Device2 = dev.cast().unwrap();
    let mut s = stream(&root, &vs, &ps, &el, 1);
    let k = graphics_key(&s).unwrap().0;

    // Speculative background fade compile must NOT insert row into WARM.
    let (res, deferred) = with_speculative_fade(|| graphics(&mut s, |d| unsafe { dev2.CreatePipelineState(d) }));
    assert!(res.is_ok());
    let deferred = deferred.expect("captured deferred warm entry");
    assert!(WARM.lock().unwrap().as_ref().is_none_or(|w| !w.rows.contains_key(&k)), "unused speculative fade excluded from WARM");

    // Once a real faded draw binds it, record_deferred_warm persists it into WARM.
    record_deferred_warm(deferred, &[(0x18, &vs), (0x30, &ps)]);
    assert!(WARM.lock().unwrap().as_ref().is_some_and(|w| w.rows.contains_key(&k)), "used fade persisted into WARM");

    *WARM.lock().unwrap() = None;
    *PROGRAMS_KEPT.lock().unwrap() = None;
    *TEST_DIR.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&d);
}
