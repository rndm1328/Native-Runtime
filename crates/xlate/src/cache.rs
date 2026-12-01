//! The engine cache's files for one container: what `xlate build` writes for it into
//! `<cache>\shader`, and what the game's process makes for a container the cache lacks
//! ([`cache_files`], lane C's gfx workers), so both write the same bytes.

use crate::emit::HostShader;
use crate::emit::validator::Validator;
use crate::HwStage;

/// Lower-case hex.
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The `.bind` text of a translated program: everything the host binds for it (the HostShader
/// contract, `emit/mod.rs`).
pub fn bind(h: &HostShader, dxil: &[u8]) -> String {
    use crate::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
    let t = char::from(9);
    let line = |f: Vec<String>| f.join(&t.to_string()) + "\n";
    let mut s = line(vec!["xlate".into(), crate::TRANSLATOR_VERSION.to_string(), env!("VICTORY_SHADER_SOURCE_HASH").into()]);
    s += &line(vec!["stage".into(), format!("{:?}", h.stage)]);
    s += &line(vec!["spaces".into(), USER_DATA_SPACE.to_string(), ROOT_CBV_SPACE.to_string(), SAMPLER_SPACE.to_string()]);
    s += &line(vec!["user_dwords".into(), h.user_data_dwords().to_string()]);
    for u in &h.user_data {
        s += &line(vec!["user".into(), u.index.to_string(), u.slot.to_string(), format!("{:?}", u.root), u.dword.to_string()]);
    }
    for (n, x) in h.static_samplers.iter().enumerate() {
        s += &line(vec!["sampler".into(), n.to_string(), x.filter.to_string(), x.address[0].to_string(), x.address[1].to_string(), x.address[2].to_string(), x.mip_lod_bias.to_string(), x.max_anisotropy.to_string(), x.comparison.to_string(), x.border.to_string(), x.min_lod.to_string(), x.max_lod.to_string()]);
    }
    for i in &h.root_cbvs {
        s += &line(vec!["root_cbv".into(), i.to_string()]);
    }
    for i in &h.root_srvs {
        s += &line(vec!["root_srv".into(), i.to_string()]);
    }
    for i in &h.root_uavs {
        s += &line(vec!["root_uav".into(), i.to_string(), (h.written_root_uavs.contains(i) as u8).to_string()]);
    }
    // Lane H: title memory by address (`emit::SLOT_MEMORY`, scratch\port\TITLE-MEMORY.md): the
    // directory's root SRV, its 64 KiB pages and the read-only bit of an entry, the faults
    // buffer's root UAV and its dwords. The three `USER_MEMORY_BASE` dwords are `user` lines.
    if h.root_srvs.contains(&crate::emit::SLOT_MEMORY) {
        use crate::emit::{MEMORY_PAGES, MEMORY_READ_ONLY, RT_DWORDS, SLOT_FAULTS, SLOT_MEMORY};
        let v = [SLOT_MEMORY as u32, MEMORY_PAGES, 1 << 16, MEMORY_READ_ONLY, SLOT_FAULTS as u32, RT_DWORDS];
        s += &line(std::iter::once("memory".to_string()).chain(v.iter().map(u32::to_string)).collect());
    }
    for (p, d) in &h.written_table_uavs {
        s += &line(vec!["table_uav_write".into(), p.to_string(), d.to_string()]);
    }
    for v in &h.root_indexed_views {
        s += &line(vec!["root_view".into(), v.table_slot.to_string(), v.constant_slot.to_string(), v.constant_dword.to_string(), v.byte_offset.to_string(), v.shift.to_string()]);
    }
    if let Some([x, y, z]) = shader::container::chunk(dxil, b"PSV0").and_then(shader::sig::psv_numthreads).filter(|_| matches!(h.stage, HwStage::Cs | HwStage::Ms)) {
        s += &line(vec!["threads".into(), x.to_string(), y.to_string(), z.to_string()]);
    }
    s
}

/// What [`make`] made of one container.
pub struct Made {
    /// (path under `<cache>\shader`, bytes): `dxil\<key>.dxil` and `.bind`, and a pixel
    /// program's quad-mask form `dxil\<key>.qm.dxil` and `.qm.bind` where it has one, a vertex
    /// program's rectangle stage `rectgs\<gk>.dxil` where it has one.
    pub files: Vec<(String, Vec<u8>)>,
    /// A vertex program's rectangle stage: its key, or why there is none.
    pub rect: Option<Result<String, String>>,
    /// A pixel program's quad-mask form: made, or why not.
    pub quad: Option<Result<(), String>>,
    /// A compute program's thread-count form (`dxil\<key>.tc.dxil`, `.tc.bind`): made, or why not.
    pub tc: Option<Result<(), String>>,
}

/// The files of container `c` as `xlate build` makes them with the translator's present
/// settings, each program validated (and signed) by `v`; the refusal `misses.tsv` names
/// otherwise.
pub fn make(c: &[u8], v: &mut Result<Validator, String>) -> Result<Made, String> {
    let key = hex(c.get(4..20).ok_or("not a container")?);
    let validate = |v: &mut Result<Validator, String>, dxil: &mut Vec<u8>| -> Result<(), String> {
        v.as_mut().map_err(|e| e.clone())?.validate(dxil).map_err(|e| format!("validator: {}", e.lines().next().unwrap_or("")))
    };
    let translate = |f: &dyn Fn() -> Result<HostShader, crate::ShaderError>| match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f())) {
        Err(_) => Err("translator panic".to_string()),
        Ok(r) => r.map_err(|e| e.to_string()),
    };
    let mut h = translate(&|| crate::emit::translate(c))?;
    validate(v, &mut h.dxil)?;
    // (lane D, lane C's contract) what the program expects of each view and table it reads:
    // the `view` and `table` lines of every bind file of this container (`crate::census`).
    let contract = crate::census::contract(c).unwrap_or_default();
    let mut files = vec![(format!("dxil/{key}.dxil"), h.dxil.clone()), (format!("dxil/{key}.bind"), (bind(&h, &h.dxil) + &contract).into_bytes())];
    // Rectangle lists: the old crate's geometry program for this vertex program (emit::rect).
    let rect = matches!(h.stage, HwStage::Vs).then(|| {
        let mut g = crate::emit::rect_list_gs(&h.dxil, None).map_err(|e| e.to_string())?;
        validate(v, &mut g)?;
        let gk = hex(&g[4..20]);
        files.push((format!("rectgs/{gk}.dxil"), g));
        Ok(gk)
    });
    // A pixel program's quad-mask form (the title's screen-door fade).
    let quad = matches!(h.stage, HwStage::Ps).then(|| {
        let mut q = translate(&|| crate::emit::with_quad_mask(|| crate::emit::translate(c)))?;
        validate(v, &mut q.dxil)?;
        files.push((format!("dxil/{key}.qm.bind"), (bind(&q, &q.dxil) + &contract).into_bytes()));
        files.push((format!("dxil/{key}.qm.dxil"), q.dxil));
        Ok(())
    });
    // A compute program's thread-count form (a dispatch the title counts in threads, X-699).
    let tc = matches!(h.stage, HwStage::Cs).then(|| {
        let mut t = translate(&|| crate::emit::with_thread_count(|| crate::emit::translate(c)))?;
        validate(v, &mut t.dxil)?;
        files.push((format!("dxil/{key}.tc.bind"), (bind(&t, &t.dxil) + &contract).into_bytes()));
        files.push((format!("dxil/{key}.tc.dxil"), t.dxil));
        Ok(())
    });
    Ok(Made { files, rect, quad, tc })
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedMarker {
    max_wave: u32,
    view_limit: u32,
    raw_views: u32,
    rdna: u32,
    slot_remap: bool,
    port_cbv: bool,
    fp16_rtz: bool,
    e5: u8,
    rt_fast_miss: bool,
}

fn parse_marker(marker: &str) -> Result<ParsedMarker, String> {
    let field = |name: &str| marker.split('\t').find_map(|f| f.strip_prefix(name)?.strip_prefix('='));
    if field("engine") != Some("container") {
        return Err(format!("not an engine cache's marker: {marker}"));
    }
    if field("runtime") != Some(crate::RUNTIME_ID) {
        return Err(format!(
            "incompatible shader cache from another Victory project (runtime={:?}, expected {}); rebuild a fresh cache with .\\scripts\\build-cache.ps1 -RtFastMiss",
            field("runtime"),
            crate::RUNTIME_ID
        ));
    }
    if field("xlate") != Some(&crate::TRANSLATOR_VERSION.to_string()) || field("source") != Some(env!("VICTORY_SHADER_SOURCE_HASH")) {
        return Err(format!("the cache was made by another translator ({marker}); this one is xlate={} source={}", crate::TRANSLATOR_VERSION, env!("VICTORY_SHADER_SOURCE_HASH")));
    }
    // (switches set here and not in the marker, or the other way: the translations would differ)
    let (made, here) = (field("switches").unwrap_or(""), set_switches());
    if made != here {
        return Err(format!("the cache was made with switches [{made}], this process has [{here}]"));
    }
    let num = |name: &str| -> Result<u32, String> { field(name).and_then(|v| v.parse().ok()).ok_or(format!("the marker has no {name}: {marker}")) };
    Ok(ParsedMarker {
        max_wave: num("max_wave")?,
        view_limit: num("view_limit")?,
        raw_views: num("raw_views")?,
        rdna: num("rdna")?,
        slot_remap: num("slot_remap")? != 0,
        port_cbv: num("port_cbv")? != 0,
        fp16_rtz: field("fp16_rtz").is_some_and(|v| v != "0"),
        e5: field("e5").and_then(|v| v.parse().ok()).unwrap_or(0),
        rt_fast_miss: field("rt_fast_miss").is_some_and(|v| v != "0"),
    })
}

/// The translator's settings a cache's marker (its `index.tsv` first line) names, applied to
/// every translation from now on: `max_wave`, `view_limit`, `raw_views`, `rdna`, `slot_remap`,
/// `port_cbv`, `fp16_rtz`, `e5`, and `rt_fast_miss` (off where a marker has none). Refused where the marker is no engine cache's, or one another translator made
/// (`xlate` version or source): its files and these would not agree.
pub fn apply_marker(marker: &str) -> Result<(), String> {
    let p = parse_marker(marker)?;
    crate::emit::set_host_max_wave(p.max_wave);
    crate::emit::set_view_heap_limit(p.view_limit);
    crate::emit::set_raw_views(p.raw_views);
    crate::emit::set_host_rdna(p.rdna != 0);
    crate::emit::set_slot_remap(p.slot_remap);
    crate::emit::set_constants_raw(p.port_cbv);
    crate::emit::set_fp16_rtz(p.fp16_rtz);
    crate::emit::set_e5_export(p.e5);
    crate::emit::set_rt_fast_miss(p.rt_fast_miss);
    // (`rdna` is the float mode's bits: a host that is not RDNA has 0)
    if crate::emit::host_settings() != [p.max_wave, p.view_limit, p.raw_views, p.rdna] {
        return Err(format!("the translator does not take the marker's settings: {marker}"));
    }
    Ok(())
}

/// Switches the translator's source names that never change a translation (the test host's
/// device, the card lock, the compilers' and validator's paths, the build's own facts), and those
/// [`marker`] carries as fields of their own.
const NOT_TRANSLATION: &[&str] = &[
    "VICTORY_D3D12_DEBUG",
    "VICTORY_D3D12_ADAPTER",
    "VICTORY_CARD",
    "VICTORY_CARD_HELD",
    "VICTORY_WARP",
    "VICTORY_DXC",
    "VICTORY_DXIL",
    "VICTORY_PC_DXC",
    "VICTORY_CONSOLE_DXC",
    "VICTORY_TEST_NEED_DEVICE",
    "VICTORY_TEST_HOST_WAVE",
    "VICTORY_SHADER_SOURCE_HASH",
    "VICTORY_SHADER_SWITCHES",
    "VICTORY_SLOT_REMAP",
    "VICTORY_PORT_CBV",
    "VICTORY_FP16_RTZ",
    "VICTORY_E5_EXPORT",
    "VICTORY_RT_FAST_MISS",
];

/// Every other `VICTORY_*` switch the translator reads that is set in this process, as
/// `NAME=value` joined by commas (the marker's `switches`): ones a cache's translations were
/// made under, which a process must have alike for its own to be the cache's.
pub fn set_switches() -> String {
    env!("VICTORY_SHADER_SWITCHES")
        .split(',')
        .filter(|n| !n.is_empty() && !NOT_TRANSLATION.contains(n))
        .filter_map(|n| Some(format!("{n}={}", std::env::var(n).ok()?.trim().replace([',', '\t', '\n'], " "))))
        .collect::<Vec<_>>()
        .join(",")
}

/// The marker (a cache's `index.tsv` first line) of the translator's present settings: what
/// [`apply_marker`] takes back. Every setting that changes a translation is in it: the host
/// facts and switches as fields, every other switch set as `switches`.
pub fn marker() -> String {
    use crate::emit as e;
    let [wave, limit, raw, rdna] = e::host_settings();
    let t = char::from(9);
    format!(
        "engine=container{t}runtime={}{t}xlate={}{t}source={}{t}max_wave={wave}{t}view_limit={limit}{t}raw_views={raw}{t}rdna={rdna}{t}slot_remap={}{t}port_cbv={}{t}fp16_rtz={}{t}e5={}{t}rt_fast_miss={}{t}switches={}",
        crate::RUNTIME_ID,
        crate::TRANSLATOR_VERSION,
        env!("VICTORY_SHADER_SOURCE_HASH"),
        e::slot_remap() as u8,
        e::constants_raw() as u8,
        e::fp16_rtz() as u8,
        e::e5_export(),
        e::rt_fast_miss() as u8,
        set_switches()
    )
}

thread_local! {
    static VALIDATOR: std::cell::RefCell<Option<Result<Validator, String>>> = const { std::cell::RefCell::new(None) };
}

/// For a container the cache lacks (the game's process, gfx's pipeline workers): the files
/// `xlate build` writes for it into `<cache>\shader`, as (relative path, bytes), made with the
/// settings of `marker` (the cache's `index.tsv` first line, [`apply_marker`]). With them, lines
/// to append to the cache's lists: `index.tsv` (its row, source `game`), `rectgs.tsv` (a vertex
/// program's rectangle stage), `quadmask.tsv` (a pixel program's quad-mask form) and
/// `threadcount.tsv` (a compute program's thread-count form). `Err`: the
/// refusal `misses.tsv` would name. Not made here: a mesh program's per-pixel-program forms
/// (`meshpairs`, which need the store's records).
pub fn cache_files(container: &[u8], marker: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
    apply_marker(marker)?;
    let made = VALIDATOR.with_borrow_mut(|v| {
        let v = v.get_or_insert_with(|| Validator::load(Validator::default_path().as_deref()));
        make(container, v)
    })?;
    let t = char::from(9);
    let key = hex(&container[4..20]);
    let kind = shader::container::kind(container).map_or("?".to_string(), |x| x.0.to_string());
    let layout = shader::container::hash(container).map_or("-".to_string(), |h| hex(&h));
    let mut files = made.files;
    files.push(("index.tsv".into(), format!("{key}{t}{layout}{t}{}{t}{kind}{t}{t}game{t}ok\n", stage_number(&kind)).into_bytes()));
    if let Some(Ok(gk)) = &made.rect {
        files.push(("rectgs.tsv".into(), format!("{key}{t}{gk}\n").into_bytes()));
    }
    for (list, form) in [("quadmask.tsv", &made.quad), ("threadcount.tsv", &made.tc)] {
        if let Some(q) = form {
            let r = q.as_ref().map_or_else(|w| w.replace(['\t', '\n'], " "), |()| "ok".into());
            files.push((list.into(), format!("{key}{t}{r}\n").into_bytes()));
        }
    }
    Ok(files)
}

/// The stage column of `index.tsv` (the native census numbers; geometry 3).
pub fn stage_number(kind: &str) -> &'static str {
    match kind {
        "ps" => "0",
        "vs" => "1",
        "ms" => "2",
        "gs" => "3",
        "cs" => "7",
        _ => "-",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_carries_rt_fast_miss_without_switches_mismatch() {
        assert!(NOT_TRANSLATION.contains(&"VICTORY_DXC"));
        assert!(NOT_TRANSLATION.contains(&"VICTORY_RT_FAST_MISS"));
        let base = marker();
        assert!(base.contains("\trt_fast_miss="));
        let parsed = parse_marker(&base).expect("current marker parses");
        assert_eq!(parsed.rt_fast_miss, crate::emit::rt_fast_miss());
        let toggled = base.replace("\trt_fast_miss=0\t", "\trt_fast_miss=1\t");
        let parsed_on = parse_marker(&toggled).expect("marker with rt_fast_miss=1 parses even without env var");
        assert!(parsed_on.rt_fast_miss);
        // Older markers without rt_fast_miss default to false (still must match this fork's runtime).
        let legacy = base.replace("\trt_fast_miss=0", "").replace("\trt_fast_miss=1", "");
        assert!(!parse_marker(&legacy).expect("marker without rt_fast_miss parses").rt_fast_miss);
    }

    #[test]
    fn parse_marker_rejects_legacy_or_foreign_victory_runtime() {
        let base = marker();
        assert!(base.contains(&format!("\truntime={}\t", crate::RUNTIME_ID)));
        let no_runtime = base.replace(&format!("\truntime={}", crate::RUNTIME_ID), "");
        assert!(parse_marker(&no_runtime).is_err(), "legacy cache without runtime stamp must be rejected");
        let other_runtime = base.replace(&format!("runtime={}", crate::RUNTIME_ID), "runtime=legacy-victory");
        assert!(parse_marker(&other_runtime).is_err(), "foreign runtime cache must be rejected");
    }

    #[test]
    fn independent_perf_switches_are_cache_keyed() {
        let all: Vec<&str> = env!("VICTORY_SHADER_SWITCHES").split(',').collect();
        for sw in ["VICTORY_F16_NATIVE", "VICTORY_OPT_HANDLES", "VICTORY_OPT_PURE_CBV"] {
            assert!(all.contains(&sw), "{sw} missing from VICTORY_SHADER_SWITCHES");
            assert!(!NOT_TRANSLATION.contains(&sw), "{sw} must not be excluded from cache marker switches");
        }
    }
}
