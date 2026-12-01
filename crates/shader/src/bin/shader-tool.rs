//! shader-tool: offline steps of the converter.
//!   shader-tool extract        pack -> program containers under cache_dir()\shader
//!   shader-tool census <out>   the gate 0 census of those containers: markdown, and a .tsv beside it
//!   shader-tool lift <out>     lift every container, compile with DXC on all threads, report
//!   shader-tool dis <key>      one container: stage, instructions (offset, words, name), layout bytes
//!   shader-tool show <key or name> [out]  one program to read and change: name, parameters, HLSL or listing

use shader::pack::{Exe, Pack, Sites};
use shader::store::{self, Store};
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(|s| s.as_str()) {
        Some("extract") => extract(),
        Some("census") if args.len() == 3 => census(&args[2]),
        Some("dis") if args.len() == 3 => dis(&args[2]),
        Some("lift") if args.len() == 3 => lift(&args[2]),
        Some("ps-inputs") if args.len() == 3 => ps_inputs(&args[2]),
        Some("fssm") if args.len() == 3 => fssm(&args[2]),
        Some("link") if args.len() == 3 => link(&args[2]),
        Some("containers") if args.len() == 3 => containers(&args[2]),
        Some("ps-attrs") if args.len() == 3 => ps_attrs(&args[2]),
        Some("sgpr-inputs") => sgpr_inputs(),
        Some("structure") if args.len() >= 3 => structure(&args[2..]),
        Some("show") if args.len() >= 3 => shader::show::run(&args[2..]),
        Some("fssm-dump") if args.len() >= 3 => fssm_dump(&args[2..]),
        Some("fssm-check") => fssm_check(),
        Some("rectgs") => rectgs(),
        // pick <layout> <container hash>...: the keys pipeline_keys gives the containers (from
        // the cache's containers folder) for an input layout "slot,offset,dxgi;..."
        Some("pick") if args.len() >= 4 => {
            let dir = host::paths::cache_dir().join("shader").join("containers");
            let layout: Vec<(u32, u32, u32)> = args[2].split(';').filter_map(|e| {
                let v: Vec<u32> = e.split(',').filter_map(|x| x.parse().ok()).collect();
                (v.len() == 3).then(|| (v[0], v[1], v[2]))
            }).collect();
            let cs: Vec<Vec<u8>> = args[3..].iter().map(|h| std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap_or_default()).collect();
            let refs: Vec<&[u8]> = cs.iter().map(|c| c.as_slice()).collect();
            for (h, k) in args[3..].iter().zip(shader::cache::pipeline_keys(&refs, &layout)) {
                println!("{h} -> {k:?} (candidates {:?})", shader::cache::keys_for(&cs[args[3..].iter().position(|x| x == h).unwrap()]));
            }
            Ok(())
        }
        _ => Err("usage: shader-tool extract | containers <out.md> | census <out.md> | dis <key> | lift <out.md> | ps-inputs <out.md>".into()),
    };
    if let Err(e) = r {
        host::log!("shader-tool: {e}");
        std::process::exit(1);
    }
}

fn extract() -> Result<(), String> {
    let popup = host::progress::Popup::open("Please wait — preparing shaders", "Opening shaders.rpf...");
    let game = host::paths::game_dir();
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let exe = Exe::load(&host::paths::exe())?;
    let mut pack = Pack::open(&game.join("shaders.rpf"), &exe, &sites)?;
    host::log!("shaders.rpf: {} entries", pack.entries.len());
    let out = host::paths::cache_dir().join("shader");
    let progs = shader::programs_dir();
    std::fs::create_dir_all(&progs).map_err(|e| e.to_string())?;
    let mut stored = None;
    let total_entries = pack.entries.len() as u64;
    for (i, e) in pack.entries.clone().iter().enumerate() {
        popup.update(
            "Please wait — preparing shaders",
            &format!("Extracting shaders.rpf entry {} / {}...", i + 1, total_entries),
            i as u64,
            total_entries,
        );
        host::log!("  entry {i}: offset {:#x} stored {} size {} chunks {} name {:x?}", e.offset, e.stored, e.size, e.chunks.len(), e.name);
        let data = pack.read(e)?;
        let file = out.join(format!("entry{i}.bin"));
        std::fs::write(&file, &data).map_err(|x| format!("{}: {x}", file.display()))?;
        if data.get(..4).map(|m| u32::from_le_bytes(m.try_into().unwrap()) as u64) == Some(sites.get("store_magic")?) {
            stored = Some(data);
        }
    }
    popup.update("Please wait — preparing shaders", "Indexing shader store programs...", 0, 0);
    let data = stored.ok_or("no entry is the program store")?;
    let s = Store::parse(&data, sites.get("store_magic")? as u32)?;
    host::log!("store: {} graphics records, {} compute records, {} blobs, {} code blobs", s.graphics.len(), s.compute.len(), s.blob_count(), s.code_count());
    let list = store::programs(&s)?;
    let mut index = String::from("key\tcode\tstage\tcode_bytes\tlayout_bytes\tuses\tlayout_hash\trecords\n");
    let mut keys = std::collections::HashSet::new();
    let mut by_stage = [0usize; 8];
    let mut no_hash = 0;
    let total_progs = list.len() as u64;
    for (i, (p, records)) in list.iter().enumerate() {
        if i % 512 == 0 {
            popup.update(
                "Please wait — preparing shaders",
                &format!("Writing extracted shader programs: {} / {}", i, total_progs),
                i as u64,
                total_progs,
            );
        }
        let k = p.key();
        by_stage[p.stage as usize] += 1;
        // The game's record hashes (the u64 each record starts with) and the layout's hash.
        let lh = store::layout_hash(&p.layout).map(|h| h.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_else(|| {
            no_hash += 1;
            "-".into()
        });
        let recs: Vec<String> = records.iter().map(|r| format!("{r:016x}")).collect();
        writeln!(index, "{k:016x}\t{i}\t{}\t{}\t{}\t{}\t{lh}\t{}", p.stage, p.code.len(), p.layout.len(), records.len(), recs.join(",")).unwrap();
        if keys.insert(k) {
            let f = progs.join(format!("{k:016x}.prog"));
            std::fs::write(&f, p.to_bytes()).map_err(|x| format!("{}: {x}", f.display()))?;
        }
    }
    std::fs::write(out.join("index.tsv"), index).map_err(|e| e.to_string())?;
    host::log!("programs: {} code blobs, {} distinct containers written to {}", list.len(), keys.len(), progs.display());
    host::log!("by stage slot 0..6 and compute: {by_stage:?}");
    host::log!("layouts without a 0x43 hash record: {no_hash}");
    Ok(())
}

/// For working out what the user registers hold: per program, the scalar registers it reads
/// before writing, beside its decoded root signature and its layout blob (hex). Writes
/// cache\shader\sgpr-inputs.tsv.
fn sgpr_inputs() -> Result<(), String> {
    let cache = host::paths::cache_dir().join("shader");
    let mut rs = std::collections::HashMap::new();
    for l in std::fs::read_to_string(cache.join("rootsigs.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.splitn(3, '\t').collect();
        rs.insert((f[0].to_string(), f[1].to_string()), f[2].to_string());
    }
    let mut by_key: std::collections::HashMap<String, Vec<String>> = Default::default();
    for l in std::fs::read_to_string(cache.join("containers.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        for k in f[5].split(',').filter(|k| !k.is_empty()) {
            let r = rs.get(&(f[0].to_string(), f[1].to_string())).cloned().unwrap_or_default();
            let v = by_key.entry(k.to_string()).or_default();
            if !v.contains(&r) {
                v.push(r);
            }
        }
    }
    let mut o = String::from("key\tstage\tinputs\tinput_loads\trootsigs\tlayout\n");
    for (key, p) in load_programs()? {
        let code = shader::isa::decode(&p.code).map_err(|e| format!("{e:?}"))?;
        let ins: Vec<String> = shader::sin::inputs(&code).iter().map(|r| if *r == 124 { "m0".into() } else { format!("s{r}") }).collect();
        let lay: String = p.layout.iter().map(|b| format!("{b:02x}")).collect();
        let r = by_key.get(&key).map(|v| v.join(" | ")).unwrap_or_default();
        let lds: Vec<String> = shader::sin::input_loads(&code).iter().map(|(b, off, n, buf)| if *off == u32::MAX { format!("{}s{b}+IDXx{n}", if *buf { "B" } else { "" }) } else { format!("{}s{b}+{off:#x}x{n}", if *buf { "B" } else { "" }) }).collect();
        writeln!(o, "{key}\t{}\t{}\t{}\t{r}\t{lay}", p.stage, ins.join(","), lds.join(",")).unwrap();
    }
    std::fs::write(cache.join("sgpr-inputs.tsv"), o).map_err(|e| e.to_string())?;
    host::log!("sgpr-inputs.tsv written");
    // Coverage of the layout model: loads from a user table register that a binding names.
    let (mut loads, mut named, mut size_ok) = ([0u64; 3], [0u64; 3], [0u64; 3]);
    for (_, p) in load_programs()? {
        let Some(base) = shader::layout::table_base(p.stage) else { continue };
        let code = shader::isa::decode(&p.code).map_err(|e| format!("{e:?}"))?;
        let lay = shader::layout::parse(&p.layout);
        let st = p.stage as usize;
        for (b, off, n, buf) in shader::sin::input_loads(&code) {
            if buf || off == u32::MAX || b < base || b >= base + 4 {
                continue;
            }
            loads[st] += 1;
            if let Some(x) = lay.bindings.iter().find(|x| base + x.table == b && 4 * x.dword == off) {
                named[st] += 1;
                size_ok[st] += (x.dwords == n) as u64;
            }
        }
    }
    host::log!("table loads by stage (pixel, vertex, ngg): {loads:?}; named by a binding: {named:?}; with the binding's size: {size_ok:?}");
    Ok(())
}

/// Test how a pixel program's interpolation attributes map to its container's input
/// signature: every (attribute, channel) a v_interp reads must lie in an input element when
/// attributes are numbered by the PSV packed row (hypothesis "row") or by the order of
/// non-system inputs (hypothesis "order"); flat inputs must be read only by v_interp_mov.
fn ps_attrs(out: &str) -> Result<(), String> {
    use shader::{container, isa::Enc, sig};
    let cache = host::paths::cache_dir().join("shader");
    let index = std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?;
    let (mut n, mut no_container, mut no_psv) = (0u64, 0u64, 0u64);
    let (mut row_ok, mut order_ok, mut flat_ok, mut uses_interp, mut flat_only_ok) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut alpha_ok, mut flat_last_ok) = (0u64, 0u64);
    let mut modes = std::collections::BTreeMap::<u32, u64>::new();
    let mut bad = Vec::new();
    for l in index.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] != "0" {
            continue;
        }
        n += 1;
        let Ok(d) = std::fs::read(cache.join("containers").join(format!("{}.dxbc", f[6]))) else {
            no_container += 1;
            continue;
        };
        let Some(psv) = container::chunk(&d, b"PSV0").and_then(|c| sig::psv(c).ok()) else {
            no_psv += 1;
            continue;
        };
        let b = std::fs::read(shader::programs_dir().join(format!("{}.prog", f[0]))).map_err(|e| e.to_string())?;
        let code = shader::isa::decode(&store::Program::from_bytes(&b)?.code).map_err(|e| format!("{e:?}"))?;
        // (attribute, channel, is a mov)
        let mut used = std::collections::BTreeSet::new();
        for i in &code {
            match (i.enc, i.name()) {
                (Enc::Vintrp, _) => {
                    used.insert((i.f(15, 10), i.f(9, 8), i.op == 2));
                }
                (Enc::Vop3, Some(nm)) if nm.starts_with("v_interp_") => {
                    let s0 = i.f(40, 32);
                    used.insert((s0 & 0x3f, s0 >> 6 & 3, false));
                }
                _ => {}
            }
        }
        if used.is_empty() {
            continue;
        }
        uses_interp += 1;
        // Non-system inputs (semantic kind 0 = arbitrary), in signature order.
        let arb: Vec<&sig::Packed> = psv.inputs.iter().filter(|p| p.kind == 0).collect();
        for p in &arb {
            *modes.entry(p.interpolation).or_default() += 1;
        }
        let inside = |p: &sig::Packed, base: u32, a: u32, c: u32| a >= base && a < base + p.rows && c >= p.start_col && c < p.start_col + p.cols;
        let by_row = |a: u32, c: u32| arb.iter().find(|p| inside(p, p.start_row, a, c)).copied();
        // Packed: the rows the non-system inputs occupy, renumbered from 0 in row order.
        let rows: std::collections::BTreeSet<u32> = arb.iter().flat_map(|p| p.start_row..p.start_row + p.rows).collect();
        let rank = |r: u32| rows.iter().position(|&x| x == r).unwrap_or(0) as u32;
        let order_base: Vec<u32> = arb.iter().map(|p| rank(p.start_row)).collect();
        let by_order = |a: u32, c: u32| arb.iter().zip(&order_base).find(|(p, &b)| inside(p, b, a, c)).map(|x| *x.0);
        let r = used.iter().all(|&(a, c, _)| by_row(a, c).is_some());
        let o = used.iter().all(|&(a, c, _)| by_order(a, c).is_some());
        let fl = used.iter().all(|&(a, c, mov)| by_order(a, c).is_none_or(|p| (p.interpolation == 1) == mov));
        let flat_only = used.iter().all(|&(a, c, mov)| by_order(a, c).is_none_or(|p| p.interpolation != 1 || mov));
        row_ok += r as u64;
        // Orderings by semantic: packed rows renumbered in the order of each key.
        let fits = |key: &dyn Fn(&sig::Packed) -> (u32, String, u32)| {
            let mut by: Vec<&sig::Packed> = arb.clone();
            by.sort_by_key(|p| key(p));
            let mut seen: Vec<u32> = Vec::new();
            for p in &by { for r in p.start_row..p.start_row + p.rows { if !seen.contains(&r) { seen.push(r); } } }
            let at = |p: &sig::Packed| seen.iter().position(|&x| x == p.start_row).unwrap() as u32;
            used.iter().all(|&(a, c, _)| arb.iter().any(|p| inside(p, at(p), a, c)))
        };
        alpha_ok += fits(&|p| (0, p.name.clone(), p.indexes.first().copied().unwrap_or(0))) as u64;
        flat_last_ok += fits(&|p| ((p.interpolation == 1) as u32, p.name.clone(), p.indexes.first().copied().unwrap_or(0))) as u64;
        order_ok += o as u64;
        flat_ok += (o && fl) as u64;
        flat_only_ok += (o && flat_only) as u64;
        if !o && bad.len() < 15 {
            let ins: Vec<String> = arb.iter().map(|p| format!("{}{} row {} col {}+{} mode {}", p.name, p.indexes.first().copied().unwrap_or(0), p.start_row, p.start_col, p.cols, p.interpolation)).collect();
            bad.push(format!("{}: used {used:?}; inputs [{}]", f[0], ins.join("; ")));
        }
    }
    let mut o = format!("# Pixel interpolation attributes against the container signature (lane D)\n\nMade by `shader-tool ps-attrs`. Regenerate, do not edit.\n\n- pixel programs: {n}; without a container: {no_container}; container without a readable PSV0: {no_psv}\n- programs that interpolate: {uses_interp}\n- every used (attribute, channel) inside an input element, attributes numbered by PSV packed row: {row_ok}\n- the same, numbered by packed row among the rows of non-system inputs (shared rows count once): {order_ok}\n- numbered by packed row in (name, index) order: {alpha_ok}; in (flat last, name, index) order: {flat_last_ok}
- by order, and flat (constant) inputs read only by v_interp_mov, interpolated ones only by p1/p2: {flat_ok}
- by order, and flat inputs read only by v_interp_mov (interpolated inputs may also be read by mov): {flat_only_ok}\n\nInterpolation modes of non-system inputs (elements): {modes:?} (1 constant, 2 linear, 3 centroid, 4 noperspective, 5 noperspective centroid, 6 sample, 7 noperspective sample)\n\nFirst programs not fitting \"order\":\n\n");
    for b in &bad {
        writeln!(o, "- {b}").unwrap();
    }
    std::fs::write(out, o).map_err(|e| format!("{out}: {e}"))?;
    host::log!("ps-attrs written to {out}");
    Ok(())
}

/// The game's shader containers in the pack's SGD5 entries: inflate each, join it to programs
/// by HASH = layout hash, decode its root signature. Writes the containers (one per hash) and
/// containers.tsv / rootsigs.tsv under cache_dir()\shader, and a report.
fn containers(out: &str) -> Result<(), String> {
    use shader::{container, rootsig};
    let popup = host::progress::Popup::open("Please wait — preparing shaders", "Loading extracted shader archives...");
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let wrap = container::Wrap::from_sites(&sites)?;
    let tag = sites.get("priv_tag")? as u16;
    let sgd = sites.get("sgd_magic")? as u32;
    let cache = host::paths::cache_dir().join("shader");
    let dir = cache.join("containers");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // layout hash -> program keys
    let index = std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?;
    let mut by_hash: std::collections::HashMap<String, Vec<String>> = Default::default();
    for l in index.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() > 6 && f[6] != "-" {
            by_hash.entry(f[6].to_string()).or_default().push(f[0].to_string());
        }
    }
    let mut tsv = String::from("entry\toffset\tkind\tname\thash\tprogram_keys\trootsig\n");
    let mut rs_tsv = String::from("entry\toffset\trootsig\n");
    let (mut n, mut joined, mut named, mut bad) = (0u64, 0u64, 0u64, Vec::new());
    let mut kinds = std::collections::BTreeMap::<String, u64>::new();
    let (mut tables, mut consts, mut srvs, mut uavs, mut samplers) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut seen = std::collections::HashSet::new();
    let mut keys_with = std::collections::HashSet::new();
    // shaders.rpf entries 1 and 2 (wrapped), then the exe's own unwrapped containers.
    let mut sources: Vec<(String, Vec<u8>)> = Vec::new();
    for e in [1usize, 2] {
        let data = std::fs::read(cache.join(format!("entry{e}.bin"))).map_err(|x| x.to_string())?;
        if data.get(..4).map(|m| u32::from_le_bytes(m.try_into().unwrap())) != Some(sgd) {
            return Err(format!("entry {e} is not an SGD5 file"));
        }
        sources.push((e.to_string(), data));
    }
    sources.push(("exe".to_string(), std::fs::read(host::paths::exe()).map_err(|x| format!("exe: {x}"))?));
    let total_sources = sources.len() as u64;
    for (si, (e, data)) in sources.iter().enumerate() {
        popup.update(
            "Please wait — preparing shaders",
            &format!("Extracting raw shader containers from source {e} ({}/{total_sources})...", si + 1),
            si as u64,
            total_sources,
        );
        let found = if e == "exe" { container::scan_raw(data) } else { container::scan(data, &wrap) };
        let found_total = found.len() as u64;
        for (fi, (o, d)) in found.into_iter().enumerate() {
            if fi % 256 == 0 {
                popup.update(
                    "Please wait — preparing shaders",
                    &format!("Extracting raw containers ({e}): {fi} / {found_total}"),
                    fi as u64,
                    found_total,
                );
            }
            n += 1;
            let h = container::hash(&d).map(|h| h.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_else(|| "-".into());
            let k = container::kind(&d).map(|(k, a, b)| format!("{k} {a}.{b}")).unwrap_or_else(|| "?".into());
            *kinds.entry(k.clone()).or_default() += 1;
            let name = container::name_before(data, o).unwrap_or_default();
            named += !name.is_empty() as u64;
            let keys = by_hash.get(&h).cloned().unwrap_or_default();
            joined += !keys.is_empty() as u64;
            keys_with.extend(keys.iter().cloned());
            let rs = match container::chunk(&d, b"PRIV").ok_or("no PRIV chunk".to_string()).and_then(|p| rootsig::decode(p, tag)) {
                Ok(r) => {
                    for p in &r.params {
                        match p {
                            rootsig::Param::Table { .. } => tables += 1,
                            rootsig::Param::Constants { .. } => consts += 1,
                            rootsig::Param::Srv { .. } => srvs += 1,
                            rootsig::Param::Uav { .. } => uavs += 1,
                        }
                    }
                    samplers += r.samplers.len() as u64;
                    writeln!(rs_tsv, "{e}\t{o:#x}\t{}", r.canonical()).unwrap();
                    "ok".to_string()
                }
                Err(x) => {
                    bad.push(format!("entry {e} {o:#x}: {x}"));
                    x
                }
            };
            writeln!(tsv, "{e}\t{o:#x}\t{k}\t{name}\t{h}\t{}\t{rs}", keys.join(",")).unwrap();
            if h != "-" && seen.insert(h.clone()) {
                std::fs::write(dir.join(format!("{h}.dxbc")), &d).map_err(|x| x.to_string())?;
            }
        }
    }
    std::fs::write(cache.join("containers.tsv"), tsv).map_err(|e| e.to_string())?;
    std::fs::write(cache.join("rootsigs.tsv"), rs_tsv).map_err(|e| e.to_string())?;
    let programs = index.lines().count() - 1;
    let mut o = format!(
        "# Shader containers (lane D)\n\nMade by `shader-tool containers`. Regenerate, do not edit. Source: the SGD5 entries 1 and 2 of shaders.rpf (exe: X-280..X-287), then the unwrapped containers inside the exe (entry `exe`).\n\n- containers: {n} (distinct HASH values: {})\n- with a name record before them: {named}\n- joined to a program (HASH = layout hash): {joined}; programs with at least one container: {} of {programs}\n- root signatures decoded: {} (refused: {})\n- parameters: {tables} tables, {consts} root constants, {srvs} root SRVs, {uavs} root UAVs; {samplers} static samplers\n\nKinds (DXIL program version):\n\n| kind | containers |\n|---|---|\n",
        seen.len(),
        keys_with.len(),
        n - bad.len() as u64,
        bad.len()
    );
    for (k, c) in &kinds {
        writeln!(o, "| {k} | {c} |").unwrap();
    }
    if !bad.is_empty() {
        writeln!(o, "\nRefused root signatures:\n").unwrap();
        for b in bad.iter().take(20) {
            writeln!(o, "- {b}").unwrap();
        }
    }
    std::fs::write(out, o).map_err(|e| format!("{out}: {e}"))?;
    host::log!("containers: {n}, joined {joined}, report {out}");
    Ok(())
}

/// Test where a graphics record's first blob keeps SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR:
/// for every record with a pixel program, the vector registers the program reads before
/// writing must lie in blocks that ADDR allocates and ENA loads. Candidate word offsets are
/// scored side by side, so a wrong offset shows as violations.
fn ps_inputs(out: &str) -> Result<(), String> {
    use shader::psin;
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let data = std::fs::read(host::paths::cache_dir().join("shader").join("entry0.bin")).map_err(|e| e.to_string())?;
    let s = Store::parse(&data, sites.get("store_magic")? as u32)?;
    let word = |b: &[u8], o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    // (records, ena not within addr, input outside the allocation, input in a block ena leaves unloaded)
    // Offsets from the start, and (negative) from the end of the blob.
    let candidates: Vec<i64> = (0x08..=0x1f8i64).step_by(4).chain((4..=0x100i64).step_by(4).map(|b| -b)).collect();
    let mut score = std::collections::BTreeMap::<(u32, i64), [u64; 6]>::new();
    let mut pairs = std::collections::BTreeMap::<(u32, u32), u64>::new();
    let mut used = std::collections::BTreeMap::<String, u64>::new();
    let mut bad = Vec::new();
    for g in &s.graphics {
        let (c, _) = g.slots[0];
        if c == store::NONE {
            continue;
        }
        let a = s.blob(g.blobs[0]);
        let code = shader::isa::decode(s.code(c)).map_err(|e| format!("{e:?}"))?;
        let ins = psin::inputs_read(&code);
        for (k, &c) in candidates.iter().enumerate() {
            let o = if c >= 0 { c as usize } else { (a.len() as i64 + c).max(0) as usize };
            let (Some(ena), Some(addr)) = (word(a, o), word(a, o + 4)) else { continue };
            let lay = psin::layout(addr);
            let e = score.entry((word(a, 0).unwrap_or(0), c)).or_default();
            let _ = k;
            e[0] += 1;
            e[1] += (ena & !addr & 0xffff != 0) as u64;
            let outside = ins.iter().any(|&v| v as usize >= lay.len());
            let unloaded = ins.iter().any(|&v| lay.get(v as usize).is_some_and(|&(bit, _)| ena >> bit & 1 == 0));
            e[2] += outside as u64;
            e[3] += unloaded as u64;
            // The same word taken as both ENA and ADDR (no separate ADDR stored).
            let alone = psin::layout(ena);
            e[4] += ins.iter().any(|&v| v as usize >= alone.len()) as u64;
            // Tightness: with addr = ena, an enabled block that no input read touches.
            let touched: std::collections::BTreeSet<usize> = ins.iter().filter_map(|&v| alone.get(v as usize).map(|b| b.0)).collect();
            e[5] += (0..16).any(|b| ena >> b & 1 == 1 && !touched.contains(&b)) as u64;
            if c == 0x58 && word(a, 0) == Some(0x4005d808) {
                *pairs.entry((ena, addr)).or_default() += 1;
                for &v in &ins {
                    if let Some(&(bit, n)) = lay.get(v as usize) {
                        *used.entry(format!("{}[{n}]", psin::BLOCKS[bit].0)).or_default() += 1;
                    }
                }
                if ins.iter().any(|&v| v as usize >= alone.len()) && bad.len() < 20 {
                    bad.push(format!("record {:016x} (blob {:#x}, {} bytes): ena {ena:#x} addr {addr:#x}, inputs read {ins:?}", g.hash, word(a, 0).unwrap_or(0), a.len()));
                }
            }
        }
    }
    let mut o = String::from("# Pixel input registers in the pipeline blob (lane D)\n\nMade by `shader-tool ps-inputs`. Regenerate, do not edit.\n\nHypothesis: a graphics record's first blob holds SPI_PS_INPUT_ENA at a fixed offset and SPI_PS_INPUT_ADDR in the next word. Test: for each record with a pixel program, every vector register the program reads before writing (program order) must lie in a block ADDR allocates (RDNA 2 order: persp sample/center/centroid/pull, linear sample/center/centroid, line stipple, pos x/y/z/w, front face, ancillary, sample coverage, fixed-point pos) and that ENA loads. Each candidate offset is scored the same way.\n\n| blob version, offset | records | ena not within addr | input outside allocation | input in an unloaded block | input outside, if addr = ena | an enabled block never read, if addr = ena |\n|---|---|---|---|---|---|---|\n");
    for (&(ver, off), e) in &score {
        let off = if off >= 0 { format!("{off:#x}") } else { format!("end-{:#x}", -off) };
        writeln!(o, "| {ver:#x} {off} | {} | {} | {} | {} | {} | {} |", e[0], e[1], e[2], e[3], e[4], e[5]).unwrap();
    }
    writeln!(o, "\n(ena, addr) at 0x58 and 0x5c, version 0x4005d808, by records:\n\n| ena | addr | records |\n|---|---|---|").unwrap();
    let mut pv: Vec<_> = pairs.into_iter().collect();
    pv.sort_by(|a, b| b.1.cmp(&a.1));
    for ((e, a), n) in pv {
        writeln!(o, "| {e:#x} | {a:#x} | {n} |").unwrap();
    }
    writeln!(o, "\nInput registers read, by block (records):\n\n| block[register] | records |\n|---|---|").unwrap();
    for (k, n) in used {
        writeln!(o, "| {k} | {n} |").unwrap();
    }
    writeln!(o, "\nViolations at 0x58, version 0x4005d808 (first 20):\n").unwrap();
    for b in &bad {
        writeln!(o, "- {b}").unwrap();
    }
    std::fs::write(out, o).map_err(|e| format!("{out}: {e}"))?;
    host::log!("ps-inputs written to {out}");
    Ok(())
}

/// Every container in the programs folder, with its key (the file name).
fn load_programs() -> Result<Vec<(String, store::Program)>, String> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(shader::programs_dir()).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|x| x == "prog") {
            let b = std::fs::read(&p).map_err(|e| e.to_string())?;
            v.push((p.file_stem().unwrap().to_string_lossy().into_owned(), store::Program::from_bytes(&b)?));
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(v)
}

fn census(out: &str) -> Result<(), String> {
    let progs = load_programs()?;
    let (md, tsv) = shader::census::report(&progs);
    std::fs::write(out, md).map_err(|e| format!("{out}: {e}"))?;
    let t = std::path::Path::new(out).with_extension("tsv");
    std::fs::write(&t, tsv).map_err(|e| format!("{}: {e}", t.display()))?;
    host::log!("census of {} programs written to {out} and {}", progs.len(), t.display());
    Ok(())
}

/// Test each word of a pixel program's FSSM block (container) as SPI_PS_INPUT_ENA (taken as
/// ADDR too): the vector registers the program reads first must lie in loaded blocks, and the
/// word is tight when every enabled block is read. Scored per offset over all pixel programs.
fn fssm(out: &str) -> Result<(), String> {
    use shader::psin;
    let cache = host::paths::cache_dir().join("shader");
    let mut sizes = std::collections::BTreeMap::<usize, u64>::new();
    // offset -> [programs, input outside, enabled block unread, value 0, value > 0xffff]
    let mut score = std::collections::BTreeMap::<usize, [u64; 5]>::new();
    let mut n = 0u64;
    for l in std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] != "0" || f[6] == "-" {
            continue;
        }
        let Ok(d) = std::fs::read(cache.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        let Some(m) = shader::container::fssm(&d) else { continue };
        *sizes.entry(m.len()).or_default() += 1;
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{}.prog", f[0]))) else { continue };
        let p = store::Program::from_bytes(&b)?;
        let Ok(code) = shader::isa::decode(&p.code) else { continue };
        let ins = psin::inputs_read(&code);
        n += 1;
        for o in (0..m.len().saturating_sub(3)).step_by(4) {
            let v = u32::from_le_bytes(m[o..o + 4].try_into().unwrap());
            let e = score.entry(o).or_default();
            e[0] += 1;
            if v == 0 {
                e[3] += 1;
            }
            if v > 0xffff {
                e[4] += 1;
                continue;
            }
            let lay = psin::layout(v);
            e[1] += ins.iter().any(|&r| r as usize >= lay.len()) as u64;
            let touched: std::collections::BTreeSet<usize> = ins.iter().filter_map(|&r| lay.get(r as usize).map(|b| b.0)).collect();
            e[2] += (0..16).any(|b| v >> b & 1 == 1 && !touched.contains(&b)) as u64;
        }
    }
    let mut rows: Vec<_> = score.into_iter().filter(|(_, e)| e[0] * 10 >= n * 9 && e[3] < e[0]).collect();
    rows.sort_by_key(|(_, e)| (e[1] + e[4], e[2]));
    let mut o = format!(
        "# FSSM words as the pixel input enable (lane D)

Made by `shader-tool fssm`. Regenerate, do not edit. {n} pixel programs with a container FSSM block, {} sizes from {:?} to {:?} bytes. Offsets present in 90% of them, best first (a word over 0xffff counts as outside).

| offset | programs | input outside the loaded blocks | an enabled block never read | value 0 |
|---|---|---|---|---|
",
        sizes.len(),
        sizes.keys().next(),
        sizes.keys().last()
    );
    for (off, e) in rows.iter().take(25) {
        writeln!(o, "| {off:#x} | {} | {} | {} | {} |", e[0], e[1], e[2], e[3]).unwrap();
    }
    std::fs::write(out, o).map_err(|e| format!("{out}: {e}"))?;
    host::log!("fssm: {n} programs, report {out}");
    Ok(())
}

/// Pipeline records as vertex/pixel pairs: how many vertex partners each pixel program has
/// (and how many distinct parameter-export sets among them), and every pair whose two programs
/// are lifted created on WARP (shader::link), refusals counted. UI programs counted apart.
fn link(out: &str) -> Result<(), String> {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let cache = host::paths::cache_dir().join("shader");
    let data = std::fs::read(cache.join("entry0.bin")).map_err(|e| e.to_string())?;
    let s = Store::parse(&data, sites.get("store_magic")? as u32)?;
    // (code index, stage) -> key
    let mut key_of: HashMap<(u32, u32), String> = HashMap::new();
    for l in std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if let (Ok(c), Ok(st)) = (f[1].parse::<u32>(), f[2].parse::<u32>()) {
            key_of.insert((c, st), f[0].to_string());
        }
    }
    let ui: BTreeSet<String> = std::fs::read_to_string(host::paths::sites_dir().parent().unwrap().join("ui-programs.txt")).unwrap_or_default().split_whitespace().map(String::from).collect();
    // Parameter exports of a vertex program (targets 32..63).
    let mut exports: HashMap<String, Vec<u32>> = HashMap::new();
    let mut partners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    for g in &s.graphics {
        let (pc, _) = g.slots[0];
        if pc == store::NONE {
            continue;
        }
        let Some(pk) = key_of.get(&(pc, 0)).cloned() else { continue };
        for st in [1u32, 2] {
            let (vc, _) = g.slots[st as usize];
            if vc == store::NONE {
                continue;
            }
            let Some(vk) = key_of.get(&(vc, st)).cloned() else { continue };
            exports.entry(vk.clone()).or_insert_with(|| {
                let code = shader::isa::decode(s.code(vc)).unwrap_or_default();
                let mut t: Vec<u32> = code.iter().filter(|i| i.enc == shader::isa::Enc::Exp).map(|i| i.f(9, 4)).filter(|t| (32..64).contains(t)).collect();
                t.sort();
                t.dedup();
                t
            });
            partners.entry(pk.clone()).or_default().insert(vk.clone());
            pairs.insert((vk, pk.clone()));
        }
    }
    let mut hist: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    for (_, vs) in &partners {
        let sets: BTreeSet<&Vec<u32>> = vs.iter().filter_map(|v| exports.get(v)).collect();
        let e = hist.entry(vs.len().min(10)).or_default();
        e.0 += 1;
        e.1 += (sets.len() > 1) as u64;
    }
    let warp = shader::link::Warp::new()?;
    let (mut tried, mut ok, mut ui_tried, mut ui_ok) = (0u64, 0u64, 0u64, 0u64);
    let mut why: BTreeMap<String, (u64, String)> = BTreeMap::new();
    for (vk, pk) in &pairs {
        let read = |k: &str, ext: &str| std::fs::read(cache.join(if ext == "dxil" { "dxil" } else { "hlsl" }).join(format!("{k}.{ext}"))).ok();
        let (Some(vd), Some(vh), Some(pd), Some(ph)) = (read(vk, "dxil"), read(vk, "hlsl"), read(pk, "dxil"), read(pk, "hlsl")) else { continue };
        tried += 1;
        let is_ui = ui.contains(vk) || ui.contains(pk);
        ui_tried += is_ui as u64;
        match warp.link(&vd, &String::from_utf8_lossy(&vh), &pd, &String::from_utf8_lossy(&ph)) {
            Ok(()) => {
                ok += 1;
                ui_ok += is_ui as u64;
            }
            Err(e) => {
                let r: String = e.chars().take(160).collect();
                let w = why.entry(r).or_insert((0, format!("{vk}+{pk}")));
                w.0 += 1;
            }
        }
    }
    let mut o = format!("# Vertex/pixel pairs (lane D)\n\nMade by `shader-tool link`. Regenerate, do not edit. From the pack's graphics records: {} pixel programs with a vertex partner, {} distinct pairs.\n\n## Vertex partners per pixel program\n\n| partners (10 = 10 or more) | pixel programs | of them with partners exporting different parameter sets |\n|---|---|---|\n", partners.len(), pairs.len());
    for (n, (k, d)) in &hist {
        writeln!(o, "| {n} | {k} | {d} |").unwrap();
    }
    writeln!(o, "\n## Pairs created on WARP (both programs lifted)\n\nRoot signature from the registers the two programs declare; only the stages' own validation can refuse.\n\n- pairs tried: {tried}, created: {ok}, refused: {}\n- of them with a UI program: {ui_tried} tried, {ui_ok} created\n\n| refusal | pairs | e.g. (vertex+pixel) |\n|---|---|---|", tried - ok).unwrap();
    for (r, (n, e)) in &why {
        writeln!(o, "| {} | {n} | {e} |", r.replace('|', "/")).unwrap();
    }
    std::fs::write(out, o).map_err(|e| format!("{out}: {e}"))?;
    host::log!("link: {tried} pairs on WARP, {ok} created, {} refused; report {out}", tried - ok);
    Ok(())
}

/// Lane A's structurer on each program, as wave32 and as wave64: one line per key.
fn structure(keys: &[String]) -> Result<(), String> {
    for key in keys {
        let b = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).map_err(|e| e.to_string())?;
        let code = shader::isa::decode(&store::Program::from_bytes(&b)?.code).map_err(|e| format!("{e:?}"))?;
        fn shape(ns: &[shader::structure::Node], o: &mut String) {
            use shader::structure::{Act, Node, Test};
            for n in ns {
                match n {
                    Node::Code(v) => o.push_str(if v.iter().any(|x| x.1 == Act::Run) { "R" } else if v.iter().any(|x| x.1 == Act::Off) { "c" } else { "C" }),
                    Node::If { test, then, els } => {
                        o.push_str(match test { Test::Lane(_) => "L(", Test::Uniform(_) => "U(", Test::Wave(_) => "W(" });
                        shape(then, o);
                        o.push('|');
                        shape(els, o);
                        o.push(')');
                    }
                    Node::Block(b) => { o.push('['); shape(b, o); o.push(']'); }
                    Node::Loop(b) => { o.push('{'); shape(b, o); o.push('}'); }
                    Node::Break(_) => o.push('b'),
                    Node::Continue(_) => o.push('k'),
                    Node::End => o.push('E'),
                }
            }
        }
        let r = |w64| match shader::structure::structure(&code, w64, 64) {
            Ok(t) => {
                let mut o = String::new();
                shape(&t.body, &mut o);
                format!("ok {o}")
            }
            Err(e) => e.why,
        };
        println!("{key}	w32: {}	w64: {}", r(false), r(true));
    }
    Ok(())
}

fn dis(key: &str) -> Result<(), String> {
    let b = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).map_err(|e| e.to_string())?;
    let p = store::Program::from_bytes(&b)?;
    println!("stage {} ({}), code {} bytes, layout {} bytes", p.stage, shader::census::STAGES[p.stage as usize], p.code.len(), p.layout.len());
    let code = shader::isa::decode(&p.code).map_err(|e| format!("{e:?}"))?;
    let mu = shader::mask::classify(&code);
    for i in &code {
        let w: Vec<String> = i.w.iter().map(|w| format!("{w:08x}")).collect();
        let flag = if mu.data_at.contains(&i.off) {
            "   <- (iii) mask as data".to_string()
        } else if mu.maybe_at.contains(&i.off) {
            // A mask on some paths only: show which writes reach each scalar source.
            let r: Vec<String> = shader::mask::scalar_sources(i)
                .iter()
                .map(|&r| {
                    let at: Vec<String> = shader::mask::reaching_writes(&code, i.off, r).iter().map(|&o| if o == u32::MAX { "input".into() } else { format!("{o:x}") }).collect();
                    format!("s{r} from {}", at.join(","))
                })
                .collect();
            format!("   <- (iii?) mask on some paths; {}", r.join("; "))
        } else {
            String::new()
        };
        println!("{:6x}  {:<36} {}{flag}", i.off, w.join(" "), shader::census::form(i));
    }
    for (k, part) in std::iter::once(&p.layout).chain(p.extra.iter()).enumerate() {
        println!("{} ({} bytes):", if k == 0 { "layout".to_string() } else { format!("extra {k}") }, part.len());
        for (o, c) in part.chunks(16).enumerate() {
            println!("  {:4x}  {}", o * 16, c.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}

fn lift(out: &str) -> Result<(), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let mut progs = load_programs()?;
    // LIFT_ONLY=key,key: lift just those, print each outcome, write no report or table.
    let only = std::env::var("LIFT_ONLY").ok();
    if let Some(o) = &only {
        // LIFT_ONLY=@file: every 16-hex-digit field of the file's lines is a key (so a TSV with
        // a key column works as it is).
        let keys: std::collections::HashSet<String> = match o.strip_prefix('@') {
            Some(f) => std::fs::read_to_string(f)
                .map_err(|e| format!("{f}: {e}"))?
                .split(|ch: char| ch.is_whitespace() || ch == ',')
                .filter(|w| w.len() == 16 && w.chars().all(|ch| ch.is_ascii_hexdigit()))
                .map(String::from)
                .collect(),
            None => o.split(',').map(String::from).collect(),
        };
        progs.retain(|(k, _)| keys.contains(k));
    }
    // LIFT_STAGE=n: lift one stage only; the sheet goes to lift-s<n>.tsv so lift.tsv stays whole.
    let stage_only: Option<u32> = std::env::var("LIFT_STAGE").ok().and_then(|s| s.parse().ok());
    if let Some(s) = stage_only {
        progs.retain(|(_, p)| p.stage == s);
    }
    let dir = host::paths::cache_dir().join("shader");
    // Each program's root signature and packed input signature, from its container (joined
    // by layout hash).
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let tag = sites.get("priv_tag")? as u16;
    let mut envs: std::collections::HashMap<String, shader::lift::Env> = Default::default();
    let mut hash_of: std::collections::HashMap<String, String> = Default::default();
    for l in std::fs::read_to_string(dir.join("index.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        let Ok(d) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        envs.insert(f[0].to_string(), shader::lift::Env::from_container(&d, tag));
        hash_of.insert(f[0].to_string(), f[6].to_string());
    }
    // The static samplers' table, from every program's root signature (so a partial lift makes
    // the same one): sorted distinct states, written beside the index for gfx.
    let mut table: Vec<[u32; 10]> = envs.values().filter_map(|e| e.rootsig.as_ref()).flat_map(|r| r.samplers.iter().map(shader::lift::sampler_key)).collect();
    table.sort();
    table.dedup();
    if table.len() > (shader::lift::STATIC_SAMPLER_TOP as usize + 1) / 2 {
        return Err(format!("{} distinct static samplers: more than half the sampler heap", table.len()));
    }
    host::log!("static samplers: {} distinct", table.len());
    if only.is_none() {
        let t: String = table.iter().map(|k| k.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(&char::from(9).to_string()) + "\n").collect();
        std::fs::write(dir.join("statics.tsv"), t).map_err(|e| e.to_string())?;
    } else if std::fs::read_to_string(dir.join("statics.tsv")).ok().is_some_and(|t| t.lines().count() != table.len()) {
        return Err("statics.tsv differs from this lift's static-sampler table (run a whole lift)".into());
    }
    shader::lift::set_static_samplers(table);
    let no_env = shader::lift::Env::default();
    for d in ["hlsl", "dxil"] {
        std::fs::create_dir_all(dir.join(d)).map_err(|e| e.to_string())?;
    }
    // LIFT_FIRST=@file: the file's keys first (the boot programs, the scene set); the form
    // marker is written as soon as they are done, so a run can start on them. LIFT_SKIP_DONE:
    // a key whose DXIL this folder already holds counts as converted (a resumed lift).
    let first_n = match std::env::var("LIFT_FIRST").ok().as_deref().and_then(|f| f.strip_prefix('@')) {
        Some(f) => {
            let want: std::collections::HashSet<String> = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?
                .split(|ch: char| ch.is_whitespace() || ch == ',')
                .filter(|w| w.len() == 16 && w.chars().all(|ch| ch.is_ascii_hexdigit()))
                .map(String::from)
                .collect();
            progs.sort_by_key(|(k, _)| !want.contains(k));
            progs.iter().take_while(|(k, _)| want.contains(k)).count()
        }
        None => 0,
    };
    let skip_done = std::env::var_os("LIFT_SKIP_DONE").is_some();
    let first_done = AtomicUsize::new(0);
    let note = |k: usize| {
        if k < first_n && first_done.fetch_add(1, Ordering::Relaxed) + 1 == first_n {
            match write_marker(&dir) {
                Ok(()) => host::log!("lift: the first {first_n} keys are done; the form marker is written"),
                Err(e) => host::log!("lift: the form marker: {e}"),
            }
        }
    };
    let next = AtomicUsize::new(0);
    // Ok(validated): compiled by DXC; validated = signed by the dxil.dll validator (non-zero digest).
    let results: Mutex<Vec<(usize, Result<bool, String>)>> = Mutex::new(Vec::new());
    let used: Mutex<std::collections::BTreeMap<&'static str, usize>> = Mutex::new(Default::default());
    let voids = AtomicUsize::new(0);
    let threads = std::env::var("LIFT_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get().min(8)));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let dxc = shader::dxc::Dxc::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some((key, p)) = progs.get(k) else { break };
                    if skip_done && dir.join("dxil").join(format!("{key}.dxil")).exists() {
                        results.lock().unwrap().push((k, Ok(true)));
                        note(k);
                        continue;
                    }
                    let env = envs.get(key.as_str()).unwrap_or(&no_env);
                    let trace = std::env::var_os("LIFT_TRACE").is_some();
                    let t0 = std::time::Instant::now();
                    if trace {
                        eprintln!("start {key}");
                    }
                    let r = shader::lift::lift_with(key, p, env).and_then(|l| {
                        for o in &l.ops {
                            *used.lock().unwrap().entry(o).or_default() += 1;
                        }
                        if l.void {
                            voids.fetch_add(1, Ordering::Relaxed);
                        }
                        // LIFT_ONLY measures: it writes nothing into the cache gfx reads (whose
                        // first index line names one constant-buffer form for every program).
                        let write = only.is_none() || std::env::var_os("LIFT_WRITE").is_some();
                        if write {
                            std::fs::write(dir.join("hlsl").join(format!("{key}.hlsl")), &l.hlsl).map_err(|e| e.to_string())?;
                        }
                        let d = dxc.as_ref().map_err(|e| e.clone())?;
                        let obj = d.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS).map_err(|e| format!("DXC: {}", e.lines().find(|l| l.contains("error")).or(e.lines().next()).unwrap_or("")))?;
                        let signed = obj.get(4..20).is_some_and(|d| d.iter().any(|&b| b != 0));
                        if write {
                            std::fs::write(dir.join("dxil").join(format!("{key}.dxil")), obj).map_err(|e| e.to_string())?;
                            // What the pipeline's root signature must hold (audit A8): one line per
                            // static sampler (s, register, space, filter, address u v w, compare,
                            // anisotropy, border, mip bias, min lod, max lod) and per root constant
                            // (b, register = root parameter index, space, dwords, the register its own root signature names). gfx reads it beside the DXIL.
                            let bind = dir.join("dxil").join(format!("{key}.bind"));
                            if l.statics.is_empty() && l.root_constants.is_empty() && l.fetches.is_empty() {
                                let _ = std::fs::remove_file(&bind);
                            } else {
                                let mut t = String::new();
                                for x in &l.statics {
                                    t.push_str(&format!("s\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", x.reg, x.space, x.filter, x.address[0], x.address[1], x.address[2], x.compare, x.anisotropy, x.border, x.mip_bias, x.min_lod, x.max_lod));
                                }
                                for (r, n, i) in &l.root_constants {
                                    t.push_str(&format!("b\t{i}\t{}\t{n}\t{r}\n", shader::lift::ROOT_CONSTANT_SPACE));
                                }
                                // Per vertex fetch at a fixed place: f, input slot, byte offset, data format.
                                for (s, o, f) in &l.fetches {
                                    t.push_str(&["f".to_string(), s.to_string(), o.to_string(), f.to_string()].join(&char::from(9).to_string()));
                                    t.push('\n');
                                }
                                std::fs::write(&bind, t).map_err(|e| e.to_string())?;
                            }
                        }
                        Ok(signed)
                    });
                    if trace {
                        eprintln!("end {key} {} {}", t0.elapsed().as_millis(), match &r { Ok(_) => "ok".to_string(), Err(e) => e.chars().take(60).collect() });
                    }
                    // A refused program keeps no DXIL from an earlier conversion (another form).
                    if (only.is_none() || std::env::var_os("LIFT_WRITE").is_some()) && r.is_err() {
                        for ext in ["dxil", "bind"] {
                            let _ = std::fs::remove_file(dir.join("dxil").join(format!("{key}.{ext}")));
                        }
                    }
                    results.lock().unwrap().push((k, r));
                    note(k);
                }
            });
        }
    });
    shader::lift::save_structure_cache();
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.0);
    if only.is_some() {
        println!("key\tstage\tresult\ttree");
        for (k, r) in &results {
            print!("{}", rows(&progs[*k].0, progs[*k].1.stage, r));
        }
        return Ok(());
    }
    let mut reasons: std::collections::BTreeMap<String, Vec<&str>> = Default::default();
    let mut lifted = 0;
    // per stage: (programs, compiled, validated)
    let mut by_stage = [[0usize; 3]; 8];
    for (k, r) in &results {
        let st = progs[*k].1.stage as usize;
        by_stage[st][0] += 1;
        if let Ok(v) = r {
            by_stage[st][1] += 1;
            by_stage[st][2] += *v as usize;
        }
        match r {
            Ok(_) => lifted += 1,
            Err(e) => {
                // Group by reason with register numbers and names kept: they are the work sheet.
                let e = e.split(shader::lift::TREE_WHY).next().unwrap_or(e);
                for e in e.split(shader::lift::ALSO) {
                    let g = if e.starts_with("reads input register") { "reads input register (inputs need the pipeline's input registers)".to_string() } else { e.to_string() };
                    reasons.entry(g).or_default().push(&progs[*k].0);
                }
            }
        }
    }
    let refused = results.len() - lifted;
    // Per program: key, stage, outcome (validated / compiled / the refusal reason).
    // A refusal after a failed tree walk carries the walk's own reason in a fourth column.
    let mut per = String::from("key\tstage\tresult\ttree\n");
    for (k, r) in &results {
        per.push_str(&rows(&progs[*k].0, progs[*k].1.stage, r));
    }
    std::fs::write(dir.join(stage_only.map_or("lift.tsv".to_string(), |s| format!("lift-s{s}.tsv"))), per).map_err(|e| e.to_string())?;
    // The constant-buffer form of the programs just written, on index.tsv's first line (gfx
    // compares it with VICTORY_REAL_CONSTANTS and stops by name on a mismatch).
    write_marker(&dir)?;
    // Runtime lookup check: a lifted program's own container must lead back to it.
    let (mut back, mut other, mut none) = (0, 0, 0);
    for (k, r) in &results {
        if r.is_err() {
            continue;
        }
        let key = &progs[*k].0;
        let h = envs.contains_key(key.as_str());
        let lh = hash_of.get(key.as_str()).cloned();
        let Some(c) = lh.filter(|_| h).and_then(|lh| std::fs::read(dir.join("containers").join(format!("{lh}.dxbc"))).ok()) else {
            none += 1;
            continue;
        };
        let ks = shader::cache::keys_for(&c);
        match ks.as_slice() {
            [x] if x == key => back += 1,
            _ if ks.contains(key) => other += 1,
            _ => none += 1,
        }
    }
    host::log!("cache lookup: {back} lifted programs found from their container, {other} share their hash with another program of the stage (refused until D-04), {none} not found");
    let mut o = format!("# Lifter, slice 1 (lane D)

Made by `shader-tool lift`. Regenerate, do not edit.

- programs: {}
- lifted, compiled and validated by DXC: {lifted}
- refused: {refused}
- semantically checked (WARP or processor against the console program): 0 (no check exists yet)
- DXC: {} with {}
", results.len(), "1.9.2602.17 (PIX 2611.19 Agility SDK)", shader::lift::DXC_ARGS.join(" "));
    o.push_str("\n## By stage\n\nCompiled = DXC produced an object; validated = the dxil.dll validator signed it (non-zero container digest); checked = run on WARP or the processor against the console program (no check exists yet).\n\n| stage | programs | compiled | validated | checked on WARP |\n|---|---|---|---|---|\n");
    for (s, c) in by_stage.iter().enumerate() {
        if c[0] > 0 {
            o.push_str(&format!("| {} | {} | {} | {} | 0 |\n", shader::census::STAGES[s], c[0], c[1], c[2]));
        }
    }
    o.push_str(&format!("
## What the lifted programs use

Pixel programs with no colour output (null export only, emitted as `void main`): {}. Instructions, by lifted programs using them; an emitter not listed here is not exercised by any lifted program yet.

| instruction | programs |
|---|---|
", voids.load(Ordering::Relaxed)));
    for (n, c) in used.into_inner().unwrap() {
        o.push_str(&format!("| {n} | {c} |
"));
    }
    o.push_str("
## Refusals by reason (first reason met in each program)

| reason | programs | e.g. |
|---|---|---|
");
    let mut rv: Vec<_> = reasons.into_iter().collect();
    rv.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (why, ks) in rv {
        o.push_str(&format!("| {} | {} | {} |
", why.replace('|', "/"), ks.len(), ks.iter().take(2).copied().collect::<Vec<_>>().join(" ")));
    }
    std::fs::write(out, o).map_err(|e| e.to_string())?;
    host::log!("lift: {lifted} lifted and compiled, {refused} refused, report {out}");
    Ok(())
}

/// lift.tsv rows of one program: key, stage, outcome (validated / compiled / a refusal reason),
/// the tree walk's own reason. A refused program has one row per reason.
fn rows(key: &str, stage: u32, r: &Result<bool, String>) -> String {
    let e = match r {
        Ok(true) => return format!("{key}\t{stage}\tvalidated\t\n"),
        Ok(false) => return format!("{key}\t{stage}\tcompiled\t\n"),
        Err(e) => e.replace(['\t', '\n'], " "),
    };
    let (e, tree) = match e.split_once(shader::lift::TREE_WHY) {
        Some((r, t)) => (r.to_string(), t.strip_suffix(']').unwrap_or(t).to_string()),
        None => (e, String::new()),
    };
    e.split(shader::lift::ALSO).map(|x| format!("{key}\t{stage}\t{x}\t{tree}\n")).collect()
}

/// The FSSM record of each key's container (stage by the program's slot): wave size, root rows,
/// used rows, register counts, the pixel enable word and inputs.
fn fssm_dump(keys: &[String]) -> Result<(), String> {
    let cache = host::paths::cache_dir().join("shader");
    let index = std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?;
    for k in keys {
        let Some(f) = index.lines().map(|l| l.split(char::from(9)).collect::<Vec<_>>()).find(|f| f[0] == k.as_str()) else {
            println!("{k}: not in index");
            continue;
        };
        let which = match f[2] { "0" => 5, "1" => 4, "2" => 8, "7" => 11, _ => 99 };
        let Ok(d) = std::fs::read(cache.join("containers").join(format!("{}.dxbc", f[6]))) else {
            println!("{k}: no container");
            continue;
        };
        let Some(m) = shader::container::fssm(&d) else {
            println!("{k}: no FSSM");
            continue;
        };
        match shader::fssm::stage(&m, which) {
            None => println!("{k}: no record for slot {which}"),
            Some(s) => {
                println!("{k} stage {} wave32 {} vgprs {} sgprs {} ena {:?}", f[2], s.wave32, s.vgprs, s.sgprs, s.ps_ena.map(|x| format!("{x:#x}")));
                if let Ok(tag) = Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).and_then(|x| x.get("priv_tag")) {
                    let env = shader::lift::Env::from_container(&d, tag as u16);
                    println!("  psv {:?} pos_read {:?}", env.psv_inputs.iter().flatten().map(|x| (x.kind, x.interpolation)).collect::<Vec<_>>(), env.pos_read);
                    if let Some(rs) = env.rootsig {
                        for (n, x) in rs.params.iter().enumerate() {
                            println!("  param {n} {x:?}");
                        }
                    }
                }
                if let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{k}.prog"))) {
                    if let Ok(pr) = store::Program::from_bytes(&b) {
                        println!("  layout constants {:?}", shader::layout::parse(&pr.layout).constants);
                    }
                }
                for r in &s.roots {
                    println!("  root {r:?}");
                }
                for u in &s.used {
                    println!("  used {u:?}");
                }
                for i in &s.ps_inputs {
                    println!("  ps in {i:?}");
                }
                for i in &s.vs_inputs {
                    println!("  vs in {i:?}");
                }
            }
        }
    }
    Ok(())
}

/// The program blob's root rows against the root signature: for each row kind, whether its first
/// user register is the one the parameter sizes give (base + the sizes of the parameters before
/// it: a table one, root constants one per dword, a root descriptor two; then the heap bases).
fn fssm_check() -> Result<(), String> {
    use shader::rootsig::Param;
    let cache = host::paths::cache_dir().join("shader");
    let tag = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?.get("priv_tag")? as u16;
    let index = std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?;
    let mut tally: std::collections::BTreeMap<String, usize> = Default::default();
    let mut odd = Vec::new();
    for l in index.lines().skip(1) {
        let f: Vec<&str> = l.split(char::from(9)).collect();
        let (which, st) = match f[2] { "0" => (5, 0), "1" => (4, 1), "2" => (8, 2), "7" => (11, 7), _ => continue };
        let Ok(d) = std::fs::read(cache.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        let Some(s) = shader::container::fssm(&d).and_then(|m| shader::fssm::stage(&m, which)) else {
            *tally.entry(format!("s{st} no record")).or_default() += 1;
            continue;
        };
        if which == 5 {
            let env = shader::lift::Env::from_container(&d, tag);
            let kinds: std::collections::BTreeSet<u32> = env.psv_inputs.iter().flatten().map(|x| x.kind as u32).collect();
            let code = std::fs::read(shader::programs_dir().join(format!("{}.prog", f[0]))).ok().and_then(|b| store::Program::from_bytes(&b).ok()).and_then(|p| shader::isa::decode(&p.code).ok());
            let interp = code.as_ref().map(|c| c.iter().any(|i| i.name().is_some_and(|n| n.starts_with("v_interp"))));
            let top = code.as_ref().and_then(|c| shader::psin::inputs_read(c).into_iter().max());
            *tally.entry(format!("ena {:?} pos_read {:?} kinds {kinds:?} interp {interp:?} highest input v{top:?}", s.ps_ena.map(|x| format!("{x:#x}")), env.pos_read)).or_default() += 1;
        }
        let Some(rs) = shader::lift::Env::from_container(&d, tag).rootsig else { continue };
        let base = shader::layout::table_base(st).unwrap();
        let size = |x: &Param| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 };
        let first = |idx: usize| rs.params[..idx.min(rs.params.len())].iter().map(size).sum::<u32>();
        let heaps = (rs.flags & 0x400 != 0) as u32 + (rs.flags & 0x800 != 0) as u32;
        for r in &s.roots {
            let want = match r.kind {
                5 => Some(base + first(rs.params.len()) + heaps),
                4 => None,
                _ => Some(base + first(r.slot as usize)),
            };
            let kind_ok = match (r.kind, rs.params.get(r.slot as usize)) {
                (0, Some(Param::Constants { reg, num })) => *reg == r.base_register && *num == r.count,
                (0, _) => false,
                _ => true,
            };
            let ok = want.map_or(true, |w| w == r.first) && kind_ok;
            let delta = want.map(|w| r.first as i64 - w as i64);
            *tally.entry(if ok { format!("s{st} kind {} agrees", r.kind) } else { format!("s{st} kind {} differs by {delta:?} (heaps {heaps}, slot {}, count {})", r.kind, r.slot, r.count) }).or_default() += 1;
            if !ok && odd.len() < 40 {
                odd.push(format!("{} s{st} {r:?} want {want:?} params {}", f[0], rs.params.len()));
            }
        }
    }
    for (k, n) in &tally {
        println!("{k}	{n}");
    }
    for o in &odd {
        println!("{o}");
    }
    Ok(())
}

/// The form of the programs written, on index.tsv's first line (gfx stops by name on a
/// mismatch): the constant-buffer form, root constants by parameter index, static samplers
/// from the sampler heap's table.
fn write_marker(dir: &std::path::Path) -> Result<(), String> {
    if let Ok(t) = std::fs::read_to_string(dir.join("index.tsv")) {
        let (first, rest) = t.split_once(char::from(10)).unwrap_or((&t, ""));
        let first: Vec<&str> = first.split(char::from(9)).filter(|w| !w.starts_with("constants=") && !w.starts_with("rootconst=") && !w.starts_with("samplers=")).collect();
        // rootconst=index: root constants at b{parameter index} in ROOT_CONSTANT_SPACE (gfx 9799feb).
        let mode = if shader::lift::real_constants() { "constants=real\trootconst=index\tsamplers=heap" } else { "constants=raw\trootconst=index\tsamplers=heap" };
        std::fs::write(dir.join("index.tsv"), format!("{}{}{mode}{}{rest}", first.join(&char::from(9).to_string()), char::from(9), char::from(10))).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The rectangle-list geometry programs (shader::rectgs) for every converted vertex program in
/// the cache: rectgs\<key>.dxil per distinct output struct, and rectgs.tsv (vertex program key,
/// geometry program key) for gfx, which binds it when a draw's topology is 17.
fn rectgs() -> Result<(), String> {
    let dir = host::paths::cache_dir().join("shader");
    let index = std::fs::read_to_string(dir.join("index.tsv")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir.join("rectgs")).map_err(|e| e.to_string())?;
    let d = shader::dxc::Dxc::new()?;
    let (mut map, mut made, mut none) = (String::new(), 0, 0);
    for l in index.lines().skip(1) {
        let f: Vec<&str> = l.split(char::from(9)).collect();
        if f.get(2) != Some(&"1") || !dir.join("dxil").join(format!("{}.dxil", f[0])).exists() {
            continue;
        }
        let Ok(h) = std::fs::read_to_string(dir.join("hlsl").join(format!("{}.hlsl", f[0]))) else { continue };
        let Some((k, src)) = shader::rectgs::source(&h) else {
            none += 1;
            continue;
        };
        let out = dir.join("rectgs").join(format!("{k}.dxil"));
        if !out.exists() {
            let obj = d.compile(&src, "gs_6_6", shader::lift::DXC_ARGS).map_err(|e| format!("{}: rect program: {e}", f[0]))?;
            std::fs::write(&out, obj).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("rectgs").join(format!("{k}.hlsl")), &src).map_err(|e| e.to_string())?;
            made += 1;
        }
        map.push_str(&format!("{}{}{k}{}", f[0], char::from(9), char::from(10)));
    }
    std::fs::write(dir.join("rectgs.tsv"), &map).map_err(|e| e.to_string())?;
    host::log!("rectgs: {} vertex programs, {made} geometry programs made, {none} without a usable output struct", map.lines().count());
    Ok(())
}
