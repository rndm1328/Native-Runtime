//! Lane F: XLATE_SITES=<container path>: the site finder's sites of its program, each with the
//! instruction before its loop, and the program's code written next to it as `<path>.code`.

#[test]
fn list_sites() {
    let Ok(path) = std::env::var("XLATE_SITES") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let c = xlate::Container::parse(&bytes).unwrap();
    let dxil = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).unwrap();
    let native = xlate::native_programs(dxil.data).unwrap().into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)).unwrap();
    std::fs::write(format!("{path}.code"), &native.code).unwrap();
    let list = xlate::gfx10::decode(&native.code).unwrap();
    for s in xlate::rtsites::find(&native.code, native.wave64).unwrap() {
        let start = s.top_loop.unwrap_or(s.lane_loop).0;
        let k = list.partition_point(|i| i.offset < start);
        let p = &list[k - 1];
        println!("site {s:x?}\n  before the loop: {:#x} {}", p.offset, p.name().unwrap_or("?"));
    }
    println!("vgprs {} wave64 {}", native.vgprs, native.wave64);
}

/// Lane F: XLATE_QUERY=<container path> with VICTORY_RT_QUERY_PLANS naming its walks: the
/// program translates with each planned walk replaced by one ray query, and validates.
#[test]
fn planned_walks_translate_and_validate() {
    let Ok(path) = std::env::var("XLATE_QUERY") else { return };
    let bytes = std::fs::read(&path).unwrap();
    println!("program hash {}", &xlate::name_hash(&bytes)[..16]);
    let mut h = xlate::emit::translate(&bytes).unwrap();
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    v.validate(&mut h.dxil).unwrap();
    std::fs::write(format!("{path}.query.dxil"), &h.dxil).unwrap();
    
    println!("translated and validated: {} bytes of DXIL", h.dxil.len());
}

/// Lane F: XLATE_SITES_DIR=<folder of containers>: every compute program's traversal sites,
/// one line each (container, loop, shape, mask, far rule in the accept code, committed
/// registers, tmin, the engine's refusal), and a count by form at the end.
#[test]
fn classify_sites() {
    let Ok(dir) = std::env::var("XLATE_SITES_DIR") else { return };
    let mut lines = String::new();
    let mut forms: std::collections::BTreeMap<String, (usize, std::collections::BTreeSet<String>)> = Default::default();
    let (mut programs, mut with) = (0, 0);
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        programs += 1;
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        with += 1;
        let list = xlate::gfx10::decode(&native.code).unwrap();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        for s in &sites {
            let far = s.accept.is_some_and(|(a, b)| list.iter().any(|i| i.offset >= a && i.offset <= b && i.name() == Some("v_min_f32")));
            let refused = xlate::rtcommit::refused(&native.code, s).unwrap_or("-");
            let form = format!("{:?} mask {} far {} committed {} tmin {} wave64 {} engine {}", s.shape, match s.mask { xlate::rtsites::Mask::Literal(_) => "literal", xlate::rtsites::Mask::Scalar(..) => "scalar", _ => "unknown" }, far, s.committed.len().min(4), s.tmin.is_some(), native.wave64, if refused == "-" { "ok" } else { refused });
            let f = forms.entry(form.clone()).or_default();
            f.0 += 1;
            f.1.insert(name.clone());
            lines += &format!("{name}\t{:#x}-{:#x}\t{form}\n", s.lane_loop.0, s.exit);
        }
    }
    std::fs::write(format!("{dir}.sites.tsv"), &lines).unwrap();
    println!("{programs} compute programs, {with} with traversal sites, {} sites", lines.lines().count());
    for (f, (n, progs)) in &forms {
        println!("{n:5} sites in {:4} programs: {f}", progs.len());
    }
}

/// Lane F: XLATE_PLAN_DIR=<folder of containers>, XLATE_PLAN_OUT=<plan file>: a plan for every
/// traversal site whose accept code reads no table buffer (`rtsites`/`rtcommit` on the
/// container's code; the instance mask from `shader::walks` where the site finder has none),
/// written as plan lines; then every program with plans translated with them and validated.
/// Prints sites planned, programs with every site planned, and each refusal by reason.
#[test]
fn plan_fixed_rule_sites() {
    let (Ok(dir), Ok(out)) = (std::env::var("XLATE_PLAN_DIR"), std::env::var("XLATE_PLAN_OUT")) else { return };
    let mut lines = String::new();
    let mut why: std::collections::BTreeMap<String, usize> = Default::default();
    let (mut sites_all, mut planned, mut complete, mut programs) = (0, 0, 0, Vec::new());
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        let hash = xlate::name_hash(&bytes)[..16].to_string();
        let ours = shader::isa::decode(&native.code).map(|c| shader::walks::sites(&c)).unwrap_or_default();
        let mut mine = Vec::new();
        let derived = xlate::rtverify::derive_plans(&native.code, native.wave64, native.vgprs, &sites, &hash);
        for (s, d) in sites.iter().zip(derived) {
            sites_all += 1;
            let r: Result<xlate::rtverify::QueryPlan, String> = match xlate::rtcommit::refused(&native.code, s) {
                Some(w) if w.contains("table buffer") => Err(w.to_string()),
                _ => d,
            };
            let r = r.and_then(|mut p| {
                p.mask = match s.mask {
                    xlate::rtsites::Mask::Literal(m) => m,
                    _ => match ours.iter().find(|o| o.inner.0 as usize == s.lane_loop.0 || o.ray.is_some_and(|r| r.entry as usize == p.first)).and_then(|o| o.mask) {
                        Some(shader::walks::Mask::Known(m)) => m as u8,
                        _ => return Err("no literal instance mask".to_string()),
                    },
                };
                Ok(p)
            });
            match r {
                Ok(p) => mine.push(p),
                Err(w) => {
                    if std::env::var_os("XLATE_PLAN_WHY").is_some() {
                        println!("  {hash} {:#x}: {w}  # {}", s.lane_loop.0, path.file_stem().unwrap().to_string_lossy());
                    }
                    let kind = if w.contains(" read by ") { "a register read after the walk with no role".to_string() } else { w.split(" (").next().unwrap().to_string() };
                    *why.entry(kind).or_default() += 1
                }
            }
        }
        planned += mine.len();
        if mine.len() == sites.len() {
            complete += 1;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        for p in &mine {
            let reg = |k: char, v: &[u32]| v.iter().map(|r| format!("{k}{r}")).collect::<Vec<_>>().join(",");
            let mut l = format!("{} {:x}-{:x} va=s{} origin={} dir={} extent=v{} mask={:x} closest", p.program, p.first, p.exit, p.va, reg('v', &p.origin), reg('v', &p.dir), p.extent, p.mask);
            if let Some(t) = p.tmin { l += &format!(" tmin=v{t}"); }
            if let Some(h) = p.hit { l += &format!(" hit=v{h}"); }
            if let Some(f) = p.far { l += &format!(" far=v{f}"); }
            if !p.zero.is_empty() { l += &format!(" zero={}", reg('s', &p.zero)); }
            if let Some(d) = p.kind { l += &format!(" kind=v{d}"); }
            if !p.vzero.is_empty() { l += &format!(" vzero={}", reg('v', &p.vzero)); }
            lines += &format!("{l}  # {name}\n");
        }
        if !mine.is_empty() {
            programs.push(bytes);
        }
    }
    std::fs::write(&out, format!("# Lane F walk queries (game facts), derived by plan_fixed_rule_sites\n{lines}")).unwrap();
    println!("{sites_all} sites; {planned} planned; {complete} programs with every site planned");
    for (w, n) in &why {
        println!("  refused {n:4}: {w}");
    }
    // SAFETY: set before the engine's first translation reads it, on this test's thread only.
    unsafe { std::env::set_var("VICTORY_RT_QUERY_PLANS", &out) };
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    let mut bad = Vec::new();
    for b in &programs {
        match xlate::emit::translate(b) {
            Ok(mut h) => {
                if let Err(e) = v.validate(&mut h.dxil) {
                    bad.push(format!("{}: validator {}", &xlate::name_hash(b)[..16], e.lines().next().unwrap_or("")));
                }
            }
            Err(e) => bad.push(format!("{}: {e}", &xlate::name_hash(b)[..16])),
        }
    }
    println!("{} programs with plans translated: {} failed", programs.len(), bad.len());
    for b in &bad {
        println!("  {b}");
    }
}

/// Lane F: XLATE_DUMP=<container path>: its compute program's listing, written to `<path>.txt`.
#[test]
fn dump_listing() {
    let Ok(path) = std::env::var("XLATE_DUMP") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let c = xlate::Container::parse(&bytes).unwrap();
    let dxil = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).unwrap();
    let native = xlate::native_programs(dxil.data).unwrap().into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)).unwrap();
    let text: String = xlate::gfx10::decode(&native.code).unwrap().iter().map(|i| format!("{:8x}  {}\n", i.offset, i.text(native.wave64))).collect();
    std::fs::write(format!("{path}.txt"), text).unwrap();
}

/// Lane F: XLATE_BIND=<container path>: its translation's binding (user data, root views).
#[test]
fn print_binding() {
    let Ok(path) = std::env::var("XLATE_BIND") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let h = xlate::emit::translate(&bytes).unwrap();
    println!("user data {:?}\nroot srvs {:?} uavs {:?} cbvs {:?}\nindexed {:?}", h.user_data, h.root_srvs, h.root_uavs, h.root_cbvs, h.root_indexed_views);
}

/// Lane F: XLATE_NRT_DIR=<folder of containers>, with VICTORY_NATIVE_RT=1 in the environment:
/// every program with traversal sites translates and validates, and every node test in it is
/// one over title memory (so its marker nodes are answered by the ray query); counts at the end.
#[test]
fn native_rt_programs_translate_and_validate() {
    let Ok(dir) = std::env::var("XLATE_NRT_DIR") else { return };
    assert_eq!(std::env::var("VICTORY_NATIVE_RT").as_deref(), Ok("1"), "VICTORY_NATIVE_RT=1 in the environment");
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    let (mut programs, mut sites_all, mut ok_programs, mut ok_sites, mut tests_memory, mut tests_other) = (0, 0, 0, 0, 0, 0);
    let mut bad = Vec::new();
    let (mut max_dwords, mut with_table) = (0u32, 0u32);
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        programs += 1;
        sites_all += sites.len();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        // Each node test's form, from the resource tracking the lowering uses.
        let p = xlate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = xlate::structure::structure(&p).unwrap();
        match xlate::resource::track(&p, &native.layout, native.stage, Some(&st)) {
            Ok(res) => {
                for (_, n) in &res.bvh {
                    if matches!(n, xlate::resource::BvhNodes::Memory { .. }) { tests_memory += 1 } else { tests_other += 1 }
                }
            }
            Err(e) => bad.push(format!("{name}: tracking: {e:?}")),
        }
        match xlate::emit::translate(&bytes) {
            Ok(mut h) => match v.validate(&mut h.dxil) {
                Ok(_) => {
                    ok_programs += 1;
                    ok_sites += sites.len();
                    // What gfx's engine binds (crates/gfx/src/engine.rs `parse` and the root
                    // signature): its items, its user kinds, at most 64 root dwords.
                    let text = xlate::cache::bind(&h, &h.dxil);
                    let (mut dwords, mut views, mut table) = (0u32, Vec::new(), false);
                    for l in text.lines() {
                        let w: Vec<&str> = l.split('\t').collect();
                        match w[0] {
                            "xlate" | "table_uav_write" | "threads" | "" | "stage" | "spaces" | "sampler" | "memory" => {}
                            "user_dwords" => dwords += w[1].parse::<u32>().unwrap(),
                            "user" if ["Table", "Constants", "Other(263)", "Other(257)", "Other(258)", "Other(268)", "Other(269)", "Other(270)", "Other(256)"].contains(&w[3]) => {}
                            "root_cbv" | "root_srv" | "root_uav" => {
                                table |= w[0] == "root_srv" && w[1] == "249";
                                if !views.contains(&(w[0], w[1])) {
                                    views.push((w[0], w[1]));
                                }
                            }
                            _ => bad.push(format!("{name}: gfx does not bind {l:?}")),
                        }
                    }
                    dwords += 2 * views.len() as u32;
                    max_dwords = max_dwords.max(dwords);
                    if dwords > 64 {
                        bad.push(format!("{name}: {dwords} root dwords"));
                    }
                    with_table += u32::from(table);
                }
                Err(e) => bad.push(format!("{name}: validation: {e:?}")),
            },
            Err(e) => bad.push(format!("{name}: {e:?}")),
        }
    }
    println!("{programs} programs, {sites_all} sites; translated and validated {ok_programs} programs, {ok_sites} sites");
    println!("binds: {with_table} list the registry (t249); most root dwords {max_dwords} of 64");
    println!("node tests over title memory {tests_memory}, other {tests_other}");
    for b in &bad {
        println!("  {b}");
    }
}

/// Lane F, the plain-form census (`XLATE_CENSUS_DIR=<containers>`): for each walk site, the
/// backward slice of its commit (every write of the committed distance in the loop) through the
/// loop's code, stopping at values from before the walk (`invariant`), node tests (`candidate`),
/// and values carried round the loop: in a committed-result register (`committed`, what the
/// query's committed values give) or another (`carried v<n>` / `s<n>`). The active lanes (exec)
/// are not followed. Also named: LDS (the walk's stack) and memory reads in the slice. A site
/// whose slice is only invariant, candidate and committed values lifts into a Proceed loop as
/// it is; one with other carried values needs them from the candidate (its instance's records).
#[test]
fn plain_form_census() {
    use xlate::ir::Reg;
    let Ok(dir) = std::env::var("XLATE_CENSUS_DIR") else { return };
    let mut verdicts: std::collections::BTreeMap<String, usize> = Default::default();
    let mut leaves: std::collections::BTreeMap<String, usize> = Default::default();
    let mut ops: std::collections::BTreeMap<String, usize> = Default::default();
    let mut carried_n: std::collections::BTreeMap<usize, usize> = Default::default();
    let why = std::env::var_os("XLATE_CENSUS_WHY").is_some();
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        let Ok(p) = xlate::ir::build(&native.code, native.wave64, native.vgprs) else {
            *verdicts.entry("ir does not build".into()).or_default() += sites.len();
            continue;
        };
        let mut def: std::collections::HashMap<xlate::ir::Value, (usize, Option<usize>)> = Default::default();
        for (b, blk) in p.blocks.iter().enumerate() {
            for ph in &blk.phis {
                def.insert(ph.value, (b, None));
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for w in &inst.writes {
                    def.insert(w.1, (b, Some(i)));
                }
            }
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        for s in &sites {
            let Some(&t) = s.committed.first() else {
                *verdicts.entry("no committed distance".into()).or_default() += 1;
                continue;
            };
            let first = s.top_loop.unwrap_or(s.lane_loop).0;
            let in_loop = |off: usize| off >= first && off < s.exit;
            let mut work: Vec<(Reg, xlate::ir::Value)> = Vec::new();
            for blk in p.blocks.iter().filter(|b| in_loop(b.offset)) {
                for inst in blk.insts.iter().filter(|i| i.writes.iter().any(|w| w.0 == Reg::V(t))) {
                    work.extend(inst.reads.iter().copied().filter(|r| r.0 != Reg::S(126)));
                }
            }
            // What the node tests read (the node pointer, the ray in the instance's space): in a
            // Proceed loop these come from the candidate (its node and instance records).
            let node_inputs: std::collections::HashSet<xlate::ir::Value> = p.blocks.iter().filter(|b| in_loop(b.offset)).flat_map(|b| &b.insts).filter(|i| i.name().starts_with("image_bvh")).flat_map(|i| i.reads.iter().map(|r| r.1)).collect();
            let (mut seen, mut sops) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let mut visited = std::collections::HashSet::new();
            while let Some((reg, v)) = work.pop() {
                if !visited.insert(v) {
                    continue;
                }
                if node_inputs.contains(&v) {
                    seen.insert("node test input".to_string());
                    continue;
                }
                match def.get(&v) {
                    None => {
                        seen.insert("invariant".to_string());
                    }
                    Some(&(b, Some(i))) => {
                        let inst = &p.blocks[b].insts[i];
                        if !in_loop(inst.machine.offset) {
                            seen.insert("invariant".to_string());
                        } else if inst.name().starts_with("image_bvh") {
                            seen.insert("candidate".to_string());
                        } else if inst.name().starts_with("ds_") {
                            // The walk's stack: a node pointer, which the candidate gives.
                            seen.insert("stack (a node pointer)".to_string());
                        } else {
                            let n = inst.name();
                            if n.starts_with("ds_") || n.contains("load") || n.starts_with("image_") {
                                sops.insert(n.split('_').take(2).collect::<Vec<_>>().join("_"));
                            }
                            work.extend(inst.reads.iter().copied().filter(|r| r.0 != Reg::S(126)));
                        }
                    }
                    Some(&(b, None)) => {
                        let blk = &p.blocks[b];
                        if !in_loop(blk.offset) {
                            seen.insert("invariant".to_string());
                        } else {
                            let ph = blk.phis.iter().find(|ph| ph.value == v).unwrap();
                            // A loop header's join (an argument from later in the loop) is carried
                            // round; any other join, its sources.
                            let back = blk.preds.iter().any(|&q| p.blocks[q].offset >= blk.offset && in_loop(p.blocks[q].offset));
                            if back {
                                seen.insert(match reg {
                                    Reg::V(r) if s.committed.contains(&r) => "committed".to_string(),
                                    Reg::V(r) => format!("carried v{r}"),
                                    Reg::S(r) => format!("carried s{r}"),
                                    other => format!("carried {other:?}"),
                                });
                            }
                            work.extend(ph.args.iter().map(|a| (reg, *a)));
                        }
                    }
                }
            }
            let carried: Vec<&String> = seen.iter().filter(|c| c.starts_with("carried")).collect();
            *carried_n.entry(carried.len()).or_default() += 1;
            for c in &seen {
                let k = if c.starts_with("carried") { "carried (other)".to_string() } else { c.clone() };
                *leaves.entry(k).or_default() += 1;
            }
            for o in &sops {
                *ops.entry(o.clone()).or_default() += 1;
            }
            let lds = false;
            let v = match (carried.is_empty(), lds) {
                (true, false) => "lifts as it is",
                (false, false) => "carried values, no stack",
                (_, true) => "the stack in the slice",
            };
            *verdicts.entry(v.into()).or_default() += 1;
            if why {
                println!("  {name} {:#x}: {v}; {seen:?}; {sops:?}", s.lane_loop.0);
            }
        }
    }
    println!("verdicts: {verdicts:?}");
    println!("sites whose commit slice reaches each kind of value: {leaves:?}");
    println!("sites by how many other carried registers: {carried_n:?}");
    println!("sites whose slice holds each kind of read: {ops:?}");
}

/// Lane F: XLATE_HASHES_DIR=<folder of containers>: each file's stem and its program hash (the
/// translator's, what plan files name).
#[test]
fn program_hashes() {
    let Ok(dir) = std::env::var("XLATE_HASHES_DIR") else { return };
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        if xlate::Container::parse(&bytes).is_ok() {
            println!("{}\t{}", path.file_stem().unwrap().to_string_lossy(), &xlate::name_hash(&bytes)[..16]);
        }
    }
}

/// Lane F: XLATE_PLAIN_LIST_DIR=<folder of containers>, XLATE_PLAIN_LIST_OUT=<file>: every per-lane
/// walk whose plain form plans (`xlate::rtplain::plan`), as `VICTORY_RT_PLAIN` lines with its own
/// hit form and the class it falls in (wave, mask form, status gate) after `#` (game facts: the
/// file goes outside the tree). Prints the count by class.
#[test]
fn plain_form_site_list() {
    let (Ok(dir), Ok(out)) = (std::env::var("XLATE_PLAIN_LIST_DIR"), std::env::var("XLATE_PLAIN_LIST_OUT")) else { return };
    let (mut lines, mut classes) = (String::new(), std::collections::BTreeMap::<String, usize>::new());
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        let list = xlate::gfx10::decode(&native.code).unwrap();
        let hash = &xlate::name_hash(&bytes)[..16];
        for s in &sites {
            let Ok(p) = xlate::rtplain::plan(&list, native.code.len(), s, native.wave64) else { continue };
            let class = format!("wave{} mask {} {}", if native.wave64 { 64 } else { 32 }, match p.mask { xlate::rtplain::Mask::Literal(0xFF) => "0xff", xlate::rtplain::Mask::Literal(_) => "literal", xlate::rtplain::Mask::Sgpr(_) => "sgpr" }, if p.first_hit { "first" } else { "closest" });
            *classes.entry(class.clone()).or_default() += 1;
            lines += &format!("{hash} {:x} {}  # {class}\n", p.first, if p.first_hit { "first" } else { "closest" });
        }
    }
    std::fs::write(&out, format!("# Lane F plain-form walks (game facts), by plain_form_site_list\n{lines}")).unwrap();
    println!("{} walks", lines.lines().count());
    for (c, n) in &classes {
        println!("{n:4} {c}");
    }
}

/// Lane F contracts (`XLATE_CONTRACT_DIR=<containers>`, `XLATE_CONTRACT_OUT=<tsv>`): one row per
/// walk site: program, loop, shape, wave, the instance mask as the site finder and the plain form
/// read it, the plain form's plan (or why not), its hit form, and every title-memory field the
/// walk's loop reads (a load's `or` literal plus its offset: the byte in the node or record; `?`
/// where the base is not an `or`). Game facts: the file goes outside the tree.
#[test]
fn contract_rows() {
    use xlate::gfx10::{Fields, Operand};
    use xlate::ir::Reg;
    let (Ok(dir), Ok(out)) = (std::env::var("XLATE_CONTRACT_DIR"), std::env::var("XLATE_CONTRACT_OUT")) else { return };
    let mut rows = String::from("program\tloop\tshape\twave\tmask\tplain\thit\tfields\tors\n");
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        let list = xlate::gfx10::decode(&native.code).unwrap();
        let hash = &xlate::name_hash(&bytes)[..16];
        let fx = |i: &xlate::gfx10::Instruction| xlate::ir::effects_of(i, native.wave64, native.vgprs);
        for s in &sites {
            let first = s.top_loop.unwrap_or(s.lane_loop).0;
            let range: Vec<&xlate::gfx10::Instruction> = list.iter().filter(|i| i.offset >= first && i.offset < s.exit).collect();
            let mut fields = std::collections::BTreeSet::new();
            // Base offsets made by an `or` with a literal (a field's byte, or a table's start).
            let mut ors = std::collections::BTreeSet::new();
            for i in &range {
                let src = match (i.name(), i.fields(native.wave64)) {
                    (Some("s_or_b32"), Fields::Sop { src, .. }) => src,
                    (Some("v_or_b32"), Fields::Valu(v)) => v.src,
                    _ => continue,
                };
                for o in &src {
                    match *o {
                        Operand::Literal(l) if l < 0x1000 => {
                            ors.insert(l);
                        }
                        Operand::Const(c) if (129..=192).contains(&c) => {
                            ors.insert(u32::from(c) - 128);
                        }
                        _ => {}
                    }
                }
            }
            for (k, i) in range.iter().enumerate() {
                let n = i.name().unwrap_or("");
                let (base, off) = match i.fields(native.wave64) {
                    Fields::Flat { addr: Some(Operand::Vector { reg, .. }), offset, .. } if n.starts_with("global_load") => (Reg::V(reg), i32::from(offset)),
                    Fields::Smem { base: Operand::Scalar { code, .. }, offset, .. } if n.starts_with("s_load_dword") => (Reg::S(code), offset),
                    _ => continue,
                };
                let writer = range[..k].iter().rev().find(|j| fx(j).is_some_and(|(_, w)| w.contains(&base)));
                let lit = writer.and_then(|j| match (j.name(), j.fields(native.wave64)) {
                    (Some("v_or_b32"), Fields::Valu(v)) => v.src.iter().find_map(|o| match *o {
                        Operand::Const(c) if (128..=192).contains(&c) => Some(i32::from(c) - 128),
                        Operand::Literal(l) => Some(l as i32),
                        _ => None,
                    }),
                    (Some("s_or_b32"), Fields::Sop { src, .. }) => src.iter().find_map(|o| match *o {
                        Operand::Const(c) if (128..=192).contains(&c) => Some(i32::from(c) - 128),
                        Operand::Literal(l) => Some(l as i32),
                        _ => None,
                    }),
                    _ => None,
                });
                let dw = n.rsplit("dword").next().and_then(|x| x.trim_start_matches('x').parse::<i32>().ok()).unwrap_or(1);
                for d in 0..dw {
                    fields.insert(match lit {
                        Some(l) => format!("{}", l + off + 4 * d),
                        None => format!("?+{}", off + 4 * d),
                    });
                }
            }
            let plan = xlate::rtplain::plan(&list, native.code.len(), s, native.wave64);
            let mask = match (&s.mask, &plan) {
                (_, Ok(p)) => format!("{:?}", p.mask),
                (m, _) => format!("{m:?}"),
            };
            let (pl, hit) = match &plan {
                Ok(p) => ("ok".to_string(), if p.first_hit { "first" } else { "closest" }),
                Err(w) => (w.to_string(), "-"),
            };
            rows += &format!("{hash}\t{first:#x}\t{:?}\t{}\t{mask}\t{pl}\t{hit}\t{}\t{}\n", s.shape, if native.wave64 { 64 } else { 32 }, fields.into_iter().collect::<Vec<_>>().join(","), ors.iter().map(|o| o.to_string()).collect::<Vec<_>>().join(","));
        }
    }
    std::fs::write(&out, rows).unwrap();
}
