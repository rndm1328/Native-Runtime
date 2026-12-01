//! `xlate build <shaders.rpf> --out <cache folder> [--threads N]`: the one-time offline run of the
//! conversion engine (PLAN Decision 9). Every distinct container the game can hand to pipeline
//! creation (the archive's two program files and the exe's own) is translated by its own code,
//! root layout and used-resource tables; per container `<key>.dxil` (validated and signed) and
//! `<key>.bind` (what the host binds, below), and `index.tsv` from the hashes the game asks with
//! to the key, under a first line `engine=container` with the translator's version.
//!
//! The key is the container's own digest (DXBC bytes 4..20, what gfx calls a container's digest).
//!
//! `.bind`, one item per line, fields separated by tabs (the old `HostShader` contract, top of
//! `emit\mod.rs`):
//! - `xlate <version> <source hash>`, `stage <Vs|Ps|Cs|Ms>`
//! - `spaces <user data> <root views> <samplers>`: the register spaces
//! - `user_dwords <n>`: the 32-bit root constants at b0 in the user-data space must cover n
//! - `user <dword> <root parameter> <Constants|Table|...> <dword in the parameter>`: a root
//!   constant's dword is the constant; a table's is the byte offset of its first descriptor in its
//!   heap (descriptor index * 32 for views, * 16 for samplers)
//! - `sampler <n> <filter> <address u v w> <mip bias> <anisotropy> <comparison> <border> <min lod>
//!   <max lod>`: static sampler s<n> in the sampler space
//! - `root_cbv <i>`, `root_srv <i>`, `root_uav <i> <written 0|1>`: root views b/t/u<i> in the root
//!   space, i the title's root parameter index
//! - `table_uav_write <root parameter> <dword>`: a table UAV it stores to (dword u32::MAX: any)
//! - `root_view <table parameter> <constant parameter> <constant dword> <byte offset> <shift>`: a
//!   heap descriptor chosen from root state at bind time
//! - `threads <x> <y> <z>` (compute, mesh: the DXIL's thread group)
//! - descriptors not listed are heap-indexed at the title's own index (both heaps directly
//!   indexed), each view of the kind the program reads it as (module notes of `emit`)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use shader::pack::{Exe, Pack, Sites};


use xlate::cache::{bind, hex, stage_number};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // `xlate list <container.dxbc>`: the container's console code in the engine's own decoder (SP3
    // text, per hardware stage), for comparing with the store program's (`shader-tool dis`).
    if args.get(1).map(String::as_str) == Some("list") && args.len() == 3 {
        if let Err(e) = list(&args[2]) {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        return;
    }
    // `xlate one <container.dxbc> <out stem> [--max-wave N] [--rdna] [--rt-fast-miss] [--no-port-cbv]`:
    // one container as `build` translates it (slot remap and port-5 raw CBVs on by default),
    // validated: <stem>.dxil and <stem>.bind, or why not.
    if args.get(1).map(String::as_str) == Some("one") && args.len() >= 4 {
        let num = |flag: &str, default: u32| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|t| t.parse().ok()).unwrap_or(default);
        xlate::emit::set_host_max_wave(num("--max-wave", 32));
        if args.iter().any(|a| a == "--rdna") {
            xlate::emit::set_host_rdna(true);
        }
        if args.iter().any(|a| a == "--rt-fast-miss") {
            xlate::emit::set_rt_fast_miss(true);
        }
        let port_cbv = !args.iter().any(|a| a == "--no-port-cbv") && std::env::var("VICTORY_PORT_CBV").as_deref() != Ok("0");
        xlate::emit::set_constants_raw(port_cbv);
        xlate::emit::set_slot_remap(true);
        if port_cbv {
            xlate::emit::set_raw_views(xlate::emit::SLOT_STRIDES_COUNT);
        }
        let r = std::fs::read(&args[2]).map_err(|e| e.to_string()).and_then(|c| {
            let mut h = xlate::emit::translate(&c).map_err(|e| e.to_string())?;
            let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref())?;
            v.validate(&mut h.dxil).map_err(|e| format!("validator: {e}"))?;
            std::fs::write(format!("{}.dxil", args[3]), &h.dxil).map_err(|e| e.to_string())?;
            std::fs::write(format!("{}.bind", args[3]), bind(&h, &h.dxil)).map_err(|e| e.to_string())
        });
        match r {
            Ok(()) => println!("ok"),
            Err(e) => {
                println!("not converted: {e}");
                std::process::exit(2);
            }
        }
        return;
    }
    // `xlate cachefiles <container.dxbc> <cache shader folder>`: `xlate::cache_files` with that
    // cache's marker, each file compared with the cache's own (the game process's check).
    // `xlate cachefiles <container> <cache folder> [--write]`: the files `cache_files` makes for
    // it, compared with the cache's; with --write, written there and its list lines appended.
    if args.get(1).map(String::as_str) == Some("cachefiles") && (args.len() == 4 || args.len() == 5 && args[4] == "--write") {
        let write = args.len() == 5;
        let dir = std::path::PathBuf::from(&args[3]);
        let r = std::fs::read(&args[2]).map_err(|e| e.to_string()).and_then(|c| {
            let index = std::fs::read_to_string(dir.join("index.tsv")).map_err(|e| e.to_string())?;
            let marker = index.lines().next().unwrap_or("");
            let files = xlate::cache_files(&c, marker)?;
            let mut differ = 0;
            for (path, bytes) in &files {
                if path.ends_with(".tsv") {
                    print!("{path}: {}", String::from_utf8_lossy(bytes));
                    if write {
                        use std::io::Write;
                        std::fs::OpenOptions::new().append(true).open(dir.join(path)).and_then(|mut f| f.write_all(bytes)).map_err(|e| e.to_string())?;
                    }
                    continue;
                }
                if write {
                    match std::fs::read(dir.join(path)) {
                        Ok(b) if &b == bytes => continue, // (a rectangle stage two programs share)
                        Ok(_) => return Err(format!("{path} is in the cache already, other bytes")),
                        Err(_) => {}
                    }
                    std::fs::write(dir.join(path), bytes).map_err(|e| e.to_string())?;
                    println!("{path}: {} bytes, written", bytes.len());
                    continue;
                }
                let same = std::fs::read(dir.join(path)).is_ok_and(|b| &b == bytes);
                differ += usize::from(!same);
                println!("{path}: {} bytes, {}", bytes.len(), if same { "the cache's" } else { "NOT the cache's" });
            }
            if differ > 0 { Err(format!("{differ} files differ from the cache's")) } else { Ok(()) }
        });
        if let Err(e) = r {
            println!("{e}");
            std::process::exit(2);
        }
        return;
    }
    // `xlate dump <shaders.rpf> <dir>`: every container found, a digest seen before included,
    // as <dir>\<n>.dxbc, with dump.tsv (n, digest, bytes, source, name).
    // `xlate pack <cache shader folder>`: its programs (dxil\, meshpairs\, rectgs\) into one
    // shader.pack, each read back through one open and compared with its file.
    if args.get(1).map(String::as_str) == Some("pack") && args.len() == 3 {
        match pack(std::path::Path::new(&args[2])) {
            Ok(line) => println!("{line}"),
            Err(e) => {
                println!("{e}");
                std::process::exit(2);
            }
        }
        return;
    }
    // `xlate census <rpf> <out.tsv>`: per program, what it expects of each resource it touches
    // (`xlate::census`): key, stage, name, then one `use` line's fields per row.
    if args.get(1).map(String::as_str) == Some("census") && args.len() == 4 {
        let r = containers(&args[2], false).and_then(|list| {
            let t = char::from(9);
            let mut tsv = format!("key{t}stage{t}name{t}use\n");
            // one program's rows, and whether it traced
            let rows = |name: &str, c: &[u8]| -> (String, bool) {
                let key = hex(&c[4..20]);
                let mut s = String::new();
                match xlate::census::uses(c) {
                    Ok((stage, lines)) => {
                        let none = vec!["none".to_string()];
                        for l in if lines.is_empty() { &none } else { &lines } {
                            s += &format!("{key}{t}{stage:?}{t}{name}{t}{l}
");
                        }
                        for l in xlate::census::contract(c).unwrap_or_default().lines() {
                            s += &format!("{key}{t}{stage:?}{t}{name}{t}bind {}
", l.replace(t, " "));
                        }
                        (s, true)
                    }
                    Err(e) => (format!("{key}{t}?{t}{name}{t}failed {e}
"), false),
                }
            };
            let part = list.len().div_ceil(16).max(1);
            let parts: Vec<(String, usize)> = std::thread::scope(|sc| {
                let hs: Vec<_> = list
                    .chunks(part)
                    .map(|ch| sc.spawn(|| ch.iter().map(|(_, n, c)| rows(n, c)).fold((String::new(), 0), |(a, f), (r, ok)| (a + &r, f + !ok as usize))))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            let failed: usize = parts.iter().map(|p| p.1).sum();
            for (p, _) in parts {
                tsv += &p;
            }
            std::fs::write(&args[3], tsv).map_err(|e| e.to_string())?;
            eprintln!("xlate census: {} containers, {failed} not traced", list.len());
            Ok(())
        });
        if let Err(e) = r {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(String::as_str) == Some("dump") && args.len() == 4 {
        let r = containers(&args[2], true).and_then(|list| {
            let dir = std::path::PathBuf::from(&args[3]);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let t = char::from(9);
            let mut tsv = format!("n{t}digest{t}bytes{t}source{t}name
");
            for (n, (src, name, d)) in list.iter().enumerate() {
                std::fs::write(dir.join(format!("{n}.dxbc")), d).map_err(|e| e.to_string())?;
                let digest: String = d[4..20].iter().map(|b| format!("{b:02x}")).collect();
                tsv += &format!("{n}{t}{digest}{t}{}{t}{src}{t}{name}
", d.len());
            }
            std::fs::write(dir.join("dump.tsv"), tsv).map_err(|e| e.to_string())?;
            eprintln!("xlate dump: {} containers", list.len());
            Ok(())
        });
        if let Err(e) = r {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        return;
    }
    let r = match args.get(1).map(String::as_str) {
        Some("build") if args.len() >= 5 && args[3] == "--out" => {
            let num = |flag: &str, default: u32| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|t| t.parse().ok()).unwrap_or(default);
            // What the translation is made for (each changes the output; all in the marker
            // line): the host's widest wave (default 32; pass --max-wave 64 --rdna on AMD RDNA),
            // the view heap's null slot (0: no limit), where raw twins of views start (0: none),
            // the slot-remap table (on unless --no-slot-remap), and renderer port 5 raw CBVs
            // (on unless --no-port-cbv or VICTORY_PORT_CBV=0).
            xlate::emit::set_host_max_wave(num("--max-wave", 32));
            xlate::emit::set_view_heap_limit(num("--view-limit", 0));
            if args.iter().any(|a| a == "--rdna") {
                xlate::emit::set_host_rdna(true);
            }
            if args.iter().any(|a| a == "--rt-fast-miss") {
                xlate::emit::set_rt_fast_miss(true);
            }
            let remap = !args.iter().any(|a| a == "--no-slot-remap");
            xlate::emit::set_slot_remap(remap);
            // Renderer port 5 (port_cbv=1, default on for `xlate build`) reads constant buffers
            // through raw twins on 16-byte lines; under the slot remap those are the table's
            // second run, so they start at its entry count (SLOT_STRIDES_COUNT).
            let port_cbv = !args.iter().any(|a| a == "--no-port-cbv") && std::env::var("VICTORY_PORT_CBV").as_deref() != Ok("0");
            xlate::emit::set_constants_raw(port_cbv);
            let twins = xlate::emit::SLOT_STRIDES_COUNT;
            let raw = num("--raw-views", if remap && port_cbv { twins } else { 0 });
            if remap && raw != 0 && raw != twins {
                eprintln!("xlate: with the slot remap, --raw-views is {twins} or 0");
                std::process::exit(1);
            }
            xlate::emit::set_raw_views(raw);
            build(&args[2], &args[4], num("--threads", 16) as usize)
        }
        // (lane H) `xlate contract <shaders.rpf> --out <tsv> [--threads N] [--max-wave N] [--rdna] [--no-port-cbv]`:
        // the compute programs' contract table (CONTRACTS.md), translated as `build` translates them.
        Some("contract") if args.len() >= 5 && args[3] == "--out" => {
            let num = |flag: &str, default: u32| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|t| t.parse().ok()).unwrap_or(default);
            xlate::emit::set_host_max_wave(num("--max-wave", 32));
            if args.iter().any(|a| a == "--rdna") {
                xlate::emit::set_host_rdna(true);
            }
            let port_cbv = !args.iter().any(|a| a == "--no-port-cbv") && std::env::var("VICTORY_PORT_CBV").as_deref() != Ok("0");
            xlate::emit::set_constants_raw(port_cbv);
            xlate::emit::set_slot_remap(true);
            xlate::emit::set_raw_views(if port_cbv { xlate::emit::SLOT_STRIDES_COUNT } else { 0 });
            contract(&args[2], &args[4], num("--threads", 8) as usize).map(|_| 0)
        }
        // (lane G) `xlate meshfit <native shader cache> --out <cache folder> [--max-wave N] [--rdna] [--no-port-cbv]`:
        // the mesh programs `build` left in misses.tsv for their outputs' size, made per pixel program
        // (`xlate::meshfit`): meshpairs\<mesh>.<pixel>.{ms,ps}.{dxil,bind}, meshpairs.tsv.
        Some("meshfit") if args.len() >= 5 && args[3] == "--out" => {
            let num = |flag: &str, default: u32| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|t| t.parse().ok()).unwrap_or(default);
            xlate::emit::set_host_max_wave(num("--max-wave", 32));
            if args.iter().any(|a| a == "--rdna") {
                xlate::emit::set_host_rdna(true);
            }
            let port_cbv = !args.iter().any(|a| a == "--no-port-cbv") && std::env::var("VICTORY_PORT_CBV").as_deref() != Ok("0");
            xlate::emit::set_constants_raw(port_cbv);
            xlate::emit::set_slot_remap(true);
            if port_cbv {
                xlate::emit::set_raw_views(xlate::emit::SLOT_STRIDES_COUNT);
            }
            meshfit_cmd(&args[2], &args[4]).map(|_| 0)
        }
        _ => Err("usage: xlate build <shaders.rpf> --out <cache folder> [--threads N] [--max-wave N] [--view-limit N] [--raw-views N] [--no-slot-remap] [--no-port-cbv] [--rdna] [--rt-fast-miss]".into()),
    };
    match r {
        Err(e) => {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        // The bar is the whole archive: any miss fails the run.
        Ok(misses) if misses > 0 => {
            eprintln!("xlate: {misses} programs not converted (misses.tsv)");
            std::process::exit(2);
        }
        Ok(_) => {}
    }
}

fn list(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    // A store program (native cache programs\<key>.prog): its code in the same decoder, wave32.
    if path.ends_with(".prog") {
        let p = shader::store::Program::from_bytes(&bytes)?;
        println!("store program, stage slot {} ({} bytes), listed as wave32", p.stage, p.code.len());
        for i in xlate::gfx10::decode(&p.code).map_err(|e| e.to_string())? {
            println!("  {:6x}  {}", i.offset, i.text(false));
        }
        return Ok(());
    }
    let c = xlate::Container::parse(&bytes).map_err(|e| e.to_string())?;
    let part = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).ok_or("no DXIL part")?;
    for p in xlate::native_programs(part.data).map_err(|e| e.to_string())? {
        println!("stage {:?} wave64 {} vgprs {} ({} bytes)", p.stage, p.wave64, p.vgprs, p.code.len());
        for i in xlate::gfx10::decode(&p.code).map_err(|e| e.to_string())? {
            println!("  {:6x}  {}", i.offset, i.text(p.wave64));
        }
    }
    Ok(())
}

/// Every distinct container: (where it came from, its name where the archive gives one, its bytes).
/// `all`: every one found, a digest seen before included (`xlate dump`).
fn containers(rpf: &str, all: bool) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let exe_path = host::paths::exe();
    let exe = Exe::load(&exe_path)?;
    let mut pack = Pack::open(std::path::Path::new(rpf), &exe, &sites)?;
    let wrap = shader::container::Wrap::from_sites(&sites)?;
    let sgd = sites.get("sgd_magic")? as u32;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (i, e) in pack.entries.clone().iter().enumerate() {
        let data = pack.read(e)?;
        if data.get(..4).map(|m| u32::from_le_bytes(m.try_into().unwrap())) != Some(sgd) {
            continue;
        }
        for (o, d) in shader::container::scan(&data, &wrap) {
            if seen.insert(d[4..20].to_vec()) || all {
                out.push((format!("{rpf}@entry{i}+{o:#x}"), shader::container::name_before(&data, o).unwrap_or_default(), d));
            }
        }
    }
    // The exe's own and the title's libraries' (XboxBvhBuilder.dll's structure builders, which
    // the game dispatches: 34 of the programs the old layer's run bound came from there).
    let mut files = vec![exe_path.clone()];
    if let Some(dir) = exe_path.parent() {
        let mut dlls: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("dll")))
            .collect();
        dlls.sort();
        files.extend(dlls);
    }
    for path in files {
        let raw = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file = if path == exe_path { "exe".to_string() } else { path.file_name().unwrap_or_default().to_string_lossy().into_owned() };
        // (plain, and wrapped as in the pack: the exe's memory effects, X-700, hold their
        // programs deflated: the clears and the text programs)
        for (o, d) in shader::container::scan_raw(&raw).into_iter().chain(shader::container::scan(&raw, &wrap)) {
            if seen.insert(d[4..20].to_vec()) || all {
                out.push((format!("{file}+{o:#x}"), String::new(), d));
            }
        }
    }
    Ok(out)
}



/// [`xlate::cachepack`]: the cache's loose programs into its shader.pack (made new), checked.
fn pack(dir: &std::path::Path) -> Result<String, String> {
    use xlate::cachepack::{self, Pack};
    let popup = host::progress::Popup::open("Please wait — preparing shaders", "Scanning translated shader files for shader.pack...");
    let t0 = std::time::Instant::now();
    let loose = cachepack::loose_files(dir);
    let path = dir.join(cachepack::NAME);
    popup.update(
        "Please wait — preparing shaders",
        &format!("Packing {} translated shaders into shader.pack...", loose.len()),
        0,
        0,
    );
    // (streamed: a cache of gigabytes is never all in memory)
    cachepack::write_new(&path, &loose)?;
    let bytes: u64 = loose.iter().map(|(_, f)| std::fs::metadata(f).map_or(0, |m| m.len())).sum();
    let before = cachepack::opens(&path);
    let p = Pack::open(&path)?;
    let mut differ = 0;
    let total = loose.len() as u64;
    for (i, (rel, f)) in loose.iter().enumerate() {
        if i % 512 == 0 {
            popup.update(
                "Please wait — preparing shaders",
                &host::progress::format_progress("Verifying shader.pack", i as u64, total, t0.elapsed().as_secs()),
                i as u64,
                total,
            );
        }
        differ += usize::from(p.get(rel) != std::fs::read(f).ok());
    }
    let opens = cachepack::opens(&path) - before;
    if differ > 0 || p.paths().len() != loose.len() {
        return Err(format!("{}: {differ} of {} programs read back unlike their files ({} in the index)", path.display(), loose.len(), p.paths().len()));
    }
    let size = std::fs::metadata(&path).map_or(0, |m| m.len());
    Ok(format!("{}: {} programs, {} MB of {} MB of files, every one read back as its file through {opens} open, in {:.0} s", path.display(), loose.len(), size >> 20, bytes >> 20, t0.elapsed().as_secs_f64()))
}

/// Returns the number of programs not converted (misses.tsv).
fn build(rpf: &str, out: &str, threads: usize) -> Result<usize, String> {
    let popup = host::progress::Popup::open("Please wait — preparing shaders", "Cleaning stale cache files and loading containers...");
    let t0 = std::time::Instant::now();
    let out = std::path::PathBuf::from(out);
    // Remove any stale shader.pack, translated subdirs, or lists so legacy/orphaned files can never mix in.
    for stale_file in ["shader.pack", "index.tsv", "rectgs.tsv", "quadmask.tsv", "threadcount.tsv", "meshpairs.tsv", "misses.tsv"] {
        let _ = std::fs::remove_file(out.join(stale_file));
    }
    for stale_dir in ["dxil", "meshpairs", "rectgs"] {
        let _ = std::fs::remove_dir_all(out.join(stale_dir));
    }
    let dxil_dir = out.join("dxil");
    std::fs::create_dir_all(&dxil_dir).map_err(|e| e.to_string())?;
    let list = containers(rpf, false)?;
    let total = list.len() as u64;
    eprintln!("xlate: {} distinct containers ({:.0} s)", list.len(), t0.elapsed().as_secs_f64());
    let t_xlate = std::time::Instant::now();
    popup.update(
        "Please wait — preparing shaders",
        &host::progress::format_progress("Translating shaders", 0, total, 0),
        0,
        total,
    );
    let next = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let workers_done = std::sync::atomic::AtomicBool::new(false);
    // (index row, stage, Ok or the reason)
    let rows: Mutex<Vec<(usize, String, String, Result<(), String>)>> = Mutex::new(Vec::new());
    let rects: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    // (pixel key, the quad-mask form's result)
    let quads: Mutex<Vec<(String, Result<(), String>)>> = Mutex::new(Vec::new());
    // (compute key, the thread-count form's result)
    let tcs: Mutex<Vec<(String, Result<(), String>)>> = Mutex::new(Vec::new());
    std::fs::create_dir_all(out.join("rectgs")).map_err(|e| e.to_string())?;
    std::thread::scope(|sc| {
        let watcher = sc.spawn(|| {
            let mut ticks = 0u64;
            while !workers_done.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(250));
                ticks += 1;
                let done = completed.load(Ordering::Relaxed) as u64;
                let elapsed = t_xlate.elapsed().as_secs();
                popup.update(
                    "Please wait — preparing shaders",
                    &host::progress::format_progress("Translating shaders", done, total, elapsed),
                    done,
                    total,
                );
                if ticks % 20 == 0 && total > 0 {
                    let pct = (done.min(total) * 100) / total;
                    eprintln!("xlate: progress {done} / {total} ({pct}%, {elapsed}s)");
                }
            }
        });
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref());
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some((src, _, c)) = list.get(k) else { break };
                        let key = hex(&c[4..20]);
                        let kind = shader::container::kind(c).map_or("?".to_string(), |x| x.0.to_string());
                        // (what an earlier build left of this program goes first: a form it no longer has)
                        for ext in ["dxil", "bind", "qm.dxil", "qm.bind", "tc.dxil", "tc.bind"] {
                            let _ = std::fs::remove_file(dxil_dir.join(format!("{key}.{ext}")));
                        }
                        let made = xlate::cache::make(c, &mut v);
                        let res = made.map(|m| {
                            for (path, bytes) in &m.files {
                                let _ = std::fs::write(out.join(path), bytes);
                            }
                            match m.rect {
                                Some(Ok(gk)) => rects.lock().unwrap().push((key.clone(), gk)),
                                Some(Err(e)) => rects.lock().unwrap().push((key.clone(), format!("-{}{e}", char::from(9)))),
                                None => {}
                            }
                            if let Some(q) = m.quad {
                                quads.lock().unwrap().push((key.clone(), q));
                            }
                            if let Some(q) = m.tc {
                                tcs.lock().unwrap().push((key.clone(), q));
                            }
                        });
                        let _ = src;
                        rows.lock().unwrap().push((k, kind, key, res));
                        completed.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for h in hs {
            let _ = h.join();
        }
        workers_done.store(true, Ordering::Release);
        let _ = watcher.join();
    });
    popup.update("Please wait — preparing shaders", "Finalizing shader index and mesh pairs...", total, total);
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let t = char::from(9);
    let mut rects = rects.into_inner().unwrap();
    rects.sort();
    let made = rects.iter().filter(|r| !r.1.starts_with('-')).count();
    std::fs::write(out.join("rectgs.tsv"), rects.iter().map(|(v, g)| format!("{v}{t}{g}\n")).collect::<String>()).map_err(|e| e.to_string())?;
    let marker = xlate::cache::marker();
    let mut index = format!("{marker}\n");
    index += &format!("key{t}layout_hash{t}stage{t}kind{t}name{t}source{t}result\n");
    let mut misses = format!("key{t}stage{t}name{t}reason\n");
    let mut missed = 0;
    let mut by_kind: std::collections::BTreeMap<String, [usize; 2]> = Default::default();
    // (lane G) mesh programs over D3D12's 32 KiB, made per pixel program (meshpairs.tsv): out of
    // the misses only when every pair the game's store gives them is made
    let mut by_lh: std::collections::HashMap<String, Vec<(String, Vec<u8>)>> = Default::default();
    for (_, _, c) in &list {
        if let Some(h) = shader::container::hash(c) {
            by_lh.entry(hex(&h)).or_default().push((hex(&c[4..20]), c.clone()));
        }
    }
    let over: std::collections::BTreeMap<String, (String, Vec<u8>, String)> = rows
        .iter()
        .filter(|(_, kind, _, res)| kind == "ms" && res.as_ref().is_err_and(|w| w.contains("greater than 32768")))
        .map(|(k, _, key, _)| {
            let c = &list[*k].2;
            (key.clone(), (list[*k].1.clone(), c.clone(), shader::container::hash(c).map_or(String::new(), |h| hex(&h))))
        })
        .collect();
    let native_shader_dir = host::paths::cache_dir().join("shader");
    let (covered, pair_report) = match mesh_pairs(&native_shader_dir, &out, &over, &by_lh) {
        Ok(r) => r,
        Err(e) => {
            let hint = if !native_shader_dir.join("entry0.bin").is_file() {
                " (run `shader-tool extract` into VICTORY_CACHE first, or use scripts/build-cache.ps1)"
            } else {
                ""
            };
            (Default::default(), format!("mesh pairs not made: {e}{hint}\n"))
        }
    };
    let mut reasons: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for (k, kind, key, res) in &rows {
        let (src, name, c) = &list[*k];
        let lh = shader::container::hash(c).map_or("-".to_string(), |h| hex(&h));
        let e = by_kind.entry(kind.clone()).or_default();
        e[0] += 1;
        let result = match res {
            Ok(()) => {
                e[1] += 1;
                "ok".to_string()
            }
            Err(_) if covered.contains_key(key) => {
                e[1] += 1;
                if covered[key] == 0 { "packed".to_string() } else { format!("pairs {}", covered[key]) }
            }
            Err(why) => {
                let r = reasons.entry(format!("{kind}: {why}")).or_insert((0, format!("{key} {name} {src}")));
                r.0 += 1;
                let why = why.replace(['\t', '\n'], " ");
                misses += &format!("{key}{t}{kind}{t}{name}{t}{why}\n");
                missed += 1;
                why
            }
        };
        index += &format!("{key}{t}{lh}{t}{}{t}{kind}{t}{name}{t}{src}{t}{result}\n", stage_number(kind));
    }
    std::fs::write(out.join("index.tsv"), index).map_err(|e| e.to_string())?;
    std::fs::write(out.join("misses.tsv"), &misses).map_err(|e| e.to_string())?;
    // (a second form's list: its tsv, how many made of how many, and the reasons for the rest)
    let form_list = |forms: Mutex<Vec<(String, Result<(), String>)>>| {
        let mut forms = forms.into_inner().unwrap();
        forms.sort_by(|a, b| a.0.cmp(&b.0));
        let made = forms.iter().filter(|q| q.1.is_ok()).count();
        let mut why: std::collections::BTreeMap<String, usize> = Default::default();
        let mut tsv = format!("key{t}result\n");
        for (key, q) in &forms {
            let r = match q {
                Ok(()) => "ok".to_string(),
                Err(w) => {
                    *why.entry(w.clone()).or_default() += 1;
                    w.replace(['\t', '\n'], " ")
                }
            };
            tsv += &format!("{key}{t}{r}\n");
        }
        (tsv, made, forms.len(), why)
    };
    let (qtsv, quad_made, quad_all, quad_why) = form_list(quads);
    std::fs::write(out.join("quadmask.tsv"), qtsv).map_err(|e| e.to_string())?;
    let (ttsv, tc_made, tc_all, tc_why) = form_list(tcs);
    std::fs::write(out.join("threadcount.tsv"), ttsv).map_err(|e| e.to_string())?;
    let mut report = format!("xlate build: {} containers in {:.0} s on {threads} threads\n{marker}\n", rows.len(), t0.elapsed().as_secs_f64());
    for (k, [n, ok]) in &by_kind {
        report += &format!("  {k}: {ok} of {n}\n");
    }
    report += &format!("rect geometry programs: {made} of {} vertex programs\n", rects.len());
    report += &pair_report;
    report += &format!("quad-mask forms of pixel programs (quadmask.tsv): {quad_made} of {quad_all}\n");
    for (why, n) in &quad_why {
        report += &format!("  {n:6}  {why}\n");
    }
    report += &format!("thread-count forms of compute programs (threadcount.tsv): {tc_made} of {tc_all}\n");
    for (why, n) in &tc_why {
        report += &format!("  {n:6}  {why}\n");
    }
    report += "not converted:\n";
    for (why, (n, eg)) in &reasons {
        report += &format!("  {n:6}  {why}  (e.g. {eg})\n");
    }
    // The programs as one file too (gfx reads it where it is there, `xlate::cachepack::read`).
    report += &format!("{}\n", pack(&out)?);
    std::fs::write(out.join("report.txt"), &report).map_err(|e| e.to_string())?;
    print!("{report}");
    print!("misses ({missed}):\n{}", misses.lines().skip(1).map(|l| format!("  {l}\n")).collect::<String>());
    Ok(missed)
}

/// (lane G) `xlate meshfit`: the pair step alone, on a cache `build` made, the containers taken
/// from the native cache (one per layout hash: a diagnostic, `build` is the bar).
fn meshfit_cmd(cache: &str, out: &str) -> Result<(), String> {
    let out = std::path::PathBuf::from(out);
    let cache = std::path::Path::new(cache);
    let t = char::from(9);
    let misses = std::fs::read_to_string(out.join("misses.tsv")).map_err(|e| e.to_string())?;
    let keys: std::collections::BTreeSet<String> = misses
        .lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split(t).collect();
            (f.get(1) == Some(&"ms") && f.get(3).is_some_and(|w| w.contains("greater than 32768"))).then(|| f[0].to_string())
        })
        .collect();
    let index = std::fs::read_to_string(out.join("index.tsv")).map_err(|e| e.to_string())?;
    let mut names = std::collections::HashMap::new();
    let mut hashes = std::collections::BTreeSet::new();
    for l in index.lines().skip(2) {
        let f: Vec<&str> = l.split(t).collect();
        if f.len() > 4 {
            names.insert(f[0].to_string(), f[4].to_string());
            hashes.insert(f[1].to_string());
        }
    }
    let by_lh = xlate::meshfit::cache_containers(cache, &hashes);
    let mut over = std::collections::BTreeMap::new();
    for (lh, cs) in &by_lh {
        for (k, c) in cs {
            if keys.contains(k) {
                over.insert(k.clone(), (names.get(k).cloned().unwrap_or_default(), c.clone(), lh.clone()));
            }
        }
    }
    std::fs::create_dir_all(out.join("dxil")).map_err(|e| e.to_string())?;
    let (covered, report) = mesh_pairs(cache, &out, &over, &by_lh)?;
    print!("{report}");
    println!("covered: {} of {}", covered.len(), keys.len());
    Ok(())
}

/// (lane G) The mesh programs `over` (key -> name, container, layout hash) made per pixel
/// program the store's graphics records draw them with (`xlate::meshfit`), for every container
/// of that pixel program's layout hash (`by_lh`): `out\meshpairs\<mesh>.<pixel>.{ms,ps}.{dxil,bind}`
/// (`ps` only where the pixel program is cut too; pixel `none` for a record with no pixel
/// program) and `out\meshpairs.tsv`. A mesh program no record names takes the packed form as
/// its own `dxil\<key>`. Returns the mesh programs fully made (pair count; 0: packed) and the
/// report's lines.
fn mesh_pairs(
    cache: &std::path::Path,
    out: &std::path::Path,
    over: &std::collections::BTreeMap<String, (String, Vec<u8>, String)>,
    by_lh: &std::collections::HashMap<String, Vec<(String, Vec<u8>)>>,
) -> Result<(std::collections::BTreeMap<String, usize>, String), String> {
    use xlate::meshfit::{Fit, Form, fit, fit_alone, packed, records};
    let t = char::from(9);
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let rec = records(cache, sites.get("store_magic")? as u32)?;
    let dir = out.join("meshpairs");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref())?;
    let mut tsv = format!("mesh{t}pixel{t}form{t}bytes{t}fitted\n");
    let mut table = String::new();
    let mut forms: std::collections::BTreeMap<String, usize> = Default::default();
    let mut covered = std::collections::BTreeMap::new();
    for (mk, (name, ms, mh)) in over {
        let mut row: std::collections::BTreeMap<String, usize> = Default::default();
        let (mut made, mut tried) = (0, 0);
        // (lane D) the view and table lines of each program (`xlate::census::contract`)
        let ms_contract = xlate::census::contract(ms).unwrap_or_default();
        let write = |pk: &str, pc: &[u8], r: Result<Fit, String>, v: &mut xlate::emit::validator::Validator, tsv: &mut String| -> String {
            let r = r.and_then(|mut f| {
                if f.form == Form::Pack {
                    return Err(format!("needs the packed form with its pixel program ({} bytes cut)", f.fitted));
                }
                for (h, s) in [(&mut f.ms, "ms"), (&mut f.ps, "ps")] {
                    if let Some(h) = h {
                        let contract = if s == "ms" { ms_contract.clone() } else { xlate::census::contract(pc).unwrap_or_default() };
                        v.validate(&mut h.dxil).map_err(|e| format!("{s} validator: {}", e.lines().next().unwrap_or("")))?;
                        std::fs::write(dir.join(format!("{mk}.{pk}.{s}.dxil")), &h.dxil).map_err(|e| e.to_string())?;
                        std::fs::write(dir.join(format!("{mk}.{pk}.{s}.bind")), bind(h, &h.dxil) + &contract).map_err(|e| e.to_string())?;
                    }
                }
                Ok(f)
            });
            match r {
                Ok(f) => {
                    *tsv += &format!("{mk}{t}{pk}{t}{:?}{t}{}{t}{}\n", f.form, f.bytes, f.fitted);
                    format!("{:?}", f.form)
                }
                Err(e) => {
                    *tsv += &format!("{mk}{t}{pk}{t}error{t}{}{t}-\n", e.replace([t, '\n'], " "));
                    "error".to_string()
                }
            }
        };
        for (_, ph) in rec.pairs.iter().filter(|(m, _)| m == mh) {
            match by_lh.get(ph) {
                Some(cs) => {
                    for (pk, ps) in cs {
                        tried += 1;
                        let form = write(pk, ps, fit(ms, ps), &mut v, &mut tsv);
                        made += usize::from(form != "error");
                        *row.entry(form).or_default() += 1;
                    }
                }
                None => {
                    tried += 1;
                    *row.entry("pixel container missing".into()).or_default() += 1;
                }
            }
        }
        if rec.alone.contains(mh) {
            tried += 1;
            let form = write("none", &[], fit_alone(ms), &mut v, &mut tsv);
            made += usize::from(form != "error");
            *row.entry(format!("{form} (no pixel program)")).or_default() += 1;
        }
        let unjoined = rec.unjoined.get(mh).copied().unwrap_or(0);
        if unjoined > 0 {
            *row.entry("records whose pixel program is not indexed".into()).or_default() += unjoined;
        }
        if tried == 0 && unjoined == 0 {
            // no graphics record names it: the packed form alone, as its own conversion
            let r = packed(ms).and_then(|(b, mut h)| {
                if b > xlate::meshfit::LIMIT {
                    return Err(format!("packed: {b} bytes"));
                }
                v.validate(&mut h.dxil).map_err(|e| format!("packed validator: {}", e.lines().next().unwrap_or("")))?;
                std::fs::write(out.join("dxil").join(format!("{mk}.dxil")), &h.dxil).map_err(|e| e.to_string())?;
                std::fs::write(out.join("dxil").join(format!("{mk}.bind")), bind(&h, &h.dxil) + &ms_contract).map_err(|e| e.to_string())?;
                Ok(b)
            });
            let form = match &r {
                Ok(b) => {
                    tsv += &format!("{mk}{t}-{t}Packed{t}-{t}{b}\n");
                    covered.insert(mk.clone(), 0);
                    "Packed (no record)".to_string()
                }
                Err(e) => {
                    tsv += &format!("{mk}{t}-{t}error{t}{}{t}-\n", e.replace([t, '\n'], " "));
                    "no record, not packed".to_string()
                }
            };
            *row.entry(form).or_default() += 1;
        } else if made == tried && unjoined == 0 {
            covered.insert(mk.clone(), made);
        }
        for (k, n) in &row {
            *forms.entry(k.clone()).or_default() += n;
        }
        table += &format!("  {mk} {name}: {row:?}\n");
    }
    std::fs::write(out.join("meshpairs.tsv"), &tsv).map_err(|e| e.to_string())?;
    let report = format!(
        "mesh programs over 32 KiB: {}, made for every record of the store's that draws them (or packed, no record): {}; by form {forms:?}; records with a mesh program not indexed: {}\n{table}",
        over.len(),
        covered.len(),
        rec.unknown_mesh
    );
    Ok((covered, report))
}

// ---- Lane H: `xlate contract` (CONTRACTS.md, the compute programs' table) ----

/// `xlate contract <shaders.rpf> --out <tsv> [--threads N]`: for every compute container, what
/// the console program expects (its own code: wave, thread group, LDS, each kind of memory access
/// and atomic, title memory, ray walks) against what the translation gives (its wave form, the
/// DXIL thread group, the `.bind` lines), one row each. Translated as `build` does (wave 32, the
/// slot remap, raw views as the build's marker), not validated (the build validates).
fn contract(rpf: &str, out: &str, threads: usize) -> Result<usize, String> {
    let t0 = std::time::Instant::now();
    let list: Vec<(String, String, Vec<u8>)> = containers(rpf, false)?.into_iter().filter(|(_, _, c)| shader::container::kind(c).is_some_and(|k| k.0 == "cs")).collect();
    eprintln!("xlate contract: {} compute containers ({:.0} s)", list.len(), t0.elapsed().as_secs_f64());
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some((src, name, c)) = list.get(k) else { break };
                let row = contract_row(src, name, c);
                rows.lock().unwrap().push((k, row));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let t = char::from(9);
    let head = [
        "key", "name", "console_wave", "console_threads", "lds_bytes", "translated", "form", "dxil_threads", "threads_status", "wave_status", "lds_status",
        "buffer_loads", "buffer_stores", "buffer_atomics", "computed_buffer_offsets", "largest_buffer_imm_offset", "image_reads", "image_stores", "image_atomics",
        "lds_ops", "lds_atomics", "global_loads", "global_stores", "global_atomics", "scalar_buffer_loads", "barriers", "bvh_tests",
        "title_memory", "rt_registry", "root_srvs", "root_uavs", "table_uav_writes", "root_views", "user_dwords", "error",
    ];
    let mut text = head.join(&t.to_string()) + "\n";
    for (_, r) in &rows {
        text += r;
        text.push('\n');
    }
    std::fs::write(out, text).map_err(|e| format!("{out}: {e}"))?;
    eprintln!("xlate contract: {} rows to {out} in {:.0} s", rows.len(), t0.elapsed().as_secs_f64());
    Ok(rows.len())
}

fn contract_row(_src: &str, name: &str, c: &[u8]) -> String {
    let t = char::from(9);
    let key = hex(&c[4..20]);
    let err = |e: String| format!("{key}{t}{name}{}{t}{}", format!("{t}-").repeat(33), e.replace(['\t', '\n'], " "));
    let native = match xlate::Container::parse(c).map_err(|e| e.to_string()).and_then(|ct| {
        let part = ct.part(xlate::FourCC::DXIL).or(ct.part(xlate::FourCC::ACCC)).ok_or("no DXIL part".to_string())?;
        xlate::native_programs(part.data).map_err(|e| e.to_string())
    }) {
        Ok(v) => match v.into_iter().find(|p| p.stage == xlate::HwStage::Cs) {
            Some(p) => p,
            None => return err("no compute program".into()),
        },
        Err(e) => return err(e),
    };
    let (rsrc2, cthreads) = match &native.io {
        xlate::native::StageIo::Cs(io) => (io.rsrc2, io.threads),
        _ => (0, [0, 0, 0]),
    };
    let lds = (rsrc2 >> 15 & 0x1ff) * 512;
    // The console code's accesses, by kind (the IR's instructions, every block).
    let mut n = std::collections::BTreeMap::<&str, u64>::new();
    let mut imm = 0u32;
    if let Ok(p) = xlate::ir::build(&native.code, native.wave64, native.vgprs) {
        for b in &p.blocks {
            for i in &b.insts {
                let m = i.name();
                let atomic = m.contains("atomic");
                let kind = if m.starts_with("buffer_") || m.starts_with("tbuffer_") {
                    if let xlate::gfx10::Fields::Buffer { offset, offen, idxen, .. } = &i.fields {
                        imm = imm.max(*offset as u32);
                        if *offen || *idxen {
                            *n.entry("computed_buffer_offsets").or_default() += 1;
                        }
                    }
                    if atomic { "buffer_atomics" } else if m.contains("store") { "buffer_stores" } else { "buffer_loads" }
                } else if m.starts_with("image_bvh") {
                    "bvh_tests"
                } else if m.starts_with("image_") {
                    if atomic { "image_atomics" } else if m.contains("store") { "image_stores" } else { "image_reads" }
                } else if m.starts_with("ds_") {
                    let read_write = ["ds_read", "ds_write", "ds_load", "ds_store", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_nop"];
                    if read_write.iter().any(|x| m.starts_with(x)) { "lds_ops" } else { "lds_atomics" }
                } else if m.starts_with("global_") || m.starts_with("flat_") {
                    if atomic { "global_atomics" } else if m.contains("store") { "global_stores" } else { "global_loads" }
                } else if m.starts_with("s_buffer_load") {
                    "scalar_buffer_loads"
                } else if m == "s_barrier" {
                    "barriers"
                } else {
                    continue;
                };
                *n.entry(kind).or_default() += 1;
            }
        }
    }
    // The translation: its form and its .bind lines.
    let _ = xlate::emit::take_form();
    let made = std::panic::catch_unwind(|| xlate::emit::translate(c));
    let form = xlate::emit::take_form();
    let (translated, bindtext, error) = match made {
        Ok(Ok(h)) => ("ok", bind(&h, &h.dxil), String::new()),
        Ok(Err(e)) => ("refused", String::new(), e.to_string()),
        Err(_) => ("panic", String::new(), "translator panic".into()),
    };
    let lines: Vec<Vec<&str>> = bindtext.lines().map(|l| l.split('\t').collect()).collect();
    let field = |k: &str| lines.iter().filter(|l| l[0] == k).map(|l| l[1..].join(",")).collect::<Vec<_>>();
    let dthreads = field("threads").first().cloned().unwrap_or_default();
    let product = |s: &str| s.split(',').filter_map(|x| x.parse::<u32>().ok()).product::<u32>();
    let cprod: u32 = cthreads.iter().product();
    let threads_status = if translated != "ok" {
        "MISMATCH"
    } else if product(&dthreads) == cprod {
        "MATCH"
    } else if product(&dthreads) * 2 == cprod && form.starts_with("two lanes per host lane") {
        "MATCH (two console lanes per host lane)"
    } else {
        "MISMATCH"
    };
    let wave_status = if translated != "ok" {
        "MISMATCH"
    } else if form.contains("APPROXIMATE") {
        "MISMATCH"
    } else if native.wave64 && form.is_empty() {
        "UNKNOWN"
    } else {
        "MATCH"
    };
    // Direct3D 12: 32 KiB of group shared memory a thread group (the console: 64 KiB).
    let lds_status = if lds <= 32768 { "MATCH" } else { "MISMATCH" };
    let srvs = field("root_srv");
    let get = |k: &str| *n.get(k).unwrap_or(&0);
    let cols: Vec<String> = vec![
        key.clone(),
        name.to_string(),
        (if native.wave64 { 64 } else { 32 }).to_string(),
        format!("{}x{}x{}", cthreads[0], cthreads[1], cthreads[2]),
        lds.to_string(),
        translated.to_string(),
        if form.is_empty() { "-".into() } else { form.clone() },
        if dthreads.is_empty() { "-".into() } else { dthreads.replace(',', "x") },
        threads_status.into(),
        wave_status.into(),
        lds_status.into(),
        get("buffer_loads").to_string(),
        get("buffer_stores").to_string(),
        get("buffer_atomics").to_string(),
        get("computed_buffer_offsets").to_string(),
        imm.to_string(),
        get("image_reads").to_string(),
        get("image_stores").to_string(),
        get("image_atomics").to_string(),
        get("lds_ops").to_string(),
        get("lds_atomics").to_string(),
        get("global_loads").to_string(),
        get("global_stores").to_string(),
        get("global_atomics").to_string(),
        get("scalar_buffer_loads").to_string(),
        get("barriers").to_string(),
        get("bvh_tests").to_string(),
        (if field("memory").is_empty() { "no" } else { "yes" }).into(),
        (if srvs.iter().any(|s| s == "249") { "yes" } else { "no" }).into(),
        srvs.join(" "),
        field("root_uav").join(" "),
        field("table_uav_write").len().to_string(),
        field("root_view").len().to_string(),
        field("user_dwords").first().cloned().unwrap_or_default(),
        error.replace(['\t', '\n'], " "),
    ];
    cols.join(&t.to_string())
}
