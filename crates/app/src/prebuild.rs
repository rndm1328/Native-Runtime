//! The pipeline prebuild: every pipeline description the runs recorded (`<run>.pipelines.tsv`,
//! or every one in a folder) built into the cache's pipeline library before the game starts.
//!   victory-prebuild <file or folder> ...
//! The environment is the run's (VICTORY_CACHE, VICTORY_SHADERS=engine, VICTORY_ENGINE_CACHE),
//! with VICTORY_MISSING_PROGRAMS=skip and a diag build, so a refused description is counted.

fn main() {
    let mut lists = Vec::new();
    for a in std::env::args_os().skip(1) {
        let p = std::path::PathBuf::from(a);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()).filter(|f| f.to_string_lossy().ends_with(".pipelines.tsv")).collect();
            v.sort();
            lists.extend(v);
        } else {
            lists.push(p);
        }
    }
    if lists.is_empty() {
        eprintln!("victory-prebuild <run>.pipelines.tsv or a folder of them ...");
        std::process::exit(2);
    }
    // gfx's own crates registered as for a run (host's paths, counters and log).
    host::report_crashes();
    let _ = (sys::exports(), mem::exports(), gfx::exports(), shader::exports());
    let (report, ok) = gfx::prebuild(&lists);
    println!("{report}");
    host::log!("{report}");
    if !ok {
        std::process::exit(1);
    }
}
