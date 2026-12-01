//! Shared CLI helper for `victory-native-amd --prebuild` and `victory-prebuild-amd`.

pub(crate) fn run(program: &str, args: impl Iterator<Item = std::ffi::OsString>) -> ! {
    let mut lists = Vec::new();
    for a in args {
        let p = std::path::PathBuf::from(a);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(&p)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.to_string_lossy().ends_with(".pipelines.tsv"))
                .collect();
            v.sort();
            lists.extend(v);
        } else {
            lists.push(p);
        }
    }
    if lists.is_empty() {
        eprintln!("{program} <run>.pipelines.tsv or a folder of them ...");
        std::process::exit(2);
    }
    // gfx's own crates registered as for a run (host's paths, counters and log).
    host::report_crashes();
    let _ = (sys::exports(), mem::exports(), gfx::exports(), shader::exports());
    let (report, ok) = gfx::prebuild(&lists);
    println!("{report}");
    host::log!("{report}");
    std::process::exit(if ok { 0 } else { 1 });
}
