//! The program. Nothing lives here: it hands every crate's import table to `host`.
//!
//! With `--prebuild <file or folder> ...` as its first argument, it runs the pipeline prebuild
//! inside this exact executable so driver-managed shader caches keyed by executable basename
//! (such as AMD's DxcCache) are warmed for this runner directly.

fn run_prebuild(args: impl Iterator<Item = std::ffi::OsString>) -> ! {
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
        eprintln!("victory-native --prebuild <run>.pipelines.tsv or a folder of them ...");
        std::process::exit(2);
    }
    host::report_crashes();
    let _ = (sys::exports(), mem::exports(), gfx::exports(), shader::exports());
    let (report, ok) = gfx::prebuild(&lists);
    println!("{report}");
    host::log!("{report}");
    std::process::exit(if ok { 0 } else { 1 });
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|a| a == "--prebuild") {
        run_prebuild(args);
    }
    host::run(&[sys::exports(), mem::exports(), gfx::exports(), shader::exports(), rt::exports(), stream::exports()])
}
