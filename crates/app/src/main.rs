//! The runner binary (`victory-native-amd`): validates setup preflight, hands every crate's import
//! table to `host`, or with `--prebuild <file or folder> ...` runs the pipeline prebuild inside
//! this executable so driver-managed shader caches keyed by executable basename (such as AMD's
//! `DxcCache` and Adrenalin profiles) stay completely exclusive to this fork and never collide
//! with legacy `victory-native.exe` installations.
//!
//! Additional utility flags:
//!   - `--check` / `--doctor`: print setup status checklist and exit `0` if ready, `1` if missing steps.
//!   - `--help` / `-h`: print runner options.

mod prebuild_cli;
mod preflight;

fn usage() {
    println!(
        "Usage: victory-native-amd [OPTIONS]\n\
         \n\
         Runs the hosted title, or performs setup/prebuild tasks:\n\
           (no runner flag)               Preflight check and launch the title (prefer .\\scripts\\run.ps1)\n\
           --check, --doctor              Check all required setup files/caches and exit 0 if ready\n\
           --prebuild <file or folder>... Warm recorded *.pipelines.tsv into the pipeline cache\n\
           -h, --help                     Show this help\n\
         \n\
         First-time setup (mandatory fresh installation; legacy Victory caches are incompatible):\n\
           .\\scripts\\setup.ps1 -GameDir \"<path to your game dump>\"\n\
         \n\
         Environment: set VICTORY_NO_POPUPS=1 to disable progress/alert popups."
    );
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    match args.next().as_deref().and_then(|a| a.to_str()) {
        Some("--prebuild") => prebuild_cli::run("victory-native-amd --prebuild", args),
        Some("--check" | "--doctor") => {
            let report = preflight::inspect();
            print!("{}", report.format_text());
            std::process::exit(if report.ready() { 0 } else { 1 });
        }
        Some("-h" | "--help") => {
            usage();
            std::process::exit(0);
        }
        _ => {}
    }

    if preflight::should_check_on_launch() {
        let report = preflight::inspect();
        if !report.ready() {
            eprint!("{}", report.format_text());
            host::progress::alert_error("Native-Runtime-AMD: Setup Incomplete", &report.format_alert());
            std::process::exit(2);
        }
        if report.stale_count() > 0 {
            eprintln!("victory-native-amd warning: engine shader cache is from an older crates/xlate revision (rebuild with .\\scripts\\build-cache.ps1 -RtFastMiss)");
        }
        host::progress::startup_open(
            "Please wait — starting game",
            "Loading shaders & initializing Direct3D 12 (closes on first frame)...",
        );
    }

    host::run(&[sys::exports(), mem::exports(), gfx::exports(), shader::exports(), rt::exports(), stream::exports()])
}
