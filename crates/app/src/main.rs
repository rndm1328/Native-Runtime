//! The runner binary (`victory-native`): hands every crate's import table to `host`, or with
//! `--prebuild <file or folder> ...` as its first argument runs the pipeline prebuild inside
//! this executable so driver-managed shader caches keyed by executable basename (such as AMD's
//! DxcCache) are warmed for this runner directly.

mod prebuild_cli;

fn main() {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|a| a == "--prebuild") {
        prebuild_cli::run("victory-native --prebuild", args);
    }
    host::run(&[sys::exports(), mem::exports(), gfx::exports(), shader::exports(), rt::exports(), stream::exports()])
}
