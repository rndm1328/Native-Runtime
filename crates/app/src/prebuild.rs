//! The standalone pipeline prebuild (`victory-prebuild-amd`): delegates to `prebuild_cli`.
//! Prefer `victory-native-amd --prebuild` on adapters whose driver shader cache is keyed by
//! executable basename (such as AMD's DxcCache).

mod prebuild_cli;

fn main() {
    prebuild_cli::run("victory-prebuild-amd", std::env::args_os().skip(1));
}
