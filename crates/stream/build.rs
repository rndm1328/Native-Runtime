fn main() {
    // The Agility SDK for this crate's test programs (they make Direct3D 12 devices on WARP): with
    // VICTORY_AGILITY_SDK set, they export host's two symbols, so `D3D12\` (and, for enhanced
    // barriers on WARP, a d3d10warp.dll of that SDK's line) must sit beside each test exe.
    // Unset: nothing is exported, as before. (A library links only in its test programs.)
    println!("cargo:rerun-if-env-changed=VICTORY_AGILITY_SDK");
    if std::env::var_os("VICTORY_AGILITY_SDK").is_some() {
        println!("cargo:rustc-link-arg=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg=/EXPORT:D3D12SDKPath,DATA");
    }
}
