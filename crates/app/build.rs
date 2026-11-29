fn main() {
    // Leave the game exe's preferred base free (PLAN section 4).
    println!("cargo:rustc-link-arg-bins=/BASE:0x7FF500000000");

    // The Agility SDK (host's build.rs says why and defines the symbols): with
    // VICTORY_AGILITY_SDK set, both programs export them, so `D3D12\` beside the exe is required
    // (without it device creation fails, 0x887E0003). Unset: nothing is exported, as before.
    println!("cargo:rerun-if-env-changed=VICTORY_AGILITY_SDK");
    if std::env::var_os("VICTORY_AGILITY_SDK").is_some() {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
}
