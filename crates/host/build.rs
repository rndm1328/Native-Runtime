fn main() {
    // The probe must leave the mapped exe's preferred base free, as the program does.
    println!("cargo:rustc-link-arg-bin=probe=/BASE:0x7FF500000000");

    // The Agility SDK, for a Windows whose own Direct3D 12 has no enhanced barriers (Windows 10).
    // With VICTORY_AGILITY_SDK=<D3D12SDKVersion> at build time (620 for package 1.620.x: the
    // package's minor number), host defines the two symbols Direct3D 12 reads from the process's
    // main exe: the version, and `D3D12\` beside the exe for D3D12Core.dll and d3d12SDKLayers.dll.
    // An exe exports them by linking with `/EXPORT:D3D12SDKVersion,DATA /EXPORT:D3D12SDKPath,DATA`
    // (app's programs and the test programs of the crates that make devices: their build.rs);
    // the export pulls the definition in from host (a test file that names no crate of ours says
    // `extern crate host;`, or host is not linked and the export is unresolved, LNK2001). Unset
    // (the default): nothing is defined or
    // exported, and the system's Direct3D 12 is used exactly as before.
    println!("cargo:rerun-if-env-changed=VICTORY_AGILITY_SDK");
    let code = match std::env::var("VICTORY_AGILITY_SDK") {
        Ok(v) => {
            let version: u32 = v.trim().parse().expect("VICTORY_AGILITY_SDK is the D3D12SDKVersion, a number such as 620");
            format!(
                "/// Read by Direct3D 12 from the main exe: the Agility SDK version in `D3D12\\\\`.\n\
                 #[allow(non_upper_case_globals)]\n\
                 #[no_mangle]\n\
                 #[used]\n\
                 pub static D3D12SDKVersion: u32 = {version};\n\
                 /// A `const char*`, as Direct3D 12 reads it.\n\
                 #[repr(transparent)]\n\
                 pub struct AgilityPath(*const u8);\n\
                 // SAFETY: points at a static string that is never written.\n\
                 unsafe impl Sync for AgilityPath {{}}\n\
                 /// The folder of D3D12Core.dll, relative to the exe, with its trailing slash.\n\
                 #[allow(non_upper_case_globals)]\n\
                 #[no_mangle]\n\
                 #[used]\n\
                 pub static D3D12SDKPath: AgilityPath = AgilityPath(b\".\\\\D3D12\\\\\\0\".as_ptr());\n\
                 /// Compile-time `VICTORY_AGILITY_SDK` version embedded in this binary.\n\
                 pub const AGILITY_SDK_VERSION: Option<u32> = Some({version});\n"
            )
        }
        Err(_) => "/// Compile-time `VICTORY_AGILITY_SDK` version embedded in this binary.\npub const AGILITY_SDK_VERSION: Option<u32> = None;\n".to_string(),
    };
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("agility.rs");
    std::fs::write(out, code).unwrap();
}
