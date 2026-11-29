// SHADER_SRC_HASH: a hash of every source file of the crate, so a cache of the lifter's
// refusals can tell that the code it came from has changed.
fn main() {
    let mut files = vec![];
    let mut dirs = vec![std::path::PathBuf::from("src")];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut h = 0xcbf29ce484222325u64;
    for f in &files {
        for b in f.to_string_lossy().bytes().chain(std::fs::read(f).unwrap()) {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rustc-env=SHADER_SRC_HASH={h:016x}");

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
