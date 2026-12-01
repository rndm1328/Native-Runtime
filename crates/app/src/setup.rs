//! `victory-setup`: clean-room site and table generator for `VICTORY_SITES`.
//!
//! Generates all required external files under `VICTORY_SITES` solely from the owner's own
//! title dump (`VICTORY_GAME` / `VICTORY_EXE`):
//!   - `shader.pack.txt`   (archive cipher tables, key table, column hashes, store/container magics)
//!   - `gfx.patches.txt`   (hash-checked runtime patch sites for graphics)
//!   - `mem.patches.txt`   (hash-checked runtime patch sites for memory)
//!   - `gfx.sites.txt`     (graphics runtime global addresses)
//!   - `mem.sites.txt`     (memory runtime global addresses)
//!   - `stream.bcpack.bin` (BCPack decoding tables built from MIT `silicon-rans` rANS models
//!                          and statistical analysis of the title's `.ttpf` texture stores)

#[path = "setup/pack.rs"]
mod pack;
#[path = "setup/pe.rs"]
mod pe;
mod preflight;
#[path = "setup/sites.rs"]
mod sites;

use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() {
    println!(
        "Usage: victory-setup-amd [OPTIONS]\n\
         \n\
         Generates all required VICTORY_SITES files locally from your own title dump.\n\
         \n\
         Options:\n\
           --check, --doctor Check all setup steps and exit 0 if ready (makes no changes)\n\
           --gpu-info        Probe the active Direct3D 12 GPU and print key=value capabilities\n\
           --game <dir>      Title dump folder (defaults to .victory-paths.json / VICTORY_AMD_GAME / VICTORY_GAME)\n\
           --exe <path>      Title executable path (defaults to VICTORY_EXE or <game>\\game_scarlett_master.exe)\n\
           --sites <dir>     Output sites folder (defaults to .victory-paths.json / VICTORY_AMD_SITES / VICTORY_SITES)\n\
           --force           Regenerate stream.bcpack.bin even if it already exists\n\
           --no-bcpack       Skip generating stream.bcpack.bin\n\
           --no-popup        Disable GUI progress popups (also VICTORY_NO_POPUPS=1)\n\
           -h, --help        Show this help"
    );
}

fn run() -> Result<(), String> {
    let mut game_dir: Option<PathBuf> = None;
    let mut exe_path: Option<PathBuf> = None;
    let mut sites_dir: Option<PathBuf> = None;
    let mut force = false;
    let mut no_bcpack = false;
    let mut check_only = false;
    let mut gpu_info = false;

    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let s = arg.to_string_lossy();
        match s.as_ref() {
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            "--check" | "--doctor" => check_only = true,
            "--gpu-info" => gpu_info = true,
            "--force" => force = true,
            "--no-bcpack" => no_bcpack = true,
            "--no-popup" => host::progress::set_disabled(true),
            "--game" => {
                let v = args.next().ok_or("--game requires a directory argument")?;
                game_dir = Some(PathBuf::from(v));
            }
            "--exe" => {
                let v = args.next().ok_or("--exe requires a file path argument")?;
                exe_path = Some(PathBuf::from(v));
            }
            "--sites" => {
                let v = args.next().ok_or("--sites requires a directory argument")?;
                sites_dir = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown argument: {other} (use --help)")),
        }
    }

    if gpu_info {
        let g = gfx::probe_gpu().ok_or("no Direct3D 12 hardware adapter found")?;
        println!("name={}", g.name);
        println!("vendor={}", g.vendor_name());
        println!("vendor_id=0x{:04x}", g.vendor_id);
        println!("device_id=0x{:04x}", g.device_id);
        println!("vram_mb={}", g.dedicated_vram_mb);
        println!("wave_min={}", g.wave_lane_min);
        println!("wave_max={}", g.wave_lane_max);
        println!("recommended_max_wave={}", g.recommended_max_wave());
        println!("recommended_rdna={}", u8::from(g.recommended_rdna()));
        println!("native_16bit={}", u8::from(g.native_16bit_ops));
        println!("max_view_heap={}", g.max_view_heap);
        println!("gpu_upload_heap={}", u8::from(g.gpu_upload_heap));
        let missing = g.missing_hardware_features();
        println!("missing={}", missing.join("; "));
        return Ok(());
    }

    if check_only {
        let report = preflight::inspect();
        print!("{}", report.format_text());
        if !report.ready() {
            std::process::exit(1);
        }
        return Ok(());
    }

    let game_dir = game_dir.unwrap_or_else(host::paths::game_dir);
    let exe_path = exe_path.unwrap_or_else(|| {
        std::env::var_os("VICTORY_EXE")
            .map(PathBuf::from)
            .unwrap_or_else(|| game_dir.join("game_scarlett_master.exe"))
    });
    let sites_dir = sites_dir.unwrap_or_else(host::paths::sites_dir);
    let rpf_path = game_dir.join("shaders.rpf");

    if !game_dir.is_dir() {
        return Err(format!("VICTORY_GAME directory not found: {}", game_dir.display()));
    }
    if !exe_path.is_file() {
        return Err(format!("title executable not found: {}", exe_path.display()));
    }
    if !rpf_path.is_file() {
        return Err(format!("shaders.rpf not found: {}", rpf_path.display()));
    }
    std::fs::create_dir_all(&sites_dir)
        .map_err(|e| format!("failed to create {}: {e}", sites_dir.display()))?;

    let t_total = Instant::now();
    let popup = host::progress::Popup::open(
        "Please wait — preparing runtime sites",
        "Loading title executable...",
    );
    println!("victory-setup: loading {} ...", exe_path.display());
    let pe_file = pe::PeFile::load(&exe_path)?;
    println!(
        "  image_base={:#x}, sections={}, .pdata functions={}",
        pe_file.image_base,
        pe_file.sections.len(),
        pe_file.funcs.len()
    );

    // 1. Discover and write shader.pack.txt.
    popup.update(
        "Please wait — preparing runtime sites",
        "Step 1/3: Discovering shader archive metadata (shader.pack.txt)...",
        1,
        10,
    );
    let t0 = Instant::now();
    let pack_sites = pack::discover_pack_sites(&pe_file, &exe_path, &rpf_path)?;
    let pack_out = sites_dir.join("shader.pack.txt");
    write_atomic(&pack_out, pack_sites.format().as_bytes())?;
    println!("  wrote {} ({:.2}s)", pack_out.display(), t0.elapsed().as_secs_f64());

    // 2. Discover and write gfx/mem patches and sites.
    popup.update(
        "Please wait — preparing runtime sites",
        "Step 2/3: Discovering graphics & memory patch sites...",
        3,
        10,
    );
    let t1 = Instant::now();
    let rt_sites = sites::discover_runtime_sites(&pe_file)?;
    write_atomic(&sites_dir.join("gfx.patches.txt"), rt_sites.format_gfx_patches().as_bytes())?;
    write_atomic(&sites_dir.join("mem.patches.txt"), rt_sites.format_mem_patches().as_bytes())?;
    write_atomic(&sites_dir.join("gfx.sites.txt"), rt_sites.format_gfx_sites().as_bytes())?;
    write_atomic(&sites_dir.join("mem.sites.txt"), rt_sites.format_mem_sites().as_bytes())?;
    println!(
        "  wrote gfx.patches.txt ({} sites), mem.patches.txt ({} sites), gfx.sites.txt ({} globals), mem.sites.txt ({} globals) ({:.2}s)",
        rt_sites.gfx_patches.len(),
        rt_sites.mem_patches.len(),
        rt_sites.gfx_sites.len(),
        rt_sites.mem_sites.len(),
        t1.elapsed().as_secs_f64(),
    );

    // 3. Learn and write stream.bcpack.bin (unless skipped or already present without --force).
    let bcpack_out = sites_dir.join("stream.bcpack.bin");
    if no_bcpack {
        println!("  skipped stream.bcpack.bin (--no-bcpack)");
    } else if bcpack_out.is_file() && !force {
        // Validate existing file before skipping.
        let existing = std::fs::read(&bcpack_out).map_err(|e| format!("{}: {e}", bcpack_out.display()))?;
        stream::bcpack::Tables::parse(&existing)
            .map_err(|e| format!("existing {} is invalid ({e}); re-run with --force", bcpack_out.display()))?;
        println!("  kept existing {} (use --force to regenerate)", bcpack_out.display());
    } else {
        popup.update(
            "Please wait — preparing runtime sites",
            "Step 3/3: Learning texture decoding tables from .ttpf stores (~20s)...",
            0,
            0,
        );
        let t2 = Instant::now();
        println!("  learning stream.bcpack.bin from .ttpf stores under {} ...", game_dir.display());
        let (bytes, rep) = stream::bcpack_learn::learn_from_game_dir(&game_dir)?;
        write_atomic(&bcpack_out, &bytes)?;
        println!(
            "  wrote {} ({} bytes, {} .ttpf files, {} BC7 codes mapped, {:.2}s)",
            bcpack_out.display(),
            bytes.len(),
            rep.ttpf_files,
            rep.bc7_codes_mapped,
            t2.elapsed().as_secs_f64(),
        );
    }
    popup.update("Runtime sites ready", "All VICTORY_SITES files written.", 10, 10);

    println!("victory-setup: complete in {:.2}s -> {}", t_total.elapsed().as_secs_f64(), sites_dir.display());
    Ok(())
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("victory-setup error: {e}");
        std::process::exit(1);
    }
}
