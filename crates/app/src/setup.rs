//! `victory-setup`: clean-room site generator for `VICTORY_SITES`.
//!
//! Generates the 5 external site/patch files under `VICTORY_SITES` from the owner's own
//! title dump (`VICTORY_GAME` / `VICTORY_EXE`):
//!   - `shader.pack.txt`   (archive cipher tables, key table, column hashes, store/container magics)
//!   - `gfx.patches.txt`   (hash-checked runtime patch sites for graphics)
//!   - `mem.patches.txt`   (hash-checked runtime patch sites for memory)
//!   - `gfx.sites.txt`     (graphics runtime global addresses)
//!   - `mem.sites.txt`     (memory runtime global addresses)
//!
//! Note: `stream.bcpack.bin` is not generated; users must supply their own copy under `VICTORY_SITES`.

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
         Generates the 5 VICTORY_SITES patch/site files locally from your own title dump.\n\
         (Users must supply their own copy of stream.bcpack.bin in VICTORY_SITES.)\n\
         \n\
         Options:\n\
           --check, --doctor Check all setup steps and exit 0 if ready (makes no changes)\n\
           --gpu-info        Probe the active Direct3D 12 GPU and print key=value capabilities\n\
           --game <dir>      Title dump folder (defaults to .victory-paths.json / VICTORY_AMD_GAME / VICTORY_GAME)\n\
           --exe <path>      Title executable path (defaults to VICTORY_EXE or <game>\\game_scarlett_master.exe)\n\
           --sites <dir>     Output sites folder (defaults to .victory-paths.json / VICTORY_AMD_SITES / VICTORY_SITES)\n\
           --no-popup        Disable GUI progress popups (also VICTORY_NO_POPUPS=1)\n\
           -h, --help        Show this help"
    );
}

fn run() -> Result<(), String> {
    let mut game_dir: Option<PathBuf> = None;
    let mut exe_path: Option<PathBuf> = None;
    let mut sites_dir: Option<PathBuf> = None;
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
            "--force" | "--no-bcpack" => {} // kept as no-op flags for script compatibility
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
        println!("uav_of_depth_stencil={}", u8::from(g.uav_of_depth_stencil));
        println!("d32s8_interleaved={}", u8::from(g.d32s8_interleaved));
        println!("uav_of_d32s8_planar={}", u8::from(g.uav_of_d32s8_planar));
        println!(
            "async_commands={} ({})",
            g.async_commands_impl,
            match g.async_commands_impl {
                2 => "native",
                1 => "fallback",
                _ => "none",
            }
        );
        println!("tight_alignment_tier={}", g.tight_alignment_tier);
        println!("byte_offset_views={}", u8::from(g.byte_offset_views));
        println!("ser_actually_reorders={}", u8::from(g.ser_actually_reorders));
        println!("tiled_resources_tier={}", g.tiled_resources_tier);
        // WS5.6: ExecuteTileMappings requires TiledResourcesTier >= 5 and the
        // D3D12_FEATURE_EXECUTE_TILE_MAPPINGS query, which is not yet exposed in the
        // current windows (0.62.2) / D3D12 SDK bindings (do not guess unpublished constants).
        println!("execute_tile_mappings_tier5={}", u8::from(g.tiled_resources_tier >= 5));
        println!(
            "execute_tile_mappings_feature=unavailable (D3D12_FEATURE_EXECUTE_TILE_MAPPINGS not exposed in windows 0.62.2 / current SDK bindings)"
        );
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
        "Step 1/2: Discovering shader archive metadata (shader.pack.txt)...",
        2,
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
        "Step 2/2: Discovering graphics & memory patch sites...",
        6,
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

    // 3. Validate user-supplied stream.bcpack.bin if present; otherwise remind the user.
    let bcpack_out = sites_dir.join("stream.bcpack.bin");
    if bcpack_out.is_file() {
        let existing = std::fs::read(&bcpack_out).map_err(|e| format!("{}: {e}", bcpack_out.display()))?;
        stream::bcpack::Tables::parse(&existing)
            .map_err(|e| format!("{} is invalid ({e}); replace it with your own valid copy of stream.bcpack.bin", bcpack_out.display()))?;
        println!("  found valid user-supplied {}", bcpack_out.display());
    } else {
        println!(
            "  note: stream.bcpack.bin is not generated — place your own copy at {} before launching",
            bcpack_out.display()
        );
    }
    popup.update("Runtime sites ready", "Generated VICTORY_SITES files written.", 10, 10);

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
