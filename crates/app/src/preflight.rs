//! Clean-room setup preflight checker shared by `victory-setup --check` and `victory-native`.
//!
//! Verifies every prerequisite file and cache step in order and produces unambiguous
//! `[OK]` / `[MISSING]` / `[STALE]` / `[OPTIONAL]` diagnostics with exact one-line fix commands
//! so both human users and automated agents can immediately see whether any setup step was missed.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Missing,
    Stale,
    Optional,
}

impl Status {
    pub fn tag(self) -> &'static str {
        match self {
            Status::Ok => "[OK]      ",
            Status::Missing => "[MISSING] ",
            Status::Stale => "[STALE]   ",
            Status::Optional => "[OPTIONAL]",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Check {
    pub step: &'static str,
    pub status: Status,
    pub detail: String,
    pub fix: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub config_source: String,
    pub checks: Vec<Check>,
}

impl Report {
    /// Returns `true` when all required setup steps are present (warnings/optional steps allowed).
    pub fn ready(&self) -> bool {
        !self.checks.iter().any(|c| c.status == Status::Missing)
    }

    pub fn missing_count(&self) -> usize {
        self.checks.iter().filter(|c| c.status == Status::Missing).count()
    }

    pub fn stale_count(&self) -> usize {
        self.checks.iter().filter(|c| c.status == Status::Stale).count()
    }

    /// Formats a plain-text checklist easy for both humans and basic LLM models to parse.
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Native-Runtime setup check ({})", self.config_source);
        for c in &self.checks {
            let _ = writeln!(out, "  {} {} — {}", c.status.tag(), c.step, c.detail);
            if let Some(fix) = &c.fix {
                let _ = writeln!(out, "             Fix: {fix}");
            }
        }
        let _ = writeln!(out);
        if self.ready() {
            if self.stale_count() > 0 {
                let _ = writeln!(
                    out,
                    "Result: READY WITH WARNINGS ({} stale cache; rebuild recommended with .\\scripts\\build-cache.ps1 -RtFastMiss)",
                    self.stale_count()
                );
            } else {
                let _ = writeln!(out, "Result: READY TO RUN (.\\scripts\\run.ps1)");
            }
        } else {
            let _ = writeln!(
                out,
                "Result: SETUP INCOMPLETE ({} required step(s) missing).",
                self.missing_count()
            );
            let _ = writeln!(
                out,
                "One-command setup: .\\scripts\\setup.ps1 -GameDir \"<path to your game dump>\""
            );
        }
        out
    }

    /// Concise message suitable for a Win32 alert popup naming only missed steps and fixes.
    #[allow(dead_code)]
    pub fn format_alert(&self) -> String {
        let mut out = String::from("One or more required setup steps have not been completed:\n\n");
        for c in &self.checks {
            if c.status == Status::Missing {
                let _ = writeln!(out, "- {}: {}", c.step, c.detail);
                if let Some(fix) = &c.fix {
                    let _ = writeln!(out, "  Fix: {fix}");
                }
            }
        }
        out.push_str("\nRun from the repository root:\n  .\\scripts\\setup.ps1 -GameDir \"<path to your game dump>\"\n\nSee SETUP.md for the step-by-step guide.");
        out
    }
}

pub const REQUIRED_SITES: &[&str] = &[
    "shader.pack.txt",
    "gfx.patches.txt",
    "mem.patches.txt",
    "gfx.sites.txt",
    "mem.sites.txt",
    "stream.bcpack.bin",
];

/// Inspects the current environment / `.victory-paths.json` setup state.
pub fn inspect() -> Report {
    let config_source = if let Some(p) = host::paths::local_config_path() {
        format!("local config: {}", p.display())
    } else if host::paths::is_configured("VICTORY_GAME") || host::paths::is_configured("VICTORY_SITES") {
        "environment variables".to_string()
    } else {
        "default paths (run .\\scripts\\setup.ps1 -GameDir \"<path>\" to configure)".to_string()
    };

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    inspect_paths(
        &host::paths::game_dir(),
        &host::paths::exe(),
        &host::paths::sites_dir(),
        &host::paths::cache_dir(),
        &host::paths::engine_cache_dir(),
        &host::paths::logs_dir(),
        exe_dir.as_deref(),
        host::AGILITY_SDK_VERSION,
        gfx::engine_cache_expected(),
        config_source,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn inspect_paths(
    game_dir: &Path,
    exe_path: &Path,
    sites_dir: &Path,
    cache_dir: &Path,
    engine_cache_dir: &Path,
    logs_dir: &Path,
    exe_dir: Option<&Path>,
    agility_version: Option<u32>,
    expected_engine: (u32, &str),
    config_source: String,
) -> Report {
    let mut checks = Vec::new();

    // Step 1: Game dump (VICTORY_GAME)
    let rpf = game_dir.join("shaders.rpf");
    if !game_dir.is_dir() {
        checks.push(Check {
            step: "Step 1: Game dump (VICTORY_GAME)",
            status: Status::Missing,
            detail: format!("folder not found: {}", game_dir.display()),
            fix: Some(r#".\scripts\setup.ps1 -GameDir "<path to your game dump>""#.into()),
        });
    } else if !exe_path.is_file() || !rpf.is_file() {
        let mut lacking = Vec::new();
        if !exe_path.is_file() {
            lacking.push(format!("executable ({})", exe_path.display()));
        }
        if !rpf.is_file() {
            lacking.push("shaders.rpf".into());
        }
        checks.push(Check {
            step: "Step 1: Game dump (VICTORY_GAME)",
            status: Status::Missing,
            detail: format!("missing {} in {}", lacking.join(" and "), game_dir.display()),
            fix: Some("Verify VICTORY_GAME points to your extracted game dump folder.".into()),
        });
    } else {
        checks.push(Check {
            step: "Step 1: Game dump (VICTORY_GAME)",
            status: Status::Ok,
            detail: format!("{}", game_dir.display()),
            fix: None,
        });
    }

    // Step 2: Runtime sites (VICTORY_SITES)
    let mut missing_sites = Vec::new();
    let mut bad_bcpack = None;
    for &name in REQUIRED_SITES {
        let p = sites_dir.join(name);
        match std::fs::metadata(&p) {
            Ok(m) if m.is_file() && m.len() > 0 => {
                if name == "stream.bcpack.bin" && m.len() as usize != stream::bcpack::TABLES_SIZE {
                    bad_bcpack = Some(format!(
                        "stream.bcpack.bin has unexpected size {} (expected {})",
                        m.len(),
                        stream::bcpack::TABLES_SIZE
                    ));
                }
            }
            _ => missing_sites.push(name),
        }
    }
    if !sites_dir.is_dir() {
        checks.push(Check {
            step: "Step 2: Runtime sites (VICTORY_SITES)",
            status: Status::Missing,
            detail: format!("folder not found: {}", sites_dir.display()),
            fix: Some(r".\scripts\setup-sites.ps1 (or .\scripts\setup.ps1)".into()),
        });
    } else if !missing_sites.is_empty() {
        checks.push(Check {
            step: "Step 2: Runtime sites (VICTORY_SITES)",
            status: Status::Missing,
            detail: format!("missing {} in {}", missing_sites.join(", "), sites_dir.display()),
            fix: Some(r".\scripts\setup-sites.ps1 (or .\scripts\setup.ps1)".into()),
        });
    } else if let Some(msg) = bad_bcpack {
        checks.push(Check {
            step: "Step 2: Runtime sites (VICTORY_SITES)",
            status: Status::Missing,
            detail: msg,
            fix: Some(r".\scripts\setup-sites.ps1 -Force".into()),
        });
    } else {
        checks.push(Check {
            step: "Step 2: Runtime sites (VICTORY_SITES)",
            status: Status::Ok,
            detail: format!("all 6 files present in {}", sites_dir.display()),
            fix: None,
        });
    }

    // Step 3: Extracted native shader store + raw containers (VICTORY_CACHE)
    let native_shader = cache_dir.join("shader");
    let native_index = native_shader.join("index.tsv");
    let containers_dir = native_shader.join("containers");
    let has_containers = containers_dir.is_dir()
        && std::fs::read_dir(&containers_dir)
            .ok()
            .is_some_and(|mut rd| {
                rd.any(|e| {
                    e.ok()
                        .and_then(|d| d.path().extension().map(|x| x.eq_ignore_ascii_case("dxbc")))
                        .unwrap_or(false)
                })
            });
    if native_index.is_file() && has_containers {
        checks.push(Check {
            step: "Step 3: Extracted shaders (VICTORY_CACHE)",
            status: Status::Ok,
            detail: format!("index.tsv and raw containers present in {}", native_shader.display()),
            fix: None,
        });
    } else {
        checks.push(Check {
            step: "Step 3: Extracted shaders (VICTORY_CACHE)",
            status: Status::Optional,
            detail: format!(
                "missing index.tsv or containers\\*.dxbc under {} (needed for pipeline prebuild)",
                native_shader.display()
            ),
            fix: Some(r".\scripts\build-cache.ps1 -RtFastMiss".into()),
        });
    }

    // Step 4: Offline engine shader cache (VICTORY_ENGINE_CACHE)
    let engine_shader = engine_cache_dir.join("shader");
    let engine_index = engine_shader.join("index.tsv");
    let engine_pack = engine_shader.join("shader.pack");
    match std::fs::read_to_string(&engine_index) {
        Ok(text) => {
            let first = text.lines().next().unwrap_or("");
            let has = |tok: &str| first.split('\t').any(|x| x == tok);
            let field = |prefix: &str| first.split('\t').find_map(|x| x.strip_prefix(prefix));
            if !(has("engine=container") && has("slot_remap=1")) {
                checks.push(Check {
                    step: "Step 4: Engine shader cache (VICTORY_ENGINE_CACHE)",
                    status: Status::Missing,
                    detail: format!(
                        "{} is not an engine=container + slot_remap=1 cache",
                        engine_index.display()
                    ),
                    fix: Some(r".\scripts\build-cache.ps1 -RtFastMiss".into()),
                });
            } else {
                let got_ver = field("xlate=").and_then(|v| v.parse::<u32>().ok());
                let got_src = field("source=");
                let (exp_ver, exp_src) = expected_engine;
                let packed_note = if engine_pack.is_file() { "shader.pack present" } else { "unpacked loose files" };
                if got_ver != Some(exp_ver) || got_src != Some(exp_src) {
                    checks.push(Check {
                        step: "Step 4: Engine shader cache (VICTORY_ENGINE_CACHE)",
                        status: Status::Stale,
                        detail: format!(
                            "cache marker (xlate={}, source={}) differs from current translator (xlate={exp_ver}, source={exp_src}); {packed_note}",
                            got_ver.map_or("?".into(), |v| v.to_string()),
                            got_src.unwrap_or("?"),
                        ),
                        fix: Some(r".\scripts\build-cache.ps1 -RtFastMiss".into()),
                    });
                } else {
                    checks.push(Check {
                        step: "Step 4: Engine shader cache (VICTORY_ENGINE_CACHE)",
                        status: Status::Ok,
                        detail: format!("up to date (xlate={exp_ver}, {packed_note}) in {}", engine_shader.display()),
                        fix: None,
                    });
                }
            }
        }
        Err(_) => {
            checks.push(Check {
                step: "Step 4: Engine shader cache (VICTORY_ENGINE_CACHE)",
                status: Status::Missing,
                detail: format!("not found: {}", engine_index.display()),
                fix: Some(r".\scripts\build-cache.ps1 -RtFastMiss (or .\scripts\setup.ps1)".into()),
            });
        }
    }

    // Step 5: DirectX 12 Agility SDK (only required when binary was built with VICTORY_AGILITY_SDK)
    if let Some(ver) = agility_version {
        let dll = exe_dir.map(|d| d.join("D3D12").join("D3D12Core.dll"));
        if dll.as_ref().is_some_and(|p| p.is_file()) {
            checks.push(Check {
                step: "Step 5: DirectX 12 Agility SDK",
                status: Status::Ok,
                detail: format!("version {ver} staged at {}", dll.unwrap().display()),
                fix: None,
            });
        } else {
            checks.push(Check {
                step: "Step 5: DirectX 12 Agility SDK",
                status: Status::Missing,
                detail: format!(
                    "binary was built with VICTORY_AGILITY_SDK={ver}, but D3D12\\D3D12Core.dll is missing beside the executable"
                ),
                fix: Some(r".\scripts\setup-agility.ps1 -Download".into()),
            });
        }
    } else {
        checks.push(Check {
            step: "Step 5: DirectX 12 runtime",
            status: Status::Ok,
            detail: "using inbox Windows Direct3D 12 (Windows 10 requires VICTORY_AGILITY_SDK + .\\scripts\\setup-agility.ps1)".into(),
            fix: None,
        });
    }

    // Step 6: Optional pipeline prebuild status
    let tsv_count = std::fs::read_dir(logs_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".pipelines.tsv"))
                .count()
        })
        .unwrap_or(0);
    let pipe_dir = cache_dir.join("pipelines");
    let has_warm = pipe_dir.join("warm.marker").is_file()
        || pipe_dir.join("prebuild-made.txt").is_file()
        || std::fs::read_dir(&pipe_dir)
            .ok()
            .is_some_and(|mut rd| {
                rd.any(|e| {
                    e.ok()
                        .and_then(|d| d.path().extension().map(|x| x.eq_ignore_ascii_case("bin")))
                        .unwrap_or(false)
                })
            });
    if has_warm {
        checks.push(Check {
            step: "Step 6: Pipeline prebuild cache",
            status: Status::Ok,
            detail: format!("warm cache present in {} ({tsv_count} recorded list(s))", pipe_dir.display()),
            fix: None,
        });
    } else if tsv_count > 0 {
        checks.push(Check {
            step: "Step 6: Pipeline prebuild cache",
            status: Status::Optional,
            detail: format!("{tsv_count} recorded *.pipelines.tsv list(s) found; prebuilding reduces stutter"),
            fix: Some(r".\scripts\prebuild.ps1".into()),
        });
    } else {
        checks.push(Check {
            step: "Step 6: Pipeline prebuild cache",
            status: Status::Optional,
            detail: "none yet (after your first run records *.pipelines.tsv, run .\\scripts\\prebuild.ps1)".into(),
            fix: None,
        });
    }

    Report { config_source, checks }
}

/// Returns `true` when `victory-native` should run the startup preflight check (skipped for
/// dry-run tests, explicit `VICTORY_SKIP_PREFLIGHT=1`, or test executables outside `VICTORY_GAME`).
#[allow(dead_code)]
pub fn should_check_on_launch() -> bool {
    if std::env::var("VICTORY_SKIP_PREFLIGHT").as_deref() == Ok("1") {
        return false;
    }
    if std::env::var("VICTORY_DRY").as_deref() == Ok("1") {
        return false;
    }
    if let Some(custom_exe) = std::env::var_os("VICTORY_EXE") {
        let exe = PathBuf::from(custom_exe);
        if !exe.starts_with(host::paths::game_dir()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("victory-preflight-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn missing_directories_report_exact_steps_and_fixes() {
        let root = temp_root("missing");
        let rep = inspect_paths(
            &root.join("game"),
            &root.join("game\\game_scarlett_master.exe"),
            &root.join("sites"),
            &root.join("cache"),
            &root.join("engine-cache"),
            &root.join("logs"),
            Some(&root),
            Some(620),
            (2, "abc123"),
            "test".into(),
        );
        assert!(!rep.ready());
        assert_eq!(rep.missing_count(), 4); // game, sites, engine cache, agility dll
        let text = rep.format_text();
        assert!(text.contains("[MISSING]"));
        assert!(text.contains("setup.ps1"));
        assert!(text.contains("setup-agility.ps1"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_layout_passes_and_detects_stale_cache() {
        let root = temp_root("complete");
        let game = root.join("game");
        let sites = root.join("sites");
        let cache = root.join("cache");
        let engine = root.join("engine");
        let logs = root.join("logs");
        std::fs::create_dir_all(&game).unwrap();
        std::fs::create_dir_all(&sites).unwrap();
        std::fs::create_dir_all(cache.join("shader\\containers")).unwrap();
        std::fs::create_dir_all(engine.join("shader")).unwrap();
        std::fs::create_dir_all(&logs).unwrap();

        let exe = game.join("game_scarlett_master.exe");
        std::fs::write(&exe, b"MZ").unwrap();
        std::fs::write(game.join("shaders.rpf"), b"RPF").unwrap();
        for &f in REQUIRED_SITES {
            if f == "stream.bcpack.bin" {
                std::fs::write(sites.join(f), vec![0u8; stream::bcpack::TABLES_SIZE]).unwrap();
            } else {
                std::fs::write(sites.join(f), b"ok\n").unwrap();
            }
        }
        std::fs::write(cache.join("shader\\index.tsv"), b"key\n").unwrap();
        std::fs::write(cache.join("shader\\containers\\a.dxbc"), b"DXBC").unwrap();
        std::fs::write(
            engine.join("shader\\index.tsv"),
            "engine=container\txlate=2\tsource=deadbeef\tslot_remap=1\n",
        )
        .unwrap();
        std::fs::write(engine.join("shader\\shader.pack"), b"PACK").unwrap();

        let ok = inspect_paths(&game, &exe, &sites, &cache, &engine, &logs, Some(&root), None, (2, "deadbeef"), "test".into());
        assert!(ok.ready());
        assert_eq!(ok.stale_count(), 0);
        assert!(ok.format_text().contains("READY TO RUN"));

        let stale = inspect_paths(&game, &exe, &sites, &cache, &engine, &logs, Some(&root), None, (2, "newsource"), "test".into());
        assert!(stale.ready());
        assert_eq!(stale.stale_count(), 1);
        assert!(stale.format_text().contains("[STALE]"));

        // Corrupt stream.bcpack.bin size should flag Step 2 as missing.
        std::fs::write(sites.join("stream.bcpack.bin"), b"short").unwrap();
        let bad = inspect_paths(&game, &exe, &sites, &cache, &engine, &logs, Some(&root), None, (2, "deadbeef"), "test".into());
        assert!(!bad.ready());
        assert!(bad.format_alert().contains("stream.bcpack.bin"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
