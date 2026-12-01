//! Where things outside the tree live. Nothing game-derived is ever in this repository:
//! patch sites, hashes, addresses and constant tables carried over as data are files under the
//! sites folder, loaded at run time.
//!
//! To prevent cross-pollination from any legacy Victory / upstream Native-Runtime installation on
//! the same PC, path lookup follows strict per-app isolation precedence:
//!   1. App-exclusive environment variable `VICTORY_AMD_<KEY>` (e.g. `VICTORY_AMD_ENGINE_CACHE`).
//!   2. Local git-ignored `.victory-paths.json` written by `scripts/setup.ps1` (beats any global
//!      legacy `VICTORY_*` environment variables unless `VICTORY_USE_ENV=1` is set).
//!   3. Legacy `VICTORY_<KEY>` environment variable (used when `.victory-paths.json` is absent,
//!      under `cfg!(test)`, or when `VICTORY_USE_ENV=1`).
//!   4. Isolated app-local default under `<repo>\.victory-work\<subdir>` (never reads any legacy
//!      external Victory path).

use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const LOCAL_CONFIG_NAME: &str = ".victory-paths.json";
pub const LOCAL_WORK_DIR_NAME: &str = ".victory-work";

/// Maps a standard `VICTORY_<SUFFIX>` key to this fork's exclusive `VICTORY_AMD_<SUFFIX>` key.
pub fn amd_env_name(var: &str) -> Option<String> {
    var.strip_prefix("VICTORY_").map(|suffix| format!("VICTORY_AMD_{suffix}"))
}

/// Parses a flat JSON object of `"KEY": "VALUE"` string pairs (handling standard escapes like `\\`).
fn parse_flat_json(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    let parse_string = |i: &mut usize| -> Option<String> {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
        if bytes.get(*i) != Some(&b'"') {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            match bytes[*i] {
                b'"' => {
                    *i += 1;
                    return Some(out);
                }
                b'\\' => {
                    *i += 1;
                    let esc = *bytes.get(*i)?;
                    *i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => out.push(other as char),
                    }
                }
                other => {
                    out.push(other as char);
                    *i += 1;
                }
            }
        }
        None
    };

    while i < bytes.len() {
        if bytes[i] == b'"' {
            let Some(key) = parse_string(&mut i) else { break };
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if bytes.get(i) == Some(&b':') {
                i += 1;
                if let Some(val) = parse_string(&mut i) {
                    if !val.trim().is_empty() {
                        map.insert(key, val);
                    }
                    continue;
                }
            }
        } else {
            i += 1;
        }
    }
    map
}

fn is_workspace_root(dir: &Path) -> bool {
    let manifest = dir.join("Cargo.toml");
    manifest.is_file()
        && std::fs::read_to_string(manifest)
            .is_ok_and(|s| s.lines().any(|l| l.trim() == "[workspace]"))
}

fn find_repo_root() -> Option<PathBuf> {
    let mut fallback: Option<PathBuf> = None;
    let starts = [env::current_dir().ok(), env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf))];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            if dir.join(LOCAL_CONFIG_NAME).is_file() {
                return Some(dir.to_path_buf());
            }
            if fallback.is_none() && is_workspace_root(dir) {
                fallback = Some(dir.to_path_buf());
            }
        }
    }
    fallback.or_else(|| env::current_dir().ok())
}

fn find_local_config() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    let starts = [env::current_dir().ok(), env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf))];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            let p = dir.join(LOCAL_CONFIG_NAME);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn local_config() -> &'static (Option<PathBuf>, HashMap<String, String>) {
    static CFG: OnceLock<(Option<PathBuf>, HashMap<String, String>)> = OnceLock::new();
    CFG.get_or_init(|| {
        if let Some(path) = find_local_config() {
            let map = std::fs::read_to_string(&path)
                .map(|t| parse_flat_json(&t))
                .unwrap_or_default();
            (Some(path), map)
        } else {
            (None, HashMap::new())
        }
    })
}

/// Isolated default work directory for this checkout (`<repo>\.victory-work`).
pub fn default_work_root() -> PathBuf {
    if let Some(cfg) = local_config_path().and_then(Path::parent) {
        return cfg.join(LOCAL_WORK_DIR_NAME);
    }
    find_repo_root()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(LOCAL_WORK_DIR_NAME)
}

/// Path to the active `.victory-paths.json` file if one was discovered.
pub fn local_config_path() -> Option<&'static Path> {
    local_config().0.as_deref()
}

fn non_empty_env(name: &str) -> Option<PathBuf> {
    env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Pure precedence helper (tested directly without mutating global env):
/// `VICTORY_AMD_*` > (if `use_env`: legacy `VICTORY_*` > config; else: config > legacy `VICTORY_*`).
fn resolve_with(
    amd_env: Option<PathBuf>,
    config_val: Option<&str>,
    legacy_env: Option<PathBuf>,
    use_env: bool,
) -> Option<PathBuf> {
    if amd_env.is_some() {
        return amd_env;
    }
    let cfg = config_val.filter(|s| !s.trim().is_empty()).map(PathBuf::from);
    if use_env {
        legacy_env.or(cfg)
    } else {
        cfg.or(legacy_env)
    }
}

fn lookup(var: &str) -> Option<PathBuf> {
    let amd = amd_env_name(var).and_then(|k| non_empty_env(&k));
    let cfg = local_config().1.get(var).map(String::as_str);
    let legacy = non_empty_env(var);
    let use_env = env::var("VICTORY_USE_ENV").as_deref() == Ok("1");
    resolve_with(amd, cfg, legacy, use_env)
}

fn from_env(var: &str, default_subdir: &str) -> PathBuf {
    lookup(var).unwrap_or_else(|| default_work_root().join(default_subdir))
}

/// Returns `true` when `var` is configured via `VICTORY_AMD_*`, `.victory-paths.json`, or `VICTORY_*`.
pub fn is_configured(var: &str) -> bool {
    lookup(var).is_some()
}

/// The owner's dump: the exe, its DLLs and packs. `VICTORY_AMD_GAME` / `.victory-paths.json` / `VICTORY_GAME`.
pub fn game_dir() -> PathBuf {
    from_env("VICTORY_GAME", "game")
}

/// The game's exe. `VICTORY_AMD_EXE` / `.victory-paths.json` / `VICTORY_EXE` overrides.
pub fn exe() -> PathBuf {
    lookup("VICTORY_EXE").unwrap_or_else(|| game_dir().join("game_scarlett_master.exe"))
}

/// Game-derived data our code loads at run time: one file per crate, named
/// `<crate>.<what>.txt` or `.bin`.
pub fn sites_dir() -> PathBuf {
    from_env("VICTORY_SITES", "sites")
}

/// Run logs and scorecards.
pub fn logs_dir() -> PathBuf {
    from_env("VICTORY_LOGS", "logs")
}

/// Storage the game writes as its own: the console's persistent local storage and saves.
pub fn storage_dir() -> PathBuf {
    from_env("VICTORY_STORAGE", "storage")
}

/// Exclusive shader override folder for this fork (`<mods>\shaders\<key>.dxil` / `.hlsl`).
pub fn mods_dir() -> PathBuf {
    from_env("VICTORY_MODS", "mods")
}

/// Disk caches (extracted shader store, scoped pipeline libraries).
pub fn cache_dir() -> PathBuf {
    from_env("VICTORY_CACHE", "cache")
}

/// Exclusive engine shader cache root (`VICTORY_AMD_ENGINE_CACHE` / `.victory-paths.json` / `VICTORY_ENGINE_CACHE`).
pub fn engine_cache_dir() -> PathBuf {
    lookup("VICTORY_ENGINE_CACHE").unwrap_or_else(|| default_work_root().join("engine-cache"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flat_json_reads_escaped_windows_paths() {
        let json = "{\r\n  \"VICTORY_GAME\": \"D:\\\\Games\\\\My Dump\",\r\n  \"VICTORY_SITES\": \"E:\\\\work\\\\sites\",\r\n  \"EMPTY\": \"\"\r\n}\r\n";
        let map = parse_flat_json(json);
        assert_eq!(map.get("VICTORY_GAME").map(String::as_str), Some(r"D:\Games\My Dump"));
        assert_eq!(map.get("VICTORY_SITES").map(String::as_str), Some(r"E:\work\sites"));
        assert!(!map.contains_key("EMPTY"));
    }

    #[test]
    fn isolation_precedence_blocks_legacy_global_env_when_local_config_exists() {
        assert_eq!(amd_env_name("VICTORY_ENGINE_CACHE").as_deref(), Some("VICTORY_AMD_ENGINE_CACHE"));
        // .victory-paths.json beats legacy VICTORY_* by default so legacy Victory apps cannot cross-pollinate.
        assert_eq!(
            resolve_with(None, Some(r"E:\amd\engine-cache"), Some(PathBuf::from(r"C:\legacy\cache")), false),
            Some(PathBuf::from(r"E:\amd\engine-cache"))
        );
        // VICTORY_AMD_* overrides .victory-paths.json.
        assert_eq!(
            resolve_with(Some(PathBuf::from(r"F:\override")), Some(r"E:\amd\engine-cache"), Some(PathBuf::from(r"C:\legacy\cache")), false),
            Some(PathBuf::from(r"F:\override"))
        );
        // Explicit VICTORY_USE_ENV=1 lets legacy VICTORY_* override .victory-paths.json.
        assert_eq!(
            resolve_with(None, Some(r"E:\amd\engine-cache"), Some(PathBuf::from(r"C:\legacy\cache")), true),
            Some(PathBuf::from(r"C:\legacy\cache"))
        );
        // Default work root never points to any hardcoded external legacy directory.
        let root = default_work_root();
        assert!(root.ends_with(LOCAL_WORK_DIR_NAME));
        assert!(!root.to_string_lossy().contains("Victory 30FPS Playable"));
        // Workspace root discovery finds the repo root (containing `[workspace]`), not a member crate.
        let repo = find_repo_root().expect("repo root");
        assert!(is_workspace_root(&repo), "expected workspace root, got {}", repo.display());
    }
}
