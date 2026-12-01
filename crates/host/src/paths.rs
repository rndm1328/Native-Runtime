//! Where things outside the tree live. Nothing game-derived is ever in this repository
//! (PLAN rule 3): patch sites, hashes, addresses and constant tables carried over as data
//! are files under the sites folder, loaded at run time.
//!
//! Lookup order for every path variable (`VICTORY_GAME`, `VICTORY_SITES`, `VICTORY_CACHE`,
//! `VICTORY_ENGINE_CACHE`, `VICTORY_LOGS`, `VICTORY_STORAGE`, `VICTORY_MODS`, `VICTORY_EXE`):
//!   1. Explicit process environment variable (`$env:VICTORY_*`).
//!   2. Local git-ignored `.victory-paths.json` written by `scripts/setup.ps1` (searched in the
//!      current working directory and up to 3 ancestor directories of the running executable).
//!   3. Fallback default under `PROJECT`.

use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const PROJECT: &str = r"C:\Claude\Victory 30FPS Playable";
pub const LOCAL_CONFIG_NAME: &str = ".victory-paths.json";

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

fn find_local_config() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    if let Ok(cwd) = env::current_dir() {
        let p = cwd.join(LOCAL_CONFIG_NAME);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                let p = dir.join(LOCAL_CONFIG_NAME);
                if p.is_file() {
                    return Some(p);
                }
                cur = dir.parent();
            } else {
                break;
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

/// Path to the active `.victory-paths.json` file if one was discovered.
pub fn local_config_path() -> Option<&'static Path> {
    local_config().0.as_deref()
}

fn lookup(var: &str) -> Option<PathBuf> {
    if let Some(v) = env::var_os(var) {
        if !v.is_empty() {
            return Some(PathBuf::from(v));
        }
    }
    local_config().1.get(var).map(PathBuf::from)
}

fn from_env(var: &str, default: &str) -> PathBuf {
    lookup(var).unwrap_or_else(|| PathBuf::from(PROJECT).join(default))
}

/// Returns `true` when `var` is configured via environment variable or `.victory-paths.json`.
pub fn is_configured(var: &str) -> bool {
    lookup(var).is_some()
}

/// The owner's dump: the exe, its DLLs and packs. `VICTORY_GAME` overrides.
pub fn game_dir() -> PathBuf {
    from_env("VICTORY_GAME", "My Xbox Build (Extracted)")
}

/// The game's exe. `VICTORY_EXE` overrides (the tests map an exe of their own).
pub fn exe() -> PathBuf {
    lookup("VICTORY_EXE").unwrap_or_else(|| game_dir().join("game_scarlett_master.exe"))
}

/// Game-derived data our code loads at run time: one file per crate, named
/// `<crate>.<what>.txt` or `.bin`. `VICTORY_SITES` overrides.
pub fn sites_dir() -> PathBuf {
    from_env("VICTORY_SITES", r"scratch\port\sites")
}

/// Run logs and scorecards. `VICTORY_LOGS` overrides.
pub fn logs_dir() -> PathBuf {
    from_env("VICTORY_LOGS", r"logs\native")
}

/// Storage the game writes as its own: the console's persistent local storage and saves.
/// `VICTORY_STORAGE` overrides.
pub fn storage_dir() -> PathBuf {
    from_env("VICTORY_STORAGE", r"run\native-storage")
}

/// The owner's changes to the game for PC: `mods\shaders\<key>.dxil` / `.hlsl` replace a
/// converted program (shader::overrides). `VICTORY_MODS` overrides.
pub fn mods_dir() -> PathBuf {
    from_env("VICTORY_MODS", "mods")
}

/// Disk caches (converted shaders, pipeline library). `VICTORY_CACHE` overrides.
pub fn cache_dir() -> PathBuf {
    from_env("VICTORY_CACHE", r"run\native-cache")
}

/// Engine shader cache root (`VICTORY_ENGINE_CACHE`, or `native-cache-x` beside `cache_dir()`).
pub fn engine_cache_dir() -> PathBuf {
    lookup("VICTORY_ENGINE_CACHE").unwrap_or_else(|| cache_dir().with_file_name("native-cache-x"))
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
}
