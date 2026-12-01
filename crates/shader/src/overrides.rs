//! The owner's shader changes for PC: a program in the override folder replaces the converted
//! one for its key.
//!
//! The key is the program's container digest (DXBC bytes 4..20 as 32 lowercase hex digits, the
//! engine cache's key; `shader-tool show` prints it). `mods\shaders\<key>.dxil` (with
//! `<key>.bind` beside it when the engine's binding record is to be replaced too; without one the
//! cache's stays) is taken as it is; `<key>.hlsl` is compiled when first asked for, with
//! the PC compiler, for the stage's profile, entry point `main`. Each override used is logged
//! once per run by name; one that does not compile is logged with the compiler's messages and
//! the converted program is used. `VICTORY_SHADER_OVERRIDES=0` turns the folder off;
//! `VICTORY_MODS` moves it (host::paths::mods_dir).
//!
//! `shader-tool show <key>` writes a program's readable form, the starting point for an
//! `.hlsl` here.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A replacement program.
#[derive(Clone, Debug)]
pub struct Override {
    pub dxil: Arc<[u8]>,
    /// The binding record beside it (`<key>.bind`), passed through unread; None: keep the
    /// converted program's own.
    pub bind: Option<Arc<[u8]>>,
    /// The file it came from.
    pub from: PathBuf,
}

static USED: host::Counter = host::Counter::new("shader: programs replaced from the override folder (mods\\shaders)");
static INDEX_SKIPS: host::Counter = host::Counter::new("shader: override lookups short-circuited by directory index (0 filesystem reads)");

/// The folder, or None when overrides are off.
pub fn folder() -> Option<PathBuf> {
    if std::env::var("VICTORY_SHADER_OVERRIDES").as_deref() == Ok("0") {
        return None;
    }
    Some(host::paths::mods_dir().join("shaders"))
}

/// Scans `dir` once for lowercase stems of `.dxil` / `.hlsl` files so misses never issue per-key
/// `fs::read` syscalls or grow `SEEN`. Missing or empty folders return an empty set.
fn scan_dir_stems(dir: &Path) -> HashSet<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return HashSet::new();
    };
    let mut stems = HashSet::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !(ext.eq_ignore_ascii_case("dxil") || ext.eq_ignore_ascii_case("hlsl")) {
            continue;
        }
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty() && stem.chars().all(|c| c.is_ascii_hexdigit()) {
                stems.insert(stem.to_ascii_lowercase());
            }
        }
    }
    stems
}

fn dir_has_candidate(dir: &Path, key: &str) -> bool {
    static INDEX: OnceLock<Mutex<HashMap<PathBuf, Arc<HashSet<String>>>>> = OnceLock::new();
    let idx = {
        let mut g = INDEX.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
        g.entry(dir.to_path_buf()).or_insert_with(|| Arc::new(scan_dir_stems(dir))).clone()
    };
    if idx.is_empty() {
        return false;
    }
    if key.bytes().all(|b| !b.is_ascii_uppercase()) {
        idx.contains(key)
    } else {
        idx.contains(&key.to_ascii_lowercase())
    }
}

/// The override for program `key` (its container digest, 32 hex digits: `digest`), for a
/// stage compiled with `profile` (vs_6_6, ps_6_6, cs_6_6, ms_6_6, gs_6_6): looked up once per
/// run per key.
pub fn find(key: &str, profile: &str) -> Option<Override> {
    static SEEN: OnceLock<Mutex<HashMap<(PathBuf, String), Option<Override>>>> = OnceLock::new();
    let dir = folder()?;
    if !dir_has_candidate(&dir, key) {
        INDEX_SKIPS.hit();
        return None;
    }
    let m = SEEN.get_or_init(|| Mutex::new(HashMap::new()));
    let cache_key = (dir.clone(), key.to_ascii_lowercase());
    if let Some(o) = m.lock().unwrap_or_else(|e| e.into_inner()).get(&cache_key) {
        return o.clone();
    }
    let o = find_in(&dir, key, profile);
    if let Some(o) = &o {
        USED.hit();
        host::log!("shader: program {key} replaced by {}{}", o.from.display(), if o.bind.is_some() { " (with its .bind)" } else { "" });
    }
    m.lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, o.clone());
    o
}

/// A container's key here: DXBC bytes 4..20 as lowercase hex.
pub fn digest(container: &[u8]) -> Option<String> {
    container.get(4..20).map(|d| d.iter().map(|b| format!("{b:02x}")).collect())
}

/// The lookup itself, in `dir` (no per-run memory, no log of a hit).
pub fn find_in(dir: &Path, key: &str, profile: &str) -> Option<Override> {
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let bind = std::fs::read(dir.join(format!("{key}.bind"))).ok().map(Arc::from);
    let dxil = dir.join(format!("{key}.dxil"));
    if let Ok(b) = std::fs::read(&dxil) {
        return Some(Override { dxil: Arc::from(b), bind, from: dxil });
    }
    let hlsl = dir.join(format!("{key}.hlsl"));
    let text = std::fs::read_to_string(&hlsl).ok()?;
    let compiled = crate::dxc::Dxc::new().and_then(|d| d.compile(&text, profile, &["-HV", "2021"]));
    match compiled {
        Ok(b) => Some(Override { dxil: Arc::from(b), bind, from: hlsl }),
        Err(e) => {
            host::log!("shader: override {} does not compile for {profile}; the converted program is used:\n{e}", hlsl.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join("victory-overrides-test").join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A .dxil is taken as it is, with its .bind; a key not there, or not a key, is no override.
    #[test]
    fn a_dxil_with_its_bind_replaces_the_program() {
        let d = dir("dxil");
        std::fs::write(d.join("00ab12cd34ef567800ab12cd34ef5678.dxil"), b"DXBC-not-really").unwrap();
        std::fs::write(d.join("00ab12cd34ef567800ab12cd34ef5678.bind"), b"bind").unwrap();
        let o = find_in(&d, "00ab12cd34ef567800ab12cd34ef5678", "ps_6_6").unwrap();
        assert_eq!(&*o.dxil, b"DXBC-not-really");
        assert_eq!(o.bind.as_deref(), Some(&b"bind"[..]));
        assert!(find_in(&d, "11111111111111111111111111111111", "ps_6_6").is_none());
        assert!(find_in(&d, "..\\x", "ps_6_6").is_none());
    }

    /// An .hlsl is compiled for the stage's profile; one that does not compile is no override
    /// (the converted program stays).
    #[test]
    fn an_hlsl_is_compiled_and_a_broken_one_is_refused() {
        let d = dir("hlsl");
        std::fs::write(d.join("00000000000000000000000000000001.hlsl"), "float4 main() : SV_Target { return float4(1, 0, 1, 1); }\n").unwrap();
        std::fs::write(d.join("00000000000000000000000000000002.hlsl"), "float4 main() : SV_Target { return nope; }\n").unwrap();
        let o = find_in(&d, "00000000000000000000000000000001", "ps_6_6").unwrap();
        assert_eq!(&o.dxil[..4], b"DXBC", "a DXIL container");
        assert!(o.bind.is_none() && o.from.extension().unwrap() == "hlsl");
        assert!(find_in(&d, "00000000000000000000000000000002", "ps_6_6").is_none());
    }

    /// The switch turns the folder off.
    #[test]
    fn the_switch_turns_the_folder_off() {
        std::env::set_var("VICTORY_SHADER_OVERRIDES", "0");
        assert!(folder().is_none());
        std::env::remove_var("VICTORY_SHADER_OVERRIDES");
        assert!(folder().is_some_and(|f| f.ends_with(r"mods\shaders")));
    }

    /// Directory stem index short-circuits missing/empty folders and non-matching keys without
    /// growing `SEEN` or issuing per-key filesystem reads.
    #[test]
    fn directory_index_short_circuits_missing_and_empty_folders() {
        let missing = std::env::temp_dir().join(format!("victory-overrides-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&missing);
        assert!(scan_dir_stems(&missing).is_empty());
        assert!(!dir_has_candidate(&missing, "00ab12cd34ef567800ab12cd34ef5678"));

        let empty = dir("empty-index");
        assert!(scan_dir_stems(&empty).is_empty());
        assert!(!dir_has_candidate(&empty, "00ab12cd34ef567800ab12cd34ef5678"));

        let populated = dir("populated-index");
        std::fs::write(populated.join("AABBCCDD001122334455667788990011.DXIL"), b"dxil").unwrap();
        std::fs::write(populated.join("11111111222222223333333344444444.bind"), b"bind-only").unwrap();
        std::fs::write(populated.join("README.txt"), b"ignore").unwrap();
        assert!(dir_has_candidate(&populated, "aabbccdd001122334455667788990011"));
        assert!(dir_has_candidate(&populated, "AABBCCDD001122334455667788990011"));
        assert!(!dir_has_candidate(&populated, "11111111222222223333333344444444"), ".bind without .dxil/.hlsl is not a candidate");
        assert!(!dir_has_candidate(&populated, "deadbeefdeadbeefdeadbeefdeadbeef"));
        let _ = std::fs::remove_dir_all(&empty);
        let _ = std::fs::remove_dir_all(&populated);
    }
}
