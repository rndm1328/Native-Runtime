//! The mapper and binder, end to end on a small exe of our own, and up to (not including)
//! the entry call on the game's exe. Each case is its own child process: one mapping per
//! process, and the mapped exe's own exit ends it.

use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("victory-host-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn probe(name: &str, exe: &str, env: &[(&str, &str)]) -> (i32, String, String) {
    let dir = scratch(name);
    let out = Command::new(env!("CARGO_BIN_EXE_probe"))
        .env("VICTORY_USE_ENV", "1")
        .env_remove("VICTORY_AMD_EXE")
        .env_remove("VICTORY_AMD_GAME")
        .env_remove("VICTORY_AMD_SITES")
        .env_remove("VICTORY_AMD_CACHE")
        .env_remove("VICTORY_AMD_LOGS")
        .env_remove("VICTORY_AMD_STORAGE")
        .env_remove("VICTORY_AMD_MODS")
        .env_remove("VICTORY_AMD_ENGINE_CACHE")
        .env("VICTORY_EXE", exe)
        .env("VICTORY_SITES", dir.join("sites"))
        .env("VICTORY_CACHE", dir.join("cache"))
        .env("VICTORY_LOGS", dir.join("logs"))
        .env_remove("VICTORY_RUN")
        .env("VICTORY_OVERLAY", "0")
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let (o, e) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    (out.status.code().unwrap_or(-1), o, e)
}

const TESTEE: &str = env!("CARGO_BIN_EXE_testee");

#[test]
fn a_small_exe_runs_end_to_end() {
    let (code, out, err) = probe("e2e", TESTEE, &[]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(out.contains("testee ok"), "{out}\n{err}");
    // GetModuleFileName(NULL) answers the mapped exe, not ours.
    assert!(out.contains(&format!("testee: exe {TESTEE}")), "{out}");
    assert!(err.contains("UNWRITTEN xtest.dll!XTestMissing"), "{err}");
}

/// A DLL of the game's folder, loaded at run time: mapped by host, entry run, TLS given,
/// thread notices passed on. `cargo test` builds the example DLL.
#[test]
fn a_game_folder_dll_loads_at_run_time() {
    let dll = PathBuf::from(TESTEE).parent().unwrap().join("examples").join("testdll.dll");
    assert!(dll.is_file(), "{} missing: run `cargo test -p host` (it builds the examples)", dll.display());
    let game = scratch("dll-game");
    std::fs::copy(&dll, game.join("testdll.dll")).unwrap();
    let g = game.display().to_string();
    let (code, out, err) = probe("dll", TESTEE, &[("TESTEE_DLL", "1"), ("VICTORY_GAME", g.as_str())]);
    assert_eq!(code, 0, "{out}
{err}");
    assert!(out.contains("testee: dll ok"), "{out}
{err}");
    assert!(err.contains("host: testdll.dll: at "), "{err}");
}

#[test]
fn it_relocates_when_its_base_is_taken() {
    let (code, out, err) = probe("reloc", TESTEE, &[("PROBE_HOLD_BASE", "1")]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(err.contains("relocating") && err.contains("fixups"), "{err}");
    assert!(out.contains("testee ok"), "{out}\n{err}");
}

#[test]
fn an_unwritten_import_stops_loudly_when_touched() {
    let (code, out, err) = probe("missing", TESTEE, &[("TESTEE_MISSING", "1"), ("VICTORY_STRICT", "1")]);
    assert_eq!(code, 3, "{out}\n{err}");
    assert!(err.contains("STOP unwritten import xtest.dll!XTestMissing"), "{err}");
}

/// Not strict, the run goes on: the call answers its failure, named and counted.
#[test]
fn an_unwritten_import_goes_on_with_its_failure() {
    let (code, out, err) = probe("missing-on", TESTEE, &[("TESTEE_MISSING", "1")]);
    assert_ne!(code, 3, "{out}\n{err}");
    assert!(err.contains("WENT ON unwritten import xtest.dll!XTestMissing") && !err.contains("STOP "), "{err}");
}

#[test]
fn a_crash_leaves_a_named_report() {
    let (code, out, err) = probe("crash", TESTEE, &[("TESTEE_CRASH", "1")]);
    assert_eq!(code as u32, 0xc000_0005, "{out}
{err}");
    assert!(err.contains("CRASH access violation (0xc0000005) at testee.exe+0x"), "{err}");
    assert!(err.contains("  write of 0x8"), "{err}");
    assert!(err.lines().any(|l| l.starts_with("   1 ")), "a stack: {err}");
}

#[test]
fn the_census_lists_first_touches_in_order() {
    let (code, out, err) = probe("census", TESTEE, &[("VICTORY_CENSUS", "1")]);
    assert_eq!(code, 0, "{out}\n{err}");
    let touches: Vec<&str> = err.lines().filter(|l| l.starts_with("census ") && !l.starts_with("census load")).collect();
    assert!(touches.len() > 10, "{err}");
    assert!(touches.iter().any(|l| l.ends_with("xtest.dll!XTestAnswer")), "{err}");
    // Numbered 1, 2, 3 ... and each import once.
    for (i, l) in touches.iter().enumerate() {
        assert!(l.split_whitespace().nth(1) == Some(&(i + 1).to_string()), "{l}");
    }
}

#[test]
fn patch_sites_are_checked_by_hash() {
    let fnv = |b: &[u8]| b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
    for (name, hash, want, strict) in [("site-ok", fnv(b"MZ"), 0, "1"), ("site-bad", fnv(b"ZM"), 3, "1"), ("site-bad-on", fnv(b"ZM"), 0, "0")] {
        let dir = scratch(&format!("{name}-files"));
        std::fs::create_dir_all(dir.join("s")).unwrap();
        std::fs::write(dir.join("s").join("test.patches.txt"), format!("# a test site\nheader 0 2 {hash:016x}\n")).unwrap();
        let sites = dir.join("s").display().to_string();
        let (code, out, err) = probe(name, TESTEE, &[("VICTORY_SITES", sites.as_str()), ("VICTORY_DRY", "1"), ("VICTORY_STRICT", strict)]);
        assert_eq!(code, want, "{out}\n{err}");
        let says = match (want, strict) {
            (0, "1") => "1 patch sites checked",
            (3, _) => "STOP host: site header",
            _ => "WENT ON host: site header", // not strict: the site is left out, the run goes on
        };
        assert!(err.contains(says), "{err}");
    }
}

/// A call-hook site: the hook sees the original's result and arguments, the caller still gets
/// the original's result. The site is found in the test exe's own file.
#[test]
fn a_call_hook_site_runs_the_hook_after_the_original() {
    let (_, out, err) = probe("hook-find", TESTEE, &[("TESTEE_PRINT", "1")]);
    let line = out.lines().find(|l| l.starts_with("testee: target")).unwrap_or_else(|| panic!("{out}\n{err}"));
    let w: Vec<usize> = line.split_whitespace().filter_map(|x| usize::from_str_radix(x.trim_start_matches("0x"), 16).ok().filter(|_| x.starts_with("0x"))).collect();
    let (target, caller) = (w[0], w[1]);
    let file = std::fs::read(TESTEE).unwrap();
    let rd32 = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap()) as usize;
    let e = rd32(0x3c);
    let (nsec, opt) = (u16::from_le_bytes([file[e + 6], file[e + 7]]) as usize, u16::from_le_bytes([file[e + 20], file[e + 21]]) as usize);
    let off = |rva: usize| (0..nsec).map(|i| e + 24 + opt + 40 * i).find_map(|s| {
        let (va, raw, ptr) = (rd32(s + 12), rd32(s + 16), rd32(s + 20));
        (rva >= va && rva < va + raw).then(|| rva - va + ptr)
    }).unwrap();
    let site = (caller..caller + 96).find(|&r| {
        let o = off(r);
        file[o] == 0xe8 && (r as i64 + 5 + i32::from_le_bytes(file[o + 1..o + 5].try_into().unwrap()) as i64) as usize == target
    }).expect("the call in testee_caller");
    let o = off(site);
    let fnv = |b: &[u8]| b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
    let hash = fnv(&file[o..o + 5]);
    let dir = scratch("hook-files");
    std::fs::write(dir.join("test.patches.txt"), format!("testee_call {site:#x} 5 {hash:016x} call-hook testee_call testee_call2\n")).unwrap();
    let sites = dir.display().to_string();
    let (code, out, err) = probe("hook", TESTEE, &[("TESTEE_HOOK", "1"), ("VICTORY_SITES", sites.as_str())]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(out.contains("probe: hook saw 321 1 2 3\nprobe: second hook saw 321"), "both hooks, in order: {out}\n{err}");
    assert!(out.contains("testee: hooked call gave 322"), "{out}\n{err}");
    assert!(err.contains("1 patch sites applied"), "{err}");

    // The same five bytes as an inline call: the call itself is replaced, the export sees the
    // site's registers, and the test exe goes on with every register as it was.
    let dir = scratch("inline-files");
    std::fs::write(dir.join("test.patches.txt"), format!("testee_inline {site:#x} 5 {hash:016x} inline-call testee_inline RCX rdx R8\n")).unwrap();
    let sites = dir.display().to_string();
    let (code, out, err) = probe("inline", TESTEE, &[("TESTEE_HOOK", "1"), ("VICTORY_SITES", sites.as_str())]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(out.contains("probe: inline saw 1 2 3"), "{out}\n{err}");
    assert!(out.contains("testee: hooked call gave"), "{out}\n{err}");
}

/// The instruments: a line a second while presents come, a scorecard when the exe ends
/// through its own exit.
#[test]
fn presents_give_a_line_a_second_and_a_scorecard_at_exit() {
    let dir = scratch("meter-logs");
    let logs = dir.display().to_string();
    let (code, out, err) = probe("meter", TESTEE, &[("TESTEE_PRESENT", "1"), ("VICTORY_RUN", "m"), ("VICTORY_LOGS", logs.as_str())]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(err.lines().any(|l| l.starts_with("sec 1: ") && l.contains("frames, frame ms median") && l.contains("process processor ms/s")), "{err}");
    let json = std::fs::read_to_string(dir.join("m.score.json")).unwrap_or_else(|e| panic!("{e}\n{err}"));
    assert!(json.contains("\"frames\": 59"), "{json}");
    assert!(json.contains("\"card_reports\": 60"), "{json}");
    assert!(json.contains("\"card\": 0.000") && json.contains("\"processor\": 1.000"), "20 ms of card in 25 ms frames: {json}");
    assert!(json.contains("\"process_processor_ms_per_s\": ") && !json.contains("\"process_processor_ms_per_s\": null"), "{json}");
    // Whether 25 ms frames settle depends on the machine's load (a busy machine jitters them):
    // the verdict is there; the settled rule itself is meter's unit test.
    assert!(json.contains("\"within_5_percent\": "), "the settled verdict: {json}");
    assert!(json.contains("\"left_out\": { \"total\": 120, \"frames\": 59, \"complete\": false }") && json.contains("\"probe pipelines made\": 60"), "named counts: {json}");
    assert!(err.lines().any(|l| l.starts_with("sec 1: ") && l.contains("counts [probe draws skipped ")), "{err}");
    assert!(json.contains("\"probe level\": { \"last\": 7.000, \"max\": 7.000 }") && err.contains("gauges [probe level 7]"), "gauges: {json}");
    // Granted is the finest any process holds: 1 ms or finer (another process may hold 0.5 ms).
    let granted = err.split("host: timer resolution: asked 1 ms (accepted), granted ").nth(1).and_then(|t| t.split(' ').next()?.parse::<f64>().ok());
    assert!(granted.is_some_and(|g| g <= 1.01), "1 ms timer or finer: {err}");
    assert!(err.lines().any(|l| l.starts_with("sec 1: ") && l.contains("game sleeps ")), "the test exe's sleeps are counted (diag): {err}");
    assert!(dir.join("m.score.md").is_file());
    // Call to screen: issuing takes the test exe's 25 ms pace and the display at most a refresh,
    // so the median is within one refresh of the pace (plus the pace's own jitter).
    let c2s = &json[json.find("\"call_to_screen_ms\": {").unwrap_or_else(|| panic!("no call to screen: {json}\n{err}"))..];
    let c2s = &c2s[..c2s.find('}').unwrap()];
    let field = |name: &str| -> f64 {
        let at = c2s.find(&format!("\"{name}\": ")).unwrap_or_else(|| panic!("{name}: {c2s}")) + name.len() + 4;
        c2s[at..].split(',').next().unwrap().trim().parse().unwrap_or_else(|_| panic!("{name}: {c2s}"))
    };
    let (median, refresh, issuing, display) = (field("median"), field("refresh_ms"), field("issuing_median"), field("display_median"));
    assert!(refresh > 0.0, "the compositor's refresh: {c2s}");
    assert!((median - 25.0).abs() <= refresh + 3.0, "call to screen {median} ms against the 25 ms pace, refresh {refresh}: {c2s}");
    assert!(display >= 0.0 && display <= refresh + 0.5 && issuing > 15.0, "{c2s}");
    let tsv = std::fs::read_to_string(dir.join("m.frames.tsv")).unwrap_or_else(|e| panic!("{e}\n{err}"));
    assert!(tsv.lines().count() > 50 && tsv.contains("desktop compositor"), "{tsv}");
}

/// `stacks-now` in the logs folder: every thread's stack once, while the run goes on, and the
/// file is taken (a run that presents but does not go on is looked at by hand).
#[test]
fn a_stacks_now_file_reports_every_thread_once() {
    let dir = scratch("stacks-logs");
    std::fs::write(dir.join("stacks-now"), "").unwrap();
    let logs = dir.display().to_string();
    let (code, out, err) = probe("stacks", TESTEE, &[("TESTEE_PRESENT", "1"), ("VICTORY_RUN", "s"), ("VICTORY_LOGS", logs.as_str())]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert_eq!(err.lines().filter(|l| l.starts_with("STACKS at second ") && l.contains("(stacks-now)")).count(), 1, "{err}");
    assert!(err.lines().any(|l| l.starts_with("  thread ")), "a thread's stack: {err}");
    assert!(!dir.join("stacks-now").exists(), "the request is taken");
}

/// Stills: the process's window at the presents asked for, as BMPs in `<run>-stills`.
#[test]
fn stills_of_the_window_at_fixed_presents() {
    let dir = scratch("stills-logs");
    let logs = dir.display().to_string();
    let (code, out, err) = probe("stills", TESTEE, &[("TESTEE_PRESENT", "1"), ("TESTEE_WINDOW", "1"), ("VICTORY_OVERLAY", "1"), ("VICTORY_STILLS", "10,30"), ("VICTORY_STILLS_FROM", "window"), ("VICTORY_RUN", "s"), ("VICTORY_LOGS", logs.as_str())]);
    assert_eq!(code, 0, "{out}
{err}");
    for n in ["00010", "00030"] {
        let b = std::fs::read(dir.join("s-stills").join(format!("frame-{n}.bmp"))).unwrap_or_else(|e| panic!("{e}
{err}"));
        let (w, h) = (i32::from_le_bytes(b[18..22].try_into().unwrap()), -i32::from_le_bytes(b[22..26].try_into().unwrap()));
        assert_eq!((w, h, b.len()), (64, 48, 54 + 64 * 48 * 4), "{err}");
        let mid = 54 + ((24 * 64 + 32) * 4) as usize;
        assert_eq!(&b[mid..mid + 3], &[0, 0, 255], "the window's red, as blue-green-red: {err}");
    }
    assert!(!dir.join("s-stills").join("frame-00020.bmp").exists());
    assert!(err.contains("host: overlay on"), "the overlay is up, and the stills left it out: {err}");
}

/// The game's exe, mapped and bound short of the entry call: no game code runs.
#[test]
fn the_game_exe_maps_and_binds_short_of_its_entry() {
    let exe = host::paths::game_dir().join("game_scarlett_master.exe");
    if !exe.is_file() {
        eprintln!("skipped: {} not here", exe.display());
        return;
    }
    let (code, out, err) = probe("game", &exe.display().to_string(), &[("VICTORY_DRY", "1"), ("VICTORY_SITES", r"C:\nonexistent")]);
    eprintln!("{err}");
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(err.contains("dry run: everything mapped and bound"), "{err}");
    let line = err.lines().find(|l| l.starts_with("host: game_scarlett_master.exe: at ")).expect("exe bind line");
    assert!(!line.contains("relocated"), "the exe must sit at its preferred base: {line}");
    // Every import went somewhere: the classes add up to the total.
    let nums: Vec<usize> = line.split(|c: char| !c.is_ascii_digit()).filter_map(|w| w.parse().ok()).collect();
    let total = line.split(", ").nth(1).and_then(|s| s.split(' ').next()).and_then(|s| s.parse::<usize>().ok()).unwrap();
    let _ = nums;
    let classes: usize = ["ours ", "host ", "game ", "windows ", "unwritten ", "missing on windows "].iter()
        .map(|k| line.split(k).nth(1).and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next()).and_then(|s| s.parse::<usize>().ok()).unwrap())
        .sum();
    assert_eq!(classes, total, "{line}");
}
