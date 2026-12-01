//! The static census gate (TOP10 item 7, x1): every call the exe can make to a console DLL or a
//! runtime interface has an answer of ours. Lane X's census carries the exe's code sites, so it
//! stays out of the repo: VICTORY_CENSUS names it, else `scratch\port\exe\answers\
//! static-calls.tsv` above this crate; with neither the test says so and passes. With
//! `-- --nocapture` the line `census: N of sys's rows answered` shows it ran.

use std::path::{Path, PathBuf};

/// The census text; None only when VICTORY_CENSUS is unset and none is found. A census named
/// but unreadable fails: the gate never passes by not running.
fn census() -> Option<String> {
    let p = match std::env::var_os("VICTORY_CENSUS") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().map(|a| a.join(r"scratch\port\exe\answers\static-calls.tsv")).find(|p| p.is_file())?,
    };
    Some(std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("census {}: {e}", p.display())))
}

/// Rows: interface or dll, slot or name, symbol name, sites, old run, native run, status, ours, ...
/// A console row with no answer (status "stop" or anything unknown) fails; an "ours" row this
/// crate answers must resolve here: a runtime slot written, an AcpHal object slot written, an
/// import exported. Rows another crate answers (gfx, stream) are its own tests'.
#[test]
fn every_console_call_the_exe_can_make_has_an_answer() {
    let Some(text) = census() else {
        eprintln!("census: static-calls.tsv not found (set VICTORY_CENSUS); not checked");
        return;
    };
    let exports = crate::exports();
    let (mut wrong, mut checked) = (Vec::new(), 0);
    for line in text.lines().filter(|l| !l.starts_with('#')).skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        let [iface, slot, _, _, _, _, status, ..] = c[..] else {
            wrong.push(format!("a row short of its status: {line}"));
            continue;
        };
        if matches!(status, "game dll" | "windows") {
            continue;
        }
        let ours = matches!(status, "ours" | "ours+test");
        let n = || slot.parse::<usize>().unwrap_or(usize::MAX);
        let answered = if let Some(g) = iface.strip_prefix("rt:") {
            let g = g.split_whitespace().next().unwrap_or("");
            Some(crate::runtime::written("", g).iter().any(|&(s, _)| s == n()))
        } else if iface == "acphal object" {
            Some(crate::audio::hal_slot(n()).is_some())
        } else if exports.iter().any(|e| e.dll == iface) {
            Some(exports.iter().any(|e| e.dll == iface && e.name == slot))
        } else {
            None
        };
        checked += answered.is_some() as usize;
        match (ours, answered) {
            (true, Some(false)) => wrong.push(format!("{iface} {slot}: the census says ours, sys has no answer")),
            (false, Some(true)) => eprintln!("census: {iface} {slot} is {status:?} there, answered here since (census to refresh)"),
            (false, _) => wrong.push(format!("{iface} {slot}: {status:?}, no answer")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{} census rows without an answer:\n{}", wrong.len(), wrong.join("\n"));
    assert!(checked > 0, "the census held no row of sys's: the wrong file?");
    eprintln!("census: {checked} of sys's rows answered, no console row left without one");
}
