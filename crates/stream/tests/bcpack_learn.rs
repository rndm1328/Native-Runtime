//! Integration tests for clean-room BCPack table learning (`stream::bcpack_learn`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use stream::bcpack;
use stream::bcpack_learn::learn_from_game_dir;

#[test]
fn embedded_silicon_rans_models_parse_cleanly() {
    let _ = bcpack::Tables::models_only();
}

fn collect_ttpf(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_ttpf(&p, out);
        } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ttpf")) {
            out.push(p);
        }
    }
}

fn read_ttpf_index(path: &Path) -> Vec<(u64, usize, usize, u8)> {
    let Ok(mut f) = File::open(path) else { return Vec::new() };
    let mut hdr = [0u8; 16];
    if f.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"RDS5" {
        return Vec::new();
    }
    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    if n < 2 {
        return Vec::new();
    }
    let mut raw = vec![0u8; n * 8];
    if f.read_exact(&mut raw).is_err() {
        return Vec::new();
    }
    let parse = |i: usize| -> (u64, u8, u64, u64) {
        let e = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        let a = e as u32;
        let b = (e >> 32) as u32;
        (u64::from(a & 0x3ff_ffff) << 8, ((a >> 26) & 15) as u8, (u64::from(a >> 30) | (u64::from(b & 0xf_ffff) << 2)) << 12, u64::from(b >> 20))
    };
    let mut out = Vec::with_capacity(n - 1);
    let mut cur = parse(0);
    for i in 0..n - 1 {
        let next = parse(i + 1);
        let (off, kind, voff, pad) = cur;
        let (noff, _, nvoff, _) = next;
        cur = next;
        if matches!(kind, 1 | 3 | 4 | 5 | 6 | 7) && noff > off + pad && nvoff > voff {
            out.push((off, (noff - off - pad) as usize, (nvoff - voff) as usize, kind));
        }
    }
    out
}

/// Exercises `learn_from_game_dir` against the owner's `VICTORY_GAME` folder and verifies zero
/// decode errors across every BC format. Optional (`--ignored`) because it requires external data.
#[test]
#[ignore]
fn learns_and_decodes_user_ttpf_stores() {
    let game = host::paths::game_dir();
    if !game.is_dir() {
        eprintln!("SKIPPED: VICTORY_GAME not found at {}", game.display());
        return;
    }
    let t0 = std::time::Instant::now();
    let (bytes, rep) = learn_from_game_dir(&game).unwrap();
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("learned {} bytes in {:.2}s: {rep:?}", bytes.len(), dt);
    if let Ok(out_path) = std::env::var("VICTORY_BCPACK_LEARN_OUT") {
        std::fs::write(&out_path, &bytes).unwrap();
        eprintln!("wrote learned tables to {out_path}");
    }
    let t = bcpack::Tables::parse(&bytes).unwrap();
    let mut ttpf = Vec::new();
    collect_ttpf(&game, &mut ttpf);
    ttpf.sort();
    let mut decoded = [0usize; 8];
    let mut errors = [0usize; 8];
    let mut src = Vec::new();
    let mut dst = Vec::new();
    for p in &ttpf {
        let cs = read_ttpf_index(p);
        let mut f = File::open(p).unwrap();
        for &(off, src_len, dst_len, kind) in &cs {
            let k = kind as usize;
            let cap = if k == 7 { 500 } else if k == 1 { 200 } else { 500 };
            if decoded[k] >= cap {
                continue;
            }
            src.resize(src_len, 0);
            dst.resize(dst_len, 0);
            f.seek(SeekFrom::Start(off)).unwrap();
            f.read_exact(&mut src).unwrap();
            match bcpack::decode(kind, &src, &mut dst, &t) {
                Ok(()) => decoded[k] += 1,
                Err(e) => {
                    errors[k] += 1;
                    if errors[k] <= 3 {
                        eprintln!("decode error kind {k}: {e}");
                    }
                }
            }
        }
    }
    eprintln!("decoded={decoded:?}, errors={errors:?}");
    assert_eq!(errors, [0; 8], "expected zero decode errors across all BC formats");
}
