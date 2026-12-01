//! Group form ([`super::group_lanes`]) proved on WARP, whose waves are 4 lanes: console-compiled
//! wave64 containers (outside git, pointed to by `LANEH_WAVE_PROBES`), translated in the group
//! form, run as one group of 64 threads with chosen constants, every thread's result compared with
//! what the HLSL source says for one 64-lane wave.

use super::host::{Dispatch, Host, Root, View};
use crate::native::RootType;

/// The probes' constants (`v = gi * N + M`, floats 1.0 up by small steps).
const N: u32 = 0x1_0000;
const M: u32 = 0x3f80_0000;

fn v(i: u32) -> u32 {
    i.wrapping_mul(N).wrapping_add(M)
}

/// The lanes' floats of the float probes.
fn fl(scale: f32) -> Vec<f32> {
    (0..64).map(|i| f32::from_bits(v(i)) * scale).collect()
}

/// The console compiler's float sum over a wave of 64 (X-672): a balanced tree over the lanes.
fn console_sum(mut x: Vec<f32>) -> f32 {
    while x.len() > 1 {
        x = x.chunks(2).map(|p| p[0] + p[1]).collect();
    }
    x[0]
}

/// Inclusive scan (`prefixincf`): row_shr 1, 2, 4, 8 in each
/// 16-lane row, lane 15 into each half's second row, lane 31 into lanes 32-63.
fn console_scan(mut x: Vec<f32>) -> Vec<f32> {
    for d in [1, 2, 4, 8] {
        let old = x.clone();
        for i in 0..64 {
            if i % 16 >= d {
                x[i] = old[i - d] + old[i];
            }
        }
    }
    let old = x.clone();
    for i in 0..64 {
        if i & 16 != 0 {
            x[i] = old[(i & 32) | 15] + old[i];
        }
    }
    let l31 = x[31];
    for v in &mut x[32..] {
        *v = l31 + *v;
    }
    x
}

/// What each probe stores for thread `gi` of a 64-lane wave.
fn expected(name: &str, gi: u32) -> Option<u32> {
    let all = 0..64u32;
    let fold = |r: std::ops::Range<u32>, f: fn(u32, u32) -> u32, z: u32| r.map(v).fold(z, f);
    Some(match name {
        "sum" => fold(all, u32::wrapping_add, 0),
        "prefixsum" => fold(0..gi, u32::wrapping_add, 0),
        "maxf" => v(63),
        "bitor" => fold(all, |a, b| a | b, 0),
        "readlane_k" => v(5),
        "readlane_u" => v(M & 63),
        "readlane_nu" => v(gi ^ 1),
        "readfirst" => v(0),
        "allequal" => 0,
        "quadx" => v(gi ^ 1),
        "countbits" => 63,
        "prefixcount" => gi.saturating_sub(1),
        "anytrue" => 1,
        "lanecount" => 64 + gi,
        "sum_in_if" => if gi > 0 { fold(1..64, u32::wrapping_add, 0) } else { 0 },
        "prefix_in_if" => if gi > 0 { fold(1..gi, u32::wrapping_add, 0) } else { 0 },
        "readfirst_in_if" => if gi > 0 { v(1) } else { 0 },
        "sumf" => console_sum(fl(1.0)).to_bits(),
        "prefixincf" => console_scan(fl(0.37))[gi as usize].to_bits(),
        _ => return None,
    })
}

#[test]
#[ignore] // external probe containers are outside git
fn the_group_form_runs_each_wave_intrinsic_as_one_wave_of_64_on_warp() {
    let Ok(dir) = std::env::var("LANEH_WAVE_PROBES") else {
        eprintln!("LANEH_WAVE_PROBES not set; not run");
        return;
    };
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; not run");
        return;
    };
    let mut failed = Vec::new();
    let mut ran = 0;
    for name in ["sum", "prefixsum", "maxf", "bitor", "readlane_k", "readlane_u", "readlane_nu", "readfirst", "allequal", "quadx", "countbits", "prefixcount", "anytrue", "lanecount", "sum_in_if", "prefix_in_if", "readfirst_in_if", "sumf"] {
        // (`prefixincf`, WavePrefixSum(f) + f, compiles to the inclusive scan: the
        // engine's whole-wave simulation does not follow that scan in any form and refuses it)
        let Ok(bytes) = std::fs::read(format!(r"{dir}\{name}.64.bin")) else {
            eprintln!("{name}: no probe; not run");
            continue;
        };
        let shader = match super::with_group_first(|| super::translate(&bytes)) {
            Ok(s) => s,
            Err(e) => {
                failed.push(format!("{name}: not translated: {e}"));
                continue;
            }
        };
        // (`LANEH_DUMP`: a folder for each translation's DXIL, for `dxc -dumpbin`)
        if let Ok(d) = std::env::var("LANEH_DUMP") {
            let _ = std::fs::write(format!(r"{d}\{name}.dxil"), &shader.dxil);
        }
        // user data: the table at heap index 0, the constants N and M
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Constants {
                ud[u.index as usize] = [N, M][u.dword as usize];
            }
        }
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(x) => x,
            Err(e) => {
                failed.push(format!("{name}: WARP refused the pipeline: {e:?}"));
                continue;
            }
        };
        let out = host
            .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1] })
            .unwrap_or_else(|e| panic!("{name}: dispatch: {e}"));
        let bad: Vec<String> = (0..64u32)
            .filter_map(|gi| {
                let want = expected(name, gi)?;
                let got = out[0][gi as usize];
                (got != want).then(|| format!("t{gi} {got:#x} want {want:#x}"))
            })
            .take(4)
            .collect();
        if !bad.is_empty() {
            failed.push(format!("{name}: {}", bad.join(", ")));
        }
        ran += 1;
    }
    eprintln!("ran {ran}");
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The game's programs of a list (`LANEH_GROUP_LIST`: key, container hash per line; containers in
/// `LANEH_CONTAINERS`), each translated in the group form, validated by dxil.dll and made a
/// pipeline on WARP. A report: what each did.
#[test]
#[ignore] // the game's containers are outside git
fn the_group_form_takes_the_listed_programs() {
    let (Ok(list), Ok(dir)) = (std::env::var("LANEH_GROUP_LIST"), std::env::var("LANEH_CONTAINERS")) else {
        eprintln!("LANEH_GROUP_LIST and LANEH_CONTAINERS not set; not run");
        return;
    };
    let host = if std::env::var_os("LANEH_CASCADE").is_some() { None } else { Host::new(true).ok() };
    let mut v = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()).ok();
    let mut tally = std::collections::BTreeMap::<String, Vec<String>>::new();
    // a ceiling per run (`LANEH_GROUP_MAX`, default 1)
    let warp_max: usize = std::env::var("LANEH_WARP_MAX_BYTES").ok().and_then(|m| m.parse().ok()).unwrap_or(150_000);
    let max: usize = std::env::var("LANEH_GROUP_MAX").ok().and_then(|m| m.parse().ok()).unwrap_or(1);
    for line in std::fs::read_to_string(list).unwrap().lines().take(max) {
        let mut f = line.split('\t');
        let (Some(key), Some(hash)) = (f.next(), f.next()) else { continue };
        eprintln!("{key} ...");
        let bytes = std::fs::read(format!(r"{dir}\{hash}.dxbc")).unwrap();
        // (`LANEH_CASCADE`: the default cascade at host wave 32, as the engine cache is made)
        let cascade = std::env::var_os("LANEH_CASCADE").is_some();
        if cascade {
            super::set_host_max_wave(32);
        }
        let what = match if cascade { super::translate(&bytes) } else { super::with_group_first(|| super::translate(&bytes)) } {
            Err(e) => format!("refused: {e}"),
            Ok(s) => {
                eprintln!("{key}: translated, {} bytes of DXIL", s.dxil.len());
                if let Ok(d) = std::env::var("LANEH_DUMP") {
                    let _ = std::fs::write(format!(r"{d}\{key}.dxil"), &s.dxil);
                }
                let valid = v.as_mut().map(|v| v.validate(&mut s.dxil.clone()).map_err(|e| format!("{e:?}")));
                match (valid, &host) {
                    (Some(Err(e)), _) => format!("invalid: {}", e.chars().take(120).collect::<String>()),
                    // WARP's compile of a very large program takes gigabytes: a ceiling, named
                    (_, Some(_)) if s.dxil.len() > warp_max => format!("validated; over {warp_max} bytes, no WARP pipeline tried"),
                    (_, Some(h)) => match { eprintln!("{key}: validated; WARP pipeline next"); h.compute_pipeline(&s) } {
                        Ok(_) => "validated, WARP pipeline".into(),
                        Err(e) => format!("WARP refused: {e:?}"),
                    },
                    _ => "validated".into(),
                }
            }
        };
        eprintln!("{key}: {what}");
        tally.entry(what).or_default().push(key.to_string());
    }
    for (what, keys) in &tally {
        eprintln!("{:3} {what} (e.g. {})", keys.len(), keys[0]);
    }
}
