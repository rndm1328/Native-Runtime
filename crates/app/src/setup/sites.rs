//! Clean-room structural discovery of `gfx.patches.txt`, `mem.patches.txt`, `gfx.sites.txt`,
//! and `mem.sites.txt` from the user's own executable. Uses only x86-64 architectural encodings
//! and call/data-flow graph invariants — zero game bytes, addresses, offsets, or hashes appear
//! in source code.

use std::collections::{HashMap, HashSet};

use super::pe::{fnv1a64, i32_at, reg64_name, u32_at, u64_at, PeFile};

#[derive(Clone, Debug)]
pub struct PatchSite {
    pub name: String,
    pub rva: usize,
    pub len: usize,
    pub hash: u64,
    pub replacement: String,
}

#[derive(Clone, Debug)]
pub struct DiscoveredSites {
    pub gfx_patches: Vec<PatchSite>,
    pub mem_patches: Vec<PatchSite>,
    pub gfx_sites: Vec<(String, u64)>,
    pub mem_sites: Vec<(String, u64)>,
}

impl DiscoveredSites {
    pub fn format_gfx_patches(&self) -> String {
        let mut s = String::from("# gfx.patches.txt: generated locally by victory-setup from your own executable.\n");
        for p in &self.gfx_patches {
            s.push_str(&format!("{} {:#x} {} {:016x} {}\n", p.name, p.rva, p.len, p.hash, p.replacement));
        }
        s
    }

    pub fn format_mem_patches(&self) -> String {
        let mut s = String::from("# mem.patches.txt: generated locally by victory-setup from your own executable.\n");
        for p in &self.mem_patches {
            s.push_str(&format!("{} {:#x} {} {:016x} {}\n", p.name, p.rva, p.len, p.hash, p.replacement));
        }
        s
    }

    pub fn format_gfx_sites(&self) -> String {
        let mut s = String::from("# gfx.sites.txt: generated locally by victory-setup from your own executable.\n");
        for (name, va) in &self.gfx_sites {
            s.push_str(&format!("{name} {va:#x}\n"));
        }
        s
    }

    pub fn format_mem_sites(&self) -> String {
        let mut s = String::from("# mem.sites.txt: generated locally by victory-setup from your own executable.\n");
        for (name, va) in &self.mem_sites {
            s.push_str(&format!("{name} {va:#x}\n"));
        }
        s
    }
}

fn make_patch(pe: &PeFile, name: impl Into<String>, rva: usize, len: usize, replacement: impl Into<String>) -> Result<PatchSite, String> {
    let bytes = pe.read_rva(rva, len).ok_or_else(|| format!("site rva {rva:#x}+{len} out of image"))?;
    Ok(PatchSite {
        name: name.into(),
        rva,
        len,
        hash: fnv1a64(bytes),
        replacement: replacement.into(),
    })
}

/// Decodes a `vmovups ymm0, [src]` (load) followed immediately by `vmovups [base + off*1], ymm0` (store).
/// Returns `(total_len, src_reg, off_reg, base_reg)` if matched at `code[pos..]`.
fn match_vmovups_copy_pair(code: &[u8], pos: usize) -> Option<(usize, u8, u8, u8)> {
    // Helper: parse VEX prefix for 256-bit (L=1), pp=00, map 0F (mmmmm=1), vvvv=0.
    // Returns (prefix_len, r_ext, x_ext, b_ext).
    let parse_vex = |o: usize| -> Option<(usize, u8, u8, u8)> {
        let b0 = *code.get(o)?;
        if b0 == 0xc5 {
            let b1 = *code.get(o + 1)?;
            // L=1 (bit2), pp=00 (bits 0..1), vvvv=1111 (bits 3..6) -> low 7 bits must be 0x7c.
            if (b1 & 0x7f) != 0x7c {
                return None;
            }
            let r_ext = ((b1 >> 7) ^ 1) & 1;
            Some((2, r_ext, 0, 0))
        } else if b0 == 0xc4 {
            let b1 = *code.get(o + 1)?;
            let b2 = *code.get(o + 2)?;
            if (b1 & 0x1f) != 1 || (b2 & 0x7f) != 0x7c {
                return None;
            }
            let r_ext = ((b1 >> 7) ^ 1) & 1;
            let x_ext = ((b1 >> 6) ^ 1) & 1;
            let b_ext = ((b1 >> 5) ^ 1) & 1;
            Some((3, r_ext, x_ext, b_ext))
        } else {
            None
        }
    };

    // 1) Load: vmovups ymm0, [src]
    let (v1, r1, x1, b1) = parse_vex(pos)?;
    if r1 != 0 || *code.get(pos + v1)? != 0x10 {
        return None;
    }
    let m1 = *code.get(pos + v1 + 1)?;
    if (m1 >> 3) & 7 != 0 {
        return None; // must target ymm0
    }
    let mod1 = m1 >> 6;
    let rm1 = m1 & 7;
    let (load_len, src_reg) = if mod1 == 0 && rm1 != 4 && rm1 != 5 {
        (v1 + 2, (b1 << 3) | rm1)
    } else if mod1 == 0 && rm1 == 4 {
        let sib = *code.get(pos + v1 + 2)?;
        let idx = (x1 << 3) | ((sib >> 3) & 7);
        let base = (b1 << 3) | (sib & 7);
        if idx != 4 || (sib & 7) == 5 {
            return None;
        }
        (v1 + 3, base)
    } else {
        return None;
    };

    // 2) Store: vmovups [base + off*1], ymm0
    let p2 = pos + load_len;
    let (v2, r2, x2, b2) = parse_vex(p2)?;
    if r2 != 0 || *code.get(p2 + v2)? != 0x11 {
        return None;
    }
    let m2 = *code.get(p2 + v2 + 1)?;
    if (m2 >> 6) != 0 || ((m2 >> 3) & 7) != 0 || (m2 & 7) != 4 {
        return None;
    }
    let sib2 = *code.get(p2 + v2 + 2)?;
    let scale = sib2 >> 6;
    if scale != 0 || (sib2 & 7) == 5 {
        return None;
    }
    let off_reg = (x2 << 3) | ((sib2 >> 3) & 7);
    let base_reg = (b2 << 3) | (sib2 & 7);
    if off_reg == 4 {
        return None; // no index register
    }
    let store_len = v2 + 3;
    Some((load_len + store_len, src_reg, off_reg, base_reg))
}

fn find_gfx_copies(pe: &PeFile) -> Result<Vec<PatchSite>, String> {
    let t_rva = pe.text_section().rva;
    let text = pe.text_bytes();
    let mut by_func: HashMap<usize, Vec<(usize, usize, u8, u8, u8)>> = HashMap::new();

    let mut i = 0;
    while i + 9 <= text.len() {
        if text[i] == 0xc5 || text[i] == 0xc4 {
            if let Some((len, src, off, base)) = match_vmovups_copy_pair(text, i) {
                let rva = t_rva + i;
                if let Some((_, f)) = pe.func_containing(rva) {
                    by_func.entry(f.0).or_default().push((rva, len, src, off, base));
                }
                i += len;
                continue;
            }
        }
        i += 1;
    }

    let mut clusters: Vec<(usize, Vec<(usize, usize, u8, u8, u8)>)> = Vec::new();
    for (f_start, hits) in by_func {
        if hits.len() != 3 {
            continue;
        }
        let Some((_, f)) = pe.func_containing(f_start) else { continue };
        let flen = f.1 - f.0;
        if flen >= 650 {
            continue;
        }
        let Some(fb) = pe.func_bytes(f) else { continue };
        // Exclude functions with `shl reg, 5` or indirect calls `call r/m` (`ff /2`).
        let has_shl5 = fb.windows(3).any(|w| w[0] == 0xc1 && (w[1] & 0xf8) == 0xe0 && w[2] == 5);
        let has_icall = fb.windows(2).any(|w| w[0] == 0xff && ((w[1] >> 3) & 7) == 2);
        if !has_shl5 && !has_icall {
            clusters.push((f_start, hits));
        }
    }
    clusters.sort_by_key(|c| c.0);
    if clusters.len() != 2 {
        return Err(format!("sites: expected 2 descriptor-copy clusters (3 sites each), found {}", clusters.len()));
    }

    let mut out = Vec::with_capacity(6);
    for (ci, prefix) in ["gfx_copy_a", "gfx_copy_b"].into_iter().enumerate() {
        // Across the 3 inlined descriptor copies in each function, one register in the store's
        // `[r_a + r_b*1]` addressing mode is the invariant heap base (`base_reg`) while the other
        // is the per-copy byte offset (`off_reg`). Identify the shared register as `base_reg`.
        let hits = &clusters[ci].1;
        let shared_reg = [hits[0].3, hits[0].4]
            .into_iter()
            .find(|&r| hits.iter().all(|h| h.3 == r || h.4 == r));
        for (si, &(rva, len, src, sib_idx, sib_base)) in hits.iter().enumerate() {
            let (off_reg, base_reg) = match shared_reg {
                Some(b) if b == sib_idx => (sib_base, sib_idx),
                Some(b) if b == sib_base => (sib_idx, sib_base),
                _ => (sib_base, sib_idx),
            };
            let name = format!("{prefix}{}", si + 1);
            let repl = format!("inline-call gfx_copy_record {} {} {}", reg64_name(src), reg64_name(off_reg), reg64_name(base_reg));
            out.push(make_patch(pe, name, rva, len, repl)?);
        }
    }
    Ok(out)
}

/// Checks if function `target_rva` (following an optional 5-byte `E9` jump thunk) is the tiny
/// conditional pointer-write leaf: `mov rax,[g1]; test rax,rax; jz ..; mov rcx,[g2]; mov [rax],rcx; ret`.
fn is_gate_writer_leaf(pe: &PeFile, target_rva: usize) -> bool {
    let mut rva = target_rva;
    let Some(b) = pe.read_rva(rva, 5) else { return false };
    if b[0] == 0xe9 {
        rva = (rva as isize + 5 + i32_at(b, 1) as isize) as usize;
    }
    let Some(c) = pe.read_rva(rva, 24) else { return false };
    // 48 8b 05 <d1>  48 85 c0  74 <j>  48 8b 0d <d2>  48 89 08  c3
    if c[0..3] != [0x48, 0x8b, 0x05] || c[7..11] != [0x48, 0x85, 0xc0, 0x74] {
        return false;
    }
    if c[12..15] != [0x48, 0x8b, 0x0d] || c[19..23] != [0x48, 0x89, 0x08, 0xc3] {
        return false;
    }
    let g1 = (pe.image_base as i64 + rva as i64 + 7 + i32_at(c, 3) as i64) as u64;
    let g2 = (pe.image_base as i64 + rva as i64 + 19 + i32_at(c, 15) as i64) as u64;
    pe.va_in_writable_data(g1) && pe.va_in_writable_data(g2)
}

fn find_gfx_gate_written(pe: &PeFile) -> Result<PatchSite, String> {
    let t = pe.text_section();
    let text = pe.text_bytes();
    let t_end = t.rva + text.len();
    let mut hits = Vec::new();

    // Scan `.text` for `call rel32; mov al, 1; add rsp, imm8; ret` whose callee (possibly via a
    // leaf `jmp rel32` thunk, which lacks a `.pdata` entry) is the conditional pointer-write leaf.
    let tail_sig = [0xb0u8, 0x01, 0x48, 0x83, 0xc4];
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].windows(5).position(|w| w == tail_sig) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit < 5 || hit + 7 > text.len() || text[hit + 6] != 0xc3 || text[hit - 5] != 0xe8 {
            continue;
        }
        let call_rva = t.rva + hit - 5;
        let target = (call_rva as isize + 5 + i32_at(text, hit - 4) as isize) as usize;
        if target < t.rva || target >= t_end {
            continue;
        }
        if is_gate_writer_leaf(pe, target) {
            hits.push(call_rva);
        }
    }
    if hits.len() != 1 {
        return Err(format!("sites: expected 1 gfx_gate_written candidate, found {}", hits.len()));
    }
    make_patch(pe, "gfx_gate_written", hits[0], 5, "call-hook")
}

/// Discovers `fence_table` (`gfx.sites.txt`) and `gfx_chunk_retire_a/b/c` (`gfx.patches.txt`).
fn find_fence_and_retires(pe: &PeFile, caller_counts: &HashMap<usize, u32>) -> Result<(u64, Vec<PatchSite>), String> {
    let mask56 = 0x00ff_ffff_ffff_ffffu64.to_le_bytes();
    let t_rva = pe.text_section().rva;
    let text = pe.text_bytes();

    let mut pairs = Vec::new();
    let mut pos = 0usize;
    let mut seen_f2 = HashSet::new();
    while let Some(rel) = text[pos..].windows(8).position(|w| w == mask56) {
        let hit = pos + rel;
        pos = hit + 1;
        let Some((fi, f2)) = pe.func_containing(t_rva + hit) else { continue };
        if fi == 0 || !seen_f2.insert(f2.0) {
            continue;
        }
        let Some(c2) = pe.func_bytes(f2) else { continue };
        // Require `shl r64, 56` (`(48|49) c1 e0..e7 38`) in f2.
        let has_shl56 = c2.windows(4).any(|w| matches!(w[0], 0x48 | 0x49) && w[1] == 0xc1 && (w[2] & 0xf8) == 0xe0 && w[3] == 56);
        if !has_shl56 {
            continue;
        }
        let f1 = pe.funcs[fi - 1];
        if f1.1 - f1.0 >= 80 {
            continue;
        }
        let Some(c1) = pe.func_bytes(f1) else { continue };
        // Require `movzx eax, cl` (`0f b6 c1`) + `lea r64, [rip+fence_table]` + direct call to f2.
        if !c1.windows(3).any(|w| w == [0x0f, 0xb6, 0xc1]) {
            continue;
        }
        let c1_calls = pe.direct_calls_in(c1, f1.0);
        if !c1_calls.iter().any(|&(_, t)| t == f2.0) {
            continue;
        }
        let lea_va = pe
            .rip_refs_64(c1, f1.0)
            .into_iter()
            .find(|&(_, op, va)| op == 0x8d && pe.va_in_writable_data(va))
            .map(|(_, _, va)| va);
        if let Some(ft_va) = lea_va {
            let retire_a_fn = c1_calls.iter().find(|&&(_, t)| t != f2.0).map(|&(_, t)| t);
            pairs.push((ft_va, f2.0, retire_a_fn));
        }
    }
    if pairs.len() != 1 {
        return Err(format!("sites: expected 1 fence_table helper pair, found {}", pairs.len()));
    }
    let (fence_table, f2_rva, retire_a_hint) = pairs[0];

    // Find all callers of f2 whose body contains immediate 0x10000 (64 KiB chunk size).
    let imm64k = 0x0001_0000u32.to_le_bytes();
    let mut callers_64k = Vec::new();
    for &f in &pe.funcs {
        let Some(fb) = pe.func_bytes(f) else { continue };
        if !fb.windows(4).any(|w| w == imm64k) {
            continue;
        }
        let calls = pe.direct_calls_in(fb, f.0);
        if calls.iter().any(|&(_, t)| t == f2_rva) {
            callers_64k.push((f, calls));
        }
    }
    if callers_64k.len() != 3 {
        return Err(format!("sites: expected 3 chunk-retire callers of fence helper, found {}", callers_64k.len()));
    }

    // Separate retire_a (called directly by f1) from retire_b/c (the other two).
    let a_idx = callers_64k
        .iter()
        .position(|(f, _)| Some(f.0) == retire_a_hint)
        .ok_or("sites: could not identify retire_a caller from fence helper")?;
    let (_, ref a_calls) = callers_64k[a_idx];
    let other: Vec<&((usize, usize), Vec<(usize, usize)>)> = callers_64k
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != a_idx)
        .map(|(_, x)| x)
        .collect();

    // Inside retire_a's function, find the unique 1-caller retirement callee (size 120..250B, 1 direct callee).
    let a_cands: Vec<(usize, usize, usize)> = a_calls
        .iter()
        .filter_map(|&(call_rva, callee)| {
            if caller_counts.get(&callee).copied().unwrap_or(0) != 1 {
                return None;
            }
            let (_, cf) = pe.func_containing(callee)?;
            if !(120..=250).contains(&(cf.1 - cf.0)) {
                return None;
            }
            let sub = pe.direct_calls_in(pe.func_bytes(cf)?, cf.0);
            (sub.len() == 1).then_some((call_rva, callee, sub[0].1))
        })
        .collect();
    if a_cands.len() != 1 {
        return Err(format!("sites: expected 1 gfx_chunk_retire_a call site, found {}", a_cands.len()));
    }
    let (retire_a_call, _, helper_callee) = a_cands[0];

    // Inside the other two functions, find the shared 2-caller retirement callee that calls the SAME single helper.
    let mut bc_calls = Vec::new();
    for &&(_, ref cs) in &other {
        let hits: Vec<usize> = cs
            .iter()
            .filter_map(|&(call_rva, callee)| {
                if caller_counts.get(&callee).copied().unwrap_or(0) != 2 {
                    return None;
                }
                let (_, cf) = pe.func_containing(callee)?;
                if !(120..=250).contains(&(cf.1 - cf.0)) {
                    return None;
                }
                let sub = pe.direct_calls_in(pe.func_bytes(cf)?, cf.0);
                (sub.len() == 1 && sub[0].1 == helper_callee).then_some(call_rva)
            })
            .collect();
        if hits.len() != 1 {
            return Err(format!("sites: expected 1 gfx_chunk_retire_b/c call in caller, found {}", hits.len()));
        }
        bc_calls.push(hits[0]);
    }
    bc_calls.sort_unstable();

    let patches = vec![
        make_patch(pe, "gfx_chunk_retire_a", retire_a_call, 5, "call-hook gfx_chunk_retired")?,
        make_patch(pe, "gfx_chunk_retire_b", bc_calls[0], 5, "call-hook gfx_chunk_retired")?,
        make_patch(pe, "gfx_chunk_retire_c", bc_calls[1], 5, "call-hook gfx_chunk_retired")?,
    ];
    Ok((fence_table, patches))
}

/// Discovers `gfx_output_scale`, `gfx_output_option`, `gfx_output_size`, `gfx_output_block`,
/// `gfx_fps_apply`, and globals `output_size`, `output_format`, `output_buffers`, `view_ring_chunk`.
fn find_output_sites(pe: &PeFile) -> Result<(Vec<PatchSite>, Vec<(String, u64)>), String> {
    let t_rva = pe.text_section().rva;
    let text = pe.text_bytes();

    // 1) gfx_output_scale: unique `mov dword ptr [r64+disp32], 0x3f2aaaab` (IEEE-754 2.0f/3.0f).
    let scale_imm = (2.0f32 / 3.0f32).to_bits().to_le_bytes();
    let mut scale_hits = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].windows(4).position(|w| w == scale_imm) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit >= 6 && text[hit - 6] == 0xc7 && (text[hit - 5] & 0xf8) == 0x80 && (text[hit - 5] & 7) != 4 {
            let has_rex = hit >= 7 && text[hit - 7] == 0x41;
            let start = hit - 6 - usize::from(has_rex);
            let len = 10 + usize::from(has_rex);
            let reg = (u8::from(has_rex) << 3) | (text[hit - 5] & 7);
            scale_hits.push((t_rva + start, len, reg));
        }
    }
    if scale_hits.len() != 1 {
        return Err(format!("sites: expected 1 gfx_output_scale store of 2/3, found {}", scale_hits.len()));
    }
    let (scale_rva, scale_len, scale_reg) = scale_hits[0];

    // 2) gfx_output_option: unique `mov al, [r1+0x1e8]; mov [r2+0x13c], al`.
    let off_1e8 = 0x1e8u32.to_le_bytes();
    let mut opt_hits = Vec::new();
    pos = 0;
    while let Some(rel) = text[pos..].windows(4).position(|w| w == off_1e8) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit >= 2 && text[hit - 2] == 0x8a && (text[hit - 1] & 0xf8) == 0x80 && (text[hit - 1] & 7) != 4 {
            let rex1 = hit >= 3 && text[hit - 3] == 0x41;
            let start = hit - 2 - usize::from(rex1);
            let r1 = (u8::from(rex1) << 3) | (text[hit - 1] & 7);
            let nx = hit + 4;
            let rex2 = text.get(nx) == Some(&0x41);
            let o2 = nx + usize::from(rex2);
            if o2 + 6 <= text.len() && text[o2] == 0x88 && (text[o2 + 1] & 0xf8) == 0x80 && u32_at(text, o2 + 2) == 0x13c {
                let r2 = (u8::from(rex2) << 3) | (text[o2 + 1] & 7);
                let len = (o2 + 6) - start;
                opt_hits.push((t_rva + start, len, r1, r2));
            }
        }
    }
    if opt_hits.len() != 1 {
        return Err(format!("sites: expected 1 gfx_output_option byte copy, found {}", opt_hits.len()));
    }
    let (opt_rva, opt_len, opt_r1, opt_r2) = opt_hits[0];
    let (_, opt_fn) = pe.func_containing(opt_rva).ok_or("sites: gfx_output_option not in a .pdata function")?;
    let opt_fn_bytes = pe.func_bytes(opt_fn).unwrap();

    // Collect all 32-bit/8-bit/64-bit RIP-relative targets in opt_fn (for cross-validating globals).
    let mut opt_globals = HashSet::new();
    for k in 0..opt_fn_bytes.len().saturating_sub(6) {
        // Match `89/88/8b/8a/c7` with ModRM mod=0 rm=5 (optionally preceded by REX 40..4f).
        let op = opt_fn_bytes[k];
        if matches!(op, 0x88 | 0x89 | 0x8a | 0x8b) && (opt_fn_bytes[k + 1] & 0xc7) == 0x05 {
            let disp = i32_at(opt_fn_bytes, k + 2) as i64;
            let va = (pe.image_base as i64 + opt_fn.0 as i64 + k as i64 + 6 + disp) as u64;
            if pe.va_in_writable_data(va) {
                opt_globals.insert(va);
            }
        }
    }

    // 3) Candidate `gfx_output_size` leaf functions: `mov [rip+g], ecx; mov [rip+g+4], edx; ret`
    //    (leaf functions have no stack frame and therefore no `.pdata` entry, so scan `.text` directly).
    let mut size_cands = Vec::new();
    pos = 0;
    while let Some(rel) = text[pos..].windows(2).position(|w| w == [0x89, 0x0d]) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit + 16 > text.len() || text[hit + 6..hit + 8] != [0x89, 0x15] || text[hit + 12] != 0xc3 {
            continue;
        }
        let rva = t_rva + hit;
        let g1 = (pe.image_base as i64 + rva as i64 + 6 + i32_at(text, hit + 2) as i64) as u64;
        let g2 = (pe.image_base as i64 + rva as i64 + 12 + i32_at(text, hit + 8) as i64) as u64;
        if g2 == g1 + 4 && pe.va_in_writable_data(g1) {
            // Length 16 includes the 3-byte int3 padding after `ret` (14 bytes needed for `jmp`).
            size_cands.push((rva, 16usize, g1));
        }
    }

    // 4) Find `gfx_output_block` (`0x400_0000` 64 MiB + `cmovne r64, r64; mov [r_base+8], r_dst`)
    //    and cross-match with `size_cands` via `output_buffers = g + 0x40`!
    let imm64m = 0x0400_0000u32.to_le_bytes();
    let mut block_cands = Vec::new();
    for &f in &pe.funcs {
        let Some(fb) = pe.func_bytes(f) else { continue };
        if !fb.windows(4).any(|w| w == imm64m) {
            continue;
        }
        // Scan for `cmovne r64, r64; mov [r_base+8], r_dst` (8 bytes).
        for k in 0..fb.len().saturating_sub(8) {
            let rex1 = fb[k];
            if (rex1 & 0xf8) != 0x48 || fb[k + 1] != 0x0f || fb[k + 2] != 0x45 {
                continue;
            }
            let m1 = fb[k + 3];
            if (m1 >> 6) != 3 {
                continue;
            }
            let r_dst = (((rex1 >> 2) & 1) << 3) | ((m1 >> 3) & 7);
            let r_src = ((rex1 & 1) << 3) | (m1 & 7);

            let rex2 = fb[k + 4];
            if (rex2 & 0xf8) != 0x48 || fb[k + 5] != 0x89 {
                continue;
            }
            let m2 = fb[k + 6];
            if (m2 >> 6) != 1 || (m2 & 7) == 4 || fb[k + 7] != 8 {
                continue;
            }
            let st_src = (((rex2 >> 2) & 1) << 3) | ((m2 >> 3) & 7);
            let st_base = ((rex2 & 1) << 3) | (m2 & 7);
            if st_src != r_dst {
                continue;
            }
            // Collect writable globals referenced in this function.
            let mut f_globals = HashSet::new();
            for j in 0..fb.len().saturating_sub(6) {
                let op = fb[j];
                if matches!(op, 0x8b | 0x3b | 0x39 | 0x83 | 0x8d) && (fb[j + 1] & 0xc7) == 0x05 {
                    let disp = i32_at(fb, j + 2) as i64;
                    let va = (pe.image_base as i64 + f.0 as i64 + j as i64 + 6 + disp) as u64;
                    if pe.va_in_writable_data(va) {
                        f_globals.insert(va);
                    }
                }
            }
            block_cands.push((f.0 + k, 8usize, st_base, r_dst, r_src, f_globals));
        }
    }

    let mut matched = Vec::new();
    for &(sz_rva, sz_len, g_size) in &size_cands {
        let g_format = g_size + 0x10;
        let g_buffers = g_size + 0x40;
        let g_ring = g_size + 0x44;
        // Verify `opt_fn` references this output block's globals (e.g. `g_size`, `g_format`, `g_buffers`, or `g_ring`).
        let opt_hits_g = opt_globals.contains(&g_size)
            || opt_globals.contains(&g_format)
            || opt_globals.contains(&g_buffers)
            || opt_globals.contains(&g_ring)
            || opt_globals.iter().any(|&va| va >= g_size && va < g_size + 0x80);
        if !opt_hits_g {
            continue;
        }
        for &(blk_rva, blk_len, blk_base, blk_dst, blk_src, ref f_globals) in &block_cands {
            if f_globals.contains(&g_buffers) {
                matched.push((sz_rva, sz_len, g_size, g_format, g_buffers, g_ring, blk_rva, blk_len, blk_base, blk_dst, blk_src));
            }
        }
    }
    if matched.len() != 1 {
        return Err(format!(
            "sites: expected 1 output-size/block match (size_cands={}, block_cands={}), found {}",
            size_cands.len(),
            block_cands.len(),
            matched.len()
        ));
    }
    let (sz_rva, sz_len, g_size, g_format, g_buffers, g_ring, blk_rva, blk_len, blk_base, blk_dst, blk_src) = matched[0];

    let fps_apply = find_gfx_fps_apply(pe, sz_rva, g_buffers)?;

    let patches = vec![
        make_patch(
            pe,
            "gfx_output_option",
            opt_rva,
            opt_len,
            format!("inline-call gfx_output_option {} {}", reg64_name(opt_r1), reg64_name(opt_r2)),
        )?,
        make_patch(pe, "gfx_output_size", sz_rva, sz_len, "jmp")?,
        make_patch(
            pe,
            "gfx_output_scale",
            scale_rva,
            scale_len,
            format!("inline-call gfx_output_scale {}", reg64_name(scale_reg)),
        )?,
        make_patch(
            pe,
            "gfx_output_block",
            blk_rva,
            blk_len,
            format!(
                "inline-call gfx_output_block {} {} {} flags",
                reg64_name(blk_base),
                reg64_name(blk_dst),
                reg64_name(blk_src)
            ),
        )?,
        fps_apply,
    ];
    let globals = vec![
        ("output_size".into(), g_size),
        ("view_ring_chunk".into(), g_ring),
        ("output_buffers".into(), g_buffers),
        ("output_format".into(), g_format),
    ];
    Ok((patches, globals))
}

/// Locates the 5-byte `call rel32` preceded by `mov rcx, r_base` within 32 bytes before the
/// unique `mov eax, [r_base + 0x210]; mov edx, 1000` frame-rate limit read in the settings-apply
/// function. Hooking that call (`call-hook`) delivers `collection` in `rcx` right before the
/// limit word is loaded, without overwriting any register-producing instructions.
fn find_fps_apply_call_in_func(fb: &[u8]) -> Option<usize> {
    const LIMIT_OFF: [u8; 4] = 0x210u32.to_le_bytes();
    const MAX_FPS_IMM: [u8; 5] = [0xba, 0xe8, 0x03, 0x00, 0x00]; // mov edx, 1000

    let mut limit_hits = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = fb[pos..].windows(4).position(|w| w == LIMIT_OFF) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit >= 2
            && hit + 9 <= fb.len()
            && fb[hit - 2] == 0x8b
            && (fb[hit - 1] & 0xf8) == 0x80
            && (fb[hit - 1] & 7) != 4
            && fb[hit + 4..hit + 9] == MAX_FPS_IMM
        {
            let has_rex = hit >= 3 && fb[hit - 3] == 0x41;
            let start = hit - 2 - usize::from(has_rex);
            let r_base = (u8::from(has_rex) << 3) | (fb[hit - 1] & 7);
            limit_hits.push((start, r_base));
        }
    }
    if limit_hits.len() != 1 {
        return None;
    }
    let (limit_off, r_base) = limit_hits[0];

    let rex_89 = 0x48 | ((r_base >> 3) << 2);
    let modrm_89 = 0xc1 | ((r_base & 7) << 3);
    let rex_8b = 0x48 | (r_base >> 3);
    let modrm_8b = 0xc8 | (r_base & 7);

    let win_start = limit_off.saturating_sub(32);
    let mut call_hits = Vec::new();
    for j in win_start..limit_off.saturating_sub(7) {
        let mov_rcx_base = (fb[j] == rex_89 && fb[j + 1] == 0x89 && fb[j + 2] == modrm_89)
            || (fb[j] == rex_8b && fb[j + 1] == 0x8b && fb[j + 2] == modrm_8b);
        if mov_rcx_base && fb[j + 3] == 0xe8 && j + 8 <= limit_off {
            call_hits.push(j + 3);
        }
    }
    (call_hits.len() == 1).then(|| call_hits[0])
}

/// Discovers the opt-in `gfx_fps_apply` call-hook site structurally: the unique `.pdata`
/// function that both calls `gfx_output_size` (`sz_rva`) and writes `output_buffers` (`g_buffers`),
/// at the `mov rcx, r_base; call rel32` immediately preceding the `+0x210` frame-rate limit read.
fn find_gfx_fps_apply(pe: &PeFile, sz_rva: usize, g_buffers: u64) -> Result<PatchSite, String> {
    let mut hits = Vec::new();
    for &f in &pe.funcs {
        let Some(fb) = pe.func_bytes(f) else { continue };
        let mut calls_output_size = false;
        let mut writes_output_buffers = false;
        for k in 0..fb.len().saturating_sub(4) {
            if fb[k] == 0xe8 {
                let target = (f.0 as i64 + k as i64 + 5 + i32_at(fb, k + 1) as i64) as usize;
                if target == sz_rva {
                    calls_output_size = true;
                }
            }
            if k + 6 <= fb.len() && fb[k] == 0x89 && (fb[k + 1] & 0xc7) == 0x05 {
                let va = (pe.image_base as i64 + f.0 as i64 + k as i64 + 6 + i32_at(fb, k + 2) as i64) as u64;
                if va == g_buffers {
                    writes_output_buffers = true;
                }
            }
        }
        if calls_output_size && writes_output_buffers {
            if let Some(call_off) = find_fps_apply_call_in_func(fb) {
                hits.push(f.0 + call_off);
            }
        }
    }
    if hits.len() != 1 {
        return Err(format!("sites: expected 1 gfx_fps_apply site in settings apply, found {}", hits.len()));
    }
    make_patch(pe, "gfx_fps_apply", hits[0], 5, "if-env VICTORY_FPS call-hook gfx_fps_apply")
}

/// Discovers `gfx_hang_trap` and `gfx_hang_trap2` via deliberate `mov dword ptr [0], imm32` traps.
fn find_hang_traps(pe: &PeFile) -> Result<Vec<PatchSite>, String> {
    let t_rva = pe.text_section().rva;
    let text = pe.text_bytes();
    let null_mov = [0xc7u8, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00];

    let mut trap1 = Vec::new();
    let mut trap2 = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].windows(7).position(|w| w == null_mov) {
        let hit = pos + rel;
        pos = hit + 1;
        if hit + 16 > text.len() {
            continue;
        }
        let imm = u32_at(text, hit + 7);
        let after = &text[hit + 11..hit + 16];
        if imm == 0 && after[0] == 0xcc {
            trap2.push(t_rva + hit);
        } else if imm != 0 && after[0..3] == [0x48, 0x83, 0xc4] && after[4] == 0xc3 {
            trap1.push(t_rva + hit);
        }
    }
    if trap1.len() != 1 || trap2.len() != 1 {
        return Err(format!("sites: expected 1 gfx_hang_trap and 1 gfx_hang_trap2, found {} and {}", trap1.len(), trap2.len()));
    }
    Ok(vec![
        make_patch(pe, "gfx_hang_trap", trap1[0], 11, "inline-call gfx_hang_trap")?,
        make_patch(pe, "gfx_hang_trap2", trap2[0], 12, "inline-call gfx_hang_trap")?,
    ])
}

/// Discovers `mem_chunk_pop_a`, `mem_chunk_pop_b` (`mem.patches.txt`) and `chunk_size_word` (`mem.sites.txt`).
fn find_mem_chunk_pops(pe: &PeFile, caller_counts: &HashMap<usize, u32>) -> Result<(Vec<PatchSite>, u64), String> {
    type Key = (usize, usize, usize, u64);
    let mut groups: HashMap<Key, Vec<(usize, usize)>> = HashMap::new();
    let t = pe.text_section();
    let t_end = t.rva + pe.text_bytes().len();

    for &f in &pe.funcs {
        let flen = f.1 - f.0;
        if !(120..=180).contains(&flen) {
            continue;
        }
        let Some(fb) = pe.func_bytes(f) else { continue };
        // Require a `-0x18` (24-byte fence trailer) adjustment: `add r64, -0x18` or `lea r64, [r64 - 0x18]`.
        let has_minus_18 = fb.windows(4).any(|w| {
            (matches!(w[0], 0x48 | 0x49) && w[1] == 0x83 && (w[2] & 0xf8) == 0xc0 && w[3] == 0xe8)
                || (matches!(w[0], 0x48 | 0x49 | 0x4c | 0x4d) && w[1] == 0x8d && (w[2] >> 6) == 1 && (w[2] & 7) != 4 && w[3] == 0xe8)
        });
        if !has_minus_18 {
            continue;
        }
        // Scan all `e8 rel32` calls to 16-byte-aligned `.text` targets (includes leaf callees not in `.pdata`).
        let mut calls = Vec::new();
        for k in 0..fb.len().saturating_sub(4) {
            if fb[k] == 0xe8 {
                let target = (f.0 as isize + k as isize + 5 + i32_at(fb, k + 1) as isize) as usize;
                if target >= t.rva && target < t_end && (target & 15) == 0 {
                    calls.push((f.0 + k, target));
                }
            }
        }
        if calls.len() != 3 {
            continue;
        }
        let (c0, c1, c2) = (calls[0].1, calls[1].1, calls[2].1);
        if caller_counts.get(&c0).copied().unwrap_or(0) != 2 {
            continue;
        }
        if (c1 as isize - c2 as isize).abs() != 0x10 {
            continue;
        }
        // Extract unique writable `.data` global read (32-bit or 64-bit `mov reg, [rip + disp32]`).
        let mut globals = HashSet::new();
        for k in 0..fb.len().saturating_sub(6) {
            if fb[k] == 0x8b && (fb[k + 1] & 0xc7) == 0x05 {
                let disp = i32_at(fb, k + 2) as i64;
                let va = (pe.image_base as i64 + f.0 as i64 + k as i64 + 6 + disp) as u64;
                if pe.va_in_writable_data(va) {
                    globals.insert(va);
                }
            }
        }
        if globals.len() == 1 {
            let g = *globals.iter().next().unwrap();
            groups.entry((c0, c1, c2, g)).or_default().push((f.0, calls[0].0));
        }
    }

    let pairs: Vec<(u64, Vec<(usize, usize)>)> = groups
        .into_iter()
        .filter_map(|((_, _, _, g), mut v)| {
            if v.len() == 2 {
                v.sort_by_key(|x| x.0);
                Some((g, v))
            } else {
                None
            }
        })
        .collect();
    if pairs.len() != 1 {
        return Err(format!("sites: expected 1 mem_chunk_pop function pair, found {}", pairs.len()));
    }
    let (chunk_size_word, v) = &pairs[0];
    let patches = vec![
        make_patch(pe, "mem_chunk_pop_a", v[0].1, 5, "call-hook")?,
        make_patch(pe, "mem_chunk_pop_b", v[1].1, 5, "call-hook")?,
    ];
    Ok((patches, *chunk_size_word))
}

/// Discovers `mem_area_pages` (the cursor-wrapping pool-page picker loop) and decodes its 4 register
/// operands `(out_array, bitmap, page_count, pool_pages)` directly from the loop's x86-64 instructions.
fn find_mem_area_pages(pe: &PeFile) -> Result<PatchSite, String> {
    let t_rva = pe.text_section().rva;
    let text = pe.text_bytes();
    let mut hits = Vec::new();

    // Anchor: `xor edx, edx` (`31 d2`) + `mov byte ptr [base+idx], 1` (`[40..43?] c6 04 <sib> 01`) + `div r32` (`[41?] f7 f0..f7`).
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].windows(2).position(|w| w == [0x31, 0xd2]) {
        let hit = pos + rel;
        pos = hit + 1;
        let p = hit + 2;
        if p + 8 > text.len() {
            continue;
        }
        let has_rex = (text[p] & 0xf0) == 0x40;
        let rex = if has_rex { text[p] } else { 0 };
        let o = p + usize::from(has_rex);
        if text[o] != 0xc6 || text[o + 1] != 0x04 || text[o + 3] != 0x01 {
            continue;
        }
        let sib = text[o + 2];
        if (sib >> 6) != 0 {
            continue;
        }
        let bitmap_reg = ((rex & 1) << 3) | (sib & 7);
        let d = o + 4;
        let d_rex = text[d] == 0x41;
        let dd = d + usize::from(d_rex);
        if dd + 2 > text.len() || text[dd] != 0xf7 || (text[dd + 1] & 0xf8) != 0xf0 {
            continue;
        }

        // Scan forward up to 48 bytes for `mov [out_reg + cnt*8], reg; inc cnt; cmp cnt, count_reg; jne rel8`.
        let mut found_end = None;
        for q in (dd + 2)..(dd + 44).min(text.len().saturating_sub(14)) {
            let r_st = text[q];
            if (r_st & 0xf8) != 0x48 || text[q + 1] != 0x89 {
                continue;
            }
            let m_st = text[q + 2];
            if (m_st & 0xc7) != 0x04 {
                continue; // must be mod=0 rm=4 (SIB) or mod=1 disp8=0
            }
            let sib_st = text[q + 3];
            if (sib_st >> 6) != 3 {
                continue; // scale=8
            }
            let out_reg = ((r_st & 1) << 3) | (sib_st & 7);
            let nx = q + 4;
            // Expect `inc r64` (3B: `(48|49) ff c0..c7`), `cmp r64, r64` (3B: `48..4d 39 c0..ff`), `jne rel8` (2B: `75 xx`).
            if nx + 8 > text.len() {
                continue;
            }
            if !matches!(text[nx], 0x48 | 0x49) || text[nx + 1] != 0xff || (text[nx + 2] & 0xf8) != 0xc0 {
                continue;
            }
            let r_cmp = text[nx + 3];
            if (r_cmp & 0xf8) != 0x48 || text[nx + 4] != 0x39 || (text[nx + 5] >> 6) != 3 || text[nx + 6] != 0x75 {
                continue;
            }
            let count_reg = (((r_cmp >> 2) & 1) << 3) | ((text[nx + 5] >> 3) & 7);
            let rel8 = text[nx + 7] as i8 as isize;
            if rel8 >= 0 {
                continue;
            }
            let loop_end_off = nx + 8;
            let loop_start_off = (loop_end_off as isize + rel8) as usize;
            if loop_start_off >= hit || loop_end_off - loop_start_off > 160 {
                continue;
            }
            found_end = Some((loop_start_off, loop_end_off, out_reg, count_reg));
            break;
        }
        // Also handle mod=1 disp8=0 (`49 89 44 cd 00`, which is used for r13 because r13 has low bits == 5!).
        if found_end.is_none() {
            for q in (dd + 2)..(dd + 44).min(text.len().saturating_sub(15)) {
                let r_st = text[q];
                if (r_st & 0xf8) != 0x48 || text[q + 1] != 0x89 {
                    continue;
                }
                let m_st = text[q + 2];
                if (m_st & 0xc7) != 0x44 {
                    continue; // mod=1 rm=4 (SIB + disp8)
                }
                let sib_st = text[q + 3];
                if (sib_st >> 6) != 3 || text[q + 4] != 0 {
                    continue; // scale=8, disp8=0
                }
                let out_reg = ((r_st & 1) << 3) | (sib_st & 7);
                let nx = q + 5;
                if nx + 8 > text.len() {
                    continue;
                }
                if !matches!(text[nx], 0x48 | 0x49) || text[nx + 1] != 0xff || (text[nx + 2] & 0xf8) != 0xc0 {
                    continue;
                }
                let r_cmp = text[nx + 3];
                if (r_cmp & 0xf8) != 0x48 || text[nx + 4] != 0x39 || (text[nx + 5] >> 6) != 3 || text[nx + 6] != 0x75 {
                    continue;
                }
                let count_reg = (((r_cmp >> 2) & 1) << 3) | ((text[nx + 5] >> 3) & 7);
                let rel8 = text[nx + 7] as i8 as isize;
                if rel8 >= 0 {
                    continue;
                }
                let loop_end_off = nx + 8;
                let loop_start_off = (loop_end_off as isize + rel8) as usize;
                if loop_start_off >= hit || loop_end_off - loop_start_off > 160 {
                    continue;
                }
                found_end = Some((loop_start_off, loop_end_off, out_reg, count_reg));
                break;
            }
        }
        let Some((loop_start_off, loop_end_off, out_reg, count_reg)) = found_end else { continue };

        // Decode `pool_pages` register (`limit_reg`) from `cmp limit_reg, scan_idx; jne` inside the first scan loop.
        let loop_slice = &text[loop_start_off..hit];
        let limit_reg = loop_slice
            .windows(4)
            .find_map(|w| {
                if (w[0] & 0xf8) == 0x48 && w[1] == 0x39 && (w[2] >> 6) == 3 && w[3] == 0x75 {
                    Some(((w[0] & 1) << 3) | (w[2] & 7))
                } else {
                    None
                }
            })
            .ok_or("sites: could not decode pool_pages register in mem_area_pages loop")?;

        hits.push((t_rva + loop_start_off, loop_end_off - loop_start_off, out_reg, bitmap_reg, count_reg, limit_reg));
    }

    if hits.len() != 1 {
        return Err(format!("sites: expected 1 mem_area_pages picker loop, found {}", hits.len()));
    }
    let (rva, len, r_out, r_bmp, r_cnt, r_lim) = hits[0];
    let repl = format!(
        "inline-call mem_area_pages {} {} {} {}",
        reg64_name(r_out),
        reg64_name(r_bmp),
        reg64_name(r_cnt),
        reg64_name(r_lim)
    );
    make_patch(pe, "mem_area_pages", rva, len, repl)
}

/// Discovers `loader_budget_word` and `loader_total_word` (`mem.sites.txt`) from the adjacent
/// locked check-and-add (`setbe`) and locked subtract (`int3` underflow guard) function pair.
fn find_loader_words(pe: &PeFile) -> Result<(u64, u64), String> {
    let mut hits = Vec::new();
    for i in 0..pe.funcs.len().saturating_sub(1) {
        let f1 = pe.funcs[i];
        let f2 = pe.funcs[i + 1];
        let (l1, l2) = (f1.1 - f1.0, f2.1 - f2.0);
        if !(70..=150).contains(&l1) || !(45..=100).contains(&l2) || f2.0.saturating_sub(f1.1) > 16 {
            continue;
        }
        let (Some(c1), Some(c2)) = (pe.func_bytes(f1), pe.func_bytes(f2)) else { continue };
        if !c1.windows(2).any(|w| w == [0x0f, 0x96]) || !c2.contains(&0xcc) {
            continue;
        }
        let calls1 = pe.direct_calls_in(c1, f1.0);
        let calls2 = pe.direct_calls_in(c2, f2.0);
        if calls1.is_empty() || calls2.is_empty() || calls1[0].1 != calls2[0].1 {
            continue;
        }
        // In f1: `add r64, [rip+total]` (op 0x03) and `mov r64, [rip+budget]` (op 0x8b).
        let refs1 = pe.rip_refs_64(c1, f1.0);
        let refs2 = pe.rip_refs_64(c2, f2.0);
        let total1: Vec<u64> = refs1
            .iter()
            .filter(|&&(_, op, va)| op == 0x03 && pe.va_in_writable_data(va))
            .map(|&(_, _, va)| va)
            .collect();
        let budget1: Vec<u64> = refs1
            .iter()
            .filter(|&&(_, op, va)| op == 0x8b && pe.va_in_writable_data(va))
            .map(|&(_, _, va)| va)
            .collect();
        let reads2: HashSet<u64> = refs2
            .iter()
            .filter(|&&(_, op, va)| op == 0x8b && pe.va_in_writable_data(va))
            .map(|&(_, _, va)| va)
            .collect();
        let writes2: HashSet<u64> = refs2
            .iter()
            .filter(|&&(_, op, va)| op == 0x89 && pe.va_in_writable_data(va))
            .map(|&(_, _, va)| va)
            .collect();
        // Require `sub r64, r64` (`(48|49|4c|4d) 29 c0..ff`) in f2.
        let has_sub2 = c2.windows(3).any(|w| (w[0] & 0xf8) == 0x48 && w[1] == 0x29 && (w[2] >> 6) == 3);
        if !has_sub2 {
            continue;
        }
        for &g_tot in &total1 {
            if reads2.contains(&g_tot) && writes2.contains(&g_tot) {
                if let Some(&g_bud) = budget1.iter().find(|&&b| b != g_tot) {
                    hits.push((g_bud, g_tot));
                }
            }
        }
    }
    if hits.len() != 1 {
        return Err(format!("sites: expected 1 loader budget/total pair, found {}", hits.len()));
    }
    Ok(hits[0])
}

/// Discovers the opt-in `gfx_fsr_select` patch site structurally from the PE import table:
///   `amd_fidelityfx_loader_xbox.dll!ffxCreateContext` IAT slot
///     -> `jmp [rip+disp32]` import thunk
///     -> calling `.pdata` virtual method (upscaler `Create`)
///     -> enclosing read-only vtable
///     -> vtable-initializing constructor writing the global singleton
///     -> singleton getter function (`lea rax, [rip+disp32]`)
///     -> active-upscaler selector called immediately before `mov ecx, eax; call <getter>`
///     -> 10-byte conditional-select epilogue `test al, al; mov eax, imm32; cmovne eax, ecx`
///
/// Patched only when `VICTORY_FSR_DLL` is set (`if-env VICTORY_FSR_DLL`) to `mov eax, ecx; nop*8`
/// so the FidelityFX upscaler path is chosen on the default profile too while keeping default runs
/// byte-for-byte unchanged.
fn find_gfx_fsr_select(pe: &PeFile) -> Result<PatchSite, String> {
    let iat_rva = pe
        .find_import_iat_rva("amd_fidelityfx_loader_xbox.dll", "ffxCreateContext")
        .ok_or("sites: ffxCreateContext import from amd_fidelityfx_loader_xbox.dll not found")?;

    let t_sec = pe.text_section();
    let t_rva = t_sec.rva;
    let text = pe.text_bytes();
    let t_end = t_rva + text.len();

    // 1) Find `jmp qword ptr [rip + disp32]` (`FF 25 disp32`) targeting the IAT slot.
    let mut thunks = Vec::new();
    let mut i = 0;
    while i + 6 <= text.len() {
        if text[i] == 0xff && text[i + 1] == 0x25 {
            let target = (t_rva as isize + i as isize + 6 + i32_at(text, i + 2) as isize) as usize;
            if target == iat_rva {
                thunks.push(t_rva + i);
            }
        }
        i += 1;
    }
    if thunks.len() != 1 {
        return Err(format!("sites: expected 1 ffxCreateContext IAT thunk, found {}", thunks.len()));
    }
    let thunk_rva = thunks[0];

    // 2) Find the `.pdata` function calling the thunk (`E8 rel32`).
    let mut create_fns = HashSet::new();
    i = 0;
    while i + 5 <= text.len() {
        if text[i] == 0xe8 {
            let ins_rva = t_rva + i;
            let target = (ins_rva as isize + 5 + i32_at(text, i + 1) as isize) as usize;
            if target == thunk_rva {
                if let Some((_, f)) = pe.func_containing(ins_rva) {
                    create_fns.insert(f.0);
                }
            }
        }
        i += 1;
    }
    if create_fns.len() != 1 {
        return Err(format!("sites: expected 1 ffxCreateContext caller function, found {}", create_fns.len()));
    }
    let create_va = pe.image_base + *create_fns.iter().next().unwrap() as u64;

    // 3) Locate `create_va` in read-only data sections and walk back to the vtable start.
    let is_code_va = |va: u64| -> bool {
        va.checked_sub(pe.image_base)
            .and_then(|d| usize::try_from(d).ok())
            .is_some_and(|r| r >= t_rva && r < t_end)
    };
    let mut vtable_starts = HashSet::new();
    for sec in &pe.sections {
        if (sec.chars & 0x2000_0000 != 0) || (sec.chars & 0x8000_0000 != 0) {
            continue; // skip executable and writable sections
        }
        let sb = pe.section_bytes(sec);
        let mut off = 0usize;
        while off + 8 <= sb.len() {
            if u64_at(sb, off) == create_va {
                let mut start_off = off;
                while start_off >= 8 && is_code_va(u64_at(sb, start_off - 8)) {
                    start_off -= 8;
                }
                vtable_starts.insert(sec.rva + start_off);
            }
            off += 8;
        }
    }
    if vtable_starts.len() != 1 {
        return Err(format!("sites: expected 1 FSR vtable start, found {}", vtable_starts.len()));
    }
    let vtable_rva = *vtable_starts.iter().next().unwrap();

    // 4) Find `lea reg, [rip + disp32]` targeting `vtable_rva`, then the subsequent
    //    `mov [rip + disp32], reg` storing that vtable into the global singleton object.
    let mut singletons = HashSet::new();
    i = 0;
    while i + 7 <= text.len() {
        let rex = text[i];
        if (rex == 0x48 || rex == 0x4c) && text[i + 1] == 0x8d && (text[i + 2] & 0xc7) == 0x05 {
            let ins_rva = t_rva + i;
            let target = (ins_rva as isize + 7 + i32_at(text, i + 3) as isize) as usize;
            if target == vtable_rva {
                let vt_reg = (((rex >> 2) & 1) << 3) | ((text[i + 2] >> 3) & 7);
                let scan_end = (i + 96).min(text.len().saturating_sub(7));
                for j in (i + 7)..=scan_end {
                    let r2 = text[j];
                    if (r2 == 0x48 || r2 == 0x4c) && text[j + 1] == 0x89 && (text[j + 2] & 0xc7) == 0x05 {
                        let src_reg = (((r2 >> 2) & 1) << 3) | ((text[j + 2] >> 3) & 7);
                        if src_reg == vt_reg {
                            let s_rva = (t_rva as isize + j as isize + 7 + i32_at(text, j + 3) as isize) as usize;
                            if pe.va_in_writable_data(pe.image_base + s_rva as u64) {
                                singletons.insert(s_rva);
                                break;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    if singletons.len() != 1 {
        return Err(format!("sites: expected 1 FSR singleton object, found {}", singletons.len()));
    }
    let singleton_rva = *singletons.iter().next().unwrap();

    // 5) Find the singleton getter function (`lea rax, [rip + disp32]` targeting `singleton_rva`).
    let mut getters = HashSet::new();
    i = 0;
    while i + 7 <= text.len() {
        if text[i] == 0x48 && text[i + 1] == 0x8d && text[i + 2] == 0x05 {
            let ins_rva = t_rva + i;
            let target = (ins_rva as isize + 7 + i32_at(text, i + 3) as isize) as usize;
            if target == singleton_rva {
                if let Some((_, f)) = pe.func_containing(ins_rva) {
                    getters.insert(f.0);
                }
            }
        }
        i += 1;
    }
    if getters.len() != 1 {
        return Err(format!("sites: expected 1 upscaler singleton getter, found {}", getters.len()));
    }
    let getter_rva = *getters.iter().next().unwrap();

    // 6) Find `call <selector>; mov ecx, eax; call <getter>` (`E8 disp32; 89 C1; E8 disp32`).
    let mut selectors = HashSet::new();
    i = 0;
    while i + 12 <= text.len() {
        if text[i] == 0xe8 && text[i + 5] == 0x89 && text[i + 6] == 0xc1 && text[i + 7] == 0xe8 {
            let call2_rva = t_rva + i + 7;
            let tgt2 = (call2_rva as isize + 5 + i32_at(text, i + 8) as isize) as usize;
            if tgt2 == getter_rva {
                let call1_rva = t_rva + i;
                let tgt1 = (call1_rva as isize + 5 + i32_at(text, i + 1) as isize) as usize;
                if let Some((_, f)) = pe.func_containing(tgt1) {
                    if f.0 == tgt1 {
                        selectors.insert(f);
                    }
                }
            }
        }
        i += 1;
    }
    if selectors.len() != 1 {
        return Err(format!("sites: expected 1 active-upscaler selector function, found {}", selectors.len()));
    }
    let sel_fn = *selectors.iter().next().unwrap();
    let sel_code = pe.func_bytes(sel_fn).ok_or("sites: upscaler selector bytes unreadable")?;

    // 7) Inside the selector, find the unique 10-byte conditional-select sequence:
    //    `test al, al` (84 c0); `mov eax, imm32` (b8 xx 00 00 00); `cmovne eax, ecx` (0f 45 c1).
    let mut matches = Vec::new();
    for off in 0..sel_code.len().saturating_sub(9) {
        let w = &sel_code[off..off + 10];
        if w[0] == 0x84
            && w[1] == 0xc0
            && w[2] == 0xb8
            && w[3] != 0
            && w[4..10] == [0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1]
        {
            matches.push(sel_fn.0 + off);
        }
    }
    if matches.len() != 1 {
        return Err(format!("sites: expected 1 conditional-select epilogue in upscaler selector, found {}", matches.len()));
    }
    // Replace with `mov eax, ecx; nop * 8` (10 bytes), enabled only when `VICTORY_FSR_DLL` is set.
    make_patch(pe, "gfx_fsr_select", matches[0], 10, "if-env VICTORY_FSR_DLL 89c89090909090909090")
}

pub fn discover_runtime_sites(pe: &PeFile) -> Result<DiscoveredSites, String> {
    let caller_counts = pe.caller_counts();

    let mut gfx_patches = find_gfx_copies(pe)?;
    gfx_patches.push(find_gfx_gate_written(pe)?);
    let (fence_table, retire_patches) = find_fence_and_retires(pe, &caller_counts)?;
    gfx_patches.extend(retire_patches);
    let (output_patches, output_globals) = find_output_sites(pe)?;
    gfx_patches.extend(output_patches);
    gfx_patches.extend(find_hang_traps(pe)?);
    gfx_patches.push(find_gfx_fsr_select(pe)?);

    let mut gfx_sites = vec![("fence_table".into(), fence_table)];
    gfx_sites.extend(output_globals);

    let (mut mem_patches, chunk_size_word) = find_mem_chunk_pops(pe, &caller_counts)?;
    mem_patches.push(find_mem_area_pages(pe)?);

    let (loader_budget_word, loader_total_word) = find_loader_words(pe)?;
    let mem_sites = vec![
        ("loader_budget_word".into(), loader_budget_word),
        ("loader_total_word".into(), loader_total_word),
        ("chunk_size_word".into(), chunk_size_word),
    ];

    Ok(DiscoveredSites { gfx_patches, mem_patches, gfx_sites, mem_sites })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_vmovups_copy_pairs_for_2byte_and_3byte_vex() {
        // vmovups ymm0, [rax] (c5 fc 10 00); vmovups [rsi + rcx*1], ymm0 (c5 fc 11 04 0e) -> 9 bytes
        let code1 = [0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x0e];
        assert_eq!(match_vmovups_copy_pair(&code1, 0), Some((9, 0, 1, 6)));

        // vmovups ymm0, [r10] (c4 c1 7c 10 02); vmovups [rsi + r9*1], ymm0 (c4 a1 7c 11 04 0e) -> 11 bytes
        let code2 = [0xc4, 0xc1, 0x7c, 0x10, 0x02, 0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x0e];
        assert_eq!(match_vmovups_copy_pair(&code2, 0), Some((11, 10, 9, 6)));

        // vmovups ymm0, [rax] (c5 fc 10 00); vmovups [r8 + r9*1], ymm0 (c4 81 7c 11 04 08) -> 10 bytes
        let code3 = [0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x08];
        assert_eq!(match_vmovups_copy_pair(&code3, 0), Some((10, 0, 9, 8)));
    }

    #[test]
    fn fnv1a64_matches_standard_test_vector() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn finds_fps_apply_call_hook_before_frame_rate_limit_read() {
        // Synthetic function snippet:
        //   0x00: mov rcx, rsi             (48 89 f1)
        //   0x03: call +0x123456           (e8 56 34 12 00)  <- expected hook offset = 3
        //   0x08: mov ecx, [rsi+0x144]     (8b 8e 44 01 00 00)
        //   0x0e: call +0x10               (e8 10 00 00 00)
        //   0x13: mov eax, [rsi+0x210]     (8b 86 10 02 00 00)
        //   0x19: mov edx, 1000            (ba e8 03 00 00)
        let code = [
            0x48, 0x89, 0xf1,
            0xe8, 0x56, 0x34, 0x12, 0x00,
            0x8b, 0x8e, 0x44, 0x01, 0x00, 0x00,
            0xe8, 0x10, 0x00, 0x00, 0x00,
            0x8b, 0x86, 0x10, 0x02, 0x00, 0x00,
            0xba, 0xe8, 0x03, 0x00, 0x00,
        ];
        assert_eq!(find_fps_apply_call_in_func(&code), Some(3));

        // Extended base register (r14 = 14):
        //   0x00: mov rcx, r14             (4c 89 f1)
        //   0x03: call +0                  (e8 00 00 00 00)
        //   0x08: mov eax, [r14+0x210]     (41 8b 86 10 02 00 00)
        //   0x0f: mov edx, 1000            (ba e8 03 00 00)
        let code_r14 = [
            0x4c, 0x89, 0xf1,
            0xe8, 0x00, 0x00, 0x00, 0x00,
            0x41, 0x8b, 0x86, 0x10, 0x02, 0x00, 0x00,
            0xba, 0xe8, 0x03, 0x00, 0x00,
        ];
        assert_eq!(find_fps_apply_call_in_func(&code_r14), Some(3));
    }
}
