//! Clean-room structural discovery of `shader.pack.txt` from the user's own executable and
//! `shaders.rpf`. Zero game bytes, addresses, keys, or hashes appear in source code.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use shader::pack::{Cipher, Exe, Pack, Sites};
use shader::store::Store;

use super::pe::{u16_at, u32_at, u64_at, PeFile};

#[derive(Debug, Clone)]
pub struct PackSites {
    pub pack_magic: u32,
    pub header_context_select: u64,
    pub header_key_id: u32,
    pub header_iv: u64,
    pub cipher_kind: u16,
    pub key_table: u64,
    pub key_table_entries: usize,
    pub key_map_decrypt: u32,
    pub key_blob_magic: u32,
    pub cipher_in_tables: u64,
    pub cipher_round_tables: u64,
    pub column_entry: u64,
    pub column_name: u64,
    pub column_chunked: u64,
    pub store_magic: u32,
    pub sgd_magic: u32,
    pub wrap_magic: u16,
    pub wrap_codec_deflate: u8,
    pub priv_tag: u16,
}

impl PackSites {
    pub fn format(&self) -> String {
        format!(
            "# shader.pack.txt: generated locally by victory-setup from your own executable and shaders.rpf.\n\
             pack_magic              {:#010x}\n\
             header_context_select   {}\n\
             header_key_id           {:#010x}\n\
             header_iv               {:#x}\n\
             cipher_kind             {:#x}\n\
             key_table               {:#x}\n\
             key_table_entries       {}\n\
             key_map_decrypt         {:#010x}\n\
             key_blob_magic          {:#010x}\n\
             cipher_in_tables        {:#x}\n\
             cipher_round_tables     {:#x}\n\
             column_entry            {:#018x}\n\
             column_name             {:#018x}\n\
             column_chunked          {:#018x}\n\
             store_magic             {:#010x}\n\
             sgd_magic               {:#010x}\n\
             wrap_magic              {:#06x}\n\
             wrap_codec_deflate      {}\n\
             priv_tag                {:#06x}\n",
            self.pack_magic,
            self.header_context_select,
            self.header_key_id,
            self.header_iv,
            self.cipher_kind,
            self.key_table,
            self.key_table_entries,
            self.key_map_decrypt,
            self.key_blob_magic,
            self.cipher_in_tables,
            self.cipher_round_tables,
            self.column_entry,
            self.column_name,
            self.column_chunked,
            self.store_magic,
            self.sgd_magic,
            self.wrap_magic,
            self.wrap_codec_deflate,
            self.priv_tag,
        )
    }
}

#[inline]
fn align(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

/// Returns true iff `buf` is 4096 bytes arranged as 16 consecutive bijective permutations of `0..=255`.
fn is_16_bijections(buf: &[u8]) -> bool {
    if buf.len() != 4096 {
        return false;
    }
    for tbl in buf.chunks_exact(256) {
        let mut seen = [0u64; 4];
        for &b in tbl {
            let word = usize::from(b >> 6);
            let bit = 1u64 << (b & 63);
            if seen[word] & bit != 0 {
                return false;
            }
            seen[word] |= bit;
        }
    }
    true
}

#[derive(Clone)]
struct KeyEntry {
    id: u32,
    blob_va: u64,
    blob_magic: u32,
    rk: [u32; 60],
    out: Vec<u8>,
}

const KEY_BLOB_LEN: u64 = 4 + 240 + 4096;

/// Locates the `{u64 map_key, u64 blob_va, u64 blob_len}` key table in non-executable PE sections.
fn find_key_table(pe: &PeFile) -> Result<(u64, usize, u32, Vec<KeyEntry>), String> {
    let check_entry = |sec_bytes: &[u8], off: usize| -> Option<(u64, u64, u64)> {
        if off + 24 > sec_bytes.len() {
            return None;
        }
        let mk = u64_at(sec_bytes, off);
        let bva = u64_at(sec_bytes, off + 8);
        let blen = u64_at(sec_bytes, off + 16);
        if blen == KEY_BLOB_LEN && mk != 0 {
            let blob = pe.read_va(bva, KEY_BLOB_LEN as usize)?;
            if is_16_bijections(&blob[244..]) {
                return Some((mk, bva, blen));
            }
        }
        None
    };

    let valid_any_entry = |sec_bytes: &[u8], off: usize| -> bool {
        if off + 24 > sec_bytes.len() {
            return false;
        }
        let mk = u64_at(sec_bytes, off);
        let bva = u64_at(sec_bytes, off + 8);
        let blen = u64_at(sec_bytes, off + 16);
        mk != 0 && blen >= 16 && blen <= 65536 && pe.va_is_readable(bva, blen as usize)
    };

    let mut best: Option<(u64, usize, u32, Vec<KeyEntry>)> = None;

    for sec in &pe.sections {
        // Non-executable sections only.
        if sec.chars & 0x2000_0000 != 0 {
            continue;
        }
        let sb = pe.section_bytes(sec);
        let mut off = 0usize;
        while off + 24 <= sb.len() {
            if check_entry(sb, off).is_some() {
                // Count contiguous valid 4340-byte entries starting here.
                let mut end = off;
                while check_entry(sb, end).is_some() {
                    end += 24;
                }
                let run = (end - off) / 24;
                if run >= 4 {
                    // Extend backward/forward across adjacent valid table entries (including shorter
                    // or alternate-flag entries belonging to the same table).
                    let map_lo = u64_at(sb, off) as u32;
                    let mut start = off;
                    while start >= 24 && valid_any_entry(sb, start - 24) {
                        start -= 24;
                    }
                    while end + 24 <= sb.len() && valid_any_entry(sb, end) {
                        end += 24;
                    }
                    let count = (end - start) / 24;
                    let mut entries = Vec::new();
                    for i in 0..count {
                        let eo = start + i * 24;
                        let mk = u64_at(sb, eo);
                        let bva = u64_at(sb, eo + 8);
                        let blen = u64_at(sb, eo + 16);
                        if blen == KEY_BLOB_LEN && (mk as u32) == map_lo {
                            if let Some(blob) = pe.read_va(bva, KEY_BLOB_LEN as usize) {
                                if is_16_bijections(&blob[244..]) {
                                    entries.push(KeyEntry {
                                        id: (mk >> 32) as u32,
                                        blob_va: bva,
                                        blob_magic: u32_at(blob, 0),
                                        rk: std::array::from_fn(|k| u32_at(blob, 4 + k * 4)),
                                        out: blob[244..].to_vec(),
                                    });
                                }
                            }
                        }
                    }
                    let table_va = pe.image_base + (sec.rva + start) as u64;
                    if best.as_ref().is_none_or(|b| entries.len() > b.3.len()) {
                        best = Some((table_va, count, map_lo, entries));
                    }
                    off = end;
                    continue;
                }
            }
            off += 8;
        }
    }

    best.ok_or_else(|| "pack setup: could not locate table-cipher key table in executable".into())
}

/// Locates standalone 16x256 input bijection tables followed at +0x1000 by 16 KiB round tables.
fn find_cipher_tables(pe: &PeFile, key_entries: &[KeyEntry]) -> Vec<u64> {
    let mut out = Vec::new();
    for sec in &pe.sections {
        if sec.chars & 0x2000_0000 != 0 {
            continue;
        }
        let sb = pe.section_bytes(sec);
        let mut off = 0usize;
        while off + 0x5000 <= sb.len() {
            if is_16_bijections(&sb[off..off + 0x1000]) {
                let va = pe.image_base + (sec.rva + off) as u64;
                let inside_blob = key_entries.iter().any(|k| va >= k.blob_va && va < k.blob_va + KEY_BLOB_LEN);
                if !inside_blob {
                    out.push(va);
                    off += 0x1000;
                    continue;
                }
            }
            off += 16;
        }
    }
    out
}

/// Locates the 16-byte `header_iv` in non-executable PE sections given decrypted block-0 pre-XOR
/// bytes `raw_p0` and the expected type-1 key directory offset `off_type1` inside `p2`.
fn find_header_iv(
    pe: &PeFile,
    raw_p0: &[u8; 16],
    off_type1: usize,
    bag_len: usize,
    nkeys: usize,
) -> Result<u64, String> {
    // Expected 8-byte key-directory entry for type 1: {u16 type=1, u16 pad=0, u32 off_type1}.
    let mut target_entry = [0u8; 8];
    target_entry[0..2].copy_from_slice(&1u16.to_le_bytes());
    target_entry[4..8].copy_from_slice(&(off_type1 as u32).to_le_bytes());

    let entry_valid = |e: &[u8]| -> bool {
        let ty = u16_at(e, 0);
        let pad = u16_at(e, 2);
        let off = u32_at(e, 4) as usize;
        pad == 0 && (ty == 0 || (ty <= 32 && off < bag_len))
    };

    // Fast exact match: if the type-1 entry sits in slot 0 (bytes 0..8) or slot 1 (bytes 8..16) of p1 block 0.
    for slot in [0usize, 8] {
        let want8: [u8; 8] = std::array::from_fn(|k| raw_p0[slot + k] ^ target_entry[k]);
        for sec in &pe.sections {
            if sec.chars & 0x2000_0000 != 0 {
                continue;
            }
            let sb = pe.section_bytes(sec);
            let mut pos = 0usize;
            while pos + 16 <= sb.len() {
                if let Some(rel) = sb[pos..].windows(8).position(|w| w == want8) {
                    let hit = pos + rel;
                    if hit >= slot && hit - slot + 16 <= sb.len() {
                        let cand_off = hit - slot;
                        let iv = &sb[cand_off..cand_off + 16];
                        let dec: [u8; 16] = std::array::from_fn(|k| raw_p0[k] ^ iv[k]);
                        let other = 8 - slot;
                        let other_ok = if nkeys == 1 {
                            dec[other..other + 8] == [0u8; 8]
                        } else {
                            entry_valid(&dec[other..other + 8])
                        };
                        if other_ok {
                            return Ok(pe.image_base + (sec.rva + cand_off) as u64);
                        }
                    }
                    pos = hit + 1;
                } else {
                    break;
                }
            }
        }
    }

    Err("pack setup: could not locate header_iv in executable".into())
}

pub fn discover_pack_sites(pe: &PeFile, exe_path: &Path, rpf_path: &Path) -> Result<PackSites, String> {
    let mut rpf = File::open(rpf_path).map_err(|e| format!("{}: {e}", rpf_path.display()))?;
    let rpf_len = rpf.metadata().map_err(|e| e.to_string())?.len();
    let mut hdr = vec![0u8; 0x40];
    rpf.read_exact(&mut hdr).map_err(|e| format!("{}: {e}", rpf_path.display()))?;

    let pack_magic = u32_at(&hdr, 0);
    let total = u32_at(&hdr, 4) as usize;
    let main = u32_at(&hdr, 8) as usize;
    if total < 0x40 || main > total || (total as u64) > rpf_len {
        return Err("pack setup: shaders.rpf header sizes are out of range".into());
    }
    hdr.resize(total, 0);
    rpf.read_exact(&mut hdr[0x40..]).map_err(|e| format!("{}: {e}", rpf_path.display()))?;

    let nkeys = u16_at(&hdr, 0x1a) as usize;
    let bag = u32_at(&hdr, 0x1c) as usize;
    let ncols = u16_at(&hdr, 0x20) as usize;
    let ntail = u16_at(&hdr, 0x22) as usize;
    let nent = u32_at(&hdr, 0x24) as usize;
    let cw = hdr[0x2c] as usize;
    let crypt = hdr[0x2e];
    let plain = u32_at(&hdr, 0x30) as usize;
    let header_context_select = u64::from(crypt >> 1);

    let p1 = 0x40usize;
    let p1_len = align(nkeys * 8, 16);
    let p2 = p1 + p1_len;
    let p3 = align(p2 + bag, 16);
    let p4 = p3 + ncols * 0x18;
    let nmain = ncols.checked_sub(ntail).ok_or("pack setup: ntail > ncols")?;
    let p5 = align(p4 + nmain * nent * cw, 8);
    if !(p5 <= main && plain <= bag) {
        return Err("pack setup: shaders.rpf header sections do not fit".into());
    }

    let (key_table, key_table_entries, key_map_decrypt, key_entries) = find_key_table(pe)?;
    let cipher_cands = find_cipher_tables(pe, &key_entries);
    if cipher_cands.is_empty() {
        return Err("pack setup: no candidate cipher input tables found in executable".into());
    }

    // Index key entries by (blob_magic, id) for fast stage-2 lookups.
    let mut by_magic_id: HashMap<(u32, u32), &KeyEntry> = HashMap::new();
    for k in &key_entries {
        by_magic_id.insert((k.blob_magic, k.id), k);
    }

    // Stage 1's p2 CBC decryption starts from the last ciphertext block of p1, independent of header_iv!
    let p1_last_ct: [u8; 16] = hdr[p1 + p1_len - 16..p1 + p1_len].try_into().unwrap();
    let enc_bag_len = bag - plain;

    let mut solved: Option<(u64, u64, u32, u32, u16, usize, Vec<u8>)> = None;

    'search: for &in_va in &cipher_cands {
        let round_va = in_va + 0x1000;
        let Some(inb) = pe.read_va(in_va, 4096) else { continue };
        let Some(tt) = pe.read_va(round_va, 16 * 1024) else { continue };
        let t: Vec<[u32; 256]> = (0..16).map(|k| std::array::from_fn(|i| u32_at(tt, k * 1024 + i * 4))).collect();

        for ke in &key_entries {
            let c1 = Cipher::from_parts(inb.to_vec(), t.clone(), ke.rk, ke.out.clone());
            let mut bag_buf = hdr[p2..p2 + enc_bag_len].to_vec();
            let mut iv = p1_last_ct;
            if c1.cbc(&mut bag_buf, &mut iv).is_err() {
                continue;
            }
            // Scan decrypted key bag for a valid stage-2 key context: {u32 id2, u16 cipher_kind, [u8; 16] iv2}.
            for off in 0..=bag_buf.len().saturating_sub(22) {
                let id2 = u32_at(&bag_buf, off);
                let ckind = u16_at(&bag_buf, off + 4);
                if ckind == 0 || ckind > 0x40 {
                    continue;
                }
                let Some(ke2) = by_magic_id.get(&(ke.blob_magic, id2)) else { continue };
                let iv2: [u8; 16] = bag_buf[off + 6..off + 22].try_into().unwrap();
                let c2 = Cipher::from_parts(inb.to_vec(), t.clone(), ke2.rk, ke2.out.clone());

                let mut h_try = hdr.clone();
                h_try[p2..p2 + enc_bag_len].copy_from_slice(&bag_buf);
                let mut iv_m = iv2;
                if c2.cbc(&mut h_try[p2 + enc_bag_len..main], &mut iv_m).is_err() {
                    continue;
                }
                // Validate column descriptors at p3.
                let mut strides = Vec::with_capacity(ncols);
                let mut valid_cols = true;
                for ci in 0..ncols {
                    let co = p3 + ci * 0x18;
                    let chash = u64_at(&h_try, co);
                    let coff = u32_at(&h_try, co + 0x0c) as usize;
                    let cstride = u16_at(&h_try, co + 0x10) as usize;
                    if chash == 0 || cstride == 0 || cstride > 128 || coff >= total {
                        valid_cols = false;
                        break;
                    }
                    strides.push((chash, coff, cstride));
                }
                if !valid_cols || strides.iter().filter(|x| x.2 == 24).count() != 1 {
                    continue;
                }
                let mut iv_t = iv2;
                if c2.cbc(&mut h_try[main..total], &mut iv_t).is_err() {
                    continue;
                }
                // Cross-check entry offsets/sizes against rpf_len to rule out false positives.
                let entry_ci = strides.iter().position(|x| x.2 == 24).unwrap();
                let tail = main;
                let tail_base = align(tail + ntail * nent * cw, 8);
                let mut entries_ok = true;
                for e in 0..nent {
                    let (cell, base, idx, w) = if entry_ci < nmain { (p4, p5, entry_ci, nmain) } else { (tail, tail_base, entry_ci - nmain, ntail) };
                    let row = h_try[cell + e * w + idx];
                    if row == 0xff {
                        entries_ok = false;
                        break;
                    }
                    let at = base + strides[entry_ci].1 + 24 * usize::from(row);
                    if at + 24 > h_try.len() {
                        entries_ok = false;
                        break;
                    }
                    let e_off = (u64_at(&h_try, at) & ((1 << 40) - 1)) << 4;
                    let e_stored = (u64_at(&h_try, at + 8) & ((1 << 40) - 1)) << 4;
                    if e_off == 0 || e_off + e_stored > rpf_len {
                        entries_ok = false;
                        break;
                    }
                }
                if !entries_ok {
                    continue;
                }
                solved = Some((in_va, round_va, ke.id, ke.blob_magic, ckind, off, h_try));
                break 'search;
            }
        }
    }

    let (cipher_in_tables, cipher_round_tables, header_key_id, key_blob_magic, cipher_kind, off_type1, h_dec) =
        solved.ok_or("pack setup: trial decryption of shaders.rpf failed for all cipher/key candidates")?;

    // Compute raw block-0 decryption of p1 and locate header_iv in the executable.
    let inb = pe.read_va(cipher_in_tables, 4096).unwrap().to_vec();
    let tt = pe.read_va(cipher_round_tables, 16 * 1024).unwrap();
    let t: Vec<[u32; 256]> = (0..16).map(|k| std::array::from_fn(|i| u32_at(tt, k * 1024 + i * 4))).collect();
    let ke1 = by_magic_id[&(key_blob_magic, header_key_id)];
    let c1 = Cipher::from_parts(inb, t, ke1.rk, ke1.out.clone());
    let raw_p0 = c1.block(&hdr[p1..p1 + 16]);
    let header_iv = find_header_iv(pe, &raw_p0, off_type1, bag, nkeys)?;

    // Identify column_entry (stride 24), column_chunked (stride 8 with mode 3 chunk header), column_name (other stride 8).
    let tail = main;
    let tail_base = align(tail + ntail * nent * cw, 8);
    let cols: Vec<(u64, usize, usize)> = (0..ncols)
        .map(|ci| {
            let co = p3 + ci * 0x18;
            (u64_at(&h_dec, co), u32_at(&h_dec, co + 0x0c) as usize, u16_at(&h_dec, co + 0x10) as usize)
        })
        .collect();
    let col_val = |ci: usize, e: usize| -> Option<usize> {
        let (cell, base, idx, w) = if ci < nmain { (p4, p5, ci, nmain) } else { (tail, tail_base, ci - nmain, ntail) };
        let row = h_dec[cell + e * w + idx];
        (row != 0xff).then(|| base + cols[ci].1 + cols[ci].2 * usize::from(row))
    };

    let mut column_entry = None;
    let mut column_chunked = None;
    let mut name_cands: Vec<(usize, u64, usize, Vec<u64>)> = Vec::new();
    for (ci, &(hash, _, stride)) in cols.iter().enumerate() {
        if stride == 24 {
            column_entry = Some(hash);
        } else if stride == 8 {
            // Check if any entry has a valid mode-3 chunk directory in this column.
            let is_chunk_col = (0..nent).any(|e| {
                let Some(v) = col_val(ci, e) else { return false };
                if v + 8 > h_dec.len() || h_dec[v + 7] != 3 {
                    return false;
                }
                let rec_off = v + u32_at(&h_dec, v) as usize;
                let rec_cnt = u16_at(&h_dec, v + 4) as usize;
                rec_cnt > 0
                    && rec_off + rec_cnt * 8 <= h_dec.len()
                    && (0..rec_cnt).all(|k| ((u64_at(&h_dec, rec_off + 8 * k) >> 60) & 3) == 3)
            });
            if is_chunk_col {
                column_chunked = Some(hash);
            } else {
                let vals: Vec<u64> = (0..nent).filter_map(|e| col_val(ci, e).map(|v| u64_at(&h_dec, v))).collect();
                name_cands.push((ci, hash, usize::from(ci >= nmain), vals));
            }
        }
    }
    // Name hash column: present for all entries, distinct 64-bit hashes with high bit entropy (both halves non-zero).
    let column_name = name_cands
        .iter()
        .find(|&&(_, _, _, ref vals)| {
            vals.len() == nent
                && vals.iter().all(|&x| (x >> 32) != 0 && (x as u32) != 0)
                && vals.iter().collect::<std::collections::HashSet<_>>().len() == nent
        })
        .map(|x| x.1)
        .or_else(|| name_cands.first().map(|x| x.1));
    let column_entry = column_entry.ok_or("pack setup: column_entry not found")?;
    let column_chunked = column_chunked.ok_or("pack setup: column_chunked not found")?;
    let column_name = column_name.ok_or("pack setup: column_name not found")?;

    // Open shaders.rpf through the real `shader::pack::Pack` to verify our keys and read entry magics.
    let tmp_sites = PackSites {
        pack_magic,
        header_context_select,
        header_key_id,
        header_iv,
        cipher_kind,
        key_table,
        key_table_entries,
        key_map_decrypt,
        key_blob_magic,
        cipher_in_tables,
        cipher_round_tables,
        column_entry,
        column_name,
        column_chunked,
        store_magic: 0,
        sgd_magic: 0,
        wrap_magic: 0,
        wrap_codec_deflate: 0,
        priv_tag: 0,
    };
    let tmp_path = std::env::temp_dir().join(format!("victory-setup-pack-{}.txt", std::process::id()));
    std::fs::write(&tmp_path, tmp_sites.format()).map_err(|e| e.to_string())?;
    let sites = Sites::load(&tmp_path);
    let _ = std::fs::remove_file(&tmp_path);
    let sites = sites?;

    let exe = Exe::load(exe_path)?;
    let mut pack = Pack::open(rpf_path, &exe, &sites)?;

    let mut store_magic = None;
    let mut sgd_magic_counts: HashMap<u32, usize> = HashMap::new();
    let mut wrap_info: Option<(u16, u8, u16)> = None;

    for e in pack.entries.clone() {
        let bytes = pack.read(&e)?;
        if bytes.len() < 16 {
            continue;
        }
        let m = u32_at(&bytes, 0);
        if !e.chunks.is_empty() {
            if Store::parse(&bytes, m).is_ok() {
                store_magic = Some(m);
            }
        } else {
            *sgd_magic_counts.entry(m).or_insert(0) += 1;
            if wrap_info.is_none() {
                // Find the first valid wrapped raw-DEFLATE DXBC container with a PRIV chunk.
                let mut o = 0usize;
                while o + 16 <= bytes.len() {
                    if bytes[o + 3] == 0 && bytes[o + 2] != 0 && bytes[o + 2] < 32 {
                        let st = u32_at(&bytes, o + 4) as usize;
                        let un = u32_at(&bytes, o + 8) as usize;
                        if st >= 16 && st <= 4 * 1024 * 1024 && un >= 32 && un <= 16 * 1024 * 1024 && o + 12 + st <= bytes.len() {
                            // Fast check: raw DEFLATE final/non-final valid block type (bits 1..3 != 3).
                            let b0 = bytes[o + 12];
                            if ((b0 >> 1) & 3) != 3 {
                                let mut dec = vec![0u8; un];
                                if let Ok((_, n)) = host::inflate::inflate(&bytes[o + 12..o + 12 + st], &mut dec) {
                                    if n == un && dec.starts_with(b"DXBC") {
                                        if let Some(priv_chunk) = shader::container::chunk(&dec, b"PRIV") {
                                            if priv_chunk.len() >= 2 {
                                                let tag = u16_at(priv_chunk, 0);
                                                if shader::rootsig::decode(priv_chunk, tag).is_ok() {
                                                    wrap_info = Some((u16_at(&bytes, o), bytes[o + 2], tag));
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    o += 1;
                }
            }
        }
    }

    let store_magic = store_magic.ok_or("pack setup: program store entry not found in shaders.rpf")?;
    let sgd_magic = sgd_magic_counts
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(m, _)| m)
        .ok_or("pack setup: no SGD container entries found in shaders.rpf")?;
    let (wrap_magic, wrap_codec_deflate, priv_tag) =
        wrap_info.ok_or("pack setup: no wrapped DXBC container with PRIV root signature found in shaders.rpf")?;

    Ok(PackSites {
        pack_magic,
        header_context_select,
        header_key_id,
        header_iv,
        cipher_kind,
        key_table,
        key_table_entries,
        key_map_decrypt,
        key_blob_magic,
        cipher_in_tables,
        cipher_round_tables,
        column_entry,
        column_name,
        column_chunked,
        store_magic,
        sgd_magic,
        wrap_magic,
        wrap_codec_deflate,
        priv_tag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bijection_detector_accepts_16_permutations_and_rejects_duplicates() {
        let mut ok = vec![0u8; 4096];
        for t in 0..16 {
            for i in 0..256 {
                ok[t * 256 + i] = ((i * 13 + t * 7) & 255) as u8;
            }
        }
        assert!(is_16_bijections(&ok));
        ok[3 * 256 + 5] = ok[3 * 256 + 4];
        assert!(!is_16_bijections(&ok));
        assert!(!is_16_bijections(&ok[..2048]));
    }
}
