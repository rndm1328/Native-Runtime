//! Minimal clean-room PE32+ reader, `.pdata` function index, FNV-1a 64-bit hash, and
//! x86-64 architectural instruction helpers used by `victory-setup`.

use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Section {
    pub name: String,
    pub rva: usize,
    pub v_size: usize,
    pub file_off: usize,
    pub file_size: usize,
    pub chars: u32,
}

pub struct PeFile {
    pub data: Vec<u8>,
    pub image_base: u64,
    pub sections: Vec<Section>,
    pub text_idx: usize,
    pub funcs: Vec<(usize, usize)>,
}

/// FNV-1a 64-bit hash matching `crates/host/src/pe.rs`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

#[inline]
pub fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
pub fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

#[inline]
pub fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

#[inline]
pub fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

pub fn reg64_name(reg: u8) -> &'static str {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
    ];
    NAMES[usize::from(reg & 15)]
}

impl PeFile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(data)
    }

    pub fn parse(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 0x100 || &data[0..2] != b"MZ" {
            return Err("pe: not an MZ image".into());
        }
        let pe = u32_at(&data, 0x3c) as usize;
        if data.get(pe..pe + 4) != Some(b"PE\0\0") || u16_at(&data, pe + 24) != 0x20b {
            return Err("pe: not PE32+".into());
        }
        let nsec = u16_at(&data, pe + 6) as usize;
        let opt_sz = u16_at(&data, pe + 20) as usize;
        let image_base = u64_at(&data, pe + 24 + 24);
        let st = pe + 24 + opt_sz;
        let mut sections = Vec::with_capacity(nsec);
        for i in 0..nsec {
            let o = st + i * 40;
            if o + 40 > data.len() {
                return Err("pe: truncated section table".into());
            }
            let name = std::str::from_utf8(&data[o..o + 8])
                .unwrap_or("")
                .trim_end_matches('\0')
                .to_string();
            let v_size = u32_at(&data, o + 8) as usize;
            let rva = u32_at(&data, o + 12) as usize;
            let file_size = u32_at(&data, o + 16) as usize;
            let file_off = u32_at(&data, o + 20) as usize;
            let chars = u32_at(&data, o + 36);
            sections.push(Section { name, rva, v_size, file_off, file_size, chars });
        }
        let text_idx = sections
            .iter()
            .position(|s| s.name == ".text")
            .or_else(|| sections.iter().position(|s| s.chars & 0x2000_0000 != 0))
            .ok_or("pe: no executable .text section")?;

        let mut funcs = Vec::new();
        if let Some(psec) = sections.iter().find(|s| s.name == ".pdata") {
            let end = (psec.file_off + psec.file_size).min(data.len());
            let slice = &data[psec.file_off..end];
            for rec in slice.chunks_exact(12) {
                let b = u32_at(rec, 0) as usize;
                let e = u32_at(rec, 4) as usize;
                if b == 0 {
                    break;
                }
                if e > b {
                    funcs.push((b, e));
                }
            }
            funcs.sort_unstable_by_key(|f| f.0);
        }

        Ok(Self { data, image_base, sections, text_idx, funcs })
    }

    pub fn text_section(&self) -> &Section {
        &self.sections[self.text_idx]
    }

    pub fn text_bytes(&self) -> &[u8] {
        let s = self.text_section();
        let end = (s.file_off + s.file_size).min(self.data.len());
        &self.data[s.file_off..end]
    }

    pub fn section_bytes(&self, s: &Section) -> &[u8] {
        let end = (s.file_off + s.file_size).min(self.data.len());
        &self.data[s.file_off..end]
    }

    pub fn read_rva(&self, rva: usize, n: usize) -> Option<&[u8]> {
        for s in &self.sections {
            if rva >= s.rva && rva + n <= s.rva + s.file_size {
                let off = s.file_off + (rva - s.rva);
                return self.data.get(off..off + n);
            }
        }
        None
    }

    pub fn read_va(&self, va: u64, n: usize) -> Option<&[u8]> {
        let rva = usize::try_from(va.checked_sub(self.image_base)?).ok()?;
        self.read_rva(rva, n)
    }

    pub fn read_cstr_rva(&self, rva: usize) -> Option<&str> {
        for s in &self.sections {
            if rva >= s.rva && rva < s.rva + s.file_size {
                let start = s.file_off + (rva - s.rva);
                let end = (s.file_off + s.file_size).min(self.data.len());
                let slice = self.data.get(start..end)?;
                let nul = slice.iter().position(|&b| b == 0)?;
                return std::str::from_utf8(&slice[..nul]).ok();
            }
        }
        None
    }

    /// Looks up the IAT slot RVA of named import `dll_name!sym_name` in PE32+ DataDirectory[1].
    pub fn find_import_iat_rva(&self, dll_name: &str, sym_name: &str) -> Option<usize> {
        let pe = u32_at(&self.data, 0x3c) as usize;
        let opt = pe + 24;
        let num_dirs = u32_at(&self.data, opt + 108);
        if num_dirs < 2 {
            return None;
        }
        let imp_rva = u32_at(&self.data, opt + 112 + 8) as usize;
        if imp_rva == 0 {
            return None;
        }
        for i in 0..4096usize {
            let desc = self.read_rva(imp_rva + i * 20, 20)?;
            let ilt = u32_at(desc, 0) as usize;
            let name_rva = u32_at(desc, 12) as usize;
            let iat = u32_at(desc, 16) as usize;
            if ilt == 0 && name_rva == 0 && iat == 0 {
                break;
            }
            let Some(dll) = self.read_cstr_rva(name_rva) else { continue };
            if !dll.eq_ignore_ascii_case(dll_name) {
                continue;
            }
            let thunk_rva = if ilt != 0 { ilt } else { iat };
            for idx in 0..4096usize {
                let entry = u64_at(self.read_rva(thunk_rva + idx * 8, 8)?, 0);
                if entry == 0 {
                    break;
                }
                if (entry & (1u64 << 63)) != 0 {
                    continue;
                }
                let hint_rva = entry as usize;
                if self.read_cstr_rva(hint_rva + 2) == Some(sym_name) {
                    return Some(iat + idx * 8);
                }
            }
        }
        None
    }

    pub fn va_is_readable(&self, va: u64, n: usize) -> bool {
        self.read_va(va, n).is_some()
    }

    pub fn va_in_writable_data(&self, va: u64) -> bool {
        let Some(rva) = va.checked_sub(self.image_base).and_then(|x| usize::try_from(x).ok()) else {
            return false;
        };
        self.sections.iter().any(|s| {
            let span = s.v_size.max(s.file_size);
            // IMAGE_SCN_MEM_WRITE (0x8000_0000) and not executable (0x2000_0000)
            (s.chars & 0x8000_0000 != 0) && (s.chars & 0x2000_0000 == 0) && rva >= s.rva && rva < s.rva + span
        })
    }

    pub fn func_containing(&self, rva: usize) -> Option<(usize, (usize, usize))> {
        let idx = self.funcs.partition_point(|f| f.0 <= rva).checked_sub(1)?;
        let f = self.funcs[idx];
        (rva >= f.0 && rva < f.1).then_some((idx, f))
    }

    pub fn is_func_start(&self, rva: usize) -> bool {
        self.funcs.binary_search_by_key(&rva, |f| f.0).is_ok()
    }

    pub fn func_bytes(&self, f: (usize, usize)) -> Option<&[u8]> {
        self.read_rva(f.0, f.1 - f.0)
    }

    /// Scans a code slice starting at `base_rva` for direct `E8 rel32` calls targeting a `.pdata` function start.
    pub fn direct_calls_in(&self, code: &[u8], base_rva: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 5 <= code.len() {
            if code[i] == 0xe8 {
                let rel = i32_at(code, i + 1) as isize;
                let target = (base_rva as isize + i as isize + 5 + rel) as usize;
                if self.is_func_start(target) {
                    out.push((base_rva + i, target));
                }
            }
            i += 1;
        }
        out
    }

    /// Single linear pass over all `.pdata` functions counting direct `E8` callers per target RVA.
    pub fn caller_counts(&self) -> HashMap<usize, u32> {
        let mut counts: HashMap<usize, u32> = HashMap::with_capacity(self.funcs.len() / 2);
        let t_rva = self.text_section().rva;
        let text = self.text_bytes();
        let mut i = 0;
        while i + 5 <= text.len() {
            if text[i] == 0xe8 {
                let rel = i32_at(text, i + 1) as isize;
                let target = (t_rva as isize + i as isize + 5 + rel) as usize;
                if self.is_func_start(target) {
                    *counts.entry(target).or_insert(0) += 1;
                }
            }
            i += 1;
        }
        counts
    }

    /// Extracts `(insn_rva, opcode, target_va)` for common 64-bit RIP-relative memory instructions
    /// (`REX.W + {8B,89,8D,03,2B,3B} + ModRM(mod=0,rm=5) + disp32`) inside a function slice.
    pub fn rip_refs_64(&self, code: &[u8], base_rva: usize) -> Vec<(usize, u8, u64)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 7 <= code.len() {
            let rex = code[i];
            if (rex & 0xf0) == 0x40 && (rex & 0x08) != 0 {
                let op = code[i + 1];
                if matches!(op, 0x8b | 0x89 | 0x8d | 0x03 | 0x2b | 0x3b | 0x39 | 0x01 | 0x29) && (code[i + 2] & 0xc7) == 0x05 {
                    let disp = i32_at(code, i + 3) as i64;
                    let target = (self.image_base as i64 + base_rva as i64 + i as i64 + 7 + disp) as u64;
                    out.push((base_rva + i, op, target));
                }
            }
            i += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_pe(text: &[u8], pdata: &[u8]) -> Vec<u8> {
        let mut img = vec![0u8; 0x600];
        img[0..2].copy_from_slice(b"MZ");
        img[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        let pe = 0x80;
        img[pe..pe + 4].copy_from_slice(b"PE\0\0");
        img[pe + 6..pe + 8].copy_from_slice(&3u16.to_le_bytes()); // 3 sections: .text, .data, .pdata
        img[pe + 20..pe + 22].copy_from_slice(&0xf0u16.to_le_bytes()); // opt header size
        img[pe + 24..pe + 26].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
        img[pe + 24 + 24..pe + 24 + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());

        let write_sec = |buf: &mut [u8], idx: usize, name: &[u8; 8], rva: u32, off: u32, sz: u32, chars: u32| {
            let o = pe + 24 + 0xf0 + idx * 40;
            buf[o..o + 8].copy_from_slice(name);
            buf[o + 8..o + 12].copy_from_slice(&sz.to_le_bytes());
            buf[o + 12..o + 16].copy_from_slice(&rva.to_le_bytes());
            buf[o + 16..o + 20].copy_from_slice(&sz.to_le_bytes());
            buf[o + 20..o + 24].copy_from_slice(&off.to_le_bytes());
            buf[o + 36..o + 40].copy_from_slice(&chars.to_le_bytes());
        };
        write_sec(&mut img, 0, b".text\0\0\0", 0x1000, 0x200, 0x100, 0x6000_0020);
        write_sec(&mut img, 1, b".data\0\0\0", 0x2000, 0x300, 0x100, 0xc000_0040);
        write_sec(&mut img, 2, b".pdata\0\0", 0x3000, 0x400, 0x100, 0x4000_0040);
        img[0x200..0x200 + text.len()].copy_from_slice(text);
        img[0x400..0x400 + pdata.len()].copy_from_slice(pdata);
        img
    }

    #[test]
    fn parses_synthetic_pe32plus_and_indexes_pdata() {
        // Two functions at 0x1000..0x1010 and 0x1010..0x1020; fn0 calls fn1 at +0 (rel32 = +11).
        let mut text = vec![0x90u8; 0x20];
        text[0] = 0xe8;
        text[1..5].copy_from_slice(&11i32.to_le_bytes());
        text[0x10] = 0xc3;
        let mut pdata = Vec::new();
        for (b, e) in [(0x1000u32, 0x1010u32), (0x1010u32, 0x1020u32)] {
            pdata.extend_from_slice(&b.to_le_bytes());
            pdata.extend_from_slice(&e.to_le_bytes());
            pdata.extend_from_slice(&0u32.to_le_bytes());
        }
        let pe = PeFile::parse(synthetic_pe(&text, &pdata)).unwrap();
        assert_eq!(pe.image_base, 0x1_4000_0000);
        assert_eq!(pe.funcs, vec![(0x1000, 0x1010), (0x1010, 0x1020)]);
        assert_eq!(pe.func_containing(0x1005), Some((0, (0x1000, 0x1010))));
        assert!(pe.va_in_writable_data(0x1_4000_2010));
        assert!(!pe.va_in_writable_data(0x1_4000_1000));
        assert_eq!(pe.direct_calls_in(&text[..0x10], 0x1000), vec![(0x1000, 0x1010)]);
    }
}
