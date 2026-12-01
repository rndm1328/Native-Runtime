//! The engine cache's programs as one file, `<cache>\shader\shader.pack`, in place of a file per
//! program (74,000 in `dxil\`, `meshpairs\`, `rectgs\`): opened once, its index read once, each
//! program a positioned read. Append-only: an append writes its entries, a whole new index and a
//! new footer after what is there, and a reader takes the last footer (the older indexes are dead
//! bytes). The lists (`index.tsv` and the forms' lists) stay files.
//!
//! Layout: entries `[u32 path bytes][path][u64 size][bytes]`, then an index `[u32 count]` of
//! `[u32 path bytes][path][u64 offset of the bytes][u64 size]`, then the footer `[u64 index
//! offset]["VXAMDPK\0"]`. Paths are the cache's own (`dxil/<key>.dxil`, forward slashes).

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Fork-exclusive shader pack footer magic (rejects legacy `VXPKEND\0` packs from other Victory apps).
const END: &[u8; 8] = b"VXAMDPK\0";

/// The pack's file name in `<cache>\shader`.
pub const NAME: &str = "shader.pack";

static OPENS: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();

/// How many times [`Pack::open`] opened the pack at `path` in this process: a reader's count (one
/// a cache, not one a program).
pub fn opens(path: &Path) -> usize {
    OPENS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()).get(path).copied().unwrap_or(0)
}

/// An open pack: its file and its index.
pub struct Pack {
    path: PathBuf,
    file: Mutex<std::fs::File>,
    index: Mutex<HashMap<String, (u64, u64)>>,
}

impl Pack {
    /// Opens `path` and reads its last index.
    pub fn open(path: &Path) -> Result<Pack, String> {
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        *OPENS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()).entry(path.to_path_buf()).or_default() += 1;
        let index = read_index(&mut file).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Pack { path: path.to_path_buf(), file: Mutex::new(file), index: Mutex::new(index) })
    }

    /// Appends `files` ([`append`]) and takes the new index through the same open file.
    pub fn add(&self, files: &[(String, Vec<u8>)]) -> Result<(), String> {
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        append(&self.path, files)?;
        *self.index.lock().unwrap_or_else(|e| e.into_inner()) = read_index(&mut f)?;
        Ok(())
    }

    /// The bytes of the program at `rel` (`dxil/<key>.dxil`), if the pack holds it.
    pub fn get(&self, rel: &str) -> Option<Vec<u8>> {
        let (at, size) = *self.index.lock().unwrap_or_else(|e| e.into_inner()).get(rel)?;
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let mut b = vec![0; usize::try_from(size).ok()?];
        f.seek(SeekFrom::Start(at)).ok()?;
        f.read_exact(&mut b).ok()?;
        Some(b)
    }

    /// The paths it holds.
    pub fn paths(&self) -> Vec<String> {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }
}

fn read_u32(f: &mut std::fs::File) -> std::io::Result<u32> {
    let mut b = [0; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut std::fs::File) -> std::io::Result<u64> {
    let mut b = [0; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_index(f: &mut std::fs::File) -> Result<HashMap<String, (u64, u64)>, String> {
    let len = f.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    if len < 16 {
        return Err("not a pack (too short)".into());
    }
    f.seek(SeekFrom::Start(len - 16)).map_err(|e| e.to_string())?;
    let at = read_u64(f).map_err(|e| e.to_string())?;
    let mut end = [0; 8];
    f.read_exact(&mut end).map_err(|e| e.to_string())?;
    if &end != END || at >= len - 16 {
        return Err("not a pack (no footer)".into());
    }
    f.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    let mut body = vec![0; (len - 16 - at) as usize];
    f.read_exact(&mut body).map_err(|e| e.to_string())?;
    let mut o = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = body.get(o..o + n).ok_or("the index runs past its end")?;
        o += n;
        Ok(s)
    };
    let count = u32::from_le_bytes(take(4)?.try_into().unwrap());
    let mut index = HashMap::with_capacity(count as usize);
    for _ in 0..count {
        let n = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let path = String::from_utf8(take(n)?.to_vec()).map_err(|_| "a path not UTF-8")?;
        let at = u64::from_le_bytes(take(8)?.try_into().unwrap());
        let size = u64::from_le_bytes(take(8)?.try_into().unwrap());
        index.insert(path, (at, size));
    }
    Ok(index)
}

/// Appends `files` (cache path, bytes) to the pack at `path`, made if it is not there: their
/// entries, then the whole index (the old one's and theirs; a path given again takes its new
/// bytes) and the footer. Only ever writes past the file's end. One writer at a time: the caller
/// holds the cache's lock (gfx's list lock, the build's end).
pub fn append(path: &Path, files: &[(String, Vec<u8>)]) -> Result<(), String> {
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::OpenOptions::new().read(true).append(true).create(true).open(path).map_err(e)?;
    let len = f.seek(SeekFrom::End(0)).map_err(e)?;
    let mut index = if len == 0 { HashMap::new() } else { read_index(&mut f)? };
    let mut out = Vec::new();
    for (rel, bytes) in files {
        out.extend_from_slice(&(rel.len() as u32).to_le_bytes());
        out.extend_from_slice(rel.as_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        index.insert(rel.clone(), (len + out.len() as u64, bytes.len() as u64));
        out.extend_from_slice(bytes);
    }
    let at = len + out.len() as u64;
    let mut paths: Vec<_> = index.iter().collect();
    paths.sort();
    out.extend_from_slice(&(paths.len() as u32).to_le_bytes());
    for (rel, &(o, size)) in paths {
        out.extend_from_slice(&(rel.len() as u32).to_le_bytes());
        out.extend_from_slice(rel.as_bytes());
        out.extend_from_slice(&o.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
    }
    out.extend_from_slice(&at.to_le_bytes());
    out.extend_from_slice(END);
    f.write_all(&out).map_err(e)?;
    f.flush().map_err(e)
}

/// A new pack at `path` (any old one replaced) of `files` (cache path, file), streamed: each file
/// read and written in turn, then one index and the footer.
pub fn write_new(path: &Path, files: &[(String, PathBuf)]) -> Result<(), String> {
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(e)?);
    let mut at = 0u64;
    let mut index = Vec::with_capacity(files.len());
    for (rel, file) in files {
        let bytes = std::fs::read(file).map_err(|x| format!("{}: {x}", file.display()))?;
        let head = 4 + rel.len() as u64 + 8;
        f.write_all(&(rel.len() as u32).to_le_bytes()).map_err(e)?;
        f.write_all(rel.as_bytes()).map_err(e)?;
        f.write_all(&(bytes.len() as u64).to_le_bytes()).map_err(e)?;
        f.write_all(&bytes).map_err(e)?;
        index.push((rel, at + head, bytes.len() as u64));
        at += head + bytes.len() as u64;
    }
    f.write_all(&(index.len() as u32).to_le_bytes()).map_err(e)?;
    for (rel, o, size) in index {
        f.write_all(&(rel.len() as u32).to_le_bytes()).map_err(e)?;
        f.write_all(rel.as_bytes()).map_err(e)?;
        f.write_all(&o.to_le_bytes()).map_err(e)?;
        f.write_all(&size.to_le_bytes()).map_err(e)?;
    }
    f.write_all(&at.to_le_bytes()).map_err(e)?;
    f.write_all(END).map_err(e)?;
    f.flush().map_err(e)
}

/// Every program file under `<cache>\shader` (`dxil\`, `meshpairs\`, `rectgs\`) as (cache path, its
/// file), sorted.
pub fn loose_files(shader_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for sub in ["dxil", "meshpairs", "rectgs"] {
        let Ok(rd) = std::fs::read_dir(shader_dir.join(sub)) else { continue };
        for e in rd.flatten() {
            if e.file_type().is_ok_and(|t| t.is_file()) {
                out.push((format!("{sub}/{}", e.file_name().to_string_lossy()), e.path()));
            }
        }
    }
    out.sort();
    out
}

/// The program at `rel` of the cache `shader_dir` (`<cache>\shader`): from its pack, opened once
/// for the process, or, where the cache has no pack, its loose file. gfx's one call.
pub fn read(shader_dir: &Path, rel: &str) -> Option<Vec<u8>> {
    match opened(shader_dir) {
        Some(p) => p.get(rel),
        None => std::fs::read(shader_dir.join(rel)).ok(),
    }
}

/// Puts `files` (cache path, bytes: what `cache_files` made for a container the cache lacked,
/// less its list lines) into the cache `shader_dir`: appended to its pack, which [`read`] then
/// finds them in, or, where it has no pack, written as files. gfx's other call.
pub fn add(shader_dir: &Path, files: &[(String, Vec<u8>)]) -> Result<(), String> {
    match opened(shader_dir) {
        Some(p) => p.add(files),
        None => {
            for (rel, bytes) in files {
                std::fs::write(shader_dir.join(rel), bytes).map_err(|e| format!("{rel}: {e}"))?;
            }
            Ok(())
        }
    }
}

/// The cache's pack, opened once for the process (None: it has none).
fn opened(shader_dir: &Path) -> Option<Arc<Pack>> {
    static OPEN: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<Pack>>>>> = OnceLock::new();
    let mut m = OPEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    m.entry(shader_dir.to_path_buf()).or_insert_with(|| Pack::open(&shader_dir.join(NAME)).ok().map(Arc::new)).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Appends keep every path's newest bytes, write only past the end, and a reader opens the
    /// file once for any number of reads.
    #[test]
    fn a_pack_reads_back_what_was_appended_with_one_open() {
        let dir = std::env::temp_dir().join(format!("victory-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(NAME);
        let _ = std::fs::remove_file(&p);
        append(&p, &[("dxil/a.dxil".into(), vec![1, 2, 3]), ("dxil/a.bind".into(), b"xlate\t2".to_vec())]).unwrap();
        let first = std::fs::read(&p).unwrap();
        append(&p, &[("dxil/b.dxil".into(), vec![9; 70_000]), ("dxil/a.dxil".into(), vec![4, 5])]).unwrap();
        let second = std::fs::read(&p).unwrap();
        assert_eq!(second[..first.len()], first[..], "an append rewrote what was there");
        let before = opens(&p);
        let pack = Pack::open(&p).unwrap();
        for _ in 0..3 {
            assert_eq!(pack.get("dxil/a.dxil").unwrap(), vec![4, 5]);
            assert_eq!(pack.get("dxil/a.bind").unwrap(), b"xlate\t2");
            assert_eq!(pack.get("dxil/b.dxil").unwrap(), vec![9; 70_000]);
        }
        assert_eq!(pack.get("dxil/c.dxil"), None);
        pack.add(&[("dxil/c.dxil".into(), vec![7])]).unwrap();
        assert_eq!(pack.get("dxil/c.dxil").unwrap(), vec![7], "an add is read through the open pack");
        assert_eq!(pack.paths().len(), 4);
        assert_eq!(opens(&p) - before, 1);
        drop(pack);
        let mut bad = second.clone();
        bad.truncate(second.len() - 3);
        std::fs::write(&p, &bad).unwrap();
        assert!(Pack::open(&p).is_err(), "a pack cut short is refused");
        // a new pack, streamed, reads as the appends' did
        std::fs::write(dir.join("a.dxil"), [4, 5]).unwrap();
        std::fs::write(dir.join("b.dxil"), vec![9; 70_000]).unwrap();
        write_new(&p, &[("dxil/a.dxil".into(), dir.join("a.dxil")), ("dxil/b.dxil".into(), dir.join("b.dxil"))]).unwrap();
        let pack = Pack::open(&p).unwrap();
        assert_eq!(pack.get("dxil/a.dxil").unwrap(), vec![4, 5]);
        assert_eq!(pack.get("dxil/b.dxil").unwrap(), vec![9; 70_000]);
        assert_eq!(pack.paths().len(), 2);
        drop(pack);
        // A legacy Victory shader.pack using the upstream footer magic must be refused.
        let mut legacy = std::fs::read(&p).unwrap();
        let n = legacy.len();
        legacy[n - 8..].copy_from_slice(b"VXPKEND\0");
        std::fs::write(&p, &legacy).unwrap();
        assert!(Pack::open(&p).is_err(), "legacy shader.pack footer must be rejected");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
