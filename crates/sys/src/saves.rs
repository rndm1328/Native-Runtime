//! XGameSave, written from public Windows gaming API documentation, in its PC form: a container is
//! a folder under `paths::storage_dir()\saves`, a blob is a file in it; names are kept readable
//! with anything outside [A-Za-z0-9_-] written %XX. An update's writes go to new files that
//! are then renamed over the old ones. There is no cloud: nothing ever needs a sync, and the
//! user handed in (null, here: X-593) is not looked at. The game reaches it through runtime
//! interface 704c3f58/1bfff3af (exe: X-590..X-593, the public header's order).

use super::c_void;
use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const INVALID_CONTAINER_NAME: i32 = 0x8083_0001u32 as i32;
const UPDATE_TOO_BIG: i32 = 0x8083_0005u32 as i32;
const BUFFER_TOO_SMALL: i32 = 0x8083_0007u32 as i32;
const BLOB_NOT_FOUND: i32 = 0x8083_0008u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// The documented quota per user and title, and what one update may write.
const QUOTA: u64 = 256 << 20;
const MAX_UPDATE: usize = 16 << 20;
/// A container's display name, beside its blobs (an encoded name never starts with '.').
const DISPLAY: &str = ".display";
/// XGameSaveBlob: {name, size, data}.
const BLOB: usize = 24;

/// Every save operation, so none sees another's half-written update.
static SAVES: Mutex<()> = Mutex::new(());
static OPS: host::Counter = host::Counter::new("sys: game save operations");

struct Provider {
    root: PathBuf,
}
struct Container {
    dir: PathBuf,
}
struct Update {
    dir: PathBuf,
    display: String,
    /// Blob name, and its bytes (None: delete it).
    changes: Vec<(String, Option<Vec<u8>>)>,
}

#[repr(C)]
pub(crate) struct ContainerInfo {
    name: *const i8,
    display_name: *const i8,
    blob_count: u32,
    total_size: u64,
    last_modified: i64,
    needs_sync: bool,
}
#[repr(C)]
pub(crate) struct BlobInfo {
    name: *const i8,
    size: u32,
}
pub(crate) type ContainerCallback = unsafe extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
pub(crate) type BlobCallback = unsafe extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

fn encode(name: &str) -> String {
    name.bytes().map(|b| if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn decode(file: &str) -> Option<String> {
    let b = file.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(file.get(i + 1..i + 3)?, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

unsafe fn text(p: *const i8) -> Option<String> {
    (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
}

unsafe fn handle<'a, T>(h: usize) -> Option<&'a T> {
    (h as *const T).as_ref()
}

fn give<T>(v: T) -> usize {
    Box::into_raw(Box::new(v)) as usize
}

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

fn valid(name: &str) -> bool {
    !name.is_empty() && name.len() <= 256
}

/// A container's blobs: (name, size), in name order.
fn blobs(dir: &Path) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let f = e.file_name().into_string().ok()?;
            let m = e.metadata().ok()?;
            (m.is_file() && !f.starts_with('.') && !f.ends_with(".new")).then(|| Some((decode(&f)?, m.len())))?
        })
        .collect();
    v.sort();
    v
}

fn used(root: &Path) -> u64 {
    std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| blobs(&e.path()).iter().map(|b| b.1).sum::<u64>()).sum()
}

fn report(root: &Path, only: Option<&str>, ctx: *mut c_void, cb: ContainerCallback) {
    let infos: Vec<(CString, CString, u32, u64, i64)> = {
        let _g = SAVES.lock().unwrap();
        let mut dirs: Vec<(String, PathBuf)> = std::fs::read_dir(root)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| Some((decode(&e.file_name().into_string().ok()?)?, e.path())))
            .filter(|(n, _)| only.is_none_or(|o| o == n))
            .collect();
        dirs.sort();
        dirs.into_iter()
            .map(|(name, dir)| {
                let b = blobs(&dir);
                let display = std::fs::read_to_string(dir.join(DISPLAY)).unwrap_or_else(|_| name.clone());
                let modified = std::fs::metadata(&dir).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs() as i64);
                let c = |s: String| CString::new(s.replace('\0', "")).unwrap();
                (c(name), c(display), b.len() as u32, b.iter().map(|x| x.1).sum(), modified)
            })
            .collect()
    };
    for (name, display, blob_count, total_size, last_modified) in &infos {
        let info = ContainerInfo { name: name.as_ptr(), display_name: display.as_ptr(), blob_count: *blob_count, total_size: *total_size, last_modified: *last_modified, needs_sync: false };
        if !unsafe { cb(&info, ctx) } {
            break;
        }
    }
}

/// The blobs asked for (all if `names` is None), read.
fn read(dir: &Path, names: Option<Vec<String>>) -> Result<Vec<(String, Vec<u8>)>, i32> {
    let _g = SAVES.lock().unwrap();
    let names = names.unwrap_or_else(|| blobs(dir).into_iter().map(|b| b.0).collect());
    names.into_iter().map(|n| std::fs::read(dir.join(encode(&n))).map(|d| (n, d)).map_err(|_| BLOB_NOT_FOUND)).collect()
}

/// XGameSaveBlob array, then each name and its bytes; pointers from `base`.
fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0u8; blobs.len() * BLOB];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let e = &mut out[i * BLOB..(i + 1) * BLOB];
        e[..8].copy_from_slice(&name_at.to_le_bytes());
        e[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        e[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

unsafe fn names(p: *const *const i8, count: u32) -> Option<Vec<String>> {
    (!p.is_null()).then(|| (0..count as usize).filter_map(|i| text(*p.add(i))).collect())
}

impl Update {
    fn submit(&self) -> i32 {
        let _g = SAVES.lock().unwrap();
        let written: usize = self.changes.iter().filter_map(|c| c.1.as_ref()).map(|d| d.len()).sum();
        if written > MAX_UPDATE {
            return UPDATE_TOO_BIG;
        }
        let r = (|| -> std::io::Result<()> {
            std::fs::create_dir_all(&self.dir)?;
            // New bytes first, beside the old; then each replaces its old file.
            for (n, d) in &self.changes {
                if let Some(d) = d {
                    std::fs::write(self.dir.join(encode(n) + ".new"), d)?;
                }
            }
            for (n, d) in &self.changes {
                let f = self.dir.join(encode(n));
                match d {
                    Some(_) => std::fs::rename(f.with_file_name(encode(n) + ".new"), f)?,
                    None => match std::fs::remove_file(f) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                        _ => {}
                    },
                }
            }
            if !self.display.is_empty() {
                std::fs::write(self.dir.join(DISPLAY), &self.display)?;
            }
            Ok(())
        })();
        match r {
            Ok(()) => S_OK,
            Err(e) => {
                host::log!("sys: a game save to {} failed: {e}", self.dir.display());
                e.raw_os_error().map_or(0x8000_4005u32 as i32, |c| (0x8007_0000u32 | (c as u32 & 0xffff)) as i32)
            }
        }
    }
}

// The owner's earlier saves: the old layer kept them as <title>\saves\<user>\<config id>\
// <name>~<hash>\v<N>\{manifest, 0, 1, ...}. The manifest is strings with a u32 length before
// each (the container's name, its display name, then each blob's name), blob i is file i, and
// the highest version with a readable manifest is the save. They are read once into this
// layout at the first open that finds it empty, and are never changed, moved or deleted.

/// Written when the import has run: it never runs again (even if every save is deleted later).
const IMPORTED: &str = ".imported";
static IMPORTS: host::Counter = host::Counter::new("sys: earlier game saves copied into the PC layout (once)");

/// The old layer's folder for this title, user and config id (`VICTORY_IMPORT_SAVES` overrides).
fn old_saves(config: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_IMPORT_SAVES") {
        return Some(PathBuf::from(p));
    }
    let title = crate::runtime::title()?;
    let data = host::paths::storage_dir().parent()?.join("data");
    Some(data.join(format!("{title:08X}")).join("saves").join("0009000000000001").join(config.to_ascii_lowercase()))
}

fn old_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

/// One old container: (name, display name, [(blob name, its file)]), from its newest readable
/// version.
fn old_container(dir: &Path) -> Option<(String, String, Vec<(String, PathBuf)>)> {
    let mut versions: Vec<u64> = std::fs::read_dir(dir).ok()?.flatten().filter_map(|e| e.file_name().to_str()?.strip_prefix('v')?.parse().ok()).collect();
    versions.sort_unstable_by(|a, b| b.cmp(a));
    versions.into_iter().find_map(|n| {
        let v = dir.join(format!("v{n}"));
        let mut names = old_manifest(&std::fs::read(v.join("manifest")).ok()?)?;
        let blobs = names.split_off(2);
        let files = blobs.into_iter().enumerate().map(|(i, b)| (b, v.join(i.to_string()))).collect();
        Some((names[0].clone(), names[1].clone(), files))
    })
}

/// Copy the old saves at `from` into `root` if `root` has never been imported into and holds
/// no container. Each container is written to a staging folder, then renamed into place.
/// Returns how many were copied.
fn import(root: &Path, from: &Path) -> std::io::Result<usize> {
    let marker = root.join(IMPORTED);
    let empty = !marker.exists() && !std::fs::read_dir(root)?.flatten().any(|e| e.path().is_dir());
    if !empty || !from.is_dir() {
        return Ok(0);
    }
    let mut n = 0;
    for e in std::fs::read_dir(from)?.flatten() {
        let Some((name, display, blobs)) = old_container(&e.path()) else {
            host::log!("sys: an earlier save at {} has no readable version: not copied", e.path().display());
            continue;
        };
        let stage = root.join(format!("{}.new", encode(&name)));
        let _ = std::fs::remove_dir_all(&stage);
        std::fs::create_dir_all(&stage)?;
        for (b, file) in &blobs {
            std::fs::copy(file, stage.join(encode(b)))?;
        }
        std::fs::write(stage.join(DISPLAY), &display)?;
        std::fs::rename(&stage, root.join(encode(&name)))?;
        n += 1;
    }
    std::fs::write(&marker, format!("copied {n} containers from {}\n", from.display()))?;
    Ok(n)
}

static INIT: u8 = 0;
static QUOTA_ID: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

// Slot 4: XGameSaveInitializeProviderAsync(user, config id, sync on demand, block).
pub(crate) unsafe extern "system" fn initialize_async(_this: usize, _user: usize, config: *const i8, _sync: bool, block: *mut Block) -> i32 {
    host::contract!("save initialize: a block and a configuration id", !block.is_null() && text(config).is_some(), "block {block:?}, config {:?}", text(config));
    if block.is_null() {
        return E_INVALIDARG; // before any folder is made
    }
    let root = host::paths::storage_dir().join("saves");
    let hr = match std::fs::create_dir_all(&root) {
        Ok(()) => S_OK,
        Err(e) => {
            host::log!("sys: the game save folder {} cannot be made: {e}", root.display());
            0x8000_4005u32 as i32
        }
    };
    let config = text(config).unwrap_or_default();
    host::log!("sys: game saves ({config}) are in {}", root.display());
    if hr == S_OK {
        if let Some(from) = old_saves(&config) {
            let _g = SAVES.lock().unwrap();
            match import(&root, &from) {
                Ok(0) => {}
                Ok(n) => {
                    IMPORTS.hit();
                    host::log!("sys: {n} earlier game saves copied from {} to {} (once; the originals are left as they are)", from.display(), root.display());
                }
                Err(e) => host::log!("sys: copying the earlier game saves from {} failed: {e}", from.display()),
            }
        }
    }
    asyncs::finish(block, &INIT, hr, give(Provider { root }).to_le_bytes().to_vec())
}
// Slot 5: XGameSaveInitializeProviderResult(block, out provider).
pub(crate) unsafe extern "system" fn initialize_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    host::contract!("save initialize result: an out provider", !out.is_null(), "out null");
    let mut b = [0u8; 8];
    match asyncs::take(block, &INIT, &mut b) {
        S_OK => put(out, usize::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 6: XGameSaveCloseProvider(provider).
pub(crate) unsafe extern "system" fn close_provider(_this: usize, p: usize) {
    if p != 0 {
        drop(Box::from_raw(p as *mut Provider));
    }
}
// Slot 8: XGameSaveGetRemainingQuotaAsync(provider, block).
pub(crate) unsafe extern "system" fn quota_async(_this: usize, p: usize, block: *mut Block) -> i32 {
    let Some(p) = handle::<Provider>(p) else { return E_INVALIDARG };
    let left = QUOTA.saturating_sub(used(&p.root)) as i64;
    asyncs::finish(block, &QUOTA_ID, S_OK, left.to_le_bytes().to_vec())
}
// Slot 9: XGameSaveGetRemainingQuotaResult(block, out bytes).
pub(crate) unsafe extern "system" fn quota_result(_this: usize, block: *mut Block, out: *mut i64) -> i32 {
    let mut b = [0u8; 8];
    match asyncs::take(block, &QUOTA_ID, &mut b) {
        S_OK => put(out, i64::from_le_bytes(b)),
        hr => hr,
    }
}
// Slot 11: XGameSaveDeleteContainerAsync(provider, name, block).
pub(crate) unsafe extern "system" fn delete_async(_this: usize, p: usize, name: *const i8, block: *mut Block) -> i32 {
    OPS.hit();
    let hr = match (handle::<Provider>(p), text(name)) {
        (Some(p), Some(n)) if valid(&n) => {
            let _g = SAVES.lock().unwrap();
            match std::fs::remove_dir_all(p.root.join(encode(&n))) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => 0x8000_4005u32 as i32,
                _ => S_OK,
            }
        }
        (Some(_), Some(_)) => INVALID_CONTAINER_NAME,
        _ => E_INVALIDARG,
    };
    asyncs::finish(block, &DELETE, hr, Vec::new())
}
// Slot 12: XGameSaveDeleteContainerResult(block).
pub(crate) unsafe extern "system" fn delete_result(_this: usize, block: *mut Block) -> i32 {
    asyncs::take(block, &DELETE, &mut [])
}
// Slot 13: XGameSaveGetContainerInfo(provider, name, context, callback): called once if it exists.
pub(crate) unsafe extern "system" fn container_info(_this: usize, p: usize, name: *const i8, ctx: *mut c_void, cb: Option<ContainerCallback>) -> i32 {
    host::contract!("save container info: a provider of ours, a name and a callback", handle::<Provider>(p).is_some() && text(name).is_some() && cb.is_some(), "provider {p:#x}, name {:?}, callback {}", text(name), cb.is_some());
    let (Some(p), Some(n), Some(cb)) = (handle::<Provider>(p), text(name), cb) else { return E_INVALIDARG };
    if !valid(&n) {
        return INVALID_CONTAINER_NAME;
    }
    report(&p.root, Some(&n), ctx, cb);
    S_OK
}
// Slot 14: XGameSaveEnumerateContainerInfo(provider, context, callback).
pub(crate) unsafe extern "system" fn enumerate_containers(_this: usize, p: usize, ctx: *mut c_void, cb: Option<ContainerCallback>) -> i32 {
    let (Some(p), Some(cb)) = (handle::<Provider>(p), cb) else { return E_INVALIDARG };
    report(&p.root, None, ctx, cb);
    S_OK
}
// Slot 16: XGameSaveCreateContainer(provider, name, out container): it exists once an update
// to it is submitted.
pub(crate) unsafe extern "system" fn create_container(_this: usize, p: usize, name: *const i8, out: *mut usize) -> i32 {
    let (Some(p), Some(n)) = (handle::<Provider>(p), text(name)) else { return E_INVALIDARG };
    if !valid(&n) {
        return INVALID_CONTAINER_NAME;
    }
    put(out, give(Container { dir: p.root.join(encode(&n)) }))
}
// Slot 17: XGameSaveCloseContainer(container).
pub(crate) unsafe extern "system" fn close_container(_this: usize, c: usize) {
    if c != 0 {
        drop(Box::from_raw(c as *mut Container));
    }
}
// Slot 19: XGameSaveEnumerateBlobInfoByName(container, name prefix, context, callback).
pub(crate) unsafe extern "system" fn enumerate_blobs(_this: usize, c: usize, prefix: *const i8, ctx: *mut c_void, cb: Option<BlobCallback>) -> i32 {
    host::contract!("save blob listing: a container of ours and a callback", handle::<Container>(c).is_some() && cb.is_some(), "container {c:#x}, callback {}", cb.is_some());
    let (Some(c), Some(cb)) = (handle::<Container>(c), cb) else { return E_INVALIDARG };
    let prefix = text(prefix).unwrap_or_default();
    let list = {
        let _g = SAVES.lock().unwrap();
        blobs(&c.dir)
    };
    for (n, size) in list.into_iter().filter(|b| b.0.starts_with(&prefix)) {
        let n = CString::new(n).unwrap();
        if !cb(&BlobInfo { name: n.as_ptr(), size: size as u32 }, ctx) {
            break;
        }
    }
    S_OK
}
// Slot 20: XGameSaveReadBlobData(container, names, in/out count, buffer size, buffer).
pub(crate) unsafe extern "system" fn read_blobs(_this: usize, c: usize, blob_names: *const *const i8, count: *mut u32, size: usize, out: *mut u8) -> i32 {
    OPS.hit();
    let Some(c) = handle::<Container>(c) else { return E_INVALIDARG };
    let wanted = count.as_ref().copied().unwrap_or(0);
    let got = match read(&c.dir, names(blob_names, wanted)) {
        Ok(v) => v,
        Err(hr) => return hr,
    };
    let bytes = layout(&got, out as usize);
    if out.is_null() || size < bytes.len() {
        return BUFFER_TOO_SMALL;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
    put(count, got.len() as u32)
}
// Slot 21: XGameSaveReadBlobDataAsync(container, names, count, block): read now; the result
// is the layout with pointers from 0, moved onto the game's buffer when it takes it.
pub(crate) unsafe extern "system" fn read_async(_this: usize, c: usize, blob_names: *const *const i8, count: u32, block: *mut Block) -> i32 {
    OPS.hit();
    let r = match handle::<Container>(c) {
        Some(c) => read(&c.dir, names(blob_names, count)).map(|v| layout(&v, 0)),
        None => Err(E_INVALIDARG),
    };
    match r {
        Ok(bytes) => asyncs::finish(block, &READ, S_OK, bytes),
        Err(hr) => asyncs::finish(block, &READ, hr, Vec::new()),
    }
}
// Slot 22: XGameSaveReadBlobDataResult(block, buffer size, buffer, out count).
pub(crate) unsafe extern "system" fn read_result(_this: usize, block: *mut Block, size: usize, out: *mut u8, count: *mut u32) -> i32 {
    let mut used = 0;
    let hr = asyncs::get_result(0, block, &READ as *const u8 as *const c_void, size, out as *mut c_void, &mut used);
    if hr == E_NOT_SUFFICIENT_BUFFER {
        // The game sizes its buffer from the result size first; a failure here traps (int3).
        host::contract!("save read result: the game's buffer holds the result (its failure traps)", false, "a buffer of {size} bytes is smaller than the result");
        return BUFFER_TOO_SMALL; // the documented error; the result stays for a larger buffer
    }
    if hr < 0 {
        return hr;
    }
    // The first name follows the blob array, so its offset gives the count.
    let n = if used == 0 { 0 } else { (out as *const usize).read_unaligned() / BLOB };
    for i in 0..n {
        for field in [0, 16] {
            let p = out.add(i * BLOB + field) as *mut usize;
            p.write_unaligned(p.read_unaligned() + out as usize);
        }
    }
    put(count, n as u32)
}
// Slot 23: XGameSaveCreateUpdate(container, display name, out update).
pub(crate) unsafe extern "system" fn create_update(_this: usize, c: usize, display: *const i8, out: *mut usize) -> i32 {
    let Some(c) = handle::<Container>(c) else { return E_INVALIDARG };
    put(out, give(Update { dir: c.dir.clone(), display: text(display).unwrap_or_default(), changes: Vec::new() }))
}
// Slot 24: XGameSaveCloseUpdate(update).
pub(crate) unsafe extern "system" fn close_update(_this: usize, u: usize) {
    if u != 0 {
        drop(Box::from_raw(u as *mut Update));
    }
}
// Slot 25: XGameSaveSubmitBlobWrite(update, name, data, size).
pub(crate) unsafe extern "system" fn write_blob(_this: usize, u: usize, name: *const i8, data: *const u8, size: usize) -> i32 {
    let (Some(u), Some(n)) = ((u as *mut Update).as_mut(), text(name)) else { return E_INVALIDARG };
    if n.is_empty() || (data.is_null() && size > 0) {
        return E_INVALIDARG;
    }
    if size > MAX_UPDATE {
        return UPDATE_TOO_BIG;
    }
    let d = if size == 0 { Vec::new() } else { std::slice::from_raw_parts(data, size).to_vec() };
    u.changes.push((n, Some(d)));
    S_OK
}
// Slot 26: XGameSaveSubmitBlobDelete(update, name).
pub(crate) unsafe extern "system" fn delete_blob(_this: usize, u: usize, name: *const i8) -> i32 {
    match ((u as *mut Update).as_mut(), text(name)) {
        (Some(u), Some(n)) if !n.is_empty() => {
            u.changes.push((n, None));
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
// Slot 28: XGameSaveSubmitUpdateAsync(update, block).
pub(crate) unsafe extern "system" fn submit_async(_this: usize, u: usize, block: *mut Block) -> i32 {
    OPS.hit();
    let hr = handle::<Update>(u).map_or(E_INVALIDARG, Update::submit);
    asyncs::finish(block, &SUBMIT, hr, Vec::new())
}
// Slot 29: XGameSaveSubmitUpdateResult(block).
pub(crate) unsafe extern "system" fn submit_result(_this: usize, block: *mut Block) -> i32 {
    asyncs::take(block, &SUBMIT, &mut [])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> *mut Block {
        Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }))
    }

    static SEEN: Mutex<Vec<(String, String, u32)>> = Mutex::new(Vec::new());
    /// The tests that list containers share SEEN.
    static LISTING: Mutex<()> = Mutex::new(());
    unsafe extern "system" fn note_container(i: *const ContainerInfo, _: *mut c_void) -> bool {
        let i = &*i;
        SEEN.lock().unwrap().push((text(i.name).unwrap(), text(i.display_name).unwrap(), i.blob_count));
        true
    }

    /// The owner's real saves (the Chapter 1 save, the measuring point), copied once into a
    /// scratch layout and read back through the answers the game calls: the container list,
    /// and the header blob. The originals are compared before and after. Skipped (said so)
    /// where the saves are not on this machine.
    #[test]
    fn the_chapter_one_save_imports_and_lists() {
        let _one = LISTING.lock().unwrap_or_else(|e| e.into_inner());
        let from = PathBuf::from(r"C:\Claude\Victory 30FPS Playable\run\data\7952987A\saves\0009000000000001\00000000-0000-0000-0000-00007952987a");
        if !from.is_dir() {
            println!("skipped: no earlier saves at {}", from.display());
            return;
        }
        let snapshot = |d: &Path| -> Vec<(PathBuf, u64, std::time::SystemTime)> {
            let mut v = Vec::new();
            for c in std::fs::read_dir(d).unwrap().flatten() {
                for ver in std::fs::read_dir(c.path()).unwrap().flatten() {
                    for f in std::fs::read_dir(ver.path()).unwrap().flatten() {
                        let m = f.metadata().unwrap();
                        v.push((f.path(), m.len(), m.modified().unwrap()));
                    }
                }
            }
            v.sort();
            v
        };
        let before = snapshot(&from);
        let root = std::env::temp_dir().join(format!("victory-import-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        assert!(import(&root, &from).unwrap() >= 1);
        assert_eq!(import(&root, &from).unwrap(), 0, "never twice");
        unsafe {
            let p = give(Provider { root: root.clone() });
            SEEN.lock().unwrap().clear();
            assert_eq!(enumerate_containers(0, p, std::ptr::null_mut(), Some(note_container)), S_OK);
            let seen = SEEN.lock().unwrap().clone();
            println!("containers: {seen:?}");
            assert!(seen.iter().any(|c| c.0 == "SARC0001" && c.2 == 2), "the Chapter 1 save, with its two blobs");
            let mut c = 0;
            let name = CString::new("SARC0001").unwrap();
            assert_eq!(create_container(0, p, name.as_ptr(), &mut c), S_OK);
            let h = CString::new("Save Game Header").unwrap();
            let list = [h.as_ptr()];
            let (mut cnt, mut out) = (1u32, vec![0u8; 4096]);
            assert_eq!(read_blobs(0, c, list.as_ptr(), &mut cnt, out.len(), out.as_mut_ptr()), S_OK);
            let size = *(out.as_ptr().add(8) as *const u32);
            assert_eq!(size as u64, std::fs::metadata(from.join(r"SARC0001~f3a9b5e1a0576e49\v1\1")).unwrap().len(), "the header's bytes");
            close_container(0, c);
            close_provider(0, p);
        }
        assert_eq!(snapshot(&from), before, "the originals are untouched");
        let _ = std::fs::remove_dir_all(&root);
    }

    static BLOBS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
    unsafe extern "system" fn note_blob(i: *const BlobInfo, _: *mut c_void) -> bool {
        BLOBS.lock().unwrap().push((text((*i).name).unwrap(), (*i).size));
        true
    }

    /// The save load's first calls as the game makes them (contracts a.md, save rows 4, 5, 13,
    /// 19): initialize (its failure jumps to the game's no-save path), the provider from the
    /// result, the container's info (its callback called once if the container exists, never if
    /// not), and the blobs by name prefix with their sizes.
    #[test]
    fn the_save_load_initializes_finds_its_container_and_lists_its_blobs() {
        let _one = LISTING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let home = std::env::temp_dir().join(format!("victory-save-load-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&home);
            std::env::set_var("VICTORY_STORAGE", &home);
            let blk = block();
            let cfg = CString::new("contract-test").unwrap();
            assert_eq!(initialize_async(0, 1, cfg.as_ptr(), false, blk), S_OK);
            assert_eq!(asyncs::get_status(0, blk, true), S_OK, "the game jumps to its no-save path on a failure");
            let mut p = 0;
            assert_eq!(initialize_result(0, blk, &mut p), S_OK);
            assert_ne!(p, 0);
            let (name, other) = (CString::new("Slot 1").unwrap(), CString::new("Slot 2").unwrap());
            let mut c = 0;
            assert_eq!(create_container(0, p, name.as_ptr(), &mut c), S_OK);
            let mut u = 0;
            let disp = CString::new("Chapter 1").unwrap();
            assert_eq!(create_update(0, c, disp.as_ptr(), &mut u), S_OK);
            let (h, b) = (CString::new("Save Game Header").unwrap(), CString::new("Save Game Body").unwrap());
            assert_eq!(write_blob(0, u, h.as_ptr(), [1u8; 3].as_ptr(), 3), S_OK);
            assert_eq!(write_blob(0, u, b.as_ptr(), [2u8; 7].as_ptr(), 7), S_OK);
            let sb = block();
            assert_eq!(submit_async(0, u, sb), S_OK);
            assert_eq!(submit_result(0, sb), S_OK);
            close_update(0, u);
            SEEN.lock().unwrap().clear();
            assert_eq!(container_info(0, p, name.as_ptr(), std::ptr::null_mut(), Some(note_container)), S_OK);
            assert_eq!(container_info(0, p, other.as_ptr(), std::ptr::null_mut(), Some(note_container)), S_OK);
            assert_eq!(*SEEN.lock().unwrap(), vec![("Slot 1".to_string(), "Chapter 1".to_string(), 2)], "once for the one that exists");
            BLOBS.lock().unwrap().clear();
            let prefix = CString::new("Save Game").unwrap();
            assert_eq!(enumerate_blobs(0, c, prefix.as_ptr(), std::ptr::null_mut(), Some(note_blob)), S_OK);
            let mut seen = BLOBS.lock().unwrap().clone();
            seen.sort();
            assert_eq!(seen, vec![("Save Game Body".to_string(), 7), ("Save Game Header".to_string(), 3)]);
            close_container(0, c);
            close_provider(0, p);
            std::env::remove_var("VICTORY_STORAGE");
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn names_round_trip() {
        for n in ["Save Game Header", "slot_1-a", "ü/\\:*?\"<>|.", ""] {
            assert_eq!(decode(&encode(n)).as_deref(), Some(n));
        }
    }

    #[test]
    fn a_save_is_written_read_and_deleted() {
        let _one = LISTING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let root = std::env::temp_dir().join(format!("victory-saves-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            let p = give(Provider { root: root.clone() });
            let mut c = 0;
            let name = CString::new("Slot 1").unwrap();
            assert_eq!(create_container(0, p, name.as_ptr(), &mut c), S_OK);
            let mut u = 0;
            let disp = CString::new("Chapter 1").unwrap();
            assert_eq!(create_update(0, c, disp.as_ptr(), &mut u), S_OK);
            let (h, b) = (CString::new("Save Game Header").unwrap(), CString::new("body").unwrap());
            assert_eq!(write_blob(0, u, h.as_ptr(), [1u8, 2, 3].as_ptr(), 3), S_OK);
            assert_eq!(write_blob(0, u, b.as_ptr(), [9u8; 5].as_ptr(), 5), S_OK);
            let blk = block();
            assert_eq!(submit_async(0, u, blk), S_OK);
            assert_eq!(submit_result(0, blk), S_OK);
            close_update(0, u);
            SEEN.lock().unwrap().clear();
            assert_eq!(enumerate_containers(0, p, std::ptr::null_mut(), Some(note_container)), S_OK);
            assert_eq!(*SEEN.lock().unwrap(), vec![("Slot 1".to_string(), "Chapter 1".to_string(), 2)]);
            // Read all, asynchronously, into a buffer the size the result asks for.
            let blk = block();
            assert_eq!(read_async(0, c, std::ptr::null(), 0, blk), S_OK);
            let mut need = 0;
            assert_eq!(asyncs::get_result_size(0, blk, &mut need), S_OK);
            let mut buf = vec![0u8; need];
            let mut n = 0;
            assert_eq!(read_result(0, blk, 4, buf.as_mut_ptr(), &mut n), BUFFER_TOO_SMALL);
            assert!(host::contract::mismatches().iter().any(|l| l.starts_with("contract: save read result: the game's buffer holds the result")), "a short buffer breaks the contract the game traps on");
            assert_eq!(read_result(0, blk, need, buf.as_mut_ptr(), &mut n), S_OK);
            assert_eq!(n, 2);
            let e = |i: usize| (text(*(buf.as_ptr().add(i * BLOB) as *const *const i8)).unwrap(), std::slice::from_raw_parts(*(buf.as_ptr().add(i * BLOB + 16) as *const *const u8), *(buf.as_ptr().add(i * BLOB + 8) as *const u32) as usize).to_vec());
            assert_eq!(e(0), ("Save Game Header".to_string(), vec![1, 2, 3]));
            assert_eq!(e(1), ("body".to_string(), vec![9; 5]));
            // The blocking read of one blob by name.
            let list = [h.as_ptr()];
            let (mut cnt, mut out) = (1u32, vec![0u8; 64]);
            assert_eq!(read_blobs(0, c, list.as_ptr(), &mut cnt, out.len(), out.as_mut_ptr()), S_OK);
            assert_eq!(cnt, 1);
            let blk = block();
            assert_eq!(quota_async(0, p, blk), S_OK);
            let mut left = 0;
            assert_eq!(quota_result(0, blk, &mut left), S_OK);
            assert_eq!(left as u64, QUOTA - 8);
            close_container(0, c);
            let blk = block();
            assert_eq!(delete_async(0, p, name.as_ptr(), blk), S_OK);
            assert_eq!(delete_result(0, blk), S_OK);
            assert!(!root.join(encode("Slot 1")).exists());
            close_provider(0, p);
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
