//! Card memory by owner: each crate names what it puts in the card's own memory (a heap, a
//! committed resource, a shader-visible descriptor heap) at its creation; the bytes leave the
//! owner's figure when the runtime destroys the object (a private-data object of ours, released
//! with it). Placed and reserved resources are counted with their heap. The memory line shows
//! each owner, and what is in use but in no owner's figure (the driver's: pipelines, the
//! runtime's own).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use windows::core::{Interface, IUnknown, IUnknown_Vtbl, GUID, HRESULT};
use windows::Win32::Graphics::Direct3D12::*;

/// Bytes held by each owner in card memory (`local == true`), and how many objects.
static OWNERS: Mutex<BTreeMap<&'static str, (i64, i64)>> = Mutex::new(BTreeMap::new());
/// Bytes held by each owner in system-memory Direct3D 12 allocations (`local == false`: UPLOAD,
/// READBACK, L0 CUSTOM), and how many objects (M7 step 2: the shared segment beyond opened PC memory).
static SYS_OWNERS: Mutex<BTreeMap<&'static str, (i64, i64)>> = Mutex::new(BTreeMap::new());
/// Live Direct3D 12 heaps and committed resources grouped by `(is_local, alloc_bytes, owner) -> count`.
static ALLOC_SIZES: Mutex<BTreeMap<(bool, u64, &'static str), i64>> = Mutex::new(BTreeMap::new());
/// Each live committed resource's tag: its owner, bytes and description (the largest are listed).
static LIVE: Mutex<BTreeMap<usize, (&'static str, i64, String)>> = Mutex::new(BTreeMap::new());
/// Live committed textures by owner and size (width, height): (bytes, how many).
static SIZES: Mutex<BTreeMap<(&'static str, u64, u32), (i64, i64)>> = Mutex::new(BTreeMap::new());

const TAG: GUID = GUID::from_u128(0x5e1c0a7d_4b1e_4f0b_9a51_3c2d6e8f7a10);

#[repr(C)]
struct Tag {
    vtbl: *const IUnknown_Vtbl,
    refs: AtomicU32,
    owner: &'static str,
    bytes: i64,
    is_local: bool,
    track_alloc_size: bool,
    /// A committed texture's (width, height), counted in `SIZES`; (0, 0): not counted there.
    size: (u64, u32),
}

unsafe extern "system" fn query(this: *mut core::ffi::c_void, iid: *const GUID, out: *mut *mut core::ffi::c_void) -> HRESULT {
    if unsafe { *iid } == IUnknown::IID {
        unsafe {
            add_ref(this);
            *out = this;
        }
        return HRESULT(0);
    }
    unsafe { *out = std::ptr::null_mut() };
    HRESULT(0x80004002u32 as i32) // E_NOINTERFACE
}
unsafe extern "system" fn add_ref(this: *mut core::ffi::c_void) -> u32 {
    unsafe { &*(this as *const Tag) }.refs.fetch_add(1, Ordering::AcqRel) + 1
}
unsafe extern "system" fn release(this: *mut core::ffi::c_void) -> u32 {
    let t = this as *mut Tag;
    let n = unsafe { &*t }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let is_local = unsafe { &*t }.is_local;
        if is_local {
            LIVE.lock().unwrap().remove(&(t as usize));
        }
        let t = unsafe { Box::from_raw(t) };
        held(t.owner, -t.bytes, t.is_local);
        if t.track_alloc_size {
            alloc_sized(t.is_local, t.bytes as u64, t.owner, -1);
        }
        if t.is_local {
            sized(t.owner, t.size, -t.bytes);
        }
    }
    n
}
static VTBL: IUnknown_Vtbl = IUnknown_Vtbl { QueryInterface: query, AddRef: add_ref, Release: release };

fn held(owner: &'static str, bytes: i64, is_local: bool) {
    let map = if is_local { &OWNERS } else { &SYS_OWNERS };
    let mut g = map.lock().unwrap();
    let e = g.entry(owner).or_default();
    e.0 += bytes;
    e.1 += bytes.signum();
}

fn alloc_sized(is_local: bool, bytes: u64, owner: &'static str, delta: i64) {
    let mut g = ALLOC_SIZES.lock().unwrap();
    let e = g.entry((is_local, bytes, owner)).or_default();
    *e += delta;
    if *e == 0 {
        g.remove(&(is_local, bytes, owner));
    }
}

/// `bytes` more (or fewer) of `owner`'s committed textures of `size`.
fn sized(owner: &'static str, size: (u64, u32), bytes: i64) {
    if size == (0, 0) {
        return;
    }
    let mut g = SIZES.lock().unwrap();
    let e = g.entry((owner, size.0, size.1)).or_default();
    e.0 += bytes;
    e.1 += bytes.signum();
    if *e == (0, 0) {
        g.remove(&(owner, size.0, size.1));
    }
}

/// `owner`'s live committed textures by size, most bytes first: (width, height, bytes, how many).
pub fn by_size(owner: &str) -> Vec<(u64, u32, i64, i64)> {
    let mut v: Vec<_> = SIZES.lock().unwrap().iter().filter(|(k, _)| k.0 == owner).map(|(k, &(b, n))| (k.1, k.2, b, n)).collect();
    v.sort_by_key(|x| -x.2);
    v
}

/// `by_size` in words: the `n` sizes holding the most, then the rest as one figure.
pub(crate) fn size_line(sizes: &[(u64, u32, i64, i64)], n: usize) -> String {
    let mut out: Vec<String> = sizes.iter().take(n).map(|&(w, h, b, k)| format!("{w}x{h} {} MB in {k}", b >> 20)).collect();
    let rest = sizes.iter().skip(n).fold((0i64, 0i64), |a, x| (a.0 + x.2, a.1 + x.3));
    if rest.1 > 0 {
        out.push(format!("other sizes {} MB in {}", rest.0 >> 20, rest.1));
    }
    out.join(", ")
}

/// Whether heap properties place memory on the card itself.
pub(crate) fn local(p: &D3D12_HEAP_PROPERTIES) -> bool {
    match p.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => true,
        D3D12_HEAP_TYPE_CUSTOM => p.MemoryPoolPreference == D3D12_MEMORY_POOL_L1,
        _ => false,
    }
}

/// Count `bytes` against `owner` until `obj` is destroyed.
fn tag(obj: &ID3D12Object, owner: &'static str, bytes: u64, is_local: bool, track_alloc_size: bool, what: Option<String>, size: (u64, u32)) {
    if bytes == 0 {
        return;
    }
    let t = Box::into_raw(Box::new(Tag { vtbl: &VTBL, refs: AtomicU32::new(1), owner, bytes: bytes as i64, is_local, track_alloc_size, size }));
    held(owner, bytes as i64, is_local);
    if track_alloc_size {
        alloc_sized(is_local, bytes, owner, 1);
    }
    if is_local {
        sized(owner, size, bytes as i64);
        if let Some(w) = what {
            LIVE.lock().unwrap().insert(t as usize, (owner, bytes as i64, w));
        }
    }
    // The object holds the tag's reference from here; ours goes with `u`.
    let u = unsafe { IUnknown::from_raw(t as *mut _) };
    if unsafe { obj.SetPrivateDataInterface(&TAG, &u) }.is_err() {
        if is_local {
            LIVE.lock().unwrap().remove(&(t as usize));
            sized(owner, size, -(bytes as i64));
        }
        if track_alloc_size {
            alloc_sized(is_local, bytes, owner, -1);
        }
        held(owner, -(bytes as i64), is_local);
        std::mem::forget(u);
        drop(unsafe { Box::from_raw(t) });
    }
}

pub(crate) fn device_of(o: &impl Interface) -> Option<ID3D12Device> {
    let c: ID3D12DeviceChild = o.cast().ok()?;
    let mut d: Option<ID3D12Device> = None;
    unsafe { c.GetDevice(&mut d) }.ok()?;
    d
}

/// `owner` made committed resource `r`: counted when it is in the card's memory (its allocation's
/// size). Placed and reserved resources are not given here: their heap is counted.
pub fn resource(owner: &'static str, r: &ID3D12Resource) {
    // A reserved texture (64 KiB tiled layout) has no heap to ask: asking raises Direct3D error 901.
    let l = unsafe { r.GetDesc() }.Layout;
    if l == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE || l == D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE {
        return;
    }
    let (mut p, mut flags) = (D3D12_HEAP_PROPERTIES::default(), D3D12_HEAP_FLAGS::default());
    if unsafe { r.GetHeapProperties(Some(&mut p), Some(&mut flags)) }.is_err() {
        return;
    }
    let is_local = local(&p);
    let Some(dev) = device_of(r) else { return };
    let d = unsafe { r.GetDesc() };
    let size = unsafe { dev.GetResourceAllocationInfo(0, &[d]) }.SizeInBytes;
    if size != u64::MAX {
        let texture = d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
        let what = is_local.then(|| {
            format!(
                "dimension {} {}x{}x{} mips {} format {} samples {} flags {:#x}",
                d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.SampleDesc.Count, d.Flags.0
            )
        });
        tag(&r.cast().unwrap(), owner, size, is_local, true, what, if is_local && texture { (d.Width, d.Height) } else { (0, 0) });
        if is_local && crate::residency::streamed_texture(owner, texture) {
            crate::residency::lower(&r.cast().unwrap(), &dev);
        }
    }
}

/// `owner` made heap `h`: counted against card memory when local, system-memory GPU allocations otherwise.
pub fn heap(owner: &'static str, h: &ID3D12Heap) {
    let d = unsafe { h.GetDesc() };
    let is_local = local(&d.Properties);
    tag(&h.cast().unwrap(), owner, d.SizeInBytes, is_local, true, None, (0, 0));
    if is_local && crate::residency::streamed_texture(owner, d.Flags.0 & D3D12_HEAP_FLAG_DENY_BUFFERS.0 != 0) {
        if let Some(dev) = device_of(h) {
            crate::residency::lower(&h.cast().unwrap(), &dev);
        }
    }
}

/// `owner` made descriptor heap `h`: a shader-visible one lives in card memory.
pub fn descriptors(owner: &'static str, h: &ID3D12DescriptorHeap) {
    let d = unsafe { h.GetDesc() };
    if d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 == 0 {
        return;
    }
    let Some(dev) = device_of(h) else { return };
    let size = unsafe { dev.GetDescriptorHandleIncrementSize(d.Type) } as u64 * d.NumDescriptors as u64;
    tag(&h.cast().unwrap(), owner, size, true, false, None, (0, 0));
}

/// System-memory Direct3D 12 objects (`!local`) by owner, largest first: `(owner, bytes, count)`.
pub fn sys_owners() -> Vec<(&'static str, i64, i64)> {
    let mut v: Vec<_> = SYS_OWNERS.lock().unwrap().iter().filter(|(_, x)| x.0 > 0 || x.1 > 0).map(|(&o, &(b, n))| (o, b, n)).collect();
    v.sort_by_key(|x| -x.1);
    v
}

/// Live Direct3D 12 heaps and committed resources grouped by allocation byte size (total >= `min_bytes`),
/// largest total bytes first: `(is_local, unit_bytes, owner, count)`.
pub(crate) fn alloc_groups(min_bytes: u64) -> Vec<(bool, u64, &'static str, i64)> {
    let mut v: Vec<_> = ALLOC_SIZES
        .lock()
        .unwrap()
        .iter()
        .filter(|&(&(_, b, _), &n)| n > 0 && b.saturating_mul(n as u64) >= min_bytes)
        .map(|(&(loc, b, o), &n)| (loc, b, o, n))
        .collect();
    v.sort_by_key(|&(loc, b, _, n)| std::cmp::Reverse((b.saturating_mul(n as u64), loc)));
    v
}

/// Each owner's bytes and objects now, largest first.
pub fn owners() -> Vec<(&'static str, i64, i64)> {
    let mut v: Vec<_> = OWNERS.lock().unwrap().iter().map(|(&o, &(b, n))| (o, b, n)).collect();
    v.sort_by_key(|x| -x.1);
    v
}

/// The `n` largest live committed resources: (owner, bytes, description), largest first.
pub fn largest(n: usize) -> Vec<(&'static str, i64, String)> {
    let mut v: Vec<_> = LIVE.lock().unwrap().values().cloned().collect();
    v.sort_by_key(|x| -x.1);
    v.truncate(n);
    v
}

/// All owners' bytes.
pub(crate) fn total() -> u64 {
    OWNERS.lock().unwrap().values().map(|x| x.0.max(0) as u64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    #[test]
    fn system_memory_allocations_are_counted_apart_from_card_memory_and_released() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true);
        let owner = "test: sys upload";
        let before_card = total();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 2 << 20,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut r,
            )
        }
        .unwrap();
        let r = r.unwrap();
        resource(owner, &r);
        assert_eq!(total(), before_card, "upload memory is not counted as card memory");
        assert!(sys_owners().iter().any(|&(o, b, n)| o == owner && b >= (2 << 20) && n == 1));
        assert!(alloc_groups(1 << 20).iter().any(|&(loc, b, o, n)| !loc && o == owner && b >= (2 << 20) && n == 1));
        drop(r);
        assert!(sys_owners().iter().all(|&(o, _, _)| o != owner));
        assert!(alloc_groups(1 << 20).iter().all(|&(_, _, o, _)| o != owner));
    }
}
