//! The last submission that wrote or moved each texture: the queue's fence and the value it
//! reaches after that submission, so a processor read of a texture the card writes waits for
//! exactly that work (stream's read-back), not for the whole queue.
//!
//! What a list does to a texture is noted where gfx sees it, per PC list (the real list a game
//! list's calls go to at the time): a barrier naming it (slots 26 and 146), a copy or resolve into
//! it, a render-target or depth view bound (slot 50) or cleared (slots 52 and 51). At a
//! submission's own signal (`sched::ran`) every texture its lists noted gets that (fence, value).
//! Not seen: writes through unordered-access views in descriptor tables or root slots (a dispatch
//! names no resource); the game barriers such a texture before another use, and that barrier is
//! seen, but a lock with no barrier between the writing dispatch and it is not covered.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
use windows::core::Interface;

/// Real resources each real list wrote or moved, since its reset.
static LISTS: Mutex<Option<HashMap<usize, HashSet<usize>>>> = Mutex::new(None);
/// Each real resource's last such submission: (its queue's fence, the value after it).
static LAST: Mutex<Option<HashMap<usize, (ID3D12Fence, u64)>>> = Mutex::new(None);
/// Real resources behind real target and depth view handles.
static VIEWS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Real list `list` writes or moves real resource `res`.
pub(crate) fn touch(list: *mut c_void, res: *mut c_void) {
    if list.is_null() || res.is_null() {
        return;
    }
    LISTS.lock().unwrap().get_or_insert_with(HashMap::new).entry(list as usize).or_default().insert(res as usize);
}

/// A target or depth view made at real handle `h` over real resource `res` (null: a null view).
pub(crate) fn view(h: usize, res: *mut c_void) {
    let mut g = VIEWS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if res.is_null() {
        m.remove(&h);
    } else {
        m.insert(h, res as usize);
    }
}

/// Real list `list` writes through the views at real handles `hs` (bound or cleared).
pub(crate) fn through(list: *mut c_void, hs: &[usize]) {
    let res: Vec<usize> = {
        let g = VIEWS.lock().unwrap();
        hs.iter().filter_map(|h| g.as_ref()?.get(h).copied()).collect()
    };
    for r in res {
        touch(list, r as *mut c_void);
    }
}

/// A game list's PC lists start again: what they noted goes.
pub(crate) fn reset(lists: &[*mut c_void]) {
    if let Some(m) = LISTS.lock().unwrap().as_mut() {
        for l in lists {
            m.remove(&(*l as usize));
        }
    }
}

/// After a submission's own signal: what its lists noted was last written there.
pub(crate) fn ran(lists: &[*mut c_void], fence: &ID3D12Fence, value: u64) {
    let res: Vec<usize> = {
        let g = LISTS.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        lists.iter().filter_map(|l| m.get(&(*l as usize))).flatten().copied().collect()
    };
    if res.is_empty() {
        return;
    }
    let mut g = LAST.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    for r in res {
        m.insert(r, (fence.clone(), value));
    }
}

/// The last submission that wrote or moved `res` (the real resource): its queue's fence and the
/// value that fence reaches after it. None: no submission gfx saw did.
pub fn last_write(res: &ID3D12Resource) -> Option<(ID3D12Fence, u64)> {
    LAST.lock().unwrap().as_ref()?.get(&(res.as_raw() as usize)).cloned()
}

// ponytail: entries stay after a resource's release; one made later at the same address waits at
// most for a value its queue has passed or will pass (no wrong bytes, no hang). Forget at
// release if the table's size shows.

#[cfg(test)]
mod tests {
    use super::*;

    /// A list's notes reach its texture at the submission's signal; a later submission whose
    /// lists did not touch it leaves it; a reset list's notes go; a view's writes reach its
    /// resource.
    #[test]
    fn the_last_writing_submission_is_kept_per_texture() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::*;
        crate::debug_first();
        let f: ID3D12Fence = unsafe {
            let x: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = x.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap().CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()
        };
        let (a, b, tex, other) = (0x1000usize as *mut c_void, 0x2000usize as *mut c_void, 0x9000usize as *mut c_void, 0x9100usize as *mut c_void);
        touch(a, tex);
        ran(&[a], &f, 5);
        let got = LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).map(|(_, v)| *v);
        assert_eq!(got, Some(5));
        touch(b, other);
        ran(&[b], &f, 6);
        assert_eq!(LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).map(|(_, v)| *v), Some(5), "a later submission that did not touch it");
        reset(&[a]);
        ran(&[a], &f, 7);
        assert_eq!(LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).map(|(_, v)| *v), Some(5), "a reset list's notes go");
        view(0x77, tex);
        through(a, &[0x77]);
        ran(&[a], &f, 8);
        assert_eq!(LAST.lock().unwrap().as_ref().unwrap().get(&(tex as usize)).map(|(_, v)| *v), Some(8), "a write through its view");
    }
}
