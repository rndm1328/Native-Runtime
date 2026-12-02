//! One layout model for textures (lane S, round 3), as `states.rs` is for buffers: the layout
//! Direct3D 12's debug layer holds for each texture subresource, so every texture barrier gfx
//! sends names it.
//!
//! What the layer does with texture layouts (measured on WARP, lane S's round-3 hand-back): a
//! layout lasts across lists, ExecuteCommandLists and queues (no decay); each subresource has
//! its own; the layer checks a barrier's LayoutBefore against the layout the texture holds where
//! the list runs, in submission order (error 1334 at ExecuteCommandLists); a barrier out of the
//! undefined layout (a discard) is accepted whatever is held. A list is recorded before it is
//! submitted, and the game's lists are not recorded in their run order, so a list's first
//! barrier on a texture can only be checked at submit: each PC list keeps, per subresource it
//! touched, the layout its first barrier expects and the one its last leaves (`note`, from list
//! slot 146 after gfx's rewrites); inside the list, a barrier's before is the list's own last
//! layout there. At submit (`fixup`, from `sched::run`, in submission order across every queue)
//! the expectations are compared with the submitted layouts; where they differ a fix-up list of
//! the queue's type moves the texture first, then the list's last layouts become the submitted
//! ones. A layout the queue's type cannot name (a compute list cannot name the target, depth or
//! direct-queue layouts; a copy list only the common one) is moved on a direct queue of gfx's own
//! instead (`across`): that queue waits for the batch that last touched the texture (each batch
//! signals a fence of the layouts' own after it, `executed`), moves it, and signals; the list's
//! queue waits for that before the list. The debug layer takes that order (lane S's probes 142,
//! 144; without the move, 143: 1334).
//!
//! The layer's order is the card's order, not the processor's (lane S's probes 150-152, run 5's 96
//! errors 1334 on fix-up lists): a submission behind a queue Wait not yet met is checked only when
//! the wait is met, after lists other queues submitted later. So a queue with a wait not yet
//! reached (`waited`, `held`) gets no fix-up (its place in the layer's order is not known), the
//! subresources its batch touches are marked as touched out of order until that batch is done
//! (`DEFERRED`), a subresource touched out of order by another queue gets no fix-up, and one that a
//! list touches while another queue's out-of-order touch is not done is not sure any more (`SURE`:
//! the model keeps its processor-order layout, which the present and the read-backs use, counted)
//! until a list in order touches it again. A fix-up the layer could take otherwise is
//! not sent (counted: `UNSURE`); the game's own barrier is left to stand.
//!
//! gfx's and stream's own moves of a texture (the present's copy, the read-backs; `own_move`) take
//! their before-layouts per subresource from the submitted layouts and return each one; one out of
//! the undefined layout comes back in the common layout, recorded.
//!
//! The whole model is behind one switch, `VICTORY_LAYOUTS` (`on`), **on by default** since lane
//! S's round 3h (runs 25, 26, 29, 30 with it on: no Direct3D error; run 24 off: 1334 x20, the
//! game's own depth class). `VICTORY_LAYOUTS=0` is the fallback: gfx and stream send what they
//! sent before it (run 1): no fix-ups or moves, the game's legacy texture
//! transitions legacy, textures made by slot 27 in their legacy state, the whole-texture layout
//! of the game's last barrier recorded at record time, the old present and read-back barriers,
//! buffers returned to COMMON at every close.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, RwLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const UNDEF: u32 = u32::MAX;

/// Whether the model is on: unless `VICTORY_LAYOUTS=0` (read once).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LAYOUTS").as_deref() != Ok("0"))
}
/// Subresources whose layout in the layer the model cannot tell (touched by two queues in an order
/// the layer may take otherwise): no fix-up for them.
static NOT_SURE: Mutex<Option<std::collections::HashSet<(usize, usize)>>> = Mutex::new(None);

/// Tests: whether any subresource of `real` is not sure.
#[cfg(test)]
pub(crate) fn unsure(real: *mut c_void) -> bool {
    NOT_SURE.lock().unwrap().as_ref().is_some_and(|s| s.iter().any(|t| t.0 == real as usize))
}

static LIST_BEFORE: host::Counter = host::Counter::new("gfx layouts: texture barriers sent from the layout their list left the texture in (not the game's before)");
static SPLIT: host::Counter = host::Counter::new("gfx layouts: texture barriers over subresources in different layouts sent one per subresource");
static FIXED: host::Counter = host::Counter::new("gfx layouts: texture subresources moved by a fix-up list at submit to the layout the next list's first barrier expects (error 1334's class)");
static FIXUPS: host::Counter = host::Counter::new("gfx layouts: fix-up lists put before a list at submit");
static CANNOT: host::Counter = host::Counter::new("gfx layouts: texture subresources a list expects in another layout that its queue's type cannot name (moved on gfx's direct queue first)");
static ACROSS: host::Counter = host::Counter::new("gfx layouts: moves made on gfx's own direct queue before a compute or copy list (its queue waits for them)");
static UNMOVED: host::Counter = host::Counter::new("gfx layouts: texture subresources a list expects in a layout no queue could move them to (not moved: error 1334 stays)");
static UNSURE: host::Counter = host::Counter::new("gfx layouts: fix-ups not sent: the list's queue waits for a fence not yet reached, or another queue touched the texture behind such a wait, or its layout is not known (the layer's order is the card's: run 5's 1334s)");
static HELD: host::Counter = host::Counter::new("gfx layouts: PC lists submitted behind a queue wait not yet reached (the layer checks them when it is)");
static OWN_UNSURE: host::Counter = host::Counter::new("gfx layouts: own moves of a texture whose layout the model cannot tell (from its last known layout)");
static NOT_MADE: host::Counter = host::Counter::new("gfx layouts: textures first met at a submission that no creation path told the model of (taken as made in COMMON)");
static ONE_QUEUE: host::Counter = host::Counter::new("gfx layouts: fix-ups sent before a list behind a queue wait on a texture subresource only its own queue ever touched (its before is the one its queue's earlier lists left)");
static OWN: host::Counter = host::Counter::new("gfx layouts: texture subresources gfx or stream moved for its own copy and returned (the present, the read-backs)");

/// A texture's subresource shape: index = mip + slice * mips + plane * mips * slices.
#[derive(Clone, Copy)]
struct Shape {
    mips: u32,
    slices: u32,
    planes: u32,
}

impl Shape {
    #[inline]
    fn pack(self) -> u32 {
        if self.mips > 0 && self.mips < 64 && self.slices > 0 && self.slices < 8192 && self.planes > 0 && self.planes < 16 {
            self.mips | (self.slices << 6) | (self.planes << 19)
        } else {
            0
        }
    }
    #[inline]
    fn unpack(v: u32) -> Option<Shape> {
        if v == 0 {
            return None;
        }
        Some(Shape {
            mips: v & 0x3f,
            slices: (v >> 6) & 0x1fff,
            planes: (v >> 19) & 0xf,
        })
    }
    fn of(real: usize) -> Shape {
        let raw = real as *mut c_void;
        let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else { return Shape { mips: 1, slices: 1, planes: 1 } };
        let d = unsafe { r.GetDesc() };
        let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { d.DepthOrArraySize as u32 };
        Shape { mips: (d.MipLevels as u32).max(1), slices: slices.max(1), planes: planes(d.Format) }
    }
    fn count(&self) -> usize {
        (self.mips * self.slices * self.planes) as usize
    }
    /// The subresources a barrier's range words name (IndexOrFirstMipLevel | NumMipLevels << 32,
    /// FirstArraySlice | NumArraySlices << 32, FirstPlane | NumPlanes << 32).
    #[allow(dead_code)]
    fn range(&self, w: [u64; 3]) -> Vec<usize> {
        let (first, mips_n) = (w[0] as u32, (w[0] >> 32) as u32);
        if first == u32::MAX {
            return (0..self.count()).collect();
        }
        if mips_n == 0 {
            return vec![first as usize].into_iter().filter(|&i| i < self.count()).collect();
        }
        // (A slice or plane count of 0 in a ranged barrier taken as one, as twin.rs does.)
        let (fs, ns) = (w[1] as u32, ((w[1] >> 32) as u32).max(1));
        let (fp, np) = (w[2] as u32, ((w[2] >> 32) as u32).max(1));
        let mut v = Vec::new();
        for p in fp..fp + np {
            for s in fs..fs + ns {
                for m in first..first + mips_n {
                    v.push((m + s * self.mips + p * self.mips * self.slices) as usize);
                }
            }
        }
        v.retain(|&i| i < self.count());
        v
    }
}

fn planes(f: DXGI_FORMAT) -> u32 {
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: f, PlaneCount: 0 };
    let ok = crate::device().is_some_and(|d| unsafe { d.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &mut info as *mut _ as *mut c_void, std::mem::size_of_val(&info) as u32) }.is_ok());
    if ok { (info.PlaneCount as u32).max(1) } else { 1 }
}

/// The submitted layouts, per real texture: its shape and each subresource's layout.
static SUBMITTED: Mutex<Option<HashMap<usize, (Shape, Vec<u32>)>>> = Mutex::new(None);

/// Per PC list: the textures it touched, per subresource (first expected, last left). A first of
/// UNDEF is a discard (any layout). Stored behind `Arc` so `fixup()` and `executed()` share it
/// without deep-cloning per-texture subresource vectors on every submit.
/// Sharded 32 ways by PC command-list pointer so concurrent recording threads never contend.
type ListRec = Vec<(usize, Vec<(Option<u32>, Option<u32>)>)>;
const LIST_SHARDS: usize = 32;
#[repr(align(64))]
struct ListShard(Mutex<Option<HashMap<usize, Arc<ListRec>>>>);
impl ListShard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}
static LISTS: [ListShard; LIST_SHARDS] = [const { ListShard::new() }; LIST_SHARDS];

#[inline]
fn list_shard(pc: usize) -> &'static Mutex<Option<HashMap<usize, Arc<ListRec>>>> {
    let h = (pc as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59;
    &LISTS[h as usize & (LIST_SHARDS - 1)].0
}

/// Zero-allocation result for [`note`] / [`note_with_shape`]: 99.9% of texture barriers stay a
/// single range (`One`); only split subresources with mixed prior layouts allocate (`Many`).
pub(crate) enum NoteResult {
    One(([u64; 3], u32)),
    Many(Vec<([u64; 3], u32)>),
}

impl NoteResult {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[([u64; 3], u32)] {
        match self {
            NoteResult::One(x) => std::slice::from_ref(x),
            NoteResult::Many(v) => v.as_slice(),
        }
    }
    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<([u64; 3], u32)> {
        self.as_slice().to_vec()
    }
}

fn entry<'a>(m: &'a mut HashMap<usize, (Shape, Vec<u32>)>, real: usize, made: u32) -> &'a mut (Shape, Vec<u32>) {
    m.entry(real).or_insert_with(|| {
        let s = Shape::of(real);
        (s, vec![made; s.count()])
    })
}

/// The subresource ranges of each texture that gfx has initialised with a discard of its own
/// (lib.rs: the game's first barrier out of the undefined layout into a target layout).
/// Sharded 32 ways with `RwLock` so repeated checks on already-initialised textures take a
/// shared read lock with no cross-thread contention.
#[repr(align(64))]
struct InitShard(RwLock<Option<HashMap<usize, Vec<[u64; 3]>>>>);
impl InitShard {
    const fn new() -> Self {
        Self(RwLock::new(None))
    }
}
static INITIALISED: [InitShard; LIST_SHARDS] = [const { InitShard::new() }; LIST_SHARDS];

#[inline]
fn init_shard(real: usize) -> &'static RwLock<Option<HashMap<usize, Vec<[u64; 3]>>>> {
    let h = (real as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59;
    &INITIALISED[h as usize & (LIST_SHARDS - 1)].0
}

/// Whether subresources `sub` (a barrier's range words) of texture `real` have not yet been
/// initialised by a discard of gfx's own since the texture was made: true once per range.
pub(crate) fn first_discard(real: *mut c_void, sub: [u64; 3]) -> bool {
    let key = real as usize;
    let shard = init_shard(key);
    {
        let g = shard.read().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().and_then(|m| m.get(&key)).is_some_and(|ranges| ranges.contains(&sub)) {
            return false;
        }
    }
    let mut g = shard.write().unwrap_or_else(|e| e.into_inner());
    let ranges = g.get_or_insert_with(HashMap::new).entry(key).or_default();
    if ranges.contains(&sub) {
        return false;
    }
    ranges.push(sub);
    true
}

/// Clear `real`'s initialised ranges when an overlapping placed target on the shared area heap
/// takes over its heap pages, so `real`'s next activation out of `UNDEFINED` gets `DISCARD` again.
pub(crate) fn uninitialise(real: usize) {
    let shard = init_shard(real);
    {
        let g = shard.read().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_none_or(|m| !m.contains_key(&real)) {
            return;
        }
    }
    if let Some(m) = shard.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&real);
    }
}

/// Texture `real` was made in layout `layout` (a new texture at that address: its old layouts gone).
pub(crate) fn made(real: *mut c_void, layout: u32) {
    uninitialise(real as usize);
    if !on() {
        OFF.lock().unwrap().get_or_insert_with(HashMap::new).insert(real as usize, layout);
        return;
    }
    this_device();
    if let Some(m) = QUEUES.lock().unwrap().as_mut() {
        m.remove(&(real as usize));
    }
    let s = Shape::of(real as usize);
    SUBMITTED.lock().unwrap().get_or_insert_with(Default::default).insert(real as usize, (s, vec![layout; s.count()]));
}

/// PC list `pc` starts recording: its record is new.
pub(crate) fn begin(pc: *mut c_void) {
    crate::depth_alias::begin_list(pc as usize);
    if !on() {
        return;
    }
    if let Some(m) = list_shard(pc as usize).lock().unwrap().as_mut() {
        m.remove(&(pc as usize));
    }
}

/// Record an inline intra-list aliasing re-initialisation (`UNDEFINED -> after_layout` over all
/// subresources) on PC list `pc` so subsequent barriers in `pc` see `after_layout` while
/// preserving any earlier `first` expectation (or recording `UNDEF` if this is `real`'s first
/// touch in `pc`, preventing submit-time `fixup` from emitting pre-list barriers on `real`).
pub(crate) fn note_intra_reinit(pc: *mut c_void, real: *mut c_void, after_layout: u32) {
    if !on() {
        return;
    }
    this_device();
    let shape = {
        let mut g = SUBMITTED.lock().unwrap();
        entry(g.get_or_insert_with(Default::default), real as usize, after_layout).0
    };
    let count = shape.count();
    let mut g = list_shard(pc as usize).lock().unwrap();
    let list = Arc::make_mut(g.get_or_insert_with(Default::default).entry(pc as usize).or_default());
    let k = match list.iter().position(|t| t.0 == real as usize) {
        Some(k) => k,
        None => {
            list.push((real as usize, vec![(None, None); count]));
            list.len() - 1
        }
    };
    for s in &mut list[k].1 {
        if s.0.is_none() {
            s.0 = Some(UNDEF);
        }
        s.1 = Some(after_layout);
    }
}

/// A texture barrier as gfx sends it on PC list `pc` (`made`: the layout the game object was made
/// in, for a texture not seen yet): the barrier's subresource words and before-layouts to send,
/// one entry for the whole range or one per subresource where the list left them in different
/// layouts.
pub(crate) fn note(pc: *mut c_void, real: *mut c_void, made: u32, sub: [u64; 3], before: u32, after: u32) -> NoteResult {
    note_with_shape(pc, real, made, sub, before, after, None)
}

/// Same as [`note`], optionally reusing a cached packed [`Shape`] on `ResourcePre::layout_shape`
/// to avoid locking `SUBMITTED` on already-seen textures.
pub(crate) fn note_with_shape(
    pc: *mut c_void,
    real: *mut c_void,
    made: u32,
    sub: [u64; 3],
    before: u32,
    after: u32,
    shape_cache: Option<&AtomicU32>,
) -> NoteResult {
    this_device();
    let shape = match shape_cache.and_then(|c| Shape::unpack(c.load(Acquire))) {
        Some(s) => s,
        None => {
            let s = {
                let mut g = SUBMITTED.lock().unwrap();
                entry(g.get_or_insert_with(Default::default), real as usize, made).0
            };
            if let Some(c) = shape_cache {
                let packed = s.pack();
                if packed != 0 {
                    c.store(packed, Release);
                }
            }
            s
        }
    };
    let count = shape.count();
    let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
    let mut g = list_shard(pc as usize).lock().unwrap();
    let list = Arc::make_mut(g.get_or_insert_with(Default::default).entry(pc as usize).or_default());
    let k = match list.iter().position(|t| t.0 == real as usize) {
        Some(k) => k,
        None => {
            list.push((real as usize, vec![(None, None); count]));
            list.len() - 1
        }
    };
    let subs = &mut list[k].1;
    // Fast zero-allocation path for a single subresource (`first != u32::MAX && mips_n == 0`).
    if first != u32::MAX && mips_n == 0 {
        let i = first as usize;
        if i >= subs.len() {
            return NoteResult::One((sub, before));
        }
        let h = if before == UNDEF { UNDEF } else { subs[i].1.unwrap_or(before) };
        if subs[i].1.is_none() {
            subs[i].0 = Some(before);
        }
        subs[i].1 = Some(after);
        if h != before {
            LIST_BEFORE.hit();
        }
        return NoteResult::One((sub, h));
    }
    // Whole-texture or ranged barrier: check uniformity in place without allocating `idx`/`held`.
    let mut uniform: Option<u32> = None;
    let mut mixed = false;
    if first == u32::MAX {
        for s in subs.iter() {
            let h = if before == UNDEF { UNDEF } else { s.1.unwrap_or(before) };
            match uniform {
                None => uniform = Some(h),
                Some(u) if u != h => {
                    mixed = true;
                    break;
                }
                _ => {}
            }
        }
        if !mixed {
            for s in subs.iter_mut() {
                if s.1.is_none() {
                    s.0 = Some(before);
                }
                s.1 = Some(after);
            }
            let h = uniform.unwrap_or(before);
            if h != before {
                LIST_BEFORE.hit();
            }
            return NoteResult::One((sub, h));
        }
        SPLIT.hit();
        let mut out = Vec::with_capacity(subs.len());
        for (i, s) in subs.iter_mut().enumerate() {
            let h = if before == UNDEF { UNDEF } else { s.1.unwrap_or(before) };
            if s.1.is_none() {
                s.0 = Some(before);
            }
            s.1 = Some(after);
            out.push(([i as u64, 0, 0], h));
        }
        return NoteResult::Many(out);
    }
    let (fs, ns) = (sub[1] as u32, ((sub[1] >> 32) as u32).max(1));
    let (fp, np) = (sub[2] as u32, ((sub[2] >> 32) as u32).max(1));
    'scan: for p in fp..fp + np {
        for sl in fs..fs + ns {
            for m in first..first + mips_n {
                let i = (m + sl * shape.mips + p * shape.mips * shape.slices) as usize;
                if i >= subs.len() {
                    continue;
                }
                let h = if before == UNDEF { UNDEF } else { subs[i].1.unwrap_or(before) };
                match uniform {
                    None => uniform = Some(h),
                    Some(u) if u != h => {
                        mixed = true;
                        break 'scan;
                    }
                    _ => {}
                }
            }
        }
    }
    if !mixed {
        for p in fp..fp + np {
            for sl in fs..fs + ns {
                for m in first..first + mips_n {
                    let i = (m + sl * shape.mips + p * shape.mips * shape.slices) as usize;
                    if i >= subs.len() {
                        continue;
                    }
                    if subs[i].1.is_none() {
                        subs[i].0 = Some(before);
                    }
                    subs[i].1 = Some(after);
                }
            }
        }
        let h = uniform.unwrap_or(before);
        if h != before {
            LIST_BEFORE.hit();
        }
        return NoteResult::One((sub, h));
    }
    SPLIT.hit();
    let mut out = Vec::new();
    for p in fp..fp + np {
        for sl in fs..fs + ns {
            for m in first..first + mips_n {
                let i = (m + sl * shape.mips + p * shape.mips * shape.slices) as usize;
                if i >= subs.len() {
                    continue;
                }
                let h = if before == UNDEF { UNDEF } else { subs[i].1.unwrap_or(before) };
                if subs[i].1.is_none() {
                    subs[i].0 = Some(before);
                }
                subs[i].1 = Some(after);
                out.push(([i as u64, 0, 0], h));
            }
        }
    }
    NoteResult::Many(out)
}

/// The layout texture `real` is in where game list `list` is now (its own last barrier on
/// subresource 0, else the submitted layout); None: not seen.
pub(crate) fn at(list: *mut c_void, real: *mut c_void) -> Option<u32> {
    if !on() {
        return None;
    }
    own_at(list, real).or_else(|| submitted(real))
}

/// The layout `list`'s own last barrier left texture `real`'s subresource `sub` in (None: the
/// list has not moved it, or the model is off).
pub(crate) fn own_at_sub(list: *mut c_void, real: *mut c_void, sub: u32) -> Option<u32> {
    if !on() {
        return None;
    }
    let pc = crate::real_of(list) as usize;
    list_shard(pc)
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&pc))
        .and_then(|l| l.iter().find(|t| t.0 == real as usize))
        .and_then(|t| t.1.get(sub as usize)?.1)
}

/// The layout `list`'s own last barrier left texture `real`'s subresource 0 in (None: the list
/// has not moved it, or the model is off).
pub(crate) fn own_at(list: *mut c_void, real: *mut c_void) -> Option<u32> {
    own_at_sub(list, real, 0)
}

/// The submitted layout of texture `real`'s subresource 0 (None: not seen, or not known).
/// The model off: each real texture's layout after the lists submitted so far (whole-texture
/// barriers only; a one-subresource move is not followed), else the one it was made in. The
/// read-backs' and the present's before.
// ponytail: an entry stays after its texture's release until a texture made at the same real
// address replaces it (`made`); forget at release if the table's size shows.
static OFF: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

pub(crate) fn off_submitted(real: usize, after: u32) {
    OFF.lock().unwrap().get_or_insert_with(HashMap::new).insert(real, after);
}

pub(crate) fn off_at(real: *mut c_void) -> Option<u32> {
    if on() {
        return None;
    }
    OFF.lock().unwrap().as_ref()?.get(&(real as usize)).copied()
}

pub(crate) fn submitted(real: *mut c_void) -> Option<u32> {
    if !on() {
        return None;
    }
    SUBMITTED.lock().unwrap().as_ref()?.get(&(real as usize)).and_then(|t| t.1.first().copied())
}

/// Per queue, the waits put on it (sched's cell waits, the game's queue waits, the waits for moves).
#[allow(clippy::type_complexity)]
static WAITS: Mutex<Option<HashMap<usize, Vec<(ID3D12Fence, u64)>>>> = Mutex::new(None);

/// A queue Wait for `value` on `fence` put on `queue`.
pub(crate) fn waited(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
    if !on() {
        return;
    }
    this_device();
    WAITS.lock().unwrap().get_or_insert_with(Default::default).entry(queue.as_raw() as usize).or_default().push((fence.clone(), value));
}

/// Whether `queue` has a wait the card has not reached. The card's fence values lag the layer's
/// view of them, so this says held where the layer may already have gone on: it errs on the side
/// of sending no fix-up.
fn held(queue: usize) -> bool {
    let mut g = WAITS.lock().unwrap();
    let Some(w) = g.as_mut().and_then(|m| m.get_mut(&queue)) else { return false };
    w.retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
    !w.is_empty()
}

/// Per texture, per subresource: the one queue that has touched it since it was made, or
/// `MANY` once another has. A subresource only one queue touches is checked by the layer in that
/// queue's order, whatever that queue waits for: the layout its earlier lists left is the one the
/// layer holds before the next (the 1334 class of the game's own barriers on lists behind a wait:
/// s-on, runs 1 and 8).
// ponytail: a texture first touched by a second queue while the first queue's list with a
// same-queue fix-up is still behind its wait can still meet that fix-up out of order, once per
// subresource (it is `MANY` from then on); a texture's first touch never takes the rule.
#[allow(clippy::type_complexity)]
static QUEUES: Mutex<Option<HashMap<usize, Vec<usize>>>> = Mutex::new(None);
const MANY: usize = usize::MAX;
const NONE_YET: usize = 0;

/// Fence identifier inside `QFENCES`: `(queue_raw, is_mid)`.
/// `is_mid == false` reuses the queue's own end-of-submit fence (zero extra `queue.Signal` on
/// final batches); `is_mid == true` is a dedicated mid-submission fence signaled only when
/// `sched::run` flushes a non-final sub-batch (e.g. before a mid-submission wait/write).
type FenceKey = (usize, bool);

/// Subresources a held batch touched: `(FenceKey, fence_value)` referencing `QFENCES` (avoids
/// per-subresource `ID3D12Fence` COM `AddRef`/`Release` traffic in `executed()` and `fixup()`).
#[allow(clippy::type_complexity)]
static DEFERRED: Mutex<Option<HashMap<(usize, usize), Vec<(FenceKey, u64)>>>> = Mutex::new(None);

/// Snapshot of completed fence values for every entry in `QFENCES`.
/// Uses an inline 32-slot buffer on the hot path (normal runs have < 10 queues) and spills to a
/// `Vec` if more than 32 queue fences exist (e.g. across many queues in a single process).
enum FenceSnap {
    Inline([(FenceKey, u64); 32], usize),
    Heap(Vec<(FenceKey, u64)>),
}

impl FenceSnap {
    #[inline]
    fn empty() -> Self {
        Self::Inline([((0usize, false), 0u64); 32], 0)
    }

    #[inline]
    fn as_slice(&self) -> &[(FenceKey, u64)] {
        match self {
            Self::Inline(buf, n) => &buf[..*n],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Snapshot completed fence values for every entry in `QFENCES` once per `fixup()`/`own_move()`.
fn qfences_completed() -> FenceSnap {
    let g = QFENCES.lock().unwrap();
    let Some(m) = g.as_ref() else {
        return FenceSnap::empty();
    };
    if m.len() <= 32 {
        let mut out = [((0usize, false), 0u64); 32];
        let mut n = 0usize;
        for (&fk, (f, _)) in m.iter() {
            out[n] = (fk, unsafe { f.GetCompletedValue() });
            n += 1;
        }
        FenceSnap::Inline(out, n)
    } else {
        let mut out = Vec::with_capacity(m.len());
        for (&fk, (f, _)) in m.iter() {
            out.push((fk, unsafe { f.GetCompletedValue() }));
        }
        FenceSnap::Heap(out)
    }
}

#[inline]
fn done_for(snap: &[(FenceKey, u64)], fk: FenceKey) -> u64 {
    for &(k, v) in snap {
        if k == fk {
            return v;
        }
    }
    u64::MAX
}

/// Whether subresource `i` of `real` has a touch out of order by a queue other than `queue` not
/// yet done, using caller-held `DEFERRED` map and a per-`fixup` queue-fence completion snapshot.
fn out_of_order_in(
    de: &mut Option<HashMap<(usize, usize), Vec<(FenceKey, u64)>>>,
    real: usize,
    i: usize,
    queue: usize,
    snap: &[(FenceKey, u64)],
) -> bool {
    let Some(m) = de.as_mut() else { return false };
    let Some(v) = m.get_mut(&(real, i)) else { return false };
    v.retain(|&(fk, x)| done_for(snap, fk) < x);
    let other = v.iter().any(|&(fk, _)| fk.0 != queue);
    if v.is_empty() {
        m.remove(&(real, i));
    }
    other
}

/// A texture's size and format, for the log lines (the card run's textures have no other name).
fn about(real: usize) -> String {
    let raw = real as *mut c_void;
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&raw) }) else { return String::new() };
    let d = unsafe { r.GetDesc() };
    format!("{}x{}x{} mips {} format {} flags {:#x}", d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0)
}

/// Whether subresource `i` (of `n`) of texture `real` was touched before, and by queue `q` alone
/// (so the layout the model holds is one `q`'s own earlier list left); `q`'s touch now recorded.
/// A first touch is not: another queue's list submitted after it may be checked first.
fn one_queue_in(qs: &mut Option<HashMap<usize, Vec<usize>>>, real: usize, i: usize, q: usize, n: usize) -> bool {
    let v = qs.get_or_insert_with(Default::default).entry(real).or_insert_with(|| vec![NONE_YET; n]);
    if v.len() < n {
        v.resize(n, NONE_YET);
    }
    let slot = &mut v[i];
    let before = *slot;
    *slot = if before == NONE_YET || before == q { q } else { MANY };
    before == q
}

/// Whether a list of type `ty` may name layout `l` (measured on WARP for compute and copy lists:
/// lane S's round-3 probes 40-131; the direct list's from the layout names).
fn legal(ty: D3D12_COMMAND_LIST_TYPE, l: u32) -> bool {
    if l == UNDEF {
        return true;
    }
    match ty {
        D3D12_COMMAND_LIST_TYPE_DIRECT => l <= 11 || (18..=23).contains(&l),
        D3D12_COMMAND_LIST_TYPE_COMPUTE => [0, 1, 3, 6, 7, 8].contains(&l) || (24..=29).contains(&l),
        D3D12_COMMAND_LIST_TYPE_COPY => l == 0,
        _ => false,
    }
}

/// Fix-up lists: (type, allocator, list, the queue fence and value after which it is free).
#[allow(clippy::type_complexity)]
static POOL: Mutex<Vec<(i32, ID3D12CommandAllocator, ID3D12GraphicsCommandList7, Option<(ID3D12Fence, u64)>)>> = Mutex::new(Vec::new());

/// At submit, before PC list `pc` goes to a queue of type `ty` whose fence reaches
/// `done` after this submission: a closed fix-up list moving the textures `pc` expects elsewhere,
/// and any cross-queue work (`across`) that `sched::run` executes on gfx's direct queue *after*
/// flushing earlier lists in the current batch so `STAMPS` covers them; the submitted layouts then
/// become those `pc` leaves.
pub(crate) fn fixup(queue: &ID3D12CommandQueue, ty: D3D12_COMMAND_LIST_TYPE, pc: *mut c_void, done: (&ID3D12Fence, u64)) -> Option<Fix> {
    if !on() {
        return None;
    }
    this_device();
    let rec = list_shard(pc as usize).lock().unwrap().as_ref().and_then(|m| m.get(&(pc as usize)).cloned());
    let alias_rec = crate::depth_alias::list_rec(pc as usize);
    if rec.is_none() && alias_rec.is_none() {
        return None;
    }
    let qk = queue.as_raw() as usize;
    // `VICTORY_LAYOUT_FIXUPS=0`: the model still follows the layouts, but sends no fix-up and no
    // move (the game's own barriers alone, as before the model), for a card run to compare.
    static FIXUPS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = !*FIXUPS_ON.get_or_init(|| std::env::var("VICTORY_LAYOUT_FIXUPS").as_deref() != Ok("0"));
    let held = held(qk) || off;
    if held {
        HELD.hit();
    }
    let mut stage1_here: Vec<(usize, bool, u32)> = Vec::new();
    let mut stage1_across: Vec<(usize, bool, u32)> = Vec::new();
    let mut evicted_reals: Vec<usize> = Vec::new();
    let mut moves: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut across: Vec<(usize, usize, u32, u32)> = Vec::new();
    // Subresources to mark not sure, and those a list in order makes sure again.
    let (mut unsure, mut sure): (Vec<(usize, usize)>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
    {
        let mut g = SUBMITTED.lock().unwrap();
        let mut de_g = DEFERRED.lock().unwrap();
        let snap_store = if de_g.as_ref().is_some_and(|m| !m.is_empty()) {
            qfences_completed()
        } else {
            FenceSnap::empty()
        };
        let snap = snap_store.as_slice();
        let mut ns_g = NOT_SURE.lock().unwrap();
        let mut q_g = QUEUES.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);

        // Submission-order depth-alias re-initialisation (`UNDEFINED + DISCARD` for depth parents,
        // `UNDEFINED` for colour twins). Because `LayoutBefore = UNDEFINED` is valid from any
        // layout, this runs unconditionally even when `held || other || doubt` is true.
        let mut reinit_info: HashMap<usize, (bool, Vec<u32>)> = HashMap::new();
        if let Some(arec) = alias_rec.as_ref() {
            let plan = crate::depth_alias::resolve_at_submit(arec);
            evicted_reals = plan.evicted;
            for (real, is_depth, expected_layout) in plan.reinits {
                let s1_layout = if is_depth {
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32
                } else {
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32
                };
                let t = entry(m, real, s1_layout);
                let prev_layouts = t.1.clone();
                let via_across = !legal(ty, s1_layout);
                if via_across {
                    stage1_across.push((real, is_depth, s1_layout));
                } else {
                    stage1_here.push((real, is_depth, s1_layout));
                }
                for (i, slot) in t.1.iter_mut().enumerate() {
                    *slot = s1_layout;
                    sure.push((real, i));
                }
                let in_rec = rec.as_ref().is_some_and(|r| r.iter().any(|x| x.0 == real));
                if !in_rec {
                    // Non-barrier touch (e.g. ClearDepthStencilView, OMSetRenderTargets,
                    // CopyResource, CopyTextureRegion): move from Stage 1 into the expected layout.
                    let copy_dest = D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32;
                    let copy_src = D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32;
                    let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
                    for (i, slot) in t.1.iter_mut().enumerate() {
                        let prev = prev_layouts.get(i).copied().unwrap_or(UNDEF);
                        let target = if expected_layout == copy_dest || expected_layout == copy_src {
                            if prev == common || prev == expected_layout { prev } else { expected_layout }
                        } else if expected_layout != UNDEF {
                            expected_layout
                        } else if prev != UNDEF {
                            prev
                        } else {
                            s1_layout
                        };
                        if target != s1_layout && target != UNDEF {
                            if !via_across && legal(ty, target) {
                                moves.push((real, i, s1_layout, target));
                                *slot = target;
                            } else if legal(D3D12_COMMAND_LIST_TYPE_DIRECT, target) {
                                if !via_across {
                                    // Keep Stage 1 ahead of Stage 2 on DIRECT if `target` needs DIRECT.
                                    if let Some(pos) = stage1_here.iter().position(|x| x.0 == real) {
                                        let item = stage1_here.remove(pos);
                                        stage1_across.push(item);
                                    }
                                }
                                across.push((real, i, s1_layout, target));
                                *slot = target;
                            }
                        }
                    }
                } else {
                    reinit_info.insert(real, (via_across, prev_layouts));
                }
            }
        }

        if let Some(rec) = rec.as_ref() {
            for (real, subs) in rec.iter() {
                if !m.contains_key(real) {
                    // Risk (lane S, round 3f): no creation path told the model of it.
                    NOT_MADE.hit();
                }
                let t = entry(m, *real, D3D12_BARRIER_LAYOUT_COMMON.0 as u32);
                let mut reinit_entry = reinit_info.get(real).map(|(va, pl)| (*va, pl.as_slice()));
                for (i, (first, last)) in subs.iter().enumerate() {
                    if first.is_none() && last.is_none() {
                        if let Some((via_across, prev_layouts)) = reinit_entry {
                            if let Some(have) = t.1.get_mut(i) {
                                let prev = prev_layouts.get(i).copied().unwrap_or(UNDEF);
                                if prev != UNDEF && prev != *have && crate::layout_access(*have).is_some() {
                                    if !via_across && legal(ty, prev) {
                                        moves.push((*real, i, *have, prev));
                                        *have = prev;
                                    } else if via_across && legal(D3D12_COMMAND_LIST_TYPE_DIRECT, prev) {
                                        across.push((*real, i, *have, prev));
                                        *have = prev;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let Some(have) = t.1.get_mut(i) else { continue };
                    let other = out_of_order_in(&mut de_g, *real, i, qk, snap);
                    let doubt = ns_g.as_ref().is_some_and(|s| s.contains(&(*real, i)));
                    let alone = !off && one_queue_in(&mut q_g, *real, i, qk, subs.len()) && !other && !doubt;
                    if let Some((ref mut via_across, _)) = reinit_entry {
                        // Stage 1 just initialised `real` out of `UNDEFINED` into `*have`, so its
                        // layout before this list is certain regardless of `held || other || doubt`.
                        if let Some(f) = *first {
                            if f != UNDEF && f != *have {
                                if !*via_across && legal(ty, *have) && legal(ty, f) && crate::layout_access(*have).is_some() {
                                    moves.push((*real, i, *have, f));
                                } else if legal(D3D12_COMMAND_LIST_TYPE_DIRECT, *have) && legal(D3D12_COMMAND_LIST_TYPE_DIRECT, f) && crate::layout_access(*have).is_some() {
                                    if !*via_across {
                                        if let Some(pos) = stage1_here.iter().position(|x| x.0 == *real) {
                                            let item = stage1_here.remove(pos);
                                            stage1_across.push(item);
                                        }
                                        // Move any prior local Stage 2 moves for `*real` onto across too.
                                        let mut idx = 0;
                                        while idx < moves.len() {
                                            if moves[idx].0 == *real {
                                                across.push(moves.remove(idx));
                                            } else {
                                                idx += 1;
                                            }
                                        }
                                        *via_across = true;
                                    }
                                    across.push((*real, i, *have, f));
                                }
                            }
                        }
                        if let Some(l) = *last {
                            *have = l;
                        }
                        sure.push((*real, i));
                        continue;
                    }
                    if let Some(f) = *first {
                        let here = *have == UNDEF || legal(ty, *have) && legal(ty, f) && crate::layout_access(*have).is_some();
                        if f != UNDEF && f != *have && (held || other || doubt) && !(alone && here) {
                            // The layer may hold another layout here than the model: none sent.
                            if UNSURE.hit() <= 16 {
                                host::log!("gfx layouts: no fix-up before PC list {} (type {}): texture {real:#x} ({}) subresource {i} expected in layout {f}, the model's {have}: {}", crate::object_name(pc), ty.0, about(*real), if held { "its queue waits for a fence not yet reached" } else if other { "another queue touched it behind such a wait" } else { "its layout is not sure" });
                            }
                        } else if f != UNDEF && f != *have {
                            if *have == UNDEF || legal(ty, *have) && legal(ty, f) && crate::layout_access(*have).is_some() {
                                if FIXED.get() + (moves.len() as u64) < 16 {
                                    host::log!("gfx layouts: fix-up before PC list {} (type {}): texture {real:#x} ({}) subresource {i} from layout {have} to {f}", crate::object_name(pc), ty.0, about(*real));
                                }
                                if held {
                                    ONE_QUEUE.hit();
                                }
                                moves.push((*real, i, *have, f));
                            } else if legal(D3D12_COMMAND_LIST_TYPE_DIRECT, *have) && legal(D3D12_COMMAND_LIST_TYPE_DIRECT, f) && crate::layout_access(*have).is_some() {
                                if CANNOT.hit() <= 16 {
                                    host::log!("gfx layouts: PC list {} (type {}) expects texture {real:#x} subresource {i} in layout {f}, held in {have}: its type cannot name that; moved on gfx's direct queue first", crate::object_name(pc), ty.0);
                                }
                                across.push((*real, i, *have, f));
                            } else if UNMOVED.hit() <= 16 {
                                host::log!("gfx layouts: PC list {} (type {}) expects texture {real:#x} subresource {i} in layout {f}, held in {have}: no queue moves it", crate::object_name(pc), ty.0);
                            }
                        }
                    }
                    if let Some(l) = *last {
                        *have = l;
                        // Another queue's touch out of order not yet done: either may be the
                        // layer's last. A list in order makes it sure again.
                        if other {
                            unsure.push((*real, i));
                        } else {
                            sure.push((*real, i));
                        }
                    }
                }
            }
        }
        // A list behind a wait for moves counts as held (its touches out of order) too.
        let held_now = held || !stage1_across.is_empty() || !across.is_empty();
        if !unsure.is_empty() || (!held_now && !sure.is_empty()) {
            let s = ns_g.get_or_insert_with(Default::default);
            s.extend(unsure);
            if !held_now {
                for k in sure {
                    s.remove(&k);
                }
            }
        } else if !reinit_info.is_empty() {
            // Stage 1 UNDEFINED re-init always clears doubt on its own resources even if held.
            if let Some(s) = ns_g.as_mut() {
                for (r, _) in &reinit_info {
                    s.retain(|&(x, _)| x != *r);
                }
            }
        }
    }
    let has_across = !stage1_across.is_empty() || !across.is_empty();
    let alias_flush_here = !stage1_here.is_empty() || (!has_across && !evicted_reals.is_empty());
    let alias_flush_across = !stage1_across.is_empty() || (has_across && !evicted_reals.is_empty());
    // When `!has_across`, any evicted overlapping sibling last touched on a *different* command
    // queue still requires a cross-queue `queue.Wait` before this queue flushes caches and
    // activates the new sibling (e.g. DIRECT evicting an async-COMPUTE twin or vice versa).
    let mut wait_fences: Vec<(ID3D12Fence, u64)> = Vec::new();
    if !has_across && !evicted_reals.is_empty() {
        let mut wait_keys: Vec<(FenceKey, u64)> = Vec::new();
        if let Some(st) = STAMPS.lock().unwrap().as_ref() {
            for &old in &evicted_reals {
                if let Some(&(fk, sv)) = st.get(&old) {
                    if fk.0 != qk {
                        if let Some(existing) = wait_keys.iter_mut().find(|(k, _)| *k == fk) {
                            existing.1 = existing.1.max(sv);
                        } else {
                            wait_keys.push((fk, sv));
                        }
                    }
                }
            }
        }
        if !wait_keys.is_empty() {
            if let Some(qf) = QFENCES.lock().unwrap().as_ref() {
                for (fk, sv) in wait_keys {
                    if let Some((sf, _)) = qf.get(&fk) {
                        if unsafe { sf.GetCompletedValue() } < sv {
                            wait_fences.push((sf.clone(), sv));
                        }
                    }
                }
            }
        }
    }
    let held = held || has_across || !wait_fences.is_empty();
    let alias_reals = alias_rec.as_ref().map(|a| a.touched_reals.clone()).unwrap_or_default();
    let touched = Touched { rec, alias_reals, held };
    let across_work = if has_across {
        let mut wait_reals: Vec<usize> = Vec::new();
        for &(r, ..) in &stage1_across {
            if !wait_reals.contains(&r) {
                wait_reals.push(r);
            }
        }
        for &(r, ..) in &across {
            if !wait_reals.contains(&r) {
                wait_reals.push(r);
            }
        }
        for r in evicted_reals {
            if !wait_reals.contains(&r) {
                wait_reals.push(r);
            }
        }
        Some(AcrossWork { stage1: stage1_across, stage2: across, wait_reals, alias_flush: alias_flush_across })
    } else {
        None
    };
    if !alias_flush_here && moves.is_empty() {
        return Some(Fix { list: None, across: across_work, wait_fences, touched });
    }
    FIXED.add((stage1_here.len() + moves.len()) as u64);
    FIXUPS.hit();
    let list = recording(ty, done)?;
    send_alias_reinit(&list, &stage1_here, alias_flush_here);
    send(&list, moves.iter().map(|&(real, i, have, f)| (real, i, have, f)));
    if let Err(e) = unsafe { list.Close() } {
        host::log!("gfx layouts: a fix-up list's close failed: {e}");
        return Some(Fix { list: None, across: across_work, wait_fences, touched });
    }
    Some(Fix { list: Some(list.as_raw()), across: across_work, wait_fences, touched })
}

/// Cross-queue moves and/or aliasing re-initialisations to run on gfx's direct queue after
/// `sched::run` flushes any earlier lists already queued in the current batch.
pub(crate) struct AcrossWork {
    stage1: Vec<(usize, bool, u32)>,
    stage2: Vec<(usize, usize, u32, u32)>,
    wait_reals: Vec<usize>,
    alias_flush: bool,
}

/// What `sched::run` puts before a PC list: a fix-up list for its batch, optional cross-queue
/// work on gfx's direct queue, and optional peer-queue fence waits for evicted aliased siblings.
pub(crate) struct Fix {
    pub(crate) list: Option<*mut c_void>,
    pub(crate) across: Option<AcrossWork>,
    pub(crate) wait_fences: Vec<(ID3D12Fence, u64)>,
    touched: Touched,
}

/// The subresources a list touched (shared `Arc<ListRec>` plus any aliased resources touched
/// outside barriers), and whether its queue was held.
struct Touched {
    rec: Option<Arc<ListRec>>,
    alias_reals: Vec<usize>,
    held: bool,
}

impl Fix {
    /// The list joins the batch being made on `queue`: its textures are stamped at `executed`.
    pub(crate) fn joins(self, queue: &ID3D12CommandQueue) -> Option<*mut c_void> {
        PENDING.lock().unwrap().get_or_insert_with(Default::default).entry(queue.as_raw() as usize).or_default().push(self.touched);
        self.list
    }
}

/// Whole-resource aliasing re-initialisation barriers (`GLOBAL_BARRIER` cache flush followed by
/// `UNDEFINED -> DSW (DISCARD)` for depth parents, `UNDEFINED -> UA` for colour twins) emitted
/// ahead of any Stage 2 layout moves.
fn send_alias_reinit(list: &ID3D12GraphicsCommandList7, reinits: &[(usize, bool, u32)], global_flush: bool) {
    if global_flush || !reinits.is_empty() {
        crate::depth_alias::emit_global_flush(list);
    }
    if reinits.is_empty() {
        return;
    }
    let es: Vec<D3D12_TEXTURE_BARRIER> = reinits
        .iter()
        .map(|&(real, is_depth, after)| {
            let raw = real as *mut c_void;
            D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
                AccessAfter: crate::layout_access(after).unwrap_or(D3D12_BARRIER_ACCESS_COMMON),
                LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
                LayoutAfter: D3D12_BARRIER_LAYOUT(after as i32),
                pResource: std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
                Flags: if is_depth { D3D12_TEXTURE_BARRIER_FLAG_DISCARD } else { D3D12_TEXTURE_BARRIER_FLAG_NONE },
            }
        })
        .collect();
    unsafe { list.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: es.len() as u32, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: es.as_ptr() } }]) };
    for mut e in es {
        unsafe { std::mem::ManuallyDrop::drop(&mut e.pResource) };
    }
}

/// Texture barriers (real, subresource, before, after) on `list`, SYNC_ALL and each side its
/// layout's access.
fn send(list: &ID3D12GraphicsCommandList7, moves: impl Iterator<Item = (usize, usize, u32, u32)>) {
    let access = |l: u32| if l == UNDEF { D3D12_BARRIER_ACCESS_NO_ACCESS } else { crate::layout_access(l).unwrap_or(D3D12_BARRIER_ACCESS_COMMON) };
    let es: Vec<D3D12_TEXTURE_BARRIER> = moves
        .map(|(real, i, have, f)| {
            let raw = real as *mut c_void;
            D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: access(have),
                AccessAfter: access(f),
                LayoutBefore: D3D12_BARRIER_LAYOUT(have as i32),
                LayoutAfter: D3D12_BARRIER_LAYOUT(f as i32),
                pResource: std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()),
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: i as u32, ..Default::default() },
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            }
        })
        .collect();
    if es.is_empty() {
        return;
    }
    unsafe { list.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: es.len() as u32, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: es.as_ptr() } }]) };
    for mut e in es {
        unsafe { std::mem::ManuallyDrop::drop(&mut e.pResource) };
    }
}

/// Per queue: the textures the batch being made touches; per texture, the fence value after the
/// last batch that touched it; per `(queue, is_mid)`, the fence and last mid-batch value.
static PENDING: Mutex<Option<HashMap<usize, Vec<Touched>>>> = Mutex::new(None);
static STAMPS: Mutex<Option<HashMap<usize, (FenceKey, u64)>>> = Mutex::new(None);
static QFENCES: Mutex<Option<HashMap<FenceKey, (ID3D12Fence, u64)>>> = Mutex::new(None);

/// After each ExecuteCommandLists of `sched::run` on `queue`: stamp the textures its lists
/// touched with `reused` (the queue's own end-of-submit fence on a final sub-batch, avoiding a
/// redundant `queue.Signal` driver call) or with a mid-submission layouts fence signaled now.
pub(crate) fn executed(queue: &ID3D12CommandQueue, reused: Option<(&ID3D12Fence, u64)>) {
    if !on() {
        return;
    }
    let touched = PENDING.lock().unwrap().as_mut().and_then(|m| m.remove(&(queue.as_raw() as usize))).unwrap_or_default();
    if touched.is_empty() {
        return;
    }
    let k = queue.as_raw() as usize;
    let (fk, val) = if let Some((qf, qv)) = reused {
        let fk = (k, false);
        let mut g = QFENCES.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        match m.get_mut(&fk) {
            Some((cur, v)) if cur.as_raw() != qf.as_raw() => {
                *cur = qf.clone();
                *v = 0;
            }
            Some(_) => {}
            None => {
                m.insert(fk, (qf.clone(), 0));
            }
        }
        (fk, qv)
    } else {
        let fk = (k, true);
        let mut g = QFENCES.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        if !m.contains_key(&fk) {
            let Some(f) = crate::device().and_then(|d| unsafe { d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()) else { return };
            m.insert(fk, (f, 0));
        }
        let (f, v) = m.get_mut(&fk).unwrap();
        *v += 1;
        if unsafe { queue.Signal(&*f, *v) }.is_err() {
            return;
        }
        (fk, *v)
    };
    let any_held = touched.iter().any(|t| t.held);
    let mut st = STAMPS.lock().unwrap();
    let st = st.get_or_insert_with(Default::default);
    if any_held {
        let mut de = DEFERRED.lock().unwrap();
        let de = de.get_or_insert_with(Default::default);
        for t in touched {
            if let Some(rec) = &t.rec {
                for &(real, ref subs) in rec.iter() {
                    st.insert(real, (fk, val));
                    if t.held {
                        for (i, (_, last)) in subs.iter().enumerate() {
                            if last.is_some() {
                                de.entry((real, i)).or_default().push((fk, val));
                            }
                        }
                    }
                }
            }
            for real in t.alias_reals {
                st.insert(real, (fk, val));
            }
        }
    } else {
        for t in touched {
            if let Some(rec) = &t.rec {
                for &(real, _) in rec.iter() {
                    st.insert(real, (fk, val));
                }
            }
            for real in t.alias_reals {
                st.insert(real, (fk, val));
            }
        }
    }
}

/// gfx's own direct queue for the moves a compute or copy list cannot make, its fence and value.
#[allow(clippy::type_complexity)]
static DIRECT: Mutex<Option<(ID3D12CommandQueue, ID3D12Fence, u64)>> = Mutex::new(None);

/// Execute Stage 1 aliasing re-initialisations and/or Stage 2 layout moves on gfx's direct queue,
/// waiting on the batches that last touched their textures and any evicted overlapping siblings:
/// returns the fence value the list's queue waits for.
pub(crate) fn run_across(work: AcrossWork) -> Option<(ID3D12Fence, u64)> {
    let mut g = DIRECT.lock().unwrap();
    if g.is_none() {
        let dev = crate::device()?;
        let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.ok()?;
        if let Ok(o) = q.cast::<ID3D12Object>() {
            crate::name_object(&o, "layout moves queue (direct)");
        }
        let f: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        *g = Some((q, f, 0));
    }
    let (q, f, v) = g.as_mut().unwrap();
    let mut wait_keys: Vec<(FenceKey, u64)> = Vec::new();
    if let Some(st) = STAMPS.lock().unwrap().as_ref() {
        for &real in &work.wait_reals {
            if let Some(&(fk, sv)) = st.get(&real) {
                if !wait_keys.iter().any(|&(k, x)| k == fk && x >= sv) {
                    wait_keys.push((fk, sv));
                }
            }
        }
    }
    let mut waits: Vec<(ID3D12Fence, u64)> = Vec::new();
    if !wait_keys.is_empty() {
        if let Some(qf) = QFENCES.lock().unwrap().as_ref() {
            for (fk, sv) in wait_keys {
                if let Some((sf, _)) = qf.get(&fk) {
                    waits.push((sf.clone(), sv));
                }
            }
        }
    }
    for (wf, wv) in &waits {
        if unsafe { wf.GetCompletedValue() } < *wv {
            let _ = unsafe { q.Wait(wf, *wv) };
        }
    }
    let list = recording(D3D12_COMMAND_LIST_TYPE_DIRECT, (&*f, *v + 1))?;
    send_alias_reinit(&list, &work.stage1, work.alias_flush);
    send(&list, work.stage2.iter().copied());
    if let Err(e) = unsafe { list.Close() } {
        host::log!("gfx layouts: a move list's close failed: {e}");
        return None;
    }
    ACROSS.hit();
    unsafe { q.ExecuteCommandLists(&[Some(list.cast().ok()?)]) };
    *v += 1;
    unsafe { q.Signal(&*f, *v) }.ok()?;
    Some((f.clone(), *v))
}

/// gfx's or stream's own move of texture `res` (made in `made`, for one not seen) into `to` for a
/// copy of its own on `list`: subresource `sub` (None: every one), each from the layout the lists
/// submitted so far left it in. `OwnMove::back` on the same list returns them.
/// The order the model applies layouts in is the order the debug layer checks them in only if no
/// two threads interleave a submission's fix-ups and its ExecuteCommandLists: held across
/// `sched::run`, and by gfx's and stream's own moves from `own_move` to their ExecuteCommandLists
/// (nothing there waits for the card).
static ORDER: Mutex<()> = Mutex::new(());

/// The device the model's lists, queue and fences belong to: when another is made (tests make one
/// each), everything the model holds is dropped, so nothing of one device is used with another.
/// Checked lock-free via `DEVICE_RAW` on the hot path (zero mutex lock or COM AddRef per barrier).
static DEVICE_RAW: AtomicUsize = AtomicUsize::new(0);
static DEVICE: Mutex<usize> = Mutex::new(0);

#[inline]
fn this_device() {
    let now = crate::device_raw();
    if DEVICE_RAW.load(Acquire) == now {
        return;
    }
    this_device_slow(now);
}

#[cold]
fn this_device_slow(now: usize) {
    let mut g = DEVICE.lock().unwrap();
    if *g == now {
        DEVICE_RAW.store(now, Release);
        return;
    }
    *g = now;
    DEVICE_RAW.store(now, Release);
    drop(g);
    *SUBMITTED.lock().unwrap() = None;
    for shard in &LISTS {
        *shard.0.lock().unwrap() = None;
    }
    for shard in &INITIALISED {
        *shard.0.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
    *NOT_SURE.lock().unwrap() = None;
    *QUEUES.lock().unwrap() = None;
    *WAITS.lock().unwrap() = None;
    *DEFERRED.lock().unwrap() = None;
    POOL.lock().unwrap().clear();
    *PENDING.lock().unwrap() = None;
    *STAMPS.lock().unwrap() = None;
    *QFENCES.lock().unwrap() = None;
    *DIRECT.lock().unwrap() = None;
    crate::depth_alias::reset_submit_state();
}

pub fn layout_order() -> std::sync::MutexGuard<'static, ()> {
    ORDER.lock().unwrap_or_else(|p| p.into_inner())
}

pub struct OwnMove {
    res: usize,
    to: u32,
    back: Vec<(usize, u32)>,
    _keep: ID3D12Resource,
}

pub fn own_move(list: &ID3D12GraphicsCommandList7, res: &ID3D12Resource, sub: Option<u32>, to: D3D12_BARRIER_LAYOUT, made: u32) -> OwnMove {
    this_device();
    let real = res.as_raw() as usize;
    let to = to.0 as u32;
    let held: Vec<(usize, u32)> = {
        let mut g = SUBMITTED.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        // A texture the model never saw (stream's own): `made` for every subresource, not kept (an
        // entry kept would outlive the texture and be taken by the next one at its address).
        let mut own = None;
        let t = match m.get_mut(&real) {
            Some(t) => t,
            None => {
                let s = Shape::of(real);
                own.insert((s, vec![made; s.count()]))
            }
        };
        let pending = {
            let de_g = DEFERRED.lock().unwrap();
            if de_g.as_ref().is_some_and(|d| !d.is_empty()) {
                let snap_store = qfences_completed();
                let snap = snap_store.as_slice();
                de_g.as_ref().is_some_and(|d| d.iter().any(|((r, _), v)| *r == real && v.iter().any(|&(fk, x)| done_for(snap, fk) < x)))
            } else {
                false
            }
        };
        if pending || NOT_SURE.lock().unwrap().as_ref().is_some_and(|s| s.iter().any(|t| t.0 == real)) {
            if OWN_UNSURE.hit() <= 8 {
                host::log!("gfx layouts: an own move of texture {real:#x} whose layout the model cannot tell (from its layout in the processor's order)");
            }
        }
        let all: Vec<(usize, u32)> = t.1.iter().copied().enumerate().collect();
        let moved: Vec<(usize, u32)> = all.into_iter().filter(|&(i, l)| sub.is_none_or(|s| s as usize == i) && l != to).collect();
        // One out of the undefined layout comes back common.
        for &(i, l) in &moved {
            if l == UNDEF {
                t.1[i] = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
            }
        }
        moved
    };
    OWN.add(held.len() as u64);
    send(list, held.iter().map(|&(i, l)| (real, i, l, to)));
    let back = held.into_iter().map(|(i, l)| (i, if l == UNDEF { D3D12_BARRIER_LAYOUT_COMMON.0 as u32 } else { l })).collect();
    OwnMove { res: real, to, back, _keep: res.clone() }
}

impl OwnMove {
    pub fn back(self, list: &ID3D12GraphicsCommandList7) {
        send(list, self.back.iter().map(|&(i, l)| (self.res, i, self.to, l)));
    }
}

/// A fix-up list of type `ty` recording: a pooled one the card is done with, or a new one; it is
/// taken again only after `done`.
fn recording(ty: D3D12_COMMAND_LIST_TYPE, done: (&ID3D12Fence, u64)) -> Option<ID3D12GraphicsCommandList7> {
    let mut pool = POOL.lock().unwrap();
    let free = pool.iter().position(|p| p.0 == ty.0 && p.3.as_ref().is_none_or(|(f, v)| unsafe { f.GetCompletedValue() } >= *v));
    let k = match free {
        Some(k) => {
            let (_, a, l, _) = &pool[k];
            if let Err(e) = unsafe { a.Reset() }.and_then(|_| unsafe { l.Reset(a, None) }) {
                host::log!("gfx layouts: a fix-up list's reset failed: {e}");
                return None;
            }
            k
        }
        None => {
            let dev = crate::device()?;
            let made = unsafe { dev.CreateCommandAllocator::<ID3D12CommandAllocator>(ty) }.and_then(|a| unsafe { dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList7>(0, ty, &a, None) }.map(|l| (a, l)));
            let (a, l) = match made {
                Ok(x) => x,
                Err(e) => {
                    host::log!("gfx layouts: a fix-up list could not be made: {e}");
                    return None;
                }
            };
            if let Ok(o) = l.cast::<ID3D12Object>() {
                crate::name_object(&o, &format!("layout fix-up list {} type {}", pool.len(), ty.0));
            }
            pool.push((ty.0, a, l, None));
            pool.len() - 1
        }
    };
    pool[k].3 = Some((done.0.clone(), done.1));
    Some(pool[k].2.clone())
}

/// Counters for the tests: [list befores, splits, subresources fixed, fix-up lists, cannot,
/// moves on gfx's direct queue, unmoved, own, unsure, held, one queue].
#[cfg(test)]
pub(crate) fn counts() -> [u64; 11] {
    [LIST_BEFORE.get(), SPLIT.get(), FIXED.get(), FIXUPS.get(), CANNOT.get(), ACROSS.get(), UNMOVED.get(), OWN.get(), UNSURE.get(), HELD.get(), ONE_QUEUE.get()]
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn shape_pack_unpack_roundtrips_and_rejects_out_of_range() {
        for (mips, slices, planes) in [(1, 1, 1), (14, 1, 1), (12, 6, 2), (63, 8191, 15)] {
            let s = Shape { mips, slices, planes };
            let p = s.pack();
            assert_ne!(p, 0);
            let u = Shape::unpack(p).expect("packed shape unpacks");
            assert_eq!((u.mips, u.slices, u.planes), (mips, slices, planes));
        }
        assert!(Shape::unpack(0).is_none());
        assert_eq!(Shape { mips: 0, slices: 1, planes: 1 }.pack(), 0);
        assert_eq!(Shape { mips: 64, slices: 1, planes: 1 }.pack(), 0);
        assert_eq!(Shape { mips: 1, slices: 8192, planes: 1 }.pack(), 0);
        assert_eq!(Shape { mips: 1, slices: 1, planes: 16 }.pack(), 0);
    }

    #[test]
    fn note_result_exposes_slice_without_alloc_for_single_range() {
        let one = NoteResult::One(([u32::MAX as u64, 0, 0], 7));
        assert_eq!(one.as_slice(), &[([u32::MAX as u64, 0, 0], 7)]);
        let many = NoteResult::Many(vec![([0, 0, 0], 1), ([1, 0, 0], 2)]);
        assert_eq!(many.as_slice().len(), 2);
        assert_eq!(many.as_slice()[1].1, 2);
    }

    #[test]
    fn list_shards_spread_distinct_command_list_pointers() {
        let mut shards = std::collections::HashSet::new();
        for i in 0..128usize {
            let ptr = list_shard(0x1000_0000 + i * 0x180) as *const _ as usize;
            shards.insert(ptr);
        }
        assert!(shards.len() >= LIST_SHARDS / 2, "expected broad shard spread, got {} of {LIST_SHARDS}", shards.len());
    }
}
