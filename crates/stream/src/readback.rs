//! Read-backs: a texture the card writes (a target, depth or unordered flag) that the processor
//! maps (gfx's resource slot 8): its card bytes are copied into a readback buffer on the game's
//! direct queue, then written into the game's memory in the console layout, where the game
//! reads them (the map answers the texture's game address). A PC game's texture read-back:
//! one copy list, one fence, the conversion on the processor (layout::rows_to_console).

use std::sync::Mutex;
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

use crate::layout;

static READ_BACKS: host::Counter = host::Counter::new("stream: read-backs of textures the card writes, into the game's memory in the console layout");
static FAILED: host::Counter = host::Counter::new("stream: read-backs that failed (the game reads its memory's old bytes)");
static CARD_US: host::Counter = host::Counter::new("stream: read-back microseconds waiting on the card (copy recorded to bytes in the readback buffer)");
static NO_WRITER: host::Counter = host::Counter::new("stream: read-backs of textures no submission gfx saw wrote or moved (copied as the card has them, nothing waited for)");
static CONVERT_US: host::Counter = host::Counter::new("stream: read-back microseconds converting into the console layout");

/// One copy list, its fence and the readback buffer (grown to the largest texture read).
struct Kit {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList7,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
    buf: Option<(ID3D12Resource, u64)>,
    /// The upload buffer of write-backs (grown to the largest).
    up: Option<(ID3D12Resource, u64)>,
}
// The event handle is only used under KIT's lock.
unsafe impl Send for Kit {}

impl Drop for Kit {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.event) };
    }
}

static KIT: Mutex<Option<Kit>> = Mutex::new(None);
/// Kits of write-backs: one is free when the card is past its last copy (its upload buffer and
/// allocator are then its own again).
static WRITE_KITS: Mutex<Vec<Kit>> = Mutex::new(Vec::new());
/// Textures mapped by a lock that may write (mode not 1): written back at their unmap.
static WRITING: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static WRITE_BACKS: host::Counter = host::Counter::new("stream: write-backs of card-written textures the processor wrote through a map (console bytes onto the card at the unmap)");
static RACED: host::Counter = host::Counter::new("stream: read-backs whose texture a submission wrote or moved between gfx's read of its layout and the copy's order lock (its before may be stale)");
static UNKNOWN_LAYOUT: host::Counter = host::Counter::new("stream: read-backs and write-backs refused because gfx did not know the texture's layout");
static WRITE_LOCKS: host::Counter = host::Counter::new("stream: write locks of textures the card writes (mode 2): nothing read back, no wait on the card");
static WRITE_FAILED: host::Counter = host::Counter::new("stream: write-backs that failed (the card keeps its bytes)");

// --- The copy-back's counts, its switch and its detector ---------------------------------------
// The copy-back: a lock that may read gets the card's bytes copied into the game's memory first
// (and waits for the card to have them), and a lock that may write has the game's bytes copied
// onto the card at the unmap. Whether the game reads what was copied back is not known from the
// lock alone; the detector asks Windows.

static BYTES: host::Counter = host::Counter::new("stream: read-back bytes copied into the game's memory");
static WRITE_US: host::Counter = host::Counter::new("stream: write-back microseconds (console bytes onto the card at the unmap, waited for)");
static WRITE_BYTES: host::Counter = host::Counter::new("stream: write-back bytes copied onto the card");
static MODES: [host::Counter; 4] = [
    host::Counter::new("stream: locks of textures the card writes whose mode's low byte is 0"),
    host::Counter::new("stream: locks of textures the card writes whose mode's low byte is 1 (a read lock)"),
    host::Counter::new("stream: locks of textures the card writes whose mode's low byte is 2 (a write lock)"),
    host::Counter::new("stream: locks of textures the card writes whose mode's low byte is 3 or more"),
];
static MODE_ABOVE: host::Counter = host::Counter::new("stream: locks of textures the card writes whose mode word has bits above its low byte");
static READ_LOCK_WRITTEN: host::Counter = host::Counter::new("stream: write-backs after a lock whose mode's low byte is 1 (a read lock by that byte, written back because the whole word is not 1)");
static SKIPPED: host::Counter = host::Counter::new("stream: read locks answered with no copy-back (VICTORY_READ_BACK=0: the game's memory as it was, no wait on the card, nothing written back)");
static SKIPPED_BYTES: host::Counter = host::Counter::new("stream: bytes not copied back (VICTORY_READ_BACK=0)");
/// Addresses whose pending write-back follows a lock with mode byte 1.
static READ_LOCKED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The copy-back is made unless `VICTORY_READ_BACK=0`. Off, a read lock (mode byte 1) of a
/// texture the card writes reads the game's memory as it is: right only for memory the game
/// does not read, which the detector shows.
fn read_back_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_READ_BACK").as_deref() != Ok("0"))
}

/// `VICTORY_READ_BACK_DETECT=1`: the detector below. Off by default.
fn detect_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_READ_BACK_DETECT").as_deref() == Ok("1"))
}

/// What a lock of a texture the card writes does.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Lock {
    /// A write lock: nothing read back; the game's bytes go onto the card at the unmap.
    Write,
    /// A read lock with the copy-back switched off: nothing read back, nothing written back.
    Skip,
    /// The card's bytes are read back; `writes`: the game's go onto the card at the unmap.
    Read { writes: bool },
}

/// The lock for the game's `mode` word. The rule in force is by the whole word (2 a write lock,
/// 1 a read lock, anything else read back and written back); the skip takes a read lock by the
/// word's low byte, which is what the words seen in runs carry (bits above it vary lock to lock).
fn lock_for(mode: u32, read_back: bool) -> Lock {
    if mode == 2 {
        Lock::Write
    } else if !read_back && mode & 0xff == 1 {
        Lock::Skip
    } else {
        Lock::Read { writes: mode != 1 }
    }
}

// The detector. Windows says for any page whether it is in the process's working set. After the
// runtime's own copy into a locked texture's memory its pages are taken out of the working set
// (no protection changes, no byte moves); a page that is in again at the unmap was touched by
// something between the two, and the runtime touches that memory at neither end of that time:
// its copy comes before the drop and its write-back's read after the question. The pages are
// dropped again after the write-back and asked about at the texture's next lock, for touches
// while it is not locked. A touch is a read or a write: the bytes are compared with those the
// lock began with to tell a lock that changed them from one that only read (or did neither).
static CHECKED: host::Counter = host::Counter::new("stream: detector: locks of card-written textures checked at their unmap (VICTORY_READ_BACK_DETECT=1)");
static TOUCHED: host::Counter = host::Counter::new("stream: detector: locks during which a page of the texture's memory came back into the working set (touched by the game)");
static TOUCHED_PAGES: host::Counter = host::Counter::new("stream: detector: pages that came back during a lock");
static CHANGED: host::Counter = host::Counter::new("stream: detector: locks that ended with the texture's bytes changed (the game wrote)");
static READ_ONLY: host::Counter = host::Counter::new("stream: detector: locks whose pages came back with the bytes unchanged (the game read, or wrote what was there)");
static UNTOUCHED: host::Counter = host::Counter::new("stream: detector: locks during which no page came back (the game did not touch what was copied back)");
static BETWEEN: host::Counter = host::Counter::new("stream: detector: textures whose pages came back between an unmap and the next lock (touched while not locked)");
static NOT_COMPARED: host::Counter = host::Counter::new("stream: detector: locks of textures over 1 MiB (pages asked about, bytes not compared)");

/// Of the 4 KiB pages of `[va, va + len)`: (how many there are, how many are in the working set).
fn pages_in(va: usize, len: usize) -> (u32, u32) {
    if len == 0 {
        return (0, 0);
    }
    let pages: Vec<usize> = ((va & !0xfff)..va + len).step_by(0x1000).collect();
    (pages.len() as u32, mem::in_working_set(&pages).iter().filter(|&&b| b).count() as u32)
}

/// A watched texture: its length, the bytes its lock began with (up to 1 MiB), and whether it
/// is locked now.
struct Watch {
    len: usize,
    began: Option<Vec<u8>>,
    locked: bool,
}
static WATCHED: Mutex<Option<std::collections::HashMap<u64, Watch>>> = Mutex::new(None);

/// Before the runtime touches the memory at a lock: were its pages touched since the last unmap.
fn detect_before_lock(at: u64) {
    let g = WATCHED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(w) = g.as_ref().and_then(|m| m.get(&at)).filter(|w| !w.locked) {
        let (pages, back) = pages_in(at as usize, w.len);
        if back != 0 && BETWEEN.hit() <= 8 {
            host::log!("stream: detector: the texture at {at:#x} ({} bytes): {back} of {pages} pages came back while it was not locked", w.len);
        }
    }
}

/// After the runtime's copy (or none) at a lock: the bytes kept, the pages dropped.
fn detect_at_lock(at: u64, len: usize) {
    if len == 0 {
        return;
    }
    // SAFETY: the texture's own memory in the game's address space, as the copy-back writes it.
    let began = (len <= 1 << 20).then(|| unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec());
    mem::drop_from_working_set(at as usize, len);
    WATCHED.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert_with(Default::default).insert(at, Watch { len, began, locked: true });
}

/// At the unmap, before the runtime reads the memory: which pages came back, and whether the
/// bytes changed. (touched, changed) for a watched lock.
fn detect_at_unmap(at: u64) -> Option<(bool, bool)> {
    let mut g = WATCHED.lock().unwrap_or_else(|p| p.into_inner());
    let w = g.as_mut()?.get_mut(&at).filter(|w| w.locked)?;
    w.locked = false;
    let (pages, back) = pages_in(at as usize, w.len);
    let n = CHECKED.hit();
    let changed = match &w.began {
        // SAFETY: as in `detect_at_lock`.
        Some(b) => (unsafe { std::slice::from_raw_parts(at as *const u8, w.len) }) != &b[..],
        None => {
            NOT_COMPARED.hit();
            false
        }
    };
    if back != 0 {
        TOUCHED.hit();
        TOUCHED_PAGES.add(back as u64);
    } else {
        UNTOUCHED.hit();
    }
    if changed {
        CHANGED.hit();
    } else if back != 0 {
        READ_ONLY.hit();
    }
    if n <= 24 {
        host::log!("stream: detector: the texture at {at:#x} ({} bytes) unmapped: {back} of {pages} pages came back during the lock, bytes {}", w.len, if changed { "changed" } else { "unchanged" });
    }
    Some((back != 0, changed))
}

/// After the runtime's write-back (its read of the memory): the pages dropped again.
fn detect_after_unmap(at: u64) {
    let g = WATCHED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(w) = g.as_ref().and_then(|m| m.get(&at)) {
        mem::drop_from_working_set(at as usize, w.len);
    }
}

/// gfx's hook: the texture at game address `at` (the real resource `res`, the game's
/// description `game`, its last layout `at_layout`) is mapped by the processor. True when its
/// console bytes are in the game's memory.
// exe: X-704 (the lock's modes), X-480; X-722 (the write lock's filler), X-723 (the lock modes)
pub fn texture_read(at: u64, res: &ID3D12Resource, game: &D3D12_RESOURCE_DESC, at_layout: u32, mode: u32) -> bool {
    MODES[(mode & 0xff).min(3) as usize].hit();
    if mode > 0xff {
        MODE_ABOVE.hit();
    }
    let lock = lock_for(mode, read_back_on());
    if detect_on() {
        detect_before_lock(at);
    }
    if lock == Lock::Skip {
        let d = desc1(game);
        let size = layout::console_size(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, console_layout(&d), d.SampleDesc.Count.max(1)).map_or(0, |s| s.0);
        skipped(at, size);
        return true;
    }
    // A lock that may write (X-704 mode 2; unknown as well): its bytes go back at the unmap.
    if mode != 1 {
        let mut w = WRITING.lock().unwrap_or_else(|p| p.into_inner());
        if !w.contains(&at) {
            w.push(at);
        }
        if mode & 0xff == 1 {
            let mut r = READ_LOCKED.lock().unwrap_or_else(|p| p.into_inner());
            if !r.contains(&at) {
                r.push(at);
            }
        }
    }
    // A write lock (mode 2) reads nothing: the game fills the subresource it locked and the
    // console's map is only its address (shared memory, no wait). The callers traced overwrite
    // every byte of what they lock (the light grid clears its whole range, then writes cells;
    // Bink writes whole planes), so the card's bytes are not wanted, and no wait on the card
    // either (lanes1: this read-back stood 168 ms, then for good, behind the direct queue's
    // work, which the game's map never waits for). Its bytes go back at the unmap.
    if mode == 2 {
        WRITE_LOCKS.hit();
        return true;
    }
    let Some(dev) = gfx::device() else {
        FAILED.hit();
        return false;
    };
    let d = desc1(game);
    let Some((size, _)) = layout::console_size(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, console_layout(&d), d.SampleDesc.Count.max(1)) else {
        FAILED.hit();
        contract!("stream: a texture's read-back succeeds", Some(format!("the texture at {at:#x}: console layout {:#x} format {} not read", d.Layout.0, d.Format.0)));
        host::log!("stream: a read-back of the texture at {at:#x} whose console layout is not read (layout {:#x} format {})", d.Layout.0, d.Format.0);
        return false;
    };
    // The game's own memory at its texture's address: the console bytes the map points at.
    let console = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, size as usize) };
    // exe: X-723, lane W round 3b (the read lock follows a render recorded and not yet submitted,
    // with no fence: the game reads what the card has finished). The copy waits for the last
    // submission that wrote or moved the texture (gfx's writers.rs), on a queue of stream's own,
    // and for nothing the game submitted after it.
    let after = gfx::last_write(res);
    if after.is_none() {
        NO_WRITER.hit();
    }
    match read_into(&dev, res, &d, at_layout, after.as_ref().map(|(f, v)| (f, *v)), console) {
        Ok((card, convert)) => {
            let n = READ_BACKS.hit();
            CARD_US.add(card);
            CONVERT_US.add(convert);
            host::frames::add_readback_wait_us(card.saturating_add(convert));
            BYTES.add(size);
            if detect_on() {
                detect_at_lock(at, size as usize);
            }
            if n <= 8 {
                host::log!("stream: read back the texture at {at:#x} ({}x{}x{} format {} layout {:#x}, {size} bytes): {card} us on the card, {convert} us converting", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Layout.0);
            }
            true
        }
        Err(e) => {
            FAILED.hit();
            contract!("stream: a texture's read-back succeeds", Some(format!("the texture at {at:#x}: {e}")));
            host::log!("stream: the read-back of the texture at {at:#x} failed: {e}");
            false
        }
    }
}

/// A read lock answered with no copy-back: counted; the detector, when on, watches the lock.
fn skipped(at: u64, size: u64) {
    SKIPPED.hit();
    SKIPPED_BYTES.add(size);
    if detect_on() {
        detect_at_lock(at, size as usize);
    }
}

/// gfx's hook at the unmap of a texture the card writes: if its map could write, the game's
/// console bytes go onto the card (the console's card reads that memory; the map read it back
/// first, so bytes the game left alone are the card's own).
pub fn texture_unmapped(at: u64, res: &ID3D12Resource, game: &D3D12_RESOURCE_DESC, at_layout: u32) {
    if detect_on() {
        detect_at_unmap(at);
    }
    write_back_at_unmap(at, res, game, at_layout);
    if detect_on() {
        detect_after_unmap(at);
    }
}

/// When `at` lies in write-combined (WC) memory (e.g. a ReBAR `GPU_UPLOAD` heap), scattered
/// uncached detile reads serialize over PCIe (~13x slower). Stream-copy `[at, at + len)` in bulk
/// using AVX2 `MOVNTDQA` (32-byte WC fill-buffer loads) into cached RAM first; returns `None` for
/// normal cached memory so callers borrow `&[u8]` directly with zero copy.
pub(crate) unsafe fn stage_wc_bytes(at: usize, len: usize) -> Option<Vec<u8>> {
    if len == 0 || !mem::write_combined(at) {
        return None;
    }
    let mut dst = vec![0u8; len];
    unsafe { copy_wc_to_cached(at as *const u8, dst.as_mut_ptr(), len) };
    Some(dst)
}

#[inline]
unsafe fn copy_wc_to_cached(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { copy_wc_avx2(src, dst, len) };
            return;
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            unsafe { copy_wc_sse41(src, dst, len) };
            return;
        }
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_wc_avx2(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};
    let mut off = 0usize;
    let align_rem = (32 - (src as usize & 31)) & 31;
    let head = align_rem.min(len);
    if head > 0 {
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        off = head;
    }
    while off + 64 <= len {
        unsafe {
            let v0 = _mm256_stream_load_si256(src.add(off) as *const __m256i);
            let v1 = _mm256_stream_load_si256(src.add(off + 32) as *const __m256i);
            _mm256_storeu_si256(dst.add(off) as *mut __m256i, v0);
            _mm256_storeu_si256(dst.add(off + 32) as *mut __m256i, v1);
        }
        off += 64;
    }
    if off + 32 <= len {
        unsafe {
            let v0 = _mm256_stream_load_si256(src.add(off) as *const __m256i);
            _mm256_storeu_si256(dst.add(off) as *mut __m256i, v0);
        }
        off += 32;
    }
    if off < len {
        unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn copy_wc_sse41(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m128i, _mm_storeu_si128, _mm_stream_load_si128};
    let mut off = 0usize;
    let align_rem = (16 - (src as usize & 15)) & 15;
    let head = align_rem.min(len);
    if head > 0 {
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
        off = head;
    }
    while off + 16 <= len {
        unsafe {
            let v = _mm_stream_load_si128(src.add(off) as *const __m128i);
            _mm_storeu_si128(dst.add(off) as *mut __m128i, v);
        }
        off += 16;
    }
    if off < len {
        unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off) };
    }
}

fn write_back_at_unmap(at: u64, res: &ID3D12Resource, game: &D3D12_RESOURCE_DESC, at_layout: u32) {
    {
        let mut w = WRITING.lock().unwrap_or_else(|p| p.into_inner());
        let Some(k) = w.iter().position(|&a| a == at) else { return };
        w.swap_remove(k);
    }
    let (Some(dev), Some(queue)) = (gfx::device(), gfx::direct_queue()) else {
        WRITE_FAILED.hit();
        return;
    };
    let d = desc1(game);
    let Some((size, _)) = layout::console_size(d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32, console_layout(&d), d.SampleDesc.Count.max(1)) else {
        WRITE_FAILED.hit();
        return;
    };
    let staged = unsafe { stage_wc_bytes(at as usize, size as usize) };
    let console = match staged.as_deref() {
        Some(buf) => buf,
        None => unsafe { std::slice::from_raw_parts(at as *const u8, size as usize) },
    };
    {
        let mut r = READ_LOCKED.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(k) = r.iter().position(|&a| a == at) {
            r.swap_remove(k);
            READ_LOCK_WRITTEN.hit();
        }
    }
    let t = Instant::now();
    let wrote = write_from(&dev, &queue, res, &d, at_layout, console);
    let wb_us = t.elapsed().as_micros() as u64;
    WRITE_US.add(wb_us);
    host::frames::add_writeback_wait_us(wb_us);
    match wrote {
        Ok(()) => {
            WRITE_BYTES.add(size);
            if WRITE_BACKS.hit() <= 8 {
                host::log!("stream: wrote the texture at {at:#x} back onto the card ({}x{}x{} format {}, {size} bytes)", d.Width, d.Height, d.DepthOrArraySize, d.Format.0);
            }
        }
        Err(e) => {
            WRITE_FAILED.hit();
            contract!("stream: a texture's write-back succeeds", Some(format!("the texture at {at:#x}: {e}")));
            host::log!("stream: the write-back of the texture at {at:#x} failed: {e}");
        }
    }
}

/// gfx hands `u32::MAX` when it does not know the texture's layout. A barrier from a guessed
/// layout (COMMON) is an error on the card (gate5v: ERROR 1334 on a volume made UNORDERED_ACCESS),
/// so the copy is refused by name instead.
fn known(at_layout: u32) -> Result<(), String> {
    if at_layout == u32::MAX {
        UNKNOWN_LAYOUT.hit();
        return Err("gfx does not know the texture's layout (not guessed as COMMON; no copy made)".into());
    }
    Ok(())
}

/// `console` (the whole texture in `game`'s console layout) converted to rows in an upload
/// buffer and copied into every subresource of `res` on `queue`, from its layout and back;
/// waited for.
fn write_from(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, game: &D3D12_RESOURCE_DESC1, at_layout: u32, console: &[u8]) -> Result<(), String> {
    known(at_layout)?;
    let e = |e: windows::core::Error| e.to_string();
    let pc = unsafe { res.GetDesc() };
    let subs = pc.MipLevels as u32 * if pc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { pc.DepthOrArraySize as u32 };
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
    let mut rows = vec![0u32; subs as usize];
    let mut total = 0u64;
    unsafe { dev.GetCopyableFootprints(&pc, 0, subs, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total)) };
    // A kit of this write's own, free once the card is past its last copy: the game's thread
    // does not wait for the card here (gate6r: it stood in this unmap behind held work, and so
    // never submitted the list whose value opens a gate). The copy is on the queue ahead of
    // whatever the game submits next, which is the order the console gives.
    let mut guard: Option<Kit> = {
        let mut free = WRITE_KITS.lock().unwrap_or_else(|p| p.into_inner());
        free.iter().position(|k| unsafe { k.fence.GetCompletedValue() } >= k.value).map(|i| free.swap_remove(i))
    };
    let kit = kit(&mut guard, dev)?;
    if kit.up.as_ref().is_none_or(|b| b.1 < total) {
        let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut b: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut b) }.map_err(e)?;
        kit.up = Some((b.unwrap(), total));
    }
    let up = kit.up.as_ref().unwrap().0.clone();
    let mut p = std::ptr::null_mut();
    unsafe { up.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)) }.map_err(e)?;
    let bytes = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, total as usize) };
    let mut ok = true;
    for (sub, fp) in fps.iter().enumerate() {
        let pitch = fp.Footprint.RowPitch as usize;
        let plane = pitch * rows[sub] as usize;
        let at = fp.Offset as usize;
        let end = (at + plane * fp.Footprint.Depth as usize).min(bytes.len());
        ok &= layout::console_to_rows(game, sub as u32, console, &mut bytes[at..end], pitch, plane);
    }
    unsafe { up.Unmap(0, None) };
    if !ok {
        return Err(format!("a subresource's console layout is not read (layout {:#x} format {})", game.Layout.0, game.Format.0));
    }
    unsafe {
        kit.alloc.Reset().map_err(e)?;
        kit.list.Reset(&kit.alloc, None).map_err(e)?;
        // Every subresource from the layout the game's submitted lists left it in (gfx's layout
        // model; `at_layout`: the one it was made in, for one gfx has not seen), and back. Off
        // (`VICTORY_LAYOUTS=0`), as before: all of it from `at_layout`.
        let (order, moved) = own_or_old(&kit.list, res, D3D12_BARRIER_LAYOUT_COPY_DEST, at_layout);
        for (sub, fp) in fps.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            kit.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        moved.back(&kit.list);
        kit.list.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(kit.list.cast().map_err(e)?)]);
        drop(order);
        kit.value += 1;
        queue.Signal(&kit.fence, kit.value).map_err(e)?;
    }
    if let Some(k) = guard.take() {
        WRITE_KITS.lock().unwrap_or_else(|p| p.into_inner()).push(k);
    }
    Ok(())
}

/// The kit, made at its first use.
fn kit<'a>(guard: &'a mut Option<Kit>, dev: &ID3D12Device) -> Result<&'a mut Kit, String> {
    let e = |e: windows::core::Error| e.to_string();
    if guard.is_none() {
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.map_err(e)?;
        let list: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None) }.map_err(e)?;
        unsafe { list.Close() }.map_err(e)?;
        // Named, so the layer's lines tell stream's copies from the game's lists.
        let _ = unsafe { list.SetName(windows::core::w!("stream read-back or write-back list")) };
        let fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(e)?;
        let event = unsafe { CreateEventW(None, false, false, None) }.map_err(e)?;
        *guard = Some(Kit { alloc, list: list.cast().map_err(e)?, fence, value: 0, event, buf: None, up: None });
    }
    Ok(guard.as_mut().unwrap())
}

fn desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: d.SampleDesc.Count.max(1), Quality: 0 },
        Layout: d.Layout,
        Flags: d.Flags,
        ..Default::default()
    }
}

/// The console layout word as layout.rs reads it (0 is 4KB_S, as at rows_to_console).
fn console_layout(d: &D3D12_RESOURCE_DESC1) -> u32 {
    if d.Layout.0 == 0 { 0x105 } else { d.Layout.0 as u32 }
}

/// Every subresource of `res` copied to the readback buffer on `queue`, waited for, and written
/// into `console` (the whole texture in the console layout of `game`). Microseconds on the card
/// and converting.
/// stream's own direct queue for read-backs (one per device; a run has one). A direct queue:
/// it names every layout the game's direct queue does.
fn read_queue(dev: &ID3D12Device) -> Result<ID3D12CommandQueue, String> {
    static Q: Mutex<Option<(usize, ID3D12CommandQueue)>> = Mutex::new(None);
    let mut g = Q.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((d, q)) = g.as_ref().filter(|(d, _)| *d == dev.as_raw() as usize) {
        let _ = d;
        return Ok(q.clone());
    }
    let q: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.map_err(|e| e.to_string())?;
    let _ = unsafe { q.SetName(windows::core::w!("stream read-back queue")) };
    *g = Some((dev.as_raw() as usize, q.clone()));
    Ok(q)
}

/// Every subresource of `res` copied to the readback buffer on stream's own queue, which first
/// waits for `after` (the texture's last writing submission: its queue's fence and value) and
/// for nothing else; the processor then waits for the copy, with no time limit: the wait is
/// bounded by that submission and the copy alone. Written into `console` (the whole texture in
/// the console layout of `game`). Microseconds on the card and converting.
fn read_into(dev: &ID3D12Device, res: &ID3D12Resource, game: &D3D12_RESOURCE_DESC1, at_layout: u32, after: Option<(&ID3D12Fence, u64)>, console: &mut [u8]) -> Result<(u64, u64), String> {
    let queue = read_queue(dev)?;
    known(at_layout)?;
    let e = |e: windows::core::Error| e.to_string();
    let t0 = Instant::now();
    let pc = unsafe { res.GetDesc() };
    let subs = pc.MipLevels as u32 * if pc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { pc.DepthOrArraySize as u32 };
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
    let mut rows = vec![0u32; subs as usize];
    let mut total = 0u64;
    unsafe { dev.GetCopyableFootprints(&pc, 0, subs, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total)) };
    let mut guard = KIT.lock().unwrap_or_else(|p| p.into_inner());
    let kit = kit(&mut guard, dev)?;
    if kit.buf.as_ref().is_none_or(|b| b.1 < total) {
        let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut b: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut b) }.map_err(e)?;
        kit.buf = Some((b.unwrap(), total));
    }
    let buf = kit.buf.as_ref().unwrap().0.clone();
    unsafe {
        kit.alloc.Reset().map_err(e)?;
        kit.list.Reset(&kit.alloc, None).map_err(e)?;
        let (order, moved) = own_or_old(&kit.list, res, D3D12_BARRIER_LAYOUT_COPY_SOURCE, at_layout);
        // Risk (lane S, round 3f): a submission moved or wrote the texture between gfx's read of
        // its layout and this lock (the layout may be stale).
        if gfx::last_write(res).map(|w| w.1) != after.map(|w| w.1) {
            RACED.hit();
        }
        for (sub, fp) in fps.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&buf), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 } };
            kit.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        moved.back(&kit.list);
        kit.list.Close().map_err(e)?;
        if let Some((f, v)) = after.filter(|(f, v)| f.GetCompletedValue() < *v) {
            queue.Wait(f, v).map_err(e)?;
        }
        queue.ExecuteCommandLists(&[Some(kit.list.cast().map_err(e)?)]);
        drop(order);
        kit.value += 1;
        queue.Signal(&kit.fence, kit.value).map_err(e)?;
        if kit.fence.GetCompletedValue() < kit.value {
            kit.fence.SetEventOnCompletion(kit.value, kit.event).map_err(e)?;
            let _wait = host::meter::waiting();
            if WaitForSingleObject(kit.event, INFINITE) != WAIT_OBJECT_0 {
                return Err("the wait for the read-back's copy failed".into());
            }
        }
    }
    let t1 = Instant::now();
    let mut p = std::ptr::null_mut();
    unsafe { buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: total as usize }), Some(&mut p)) }.map_err(e)?;
    let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, total as usize) };
    let mut ok = true;
    for (sub, fp) in fps.iter().enumerate() {
        let pitch = fp.Footprint.RowPitch as usize;
        let plane = pitch * rows[sub] as usize;
        let at = fp.Offset as usize;
        ok &= layout::rows_to_console(game, sub as u32, &bytes[at..(at + plane * fp.Footprint.Depth as usize).min(bytes.len())], pitch, plane, console);
    }
    unsafe { buf.Unmap(0, Some(&D3D12_RANGE::default())) };
    let t2 = Instant::now();
    if !ok {
        return Err(format!("a subresource's console layout is not read (layout {:#x} format {})", game.Layout.0, game.Format.0));
    }
    Ok(((t1 - t0).as_micros() as u64, (t2 - t1).as_micros() as u64))
}

/// The texture moved into `to` for a copy of stream's own: through gfx's layout model when it is
/// on, else (off) all of it from `at_layout`, the layout the lists submitted so far left it in;
/// `Back::back` returns it. Either way under the order lock gfx's submissions take, so no list
/// moving it is submitted between that layout and this copy's ExecuteCommandLists.
unsafe fn own_or_old(list: &ID3D12GraphicsCommandList7, res: &ID3D12Resource, to: D3D12_BARRIER_LAYOUT, at_layout: u32) -> (Option<std::sync::MutexGuard<'static, ()>>, Back) {
    if gfx::layouts_on() {
        let order = gfx::layout_order();
        return (Some(order), Back::Own(gfx::own_move(list, res, None, to, at_layout)));
    }
    // ponytail: gfx read `at_layout` just before this lock; a list moving the texture submitted
    // on another thread in between (the game's own lock of it in flight) is not seen. Read it
    // under the lock (a gfx lookup by real resource) if a run counts a 1334 on a read-back list.
    let order = gfx::layout_order();
    let from = D3D12_BARRIER_LAYOUT(at_layout as i32);
    if from == to {
        return (Some(order), Back::None);
    }
    unsafe { barrier(list, res, from, to) };
    (Some(order), Back::Old(res.clone(), to, from))
}

enum Back {
    Own(gfx::OwnMove),
    Old(ID3D12Resource, D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT),
    None,
}

impl Back {
    fn back(self, list: &ID3D12GraphicsCommandList7) {
        match self {
            Back::Own(m) => m.back(list),
            Back::Old(res, from, to) => unsafe { barrier(list, &res, from, to) },
            Back::None => {}
        }
    }
}

/// The texture moved between `from` and `to` (all of it), the copy's sync and access on the
/// copy side.
unsafe fn barrier(list: &ID3D12GraphicsCommandList7, res: &ID3D12Resource, from: D3D12_BARRIER_LAYOUT, to: D3D12_BARRIER_LAYOUT) {
    let sync = |l: D3D12_BARRIER_LAYOUT| if l == D3D12_BARRIER_LAYOUT_COPY_SOURCE || l == D3D12_BARRIER_LAYOUT_COPY_DEST { D3D12_BARRIER_SYNC_COPY } else { D3D12_BARRIER_SYNC_ALL };
    let access = |l: D3D12_BARRIER_LAYOUT| match l {
        D3D12_BARRIER_LAYOUT_COPY_SOURCE => D3D12_BARRIER_ACCESS_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_COPY_DEST => D3D12_BARRIER_ACCESS_COPY_DEST,
        _ => D3D12_BARRIER_ACCESS_COMMON,
    };
    let b = [D3D12_TEXTURE_BARRIER {
        SyncBefore: sync(from),
        SyncAfter: sync(to),
        AccessBefore: access(from),
        AccessAfter: access(to),
        LayoutBefore: from,
        LayoutAfter: to,
        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
    }];
    let g = [D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }];
    unsafe { list.Barrier(&g) };
    drop(b.into_iter().map(|b| std::mem::ManuallyDrop::into_inner(b.pResource)).collect::<Vec<_>>());
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    /// lanes1's door: the light grid's write lock (mode 2) of a texture the card writes gets its
    /// address at once, with the game's memory as it was: nothing read back, nothing waited for
    /// (no queue is asked; in this test there is none, which a read-back would fail on), and its
    /// bytes marked to go back at the unmap.
    #[test]
    fn a_write_lock_reads_nothing_back_and_waits_for_nothing() {
        let dev: ID3D12Device = crate::testdev::warp();
        let pc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, Width: 32, Height: 32, DepthOrArraySize: 36, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &pc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let game = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT(0x100), ..pc };
        let mem: &'static mut [u8] = Box::leak(vec![0x5au8; 294_912].into_boxed_slice());
        let at = mem.as_ptr() as u64;
        let (reads, failed, locks) = (READ_BACKS.get(), FAILED.get(), WRITE_LOCKS.get());
        assert!(texture_read(at, &tex, &game, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, 2), "a write lock answers at once");
        assert!(mem.iter().all(|&b| b == 0x5a), "the game's memory as it was");
        assert_eq!((READ_BACKS.get(), FAILED.get(), WRITE_LOCKS.get()), (reads, failed, locks + 1), "nothing read back, nothing failed");
        let mut w = WRITING.lock().unwrap();
        let k = w.iter().position(|&a| a == at).expect("its bytes go back at the unmap");
        w.swap_remove(k);
        let e = crate::testdev::errors(&dev);
        assert!(e.is_empty(), "the debug layer: {e:#?}");
    }

    /// The lock for each mode word, with the copy-back on and off: off, only a read lock (by the
    /// word's low byte) skips; a write lock and an unknown mode are as before.
    #[test]
    fn the_copy_back_switch_skips_read_locks_only() {
        assert_eq!(lock_for(2, true), Lock::Write);
        assert_eq!(lock_for(2, false), Lock::Write);
        assert_eq!(lock_for(1, true), Lock::Read { writes: false });
        assert_eq!(lock_for(0x7700_5501, true), Lock::Read { writes: true }, "on: by the whole word, as before");
        assert_eq!(lock_for(1, false), Lock::Skip);
        assert_eq!(lock_for(0x7700_5501, false), Lock::Skip, "off: a read lock by its low byte");
        assert_eq!(lock_for(0, false), Lock::Read { writes: true }, "an unknown mode is still read back and written back");
        assert_eq!(lock_for(3, false), Lock::Read { writes: true });
        assert_eq!(lock_for(0x102, false), Lock::Read { writes: true }, "a write by its low byte is not skipped");
    }

    /// The detector on memory of the test's own: after the lock's drop no page is in the working
    /// set; a lock nothing touched is counted untouched; a read brings a page back with the bytes
    /// unchanged; a write changes them; a touch after the unmap shows at the next lock.
    #[test]
    fn the_detector_tells_touched_locks_from_untouched_ones() {
        use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        let base = unsafe { VirtualAlloc(None, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 0x10000) }.fill(0x11);
        let (at, len) = (base as u64, 256usize);
        // Untouched.
        detect_at_lock(at, len);
        assert_eq!(pages_in(base, len), (1, 0), "the lock's page is out of the working set");
        assert_eq!(detect_at_unmap(at), Some((false, false)));
        assert_eq!(detect_at_unmap(at), None, "an unmap with no lock before it is not a check");
        // Read by the game.
        detect_at_lock(at, len);
        assert_eq!(unsafe { std::ptr::read_volatile((base + 17) as *const u8) }, 0x11);
        assert_eq!(detect_at_unmap(at), Some((true, false)));
        // Written by the game.
        detect_at_lock(at, len);
        unsafe { std::ptr::write_volatile((base + 17) as *mut u8, 0x22) };
        assert_eq!(detect_at_unmap(at), Some((true, true)));
        // Touched while not locked: seen at the next lock, before the runtime's own touch.
        detect_after_unmap(at);
        assert_eq!(pages_in(base, len), (1, 0));
        let between = BETWEEN.get();
        detect_before_lock(at);
        assert_eq!(BETWEEN.get(), between, "not touched: not counted");
        assert_eq!(unsafe { std::ptr::read_volatile((base + 200) as *const u8) }, 0x11);
        detect_before_lock(at);
        assert_eq!(BETWEEN.get(), between + 1);
        // An address never locked is not watched.
        assert_eq!(detect_at_unmap(at + 0x8000), None);
    }

    /// A read lock with the copy-back off, through `texture_read`'s own skip (no device is asked
    /// for: a read-back would fail in this test): nothing is marked to go back at the unmap.
    #[test]
    fn a_skipped_read_lock_marks_nothing_to_go_back() {
        let mem: &'static mut [u8] = Box::leak(vec![0x3cu8; 4096].into_boxed_slice());
        let at = mem.as_ptr() as u64;
        let before = (SKIPPED.get(), SKIPPED_BYTES.get());
        skipped(at, 256);
        assert_eq!((SKIPPED.get(), SKIPPED_BYTES.get()), (before.0 + 1, before.1 + 256));
        assert!(mem.iter().all(|&b| b == 0x3c), "the game's memory as it was");
        assert!(!WRITING.lock().unwrap().contains(&at) && !READ_LOCKED.lock().unwrap().contains(&at), "nothing goes back at the unmap");
    }

    #[test]
    fn an_unknown_layout_is_refused_by_name() {
        let r = known(u32::MAX).unwrap_err();
        assert!(r.contains("does not know the texture's layout") && r.contains("not guessed as COMMON"), "{r}");
        assert!(known(D3D12_BARRIER_LAYOUT_COMMON.0 as u32).is_ok());
    }

    /// lanes1's door, by class: a read lock of a texture the card writes, while the game's direct
    /// queue holds later work that has not finished (a list behind a wait no one has signalled
    /// yet): the read waits for the texture's writer only, on stream's own queue, and returns its
    /// bytes while the later work is still unfinished. Under the debug layer.
    #[test]
    fn a_read_lock_waits_for_its_writer_not_for_later_work() {
        let dev: ID3D12Device = crate::testdev::warp();
        let game: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        let (wf, hold): (ID3D12Fence, ID3D12Fence) = unsafe { (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap()) };
        // A failing check lets the held work go before the queue is released: it fails, not hangs
        // in the queue's release behind a wait nothing signals (lane S, r3j).
        struct Lift<'a>(&'a ID3D12Fence);
        impl Drop for Lift<'_> {
            fn drop(&mut self) {
                let _ = unsafe { self.0.Signal(1) };
            }
        }
        let _lift = Lift(&hold);
        // 32x32 R32_UINT with the unordered flag, written by a copy on the game's queue (value 1).
        let pc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 32, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
        let gdesc = D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT(0x100), ..desc1(&pc) };
        let dev10: ID3D12Device10 = dev.cast().unwrap();
        let mut tex: Option<ID3D12Resource> = None;
        unsafe { dev10.CreateCommittedResource3(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..desc1(&pc) }, D3D12_BARRIER_LAYOUT_COPY_DEST, None, None, None, &mut tex) }.unwrap();
        let tex = tex.unwrap();
        let (mut fp, mut total, mut nrows) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0u64, 0u32);
        unsafe { dev.GetCopyableFootprints(&pc, 0, 1, 0, Some(&mut fp), Some(&mut nrows), None, Some(&mut total)) };
        let ud = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut up: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &ud, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
        let up = up.unwrap();
        let src: Vec<u8> = (0..total as usize).map(|i| (i * 7 + 3) as u8).collect();
        let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let later_alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        unsafe {
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(src.as_ptr(), p as *mut u8, src.len());
            up.Unmap(0, None);
            let list: ID3D12GraphicsCommandList7 = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap().cast().unwrap();
            let d = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&tex), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            list.CopyTextureRegion(&d, 0, 0, 0, &s, None);
            barrier(&list, &tex, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
            list.Close().unwrap();
            game.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            game.Signal(&wf, 1).unwrap();
            // Later work on the game's queue, unfinished: behind a wait for `hold`.
            game.Wait(&hold, 1).unwrap();
            let later: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &later_alloc, None).unwrap();
            later.Close().unwrap();
            game.ExecuteCommandLists(&[Some(later.cast().unwrap())]);
            game.Signal(&wf, 2).unwrap();
        }
        let (size, _) = layout::console_size(3, 32, 32, 1, 1, DXGI_FORMAT_R32_UINT.0 as u32, 0x100, 1).unwrap();
        let mut want = vec![0u8; size as usize];
        let plane = fp.Footprint.RowPitch as usize * nrows as usize;
        assert!(layout::rows_to_console(&gdesc, 0, &src[..plane.min(src.len())], fp.Footprint.RowPitch as usize, plane, &mut want));
        let mut got = vec![0u8; size as usize];
        let t = Instant::now();
        read_into(&dev, &tex, &gdesc, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, Some((&wf, 1)), &mut got).unwrap();
        assert!(got == want, "the writer's bytes");
        assert!(unsafe { wf.GetCompletedValue() } < 2, "returned while the later work is unfinished ({} ms)", t.elapsed().as_millis());
        // The later work goes; nothing is left on the card when the test ends.
        unsafe { hold.Signal(1) }.unwrap();
        let t = Instant::now();
        while unsafe { wf.GetCompletedValue() } < 2 {
            assert!(t.elapsed().as_secs() < 20);
            std::thread::yield_now();
        }
        let e = crate::testdev::errors(&dev);
        assert!(e.is_empty(), "the debug layer: {e:#?}");
    }

    /// On WARP (no card, no game): an unordered-access texture with mips, filled from known rows,
    /// read back through `read_into` from the unordered layout, gives the console bytes
    /// layout::rows_to_console makes from the same rows; and the time of a 294,912-byte one.
    #[test]
    fn read_back_gives_the_console_bytes() {
        let dev: ID3D12Device = crate::testdev::warp();
        assert!(crate::testdev::layer_on(&dev), "the debug layer is on (VICTORY_DEBUG_LAYER=0 turns it off)");
        let queue: ID3D12CommandQueue = unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
        // The writers' fence on the game's queue (a read waits for its writer's value only).
        let wf: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut wv = 0u64;
        // 384x192 RGBA8 is 294,912 bytes at level 0 (the gate5f texture's read range).
        // The volume is gate5m's: 32x32x36 R32_UINT, rows of 128 bytes at a 256-byte pitch (the
        // footprints' total leaves the last row's padding out).
        for (w, h, depth, mips, fmt, mode) in [(384u64, 192u32, 1u16, 1u16, DXGI_FORMAT_R8G8B8A8_UNORM, 5u32), (256, 128, 1, 4, DXGI_FORMAT_R16G16B16A16_FLOAT, 5), (384, 192, 1, 1, DXGI_FORMAT_R32_FLOAT, 0), (32, 32, 36, 1, DXGI_FORMAT_R32_UINT, 0)] {
            let dim = if depth > 1 { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D };
            let pc = D3D12_RESOURCE_DESC { Dimension: dim, Width: w, Height: h, DepthOrArraySize: depth, MipLevels: mips, Format: fmt, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
            let game = D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT(0x100 | mode as i32), ..desc1(&pc) };
            let dev10: ID3D12Device10 = dev.cast().unwrap();
            let mut tex: Option<ID3D12Resource> = None;
            let pd = D3D12_RESOURCE_DESC1 { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..desc1(&pc) };
            unsafe { dev10.CreateCommittedResource3(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &pd, D3D12_BARRIER_LAYOUT_COPY_DEST, None, None, None, &mut tex) }.unwrap();
            let tex = tex.unwrap();
            // Known rows per subresource, uploaded, then the texture left in the unordered layout.
            let subs = mips as u32;
            let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
            let mut nrows = vec![0u32; subs as usize];
            let mut total = 0u64;
            unsafe { dev.GetCopyableFootprints(&pc, 0, subs, 0, Some(fps.as_mut_ptr()), Some(nrows.as_mut_ptr()), None, Some(&mut total)) };
            let ud = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut up: Option<ID3D12Resource> = None;
            unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &ud, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up) }.unwrap();
            let up = up.unwrap();
            let src: Vec<u8> = (0..total as usize).map(|i| ((i * 131) ^ (i >> 7)) as u8).collect();
            // Kept until the read-back below has waited past its list (debug layer, error 552).
            let alloc: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
            unsafe {
                let mut p = std::ptr::null_mut();
                up.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::copy_nonoverlapping(src.as_ptr(), p as *mut u8, src.len());
                up.Unmap(0, None);
                let list: ID3D12GraphicsCommandList7 = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap().cast().unwrap();
                for (sub, fp) in fps.iter().enumerate() {
                    let d = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&tex), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub as u32 } };
                    let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&up), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
                    list.CopyTextureRegion(&d, 0, 0, 0, &s, None);
                }
                let b = [D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COPY,
                    SyncAfter: D3D12_BARRIER_SYNC_ALL,
                    AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                    LayoutBefore: D3D12_BARRIER_LAYOUT_COPY_DEST,
                    LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
                    Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
                }];
                list.Barrier(&[D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: b.as_ptr() } }]);
                drop(b.into_iter().map(|b| std::mem::ManuallyDrop::into_inner(b.pResource)).collect::<Vec<_>>());
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                wv += 1;
                queue.Signal(&wf, wv).unwrap();
            }
            let (size, _) = layout::console_size(dim.0, w, h, depth, mips, fmt.0 as u32, 0x100 | mode, 1).unwrap();
            let mut want = vec![0u8; size as usize];
            for (sub, fp) in fps.iter().enumerate() {
                let pitch = fp.Footprint.RowPitch as usize;
                let plane = pitch * nrows[sub] as usize;
                let end = (fp.Offset as usize + plane * fp.Footprint.Depth as usize).min(src.len());
                assert!(layout::rows_to_console(&game, sub as u32, &src[fp.Offset as usize..end], pitch, plane, &mut want));
            }
            let mut got = vec![0u8; size as usize];
            let (card, convert) = read_into(&dev, &tex, &game, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, Some((&wf, wv)), &mut got).unwrap();
            assert!(got == want, "{w}x{h} format {} mode {mode}: the read-back's console bytes differ", fmt.0);
            // Again: the kit (list, fence, buffer) is made once; this is the per-read cost.
            let (card2, convert2) = read_into(&dev, &tex, &game, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, Some((&wf, wv)), &mut got).unwrap();
            assert!(got == want);
            eprintln!("read-back {w}x{h}x{depth} format {} mode {mode} levels {mips}, {size} bytes: first {card} us card + {convert} us convert; again {card2} us card + {convert2} us convert (WARP)", fmt.0);
            // A write through the map: other console bytes back onto the card (from the
            // unordered layout and back), read back as written.
            let mut other = vec![0u8; size as usize];
            for (sub, fp) in fps.iter().enumerate() {
                let pitch = fp.Footprint.RowPitch as usize;
                let plane = pitch * nrows[sub] as usize;
                let rows: Vec<u8> = (0..plane * fp.Footprint.Depth as usize).map(|i| (i * 37 + 5) as u8).collect();
                assert!(layout::rows_to_console(&game, sub as u32, &rows, pitch, plane, &mut other));
            }
            write_from(&dev, &queue, &tex, &game, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, &other).unwrap();
            wv += 1;
            unsafe { queue.Signal(&wf, wv) }.unwrap();
            let mut back = vec![0u8; size as usize];
            read_into(&dev, &tex, &game, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32, Some((&wf, wv)), &mut back).unwrap();
            assert!(back == other, "{w}x{h}x{depth}: the written bytes came back");
            let e = crate::testdev::errors(&dev);
            assert!(e.is_empty(), "{w}x{h}x{depth}: the debug layer: {e:#?}");
        }
    }

    #[test]
    fn copy_wc_to_cached_handles_all_alignments_and_lengths() {
        let backing: Vec<u8> = (0..4200usize).map(|i| (i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) as u8).collect();
        for start in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63] {
            for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 255, 256, 257, 4097] {
                let src = &backing[start..start + len];
                let mut dst = vec![0u8; len];
                unsafe { copy_wc_to_cached(src.as_ptr(), dst.as_mut_ptr(), len) };
                assert_eq!(dst, src, "mismatch for start={start} len={len}");
            }
        }
    }
}
