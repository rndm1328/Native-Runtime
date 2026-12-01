//! Off by default (`VICTORY_MEM_RING=1`) and to be deleted: with the graphics heap on the card
//! (`resources::graphics_heap_mapped`) nothing is copied per submission. It goes once a card
//! run passes without it (audit C-2, with lane C).
//!
//! The per-submission ring for the graphics heap (PLAN section 5). The game hands out chunks of
//! the heap's tables-and-constants part from its own allocator (no interface call: a patch at
//! its refill function calls `chunk_handed`). Each chunk gets its place in processor-writable
//! card memory at once, so `gfx` can bind the place's GPU address while the game records
//! (`ring_address`). At each queue execute `ring_flush` copies every chunk handed out since the
//! last flush, now complete, into its place, and the blocks it wrote belong to that queue's
//! fence value. A block is written again only when every fence value that used it has passed,
//! and a new block is made when none is free (counted). Agreed with lane C.
//!
//! The ring carries only chunks (exe: X-304). The descriptor-slot parts the processor writes
//! directly (free list, raw views, table fills) are not fed through it: they are read where the
//! game writes them, through `mem::home`, so every such write is seen without a copy.

use std::collections::BTreeMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;

/// A block's size; a chunk larger than this gets a block of its own size.
const BLOCK: usize = 64 << 20;
/// Constant-buffer placement: every chunk starts on the 256-byte line.
const ALIGN: usize = 256;

struct Block {
    /// The buffer over the block (keeps its heap alive).
    res: ID3D12Resource,
    cpu: usize,
    gpu: u64,
    len: usize,
    used: usize,
    /// Chunks with a place here not yet flushed.
    unflushed: usize,
    /// The submissions that read it: (fence, value).
    owners: Vec<(ID3D12Fence, u64)>,
}

impl Block {
    fn free(&mut self) -> bool {
        self.owners.retain(|(f, v)| unsafe { f.GetCompletedValue() } < *v);
        self.unflushed == 0 && self.owners.is_empty()
    }
}

struct Chunk {
    len: usize,
    block: usize,
    off: usize,
    flushed: bool,
}

struct Ring {
    blocks: Vec<Block>,
    cur: Option<usize>,
    /// The latest chunk handed out at each game address.
    chunks: BTreeMap<usize, Chunk>,
    /// Handed out since the last flush.
    pending: Vec<usize>,
}
unsafe impl Send for Ring {}

static RING: Mutex<Ring> = Mutex::new(Ring { blocks: Vec::new(), cur: None, chunks: BTreeMap::new(), pending: Vec::new() });

/// Bytes of the ring's blocks (GPU upload heaps).
pub(crate) fn block_bytes() -> usize {
    RING.lock().unwrap().blocks.iter().map(|b| b.len).sum()
}

/// The blocks' processor addresses and lengths.
pub(crate) fn block_ranges() -> Vec<(usize, usize)> {
    RING.lock().unwrap().blocks.iter().map(|b| (b.cpu, b.len)).collect()
}
static HANDED: host::Counter = host::Counter::new("mem: graphics heap chunks handed out");
static COPIED: host::Counter = host::Counter::new("mem: ring bytes copied at submissions");
static BLOCKS: host::Counter = host::Counter::new("mem: ring blocks made (growth)");
static NO_DEVICE: host::Counter = host::Counter::new("mem: graphics heap chunks handed out before the device");
static LATE_BINDS: host::Counter = host::Counter::new("mem: ring addresses asked for a chunk already flushed (its later writes are not on the card)");

/// A place for `len` bytes, in a block no submission still reads.
/// Returns `(block_idx, offset, newly_allocated_block: Option<(cpu, size, on_card)>)`.
fn place(r: &mut Ring, len: usize) -> Option<(usize, usize, Option<(usize, usize, bool)>)> {
    if let Some(i) = r.cur {
        let b = &r.blocks[i];
        if b.used.next_multiple_of(ALIGN) + len <= b.len {
            return Some((i, b.used.next_multiple_of(ALIGN), None));
        }
    }
    let mut new_block = None;
    let i = match (0..r.blocks.len()).find(|&i| Some(i) != r.cur && r.blocks[i].len >= len && r.blocks[i].free()) {
        Some(i) => i,
        None => {
            let Some(dev) = crate::card::device0() else {
                NO_DEVICE.hit();
                return None;
            };
            let size = len.max(BLOCK).next_multiple_of(crate::PAGE);
            let ty = crate::card::upload_heap_type(&dev);
            let (_, res, cpu, _) = match crate::card::make_heap(&dev, ty, size, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS) {
                Ok(h) => h,
                Err(e) => {
                    host::log!("mem: ring block of {} MiB refused: {e}", size >> 20);
                    return None;
                }
            };
            BLOCKS.hit();
            crate::GROWTH.hit();
            let gpu = unsafe { res.GetGPUVirtualAddress() };
            let on_card = ty == D3D12_HEAP_TYPE_GPU_UPLOAD;
            new_block = Some((cpu, size, on_card));
            r.blocks.push(Block { res, cpu, gpu, len: size, used: 0, unflushed: 0, owners: Vec::new() });
            r.blocks.len() - 1
        }
    };
    r.blocks[i].used = 0;
    r.cur = Some(i);
    Some((i, 0, new_block))
}

/// The game handed out a chunk of `len` bytes at `va` (from the patch at its refill function).
pub fn chunk_handed(va: usize, len: usize) {
    HANDED.hit();
    let new_block = {
        let mut r = RING.lock().unwrap();
        let Some((block, off, new_block)) = place(&mut r, len) else { return };
        let b = &mut r.blocks[block];
        b.used = off + len;
        b.unflushed += 1;
        if let Some(old) = r.chunks.insert(va, Chunk { len, block, off, flushed: false }) {
            if !old.flushed {
                r.blocks[old.block].unflushed -= 1;
            }
        }
        r.pending.push(va);
        new_block
    };
    if let Some((cpu, size, on_card)) = new_block {
        if on_card {
            crate::card::write_combined_range(cpu, size);
        }
        crate::ownership::note_ring_block(cpu, size, on_card);
    }
}

/// After each call of the game's chunk pool pop (two call-hook sites in `sites\mem.patches.txt`,
/// exe: X-248): the pop returned a chunk record or 0; the chunk is at record + 0x10 and is
/// [the chunk size word] bytes long (exe: X-249, X-250).
pub(crate) unsafe extern "system" fn chunk_popped(record: usize, _rcx: usize, _rdx: usize, _r8: usize, _r9: usize) {
    // Off unless asked (VICTORY_MEM_RING=1): the graphics heap is one in-place home at the game's
    // offsets (exe: X-416), which the card reads directly; the ring's places would be other addresses.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if record == 0 || !*ON.get_or_init(|| std::env::var("VICTORY_MEM_RING").as_deref() == Ok("1")) {
        return;
    }
    static SIZE_AT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let Some(at) = *SIZE_AT.get_or_init(|| crate::budget::site("chunk_size_word")) else {
        host::stub!("mem: no chunk_size_word in sites mem.sites.txt (chunks not placed in the ring)");
        return;
    };
    let len = unsafe { *(at as *const u32) } as usize;
    chunk_handed(record + 0x10, len);
}

/// The place of game address `va` of a handed-out chunk: the block's buffer, the offset in it, the
/// GPU address, and the bytes to the chunk's end (for raw buffer views, which take a resource).
pub fn ring_home(va: usize) -> Option<crate::GpuHome> {
    let r = RING.lock().unwrap();
    let (&base, c) = r.chunks.range(..=va).next_back().filter(|(&b, c)| va < b + c.len)?;
    if c.flushed {
        LATE_BINDS.hit();
    }
    let b = &r.blocks[c.block];
    let offset = (c.off + va - base) as u64;
    Some(crate::GpuHome { resource: b.res.clone(), offset, gpu: b.gpu + offset, contiguous: (base + c.len - va) as u64, pc: 0, used_marked_bytes: 0 })
}

/// The GPU address the card reads game address `va` of a handed-out chunk at.
pub fn ring_address(va: usize) -> Option<u64> {
    ring_home(va).map(|h| h.gpu)
}

/// Before a queue executes the game's lists: copy every chunk handed out since the last flush
/// into its place; the blocks written belong to `value` of `fence` (signalled after the lists).
pub fn ring_flush(fence: &ID3D12Fence, value: u64) {
    let mut r = RING.lock().unwrap();
    let r = &mut *r;
    let mut owned = Vec::new();
    for va in std::mem::take(&mut r.pending) {
        let Some(c) = r.chunks.get_mut(&va) else { continue };
        if c.flushed {
            continue;
        }
        let b = &mut r.blocks[c.block];
        unsafe { std::ptr::copy_nonoverlapping(va as *const u8, (b.cpu + c.off) as *mut u8, c.len) };
        COPIED.add(c.len as u64);
        c.flushed = true;
        b.unflushed -= 1;
        owned.push(c.block);
    }
    owned.sort_unstable();
    owned.dedup();
    for i in owned {
        r.blocks[i].owners.push((fence.clone(), value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One process-wide ring, so one test: a place at hand-out, the copy at the flush, a block
    /// reused only after its fence passes, growth while it has not.
    #[test]
    fn chunks_reach_the_card_at_the_flush_and_blocks_wait_for_their_fence() {
    let _serial = crate::serial();
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        crate::attach_device(&dev);
        let fence: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut heap = vec![0u8; 48 << 20];
        let va = heap.as_mut_ptr() as usize;
        chunk_handed(va, 4096);
        let h = ring_home(va + 16).unwrap();
        assert_eq!((h.offset % ALIGN as u64, h.contiguous), (16, 4096 - 16));
        assert_eq!(unsafe { h.resource.GetGPUVirtualAddress() } + h.offset, h.gpu);
        let g = h.gpu;
        heap[16] = 0x42; // written after the hand-out, before the flush
        ring_flush(&fence, 1);
        let cpu = {
            let r = RING.lock().unwrap();
            let c = &r.chunks[&va];
            assert_eq!(r.blocks[c.block].gpu + c.off as u64 + 16, g);
            r.blocks[c.block].cpu + c.off
        };
        assert_eq!(unsafe { *((cpu + 16) as *const u8) }, 0x42);
        assert_eq!(LATE_BINDS.get(), 0);
        ring_address(va);
        assert_eq!(LATE_BINDS.get(), 1, "a bind after the flush is counted");
        // A 40 MiB chunk fits the first block; the second does not, and that block is still read.
        let made = BLOCKS.get();
        chunk_handed(va + 8192, 40 << 20);
        chunk_handed(va + 8192, 40 << 20);
        assert_eq!(BLOCKS.get(), made + 1, "block 1 is still read by fence value 1");
        ring_flush(&fence, 2);
        unsafe { fence.Signal(2) }.unwrap();
        chunk_handed(va, 40 << 20);
        assert_eq!(BLOCKS.get(), made + 1, "fence passed: a block comes back");
    }
}
