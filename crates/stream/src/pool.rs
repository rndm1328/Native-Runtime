//! The streaming pool's bookkeeping (plan section 5): which page backs each 64 KiB tile of
//! the two windows and in which views, system pages and graphics pages counted apart, and the
//! bytes of each described range sent to the card once, at the later of arrival and
//! description. Arrival is kept per 4 KiB block (the chunk table's unit, X-342), so a range is
//! complete only when its own blocks have arrived, not a neighbour's on the same tile. `mem` answers the map calls and tells us of them; the card is behind `Card`.

use std::collections::HashMap;

pub const TILE: u64 = 64 << 10;
pub const BLOCK: u64 = 4 << 10;
const NONE: u32 = u32::MAX;

/// The card side: `gfx` answers it once its device is there.
pub trait Card {
    /// Whether this implementation reads the CPU byte slice passed to `send`.
    /// Production (`D3dCard`, `NoCard`) reads bytes through `mem::pool_page_bytes` instead of
    /// dereferencing the virtual-only streaming GPU window, so it returns `false` and receives
    /// `send_range(range, gpu, len)`.
    fn needs_bytes(&self) -> bool {
        false
    }
    /// The range's bytes are complete: make or refresh its card copy from them (`needs_bytes() == true`).
    /// Implementations that do not need the CPU byte slice inherit this default and implement `send_range`.
    fn send(&mut self, range: u64, gpu: u64, bytes: &[u8]) {
        self.send_range(range, gpu, bytes.len() as u64);
    }
    /// The range's bytes are complete: queue a card copy of `len` bytes at `gpu` (`needs_bytes() == false`).
    fn send_range(&mut self, _range: u64, _gpu: u64, _len: u64) {}
    /// The range lost a tile from the GPU view: drop its card copy.
    fn free(&mut self, range: u64);
    /// Whether range `range` is a texture's (its bytes have a card copy of their own).
    fn is_texture(&self, _range: u64) -> bool {
        false
    }
    /// Bytes `lo..hi` of window tile `tile` (pool page `page`) are in place: the card's
    /// window gets them.
    fn window_bytes(&mut self, _tile: u32, _page: u32, _lo: u64, _hi: u64) {}
    /// Window tile `tile` left the GPU view, or got another page.
    fn window_out(&mut self, _tile: u32) {}
    /// Whether window tile `tile` has card memory of its own now.
    fn window_holds(&self, _tile: u32) -> bool {
        false
    }
    /// Whether any lock-free buffer bind (`window_range_all_filled` / `window_filled`) read
    /// window tile `tile` since it was mapped with its current page.
    fn window_was_bound(&self, _tile: u32) -> bool {
        false
    }
    /// Clear the lock-free buffer-bound mark on window tile `tile` (called when its GPU page
    /// leaves or changes).
    fn window_clear_bound(&mut self, _tile: u32) {}
    /// Diag: why window tile `tile` has no card memory now (the `WHY_*` codes), for the count of
    /// binds into such tiles.
    fn window_why(&mut self, _tile: u32, _why: u8) {}
    /// GPU tile at base virtual address `tile_va` left the GPU view or got a different page:
    /// evicts any streamed textures rooted in `tile_va` with 0 held ranges and returns all range
    /// IDs of evicted textures so the pool can `forget` them immediately.
    fn tile_unmapped(&mut self, _tile_va: u64) -> Vec<u64> {
        Vec::new()
    }
    /// GPU tile at base virtual address `tile_va` entered the GPU view (clears any pending
    /// `base_unmapped` mark on streamed textures rooted in `tile_va`).
    fn tile_mapped_gpu(&mut self, _tile_va: u64) {}
}

/// Why a window tile has no card memory (diag, `Card::window_why`).
pub const WHY_NEVER: u8 = 0;
pub const WHY_NO_ARRIVAL: u8 = 1;
pub const WHY_PAGE_HELD_BYTES: u8 = 2;
pub const WHY_TEXTURES: u8 = 3;
pub const WHY_LEFT_GPU_VIEW: u8 = 4;
pub const WHY_PROCESSOR_ONLY: u8 = 5;

static WINDOW_SKIPPED: host::Counter = host::Counter::new("stream: arrived spans not copied into the window buffer (all described textures' bytes: they have card copies of their own)");
static WINDOW_RECLAIMED_BY_TEXTURES: host::Counter = host::Counter::new("stream: window tiles reclaimed once described textures covered the whole tile (arrival-before-description deduplication)");

/// The views a map or unmap command names. exe: X-140 (the mapper's six command types),
/// X-142 (the first A chunks processor-only, the next B in both windows).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum View {
    Both,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy)]
struct Tile {
    page: u32,
    cpu: bool,
    gpu: bool,
    /// The 4 KiB blocks bytes have arrived in since the tile was mapped, one bit each.
    arrived: u16,
}

struct Range {
    gpu: u64,
    len: u64,
    sent: bool,
    /// A tile under it got another page after the description.
    remapped: bool,
}

/// Whether the game describes a range again after its tiles get new pages is not read yet;
/// until it is, a send of a range described before such a remap is counted by name.
static PAST_WINDOW: host::Counter = host::Counter::new("stream: spans or tiles past the streaming window (left out: a range past the pool, h5)");
static STALE_SENDS: host::Counter = host::Counter::new("stream: range sent after a remap without a new description");
static FILLS_AFTER_SENT: host::Counter = host::Counter::new("stream: window tiles filled from a PC page after that page was sent (the PC page was still read)");
static SENT_WHOLLY: host::Counter = host::Counter::new("stream: pool pages sent with every byte on the card (under sent textures' ranges, or in the window buffer)");
static SENT_PARTLY: host::Counter = host::Counter::new("stream: pool pages sent with bytes the card does not hold (outside every sent texture's range, tile not in the window buffer)");
static SENT_AT_GPU_MAP: host::Counter = host::Counter::new("stream: ranges sent when their tiles came into the GPU view with their bytes already there");

pub struct Pool {
    gpu_base: u64,
    tiles: Vec<Tile>,
    /// The tile each page backs, or NONE.
    page_tile: Vec<u32>,
    /// One bit a tile, set while the tile holds a page in the processor's view: read without the
    /// wire lock by `card::readable` (the processor window's bytes there can be read).
    cpu_bits: std::sync::Arc<[std::sync::atomic::AtomicU64]>,
    /// Diag: the blocks of each page bytes ever arrived in (kept across mappings: the page's
    /// memory keeps them when the game maps it at another tile).
    page_bits: Vec<u16>,
    ranges: HashMap<u64, Range>,
    /// Ranges by each tile they cover.
    by_tile: HashMap<u32, Vec<u64>>,
    /// One bit a tile, set while a buffer bind (`window_fill`, `fill_range`, or non-texture
    /// `describe`) has claimed the tile in the window buffer; cleared when the tile leaves the
    /// GPU view or gets a new page. Prevents texture-description deduplication from releasing a
    /// window tile that an active buffer also reads.
    buffer_bound: Vec<u64>,
    /// Pages mapped in the processor window only, and pages mapped in the GPU window.
    pub system_pages: u64,
    pub graphics_pages: u64,
    pub sends: u64,
    pub sent_bytes: u64,
    /// Graphics pages whose every block has arrived and whose every range has been sent since:
    /// from here the card reads its copies and never these pages (for mem's residue census).
    sent_pages: Vec<u32>,
    /// By page: counted as sent now (1), and with every byte on the card (2); 0 once bytes arrive
    /// again, the page shows at another tile, or its tile leaves the GPU view.
    sent_mark: Vec<u8>,
    /// Pages marked now: sent, and of them with every byte on the card.
    marked: [u64; 2],
}

impl Pool {
    /// The GPU window's base and size, and the pool's page count, as the game made them.
    pub fn new(gpu_base: u64, window: u64, pages: u32) -> Pool {
        let blank = Tile { page: NONE, cpu: false, gpu: false, arrived: 0 };
        let n_tiles = (window / TILE) as usize;
        Pool {
            gpu_base,
            tiles: vec![blank; n_tiles],
            page_tile: vec![NONE; pages as usize],
            cpu_bits: (0..n_tiles.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            page_bits: vec![0; pages as usize],
            ranges: HashMap::new(),
            by_tile: HashMap::new(),
            buffer_bound: vec![0; n_tiles.div_ceil(64)],
            system_pages: 0,
            graphics_pages: 0,
            sends: 0,
            sent_bytes: 0,
            sent_pages: Vec::new(),
            sent_mark: vec![0; pages as usize],
            marked: [0; 2],
        }
    }

    #[inline]
    fn is_buffer_bound(&self, t: u32) -> bool {
        self.buffer_bound.get(t as usize / 64).is_some_and(|&w| (w >> (t % 64)) & 1 != 0)
    }

    #[inline]
    fn set_buffer_bound(&mut self, t: u32, on: bool) {
        if let Some(w) = self.buffer_bound.get_mut(t as usize / 64) {
            let b = 1u64 << (t % 64);
            if on {
                *w |= b;
            } else {
                *w &= !b;
            }
        }
    }

    /// Whether `[lo, hi)` within tile `t` is completely covered by described texture ranges
    /// (when `sent_only` is true, only ranges already sent to the card count).
    fn span_covered_by_textures(&self, t: u32, lo: u64, hi: u64, sent_only: bool, card: &impl Card) -> bool {
        let at = self.gpu_base + t as u64 * TILE;
        let mut tex: Vec<(u64, u64)> = self
            .by_tile
            .get(&t)
            .into_iter()
            .flatten()
            .filter(|&&id| card.is_texture(id))
            .filter_map(|id| self.ranges.get(id))
            .filter(|r| !sent_only || r.sent)
            .map(|r| (r.gpu.max(at + lo) - at, (r.gpu + r.len).min(at + hi) - at))
            .filter(|(a, b)| a < b)
            .collect();
        tex.sort_unstable();
        let mut covered = lo;
        for (a, b) in tex {
            if a > covered {
                break;
            }
            covered = covered.max(b);
        }
        covered >= hi
    }

    /// Whether every **arrived** 4 KiB block in tile `t` is completely covered by described
    /// texture ranges. Unlike [`Self::span_covered_by_textures`] over `0..TILE`, this reclaims
    /// duplicate `window` tiles when only a partial-tile texture (e.g. a 32 KiB mip or mip tail)
    /// arrived in `t` and the remaining unarrived blocks are empty padding.
    fn arrived_covered_by_textures(&self, t: u32, sent_only: bool, card: &impl Card) -> bool {
        let Some(&tile) = self.tiles.get(t as usize) else { return false };
        let mask = if tile.arrived != 0 {
            tile.arrived
        } else if tile.page != NONE {
            self.page_bits.get(tile.page as usize).copied().unwrap_or(u16::MAX)
        } else {
            u16::MAX
        };
        if mask == 0 {
            return false;
        }
        let at = self.gpu_base + t as u64 * TILE;
        let mut tex: Vec<(u64, u64)> = self
            .by_tile
            .get(&t)
            .into_iter()
            .flatten()
            .filter(|&&id| card.is_texture(id))
            .filter_map(|id| self.ranges.get(id))
            .filter(|r| !sent_only || r.sent)
            .map(|r| (r.gpu.max(at) - at, (r.gpu + r.len).min(at + TILE) - at))
            .filter(|(a, b)| a < b)
            .collect();
        if tex.is_empty() {
            return false;
        }
        tex.sort_unstable();
        let mut tex_mask = 0u16;
        let (mut cur_a, mut cur_b) = tex[0];
        let mut mark_blocks = |a: u64, b: u64| {
            let b0 = a.div_ceil(BLOCK);
            let b1 = b / BLOCK;
            for blk in b0..b1.min(16) {
                tex_mask |= 1u16 << blk;
            }
        };
        for &(a, b) in &tex[1..] {
            if a <= cur_b {
                cur_b = cur_b.max(b);
            } else {
                mark_blocks(cur_a, cur_b);
                (cur_a, cur_b) = (a, b);
            }
        }
        mark_blocks(cur_a, cur_b);
        (mask & !tex_mask) == 0
    }

    /// Page `page` is no longer counted as sent.
    fn unmark(&mut self, page: u32) {
        if let Some(m) = self.sent_mark.get_mut(page as usize) {
            match std::mem::take(m) {
                0 => {}
                1 => self.marked[0] -= 1,
                _ => {
                    self.marked[0] -= 1;
                    self.marked[1] -= 1;
                }
            }
            mem::pool_page_wholly(page, false);
        }
    }

    /// Tile `t`'s page has just been found sent: counted once, by whether the card holds every
    /// byte of it (sent textures' ranges cover the tile, or the window buffer holds the tile).
    fn mark_sent(&mut self, t: u32, card: &impl Card) {
        let tile = self.tiles[t as usize];
        if self.sent_mark.get(tile.page as usize).is_none_or(|&m| m != 0) {
            return;
        }
        let at = self.gpu_base + t as u64 * TILE;
        let mut spans: Vec<(u64, u64)> = self
            .by_tile
            .get(&t)
            .into_iter()
            .flatten()
            .filter(|&&id| card.is_texture(id))
            .filter_map(|id| self.ranges.get(id))
            .filter(|r| r.sent)
            .map(|r| (r.gpu.max(at) - at, (r.gpu + r.len).min(at + TILE) - at))
            .collect();
        spans.sort_unstable();
        let covered = spans.iter().fold(0, |c, &(a, b)| if a <= c { c.max(b) } else { c });
        let in_window = card.window_holds(t);
        let wholly = covered >= TILE || in_window;
        self.sent_mark[tile.page as usize] = 1 + wholly as u8;
        self.marked[0] += 1;
        self.marked[1] += wholly as u64;
        mem::pool_page_wholly(tile.page, wholly);
        // How the card holds it: in the window buffer (a bind may read the PC page again), or in
        // sent textures only. mem's trim counts later touches of dropped pages by this.
        mem::pool_page_in_window(tile.page, in_window);
        if wholly { SENT_WHOLLY.hit() } else { SENT_PARTLY.hit() };
    }

    /// When every block of GPU-mapped tile `t` has arrived, the window buffer holds card memory
    /// for `t`, and every described range on `t` (if any) is already sent, mark its page sent so
    /// `mem` sees buffer pages as wholly on the card without keeping buffer ranges in `by_tile`.
    fn maybe_mark_window_sent(&mut self, t: u32, card: &impl Card) {
        let tile = self.tiles[t as usize];
        if !tile.gpu || tile.page == NONE || tile.arrived != u16::MAX || !card.window_holds(t) {
            return;
        }
        if self.sent_mark.get(tile.page as usize).is_some_and(|&m| m != 0) {
            return;
        }
        let all_sent = self.by_tile.get(&t).into_iter().flatten().all(|r| self.ranges.get(r).is_some_and(|r| r.sent));
        if all_sent {
            self.sent_pages.push(tile.page);
            self.mark_sent(t, card);
        }
    }

    /// The window buffer gets bytes of tile `t` from pool page `page`; counted when the page had
    /// already been sent (its PC bytes were read once more).
    fn to_window(&self, t: u32, page: u32, lo: u64, hi: u64, card: &mut impl Card) {
        if self.sent_mark.get(page as usize).is_some_and(|&m| m != 0) {
            FILLS_AFTER_SENT.hit();
            mem::pool_page_window_filled(page);
        }
        card.window_bytes(t, page, lo, hi);
    }

    /// Pool pages counted as sent now, and of them with every byte on the card (MB of each: 16 a MiB).
    pub fn sent_now(&self) -> (u64, u64) {
        (self.marked[0], self.marked[1])
    }

    /// The bits of tiles mapped for the processor (shared: `card::set_pool_cpu`).
    pub fn cpu_bits(&self) -> std::sync::Arc<[std::sync::atomic::AtomicU64]> {
        self.cpu_bits.clone()
    }

    /// Tile `i` is as `t` now: its processor bit follows.
    fn set_tile(&mut self, i: usize, t: Tile) {
        self.tiles[i] = t;
        let (word, bit) = (&self.cpu_bits[i / 64], 1u64 << (i % 64));
        if t.cpu && t.page != NONE {
            word.fetch_or(bit, std::sync::atomic::Ordering::Release);
        } else {
            word.fetch_and(!bit, std::sync::atomic::Ordering::Release);
        }
    }

    fn count(&mut self, t: Tile, sign: i64) {
        if t.page == NONE {
            return;
        }
        let c = if t.gpu { &mut self.graphics_pages } else if t.cpu { &mut self.system_pages } else { return };
        *c = c.wrapping_add_signed(sign);
    }

    /// The game maps `pages` at tiles `first..` into `view`. A tile mapped anew has no bytes
    /// yet; its ranges' card copies are stale. A tile coming into the GPU view with its bytes
    /// already there (they arrived while it was the processor's only, or it left the GPU view
    /// and came back with the same page) sends its ranges now: the console's card reads those
    /// bytes from this map on, and no arrival or description may follow to send them.
    pub fn map(&mut self, first: u32, pages: &[u32], view: View, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        let mut entered = Vec::new();
        for (k, &page) in pages.iter().enumerate() {
            let i = first as usize + k;
            if i >= self.tiles.len() {
                PAST_WINDOW.hit();
                break;
            }
            let old = self.tiles[i];
            self.count(old, -1);
            let mut t = old;
            if t.page != page {
                if old.gpu {
                    card.window_out(i as u32);
                }
                self.set_buffer_bound(i as u32, false);
                card.window_clear_bound(i as u32);
                if t.page != NONE {
                    self.page_tile[t.page as usize] = NONE;
                }
                t = Tile { page, cpu: false, gpu: false, arrived: 0 };
                self.unmark(old.page);
                self.unmark(page);
                self.page_tile[page as usize] = i as u32;
                self.drop_ranges(i as u32, card);
                if old.gpu {
                    let evicted = card.tile_unmapped(self.gpu_base + i as u64 * TILE);
                    for id in evicted {
                        self.forget(id);
                    }
                }
                for id in self.by_tile.get(&(i as u32)).into_iter().flatten() {
                    if let Some(r) = self.ranges.get_mut(id) {
                        r.remapped = true;
                    }
                }
            }
            match view {
                View::Both => (t.cpu, t.gpu) = (true, true),
                View::Cpu => t.cpu = true,
                View::Gpu => t.gpu = true,
            }
            self.set_tile(i, t);
            self.count(t, 1);
            let entered_gpu = t.gpu && !(old.gpu && old.page == page);
            if entered_gpu {
                card.tile_mapped_gpu(self.gpu_base + i as u64 * TILE);
            }
            // Into the GPU view with bytes already there (either they came while it was the
            // processor's only, or the page was previously filled before this remap): the card's
            // window gets them now instead of waiting for a bind to hit `WHY_PAGE_HELD_BYTES`.
            let held = self.page_bits.get(page as usize).is_some_and(|&b| b != 0);
            if entered_gpu && (t.arrived != 0 || held) {
                self.window_span(i as u32, 0, TILE, card);
                if t.arrived != 0 {
                    entered.push(i as u32);
                }
            } else if t.arrived == 0 {
                card.window_why(i as u32, if !t.gpu { WHY_PROCESSOR_ONLY } else if held { WHY_PAGE_HELD_BYTES } else { WHY_NO_ARRIVAL });
            }
        }
        let mut ids: Vec<u64> = entered.iter().flat_map(|t| self.by_tile.get(t).into_iter().flatten().copied()).collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let before = self.sends;
            self.try_send(id, cpu_view, card);
            if self.sends > before {
                SENT_AT_GPU_MAP.hit();
            }
        }
        for &t in &entered {
            self.maybe_mark_window_sent(t, card);
        }
    }

    /// Bytes `lo..hi` of tile `t` to the card's window, if it is in the GPU view and they are not
    /// all described textures' bytes.
    fn window_span(&self, t: u32, lo: u64, hi: u64, card: &mut impl Card) {
        let tile = self.tiles[t as usize];
        if !tile.gpu || tile.page == NONE {
            return;
        }
        // A tile that already has card memory keeps getting its bytes: a bind read it as a
        // buffer (`window_fill`), so the textures described over it no longer speak for all of it.
        if self.span_covered_by_textures(t, lo, hi, false, card) && !card.window_holds(t) {
            WINDOW_SKIPPED.hit();
            card.window_why(t, WHY_TEXTURES);
            return;
        }
        self.to_window(t, tile.page, lo, hi, card);
    }

    /// A bind read the window at `gpu` where its tile has no card memory: the tile gets its
    /// page's bytes as they are now, whatever is described over it. The console's card reads
    /// the page itself, so what the game's memory holds there is what a buffer bound there must
    /// read (run as1: 837,263 binds into tiles whose arrived bytes had all been taken for
    /// described textures' and never reached the window; the game's memory held buffers' bytes
    /// there, the card read zeros). False: the tile is not in the GPU view, or holds no page.
    /// Count how many window tiles in `wanted` currently have a mapped GPU page and lack card
    /// memory in `card`, so `before_submits` can allocate a window heap off `wire_lock` first.
    pub fn window_fill_need(&self, wanted: &[u64], card: &impl Card) -> u64 {
        let mut need = 0u64;
        for &gpu in wanted {
            if gpu < self.gpu_base {
                continue;
            }
            let t = ((gpu - self.gpu_base) / TILE) as u32;
            if let Some(tile) = self.tiles.get(t as usize) {
                if tile.gpu && tile.page != NONE && !card.window_holds(t) {
                    need += 1;
                }
            }
        }
        need
    }

    pub fn window_fill(&mut self, gpu: u64, card: &mut impl Card) -> bool {
        if gpu < self.gpu_base {
            return false;
        }
        let t = ((gpu - self.gpu_base) / TILE) as u32;
        match self.tiles.get(t as usize).copied() {
            Some(tile) if tile.gpu && tile.page != NONE => {
                self.set_buffer_bound(t, true);
                if !card.window_holds(t) {
                    self.to_window(t, tile.page, 0, TILE, card);
                }
                self.maybe_mark_window_sent(t, card);
                true
            }
            _ => false,
        }
    }

    /// The card has just come: the window gets every arrived tile in the GPU view, and every
    /// complete range is sent again (sends before the card went nowhere, audit A16).
    pub fn refill(&mut self, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        for t in 0..self.tiles.len() as u32 {
            if self.tiles[t as usize].arrived != 0 {
                self.window_span(t, 0, TILE, card);
            }
        }
        let ids: Vec<u64> = self.ranges.keys().copied().collect();
        for id in ids {
            self.ranges.get_mut(&id).unwrap().sent = false;
            self.try_send(id, cpu_view, card);
        }
    }

    /// The game unmaps `n` tiles from `view`. Leaving the GPU view frees the card copies.
    pub fn unmap(&mut self, first: u32, n: u32, view: View, card: &mut impl Card) {
        for i in first as usize..(first as usize + n as usize).min(self.tiles.len()) {
            let old = self.tiles[i];
            self.count(old, -1);
            let mut t = old;
            match view {
                View::Both => (t.cpu, t.gpu) = (false, false),
                View::Cpu => t.cpu = false,
                View::Gpu => t.gpu = false,
            }
            if old.gpu && !t.gpu {
                self.unmark(old.page);
                self.drop_ranges(i as u32, card);
                let evicted = card.tile_unmapped(self.gpu_base + i as u64 * TILE);
                for id in evicted {
                    self.forget(id);
                }
                self.set_buffer_bound(i as u32, false);
                card.window_clear_bound(i as u32);
                card.window_out(i as u32);
                card.window_why(i as u32, if t.cpu { WHY_PROCESSOR_ONLY } else { WHY_LEFT_GPU_VIEW });
            }
            if !t.cpu && !t.gpu {
                if t.page != NONE {
                    self.page_tile[t.page as usize] = NONE;
                    // Physical page fully left both views: clear historical arrival bits so
                    // recycling this page at a new tile does not eagerly copy stale bytes into
                    // `window` before real bytes arrive or a buffer binds it.
                    if let Some(b) = self.page_bits.get_mut(t.page as usize) {
                        *b = 0;
                    }
                }
                t = Tile { page: NONE, cpu: false, gpu: false, arrived: 0 };
            }
            self.set_tile(i, t);
            self.count(t, 1);
        }
    }

    fn drop_ranges(&mut self, tile: u32, card: &mut impl Card) {
        for id in self.by_tile.get(&tile).into_iter().flatten() {
            if let Some(r) = self.ranges.get_mut(id) {
                if r.sent {
                    r.sent = false;
                    card.free(*id);
                }
            }
        }
    }

    /// The window's tiles under a span; a part before or past the window is left out (counted).
    fn tiles_of(&self, gpu: u64, len: u64) -> std::ops::Range<u32> {
        let n = self.tiles.len() as u64;
        let lo = gpu.saturating_sub(self.gpu_base);
        let (first, end) = (lo / TILE, (lo + len).div_ceil(TILE));
        if gpu < self.gpu_base || end > n {
            PAST_WINDOW.hit();
        }
        first.min(n) as u32..end.min(n) as u32
    }

    /// `len` bytes arrived in `pages` (a DirectStorage completion by page list), from byte
    /// `off` of the first page on. Their ranges are sent if described and now complete.
    pub fn arrived(&mut self, pages: &[u32], off: u64, len: u64, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        let mut spans = Vec::with_capacity(pages.len());
        for (k, &p) in pages.iter().enumerate() {
            let (lo, hi) = ((k as u64 * TILE).max(off), ((k as u64 + 1) * TILE).min(off + len));
            match self.page_tile.get(p as usize) {
                Some(&t) if t != NONE && lo < hi => spans.push((t, lo - k as u64 * TILE, hi - k as u64 * TILE)),
                Some(&t) if t != NONE => {}
                _ => host::stub!("stream: bytes arrived in a page no tile holds"),
            }
        }
        self.arrived_in(spans, cpu_view, card);
    }

    /// `len` bytes arrived at byte `off` of the windows (a completion to an address in either).
    pub fn arrived_span(&mut self, off: u64, len: u64, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        let end = (off + len).min(self.tiles.len() as u64 * TILE);
        let spans = (off / TILE..end.div_ceil(TILE)).map(|t| (t as u32, off.max(t * TILE) - t * TILE, end.min((t + 1) * TILE) - t * TILE)).collect();
        self.arrived_in(spans, cpu_view, card);
    }

    /// Spans (tile, first byte, end byte in the tile) arrived: their blocks are marked, and the
    /// ranges over them are sent again.
    fn arrived_in(&mut self, spans: Vec<(u32, u64, u64)>, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        let mut touched = Vec::new();
        let arrived = spans.clone();
        for (t, lo, hi) in spans {
            // A block counts as arrived once any of its bytes do: texture levels and chunks are
            // whole blocks (X-342); a buffer's partial block is filled by its own request.
            let blocks = (lo / BLOCK..hi.div_ceil(BLOCK)).fold(0u16, |m, b| m | 1 << b);
            let Some(tile) = self.tiles.get_mut(t as usize) else {
                PAST_WINDOW.hit();
                continue;
            };
            tile.arrived |= blocks;
            let page = tile.page;
            if let Some(b) = self.page_bits.get_mut(page as usize) {
                *b |= blocks;
            }
            self.unmark(page);
            let at = self.gpu_base + t as u64 * TILE;
            for &id in self.by_tile.get(&t).into_iter().flatten() {
                // Only a new arrival clears the sent mark, and only on the ranges it lands in.
                if let Some(r) = self.ranges.get_mut(&id) {
                    if r.gpu < at + hi && at + lo < r.gpu + r.len {
                        r.sent = false;
                        touched.push(id);
                    }
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for &(t, lo, hi) in &arrived {
            self.window_span(t, lo, hi, card);
        }
        for id in touched {
            self.try_send(id, cpu_view, card);
        }
        for &(t, _, _) in &arrived {
            self.maybe_mark_window_sent(t, card);
        }
    }

    /// Ensure every GPU-mapped tile of `[gpu, gpu + len)` has card memory in the window buffer,
    /// even if its arrived bytes were earlier skipped as described textures' (`WHY_TEXTURES`).
    /// Returns true if any tile was newly filled.
    /// Count how many tiles in `[gpu, gpu + len)` currently have a mapped GPU page and lack card
    /// memory in `card`, so `on_gpu_use(Buffer)` can allocate a window heap off `wire_lock` first.
    pub fn fill_range_need(&self, gpu: u64, len: u64, card: &impl Card) -> u64 {
        let mut need = 0u64;
        for t in self.tiles_of(gpu, len) {
            let tile = self.tiles[t as usize];
            if tile.gpu && tile.page != NONE && !card.window_holds(t) {
                need += 1;
            }
        }
        need
    }

    pub fn fill_range(&mut self, gpu: u64, len: u64, card: &mut impl Card) -> bool {
        let mut filled = false;
        for t in self.tiles_of(gpu, len) {
            let tile = self.tiles[t as usize];
            if tile.gpu && tile.page != NONE {
                self.set_buffer_bound(t, true);
                if !card.window_holds(t) {
                    self.to_window(t, tile.page, 0, TILE, card);
                    filled = true;
                }
            }
            self.maybe_mark_window_sent(t, card);
        }
        filled
    }

    /// The game described `len` bytes at GPU address `gpu` (a texture level or a bound
    /// buffer range) as range `id`. Sent now if its bytes are all there.
    pub fn describe(&mut self, id: u64, gpu: u64, len: u64, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        if !self.ranges.contains_key(&id) {
            for t in self.tiles_of(gpu, len) {
                self.by_tile.entry(t).or_default().push(id);
            }
            // ponytail: a texture's ranges go when it is replaced (`forget`); a buffer range stays
            // until the window is one card buffer (audit A4), and at a resource's release once gfx
            // reports releases.
            self.ranges.insert(id, Range { gpu, len, sent: false, remapped: false });
            self.try_send(id, cpu_view, card);
        }
        if card.is_texture(id) {
            // Arrival-before-description copies bytes into `window` before the tile's textures are
            // described; once described textures cover every arrived 4 KiB block of tile `t` (and
            // no buffer bind has claimed `t`), release the duplicate `window` tile. Any subsequent
            // arrival outside those textures or buffer bind over `t` lazily refills `window`.
            for t in self.tiles_of(gpu, len) {
                if !self.is_buffer_bound(t)
                    && !card.window_was_bound(t)
                    && card.window_holds(t)
                    && self.arrived_covered_by_textures(t, false, card)
                {
                    card.window_out(t);
                    card.window_why(t, WHY_TEXTURES);
                    WINDOW_RECLAIMED_BY_TEXTURES.hit();
                    let tile = self.tiles[t as usize];
                    if tile.page != NONE && self.sent_mark.get(tile.page as usize).is_some_and(|&m| m != 0) {
                        if self.span_covered_by_textures(t, 0, TILE, true, card) {
                            mem::pool_page_in_window(tile.page, false);
                        } else {
                            self.unmark(tile.page);
                        }
                    }
                }
            }
        } else {
            self.fill_range(gpu, len, card);
        }
    }

    /// The pool pages under each tile of a span, in order; None if a tile has none.
    pub fn pages_of(&self, gpu: u64, len: u64) -> Option<Vec<u32>> {
        self.tiles_of(gpu, len).map(|t| Some(self.tiles[t as usize].page).filter(|&p| p != NONE)).collect()
    }

    /// Range `id` is gone (its texture was replaced or released): nothing of it is kept.
    pub fn forget(&mut self, id: u64) {
        let Some(r) = self.ranges.remove(&id) else { return };
        for t in self.tiles_of(r.gpu, r.len) {
            if let Some(v) = self.by_tile.get_mut(&t) {
                v.retain(|&x| x != id);
                if v.is_empty() {
                    self.by_tile.remove(&t);
                }
            }
        }
    }

    /// Ranges described now (tests and the scorecard).
    pub fn ranges(&self) -> usize {
        self.ranges.len()
    }

    /// Every 4 KiB block of the span is in the GPU view and has its bytes.
    pub fn complete(&self, gpu: u64, len: u64) -> bool {
        if gpu < self.gpu_base {
            return false;
        }
        let (lo, hi) = (gpu - self.gpu_base, gpu - self.gpu_base + len);
        // A span past the window's tiles is not complete (never sent).
        (lo / BLOCK..hi.div_ceil(BLOCK)).all(|b| {
            self.tiles.get((b * BLOCK / TILE) as usize).is_some_and(|t| t.gpu && t.arrived >> (b % (TILE / BLOCK)) & 1 != 0)
        })
    }

    fn try_send(&mut self, id: u64, cpu_view: &dyn Fn(u64) -> *const u8, card: &mut impl Card) {
        let Some(r) = self.ranges.get(&id) else { return };
        if r.sent || !self.complete(r.gpu, r.len) {
            return;
        }
        let (gpu, len) = (r.gpu, r.len);
        if r.remapped {
            STALE_SENDS.hit();
        }
        if card.needs_bytes() {
            // SAFETY: only test `Card` impls backed by a real CPU slice request raw bytes here.
            let bytes = unsafe { std::slice::from_raw_parts(cpu_view(gpu), len as usize) };
            card.send(id, gpu, bytes);
        } else {
            card.send_range(id, gpu, len);
        }
        self.ranges.get_mut(&id).unwrap().sent = true;
        self.sends += 1;
        self.sent_bytes += len;
        // The card reads its copy from here on (made from these bytes by a stream worker).
        for t in self.tiles_of(gpu, len) {
            let tile = self.tiles[t as usize];
            let all_sent = self.by_tile.get(&t).into_iter().flatten().all(|r| self.ranges.get(r).is_some_and(|r| r.sent));
            if tile.gpu && tile.arrived == u16::MAX && all_sent {
                self.sent_pages.push(tile.page);
                self.mark_sent(t, card);
            }
        }
    }

    /// The pages found fully sent since the last call (the game's page indexes in the pool).
    pub fn take_sent_pages(&mut self) -> Vec<u32> {
        if !self.sent_pages.is_empty() {
            host::meter::gauge("stream: pool pages sent now MB", (self.marked[0] / 16) as f64);
            host::meter::gauge("stream: pool pages sent now with every byte on the card MB", (self.marked[1] / 16) as f64);
        }
        std::mem::take(&mut self.sent_pages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log(Vec<String>);

    /// A card with a window: ranges from 100 up are textures'.
    #[derive(Default)]
    struct Win(Vec<String>);

    impl Card for Win {
        fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
        fn free(&mut self, _: u64) {}
        fn is_texture(&self, range: u64) -> bool {
            range >= 100
        }
        fn window_bytes(&mut self, tile: u32, page: u32, lo: u64, hi: u64) {
            self.0.push(format!("bytes {tile} page {page} {lo:#x}..{hi:#x}"));
        }
        fn window_out(&mut self, tile: u32) {
            self.0.push(format!("out {tile}"));
        }
    }

    /// A range or map past the window (or before it) is left out and counted, never a panic on
    /// the worker that met it (h5).
    #[test]
    fn spans_past_the_window_are_left_out() {
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 2 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[((gpu - base) as usize).min(mem.len() - 1)..].as_ptr() };
        let mut pool = Pool::new(base, 2 * TILE, 8);
        let mut card = Win::default();
        let past = PAST_WINDOW.get();
        pool.map(1, &[3, 4, 5], View::Gpu, &view, &mut card);
        pool.unmap(1, 3, View::Gpu, &mut card);
        pool.describe(7, base + TILE, 4 * TILE, &view, &mut card);
        assert!(!pool.complete(base + TILE, 4 * TILE) && !pool.complete(base - TILE, TILE));
        assert!(pool.pages_of(base + 3 * TILE, TILE).is_some_and(|p| p.is_empty()));
        assert!(PAST_WINDOW.get() > past);
    }

    /// The processor bits follow the maps: set while a tile holds a page in the processor's view.
    #[test]
    fn the_processor_bits_follow_the_maps() {
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; TILE as usize];
        let view = |_: u64| -> *const u8 { mem.as_ptr() };
        let mut pool = Pool::new(base, 70 * TILE, 8);
        let mut card = Win::default();
        let bits = pool.cpu_bits();
        let on = |t: usize| bits[t / 64].load(std::sync::atomic::Ordering::Acquire) >> (t % 64) & 1 != 0;
        pool.map(1, &[3], View::Cpu, &view, &mut card);
        pool.map(2, &[4], View::Gpu, &view, &mut card);
        pool.map(65, &[5], View::Both, &view, &mut card);
        assert!(on(1) && !on(2) && on(65) && !on(0));
        pool.unmap(65, 1, View::Cpu, &mut card);
        assert!(!on(65), "out of the processor's view, still in the GPU's");
        pool.map(2, &[4], View::Cpu, &view, &mut card);
        assert!(on(2), "the same page, now in the processor's view too");
        pool.unmap(1, 2, View::Both, &mut card);
        assert!(!on(1) && !on(2));
    }

    /// A bind into a tile whose arrived bytes were all a described texture's: the tile is filled
    /// from its page at the bind (`window_fill`), and bytes arriving later in a tile that has
    /// card memory reach it too, texture described over them or not.
    #[test]
    fn a_bound_tile_is_filled_whatever_is_described_over_it() {
        #[derive(Default)]
        struct Held(Vec<String>, std::collections::HashSet<u32>);
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, page: u32, lo: u64, hi: u64) {
                self.1.insert(tile);
                self.0.push(format!("bytes {tile} page {page} {lo:#x}..{hi:#x}"));
            }
            fn window_out(&mut self, tile: u32) {
                self.1.remove(&tile);
                self.0.push(format!("out {tile}"));
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.1.contains(&tile)
            }
        }
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Held::default();
        pool.map(1, &[5], View::Gpu, &view, &mut card);
        // A texture over the whole tile, then its bytes: not the window's.
        pool.describe(100, base + TILE, TILE, &view, &mut card);
        pool.arrived(&[5], 0, TILE, &view, &mut card);
        assert!(card.0.is_empty(), "a described texture's bytes are not copied into the window: {:?}", card.0);
        // A buffer bind reads the tile: filled from its page, once.
        assert!(pool.window_fill(base + TILE + 0x400, &mut card));
        assert!(pool.window_fill(base + TILE + 0x800, &mut card));
        assert_eq!(card.0, [format!("bytes 1 page 5 0x0..{TILE:#x}")]);
        // Later bytes in the tile reach the window too.
        pool.arrived(&[5], 0x1000, 0x2000, &view, &mut card);
        assert_eq!(card.0.last().unwrap(), "bytes 1 page 5 0x1000..0x3000");
        // A tile out of the GPU view, or with no page, cannot be filled.
        pool.map(2, &[6], View::Cpu, &view, &mut card);
        assert!(!pool.window_fill(base + 2 * TILE, &mut card) && !pool.window_fill(base + 3 * TILE, &mut card) && !pool.window_fill(base - TILE, &mut card));
    }

    /// Describing a multi-tile buffer over tiles whose arrived bytes were skipped as textures'
    /// (`WHY_TEXTURES`) fills every mapped tile of the buffer in the window immediately.
    #[test]
    fn describing_a_buffer_over_texture_tiles_fills_the_window() {
        #[derive(Default)]
        struct Held(Vec<String>, std::collections::HashSet<u32>);
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, page: u32, lo: u64, hi: u64) {
                self.1.insert(tile);
                self.0.push(format!("bytes {tile} page {page} {lo:#x}..{hi:#x}"));
            }
            fn window_out(&mut self, tile: u32) {
                self.1.remove(&tile);
                self.0.push(format!("out {tile}"));
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.1.contains(&tile)
            }
        }
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Held::default();
        pool.map(0, &[5, 6], View::Gpu, &view, &mut card);
        pool.describe(100, base, 2 * TILE, &view, &mut card);
        pool.arrived(&[5, 6], 0, 2 * TILE, &view, &mut card);
        assert!(card.0.is_empty(), "texture tiles were skipped for the window");
        // Now describe a buffer spanning both tiles: both tiles get filled in the window.
        pool.describe(1, base + 0x100, TILE + 0x200, &view, &mut card);
        assert_eq!(card.0, [format!("bytes 0 page 5 0x0..{TILE:#x}"), format!("bytes 1 page 6 0x0..{TILE:#x}")]);

        // Fix 5E: remapping a previously-arrived page into a new GPU tile fills the window at map time.
        card.0.clear();
        pool.map(2, &[5], View::Gpu, &view, &mut card);
        assert_eq!(card.0, [format!("bytes 2 page 5 0x0..{TILE:#x}")]);
    }

    /// The window gets arrived bytes unless every byte is a described texture's; a page leaving
    /// the GPU view, or replaced, takes its tile out.
    #[test]
    fn the_window_gets_what_no_texture_holds() {
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Win::default();
        pool.map(0, &[3, 4], View::Gpu, &view, &mut card);
        pool.describe(100, base, 2 * BLOCK, &view, &mut card);
        pool.describe(101, base + 2 * BLOCK, 2 * BLOCK, &view, &mut card);
        pool.arrived_span(0, 4 * BLOCK, &view, &mut card);
        assert!(card.0.is_empty(), "two textures cover the span: nothing to the window");
        pool.arrived_span(0, 5 * BLOCK, &view, &mut card);
        assert_eq!(card.0, ["bytes 0 page 3 0x0..0x5000"], "a block no texture holds: the span goes");
        pool.map(1, &[6], View::Gpu, &view, &mut card);
        pool.unmap(0, 1, View::Gpu, &mut card);
        assert_eq!(card.0[1..], ["out 1", "out 0"], "replaced, then unmapped");
    }

    impl Card for Log {
        fn needs_bytes(&self) -> bool {
            true
        }
        fn send(&mut self, range: u64, gpu: u64, bytes: &[u8]) {
            self.0.push(format!("send {range} at {gpu:#x}, {} bytes, first {}", bytes.len(), bytes[0]));
        }
        fn free(&mut self, range: u64) {
            self.0.push(format!("free {range}"));
        }
    }

    #[test]
    fn bytes_go_once_at_the_later_of_arrival_and_description() {
        // The process's counter: other tests' stale sends before this one are theirs.
        let stale = STALE_SENDS.get();
        let base = 0x7_0000_0000u64;
        let mut mem = vec![0u8; 8 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 8 * TILE, 16);
        let mut card = Log::default();
        // A resource: one system tile, two graphics tiles.
        pool.map(0, &[5], View::Cpu, &view, &mut card);
        pool.map(1, &[9, 2], View::Both, &view, &mut card);
        assert_eq!((pool.system_pages, pool.graphics_pages), (1, 2));
        // Described before its bytes: nothing goes.
        pool.describe(1, base + TILE, 2 * TILE, &view, &mut card);
        assert!(card.0.is_empty());
        pool.arrived(&[9], 0, TILE, &view, &mut card);
        assert!(card.0.is_empty());
        mem[TILE as usize] = 7;
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        pool.arrived(&[2], 0, TILE, &view, &mut card);
        assert_eq!(card.0, ["send 1 at 0x700010000, 131072 bytes, first 7"]);
        // A second description of the same range sends nothing.
        pool.describe(1, base + TILE, 2 * TILE, &view, &mut card);
        // Bytes first, description later: sent at the description.
        pool.map(4, &[3], View::Gpu, &view, &mut card);
        pool.arrived(&[3], 0, TILE, &view, &mut card);
        assert_eq!(card.0.len(), 1);
        pool.describe(2, base + 4 * TILE, 100, &view, &mut card);
        assert_eq!(card.0.len(), 2);
        // Arrival by address counts as arrival by page.
        pool.arrived_span(4 * TILE, 100, &view, &mut card);
        assert_eq!(card.0.len(), 3);
        card.0.pop();
        // A new arrival sends again; unmapping from the GPU view frees.
        pool.arrived(&[3], 0, TILE, &view, &mut card);
        assert_eq!(card.0[2], "send 2 at 0x700040000, 100 bytes, first 0");
        pool.unmap(4, 1, View::Gpu, &mut card);
        assert_eq!(card.0[3], "free 2");
        assert_eq!((pool.system_pages, pool.graphics_pages), (1, 2));
        // Remapped to another page: no bytes until they arrive again.
        pool.map(4, &[11], View::Gpu, &view, &mut card);
        pool.describe(2, base + 4 * TILE, 100, &view, &mut card);
        assert_eq!(card.0.len(), 4);
        pool.arrived(&[11], 0, TILE, &view, &mut card);
        assert_eq!(card.0.len(), 5);
        // Leaving only the GPU view turns a graphics page into a system page.
        pool.unmap(1, 2, View::Gpu, &mut card);
        assert_eq!((pool.system_pages, pool.graphics_pages), (3, 1));
        assert_eq!(card.0[5], "free 1");
        pool.unmap(0, 3, View::Both, &mut card);
        assert_eq!((pool.system_pages, pool.graphics_pages), (0, 1));
        assert_eq!((pool.sends, pool.sent_bytes), (5, 2 * TILE + 400));
        // Range 2 was sent once after tile 4 got page 11 with no new description.
        assert_eq!(STALE_SENDS.get(), stale + 1);
    }

    /// A described texture range whose bytes arrived while its tile was the processor's only is
    /// sent when the tile comes into the GPU view; one freed when its tile left the GPU view is
    /// sent again when the same page comes back. Before, neither went until a new arrival.
    #[test]
    fn a_range_goes_when_its_tile_comes_into_the_gpu_view_with_its_bytes() {
        let base = 0x7_0000_0000u64;
        let mut mem = vec![0u8; 2 * TILE as usize];
        mem[0] = 9;
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 2 * TILE, 8);
        let mut card = Log::default();
        pool.map(0, &[4], View::Cpu, &view, &mut card);
        pool.describe(1, base, TILE, &view, &mut card);
        pool.arrived(&[4], 0, TILE, &view, &mut card);
        assert!(card.0.is_empty(), "the processor's only: not sent");
        pool.map(0, &[4], View::Gpu, &view, &mut card);
        assert_eq!(card.0, ["send 1 at 0x700000000, 65536 bytes, first 9"], "sent at the GPU map");
        pool.map(0, &[4], View::Gpu, &view, &mut card);
        assert_eq!(card.0.len(), 1, "mapped again where it was: nothing new");
        pool.unmap(0, 1, View::Gpu, &mut card);
        assert_eq!(card.0[1], "free 1", "out of the GPU view: freed");
        pool.map(0, &[4], View::Gpu, &view, &mut card);
        assert_eq!(card.0[2], "send 1 at 0x700000000, 65536 bytes, first 9", "the same page back: sent again");
        pool.unmap(0, 1, View::Gpu, &mut card);
        pool.map(0, &[5], View::Gpu, &view, &mut card);
        assert_eq!(card.0.len(), 4, "another page: no bytes until they arrive");
    }

    /// A sent page is counted by whether the card holds every byte of it: a texture's range over
    /// the whole tile does, a range over part of it with the rest only in PC memory does not. A
    /// bind that fills the window from a page already sent is counted; new bytes, another tile or
    /// leaving the GPU view take the page out of the sent count.
    #[test]
    fn sent_pages_are_counted_by_what_the_card_holds() {
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Win::default();
        pool.map(0, &[1, 2], View::Gpu, &view, &mut card);
        // Tile 0: one texture over all of it. Tile 1: a texture over its first half only.
        pool.describe(100, base, TILE, &view, &mut card);
        pool.describe(101, base + TILE, TILE / 2, &view, &mut card);
        pool.arrived(&[1, 2], 0, 2 * TILE, &view, &mut card);
        assert_eq!(pool.take_sent_pages(), [1, 2]);
        assert_eq!(pool.sent_now(), (2, 1), "both sent; only page 1 is wholly on the card");
        // A bind reads tile 1 through the window: filled from the PC page, after it was sent.
        let fills = FILLS_AFTER_SENT.get();
        assert!(pool.window_fill(base + TILE + 8, &mut card));
        assert_eq!(FILLS_AFTER_SENT.get(), fills + 1);
        // New bytes in page 1: not sent until its range goes again (it does, at once).
        pool.arrived(&[1], 0, BLOCK, &view, &mut card);
        assert_eq!(pool.sent_now(), (2, 1), "sent again with the arrival");
        // Page 2 leaves the GPU view; page 1's tile gets another page.
        pool.unmap(1, 1, View::Gpu, &mut card);
        assert_eq!(pool.sent_now(), (1, 1));
        pool.map(0, &[5], View::Gpu, &view, &mut card);
        assert_eq!(pool.sent_now(), (0, 0));
    }

    /// mem is told how the card holds each sent page: in its window buffer, or in sent textures only;
    /// a bind that fills the window from a texture's page after it was sent moves it to the first.
    #[test]
    fn mem_is_told_whether_a_sent_page_is_in_the_window_buffer() {
        #[derive(Default)]
        struct Held(std::collections::HashSet<u32>);
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, _: u32, _: u64, _: u64) {
                self.0.insert(tile);
            }
            fn window_out(&mut self, tile: u32) {
                self.0.remove(&tile);
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.0.contains(&tile)
            }
        }
        let base = 0x7_0000_0000u64;
        let bytes = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { bytes[(gpu - base) as usize..].as_ptr() };
        // Pages no other test names: mem's word of them is the process's.
        let (tex, buf) = (5001, 5002);
        let mut pool = Pool::new(base, 4 * TILE, 6000);
        let mut card = Held::default();
        pool.map(0, &[tex, buf], View::Gpu, &view, &mut card);
        // Tile 0: a texture over all of it. Tile 1: nothing described, its bytes are the window buffer's.
        pool.describe(100, base, TILE, &view, &mut card);
        pool.arrived(&[tex], 0, TILE, &view, &mut card);
        pool.arrived(&[buf], 0, TILE, &view, &mut card);
        assert_eq!(pool.sent_now(), (2, 2), "both sent with every byte on the card");
        assert!(!mem::pool_page_in_window_now(tex), "in the sent texture only");
        assert!(mem::pool_page_in_window_now(buf), "in the window buffer");
        // A buffer bind reads tile 0 through the window: filled from the PC page after it was sent.
        assert!(pool.window_fill(base + 8, &mut card));
        assert!(mem::pool_page_in_window_now(tex), "the window buffer holds it now");
    }

    /// Two ranges share a tile, a block apart; bytes for one do not make the other complete,
    /// and a later arrival into the second re-sends only it. A page list's bytes run on from an
    /// offset in its first page into the next.
    #[test]
    fn neighbours_on_a_tile_arrive_apart() {
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Log::default();
        pool.map(0, &[1, 6], View::Gpu, &view, &mut card);
        pool.describe(1, base, 3 * BLOCK, &view, &mut card);
        pool.describe(2, base + 3 * BLOCK, 2 * BLOCK, &view, &mut card);
        pool.arrived(&[1], 0, 3 * BLOCK, &view, &mut card);
        assert_eq!(card.0, ["send 1 at 0x700000000, 12288 bytes, first 0"]);
        pool.arrived(&[1], 3 * BLOCK, BLOCK, &view, &mut card);
        assert_eq!(card.0.len(), 1, "half of range 2 is not range 2");
        pool.arrived(&[1], 4 * BLOCK, 10, &view, &mut card);
        assert_eq!(card.0[1], "send 2 at 0x700003000, 8192 bytes, first 0");
        // A range across the tile edge, filled by one page list from the last block of page 1.
        pool.describe(3, base + 15 * BLOCK, 2 * BLOCK, &view, &mut card);
        pool.arrived(&[1, 6], 15 * BLOCK, 2 * BLOCK, &view, &mut card);
        assert_eq!(card.0[2], "send 3 at 0x70000f000, 8192 bytes, first 0");
        assert_eq!(card.0.len(), 3, "ranges 1 and 2 were not touched");
        // Page 6 has only its first block: not fully sent. Page 1: its other blocks arrive, so
        // every block is there and its three ranges are sent; reported once range 3 goes again.
        assert!(pool.take_sent_pages().is_empty());
        pool.arrived(&[1], 5 * BLOCK, 10 * BLOCK, &view, &mut card);
        assert!(pool.take_sent_pages().is_empty(), "no range over the new blocks: nothing sent, nothing reported");
        pool.arrived(&[1], 15 * BLOCK, BLOCK, &view, &mut card);
        assert_eq!(pool.take_sent_pages(), [1]);
        // A forgotten range is gone from its tiles: a new arrival there sends only the others.
        pool.forget(2);
        assert_eq!(pool.ranges(), 2);
        let sends = card.0.len();
        pool.arrived(&[1], 0, TILE, &view, &mut card);
        assert_eq!(card.0.len(), sends + 2, "ranges 1 and 3, not 2");
        assert!(card.0.iter().skip(sends).all(|l| !l.starts_with("send 2 ")));
    }

    /// Pass 6: when the window buffer holds buffer tiles directly (no buffer range inserted into
    /// `Pool::ranges`/`by_tile`), a fully arrived GPU page copied into the window is still marked
    /// sent (`wholly = true`), while a tile with an unsent texture range waits for that texture.
    #[test]
    fn window_buffer_pages_mark_sent_without_buffer_ranges() {
        #[derive(Default)]
        struct Held(std::collections::HashSet<u32>);
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, _: u32, _: u64, _: u64) {
                self.0.insert(tile);
            }
            fn window_out(&mut self, tile: u32) {
                self.0.remove(&tile);
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.0.contains(&tile)
            }
        }
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Held::default();

        // Tile 0: pure buffer page (no ranges described at all). Full arrival copies to window
        // and marks page 1 sent + wholly on the card with `ranges() == 0`.
        pool.map(0, &[1, 2, 3], View::Gpu, &view, &mut card);
        pool.arrived(&[1], 0, TILE, &view, &mut card);
        assert_eq!(pool.ranges(), 0, "no buffer range needed in Pool::ranges");
        assert_eq!(pool.take_sent_pages(), [1]);
        assert_eq!(pool.sent_now(), (1, 1));

        // Tile 1: texture spanning tile 1 + tile 2; only tile 1 arrives (texture is NOT yet
        // complete, so page 2 must NOT be marked sent even if tile 1 gets filled in the window).
        pool.describe(100, base + TILE, 2 * TILE, &view, &mut card);
        pool.arrived(&[2], 0, TILE, &view, &mut card);
        assert!(pool.fill_range(base + TILE, TILE, &mut card));
        assert!(pool.take_sent_pages().is_empty(), "unsent texture range blocks sent mark on page 2");

        // Once tile 2 also arrives, texture 100 sends and both pages 2 and 3 become sent.
        pool.arrived(&[3], 0, TILE, &view, &mut card);
        let mut sent = pool.take_sent_pages();
        sent.sort_unstable();
        assert_eq!(sent, [2, 3]);
    }

    /// Step 3D:
    /// 1) Arrival-before-description places a tile in `window`; once described textures cover
    ///    100% of that tile (and no buffer bind claimed it), `describe` calls `window_out(t)` to
    ///    reclaim duplicate VRAM, and a later `fill_range` / `window_fill` lazily refills it and
    ///    pins `buffer_bound[t]` so a further texture description does not evict it again.
    /// 2) Full unmap (`!cpu && !gpu`) clears `page_bits[page]` so recycling that physical page at
    ///    another tile does not spuriously copy stale bytes into `window` at `map()` time.
    #[test]
    fn texture_describe_reclaims_unclaimed_window_tile_and_full_unmap_clears_page_bits() {
        #[derive(Default)]
        struct Held {
            log: Vec<String>,
            held: std::collections::HashSet<u32>,
            bound: std::collections::HashSet<u32>,
        }
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, page: u32, lo: u64, hi: u64) {
                self.held.insert(tile);
                self.log.push(format!("bytes {tile} page {page} {lo:#x}..{hi:#x}"));
            }
            fn window_out(&mut self, tile: u32) {
                self.held.remove(&tile);
                self.log.push(format!("out {tile}"));
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.held.contains(&tile)
            }
            fn window_was_bound(&self, tile: u32) -> bool {
                self.bound.contains(&tile)
            }
            fn window_clear_bound(&mut self, tile: u32) {
                self.bound.remove(&tile);
            }
        }
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 4 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 4 * TILE, 8);
        let mut card = Held::default();

        // Arrival before description on tile 0 (page 1) and tile 1 (page 2): both enter `window`.
        pool.map(0, &[1, 2], View::Gpu, &view, &mut card);
        pool.arrived(&[1, 2], 0, 2 * TILE, &view, &mut card);
        assert!(card.window_holds(0) && card.window_holds(1));

        // Describing only half of tile 0 does NOT reclaim tile 0 from `window`.
        pool.describe(100, base, TILE / 2, &view, &mut card);
        assert!(card.window_holds(0), "partial texture coverage keeps window tile");
        // Describing the second half covers 100% of tile 0 -> immediately reclaimed from `window`!
        pool.describe(101, base + TILE / 2, TILE / 2, &view, &mut card);
        assert!(!card.window_holds(0), "full texture coverage reclaims unclaimed window tile 0");
        assert!(card.log.last().is_some_and(|s| s == "out 0"));

        // A later buffer bind (`fill_range`) over tile 0 lazily refills it and marks `buffer_bound`.
        assert!(pool.fill_range(base + 0x100, 0x200, &mut card));
        assert!(card.window_holds(0));
        // Another texture description over tile 0 must NOT yank `window` now that a buffer bound it.
        pool.describe(102, base, TILE, &view, &mut card);
        assert!(card.window_holds(0), "buffer-bound tile 0 stays in window");

        // Lock-free `window_was_bound(1)` also protects tile 1 from texture reclamation.
        card.bound.insert(1);
        pool.describe(103, base + TILE, TILE, &view, &mut card);
        assert!(card.window_holds(1), "lock-free bound tile 1 stays in window");

        // Full unmap of tile 0 (page 1) clears `page_bits[1]`, so recycling page 1 at tile 3
        // does NOT eagerly copy stale bytes into `window` at `map()` time.
        card.log.clear();
        pool.unmap(0, 1, View::Both, &mut card);
        pool.map(3, &[1], View::Gpu, &view, &mut card);
        assert!(!card.window_holds(3), "recycled page after full unmap does not eagerly fill window");
    }

    #[test]
    fn arrived_only_window_dedup_reclaims_partial_tile_texture() {
        #[derive(Default)]
        struct Held {
            held: std::collections::HashSet<u32>,
            log: Vec<String>,
        }
        impl Card for Held {
            fn send(&mut self, _: u64, _: u64, _: &[u8]) {}
            fn free(&mut self, _: u64) {}
            fn is_texture(&self, range: u64) -> bool {
                range >= 100
            }
            fn window_bytes(&mut self, tile: u32, _: u32, lo: u64, hi: u64) {
                self.held.insert(tile);
                self.log.push(format!("bytes {tile} {lo:#x}..{hi:#x}"));
            }
            fn window_holds(&self, tile: u32) -> bool {
                self.held.contains(&tile)
            }
            fn window_out(&mut self, tile: u32) {
                self.held.remove(&tile);
                self.log.push(format!("out {tile}"));
            }
        }
        let base = 0x7_0000_0000u64;
        let mem = vec![0u8; 2 * TILE as usize];
        let view = |gpu: u64| -> *const u8 { mem[(gpu - base) as usize..].as_ptr() };
        let mut pool = Pool::new(base, 2 * TILE, 4);
        let mut card = Held::default();

        // Only the first 32 KiB (blocks 0..8) arrive in tile 0 before description.
        pool.map(0, &[1], View::Gpu, &view, &mut card);
        pool.arrived(&[1], 0, TILE / 2, &view, &mut card);
        assert!(card.window_holds(0), "partial arrival enters window before description");

        // Describing a 32 KiB texture covering 0..32 KiB covers 100% of arrived blocks -> reclaimed!
        pool.describe(100, base, TILE / 2, &view, &mut card);
        assert!(!card.window_holds(0), "arrived-only dedup reclaims window tile when all arrived blocks belong to textures");
        assert!(card.log.last().is_some_and(|s| s == "out 0"));

        // Later buffer bytes arriving in the uncovered second half (32..48 KiB) cleanly refill window.
        card.log.clear();
        pool.arrived(&[1], TILE / 2, TILE / 4, &view, &mut card);
        assert!(card.window_holds(0), "later arrival outside described textures fills window");
        assert!(card.log.iter().any(|s| s == "bytes 0 0x8000..0xc000"));
    }
}
