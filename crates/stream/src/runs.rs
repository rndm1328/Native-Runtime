//! Runs of units (card tiles, upload bytes) taken from chunks that are made as they are needed:
//! first fit, aligned, and given back with neighbours merged. Stream's card memory and
//! staging are sub-allocated from a few large pieces instead of made one small piece at a time.

/// Free runs over chunks: (chunk, start, length), kept in order.
pub struct Runs {
    /// The size of a new chunk (one that a larger request needs is made its size).
    chunk: u64,
    sizes: Vec<u64>,
    free: Vec<(usize, u64, u64)>,
    /// Chunks being evacuated (`compact_candidates`): skipped by `take` and `take_pieces` while
    /// non-draining chunks have room so retired runs can finish emptying the chunk.
    draining: Vec<bool>,
}

impl Runs {
    pub fn new(chunk: u64) -> Runs {
        Runs { chunk, sizes: Vec::new(), free: Vec::new(), draining: Vec::new() }
    }

    fn is_draining(&self, c: usize) -> bool {
        self.draining.get(c).copied().unwrap_or(false)
    }

    fn take_at(&mut self, k: usize, len: u64, align: u64) -> (usize, u64) {
        let (c, s, l) = self.free.remove(k);
        let at = s.next_multiple_of(align);
        let mut i = k;
        if at > s {
            self.free.insert(i, (c, s, at - s));
            i += 1;
        }
        if at + len < s + l {
            self.free.insert(i, (c, at + len, s + l - at - len));
        }
        (c, at)
    }

    /// Whether `take(len, align)` can succeed immediately without adding a new chunk.
    pub fn can_take(&self, len: u64, align: u64) -> bool {
        self.free.iter().any(|&(_, s, l)| s.next_multiple_of(align) + len <= s + l)
    }

    /// A run of `len` units starting at a multiple of `align`: (chunk, start). None when no
    /// chunk has room: make one of `chunk_for(len)` units and `add` it.
    ///
    /// Prefers non-draining partly-used chunks before touching a wholly-free spare chunk so
    /// emptied chunks stay wholly free for `release_empty` / `release_empties` (matching
    /// `take_pieces`). Falls back to draining chunks last.
    pub fn take(&mut self, len: u64, align: u64) -> Option<(usize, u64)> {
        if let Some(k) = self.free.iter().position(|&(c, s, l)| {
            !self.is_draining(c) && !(s == 0 && l == self.sizes[c]) && s.next_multiple_of(align) + len <= s + l
        }) {
            return Some(self.take_at(k, len, align));
        }
        if let Some(k) = self.free.iter().position(|&(c, s, l)| !self.is_draining(c) && s.next_multiple_of(align) + len <= s + l) {
            return Some(self.take_at(k, len, align));
        }
        let k = self.free.iter().position(|&(_, s, l)| s.next_multiple_of(align) + len <= s + l)?;
        let c = self.free[k].0;
        if let Some(d) = self.draining.get_mut(c) {
            *d = false;
        }
        Some(self.take_at(k, len, align))
    }

    /// A run of `len` units starting at a multiple of `align`, preferring `prefer_chunk` when it
    /// is non-draining and has room, and otherwise preferring a non-draining partly-used chunk
    /// with at least `32 * len` contiguous free units so sequential 1-tile window allocations
    /// stick to one `ID3D12Heap` instead of hopping across tiny holes in many heaps.
    pub fn take_prefer(&mut self, len: u64, align: u64, prefer_chunk: Option<usize>) -> Option<(usize, u64)> {
        if let Some(pc) = prefer_chunk {
            if !self.is_draining(pc) {
                if let Some(k) = self.free.iter().position(|&(c, s, l)| c == pc && s.next_multiple_of(align) + len <= s + l) {
                    return Some(self.take_at(k, len, align));
                }
            }
        }
        let bulk = len.saturating_mul(32).min(self.chunk);
        if let Some(k) = self.free.iter().position(|&(c, s, l)| {
            !self.is_draining(c)
                && !(s == 0 && l == self.sizes[c])
                && s.next_multiple_of(align) + bulk <= s + l
        }) {
            return Some(self.take_at(k, len, align));
        }
        self.take(len, align)
    }

    pub fn chunk_for(&self, len: u64) -> u64 {
        self.chunk.max(len)
    }

    /// A new chunk of `size` units, all free: its index.
    pub fn add(&mut self, size: u64) -> usize {
        self.sizes.push(size);
        self.draining.push(false);
        self.free.push((self.sizes.len() - 1, 0, size));
        self.sizes.len() - 1
    }

    pub fn chunk_len(&self) -> usize {
        self.sizes.len()
    }

    /// `len` units in pieces, preferring `prefer_chunk` when it is non-draining and holds at least
    /// `len` free units (keeps multiple mip levels of the same reserved texture in one `ID3D12Heap`
    /// so batched `UpdateTileMappings` calls never split on a heap change), otherwise falling back
    /// to `take_pieces(len)`.
    pub fn take_pieces_prefer(&mut self, len: u64, prefer_chunk: Option<usize>) -> Option<Vec<(usize, u64, u64)>> {
        if len == 0 {
            return Some(Vec::new());
        }
        if let Some(pc) = prefer_chunk {
            if !self.is_draining(pc) {
                if let Some(k) = self.free.iter().position(|&(c, _, l)| c == pc && l >= len) {
                    let (c, s) = self.take_at(k, len, 1);
                    return Some(vec![(c, s, len)]);
                }
                let sum: u64 = self.free.iter().filter(|&&(c, _, _)| c == pc).map(|&(_, _, l)| l).sum();
                if sum >= len {
                    let (mut out, mut left) = (Vec::new(), len);
                    let mut i = self.free.iter().position(|&(c, _, _)| c == pc).unwrap();
                    while left > 0 && i < self.free.len() && self.free[i].0 == pc {
                        let (c, s, l) = self.free[i];
                        let n = l.min(left);
                        if n == l {
                            self.free.remove(i);
                        } else {
                            self.free[i] = (c, s + n, l - n);
                            i += 1;
                        }
                        out.push((c, s, n));
                        left -= n;
                    }
                    debug_assert_eq!(left, 0);
                    return Some(out);
                }
            }
        }
        self.take_pieces(len)
    }

    /// `len` units in pieces, preferring single-heap allocations from the lowest non-draining
    /// partly-used chunks first (avoiding multi-heap `UpdateTileMappings` splits while keeping
    /// wholly-free spares and high/draining chunks empty for `release_empty`). Falls back to
    /// multi-chunk spanning only when no single non-draining chunk has `len` free units.
    pub fn take_pieces(&mut self, len: u64) -> Option<Vec<(usize, u64, u64)>> {
        if len == 0 {
            return Some(Vec::new());
        }
        if self.free_now() < len {
            return None;
        }
        let is_wholly_free = |free: &[(usize, u64, u64)], sizes: &[u64], k: usize| -> bool {
            let (c, s, l) = free[k];
            s == 0 && l == sizes[c]
        };

        // Collect per-chunk free totals once so Steps 1 & 2 pack the tightest-fit (fullest)
        // non-draining partly-used chunk first (letting sparser chunks drain to empty for
        // `release_empty`) and Step 4 spans the fewest chunks (largest-free-first).
        let mut chunk_stats: Vec<(usize, usize, usize, u64, bool)> = Vec::new();
        {
            let mut idx = 0;
            while idx < self.free.len() {
                let c = self.free[idx].0;
                let start_idx = idx;
                let mut sum = 0u64;
                while idx < self.free.len() && self.free[idx].0 == c {
                    sum += self.free[idx].2;
                    idx += 1;
                }
                let wholly = idx - start_idx == 1 && is_wholly_free(&self.free, &self.sizes, start_idx);
                chunk_stats.push((c, start_idx, idx, sum, wholly));
            }
        }

        // 1. Tightest-fit (min total free) non-draining partly-used chunk with a single contiguous
        //    run >= len (1 range, 1 heap; tie-break by lowest chunk index).
        let mut best_single: Option<(u64, usize, usize)> = None; // (chunk_free_sum, chunk_id, run_idx)
        for &(c, start_idx, end_idx, sum, wholly) in &chunk_stats {
            if self.is_draining(c) || wholly || sum < len {
                continue;
            }
            if let Some(rel) = self.free[start_idx..end_idx].iter().position(|&(_, _, l)| l >= len) {
                let cand = (sum, c, start_idx + rel);
                if best_single.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                    best_single = Some(cand);
                }
            }
        }
        if let Some((_, _, k)) = best_single {
            let (c, s) = self.take_at(k, len, 1);
            return Some(vec![(c, s, len)]);
        }

        // 2. Tightest-fit (min total free >= len) non-draining partly-used chunk whose combined
        //    free runs >= len (still 1 heap = 1 UTM call; tie-break by lowest chunk index).
        let chosen_chunk = chunk_stats
            .iter()
            .filter(|&&(c, _, _, sum, wholly)| !self.is_draining(c) && !wholly && sum >= len)
            .min_by_key(|&&(c, _, _, sum, _)| (sum, c))
            .map(|&(c, ..)| c);
        if let Some(target_c) = chosen_chunk {
            let (mut out, mut left) = (Vec::new(), len);
            let mut i = self.free.iter().position(|&(c, _, _)| c == target_c).unwrap();
            while left > 0 && i < self.free.len() && self.free[i].0 == target_c {
                let (c, s, l) = self.free[i];
                let n = l.min(left);
                if n == l {
                    self.free.remove(i);
                } else {
                    self.free[i] = (c, s + n, l - n);
                    i += 1;
                }
                out.push((c, s, n));
                left -= n;
            }
            debug_assert_eq!(left, 0);
            return Some(out);
        }

        // 3. Lowest non-draining chunk (including a wholly-free spare) with a single contiguous run >= len.
        if let Some(k) = self.free.iter().position(|&(c, _, l)| !self.is_draining(c) && l >= len) {
            let (c, s) = self.take_at(k, len, 1);
            return Some(vec![(c, s, len)]);
        }

        // 4. Multi-chunk fallback: largest-free non-draining chunks first (minimizing distinct
        //    heaps / UpdateTileMappings calls), then draining chunks if needed.
        let mut non_draining_order: Vec<(u64, usize)> = chunk_stats
            .iter()
            .filter(|&&(c, ..)| !self.is_draining(c))
            .map(|&(c, _, _, sum, _)| (sum, c))
            .collect();
        non_draining_order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let (mut out, mut left) = (Vec::new(), len);
        for (_, target_c) in non_draining_order {
            if left == 0 {
                break;
            }
            let Some(mut i) = self.free.iter().position(|&(c, _, _)| c == target_c) else {
                continue;
            };
            while left > 0 && i < self.free.len() && self.free[i].0 == target_c {
                let (c, s, l) = self.free[i];
                let n = l.min(left);
                if n == l {
                    self.free.remove(i);
                } else {
                    self.free[i] = (c, s + n, l - n);
                    i += 1;
                }
                out.push((c, s, n));
                left -= n;
            }
        }
        while left > 0 {
            let (c, s, l) = self.free[0];
            if let Some(d) = self.draining.get_mut(c) {
                *d = false;
            }
            let n = l.min(left);
            if n == l {
                self.free.remove(0);
            } else {
                self.free[0] = (c, s + n, l - n);
            }
            out.push((c, s, n));
            left -= n;
        }
        Some(out)
    }

    /// Units free now.
    pub fn free_now(&self) -> u64 {
        self.free.iter().map(|r| r.2).sum()
    }

    /// Chunks wholly free, all but the lowest one, given up: their indices are returned (never
    /// used again) for their memory to be released.
    pub fn release_empty(&mut self) -> Vec<usize> {
        self.release_empties(1).into_iter().map(|e| e.0).collect()
    }

    /// Chunks wholly free, all but the lowest `keep`, given up: (index, units).
    pub fn release_empties(&mut self, keep: usize) -> Vec<(usize, u64)> {
        let all_empty: Vec<(usize, u64)> = self.free.iter().filter(|&&(c, s, l)| s == 0 && l > 0 && l == self.sizes[c]).map(|r| (r.0, r.2)).collect();
        for &(c, _) in all_empty.iter().take(keep) {
            if let Some(d) = self.draining.get_mut(c) {
                *d = false;
            }
        }
        let empty: Vec<(usize, u64)> = all_empty.into_iter().skip(keep).collect();
        for &(c, _) in &empty {
            self.free.retain(|r| r.0 != c);
            self.sizes[c] = 0;
            if let Some(d) = self.draining.get_mut(c) {
                *d = false;
            }
        }
        empty
    }

    /// Read-only preview of `compact_candidates` without mutating `self.draining` (used by
    /// `D3dCard::plan_periodic_compact` to determine which scratch shells to pre-create off-lock).
    /// Whether any chunk is currently marked `draining` and still holds live units (not yet empty).
    pub fn has_active_draining(&self, live_by_chunk: &[u64]) -> bool {
        self.has_active_draining_fn(|c| live_by_chunk.get(c).copied().unwrap_or(0))
    }

    /// Same as `has_active_draining`, querying live unit counts via a closure.
    pub fn has_active_draining_fn(&self, mut live_of: impl FnMut(usize) -> u64) -> bool {
        (0..self.sizes.len()).any(|c| {
            let live = live_of(c);
            self.sizes[c] > 0 && self.draining[c] && live > 0 && live < u64::MAX
        })
    }

    /// Read-only preview of `compact_candidates` without mutating `self.draining` (used by
    /// `D3dCard::plan_periodic_compact` to determine which scratch shells to pre-create off-lock).
    pub fn peek_compact_candidates(&self, live_by_chunk: &[u64], max_chunks: usize, max_used_quarters: u64, keep_free: u64) -> Vec<usize> {
        if max_chunks == 0 || max_used_quarters == 0 {
            return Vec::new();
        }
        let mut free_by = vec![0u64; self.sizes.len()];
        for &(c, _, l) in &self.free {
            free_by[c] += l;
        }
        let would_drain = |c: usize| -> bool {
            self.draining[c] || (self.sizes[c] > 0 && free_by[c] < self.sizes[c] && live_by_chunk.get(c).copied().unwrap_or(0) == 0)
        };
        let mut avail_free: u64 = (0..self.sizes.len())
            .filter(|&c| {
                let sz = self.sizes[c];
                sz > 0 && free_by[c] > 0 && free_by[c] < sz && !would_drain(c)
            })
            .map(|c| free_by[c])
            .sum();
        let mut chosen = Vec::new();
        let mut needed = 0u64;
        // 1. Resume already-draining chunks first so multi-slice evacuation finishes emptying
        //    sticky-draining heaps without ever unmarking them between bounded micro-slices.
        let mut draining_cands: Vec<(usize, u64)> = (0..self.sizes.len())
            .filter_map(|c| {
                let sz = self.sizes[c];
                let live = live_by_chunk.get(c).copied().unwrap_or(0);
                (sz > 0 && self.draining[c] && free_by[c] < sz && live > 0 && live < u64::MAX).then_some((c, live))
            })
            .collect();
        draining_cands.sort_unstable_by_key(|&(c, live)| (live, std::cmp::Reverse(c)));
        for (c, live) in draining_cands {
            if chosen.len() >= max_chunks {
                break;
            }
            if avail_free > 0 && needed.saturating_add(live) <= avail_free {
                needed += live;
                chosen.push(c);
            }
        }
        // 2. Pick additional sparse non-draining chunks up to `max_chunks`.
        if chosen.len() < max_chunks {
            let mut cands: Vec<(usize, u64)> = (0..self.sizes.len())
                .filter_map(|c| {
                    let sz = self.sizes[c];
                    let live = live_by_chunk.get(c).copied().unwrap_or(0);
                    (sz > 0 && !would_drain(c) && free_by[c] < sz && live > 0 && live < u64::MAX && live.saturating_mul(4) <= sz.saturating_mul(max_used_quarters)).then_some((c, live))
                })
                .collect();
            cands.sort_unstable_by_key(|&(c, live)| (live, std::cmp::Reverse(c)));
            for (c, live) in cands {
                if chosen.len() >= max_chunks {
                    break;
                }
                let lose = free_by[c];
                let next_avail = avail_free.saturating_sub(lose);
                if needed.saturating_add(live).saturating_add(keep_free) <= next_avail {
                    avail_free = next_avail;
                    needed += live;
                    chosen.push(c);
                }
            }
        }
        chosen
    }

    /// Clears the `draining` flag on `chunk` (only when destination space is completely
    /// exhausted on the first item, never on bounded micro-slice pauses).
    pub fn unmark_draining(&mut self, chunk: usize) {
        if let Some(d) = self.draining.get_mut(chunk) {
            *d = false;
        }
    }

    /// Pick up to `max_chunks` chunks to evacuate: first resumes any already-`draining` chunks
    /// with live units remaining (sticky draining across bounded micro-slices), then picks the
    /// emptiest non-draining partly-used chunks (at most `max_used_quarters / 4` of each chunk's
    /// capacity) whose live units fit into existing free space inside fuller partly-used chunks
    /// while leaving at least `keep_free` units of headroom (excluding wholly free and
    /// already-draining chunks, so compaction never ping-pongs into an empty spare or starves
    /// incoming allocations). Marks chosen chunks (and partly-used chunks with 0 live units left,
    /// waiting only on retire) as `draining` so new allocations stay out of them until they empty.
    pub fn compact_candidates(&mut self, live_by_chunk: &[u64], max_chunks: usize, max_used_quarters: u64, keep_free: u64) -> Vec<usize> {
        let mut free_by = vec![0u64; self.sizes.len()];
        for &(c, _, l) in &self.free {
            free_by[c] += l;
        }
        // Partly used chunks with 0 live mapped units are already draining via retire queues.
        for c in 0..self.sizes.len() {
            let sz = self.sizes[c];
            if sz > 0 && free_by[c] < sz && live_by_chunk.get(c).copied().unwrap_or(0) == 0 {
                self.draining[c] = true;
            }
        }
        if max_chunks == 0 || max_used_quarters == 0 {
            return Vec::new();
        }
        let mut avail_free: u64 = (0..self.sizes.len())
            .filter(|&c| {
                let sz = self.sizes[c];
                sz > 0 && free_by[c] > 0 && free_by[c] < sz && !self.draining[c]
            })
            .map(|c| free_by[c])
            .sum();
        let mut chosen = Vec::new();
        let mut needed = 0u64;
        // 1. Resume already-draining chunks first.
        let mut draining_cands: Vec<(usize, u64)> = (0..self.sizes.len())
            .filter_map(|c| {
                let sz = self.sizes[c];
                let live = live_by_chunk.get(c).copied().unwrap_or(0);
                (sz > 0 && self.draining[c] && free_by[c] < sz && live > 0 && live < u64::MAX).then_some((c, live))
            })
            .collect();
        draining_cands.sort_unstable_by_key(|&(c, live)| (live, std::cmp::Reverse(c)));
        for (c, live) in draining_cands {
            if chosen.len() >= max_chunks {
                break;
            }
            if avail_free > 0 && needed.saturating_add(live) <= avail_free {
                needed += live;
                chosen.push(c);
            }
        }
        // 2. Pick additional sparse non-draining chunks up to `max_chunks`.
        if chosen.len() < max_chunks {
            let mut cands: Vec<(usize, u64)> = (0..self.sizes.len())
                .filter_map(|c| {
                    let sz = self.sizes[c];
                    let live = live_by_chunk.get(c).copied().unwrap_or(0);
                    (sz > 0 && !self.draining[c] && free_by[c] < sz && live > 0 && live < u64::MAX && live.saturating_mul(4) <= sz.saturating_mul(max_used_quarters)).then_some((c, live))
                })
                .collect();
            cands.sort_unstable_by_key(|&(c, live)| (live, std::cmp::Reverse(c)));
            for (c, live) in cands {
                if chosen.len() >= max_chunks {
                    break;
                }
                let lose = free_by[c];
                let next_avail = avail_free.saturating_sub(lose);
                if needed.saturating_add(live).saturating_add(keep_free) <= next_avail {
                    avail_free = next_avail;
                    needed += live;
                    self.draining[c] = true;
                    chosen.push(c);
                }
            }
        }
        chosen
    }

    /// Take one 1-unit run from the **fullest** partly-used non-draining chunk outside `exclude`
    /// (smallest positive `free_by[c]`, ties broken by lowest index) so evacuated tiles top off
    /// nearly-full heaps instead of scattering across sparse low-index heaps.
    pub fn take_one_for_compact(&mut self, exclude: &[usize]) -> Option<(usize, u64)> {
        let mut free_by = vec![0u64; self.sizes.len()];
        for &(c, _, l) in &self.free {
            free_by[c] += l;
        }
        let target = (0..self.sizes.len())
            .filter(|&c| {
                let sz = self.sizes[c];
                sz > 0 && free_by[c] > 0 && free_by[c] < sz && !self.is_draining(c) && !exclude.contains(&c)
            })
            .min_by_key(|&c| (free_by[c], c))?;
        let k = self.free.iter().position(|&(c, _, l)| c == target && l >= 1)?;
        Some(self.take_at(k, 1, 1))
    }

    /// Take `len` units in pieces from the **fullest** partly-used non-draining chunks outside
    /// `exclude` (ascending `free_by[c] > 0`, ties broken by lowest index) for texture subresource
    /// compaction. Returns `None` without mutating `self.free` if insufficient.
    pub fn take_pieces_for_compact(&mut self, len: u64, exclude: &[usize]) -> Option<Vec<(usize, u64, u64)>> {
        if len == 0 {
            return Some(Vec::new());
        }
        let mut free_by = vec![0u64; self.sizes.len()];
        for &(c, _, l) in &self.free {
            free_by[c] += l;
        }
        let mut chunks: Vec<(u64, usize)> = (0..self.sizes.len())
            .filter_map(|c| {
                let sz = self.sizes[c];
                (sz > 0 && free_by[c] > 0 && free_by[c] < sz && !self.is_draining(c) && !exclude.contains(&c))
                    .then_some((free_by[c], c))
            })
            .collect();
        let avail: u64 = chunks.iter().map(|&(f, _)| f).sum();
        if avail < len {
            return None;
        }
        chunks.sort_unstable();
        let (mut out, mut left) = (Vec::new(), len);
        for (_, target_c) in chunks {
            if left == 0 {
                break;
            }
            let Some(mut i) = self.free.iter().position(|&(c, _, _)| c == target_c) else { continue };
            while left > 0 && i < self.free.len() && self.free[i].0 == target_c {
                let (c, s, l) = self.free[i];
                let n = l.min(left);
                if n == l {
                    self.free.remove(i);
                } else {
                    self.free[i] = (c, s + n, l - n);
                    i += 1;
                }
                out.push((c, s, n));
                left -= n;
            }
        }
        debug_assert_eq!(left, 0);
        Some(out)
    }

    /// A run given back; merged with the free runs beside it.
    pub fn give(&mut self, chunk: usize, start: u64, len: u64) {
        let k = self.free.partition_point(|&(c, s, _)| (c, s) < (chunk, start));
        self.free.insert(k, (chunk, start, len));
        if k + 1 < self.free.len() && self.free[k + 1].0 == chunk && start + len == self.free[k + 1].1 {
            self.free[k].2 += self.free.remove(k + 1).2;
        }
        if k > 0 && self.free[k - 1].0 == chunk && self.free[k - 1].1 + self.free[k - 1].2 == start {
            self.free[k - 1].2 += self.free.remove(k).2;
        }
    }

    /// Chunks not given up, and of them wholly free.
    pub fn chunk_counts(&self) -> (usize, usize) {
        let held = self.sizes.iter().filter(|&&n| n > 0).count();
        let empty = self.free.iter().filter(|&&(c, s, l)| s == 0 && l > 0 && l == self.sizes[c]).count();
        (held, empty)
    }

    /// Units in the chunks not given up.
    pub fn held(&self) -> u64 {
        self.sizes.iter().sum()
    }

    /// How full the chunks not given up are: what could come back if their runs lay together.
    pub fn fill(&self) -> Fill {
        let mut free = vec![0u64; self.sizes.len()];
        for &(c, _, l) in &self.free {
            free[c] += l;
        }
        let mut f = Fill::default();
        for (&size, &free) in self.sizes.iter().zip(&free).filter(|(&size, _)| size > 0) {
            if free == size {
                f.empty += 1;
                f.empty_units += size;
            } else {
                f.partly_free += free;
                // Used share in quarters: under 1/4, under 1/2, under 3/4, the rest.
                f.quarters[(((size - free) * 4 / size) as usize).min(3)] += 1;
            }
        }
        f
    }

    /// Units free in all chunks (tests).
    #[cfg(test)]
    pub fn free_units(&self) -> u64 {
        self.free.iter().map(|r| r.2).sum()
    }

    /// Units in all chunks.
    #[cfg(test)]
    pub fn total(&self) -> u64 {
        self.sizes.iter().sum()
    }
}

/// `Runs::fill`: the chunks held, by how full they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    /// Chunks wholly free, and their units (these can be released as they are).
    pub empty: usize,
    pub empty_units: u64,
    /// Units free inside chunks that are not wholly free (held, unused, not releasable).
    pub partly_free: u64,
    /// The other chunks by used share: under a quarter, under a half, under three quarters, the rest.
    pub quarters: [usize; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Free space inside chunks that still hold a run is told apart from wholly free chunks, and
    /// the chunks are sorted by how much of them is used; a chunk given up is in neither.
    #[test]
    fn the_fill_tells_free_space_in_used_chunks_from_empty_chunks() {
        let mut r = Runs::new(100);
        assert_eq!(r.fill(), Fill::default());
        let (a, b, c, d) = (r.add(100), r.add(100), r.add(100), r.add(40));
        assert_eq!(r.take(10, 1), Some((a, 0)), "a: 10 of 100 used");
        r.free.retain(|x| x.0 != b);
        r.free.push((b, 0, 40));
        r.free.sort_unstable();
        let f = r.fill();
        assert_eq!(f, Fill { empty: 2, empty_units: 140, partly_free: 90 + 40, quarters: [1, 0, 1, 0] }, "a under a quarter used; b 60 of 100 used; c and d empty");
        assert_eq!(r.release_empties(0), vec![(c, 100), (d, 40)]);
        assert_eq!(r.fill(), Fill { empty: 0, empty_units: 0, partly_free: 130, quarters: [1, 0, 1, 0] });
        r.give(a, 0, 10);
        assert_eq!(r.fill(), Fill { empty: 1, empty_units: 100, partly_free: 40, quarters: [0, 0, 1, 0] });
        // A full chunk is in the last quarter.
        assert_eq!(r.take(100, 1), Some((a, 0)));
        assert_eq!(r.fill().quarters, [0, 0, 1, 1]);
    }

    #[test]
    fn runs_are_taken_aligned_and_merged_when_given_back() {
        let mut r = Runs::new(100);
        assert_eq!(r.take(10, 1), None, "no chunk yet");
        let c = r.add(r.chunk_for(10));
        assert_eq!(r.take(10, 1), Some((c, 0)));
        assert_eq!(r.take(5, 16), Some((c, 16)), "aligned, the gap kept");
        assert_eq!(r.take(6, 1), Some((c, 10)), "the gap is used");
        assert_eq!(r.free_units(), 100 - 21);
        assert_eq!(r.take(200, 1), None);
        let big = r.add(r.chunk_for(200));
        assert_eq!(r.take(200, 1), Some((big, 0)), "a request larger than a chunk gets its own");
        r.give(c, 10, 6);
        r.give(c, 0, 10);
        r.give(c, 16, 5);
        r.give(big, 0, 200);
        assert_eq!(r.free_units(), r.total(), "every run back");
        assert_eq!(r.take(100, 1), Some((c, 0)), "merged into one run again");
    }

    /// Pieces come from the lowest chunks first; chunks left wholly free are given up but one.
    #[test]
    fn pieces_fill_low_chunks_and_empty_chunks_are_given_up() {
        let mut r = Runs::new(10);
        let a = r.add(10);
        let b = r.add(10);
        let c = r.add(10);
        assert_eq!(r.take_pieces(31), None, "more than is free");
        let p = r.take_pieces(15).unwrap();
        assert_eq!(p, vec![(a, 0, 10), (b, 0, 5)]);
        // Chunk `c` has a contiguous 10-unit run, so an 8-unit request avoids splitting across `b` and `c`.
        let q = r.take_pieces(8).unwrap();
        assert_eq!(q, vec![(c, 0, 8)], "single-heap contiguous preferred over splitting b+c");
        // Now `b` has 5 free and `c` has 2 free; a 6-unit request must span both chunks.
        let s = r.take_pieces(6).unwrap();
        assert_eq!(s, vec![(b, 5, 5), (c, 8, 1)], "fallback spans chunks when no single chunk fits");
        for &(k, st, n) in p.iter().chain(&q).chain(&s) {
            r.give(k, st, n);
        }
        assert_eq!(r.release_empty(), vec![b, c], "the lowest empty chunk kept");
        assert_eq!(r.free_now(), 10);
        assert_eq!(r.take_pieces(10).unwrap(), vec![(a, 0, 10)]);
    }

    #[test]
    fn take_prefers_partly_used_chunk_over_wholly_free_spare() {
        let mut r = Runs::new(16);
        let (c0, c1) = (r.add(16), r.add(16));
        // Dirty c1 while leaving lower-indexed c0 wholly free (simulates c0 emptying out).
        assert_eq!(r.take(16, 1), Some((c0, 0)));
        assert_eq!(r.take(4, 1), Some((c1, 0)));
        r.give(c0, 0, 16);
        // Next take must pack into partly-used c1 rather than dirtying wholly-free spare c0.
        assert_eq!(r.take(4, 1), Some((c1, 4)));
        assert_eq!(r.release_empties(0), vec![(c0, 16)], "wholly-free spare c0 stayed empty");
    }

    #[test]
    fn take_pieces_prefers_single_partly_used_heap_over_wholly_free_spare() {
        let mut r = Runs::new(16);
        let (c0, c1) = (r.add(16), r.add(16));
        // Fragment c0 into [0..4) free, [4..6) used, [6..12) free, [12..16) used -> 10 free total in 2 runs.
        assert_eq!(r.take(16, 1), Some((c0, 0)));
        r.give(c0, 0, 4);
        r.give(c0, 6, 6);
        // c1 is wholly free (16 tiles). Request 8 tiles: should combine c0's two runs (1 heap!) rather
        // than dirtying wholly-free spare c1.
        let got = r.take_pieces(8).unwrap();
        assert_eq!(got, vec![(c0, 0, 4), (c0, 6, 4)], "multi-run in partly-used c0 keeps spare c1 empty");
        assert_eq!(r.release_empties(0), vec![(c1, 16)], "spare c1 stayed wholly free");
    }

    #[test]
    fn take_pieces_prefer_keeps_same_texture_mips_in_one_heap_unless_draining_or_full() {
        let mut r = Runs::new(16);
        let (c0, c1) = (r.add(16), r.add(16));
        // Make c0 partly used (8 free) and c1 partly used (10 free, fragmented 4 + 6).
        assert_eq!(r.take(8, 1), Some((c0, 0)));
        assert_eq!(r.take(16, 1), Some((c1, 0)));
        r.give(c1, 0, 4);
        r.give(c1, 6, 6);
        // Without preference, take_pieces(5) picks c0 (lowest partly-used). With prefer=Some(c1),
        // it stays in c1 so another mip of the same texture lands in the same ID3D12Heap.
        assert_eq!(r.take_pieces_prefer(5, Some(c1)).unwrap(), vec![(c1, 6, 5)]);
        // Remaining in c1 is 4 + 1 = 5 tiles across two runs: prefer=Some(c1) combines them in c1.
        assert_eq!(r.take_pieces_prefer(5, Some(c1)).unwrap(), vec![(c1, 0, 4), (c1, 11, 1)]);
        // Now c1 is full; prefer=Some(c1) falls back cleanly to c0.
        assert_eq!(r.take_pieces_prefer(4, Some(c1)).unwrap(), vec![(c0, 8, 4)]);
        // Give c1 6 tiles back, mark c1 draining: prefer=Some(c1) must respect draining and use c0.
        r.give(c1, 0, 6);
        r.draining[c1] = true;
        assert_eq!(r.take_pieces_prefer(4, Some(c1)).unwrap(), vec![(c0, 12, 4)]);
    }

    /// Compaction chooses the emptiest partly used chunks (highest index on ties) whose live tiles
    /// fit into fuller partly used chunks, never into a wholly free spare, and keeps new takes out
    /// of draining chunks while fuller chunks have room.
    #[test]
    fn compact_candidates_picks_emptiest_chunks_that_fit_in_fuller_ones() {
        let mut r = Runs::new(100);
        let (c0, c1, c2, c3) = (r.add(100), r.add(100), r.add(100), r.add(100));
        // c0: wholly free spare (0 live). c1: 60 live (40 free). c2: 15 live (85 free). c3: 20 live (80 free).
        assert_eq!(r.take(60, 1), Some((c0, 0)));
        // Swap so c0 is the wholly-free spare and c1..c3 are partly used:
        r.give(c0, 0, 60);
        r.free.retain(|x| x.0 == c0);
        r.free.push((c1, 60, 40));
        r.free.push((c2, 15, 85));
        r.free.push((c3, 20, 80));
        r.free.sort_unstable();

        // Live tiles in c2 (15) + c3 (20) = 35 <= c1's 40 free tiles! c0 (wholly free) is ignored.
        // With keep_free = 20, only c2 (15 + 20 <= 40) fits; with keep_free = 0, c3 also fits.
        let live = [0, 60, 15, 20];
        let first = r.compact_candidates(&live, 4, 2, 20);
        assert_eq!(first, vec![c2], "keep_free=20 leaves 25 free in c1, so c3 (20) waits");
        r.draining[c2] = false;
        let chosen = r.compact_candidates(&live, 4, 2, 0);
        assert_eq!(chosen, vec![c2, c3], "c2 (15 live) then c3 (20 live) fit inside c1's 40 free; c1 (60 > 50%) is excluded by max_used_quarters=2");

        // Destination takes land in c1 (60..95), never in c0 (wholly free) or draining c2/c3.
        let moved2 = r.take_pieces_for_compact(15, &chosen).unwrap();
        let moved3 = r.take_pieces_for_compact(20, &chosen).unwrap();
        assert_eq!(moved2, vec![(c1, 60, 15)]);
        assert_eq!(moved3, vec![(c1, 75, 20)]);

        // A normal take while c2 and c3 are draining packs partly-used c1 first (preserving spare c0),
        // then falls back to c0 once c1 is full — avoiding draining c2 and c3 in both cases.
        assert_eq!(r.take(5, 1), Some((c1, 95)));
        assert_eq!(r.take(5, 1), Some((c0, 0)));

        // Once c2 and c3's retired runs return, both become wholly free and are released.
        r.give(c2, 0, 15);
        r.give(c3, 0, 20);
        assert_eq!(r.release_empties(0), vec![(c2, 100), (c3, 100)]);

        // With only one partly used chunk left (c1: 95 used, 5 free), no further chunk can empty.
        r.give(c0, 0, 5); // c0 wholly free again
        r.give(c1, 95, 5); // c1 back to 95 used, 5 free
        assert!(r.compact_candidates(&[0, 95, 0, 0], 4, 3, 0).is_empty(), "never ping-pongs into empty spare c0");
    }

    #[test]
    fn take_prefer_sticks_to_preferred_chunk_and_picks_roomy_chunk_on_switch() {
        let mut r = Runs::new(100);
        let (c0, c1, _c2) = (r.add(100), r.add(100), r.add(100));
        // c0: 99 used (only 1 free tile hole). c1: 50 used (50 contiguous free tiles). c2: wholly free spare.
        assert_eq!(r.take(99, 1), Some((c0, 0)));
        assert_eq!(r.take(50, 1), Some((c1, 0)));

        // Without preference, switching picks c1 (50 free >= 32) instead of c0's 1-tile crumb or wholly-free c2.
        let (picked, s0) = r.take_prefer(1, 1, None).unwrap();
        assert_eq!((picked, s0), (c1, 50));

        // Subsequent calls with prefer=Some(c1) stay inside c1 contiguously.
        for expected in 51..55 {
            assert_eq!(r.take_prefer(1, 1, Some(c1)), Some((c1, expected)));
        }

        // If c1 is marked draining, take_prefer respects draining and falls back cleanly.
        r.draining[c1] = true;
        assert_eq!(r.take_prefer(1, 1, Some(c1)), Some((c0, 99)));
    }

    /// Sticky draining: once a chunk is chosen by `compact_candidates`, subsequent passes resume
    /// it first (both `peek_compact_candidates` and `compact_candidates`) without unmarking it
    /// between micro-slices, AND destination takes (`take_one_for_compact` /
    /// `take_pieces_for_compact`) pack into the **fullest** partly-used chunks first.
    #[test]
    fn sticky_draining_resumes_first_and_compact_packs_fullest_chunks_first() {
        let mut r = Runs::new(100);
        let (c0, c1, c2, c3) = (r.add(100), r.add(100), r.add(100), r.add(100));
        // c0: 40 live (60 free), c1: 85 live (15 free, fullest!), c2: 20 live (80 free), c3: 10 live (90 free).
        r.free.clear();
        r.free.push((c0, 40, 60));
        r.free.push((c1, 85, 15));
        r.free.push((c2, 20, 80));
        r.free.push((c3, 10, 90));
        let mut live = [40u64, 85, 20, 10];

        // First slice picks c3 (10 live, emptiest) and marks it draining.
        let evac1 = r.compact_candidates(&live, 1, 2, 0);
        assert_eq!(evac1, vec![c3]);
        assert!(r.has_active_draining(&live));

        // Simulate a partial micro-slice moving 6 of c3's 10 tiles: destination MUST pack into
        // fullest chunk c1 (15 free) before touching sparser c0 (60 free) or c2 (80 free)!
        let moved = r.take_pieces_for_compact(6, &evac1).unwrap();
        assert_eq!(moved, vec![(c1, 85, 6)], "packed into fullest partly-used chunk c1");
        live[c3] -= 6; // 4 live remaining in c3
        live[c1] += 6; // c1 now 91 live (9 free)

        // Even if c2 now had fewer live tiles than c3, sticky-draining c3 MUST resume first!
        live[c2] = 2;
        assert_eq!(r.peek_compact_candidates(&live, 1, 2, 0), vec![c3], "peek resumes sticky draining c3 first");
        assert_eq!(r.compact_candidates(&live, 1, 2, 0), vec![c3], "compact resumes sticky draining c3 first");

        // Window 1-tile compact also picks fullest chunk c1 (9 free) before c0 (60 free).
        let one = r.take_one_for_compact(&[c3]).unwrap();
        assert_eq!(one, (c1, 91), "take_one_for_compact picks fullest partly-used chunk c1");
        // Taking 12 pieces spans c1's remaining 8 free first, then overflows into next-fullest c0!
        let span = r.take_pieces_for_compact(12, &[c3]).unwrap();
        assert_eq!(span, vec![(c1, 92, 8), (c0, 40, 4)], "tops off c1 completely before touching c0");
    }

    #[test]
    fn take_pieces_packs_tightest_fit_partly_used_and_spans_largest_free_first() {
        let mut r = Runs::new(100);
        let (c0, c1, c2, _c3) = (r.add(100), r.add(100), r.add(100), r.add(100));
        // c0: 40 free (60 used); c1: 15 free (85 used, tightest fit!); c2: 70 free (30 used); c3: wholly free spare.
        r.free.clear();
        r.free.push((c0, 60, 40));
        r.free.push((c1, 85, 15));
        r.free.push((c2, 30, 70));
        r.free.push((_c3, 0, 100));

        // Step 1: 10 units fits in c1 (15 free < 40 < 70), packing the fullest partly-used chunk first.
        assert_eq!(r.take_pieces(10), Some(vec![(c1, 85, 10)]));
        // Step 2 (split runs within one chunk): c1 has 5 free; c0 has 10+12=22 free (neither >= 20),
        // and c2 has 15+15=30 free (neither >= 20). Taking 20 picks tighter-fit c0 (22 free < 30 free).
        r.free.clear();
        r.free.push((c0, 10, 10));
        r.free.push((c0, 30, 12));
        r.free.push((c1, 95, 5));
        r.free.push((c2, 10, 15));
        r.free.push((c2, 30, 15));
        assert_eq!(r.take_pieces(20), Some(vec![(c0, 10, 10), (c0, 30, 10)]));

        // Step 4 (multi-chunk fallback): c0 has 2 free, c1 has 5 free, c2 has 30 free.
        // Taking 34 spans largest-free first: c2 (30) + c1 (4), skipping tiny c0!
        assert_eq!(r.take_pieces(34), Some(vec![(c2, 10, 15), (c2, 30, 15), (c1, 95, 4)]));
    }
}
