//! Runs of units (card tiles, upload bytes) taken from chunks that are made as they are needed:
//! first fit, aligned, and given back with neighbours merged. Stream's card memory and
//! staging are sub-allocated from a few large pieces instead of made one small piece at a time.

/// Free runs over chunks: (chunk, start, length), kept in order.
pub struct Runs {
    /// The size of a new chunk (one that a larger request needs is made its size).
    chunk: u64,
    sizes: Vec<u64>,
    free: Vec<(usize, u64, u64)>,
}

impl Runs {
    pub fn new(chunk: u64) -> Runs {
        Runs { chunk, sizes: Vec::new(), free: Vec::new() }
    }

    /// A run of `len` units starting at a multiple of `align`: (chunk, start). None when no
    /// chunk has room: make one of `chunk_for(len)` units and `add` it.
    pub fn take(&mut self, len: u64, align: u64) -> Option<(usize, u64)> {
        let k = self.free.iter().position(|&(_, s, l)| s.next_multiple_of(align) + len <= s + l)?;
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
        Some((c, at))
    }

    pub fn chunk_for(&self, len: u64) -> u64 {
        self.chunk.max(len)
    }

    /// A new chunk of `size` units, all free: its index.
    pub fn add(&mut self, size: u64) -> usize {
        self.sizes.push(size);
        self.free.push((self.sizes.len() - 1, 0, size));
        self.sizes.len() - 1
    }

    /// `len` units in pieces, from the lowest chunks first (so the highest empty out and can be
    /// given up, `release_empty`): no run needs to lie in one place (a texture's tiles are
    /// mapped piece by piece). None when fewer units are free: `add` a chunk of
    /// `chunk_for(len - free_now())` and take again.
    pub fn take_pieces(&mut self, len: u64) -> Option<Vec<(usize, u64, u64)>> {
        if self.free_now() < len {
            return None;
        }
        let (mut out, mut left) = (Vec::new(), len);
        while left > 0 {
            let (c, s, l) = self.free[0];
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
        let empty: Vec<(usize, u64)> = self.free.iter().filter(|&&(c, s, l)| s == 0 && l > 0 && l == self.sizes[c]).map(|r| (r.0, r.2)).skip(keep).collect();
        for &(c, _) in &empty {
            self.free.retain(|r| r.0 != c);
            self.sizes[c] = 0;
        }
        empty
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
        let q = r.take_pieces(8).unwrap();
        assert_eq!(q, vec![(b, 5, 5), (c, 0, 3)], "split over chunks");
        for &(k, s, n) in p.iter().chain(&q) {
            r.give(k, s, n);
        }
        assert_eq!(r.release_empty(), vec![b, c], "the lowest empty chunk kept");
        assert_eq!(r.free_now(), 10);
        assert_eq!(r.take_pieces(10).unwrap(), vec![(a, 0, 10)]);
    }
}
