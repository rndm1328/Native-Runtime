//! Tracks game buffer address spans written by the card (unordered-access buffer views, root
//! unordered-access binds, buffer copy destinations, and GPU query/timestamp resolves), forwards
//! them through `host::GPU_WRITE_HOOK` when `mem`'s working-set detector is enabled, and tallies
//! distinct GPU-written buffer ranges per PC memory class when `VICTORY_BUF_WRITE_CENSUS=1` or
//! `VICTORY_BUF_READ_DETECT=1`.

use std::collections::BTreeMap;
use std::sync::{Mutex, Once, OnceLock};

pub(crate) const KIND_UAV_VIEW: u8 = 0;
pub(crate) const KIND_ROOT_UAV: u8 = 1;
pub(crate) const KIND_BUFFER_COPY: u8 = 2;
pub(crate) const KIND_QUERY_RESOLVE: u8 = 3;

static HITS: [host::Counter; 4] = [
    host::Counter::new("gfx: GPU buffer-write sites hit: unordered-access views"),
    host::Counter::new("gfx: GPU buffer-write sites hit: root unordered-access binds"),
    host::Counter::new("gfx: GPU buffer-write sites hit: buffer copy destinations"),
    host::Counter::new("gfx: GPU buffer-write sites hit: query and timestamp resolves"),
];

static DECLARED_BYTES: [host::Counter; 4] = [
    host::Counter::new("gfx: GPU buffer-write declared bytes: unordered-access views"),
    host::Counter::new("gfx: GPU buffer-write declared bytes: root unordered-access binds"),
    host::Counter::new("gfx: GPU buffer-write declared bytes: buffer copy destinations"),
    host::Counter::new("gfx: GPU buffer-write declared bytes: query and timestamp resolves"),
];

const BUCKET_NAMES: [&str; 8] = [
    "coherent pool",
    "write-only pool",
    "write-only placeholder area",
    "graphics read-write commit",
    "write-only commit, uncached",
    "graphics heap",
    "streaming pool view",
    "other / outside known regions",
];

const GAUGE_MB: [&str; 8] = [
    "gfx: GPU-written PC buffer bytes (distinct ranges, coherent pool) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, write-only pool) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, write-only placeholder area) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, graphics read-write commit) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, write-only commit, uncached) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, graphics heap) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, streaming pool view) MB",
    "gfx: GPU-written PC buffer bytes (distinct ranges, other) MB",
];

const GAUGE_RANGES: [&str; 8] = [
    "gfx: GPU-written PC buffer distinct ranges (coherent pool)",
    "gfx: GPU-written PC buffer distinct ranges (write-only pool)",
    "gfx: GPU-written PC buffer distinct ranges (write-only placeholder area)",
    "gfx: GPU-written PC buffer distinct ranges (graphics read-write commit)",
    "gfx: GPU-written PC buffer distinct ranges (write-only commit, uncached)",
    "gfx: GPU-written PC buffer distinct ranges (graphics heap)",
    "gfx: GPU-written PC buffer distinct ranges (streaming pool view)",
    "gfx: GPU-written PC buffer distinct ranges (other)",
];

const MAX_RANGES_PER_BUCKET: usize = 65_536;

#[derive(Default)]
struct Bucket {
    hits: u64,
    declared_bytes: u64,
    by_kind: [u64; 4],
    ranges: BTreeMap<u64, u64>,
    union_bytes: u64,
}

static CENSUS: [Mutex<Option<Bucket>>; 8] = [const { Mutex::new(None) }; 8];
static REGISTER_WRITE: Once = Once::new();

#[inline]
fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_BUF_WRITE_CENSUS").as_deref() == Ok("1")
            || std::env::var("VICTORY_BUF_READ_DETECT").as_deref() == Ok("1")
    })
}

fn bucket_of(what: &str) -> usize {
    match what {
        "coherent pool" => 0,
        "write-only pool" => 1,
        "write-only placeholder area" => 2,
        "graphics read-write commit" => 3,
        "write-only commit, uncached" => 4,
        s if s.starts_with("graphics heap") => 5,
        "streaming pool view" => 6,
        _ => 7,
    }
}

/// Exact union byte coverage across sorted start addresses `[va, va + len)`.
fn union_bytes(ranges: &BTreeMap<u64, u64>) -> u64 {
    let (mut end, mut total) = (0u64, 0u64);
    for (&va, &len) in ranges {
        let hi = va.saturating_add(len);
        let lo = va.max(end);
        if hi > lo {
            total += hi - lo;
        }
        end = end.max(hi);
    }
    total
}

fn insert_range(b: &mut Bucket, va: u64, len: u64) -> bool {
    let span = len.max(4);
    if let Some(cur) = b.ranges.get_mut(&va) {
        if span > *cur {
            *cur = span;
            b.union_bytes = union_bytes(&b.ranges);
            return true;
        }
        return false;
    }
    if b.ranges.len() >= MAX_RANGES_PER_BUCKET {
        return false;
    }
    b.ranges.insert(va, span);
    b.union_bytes = union_bytes(&b.ranges);
    true
}

fn note_census(va: u64, len: u64, kind: u8) {
    REGISTER_WRITE.call_once(|| host::on_write(write_report));
    let idx = mem::region_at(va as usize).map_or(7, |r| bucket_of(r.what));
    let (changed, union_b, count) = {
        let mut g = CENSUS[idx].lock().unwrap_or_else(|e| e.into_inner());
        let b = g.get_or_insert_with(Bucket::default);
        b.hits += 1;
        b.declared_bytes = b.declared_bytes.saturating_add(len);
        b.by_kind[(kind as usize) & 3] += 1;
        let changed = insert_range(b, va, len);
        (changed, b.union_bytes, b.ranges.len())
    };
    if changed {
        host::meter::gauge(GAUGE_MB[idx], (union_b >> 20) as f64);
        host::meter::gauge(GAUGE_RANGES[idx], count as f64);
    }
}

fn write_report() {
    for (idx, name) in BUCKET_NAMES.iter().enumerate() {
        let g = CENSUS[idx].lock().unwrap_or_else(|e| e.into_inner());
        let Some(b) = g.as_ref().filter(|b| b.hits > 0) else { continue };
        host::log!(
            "gfx: GPU-written buffers [{name}]: {} distinct ranges, {:.2} MiB union ({} hits: uav_view={}, root_uav={}, copy={}, resolve={}; {:.2} MiB declared)",
            b.ranges.len(),
            b.union_bytes as f64 / (1024.0 * 1024.0),
            b.hits,
            b.by_kind[0],
            b.by_kind[1],
            b.by_kind[2],
            b.by_kind[3],
            b.declared_bytes as f64 / (1024.0 * 1024.0),
        );
    }
}

/// Record a GPU buffer write targeting `[va, va + len)` of `kind` (`0..=3`).
#[inline]
pub(crate) fn record(va: u64, len: u64, kind: u8) {
    if va == 0 {
        return;
    }
    let k = (kind as usize) & 3;
    HITS[k].hit();
    if len != 0 {
        DECLARED_BYTES[k].add(len);
    }
    if let Some(&f) = host::GPU_WRITE_HOOK.get() {
        f(va, len, kind);
    }
    if census_on() {
        note_census(va, len, kind);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_bytes_merges_overlaps_and_widened_spans() {
        let mut b = Bucket::default();
        assert!(insert_range(&mut b, 0x1000, 0x200));
        assert!(insert_range(&mut b, 0x1100, 0x300)); // overlaps [0x1000, 0x1200) -> [0x1000, 0x1400)
        assert!(insert_range(&mut b, 0x2000, 0x100)); // disjoint -> +0x100
        assert!(!insert_range(&mut b, 0x1000, 0x100)); // narrower duplicate at same start: unchanged
        assert_eq!(b.union_bytes, 0x500);
        assert!(insert_range(&mut b, 0x1000, 0x1200)); // widens [0x1000, 0x2200), absorbing 0x2000..0x2100
        assert_eq!(b.union_bytes, 0x1200);
        assert_eq!(b.ranges.len(), 3);
    }

    #[test]
    fn record_counts_by_kind_and_classified_buckets() {
        assert_eq!(bucket_of("coherent pool"), 0);
        assert_eq!(bucket_of("write-only pool"), 1);
        assert_eq!(bucket_of("write-only placeholder area"), 2);
        assert_eq!(bucket_of("graphics read-write commit"), 3);
        assert_eq!(bucket_of("graphics heap part (cached)"), 5);
        assert_eq!(bucket_of("unknown"), 7);

        let before_hits: [u64; 4] = std::array::from_fn(|i| HITS[i].get());
        let before_bytes: [u64; 4] = std::array::from_fn(|i| DECLARED_BYTES[i].get());

        record(0, 128, KIND_UAV_VIEW); // zero VA ignored
        record(0x3_0000_0000, 256, KIND_UAV_VIEW);
        record(0x3_0000_1000, 512, KIND_ROOT_UAV);
        record(0x3_0000_2000, 1024, KIND_BUFFER_COPY);
        record(0x3_0000_3000, 16, KIND_QUERY_RESOLVE);

        assert_eq!(HITS[0].get() - before_hits[0], 1);
        assert_eq!(HITS[1].get() - before_hits[1], 1);
        assert_eq!(HITS[2].get() - before_hits[2], 1);
        assert_eq!(HITS[3].get() - before_hits[3], 1);
        assert_eq!(DECLARED_BYTES[0].get() - before_bytes[0], 256);
        assert_eq!(DECLARED_BYTES[1].get() - before_bytes[1], 512);
        assert_eq!(DECLARED_BYTES[2].get() - before_bytes[2], 1024);
        assert_eq!(DECLARED_BYTES[3].get() - before_bytes[3], 16);
    }
}
