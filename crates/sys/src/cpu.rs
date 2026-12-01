//! The processor, as the game is told it (PLAN section 6): the physical cores, each a single
//! thread, numbered from 0; a core number in an affinity mask maps onto that physical core's
//! first logical processor (`core`, default), both SMT siblings (`VICTORY_CPU_AFFINITY=smt`),
//! or is left unpinned (`VICTORY_CPU_AFFINITY=none`). Game core bits beyond the PC's physical
//! core count fold modulo the core count so non-zero affinity requests never collapse to mask 0.

use std::sync::OnceLock;

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetLogicalProcessorInformation(buf: *mut u8, len: *mut u32) -> i32;
    fn SetThreadGroupAffinity(thread: isize, new: *const GroupAffinity, old: *mut GroupAffinity) -> i32;
    fn GetThreadGroupAffinity(thread: isize, out: *mut GroupAffinity) -> i32;
    fn SetLastError(code: u32);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GroupAffinity {
    mask: u64,
    group: u16,
    reserved: [u16; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AffinityMode {
    /// Pin each game core bit to the first logical processor of that physical core (0x5555 on 8C/16T).
    Core,
    /// Pin each game core bit to all logical processors (SMT siblings) of that physical core (0xffff on 8C/16T).
    Smt,
    /// Skip SetThreadGroupAffinity so Windows schedules game threads across all logical processors.
    None,
}

fn parse_affinity_mode(val: Option<&str>) -> AffinityMode {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("smt" | "full" | "both") => AffinityMode::Smt,
        Some("none" | "off" | "0" | "unpinned") => AffinityMode::None,
        _ => AffinityMode::Core,
    }
}

fn affinity_mode() -> AffinityMode {
    static MODE: OnceLock<AffinityMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("VICTORY_CPU_AFFINITY").ok();
        let mode = parse_affinity_mode(env.as_deref());
        let label = match mode {
            AffinityMode::Core => "core (first SMT thread per physical core)",
            AffinityMode::Smt => "smt (all SMT siblings per physical core)",
            AffinityMode::None => "none (skipping thread pinning)",
        };
        host::log!("sys: processor affinity mode: {label} (VICTORY_CPU_AFFINITY=core|smt|none)");
        mode
    })
}

/// SYSTEM_LOGICAL_PROCESSOR_INFORMATION on x64: mask, relationship, a 16-byte union.
const RECORD: usize = 32;
const RELATION_CORE: u32 = 0;

/// The PC's records and each physical core's logical processors, in Windows' order.
struct Topology {
    records: Vec<u8>,
    cores: Vec<u64>,
}

fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) };
        let mut records = vec![0u8; len as usize];
        if unsafe { GetLogicalProcessorInformation(records.as_mut_ptr(), &mut len) } == 0 {
            records.clear();
        }
        records.truncate(len as usize / RECORD * RECORD);
        let cores = records.chunks(RECORD).filter(|r| u32::from_le_bytes(r[8..12].try_into().unwrap()) == RELATION_CORE)
            .map(|r| u64::from_le_bytes(r[..8].try_into().unwrap())).collect();
        let t = Topology { records, cores };
        host::log!("sys: processor: {} physical cores told to the game as single-thread cores 0..{}", t.cores.len(), t.cores.len().saturating_sub(1));
        let _ = affinity_mode();
        t
    })
}

/// Game numbering (bit n = core n) to this PC's logical processors, folding bits `>= cores.len()`
/// onto existing physical cores so non-zero requests never become mask 0.
fn to_pc_with(cores: &[u64], mask: u64, mode: AffinityMode) -> (u64, bool) {
    if cores.is_empty() || mask == 0 {
        return (0, false);
    }
    let ncores = cores.len();
    let mut out = 0u64;
    let mut folded = false;
    let mut rem = mask;
    while rem != 0 {
        let bit = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if bit >= ncores {
            folded = true;
        }
        let c = cores[bit % ncores];
        out |= match mode {
            AffinityMode::Core => c & c.wrapping_neg(),
            AffinityMode::Smt | AffinityMode::None => c,
        };
    }
    (out, folded)
}

/// This PC's logical processors to game numbering: core n is set if any of its threads is.
fn to_game(cores: &[u64], mask: u64) -> u64 {
    cores.iter().enumerate().filter(|(n, &c)| *n < 64 && mask & c != 0).fold(0, |a, (n, _)| a | 1 << n)
}

static ASKED: host::Counter = host::Counter::new("sys: processor topology asked");
static PINNED: host::Counter = host::Counter::new("sys: thread affinities set (game cores to physical cores)");
static FOLDED: host::Counter = host::Counter::new("sys: thread affinities with out-of-range game cores folded onto PC cores");
static SKIPPED: host::Counter = host::Counter::new("sys: thread affinities skipped (VICTORY_CPU_AFFINITY=none)");

/// GetLogicalProcessorInformation: the PC's own records, every mask in game numbering and
/// every core marked single-thread.
pub(crate) unsafe extern "system" fn logical_processor_information(buf: *mut u8, len: *mut u32) -> i32 {
    ASKED.hit();
    let t = topology();
    if len.is_null() {
        SetLastError(87);
        return 0;
    }
    let need = t.records.len() as u32;
    if buf.is_null() || *len < need {
        *len = need;
        SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    for (i, r) in t.records.chunks(RECORD).enumerate() {
        let mut out: [u8; RECORD] = r.try_into().unwrap();
        let mask = u64::from_le_bytes(out[..8].try_into().unwrap());
        out[..8].copy_from_slice(&to_game(&t.cores, mask).to_le_bytes());
        if u32::from_le_bytes(out[8..12].try_into().unwrap()) == RELATION_CORE {
            out[16] = 0; // Flags: not simultaneous multithreading
        }
        std::ptr::copy_nonoverlapping(out.as_ptr(), buf.add(i * RECORD), RECORD);
    }
    *len = need;
    1
}

pub(crate) unsafe extern "system" fn set_thread_group_affinity(thread: isize, new: *const GroupAffinity, old: *mut GroupAffinity) -> i32 {
    if new.is_null() {
        return SetThreadGroupAffinity(thread, new, old);
    }
    let cores = &topology().cores;
    let mode = affinity_mode();
    let game_mask = (*new).mask;
    if mode == AffinityMode::None {
        if !old.is_null() {
            let mut prev = GroupAffinity::default();
            if GetThreadGroupAffinity(thread, &mut prev) != 0 {
                prev.mask = to_game(cores, prev.mask);
                *old = prev;
            }
        }
        if SKIPPED.hit() <= 64 {
            host::log!("sys: thread affinity game {game_mask:#x} -> unpinned (VICTORY_CPU_AFFINITY=none)");
        }
        return 1;
    }
    let mut pc = *new;
    let (pc_mask, folded) = to_pc_with(cores, game_mask, mode);
    pc.mask = pc_mask;
    if folded {
        FOLDED.hit();
    }
    if PINNED.hit() <= 64 {
        host::log!("sys: thread affinity game {game_mask:#x} -> logical processors {:#x}", pc.mask);
    }
    let r = SetThreadGroupAffinity(thread, &pc, old);
    if r != 0 && !old.is_null() {
        (*old).mask = to_game(cores, (*old).mask);
    }
    r
}

pub(crate) unsafe extern "system" fn get_thread_group_affinity(thread: isize, out: *mut GroupAffinity) -> i32 {
    let r = GetThreadGroupAffinity(thread, out);
    if r != 0 && !out.is_null() {
        (*out).mask = to_game(&topology().cores, (*out).mask);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_cores_are_physical_cores() {
        // Two threads a core: core n is logical processors 2n and 2n+1.
        let cores: Vec<u64> = (0..16).map(|n| 3u64 << (2 * n)).collect();
        assert_eq!(to_pc_with(&cores, 1 << 3, AffinityMode::Core), (1 << 6, false), "game core 3 is the first thread of core 3");
        assert_eq!(to_pc_with(&cores, 0xffff, AffinityMode::Core), (0x5555_5555, false), "all game cores: one thread each");
        assert_eq!(to_pc_with(&cores, 1 << 3, AffinityMode::Smt), (3 << 6, false), "smt mode pins both siblings of core 3");
        assert_eq!(to_pc_with(&cores, 0xffff, AffinityMode::Smt), (0xffff_ffff, false), "smt mode covers all logical processors");
        assert_eq!(to_game(&cores, 0xffff_ffff), 0xffff);
        assert_eq!(to_game(&cores, 1 << 7), 1 << 3, "the second thread of core 3 is game core 3");
    }

    #[test]
    fn out_of_range_game_cores_fold_onto_existing_cores() {
        // 8 physical cores / 16 logical processors (e.g. 9800X3D).
        let cores: Vec<u64> = (0..8).map(|n| 3u64 << (2 * n)).collect();
        // Zero mask stays zero (not silently fabricated).
        assert_eq!(to_pc_with(&cores, 0, AffinityMode::Core), (0, false));
        assert_eq!(to_pc_with(&cores, 0, AffinityMode::Smt), (0, false));
        // Game cores 8..12 (0x1f00) fold to cores 0..4 (non-zero!).
        assert_eq!(to_pc_with(&cores, 0x1f00, AffinityMode::Core), (0x0155, true));
        assert_eq!(to_pc_with(&cores, 0x1f00, AffinityMode::Smt), (0x03ff, true));
        // Game core 13 (0x2000) folds to core 5.
        assert_eq!(to_pc_with(&cores, 0x2000, AffinityMode::Core), (1 << 10, true));
        assert_eq!(to_pc_with(&cores, 0x2000, AffinityMode::Smt), (3 << 10, true));
        // Game cores 8..13 (0x3f00) fold to cores 0..5.
        assert_eq!(to_pc_with(&cores, 0x3f00, AffinityMode::Core), (0x0555, true));
        assert_eq!(to_pc_with(&cores, 0x3f00, AffinityMode::Smt), (0x0fff, true));
        // Game cores 0..13 (0x3fff) cover all 8 cores.
        assert_eq!(to_pc_with(&cores, 0x3fff, AffinityMode::Core), (0x5555, true));
        assert_eq!(to_pc_with(&cores, 0x3fff, AffinityMode::Smt), (0xffff, true));
    }

    #[test]
    fn affinity_mode_env_parsing() {
        assert_eq!(parse_affinity_mode(None), AffinityMode::Core);
        assert_eq!(parse_affinity_mode(Some("")), AffinityMode::Core);
        assert_eq!(parse_affinity_mode(Some("core")), AffinityMode::Core);
        assert_eq!(parse_affinity_mode(Some("smt")), AffinityMode::Smt);
        assert_eq!(parse_affinity_mode(Some("FULL")), AffinityMode::Smt);
        assert_eq!(parse_affinity_mode(Some("both")), AffinityMode::Smt);
        assert_eq!(parse_affinity_mode(Some("none")), AffinityMode::None);
        assert_eq!(parse_affinity_mode(Some("off")), AffinityMode::None);
        assert_eq!(parse_affinity_mode(Some("0")), AffinityMode::None);
    }

    #[test]
    fn this_pc_answers_one_single_thread_core_per_record() {
        let mut len = 0u32;
        unsafe { logical_processor_information(std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        assert_eq!(unsafe { logical_processor_information(buf.as_mut_ptr(), &mut len) }, 1);
        let cores: Vec<&[u8]> = buf.chunks(RECORD).filter(|r| r[8] == 0).collect();
        assert!(!cores.is_empty());
        for (n, r) in cores.iter().enumerate() {
            assert_eq!(u64::from_le_bytes(r[..8].try_into().unwrap()), 1 << n, "core {n} is game bit {n}");
            assert_eq!(r[16], 0, "single-thread");
        }
    }
}
