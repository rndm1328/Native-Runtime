//! The address-space census: who holds the working set that no kind's figure explains. Counts
//! only. On the resident census's thread, every few rounds, the whole address space is walked and
//! every committed run that is not mem's (not in a region mem made, not a view of a section of
//! mem's) is summed by the allocation it belongs to and by type: private memory, views of
//! sections and files, and images. One 4 KiB page in sixteen of each run is asked for residency,
//! so resident figures are estimates. The line names the largest allocations: an image or a file
//! view by its file name, a heap of the process by its number, a private allocation by its size;
//! and private allocations of one exact size together, since a holder that takes memory in equal
//! blocks shows as such a group. `VICTORY_MEM_SPACE=<rounds>` (default 3: every third resident
//! census; 0: off).

use std::collections::HashMap;
use windows::Win32::System::Memory::{GetProcessHeaps, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_IMAGE, MEM_MAPPED};
use windows::Win32::System::ProcessStatus::K32GetMappedFileNameW;
use windows::Win32::System::Threading::GetCurrentProcess;

const SYS_PAGE: usize = 4096;
/// One page asked in this many.
const EVERY: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Kind {
    Private,
    Mapped,
    Image,
}
const KINDS: [(Kind, &str); 3] = [(Kind::Private, "private"), (Kind::Mapped, "views of sections and files"), (Kind::Image, "images")];

/// A committed run of one allocation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Run {
    pub alloc: usize,
    pub base: usize,
    pub len: usize,
    pub kind: Kind,
}

/// Every committed run of the process's address space, as Windows gives them.
pub(crate) fn walk() -> Vec<Run> {
    let mut runs = Vec::new();
    let mut at = 0x1_0000usize;
    let mut m = MEMORY_BASIC_INFORMATION::default();
    while unsafe { VirtualQuery(Some(at as _), &mut m, size_of_val(&m)) } != 0 {
        if m.State == MEM_COMMIT {
            let kind = if m.Type == MEM_IMAGE { Kind::Image } else if m.Type == MEM_MAPPED { Kind::Mapped } else { Kind::Private };
            runs.push(Run { alloc: m.AllocationBase as usize, base: m.BaseAddress as usize, len: m.RegionSize, kind });
        }
        let Some(next) = (m.BaseAddress as usize).checked_add(m.RegionSize) else { break };
        at = next;
    }
    runs
}

/// `ranges` sorted and merged.
pub(crate) fn merged(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The parts of `runs` outside `mine` (sorted and merged ranges).
pub(crate) fn outside(runs: &[Run], mine: &[(usize, usize)]) -> Vec<Run> {
    let mut out = Vec::new();
    for r in runs {
        let (mut at, end) = (r.base, r.base + r.len);
        let mut i = mine.partition_point(|m| m.1 <= at);
        while at < end {
            match mine.get(i) {
                Some(&(a, b)) if a < end => {
                    if a > at {
                        out.push(Run { base: at, len: a - at, ..*r });
                    }
                    at = b.max(at);
                    i += 1;
                }
                _ => {
                    out.push(Run { base: at, len: end - at, ..*r });
                    break;
                }
            }
        }
    }
    out
}

/// The addresses to ask for a run, each with the bytes it stands for: one page in `EVERY`, the
/// first chosen by `round` so no page is always or never asked.
fn asks(r: &Run, round: u64, out: &mut Vec<(usize, u64)>) {
    let pages = r.len / SYS_PAGE;
    let mut p = (round as usize).wrapping_add(r.base / SYS_PAGE) % EVERY.min(pages.max(1));
    let mut done = 0;
    while done < pages {
        let n = EVERY.min(pages - done);
        out.push((r.base + (done + p.min(n - 1)) * SYS_PAGE, (n * SYS_PAGE) as u64));
        done += n;
        p %= EVERY;
    }
}

/// An allocation's share of the census.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Held {
    pub alloc: usize,
    pub kind: Kind,
    pub committed: u64,
    pub resident: u64,
}

/// The census's sums.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Space {
    /// By kind (as `KINDS`): committed and resident bytes.
    pub kinds: [(u64, u64); 3],
    /// Every allocation, largest resident first.
    pub held: Vec<Held>,
    /// Private allocations of one exact committed size: (size, how many, resident bytes), by
    /// resident bytes, only sizes held twice or more.
    pub groups: Vec<(u64, u32, u64)>,
    pub asked: usize,
}

/// Sum `runs` (already outside mem's own) with `valid`'s answers for the pages asked.
pub(crate) fn sum(runs: &[Run], round: u64, valid: impl Fn(&[usize]) -> Vec<bool>) -> Space {
    let mut by: HashMap<usize, Held> = HashMap::new();
    let mut ask: Vec<(usize, u64)> = Vec::new();
    let mut whose: Vec<usize> = Vec::new();
    for r in runs {
        by.entry(r.alloc).or_insert(Held { alloc: r.alloc, kind: r.kind, committed: 0, resident: 0 }).committed += r.len as u64;
        let before = ask.len();
        asks(r, round, &mut ask);
        whose.extend(std::iter::repeat_n(r.alloc, ask.len() - before));
    }
    let answers = valid(&ask.iter().map(|a| a.0).collect::<Vec<_>>());
    for ((&(_, bytes), &alloc), ok) in ask.iter().zip(&whose).zip(answers) {
        if ok {
            by.get_mut(&alloc).unwrap().resident += bytes;
        }
    }
    let mut s = Space { asked: ask.len(), ..Default::default() };
    let mut sizes: HashMap<u64, (u32, u64)> = HashMap::new();
    for h in by.values() {
        let k = &mut s.kinds[KINDS.iter().position(|k| k.0 == h.kind).unwrap()];
        k.0 += h.committed;
        k.1 += h.resident;
        if h.kind == Kind::Private {
            let g = sizes.entry(h.committed).or_default();
            g.0 += 1;
            g.1 += h.resident;
        }
    }
    s.held = by.into_values().collect();
    s.held.sort_unstable_by_key(|h| (std::cmp::Reverse(h.resident), std::cmp::Reverse(h.committed), h.alloc));
    s.groups = sizes.into_iter().filter(|g| g.1 .0 >= 2).map(|(size, (n, res))| (size, n, res)).collect();
    s.groups.sort_unstable_by_key(|g| (std::cmp::Reverse(g.2), g.0));
    s
}

impl Space {
    pub(crate) fn gauges(&self) -> Vec<(&'static str, f64)> {
        let mb = |b: u64| (b >> 20) as f64;
        vec![
            ("mem: space: private memory outside mem's regions, committed MB", mb(self.kinds[0].0)),
            ("mem: space: private memory outside mem's regions, resident MB", mb(self.kinds[0].1)),
            ("mem: space: views of sections and files outside mem's, resident MB", mb(self.kinds[1].1)),
            ("mem: space: images, resident MB", mb(self.kinds[2].1)),
        ]
    }

    /// The census in words; `name` gives what is known of an allocation beyond its type.
    pub(crate) fn lines(&self, secs: f64, ms: f64, top: usize, name: impl Fn(&Held) -> String) -> Vec<String> {
        let mb = |b: u64| b >> 20;
        let kinds: Vec<String> = KINDS.iter().zip(self.kinds).map(|(k, v)| format!("{} {} MB resident of {} committed", k.1, mb(v.1), mb(v.0))).collect();
        let mut out = vec![format!(
            "mem space at {secs:.0} s, outside mem's regions and views: {}; {} allocations ({} addresses asked, one page in {EVERY}, {ms:.0} ms)",
            kinds.join(", "),
            self.held.len(),
            self.asked
        )];
        let groups: Vec<String> = self.groups.iter().take(8).map(|&(size, n, res)| format!("{n} of {} KiB: {} MB resident of {}", size >> 10, mb(res), mb(size * n as u64))).collect();
        if !groups.is_empty() {
            out.push(format!("mem space: private allocations of one size: {}", groups.join("; ")));
        }
        let largest: Vec<String> = self.held.iter().take(top).map(|h| format!("{} MB resident of {} ({})", mb(h.resident), mb(h.committed), name(h))).collect();
        out.push(format!("mem space: largest holders: {}", largest.join("; ")));
        out
    }
}

/// What Windows knows of an allocation: an image's or a file view's file name, a heap's number
/// in the process's list, else its type and address.
fn name_of(h: &Held, heaps: &[usize]) -> String {
    let kind = KINDS.iter().find(|k| k.0 == h.kind).unwrap().1;
    if h.kind != Kind::Private {
        let mut buf = [0u16; 520];
        let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), h.alloc as _, &mut buf) } as usize;
        if n > 0 {
            let full = String::from_utf16_lossy(&buf[..n]);
            return format!("{} {}", if h.kind == Kind::Image { "image" } else { "file view" }, full.rsplit('\\').next().unwrap_or(&full));
        }
        return format!("{} at {:#x}, no file: a page-file section", if h.kind == Kind::Image { "image" } else { "view" }, h.alloc);
    }
    match heaps.iter().position(|&b| b == h.alloc) {
        Some(0) => format!("private at {:#x}: the process's default heap", h.alloc),
        Some(i) => format!("private at {:#x}: heap {i} of the process", h.alloc),
        None => format!("{kind} at {:#x}", h.alloc),
    }
}

/// The process's heaps (their handles are their first addresses), the default heap first.
fn heaps() -> Vec<usize> {
    let mut h = vec![windows::Win32::Foundation::HANDLE::default(); 256];
    let n = unsafe { GetProcessHeaps(&mut h) } as usize;
    h.truncate(n.min(256));
    h.into_iter().map(|h| h.0 as usize).collect()
}

/// mem's own ranges: the regions it made, the views of its sections, its own views of them, and
/// the views of its own that sections are opened at for the card (`opened::report` gives those
/// their own figure: before, the census listed them as page-file sections of some other holder).
fn mine() -> Vec<(usize, usize)> {
    let mut r: Vec<(usize, usize)> = crate::regions().iter().map(|r| (r.base, r.base + r.size)).collect();
    r.extend(crate::pages::views_snapshot().into_iter().map(|(va, len, _, _)| (va, va + len)));
    r.extend(crate::state().pages.own_views().into_iter().map(|(_, va, pages)| (va, va + pages as usize * crate::PAGE)));
    r.extend(crate::homes::opened_views().into_iter().map(|(va, len)| (va, va + len)));
    merged(r)
}

/// How many resident censuses apart (0: never).
pub(crate) fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_MEM_SPACE").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

static CENSUSES: host::Counter = host::Counter::new("mem: space censuses taken");
static CENSUS_MS: host::Counter = host::Counter::new("mem: space census, milliseconds walking and asking (the resident census's thread)");

/// Inspect one allocation's full reservation (`MEM_COMMIT` + `MEM_RESERVE` + `PAGE_GUARD`) from `alloc`
/// so equal-size private groups show whether they are e.g. 16 MiB reserves with uncommitted/guard pages.
fn alloc_shape(alloc: usize) -> String {
    use windows::Win32::System::Memory::{MEM_FREE, PAGE_GUARD};
    let mut at = alloc;
    let (mut reserved, mut guard) = (0usize, false);
    let mut m = MEMORY_BASIC_INFORMATION::default();
    while unsafe { VirtualQuery(Some(at as _), &mut m, size_of_val(&m)) } != 0 {
        if m.State == MEM_FREE || m.AllocationBase as usize != alloc {
            break;
        }
        reserved += m.RegionSize;
        if m.Protect.0 & PAGE_GUARD.0 != 0 {
            guard = true;
        }
        let Some(next) = (m.BaseAddress as usize).checked_add(m.RegionSize) else { break };
        at = next;
    }
    format!("reserve {} KiB{}", reserved >> 10, if guard { ", guard" } else { "" })
}

/// One census: walked, asked, its gauges set and its lines logged.
pub(crate) fn census(round: u64) {
    let t = std::time::Instant::now();
    let runs = outside(&walk(), &mine());
    let s = sum(&runs, round, crate::resident::in_working_set);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    CENSUSES.hit();
    CENSUS_MS.add(ms as u64);
    for (name, v) in s.gauges() {
        host::meter::gauge(name, v);
    }
    let heaps = heaps();
    for line in s.lines(host::meter::since_launch(), ms, 24, |h| name_of(h, &heaps)) {
        host::log!("{line}");
    }
    if !s.groups.is_empty() {
        let shapes: Vec<String> = s
            .groups
            .iter()
            .take(6)
            .filter_map(|&(size, n, _)| {
                let sample = s.held.iter().find(|h| h.kind == Kind::Private && h.committed == size)?;
                Some(format!("{n} x {} KiB ({}, {})", size >> 10, alloc_shape(sample.alloc), name_of(sample, &heaps)))
            })
            .collect();
        if !shapes.is_empty() {
            host::log!("mem space: private group shapes: {}", shapes.join("; "));
        }
    }
    crate::opened::report();
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    /// What is mem's is cut out of the runs, whole or in part; the rest is summed by allocation and
    /// type, with the pages asked standing for their sixteen, and equal private sizes grouped.
    #[test]
    fn runs_outside_mems_ranges_are_summed_by_allocation() {
        let p = SYS_PAGE;
        let run = |alloc: usize, base: usize, pages: usize, kind| Run { alloc, base, len: pages * p, kind };
        let runs = [
            run(0x10_0000, 0x10_0000, 64, Kind::Private),
            run(0x10_0000, 0x15_0000, 16, Kind::Private),
            run(0x20_0000, 0x20_0000, 80, Kind::Private),
            run(0x30_0000, 0x30_0000, 32, Kind::Mapped),
            run(0x40_0000, 0x40_0000, 48, Kind::Image),
            run(0x50_0000, 0x50_0000, 80, Kind::Private),
        ];
        assert_eq!(merged(vec![(9, 12), (1, 3), (2, 5), (5, 6)]), [(1, 6), (9, 12)]);
        // mem's: all of the mapped run, the middle 16 pages of the image, and ranges elsewhere.
        let mine = merged(vec![(0x1000, 0x2000), (0x30_0000, 0x30_0000 + 32 * p), (0x40_0000 + 16 * p, 0x40_0000 + 32 * p), (0x90_0000, 0x91_0000)]);
        let out = outside(&runs, &mine);
        assert_eq!(out.len(), 6, "the mapped run is gone and the image is in two parts");
        assert_eq!((out[3], out[4]), (run(0x40_0000, 0x40_0000, 16, Kind::Image), run(0x40_0000, 0x40_0000 + 32 * p, 16, Kind::Image)));
        // Resident: everything below 0x20_0000 + 32 pages, and the image's first part.
        let valid = |a: &[usize]| a.iter().map(|&a| a < 0x20_0000 + 32 * p || (0x40_0000..0x40_0000 + 16 * p).contains(&a)).collect();
        for round in 0..20 {
            let s = sum(&out, round, valid);
            let b = |pages: usize| (pages * p) as u64;
            assert_eq!(s.kinds, [(b(240), b(112)), (0, 0), (b(32), b(16))], "round {round}");
            assert_eq!(s.asked, 4 + 1 + 5 + 1 + 1 + 5);
            assert_eq!(s.held[0], Held { alloc: 0x10_0000, kind: Kind::Private, committed: b(80), resident: b(80) });
            assert_eq!(s.held[1], Held { alloc: 0x20_0000, kind: Kind::Private, committed: b(80), resident: b(32) });
            assert_eq!(s.groups, [(b(80), 3, b(112))], "three private allocations of one size");
            let lines = s.lines(60.0, 1.0, 2, |h| format!("{:#x}", h.alloc));
            assert!(lines[0].starts_with("mem space at 60 s, outside mem's regions and views: private 0 MB resident of 0 committed"), "{}", lines[0]);
            assert!(lines[1].contains("3 of 320 KiB") && lines[2].ends_with("(0x200000)"), "{lines:?}");
        }
    }

    /// Windows' own answers: a fresh private allocation is found by the walk, with its commit and,
    /// to the census's sixteenth, the half of it that was touched.
    #[test]
    fn a_private_allocation_is_found_with_its_resident_share() {
        let len = 8 << 20;
        let base = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for at in (base..base + len / 2).step_by(SYS_PAGE) {
            unsafe { std::ptr::write_volatile(at as *mut u8, 1) };
        }
        let runs: Vec<Run> = walk().into_iter().filter(|r| r.alloc == base).collect();
        assert_eq!(runs.iter().map(|r| r.len).sum::<usize>(), len);
        assert!(runs.iter().all(|r| r.kind == Kind::Private));
        for round in 0..3 {
            let s = sum(&runs, round, crate::resident::in_working_set);
            assert_eq!(s.held.len(), 1);
            assert_eq!((s.held[0].committed, s.held[0].resident), (len as u64, len as u64 / 2), "round {round}");
        }
        assert_eq!(name_of(&Held { alloc: base, kind: Kind::Private, committed: 0, resident: 0 }, &heaps()), format!("private at {base:#x}"));
        assert!(heaps().len() >= 1);
        // The walk sees this test's own image, by name.
        let image = walk().into_iter().find(|r| r.kind == Kind::Image).expect("an image");
        assert!(name_of(&Held { alloc: image.alloc, kind: Kind::Image, committed: 0, resident: 0 }, &[]).starts_with("image "));
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    /// Hardware probe (M7 step 2): measures exact private VA allocations and DXGI shared memory
    /// deltas made by the hardware driver (`amdxc64.dll`) for command allocators, command lists,
    /// and 64 MiB DEFAULT tile heaps.
    #[test]
    #[ignore]
    fn card_driver_private_allocation_shapes() {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::*;
        let _serial = crate::serial();
        let dev = crate::card::probe::device(false);
        let luid = unsafe { dev.GetAdapterLuid() };
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
        let adapter: IDXGIAdapter3 = unsafe { factory.EnumAdapterByLuid(luid) }.unwrap();
        let shared_kb = || {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut info) }.unwrap();
            info.CurrentUsage >> 10
        };
        let snapshot = || -> std::collections::HashMap<usize, u64> {
            let s = sum(&walk(), 0, |_| Vec::new());
            s.held.into_iter().filter(|h| h.kind == Kind::Private).map(|h| (h.alloc, h.committed)).collect()
        };
        let diff = |before: &std::collections::HashMap<usize, u64>, after: &std::collections::HashMap<usize, u64>| -> Vec<(u64, u32, String)> {
            let mut m: std::collections::BTreeMap<u64, (u32, usize)> = std::collections::BTreeMap::new();
            for (&a, &c) in after {
                if !before.contains_key(&a) && c >= (256 << 10) {
                    let e = m.entry(c).or_insert((0, a));
                    e.0 += 1;
                }
            }
            m.into_iter().map(|(c, (n, sample))| (c >> 10, n, alloc_shape(sample))).collect()
        };

        let (b0, s0) = (snapshot(), shared_kb());
        let mut allocs = Vec::new();
        let mut lists = Vec::new();
        for _ in 0..8 {
            let a: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
            let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None) }.unwrap();
            unsafe { l.Close() }.unwrap();
            allocs.push(a);
            lists.push(l);
        }
        let (b1, s1) = (snapshot(), shared_kb());
        println!("8 DIRECT allocators + lists: private new {:?}, DXGI non-local +{} KiB", diff(&b0, &b1), s1.saturating_sub(s0));

        let mut heaps = Vec::new();
        for _ in 0..4 {
            let hd = D3D12_HEAP_DESC {
                SizeInBytes: 64 << 20,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            };
            let mut h: Option<ID3D12Heap> = None;
            unsafe { dev.CreateHeap(&hd, &mut h) }.unwrap();
            heaps.push(h.unwrap());
        }
        let (b2, s2) = (snapshot(), shared_kb());
        println!("4 x 64 MiB DEFAULT heaps: private new {:?}, DXGI non-local +{} KiB", diff(&b1, &b2), s2.saturating_sub(s1));

        // Probe C: Windows process heap (`HeapAlloc(GetProcessHeap(), ...)`) 64 MiB of 512 KiB blocks:
        // tests whether `16188 KiB (reserve 16192 KiB)` is NT Heap's 0xFD0000 segment size!
        {
            use windows::Win32::System::Memory::{GetProcessHeap, HeapAlloc, HeapFree, HEAP_FLAGS};
            let b_pre = snapshot();
            let ph = unsafe { GetProcessHeap() }.unwrap();
            let mut blocks = Vec::with_capacity(128);
            for _ in 0..128 {
                let p = unsafe { HeapAlloc(ph, HEAP_FLAGS(0), 512 << 10) };
                assert!(!p.is_null());
                unsafe { std::ptr::write_volatile(p as *mut u8, 0xaa) };
                blocks.push(p);
            }
            let b_post = snapshot();
            println!("128 x 512 KiB HeapAlloc on GetProcessHeap(): private new {:?}", diff(&b_pre, &b_post));
            for p in blocks {
                let _ = unsafe { HeapFree(ph, HEAP_FLAGS(0), Some(p)) };
            }
        }

        // Probe D: `OpenExistingHeapFromFileMapping` on a 64 MiB SEC_COMMIT section:
        // tests whether `amdxc64.dll` maps its own `MEM_MAPPED` page-file section view!
        {
            use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
            use windows::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE, SEC_COMMIT};
            let mapped_before: usize = walk().into_iter().filter(|r| r.kind == Kind::Mapped).map(|r| r.len).sum();
            let b_pre = snapshot();
            let s_pre = shared_kb();
            let sec = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE | SEC_COMMIT, 0, 64 << 20, None) }.unwrap();
            let dev3: ID3D12Device3 = dev.cast().unwrap();
            let oh: ID3D12Heap = unsafe { dev3.OpenExistingHeapFromFileMapping(sec) }.unwrap();
            let mapped_after: usize = walk().into_iter().filter(|r| r.kind == Kind::Mapped).map(|r| r.len).sum();
            let b_post = snapshot();
            let s_post = shared_kb();
            println!(
                "OpenExistingHeapFromFileMapping(64 MiB): MEM_MAPPED +{} KiB, private new {:?}, DXGI non-local +{} KiB",
                mapped_after.saturating_sub(mapped_before) >> 10,
                diff(&b_pre, &b_post),
                s_post.saturating_sub(s_pre),
            );
            drop(oh);
            let _ = unsafe { CloseHandle(sec) };
        }

        // Probe E: Populated command list recording 100,000 SetComputeRoot32BitConstants commands:
        // tests command-allocator growth block size on `amdxc64.dll`!
        {
            let b_pre = snapshot();
            let s_pre = shared_kb();
            let a: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
            let l: ID3D12GraphicsCommandList = unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None) }.unwrap();
            for i in 0..100_000u32 {
                unsafe { l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
                unsafe { l.OMSetStencilRef(i & 0xff) };
            }
            unsafe { l.Close() }.unwrap();
            let b_post = snapshot();
            let s_post = shared_kb();
            println!(
                "Populated DIRECT CommandAllocator (200k cmds): private new {:?}, DXGI non-local +{} KiB",
                diff(&b_pre, &b_post),
                s_post.saturating_sub(s_pre),
            );
        }

        let _ = (allocs, lists, heaps, dev.cast::<ID3D12Object>());
    }
}
