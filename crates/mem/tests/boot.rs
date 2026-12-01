//! The game's boot sequence of memory calls, replayed through `mem::exports()` as the game's
//! import table would call them. The sequence is game-derived, so it lives outside the tree:
//! `host::paths::sites_dir()\mem.boot.txt` (its header describes the lines).

use std::collections::HashMap;
use std::ffi::c_void;
use windows::Win32::System::Memory::{VirtualFree, VIRTUAL_FREE_TYPE};

const PAGE: usize = 0x10000;

fn export(name: &str) -> *const c_void {
    mem::exports().iter().find(|e| e.name == name).unwrap_or_else(|| panic!("{name} not exported")).addr
}

macro_rules! call {
    ($name:literal as $t:ty) => {
        unsafe { std::mem::transmute::<*const c_void, $t>(export($name)) }
    };
}

fn num(s: &str) -> usize {
    let (d, m) = match s.as_bytes().last() {
        Some(b'K') => (&s[..s.len() - 1], 1 << 10),
        Some(b'M') => (&s[..s.len() - 1], 1 << 20),
        Some(b'G') => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    let v = match d.strip_prefix("0x") {
        Some(h) => usize::from_str_radix(h, 16),
        None => d.parse(),
    };
    v.unwrap_or_else(|_| panic!("bad number {s}")) * m
}

#[derive(Default)]
struct Names {
    va: HashMap<String, usize>,
    pages: HashMap<String, Vec<u64>>,
}

impl Names {
    /// `0`, `name` or `name+size`.
    fn addr(&self, s: &str) -> usize {
        let (n, off) = s.split_once('+').map_or((s, 0), |(n, o)| (n, num(o)));
        if n == "0" { 0 } else { self.va[n] + off }
    }
    /// The page array from `name[+size]`, `count` entries.
    fn pages(&self, s: &str, count: usize) -> Vec<u64> {
        let (n, off) = s.split_once('+').map_or((s, 0), |(n, o)| (n, num(o) / PAGE));
        let p = &self.pages[n];
        (0..count).map(|i| p[(off + i) % p.len()]).collect()
    }
}

#[test]
#[ignore = "requires external mem.boot.txt trace in VICTORY_SITES"]
fn the_boot_sequence_is_answered_without_a_stop() {
    let path = host::paths::sites_dir().join("mem.boot.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let virtual_alloc = call!("XMemVirtualAlloc" as extern "system" fn(usize, usize, u32, u64, u32) -> usize);
    let alloc_pages = call!("XMemAllocatePhysicalPages" as unsafe extern "system" fn(u64, *mut u64, *mut u64) -> i32);
    let map = call!("XMemMapPhysicalPages" as unsafe extern "system" fn(usize, u64, *const u64) -> usize);
    let scatter = call!("XMemMapPhysicalPagesScatter" as unsafe extern "system" fn(*const u64, usize, *const u64) -> i32);
    let stats = call!("XMemGetWorkingSetStatistics" as unsafe extern "system" fn(u32, *mut u64) -> i32);
    let tools = call!("XMemIsToolsMemAvailable" as extern "system" fn() -> i32);
    let transfer = call!("XMemTransferMemory" as extern "system" fn(u32, u64) -> i32);
    let alloc = call!("XMemAlloc" as unsafe extern "system" fn(usize, u64) -> *mut c_void);

    static POOL_EVENTS: std::sync::Mutex<Vec<mem::PoolEvent>> = std::sync::Mutex::new(Vec::new());
    fn heard(e: &mem::PoolEvent) {
        POOL_EVENTS.lock().unwrap().push(e.clone());
    }
    mem::on_pool(heard);
    let mut n = Names::default();
    let mut calls = 0;
    for (ln, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let (name, rest) = line.split_once(" = ").map_or((None, line), |(a, b)| (Some(a.trim()), b));
        let w: Vec<&str> = rest.split_whitespace().collect();
        let h = |s: &str| num(s) as u64;
        calls += 1;
        let at = format!("{}:{}: {line}", path.display(), ln + 1);
        match w[0] {
            "va" => {
                let r = virtual_alloc(n.addr(w[1]), num(w[2]), h(w[3]) as u32, h(w[4]), h(w[5]) as u32);
                assert_ne!(r, 0, "{at}");
                n.va.insert(name.unwrap().into(), r);
            }
            "free" => unsafe { VirtualFree(n.addr(w[1]) as _, num(w[2]), VIRTUAL_FREE_TYPE(h(w[3]) as u32)) }.unwrap_or_else(|e| panic!("{at}: {e}")),
            "pages" => {
                let c = (num(w[2]) / PAGE) as u64;
                let (mut got, mut v) = (c, vec![0u64; c as usize]);
                assert_eq!(unsafe { alloc_pages(h(w[1]), &mut got, v.as_mut_ptr()) }, 1, "{at}");
                assert_eq!(got, c, "{at}");
                n.pages.insert(name.unwrap().into(), v);
            }
            "map" | "mapeach" | "scatter" => {
                let (va, c) = (n.addr(w[1]), num(w[2]) / PAGE);
                let p = if w[3] == "0" { None } else { Some(n.pages(w[3], c)) };
                let pp = p.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
                match w[0] {
                    "map" => assert_eq!(unsafe { map(va, c as u64, pp) }, va, "{at}"),
                    "mapeach" => {
                        for i in 0..c {
                            assert_eq!(unsafe { map(va + i * PAGE, 1, pp.add(i)) }, va + i * PAGE, "{at}");
                        }
                    }
                    _ => {
                        let vas: Vec<u64> = (0..c).map(|i| (va + i * PAGE) as u64).collect();
                        assert_eq!(unsafe { scatter(vas.as_ptr(), c as usize, pp) }, 1, "{at}");
                    }
                }
            }
            "stats" => {
                let mut s = [0u64; 15];
                assert_eq!(unsafe { stats(h(w[1]) as u32, s.as_mut_ptr()) }, 1, "{at}");
                assert!(s[0] >= s[1] && s[0] > 0, "{at}");
            }
            "tools" => assert_eq!(tools(), 1, "{at}"),
            "transfer" => assert_eq!(transfer(h(w[1]) as u32, h(w[2])), 1, "{at}"),
            "alloc" => assert!(!unsafe { alloc(num(w[1]), h(w[2])) }.is_null(), "{at}"),
            x => panic!("{at}: unknown call {x}"),
        }
    }
    assert!(calls > 20, "only {calls} calls in {}", path.display());

    const REMAPPED: &str = "mem: shared pool window: a view mapped another page over its own (replaced, as the console does)";
    const CLASH: &str = "mem: shared pool window: a view mapped a page other than the one the other view maps there (remapped: that view now sees it)";
    let count = |name: &str| host::counters().into_iter().find(|c| c.0 == name).map_or(0, |c| c.1);
    // What the boot must leave: every class homed, the four kinds only, the homes as declared.
    let v = |s: &str| n.va[s];
    let kind = |s: &str| mem::region_at(v(s)).unwrap().kind;
    let size = |s: &str| mem::region_at(v(s)).unwrap().size;
    assert!(v("gh") + size("gh") <= 1 << 32, "graphics heap above 4 GiB");
    let (lo, hi) = mem::WINDOW;
    assert!(v("wo") >= lo && v("wo") + size("wo") <= hi && v("wo") % (2 << 20) == 0, "write-only pool at {:#x}", v("wo"));
    assert_eq!(kind("cpu"), mem::Kind::ProcessorOnly);
    // Two windows by default; with VICTORY_MEM_ONE_POOL_WINDOW=1 the GPU window is the processor window.
    let one = std::env::var("VICTORY_MEM_ONE_POOL_WINDOW").as_deref() == Ok("1");
    assert_eq!(v("gpu") == v("cpu"), one);
    if !one {
        assert_eq!(kind("gpu"), mem::Kind::StaticAsset);
    }
    assert_eq!(kind("coh0"), mem::Kind::CardResults);
    assert_eq!(kind("wo"), mem::Kind::PerFrame);
    assert_eq!(kind("lin"), mem::Kind::StaticAsset);
    assert_eq!(mem::region_at(v("p2")).unwrap().home, mem::Home::Part);
    // The streaming pool's first page shows at its linear view and, through the scatter, at the CPU half.
    let (lin, cpu) = (v("lin"), v("cpu"));
    unsafe { *((lin + PAGE) as *mut u64) = 0xabcd };
    assert_eq!(unsafe { *(cpu as *const u64) }, 0xabcd);
    assert_eq!(mem::page_at(cpu), mem::page_at(lin + PAGE));
    // The scatter's unmap took the half-tile range back.
    assert_eq!(mem::page_at(cpu + (512 << 10)), None);
    assert!(mem::page_at(cpu + (512 << 10) - PAGE).is_some());
    // Placeholders alias one page set.
    unsafe { *(v("ph0") as *mut u64) = 0x77 };
    assert_eq!(unsafe { *(v("ph1") as *const u64) }, 0x77);
    // Lane E's view of the streaming pool: the windows, the scatter as pool events, page lists.
    let w = mem::pool_windows().expect("the pool's windows");
    assert_eq!((w.cpu, w.gpu, w.pages as usize), (v("cpu"), v("gpu"), size("lin") / PAGE));
    {
        use mem::{PoolEvent::*, PoolView::*};
        let ev = POOL_EVENTS.lock().unwrap();
        let mapped: Vec<_> = ev
            .iter()
            .filter_map(|e| if let Mapped { view: Cpu, tile, pages } = e { Some((tile, pages)) } else { None })
            .flat_map(|(&tile, pages)| pages.iter().enumerate().map(move |(k, &p)| (tile + k as u32, p)))
            .collect();
        for i in 0..16u32 {
            assert!(mapped.contains(&(i, i + 1)), "missing tile {i} -> page {} in {mapped:?}", i + 1);
        }
        assert!(ev.iter().any(|e| matches!(e, Unmapped { view: Cpu, tile, n } if *tile <= 8 && 8 < *tile + *n)));
        assert!(!ev.iter().any(|e| matches!(e, Mapped { view: Gpu, .. })));
    }
    let sp = &n.pages["sp"];
    if one {
        use mem::{PoolEvent::*, PoolView::*};
        // The GPU view maps the page the processor view shows at tile 3: stream hears it, nothing moves.
        let shown = mem::page_at(cpu + 3 * PAGE);
        assert!(mem::map_pages(v("gpu") + 3 * PAGE, &sp[4..5]));
        assert!(POOL_EVENTS.lock().unwrap().contains(&Mapped { view: Gpu, tile: 3, pages: vec![4] }));
        assert_eq!(mem::page_at(cpu + 3 * PAGE), shown);
        // Its unmap is kept while the processor view still maps the tile.
        mem::unmap_pages(v("gpu") + 3 * PAGE, 1);
        assert!(POOL_EVENTS.lock().unwrap().contains(&Unmapped { view: Gpu, tile: 3, n: 1 }));
        assert_eq!(mem::page_at(cpu + 3 * PAGE), shown);
        // The processor view maps another page over its own at tile 2: a plain replace, not a
        // clash between the views.
        let (remapped, clash) = (count(REMAPPED), count(CLASH));
        assert_eq!(unsafe { map(cpu + 2 * PAGE, 1, &sp[30]) }, cpu + 2 * PAGE);
        assert_eq!(mem::page_at(cpu + 2 * PAGE), mem::page_at(lin + 30 * PAGE));
        assert_eq!((count(REMAPPED) - remapped, count(CLASH) - clash), (1, 0));
    }
    let clash = count(CLASH);
    assert!(mem::map_pages(v("gpu") + 3 * PAGE, &sp[5..7]));
    // The GPU view maps other pages where the processor view holds tiles 3 and 4: two clashes, counted.
    assert_eq!(count(CLASH) - clash, 2 * one as u64);
    {
        let ev = POOL_EVENTS.lock().unwrap();
        let gpu: Vec<_> = ev.iter().filter_map(|e| if let mem::PoolEvent::Mapped { view: mem::PoolView::Gpu, tile, pages } = e { Some((*tile, pages.clone())) } else { None }).collect();
        // One event for the run with two windows, one per page through the shared window.
        assert!(gpu.contains(&(3, vec![5, 6])) || (gpu.contains(&(3, vec![5])) && gpu.contains(&(4, vec![6]))), "{gpu:?}");
    }
    assert_eq!(mem::pool_page(sp[42]), Some(42));
    assert_eq!(mem::pool_page_number(42), Some(sp[42]));
    assert_eq!(mem::pool_page_number(w.pages), None, "past the pool");
    assert_eq!(mem::pool_page(n.pages["ghp"][0]), None);
    // A page-list destination: written through mem's own view, seen in the game's views.
    unsafe { *(mem::page_bytes(sp[5]).unwrap().add(16) as *mut u64) = 0x5eed };
    if !mem::gpu_window_virtual_only_active() {
        assert_eq!(unsafe { *((v("gpu") + 3 * PAGE + 16) as *const u64) }, 0x5eed);
    } else {
        assert_eq!(mem::page_at(v("gpu") + 3 * PAGE), Some((w.section, 5 * PAGE as u64)));
    }
    assert_eq!(unsafe { *((lin + 5 * PAGE + 16) as *const u64) }, 0x5eed);
    // The device resource the game lays over the graphics heap's last three parts (exe: X-416):
    // one home, the heap's pages laid out in one section by address, so no split.
    let (gh, p2, end) = (v("gh"), v("p2"), v("p4") + size("p4"));
    assert!(matches!(mem::resource_made(p2 as u64, (end - p2) as u64, Default::default()), mem::ResourceHome::PcMemory));
    assert!(mem::resource_spans(p2 as u64, (end - p2) as u64).is_none(), "one home: not split");
    let (sec, off) = mem::page_at(p2).expect("p2 mapped");
    assert_eq!(off as usize, p2 - gh);
    for va in [gh, v("p3"), v("p4"), end - PAGE] {
        assert_eq!(mem::page_at(va), Some((sec, (va - gh) as u64)), "the graphics heap in address order at {va:#x}");
    }
    let line = mem::memory_line();
    println!("{line}");
    for (name, c) in host::counters() {
        println!("  count {c:>10}  {name}");
    }
    assert!(line.contains("1 static assets") && line.contains("4 processor-only"));
}
