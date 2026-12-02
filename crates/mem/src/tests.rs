//! The mechanics on this processor: placeholders, section views, aliasing, partial unmaps.

use super::*;

fn va(size: usize, ty: u32, flags: u64, protect: u32) -> usize {
    virtual_alloc(0, size, ty, flags, protect)
}

fn pages(n: u64) -> Vec<u64> {
    let mut c = n;
    let mut v = vec![0u64; n as usize];
    assert_eq!(unsafe { allocate_physical_pages(0x280, &mut c, v.as_mut_ptr()) }, 1);
    assert_eq!(c, n);
    v
}

fn map(at: usize, p: &[u64]) -> usize {
    unsafe { map_physical_pages(at, p.len() as u64, p.as_ptr()) }
}

/// w-r3m: a view at an address in the write-only placeholder area is turned into (section,
/// offset) when it is made. The game maps another page there: mem's lookup at a later use names the
/// new page (it is resolved per lookup), and the remap under the earlier view is counted (that
/// view still reads the old page).
#[test]
fn a_page_remapped_under_a_view_is_counted_and_a_lookup_names_the_new_page() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x23, 0x2404);
    let p = pages(2);
    assert_eq!(map(a, &p[..1]), a);
    let old = page_at(a + 8);
    assert_eq!(old, page_of(p[0]).map(|(s, o)| (s, o + 8)));
    crate::viewed(a as u64 + 8, 64);
    let stale = crate::viewed::stale();
    unmap_pages(a, 1);
    assert_eq!(map(a, &p[1..2]), a);
    assert_eq!(crate::viewed::stale(), stale + 1, "the unmap under the view is counted, once");
    assert_eq!(page_at(a + 8), page_of(p[1]).map(|(s, o)| (s, o + 8)), "a lookup now names the new page");
    assert_ne!(page_at(a + 8), old);
}

/// w-r3m form (a): a buffer the card writes over pages that are not one run in the section (the
/// game's own order) gets a card home of its whole length; one over a single run, one the card
/// does not write, one under a registered home, and the PC-memory form off, do not.
#[test]
fn a_card_written_buffer_over_scattered_pages_gets_a_card_home() {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    let _serial = crate::serial();
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let p = pages(3);
    let (s0, o0) = page_of(p[0]).unwrap();
    assert_eq!(page_of(p[2]), Some((s0, o0 + 2 * PAGE as u64)), "the pages lie in order in their section");
    // Scattered: p0 then p2 at adjacent addresses.
    let a = va(1 << 20, 0x20402000, 0x23, 0x2404);
    assert_eq!(map(a, &p[..1]), a);
    assert_eq!(map(a + PAGE, &p[2..3]), a + PAGE);
    assert!(resources::wants_card_home(uav, true, a, 2 * PAGE), "card-written, scattered: a card home");
    assert!(!resources::wants_card_home(D3D12_RESOURCE_FLAGS(0), true, a, 2 * PAGE), "not card-written: the area's window");
    assert!(!resources::wants_card_home(uav, false, a, 2 * PAGE), "the area on the card: its pieces are one memory already");
    assert!(!resources::wants_card_home(uav, true, a, PAGE), "inside one page run: the area's window (X-703)");
    // One run: p0, p1 in order.
    let b = va(1 << 20, 0x20402000, 0x23, 0x2404);
    assert_eq!(map(b, &p[..2]), b);
    assert!(!resources::wants_card_home(uav, true, b, 2 * PAGE), "one run of pages: the area's window");
    unmap_pages(a, 2);
    unmap_pages(b, 2);
}

/// w-r3m (i): the placeholder area's planner, patched, gives a record the shortest free run of
/// the pool's pages that holds it; with none, free pages in order. Mapped page by page at the
/// record's addresses as the game does, a record from a run is one home over all its bytes; the
/// game's own rotating pick gave pages out of order, and the home ended at the first break.
#[test]
fn an_area_record_takes_one_run_of_pool_pages_and_is_one_home() {
    let _serial = crate::serial();
    // The table: 0 free, 1 in use. Free runs: [1,3) of 2, [4,8) of 4.
    let mut t = [1u8, 0, 0, 1, 0, 0, 0, 0];
    let mut out = [0u64; 3];
    resources::pick_run_for_test(&mut out, &mut t);
    assert_eq!(out, [4, 5, 6], "the shortest run that holds 3: [4, 8)");
    let mut two = [0u64; 2];
    resources::pick_run_for_test(&mut two, &mut t);
    assert_eq!(two, [1, 2], "the run of exactly 2");
    assert_eq!(t, [1, 1, 1, 1, 1, 1, 1, 0]);
    let mut t = [0u8, 1, 0, 1, 0, 1];
    let mut out = [9u64; 4];
    resources::pick_run_for_test(&mut out, &mut t);
    assert_eq!(out, [0, 2, 4, 0], "no run of 4: free pages in order, then index 0 (the game's own way)");
    // The pool: one allocation, one section; a record's pages mapped one by one at its addresses.
    let pool = pages(4);
    let a = va(1 << 20, 0x20402000, 0x23, 0x2404);
    for (k, &i) in [1usize, 2, 3].iter().enumerate() {
        assert_eq!(map(a + k * PAGE, &pool[i..i + 1]), a + k * PAGE);
    }
    assert_eq!(crate::state().pages.view_at(a + 8).map(|v| v.2), Some(3 * PAGE - 8), "a run of the pool: one home over the record");
    // The game's rotating pick: pages 3, 0, 1 at the record's addresses.
    let b = va(1 << 20, 0x20402000, 0x23, 0x2404);
    for (k, &i) in [3usize, 0, 1].iter().enumerate() {
        assert_eq!(map(b + k * PAGE, &pool[i..i + 1]), b + k * PAGE);
    }
    assert_eq!(crate::state().pages.view_at(b).map(|v| v.2), Some(PAGE), "out of order: the home ends at the first page");
    unmap_pages(a, 3);
    unmap_pages(b, 3);
}

/// w-r3o: moving a placeholder-area piece onto the card fences every other hole of its size,
/// which the driver's heap needs, while the piece is still mem's own placeholder. An allocation
/// made while the fence walks the address space (a new thread's 2 MiB stack took the freed piece
/// there: the suite's abort, once in four) lands outside it, and the piece is taken back or moved.
/// Run alone (`cargo test -p mem an_allocation_while_the_fence_walks_does_not_take_the_piece -- --ignored --test-threads=1`): the window left is `CreateHeap` itself, and a thread the
/// harness makes for a parallel test can take the freed range there (the suite's abort, 5 runs in 30).
#[test]
#[ignore]
fn an_allocation_while_the_fence_walks_does_not_take_the_piece() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    let _serial = crate::serial();
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    attach_device(&dev);
    let len = 2 * resources::PIECE;
    let a = va(len, 0x20402000, 0x23, 0x2404);
    assert_eq!(map(a, &pages(1)), a);
    let got = std::sync::Arc::new(std::sync::Mutex::new(0usize));
    let g = got.clone();
    *resources::WHILE_FENCED.lock().unwrap() = Some((std::thread::current().id(), Box::new(move || {
        // As a new thread's stack: 2 MiB reserved, first fit from the bottom.
        *g.lock().unwrap() = unsafe { VirtualAlloc(None, 2 << 20, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    })));
    let _ = resources::buffer_made(a as u64, 0x10000, D3D12_RESOURCE_FLAGS(0));
    let p = *got.lock().unwrap();
    assert!(resources::WHILE_FENCED.lock().unwrap().is_none(), "the move ran the fence");
    assert_ne!(p, 0, "the allocation made while the fence walked");
    assert!(!(a..a + resources::PIECE).contains(&p), "it landed outside the piece kept for the heap ({p:#x} in {a:#x}+{:#x})", resources::PIECE);
    assert!(region_at(a).is_some(), "the area keeps its address");
    unsafe { VirtualFree(p as _, 0, MEM_RELEASE).unwrap() };
}

/// Placing `< 4 GiB` placeholders in `[2 GiB, 4 GiB)` and carving `< min` relief pockets below
/// `keep` inside `card::fence` prevents concurrent 16 MiB background allocations (e.g. shader
/// compiler arenas or driver scratch) from stealing the freed `[keep, keep + len)` hole during
/// `CreateHeap` while still guaranteeing a `len`-byte allocation lands at exactly `keep`.
#[test]
fn fence_relief_pockets_protect_freed_hole_from_concurrent_16mb_alloc() {
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    let _serial = crate::serial();
    let len = 74usize << 20;
    let hole = reserve(len, true, false, true);
    assert!(hole >= 0x8000_0000 && hole + len <= 0x1_0000_0000, "below-4 GiB placeholder should land in [2 GiB, 4 GiB): got {hole:#x}");
    let fenced = card::fence(len, hole, len);
    unsafe { VirtualFree(hole as _, 0, MEM_RELEASE).unwrap() };

    let mut bg = Vec::new();
    for _ in 0..8 {
        let p = unsafe { VirtualAlloc(None, 16 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0, "concurrent 16 MiB alloc should succeed from relief pockets");
        assert!(
            p + (16 << 20) <= hole || p >= hole + len,
            "concurrent 16 MiB alloc at {p:#x} must NOT steal fenced hole {hole:#x}..{:#x}",
            hole + len
        );
        bg.push(p);
    }
    let landed = unsafe { VirtualAlloc(None, len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    for f in fenced {
        card::release(f);
    }
    for p in bg {
        unsafe { let _ = VirtualFree(p as _, 0, MEM_RELEASE); }
    }
    if landed != 0 {
        unsafe { let _ = VirtualFree(landed as _, 0, MEM_RELEASE); }
    }
    assert_eq!(landed, hole, "74 MiB allocation must still land at exact fenced hole");
}

#[test]
fn page_numbers_fit_the_games_field() {
    let _serial = crate::serial();
    let p = pages(4);
    for &x in &p {
        assert!(x != 0 && x & 0xf == 0 && x & !0x1fffff0 == 0, "{x:#x}");
    }
}

#[test]
fn one_page_shows_at_every_address_it_is_mapped_at() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x23, 0x2404);
    let b = va(1 << 20, 0x20402000, 0x23, 0x2404);
    let p = pages(2);
    assert_eq!(map(a + PAGE, &p[..1]), a + PAGE);
    assert_eq!(map(b + 3 * PAGE, &p[..1]), b + 3 * PAGE);
    unsafe {
        *((a + PAGE + 8) as *mut u32) = 0xfeed;
        assert_eq!(*((b + 3 * PAGE + 8) as *const u32), 0xfeed);
    }
    assert_eq!(page_at(a + PAGE + 100), page_of(p[0]).map(|(s, o)| (s, o + 100)));
    assert_eq!(page_at(a), None);
    assert_eq!(region_at(a).unwrap().kind, Kind::PerFrame);
}

#[test]
fn a_partial_unmap_keeps_the_rest() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let p = pages(8);
    assert_eq!(map(a, &p), a);
    for i in 0..8 {
        unsafe { *((a + i * PAGE) as *mut usize) = i + 1 };
    }
    unsafe { map_physical_pages(a + 3 * PAGE, 2, std::ptr::null()) };
    assert_eq!(page_at(a + 3 * PAGE), None);
    assert_eq!(page_at(a + 4 * PAGE), None);
    for i in [0, 1, 2, 5, 6, 7] {
        assert_eq!(unsafe { *((a + i * PAGE) as *const usize) }, i + 1, "page {i}");
    }
    // Map over the hole and over a kept page: the new page replaces the old one.
    assert_eq!(map(a + 4 * PAGE, &p[..2]), a + 4 * PAGE);
    assert_eq!(unsafe { *((a + 5 * PAGE) as *const usize) }, 2);
    assert_eq!(unsafe { *((a + 4 * PAGE) as *const usize) }, 1);
}

#[test]
fn scatter_maps_and_zero_unmaps() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let p = pages(3);
    let vas = [a as u64, (a + 5 * PAGE) as u64, (a + 2 * PAGE) as u64];
    assert_eq!(unsafe { map_physical_pages_scatter(vas.as_ptr(), 3, p.as_ptr()) }, 1);
    assert_eq!(page_at(a + 5 * PAGE).map(|x| x.1), page_of(p[1]).map(|x| x.1));
    let none = [0u64, p[2], 0];
    assert_eq!(unsafe { map_physical_pages_scatter(vas.as_ptr(), 3, none.as_ptr()) }, 1);
    assert_eq!(page_at(a), None);
    assert!(page_at(a + 5 * PAGE).is_some());
    assert_eq!(unsafe { map_physical_pages_scatter(vas.as_ptr(), 3, std::ptr::null()) }, 1);
    assert_eq!(page_at(a + 5 * PAGE), None);
}

/// Contract 1.3 (X-73): the same address twice in one scatter: the later page wins.
#[test]
fn a_scatter_naming_one_address_twice_keeps_the_later_page() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let p = pages(2);
    let vas = [a as u64, a as u64];
    assert_eq!(unsafe { map_physical_pages_scatter(vas.as_ptr(), 2, p.as_ptr()) }, 1);
    assert_eq!(page_at(a), page_of(p[1]));
}

/// Contracts 1.9 and 5.3 (X-555, B-01.16): every region starts and ends on 64 KiB; the graphics
/// heap (flag bit 2) lies below 4 GiB.
#[test]
fn regions_are_64_kib_aligned_and_the_graphics_heap_is_below_4_gib() {
    let _serial = crate::serial();
    for (ty, flags, protect) in [(0x20402000, 0x21, 0x4), (0x20402000, 0x23, 0x2004), (0x20003000, 0x183, 0x22004), (0x20403000, 0x181, 0x4)] {
        let a = va(0x30000, ty, flags, protect);
        let r = region_at(a).unwrap();
        assert!(a % (64 << 10) == 0 && r.size % (64 << 10) == 0, "{a:#x} {:#x}", r.size);
    }
    let gh = va(4 << 20, 0x42000, 0x7, 0x1);
    assert!(gh != 0 && gh + (4 << 20) <= 1 << 32, "{gh:#x}");
}

/// Contracts 2.9 and 5.11: freed physical pages leave the count; new pages read zero.
#[test]
fn freed_physical_pages_leave_the_count_and_new_pages_are_zero() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let before = state().pages.allocated();
    let p = pages(2);
    assert_eq!(state().pages.allocated(), before + 2);
    assert_eq!(map(a, &p), a);
    assert!(unsafe { std::slice::from_raw_parts(a as *const u64, 2 * PAGE / 8) }.iter().all(|&x| x == 0), "new pages are zero");
    unsafe { *(a as *mut u64) = 7 };
    unsafe { map_physical_pages(a, 2, std::ptr::null()) };
    assert_eq!(unsafe { free_physical_pages(2, p.as_ptr()) }, 1);
    assert_eq!(state().pages.allocated(), before);
    // The numbers come back; the bytes do not.
    let q = pages(2);
    assert_eq!(map(a, &q), a);
    assert_eq!(unsafe { *(a as *const u64) }, 0, "a page given again is zero");
    unsafe { map_physical_pages(a, 2, std::ptr::null()) };
    assert_eq!(unsafe { free_physical_pages(2, q.as_ptr()) }, 1);
}

/// The first-use contract checks name a broken contract: a scatter off a 64 KiB page, into no
/// region, with a page that is not ours; each counted under its row, the call still answered.
#[test]
fn a_map_that_breaks_its_contract_is_named() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let before = |r| contract::mismatches(r);
    let (b19, b11r, b11p) = (before("1.9 a map on a 64 KiB page"), before("1.1 a map inside a region of ours"), before("1.1 a page of ours"));
    // A clean map: nothing named.
    let p = pages(1);
    assert_eq!(map(a, &p), a);
    assert_eq!((before("1.9 a map on a 64 KiB page"), before("1.1 a page of ours")), (b19, b11p));
    // Off its page, in no region, a stranger page: each named once (each from its own call site).
    let off = [(a + 8) as u64];
    let _ = unsafe { map_physical_pages_scatter(off.as_ptr(), 1, std::ptr::null()) };
    assert_eq!(before("1.9 a map on a 64 KiB page"), b19 + 1);
    let nowhere = [0x10000u64];
    let _ = unsafe { map_physical_pages_scatter(nowhere.as_ptr(), 1, std::ptr::null()) };
    assert_eq!(before("1.1 a map inside a region of ours"), b11r + 1);
    let here = [(a + PAGE) as u64];
    let stranger = [0x1fff_fff0u64];
    let _ = unsafe { map_physical_pages_scatter(here.as_ptr(), 1, stranger.as_ptr()) };
    assert_eq!(before("1.1 a page of ours"), b11p + 1);
    unsafe { map_physical_pages(a, 1, std::ptr::null()) };
}

#[test]
fn listeners_hear_maps_and_unmaps() {
    let _serial = crate::serial();
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    static AT: AtomicUsize = AtomicUsize::new(0);
    // This test's own page frame (section, offset): the listener list is global, so only events
    // of this test's address and frame count.
    static FRAME: Mutex<Option<(usize, u64)>> = Mutex::new(None);
    fn heard(e: &MapEvent) {
        let ours = match *e {
            MapEvent::Mapped { va, section, offset, .. } => va == AT.load(Ordering::Relaxed) && *FRAME.lock().unwrap() == Some((section, offset)),
            MapEvent::Unmapped { va, .. } => va == AT.load(Ordering::Relaxed),
        };
        if ours {
            SEEN.fetch_add(1, Ordering::Relaxed);
        }
    }
    let a = va(1 << 20, 0x20402000, 0x3, 0x801);
    let p = pages(1);
    *FRAME.lock().unwrap() = page_of(p[0]);
    AT.store(a, Ordering::Relaxed);
    on_map(heard);
    assert!(map_pages(a, &p));
    unmap_pages(a, 1);
    assert_eq!(SEEN.load(Ordering::Relaxed), 2);
    freed(a, 1 << 20, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(1, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

#[test]
fn the_graphics_heap_sits_below_4_gib_in_parts() {
    let _serial = crate::serial();
    let gh = va(8 << 20, 0x42000, 0x7, 0x1);
    assert!(gh != 0 && gh + (8 << 20) <= 1 << 32, "{gh:#x}");
    unsafe {
        VirtualFree(gh as _, 2 << 20, pages::SPLIT).unwrap();
    }
    assert_eq!(virtual_alloc(gh, 2 << 20, 0x20406000, 0x27, 0x8404), gh);
    assert_eq!(virtual_alloc(gh + (2 << 20), 6 << 20, 0x20406000, 0x27, 0x2404), gh + (2 << 20));
    let p = pages(128);
    assert_eq!(map(gh + (2 << 20), &p[32..]), gh + (2 << 20));
    assert_eq!(map(gh, &p[..32]), gh);
    assert_eq!(region_at(gh).unwrap().home, Home::Part);
    // The game's teardown: unmap, free the pages, release each part's base.
    unsafe {
        map_physical_pages(gh + (2 << 20), 96, std::ptr::null());
        map_physical_pages(gh, 32, std::ptr::null());
        free_physical_pages(128, p.as_ptr());
    }
    freed(gh, 8 << 20, MEM_RELEASE.0);
    unsafe {
        // On the card (a device attached by another test) the heap is a card mapping, which
        // VirtualFree cannot release; the game does not check this result either (X-551).
        let _ = VirtualFree(gh as _, 0, MEM_RELEASE);
        let _ = VirtualFree((gh + (2 << 20)) as _, 0, MEM_RELEASE);
    }
}

#[test]
fn the_memory_questions_get_this_pcs_figures() {
    let _serial = crate::serial();
    // The game's buffer: 0x78 zeroed bytes, read by console WorkingSet offsets.
    assert_eq!(std::mem::size_of::<crate::WorkingSet>(), 0x78);
    let mut s = [0u64; 15];
    assert_eq!(unsafe { working_set_statistics(0x2000000a, s.as_mut_ptr()) }, 1);
    let dword = |o: usize| (s[o / 8] >> (8 * (o % 8))) as u32;
    // Title (B-01.7): limit minus used above 100 MiB.
    assert!(s[0] > 1 << 30 && s[1] <= s[0] && s[0] - s[1] > 100 << 20);
    // Tools 0 of 0 (+0x10, +0x18): the transfer the game asks for is 0 bytes.
    assert_eq!((s[2], s[3]), (0, 0));
    // Kernel pool (+0x48 used, +0x4c limit): headroom of 16 MiB or more.
    assert!(dword(0x4c) - dword(0x48) >= 16 << 20, "{:#x} {:#x}", dword(0x48), dword(0x4c));
    // The peak (+0x58) is at least the use.
    assert!(s[0x58 / 8] >= s[1]);
    assert_eq!(is_tools_mem_available(), 1);
    assert_eq!(transfer_memory(1, 1 << 20), 1);
}

#[test]
fn alloc_goes_to_default_then_through_the_hooks() {
    let _serial = crate::serial();
    let p = unsafe { alloc(0x80, 0) };
    assert!(!p.is_null());
    unsafe { free(p, 0) };
    assert_eq!(exports().iter().filter(|e| e.dll == "xmem.dll").count(), 13);
    // Handed down: the title's hooks answer, with the size and attributes as asked.
    static SEEN: [AtomicUsize; 3] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];
    unsafe extern "system" fn hook_alloc(size: usize, attrs: u64) -> *mut c_void {
        SEEN[0].store(size, Ordering::Relaxed);
        SEEN[1].store(attrs as usize, Ordering::Relaxed);
        0x5000_0000 as *mut c_void
    }
    unsafe extern "system" fn hook_free(p: *mut c_void, _: u64) {
        SEEN[2].store(p as usize, Ordering::Relaxed);
    }
    set_allocation_hooks(hook_alloc as AllocFn as usize, hook_free as FreeFn as usize);
    assert_eq!(xmem_alloc(0x4000, 0xf0814000) as usize, 0x5000_0000);
    xmem_free(0x6000_0000 as *mut c_void, 0);
    set_allocation_hooks(0, 0);
    assert_eq!([SEEN[0].load(Ordering::Relaxed), SEEN[1].load(Ordering::Relaxed), SEEN[2].load(Ordering::Relaxed)], [0x4000, 0xf0814000, 0x6000_0000]);
}

/// Both PC-memory homes (the slow form) open as Direct3D 12 heaps, on the software renderer.
#[test]
fn commits_and_sections_open_as_d3d12_heaps() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    let dev: ID3D12Device3 = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device3> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let c = va(4 << 20, 0x20003000, 0x183, 0x22004);
    let h: ID3D12Heap = unsafe { dev.OpenExistingHeapFromAddress(c as _) }.expect("coherent commit as a heap");
    assert!(unsafe { h.GetDesc() }.SizeInBytes >= 4 << 20);
    let p = pages(16);
    let (sec, _) = page_of(p[0]).unwrap();
    let (handle, _) = section(sec).unwrap();
    let h: ID3D12Heap = unsafe { dev.OpenExistingHeapFromFileMapping(handle) }.expect("page section as a heap");
    assert_eq!(unsafe { h.GetDesc() }.SizeInBytes, 16 * PAGE as u64);
}

/// The card reads a game address's bytes at the address `home` gives: a commit opened as a heap
/// and a page in a placeholder, each copied on WARP into a read-back buffer and compared.
/// Run alone (`cargo test -p mem the_card_reads_game_addresses_at_their_homes -- --ignored --test-threads=1`): its graphics-heap move frees the range for `CreateHeap`, and a thread the
/// harness makes for a parallel test can take the freed range there (the suite's abort, 5 runs in 30).
#[test]
#[ignore]
fn the_card_reads_game_addresses_at_their_homes() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    attach_device(&dev);

    let c = va(4 << 20, 0x20003000, 0x183, 0x22004);
    let ph = va(1 << 20, 0x20402000, 0x23, 0x2404);
    let p = pages(4);
    assert_eq!(map(ph + 2 * PAGE, &p[1..2]), ph + 2 * PAGE);
    // A graphics heap: two parts mapped from one page set in an order of their own (the second
    // part first); its pages are laid out by address, so one buffer holds both at the game's offsets.
    let gh = va(4 << 20, 0x42000, 0x7, 0x1);
    unsafe { VirtualFree(gh as _, 1 << 20, pages::SPLIT).unwrap() };
    assert_eq!(virtual_alloc(gh, 1 << 20, 0x20406000, 0x27, 0x8404), gh);
    assert_eq!(virtual_alloc(gh + (1 << 20), 3 << 20, 0x20406000, 0x27, 0x2404), gh + (1 << 20));
    let gp = pages(64);
    assert_eq!(map(gh + (1 << 20), &gp[..48]), gh + (1 << 20));
    assert_eq!(map(gh, &gp[48..]), gh);
    let cases = [c + 0x1230, ph + 2 * PAGE + 0x40, gh + 0x100, gh + (1 << 20) + 0x200];
    for (i, &at) in cases.iter().enumerate() {
        unsafe { *(at as *mut u64) = 0x1111_0000 + i as u64 };
    }
    assert_eq!(home((ph + PAGE) as u64).map(|h| h.gpu), None, "an unmapped page has no home");
    let (a, b) = (home(gh as u64).unwrap(), home((gh + (1 << 20)) as u64).unwrap());
    assert_eq!(a.resource, b.resource, "one buffer over the graphics heap");
    // A heap this small may be placed elsewhere by the driver (WARP: under 32 MiB), which counts
    // as refused; the full move is `resources::probe::warp_graphics_heap_on_card`.
    let moved = resources::on_card(gh, 4 << 20);
    assert!(moved || resources::graphics_heap_refused() > 0, "moved at its first map, or the refusal counted");
    // Only a move raises a fence (a refused heap stays in PC memory, where the counter holds at 0).
    assert!(!moved || card::FENCES.get() > 0, "the move raised a fence (the counter the PC-memory form holds at 0)");
    assert!(resource_spans(gh as u64, 4 << 20).is_none(), "one home: not split");
    assert_eq!((b.offset - a.offset, a.contiguous), (1 << 20, 4 << 20), "at the game's offsets, contiguous to its end");
    // A streamed texture's home over the placeholder's page (PC layout on the card): a copy of the
    // game's bytes there reads the page under it (home_covering, gfx's list slot 62).
    let tdesc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let mut t: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut t) }.unwrap();
    set_home(ph + 2 * PAGE, PAGE, &t.unwrap(), 0);
    assert!(!home(cases[1] as u64).unwrap().is_buffer(), "the texture is the home at its address");

    unsafe {
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None).unwrap();
        let rb_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &rb_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .unwrap();
        let rb = rb.unwrap();
        for (i, &at) in cases.iter().enumerate() {
            let h = home_covering(at as u64, 8, Access::Read).unwrap_or_else(|| panic!("no home for case {i}"));
            assert_eq!(h.gpu, h.resource.GetGPUVirtualAddress() + h.offset);
            if i != 1 {
                assert_eq!(gpu_address(at as u64), Some(h.gpu));
            }
            assert!(h.contiguous >= 8);
            l.CopyBufferRegion(&rb, (i * 8) as u64, &h.resource, h.offset, 8);
        }
        l.Close().unwrap();
        q.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&l).unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q.Signal(&f, 1).unwrap();
        let e = CreateEventW(None, false, false, None).unwrap();
        f.SetEventOnCompletion(1, e).unwrap();
        WaitForSingleObject(e, INFINITE);
        let mut out = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut out)).unwrap();
        let got = std::slice::from_raw_parts(out as *const u64, 4);
        assert_eq!(got, &[0x1111_0000, 0x1111_0001, 0x1111_0002, 0x1111_0003]);
    }
    clear_home(ph + 2 * PAGE, PAGE);
}

#[test]
fn the_memory_line_counts_by_kind() {
    let _serial = crate::serial();
    let before = figures();
    let coherent = va(4 << 20, 0x20003000, 0x183, 0x22004);
    assert_eq!(region_at(coherent).unwrap().kind, Kind::CardResults);
    let window = va(1 << 20, 0x20402000, 0x21, 0x4);
    let p = pages(3);
    assert_eq!(map(window, &p[..2]), window);
    // A section counts whole under the kind of the region it shows in (its third page too).
    let after = figures();
    assert!(after.pc[2] >= before.pc[2] + (4 << 20), "coherent pool");
    // Only this test's window, so other tests' pages running beside it do not count.
    let (by, _) = state().pages.bytes_by_kind(|v| (v >= window && v < window + (1 << 20)).then_some(4));
    assert_eq!(by, [0, 0, 0, 3 * PAGE], "processor-only pages: the section shows in its window");
    let info = windows::Win32::Graphics::Dxgi::DXGI_QUERY_VIDEO_MEMORY_INFO { Budget: 9300 << 20, CurrentUsage: 5000 << 20, ..Default::default() };
    let f = Figures { pc: [1 << 30, 0, 0, 0], pages_nowhere: 0, pool: (2200 << 20, true), pieces: 64 << 20, ring: 64 << 20 };
    let l = budget::line(&f, 1000 << 20, 300 << 20, &info, Some((6000 << 20, 6236 << 20, 4000 << 20)));
    assert!(l.contains("card copies 1000 MB") && l.contains("2 per-frame PC 0 MB, card 2328 MB"), "{l}");
    assert!(l.contains("card 5000 of 9300 MB budget, 1672 MB of it in none of mem's homes"), "{l}");
    assert!(l.contains("loader word 6000 MB (game's 6236, loader's total 4000)"), "{l}");
}

/// A card-only commit: no slow-form home before its resource, and the resource goes to the card.
#[test]
fn card_only_commit_homes_on_the_card() {
    let _serial = crate::serial();
    let c = va(4 << 20, 0x20003000, 0x283, 0x2004);
    assert!(home(c as u64).is_none(), "no PC-memory home for a card-only commit");
    let flags = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert!(matches!(resources::resource_made(c as u64, 4 << 20, flags), resources::ResourceHome::Card));
}

/// A buffer the card writes in the placeholder area stays a window of the area, so the game's view
/// past its own length (X-703) lies in memory the card can view, and its release leaves the area's
/// home; a texture the card writes there gets a card heap of its own.
#[test]
fn a_card_written_placeholder_buffer_is_a_window_of_the_area() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::*};
    attach_device(&unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    });
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let ph = va(1 << 20, 0x20402000, 0x23, 0x2404);
    assert_eq!(map(ph, &pages(2)), ph);
    assert!(!matches!(resources::buffer_made(ph as u64, 80, uav), resources::ResourceHome::Card), "a buffer: not a card heap of its own size");
    let w = home((ph + 80) as u64).expect("past the buffer's end: the area's home");
    assert!(w.is_buffer() && w.contiguous >= 8);
    resources::resource_released(ph as u64);
    assert!(home((ph + 80) as u64).is_some(), "the buffer's release leaves the area's home");
    assert!(matches!(resources::resource_made((ph + PAGE) as u64, PAGE as u64, uav), resources::ResourceHome::Card), "a texture: a card heap");
    resources::resource_released((ph + PAGE) as u64);
}

/// The bytes the card reads from PC memory are counted by class at each sized bind: through the
/// region's opened heap, through a registered home over PC memory (an upload heap), never through
/// a home on the card; the bind's own size, never the home's width.
#[test]
fn card_reads_of_pc_memory_are_counted_by_class() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC, Dxgi::*};
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    attach_device(&dev);
    let c = va(4 << 20, 0x20003000, 0x183, 0x22004);
    let h = home_for(c as u64, Access::Read).expect("the region opened for the card");
    assert_ne!(h.pc, 0, "PC memory");
    let k = (h.pc - 1) as usize;
    assert_eq!(class_name(k), region_at(c).unwrap().what);
    let before = homes::read_bytes(k);
    card_reads(&h, 4096, Use::View);
    assert_eq!(gpu_at((c + 0x10) as u64, Access::Read, 256).map(|g| g.1), Some(((4 << 20) - 0x10) as u64));
    assert_eq!(homes::read_bytes(k), (before.0 + 256, before.1 + 4096), "the bind's size, not the home's width");
    // The opened heap keeps which of its 64 KiB pages the card is given (`opened`): so far page 0,
    // by the unsized lookup that opened it, the sized view and the sized bind.
    let pages_of = |take: bool| {
        let s = homes::opened_snapshot(take).into_iter().find(|h| !h.is_section && h.key == c).expect("the region's opened heap").used;
        crate::opened::tally(&s, &[])
    };
    let t = pages_of(true);
    assert_eq!((t.pages, t.given, t.sized, t.starts_only, t.asked_only, t.recent), (64, 1, 1, 0, 0, 1));
    let p = PAGE as u64;
    assert!(gpu_at(c as u64 + 5 * p + 0x10, Access::Read, 3 * p).is_some(), "a sized bind over pages 5..=8");
    assert!(gpu_at(c as u64 + 20 * p, Access::Write, 0).is_some(), "an unsized bind: its first page");
    assert!(home_covering(c as u64 + 30 * p, 2 * p, Access::Unknown).is_some(), "a lookup with no use stated");
    assert!(home_covering(c as u64 + 40 * p + 8, p, Access::Read).is_some(), "a sized lookup of a whole range: pages 40, 41");
    let far = home_for(c as u64 + 50 * p, Access::Read).unwrap();
    card_reads(&far, 2 * p, Use::Bind);
    let t = pages_of(true);
    assert_eq!((t.given, t.sized, t.starts_only, t.asked_only), (10, 9, 1, 2), "page 0, 5..=8, 20, 40, 41, 50, 51; asked only: 30, 31");
    assert_eq!(t.recent, 9, "since the last taking: all but page 0");
    assert_eq!(pages_of(false).recent, 0, "taken: the recent set starts again");
    assert_eq!(t.pieces, [64, 64, 64], "every 1 MiB piece of the 4 MiB holds a given page");
    let before = (before.0 + 5 * p, before.1); // the two sized binds above (3 and 2 pages) are counted too
    // Registered homes: an upload heap's buffer is PC memory, a default heap's is the card's.
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let make = |ty, state| {
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let (up, card) = (make(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ), make(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON));
    set_home(c + (1 << 20), 1 << 16, &up, 0);
    set_home(c + (2 << 20), 1 << 16, &card, 0);
    assert!(gpu_at((c + (1 << 20)) as u64, Access::Read, 100).is_some());
    assert!(gpu_at((c + (2 << 20)) as u64, Access::Read, 1000).is_some());
    assert_eq!(home((c + (2 << 20)) as u64).unwrap().pc, 0, "a card home");
    assert_eq!(homes::read_bytes(k), (before.0 + 356, before.1 + 4096), "the upload heap's bind counted, the card's not");
    assert!(slow_line().contains(", views "), "{}", slow_line());
    clear_home(c + (1 << 20), 1 << 16);
    clear_home(c + (2 << 20), 1 << 16);
    // Errors 725 and 726 (runs 5, 7 and s-on; gate6i-v2): an index or vertex buffer the game binds
    // inside a texture's home. A texture has no card address, so the draw path's lookup answered
    // 0 and IASetIndexBuffer got BufferLocation 0 with a size. As `home_covering` does, a texture's
    // home is no buffer's: the lookup answers the memory under it (here the region's).
    let tdesc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..desc };
    let mut t: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut t) }.unwrap();
    let at = c + (3 << 20);
    set_home(at, 1 << 18, t.as_ref().unwrap(), 0);
    let g = gpu_at((at + 0x100) as u64, Access::Read, 64);
    assert!(g.is_some_and(|g| g.0 != 0), "a buffer bound inside a texture's home gets a card address: {g:?}");
    assert_eq!(g.map(|g| g.1), Some(((1 << 20) - 0x100) as u64), "the memory under the texture: the region's, to its end");
    clear_home(at, 1 << 18);
}

/// The GPU window shares only the processor window its own thread made just before (the boot's
/// pair), never one another thread made meanwhile (a parallel test's).
#[test]
fn a_gpu_window_does_not_share_another_threads_window() {
    let _serial = crate::serial();
    let theirs = std::thread::spawn(|| va(1 << 20, 0x20402000, 0x21, 0x4)).join().unwrap();
    let mine = va(1 << 20, 0x20402000, 0x3, 0x801);
    assert_ne!(mine, theirs);
    let cpu = va(1 << 20, 0x20402000, 0x21, 0x4);
    let gpu = va(1 << 20, 0x20402000, 0x3, 0x801);
    // Two windows unless VICTORY_MEM_ONE_POOL_WINDOW=1.
    assert_eq!(gpu == cpu, crate::streaming::one_window(), "its own thread's twin only with one window");
    for addr in [theirs, mine, cpu] {
        freed(addr, 1 << 20, MEM_RELEASE.0);
        unsafe { let _ = VirtualFree(addr as _, 0, MEM_RELEASE); }
    }
    if gpu != cpu {
        freed(gpu, 1 << 20, MEM_RELEASE.0);
        unsafe { let _ = VirtualFree(gpu as _, 0, MEM_RELEASE); }
    }
}

/// Runs `f` on a thread and fails the test if it has not finished in 10 s (a stall).
fn within_10s(what: &str, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    assert!(rx.recv_timeout(std::time::Duration::from_secs(10)).is_ok(), "stalled: {what}");
}

/// A listener takes a lock of its own (stream's), and a thread holding that lock asks mem for
/// something (here a listener registration) at the same moment: mem runs listeners with no lock
/// of its own held, so neither waits for the other.
#[test]
fn a_listener_that_locks_does_not_stall_a_thread_holding_its_lock() {
    let _serial = crate::serial();
    use std::sync::atomic::AtomicBool;
    static THEIRS: Mutex<()> = Mutex::new(());
    static IN_LISTENER: AtomicBool = AtomicBool::new(false);
    static AT: AtomicUsize = AtomicUsize::new(0);
    fn takes_theirs(e: &MapEvent) {
        let (MapEvent::Mapped { va, .. } | MapEvent::Unmapped { va, .. }) = *e;
        if va == AT.load(Ordering::Relaxed) {
            IN_LISTENER.store(true, Ordering::SeqCst);
            drop(THEIRS.lock().unwrap());
        }
    }
    fn other(_: &MapEvent) {}
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    AT.store(a, Ordering::Relaxed);
    on_map(takes_theirs);
    let p = pages(1);
    let p_cleanup = p.clone();
    within_10s("a map's listener against a thread holding the listener's lock", move || {
        let held = THEIRS.lock().unwrap();
        let mapper = std::thread::spawn(move || assert!(map_pages(a, &p)));
        while !IN_LISTENER.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        on_map(other); // mem's own lock, wanted while the listener runs
        drop(held);
        mapper.join().unwrap();
    });
    unmap_pages(a, 1);
    freed(a, 1 << 20, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(1, p_cleanup.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// A dropped home's resource goes to gfx's deferred release, which takes gfx's lock; a thread
/// holding that lock looks a home up at the same moment. mem drops homes outside its locks.
#[test]
fn a_released_home_does_not_stall_a_lookup_from_the_release_hooks_lock_holder() {
    let _serial = crate::serial();
    use std::sync::atomic::AtomicBool;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    static GFX: Mutex<()> = Mutex::new(());
    static IN_HOOK: AtomicBool = AtomicBool::new(false);
    fn release_later(_: ID3D12Resource) {
        IN_HOOK.store(true, Ordering::SeqCst);
        drop(GFX.lock().unwrap());
    }
    set_release_later(release_later);
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 65536, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
    let r = r.unwrap();
    let at = 0x7fff_0000_0000usize; // a game address no test uses
    set_home(at, 65536, &r, 0);
    drop(r);
    within_10s("a home's release against a lookup by the release hook's lock holder", move || {
        let held = GFX.lock().unwrap();
        let clearer = std::thread::spawn(move || clear_home(at, 65536));
        while !IN_HOOK.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let _ = home(at as u64 + 0x100); // mem's homes lock, wanted while the hook waits
        drop(held);
        clearer.join().unwrap();
    });
}

/// The game's own VirtualFree: the region and every home over it go at once (the address can
/// come back before a new region lands there); a placeholder split changes nothing.
#[test]
fn a_game_virtual_free_forgets_the_region_and_its_homes() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    let base = va(1 << 20, 0x20003000, 0x183, 0x22004);
    assert!(region_at(base).is_some());
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 65536, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
    set_home(base + 0x10000, 65536, &r.unwrap(), 0);
    freed(base, 1 << 20, 0x8000 | 0x2); // a placeholder kept: nothing of ours changes
    assert!(region_at(base).is_some());
    freed(base, 0, 0x8000);
    assert!(region_at(base).is_none(), "the region goes at the release");
    assert!(home(base as u64 + 0x10000).is_none(), "and the home over it");
    unsafe { let _ = VirtualFree(base as _, 0, MEM_RELEASE); }
}

/// XMemVirtualQuery(process, address, info) as the header declares it: Windows' answer for the
/// address, the class flags of our region, and 0 (no write) for a null buffer.
#[test]
fn virtual_query_answers_the_consoles_shape() {
    let _serial = crate::serial();
    let a = va(1 << 20, 0x20402000, 0x21, 0x4);
    let mut i = std::mem::MaybeUninit::<crate::BasicInformation>::zeroed();
    assert_eq!(crate::virtual_query(usize::MAX, a + 0x1234, i.as_mut_ptr()), 1);
    let i = unsafe { i.assume_init() };
    assert_eq!(i.allocation_base, a);
    assert_eq!(i.base, a + 0x1000);
    let flags = crate::state().regions.iter().find(|r| r.base == a).unwrap().flags;
    assert_eq!((i.flags, i.tag_code, i.tag), (flags, 0, [0; 4]));
    assert_eq!(crate::virtual_query(usize::MAX, a, std::ptr::null_mut()), 0);
}

/// (lane I1, run 19's 1,120 views made null) A buffer's part at an address a texture's home holds
/// is never the texture: `buffer_home` answers an enclosing buffer home there, an inner buffer
/// home as itself, and none where no buffer holds the bytes (no enclosing home, no region).
#[test]
fn a_buffers_home_under_a_texture_is_never_the_texture() {
    let _serial = crate::serial();
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let make = |desc: D3D12_RESOURCE_DESC| {
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let buf = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 20, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let tex = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D, Width: 32, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let (big, t, small) = (make(buf), make(tex), make(D3D12_RESOURCE_DESC { Width: 65536, ..buf }));
    let at = 0x7ffd_0000_0000usize; // a game address no other test uses
    set_home(at, 65536, &t, 0);
    set_home(at + 65536, 65536, &small, 0);
    // No enclosing home and no region: no buffer holds the texture's bytes.
    assert!(home(at as u64 + 0x700).is_some_and(|h| !h.is_buffer()), "the address's own home is the texture");
    assert!(buffer_home(at as u64 + 0x700, Access::Read).is_none(), "never the texture");
    // An enclosing buffer home: the bytes under the texture are its.
    set_outer_home(at, 1 << 20, &big, 0);
    let h = buffer_home(at as u64 + 0x700, Access::Read).expect("the enclosing buffer");
    assert_eq!((h.resource.as_raw(), h.offset), (big.as_raw(), 0x700));
    // An inner buffer home answers itself.
    let h = buffer_home(at as u64 + 65536 + 0x40, Access::Read).expect("the inner buffer");
    assert_eq!((h.resource.as_raw(), h.offset), (small.as_raw(), 0x40));
    clear_home(at, 65536);
    clear_home(at + 65536, 65536);
    clear_outer_home(at);
}

/// A small resource's home at the start of a bigger buffer's range (one allocation on the
/// console): a lookup of the whole range answers the enclosing home, one of the small range the
/// small home.
#[test]
fn a_covering_home_holds_the_whole_range_past_an_inner_one() {
    let _serial = crate::serial();
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let buffer = |width: u64| {
        let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let (small, big) = (buffer(65536), buffer(1 << 20));
    let at = 0x7ffe_0000_0000usize; // a game address no other test uses
    set_outer_home(at, 1 << 20, &big, 0);
    set_home(at, 65536, &small, 0);
    let whole = home_covering(at as u64, 1 << 20, Access::Read).expect("the enclosing home");
    assert_eq!((whole.resource.as_raw(), whole.offset, whole.contiguous), (big.as_raw(), 0, 1 << 20));
    let part = home_covering(at as u64 + 0x100, 0x100, Access::Read).expect("the inner home");
    assert_eq!((part.resource.as_raw(), part.offset), (small.as_raw(), 0x100));
    // The draw path's lookup answers what `home` does, inner and enclosing alike.
    for a in [at + 0x100, at + 65536 + 0x40] {
        let h = home(a as u64).unwrap();
        assert_eq!(gpu_at(a as u64, Access::Read, 0), Some((h.gpu, h.contiguous)));
    }
    assert!(home_covering(at as u64, 2 << 20, Access::Read).is_none(), "no home holds more than the range");
    clear_home(at, 65536);
    // A texture's home is no buffer's: a small buffer in the rest of its range is the memory
    // under it (gate4g's raw view 0xd600 into a 128x72 R32 texture's home).
    let tdesc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 128, Height: 72, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_FLOAT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
    let mut t: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut t) }.unwrap();
    let t = t.unwrap();
    set_home(at, 65536, &t, 0);
    assert!(!home(at as u64 + 0xd600).unwrap().is_buffer(), "the texture is the home at its address");
    let under = home_covering(at as u64 + 0xd600, 0x7fc, Access::Read).expect("the enclosing buffer");
    assert_eq!((under.resource.as_raw(), under.offset), (big.as_raw(), 0xd600));
    clear_home(at, 65536);
    clear_outer_home(at);
}

/// Card memory by owner: a committed card buffer and a card heap count against their owner from
/// their creation, and leave the figure when the runtime destroys them; upload memory is not
/// card memory.
#[test]
fn card_memory_is_counted_by_owner_until_released() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let owner = "ledger test";
    let of = || ledger::owners().into_iter().find(|o| o.0 == owner).map_or((0, 0), |o| (o.1, o.2));
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 20, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    let make = |ty| {
        let mut r: Option<ID3D12Resource> = None;
        let state = if ty == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let (card, upload) = (make(D3D12_HEAP_TYPE_DEFAULT), make(D3D12_HEAP_TYPE_UPLOAD));
    ledger::resource(owner, &card);
    ledger::resource(owner, &upload);
    assert_eq!(of(), (1 << 20, 1), "the card buffer only");
    let mine = || ledger::largest(usize::MAX).into_iter().filter(|x| x.0 == owner).collect::<Vec<_>>();
    assert_eq!(mine().len(), 1, "listed among the largest");
    assert!(mine()[0].1 == 1 << 20 && mine()[0].2.contains("1048576x1x1"), "{:?}", mine());
    let mut h: Option<ID3D12Heap> = None;
    unsafe { dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: 4 << 20, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..Default::default() }, &mut h) }.unwrap();
    let h = h.unwrap();
    ledger::heap(owner, &h);
    let mut p: Option<ID3D12Resource> = None;
    unsafe { dev.CreatePlacedResource(&h, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut p) }.unwrap();
    let p = p.unwrap();
    assert_eq!(of(), (5 << 20, 2));
    drop((card, upload));
    assert_eq!(of(), (4 << 20, 1), "the buffer left the figure with its destruction");
    assert!(mine().is_empty(), "and left the list");
    drop((p, h));
    assert_eq!(of(), (0, 0));
}

/// Over the budget the givers are asked for the excess and its margin, in order, until it is
/// given; at or under the budget nobody is asked.
#[test]
fn over_the_budget_the_givers_are_asked_for_the_excess() {
    let _serial = crate::serial();
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ASKED_FIRST: AtomicU64 = AtomicU64::new(0);
    static ASKED_SECOND: AtomicU64 = AtomicU64::new(0);
    residency::on_over_budget("test giver one", |want| {
        ASKED_FIRST.store(want, Relaxed);
        100 << 20
    });
    residency::on_over_budget("test giver two", |want| {
        ASKED_SECOND.store(want, Relaxed);
        u64::MAX
    });
    assert_eq!(residency::pressure(9000 << 20, 9000 << 20), 0);
    assert_eq!(ASKED_FIRST.load(Relaxed), 0, "at the budget: nobody asked");
    let given = residency::pressure(9500 << 20, 9000 << 20);
    assert_eq!(ASKED_FIRST.load(Relaxed), (500 + 256) << 20, "the excess and the margin");
    assert_eq!(ASKED_SECOND.load(Relaxed), (400 + 256) << 20, "the rest, from the next");
    assert_eq!(given, (500 + 256) << 20, "never more than asked");
}

/// Contract R5: over the budget with no giver registered (gate5v: stream had none), nothing is
/// asked, nothing given, and nothing stops (a stop would end this test's process).
#[test]
fn over_the_budget_with_no_giver_nothing_happens() {
    assert_eq!(residency::ask(&[], 12_000 << 20, 9_200 << 20), 0);
    assert_eq!(residency::ask(&[], u64::MAX, 1), 0);
}

/// Streamed textures' memory (stream's, no buffers in it) gets low residency priority; the
/// game's targets, the pool and any buffer keep the normal one.
#[test]
fn only_streamed_textures_are_marked_for_demotion_first() {
    let _serial = crate::serial();
    assert!(residency::streamed_texture("stream: tile heaps", true));
    assert!(residency::streamed_texture("stream: textures", true));
    assert!(!residency::streamed_texture("stream: buffers", false));
    assert!(!residency::streamed_texture("stream: tile heaps", false), "a heap that can hold buffers");
    assert!(!residency::streamed_texture("the game's resources", true));
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::*};
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let lowered = || host::counters().into_iter().find(|c| c.0.contains("marked low residency priority")).map_or(0, |c| c.1);
    let heap = |flags| {
        let mut h: Option<ID3D12Heap> = None;
        unsafe { dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: 1 << 20, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Flags: flags, ..Default::default() }, &mut h) }.unwrap();
        h.unwrap()
    };
    let before = lowered();
    let (t, b) = (heap(D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES), heap(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS));
    ledger::heap("stream: tile heaps", &t);
    ledger::heap("stream: tile heaps", &b);
    assert_eq!(lowered(), before + 1, "the texture heap only");
}

/// Reserved resources, debug layer on (its own process: `cargo test -p mem reserved -- --ignored`):
/// a home set on a reserved texture, stream's window parts over a reserved buffer, and the ledger
/// handed a reserved texture raise no Direct3D message (gate boot1: error 901 at every home set).
#[test]
#[ignore]
fn reserved_resources_take_homes_and_the_ledger_with_no_debug_message() {
    use windows::core::Interface;
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::*, Dxgi::*};
    let dev: ID3D12Device = unsafe {
        let mut dbg: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut dbg).unwrap();
        dbg.unwrap().EnableDebugLayer();
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let q: ID3D12InfoQueue = dev.cast().unwrap();
    attach_device(&dev);
    let reserved = |d: D3D12_RESOURCE_DESC| {
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateReservedResource(&d, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.unwrap();
        r.unwrap()
    };
    let one = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
    let tex = reserved(D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: one, Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..Default::default() });
    let buf = reserved(D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 1 << 20, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: one, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() });
    let before = unsafe { q.GetNumStoredMessages() };
    let c = va(4 << 20, 0x20003000, 0x183, 0x22004);
    set_home(c, 1 << 16, &tex, 0);
    assert_eq!(home(c as u64).map(|h| h.pc), Some(0), "a texture's home is the card's");
    set_outer_homes_filled(&[(c + (1 << 20), 1 << 20, buf.clone())], |_| true);
    assert_eq!(home((c + (1 << 20)) as u64).map(|h| h.pc), Some(0), "a window over tiles is the card's");
    ledger::resource("reserved test", &tex);
    let messages: Vec<String> = (before..unsafe { q.GetNumStoredMessages() }).filter_map(|i| unsafe {
        let mut n = 0;
        q.GetMessage(i, None, &mut n).ok()?;
        let mut b = vec![0u8; n];
        let m = b.as_mut_ptr() as *mut D3D12_MESSAGE;
        q.GetMessage(i, Some(m), &mut n).ok()?;
        Some(String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength)).into_owned())
    }).collect();
    assert!(messages.is_empty(), "debug layer: {messages:?}");
    // The layer does report it: asking the reserved buffer directly is one message.
    let mut p = D3D12_HEAP_PROPERTIES::default();
    let n = unsafe { q.GetNumStoredMessages() };
    let _ = unsafe { buf.GetHeapProperties(Some(&mut p), None) };
    assert!(unsafe { q.GetNumStoredMessages() } > n, "the debug layer reports a reserved resource asked for its heap");
    clear_home(c, 1 << 16);
    clear_outer_home(c + (1 << 20));
}

/// VICTORY_MEM_POOL_IN_PC=1 on the software renderer, debug layer on (its own process: the pool is
/// one per process; `cargo test -p mem pool_in_pc -- --ignored`): with the device there first, the
/// pool is answered at once in PC memory (no fence, no driver wait), takes the game's
/// unordered-access view with no debug-layer error (gate5a's error 340 on an upload heap), and
/// the card copies the game's bytes out of it.
#[test]
#[ignore]
fn pool_in_pc_takes_unordered_access_and_waits_for_nothing() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    card::set_in_pc();
    let _gh_pc = resources::force_graphics_heap_on_card(false);
    let dev: ID3D12Device = unsafe {
        let mut dbg: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut dbg).unwrap();
        dbg.unwrap().EnableDebugLayer();
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let q: ID3D12InfoQueue = dev.cast().unwrap();
    attach_device(&dev);
    let size = 64 << 20;
    let t = std::time::Instant::now();
    let base = va(size, 0x20003000, 0x283, 0x2404);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    assert_ne!(base, 0);
    assert!(ms < 1000.0, "the pool waited {ms:.0} ms");
    assert_eq!(region_at(base).map(|r| r.home), Some(Home::WriteOnlyPool));
    assert!(card::write_only_heaps().is_empty(), "no card heap");
    unsafe { *((base + 0x1000) as *mut u64) = 0x5eed_1234 };
    // The graphics heap (its parts declared, then pages mapped) and an uncached commit: in PC
    // memory too, no fence raised at all (gate5e: the graphics heap's move took the driver's wait).
    let gh = va(4 << 20, 0x42000, 0x7, 0x1);
    unsafe { windows::Win32::System::Memory::VirtualFree(gh as _, 1 << 20, pages::SPLIT).unwrap() };
    assert_eq!(virtual_alloc(gh, 1 << 20, 0x20406000, 0x27, 0x8404), gh);
    assert_eq!(virtual_alloc(gh + (1 << 20), 3 << 20, 0x20406000, 0x27, 0x2404), gh + (1 << 20));
    let gp = pages(64);
    assert_eq!(map(gh, &gp), gh);
    unsafe { *((gh + 0x100) as *mut u64) = 0x6a6a };
    let uc = va(1 << 20, 0x20401000, 0x283, 0x42404);
    assert_ne!(uc, 0);
    assert_eq!(resources::graphics_heap_refused(), 0, "VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=0 keeps the graphics heap in PC memory without trying a move");
    assert_eq!(card::FENCES.get(), 0, "no address-space fence");
    assert!(resources::piece_ranges().is_empty(), "the graphics heap stays PC memory");
    let g = home((gh + 0x100) as u64).expect("the graphics heap opened for the card");
    assert!(g.is_buffer());
    assert_ne!(g.pc, 0, "the graphics heap's binds reach the census of reads over the bus");
    // A card-written buffer in the pool stays a window of its opened buffer, so a view past the
    // buffer's own length (the game's: gate5g, 4 elements at byte 80 of an 80-byte buffer) still
    // lies in memory the card can view; a card-written texture gets a card heap of its own.
    let uav = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    assert!(matches!(resources::buffer_made((base + 0x20000) as u64, 80, uav), resources::ResourceHome::PcMemory), "a buffer: a window of the pool");
    let w = home((base + 0x20000 + 80) as u64).expect("past the buffer's end: still the pool's opened buffer");
    assert!(w.is_buffer() && w.contiguous >= 8);
    assert!(matches!(resources::resource_made((base + 0x40000) as u64, 0x10000, uav), resources::ResourceHome::Card), "a texture: a card heap");
    resources::resource_released((base + 0x40000) as u64);
    // The same in the placeholder area: a card-written buffer is its opened PC memory (X-703).
    let ph = va(1 << 20, 0x20402000, 0x23, 0x2404);
    assert_eq!(map(ph, &pages(1)), ph);
    assert!(matches!(resources::buffer_made(ph as u64, 80, uav), resources::ResourceHome::PcMemory), "a placeholder-area buffer: PC memory opened for the card");
    assert!(home((ph + 80) as u64).is_some_and(|h| h.is_buffer()));
    let h = home((base + 0x1000) as u64).expect("the pool's PC memory opened for the card");
    assert!(h.is_buffer() && h.offset >= 0x1000);
    assert_ne!(h.pc, 0, "the pool's binds reach the census of reads over the bus");
    unsafe {
        let views: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let v = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D12_UAV_DIMENSION_BUFFER, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: h.offset / 4, NumElements: 115200, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() } } };
        dev.CreateUnorderedAccessView(&h.resource, None, Some(&v), views.GetCPUDescriptorHandleForHeapStart());
        let errors: Vec<String> = (0..q.GetNumStoredMessages()).filter_map(|i| {
            let mut n = 0;
            q.GetMessage(i, None, &mut n).ok()?;
            let mut b = vec![0u8; n];
            let m = b.as_mut_ptr() as *mut D3D12_MESSAGE;
            q.GetMessage(i, Some(m), &mut n).ok()?;
            ((*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0).then(|| String::from_utf8_lossy(std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength)).into_owned())
        }).collect();
        assert!(errors.is_empty(), "debug layer: {errors:?}");
        assert!(dev.GetDeviceRemovedReason().is_ok());
        // The card reads the game's bytes there.
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None).unwrap();
        let rd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 64, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        l.CopyBufferRegion(&rb, 0, &h.resource, h.offset, 8);
        l.CopyBufferRegion(&rb, 8, &g.resource, g.offset, 8);
        l.Close().unwrap();
        cq.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cq.Signal(&f, 1).unwrap();
        let e = CreateEventW(None, false, false, None).unwrap();
        f.SetEventOnCompletion(1, e).unwrap();
        WaitForSingleObject(e, INFINITE);
        let mut out = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut out)).unwrap();
        assert_eq!(*(out as *const u64), 0x5eed_1234);
        assert_eq!(*(out as *const u64).add(1), 0x6a6a, "the card reads the graphics heap's bytes");
    }
    println!("pool of {} MiB answered in {ms:.0} ms in PC memory; the card read it and took the view", size >> 20);
}

/// 64 KiB placed buffer phase aliases (`aligned_home`) allow 12-byte typed views
/// (`DXGI_FORMAT_R32G32B32_FLOAT`) at offsets with `off % 12 == 4` or `8` to land on an exact
/// 12-byte element boundary without extra memory, and read the exact same underlying bytes.
#[test]
fn aligned_home_provides_64kib_phase_aliases_for_12_byte_elements() {
    let _serial = crate::serial();
    use windows::core::Interface;
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::*, Dxgi::*};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    attach_device(&dev);
    let base = va(1 << 20, 0x20003000, 0x183, 0x22004);
    let p0 = home_for(base as u64, Access::Read).expect("opened heap phase 0");
    let opened_before = homes::opened_bytes();

    // Offsets at +128 KiB + 0x10 (mod 12 == 0), +128 KiB + 0x14 (mod 12 == 4 -> phase 1),
    // and +128 KiB + 0x18... wait: 0x20000 % 12 == 8!
    // Check explicit offsets matching real 16-byte-aligned game offsets:
    //   0x20010 % 12 == 0,  0x20020 % 12 == 4 (phase 1: -0x10000 -> 0x10020 % 12 == 0),
    //   0x20030 % 12 == 8 (phase 2: -0x20000 -> 0x00030 % 12 == 0).
    let (off_m4, off_m8) = (0x20020usize, 0x20030usize);
    assert_eq!(off_m4 % 12, 4);
    assert_eq!(off_m8 % 12, 8);
    unsafe {
        std::ptr::write_unaligned((base + off_m4) as *mut [f32; 3], [1.25, 2.5, 3.75]);
        std::ptr::write_unaligned((base + off_m8) as *mut [f32; 3], [4.5, 5.25, 6.0]);
    }
    let h1 = aligned_home((base + off_m4) as u64, 12).expect("phase 1 alias for mod-4 offset");
    let h2 = aligned_home((base + off_m8) as u64, 12).expect("phase 2 alias for mod-8 offset");
    assert_eq!(h1.offset, (off_m4 - 0x10000) as u64);
    assert_eq!(h1.offset % 12, 0);
    assert_eq!(h2.offset, (off_m8 - 0x20000) as u64);
    assert_eq!(h2.offset % 12, 0);
    assert_ne!(h1.resource.as_raw(), p0.resource.as_raw());
    assert_ne!(h2.resource.as_raw(), p0.resource.as_raw());
    assert_eq!(homes::opened_bytes(), opened_before, "phase aliases add zero opened memory");

    // Create real R32G32B32_FLOAT SRVs and read back the bytes through the phase aliases on WARP.
    unsafe {
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, ..Default::default() }).unwrap();
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        for (i, h) in [&h1, &h2].into_iter().enumerate() {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: h.offset / 12, NumElements: 1, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
                },
            };
            dev.CreateShaderResourceView(&h.resource, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * inc });
        }
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None).unwrap();
        let rd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 64, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        l.CopyBufferRegion(&rb, 0, &h1.resource, h1.offset, 12);
        l.CopyBufferRegion(&rb, 16, &h2.resource, h2.offset, 12);
        l.Close().unwrap();
        cq.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cq.Signal(&f, 1).unwrap();
        let e = CreateEventW(None, false, false, None).unwrap();
        f.SetEventOnCompletion(1, e).unwrap();
        WaitForSingleObject(e, INFINITE);
        let mut out = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut out)).unwrap();
        assert_eq!(std::ptr::read_unaligned(out as *const [f32; 3]), [1.25, 2.5, 3.75]);
        assert_eq!(std::ptr::read_unaligned((out as *const u8).add(16) as *const [f32; 3]), [4.5, 5.25, 6.0]);
    }
}

/// 64 KiB placed buffer phase aliases (`aligned_home`) also cover `GPU_UPLOAD` card heaps
/// (`card::COMMITS` / `card::POOL` / `resources::PIECES`) so 12-byte typed views
/// (`DXGI_FORMAT_R32G32B32_FLOAT`) at mod-4 / mod-8 offsets stay typed instead of falling back raw.
#[test]
fn aligned_home_provides_64kib_phase_aliases_on_gpu_upload_card_heap() {
    let _serial = crate::serial();
    use windows::core::Interface;
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::*, Dxgi::*};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let mut d: Option<ID3D12Device> = None;
        D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    attach_device(&dev);
    let Some(base) = card::commit_on_card(1 << 20, false) else {
        // Adapter without GPU_UPLOAD support: nothing to verify here.
        return;
    };
    let p0 = home(base as u64).expect("card heap phase 0 home");
    assert_eq!(p0.pc, 0, "GPU_UPLOAD commit is card-homed");

    let (off_m4, off_m8) = (0x20020usize, 0x20030usize);
    assert_eq!(off_m4 % 12, 4);
    assert_eq!(off_m8 % 12, 8);
    unsafe {
        std::ptr::write_unaligned((base + off_m4) as *mut [f32; 3], [7.25, 8.5, 9.75]);
        std::ptr::write_unaligned((base + off_m8) as *mut [f32; 3], [10.5, 11.25, 12.0]);
    }
    let h1 = aligned_home((base + off_m4) as u64, 12).expect("phase 1 alias on GPU_UPLOAD heap");
    let h2 = aligned_home((base + off_m8) as u64, 12).expect("phase 2 alias on GPU_UPLOAD heap");
    assert_eq!(h1.offset, (off_m4 - 0x10000) as u64);
    assert_eq!(h1.offset % 12, 0);
    assert_eq!(h1.pc, 0);
    assert_eq!(h1.gpu, p0.gpu + off_m4 as u64);
    assert_eq!(h2.offset, (off_m8 - 0x20000) as u64);
    assert_eq!(h2.offset % 12, 0);
    assert_eq!(h2.pc, 0);
    assert_eq!(h2.gpu, p0.gpu + off_m8 as u64);
    assert_ne!(h1.resource.as_raw(), p0.resource.as_raw());
    assert_ne!(h2.resource.as_raw(), p0.resource.as_raw());
    // Second call returns the exact cached placed alias without creating a new resource.
    let h1_cached = aligned_home((base + off_m4) as u64, 12).expect("cached phase 1 alias");
    assert_eq!(h1_cached.resource.as_raw(), h1.resource.as_raw());

    unsafe {
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, ..Default::default() }).unwrap();
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        for (i, h) in [&h1, &h2].into_iter().enumerate() {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: h.offset / 12, NumElements: 1, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
                },
            };
            dev.CreateShaderResourceView(&h.resource, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + i * inc });
        }
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let al: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &al, None).unwrap();
        let rd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 64, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        l.CopyBufferRegion(&rb, 0, &h1.resource, h1.offset, 12);
        l.CopyBufferRegion(&rb, 16, &h2.resource, h2.offset, 12);
        l.Close().unwrap();
        cq.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cq.Signal(&f, 1).unwrap();
        let e = CreateEventW(None, false, false, None).unwrap();
        f.SetEventOnCompletion(1, e).unwrap();
        WaitForSingleObject(e, INFINITE);
        let mut out = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut out)).unwrap();
        assert_eq!(std::ptr::read_unaligned(out as *const [f32; 3]), [7.25, 8.5, 9.75]);
        assert_eq!(std::ptr::read_unaligned((out as *const u8).add(16) as *const [f32; 3]), [10.5, 11.25, 12.0]);

        // An inner registered home (e.g. a promoted DEFAULT buffer) shadowing a sub-range must
        // prevent `aligned_home` from aliasing the underlying card heap.
        let mut inner: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut inner).unwrap();
        let inner = inner.unwrap();
        set_home(base + 0x20000, 0x10000, &inner, 0);
        assert!(aligned_home((base + off_m4) as u64, 12).is_none(), "shadowed inner home must not alias underlying card heap");
        assert!(aligned_home((base + 0x30020) as u64, 12).is_some(), "unshadowed range outside inner home still aliases");
        clear_home(base + 0x20000, 0x10000);
        assert!(aligned_home((base + off_m4) as u64, 12).is_some(), "alias resumes after inner home is cleared");
    }
}

/// Lock-free `pool_page_bytes` agrees with `pool_page_number` + `page_bytes` on both the cached
/// section-view fast path and when a pool page has moved onto a card heap (`CARD_PAGES`).
#[test]
fn pool_page_bytes_matches_page_bytes_and_honors_card_pages() {
    let _serial = crate::serial();
    let cpu = va(4 * PAGE, 0x2040_2000, 0x21, 0x04);
    let gpu = va(4 * PAGE, 0x2040_2000, 0x03, 0x801);
    assert!(cpu != 0 && gpu != 0);
    let mut n = 4u64;
    let mut pages = [0u64; 4];
    assert_ne!(unsafe { allocate_physical_pages(streaming::POOL_PAGE_FLAGS, &mut n, pages.as_mut_ptr()) }, 0);
    assert_eq!(n, 4);

    // First call populates the lock-free cache; subsequent calls hit the fast path.
    for idx in 0..4u32 {
        let expected = pool_page_number(idx).and_then(page_bytes).expect("page_bytes");
        let got = pool_page_bytes(idx).expect("pool_page_bytes");
        assert_eq!(got, expected, "index {idx} agrees on cold/warm path");
    }
    assert!(pool_page_bytes(4).is_none(), "out-of-range pool index returns None");

    // Simulate page 2 living in CARD_PAGES: `pool_page_bytes(2)` must return the card pointer,
    // not the underlying PC section view.
    let pn2 = pool_page_number(2).unwrap();
    let fake_card_va = 0x1234_0000usize;
    {
        let mut c = CARD_PAGES.write().unwrap();
        c.0.insert(fake_card_va, pn2);
        c.1.insert(pn2, fake_card_va);
        sync_card_pages_meta(&c);
    }
    assert_eq!(pool_page_bytes(2), Some(fake_card_va as *mut u8), "CARD_PAGES overrides section view");
    assert_eq!(pool_page_bytes(1), pool_page_number(1).and_then(page_bytes), "other pages still read section view");

    // Clean up CARD_PAGES and allocated pages/windows.
    card_pages_gone(fake_card_va, PAGE);
    assert_eq!(CARD_PAGES_COUNT.load(Ordering::Acquire), 0);
    assert_eq!(pool_page_bytes(2), pool_page_number(2).and_then(page_bytes));
    freed(cpu, 4 * PAGE, MEM_RELEASE.0);
    if gpu != cpu {
        freed(gpu, 4 * PAGE, MEM_RELEASE.0);
    }
    unsafe {
        free_physical_pages(4, pages.as_ptr());
        let _ = VirtualFree(cpu as _, 0, MEM_RELEASE);
        if gpu != cpu {
            let _ = VirtualFree(gpu as _, 0, MEM_RELEASE);
        }
    }
}

/// Read-only lookups (`page_of`, warm `page_bytes`, `pool_page_number`, `figures`,
/// `resources::resource_spans`) read `SECTIONS_CACHE` / `VIEWS_CACHE` / `REGIONS_CACHE` and
/// complete immediately even while another thread holds the global `mem::STATE` mutex.
#[test]
fn cached_readers_do_not_block_on_mem_state_lock() {
    let _serial = crate::serial();
    let a = va(2 * PAGE, 0x2040_2000, 0x23, 0x2404);
    let p = pages(2);
    assert_eq!(map(a, &p), a);
    // Warm the section's own view once before holding `STATE`.
    let expected_ptr = page_bytes(p[0]).expect("warm page_bytes") as usize;
    let expected_of = page_of(p[0]).expect("page_of");

    let p0 = p[0];
    let (tx, rx) = std::sync::mpsc::channel();
    let _hold = state();
    let t = std::thread::spawn(move || {
        assert_eq!(page_of(p0), Some(expected_of));
        assert_eq!(page_bytes(p0).map(|x| x as usize), Some(expected_ptr));
        assert!(resources::resource_spans(a as u64, PAGE as u64).is_none());
        let f = figures();
        assert!(f.pc.iter().sum::<usize>() + f.pages_nowhere > 0);
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(2)).expect("cached readers must not block on mem::STATE");
    drop(_hold);
    t.join().unwrap();

    unsafe {
        let _ = map_physical_pages(a, 2, std::ptr::null());
        free_physical_pages(2, p.as_ptr());
    }
    freed(a, 2 * PAGE, MEM_RELEASE.0);
    unsafe {
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// Virtual-only streaming GPU window: `map_pages` / `unmap_pages` skip `MapViewOfFile3` and
/// `UnmapViewOfFile2` while preserving `page_at`, and an unexpected processor read/write faults
/// into the VEH safety net which materializes that tile on demand and increments
/// `GPU_WIN_FAULT_MATERIALIZED`.
#[test]
fn virtual_gpu_window_skips_vm_calls_and_veh_materializes_on_touch() {
    let _serial = crate::serial();
    let cpu = va(4 * PAGE, 0x2040_2000, 0x21, 0x04);
    let gpu = va(4 * PAGE, 0x2040_2000, 0x03, 0x801);
    assert!(cpu != 0 && gpu != 0 && gpu != cpu);
    assert!(gpu_window_virtual_only_active(), "virtual-only GPU window should be active by default");
    let mut n = 4u64;
    let mut pg = [0u64; 4];
    assert_ne!(unsafe { allocate_physical_pages(streaming::POOL_PAGE_FLAGS, &mut n, pg.as_mut_ptr()) }, 0);
    unsafe { *(page_bytes(pg[1]).unwrap().add(32) as *mut u64) = 0xCAFE_BABE_1234_5678 };

    let maps0 = pages::MAP_VIEW_CALLS.get();
    let unmaps0 = pages::UNMAP_VIEW_CALLS.get();
    let skip_m0 = pages::GPU_WIN_MAPS_SKIPPED.get();
    let skip_u0 = pages::GPU_WIN_UNMAPS_SKIPPED.get();
    let fault0 = streaming::GPU_WIN_FAULT_MATERIALIZED.get();

    assert!(map_pages(gpu + PAGE, &pg[1..3]));
    assert_eq!(pages::MAP_VIEW_CALLS.get(), maps0, "virtual GPU window map must not call MapViewOfFile3");
    assert_eq!(pages::GPU_WIN_MAPS_SKIPPED.get(), skip_m0 + 2);
    assert_eq!(page_at(gpu + PAGE), page_of(pg[1]));
    assert_eq!(page_at(gpu + 2 * PAGE), page_of(pg[2]));

    // Trigger VEH safety net via a stray processor read and write on tile 1 (tile 2 stays virtual).
    let seen = unsafe { std::ptr::read_volatile((gpu + PAGE + 32) as *const u64) };
    assert_eq!(seen, 0xCAFE_BABE_1234_5678, "VEH safety net must materialize real view with exact section bytes");
    assert_eq!(streaming::GPU_WIN_FAULT_MATERIALIZED.get(), fault0 + 1);
    unsafe { std::ptr::write_volatile((gpu + PAGE + 40) as *mut u64, 0xDEAD_BEEF) };
    assert_eq!(unsafe { *(page_bytes(pg[1]).unwrap().add(40) as *const u64) }, 0xDEAD_BEEF);

    // Concurrent multi-threaded fault on tile 2: 4 threads read the same unmaterialized virtual
    // tile simultaneously; one materializes it and any racing threads recover via `AlreadyReady`.
    unsafe { *(page_bytes(pg[2]).unwrap().add(64) as *mut u64) = 0x1122_3344_5566_7788 };
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let addr = gpu + 2 * PAGE + 64;
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let b = barrier.clone();
            std::thread::spawn(move || {
                b.wait();
                unsafe { std::ptr::read_volatile(addr as *const u64) }
            })
        })
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), 0x1122_3344_5566_7788, "concurrent GPU-window fault must recover cleanly");
    }
    assert_eq!(streaming::GPU_WIN_FAULT_MATERIALIZED.get(), fault0 + 2);

    // Unmapping both tiles: both tile 1 and tile 2 were materialized (2 real UnmapViewOfFile2),
    // while mapping a fresh tile 3 and unmapping it untouched stays virtual (1 skipped unmap).
    assert!(map_pages(gpu + 3 * PAGE, &pg[3..4]));
    unmap_pages(gpu + PAGE, 3);
    assert_eq!(pages::UNMAP_VIEW_CALLS.get(), unmaps0 + 2);
    assert_eq!(pages::GPU_WIN_UNMAPS_SKIPPED.get(), skip_u0 + 1);
    assert!(page_at(gpu + PAGE).is_none() && page_at(gpu + 2 * PAGE).is_none() && page_at(gpu + 3 * PAGE).is_none());

    freed(gpu, 4 * PAGE, MEM_RELEASE.0);
    freed(cpu, 4 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, pg.as_ptr());
        let _ = VirtualFree(gpu as _, 0, MEM_RELEASE);
        let _ = VirtualFree(cpu as _, 0, MEM_RELEASE);
    }
}

/// If a streaming window was released without going through `freed`, recording a new non-part
/// region overlapping its range clears stale streaming-window bounds and placeholder tracking so
/// later maps into the reused address are never mistaken for virtual GPU or deferred CPU windows.
#[test]
fn reused_va_after_unseen_free_clears_stale_streaming_window_bounds() {
    let _serial = crate::serial();
    let cpu = va(4 * PAGE, 0x2040_2000, 0x21, 0x04);
    let gpu = va(4 * PAGE, 0x2040_2000, 0x03, 0x801);
    assert!(cpu != 0 && gpu != 0 && gpu != cpu);
    assert!(streaming::is_virtual_gpu_window(gpu, PAGE));
    assert!(streaming::is_deferred_cpu_window(cpu, PAGE));

    // Record replacement regions over both ranges without calling `freed` first.
    {
        let mut s = state();
        s.record(Region { base: gpu, size: 4 * PAGE, ty: 0x2040_2000, flags: 0x23, protect: 0x2404, kind: Kind::PerFrame, home: Home::Placeholder, what: "write-only placeholder area" });
        s.record(Region { base: cpu, size: 4 * PAGE, ty: 0x2040_2000, flags: 0x23, protect: 0x2404, kind: Kind::PerFrame, home: Home::Placeholder, what: "write-only placeholder area" });
    }
    assert!(!streaming::is_virtual_gpu_window(gpu, PAGE), "overlapping region must clear stale GPU window bounds");
    assert!(!streaming::is_deferred_cpu_window(cpu, PAGE), "overlapping region must clear stale CPU window bounds");

    freed(gpu, 4 * PAGE, MEM_RELEASE.0);
    freed(cpu, 4 * PAGE, MEM_RELEASE.0);
    unsafe {
        let _ = VirtualFree(gpu as _, 0, MEM_RELEASE);
        let _ = VirtualFree(cpu as _, 0, MEM_RELEASE);
    }
}

/// Placeholder tracking splits and coalesces before `MapViewOfFile3`: fragmenting a reservation
/// into single-page placeholders and then mapping a multi-page run coalesces the fragments with
/// zero `TRACKED_MAP_FALLBACK`, and two distinct reservations are never coalesced together.
#[test]
fn placeholder_tracking_coalesces_fragments_without_fallback() {
    let _serial = crate::serial();
    let a = va(8 * PAGE, 0x2040_2000, 0x23, 0x2404);
    let anchor = pages(1);
    let p = pages(4);
    let fb0 = pages::TRACKED_MAP_FALLBACK.get();
    let coal0 = pages::PLACEHOLDERS_COALESCED.get();

    // Keep tile 0 mapped as an anchor so unmapping tiles 1..5 leaves the region fragmented
    // (mirroring real gameplay where whole-region coalesce cannot run while other views live).
    assert_eq!(map(a, &anchor), a);

    // Fragment `[a + PAGE, a + 5*PAGE)` into four separate 64 KiB placeholders by mapping & unmapping individually.
    for k in 0..4 {
        assert_eq!(map(a + (k + 1) * PAGE, &p[k..k + 1]), a + (k + 1) * PAGE);
    }
    for k in 0..4 {
        assert_eq!(unsafe { map_physical_pages(a + (k + 1) * PAGE, 1, std::ptr::null()) }, a + (k + 1) * PAGE);
    }
    // Map all 4 consecutive pages as one multi-page run across the 4 fragments: must coalesce in one shot.
    let maps0 = pages::MAP_VIEW_CALLS.get();
    assert_eq!(map(a + PAGE, &p), a + PAGE);
    assert_eq!(pages::MAP_VIEW_CALLS.get(), maps0 + 1, "coalesced 4-page run must succeed in a single MapViewOfFile3");
    assert_eq!(pages::PLACEHOLDERS_COALESCED.get(), coal0 + 1);
    assert_eq!(pages::TRACKED_MAP_FALLBACK.get(), fb0, "tracked placeholder state must never fall back");

    // Verify mapped bytes across the whole 4-page view.
    for k in 0..4 {
        unsafe { *((a + (k + 1) * PAGE) as *mut u64) = 0x100 + k as u64 };
        assert_eq!(unsafe { *(page_bytes(p[k]).unwrap() as *const u64) }, 0x100 + k as u64);
    }

    assert_eq!(unsafe { map_physical_pages(a, 5, std::ptr::null()) }, a);
    freed(a, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, p.as_ptr());
        free_physical_pages(1, anchor.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// Order-preserving `XMemMapPhysicalPagesScatter` run-batching coalesces strictly ascending
/// contiguous map/unmap runs while preserving exact per-address order across duplicate VAs and
/// interleaved maps/unmaps.
#[test]
fn scatter_batches_contiguous_runs_and_preserves_duplicate_order() {
    let _serial = crate::serial();
    let a = va(8 * PAGE, 0x2040_2000, 0x23, 0x2404);
    let p = pages(4);
    for (k, &pg) in p.iter().enumerate() {
        unsafe { *(page_bytes(pg).unwrap() as *mut u64) = 0xA000 + k as u64 };
    }

    // 1. Contiguous 4-page map run -> 1 dispatched run, 1 MapViewOfFile3.
    let entries0 = SCATTER_ENTRIES.get();
    let runs0 = SCATTER_RUNS.get();
    let maps0 = pages::MAP_VIEW_CALLS.get();
    let vas4 = [a as u64, (a + PAGE) as u64, (a + 2 * PAGE) as u64, (a + 3 * PAGE) as u64];
    assert_eq!(unsafe { map_physical_pages_scatter(vas4.as_ptr(), 4, p.as_ptr()) }, 1);
    assert_eq!(SCATTER_ENTRIES.get(), entries0 + 4);
    assert_eq!(SCATTER_RUNS.get(), runs0 + 1);
    assert_eq!(pages::MAP_VIEW_CALLS.get(), maps0 + 1);

    // 2. Duplicate VA and interleaved map/unmap:
    //    [a -> p[2], a+PAGE -> p[3], a -> 0, a+PAGE -> p[0]]
    //    Final state must be: `a` unmapped, `a+PAGE` -> p[0].
    let vas_dup = [a as u64, (a + PAGE) as u64, a as u64, (a + PAGE) as u64];
    let pgs_dup = [p[2], p[3], 0, p[0]];
    assert_eq!(unsafe { map_physical_pages_scatter(vas_dup.as_ptr(), 4, pgs_dup.as_ptr()) }, 1);
    assert!(page_at(a).is_none(), "a was unmapped by the 3rd entry");
    assert_eq!(page_at(a + PAGE), page_of(p[0]), "a+PAGE must show p[0] from the 4th entry");
    assert_eq!(unsafe { *((a + PAGE) as *const u64) }, 0xA000);

    // 3. Contiguous 4-page unmap run (pages == null) -> 1 dispatched run.
    let runs1 = SCATTER_RUNS.get();
    assert_eq!(unsafe { map_physical_pages_scatter(vas4.as_ptr(), 4, std::ptr::null()) }, 1);
    assert_eq!(SCATTER_RUNS.get(), runs1 + 1);
    for k in 0..4 {
        assert!(page_at(a + k * PAGE).is_none());
    }

    freed(a, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// No-op remaps (same `(section, offset)` already mapped, including inside a multi-page view)
/// skip `UnmapViewOfFile2` and `MapViewOfFile3`, increment `NOOP_REMAPS`, and still emit
/// `MapEvent::Mapped` without a spurious `MapEvent::Unmapped`.
#[test]
fn noop_remap_skips_vm_calls_and_still_emits_mapped_event() {
    let _serial = crate::serial();
    static SEEN: Mutex<Vec<MapEvent>> = Mutex::new(Vec::new());
    static LISTENING: std::sync::Once = std::sync::Once::new();
    LISTENING.call_once(|| on_map(|e| SEEN.lock().unwrap().push(*e)));

    let a = va(4 * PAGE, 0x2040_2000, 0x23, 0x2404);
    let p = pages(3);
    assert_eq!(map(a, &p), a);

    SEEN.lock().unwrap().clear();
    let maps0 = pages::MAP_VIEW_CALLS.get();
    let unmaps0 = pages::UNMAP_VIEW_CALLS.get();
    let noop0 = pages::NOOP_REMAPS.get();

    // Remap the middle page of the 3-page view with the exact same page.
    assert_eq!(map(a + PAGE, &p[1..2]), a + PAGE);
    // Remap all 3 pages identically.
    assert_eq!(map(a, &p), a);

    assert_eq!(pages::MAP_VIEW_CALLS.get(), maps0, "no-op remaps must not call MapViewOfFile3");
    assert_eq!(pages::UNMAP_VIEW_CALLS.get(), unmaps0, "no-op remaps must not call UnmapViewOfFile2");
    assert_eq!(pages::NOOP_REMAPS.get(), noop0 + 4);
    let ev: Vec<MapEvent> = SEEN.lock().unwrap().drain(..).collect();
    assert_eq!(ev.len(), 4);
    assert!(ev.iter().all(|e| matches!(e, MapEvent::Mapped { .. })), "must emit Mapped without Unmapped: {ev:?}");
    let (sec, off1) = page_of(p[1]).unwrap();
    assert_eq!(ev[0], MapEvent::Mapped { va: a + PAGE, len: PAGE, section: sec, offset: off1 });

    assert_eq!(unsafe { map_physical_pages(a, 3, std::ptr::null()) }, a);
    freed(a, 4 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(3, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// Concurrent reads of a live page inside a multi-page view survive partial unmaps of an adjacent
/// page in the same view (`VIEWS_SPLIT`): `pages::SplitGuard` + `split_remap_fault` catches any
/// transient fault during `UnmapViewOfFile2` -> `MapViewOfFile3` and retries once the view returns.
#[test]
fn concurrent_reads_survive_partial_unmap_view_splits() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _serial = crate::serial();
    let a = va(4 * PAGE, 0x2040_2000, 0x21, 0x04);
    assert_ne!(a, 0);
    let p = pages(2);
    assert_eq!(map(a, &p), a);
    let sentinel: u64 = 0x1122_3344_5566_7788;
    unsafe { *(a as *mut u64) = sentinel };

    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let stop_r = stop.clone();
    let reader = std::thread::spawn(move || {
        let mut reads = 0u64;
        while !stop_r.load(Ordering::Relaxed) {
            let v = unsafe { std::ptr::read_volatile(a as *const u64) };
            assert_eq!(v, sentinel, "live page 0 must keep its bytes across adjacent view splits");
            reads += 1;
        }
        reads
    });

    // Repeatedly split the 2-page view by unmapping page 1, then remap both pages into one view again.
    for _ in 0..200 {
        assert_eq!(unsafe { map_physical_pages(a + PAGE, 1, std::ptr::null()) }, a + PAGE);
        assert_eq!(map(a, &p), a);
    }
    stop.store(true, Ordering::Relaxed);
    let reads = reader.join().expect("reader thread must survive partial unmap view splits without crashing");
    assert!(reads > 0);

    assert_eq!(unsafe { map_physical_pages(a, 2, std::ptr::null()) }, a);
    freed(a, 4 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(2, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// Regression test for the view-split VEH deadlock hazard:
/// 1. `SPLIT_RECENT` entries expire after `SPLIT_RECENT_TTL_MS` so stale ranges do not linger.
/// 2. A fault on a thread already holding `mem::STATE` never deadlocks in `split_remap_fault`.
/// 3. A `PAGE_NOACCESS` page (e.g. guarded by `bufguard`) inside a recently split range passes
///    through (`EXCEPTION_CONTINUE_SEARCH`) instead of being retried forever.
#[test]
fn split_fault_handler_never_deadlocks_while_state_held_and_expires_recent_ranges() {
    let _serial = crate::serial();
    let a = va(4 * PAGE, 0x2040_2000, 0x21, 0x04);
    assert_ne!(a, 0);
    let p = pages(2);
    assert_eq!(map(a, &p), a);

    // Trigger one partial-unmap view split so [a, a + PAGE) is recorded in SPLIT_RECENT.
    assert_eq!(unsafe { map_physical_pages(a + PAGE, 1, std::ptr::null()) }, a + PAGE);
    let now = crate::pages::test_now_tick_ms();
    assert!(crate::pages::test_recent_split_matches_at(a, now), "fresh split range must match within TTL");
    assert!(
        !crate::pages::test_recent_split_matches_at(a, now + crate::pages::TEST_SPLIT_RECENT_TTL_MS + 1),
        "recent split range must expire once TTL elapses"
    );

    // Holding mem::STATE on the faulting thread must bail immediately (0 = EXCEPTION_CONTINUE_SEARCH).
    let timeouts0 = crate::pages::SPLIT_FAULT_TIMEOUT.get();
    {
        let _s = crate::state();
        assert!(crate::state_owned_by_current_thread());
        let res = unsafe { crate::pages::test_invoke_split_fault_handler(a, false) };
        assert_eq!(res, 0, "fault while holding mem::STATE must not deadlock or claim the fault");

        // Another thread faulting on an already-mapped page inside the fresh recent split range
        // must retry immediately (-1) even while this thread holds mem::STATE for an unrelated op.
        let t0 = std::time::Instant::now();
        let other = std::thread::spawn(move || unsafe { crate::pages::test_invoke_split_fault_handler(a, false) });
        assert_eq!(other.join().unwrap(), -1, "mapped page must retry immediately despite unrelated STATE hold");
        assert!(t0.elapsed() < std::time::Duration::from_millis(100), "must not spin to deadline on unrelated STATE hold");
    }
    assert!(!crate::state_owned_by_current_thread());

    // Without holding STATE, a readable live page inside the fresh recent split range retries (-1).
    let res = unsafe { crate::pages::test_invoke_split_fault_handler(a, false) };
    assert_eq!(res, -1, "mapped readable page in fresh recent split window should retry cleanly");

    // A PAGE_NOACCESS page (such as a bufguard page) in a recently split range must pass through (0).
    let mut old = PAGE_PROTECTION_FLAGS(0);
    unsafe { VirtualProtect(a as _, 4096, PAGE_NOACCESS, &mut old) }.expect("VirtualProtect NOACCESS");
    let res_noaccess = unsafe { crate::pages::test_invoke_split_fault_handler(a, false) };
    unsafe { VirtualProtect(a as _, 4096, old, &mut old) }.expect("restore protect");
    assert_eq!(res_noaccess, 0, "PAGE_NOACCESS page must pass through to bufguard / outer handlers");
    assert_eq!(crate::pages::SPLIT_FAULT_TIMEOUT.get(), timeouts0, "no timeout give-ups expected");

    assert_eq!(unsafe { map_physical_pages(a, 1, std::ptr::null()) }, a);
    freed(a, 4 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(2, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

/// Concurrent reads of a live middle page survive a single `XMemMapPhysicalPagesScatter` call
/// that performs multiple consecutive view splits on the same view while holding `mem::STATE`,
/// plus >16 splits in one batch (requiring `SPLIT_RECENT_CAP > 16` and lock-free STATE wait).
#[test]
fn concurrent_reads_survive_multi_split_scatter_batch() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _serial = crate::serial();
    let a = va(8 * PAGE, 0x2040_2000, 0x21, 0x04);
    assert_ne!(a, 0);
    let p = pages(4);
    assert_eq!(map(a, &p), a);
    let sentinel: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    let live_page = a + 2 * PAGE;
    unsafe { *(live_page as *mut u64) = sentinel };

    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let stop_r = stop.clone();
    let reader = std::thread::spawn(move || {
        let mut reads = 0u64;
        while !stop_r.load(Ordering::Relaxed) {
            let v = unsafe { std::ptr::read_volatile(live_page as *const u64) };
            assert_eq!(v, sentinel, "live page 2 must keep its bytes across back-to-back scatter splits");
            reads += 1;
        }
        reads
    });

    // Each scatter call splits [0,1,2,3] by unmapping page 1 (-> [0] + [2,3]), then immediately
    // splits [2,3] by unmapping page 3 (-> [2]), all under one mem::STATE hold.
    let unmap_vas = [(a + PAGE) as u64, (a + 3 * PAGE) as u64];
    let unmap_pages = [0u64, 0u64];
    for _ in 0..200 {
        assert_eq!(unsafe { map_physical_pages_scatter(unmap_vas.as_ptr(), unmap_vas.len(), unmap_pages.as_ptr()) }, 1);
        assert_eq!(map(a, &p), a);
    }
    stop.store(true, Ordering::Relaxed);
    let reads = reader.join().expect("reader thread must survive consecutive scatter view splits");
    assert!(reads > 0);

    assert_eq!(unsafe { map_physical_pages(a, 4, std::ptr::null()) }, a);
    freed(a, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

#[test]
fn view_cache_bypass_class_tracks_single_and_overflow_regions() {
    let _serial = crate::serial();
    let prev: Vec<Region> = { state().regions.clone() };
    let mk = |base: usize, size: usize, what: &'static str| Region {
        base,
        size,
        ty: 0,
        flags: 0,
        protect: 0,
        kind: Kind::PerFrame,
        home: Home::Part,
        what,
    };
    let sample = vec![
        mk(0x1000_0000, 0x4000_0000, "graphics heap"),
        mk(0x1000_0000, 0x1000_0000, "graphics heap part (tables and constants)"),
        mk(0x2000_0000, 0x1000_0000, "graphics heap part (write-combined)"),
        mk(0x3000_0000, 0x1000_0000, "graphics heap part (cached)"),
        mk(0x5000_0000, 0x1000_0000, "streaming GPU window"),
    ];
    sync_regions_cache(&sample);
    assert!(!BYPASS_OVERFLOW.load(Ordering::Acquire), "1 region per class uses lock-free fast path");
    assert_eq!(view_cache_bypass_class(0x1000_1234), BYPASS_CLASS_GH_TABLES);
    assert_eq!(view_cache_bypass_class(0x2000_5678), BYPASS_CLASS_GH_WC);
    assert_eq!(view_cache_bypass_class(0x3000_9abc), BYPASS_CLASS_NONE, "cached part stays cached");
    assert_eq!(view_cache_bypass_class(0x5000_def0), BYPASS_CLASS_STREAM_WIN);
    assert_eq!(view_cache_bypass_class(0x9000_0000), BYPASS_CLASS_NONE);

    // Overflow fallback when two regions share a bypassed class:
    let mut dup = sample.clone();
    dup.push(mk(0x6000_0000, 0x1000_0000, "streaming GPU window"));
    sync_regions_cache(&dup);
    assert!(BYPASS_OVERFLOW.load(Ordering::Acquire), "duplicate class enables fallback");
    assert_eq!(view_cache_bypass_class(0x5000_0100), BYPASS_CLASS_STREAM_WIN);
    assert_eq!(view_cache_bypass_class(0x6000_0100), BYPASS_CLASS_STREAM_WIN);
    assert_eq!(view_cache_bypass_class(0x3000_0100), BYPASS_CLASS_NONE);

    sync_regions_cache(&prev);
}

#[test]
fn wo_placeholder_fast_path_tracks_single_and_overflow_regions() {
    let _serial = crate::serial();
    let prev: Vec<Region> = { state().regions.clone() };
    let mk = |base: usize, size: usize, what: &'static str| Region {
        base,
        size,
        ty: 0,
        flags: 0,
        protect: 0,
        kind: Kind::PerFrame,
        home: Home::Part,
        what,
    };
    // Keep all live non-placeholder regions intact so parallel tests never observe missing regions.
    let mut sample: Vec<Region> = prev.iter().filter(|r| r.what != "write-only placeholder area").cloned().collect();
    // Use high canonical synthetic addresses outside normal test allocations.
    let a = 0x0000_7000_4000_0000usize;
    let b = 0x0000_7000_6000_0000usize;
    sample.push(mk(a, 0x0800_0000, "write-only placeholder area"));
    sync_regions_cache(&sample);
    assert!(!WO_PLACEHOLDER_OVERFLOW.load(Ordering::Acquire), "single placeholder uses lock-free atomic bounds");
    assert!(!in_write_only_placeholder(a - 0x1000));
    assert!(in_write_only_placeholder(a));
    assert!(in_write_only_placeholder(a + 0x07ff_fff0));
    assert!(!in_write_only_placeholder(a + 0x0800_0000));

    let mut dup = sample;
    dup.push(mk(b, 0x0400_0000, "write-only placeholder area"));
    sync_regions_cache(&dup);
    assert!(WO_PLACEHOLDER_OVERFLOW.load(Ordering::Acquire), "multiple placeholders enable cache fallback");
    assert!(in_write_only_placeholder(a + 0x1234));
    assert!(in_write_only_placeholder(b + 0x1234));
    assert!(!in_write_only_placeholder(a - 0x1000));

    sync_regions_cache(&prev);
}

#[test]
fn map_gpu_page_ops_batches_maps_unmaps_and_preserves_order() {
    let _serial = crate::serial();
    let a = va(8 * PAGE, 0x2040_2000, 0x21, 0x04);
    assert_ne!(a, 0);
    let p = pages(4);
    // Write distinct markers to each physical page via mem::page_bytes.
    for (i, &pg) in p.iter().enumerate() {
        let ptr = page_bytes(pg).expect("page_bytes");
        unsafe { *(ptr as *mut u64) = 0xAA00_0000_0000_0000u64 | (i as u64 + 1) };
    }

    // Batch: map [p0, p1] at a, map [p2, p3] at a+3*PAGE, then unmap page 1, then remap page 1 -> p3.
    let ops = vec![
        PageMapOp::Map { va: a, pages: vec![p[0], p[1]] },
        PageMapOp::Map { va: a + 3 * PAGE, pages: vec![p[2], p[3]] },
        PageMapOp::Unmap { va: a + PAGE, count: 1 },
        PageMapOp::Map { va: a + PAGE, pages: vec![p[3]] },
    ];
    assert!(map_gpu_page_ops(&ops));
    assert_eq!(page_at(a), page_of(p[0]));
    assert_eq!(page_at(a + PAGE), page_of(p[3]));
    assert_eq!(page_at(a + 2 * PAGE), None);
    assert_eq!(page_at(a + 3 * PAGE), page_of(p[2]));
    assert_eq!(page_at(a + 4 * PAGE), page_of(p[3]));
    unsafe {
        assert_eq!(*(a as *const u64), 0xAA00_0000_0000_0001u64);
        assert_eq!(*((a + PAGE) as *const u64), 0xAA00_0000_0000_0004u64);
        assert_eq!(*((a + 3 * PAGE) as *const u64), 0xAA00_0000_0000_0003u64);
    }

    // Batch unmap everything cleanly.
    assert!(map_gpu_page_ops(&[
        PageMapOp::Unmap { va: a, count: 2 },
        PageMapOp::Unmap { va: a + 3 * PAGE, count: 2 },
    ]));
    for i in 0..5 {
        assert_eq!(page_at(a + i * PAGE), None);
    }

    freed(a, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, p.as_ptr());
        let _ = VirtualFree(a as _, 0, MEM_RELEASE);
    }
}

#[test]
fn deferred_cpu_window_unmap_skips_vm_calls_reuses_same_page_and_splits_on_conflict() {
    let _serial = crate::serial();
    let cpu = va(8 * PAGE, 0x2040_2000, 0x21, 0x04);
    let gpu = va(8 * PAGE, 0x2040_2000, 0x03, 0x801);
    assert_ne!(cpu, 0);
    assert_ne!(gpu, 0);
    let mut count = 4u64;
    let mut p = [0u64; 4];
    assert_eq!(unsafe { allocate_physical_pages(0x380, &mut count, p.as_mut_ptr()) }, 1);
    for (i, &pg) in p.iter().enumerate() {
        let ptr = page_bytes(pg).expect("page_bytes");
        unsafe { *(ptr as *mut u64) = 0xCC00_0000_0000_0000u64 | (i as u64 + 1) };
    }

    assert_eq!(map(cpu, &p), cpu);
    unsafe {
        assert_eq!(*(cpu as *const u64), 0xCC00_0000_0000_0001u64);
        assert_eq!(*((cpu + PAGE) as *const u64), 0xCC00_0000_0000_0002u64);
        assert_eq!(*((cpu + 2 * PAGE) as *const u64), 0xCC00_0000_0000_0003u64);
    }

    // 1) Partial unmap of page 1: 0 UnmapViewOfFile2 calls, logical views split cleanly.
    let unmap_before = crate::pages::UNMAP_VIEW_CALLS.get();
    let defer_before = crate::pages::CPU_UNMAP_DEFERRED.get();
    assert_eq!(unsafe { map_physical_pages(cpu + PAGE, 1, std::ptr::null()) }, cpu + PAGE);
    assert_eq!(crate::pages::UNMAP_VIEW_CALLS.get(), unmap_before, "partial CPU unmap must skip UnmapViewOfFile2");
    assert_eq!(crate::pages::CPU_UNMAP_DEFERRED.get(), defer_before + 1);
    assert_eq!(page_at(cpu), page_of(p[0]));
    assert_eq!(page_at(cpu + PAGE), None);
    assert_eq!(page_at(cpu + 2 * PAGE), page_of(p[2]));
    unsafe {
        assert_eq!(*(cpu as *const u64), 0xCC00_0000_0000_0001u64);
        assert_eq!(*((cpu + 2 * PAGE) as *const u64), 0xCC00_0000_0000_0003u64);
    }

    // 2) Remapping page 1 back to the same page p[1]: 0 MapViewOfFile3 & 0 UnmapViewOfFile2.
    let map_before = crate::pages::MAP_VIEW_CALLS.get();
    let reuse_before = crate::pages::CPU_UNMAP_REUSED_HIT.get();
    assert_eq!(map(cpu + PAGE, &[p[1]]), cpu + PAGE);
    assert_eq!(crate::pages::MAP_VIEW_CALLS.get(), map_before, "same-page remap must reuse parked kernel view");
    assert_eq!(crate::pages::UNMAP_VIEW_CALLS.get(), unmap_before);
    assert_eq!(crate::pages::CPU_UNMAP_REUSED_HIT.get(), reuse_before + 1);
    assert_eq!(page_at(cpu + PAGE), page_of(p[1]));
    unsafe { assert_eq!(*((cpu + PAGE) as *const u64), 0xCC00_0000_0000_0002u64) };

    // 3) Conflicting remap of page 1 to p[3] while pages 0, 2, 3 remain live.
    let flush_before = crate::pages::CPU_UNMAP_FLUSHED_ON_REMAP.get();
    assert_eq!(map(cpu + PAGE, &[p[3]]), cpu + PAGE);
    assert!(crate::pages::CPU_UNMAP_FLUSHED_ON_REMAP.get() > flush_before);
    assert_eq!(page_at(cpu), page_of(p[0]));
    assert_eq!(page_at(cpu + PAGE), page_of(p[3]));
    assert_eq!(page_at(cpu + 2 * PAGE), page_of(p[2]));
    assert_eq!(page_at(cpu + 3 * PAGE), page_of(p[3]));
    unsafe {
        assert_eq!(*(cpu as *const u64), 0xCC00_0000_0000_0001u64);
        assert_eq!(*((cpu + PAGE) as *const u64), 0xCC00_0000_0000_0004u64);
        assert_eq!(*((cpu + 2 * PAGE) as *const u64), 0xCC00_0000_0000_0003u64);
        assert_eq!(*((cpu + 3 * PAGE) as *const u64), 0xCC00_0000_0000_0004u64);
    }

    // 4) Full unmap of all 4 pages: 0 UnmapViewOfFile2 calls.
    let unmap_before_full = crate::pages::UNMAP_VIEW_CALLS.get();
    assert_eq!(unsafe { map_physical_pages(cpu, 4, std::ptr::null()) }, cpu);
    assert_eq!(crate::pages::UNMAP_VIEW_CALLS.get(), unmap_before_full, "full CPU unmap must skip UnmapViewOfFile2");
    for i in 0..4 {
        assert_eq!(page_at(cpu + i * PAGE), None);
    }

    // 5) Region release drains parked views and coalesces cleanly so VirtualFree succeeds.
    freed(cpu, 8 * PAGE, MEM_RELEASE.0);
    freed(gpu, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, p.as_ptr());
        assert!(VirtualFree(cpu as _, 0, MEM_RELEASE).is_ok(), "VirtualFree on drained CPU window must succeed");
        assert!(VirtualFree(gpu as _, 0, MEM_RELEASE).is_ok(), "VirtualFree on GPU window must succeed");
    }
}

/// Large PC-memory pools (`coherent pool`, `write-only pool`) backed by pagefile sections open
/// lazily in fixed `VICTORY_OPENED_SLAB_MB` (default 2 MiB) slabs instead of pinning the whole region:
/// - touching one slab opens only that slab (`opened_bytes` +`sb` instead of the whole region), drops
///   our private slab view from the working set immediately, and leaves the game's view unpinned so
///   working-set trims still drop touched pages at the game's address;
/// - GPU copies read the exact CPU-written bytes at non-zero slab offsets and across slab boundaries;
/// - cross-slab spans open exact 64 KiB-aligned bridge heaps (512 KiB boundary collar for small
///   single-boundary crossings) without ever merging, widening, or retiring existing slabs;
/// - 12-byte `aligned_home` queries inside non-zero slabs (including the first 128 KiB of a slab)
///   yield `offset % 12 == 0` at the exact GPU virtual address;
/// - `freed` + `VirtualFree(..., MEM_RELEASE)` succeeds cleanly even while slab resources remain live.
#[test]
fn large_pc_pools_open_lazily_by_slab_keep_game_view_trimmable_and_read_on_gpu() {
    let _serial = crate::serial();
    use windows::core::Interface;
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC, Dxgi::*};

    let sb = homes::slab_bytes();
    if sb == 0 {
        return;
    }
    let warp_dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let mut devices = vec![("warp", warp_dev.clone())];
    if std::env::var("VICTORY_CARD").as_deref() == Ok("1") {
        let hw: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumAdapters(0).unwrap();
            let mut d = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        devices.push(("card", hw));
    }

    for (tag, dev) in devices {
        attach_device(&dev);
        let region_len = (4 * sb).max(8 << 20); // >= 8 MiB (4 slabs of 2 MiB default)
        let base = va(region_len, 0x20003000, 0x183, 0x22004); // coherent pool
        assert_ne!(base, 0, "{tag}: allocated 4-slab coherent pool");
        assert!(bufguard::section_for(base).is_some(), "{tag}: large coherent pool is section-backed");

        // Pre-register a buffer straddling the boundary between slab 0 and slab 1 (`sb - 64 KiB .. sb + 64 KiB`).
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let straddle_va = base + sb - PAGE;
        assert!(matches!(
            resources::buffer_made(straddle_va as u64, (2 * PAGE) as u64, uav),
            resources::ResourceHome::PcMemory
        ));

        let opened_0 = homes::opened_bytes();
        assert!(!homes::is_opened(base + 2 * sb + 0x200), "{tag}: slab 2 not opened before lookup");

        // 1. Touch slab 2 (`2 * sb + 0x180`): opens ONLY slab 2 (`sb` bytes, not `4 * sb`).
        let probe_off = 2 * sb + 0x180;
        let probe_va = base + probe_off;
        unsafe { std::ptr::write_volatile(probe_va as *mut u64, 0xdeca_fbad_55aa_1234) };
        let h_s2 = home_for(probe_va as u64, Access::Read).expect("slab 2 opened on demand");
        assert_eq!(homes::opened_bytes() - opened_0, sb as u64, "{tag}: only 1 slab opened");
        assert_eq!(h_s2.offset, 0x180, "{tag}: offset is relative to slab 2 start");
        assert_eq!(h_s2.contiguous, (sb - 0x180) as u64, "{tag}: contiguous reaches end of slab 2");
        assert!(!homes::is_opened(base + 3 * sb), "{tag}: slab 3 still unopened");

        // Private slab view was dropped from CPU working set, and the game's view at `probe_va`
        // remains unpinned (`drop_from_working_set` drops it cleanly for O3a).
        let snap = homes::opened_snapshot(false)
            .into_iter()
            .find(|s| !s.is_section && s.key == base)
            .expect("slabbed region snapshot");
        assert_eq!(snap.slab_heaps, Some(1));
        assert_eq!(snap.views.len(), 1);
        let (priv_view, priv_len) = snap.views[0];
        assert_eq!(priv_len, sb);
        assert!(
            in_working_set(&(priv_view..priv_view + PAGE).step_by(4096).collect::<Vec<_>>())
                .iter()
                .all(|&r| !r),
            "{tag}: private slab view dropped from working set immediately"
        );
        let game_page = probe_va & !(PAGE - 1);
        assert!(drop_from_working_set(game_page, PAGE), "{tag}: game view over opened slab is not locked");
        assert!(
            in_working_set(&(game_page..game_page + PAGE).step_by(4096).collect::<Vec<_>>())
                .iter()
                .all(|&r| !r),
            "{tag}: game view page left working set despite slab D3D12 heap"
        );

        // 2. Real GPU copy from `(h_s2.resource, h_s2.offset)` into a readback buffer verifies
        //    the exact CPU-written payload at non-zero section slab offset `2 * sb`.
        unsafe {
            let rb_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca, None).unwrap();
            list.CopyBufferRegion(&rb, 0, &h_s2.resource, h_s2.offset, 8);
            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.into())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            q.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            windows::Win32::System::Threading::WaitForSingleObject(ev, u32::MAX);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            let mut mapped = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut mapped)).unwrap();
            let got = std::ptr::read_unaligned(mapped as *const u64);
            rb.Unmap(0, None);
            assert_eq!(got, 0xdeca_fbad_55aa_1234, "{tag}: GPU read exact value from slab 2");
        }

        // 3. Touching the pre-registered cross-slab buffer (`slab 0..=1`, 128 KiB) opens ONLY a
        //    512 KiB boundary-collar bridge (never full slabs 0..=1), and GPU copy reads exact
        //    bytes from both sides of the slab boundary.
        const COLLAR: u64 = 512 << 10;
        unsafe {
            std::ptr::write_volatile(straddle_va as *mut u64, 0x1122_3344_5566_7788);
            std::ptr::write_volatile((straddle_va + PAGE) as *mut u64, 0x8877_6655_4433_2211);
        }
        let h_straddle = home_covering(straddle_va as u64, (2 * PAGE) as u64, Access::Read)
            .expect("pre-registered straddle buffer covered by exact cross-slab bridge");
        assert!(h_straddle.contiguous >= (2 * PAGE) as u64);
        assert_eq!(
            homes::opened_bytes() - opened_0,
            sb as u64 + COLLAR,
            "{tag}: slab 2 ({sb}) + 512 KiB boundary collar bridge"
        );
        // Verify GPU copy reads both halves across the slab boundary through the bridge.
        unsafe {
            let rb_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca, None).unwrap();
            list.CopyBufferRegion(&rb, 0, &h_straddle.resource, h_straddle.offset, 8);
            list.CopyBufferRegion(&rb, 8, &h_straddle.resource, h_straddle.offset + PAGE as u64, 8);
            list.Close().unwrap();
            q.ExecuteCommandLists(&[Some(list.into())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            q.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            windows::Win32::System::Threading::WaitForSingleObject(ev, u32::MAX);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            let mut mapped = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut mapped)).unwrap();
            let lo_word = std::ptr::read_unaligned(mapped as *const u64);
            let hi_word = std::ptr::read_unaligned((mapped as *const u64).add(1));
            rb.Unmap(0, None);
            assert_eq!(lo_word, 0x1122_3344_5566_7788, "{tag}: bridge read left side of boundary");
            assert_eq!(hi_word, 0x8877_6655_4433_2211, "{tag}: bridge read right side of boundary");
        }

        // 4. Cross-slab span between slab 2 and slab 3 opens a second 512 KiB bridge WITHOUT
        //    retiring or replacing slab 2's fixed heap (no transitive snowball widening).
        let span_23_va = base + 3 * sb - PAGE;
        let h_wide = home_covering(span_23_va as u64, (2 * PAGE) as u64, Access::Read)
            .expect("cross-slab lookup opened bridge across slabs 2..=3");
        assert!(h_wide.contiguous >= (2 * PAGE) as u64);
        assert_eq!(
            homes::opened_bytes() - opened_0,
            sb as u64 + 2 * COLLAR,
            "{tag}: slab 2 + two 512 KiB boundary bridges (no widening)"
        );
        let h_s2_again = home_for(probe_va as u64, Access::Read).expect("slab 2 still live");
        assert_eq!(
            h_s2_again.resource.as_raw(),
            h_s2.resource.as_raw(),
            "{tag}: slab 2 fixed resource must never be retired or replaced by cross-slab bridges"
        );
        // Sequential unsized lookups inside the collar reuse the existing bridge (zero new opens).
        let opened_before_unsized = homes::opened_bytes();
        let h_tail = home_for((base + 3 * sb - 0x1000) as u64, Access::Read).expect("unsized tail hit bridge");
        assert_eq!(h_tail.resource.as_raw(), h_wide.resource.as_raw(), "{tag}: unsized lookup reused boundary collar");
        assert_eq!(homes::opened_bytes(), opened_before_unsized, "{tag}: zero extra opened bytes on collar hit");

        // 5. 12-byte `aligned_home` inside non-zero slabs (including within the first 128 KiB of
        //    slab 2 at `2 * sb + 4` / `+8` via boundary collar and past +128 KiB at `2 * sb +
        //    0x20010` / `0x20020` / `0x20028` directly on slab 2): each placed phase alias has
        //    `offset % 12 == 0` and reads the exact 12 bytes written at the game's address on GPU.
        let mut s2_aligned_bridges = 0usize;
        let mut aligned_bridge_bytes = 0u64;
        for (i, delta) in [0usize, 4, 8, 0x20010, 0x20020, 0x20028].into_iter().enumerate() {
            let target_va = base + 2 * sb + delta;
            let expect_words = [0x1111_0000u32 + i as u32, 0x2222_0000 + i as u32, 0x3333_0000 + i as u32];
            unsafe { std::ptr::write_unaligned(target_va as *mut [u32; 3], expect_words) };
            let ah = aligned_home(target_va as u64, 12)
                .unwrap_or_else(|| panic!("{tag}: aligned_home failed at delta {delta:#x}"));
            assert_eq!(ah.offset % 12, 0, "{tag}: delta {delta:#x} offset {:#x} not mod 12", ah.offset);
            if delta == 4 {
                assert_ne!(ah.resource.as_raw(), h_s2.resource.as_raw(), "{tag}: delta {delta:#x} uses boundary collar bridge");
                aligned_bridge_bytes = homes::opened_bytes() - (opened_0 + sb as u64 + 2 * COLLAR);
                assert!(
                    aligned_bridge_bytes >= COLLAR && aligned_bridge_bytes <= (640 << 10),
                    "{tag}: boundary alignment bridge stayed bounded (got {aligned_bridge_bytes} bytes)"
                );
                s2_aligned_bridges += 1;
            } else if delta == 8 {
                assert_ne!(ah.resource.as_raw(), h_s2.resource.as_raw(), "{tag}: delta {delta:#x} reuses boundary collar bridge");
                assert_eq!(
                    homes::opened_bytes() - opened_0,
                    sb as u64 + 2 * COLLAR + aligned_bridge_bytes,
                    "{tag}: delta 8 reused delta 4's boundary bridge with zero extra bytes"
                );
                s2_aligned_bridges += 1;
            } else {
                assert_eq!(
                    homes::opened_bytes() - opened_0,
                    if delta == 0 { sb as u64 + 2 * COLLAR } else { sb as u64 + 2 * COLLAR + aligned_bridge_bytes },
                    "{tag}: delta {delta:#x} opens no extra bridge"
                );
            }
            unsafe {
                let rb_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut rb: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
                let rb = rb.unwrap();
                let q: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .unwrap();
                let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca, None).unwrap();
                list.CopyBufferRegion(&rb, 0, &ah.resource, ah.offset, 12);
                list.Close().unwrap();
                q.ExecuteCommandLists(&[Some(list.into())]);
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
                q.Signal(&fence, 1).unwrap();
                fence.SetEventOnCompletion(1, ev).unwrap();
                windows::Win32::System::Threading::WaitForSingleObject(ev, u32::MAX);
                let _ = windows::Win32::Foundation::CloseHandle(ev);
                let mut mapped = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut mapped)).unwrap();
                let got = std::ptr::read_unaligned(mapped as *const [u32; 3]);
                rb.Unmap(0, None);
                assert_eq!(got, expect_words, "{tag}: delta {delta:#x} phase alias read wrong bytes");
            }
        }
        assert_eq!(s2_aligned_bridges, 2);
        // 5b. Chained opening of remaining slabs 0, 1, 3 + a multi-slab 2*sb span across slabs 0..2
        //     keeps every fixed slab alive and never snowballs into a 4*sb heap.
        let h_s0 = home_for((base + 0x100) as u64, Access::Read).expect("slab 0 opened");
        let h_s1 = home_for((base + sb + 0x100) as u64, Access::Read).expect("slab 1 opened");
        let h_s3 = home_for((base + 3 * sb + 0x100) as u64, Access::Read).expect("slab 3 opened");
        let total_collars = 2 * COLLAR + aligned_bridge_bytes;
        assert_eq!(homes::opened_bytes() - opened_0, (4 * sb) as u64 + total_collars, "{tag}: 4 fixed slabs + 3 collars");
        let multi_va = base + sb / 2;
        let multi_len = 2 * sb; // spans slabs 0, 1, 2
        let h_multi = home_covering(multi_va as u64, multi_len as u64, Access::Read)
            .expect("multi-slab exact bridge");
        assert!(h_multi.contiguous >= multi_len as u64);
        assert_eq!(
            homes::opened_bytes() - opened_0,
            (4 * sb) as u64 + total_collars + multi_len as u64,
            "{tag}: exact multi-slab bridge added only its own span"
        );
        assert_eq!(home_for((base + 0x100) as u64, Access::Read).unwrap().resource.as_raw(), h_s0.resource.as_raw());
        assert_eq!(home_for((base + sb + 0x100) as u64, Access::Read).unwrap().resource.as_raw(), h_s1.resource.as_raw());
        assert_eq!(home_for(probe_va as u64, Access::Read).unwrap().resource.as_raw(), h_s2.resource.as_raw());
        assert_eq!(home_for((base + 3 * sb + 0x100) as u64, Access::Read).unwrap().resource.as_raw(), h_s3.resource.as_raw());

        // 6. `freed` + `VirtualFree(..., MEM_RELEASE)` succeeds immediately even while `h_s2` and
        //    `h_wide` resources are still held alive in scope.
        resources::resource_released(straddle_va as u64);
        freed(base, 0, MEM_RELEASE.0);
        unsafe {
            assert!(
                VirtualFree(base as _, 0, MEM_RELEASE).is_ok(),
                "{tag}: VirtualFree on section-backed region succeeded while slab resources lived"
            );
        }
        drop((h_s0, h_s1, h_s2, h_s3, h_straddle, h_wide, h_multi));
    }
    attach_device(&warp_dev);
}

/// The parked spans are the parts of the processor window's Windows views no logical view covers.
#[test]
fn parked_spans_are_the_windows_views_no_logical_view_covers() {
    let p = PAGE;
    // Two Windows views: 4 pages at 16p (section 7 from page 10) and 2 pages at 32p (section 7 from page 0).
    let kernel = [(16 * p, 4 * p, 7usize, 10 * p as u64), (32 * p, 2 * p, 7, 0)];
    // Nothing logical: both are parked whole.
    assert_eq!(crate::pages::parked_spans(&kernel, &[]), kernel.to_vec());
    // The game still has the second page of the first view and the whole second view; views of
    // other regions before, between and after change nothing.
    let logical = [(2 * p, p, 3usize, 0u64), (17 * p, p, 7, 11 * p as u64), (24 * p, 2 * p, 4, 0), (32 * p, 2 * p, 7, 0), (40 * p, p, 3, 0)];
    assert_eq!(crate::pages::parked_spans(&kernel, &logical), [(16 * p, p, 7, 10 * p as u64), (18 * p, 2 * p, 7, 12 * p as u64)]);
    // One logical view over all of both: nothing is parked.
    assert!(crate::pages::parked_spans(&kernel, &[(16 * p, 18 * p, 7, 10 * p as u64)]).is_empty());
    assert!(crate::pages::parked_spans(&[], &logical).is_empty());
}

/// The pool trim under the deferred unmap (`VICTORY_POOL_RELEASE=trim`, its steps called without
/// the switch): a parked address still holds its page in the working set, and the trim drops it
/// with no `UnmapViewOfFile2`; a parked address that shows a page again is left alone; a sent
/// graphics page leaves at its processor-window address and at mem's own view; a system page and a
/// page whose turn was pushed back are never dropped; the bytes are the same when read again; and
/// a run of addresses over two Windows views and a place with no view drops every page it can.
#[test]
fn the_pool_trim_drops_parked_and_own_addresses_with_no_unmap_and_leaves_live_pages() {
    use crate::release::steps;
    use std::time::{Duration, Instant};
    let _serial = crate::serial();
    let cpu = va(8 * PAGE, 0x2040_2000, 0x21, 0x04);
    let gpu = va(8 * PAGE, 0x2040_2000, 0x03, 0x801);
    assert!(cpu != 0 && gpu != 0);
    let mut count = 7u64;
    let mut p = [0u64; 7];
    assert_eq!(unsafe { allocate_physical_pages(0x380, &mut count, p.as_mut_ptr()) }, 1);
    let index: Vec<u32> = p.iter().map(|&pg| pool_page(pg).expect("a page of the pool")).collect();
    let own: Vec<usize> = p.iter().map(|&pg| page_bytes(pg).expect("mem's own view") as usize).collect();
    let held = |at: usize| in_working_set(&(at..at + PAGE).step_by(4096).collect::<Vec<_>>()).iter().all(|&r| r);
    let gone = |at: usize| in_working_set(&(at..at + PAGE).step_by(4096).collect::<Vec<_>>()).iter().all(|&r| !r);
    let read = |at: usize, seed: u8| {
        for i in (0..PAGE).step_by(4096) {
            assert_eq!(unsafe { std::ptr::read_volatile((at + i) as *const u8) }, seed.wrapping_add((i / 4096) as u8), "byte {i:#x} at {at:#x}");
        }
    };
    // Every 4 KiB written through mem's own view (as an arrival does), then read through the
    // processor window: each page is held at both.
    for (k, &at) in own.iter().enumerate() {
        for i in (0..PAGE).step_by(4096) {
            unsafe { std::ptr::write_volatile((at + i) as *mut u8, (k as u8 * 40).wrapping_add((i / 4096) as u8)) };
        }
    }
    assert_eq!(map(cpu, &p[..4]), cpu);
    // Pages 1 and 2 are graphics pages (in the card's window too); 0 and 3 are system pages.
    assert_eq!(map(gpu, &p[1..3]), gpu);
    // Page 6: a graphics page too (tile 4 of the processor window, tile 2 of the card's), never
    // read through the processor window.
    assert_eq!(map(cpu + 4 * PAGE, &p[6..7]), cpu + 4 * PAGE);
    assert_eq!(map(gpu + 2 * PAGE, &p[6..7]), gpu + 2 * PAGE);
    for k in 0..4 {
        read(cpu + k * PAGE, k as u8 * 40);
        assert!(held(cpu + k * PAGE) && held(own[k]), "page {k} held at both addresses");
    }

    // 1) Page 0's unmap is deferred: no page shows at its address, Windows still holds it there.
    let unmaps = crate::pages::UNMAP_VIEW_CALLS.get();
    assert_eq!(unsafe { map_physical_pages(cpu, 1, std::ptr::null()) }, cpu);
    assert_eq!(page_at(cpu), None);
    assert!(held(cpu), "a parked address keeps its page in the working set");
    let parked = crate::pages::parked_spans(&state().pages.kernel_views(), &crate::pages::views_snapshot());
    assert!(parked.iter().any(|s| s.0 <= cpu && cpu + PAGE <= s.0 + s.1 && s.2 == page_of(p[0]).unwrap().0), "the census sees the parked address: {parked:x?}");
    assert!(!parked.iter().any(|s| s.0 < cpu + 2 * PAGE && cpu + PAGE < s.0 + s.1), "a live address is not parked: {parked:x?}");
    let before = steps::counts();
    steps::park(cpu, PAGE);
    let at = steps::parked_due();
    assert_eq!(at, [cpu]);
    assert_eq!(steps::drop_all(at), 0);
    assert!(gone(cpu), "the parked address left the working set");
    assert!(held(cpu + PAGE) && held(own[0]), "its neighbour, and its page at mem's own view, stay");
    assert_eq!(crate::pages::UNMAP_VIEW_CALLS.get(), unmaps, "no view was unmapped for it");
    read(own[0], 0);

    // 2) Page 3 parked and mapped again where it was before the trim's pass: left alone.
    assert_eq!(unsafe { map_physical_pages(cpu + 3 * PAGE, 1, std::ptr::null()) }, cpu + 3 * PAGE);
    assert_eq!(map(cpu + 3 * PAGE, &p[3..4]), cpu + 3 * PAGE);
    steps::park(cpu + 3 * PAGE, PAGE);
    assert!(steps::parked_due().is_empty());
    let after = steps::counts();
    assert_eq!((after[0] - before[0], after[1] - before[1]), (1, 1), "one parked address asked, one left alone");
    assert!(held(cpu + 3 * PAGE));

    // 3) Stream's word: pages 1, 2, 3 and 6 sent two seconds ago with every byte on the card
    // (pages 1 and 6 in sent textures only, page 2 in the window buffer); page 2 read by a window
    // fill just now. Pages 1 and 6 are due: page 3 is a system page (not in the card's window),
    // page 2 waits for its later turn.
    let now = Instant::now();
    let old = now.checked_sub(Duration::from_secs(2)).expect("two seconds ago");
    let (watched, unjudged) = steps::watch_counts();
    for k in [1, 2, 3, 6] {
        crate::resident::page_sent(index[k]);
        pool_page_wholly(index[k], true);
        pool_page_in_window(index[k], k == 2);
        steps::queue(index[k], old);
    }
    steps::queue(index[2], now);
    let mut at = steps::sent_due(now, Duration::from_secs(1));
    at.sort_unstable();
    let mut want = vec![cpu + PAGE, own[1], cpu + 4 * PAGE, own[6]];
    want.sort_unstable();
    assert_eq!(at, want, "pages 1 and 6 at the processor window and at mem's own view; the card window has no Windows view");
    assert_eq!(steps::counts()[2], after[2] + 1, "the system page was left alone");
    assert_eq!(steps::drop_all(at), 0);
    assert!(gone(cpu + PAGE) && gone(own[1]) && gone(own[6]), "the sent pages left the working set at their addresses");
    assert!(held(cpu + 2 * PAGE) && held(own[2]) && held(cpu + 3 * PAGE) && held(own[3]), "the waiting page and the system page stay");
    assert_eq!(crate::pages::UNMAP_VIEW_CALLS.get(), unmaps, "no view was unmapped for the trim");
    // Read again: the same bytes, and held again where it was read.
    read(cpu + PAGE, 40);
    read(own[1], 40);
    assert!(held(cpu + PAGE) && held(own[1]));
    // Page 2's later turn comes.
    let mut at = steps::sent_due(now + Duration::from_secs(2), Duration::from_secs(1));
    at.sort_unstable();
    let mut want = vec![cpu + 2 * PAGE, own[2]];
    want.sort_unstable();
    assert_eq!(at, want);
    assert_eq!(steps::drop_all(at), 0);
    read(cpu + 2 * PAGE, 80);

    // 3b) The dropped pages, asked about 10 s after their drops. Page 1 (textures) was read at both
    // addresses, page 2 (window buffer) through the processor window only, page 6 (textures) not
    // at all: each back where it was touched, counted by its kind, once.
    steps::watch_check(now + Duration::from_secs(13));
    let (w1, u1) = steps::watch_counts();
    let d = |a: [u64; 4], b: [u64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    assert_eq!(d(w1[0], watched[0]), [2, 0, 1, 1], "texture pages: two checked, page 1 back at both addresses");
    assert_eq!(d(w1[1], watched[1]), [1, 0, 1, 0], "window-buffer pages: page 2 back at the processor window's address only");
    assert_eq!(u1, unjudged);
    steps::watch_check(now + Duration::from_secs(14));
    assert_eq!(steps::watch_counts().0, w1, "a page is counted once; one still out waits for its second check");
    // Page 6, still out a minute later: checked again, then watched no more.
    steps::watch_check(now + Duration::from_secs(61));
    let (w2, _) = steps::watch_counts();
    assert_eq!(d(w2[0], w1[0]), [0, 1, 0, 0]);
    steps::watch_check(now + Duration::from_secs(200));
    assert_eq!(steps::watch_counts().0, w2);
    // Dropped again, then given new bytes before its check: not judged (a touch is its new use).
    steps::queue(index[6], old);
    assert_eq!(steps::sent_due(now + Duration::from_secs(201), Duration::from_secs(1)).len(), 2);
    pool_page_wholly(index[6], false);
    steps::watch_check(now + Duration::from_secs(300));
    assert_eq!(steps::watch_counts(), (w2, unjudged + 1));

    // 4) Windows' rule for a run: pages 5 and 4 at tiles 5 and 6 are two Windows views side by
    // side, tile 7 has none. One run over the two views, then one over all three places.
    assert_eq!(map(cpu + 5 * PAGE, &p[5..6]), cpu + 5 * PAGE);
    assert_eq!(map(cpu + 6 * PAGE, &p[4..5]), cpu + 6 * PAGE);
    read(cpu + 5 * PAGE, 200);
    read(cpu + 6 * PAGE, 160);
    let splits = steps::counts()[3];
    assert_eq!(steps::drop_all(vec![cpu + 5 * PAGE, cpu + 6 * PAGE]), 0);
    assert!(gone(cpu + 5 * PAGE) && gone(cpu + 6 * PAGE), "both views' pages left");
    let across_views = steps::counts()[3] - splits;
    read(cpu + 5 * PAGE, 200);
    read(cpu + 6 * PAGE, 160);
    let refused = steps::drop_all(vec![cpu + 5 * PAGE, cpu + 6 * PAGE, cpu + 7 * PAGE]);
    assert!(gone(cpu + 5 * PAGE) && gone(cpu + 6 * PAGE), "a place with no view costs its neighbours nothing");
    assert!(refused <= 1, "at most the place with no view is refused: {refused}");
    println!(
        "pool trim, Windows' rule: one call over two views side by side was asked again in halves {across_views} times; a run with a place with no view: {refused} page refused, asked again in halves {} times",
        steps::counts()[3] - splits - across_views
    );
    read(cpu + 5 * PAGE, 200);
    read(cpu + 6 * PAGE, 160);

    // Every page out of both windows, as the game leaves them before it frees a window.
    assert_eq!(unsafe { map_physical_pages(cpu, 8, std::ptr::null()) }, cpu);
    assert_eq!(unsafe { map_physical_pages(gpu, 8, std::ptr::null()) }, gpu);
    for k in 0..8 {
        assert_eq!((page_at(cpu + k * PAGE), page_at(gpu + k * PAGE)), (None, None));
    }
    freed(cpu, 8 * PAGE, MEM_RELEASE.0);
    freed(gpu, 8 * PAGE, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(7, p.as_ptr());
        assert!(VirtualFree(cpu as _, 0, MEM_RELEASE).is_ok(), "VirtualFree on drained CPU window must succeed");
        assert!(VirtualFree(gpu as _, 0, MEM_RELEASE).is_ok(), "VirtualFree on GPU window must succeed");
    }
}

/// A laid-out PC `graphics heap` publishes `FAST_GH` on its first slow-form lookup, answers
/// `gpu_at`, `home_covering`, `home_for`, and `buffer_home` across sub-parts with exact per-part
/// `pc` classes and contiguous spans, and immediately invalidates when an inner home or unmap
/// touches `[gh_base, gh_base + gh_size)`.
#[test]
fn contiguous_pc_graphics_heap_uses_lock_free_fast_path_and_invalidates_on_override_or_unmap() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC, Dxgi::*};

    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    card::set_in_pc();
    let _gh_pc = resources::force_graphics_heap_on_card(false);
    attach_device(&dev);

    // Reserve a 4-page `graphics heap` placeholder and split it into two `Part` sub-regions.
    let gh_size = 4 * PAGE;
    let gh_base = va(gh_size, 0x42000, 0x7, 0x1);
    assert_ne!(gh_base, 0);
    unsafe {
        VirtualFree(gh_base as _, 2 * PAGE, pages::SPLIT).unwrap();
    }
    assert_eq!(virtual_alloc(gh_base, 2 * PAGE, 0x20406000, 0x27, 0x8404), gh_base); // tables and constants
    assert_eq!(virtual_alloc(gh_base + 2 * PAGE, 2 * PAGE, 0x20406000, 0x27, 0x2004), gh_base + 2 * PAGE); // cached

    let mut pages = [0u64; 4];
    let mut n = 4u64;
    assert_eq!(unsafe { allocate_physical_pages(0, &mut n, pages.as_mut_ptr()) }, 1);
    // Map in reverse part order so `lay_out` places pages 1:1 by VA offset `[0..4 * PAGE)`.
    assert_eq!(unsafe { map_physical_pages(gh_base + 2 * PAGE, 2, pages[..2].as_ptr()) }, gh_base + 2 * PAGE);
    assert_eq!(unsafe { map_physical_pages(gh_base, 2, pages[2..].as_ptr()) }, gh_base);

    // First lookup opens the section and publishes `FAST_GH`.
    let h0 = home_for((gh_base + 0x200) as u64, Access::Read).expect("graphics heap opened");
    let h1 = home_covering((gh_base + 2 * PAGE + 0x100) as u64, 512, Access::Read).expect("part 2 covered via FAST_GH");
    assert_eq!(h0.contiguous, (gh_size - 0x200) as u64);
    assert_eq!(h1.gpu - h0.gpu, (2 * PAGE + 0x100 - 0x200) as u64);
    assert_ne!(h0.pc, h1.pc, "each Part sub-region preserves its exact class index");
    assert_eq!(gpu_at((gh_base + PAGE) as u64, Access::Read, 256), Some((h0.gpu - 0x200 + PAGE as u64, (3 * PAGE) as u64)));

    // The same home lent (`home_covering_lent`): the graphics heap's buffer with no reference
    // counted, every field as the counted form answers, the view's bytes counted the same.
    // (The references an object holds: one added, then what its release answers.)
    let refs = |r: &ID3D12Resource| -> u32 {
        let raw = windows::core::Interface::as_raw(r);
        std::mem::forget(r.clone());
        unsafe {
            let vt = *(raw as *const *const [usize; 3]);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute((*vt)[2]);
            release(raw)
        }
    };
    let held = refs(&h1.resource);
    let k = (h1.pc - 1) as usize;
    let counted = homes::read_bytes(k);
    let lent = home_covering_lent((gh_base + 2 * PAGE + 0x100) as u64, 512, Access::Read).expect("part 2 lent via FAST_GH");
    assert_eq!(refs(&h1.resource), held, "lent from the graphics heap: no reference counted");
    assert_eq!(lent.resource(), windows::core::Interface::as_raw(&h1.resource));
    assert_eq!((lent.offset, lent.gpu, lent.contiguous, lent.pc, lent.is_buffer()), (h1.offset, h1.gpu, h1.contiguous, h1.pc, true));
    card_reads_lent(&lent, 512, Use::View);
    assert_eq!(homes::read_bytes(k), (counted.0, counted.1 + 512), "a lent home's view bytes are counted as a counted home's");
    drop(lent);
    assert_eq!(refs(&h1.resource), held);
    assert!(home_covering_lent((gh_base + 3 * PAGE) as u64, (2 * PAGE) as u64, Access::Read).is_none(), "a range past the heap's end has no covering home, lent or counted");
    assert!(home_covering((gh_base + 3 * PAGE) as u64, (2 * PAGE) as u64, Access::Read).is_none());

    // Registering an inner card buffer inside `gh_base` immediately invalidates `FAST_GH` and wins.
    let card_buf: ID3D12Resource = unsafe {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r = None;
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
        r.unwrap()
    };
    let card_va = unsafe { card_buf.GetGPUVirtualAddress() };
    set_home(gh_base + PAGE, PAGE, &card_buf, 0);
    assert_eq!(gpu_at((gh_base + PAGE + 64) as u64, Access::Read, 64), Some((card_va + 64, (PAGE - 64) as u64)));
    // A registered home is lent with its reference held (its registration may go any time).
    let held = refs(&card_buf);
    let lent = home_covering_lent((gh_base + PAGE + 64) as u64, 64, Access::Read).expect("the registered home");
    assert_eq!(lent.resource(), windows::core::Interface::as_raw(&card_buf));
    assert_eq!((lent.offset, lent.gpu, lent.pc), (64, card_va + 64, 0));
    assert_eq!(refs(&card_buf), held + 1, "one reference for the life of the lent home");
    drop(lent);
    assert_eq!(refs(&card_buf), held);
    clear_home(gh_base + PAGE, PAGE);

    // Unmapping pages drops backing cleanly.
    assert_eq!(unsafe { map_physical_pages(gh_base + 2 * PAGE, 2, std::ptr::null()) }, gh_base + 2 * PAGE);
    assert_eq!(unsafe { map_physical_pages(gh_base, 2, std::ptr::null()) }, gh_base);
    assert!(gpu_at(gh_base as u64, Access::Read, 64).is_none());
    freed(gh_base, gh_size, MEM_RELEASE.0);
    unsafe {
        free_physical_pages(4, pages.as_ptr());
        let _ = VirtualFree(gh_base as _, 0, MEM_RELEASE);
        let _ = VirtualFree((gh_base + 2 * PAGE) as _, 0, MEM_RELEASE);
    }
}

/// A card-homed `GPU_UPLOAD` graphics heap published via `publish_card_fast_gh` serves lock-free
/// `home_covering_lent` (zero COM AddRef/Release), `gpu_at`, `home_for`, and `home_covering` with
/// `pc == 0` (zero slow binds / PCIe reads), and immediately invalidates on overlapping `set_home`,
/// `clear_home`, or `clear_home_at`.
#[test]
fn card_homed_fast_gh_serves_lock_free_zero_pc_and_invalidates_on_override_or_clear() {
    let _serial = crate::serial();
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC, Dxgi::*};

    let dev: ID3D12Device = unsafe {
        let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
        let mut d = None;
        D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
        d.unwrap()
    };
    let mk_buf = |size: u64| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
        }
        r.unwrap()
    };
    let refs = |r: &ID3D12Resource| -> u32 {
        let raw = windows::core::Interface::as_raw(r);
        std::mem::forget(r.clone());
        unsafe {
            let vt = *(raw as *const *const [usize; 3]);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute((*vt)[2]);
            release(raw)
        }
    };

    let gh_base = 0x36d3_0000usize;
    let gh_size = 4 * PAGE;
    let gh_buf = mk_buf(gh_size as u64);
    let gh_gpu = unsafe { gh_buf.GetGPUVirtualAddress() };

    set_home(gh_base, gh_size, &gh_buf, 0);
    homes::publish_card_fast_gh(gh_base, gh_size, &gh_buf);

    let slow_before = host::counters().iter().find(|c| c.0 == "mem: card bound PC memory (slow form), every bind").map_or(0, |c| c.1);
    assert_eq!(gpu_at((gh_base + 0x200) as u64, Access::Read, 256), Some((gh_gpu + 0x200, (gh_size - 0x200) as u64)));
    let h = home_for((gh_base + PAGE + 0x100) as u64, Access::Read).expect("card FAST_GH home");
    assert_eq!((h.offset, h.gpu, h.contiguous, h.pc), ((PAGE + 0x100) as u64, gh_gpu + (PAGE + 0x100) as u64, (gh_size - PAGE - 0x100) as u64, 0));

    let held = refs(&gh_buf);
    let lent = home_covering_lent((gh_base + 2 * PAGE) as u64, 512, Access::Read).expect("card FAST_GH lent");
    assert_eq!(refs(&gh_buf), held, "card-homed FAST_GH lends with zero COM AddRef/Release");
    assert_eq!(lent.resource(), windows::core::Interface::as_raw(&gh_buf));
    assert_eq!((lent.offset, lent.gpu, lent.contiguous, lent.pc), ((2 * PAGE) as u64, gh_gpu + (2 * PAGE) as u64, (2 * PAGE) as u64, 0));
    drop(lent);
    assert_eq!(refs(&gh_buf), held);

    let slow_after = host::counters().iter().find(|c| c.0 == "mem: card bound PC memory (slow form), every bind").map_or(0, |c| c.1);
    assert_eq!(slow_after, slow_before, "card-homed FAST_GH must count zero slow binds");
    assert!(home_covering_lent((gh_base + 3 * PAGE) as u64, (2 * PAGE) as u64, Access::Read).is_none());

    // An overlapping inner home immediately invalidates card FAST_GH and wins.
    let sub_buf = mk_buf(PAGE as u64);
    let sub_gpu = unsafe { sub_buf.GetGPUVirtualAddress() };
    set_home(gh_base + PAGE, PAGE, &sub_buf, 0);
    assert_eq!(gpu_at((gh_base + PAGE + 64) as u64, Access::Read, 64), Some((sub_gpu + 64, (PAGE - 64) as u64)));
    let held_sub = refs(&sub_buf);
    let lent_sub = home_covering_lent((gh_base + PAGE + 64) as u64, 64, Access::Read).expect("sub home");
    assert_eq!(refs(&sub_buf), held_sub + 1, "after invalidation, registered home lends with ref held");
    drop(lent_sub);
    clear_home(gh_base + PAGE, PAGE);

    // Re-publish card FAST_GH and confirm `clear_home` invalidates it cleanly.
    set_home(gh_base, gh_size, &gh_buf, 0);
    homes::publish_card_fast_gh(gh_base, gh_size, &gh_buf);
    assert_eq!(gpu_at(gh_base as u64, Access::Read, 64), Some((gh_gpu, gh_size as u64)));
    clear_home(gh_base, gh_size);
    assert!(gpu_at(gh_base as u64, Access::Read, 64).is_none(), "clear_home must invalidate card FAST_GH");
}
