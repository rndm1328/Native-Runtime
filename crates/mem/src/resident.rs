//! Resident memory by kind: a sampled census, no behaviour change. Every ten seconds a thread of
//! its own asks Windows which of the game's memory is in the process's working set (RAM this
//! process holds now), one 4 KiB page in each 64 KiB, at an offset that changes with every round
//! and page, so a figure is an estimate to about a sixteenth and no page is always or never asked.
//!
//! A page of a section is one physical page however many addresses show it: the game's views
//! and mem's own view of the section are asked, and the page is resident when any of them holds
//! it. The working set counts such a page once for each address that holds it; that second count
//! is given apart ("counted again"). The streaming pool's pages are split by what they are now:
//! system pages (no card view), graphics pages stream has said are wholly on the card (`page_sent`),
//! graphics pages not yet sent, and pages in no window. What the process's working set holds
//! beyond every figure here is the runtime's own (its heap, images, the driver's memory).
//! `VICTORY_MEM_RESIDENT=<seconds>` sets the interval (default 10; 0: no census).

use std::collections::HashMap;
use std::sync::Mutex;
use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, K32QueryWorkingSetEx, PROCESS_MEMORY_COUNTERS, PSAPI_WORKING_SET_EX_INFORMATION};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::pages::PAGE;

/// The streaming pool's pages stream has said are wholly on the card: one bit a pool page.
static SENT: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static CENSUS_MS: host::Counter = host::Counter::new("mem: resident census, milliseconds spent asking Windows (its own thread)");
static CENSUSES: host::Counter = host::Counter::new("mem: resident censuses taken");

/// Pool page `index` is wholly on the card (stream's word, as for the residue census).
pub(crate) fn page_sent(index: u32) {
    let mut s = SENT.lock().unwrap_or_else(|e| e.into_inner());
    let w = index as usize / 64;
    if s.len() <= w {
        s.resize(w + 1, 0);
    }
    s[w] |= 1 << (index % 64);
}

/// Pool pages `first..first + n` were mapped anew into the card's view: their bytes are to arrive
/// and be sent again.
pub(crate) fn pages_mapped_for_card(first: u32, n: u32) {
    let mut s = SENT.lock().unwrap_or_else(|e| e.into_inner());
    for i in first..first.saturating_add(n) {
        if let Some(w) = s.get_mut(i as usize / 64) {
            *w &= !(1 << (i % 64));
        }
    }
}

/// Whether pool page `index` is still wholly on the card by stream's word (not mapped anew since).
pub(crate) fn still_sent(index: u32) -> bool {
    is_sent(&SENT.lock().unwrap_or_else(|e| e.into_inner()), index as u64)
}

fn is_sent(bits: &[u64], index: u64) -> bool {
    bits.get(index as usize / 64).is_some_and(|w| w >> (index % 64) & 1 != 0)
}

/// What a page asked about is: the rows of the census.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    PoolSystem,
    PoolSent,
    PoolNotSent,
    PoolNoWindow,
    StaticOther,
    PerFrame,
    CardResults,
    ProcessorOnly,
    ShownNowhere,
}
pub(crate) const CLASSES: usize = 9;
const NAMES: [&str; CLASSES] = [
    "pool system pages",
    "pool graphics pages sent",
    "pool graphics pages not sent",
    "pool pages in no window",
    "1 other static assets",
    "2 per-frame",
    "3 card results",
    "4 processor-only",
    "section pages shown nowhere",
];

/// One 64 KiB page of memory, however many addresses show it.
#[derive(Clone, Copy, Default)]
struct Slot {
    /// The kind of the region a game view shows it in (1..=4; 0: none yet).
    kind: u8,
    /// In the streaming pool's section; shown by a game view; shown in the card's window.
    pool: bool,
    viewed: bool,
    card: bool,
    /// Its index in the pool (for the sent bit).
    index: u32,
    /// Addresses asked, and of them holding it.
    asked: u8,
    valid: u8,
}

/// What to ask Windows: the addresses, and the slot of each.
#[derive(Default)]
pub(crate) struct Plan {
    slots: Vec<Slot>,
    /// (address, slot, the address is a parked one)
    asks: Vec<(usize, u32, bool)>,
}

/// A view of a section: `len` bytes at `va` show `section` from `offset`; `kind` is the region's
/// (0: mem's own view or a parked address, no region), `card` whether it lies in the pool's card
/// window, `parked` whether it is a processor-window address whose unmap was deferred (no page
/// shows there for the game; the Windows view, and so the working set, still holds the page).
#[derive(Clone, Copy)]
pub(crate) struct ViewOf {
    pub va: usize,
    pub len: usize,
    pub section: usize,
    pub offset: u64,
    pub kind: u8,
    pub card: bool,
    pub parked: bool,
}

/// The 4 KiB step asked in a 64 KiB page: changes with the page and the round.
fn step(section: usize, page: u64, round: u64) -> usize {
    ((section as u64).wrapping_mul(0x9e37_79b9).wrapping_add(page.wrapping_mul(0x85eb_ca6b)).wrapping_add(round.wrapping_mul(7)) % 16) as usize * 4096
}

impl Plan {
    /// Every 64 KiB of a commit `[base, base + size)` of `kind`.
    pub(crate) fn commit(&mut self, base: usize, size: usize, kind: u8, round: u64) {
        for i in 0..size / PAGE {
            self.slots.push(Slot { kind, viewed: true, asked: 1, ..Default::default() });
            self.asks.push((base + i * PAGE + step(usize::MAX, (base / PAGE + i) as u64, round), self.slots.len() as u32 - 1, false));
        }
    }

    /// The views of sections (the game's and mem's own); `pool` is the streaming pool's section.
    pub(crate) fn views(&mut self, views: &[ViewOf], pool: Option<usize>, round: u64) {
        let mut by_page: HashMap<(usize, u64), u32> = HashMap::with_capacity(views.len());
        for v in views {
            for i in 0..v.len / PAGE {
                let page = v.offset / PAGE as u64 + i as u64;
                let slot = *by_page.entry((v.section, page)).or_insert_with(|| {
                    self.slots.push(Slot { pool: pool == Some(v.section), index: page as u32, ..Default::default() });
                    self.slots.len() as u32 - 1
                });
                let s = &mut self.slots[slot as usize];
                if s.asked == u8::MAX {
                    continue;
                }
                s.asked += 1;
                if v.kind != 0 {
                    s.viewed = true;
                    s.card |= v.card;
                    if s.kind == 0 {
                        s.kind = v.kind;
                    }
                }
                self.asks.push((v.va + i * PAGE + step(v.section, page, round), slot, v.parked));
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn asks(&self) -> usize {
        self.asks.len()
    }

    /// Ask `valid(addresses)` (one answer an address) and sum the answers.
    pub(crate) fn ask(mut self, sent: &[u64], valid: impl Fn(&[usize]) -> Vec<bool>) -> Resident {
        let addrs: Vec<usize> = self.asks.iter().map(|a| a.0).collect();
        let answers = valid(&addrs);
        let mut r = Resident { asked: self.asks.len(), ..Default::default() };
        for (&(_, slot, parked), ok) in self.asks.iter().zip(answers) {
            self.slots[slot as usize].valid += ok as u8;
            if parked {
                r.parked.1 += PAGE as u64;
                r.parked.0 += ok as u64 * PAGE as u64;
            }
        }
        for s in &self.slots {
            let class = match (s.pool, s.viewed, s.card) {
                (true, _, true) if is_sent(sent, s.index as u64) => Class::PoolSent,
                (true, _, true) => Class::PoolNotSent,
                (true, true, false) => Class::PoolSystem,
                (true, false, false) => Class::PoolNoWindow,
                (false, false, _) => Class::ShownNowhere,
                (false, true, _) => match s.kind {
                    1 => Class::StaticOther,
                    2 => Class::PerFrame,
                    3 => Class::CardResults,
                    _ => Class::ProcessorOnly,
                },
            };
            let row = &mut r.classes[class as usize];
            row.1 += PAGE as u64;
            if s.valid > 0 {
                row.0 += PAGE as u64;
                let more = (s.valid as u64 - 1) * PAGE as u64;
                r.again += more;
                r.again_by[class as usize] += more;
            }
        }
        r
    }
}

/// The census's answer: bytes by class, (resident, there are); bytes the working set counts again
/// (a page held at more than one address), in all and by the page's class; bytes at parked
/// processor-window addresses (holding their page, there are); addresses asked.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Resident {
    pub classes: [(u64, u64); CLASSES],
    pub again: u64,
    pub again_by: [u64; CLASSES],
    pub parked: (u64, u64),
    pub asked: usize,
}

impl Resident {
    /// What the working set counts for every figure here: each resident page, and those counted again.
    pub(crate) fn counted(&self) -> u64 {
        self.classes.iter().map(|c| c.0).sum::<u64>() + self.again
    }

    /// The gauges (MB): resident by class, the working set, and what of it is in no figure.
    pub(crate) fn gauges(&self, working_set: u64) -> Vec<(&'static str, f64)> {
        static GAUGES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
        let names = GAUGES.get_or_init(|| NAMES.iter().map(|n| &*Box::leak(format!("mem: resident {n} MB").into_boxed_str())).collect());
        let mb = |b: u64| (b >> 20) as f64;
        let mut g: Vec<(&'static str, f64)> = self.classes.iter().zip(names).map(|(c, &n)| (n, mb(c.0))).collect();
        // The pool's classes: what of "counted again" is theirs (a second or third address of a page).
        static FURTHER: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
        let further = FURTHER.get_or_init(|| NAMES[..4].iter().map(|n| &*Box::leak(format!("mem: resident {n} held at further addresses MB").into_boxed_str())).collect());
        g.extend(further.iter().zip(&self.again_by).map(|(&n, &b)| (n, mb(b))));
        g.push(("mem: resident at parked processor-window addresses (unmap deferred) MB", mb(self.parked.0)));
        g.push(("mem: parked processor-window addresses (unmap deferred) MB", mb(self.parked.1)));
        g.push(("mem: resident counted again by the working set (a page held at more than one address) MB", mb(self.again)));
        g.push(("mem: process working set MB", mb(working_set)));
        g.push(("mem: working set in no kind's figure MB", mb(working_set.saturating_sub(self.counted()))));
        g
    }

    /// The census in words: "class resident of held MB", then the working set's own figures.
    pub(crate) fn line(&self, working_set: u64, secs: f64, ms: f64) -> String {
        let mb = |b: u64| b >> 20;
        let rows: Vec<String> = self.classes.iter().zip(NAMES).filter(|(c, _)| c.1 > 0).map(|(c, n)| format!("{n} {} of {} MB", mb(c.0), mb(c.1))).collect();
        let again: Vec<String> = self.again_by.iter().zip(NAMES).filter(|(b, _)| **b > 0).map(|(b, n)| format!("{n} {} MB", mb(*b))).collect();
        format!(
            "mem resident at {secs:.0} s: {}; counted again {} MB; working set {} MB, of it in no kind's figure {} MB ({} addresses asked in {ms:.0} ms, one 4 KiB page in each 64 KiB); counted again by kind: {}; parked processor-window addresses holding a page {} of {} MB",
            rows.join(", "),
            mb(self.again),
            mb(working_set),
            mb(working_set.saturating_sub(self.counted())),
            self.asked,
            if again.is_empty() { "none".to_string() } else { again.join(", ") },
            mb(self.parked.0),
            mb(self.parked.1)
        )
    }
}

/// Windows' answer for each address: whether the page there is in this process's working set.
pub fn in_working_set(addrs: &[usize]) -> Vec<bool> {
    // A few thousand a call: each call holds the working set's lock for its length only.
    const CHUNK: usize = 4096;
    let mut out = Vec::with_capacity(addrs.len());
    let mut buf = vec![PSAPI_WORKING_SET_EX_INFORMATION::default(); CHUNK.min(addrs.len().max(1))];
    for c in addrs.chunks(CHUNK) {
        for (b, &a) in buf.iter_mut().zip(c) {
            *b = PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: a as _, ..Default::default() };
        }
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), buf.as_mut_ptr() as _, (c.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) }.as_bool();
        // Bit 0 of the attributes: the page is valid (in the working set) at this address.
        out.extend(buf[..c.len()].iter().map(|b| ok && unsafe { b.VirtualAttributes.Flags } & 1 != 0));
    }
    out
}

/// This process's working set in bytes.
pub(crate) fn working_set() -> u64 {
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) }.as_bool() {
        c.WorkingSetSize as u64
    } else {
        0
    }
}

/// The plan for mem's memory as it is now.
fn plan(round: u64) -> (Plan, Vec<u64>) {
    let regions = crate::regions();
    let pool = crate::streaming::pool_windows();
    let kind_at = |va: usize| regions.iter().filter(|r| va >= r.base && va < r.base + r.size).min_by_key(|r| r.size).map_or(0, |r| r.kind as u8);
    let mut views: Vec<ViewOf> = crate::pages::views_snapshot()
        .into_iter()
        .map(|(va, len, section, offset)| ViewOf { va, len, section, offset, kind: kind_at(va).max(1), card: pool.is_some_and(|w| va >= w.gpu && va < w.gpu + w.window), parked: false })
        .collect();
    // mem's own views, and the processor window's Windows views (the deferred unmap keeps them
    // past the game's unmap): one short hold of the state lock; the parked spans are worked out
    // outside it, against the logical views taken just before (a census, not a ledger).
    let (own, kernel) = {
        let s = crate::state();
        (s.pages.own_views(), s.pages.kernel_views())
    };
    let logical: Vec<(usize, usize, usize, u64)> = views.iter().map(|v| (v.va, v.len, v.section, v.offset)).collect();
    views.extend(own.into_iter().map(|(section, va, pages)| ViewOf { va, len: pages as usize * PAGE, section, offset: 0, kind: 0, card: false, parked: false }));
    views.extend(crate::pages::parked_spans(&kernel, &logical).into_iter().map(|(va, len, section, offset)| ViewOf { va, len, section, offset, kind: 0, card: false, parked: true }));
    let mut p = Plan::default();
    p.views(&views, pool.map(|w| w.section), round);
    for r in regions.iter().filter(|r| matches!(r.home, crate::Home::Plain | crate::Home::WriteOnlyPool)) {
        p.commit(r.base, r.size, r.kind as u8, round);
    }
    (p, SENT.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

/// One census: asked, summed, its gauges set and its line logged, with the placeholder-area
/// targets' figures and the game's card resources by size beside it.
fn census(round: u64) {
    let t = std::time::Instant::now();
    let (p, sent) = plan(round);
    let r = p.ask(&sent, in_working_set);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    CENSUSES.hit();
    CENSUS_MS.add(ms as u64);
    let ws = working_set();
    for (name, v) in r.gauges(ws) {
        host::meter::gauge(name, v);
    }
    host::log!("{}", r.line(ws, host::meter::since_launch(), ms));
    let f = crate::resources::target_figures();
    for (name, v) in crate::resources::target_gauges(&f) {
        host::meter::gauge(name, v);
    }
    if f.count > 0 {
        host::log!("{}", crate::resources::target_line(&f));
    }
    for owner in ["the game's resources", "the game's textures made in place", "gfx: depth twins"] {
        let sizes = crate::ledger::by_size(owner);
        if !sizes.is_empty() {
            host::log!("mem: card textures by size, {owner}: {}", crate::ledger::size_line(&sizes, 12));
        }
    }
    let sys = crate::ledger::sys_owners();
    if !sys.is_empty() {
        let total_mb: i64 = sys.iter().map(|x| x.1).sum::<i64>() >> 20;
        host::meter::gauge("mem: ledger system-memory GPU objects MB", total_mb as f64);
        let parts: Vec<String> = sys.iter().map(|&(o, b, n)| format!("{o} {} MB in {n}", b >> 20)).collect();
        host::log!("mem: system-memory Direct3D 12 objects by owner ({total_mb} MB): {}", parts.join(", "));
    }
    let groups = crate::ledger::alloc_groups(16 << 20);
    if !groups.is_empty() {
        let parts: Vec<String> = groups
            .iter()
            .take(12)
            .map(|&(loc, unit, o, n)| format!("{n} x {} KiB = {} MB ({}, {o})", unit >> 10, (unit * n as u64) >> 20, if loc { "card" } else { "sys" }))
            .collect();
        host::log!("mem: Direct3D 12 allocations by size (>=16 MiB total): {}", parts.join("; "));
    }
}

/// Start the census thread, once (from the budget's start, when the device comes).
pub(crate) fn start() {
    let secs: u64 = std::env::var("VICTORY_MEM_RESIDENT").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    if secs == 0 {
        host::log!("mem: resident census off (VICTORY_MEM_RESIDENT=0)");
        return;
    }
    std::thread::Builder::new()
        .name("mem resident".into())
        .spawn(move || {
            for round in 0u64.. {
                std::thread::sleep(std::time::Duration::from_secs(secs));
                census(round);
                // The address-space census: first with the sixth resident census, then every few.
                let every = crate::space::every();
                if every != 0 && round >= 5 && (round - 5) % every == 0 {
                    crate::space::census(round);
                }
            }
        })
        .expect("the mem resident thread");
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    /// Windows' own answer: of a fresh commit, the pages touched are in the working set and the
    /// others are not, whatever 4 KiB step of a 64 KiB page is asked.
    #[test]
    fn touched_pages_are_resident_and_untouched_ones_are_not() {
        let n = 32;
        let base = unsafe { VirtualAlloc(None, n * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // Every 4 KiB of the first half written.
        for at in (base..base + n / 2 * PAGE).step_by(4096) {
            unsafe { std::ptr::write_volatile(at as *mut u8, 1) };
        }
        for round in 0..3 {
            let mut p = Plan::default();
            p.commit(base, n * PAGE, 3, round);
            assert_eq!(p.asks(), n);
            let r = p.ask(&[], in_working_set);
            assert_eq!(r.classes[Class::CardResults as usize], ((n / 2 * PAGE) as u64, (n * PAGE) as u64), "round {round}");
            assert_eq!((r.again, r.counted()), (0, (n / 2 * PAGE) as u64));
        }
        assert!(working_set() > (n / 2 * PAGE) as u64);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) }.unwrap();
    }

    /// A page shown at two addresses is one page: resident when either holds it, counted again
    /// when both do; the pool's pages are split by window and by stream's word that they were sent.
    #[test]
    fn section_pages_are_counted_once_and_pool_pages_by_what_they_are() {
        let p = PAGE;
        // Section 7 is the pool: pages 0..4. Page 0 in the processor window only; pages 1 and 2 in
        // both windows; page 3 in mem's own view only. Section 9: one page of a per-frame region.
        let views = [
            ViewOf { va: 0x100_0000, len: 3 * p, section: 7, offset: 0, kind: 4, card: false, parked: false },
            ViewOf { va: 0x200_0000, len: 2 * p, section: 7, offset: p as u64, kind: 1, card: true, parked: false },
            ViewOf { va: 0x300_0000, len: 4 * p, section: 7, offset: 0, kind: 0, card: false, parked: false },
            ViewOf { va: 0x400_0000, len: p, section: 9, offset: 0, kind: 2, card: false, parked: false },
            // Pages 3 and 1 at parked addresses (their unmap was deferred): no window shows them there.
            ViewOf { va: 0x500_0000, len: p, section: 7, offset: 3 * p as u64, kind: 0, card: false, parked: true },
            ViewOf { va: 0x600_0000, len: p, section: 7, offset: p as u64, kind: 0, card: false, parked: true },
        ];
        let mut plan = Plan::default();
        plan.views(&views, Some(7), 0);
        assert_eq!(plan.asks(), 12);
        // Sent: pool page 1. Held: everything through the processor window and mem's own view,
        // page 3 at its parked address (page 1's parked address was dropped), nothing through the
        // card's window, and not section 9's page.
        let mut sent = vec![0u64];
        sent[0] |= 1 << 1;
        let valid = |a: &[usize]| a.iter().map(|&a| (0x100_0000..0x100_0000 + 3 * p).contains(&a) || (0x300_0000..0x300_0000 + 4 * p).contains(&a) || (0x500_0000..0x500_0000 + p).contains(&a)).collect();
        let r = plan.ask(&sent, valid);
        let mb = |c: Class| r.classes[c as usize];
        let p = p as u64;
        assert_eq!(mb(Class::PoolSystem), (p, p), "page 0");
        assert_eq!(mb(Class::PoolSent), (p, p), "page 1: sent, still resident");
        assert_eq!(mb(Class::PoolNotSent), (p, p), "page 2");
        assert_eq!(mb(Class::PoolNoWindow), (p, p), "page 3: mem's own view and a parked address, no window");
        assert_eq!(mb(Class::PerFrame), (0, p), "not resident");
        assert_eq!(r.again, 4 * p, "pages 0, 1, 2 and 3 are held at two addresses each");
        assert_eq!(r.again_by[Class::PoolSent as usize], p, "the sent page's second address");
        assert_eq!(r.again_by[Class::PoolNoWindow as usize], p, "page 3's parked address");
        assert_eq!(r.again_by.iter().sum::<u64>(), r.again);
        assert_eq!(r.parked, (p, 2 * p), "two parked addresses, one holding its page");
        assert_eq!(r.counted(), 8 * p);
        // A page held only at a parked address is resident: the census is not blind to it.
        let mut only = Plan::default();
        only.views(&views[4..5], Some(7), 0);
        let held = only.ask(&[], |a: &[usize]| vec![true; a.len()]);
        assert_eq!(held.classes[Class::PoolNoWindow as usize], (p, p));
        assert_eq!((held.again, held.parked), (0, (p, p)));
        assert_eq!(r.gauges(8 * p).last().unwrap().1, 0.0, "under 1 MB left: 0 MB");
        assert!(r.line(8 * p, 61.0, 2.0).starts_with("mem resident at 61 s: pool system pages 0 of 0 MB"));
        // A page mapped anew for the card is no longer sent.
        page_sent(70);
        assert!(is_sent(&SENT.lock().unwrap(), 70));
        pages_mapped_for_card(69, 3);
        assert!(!is_sent(&SENT.lock().unwrap(), 70));
    }
}
