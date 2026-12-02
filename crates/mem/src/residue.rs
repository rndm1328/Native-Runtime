//! The residue census of gate 5, a diagnostic switch. Once a graphics page of the streaming pool
//! has arrived and been sent to the card (`stream` says so with `graphics_page_sent`), the card
//! reads its copy, never those bytes again; what the processor still does with the page says
//! whether the PC copy can go.
//! - `VICTORY_MEM_RESIDUE=1`, writes: each processor view of the page is made read-only; the first
//!   write is counted, its writer logged by instruction address (the first sixteen), and the view
//!   made writable again. Reads pass untouched.
//! - `VICTORY_MEM_RESIDUE=read`, reads and writes: each view is made inaccessible. The first read
//!   is counted by who made it (the game's image, our own, another module) and the view made
//!   read-only; the first write is counted the same way and the view made writable.
//!
//! A write from our own image (stream filling a re-used page at the game's address) is counted
//! apart, not as residue. Two threads can fault on one view together: the second finds the view
//! already opened for its access and runs its instruction again; it is not passed on as a crash.
//! A copy made by Windows itself (a file read into the page, `ReadProcessMemory`) does not fault,
//! it fails: `read_census_holds` tells a caller that asks Windows first that the page is only
//! held by the census. Off, every call here is a no-op.

use std::collections::BTreeMap;
use std::sync::{Mutex, Once};
use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE};

use crate::PAGE;

/// What a watched view still holds back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Held {
    /// Everything: the first read and the first write are both to come.
    All,
    /// Writes: the first write is to come.
    Writes,
    /// Nothing: both were seen (kept, so a second thread's fault is known as ours).
    Nothing,
}

/// The views the census has protected, by address (each one page long).
static ARMED: Mutex<BTreeMap<usize, Held>> = Mutex::new(BTreeMap::new());
static SENT: host::Counter = host::Counter::new("mem: residue: graphics pages sent and watched");
static RESIDUE: host::Counter = host::Counter::new("mem: residue: processor writes to a page after it was sent (pages)");
static OURS: host::Counter = host::Counter::new("mem: residue: our own writes to a sent page (stream's requests to the game's address: not residue)");
static GAME_WRITES: host::Counter = host::Counter::new("mem: residue: of those writes, from the game's image (views)");
static READS: [host::Counter; 3] = [
    host::Counter::new("mem: residue: first processor read of a sent page, by the game's image (views)"),
    host::Counter::new("mem: residue: first processor read of a sent page, by our own image (views)"),
    host::Counter::new("mem: residue: first processor read of a sent page, by another module (views)"),
];
static AGAIN: host::Counter = host::Counter::new("mem: residue: faults on a view another thread had just opened (the instruction run again)");

/// Our own program's image: (base, size). A write from there is ours (stream's DirectStorage
/// worker filling a re-used page at the game's address), not the game's residue.
pub(crate) fn our_image() -> (usize, usize) {
    static IMAGE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *IMAGE.get_or_init(|| {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        unsafe { VirtualQuery(Some(our_image as fn() -> (usize, usize) as *const std::ffi::c_void), &mut m, size_of_val(&m)) };
        let base = m.AllocationBase as usize;
        let size = unsafe { *((base + *((base + 0x3c) as *const u32) as usize + 0x50) as *const u32) } as usize;
        (base, size)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    Writes,
    Reads,
}

fn mode() -> Mode {
    static ON: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MEM_RESIDUE").as_deref() {
        Ok("1") => Mode::Writes,
        Ok("read") => Mode::Reads,
        _ => Mode::Off,
    })
}

pub(crate) fn is_active() -> bool {
    mode() != Mode::Off
}

/// `stream`: the streaming pool's page `index` (`mem::pool_page`) has arrived and its bytes are
/// on the card; from now a processor touch of it is residue.
pub fn graphics_page_sent(index: u32) {
    crate::resident::page_sent(index);
    crate::release::page_sent(index);
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let Some(page) = crate::pool_page_number(index) else { return };
    let Some((sec, off)) = crate::page_of(page) else { return };
    let views = crate::state().pages.views_of(sec, off);
    SENT.hit();
    arm(&views, mode == Mode::Reads);
}

/// Whether the page at `va` is unreadable only because the read census holds it: a read by an
/// instruction of ours or the game's is served by the census and goes through. For a caller that
/// asks Windows to copy the bytes first (stream's readable check), which fails on such a page.
pub fn read_census_holds(va: usize) -> bool {
    mode() == Mode::Reads && held_all(va)
}

fn held_all(va: usize) -> bool {
    let view = va & !(PAGE - 1);
    if ARMED.lock().unwrap_or_else(|e| e.into_inner()).get(&view) != Some(&Held::All) {
        return false;
    }
    // The entry may be older than the view: the page must still be there and closed.
    let (committed, protect) = protection(view);
    committed && protect == PAGE_NOACCESS
}

/// (committed, protection) of the page at `va`, as Windows has it now.
fn protection(va: usize) -> (bool, PAGE_PROTECTION_FLAGS) {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of_val(&m)) };
    (n != 0 && m.State == MEM_COMMIT, m.Protect)
}

pub(crate) fn arm(views: &[usize], reads: bool) {
    static HANDLER: Once = Once::new();
    HANDLER.call_once(|| unsafe {
        our_image();
        AddVectoredExceptionHandler(1, Some(touch_hit));
    });
    let (protect, held) = if reads { (PAGE_NOACCESS, Held::All) } else { (PAGE_READONLY, Held::Writes) };
    let mut a = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    for &va in views {
        if reads {
            crate::source_regions::invalidate(va, PAGE);
        }
        let mut old = PAGE_PROTECTION_FLAGS(0);
        if unsafe { VirtualProtect(va as _, PAGE, protect, &mut old) }.is_ok() {
            a.insert(va, held);
        }
    }
}

unsafe extern "system" fn touch_hit(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0) || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let write = r.ExceptionInformation[0] == 1;
    let at = r.ExceptionInformation[1];
    let view = at & !(PAGE - 1);
    // ponytail: one lock over every armed view; per-view state if the census itself shows as slow.
    // The protection changes under the lock, so a second thread faulting on this view waits here
    // and then finds it opened.
    let Ok(mut a) = ARMED.lock() else { return 0 };
    let Some(held) = a.get_mut(&view) else { return 0 };
    let first = match (*held, write) {
        (Held::All, false) => Some((PAGE_READONLY, Held::Writes)),
        (Held::All | Held::Writes, true) => Some((PAGE_READWRITE, Held::Nothing)),
        _ => None,
    };
    let Some((protect, next)) = first else {
        // Opened for this access already, by another thread a moment ago: run the instruction
        // again, if Windows agrees the page now lets it through (else it is not ours to settle).
        drop(a);
        let (committed, now) = protection(view);
        if committed && (now == PAGE_READWRITE || (!write && now == PAGE_READONLY)) {
            AGAIN.hit();
            return -1;
        }
        return 0;
    };
    let mut old = PAGE_PROTECTION_FLAGS(0);
    if unsafe { VirtualProtect(view as _, PAGE, protect, &mut old) }.is_err() {
        a.remove(&view);
        return 0;
    }
    *held = next;
    drop(a);
    let from = r.ExceptionAddress as usize;
    let source = crate::watch::source(from);
    if !write {
        if READS[source].hit() <= 16 && source != 1 {
            host::log!("mem: residue: processor read at {at:#x} from {from:#x} ({})", crate::watch::source_name(from));
        }
        return -1;
    }
    if source == 1 {
        OURS.hit();
        return -1;
    }
    if source == 0 {
        GAME_WRITES.hit();
    }
    if RESIDUE.hit() <= 16 {
        host::log!("mem: residue: processor write at {at:#x} from {from:#x}");
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION: the view lets the access through now; it runs again
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE};

    /// The census can fire: a watched page takes reads silently, counts its first write once, and
    /// tells our own writes from the game's.
    #[test]
    fn a_write_after_sending_is_residue() {
        let _serial = crate::serial();
        let va = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        arm(&[va], false);
        let before = RESIDUE.get();
        assert_eq!(unsafe { std::ptr::read_volatile(va as *const u64) }, 0);
        assert_eq!(RESIDUE.get(), before, "a read is not residue");
        // The test's own write is from our image: ours, not residue, and the page is writable again.
        let ours = OURS.get();
        unsafe { std::ptr::write_volatile((va + 64) as *mut u64, 7) };
        unsafe { std::ptr::write_volatile((va + 128) as *mut u64, 8) };
        assert_eq!((OURS.get(), RESIDUE.get()), (ours + 1, before), "counted once per page, as ours");
        assert_eq!(unsafe { *((va + 64) as *const u64) }, 7);
        // A writer outside our image (Windows' own code filling a buffer) is residue.
        arm(&[va + PAGE], false);
        unsafe { windows::Win32::System::SystemInformation::GetSystemInfo((va + PAGE) as *mut _) };
        assert_eq!(RESIDUE.get(), before + 1, "a write from outside our image is residue");
        assert_ne!(unsafe { *((va + PAGE + 4) as *const u32) }, 0, "and it went through");
    }

    /// The read census: a watched page counts its first read and its first write apart, each by
    /// who made it; a page held only by the census is told from one that is not; and of many
    /// threads faulting on one view, one is counted and all go through.
    #[test]
    fn the_read_census_counts_first_reads_and_first_writes() {
        let _serial = crate::serial();
        let va = unsafe { VirtualAlloc(None, 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        unsafe { std::ptr::write_volatile(va as *mut u64, 41) };
        arm(&[va, va + PAGE], true);
        assert!(held_all(va) && held_all(va + 100) && !held_all(va + 2 * PAGE), "two pages held by the census; the third is not");
        let (reads, ours, residue) = (READS[1].get(), OURS.get(), RESIDUE.get());
        // Our own read: counted once, the bytes are there, and the first write is still to come.
        assert_eq!(unsafe { std::ptr::read_volatile(va as *const u64) }, 41);
        assert_eq!(unsafe { std::ptr::read_volatile((va + 8) as *const u64) }, 0);
        assert_eq!((READS[1].get(), OURS.get()), (reads + 1, ours), "one first read, by our image");
        assert!(!held_all(va), "read once: no longer wholly held");
        unsafe { std::ptr::write_volatile((va + 16) as *mut u64, 9) };
        unsafe { std::ptr::write_volatile((va + 24) as *mut u64, 9) };
        assert_eq!((READS[1].get(), OURS.get()), (reads + 1, ours + 1), "one first write, ours");
        assert_eq!(*ARMED.lock().unwrap().get(&va).unwrap(), Held::Nothing);
        // A write as the first touch, from outside our image: residue, and no read is counted.
        let other = READS[2].get();
        unsafe { windows::Win32::System::SystemInformation::GetSystemInfo((va + PAGE) as *mut _) };
        assert_eq!((READS[2].get(), RESIDUE.get()), (other, residue + 1));
        // Many threads on one freshly held view: one first read is counted, every read goes
        // through (a second thread's fault is run again, not passed on as a crash).
        arm(&[va + 2 * PAGE], true);
        let reads = READS[1].get();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(move || assert_eq!(unsafe { std::ptr::read_volatile((va + 2 * PAGE + 32) as *const u64) }, 0));
            }
        });
        assert_eq!(READS[1].get(), reads + 1, "eight readers, one first read");
    }
}
