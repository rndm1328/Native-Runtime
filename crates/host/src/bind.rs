//! The binder and the start: every import of every image we map goes to one of four places,
//! in this order: a table a crate of ours handed over; a console-only DLL nobody has written
//! yet (a generated thunk that stops loudly when touched); one of the game's own shipped DLLs
//! (mapped by us, so its imports come here too); Windows, with nothing in between.
//! The loader functions and the console-profile registry read are answered here, because
//! Windows cannot know about images it did not load.

use crate::pe::*;
use crate::{log, paths, Exports};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Console-only DLLs: never loaded from Windows even where this PC has a DLL of that name
/// (GameInput, the app-state notices and the game runtime exist on desktop Windows with
/// other meanings). The builder DLL is here so that it is never loaded (PLAN section 4).
/// exe: X-101 (verified); xgameruntime X-90..X-97. The app notices resolve on Windows (X-181) and
/// are kept here by choice: `sys` answers them as a PC that never suspends a running game.
const CONSOLE: &[&str] = &[
    "xmem.dll", "d3d12_xs.dll", "xg_xs.dll", "xcrdapi.dll", "chad.dll", "xapu.dll", "acphal.dll",
    "gameinput.dll", "xgameruntime.dll", "xboxbvhbuilder.dll",
    "api-ms-win-core-psm-appnotify-l1-1-0.dll", "api-ms-win-core-psm-appnotify-l1-1-1.dll",
];

fn norm(dll: &str) -> String {
    let b = dll.rsplit(['\\', '/']).next().unwrap_or(dll).to_ascii_lowercase();
    if b.contains('.') { b } else { b + ".dll" }
}

pub(crate) struct Module {
    name: String,
    path: PathBuf,
    img: Image,
    tls_callbacks: Vec<usize>,
    no_thread_calls: AtomicBool,
    next: AtomicPtr<Module>,
}

/// Images whose start notices have run, in the order they ran. Append-only and lock-free,
/// because it is read on every thread start under Windows' loader lock.
static LIVE_HEAD: AtomicPtr<Module> = AtomicPtr::new(std::ptr::null_mut());
static LIVE: AtomicBool = AtomicBool::new(false);

fn live() -> impl Iterator<Item = &'static Module> {
    let mut p = LIVE_HEAD.load(Ordering::Acquire);
    std::iter::from_fn(move || {
        let m = unsafe { p.as_ref()? };
        p = m.next.load(Ordering::Acquire);
        Some(m)
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Ours,
    Host,
    Game,
    Windows,
    Unwritten,
    WindowsMissing,
}

struct Host {
    census: bool,
    ours: HashMap<(String, String), usize>,
    mods: Vec<&'static Module>,
    pending: Vec<&'static Module>,
    tail: Option<&'static Module>,
    windows: HashMap<String, usize>,
    pseudo: HashMap<String, usize>,
    made: HashMap<(String, String), usize>,
}

static HOST: Mutex<Option<Host>> = Mutex::new(None);

/// Exports of the game's own DLLs that a crate of ours wraps: (DLL, name, our function, where
/// the real address goes).
static WRAPS: Mutex<Vec<(String, String, usize, &'static AtomicUsize)>> = Mutex::new(Vec::new());

pub(crate) fn wrap_game_export(dll: &str, name: &str, wrapper: usize, real: &'static AtomicUsize) {
    WRAPS.lock().unwrap_or_else(|e| e.into_inner()).push((norm(dll), name.to_string(), wrapper, real));
}

/// The wrapper an import of game DLL `dll`'s `name` binds to, its real address `a` (forwards
/// followed) kept for it; None when nothing wraps it or the export is missing.
fn wrapped(dll: &str, name: &str, a: usize) -> Option<usize> {
    if a == 0 {
        return None;
    }
    let w = WRAPS.lock().unwrap_or_else(|e| e.into_inner());
    let &(_, _, wrapper, real) = w.iter().find(|(d, n, ..)| d == dll && n == name)?;
    real.store(a, Ordering::Release);
    Some(wrapper)
}

fn host() -> std::sync::MutexGuard<'static, Option<Host>> {
    HOST.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the generated thunks know about their import.
struct Thunk {
    dll: String,
    name: String,
    target: usize,
    slot: usize,
    touched: AtomicBool,
    /// A method of an interface nobody has written (`host::unwritten`), not an import.
    method: bool,
}

static TOUCHES: AtomicU64 = AtomicU64::new(0);
static CENSUS: AtomicBool = AtomicBool::new(false);

// Every thunk is `mov r11, <its Thunk>; jmp [rip]; <thunk_common>`. thunk_common keeps the
// argument registers, asks first_touch where to go, and jumps there with them intact.
std::arch::global_asm!(
    ".globl victory_thunk_common",
    ".p2align 4",
    ".seh_proc victory_thunk_common",
    "victory_thunk_common:",
    "push rcx", ".seh_pushreg rcx", "push rdx", ".seh_pushreg rdx",
    "push r8", ".seh_pushreg r8", "push r9", ".seh_pushreg r9",
    "sub rsp, 0x68", ".seh_stackalloc 0x68",
    ".seh_endprologue",
    "movdqu [rsp+0x20], xmm0", "movdqu [rsp+0x30], xmm1", "movdqu [rsp+0x40], xmm2", "movdqu [rsp+0x50], xmm3",
    "mov rcx, r11",
    "mov rdx, [rsp+0x88]", // the game's return address
    "lea r8, [rsp+0x68]",  // r9 r8 rdx rcx as pushed
    "call {ft}",
    "movdqu xmm0, [rsp+0x20]", "movdqu xmm1, [rsp+0x30]", "movdqu xmm2, [rsp+0x40]", "movdqu xmm3, [rsp+0x50]",
    "add rsp, 0x68",
    "pop r9", "pop r8", "pop rdx", "pop rcx",
    "jmp rax",
    ".seh_endproc",
    ft = sym first_touch,
);
extern "C" {
    fn victory_thunk_common();
}

extern "C" fn first_touch(t: &Thunk, ret: usize, regs: &[u64; 4]) -> usize {
    let err = unsafe { GetLastError() };
    if !t.touched.swap(true, Ordering::AcqRel) && CENSUS.load(Ordering::Relaxed) {
        let n = TOUCHES.fetch_add(1, Ordering::Relaxed) + 1;
        log!("census {n:>5} {}!{}", t.dll, t.name);
    }
    if t.target == 0 {
        if let Some(answer) = crate::listen::unwritten_hit(&t.dll, &t.name, t.method, ret, &[regs[3], regs[2], regs[1], regs[0]]) {
            unsafe { SetLastError(if t.method { err } else { 120 }) }; // ERROR_CALL_NOT_IMPLEMENTED
            return answer;
        }
        // Not bound: the failure the game handles (a method's E_NOTIMPL; an import's 0 with
        // ERROR_CALL_NOT_IMPLEMENTED). The thunk has unwind information, so the walk goes
        // through it into the caller.
        let callers = crate::crash::callers(10);
        if crate::go_on(&format!("unwritten import {}!{}", t.dll, t.name)) {
            log!("  called from {callers}");
        }
        unsafe { SetLastError(120) };
        return if t.method { 0x8000_4001 } else { 0 };
    }
    if t.slot != 0 {
        wr(t.slot, t.target);
    }
    unsafe { SetLastError(err) };
    t.target
}

/// A generated thunk: logs its first touch in the census, then jumps to `target` (and writes
/// it into `slot` if one is given), or stops naming itself when `target` is 0.
pub(crate) fn make_thunk(dll: &str, name: &str, target: usize, slot: usize) -> usize {
    make_thunk_as(dll, name, target, slot, false)
}

/// `make_thunk`, saying whether it stands for a method of an interface.
pub(crate) fn make_thunk_as(dll: &str, name: &str, target: usize, slot: usize, method: bool) -> usize {
    // ponytail: thunks live in read-write-execute pages so one can be added while others
    // run; a few hundred exist in a run (thousands with the listener).
    let info = Box::leak(Box::new(Thunk { dll: dll.into(), name: name.into(), target, slot, touched: AtomicBool::new(false), method }));
    emit_thunk(info as *const Thunk as usize, victory_thunk_common as *const () as usize)
}

/// A 24-byte thunk: `mov r11, info; jmp [rip]; common` (the listener's thunks too, and gfx's
/// list-table thunks).
pub fn emit_thunk(info: usize, common: usize) -> usize {
    const PAGE: usize = 0x10000;
    static NEXT: Mutex<(usize, usize)> = Mutex::new((0, 0));
    let mut page = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    if page.0 == 0 || page.1 + 24 > PAGE {
        let p = unsafe { VirtualAlloc(0, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) };
        if p == 0 {
            crate::stop_now("host: no memory for import thunks");
        }
        *page = (p, 0);
    }
    let at = page.0 + page.1;
    page.1 += 24;
    let mut code = [0u8; 24];
    code[..2].copy_from_slice(&[0x49, 0xbb]);
    code[2..10].copy_from_slice(&(info as u64).to_le_bytes());
    code[10..16].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    code[16..].copy_from_slice(&(common as u64).to_le_bytes());
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, 24) };
    at
}

fn executable(addr: usize) -> bool {
    let mut mi: MemInfo = unsafe { std::mem::zeroed() };
    let got = unsafe { VirtualQuery(addr, &mut mi, std::mem::size_of::<MemInfo>()) };
    got != 0 && mi.protect & 0xf0 != 0
}

impl Host {
    fn thunk(&mut self, dll: &str, name: &str, target: usize, slot: usize) -> usize {
        make_thunk(dll, name, target, slot)
    }

    fn pseudo(&mut self, dll: &str) -> usize {
        *self.pseudo.entry(dll.into()).or_insert_with(|| Box::leak(Box::new([0u64; 2])) as *const _ as usize)
    }

    /// Console-only: on the list, or named by a table of ours and not a DLL Windows has (a
    /// table may also answer single functions of a Windows DLL; the rest stay Windows').
    fn is_console(&mut self, dll: &str) -> bool {
        CONSOLE.contains(&dll) || (self.ours.keys().any(|(d, _)| d == dll) && self.windows(dll) == 0)
    }

    /// One of the game's own DLLs: in the game's folder and not one Windows has.
    fn is_game_dll(dll: &str) -> Option<PathBuf> {
        let p = paths::game_dir().join(dll);
        let sys = PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into())).join("System32").join(dll);
        (p.is_file() && !sys.is_file()).then_some(p)
    }

    /// Windows' own DLL of that name (System32 only), loaded once; 0 if Windows has none.
    fn windows(&mut self, dll: &str) -> usize {
        if let Some(&h) = self.windows.get(dll) {
            return h;
        }
        let w: Vec<u16> = dll.encode_utf16().chain([0]).collect();
        let h = unsafe { LoadLibraryExW(w.as_ptr(), 0, 0x800) };
        self.windows.insert(dll.into(), h);
        h
    }

    fn module(&self, base: usize) -> Option<&'static Module> {
        self.mods.iter().copied().find(|m| m.img.base == base)
    }

    fn resolve(&mut self, dll: &str, name: &str) -> (usize, Kind) {
        if let Some(&a) = self.ours.get(&(dll.to_string(), name.to_string())) {
            return (crate::listen::listen(&format!("{dll}!{name}"), 0, a), Kind::Ours);
        }
        if self.is_console(dll) {
            return (0, Kind::Unwritten);
        }
        if let Some(&(_, a)) = OVERRIDES.iter().find(|(n, _)| *n == name) {
            return (a(), Kind::Host);
        }
        if let Some(&(_, a)) = FILE_OVERRIDES.iter().find(|(n, _)| *n == name) {
            return (a(), Kind::Host);
        }
        if let Some(path) = Self::is_game_dll(dll) {
            let (a, kind) = match self.map_dll(dll, &path) {
                Ok(m) => match m.img.export(name) {
                    // The upscaler loader's entries (UPSCALER.md): listened, so the run shows them.
                    Some(Ok(a)) => (if name.starts_with("ffx") { crate::listen::listen(&format!("{dll}!{name}"), 0, a) } else { a }, Kind::Game),
                    Some(Err(fwd)) => match fwd.split_once('.') {
                        Some((d, n)) => self.resolve(&norm(d), n),
                        None => (0, Kind::WindowsMissing),
                    },
                    None => (0, Kind::WindowsMissing),
                },
                Err(e) => {
                    // Not mappable: its imports are unbound (they answer failure when called).
                    crate::go_on(&format!("host: map {dll}: {e}"));
                    (0, Kind::WindowsMissing)
                }
            };
            return match wrapped(dll, name, a) {
                Some(w) => (w, Kind::Host),
                None => (a, kind),
            };
        }
        let h = self.windows(dll);
        let a = if h == 0 { 0 } else { proc_address(h, name) };
        (a, if a == 0 { Kind::WindowsMissing } else { Kind::Windows })
    }

    /// Map one of the game's DLLs (or return it if mapped already). Its start notice runs
    /// later, from `pending`, after everything it imports has been mapped.
    fn map_dll(&mut self, dll: &str, path: &Path) -> Result<&'static Module, String> {
        if let Some(m) = self.mods.iter().find(|m| m.name == dll) {
            return Ok(m);
        }
        let img = map_file(path)?;
        let m = self.load(dll, path, img, None)?;
        self.pending.push(m);
        Ok(m)
    }

    /// Relocate, bind, protect, register unwind tables and TLS for a mapped image.
    fn load(&mut self, dll: &str, path: &Path, img: Image, exe_tls: Option<Vec<usize>>) -> Result<&'static Module, String> {
        let relocs = img.relocate()?;
        let m: &'static Module = Box::leak(Box::new(Module { name: dll.into(), path: path.into(), img, tls_callbacks: Vec::new(), no_thread_calls: AtomicBool::new(false), next: AtomicPtr::new(std::ptr::null_mut()) }));
        self.mods.push(m);
        let mut counts = [0usize; 6];
        let mut data = 0;
        for (idll, name, slot) in m.img.imports() {
            let idll = norm(&idll);
            let (a, kind) = self.resolve(&idll, &name);
            counts[kind as usize] += 1;
            let bound = if a == 0 {
                log!("host: {dll}: {} {idll}!{name}", if kind == Kind::Unwritten { "UNWRITTEN" } else { "MISSING-ON-WINDOWS" });
                self.thunk(&idll, &name, 0, slot)
            } else if !executable(a) {
                data += 1;
                a
            } else if self.census {
                self.thunk(&idll, &name, a, slot)
            } else {
                a
            };
            wr(slot, bound);
        }
        log!("host: {dll}: at {:#x}{}, {} imports: ours {}, host {}, game {}, windows {} ({data} data), unwritten {}, missing on windows {}",
            m.img.base, if relocs > 0 { format!(" (relocated, {relocs} fixups)") } else { String::new() },
            counts.iter().sum::<usize>(), counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]);
        m.img.protect()?;
        if self.census {
            // The thunks write the real address into the IAT at the first touch.
            let (rva, size) = m.img.dir(12);
            let mut old = 0;
            unsafe { VirtualProtect(m.img.base + rva, size, PAGE_READWRITE, &mut old) };
        }
        let unwind = m.img.register_unwind()?;
        let cbs = match exe_tls { Some(c) => c, None => self.tls(m)? };
        unsafe { (*(m as *const Module as *mut Module)).tls_callbacks = cbs };
        log!("host: {dll}: {unwind} unwind entries, {} TLS callbacks", m.tls_callbacks.len());
        Ok(m)
    }

    /// Thread-local storage for a mapped DLL: its own slot, made by a stand-in.
    fn tls(&mut self, m: &Module) -> Result<Vec<usize>, String> {
        let Some((index, index_at, cbs)) = stand_in(&m.name, &m.img)? else { return Ok(Vec::new()) };
        write_index(index_at, index);
        Ok(cbs)
    }

    fn go_live(&mut self, m: &'static Module) {
        match self.tail {
            None => LIVE_HEAD.store(m as *const _ as *mut _, Ordering::Release),
            Some(t) => t.next.store(m as *const _ as *mut _, Ordering::Release),
        }
        self.tail = Some(m);
    }
}

/// Windows' loader owns the per-thread TLS vectors, so it makes the slot for a mapped image
/// through a stand-in DLL carrying the image's template. Returns (slot, the image's index
/// word, its callbacks).
fn stand_in(name: &str, img: &Image) -> Result<Option<(u32, usize, Vec<usize>)>, String> {
    let Some((start, end, zero, ch, index_at, cbs)) = img.tls() else { return Ok(None) };
    let template = unsafe { std::slice::from_raw_parts(start as *const u8, end.saturating_sub(start)) };
    let file = tls_dll(template, zero, ch);
    let dir = paths::cache_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(format!("tls-{name}-{:016x}.dll", fnv(&file)));
    if std::fs::read(&path).ok().as_deref() != Some(&file[..]) {
        let tmp = dir.join(format!("tls-{name}-{:016x}.{}.tmp", fnv(&file), std::process::id()));
        std::fs::write(&tmp, &file).map_err(|e| format!("{}: {e}", tmp.display()))?;
        let _ = std::fs::rename(&tmp, &path);
        let _ = std::fs::remove_file(&tmp);
    }
    let w: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
    let h = unsafe { LoadLibraryExW(w.as_ptr(), 0, 0) };
    if h == 0 {
        return Err(format!("TLS stand-in {} did not load: error {}", path.display(), unsafe { GetLastError() }));
    }
    Ok(Some((rd(h + TLS_INDEX_RVA), index_at, cbs)))
}

fn write_index(at: usize, index: u32) {
    let mut old = 0;
    unsafe { VirtualProtect(at, 4, PAGE_READWRITE, &mut old) };
    wr(at, index);
    unsafe { VirtualProtect(at, 4, old, &mut old) };
}

/// Where our own program's TLS block went: slot 0 of every thread belongs to the game's exe.
static OUR_SLOT: AtomicU32 = AtomicU32::new(0);

fn tls_vector() -> usize {
    let teb: usize;
    unsafe { std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb, options(nostack, readonly, preserves_flags)) };
    rd(teb + 0x58)
}
fn swap_slots(vector: usize, k: usize) {
    if vector != 0 {
        let (a, b) = (rd::<usize>(vector), rd::<usize>(vector + 8 * k));
        wr(vector, b);
        wr(vector + 8 * k, a);
    }
}

#[repr(C)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    id: u32,
    owner: u32,
    base_pri: i32,
    delta_pri: i32,
    flags: u32,
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> isize;
    fn Thread32First(snap: isize, e: *mut ThreadEntry) -> i32;
    fn Thread32Next(snap: isize, e: *mut ThreadEntry) -> i32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
    fn CloseHandle(h: isize) -> i32;
    fn GetCurrentThreadId() -> u32;
}
#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn NtQueryInformationThread(h: isize, class: u32, info: *mut u8, len: u32, ret: *mut u32) -> i32;
}

/// Part of the game's exe assumes its TLS slot is 0, as it always is for an exe under
/// Windows' own loader (exe: X-190..X-193, verified: 18,742 slot-0 reads in 8,722 functions). Slot 0 is our
/// program's. So the exe's stand-in slot k is made and on every thread the pointers in
/// slots 0 and k trade places: slot 0 holds the game's block, slot k ours. Our program's
/// index word becomes k and the game's 0. Threads alive now are swapped here (before any
/// thread of ours other than this one exists); threads made later swap in `thread_notice`
/// before anything on them reads TLS. Blocks never move, so a pointer into one taken before
/// the swap stays right; Windows' reallocation of the vectors (when a DLL with TLS loads)
/// copies them slot by slot and keeps the swap.
fn take_slot_zero(img: &Image) -> Result<Vec<usize>, String> {
    let Some((k, game_index_at, cbs)) = stand_in("game-exe", img)? else { return Ok(Vec::new()) };
    let me = unsafe { GetModuleHandleW(std::ptr::null()) };
    let Some((.., our_index_at, _)) = Image::at(me).tls() else {
        if k != 0 {
            return Err(format!("TLS slot 0 is held by a DLL, not by our program; the game's exe needs it (its slot is {k})"));
        }
        write_index(game_index_at, 0);
        return Ok(cbs);
    };
    if rd::<u32>(our_index_at) != 0 || k == 0 {
        return Err(format!("our program's TLS slot is {}, the game's stand-in got {k}: cannot give the game slot 0", rd::<u32>(our_index_at)));
    }
    let (pid, me_tid) = (std::process::id(), unsafe { GetCurrentThreadId() });
    let mut others = Vec::new();
    let snap = unsafe { CreateToolhelp32Snapshot(4, 0) };
    let mut e = ThreadEntry { size: std::mem::size_of::<ThreadEntry>() as u32, usage: 0, id: 0, owner: 0, base_pri: 0, delta_pri: 0, flags: 0 };
    let mut more = unsafe { Thread32First(snap, &mut e) } != 0;
    while more {
        if e.owner == pid && e.id != me_tid {
            others.push(e.id);
        }
        more = unsafe { Thread32Next(snap, &mut e) } != 0;
    }
    unsafe { CloseHandle(snap) };
    let mut swapped = 0;
    for id in &others {
        let h = unsafe { OpenThread(0x40, 0, *id) }; // THREAD_QUERY_INFORMATION
        let mut tbi = [0u8; 48];
        if h != 0 && unsafe { NtQueryInformationThread(h, 0, tbi.as_mut_ptr(), 48, std::ptr::null_mut()) } >= 0 {
            swap_slots(rd(rd::<usize>(tbi.as_ptr() as usize + 8) + 0x58), k as usize);
            swapped += 1;
        }
        if h != 0 {
            unsafe { CloseHandle(h) };
        }
    }
    if swapped != others.len() {
        return Err(format!("TLS: could swap only {swapped} of {} other threads", others.len()));
    }
    OUR_SLOT.store(k, Ordering::Release);
    // From here to the index write, nothing on this thread may touch our TLS.
    swap_slots(tls_vector(), k as usize);
    write_index(our_index_at, k);
    write_index(game_index_at, 0);
    log!("host: TLS: the game's exe has slot 0 on every thread; our program's block moved to slot {k} ({swapped} other threads swapped)");
    Ok(cbs)
}

type Notice = unsafe extern "system" fn(usize, u32, usize) -> i32;

/// Run a module's start notices (TLS callbacks, then its DLL entry) and put it on the live
/// list, so threads made from now on tell it they start and end.
fn start(m: &'static Module) {
    for &cb in &m.tls_callbacks {
        unsafe { std::mem::transmute::<usize, Notice>(cb)(m.img.base, 1, 0) };
    }
    if m.img.is_dll() && m.img.entry_rva() != 0 {
        let ok = unsafe { std::mem::transmute::<usize, Notice>(m.img.base + m.img.entry_rva() as usize)(m.img.base, 1, 0) };
        if ok == 0 {
            // Its start notice said no; the game's own code goes on with it as it is.
            crate::go_on(&format!("host: {} refused to start", m.name));
        }
    }
    host().as_mut().unwrap().go_live(m);
}

fn start_pending() {
    loop {
        let next = { let mut g = host(); let h = g.as_mut().unwrap(); (!h.pending.is_empty()).then(|| h.pending.remove(0)) };
        match next {
            Some(m) => start(m),
            None => break,
        }
    }
}

/// Windows calls our exe's TLS callbacks on every thread start and end: pass them on to the
/// mapped images, as Windows would if it had loaded them.
unsafe extern "system" fn thread_notice(_: *mut c_void, reason: u32, _: *mut c_void) {
    let k = OUR_SLOT.load(Ordering::Acquire);
    if reason == 2 && k != 0 {
        swap_slots(tls_vector(), k as usize); // first, before anything reads TLS here
    }
    if !LIVE.load(Ordering::Acquire) || !matches!(reason, 0 | 2 | 3) {
        return;
    }
    if reason == 0 {
        crate::meter::scorecard(); // the process ends through the game's own exit
        crate::listen::write();
    }
    for m in live() {
        for &cb in &m.tls_callbacks {
            std::mem::transmute::<usize, Notice>(cb)(m.img.base, reason, 0);
        }
        if m.img.is_dll() && m.img.entry_rva() != 0 && (reason == 0 || !m.no_thread_calls.load(Ordering::Relaxed)) {
            std::mem::transmute::<usize, Notice>(m.img.base + m.img.entry_rva() as usize)(m.img.base, reason, 0);
        }
    }
}
#[used]
#[link_section = ".CRT$XLB"]
static THREAD_NOTICE: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = thread_notice;

fn proc_address(h: usize, name: &str) -> usize {
    match name.strip_prefix('#') {
        Some(o) => unsafe { GetProcAddress(h, o.parse::<usize>().unwrap_or(0) as *const u8) },
        None => {
            let c: Vec<u8> = name.bytes().chain([0]).collect();
            unsafe { GetProcAddress(h, c.as_ptr()) }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Patch sites: `<crate>.patches.txt` files in the sites folder (other files there are each
// crate's own data), one site a line:
//   name  rva  length  fnv1a64-of-the-original-bytes  [if-env VAR] [replacement]   # ledger id
// An optional `if-env VAR` prefix makes the patch opt-in: the site is still hash-checked, and
// its replacement is applied only when environment variable `VAR` is set and non-empty.
// The replacement is hex bytes of the same length; or `jmp` (an absolute jump, length 14 or
// more, to the export a crate hands over as dll "site", name = the site's name); or
// `call-hook` on a 5-byte `call rel32`: the call goes to a stub of ours that calls the
// original function with the same four register arguments, then the crate's "site" export as
// `extern "system" fn(returned, rcx, rdx, r8, r9)`, and returns what the original returned.
// Only for functions with no stack arguments. A site with no replacement is checked only.
// Any mismatch stops the start.

struct Site {
    name: String,
    rva: usize,
    len: usize,
    hash: u64,
    with: Vec<String>,
    file: String,
}

fn read_sites() -> Vec<Site> {
    let dir = paths::sites_dir();
    let mut files: Vec<_> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(".patches.txt")).collect();
    files.sort();
    if files.is_empty() {
        crate::log!("host: no *.patches.txt files found in VICTORY_SITES ({}); runtime hooks will not be patched (set VICTORY_SITES to your external sites folder)", dir.display());
    }
    let mut out = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap_or_else(|e| {
            crate::go_on(&format!("host: sites {}: {e}", f.display()));
            String::new() // its patches are left out
        });
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let w: Vec<&str> = line.split_whitespace().collect();
            let hex = |s: &str| usize::from_str_radix(s.trim_start_matches("0x"), 16).ok();
            let site = match w[..] {
                [name, rva, len, hash, ref rest @ ..] => (|| Some(Site {
                    name: name.into(), rva: hex(rva)?, len: len.parse().ok()?, hash: u64::from_str_radix(hash.trim_start_matches("0x"), 16).ok()?,
                    with: rest.iter().map(|s| s.to_string()).collect(), file: f.display().to_string(),
                }))(),
                _ => None,
            };
            match site {
                Some(s) => out.push(s),
                None => {
                    crate::go_on(&format!("host: sites {} line {}: cannot read `{line}`", f.display(), i + 1));
                }
            }
        }
    }
    out
}

/// The sites whose bytes are the ones they were written for; any other is left out (unpatched).
fn check_sites(img: &Image, sites: Vec<Site>) -> Vec<Site> {
    sites.into_iter().filter(|s| {
        if s.rva + s.len > img.size {
            crate::go_on(&format!("host: site {} ({}) lies outside the image", s.name, s.file));
            return false;
        }
        let bytes = unsafe { std::slice::from_raw_parts((img.base + s.rva) as *const u8, s.len) };
        if fnv(bytes) != s.hash {
            crate::go_on(&format!("host: site {} ({}) does not match: found {:016x}", s.name, s.file, fnv(bytes)));
            return false;
        }
        true
    }).collect()
}

fn apply_sites(h: &Host, img: &Image, sites: &[Site]) -> usize {
    let mut n = 0;
    for s in sites {
        let mut with_slice = s.with.as_slice();
        if with_slice.first().map(String::as_str) == Some("if-env") {
            let Some(var) = with_slice.get(1) else {
                crate::go_on(&format!("host: site {} ({}): if-env needs an environment variable name", s.name, s.file));
                continue;
            };
            if !std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
                continue;
            }
            with_slice = &with_slice[2..];
            crate::log!("host: site {} enabled ({var} set)", s.name);
        }
        let Some(with) = with_slice.first() else { continue };
        let made = (|| -> Result<Vec<u8>, String> {
        let site_export = |name: &str| -> Result<usize, String> {
            match h.ours.get(&("site.dll".to_string(), name.to_string())) {
                Some(&a) => Ok(a),
                None => Err(format!("host: site {} ({}) names \"site\" {name}, and no crate hands it over", s.name, s.file)),
            }
        };
        let at = img.base + s.rva;
        let call_to = |stub: usize| -> Result<Vec<u8>, String> {
            let rel = stub as i64 - (at as i64 + 5);
            if rel != rel as i32 as i64 {
                return Err(format!("host: site {}: no stub within reach of a call", s.name));
            }
            let mut b = vec![0xe8];
            b.extend((rel as i32).to_le_bytes());
            b.resize(s.len, 0x90);
            Ok(b)
        };
        let bytes: Vec<u8> = if with == "call-hook" {
            // call-hook [export ...]: the hooks run in order after the original.
            let names: Vec<&str> = if with_slice.len() > 1 { with_slice[1..].iter().map(|x| x.as_str()).collect() } else { vec![s.name.as_str()] };
            if s.len != 5 || rd::<u8>(at) != 0xe8 {
                return Err(format!("host: site {} is not a 5-byte call", s.name));
            }
            let target = (at as i64 + 5 + rd::<i32>(at + 1) as i64) as usize;
            let mut info = vec![target, hooks_after as *const () as usize, names.len()];
            for n in &names {
                info.push(site_export(n)?);
            }
            let info = Box::leak(info.into_boxed_slice()).as_ptr() as u64;
            let mut code = vec![0x49, 0xbb];
            code.extend(info.to_le_bytes());
            code.extend([0xff, 0x25, 0, 0, 0, 0]);
            code.extend((victory_hook_common as *const () as u64).to_le_bytes());
            call_to(near_stub(img, &code))?
        } else if with == "inline-call" {
            // inline-call export reg...: code with no call in it is replaced by a call to the
            // export with up to four of the site's registers as arguments; everything else
            // (all registers, flags, the extended state) is kept.
            let (Some(name), regs) = (with_slice.get(1), &with_slice[2.min(with_slice.len())..]) else {
                return Err(format!("host: site {}: inline-call needs an export name", s.name))
            };
            // The extended state must fit the 4 KiB the stub keeps for it.
            let xsave = std::arch::x86_64::__cpuid_count(0xd, 0).ebx;
            if xsave > 0x1000 {
                return Err(format!("host: this processor's extended state is {xsave} bytes; inline calls keep 4096"));
            }
            if s.len < 5 || regs.len() > 4 {
                return Err(format!("host: site {}: inline-call needs 5 bytes or more and at most 4 registers", s.name));
            }
            let mut info = vec![site_export(name)?, regs.len()];
            for r in regs {
                match SAVED.iter().position(|x| x.eq_ignore_ascii_case(r)) {
                    Some(i) => info.push(i),
                    None => return Err(format!("host: site {}: register {r} is not one of {SAVED:?}", s.name)),
                }
            }
            let info = Box::leak(info.into_boxed_slice()).as_ptr() as u64;
            let mut code = vec![0x41, 0x53, 0x49, 0xbb]; // push r11; mov r11, info
            code.extend(info.to_le_bytes());
            code.extend([0xff, 0x25, 0, 0, 0, 0]);
            code.extend((victory_inline_common as *const () as u64).to_le_bytes());
            call_to(near_stub(img, &code))?
        } else if with == "jmp" {
            let to = site_export(&s.name)?;
            if s.len < 14 {
                return Err(format!("host: site {} is {} bytes, a jump needs 14", s.name, s.len));
            }
            let mut b = vec![0xcc; s.len];
            b[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
            b[6..14].copy_from_slice(&(to as u64).to_le_bytes());
            b
        } else {
            let b: Option<Vec<u8>> = (0..with.len()).step_by(2).map(|i| with.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok())).collect();
            match b {
                Some(b) if b.len() == s.len => b,
                _ => return Err(format!("host: site {}: replacement is not {} hex bytes", s.name, s.len)),
            }
        };
        Ok(bytes)
        })();
        // A site that cannot be made is left out: the game's own bytes stay.
        let bytes = match made {
            Ok(b) => b,
            Err(e) => {
                crate::go_on(&e);
                continue;
            }
        };
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (img.base + s.rva) as *mut u8, s.len) };
        n += 1;
    }
    n
}

// A call hook: `call victory_hook_common` with r11 = [original, dispatcher, n, hooks...].
// It keeps the four argument registers, calls the original, then the dispatcher
// (returned, rcx, rdx, r8, r9, info), and returns what the original returned. It has unwind
// information, so exceptions pass it.
std::arch::global_asm!(
    ".globl victory_hook_common",
    ".p2align 4",
    ".seh_proc victory_hook_common",
    "victory_hook_common:",
    "push rcx", ".seh_pushreg rcx", "push rdx", ".seh_pushreg rdx",
    "push r8", ".seh_pushreg r8", "push r9", ".seh_pushreg r9",
    "push r11", ".seh_pushreg r11",
    "sub rsp, 0x40", ".seh_stackalloc 0x40",
    ".seh_endprologue",
    "call qword ptr [r11]",
    "mov [rsp+0x30], rax",
    "mov r11, [rsp+0x40]",
    "mov [rsp+0x28], r11",
    "mov rcx, rax",
    "mov rdx, [rsp+0x60]",
    "mov r8, [rsp+0x58]",
    "mov r9, [rsp+0x50]",
    "mov rax, [rsp+0x48]",
    "mov [rsp+0x20], rax",
    "call qword ptr [r11+8]",
    "mov rax, [rsp+0x30]",
    "add rsp, 0x68",
    "ret",
    ".seh_endproc",
);

/// The registers an inline call can pass, in the order victory_inline_common saves them
/// (lowest address first); rsp is the site's own.
const SAVED: [&str; 17] = ["r15", "r14", "r13", "r12", "r10", "r9", "r8", "rdi", "rsi", "rbp", "rbx", "rdx", "rcx", "rax", "flags", "r11", "rsp"];

// An inline call: the site's `call` lands in a stub that pushed r11 and set r11 = [export,
// n, register indices...]. Every general register and the flags are pushed, the whole
// extended state (x87, SSE, AVX) is saved with xsave, the export is called through
// inline_dispatch, and everything is put back.
std::arch::global_asm!(
    ".globl victory_inline_common",
    ".p2align 4",
    "victory_inline_common:",
    "pushfq",
    "push rax", "push rcx", "push rdx", "push rbx", "push rbp", "push rsi", "push rdi",
    "push r8", "push r9", "push r10", "push r12", "push r13", "push r14", "push r15",
    "mov rbp, rsp",
    "and rsp, -64",
    "sub rsp, 0x1000",
    // xsave writes only the first word of the area's 64-byte header and xrstor refuses a
    // header with anything else in it, so the header starts zeroed.
    "xor eax, eax",
    "mov [rsp+0x200], rax", "mov [rsp+0x208], rax", "mov [rsp+0x210], rax", "mov [rsp+0x218], rax",
    "mov [rsp+0x220], rax", "mov [rsp+0x228], rax", "mov [rsp+0x230], rax", "mov [rsp+0x238], rax",
    "mov eax, -1", "mov edx, -1",
    "xsave64 [rsp]",
    "mov rcx, r11",
    "mov rdx, rbp",
    "sub rsp, 0x20",
    "call {d}",
    "add rsp, 0x20",
    "mov eax, -1", "mov edx, -1",
    "xrstor64 [rsp]",
    "mov rsp, rbp",
    "pop r15", "pop r14", "pop r13", "pop r12", "pop r10", "pop r9", "pop r8",
    "pop rdi", "pop rsi", "pop rbp", "pop rbx", "pop rdx", "pop rcx", "pop rax",
    "popfq",
    "pop r11",
    "ret",
    d = sym inline_dispatch,
);
extern "C" {
    fn victory_hook_common();
    fn victory_inline_common();
}

/// After a hooked call: each hook in order, as fn(returned, rcx, rdx, r8, r9).
extern "system" fn hooks_after(ret: usize, a: usize, b: usize, c: usize, d: usize, info: *const usize) {
    type Hook = unsafe extern "system" fn(usize, usize, usize, usize, usize);
    unsafe {
        let n = *info.add(2);
        for i in 0..n {
            std::mem::transmute::<usize, Hook>(*info.add(3 + i))(ret, a, b, c, d);
        }
    }
}

/// An inline call: the site's registers by index from where victory_inline_common saved them.
extern "C" fn inline_dispatch(info: *const usize, saved: *const usize) {
    type Call = unsafe extern "system" fn(usize, usize, usize, usize);
    unsafe {
        let n = *info.add(1);
        let mut args = [0usize; 4];
        for (i, a) in args.iter_mut().enumerate().take(n) {
            let r = *info.add(2 + i);
            // Slot 16 is the site's rsp: above the 15 pushes, r11 and the return address.
            *a = if r == 16 { saved as usize + 17 * 8 } else { *saved.add(r) };
        }
        std::mem::transmute::<usize, Call>(*info)(args[0], args[1], args[2], args[3]);
    }
}

/// A stub within reach of a rel32 call from the image.
fn near_stub(img: &Image, code: &[u8]) -> usize {
    static NEAR: Mutex<(usize, usize)> = Mutex::new((0, 0));
    let mut page = NEAR.lock().unwrap_or_else(|e| e.into_inner());
    let len = (code.len() + 15) & !15;
    if page.0 == 0 || page.1 + len > 0x10000 {
        let mut at = (img.base + img.size + 0xffff) & !0xffff;
        let p = loop {
            let p = unsafe { VirtualAlloc(at, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) };
            if p != 0 || at > img.base + 0x7000_0000 {
                break p;
            }
            at += 0x10000;
        };
        if p == 0 {
            // No room within a call's reach: the sites that need a stub are left out (call_to).
            crate::go_on("host: no memory near the exe for patch stubs");
            return 0;
        }
        *page = (p, 0);
    }
    let at = page.0 + page.1;
    page.1 += len;
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    at
}

/// An export of the game's exe (by name or "#ordinal"), once it is mapped.
pub(crate) fn exe_export(name: &str) -> Option<usize> {
    let base = EXE_BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    Image::at(base).export(name)?.ok()
}

// ---------------------------------------------------------------------------------------
// The start.

pub(crate) fn run(tables: &[Exports]) -> ! {
    unsafe { std::ptr::read_volatile(&THREAD_NOTICE) };
    let census = std::env::var("VICTORY_CENSUS").as_deref() == Ok("1");
    let dry = std::env::var("VICTORY_DRY").as_deref() == Ok("1");
    CENSUS.store(census, Ordering::Relaxed);
    FILES.store(std::env::var("VICTORY_FILES").as_deref() == Ok("1"), Ordering::Relaxed);
    let exe = paths::exe();
    // The exe's range is reserved before anything else of size is allocated.
    let mut img = map_file(&exe).unwrap_or_else(|e| crate::stop_now(&format!("host: map: {e}")));
    let sites = check_sites(&img, read_sites());
    let relocs = img.relocate().unwrap_or_else(|e| crate::stop_now(&format!("host: exe: {e}")));
    img.preferred = img.base;
    // Before any thread of ours is made: the swap of TLS slots covers only threads alive now.
    let exe_tls = take_slot_zero(&img).unwrap_or_else(|e| crate::stop_now(&format!("host: exe: {e}")));
    crate::crash::install();
    crate::install_console_ctrl_handler();
    crate::timer::start();
    crate::meter::start();
    log!("host: {}: mapped at {:#x} (preferred {:#x}), {} patch sites checked", exe.display(), img.base, img.preferred, sites.len());

    let mut ours = HashMap::new();
    for t in tables {
        for e in t.iter() {
            ours.insert((norm(e.dll), e.name.to_string()), e.addr as usize);
        }
    }
    log!("host: {} console-only imports answered by our crates{}", ours.len(), if census { "; census on" } else { "" });
    *host() = Some(Host {
        census, ours, mods: Vec::new(), pending: Vec::new(), tail: None, windows: HashMap::new(),
        pseudo: HashMap::new(), made: HashMap::new(),
    });
    let name = norm(&exe.to_string_lossy());
    let exe_mod = {
        let mut g = host();
        let h = g.as_mut().unwrap();
        // `load` relocates again only if it must; the exe is relocated here so the sites are
        // patched over final bytes, then protected inside `load`.
        let applied = apply_sites(h, &img, &sites);
        log!("host: {applied} patch sites applied{}", if relocs > 0 { format!("; exe relocated, {relocs} fixups") } else { String::new() });
        h.load(&name, &exe, img, Some(exe_tls)).unwrap_or_else(|e| crate::stop_now(&format!("host: {name}: {e}")))
    };
    EXE_BASE.store(exe_mod.img.base, Ordering::Release);
    crate::listen::arm_file(exe_mod.img.base, exe_mod.img.size);
    crate::listen::arm_probes(exe_mod.img.base, exe_mod.img.size);
    if dry {
        log!("host: dry run: everything mapped and bound, no game code run");
        crate::stop_counts();
        std::process::exit(0);
    }
    let _ = std::env::set_current_dir(exe.parent().unwrap_or(Path::new(".")));
    EXE_BASE.store(exe_mod.img.base, Ordering::Relaxed);
    crate::loadwatch::start(exe_mod.img.base);
    let stack = exe_mod.img.stack_reserve().max(1 << 20);
    let t = unsafe { CreateThread(0, stack, entry_thread, exe_mod as *const Module as *mut c_void, 0x10000, std::ptr::null_mut()) };
    if t == 0 {
        crate::stop_now("host: cannot create the entry thread");
    }
    unsafe { WaitForSingleObject(t, u32::MAX) };
    let mut code = 0;
    unsafe { GetExitCodeThread(t, &mut code) };
    log!("host: the game's entry returned {code}");
    crate::exit(code)
}

static EXE_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Where the game's exe is mapped (0 before it is).
pub fn exe_base() -> usize {
    EXE_BASE.load(Ordering::Acquire)
}

unsafe extern "system" fn entry_thread(arg: *mut c_void) -> u32 {
    let exe = &*(arg as *const Module);
    LIVE.store(true, Ordering::Release);
    start_pending();
    log!("host: calling the game's entry");
    crate::meter::boot("the game's entry called");
    for &cb in &exe.tls_callbacks {
        std::mem::transmute::<usize, Notice>(cb)(exe.img.base, 1, 0);
    }
    host().as_mut().unwrap().go_live(exe);
    let entry: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(exe.img.base + exe.img.entry_rva() as usize);
    entry(0)
}

// ---------------------------------------------------------------------------------------
// Answers to Windows functions that Windows cannot give for images it did not load.

const OVERRIDES: &[(&str, fn() -> usize)] = &[
    ("Sleep", || crate::timer::sleep as *const () as usize),
    // The wait watcher (waits.rs): the game's waits held in their thread's slot, its objects named.
    ("WaitForSingleObject", || crate::waits::wait_one as *const () as usize),
    ("WaitForSingleObjectEx", || crate::waits::wait_one_ex as *const () as usize),
    ("WaitForMultipleObjects", || crate::waits::wait_many as *const () as usize),
    ("CreateEventW", || crate::waits::create_event_w as *const () as usize),
    ("CreateEventA", || crate::waits::create_event_a as *const () as usize),
    ("CreateSemaphoreW", || crate::waits::create_semaphore_w as *const () as usize),
    ("CreateSemaphoreExW", || crate::waits::create_semaphore_ex_w as *const () as usize),
    ("CreateMutexA", || crate::waits::create_mutex_a as *const () as usize),
    ("VirtualFree", || virtual_free as *const () as usize),
    ("LoadLibraryExW", || load_library_ex_w as *const () as usize),
    ("LoadLibraryExA", || load_library_ex_a as *const () as usize),
    ("LoadLibraryW", || load_library_w as *const () as usize),
    ("LoadLibraryA", || load_library_a as *const () as usize),
    ("GetModuleHandleW", || get_module_handle_w as *const () as usize),
    ("GetModuleHandleA", || get_module_handle_a as *const () as usize),
    ("GetModuleFileNameW", || get_module_file_name_w as *const () as usize),
    ("GetModuleFileNameA", || get_module_file_name_a as *const () as usize),
    ("GetCommandLineA", || get_command_line_a as *const () as usize),
    ("GetCommandLineW", || get_command_line_w as *const () as usize),
    ("__p___argv", || p_argv as *const () as usize),
    ("__p___argc", || p_argc as *const () as usize),
    ("FreeLibrary", || free_library as *const () as usize),
    ("GetProcAddress", || get_proc_address as *const () as usize),
    ("RegOpenKeyW", || reg_open_key_w as *const () as usize),
    ("RegQueryValueExW", || reg_query_value_ex_w as *const () as usize),
    ("RegCloseKey", || reg_close_key as *const () as usize),
    ("_CxxThrowException", || cxx_throw as *const () as usize),
    ("DisableThreadLibraryCalls", || disable_thread_library_calls as *const () as usize),
    ("SetUnhandledExceptionFilter", || crate::crash::set_unhandled_exception_filter as *const () as usize),
];

/// `module+offset` for an address inside an image we mapped. Never waits: a crash may come
/// while the binder holds its lock.
/// The base of a mapped module by its file name (any case).
pub(crate) fn module_base(name: &str) -> Option<usize> {
    let n = name.to_ascii_lowercase();
    let g = HOST.try_lock().ok()?;
    g.as_ref()?.mods.iter().find(|m| m.name == n).map(|m| m.img.base)
}

pub(crate) fn mapped_place(a: usize) -> Option<String> {
    let find = |m: &Module| (a >= m.img.base && a < m.img.base + m.img.size).then(|| format!("{}+{:#x}", m.name, a - m.img.base));
    match HOST.try_lock() {
        Ok(g) => g.as_ref()?.mods.iter().find_map(|m| find(m)),
        Err(_) => live().find_map(find),
    }
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn DisableThreadLibraryCalls(m: usize) -> i32;
}
unsafe extern "system" fn disable_thread_library_calls(m: usize) -> i32 {
    match host().as_ref().and_then(|h| h.module(m)) {
        Some(md) => {
            md.no_thread_calls.store(true, Ordering::Relaxed);
            1
        }
        None => DisableThreadLibraryCalls(m),
    }
}

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system-unwind" {
    fn RaiseException(code: u32, flags: u32, n: u32, args: *const usize);
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn RtlPcToFileHeader(pc: usize, base: *mut usize) -> usize;
}

/// A C++ throw: the same exception record the runtime raises, but naming the image the
/// throw's type information lives in. Windows' own lookup knows only images it loaded, and
/// with no image base no catch can match (measured with the test exe).
unsafe extern "system-unwind" fn cxx_throw(object: usize, info: usize) {
    let mut base = 0;
    if info != 0 {
        base = host().as_ref().and_then(|h| h.mods.iter().find(|m| info >= m.img.base && info < m.img.base + m.img.size).map(|m| m.img.base)).unwrap_or(0);
        if base == 0 {
            RtlPcToFileHeader(info, &mut base);
        }
    }
    // Magic of the 2005 throw format, or of a pure-managed throw (attribute bit 8).
    let magic = if info != 0 && rd::<u32>(info) & 8 != 0 { 0x0199_4000 } else { 0x1993_0520 };
    RaiseException(0xe06d_7363, 1, 4, [magic, object, info, base].as_ptr());
}

fn wide(p: *const u16) -> String {
    let n = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) })
}
fn narrow(p: *const u8) -> String {
    String::from_utf8_lossy(cstr(p as usize)).into_owned()
}

/// A load the game asks for at run time: ours, mapped by us, or Windows' (None).
fn load_runtime(name: &str, flags: u32) -> Option<usize> {
    if flags & 0x62 != 0 {
        return None; // as data or as an image resource: Windows' own business
    }
    let dll = norm(name);
    let r = {
        let mut g = host();
        let h = g.as_mut()?;
        if h.is_console(&dll) {
            Some(h.pseudo(&dll))
        } else if let Some(m) = h.mods.iter().find(|m| m.name == dll) {
            Some(m.img.base)
        } else if let Some(path) = Host::is_game_dll(&dll) {
            match h.map_dll(&dll, &path) {
                Ok(m) => Some(m.img.base),
                Err(e) => {
                    crate::go_on(&format!("host: map {dll}: {e}"));
                    None // not loaded: what LoadLibrary answers
                }
            }
        } else {
            None
        }
    };
    if CENSUS.load(Ordering::Relaxed) {
        log!("census load {name} -> {}", if r.is_some() { "ours" } else { "windows" });
    }
    start_pending();
    r
}

unsafe extern "system" fn load_library_ex_w(name: *const u16, file: isize, flags: u32) -> usize {
    if name.is_null() {
        return LoadLibraryExW(name, file, flags);
    }
    load_runtime(&wide(name), flags).unwrap_or_else(|| LoadLibraryExW(name, file, flags))
}
unsafe extern "system" fn load_library_ex_a(name: *const u8, file: isize, flags: u32) -> usize {
    if name.is_null() {
        return LoadLibraryExA(name, file, flags);
    }
    load_runtime(&narrow(name), flags).unwrap_or_else(|| LoadLibraryExA(name, file, flags))
}
unsafe extern "system" fn load_library_w(name: *const u16) -> usize {
    load_library_ex_w(name, 0, 0)
}
unsafe extern "system" fn load_library_a(name: *const u8) -> usize {
    load_library_ex_a(name, 0, 0)
}

fn handle_of(name: &str) -> Option<usize> {
    let dll = norm(name);
    let mut g = host();
    let h = g.as_mut()?;
    if let Some(m) = h.mods.iter().find(|m| m.name == dll) {
        return Some(m.img.base);
    }
    h.is_console(&dll).then(|| h.pseudo(&dll))
}
unsafe extern "system" fn get_module_handle_w(name: *const u16) -> usize {
    if name.is_null() {
        return EXE_BASE.load(Ordering::Relaxed);
    }
    handle_of(&wide(name)).unwrap_or_else(|| GetModuleHandleW(name))
}
unsafe extern "system" fn get_module_handle_a(name: *const u8) -> usize {
    if name.is_null() {
        return EXE_BASE.load(Ordering::Relaxed);
    }
    handle_of(&narrow(name)).unwrap_or_else(|| GetModuleHandleA(name))
}

/// The file a handle of ours stands for: the game's exe for no handle, as Windows would say.
fn path_of(m: usize) -> Option<PathBuf> {
    let g = host();
    let h = g.as_ref()?;
    let m = if m == 0 { EXE_BASE.load(Ordering::Relaxed) } else { m };
    if let Some(md) = h.module(m) {
        return Some(md.path.clone());
    }
    h.pseudo.iter().find(|(_, &v)| v == m).map(|(n, _)| paths::game_dir().join(n))
}
/// GetModuleFileName's contract: copy what fits with its terminator, return the length
/// without it, or the buffer size and ERROR_INSUFFICIENT_BUFFER when cut.
fn put_name<T: Copy + Default>(src: &[T], buf: *mut T, n: u32) -> u32 {
    let n = n as usize;
    if n == 0 {
        unsafe { SetLastError(122) };
        return 0;
    }
    let k = src.len().min(n - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), buf, k);
        *buf.add(k) = T::default();
    }
    if k < src.len() {
        unsafe { SetLastError(122) };
        return n as u32;
    }
    unsafe { SetLastError(0) };
    k as u32
}
unsafe extern "system" fn get_module_file_name_w(m: usize, buf: *mut u16, n: u32) -> u32 {
    match path_of(m) {
        Some(p) => put_name(&p.to_string_lossy().encode_utf16().collect::<Vec<u16>>(), buf, n),
        None => GetModuleFileNameW(m, buf, n),
    }
}
unsafe extern "system" fn get_module_file_name_a(m: usize, buf: *mut u8, n: u32) -> u32 {
    match path_of(m) {
        Some(p) => put_name(p.to_string_lossy().as_bytes(), buf, n),
        None => GetModuleFileNameA(m, buf, n),
    }
}
/// The game's command line as the console gives it: its exe on the package drive (G:, which the
/// path mapper sends to the game folder), then this process's own arguments. Windows' answer
/// names our host executable, a PC path the game then hands back to the file layer.
struct Cmdline {
    a: std::ffi::CString,
    w: Vec<u16>,
    _args: Vec<std::ffi::CString>,
    /// argv: pointers into `_args`, then null.
    argv: Vec<usize>,
    /// What __p___argv points at: argv's address.
    argv_at: usize,
    argc: i32,
}
fn cmdline() -> &'static Cmdline {
    static C: std::sync::OnceLock<Box<Cmdline>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let exe = paths::exe().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "game_scarlett_master.exe".into());
        let mut words = vec![format!(r"G:\{exe}")];
        words.extend(std::env::args().skip(1));
        let quote = |w: &String| if w.contains(' ') { format!("\"{w}\"") } else { w.clone() };
        let line = words.iter().map(quote).collect::<Vec<_>>().join(" ");
        let args: Vec<std::ffi::CString> = words.iter().map(|w| std::ffi::CString::new(w.as_str()).unwrap_or_default()).collect();
        let mut argv: Vec<usize> = args.iter().map(|a| a.as_ptr() as usize).collect();
        argv.push(0);
        let mut c = Box::new(Cmdline { a: std::ffi::CString::new(line.as_str()).unwrap_or_default(), w: line.encode_utf16().chain([0]).collect(), argc: args.len() as i32, _args: args, argv, argv_at: 0 });
        c.argv_at = c.argv.as_ptr() as usize;
        log!("host: the game's command line is the console's form: {line}");
        c
    })
}
unsafe extern "system" fn get_command_line_a() -> *const u8 {
    cmdline().a.as_ptr() as *const u8
}
unsafe extern "system" fn get_command_line_w() -> *const u16 {
    cmdline().w.as_ptr()
}
unsafe extern "C" fn p_argv() -> *const usize {
    &cmdline().argv_at
}
unsafe extern "C" fn p_argc() -> *const i32 {
    &cmdline().argc
}

unsafe extern "system" fn free_library(m: usize) -> i32 {
    if path_of(m).is_some() { 1 } else { FreeLibrary(m) }
}

unsafe extern "system" fn get_proc_address(m: usize, name: *const u8) -> usize {
    let name_s = if (name as usize) < 0x10000 { format!("#{}", name as usize) } else { narrow(name) };
    let mut g = host();
    let Some(h) = g.as_mut() else { return GetProcAddress(m, name) };
    let (dll, a) = if let Some(md) = h.module(m) {
        let a = match md.img.export(&name_s) {
            Some(Ok(a)) => a,
            Some(Err(fwd)) => match fwd.split_once('.') {
                Some((d, n)) => h.resolve(&norm(d), n).0,
                None => 0,
            },
            None => 0,
        };
        let a = wrapped(&md.name, &name_s, a).unwrap_or(a);
        (md.name.clone(), a)
    } else if let Some((dll, _)) = h.pseudo.iter().find(|(_, &v)| v == m).map(|(d, v)| (d.clone(), *v)) {
        let a = h.resolve(&dll, &name_s).0;
        (dll, a)
    } else if let Some(&(_, f)) = OVERRIDES.iter().find(|(n, _)| *n == name_s) {
        ("windows".into(), f())
    } else {
        drop(g);
        return GetProcAddress(m, name);
    };
    let pseudo = h.pseudo.values().any(|&v| v == m);
    if a == 0 && !pseudo {
        SetLastError(127);
        return 0;
    }
    if a != 0 && !(h.census && executable(a)) {
        return a;
    }
    let key = (dll.clone(), name_s.clone());
    if let Some(&t) = h.made.get(&key) {
        return t;
    }
    if a == 0 {
        log!("host: GetProcAddress {dll}!{name_s}: UNWRITTEN");
    }
    let t = h.thunk(&dll, &name_s, a, 0);
    h.made.insert(key, t);
    t
}

// Files. The console mounts the game's package read-only at G:; here that is the game's
// folder. Every path the game hands the Win32 file functions is translated at the call, and
// a write to G: is refused as the console refuses it (the owner's dump is never changed).
// VICTORY_FILES=1 also logs every path with what Windows answered.
static FILES: AtomicBool = AtomicBool::new(false);
static G_PATHS: crate::Counter = crate::Counter::new("host: G: paths translated to the game folder");
static G_WRITES: crate::Counter = crate::Counter::new("host: writes to G: refused (read-only, as on the console)");
static T_PATHS: crate::Counter = crate::Counter::new("host: T: paths translated to the temporary folder");
static UNMAPPED: crate::Counter = crate::Counter::new("host: paths on a drive not mapped to a PC folder (gathering run: answered not found)");
const FILE_OVERRIDES: &[(&str, fn() -> usize)] = &[
    ("CreateFileW", || create_file_w as *const () as usize),
    ("ReadFile", || read_file as *const () as usize),
    ("SetFilePointerEx", || set_file_pointer_ex as *const () as usize),
    ("GetFileSizeEx", || get_file_size_ex as *const () as usize),
    ("CloseHandle", || close_handle as *const () as usize),
    ("GetFileAttributesW", || get_file_attributes_w as *const () as usize),
    ("GetFileAttributesExW", || get_file_attributes_ex_w as *const () as usize),
    ("GetFileAttributesA", || get_file_attributes_a as *const () as usize),
    ("FindFirstFileW", || find_first_file_w as *const () as usize),
    ("GetDiskFreeSpaceExW", || get_disk_free_space_ex_w as *const () as usize),
    ("CreateDirectoryW", || create_directory_w as *const () as usize),
    ("DeleteFileW", || delete_file_w as *const () as usize),
    ("RemoveDirectoryW", || remove_directory_w as *const () as usize),
    ("SetFileAttributesW", || set_file_attributes_w as *const () as usize),
    ("MoveFileExW", || move_file_ex_w as *const () as usize),
    ("_wstat64", || wstat64 as *const () as usize),
];
#[link(name = "ucrtbase", kind = "raw-dylib")]
extern "C" {
    fn _wstat64(p: *const u16, st: *mut c_void) -> i32;
}
static STATS: crate::Counter = crate::Counter::new("host: _wstat64 calls (the path translated like the Win32 file calls)");
// The C runtime's stat, which the game calls with console paths (G:) before it starts its saves:
// passed to Windows untranslated it never finds the file.
unsafe extern "C" fn wstat64(p: *const u16, st: *mut c_void) -> i32 {
    let (pc, _) = pc_path(p);
    let r = _wstat64(arg(p, &pc), st);
    if STATS.hit() <= 8 {
        log!("host: _wstat64 {} -> {} (asked as {})", String::from_utf16_lossy(&pc[..pc.len().saturating_sub(1)]), if r == 0 { "found" } else { "not found" }, if p.is_null() { String::new() } else { wide(p) });
    }
    file_log("_wstat64", &pc, r == 0);
    r
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn CreateFileW(p: *const u16, access: u32, share: u32, sa: usize, disp: u32, flags: u32, tmpl: isize) -> isize;
    fn ReadFile(h: isize, buf: *mut u8, n: u32, read: *mut u32, ov: *mut [u32; 8]) -> i32;
    fn SetFilePointerEx(h: isize, to: i64, at: *mut i64, how: u32) -> i32;
    fn GetFileSizeEx(h: isize, size: *mut i64) -> i32;
    fn GetFileAttributesW(p: *const u16) -> u32;
    fn GetFileAttributesExW(p: *const u16, level: u32, info: *mut c_void) -> i32;
    fn FindFirstFileW(p: *const u16, data: *mut c_void) -> isize;
    fn GetDiskFreeSpaceExW(p: *const u16, a: *mut u64, b: *mut u64, c: *mut u64) -> i32;
    fn CreateDirectoryW(p: *const u16, sa: usize) -> i32;
    fn DeleteFileW(p: *const u16) -> i32;
    fn RemoveDirectoryW(p: *const u16) -> i32;
    fn SetFileAttributesW(p: *const u16, a: u32) -> i32;
    fn MoveFileExW(a: *const u16, b: *const u16, f: u32) -> i32;
}

/// Whether `s` lies in a PC folder of ours (we hand those out: storage, the game folder).
fn ours(s: &str) -> bool {
    static ROOTS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let roots = ROOTS.get_or_init(|| {
        [paths::game_dir(), paths::storage_dir(), paths::cache_dir(), paths::logs_dir(), std::env::temp_dir().join("victory-t")]
            .iter()
            .map(|p| p.to_string_lossy().replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase())
            .collect()
    });
    let s = s.to_ascii_lowercase().replace('/', "\\");
    roots.iter().any(|r| s.strip_prefix(r.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('\\')))
}

/// A path as this PC names it: G:\x becomes <game folder>\x, T:\x a temporary folder; a PC
/// path of ours passes; any other drive stops. Returns (path, on G:).
fn pc_path(p: *const u16) -> (Vec<u16>, bool) {
    if p.is_null() {
        return (vec![0], false);
    }
    let s = wide(p);
    let b = s.as_bytes();
    let drive = b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() && (b.len() == 2 || b[2] == b'\\' || b[2] == b'/');
    if drive && b[0].eq_ignore_ascii_case(&b'G') {
        if G_PATHS.hit() == 1 {
            log!("host: G: (the console's package drive) is the game folder {}", paths::game_dir().display());
        }
        let mut pc = paths::game_dir().into_os_string().to_string_lossy().into_owned();
        pc.push_str(&s[2..]);
        return (pc.encode_utf16().chain([0]).collect(), true);
    }
    if drive && b[0].eq_ignore_ascii_case(&b'T') {
        // The console's temporary drive: a folder of ours.
        let t = std::env::temp_dir().join("victory-t");
        if T_PATHS.hit() == 1 {
            let _ = std::fs::create_dir_all(&t);
            log!("host: T: (the console's temporary drive) is {}", t.display());
        }
        let mut pc = t.into_os_string().to_string_lossy().into_owned();
        pc.push_str(&s[2..]);
        return (pc.encode_utf16().chain([0]).collect(), false);
    }
    if drive && !ours(&s) {
        // Any other drive is one the console names and we have not mapped, or a PC path we
        // never handed out: passing it on could read or write a real drive of the owner's.
        if crate::listen::gather() != crate::listen::Gather::Stop || !crate::strict() {
            // A gathering run goes on: counted, the first one logged with its callers, and the
            // path sent under a folder of ours that does not exist, so it is not found (and
            // nothing is created: its parent is missing).
            if UNMAPPED.hit() == 1 {
                log!("host: a path on an unmapped drive (first; the gathering run goes on, counted): {s}, from {}", crate::crash::callers(6));
            }
            let mut pc = std::env::temp_dir().join("victory-t").join("unmapped-drive").into_os_string().to_string_lossy().into_owned();
            pc.push('\\');
            pc.push(b[0] as char);
            pc.push_str(&s[2..]);
            return (pc.encode_utf16().chain([0]).collect(), false);
        }
        log!("host: a path on an unmapped drive: {s}, from {}", crate::crash::callers(6));
        crate::stop!("host: a file path on a drive not mapped to a PC folder (named just above)");
    }
    (s.encode_utf16().chain([0]).collect(), false)
}
fn file_log(f: &str, p: &[u16], ok: bool) {
    if FILES.load(Ordering::Relaxed) {
        let err = unsafe { GetLastError() };
        let path = String::from_utf16_lossy(&p[..p.len().saturating_sub(1)]);
        if ok {
            log!("file: {f} {path}")
        } else {
            log!("file: {f} {path}: error {err}")
        }
        unsafe { SetLastError(err) };
    }
}
fn refuse_write(f: &str, p: &[u16]) -> bool {
    G_WRITES.hit();
    file_log(&format!("{f} refused on G:"), p, false);
    unsafe { SetLastError(5) }; // ERROR_ACCESS_DENIED
    true
}
fn arg(p: *const u16, pc: &[u16]) -> *const u16 {
    if p.is_null() { p } else { pc.as_ptr() }
}
unsafe extern "system" fn create_file_w(p: *const u16, access: u32, share: u32, sa: usize, disp: u32, flags: u32, tmpl: isize) -> isize {
    let (pc, g) = pc_path(p);
    // A write, or anything but opening what exists, on the read-only drive.
    if g && (access & 0x4001_0116 != 0 || disp != 3) && refuse_write("CreateFileW", &pc) {
        return -1;
    }
    let h = CreateFileW(arg(p, &pc), access, share, sa, disp, flags, tmpl);
    file_log(&format!("CreateFileW(access {access:#x}, disposition {disp})"), &pc, h != -1);
    let err = GetLastError();
    let path = String::from_utf16_lossy(&pc[..pc.len().saturating_sub(1)]);
    crate::archlog::first_open("CreateFileW", &path, h != -1, err);
    crate::archlog::open(&format!("file (CreateFileW flags {flags:#x})"), &path, h as usize, h != -1, err);
    SetLastError(err);
    h
}

// The game's Windows file reads (VICTORY_ARCHIVE_LOG: archives' reads logged; otherwise passed
// straight on). An overlapped read names its offset in the OVERLAPPED; a plain one reads at the
// file's position.
unsafe extern "system" fn read_file(h: isize, buf: *mut u8, n: u32, read: *mut u32, ov: *mut [u32; 8]) -> i32 {
    if crate::archlog::name(h as usize).is_none() {
        return ReadFile(h, buf, n, read, ov);
    }
    let off = if ov.is_null() {
        let mut at = 0i64;
        (SetFilePointerEx(h, 0, &mut at, 1) != 0).then_some(at as u64)
    } else {
        Some((*ov)[4] as u64 | ((*ov)[5] as u64) << 32)
    };
    let k = crate::archlog::read("file", h as usize, off, n as u64, buf as usize, GetCurrentThreadId());
    let r = ReadFile(h, buf, n, read, ov);
    let err = GetLastError();
    let got = if read.is_null() { 0 } else { *read } as u64;
    if r != 0 {
        let head = (got > 0).then(|| std::slice::from_raw_parts(buf, got.min(4) as usize));
        crate::archlog::done(k, got, if got < n as u64 { "returned TRUE, short" } else { "returned TRUE" }, head);
    } else if err == 997 {
        crate::archlog::done(k, 0, "pending (ERROR_IO_PENDING: the OVERLAPPED's event signals it)", None);
    } else {
        crate::archlog::done(k, got, &format!("returned FALSE, error {err}"), None);
    }
    SetLastError(err);
    r
}
unsafe extern "system" fn set_file_pointer_ex(h: isize, to: i64, at: *mut i64, how: u32) -> i32 {
    let r = SetFilePointerEx(h, to, at, how);
    if crate::archlog::name(h as usize).is_some() {
        let err = GetLastError();
        let now = if at.is_null() { "?".to_string() } else { format!("{:#x}", *at) };
        crate::archlog::note("file", h as usize, &format!("seek {to:#x} from {} -> {now} ({})", ["start", "current", "end"].get(how as usize).unwrap_or(&"?"), if r != 0 { "ok" } else { "failed" }));
        SetLastError(err);
    }
    r
}
unsafe extern "system" fn get_file_size_ex(h: isize, size: *mut i64) -> i32 {
    let r = GetFileSizeEx(h, size);
    if crate::archlog::name(h as usize).is_some() {
        let err = GetLastError();
        crate::archlog::note("file", h as usize, &format!("size {}", if r != 0 && !size.is_null() { format!("{:#x}", *size) } else { "failed".into() }));
        SetLastError(err);
    }
    r
}
unsafe extern "system" fn close_handle(h: isize) -> i32 {
    crate::archlog::close(h as usize);
    CloseHandle(h)
}

/// Told of every VirtualFree the game (or its DLLs) makes, before Windows frees the range: mem
/// forgets what it noted there, since the address can be another allocation's at once
/// (mem::freed sets it).
pub static FREE_HOOK: std::sync::OnceLock<fn(usize, usize, u32)> = std::sync::OnceLock::new();
unsafe extern "system" fn virtual_free(addr: usize, size: usize, kind: u32) -> i32 {
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32;
    }
    if let Some(f) = FREE_HOOK.get() {
        f(addr, size, kind);
    }
    let r = VirtualFree(addr, size, kind);
    // A free Windows refuses is counted and named, never silent: the game's memory stays where
    // the game thinks it gave it back (one known way: a Direct3D 12 heap opened over the range
    // still stands). The game sees Windows' own answer and last error.
    if r == 0 {
        #[link(name = "kernel32", kind = "raw-dylib")]
        extern "system" {
            fn GetLastError() -> u32;
            fn SetLastError(e: u32);
        }
        let e = GetLastError();
        static REFUSED: crate::Counter = crate::Counter::new("host: the game's VirtualFree refused by Windows (the range stays as it was; the first 8 logged with the error)");
        if REFUSED.hit() <= 8 {
            crate::log!("host: VirtualFree({addr:#x}, {size:#x}, {kind:#x}) refused by Windows: error {e}");
        }
        SetLastError(e);
    }
    r
}
unsafe extern "system" fn get_file_attributes_w(p: *const u16) -> u32 {
    let (pc, _) = pc_path(p);
    let a = GetFileAttributesW(arg(p, &pc));
    file_log("GetFileAttributesW", &pc, a != u32::MAX);
    a
}
unsafe extern "system" fn get_file_attributes_a(p: *const u8) -> u32 {
    if p.is_null() {
        return get_file_attributes_w(std::ptr::null());
    }
    let w: Vec<u16> = narrow(p).encode_utf16().chain([0]).collect();
    get_file_attributes_w(w.as_ptr())
}
unsafe extern "system" fn get_file_attributes_ex_w(p: *const u16, level: u32, info: *mut c_void) -> i32 {
    let (pc, _) = pc_path(p);
    let r = GetFileAttributesExW(arg(p, &pc), level, info);
    file_log("GetFileAttributesExW", &pc, r != 0);
    r
}
unsafe extern "system" fn find_first_file_w(p: *const u16, data: *mut c_void) -> isize {
    let (pc, _) = pc_path(p);
    let h = FindFirstFileW(arg(p, &pc), data);
    file_log("FindFirstFileW", &pc, h != -1);
    h
}
unsafe extern "system" fn get_disk_free_space_ex_w(p: *const u16, a: *mut u64, b: *mut u64, c: *mut u64) -> i32 {
    let (pc, _) = pc_path(p);
    let r = GetDiskFreeSpaceExW(arg(p, &pc), a, b, c);
    file_log("GetDiskFreeSpaceExW", &pc, r != 0);
    r
}
unsafe extern "system" fn create_directory_w(p: *const u16, sa: usize) -> i32 {
    let (pc, g) = pc_path(p);
    if g && refuse_write("CreateDirectoryW", &pc) {
        return 0;
    }
    let r = CreateDirectoryW(arg(p, &pc), sa);
    file_log("CreateDirectoryW", &pc, r != 0);
    r
}
unsafe extern "system" fn delete_file_w(p: *const u16) -> i32 {
    let (pc, g) = pc_path(p);
    if g && refuse_write("DeleteFileW", &pc) {
        return 0;
    }
    let r = DeleteFileW(arg(p, &pc));
    file_log("DeleteFileW", &pc, r != 0);
    r
}
unsafe extern "system" fn remove_directory_w(p: *const u16) -> i32 {
    let (pc, g) = pc_path(p);
    if g && refuse_write("RemoveDirectoryW", &pc) {
        return 0;
    }
    let r = RemoveDirectoryW(arg(p, &pc));
    file_log("RemoveDirectoryW", &pc, r != 0);
    r
}
unsafe extern "system" fn set_file_attributes_w(p: *const u16, a: u32) -> i32 {
    let (pc, g) = pc_path(p);
    if g && refuse_write("SetFileAttributesW", &pc) {
        return 0;
    }
    let r = SetFileAttributesW(arg(p, &pc), a);
    file_log("SetFileAttributesW", &pc, r != 0);
    r
}
unsafe extern "system" fn move_file_ex_w(a: *const u16, b: *const u16, f: u32) -> i32 {
    let ((pa, ga), (pb, gb)) = (pc_path(a), pc_path(b));
    if (ga || gb) && refuse_write("MoveFileExW", &pa) {
        return 0;
    }
    let r = MoveFileExW(arg(a, &pa), arg(b, &pb), f);
    file_log("MoveFileExW", &pa, r != 0);
    r
}

// The console profile: the game reads ConsoleMode under HKLM's OEM key and
// takes its profile from it. 0x64 is the Series X (XSystemDeviceType 7).
// exe: X-20..X-27 (lane X, verified; request A-01). Never passed to the real registry.
const OEM_KEY: &str = r"Software\Microsoft\Windows NT\CurrentVersion\OEM";
static PROFILE_KEY: u8 = 0;
static PROFILE_ASKED: crate::Counter = crate::Counter::new("host: console profile asked (answered Series X)");

/// 0x64, the Series X (the only profile runs are judged on). DIAGNOSTIC `VICTORY_SERIES_S=1`: 0x60,
/// the smaller console (the exe's kind 6), to see what the game asks for there.
fn console_mode() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| if std::env::var("VICTORY_SERIES_S").as_deref() == Ok("1") { 0x60 } else { 0x64 })
}

fn profile_key() -> usize {
    &PROFILE_KEY as *const u8 as usize
}
#[link(name = "advapi32", kind = "raw-dylib")]
extern "system" {
    fn RegOpenKeyW(key: usize, sub: *const u16, out: *mut usize) -> i32;
    fn RegQueryValueExW(key: usize, name: *const u16, reserved: *mut u32, kind: *mut u32, data: *mut u8, size: *mut u32) -> i32;
    fn RegCloseKey(key: usize) -> i32;
}
unsafe extern "system" fn reg_open_key_w(key: usize, sub: *const u16, out: *mut usize) -> i32 {
    if key as u32 == 0x8000_0002 && !sub.is_null() && wide(sub).trim_end_matches('\\').eq_ignore_ascii_case(OEM_KEY) {
        *out = profile_key();
        return 0;
    }
    RegOpenKeyW(key, sub, out)
}
unsafe extern "system" fn reg_query_value_ex_w(key: usize, name: *const u16, r: *mut u32, kind: *mut u32, data: *mut u8, size: *mut u32) -> i32 {
    if key != profile_key() {
        return RegQueryValueExW(key, name, r, kind, data, size);
    }
    if name.is_null() || !wide(name).eq_ignore_ascii_case("ConsoleMode") {
        crate::stub!("host: a value under the OEM key other than ConsoleMode");
        return 2;
    }
    if PROFILE_ASKED.hit() == 1 {
        log!("host: console profile asked: answered ConsoleMode {:#x} (0x64 Series X; 0x60 the smaller console, DIAGNOSTIC VICTORY_SERIES_S=1)", console_mode());
    }
    if !kind.is_null() {
        *kind = 4;
    }
    if !data.is_null() {
        if size.is_null() || *size < 4 {
            if !size.is_null() {
                *size = 4;
            }
            return 234;
        }
        wr(data as usize, console_mode());
    }
    if !size.is_null() {
        *size = 4;
    }
    0
}
unsafe extern "system" fn reg_close_key(key: usize) -> i32 {
    if key == profile_key() { 0 } else { RegCloseKey(key) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn console_drives_map_to_pc_folders_and_our_paths_pass() {
        let w = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let text = |v: Vec<u16>| String::from_utf16_lossy(&v[..v.len() - 1]);
        let (g, on_g) = super::pc_path(w(r"G:\data\a.pak").as_ptr());
        assert!(on_g && text(g).ends_with(r"\data\a.pak"));
        let (t, on_g) = super::pc_path(w(r"T:\x.tmp").as_ptr());
        assert!(!on_g && text(t) == std::env::temp_dir().join("victory-t").to_string_lossy() + r"\x.tmp");
        let ours = super::paths::storage_dir().join("local").join("f.bin");
        assert!(super::ours(&ours.to_string_lossy().to_uppercase().replace('\\', "/")));
        assert!(!super::ours(r"E:\owners\files"));
        let near = super::paths::storage_dir().to_string_lossy().into_owned() + "-other\\f";
        assert!(!super::ours(&near), "a sibling folder with the same prefix is not ours");
    }

    /// A gathering run survives a path on an unmapped drive: counted, and sent under a folder
    /// of ours whose parent does not exist (not found, nothing created).
    #[test]
    fn a_gathering_run_answers_an_unmapped_drive_not_found() {
        let _l = crate::listen::serial();
        let w = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let text = |v: Vec<u16>| String::from_utf16_lossy(&v[..v.len() - 1]);
        std::env::set_var("VICTORY_UNWRITTEN", "continue");
        let before = super::UNMAPPED.get();
        let (p, on_g) = super::pc_path(w(r"Q:\somewhere\x.exe").as_ptr());
        std::env::remove_var("VICTORY_UNWRITTEN");
        let p = text(p);
        assert!(!on_g && p.ends_with(r"\unmapped-drive\Q\somewhere\x.exe") && super::ours(&p), "{p}");
        assert_eq!(super::UNMAPPED.get(), before + 1);
        assert!(!std::path::Path::new(&p).parent().unwrap().exists());
    }

    /// VICTORY_ARCHIVE_LOG: an archive opened and read through the game's file calls is
    /// tracked by its handle (offset, bytes, first bytes), and forgotten at its close; the
    /// calls answer as Windows does.
    #[test]
    fn the_games_virtual_free_is_told_to_mem_first_then_done_by_windows() {
        #[link(name = "kernel32", kind = "raw-dylib")]
        extern "system" {
            fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
        }
        static SEEN: Mutex<Vec<(usize, usize, u32)>> = Mutex::new(Vec::new());
        let _ = FREE_HOOK.set(|a, s, k| SEEN.lock().unwrap().push((a, s, k)));
        let p = unsafe { VirtualAlloc(0, 0x10000, 0x3000, 0x04) };
        assert_ne!(p, 0);
        assert_ne!(unsafe { virtual_free(p, 0, 0x8000) }, 0, "Windows released it");
        assert!(SEEN.lock().unwrap().contains(&(p, 0, 0x8000)), "mem was told first");
        assert_eq!(unsafe { virtual_free(p, 0, 0x8000) }, 0, "a second release fails as Windows says");
    }

    #[test]
    fn archive_reads_are_logged_and_answered_as_windows_answers() {
        std::env::set_var("VICTORY_ARCHIVE_LOG", "1");
        let dir = std::env::temp_dir().join("victory-t").join("archlog-test");
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("t.rpf");
        std::fs::write(&f, b"RPF9 and the rest").unwrap();
        let w: Vec<u16> = f.to_string_lossy().encode_utf16().chain([0]).collect();
        unsafe {
            let h = super::create_file_w(w.as_ptr(), 0x8000_0000, 1, 0, 3, 0x80, 0);
            assert_ne!(h, -1);
            assert!(crate::archlog::name(h as usize).is_some_and(|p| p.contains("t.rpf")));
            let mut buf = [0u8; 8];
            let mut got = 0u32;
            assert_ne!(super::read_file(h, buf.as_mut_ptr(), 8, &mut got, std::ptr::null_mut()), 0);
            assert_eq!((got, &buf[..4]), (8, &b"RPF9"[..]));
            let mut size = 0i64;
            assert_ne!(super::get_file_size_ex(h, &mut size), 0);
            assert_eq!(size, 17);
            assert_ne!(super::close_handle(h), 0);
            assert!(crate::archlog::name(h as usize).is_none());
        }
    }

    /// The command line and argv name the game's exe on the package drive, never our host.
    #[test]
    fn the_command_line_is_the_consoles() {
        let a = unsafe { std::ffi::CStr::from_ptr(super::get_command_line_a() as *const std::ffi::c_char) }.to_string_lossy().into_owned();
        let a0 = a.split(' ').next().unwrap().to_string();
        assert!(a0.starts_with(r"G:\") && a0.ends_with(".exe"), "{a}");
        let wl = unsafe { super::get_command_line_w() };
        let n = (0..).take_while(|&k| unsafe { *wl.add(k) } != 0).count();
        assert_eq!(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(wl, n) }), a);
        let argv = unsafe { *super::p_argv() } as *const usize;
        let argc = unsafe { *super::p_argc() } as usize;
        assert!(argc >= 1 && unsafe { *argv.add(argc) } == 0);
        let v0 = unsafe { std::ffi::CStr::from_ptr(*argv as *const std::ffi::c_char) }.to_string_lossy().into_owned();
        assert_eq!(v0, a0);
        // The path mapper sends it to the game folder.
        let (g, on_g) = super::pc_path(v0.encode_utf16().chain([0]).collect::<Vec<u16>>().as_ptr());
        assert!(on_g && String::from_utf16_lossy(&g[..g.len() - 1]).ends_with(&v0[2..]));
    }

    use super::*;

    /// A wrapped export of a game DLL: the import binds to the wrapper and the real address is
    /// kept; other exports of that DLL and other DLLs are untouched. With the game's folder, a
    /// real one: Bink2Scarlett.dll's BinkDoFrameAsyncWait through the binder itself.
    #[test]
    fn a_wrapped_game_export_binds_to_the_wrapper() {
        static REAL: AtomicUsize = AtomicUsize::new(0);
        wrap_game_export("Test-Wrap.DLL", "F", 0x1234, &REAL);
        assert_eq!(wrapped("test-wrap.dll", "F", 0x5678), Some(0x1234));
        assert_eq!(REAL.load(Ordering::Acquire), 0x5678);
        assert_eq!(wrapped("test-wrap.dll", "G", 0x9), None, "another export of the DLL");
        assert_eq!(wrapped("other.dll", "F", 0x9), None, "another DLL");
        assert_eq!(wrapped("test-wrap.dll", "F", 0), None, "a missing export is not wrapped");
        let dll = "bink2scarlett.dll";
        if Host::is_game_dll(dll).is_none() {
            eprintln!("SKIPPED the binder half: no {dll} in the game folder");
            return;
        }
        static BINK: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn wrapper() {}
        wrap_game_export(dll, "BinkDoFrameAsyncWait", wrapper as *const () as usize, &BINK);
        let mut h = Host { census: false, ours: HashMap::new(), mods: Vec::new(), pending: Vec::new(), tail: None, windows: HashMap::new(), pseudo: HashMap::new(), made: HashMap::new() };
        let (a, kind) = h.resolve(dll, "BinkDoFrameAsyncWait");
        assert!(a == wrapper as *const () as usize && kind == Kind::Host, "the import lands on the wrapper");
        let real = BINK.load(Ordering::Acquire);
        let m = h.mods.iter().find(|m| m.name == dll).unwrap();
        assert_eq!(Some(Ok(real)), m.img.export("BinkDoFrameAsyncWait"), "the real address is the DLL's export");
        let (other, kind) = h.resolve(dll, "BinkNextFrame");
        assert!(kind == Kind::Game && other != 0, "another Bink export is the DLL's own, not a console stub");
    }

    #[test]
    fn names_are_normalised() {
        assert_eq!(norm(r"C:\x\XMem.DLL"), "xmem.dll");
        assert_eq!(norm("kernel32"), "kernel32.dll");
    }

    #[test]
    fn if_env_site_patches_only_when_var_is_non_empty() {
        const VAR: &str = "VICTORY_TEST_IF_ENV_PATCH_SITE";
        const SITE_RVA: usize = 0x100;
        let orig = [0x84u8, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1];
        let mut buf = vec![0u8; 0x120];
        let buf_len = buf.len() as u32;
        buf[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        buf[0x40 + 24 + 56..0x40 + 24 + 60].copy_from_slice(&buf_len.to_le_bytes());
        buf[SITE_RVA..SITE_RVA + orig.len()].copy_from_slice(&orig);
        let img = Image::at(buf.as_mut_ptr() as usize);
        let h = Host { census: false, ours: HashMap::new(), mods: Vec::new(), pending: Vec::new(), tail: None, windows: HashMap::new(), pseudo: HashMap::new(), made: HashMap::new() };
        let site = Site {
            name: "test_opt".into(),
            rva: SITE_RVA,
            len: orig.len(),
            hash: fnv(&orig),
            with: vec!["if-env".into(), VAR.into(), "89c89090909090909090".into()],
            file: "test".into(),
        };

        std::env::remove_var(VAR);
        assert_eq!(apply_sites(&h, &img, std::slice::from_ref(&site)), 0);
        assert_eq!(&buf[SITE_RVA..SITE_RVA + orig.len()], &orig, "unset env var must leave bytes untouched");

        std::env::set_var(VAR, "");
        assert_eq!(apply_sites(&h, &img, std::slice::from_ref(&site)), 0);
        assert_eq!(&buf[SITE_RVA..SITE_RVA + orig.len()], &orig, "empty env var must leave bytes untouched");

        std::env::set_var(VAR, "1");
        assert_eq!(apply_sites(&h, &img, std::slice::from_ref(&site)), 1);
        assert_eq!(&buf[SITE_RVA..SITE_RVA + orig.len()], &[0x89, 0xc8, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]);
        std::env::remove_var(VAR);
    }

    #[test]
    fn the_tls_stand_in_is_a_valid_dll_with_its_template() {
        let f = tls_dll(&[1, 2, 3], 16, 0x0050_0000);
        let dir = std::env::temp_dir().join(format!("victory-tls-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.dll");
        std::fs::write(&p, &f).unwrap();
        let w: Vec<u16> = p.to_string_lossy().encode_utf16().chain([0]).collect();
        let h = unsafe { LoadLibraryExW(w.as_ptr(), 0, 0) };
        assert_ne!(h, 0, "error {}", unsafe { GetLastError() });
        // Windows' loader gave it a slot and filled it from the template, on this thread and on
        // one made later.
        let idx: u32 = rd(h + TLS_INDEX_RVA);
        assert_ne!(idx, u32::MAX, "the loader never set the index");
        let block = move || -> [u8; 3] {
            let teb: usize;
            unsafe { std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb) };
            rd(rd::<usize>(rd::<usize>(teb + 0x58) + 8 * idx as usize))
        };
        assert_eq!(block(), [1, 2, 3]);
        assert_eq!(std::thread::spawn(block).join().unwrap(), [1, 2, 3]);
    }
}

#[cfg(test)]
mod free_tests {
    /// A free Windows refuses gives the game Windows' own answer and error (and is counted).
    #[test]
    fn a_refused_free_keeps_windows_answer_and_error() {
        #[link(name = "kernel32", kind = "raw-dylib")]
        extern "system" {
            fn GetLastError() -> u32;
            fn SetLastError(e: u32);
        }
        unsafe {
            SetLastError(0);
            // No allocation starts at this address: Windows refuses the release.
            assert_eq!(super::virtual_free(0x10000, 0, 0x8000), 0);
            assert_ne!(GetLastError(), 0, "the error Windows gave is the game's to read");
        }
    }
}
