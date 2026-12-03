//! The contract check (diag and test builds; `VICTORY_CONTRACTS=0`, every crate's switch, or `VICTORY_CONTRACT=0` off): at an engine draw,
//! dispatch or mesh dispatch, what each program's `.bind` says it reads against what gfx bound.
//! Run the first few times a pipeline meets a shape of bindings, cached after. Each failure is counted
//! by kind ("gfx: contract: ...") and logged once per pipeline, binding and kind; never a stop.
//! The first failure of each kind for a pipeline also writes the list's call trace (trace.rs).

use super::{get, Access, Bind, Entry, Form, Layout, ListState, UserKind};
use std::cell::RefCell;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering::Acquire};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) && ["VICTORY_CONTRACTS", "VICTORY_CONTRACT"].iter().all(|v| std::env::var(v).as_deref() != Ok("0")))
}

/// Not one of the kinds (no verdict row): a diagnostic that needs the live-view record.
static ENTRY_DESTROYED_DIAG: host::Counter = host::Counter::new("gfx: DIAGNOSTIC contract: a table entry the program reads whose view's resource Direct3D has destroyed (the live-view record: VICTORY_DRAW_FACTS set)");

macro_rules! kinds {
    ($($name:ident: $text:literal,)*) => {
        $(pub(crate) static $name: host::Counter = host::Counter::new(concat!("gfx: contract: ", $text));)*
        /// Every kind (the verdict table names each: host verdict.rs).
        #[cfg(test)]
        pub(crate) static ALL: &[&host::Counter] = &[$(&$name),*];
    };
}
kinds! {
    ROOT_UNBOUND: "a root view the program reads at a place nothing on the list wrote (the sink buffer: reads give 0)",
    ROOT_NO_BYTES: "a root view with no home or under 16 bytes behind it (limit 0: reads give 0)",
    ROOT_SHORT: "a root view with fewer bytes behind it than the program reads",
    ROOT_TEXTURE: "a program reading a texture through a root view (a root view is a buffer)",
    ROOT_CBV_OFF256: "a root constant buffer off the 256-byte line (not set)",
    LIMIT_NO_VIEW: "a root-view limit word (Other(272)) for a parameter with no root view",
    TABLE_UNBOUND: "a descriptor table the program reads at a place nothing on the list wrote (0 given)",
    CONSTANTS_UNSET: "a constant the program reads at a place nothing on the list wrote (0 given)",
    OTHER_KIND: "a root argument the program reads at a place another kind of argument wrote (the console reads those dwords as it)",
    VIEW_ADDRESS_ZERO: "a view-address word with no buffer view's address behind it (0 given)",
    ENTRY_OUTSIDE: "a table entry the program reads outside the view table",
    ENTRY_UNWRITTEN: "a table entry the program reads that gfx never put a view in (a stale or never-made descriptor)",
    ENTRY_AT_ZERO: "a table entry the program reads holding a view made at address 0 (no texture placed: the console's descriptor names address 0 too)",
    ENTRY_ACCESS: "a table entry of another access than the program's (SRV, UAV, constant buffer)",
    ENTRY_KIND: "a table entry of another kind than the program's (buffer or texture)",
    ENTRY_FORM: "a buffer entry of another form than the program's (raw, typed, structured, element size)",
    ENTRY_DIMENSION: "a texture entry of another dimension than the program's",
    ENTRY_SHORT: "a buffer entry with fewer bytes than the program reads",
    ENTRY_LAYOUT: "a texture entry in a layout the program's access does not allow",
    SLOTS_UNSET: "a heap-indexing program with no slot table",
    REMAINDERS_UNSET: "a program reading the remainder table (t244) with none made",
    RT_UNSET: "a tracing program with no ray-tracing registry",
    MEMORY_UNMADE: "a title-memory program with no directory",
}

pub(crate) static LAYOUT_NOT_KNOWN: host::Counter = host::Counter::new("gfx: contract: texture entries whose layout at the draw is not known (no barrier on them in their own list): not judged");
/// The short entries (`ENTRY_SHORT`) by the game's view's form: a structured view (the console
/// checks only the index: it reads the bytes after the view where ours reads 0), and a typed one
/// (the console's check for it not traced). The rest are raw or constant-buffer views.
pub(crate) static SHORT_STRUCTURED: host::Counter = host::Counter::new("gfx: contract: buffer entries with fewer bytes than the program reads whose view is structured (the console checks only the index there: it reads the bytes after the view, ours 0)");
pub(crate) static SHORT_TYPED: host::Counter = host::Counter::new("gfx: contract: buffer entries with fewer bytes than the program reads whose view is typed (the console's range check for it not traced)");
static CHECKS: host::Counter = host::Counter::new("gfx: contract: pipelines and binding sets checked");
static SEEN: Mutex<Option<crate::fxhash::FxMap<ShapeKey, u8>>> = Mutex::new(None);
/// Generation counter bumped by [`reset`] so every thread invalidates its `LOCAL_SEEN` TLS cache.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Upper bound per thread for the TLS exhausted-shape cache (shapes beyond it fall back to `SEEN`).
const LOCAL_SEEN_CAP: usize = 65_536;

struct LocalSeen {
    generation: u64,
    done: crate::fxhash::FxSet<ShapeKey>,
}

thread_local! {
    static LOCAL_SEEN: RefCell<LocalSeen> = RefCell::new(LocalSeen {
        generation: 0,
        done: crate::fxhash::FxSet::default(),
    });
}

static LOGGED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// The (pipeline, kind) pairs whose list trace was written, and how many were (at most 60 a run).
static TRACED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
const TRACES: usize = 60;

/// Full draw shape tuple: the pipeline's layout, which tables, root views and title memory the
/// title bound (not their values: the ring hands out new tables every draw), and which are read
/// through an earlier signature's place or another kind's.
/// Keyed by full tuple (never hash-only) so a hash collision can never skip a contract check.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ShapeKey {
    layout_id: u64,
    tables_set: u64,
    views_set: u64,
    has_memory: bool,
    carried_bits: u64,
    other_bits: u64,
}

fn shape(st: &ListState, layout: &Layout) -> ShapeKey {
    ShapeKey {
        layout_id: layout.id,
        tables_set: st.tables.set,
        views_set: st.views.set,
        has_memory: st.memory.is_some(),
        carried_bits: st.carried_bits(),
        other_bits: st.other_bits(),
    }
}

/// The draws of each shape checked (the owner: the first few times, never every call).
const FEW: u8 = 4;

/// Decide whether this draw's shape still needs a contract check, consulting a thread-local
/// full-tuple cache (`LOCAL_SEEN`) before taking the shared `SEEN` mutex.
fn should_check(key: ShapeKey) -> bool {
    let g_now = GENERATION.load(Acquire);
    let cached = LOCAL_SEEN.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.generation != g_now {
            local.done.clear();
            local.generation = g_now;
            return false;
        }
        local.done.contains(&key)
    });
    if cached {
        return false;
    }
    let (run, exhausted) = {
        let mut g = SEEN.lock().unwrap();
        let n = g.get_or_insert_with(crate::fxhash::FxMap::default).entry(key).or_insert(0);
        if *n >= FEW {
            (false, true)
        } else {
            *n += 1;
            (true, *n >= FEW)
        }
    };
    if exhausted {
        LOCAL_SEEN.with(|cell| {
            let mut local = cell.borrow_mut();
            if local.generation != g_now {
                local.done.clear();
                local.generation = g_now;
            }
            if GENERATION.load(Acquire) == g_now && local.done.len() < LOCAL_SEEN_CAP {
                local.done.insert(key);
            }
        });
    }
    run
}

/// Clear the global seen-shape map and invalidate every thread's `LOCAL_SEEN` cache.
#[cfg(test)]
pub(crate) fn reset() {
    let mut g = SEEN.lock().unwrap();
    if let Some(m) = g.as_mut() {
        m.clear();
    }
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

struct Ctx<'a> {
    program: u32,
    bind: &'a Bind,
    layout: usize,
    list: usize,
}

impl Ctx<'_> {
    fn fail(&self, kind: &'static host::Counter, binding: &str, expected: &str, found: &str) {
        let count = kind.hit();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.layout, kind.name, binding).hash(&mut h);
        let first = LOGGED.lock().unwrap().get_or_insert_with(HashSet::new).insert(h.finish());
        if first && count <= 64 {
            host::log!("{}: pipeline {} program {} ({}): {binding}: expected {expected}, found {found}", kind.name, self.program, self.bind.key, self.bind.stage);
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.layout, kind.name).hash(&mut h);
        let trace = {
            let mut g = TRACED.lock().unwrap();
            let t = g.get_or_insert_with(HashSet::new);
            t.len() < TRACES && t.insert(h.finish())
        };
        if trace {
            crate::trace::dump(self.list as *mut std::ffi::c_void, &format!("{}: pipeline {}: {binding}", kind.name, self.program));
        }
    }
}

/// The check at one draw (before_draw's resolved root views: title parameter, our parameter,
/// kind, title address, card address, bytes behind it).
pub(crate) fn check(st: &ListState, layout: &Layout, views: &[(u8, u32, u8, u64, u64, u32)]) {
    watch(st, layout);
    truth(st, layout);
    if !on() {
        return;
    }
    if !should_check(shape(st, layout)) {
        return;
    }
    CHECKS.hit();
    let lay = layout.id as usize;
    if layout.slots.is_some() && super::slot_table().is_none() {
        let c = Ctx { program: st.program, bind: &layout.binds[0], layout: lay, list: st.list };
        c.fail(&SLOTS_UNSET, "t255", "the slot table", "none");
    }
    if layout.remainders.is_some() && crate::views::remainders_va().is_none() {
        let c = Ctx { program: st.program, bind: &layout.binds[0], layout: lay, list: st.list };
        c.fail(&REMAINDERS_UNSET, "t244", "the remainder table", "none");
    }
    if layout.rt.is_some() && crate::memdir::rt_table() == 0 {
        let c = Ctx { program: st.program, bind: &layout.binds[0], layout: lay, list: st.list };
        c.fail(&RT_UNSET, "t249", "the ray-tracing registry", "none");
    }
    if layout.memory.is_some() && st.memory.is_none() {
        let c = Ctx { program: st.program, bind: &layout.binds[0], layout: lay, list: st.list };
        c.fail(&MEMORY_UNMADE, "title memory", "its directory", "none");
    }
    for b in &layout.binds {
        let c = Ctx { program: st.program, bind: b, layout: lay, list: st.list };
        users(&c, st, views);
        roots(&c, st, b, views);
        entries(&c, st, b);
    }
}

/// (lane I2) `VICTORY_WATCH_PROGRAM` (watch.rs): a watched program's table entries (title address
/// and bytes of each view its bind file says it reads) and root constants, kept at every use.
fn watch(st: &ListState, layout: &Layout) {
    if crate::watch::keys().is_empty() {
        return;
    }
    for b in layout.binds.iter().filter(|b| crate::watch::watched(&b.key)) {
        let entries = b
            .expects
            .iter()
            .filter_map(|e| {
                let Entry::Table(i) = e.entry else { return None };
                let game = get(&st.tables, e.param as u32)? as usize + i as usize * crate::views::RECORD;
                let f = crate::views::facts(game);
                Some(crate::watch::Seen { at: format!("table {} entry {i} ({:?} {:?} of {})", e.param, e.access, e.form, e.elem), va: crate::views::address(game), bytes: f[3] as u64 })
            })
            .collect();
        crate::watch::keep(&b.key, st.program, entries, st.consts.clone(), st.list);
    }
}

/// (lane I1, r3k) `VICTORY_SLOT_TRUTH` (views/truth.rs): each table entry a checked program's bind
/// file names, the game's record against the host slot behind it, at the call.
fn truth(st: &ListState, layout: &Layout) {
    if !crate::views::truth::on() {
        return;
    }
    crate::views::truth::call_begins(st.list as usize);
    for b in layout.binds.iter().filter(|b| crate::views::truth::watched(&b.key)) {
        for e in &b.expects {
            let Entry::Table(i) = e.entry else { continue };
            let Some(t) = get(&st.tables, e.param as u32) else { continue };
            let game = t as usize + i as usize * crate::views::RECORD;
            crate::views::truth::check(st.list as usize, &b.key, e.param, i, game, e.form == Form::Raw && e.access != Access::Cbv);
        }
    }
}

/// Whether title parameter `p` is read at a place another kind of argument wrote.
fn other(st: &ListState, p: u8) -> bool {
    p < 64 && st.other_bits() >> p & 1 != 0
}

fn users(c: &Ctx, st: &ListState, views: &[(u8, u32, u8, u64, u64, u32)]) {
    for u in &c.bind.user {
        let at = || format!("user dword {} (parameter {})", u.dword, u.param);
        match u.kind {
            // A table anywhere in the view table is right in the engine path: it reaches the
            // program as its byte offset there and each entry through the slot table
            // (table_value); the ring rule is the other path's (views.rs host_table).
            UserKind::Table | UserKind::ViewAddress { .. } => match get(&st.tables, u.param as u32) {
                None => c.fail(&TABLE_UNBOUND, &at(), "a descriptor table", "none bound"),
                Some(h) => {
                    if other(st, u.param) {
                        c.fail(&OTHER_KIND, &at(), "a table at its place", &format!("{h:#x} made of another argument's dwords"));
                    }
                    if matches!(u.kind, UserKind::ViewAddress { high: false }) && crate::views::address(h as usize + u.in_param as usize * 4) == 0 {
                        let a = h as usize + u.in_param as usize * 4;
                        c.fail(&VIEW_ADDRESS_ZERO, &at(), "a buffer view's address", &format!("none at {a:#x} (gfx wrote a view there: {:?}; made over {:#x}, view dimension {:?})", crate::views::written(a), crate::views::owner(a), crate::views::dim(a)));
                    }
                }
            },
            UserKind::Constants => {
                if st.consts.get(u.param as usize).is_none_or(|v| v.len() <= u.in_param as usize) {
                    c.fail(&CONSTANTS_UNSET, &at(), &format!("constant {}", u.in_param), "not set");
                } else if other(st, u.param) {
                    c.fail(&OTHER_KIND, &at(), &format!("constant {} at its place", u.in_param), "another argument's dwords");
                }
            }
            UserKind::RootLimit => {
                if !views.iter().any(|v| v.0 == u.param) {
                    c.fail(&LIMIT_NO_VIEW, &at(), "a root view at that parameter", "none declared");
                }
            }
            _ => {}
        }
    }
}

fn roots(c: &Ctx, st: &ListState, b: &Bind, views: &[(u8, u32, u8, u64, u64, u32)]) {
    let mine = |kind: u8, i: u8| match kind {
        0 => b.root_cbv.contains(&i),
        1 => b.root_srv.contains(&i),
        _ => b.root_uav.contains(&i),
    };
    for &(gp, _, kind, addr, gpu, limit) in views.iter().filter(|v| mine(v.2, v.0)) {
        let at = format!("root {} {gp}", ["CBV", "SRV", "UAV"][kind as usize]);
        if addr == 0 {
            c.fail(&ROOT_UNBOUND, &at, "a bound view", "none");
            continue;
        }
        if other(st, gp) {
            c.fail(&OTHER_KIND, &at, "a view at its place", &format!("{addr:#x} made of another argument's dwords"));
        }
        if limit == 0 {
            c.fail(&ROOT_NO_BYTES, &at, "bytes behind it", &format!("none at {addr:#x}"));
        }
        if kind == 0 && gpu % 256 != 0 {
            c.fail(&ROOT_CBV_OFF256, &at, "a 256-byte line", &format!("card address {gpu:#x}"));
        }
        for e in b.expects.iter().filter(|e| e.param == gp && e.entry == Entry::Root) {
            if e.form == Form::Texture {
                c.fail(&ROOT_TEXTURE, &at, "a buffer", &format!("the program reads view dimension {}", e.dim));
            }
            if limit != 0 && e.reach > limit {
                c.fail(&ROOT_SHORT, &at, &format!("{} bytes", e.reach), &format!("{limit} at {addr:#x}"));
            }
        }
    }
}

fn entries(c: &Ctx, st: &ListState, b: &Bind) {
    for e in &b.expects {
        let Entry::Table(i) = e.entry else { continue };
        let Some(h) = get(&st.tables, e.param as u32) else { continue }; // counted at its user word
        let n = b.tables.iter().find(|t| t.0 == e.param).map_or(i + 1, |t| t.1);
        entry(c, (h as usize, n), i, &format!("table {} entry {i}", e.param), Some(e));
    }
    for &(param, n) in &b.tables {
        let Some(h) = get(&st.tables, param as u32) else { continue };
        // ponytail: the first 4,096 entries of a table (bindless ranges are heap-indexed).
        for i in 0..n.min(4096) {
            if b.expects.iter().any(|e| e.param == param && e.entry == Entry::Table(i)) {
                continue;
            }
            entry(c, (h as usize, n), i, &format!("table {param} entry {i}"), None);
        }
    }
}

/// Entry `i` of the table at game handle `table.0` (`table.1` entries the program reads) against
/// what the program reads there.
fn entry(c: &Ctx, table: (usize, u32), i: u32, at: &str, e: Option<&super::Expect>) {
    let game = table.0 + i as usize * crate::views::RECORD;
    match crate::views::written(game) {
        None => return c.fail(&ENTRY_OUTSIDE, at, "a slot of the view table", &format!("{game:#x}")),
        Some(false) => {
            // The game's own bytes there: words written by a path gfx does not see (a copy site
            // not patched) read non-zero; a table filled after the call is recorded reads zero or
            // an older lap's. Only while lines are still logged (64 a kind): the address check is a
            // VirtualQuery, milliseconds in the game's large heaps.
            let words: Option<[u32; 8]> = (ENTRY_UNWRITTEN.get() < 64 && crate::readable(game, 32)).then(|| unsafe { std::ptr::read_unaligned(game as *const [u32; 8]) });
            // The table's written extent and laps (logged lines only): a short run written this
            // present is a table the game laid out shorter than the program reads.
            let laps = words.map(|_| crate::views::table_laps(table.0, table.1)).unwrap_or_default();
            return c.fail(&ENTRY_UNWRITTEN, at, "a view (real or null)", &format!("nothing made at {game:#x}, the game's words there {words:x?}; {laps}"));
        }
        Some(true) => {}
    }
    // The folded ring: facts are the host slot's, so a host slot another game slot wrote since
    // holds that slot's view and facts, not this entry's (R9 fills it null after this check).
    if crate::views::holds_own(game) == Some(false) {
        return c.fail(&ENTRY_UNWRITTEN, at, "a view (real or null)", &format!("its host slot another game slot's since (the folded ring) at {game:#x}"));
    }
    // exe: X-335. A view the game made at address 0 (slots 70, 71): its texture object had no
    // placement yet (the view maker takes the address from the object, 0 before it is placed).
    // Whether a program reads one is the question; gfx's view there is null.
    if crate::views::owner(game) == crate::OWNER_AT {
        c.fail(&ENTRY_AT_ZERO, at, "a view over a resource", "a view made at address 0");
    }
    // DIAGNOSTIC (the live-view record is kept only with VICTORY_DRAW_FACTS set): the view in the
    // entry's host slot was made over a resource Direct3D has destroyed since. The card reads the
    // descriptor's address, which is no resource's any more (run rt1, ray tracing on: a page
    // fault at such an address in the cascaded-shadow mesh program's buffer loads).
    if crate::draw_facts_wanted() {
        if let Some((res, when, true)) = crate::views::get().and_then(|v| v.host_cpu(game)).and_then(|h| crate::viewcache::live::of(h.ptr)) {
            c.fail(&ENTRY_DESTROYED_DIAG, at, "a view over a live resource", &format!("a view over resource {res:#x}, made at present {when}, that Direct3D has destroyed since ({})", resource_note(game)));
        }
    }
    let Some(e) = e else { return };
    // A buffer read as raw bytes (not as a constant buffer) reads the raw twin of its slot where
    // the slot's view has one (engine.rs `raw_twins`).
    let twin = (e.form == Form::Raw && e.access != Access::Cbv).then(|| crate::views::twin_facts(game)).flatten();
    let f = twin.unwrap_or_else(|| crate::views::facts(game));
    let kind = f[0] & 0xff;
    if kind == 0 {
        return; // a null view: reads give 0, which is legal
    }
    let uav = f[0] & 0x100 != 0;
    let found_access = if kind == 3 { "a constant buffer" } else if uav { "a UAV" } else { "an SRV" };
    let want_access = match e.access {
        Access::Srv => "an SRV",
        Access::Uav => "a UAV",
        Access::Cbv => "a constant buffer",
    };
    // A constant buffer is a raw buffer view the program reads as one (port 5's twins too).
    let access_ok = match e.access {
        Access::Uav => uav,
        Access::Srv => !uav,
        Access::Cbv => !uav && kind != 2,
    };
    if !access_ok {
        // With the resource behind the view: a twin of the program's access needs a resource
        // that allows it (a UAV needs ALLOW_UNORDERED_ACCESS, flag 0x4).
        c.fail(&ENTRY_ACCESS, at, want_access, &format!("{found_access} ({})", resource_note(game)));
    }
    let texture = kind == 2;
    if texture != (e.form == Form::Texture) {
        return c.fail(&ENTRY_KIND, at, if texture { "a buffer" } else { "a texture" }, &format!("{} ({})", if texture { "a texture" } else { "a buffer" }, resource_note(game)));
    }
    if texture {
        if let Some(d) = crate::views::dim(game).filter(|&d| d != 0 && d != e.dim) {
            c.fail(&ENTRY_DIMENSION, at, &format!("view dimension {}", e.dim), &format!("{d} ({})", resource_note(game)));
        }
        layout_ok(c, game, at, e.access == Access::Uav);
        return;
    }
    let (elem, bytes, flags) = (f[1], f[3], f[6]);
    // (lane I2) Raw and structured readers read bytes (xlate's `buffer`): a title structured view
    // is raw in its own host slot (lib.rs `structured_on_host_raw`), and a typed one of the
    // program's element size is read through its raw twin.
    let form_ok = match e.form {
        Form::Raw => flags & 1 != 0 || kind == 3 || flags & 2 != 0,
        // (lane I1, run 19) A structured reader of a structured view steps by the view's own
        // stride (xlate `view_stride`, from the slot table), as the console's buffer instructions
        // take it from the descriptor: the program's element size need not match.
        Form::Structured => flags & 2 != 0 || (flags & 3 == 0 && (e.elem == 0 || elem == e.elem)),
        Form::Typed => flags & 3 == 0 && (e.elem == 0 || elem == e.elem),
        Form::Texture => true,
    };
    let form_of = |kind: u32, elem: u32, flags: u32| if kind == 3 { "constant buffer".to_string() } else if flags & 1 != 0 { "raw".to_string() } else if flags & 2 != 0 { format!("structured of {elem} bytes") } else { format!("typed of {elem} bytes") };
    if !form_ok && e.access != Access::Cbv {
        let found = form_of(kind, elem, flags);
        // Where the view starts (its element line decides whether the program's form can be made
        // over the same bytes) and whether its slot has a raw twin's source and a twin (lane S).
        let found = format!("{found} (view at {:#x}, twin source {}, twin {})", crate::views::address(game), crate::views::twin_src(game), twin.is_some());
        c.fail(&ENTRY_FORM, at, &format!("{:?} of {} bytes", e.form, e.elem), &found);
    }
    if e.reach != 0 && bytes < e.reach {
        // (lane I1, row C2) The game's own view's form (not its raw twin's): the console checks
        // a raw view per dword (0 past its end, as the card does) but a structured one by index
        // only, so a read past its last element reads the bytes after it there, and 0 here. A
        // typed view's range check was not traced: counted apart.
        let g = crate::views::facts(game);
        let (gkind, gflags) = (g[0] & 0xff, g[6]);
        if gkind != 3 && gflags & 1 == 0 {
            (if gflags & 2 != 0 { &SHORT_STRUCTURED } else { &SHORT_TYPED }).hit();
        }
        let found = format!("{bytes} ({} view{})", form_of(gkind, g[1], gflags), if twin.is_some() { ", read through its raw twin" } else { "" });
        c.fail(&ENTRY_SHORT, at, &format!("{} bytes", e.reach), &found);
    }
}

/// The resource behind a table entry, for a log line: the game's object or address, the PC
/// resource's dimension, size, format and flags, and the game's own 32-byte descriptor record at
/// the slot (its console words: what the game wrote there, whatever gfx made of it).
fn resource_note(game: usize) -> String {
    let words = if crate::readable(game, 32) { format!("; the game's words at {game:#x}: {:08x?}", unsafe { std::ptr::read_unaligned(game as *const [u32; 8]) }) } else { String::new() };
    format!("{}{words}", owner_note(game))
}

fn owner_note(game: usize) -> String {
    let owner = crate::views::owner(game);
    if owner == 0 {
        return "no owner recorded".into();
    }
    if owner & crate::OWNER_AT != 0 {
        return format!("a view at game address {:#x}", owner & !crate::OWNER_AT);
    }
    let real = crate::real_of(owner as *mut std::ffi::c_void);
    match unsafe { <ID3D12Resource as windows::core::Interface>::from_raw_borrowed(&real) } {
        Some(r) => {
            let d = unsafe { r.GetDesc() };
            format!("resource {owner:#x}: dimension {} {}x{}x{} mips {} format {} flags {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0)
        }
        None => format!("resource {owner:#x}: no PC resource"),
    }
}

/// A texture entry's layout (the one gfx last recorded it in) against the program's access.
fn layout_ok(c: &Ctx, game: usize, at: &str, uav: bool) {
    let owner = crate::views::owner(game);
    if owner == 0 || owner & crate::OWNER_AT != 0 {
        return;
    }
    // The layout at the draw's place: the list's own last barrier on it (the layout model's
    // record of the list, else gfx's own). Nothing else is evidence, with the model on or off:
    // the submitted layout is the one after the lists submitted when this one is *recorded*,
    // and lists submitted between that and this list's submission move it too (run 25: 7,517
    // judged with the model on that way against 267 off). So such an entry is counted as not
    // known and not judged (run 16: 9 of the 33 traced lines had no barrier of their own list).
    // The view's mip slice (facts[6]: MostDetailedMip for SRV, MipSlice for UAV).
    let mip = crate::views::facts(game)[6];
    let here = crate::layouts::own_at_sub(c.list as *mut _, crate::real_of(owner as *mut _), mip).filter(|&l| l != u32::MAX);
    let Some(l) = here.or_else(|| crate::own_layout_mip(c.list as *mut _, owner as *mut _, mip).filter(|&l| l != u32::MAX)) else {
        LAYOUT_NOT_KNOWN.hit();
        return;
    };
    let l = D3D12_BARRIER_LAYOUT(l as i32);
    let ok = if uav {
        [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        ]
        .contains(&l)
    } else {
        [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        ]
        .contains(&l)
    };
    if !ok {
        c.fail(&ENTRY_LAYOUT, at, if uav { "the unordered-access layout" } else { "a readable layout" }, &format!("layout {}", l.0));
    }
}

#[cfg(test)]
#[test]
fn every_contract_kind_is_a_verdict_row() {
    for k in ALL {
        assert!(host::verdict::has_row(k.name), "host verdict.rs has no row {:?}", k.name);
    }
}

/// (lane I2, F31) A layout made where a freed one lived is a new shape: its checks run (the key was
/// the layout's address once; `tests::buffer_views_in_the_programs_form` lost its counts when its
/// layouts, made and freed in turn, landed on one address).
#[cfg(test)]
#[test]
fn a_layout_at_a_freed_layouts_address_is_a_new_shape() {
    let st = ListState::default();
    let mut l = Box::new(Layout { id: 1, ..Layout::default() });
    let first = shape(&st, &l);
    *l = Layout { id: 2, ..Layout::default() };
    assert_ne!(first, shape(&st, &l), "the same address, another layout");
}

#[cfg(test)]
#[test]
fn tls_seen_cache_hits_avoids_hash_conflation_and_honors_reset() {
    fn fx_hash(k: &ShapeKey) -> u64 {
        let mut h = crate::fxhash::FxHasher::default();
        k.hash(&mut h);
        h.finish()
    }

    let k1 = ShapeKey {
        layout_id: 0xDEAD_0001,
        tables_set: 0b1011,
        views_set: 0b0101,
        has_memory: true,
        carried_bits: 0x1234,
        other_bits: 0x5678,
    };

    // (a) First FEW calls run the check; subsequent identical calls hit TLS without re-checking.
    for i in 0..FEW {
        assert!(should_check(k1), "call {i} should run check");
    }
    assert!(LOCAL_SEEN.with(|c| c.borrow().done.contains(&k1)), "exhausted key must be cached in TLS");
    assert!(!should_check(k1), "call past FEW must skip check");

    // Prove the fast path really answers from TLS without consulting SEEN: removing k1 from SEEN
    // without calling reset() must still return false on this thread.
    if let Some(m) = SEEN.lock().unwrap().as_mut() {
        m.remove(&k1);
    }
    assert!(!should_check(k1), "TLS cache must short-circuit before SEEN mutex");

    // (b) Distinct full tuples NEVER conflate: vary every single field, plus craft an exact
    //     64-bit FxHasher collision against k1!
    let mut prefix_a = crate::fxhash::FxHasher::default();
    k1.layout_id.hash(&mut prefix_a);
    k1.tables_set.hash(&mut prefix_a);
    k1.views_set.hash(&mut prefix_a);
    k1.has_memory.hash(&mut prefix_a);
    k1.carried_bits.hash(&mut prefix_a);
    let h5_a = prefix_a.finish();

    let alt_carried = k1.carried_bits ^ 1;
    let mut prefix_b = crate::fxhash::FxHasher::default();
    k1.layout_id.hash(&mut prefix_b);
    k1.tables_set.hash(&mut prefix_b);
    k1.views_set.hash(&mut prefix_b);
    k1.has_memory.hash(&mut prefix_b);
    alt_carried.hash(&mut prefix_b);
    let h5_b = prefix_b.finish();

    let colliding_other = h5_b.rotate_left(5) ^ h5_a.rotate_left(5) ^ k1.other_bits;
    let k_collide = ShapeKey { carried_bits: alt_carried, other_bits: colliding_other, ..k1 };
    assert_ne!(k1, k_collide, "crafted collision keys must be distinct tuples");
    assert_eq!(fx_hash(&k1), fx_hash(&k_collide), "crafted keys must produce an exact 64-bit FxHash collision");

    let distinct = [
        ShapeKey { layout_id: k1.layout_id + 1, ..k1 },
        ShapeKey { tables_set: k1.tables_set ^ 1, ..k1 },
        ShapeKey { views_set: k1.views_set ^ 1, ..k1 },
        ShapeKey { has_memory: !k1.has_memory, ..k1 },
        ShapeKey { carried_bits: k1.carried_bits ^ 2, ..k1 },
        ShapeKey { other_bits: k1.other_bits ^ 2, ..k1 },
        k_collide,
    ];
    for (idx, kd) in distinct.into_iter().enumerate() {
        for i in 0..FEW {
            assert!(should_check(kd), "distinct key #{idx} call {i} must not conflate with k1");
        }
        assert!(!should_check(kd), "distinct key #{idx} should cache after FEW");
    }

    // (c) reset() invalidates TLS on both this thread and another worker thread.
    let k_worker = ShapeKey { layout_id: 0xDEAD_0099, ..k1 };
    let (tx_ready, rx_ready) = std::sync::mpsc::channel::<()>();
    let (tx_go, rx_go) = std::sync::mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        for _ in 0..FEW {
            assert!(should_check(k_worker));
        }
        assert!(!should_check(k_worker), "worker must hit its own TLS before reset");
        tx_ready.send(()).unwrap();
        rx_go.recv().unwrap();
        for i in 0..FEW {
            assert!(should_check(k_worker), "worker call {i} after reset must re-check");
        }
        assert!(!should_check(k_worker));
    });

    rx_ready.recv().unwrap();
    reset();
    tx_go.send(()).unwrap();
    worker.join().unwrap();

    for i in 0..FEW {
        assert!(should_check(k1), "main thread call {i} after reset must re-check");
    }
    assert!(!should_check(k1));
}
