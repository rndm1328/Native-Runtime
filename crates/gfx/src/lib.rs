//! gfx: the graphics objects: device, lists, queues, fences, heaps, descriptors, pipelines, present.
//!
//! The game calls methods on objects we give it (PLAN section 6). Each object is a table of
//! function pointers in the console interface's slot order. A slot is either the same Direct3D 12
//! call, made at once on the calling thread, or a generated entry that names its table and slot
//! and stops the run. So an unwritten method is never silent, and the run's log names, in order,
//! the first method the game needs that is not written yet.
//!
//! Slot numbers and argument layouts are the console interface's (read at the game's call sites,
//! see `scratch\port\gfx-slots.md`). Where a console slot is the same call as Direct3D 12's it is
//! passed through the real object's own table with the game's arguments; only object pointers
//! (ours) are replaced by the real objects they stand for.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::core::{Interface, BOOL, GUID, HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::WindowsAndMessaging::{EnumThreadWindows, GetWindowLongW, GWL_STYLE, WS_CAPTION};

mod cbwatch;
mod descdiag;
mod bufwrites;
mod adapter;
mod draw;
mod frames;
mod fxhash;
mod viewcache;
mod indirect;
mod pipelib;
mod pending;
mod places;
mod writewatch;
mod present;
mod fps; // VICTORY_FPS: 60/120/unlocked frame rate support
mod output; // lane I1 r3l: VICTORY_OUTPUT
mod fsr; // opt-in PC FidelityFX SDK 2.x (FSR 4.x) upscaler bridge
pub mod async_cmd; // Agility SDK 1.621.0+ ID3D12GraphicsCommandList12 batched async copies
mod pix; // diag: VICTORY_PIX_CAPTURE
mod card;
mod engine;
mod later;
mod memdir;
pub use memdir::{set_rt_table, structure_view};
mod pcrange;
mod programs;
mod roots;
mod sched;
mod stamps;
mod states;
mod layouts;
mod o3;
mod passes;
mod argcensus;
mod texdump;
mod textures;
mod twin;
mod depth_alias;
mod uses;
pub use textures::{canonical_cast_format, castable_formats, on_processor_textures, on_texture_read_back, on_texture_write_back};
pub fn set_texture_diag(f: fn(u64) -> Option<String>) {
    texdump::set_stream_diag(f);
}
pub use layouts::{layout_order, on as layouts_on, own_move, OwnMove};
mod views;
mod writers;
mod subchain;
pub use writers::{
    is_window_part, last_write, last_writes, last_writes_with_sync, lock_window_part_gate,
    note_list_window_write, note_list_write, note_window_part_sync, register_window_part,
    unregister_window_part,
};
mod watch; // lane I2 (diag)
mod rangewatch; // lane I2 (diag)
mod worldpasses; // lane I2 (diag)
pub use roots::CONSTANT_SPACE;
pub use views::{copy_descriptor, host_slot_of, set_view_ring, FACT_WORDS, REMAINDER_SPACE};
#[cfg(test)]
mod tests;
mod trace;

// ---------------------------------------------------------------------------------------------
// The imports this crate answers.

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    fsr::wrap();
    EXPORTS
}

static EXPORTS: &[host::Export] = &[
    host::Export { dll: "d3d12_xs.dll", name: "D3D12XboxCreateDevice", addr: create_device as *const c_void },
    host::Export { dll: "d3d12_xs.dll", name: "D3D12ConfigureVirtualMemoryX", addr: configure_virtual_memory as *const c_void },
    host::Export { dll: "d3d12_xs.dll", name: "D3D12SerializeVersionedRootSignature", addr: serialize_root_signature as *const c_void },
    host::Export { dll: "d3d12_xs.dll", name: "D3D12SerializeRootSignature", addr: serialize_root_signature_1_0 as *const c_void },
    // A data import: the game reads the id at this address (same GUID as PC ID3D12Device).
    host::Export { dll: "d3d12_xs.dll", name: "IID_ID3D12Device", addr: &DEVICE_IID as *const GUID as *const c_void },
    // The shipped upscaler DLL imports it from the console runtime (lane X, ANSWERS shipped DLL).
    host::Export { dll: "d3d12_xs.dll", name: "D3D12CreateRootSignatureDeserializer", addr: create_root_signature_deserializer as *const c_void },
    // exe: X-241. The six inlined descriptor copies (sites in gfx.patches.txt).
    host::Export { dll: "site", name: "gfx_copy_record", addr: views::copy_record as *const c_void },
    // exe: X-442. The frame gate's writer hook (sched.rs; its site is the orchestrator's to add).
    host::Export { dll: "site", name: "gfx_gate_written", addr: sched::gate_written as *const c_void },
    host::Export { dll: "site", name: "gfx_chunk_retired", addr: views::chunk_retired as *const c_void },
    // exe: X-727, X-728 (lane I1 r3l): the output size (the display option at start, the size at an apply) and the render scale.
    host::Export { dll: "site", name: "gfx_output_option", addr: output::option as *const c_void },
    host::Export { dll: "site", name: "gfx_output_size", addr: output::size as *const c_void },
    host::Export { dll: "site", name: "gfx_output_scale", addr: output::render_scale as *const c_void },
    host::Export { dll: "site", name: "gfx_output_block", addr: output::block as *const c_void },
    host::Export { dll: "site", name: "gfx_fps_apply", addr: fps::apply as *const c_void },
    // The game's hang handler, which the main loop sets while it waits for the render thread (X-716).
    host::Export { dll: "site", name: "gfx_hang_trap", addr: hang_trap as *const c_void },
];

static WARP: AtomicBool = AtomicBool::new(false);

/// Make the device on the software renderer (WARP) instead of the card. Tests call this;
/// a run can ask for it with `VICTORY_WARP=1`.
pub fn use_warp() {
    WARP.store(true, Relaxed);
}

static DEBUG_ERRORS: host::Counter = host::Counter::new("gfx: debug layer errors");
/// The path of the Direct3D error rows of the verdict table (host verdict.rs).
static DEBUG_ROUTED: host::Counter = host::Counter::new("gfx: devices whose debug-layer messages reach the log");
static DEBUG_OOM: host::Counter = host::Counter::new("gfx: debug layer out-of-memory errors (returned to the caller as E_OUTOFMEMORY, not stopped)");
static DEBUG_WARNINGS: host::Counter = host::Counter::new("gfx: debug layer warnings");
static DEBUG_LAYER: AtomicBool = AtomicBool::new(false);

/// Errors and corruption messages the debug layer reported. Meaningful only when
/// `debug_layer_on()`: without the layer nothing can count.
pub fn debug_errors() -> u64 {
    drain_debug_messages();
    DEBUG_ERRORS.get()
}
pub fn debug_layer_on() -> bool {
    DEBUG_LAYER.load(Relaxed)
}

// The debug layer's last error, for a refusal's reason (the HRESULT alone says only "invalid").
thread_local! {
    /// The last Direct3D error on this thread (the debug layer calls back on the calling thread:
    /// pipeline workers each read their own call's).
    static LAST_DEBUG_ERROR: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}
pub(crate) fn last_debug_error() -> String {
    drain_debug_messages();
    LAST_DEBUG_ERROR.with(|e| e.borrow().clone())
}

thread_local! {
    static EXPECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with the debug layer's errors on this thread counted, not stopped: calls whose refusal
/// gfx handles itself (pipelines in skip mode, the test's deliberate bad resource).
pub fn errors_expected<T>(f: impl FnOnce() -> T) -> T {
    let was = EXPECTED.replace(true);
    let r = f();
    // Polled messages (no callback) of the calls just made: drained while they are expected.
    drain_debug_messages();
    EXPECTED.set(was);
    r
}

unsafe extern "system" fn on_debug_message(_c: D3D12_MESSAGE_CATEGORY, sev: D3D12_MESSAGE_SEVERITY, id: D3D12_MESSAGE_ID, text: PCSTR, _x: *mut c_void) {
    let text = unsafe { text.to_string() }.unwrap_or_default();
    let bad = sev == D3D12_MESSAGE_SEVERITY_ERROR || sev == D3D12_MESSAGE_SEVERITY_CORRUPTION;
    if bad {
        DEBUG_ERRORS.hit();
        const ERROR: usize = 1;
        const MAP_OOM: usize = 2;
        static SAMPLED: AtomicUsize = AtomicUsize::new(0);
        // Keep a sample for kernel memory failure even if a different error arrived first.
        let flags = if id == D3D12_MESSAGE_ID_MAP_OUTOFMEMORY_RETURN { ERROR | MAP_OOM } else { ERROR };
        if SAMPLED.fetch_or(flags, Relaxed) & flags != flags {
            if let Some(line) = mem::ram_error_line() {
                host::log!("gfx: at d3d error {}: {line}", id.0);
            }
        }
        LAST_DEBUG_ERROR.with(|e| *e.borrow_mut() = format!("{}: {text}", id.0));
        #[cfg(test)]
        states::ERROR_TEXTS.lock().unwrap().push(format!("{}: {text}", id.0));
    }
    if sev == D3D12_MESSAGE_SEVERITY_WARNING {
        DEBUG_WARNINGS.hit();
    }
    if bad || sev == D3D12_MESSAGE_SEVERITY_WARNING {
        d3d_ledger::record(if bad { if sev == D3D12_MESSAGE_SEVERITY_CORRUPTION { "CORRUPTION" } else { "ERROR" } } else { "warning" }, id.0, &text);
    }
    // Out of memory is returned to the caller as E_OUTOFMEMORY, and callers handle it (mem's
    // probes and ring blocks): counted, never stopped.
    if bad && text.contains("Returning E_OUTOFMEMORY") {
        DEBUG_OOM.hit();
        return;
    }
    if bad && text.contains("Device removal") {
        removal_report();
    }
    // The owner's rule: an error is recorded and the run goes on (one run gathers them all);
    // `VICTORY_D3D_ERRORS=stop` stops at the first, for bisecting.
    if bad && !EXPECTED.get() && d3d_ledger::stop_on_error() {
        if let Some(v) = viewcache::making() {
            host::log!("gfx: the error was at {v}; thread {}; from {}", unsafe { GetCurrentThreadId() }, host::callers(24));
        }
        host::stop!("gfx: a debug-layer error (the d3d12 ERROR line before; VICTORY_D3D_ERRORS=stop)");
    }
}

/// The debug layer's messages as a ledger instead of a flood (the owner's order): one row per
/// distinct message (severity, id, and its text with numbers, addresses and quoted names
/// normalised), with its count, the first and last present it came in, and its first full text
/// with what gfx had in hand. Each distinct message is logged in full its first three times;
/// at exit `<run>.d3d-messages.tsv` lists them all, most frequent first, and the log gets one
/// summary line.
pub(crate) mod d3d_ledger {
    use std::collections::HashMap;
    use std::sync::Mutex;

    pub(crate) struct Row {
        pub(crate) count: u64,
        first: u64,
        last: u64,
        text: String,
        context: String,
    }
    type Key = (&'static str, i32, String);
    static ROWS: Mutex<Option<HashMap<Key, Row>>> = Mutex::new(None);
    static DISTINCT_ERRORS: host::Counter = host::Counter::new("gfx: distinct Direct3D errors (<run>.d3d-messages.tsv)");
    static DISTINCT_WARNINGS: host::Counter = host::Counter::new("gfx: distinct Direct3D warnings (<run>.d3d-messages.tsv)");

    pub(crate) fn stop_on_error() -> bool {
        static STOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *STOP.get_or_init(|| std::env::var("VICTORY_D3D_ERRORS").as_deref() == Ok("stop"))
    }

    /// The text with what varies between instances of one message made constant: numbers (hex
    /// or decimal) become `#`, quoted names `'…'`.
    pub(crate) fn normalise(t: &str) -> String {
        let mut out = String::with_capacity(t.len());
        let mut c = t.chars().peekable();
        while let Some(ch) = c.next() {
            match ch {
                '0'..='9' => {
                    while c.peek().is_some_and(|x| x.is_ascii_hexdigit() || matches!(x, 'x' | 'X' | '.')) {
                        c.next();
                    }
                    out.push('#');
                }
                '\'' | '"' => {
                    for x in c.by_ref() {
                        if x == ch {
                            break;
                        }
                    }
                    out.push_str("'…'");
                }
                _ => out.push(ch),
            }
        }
        out
    }

    pub(crate) fn record(sev: &'static str, id: i32, text: &str) {
        let present = host::meter::presents();
        let key = (sev, id, normalise(text));
        let n = {
            let mut g = ROWS.lock().unwrap();
            let m = g.get_or_insert_with(HashMap::new);
            let fresh = !m.contains_key(&key);
            let row = m.entry(key).or_insert_with(|| Row { count: 0, first: present, last: present, text: text.to_string(), context: String::new() });
            row.count += 1;
            row.last = present;
            if fresh {
                if sev == "warning" { DISTINCT_WARNINGS.hit() } else { DISTINCT_ERRORS.hit() };
                // What gfx had in hand, for the first one only (the stack walk is not cheap).
                row.context = format!("{}pipeline last made on this thread {}; thread {}; from {}", crate::viewcache::making().map_or(String::new(), |v| format!("{v}; ")), crate::programs::last_number(), unsafe { super::GetCurrentThreadId() }, host::callers(24));
            }
            row.count
        };
        if n <= 3 {
            host::log!("d3d12 {sev} {id}: {text}{}", if n == 3 { " (the third time: no more in the log, every one in <run>.d3d-messages.tsv)" } else { "" });
        }
        static HOOKED: std::sync::Once = std::sync::Once::new();
        HOOKED.call_once(|| host::on_write(write));
    }

    /// (severity, id, count) of every row whose normalised text contains `part`, for tests.
    #[cfg(test)]
    pub(crate) fn rows_with(part: &str) -> Vec<(&'static str, i32, u64)> {
        super::drain_debug_messages();
        ROWS.lock().unwrap().as_ref().map_or(vec![], |m| m.iter().filter(|(k, _)| k.2.contains(part)).map(|(k, r)| (k.0, k.1, r.count)).collect())
    }

    /// At exit (and at a stop, crash or stall): the table and the summary line.
    fn write() {
        let Ok(g) = ROWS.try_lock() else { return };
        let Some(m) = g.as_ref() else { return };
        let mut rows: Vec<(&Key, &Row)> = m.iter().collect();
        rows.sort_by(|a, b| b.1.count.cmp(&a.1.count));
        let clean = |t: &str| t.replace(['\t', '\n', '\r'], " ");
        let mut text = String::from("severity\tid\tcount\tfirst_present\tlast_present\ttext\tcontext\n");
        for (k, r) in &rows {
            text += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\n", k.0, k.1, r.count, r.first, r.last, clean(&r.text), clean(&r.context));
        }
        let (mut de, mut te, mut dw, mut tw) = (0, 0, 0, 0);
        for (k, r) in &rows {
            if k.0 == "warning" { dw += 1; tw += r.count } else { de += 1; te += r.count }
        }
        static SUMMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SUMMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            host::log!("gfx: Direct3D messages: {de} distinct errors, {te} errors; {dw} distinct warnings, {tw} warnings (<run>.d3d-messages.tsv)");
        }
        let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
        let mut p = host::paths::logs_dir().join(run);
        p.as_mut_os_string().push(".d3d-messages.tsv");
        let _ = std::fs::write(p, text);
    }
}

static REAL_DEVICE: OnceLock<ID3D12Device> = OnceLock::new();

/// Expected `(runtime_id, xlate_version, source_hash)` for an exclusive, up-to-date engine shader cache.
pub fn engine_cache_expected() -> (&'static str, u32, &'static str) {
    (xlate::RUNTIME_ID, xlate::TRANSLATOR_VERSION, xlate::SHADER_SOURCE_HASH)
}

/// Hardware capabilities of the selected D3D12 GPU adapter (used by preflight & `--gpu-info`).
pub use card::GpuCaps;
pub fn probe_gpu() -> Option<GpuCaps> {
    card::probe_gpu()
}

/// Deterministic scoped subdirectory name (`amd-<16hex>`) under `<cache>\pipelines\` for a given
/// `index.tsv` line-1 marker so pipelines and `driver-faults.txt` stay isolated per shader cache.
pub fn pipeline_cache_scope(marker: &str) -> String {
    pipelib::cache_scope(marker)
}

/// The pipeline prebuild (`victory-prebuild`): every description in `lists` built into this
/// cache's pipeline library, before the game starts (pipelib.rs). Its report.
pub fn prebuild(lists: &[std::path::PathBuf]) -> (String, bool) {
    match the_device() {
        Ok(d) => pipelib::prebuild(&d, lists),
        Err(e) => (format!("prebuild: no device: {e}"), false),
    }
}

/// The one real device, made at the first of the game's two calls that need it: its
/// ConfigureVirtualMemoryX, which runs before its memory pools are taken (X-74, X-77), or its
/// device creation.
fn the_device() -> windows::core::Result<ID3D12Device> {
    panics_stop();
    static MAKING: Mutex<()> = Mutex::new(());
    let _one = MAKING.lock().unwrap();
    if let Some(d) = REAL_DEVICE.get() {
        return Ok(d.clone());
    }
    let d = make_device()?;
    step("constant remainder table", || views::make_remainders(&d))?;
    let _ = REAL_DEVICE.set(d.clone());
    // mem places the game's write-only pool on card heaps at its own call (lane B).
    o3::init();
    host::log!("gfx: device step: handed to mem ...");
    mem::attach_device(&d);
    host::log!("gfx: device step: handed to mem done");
    Ok(d)
}

/// A panic in our code on one of the game's threads would unwind into the game's own exception
/// filters and end the process with no word. Name it and stop instead (rule 7).
fn panics_stop() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            host::log!("gfx: PANIC {info}");
            // The test harness captures the line above, and the stop below ends the binary before
            // it prints it: write it past the capture, so an aborted suite names its test.
            #[cfg(test)]
            {
                use std::io::Write;
                let t = std::thread::current();
                let _ = writeln!(std::io::stderr(), "gfx: PANIC in {}: {info}", t.name().unwrap_or("?"));
            }
            before(info);
            host::stop_now("gfx: a panic in our code");
        }));
    });
}

/// One step of device creation, logged before and after so a failing call is named.
fn step<T>(what: &str, f: impl FnOnce() -> windows::core::Result<T>) -> windows::core::Result<T> {
    host::log!("gfx: device step: {what} ...");
    let r = f();
    match &r {
        Ok(_) => host::log!("gfx: device step: {what} done"),
        Err(e) => host::log!("gfx: device step: {what} failed: {e}"),
    }
    r
}

/// The debug layer's message queue when no callback could be registered (0: none, or a callback).
static POLLED_QUEUE: AtomicUsize = AtomicUsize::new(0);
static POLLED_MESSAGES: host::Counter = host::Counter::new("gfx: debug-layer messages drained by polling (no message callback on this runtime)");

/// Every message the debug layer stored since the last drain, through `on_debug_message`, oldest
/// first; then the queue is emptied. Nothing when a callback is registered (it saw them already).
pub(crate) fn drain_debug_messages() {
    static ONE: Mutex<()> = Mutex::new(());
    thread_local! {
        /// This thread is draining (a drained removal message runs the removal report, which drains).
        static DRAINING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let raw = POLLED_QUEUE.load(Relaxed) as *mut c_void;
    let Some(q) = (unsafe { ID3D12InfoQueue::from_raw_borrowed(&raw) }) else { return };
    if DRAINING.with(|d| d.replace(true)) {
        return;
    }
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            DRAINING.with(|d| d.set(false));
        }
    }
    let _done = Done;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let n = q.GetNumStoredMessages();
        for i in 0..n {
            let mut len = 0usize;
            if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                continue;
            }
            let mut buf = vec![0u64; len / 8 + 1];
            let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
            if q.GetMessage(i, Some(m), &mut len).is_ok() {
                POLLED_MESSAGES.hit();
                on_debug_message((*m).Category, (*m).Severity, (*m).ID, PCSTR((*m).pDescription), std::ptr::null_mut());
            }
        }
        q.ClearStoredMessages();
    }
}

/// A device removal in a diag build: every list the card had not finished, by name, with how
/// far it got and every operation it holds (D3D12_AUTO_BREADCRUMB_OP numbers), the first not
/// finished marked `>`, each with the marker string recorded at it (a draw's pipeline name).
fn removal_report() {
    drain_debug_messages();
    let Some(dev) = device() else { return };
    let name = |p: windows::core::PCWSTR| if p.is_null() { String::new() } else { unsafe { p.to_string() }.unwrap_or_default() };
    unsafe {
        if let Ok(out) = dev.cast::<ID3D12DeviceRemovedExtendedData1>().and_then(|d| d.GetAutoBreadcrumbsOutput1()) {
            let (mut n, mut done) = (out.pHeadAutoBreadcrumbNode, Vec::new());
            while !n.is_null() {
                let node = &*n;
                let (count, last) = (node.BreadcrumbCount as usize, if node.pLastBreadcrumbValue.is_null() { 0 } else { *node.pLastBreadcrumbValue as usize });
                if last >= count || node.pCommandHistory.is_null() {
                    done.push(format!("{} on {} ({count})", name(node.pCommandListDebugNameW), name(node.pCommandQueueDebugNameW)));
                    n = node.pNext;
                    continue;
                }
                let ops = std::slice::from_raw_parts(node.pCommandHistory, count);
                let ctx: Vec<(usize, String)> = if node.pBreadcrumbContexts.is_null() { Vec::new() } else {
                    std::slice::from_raw_parts(node.pBreadcrumbContexts, node.BreadcrumbContextsCount as usize).iter().map(|c| (c.BreadcrumbIndex as usize, name(c.pContextString))).collect()
                };
                let list_name = name(node.pCommandListDebugNameW);
                host::log!("gfx: removed while list '{list_name}' on queue '{}' had finished {last} of {count} operations:", name(node.pCommandQueueDebugNameW));
                let mut line = String::new();
                for (i, o) in ops.iter().enumerate() {
                    line += &format!("{}{}", if i == last { ">" } else { "" }, o.0);
                    for (_, c) in ctx.iter().filter(|c| c.0 == i) {
                        line += &format!("[{c}]");
                    }
                    line += " ";
                    if line.len() > 160 || i + 1 == count {
                        host::log!("gfx:   {line}");
                        line.clear();
                    }
                }
                // The game list behind it (list_reset names the PC list): its pipelines, root
                // signatures, tables, root views and dispatches, oldest first.
                // (the debug layer may add words after the name: only the hex digits are read)
                let hex = |h: &str| usize::from_str_radix(h.split(|c: char| !c.is_ascii_hexdigit()).next().unwrap_or(""), 16).ok();
                if let Some(game) = list_name.strip_prefix("game list 0x").and_then(hex) {
                    trace::dump_closed(game as *mut c_void, &format!("unfinished at the removal: operation {last} of {count} not finished"));
                    trace::dump(game as *mut c_void, "unfinished at the removal: its recording since");
                }
                n = node.pNext;
            }
            host::log!("gfx: finished in the card's record, in its order: {done:?}");
        }
        // The page fault with DRED's allocations near it: those that exist and those freed
        // recently, each by type, name and (where the object is still held) its resource's card
        // range and shape. A fault inside a recently freed resource is a use after release.
        if let Ok(pf) = dev.cast::<ID3D12DeviceRemovedExtendedData1>().and_then(|d| d.GetPageFaultAllocationOutput1()) {
            host::log!("gfx: removal page fault at card address {:#x}", pf.PageFaultVA);
            for (what, mut node) in [("existing", pf.pHeadExistingAllocationNode), ("recently freed", pf.pHeadRecentFreedAllocationNode)] {
                let mut shown = 0;
                while !node.is_null() && shown < 16 {
                    let n = unsafe { &*node };
                    let name = if !n.ObjectNameA.is_null() {
                        unsafe { std::ffi::CStr::from_ptr(n.ObjectNameA as *const i8) }.to_string_lossy().into_owned()
                    } else if !n.ObjectNameW.is_null() {
                        unsafe { n.ObjectNameW.to_string() }.unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let shape = n.pObject.as_ref().and_then(|o| o.cast::<ID3D12Resource>().ok()).map(|r| unsafe {
                        let d = r.GetDesc();
                        let va = r.GetGPUVirtualAddress();
                        format!(" card {va:#x}..{:#x} dim {} {}x{}x{} format {} flags {:#x}", va + d.Width, d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Flags.0)
                    });
                    host::log!("gfx:   {what}: type {} name {name:?}{}", n.AllocationType.0, shape.unwrap_or_default());
                    node = n.pNext;
                    shown += 1;
                }
            }
        }
    }
    // What each queue had signalled, finished and was to wait on: a hang before a submission's
    // first operation is a wait the card could not pass, or work outside these lists.
    queues_report("gfx: at the removal");
}

/// Tests: a test that fails on a removed device (the shared WARP one: all tests in the process
/// see it) prints the removal reason and the card's record with its failure, once.
#[cfg(test)]
fn removal_on_panic() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let next = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            static REPORTED: AtomicBool = AtomicBool::new(false);
            if let Some(dev) = device() {
                if let Err(e) = unsafe { dev.GetDeviceRemovedReason() } {
                    host::log!("gfx: test failed on a removed device: {e} (thread {:?})", std::thread::current().name());
                    if !REPORTED.swap(true, Relaxed) {
                        removal_report();
                    }
                }
            }
            next(info)
        }));
    });
}

/// At a stall (host's reporter): each queue's own fence, signalled against done, what it would
/// wait on next, and the present fence.
fn stall_report() {
    drain_debug_messages();
    queues_report("STALL gfx");
    if let Ok(g) = present::PRESENTER.try_lock() {
        if let Some(pr) = g.as_ref() {
            host::log!("STALL gfx: presents signalled {}, done {}", pr.next, unsafe { pr.fence.GetCompletedValue() });
        }
    } else {
        host::log!("STALL gfx: the presenter's lock is held (a present is waiting)");
    }
}

/// Reports other crates add to gfx's stall and removal reports (stream's copy queue: lane E; stream
/// depends on gfx, so gfx cannot call it). Each must take no lock that may be held for good.
static REPORTS: Mutex<Vec<fn() -> String>> = Mutex::new(Vec::new());
pub fn add_report(f: fn() -> String) {
    REPORTS.lock().unwrap().push(f);
}

/// Each queue's own fence, signalled against done, what it would wait on next. try_lock only: it
/// runs from the stall reporter and from a device removal, where a lock may be held for good.
fn queues_report(prefix: &str) {
    let Ok(qs) = QUEUES.try_lock() else {
        return host::log!("{prefix}: the queue list's lock is held");
    };
    for &q in qs.iter() {
        let p = pre_queue(q as *mut c_void);
        let done = p.fence.get().map(|f| unsafe { f.GetCompletedValue() });
        let waits: Vec<String> = match p.waits.try_lock() {
            Ok(w) => w.iter().map(|(f, v)| format!("{:p} for {v} (done {})", f.as_raw(), unsafe { f.GetCompletedValue() })).collect(),
            Err(_) => vec!["(lock held)".into()],
        };
        host::log!("{prefix}: {}: signalled {}, done {done:?}, held work {}, waits next {waits:?}", object_name(real_of(q as *mut c_void)), p.signalled.load(Relaxed), queued_work(q as *mut c_void));
        // What the card has not finished on this queue (gate6t2: a submission stood unfinished
        // for 20 s and everything else waited on it; this names its lists).
        if let (Ok(st), Some(done)) = (p.stamps.try_lock(), done) {
            if let Some(st) = st.as_ref() {
                for (value, what, lists) in st.in_flight(done) {
                    host::log!("{prefix}:   not finished by the card: signal {value}: {what}");
                    for l in lists {
                        trace::dump(l as *mut c_void, &format!("{prefix}: in signal {value}, not finished by the card"));
                    }
                }
            }
        }
        let _ = passes::stall(prefix, p.fence.get()); // lane I2: their pipelines in order
    }
    drop(qs);
    if let Ok(rs) = REPORTS.try_lock() {
        for f in rs.iter() {
            host::log!("{prefix}: {}", f());
        }
    }
}


/// Diag builds and tests: the debug layer, its messages into our log (PLAN 16 A), and the card's
/// record for a removal (DRED), once, before any device: turning them on while a device exists
/// removes it (every test in a process shares the one WARP device, so a test's own device made
/// before another test's `make_device` was lost with DXGI_ERROR_DEVICE_RESET). Tests that make
/// their own device call this first. `VICTORY_DEBUG_LAYER=0` leaves it off.
pub(crate) fn debug_first() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let want_dred = (cfg!(debug_assertions) && std::env::var("VICTORY_DEBUG_LAYER").as_deref() != Ok("0"))
            || std::env::var("VICTORY_DRED").as_deref() == Ok("1");
        if want_dred {
            // The card's own record of what it was executing, read if the device is removed.
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok() {
                if let Some(s) = dred {
                    s.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    s.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    if let Ok(s1) = s.cast::<ID3D12DeviceRemovedExtendedDataSettings1>() {
                        s1.SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    }
                    if !cfg!(debug_assertions) {
                        host::log!("gfx: device step: DRED auto-breadcrumbs + page faults enabled (VICTORY_DRED=1)");
                    }
                }
            }
        }
        if cfg!(debug_assertions) && std::env::var("VICTORY_DEBUG_LAYER").as_deref() != Ok("0") {
            let mut debug: Option<ID3D12Debug> = None;
            // VICTORY_D3D_DEBUG=1: force debug layer on; =0: force off.
            // Unset: off in release builds (normal play/benchmarks), on in diag and test builds.
            let want_debug = match std::env::var("VICTORY_D3D_DEBUG").as_deref() {
                Ok("1") => true,
                Ok("0") => false,
                _ => cfg!(debug_assertions) || cfg!(test),
            };
            if !want_debug {
                host::log!("gfx: device step: the debug layer left off (VICTORY_D3D_DEBUG=1 to enable)");
            }
            match if want_debug { step("debug interface", || D3D12GetDebugInterface(&mut debug)) } else { Ok(()) } {
                Ok(()) => {
                    if let Some(d) = debug {
                        host::log!("gfx: device step: enable debug layer ...");
                        d.EnableDebugLayer();
                        // VICTORY_D3D_GBV=1: Direct3D's GPU-based validation. It instruments every
                        // shader and names, with the draw, a descriptor that is uninitialised, of the
                        // wrong kind, past the heap, or a resource in the wrong state: the faults that
                        // otherwise only show as a hung card (gate5o to gate5v). Slow; diagnosis only.
                        if std::env::var("VICTORY_D3D_GBV").as_deref() == Ok("1") {
                            if let Ok(d1) = d.cast::<ID3D12Debug1>() {
                                d1.SetEnableGPUBasedValidation(true);
                                host::log!("gfx: device step: GPU-based validation on (VICTORY_D3D_GBV=1)");
                            }
                        }
                        host::log!("gfx: device step: enable debug layer done");
                        DEBUG_LAYER.store(true, Relaxed);
                    }
                }
                Err(_) => host::log!("gfx: no debug layer"),
            }
        }
    });
}

fn make_device() -> windows::core::Result<ID3D12Device> {
    // PIX's capturer must be in the process before the first Direct3D 12 call (debug_first's).
    pix::before_device();
    let _ = host::STALL_HOOK.set(stall_report);
    #[cfg(test)]
    removal_on_panic();
    mem::set_release_later(|r| release_after_recorded(vec![r]));
    debug_first();
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if WARP.load(Relaxed) || std::env::var_os("VICTORY_WARP").is_some() {
            let f: IDXGIFactory4 = step("DXGI factory", || CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)))?;
            let a: IDXGIAdapter = step("WARP adapter", || f.EnumWarpAdapter())?;
            step("D3D12CreateDevice on WARP", || D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_12_0, &mut dev))?;
        } else {
            dev = adapter::create_device()?;
            host::meter::boot("the device made");
        }
        let Some(dev) = dev else {
            host::stop!("gfx: D3D12CreateDevice succeeded with no device");
        };
        // exe: X-214, X-215
        // The game creates resources with barrier layouts: it is written for enhanced barriers.
        if !adapter::enhanced_barriers(&dev) {
            host::stop!("gfx: the device has no enhanced barriers (ID3D12Device10): the game's layouts cannot be answered");
        }
        host::log!("gfx: enhanced barriers supported");
        card::check(&dev);
        host::log!("gfx: view descriptor size on this device: {} (the game is answered 32)", dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV));
        host::log!(
            "gfx: Pre layout: Pre={} B (align {}), PipelinePre={} B, PipelineMade={} B, ResourcePre={} B, ListPre={} B, QueuePre={} B",
            PRE,
            std::mem::align_of::<Pre>(),
            std::mem::size_of::<PipelinePre>(),
            std::mem::size_of::<PipelineMade>(),
            std::mem::size_of::<ResourcePre>(),
            std::mem::size_of::<ListPre>(),
            std::mem::size_of::<QueuePre>(),
        );
        // Once per device object: the device is one per adapter in a process, and a second
        // callback on it would count every message twice (tests make the device again).
        static ROUTED_ON: AtomicUsize = AtomicUsize::new(0);
        if DEBUG_LAYER.load(Relaxed) && ROUTED_ON.swap(dev.as_raw() as usize, Relaxed) != dev.as_raw() as usize {
            mem::prepare_ram_log(&dev);
            let routed = step("debug messages into the log", || {
                let q = dev.cast::<ID3D12InfoQueue1>()?;
                let mut cookie = 0;
                q.RegisterMessageCallback(Some(on_debug_message), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie)
            });
            // No message callback (ID3D12InfoQueue1: a runtime that has none, as the Agility SDK's
            // debug layer on Windows 10): the stored messages are drained instead, at every present,
            // stall report and removal (`drain_debug_messages`), through the same handler.
            let polled = routed.is_err() && step("debug messages into the log by polling", || {
                let q = dev.cast::<ID3D12InfoQueue>()?;
                unsafe { q.SetMessageCountLimit(1 << 20) }?;
                POLLED_QUEUE.store(q.into_raw() as usize, Relaxed);
                Ok(())
            })
            .is_ok();
            if routed.is_err() && !polled {
                DEBUG_LAYER.store(false, Relaxed);
            } else {
                DEBUG_ROUTED.hit();
            }
        }
        Ok(dev)
    }
}

// exe: X-110
/// The game's window: the console game makes its window on the thread that then makes the
/// device, so at device creation it is that thread's window.
fn find_window() -> HWND {
    unsafe extern "system" fn first(h: HWND, out: LPARAM) -> BOOL {
        if unsafe { GetWindowLongW(h, GWL_STYLE) } as u32 & WS_CAPTION.0 != WS_CAPTION.0 {
            return true.into();
        }
        unsafe { *(out.0 as *mut HWND) = h };
        false.into()
    }
    let mut h = HWND::default();
    unsafe {
        let _ = EnumThreadWindows(GetCurrentThreadId(), Some(first), LPARAM(&mut h as *mut HWND as isize));
    }
    h
}

// exe: X-110
/// `D3D12XboxCreateDevice(adapter, parameters, riid, device)`. The parameters are the console's
/// queue ring sizes and debug flags: a PC device has none of them.
unsafe extern "system" fn create_device(_adapter: *mut c_void, _params: *const c_void, _riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let dev = match the_device() {
        Ok(d) => d,
        Err(e) => {
            host::log!("gfx: device creation failed: {e}");
            return failed!(e.code());
        }
    };
    // The pipeline library opens and the last run's pipelines are rebuilt while the game loads.
    pipelib::start(&dev);
    let w = find_window();
    host::log!("gfx: the game's window is {:?}", w.0);
    present::set_window(w);
    install_queue_close_hook();
    present::install_close_hook();
    host::place_game_window(w.0 as usize);
    let o = wrap(Kind::Device, dev);
    // exe: X-112, X-253
    // The game reads this byte: when it is set, the game makes its constant-buffer views and its
    // single descriptor copies through device slots 17 and 24 instead of writing console records
    // itself, so they reach the host heap.
    unsafe { *(o as *mut u8).add(0x18) = 1 };
    let _ = DEVICE.compare_exchange(std::ptr::null_mut(), o, AcqRel, Acquire);
    unsafe { *out = o as *mut c_void };
    S_OK
}

fn install_queue_close_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| host::on_closing(quiesce_queues_on_close));
}

/// Bounded drain of all game command queues (direct, compute/RT, copy) on shutdown so
/// `TerminateProcess` does not force-preempt in-flight GPU work in `dxgkrnl` / KMD.
fn quiesce_queues_on_close() {
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    let lock_end = std::time::Instant::now() + std::time::Duration::from_millis(50);
    let queues: Vec<usize> = loop {
        match QUEUES.try_lock() {
            Ok(g) => break g.clone(),
            Err(_) if std::time::Instant::now() < lock_end => {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(_) => return,
        }
    };
    if queues.is_empty() {
        return;
    }
    let Ok(ev) = (unsafe { CreateEventW(None, false, false, None) }) else { return };
    let budget_end = std::time::Instant::now() + std::time::Duration::from_millis(500);
    for q in queues {
        let rem = budget_end.saturating_duration_since(std::time::Instant::now()).as_millis() as u32;
        if rem == 0 {
            break;
        }
        let p = pre_queue(q as *mut c_void);
        let last = p.signalled.load(Acquire);
        if let Some(fence) = p.fence.get() {
            if unsafe { fence.GetCompletedValue() } < last && unsafe { fence.SetEventOnCompletion(last, ev) }.is_ok() {
                unsafe { WaitForSingleObject(ev, rem) };
            }
        }
    }
    let _ = unsafe { CloseHandle(ev) };
}

static CONFIGURE_VM: host::Counter = host::Counter::new("gfx: D3D12ConfigureVirtualMemoryX answered (a PC device has no address window to set)");

// exe: C-01#19, X-26, X-74
/// `D3D12ConfigureVirtualMemoryX(desc)`: sizes the console's GPU address window just before the
/// game takes its memory pools, long before it makes its device. A PC device has no such window
/// (the address window is `mem`'s), but the pools need the real device to be placed at their own
/// calls, so the device is made here. Logged and counted.
unsafe extern "system" fn configure_virtual_memory(desc: *const u32) -> HRESULT {
    if CONFIGURE_VM.hit() == 1 && !desc.is_null() {
        let w = unsafe { std::slice::from_raw_parts(desc, 4) };
        host::log!("gfx: ConfigureVirtualMemoryX {w:x?}");
    }
    match the_device() {
        Ok(_) => S_OK,
        Err(e) => {
            host::log!("gfx: device creation at ConfigureVirtualMemoryX failed: {e}");
            failed!(e.code())
        }
    }
}

// exe: C-01#20
/// The PC's own serializer (PLAN section 7): the game builds standard descriptions, which gfx
/// changes for constant buffers as raw views first (roots.rs).
static DEVICE_IID: GUID = ID3D12Device::IID;

/// D3D12SerializeRootSignature(1.0 description, version, blob, errors): the 1.0 description
/// through the versioned path, so gfx's parameters are added the same way. Any version but 1.0
/// with a 1.0 description is logged and serialized as 1.0, as the PC call does.
unsafe extern "system" fn serialize_root_signature_1_0(desc: *const D3D12_ROOT_SIGNATURE_DESC, version: D3D_ROOT_SIGNATURE_VERSION, blob: *mut Option<ID3DBlob>, err: *mut Option<ID3DBlob>) -> HRESULT {
    if desc.is_null() || blob.is_null() {
        return failed!(E_INVALIDARG);
    }
    if version != D3D_ROOT_SIGNATURE_VERSION_1_0 {
        host::log!("gfx: a 1.0 root signature asked as version {:#x}: serialized as 1.0", version.0);
    }
    let v = D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_0, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_0: unsafe { *desc } } };
    unsafe { serialize_root_signature(&v, blob, err) }
}

unsafe extern "system" fn serialize_root_signature(desc: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC, blob: *mut Option<ID3DBlob>, err: *mut Option<ID3DBlob>) -> HRESULT {
    match unsafe { roots::serialize(&*desc, blob, err) } {
        Ok(()) => S_OK,
        Err(e) => {
            host::log!("gfx: root signature serialization failed: {e}");
            failed!(e.code())
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The objects.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Kind {
    Device,
    Queue,
    Allocator,
    List,
    Fence,
    Heap,
    Resource,
    RootSig,
    Pipeline,
    CmdSig,
    QueryHeap,
    /// The console's DXGI chain the game walks once: device, adapter, output. Ours alone.
    DxgiDevice,
    DxgiAdapter,
    DxgiOutput,
}
const KINDS: usize = 14;
const ALL: [Kind; KINDS] = [Kind::Device, Kind::Queue, Kind::Allocator, Kind::List, Kind::Fence, Kind::Heap, Kind::Resource, Kind::RootSig, Kind::Pipeline, Kind::CmdSig, Kind::QueryHeap,
    Kind::DxgiDevice, Kind::DxgiAdapter, Kind::DxgiOutput];
/// The call listener's table names, one per kind (agreed with lane X, sites\host.accept.txt).
const LISTEN_NAMES: [&str; KINDS] = ["d3d12_device", "d3d12_queue", "d3d12_allocator", "d3d12_list", "d3d12_fence", "d3d12_heap", "d3d12_resource", "d3d12_root_signature",
    "d3d12_pipeline", "d3d12_command_signature", "d3d12_query_heap", "dxgi_device", "dxgi_adapter", "dxgi_output"];
const NAMES: [&str; KINDS] = ["device", "queue", "allocator", "command list", "fence", "descriptor heap", "resource", "root signature", "pipeline", "command signature", "query heap",
    "DXGI device", "DXGI adapter", "DXGI output"];

// exe: X-112, C-01#3
/// What the game holds: this header, then a zeroed tail, because the game reads and writes the
/// console object's own fields in place. Seen: a device's byte at +0x18 (set: the game asks device
/// methods instead of writing descriptor records itself); a list's packet write pointer at +0x18 and its end
/// at +0x30 (equal, so the game never writes packets into the list itself and always calls the
/// method), and 32 bytes of state the game stores into a list at +0x544.
#[repr(C)]
pub struct Obj {
    vt: *const usize,
    /// The Direct3D 12 object, one reference owned.
    real: *mut c_void,
    refs: AtomicU32,
    kind: Kind,
}

// ponytail: tails sized past the highest field seen (+0x564 on a list); a census of the game's
// in-place accesses per kind at gate 1 replaces these numbers.
// exe: C-01#3
fn layout(k: Kind) -> std::alloc::Layout {
    let tail = match k {
        Kind::Device | Kind::Queue | Kind::List => 0x2000,
        _ => 0x100,
    };
    std::alloc::Layout::from_size_align(PRE + std::mem::size_of::<Obj>() + tail, 16).unwrap()
}

/// Live object counters for the split `Pre` layout (published to `host::meter` once per present).
static LIVE_PIPELINES: AtomicUsize = AtomicUsize::new(0);
static LIVE_PIPELINES_MADE: AtomicUsize = AtomicUsize::new(0);
static LIVE_RESOURCES: AtomicUsize = AtomicUsize::new(0);
static LIVE_LISTS: AtomicUsize = AtomicUsize::new(0);

/// Compiled-pipeline state allocated lazily in `pipeline_made()`. Only the ~3-4% of wrapped
/// `Kind::Pipeline` objects that are actually compiled allocate this; the ~81k parked unbound
/// pipelines stay compact inline inside `Pre`.
struct PipelineMade {
    /// Pipelines made from engine programs: their root signature and where the title's root
    /// arguments go in it (engine.rs).
    engine: Option<(ID3D12RootSignature, Arc<engine::Layout>)>,
    /// Engine pipelines: their fade form (engine.rs Fade), for draws with a screen-door mask.
    fade_form: Option<Arc<engine::Fade>>,
    /// Graphics pipelines: their variants in other target formats (engine.rs Variants).
    variants: Option<Arc<engine::Variants>>,
    /// Compute pipelines: lane D's bounded form (DispatchX in threads, a partial last group).
    bounded: Option<Arc<engine::Bounded>>,
    /// Pipelines: their programs (census).
    programs: Option<String>,
    /// Pipelines made without a real one (a program missing, skip mode): what they lack.
    lacks: Option<programs::Lacks>,
    /// Pipelines: the colour targets the console exports as FP16 (engine user data 0x10e).
    fp16: u32,
}

#[derive(Default)]
pub(crate) struct PipelinePre {
    /// Pipelines: the number gfx gave it (labels; the pipelines file's first_pipeline).
    pub(crate) number: AtomicU64,
    /// Compute pipelines: their group size, x | y << 21 | z << 42 (0: none known).
    pub(crate) threads: AtomicU64,
    /// Pipelines: the game's description's key (`pipelib::game_*_key`), published via `has_game_key`.
    game_key_lo: AtomicU64,
    game_key_hi: AtomicU64,
    /// Graphics pipelines: exact shader-stage combo hash (`0`: none / compute), for background
    /// sibling pre-warming on `first_bind`.
    stage_combo: AtomicU64,
    /// Compiled state, populated once in `pipeline_made()`.
    made: OnceLock<Box<PipelineMade>>,
    /// Pipelines: their colour target formats (PC DXGI_FORMAT values, written once at creation).
    rt_formats: [std::sync::atomic::AtomicU16; 8],
    /// Pipelines (diag): draws whose bound views were logged (the first three).
    views_logged: AtomicU32,
    has_game_key: AtomicBool,
    /// Pipelines: being made on a worker (later.rs).
    pending: AtomicBool,
    /// Pipelines: a list has bound it this run.
    bound: AtomicBool,
    /// Pipelines: queued ahead from `bound_before` (eligible for low-priority fade prebuild).
    ahead: AtomicBool,
}

impl PipelinePre {
    #[inline]
    fn set_game_key(&self, k: u128) {
        self.game_key_lo.store(k as u64, Relaxed);
        self.game_key_hi.store((k >> 64) as u64, Relaxed);
        self.has_game_key.store(true, Release);
    }
    #[inline]
    fn game_key(&self) -> Option<u128> {
        if !self.has_game_key.load(Acquire) {
            return None;
        }
        Some(self.game_key_lo.load(Relaxed) as u128 | ((self.game_key_hi.load(Relaxed) as u128) << 64))
    }
    #[inline]
    fn set_rt_formats(&self, f: [u32; 8]) {
        for (a, v) in self.rt_formats.iter().zip(f) {
            debug_assert!(v <= u16::MAX as u32);
            a.store(v as u16, Relaxed);
        }
    }
    #[inline]
    fn set_stage_combo(&self, combo: u64) {
        self.stage_combo.store(combo, Relaxed);
    }
    #[inline]
    fn stage_combo(&self) -> u64 {
        self.stage_combo.load(Relaxed)
    }
    #[inline]
    fn rt_formats(&self) -> [u32; 8] {
        std::array::from_fn(|i| self.rt_formats[i].load(Relaxed) as u32)
    }
    #[inline]
    pub(crate) fn made(&self) -> Option<&PipelineMade> {
        self.made.get().map(|b| &**b)
    }
}

impl Drop for PipelinePre {
    fn drop(&mut self) {
        LIVE_PIPELINES.fetch_sub(1, Relaxed);
        if self.made.get().is_some() {
            LIVE_PIPELINES_MADE.fetch_sub(1, Relaxed);
        }
    }
}

#[derive(Default)]
pub(crate) struct ResourcePre {
    /// Resources made at a game address (slot 133): that address, told to `mem` at release.
    pub(crate) at: AtomicU64,
    /// Committed card resources: the bytes taken from the title's allocation hook at `at` (0: none).
    hooked: AtomicU64,
    /// Slot-133 textures over game memory kept in place: the bytes of the home gfx registered at `at`.
    own_home: AtomicU64,
    /// Resources laid over several homes (slot 133, `mem::resource_spans`, or O3-swapped PC homes):
    /// `has_parts` keeps the non-split hot path lock-free (`is_split`).
    parts: std::sync::RwLock<Option<Arc<Vec<Part>>>>,
    /// Resources: the game's own description (console layout and flags), for GetDesc.
    game_desc: OnceLock<Box<GameDesc>>,
    /// Immutable PC `D3D12_RESOURCE_DESC`, queried at most once over the resource's lifetime so
    /// view creation, barrier classification, map/unmap, and copy helpers never repeat COM `GetDesc()`.
    pc_desc: OnceLock<Box<D3D12_RESOURCE_DESC>>,
    /// Textures: the layout gfx last moved the whole resource to (slot 146), plus one; 0 unknown.
    /// Read by the present; checked against barriers out of layout 31.
    layout: AtomicU32,
    /// Textures: packed immutable subresource shape `(mips | slices << 6 | planes << 19)` once
    /// registered in `layouts::SUBMITTED` (0: not cached yet), avoiding `SUBMITTED.lock()` per barrier.
    layout_shape: AtomicU32,
    /// Cached `D3D12_RESOURCE_DESC::Flags.0 + 1` (0: uncached) so `list_enhanced_barriers` avoids
    /// repeated `ID3D12Resource::GetDesc()` COM calls on every RT/UAV texture barrier.
    desc_flags: AtomicU32,
    /// Textures `stream` made for a streamed address (slot 133): only stream writes them, and they
    /// stay in the common layout, so the game's barriers on them are dropped (agreed with lane E).
    streamed: AtomicBool,
    has_parts: AtomicBool,
    /// Lock-free filter mirror: true iff this resource has a depth-UAV colour twin in `twin::TWINS`.
    has_twin: AtomicBool,
    /// Lock-free filter mirror: true iff this resource is placed on a `depth_alias` shared heap.
    is_depth_aliased: AtomicBool,
}

impl ResourcePre {
    pub(crate) fn set_parts(&self, ps: Vec<Part>) {
        *self.parts.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(ps));
        self.has_parts.store(true, Release);
    }
    pub(crate) fn take_parts(&self) -> Option<Arc<Vec<Part>>> {
        self.has_parts.store(false, Release);
        self.parts.write().unwrap_or_else(|e| e.into_inner()).take()
    }
    pub(crate) fn parts_arc(&self) -> Option<Arc<Vec<Part>>> {
        if !self.has_parts.load(Acquire) {
            return None;
        }
        self.parts.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
    pub(crate) fn set_game_desc(&self, g: GameDesc) {
        let _ = self.game_desc.set(Box::new(g));
    }
    pub(crate) fn game_desc(&self) -> Option<GameDesc> {
        self.game_desc.get().map(|g| **g)
    }
    #[inline]
    pub(crate) fn pc_desc(&self, real: *mut c_void) -> Option<D3D12_RESOURCE_DESC> {
        if let Some(d) = self.pc_desc.get() {
            return Some(**d);
        }
        if real.is_null() {
            return None;
        }
        let r = unsafe { ID3D12Resource::from_raw_borrowed(&real) }?;
        let d = unsafe { r.GetDesc() };
        let _ = self.pc_desc.set(Box::new(d));
        self.desc_flags.store((d.Flags.0 as u32).wrapping_add(1), Relaxed);
        Some(d)
    }
}

/// Cached immutable PC `D3D12_RESOURCE_DESC` for wrapped game resource `o` (1 atomic load on
/// `ResourcePre` after first touch; falls back to COM `GetDesc()` only for unwrapped resources).
#[inline]
pub(crate) fn pc_desc_of(o: *mut c_void) -> Option<D3D12_RESOURCE_DESC> {
    if o.is_null() {
        return None;
    }
    if let Some(rp) = try_pre_resource(o) {
        return rp.pc_desc(real_of(o));
    }
    unsafe { ID3D12Resource::from_raw_borrowed(&o) }.map(|r| unsafe { r.GetDesc() })
}

impl Drop for ResourcePre {
    fn drop(&mut self) {
        LIVE_RESOURCES.fetch_sub(1, Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct ListPre {
    /// Lists: the game's last compute root signature and pipeline (its object pointers).
    compute_root: AtomicPtr<c_void>,
    /// Lists: the game's last graphics root signature.
    graphics_root: AtomicPtr<c_void>,
    pub(crate) pipeline: AtomicPtr<c_void>,
    /// Lists: the plain real pipeline on the PC list (a pipeline made late is set at its draw).
    pub(crate) pc_pipeline: AtomicPtr<c_void>,
    /// Lists: the variant of the current pipeline on the PC list (null: the pipeline itself).
    variant: AtomicPtr<c_void>,
    /// Lists: what must outlive this list's next submission.
    held: Mutex<Vec<Arc<Held>>>,
    /// Lists: timestamp pages this recording wrote (slot 72).
    stamp_pages: Mutex<Vec<(u64, StampPage)>>,
    /// Lists: submitted since the last reset (a second submit without a reset runs the same
    /// recording again).
    submitted_once: AtomicBool,
    /// Lists: seen to run a recording again without a reset (gate6q). From then on a submission
    /// leaves it a holder until its reset (its holds go with each run).
    reruns: AtomicBool,
    /// Lists: the screen-door fade mask set by slot 142, inverted (0: all ones, no fade).
    fade: AtomicU64,
    /// Lists: the fade form of the current pipeline is on the PC list.
    pub(crate) fade_on: AtomicBool,
    /// Lists: the formats of the colour targets bound.
    rt_formats: [AtomicU32; 8],
    /// Lists (diag): the pipeline and root signature of the last marker.
    marked: AtomicUsize,
    /// Lists: the pipeline or the targets changed since the last draw's format check.
    pub(crate) rt_dirty: AtomicBool,
    /// Lists: the render targets and depth target bound (census: real resource, format, size).
    targets: Mutex<Vec<Target>>,
    /// Lists: the buffers used so far and the state the debug layer holds for each (states.rs).
    pub(crate) bufs: Mutex<states::Bufs>,
    /// Lists: 4-entry lock-free read-state cache `[(real_buf, read_bits); 4]` (`-1` = untracked),
    /// with round-robin eviction (`states_fast_read_next`), targeted invalidation on writes/transitions,
    /// and full clear on close/reset (`states.rs`, WS2.3).
    pub(crate) states_fast_read: [(AtomicUsize, AtomicI32); 4],
    pub(crate) states_fast_read_next: std::sync::atomic::AtomicU8,
    /// Lists: real `ID3D12Resource*` of the currently bound index buffer (0 = none/non-buffer),
    /// fed into `states::read(..., INDEX_BUFFER)` at `DrawIndexedInstanced` and `ExecuteIndirect(DrawIndexed)`.
    pub(crate) bound_ib: AtomicUsize,
    /// Lists in engine runs: the title's root arguments, kept for the draws (engine.rs).
    pub(crate) eng: Mutex<engine::ListState>,
    /// The same for compute.
    pub(crate) ceng: Mutex<engine::ListState>,
    /// Lists: mirrors `ceng.bounded` lock-free so `engine_apply` takes `ceng` once per compute call.
    ceng_bounded: AtomicBool,
    /// Lists: cached `ID3D12GraphicsCommandList7` for the current `real_of(this)` so
    /// `list_enhanced_barriers` avoids `QueryInterface`+`AddRef`+`Release` on every call.
    list7_for: AtomicUsize,
    list7_raw: AtomicPtr<c_void>,
    list7_keep: Mutex<Option<ID3D12GraphicsCommandList7>>,
    /// Lists (diag): the last binding and draw calls (trace.rs).
    pub(crate) trace: trace::Ring,
    /// Lists: the layout this recording's own last texture barrier left each `(game texture, mip)` in.
    own_layouts: Mutex<Vec<(usize, u32, u32)>>,
    /// Lists: per-recording depth-twin read-only `in_step` copy-elision state (`twin.rs`).
    pub(crate) twin_state: twin::ListState,
    /// Lists: per-list accumulator of pipeline draw/dispatch/mesh counts, flushed into `uses` at
    /// list close, reset, execute, and release (`uses.rs`, WS2.1).
    pub(crate) uses: Mutex<uses::ListUses>,
    /// Lists, with the layout model off: the layout this recording's own last whole-texture barrier left.
    whole_layouts: Mutex<Vec<(usize, u32)>>,
    /// Lists: slot 75 (force Z order) is 1.
    forced_z: AtomicBool,
    /// Lists (diag): the game handle of each graphics root table bound (roots 0..8).
    pub(crate) tables: [AtomicU64; 8],
    /// Lists: copies out of a texture's home recorded (slot 62).
    copy_outs: Mutex<Vec<(u64, CopyOut)>>,
    /// Lists: the vertex buffers and draw-constant page (draw.rs).
    draw: Mutex<draw::DrawState>,
    /// Lists: the PC lists of the recording, its waits and value writes, its state (sched.rs).
    pub(crate) sched: Mutex<sched::ListSched>,
    /// Lists: lock-free scheduling state for empty-cut avoidance (`sched.rs`: CLEAN/DIRTY/PENDING_WRITE).
    pub(crate) sched_state: AtomicU8,
    /// Lists: upload buffers of slot 148 (processor address, bytes, buffer) and the last's bytes used.
    uploads: Mutex<(Vec<(usize, usize, ID3D12Resource)>, usize)>,
    /// Lists: the number of the recording that made the list a holder last (`holding`; 0: none
    /// yet). No two recordings of any list share a number.
    recording: AtomicU64,
}

impl ListPre {
    #[inline]
    fn set_rt_formats(&self, f: [u32; 8]) {
        for (a, v) in self.rt_formats.iter().zip(f) {
            a.store(v, Relaxed);
        }
    }
    #[inline]
    pub(crate) fn rt_formats(&self) -> [u32; 8] {
        std::array::from_fn(|i| self.rt_formats[i].load(Relaxed))
    }
}

impl Drop for ListPre {
    fn drop(&mut self) {
        self.uses.get_mut().unwrap_or_else(|e| e.into_inner()).flush();
        LIVE_LISTS.fetch_sub(1, Relaxed);
    }
}

#[inline]
pub(crate) fn record_use(list: *mut c_void, what: uses::Use) {
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    let n = if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) } as usize;
    lp.uses.lock().unwrap_or_else(|e| e.into_inner()).record(n, what);
}

#[inline]
fn flush_uses(list: *mut c_void) {
    pre_list(list).uses.lock().unwrap_or_else(|e| e.into_inner()).flush();
}

#[inline]
pub(crate) fn invalidate_twin_state(list: *mut c_void, real: usize) {
    let ts = &pre_list(list).twin_state;
    ts.invalidate(real);
    ts.clear_dsw_leave(real);
}

#[inline]
pub(crate) fn clear_twin_dsw_leave(list: *mut c_void, real: usize) {
    pre_list(list).twin_state.clear_dsw_leave(real);
}

#[inline]
pub(crate) fn clear_twin_dsw_leaves(list: *mut c_void) {
    pre_list(list).twin_state.clear_all_dsw_leaves();
}

#[derive(Default)]
pub(crate) struct QueuePre {
    /// Queues: our fence, signalled after each of the game's submissions, and what waits on it.
    pub(crate) fence: OnceLock<ID3D12Fence>,
    pub(crate) signalled: AtomicU64,
    waiting: Mutex<Vec<(u64, Arc<Held>)>>,
    /// Queues: submitted timestamp pages, by queue fence value.
    stamp_pages: Mutex<Vec<(u64, StampPage)>>,
    /// Queues: fences this queue waits on before its next execute (`wait_before_next_submits`).
    waits: Mutex<Vec<(ID3D12Fence, u64)>>,
    /// Queues: the timestamps that time each submission (lane A's meter).
    stamps: Mutex<Option<stamps::Stamps>>,
    /// Queues: submitted copies out of a texture's home, by queue fence value.
    copy_outs: Mutex<Vec<(u64, CopyOut)>>,
}

#[derive(Default)]
struct RootSigPre {
    /// Root signatures: a hash of the blob (pipeline records and labels).
    root_key: OnceLock<u64>,
    /// Root signatures: where our parameters are (roots.rs).
    root: OnceLock<roots::RootInfo>,
    /// Root signatures: the console's places of the title's parameters (places.rs).
    places: OnceLock<Arc<places::Places>>,
}

#[derive(Default)]
struct HeapPre {
    /// Heaps: the game address of a placed view heap (0: an ordinary heap).
    placed: AtomicUsize,
    /// Ordinary heaps: the memory of the game's processor handles (X-548; 0: none).
    shadow: AtomicUsize,
}

#[derive(Default)]
struct FencePre {
    /// Fences: the cell the game reads the completed value from (slot 12), kept current.
    cell: OnceLock<usize>,
}

#[derive(Default)]
pub(crate) struct CmdSigPre {
    /// Command signatures: their shape (indirect.rs) plus one, and their stride above.
    pub(crate) sig: AtomicU64,
}

enum PreKind {
    None,
    List(Box<ListPre>),
    Queue(Box<QueuePre>),
    RootSig(Box<RootSigPre>),
    Pipeline(PipelinePre),
    Resource(ResourcePre),
    Heap(HeapPre),
    Fence(FencePre),
    CmdSig(CmdSigPre),
}

/// Our own state for an object, kept just before the pointer the game holds (the game only
/// reaches forward from it). Kind-specific state lives in `PreKind` so the ~84k wrapped pipelines
/// and resources do not each embed a ~4.5 KiB command-list state block.
#[repr(C, align(16))]
struct Pre {
    /// Lists: in `OPEN_LISTS` (holds releases and card marks): set at its first recorded call
    /// since its creation or reset (`victory_list_record`), cleared at its reset and at its
    /// submission (unless it `reruns`).
    /// MUST stay a direct top-level field of `Pre`: `victory_list_record` reads it directly via
    /// `cmp byte ptr [rcx - (PRE - offset_of!(Pre, holder))], 0`.
    holder: AtomicBool,
    inner: PreKind,
}

impl Pre {
    fn new(kind: Kind) -> Self {
        let inner = match kind {
            Kind::List => {
                LIVE_LISTS.fetch_add(1, Relaxed);
                PreKind::List(Box::default())
            }
            Kind::Queue => PreKind::Queue(Box::default()),
            Kind::RootSig => PreKind::RootSig(Box::default()),
            Kind::Pipeline => {
                LIVE_PIPELINES.fetch_add(1, Relaxed);
                PreKind::Pipeline(PipelinePre::default())
            }
            Kind::Resource => {
                LIVE_RESOURCES.fetch_add(1, Relaxed);
                PreKind::Resource(ResourcePre::default())
            }
            Kind::Heap => PreKind::Heap(HeapPre::default()),
            Kind::Fence => PreKind::Fence(FencePre::default()),
            Kind::CmdSig => PreKind::CmdSig(CmdSigPre::default()),
            Kind::Device | Kind::Allocator | Kind::QueryHeap | Kind::DxgiDevice | Kind::DxgiAdapter | Kind::DxgiOutput => PreKind::None,
        };
        Pre { holder: AtomicBool::new(false), inner }
    }
}

const PRE: usize = std::mem::size_of::<Pre>();
const _: () = {
    assert!(std::mem::align_of::<Pre>() == 16);
    assert!(PRE % 16 == 0);
    assert!(PRE <= 128);
};

#[inline]
fn pre<'a>(o: *mut c_void) -> &'a Pre {
    unsafe { &*((o as *const u8).sub(PRE) as *const Pre) }
}
#[inline]
pub(crate) fn pre_list<'a>(o: *mut c_void) -> &'a ListPre {
    match &pre(o).inner {
        PreKind::List(p) => p,
        _ => panic!("gfx: pre_list on non-List object (kind {:?})", kind_of(o)),
    }
}
#[inline]
pub(crate) fn pre_queue<'a>(o: *mut c_void) -> &'a QueuePre {
    match &pre(o).inner {
        PreKind::Queue(p) => p,
        _ => panic!("gfx: pre_queue on non-Queue object (kind {:?})", kind_of(o)),
    }
}
#[inline]
pub(crate) fn pre_pipeline<'a>(o: *mut c_void) -> &'a PipelinePre {
    match &pre(o).inner {
        PreKind::Pipeline(p) => p,
        _ => panic!("gfx: pre_pipeline on non-Pipeline object (kind {:?})", kind_of(o)),
    }
}
#[inline]
pub(crate) fn try_pre_pipeline<'a>(o: *mut c_void) -> Option<&'a PipelinePre> {
    if o.is_null() {
        return None;
    }
    match &pre(o).inner {
        PreKind::Pipeline(p) => Some(p),
        _ => None,
    }
}
#[inline]
pub(crate) fn pre_resource<'a>(o: *mut c_void) -> &'a ResourcePre {
    match &pre(o).inner {
        PreKind::Resource(p) => p,
        _ => panic!("gfx: pre_resource on non-Resource object (kind {:?})", kind_of(o)),
    }
}
#[inline]
pub(crate) fn try_pre_resource<'a>(o: *mut c_void) -> Option<&'a ResourcePre> {
    if o.is_null() {
        return None;
    }
    match &pre(o).inner {
        PreKind::Resource(p) => Some(p),
        _ => None,
    }
}
#[inline]
fn pre_root<'a>(o: *mut c_void) -> &'a RootSigPre {
    match &pre(o).inner {
        PreKind::RootSig(p) => p,
        _ => panic!("gfx: pre_root on non-RootSig object (kind {:?})", kind_of(o)),
    }
}
#[inline]
fn try_pre_root<'a>(o: *mut c_void) -> Option<&'a RootSigPre> {
    if o.is_null() {
        return None;
    }
    match &pre(o).inner {
        PreKind::RootSig(p) => Some(p),
        _ => None,
    }
}
#[inline]
fn pre_heap<'a>(o: *mut c_void) -> &'a HeapPre {
    match &pre(o).inner {
        PreKind::Heap(p) => p,
        _ => panic!("gfx: pre_heap on non-Heap object (kind {:?})", kind_of(o)),
    }
}
#[inline]
fn pre_fence<'a>(o: *mut c_void) -> &'a FencePre {
    match &pre(o).inner {
        PreKind::Fence(p) => p,
        _ => panic!("gfx: pre_fence on non-Fence object (kind {:?})", kind_of(o)),
    }
}
#[inline]
pub(crate) fn pre_cmdsig<'a>(o: *mut c_void) -> &'a CmdSigPre {
    match &pre(o).inner {
        PreKind::CmdSig(p) => p,
        _ => panic!("gfx: pre_cmdsig on non-CmdSig object (kind {:?})", kind_of(o)),
    }
}

fn wrap(kind: Kind, real: impl Interface) -> *mut Obj {
    wrap_raw(kind, real.into_raw())
}

/// Lane B's object census (`VICTORY_CENSUS_OBJECTS=1`): what the game reads and writes in our
/// objects' tails is watched from this offset of the game's pointer. Not from +0x18, where the
/// tail starts: the watched part begins on a page, and the game's pointer and `Pre` stay 16-byte
/// aligned only with the boundary at +0x20, so the tail's first 8 bytes go unwatched (the
/// device's byte there is gfx's own, X-112).
const CENSUS_SHOWN: usize = 0x20;

fn wrap_raw(kind: Kind, real: *mut c_void) -> *mut Obj {
    unsafe {
        let lay = layout(kind);
        let base = match mem::census::object(LISTEN_NAMES[kind as usize], PRE + CENSUS_SHOWN, CENSUS_SHOWN, lay.size() - PRE - CENSUS_SHOWN) {
            Some(b) => b,
            None => std::alloc::alloc_zeroed(lay),
        };
        if base.is_null() {
            std::alloc::handle_alloc_error(lay);
        }
        (base as *mut Pre).write(Pre::new(kind));
        let p = base.add(PRE) as *mut Obj;
        p.write(Obj { vt: table(kind), real, refs: AtomicU32::new(1), kind });
        p
    }
}

/// Write a new object to the game's out pointer, or hand back the failure.
/// A failing HRESULT gfx hands the game: counted, and logged once per site (the game may read a
/// failure as a lost device: gate5j).
macro_rules! failed {
    ($hr:expr) => {
        crate::handed($hr, concat!(file!(), ":", line!()))
    };
}
pub(crate) use failed;
static HANDED_FAILURES: host::Counter = host::Counter::new("gfx: failing HRESULTs handed to the game (each site logged once)");
pub(crate) fn handed(hr: HRESULT, site: &'static str) -> HRESULT {
    if hr.is_err() {
        HANDED_FAILURES.hit();
        static SEEN: Mutex<Option<std::collections::HashSet<&'static str>>> = Mutex::new(None);
        if SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(site) {
            host::log!("gfx: a failing HRESULT {hr:?} handed to the game at {site} (present {})", host::meter::presents());
        }
    }
    hr
}

unsafe fn give<T: Interface>(kind: Kind, r: windows::core::Result<T>, out: *mut *mut c_void, what: &str) -> HRESULT {
    match r {
        Ok(t) => {
            unsafe { *out = wrap(kind, t) as *mut c_void };
            S_OK
        }
        Err(e) => {
            host::log!("gfx: {what} failed: {e}");
            failed!(e.code())
        }
    }
}

/// A legacy transition of the whole of `real` on the PC list `(v, r)`.
pub(crate) unsafe fn legacy_transition(v: &<List as Interface>::Vtable, r: *mut c_void, real: *mut c_void, before: i32, after: i32) {
    let b = [0usize, real as usize, 0xffff_ffff | (before as u32 as usize) << 32, after as u32 as usize];
    unsafe { (v.ResourceBarrier)(r, 1, b.as_ptr() as *const D3D12_RESOURCE_BARRIER) }
}

/// The real object behind one of ours, with its table. Null stays null.
unsafe fn pc<T: Interface>(p: *mut c_void) -> (&'static T::Vtable, *mut c_void) {
    unsafe {
        let raw = (*(p as *const Obj)).real;
        (&**(raw as *const *const T::Vtable), raw)
    }
}
pub(crate) fn real_of(p: *mut c_void) -> *mut c_void {
    // Atomic: a pipeline made on a worker gets its real object after the game holds it.
    if p.is_null() { p } else { unsafe { AtomicPtr::from_ptr(&raw mut (*(p as *mut Obj)).real).load(Acquire) } }
}
unsafe fn typed<'a, T: Interface>(p: *mut c_void) -> &'a T {
    unsafe { T::from_raw_borrowed(&(*(p as *const Obj)).real).unwrap() }
}
pub(crate) fn kind_of(p: *mut c_void) -> Option<Kind> {
    (!p.is_null()).then(|| unsafe { (*(p as *const Obj)).kind })
}

// --- The public interface for `rt` and `stream` (and `mem`, handed the device). -------------

static DEVICE: AtomicPtr<Obj> = AtomicPtr::new(std::ptr::null_mut());
static DIRECT_QUEUE: AtomicPtr<Obj> = AtomicPtr::new(std::ptr::null_mut());

/// The real device, once the game has made it.
/// The real device, once made (it may be before the game's own device creation).
pub fn device() -> Option<ID3D12Device> {
    REAL_DEVICE.get().cloned()
}
/// Raw pointer of the real device without COM `AddRef`/`Release` (0 before device creation).
#[inline]
pub(crate) fn device_raw() -> usize {
    REAL_DEVICE.get().map_or(0, |d| d.as_raw() as usize)
}
/// The real direct queue: the first direct queue the game made.
pub fn direct_queue() -> Option<ID3D12CommandQueue> {
    let p = DIRECT_QUEUE.load(Acquire);
    (!p.is_null()).then(|| unsafe { typed::<ID3D12CommandQueue>(p as *mut c_void).clone() })
}
/// The real list behind a list the game holds (the pointer the game passes, e.g. to the builder).
/// `None` if the pointer is not one of our lists.
///
/// `game_list` must be null or an object pointer the game got from us.
pub fn real_list(game_list: *mut c_void) -> Option<ID3D12GraphicsCommandList> {
    if kind_of(game_list) != Some(Kind::List) {
        return None;
    }
    sched::before_work(game_list);
    Some(unsafe { typed::<ID3D12GraphicsCommandList>(game_list).clone() })
}
/// For `rt`: the real device as `ID3D12Device5`, behind the game's device pointer (null or ours).
pub fn real_device5(game_device: *mut c_void) -> Option<ID3D12Device5> {
    (kind_of(game_device) == Some(Kind::Device)).then(|| unsafe { typed::<ID3D12Device>(game_device) }.cast().ok()).flatten()
}
/// For `rt`: the real list as `ID3D12GraphicsCommandList4`, behind a game list pointer (null or ours).
/// `rt` records on it, past the list table's recording slots: the list holds releases from here as
/// from its first recorded call (a list whose first call was a build held nothing, so a buffer the
/// build names, retired by a later build, could be let go before the list ran).
pub fn real_list4(game_list: *mut c_void) -> Option<ID3D12GraphicsCommandList4> {
    if kind_of(game_list) != Some(Kind::List) {
        return None;
    }
    sched::before_work(game_list);
    let l = unsafe { typed::<ID3D12GraphicsCommandList>(game_list) }.cast().ok();
    if l.is_some() {
        holding(game_list);
    }
    l
}
/// For `rt`, after `real_list4`: the number of the list's recording now, which no other recording
/// of this or any list has (0: not a list of ours). What is released after the lists recorded so
/// far (`release_after_recorded`) outlives the whole of this recording, so a buffer handed over
/// in it may serve the recording's later calls too; under another number it may not.
pub fn list_recording(game_list: *mut c_void) -> u64 {
    if kind_of(game_list) != Some(Kind::List) {
        return 0;
    }
    pre_list(game_list).recording.load(Relaxed)
}
/// For `rt`, after it set its own compute state on a game list: put back the game's last compute
/// root signature and pipeline. (Its compute root arguments join this when gfx writes those slots.)
pub fn restore_compute(game_list: *mut c_void) {
    if kind_of(game_list) != Some(Kind::List) {
        host::stop!("gfx: restore_compute on something that is not one of our lists", return);
    }
    let p = pre_list(game_list);
    p.ceng.lock().unwrap().new_pc_list();
    let (root, pipe) = (p.compute_root.load(Relaxed), p.pipeline.load(Relaxed));
    unsafe {
        let (v, r) = pc::<List>(game_list);
        if !root.is_null() {
            (v.SetComputeRootSignature)(r, real_of(root));
        }
        if !real_of(pipe).is_null() {
            (v.SetPipelineState)(r, real_of(pipe));
        }
    }
}

/// Things to release once the card is past every list recorded so far (`release_after_recorded`):
/// card objects, then an action that gives their memory back (run after the objects go).
struct Held {
    objs: Vec<windows::core::IUnknown>,
    /// Shared-area / `depth_alias` real resource pointers unregistered on GPU completion *before*
    /// `objs` releases their COM refs (eliminating ABA pointer reuse while still guaranteeing
    /// retired `ID3D12Heap`s drop *after* `objs` drops the placed `ID3D12Resource`s).
    alias_reals: Vec<usize>,
    then: Option<Box<dyn FnOnce() + Send>>,
}
// SAFETY: `objs` holds free-threaded D3D12 COM references and `then` is `Send`; neither field is
// mutated or invoked through `&Held` — only `Drop` (`&mut self` after the last `Arc` drops)
// releases `objs` and executes `then` once on a single thread.
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

/// Deferred releases let go, and card marks passed: set beside `HELD` and the marks made, they
/// show whether held memory comes back (a list that recorded and is never submitted holds every
/// release and mark made after its first recorded call).
pub static RELEASED: host::Counter = host::Counter::new("gfx: resources released at a fence (of those held for release)");
pub static MARKS_MADE: host::Counter = host::Counter::new("gfx: card marks made (stream's tile and window runs wait for them)");
pub static MARKS_PASSED: host::Counter = host::Counter::new("gfx: card marks passed (every list and queue before them has run)");

impl Drop for Held {
    fn drop(&mut self) {
        let mut retired_heaps: Vec<ID3D12Heap> = Vec::new();
        for real in self.alias_reals.drain(..) {
            shared_area_remove(real);
            retired_heaps.extend(depth_alias::on_resource_released(real));
        }
        RELEASED.add(self.objs.len() as u64);
        self.objs.clear();
        drop(retired_heaps);
        if let Some(f) = self.then.take() {
            f();
        }
    }
}

/// A point in the card's work: passed once everything recorded or given to a queue before it
/// has run (`card_mark`).
#[derive(Clone)]
pub struct CardMark(Arc<AtomicBool>);

impl CardMark {
    pub fn passed(&self) -> bool {
        self.0.load(Acquire)
    }
}

/// A mark now: for memory a list may reach through something other than a held object (tile
/// runs remapped to another texture).
pub fn card_mark() -> CardMark {
    MARKS_MADE.hit();
    let done = Arc::new(AtomicBool::new(false));
    MARKS.lock().unwrap_or_else(|e| e.into_inner()).push_back((std::time::Instant::now(), done.clone()));
    let d = done.clone();
    release_later(Vec::new(), Some(Box::new(move || {
        MARKS_PASSED.hit();
        d.store(true, Release)
    })));
    CardMark(done)
}

/// Marks made, oldest first, for the age of the oldest not passed (passed ones leave from the
/// front when it is read).
static MARKS: Mutex<std::collections::VecDeque<(std::time::Instant, Arc<AtomicBool>)>> = Mutex::new(std::collections::VecDeque::new());

/// Seconds since the oldest card mark not passed was made (0 with none): a mark that never
/// passes is a list of the game's that recorded and was never submitted (it holds every mark).
pub fn oldest_unpassed_mark_secs() -> f64 {
    let mut m = MARKS.lock().unwrap_or_else(|e| e.into_inner());
    while m.front().is_some_and(|x| x.1.load(Acquire)) {
        m.pop_front();
    }
    m.front().map_or(0.0, |x| x.0.elapsed().as_secs_f64())
}

/// A mark that passes when its passer is called: for tests of what waits for marks (stream's
/// retire queues), with no list of the game's to hold it.
#[doc(hidden)]
pub fn card_mark_until() -> (CardMark, impl FnOnce()) {
    let done = Arc::new(AtomicBool::new(false));
    let d = done.clone();
    (CardMark(done), move || d.store(true, Release))
}

/// The lists that hold releases and card marks: those that recorded a call since their creation
/// or reset and are not yet submitted, and those seen to run again without a reset (until their
/// reset). A list made or reset and idle references nothing on the card, so it holds nothing
/// (run 21b: the game keeps about 600 such lists). At each submission a list's holds go to the
/// queue with that run.
static OPEN_LISTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static QUEUES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
pub static HELD: host::Counter = host::Counter::new("gfx: resources held for release at a fence");

/// Hand gfx resources that must outlive every list recorded so far. They are released when every
/// list made or reset before this call has been submitted and completed, and every queue has
/// finished what it was given before this call. Nothing is waited for.
/// A resource the list's recording uses: held until the list's submission completes.
pub(crate) fn hold_with_list(list: *mut c_void, r: ID3D12Resource) {
    HELD.hit();
    pre_list(list).held.lock().unwrap().push(Arc::new(Held { objs: vec![r.into()], alias_reals: Vec::new(), then: None }));
}

/// The one deferred release for card memory (rt's retired structures, stream's dropped
/// textures and copies, mem's replaced homes, gfx's released objects): the objects are released
/// when every list that had recorded before this call (since its creation or reset) has been
/// submitted and completed (or discarded), every list that runs again without a reset has run
/// once more or been reset, and every queue has finished what it was given before this call.
/// The cost is one push for each such list and each busy queue.
pub fn release_after_recorded<T: Into<windows::core::IUnknown>>(items: Vec<T>) {
    if items.is_empty() {
        return;
    }
    release_later(items.into_iter().map(Into::into).collect(), None);
}

/// `release_after_recorded`, then `then` (memory given back once the objects over it are gone).
pub fn release_after_recorded_then<T: Into<windows::core::IUnknown>>(items: Vec<T>, then: Box<dyn FnOnce() + Send>) {
    release_later(items.into_iter().map(Into::into).collect(), Some(then));
}

/// Background COM release worker so `IUnknown::Release()` (`D3DKMTDestroyAllocation2`) never runs
/// under `QUEUES` / `waiting` locks or on the game's render-submit thread.
struct HeldDropper {
    queue: Mutex<HeldDropQueue>,
    cv: Condvar,
}

struct HeldDropQueue {
    items: Vec<Arc<Held>>,
    in_flight: usize,
}

static HELD_DROPPER: OnceLock<Arc<HeldDropper>> = OnceLock::new();

fn held_dropper() -> &'static Arc<HeldDropper> {
    HELD_DROPPER.get_or_init(|| {
        let d = Arc::new(HeldDropper {
            queue: Mutex::new(HeldDropQueue { items: Vec::new(), in_flight: 0 }),
            cv: Condvar::new(),
        });
        let worker = Arc::clone(&d);
        let _ = std::thread::Builder::new().name("gfx-dropper".into()).spawn(move || {
            loop {
                let batch = {
                    let mut g = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                    while g.items.is_empty() {
                        g = worker.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    let batch = std::mem::take(&mut g.items);
                    g.in_flight += batch.len();
                    batch
                };
                let n = batch.len();
                drop(batch);
                let mut g = worker.queue.lock().unwrap_or_else(|e| e.into_inner());
                g.in_flight -= n;
                if g.items.is_empty() && g.in_flight == 0 {
                    worker.cv.notify_all();
                }
            }
        });
        d
    })
}

impl HeldDropper {
    fn push_one(&self, h: Arc<Held>) {
        let mut g = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        g.items.push(h);
        self.cv.notify_one();
    }

    fn push_batch(&self, batch: Vec<Arc<Held>>) {
        let mut g = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        g.items.extend(batch);
        self.cv.notify_one();
    }

    #[cfg(test)]
    fn flush(&self) {
        let mut g = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        while !g.items.is_empty() || g.in_flight > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(test)]
pub(crate) fn flush_dropper() {
    if let Some(d) = HELD_DROPPER.get() {
        d.flush();
    }
}

/// Drop fence-completed `Held` entries outside all `gfx` locks: pure callbacks (`objs.is_empty()`,
/// such as `CardMark`) run inline with zero latency, while COM resource releases are handed to the
/// background `gfx-dropper` thread in one batch.
fn drop_held_batch(items: Vec<Arc<Held>>) {
    if items.is_empty() {
        return;
    }
    let mut offload: Vec<Arc<Held>> = Vec::new();
    for h in items {
        if !h.objs.is_empty() {
            offload.push(h);
        }
    }
    if !offload.is_empty() {
        held_dropper().push_batch(offload);
    }
}

fn release_later(objs: Vec<windows::core::IUnknown>, then: Option<Box<dyn FnOnce() + Send>>) {
    release_later_with_alias(objs, Vec::new(), then);
}

fn release_later_with_alias(objs: Vec<windows::core::IUnknown>, alias_reals: Vec<usize>, then: Option<Box<dyn FnOnce() + Send>>) {
    HELD.add(objs.len() as u64);
    let h = Arc::new(Held { objs, alias_reals, then });
    for &l in OPEN_LISTS.lock().unwrap().iter() {
        pre_list(l as *mut c_void).held.lock().unwrap().push(h.clone());
    }
    for &q in QUEUES.lock().unwrap().iter() {
        let p = pre_queue(q as *mut c_void);
        let last = p.signalled.load(Acquire);
        if unsafe { p.fence.get().unwrap().GetCompletedValue() } < last {
            p.waiting.lock().unwrap().push((last, h.clone()));
        }
    }
    if !h.objs.is_empty() || !h.alias_reals.is_empty() {
        held_dropper().push_one(h);
    }
}

/// Let go of what every queue has finished with.
///
/// Only extracts completed `Arc<Held>` handles under `QUEUES` and per-queue `waiting` locks;
/// never drops COM objects while holding any lock (avoids blocking `wait_before_next_submits` and
/// the game's render-submit thread during `IUnknown::Release`).
fn drain() {
    deliver_all();
    let mut ready: Vec<Arc<Held>> = Vec::new();
    {
        let qs = QUEUES.lock().unwrap();
        for &q in qs.iter() {
            let p = pre_queue(q as *mut c_void);
            let mut waiting = p.waiting.lock().unwrap();
            if !waiting.is_empty() {
                let done = unsafe { p.fence.get().unwrap().GetCompletedValue() };
                let mut i = 0;
                while i < waiting.len() {
                    if waiting[i].0 <= done {
                        ready.push(waiting.swap_remove(i).1);
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }
    drop_held_batch(ready);
}

/// A use of a GPU address in the streaming window, told to `stream` before the address's home
/// is looked up (lane E): a bound buffer range, or a texture made over an address with the
/// game's resource description (D3D12_RESOURCE_DESC1, X-212).
#[derive(Clone, Copy, Debug)]
pub enum GpuUse {
    Buffer { va: u64, len: u64 },
    Texture { va: u64, desc: D3D12_RESOURCE_DESC1, min_mip: u32 },
}
static GPU_USE: OnceLock<(u64, u64, fn(GpuUse))> = OnceLock::new();

/// `stream` registers the streaming GPU window [lo, hi) once; gfx calls `f` for uses inside it.
// ponytail: registration only; the calls come with the views-at-an-address and root-binding slots.
pub fn on_gpu_use(lo: u64, hi: u64, f: fn(GpuUse)) {
    if GPU_USE.set((lo, hi, f)).is_err() {
        host::stop!("gfx: on_gpu_use registered twice", return);
    }
}

/// `stream`'s part of a submission: called on the game's thread at the start of every submission of
/// the game's lists, before any of gfx's locks is taken. Work `stream` still holds for bytes that
/// arrived before this moment is recorded there (and its fence asked through
/// `wait_before_next_submits`) before the call returns, so the lists read those bytes.
pub fn before_submits(f: fn()) {
    if BEFORE_SUBMITS.set(f).is_err() {
        host::stop!("gfx: before_submits registered twice", return);
    }
}
static BEFORE_SUBMITS: OnceLock<fn()> = OnceLock::new();

/// `stream`'s bracket around one `queue_page_mappings` (`map_regions`) call (`true` on entry,
/// `false` on exit) so all pool events of one page-mapping call can flush their tile mappings
/// together instead of waking the copy-queue submitter on each pool event.
pub fn on_page_batch(f: fn(bool)) {
    if ON_PAGE_BATCH.set(f).is_err() {
        host::stop!("gfx: on_page_batch registered twice", return);
    }
}
static ON_PAGE_BATCH: OnceLock<fn(bool)> = OnceLock::new();

/// Every queue waits for `fence` to reach `value` at its next execute, before the game's lists
/// (stream's texture uploads on its own queue). Nothing on the processor waits. A fence's
/// values only grow, so each queue keeps one wait per fence, at the largest value asked.
pub fn wait_before_next_submits(fence: &ID3D12Fence, value: u64) {
    for &q in QUEUES.lock().unwrap().iter() {
        let mut w = pre_queue(q as *mut c_void).waits.lock().unwrap();
        match w.iter_mut().find(|(f, _)| f == fence) {
            Some((_, v)) => *v = (*v).max(value),
            None => w.push((fence.clone(), value)),
        }
    }
}

/// Wait for all work submitted so far on every live queue to finish on the GPU (outside `QUEUES`
/// lock), used by O3 promotion and demotion before reading/uploading buffer bytes or remaking views.
/// Strictly checks wait status, fence completion, and device-removed state (`u64::MAX`) — never
/// silently carries on after a timeout.
pub(crate) fn wait_submitted_queues() -> Result<(), String> {
    let waits: Vec<(ID3D12Fence, u64)> = {
        let qs = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for &q in qs.iter() {
            let p = pre_queue(q as *mut c_void);
            let target = p.signalled.load(Acquire);
            if target == 0 {
                continue;
            }
            let Some(fence) = p.fence.get() else { continue };
            let done = unsafe { fence.GetCompletedValue() };
            if done == u64::MAX {
                let reason = device().map(|d| unsafe { d.GetDeviceRemovedReason() });
                return Err(format!("wait_submitted_queues: device removed (completed=MAX, target={target}, reason={reason:?})"));
            }
            if done < target {
                out.push((fence.clone(), target));
            }
        }
        out
    };
    if waits.is_empty() {
        return Ok(());
    }
    let ev = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }
        .map_err(|e| format!("wait_submitted_queues: CreateEventW failed: {e}"))?;
    let mut err: Option<String> = None;
    for (fence, target) in waits {
        let done = unsafe { fence.GetCompletedValue() };
        if done == u64::MAX {
            let reason = device().map(|d| unsafe { d.GetDeviceRemovedReason() });
            err = Some(format!("wait_submitted_queues: device removed (completed=MAX, target={target}, reason={reason:?})"));
            break;
        }
        if done < target {
            if let Err(e) = unsafe { fence.SetEventOnCompletion(target, ev) } {
                err = Some(format!("wait_submitted_queues: SetEventOnCompletion({target}) failed: {e}"));
                break;
            }
            let w = unsafe { windows::Win32::System::Threading::WaitForSingleObject(ev, 5000) };
            let after = unsafe { fence.GetCompletedValue() };
            if w != windows::Win32::Foundation::WAIT_OBJECT_0 || after == u64::MAX || after < target {
                let reason = device().map(|d| unsafe { d.GetDeviceRemovedReason() });
                err = Some(format!(
                    "wait_submitted_queues: fence wait failed (wait={w:?}, completed={after}, target={target}, reason={reason:?})"
                ));
                break;
            }
        }
    }
    let _ = unsafe { CloseHandle(ev) };
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

pub(crate) fn track_gfx_home_raw(raw: usize) {
    GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(raw);
}

pub(crate) fn untrack_gfx_home_raw(raw: usize) {
    if let Some(s) = GFX_HOMES.write().unwrap().as_mut() {
        s.remove(&raw);
    }
    shared_area_remove(raw);
}

pub(crate) fn release_extra_obj_ref(o: *mut Obj) {
    unsafe { release(o as *mut c_void) };
}

/// Replay a saved O3 buffer descriptor slot over the range's current `mem` home.
pub(crate) fn replay_o3_view(game: usize, saved: o3::SavedView) {
    let dev = DEVICE.load(Acquire);
    if dev.is_null() {
        return;
    }
    // Verify the descriptor handle still belongs to the live view table or a live CPU heap.
    let live = views::get().is_some_and(|v| v.game_slot(game).is_some()) || in_heaps(game).is_some();
    if !live {
        return;
    }
    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: game };
    const _: () = assert!(std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() == 40);
    const _: () = assert!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
    match saved {
        o3::SavedView::Srv { base_va, view_va, buf_len, mut desc } => {
            let shift = view_va.saturating_sub(base_va);
            let r = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: buf_len.saturating_sub(shift),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            unsafe { desc.Anonymous.Buffer.FirstElement = 0 };
            let mut packed = [0u64; 6];
            unsafe {
                std::ptr::copy_nonoverlapping(&desc as *const _ as *const u8, packed.as_mut_ptr() as *mut u8, 40);
                packed[5] = view_va;
                dev_view_at(dev as *mut c_void, &r, packed.as_ptr() as *const D3D12_SHADER_RESOURCE_VIEW_DESC, h);
            }
        }
        o3::SavedView::Uav { base_va, view_va, buf_len, mut desc } => {
            let shift = view_va.saturating_sub(base_va);
            let r = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: buf_len.saturating_sub(shift),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            unsafe { desc.Anonymous.Buffer.FirstElement = 0 };
            let mut packed = [0u64; 6];
            unsafe {
                std::ptr::copy_nonoverlapping(&desc as *const _ as *const u8, packed.as_mut_ptr() as *mut u8, 40);
                packed[5] = view_va;
                dev_uav_at(dev as *mut c_void, &r, packed.as_ptr() as *const D3D12_UNORDERED_ACCESS_VIEW_DESC, h);
            }
        }
        o3::SavedView::Cbv { va, bytes } => {
            let d = (va, bytes);
            unsafe { dev_create_cbv(dev as *mut c_void, &d, h) };
        }
    }
}

/// The real resource behind a resource the game holds.
///
/// `game_resource` must be null or an object pointer the game got from us.
pub fn real_resource(game_resource: *mut c_void) -> Option<ID3D12Resource> {
    if let Some(ps) = try_pre_resource(game_resource).and_then(|r| r.parts_arc()) {
        if ps.len() > 1 || ps[0].res_off != 0 {
            host::stop!("gfx: real_resource of a resource that is a part of a real one (ask gfx by offset)", return Some(ps[0].res.clone()));
        }
    }
    (kind_of(game_resource) == Some(Kind::Resource)).then(|| unsafe { typed::<ID3D12Resource>(game_resource).clone() })
}

// --- The tables. ----------------------------------------------------------------------------

const SLOTS: usize = 256;

/// A slot nobody has written: answered 0 (S_OK, a null object, nothing done), counted and
/// logged once by its name (`VICTORY_STRICT=1`: a stop, PLAN rule 7).
unsafe extern "system" fn unwritten<const K: usize, const S: usize>() -> usize {
    host::go_on(&format!("gfx: {} slot {} is not written (answered 0)", NAMES[K], S));
    0
}
macro_rules! row {
    ($k:literal, $h:literal) => {
        [
            unwritten::<$k, { $h * 16 }> as *const () as usize, unwritten::<$k, { $h * 16 + 1 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 2 }> as *const () as usize, unwritten::<$k, { $h * 16 + 3 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 4 }> as *const () as usize, unwritten::<$k, { $h * 16 + 5 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 6 }> as *const () as usize, unwritten::<$k, { $h * 16 + 7 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 8 }> as *const () as usize, unwritten::<$k, { $h * 16 + 9 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 10 }> as *const () as usize, unwritten::<$k, { $h * 16 + 11 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 12 }> as *const () as usize, unwritten::<$k, { $h * 16 + 13 }> as *const () as usize,
            unwritten::<$k, { $h * 16 + 14 }> as *const () as usize, unwritten::<$k, { $h * 16 + 15 }> as *const () as usize,
        ]
    };
}
macro_rules! stops {
    ($k:literal) => {
        [row!($k, 0), row!($k, 1), row!($k, 2), row!($k, 3), row!($k, 4), row!($k, 5), row!($k, 6), row!($k, 7),
         row!($k, 8), row!($k, 9), row!($k, 10), row!($k, 11), row!($k, 12), row!($k, 13), row!($k, 14), row!($k, 15)]
        .concat()
    };
}

static TABLES: OnceLock<Vec<Box<[usize]>>> = OnceLock::new();

fn table(k: Kind) -> *const usize {
    TABLES.get_or_init(|| (0..KINDS).map(build).collect())[k as usize].as_ptr()
}

// ponytail: 256 slots a table; the highest slot the game was seen to call is 148 (a list's).
fn build(k: usize) -> Box<[usize]> {
    let mut t: Vec<usize> = match k {
        0 => stops!(0), 1 => stops!(1), 2 => stops!(2), 3 => stops!(3), 4 => stops!(4),
        5 => stops!(5), 6 => stops!(6), 7 => stops!(7), 8 => stops!(8), 9 => stops!(9), 10 => stops!(10),
        11 => stops!(11), 12 => stops!(12), _ => stops!(13),
    };
    t[0] = query_interface as *const () as usize;
    t[1] = add_ref as *const () as usize;
    t[2] = release as *const () as usize;
    if k < 11 {
        t[6] = set_name as *const () as usize;
    }
    let k = ALL[k];
    let slots: &[(usize, usize)] = match k {
        Kind::Device => &[
            (7, dev_node_count as *const () as usize),
            (8, dev_create_queue as *const () as usize),
            (9, dev_create_allocator as *const () as usize),
            (14, dev_create_heap as *const () as usize),
            (15, dev_increment_size as *const () as usize),
            (16, dev_create_root_signature as *const () as usize),
            (17, dev_create_cbv as *const () as usize),
            (18, dev_create_srv as *const () as usize),
            (19, dev_create_uav as *const () as usize),
            (20, dev_create_rtv as *const () as usize),
            (21, dev_create_dsv as *const () as usize),
            (24, dev_copy_descriptors_simple as *const () as usize),
            (26, dev_custom_heap_properties as *const () as usize),
            (27, dev_create_committed as *const () as usize),
            (36, dev_create_fence as *const () as usize),
            (39, dev_create_query_heap as *const () as usize),
            (127, dev_create_committed3 as *const () as usize),
            (133, dev_create_at as *const () as usize),
            (70, dev_view_at as *const () as usize),
            (71, dev_uav_at as *const () as usize),
            (25, dev_allocation_info as *const () as usize),
            (61, dev_create_sampler as *const () as usize),
            (74, dev_register_page_pool as *const () as usize),
            (86, dev_create_pipeline as *const () as usize),
            (67, dev_cached_compute as *const () as usize),
            (62, dev_create_compute as *const () as usize),
            (57, dev_cached_graphics as *const () as usize),
            (108, dev_allocation_info1 as *const () as usize),
            (50, dev_removal_handlers as *const () as usize),
            (132, dev_removal_step as *const () as usize),
            (41, dev_create_command_signature as *const () as usize),
            (48, dev_create_queue_console as *const () as usize),
            (73, dev_create_list_console as *const () as usize),
            (78, present::set_frame_interval as *const () as usize),
            (79, present::schedule_frame_event as *const () as usize),
            (80, present::wait_frame_event as *const () as usize),
            (81, present::frame_statistics as *const () as usize),
            (49, dev_config_knob as *const () as usize),
            (119, dev_removed_dump as *const () as usize),
            (101, dev_create_state_object as *const () as usize),
            (55, dev_pipeline_variant as *const () as usize),
            (72, dev_gpu_memory_priority as *const () as usize),
        ],
        Kind::Queue => &[
            (16, queue_signal as *const () as usize),
            (18, queue_timestamp_frequency as *const () as usize),
            (32, present::present as *const () as usize),
            (35, queue_execute as *const () as usize),
            (31, queue_page_mappings as *const () as usize),
            (23, queue_suspend as *const () as usize),
            (24, queue_resume as *const () as usize),
        ],
        Kind::Allocator => &[(8, allocator_reset as *const () as usize), (9, allocator_slot9 as *const () as usize)],
        Kind::List => &[
            (8, list_type as *const () as usize),
            (9, list_close as *const () as usize),
            (10, list_reset as *const () as usize),
            (12, list_draw as *const () as usize),
            (61, indirect::execute as *const () as usize),
            (13, list_draw_indexed as *const () as usize),
            (14, list_dispatch as *const () as usize),
            (15, list_copy_buffer_region as *const () as usize),
            (16, list_copy_texture_region as *const () as usize),
            (17, list_copy_resource as *const () as usize),
            (85, textures::list_copy_texture_region_85 as *const () as usize),
            (86, textures::list_copy_resource_86 as *const () as usize),
            (19, list_resolve as *const () as usize),
            (20, list_topology as *const () as usize),
            (21, list_viewports as *const () as usize),
            (22, list_scissors as *const () as usize),
            (23, list_blend_factor as *const () as usize),
            (24, list_stencil_ref as *const () as usize),
            (25, list_set_pipeline as *const () as usize),
            (26, list_barrier as *const () as usize),
            (33, list_compute_root_signature as *const () as usize),
            (35, list_compute_table as *const () as usize),
            (36, list_graphics_table as *const () as usize),
            (41, list_compute_root_cbv as *const () as usize),
            (42, list_graphics_root_cbv as *const () as usize),
            (43, list_compute_root_srv as *const () as usize),
            (44, list_graphics_root_srv as *const () as usize),
            (45, list_compute_root_uav as *const () as usize),
            (46, list_graphics_root_uav as *const () as usize),
            (34, list_graphics_root_signature as *const () as usize),
            (47, list_index_buffer as *const () as usize),
            (48, list_vertex_buffers as *const () as usize),
            (50, list_render_targets as *const () as usize),
            (51, list_clear_depth as *const () as usize),
            (52, list_clear_target as *const () as usize),
            (131, list_cache_control as *const () as usize),
            (132, list_cache_control as *const () as usize),
            (139, list_slot139 as *const () as usize),
            (32, list_descriptor_heaps as *const () as usize),
            (29, list_end_query as *const () as usize),
            (30, list_resolve_query as *const () as usize),
            (39, list_compute_constants as *const () as usize),
            (40, list_graphics_constants as *const () as usize),
            (70, list_depth_bounds as *const () as usize),
            (126, list_shading_rate as *const () as usize),
            (127, list_shading_rate_image as *const () as usize),
            (128, list_slot128 as *const () as usize),
            (75, list_slot75 as *const () as usize),
            (101, list_clear_bracket as *const () as usize),
            (142, list_quad_sample_mask as *const () as usize),
            (71, list_slot71 as *const () as usize),
            (72, list_timestamp_to as *const () as usize),
            (74, list_wait_memory as *const () as usize),
            (146, list_enhanced_barriers as *const () as usize),
            (80, list_dispatch_x as *const () as usize),
            (129, list_dispatch_mesh as *const () as usize),
            (28, list_begin_query as *const () as usize),
            (37, list_compute_constant as *const () as usize),
            (38, list_graphics_constant as *const () as usize),
            (62, list_copy_memory as *const () as usize),
            (148, list_allocate as *const () as usize),
            (99, list_compression_state as *const () as usize),
            (135, list_prefetch_memory as *const () as usize),
            (136, list_prefetch_pipeline as *const () as usize),
        ],
        Kind::Fence => &[(8, fence_completed as *const () as usize), (9, fence_set_event as *const () as usize), (10, fence_signal as *const () as usize), (12, fence_value_cell as *const () as usize)],
        Kind::Heap => &[(9, heap_cpu_start as *const () as usize), (10, heap_gpu_start as *const () as usize)],
        Kind::Resource => &[(8, resource_map as *const () as usize), (9, resource_unmap as *const () as usize), (10, resource_desc as *const () as usize), (11, resource_gpu_address as *const () as usize)],
        Kind::RootSig | Kind::Pipeline | Kind::CmdSig | Kind::QueryHeap => &[],
        Kind::DxgiDevice => &[(7, dxgi_get_adapter as *const () as usize)],
        Kind::DxgiAdapter => &[(7, dxgi_enum_outputs as *const () as usize)],
        Kind::DxgiOutput => &[(21, dxgi_refresh_rates as *const () as usize)],
    };
    assert_eq!(t.len(), SLOTS);
    for &(s, f) in slots {
        t[s] = f;
    }
    // Lists: the calls that put state on the PC list are kept for the PC list after a cut.
    if k == Kind::List {
        sched::keep_table(&mut t);
        record_table(&mut t);
    }
    // The call listener (host): each method of the kind's table, named as lane X's sites are.
    host::listen_table(LISTEN_NAMES[k as usize], &mut t);
    t.into_boxed_slice()
}

// --- Every table: IUnknown and SetName. -----------------------------------------------------

/// The interfaces the game made each kind with (its own riid at creation), beside Direct3D 12's.
static MADE_AS: Mutex<Vec<(Kind, GUID)>> = Mutex::new(Vec::new());

fn note(kind: Kind, riid: *const GUID) {
    if riid.is_null() {
        return;
    }
    let g = unsafe { *riid };
    let mut m = MADE_AS.lock().unwrap();
    if !m.contains(&(kind, g)) {
        m.push((kind, g));
    }
}

// exe: X-111
fn answers(kind: Kind, g: &GUID) -> bool {
    use windows::core::IUnknown;
    let common: &[GUID] = if (kind as usize) < 11 { &[IUnknown::IID, ID3D12Object::IID, ID3D12DeviceChild::IID, ID3D12Pageable::IID] } else { &[IUnknown::IID] };
    let own: &[GUID] = match kind {
        Kind::Device => &[ID3D12Device::IID, ID3D12Device1::IID, ID3D12Device2::IID, ID3D12Device3::IID, ID3D12Device4::IID, ID3D12Device5::IID, ID3D12Device6::IID,
            ID3D12Device7::IID, ID3D12Device8::IID, ID3D12Device9::IID, ID3D12Device10::IID, ID3D12Device11::IID, ID3D12Device12::IID, ID3D12Device13::IID, ID3D12Device14::IID],
        Kind::List => &[ID3D12CommandList::IID, ID3D12GraphicsCommandList::IID, ID3D12GraphicsCommandList1::IID, ID3D12GraphicsCommandList2::IID, ID3D12GraphicsCommandList3::IID,
            ID3D12GraphicsCommandList4::IID, ID3D12GraphicsCommandList5::IID, ID3D12GraphicsCommandList6::IID, ID3D12GraphicsCommandList7::IID, ID3D12GraphicsCommandList8::IID,
            ID3D12GraphicsCommandList9::IID, ID3D12GraphicsCommandList10::IID],
        Kind::Queue => &[ID3D12CommandQueue::IID],
        Kind::Allocator => &[ID3D12CommandAllocator::IID],
        Kind::Fence => &[ID3D12Fence::IID, ID3D12Fence1::IID],
        Kind::Heap => &[ID3D12DescriptorHeap::IID],
        Kind::Resource => &[ID3D12Resource::IID, ID3D12Resource1::IID, ID3D12Resource2::IID],
        Kind::RootSig => &[ID3D12RootSignature::IID],
        Kind::Pipeline => &[ID3D12PipelineState::IID],
        Kind::CmdSig => &[ID3D12CommandSignature::IID],
        Kind::QueryHeap => &[ID3D12QueryHeap::IID],
        Kind::DxgiDevice => &[IDXGIObject::IID, IDXGIDevice::IID],
        Kind::DxgiAdapter => &[IDXGIObject::IID, IDXGIAdapter::IID],
        Kind::DxgiOutput => &[IDXGIObject::IID, IDXGIOutput::IID],
    };
    common.contains(g) || own.contains(g) || MADE_AS.lock().unwrap().contains(&(kind, *g))
}

/// An object answers with itself for its own family: Direct3D 12's versions of the interface and
/// the interface the game made it as (one table per kind holds every version). Anything else
/// (a DXGI interface asked of the device, say) would land on the wrong table: a named stop.
unsafe extern "system" fn query_interface(this: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let g = unsafe { *riid };
    let kind = unsafe { (*(this as *const Obj)).kind };
    // exe: X-275, X-276, X-277
    if kind == Kind::Device && g == IDXGIDevice::IID {
        unsafe { *out = wrap_raw(Kind::DxgiDevice, std::ptr::null_mut()) as *mut c_void };
        return S_OK;
    }
    if !answers(kind, &g) {
        if host::go_on("gfx: QueryInterface for an interface outside the object's family (E_NOINTERFACE)") {
            host::log!("gfx: a {} was asked for interface {g:?}", NAMES[kind as usize]);
        }
        if !out.is_null() {
            unsafe { *out = std::ptr::null_mut() };
        }
        return E_NOINTERFACE;
    }
    unsafe { add_ref(this) };
    unsafe { *out = this };
    S_OK
}
unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const Obj)).refs.fetch_add(1, Relaxed) + 1 }
}
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let o = this as *mut Obj;
    let n = unsafe { (*o).refs.fetch_sub(1, AcqRel) } - 1;
    // Only the workers' hold left on a pipeline not made yet: the game is done with it unbound,
    // and it is never made (a worker that took it already releases it when made).
    if n == 1 && unsafe { (*o).kind } == Kind::Pipeline && pre_pipeline(this).pending.load(Acquire) && later::on() {
        if let Some(work) = later::forget(this as usize) {
            drop(work);
            if pre_pipeline(this).pending.swap(false, AcqRel) {
                return unsafe { release(this) };
            }
        }
    }
    if n == 0 {
        let k = unsafe { (*o).kind };
        if k == Kind::Device {
            let _ = DEVICE.compare_exchange(o, std::ptr::null_mut(), AcqRel, Acquire);
        }
        // A queue leaves the queue list first: drain and the waits walk it (a freed queue there
        // was read after its release: lane X's census found Release untested).
        if k == Kind::Queue {
            let _ = DIRECT_QUEUE.compare_exchange(o, std::ptr::null_mut(), AcqRel, Acquire);
            QUEUES.lock().unwrap().retain(|&q| q != this as usize);
        }
        // A list leaves the holders before its state goes (release_later walks them); what it
        // held is dropped off-thread so COM releases do not stall the caller.
        if k == Kind::List {
            flush_uses(this);
            mem::coherent_mirror_discard_list(this as usize);
            not_holding(this);
            let discarded = std::mem::take(&mut *pre_list(this).held.lock().unwrap());
            drop_held_batch(discarded);
        }
        if k == Kind::Resource {
            let at = pre_resource(this).at.load(Relaxed);
            o3::untrack_resource(at, o);
            let mut t = TEXTURES_AT.write().unwrap();
            if t.get(&at).is_some_and(|e| e.0 == this as usize) {
                t.remove(&at);
            }
        }
        unsafe {
            // The real object (and a split resource's parts) outlive every list recorded so far:
            // the game's release says it is done with it, not that the card is.
            let mut objs: Vec<windows::core::IUnknown> = Vec::new();
            let mut alias_reals: Vec<usize> = Vec::new();
            let real_raw = AtomicPtr::from_ptr(&raw mut (*o).real).swap(std::ptr::null_mut(), AcqRel);
            if !real_raw.is_null() {
                if OBJECT_NAMES_LEN.load(Relaxed) != 0 {
                    if let Some(m) = OBJECT_NAMES.lock().unwrap().as_mut() {
                        if m.remove(&(real_raw as usize)).is_some() {
                            OBJECT_NAMES_LEN.store(m.len(), Relaxed);
                        }
                    }
                }
                if k == Kind::Resource {
                    if let Some(t) = twin::remove(real_raw as usize) {
                        for r in t.resources() {
                            let tr = r.as_raw() as usize;
                            if shared_area_home(tr) || depth_alias::is_tracked(tr) {
                                alias_reals.push(tr);
                            }
                        }
                        objs.extend(t.resources().map(|r| r.clone().into()));
                    }
                    if pre_resource(this).at.load(Relaxed) != 0 {
                        if let Some(s) = GFX_HOMES.write().unwrap().as_mut() {
                            s.remove(&(real_raw as usize));
                        }
                        let rr = real_raw as usize;
                        if shared_area_home(rr) || depth_alias::is_tracked(rr) {
                            alias_reals.push(rr);
                        }
                    }
                }
                objs.push(windows::core::IUnknown::from_raw(real_raw));
            }
            // Our resources go first, then mem may reuse its range (lane B).
            if let PreKind::Resource(r) = &pre(this).inner {
                let at = r.at.load(Relaxed);
                if let Some(ps) = r.take_parts() {
                    for p in ps.iter() {
                        if p.card {
                            mem::clear_home((at + p.offset) as usize, p.len as usize);
                        }
                        objs.push(p.res.clone().into());
                    }
                }
                let hooked = r.hooked.load(Relaxed);
                let own = r.own_home.load(Relaxed);
                if own != 0 {
                    mem::clear_home_if(at as usize, real_raw as usize);
                }
                if hooked != 0 {
                    mem::clear_home(at as usize, hooked as usize);
                    // The memory under it is given back after the resource, once the card is past.
                    let at = at as usize;
                    release_later_with_alias(
                        objs,
                        alias_reals,
                        Some(Box::new(move || {
                            mem::xmem_free(at as *mut c_void, COMMITTED_ATTRS);
                        })),
                    );
                } else {
                    release_later_with_alias(objs, alias_reals, None);
                    if at != 0 {
                        mem::resource_released(at);
                    }
                }
            } else {
                release_later_with_alias(objs, alias_reals, None);
            }
            let base = (o as *mut u8).sub(PRE);
            std::ptr::drop_in_place(base as *mut Pre);
            // The census's object memory is never given back (mem::census).
            if !mem::census::objects_on() {
                std::alloc::dealloc(base, layout(k));
            }
        }
    }
    n
}
/// Our name on a card object, so a device-removal report says which list or queue it was (the
/// game's own SetName, when it calls it, replaces it).
pub(crate) fn name_object(o: &ID3D12Object, name: &str) {
    let w: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let _ = unsafe { o.SetName(PCWSTR(w.as_ptr())) };
    let mut g = OBJECT_NAMES.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    m.insert(o.as_raw() as usize, name.to_string());
    OBJECT_NAMES_LEN.store(m.len(), Relaxed);
}

/// Names we gave card objects, by real pointer (`name_object`).
static OBJECT_NAMES: Mutex<Option<std::collections::HashMap<usize, String>>> = Mutex::new(None);
static OBJECT_NAMES_LEN: AtomicUsize = AtomicUsize::new(0);

/// The name we gave a real card object, or its pointer.
fn object_name(real: *mut c_void) -> String {
    OBJECT_NAMES.lock().unwrap().as_ref().and_then(|m| m.get(&(real as usize)).cloned()).unwrap_or_else(|| format!("{real:p}"))
}

static EXECUTED_NOT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static EXECUTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Diag `VICTORY_SUBMITS_UPTO` (u32::MAX when unset).
fn submits_upto() -> u32 {
    static UPTO: OnceLock<u32> = OnceLock::new();
    *UPTO.get_or_init(|| if cfg!(debug_assertions) { std::env::var("VICTORY_SUBMITS_UPTO").ok().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX) } else { u32::MAX })
}

/// Whether submissions are being left out now (the present's copy is left out with them).
pub(crate) fn lists_left_out() -> bool {
    EXECUTED.load(Relaxed) > submits_upto()
}

/// The first `n` calls of a kind, logged (diagnosis of the card's first frames).
fn first(count: &std::sync::atomic::AtomicU32, n: u32) -> bool {
    count.fetch_add(1, Relaxed) < n
}

static NAMES_UNMADE: host::Counter = host::Counter::new("gfx: names given to pipelines not made yet (not kept)");

unsafe extern "system" fn set_name(this: *mut c_void, name: PCWSTR) -> HRESULT {
    // ponytail: a pipeline still waiting for its bind (later.rs) has no real object to name; keep
    // the name in Pre and set it at pipeline_made if device-removal reports need it.
    if real_of(this).is_null() {
        NAMES_UNMADE.hit();
        return S_OK;
    }
    unsafe {
        let (v, r) = pc::<ID3D12Object>(this);
        (v.SetName)(r, name)
    }
}

// --- The console's DXGI chain. -----------------------------------------------------------------
// exe: X-275, X-276, X-277
// The game asks its device for IDXGIDevice once at start, then GetAdapter (7), EnumOutputs(0) (7)
// and a console output method (21) that lists the display's refresh rates; it looks for 120 Hz and
// otherwise uses its 60 Hz rows.

unsafe extern "system" fn dxgi_get_adapter(_this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(0, "dxgi_get_adapter");
    unsafe { *out = wrap_raw(Kind::DxgiAdapter, std::ptr::null_mut()) as *mut c_void };
    S_OK
}
unsafe extern "system" fn dxgi_enum_outputs(_this: *mut c_void, i: u32, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(1, "dxgi_enum_outputs");
    if i != 0 {
        return DXGI_ERROR_NOT_FOUND;
    }
    unsafe { *out = wrap_raw(Kind::DxgiOutput, std::ptr::null_mut()) as *mut c_void };
    S_OK
}

static REFRESH_RATES: host::Counter = host::Counter::new("gfx: display refresh rates asked (answered with none at 30/60 fps, or 120 Hz when VICTORY_FPS needs the 120 Hz row)");
static REFRESH_120_LOGGED: host::Counter = host::Counter::new("gfx: display refresh rates answered with 120 Hz mode (VICTORY_FPS)");

/// Output slot 21 (`GetDisplayModeList1` by shape: 32-byte `DXGI_MODE_DESC1` records, refresh
/// numerator at `+8`). Stock 30/60 fps returns 0 modes so the game uses its 60 Hz row; when
/// `VICTORY_FPS` needs the 120 Hz interval table (`40`, `>60`, or `unlocked`), advertises one
/// 120/1 Hz mode record.
unsafe extern "system" fn dxgi_refresh_rates(_this: *mut c_void, format: u32, _flags: u32, count: *mut u32, records: *mut c_void) -> HRESULT {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const _: () = {
        assert!(std::mem::size_of::<DXGI_MODE_DESC1>() == 32);
        assert!(std::mem::offset_of!(DXGI_MODE_DESC1, RefreshRate) == 8);
    };
    let _ours = crate::ours_at(2, "dxgi_refresh_rates");
    REFRESH_RATES.hit();
    if count.is_null() {
        return E_INVALIDARG;
    }
    if !fps::advertise_120hz() {
        unsafe { *count = 0 };
        return S_OK;
    }
    if records.is_null() {
        unsafe { *count = 1 };
        return S_OK;
    }
    let cap = unsafe { *count };
    if cap == 0 {
        unsafe { *count = 1 };
        return DXGI_ERROR_MORE_DATA;
    }
    let mode = DXGI_MODE_DESC1 {
        Width: 3840,
        Height: 2160,
        RefreshRate: DXGI_RATIONAL { Numerator: 120, Denominator: 1 },
        Format: DXGI_FORMAT(if format != 0 { format as i32 } else { DXGI_FORMAT_R8G8B8A8_UNORM.0 }),
        ScanlineOrdering: DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE,
        Scaling: DXGI_MODE_SCALING_UNSPECIFIED,
        Stereo: BOOL(0),
    };
    unsafe {
        std::ptr::write(records as *mut DXGI_MODE_DESC1, mode);
        *count = 1;
    }
    if REFRESH_120_LOGGED.hit() <= 2 {
        host::log!("gfx: display refresh rates: advertised 120 Hz mode (VICTORY_FPS)");
    }
    S_OK
}

// --- Device. --------------------------------------------------------------------------------

unsafe extern "system" fn dev_node_count(this: *mut c_void) -> u32 {
    let _ours = crate::ours_at(3, "dev_node_count");
    unsafe { typed::<ID3D12Device>(this).GetNodeCount() }
}

unsafe fn make_queue(this: *mut c_void, mut d: D3D12_COMMAND_QUEUE_DESC, out: *mut *mut c_void) -> HRESULT {
    d.NodeMask = 0;
    pcrange::queue(&mut d);
    let r: windows::core::Result<ID3D12CommandQueue> = unsafe { typed::<ID3D12Device>(this).CreateCommandQueue(&d) };
    let hr = unsafe { give(Kind::Queue, r, out, "a queue") };
    if hr.is_ok() {
        let q = unsafe { *out };
        match stamps::Stamps::make(unsafe { typed::<ID3D12Device>(this) }, unsafe { typed::<ID3D12CommandQueue>(q) }) {
            Ok(st) => *pre_queue(q).stamps.lock().unwrap() = st,
            Err(e) => host::log!("gfx: a queue's timestamps: {e} (its submissions go untimed)"),
        }
        match unsafe { typed::<ID3D12Device>(this).CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => {
                let _ = pre_queue(q).fence.set(f);
            }
            Err(e) => {
                host::log!("gfx: a queue's own fence: {e}");
                return failed!(e.code());
            }
        }
        let mut qs = QUEUES.lock().unwrap();
        qs.push(q as usize);
        if let Ok(o) = unsafe { typed::<ID3D12CommandQueue>(q) }.cast::<ID3D12Object>() {
            name_object(&o, &format!("queue {} type {}", qs.len() - 1, d.Type.0));
        }
    }
    if hr.is_ok() && d.Type == D3D12_COMMAND_LIST_TYPE_DIRECT {
        let _ = DIRECT_QUEUE.compare_exchange(std::ptr::null_mut(), unsafe { *out } as *mut Obj, AcqRel, Acquire);
    }
    host::log!("gfx: queue of type {} made", d.Type.0);
    hr
}

// exe: X-114
unsafe extern "system" fn dev_create_queue(this: *mut c_void, desc: *const D3D12_COMMAND_QUEUE_DESC, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(4, "dev_create_queue");
    note(Kind::Queue, riid);
    unsafe { make_queue(this, *desc, out) }
}

// exe: X-115
/// Slot 48: the console's second queue maker, used for the four compute queues. Its description
/// is {type, priority, a word the console reads as the queue's engine (0-3), node mask}: a PC queue
/// is picked by type only.
unsafe extern "system" fn dev_create_queue_console(this: *mut c_void, desc: *const [u32; 4], riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(5, "dev_create_queue_console");
    note(Kind::Queue, riid);
    let w = unsafe { *desc };
    host::log!("gfx: console queue description {w:x?}");
    let d = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE(w[0] as i32), Priority: w[1] as i32, Flags: D3D12_COMMAND_QUEUE_FLAG_NONE, NodeMask: 0 };
    unsafe { make_queue(this, d, out) }
}

// exe: X-116
unsafe extern "system" fn dev_create_allocator(this: *mut c_void, ty: D3D12_COMMAND_LIST_TYPE, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(6, "dev_create_allocator");
    note(Kind::Allocator, riid);
    unsafe { give(Kind::Allocator, typed::<ID3D12Device>(this).CreateCommandAllocator::<ID3D12CommandAllocator>(pcrange::list_type(ty)), out, "an allocator") }
}

// exe: X-116
/// Slot 73: the console's list maker: (description, allocator, pipeline, riid, out). The
/// description starts with the list type; the console's other words (seen: 2 and 1) have no
/// PC meaning and are logged.
unsafe extern "system" fn dev_create_list_console(this: *mut c_void, desc: *const [u32; 4], alloc: *mut c_void, pipeline: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(7, "dev_create_list_console");
    note(Kind::List, riid);
    let w = unsafe { *desc };
    static SEEN: Mutex<Vec<[u32; 4]>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&w) {
        seen.push(w);
        host::log!("gfx: console list description {w:x?}");
    }
    drop(seen);
    unsafe {
        let dev = typed::<ID3D12Device>(this);
        let a = typed::<ID3D12CommandAllocator>(alloc);
        // A pipeline still being made: none yet on the PC list (set at the first draw, `ready`).
        let p = (!real_of(pipeline).is_null()).then(|| typed::<ID3D12PipelineState>(pipeline));
        let r: windows::core::Result<ID3D12GraphicsCommandList> = dev.CreateCommandList(0, pcrange::list_type(D3D12_COMMAND_LIST_TYPE(w[0] as i32)), a, p);
        let hr = give(Kind::List, r, out, "a command list");
        if hr.is_ok() {
            static LISTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if let Ok(o) = typed::<ID3D12GraphicsCommandList>(*out).cast::<ID3D12Object>() {
                name_object(&o, &format!("game list {} type {}", LISTS.fetch_add(1, Relaxed), w[0]));
            }
            // A list made with a pipeline references it; one made without holds nothing yet.
            if p.is_some() {
                holding(*out);
            }
            sched::reset(*out, alloc);
            set_heaps(*out);
            passes::opened(*out); // lane I2: diag pass times and indirect census
            if !pipeline.is_null() {
                first_bind(pipeline);
                pre_list(*out).pipeline.store(pipeline, Relaxed);
                pre_list(*out).pc_pipeline.store(real_of(pipeline), Relaxed);
            }
        }
        hr
    }
}

// exe: C-01#10
unsafe extern "system" fn dev_create_heap(this: *mut c_void, desc: *const D3D12_DESCRIPTOR_HEAP_DESC, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(8, "dev_create_heap");
    note(Kind::Heap, riid);
    let mut d = unsafe { *desc };
    d.NodeMask = 0;
    d.Type = pcrange::descriptor_heap_type(d.Type);
    host::log!("gfx: descriptor heap of type {} with {} slots, flags {}", d.Type.0, d.NumDescriptors, d.Flags.0);
    if d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && d.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE && d.NumDescriptors > 1_000_000 {
        // exe: X-231, X-252
        // The game steers the runtime's allocation for this heap to its own memory: ask the way
        // the console runtime does (attributes: the descriptor-heap allocator, 0x80, kind 4), and
        // the game's callback answers its address.
        let bytes = d.NumDescriptors as usize * views::RECORD;
        let mut base = mem::xmem_alloc(bytes, (0x80 << 16) | 4) as usize;
        if base == 0 {
            // Memory of our own in its place.
            base = host::stop!("gfx: the game's allocation hook gave no memory for its view heap (our own memory instead)", unsafe { windows::Win32::System::Memory::VirtualAlloc(None, bytes, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) } as usize);
        }
        host::log!("gfx: the placed view heap's memory from the game's hook: {base:#x}, {bytes} bytes");
        return unsafe { make_placed(this, &d, base, out) };
    }
    let dev = unsafe { typed::<ID3D12Device>(this) };
    // Lane D: the converted programs read their static samplers from a table at the top of the
    // shader-visible sampler heap (shader::lift::STATIC_SAMPLER_TOP - k for the cache's entry k),
    // so that heap is made with every slot a shader-visible sampler heap may have.
    let game_n = d.NumDescriptors;
    let statics = if d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER && d.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE { static_samplers() } else { Vec::new() };
    if !statics.is_empty() {
        let all = shader::lift::STATIC_SAMPLER_TOP + 1;
        if game_n as usize + statics.len() > all as usize {
            host::log!("gfx: the game's sampler heap ({game_n} slots) and the {} static samplers do not fit in {all}", statics.len());
            host::stop!("gfx: no room for the static samplers' table in the sampler heap (the heap made at the game's size, static samplers left out)", ());
        }
        d.NumDescriptors = all.max(game_n);
    }
    let r = unsafe { dev.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&d) };
    d.NumDescriptors = game_n;
    if let Ok(h) = &r {
        mem::ledger::descriptors("the game's descriptor heaps", h);
        if d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER && d.Flags == D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE {
            let _ = SAMPLERS.compare_exchange(std::ptr::null_mut(), h.as_raw(), AcqRel, Acquire);
        }
        if !statics.is_empty() {
            let (base, inc) = (unsafe { h.GetCPUDescriptorHandleForHeapStart() }.ptr, unsafe { dev.GetDescriptorHandleIncrementSize(d.Type) } as usize);
            for (k, s) in statics.iter().enumerate() {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + (shader::lift::STATIC_SAMPLER_TOP as usize - k) * inc };
                unsafe { dev.CreateSampler(s, at) };
            }
            host::log!("gfx: {} static samplers written at the top of the sampler heap", statics.len());
        }
        let real_start = unsafe { h.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let real = unsafe { dev.GetDescriptorHandleIncrementSize(d.Type) } as usize;
        let step = game_step(d.Type, real);
        // exe: X-548, X-549. The game threads its own free list through the heap's processor
        // memory (a u32 in each free slot), so its handles are memory of its own: gfx gives it
        // that memory and turns its handles into the driver's (opaque) ones at each use.
        let bytes = step * d.NumDescriptors as usize;
        let start = unsafe { windows::Win32::System::Memory::VirtualAlloc(None, bytes, windows::Win32::System::Memory::MEM_RESERVE | windows::Win32::System::Memory::MEM_COMMIT, windows::Win32::System::Memory::PAGE_READWRITE) } as usize;
        if start == 0 {
            host::stop!("gfx: no memory for a descriptor heap's game handles", return E_OUTOFMEMORY);
        }
        push_heap(start, start + bytes, step, real, real_start, d.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let hr = unsafe { give(Kind::Heap, r.clone(), out, "a descriptor heap") };
        if hr.is_ok() {
            pre_heap(unsafe { *out }).shadow.store(start, Relaxed);
        }
        return hr;
    }
    unsafe { give(Kind::Heap, r, out, "a descriptor heap") }
}

// exe: X-117, C-01#8
/// The game's view heap placed at its own memory (X-231): a heap object whose starts are the
/// game's address, over the host heap beside it.
#[allow(dead_code)]
unsafe fn make_placed(this: *mut c_void, d: &D3D12_DESCRIPTOR_HEAP_DESC, base: usize, out: *mut *mut c_void) -> HRESULT {
    // X-506..508 watch: the game rewriting or making again its view table object.
    if VIEW_TABLES.hit() > 1 {
        host::log!("gfx: the game's view table placed a second time (at {base:#x}, {} slots)", d.NumDescriptors);
    }
    match views::make(unsafe { typed::<ID3D12Device>(this) }, base, d.NumDescriptors as usize) {
        Ok(v) => {
            let end = base + d.NumDescriptors as usize * views::RECORD;
            // Lane B's writers census: every writer of the game's view records, by name.
            mem::census::range("gfx: the game's view table", base, end - base);
            match RING_HINTS.lock().unwrap().iter().find(|&&a| (base..end).contains(&(a as usize))) {
                Some(&a) => views::set_view_ring(a as usize, end - a as usize),
                None => host::log!("gfx: no buffer marks the view table's ring yet"),
            }
            let o = wrap(Kind::Heap, v.host.clone());
            pre_heap(o as *mut c_void).placed.store(base, Relaxed);
            unsafe { *out = o as *mut c_void };
            S_OK
        }
        Err(e) => {
            host::log!("gfx: the host view heap failed: {e}");
            failed!(e.code())
        }
    }
}

// exe: X-241
/// The increment the game is told. View records are the console's 32 bytes (the game copies them at
/// slot * 32 and sizes its own table with this); a device's real size may differ (WARP's is 64),
/// so game handles in view heaps are translated slot by slot. Other heap types use the real size.
fn game_step(ty: D3D12_DESCRIPTOR_HEAP_TYPE, real: usize) -> usize {
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV { views::RECORD } else { real }
}

unsafe extern "system" fn dev_increment_size(this: *mut c_void, ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
    let _ours = crate::ours_at(9, "dev_increment_size");
    let ty = pcrange::descriptor_heap_type(ty);
    if ty.0 < 4 {
        game_step(ty, unsafe { typed::<ID3D12Device>(this).GetDescriptorHandleIncrementSize(ty) } as usize) as u32
    } else {
        // Type 4 is past Direct3D 12's four heap types. Its one caller, the device set-up, asks
        // for types 0-4 in a row and keeps only type 0's answer (its result register is
        // overwritten unread), so 0 is an answer it accepts.
        0
    }
}

/// A description's parameters (a signature with none may pass a null pointer).
unsafe fn params<T: Copy>(p: *const T, n: u32) -> Vec<T> {
    if n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec() }
}

unsafe extern "system" fn dev_create_root_signature(this: *mut c_void, node: u32, blob: *const c_void, len: usize, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(10, "dev_create_root_signature");
    note(Kind::RootSig, riid);
    let _ = node;
    let b = unsafe { std::slice::from_raw_parts(blob as *const u8, len) };
    let hr = unsafe { give(Kind::RootSig, typed::<ID3D12Device>(this).CreateRootSignature::<ID3D12RootSignature>(0, b), out, "a root signature") };
    if hr.is_ok() {
        let rp = pre_root(unsafe { *out });
        let _ = rp.root.set(roots::info(b));
        if let Some(p) = places::recall(b) {
            let _ = rp.places.set(p);
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        b.hash(&mut h);
        let key = h.finish();
        let _ = rp.root_key.set(key);
        pipelib::root_made(real_of(unsafe { *out }) as usize, b);
        record_root(key, b);
        if cfg!(debug_assertions) {
            let w: Vec<u16> = format!("game root signature {key:016x}").encode_utf16().chain([0]).collect();
            let _ = unsafe { typed::<ID3D12RootSignature>(*out).SetName(windows::core::PCWSTR(w.as_ptr())) };
        }
    }
    hr
}

/// Diag: each distinct root signature, as created (gfx's extended form), in `<run>.roots.tsv`:
/// key (the pipelines file's root_key), parameters, static samplers.
fn record_root(key: u64, blob: &[u8]) {
    use std::io::Write;
    static FILE: Mutex<Option<(std::collections::HashSet<u64>, Option<std::fs::File>)>> = Mutex::new(None);
    if !cfg!(debug_assertions) {
        return;
    }
    let mut g = FILE.lock().unwrap();
    let (seen, f) = g.get_or_insert_with(|| {
        let f = std::env::var_os("VICTORY_RUN").and_then(|run| {
            let mut p = host::paths::logs_dir().join(run);
            p.as_mut_os_string().push(".roots.tsv");
            let mut f = std::fs::File::create(&p).ok()?;
            let _ = f.write_all(b"root_key\tparameters\tstatic_samplers\n");
            Some(f)
        });
        (std::collections::HashSet::new(), f)
    });
    if seen.insert(key) {
        if let Some(f) = f {
            let (ps, ss) = roots::describe(blob);
            let _ = writeln!(f, "{key:016x}\t{ps}\t{ss}");
        }
    }
}

/// A descriptor heap the game made through us (slot 14): its real start, the end of its game
/// handles, the game's step, the real one, and its flat per-handle metadata array (I1).
struct HeapEntry {
    /// The game's handles: memory of its own (X-548) from `start` to `end`.
    start: usize,
    /// The driver's first handle.
    real_start: usize,
    end: usize,
    step: usize,
    real: usize,
    /// Whether this heap holds CBV/SRV/UAV descriptors (eligible for COW shader-visible aliasing).
    cbv_srv_uav: bool,
    /// One 64-byte seqlock record per descriptor slot in this heap (I1).
    flat: Box<[views::flat::FlatRecord]>,
    /// Diag-only flat owner table per slot: `(owner, dim + 1)` (`0` dim = unset).
    #[cfg(debug_assertions)]
    owners: Box<[(AtomicUsize, AtomicU32)]>,
}

const MAX_HEAPS: usize = 64;
static HEAP_PUSH_LOCK: Mutex<()> = Mutex::new(());
static HEAP_LEN: AtomicUsize = AtomicUsize::new(0);
/// Compact `(start, end)` bounds scanned lock-free before dereferencing `HEAP_ENTRIES`.
static HEAP_BOUNDS: [(AtomicUsize, AtomicUsize); MAX_HEAPS] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; MAX_HEAPS];
static HEAP_ENTRIES: [AtomicPtr<HeapEntry>; MAX_HEAPS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_HEAPS];
/// Rare overflow if more than `MAX_HEAPS` ordinary heaps are ever created (game creates ~15).
static HEAP_OVERFLOW: std::sync::RwLock<Vec<&'static HeapEntry>> = std::sync::RwLock::new(Vec::new());

#[derive(Clone, Copy)]
struct HeapTlsSlot {
    start: usize,
    end: usize,
    step: usize,
    entry: *const HeapEntry,
}

thread_local! {
    /// Per-thread 2-entry inline LRU cache of `(start, end, step, entry_ptr)` for `heap_lookup`:
    /// avoids `HEAP_LEN`, `HEAP_BOUNDS`, `HEAP_ENTRIES`, and `HeapEntry` global reads on hot
    /// `cpu_heap -> ring` copies and alternating two-heap descriptor copies.
    static HEAP_TLS: std::cell::Cell<[HeapTlsSlot; 2]> = const {
        std::cell::Cell::new([
            HeapTlsSlot { start: 0, end: 0, step: 0, entry: std::ptr::null() },
            HeapTlsSlot { start: 0, end: 0, step: 0, entry: std::ptr::null() },
        ])
    };
}

fn push_heap(start: usize, end: usize, step: usize, real: usize, real_start: usize, cbv_srv_uav: bool) {
    let count = end.saturating_sub(start) / step.max(1);
    let flat: Box<[views::flat::FlatRecord]> =
        (0..count).map(|_| views::flat::FlatRecord::new()).collect();
    #[cfg(debug_assertions)]
    let owners: Box<[(AtomicUsize, AtomicU32)]> =
        (0..count).map(|_| (AtomicUsize::new(0), AtomicU32::new(0))).collect();
    let entry: &'static HeapEntry = Box::leak(Box::new(HeapEntry {
        start,
        real_start,
        end,
        step: step.max(1),
        real,
        cbv_srv_uav,
        flat,
        #[cfg(debug_assertions)]
        owners,
    }));
    let _g = HEAP_PUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let len = HEAP_LEN.load(Relaxed);
    if len < MAX_HEAPS {
        HEAP_BOUNDS[len].0.store(start, Relaxed);
        HEAP_BOUNDS[len].1.store(end, Relaxed);
        HEAP_ENTRIES[len].store(entry as *const HeapEntry as *mut HeapEntry, Release);
        HEAP_LEN.store(len + 1, Release);
    } else {
        HEAP_OVERFLOW.write().unwrap_or_else(|e| e.into_inner()).push(entry);
    }
}

#[cfg(test)]
pub(crate) fn test_register_heap(start: usize, count: usize, step: usize) {
    push_heap(start, start + count * step, step, step, start + 0x1000_0000, true);
}

#[inline(always)]
fn heap_slot_idx(off: usize, step: usize) -> usize {
    if step == views::RECORD {
        off >> 5
    } else {
        off / step
    }
}

#[inline]
fn heap_entry_and_slot(h: usize) -> Option<(&'static HeapEntry, usize)> {
    let slots = HEAP_TLS.get();
    if h >= slots[0].start && h < slots[0].end {
        // SAFETY: `HeapEntry` is leaked for `'static` and never freed or moved.
        return Some((unsafe { &*slots[0].entry }, heap_slot_idx(h - slots[0].start, slots[0].step)));
    }
    if h >= slots[1].start && h < slots[1].end {
        HEAP_TLS.set([slots[1], slots[0]]);
        return Some((unsafe { &*slots[1].entry }, heap_slot_idx(h - slots[1].start, slots[1].step)));
    }
    heap_entry_and_slot_slow(h, slots[0])
}

#[cold]
fn heap_entry_and_slot_slow(h: usize, prev0: HeapTlsSlot) -> Option<(&'static HeapEntry, usize)> {
    let n = HEAP_LEN.load(Acquire);
    if n == 0 {
        return None;
    }
    for i in 0..n {
        let lo = HEAP_BOUNDS[i].0.load(Relaxed);
        let hi = HEAP_BOUNDS[i].1.load(Relaxed);
        if h >= lo && h < hi {
            // SAFETY: entry pointer is leaked and published with Release before HEAP_LEN increment.
            let e_ptr = HEAP_ENTRIES[i].load(Relaxed);
            let e = unsafe { &*e_ptr };
            let hit = HeapTlsSlot { start: e.start, end: e.end, step: e.step, entry: e_ptr };
            HEAP_TLS.set([hit, prev0]);
            return Some((e, heap_slot_idx(h - e.start, e.step)));
        }
    }
    if n == MAX_HEAPS {
        let g = HEAP_OVERFLOW.read().unwrap_or_else(|e| e.into_inner());
        for &e in g.iter() {
            if h >= e.start && h < e.end {
                let hit = HeapTlsSlot { start: e.start, end: e.end, step: e.step, entry: e as *const HeapEntry };
                HEAP_TLS.set([hit, prev0]);
                return Some((e, heap_slot_idx(h - e.start, e.step)));
            }
        }
    }
    None
}

/// Lock-free lookup of a game handle in one of our ordinary heaps: returns `(real_cpu_ptr, flat_record)`.
#[inline]
pub(crate) fn heap_lookup(h: usize) -> Option<(usize, &'static views::flat::FlatRecord)> {
    let (e, slot) = heap_entry_and_slot(h)?;
    Some((e.real_start + slot * e.real, &e.flat[slot]))
}

/// Lock-free lookup of a game handle in one of our ordinary heaps, also reporting whether the heap
/// is a CBV/SRV/UAV heap (eligible for COW shader-visible slot allocation).
#[inline]
pub(crate) fn heap_lookup_typed(h: usize) -> Option<(usize, &'static views::flat::FlatRecord, bool)> {
    let (e, slot) = heap_entry_and_slot(h)?;
    Some((e.real_start + slot * e.real, &e.flat[slot], e.cbv_srv_uav))
}

/// Lock-free lookup of the diag-only flat owner slot for a handle in an ordinary heap.
#[cfg(debug_assertions)]
#[inline]
pub(crate) fn heap_owner_slot(h: usize) -> Option<&'static (AtomicUsize, AtomicU32)> {
    let (e, slot) = heap_entry_and_slot(h)?;
    Some(&e.owners[slot])
}

/// Lock-free lookup of the `FlatRecord` for a game handle in one of our ordinary heaps.
#[inline]
pub(crate) fn heap_flat_record(h: usize) -> Option<&'static views::flat::FlatRecord> {
    heap_lookup(h).map(|(_, rec)| rec)
}

/// Visit every non-zero `twin_id` currently stored in any ordinary descriptor heap's flat array
/// (used by the background `TWIN_INTERN` mark-and-sweep GC).
pub(crate) fn visit_heap_flat_twin_ids(mut f: impl FnMut(u32)) {
    let n = HEAP_LEN.load(Acquire);
    for i in 0..n {
        // SAFETY: entry pointer is leaked and published with Release before HEAP_LEN increment.
        let e = unsafe { &*HEAP_ENTRIES[i].load(Relaxed) };
        for rec in e.flat.iter() {
            let tid = rec.read_twin_id_relaxed();
            if tid != 0 {
                f(tid);
            }
        }
    }
    if n == MAX_HEAPS {
        let g = HEAP_OVERFLOW.read().unwrap_or_else(|e| e.into_inner());
        for &e in g.iter() {
            for rec in e.flat.iter() {
                let tid = rec.read_twin_id_relaxed();
                if tid != 0 {
                    f(tid);
                }
            }
        }
    }
}

/// The real handle behind a game handle in one of our ordinary heaps (lock-free).
#[inline]
pub(crate) fn in_heaps(h: usize) -> Option<usize> {
    let t0 = descdiag::in_heaps_begin();
    let out = heap_lookup(h).map(|(ptr, _)| ptr);
    descdiag::in_heaps_end(t0);
    out
}

/// Snapshot of ordinary descriptor heap ranges `(start, end, step)` (exit-only D2 audit).
pub(crate) fn heaps_snapshot() -> Vec<(usize, usize, usize)> {
    let n = HEAP_LEN.load(Acquire);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = unsafe { &*HEAP_ENTRIES[i].load(Relaxed) };
        out.push((e.start, e.end, e.step));
    }
    if n == MAX_HEAPS {
        for &e in HEAP_OVERFLOW.read().unwrap_or_else(|e| e.into_inner()).iter() {
            out.push((e.start, e.end, e.step));
        }
    }
    out
}

/// The game handle behind a real handle in one of our ordinary heaps (`in_heaps` the other way).
pub(crate) fn game_handle_of(real: usize) -> Option<usize> {
    let n = HEAP_LEN.load(Acquire);
    for i in 0..n {
        let e = unsafe { &*HEAP_ENTRIES[i].load(Relaxed) };
        let cnt = e.flat.len();
        if real >= e.real_start && real < e.real_start + cnt * e.real {
            return Some(e.start + (real - e.real_start) / e.real * e.step);
        }
    }
    if n == MAX_HEAPS {
        for &e in HEAP_OVERFLOW.read().unwrap_or_else(|e| e.into_inner()).iter() {
            let cnt = e.flat.len();
            if real >= e.real_start && real < e.real_start + cnt * e.real {
                return Some(e.start + (real - e.real_start) / e.real * e.step);
            }
        }
    }
    None
}

fn heap_by_real_start(real_start: usize) -> Option<(usize, usize)> {
    let n = HEAP_LEN.load(Acquire);
    for i in 0..n {
        let e = unsafe { &*HEAP_ENTRIES[i].load(Relaxed) };
        if e.real_start == real_start {
            return Some((e.start, e.step));
        }
    }
    if n == MAX_HEAPS {
        for &e in HEAP_OVERFLOW.read().unwrap_or_else(|e| e.into_inner()).iter() {
            if e.real_start == real_start {
                return Some((e.start, e.step));
            }
        }
    }
    None
}

// exe: C-01#8
/// A descriptor handle must be inside one of our heaps. The game's big view table is its own
/// memory (sized from our increment, never made through slot 14): a handle there is a game slot,
/// and the game-slot to host-slot remap (PLAN section 6) is not written yet.
/// None (counted, logged once): the write or use is left out.
fn dest(h: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    // Check the game's view table first (pure range check, no RwLock) since the game's
    // placed view table is disjoint from gfx's VirtualAlloc'd ordinary heaps.
    if let Some(r) = views::get().and_then(|v| v.host_cpu(h.ptr)) {
        return Some(r);
    }
    if let Some(r) = in_heaps(h.ptr) {
        return Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: r });
    }
    if host::go_on("gfx: a descriptor handle outside our heaps and the game's view table (the view or its use left out)") {
        host::log!("gfx: descriptor handle {:#x} is in none of our heaps", h.ptr);
    }
    None
}

/// A view made at a game handle, shown to the card when the writing call ends (with
/// VICTORY_SLOT_TRUTH its record takes a tag first: views/truth.rs).
struct Shown(usize);
impl Drop for Shown {
    fn drop(&mut self) {
        descdiag::commit_made_view_id(self.0);
        views::truth::made(self.0);
        show(self.0);
    }
}
/// A descriptor copy into game handle `.0` from `.1`, shown when it ends (the record goes with it).
fn show(game: usize) {
    // Check the view table first (pure range compare, no device clone) before ordinary heaps.
    if let Some(v) = views::get() {
        if v.publish_own(game) {
            return;
        }
    }
}

/// The cache's static-sampler table (lane D's statics.tsv: filter, address u v w, compare,
/// anisotropy, border, bits of mip bias, min lod, max lod; the root signature's D3D12 values).
fn static_samplers() -> Vec<D3D12_SAMPLER_DESC> {
    let t = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("statics.tsv")).unwrap_or_default();
    t.lines().filter_map(|l| {
        let k: Vec<u32> = l.split('\t').filter_map(|x| x.parse().ok()).collect();
        // The integer border colours (3, 4) need CreateSampler2's UINT border flag: named, not met.
        if k.len() == 10 && k[6] >= 3 {
            host::log!("gfx: a static sampler with an integer border colour ({}), given as a float one", k[6]);
        }
        (k.len() == 10).then(|| D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(k[0] as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(k[1] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(k[2] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(k[3] as i32),
            MipLODBias: f32::from_bits(k[7]),
            // Validated as root static samplers are: 1..16.
            MaxAnisotropy: k[5].clamp(1, 16),
            ComparisonFunc: D3D12_COMPARISON_FUNC(k[4].max(1) as i32),
            // D3D12_STATIC_BORDER_COLOR: transparent black, opaque black, opaque white (and
            // their integer forms).
            BorderColor: match k[6] { 0 => [0.0; 4], 1 | 3 => [0.0, 0.0, 0.0, 1.0], _ => [1.0; 4] },
            MinLOD: f32::from_bits(k[8]),
            MaxLOD: f32::from_bits(k[9]),
        })
    }).collect()
}

/// The shader-visible sampler heap the game made (its tables bind real handles, X-235).
static SAMPLERS: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Direct3D 12 binds tables only from the heaps set on the list: the host view heap and the
/// game's shader-visible sampler heap, set at each list's start (the console has no such call).
pub(crate) fn set_heaps(list: *mut c_void) {
    let mut heaps: Vec<*mut c_void> = Vec::new();
    if let Some(v) = views::get() {
        heaps.push(v.host.as_raw());
    }
    let s = SAMPLERS.load(Acquire);
    if !s.is_null() {
        heaps.push(s);
    }
    if heaps.is_empty() {
        return;
    }
    unsafe {
        let (v, r) = pc::<List>(list);
        if (v.base__.GetType)(r) != D3D12_COMMAND_LIST_TYPE_COPY {
            (v.SetDescriptorHeaps)(r, heaps.len() as u32, heaps.as_ptr());
        }
    }
}

/// Real constant buffers (BACKEND.md, the first patch, with lanes X and D): the game's constant
/// allocations on Direct3D 12's 256-byte line (lane X's patch), its CBV ranges and root CBVs kept
/// CBVs (roots.rs), slot 17 a real constant-buffer view and slots 41/42 root constant-buffer
/// views, converted programs reading `cbuffer`s (lane D). `VICTORY_REAL_CONSTANTS=1` until the
/// three parts ride one train; then the default, with `=0` the raw-view form.
pub(crate) fn real_constants() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Engine runs read a table's constant buffers through real constant-buffer views, but for a
    // port-5 cache (engine.rs port_cbv): raw views of the title's bytes, on 16-byte lines.
    *ON.get_or_init(|| std::env::var("VICTORY_REAL_CONSTANTS").as_deref() == Ok("1") || engine::on() && !engine::port_cbv())
}

/// The shader-visible sampler heap's GPU start and increment (engine user data for sampler
/// tables).
pub(crate) fn sampler_heap_gpu() -> Option<(u64, u64)> {
    let s = SAMPLERS.load(Acquire);
    let h = unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&s) }?;
    let dev = device()?;
    Some((unsafe { h.GetGPUDescriptorHandleForHeapStart() }.ptr, unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) } as u64))
}

static REAL_CBVS: host::Counter = host::Counter::new("gfx: real constant-buffer views (slot 17, on the 256-byte line)");
static CBVS_OFF256: host::Counter = host::Counter::new("gfx: constant buffers off Direct3D 12's 256-byte line with real constant buffers on (gathering runs: a null view; a stop otherwise)");
static ROOT_CBVS_OFF256: host::Counter = host::Counter::new("gfx: root constant buffers off the 256-byte line with real constant buffers on (gathering runs: left unbound; a stop otherwise)");

/// A constant buffer off the 256-byte line with real constant buffers on: named, counted in a
/// gathering run (true: go on without it), a stop otherwise.
fn off_256(what: &str, addr: u64, gpu: u64, counter: &'static host::Counter) -> bool {
    if counter.hit() <= 8 {
        host::log!("gfx: {what} at game address {addr:#x}, card address {gpu:#x}: off the 256-byte line");
    }
    let gathering = std::env::var("VICTORY_LISTEN").as_deref() == Ok("1") || matches!(std::env::var("VICTORY_UNWRITTEN").as_deref(), Ok("continue" | "ok"));
    if !gathering {
        host::stop!("gfx: a constant buffer off the 256-byte line with real constant buffers on (lane X's alignment patch missed a site; a null view)", ());
    }
    true
}

// exe: C-01#14
static CBVS: host::Counter = host::Counter::new("gfx: constant-buffer views (raw buffer views over the home)");
static CBVS_OFF16: host::Counter = host::Counter::new("gfx: constant-buffer views off the 16-byte line (remainder in the table)");

// exe: X-254
/// Slot 17: (desc {u64 address, u32 bytes}, dest). Agreed with lane D: every constant buffer is a
/// raw buffer view over the address's home, aligned down to 16 bytes and sized from the byte count
/// (reads past it give 0, as the console's do); the remainder goes in the table converted shaders
/// add to every constant read.
unsafe extern "system" fn dev_create_cbv(this: *mut c_void, desc: *const (u64, u32), h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_sampled(11, "dev_create_cbv");
    let _desc_make = descdiag::enter_make(descdiag::Part::MakeCbv, descdiag::ViewOrigin::Cbv);
    let game = h.ptr;
    texdump::clear(game);
    let fused = views::flat::mode() == views::flat::FlatMode::On;
    if !fused {
        views::set_twin(game, None);
    }
    let mut vw = views::ViewWrite::begin_for_write(game, fused);
    let Some(h) = vw.dest() else {
        return;
    };
    let dev = unsafe { typed::<ID3D12Device>(this) };
    let (addr, bytes) = if desc.is_null() { (0, 0) } else { unsafe { *desc } };
    descdiag::set_make_va(addr);
    views::set_owner(game, OWNER_AT | addr as usize, 0);
    let raw = |first: u64, n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    };
    if addr == 0 {
        if !vw.set_meta(0, [0; views::FACT_WORDS], 0, 0) {
            views::set_address(game, 0);
            views::set_remainder(game, 0);
            views::set_facts(game, [0; views::FACT_WORDS]);
        }
        return viewcache::srv(&dev, std::ptr::null_mut(), Some(&raw(0, 0)), h);
    }
    // exe: X-416. Constants in the graphics heap stay at the game's offsets in its one home (lane
    // B): shaders address that buffer by view offset, so no ring place of their own. A CBV always
    // views linear buffer memory (never a texture colocated at the same virtual address).
    tell_gpu_use(GpuUse::Buffer { va: addr, len: bytes as u64 });
    o3::record_cbv(game, addr, bytes);
    // The home is used inside this call only: lent (no reference counted on the graphics heap's
    // one buffer, which every recording thread's constant buffers are over).
    let Some(home) = mem::home_covering_lent(addr, bytes as u64, mem::Access::Read).or_else(|| mem::buffer_home(addr, mem::Access::Read).map(mem::HomeLent::from)) else {
        if !vw.set_meta(0, [0; views::FACT_WORDS], addr, 0) {
            views::set_address(game, addr);
        }
        host::log!("gfx: constant buffer at {addr:#x} ({bytes} bytes) has no home");
        host::stop!("gfx: a constant buffer at an address with no home (a null view)", return viewcache::srv(&dev, std::ptr::null_mut(), Some(&raw(0, 0)), h));
    };
    mem::card_reads_lent(&home, bytes as u64, mem::Use::View);
    if real_constants() {
        let facts = [3, 4, bytes.div_ceil(4), bytes, 0, 0x1688, 1, 0];
        if !vw.set_meta(0, facts, addr, 0) {
            views::set_address(game, addr);
            views::set_remainder(game, 0);
            views::set_facts(game, facts);
        }
        if bytes > 65536 {
            // A constant buffer view holds 64 KiB at most; the game declared this one a CBV.
            host::log!("gfx: a constant buffer of {bytes} bytes at {addr:#x}");
            host::stop!("gfx: a constant buffer over 64 KiB with real constant buffers on (a null view)", return viewcache::cbv(&dev, std::ptr::null_mut(), 0, 0, h));
        }
        if home.gpu != 0 && home.gpu % 256 == 0 {
            REAL_CBVS.hit();
            return viewcache::cbv_at(&dev, home.resource(), home.gpu, bytes, h, addr);
        }
        off_256("a constant-buffer view", addr, home.gpu, &CBVS_OFF256);
        return viewcache::cbv(&dev, std::ptr::null_mut(), 0, 0, h);
    }
    let rem = (home.offset % 16) as u32;
    if rem % 4 != 0 {
        if !vw.set_meta(0, [0; views::FACT_WORDS], addr, 0) {
            views::set_address(game, addr);
        }
        host::log!("gfx: constant buffer at {addr:#x}, home offset {:#x}", home.offset);
        host::stop!("gfx: a constant buffer off the 4-byte line (a null view)", return viewcache::srv(&dev, std::ptr::null_mut(), Some(&raw(0, 0)), h));
    }
    if rem != 0 {
        CBVS_OFF16.hit();
        if vw.is_cpu_heap() {
            OFF16_IN_HEAPS.hit();
        }
    }
    CBVS.hit();
    let span = (bytes as u64).min(home.contiguous) as u32;
    let facts = [3, 4, span.div_ceil(4), span, 0, 0x1688, 1, 0];
    if !vw.set_meta(rem, facts, addr, 0) {
        views::set_address(game, addr);
        views::set_remainder(game, rem);
        views::set_facts(game, facts);
    }
    let d = raw((home.offset - rem as u64) / 4, (rem + span).div_ceil(4).max(1));
    viewcache::srv_buf(&dev, home.resource(), &d, h, addr, true, home.is_buffer().then(|| home.offset.saturating_add(home.contiguous)));
}

/// A committed resource just made (`real`, a raw ID3D12Resource) counted against `owner` while it
/// is in card memory (mem's ledger).
fn card_owned(owner: &'static str, real: *mut c_void) {
    if let Some(r) = unsafe { ID3D12Resource::from_raw_borrowed(&real) } {
        mem::ledger::resource(owner, r);
    }
}

/// Diag, kept on: a resource gfx made as its address's own card home must still be that home
/// where the game uses it. Another home there means what the game renders into or copies and
/// what its views at the address read have parted (a processor-written texture of stream's took
/// the address), and a list may reach memory given back: a named stop.
fn still_home(o: *mut c_void, what: &str) {
    if !cfg!(debug_assertions) || o.is_null() || kind_of(o) != Some(Kind::Resource) || pre_resource(o).own_home.load(Relaxed) == 0 {
        return;
    }
    let at = pre_resource(o).at.load(Relaxed);
    let home = mem::home(at);
    if home.as_ref().is_some_and(|h| {
        h.resource.as_raw() == real_of(o)
            || (depth_alias::is_aliased_depth(real_of(o) as usize) && shared_area_overlaps(real_of(o) as usize, h.resource.as_raw() as usize))
    }) {
        return;
    }
    let now = home.map_or("none".to_string(), |h| format!("{:p} at offset {:#x}", h.resource.as_raw(), h.offset));
    // A gathering run (VICTORY_LISTEN=1, VICTORY_UNWRITTEN=continue or ok) counts it, logs it once
    // per address with both resources, and goes on: the run is for everything after it too.
    static GATHERING: OnceLock<bool> = OnceLock::new();
    let gathering = *GATHERING.get_or_init(|| std::env::var("VICTORY_LISTEN").as_deref() == Ok("1") || matches!(std::env::var("VICTORY_UNWRITTEN").as_deref(), Ok("continue" | "ok")));
    if gathering {
        STALE_HOMES.hit();
        static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
        if SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(at) {
            host::log!("gfx: {what} of the resource at {at:#x} ({:p}, its own card home), whose home there is now {now} (gathering run: counted, the run goes on)", real_of(o));
        }
        return;
    }
    host::log!("gfx: {what} of the resource at {at:#x} ({:p}, its own card home), whose home there is now {now}", real_of(o));
    host::stop!("gfx: a resource used after another took its address's home (a barrier, view or copy that no longer reaches what the game's views read)", ());
}

static STALE_HOMES: host::Counter = host::Counter::new("gfx: barriers, views and copies of a resource after another took its address's home (gathering runs; a stop otherwise)");

unsafe extern "system" fn dev_create_srv(this: *mut c_void, res: *mut c_void, desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_sampled(12, "dev_create_srv");
    let _desc_make = descdiag::enter_make(descdiag::Part::MakeSrv, descdiag::ViewOrigin::Srv);
    still_home(res, "a shader-resource view");
    let game = h.ptr;
    if kind_of(res) == Some(Kind::Resource) {
        descdiag::set_make_va(pre_resource(res).at.load(Relaxed));
    }
    texdump::clear(game);
    let fused = views::flat::mode() == views::flat::FlatMode::On;
    if !fused {
        views::set_remainder(h.ptr, 0);
        views::set_address(game, 0);
        views::set_twin(game, None);
    }
    let rd = (kind_of(res) == Some(Kind::Resource)).then(|| {
        if let Some(g) = pre_resource(res).game_desc().filter(|g| g.0.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            g.0
        } else {
            pc_desc_of(res).unwrap_or_else(|| unsafe { typed::<ID3D12Resource>(res).GetDesc() })
        }
    });
    let facts = srv_facts(rd, unsafe { desc.as_ref() });
    if !fused {
        views::set_facts(h.ptr, facts);
    }
    views::set_owner(h.ptr, res as usize, view_dim(rd, unsafe { desc.as_ref() }.map(|d| d.ViewDimension.0)));
    let mut vw = views::ViewWrite::begin_for_write(game, fused);
    let Some(h) = vw.dest() else {
        return;
    };
    unsafe {
        let dev = typed::<ID3D12Device>(this);
        if !desc.is_null() && (*desc).ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
            let loc = (*desc).Anonymous.RaytracingAccelerationStructure.Location;
            if fused && !vw.set_meta(0, facts, loc, 0) {
                views::set_facts(game, facts);
            }
            return title_structure_view(dev, game, loc, h);
        }
        if !desc.is_null() && (*desc).ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
            if res.is_null() {
                if fused && !vw.set_meta(0, facts, 0, 0) {
                    views::set_facts(game, facts);
                }
                return viewcache::srv(dev, res, Some(&raw_srv(0, 0)), h);
            }
            if rd.is_some_and(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
                BUFFER_VIEWS_OF_TEXTURES.hit();
                if fused && !vw.set_meta(0, facts, 0, 0) {
                    views::set_facts(game, facts);
                }
                return viewcache::srv(dev, std::ptr::null_mut(), Some(&raw_srv(0, 0)), h);
            }
            let b = (*desc).Anonymous.Buffer;
            let elem = srv_elem(&*desc);
            let rp = pre_resource(res);
            let base_va = rp.at.load(Relaxed);
            let va = base_va + b.FirstElement * elem;
            if base_va != 0 {
                let buf_len = rp.game_desc().map_or_else(|| rd.map_or(0, |d| d.Width), |g| g.0.Width);
                o3::record_srv(game, base_va, va, buf_len, *desc);
            }
            let (real, off, left) = part_at(res, b.FirstElement * elem);
            // Engine runs: the title's own view (typed, structured or raw) where its start lies on
            // its element's line in the real buffer (or a 64 KiB phase alias of its heap).
            let bf = if engine::on() { buffer_format((*desc).Format, b.StructureByteStride) } else { (*desc).Format };
            if engine::on() && !structured_on_host_raw(bf, b.StructureByteStride, b.Flags.0 & 1 != 0) {
                let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
                if let Some(r) = resolve_title_buffer(va, real, off, left, elem, b.NumElements, raw, bf, b.StructureByteStride, false) {
                    if fused {
                        let tid = raw_twin_intern(r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, false);
                        if !vw.set_meta(0, facts, va, tid) {
                            views::set_facts(game, facts);
                            views::set_address(game, va);
                            raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, false);
                        }
                    } else {
                        views::set_address(game, va);
                        raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, false);
                    }
                    let (f, stride) = title_buffer_form(bf, b.StructureByteStride);
                    let lim = if r.left == u64::MAX { rd.map(|d| d.Width) } else { Some(r.off.saturating_add(r.left)) };
                    return match r.kind {
                        TitleBufferKind::Standard { first } => {
                            let d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: f, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: r.clamped_n, StructureByteStride: stride, ..b } }, ..*desc };
                            viewcache::srv_buf(dev, r.real, &d, h, va, false, lim)
                        }
                        TitleBufferKind::ByteOffset => {
                            let d = card::D3D12ShaderResourceViewDescByteOffset {
                                format: f,
                                view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
                                shader_4_component_mapping: (*desc).Shader4ComponentMapping,
                                buffer_byte_offset: card::D3D12BufferSrvByteOffset {
                                    offset: r.off,
                                    size: r.clamped_n as u64 * elem,
                                    structure_byte_stride: stride,
                                    flags: b.Flags,
                                },
                            };
                            viewcache::srv_buf_byte_offset(dev, r.real, &d, h, va, false, lim)
                        }
                    };
                }
                note_engine_raw_view("srv", off, left, elem, b.NumElements, (*desc).Format.0, b.StructureByteStride);
            }
            let (first, n, rem) = raw_span(off, left, b.NumElements as u64 * elem, base_va + b.FirstElement * elem);
            if fused {
                if rem != 0 && vw.is_cpu_heap() {
                    OFF16_IN_HEAPS.hit();
                }
                if !vw.set_meta(rem, facts, va, 0) {
                    views::set_facts(game, facts);
                    views::set_address(game, va);
                    set_view_remainder(game, rem);
                }
            } else {
                views::set_address(game, va);
                set_view_remainder(game, rem);
            }
            let lim = if left == u64::MAX { rd.map(|d| d.Width) } else { Some(off.saturating_add(left)) };
            return viewcache::srv_buf(dev, real, &raw_srv(first, n), h, va, false, lim);
        }
        if fused && !vw.set_meta(0, facts, 0, 0) {
            views::set_facts(game, facts);
        }
        if let (Some(d), Some(rdesc)) = (desc.as_ref(), (kind_of(res) == Some(Kind::Resource)).then(|| rd).flatten()) {
            let rp = pre_resource(res);
            if !view_fits_desc(&rdesc, d.ViewDimension.0, false, rp.at.load(Relaxed)) {
                let ns = null_srv(d);
                texdump::note_srv(game, rp.at.load(Relaxed), None, rp.streamed.load(Relaxed), Some(&ns), 0, true);
                return viewcache::srv(dev, std::ptr::null_mut(), Some(&ns), h);
            }
        }
        if texdump::on() {
            let (va, streamed, r) = if kind_of(res) == Some(Kind::Resource) {
                let rp = pre_resource(res);
                (rp.at.load(Relaxed), rp.streamed.load(Relaxed), Some(typed::<ID3D12Resource>(res)))
            } else {
                (0, false, None)
            };
            texdump::note_srv(game, va, r, streamed, desc.as_ref(), 0, r.is_none());
        }
        let pc_rd = (kind_of(res) == Some(Kind::Resource)).then(|| pc_desc_of(res)).flatten();
        viewcache::srv_with_desc(dev, real_of(res), pc_rd, desc.as_ref(), h)
    }
}
static POOL_UAVS: host::Counter = host::Counter::new("gfx: unordered-access buffer views into the write-only pool (the card writes there: the pool needs card-writable memory)");

/// The census of unordered-access views into the write-only pool: each distinct range once (the
/// first 16 logged), and the bytes they cover, as a gauge (MB).
fn pool_uav(va: u64, len: u64) {
    if !mem::region_at(va as usize).is_some_and(|r| r.home == mem::Home::WriteOnlyPool) {
        return;
    }
    POOL_UAVS.hit();
    static SEEN: std::sync::RwLock<Option<std::collections::BTreeMap<u64, u64>>> = std::sync::RwLock::new(None);
    {
        let g = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().and_then(|m| m.get(&va)) == Some(&len) {
            return;
        }
    }
    let mut g = SEEN.write().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.insert(va, len).is_none() {
        if m.len() <= 16 {
            host::log!("gfx: an unordered-access view into the write-only pool at {va:#x}, {len} bytes");
        }
        // Bytes covered, overlaps counted once.
        let (mut end, mut bytes) = (0u64, 0u64);
        for (&a, &l) in m.iter() {
            let (s, e) = (a.max(end), a + l);
            if e > s {
                bytes += e - s;
            }
            end = end.max(e);
        }
        host::meter::gauge("gfx: write-only pool bytes the card writes (distinct unordered-access ranges) MB", (bytes >> 20) as f64);
        host::meter::gauge("gfx: write-only pool unordered-access ranges", m.len() as f64);
    }
}

unsafe extern "system" fn dev_create_uav(this: *mut c_void, res: *mut c_void, counter: *mut c_void, desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_sampled(13, "dev_create_uav");
    let _desc_make = descdiag::enter_make(descdiag::Part::MakeUav, descdiag::ViewOrigin::Uav);
    still_home(res, "an unordered-access view");
    let game = h.ptr;
    if kind_of(res) == Some(Kind::Resource) {
        descdiag::set_make_va(pre_resource(res).at.load(Relaxed));
    }
    texdump::clear(game);
    let fused = views::flat::mode() == views::flat::FlatMode::On;
    if !fused {
        views::set_remainder(h.ptr, 0);
        views::set_address(game, 0);
        views::set_twin(game, None);
    }
    let rd = (kind_of(res) == Some(Kind::Resource)).then(|| {
        if let Some(g) = pre_resource(res).game_desc().filter(|g| g.0.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            g.0
        } else {
            pc_desc_of(res).unwrap_or_else(|| unsafe { typed::<ID3D12Resource>(res).GetDesc() })
        }
    });
    let facts = uav_facts(rd, unsafe { desc.as_ref() });
    if !fused {
        views::set_facts(h.ptr, facts);
    }
    views::set_owner(h.ptr, res as usize, view_dim(rd, unsafe { desc.as_ref() }.map(|d| d.ViewDimension.0)));
    let mut vw = views::ViewWrite::begin_for_write(game, fused);
    let Some(h) = vw.dest() else {
        return;
    };
    unsafe {
        let dev = typed::<ID3D12Device>(this);
        let counter = if is_split(counter) {
            host::stop!("gfx: a view counter in a split resource (the view made without its counter)", std::ptr::null_mut())
        } else {
            counter
        };
        if !desc.is_null() && (*desc).ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
            if res.is_null() {
                if fused && !vw.set_meta(0, facts, 0, 0) {
                    views::set_facts(game, facts);
                }
                return viewcache::uav(dev, res, std::ptr::null_mut(), Some(&raw_uav(0, 0)), h);
            }
            if rd.is_some_and(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
                BUFFER_VIEWS_OF_TEXTURES.hit();
                if fused && !vw.set_meta(0, facts, 0, 0) {
                    views::set_facts(game, facts);
                }
                return viewcache::uav(dev, std::ptr::null_mut(), std::ptr::null_mut(), Some(&raw_uav(0, 0)), h);
            }
            if !counter.is_null() {
                host::stop!("gfx: a buffer view with a counter (a raw view has none: made without it)", ());
            }
            let b = (*desc).Anonymous.Buffer;
            let elem = uav_elem(&*desc);
            let rp = pre_resource(res);
            let base_va = rp.at.load(Relaxed);
            let va = base_va + b.FirstElement * elem;
            let span = b.NumElements as u64 * elem;
            if base_va != 0 {
                let buf_len = rp.game_desc().map_or_else(|| rd.map_or(0, |d| d.Width), |g| g.0.Width);
                o3::record_uav(game, base_va, va, buf_len, *desc);
            }
            pool_uav(va, span);
            bufwrites::record(va, span, bufwrites::KIND_UAV_VIEW);
            let (real, off, left) = part_at(res, b.FirstElement * elem);
            let bf = if engine::on() { buffer_format((*desc).Format, b.StructureByteStride) } else { (*desc).Format };
            if engine::on() && !structured_on_host_raw(bf, b.StructureByteStride, b.Flags.0 & 1 != 0) {
                let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
                if let Some(r) = resolve_title_buffer(va, real, off, left, elem, b.NumElements, raw, bf, b.StructureByteStride, true) {
                    if fused {
                        let tid = raw_twin_intern(r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                        if !vw.set_meta(0, facts, va, tid) {
                            views::set_facts(game, facts);
                            views::set_address(game, va);
                            raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                        }
                    } else {
                        views::set_address(game, va);
                        raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                    }
                    let (f, stride) = title_buffer_form(bf, b.StructureByteStride);
                    let lim = if r.left == u64::MAX { rd.map(|d| d.Width) } else { Some(r.off.saturating_add(r.left)) };
                    return match r.kind {
                        TitleBufferKind::Standard { first } => {
                            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: f, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: r.clamped_n, StructureByteStride: stride, ..b } }, ..*desc };
                            viewcache::uav_buf(dev, r.real, std::ptr::null_mut(), &d, h, va, lim)
                        }
                        TitleBufferKind::ByteOffset => {
                            let d = card::D3D12UnorderedAccessViewDescByteOffset {
                                format: f,
                                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                                    offset: r.off,
                                    size: r.clamped_n as u64 * elem,
                                    structure_byte_stride: stride,
                                    counter_offset_in_bytes: 0,
                                    flags: b.Flags,
                                },
                            };
                            viewcache::uav_buf_byte_offset(dev, r.real, std::ptr::null_mut(), &d, h, va, lim)
                        }
                    };
                }
                note_engine_raw_view("uav", off, left, elem, b.NumElements, (*desc).Format.0, b.StructureByteStride);
            }
            let (first, n, rem) = raw_span(off, left, b.NumElements as u64 * elem, base_va + b.FirstElement * elem);
            if fused {
                if rem != 0 && vw.is_cpu_heap() {
                    OFF16_IN_HEAPS.hit();
                }
                if !vw.set_meta(rem, facts, va, 0) {
                    views::set_facts(game, facts);
                    views::set_address(game, va);
                    set_view_remainder(game, rem);
                }
            } else {
                views::set_address(game, va);
                set_view_remainder(game, rem);
            }
            let lim = if left == u64::MAX { rd.map(|d| d.Width) } else { Some(off.saturating_add(left)) };
            return viewcache::uav_buf(dev, real, std::ptr::null_mut(), &raw_uav(first, n), h, va, lim);
        }
        if fused && !vw.set_meta(0, facts, 0, 0) {
            views::set_facts(game, facts);
        }
        let pc_rd = (kind_of(res) == Some(Kind::Resource)).then(|| pc_desc_of(res)).flatten();
        if let (Some(d), Some(rdesc)) = (desc.as_ref(), pc_rd.or(rd)) {
            if kind_of(res) == Some(Kind::Resource) && !view_fits_desc(&rdesc, d.ViewDimension.0, true, pre_resource(res).at.load(Relaxed)) {
                return viewcache::uav(dev, std::ptr::null_mut(), std::ptr::null_mut(), Some(&null_uav(d)), h);
            }
        }
        if let Some((r, v)) = uav_on_dropped(res, real_of(res), pc_rd, desc.as_ref()) {
            return viewcache::uav(dev, r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_raw()), std::ptr::null_mut(), Some(&v), h);
        }
        viewcache::uav_with_desc(dev, real_of(res), pc_rd, real_of(counter), desc.as_ref(), h)
    }
}

static BUFFER_VIEWS_OF_TEXTURES: host::Counter = host::Counter::new("gfx: buffer views whose resource is a texture (null: the PC refuses them)");
static UAV_ON_DROPPED: host::Counter = host::Counter::new("gfx: unordered-access views on a texture whose UAV flag was dropped (made null: its shader writes are lost; run-judged)");

/// A texture view for writing on a resource made without the flag (the format cannot take it
/// on this card, `caps::dropped`): a depth texture with a twin has it made on the twin (twin.rs);
/// any other is counted and named by size and format, and answered with a null view of the same
/// shape, so the device is never handed an invalid view. A run where that fires needs the PC form
/// for the surface. (The resource to make the view on, none for null; the view.)
fn uav_on_dropped(game_res: *mut c_void, real: *mut c_void, rdesc: Option<D3D12_RESOURCE_DESC>, desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> Option<(Option<ID3D12Resource>, D3D12_UNORDERED_ACCESS_VIEW_DESC)> {
    if real.is_null() {
        return None;
    }
    let d = match rdesc {
        Some(d) => d,
        None => {
            let r = unsafe { ID3D12Resource::from_raw_borrowed(&real) }?;
            unsafe { r.GetDesc() }
        }
    };
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        // WS3 Track 3A: depth texture created natively with ALLOW_DEPTH_STENCIL |
        // ALLOW_UNORDERED_ACCESS (no colour twin). Map view format via the Agility 1.621 table
        // and preserve PlaneSlice for planar D32S8.
        if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
            let maybe_twin = try_pre_resource(game_res).map_or(true, |r| r.has_twin.load(Acquire));
            if !(maybe_twin && twin::ANY.load(Relaxed) && twin::of(real as usize).is_some()) {
                let mut v = desc.copied().unwrap_or_else(|| {
                    if d.DepthOrArraySize > 1 {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                                    ArraySize: d.DepthOrArraySize as u32,
                                    ..Default::default()
                                },
                            },
                            ..Default::default()
                        }
                    } else {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                            ..Default::default()
                        }
                    }
                });
                let v_pc_fmt = if v.Format.0 == 0 { v.Format } else { pc_format(v.Format) };
                let plane = twin::view_plane(&D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: v_pc_fmt, ..v });
                if let Some(native_fmt) = twin::native_depth_uav_format(d.Format, plane) {
                    v.Format = native_fmt;
                    if v.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
                        v.Anonymous.Texture2D.PlaneSlice = plane;
                    } else if v.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY {
                        v.Anonymous.Texture2DArray.PlaneSlice = plane;
                    }
                    let n = twin::NATIVE_DEPTH_UAV_VIEWS.hit();
                    if n <= 8 {
                        host::log!(
                            "gfx: native depth UAV: game format {} -> native format {} dim {} plane {} on {}x{}x{} format {}",
                            desc.map_or(0, |x| x.Format.0),
                            v.Format.0,
                            v.ViewDimension.0,
                            plane,
                            d.Width,
                            d.Height,
                            d.DepthOrArraySize,
                            d.Format.0,
                        );
                    }
                    let r = unsafe { ID3D12Resource::from_raw_borrowed(&real) }?.clone();
                    return Some((Some(r), v));
                }
            }
        }
        return None;
    }
    let maybe_twin = try_pre_resource(game_res).map_or(true, |r| r.has_twin.load(Acquire));
    if let Some(t) = maybe_twin.then(|| twin::of(real as usize)).flatten() {
        let twin_view_n = twin::VIEWS.hit();
        t.seen(0);
        let mut v = desc.copied().unwrap_or(D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { ArraySize: d.DepthOrArraySize as u32, ..Default::default() } },
            ..Default::default()
        });
        if twin_view_n <= 8 {
            host::log!("gfx: a depth twin view: game format {} dimension {} plane {} on {}x{}x{} format {}{}", v.Format.0, v.ViewDimension.0, twin::view_plane(&v), d.Width, d.Height, d.DepthOrArraySize, d.Format.0, if t.plane(twin::view_plane(&v)).is_none() { " (no twin of that plane: null)" } else { "" }); // lane H: the plane
        }
        // The plane it names: the twin of that plane, its plane 0.
        let plane = twin::view_plane(&v);
        unsafe {
            if v.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D {
                v.Anonymous.Texture2D.PlaneSlice = 0;
            } else if v.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY {
                v.Anonymous.Texture2DArray.PlaneSlice = 0;
            }
        }
        let Some((r, twin_fmt)) = t.plane_with_fmt(plane) else {
            twin::NO_PLANE.hit();
            v.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
            return Some((None, v));
        };
        v.Format = twin::view_format_for(pc_format(v.Format), twin_fmt);
        return Some((Some(r.clone()), v));
    }
    UAV_ON_DROPPED.hit();
    host::log!("gfx: an unordered-access view on {}x{}x{} format {} ({} levels), made without the flag: the view is null, its writes are lost; from {}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels, host::callers(4));
    let mut v = desc.copied().unwrap_or(D3D12_UNORDERED_ACCESS_VIEW_DESC { ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() });
    v.Format = if v.Format.0 == 0 { windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT } else { pc_format(v.Format) };
    Some((None, v))
}
unsafe extern "system" fn dev_create_rtv(this: *mut c_void, res: *mut c_void, desc: *const D3D12_RENDER_TARGET_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_at(14, "dev_create_rtv");
    census_target(h.ptr, res, unsafe { desc.as_ref() }.map(|d| d.Format.0 as u32));
    still_home(res, "a render-target view");
    let _shown = Shown(h.ptr);
    let Some(h) = dest(h) else { return };
    unsafe {
        let (v, r) = pc::<ID3D12Device>(this);
        let mut d = desc.as_ref().map(|d| D3D12_RENDER_TARGET_VIEW_DESC { Format: pcrange::format(d.Format, "a render-target view"), ..*d });
        let mut real = real_of(res);
        if let Some(d) = d.as_mut() {
            d.Format = packed_view(real, d.Format);
        }
        if !real.is_null() && try_pre_resource(res).is_some_and(|rp| rp.has_twin.load(Acquire)) && twin::of(real as usize).is_some() {
            twin::TARGETS.hit();
        }
        let pc_rd = if !real.is_null() { pc_desc_of(res) } else { None };
        if !viewcache::target_fits_desc(pc_rd.as_ref(), d.map_or(0, |d| d.ViewDimension.0), false) {
            // A null target needs a description with a format.
            let f = d.map(|d| d.Format).filter(|f| f.0 != 0).unwrap_or(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
            d = Some(D3D12_RENDER_TARGET_VIEW_DESC { Format: f, ViewDimension: d.map_or(D3D12_RTV_DIMENSION_TEXTURE2D, |d| d.ViewDimension), ..d.unwrap_or_default() });
            real = std::ptr::null_mut();
        }
        let f = d.map(|d| d.Format.0 as u32).filter(|&f| f != 0).or_else(|| pc_rd.map(|d| d.Format.0 as u32));
        RTV_FORMATS.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(std::collections::HashMap::new).insert(h.ptr, if real.is_null() { 0 } else { f.unwrap_or(0) });
        present::note_rtv_view(h.ptr, real);
        writers::view(h.ptr, real);
        (v.CreateRenderTargetView)(r, real, d.as_ref().map_or(std::ptr::null(), |d| d as *const _), h)
    }
}

/// Target views' formats by their real handle (0: a null view, whose writes go nowhere).
static RTV_FORMATS: std::sync::RwLock<Option<std::collections::HashMap<usize, u32>>> = std::sync::RwLock::new(None);
static TARGET_MISMATCHES: host::Counter = host::Counter::new("gfx: draws whose bound target formats differ from their pipeline's (drawn with its variant in the bound formats)");

/// At a draw after the pipeline or the targets changed: the bound target formats against the
/// pipeline's; where they differ, the pipeline's variant in the bound formats on the PC list
/// (made at the first such draw), the pipeline itself again where they agree.
// ponytail: indirect draws are not checked; a fade-form draw takes the pipeline's own formats.
fn check_targets(list: *mut c_void) {
    let lp = pre_list(list);
    if !lp.rt_dirty.swap(false, Relaxed) {
        return;
    }
    let _part = part(204, "part target formats checked");
    let p = lp.pipeline.load(Relaxed);
    if p.is_null() || real_of(p).is_null() {
        return;
    }
    let pp = pre_pipeline(p);
    let (want, have) = (pp.rt_formats(), lp.rt_formats());
    let mut formats = [0u32; 8];
    for i in 0..8 {
        if want[i] != 0 && have[i] != 0 && want[i] != have[i] {
            formats[i] = have[i];
        }
    }
    let variant = if formats == [0; 8] {
        None
    } else {
        if TARGET_MISMATCHES.hit() <= 16 {
            host::log!("gfx: pipeline {} declares target formats {want:?}, the list binds {have:?}", pp.number.load(Relaxed));
        }
        pp.made().and_then(|m| m.variants.as_ref()).and_then(|v| v.get(formats))
    };
    let now = variant.as_ref().map_or(real_of(p), |v| v.as_raw());
    if lp.pc_pipeline.swap(now, Relaxed) != now {
        unsafe {
            let (v, r) = pc::<List>(list);
            (v.SetPipelineState)(r, now)
        }
    }
    // The variant lives in the pipeline's Variants for the pipeline's life.
    lp.variant.store(if variant.is_some() { now } else { std::ptr::null_mut() }, Relaxed);
}
static DSV_ALIASED_LIVE: AtomicUsize = AtomicUsize::new(0);
static DSV_ALIASED: std::sync::RwLock<Option<std::collections::HashMap<usize, usize>>> = std::sync::RwLock::new(None);

pub(crate) fn dsv_aliased_forget_res(real: usize) {
    if DSV_ALIASED_LIVE.load(Acquire) == 0 {
        return;
    }
    if let Some(m) = DSV_ALIASED.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.retain(|_, &mut r| r != real);
        DSV_ALIASED_LIVE.store(m.len(), Release);
    }
}

fn dsv_aliased_lookup(h: usize) -> Option<usize> {
    if DSV_ALIASED_LIVE.load(Acquire) == 0 {
        return None;
    }
    DSV_ALIASED.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&h).copied())
}

unsafe extern "system" fn dev_create_dsv(this: *mut c_void, res: *mut c_void, desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_at(15, "dev_create_dsv");
    still_home(res, "a depth-stencil view");
    let _shown = Shown(h.ptr);
    let Some(h) = dest(h) else { return };
    unsafe {
        let (v, r) = pc::<ID3D12Device>(this);
        let mut d = desc.as_ref().map(|d| D3D12_DEPTH_STENCIL_VIEW_DESC { Format: pcrange::format(d.Format, "a depth-stencil view"), ..*d });
        let mut real = real_of(res);
        let rp = try_pre_resource(res);
        let maybe_twin = rp.map_or(true, |r| r.has_twin.load(Acquire));
        if let Some(t) = (maybe_twin && twin::ANY.load(Relaxed)).then(|| twin::of(real as usize)).flatten() {
            twin::DEPTH_VIEWS.hit(); // lane H
            t.seen(1);
        }
        let pc_rd = if !real.is_null() { pc_desc_of(res) } else { None };
        if !viewcache::target_fits_desc(pc_rd.as_ref(), d.map_or(0, |d| d.ViewDimension.0), true) {
            let f = d.map(|d| d.Format).filter(|f| f.0 != 0).unwrap_or(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT);
            d = Some(D3D12_DEPTH_STENCIL_VIEW_DESC { Format: f, ViewDimension: d.map_or(D3D12_DSV_DIMENSION_TEXTURE2D, |d| d.ViewDimension), ..d.unwrap_or_default() });
            real = std::ptr::null_mut();
        }
        let dsv_flags = d.map_or(0, |d| d.Flags.0);
        let ro_dsv = if pc_rd.is_some_and(|rd| planar(rd.Format)) {
            (dsv_flags & (D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 | D3D12_DSV_FLAG_READ_ONLY_STENCIL.0))
                == (D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 | D3D12_DSV_FLAG_READ_ONLY_STENCIL.0)
        } else {
            (dsv_flags & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0) != 0
        };
        writers::view_with_ro(h.ptr, real, ro_dsv);
        let is_aliased = !real.is_null()
            && rp.map_or(true, |r| r.is_depth_aliased.load(Acquire))
            && depth_alias::is_aliased_depth(real as usize);
        if is_aliased {
            let mut g = DSV_ALIASED.write().unwrap_or_else(|e| e.into_inner());
            let m = g.get_or_insert_with(Default::default);
            m.insert(h.ptr, real as usize);
            DSV_ALIASED_LIVE.store(m.len(), Release);
        } else if DSV_ALIASED_LIVE.load(Acquire) != 0 {
            if let Some(m) = DSV_ALIASED.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
                if m.remove(&h.ptr).is_some() {
                    DSV_ALIASED_LIVE.store(m.len(), Release);
                }
            }
        }
        if draw_facts_wanted() {
            let what = match ID3D12Resource::from_raw_borrowed(&real) {
                Some(t) => {
                    let td = pc_rd.unwrap_or_else(|| t.GetDesc());
                    let (mut hp, mut hf) = (D3D12_HEAP_PROPERTIES::default(), D3D12_HEAP_FLAGS(0));
                    let heap = t.GetHeapProperties(Some(&mut hp), Some(&mut hf)).is_ok();
                    format!("{}x{}x{} format {} levels {} samples {} flags {:#x}, {}", td.Width, td.Height, td.DepthOrArraySize, td.Format.0, td.MipLevels, td.SampleDesc.Count, td.Flags.0, if heap { format!("heap type {}", hp.Type.0) } else { "reserved (no heap of its own)".into() })
                }
                None => "no resource (a null view)".into(),
            };
            let view = d.map_or("no description".to_string(), |d| format!("view format {} dimension {} flags {:#x}", d.Format.0, d.ViewDimension.0, d.Flags.0));
            DSV_FACTS.lock().unwrap().get_or_insert_with(Default::default).insert(h.ptr, format!("{real:p}: {what}; {view}"));
            DSV_REAL.lock().unwrap().get_or_insert_with(Default::default).insert(h.ptr, real as usize);
        }
        (v.CreateDepthStencilView)(r, real, d.as_ref().map_or(std::ptr::null(), |d| d as *const _), h)
    }
}
/// Cached `GetDescriptorHandleIncrementSize` per standard heap type (0..4) for the active device.
#[inline]
fn cached_desc_increment(dev: &ID3D12Device, ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> usize {
    static INCR: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
    let idx = ty.0 as usize;
    if idx < 4 {
        let v = INCR[idx].load(Relaxed);
        if v != 0 {
            return v as usize;
        }
        let n = unsafe { dev.GetDescriptorHandleIncrementSize(ty) };
        if n != 0 {
            INCR[idx].store(n, Relaxed);
        }
        return n as usize;
    }
    (unsafe { dev.GetDescriptorHandleIncrementSize(ty) }) as usize
}

// exe: C-01#14
unsafe extern "system" fn dev_copy_descriptors_simple(this: *mut c_void, n: u32, dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE, ty: D3D12_DESCRIPTOR_HEAP_TYPE) {
    let _ours = crate::ours_sampled(16, "dev_copy_descriptors_simple");
    let dev = unsafe { typed::<ID3D12Device>(this) };
    // The console's heap type 4 (its unbounded sampler heap) is the PC's sampler heap, as at a
    // heap's creation and at the increment's size: a copy of that type is a sampler copy (sent
    // with type 4 Direct3D 12 has no such heap type and the copy is not made).
    if ty.0 == 4 {
        TYPE4_COPIES.hit();
    }
    let ty = pcrange::descriptor_heap_type(ty);
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        if let Some(v) = views::get() {
            if v.game_slot(dst.ptr).is_some() || v.game_slot(src.ptr).is_some() {
                for i in 0..n as usize {
                    views::copy_descriptor_fused(dst.ptr + i * views::RECORD, src.ptr + i * views::RECORD);
                }
                return;
            }
        }
    }
    let incr = cached_desc_increment(dev, ty);
    let step = game_step(ty, incr);
    let (Some(d), Some(s)) = (dest(dst), dest(src)) else { return };
    // Between the game's CPU-only CBV/SRV/UAV heaps: try COW refcount-aliasing first (zero
    // CopyDescriptorsSimple); fall back to D3D12 copy for any slot not backed by a COW host slot.
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        let mut all_aliased = true;
        for i in 0..n as usize {
            let di = dst.ptr + i * step;
            let si = src.ptr + i * step;
            if views::copy_cpu_heap_cbv_srv_uav(di, si) {
                continue;
            }
            all_aliased = false;
            views::copy_remainder(di, si);
            views::truth::copied(di, si);
            descdiag::d5_carry_only(di, si);
            if draw_facts_wanted() {
                viewcache::live::copied(d.ptr + i * incr, s.ptr + i * incr);
            }
            unsafe {
                dev.CopyDescriptorsSimple(
                    1,
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: d.ptr + i * incr },
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s.ptr + i * incr },
                    ty,
                );
            }
        }
        let _ = all_aliased;
        return;
    }
    if draw_facts_wanted() {
        for i in 0..n as usize {
            viewcache::live::copied(d.ptr + i * incr, s.ptr + i * incr);
        }
        if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            let mut g = SAMPLER_SLOTS.lock().unwrap();
            let m = g.get_or_insert_with(Default::default);
            for i in 0..n as usize {
                if m.contains(&(s.ptr + i * incr)) {
                    m.insert(d.ptr + i * incr);
                } else {
                    m.remove(&(d.ptr + i * incr));
                }
            }
        }
    }
    unsafe { dev.CopyDescriptorsSimple(n, d, s, ty) };
}

// exe: X-113
/// Slot 26, GetCustomHeapProperties. The game's call passes the return buffer first and the
/// device second: (out, device, node mask, heap type).
unsafe extern "system" fn dev_custom_heap_properties(out: *mut D3D12_HEAP_PROPERTIES, this: *mut c_void, _node: u32, ty: D3D12_HEAP_TYPE) -> *mut D3D12_HEAP_PROPERTIES {
    let _ours = crate::ours_at(17, "dev_custom_heap_properties");
    unsafe { *out = typed::<ID3D12Device>(this).GetCustomHeapProperties(0, ty) };
    out
}

/// The conversion of a texture read back from the card into the console layout (lane E's
/// stream::layout::rows_to_console): (the game's description, subresource, the PC copy footprint's
/// rows, row pitch, plane pitch, the whole texture's console bytes) -> converted.
pub type TextureReadback = fn(&D3D12_RESOURCE_DESC1, u32, &[u8], usize, usize, &mut [u8]) -> bool;
static TEXTURE_READBACK: OnceLock<TextureReadback> = OnceLock::new();
/// `stream` registers it once (lane E); gfx's copies out of a texture's home call it.
pub fn on_texture_copy_out(f: TextureReadback) {
    if TEXTURE_READBACK.set(f).is_err() {
        host::stop!("gfx: on_texture_copy_out registered twice (the first kept)", ());
    }
}

/// `stream` registers the console's size for the textures it reads in the console layout: what
/// the console's driver answers at slot 25, and so how the game packs them (lane E).
static CONSOLE_SIZE: OnceLock<fn(&D3D12_RESOURCE_DESC1) -> Option<(u64, u64)>> = OnceLock::new();
pub fn on_console_size(f: fn(&D3D12_RESOURCE_DESC1) -> Option<(u64, u64)>) {
    if CONSOLE_SIZE.set(f).is_err() {
        host::stop!("gfx: on_console_size registered twice", return);
    }
}
static CONSOLE_SIZES: host::Counter = host::Counter::new("gfx: allocation sizes answered in the console layout (stream's)");

static ALLOCATION_INFO: host::Counter = host::Counter::new("gfx: resource allocation sizes asked (slot 25)");

// exe: X-113 (the same return form as slot 26); C-07 (open: lane X to confirm the sites)
/// Slot 25, GetResourceAllocationInfo with the console's return form: (return buffer, device,
/// visible mask, count, D3D12_RESOURCE_DESC array) -> the return buffer (WARP probe: one
/// 3840x2160 texture with console flag bits 0x300000). The PC's own size and alignment for the
/// descriptions with the console's flag bits dropped: the game sizes its ranges from it, and the
/// resources made there are the PC's.
unsafe extern "system" fn dev_allocation_info(out: *mut D3D12_RESOURCE_ALLOCATION_INFO, this: *mut c_void, _mask: u32, n: u32, descs: *const D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let _ours = crate::ours_at(18, "dev_allocation_info");
    let alloc_n = ALLOCATION_INFO.hit();
    let given = unsafe { params(descs, n) };
    unsafe { *out = allocation_answer(typed::<ID3D12Device>(this), &given) };
    if alloc_n <= 16 {
        let a = unsafe { *out };
        let d = given.first().map(|g| GameDesc::of1(&pc_desc1(&desc1_of(g))).0).unwrap_or_default();
        host::log!("gfx: allocation of dim {} {}x{}x{} levels {} format {} flags {:#x}: {} bytes, alignment {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, a.SizeInBytes, a.Alignment);
    }
    out
}

fn desc1_of(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: d.Alignment, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() }
}

/// Slot 25's answer for the game's descriptions `given` on `dev` (output.rs asks it too, for the
/// surfaces the game is about to make).
pub(crate) fn allocation_answer(dev: &ID3D12Device, given: &[D3D12_RESOURCE_DESC]) -> D3D12_RESOURCE_ALLOCATION_INFO {
    let (descs, n) = (given.as_ptr(), given.len() as u32);
    let ds1: Vec<D3D12_RESOURCE_DESC1> = unsafe { params(descs, n) }
        .into_iter()
        .map(|d| pc_desc1(&D3D12_RESOURCE_DESC1 { Dimension: d.Dimension, Alignment: d.Alignment, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default() }))
        .collect();
    let mut out = allocation_of(dev, &ds1);
    // The game packs its own fixed pools by these sizes. A texture we make larger than the
    // console's (D16S8 as D32S8, a packed 16-bit target as R8G8B8A8) is still answered at the
    // console's size, or the pool overflows and the game traps (gate5c: a 33 MB
    // target past the end of a 712 MB pool). Our real texture is a resource of its own.
    if let ([g], [pc]) = (unsafe { params(descs, n) }.as_slice(), ds1.as_slice()) {
        if let Some(sd) = size_desc(g.Format, pc) {
            let a = allocation_of(dev, &[sd]);
            if a.SizeInBytes != u64::MAX && a.SizeInBytes < out.SizeInBytes {
                CONSOLE_SIZED.hit();
                out = a;
            }
        }
    }
    // A texture stream reads in the console layout: the console's own size (the game packs its
    // textures by it); the rest keep the PC's answer.
    if let (Some(f), [d]) = (CONSOLE_SIZE.get(), unsafe { params(descs, n) }.as_slice()) {
        let d1 = D3D12_RESOURCE_DESC1 {
            Dimension: d.Dimension, Alignment: d.Alignment, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels,
            Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags, ..Default::default()
        };
        if let Some((bytes, align)) = f(&d1) {
            CONSOLE_SIZES.hit();
            out = D3D12_RESOURCE_ALLOCATION_INFO { SizeInBytes: bytes, Alignment: align };
        }
    }
    out
}

/// The streaming page pool the game registered (slot 74): its address and 64 KiB page count.
static PAGE_POOL: OnceLock<(u64, u32)> = OnceLock::new();

// exe: X-361, X-362, X-363, X-364, X-365
/// Slot 74: (device, pool address, page count, out index) -> HRESULT, once: the game names its
/// streaming page pool. The game never reads the index (0) and traps on a failure. The pool's
/// mappings arrive later through the copy queue's slot 31, by the pool's address.
unsafe extern "system" fn dev_register_page_pool(_this: *mut c_void, va: u64, pages: u32, out: *mut u32) -> HRESULT {
    let _ours = crate::ours_at(19, "dev_register_page_pool");
    if PAGE_POOL.set((va, pages)).is_err() {
        host::log!("gfx: a second page pool at {va:#x} ({pages} pages)");
        host::stop!("gfx: the streaming page pool registered twice (the first kept)", ());
    }
    host::log!("gfx: streaming page pool at {va:#x}, {pages} pages of 64 KiB");
    if !out.is_null() {
        unsafe { *out = 0 };
    }
    S_OK
}

pub(crate) static TYPE4_COPIES: host::Counter = host::Counter::new("gfx: descriptor copies of the console's heap type 4 (unbounded samplers) made as sampler copies");
static SAMPLERS_MADE: host::Counter = host::Counter::new("gfx: samplers made from the console's description (slot 61)");
/// The console's sampler description as D3D12's (X-351): filter parts at +4 (mag: 3 anisotropic,
/// 1 linear, 2 point), +8 (min, the same), +0xc (mip: 2 linear, 1 point), +0x14 (reduction: 0
/// standard or comparison, 1 minimum, 2 maximum); address U/V/W at +0x18; LOD range at +0x24;
/// the two biases at +0x2c and +0x30; anisotropy at +0x34; comparison at +0x40 (1 when the
/// filter has none); border colour at +0x44.
/// Console sampler descriptor holds MipLODBias at +0x2c and MipLODBiasSecondary at +0x30;
/// standard helper puts a PC bias in the first; the game's builder puts its bias in the second and
/// leaves the first 0. The PC has one bias: their sum, so that neither form is lost (that the
/// card adds the two is not read anywhere: each form sets one of them only, counted).
fn console_sampler(c: *const u8) -> D3D12_SAMPLER_DESC {
    static BIAS_FIRST: host::Counter = host::Counter::new("gfx: console samplers with a bias in MipLODBias (+0x2c)");
    static BIAS_SECOND: host::Counter = host::Counter::new("gfx: console samplers with a bias in MipLODBiasSecondary (+0x30)");
    static UNREAD: host::Counter = host::Counter::new("gfx: console samplers with a field set that the PC sampler does not carry (flags, Z filter, anisotropy bias or threshold, performance or min-mip words: the first forms logged)");
    let u = |o: usize| unsafe { std::ptr::read_unaligned(c.add(o) as *const u32) };
    let f = |o: usize| f32::from_bits(u(o));
    let bias = [f(0x2c), f(0x30)].map(|b| if b.is_nan() { 0.0 } else { b });
    if bias[0] != 0.0 {
        BIAS_FIRST.hit();
    }
    if bias[1] != 0.0 {
        BIAS_SECOND.hit();
    }
    // Diag: the first distinct forms as the game wrote them (which fields it sets at all).
    {
        static SEEN: std::sync::Mutex<Vec<[u32; 12]>> = std::sync::Mutex::new(Vec::new());
        let form = [u(0), u(4), u(8), u(0xc), u(0x10), u(0x14), u(0x2c), u(0x30), u(0x34), u(0x38), u(0x3c), u(0x40)];
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 24 && !seen.contains(&form) {
            seen.push(form);
            host::log!(
                "gfx: console sampler form: flags {:#x}, mag {} min {} mip {} z {} mode {}, biases {} and {}, anisotropy {} (bias {}, threshold {}), comparison {}, words past the border colour {:x?}",
                form[0], form[1], form[2], form[3], form[4], form[5], bias[0], bias[1], form[8], f(0x38), form[10], form[11], [u(0x54), u(0x58), u(0x5c), u(0x60), u(0x64), u(0x68)]
            );
        }
    }
    if u(0) != 0 || u(0x38) != 0 || u(0x3c) != 0 || (0x54..0x6c).step_by(4).any(|o| u(o) != 0) {
        UNREAD.hit();
    }
    let (mag, min, mip) = (u(4), u(8), u(0xc));
    let cmp = u(0x40);
    let reduction = match u(0x14) {
        1 => 2,
        2 => 3,
        // ponytail: a comparison filter with NEVER (1) reads as a standard one; the console
        // writes 1 for filters without comparison (X-351), so the two cannot be told apart.
        _ if cmp != 1 => 1,
        _ => 0,
    };
    let filter = if mag == 3 || min == 3 {
        0x55 | (reduction << 7)
    } else {
        ((min == 1) as i32) << 4 | ((mag == 1) as i32) << 2 | (mip == 2) as i32 | (reduction << 7)
    };
    let mode = |o: usize| {
        let m = u(o);
        if !(1..=5).contains(&m) {
            host::log!("gfx: console sampler address mode {m} at +{o:#x}");
            return host::stop!("gfx: a console sampler address mode with no Direct3D 12 match (wrap)", D3D12_TEXTURE_ADDRESS_MODE_WRAP);
        }
        D3D12_TEXTURE_ADDRESS_MODE(m as i32)
    };
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(filter),
        AddressU: mode(0x18),
        AddressV: mode(0x1c),
        AddressW: mode(0x20),
        // Direct3D 12's bias range; a value past it fails validation in a void call.
        MipLODBias: (bias[0] + bias[1]).clamp(-16.0, 15.99),
        MaxAnisotropy: u(0x34).clamp(1, 16),
        ComparisonFunc: pcrange::comparison(cmp),
        BorderColor: [f(0x44), f(0x48), f(0x4c), f(0x50)],
        // NaN is no level the PC takes: none at the bottom, all at the top.
        MinLOD: if f(0x24).is_nan() { 0.0 } else { f(0x24) },
        MaxLOD: if f(0x28).is_nan() { f32::MAX } else { f(0x28).max(if f(0x24).is_nan() { 0.0 } else { f(0x24) }) },
    }
}

// exe: X-350, X-351, X-352
/// Slot 61: (device, console sampler description*, CPU handle in the game's processor-only
/// sampler heap); the game then copies it into its visible sampler heap through slot 24.
unsafe extern "system" fn dev_create_sampler(this: *mut c_void, desc: *const u8, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_at(20, "dev_create_sampler");
    let sampler_n = SAMPLERS_MADE.hit();
    let d = console_sampler(desc);
    if sampler_n <= 4 {
        host::log!("gfx: sampler filter {:#x} address {}/{}/{} lod {}..{} bias {} aniso {} compare {}", d.Filter.0, d.AddressU.0, d.AddressV.0, d.AddressW.0, d.MinLOD, d.MaxLOD, d.MipLODBias, d.MaxAnisotropy, d.ComparisonFunc.0);
    }
    if let Some(h) = dest(h) {
        if draw_facts_wanted() {
            SAMPLER_SLOTS.lock().unwrap().get_or_insert_with(Default::default).insert(h.ptr);
        }
        unsafe { typed::<ID3D12Device>(this).CreateSampler(&d, h) };
    }
}

// exe: X-338, X-339, X-340, X-341
/// The console runtime takes a committed resource's memory through the title's allocation hook
/// with these attributes; the game's callback serves them from its own 64 MiB block per frame
/// set and traps unless the frame resources used it up (budget left under 2 MiB).
const COMMITTED_ATTRS: u64 = (0x80 << 16) | 0x8000;
static HOOKED: host::Counter = host::Counter::new("gfx: committed card resources given memory through the title's allocation hook");

/// A committed card resource gets its address the console's way: its PC size from the hook,
/// then the address answers as the resource's (slot 11) with the real resource as its home.
fn hook_memory(heap: D3D12_HEAP_TYPE, size: u64) -> Option<(usize, u64)> {
    if heap != D3D12_HEAP_TYPE_DEFAULT {
        return None;
    }
    let va = mem::xmem_alloc(size as usize, COMMITTED_ATTRS) as usize;
    if va == 0 {
        host::log!("gfx: the allocation hook gave no memory for a committed resource of {size} bytes");
        host::stop!("gfx: the title's allocation hook refused a committed resource", return None);
    }
    HOOKED.hit();
    Some((va, size))
}
fn give_hooked(o: *mut Obj, real: &ID3D12Resource, hooked: Option<(usize, u64)>) {
    if let Some((va, size)) = hooked {
        mem::set_home(va, size as usize, real, 0);
        let rp = pre_resource(o as *mut c_void);
        rp.at.store(va as u64, Relaxed);
        rp.hooked.store(size, Relaxed);
    }
}

// exe: X-426, X-427
/// Slot 108, GetResourceAllocationInfo2's shape in slot 25's return form: (return buffer, device,
/// mask 1, count 1, D3D12_RESOURCE_DESC1 (its first 0x38 bytes are a D3D12_RESOURCE_DESC), one
/// D3D12_RESOURCE_ALLOCATION_INFO1) -> return buffer. The game always passes one description.
unsafe extern "system" fn dev_allocation_info1(out: *mut D3D12_RESOURCE_ALLOCATION_INFO, this: *mut c_void, mask: u32, n: u32, descs: *const D3D12_RESOURCE_DESC, infos: *mut D3D12_RESOURCE_ALLOCATION_INFO1) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let _ours = crate::ours_at(21, "dev_allocation_info1");
    if n != 1 {
        host::log!("gfx: slot 108 with {n} descriptions");
        host::stop!("gfx: slot 108 with several descriptions (their stride is not confirmed: C-12; all sized, the first one's details written)", ());
    }
    let r = unsafe { dev_allocation_info(out, this, mask, n, descs) };
    if !infos.is_null() {
        let a = unsafe { *out };
        unsafe { *infos = D3D12_RESOURCE_ALLOCATION_INFO1 { Offset: 0, Alignment: a.Alignment, SizeInBytes: a.SizeInBytes } };
    }
    r
}

// Lane X (orchestrator, 2026-11-27): on device removal the game calls device +0x190 with two
// handlers, then +0x420(3). Neither is answered yet: each stops with a clear line.
unsafe extern "system" fn dev_removal_handlers(_this: *mut c_void, a: usize, b: usize, c: usize) {
    let _ours = crate::ours_at(22, "dev_removal_handlers");
    host::log!("gfx: the game is handling a device removal (device slot 50, handlers {a:#x} {b:#x} {c:#x}); reason {:?}", device().map(|d| unsafe { d.GetDeviceRemovedReason() }));
    host::stop!("gfx: the device was removed (the game's removal path, device slot 50, is not answered)", ());
}
unsafe extern "system" fn dev_removal_step(_this: *mut c_void, step: u32) {
    let _ours = crate::ours_at(23, "dev_removal_step");
    host::log!("gfx: the game is handling a device removal (device slot 132, {step}); reason {:?}", device().map(|d| unsafe { d.GetDeviceRemovedReason() }));
    host::stop!("gfx: the device was removed (the game's removal path, device slot 132, is not answered)", ());
}

// exe: C-01#14
unsafe extern "system" fn dev_create_committed(this: *mut c_void, props: *const D3D12_HEAP_PROPERTIES, flags: D3D12_HEAP_FLAGS, desc: *const D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, clear: *const D3D12_CLEAR_VALUE, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(24, "dev_create_committed");
    note(Kind::Resource, riid);
    let mut real = std::ptr::null_mut();
    let pd = unsafe { *desc };
    let game = GameDesc(pd);
    let p1 = pc_desc1(&D3D12_RESOURCE_DESC1 { Flags: pd.Flags, Format: pd.Format, Dimension: pd.Dimension, SampleDesc: pd.SampleDesc, ..Default::default() });
    let pd = D3D12_RESOURCE_DESC { Flags: p1.Flags, Format: p1.Format, SampleDesc: p1.SampleDesc, Layout: pc_layout(pd.Dimension, pd.Layout), ..pd };
    let clear_pc = pc_clear(clear, &p1);
    let clear = clear_pc.as_ref().map_or(std::ptr::null(), |c| c as *const D3D12_CLEAR_VALUE);
    // The PC's state for the flags it took (a depth texture made in the unordered state the
    // console allows: that flag went in `pc_desc1`).
    let state = D3D12_RESOURCE_STATES(pcrange::legal_for(pcrange::state(state.0), pd.Flags.0, pd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER));
    let desc = &pd as *const D3D12_RESOURCE_DESC;
    // A texture is made in the layout of its legacy state (Enhanced Barriers spec, "Initial
    // Resource State"): one made in a legacy state other than COMMON takes no enhanced barrier
    // (error 1350, lane S's probes 14 and 15), and the game's are enhanced (slot 146).
    let hr = if pd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && layouts::on() {
        let d1 = D3D12_RESOURCE_DESC1 { Dimension: pd.Dimension, Alignment: pd.Alignment, Width: pd.Width, Height: pd.Height, DepthOrArraySize: pd.DepthOrArraySize, MipLevels: pd.MipLevels, Format: pd.Format, SampleDesc: pd.SampleDesc, Layout: pd.Layout, Flags: pd.Flags, ..Default::default() };
        match unsafe { typed::<ID3D12Device>(this) }.cast::<ID3D12Device10>() {
            Ok(dev) => unsafe { (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), props, pcrange::heap_flags(flags), &d1, layout_of_state(state.0), clear, std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut real) },
            Err(e) => e.code(),
        }
    } else {
        unsafe {
            let (v, r) = pc::<ID3D12Device>(this);
            (v.CreateCommittedResource)(r, props, pcrange::heap_flags(flags), desc, state, clear, &ID3D12Resource::IID, &mut real)
        }
    };
    if hr.is_ok() {
        card_owned("the game's resources", real);
        if pd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
            && pd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        {
            twin::NATIVE_DEPTH_UAV_RESOURCES.hit();
        }
    }
    if hr.is_err() {
        let d = unsafe { &*desc };
        host::log!("gfx: committed resource failed {hr:?}: dim {} {}x{}x{} levels {} format {} flags {} heap {} heap flags {}",
            d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, unsafe { (*props).Type.0 }, flags.0);
        return hr;
    }
    let size = unsafe { typed::<ID3D12Device>(this).GetResourceAllocationInfo(0, &[*desc]) }.SizeInBytes;
    let hooked = hook_memory(unsafe { (*props).Type }, size);
    let res = unsafe { ID3D12Resource::from_raw(real) };
    let o = wrap(Kind::Resource, res.clone());
    pre_resource(o as *mut c_void).set_game_desc(game);
    // A texture made in a legacy state is in that state's layout until the first barrier.
    if pd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        pre_resource(o as *mut c_void).layout.store((layout_of_state(state.0).0 as u32).wrapping_add(1), Relaxed);
        layouts::made(real_of(o as *mut c_void), layout_of_state(state.0).0 as u32);
    }
    give_hooked(o, &res, hooked);
    unsafe { *out = o as *mut c_void };
    S_OK
}

unsafe extern "system" fn dev_create_fence(this: *mut c_void, value: u64, flags: D3D12_FENCE_FLAGS, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(25, "dev_create_fence");
    note(Kind::Fence, riid);
    unsafe { give(Kind::Fence, typed::<ID3D12Device>(this).CreateFence::<ID3D12Fence>(value, pcrange::fence_flags(flags)), out, "a fence") }
}

static PACKED: host::Counter = host::Counter::new("gfx: colour textures the console renders to or writes from shaders in a format this card cannot (packed 16-bit, R9G9B9E5), made in its stand-in (views follow the texture)");

/// The stand-in for a colour format the console renders to and writes from shaders and this card
/// may not (errors 36 and 342 on the views, then the device is removed): the packed 16-bit ones
/// (B5G6R5, B5G5R5A1, B4G4R4A4) as R8G8B8A8, a shader reading and writing the same channels;
/// R9G9B9E5 as R16G16B16A16_FLOAT (at least its range and precision).
pub(crate) fn stand_in(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    match f.0 {
        85 | 86 | 115 => Some(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM),
        67 => Some(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT),
        _ => None,
    }
}

/// A pipeline's target format: its stand-in where this card cannot render to it (the texture is
/// made in the stand-in, `packed_form`).
pub(crate) fn target_stand_in(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    stand_in(f).filter(|_| !caps::own(f, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0))
}

fn packed_form(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, dim: D3D12_RESOURCE_DIMENSION, flags: i32) -> windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    let target = flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0 && !caps::own(f, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0);
    let written = flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 && !caps::own(f, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0);
    match stand_in(f) {
        Some(s) if dim != D3D12_RESOURCE_DIMENSION_BUFFER && (target || written) => {
            PACKED.hit();
            s
        }
        _ => f,
    }
}

/// A view's format on real resource `res`: a title format follows a texture made in its stand-in.
pub(crate) fn packed_view(res: *mut c_void, f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    let Some(s) = stand_in(f) else { return f };
    match unsafe { ID3D12Resource::from_raw_borrowed(&res) }.map(|r| unsafe { r.GetDesc() }.Format) {
        Some(rf) if rf == s => rf,
        _ => f,
    }
}

fn resources_unlike(a: *mut c_void, b: *mut c_void) -> bool {
    let f = |r: *mut c_void| unsafe { ID3D12Resource::from_raw_borrowed(&r) }.map(|r| unsafe { r.GetDesc() }.Format);
    formats_unlike(f(a), f(b))
}

static UNLIKE_COPIES: host::Counter = host::Counter::new("gfx: copies between a stand-in texture and bytes in its title format (sizes differ: not copied)");

/// A copy between a texture made in a stand-in (`stand_in`) and a texture or footprint in the
/// title's format: the texels differ in size, and the PC refuses it. Counted and not copied.
/// ponytail: convert (a small compute pass) if a run shows a copy the picture needs.
fn copy_unlike(d: &D3D12_TEXTURE_COPY_LOCATION, s: &D3D12_TEXTURE_COPY_LOCATION) -> bool {
    let format = |l: &D3D12_TEXTURE_COPY_LOCATION| {
        if l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
            Some(unsafe { l.Anonymous.PlacedFootprint.Footprint.Format })
        } else {
            let r = unsafe { *(&l.pResource as *const _ as *const *mut c_void) };
            unsafe { ID3D12Resource::from_raw_borrowed(&r) }.map(|r| unsafe { r.GetDesc() }.Format)
        }
    };
    let foot = |l: &D3D12_TEXTURE_COPY_LOCATION| l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    // The console's D16S8 made a PC 32-bit depth with stencil (118 -> 20): the game's footprint of
    // its depth plane is R16 (X-710), two bytes a texel against the PC plane's four.
    for (t, f) in [(d, s), (s, d)] {
        if !foot(t) && foot(f) && format(t).is_some_and(planar) && format(f).and_then(|x| format_bytes(x.0 as u32)) == Some(2) {
            if DEPTH_PLANE_UNLIKE.hit() <= 8 {
                host::log!("gfx: a footprint copy in format {} of a depth plane in format {} (the console's 16-bit depth, made 32-bit): not copied; from {}", format(f).unwrap().0, format(t).unwrap().0, host::callers(4));
            }
            return true;
        }
    }
    formats_unlike(format(d), format(s))
}

static DEPTH_PLANE_UNLIKE: host::Counter = host::Counter::new("gfx: footprint copies of a 16-bit depth plane the PC holds in 32 bits (not copied: a conversion pass if the picture needs one)");

fn formats_unlike(a: Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>, b: Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return false };
    let unlike = a != b && (stand_in(a) == Some(b) || stand_in(b) == Some(a));
    if unlike && UNLIKE_COPIES.hit() <= 8 {
        host::log!("gfx: a copy between formats {} and {} (a stand-in and its title format): not copied; from {}", a.0, b.0, host::callers(4));
    }
    unlike
}

/// Whether a texture of format `f` has a second plane (depth with stencil).
pub(crate) fn planar(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    matches!(f.0, 19..=22 | 44..=47)
}

static CLEARS_LEFT: host::Counter = host::Counter::new("gfx: clear values left out (the resource takes no target, the format is outside its family, or the card cannot target it)");

/// A clear value for a resource of PC description `d`, with its format as the PC names it (the
/// console's D16S8 numbers, 118..120, are refused there: errors 816 and 817, and the game traps on
/// the failed creation), and the stand-in's where the texture is made in one. It is only a hint for
/// the fastest clear, so one the PC would refuse is left out: on a resource that is no target or
/// depth texture, in a format outside the resource's family (its castable formats), or one this
/// card cannot target (the console's B4G4R4A4 targets: error 817).
fn pc_clear(c: *const D3D12_CLEAR_VALUE, d: &D3D12_RESOURCE_DESC1) -> Option<D3D12_CLEAR_VALUE> {
    let c = unsafe { c.as_ref() }?;
    let mut f = pcrange::format(c.Format, "a clear value");
    if stand_in(f) == Some(d.Format) {
        f = d.Format;
    }
    let target = d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0;
    let family = f == d.Format || casts(d).contains(&f);
    if !(target && family && caps::own(f, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL.0)) {
        CLEARS_LEFT.hit();
        return None;
    }
    Some(D3D12_CLEAR_VALUE { Format: f, ..*c })
}

// exe: C-01#14, X-654
/// The PC description of a game resource: its flags as the PC's (pcrange: the console's own bits,
/// 0x20000 seen, X-213, are dropped and logged once per pattern), its format and layout.
fn pc_desc1(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC1 {
    // The PC format first: the caps below are the PC format's (the console's D16S8 is made as
    // D32S8, which takes no unordered access).
    let d = &D3D12_RESOURCE_DESC1 { Format: pcrange::format(d.Format, "a resource"), ..*d };
    let mut flags = pcrange::resource_flags(d.Flags.0);
    let d = &D3D12_RESOURCE_DESC1 { Format: packed_form(d.Format, d.Dimension, flags), ..*d };
    // What this card allows the format (caps): the console lets more formats be targets or be
    // written by shaders. A flag the format can take directly or through a same-size cast (the
    // castable list every texture is made with) stays; one it cannot take at all goes, named and
    // counted per format, and a view that needs it is then a debug-layer stop by name.
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d.Dimension.0 != 0 {
        let depth = flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
        let native_ds_uav = depth && twin::native_depth_uav_supports(flags, d);
        for (flag, need, what) in [
            (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0, "unordered access"),
            (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0, "render target"),
        ] {
            // WS3 Track 3A: preserve ALLOW_UNORDERED_ACCESS alongside ALLOW_DEPTH_STENCIL when
            // opt-in native depth/stencil UAVs are active and supported for this format, skipping
            // the TYPED_UNORDERED_ACCESS_VIEW cap check so typeless depth formats keep the flag.
            if flag == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 && native_ds_uav {
                continue;
            }
            // A depth-stencil texture takes neither on a PC whatever its format (Direct3D error
            // 599 on its allocation, and the game traps on the failure); the console allows both.
            // ponytail: the flag goes; a view that needs it is a named debug-layer stop, and the
            // PC form is then a twin colour texture copied to or from the depth one.
            if flags & flag != 0 && (depth || !caps::allows(d.Format, depth, need)) {
                caps::dropped(d.Format, what);
                flags &= !flag;
            }
        }
        if depth {
            flags &= !D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0;
        }
    }
    // Alignment: the driver's (the console's 4 KiB and other modes are its own layouts').
    let d = &D3D12_RESOURCE_DESC1 { Alignment: 0, ..*d };
    // Samples: at least one; the console's quality numbers are its own (the PC's standard 0).
    let samples = windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: d.SampleDesc.Count.max(1), Quality: 0 };
    D3D12_RESOURCE_DESC1 { Flags: D3D12_RESOURCE_FLAGS(flags), Layout: pc_layout(d.Dimension, d.Layout), SampleDesc: samples, ..*d }
}

/// What this card allows each format, asked once per format (CheckFeatureSupport).
mod caps {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    static SUPPORT: Mutex<Vec<(i32, i32)>> = Mutex::new(Vec::new());
    static DROPPED: Mutex<Vec<(i32, &'static str)>> = Mutex::new(Vec::new());
    pub(super) static FLAGS_DROPPED: host::Counter = host::Counter::new("gfx: texture flags a format cannot take on this card, dropped (named per format in the log)");

    fn support1(f: DXGI_FORMAT) -> i32 {
        let mut g = SUPPORT.lock().unwrap();
        if let Some(&(_, s)) = g.iter().find(|(k, _)| *k == f.0) {
            return s;
        }
        let mut q = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: f, ..Default::default() };
        let s = match device() {
            Some(d) if unsafe { d.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut q as *mut _ as *mut c_void, std::mem::size_of_val(&q) as u32) }.is_ok() => q.Support1.0,
            _ => return -1,
        };
        g.push((f.0, s));
        s
    }

    /// Whether the card lets `f` itself have any of `need` (unknown: yes).
    pub(super) fn own(f: DXGI_FORMAT, need: i32) -> bool {
        support1(f) & need != 0
    }

    /// Whether the card lets `f`, or a format it is made castable to, have `need`.
    pub(super) fn allows(f: DXGI_FORMAT, depth: bool, need: i32) -> bool {
        support1(f) & need != 0 || castable_formats(f, depth).into_iter().any(|c| support1(c) & need != 0)
    }

    pub(super) fn dropped(f: DXGI_FORMAT, what: &'static str) {
        FLAGS_DROPPED.hit();
        let mut g = DROPPED.lock().unwrap();
        if !g.contains(&(f.0, what)) {
            g.push((f.0, what));
            host::log!("gfx: format {} cannot be a {what} on this card, directly or by a same-size cast: the flag is dropped; made from {}", f.0, host::callers(4));
        }
    }
}

/// Size and alignment of textures as gfx makes them (with their castable formats), buffers as is.
static CONSOLE_SIZED: host::Counter = host::Counter::new("gfx: textures made larger than the console's, sized for the game at the console's size");

/// The description that has the console's size for a texture we make in a larger PC format:
/// the console's D16S8 (118..120) sized as D24S8, a packed 16-bit colour format sized as itself.
fn size_desc(game: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, pc: &D3D12_RESOURCE_DESC1) -> Option<D3D12_RESOURCE_DESC1> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    match game.0 {
        118..=120 => Some(D3D12_RESOURCE_DESC1 { Format: DXGI_FORMAT(game.0 - 118 + 45), ..*pc }),
        85 | 86 | 115 if pc.Format != game => Some(D3D12_RESOURCE_DESC1 { Format: game, Flags: D3D12_RESOURCE_FLAG_NONE, ..*pc }),
        _ => None,
    }
}

/// The bytes of the game's address range a texture's home covers: the console's own layout size
/// (`CONSOLE_SIZE`) when known, else the console-sized answer (`size_desc`), else the PC's.
fn game_len(dev: &ID3D12Device, orig: &D3D12_RESOURCE_DESC1, pc: &D3D12_RESOURCE_DESC1) -> u64 {
    if orig.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        if let Some((bytes, _)) = CONSOLE_SIZE.get().and_then(|f| f(orig)) {
            if bytes > 0 && bytes != u64::MAX {
                return bytes;
            }
        }
    }
    let full = allocation_of(dev, &[*pc]).SizeInBytes;
    match size_desc(orig.Format, pc).map(|sd| allocation_of(dev, &[sd]).SizeInBytes) {
        Some(n) if n != u64::MAX && n < full => n,
        _ => full,
    }
}

fn allocation_of(dev: &ID3D12Device, ds: &[D3D12_RESOURCE_DESC1]) -> D3D12_RESOURCE_ALLOCATION_INFO {
    let casts: Vec<Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>> = ds.iter().map(casts).collect();
    let counts: Vec<u32> = casts.iter().map(|c| c.len() as u32).collect();
    let ptrs: Vec<*const windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> = casts.iter().map(|c| cast_ptr(c)).collect();
    match dev.cast::<ID3D12Device12>() {
        Ok(d12) => unsafe { d12.GetResourceAllocationInfo3(0, ds.len() as u32, ds.as_ptr(), Some(counts.as_ptr()), Some(ptrs.as_ptr()), None) },
        Err(_) => host::stop!("gfx: no ID3D12Device12 (castable sizes need GetResourceAllocationInfo3; sized without the cast formats)", match dev.cast::<ID3D12Device8>() {
            Ok(d8) => unsafe { d8.GetResourceAllocationInfo2(0, ds.len() as u32, ds.as_ptr(), None) },
            Err(_) => D3D12_RESOURCE_ALLOCATION_INFO::default(),
        }),
    }
}

// exe: X-346..X-349
/// A texture's layout on the PC: the console's (0x100 | its tiling mode, and the small values the
/// game writes after asking XG) mean its own tiling, which the PC driver chooses itself; a
/// buffer keeps row-major.
fn pc_layout(dim: D3D12_RESOURCE_DIMENSION, l: D3D12_TEXTURE_LAYOUT) -> D3D12_TEXTURE_LAYOUT {
    if dim == D3D12_RESOURCE_DIMENSION_BUFFER || l == D3D12_TEXTURE_LAYOUT_UNKNOWN {
        return l;
    }
    static SEEN: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&l.0) {
        seen.push(l.0);
        host::log!("gfx: console texture layout {:#x} made the driver's choice", l.0);
    }
    D3D12_TEXTURE_LAYOUT_UNKNOWN
}

// exe: X-215
/// Slot 127, CreateCommittedResource3 in Direct3D 12's order: (heap properties, heap flags,
/// description 1, layout, clear, protected session, castable count, castable formats, riid, out).
/// The game uses it for its upload and read-back buffers.
unsafe extern "system" fn dev_create_committed3(this: *mut c_void, props: *const D3D12_HEAP_PROPERTIES, flags: D3D12_HEAP_FLAGS, desc: *const D3D12_RESOURCE_DESC1, layout: D3D12_BARRIER_LAYOUT, clear: *const D3D12_CLEAR_VALUE, session: *mut c_void, ncast: u32, cast: *const windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(26, "dev_create_committed3");
    note(Kind::Resource, riid);
    let game = GameDesc::of1(unsafe { &*desc });
    let d = pc_desc1(unsafe { &*desc });
    let clear_pc = pc_clear(clear, &d);
    let clear = clear_pc.as_ref().map_or(std::ptr::null(), |c| c as *const D3D12_CLEAR_VALUE);
    let (flags, layout) = (pcrange::heap_flags(flags), D3D12_BARRIER_LAYOUT(console_layout(layout.0 as u32) as i32));
    let mut p = unsafe { *props };
    p.CreationNodeMask = 0;
    p.VisibleNodeMask = 0;
    let dev: ID3D12Device10 = match unsafe { typed::<ID3D12Device>(this) }.cast() {
        Ok(d) => d,
        Err(e) => return failed!(e.code()),
    };
    let mut real = std::ptr::null_mut();
    let ours = casts(&d);
    let (ncast, cast) = if ncast == 0 && !ours.is_empty() { (ours.len() as u32, ours.as_ptr()) } else { (ncast, cast) };
    let hr = unsafe { (Interface::vtable(&dev).CreateCommittedResource3)(dev.as_raw(), &p, flags, &d, layout, clear, real_of(session), ncast, cast, &ID3D12Resource::IID, &mut real) };
    if hr.is_ok() {
        card_owned("the game's resources", real);
        if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
            && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        {
            twin::NATIVE_DEPTH_UAV_RESOURCES.hit();
        }
    }
    if hr.is_err() {
        host::log!("gfx: committed resource (3) failed {hr:?}: dim {} {}x{}x{} levels {} format {} flags {:#x} heap {} layout {}",
            d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, p.Type.0, layout.0);
        return hr;
    }
    let hooked = hook_memory(p.Type, allocation_of(&dev.cast().unwrap(), &[d]).SizeInBytes);
    let res = unsafe { ID3D12Resource::from_raw(real) };
    let o = wrap(Kind::Resource, res.clone());
    pre_resource(o as *mut c_void).set_game_desc(game);
    // A texture's creation layout is its layout until the first barrier (as slot 133's).
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        pre_resource(o as *mut c_void).layout.store((layout.0 as u32).wrapping_add(1), Relaxed);
        layouts::made(real_of(o as *mut c_void), layout.0 as u32);
    }
    give_hooked(o, &res, hooked);
    unsafe { *out = o as *mut c_void };
    S_OK
}

/// The enhanced-barrier layout a texture made in a legacy state is in (Direct3D 12's mapping).
fn layout_of_state(s: i32) -> D3D12_BARRIER_LAYOUT {
    let s = D3D12_RESOURCE_STATES(s);
    match s {
        D3D12_RESOURCE_STATE_RENDER_TARGET => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_DEPTH_WRITE => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_RESOURCE_STATE_DEPTH_READ => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        D3D12_RESOURCE_STATE_COPY_DEST => D3D12_BARRIER_LAYOUT_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE => D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        D3D12_RESOURCE_STATE_RESOLVE_DEST => D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
        D3D12_RESOURCE_STATE_RESOLVE_SOURCE => D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
        D3D12_RESOURCE_STATE_GENERIC_READ => D3D12_BARRIER_LAYOUT_GENERIC_READ,
        D3D12_RESOURCE_STATE_COMMON => D3D12_BARRIER_LAYOUT_COMMON,
        _ if s.0 & !(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0 => D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        // Off (`VICTORY_LAYOUTS=0`): as before the layout model.
        _ if !layouts::on() => D3D12_BARRIER_LAYOUT_COMMON,
        // Combined read states (Enhanced Barriers spec, "Equivalent D3D12_BARRIER_LAYOUT for each
        // D3D12_RESOURCE_STATES bit"): with the depth read, the depth-read layout (it allows
        // shader reads); else the generic read one.
        _ if s.0 & !D3D12_RESOURCE_STATE_GENERIC_READ.0 & !D3D12_RESOURCE_STATE_DEPTH_READ.0 == 0 => {
            if s.0 & D3D12_RESOURCE_STATE_DEPTH_READ.0 != 0 { D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ } else { D3D12_BARRIER_LAYOUT_GENERIC_READ }
        }
        _ => {
            if STATES_UNMAPPED.hit() <= 8 {
                host::log!("gfx: a texture state with no layout of its own: {:#x} (the common layout)", s.0);
            }
            D3D12_BARRIER_LAYOUT_COMMON
        }
    }
}
static STATES_UNMAPPED: host::Counter = host::Counter::new("gfx: texture states with no layout of their own (a write with other bits): the common layout");

/// exe: X-216
/// The game makes one buffer over its graphics heap from the view table's ring onward (flag
/// 0x20000), before the view table: its address is where the ring starts.
static RING_HINTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// A span of a game resource laid over several homes: `len` bytes from `offset` in the game's
/// resource are `res` from `res_off`; `card`: a resource of ours registered as the span's home.
struct Part {
    offset: u64,
    len: u64,
    res: ID3D12Resource,
    res_off: u64,
    card: bool,
}

/// A buffer's parts from the homes over its bytes, in order; None where a byte has no home.
pub(crate) fn home_parts(va: u64, len: u64) -> Option<Vec<Part>> {
    let mut ps = Vec::new();
    let mut at = 0;
    while at < len {
        // A texture's home is no buffer's: the bytes under it, or none (mem::buffer_home).
        let h = mem::buffer_home(va + at, mem::Access::Unknown).filter(|h| h.contiguous > 0)?;
        let n = h.contiguous.min(len - at);
        ps.push(Part { offset: at, len: n, res: h.resource, res_off: h.offset, card: false });
        at += n;
    }
    Some(ps)
}

static SPLIT: host::Counter = host::Counter::new("gfx: game resources made as several real ones (one per home)");

/// The real resources behind a game buffer over several of `mem`'s parts (lane B's spans): the
/// shader-written parts get card buffers registered as their homes; the tables-and-constants part
/// is its PC memory's own buffer (constants reach the card through `mem`'s ring).
fn make_parts(dev: &ID3D12Device10, va: u64, d: &D3D12_RESOURCE_DESC1, layout: D3D12_BARRIER_LAYOUT, spans: &[mem::Span]) -> windows::core::Result<Vec<Part>> {
    SPLIT.hit();
    spans
        .iter()
        .map(|s| {
            let a = va + s.offset;
            if matches!(s.home, mem::ResourceHome::Card) {
                let pd = D3D12_RESOURCE_DESC1 { Width: s.len, ..*d };
                let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut r = std::ptr::null_mut();
                unsafe { (Interface::vtable(dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &pd, layout, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r) }.ok()?;
                let r = unsafe { ID3D12Resource::from_raw(r) };
                mem::ledger::resource("the game's resources", &r);
                mem::set_home(a as usize, s.len as usize, &r, 0);
                Ok(Part { offset: s.offset, len: s.len, res: r, res_off: 0, card: true })
            } else {
                let Some(h) = mem::home(a).filter(|h| h.contiguous >= s.len) else {
                    host::log!("gfx: split resource at {va:#x}: part +{:#x} ({} bytes) home {:?}", s.offset, s.len, mem::home(a).map(|h| (h.offset, h.contiguous)));
                    return host::stop!("gfx: a split resource's in-place part has no whole home (the resource refused)", Err(E_OUTOFMEMORY.into()));
                };
                Ok(Part { offset: s.offset, len: s.len, res: h.resource, res_off: h.offset, card: false })
            }
        })
        .collect()
}

fn is_split(res: *mut c_void) -> bool {
    try_pre_resource(res).is_some_and(|r| r.has_parts.load(Acquire))
}

/// Where byte `off` of a game resource is: (the real resource, the offset in it, bytes left there).
fn part_at(res: *mut c_void, off: u64) -> (*mut c_void, u64, u64) {
    if let Some(ps) = try_pre_resource(res).and_then(|r| r.parts_arc()) {
        let Some(p) = ps.iter().find(|p| (p.offset..p.offset + p.len).contains(&off)) else {
            host::log!("gfx: offset {off:#x} in a split resource");
            let p = &ps[ps.len() - 1];
            return host::stop!("gfx: an offset past a split resource's parts (its last part's end)", (p.res.as_raw(), p.res_off + p.len.saturating_sub(1), 0));
        };
        return (p.res.as_raw(), p.res_off + off - p.offset, p.offset + p.len - off);
    }
    (real_of(res), off, u64::MAX)
}

/// Bytes per element of a typed buffer view's format (None: a format gfx has no size for).
pub(crate) fn format_bytes(f: u32) -> Option<u64> {
    Some(match f {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        _ => return None,
    })
}
/// A shader-resource view's facts (views.rs, agreed with lane D) from its description and its
/// resource's (either may be missing: a default view, a null view). Public for the shader
/// compares, which fill the binding tables as gfx does. The layout: views.rs `FACT_WORDS`; the
/// tables (starts b0, remainders t0, facts t1, slot table t2, in REMAINDER_SPACE): roots.rs.
pub fn srv_facts(r: Option<D3D12_RESOURCE_DESC>, v: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> [u32; FACT_WORDS] {
    let Some(r) = r else { return [0; FACT_WORDS] };
    let format = v.map_or(r.Format.0 as u32, |v| v.Format.0 as u32);
    let map = v.map_or(0x1688, |v| v.Shader4ComponentMapping);
    if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let (elem, n, flags) = match v {
            Some(v) => {
                let b = unsafe { v.Anonymous.Buffer };
                let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
                let elem = if raw { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride } else { format_bytes(format).unwrap_or(0) as u32 };
                (elem, b.NumElements, raw as u32 | ((b.StructureByteStride != 0) as u32) << 1)
            }
            None => (1, r.Width as u32, 0),
        };
        return [1, elem, n, elem.wrapping_mul(n), format, map, flags, 0];
    }
    // The mip fields lead every texture form's union (Texture2DMS has none: zeros).
    let (most, levels) = v.map_or((0, r.MipLevels as u32), |v| unsafe { std::ptr::read_unaligned(&v.Anonymous as *const _ as *const (u32, u32)) });
    [2, format, r.Width as u32, r.Height, r.DepthOrArraySize as u32, if levels == u32::MAX { r.MipLevels as u32 - most } else { levels }, most, map]
}
/// An unordered-access view's facts (views.rs); public like `srv_facts`.
pub fn uav_facts(r: Option<D3D12_RESOURCE_DESC>, v: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> [u32; FACT_WORDS] {
    let Some(r) = r else { return [0; FACT_WORDS] };
    let format = v.map_or(r.Format.0 as u32, |v| v.Format.0 as u32);
    if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let (elem, n, flags) = match v {
            Some(v) => {
                let b = unsafe { v.Anonymous.Buffer };
                let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
                let elem = if raw { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride } else { format_bytes(format).unwrap_or(0) as u32 };
                (elem, b.NumElements, raw as u32 | ((b.StructureByteStride != 0) as u32) << 1)
            }
            None => (1, r.Width as u32, 0),
        };
        return [0x101, elem, n, elem.wrapping_mul(n), format, 0x1688, flags, 0];
    }
    let slice = v.map_or(0, |v| unsafe { std::ptr::read_unaligned(&v.Anonymous as *const _ as *const u32) });
    [0x102, format, r.Width as u32, r.Height, r.DepthOrArraySize as u32, 1, slice, 0x1688]
}

/// A view's Direct3D 12 view dimension (shader-resource and unordered-access views share the
/// numbers used here): the description's, else the whole resource's.
fn view_dim(r: Option<D3D12_RESOURCE_DESC>, desc: Option<i32>) -> u32 {
    if let Some(d) = desc {
        // A depth texture's cube-array view is made a 2D-array one (viewcache.rs).
        if d == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY.0 && r.is_some_and(|r| viewcache::read_by_faces(r.Flags.0, pc_format(r.Format), r.MipLevels)) {
            return D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        }
        return d as u32;
    }
    let Some(r) = r else { return 0 };
    let array = r.DepthOrArraySize > 1;
    match r.Dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => 1,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => 2 + array as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if r.SampleDesc.Count > 1 => 6 + array as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => 4 + array as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 8,
        _ => 0,
    }
}

fn buffer_elem(format: u32) -> u64 {
    format_bytes(format).unwrap_or_else(|| {
        host::log!("gfx: a typed buffer view of format {format} over a split resource");
        host::stop!("gfx: a typed buffer view format gfx has no size for (4 bytes)", 4)
    })
}


/// Whether `n` bytes at `p` can be read (committed, readable), to log what a pointer argument holds.
#[allow(dead_code)]
pub fn readable(p: usize, n: usize) -> bool {
    mem::is_committed_readable(p, n)
}

static VIEWS_AT: host::Counter = host::Counter::new("gfx: shader-resource views made at a GPU address (slot 70)");
static VIEWS_AT_LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A bind by address outside a view (ray-tracing build inputs): stream is told first, as for views.
pub fn tell_buffer_use(va: u64, len: u64) {
    tell_gpu_use(GpuUse::Buffer { va, len })
}

/// A game address in the streaming window: `stream` (lane E) is told of the use first, so it can
/// give the address a home.
fn tell_gpu_use(u: GpuUse) {
    if let Some(&(lo, hi, f)) = GPU_USE.get() {
        let va = match u {
            GpuUse::Buffer { va, .. } | GpuUse::Texture { va, .. } => va,
        };
        if (lo..hi).contains(&va) {
            let _part = part(201, "part stream told of a use (lane E's wire lock)");
            f(u);
        }
    }
}

/// What a view at a game address is over: a buffer home at an offset, or a texture's own resource
/// paired with its cached `D3D12_RESOURCE_DESC` (avoids redundant `GetDesc()` COM calls).
enum AtHome {
    /// Lent for the length of the view's making (`mem::HomeLent`).
    Buffer(mem::HomeLent),
    Texture(ID3D12Resource, D3D12_RESOURCE_DESC),
    /// Skip mode (diag): a texture view at an address with no texture there, made a null view.
    NoTexture,
}

static NULL_TEXTURE_VIEWS: host::Counter = host::Counter::new("gfx: texture views at an address with no texture there (null views: skip mode)");

/// The home of a view at a game address, given the description of what lies there (lane E is
/// told first for the streaming window).
pub(crate) static STRUCTURE_VIEWS: host::Counter = host::Counter::new("gfx: acceleration-structure views (the structure's title address kept for the view-address words rt's registry is keyed by; the PC slot a null view)");

// D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE = 11 (same enum value as PC D3D12);
// scratch\nativedxr\FINDINGS.md section 3 and CONTRACT.md "Descriptors".
/// An acceleration-structure view (slots 18 and 70) names the game's top level by its title
/// address. The title's tracing programs read that address out of the table entry; xlate gives it
/// to them as the view-address words (0x101, 0x102), and its redirect looks the address up in
/// rt's registry, which holds our structure's own view. So the slot keeps the address. The PC
/// slot gets a null raw view: a PC structure view at a title address names no PC memory.
fn title_structure_view(dev: &ID3D12Device, game: usize, va: u64, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    STRUCTURE_VIEWS.hit();
    if views::flat::mode() != views::flat::FlatMode::On {
        views::set_address(game, va);
    }
    viewcache::srv(dev, std::ptr::null_mut(), Some(&raw_srv(0, 0)), h)
}

pub(crate) static AT_ZERO_PLACED: host::Counter = host::Counter::new("gfx: view slots holding a texture view at address 0 made again with an address (the game's streamer placed it, or the slot was reused)");

// Round 3e.
/// Slot 70's texture views at address 0 (a streaming texture the game has not placed: the console
/// driver composes a descriptor at base 0, only -1 is "no address"): when the same slot is made
/// again with an address, counted, the first 16 logged with how many presents it took.
/// Fast-path counted filter skips the global mutex on >99.8% of `dev_view_at` calls.
#[inline]
fn zero_watch(game: usize, addr: u64, texture: bool) {
    const ZERO_BUCKETS: usize = 1 << 16;
    static AT_LIVE: AtomicUsize = AtomicUsize::new(0);
    static ZERO_MARK: [AtomicU32; ZERO_BUCKETS] = [const { AtomicU32::new(0) }; ZERO_BUCKETS];
    static AT: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
    #[inline]
    fn zbucket(game: usize) -> usize {
        (((game as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as usize) & (ZERO_BUCKETS - 1)
    }
    let insert = texture && addr == 0;
    let b = zbucket(game);
    if !insert && (AT_LIVE.load(Relaxed) == 0 || ZERO_MARK[b].load(Acquire) == 0) {
        return;
    }
    let now = host::meter::presents();
    let mut g = AT.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if insert {
        if let std::collections::hash_map::Entry::Vacant(v) = m.entry(game) {
            v.insert(now);
            ZERO_MARK[b].fetch_add(1, Release);
            AT_LIVE.store(m.len(), Relaxed);
        }
    } else if let Some(then) = m.remove(&game) {
        ZERO_MARK[b].fetch_sub(1, Release);
        AT_LIVE.store(m.len(), Relaxed);
        if addr != 0 && AT_ZERO_PLACED.hit() <= 16 {
            host::log!("gfx: a view slot at address 0 since present {then} made again at {addr:#x}, present {now}");
        }
    }
}

/// Hard minimum mip level accessible through SRV `v` (`MostDetailedMip`).
/// `ResourceMinLODClamp` only clamps `Sample*` and does not restrict `Load()`, so only
/// `MostDetailedMip` is used as a hard accessibility floor.
#[inline]
fn srv_min_mip(v: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u32 {
    unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => v.Anonymous.Texture1D.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => v.Anonymous.Texture1DArray.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURE2D => v.Anonymous.Texture2D.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => v.Anonymous.Texture2DArray.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURE3D => v.Anonymous.Texture3D.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURECUBE => v.Anonymous.TextureCube.MostDetailedMip,
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => v.Anonymous.TextureCubeArray.MostDetailedMip,
            _ => 0,
        }
    }
}

static ACROSS_LOGGED: AtomicU32 = AtomicU32::new(0);
fn home_at(r: &D3D12_RESOURCE_DESC, addr: u64, access: mem::Access, min_mip: u32) -> AtHome {
    // (The count is read before it is added to: one shared word every thread's view wrote to.)
    if VIEWS_AT_LOGGED.load(Relaxed) < 16 && VIEWS_AT_LOGGED.fetch_add(1, Relaxed) < 16 {
        host::log!("gfx: view at {addr:#x}: resource dim {} {}x{}x{} format {} flags {:#x}", r.Dimension.0, r.Width, r.Height, r.DepthOrArraySize, r.Format.0, r.Flags.0);
    }
    if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        tell_gpu_use(GpuUse::Buffer { va: addr, len: r.Width });
        // The home holding the whole buffer first (a smaller resource's home may sit at its start).
        return match mem::home_covering_lent(addr, r.Width, access).or_else(|| mem::home_for(addr, access).map(mem::HomeLent::from)) {
            Some(h) => {
                if h.contiguous < r.Width && ACROSS_LOGGED.fetch_add(1, Relaxed) < 32 {
                    host::log!("gfx: a buffer of {} bytes at {addr:#x} with no home over all of it: the home at its start holds {} (offset {:#x}, a {} resource); {}", r.Width, h.contiguous, h.offset, if h.is_buffer() { "buffer" } else { "texture" }, mem::describe(addr as usize));
                }
                AtHome::Buffer(h)
            }
            None => {
                host::log!("gfx: a view at {addr:#x} ({} bytes) has no home", r.Width);
                host::stop!("gfx: a view at a GPU address with no home (a null view)", AtHome::NoTexture)
            }
        };
    }
    // Address 0 is an unplaced streaming texture (the console's T# reads nothing there either):
    // answer as a null view immediately without acquiring stream's wire lock, querying mem twice,
    // or writing ~50,000 synchronous log lines on the render threads.
    if addr == 0 {
        if NULL_TEXTURE_VIEWS.hit() <= 16 {
            host::log!("gfx: a texture view at 0x0 (dim {} {}x{}x{} levels {} format {} layout {:#x}): home None (further 0x0 views counted only)", r.Dimension.0, r.Width, r.Height, r.DepthOrArraySize, r.MipLevels, r.Format.0, r.Layout.0);
        }
        host::go_on("gfx: a texture view at a GPU address whose home is not that texture (a null view)");
        host::meter::count("gfx: texture views with no texture (null views)", 1, true);
        return AtHome::NoTexture;
    }
    // Fetch existing home once (and cache its `GetDesc()`) to avoid triple `mem::home_for` and
    // 5x `GetDesc()` COM calls on every texture `dev_view_at`.
    let existing = mem::home_for(addr, access);
    let existing_desc = existing.as_ref().filter(|h| h.offset == 0).map(|h| unsafe { h.resource.GetDesc() });
    let live_gfx_tex = existing
        .as_ref()
        .zip(existing_desc.as_ref())
        .is_some_and(|(h, d)| gfx_home(h.resource.as_raw()) && d.Dimension == r.Dimension);
    if live_gfx_tex {
        // Live gfx-owned texture at exact base `offset == 0` with matching dimension stays gfx's:
        // never ask `stream` to create or re-home a streamed texture over it.
        return AtHome::Texture(existing.unwrap().resource, existing_desc.unwrap());
    }
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: r.Dimension, Alignment: r.Alignment, Width: r.Width, Height: r.Height, DepthOrArraySize: r.DepthOrArraySize, MipLevels: r.MipLevels,
        Format: r.Format, SampleDesc: r.SampleDesc, Layout: r.Layout, Flags: r.Flags, ..Default::default()
    };
    let mut told = false;
    if let Some(&(lo, hi, f)) = GPU_USE.get() {
        if (lo..hi).contains(&addr) {
            let _part = part(201, "part stream told of a use (lane E's wire lock)");
            f(GpuUse::Texture { va: addr, desc: desc1, min_mip });
            told = true;
        } else if !existing_desc.is_some_and(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            // Outside the streaming window too (a texture the processor writes, console tiled):
            // stream makes the card texture and its home (agreed with lane E).
            f(GpuUse::Texture { va: addr, desc: desc1, min_mip: 0 });
            told = true;
        }
    }
    if !told {
        if let (Some(h), Some(d)) = (existing, existing_desc) {
            if d.Dimension == r.Dimension {
                return AtHome::Texture(h.resource, d);
            }
            if NULL_TEXTURE_VIEWS.hit() <= 64 {
                host::log!("gfx: a texture view at {addr:#x} (dim {} {}x{}x{} levels {} format {} layout {:#x}): home (offset, dim, contiguous) {:?}", r.Dimension.0, r.Width, r.Height, r.DepthOrArraySize, r.MipLevels, r.Format.0, r.Layout.0, Some((h.offset, d.Dimension.0, h.contiguous)));
            }
            host::go_on("gfx: a texture view at a GPU address whose home is not that texture (a null view)");
            host::meter::count("gfx: texture views with no texture (null views)", 1, true);
            return AtHome::NoTexture;
        }
    }
    match mem::home_for(addr, access) {
        Some(h) if h.offset == 0 => {
            let d = unsafe { h.resource.GetDesc() };
            if d.Dimension == r.Dimension {
                AtHome::Texture(h.resource, d)
            } else {
                if NULL_TEXTURE_VIEWS.hit() <= 64 {
                    host::log!("gfx: a texture view at {addr:#x} (dim {} {}x{}x{} levels {} format {} layout {:#x}): home (offset, dim, contiguous) {:?}", r.Dimension.0, r.Width, r.Height, r.DepthOrArraySize, r.MipLevels, r.Format.0, r.Layout.0, Some((h.offset, d.Dimension.0, h.contiguous)));
                }
                host::go_on("gfx: a texture view at a GPU address whose home is not that texture (a null view)");
                host::meter::count("gfx: texture views with no texture (null views)", 1, true);
                AtHome::NoTexture
            }
        }
        h => {
            if NULL_TEXTURE_VIEWS.hit() <= 64 {
                host::log!("gfx: a texture view at {addr:#x} (dim {} {}x{}x{} levels {} format {} layout {:#x}): home (offset, dim, contiguous) {:?}", r.Dimension.0, r.Width, r.Height, r.DepthOrArraySize, r.MipLevels, r.Format.0, r.Layout.0, h.map(|h| (h.offset, unsafe { h.resource.GetDesc() }.Dimension.0, h.contiguous)));
            }
            host::go_on("gfx: a texture view at a GPU address whose home is not that texture (a null view)");
            host::meter::count("gfx: texture views with no texture (null views)", 1, true);
            AtHome::NoTexture
        }
    }
}


static VIEW_MISFITS: host::Counter = host::Counter::new("gfx: views at an address whose texture is of another kind (null views: skip mode)");

/// Whether a view's dimension fits a texture with already-fetched description `d` (avoids a
/// redundant `ID3D12Resource::GetDesc()` COM call).
#[inline]
fn view_fits_desc(d: &D3D12_RESOURCE_DESC, view: i32, uav: bool, addr: u64) -> bool {
    let (res, slices) = (d.Dimension.0, d.DepthOrArraySize);
    let fits = match (uav, view) {
        (_, 2 | 3) => res == 2,
        (false, 4..=7) | (true, 4..=7) => res == 3,
        (false, 9 | 10) => res == 3 && slices >= 6,
        (_, 8) => res == 4,
        _ => false,
    };
    if !fits {
        host::log!("gfx: a {} view of dimension {view} at {addr:#x} over a texture of dimension {res} ({}x{}x{slices})", if uav { "UAV" } else { "SRV" }, d.Width, d.Height);
        host::go_on("gfx: a view at a GPU address over a texture of another kind (a null view)");
        VIEW_MISFITS.hit();
        host::meter::count("gfx: views over a texture of another kind (null views)", 1, true);
    }
    fits
}

/// Whether a view's dimension fits the texture at its address (Direct3D 12 removes the device
/// for one that does not): 1D views over 1D, 2D (and cube, with 6 slices) over 2D, 3D over 3D.
/// A misfit is a named stop, or (skip mode) a null view, counted.
fn view_fits(t: &ID3D12Resource, view: i32, uav: bool, addr: u64) -> bool {
    view_fits_desc(&unsafe { t.GetDesc() }, view, uav, addr)
}

// exe: X-334, X-335
/// Slot 70: (device, D3D12_RESOURCE_DESC* of what lies at the address, the standard 40-byte SRV
/// description followed by the u64 GPU address, dest). A view at an address with no resource
/// (PLAN section 6) becomes a view over the address's home at the home's offset.
unsafe extern "system" fn dev_view_at(this: *mut c_void, res: *const D3D12_RESOURCE_DESC, view: *const D3D12_SHADER_RESOURCE_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_sampled(27, "dev_view_at");
    let _desc_make = descdiag::enter_make(descdiag::Part::MakeSrvAt, descdiag::ViewOrigin::SrvAt);
    VIEWS_AT.hit();
    let game = h.ptr;
    texdump::clear(game);
    let fused = views::flat::mode() == views::flat::FlatMode::On;
    if !fused {
        views::set_remainder(h.ptr, 0);
        views::set_address(game, 0);
        views::set_twin(game, None);
    }
    let mut vw = views::ViewWrite::begin_for_write(game, fused);
    let Some(h) = vw.dest() else {
        return;
    };
    let dev = unsafe { typed::<ID3D12Device>(this) };
    let (r, v) = unsafe { (*res, *view) };
    let facts = srv_facts(Some(r), Some(&v));
    let addr = unsafe { std::ptr::read_unaligned((view as *const u8).add(0x28) as *const u64) };
    descdiag::set_make_va(addr);
    views::set_owner(game, OWNER_AT | addr as usize, view_dim(Some(r), Some(v.ViewDimension.0)));
    if v.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
        let va = unsafe { v.Anonymous.RaytracingAccelerationStructure.Location };
        let use_va = if va != 0 { va } else { addr };
        if !vw.set_meta(0, facts, use_va, 0) {
            views::set_facts(game, facts);
        }
        return title_structure_view(dev, game, use_va, h);
    }
    zero_watch(game, addr, r.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
    let at = outside_class_at_remake(home_at(&r, addr, mem::Access::Read, srv_min_mip(&v)), v.Format, true);
    // A texture not there yet: the null view made below is kept, to be made again once one is
    // (pending.rs). Address 0 is no texture on the console either.
    if matches!(at, AtHome::NoTexture) && addr != 0 && r.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        pending::keep(game, r, unsafe { std::ptr::read_unaligned(view as *const [u64; 6]) }, false);
    }
    match at {
        AtHome::Buffer(home) => {
            let b = unsafe { v.Anonymous.Buffer };
            let elem = srv_elem(&v);
            let (off, left) = (home.offset + b.FirstElement * elem, home.contiguous.saturating_sub(b.FirstElement * elem));
            let va = addr + b.FirstElement * elem;
            let span = b.NumElements as u64 * elem;
            mem::card_reads_lent(&home, span.min(left), mem::Use::View);
            o3::record_srv(game, addr, va, r.Width, v);
            mem::viewed(va, span);
            let known_buf = home.is_buffer();
            let bf = if engine::on() { buffer_format(v.Format, b.StructureByteStride) } else { v.Format };
            if engine::on() && !structured_on_host_raw(bf, b.StructureByteStride, b.Flags.0 & 1 != 0) {
                let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
                if let Some(r) = resolve_title_buffer(va, home.resource(), off, left, elem, b.NumElements, raw, bf, b.StructureByteStride, false) {
                    if fused {
                        let tid = raw_twin_intern(r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, false);
                        if !vw.set_meta(0, facts, va, tid) {
                            views::set_facts(game, facts);
                            views::set_address(game, va);
                            raw_twin(game, r.real, r.off, r.clamped_n as u64 * elem, raw, false);
                        }
                    } else {
                        views::set_facts(game, facts);
                        views::set_address(game, va);
                        raw_twin(game, r.real, r.off, r.clamped_n as u64 * elem, raw, false);
                    }
                    let (f, stride) = title_buffer_form(bf, b.StructureByteStride);
                    let lim = known_buf.then(|| r.off.saturating_add(r.left));
                    return match r.kind {
                        TitleBufferKind::Standard { first } => {
                            let d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: f, Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: r.clamped_n, StructureByteStride: stride, ..b } }, ..v };
                            viewcache::srv_buf(dev, r.real, &d, h, va, false, lim)
                        }
                        TitleBufferKind::ByteOffset => {
                            let d = card::D3D12ShaderResourceViewDescByteOffset {
                                format: f,
                                view_dimension: card::D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET,
                                shader_4_component_mapping: v.Shader4ComponentMapping,
                                buffer_byte_offset: card::D3D12BufferSrvByteOffset {
                                    offset: r.off,
                                    size: r.clamped_n as u64 * elem,
                                    structure_byte_stride: stride,
                                    flags: b.Flags,
                                },
                            };
                            viewcache::srv_buf_byte_offset(dev, r.real, &d, h, va, false, lim)
                        }
                    };
                }
                note_engine_raw_view("srv_at", off, left, elem, b.NumElements, v.Format.0, b.StructureByteStride);
            }
            if span > left {
                cut_note(false, &r, va, span);
            }
            let (first, n, rem) = raw_span(off, left, span, va);
            if rem != 0 && vw.is_cpu_heap() {
                OFF16_IN_HEAPS.hit();
            }
            if !vw.set_meta(rem, facts, va, 0) {
                views::set_facts(game, facts);
                views::set_address(game, va);
                views::set_remainder(game, rem);
            }
            viewcache::srv_buf(dev, home.resource(), &raw_srv(first, n), h, va, false, known_buf.then(|| home.offset.saturating_add(home.contiguous)))
        }
        AtHome::Texture(t, td) if view_fits_desc(&td, v.ViewDimension.0, false, addr) => {
            if !vw.set_meta(0, facts, 0, 0) {
                views::set_facts(game, facts);
            }
            // The chain from a most-detailed resident level m over the whole texture (stream
            // keeps one): the view starts m levels in.
            let (v, shift) = match subchain::first_level(&td, &r) {
                Some(m) if m > 0 => {
                    SUB_CHAIN_VIEWS.hit();
                    (subchain::shift(&v, m), m)
                }
                _ => (v, 0),
            };
            texdump::note_srv(game, addr, Some(&t), true, Some(&v), shift, false);
            viewcache::srv_with_desc(dev, t.as_raw(), Some(td), Some(&v), h);
            pending::made_over(game, r, unsafe { std::ptr::read_unaligned(view as *const [u64; 6]) }, false);
        }
        _ => {
            if !vw.set_meta(0, facts, 0, 0) {
                views::set_facts(game, facts);
            }
            let ns = null_srv(&v);
            texdump::note_srv(game, addr, None, false, Some(&ns), 0, true);
            viewcache::srv(dev, std::ptr::null_mut(), Some(&ns), h)
        }
    }
}

static CUT_UAVS: host::Counter = host::Counter::new("gfx: unordered-access views at a GPU address cut to their home (the card's writes past the cut are lost)");
static CUT_SRVS: host::Counter = host::Counter::new("gfx: shader-resource views at a GPU address cut to their home (reads past the cut give nothing)");

/// A view at a GPU address cut to its home (C21): which kind, what the game says lies there,
/// and whether the card writes it (an unordered-access view, or a resource that allows one).
fn cut_note(uav: bool, r: &D3D12_RESOURCE_DESC, at: u64, bytes: u64) {
    let n = if uav { CUT_UAVS.hit() } else { CUT_SRVS.hit() };
    if n <= 32 {
        let writes = uav || r.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
        let live = match mem::live_resource_at(at) {
            Some((b, l, card)) => format!("inside the live resource at {b:#x} ({l} bytes{})", if card { ", homed on the card" } else { "" }),
            None => "under no live resource (a view at a bare address)".into(),
        };
        host::log!("gfx: the cut view at {at:#x} ({bytes} bytes) is {}; what lies there is described as {} bytes, flags {:#x}: the card {}; {live}", if uav { "an unordered-access view" } else { "a shader-resource view" }, r.Width, r.Flags.0, if writes { "writes it" } else { "only reads it" });
    }
}

static SUB_CHAIN_VIEWS: host::Counter = host::Counter::new("gfx: views of the chain from a most-detailed resident level, made over the whole texture m levels in");
static UAVS_AT: host::Counter = host::Counter::new("gfx: unordered-access views made at a GPU address (slot 71)");

// exe: X-334, X-336, X-337
/// Slot 71: slot 70's form with the standard 40-byte UAV description (no counter) followed by the
/// u64 GPU address.
unsafe extern "system" fn dev_uav_at(this: *mut c_void, res: *const D3D12_RESOURCE_DESC, view: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_sampled(28, "dev_uav_at");
    let _desc_make = descdiag::enter_make(descdiag::Part::MakeUavAt, descdiag::ViewOrigin::UavAt);
    UAVS_AT.hit();
    let game = h.ptr;
    texdump::clear(game);
    let fused = views::flat::mode() == views::flat::FlatMode::On;
    if !fused {
        views::set_remainder(h.ptr, 0);
        views::set_address(game, 0);
        views::set_twin(game, None);
    }
    let mut vw = views::ViewWrite::begin_for_write(game, fused);
    let Some(h) = vw.dest() else {
        return;
    };
    let dev = unsafe { typed::<ID3D12Device>(this) };
    let (mut r, v) = unsafe { (*res, *view) };
    r.Flags.0 &= 0x5ff; // the console's 0x20000 (X-213) has no PC meaning
    let facts = uav_facts(Some(r), Some(&v));
    let addr = unsafe { std::ptr::read_unaligned((view as *const u8).add(0x28) as *const u64) };
    descdiag::set_make_va(addr);
    views::set_owner(game, OWNER_AT | addr as usize, v.ViewDimension.0 as u32);
    let at = outside_class_at_remake(home_at(&r, addr, mem::Access::Write, 0), v.Format, false);
    if matches!(at, AtHome::NoTexture) && addr != 0 && r.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        pending::keep(game, r, unsafe { std::ptr::read_unaligned(view as *const [u64; 6]) }, true);
    }
    match at {
        AtHome::Buffer(home) => {
            let b = unsafe { v.Anonymous.Buffer };
            if b.CounterOffsetInBytes != 0 {
                host::stop!("gfx: an unordered view at a GPU address with a counter", ());
            }
            let elem = uav_elem(&v);
            let (off, left) = (home.offset + b.FirstElement * elem, home.contiguous.saturating_sub(b.FirstElement * elem));
            let va = addr + b.FirstElement * elem;
            let span = b.NumElements as u64 * elem;
            mem::card_reads_lent(&home, span.min(left), mem::Use::View);
            o3::record_uav(game, addr, va, r.Width, v);
            mem::viewed(va, span);
            bufwrites::record(va, span, bufwrites::KIND_UAV_VIEW);
            let known_buf = home.is_buffer();
            let bf = if engine::on() { buffer_format(v.Format, b.StructureByteStride) } else { v.Format };
            if engine::on() && !structured_on_host_raw(bf, b.StructureByteStride, b.Flags.0 & 1 != 0) {
                let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
                if let Some(r) = resolve_title_buffer(va, home.resource(), off, left, elem, b.NumElements, raw, bf, b.StructureByteStride, true) {
                    if fused {
                        let tid = raw_twin_intern(r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                        if !vw.set_meta(0, facts, va, tid) {
                            views::set_facts(game, facts);
                            views::set_address(game, va);
                            raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                        }
                    } else {
                        views::set_facts(game, facts);
                        views::set_address(game, va);
                        raw_twin_with_left(game, r.real, r.off, r.left, r.clamped_n as u64 * elem, raw, true);
                    }
                    let (f, stride) = title_buffer_form(bf, b.StructureByteStride);
                    let lim = known_buf.then(|| r.off.saturating_add(r.left));
                    return match r.kind {
                        TitleBufferKind::Standard { first } => {
                            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: f, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: r.clamped_n, StructureByteStride: stride, ..b } }, ..v };
                            viewcache::uav_buf(dev, r.real, std::ptr::null_mut(), &d, h, va, lim)
                        }
                        TitleBufferKind::ByteOffset => {
                            let d = card::D3D12UnorderedAccessViewDescByteOffset {
                                format: f,
                                view_dimension: card::D3D12_UAV_DIMENSION_BUFFER_BYTE_OFFSET,
                                buffer_byte_offset: card::D3D12BufferUavByteOffset {
                                    offset: r.off,
                                    size: r.clamped_n as u64 * elem,
                                    structure_byte_stride: stride,
                                    counter_offset_in_bytes: 0,
                                    flags: b.Flags,
                                },
                            };
                            viewcache::uav_buf_byte_offset(dev, r.real, std::ptr::null_mut(), &d, h, va, lim)
                        }
                    };
                }
                note_engine_raw_view("uav_at", off, left, elem, b.NumElements, v.Format.0, b.StructureByteStride);
            }
            if span > left {
                cut_note(true, &r, va, span);
            }
            let (first, n, rem) = raw_span(off, left, span, va);
            if fused {
                if rem != 0 && vw.is_cpu_heap() {
                    OFF16_IN_HEAPS.hit();
                }
                if !vw.set_meta(rem, facts, va, 0) {
                    views::set_facts(game, facts);
                    views::set_address(game, va);
                    set_view_remainder(game, rem);
                }
            } else {
                views::set_facts(game, facts);
                views::set_address(game, va);
                set_view_remainder(game, rem);
            }
            viewcache::uav_buf(dev, home.resource(), std::ptr::null_mut(), &raw_uav(first, n), h, va, known_buf.then(|| home.offset.saturating_add(home.contiguous)))
        }
        AtHome::Texture(t, td) if view_fits_desc(&td, v.ViewDimension.0, true, addr) => {
            if !vw.set_meta(0, facts, 0, 0) {
                views::set_facts(game, facts);
            }
            match uav_on_dropped(std::ptr::null_mut(), t.as_raw(), Some(td), Some(&v)) {
                Some((r, v)) => viewcache::uav(dev, r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_raw()), std::ptr::null_mut(), Some(&v), h),
                None => viewcache::uav_with_desc(dev, t.as_raw(), Some(td), std::ptr::null_mut(), Some(&v), h),
            }
            pending::made_over(game, r, unsafe { std::ptr::read_unaligned(view as *const [u64; 6]) }, true);
        }
        _ => {
            if !vw.set_meta(0, facts, 0, 0) {
                views::set_facts(game, facts);
            }
            viewcache::uav(dev, std::ptr::null_mut(), std::ptr::null_mut(), Some(&null_uav(&v)), h)
        }
    }
}

// exe: X-334, X-335
/// A texture view kept at game handle `game` (pending.rs), made again at its slot once a texture's
/// home starts at its address; checked once a present (`now`). Called where every draw's table
/// entries pass (engine.rs `fill_holes`).
thread_local! {
    /// A kept view is being made again (`remake_pending`).
    static REMAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[inline]
pub(crate) fn is_remaking() -> bool {
    REMAKING.get()
}
static REMADE_OUTSIDE: host::Counter = host::Counter::new("gfx: views made again over a texture whose format family is not the view's (made null and kept: the PC refuses the view)");

/// A view made again (`remake_pending`) over a texture whose cast class does not hold the view's
/// format: as no texture there (a null view, kept). Stream makes a texture anew at an address
/// for another format family, so the old view's format is outside the new one's class as a rule
/// (lane I1, r3j section 3). A first making keeps today's path (counted in the view cache).
fn outside_class_at_remake(at: AtHome, f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, srv: bool) -> AtHome {
    match at {
        AtHome::Texture(t, td) if REMAKING.get() && !viewcache::in_class(t.as_raw(), f, srv) => {
            if REMADE_OUTSIDE.hit() <= 16 {
                host::log!("gfx: a {} view in format {} made again over a texture in format {}: null, kept", if srv { "shader-resource" } else { "unordered-access" }, f.0, td.Format.0);
            }
            AtHome::NoTexture
        }
        at => at,
    }
}

pub(crate) fn remake_pending(game: usize, now: u64) -> bool {
    let Some(p) = pending::due(game, now) else { return false };
    let access = if p.uav { mem::Access::Write } else { mem::Access::Read };
    let there = mem::home_for(p.addr(), access).is_some_and(|h| h.offset == 0 && unsafe { h.resource.GetDesc() }.Dimension == p.res.Dimension);
    let dev = DEVICE.load(Acquire);
    // A view over a texture replaced at its address is made again whatever lies there now: over
    // the new texture, or null (and kept) until one is there, never left naming the old one.
    if !(there || p.replaced) || dev.is_null() {
        return false;
    }
    REMAKING.set(true);
    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: game };
    unsafe {
        if p.uav {
            dev_uav_at(dev as *mut c_void, &p.res, p.view.as_ptr() as *const D3D12_UNORDERED_ACCESS_VIEW_DESC, h);
        } else {
            dev_view_at(dev as *mut c_void, &p.res, p.view.as_ptr() as *const D3D12_SHADER_RESOURCE_VIEW_DESC, h);
        }
    }
    REMAKING.set(false);
    pending::REMADE.hit();
    true
}

// exe: X-160, X-294
/// Slot 86: (device, stream desc {u64 size, pointer}, IID, out): a graphics pipeline from the
/// game's Direct3D 12 stream (programs.rs).
unsafe extern "system" fn dev_create_pipeline(this: *mut c_void, desc: *const [u64; 2], riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(29, "dev_create_pipeline");
    note(Kind::Pipeline, riid);
    let [size, ptr] = unsafe { *desc };
    let stream = unsafe { std::slice::from_raw_parts(ptr as *const u8, size as usize) };
    let root_obj = u64::from_le_bytes(stream[8..16].try_into().unwrap()) as *mut c_void;
    let root = real_of(root_obj);
    let dev = unsafe { typed::<ID3D12Device>(this) }.clone();
    let key = root_key(root_obj);
    let formats = pcrange::target_formats(stream);
    // Made on a worker (later.rs): the game holds its object at once.
    if later::on() {
        let owned = programs::Owned::new(stream);
        let keep = unsafe { ID3D12RootSignature::from_raw_borrowed(&root) }.cloned();
        let o = later_pipeline();
        let combo = pipelib::game_graphics_stage_combo(stream);
        let pp = pre_pipeline(o);
        pp.set_rt_formats(formats);
        pp.set_stage_combo(combo);
        let at = o as usize;
        later_or_at_bind_with_combo(o, pipelib::game_graphics_key(stream, key), combo, Box::new(move || {
            let _keep = keep;
            let r = programs::make(&dev, owned.bytes(), root_raw(&_keep), key);
            pipeline_made(at as *mut c_void, r);
        }));
        unsafe { *out = o };
        return S_OK;
    }
    let o = wrap_raw(Kind::Pipeline, std::ptr::null_mut()) as *mut c_void;
    pre_pipeline(o).set_rt_formats(formats);
    pipeline_made(o, programs::make(&dev, stream, root, key));
    unsafe { *out = o };
    S_OK
}

/// A pipeline object for the game whose real pipeline a worker makes: held by the worker too
/// until made.
fn later_pipeline() -> *mut c_void {
    let o = wrap_raw(Kind::Pipeline, std::ptr::null_mut());
    pre_pipeline(o as *mut c_void).pending.store(true, Release);
    unsafe { (*o).refs.fetch_add(1, AcqRel) };
    o as *mut c_void
}

static AHEAD: host::Counter = host::Counter::new("gfx: pipelines made ahead (an earlier run bound their description)");
static MADE_AT_BIND: host::Counter = host::Counter::new("gfx: pipelines made at their first bind (moved to the front of the workers)");
static BOUND_MADE: host::Counter = host::Counter::new("gfx: pipelines first bound already made (made ahead)");

/// A pipeline the workers make (`o`, its description's key `k`): ahead if an earlier run bound
/// the description, else at its first bind (`first_bind`).
fn later_or_at_bind(o: *mut c_void, k: u128, work: Box<dyn FnOnce() + Send>) {
    later_or_at_bind_with_combo(o, k, 0, work);
}

fn later_or_at_bind_with_combo(o: *mut c_void, k: u128, combo: u64, work: Box<dyn FnOnce() + Send>) {
    let pp = pre_pipeline(o);
    pp.set_game_key(k);
    if pipelib::bound_before(k) {
        pp.ahead.store(true, Relaxed);
        AHEAD.hit();
        later::push(o as usize, work);
    } else {
        later::park_with_combo(o as usize, combo, work);
    }
}

/// A list binds pipeline `p` (slot 86 SetPipelineState, a list's reset or creation): its first
/// bind this run is recorded for the next run, and one not made yet goes to the workers' front.
fn first_bind(p: *mut c_void) {
    let Some(pp) = try_pre_pipeline(p) else {
        return;
    };
    // Fast read-only check avoids 18M+ `LOCK XCHG` cache-line invalidations across render threads.
    if pp.bound.load(Relaxed) || pp.bound.swap(true, SeqCst) {
        return;
    }
    if let Some(k) = pp.game_key() {
        pipelib::bound_now(k);
    }
    // Its fade form, if it is made already (a pipeline still being made hands it over when it
    // is: `pipeline_made`), queued at background priority so speculative fade forms never race
    // against draw-blocking urgent compiles.
    if let Some(f) = pp.made().and_then(|m| m.fade_form.as_ref()) {
        f.make_ahead_bg();
    }
    if pp.pending.load(Acquire) && later::urge(p as usize) {
        MADE_AT_BIND.hit();
    } else {
        BOUND_MADE.hit();
    }
    // Speculatively pre-warm parked state-variant siblings sharing the exact same shader-stage
    // combo at bounded low priority once urgent/ahead/background queues drain.
    let combo = pp.stage_combo();
    if combo != 0 {
        later::urge_combo_siblings(combo);
    }
}

/// Active waiters in [`ready`] and their condition variable: zero cost when uncontended (one
/// atomic load on `pipeline_made`), immediate microsecond wakeup instead of a Windows timer-tick
/// `sleep(50 us)` poll when a draw blocks waiting for a worker-compiled pipeline.
static PIPELINE_WAITERS: AtomicUsize = AtomicUsize::new(0);
static PIPELINE_DONE: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

struct PipelineWaiterGuard;
impl Drop for PipelineWaiterGuard {
    fn drop(&mut self) {
        PIPELINE_WAITERS.fetch_sub(1, Release);
    }
}

fn wait_pipeline_pending(pending: &AtomicBool) {
    PIPELINE_WAITERS.fetch_add(1, SeqCst);
    let _guard = PipelineWaiterGuard;
    let mut g = PIPELINE_DONE.0.lock().unwrap_or_else(|e| e.into_inner());
    while pending.load(SeqCst) {
        let (next, _) = PIPELINE_DONE.1.wait_timeout(g, std::time::Duration::from_millis(2)).unwrap_or_else(|e| e.into_inner());
        g = next;
    }
}

#[inline]
pub(crate) fn notify_pipeline_done() {
    if PIPELINE_WAITERS.load(SeqCst) > 0 {
        let _g = PIPELINE_DONE.0.lock().unwrap_or_else(|e| e.into_inner());
        PIPELINE_DONE.1.notify_all();
    }
}

fn root_raw(r: &Option<ID3D12RootSignature>) -> *mut c_void {
    r.as_ref().map_or(std::ptr::null_mut(), |r| r.as_raw())
}

/// A pipeline made (on a worker, or in the game's call): its real pipeline or what it lacks, its
/// number and engine layouts, then the maker's hold released.
fn pipeline_made(o: *mut c_void, r: Result<ID3D12PipelineState, programs::Lacks>) {
    let pp = pre_pipeline(o);
    pp.number.store(programs::last_number(), Relaxed);
    let engine = programs::take_engine();
    let fade_form = programs::take_fade();
    let variants = programs::take_variants();
    let bounded = programs::take_bounded();
    let [tx, ty, tz] = programs::take_threads();
    pp.threads.store(tx as u64 | (ty as u64) << 21 | (tz as u64) << 42, Relaxed);
    let programs = programs::take_programs();
    let fp16 = programs::take_fp16();
    let (real_ok, lacks) = match r {
        Ok(p) => (Some(p), None),
        Err(l) => (None, Some(l)),
    };
    let has_made = engine.is_some()
        || fade_form.is_some()
        || variants.is_some()
        || bounded.is_some()
        || programs.is_some()
        || lacks.is_some()
        || fp16 != 0;
    if has_made {
        if pp.made.set(Box::new(PipelineMade {
            engine,
            fade_form,
            variants,
            bounded,
            programs,
            lacks,
            fp16,
        })).is_ok() {
            LIVE_PIPELINES_MADE.fetch_add(1, Relaxed);
        }
        // Bound before it was made (the bind urged it): the form follows at once. Paired with
        // `bound.swap(true, SeqCst)` + `made()` in `first_bind` so one always observes the other.
        // For `bound_before` pipelines made ahead, speculatively queue the fade form at lowest
        // (`background`) priority so it finishes before any faded draw without delaying primary PSOs.
        std::sync::atomic::fence(SeqCst);
        if let Some(f) = pp.made().and_then(|m| m.fade_form.as_ref()) {
            if pp.bound.load(SeqCst) || pp.ahead.load(Relaxed) {
                f.make_ahead_bg();
            }
        }
    }
    if let Some(p) = real_ok {
        unsafe { AtomicPtr::from_ptr(&raw mut (*(o as *mut Obj)).real).store(p.into_raw(), Release) };
    }
    if pp.pending.swap(false, SeqCst) {
        notify_pipeline_done();
        unsafe { release(o) };
    } else {
        notify_pipeline_done();
    }
}

/// A root signature object's key (a hash of the blob it was made from; 0 for none).
fn root_key(o: *mut c_void) -> u64 {
    try_pre_root(o).and_then(|r| r.root_key.get().copied()).unwrap_or(0)
}

static VIEW_TABLES: host::Counter = host::Counter::new("gfx: the game's view table placed (more than 1: made again, X-506..508 watch)");
static HEAP_WIDE_VIEWS: host::Counter = host::Counter::new("gfx: buffer views of 256 MiB or more (the whole graphics heap, X-416; X-506..508 watch)");
static HEAP_WIDE: host::Counter = host::Counter::new("gfx: buffers of 256 MiB or more made at a game address (the heap-wide one; more than 1: made again, X-506..508 watch)");

static CACHED_COMPUTE: host::Counter = host::Counter::new("gfx: compute pipelines asked from the game's cached descriptions (slot 67)");
static CACHED_COMPUTE_MADE: host::Counter = host::Counter::new("gfx: slot 67 answered from the store record's container (slot 62's path)");
static CACHED_COMPUTE_UNKNOWN: host::Counter = host::Counter::new("gfx: slot 67 records with no container known (answered failed: the game falls back to slot 62)");

/// The store's compute record ids (index.tsv's records, stage 7) -> the program's layout hash,
/// which names its container in the shader cache (`shader/containers/<hash>.dxbc`).
fn compute_records() -> &'static std::collections::HashMap<u64, String> {
    static R: OnceLock<std::collections::HashMap<u64, String>> = OnceLock::new();
    R.get_or_init(|| {
        let text = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("index.tsv")).unwrap_or_default();
        let mut m = std::collections::HashMap::new();
        for l in text.lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() > 7 && f[2] == "7" && f[6] != "-" {
                for r in f[7].split(',').filter_map(|r| u64::from_str_radix(r, 16).ok()) {
                    m.insert(r, f[6].to_string());
                }
            }
        }
        m
    })
}

/// Every store record id (index.tsv's records, any stage) -> its programs (key, stage).
fn store_records() -> &'static std::collections::HashMap<u64, Vec<(String, String)>> {
    static R: OnceLock<std::collections::HashMap<u64, Vec<(String, String)>>> = OnceLock::new();
    R.get_or_init(|| {
        let text = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("index.tsv")).unwrap_or_default();
        let mut m: std::collections::HashMap<u64, Vec<(String, String)>> = std::collections::HashMap::new();
        for l in text.lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() > 7 {
                for r in f[7].split(',').filter_map(|r| u64::from_str_radix(r, 16).ok()) {
                    m.entry(r).or_default().push((f[0].to_string(), f[2].to_string()));
                }
            }
        }
        m
    })
}

/// A compute record's container, read once and kept (the game's 2,689 records, a few MB).
fn record_container(record: u64) -> Option<Arc<Vec<u8>>> {
    compute_records().get(&record).and_then(|h| layout_container(h))
}

/// The container a layout hash names in the shader cache, read once and kept.
fn layout_container(h: &str) -> Option<Arc<Vec<u8>>> {
    static C: Mutex<Option<std::collections::HashMap<String, Option<Arc<Vec<u8>>>>>> = Mutex::new(None);
    if let Some(c) = C.lock().unwrap().as_ref().and_then(|m| m.get(h).cloned()) {
        return c;
    }
    let c = std::fs::read(host::paths::cache_dir().join("shader").join("containers").join(format!("{h}.dxbc"))).ok().map(Arc::new);
    C.lock().unwrap().get_or_insert_with(Default::default).insert(h.to_string(), c.clone());
    c
}

/// FNV-1a 64 of a program's machine code: how slot 67's code is found among the store's.
fn code_hash(code: &[u8]) -> u64 {
    code.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x100_0000_01b3))
}

/// The store's compute programs by their machine code (index.tsv's stage-7 rows: the program file
/// `programs/<key>.prog` holds the code, the row its layout hash) -> layout hash.
fn compute_codes() -> &'static std::collections::HashMap<u64, String> {
    static R: OnceLock<std::collections::HashMap<u64, String>> = OnceLock::new();
    R.get_or_init(|| {
        let text = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("index.tsv")).unwrap_or_default();
        let mut m = std::collections::HashMap::new();
        for l in text.lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() > 6 && f[2] == "7" && f[6] != "-" {
                let prog = std::fs::read(shader::programs_dir().join(format!("{}.prog", f[0]))).ok().and_then(|b| shader::store::Program::from_bytes(&b).ok());
                if let Some(p) = prog {
                    m.insert(code_hash(&p.code), f[6].to_string());
                }
            }
        }
        m
    })
}

static CACHED_BY_CODE: host::Counter = host::Counter::new("gfx: slot 67 answered from the program whose code the description names (+0x28, +0x30)");
static CACHED_RECORD_OTHER: host::Counter = host::Counter::new("gfx: slot 67 descriptions whose record id (+0x58) names another program than their code (the code's program used)");

// exe: X-411, X-413
/// The container slot 67's description names by its code: +0x28 the code's address, +0x30 its
/// bytes (the console's driver builds the pipeline from that code). In lanes1 the code's size was
/// the store program's one row before the record id's in 6 of 6 logged descriptions: the record id
/// at +0x58 names the next record, so the program is found by the code itself.
fn desc_container(desc: *const u8) -> Option<Arc<Vec<u8>>> {
    desc_layout(desc, compute_codes()).and_then(|h| layout_container(&h))
}

/// The layout hash of the program whose code slot 67's description names, among `codes`.
pub(crate) fn desc_layout(desc: *const u8, codes: &std::collections::HashMap<u64, String>) -> Option<String> {
    let (va, len) = unsafe { (std::ptr::read_unaligned(desc.add(0x28) as *const u64) as usize, std::ptr::read_unaligned(desc.add(0x30) as *const u64) as usize) };
    // ponytail: a VirtualQuery a call (2,689 in lanes1, at load and on job threads); mem's homes
    // if it shows in ours ms.
    if len == 0 || len > 1 << 24 || !readable(va, len) {
        return None;
    }
    let code = unsafe { std::slice::from_raw_parts(va as *const u8, len) };
    codes.get(&code_hash(code)).cloned()
}

// exe: X-411, X-412, X-413, X-414, X-415
/// Slot 67: (device, the game's cached console description, IID, out) -> HRESULT. The console's
/// own form of a cached pipeline: +0x00 the root signature, +0x58 the store's record id (X-411).
/// Answered as slot 62 would be from the standard description: the record's program container
/// (index.tsv's records, the shader cache's containers) with that root signature. A record with
/// no container known fails, and the game makes the pipeline through slot 62 itself.
unsafe extern "system" fn dev_cached_compute(this: *mut c_void, desc: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(30, "dev_cached_compute");
    CACHED_COMPUTE.hit();
    cached_request_log(67, desc);
    // The game's own description, built just before the call (X-411): no VirtualQuery here, which
    // walks the pages of the game's heap to size its region (milliseconds a call).
    let by_record = (!desc.is_null()).then(|| record_container(unsafe { std::ptr::read_unaligned(desc.add(0x58) as *const u64) })).flatten();
    let by_code = (!desc.is_null()).then(|| desc_container(desc)).flatten();
    let cs = match (by_code, by_record) {
        (Some(c), r) => {
            CACHED_BY_CODE.hit();
            if r.is_some_and(|r| !Arc::ptr_eq(&r, &c)) {
                CACHED_RECORD_OTHER.hit();
            }
            Some(c)
        }
        (None, r) => {
            host::go_on("gfx: slot 67 descriptions whose code matches no store program (the record id's program used)");
            r
        }
    };
    if let Some(cs) = cs {
        CACHED_COMPUTE_MADE.hit();
        let mut d: D3D12_COMPUTE_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
        unsafe { std::ptr::write(&mut d.pRootSignature as *mut _ as *mut *mut c_void, std::ptr::read_unaligned(desc as *const *mut c_void)) };
        d.CS = D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const _, BytecodeLength: cs.len() };
        d.NodeMask = 1;
        // The root signature stays the game's (a borrowed pointer in the description, never released here).
        return unsafe { dev_create_compute(this, &d, 0, 0, riid, out) };
    }
    CACHED_COMPUTE_UNKNOWN.hit();
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_FAIL
}

static ALLOCATOR_SLOT9: host::Counter = host::Counter::new("gfx: command-allocator slot 9 calls (the game's command-memory provider, not called: list memory is the host's)");

// exe: X-432, X-433
/// Allocator slot 9: (allocator, callback, context), the allocator's command-memory provider. The
/// host's lists have their own memory and the list cursors stay 0 (X-230), so the provider is never
/// called; the return is not read.
unsafe extern "system" fn allocator_slot9(_this: *mut c_void, _f: usize, _context: u64) {
    let _ours = crate::ours_at(31, "allocator_slot9");
    ALLOCATOR_SLOT9.hit();
}

static LIST_SLOT139: host::Counter = host::Counter::new("gfx: command-list slot 139 calls (Reset with a flags word)");

// exe: X-434, X-435
/// List slot 139: (list, allocator, pipeline 0, flags 0), the console's Reset with a flags word; a
/// failure int3s in the game.
unsafe extern "system" fn list_slot139(this: *mut c_void, alloc: *mut c_void, pipeline: *mut c_void, flags: u32) -> HRESULT {
    let _ours = crate::ours_at(32, "list_slot139");
    host::frames::issuing();
    LIST_SLOT139.hit();
    if flags != 0 {
        host::log!("gfx: list slot 139 flags {flags:#x}");
        host::stop!("gfx: a list reset with console flags (X-435 saw only 0)", ());
    }
    unsafe { list_reset(this, alloc, pipeline) }
}

static LIST_HEAPS: host::Counter = host::Counter::new("gfx: SetDescriptorHeaps calls (list slot 32)");

/// List slot 32 = SetDescriptorHeaps (Direct3D 12's 28, +4): (list, count, heap objects). The
/// game's view heap object holds the host heap (make_placed), so the reals pass as they are.
unsafe extern "system" fn list_descriptor_heaps(this: *mut c_void, n: u32, heaps: *const *mut c_void) {
    let _ours = crate::ours_at(33, "list_descriptor_heaps");
    LIST_HEAPS.hit();
    let mut real: Vec<*mut c_void> = unsafe { params(heaps, n) }.iter().map(|&h| real_of(h)).collect();
    if real.iter().any(|h| h.is_null()) {
        host::stop!("gfx: SetDescriptorHeaps with a heap object of no real heap (left out)", ());
        real.retain(|h| !h.is_null());
    }
    let n = real.len() as u32;
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetDescriptorHeaps)(r, n, real.as_ptr());
    }
}

/// Diag: the first cached-pipeline requests in full (for building them at load, with lane D): the
/// 0x70-byte record (lane X's survey) and 64 bytes behind each word of it that is readable memory.
fn cached_request_log(slot: u32, desc: *const u8) {
    static N: [std::sync::atomic::AtomicU32; 2] = [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)];
    // The count before the address check: VirtualQuery walks the pages of the region it finds to
    // size it, milliseconds in the game's large committed heap, so only the logged calls ask it
    // (gate6a: gfx busy about 3 s a second through the pre-warm's 25,450 calls, about 0.1 s after).
    if !cfg!(debug_assertions) || desc.is_null() || !first(&N[(slot == 57) as usize], 6) || !readable(desc as usize, 0x70) {
        return;
    }
    // Where the store's record ids stand in it (any stage's records, index.tsv).
    if readable(desc as usize, 0x200) {
        let at: Vec<String> = (0..0x40).filter_map(|k| {
            let w = unsafe { std::ptr::read_unaligned((desc as *const u64).add(k)) };
            store_records().get(&w).map(|p| format!("+{:#x} {w:016x} -> {p:?}", k * 8))
        }).collect();
        host::log!("gfx: cached pipeline request (slot {slot}): store record ids in its first 0x200 bytes: {at:?}");
    }
    let words: Vec<u64> = (0..14).map(|k| unsafe { std::ptr::read_unaligned((desc as *const u64).add(k)) }).collect();
    host::log!("gfx: cached pipeline request (slot {slot}) from {:#x}: {words:x?}", caller());
    for (k, &w) in words.iter().enumerate() {
        if w > 0x10000 && readable(w as usize, 64) {
            let q: Vec<u64> = (0..8).map(|j| unsafe { std::ptr::read_unaligned((w as *const u64).add(j)) }).collect();
            host::log!("gfx:   word {k} -> {q:x?}");
        }
    }
}

static CACHED_GRAPHICS: host::Counter = host::Counter::new("gfx: graphics pipelines asked from the game's cached descriptions (slot 57: answered failed, the game falls back to slot 86)");

// exe: X-420, X-421 (a failure skips the pre-warm only; the pipeline is made at first use, slot 86)
/// Slot 57: slot 67's graphics twin, (device, the game's cached console description, IID, out).
/// Answered failed (the game makes the pipeline through slot 86, by its programs' bytes). Its
/// record id at +0x138 names the store record after the one whose code it carries, as slot 67's
/// does (lanes1: the code sizes at +0x30/+0x50 were the previous record's in 6 of 6): a pipeline
/// made here must find its programs by that code, never by the record id.
unsafe extern "system" fn dev_cached_graphics(_this: *mut c_void, desc: *const u8, _riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(34, "dev_cached_graphics");
    CACHED_GRAPHICS.hit();
    cached_request_log(57, desc);
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_FAIL
}

// exe: X-415
/// Slot 62: (device, D3D12_COMPUTE_PIPELINE_STATE_DESC {root signature, CS container, node mask
/// 1}, 0, 0, IID, out) -> HRESULT: a compute pipeline from its converted program (programs.rs).
unsafe extern "system" fn dev_create_compute(this: *mut c_void, desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC, _a: u32, _b: usize, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(35, "dev_create_compute");
    note(Kind::Pipeline, riid);
    let d = unsafe { &*desc };
    let root_obj = unsafe { std::ptr::read(&d.pRootSignature as *const _ as *const *mut c_void) };
    let real_root = (!real_of(root_obj).is_null()).then(|| unsafe { typed::<ID3D12RootSignature>(root_obj).clone() });
    let cs = unsafe { std::slice::from_raw_parts(d.CS.pShaderBytecode as *const u8, d.CS.BytecodeLength) };
    let dev = unsafe { typed::<ID3D12Device>(this) }.clone();
    let key = root_key(root_obj);
    if later::on() {
        let k = pipelib::game_compute_key(cs, key);
        let cs = programs::kept_container(cs);
        let o = later_pipeline();
        let at = o as usize;
        later_or_at_bind(o, k, Box::new(move || {
            let r = programs::make_compute(&dev, &cs, real_root, key);
            pipeline_made(at as *mut c_void, r);
        }));
        unsafe { *out = o };
        return S_OK;
    }
    let o = wrap_raw(Kind::Pipeline, std::ptr::null_mut()) as *mut c_void;
    pipeline_made(o, programs::make_compute(&dev, cs, real_root, key));
    unsafe { *out = o };
    S_OK
}

// --- The draw census (VICTORY_CENSUS=1) ------------------------------------------------------
// For presents 0, 1, 2 and every 300th: each draw's pipeline, its programs, and the targets it
// draws into, named as the surface the game presents or not: a black frame names what was drawn
// into what.

#[derive(Clone, Copy, Default)]
struct Target {
    real: usize,
    format: u32,
    width: u64,
    height: u32,
}

fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CENSUS").as_deref() == Ok("1"))
}

/// Target views by their game handle (census only).
static TARGETS: Mutex<Option<std::collections::HashMap<usize, Target>>> = Mutex::new(None);
/// The real resources of every surface the game presented (census).
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn census_target(h: usize, res: *mut c_void, format: Option<u32>) {
    if !census_on() {
        return;
    }
    let real = real_of(res) as usize;
    let d = (real != 0).then(|| unsafe { typed::<ID3D12Resource>(res).GetDesc() });
    let t = Target { real, format: format.filter(|&f| f != 0).or(d.map(|d| d.Format.0 as u32)).unwrap_or(0), width: d.map_or(0, |d| d.Width), height: d.map_or(0, |d| d.Height) };
    TARGETS.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(h, t);
}

fn census_lookup(h: usize) -> Target {
    TARGETS.lock().unwrap().as_ref().and_then(|m| m.get(&h).copied()).unwrap_or_default()
}

/// A presented surface (present.rs): remembered for the census.
pub(crate) fn census_presented(surface: *mut c_void) {
    if census_on() {
        let r = real_of(surface) as usize;
        let mut p = PRESENTED.lock().unwrap();
        if !p.contains(&r) {
            p.push(r);
        }
    }
}

/// One census line for a draw or dispatch, on a census present (at most 400 a present).
fn census(list: *mut c_void, what: std::fmt::Arguments) {
    if !census_on() {
        return;
    }
    let n = host::meter::presents();
    if n >= 3 && n % 300 != 0 {
        return;
    }
    static AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    static LINES: AtomicU32 = AtomicU32::new(0);
    if AT.swap(n, Relaxed) != n {
        LINES.store(0, Relaxed);
    }
    if LINES.fetch_add(1, Relaxed) >= 400 {
        return;
    }
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    let (num, progs) = if p.is_null() {
        (0, String::new())
    } else {
        let pp = pre_pipeline(p);
        (pp.number.load(Relaxed), pp.made().and_then(|m| m.programs.clone()).unwrap_or_default())
    };
    let presented = PRESENTED.lock().unwrap().clone();
    let targets: Vec<String> = lp.targets.lock().unwrap().iter().map(|t| {
        format!("{} {}x{}{}", t.format, t.width, t.height, if t.real != 0 && presented.contains(&t.real) { " (the presented surface)" } else if t.real == 0 { " (none)" } else { "" })
    }).collect();
    let views = if engine::on() { lp.eng.lock().unwrap().views_text() } else { String::new() };
    host::log!("gfx: census present {n}: {what} on {}: pipeline {num} [{progs}] into [{}]; root views [{views}]", object_name(real_of(list)), targets.join(", "));
}

/// The frame's work (TOP10 a3): draws, dispatches, mesh dispatches, indirect executes and
/// pipeline binds, each counted on its counter (a plain add to the calling thread's own cell: the
/// five were locked adds on one line shared by every recording thread) and handed to the meter
/// (per-second line) once a present, as the counter's rise since the present before.
pub(crate) const DRAW: usize = 0;
pub(crate) const DISPATCH: usize = 1;
pub(crate) const MESH: usize = 2;
pub(crate) const INDIRECT: usize = 3;
const BIND: usize = 4;
/// Each counter's value at the last present.
static TALLY_SEEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static TALLIED: [host::Counter; 5] = [
    host::Counter::new("gfx: draws"),
    host::Counter::new("gfx: dispatches"),
    host::Counter::new("gfx: mesh dispatches"),
    host::Counter::new("gfx: indirect executes"),
    host::Counter::new("gfx: pipelines bound"),
];

#[inline]
pub(crate) fn tally(k: usize) {
    TALLIED[k].hit();
}

pub(crate) fn tallies_to_meter() {
    for (seen, c) in TALLY_SEEN.iter().zip(&TALLIED) {
        let total = c.get();
        let n = total.wrapping_sub(seen.swap(total, Relaxed));
        if n != 0 {
            host::meter::count(c.name, n, false);
        }
    }
    host::meter::gauge("gfx: live wrapped pipelines", LIVE_PIPELINES.load(Relaxed) as f64);
    host::meter::gauge("gfx: live compiled pipelines (PipelineMade allocated)", LIVE_PIPELINES_MADE.load(Relaxed) as f64);
    host::meter::gauge("gfx: live wrapped resources", LIVE_RESOURCES.load(Relaxed) as f64);
    host::meter::gauge("gfx: live wrapped lists", LIVE_LISTS.load(Relaxed) as f64);
    host::meter::gauge("gfx: OBJECT_NAMES live entries", OBJECT_NAMES_LEN.load(Relaxed) as f64);
    engine::metrics_to_meter();
    pipelib::metrics_to_meter();
}

pub(crate) static MESH_OVER: host::Counter = host::Counter::new("gfx: mesh dispatches over the PC's group limits (65,535 a side, 2^22 in all: left out)");
pub(crate) static WAITED: host::Counter = host::Counter::new("gfx: draws and dispatches that waited for their pipeline (made at first use: neither the prebuild nor the library held it)");
pub(crate) static WAIT_MS: host::Counter = host::Counter::new("gfx: milliseconds draws and dispatches waited for their pipeline, in all");
pub(crate) static WAIT_MAX: host::Counter = host::Counter::new("gfx: the longest one draw or dispatch waited for its pipeline (ms)");
static WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WAIT_MAX_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MADE_HERE: host::Counter = host::Counter::new("gfx: pipelines a draw moved to the front of the workers (no worker had started them)");

// exe: X-420, X-421
/// A draw or dispatch may go: its pipeline is made (a pipeline made late is set on the PC list
/// now). The console's pipeline is usable when slot 86 or 67 returns, and the game draws with it
/// at once; gfx answers at once and makes it on a worker, from the library when the prebuild or
/// an earlier run stored it. One still being made is waited for, with no limit, as a PC game
/// compiles at first use: never skipped (a skipped draw is a missing part of the frame). The wait
/// is counted and each of the first 64 logged with its size, which names what the prebuild missed.
fn ready(list: *mut c_void) -> bool {
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    if p.is_null() {
        return true;
    }
    let pp = pre_pipeline(p);
    if pp.pending.load(Acquire) {
        let wait_n = WAITED.hit();
        let _part = part(208, "part a draw waiting for its pipeline");
        // Not made on the game's thread (gate6f: a render worker sat in the driver's compiler
        // for the whole frame, one cold pipeline after another, and the game's watchdog ended
        // the run): to the front of the workers, which compile side by side.
        let queued = later::urge(p as usize);
        if queued {
            MADE_HERE.hit();
        }
        let start = std::time::Instant::now();
        wait_pipeline_pending(&pp.pending);
        waited(p, start.elapsed(), queued, wait_n);
    }
    let real = real_of(p);
    if !real.is_null() && lp.pc_pipeline.load(Relaxed) != real && !lp.fade_on.load(Relaxed) && lp.variant.load(Relaxed).is_null() {
        lp.pc_pipeline.store(real, Relaxed);
        unsafe {
            let (v, r) = pc::<List>(list);
            (v.SetPipelineState)(r, real)
        }
    }
    true
}

static HANG_TRAPS: host::Counter = host::Counter::new("gfx: the game's hang handler ran and its trap was not taken (the render thread took over 30 s: a first-use pipeline compile; a PC game hitches there, it does not end)");

/// Site `gfx_hang_trap` (the game's hang handler at its deliberate write to
/// address 0; run 46: two render workers waited in `ready` for a pipeline the driver
/// was compiling, 30 s passed and the handler ended the run): the console's hang detector is not
/// a PC game's; the write is not made, the handler returns and the game goes on waiting.
/// `VICTORY_HANG_TRAP=1`: the game's own trap.
///
/// # Safety
/// Called by the site only.
pub(crate) unsafe extern "system" fn hang_trap() {
    if std::env::var_os("VICTORY_HANG_TRAP").is_some_and(|v| v == "1") {
        unsafe { std::ptr::write_volatile(std::ptr::null_mut::<u32>(), 0x4d8b_d421) };
    }
    if HANG_TRAPS.hit() <= 4 {
        host::log!("gfx: the game's hang handler ran (draws that waited for a pipeline so far: {}): its trap is not taken", WAITED.get());
    }
}

/// A draw waited `t` for pipeline `p` (`queued`: no worker had started it): counted, the longest
/// kept, the first 64 logged with the pipeline's game key.
fn waited(p: *mut c_void, t: std::time::Duration, queued: bool, wait_n: u64) {
    let us = t.as_micros() as u64;
    host::frames::add_pso_wait_us(us);
    // Each adds only the whole milliseconds its own wait carried the totals over.
    let before = WAIT_US.fetch_add(us, Relaxed);
    WAIT_MS.add((before + us) / 1000 - before / 1000);
    let longest = WAIT_MAX_US.fetch_max(us, Relaxed);
    if us > longest {
        WAIT_MAX.add(us / 1000 - longest / 1000);
    }
    if wait_n <= 64 {
        host::log!("gfx: a draw waited {:.1} ms for pipeline {p:p} (game key {:?}; {})", us as f64 / 1000.0, pre_pipeline(p).game_key(), if queued { "no worker had started it" } else { "a worker was making it" });
    }
}

/// The programs a list's current pipeline lacks (skip mode), if it lacks any.
fn lacking<'a>(list: *mut c_void) -> Option<&'a programs::Lacks> {
    let p = pre_list(list).pipeline.load(Relaxed);
    if p.is_null() { None } else { pre_pipeline(p).made().and_then(|m| m.lacks.as_ref()) }
}


/// The game's return address (the frame above ours), for the log.
#[inline(always)]
fn caller() -> usize {
    let mut f = [std::ptr::null_mut(); 1];
    unsafe { windows::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, &mut f, None) };
    f[0] as usize
}

static MEMORY_WAITS: host::Counter = host::Counter::new("gfx: GPU waits on memory (list slot 74), queue waits on the cell's fence at their place in the list (sched.rs)");

// exe: X-441, X-442, X-470
/// List slot 74, console Wait64BitValueX(address, compare, value, flags): the card's front end
/// stops at this point of the list until the u64 at the address compares true. The game passes
/// compare 7 (greater or equal) with flags 1 (the PFP engine: X-441, the frame gate and a compute
/// pass's cell on the direct list) or 0 (a direct pass's cell on the compute list); flags 2 (also
/// the CE) and a poll interval in the high half are the same condition on the PC. The list is cut
/// here: the part before it goes to the queue at once, a queue wait on the cell's fence stands
/// before the rest (sched.rs).
unsafe extern "system" fn list_wait_memory(this: *mut c_void, at: usize, op: u32, value: u64, flags: u32) {
    let _ours = crate::ours_at(36, "list_wait_memory");
    MEMORY_WAITS.hit();
    if op != 7 {
        host::log!("gfx: a memory wait with compare {op} at {at:#x} for {value}");
        host::stop!("gfx: a memory wait with a compare other than greater-or-equal (waited as greater-or-equal)", ());
    }
    static FLAGS_LO: AtomicU64 = AtomicU64::new(0);
    if flags < 64 {
        let bit = 1u64 << flags;
        if FLAGS_LO.fetch_or(bit, Relaxed) & bit == 0 {
            host::log!("gfx: memory waits with flags {flags:#x} (first at {at:#x} for {value}, thread {})", unsafe { windows::Win32::System::Threading::GetCurrentThreadId() });
        }
    } else {
        static FLAGS_HI: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut seen = FLAGS_HI.lock().unwrap();
        if !seen.contains(&flags) {
            seen.push(flags);
            host::log!("gfx: memory waits with flags {flags:#x} (first at {at:#x} for {value}, thread {})", unsafe { windows::Win32::System::Threading::GetCurrentThreadId() });
        }
    }
    if flags & 0xfffc != 0 {
        host::stop!("gfx: a memory wait with unknown flags (waited as the plain wait)", ());
    }
    // Another queue may write any depth texture while we wait on this cell.
    pre_list(this).twin_state.clear();
    unsafe { sched::wait(this, at, value) };
}

/// Whether the queue has work held behind it: nothing of ours holds a queue's work (sched.rs).
pub(crate) fn queued_work(_q: *mut c_void) -> bool {
    false
}

/// Run `f` in the queue's order: at once (nothing of ours holds a queue's work, sched.rs).
pub(crate) fn in_order(_q: *mut c_void, _hold: bool, f: impl FnOnce() + Send + 'static) {
    f()
}

thread_local! {
    static IN_GFX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Per-thread stride counter for 1-in-64 sampled `ours` accounting on hot patched sites (I5).
    static SAMPLED_OURS_N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Sampled `ours` stride (1 in 64 calls timed via QPC, elapsed scaled by 64).
const OURS_SAMPLE_STRIDE: u64 = 64;

/// Sampled `ours` guard for high-frequency patched entries (`copy_record`, `copy_descriptor`,
/// `chunk_retired`): 63 of 64 calls pay only a thread-local counter bump; 1 in 64 times with QPC
/// and reports `dt * 64` to `host::meter::add_ours_ns` (and `CALL_COSTS` when `VICTORY_CALL_COSTS=1`).
pub(crate) struct SampledEntry {
    t0: u64,
    site: usize,
    name: &'static str,
}

#[cfg(test)]
impl SampledEntry {
    pub(crate) fn is_timed(&self) -> bool {
        self.t0 != 0
    }
}

#[inline]
pub(crate) fn ours_sampled(site: usize, name: &'static str) -> SampledEntry {
    let n = SAMPLED_OURS_N.get();
    SAMPLED_OURS_N.set(n.wrapping_add(1));
    if (n & (OURS_SAMPLE_STRIDE as u32 - 1)) != 0 || IN_GFX.get() {
        return SampledEntry { t0: 0, site: 0, name: "" };
    }
    IN_GFX.set(true);
    SampledEntry { t0: host::frames::qpc().max(1), site, name }
}

impl Drop for SampledEntry {
    #[inline]
    fn drop(&mut self) {
        if self.t0 == 0 {
            return;
        }
        let dt = host::frames::qpc().saturating_sub(self.t0);
        let ns = host::frames::ticks_to_ns(dt);
        let scaled = ns.saturating_mul(OURS_SAMPLE_STRIDE);
        host::meter::add_ours_ns(host::meter::Layer::Gfx, scaled);
        if call_costs() {
            let _ = CALL_NAMES[self.site].set(self.name);
            CALL_COSTS[self.site].0.fetch_add(OURS_SAMPLE_STRIDE, Relaxed);
            CALL_COSTS[self.site].1.fetch_add(scaled, Relaxed);
            if ns > 50_000 {
                CALL_SLOW[self.site].fetch_add(OURS_SAMPLE_STRIDE, Relaxed);
            }
        }
        IN_GFX.set(false);
    }
}

/// Time inside gfx on the calling thread (the game's), metered as our layer's (PLAN 17.2) at
/// every entry from the game; a call from gfx into another of its entries is not counted twice.
pub(crate) struct Entry(Option<host::meter::Ours>, Option<(usize, std::time::Instant)>);
pub(crate) fn ours() -> Entry {
    if IN_GFX.get() {
        return Entry(None, None);
    }
    IN_GFX.set(true);
    Entry(Some(host::meter::ours(host::meter::Layer::Gfx)), None)
}
/// `ours` at game entry `i` (`name`): with `VICTORY_CALL_COSTS=1` its calls and time are summed
/// per entry, and the top 15 by time logged each second (`call_costs`).
pub(crate) fn ours_at(i: usize, name: &'static str) -> Entry {
    let mut e = ours();
    if e.0.is_some() && call_costs() {
        let _ = CALL_NAMES[i].set(name);
        e.1 = Some((i, std::time::Instant::now()));
    }
    e
}
/// 1-in-64 sampled part timer (`VICTORY_CALL_COSTS=1`) for hot inner sub-phases so profiling
/// itself does not add QPC overhead on every draw.
pub(crate) struct SampledPart {
    t0: u64,
    site: usize,
    name: &'static str,
}
thread_local! {
    static SAMPLED_PART_N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
#[inline]
pub(crate) fn part_sampled(site: usize, name: &'static str) -> SampledPart {
    if !call_costs() {
        return SampledPart { t0: 0, site: 0, name: "" };
    }
    let n = SAMPLED_PART_N.get();
    SAMPLED_PART_N.set(n.wrapping_add(1));
    if (n & (OURS_SAMPLE_STRIDE as u32 - 1)) != 0 {
        return SampledPart { t0: 0, site: 0, name: "" };
    }
    SampledPart { t0: host::frames::qpc().max(1), site, name }
}
impl Drop for SampledPart {
    #[inline]
    fn drop(&mut self) {
        if self.t0 == 0 {
            return;
        }
        let dt = host::frames::qpc().saturating_sub(self.t0);
        let ns = host::frames::ticks_to_ns(dt);
        let scaled = ns.saturating_mul(OURS_SAMPLE_STRIDE);
        let _ = CALL_NAMES[self.site].set(self.name);
        CALL_COSTS[self.site].0.fetch_add(OURS_SAMPLE_STRIDE, Relaxed);
        CALL_COSTS[self.site].1.fetch_add(scaled, Relaxed);
        if ns > 50_000 {
            CALL_SLOW[self.site].fetch_add(OURS_SAMPLE_STRIDE, Relaxed);
        }
    }
}

/// A part of an entry's work timed on its own (`VICTORY_CALL_COSTS=1`), at table index `i` of
/// 200 and up: listed with the entries, left out of their total (it is inside one of them).
pub(crate) struct Timed(Option<(usize, std::time::Instant)>);
pub(crate) fn part(i: usize, name: &'static str) -> Timed {
    Timed(call_costs().then(|| {
        let _ = CALL_NAMES[i].set(name);
        (i, std::time::Instant::now())
    }))
}
impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((i, t)) = self.0.take() {
            let ns = t.elapsed().as_nanos() as u64;
            CALL_COSTS[i].0.fetch_add(1, Relaxed);
            CALL_COSTS[i].1.fetch_add(ns, Relaxed);
            if ns > 50_000 {
                CALL_SLOW[i].fetch_add(1, Relaxed);
            }
        }
    }
}
impl Drop for Entry {
    fn drop(&mut self) {
        if let Some((i, t)) = self.1.take() {
            let ns = t.elapsed().as_nanos() as u64;
            CALL_COSTS[i].0.fetch_add(1, Relaxed);
            CALL_COSTS[i].1.fetch_add(ns, Relaxed);
            if ns > 50_000 {
                CALL_SLOW[i].fetch_add(1, Relaxed);
            }
        }
        if self.0.take().is_some() {
            IN_GFX.set(false);
        }
    }
}

const CALL_SITES: usize = 256;
static CALL_COSTS: [(AtomicU64, AtomicU64); CALL_SITES] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; CALL_SITES];
/// Calls over 50 microseconds, per entry.
static CALL_SLOW: [AtomicU64; CALL_SITES] = [const { AtomicU64::new(0) }; CALL_SITES];
static CALL_NAMES: [OnceLock<&'static str>; CALL_SITES] = [const { OnceLock::new() }; CALL_SITES];

/// `VICTORY_CALL_COSTS=1`: each game entry's calls and time (on the game's threads), the top 15
/// by time logged once a second.
fn call_costs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_CALL_COSTS").as_deref() == Ok("1");
        if on {
            std::thread::spawn(|| {
                let mut sec = 0u64;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    sec += 1;
                    let mut v: Vec<(&str, u64, u64, u64)> = (0..CALL_SITES)
                        .filter_map(|i| {
                            let (n, ns, slow) = (CALL_COSTS[i].0.swap(0, Relaxed), CALL_COSTS[i].1.swap(0, Relaxed), CALL_SLOW[i].swap(0, Relaxed));
                            (n > 0).then(|| (*CALL_NAMES[i].get().unwrap_or(&"?"), n, ns, slow))
                        })
                        .collect();
                    v.sort_by(|a, b| b.2.cmp(&a.2));
                    // Parts (names "part ...") are inside entries: not in the total.
                    let total: u64 = v.iter().filter(|x| !x.0.starts_with("part ")).map(|x| x.2).sum();
                    let top: Vec<String> = v.iter().take(24).map(|(name, n, ns, slow)| format!("{name} {n} {:.1} ms ({:.1} us a call, {slow} over 50 us)", *ns as f64 / 1e6, *ns as f64 / 1e3 / *n as f64)).collect();
                    host::log!("gfx: calls sec {sec}: {:.1} ms in gfx entries: {}", total as f64 / 1e6, top.join(", "));
                }
            });
        }
        on
    })
}

/// The game's return addresses above ours, for the log.
#[inline(always)]
fn callers() -> Vec<usize> {
    // The exe has no unwind tables registered, so past the first game frame: words on the stack
    // above ours that look like the exe's code addresses (a scan, for the log only).
    let mut f = [std::ptr::null_mut(); 1];
    unsafe { windows::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, &mut f, None) };
    let mut out = vec![f[0] as usize];
    let here = &f as *const _ as usize;
    for k in 0..256 {
        let w = unsafe { std::ptr::read_volatile((here + k * 8) as *const usize) };
        if (0x1_4000_1000..0x1_4700_0000).contains(&w) && !out.contains(&w) {
            out.push(w);
            if out.len() == 6 {
                break;
            }
        }
    }
    out
}

static LIST_MARKERS: host::Counter = host::Counter::new("gfx: GPU breadcrumb markers (list slot 71; not written: nothing reads them)");
static LIST_TIMESTAMPS: host::Counter = host::Counter::new("gfx: end-of-pipe timestamps to a game address (list slot 72)");

// exe: X-438
/// List slot 71: (list, address, u32 value, 0, u32 mode 0), a 32-bit marker into the frame's
/// breadcrumb block for hang dumps; nothing in the game reads it back, so it is counted only.
unsafe extern "system" fn list_slot71(_this: *mut c_void, _at: u64, _value: u32, _flush: u32, _mode: u32) {
    let _ours = crate::ours_at(37, "list_slot71");
    LIST_MARKERS.hit();
}

// exe: X-439, X-440, X-467
/// List slot 72 (console Write64BitValueBottomOfPipeX: destination, value, flush, flags). The
/// game passes flags GPU_TIMESTAMP (1) at its timestamp queries (X-439; the value ignored) and
/// flags 0 with the frame number and flush 0x800 after a pass (two sites, a pass object's cell
/// that another queue's slot 74 waits for: sched.rs). SYSTEM_TIMESTAMP (2) is a named stop: no
/// site passes it.
/// (list, address, 0, 0, u32 mode 1), an end-of-pipe timestamp written to a query
/// object's slot (query kind 2): a TIMESTAMP query into a page of the list's, the page resolved
/// once at the list's close (`list_close`, the form Microsoft's samples use: one resolve per
/// range at the end, none between the game's commands), and each 8 bytes copied to the address
/// once the submission has completed. Pages are made once and reused (`STAMP_POOL`).
unsafe extern "system" fn list_timestamp_to(this: *mut c_void, at: usize, value: u64, flush: u32, mode: u32) {
    let _ours = crate::ours_at(38, "list_timestamp_to");
    LIST_TIMESTAMPS.hit();
    if mode == 0 {
        // Flags 0 (gate6b): the 64-bit value itself, at the bottom of the pipe; the game gates
        // later GPU work on it (list slot 74). Written by the processor when the card is past
        // this list's submission (`deliver_stamps`): a card write into the home was refused
        // where the list had already used that buffer for vertices (gate6j, ERROR 538).
        static VALUES: host::Counter = host::Counter::new("gfx: bottom-of-pipe values (list slot 72, flags 0) written when their submission is done");
        VALUES.hit();
        let mut pages = pre_list(this).stamp_pages.lock().unwrap();
        if pages.last().is_none_or(|(_, s)| s.outs.len() as u32 == STAMPS_PER_PAGE) {
            match StampPage::get() {
                Some(s) => pages.push((0, s)),
                None => host::stop!("gfx: a timestamp page could not be made", return),
            }
        }
        pages.last_mut().unwrap().1.values.push((at, value));
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if first(&N, 600) {
            host::log!("gfx: value {value} to {at:#x} recorded on list {this:p} (slot 72, flags 0, flush {flush:#x})");
        }
        drop(pages);
        // The card's order: the cell's fence is signalled by the queue after the work before
        // this point (the list is cut here; sched.rs). The flush (0x800, the L2 write-back) is
        // the fence's: the queue's signal makes the work before it visible to the queues that wait.
        unsafe { sched::write(this, at, value) };
        return;
    }
    if mode != 1 {
        host::log!("gfx: list slot 72 with flags {mode:#x} (value {value:#x}, flush {flush:#x}) to {at:#x}");
        host::stop!("gfx: a bottom-of-pipe write that is not a GPU timestamp (list slot 72)", return);
    }
    sched::before_work(this);
    let (v, r) = unsafe { pc::<List>(this) };
    if unsafe { (v.base__.GetType)(r) } == D3D12_COMMAND_LIST_TYPE_COPY {
        host::stop!("gfx: a timestamp to an address on a copy list (copy-queue timestamps not checked)", return);
    }
    // `VICTORY_SLOT72=0`: record nothing on the list (for isolating a card hang; the game's
    // address keeps what it held).
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("VICTORY_SLOT72").as_deref() == Ok("0")) {
        return;
    }
    let mut pages = pre_list(this).stamp_pages.lock().unwrap();
    if pages.last().is_none_or(|(_, s)| s.outs.len() as u32 == STAMPS_PER_PAGE) {
        match StampPage::get() {
            Some(s) => pages.push((0, s)),
            None => host::stop!("gfx: a timestamp page could not be made", return),
        }
    }
    let page = pages.len() - 1;
    let s = &mut pages.last_mut().unwrap().1;
    let i = s.outs.len() as u32;
    // Into PC memory the card writes (the game's address is those bytes): resolved there by the
    // card, as the console writes it. Else copied by the processor before the game's signal.
    match (at % 8 == 0).then(|| mem::home(at as u64)).flatten().filter(|h| h.pc != 0 && h.gpu != 0 && h.contiguous >= 8 && card_writes(&h.resource)) {
        Some(h) => {
            GPU_STAMPS.hit();
            bufwrites::record(at as u64, 8, bufwrites::KIND_QUERY_RESOLVE);
            s.outs.push(0);
            s.gpu.push((i, h.resource, h.offset));
        }
        None => s.outs.push(at),
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 32) {
        host::log!("gfx: list slot 72: timestamp {i} of page {page} on list {this:p} to {at:#x}");
    }
    unsafe { (v.EndQuery)(r, s.heap.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, i) };
}

/// At a list's close: each of its timestamp pages resolved in one call, after every command of
/// the game's.
fn resolve_stamps(this: *mut c_void) {
    let pages = pre_list(this).stamp_pages.lock().unwrap();
    if pages.is_empty() {
        return;
    }
    let (v, r) = unsafe { pc::<List>(this) };
    for (_, s) in pages.iter() {
        if s.outs.is_empty() {
            continue;
        }
        unsafe { (v.ResolveQueryData)(r, s.heap.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, 0, s.outs.len() as u32, s.back.as_raw(), 0) };
        for (i, res, off) in &s.gpu {
            unsafe {
                writers::touch(r, res.as_raw());
                states::write(this, res.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0);
                (v.ResolveQueryData)(r, s.heap.as_raw(), D3D12_QUERY_TYPE_TIMESTAMP, *i, 1, res.as_raw(), *off);
            }
        }
    }
}

/// A home's buffer the card may write (not an upload heap's).
fn card_writes(r: &ID3D12Resource) -> bool {
    let mut p = D3D12_HEAP_PROPERTIES::default();
    unsafe { r.GetHeapProperties(Some(&mut p), None) }.is_ok() && p.Type != D3D12_HEAP_TYPE_UPLOAD
}

/// Timestamp pages not in use: made once, back here after their submission is delivered.
static STAMP_POOL: Mutex<Vec<StampPage>> = Mutex::new(Vec::new());

const STAMPS_PER_PAGE: u32 = 64;

/// Timestamps of one recording: a query heap, the read-back buffer they resolve to, and the game
/// address each one goes to.
struct StampPage {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// Each timestamp's game address (0: the card writes it, `gpu`).
    outs: Vec<usize>,
    /// Timestamps the card resolves into their address's home: (index, home buffer, offset).
    gpu: Vec<(u32, ID3D12Resource, u64)>,
    /// Plain values (list slot 72, flags 0) the processor writes when the submission is done:
    /// (game address, value).
    values: Vec<(usize, u64)>,
}

impl StampPage {
    /// A page from the pool, or a new one.
    fn get() -> Option<StampPage> {
        if let Some(s) = STAMP_POOL.lock().unwrap().pop() {
            return Some(s);
        }
        StampPage::new()
    }

    /// Back to the pool, empty.
    fn put(mut self) {
        self.outs.clear();
        self.gpu.clear();
        self.values.clear();
        STAMP_POOL.lock().unwrap().push(self);
    }

    fn new() -> Option<StampPage> {
        let dev = device()?;
        let mut heap: Option<ID3D12QueryHeap> = None;
        unsafe { dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS_PER_PAGE, NodeMask: 0 }, &mut heap) }.ok()?;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: STAMPS_PER_PAGE as u64 * 8, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let mut back: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back) }.ok()?;
        STAMP_PAGES.hit();
        Some(StampPage { heap: heap?, back: back?, outs: Vec::new(), gpu: Vec::new(), values: Vec::new() })
    }
}

static STAMP_PAGES: host::Counter = host::Counter::new("gfx: timestamp pages made (list slot 72)");
static GPU_STAMPS: host::Counter = host::Counter::new("gfx: timestamps the card resolves into their address's home (PC memory it writes)");
static STAMPS_DELIVERED: host::Counter = host::Counter::new("gfx: timestamps copied to their game address after their submission");

/// What the card made for the game's memory in every completed submission of this queue, put
/// there: timestamps and values (slot 72) and copies out of a texture's home (slot 62). Called
/// at each submit and before the game is told a fence passed (fence slots 8, 9, 12): the game
/// reads these bytes only after its fence (X-468; the readback helper waits on its fence), so
/// nothing of ours writes there after the game could see the work done, and no signal is held.
/// The copies out are returned, to be made outside the queue list's lock (a read-back goes
/// through stream, which may call back into gfx).
/// Pop completed copy-outs and timestamp pages from one queue without running `Map`/`Unmap` under
/// `QUEUES.lock()`.
#[must_use]
fn take_ready_stamps(q: &QueuePre) -> (Vec<CopyOut>, Vec<(u64, StampPage)>) {
    let Some(fence) = q.fence.get() else { return (Vec::new(), Vec::new()) };
    let done = unsafe { fence.GetCompletedValue() };
    let outs: Vec<CopyOut> = {
        let mut c = q.copy_outs.lock().unwrap();
        if c.iter().any(|(v, _)| *v <= done) {
            let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut *c).into_iter().partition(|(v, _)| *v <= done);
            *c = waiting;
            ready.into_iter().map(|(_, o)| o).collect()
        } else {
            Vec::new()
        }
    };
    let mut pages = q.stamp_pages.lock().unwrap();
    if pages.is_empty() {
        return (outs, Vec::new());
    }
    let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut *pages).into_iter().partition(|(value, _)| *value <= done);
    *pages = waiting;
    drop(pages);
    let ready_done = ready.into_iter().map(|(_, s)| (done, s)).collect();
    (outs, ready_done)
}

/// Copies out of a texture's home, made: the texture's card bytes read back into the game's
/// memory, then to the copy's destination.
fn copy_out(outs: Vec<CopyOut>) {
    for c in outs {
        if !textures::read_back(c.tex as *mut c_void) {
            COPIES_OUT_FAILED.hit();
        }
        unsafe { std::ptr::copy(c.src as *const u8, c.dst as *mut u8, c.bytes as usize) };
    }
}

/// Serializes timestamp writes across concurrent `deliver_all()` callers so no fence-completion
/// check returns before popped timestamps have been copied into game memory, without holding
/// `QUEUES.lock()` across readback `Map`/`Unmap`.
static DELIVER_LOCK: Mutex<()> = Mutex::new(());

/// Every queue's finished timestamps and values delivered now (a gate may be waiting on one).
fn deliver_all() {
    let outs = {
        let _deliver = DELIVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut outs: Vec<CopyOut> = Vec::new();
        let mut ready_pages: Vec<(u64, StampPage)> = Vec::new();
        {
            let qs = QUEUES.lock().unwrap();
            for &q in qs.iter() {
                let (o, p) = take_ready_stamps(pre_queue(q as *mut c_void));
                outs.extend(o);
                ready_pages.extend(p);
            }
        }
        for (done, s) in ready_pages {
            let mut p = std::ptr::null_mut();
            let n = s.outs.len();
            if unsafe { s.back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: n * 8 }), Some(&mut p)) }.is_ok() {
                for (i, &at) in s.outs.iter().enumerate().filter(|x| *x.1 != 0) {
                    unsafe { std::ptr::write_unaligned(at as *mut u64, std::ptr::read((p as *const u64).add(i))) };
                }
                unsafe { s.back.Unmap(0, Some(&D3D12_RANGE::default())) };
                STAMPS_DELIVERED.add(n as u64);
            }
            static ND: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            for &(at, value) in &s.values {
                if first(&ND, 600) {
                    host::log!("gfx: value {value} written to {at:#x} (its submission is done: the queue's fence is at {done})");
                }
                unsafe { std::ptr::write_unaligned(at as *mut u64, value) };
            }
            s.put();
        }
        outs
    };
    copy_out(outs);
}


static IN_PLACE_TEXTURES: host::Counter = host::Counter::new("gfx: slot-133 textures over in-place game memory given a card texture as home");
static STREAMED: host::Counter = host::Counter::new("gfx: slot-133 textures that are stream's (its home at the address)");
static STREAMED_BARRIERS: host::Counter = host::Counter::new("gfx: barriers dropped on streamed textures (they stay common)");

// --- Buffer views (agreed with lane D) ----------------------------------------------------------
// The console's programs read every buffer through its descriptor at byte offsets, as they read
// constants, so every buffer view is a raw view over its bytes, its start aligned down to 16 with
// the 0, 4, 8 or 12 bytes in the remainder table; the view's stride, count and format go to the
// facts table, from which converted shaders index and convert themselves.

static RAW_VIEWS: host::Counter = host::Counter::new("gfx: buffer views made raw over their bytes (with remainder and facts)");

/// A null view needs a format (a typeless one is refused): the view's own, else R8G8B8A8.
fn pc_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    if f.0 == 0 { windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM } else { f }
}

/// (lane I2) A title buffer view's format for its PC view: the title's own, except a structured
/// view of 4-byte elements (format unknown, stride 4). The console reads such an element whole
/// with `buffer_load_format_x` (a structured descriptor's element is a 32-bit word), so its PC
/// view is typed R32_UINT, never `pc_format`'s R8G8B8A8_UNORM stand-in (run 11/13: a counter's
/// 0xFF byte read as 1.0 = 0x3F800000, times the probes' 16 x 16 / 32, gave [0xFC000000, 1, 1]).
/// `VICTORY_WORD_VIEWS_UNORM=1`: the old stand-in, for a bisect.
fn buffer_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, stride: u32) -> windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    static OLD: OnceLock<bool> = OnceLock::new();
    if f.0 == 0 && stride == 4 && !*OLD.get_or_init(|| std::env::var("VICTORY_WORD_VIEWS_UNORM").as_deref() == Ok("1")) {
        WORD_VIEWS.hit();
        return windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
    }
    pc_format(f)
}
static WORD_VIEWS: host::Counter = host::Counter::new("gfx: title structured buffer views of 4-byte elements made typed R32_UINT (a typed read takes the word whole, as the console's)");

/// A buffer view's element bytes (raw 4, structured its stride, typed its format's).
static TWIN_TYPED: host::Counter = host::Counter::new("gfx: port-5 buffer views in typed or structured form (their raw twin is the same view)");
static ENGINE_RAW_VIEWS: host::Counter = host::Counter::new("gfx: engine-run buffer views made raw (their start off their element's line in the real buffer: the program reads them wrong)");

/// The first element of the title's buffer view at byte `off` of a real buffer with `left` bytes
/// from there, when its start lies on its element's line (a raw view's on 16 bytes) and its
/// elements fit.
/// A title buffer view's format and stride in a form Direct3D 12 takes: the console's views carry
/// both (its buffer descriptor has a format and a stride); the PC's are typed (stride 0) or
/// structured (format unknown). Both, with the stride the format's size: typed (the same
/// addressing); a stride of another size: structured.
#[inline]
fn title_buffer_form_pure(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, stride: u32) -> (windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, u32) {
    if stride == 0 || f == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
        return (f, stride);
    }
    if format_bytes(f.0 as u32) == Some(stride as u64) { (f, 0) } else { (windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN, stride) }
}

fn title_buffer_form(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, stride: u32) -> (windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, u32) {
    if stride != 0 && f != windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
        BOTH_FORM.hit();
    }
    title_buffer_form_pure(f, stride)
}
static BOTH_FORM: host::Counter = host::Counter::new("gfx: engine-run buffer views with both a format and a stride (typed where the stride is the format's size, else structured)");

static STRUCTURED_RAW: host::Counter = host::Counter::new("gfx: engine-run structured buffer views made raw in their own host slot (every reader reads them as bytes: no twin slot)");

/// (lane I2) A title structured buffer view (engine runs): its own host view is the raw view of
/// its bytes, which is also its twin (no extra host slot). Nothing reads a structured view in
/// structured form: xlate lowers every untyped access (loads, stores, atomics) of a buffer with
/// a stride to raw bytes through the slot's twin (emit/lower.rs `buffer`); typed accesses
/// (`buffer_*_format_*`, `bufferLoad`/`bufferStore`) read the slot's own view and are of typed
/// views. `VICTORY_STRUCTURED_TWINS=1` keeps the old form (the title's structured view in the
/// slot, a raw twin beside it).
/// The title's (format, stride, raw flag): structured where [`title_buffer_form`] makes it so (a
/// stride that is not the format's size; typed where they agree).
fn structured_on_host_raw(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, stride: u32, raw: bool) -> bool {
    static OLD: OnceLock<bool> = OnceLock::new();
    let structured = !raw && stride != 0 && (f == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN || format_bytes(f.0 as u32) != Some(stride as u64));
    let on = structured && !*OLD.get_or_init(|| std::env::var("VICTORY_STRUCTURED_TWINS").as_deref() == Ok("1"));
    if on {
        STRUCTURED_RAW.hit();
    }
    on
}

static TYPED_CLAMPED: host::Counter = host::Counter::new("gfx: engine-run buffer views clamped to their home's end (kept in the title's form instead of downgraded to raw)");
static BYTE_OFFSET_VIEWS: host::Counter = host::Counter::new("gfx: engine-run unaligned buffer views created via D3D12_*_DIMENSION_BUFFER_BYTE_OFFSET (no heap-phase alias)");
static PHASE_ALIGNED: host::Counter = host::Counter::new("gfx: engine-run buffer views kept in the title's form via 64 KiB heap-phase alias (e.g. R32G32B32_FLOAT)");

fn note_engine_raw_view(kind: &str, off: u64, left: u64, elem: u64, n: u32, format: i32, stride: u32) {
    if ENGINE_RAW_VIEWS.hit() <= 16 {
        host::log!("gfx: engine-run {kind} view forced raw: off {off:#x} left {left:#x} elem {elem} n {n} format {format} stride {stride}");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TitleBufferKind {
    Standard { first: u64 },
    ByteOffset,
}

struct ResolvedTitleBuffer {
    _held: Option<ID3D12Resource>,
    real: *mut c_void,
    off: u64,
    left: u64,
    clamped_n: u32,
    kind: TitleBufferKind,
}

/// Resolve an engine-run buffer view on `real` (or a phase-aligned heap alias when required).
///
/// 1. When `off` lies on `elem`'s line (`title_first`), emits a standard element-indexed view.
/// 2. Otherwise, when `!raw && elem > 1 && off % elem != 0`, prefers Direct3D 12 Agility 1.621.0
///    `D3D12_*_DIMENSION_BUFFER_BYTE_OFFSET` directly on `real` when supported and byte-aligned.
/// 3. Falls back to a 64 KiB-shifted placed alias of the opened heap (`mem::aligned_home`,
///    `PHASE_ALIGNED`) when byte-offset views are disabled, unsupported, or unaligned.
fn resolve_title_buffer(
    va: u64,
    real: *mut c_void,
    off: u64,
    left: u64,
    elem: u64,
    n: u32,
    raw: bool,
    bf: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    raw_stride: u32,
    uav: bool,
) -> Option<ResolvedTitleBuffer> {
    let (pc_f, pc_stride) = title_buffer_form_pure(bf, raw_stride);
    // D3D12 never supports 96-bit R32G32B32_* (5..=8) as a Typed UAV (debug layer error 342);
    // keep them on the raw path rather than emitting a broken typed UAV.
    if !raw && uav && pc_stride == 0 && matches!(pc_f.0, 5..=8) {
        return None;
    }
    if let Some((first, clamped_n)) = title_first(off, left, elem, n, raw) {
        return Some(ResolvedTitleBuffer {
            _held: None,
            real,
            off,
            left,
            clamped_n,
            kind: TitleBufferKind::Standard { first },
        });
    }
    if !raw && elem > 1 && off % elem != 0 {
        if card::byte_offset_views_on() && card::byte_offset_view_aligned(pc_f, pc_stride, elem, off) {
            let fit = (left / elem).min(u32::MAX as u64) as u32;
            let clamped_n = n.min(fit);
            if n == 0 || clamped_n > 0 {
                if clamped_n < n {
                    TYPED_CLAMPED.hit();
                }
                BYTE_OFFSET_VIEWS.hit();
                return Some(ResolvedTitleBuffer {
                    _held: None,
                    real,
                    off,
                    left,
                    clamped_n,
                    kind: TitleBufferKind::ByteOffset,
                });
            }
        }
        if let Some(ah) = mem::aligned_home(va, elem) {
            if let Some((first, clamped_n)) = title_first(ah.offset, ah.contiguous, elem, n, false) {
                PHASE_ALIGNED.hit();
                let raw_ptr = ah.resource.as_raw();
                return Some(ResolvedTitleBuffer {
                    _held: Some(ah.resource),
                    real: raw_ptr,
                    off: ah.offset,
                    left: ah.contiguous,
                    clamped_n,
                    kind: TitleBufferKind::Standard { first },
                });
            }
        }
    }
    None
}

fn title_first(off: u64, left: u64, elem: u64, n: u32, raw: bool) -> Option<(u64, u32)> {
    if !raw && !cfg!(test) && engine::port_cbv() {
        // ponytail: port 5 maps a slot's raw twin to its own view; a typed or structured buffer
        // view read as raw bytes through its twin needs a raw view of its own (a host slot per
        // such game slot): counted until a run shows how many.
        TWIN_TYPED.hit();
    }
    let elem = elem.max(1);
    let line = if raw { 16 } else { elem };
    if off % line != 0 {
        return None;
    }
    let fit = (left / elem).min(u32::MAX as u64) as u32;
    let clamped = n.min(fit);
    if n > 0 && clamped == 0 {
        return None;
    }
    if clamped < n {
        TYPED_CLAMPED.hit();
    }
    Some((off / elem, clamped))
}

fn srv_elem(v: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    let b = unsafe { v.Anonymous.Buffer };
    if b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { buffer_elem(v.Format.0 as u32) }
}
fn uav_elem(v: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> u64 {
    let b = unsafe { v.Anonymous.Buffer };
    if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 { 4 } else if b.StructureByteStride != 0 { b.StructureByteStride as u64 } else { buffer_elem(v.Format.0 as u32) }
}

/// The raw view over `bytes` from byte `off` of a real buffer with `left` bytes from there: its
/// first 4-byte element, element count and remainder. A view past `left` is a named stop.
/// `at`: the view's game address (named in the cut's line).
fn raw_span(off: u64, left: u64, bytes: u64, at: u64) -> (u64, u32, u32) {
    // X-506..508 watch: views over the whole graphics heap (X-416), counted; the first logged.
    if bytes >= 1 << 28 && HEAP_WIDE_VIEWS.hit() <= 2 {
        host::log!("gfx: a heap-wide buffer view: {} MiB at byte {off:#x} of its home", bytes >> 20);
    }
    let rem = off % 16;
    if rem % 4 != 0 {
        host::log!("gfx: a buffer view at byte {off:#x} of its buffer");
        host::stop!("gfx: a buffer view off the 4-byte line (no raw view reaches it; made from the line below)", ());
    }
    // exe: X-416. The game addresses its whole graphics-heap buffer by view offset (81 sites) and
    // hands those offsets to shaders: a view cut short would be wrong on every draw.
    let bytes = if bytes > left {
        // C21: the address and what mem knows of it, so a run names the region the homes end in.
        host::log!("gfx: a buffer view of {bytes} bytes at {at:#x} over a home that holds {left} (byte {off:#x} of it); {}", mem::describe(at as usize));
        host::stop!("gfx: a buffer view across homes (its buffer must be one real resource: X-416; cut to its home)", left)
    } else {
        bytes
    };
    RAW_VIEWS.hit();
    ((off - rem) / 4, (rem + bytes).div_ceil(4).max(1) as u32, rem as u32)
}
static TWINS_OFF_LINE: host::Counter = host::Counter::new("gfx: buffer views that are not raw starting off the 4-byte line (no raw twin: a raw read there reads the title's form)");

/// Intern a raw twin directly (returning its `twin_id` or `0` if none), avoiding both COM
/// AddRef/Release on dedup hits and redundant `GetDesc()` calls when `left` already proves the
/// buffer holds `n` 4-byte elements from `first`.
#[inline]
fn raw_twin_intern(real: *mut c_void, off: u64, left: u64, bytes: u64, raw: bool, uav: bool) -> u32 {
    if raw || !engine::raw_twins() {
        return 0;
    }
    let rem = off % 16;
    if rem % 4 != 0 {
        TWINS_OFF_LINE.hit();
        return 0;
    }
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&real) }) else { return 0 };
    let first = (off - rem) / 4;
    let mut n = rem.saturating_add(bytes).div_ceil(4).max(1) as u32;
    // Fast path: caller already verified `real` is a buffer with at least `left` bytes from `off`
    // (`(rem + left) / 4` whole 4-byte elements starting at `first`), skipping `r.GetDesc()`.
    // `left == u64::MAX` is `part_at`'s "unknown width" sentinel for unsplit resources.
    let known_have = if left == u64::MAX { 0 } else { rem.saturating_add(left) / 4 };
    if (n as u64) > known_have {
        let rd = unsafe { r.GetDesc() };
        if rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            return 0;
        }
        let have = (rd.Width / 4).saturating_sub(first);
        if n as u64 > have {
            n = have as u32;
        }
    }
    views::flat::intern_twin_borrowed(&r, first, n, rem as u32, uav)
}

/// Engine runs, a buffer view in the title's form at game handle `game`: unless it is raw, its raw
/// twin (views.rs) covers the same `bytes` from byte `off` of `real`, from the 16-byte line below
/// with the remainder a raw read adds (the console's descriptor is an address, a stride, a count
/// and a format: the instruction decides whether it is read raw, indexed or typed).
fn raw_twin_with_left(game: usize, real: *mut c_void, off: u64, left: u64, bytes: u64, raw: bool, uav: bool) {
    if raw || !engine::raw_twins() {
        return;
    }
    let rem = off % 16;
    if rem % 4 != 0 {
        TWINS_OFF_LINE.hit();
        return;
    }
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&real) }) else { return };
    let first = (off - rem) / 4;
    let mut n = rem.saturating_add(bytes).div_ceil(4).max(1) as u32;
    let known_have = if left == u64::MAX { 0 } else { rem.saturating_add(left) / 4 };
    if (n as u64) > known_have {
        let rd = unsafe { r.GetDesc() };
        if rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            return;
        }
        let have = (rd.Width / 4).saturating_sub(first);
        if n as u64 > have {
            n = have as u32;
        }
    }
    views::set_twin_borrowed(game, &r, first, n, rem as u32, uav);
}

fn raw_twin(game: usize, real: *mut c_void, off: u64, bytes: u64, raw: bool, uav: bool) {
    raw_twin_with_left(game, real, off, 0, bytes, raw, uav);
}

/// The null view in a game view's shape. A buffer view is the null raw one: the game's buffer
/// descriptions carry a format and a stride together, which the PC refuses on any view (errors
/// 28 and 342, and the card then removes the device).
fn null_srv(v: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    if v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER { raw_srv(0, 0) } else { D3D12_SHADER_RESOURCE_VIEW_DESC { Format: pc_format(v.Format), ..*v } }
}
fn null_uav(v: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    if v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER { raw_uav(0, 0) } else { D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: pc_format(v.Format), ..*v } }
}
pub(crate) fn raw_srv(first: u64, n: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW } },
    }
}
pub(crate) fn raw_uav(first: u64, n: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: n, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW } },
    }
}
pub(crate) static OFF16_IN_HEAPS: host::Counter = host::Counter::new("gfx: buffer views off the 16-byte line in a CPU-only heap (the remainder kept by handle; a copy into the view table carries it)");

/// A buffer view's remainder at its game handle. In a CPU-only heap (no shader reads there) it
/// is kept by handle and carried by the copies into the view table.
fn set_view_remainder(game: usize, rem: u32) {
    if rem != 0 && in_heaps(game).is_some() {
        OFF16_IN_HEAPS.hit();
    }
    views::set_remainder(game, rem);
}

static TWIN_LINES: AtomicU32 = AtomicU32::new(0);
/// Card textures gfx made as their address's home (slot 133), told apart from stream's.
static GFX_HOMES: std::sync::RwLock<Option<std::collections::HashSet<usize>>> = std::sync::RwLock::new(None);
fn gfx_home(real: *mut c_void) -> bool {
    GFX_HOMES.read().unwrap().as_ref().is_some_and(|s| s.contains(&(real as usize)))
}

/// M3 (`VICTORY_AREA_SHARED=1`): placed targets on the shared placeholder-area heap:
/// `real -> (heap_raw, first_64k_page, end_64k_page)`, plus per-heap dense 64 KiB page-owner
/// arrays and an `active` set so repeated barriers on the same target hit O(1) without hashing
/// hundreds of pages per barrier.
struct SharedAreaOwners {
    heaps: std::collections::HashMap<usize, Vec<usize>>,
    active: std::collections::HashSet<usize>,
}
const SHARED_FILTER_LEN: usize = 1024;
static SHARED_AREA_LIVE: AtomicUsize = AtomicUsize::new(0);
static SHARED_AREA_FILTER: [AtomicU32; SHARED_FILTER_LEN] = [const { AtomicU32::new(0) }; SHARED_FILTER_LEN];
static SHARED_AREA_SPANS: std::sync::RwLock<Option<std::collections::HashMap<usize, (usize, u32, u32)>>> = std::sync::RwLock::new(None);
static SHARED_AREA_OWNERS: Mutex<Option<SharedAreaOwners>> = Mutex::new(None);
static SHARED_AREA_ALIASING: host::Counter = host::Counter::new("gfx: legacy aliasing barriers passed through on shared-heap placeholder-area targets (VICTORY_AREA_SHARED=1)");
static SHARED_AREA_REACQUIRED: host::Counter = host::Counter::new("gfx: shared-heap placeholder-area targets invalidated by an overlapping target's barrier (next UNDEFINED activation gets DISCARD)");

#[inline]
fn shared_filter_slot(real: usize) -> usize {
    (real.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize & (SHARED_FILTER_LEN - 1)
}

pub(crate) fn shared_area_add(real: usize, heap_raw: usize, offset: u64, bytes: u64) {
    let lo = (offset >> 16) as u32;
    let hi = offset.saturating_add(bytes).div_ceil(1 << 16) as u32;
    let mut g = SHARED_AREA_SPANS.write().unwrap();
    let m = g.get_or_insert_with(Default::default);
    let fresh = m.insert(real, (heap_raw, lo, hi)).is_none();
    if fresh {
        SHARED_AREA_FILTER[shared_filter_slot(real)].fetch_add(1, Release);
        SHARED_AREA_LIVE.store(m.len(), Release);
    }
    drop(g);
    if let Some(st) = SHARED_AREA_OWNERS.lock().unwrap().as_mut() {
        st.active.remove(&real);
    }
}

pub(crate) fn shared_area_remove(real: usize) {
    let removed = {
        let mut g = SHARED_AREA_SPANS.write().unwrap();
        if let Some(m) = g.as_mut() {
            let r = m.remove(&real);
            if r.is_some() {
                SHARED_AREA_FILTER[shared_filter_slot(real)].fetch_sub(1, Release);
                SHARED_AREA_LIVE.store(m.len(), Release);
            }
            r
        } else {
            None
        }
    };
    if let Some((heap_raw, lo, hi)) = removed {
        if let Some(st) = SHARED_AREA_OWNERS.lock().unwrap().as_mut() {
            st.active.remove(&real);
            if let Some(pages) = st.heaps.get_mut(&heap_raw) {
                let lo_u = (lo as usize).min(pages.len());
                let hi_u = (hi as usize).min(pages.len());
                for slot in &mut pages[lo_u..hi_u] {
                    if *slot == real {
                        *slot = 0;
                    }
                }
            }
        }
    }
}

fn shared_area_home(real: usize) -> bool {
    if SHARED_AREA_LIVE.load(Relaxed) == 0 || SHARED_AREA_FILTER[shared_filter_slot(real)].load(Acquire) == 0 {
        return false;
    }
    SHARED_AREA_SPANS.read().unwrap().as_ref().is_some_and(|m| m.contains_key(&real))
}

pub(crate) fn shared_area_overlaps(a: usize, b: usize) -> bool {
    if a == b {
        return true;
    }
    if SHARED_AREA_LIVE.load(Relaxed) == 0
        || SHARED_AREA_FILTER[shared_filter_slot(a)].load(Acquire) == 0
        || SHARED_AREA_FILTER[shared_filter_slot(b)].load(Acquire) == 0
    {
        return false;
    }
    let g = SHARED_AREA_SPANS.read().unwrap();
    let Some(m) = g.as_ref() else { return false };
    let (Some(&(ha, la, ha_end)), Some(&(hb, lb, hb_end))) = (m.get(&a), m.get(&b)) else {
        return false;
    };
    ha == hb && la < hb_end && lb < ha_end
}

pub(crate) fn note_shared_area_barrier(real: usize) {
    if SHARED_AREA_LIVE.load(Relaxed) == 0 || SHARED_AREA_FILTER[shared_filter_slot(real)].load(Acquire) == 0 {
        return;
    }
    let Some((heap_raw, lo, hi)) = SHARED_AREA_SPANS.read().unwrap().as_ref().and_then(|m| m.get(&real).copied()) else {
        return;
    };
    let mut evicted: Vec<usize> = Vec::new();
    {
        let mut g = SHARED_AREA_OWNERS.lock().unwrap();
        let st = g.get_or_insert_with(|| SharedAreaOwners { heaps: Default::default(), active: Default::default() });
        if st.active.contains(&real) {
            return;
        }
        let pages = st.heaps.entry(heap_raw).or_default();
        let (lo_u, hi_u) = (lo as usize, hi as usize);
        if pages.len() < hi_u {
            pages.resize(hi_u, 0);
        }
        for slot in &mut pages[lo_u..hi_u] {
            let old = *slot;
            if old != real {
                if old != 0 {
                    st.active.remove(&old);
                    if !evicted.contains(&old) {
                        evicted.push(old);
                    }
                }
                *slot = real;
            }
        }
        st.active.insert(real);
    }
    for old in evicted {
        SHARED_AREA_REACQUIRED.hit();
        layouts::uninitialise(old);
    }
}

/// Cached `ID3D12GraphicsCommandList7` raw pointer for `this` (game list), refreshed when
/// `real_of(this)` changes.
fn list7_raw_of(this: *mut c_void, real_this: *mut c_void) -> Option<*mut c_void> {
    let lp = pre_list(this);
    if lp.list7_for.load(Acquire) == real_this as usize {
        let p = lp.list7_raw.load(Relaxed);
        (!p.is_null()).then_some(p)
    } else {
        match unsafe { typed::<List>(this) }.cast::<ID3D12GraphicsCommandList7>() {
            Ok(l7) => {
                let raw = l7.as_raw();
                *lp.list7_keep.lock().unwrap() = Some(l7);
                lp.list7_raw.store(raw, Relaxed);
                lp.list7_for.store(real_this as usize, Release);
                Some(raw)
            }
            Err(_) => None,
        }
    }
}

fn emit_inline_alias_reinit(l: &ID3D12GraphicsCommandList7, real: usize, is_depth: bool, follow_layout: Option<u32>) {
    depth_alias::emit_global_flush(l);
    let raw = real as *mut c_void;
    let whole = D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() };
    let (s1_layout, s1_acc, s1_flags) = if is_depth {
        (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_TEXTURE_BARRIER_FLAG_DISCARD)
    } else {
        (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_TEXTURE_BARRIER_FLAG_NONE)
    };
    let mut b1 = D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
        AccessAfter: s1_acc,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
        LayoutAfter: s1_layout,
        pResource: std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()),
        Subresources: whole,
        Flags: s1_flags,
    };
    unsafe {
        l.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &b1 },
        }]);
        std::mem::ManuallyDrop::drop(&mut b1.pResource);
    }
    if let Some(after) = follow_layout.filter(|&a| a != u32::MAX && a != s1_layout.0 as u32) {
        let mut b2 = D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: s1_acc,
            AccessAfter: layout_access(after).unwrap_or(D3D12_BARRIER_ACCESS_COMMON),
            LayoutBefore: s1_layout,
            LayoutAfter: D3D12_BARRIER_LAYOUT(after as i32),
            pResource: std::mem::ManuallyDrop::new(unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()),
            Subresources: whole,
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        unsafe {
            l.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &b2 },
            }]);
            std::mem::ManuallyDrop::drop(&mut b2.pResource);
        }
    }
}

/// Record a non-barrier command (`ClearDepthStencilView`, `OMSetRenderTargets`, `Copy*`,
/// `ResolveSubresource`, legacy `ALIASING`/`UAV`) touching an aliased depth parent or twin on
/// `this`. If an overlapping sibling already ran earlier in `this`, emits an inline
/// `UNDEFINED (+ DISCARD)` re-initialisation immediately before the command.
pub(crate) fn note_list_alias_command(this: *mut c_void, real: usize, expected_layout: u32) {
    if !depth_alias::any_live() || real == 0 {
        return;
    }
    let real_this = real_of(this);
    let Some((span, intra)) = depth_alias::record_touch(real_this as usize, real, expected_layout, false) else {
        return;
    };
    if !intra {
        return;
    }
    let Some(l7_raw) = list7_raw_of(this, real_this) else { return };
    let Some(l) = (unsafe { ID3D12GraphicsCommandList7::from_raw_borrowed(&l7_raw) }) else { return };
    if span.is_depth {
        if unsafe { l.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            depth_alias::COMPUTE_INTRA_SKIP.hit();
            return;
        }
        let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
        let follow = if expected_layout == u32::MAX || expected_layout == dsw { None } else { Some(expected_layout) };
        emit_inline_alias_reinit(l, real, true, follow);
        layouts::note_intra_reinit(real_this, real as *mut c_void, follow.unwrap_or(dsw));
    } else {
        let ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
        let follow = if expected_layout == u32::MAX || expected_layout == ua { None } else { Some(expected_layout) };
        emit_inline_alias_reinit(l, real, false, follow);
        layouts::note_intra_reinit(real_this, real as *mut c_void, follow.unwrap_or(ua));
    }
}
static MADE_AT: host::Counter = host::Counter::new("gfx: resources made at a game address (slot 133)");
static TIGHT_ALIGNED_COMMITTED: host::Counter = host::Counter::new("gfx: committed resources created with D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT");
static TIGHT_ALIGNED_PLACED: host::Counter = host::Counter::new("gfx: placed resources on shared placeholder heaps created with D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT");

/// Create a committed DEFAULT resource via `CreateCommittedResource3`, applying
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (`0x400`) when eligible. Falls back cleanly to `d`
/// if D3D12 returns `E_INVALIDARG` for a tightly-aligned combination.
unsafe fn create_committed3_maybe_tight(
    dev: &ID3D12Device10,
    p: &D3D12_HEAP_PROPERTIES,
    d: &D3D12_RESOURCE_DESC1,
    init_layout: D3D12_BARRIER_LAYOUT,
    clear: *const D3D12_CLEAR_VALUE,
    cast: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    real: &mut *mut c_void,
) -> HRESULT {
    if card::tight_alignment_eligible(d) {
        let d_tight = D3D12_RESOURCE_DESC1 {
            Flags: D3D12_RESOURCE_FLAGS(d.Flags.0 | card::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0),
            ..*d
        };
        let hr = unsafe {
            (Interface::vtable(dev).CreateCommittedResource3)(
                dev.as_raw(),
                p,
                D3D12_HEAP_FLAG_NONE,
                &d_tight,
                init_layout,
                clear,
                std::ptr::null_mut(),
                cast.len() as u32,
                cast_ptr(cast),
                &ID3D12Resource::IID,
                real,
            )
        };
        if hr.is_ok() {
            TIGHT_ALIGNED_COMMITTED.hit();
            return hr;
        }
        if hr != E_INVALIDARG {
            return hr;
        }
        *real = std::ptr::null_mut();
    }
    unsafe {
        (Interface::vtable(dev).CreateCommittedResource3)(
            dev.as_raw(),
            p,
            D3D12_HEAP_FLAG_NONE,
            d,
            init_layout,
            clear,
            std::ptr::null_mut(),
            cast.len() as u32,
            cast_ptr(cast),
            &ID3D12Resource::IID,
            real,
        )
    }
}

/// Whether stream's texture `t` at an address is the game's resource `d` made there: the same
/// shape (or castable canonical format class for non-depth reserved shells), and every target,
/// depth or unordered flag `d` asks for (stream makes its textures with none). Run 21: a render
/// target took a streamed texture of its shape, its view was made null, and a clear on it removed
/// the run.
pub(crate) fn adopts(t: &D3D12_RESOURCE_DESC, d: &D3D12_RESOURCE_DESC1) -> bool {
    let kinds = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
    let depth = (t.Flags.0 | d.Flags.0) & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
    let format_ok = t.Format == d.Format
        || (!depth
            && canonical_cast_format(t.Format) == canonical_cast_format(d.Format)
            && castable_formats(t.Format, false).contains(&d.Format));
    t.Dimension == d.Dimension
        && (t.Width, t.Height, t.DepthOrArraySize) == (d.Width, d.Height, d.DepthOrArraySize)
        && format_ok
        && d.Flags.0 & kinds & !t.Flags.0 == 0
}

// exe: X-210, X-212, X-214, X-216, X-217
/// Slot 133: (GPU address, description 1, layout, clear, riid, out): a resource at a game address.
/// Its home comes from `mem` by its flags (plan section 5): a target or shader-written resource is
/// made on the card and registered as the address's home; anything else is placed in the upload
/// heap mem moved the range onto; an address outside the placeholder area keeps the home it has.
unsafe extern "system" fn dev_create_at(this: *mut c_void, va: u64, desc: *const D3D12_RESOURCE_DESC1, layout: D3D12_BARRIER_LAYOUT, clear: *const D3D12_CLEAR_VALUE, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(39, "dev_create_at");
    note(Kind::Resource, riid);
    MADE_AT.hit();
    let d = pc_desc1(unsafe { &*desc });
    let clear_pc = pc_clear(clear, &d);
    let clear = clear_pc.as_ref().map_or(std::ptr::null(), |c| c as *const D3D12_CLEAR_VALUE);
    let layout = D3D12_BARRIER_LAYOUT(console_layout(layout.0 as u32) as i32);
    let dev: ID3D12Device10 = match unsafe { typed::<ID3D12Device>(this) }.cast() {
        Ok(d) => d,
        Err(e) => return failed!(e.code()),
    };
    let len = game_len(&dev.cast().unwrap(), unsafe { &*desc }, &d);
    if let Some(&(lo, hi, f)) = GPU_USE.get() {
        if (lo..hi).contains(&va) {
            // The game's own description (console layout and flags: stream places the levels by them).
            f(if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { GpuUse::Buffer { va, len: d.Width } } else { GpuUse::Texture { va, desc: unsafe { *desc }, min_mip: 0 } });
        }
    }
    let mut real = std::ptr::null_mut();
    let mut parts = None;
    let mut own_home = 0u64;
    let cast = casts(&d);
    // A streamed texture: `stream` made it at the use above and registered it as the address's home.
    // Use `registered_home` (never opens PC memory or counts a slow bind) and skip buffers entirely.
    let streamed = if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        match mem::registered_home(va) {
            // The texture already at the address is this one only if it has this one's shape: the
            // game makes several depth textures of different sizes at one address (128x128x6,
            // 512x512x1, 256x256x3 in gate4u), and taking the first for all of them put a view of six
            // slices on a twin of three (error 345, then the device was removed).
            // Only stream's own: a texture gfx made there for an earlier creation is the game's old
            // texture (its barriers are the game's, its twin its own), not a streamed one.
            Some(h) if h.offset == 0 && !gfx_home(h.resource.as_raw()) && adopts(&unsafe { h.resource.GetDesc() }, &d) => Some(h.resource),
            Some(h) if h.offset == 0 && unsafe { h.resource.GetDesc() }.Dimension == d.Dimension => {
                OTHER_SHAPE.hit();
                None
            }
            _ => None,
        }
    } else {
        None
    };
    let mut is_streamed = streamed.is_some();
    // A texture the card never writes (no target or unordered flag) gets its bytes from the
    // processor through stream's copy queue (written and mapped textures) or from copies: it
    // stays in the common layout, and the game's barriers on it are dropped, as for streamed ones.
    let cpu_fed = d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && d.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0;
    let layout = if cpu_fed { D3D12_BARRIER_LAYOUT_COMMON } else { layout };
    // A depth texture the console also lets shaders write: either native D3D12 depth/stencil UAV
    // (WS3 Track 3A, opt-in via VICTORY_NATIVE_DEPTH_UAV=1 when hardware supports it — no colour
    // twin), or a colour twin the shaders write (twin.rs, Track 3B). When `VICTORY_DEPTH_ALIAS=1`,
    // eligible twinned depth parents and their single-plane colour twins are placed together on
    // paired tier-2 aliasing heaps; otherwise the twin is made as a committed resource below.
    let orig_flags = unsafe { (*desc).Flags.0 };
    let native_depth_uav = twin::native_depth_uav_supports(orig_flags, &d)
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    let twin_wanted = !native_depth_uav && twin::wanted(orig_flags, &d);
    let mut twin: Option<twin::Twin> = None;
    let orig_layout = layout;
    // Without native depth/stencil UAVs, a depth texture cannot start in the unordered or target
    // layouts on a PC (error 524; the game traps on the failure): with a twin it rests in the
    // common one (the twin is live), else depth-write. With native depth/stencil UAVs, unordered
    // access layouts pass directly through while RENDER_TARGET is still remapped.
    let layout = if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 && twin::is_twin_layout(layout.0 as u32) {
        if native_depth_uav && layout != D3D12_BARRIER_LAYOUT_RENDER_TARGET {
            layout
        } else if twin_wanted {
            D3D12_BARRIER_LAYOUT_COMMON
        } else {
            DEPTH_WRITTEN.hit();
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE
        }
    } else {
        layout
    };
    is_streamed |= cpu_fed;
    let init_layout = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { D3D12_BARRIER_LAYOUT_UNDEFINED } else { layout };
    let home_len = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { d.Width } else { len };
    let mut o3b_arm_alloc: Option<u64> = None;
    // A resource at an address gfx cannot place where the game asked: a card resource of its
    // own as the address's home (counted by the caller's go-on).
    let own = |real: &mut *mut c_void| -> HRESULT {
        let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let hr = unsafe { create_committed3_maybe_tight(&dev, &p, &d, init_layout, clear, &cast, real) };
        if hr.is_ok() {
            card_owned("the game's resources", *real);
            mem::set_home(va as usize, home_len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&*real) }.unwrap(), 0);
            GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(*real as usize);
        }
        hr
    };
    let by_stream = streamed.is_some();
    let hr = match streamed {
        Some(t) => {
            STREAMED.hit();
            real = t.into_raw();
            if twin_wanted {
                twin = twin::make(&dev, &d);
            }
            S_OK
        }
        None => match if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { mem::buffer_made(va, d.Width, d.Flags) } else { mem::resource_made(va, len, d.Flags) } {
        mem::ResourceHome::Card if let Some((heap, offset, run_bytes)) = mem::area_shared_home(va) => {
            if twin_wanted {
                twin = twin::make(&dev, &d);
            }
            if d.SampleDesc.Count > 1 {
                mem::area_shared_fallback(va, mem::AreaFallback::Multisampled);
                own(&mut real)
            } else {
                let dev_base: ID3D12Device = dev.clone().cast().unwrap();
                let heap_bytes = unsafe { heap.GetDesc() }.SizeInBytes;
                let fits_in_run = |alloc: D3D12_RESOURCE_ALLOCATION_INFO| -> bool {
                    alloc.SizeInBytes != u64::MAX
                        && alloc.SizeInBytes <= run_bytes
                        && offset.saturating_add(alloc.SizeInBytes) <= heap_bytes
                        && alloc.Alignment != 0
                        && offset % alloc.Alignment == 0
                };
                let place_one = |desc_to_place: &D3D12_RESOURCE_DESC1, out_real: &mut *mut c_void| -> HRESULT {
                    unsafe {
                        (Interface::vtable(&dev).CreatePlacedResource2)(
                            dev.as_raw(),
                            heap.as_raw(),
                            offset,
                            desc_to_place,
                            init_layout,
                            clear,
                            cast.len() as u32,
                            cast_ptr(&cast),
                            &ID3D12Resource::IID,
                            out_real,
                        )
                    }
                };
                let mut placed: Option<(D3D12_RESOURCE_ALLOCATION_INFO, bool)> = None;
                if card::tight_alignment_eligible(&d) {
                    let d_tight = D3D12_RESOURCE_DESC1 {
                        Flags: D3D12_RESOURCE_FLAGS(d.Flags.0 | card::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT.0),
                        ..d
                    };
                    let alloc_tight = allocation_of(&dev_base, &[d_tight]);
                    if fits_in_run(alloc_tight) {
                        let hr_tight = place_one(&d_tight, &mut real);
                        if hr_tight.is_ok() {
                            placed = Some((alloc_tight, true));
                        } else {
                            real = std::ptr::null_mut();
                        }
                    }
                }
                if placed.is_none() {
                    let alloc = allocation_of(&dev_base, &[d]);
                    if fits_in_run(alloc) {
                        let hr_std = place_one(&d, &mut real);
                        if hr_std.is_ok() {
                            placed = Some((alloc, false));
                        } else {
                            real = std::ptr::null_mut();
                        }
                    }
                }
                if let Some((used_alloc, tight)) = placed {
                    if tight {
                        TIGHT_ALIGNED_PLACED.hit();
                    }
                    if twin.is_some() {
                        mem::area_shared_twinned();
                    }
                    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
                        mem::area_shared_placed();
                    } else if mem::o3::area_card_on() {
                        o3b_arm_alloc = Some(used_alloc.SizeInBytes);
                    }
                    mem::set_home(va as usize, home_len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                    GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                    shared_area_add(real as usize, heap.as_raw() as usize, offset, used_alloc.SizeInBytes);
                    S_OK
                } else {
                    mem::area_shared_fallback(va, mem::AreaFallback::LargerOrUnaligned);
                    let hr = own(&mut real);
                    if hr.is_ok() && d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && mem::o3::area_card_on() {
                        o3b_arm_alloc = Some(len);
                    }
                    hr
                }
            }
        }
        mem::ResourceHome::Card => {
            if twin_wanted && depth_alias::wants_pair(va, &d) {
                if let Ok(Some((depth_raw, tw))) = depth_alias::try_create_pair(&dev, va, len, &d, init_layout, clear, &cast) {
                    real = depth_raw;
                    twin = Some(tw);
                    mem::set_home(va as usize, home_len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                    GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                    S_OK
                } else {
                    twin = twin::make(&dev, &d);
                    let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                    let hr = unsafe { create_committed3_maybe_tight(&dev, &p, &d, init_layout, clear, &cast, &mut real) };
                    if hr.is_ok() {
                        card_owned("the game's resources", real);
                        mem::set_home(va as usize, home_len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                        GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                    }
                    hr
                }
            } else {
                if twin_wanted {
                    twin = twin::make(&dev, &d);
                }
                let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let hr = unsafe { create_committed3_maybe_tight(&dev, &p, &d, init_layout, clear, &cast, &mut real) };
                if hr.is_ok() {
                    card_owned("the game's resources", real);
                    mem::set_home(va as usize, home_len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                    GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                        && mem::o3::area_card_on()
                        && mem::region_at(va as usize).is_some_and(|r| r.what == "write-only placeholder area")
                    {
                        o3b_arm_alloc = Some(len);
                    }
                }
                hr
            }
        }
        // A buffer in a piece mem moved onto the card: the piece's own buffer from the offset (a
        // placed buffer would need Direct3D 12's 64 KiB line, which game addresses do not keep).
        mem::ResourceHome::Upload { buffer, offset, .. } if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER => {
            real = buffer.clone().into_raw();
            parts = Some(vec![Part { offset: 0, len: d.Width, res: buffer, res_off: offset, card: false }]);
            S_OK
        }
        mem::ResourceHome::Upload { heap, offset, .. } => {
            if twin_wanted {
                twin = twin::make(&dev, &d);
            }
            if offset % D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64 != 0 {
                host::log!("gfx: texture at {va:#x} ({}x{}, format {}) at offset {offset:#x} of its piece", d.Width, d.Height, d.Format.0);
                host::stop!("gfx: a texture in a piece on the card off Direct3D 12's 64 KiB placement line (a card texture of its own)", own(&mut real))
            } else {
                unsafe { (Interface::vtable(&dev).CreatePlacedResource2)(dev.as_raw(), heap.as_raw(), offset, &d, layout, clear, cast.len() as u32, cast_ptr(&cast), &ID3D12Resource::IID, &mut real) }
            }
        }
        mem::ResourceHome::PcMemory => match (d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then(|| mem::resource_spans(va, d.Width)).flatten() {
            // A buffer over several of mem's parts (the graphics heap's, X-216): one real resource per part.
            Some(spans) => match make_parts(&dev, va, &d, layout, &spans) {
                Ok(ps) => {
                    real = ps[0].res.clone().into_raw();
                    parts = Some(ps);
                    S_OK
                }
                Err(e) => failed!(e.code()),
            },
            // A texture over game memory mem keeps in place (the write-only pool: targets the
            // game makes there): a card texture of ours as the address's home, gone at release.
            None if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && mem::home(va).is_some() => {
                IN_PLACE_TEXTURES.hit();
                if twin_wanted && depth_alias::wants_pair(va, &d) {
                    if let Ok(Some((depth_raw, tw))) = depth_alias::try_create_pair(&dev, va, len, &d, layout, clear, &cast) {
                        real = depth_raw;
                        twin = Some(tw);
                        mem::set_home(va as usize, len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                        GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                        own_home = len;
                        S_OK
                    } else {
                        twin = twin::make(&dev, &d);
                        let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let hr = unsafe { create_committed3_maybe_tight(&dev, &p, &d, layout, clear, &cast, &mut real) };
                        if hr.is_ok() {
                            card_owned("the game's textures made in place", real);
                            mem::set_home(va as usize, len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                            GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                            own_home = len;
                        }
                        hr
                    }
                } else {
                    if twin_wanted {
                        twin = twin::make(&dev, &d);
                    }
                    let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                    let hr = unsafe { create_committed3_maybe_tight(&dev, &p, &d, layout, clear, &cast, &mut real) };
                    if hr.is_ok() {
                        card_owned("the game's textures made in place", real);
                        mem::set_home(va as usize, len as usize, unsafe { ID3D12Resource::from_raw_borrowed(&real) }.unwrap(), 0);
                        GFX_HOMES.write().unwrap().get_or_insert_with(Default::default).insert(real as usize);
                        own_home = len;
                    }
                    hr
                }
            }
            None => match mem::home(va) {
            // A buffer inside one home: that home's buffer from the address's offset.
            Some(h) if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && h.is_buffer() && h.contiguous >= d.Width => {
                real = h.resource.clone().into_raw();
                parts = Some(vec![Part { offset: 0, len: d.Width, res: h.resource, res_off: h.offset, card: false }]);
                S_OK
            }
            // A buffer with a smaller resource's home at its start (one allocation on the console):
            // the home holding all of it.
            Some(_) if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && let Some(h) = mem::home_covering(va, d.Width, mem::Access::Unknown) => {
                real = h.resource.clone().into_raw();
                parts = Some(vec![Part { offset: 0, len: d.Width, res: h.resource, res_off: h.offset, card: false }]);
                S_OK
            }
            // A buffer over several homes (one ends inside it, the next begins there): one part
            // per home, as for a buffer over several of mem's parts.
            Some(_) if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && let Some(ps) = home_parts(va, d.Width) => {
                SPLIT.hit();
                real = ps[0].res.clone().into_raw();
                parts = Some(ps);
                S_OK
            }
            h => {
                if twin_wanted {
                    twin = twin::make(&dev, &d);
                }
                host::log!("gfx: resource at {va:#x}, {len} bytes, dim {} flags {:#x}: home {:?}", d.Dimension.0, d.Flags.0, h.map(|h| (h.offset, h.contiguous)));
                host::stop!("gfx: a resource at a game address with no home of its own (not in the placeholder area, not a whole home; a card resource of its own)", own(&mut real))
            }
            },
        },
        },
    };
    if hr.is_err() {
        host::log!("gfx: resource at {va:#x} failed {hr:?}: dim {} {}x{}x{} format {} flags {:#x} layout {}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Flags.0, layout.0);
        return hr;
    }
    if native_depth_uav {
        let n = twin::NATIVE_DEPTH_UAV_RESOURCES.hit();
        if n <= 32 {
            host::log!(
                "gfx: native depth/stencil UAV resource for {va:#x}: {}x{}x{} format {} ({} levels), game layout {} -> {}",
                d.Width,
                d.Height,
                d.DepthOrArraySize,
                d.Format.0,
                d.MipLevels,
                orig_layout.0,
                layout.0,
            );
        }
    }
    if let Some(t) = &twin {
        if first(&TWIN_LINES, 400) {
            host::log!(
                "gfx: a depth twin for {va:#x}: {}x{}x{} format {} ({} levels), game layout {}{}",
                d.Width,
                d.Height,
                d.DepthOrArraySize,
                d.Format.0,
                d.MipLevels,
                orig_layout.0,
                if t.aliased { " (aliased)" } else { "" }
            );
        }
    }
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && unsafe { (*desc).Flags.0 } & 0x20000 != 0 {
        RING_HINTS.lock().unwrap().push(va);
    }
    // X-506..508 watch: the game's resource over the whole graphics heap made again (a reset or
    // teardown of the heap object would make it anew).
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && d.Width >= 1 << 28 {
        let k = HEAP_WIDE.hit();
        host::log!("gfx: heap-wide buffer {k} at {va:#x}, {} MiB", d.Width >> 20);
    }
    let has_twin = twin.is_some();
    let is_depth_aliased = twin.as_ref().is_some_and(|t| t.aliased);
    if let Some(t) = twin {
        twin::add(real as usize, t);
    }
    let o = wrap(Kind::Resource, unsafe { ID3D12Resource::from_raw(real) });
    let rp = pre_resource(o as *mut c_void);
    rp.has_twin.store(has_twin, Release);
    rp.is_depth_aliased.store(is_depth_aliased, Release);
    rp.at.store(va, Relaxed);
    rp.streamed.store(is_streamed, Relaxed);
    // The layout a texture is made in is its layout until the game's first barrier: without it
    // a read-back or write-back before that barrier named COMMON for a texture made in the
    // unordered layout and its submission was refused (ERROR 1334, gate5v, at the world's door).
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !by_stream {
        rp.layout.store((layout.0 as u32).wrapping_add(1), Relaxed);
        layouts::made(real_of(o as *mut c_void), layout.0 as u32);
    }

    rp.own_home.store(own_home, Relaxed);
    rp.set_game_desc(GameDesc::of1(unsafe { &*desc }));
    if let Some(ps) = parts {
        rp.set_parts(ps);
    }
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let card_res = o3b_arm_alloc
            .is_some()
            .then(|| unsafe { ID3D12Resource::from_raw_borrowed(&real) }.cloned())
            .flatten();
        o3::track_resource(va, d.Width, o, card_res);
        if let Some(alloc_len) = o3b_arm_alloc {
            mem::o3::arm_area_card(va, d.Width, alloc_len);
        }
    } else {
        TEXTURES_AT.write().unwrap().insert(va, (o as usize, len));
    }
    unsafe { *out = o as *mut c_void };
    S_OK
}

/// The game's textures at addresses (slot 133): address -> (game object, bytes), for copies out
/// of a texture's home (slot 62).
static TEXTURES_AT: std::sync::RwLock<std::collections::BTreeMap<u64, (usize, u64)>> = std::sync::RwLock::new(std::collections::BTreeMap::new());

/// The game texture whose range holds `va`, if its real resource is `real` (the home there).
fn texture_at(va: u64, real: *mut c_void) -> Option<*mut c_void> {
    let t = TEXTURES_AT.read().unwrap();
    let (&at, &(o, len)) = t.range(..=va).next_back()?;
    (va - at < len && real_of(o as *mut c_void) == real).then_some(o as *mut c_void)
}

/// A copy out of a texture's home (slot 62): made after the card's writes before it, by
/// stream's read-back of the texture into the game's memory, then those bytes to the copy's
/// destination; before the game's next signal on the queue passes (`copy_outs_then`).
struct CopyOut {
    /// The game's texture object (a reference of ours, given back at drop).
    tex: usize,
    src: u64,
    dst: u64,
    bytes: u64,
}
unsafe impl Send for CopyOut {}

impl CopyOut {
    fn new(tex: *mut c_void, src: u64, dst: u64, bytes: u64) -> Self {
        unsafe { (*(tex as *mut Obj)).refs.fetch_add(1, AcqRel) };
        CopyOut { tex: tex as usize, src, dst, bytes }
    }
}
impl Drop for CopyOut {
    fn drop(&mut self) {
        unsafe { release(self.tex as *mut c_void) };
    }
}

static COPIES_OUT: host::Counter = host::Counter::new("gfx: memory copies out of a texture's home read back in list order (list slot 62: stream's read-back, before the game's next signal)");
static COPIES_OUT_FAILED: host::Counter = host::Counter::new("gfx: copies out of a texture's home whose read-back failed (the destination gets the game memory's old bytes)");

/// Slot 39, CreateQueryHeap: the device setup makes its timestamp heaps here.
unsafe extern "system" fn dev_create_query_heap(this: *mut c_void, desc: *const D3D12_QUERY_HEAP_DESC, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(40, "dev_create_query_heap");
    note(Kind::QueryHeap, riid);
    let mut d = unsafe { *desc };
    d.NodeMask = 0;
    d.Type = pcrange::query_heap_type(d.Type);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 16) {
        host::log!("gfx: query heap of type {} with {} queries", d.Type.0, d.Count);
    }
    let mut q: Option<ID3D12QueryHeap> = None;
    let r = unsafe { typed::<ID3D12Device>(this).CreateQueryHeap(&d, &mut q) }.map(|()| q.unwrap());
    unsafe { give(Kind::QueryHeap, r, out, "a query heap") }
}

// exe: X-118
/// Slot 41, CreateCommandSignature. The game makes five one-argument signatures at start. Four
/// use Direct3D 12's argument types; the fifth uses console type 0x69 with a 12-byte stride,
/// answered as a dispatch (guess: three group counts; gate 1 logs it).
unsafe extern "system" fn dev_create_command_signature(this: *mut c_void, desc: *const D3D12_COMMAND_SIGNATURE_DESC, root: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(41, "dev_create_command_signature");
    note(Kind::CmdSig, riid);
    let mut d = unsafe { *desc };
    let mut args: Vec<[u32; 4]> = unsafe { std::slice::from_raw_parts(d.pArgumentDescs as *const [u32; 4], d.NumArgumentDescs as usize) }.to_vec();
    for a in &mut args {
        if a[0] == 0x69 {
            // Console DISPATCH_SINGLE (L2): three group counts and the dispatch flags of the
            // signature (0x20: the counts are threads, as DispatchX's).
            host::log!("gfx: console indirect argument type 0x69 (stride {}, dispatch flags {:#x}) answered as a dispatch", d.ByteStride, a[1]);
            a[0] = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32;
        }
    }
    d.pArgumentDescs = args.as_ptr() as *const D3D12_INDIRECT_ARGUMENT_DESC;
    d.NodeMask = 0;
    let mut real = std::ptr::null_mut();
    let hr = unsafe {
        let (v, r) = pc::<ID3D12Device>(this);
        (v.CreateCommandSignature)(r, &d, real_of(root), &ID3D12CommandSignature::IID, &mut real)
    };
    if hr.is_err() {
        host::log!("gfx: command signature failed {hr:?}: stride {} args {args:x?}", d.ByteStride);
        return hr;
    }
    let obj = wrap(Kind::CmdSig, unsafe { ID3D12CommandSignature::from_raw(real) }) as *mut c_void;
    indirect::signature_made(obj, &unsafe { std::slice::from_raw_parts((*desc).pArgumentDescs as *const [u32; 4], (*desc).NumArgumentDescs as usize) }.to_vec(), d.ByteStride);
    unsafe { *out = obj };
    S_OK
}

// --- Queue. ---------------------------------------------------------------------------------

/// Slot 35: (count, lists, the frame's token, flags). The token and flags are the console's
/// frame bookkeeping; the lists go to the real queue in the game's order, each game list as its
/// PC lists with their waits and value writes between them (sched.rs). Nothing is held: a wait
/// is the queue's.
// exe: X-122
unsafe extern "system" fn queue_execute(this: *mut c_void, n: u32, lists: *const *mut c_void, _token: u64, _flags: u32) {
    let _ours = crate::ours_at(42, "queue_execute");
    let t_total0 = host::frames::qpc();
    host::frames::submitted();
    let raw_lists = unsafe { std::slice::from_raw_parts(lists, n as usize) };
    let mut game_stack = [0usize; 16];
    let mut game_heap = Vec::new();
    let game: &[usize] = if raw_lists.len() <= game_stack.len() {
        for (i, &l) in raw_lists.iter().enumerate() {
            game_stack[i] = l as usize;
        }
        &game_stack[..raw_lists.len()]
    } else {
        game_heap.extend(raw_lists.iter().map(|&l| l as usize));
        &game_heap
    };
    // Measured (gate6q): the game runs one closed list again once a frame without a reset.
    static RUN_TWICE: host::Counter = host::Counter::new("gfx: lists executed again without a reset since their last execute (the same recording run twice)");
    for &l in game {
        views::truth::submitted(l);
        let lp = pre_list(l as *mut c_void);
        lp.uses.lock().unwrap_or_else(|e| e.into_inner()).flush();
        if lp.submitted_once.swap(true, Relaxed) {
            lp.reruns.store(true, Relaxed);
            if RUN_TWICE.hit() <= 8 {
                host::log!("gfx: list {:#x} executed again without a reset", l);
            }
        }
    }
    // The processor may have opened a gate since the last call (the frame gate, X-442).
    sched::cpu_cells();
    let (before_t, ring_t, layout_t, exec_t, drain_t) = submit(this as usize, game);
    let total_t = host::frames::qpc().saturating_sub(t_total0);
    let us_per_tick = host::frames::ms_per_tick() * 1000.0;
    let to_us = |t: u64| (t as f64 * us_per_tick).round() as u64;
    host::frames::add_submit_timing_us(
        to_us(total_t),
        to_us(before_t),
        to_us(ring_t),
        to_us(layout_t),
        to_us(exec_t),
        to_us(drain_t),
    );
}

/// The game's lists to the real queue.
/// Returns `(before_ticks, ring_ticks, layout_ticks, exec_ticks, drain_ticks)` in QPC ticks.
fn submit(this: usize, game: &[usize]) -> (u64, u64, u64, u64, u64) {
    let _o3_submit_gate = crate::o3::submit_guard();
    let mut before_ticks = 0u64;
    if let Some(f) = BEFORE_SUBMITS.get() {
        let tb0 = host::frames::qpc();
        let _part = part(209, "part stream's arrived bytes recorded before a submission");
        f();
        before_ticks = host::frames::qpc().saturating_sub(tb0);
    }
    let this = this as *mut c_void;
    let game_ids = game;
    let mut game_ptr_stack = [std::ptr::null_mut(); 16];
    let mut game_ptr_heap = Vec::new();
    let game: &[*mut c_void] = if game.len() <= game_ptr_stack.len() {
        for (i, &l) in game.iter().enumerate() {
            game_ptr_stack[i] = l as *mut c_void;
        }
        &game_ptr_stack[..game.len()]
    } else {
        game_ptr_heap.extend(game.iter().map(|&l| l as *mut c_void));
        &game_ptr_heap
    };
    let parts: Vec<sched::Part> = game.iter().flat_map(|&l| sched::parts(l)).collect();
    let q = pre_queue(this);
    let fence = q.fence.get().unwrap();
    let tr0 = host::frames::qpc();
    // The card's time on this submission: our timestamps before and after the game's lists.
    let mut stamps = q.stamps.lock().unwrap();
    let bracket = stamps.as_mut().and_then(|st| {
        st.collect(unsafe { fence.GetCompletedValue() });
        st.bracket()
    });
    let ring_ticks;
    let mut layout_ticks;
    let exec_ticks;
    unsafe {
        let (v, r) = pc::<ID3D12CommandQueue>(this);
        // The graphics heap's chunks handed out since the last submit, copied to their ring places
        // first; they belong to the value signalled after these lists (lane B).
        let next_signal = q.signalled.load(Relaxed) + 1;
        mem::ring_flush(fence, next_signal);
        mem::flush_mirrors(fence, next_signal, game_ids);
        // The first submissions in full (the card's stop after frame one): lists, waits, signal.
        static SUBMITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if first(&SUBMITS, 48) {
            let waits: Vec<String> = q.waits.lock().unwrap().iter().map(|(f, v)| format!("{:p} for {v} (done {})", f.as_raw(), f.GetCompletedValue())).collect();
            let names: Vec<String> = parts.iter().map(|p| object_name(p.list)).collect();
            host::log!("gfx: submit on {} (signal {}, done {}): lists {names:?}, waits {waits:?}", object_name(real_of(this)), q.signalled.load(Relaxed) + 1, fence.GetCompletedValue());
        }
        static STREAM_WAITS_ALREADY_COMPLETE: host::Counter = host::Counter::new("gfx: stream fence waits already complete at submit (skipped ID3D12CommandQueue::Wait, WS4.4)");
        static SKIP_COMPLETE_WAITS: OnceLock<bool> = OnceLock::new();
        let skip_complete = *SKIP_COMPLETE_WAITS.get_or_init(|| std::env::var("VICTORY_SKIP_COMPLETE_WAITS").as_deref() != Ok("0"));
        let mut waited = Vec::new(); // lane I2 (diag): named on the idle before these lists
        let mut max_sync_wait = 0u64;
        for (f, value) in std::mem::take(&mut *q.waits.lock().unwrap()) {
            let done = f.GetCompletedValue();
            let already_done = done != u64::MAX && done >= value;
            if let Some(kind) = host::frames::copy_fence_kind(f.as_raw() as usize) {
                if kind == host::frames::COPY_QUEUE_SYNC {
                    max_sync_wait = max_sync_wait.max(value);
                }
                if !already_done && done < value {
                    let t_wait = host::frames::qpc();
                    let (frame, _) = host::frames::copy_wait_observed(kind, value, t_wait);
                    frames::watch_copy_wait(frame, kind, &f, value, t_wait);
                }
            }
            if already_done && skip_complete {
                STREAM_WAITS_ALREADY_COMPLETE.hit();
                continue;
            }
            if passes::times_on() {
                waited.push(worldpasses::wait_label(f.as_raw(), value));
            }
            let hr = (v.Wait)(r, f.as_raw(), value);
            if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&r) {
                layouts::waited(q, &f, value);
            }
            if hr.is_err() {
                host::log!("gfx: a queue wait before submit failed {hr:?}");
            }
        }
        ring_ticks = host::frames::qpc().saturating_sub(tr0);
        // A PC list runs once at a time (Direct3D's rule; the console runs it again at once).
        sched::ran_before(&parts);
        let mut part_list_stack = [std::ptr::null_mut(); 16];
        let mut part_list_heap = Vec::new();
        let part_lists: &[*mut c_void] = if parts.len() <= part_list_stack.len() {
            for (i, p) in parts.iter().enumerate() {
                part_list_stack[i] = p.list;
            }
            &part_list_stack[..parts.len()]
        } else {
            part_list_heap.extend(parts.iter().map(|p| p.list));
            &part_list_heap
        };
        let touched_win = writers::window_parts_touched(part_lists);
        static WIN_PART_GAME_WRITES: host::Counter = host::Counter::new("gfx: game submissions that wrote a streaming window part");
        if !touched_win.is_empty() {
            WIN_PART_GAME_WRITES.hit();
        }
        // Diag: `VICTORY_SUBMITS_UPTO=<n>` executes the lists of the first n submissions only (the
        // signals still follow): a card hang bisected by submission.
        let upto = submits_upto();
        // Lane I2 (diag): these lists' pass records go with the value signalled below; done ones
        // are read first, before a list run again here can write over its last results.
        passes::submitted(real_of(this), fence, q.signalled.load(Relaxed) + 1, game, waited);
        let run = EXECUTED.fetch_add(1, Relaxed) < upto;
        if !run && first(&EXECUTED_NOT, 8) {
            host::log!("gfx: a submission's lists left out (VICTORY_SUBMITS_UPTO={upto})");
        }
        let _win_gate = (!touched_win.is_empty()).then(writers::lock_window_part_gate);
        if !touched_win.is_empty() {
            for (sf, sv) in writers::pending_window_part_syncs(&touched_win) {
                let hr = (v.Wait)(r, sf.as_raw(), sv);
                if hr.is_err() {
                    host::log!("gfx: window-part sync wait before submit failed {hr:?}");
                }
            }
        }
        // With the layout model off, the layouts these lists' whole-texture barriers left reach
        // their textures here, under the order lock stream's read-backs take: a read-back's
        // before is then the layout the lists submitted ahead of it left, never one a list
        // recorded and not yet submitted set (run 19's RT/SR pair). With the model on, sched::run
        // takes the lock and the model keeps the layouts.
        let off = (!layouts::on()).then(layouts::layout_order);
        let (lt, et) = sched::run(this, &parts, bracket.map(|b| b.0), bracket.map(|b| b.1), run);
        layout_ticks = lt;
        exec_ticks = et;
        if off.is_some() {
            let tl0 = host::frames::qpc();
            submitted_layouts(game);
            layout_ticks = layout_ticks.saturating_add(host::frames::qpc().saturating_sub(tl0));
        }
        drop(off);
        let value = q.signalled.load(Relaxed) + 1;
        if let Some(st) = stamps.as_mut() {
            st.submitted(value, this as usize, game);
        }
        let hr = (v.Signal)(r, fence.as_raw(), value);
        if hr.is_err() {
            host::log!("gfx: signal of a queue's own fence failed {hr:?}");
        }
        q.signalled.store(value, Release);
        writers::ran(part_lists, fence, value, max_sync_wait);
        drop(_win_gate);
        frames::submitted(fence, value);
        sched::ran(&parts, fence, value);
        for &l in game {
            let outs = std::mem::take(&mut *pre_list(l).copy_outs.lock().unwrap());
            if !outs.is_empty() {
                q.copy_outs.lock().unwrap().extend(outs.into_iter().map(|(_, c)| (value, c)));
            }
        }
        let mut open = OPEN_LISTS.lock().unwrap();
        let mut waiting = q.waiting.lock().unwrap();
        // (lane I1, r3i) A submission takes a list out of the holders, unless it is one seen to
        // run again without a reset (gate6q: Direct3D lets a closed list run again): that one
        // holds on until its reset, what it held going with each run. Not every submitted list:
        // the game resets a list only when it takes it from its pool again (X-435), so a list
        // submitted once may sit unreset there, and holding it would keep every release.
        for &l in game {
            let p = pre(l);
            let lp = pre_list(l);
            if !lp.reruns.load(Relaxed) {
                open.retain(|&o| o != l as usize);
                p.holder.store(false, Relaxed);
            } else if !p.holder.load(Relaxed) {
                open.push(l as usize);
                p.holder.store(true, Relaxed);
            }
        }
        let rerun = open.iter().filter(|&&o| pre_list(o as *mut c_void).reruns.load(Relaxed)).count();
        host::meter::gauge("gfx: lists holding releases (recorded since made or reset and not submitted, or run again without a reset: each holds every release and card mark made meanwhile)", open.len() as f64);
        host::meter::gauge("gfx: lists holding releases that run again without a reset (held until their reset, their holds going with each run)", rerun as f64);
        for &l in game {
            let lp = pre_list(l);
            waiting.extend(std::mem::take(&mut *lp.held.lock().unwrap()).into_iter().map(|h| (value, h)));
            let moved: Vec<(u64, StampPage)> = std::mem::take(&mut *lp.stamp_pages.lock().unwrap()).into_iter().map(|(_, s)| (value, s)).collect();
            static NV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if moved.iter().any(|(_, s)| !s.values.is_empty()) && first(&NV, 600) {
                host::log!("gfx: the values of list {l:p} go with queue {this:p} signal {value}: {:x?}", moved.iter().flat_map(|(_, s)| s.values.iter().copied()).collect::<Vec<_>>());
            }
            q.stamp_pages.lock().unwrap().extend(moved);
        }
    }
    drop(stamps);
    let td0 = host::frames::qpc();
    drain();
    let drain_ticks = host::frames::qpc().saturating_sub(td0);
    (before_ticks, ring_ticks, layout_ticks, exec_ticks, drain_ticks)
}

/// One region of a page-mapping call (X-375): a run of 64 KiB pages in the streaming GPU window.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PageRegion {
    va: u64,
    count: u32,
    entries: *const [u32; 3],
}
const _: () = {
    assert!(std::mem::size_of::<PageRegion>() == 24);
    assert!(std::mem::offset_of!(PageRegion, va) == 0);
    assert!(std::mem::offset_of!(PageRegion, count) == 8);
    assert!(std::mem::offset_of!(PageRegion, entries) == 16);
    assert!(std::mem::size_of::<[u32; 3]>() == 12);
};
const POOL_PAGE: usize = 64 << 10;
static PAGE_MAPS: host::Counter = host::Counter::new("gfx: streaming pages mapped (copy queue slot 31)");
static PAGE_UNMAPS: host::Counter = host::Counter::new("gfx: streaming pages unmapped (copy queue slot 31)");

// exe: X-374, X-375
/// Queue slot 31: (queue, region count, regions, pool address, pool pages, 0), the streamer's page
/// mappings after each batch it maps on the processor; the return is not read. Each entry maps
/// one pool page ({1, pool page index, 1}) or unmaps a run ({2, 0, count}) at the next place in
/// the region. Answered inline through mem, whose map events reach stream (agreed with lanes B, E).
unsafe extern "system" fn queue_page_mappings(this: *mut c_void, n: u32, regions: *const PageRegion, pool: u64, _pool_pages: u32, flags: u32) -> HRESULT {
    let _ours = crate::ours_at(43, "queue_page_mappings");
    if PAGE_POOL.get().is_none_or(|&(va, _)| va != pool) {
        host::log!("gfx: page mappings for pool {pool:#x}, registered {:?}", PAGE_POOL.get());
        host::stop!("gfx: page mappings for a pool slot 74 did not register", return S_OK);
    }
    // The regions copied out of the game's call, so that behind held work on this queue they
    // follow it in order on the queue's worker and the game's call returns at once.
    let regions: Vec<(u64, Vec<[u32; 3]>)> = unsafe { params(regions, n) }.iter().map(|r| (r.va, unsafe { params(r.entries, r.count) })).collect();
    page_mappings_asked(&regions, flags);
    if queued_work(this) {
        DEFERRED_MAPPINGS.hit();
    }
    in_order(this, false, move || map_regions(regions));
    S_OK
}

static DEFERRED_MAPPINGS: host::Counter = host::Counter::new("gfx: page mappings kept in order behind held work (on the queue worker)");

// What the game asks of the page-mapping call, counted before anything is done with it. An
// entry is {range type, pool page index, page count}; the range types are 0 pool pages in a
// row, 1 one pool page (for every page of the entry), 2 no page, 3 pages left as they are; the
// call's flags are 1 no hazard (no card work in flight uses the old mappings) and 2
// two-megabyte pages.
static PM_CALLS: host::Counter = host::Counter::new("gfx: page-mapping calls (copy queue slot 31)");
static PM_REGIONS: host::Counter = host::Counter::new("gfx: page-mapping regions (all calls)");
static PM_ENTRIES: [host::Counter; 5] = [
    host::Counter::new("gfx: page-mapping entries of range type 0 (pool pages in a row)"),
    host::Counter::new("gfx: page-mapping entries of range type 1 (one pool page)"),
    host::Counter::new("gfx: page-mapping entries of range type 2 (no page)"),
    host::Counter::new("gfx: page-mapping entries of range type 3 (pages left as they are)"),
    host::Counter::new("gfx: page-mapping entries of a range type past 3"),
];
static PM_MANY: [host::Counter; 5] = [
    host::Counter::new("gfx: page-mapping entries with a count above 1, range type 0"),
    host::Counter::new("gfx: page-mapping entries with a count above 1, range type 1"),
    host::Counter::new("gfx: page-mapping entries with a count above 1, range type 2"),
    host::Counter::new("gfx: page-mapping entries with a count above 1, range type 3"),
    host::Counter::new("gfx: page-mapping entries with a count above 1, a range type past 3"),
];
static PM_PAGES: [host::Counter; 5] = [
    host::Counter::new("gfx: page-mapping pages asked by entries of range type 0"),
    host::Counter::new("gfx: page-mapping pages asked by entries of range type 1"),
    host::Counter::new("gfx: page-mapping pages asked by entries of range type 2"),
    host::Counter::new("gfx: page-mapping pages asked by entries of range type 3"),
    host::Counter::new("gfx: page-mapping pages asked by entries of a range type past 3"),
];
static PM_NO_HAZARD: host::Counter = host::Counter::new("gfx: page-mapping calls with flag 1 (no hazard)");
static PM_BIG_PAGES: host::Counter = host::Counter::new("gfx: page-mapping calls with flag 2 (two-megabyte pages)");
static PM_OTHER_FLAGS: host::Counter = host::Counter::new("gfx: page-mapping calls with flag bits past 2");
static PM_SAME: host::Counter = host::Counter::new("gfx: page-mapping pages asked to map the pool page they already map (VICTORY_PAGE_MAP_CENSUS=1)");
static PM_NONE_AGAIN: host::Counter = host::Counter::new("gfx: page-mapping pages asked to map no page that mapped none (VICTORY_PAGE_MAP_CENSUS=1)");

/// Whether `v` is new to `seen` (at most 32 kept): a caller logs each distinct value once.
pub(crate) fn first_seen<T: PartialEq + Copy>(seen: &Mutex<Vec<T>>, v: T) -> bool {
    let mut s = seen.lock().unwrap_or_else(|e| e.into_inner());
    if s.contains(&v) || s.len() >= 32 {
        return false;
    }
    s.push(v);
    true
}

/// One page-mapping call's entries by range type (index 4: a type past 3): entries, entries
/// with a count above 1, pages asked; and the most entries in one region.
fn page_mapping_tally(regions: &[(u64, Vec<[u32; 3]>)]) -> ([[u64; 3]; 5], usize) {
    let mut by = [[0u64; 3]; 5];
    let mut most = 0;
    for (_, entries) in regions {
        most = most.max(entries.len());
        for &[ty, _, count] in entries {
            let t = &mut by[(ty as usize).min(4)];
            t[0] += 1;
            t[1] += (count > 1) as u64;
            t[2] += count as u64;
        }
    }
    (by, most)
}

/// The counts of one page-mapping call (no change to what is done with it).
fn page_mappings_asked(regions: &[(u64, Vec<[u32; 3]>)], flags: u32) {
    PM_CALLS.hit();
    PM_REGIONS.add(regions.len() as u64);
    let (by, most) = page_mapping_tally(regions);
    for (t, [entries, many, pages]) in by.into_iter().enumerate() {
        if entries != 0 {
            PM_ENTRIES[t].add(entries);
        }
        if many != 0 {
            PM_MANY[t].add(many);
        }
        if pages != 0 {
            PM_PAGES[t].add(pages);
        }
    }
    host::meter::gauge("gfx: regions in a page-mapping call", regions.len() as f64);
    host::meter::gauge("gfx: most entries in one region of a page-mapping call", most as f64);
    if flags & 1 != 0 {
        PM_NO_HAZARD.hit();
    }
    if flags & 2 != 0 {
        PM_BIG_PAGES.hit();
    }
    if flags & !3 != 0 {
        PM_OTHER_FLAGS.hit();
    }
    static FLAGS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    if first_seen(&FLAGS, flags) {
        host::log!("gfx: a page-mapping call with flags {flags:#x} ({} regions; each distinct value logged once)", regions.len());
    }
}

/// `VICTORY_PAGE_MAP_CENSUS=1`: per window page, the pool page it was last asked to map, so
/// that mappings asked again are counted (a hash-map step a page: opt-in).
fn page_census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PAGE_MAP_CENSUS").as_deref() == Ok("1"))
}

/// The census: window page (address / 64 KiB) -> the pool page index it maps (absent: none).
#[derive(Default)]
struct PageCensus(std::collections::HashMap<u64, u32>);
impl PageCensus {
    /// Window page `page` is asked to map pool page `idx` (None: no page): whether it already
    /// did.
    fn asked(&mut self, page: u64, idx: Option<u32>) -> bool {
        match idx {
            Some(i) => self.0.insert(page, i) == Some(i),
            None => self.0.remove(&page).is_none(),
        }
    }
    /// One region's entries of the two forms `map_regions` acts on: (pages asked to map the
    /// pool page they already map, pages asked to map none that mapped none).
    fn region(&mut self, rva: u64, entries: &[[u32; 3]]) -> (u64, u64) {
        let mut page = rva / POOL_PAGE as u64;
        let (mut same, mut none_again) = (0, 0);
        for &e in entries {
            match e {
                [1, idx, 1] => {
                    same += self.asked(page, Some(idx)) as u64;
                    page += 1;
                }
                [2, 0, count] => {
                    for k in 0..count as u64 {
                        none_again += self.asked(page + k, None) as u64;
                    }
                    page += count as u64;
                }
                // Any other form is left out by `map_regions` (a stop): the census ends with it.
                _ => break,
            }
        }
        (same, none_again)
    }
}
static PAGE_CENSUS: Mutex<Option<PageCensus>> = Mutex::new(None);

#[cfg(test)]
mod page_mapping_tests {
    use super::*;

    /// A call's entries are told apart by range type, with those whose count is above 1 and the
    /// pages they ask; a type past 3 has a row of its own.
    #[test]
    fn a_page_mapping_calls_entries_are_tallied_by_range_type() {
        let regions = vec![
            (0x4_0000_0000u64, vec![[1, 7, 1], [1, 8, 1], [2, 0, 5], [0, 40, 3]]),
            (0x1_9000_0000, vec![[3, 0, 2], [1, 9, 4], [2, 0, 1], [9, 0, 6], [1, 9, 1]]),
        ];
        let (by, most) = page_mapping_tally(&regions);
        assert_eq!(most, 5, "the most entries in one region");
        assert_eq!(by[0], [1, 1, 3], "pool pages in a row");
        assert_eq!(by[1], [4, 1, 7], "one pool page: four entries, one of them four times the page");
        assert_eq!(by[2], [2, 1, 6], "no page");
        assert_eq!(by[3], [1, 1, 2], "left as they are");
        assert_eq!(by[4], [1, 1, 6], "a type past 3");
        assert_eq!(page_mapping_tally(&[]).0, [[0; 3]; 5]);
    }

    /// The census counts a page asked to map the pool page it already maps, and a page asked
    /// to map none that mapped none; a new pool page or a first mapping is neither.
    #[test]
    fn the_census_counts_mappings_asked_again() {
        let mut c = PageCensus::default();
        let va = 0x4_0000_0000u64;
        // Three pages mapped for the first time, then two never-mapped pages asked to map none.
        assert_eq!(c.region(va, &[[1, 5, 1], [1, 6, 1], [1, 7, 1], [2, 0, 2]]), (0, 2));
        // The first two again (the same pool pages), the third to another pool page.
        assert_eq!(c.region(va, &[[1, 5, 1], [1, 6, 1], [1, 9, 1]]), (2, 0));
        // All five to none: three had a page, two had none already.
        assert_eq!(c.region(va, &[[2, 0, 5]]), (0, 2));
        // Mapped again after that: a first mapping once more.
        assert_eq!(c.region(va + 2 * POOL_PAGE as u64, &[[1, 9, 1]]), (0, 0));
        // A form `map_regions` leaves out ends the region's census: what follows is not read.
        assert_eq!(c.region(va, &[[1, 5, 1], [0, 6, 2], [1, 9, 1]]), (0, 0));
        assert!(c.asked(va / POOL_PAGE as u64, Some(5)), "the entry before the unknown form was kept");
    }

    /// Each distinct value is new once, and the list stops growing at 32.
    #[test]
    fn a_distinct_value_is_new_once() {
        let seen = Mutex::new(Vec::new());
        assert!(first_seen(&seen, 3u32));
        assert!(!first_seen(&seen, 3));
        assert!(first_seen(&seen, 0));
        for v in 100..130 {
            assert!(first_seen(&seen, v));
        }
        assert!(!first_seen(&seen, 999), "past 32 distinct values nothing is new");
    }

    /// The console-only memory calls have entries of their own in the tables (not the
    /// unwritten slot's), count each call, and leave a list no holder.
    #[test]
    fn the_memory_priority_prefetch_and_compression_calls_are_counted() {
        let dev = table(Kind::Device);
        let list = table(Kind::List);
        unsafe {
            assert_ne!(*dev.add(72), unwritten::<0, 72> as *const () as usize);
            for s in [99usize, 135, 136] {
                assert!(NOT_RECORDING.contains(&s), "slot {s} puts nothing on the PC list");
            }
            let before = [GPU_MEMORY_PRIORITY.get(), PREFETCHES.get(), PIPELINE_PREFETCHES.get(), COMPRESSION_STATES.get(), DRIVER_HINTS.get()];
            let priority: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*dev.add(72));
            assert_eq!(priority(std::ptr::null_mut(), 5), S_OK);
            let prefetch: unsafe extern "system" fn(*mut c_void, u64, u64, u32) = std::mem::transmute(*list.add(135));
            prefetch(std::ptr::null_mut(), 0x1000, 0x2000, 1);
            let prefetch_pipeline: unsafe extern "system" fn(*mut c_void, *mut c_void, u64, u32, u32) = std::mem::transmute(*list.add(136));
            prefetch_pipeline(std::ptr::null_mut(), std::ptr::null_mut(), 0x100, 2, 0);
            let compression: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32) = std::mem::transmute(*list.add(99));
            compression(std::ptr::null_mut(), std::ptr::null_mut(), 1, 0);
            assert_eq!(dev_config_knob(std::ptr::null_mut(), 12, 1), 0);
            let after = [GPU_MEMORY_PRIORITY.get(), PREFETCHES.get(), PIPELINE_PREFETCHES.get(), COMPRESSION_STATES.get(), DRIVER_HINTS.get()];
            for (a, b) in after.iter().zip(before) {
                assert_eq!(a - b, 1);
            }
        }
    }
}

struct PageBatchGuard(Option<fn(bool)>);
impl Drop for PageBatchGuard {
    fn drop(&mut self) {
        if let Some(f) = self.0 {
            f(false);
        }
    }
}

fn map_regions(regions: Vec<(u64, Vec<[u32; 3]>)>) {
    let _batch = PageBatchGuard(ON_PAGE_BATCH.get().copied().inspect(|f| f(true)));
    let mut ops: Vec<mem::PageMapOp> = Vec::with_capacity(regions.len() * 2);
    let mut maps_total = 0u64;
    let mut unmaps_total = 0u64;
    for (rva, entries) in regions {
        if page_census_on() {
            let (same, none_again) = PAGE_CENSUS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).region(rva, &entries);
            if same != 0 {
                PM_SAME.add(same);
            }
            if none_again != 0 {
                PM_NONE_AGAIN.add(none_again);
            }
        }
        let mut va = rva as usize;
        let mut run: Vec<u64> = Vec::new();
        let mut run_va = va;
        let push_run = |ops: &mut Vec<mem::PageMapOp>, run: &mut Vec<u64>, at: usize, maps_total: &mut u64| {
            if !run.is_empty() {
                *maps_total += run.len() as u64;
                ops.push(mem::PageMapOp::Map { va: at, pages: std::mem::take(run) });
            }
        };
        for e in entries {
            match e {
                [1, idx, 1] => {
                    let Some(page) = mem::pool_page_number(idx) else {
                        host::log!("gfx: pool page index {idx} at {va:#x}");
                        host::go_on("gfx: a page mapping past the streaming pool (left unmapped)");
                        va += POOL_PAGE;
                        continue;
                    };
                    if run.is_empty() {
                        run_va = va;
                    }
                    run.push(page);
                    va += POOL_PAGE;
                }
                [2, 0, count] => {
                    push_run(&mut ops, &mut run, run_va, &mut maps_total);
                    ops.push(mem::PageMapOp::Unmap { va, count: count as usize * POOL_PAGE / mem::PAGE });
                    unmaps_total += count as u64;
                    va += count as usize * POOL_PAGE;
                }
                e => {
                    host::log!("gfx: page mapping entry {e:?}");
                    host::stop!("gfx: a page mapping entry of an unknown form (left out)", ());
                }
            }
        }
        push_run(&mut ops, &mut run, run_va, &mut maps_total);
    }
    if !ops.is_empty() {
        if !mem::map_gpu_page_ops(&ops) {
            host::log!("gfx: mapping {} pool pages across {} ops failed", maps_total, ops.len());
            host::stop!("gfx: mem refused a streaming page mapping (those pages left unmapped)", ());
        }
        if maps_total != 0 {
            PAGE_MAPS.add(maps_total);
        }
        if unmaps_total != 0 {
            PAGE_UNMAPS.add(unmaps_total);
        }
    }
}

/// A list holds releases and card marks from its first recorded call (or a reset or creation
/// with a pipeline: the PC list references it) until its submission (or, one that runs again,
/// its reset) or its release.
pub(crate) fn holding(list: *mut c_void) {
    static RECORDINGS: AtomicU64 = AtomicU64::new(0);
    let mut open = OPEN_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let p = pre(list);
    if !p.holder.load(Relaxed) {
        open.push(list as usize);
        pre_list(list).recording.store(RECORDINGS.fetch_add(1, Relaxed) + 1, Relaxed);
        p.holder.store(true, Relaxed);
    }
}

/// A reset ends the last recording (submitted, its holds gone to the queue, or discarded): the
/// list holds nothing until it records again.
fn not_holding(list: *mut c_void) {
    let mut open = OPEN_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    open.retain(|&o| o != list as usize);
    pre(list).holder.store(false, Relaxed);
}

/// The first recorded call of a list since its creation or reset (`victory_list_record`).
extern "C" fn list_first(list: *mut c_void) {
    holding(list);
}

/// Every list slot from 11 (all but IUnknown, the object slots, GetDevice, GetType, Close and
/// Reset) goes through a thunk (r11: the entry) that makes the list a holder at its first call:
/// one byte compare and a jump once it holds. The first call has a frame of its own (unwind
/// information; the caller's 16 stack arguments copied, as host's listener does) and calls the
/// entry from it.
const RECORDING_FROM: usize = 11;
/// The slots from 11 whose entries put nothing on the PC list and take no resource: the
/// console's cache controls (131, 132: the game calls them on every list it makes, then leaves it
/// idle), markers (71), the Z-order flag (75), the clear bracket (101), the shading-rate group
/// record (128), the compression-state record (99) and the two prefetch hints (135, 136). They
/// make no list a holder.
const NOT_RECORDING: [usize; 9] = [71, 75, 99, 101, 128, 131, 132, 135, 136];
std::arch::global_asm!(
    ".globl victory_list_record",
    ".p2align 4",
    "victory_list_record:",
    "cmp byte ptr [rcx - {back}], 0",
    "je victory_list_first",
    "jmp qword ptr [r11]",
    ".globl victory_list_first",
    ".p2align 4",
    ".seh_proc victory_list_first",
    "victory_list_first:",
    "sub rsp, 0x118", ".seh_stackalloc 0x118",
    ".seh_endprologue",
    "mov [rsp+0xa0], rcx", "mov [rsp+0xa8], rdx", "mov [rsp+0xb0], r8", "mov [rsp+0xb8], r9",
    "mov [rsp+0xc0], r11",
    "movdqu [rsp+0xd0], xmm0", "movdqu [rsp+0xe0], xmm1", "movdqu [rsp+0xf0], xmm2", "movdqu [rsp+0x100], xmm3",
    "call {first}",
    "xor r10d, r10d",
    "2:",
    "mov rax, [rsp+0x140+r10*8]",
    "mov [rsp+0x20+r10*8], rax",
    "inc r10",
    "cmp r10, 16",
    "jb 2b",
    "mov rcx, [rsp+0xa0]", "mov rdx, [rsp+0xa8]", "mov r8, [rsp+0xb0]", "mov r9, [rsp+0xb8]",
    "movdqu xmm0, [rsp+0xd0]", "movdqu xmm1, [rsp+0xe0]", "movdqu xmm2, [rsp+0xf0]", "movdqu xmm3, [rsp+0x100]",
    "mov r11, [rsp+0xc0]",
    "call qword ptr [r11]",
    "add rsp, 0x118",
    "ret",
    ".seh_endproc",
    back = const PRE - std::mem::offset_of!(Pre, holder),
    first = sym list_first,
);
extern "C" {
    fn victory_list_record();
}

/// The entry under each list slot's thunk (0 where it has none).
static UNDER_RECORD: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

/// The entry under list slot `slot`'s thunk (0 where it has none).
#[cfg(test)]
pub(crate) fn under_record(slot: usize) -> usize {
    UNDER_RECORD[slot].load(Relaxed)
}

/// The list table's recording slots through `victory_list_record`.
fn record_table(t: &mut [usize]) {
    for (s, e) in t.iter_mut().enumerate().skip(RECORDING_FROM).filter(|(s, _)| !NOT_RECORDING.contains(s)) {
        UNDER_RECORD[s].store(*e, Relaxed);
        let at: &'static usize = Box::leak(Box::new(*e));
        *e = host::emit_thunk(at as *const usize as usize, victory_list_record as *const () as usize);
    }
}
// exe: X-125
/// Slot 16: Signal(fence, value), to the real queue at once. What the card made for the game's
/// memory before it (timestamps, values, copies out) is put there before the game is told the
/// fence passed (fence slots 8, 9 and 12: `deliver_all`), so the signal is never held.
unsafe extern "system" fn queue_signal(this: *mut c_void, fence: *mut c_void, value: u64) -> HRESULT {
    let _ours = crate::ours_at(44, "queue_signal");
    // The processor may have opened a gate since the last call (the frame gate, X-442).
    sched::cpu_cells();
    unsafe {
        let (v, r) = pc::<ID3D12CommandQueue>(this);
        if value == u64::MAX {
            host::log!("gfx: the game signals a fence with all ones on a queue (callers {})", host::callers(6));
        }
        views::signalled(fence, value);
        worldpasses::signalled(real_of(fence), r); // lane I2 (diag)
        let hr = (v.Signal)(r, real_of(fence), value);
        if hr.is_err() {
            host::log!("gfx: a queue signal failed {hr:?}");
            host::stop!("gfx: the game's queue signal failed", ());
        }
    }
    S_OK
}
// exe: C-01#15
/// Slot 18: GetTimestampFrequency(&frequency).
unsafe extern "system" fn queue_timestamp_frequency(this: *mut c_void, out: *mut u64) -> HRESULT {
    let _ours = crate::ours_at(45, "queue_timestamp_frequency");
    unsafe {
        let (v, r) = pc::<ID3D12CommandQueue>(this);
        (v.GetTimestampFrequency)(r, out)
    }
}

// --- Allocator, fence, heap, resource. ------------------------------------------------------

unsafe extern "system" fn allocator_reset(this: *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(46, "allocator_reset");
    host::frames::issuing();
    unsafe {
        let (v, r) = pc::<ID3D12CommandAllocator>(this);
        (v.Reset)(r)
    }
}
/// Fence slot 8, GetCompletedValue: what the card made for the game's memory up to that value is
/// put there first (`deliver_all`).
unsafe extern "system" fn fence_completed(this: *mut c_void) -> u64 {
    let _ours = crate::ours_at(47, "fence_completed");
    let v = unsafe {
        let (v, r) = pc::<ID3D12Fence>(this);
        (v.GetCompletedValue)(r)
    };
    deliver_all();
    v
}
/// Fence slot 9, SetEventOnCompletion: the event is set once the value is reached and the game's
/// memory has what the card made before it (sched.rs).
unsafe extern "system" fn fence_set_event(this: *mut c_void, value: u64, event: HANDLE) -> HRESULT {
    let _ours = crate::ours_at(48, "fence_set_event");
    let f = unsafe { typed::<ID3D12Fence>(this) }.clone();
    sched::set_event_after_delivery(f, value, event).map_or_else(|e| e.code(), |()| S_OK)
}
static FENCE_CELLS: host::Counter = host::Counter::new("gfx: fence value cells the game reads (fence slot 12), each kept by a watcher thread");

// exe: X-458, X-459, X-460, X-461
/// Fence slot 12: the address of a u64 that always holds the fence's completed value (the game's
/// only source: it reads it, MWAITX on it, and takes -1 as device removed). One 64-byte line per
/// fence, kept current by a thread of ours that sleeps on the fence's event for the next value.
unsafe extern "system" fn fence_value_cell(this: *mut c_void) -> *mut u64 {
    let _ours = crate::ours_at(49, "fence_value_cell");
    *pre_fence(this).cell.get_or_init(|| {
        FENCE_CELLS.hit();
        let line = Box::leak(Box::new(Line([0; 8])));
        let cell = &mut line.0[0] as *mut u64 as usize;
        let fence = unsafe { typed::<ID3D12Fence>(this).clone() };
        let at = move |v: u64| unsafe { std::ptr::write_volatile(cell as *mut u64, v) };
        at(unsafe { fence.GetCompletedValue() });
        std::thread::Builder::new().name("gfx fence cell".into()).spawn(move || {
            let event = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.unwrap();
            loop {
                let v = unsafe { fence.GetCompletedValue() };
                // What the card made for the game's memory up to v, there before the game sees v.
                deliver_all();
                at(v);
                if v == u64::MAX {
                    // The game takes this value as device removed and traps (gate5j: no Direct3D
                    // message came with it), so say which it is: a removal, with the reason, or
                    // a signal of all ones (reason Ok).
                    host::log!("gfx: a fence the game reads (slot 12) completed at all ones: device removal reason {:?}", device().map(|d| unsafe { d.GetDeviceRemovedReason() }));
                    // A removal the debug layer did not announce (gate5p: DEVICE_HUNG at the first world
                    // frame): the card's own record of what it was executing, once.
                    static REPORTED: std::sync::Once = std::sync::Once::new();
                    REPORTED.call_once(removal_report);
                    // ponytail: removal ends the watch; the game reads -1 and takes its removal path.
                    return;
                }
                if unsafe { fence.SetEventOnCompletion(v + 1, event) }.is_ok() {
                    unsafe { windows::Win32::System::Threading::WaitForSingleObject(event, 100) };
                }
            }
        }).unwrap();
        cell
    }) as *mut u64
}

#[repr(C, align(64))]
struct Line([u64; 8]);

unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    let _ours = crate::ours_at(50, "fence_signal");
    unsafe {
        if value == u64::MAX {
            host::log!("gfx: the game signals a fence with all ones directly (callers {})", host::callers(6));
        }
        let (v, r) = pc::<ID3D12Fence>(this);
        (v.Signal)(r, value)
    }
}
// exe: C-01#16
/// Slots 9 and 10: the console returns the handle in a register, not through a buffer.
unsafe extern "system" fn heap_cpu_start(this: *mut c_void) -> usize {
    let _ours = crate::ours_at(51, "heap_cpu_start");
    let hp = pre_heap(this);
    let placed = hp.placed.load(Relaxed);
    if placed != 0 {
        return placed;
    }
    match hp.shadow.load(Relaxed) {
        0 => unsafe { typed::<ID3D12DescriptorHeap>(this).GetCPUDescriptorHandleForHeapStart().ptr },
        s => s,
    }
}
unsafe extern "system" fn heap_gpu_start(this: *mut c_void) -> u64 {
    let _ours = crate::ours_at(52, "heap_gpu_start");
    // The placed heap's GPU handles are its game addresses (handle = CPU handle + 0).
    let placed = pre_heap(this).placed.load(Relaxed);
    if placed != 0 {
        return placed as u64;
    }
    unsafe { typed::<ID3D12DescriptorHeap>(this).GetGPUDescriptorHandleForHeapStart().ptr }
}
unsafe extern "system" fn resource_map(this: *mut c_void, sub: u32, range: *const D3D12_RANGE, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(53, "resource_map");
    // exe: X-393. The game maps textures to read or write them at the console's (XG) offsets, in its
    // swizzle; the PC texture has the driver's layout, so those bytes need stream's conversion.
    if pc_desc_of(this).is_some_and(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        // The first maps logged with how the texture was made (lane C's census line).
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, Relaxed) < 8 {
            let p = pre_resource(this);
            let r = (!range.is_null()).then(|| unsafe { ((*range).Begin, (*range).End) });
            let arm = if p.streamed.load(Relaxed) { "streamed" } else if p.own_home.load(Relaxed) != 0 { "in-place (own card home)" } else if p.at.load(Relaxed) != 0 { "at an address (card or upload placed)" } else if p.hooked.load(Relaxed) != 0 { "committed (hooked memory)" } else { "committed" };
            let d = p.game_desc().map(|g| g.0).or_else(|| pc_desc_of(this)).unwrap_or_default();
            host::log!("gfx: the processor maps a texture (subresource {sub}, range {r:x?}, from {:x?}) at a game address {:#x}: made {arm}; game desc dim {} {}x{}x{} levels {} format {} layout {:#x} flags {:#x}",
                callers(), p.at.load(Relaxed), d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Layout.0, d.Flags.0);
        }
        return unsafe { textures::map(this, sub, range, out) };
    }
    if let Some(hr) = o3::map_buffer(this, range, out) {
        return hr;
    }
    // A split resource is the game's own memory where the processor reaches it.
    if is_split(this) {
        if !out.is_null() {
            unsafe { *out = pre_resource(this).at.load(Relaxed) as *mut c_void };
        }
        return S_OK;
    }
    unsafe {
        let (v, r) = pc::<ID3D12Resource>(this);
        (v.Map)(r, sub, range, out)
    }
}
unsafe extern "system" fn resource_unmap(this: *mut c_void, sub: u32, range: *const D3D12_RANGE) {
    let _ours = crate::ours_at(54, "resource_unmap");
    if pc_desc_of(this).is_some_and(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        return unsafe { textures::unmap(this, sub, range) };
    }
    if o3::unmap_buffer(this) || is_split(this) {
        return;
    }
    unsafe {
        let (v, r) = pc::<ID3D12Resource>(this);
        (v.Unmap)(r, sub, range)
    }
}
// exe: X-210, X-216
/// Slot 11: on the console a resource's GPU address is its processor address. A resource made
/// at a game address answers that address (the game passes it on, and gfx and `mem` find its
/// home from it); any other answers its real card address.
unsafe extern "system" fn resource_gpu_address(this: *mut c_void) -> u64 {
    let _ours = crate::ours_at(55, "resource_gpu_address");
    let at = pre_resource(this).at.load(Relaxed);
    if at != 0 {
        return at;
    }
    unsafe {
        let (v, r) = pc::<ID3D12Resource>(this);
        (v.GetGPUVirtualAddress)(r)
    }
}

// --- Command list. --------------------------------------------------------------------------
//
// exe: C-01#17
// Slots 0-26 are Direct3D 12's order. From 27 the console has four slots of its own, so
// Direct3D 12's slot n is the console's n + 4 up to at least OMSetRenderTargets (50), read at
// the game's calls of slots 34, 47, 48 and 50 and the counts of 35-46.

type List = ID3D12GraphicsCommandList;

unsafe extern "system" fn list_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    let _ours = crate::ours_at(56, "list_type");
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.base__.GetType)(r)
    }
}
unsafe extern "system" fn list_close(this: *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(57, "list_close");
    flush_uses(this);
    trace::closed(this);
    cursor_unmoved(this);
    passes::closing(this); // lane I2
    rangewatch::before(this, "our timestamp writes into game memory"); // lane I2 (diag)
    resolve_stamps(this);
    rangewatch::closing(this); // lane I2 (diag)
    states::close(this);
    sched::close(this);
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.Close)(r)
    }
}
unsafe extern "system" fn list_reset(this: *mut c_void, alloc: *mut c_void, pipeline: *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(58, "list_reset");
    host::frames::issuing();
    mem::coherent_mirror_discard_list(this as usize);
    states::reset(this);
    views::truth::reset(this as usize);
    writers::reset(&sched::parts(this).iter().map(|p| p.list).collect::<Vec<_>>());
    // A new recording: the last one's PC lists to the pool; nothing waits for the card (sched.rs).
    unsafe { sched::reset(this, alloc) };
    not_holding(this);
    // A reset with a pipeline: the PC list references it from here.
    if !real_of(pipeline).is_null() {
        holding(this);
    }
    // Diag builds: the PC list carries the game list's name, so a device removal's report (DRED
    // names unfinished lists by their debug names) can dump that game list's call trace.
    if cfg!(debug_assertions) {
        let real = real_of(this);
        if let Some(l) = unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&real) } {
            let _ = unsafe { l.SetName(&windows::core::HSTRING::from(format!("game list {this:p}"))) };
        }
    }
    let p = pre_list(this);
    p.submitted_once.store(false, Relaxed);
    // A reset ends the last recording: submitted (its holds and copies out went to the queue)
    // or discarded.
    let discarded = std::mem::take(&mut *p.held.lock().unwrap());
    drop_held_batch(discarded);
    p.copy_outs.lock().unwrap().clear();
    p.compute_root.store(std::ptr::null_mut(), Relaxed);
    p.graphics_root.store(std::ptr::null_mut(), Relaxed);
    first_bind(pipeline);
    p.pipeline.store(pipeline, Relaxed);
    p.pc_pipeline.store(real_of(pipeline), Relaxed);
    {
        let mut d = p.draw.lock().unwrap();
        d.reset();
        d.vbs = Default::default();
    }
    uploads_reset(this);
    p.fade.store(0, Relaxed);
    for t in &p.tables {
        t.store(0, Relaxed);
    }
    p.eng.lock().unwrap().reset();
    p.ceng.lock().unwrap().reset();
    trace::note(this, trace::What::Reset, 0, 0, 0);
    p.own_layouts.lock().unwrap().clear();
    p.whole_layouts.lock().unwrap().clear();
    p.uses.lock().unwrap_or_else(|e| e.into_inner()).flush();
    p.twin_state.clear();
    p.marked.store(0, Relaxed);
    p.rt_dirty.store(true, Relaxed);
    p.variant.store(std::ptr::null_mut(), Relaxed);
    p.fade_on.store(false, Relaxed);
    p.forced_z.store(false, Relaxed);
    p.bound_ib.store(0, Relaxed);
    // Pages of a recording that was not submitted: not on the card, back to the pool.
    for (_, s) in std::mem::take(&mut *p.stamp_pages.lock().unwrap()) {
        s.put();
    }
    let hr = unsafe {
        let (v, r) = pc::<List>(this);
        layouts::begin(real_of(this));
        (v.Reset)(r, real_of(alloc), real_of(pipeline))
    };
    if hr.is_ok() {
        set_heaps(this);
        passes::opened(this); // lane I2
    }
    hr
}
/// The list's (write pointer, end) if either moved from our zero.
fn cursor_moved(list: *const u8) -> Option<(u64, u64)> {
    let (w, e) = unsafe { (*(list.add(0x18) as *const u64), *(list.add(0x30) as *const u64)) };
    (w != 0 || e != 0).then_some((w, e))
}
/// Diag builds: a marker before each draw and dispatch naming its pipeline and root signature
/// (the game sets no markers; capture tools and the debug layer then name them).
/// Diag: the first draws and dispatches the card runs, logged; `VICTORY_DRAWS_FROM=<n>` leaves
/// out every draw and dispatch of pipeline numbers n and above (a card hang bisected by pipeline).
/// True: leave this one out.
pub(crate) fn first_draws(list: *mut c_void, what: std::fmt::Arguments) -> bool {
    if !cfg!(debug_assertions) {
        return false;
    }
    let pipeline = pre_list(list).pipeline.load(Relaxed);
    let n = if pipeline.is_null() { 0 } else { pre_pipeline(pipeline).number.load(Relaxed) };
    static FROM: OnceLock<u64> = OnceLock::new();
    let from = *FROM.get_or_init(|| std::env::var("VICTORY_DRAWS_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX));
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 24) {
        host::log!("gfx: {what} with game pipeline {n} on {}{}", object_name(real_of(list)), if n >= from { " (left out: VICTORY_DRAWS_FROM)" } else { "" });
    }
    n >= from
}

/// Lane E's `stream::card::fill_report(va)`, registered by stream at its start (stream depends
/// on gfx, so gfx cannot call it): one line on what stream made and filled at a game address.
static FILL_REPORT: OnceLock<fn(u64) -> String> = OnceLock::new();
pub fn set_fill_reporter(f: fn(u64) -> String) {
    let _ = FILL_REPORT.set(f);
}
fn fill_report(at: u64) -> String {
    FILL_REPORT.get().map_or("(stream's fill report not registered)".into(), |f| f(at))
}

/// `views::set_owner` for a view made at a game address: the address with this bit.
pub(crate) const OWNER_AT: usize = 1 << 63;

/// Diag: the first three draws of each pipeline log, per graphics root table bound, its first
/// eight views: their facts, and what each was made over (the game resource and its game desc,
/// whether stream made it, the layout gfx last moved it to; or the game address and its home).
/// The picture question: a draw that leaves black reads a black, unbound or unfilled source.
fn views_log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) && std::env::var("VICTORY_VIEWS_LOG").as_deref() == Ok("1"))
}

#[inline]
pub(crate) fn views_facts_needed() -> bool {
    tables_tracked()
}

#[inline]
fn tables_tracked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| draw_facts_wanted() || census_on() || views_log_on() || texdump::on())
}

fn bound_views(list: *mut c_void) {
    // Off unless `VICTORY_VIEWS_LOG=1` (gate6c): at the world's door this dump, with its stream
    // lookups per view, ran for some 870 mesh pipelines inside one frame, and the game's watchdog
    // ends a frame that takes 30 s.
    if !views_log_on() {
        return;
    }
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    if p.is_null() || pre_pipeline(p).views_logged.fetch_add(1, Relaxed) >= 3 {
        return;
    }
    let n = pre_pipeline(p).number.load(Relaxed);
    for (root, t) in lp.tables.iter().enumerate() {
        let h = t.load(Relaxed) as usize;
        if h == 0 {
            continue;
        }
        for k in 0..8 {
            let game = h + k * views::RECORD;
            let f = views::facts(game);
            if f == [0; FACT_WORDS] {
                continue;
            }
            let o = views::owner(game);
            // A constant buffer's first eight words (as floats), from the game's memory.
            let words = if f[0] == 3 && o & OWNER_AT != 0 && readable(o & !OWNER_AT, 32) {
                format!("; first words {:?}", unsafe { std::ptr::read_unaligned((o & !OWNER_AT) as *const [f32; 8]) })
            } else {
                String::new()
            };
            let what = if o == 0 {
                "made over: unknown".to_string()
            } else if o & OWNER_AT != 0 {
                let at = (o & !OWNER_AT) as u64;
                format!("made at game address {at:#x}, home {}; stream: {}", mem::home(at).map_or("none".into(), |h| format!("{:p} +{:#x}", h.resource.as_raw(), h.offset)), fill_report(at))
            } else if kind_of(o as *mut c_void) == Some(Kind::Resource) {
                let r = pre_resource(o as *mut c_void);
                let at = r.at.load(Relaxed);
                format!("made over game resource {o:#x} (real {:p}, at {at:#x}, made by stream {}, layout {}); stream: {}", real_of(o as *mut c_void), r.streamed.load(Relaxed), r.layout.load(Relaxed) as i64 - 1, if at == 0 { "(no game address)".into() } else { fill_report(at) })
            } else {
                format!("made over {o:#x} (not a resource)")
            };
            host::log!("gfx: views of pipeline {n}: root table {root} entry {k}: facts {f:?}; {what}{words}");
        }
    }
}

/// A draw on a list whose topology is the rect list: draw.rs logs and counts it.
fn rect_draw(list: *mut c_void, first: u32, indexed: bool) {
    let lp = pre_list(list);
    let st = lp.draw.lock().unwrap();
    if st.rect {
        let p = lp.pipeline.load(Relaxed);
        draw::rect_draw(&st, if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) }, first, indexed);
    }
}

fn label(list: *mut c_void, compute: bool) {
    if !cfg!(debug_assertions) {
        return;
    }
    let p = pre_list(list);
    let pipeline = p.pipeline.load(Relaxed);
    let root = if compute { p.compute_root.load(Relaxed) } else { p.graphics_root.load(Relaxed) };
    // A marker where the pipeline or root signature changes (a removal report still names the
    // pipeline; a marker per draw cost the diag build a string and a driver call each).
    let key = pipeline as usize ^ (root as usize).rotate_left(32);
    if p.marked.swap(key, Relaxed) == key {
        return;
    }
    let n = if pipeline.is_null() { 0 } else { pre_pipeline(pipeline).number.load(Relaxed) };
    let text = format!("game pipeline {n}, root signature {:016x}\0", root_key(root));
    unsafe {
        let (v, r) = pc::<List>(list);
        (v.SetMarker)(r, 1, text.as_ptr() as *const c_void, text.len() as u32)
    }
}

/// Before a draw: the converted vertex programs' constants (draw.rs), when the signature has them.
fn draw_constants(list: *mut c_void, s2: u32, v0_bias: u32) {
    let _part = part(203, "part draw constants");
    if engine::on() {
        return engine_apply(list, false);
    }
    let lp = pre_list(list);
    let Some(i) = root_info(lp.graphics_root.load(Relaxed)).and_then(|r| r.draw) else { return };
    let at = draw::constants(list, &mut lp.draw.lock().unwrap(), s2, v0_bias);
    if let Some(at) = at {
        unsafe {
            let (v, r) = pc::<List>(list);
            (v.SetGraphicsRootConstantBufferView)(r, i, at)
        }
    }
}

static FADED_SOLID: host::Counter = host::Counter::new("gfx: engine draws with a screen-door mask drawn solid (their pixel program has no fade form, or the pipeline none)");
static DISPATCH_PARTS: host::Counter = host::Counter::new("gfx: engine dispatch parts past the first (dispatches of more than 65,535 groups in x)");
static ENGINE_NO_LAYOUT: host::Counter = host::Counter::new("gfx: engine-run draws with a pipeline not made from engine programs (its root arguments not set)");
static ENGINE_ROOT_CBVS_OFF256: host::Counter = host::Counter::new("gfx: engine root constant buffers off the 256-byte line (bound at the sink: zeros)");

/// An engine run's draw or dispatch: the pipeline's engine root signature, user data, slot table
/// and root views on the PC list, from the title's root arguments kept for the list.
fn engine_apply(list: *mut c_void, compute: bool) {
    let _part = part_sampled(200, "part engine_apply");
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    let Some(pp) = try_pre_pipeline(p) else {
        ENGINE_NO_LAYOUT.hit();
        return;
    };
    let Some(made) = pp.made() else {
        ENGINE_NO_LAYOUT.hit();
        return;
    };
    let Some((root, layout)) = made.engine.as_ref() else {
        ENGINE_NO_LAYOUT.hit();
        return;
    };
    // A draw with a screen-door mask (slot 142): the pipeline's fade form on the PC list (lane
    // D's quad-mask pixel programs), the plain one again after.
    // A DispatchX with a partial last group: the bounded form's root and layout (list_dispatch_x
    // set its pipeline).
    let bounded = compute && lp.ceng_bounded.load(Relaxed);
    let (root, layout) = match bounded.then(|| made.bounded.as_ref().and_then(|b| b.pipeline())).flatten() {
        Some((_, r, l)) => (r, l),
        None => (root, layout),
    };
    let fade = if compute { 0 } else { lp.fade.load(Relaxed) };
    let (root, layout) = match (fade != 0).then(|| made.fade_form.as_ref().and_then(|f| f.pipeline().map(|q| (f, q)))).flatten() {
        Some((f, q)) => {
            if !lp.fade_on.swap(true, Relaxed) {
                unsafe {
                    let (v, r) = pc::<List>(list);
                    (v.SetPipelineState)(r, q.as_raw());
                }
            }
            (&f.root, &f.layout)
        }
        None => {
            if fade != 0 && FADED_SOLID.hit() <= 16 {
                // Which passes: their programs (the next run names them from the cache index).
                host::log!("gfx: a screen-door draw drawn solid: pipeline {p:p} ({}): {}", made.programs.as_deref().unwrap_or("-"), if made.fade_form.is_some() { "its fade form has no pipeline" } else { "its pixel program has no fade form" });
                // Why (lane S, round 3d): no fade form at all (the translator refused the pixel
                // program's, e.g. one without SV_Position: quadmask.tsv), or one Direct3D 12 refused.
                host::log!("gfx: a draw with screen-door mask {fade:#x} drawn solid: pipeline {p:p} (game key {:?}), {}", pp.game_key(), if made.fade_form.is_some() { "its fade form was refused" } else { "it has no fade form" });
            }
            if lp.fade_on.swap(false, Relaxed) {
                // Back to the pipeline, or its variant in the bound target formats.
                let v = lp.variant.load(Relaxed);
                unsafe {
                    let (vt, r) = pc::<List>(list);
                    (vt.SetPipelineState)(r, if v.is_null() { real_of(p) } else { v });
                }
            }
            (root, layout)
        }
    };
    let mut st = if compute { &lp.ceng } else { &lp.eng }.lock().unwrap();
    st.quad_mask = !fade;
    st.fp16 = made.fp16;
    st.program = (pp.number.load(Relaxed) & ((1 << 30) - 1)) as u32;
    st.list = list as usize;
    let a = engine::before_draw_in_place(&mut st, root, layout);
    if !compute && texdump::on() {
        texdump::on_draw(list, pp.number.load(Relaxed), &st.user_buf);
    }
    let _part_d3d = part_sampled(213, "part engine: d3d12 roots");
    unsafe {
        let (v, r) = pc::<List>(list);
        let (sig, consts, cbv, srv, uav) = if compute {
            (v.SetComputeRootSignature, v.SetComputeRoot32BitConstants, v.SetComputeRootConstantBufferView, v.SetComputeRootShaderResourceView, v.SetComputeRootUnorderedAccessView)
        } else {
            (v.SetGraphicsRootSignature, v.SetGraphicsRoot32BitConstants, v.SetGraphicsRootConstantBufferView, v.SetGraphicsRootShaderResourceView, v.SetGraphicsRootUnorderedAccessView)
        };
        if !a.root_raw.is_null() {
            sig(r, a.root_raw);
        }
        for (ui, (i, vals)) in st.user_buf.iter().enumerate() {
            if ui >= 64 || (a.user_dirty >> ui) & 1 != 0 {
                consts(r, *i, vals.len() as u32, vals.as_ptr() as *const c_void, 0);
            }
        }
        if let Some((i, va)) = a.slots {
            srv(r, i, va);
        }
        if let Some((dp, dv, fp, fv)) = a.memory {
            srv(r, dp, dv);
            uav(r, fp, fv);
        }
        if let Some((i, va)) = a.rt {
            srv(r, i, va);
        }
        if let Some((i, va)) = a.remainders {
            srv(r, i, va);
        }
        for (vi, &(_, i, kind, addr, gpu, _)) in st.views_buf.iter().enumerate() {
            if kind == 2 && addr != 0 {
                writers::note_list_window_write(r, addr);
            }
            if vi < 64 && (a.views_dirty >> vi) & 1 == 0 {
                continue;
            }
            match kind {
                0 if gpu % 256 != 0 => {
                    // Never left unset (a root view has no bounds): the sink's zeros.
                    off_256("an engine root constant buffer", addr, gpu, &ENGINE_ROOT_CBVS_OFF256);
                    cbv(r, i, sink_va());
                }
                0 => cbv(r, i, gpu),
                1 => srv(r, i, gpu),
                _ => uav(r, i, gpu),
            }
        }
    }
}

/// A game address the card reads (index and vertex buffers): its home's card address.
static IA_HOME_AT_ZERO: host::Counter = host::Counter::new("gfx: index or vertex buffers whose home's card address is 0 (bound to the sink buffer; mem's home has no card resource there)");
static IA_AT_ZERO: host::Counter = host::Counter::new("gfx: index or vertex buffers the game binds at address 0 with bytes (bound to the sink buffer: Direct3D refuses address 0 with a size, error 725, and the card reads address 0)");

/// An index or vertex buffer view's (card address, bytes) for the game's (address, bytes).
/// Address 0 with no bytes stays the empty view. Address 0 with bytes (error 725: the card reads
/// from card address 0 and faults or hangs, run m1) and an address with no home are the sink
/// buffer, the view no larger than the sink (Direct3D bounds the reads by the view's size, so a
/// larger one would read past it).
pub(crate) fn card_range(addr: u64, bytes: u64) -> (u64, u64) {
    card_range_for_list(0, false, addr, bytes)
}

fn card_range_for_list(list_id: usize, allow_dynamic: bool, addr: u64, bytes: u64) -> (u64, u64) {
    if addr == 0 {
        if bytes == 0 {
            return (0, 0);
        }
        if IA_AT_ZERO.hit() <= 8 {
            host::log!("gfx: an index or vertex buffer bound at address 0 with {bytes} bytes: bound to the sink buffer");
        }
        return (sink_va(), bytes.min(SINK));
    }
    if let Some(gpu) = mem::coherent_vb_ib_gpu(list_id, allow_dynamic, addr, bytes) {
        return (gpu, bytes);
    }
    // mem's address-only lookup (lane B a61ffca): no resource clone or driver call per bind; the
    // view's size counts the bytes the card reads over the bus when the home is PC memory.
    match mem::gpu_at(addr, mem::Access::Read, bytes) {
        Some((gpu, _)) if gpu != 0 => (gpu, bytes),
        Some(_) => {
            // A home whose card address is 0 (its card resource not there): the same error 725.
            if IA_HOME_AT_ZERO.hit() <= 8 {
                // The home: its resource's shape and where the address falls in it (a texture's
                // range rounded up to pages, or memory the game uses both ways).
                let home = mem::home(addr).map(|h| {
                    let d = unsafe { h.resource.GetDesc() };
                    format!("its home a {} {}x{}x{} format {} flags {:#x}, the address at byte {} of it, {} bytes contiguous", if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { "buffer" } else { "texture" }, d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.Flags.0, h.offset, h.contiguous)
                });
                host::log!("gfx: a buffer bound at game address {addr:#x} ({bytes} bytes) has a home at card address 0 ({}; {}): bound to the sink buffer", mem::describe(addr as usize), home.unwrap_or_default());
            }
            (sink_va(), bytes.min(SINK))
        }
        None => {
            if host::go_on("gfx: an index or vertex buffer at an address with no home (bound to the sink buffer)") {
                host::log!("gfx: a buffer bound at {addr:#x} has no home");
            }
            (sink_va(), bytes.min(SINK))
        }
    }
}

/// Like `card_range_for_list`, and also returns the backing real `ID3D12Resource*` when the home
/// is a buffer so `list_index_buffer` can record `bound_ib` for draw-time
/// `states::read(..., INDEX_BUFFER)`.
/// Note: D3D12 does NOT access or promote a buffer at `IASetIndexBuffer` alone — only when an
/// indexed draw (`DrawIndexedInstanced` / `ExecuteIndirect(DrawIndexed)`) executes.
fn card_range_with_resource(list_id: usize, allow_dynamic: bool, addr: u64, bytes: u64) -> (u64, u64, *mut c_void) {
    if addr == 0 {
        let (a, n) = card_range(0, bytes);
        return (a, n, std::ptr::null_mut());
    }
    if let Some(gpu) = mem::coherent_vb_ib_gpu(list_id, allow_dynamic, addr, bytes) {
        return (gpu, bytes, std::ptr::null_mut());
    }
    let home = mem::home_covering_lent(addr, bytes.max(1), mem::Access::Read)
        .or_else(|| mem::home_covering_lent(addr, 1, mem::Access::Read));
    if let Some(h) = home {
        if h.is_buffer() {
            mem::card_reads_lent(&h, bytes, mem::Use::Bind);
            return (h.gpu, bytes, h.resource());
        }
    }
    let (a, n) = card_range(addr, bytes);
    (a, n, std::ptr::null_mut())
}

// exe: C-01#17 (list slots 47, 48 = Direct3D 12's 43, 44)
/// Slot 47, IASetIndexBuffer: the index buffer at its home (input assembly stays real: a
/// DrawIndexed program's vertex index is the raw index).
unsafe extern "system" fn list_index_buffer(this: *mut c_void, v: *const D3D12_INDEX_BUFFER_VIEW) {
    let _ours = crate::ours_sampled(59, "list_index_buffer");
    let allow_dynamic = !pre_list(this).reruns.load(Relaxed);
    let mut ib_res = std::ptr::null_mut();
    let real = (!v.is_null()).then(|| {
        let mut d = unsafe { *v };
        (d.BufferLocation, d.SizeInBytes) = {
            let (a, n, res) = card_range_with_resource(this as usize, allow_dynamic, d.BufferLocation, d.SizeInBytes as u64);
            ib_res = res;
            (a, n as u32)
        };
        d.Format = pcrange::format(d.Format, "an index buffer");
        d
    });
    pre_list(this).bound_ib.store(ib_res as usize, Relaxed);
    unsafe {
        let (vt, r) = pc::<List>(this);
        (vt.IASetIndexBuffer)(r, real.as_ref().map_or(std::ptr::null(), |d| d as *const _))
    }
}
/// Slot 48, IASetVertexBuffers(start, count, views): kept for the draw constants (draw.rs), and
/// bound at their homes for the input layout the stream declares.
unsafe extern "system" fn list_vertex_buffers(this: *mut c_void, start: u32, n: u32, views: *const D3D12_VERTEX_BUFFER_VIEW) {
    let _ours = crate::ours_sampled(60, "list_vertex_buffers");
    let allow_dynamic = !pre_list(this).reruns.load(Relaxed);
    // At most 32 slots (Direct3D 12's): on the stack, no allocation per call.
    let n = n.min(32);
    let mut vs = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
    if !views.is_null() {
        vs[..n as usize].copy_from_slice(unsafe { std::slice::from_raw_parts(views, n as usize) });
    }
    let vs = &mut vs[..n as usize];
    {
        let mut d = pre_list(this).draw.lock().unwrap();
        for (k, v) in vs.iter().enumerate() {
            let slot = start as usize + k;
            if slot < draw::SLOTS {
                d.vbs[slot] = draw::Vb { addr: v.BufferLocation, size: v.SizeInBytes, stride: v.StrideInBytes };
            }
        }
    }
    for v in vs.iter_mut() {
        (v.BufferLocation, v.SizeInBytes) = {
            let (a, n) = card_range_for_list(this as usize, allow_dynamic, v.BufferLocation, v.SizeInBytes as u64);
            (a, n as u32)
        };
    }
    unsafe {
        let (vt, r) = pc::<List>(this);
        (vt.IASetVertexBuffers)(r, start, n, vs.as_ptr())
    }
}

static CURSOR_CHECKS: host::Counter = host::Counter::new("gfx: list draws, dispatches and closes with the packet cursor checked unmoved");

// exe: X-230
/// The game writes root binds straight into a list's own buffer while its write pointer (+0x18)
/// is below its end (+0x30), and calls our table methods only when the buffer is full. Ours stay
/// equal (zero), so every bind takes the method path; this check at each draw, dispatch and close
/// proves the game never wrote in place (a bind written there would be lost without a stop).
fn cursor_unmoved(list: *mut c_void) {
    if let Some((w, e)) = cursor_moved(list as *const u8) {
        if host::go_on("gfx: the game wrote packets into a list in place (its binds are lost)") {
            host::log!("gfx: list packet cursor {w:#x}, end {e:#x}");
        }
    }
    CURSOR_CHECKS.hit();
}
unsafe extern "system" fn list_draw(this: *mut c_void, verts: u32, insts: u32, first: u32, first_inst: u32) {
    let _ours = crate::ours_sampled(61, "list_draw");
    sched::before_work(this);
    trace::note(this, trace::What::Draw { indexed: false }, verts as u64, insts as u64, 0);
    tally(DRAW);
    cursor_unmoved(this);
    if !ready(this) {
        return;
    }
    pre_list(this).twin_state.clear_all_dsw_leaves();
    record_use(this, uses::Use::Draw); // lane H: <run>.pipeline-uses.tsv
    if let Some(l) = lacking(this) {
        return programs::skipped(l, false);
    }
    if first_draws(this, format_args!("draw of {verts} vertices x {insts}")) {
        return;
    }
    passes::call(this, uses::Use::Draw, false); // lane I2
    check_targets(this);
    census(this, format_args!("draw of {verts} vertices x {insts}"));
    draw_constants(this, first, first);
    rect_draw(this, first, false);
    bound_views(this);
    label(this, false);
    unsafe {
        let (v, r) = pc::<List>(this);
        let _part = part(205, "part the driver's draw");
        (v.DrawInstanced)(r, verts, insts, first, first_inst)
    }
}
unsafe extern "system" fn list_draw_indexed(this: *mut c_void, idx: u32, insts: u32, first: u32, base: i32, first_inst: u32) {
    let _ours = crate::ours_sampled(62, "list_draw_indexed");
    sched::before_work(this);
    trace::note(this, trace::What::Draw { indexed: true }, idx as u64, insts as u64, 0);
    tally(DRAW);
    cursor_unmoved(this);
    if !ready(this) {
        return;
    }
    pre_list(this).twin_state.clear_all_dsw_leaves();
    record_use(this, uses::Use::Draw); // lane H: <run>.pipeline-uses.tsv
    if let Some(l) = lacking(this) {
        return programs::skipped(l, false);
    }
    if first_draws(this, format_args!("indexed draw of {idx} x {insts}")) {
        return;
    }
    passes::call(this, uses::Use::Draw, false); // lane I2
    check_targets(this);
    census(this, format_args!("indexed draw of {idx} x {insts}"));
    draw_constants(this, base as u32, 0);
    rect_draw(this, 0, true);
    bound_views(this);
    label(this, false);
    // An indexed draw accesses the currently bound index buffer (promoting from COMMON or
    // requiring a transition out of COPY_DEST when the index buffer lives in a shared single-
    // resource pool). Fed here rather than at IASetIndexBuffer so unbound/undrawn sets never
    // fabricate a promotion and writes between bind and draw still transition cleanly.
    let ib = pre_list(this).bound_ib.load(Relaxed) as *mut c_void;
    if !ib.is_null() {
        states::read(this, ib, D3D12_RESOURCE_STATE_INDEX_BUFFER.0);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        let _part = part(205, "part the driver's draw");
        (v.DrawIndexedInstanced)(r, idx, insts, first, base, first_inst)
    }
}
unsafe extern "system" fn list_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let _ours = crate::ours_sampled(63, "list_dispatch");
    sched::before_work(this);
    trace::note(this, trace::What::Dispatch, x as u64, y as u64, z as u64);
    tally(DISPATCH);
    cursor_unmoved(this);
    if !ready(this) {
        return;
    }
    pre_list(this).twin_state.clear_all_dsw_leaves();
    record_use(this, uses::Use::Dispatch); // lane H: <run>.pipeline-uses.tsv
    if let Some(l) = lacking(this) {
        return programs::skipped(l, true);
    }
    if first_draws(this, format_args!("dispatch {x}x{y}x{z}")) {
        return;
    }
    passes::call(this, uses::Use::Dispatch, false); // lane I2
    passes::groups(this, x as u64 * y as u64 * z as u64);
    census(this, format_args!("dispatch {x}x{y}x{z}"));
    label(this, true);
    // The PC dispatches at most 65,535 groups in each dimension: x runs in parts below (engine
    // runs); y and z, and x elsewhere, are cut there, counted.
    if (y > 65535 || z > 65535 || !engine::on() && x > 65535) && DISPATCH_CUT.hit() <= 4 {
        host::log!("gfx: a dispatch {x}x{y}x{z} past the PC's 65,535 groups a dimension: cut there");
    }
    let (y, z) = (y.min(65535), z.min(65535));
    let x = if engine::on() { x } else { x.min(65535) };
    // Engine runs: the console dispatches any number of groups in x, the PC at most 65,535: a
    // larger dispatch runs in parts, each told its first group (UserKind::GroupBase).
    if engine::on() {
        let lp = pre_list(this);
        if cbwatch::on() {
            cbwatch::dispatch(real_of(lp.pipeline.load(Relaxed)) as usize, &lp.ceng.lock().unwrap());
        }
        crate::watch::dispatching(x, y, z); // lane I2 (diag)
        let mut base = 0;
        loop {
            let n = (x - base).min(65535);
            lp.ceng.lock().unwrap().group_base = base;
            engine_apply(this, true);
            unsafe {
                let (v, r) = pc::<List>(this);
                (v.Dispatch)(r, n, y, z)
            }
            base += n;
            if base >= x {
                return;
            }
            DISPATCH_PARTS.hit();
        }
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.Dispatch)(r, x, y, z)
    }
}
/// List slot 80: DispatchX(x, y, z, flags): a dispatch with the console's flags (the console's
/// wave and ordering hints; the PC dispatch has none), as slot 14 otherwise.
static DISPATCH_CUT: host::Counter = host::Counter::new("gfx: dispatches past the PC's 65,535 groups in a dimension it cannot run in parts (cut there)");
static DISPATCH_X_FLAGS: host::Counter = host::Counter::new("gfx: DispatchX calls with console flags (the PC dispatch has none; counted)");
unsafe extern "system" fn list_dispatch_x(this: *mut c_void, x: u32, y: u32, z: u32, flags: u32) {
    sched::before_work(this);
    if flags != 0 {
        trace::note(this, trace::What::Dispatch, x as u64, y as u64 | (flags as u64) << 32, z as u64);
    }
    if flags != 0 && DISPATCH_X_FLAGS.hit() <= 16 {
        host::log!("gfx: list slot 80: DispatchX {x}x{y}x{z} flags {flags:#x} from {}", host::callers(3));
    }
    // X-699: flag 0x20 (USE_THREAD_DIMENSIONS): the counts are threads; the console launches
    // ceil(n / group size) groups and masks the last group's threads past n.
    // ponytail: the PC runs the last group whole; a bound in the program (lane D) is the full form.
    if flags & 0x20 != 0 {
        // The group size is known once the pipeline is made: waited for first.
        if !ready(this) {
            return;
        }
        let lp = pre_list(this);
        let p = lp.pipeline.load(Relaxed);
        let t = if p.is_null() { 0 } else { pre_pipeline(p).threads.load(Relaxed) };
        let size = [t & 0x1f_ffff, t >> 21 & 0x1f_ffff, t >> 42 & 0x1f_ffff].map(|v| v as u32);
        if size.contains(&0) {
            host::log!("gfx: DispatchX of {x}x{y}x{z} threads with a pipeline of no known group size");
            host::stop!("gfx: a DispatchX in threads on a pipeline whose group size gfx does not know (skipped)", return);
        }
        THREAD_DISPATCHES.hit();
        let partial = x % size[0] != 0 || y % size[1] != 0 || z % size[2] != 0;
        let pp = pre_pipeline(p);
        if partial && PARTIAL_GROUPS.hit() <= 32 {
            host::log!("gfx: DispatchX of {x}x{y}x{z} threads, group {size:?}: a partial last group (pipeline {} [{}])", pp.number.load(Relaxed), pp.made().and_then(|m| m.programs.as_deref()).unwrap_or(""));
        }
        let g = |n: u32, s: u32| n.div_ceil(s);
        // A partial last group in an engine run: lane D's bounded form, whose threads past the
        // counts do nothing (the console masks them); whole groups while it is being made.
        let form = (partial && engine::on()).then(|| pp.made().and_then(|m| m.bounded.as_ref()).and_then(|b| b.pipeline()).map(|f| f.0.as_raw())).flatten();
        if partial && form.is_none() {
            PARTIAL_WHOLE.hit();
        }
        if let Some(q) = form {
            BOUNDED_DISPATCHES.hit();
            unsafe {
                let (v, r) = pc::<List>(this);
                (v.SetPipelineState)(r, q)
            }
        }
        // The counts for the bounded programs (UserKind::DispatchThreads), this dispatch only.
        {
            let mut c = lp.ceng.lock().unwrap();
            c.threads = [x, y, z];
            c.bounded = form.is_some();
        }
        lp.ceng_bounded.store(form.is_some(), Relaxed);
        unsafe { list_dispatch(this, g(x, size[0]), g(y, size[1]), g(z, size[2])) };
        lp.ceng_bounded.store(false, Relaxed);
        {
            let mut c = lp.ceng.lock().unwrap();
            c.threads = [u32::MAX; 3];
            c.bounded = false;
        }
        if form.is_some() {
            unsafe {
                let (v, r) = pc::<List>(this);
                (v.SetPipelineState)(r, lp.pc_pipeline.load(Relaxed))
            }
        }
        return;
    }
    unsafe { list_dispatch(this, x, y, z) }
}

static BOUNDED_DISPATCHES: host::Counter = host::Counter::new("gfx: DispatchX calls in threads with a partial last group run with the program's bounded form (its extra threads do nothing)");
static PARTIAL_WHOLE: host::Counter = host::Counter::new("gfx: DispatchX calls in threads with a partial last group run whole (no bounded form, or not made yet)");
static PARTIAL_GROUPS: host::Counter = host::Counter::new("gfx: DispatchX calls in threads whose last group is partial (the console masks its extra threads; the PC runs them until lane D's bounded form is bound)");
static THREAD_DISPATCHES: host::Counter = host::Counter::new("gfx: DispatchX calls in threads (flag 0x20), made groups of the program's size (the last group runs whole)");

/// List slot 129: DispatchMesh(x, y, z): the mesh path of a draw, the same rules (a mesh pipeline
/// without its programs is skipped and counted, as draws are); lane G owns the mesh programs.
unsafe extern "system" fn list_dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    let _ours = crate::ours_sampled(64, "list_dispatch_mesh");
    sched::before_work(this);
    trace::note(this, trace::What::Mesh, x as u64, y as u64, z as u64);
    tally(MESH);
    cursor_unmoved(this);
    if !ready(this) {
        return;
    }
    // The PC's mesh dispatch: at most 65,535 groups a side and 2^22 in all; past that the card's
    // behaviour is undefined (a hang ends the run). Left out, counted, the first 8 named.
    if x > 65535 || y > 65535 || z > 65535 || x as u64 * y as u64 * z as u64 > 1 << 22 {
        if MESH_OVER.hit() <= 8 {
            let p = pre_list(this).pipeline.load(Relaxed);
            host::log!("gfx: a mesh dispatch of {x}x{y}x{z} groups (over the PC's limits) with pipeline {}", if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) });
        }
        return;
    }
    pre_list(this).twin_state.clear_all_dsw_leaves();
    record_use(this, uses::Use::Mesh); // lane H: <run>.pipeline-uses.tsv
    if let Some(l) = lacking(this) {
        return programs::skipped(l, false);
    }
    if first_draws(this, format_args!("mesh dispatch {x}x{y}x{z}")) {
        return;
    }
    passes::call(this, uses::Use::Mesh, false); // lane I2
    check_targets(this);
    census(this, format_args!("mesh dispatch {x}x{y}x{z}"));
    bound_views(this);
    label(this, false);
    if engine::on() {
        engine_apply(this, false);
    }
    draw_facts(this, format_args!("mesh dispatch {x}x{y}x{z}"));
    if left_out(this) {
        return;
    }
    // gate5q: the card hung in the first DispatchMesh of a depth pass; which pipeline and counts.
    {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.load(Relaxed) < 3000 && SAID.fetch_add(1, Relaxed) < 3000 {
            let p = pre_list(this).pipeline.load(Relaxed);
            host::log!("gfx: mesh dispatch {x}x{y}x{z} on list {this:p}: game pipeline {}", if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) });
        }
    }
    unsafe {
        let (v, r) = pc::<ID3D12GraphicsCommandList6>(this);
        (v.DispatchMesh)(r, x, y, z)
    }
}

/// DIAGNOSTIC ONLY, off unless VICTORY_LEAVE_OUT=<container digest>[,..] is set: the mesh
/// dispatches of pipelines whose stages name one of those containers are left out and counted.
/// It exists to see the rest of a frame past a program that hangs the card (gate5q: the cascade
/// shadows' skinned draw); it is a dropped pass and never a default.
static LEFT_OUT: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static LEFT_OUT_DRAWS: host::Counter = host::Counter::new("gfx: DIAGNOSTIC mesh dispatches left out by VICTORY_LEAVE_OUT (a dropped pass: never a default)");
/// DIAGNOSTIC ONLY, off unless VICTORY_DRAW_FACTS=<container digest>[,..] is set: at each mesh
/// dispatch of a pipeline whose stages name one of those containers, what the draw is given: the
/// groups, the viewport, the colour target formats, each bound table's handle and, for its first
/// eight entries that are buffer views, the title address and the first 160 bytes behind it (a
/// loop bound or count a program reads from a constant buffer is in them). The first 64 draws.
static FACTS_OF: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Real sampler descriptor handles a sampler has been written at (made there, or copied from one
/// that was), kept only with the switch: a sampler heap slot not among them is uninitialised.
static SAMPLER_SLOTS: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
/// Per real depth-stencil view handle: its texture and view as made (kept only with the switch).
static DSV_FACTS: Mutex<Option<std::collections::HashMap<usize, String>>> = Mutex::new(None);
/// Per real depth-stencil view handle: its texture; per texture: its last 6 enhanced barriers as
/// the game gave them and as sent (kept only with the switch).
static DSV_REAL: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);
static BARRIER_FACTS: Mutex<Option<std::collections::HashMap<usize, std::collections::VecDeque<String>>>> = Mutex::new(None);
fn barrier_fact(real: usize, line: String) {
    let mut g = BARRIER_FACTS.lock().unwrap();
    let q = g.get_or_insert_with(Default::default).entry(real).or_default();
    if q.len() == 6 {
        q.pop_front();
    }
    q.push_back(line);
}
fn draw_facts_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_FACTS").is_some())
}
thread_local! {
    /// The depth-stencil view last bound on this thread's list (real handle; 0 none), and the last
    /// depth-stencil clear's (real handle, flags, stencil, rects).
    static LAST_DS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LAST_DS_CLEAR: std::cell::Cell<(usize, i32, u8, u32)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
    /// The graphics root SRV addresses last set on this thread's list, by root parameter.
    static LAST_ROOT_SRVS: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0; 8]) };
}
thread_local! {
    static LAST_VIEWPORT: std::cell::Cell<[f32; 4]> = const { std::cell::Cell::new([0.0; 4]) };
}
fn draw_facts_note(n: u64, stages: &str) {
    static WANT: OnceLock<Vec<String>> = OnceLock::new();
    let want = WANT.get_or_init(|| std::env::var("VICTORY_DRAW_FACTS").map(|v| v.split(',').map(|w| w.trim().to_lowercase()).filter(|w| !w.is_empty()).collect()).unwrap_or_default());
    if want.iter().any(|w| stages.contains(w.as_str())) {
        host::log!("gfx: DIAGNOSTIC pipeline {n} watched by VICTORY_DRAW_FACTS ({stages})");
        FACTS_OF.lock().unwrap().push(n);
    }
}
fn draw_facts(list: *mut c_void, what: std::fmt::Arguments) {
    if !draw_facts_wanted() {
        return;
    }
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    if p.is_null() {
        return;
    }
    let n = pre_pipeline(p).number.load(Relaxed);
    {
        let f = FACTS_OF.lock().unwrap();
        if f.is_empty() || !f.contains(&n) {
            return;
        }
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) >= 400 {
        return;
    }
    host::log!("gfx: DRAW FACTS pipeline {n}: {what} on list {list:p}; viewport {:?}; target formats {:?}", LAST_VIEWPORT.get(), lp.rt_formats());
    let (ds, (ch, cf, cs, cn)) = (LAST_DS.get(), LAST_DS_CLEAR.get());
    host::log!(
        "gfx: DRAW FACTS   depth-stencil view {ds:#x}: {}; last depth-stencil clear on this thread: view {ch:#x}{}, flags {cf:#x} (1 depth, 2 stencil), stencil {cs}, {cn} rects",
        DSV_FACTS.lock().unwrap().as_ref().and_then(|m| m.get(&ds).cloned()).unwrap_or_else(|| "not known".into()),
        if ch == ds { " (the same)" } else { " (ANOTHER)" }
    );
    // Each root view the draw reads: where its bytes are (mem's home), the processor's words at
    // the address now, and (pass times and the census on) the card's own first 12 bytes there,
    // copied by the card right before the draw into the record's last-call ring: the removal or
    // stall report prints them as "indirect call begun by the card ... kind Mesh from <address>".
    for (p, &addr) in LAST_ROOT_SRVS.get().iter().enumerate() {
        if addr == 0 {
            continue;
        }
        let home = mem::home_for(addr, mem::Access::Read);
        let cpu: Vec<u32> = if readable(addr as usize, 20) { (0..5).map(|i| unsafe { std::ptr::read_unaligned((addr as usize + 4 * i) as *const u32) }).collect() } else { Vec::new() };
        host::log!(
            "gfx: DRAW FACTS   root SRV parameter {p} at title address {addr:#x}: {}; the processor's words there {cpu:x?}",
            home.as_ref().map_or("NO HOME".to_string(), |h| format!("home resource {:p} offset {:#x}, card address {:#x}, {} bytes contiguous, {}", h.resource.as_raw(), h.offset, h.gpu, h.contiguous, if h.pc == 0 { "card memory" } else { "PC memory the card reads" }))
        );
        if let Some(h) = home.filter(|h| h.is_buffer() && passes::times_on()) {
            states::read(list, h.resource.as_raw(), D3D12_RESOURCE_STATE_COPY_SOURCE.0);
            let _ = passes::with_open(list, |rec| {
                let (v, r) = unsafe { pc::<List>(list) };
                rec.last_call(list, v, r, indirect::Shape::Mesh, addr as usize, h.resource.as_raw(), h.offset, 12);
            });
        }
    }
    if let Some(real) = DSV_REAL.lock().unwrap().as_ref().and_then(|m| m.get(&ds).copied()) {
        for l in BARRIER_FACTS.lock().unwrap().as_ref().and_then(|m| m.get(&real)).into_iter().flatten() {
            host::log!("gfx: DRAW FACTS     its texture's barrier: {l}");
        }
    }
    for (t, h) in pre_list(list).tables.iter().enumerate() {
        let h = h.load(Relaxed);
        if h == 0 {
            continue;
        }
        host::log!("gfx: DRAW FACTS   table {t} at game handle {h:#x}");
        for e in 0..8usize {
            let va = views::address(h as usize + 32 * e);
            if va == 0 {
                continue;
            }
            let words: Vec<u32> = if readable(va as usize, 160) { (0..40).map(|i| unsafe { std::ptr::read_unaligned((va as usize + 4 * i) as *const u32) }).collect() } else { Vec::new() };
            host::log!("gfx: DRAW FACTS     entry {e}: title address {va:#x}{}, dwords {words:x?}", match mem::outer_filled(va) { Some(true) => " (a streaming-window tile WITH card memory)", Some(false) => " (A STREAMING-WINDOW TILE WITH NO CARD MEMORY)", None => "" });
            // Slot numbers the buffer names (a word under 2^21 with an address pair after it, placed
            // or all ones: the console's record of a texture picked by index): what gfx holds there.
            if let Some(v) = views::get() {
                // The game's shader-visible sampler heap: a record's word before the slot is the
                // sampler it is read with (the bake's pixel program picks it from the heap).
                let samplers = unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&SAMPLERS.load(Acquire)) }.map(|h| (unsafe { h.GetCPUDescriptorHandleForHeapStart() }.ptr, unsafe { h.GetDesc() }.NumDescriptors as usize));
                let sampler_step = device().map_or(0, |d| unsafe { d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) } as usize);
                {
                    static ONCE: AtomicU32 = AtomicU32::new(0);
                    if let (Some((base, n)), true) = (samplers, ONCE.fetch_add(1, Relaxed) < 3) {
                        let g = SAMPLER_SLOTS.lock().unwrap();
                        let written: Vec<usize> = (0..n).filter(|i| g.as_ref().is_some_and(|m| m.contains(&(base + i * sampler_step)))).collect();
                        host::log!("gfx: DRAW FACTS       the visible sampler heap's slots a sampler was written at ({} of {n}; {} handles tracked in all): {written:?}", written.len(), g.as_ref().map_or(0, |m| m.len()));
                    }
                }
                for w in words.windows(4) {
                    let (sampler, slot, lo, hi) = (w[0] as usize, w[1] as usize, w[2], w[3]);
                    if slot >= 0x100 && slot < 1 << 21 && sampler < 2048 && views::written(v.base() + 32 * slot) == Some(true) {
                        if let Some((base, n)) = samplers {
                            let made = SAMPLER_SLOTS.lock().unwrap().as_ref().is_some_and(|m| m.contains(&(base + sampler * sampler_step)));
                            // The game's own record at that slot (its heap handles are its memory: 16 bytes a sampler).
                            let game = heap_by_real_start(base).map(|(s, step)| (s + sampler * step, step));
                            let rec: Vec<u32> = game.filter(|&(at, _)| sampler < n && readable(at, 16)).map_or(Vec::new(), |(at, _)| (0..4).map(|i| unsafe { std::ptr::read_unaligned((at + 4 * i) as *const u32) }).collect());
                            host::log!("gfx: DRAW FACTS       sampler {sampler:#x} (with slot {slot:#x}) of the visible sampler heap's {n}: {}; the game's record there (step {:?}): {rec:x?}", if sampler >= n { "PAST THE HEAP" } else if made { "a sampler was written there" } else { "NO SAMPLER WAS EVER WRITTEN THERE (uninitialised on the PC)" }, game.map(|g| g.1));
                        }
                    }
                    let unplaced = lo == u32::MAX && hi == u32::MAX;
                    // (a record is: a small word, the slot, two words; the slot is taken as one
                    // where gfx has a written view of its own there)
                    if slot < 0x100 || slot >= 1 << 21 || views::written(v.base() + 32 * slot) != Some(true) {
                        continue;
                    }
                    let game = v.base() + 32 * slot;
                    let owner = views::owner(game);
                    // (the owner is a number kept for the log: it may be gone, so it is not read)
                    host::log!(
                        "gfx: DRAW FACTS       slot {slot:#x} (the buffer names address {:#x}{}): host slot {:#x}, written {:?}, its own view {:?}, view dimension {:?}, view's title address {:#x}, made over {}; {}",
                        (hi as u64) << 32 | lo as u64,
                        if unplaced { ", not placed" } else { "" },
                        views::host_slot_of(slot).unwrap_or(u32::MAX),
                        views::written(game),
                        views::holds_own(game),
                        views::dim(game),
                        views::address(game),
                        if owner == 0 { "nothing known".to_string() } else { format!("{owner:#x}") },
                        match v.host_cpu(game).and_then(|h| viewcache::live::of(h.ptr)) {
                            Some((0, when, _)) => format!("its view is a null view (made at present {when})"),
                            Some((res, when, true)) => format!("ITS VIEW'S RESOURCE {res:#x} IS DESTROYED (the view was made at present {when})"),
                            Some((res, when, false)) => format!("its view's resource {res:#x} is alive (made at present {when})"),
                            None => "no view recorded at its handle".to_string(),
                        }
                    );
                }
            }
        }
    }
}

pub(crate) fn leave_out_note(n: u64, stages: &str) {
    draw_facts_note(n, stages);
    texdump::note_pipeline(n, stages);
    static WANT: OnceLock<Vec<String>> = OnceLock::new();
    let want = WANT.get_or_init(|| std::env::var("VICTORY_LEAVE_OUT").map(|v| v.split(',').map(|w| w.trim().to_lowercase()).filter(|w| !w.is_empty()).collect()).unwrap_or_default());
    if want.iter().any(|w| stages.contains(w.as_str())) {
        host::log!("gfx: DIAGNOSTIC pipeline {n} left out by VICTORY_LEAVE_OUT ({stages})");
        LEFT_OUT.lock().unwrap().push(n);
    }
}
fn leave_out_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LEAVE_OUT").is_some_and(|v| !v.is_empty()))
}
fn left_out(list: *mut c_void) -> bool {
    if !leave_out_wanted() {
        return false;
    }
    let lp = pre_list(list);
    let p = lp.pipeline.load(Relaxed);
    if p.is_null() {
        return false;
    }
    let n = pre_pipeline(p).number.load(Relaxed);
    let mut out = LEFT_OUT.lock().unwrap().contains(&n);
    // `VICTORY_LEAVE_OUT_WHEN=targets|notargets`: only those of its draws with (without) a colour
    // target bound (a pass's stencil or depth half apart from its colour half).
    if out {
        static WHEN: OnceLock<Option<bool>> = OnceLock::new();
        if let Some(with) = *WHEN.get_or_init(|| match std::env::var("VICTORY_LEAVE_OUT_WHEN").as_deref() {
            Ok("targets") => Some(true),
            Ok("notargets") => Some(false),
            _ => None,
        }) {
            out = (lp.rt_formats() != [0; 8]) == with;
        }
    }
    if out {
        LEFT_OUT_DRAWS.hit();
    }
    out
}

static TIMESTAMP_BEGINS: host::Counter = host::Counter::new("gfx: BeginQuery of a timestamp (nothing to begin; left out)");
/// List slot 28: BeginQuery(query heap, type, index), Direct3D 12's shape at the console's place.
unsafe extern "system" fn list_begin_query(this: *mut c_void, heap: *mut c_void, ty: D3D12_QUERY_TYPE, i: u32) {
    let _ours = crate::ours_at(65, "list_begin_query");
    // A timestamp has no begin (Direct3D 12 refuses one): nothing, as on the console (X-670: the
    // game's heaps are occlusion or timestamp; only occlusion begins).
    let Some(ty) = pcrange::query_type(ty) else { return };
    if ty == D3D12_QUERY_TYPE_TIMESTAMP {
        TIMESTAMP_BEGINS.hit();
        return;
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 8) {
        host::log!("gfx: list slot 28: begin query {i} of type {} in heap {heap:p} on list {this:p}", ty.0);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.BeginQuery)(r, real_of(heap), ty, i)
    }
}

/// List slots 37/38: Set{Compute,Graphics}Root32BitConstant(index, value, offset); parameters keep their indices (roots.rs).
unsafe extern "system" fn list_compute_constant(this: *mut c_void, i: u32, value: u32, off: u32) {
    let _ours = crate::ours_sampled(66, "list_compute_constant");
    trace::note(this, trace::What::Constants { compute: true }, i as u64 | (off as u64) << 8 | 1 << 16, value as u64, 0);
    if engine::on() {
        return pre_list(this).ceng.lock().unwrap().constants(i, 1, &value, off);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetComputeRoot32BitConstant)(r, i, value, off)
    }
}
unsafe extern "system" fn list_graphics_constant(this: *mut c_void, i: u32, value: u32, off: u32) {
    let _ours = crate::ours_sampled(67, "list_graphics_constant");
    trace::note(this, trace::What::Constants { compute: false }, i as u64 | (off as u64) << 8 | 1 << 16, value as u64, 0);
    if engine::on() {
        return pre_list(this).eng.lock().unwrap().constants(i, 1, &value, off);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetGraphicsRoot32BitConstant)(r, i, value, off)
    }
}

/// List slot 62: CopyMemoryToMemoryX(destination, source, bytes, flags): a copy between two game
/// GPU addresses, on the card in the list's order, from the source's home to the destination's
/// (the texture readback helper copies into a processor buffer this way, then waits on its fence).
/// Both must be buffers whose homes hold the whole copy: anything else is a named stop.
static OTHER_SHAPE: host::Counter = host::Counter::new("gfx: textures made at an address holding another texture (of another shape or format, or the game's own made earlier by gfx): a resource of their own");
static TEXTURE_SOURCE_COPIES: host::Counter = host::Counter::new("gfx: memory copies out of a texture's home into a buffer, NOT copied (list slot 62: the readback gets stale bytes)");
static MEMORY_COPIES: host::Counter = host::Counter::new("gfx: memory-to-memory copies between game addresses (list slot 62)");
static TEXTURE_BYTES_COPIES: host::Counter = host::Counter::new("gfx: memory copies out of a texture's home (from the game's bytes under it)");
unsafe extern "system" fn list_copy_memory(this: *mut c_void, dst: u64, src: u64, bytes: u64, flags: u32) {
    let _ours = crate::ours_at(68, "list_copy_memory");
    if bytes == 0 {
        return;
    }
    sched::before_work(this);
    rangewatch::before(this, "copy"); // lane I2 (diag)
    // Out of a texture gfx made at that address (one the card writes, PC layout): its card bytes
    // read back in list order (`copy_outs_then`) into the game's memory, then to the destination,
    // a processor address (mem's homes there are that memory).
    let tex = mem::home_for(src, mem::Access::Read).filter(|h| !h.is_buffer()).and_then(|h| texture_at(src, h.resource.as_raw()));
    if let Some(o) = tex.filter(|&o| !pre_resource(o).streamed.load(Relaxed)) {
        if COPIES_OUT.hit() <= 4 {
            let at = pre_resource(o).at.load(Relaxed);
            host::log!("gfx: list slot 62: {bytes} bytes out of the texture at {at:#x} (+{:#x}) -> {dst:#x}: read back in list order", src - at);
        }
        bufwrites::record(dst, bytes, bufwrites::KIND_BUFFER_COPY);
        let c = CopyOut::new(o, src, dst, bytes);
        pre_list(this).copy_outs.lock().unwrap().push((0, c));
        return;
    }
    // A source in a texture's home (a streamed texture, PC layout on the card) is read as the
    // game's own bytes: the memory under the texture (the streaming pool's pages, opened for the
    // card), copied at the list's place as the console does (gate4r: the game reads 16 KiB of a
    // texture back into a processor buffer).
    let s = mem::home_for(src, mem::Access::Read).and_then(|h| {
        if h.is_buffer() {
            return Some(h);
        }
        TEXTURE_BYTES_COPIES.hit();
        mem::home_covering(src, bytes, mem::Access::Read)
    });
    let (Some(d), Some(s)) = (
        mem::home_covering(dst, bytes, mem::Access::Write)
            .or_else(|| mem::home_for(dst, mem::Access::Write)),
        s,
    ) else {
        host::log!("gfx: list slot 62: copy of {bytes} bytes {src:#x} -> {dst:#x} (flags {flags:#x}): an address with no home");
        host::stop!("gfx: a memory copy between game addresses with no home (skipped)", return);
    };
    mem::card_reads(&s, bytes, mem::Use::Bind);
    mem::card_reads(&d, bytes, mem::Use::Bind);
    // A source that is a texture's home (the game reads a streamed texture's bytes back into a
    // processor buffer, gate4r): the texture on the card is in the PC layout, so the bytes must
    // come from the game's own pages.
    // A texture gfx knows at that address: read back in list order (`copy_outs_then`), as the
    // console's copy reads the card's bytes there.
    // ponytail: otherwise not copied (the destination keeps what it held), counted.
    if d.gpu != 0 && d.contiguous >= bytes && s.gpu == 0 {
        if TEXTURE_SOURCE_COPIES.hit() <= 4 {
            host::log!("gfx: list slot 62: copy of {bytes} bytes {src:#x} -> {dst:#x} from a texture's home: not copied (counted)");
        }
        return;
    }
    if d.gpu == 0 || s.gpu == 0 || d.contiguous < bytes || s.contiguous < bytes {
        host::log!("gfx: list slot 62: copy of {bytes} bytes {src:#x} -> {dst:#x}: homes (buffer, bytes left) dst ({}, {}) src ({}, {})", d.gpu != 0, d.contiguous, s.gpu != 0, s.contiguous);
        host::stop!("gfx: a memory copy whose source or destination is not one buffer for the whole copy (skipped)", return);
    }
    if MEMORY_COPIES.hit() <= 8 {
        host::log!("gfx: list slot 62: {bytes} bytes {src:#x} -> {dst:#x} (flags {flags:#x})");
    }
    bufwrites::record(dst, bytes, bufwrites::KIND_BUFFER_COPY);
    unsafe {
        let (v, r) = pc::<List>(this);
        writers::touch(r, d.resource.as_raw());
        (v.CopyBufferRegion)(r, d.resource.as_raw(), d.offset, s.resource.as_raw(), s.offset, bytes)
    }
}

/// List slot 148: AllocateFromCommandAllocatorX(bytes, alignment): memory the list owns until its
/// next reset, written by the processor and read by the card at the same address (the game's
/// acceleration-structure builder puts its instance records there). Ours: upload buffers of the
/// list's, mapped, each registered as the home of its own processor address; the next reset
/// forgets the homes and gives the buffers to the deferred release. Null on a bad alignment or
/// a refused buffer, as the console's.
const UPLOAD_CHUNK: usize = 1 << 20;
static LIST_UPLOADS: host::Counter = host::Counter::new("gfx: list-owned upload allocations (list slot 148)");
unsafe extern "system" fn list_allocate(this: *mut c_void, bytes: u32, align: u32) -> *mut u8 {
    let _ours = crate::ours_at(69, "list_allocate");
    let align = (align as usize).max(16);
    if !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let size = bytes as usize;
    let mut u = pre_list(this).uploads.lock().unwrap();
    let fits = |c: &(usize, usize, ID3D12Resource), used: usize| {
        let at = (c.0 + used).next_multiple_of(align);
        (at + size <= c.0 + c.1).then_some(at)
    };
    let at = match u.0.last().and_then(|c| fits(c, u.1)) {
        Some(at) => at,
        None => {
            let len = (size + align).max(UPLOAD_CHUNK).next_multiple_of(1 << 16);
            let Some(dev) = device() else { return std::ptr::null_mut() };
            let (props, init_state, gpu_upload) = mem::gpu_upload_heap(&dev);
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: len as u64, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if gpu_upload { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            let made = unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, init_state, None, &mut r) };
            let Some(r) = made.ok().and(r) else {
                host::log!("gfx: list slot 148: an upload buffer of {len} bytes refused");
                return std::ptr::null_mut();
            };
            let mut p = std::ptr::null_mut();
            if unsafe { r.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p)) }.is_err() {
                return std::ptr::null_mut();
            }
            let base = p as usize;
            mem::set_home(base, len, &r, 0);
            u.0.push((base, len, r));
            u.1 = 0;
            fits(u.0.last().unwrap(), 0).unwrap()
        }
    };
    let c = u.0.last().unwrap().0;
    u.1 = at + size - c;
    LIST_UPLOADS.hit();
    at as *mut u8
}

/// At a list's reset: its uploads' homes forgotten, their buffers released once the card is past
/// the list's last recording.
fn uploads_reset(list: *mut c_void) {
    let gone = std::mem::take(&mut pre_list(list).uploads.lock().unwrap().0);
    for (base, len, _) in &gone {
        mem::clear_home(*base, *len);
    }
    release_after_recorded(gone.into_iter().map(|c| c.2).collect());
}

// exe: X-439, X-462 (LIST-SLOTS.md)
/// List slot 29: EndQuery(query heap, type, index), Direct3D 12's shape at the console's place.
unsafe extern "system" fn list_end_query(this: *mut c_void, heap: *mut c_void, ty: D3D12_QUERY_TYPE, i: u32) {
    let _ours = crate::ours_at(70, "list_end_query");
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 32) {
        host::log!("gfx: list slot 29: end query {i} of type {} in heap {heap:p} on list {this:p}", ty.0);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        let Some(ty) = pcrange::query_type(ty) else { return };
        (v.EndQuery)(r, real_of(heap), ty, i)
    }
}
// exe: X-462
/// List slot 30: ResolveQueryData(heap, type, start, count, destination, offset); the destination
/// may be one of the game's split buffers (its part at the offset).
unsafe extern "system" fn list_resolve_query(this: *mut c_void, heap: *mut c_void, ty: D3D12_QUERY_TYPE, start: u32, n: u32, dst: *mut c_void, off: u64) {
    let _ours = crate::ours_at(71, "list_resolve_query");
    sched::before_work(this);
    let (d, doff, left) = part_at(dst, off);
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if first(&N, 32) {
        let dd = unsafe { ID3D12Resource::from_raw_borrowed(&d) }.map(|r| {
            let mut hp = D3D12_HEAP_PROPERTIES::default();
            let _ = unsafe { r.GetHeapProperties(Some(&mut hp), None) };
            (unsafe { r.GetDesc() }.Width, hp.Type.0, hp.CPUPageProperty.0, hp.MemoryPoolPreference.0)
        });
        host::log!("gfx: list slot 30: resolve queries {start}..+{n} of type {} in heap {heap:p} on list {this:p} to {dst:p}+{off:#x} (real +{doff:#x}; width, heap type, page, pool {dd:?})", ty.0);
    }
    let n = if left < n as u64 * 8 {
        host::stop!("gfx: query data resolved across a split buffer's parts (the part's share resolved)", (left / 8) as u32)
    } else {
        n
    };
    if n == 0 {
        return;
    }
    if !dst.is_null() && kind_of(dst) == Some(Kind::Resource) {
        let dst_va = pre_resource(dst).at.load(Relaxed);
        if dst_va != 0 {
            bufwrites::record(dst_va + off, n as u64 * 8, bufwrites::KIND_QUERY_RESOLVE);
        }
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        let Some(ty) = pcrange::query_type(ty) else { return };
        writers::touch(r, d);
        states::write(this, d, D3D12_RESOURCE_STATE_COPY_DEST.0);
        (v.ResolveQueryData)(r, real_of(heap), ty, start, n, d, doff);
    }
}
// exe: X-462
/// List slots 39/40: Set{Compute,Graphics}Root32BitConstants(index, count, values, offset). The
/// game's parameters keep their indices (gfx's own come after them, roots.rs).
unsafe extern "system" fn list_compute_constants(this: *mut c_void, i: u32, n: u32, src: *const c_void, off: u32) {
    let _ours = crate::ours_sampled(72, "list_compute_constants");
    if cfg!(debug_assertions) {
        let (b, c) = trace::words(src as *const u32, n);
        trace::note(this, trace::What::Constants { compute: true }, i as u64 | (off as u64) << 8 | (n as u64) << 16, b, c);
    }
    if engine::on() {
        return pre_list(this).ceng.lock().unwrap().constants(i, n, src as *const u32, off);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetComputeRoot32BitConstants)(r, i, n, src, off)
    }
}
unsafe extern "system" fn list_graphics_constants(this: *mut c_void, i: u32, n: u32, src: *const c_void, off: u32) {
    let _ours = crate::ours_sampled(73, "list_graphics_constants");
    if cfg!(debug_assertions) {
        let (b, c) = trace::words(src as *const u32, n);
        trace::note(this, trace::What::Constants { compute: false }, i as u64 | (off as u64) << 8 | (n as u64) << 16, b, c);
    }
    if engine::on() {
        return pre_list(this).eng.lock().unwrap().constants(i, n, src as *const u32, off);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetGraphicsRoot32BitConstants)(r, i, n, src, off)
    }
}
// exe: X-462
/// List slot 70: OMSetDepthBounds(min, max) (ID3D12GraphicsCommandList1).
static INVERTED_BOUNDS: host::Counter = host::Counter::new("gfx: depth bounds with min above max (the console passes no pixel; sent as the zero-width range at max)");
// exe: X-649 (the console writes the pair raw; the PC needs 0 <= min <= max <= 1)
unsafe extern "system" fn list_depth_bounds(this: *mut c_void, min: f32, max: f32) {
    let _ours = crate::ours_at(74, "list_depth_bounds");
    let (mut min, max) = (min.clamp(0.0, 1.0), max.clamp(0.0, 1.0));
    if min > max {
        INVERTED_BOUNDS.hit();
        min = max;
    }
    match unsafe { typed::<List>(this) }.cast::<ID3D12GraphicsCommandList1>() {
        Ok(l) => unsafe { l.OMSetDepthBounds(min, max) },
        Err(_) => host::stop!("gfx: depth bounds on a list without ID3D12GraphicsCommandList1", ()),
    }
}

// exe: X-521, X-522
/// List slot 126: RSSetShadingRate(rate, two u32 combiners) (ID3D12GraphicsCommandList5); the
/// game's values are Direct3D 12's (1X1 0, 1X2 1, 2X1 4, 2X2 5, 4X4 10).
unsafe extern "system" fn list_shading_rate(this: *mut c_void, rate: D3D12_SHADING_RATE, combiners: *const D3D12_SHADING_RATE_COMBINER) {
    let _ours = crate::ours_at(75, "list_shading_rate");
    SHADING_RATES.hit();
    match unsafe { typed::<List>(this) }.cast::<ID3D12GraphicsCommandList5>() {
        Ok(l) => unsafe { l.RSSetShadingRate(rate, (!combiners.is_null()).then_some(combiners)) },
        Err(_) => host::stop!("gfx: a shading rate on a list without ID3D12GraphicsCommandList5", ()),
    }
}
/// List slot 127: RSSetShadingRateImage(resource or NULL).
unsafe extern "system" fn list_shading_rate_image(this: *mut c_void, image: *mut c_void) {
    let _ours = crate::ours_at(76, "list_shading_rate_image");
    SHADING_RATES.hit();
    match unsafe { typed::<List>(this) }.cast::<ID3D12GraphicsCommandList5>() {
        Ok(l) => unsafe { (Interface::vtable(&l).RSSetShadingRateImage)(l.as_raw(), real_of(image)) },
        Err(_) => host::stop!("gfx: a shading-rate image on a list without ID3D12GraphicsCommandList5", ()),
    }
}
static SLOT75: host::Counter = host::Counter::new("gfx: list slot 75 (force Z order) with 0, the default: nothing to do");
static CLEAR_BRACKETS: host::Counter = host::Counter::new("gfx: clear-batch brackets (list slot 101), nothing to do on the PC");
static QUAD_MASKS: host::Counter = host::Counter::new("gfx: per-quad sample masks set (list slot 142, a screen-door fade): passed to the pixel programs at b3 space900");

// exe: X-528
/// List slot 75: the console's SetPixelShaderDepthForceZOrderX(BOOL), from bit 46 of the pixel
/// program object's flags. 0 (the default order) needs nothing; 1 makes the depth unit take the
/// bound pixel program's own Z order. Direct3D 12 has no per-draw order: nothing to do for a
/// program with no view writes, else counted and named (the default order kept).
unsafe extern "system" fn list_slot75(this: *mut c_void, flag: u32) {
    SLOT75.hit();
    let on = flag & 0xff != 0;
    let lp = pre_list(this);
    lp.forced_z.store(on, Relaxed);
    if on {
        forced_z(this, lp.pipeline.load(Relaxed));
    }
}
/// List `this` has slot 75 = 1 with pipeline `p` bound: at the call, and at each pipeline bound
/// while it holds (the game sends the flag only when the bound pixel program's changes, X-528).
/// The console's driver writes DB_RENDER_OVERRIDE.FORCE_SHADER_Z_ORDER (lane S, round 3d): the
/// depth unit takes the pixel program's own Z order. Each Z order is one the compiler chose as
/// right for that program's kills and depth export, so depth, stencil and targets come out the
/// same in any of them [inferred]: only side effects run against the depth test differ, and a
/// pixel program that writes no view has none (run 19: all 32 logged calls are one impostor
/// program, RE_Z with a conservative depth export, no view stores).
fn forced_z(this: *mut c_void, p: *mut c_void) {
    let pp = try_pre_pipeline(p);
    let ps_writes = pp.and_then(|p| p.made()).and_then(|m| m.engine.as_ref()).map(|(_, l)| l.binds.iter().any(|b| b.stage == "Ps" && b.writes_views));
    let quiet = ps_writes == Some(false);
    let n = if quiet {
        ZORDER_NO_RESULT.hit()
    } else {
        // (go_on is true only at its first: the count and the lines are this counter's.)
        let _ = host::go_on("gfx: a pixel program forcing its Z order (list slot 75 = 1; the default order kept)");
        FORCED_Z.hit()
    };
    if n <= 32 {
        host::log!("gfx: list slot 75 (force Z order) = 1 on list {}, pipeline {p:p} (game key {:?}; {}): {}", object_name(real_of(this)), pp.and_then(|p| p.game_key()), pp.and_then(|p| p.made()).and_then(|m| m.programs.as_deref()).unwrap_or("-"), match ps_writes {
            Some(false) => "its pixel program writes no views, nothing to do",
            Some(true) => "its pixel program may write views, the default order kept",
            None => "its pipeline's pixel program is not known yet, the default order kept",
        });
    }
}
static ZORDER_NO_RESULT: host::Counter = host::Counter::new("gfx: list slot 75 = 1 at a call or a pipeline bound while it holds, the pixel program writing no views: the forced Z order changes no result (nothing to do; the first 32 logged)");
static FORCED_Z: host::Counter = host::Counter::new("gfx: list slot 75 = 1 at a call or a pipeline bound while it holds, the pixel program writing views or not known (the default order kept; the first 32 logged with their pipeline)");
// exe: X-529
/// List slot 101: (2, 1) before and (2, 0) after a batch of three or more clears: the console's
/// bracket; Direct3D 12 needs nothing.
unsafe extern "system" fn list_clear_bracket(_this: *mut c_void, _feature: u64, _value: u64) -> u64 {
    CLEAR_BRACKETS.hit();
    0
}
// exe: X-530
/// List slot 142: (u64 mask), samples kept per 2x2 pixel quad (the AMD sample-mask layout:
/// pixel (x&1, y&1) takes bits 16*((y&1)*2 + (x&1)) and up, sample s its bit s), all ones = none:
/// the game's screen-door fade. Direct3D 12 has no per-quad mask: it goes to the converted pixel
/// programs as two root constants (b3 in REMAINDER_SPACE, roots.rs), which write it into
/// SV_Coverage (lane D); kept per list and set again at each graphics root-signature bind.
unsafe extern "system" fn list_quad_sample_mask(this: *mut c_void, mask: u64) {
    let _ours = crate::ours_sampled(77, "list_quad_sample_mask");
    if mask != u64::MAX {
        QUAD_MASKS.hit();
    }
    let lp = pre_list(this);
    lp.fade.store(!mask, Relaxed);
    if engine::on() {
        // ponytail: the engine's pixel programs take no fade constants; the per-quad mask is the
        // pipeline's sample mask on the PC, not applied yet.
        return;
    }
    if let Some(i) = root_info(lp.graphics_root.load(Relaxed)).and_then(|r| r.fade) {
        unsafe {
            let (v, r) = pc::<List>(this);
            (v.SetGraphicsRoot32BitConstants)(r, i, 2, &mask as *const u64 as *const c_void, 0)
        }
    }
}

static SHADING_RATES: host::Counter = host::Counter::new("gfx: shading rates and rate images set (list slots 126, 127)");
static VRS_GROUPS: host::Counter = host::Counter::new("gfx: console shading-rate group records (list slot 128: no Direct3D 12 form, not done)");

// exe: X-522 (slot 128 open)
/// List slot 128: (&{u32 1, u32 packed}), a console extension of the shading-rate state from
/// the same per-pass table; Direct3D 12 has no such call. Counted, the first records logged.
// ponytail: not done on the PC; what it changes in the console's rate is open with lane X.
unsafe extern "system" fn list_slot128(_this: *mut c_void, rec: *const [u32; 2]) {
    if VRS_GROUPS.hit() <= 4 && !rec.is_null() {
        host::log!("gfx: list slot 128 record {:x?} (console shading-rate group, not done)", unsafe { *rec });
    }
}

unsafe extern "system" fn list_copy_buffer_region(this: *mut c_void, dst: *mut c_void, dst_off: u64, src: *mut c_void, src_off: u64, n: u64) {
    let _ours = crate::ours_at(78, "list_copy_buffer_region");
    sched::before_work(this);
    rangewatch::before(this, "copy"); // lane I2 (diag)
    still_home(dst, "a buffer copy into");
    still_home(src, "a buffer copy from");
    if n != 0 && !dst.is_null() && kind_of(dst) == Some(Kind::Resource) {
        let dst_va = pre_resource(dst).at.load(Relaxed);
        if dst_va != 0 {
            bufwrites::record(dst_va + dst_off, n, bufwrites::KIND_BUFFER_COPY);
        }
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        // A split resource's bytes are in several real ones: copy part by part.
        let (mut done, mut n) = (0, n);
        while n > 0 {
            let (d, doff, dl) = part_at(dst, dst_off + done);
            let (s, soff, sl) = part_at(src, src_off + done);
            let k = n.min(dl).min(sl);
            // The game copies its indirect records into the pool and executes from it with no
            // barrier, as the console allows (gate5i to gate6w2: errors 538 and 527): the states
            // the debug layer holds, from the one model.
            if s == d {
                // D3D12 forbids CopyBufferRegion with pDstBuffer == pSrcBuffer because the same
                // resource cannot be simultaneously COPY_SOURCE and COPY_DEST (error 538). Bounce
                // through a temporary DEFAULT buffer held alive until this list's submission ends.
                static SAME_RES_COPIES: host::Counter = host::Counter::new("gfx: CopyBufferRegion calls where src and dst share one real buffer (bounced through scratch)");
                SAME_RES_COPIES.hit();
                if let Some(dev) = device() {
                    let desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: k.max(4),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    };
                    let mut tmp: Option<ID3D12Resource> = None;
                    if dev.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut tmp,
                    ).is_ok() {
                        if let Some(tmp) = tmp {
                            let traw = tmp.as_raw();
                            states::read(this, s, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
                            (v.CopyBufferRegion)(r, traw, 0, s, soff, k);
                            let mut bar = D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(Some(tmp.clone())),
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    }),
                                },
                            };
                            (v.ResourceBarrier)(r, 1, &bar);
                            std::mem::ManuallyDrop::drop(&mut bar.Anonymous.Transition);
                            states::write(this, d, D3D12_RESOURCE_STATE_COPY_DEST.0);
                            writers::touch(r, d);
                            if !is_split(dst) {
                                note_shared_area_barrier(d as usize);
                            }
                            (v.CopyBufferRegion)(r, d, doff, traw, 0, k);
                            pre_list(this).held.lock().unwrap().push(Arc::new(Held { objs: vec![tmp.into()], alias_reals: Vec::new(), then: None }));
                            done += k;
                            n -= k;
                            continue;
                        }
                    }
                }
            }
            states::read(this, s, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
            states::write(this, d, D3D12_RESOURCE_STATE_COPY_DEST.0);
            writers::touch(r, d);
            if !is_split(dst) {
                note_shared_area_barrier(d as usize);
            }
            (v.CopyBufferRegion)(r, d, doff, s, soff, k);

            done += k;
            n -= k;
        }
    }
}
/// A copy location with its resource replaced by the real one.
unsafe fn location(l: *const D3D12_TEXTURE_COPY_LOCATION) -> D3D12_TEXTURE_COPY_LOCATION {
    unsafe {
        let mut c = std::ptr::read(l);
        let p = &mut c.pResource as *mut _ as *mut *mut c_void;
        if kind_of(*p) == Some(Kind::Resource) {
            if let Some(ps) = pre_resource(*p).parts_arc() {
                host::go_on("gfx: a texture copy with a split resource (its first part)");
                *p = ps[0].res.as_raw();
                return c;
            }
        }
        *p = real_of(*p);
        c
    }
}
pub(crate) unsafe fn note_placed_footprint_copy(dst: *const D3D12_TEXTURE_COPY_LOCATION) {
    if dst.is_null() {
        return;
    }
    let loc = unsafe { &*dst };
    if loc.Type != D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
        return;
    }
    let g_dst = unsafe { *(dst as *const *mut c_void) };
    if g_dst.is_null() || kind_of(g_dst) != Some(Kind::Resource) {
        return;
    }
    let dst_va = pre_resource(g_dst).at.load(Relaxed);
    if dst_va == 0 {
        return;
    }
    let fp = unsafe { loc.Anonymous.PlacedFootprint };
    let w = pc_desc_of(g_dst).map_or(0, |d| d.Width);
    let foot = (fp.Footprint.RowPitch as u64)
        .saturating_mul(fp.Footprint.Height.max(1) as u64)
        .saturating_mul(fp.Footprint.Depth.max(1) as u64);
    let span = w.saturating_sub(fp.Offset).min(foot.max(fp.Footprint.RowPitch as u64));
    bufwrites::record(dst_va + fp.Offset, span, bufwrites::KIND_BUFFER_COPY);
}

pub(crate) fn note_whole_buffer_copy(dst: *mut c_void) {
    if dst.is_null() || kind_of(dst) != Some(Kind::Resource) {
        return;
    }
    let dst_va = pre_resource(dst).at.load(Relaxed);
    if dst_va == 0 {
        return;
    }
    let Some(d) = pc_desc_of(dst) else { return };
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        bufwrites::record(dst_va, d.Width, bufwrites::KIND_BUFFER_COPY);
    }
}

unsafe extern "system" fn list_copy_texture_region(this: *mut c_void, dst: *const D3D12_TEXTURE_COPY_LOCATION, x: u32, y: u32, z: u32, src: *const D3D12_TEXTURE_COPY_LOCATION, bx: *const D3D12_BOX) {
    let _ours = crate::ours_at(79, "list_copy_texture_region");
    sched::before_work(this);
    rangewatch::before(this, "copy"); // lane I2 (diag)
    // The location's resource pointer is its first word.
    still_home(unsafe { *(dst as *const *mut c_void) }, "a texture copy into");
    still_home(unsafe { *(src as *const *mut c_void) }, "a texture copy from");
    unsafe {
        let (d, s) = (location(dst), location(src));
        if copy_unlike(&d, &s) {
            return;
        }
        note_placed_footprint_copy(dst);
        let (v, r) = pc::<List>(this);
        let raw = |l: &D3D12_TEXTURE_COPY_LOCATION| l.pResource.as_ref().map_or(std::ptr::null_mut(), |p| p.as_raw());
        let (dr, sr) = (raw(&d), raw(&s));
        states::read(this, sr, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        states::write(this, dr, D3D12_RESOURCE_STATE_COPY_DEST.0);
        writers::touch(r, dr);
        invalidate_twin_state(this, dr as usize);
        clear_twin_dsw_leave(this, sr as usize);
        note_list_alias_command(this, sr as usize, D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32);
        note_list_alias_command(this, dr as usize, D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32);
        if !depth_alias::is_tracked(dr as usize) {
            note_shared_area_barrier(dr as usize);
        }
        (v.CopyTextureRegion)(r, &d, x, y, z, &s, bx);
    }
}
unsafe extern "system" fn list_copy_resource(this: *mut c_void, dst: *mut c_void, src: *mut c_void) {
    let _ours = crate::ours_at(80, "list_copy_resource");
    sched::before_work(this);
    rangewatch::before(this, "copy"); // lane I2 (diag)
    still_home(dst, "a resource copy into");
    still_home(src, "a resource copy from");
    unsafe {
        if is_split(dst) || is_split(src) {
            host::stop!("gfx: a whole-resource copy of a split resource", return);
        }
        if resources_unlike(real_of(dst), real_of(src)) {
            return;
        }
        note_whole_buffer_copy(dst);
        let (v, r) = pc::<List>(this);
        let (dr, sr) = (real_of(dst), real_of(src));
        states::read(this, sr, D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        states::write(this, dr, D3D12_RESOURCE_STATE_COPY_DEST.0);
        writers::touch(r, dr);
        invalidate_twin_state(this, dr as usize);
        clear_twin_dsw_leave(this, sr as usize);
        note_list_alias_command(this, sr as usize, D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32);
        note_list_alias_command(this, dr as usize, D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32);
        if !depth_alias::is_tracked(dr as usize) {
            note_shared_area_barrier(dr as usize);
        }
        (v.CopyResource)(r, dr, sr);
    }
}
// exe: X-699 (list slot 19, +0x98)
/// Slot 19, ResolveSubresource(dst, dst subresource, src, src subresource, format): in the given
/// format, the destination's own where it is made in that format's stand-in or the PC cannot
/// resolve the format (not seen in the old layer's run into the world).
unsafe extern "system" fn list_resolve(this: *mut c_void, dst: *mut c_void, dsub: u32, src: *mut c_void, ssub: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) {
    let _ours = crate::ours_at(117, "list_resolve");
    sched::before_work(this);
    still_home(dst, "a resolve into");
    still_home(src, "a resolve from");
    RESOLVES.hit();
    let (rd, rs) = (real_of(dst), real_of(src));
    invalidate_twin_state(this, rd as usize);
    clear_twin_dsw_leave(this, rs as usize);
    let mut f = pcrange::format(format, "a resolve");
    if let Some(df) = pc_desc_of(dst).map(|d| d.Format) {
        if stand_in(f) == Some(df) || !caps::own(f, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE.0) {
            f = df;
        }
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        writers::touch(r, rd);
        note_list_alias_command(this, rs as usize, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE.0 as u32);
        note_list_alias_command(this, rd as usize, D3D12_BARRIER_LAYOUT_RESOLVE_DEST.0 as u32);
        (v.ResolveSubresource)(r, rd, dsub, rs, ssub, f)
    }
}
static RESOLVES: host::Counter = host::Counter::new("gfx: resolves (list slot 19)");

/// Slot 20. The console's rect list (17) has no PC topology: sent raw, the driver hung the card
/// at the first frame that set it (pcrange).
unsafe extern "system" fn list_topology(this: *mut c_void, t: D3D_PRIMITIVE_TOPOLOGY) {
    let _ours = crate::ours_sampled(81, "list_topology");
    pre_list(this).draw.lock().unwrap().rect = t.0 == pcrange::RECTLIST;
    let t = pcrange::topology(t);
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.IASetPrimitiveTopology)(r, t)
    }
}
unsafe extern "system" fn list_viewports(this: *mut c_void, n: u32, vp: *const D3D12_VIEWPORT) {
    let _ours = crate::ours_sampled(82, "list_viewports");
    if n != 0 && !vp.is_null() {
        let v = unsafe { &*vp };
        LAST_VIEWPORT.set([v.TopLeftX, v.TopLeftY, v.Width, v.Height]);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.RSSetViewports)(r, n, vp)
    }
}
unsafe extern "system" fn list_scissors(this: *mut c_void, n: u32, rects: *const RECT) {
    let _ours = crate::ours_sampled(83, "list_scissors");
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.RSSetScissorRects)(r, n, rects)
    }
}
unsafe extern "system" fn list_blend_factor(this: *mut c_void, f: *const [f32; 4]) {
    let _ours = crate::ours_sampled(84, "list_blend_factor");
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.OMSetBlendFactor)(r, f as *const f32)
    }
}
unsafe extern "system" fn list_stencil_ref(this: *mut c_void, s: u32) {
    let _ours = crate::ours_sampled(85, "list_stencil_ref");
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.OMSetStencilRef)(r, s)
    }
}
unsafe extern "system" fn list_set_pipeline(this: *mut c_void, p: *mut c_void) {
    let _ours = crate::ours_sampled(86, "list_set_pipeline");
    trace::note(this, trace::What::Pipeline, if p.is_null() { 0 } else { pre_pipeline(p).number.load(Relaxed) }, p as u64, 0);
    tally(BIND);
    first_bind(p);
    let lp = pre_list(this);
    lp.pipeline.store(p, Relaxed);
    if lp.forced_z.load(Relaxed) {
        forced_z(this, p);
    }
    lp.fade_on.store(false, Relaxed);
    lp.variant.store(std::ptr::null_mut(), Relaxed);
    lp.rt_dirty.store(true, Relaxed);
    // A pipeline with no real one (skip mode, or still being made) leaves the list's real
    // pipeline as it was: a pipeline made late is set at its first draw (`ready`).
    let real = real_of(p);
    if real.is_null() {
        return;
    }
    lp.pc_pipeline.store(real, Relaxed);
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetPipelineState)(r, real)
    }
}
/// Slot 26, ResourceBarrier: the barriers with their resources replaced by the real ones.
static LEGACY_ALIASING: host::Counter = host::Counter::new("gfx: legacy aliasing barriers made for every resource (the PC refuses committed ones)");
static LEGACY_SAME: host::Counter = host::Counter::new("gfx: legacy transitions left out (the same state once the PC's flags are applied)");

/// Counts only: what the game itself says about targets that share memory. Its legacy aliasing
/// barriers by what each side is, and its enhanced texture barriers out of or into the undefined
/// layout (the enhanced form of taking up and parking shared memory) and its own discards, on
/// targets made in the placeholder area and on every other texture.
static GAME_ALIASING: [host::Counter; 5] = [
    host::Counter::new("gfx: the game's aliasing barriers: both sides placeholder-area targets"),
    host::Counter::new("gfx: the game's aliasing barriers: a placeholder-area target and another resource"),
    host::Counter::new("gfx: the game's aliasing barriers: a placeholder-area target and no resource named"),
    host::Counter::new("gfx: the game's aliasing barriers: resources named, none a placeholder-area target"),
    host::Counter::new("gfx: the game's aliasing barriers: no resource named on either side"),
];
static GAME_UNDEFINED: [host::Counter; 6] = [
    host::Counter::new("gfx: the game's texture barriers out of the undefined layout on a placeholder-area target"),
    host::Counter::new("gfx: the game's texture barriers out of the undefined layout on another texture"),
    host::Counter::new("gfx: the game's texture barriers into the undefined layout on a placeholder-area target"),
    host::Counter::new("gfx: the game's texture barriers into the undefined layout on another texture"),
    host::Counter::new("gfx: the game's texture barriers with its own DISCARD on a placeholder-area target"),
    host::Counter::new("gfx: the game's texture barriers with its own DISCARD on another texture"),
];

/// Whether the game's resource `o` is a target made in the placeholder area with a card resource
/// of its own (mem's record of it, by the address it was made at).
fn area_target(o: *mut c_void) -> bool {
    let Some(rp) = try_pre_resource(o) else {
        return false;
    };
    let at = rp.at.load(Relaxed);
    at != 0 && mem::live_resource_at(at).is_some_and(|(base, _, card)| card && base == at) && mem::region_at(at as usize).is_some_and(|r| r.what == "write-only placeholder area")
}

/// The `GAME_ALIASING` count of an aliasing barrier: each side as (a resource is named, it is a
/// placeholder-area target).
fn aliasing_kind(a: (bool, bool), b: (bool, bool)) -> usize {
    match (a.1, b.1) {
        (true, true) => 0,
        (true, false) | (false, true) if a.0 && b.0 => 1,
        (true, false) | (false, true) => 2,
        (false, false) if a.0 || b.0 => 3,
        (false, false) => 4,
    }
}

/// One of the game's aliasing barriers (its two resources, either may be null): counted by side.
fn count_aliasing(a: *mut c_void, b: *mut c_void) {
    let k = aliasing_kind((!a.is_null(), area_target(a)), (!b.is_null(), area_target(b)));
    if GAME_ALIASING[k].hit() <= 4 {
        let at = |o: *mut c_void| try_pre_resource(o).map_or(0, |r| r.at.load(Relaxed));
        host::log!("gfx: the game's aliasing barrier (count {k}): before {a:p} made at {:#x}, after {b:p} made at {:#x}", at(a), at(b));
    }
}

/// Which of a texture barrier's three facts hold: out of the undefined layout, into it, DISCARD set.
fn undefined_facts(before: u32, after: u32, flags: u32) -> [bool; 3] {
    let undefined = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
    [before == undefined, after == undefined, flags & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32 != 0]
}

/// One of the game's enhanced texture barriers on `o`, PC layouts `before` and `after`, its flags
/// word: counted when a side is the undefined layout or the game set DISCARD.
fn count_undefined(o: *mut c_void, before: u32, after: u32, flags: u32) {
    let facts = undefined_facts(before, after, flags);
    if facts == [false; 3] {
        return;
    }
    let other = !area_target(o) as usize;
    for (k, _) in facts.into_iter().enumerate().filter(|f| f.1) {
        GAME_UNDEFINED[2 * k + other].hit();
    }
}

#[cfg(test)]
#[test]
fn the_games_aliasing_and_undefined_barriers_are_sorted_by_side() {
    let (none, other, area) = ((false, false), (true, false), (true, true));
    assert_eq!([aliasing_kind(area, area), aliasing_kind(area, other), aliasing_kind(other, area), aliasing_kind(area, none), aliasing_kind(none, area)], [0, 1, 1, 2, 2]);
    assert_eq!([aliasing_kind(other, other), aliasing_kind(other, none), aliasing_kind(none, none)], [3, 3, 4]);
    let (undefined, target) = (D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32, D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32);
    let discard = D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32;
    assert_eq!(undefined_facts(undefined, target, 0), [true, false, false]);
    assert_eq!(undefined_facts(target, undefined, 0), [false, true, false]);
    assert_eq!(undefined_facts(undefined, target, discard), [true, false, true]);
    assert_eq!(undefined_facts(target, target, 0), [false; 3]);
    // No object, or one that is not a resource made at an address: not a placeholder-area target.
    assert!(!area_target(std::ptr::null_mut()));
    let n = GAME_ALIASING[4].get();
    count_aliasing(std::ptr::null_mut(), std::ptr::null_mut());
    assert!(GAME_ALIASING[4].get() > n);
}

unsafe extern "system" fn list_barrier(this: *mut c_void, n: u32, b: *const D3D12_RESOURCE_BARRIER) -> u64 {
    let _ours = crate::ours_sampled(87, "list_barrier");
    sched::before_work(this);
    for k in 0..n as usize {
        let o = unsafe { *((b as *const u8).add(32 * k + 8) as *const *mut c_void) };
        still_home(o, "a barrier");
        if kind_of(o) == Some(Kind::Resource) {
            writers::touch(real_of(this), real_of(o));
        }
    }
    // A barrier is 32 bytes: type, flags, then resource pointers at 8 (and 16 for aliasing).
    // A split resource's barrier is one per part, a UAV barrier or a transition: each part is a
    // buffer with one state in the model (states.rs), its home's for a window of one.
    let mut raw: Vec<[usize; 4]> = Vec::with_capacity(n as usize);
    let mut enhanced: Vec<[u64; 8]> = Vec::new();
    for &w in unsafe { std::slice::from_raw_parts(b as *const [usize; 4], n as usize) } {
        let mut w = w;
        // Flags (+4) and, for a transition, its states (+20, +24) as the PC's (pcrange).
        w[0] = w[0] & 0xffff_ffff | (pcrange::barrier_flags((w[0] >> 32) as i32) as u32 as usize) << 32;
        if w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0 as u32 {
            w[2] = w[2] & 0xffff_ffff | (pcrange::state((w[2] >> 32) as i32) as u32 as usize) << 32;
            w[3] = w[3] & !0xffff_ffff | pcrange::state(w[3] as u32 as i32) as u32 as usize;
        }
        let aliasing = w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_ALIASING.0 as u32;
        if aliasing {
            count_aliasing(w[1] as *mut c_void, w[2] as *mut c_void);
        }
        if aliasing && (is_split(w[1] as *mut c_void) || is_split(w[2] as *mut c_void)) {
            host::go_on("gfx: an aliasing barrier on a split resource (made for every resource)");
            (w[1], w[2]) = (0, 0);
        }
        if !aliasing && kind_of(w[1] as *mut c_void) == Some(Kind::Resource) && pre_resource(w[1] as *mut c_void).streamed.load(Relaxed) {
            STREAMED_BARRIERS.hit();
            continue;
        }
        if !aliasing && kind_of(w[1] as *mut c_void) == Some(Kind::Resource) {
            if let Some(parts) = pre_resource(w[1] as *mut c_void).parts_arc() {
                let uav = w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_UAV.0 as u32;
                let win_write = uav
                    || ((((w[2] >> 32) as u32) | (w[3] as u32))
                        & (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
                            | D3D12_RESOURCE_STATE_COPY_DEST.0
                            | D3D12_RESOURCE_STATE_STREAM_OUT.0) as u32
                        != 0);
                // (A part on an upload heap keeps GENERIC_READ for life: no transition there.)
                for p in parts.iter() {
                    let is_win = writers::is_window_part_raw(p.res.as_raw() as usize);
                    if p.card || (is_win && win_write) {
                        writers::touch(real_of(this), p.res.as_raw());
                    }
                    if !(p.card || uav || states::holds(this, p.res.as_raw())) {
                        continue;
                    }
                    w[1] = p.res.as_raw() as usize;
                    if !uav {
                        let Some(b) = states::game_transition(this, w[1] as *mut c_void, (w[2] >> 32) as u32 as i32, w[3] as u32 as i32) else { continue };
                        w[2] = w[2] & 0xffff_ffff | (b as u32 as usize) << 32;
                    }
                    raw.push(w);
                }
                continue;
            }
        }
        // A game texture's legacy transition: sent as the enhanced barrier the console's driver
        // makes of every legacy one (lane S's round-3 hand-back), through slot 146's path and the
        // layout model. On the PC a texture moved by a legacy transition takes
        // no enhanced barrier after unless it is back in COMMON, nor one in an enhanced layout a
        // legacy one (error 1350, lane S's probes 11-15). UAV barriers stay legacy (probes 140, 141).
        let o = w[1] as *mut c_void;
        let game_texture = try_pre_resource(o).is_some_and(|r| r.game_desc().is_some_and(|d| d.0.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER));
        if game_texture && w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0 as u32 && layouts::on() {
            if (w[0] >> 32) as u32 & D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 as u32 != 0 {
                // A split barrier's start: the move is made at its end.
                LEGACY_TEXTURE_BEGINS.hit();
                continue;
            }
            LEGACY_TEXTURE.hit();
            // The states the texture's flags allow (as slot 26 does for the others), then their layouts.
            // Preserve ALLOW_UNORDERED_ACCESS for twinned depth textures so `list_enhanced_barriers`
            // routes transitions into/out of UAV through `twin::rewrite`.
            let real_tex = real_of(o);
            let rp_tex = try_pre_resource(o);
            let mut fl = pc_desc_of(o).map_or(0, |d| d.Flags.0);
            if twin::ANY.load(Relaxed)
                && rp_tex.map_or(true, |r| r.has_twin.load(Acquire))
                && twin::of(real_tex as usize).is_some()
            {
                fl |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
            }
            // Risk (lane S, round 3f): a simultaneous-access texture decays to COMMON at an
            // ExecuteCommandLists' end under legacy transitions, and does not as an enhanced one.
            if fl & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0 != 0 {
                LEGACY_SIMULTANEOUS.hit();
            }
            let st = |x: i32| layout_of_state(pcrange::legal_for(x, fl, false)).0 as u32;
            let (b, a) = (st((w[2] >> 32) as u32 as i32), st(w[3] as u32 as i32));
            let access = |l: u32| layout_access(l).unwrap_or(D3D12_BARRIER_ACCESS_COMMON).0 as u32 as u64;
            let all = D3D12_BARRIER_SYNC_ALL.0 as u32 as u64;
            enhanced.push([all | all << 32, access(b) | access(a) << 32, b as u64 | (a as u64) << 32, o as u64, w[2] as u32 as u64, 0, 0, 0]);
            continue;
        }
        let orig_o = w[1] as *mut c_void;
        let game_buffer = try_pre_resource(orig_o).is_some_and(|r| r.game_desc().is_some_and(|d| d.0.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER));
        w[1] = real_of(orig_o) as usize;
        if !aliasing && game_buffer {
            note_shared_area_barrier(w[1]);
        }
        // A buffer's transition from the state the debug layer holds for it (states.rs): the
        // game's before-state is about its own window; the home has one state.
        if game_buffer && w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0 as u32 {
            let Some(b) = states::game_transition(this, w[1] as *mut c_void, (w[2] >> 32) as u32 as i32, w[3] as u32 as i32) else { continue };
            w[2] = w[2] & 0xffff_ffff | (b as u32 as usize) << 32;
        }
        if aliasing {
            w[2] = real_of(w[2] as *mut c_void) as usize;
            let on_shared = |r: usize| r == 0 || shared_area_home(r);
            if on_shared(w[1]) && on_shared(w[2]) && (w[1] != 0 || w[2] != 0) {
                SHARED_AREA_ALIASING.hit();
                if w[1] != 0 {
                    invalidate_twin_state(this, w[1]);
                }
                if w[2] != 0 {
                    invalidate_twin_state(this, w[2]);
                    if depth_alias::is_tracked(w[2]) {
                        note_list_alias_command(this, w[2], u32::MAX);
                    } else {
                        note_shared_area_barrier(w[2]);
                    }
                }
            } else {
                // Most of ours are committed resources, which the PC refuses in an aliasing barrier
                // (Close fails): the barrier for every resource instead.
                LEGACY_ALIASING.hit();
                pre_list(this).twin_state.clear();
                (w[1], w[2]) = (0, 0);
            }
        }
        let desc = (w[1] != 0 && !aliasing).then(|| pc_desc_of(orig_o)).flatten();
        if let Some(d) = desc.filter(|d| d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            invalidate_twin_state(this, w[1]);
            let uav = w[0] as u32 == D3D12_RESOURCE_BARRIER_TYPE_UAV.0 as u32;
            if uav && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
                // A depth texture's shader writes are its twin's; another without the flag
                // takes none (the barrier for every resource).
                let maybe_twin = try_pre_resource(orig_o).map_or(true, |r| r.has_twin.load(Acquire));
                w[1] = if maybe_twin {
                    twin::of(w[1]).filter(|t| t.resources().count() == 1).and_then(|t| t.resources().next().map(|r| r.as_raw() as usize)).unwrap_or(0)
                } else {
                    0
                };
                if w[1] != 0 && depth_alias::is_tracked(w[1]) {
                    note_list_alias_command(this, w[1], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32);
                }
            } else if !uav {
                let before = pcrange::legal_for((w[2] >> 32) as u32 as i32, d.Flags.0, false);
                let after = pcrange::legal_for(w[3] as u32 as i32, d.Flags.0, false);
                if before == after {
                    LEGACY_SAME.hit();
                    continue;
                }
                w[2] = w[2] & 0xffff_ffff | (before as u32 as usize) << 32;
                w[3] = w[3] & !0xffff_ffff | after as u32 as usize;
            }
        }
        raw.push(w);
    }
    if !raw.is_empty() {
        unsafe {
            let (v, r) = pc::<List>(this);
            (v.ResourceBarrier)(r, raw.len() as u32, raw.as_ptr() as *const D3D12_RESOURCE_BARRIER)
        }
    }
    if !enhanced.is_empty() {
        let g = [1u64 | (enhanced.len() as u64) << 32, enhanced.as_ptr() as u64];
        unsafe { list_enhanced_barriers(this, 1, &g) };
    }
    // The console's barrier actions the call took (D3D12XBOX_RESOURCE_BARRIER_ACTIONS): none of
    // the console's cache actions on the PC.
    0
}
/// The formats a texture may be viewed as (the console casts any of the same size; lane E's
/// textures.rs): none for buffers and stencil formats.
fn casts(d: &D3D12_RESOURCE_DESC1) -> Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return Vec::new();
    }
    castable_formats(d.Format, d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0)
}
fn cast_ptr(c: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT]) -> *const windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT {
    if c.is_empty() { std::ptr::null() } else { c.as_ptr() }
}

/// A game resource description (plain data).
#[derive(Clone, Copy)]
struct GameDesc(D3D12_RESOURCE_DESC);
unsafe impl Send for GameDesc {}
unsafe impl Sync for GameDesc {}
impl GameDesc {
    fn of1(d: &D3D12_RESOURCE_DESC1) -> Self {
        GameDesc(D3D12_RESOURCE_DESC { Dimension: d.Dimension, Alignment: d.Alignment, Width: d.Width, Height: d.Height, DepthOrArraySize: d.DepthOrArraySize, MipLevels: d.MipLevels, Format: d.Format, SampleDesc: d.SampleDesc, Layout: d.Layout, Flags: d.Flags })
    }
}

static RESOURCE_DESCS: host::Counter = host::Counter::new("gfx: resource descriptions asked (resource slot 10)");

/// Resource slot 10, GetDesc(this, return buffer) -> the buffer: the game's own description (its
/// console layout and flags), or the real one for a resource made from a standard description.
unsafe extern "system" fn resource_desc(this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
    let _ours = crate::ours_at(88, "resource_desc");
    RESOURCE_DESCS.hit();
    let d = match pre_resource(this).game_desc() {
        Some(g) => g.0,
        None => unsafe { typed::<ID3D12Resource>(this).GetDesc() },
    };
    unsafe { *out = d };
    out
}

static CONSOLE_LAYOUTS: host::Counter = host::Counter::new("gfx: barrier layout PRESENT (the console's 31) taken as COMMON (the PC's PRESENT)");
static COMPUTE_ACCESSIBLE: host::Counter = host::Counter::new("gfx: barrier layout direct-queue read, compute-accessible (the console's 32) taken as GENERIC_READ (this runtime lacks the PC's 31)");

// exe: X-454, X-455, X-456, X-457
/// A texture barrier layout. The console's values are the PC's up to 30 (the console's own header);
/// then the console has 31 PRESENT, which on the PC is COMMON (its frame-end layout for the
/// targets: "done rendering, ready to present"), and 32 DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_
/// ACCESSIBLE, the PC's 31, which this machine's runtime refuses (`layout_31_pair_on_this_runtime`):
/// GENERIC_READ, reads on the direct and compute queues.
fn console_layout(l: u32) -> u32 {
    match l {
        0..=30 | u32::MAX => l,
        31 => {
            CONSOLE_LAYOUTS.hit();
            layout31()
        }
        32 => {
            COMPUTE_ACCESSIBLE.hit();
            D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32
        }
        _ => {
            if host::go_on("gfx: a console barrier layout gfx does not know (common)") {
                host::log!("gfx: a barrier layout {l}");
            }
            D3D12_BARRIER_LAYOUT_COMMON.0 as u32
        }
    }
}

/// The layout list `list`'s own last barrier on texture `o`'s mip `mip` left it in (falling back
/// to a whole-texture barrier `u32::MAX`; None if the list has not moved it).
pub(crate) fn own_layout_mip(list: *mut c_void, o: *mut c_void, mip: u32) -> Option<u32> {
    if list.is_null() || kind_of(list) != Some(Kind::List) {
        return None;
    }
    let own = pre_list(list).own_layouts.lock().unwrap();
    own.iter()
        .rev()
        .find(|t| t.0 == o as usize && t.1 == mip)
        .or_else(|| own.iter().rev().find(|t| t.0 == o as usize && t.1 == u32::MAX))
        .map(|t| t.2)
}

/// The layout list `list`'s own last barrier on texture `o`'s subresource 0 left it in (None:
/// the list has not moved it).
pub(crate) fn own_layout(list: *mut c_void, o: *mut c_void) -> Option<u32> {
    own_layout_mip(list, o, 0)
}

static LAYOUT_DISAGREES: host::Counter = host::Counter::new("gfx: barriers out of layout 31 (PRESENT) where gfx last recorded another layout for the texture");

/// What the console's PRESENT (31) is sent as: COMMON, the PC's PRESENT. The present's legacy
/// barriers need it. (`VICTORY_LAYOUT31=generic|shader` stays for comparison runs only; both
/// were run on the card, gate2f and gate2g, and changed nothing.)
fn layout31() -> u32 {
    static L: OnceLock<u32> = OnceLock::new();
    *L.get_or_init(|| match std::env::var("VICTORY_LAYOUT31").as_deref() {
        Ok("generic") => D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32,
        Ok("shader") => D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32,
        _ => D3D12_BARRIER_LAYOUT_COMMON.0 as u32,
    })
}

/// The model off: each submitted game list's whole-texture layouts given to its textures (by
/// real resource: the game may release a texture's wrapper before the list that moved it is
/// submitted; the real one outlives the list), in the submission's order.
fn submitted_layouts(game: &[*mut c_void]) {
    for &l in game {
        for &(real, after) in pre_list(l).whole_layouts.lock().unwrap().iter() {
            layouts::off_submitted(real, after);
        }
    }
}

/// The layout texture `o` is in after the lists submitted so far, its subresource 0 (`layouts`),
/// else the one it was made in (None: not known, or undefined).
pub(crate) fn texture_layout(o: *mut c_void) -> Option<u32> {
    let rp = try_pre_resource(o)?;
    // An undefined layout after (u32::MAX) is not known: gate4z panicked on it.
    if let Some(l) = layouts::submitted(real_of(o)).or_else(|| layouts::off_at(real_of(o))) {
        return (l != u32::MAX).then_some(l);
    }
    match rp.layout.load(Relaxed) {
        0 => None,
        l => Some(l - 1),
    }
}

static FLAGLESS_LAYOUTS: host::Counter = host::Counter::new("gfx: barriers into or out of a target or unordered layout on a texture whose flag for it the card refused (the common layout there)");
static TWIN_BARRIER_LINES: AtomicU32 = AtomicU32::new(0);
static DEPTH_WRITTEN: host::Counter = host::Counter::new("gfx: depth textures the console lets shaders write: unordered or target layouts taken as depth-write (the shader writes do not reach them yet)");
static SYNC_NONE: host::Counter = host::Counter::new("gfx: enhanced barrier sides with sync NONE sent with SYNC_ALL (the PC bars other accesses in the same submission)");
pub(crate) static PARKED_COMMON: host::Counter = host::Counter::new("gfx: texture barrier sides with no access in the common layout given the common access (the console's PRESENT park, legal on the PC)");
static NO_ACCESS_KEPT: host::Counter = host::Counter::new("gfx: texture barrier sides with no access and sync NONE kept (a layout with no access of its own, or the undefined one with VICTORY_UNDEFINED_SYNC=0: reused in one submission, error 1417)");
pub(crate) static UNDEFINED_DISCARDS: host::Counter = host::Counter::new("gfx: texture barriers out of the undefined layout into a target or depth-stencil write layout sent with DISCARD (the game gave none: the PC needs the texture initialised there)");
/// On unless `VICTORY_UNDEFINED_DISCARD=0`, which sends such barriers as the game gave them.
static UNDEFINED_KEPT: host::Counter = host::Counter::new("gfx: texture barriers out of the undefined layout into a target or depth-stencil write layout sent as the game sent them, with no DISCARD (the range was initialised by an earlier one: its bytes are kept, as on the console)");
/// The discard gfx adds goes on a texture range's first such barrier only; `VICTORY_DISCARD_EVERY=1`
/// (the slower, older form): on every one.
fn discard_first_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DISCARD_EVERY").as_deref() != Ok("1"))
}
pub(crate) fn undefined_discard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UNDEFINED_DISCARD").as_deref() != Ok("0"))
}
pub(crate) static UNDEFINED_SYNCED: [host::Counter; 2] = [
    host::Counter::new("gfx: texture barrier before-sides in the undefined layout (a discard) sent with SYNC_ALL and no access (error 1417's class: accessed earlier in the submission)"),
    host::Counter::new("gfx: texture barrier after-sides in the undefined layout (a park) sent with SYNC_ALL and no access (error 1417's class: accessed later in the submission)"),
];
/// Error 1417's fix (lane S, round 3; on the card in s-on: 1417 at 0): a texture barrier side in
/// the undefined layout with no access and sync NONE takes SYNC_ALL. On unless
/// `VICTORY_UNDEFINED_SYNC=0`, which keeps NONE there (orch before round 3).
fn undefined_synced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UNDEFINED_SYNC").as_deref() != Ok("0"))
}
static DQ_READ: host::Counter = host::Counter::new("gfx: the game's texture barriers into or out of DIRECT_QUEUE_GENERIC_READ (the first 24 logged with their list)");
static PARKED_IN_LAYOUT: host::Counter = host::Counter::new("gfx: texture barrier sides with no access in a layout other than common given that layout's own access and SYNC_ALL (error 1417's class, gate6a)");

/// The access a texture layout allows by itself (enhanced barriers: each layout's compatible
/// access), for a barrier side the console gives no access: sent with this and SYNC_ALL, so a
/// later use in the same ExecuteCommandLists is not refused (1417), the layout as given.
pub(crate) fn layout_access(l: u32) -> Option<D3D12_BARRIER_ACCESS> {
    let l = D3D12_BARRIER_LAYOUT(l as i32);
    Some(match l {
        D3D12_BARRIER_LAYOUT_COMMON | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON => D3D12_BARRIER_ACCESS_COMMON,
        D3D12_BARRIER_LAYOUT_GENERIC_READ | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ
        | D3D12_BARRIER_LAYOUT_SHADER_RESOURCE | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_RENDER_TARGET => D3D12_BARRIER_ACCESS_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE => D3D12_BARRIER_ACCESS_COPY_SOURCE,
        D3D12_BARRIER_LAYOUT_COPY_DEST | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST => D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE => D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
        D3D12_BARRIER_LAYOUT_RESOLVE_DEST => D3D12_BARRIER_ACCESS_RESOLVE_DEST,
        D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE => D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        _ => return None,
    })
}
static LEGACY_SIMULTANEOUS: host::Counter = host::Counter::new("gfx layouts: legacy transitions sent as enhanced on a simultaneous-access texture (it no longer decays to COMMON at the submission's end)");
static LEGACY_TEXTURE: host::Counter = host::Counter::new("gfx: the game's legacy texture transitions (slot 26) sent as enhanced texture barriers, as the console does (error 1350's class)");
static LEGACY_TEXTURE_BEGINS: host::Counter = host::Counter::new("gfx: the game's legacy texture transitions that only begin a split barrier (the move made at its end)");
pub(crate) static GLOBAL_ONLY: host::Counter = host::Counter::new("gfx: slot-146 calls whose only barriers are global ones for the game's buffer barriers in PC memory (a sync point the calls did not make before round 3g)");
pub(crate) static GLOBAL_JOINABLE: host::Counter = host::Counter::new("gfx: global barriers with the same sync and access as their list's last one and no draw, dispatch or indirect call between (what joining them would save; copies are not traced: an upper bound)");
static BUFFER_BARRIER_LINES: AtomicU32 = AtomicU32::new(0);
pub(crate) static BUFFER_BARRIERS_PC: host::Counter = host::Counter::new("gfx: the game's enhanced buffer barriers on a home in PC memory, sent as global barriers with their sync and access (the home is shared by many game buffers and by gfx's legacy moves)");
pub(crate) static GLOBAL_MERGED_IN_CALL: host::Counter = host::Counter::new("gfx: PC-home global barriers coalesced into an existing global barrier in the same call");
static ENHANCED_BARRIERS: host::Counter =host::Counter::new("gfx: enhanced barriers (list slot 146)");

#[inline]
fn can_merge_global(a: [u64; 2], b: [u64; 2]) -> bool {
    const NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    let (ab, aa) = (a[1] as u32, (a[1] >> 32) as u32);
    let (bb, ba) = (b[1] as u32, (b[1] >> 32) as u32);
    if (ab | aa | bb | ba) & NO_ACCESS != 0 {
        return a == b;
    }
    (ab == 0) == (bb == 0) && (aa == 0) == (ba == 0)
}

#[inline]
fn push_or_merge_global(globals: &mut Vec<u64>, g: [u64; 2]) -> bool {
    for cur in globals.chunks_exact_mut(2) {
        let prev = [cur[0], cur[1]];
        if can_merge_global(prev, g) {
            cur[0] |= g[0];
            cur[1] |= g[1];
            return prev != g;
        }
    }
    globals.extend_from_slice(&g);
    false
}

/// Diag: once per resource and direction, a barrier with layout 31 on either side, as the game
/// gave it and as sent to the card.
fn layout31_log(o: *mut c_void, sent: &[u64], gb: u32, ga: u32) {
    if !cfg!(debug_assertions) {
        return;
    }
    static SEEN: Mutex<Option<std::collections::HashSet<(usize, bool)>>> = Mutex::new(None);
    if !SEEN.lock().unwrap().get_or_insert_with(Default::default).insert((o as usize, ga == 31)) {
        return;
    }
    let w: Vec<u32> = sent.iter().flat_map(|&q| [q as u32, (q >> 32) as u32]).collect();
    host::log!(
        "gfx: layout-31 barrier on {o:p} (real {:p}): game layouts {gb} -> {ga}, sent sync {:#x} -> {:#x}, access {:#x} -> {:#x}, layout {} -> {} (31 taken as {})",
        real_of(o), w[0], w[1], w[2], w[3], w[4], w[5], layout31()
    );
}

#[derive(Default)]
struct BarrierScratch {
    /// `(type, entry_count, start_offset_in_words)` for each non-empty output barrier group.
    groups: Vec<(u32, u32, usize)>,
    words: Vec<u64>,
    globals: Vec<u64>,
    out: Vec<[u64; 2]>,
}

thread_local! {
    static BARRIER_SCRATCH: std::cell::Cell<Option<Box<BarrierScratch>>> = const { std::cell::Cell::new(None) };
}

struct BarrierScratchGuard(Box<BarrierScratch>);
impl BarrierScratchGuard {
    #[inline]
    fn take() -> Self {
        let mut b = BARRIER_SCRATCH.take().unwrap_or_default();
        b.groups.clear();
        b.words.clear();
        b.globals.clear();
        b.out.clear();
        Self(b)
    }
}
impl Drop for BarrierScratchGuard {
    #[inline]
    fn drop(&mut self) {
        let b = std::mem::take(&mut self.0);
        BARRIER_SCRATCH.set(Some(b));
    }
}

// exe: X-444, X-445
/// List slot 146: Barrier(group count, D3D12_BARRIER_GROUP*), the standard enhanced barriers
/// (groups {type, count, pointer}; texture entries 0x40 bytes with the resource at +0x18, buffer
/// entries 0x28 with it at +0x10). Resources become the real ones as in slot 26: a streamed
/// texture's barriers are stream's (dropped), a split buffer's go to each of its card parts.
unsafe extern "system" fn list_enhanced_barriers(this: *mut c_void, n: u32, groups: *const [u64; 2]) {
    let _ours = crate::ours_sampled(89, "list_enhanced_barriers");
    sched::before_work(this);
    // Entries copied as words: globals 2, textures 8 (resource word 3), buffers 5 (resource word 2, then
    // offset and size); a group is {u32 type, u32 count, pointer}.
    let groups = unsafe { std::slice::from_raw_parts(groups, n as usize) };
    // Never batch two overlapping `depth_alias` resources into a single `Barrier()` call (which
    // would execute simultaneously and interleave `leave_batch` / `sc.out` / `enter_batch`).
    if depth_alias::any_live() {
        let mut tex_reals: Vec<usize> = Vec::new();
        for g in groups {
            if g[0] as u32 == 1 {
                let count = (g[0] >> 32) as usize;
                let src = unsafe { std::slice::from_raw_parts(g[1] as *const u64, 8 * count) };
                for raw_e in src.chunks(8) {
                    let r = real_of(raw_e[3] as *mut c_void) as usize;
                    if r != 0 {
                        tex_reals.push(r);
                    }
                }
            }
        }
        if depth_alias::has_overlapping_pair(&tex_reals) {
            for g in groups {
                let (ty, count, at) = (g[0] as u32, (g[0] >> 32) as u32, g[1]);
                if ty == 1 && count > 1 {
                    for i in 0..count as usize {
                        let single = [1u64 | (1u64 << 32), at + (i * 64) as u64];
                        unsafe { list_enhanced_barriers(this, 1, &single) };
                    }
                } else {
                    unsafe { list_enhanced_barriers(this, 1, g) };
                }
            }
            return;
        }
    }
    let mut scratch = BarrierScratchGuard::take();
    let sc = &mut *scratch.0;
    // Depth twins' copies (twin.rs): before the batch, after it.
    let mut twin_ops: Vec<(twin::Op, ID3D12Resource, Arc<twin::Twin>, [u64; 3], Vec<([u64; 3], u32)>, bool)> = Vec::new();
    // Intra-list `depth_alias` re-initialisations emitted immediately before `sc.out`.
    let mut intra_pre: Vec<(usize, bool)> = Vec::new();
    let mut intra_flush = false;
    let layouts_active = layouts::on();
    let track_own = cfg!(debug_assertions) || !layouts_active;
    let draw_facts_on = draw_facts_wanted();
    let real_this = real_of(this);
    let mut touched_stack = [0usize; 16];
    let mut touched_len = 0usize;
    let mut touched_overflow: Vec<usize> = Vec::new();
    static ENHANCED_LOG_OPEN: AtomicBool = AtomicBool::new(true);
    static ENHANCED_LOGGED: AtomicU32 = AtomicU32::new(0);
    let log_enhanced = ENHANCED_LOG_OPEN.load(Relaxed);
    for g in groups {
        let (ty, count, at) = (g[0] as u32, (g[0] >> 32) as u32, g[1] as *const u64);
        let (words, res) = match ty {
            0 => (2, usize::MAX),
            1 => (8, 3),
            2 => (5, 2),
            t => {
                host::log!("gfx: an enhanced barrier group of type {t}");
                host::stop!("gfx: an enhanced barrier group of a type Direct3D 12 does not have (the call's groups from it left out)", break);
            }
        };
        let src = unsafe { std::slice::from_raw_parts(at, words * count as usize) };
        let start = sc.words.len();
        sc.words.reserve(src.len());
        for raw_e in src.chunks(words) {
            if log_enhanced {
                if ENHANCED_LOGGED.fetch_add(1, Relaxed) < 32 {
                    let w: Vec<u32> = raw_e.iter().flat_map(|&q| [q as u32, (q >> 32) as u32]).collect();
                    host::log!("gfx: enhanced barrier type {ty}: {w:x?}");
                } else {
                    ENHANCED_LOG_OPEN.store(false, Relaxed);
                }
            }
            if ty == 0 {
                sc.words.extend_from_slice(raw_e);
                continue;
            }
            let o = raw_e[res] as *mut c_void;
            let is_res = kind_of(o) == Some(Kind::Resource);
            let real_o = real_of(o);
            if is_res && !real_o.is_null() {
                let r_u = real_o as usize;
                if !touched_stack[..touched_len].contains(&r_u) && !touched_overflow.contains(&r_u) {
                    if touched_len < touched_stack.len() {
                        touched_stack[touched_len] = r_u;
                        touched_len += 1;
                    } else {
                        touched_overflow.push(r_u);
                    }
                }
            }
            still_home(o, "an enhanced barrier");
            if ty == 1 && is_res && pre_resource(o).streamed.load(Relaxed) {
                STREAMED_BARRIERS.hit();
                continue;
            }
            if ty == 2 && is_res {
                let rp = pre_resource(o);
                if let Some(parts) = rp.parts_arc() {
                    // A card part takes the game's buffer barrier as given. A part in PC memory (the
                    // game's pools opened for the card, mem's pieces; lane I2's F21, F23: where the
                    // argument and record buffers live) is a window of a home many game buffers
                    // share, which gfx's own legacy moves (states.rs) also name: the game's barrier
                    // there is sent as a global one with its own sync and access (lane S, round 3h).
                    if BUFFER_BARRIER_LINES.load(Relaxed) < 32 && BUFFER_BARRIER_LINES.fetch_add(1, Relaxed) < 32 {
                        let ps: Vec<String> = parts.iter().map(|p| format!("+{:#x} {} bytes {} {:p}", p.offset, p.len, if p.card { "card" } else { "PC home" }, p.res.as_raw())).collect();
                        host::log!("gfx: the game's buffer barrier on {:#x} (list {}): sync {:#x} -> {:#x}, access {:#x} -> {:#x}; parts {ps:?}", rp.at.load(Relaxed), object_name(real_this), raw_e[0] as u32, (raw_e[0] >> 32) as u32, raw_e[1] as u32, (raw_e[1] >> 32) as u32);
                    }
                    // One entry per real card resource (two parts can share one).
                    let mut sent_stack = [0usize; 8];
                    let mut sent_len = 0usize;
                    let mut sent_overflow: Vec<usize> = Vec::new();
                    for p in parts.iter().filter(|p| p.card) {
                        let pr = p.res.as_raw() as usize;
                        if !touched_stack[..touched_len].contains(&pr) && !touched_overflow.contains(&pr) {
                            if touched_len < touched_stack.len() {
                                touched_stack[touched_len] = pr;
                                touched_len += 1;
                            } else {
                                touched_overflow.push(pr);
                            }
                        }
                        if sent_stack[..sent_len].contains(&pr) || sent_overflow.contains(&pr) {
                            continue;
                        }
                        if sent_len < sent_stack.len() {
                            sent_stack[sent_len] = pr;
                            sent_len += 1;
                        } else {
                            sent_overflow.push(pr);
                        }
                        let mut buf = [0u64; 5];
                        buf.copy_from_slice(raw_e);
                        (buf[2], buf[3], buf[4]) = (pr as u64, 0, u64::MAX);
                        sc.words.extend_from_slice(&buf);
                    }
                    if parts.iter().any(|p| !p.card) {
                        let win_write = ((raw_e[1] as u32) | ((raw_e[1] >> 32) as u32))
                            & (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
                                | D3D12_BARRIER_ACCESS_COPY_DEST.0
                                | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
                                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32
                            != 0;
                        if win_write {
                            for p in parts.iter().filter(|p| !p.card) {
                                let pr = p.res.as_raw() as usize;
                                if writers::is_window_part_raw(pr) && !touched_stack[..touched_len].contains(&pr) && !touched_overflow.contains(&pr) {
                                    if touched_len < touched_stack.len() {
                                        touched_stack[touched_len] = pr;
                                        touched_len += 1;
                                    } else {
                                        touched_overflow.push(pr);
                                    }
                                }
                            }
                        }
                        BUFFER_BARRIERS_PC.hit();
                        // A side with sync NONE takes SYNC_ALL, its access as given (as a buffer's
                        // below): the home was accessed earlier in the submission through other windows.
                        let mut g = [raw_e[0], raw_e[1]];
                        for side in [0, 32] {
                            if (g[0] >> side) as u32 == 0 {
                                g[0] |= (D3D12_BARRIER_SYNC_ALL.0 as u32 as u64) << side;
                            }
                        }
                        if push_or_merge_global(&mut sc.globals, g) {
                            GLOBAL_MERGED_IN_CALL.hit();
                        }
                    }
                    continue;
                }
            }
            let mut e_buf = [0u64; 8];
            e_buf[..words].copy_from_slice(raw_e);
            e_buf[res] = real_o as u64;
            let e = &mut e_buf[..words];
            if ty == 2 {
                note_shared_area_barrier(e[2] as usize);
            }
            let game_words = if ty == 1 && draw_facts_on {
                let mut gw = [0u64; 8];
                gw.copy_from_slice(e);
                Some(gw)
            } else {
                None
            };
            let mut leave_idx: Option<usize> = None;
            if ty == 1 {
                // LayoutBefore and LayoutAfter: word 2's halves. 31 on either side is the same
                // substitution (`layout31`), so the game's "into 31" and its later "out of 31"
                // name one real layout by construction. The layouts the layer holds are
                // `layouts`' (fed below, after every rewrite here). Off (`VICTORY_LAYOUTS=0`):
                // the whole texture's "after" is kept per list and given to the texture at the
                // list's submission (`whole_layouts`, `submitted_layouts`), read by the present,
                // the read-backs and the out-of-31 check.
                let (gb, ga) = (e[2] as u32, (e[2] >> 32) as u32);
                let (mut before, mut after) = (console_layout(gb), console_layout(ga));
                count_undefined(o, before, after, e[7] as u32);
                // The same depth textures: a barrier into or out of the unordered or target layout
                // names depth-write on that side (sync all, access and layout depth-stencil write).
                // ponytail: the shader writes the console makes there do not reach the texture; the
                // PC form is a twin colour texture copied into the depth one (lane C).
                let is_twin_side = twin::is_twin_layout(before) || twin::is_twin_layout(after);
                let rp_tex = try_pre_resource(o);
                let maybe_twin = rp_tex.map_or(true, |r| r.has_twin.load(Acquire));
                let twinned = if is_twin_side && maybe_twin && twin::ANY.load(Relaxed) {
                    twin::of(real_o as usize)
                } else {
                    None
                };
                if let Some(t) = twinned {
                    let sub = [e[4], e[5], e[6]];
                    if let Some(op) = twin::rewrite_tracked(e, real_o as usize, &t, &mut before, &mut after, Some(&pre_list(this).twin_state)) {
                        if TWIN_BARRIER_LINES.load(Relaxed) < 64 && TWIN_BARRIER_LINES.fetch_add(1, Relaxed) < 64 {
                            host::log!("gfx: present {}: depth twin {op:?} on {o:p}, game layouts {gb} -> {ga}, subresources {sub:x?}", host::meter::presents());
                        }
                        if op == twin::Op::Leave {
                            leave_idx = Some(twin_ops.len());
                        }
                        twin_ops.push((op, unsafe { typed::<ID3D12Resource>(o) }.clone(), t, sub, Vec::new(), false));
                    }
                } else if is_twin_side {
                    // A target or unordered layout on a texture whose flag for it went in
                    // `pc_desc1` (the card cannot take it): a depth texture without a twin takes
                    // depth-write there, any other the common layout.
                    let cached = rp_tex.map_or(0, |r| r.desc_flags.load(Relaxed));
                    let fl = if cached != 0 {
                        (cached - 1) as i32
                    } else {
                        pc_desc_of(o).map_or(!0, |d| d.Flags.0)
                    };
                    let depth = fl & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
                    for (side, l) in [(0u32, &mut before), (32, &mut after)] {
                        let need = match *l {
                            2 => D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0,
                            3 | 20 | 26 => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0,
                            _ => continue,
                        };
                        if fl & need != 0 {
                            // Native depth-UAV textures keep ALLOW_UNORDERED_ACCESS (so layouts
                            // 3/20/26 pass straight through), while RENDER_TARGET (2) lacks
                            // ALLOW_RENDER_TARGET and is still remapped below.
                            continue;
                        }
                        let (layout, sync, access) = if depth {
                            DEPTH_WRITTEN.hit();
                            (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0, D3D12_BARRIER_SYNC_ALL.0, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0)
                        } else {
                            FLAGLESS_LAYOUTS.hit();
                            (D3D12_BARRIER_LAYOUT_COMMON.0, (e[0] >> side) as u32 as i32, D3D12_BARRIER_ACCESS_COMMON.0)
                        };
                        *l = layout as u32;
                        e[0] = e[0] & !(0xffff_ffffu64 << side) | (sync as u32 as u64) << side;
                        e[1] = e[1] & !(0xffff_ffffu64 << side) | (access as u32 as u64) << side;
                    }
                } else {
                    // Non-twin barrier on a texture: if tracked `in_step`, keep only across
                    // strictly read-only layouts & accesses with no DISCARD flag.
                    pre_list(this).twin_state.note_non_twin_barrier(
                        real_o as usize,
                        before,
                        after,
                        e[1] as u32,
                        (e[1] >> 32) as u32,
                        (e[7] as u32 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32) != 0,
                        [e[4], e[5], e[6]],
                    );
                }
                // Only inspect recorded layout when the barrier actually exits console layout 31.
                if gb == 31 {
                    let known = if track_own {
                        own_layout(this, o)
                    } else {
                        layouts::own_at_sub(this, real_o, 0)
                    }
                    .or_else(|| texture_layout(o));
                    if known.is_some_and(|l| l != before) && LAYOUT_DISAGREES.hit() <= 8 {
                        host::log!("gfx: a barrier out of layout 31 on {o:p} where gfx last recorded layout {} (lists recorded out of their run order, or the game's 31 is not where it left the texture)", known.unwrap());
                    }
                }
                e[2] = before as u64 | (after as u64) << 32;
                trace::note(this, trace::What::TextureBarrier, o as u64, e[2], e[4]);
                if track_own {
                    let first = e[4] as u32;
                    let num_mips = (e[4] >> 32) as u32;
                    let mut own = pre_list(this).own_layouts.lock().unwrap();
                    if first == u32::MAX && num_mips == 0 {
                        own.retain(|t| t.0 != o as usize);
                        own.push((o as usize, u32::MAX, after));
                    } else if num_mips == 0 {
                        own.retain(|t| !(t.0 == o as usize && t.1 == first));
                        own.push((o as usize, first, after));
                    } else {
                        for m in first..first.saturating_add(num_mips.min(16)) {
                            own.retain(|t| !(t.0 == o as usize && t.1 == m));
                            own.push((o as usize, m, after));
                        }
                    }
                }
                // Subresources word 4: IndexOrFirstMipLevel u32::MAX with no count is the whole texture.
                if !layouts_active && e[4] as u32 == u32::MAX && is_res {
                    let real = real_o as usize;
                    let mut whole = pre_list(this).whole_layouts.lock().unwrap();
                    whole.retain(|t| t.0 != real);
                    whole.push((real, after));
                }
                if gb == 31 || ga == 31 {
                    layout31_log(o, e, gb, ga);
                }
                // Diag: both halves of the 1334 class of the game's own (a barrier from
                // SHADER_RESOURCE where the layer holds DIRECT_QUEUE_GENERIC_READ, a depth texture
                // with stencil: s-on, runs 1, 8): the game's barriers into and out of that layout.
                let dq_read = D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32;
                if (before == dq_read || after == dq_read) && DQ_READ.hit() <= 24 {
                    let d = unsafe { ID3D12Resource::from_raw_borrowed(&real_o) }.map(|r| unsafe { r.GetDesc() });
                    host::log!("gfx: a texture barrier with DIRECT_QUEUE_GENERIC_READ on {:p} ({}): game layouts {gb} -> {ga}, sent {before} -> {after}, subresources word {:#x}, on list {}", real_o, d.map_or(String::new(), |d| format!("{}x{} format {} flags {:#x}", d.Width, d.Height, d.Format.0, d.Flags.0)), e[4], object_name(real_this));
                }
            }
            for side in [0, 32] {
                if (e[0] >> side) as u32 != 0 {
                    continue;
                }
                if ty == 1 && (e[1] >> side) as u32 == D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 {
                    let layout = (e[2] >> side) as u32;
                    match layout_access(layout) {
                        Some(access) => {
                            e[1] = e[1] & !(0xffff_ffffu64 << side) | (access.0 as u32 as u64) << side;
                            if layout == D3D12_BARRIER_LAYOUT_COMMON.0 as u32 {
                                PARKED_COMMON.hit();
                            } else {
                                PARKED_IN_LAYOUT.hit();
                            }
                        }
                        None if layout == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32 && undefined_synced() => {
                            UNDEFINED_SYNCED[side as usize / 32].hit();
                        }
                        None => {
                            if NO_ACCESS_KEPT.hit() <= 8 {
                                host::log!("gfx: a texture barrier side with no access and sync NONE kept on {o:p}: layout {layout:#x} ({} side), subresources word {:#x}", if side == 0 { "before" } else { "after" }, e[4]);
                            }
                            continue;
                        }
                    }
                }
                e[0] |= (D3D12_BARRIER_SYNC_ALL.0 as u32 as u64) << side;
                SYNC_NONE.hit();
            }
            let mut discard_added = false;
            if ty == 1 {
                let real_u = e[3] as usize;
                let (lb, la) = (e[2] as u32, (e[2] >> 32) as u32);
                let maybe_aliased = depth_alias::any_live()
                    && (e[3] != real_o as u64 || try_pre_resource(o).map_or(true, |r| r.is_depth_aliased.load(Acquire)));
                if let Some(span) = maybe_aliased.then(|| depth_alias::span_of(real_u)).flatten() {
                    let dsw = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
                    let ua = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32;
                    let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
                    let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
                    let discard_flag = D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32;
                    if let Some(idx) = leave_idx {
                        // `Op::Leave` runs `twin::leave_batch` right before `sc.out`. Record the
                        // depth touch *before* `layouts::note_with_shape` so an intra-list eviction
                        // sets `first = UNDEF` / `last = COMMON` and prevents `layouts::fixup` from
                        // touching this evicted depth ahead of the list.
                        let depth_intra = depth_alias::record_touch(real_this as usize, real_u, common, false).is_some_and(|(_, intra)| intra);
                        twin_ops[idx].5 = depth_intra;
                        if depth_intra && layouts_active {
                            layouts::note_intra_reinit(real_this, real_u as *mut c_void, common);
                        }
                    } else {
                        if lb == undef && span.is_depth && la == dsw && (e[7] as u32 & discard_flag) == 0 {
                            e[7] |= discard_flag as u64;
                            discard_added = true;
                        }
                        let whole_sub = e[4] as u32 == u32::MAX && (e[4] >> 32) as u32 == 0;
                        let already_reinit = lb == undef && whole_sub && (!span.is_depth || (la == dsw && (e[7] as u32 & discard_flag) != 0));
                        let intra = depth_alias::record_touch(real_this as usize, real_u, lb, already_reinit).is_some_and(|(_, intra)| intra);
                        if intra {
                            if !already_reinit {
                                intra_pre.push((real_u, span.is_depth));
                                if layouts_active {
                                    layouts::note_intra_reinit(real_this, real_u as *mut c_void, if span.is_depth { dsw } else { ua });
                                }
                            } else {
                                intra_flush = true;
                                if layouts_active {
                                    layouts::note_intra_reinit(real_this, real_u as *mut c_void, undef);
                                }
                            }
                        }
                    }
                } else if undefined_discard() {
                    note_shared_area_barrier(real_u);
                    let target = la == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32 || la == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32;
                    if lb == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32 && target && e[1] as u32 == D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 && e[7] as u32 & D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32 == 0 {
                        if !discard_first_only() || layouts::first_discard(e[3] as *mut c_void, [e[4], e[5], e[6]]) {
                            e[7] |= D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32 as u64;
                            discard_added = true;
                            UNDEFINED_DISCARDS.hit();
                        } else {
                            UNDEFINED_KEPT.hit();
                        }
                    }
                }
            }
            if let Some(gw) = game_words {
                let w = |e: &[u64]| format!("sync {:#x} -> {:#x}, access {:#x} -> {:#x}, layout {} -> {}, subresources {:x?}, flags {:#x}", e[0] as u32, (e[0] >> 32) as u32, e[1] as u32, (e[1] >> 32) as u32, e[2] as u32 as i32, (e[2] >> 32) as u32 as i32, [e[4] as u32, (e[4] >> 32) as u32, e[5] as u32, (e[5] >> 32) as u32, e[6] as u32, (e[6] >> 32) as u32], e[7] as u32);
                barrier_fact(real_o as usize, format!("present {}, list {this:p}: game [{}]; sent [{}]", host::meter::presents(), w(&gw), w(e)));
            }
            if ty == 1 && layouts_active {
                // The layout model (lane S, round 3): sent from the layout this list left each
                // subresource in, where it touched it before; else the game's, checked at submit.
                let same_res = e[3] == real_o as u64;
                let rp = same_res.then(|| try_pre_resource(o)).flatten();
                let made = match rp.map_or(0, |r| r.layout.load(Relaxed)) {
                    0 => D3D12_BARRIER_LAYOUT_COMMON.0 as u32,
                    l => l - 1,
                };
                let (before, after) = (e[2] as u32, (e[2] >> 32) as u32);
                let noted = layouts::note_with_shape(
                    real_this,
                    e[3] as *mut c_void,
                    made,
                    [e[4], e[5], e[6]],
                    before,
                    after,
                    rp.map(|r| &r.layout_shape),
                );
                if let Some(idx) = leave_idx {
                    // `twin::leave` runs right before `out` and transitions each subresource from
                    // its real list-tracked layout `b` into `COMMON` (COPY_DEST), then copies
                    // twin -> depth, so `out` always sees `before = COMMON`.
                    twin_ops[idx].4 = noted.to_vec();
                }
                for &(sub, b) in noted.as_slice() {
                    let mut x = [0u64; 8];
                    x.copy_from_slice(e);
                    (x[4], x[5], x[6]) = (sub[0], sub[1], sub[2]);
                    if leave_idx.is_none() && b != before {
                        // (the flag added above is for a before side that is undefined)
                        if discard_added && b != u32::MAX {
                            x[7] &= !(D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32 as u64);
                        }
                        let access = if b == u32::MAX { D3D12_BARRIER_ACCESS_NO_ACCESS } else { layout_access(b).unwrap_or(D3D12_BARRIER_ACCESS_COMMON) };
                        x[0] = x[0] & !0xffff_ffff | D3D12_BARRIER_SYNC_ALL.0 as u32 as u64;
                        x[1] = x[1] & !0xffff_ffff | access.0 as u32 as u64;
                        x[2] = b as u64 | (after as u64) << 32;
                    }
                    sc.words.extend_from_slice(&x);
                }
                continue;
            }
            sc.words.extend_from_slice(e);
        }
        let k = ((sc.words.len() - start) / words) as u32;
        if k > 0 {
            sc.groups.push((ty, k, start));
        }
    }
    if !sc.globals.is_empty() {
        // Diag (lane S, round 3i): the sync points these add, and those joining could save.
        if sc.groups.is_empty() {
            GLOBAL_ONLY.hit();
        }
        for g in sc.globals.chunks(2) {
            if trace::global(this, g[0], g[1]) {
                GLOBAL_JOINABLE.hit();
            }
        }
        let k = (sc.globals.len() / 2) as u32;
        let start = sc.words.len();
        sc.words.extend_from_slice(&sc.globals);
        sc.groups.push((0, k, start));
    }
    let base_ptr = sc.words.as_ptr();
    let mut total_barriers = 0u64;
    for &(ty, k, start) in &sc.groups {
        total_barriers += k as u64;
        sc.out.push([ty as u64 | (k as u64) << 32, unsafe { base_ptr.add(start) } as u64]);
    }
    ENHANCED_BARRIERS.add(total_barriers);
    if touched_len > 0 {
        writers::touch_batch(real_this, &touched_stack[..touched_len]);
        if !touched_overflow.is_empty() {
            writers::touch_batch(real_this, &touched_overflow);
        }
    }
    if sc.out.is_empty() {
        return;
    }
    let l7_raw = list7_raw_of(this, real_this);
    if let Some(raw) = l7_raw {
        if let Some(l) = unsafe { ID3D12GraphicsCommandList7::from_raw_borrowed(&raw) } {
            if !twin_ops.is_empty() {
                let leaves: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3], &[([u64; 3], u32)], bool)> = twin_ops
                    .iter()
                    .filter(|(op, ..)| *op == twin::Op::Leave)
                    .map(|(_, d, t, sub, leave_subs, depth_intra)| (d, t.as_ref(), *sub, leave_subs.as_slice(), *depth_intra))
                    .collect();
                if !leaves.is_empty() {
                    twin::leave_batch(real_this, l, &leaves);
                }
            }
            if !intra_pre.is_empty() {
                let is_direct = unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT;
                let mut flushed = false;
                for &(real_u, is_depth) in &intra_pre {
                    if is_depth && !is_direct {
                        depth_alias::COMPUTE_INTRA_SKIP.hit();
                    } else {
                        emit_inline_alias_reinit(l, real_u, is_depth, None);
                        flushed = true;
                    }
                }
                if !flushed {
                    depth_alias::emit_global_flush(l);
                }
            } else if intra_flush {
                depth_alias::emit_global_flush(l);
            }
            unsafe { (Interface::vtable(l).Barrier)(raw, sc.out.len() as u32, sc.out.as_ptr() as *const D3D12_BARRIER_GROUP) };
            if !twin_ops.is_empty() {
                let enters: Vec<(&ID3D12Resource, &twin::Twin, [u64; 3])> = twin_ops
                    .iter()
                    .filter(|(op, ..)| *op == twin::Op::Enter)
                    .map(|(_, d, t, sub, ..)| (d, t.as_ref(), *sub))
                    .collect();
                if !enters.is_empty() {
                    twin::enter_batch(real_this, l, &enters);
                }
                for (op, _, t, ..) in &twin_ops {
                    match *op {
                        twin::Op::Inside => twin::inside(real_this, l, t),
                        twin::Op::ActivateTwin => twin::activate_twin(real_this, l, t),
                        _ => {}
                    }
                }
            }
            return;
        }
    }
    host::stop!("gfx: enhanced barriers on a list without ID3D12GraphicsCommandList7", ());
}

unsafe extern "system" fn list_compute_root_signature(this: *mut c_void, s: *mut c_void) {
    let _ours = crate::ours_sampled(90, "list_compute_root_signature");
    let lp = pre_list(this);
    let prev = lp.compute_root.swap(s, Relaxed);
    trace::note(this, trace::What::RootSignature { compute: true }, s as u64, root_key_of(s), 0);
    if engine::on() {
        if prev == s && !s.is_null() {
            return;
        }
        lp.ceng.lock().unwrap().signature_lazy(s as usize, || places_of(s, true));
        return;
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetComputeRootSignature)(r, real_of(s));
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.remainder), views::remainders_va()) {
            (v.SetComputeRootShaderResourceView)(r, i, va);
        }
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.facts), views::facts_va()) {
            (v.SetComputeRootShaderResourceView)(r, i, va);
        }
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.slots), views::slot_table_va()) {
            (v.SetComputeRootShaderResourceView)(r, i, va);
        }
    }
}
// exe: C-01#17
unsafe extern "system" fn list_graphics_root_signature(this: *mut c_void, s: *mut c_void) {
    let _ours = crate::ours_sampled(91, "list_graphics_root_signature");
    let lp = pre_list(this);
    let prev = lp.graphics_root.swap(s, Relaxed);
    trace::note(this, trace::What::RootSignature { compute: false }, s as u64, root_key_of(s), 0);
    // Engine runs: the PC list holds the drawing pipeline's engine root signature (set at its
    // draw), not the title's; the title's root arguments stay as they are (engine.rs ListState).
    if engine::on() {
        if prev == s && !s.is_null() {
            return;
        }
        lp.eng.lock().unwrap().signature_lazy(s as usize, || places_of(s, false));
        return;
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetGraphicsRootSignature)(r, real_of(s));
        if let Some(i) = root_info(s).and_then(|i| i.fade) {
            let m = !lp.fade.load(Relaxed);
            (v.SetGraphicsRoot32BitConstants)(r, i, 2, &m as *const u64 as *const c_void, 0);
        }
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.remainder), views::remainders_va()) {
            (v.SetGraphicsRootShaderResourceView)(r, i, va);
        }
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.facts), views::facts_va()) {
            (v.SetGraphicsRootShaderResourceView)(r, i, va);
        }
        if let (Some(i), Some(va)) = (root_info(s).and_then(|i| i.slots), views::slot_table_va()) {
            (v.SetGraphicsRootShaderResourceView)(r, i, va);
        }
    }
}
/// A title root signature's places on one side (None: no signature, or no place map).
fn places_of(s: *mut c_void, compute: bool) -> Option<Arc<[places::Slot]>> {
    try_pre_root(s).and_then(|r| r.places.get()).map(|p| if compute { p.compute.clone() } else { p.graphics.clone() })
}
/// gfx's key of a title root signature (its blob's hash; 0: none), for the call trace.
fn root_key_of(s: *mut c_void) -> u64 {
    try_pre_root(s).and_then(|r| r.root_key.get().copied()).unwrap_or(0)
}
fn root_info<'a>(s: *mut c_void) -> Option<&'a roots::RootInfo> {
    try_pre_root(s).and_then(|r| r.root.get())
}
// exe: C-01#17
/// A bound table's handle: a game view-table address becomes its host range; a sampler table's
/// handle is already a real one.
fn table_handle(h: u64) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    views::get().and_then(|v| v.host_table(h)).unwrap_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: h })
}
/// For a table that holds constant buffers: (the starts parameter, the table's place in it, its
/// host start), the root constant converted shaders index the remainder table from (roots.rs).
fn table_start(s: *mut c_void, root: u32, h: u64) -> Option<(u32, u32, u32)> {
    let info = root_info(s)?;
    let k = (*info.table.get(root as usize)?)?;
    let Some(start) = views::get().and_then(|v| v.table_start(h)) else {
        host::log!("gfx: a table of constant buffers bound at {h:#x}");
        host::stop!("gfx: a view table bound outside the game's view table (no remainder or facts slots; none set)", return None);
    };
    Some((info.starts?, k, start))
}
// exe: X-230, X-240
/// Slots 35/36, SetCompute/GraphicsRootDescriptorTable(root, handle): the path the game takes
/// whenever the list's packet buffer is full, which ours always is.
unsafe extern "system" fn list_compute_table(this: *mut c_void, root: u32, h: u64) {
    let _ours = crate::ours_sampled(92, "list_compute_table");
    trace::note(this, trace::What::Table { compute: true }, root as u64, h, 0);
    writewatch::table_bound(h);
    views::bound(this, h);
    let lp = pre_list(this);
    if engine::on() {
        return lp.ceng.lock().unwrap().table(root, h);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetComputeRootDescriptorTable)(r, root, table_handle(h));
        if let Some((p, k, start)) = table_start(lp.compute_root.load(Relaxed), root, h) {
            (v.SetComputeRoot32BitConstant)(r, p, start, k);
        }
    }
}
unsafe extern "system" fn list_graphics_table(this: *mut c_void, root: u32, h: u64) {
    let _ours = crate::ours_sampled(93, "list_graphics_table");
    trace::note(this, trace::What::Table { compute: false }, root as u64, h, 0);
    writewatch::table_bound(h);
    views::bound(this, h);
    let lp = pre_list(this);
    if tables_tracked() {
        if let Some(t) = lp.tables.get(root as usize) {
            t.store(h, Relaxed);
        }
    }
    if engine::on() {
        return lp.eng.lock().unwrap().table(root, h);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetGraphicsRootDescriptorTable)(r, root, table_handle(h));
        if let Some((p, k, start)) = table_start(lp.graphics_root.load(Relaxed), root, h) {
            (v.SetGraphicsRoot32BitConstant)(r, p, start, k);
        }
    }
}

/// A root constant buffer's address: its home's card address (the parameter is a raw root SRV).
fn root_view_address(addr: u64, access: mem::Access) -> u64 {
    if addr == 0 {
        return 0;
    }
    root_view(addr, access).0
}

static ROOT_VIEWS_SHORT: host::Counter = host::Counter::new("gfx: root views with under 16 bytes behind them (bound to the sink buffer, limit 0)");

/// A root view's card address and the bytes behind it to the end of its home, saturated to
/// u32::MAX (lane G's USER_ROOT_LIMIT: no access of the program leaves them). No home, a
/// texture's home or under 16 bytes: the sink buffer and 0 (every read gives 0, no write lands).
pub(crate) fn root_view(addr: u64, access: mem::Access) -> (u64, u32) {
    let _part = part_sampled(202, "part root view address (mem::gpu_at)");
    let Some((gpu, bytes)) = mem::gpu_at(addr, access, 0).filter(|&(gpu, _)| gpu != 0) else {
        if host::go_on("gfx: a root view at an address with no home (bound to the sink buffer)") {
            host::log!("gfx: root view at {addr:#x} has no home");
        }
        return (sink_va(), 0);
    };
    let bytes = bytes + gpu % 4;
    if gpu % 4 != 0 && host::go_on("gfx: a root view off the 4-byte line (bound at the line below)") {
        host::log!("gfx: root view at {addr:#x}, card address {gpu:#x}");
    }
    if bytes < 16 {
        ROOT_VIEWS_SHORT.hit();
        return (sink_va(), 0);
    }
    (gpu & !3, bytes.min(u32::MAX as u64) as u32)
}

/// What a root view, index or vertex buffer with no home is bound to: a zeroed card buffer of
/// `SINK` bytes the card may read and write (0: none could be made).
// ponytail: one 4 MiB buffer; a game view larger than it reads past it (none seen).
pub(crate) const SINK: u64 = 4 << 20;
pub(crate) fn sink_va() -> u64 {
    static S: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    S.get_or_init(|| {
        let dev = device()?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: SINK, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        unsafe { dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.ok()?;
        r
    }).as_ref().map_or(0, |r| unsafe { r.GetGPUVirtualAddress() })
}
/// Slots 43-46, SetCompute/GraphicsRootShaderResourceView and ...UnorderedAccessView(root,
/// address): the game's address made the card address of its home (the ring place first).
unsafe extern "system" fn list_compute_root_srv(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(94, "list_compute_root_srv");
    trace::note(this, trace::What::RootView { compute: true, kind: 1 }, root as u64, addr, 0);
    if engine::on() {
        return pre_list(this).ceng.lock().unwrap().view(root, addr);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetComputeRootShaderResourceView)(r, root, root_view_address(addr, mem::Access::Read))
    }
}
unsafe extern "system" fn list_graphics_root_srv(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(95, "list_graphics_root_srv");
    trace::note(this, trace::What::RootView { compute: false, kind: 1 }, root as u64, addr, 0);
    if draw_facts_wanted() && (root as usize) < 8 {
        let mut a = LAST_ROOT_SRVS.get();
        a[root as usize] = addr;
        LAST_ROOT_SRVS.set(a);
    }
    if engine::on() {
        return pre_list(this).eng.lock().unwrap().view(root, addr);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        (v.SetGraphicsRootShaderResourceView)(r, root, root_view_address(addr, mem::Access::Read))
    }
}
unsafe extern "system" fn list_compute_root_uav(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(96, "list_compute_root_uav");
    trace::note(this, trace::What::RootView { compute: true, kind: 2 }, root as u64, addr, 0);
    if engine::on() {
        return pre_list(this).ceng.lock().unwrap().view(root, addr);
    }
    let (gpu, limit) = if addr == 0 { (0, 0) } else { root_view(addr, mem::Access::Write) };
    if limit != 0 {
        bufwrites::record(addr, limit as u64, bufwrites::KIND_ROOT_UAV);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        if addr != 0 {
            writers::note_list_window_write(r, addr);
        }
        (v.SetComputeRootUnorderedAccessView)(r, root, gpu)
    }
}
unsafe extern "system" fn list_graphics_root_uav(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(97, "list_graphics_root_uav");
    trace::note(this, trace::What::RootView { compute: false, kind: 2 }, root as u64, addr, 0);
    if engine::on() {
        return pre_list(this).eng.lock().unwrap().view(root, addr);
    }
    let (gpu, limit) = if addr == 0 { (0, 0) } else { root_view(addr, mem::Access::Write) };
    if limit != 0 {
        bufwrites::record(addr, limit as u64, bufwrites::KIND_ROOT_UAV);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        if addr != 0 {
            writers::note_list_window_write(r, addr);
        }
        (v.SetGraphicsRootUnorderedAccessView)(r, root, gpu)
    }
}
/// Slots 41/42, SetCompute/GraphicsRootConstantBufferView(root, address): raw root SRVs (roots.rs).
unsafe extern "system" fn list_compute_root_cbv(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(98, "list_compute_root_cbv");
    trace::note(this, trace::What::RootView { compute: true, kind: 0 }, root as u64, addr, 0);
    if engine::on() {
        return pre_list(this).ceng.lock().unwrap().view(root, addr);
    }
    let gpu = root_view_address(addr, mem::Access::Read);
    unsafe {
        let (v, r) = pc::<List>(this);
        if !real_constants() {
            return (v.SetComputeRootShaderResourceView)(r, root, gpu);
        }
        if gpu % 256 != 0 && off_256("a compute root constant buffer", addr, gpu, &ROOT_CBVS_OFF256) {
            return;
        }
        (v.SetComputeRootConstantBufferView)(r, root, gpu)
    }
}
unsafe extern "system" fn list_graphics_root_cbv(this: *mut c_void, root: u32, addr: u64) {
    let _ours = crate::ours_sampled(99, "list_graphics_root_cbv");
    trace::note(this, trace::What::RootView { compute: false, kind: 0 }, root as u64, addr, 0);
    if engine::on() {
        return pre_list(this).eng.lock().unwrap().view(root, addr);
    }
    let gpu = root_view_address(addr, mem::Access::Read);
    unsafe {
        let (v, r) = pc::<List>(this);
        if !real_constants() {
            return (v.SetGraphicsRootShaderResourceView)(r, root, gpu);
        }
        if gpu % 256 != 0 && off_256("a graphics root constant buffer", addr, gpu, &ROOT_CBVS_OFF256) {
            return;
        }
        (v.SetGraphicsRootConstantBufferView)(r, root, gpu)
    }
}

static CLEARS: host::Counter = host::Counter::new("gfx: target clears (list slots 51, 52)");

// exe: X-397, X-398
/// Slot 51, ClearDepthStencilView(handle, flags, depth, stencil, rect count, rects), in the game's
/// clear pass; the handle is the game's, in one of its heaps.
unsafe extern "system" fn list_clear_depth(this: *mut c_void, h: D3D12_CPU_DESCRIPTOR_HANDLE, flags: D3D12_CLEAR_FLAGS, depth: f32, stencil: u8, n: u32, rects: *const RECT) {
    let _ours = crate::ours_at(100, "list_clear_depth");
    sched::before_work(this);
    CLEARS.hit();
    unsafe {
        let (v, r) = pc::<List>(this);
        let Some(h) = dest(h) else { return };
        LAST_DS_CLEAR.set((h.ptr, flags.0, stencil, n));
        writers::through(r, &[h.ptr]);
        if let Some((real_dsv, _)) = writers::view_info(h.ptr) {
            pre_list(this).twin_state.note_clear_depth(real_dsv, n == 0 || rects.is_null());
        }
        if let Some(real) = dsv_aliased_lookup(h.ptr) {
            note_list_alias_command(this, real, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32);
        }
        for (k, at) in clear_rects(n, rects) {
            (v.ClearDepthStencilView)(r, h, D3D12_CLEAR_FLAGS(flags.0 & 3), depth, stencil, k, at)
        }
    }
}
/// Slot 52, ClearRenderTargetView(handle, colour, rect count, rects).
unsafe extern "system" fn list_clear_target(this: *mut c_void, h: D3D12_CPU_DESCRIPTOR_HANDLE, colour: *const [f32; 4], n: u32, rects: *const RECT) {
    let _ours = crate::ours_at(101, "list_clear_target");
    sched::before_work(this);
    let clear_n = CLEARS.hit();
    if clear_n <= 4 && !colour.is_null() {
        host::log!("gfx: target clear {clear_n} to {:?} ({n} rects)", unsafe { *colour });
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        let Some(h) = dest(h) else { return };
        // (orchestrator, run 21) A null target view's writes go nowhere, and Direct3D 12 forbids clearing one
        // (error 646; the debug layer raises an exception that ends the run). The fault is the null
        // view, counted where it is made; the clear of it is not sent.
        if RTV_FORMATS.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&h.ptr)) == Some(&0) {
            NULL_TARGET_CLEARS.hit();
            return;
        }
        writers::through(r, &[h.ptr]);
        for (k, at) in clear_rects(n, rects) {
            (v.ClearRenderTargetView)(r, h, colour as *const f32, k, at)
        }
    }
}

static NULL_TARGET_CLEARS: host::Counter = host::Counter::new("gfx: clears of a null render-target view (not sent: Direct3D 12 forbids them; the null view is the fault)");
static CLEAR_SPLITS: host::Counter = host::Counter::new("gfx: clears with more than 16 rects, made as several clears of at most 16");

/// A clear's rects in calls of at most 16 (NVIDIA ends the process at 64 or more; the console
/// takes any number), or one whole clear for none.
fn clear_rects(n: u32, rects: *const RECT) -> Vec<(u32, *const RECT)> {
    if n == 0 || rects.is_null() {
        return vec![(0, std::ptr::null())];
    }
    if n > 16 {
        CLEAR_SPLITS.hit();
    }
    (0..n).step_by(16).map(|i| ((n - i).min(16), unsafe { rects.add(i as usize) })).collect()
}

/// Slot 50, OMSetRenderTargets: the game's handles made real (one range when `single`).
unsafe extern "system" fn list_render_targets(this: *mut c_void, n: u32, rts: *const D3D12_CPU_DESCRIPTOR_HANDLE, single: BOOL, ds: *const D3D12_CPU_DESCRIPTOR_HANDLE) {
    let _ours = crate::ours_at(102, "list_render_targets");
    let count = if single.as_bool() { n.min(1) } else { n };
    if census_on() {
        // One range: the handles follow the first by the RTV increment.
        let incr = device().map_or(0, |d| unsafe { d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize);
        let first = unsafe { params(rts, count) };
        let hs: Vec<usize> = if single.as_bool() && !first.is_empty() { (0..n as usize).map(|i| first[0].ptr + i * incr).collect() } else { first.iter().map(|h| h.ptr).collect() };
        *pre_list(this).targets.lock().unwrap() = hs.into_iter().map(census_lookup).collect();
    }
    // A handle of none of our heaps: that target left out (counted in dest).
    let real: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = unsafe { params(rts, count) }.into_iter().filter_map(dest).collect();
    let d = (!ds.is_null()).then(|| dest(unsafe { *ds })).flatten();
    LAST_DS.set(d.map_or(0, |d| d.ptr));
    {
        // One range: the real handles follow the first by the PC's increment.
        let incr = device().map_or(0, |d| unsafe { d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize);
        let hs: Vec<usize> = if single.as_bool() && !real.is_empty() { (0..n.min(8) as usize).map(|i| real[0].ptr + i * incr).collect() } else { real.iter().take(8).map(|h| h.ptr).collect() };
        writers::through(real_of(this), &hs);
        present::note_bound_rtvs(&hs);
        if let Some(d) = d {
            writers::through(real_of(this), &[d.ptr]);
            if let Some((real_dsv, ro_dsv)) = writers::view_info(d.ptr) {
                if !ro_dsv {
                    pre_list(this).twin_state.invalidate(real_dsv);
                }
            }
            if let Some(real) = dsv_aliased_lookup(d.ptr) {
                note_list_alias_command(this, real, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32);
            }
        }
        let m = RTV_FORMATS.read().unwrap_or_else(|e| e.into_inner());
        let mut f = [0u32; 8];
        for (i, h) in hs.iter().enumerate() {
            f[i] = m.as_ref().and_then(|m| m.get(h).copied()).unwrap_or(0);
        }
        let lp = pre_list(this);
        lp.set_rt_formats(f);
        lp.rt_dirty.store(true, Relaxed);
    }
    unsafe {
        let (v, r) = pc::<List>(this);
        let n = if real.is_empty() { 0 } else if single.as_bool() { n } else { real.len() as u32 };
        (v.OMSetRenderTargets)(r, n, if real.is_empty() { std::ptr::null() } else { real.as_ptr() }, single, d.as_ref().map_or(std::ptr::null(), |d| d as *const _))
    }
}

static CACHE_CONTROL: host::Counter = host::Counter::new("gfx: list cache-control calls (slots 131, 132) answered with nothing");

// exe: X-116, C-01#18
/// Slots 131 and 132: (flags, flags, start address, size), issued right after a list is made,
/// over the whole address range. They name GPU cache work; a Direct3D 12 list has no cache
/// control of its own, its barriers carry it (theory: gate 1 logs every distinct call).
unsafe extern "system" fn list_cache_control(_this: *mut c_void, a: u32, b: u32, start: u64, size: u64) {
    let _ours = crate::ours_at(103, "list_cache_control");
    static SEEN: Mutex<Vec<(u32, u32, u64, u64)>> = Mutex::new(Vec::new());
    CACHE_CONTROL.hit();
    let k = (a, b, start, size);
    let mut seen = SEEN.lock().unwrap();
    if !seen.contains(&k) && seen.len() < 64 {
        seen.push(k);
        host::log!("gfx: list cache control {a:#x} {b:#x} {start:#x} {size:#x}");
    }
}

// --- Device, queue and runtime calls with nothing to do on a PC. -----------------------------

static DRIVER_HINTS: host::Counter = host::Counter::new("gfx: driver hint calls (device slot 49) answered with nothing");

/// Device slot 49, the console's driver hint: (device, hint, value), called once at device
/// set-up with (0x11f, 1) when the system's version is new enough; the result is not read. Hint
/// 1 would let card memory spill and 12 would rank the card's memory blocks; none has a
/// Direct3D 12 counterpart: accepted, counted, each distinct pair logged.
unsafe extern "system" fn dev_config_knob(_this: *mut c_void, setting: u64, value: u64) -> u64 {
    let _ours = crate::ours_at(104, "dev_config_knob");
    DRIVER_HINTS.hit();
    static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    if first_seen(&SEEN, (setting, value)) {
        host::log!("gfx: console runtime setting {setting:#x} = {value} (device slot 49, a driver hint; no PC counterpart)");
    }
    0
}

static GPU_MEMORY_PRIORITY: host::Counter = host::Counter::new("gfx: GPU memory priority calls (device slot 72) answered with nothing");
static PREFETCHES: host::Counter = host::Counter::new("gfx: list memory prefetch calls (slot 135) answered with nothing");
static PIPELINE_PREFETCHES: host::Counter = host::Counter::new("gfx: list pipeline prefetch calls (slot 136) answered with nothing");
static COMPRESSION_STATES: host::Counter = host::Counter::new("gfx: list resource compression state calls (slot 99) answered with nothing");

/// Device slot 72: (device, priority), one priority for all of the card's memory traffic
/// against the processor's, sound's and storage's in the console's shared memory. A PC card's
/// memory is its own: nothing to weigh. Counted, each distinct value logged.
unsafe extern "system" fn dev_gpu_memory_priority(_this: *mut c_void, priority: u32) -> HRESULT {
    GPU_MEMORY_PRIORITY.hit();
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    if first_seen(&SEEN, priority) {
        host::log!("gfx: GPU memory priority {priority} asked (device slot 72; no PC counterpart)");
    }
    S_OK
}

/// List slot 135: (list, card address, bytes, flags), a hint to load a range into the console
/// card's cache ahead of its use. Nothing goes on the PC list. Counted, the first eight logged.
unsafe extern "system" fn list_prefetch_memory(_this: *mut c_void, at: u64, bytes: u64, flags: u32) {
    if PREFETCHES.hit() <= 8 {
        host::log!("gfx: a list memory prefetch of {bytes:#x} bytes at {at:#x}, flags {flags:#x} (slot 135; answered with nothing)");
    }
}

/// List slot 136: (list, pipeline, bytes, stage flags, flags), the same hint for a pipeline's
/// programs. Counted, the first eight logged.
unsafe extern "system" fn list_prefetch_pipeline(_this: *mut c_void, _pipeline: *mut c_void, bytes: u64, stages: u32, flags: u32) {
    if PIPELINE_PREFETCHES.hit() <= 8 {
        host::log!("gfx: a list pipeline prefetch of {bytes:#x} bytes, stages {stages:#x}, flags {flags:#x} (slot 136; answered with nothing)");
    }
}

/// List slot 99: (list, resource, compression flags, states kept), the title telling the
/// console's runtime that it compressed or expanded a colour, depth or stencil surface by
/// hand. Direct3D 12 keeps that record itself: nothing goes on the PC list. Counted, the first
/// eight logged.
unsafe extern "system" fn list_compression_state(_this: *mut c_void, resource: *mut c_void, flags: u32, keep: u32) {
    if COMPRESSION_STATES.hit() <= 8 {
        host::log!("gfx: a list compression state {flags:#x} (states kept {keep:#x}) for resource {resource:p} (slot 99; answered with nothing)");
    }
}

/// Device slot 119: (device, buffer, 0x80, 0), called only from the game's device-removal
/// handler to fill a 128-byte record it saves; the result is not read. A PC device has its own
/// removal reason (logged): the record stays as the game allocated it.
unsafe extern "system" fn dev_removed_dump(_this: *mut c_void, _at: u64, bytes: u32, _metadata: u64) -> HRESULT {
    let _ours = crate::ours_at(105, "dev_removed_dump");
    host::log!("gfx: the game asks for a {bytes}-byte device-removal record (device slot 119); reason {:?}", device().map(|d| unsafe { d.GetDeviceRemovedReason() }));
    S_OK
}

/// Queue slots 23 and 24: (queue, 0) then (queue), back to back in the game's suspend handler,
/// results not read: the console's queue suspend and resume around the title's suspension. A PC
/// queue is never suspended: nothing to do.
unsafe extern "system" fn queue_suspend(_this: *mut c_void, _flags: u32) -> HRESULT {
    S_OK
}
unsafe extern "system" fn queue_resume(_this: *mut c_void) -> HRESULT {
    S_OK
}

/// `D3D12CreateRootSignatureDeserializer` (the console runtime's import, asked by the shipped
/// upscaler DLL): Direct3D 12's own, which reads the same serialized form.
unsafe extern "system" fn create_root_signature_deserializer(data: *const c_void, bytes: usize, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(106, "create_root_signature_deserializer");
    match unsafe { D3D12CreateRootSignatureDeserializer(data, bytes, riid, out) } {
        Ok(()) => S_OK,
        Err(e) => failed!(e.code()),
    }
}

static STATE_OBJECTS: host::Counter = host::Counter::new("gfx: ray-tracing pipelines asked (device slot 101: answered failed until their libraries are converted; the game goes on without that pipeline)");

/// Device slot 101: CreateStateObject (device, desc, riid, out), the game's ray-tracing
/// pipelines (desc type 3, with shader config, pipeline config and library subobjects). The
/// libraries hold console programs that are not converted yet, so the answer is a failure the
/// game takes cleanly (lane X: any failure outside the device-removed family returns no state
/// object and skips the properties query); counted and logged once per call.
unsafe extern "system" fn dev_create_state_object(_this: *mut c_void, desc: *const D3D12_STATE_OBJECT_DESC, _riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(107, "dev_create_state_object");
    STATE_OBJECTS.hit();
    let (ty, n) = if desc.is_null() { (-1, 0) } else { unsafe { ((*desc).Type.0, (*desc).NumSubobjects) } };
    // What goes in: each library's container (hash, kind, bytes) and export names, the hit groups.
    let mut parts = vec![];
    if !desc.is_null() && n != 0 {
        for so in unsafe { std::slice::from_raw_parts((*desc).pSubobjects, n as usize) } {
            if so.Type == D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY && !so.pDesc.is_null() {
                let l = unsafe { &*(so.pDesc as *const D3D12_DXIL_LIBRARY_DESC) };
                let bytes = unsafe { std::slice::from_raw_parts(l.DXILLibrary.pShaderBytecode as *const u8, l.DXILLibrary.BytecodeLength) };
                let hash = shader::container::hash(bytes).map(|h| h.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_default();
                let names: Vec<String> = if l.NumExports == 0 { vec![] } else { unsafe { std::slice::from_raw_parts(l.pExports, l.NumExports as usize) }.iter().map(|e| unsafe { e.Name.to_string() }.unwrap_or_default()).collect() };
                parts.push(format!("library {hash} kind {:?} {} bytes exports {names:?}", shader::container::kind(bytes).map(|k| k.0), bytes.len()));
            }
        }
        let groups = unsafe { std::slice::from_raw_parts((*desc).pSubobjects, n as usize) }.iter().filter(|s| s.Type == D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP).count();
        parts.push(format!("{groups} hit groups"));
    }
    host::log!("gfx: a ray-tracing pipeline (state object type {ty}, {n} subobjects: {}) answered failed: its libraries are not converted", parts.join("; "));
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_FAIL
}

static VARIANTS: host::Counter = host::Counter::new("gfx: pipeline variants by override records (device slot 55: answered with none; the game makes each one whole through slot 86)");

/// Device slot 55: (device, base pipeline, record count, records, riid, out), the game's cache
/// of a pipeline made again with other depth-stencil, rasterizer or blend state (records of
/// 0x14c bytes). Answered with no pipeline: lane X read that the game then makes the variant in
/// full through slot 86, which gfx answers, so the picture is the same and only the creation
/// count differs.
// ponytail: no variant from records; build it from the base pipeline's description and the
// records if pipeline creation time shows in the frame.
unsafe extern "system" fn dev_pipeline_variant(_this: *mut c_void, _base: *mut c_void, _count: u32, _records: *const c_void, _riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let _ours = crate::ours_at(108, "dev_pipeline_variant");
    VARIANTS.hit();
    if !out.is_null() {
        unsafe { *out = std::ptr::null_mut() };
    }
    E_FAIL
}
