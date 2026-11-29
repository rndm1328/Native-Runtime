//! xgameruntime.dll, the console's system services (PLAN section 9). The game loads it at
//! run time, starts it with one of three Initialize forms and reaches every service through
//! QueryApiImpl, which hands back an object per interface (exe: X-91, X-92; the contract is
//! request A-05 to lane X, inferred until answered).
//!
//! Until each interface is written, QueryApiImpl answers with an object whose every method
//! stops loudly, naming the interface's two GUIDs and the slot: the run names the next piece.

use super::c_void;
use std::collections::HashMap;
use std::sync::Mutex;


static STARTED: host::Counter = host::Counter::new("sys: xgameruntime started (answered: running)");
static QUERIES: host::Counter = host::Counter::new("sys: xgameruntime QueryApiImpl calls");
static UNWRITTEN_IFACES: host::Counter = host::Counter::new("sys: xgameruntime interfaces handed out unwritten");
static ERRORS: host::Counter = host::Counter::new("sys: xgameruntime XErrorReport calls");

// exe: X-92 (verified call; the argument meanings inferred, A-05)
pub(crate) unsafe extern "system" fn initialize_ex2(a: u64, b: u64, flags: u32, arg: usize) -> i32 {
    if STARTED.hit() == 1 {
        host::log!("sys: xgameruntime InitializeApiImplEx2({a:#x}, {b:#x}, {flags:#x}, {arg:#x}): running");
    }
    0
}
pub(crate) unsafe extern "system" fn initialize_ex(a: u64, b: u64, flags: u32) -> i32 {
    initialize_ex2(a, b, flags, 0)
}
pub(crate) unsafe extern "system" fn initialize(a: u64, b: u64) -> i32 {
    initialize_ex2(a, b, 0, 0)
}
pub(crate) unsafe extern "system" fn uninitialize() -> i32 {
    host::log!("sys: xgameruntime UninitializeApiImpl");
    0
}
pub(crate) unsafe extern "system" fn error_report(hr: i32, text: *const i8) -> i32 {
    ERRORS.hit();
    let t = if text.is_null() { String::new() } else { std::ffi::CStr::from_ptr(text).to_string_lossy().into_owned() };
    host::log!("sys: xgameruntime XErrorReport {hr:#010x} {t}");
    0
}

fn guid(p: *const u8) -> String {
    if p.is_null() {
        return "null".into();
    }
    let g = unsafe { std::slice::from_raw_parts(p, 16) };
    let d1 = u32::from_le_bytes(g[0..4].try_into().unwrap());
    let d2 = u16::from_le_bytes(g[4..6].try_into().unwrap());
    let d3 = u16::from_le_bytes(g[6..8].try_into().unwrap());
    let tail: String = g[8..].iter().enumerate().map(|(i, b)| format!("{}{b:02x}", if i == 2 { "-" } else { "" })).collect();
    format!("{d1:08x}-{d2:04x}-{d3:04x}-{tail}")
}

/// Every interface object is COM-shaped ({table, its interface id}): the game releases it
/// (slot 2) after each use. QueryInterface answers the object itself for IUnknown and its own
/// interface; any other is an interface not written yet, so it stops by name.
unsafe extern "system" fn query_interface(this: usize, iid: *const u8, out: *mut usize) -> i32 {
    const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
    if out.is_null() || iid.is_null() {
        return 0x8000_4003u32 as i32; // E_POINTER
    }
    let own = *(this as *const usize).add(1) as *const [u8; 16];
    let asked = *(iid as *const [u8; 16]);
    if asked == IUNKNOWN || asked == *own {
        *out = this;
        return 0;
    }
    host::log!("sys: xgameruntime QueryInterface for {} on the object of {}", guid(iid), guid(own as *const u8));
    // E_NOINTERFACE, as COM answers an interface the object does not have.
    *out = 0;
    host::stop!("sys: xgameruntime QueryInterface for an interface not written (named just above)", 0x8000_4002u32 as i32)
}

/// A method table the game indexes, followed by an inaccessible page, so a call past its end
/// faults (and the crash report names it) instead of jumping to whatever lies there.
pub(crate) fn guarded_table(entries: &[usize]) -> usize {
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
    }
    const PAGE: usize = 0x1000;
    let bytes = entries.len() * 8;
    let pages = bytes.div_ceil(PAGE).max(1);
    unsafe {
        let base = VirtualAlloc(0, (pages + 1) * PAGE, 0x2000, 0x01); // reserved, no access
        if base == 0 || VirtualAlloc(base, pages * PAGE, 0x1000, 0x04) == 0 {
            // No guard page: the table alone, in memory of its own.
            return host::stop!("sys: no memory for a method table", Box::leak(entries.to_vec().into_boxed_slice()).as_ptr() as usize);
        }
        let at = base + pages * PAGE - bytes;
        std::ptr::copy_nonoverlapping(entries.as_ptr(), at as *mut usize, entries.len());
        at
    }
}
unsafe extern "system" fn add_ref(_this: usize) -> u32 {
    1
}
unsafe extern "system" fn release(_this: usize) -> u32 {
    1
}

/// The methods written so far, by interface: (slot, function).
pub(crate) fn written(_provider: &str, iface: &str) -> Vec<(usize, usize)> {
    let mut v = vec![(0, query_interface as *const () as usize), (1, add_ref as *const () as usize), (2, release as *const () as usize)];
    use crate::asyncs as a;
    use crate::tasks as t;
    use crate::saves as g;
    use crate::net as n;
    use crate::package as p;
    use crate::speech as sp;
    use crate::store as s;
    use crate::user as u;
    match iface {
        // The task queue (exe: forwarders read, A-05).
        // The order is the GDK's XAsync functions, then XTaskQueue's, as the argument shapes show.
        "073b7dcb-1fcf-4030-94be-e3c9eb623428" => v.extend([
            (3, a::get_status as *const () as usize),
            (4, a::get_result_size as *const () as usize),
            (5, a::cancel as *const () as usize),
            (6, a::run as *const () as usize),
            (7, a::begin as *const () as usize),
            (9, a::schedule as *const () as usize),
            (10, a::complete as *const () as usize),
            (11, a::get_result as *const () as usize),
            (12, t::create as *const () as usize),
            (13, t::create_composite as *const () as usize),
            (14, t::get_port as *const () as usize),
            (15, t::duplicate as *const () as usize),
            (16, t::dispatch as *const () as usize),
            (17, t::close as *const () as usize),
            (18, t::submit_callback as *const () as usize),
            (19, t::submit_delayed as *const () as usize),
            (22, t::terminate as *const () as usize),
            (25, t::get_process_queue as *const () as usize),
            (26, t::set_process_queue as *const () as usize),
            (29, t::ensure as *const () as usize),
        ]),
        // Networking (exe: forwarders read, A-05): the connectivity hint and its change notice.
        "bf2346b2-39af-4658-b5ea-44713c7e83b3" | "37e56907-2f10-41e8-b72f-36edb185331a" => v.extend([
            // exe: read by lane B, to be validated (B-11).
            (3, n::udp_port as *const () as usize),
            (4, n::udp_port_async as *const () as usize),
            (5, n::udp_port_result as *const () as usize),
            (8, n::security_async as *const () as usize),
            (9, n::security_size as *const () as usize),
            (10, n::security_result as *const () as usize),
            (14, n::verify_certificates as *const () as usize),
            (15, connectivity_hint as *const () as usize),
            (16, register_change as *const () as usize),
            (17, unregister_change as *const () as usize),
        ]),
        // XUser (exe: forwarders read, A-05; the game asks with the provider's id as the
        // interface): the GDK's XUser functions in order, as the argument shapes show.
        // The gamertag interface of the XUser provider (exe: X-666): its one method.
        "cef4fac0-7676-4a94-a119-4c43f9eb5b74" => v.extend([(3, u::gamertag as *const () as usize)]),
        "01acd177-91f9-4763-a38e-ccbb55ce32e0" => v.extend([
            (3, u::duplicate as *const () as usize),
            (4, u::close as *const () as usize),
            (5, u::compare as *const () as usize),
            (7, u::add_async as *const () as usize),
            (8, u::add_result as *const () as usize),
            (9, u::get_local_id as *const () as usize),
            (10, u::find_by_local_id as *const () as usize),
            (11, u::get_id as *const () as usize),
            (12, u::find_by_id as *const () as usize),
            (13, u::is_guest as *const () as usize),
            (14, u::get_state as *const () as usize),
            (19, u::age_group as *const () as usize),
            (20, u::check_privilege as *const () as usize),
            (21, u::resolve_privilege_async as *const () as usize),
            (22, u::resolve_privilege_result as *const () as usize),
            (23, u::token_async as *const () as usize),
            (24, u::token_size as *const () as usize),
            (25, u::token_result as *const () as usize),
            (33, register_change as *const () as usize),
            (34, unregister_change as *const () as usize),
        ]),
        // XPackage (exe: forwarders read; slot 4 no arguments -> bool, then a 33-character
        // identifier: IsPackagedProcess, GetCurrentProcessPackageIdentifier).
        // XSystem (exe: X-590..X-593).
        "1861cf2e-e18b-4834-a9f5-b4a4e6efb4cf" | "e349bd1a-fc20-4e40-b99c-4178cc6b409f" => v.extend([
            (3, console_id as *const () as usize),
            (4, sandbox_id as *const () as usize),
            (5, app_device_id as *const () as usize),
        ]),
        // XStore (exe: SYSTEM-SLOTS.md; the GDK's XStore.h order): an offline store. The slots
        // whose shapes the samples do not settle wait for request B-11.
        "b09d803c-2414-4a05-82c6-66dfdc9e9a44" | "0dd112ac-7c24-448c-b92b-3960fb5bd30c" => v.extend([
            (3, s::create_context as *const () as usize),
            (4, s::close_context as *const () as usize),
            (5, s::query_products_async as *const () as usize),
            (6, s::query_products_result as *const () as usize),
            (9, s::query_products_async as *const () as usize),
            (10, s::query_products_result as *const () as usize),
            (15, s::enumerate_products as *const () as usize),
            (16, s::has_more_pages as *const () as usize),
            (17, s::next_page_async as *const () as usize),
            (18, s::query_products_result as *const () as usize),
            (19, s::close_handle as *const () as usize),
            (20, s::license_for_package_async as *const () as usize),
            (21, s::license_for_package_result as *const () as usize),
            (22, s::license_valid as *const () as usize),
            (23, s::close_handle as *const () as usize),
            (28, s::game_license_async as *const () as usize),
            (29, s::game_license_result as *const () as usize),
            (55, s::updates_async as *const () as usize),
            (56, s::updates_count as *const () as usize),
            (57, s::updates_result as *const () as usize),
            // exe: read by lane B, to be validated (B-11).
            (33, s::consumable_balance_async as *const () as usize),
            (34, s::consumable_balance_result as *const () as usize),
            (35, s::report_fulfilment_async as *const () as usize),
            (37, s::collections_id_async as *const () as usize),
            (38, s::id_size as *const () as usize),
            (39, s::collections_id_result as *const () as usize),
            (40, s::purchase_id_async as *const () as usize),
            (41, s::id_size as *const () as usize),
            (42, s::purchase_id_result as *const () as usize),
            (49, s::purchase_ui_async as *const () as usize),
            (53, s::redeem_ui_async as *const () as usize),
            (60, s::install_async as *const () as usize),
            (61, s::install_updates_result as *const () as usize),
            (62, s::install_async as *const () as usize),
            (63, s::install_count as *const () as usize),
            (64, s::install_result as *const () as usize),
            (65, s::package_identifier as *const () as usize),
            (66, s::register as *const () as usize),
            (67, s::unregister as *const () as usize),
            (68, s::register as *const () as usize),
            (69, s::unregister as *const () as usize),
            // The old layer's run called these on this interface too (old-run-calls.tsv 217-218).
            (71, s::license_for_durables_async as *const () as usize),
            (72, s::license_for_durables_result as *const () as usize),
            (75, s::product_page_ui_async as *const () as usize),
        ]),
        // XStore, later additions (exe: read by lane B, to be validated (B-11)).
        "2d42fea5-e71d-4b76-97cd-c50afbb3ae5d" => v.extend([
            (71, s::license_for_durables_async as *const () as usize),
            (72, s::license_for_durables_result as *const () as usize),
        ]),
        // XGameSave (exe: X-590..X-593, the public header's order).
        "1bfff3af-f14a-40a3-8e35-9ada906593f9" | "704c3f58-e629-4cc2-b197-30511b996fe2" => v.extend([
            (4, g::initialize_async as *const () as usize),
            (5, g::initialize_result as *const () as usize),
            (6, g::close_provider as *const () as usize),
            (8, g::quota_async as *const () as usize),
            (9, g::quota_result as *const () as usize),
            (11, g::delete_async as *const () as usize),
            (12, g::delete_result as *const () as usize),
            (13, g::container_info as *const () as usize),
            (14, g::enumerate_containers as *const () as usize),
            (16, g::create_container as *const () as usize),
            (17, g::close_container as *const () as usize),
            (19, g::enumerate_blobs as *const () as usize),
            (20, g::read_blobs as *const () as usize),
            (21, g::read_async as *const () as usize),
            (22, g::read_result as *const () as usize),
            (23, g::create_update as *const () as usize),
            (24, g::close_update as *const () as usize),
            (25, g::write_blob as *const () as usize),
            (26, g::delete_blob as *const () as usize),
            (28, g::submit_async as *const () as usize),
            (29, g::submit_result as *const () as usize),
        ]),
        // The rest: a complete install (exe: read by lane B, to be validated (B-11)).
        "0b9d556e-ab70-43f4-baa0-9999ac4cb040" | "af406016-e850-4aa8-a88d-2f3dcb9dac7e" => v.extend([
            (3, p::current_identifier as *const () as usize),
            (4, is_packaged as *const () as usize),
            (5, p::create_monitor as *const () as usize),
            (6, p::close as *const () as usize),
            (7, p::progress as *const () as usize),
            (9, p::register_progress as *const () as usize),
            (12, p::chunk_availability as *const () as usize),
            (14, p::chunks_noop as *const () as usize),
            (16, p::install_chunks_async as *const () as usize),
            (17, p::install_chunks_result as *const () as usize),
            (18, p::estimate_download as *const () as usize),
            (19, p::chunks_noop as *const () as usize),
            (25, p::mount_path as *const () as usize),
            (26, p::close as *const () as usize),
            (34, p::uninstall_package as *const () as usize),
            (37, p::mount_async as *const () as usize),
            (38, p::mount_result as *const () as usize),
            (39, enumerate_packages as *const () as usize),
        ]),
        // Persistent local storage (exe: forwarders read; slot 4 (size, buffer, used) and the
        // game falls back to G:\settings when it is empty: GetPath).
        "41a4e10c-5a7e-41d9-8c37-37bde62a07d6" | "f4faf4d4-2d04-4fce-b3e0-474a713a3e84" => v.extend([(4, storage_path as *const () as usize), (5, n::space_info as *const () as usize)]),
        // The runtime's feature query, game events, the accessibility handle pair (exe: read by
        // lane B, to be validated (B-11)).
        "8836fe87-edb9-4fe3-8dad-05f0d2cd5b40" => v.extend([(3, n::feature_available as *const () as usize)]),
        "bbfbdcc7-bfe7-409b-a5ca-edf054960b4d" => v.extend([(3, n::game_event as *const () as usize)]),
        "1b339674-328d-4283-a200-3171f18d3639" => v.extend([(3, n::launch_uri as *const () as usize), (4, n::handle_open as *const () as usize), (5, n::handle_close as *const () as usize)]),
        // XSystemGetAnalyticsInfo, XAppCapture's status, the package service (exe: read by lane B, to
        // be validated (B-11)).
        "b884675d-b738-4a9c-815d-9a9a1e0c6c9b" => v.extend([(3, n::analytics_info as *const () as usize)]),
        "22e672d7-b4e3-406c-bd50-8f0d25236f9e" | "a4f1aee2-4bf1-4485-b008-a7c26d52ac27" => v.extend([(5, n::take_screenshot as *const () as usize)]),
        "eaf669df-5542-4590-99a3-8dc061f837cc" | "dfcd4649-4ff8-4043-ba07-35d607df98b0" => v.extend([
            (7, n::profile_card_async as *const () as usize),
            (8, n::profile_card_result as *const () as usize),
            (17, n::text_entry_async as *const () as usize),
            (18, n::text_entry_size as *const () as usize),
            (19, n::text_entry_result as *const () as usize),
        ]),
        // XDisplay (exe: forwarders read; slot 4 (preference, 12-byte info) -> result, and on
        // result 1 the game copies the info and turns HDR on: TryEnableHdrMode).
        "35f07670-706e-4bfb-9476-090798c5ebf3" | "03f0fe74-fdd9-4e5c-b630-f9339c47acc5" => v.extend([(4, hdr_mode as *const () as usize)]),
        // XSpeechSynthesizer, the narration for accessibility (exe: X-485 to X-487): Windows' own
        // speech synthesizer behind the ten methods the game calls.
        "d722b373-8c4d-4692-9e51-d6ad9b37aa7d" | "3e241977-6237-41e9-8559-102c2d9983f1" => v.extend([
            (8, sp::enumerate_voices as *const () as usize),
            (9, sp::create as *const () as usize),
            (10, sp::close as *const () as usize),
            (11, sp::set_default_voice as *const () as usize),
            (12, sp::set_custom_voice as *const () as usize),
            (13, sp::stream_from_text as *const () as usize),
            (14, sp::close_stream as *const () as usize),
            (15, sp::stream_size as *const () as usize),
            (16, sp::stream_data as *const () as usize),
            (21, sp::stream_from_ssml as *const () as usize),
        ]),
        // The game's process (exe: forwarders read, SYSTEM-SLOTS; slot 3 writes one u32 the game
        // keeps once: XGameGetXboxTitleId; slot 4 (exe path, arguments, user), "create new game
        // process": XLaunchNewGame).
        "2549f142-6419-4a06-97b5-931aab7c2f34" | "973a344e-24bf-4d0f-8457-56c534892b29" => v.extend([(3, title_id as *const () as usize), (4, launch_new_game as *const () as usize)]),
        _ => {}
    }
    v
}

/// Not packaged (the fallback, VICTORY_PACKAGED=0): the game's content is its folder (G:), with
/// no package store to ask for chunks or languages. The game takes false at two places and goes on (ANSWERS.tsv,
/// XPackage slot 4). At one, it skips the package id and an install-progress monitor: nothing
/// installs here. At the other, it skips the chunk-selector walk that picks its region and
/// language flags, and keeps the build's defaults.
///
/// `VICTORY_PACKAGED` (on unless `0`): packaged, as the old layer answered on its road into the
/// world (run oldcalls1, COUNTERPARTS.md): the game then asks for its package identifier, an
/// installation monitor and its progress, and walks its chunk selectors, each answered as a
/// complete install (crate::package). `0` is the fallback: not packaged, as above.
static PACKAGED: host::Counter = host::Counter::new("sys: XPackage asked whether packaged");
pub(crate) fn packaged_from(switch: Option<&str>) -> bool {
    switch != Some("0")
}
unsafe extern "system" fn is_packaged(_this: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| packaged_from(std::env::var("VICTORY_PACKAGED").ok().as_deref()));
    if PACKAGED.hit() == 1 {
        host::log!("sys: XPackageIsPackagedProcess: {}", if on { "yes, a complete install (VICTORY_PACKAGED; 0: not packaged)" } else { "no, the game's content is its folder (VICTORY_PACKAGED=0)" });
    }
    on
}

// The network stays blocked (PLAN section 9): the hint says the network is set up and there
// is no connectivity, so the game goes on offline instead of waiting for it.
// XNetworkingConnectivityHint: level, cost, IANA interface type (u32 each), then the flags
// initialized, approaching data limit, over data limit, roaming.
static OFFLINE: host::Counter = host::Counter::new("sys: network connectivity asked (answered: set up, no connectivity)");
unsafe extern "system" fn connectivity_hint(_this: usize, hint: *mut u8) -> i32 {
    if hint.is_null() {
        return 0x8007_0057u32 as i32;
    }
    if OFFLINE.hit() == 1 {
        host::log!("sys: network connectivity asked: set up, no connectivity (the network stays blocked)");
    }
    std::ptr::write_bytes(hint, 0, 16);
    *(hint as *mut u32) = 1; // XNetworkingConnectivityLevelHint::None
    *hint.add(12) = 1; // networkInitialized
    0
}
static CHANGE_NOTICES: host::Counter = host::Counter::new("sys: change notices registered (never sent)");
/// A change-notice registration (queue, context, callback, out token): kept, never called,
/// since nothing it watches ever changes here.
pub(crate) unsafe extern "system" fn register_change(_this: usize, _queue: usize, _ctx: usize, _cb: usize, token: *mut u64) -> i32 {
    CHANGE_NOTICES.hit();
    if !token.is_null() {
        *token = CHANGE_NOTICES.get();
    }
    0
}
pub(crate) unsafe extern "system" fn unregister_change(_this: usize, _token: u64, _wait: bool) -> bool {
    true
}

/// Slots an interface object gets: past the most any interface's forwarders call (75,
/// SYSTEM-SLOTS), with a guard page after them.
const SLOTS: usize = 128;

// exe: X-92; signature (provider GUID, interface GUID, out object) inferred, A-05
pub(crate) unsafe extern "system" fn query_api(provider: *const u8, iface: *const u8, out: *mut *mut c_void) -> i32 {
    QUERIES.hit();
    if out.is_null() || iface.is_null() {
        return 0x8000_4003u32 as i32; // E_POINTER
    }
    static MADE: Mutex<Option<HashMap<(String, String), usize>>> = Mutex::new(None);
    let key = (guid(provider), guid(iface));
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let obj = *made.get_or_insert_with(HashMap::new).entry(key.clone()).or_insert_with(|| {
        let n = written(&key.0, &key.1).len();
        if n <= 3 {
            UNWRITTEN_IFACES.hit();
        }
        host::log!("sys: xgameruntime QueryApiImpl {} {}: {} of its methods written, the rest stop", key.0, key.1, n);
        let what = format!("xgameruntime {}", key.1);
        let known = written(&key.0, &key.1);
        let mut table: Vec<usize> = (0..SLOTS).map(|i| match known.iter().find(|(s, _)| *s == i) {
            Some(&(_, f)) => f,
            None => host::unwritten(&what, &format!("slot {i} (+{:#x})", 8 * i)) as usize,
        }).collect();
        // The listener's table name is the interface the object answers (lane X's key).
        host::listen_table(&key.1, &mut table);
        let own: &'static [u8; 16] = Box::leak(Box::new(*(iface as *const [u8; 16])));
        Box::leak(Box::new([guarded_table(&table), own as *const _ as usize])) as *const _ as usize
    });
    *out = obj as *mut c_void;
    0
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_object_answers_for_itself_and_its_table_ends_at_a_guard_page() {
        #[link(name = "kernel32", kind = "raw-dylib")]
        extern "system" {
            fn VirtualQuery(addr: usize, info: *mut [usize; 6], len: usize) -> usize;
        }
        let iface: [u8; 16] = *b"0123456789abcdef";
        let mut obj = std::ptr::null_mut();
        unsafe {
            assert_eq!(super::query_api(iface.as_ptr(), iface.as_ptr(), &mut obj), 0);
            let table = *(obj as *const usize);
            type Qi = unsafe extern "system" fn(usize, *const u8, *mut usize) -> i32;
            let qi: Qi = std::mem::transmute(*(table as *const usize));
            let mut out = 0;
            assert_eq!(qi(obj as usize, iface.as_ptr(), &mut out), 0);
            assert_eq!(out, obj as usize);
            let unknown = [0u8, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
            assert_eq!(qi(obj as usize, unknown.as_ptr(), &mut out), 0);
            let end = table + super::SLOTS * 8;
            assert_eq!(end % 0x1000, 0, "the table ends at a page edge");
            let mut info = [0usize; 6];
            assert!(VirtualQuery(end, &mut info, 48) != 0);
            assert_eq!(info[4] as u32, 0x2000, "the page after it is reserved, never committed");
        }
    }

    #[test]
    fn the_title_id_is_read_from_the_config() {
        assert_eq!(super::title_in("<Game><Identity/>
  <TitleId>1A2B3C4D</TitleId>"), Some(0x1a2b3c4d));
        assert_eq!(super::title_in("<Game/>"), None);
    }

    #[test]
    fn guids_print_in_registry_form() {
        let g: [u8; 16] = [0x78, 0x56, 0x34, 0x12, 0xbc, 0x9a, 0xf0, 0xde, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(super::guid(g.as_ptr()), "12345678-9abc-def0-0102-030405060708");
    }
}

/// XPackageEnumeratePackages(kind, scope, context, callback): no packages, so the callback is
/// never called (slot 39, shape (u32, u32, context, callback); inferred, A-05).
static ENUMERATED: host::Counter = host::Counter::new("sys: XPackage enumerations (answered: no packages)");
pub(crate) unsafe extern "system" fn enumerate_packages(_this: usize, kind: u32, scope: u32, _ctx: usize, _cb: usize) -> i32 {
    if ENUMERATED.hit() <= 4 {
        host::log!("sys: XPackageEnumeratePackages(kind {kind}, scope {scope}): no packages");
    }
    0
}

/// XPersistentLocalStorageGetPath(size, buffer, used): a folder of ours the game may write,
/// with a trailing separator (the game appends "settings/").
static STORAGE: host::Counter = host::Counter::new("sys: persistent local storage path asked");
pub(crate) unsafe extern "system" fn storage_path(_this: usize, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    let dir = host::paths::storage_dir().join("local");
    let _ = std::fs::create_dir_all(&dir);
    let mut s = dir.display().to_string();
    s.push('\\');
    if STORAGE.hit() == 1 {
        host::log!("sys: persistent local storage is {s}");
    }
    if !used.is_null() {
        *used = s.len() + 1;
    }
    if buf.is_null() || size < s.len() + 1 {
        return 0x8007_007au32 as i32; // ERROR_INSUFFICIENT_BUFFER
    }
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
    *buf.add(s.len()) = 0;
    0
}

/// A text answer into the game's (size, buffer, out used) with its terminating zero.
unsafe fn put_text(s: &str, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    if !used.is_null() {
        *used = s.len() + 1;
    }
    if buf.is_null() || size < s.len() + 1 {
        return 0x8007_007au32 as i32; // ERROR_INSUFFICIENT_BUFFER
    }
    std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
    *buf.add(s.len()) = 0;
    0
}

// XSystem (exe: X-590..X-593). One PC: fixed ids of the GDK's sizes (console id 0x27 and app
// device id 0x2d bytes with the zero); the sandbox is retail.
pub(crate) unsafe extern "system" fn console_id(_this: usize, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    put_text(&"0".repeat(0x26), size, buf, used)
}
pub(crate) unsafe extern "system" fn sandbox_id(_this: usize, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    put_text("RETAIL", size, buf, used)
}
pub(crate) unsafe extern "system" fn app_device_id(_this: usize, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    put_text(&"0".repeat(0x2c), size, buf, used)
}

/// XDisplayTryEnableHdrMode(preference, info) -> XDisplayHdrModeResult: disabled (2). The
/// game's output was 8-bit sRGB in every present measured (PLAN 3, 16 D): HDR is not a goal.
static HDR: host::Counter = host::Counter::new("sys: HDR asked (answered: disabled)");
pub(crate) unsafe extern "system" fn hdr_mode(_this: usize, preference: u32, info: *mut u8) -> u32 {
    if HDR.hit() == 1 {
        host::log!("sys: XDisplayTryEnableHdrMode({preference}): disabled");
    }
    if !info.is_null() {
        std::ptr::write_bytes(info, 0, 12);
    }
    2
}

/// XGameGetXboxTitleId(out): the title id from the game's own MicrosoftGame.config in its
/// folder, where a PC GDK title's runtime reads it.
static TITLE: host::Counter = host::Counter::new("sys: title id asked (answered from MicrosoftGame.config)");
/// The title id from the game folder's MicrosoftGame.config (read once).
pub(crate) fn title() -> Option<u32> {
    static ID: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ID.get_or_init(|| {
        let dir = host::paths::game_dir();
        let text = std::fs::read_dir(&dir).ok()?.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case("MicrosoftGame.config")).and_then(|e| std::fs::read_to_string(e.path()).ok())?;
        title_in(&text)
    })
}

pub(crate) unsafe extern "system" fn title_id(_this: usize, out: *mut u32) -> i32 {
    let Some(id) = title() else {
        host::log!("sys: XGameGetXboxTitleId: no <TitleId> in the game folder's MicrosoftGame.config");
        // E_FAIL: the failure the call can give.
        return host::stop!("sys: the title id is not in MicrosoftGame.config", 0x8000_4005u32 as i32);
    };
    if TITLE.hit() == 1 {
        host::log!("sys: XGameGetXboxTitleId: {id:#010x} (MicrosoftGame.config)");
    }
    if out.is_null() {
        return 0x8007_0057u32 as i32; // E_INVALIDARG
    }
    *out = id;
    0
}

/// The hexadecimal value of the first `<TitleId>` element.
fn title_in(config: &str) -> Option<u32> {
    let at = config.find("<TitleId>")? + "<TitleId>".len();
    let end = at + config[at..].find('<')?;
    u32::from_str_radix(config[at..end].trim().trim_start_matches("0x"), 16).ok()
}

/// XLaunchNewGame(exe path, arguments, user): as on PC, the current game closes and the new one
/// starts. Here the game is this process, so this executable starts again with the same command
/// line (the game's exe path names itself) and this one exits. The kit's XGame.h: "This function
/// will always terminate the current game; it will never return." So a failure to start the new
/// process is a stop (the run ends, named), never a return into code that does not expect one.
pub(crate) unsafe extern "system" fn launch_new_game(_this: usize, exe: *const i8, args: *const i8, _user: usize) {
    let s = |p: *const i8| if p.is_null() { String::new() } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() };
    host::log!("sys: XLaunchNewGame({:?}, {:?}): this process starts again and exits", s(exe), s(args));
    let me = std::env::current_exe().expect("this executable");
    if let Err(e) = std::process::Command::new(me).args(std::env::args_os().skip(1)).spawn() {
        host::log!("sys: XLaunchNewGame: the new process did not start: {e}");
        host::stop!("sys: XLaunchNewGame: the new process did not start (the call never returns)");
    }
    std::process::exit(0)
}
