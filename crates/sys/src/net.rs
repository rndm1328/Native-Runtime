//! The rest of the small system answers the game calls, by forwarder shape (exe: read by lane B,
//! to be validated (B-11): scratch\port\exe\answers\B-11-shapes.md):
//! - XNetworking (37e56907/bf2346b2): the preferred UDP port, and a URL's security information.
//!   The network itself stays blocked (PLAN section 9); a request the game sends goes through
//!   Windows' own WinHTTP, which has checked the certificate chain before the game asks us.
//! - XGameRuntimeIsFeatureAvailable (8836fe87, slot 3).
//! - XGameEventWrite (bbfbdcc7, slot 3): telemetry, which is not sent anywhere.
//! - XPersistentLocalStorageGetSpaceInfo (41a4e10c, slot 5): the disk under the storage folder.
//! - A handle pair of the accessibility interface (1b339674, slots 4 and 5).

use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};

const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
/// Default preferred local UDP multiplayer port.
const UDP_PORT: u16 = 3074;

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

// XNetworking slot 3: XNetworkingQueryPreferredLocalUdpMultiplayerPort(out port).
pub(crate) unsafe extern "system" fn udp_port(_this: usize, out: *mut u16) -> i32 {
    put(out, UDP_PORT)
}
static PORT: u8 = 0;
// Slot 4: the async form (block).
pub(crate) unsafe extern "system" fn udp_port_async(_this: usize, block: *mut Block) -> i32 {
    asyncs::finish(block, &PORT, S_OK, UDP_PORT.to_le_bytes().to_vec())
}
// Slot 5: its result (block, out port).
pub(crate) unsafe extern "system" fn udp_port_result(_this: usize, block: *mut Block, out: *mut u16) -> i32 {
    let mut b = [0u8; 2];
    match asyncs::take(block, &PORT, &mut b) {
        S_OK => put(out, u16::from_le_bytes(b)),
        hr => hr,
    }
}

/// XNetworkingSecurityInformation: enabled protocol flags (u32), certificate validation entry
/// count (u32), the entries (pointer): TLS 1.2 and 1.3, no entries (Windows validates).
const SECURITY_INFO: usize = 16;
const TLS12_13: u32 = 0x0800 | 0x2000; // WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | _TLS1_3
static SECURITY: u8 = 0;
// Slot 8: XNetworkingQuerySecurityInformationForUrlAsync(url, block).
pub(crate) unsafe extern "system" fn security_async(_this: usize, _url: *const i8, block: *mut Block) -> i32 {
    asyncs::finish(block, &SECURITY, S_OK, vec![0; SECURITY_INFO])
}
// Slot 9: its result size (block, out size).
pub(crate) unsafe extern "system" fn security_size(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    asyncs::get_result_size(0, block, out)
}
// Slot 10: its result (block, buffer size, out used, buffer, out information pointer).
pub(crate) unsafe extern "system" fn security_result(_this: usize, block: *mut Block, size: usize, used: *mut usize, buf: *mut u8, info: *mut *mut u8) -> i32 {
    let hr = asyncs::get_status(0, block, false);
    if hr != S_OK {
        return hr;
    }
    if !used.is_null() {
        *used = SECURITY_INFO;
    }
    if buf.is_null() || size < SECURITY_INFO {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    std::ptr::write_bytes(buf, 0, SECURITY_INFO);
    (buf as *mut u32).write(TLS12_13);
    put(info, buf)
}
// Slot 14: XNetworkingVerifyServerCertificate(request, certificate chain; lane X B-11): WinHTTP has validated
// the chain against Windows' own trust store before the game's send callback asks.
pub(crate) unsafe extern "system" fn verify_certificates(_this: usize, _request: usize, _chain: usize) -> i32 {
    S_OK
}

// 8836fe87 slot 3: XGameRuntimeIsFeatureAvailable(feature) -> every feature of the console's
// runtime is here (the game asks for 10, networking, and 20, game events).
pub(crate) unsafe extern "system" fn feature_available(_this: usize, feature: u32) -> bool {
    feature <= 21
}

static EVENTS: host::Counter = host::Counter::new("sys: game events written (telemetry: kept nowhere)");
// bbfbdcc7 slot 3: XGameEventWrite(user, service config id, play session id, name, dimensions
// json, measurements json): taken; there is no service to send it to.
pub(crate) unsafe extern "system" fn game_event(_this: usize, _u: usize, _scid: usize, _session: usize, _name: usize, _dims: usize, _meas: usize) -> i32 {
    EVENTS.hit();
    S_OK
}

/// XPersistentLocalStorageSpaceInfo: available free, total free, used, total bytes.
#[repr(C)]
pub(crate) struct SpaceInfo {
    available: u64,
    total_free: u64,
    used: u64,
    total: u64,
}
// 41a4e10c slot 5: XPersistentLocalStorageGetSpaceInfo(out info): the disk the storage folder
// is on (the game compares the first field with what it is about to write).
pub(crate) unsafe extern "system" fn space_info(_this: usize, out: *mut SpaceInfo) -> i32 {
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let dir = host::paths::storage_dir();
    let _ = std::fs::create_dir_all(&dir);
    let w: Vec<u16> = dir.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
    let (mut avail, mut total, mut free) = (0, 0, 0);
    if GetDiskFreeSpaceExW(w.as_ptr(), &mut avail, &mut total, &mut free) == 0 {
        return 0x8000_4005u32 as i32;
    }
    put(out, SpaceInfo { available: avail, total_free: free, used: total - free, total })
}

static DEFERRAL: u8 = 0;
// 1b339674 slot 4 (out handle; the game keeps it at +0x4a8 while a video plays) and slot 5 (its
// close): a handle of ours, nothing held.
pub(crate) unsafe extern "system" fn handle_open(_this: usize, out: *mut usize) -> i32 {
    put(out, &DEFERRAL as *const u8 as usize)
}
pub(crate) unsafe extern "system" fn handle_close(_this: usize, _h: usize) {}

// 1b339674 slot 3 (user, URI): XLaunchUri. Nothing is launched (no store, browser or console app
// here), but the game's failure path for this call does not return (X-669), so it is answered
// done; counted, the URI logged. The URI is the game's text, never written.
static URIS: host::Counter = host::Counter::new("sys: URI launches asked (answered done, nothing launched)");
pub(crate) unsafe extern "system" fn launch_uri(_this: usize, _user: usize, uri: *const i8) -> i32 {
    if URIS.hit() <= 16 {
        let text = if uri.is_null() { String::new() } else { std::ffi::CStr::from_ptr(uri).to_string_lossy().chars().take(200).collect() };
        host::log!("sys: XLaunchUri {text:?}: nothing launched, answered done");
    }
    S_OK
}

/// XSystemAnalyticsInfo: OS version, hosting OS version (each four u16: major, minor, build,
/// revision), family and form (64 bytes each).
#[repr(C)]
pub(crate) struct AnalyticsInfo {
    os: [u16; 4],
    host: [u16; 4],
    family: [u8; 64],
    form: [u8; 64],
}
/// Console OS version of this build's era: a console of the time
/// reports it for both versions. The game compares it at device creation; only a newer OS than
/// 10.0.26100.9627 turns on a device feature (device slot 49), so the console's path asks nothing.
const OS_VERSION: [u16; 4] = [10, 0, 26100, 7901];
fn text64(t: &str) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[..t.len()].copy_from_slice(t.as_bytes());
    b
}
// b884675d slot 3: XSystemGetAnalyticsInfo, returned by value (the caller's buffer comes first
// and comes back); also sent as telemetry, which goes nowhere.
pub(crate) unsafe extern "system" fn analytics_info(_this: usize, out: *mut AnalyticsInfo) -> *mut AnalyticsInfo {
    if !out.is_null() {
        out.write(AnalyticsInfo { os: OS_VERSION, host: OS_VERSION, family: text64("Windows.Xbox"), form: text64("Xbox Series X") });
    }
    out
}

// 22e672d7 slot 5 (user, result): XAppCapture's screenshot. None is taken: not supported (the
// old layer's answer); the result is left as the game gave it.
pub(crate) unsafe extern "system" fn take_screenshot(_this: usize, _user: usize, _result: *mut u8) -> i32 {
    E_NOT_SUPPORTED
}

const E_NOT_SUPPORTED: i32 = 0x8007_0032u32 as i32;
// eaf669df: XGameUI. Slots 7 and 8, the player profile card (block, user, xuid) and its result:
// nothing to show, done. Slots 17, 18 and 19, text entry (block, title, description, default
// text, input scope, most characters) with its result size and result: no keyboard comes up on
// a PC, so it ends cancelled (E_ABORT), which the game takes as the player backing out and goes
// on; any other failure it treats as an error. (Shapes: B-11 §4; the old layer's reading.)
static PROFILE: u8 = 0;
static TEXT: u8 = 0;
const E_ABORT: i32 = 0x8000_4004u32 as i32;
pub(crate) unsafe extern "system" fn profile_card_async(_this: usize, block: *mut Block, _user: usize, _xuid: u64) -> i32 {
    asyncs::finish(block, &PROFILE, S_OK, Vec::new())
}
pub(crate) unsafe extern "system" fn profile_card_result(_this: usize, block: *mut Block) -> i32 {
    asyncs::take(block, &PROFILE, &mut [])
}
pub(crate) unsafe extern "system" fn text_entry_async(_this: usize, block: *mut Block, _title: *const i8, _description: *const i8, _default: *const i8, _scope: u32, _most: u32) -> i32 {
    asyncs::finish(block, &TEXT, E_ABORT, Vec::new())
}
pub(crate) unsafe extern "system" fn text_entry_size(_this: usize, block: *mut Block, out: *mut u32) -> i32 {
    match asyncs::get_status(0, block, false) {
        S_OK => put(out, 0u32),
        hr => hr,
    }
}
pub(crate) unsafe extern "system" fn text_entry_result(_this: usize, block: *mut Block, _size: u32, _buf: *mut i8, _used: *mut u32) -> i32 {
    asyncs::take(block, &TEXT, &mut [])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_ends_shown_or_cancelled_and_launches_nothing() {
        unsafe {
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(profile_card_async(0, b, 0, 7), S_OK);
            assert_eq!(profile_card_result(0, b), S_OK, "the profile card is done");
            let t = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(text_entry_async(0, t, std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 0x400), S_OK);
            let mut n = 9u32;
            assert_eq!(text_entry_size(0, t, &mut n), E_ABORT, "text entry ends cancelled");
            assert_eq!(text_entry_result(0, t, 0, std::ptr::null_mut(), std::ptr::null_mut()), E_ABORT);
            // The URI is the game's text: read-only memory stays unwritten.
            assert_eq!(launch_uri(0, 0, c"https://example".as_ptr()), S_OK, "XLaunchUri is answered done (its failure path does not return)");
            assert_eq!(take_screenshot(0, 0, std::ptr::null_mut()), E_NOT_SUPPORTED);
        }
    }

    #[test]
    fn small_answers() {
        unsafe {
            let mut p = 0;
            assert_eq!(udp_port(0, &mut p), S_OK);
            assert_eq!(p, 3074);
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(security_async(0, std::ptr::null(), b), S_OK);
            let mut n = 0;
            assert_eq!(security_size(0, b, &mut n), S_OK);
            let mut buf = vec![0xffu8; n];
            let (mut used, mut info) = (0, std::ptr::null_mut());
            assert_eq!(security_result(0, b, n, &mut used, buf.as_mut_ptr(), &mut info), S_OK);
            assert_eq!((info, *(buf.as_ptr() as *const u32), buf[4]), (buf.as_mut_ptr(), TLS12_13, 0));
            let mut s = SpaceInfo { available: 0, total_free: 0, used: 0, total: 0 };
            assert_eq!(space_info(0, &mut s), S_OK);
            assert!(s.available > 0 && s.total >= s.available);
            assert!(feature_available(0, 10) && feature_available(0, 20));
            let mut a = std::mem::zeroed::<AnalyticsInfo>();
            assert_eq!(analytics_info(0, &mut a), &mut a as *mut _);
            assert_eq!((std::mem::size_of::<AnalyticsInfo>(), a.os, &a.form[..13]), (0x90, [10, 0, 26100, 7901], &b"Xbox Series X"[..]));
        }
    }
}
