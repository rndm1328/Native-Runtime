//! The calls the old layer's run saw the game make in its first in-game minute that no native
//! run has executed yet (ENGINE-ASKS.md section 5): each driven as the game reaches it, by its
//! import name through the export table or through the runtime object QueryApiImpl gives, with
//! the arguments and the follow-up the game makes, so the first minute cannot stop on one.

use super::c_void;
use crate::asyncs::{self, Block, ProviderData, E_PENDING, S_OK};
use crate::tasks;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An import as the binder hands it to the game.
fn import(dll: &str, name: &str) -> *const c_void {
    crate::exports().iter().find(|e| e.dll == dll && e.name == name).unwrap_or_else(|| panic!("{dll}!{name} is not exported")).addr
}

/// A GUID in registry form as the 16 bytes the game passes.
fn guid(s: &str) -> [u8; 16] {
    let h: Vec<u8> = s.split('-').flat_map(|p| (0..p.len()).step_by(2).map(move |i| u8::from_str_radix(&p[i..i + 2], 16).unwrap())).collect();
    let mut g = [0u8; 16];
    g[..4].copy_from_slice(&[h[3], h[2], h[1], h[0]]);
    g[4..6].copy_from_slice(&[h[5], h[4]]);
    g[6..8].copy_from_slice(&[h[7], h[6]]);
    g[8..].copy_from_slice(&h[8..16]);
    g
}

/// Slot `n` of the runtime object for `iface`, and the object (the method's `this`).
fn slot(iface: &str, n: usize) -> (usize, usize) {
    let g = guid(iface);
    let mut obj = std::ptr::null_mut();
    unsafe {
        assert_eq!(crate::runtime::query_api(g.as_ptr(), g.as_ptr(), &mut obj), 0);
        let table = *(obj as *const usize);
        (*((table + 8 * n) as *const usize), obj as usize)
    }
}

const STORE: &str = "b09d803c-2414-4a05-82c6-66dfdc9e9a44";
const SYSTEM: &str = "1861cf2e-e18b-4834-a9f5-b4a4e6efb4cf";
const TASKS: &str = "073b7dcb-1fcf-4030-94be-e3c9eb623428";
const USER: &str = "01acd177-91f9-4763-a38e-ccbb55ce32e0";

fn block() -> &'static mut Block {
    // The process queue may run a completion after the test returns: the block outlives it.
    Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }))
}

// ---- chad.dll: the DSP effect streams (activate, submit and wait for the ticket, deactivate).

type Activate = unsafe extern "system" fn(usize, *const u8, *mut usize, *mut usize) -> i32;
type Submit = unsafe extern "system" fn(usize, *const u8, *mut u32) -> i32;
type Ok4 = unsafe extern "system" fn(usize, usize, usize, usize) -> i32;

/// A stream as the game activates it: {type, flags, 0x400 frames, channels, word, buffer}.
fn activate() -> (usize, usize) {
    let mut desc = [0u8; 0x1c];
    desc[0] = 2;
    desc[8..12].copy_from_slice(&0x400u32.to_le_bytes());
    desc[12] = 1;
    let (mut status, mut handle) = (0usize, 0usize);
    let f: Activate = unsafe { std::mem::transmute(import("chad.dll", "XDspActivate")) };
    assert_eq!(unsafe { f(1, desc.as_ptr(), &mut status, &mut handle) }, 0);
    (status, handle)
}

#[test]
fn xdsp_activate_hands_back_a_status_record_and_a_handle() {
    let (status, handle) = activate();
    assert!(status != 0 && handle != 0, "the game reads the status record it is given, sound on or off");
    let st = unsafe { std::slice::from_raw_parts(status as *const u32, 4) };
    assert_eq!(st[3], 0, "no error");
}

#[test]
fn xdsp_submit_command_completes_the_ticket_the_game_waits_for() {
    let (status, handle) = activate();
    let mut slots = vec![0.25f32; 2048];
    let (a, b) = (slots.as_mut_ptr() as u64, unsafe { slots.as_mut_ptr().add(1024) } as u64);
    let mut cmd = [0u8; 0x20];
    cmd[0..4].copy_from_slice(&1f32.to_le_bytes());
    cmd[4..8].copy_from_slice(&1f32.to_le_bytes());
    cmd[8..16].copy_from_slice(&a.to_le_bytes());
    cmd[16..24].copy_from_slice(&b.to_le_bytes());
    let f: Submit = unsafe { std::mem::transmute(import("chad.dll", "XDspSubmitCommand")) };
    for want in 1..=3 {
        let mut t = 0u32;
        assert_eq!(unsafe { f(handle, cmd.as_ptr(), &mut t) }, 0);
        // The game's update spins until the record's completed ticket reaches its own.
        let st = unsafe { std::slice::from_raw_parts(status as *const u32, 4) };
        assert_eq!((t, st[1], st[3]), (want, want, 0));
    }
}

#[test]
fn xdsp_deactivate_succeeds_on_an_active_stream() {
    let (_, handle) = activate();
    let f: Ok4 = unsafe { std::mem::transmute(import("chad.dll", "XDspDeactivate")) };
    assert_eq!(unsafe { f(handle, 0, 0, 0) }, 0);
}

// ---- acphal.dll: the audio processor's view of the game's memory.

#[test]
fn apu_is_virtual_address_valid_says_yes_for_any_block() {
    let f: unsafe extern "system" fn(usize, u32) -> i32 = unsafe { std::mem::transmute(import("acphal.dll", "ApuIsVirtualAddressValid")) };
    let block = vec![0u8; 0x1000];
    assert_ne!(unsafe { f(block.as_ptr() as usize, 0x100) }, 0);
}

#[test]
fn apu_map_virtual_address_gives_a_stable_hardware_address() {
    let f: unsafe extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(import("acphal.dll", "ApuMapVirtualAddress")) };
    let p = 0x7_1234_5000usize;
    let a = unsafe { f(p) };
    assert!(a != 0 && a % 0x1000 == 0);
    assert_eq!(unsafe { f(p) }, a, "the same pointer, the same number (the game stores it)");
}

#[test]
fn apu_map_apu_address_turns_the_number_back_into_the_pointer() {
    let to: unsafe extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(import("acphal.dll", "ApuMapVirtualAddress")) };
    let back: unsafe extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(import("acphal.dll", "ApuMapApuAddress")) };
    let p = 0x7_9876_1000usize;
    assert_eq!(unsafe { back(to(p)) }, p);
    assert_eq!(unsafe { back(3) }, 0, "a number never handed out is null, which the game checks");
}

// ---- XStore: the license for durables (slot 71 begins, slot 72 takes the result).

#[test]
fn store_slot_71_begins_the_durables_license_and_it_completes() {
    let (f, this) = slot(STORE, 71);
    let f: unsafe extern "system" fn(usize, usize, *const i8, *mut Block) -> i32 = unsafe { std::mem::transmute(f) };
    let b = block();
    assert_eq!(unsafe { f(this, 1, c"9NBLGGH4R315".as_ptr(), b) }, S_OK);
    assert_eq!(unsafe { asyncs::get_status(0, b, true) }, S_OK, "the game waits on the block");
}

#[test]
fn store_slot_72_gives_the_durables_license() {
    let (begin, this) = slot(STORE, 71);
    let (result, _) = slot(STORE, 72);
    let begin: unsafe extern "system" fn(usize, usize, *const i8, *mut Block) -> i32 = unsafe { std::mem::transmute(begin) };
    let result: unsafe extern "system" fn(usize, *mut Block, *mut usize) -> i32 = unsafe { std::mem::transmute(result) };
    let b = block();
    let mut license = 0usize;
    unsafe {
        assert_eq!(begin(this, 1, c"9NBLGGH4R315".as_ptr(), b), S_OK);
        assert_eq!(asyncs::get_status(0, b, true), S_OK);
        assert_eq!(result(this, b, &mut license), S_OK);
    }
    assert_ne!(license, 0, "a license handle the game later closes");
}

// ---- XSystem: the console id (slot 3) and the app-specific device id (slot 5).

type Text = unsafe extern "system" fn(usize, usize, *mut u8, *mut usize) -> i32;

fn text(n: usize, size: usize) -> (i32, usize, Vec<u8>) {
    let (f, this) = slot(SYSTEM, n);
    let f: Text = unsafe { std::mem::transmute(f) };
    let (mut buf, mut used) = (vec![0xffu8; size], 0usize);
    (unsafe { f(this, size, buf.as_mut_ptr(), &mut used) }, used, buf)
}

#[test]
fn system_slot_3_gives_a_console_id_of_the_expected_size() {
    let (hr, used, buf) = text(3, 0x27);
    assert_eq!((hr, used, buf[0x26]), (0, 0x27, 0), "39 bytes with its terminator");
    assert_ne!(text(3, 4).0, 0, "a short buffer is refused, not overrun");
}

#[test]
fn system_slot_5_gives_an_app_specific_device_id() {
    let (hr, used, buf) = text(5, 0x2d);
    assert_eq!((hr, used, buf[0x2c]), (0, 0x2d, 0));
    assert_ne!(text(5, 8).0, 0);
}

// ---- XAsync through the task-queue interface: the game's own provider (slot 7 begins it,
// its begin op schedules with slot 9, its do-work op completes with slot 10).

static SCHEDULE: AtomicUsize = AtomicUsize::new(0);
static COMPLETE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn provider(op: u32, d: *const ProviderData) -> i32 {
    let d = &*d;
    let schedule: unsafe extern "system" fn(usize, *mut Block, u32) -> i32 = std::mem::transmute(SCHEDULE.load(Ordering::SeqCst));
    let complete: unsafe extern "system" fn(usize, *mut Block, i32, usize) = std::mem::transmute(COMPLETE.load(Ordering::SeqCst));
    match op {
        0 => schedule(0, d.block, 0),
        1 => {
            complete(0, d.block, S_OK, 0);
            S_OK
        }
        _ => S_OK,
    }
}

/// Begins a game-provider call on a manual queue: (the block, the queue).
fn begin_on_manual_queue() -> (&'static mut Block, usize) {
    SCHEDULE.store(slot(TASKS, 9).0, Ordering::SeqCst);
    COMPLETE.store(slot(TASKS, 10).0, Ordering::SeqCst);
    let (begin, this) = slot(TASKS, 7);
    let begin: unsafe extern "system" fn(usize, *mut Block, *mut c_void, *const c_void, *const i8, Option<asyncs::Provider>) -> i32 = unsafe { std::mem::transmute(begin) };
    let mut q = 0;
    assert_eq!(unsafe { tasks::create(0, 0, 3, &mut q) }, S_OK);
    let b = block();
    b.queue = q;
    static ID: u8 = 0;
    assert_eq!(unsafe { begin(this, b, std::ptr::null_mut(), &ID as *const u8 as *const c_void, c"game".as_ptr(), Some(provider)) }, S_OK);
    (b, q)
}

#[test]
fn task_queue_slot_7_begins_a_game_provider_call() {
    let (b, _) = begin_on_manual_queue();
    assert_eq!(unsafe { asyncs::get_status(0, b, false) }, E_PENDING, "begun, its work scheduled, not done");
}

#[test]
fn task_queue_slot_9_puts_the_work_on_the_queue() {
    let (b, q) = begin_on_manual_queue();
    assert!(unsafe { tasks::dispatch(0, q, 0, 0) }, "the provider's do-work is on the work port");
    let _ = b;
}

#[test]
fn task_queue_slot_10_completes_the_call() {
    let (b, q) = begin_on_manual_queue();
    assert!(unsafe { tasks::dispatch(0, q, 0, 0) });
    assert_eq!(unsafe { asyncs::get_status(0, b, true) }, S_OK, "completed by the provider's own XAsyncComplete");
}

// ---- XUser: the token and signature (slot 23 begins it, slot 24 asks its result's size).

type TokenAsync = unsafe extern "system" fn(usize, usize, u32, usize, usize, usize, usize, usize, usize, *mut Block) -> i32;

#[test]
fn user_slot_23_begins_a_token_request_that_finishes() {
    let (f, this) = slot(USER, 23);
    let f: TokenAsync = unsafe { std::mem::transmute(f) };
    let b = block();
    assert_eq!(unsafe { f(this, 1, 0, 0, 0, 0, 0, 0, 0, b) }, S_OK);
    let hr = unsafe { asyncs::get_status(0, b, true) };
    assert_ne!(hr, E_PENDING, "finished (offline: no token), never left pending");
}

#[test]
fn user_slot_24_answers_the_result_size_with_the_call_status() {
    let (begin, this) = slot(USER, 23);
    let (size, _) = slot(USER, 24);
    let begin: TokenAsync = unsafe { std::mem::transmute(begin) };
    let size: unsafe extern "system" fn(usize, *mut Block, *mut usize) -> i32 = unsafe { std::mem::transmute(size) };
    let b = block();
    let mut n = 7usize;
    unsafe {
        assert_eq!(begin(this, 1, 0, 0, 0, 0, 0, 0, 0, b), S_OK);
        let status = asyncs::get_status(0, b, true);
        assert_eq!(size(this, b, &mut n), status, "the size call says what the call ended with");
    }
}

// ---- Proved ahead: rows of lane X's census no run has reached yet (native run n), called by
// name with the arguments the game's sites pass, so the first time a run reaches one it answers
// as tested here.

#[test]
fn a_pending_call_the_game_cancels_ends_aborted() {
    let (b, _) = begin_on_manual_queue();
    unsafe { asyncs::cancel(0, b) };
    assert_eq!(unsafe { asyncs::get_status(0, b, true) }, 0x8000_4004u32 as i32, "E_ABORT, never left pending");
}

#[test]
fn the_local_user_is_found_by_its_local_id_and_signed_in() {
    use crate::user::*;
    unsafe {
        let mut id = 0u64;
        assert_eq!(get_local_id(0, 0, &mut id), S_OK);
        let (mut u, mut none, mut state) = (0usize, 0usize, 7u32);
        assert_eq!(find_by_local_id(0, id, &mut u), S_OK);
        assert_ne!(u, 0);
        assert_ne!(find_by_local_id(0, id + 1, &mut none), S_OK, "no other local user");
        assert_eq!(get_state(0, u, &mut state), S_OK);
        assert_eq!(state, 0, "signed in");
    }
}

#[test]
fn a_privilege_resolve_finishes_with_nothing_to_resolve() {
    use crate::user::*;
    let b = block();
    unsafe {
        assert_eq!(resolve_privilege_async(0, 1, 0, 254, b), S_OK);
        assert_eq!(asyncs::get_status(0, b, true), S_OK);
        assert_eq!(resolve_privilege_result(0, b), S_OK);
    }
}

#[test]
fn the_token_result_after_an_offline_request_is_its_failure_not_a_buffer() {
    use crate::user::*;
    let (f, this) = slot(USER, 23);
    let f: TokenAsync = unsafe { std::mem::transmute(f) };
    let b = block();
    unsafe {
        assert_eq!(f(this, 1, 0, 0, 0, 0, 0, 0, 0, b), S_OK);
        let hr = asyncs::get_status(0, b, true);
        let (mut buf, mut data, mut used) = ([0u8; 64], 0usize, 0usize);
        assert_eq!(token_result(0, b, buf.len(), buf.as_mut_ptr().cast(), &mut data, &mut used), hr, "the call's own status");
    }
}

#[test]
fn change_notices_register_with_a_token_and_unregister() {
    use crate::runtime::{register_change, unregister_change};
    unsafe {
        let mut t = 0u64;
        assert_eq!(register_change(0, 0, 0, 0, &mut t), 0);
        assert_ne!(t, 0, "a token the game keeps");
        assert!(unregister_change(0, t, true));
    }
}

#[test]
fn the_udp_port_async_gives_the_same_port_as_the_plain_query() {
    use crate::net::*;
    let b = block();
    unsafe {
        let (mut plain, mut got) = (0u16, 0u16);
        assert_eq!(udp_port(0, &mut plain), S_OK);
        assert_eq!(udp_port_async(0, b), S_OK);
        assert_eq!(asyncs::get_status(0, b, true), S_OK);
        assert_eq!(udp_port_result(0, b, &mut got), S_OK);
        assert_eq!(got, plain);
        assert_eq!(verify_certificates(0, 0, 0), S_OK, "Windows validated the chain");
    }
}

#[test]
fn the_video_handle_opens_and_closes() {
    use crate::net::{handle_close, handle_open};
    unsafe {
        let mut h = 0usize;
        assert_eq!(handle_open(0, &mut h), S_OK);
        assert_ne!(h, 0, "the game keeps it while a video plays");
        handle_close(0, h);
        assert_ne!(handle_open(0, std::ptr::null_mut()), S_OK);
    }
}

#[test]
fn the_audio_unit_stops_and_releases_on_the_release_path() {
    use crate::audio::{hal_create, hal_release, hal_stop};
    unsafe {
        let mut obj = 0usize;
        assert_eq!(hal_create(&mut obj), 0);
        let table = *(obj as *const usize);
        assert_eq!(*((table + 8) as *const usize), hal_stop as *const () as usize, "slot 1");
        assert_eq!(*((table + 40) as *const usize), hal_release as *const () as usize, "slot 5");
        assert_eq!(hal_stop(obj), 0);
        assert_eq!(hal_release(obj), 0);
    }
}

// ---- Contracts of the flows a player reaches first (scratch\port\contracts\a.md).

/// Suspend and resume: the game registers (routine, context, out registration) for both kinds
/// and takes a nonzero result as "no registration" (it zeroes its handle and goes on); its
/// routine is (quiesced, context). Ours registers, hands back a handle, never calls it.
#[test]
fn lifecycle_notices_register_with_a_handle_and_refuse_no_routine() {
    unsafe extern "system" fn routine(_quiesced: bool, _ctx: usize) {}
    unsafe {
        let mut h = 0usize;
        assert_eq!(crate::register_notice(routine as *const () as usize, 0x1234, &mut h), 0, "0 = registered");
        assert_ne!(h, 0);
        crate::unregister_notice(h);
        assert_ne!(crate::register_notice(0, 0, &mut h), 0, "no routine: refused, the game's other path");
    }
}

/// GameInputCreate(out): the game reads the HRESULT's sign (a failure: no input object, it goes
/// on), then calls the object's slot 1 (AddRef) and keeps it.
#[test]
fn game_input_create_hands_back_an_object_the_game_can_add_ref() {
    let mut obj = 0usize;
    assert!(unsafe { crate::game_input_create(&mut obj) } >= 0);
    assert_ne!(obj, 0);
    let add_ref: unsafe extern "system" fn(usize) -> u32 = unsafe { std::mem::transmute(*((*(obj as *const usize) + 8) as *const usize)) };
    assert!(unsafe { add_ref(obj) } >= 1);
}

/// The user calls at sign-in: duplicate (its HRESULT kept), guest, age group, privilege check
/// (its HRESULT's sign read, the game goes on either way) and the gamertag (copied into the
/// game's user record).
#[test]
fn the_sign_in_user_calls_answer_as_the_game_reads_them() {
    use crate::user::*;
    unsafe {
        let (mut u, mut guest, mut age, mut has, mut why) = (0usize, true, 0u32, false, 9u32);
        assert_eq!(duplicate(0, 1, &mut u), S_OK);
        assert_ne!(u, 0);
        assert_eq!(is_guest(0, u, &mut guest), S_OK);
        assert!(!guest);
        assert_eq!(age_group(0, u, &mut age), S_OK);
        assert_eq!(age, 3, "adult");
        assert_eq!(check_privilege(0, u, 0, 254, &mut has, &mut why), S_OK);
        assert!(has && why == 0);
        let (mut buf, mut used) = ([0u8; 16], 0usize);
        assert_eq!(gamertag(0, u, 0, buf.len(), buf.as_mut_ptr(), &mut used), S_OK);
        assert!(used > 1 && buf[used - 1] == 0, "a terminated name");
    }
}

/// Task queues: the thread check before every queue call does nothing, and a duplicated handle
/// is the same queue (the game reads it back from its own frame after).
#[test]
fn task_queue_duplicates_are_the_same_queue_and_ensure_does_nothing() {
    unsafe {
        tasks::ensure(0);
        let mut q = 0;
        assert_eq!(tasks::create(0, 0, 3, &mut q), S_OK);
        let mut d = 0;
        assert_eq!(tasks::duplicate(0, q, &mut d), S_OK);
        assert_eq!(d, q);
        tasks::close(0, d);
        assert_ne!(tasks::duplicate(0, 0, &mut d), S_OK, "no queue: refused");
    }
}

/// Each first-flow contract broken on purpose is named (diagnostic builds and tests check the
/// first calls at each site; this test's broken call is among them).
#[test]
fn a_broken_first_flow_contract_is_named() {
    let named = |name: &str| host::contract::mismatches().iter().any(|l| l.starts_with(&format!("contract: {name}:")));
    unsafe {
        let _ = crate::register_notice(0, 0, std::ptr::null_mut());
        assert!(named("lifecycle notice: a routine and an out registration"));
        let _ = crate::game_input_create(std::ptr::null_mut());
        assert!(named("GameInputCreate: an out object"));
        let _ = crate::saves::initialize_result(0, block(), std::ptr::null_mut());
        assert!(named("save initialize result: an out provider"));
        let _ = crate::saves::container_info(0, 0, std::ptr::null(), std::ptr::null_mut(), None);
        assert!(named("save container info: a provider of ours, a name and a callback"));
        let _ = crate::saves::enumerate_blobs(0, 0, std::ptr::null(), std::ptr::null_mut(), None);
        assert!(named("save blob listing: a container of ours and a callback"));
        let _ = crate::saves::initialize_async(0, 0, std::ptr::null(), false, std::ptr::null_mut());
        assert!(named("save initialize: a block and a configuration id"));
        let mut d = 0;
        let _ = tasks::duplicate(0, 0, &mut d);
        assert!(named("task queue duplicate: a queue of ours and an out handle"));
    }
}
