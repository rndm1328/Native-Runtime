//! XUser, written from public Windows gaming API documentation: one local user, signed in, not a
//! guest, adult, with every privilege; adding a user finishes at once with it. Tokens come from
//! the online service, which stays blocked, so asking for one fails with offline status.
//! The game reaches it through runtime interface 01acd177 (standard XUser slot order).

use super::c_void;
use crate::asyncs::{self, Block, E_INVALIDARG, S_OK};

/// The documented "no such user".
const USER_NOT_FOUND: i32 = 0x8924_5104u32 as i32;
/// The documented "failed to get token".
const FAILED_TO_GET_TOKEN: i32 = 0x8924_5111u32 as i32;

const XUID: u64 = 0x0009_0000_0000_0001;
const LOCAL_ID: u64 = 1;

/// The one user; a handle is its address, duplicating and closing cost nothing.
static USER: u8 = 0;
fn user() -> usize {
    &USER as *const u8 as usize
}

static ADDS: host::Counter = host::Counter::new("sys: XUserAddAsync (answered: the one local user)");
static TOKENS: host::Counter = host::Counter::new("sys: XUser token requests (answered: failed, offline)");

unsafe fn put<T>(out: *mut T, v: T) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    out.write(v);
    S_OK
}

unsafe fn found(yes: bool, out: *mut usize) -> i32 {
    if yes {
        put(out, user())
    } else {
        USER_NOT_FOUND
    }
}

static GAMERTAGS: host::Counter = host::Counter::new("sys: XUserGetGamertag (answered: the one local user's name)");

/// The gamertag interface (cef4fac0, asked of the XUser provider), slot 3:
/// XUserGetGamertag(user, component, size, buffer, used) (exe: X-666; the game copies the
/// name into its user record and never stops on a failure). Components: 0 classic, 1 modern,
/// 2 the modern suffix, 3 the unique modern name. A NUL-terminated name within `size`;
/// `used` gets the length with its NUL.
pub(crate) unsafe extern "system" fn gamertag(_this: usize, _u: usize, component: u32, size: usize, buf: *mut u8, used: *mut usize) -> i32 {
    GAMERTAGS.hit();
    let name: &[u8] = if component == 2 { b"" } else { b"Player" };
    if buf.is_null() || size < name.len() + 1 {
        return E_INVALIDARG;
    }
    std::ptr::copy_nonoverlapping(name.as_ptr(), buf, name.len());
    *buf.add(name.len()) = 0;
    if !used.is_null() {
        *used = name.len() + 1;
    }
    S_OK
}

// Slot 3: XUserDuplicateHandle(user, out).
pub(crate) unsafe extern "system" fn duplicate(_this: usize, _u: usize, out: *mut usize) -> i32 {
    put(out, user())
}
// Slot 4: XUserCloseHandle(user).
pub(crate) unsafe extern "system" fn close(_this: usize, _u: usize) {}
// Slot 5: XUserCompare(a, b) -> 0 when the same.
pub(crate) unsafe extern "system" fn compare(_this: usize, a: usize, b: usize) -> i32 {
    i32::from(a != b)
}

static ADD: u8 = 0;
// Slot 7: XUserAddAsync(options, block): any options add the one user, silently.
pub(crate) unsafe extern "system" fn add_async(_this: usize, options: u32, block: *mut Block) -> i32 {
    if ADDS.hit() == 1 {
        host::log!("sys: XUserAddAsync (options {options:#x}): the one local user");
    }
    asyncs::finish(block, &ADD, S_OK, user().to_le_bytes().to_vec())
}
// Slot 8: XUserAddResult(block, out user).
pub(crate) unsafe extern "system" fn add_result(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    let mut b = [0u8; 8];
    let hr = asyncs::take(block, &ADD, &mut b);
    if hr == S_OK {
        return put(out, usize::from_le_bytes(b));
    }
    hr
}
// Slot 9: XUserGetLocalId(user, out).
pub(crate) unsafe extern "system" fn get_local_id(_this: usize, _u: usize, out: *mut u64) -> i32 {
    put(out, LOCAL_ID)
}
// Slot 10: XUserFindUserByLocalId(id, out user).
pub(crate) unsafe extern "system" fn find_by_local_id(_this: usize, id: u64, out: *mut usize) -> i32 {
    found(id == LOCAL_ID, out)
}
// Slot 11: XUserGetId(user, out xuid).
pub(crate) unsafe extern "system" fn get_id(_this: usize, _u: usize, out: *mut u64) -> i32 {
    put(out, XUID)
}
// Slot 12: XUserFindUserById(xuid, out user).
pub(crate) unsafe extern "system" fn find_by_id(_this: usize, id: u64, out: *mut usize) -> i32 {
    found(id == XUID, out)
}
// Slot 13: XUserGetIsGuest(user, out).
pub(crate) unsafe extern "system" fn is_guest(_this: usize, _u: usize, out: *mut bool) -> i32 {
    put(out, false)
}
// Slot 14: XUserGetState(user, out): 0, signed in.
pub(crate) unsafe extern "system" fn get_state(_this: usize, _u: usize, out: *mut u32) -> i32 {
    put(out, 0)
}
// Slot 19: XUserGetAgeGroup(user, out): 3, adult.
pub(crate) unsafe extern "system" fn age_group(_this: usize, _u: usize, out: *mut u32) -> i32 {
    put(out, 3)
}
// Slot 20: XUserCheckPrivilege(user, options, privilege, out has, out deny reasons).
pub(crate) unsafe extern "system" fn check_privilege(_this: usize, _u: usize, _options: u32, _privilege: u32, has: *mut bool, reasons: *mut u32) -> i32 {
    if !reasons.is_null() {
        reasons.write(0);
    }
    put(has, true)
}
static RESOLVE: u8 = 0;
// Slot 21: XUserResolvePrivilegeWithUiAsync(user, options, privilege, block): nothing to resolve.
pub(crate) unsafe extern "system" fn resolve_privilege_async(_this: usize, _u: usize, _options: u32, _privilege: u32, block: *mut Block) -> i32 {
    asyncs::finish(block, &RESOLVE, S_OK, Vec::new())
}
// Slot 22: XUserResolvePrivilegeWithUiResult(block).
pub(crate) unsafe extern "system" fn resolve_privilege_result(_this: usize, block: *mut Block) -> i32 {
    asyncs::take(block, &RESOLVE, &mut [])
}
static TOKEN: u8 = 0;
// Slot 23: XUserGetTokenAndSignatureAsync(user, options, method, url, header count, headers,
// body size, body, block): offline, so it fails as documented.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "system" fn token_async(_this: usize, _u: usize, _options: u32, _method: usize, _url: usize, _hc: usize, _h: usize, _bs: usize, _b: usize, block: *mut Block) -> i32 {
    TOKENS.hit();
    asyncs::finish(block, &TOKEN, FAILED_TO_GET_TOKEN, Vec::new())
}
// Slot 24: XUserGetTokenAndSignatureResultSize(block, out size).
pub(crate) unsafe extern "system" fn token_size(_this: usize, block: *mut Block, out: *mut usize) -> i32 {
    asyncs::get_result_size(0, block, out)
}
// Slot 25: XUserGetTokenAndSignatureResult(block, size, buffer, out data, out used).
pub(crate) unsafe extern "system" fn token_result(_this: usize, block: *mut Block, size: usize, buf: *mut c_void, _data: *mut usize, used: *mut usize) -> i32 {
    asyncs::get_result(0, block, &TOKEN as *const u8 as *const c_void, size, buf, used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gamertag_is_a_terminated_name_within_the_buffer() {
        unsafe {
            let (mut buf, mut used) = ([0xffu8; 0x15], 0usize);
            assert_eq!(gamertag(0, user(), 0, buf.len(), buf.as_mut_ptr(), &mut used), S_OK);
            assert_eq!((&buf[..7], used), (&b"Player\0"[..], 7));
            assert_eq!(gamertag(0, user(), 2, 0xf, buf.as_mut_ptr(), std::ptr::null_mut()), S_OK);
            assert_eq!(buf[0], 0, "the suffix is empty");
            assert_eq!(gamertag(0, user(), 0, 3, buf.as_mut_ptr(), &mut used), E_INVALIDARG);
        }
    }

    #[test]
    fn adding_a_user_gives_the_one_local_user() {
        unsafe {
            let b = Box::leak(Box::new(Block { queue: 0, context: std::ptr::null_mut(), callback: None, internal: [0; 4] }));
            assert_eq!(add_async(0, 1, b), S_OK);
            let mut u = 0;
            assert_eq!(add_result(0, b, &mut u), S_OK);
            assert_eq!(u, user());
            let (mut id, mut again) = (0, 0);
            assert_eq!(get_id(0, u, &mut id), S_OK);
            assert_eq!(find_by_id(0, id, &mut again), S_OK);
            assert_eq!(compare(0, u, again), 0);
            assert_eq!(find_by_id(0, id + 1, &mut again), USER_NOT_FOUND);
            assert_eq!(token_async(0, u, 0, 0, 0, 0, 0, 0, 0, b), S_OK);
            assert_eq!(token_size(0, b, &mut id as *mut u64 as *mut usize), FAILED_TO_GET_TOKEN);
        }
    }
}
