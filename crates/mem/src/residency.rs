//! Card memory kept under Windows' budget, the PC way (TOP10 item 2, mem's half):
//! - streamed textures' memory (stream's tile heaps that hold no buffers, its committed textures)
//!   is marked low residency priority at its creation, so when the card is over budget Windows
//!   demotes those first, least recently used first (the kernel's own record of every submission's
//!   use, ray-tracing builds included), never the game's targets, the pool or any buffer;
//! - over the budget, each second, the givers (stream: lane E) are asked for the excess, and give
//!   back what they can free safely (their own fences and order).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

static LOWERED: host::Counter = host::Counter::new("mem: streamed textures' card memory marked low residency priority (Windows demotes it first)");
static LOWER_FAILED: host::Counter = host::Counter::new("mem: residency priority refused");
static ASKED: host::Counter = host::Counter::new("mem: givers asked for card memory over the budget");
pub(crate) static GIVEN: host::Counter = host::Counter::new("mem: card bytes given back over the budget");

/// Below the budget by this much, the givers stop being asked (Windows' own headroom).
const MARGIN: u64 = 256 << 20;

/// Whether `owner`'s object is a streamed texture's memory: stream's, and no buffer can live in it.
pub(crate) fn streamed_texture(owner: &str, texture_only: bool) -> bool {
    owner.starts_with("stream:") && texture_only
}

/// Mark `obj` low residency priority.
pub(crate) fn lower(obj: &ID3D12Pageable, dev: &ID3D12Device) {
    let ok = dev.cast::<ID3D12Device1>().and_then(|d| unsafe { d.SetResidencyPriority(1, &Some(obj.clone()), &D3D12_RESIDENCY_PRIORITY_LOW) });
    match ok {
        Ok(()) => {
            LOWERED.hit();
        }
        Err(e) => {
            if LOWER_FAILED.hit() <= 4 {
                host::log!("mem: residency priority refused: {e}");
            }
        }
    }
}

static GIVERS: Mutex<Vec<(&'static str, fn(u64) -> u64)>> = Mutex::new(Vec::new());

/// `give(bytes)` frees up to `bytes` of card memory it holds and says how many it freed; asked
/// each second while the card is over Windows' budget, in the order registered.
pub fn on_over_budget(name: &'static str, give: fn(u64) -> u64) {
    GIVERS.lock().unwrap().push((name, give));
}

static LAST_CARD_USED: AtomicU64 = AtomicU64::new(0);
static LAST_CARD_BUDGET: AtomicU64 = AtomicU64::new(0);

/// Latest local card `(used, budget)` bytes observed by the 1 Hz DXGI budget monitor, or `None`
/// before the monitor has reported (e.g., in unit/WARP tests).
pub fn card_memory_info() -> Option<(u64, u64)> {
    let budget = LAST_CARD_BUDGET.load(Ordering::Acquire);
    (budget > 0).then(|| (LAST_CARD_USED.load(Ordering::Relaxed), budget))
}

/// The budget loop's ask: card `used` against `budget`; the bytes given back.
pub(crate) fn pressure(used: u64, budget: u64) -> u64 {
    LAST_CARD_USED.store(used, Ordering::Relaxed);
    LAST_CARD_BUDGET.store(budget, Ordering::Release);
    let givers = GIVERS.lock().unwrap().clone();
    ask(&givers, used, budget)
}

/// `pressure` over the given givers. Nothing else happens over the budget: no eviction, no
/// MakeResident, no stop (Windows itself demotes what is over, lowest priority first).
pub(crate) fn ask(givers: &[(&'static str, fn(u64) -> u64)], used: u64, budget: u64) -> u64 {
    if used <= budget {
        return 0;
    }
    let mut want = (used - budget).saturating_add(MARGIN);
    let mut given = 0;
    for &(name, give) in givers {
        if want == 0 {
            break;
        }
        ASKED.hit();
        let g = give(want).min(want);
        if g > 0 {
            host::log!("mem: over the budget by {} MB: {name} gave back {} MB", (used - budget) >> 20, g >> 20);
        }
        (want, given) = (want - g, given + g);
    }
    if given > 0 {
        GIVEN.add(given);
    }
    given
}
