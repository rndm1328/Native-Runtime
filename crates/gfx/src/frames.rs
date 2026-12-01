//! gfx's side of the call-to-screen meter (host::frames): when the card finished each frame
//! (the fence of the frame's last submit) and when Windows showed it (DXGI's frame statistics
//! for the swap chain, with the presentation mode it reports).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

struct Last(ID3D12Fence, u64);
// SAFETY: a fence is free-threaded.
unsafe impl Send for Last {}

/// The fence and value of the last submit made (by any queue).
static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// A submit reached the real queue, signalling `fence` to `value` after its lists.
pub(crate) fn submitted(fence: &ID3D12Fence, value: u64) {
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Last(fence.clone(), value));
}

/// Frame `k` is being presented: the card is done with it when the last submit so far
/// completes. A watcher thread stamps that moment (frames in order; one behind a slow one is
/// stamped when the watcher reaches it).
pub(crate) fn watch(k: u64) {
    static TX: OnceLock<Mutex<Sender<(u64, Last)>>> = OnceLock::new();
    let Some(last) = LAST.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|l| Last(l.0.clone(), l.1)) else { return };
    let tx = TX.get_or_init(|| {
        let (tx, rx) = channel::<(u64, Last)>();
        std::thread::spawn(move || {
            let event = unsafe { CreateEventW(None, false, false, None) }.ok();
            for (k, Last(fence, value)) in rx {
                unsafe {
                    if fence.GetCompletedValue() < value {
                        match event {
                            Some(e) if fence.SetEventOnCompletion(value, e).is_ok() => {
                                WaitForSingleObject(e, INFINITE);
                            }
                            _ => continue,
                        }
                    }
                }
                host::frames::card_done(k, host::frames::qpc());
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((k, last));
}

/// Watch an incomplete stream copy/gate fence wait `(kind, value)` observed at `t_wait` on
/// `frame` without blocking the game's submission thread. Uses one lazy watcher thread per queue
/// kind (`0=sync, 1=tex, 2=gate`) and deduplicates concurrent queues waiting on the same value.
pub(crate) fn watch_copy_wait(frame: u64, kind: u8, fence: &ID3D12Fence, value: u64, t_wait: u64) {
    let idx = kind as usize;
    if idx >= 3 || value == 0 {
        return;
    }
    static LAST_WATCHED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    if LAST_WATCHED[idx].fetch_max(value, Ordering::AcqRel) >= value {
        return;
    }
    static TXS: [OnceLock<Mutex<Sender<(u64, u8, Last, u64)>>>; 3] = [const { OnceLock::new() }; 3];
    let tx = TXS[idx].get_or_init(|| {
        let (tx, rx) = channel::<(u64, u8, Last, u64)>();
        let _ = std::thread::Builder::new()
            .name(format!("gfx copy-wait {idx}"))
            .spawn(move || {
                let event = unsafe { CreateEventW(None, false, false, None) }.ok();
                for (frame, kind, Last(fence, value), t_wait) in rx {
                    unsafe {
                        if fence.GetCompletedValue() < value {
                            match event {
                                Some(e) if fence.SetEventOnCompletion(value, e).is_ok() => {
                                    WaitForSingleObject(e, INFINITE);
                                }
                                _ => continue,
                            }
                        }
                    }
                    host::frames::copy_wait_completed(frame, kind, value, t_wait, host::frames::qpc());
                }
            });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((frame, kind, Last(fence.clone(), value), t_wait));
}

/// Our Present of frame `k` returned: DXGI's count for it, then what DXGI last showed.
pub(crate) fn shown(k: u64, swap: &IDXGISwapChain3) {
    unsafe {
        host::frames::presented(k, swap.GetLastPresentCount().unwrap_or(0));
        let mut st = DXGI_FRAME_STATISTICS::default();
        if swap.GetFrameStatistics(&mut st).is_err() || st.PresentCount == 0 {
            host::frames::no_dxgi_stats();
            return;
        }
        let period = if st.SyncRefreshCount != st.PresentRefreshCount { host::frames::dwm_period() } else { 0 };
        host::frames::dxgi_stats(st.PresentCount, st.PresentRefreshCount, st.SyncRefreshCount, st.SyncQPCTime as u64, period);
        // How the frames reach the screen (composed by the desktop or flipped straight), from the
        // statistics DXGI keeps for the swap chain: looked at every 60th frame, logged when it
        // changes.
        if k % 60 != 1 {
            return;
        }
        if let Ok(media) = swap.cast::<IDXGISwapChainMedia>() {
            let mut m = DXGI_FRAME_STATISTICS_MEDIA::default();
            if media.GetFrameStatisticsMedia(&mut m).is_ok() {
                let how = match m.CompositionMode {
                    DXGI_FRAME_PRESENTATION_MODE_COMPOSED => "composed by the desktop compositor",
                    DXGI_FRAME_PRESENTATION_MODE_OVERLAY => "a hardware overlay",
                    DXGI_FRAME_PRESENTATION_MODE_NONE => "flipped without composition",
                    _ => "composition failed",
                };
                host::frames::mode(&format!("flip-model swap chain (flip discard), shown as {how}"));
            }
        }
    }
}
