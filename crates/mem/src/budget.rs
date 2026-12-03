//! The loader's budget word kept live against the card's real budget (PLAN section 5, last bullet).
//!
//! One word is both the streaming pool's size and the loader's byte limit, written once by the
//! game at start (exe: X-30) and compared by the loader with its running total plus each load
//! (exe: X-143, X-245); its address and the total's are in `sites\mem.sites.txt`. Never below
//! the loader's running total (exe: X-246). The pool keeps its full
//! size (it is PC memory); what is limited is the word: system pages held plus the graphics bytes
//! the card can really hold, where those are the card's budget less everything on the card that
//! is not streamed graphics. The word is only lowered or restored, never raised above the
//! game's own value. `stream` reports its counts with `set_streamed`. A thread re-reads the
//! budget when Windows says it changed, and logs the word beside the budget every minute.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};
use windows::core::{IUnknown, Interface, GUID, HRESULT};
use windows::Win32::Foundation::{CloseHandle, HANDLE, LUID, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Device14_Vtbl};
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
use windows::Win32::System::ProcessStatus::{GetPerformanceInfo, GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows::Win32::System::Threading::{CreateEventW, GetCurrentProcess, SetEvent, WaitForMultipleObjects, WaitForSingleObject};

static SYSTEM: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_ON_CARD: AtomicU64 = AtomicU64::new(0);
static CARD_USAGE: AtomicU64 = AtomicU64::new(0);
static CARD_BUDGET: AtomicU64 = AtomicU64::new(0);
static WORD: AtomicUsize = AtomicUsize::new(0);
static STARTED: Once = Once::new();
static DEBUG_ADAPTER: OnceLock<IDXGIAdapter3> = OnceLock::new();
static OBSERVER: Mutex<Option<ObserverHandle>> = Mutex::new(None);
const RAM_INTERVAL: Duration = Duration::from_secs(1);
const BUDGET_POLL_MS: u32 = 1000;

/// Latest DXGI local video-memory headroom (`budget.saturating_sub(usage)`), or `None` before the
/// budget thread has reported (e.g. unit tests).
pub(crate) fn card_headroom() -> Option<u64> {
    let b = CARD_BUDGET.load(Ordering::Acquire);
    (b != 0).then(|| b.saturating_sub(CARD_USAGE.load(Ordering::Relaxed)))
}

static LOWERED: host::Counter = host::Counter::new("mem: loader budget word lowered below the game's value");
static RESTORED: host::Counter = host::Counter::new("mem: loader budget word restored to the game's value");
static CHANGED_BY_GAME: host::Counter = host::Counter::new("mem: loader budget word changed by the game after start (mem stops writing it)");
static FLOORED: host::Counter = host::Counter::new("mem: loader budget word held at the loader's running total (no further load fits: VICTORY_LOADER_WORD=follow only)");
static BUDGET_EVENTS: host::Counter = host::Counter::new("mem: card budget changes from Windows");
static DXGI_BUDGET_REGISTERED: host::Counter = host::Counter::new("mem: DXGI video memory budget change notification registered");
static TRIM_INTERFACE_EXPOSED: host::Counter = host::Counter::new("mem: D3D12 ID3D12Device15 trim notification interface exposed by device");
static TRIM_INTERFACE_UNAVAILABLE: host::Counter = host::Counter::new("mem: D3D12 ID3D12Device15 trim notification interface unavailable on device");
static TRIM_REGISTERED: host::Counter = host::Counter::new("mem: D3D12 periodic trim notification callback registered");
static TRIM_CALLBACKS: host::Counter = host::Counter::new("mem: D3D12 trim notification callbacks received");
static TRIM_PERIODIC: host::Counter = host::Counter::new("mem: D3D12 trim notifications with PERIODIC_TRIM flag");
static TRIM_RESTART_PERIODIC: host::Counter = host::Counter::new("mem: D3D12 trim notifications with RESTART_PERIODIC_TRIM flag");
static TRIM_TO_BUDGET: host::Counter = host::Counter::new("mem: D3D12 trim notifications with TRIM_TO_BUDGET flag");
static TRIM_WAKEUPS: host::Counter = host::Counter::new("mem: budget observer wakeups triggered by D3D12 trim notifications");

/// DirectX 12 Agility SDK 1.619+ (`1.621.0` `d3d12.h`) `D3D12_TRIM_NOTIFICATION_FLAGS`,
/// not yet exposed in `windows 0.62.2`.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct D3D12TrimNotificationFlags(pub u32);

#[allow(dead_code)]
pub(crate) const D3D12_TRIM_NOTIFICATION_FLAG_NONE: D3D12TrimNotificationFlags = D3D12TrimNotificationFlags(0x0);
pub(crate) const D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM: D3D12TrimNotificationFlags = D3D12TrimNotificationFlags(0x1);
pub(crate) const D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM: D3D12TrimNotificationFlags = D3D12TrimNotificationFlags(0x2);
pub(crate) const D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET: D3D12TrimNotificationFlags = D3D12TrimNotificationFlags(0x4);

/// DirectX 12 Agility SDK 1.619+ (`1.621.0` `d3d12.h`) `D3D12_TRIM_NOTIFICATION`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct D3D12TrimNotification {
    pub p_context: *mut c_void,
    pub flags: D3D12TrimNotificationFlags,
    pub num_bytes_to_trim: u64,
}

/// DirectX 12 Agility SDK 1.619+ (`1.621.0` `d3d12.h`) `D3D12_PFN_TRIM_NOTIFICATION_CALLBACK`.
pub(crate) type D3D12PfnTrimNotificationCallback =
    unsafe extern "system" fn(p_data: *const D3D12TrimNotification);

/// DirectX 12 Agility SDK 1.619+ (`1.621.0` `d3d12.h`) `D3D12_REGISTER_TRIM_NOTIFICATION`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct D3D12RegisterTrimNotification {
    pub pfn_callback: Option<D3D12PfnTrimNotificationCallback>,
    pub p_context: *mut c_void,
    pub callback_cookie: u32,
}

/// DirectX 12 Agility SDK 1.619+ (`1.621.0` `d3d12.h`) `IID_ID3D12Device15`:
/// `76cff76f-1e9b-4450-8cdc-34f1af788e5b`.
pub(crate) const IID_ID3D12_DEVICE15: GUID =
    GUID::from_values(0x76cff76f, 0x1e9b, 0x4450, [0x8c, 0xdc, 0x34, 0xf1, 0xaf, 0x78, 0x8e, 0x5b]);

/// Prefix of `ID3D12Device15Vtbl` (`1.621.0` `d3d12.h`): `ID3D12Device14_Vtbl` (slots 0..=82)
/// followed by `RegisterTrimNotificationCallback` (slot 83) and `UnregisterTrimNotificationCallback`
/// (slot 84).
#[repr(C)]
pub(crate) struct ID3D12Device15Vtbl {
    pub base: ID3D12Device14_Vtbl,
    pub register_trim_notification_callback: unsafe extern "system" fn(
        this: *mut c_void,
        p_data: *mut D3D12RegisterTrimNotification,
    ) -> HRESULT,
    pub unregister_trim_notification_callback: unsafe extern "system" fn(
        this: *mut c_void,
        callback_cookie: u32,
    ) -> HRESULT,
}

/// Owned COM handle to `ID3D12Device15` (released via `IUnknown::Release` on drop).
#[repr(transparent)]
#[derive(Clone)]
pub(crate) struct Device15(IUnknown);

// SAFETY: Direct3D 12 device interfaces are free-threaded (matches `ID3D12Device` / `ID3D12Device14`).
unsafe impl Send for Device15 {}
unsafe impl Sync for Device15 {}

impl Device15 {
    /// Query `ID3D12Device15` from `dev` via COM `QueryInterface`.
    pub(crate) fn from_device(dev: &ID3D12Device) -> windows::core::Result<Self> {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `dev` is a valid COM object and `IID_ID3D12_DEVICE15` matches `d3d12.h`.
        unsafe {
            dev.query(&IID_ID3D12_DEVICE15, &mut out).ok()?;
            if out.is_null() {
                return Err(windows::core::Error::from(windows::Win32::Foundation::E_NOINTERFACE));
            }
            Ok(Self(IUnknown::from_raw(out)))
        }
    }

    #[cfg(test)]
    pub(crate) unsafe fn from_raw_com(unk: IUnknown) -> Self {
        Self(unk)
    }

    #[inline]
    unsafe fn vtable(&self) -> &ID3D12Device15Vtbl {
        // SAFETY: `self.0` was obtained for `IID_ID3D12_DEVICE15` whose vtable begins with `ID3D12Device15Vtbl`.
        unsafe { &*(*(self.0.as_raw() as *const *const ID3D12Device15Vtbl)) }
    }

    pub(crate) unsafe fn register_trim_notification_callback(
        &self,
        data: &mut D3D12RegisterTrimNotification,
    ) -> windows::core::Result<()> {
        // SAFETY: slot 83 of `ID3D12Device15Vtbl` matches `d3d12.h`.
        unsafe { (self.vtable().register_trim_notification_callback)(self.0.as_raw(), data).ok() }
    }

    pub(crate) unsafe fn unregister_trim_notification_callback(
        &self,
        cookie: u32,
    ) -> windows::core::Result<()> {
        // SAFETY: slot 84 of `ID3D12Device15Vtbl` matches `d3d12.h`.
        unsafe { (self.vtable().unregister_trim_notification_callback)(self.0.as_raw(), cookie).ok() }
    }
}

/// Owned Win32 event handle closed on drop.
struct WakeEvent(HANDLE);

// SAFETY: Win32 event handles are thread-safe kernel objects.
unsafe impl Send for WakeEvent {}
unsafe impl Sync for WakeEvent {}

impl WakeEvent {
    fn new(manual_reset: bool) -> windows::core::Result<Self> {
        let h = unsafe { CreateEventW(None, manual_reset, false, None)? };
        Ok(Self(h))
    }

    #[inline]
    fn raw(&self) -> HANDLE {
        self.0
    }

    #[inline]
    fn signal(&self) {
        let _ = unsafe { SetEvent(self.0) };
    }
}

impl Drop for WakeEvent {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Coalesced D3D12 trim notification delivered to the budget observer thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrimNotice {
    flags: u32,
    num_bytes_to_trim: u64,
}

/// Wait-free, lock-free signal state shared between WDDM's trim callback thread and the budget
/// observer thread. The callback never locks, allocates, logs, or touches D3D12/mem/stream; it
/// only updates atomics and calls `SetEvent` so the observer runs givers in the normal lock order.
struct TrimSignal {
    event: HANDLE,
    pending: AtomicBool,
    pending_flags: AtomicU32,
    pending_bytes: AtomicU64,
    callbacks: AtomicU64,
    periodic: AtomicU64,
    restart_periodic: AtomicU64,
    trim_to_budget: AtomicU64,
}

// SAFETY: `event` is kept open until after `TrimNotifyGuard` unregisters; all other fields are atomics.
unsafe impl Send for TrimSignal {}
unsafe impl Sync for TrimSignal {}

impl TrimSignal {
    fn new(event: HANDLE) -> Self {
        Self {
            event,
            pending: AtomicBool::new(false),
            pending_flags: AtomicU32::new(0),
            pending_bytes: AtomicU64::new(0),
            callbacks: AtomicU64::new(0),
            periodic: AtomicU64::new(0),
            restart_periodic: AtomicU64::new(0),
            trim_to_budget: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_from_callback(&self, flags: u32, num_bytes_to_trim: u64) {
        self.callbacks.fetch_add(1, Ordering::Relaxed);
        if (flags & D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM.0) != 0 {
            self.periodic.fetch_add(1, Ordering::Relaxed);
        }
        if (flags & D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM.0) != 0 {
            self.restart_periodic.fetch_add(1, Ordering::Relaxed);
        }
        if (flags & D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET.0) != 0 {
            self.trim_to_budget.fetch_add(1, Ordering::Relaxed);
        }
        self.pending_flags.fetch_or(flags, Ordering::Relaxed);
        self.pending_bytes.fetch_max(num_bytes_to_trim, Ordering::Relaxed);
        self.pending.store(true, Ordering::Release);
        let _ = unsafe { SetEvent(self.event) };
    }

    fn flush_counters(&self) {
        let total = self.callbacks.swap(0, Ordering::Relaxed);
        if total != 0 {
            TRIM_CALLBACKS.add(total);
        }
        let periodic = self.periodic.swap(0, Ordering::Relaxed);
        if periodic != 0 {
            TRIM_PERIODIC.add(periodic);
        }
        let restart = self.restart_periodic.swap(0, Ordering::Relaxed);
        if restart != 0 {
            TRIM_RESTART_PERIODIC.add(restart);
        }
        let to_budget = self.trim_to_budget.swap(0, Ordering::Relaxed);
        if to_budget != 0 {
            TRIM_TO_BUDGET.add(to_budget);
        }
    }

    fn drain(&self) -> Option<TrimNotice> {
        self.flush_counters();
        if self.pending.swap(false, Ordering::AcqRel) {
            let flags = self.pending_flags.swap(0, Ordering::Relaxed);
            let num_bytes_to_trim = self.pending_bytes.swap(0, Ordering::Relaxed);
            Some(TrimNotice { flags, num_bytes_to_trim })
        } else {
            None
        }
    }
}

/// WDDM/D3D12 trim-notification callback: strictly lock-free and allocation-free.
unsafe extern "system" fn trim_notification_callback(data: *const D3D12TrimNotification) {
    if data.is_null() {
        return;
    }
    let notif = unsafe { &*data };
    if notif.p_context.is_null() {
        return;
    }
    let sig = unsafe { &*(notif.p_context as *const TrimSignal) };
    sig.record_from_callback(notif.flags.0, notif.num_bytes_to_trim);
}

/// RAII guard for `IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent`.
struct DxgiBudgetGuard {
    adapter: IDXGIAdapter3,
    cookie: u32,
}

impl DxgiBudgetGuard {
    fn register(adapter: &IDXGIAdapter3, event: HANDLE) -> windows::core::Result<Self> {
        let cookie = unsafe { adapter.RegisterVideoMemoryBudgetChangeNotificationEvent(event)? };
        DXGI_BUDGET_REGISTERED.hit();
        Ok(Self { adapter: adapter.clone(), cookie })
    }
}

impl Drop for DxgiBudgetGuard {
    fn drop(&mut self) {
        unsafe { self.adapter.UnregisterVideoMemoryBudgetChangeNotification(self.cookie) };
    }
}

/// RAII guard for `ID3D12Device15::RegisterTrimNotificationCallback`.
struct TrimNotifyGuard {
    dev15: Device15,
    cookie: u32,
}

impl TrimNotifyGuard {
    fn register(dev15: Device15, signal: &TrimSignal) -> windows::core::Result<Self> {
        let mut data = D3D12RegisterTrimNotification {
            pfn_callback: Some(trim_notification_callback),
            p_context: (signal as *const TrimSignal) as *mut c_void,
            callback_cookie: 0,
        };
        unsafe { dev15.register_trim_notification_callback(&mut data)? };
        TRIM_REGISTERED.hit();
        Ok(Self { dev15, cookie: data.callback_cookie })
    }
}

impl Drop for TrimNotifyGuard {
    fn drop(&mut self) {
        if let Err(e) = unsafe { self.dev15.unregister_trim_notification_callback(self.cookie) } {
            host::log!("mem: D3D12 UnregisterTrimNotificationCallback({}) failed: {e}", self.cookie);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WakeReason {
    Stop,
    BudgetChange,
    Trim(TrimNotice),
    BudgetAndTrim(TrimNotice),
    Timeout,
}

/// Owns the budget observer's Win32 wake events and both OS/D3D12 notification registrations in
/// strict teardown order: unregister D3D12 trim callback -> flush counters -> unregister DXGI
/// budget change cookie -> free `TrimSignal` -> close event handles.
struct BudgetNotifications {
    trim: Option<TrimNotifyGuard>,
    dxgi: Option<DxgiBudgetGuard>,
    trim_signal: Box<TrimSignal>,
    budget_event: WakeEvent,
    trim_event: WakeEvent,
    stop_event: Arc<WakeEvent>,
}

impl BudgetNotifications {
    fn new(
        adapter: Option<&IDXGIAdapter3>,
        dev: Option<&ID3D12Device>,
        stop_event: Arc<WakeEvent>,
        enable_trim_notify: bool,
    ) -> windows::core::Result<Self> {
        let dev15 = match dev {
            Some(d) => match Device15::from_device(d) {
                Ok(d15) => {
                    TRIM_INTERFACE_EXPOSED.hit();
                    Some(d15)
                }
                Err(e) => {
                    TRIM_INTERFACE_UNAVAILABLE.hit();
                    host::log!("mem: D3D12 ID3D12Device15 trim notification interface unavailable ({e}); using DXGI budget events + 1 Hz check");
                    None
                }
            },
            None => None,
        };
        Self::with_device15(adapter, dev15, stop_event, enable_trim_notify)
    }

    fn with_device15(
        adapter: Option<&IDXGIAdapter3>,
        dev15: Option<Device15>,
        stop_event: Arc<WakeEvent>,
        enable_trim_notify: bool,
    ) -> windows::core::Result<Self> {
        let budget_event = WakeEvent::new(false)?;
        let trim_event = WakeEvent::new(false)?;
        let trim_signal = Box::new(TrimSignal::new(trim_event.raw()));

        let dxgi = adapter.and_then(|a| match DxgiBudgetGuard::register(a, budget_event.raw()) {
            Ok(g) => Some(g),
            Err(e) => {
                host::log!("mem: budget: DXGI RegisterVideoMemoryBudgetChangeNotificationEvent failed: {e}");
                None
            }
        });

        let trim = match (dev15, enable_trim_notify) {
            (Some(d15), true) => match TrimNotifyGuard::register(d15, &trim_signal) {
                Ok(g) => {
                    host::log!("mem: D3D12 ID3D12Device15 periodic trim notification callback registered (VICTORY_TRIM_NOTIFY=0 to disable)");
                    Some(g)
                }
                Err(e) => {
                    host::log!("mem: D3D12 ID3D12Device15 RegisterTrimNotificationCallback failed ({e}); using DXGI budget events + 1 Hz check");
                    None
                }
            },
            (Some(_), false) => {
                host::log!("mem: D3D12 ID3D12Device15 trim notification interface exposed, disabled by VICTORY_TRIM_NOTIFY=0");
                None
            }
            (None, _) => None,
        };

        Ok(Self { trim, dxgi, trim_signal, budget_event, trim_event, stop_event })
    }

    /// Wait up to `timeout_ms` for shutdown, a D3D12 trim notification, or a DXGI budget change.
    fn wait(&self, timeout_ms: u32) -> WakeReason {
        let handles = [
            self.stop_event.raw(),
            self.trim_event.raw(),
            self.budget_event.raw(),
        ];
        let r = unsafe { WaitForMultipleObjects(&handles, false, timeout_ms) };
        let idx = r.0.wrapping_sub(WAIT_OBJECT_0.0);
        if idx == 0 {
            return WakeReason::Stop;
        }
        if unsafe { WaitForSingleObject(self.stop_event.raw(), 0) } == WAIT_OBJECT_0 {
            return WakeReason::Stop;
        }
        let mut budget = idx == 2;
        if idx == 1 {
            if unsafe { WaitForSingleObject(self.budget_event.raw(), 0) } == WAIT_OBJECT_0 {
                budget = true;
            }
        } else if idx == 2 {
            // Drain any pending `trim_event` before checking `TrimSignal::pending` so a callback
            // arriving after `drain()` leaves `trim_event` signaled for the next iteration.
            let _ = unsafe { WaitForSingleObject(self.trim_event.raw(), 0) };
        }
        let trim = self.trim_signal.drain();
        if budget {
            BUDGET_EVENTS.hit();
        }
        if trim.is_some() {
            TRIM_WAKEUPS.hit();
        }
        match (budget, trim) {
            (true, Some(t)) => WakeReason::BudgetAndTrim(t),
            (true, None) => WakeReason::BudgetChange,
            (false, Some(t)) => WakeReason::Trim(t),
            (false, None) => WakeReason::Timeout,
        }
    }

    #[cfg(test)]
    fn has_dxgi(&self) -> bool {
        self.dxgi.is_some()
    }

    #[cfg(test)]
    fn has_trim(&self) -> bool {
        self.trim.is_some()
    }

    #[cfg(test)]
    fn budget_event_handle(&self) -> HANDLE {
        self.budget_event.raw()
    }
}

impl Drop for BudgetNotifications {
    fn drop(&mut self) {
        // 1. Unregister D3D12 trim callback before flushing counters or freeing `TrimSignal`/events.
        self.trim.take();
        self.trim_signal.flush_counters();
        // 2. Unregister DXGI budget change cookie before closing `budget_event`.
        self.dxgi.take();
    }
}

struct ObserverHandle {
    stop_event: Arc<WakeEvent>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ObserverHandle {
    fn stop_and_join(&mut self) {
        self.stop_event.signal();
        if let Some(t) = self.thread.take() {
            if t.thread().id() != std::thread::current().id() {
                let _ = t.join();
            }
        }
    }
}

impl Drop for ObserverHandle {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn stop_observer() {
    let handle = OBSERVER.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(mut h) = handle {
        h.stop_and_join();
    }
}

fn trim_notify_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_TRIM_NOTIFY").as_deref() != Ok("0"))
}

/// Dispatch VRAM pressure to registered givers on the budget observer thread.
///
/// When `CurrentUsage > Budget`, delegates straight to `residency::pressure`. When DXGI still
/// reports `CurrentUsage <= Budget` yet WDDM explicitly delivered `TRIM_TO_BUDGET` with a non-zero
/// `NumBytesToTrim`, asks registered givers for that trim target and immediately restores the true
/// DXGI `(CurrentUsage, Budget)` snapshot in `residency::card_memory_info()`.
fn apply_pressure(info: &DXGI_QUERY_VIDEO_MEMORY_INFO, trim: Option<TrimNotice>) -> u64 {
    apply_pressure_with(info, trim, crate::residency::pressure)
}

fn apply_pressure_with<F: FnMut(u64, u64) -> u64>(
    info: &DXGI_QUERY_VIDEO_MEMORY_INFO,
    trim: Option<TrimNotice>,
    mut pressure_fn: F,
) -> u64 {
    if info.CurrentUsage > info.Budget {
        return pressure_fn(info.CurrentUsage, info.Budget);
    }
    if let Some(t) = trim {
        if info.Budget > 0
            && (t.flags & D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET.0) != 0
            && t.num_bytes_to_trim > 0
        {
            let given = pressure_fn(
                info.Budget.saturating_add(t.num_bytes_to_trim),
                info.Budget,
            );
            // Restore true DXGI usage/budget (`CurrentUsage <= Budget` asks zero givers).
            let _ = pressure_fn(info.CurrentUsage, info.Budget);
            return given;
        }
    }
    pressure_fn(info.CurrentUsage, info.Budget)
}

/// `stream` reports the streaming pool's system pages held and the bytes of its graphics pages
/// now on the card.
pub fn set_streamed(system_bytes: u64, graphics_on_card_bytes: u64) {
    SYSTEM.store(system_bytes, Ordering::Relaxed);
    GRAPHICS_ON_CARD.store(graphics_on_card_bytes, Ordering::Relaxed);
}

/// An address from the sites file, if it is there.
pub(crate) fn site(name: &str) -> Option<usize> {
    let text = std::fs::read_to_string(host::paths::sites_dir().join("mem.sites.txt")).ok()?;
    let line = text.lines().find(|l| l.split_whitespace().next() == Some(name))?;
    let a = line.split_whitespace().nth(1)?;
    usize::from_str_radix(a.trim_start_matches("0x"), 16).ok()
}

/// The word's value given the card's budget and use: never above the game's own value, and
/// never below the loader's running total `held` (exe: X-246: below it, readers that subtract the
/// total from the word go wrong).
pub(crate) fn word_for(start: u64, held: u64, system: u64, budget: u64, usage: u64, graphics_on_card: u64) -> u64 {
    let other = usage.saturating_sub(graphics_on_card);
    start.min((system + budget.saturating_sub(other)).max(held))
}

/// The console keeps the game's word (6,236 MiB): over the card's budget, Windows pages. Following
/// the budget (`VICTORY_LOADER_WORD=follow`) starved the loader when card memory outside mem's
/// homes filled the budget (gate4s/t: the word at the loader's total, the load watchdog, X-695).
fn follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LOADER_WORD").as_deref() == Ok("follow"))
}

fn committed(va: usize) -> bool {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && m.State == MEM_COMMIT
}

fn ram_log_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_RAM_LOG").as_deref() != Ok("0"))
}

fn adapter_by_luid(luid: LUID) -> windows::core::Result<IDXGIAdapter3> {
    unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumAdapterByLuid(luid) }
}

/// Find the adapter before installing the D3D callback, which must avoid calling D3D.
pub fn prepare_ram_log(dev: &ID3D12Device) {
    if ram_log_enabled() && DEBUG_ADAPTER.get().is_none() {
        match adapter_by_luid(unsafe { dev.GetAdapterLuid() }) {
            Ok(adapter) => { let _ = DEBUG_ADAPTER.set(adapter); }
            Err(e) => host::log!("mem: adapter for the D3D error snapshot unavailable: {e}"),
        }
    }
}

/// Take a fresh sample for the debug callback, without taking mem's state locks.
pub fn ram_error_line() -> Option<String> {
    if !ram_log_enabled() {
        return None;
    }
    let adapter = DEBUG_ADAPTER.get();
    let local = adapter.and_then(|a| video_memory(a, DXGI_MEMORY_SEGMENT_GROUP_LOCAL).ok());
    Some(ram_line(adapter, local.as_ref()))
}

fn video_memory(adapter: &IDXGIAdapter3, group: DXGI_MEMORY_SEGMENT_GROUP) -> windows::core::Result<DXGI_QUERY_VIDEO_MEMORY_INFO> {
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info)? };
    Ok(info)
}

fn physical_memory() -> windows::core::Result<MEMORYSTATUSEX> {
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    unsafe { GlobalMemoryStatusEx(&mut m)? };
    Ok(m)
}

// GlobalMemoryStatusEx's page-file counters can be capped by the process's commit limit.
fn system_commit() -> windows::core::Result<(u64, u64)> {
    let mut p = PERFORMANCE_INFORMATION::default();
    unsafe { GetPerformanceInfo(&mut p, size_of::<PERFORMANCE_INFORMATION>() as u32)? };
    let avail = p.CommitLimit.saturating_sub(p.CommitTotal);
    Ok(((avail * p.PageSize) as u64, (p.CommitLimit * p.PageSize) as u64))
}

fn process_memory() -> windows::core::Result<PROCESS_MEMORY_COUNTERS_EX> {
    let mut p = PROCESS_MEMORY_COUNTERS_EX { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), (&mut p as *mut PROCESS_MEMORY_COUNTERS_EX).cast(), p.cb)? };
    Ok(p)
}

fn ram_line(adapter: Option<&IDXGIAdapter3>, local: Option<&DXGI_QUERY_VIDEO_MEMORY_INFO>) -> String {
    let pair = |avail: u64, total: u64| format!("{} of {}", avail >> 20, total >> 20);
    let phys = physical_memory();
    let physical = phys.as_ref().map_or_else(|e| format!("unavailable ({e})"), |m| pair(m.ullAvailPhys, m.ullTotalPhys));
    let process_commit = phys.as_ref().map_or_else(|_| "unavailable".into(), |m| pair(m.ullAvailPageFile, m.ullTotalPageFile));
    let commit = system_commit().map_or_else(|e| format!("unavailable ({e})"), |(avail, total)| pair(avail, total));
    let process = process_memory().map_or_else(
        |e| format!("process memory unavailable ({e})"),
        |p| format!("process private MB {}, working set MB {}", p.PrivateUsage >> 20, p.WorkingSetSize >> 20),
    );
    let video = |info: Option<&DXGI_QUERY_VIDEO_MEMORY_INFO>| {
        info.map_or_else(|| "unavailable".into(), |v| format!("{}/{}", v.CurrentUsage >> 20, v.Budget >> 20))
    };
    let shared = adapter.and_then(|a| video_memory(a, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).ok());
    format!("ram: avail phys MB {physical}, system commit avail MB {commit}, process commit avail MB {process_commit}, {process}; card use/budget MB local {}, non-local {}", video(local), video(shared.as_ref()))
}

/// Start the budget thread, once, when the device comes (from `attach_device`): the memory line
/// each second, and the loader's word kept when the sites file gives its address.
pub(crate) fn start(dev: &ID3D12Device) {
    if cfg!(test) {
        return; // mem's own tests: no game exe, and the word's address may hold a test's memory
    }
    let sites = site("loader_budget_word").zip(site("loader_total_word"));
    if sites.is_none() {
        host::stub!("mem: no loader budget word or total in sites\\mem.sites.txt (the word is left as the game wrote it)");
    }
    if let Some((at, _)) = sites {
        WORD.store(at, Ordering::Relaxed);
    }
    let luid: LUID = unsafe { dev.GetAdapterLuid() };
    host::hud::card_adapter(luid.LowPart, luid.HighPart);
    let dev = dev.clone();
    STARTED.call_once(|| {
        let stop_event = Arc::new(WakeEvent::new(true).expect("mem budget stop event"));
        let stop_for_thread = Arc::clone(&stop_event);
        let thread = std::thread::Builder::new()
            .name("mem budget".into())
            .spawn(move || run(sites, luid, dev, stop_for_thread))
            .expect("the mem budget thread");
        *OBSERVER.lock().unwrap_or_else(|e| e.into_inner()) = Some(ObserverHandle {
            stop_event,
            thread: Some(thread),
        });
        host::on_closing(stop_observer);
        crate::resident::start();
        crate::bufdetect::start();
        crate::bufguard::start();
        crate::cardtrim::start();
        crate::o3::start();
        crate::ownership::start();
    });
}

/// The loader's word as mem keeps it: (the game's value, the value last written).
#[derive(Default)]
struct Word {
    start: u64,
    last: u64,
    stopped: bool,
}

impl Word {
    /// Follow the card's budget; false once mem has stopped keeping it.
    fn keep(&mut self, at: usize, total: usize, info: &DXGI_QUERY_VIDEO_MEMORY_INFO) -> bool {
        if self.stopped {
            return false;
        }
        if !committed(at) {
            return true; // the exe is not mapped yet
        }
        let word = unsafe { &*(at as *const AtomicU64) };
        let now = word.load(Ordering::Relaxed);
        if self.start == 0 {
            if now == 0 {
                return true; // the game has not written it yet
            }
            (self.start, self.last) = (now, now);
            host::log!("mem: loader budget word: the game's value {} MiB ({})", now >> 20, if follow() { "following the card's budget" } else { "kept, as the console does" });
        }
        if !follow() {
            return true;
        }
        if now != self.last {
            CHANGED_BY_GAME.hit();
            host::log!("mem: loader budget word changed by the game to {} MiB; mem stops writing it", now >> 20);
            self.stopped = true;
            return false;
        }
        let (system, graphics) = (SYSTEM.load(Ordering::Relaxed), GRAPHICS_ON_CARD.load(Ordering::Relaxed));
        let held = unsafe { &*(total as *const AtomicU64) }.load(Ordering::Relaxed);
        let want = word_for(self.start, held, system, info.Budget, info.CurrentUsage, graphics);
        if want == held && want < self.start {
            FLOORED.hit();
        }
        if want != self.last {
            word.store(want, Ordering::Relaxed);
            if want < self.start { LOWERED.hit() } else { RESTORED.hit() };
            self.last = want;
        }
        true
    }
}

fn run(sites: Option<(usize, usize)>, luid: LUID, dev: ID3D12Device, stop_event: Arc<WakeEvent>) {
    let adapter = match adapter_by_luid(luid) {
        Ok(a) => a,
        Err(e) => {
            host::log!("mem: budget: the device's adapter is not found: {e}; no memory line, and the word is left as the game wrote it");
            return;
        }
    };
    // (lane I2) The card's own memory, beside which "card in use" is read: in use above it is
    // held off the card at times (Windows pages it per submission).
    if let Ok(d) = unsafe { adapter.GetDesc() } {
        host::hud::card_total(d.DedicatedVideoMemory as u64);
        host::log!("mem: the card has {} MB of its own memory ({} MB of system memory dedicated, {} MB shared)", d.DedicatedVideoMemory >> 20, d.DedicatedSystemMemory >> 20, d.SharedSystemMemory >> 20);
    }
    let notify = match BudgetNotifications::new(Some(&adapter), Some(&dev), stop_event, trim_notify_enabled()) {
        Ok(n) => n,
        Err(e) => {
            host::log!("mem: budget: failed to create observer wake events: {e}");
            return;
        }
    };
    let mut word = Word::default();
    let mut minute: Option<std::time::Instant> = None;
    let mut next_ram = ram_log_enabled().then(|| Instant::now() + RAM_INTERVAL);
    let mut trim_logs = 0u32;
    let mut last_trim_log: Option<Instant> = None;
    loop {
        // Wakes immediately on a DXGI budget change, D3D12 trim notification, or shutdown;
        // otherwise runs the steady-state 1 Hz check with zero busy-wait.
        let wait_ms = next_ram.map_or(BUDGET_POLL_MS, |due| {
            due.saturating_duration_since(Instant::now())
                .as_millis()
                .clamp(1, BUDGET_POLL_MS as u128) as u32
        });
        let trim_notice = match notify.wait(wait_ms) {
            WakeReason::Stop => break,
            WakeReason::Trim(t) | WakeReason::BudgetAndTrim(t) => {
                let now = Instant::now();
                if trim_logs < 8 || last_trim_log.is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(5)) {
                    trim_logs = trim_logs.saturating_add(1);
                    last_trim_log = Some(now);
                    host::log!(
                        "mem: D3D12 trim notification received (flags={:#x}, trim={} MiB)",
                        t.flags,
                        t.num_bytes_to_trim >> 20,
                    );
                }
                Some(t)
            }
            WakeReason::BudgetChange | WakeReason::Timeout => None,
        };
        let info = video_memory(&adapter, DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
        let now = Instant::now();
        if next_ram.is_some_and(|due| now >= due) {
            next_ram = Some(now + RAM_INTERVAL);
            host::log!("mem: {}", ram_line(Some(&adapter), info.as_ref().ok()));
        }
        let Ok(info) = info else { continue };
        CARD_USAGE.store(info.CurrentUsage, Ordering::Relaxed);
        CARD_BUDGET.store(info.Budget, Ordering::Release);
        let _ = apply_pressure(&info, trim_notice);
        let kept = sites.is_some_and(|(at, total)| word.keep(at, total, &info));
        let held = sites.filter(|_| word.start != 0).map(|(_, total)| unsafe { &*(total as *const AtomicU64) }.load(Ordering::Relaxed));
        let w = (kept || word.stopped).then_some((word.last, word.start, held.unwrap_or(0)));
        let f = crate::figures();
        let streamed = GRAPHICS_ON_CARD.load(Ordering::Relaxed);
        let w = w.filter(|w| w.1 != 0);
        for (name, v) in gauges(&f, streamed, &info, w) {
            host::meter::gauge(name, v);
        }
        // (lane I2) The shared segment each second: system memory the card reaches. Ours there is
        // the PC memory mem opened for the card; the rest is the runtime's and driver's own (upload
        // and read-back heaps among them) and what Windows demoted from the card over its budget.
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let shared = unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared) }.is_ok().then_some(shared);
        host::hud::card_memory(info.CurrentUsage, info.Budget, shared.as_ref().map_or(0, |s| s.CurrentUsage));
        if let Some(s) = &shared {
            for (name, v) in shared_gauges(s.CurrentUsage, crate::homes::opened_bytes()) {
                host::meter::gauge(name, v);
            }
        }
        // The gauges reach the meter's line each second; the whole line goes to the log each minute.
        if minute.is_none_or(|m| m.elapsed().as_secs() >= 60) {
            minute = Some(std::time::Instant::now());
            host::meter::gauge("mem: card heaps that read like PC memory MB", crate::honest::check() as f64);
            host::log!("{}", line(&f, streamed, SYSTEM.load(Ordering::Relaxed), &info, w));
            // The shared segment: system memory the card reaches (the opened PC memory, what Windows
            // demotes over the local budget). A create fails for memory only when both are spent.
            if let Some(shared) = &shared {
                host::log!("mem: the card's shared segment {} of {} MB budget (local {} of {} MB)", shared.CurrentUsage >> 20, shared.Budget >> 20, info.CurrentUsage >> 20, info.Budget >> 20);
            }
            // Over the budget: the largest committed resources, to set beside the console's sizes.
            if info.CurrentUsage > info.Budget {
                for (i, (owner, bytes, what)) in crate::ledger::largest(20).iter().enumerate() {
                    host::log!("mem: largest card resource {}: {} MB, {owner}, {what}", i + 1, bytes >> 20);
                }
            }
            let slow = crate::homes::slow_line();
            if !slow.is_empty() {
                host::log!("mem: card bound PC memory (slow form) so far: {slow}");
            }
            if crate::ownership::on() {
                let slow_owner = crate::ownership::slow_by_owner_line();
                if !slow_owner.is_empty() {
                    host::log!("mem: card bound PC memory (slow form) by owner: {slow_owner}");
                }
                crate::ownership::publish_gauges(host::meter::world_secs().is_some());
            }
        }
    }
}

/// The line's figures as the meter's gauges (MB): the per-second line and the scorecard.
fn gauges(f: &crate::Figures, streamed_on_card: u64, info: &DXGI_QUERY_VIDEO_MEMORY_INFO, word: Option<(u64, u64, u64)>) -> Vec<(&'static str, f64)> {
    let mb = |b: u64| (b >> 20) as f64;
    let card2 = if f.pool.1 { f.pool.0 } else { 0 } + f.pieces + f.ring;
    let mut g = vec![
        ("mem: card in use MB", mb(info.CurrentUsage)),
        ("mem: card budget MB", mb(info.Budget)),
        // (orchestrator, run 19) The machine's free commit: the run's process ended with no crash line while
        // three compilers died of out-of-memory in the same second. A run that ends near 0 here died of it.
        ("mem: system commit free MB", mb(crate::status().ullAvailPageFile)),
        ("mem: process commit MB", mb(crate::process_commit())),
        ("mem: 1 static assets PC MB", mb(f.pc[0] as u64)),
        ("mem: 1 static assets card copies MB", mb(streamed_on_card)),
        ("mem: 2 per-frame PC MB", mb(f.pc[1] as u64)),
        ("mem: 2 per-frame card MB", mb(card2 as u64)),
        ("mem: 3 card results PC MB", mb(f.pc[2] as u64)),
        ("mem: 4 processor-only PC MB", mb(f.pc[3] as u64)),
        ("mem: pages shown nowhere MB", mb(f.pages_nowhere as u64)),
        ("mem: card in none of mem's homes MB", mb(info.CurrentUsage.saturating_sub(streamed_on_card + card2 as u64))),
        // What is in use beyond mem's homes and every owner's figure: the driver's own (the
        // pipelines it holds, the runtime's), and anything made with no owner named.
        ("mem: card in no owner's figure MB", mb(info.CurrentUsage.saturating_sub(card2 as u64 + crate::ledger::total()))),
    ];
    for (owner, bytes, _) in crate::ledger::owners() {
        g.push((owner_gauge(owner), mb(bytes.max(0) as u64)));
    }
    if let Some((w, _, total)) = word {
        g.push(("mem: loader word MB", mb(w)));
        g.push(("mem: loader total MB", mb(total)));
    }
    g
}

/// (lane I2) The shared segment's gauges (MB): in use, the PC memory mem opened for the card,
/// and the rest (the runtime's and driver's system-memory heaps, and what Windows demoted from
/// the card: over the local budget this is the figure that grows with demotion).
fn shared_gauges(in_use: u64, opened: u64) -> [(&'static str, f64); 3] {
    let mb = |b: u64| (b >> 20) as f64;
    [
        ("mem: card shared segment in use MB", mb(in_use)),
        ("mem: card shared segment: PC memory opened for the card MB", mb(opened)),
        ("mem: card shared segment beyond the PC memory opened MB", mb(in_use.saturating_sub(opened))),
    ]
}

#[cfg(test)]
#[test]
fn the_shared_segment_splits_into_opened_and_the_rest() {
    let g = shared_gauges(11_589 << 20, 9_000 << 20);
    assert_eq!(g.map(|x| x.1), [11_589.0, 9_000.0, 2_589.0]);
    assert_eq!(shared_gauges(5 << 20, 9 << 20)[2].1, 0.0, "opened over in use (a release between the reads) gives 0, never a wrap");
}

/// The gauge name of an owner's card bytes (made once per owner).
fn owner_gauge(owner: &'static str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<(&'static str, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut n = NAMES.lock().unwrap();
    if let Some(&(_, g)) = n.iter().find(|x| x.0 == owner) {
        return g;
    }
    let g: &'static str = Box::leak(format!("mem: card held by {owner} MB").into_boxed_str());
    n.push((owner, g));
    g
}

/// The memory line (plan 17.2, gate 4): MB by the four kinds, PC and card apart; card memory in
/// use beside the budget; what is on the card in none of mem's homes; the loader's word.
pub(crate) fn line(f: &crate::Figures, streamed_on_card: u64, system: u64, info: &DXGI_QUERY_VIDEO_MEMORY_INFO, word: Option<(u64, u64, u64)>) -> String {
    let mb = |b: u64| b >> 20;
    let pool_card = if f.pool.1 { f.pool.0 as u64 } else { 0 };
    let kind2_card = pool_card + (f.pieces + f.ring) as u64;
    let ours_on_card = streamed_on_card + kind2_card;
    let word = match word {
        Some((w, game, total)) => format!("loader word {} MB (game's {}, loader's total {})", mb(w), mb(game), mb(total)),
        None => "loader word not kept".into(),
    };
    let owners: String = crate::ledger::owners().iter().filter(|o| o.1 > 0).map(|(o, b, n)| format!(", {o} {} MB in {n}", mb(*b as u64))).collect();
    let unowned = mb(info.CurrentUsage.saturating_sub(kind2_card + crate::ledger::total()));
    format!(
        "mem line: 1 static assets PC {} MB, card copies {} MB (stream's system pages {} MB) | 2 per-frame PC {} MB, card {} MB (pool {} MB{}, pieces {} MB, ring {} MB) | 3 card results PC {} MB | 4 processor-only PC {} MB | pages shown nowhere {} MB | card {} of {} MB budget, {} MB of it in none of mem's homes (by owner{owners}; in no owner's figure {unowned} MB: the driver's pipelines and its own) | {word}",
        mb(f.pc[0] as u64), mb(streamed_on_card), mb(system),
        mb(f.pc[1] as u64), mb(kind2_card), mb(f.pool.0 as u64), if f.pool.1 || f.pool.0 == 0 { "" } else { " upload heaps in PC memory" }, mb(f.pieces as u64), mb(f.ring as u64),
        mb(f.pc[2] as u64), mb(f.pc[3] as u64), mb(f.pages_nowhere as u64),
        mb(info.CurrentUsage), mb(info.Budget), mb(info.CurrentUsage.saturating_sub(ours_on_card)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::mpsc;
    use windows::Win32::Foundation::{E_NOINTERFACE, S_OK};
    const M: u64 = 1 << 20;

    /// Mock COM `ID3D12Device15` state recording registration, callback pointer, cookie, and release.
    struct MockTrimState {
        cookie_to_issue: u32,
        register_calls: AtomicU32,
        unregister_calls: AtomicU32,
        unregistered_cookie: AtomicU32,
        released: AtomicBool,
        callback: Mutex<Option<(D3D12PfnTrimNotificationCallback, usize)>>,
    }

    impl MockTrimState {
        fn new(cookie: u32) -> Arc<Self> {
            Arc::new(Self {
                cookie_to_issue: cookie,
                register_calls: AtomicU32::new(0),
                unregister_calls: AtomicU32::new(0),
                unregistered_cookie: AtomicU32::new(0),
                released: AtomicBool::new(false),
                callback: Mutex::new(None),
            })
        }

        fn invoke_callback(&self, flags: D3D12TrimNotificationFlags, num_bytes_to_trim: u64) {
            let (cb, ctx) = self
                .callback
                .lock()
                .unwrap()
                .expect("trim callback not registered");
            let notif = D3D12TrimNotification {
                p_context: ctx as *mut c_void,
                flags,
                num_bytes_to_trim,
            };
            unsafe { cb(&notif) };
        }
    }

    #[repr(C)]
    struct MockDevice15VtblRaw {
        entries: [usize; 85],
    }

    #[repr(C)]
    struct MockDevice15Obj {
        vtbl: *const MockDevice15VtblRaw,
        refs: AtomicU32,
        state: Arc<MockTrimState>,
    }

    unsafe extern "system" fn mock_qi(
        _this: *mut c_void,
        _iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if !out.is_null() {
            unsafe { *out = std::ptr::null_mut() };
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn mock_add_ref(this: *mut c_void) -> u32 {
        let obj = unsafe { &*(this as *const MockDevice15Obj) };
        obj.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn mock_release(this: *mut c_void) -> u32 {
        let obj = unsafe { &*(this as *const MockDevice15Obj) };
        let prev = obj.refs.fetch_sub(1, Ordering::Release);
        if prev == 1 {
            std::sync::atomic::fence(Ordering::Acquire);
            obj.state.released.store(true, Ordering::Release);
            unsafe { drop(Box::from_raw(this as *mut MockDevice15Obj)) };
        }
        prev - 1
    }

    unsafe extern "system" fn mock_register_trim(
        this: *mut c_void,
        data: *mut D3D12RegisterTrimNotification,
    ) -> HRESULT {
        let obj = unsafe { &*(this as *const MockDevice15Obj) };
        let d = unsafe { &mut *data };
        obj.state.register_calls.fetch_add(1, Ordering::AcqRel);
        let cb = d.pfn_callback.expect("pfnCallback must be non-null");
        *obj.state.callback.lock().unwrap() = Some((cb, d.p_context as usize));
        d.callback_cookie = obj.state.cookie_to_issue;
        S_OK
    }

    unsafe extern "system" fn mock_unregister_trim(this: *mut c_void, cookie: u32) -> HRESULT {
        let obj = unsafe { &*(this as *const MockDevice15Obj) };
        obj.state.unregister_calls.fetch_add(1, Ordering::AcqRel);
        obj.state.unregistered_cookie.store(cookie, Ordering::Release);
        *obj.state.callback.lock().unwrap() = None;
        S_OK
    }

    fn mock_device15(cookie: u32) -> (Device15, Arc<MockTrimState>) {
        static VTBL: OnceLock<MockDevice15VtblRaw> = OnceLock::new();
        let vtbl = VTBL.get_or_init(|| {
            assert_eq!(size_of::<MockDevice15VtblRaw>(), size_of::<ID3D12Device15Vtbl>());
            let mut entries = [0usize; 85];
            entries[0] = mock_qi as *const () as usize;
            entries[1] = mock_add_ref as *const () as usize;
            entries[2] = mock_release as *const () as usize;
            entries[83] = mock_register_trim as *const () as usize;
            entries[84] = mock_unregister_trim as *const () as usize;
            MockDevice15VtblRaw { entries }
        });
        let state = MockTrimState::new(cookie);
        let raw = Box::into_raw(Box::new(MockDevice15Obj {
            vtbl: vtbl as *const MockDevice15VtblRaw,
            refs: AtomicU32::new(1),
            state: Arc::clone(&state),
        }));
        let dev15 = unsafe { Device15::from_raw_com(IUnknown::from_raw(raw.cast())) };
        (dev15, state)
    }

    fn test_dxgi_adapter() -> IDXGIAdapter3 {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            f.EnumWarpAdapter::<IDXGIAdapter3>().unwrap()
        }
    }

    #[test]
    fn trim_notification_abi_matches_agility_1_621_header() {
        // Exact D3D12_TRIM_NOTIFICATION_FLAGS values from 1.621.0 d3d12.h.
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_NONE.0, 0x0);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM.0, 0x1);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM.0, 0x2);
        assert_eq!(D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET.0, 0x4);
        assert_eq!(size_of::<D3D12TrimNotificationFlags>(), 4);
        assert_eq!(align_of::<D3D12TrimNotificationFlags>(), 4);

        // Exact D3D12_TRIM_NOTIFICATION layout on x64 Windows (d3d12.h).
        assert_eq!(size_of::<D3D12TrimNotification>(), 24);
        assert_eq!(align_of::<D3D12TrimNotification>(), 8);
        assert_eq!(offset_of!(D3D12TrimNotification, p_context), 0);
        assert_eq!(offset_of!(D3D12TrimNotification, flags), 8);
        assert_eq!(offset_of!(D3D12TrimNotification, num_bytes_to_trim), 16);

        // Exact D3D12_REGISTER_TRIM_NOTIFICATION layout on x64 Windows (d3d12.h).
        assert_eq!(size_of::<D3D12RegisterTrimNotification>(), 24);
        assert_eq!(align_of::<D3D12RegisterTrimNotification>(), 8);
        assert_eq!(offset_of!(D3D12RegisterTrimNotification, pfn_callback), 0);
        assert_eq!(offset_of!(D3D12RegisterTrimNotification, p_context), 8);
        assert_eq!(offset_of!(D3D12RegisterTrimNotification, callback_cookie), 16);

        // Exact IID_ID3D12Device15 and vtable slots 83 & 84 directly after ID3D12Device14 (slots 0..=82).
        assert_eq!(
            IID_ID3D12_DEVICE15,
            GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b)
        );
        let ptr_sz = size_of::<usize>();
        assert_eq!(size_of::<ID3D12Device14_Vtbl>(), 83 * ptr_sz);
        assert_eq!(offset_of!(ID3D12Device15Vtbl, register_trim_notification_callback), 83 * ptr_sz);
        assert_eq!(offset_of!(ID3D12Device15Vtbl, unregister_trim_notification_callback), 84 * ptr_sz);
        assert_eq!(size_of::<ID3D12Device15Vtbl>(), 85 * ptr_sz);
    }

    #[test]
    fn event_wakeup_wakes_immediately_and_triggers_giver_on_observer_thread() {
        let _serial = crate::serial();
        static LAST_ASKED: AtomicU64 = AtomicU64::new(0);
        static CALL_COUNT: AtomicU32 = AtomicU32::new(0);
        static GIVER_TID: AtomicU32 = AtomicU32::new(0);

        fn test_giver(want: u64) -> u64 {
            LAST_ASKED.store(want, Ordering::Release);
            GIVER_TID.store(
                unsafe { windows::Win32::System::Threading::GetCurrentThreadId() },
                Ordering::Release,
            );
            CALL_COUNT.fetch_add(1, Ordering::AcqRel);
            want
        }

        LAST_ASKED.store(0, Ordering::Release);
        CALL_COUNT.store(0, Ordering::Release);
        GIVER_TID.store(0, Ordering::Release);

        let adapter = test_dxgi_adapter();
        let (dev15, mock) = mock_device15(0x4242);
        let stop_event = Arc::new(WakeEvent::new(true).unwrap());
        let notify = BudgetNotifications::with_device15(
            Some(&adapter),
            Some(dev15),
            Arc::clone(&stop_event),
            true,
        )
        .unwrap();
        assert!(notify.has_dxgi());
        assert!(notify.has_trim());
        let budget_ev_raw = notify.budget_event_handle().0 as usize;

        // Shared synthetic DXGI usage/budget snapshot controlled by the test.
        let usage = Arc::new(AtomicU64::new(14_200 * M));
        let budget = Arc::new(AtomicU64::new(13_800 * M));
        let usage_bg = Arc::clone(&usage);
        let budget_bg = Arc::clone(&budget);

        let (wake_tx, wake_rx) = mpsc::channel::<(WakeReason, u64, u32)>();
        let (ready_tx, ready_rx) = mpsc::channel::<u32>();

        let handle = std::thread::spawn(move || {
            let observer_tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
            ready_tx.send(observer_tid).unwrap();
            loop {
                let wake = notify.wait(BUDGET_POLL_MS);
                if wake == WakeReason::Stop {
                    break;
                }
                let trim_notice = match wake {
                    WakeReason::Trim(t) | WakeReason::BudgetAndTrim(t) => Some(t),
                    _ => None,
                };
                let info = DXGI_QUERY_VIDEO_MEMORY_INFO {
                    Budget: budget_bg.load(Ordering::Acquire),
                    CurrentUsage: usage_bg.load(Ordering::Acquire),
                    ..Default::default()
                };
                let given = apply_pressure_with(&info, trim_notice, |u, b| {
                    crate::residency::ask(&[("budget wake test giver", test_giver)], u, b)
                });
                wake_tx.send((wake, given, observer_tid)).unwrap();
            }
        });

        let observer_tid = ready_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        // DXGI signals the registered budget-change event once immediately on registration;
        // drain that initial event if Windows delivered it so the observer is parked in its
        // 1,000 ms wait before we measure explicit event-wakeup latency.
        if let Ok((init_reason, _, _)) = wake_rx.recv_timeout(Duration::from_millis(50)) {
            assert_eq!(init_reason, WakeReason::BudgetChange);
        }
        // Give the observer thread a moment to park inside `WaitForMultipleObjects(..., 1000)`.
        std::thread::sleep(Duration::from_millis(15));

        // 1. Signal the DXGI budget-change event: must wake far faster than the 1,000 ms timeout
        //    and run the giver on the observer thread for (14200 - 13800 + 256) MiB = 656 MiB.
        let budget_before = BUDGET_EVENTS.get();
        let t0 = Instant::now();
        unsafe { SetEvent(HANDLE(budget_ev_raw as _)) }.unwrap();
        let (reason1, given1, tid1) = wake_rx.recv_timeout(Duration::from_millis(250)).unwrap();
        let dt1 = t0.elapsed();
        assert_eq!(reason1, WakeReason::BudgetChange);
        assert!(dt1 < Duration::from_millis(100), "DXGI budget wakeup took {dt1:?} (expected < 100 ms)");
        assert_eq!(given1, (400 + 256) * M);
        assert_eq!(LAST_ASKED.load(Ordering::Acquire), (400 + 256) * M);
        assert_eq!(GIVER_TID.load(Ordering::Acquire), observer_tid);
        assert_eq!(tid1, observer_tid);
        assert!(BUDGET_EVENTS.get() >= budget_before + 1);

        // 2. Simulate WDDM invoking the D3D12 trim-notification callback from a separate thread
        //    while DXGI reports CurrentUsage == Budget (under/at budget) with TRIM_TO_BUDGET = 512 MiB:
        //    callback must NOT invoke the giver on the WDDM thread, and must wake the observer < 100 ms.
        usage.store(13_800 * M, Ordering::Release);
        let calls_before = CALL_COUNT.load(Ordering::Acquire);
        let trim_cb_before = TRIM_CALLBACKS.get();
        let trim_to_budget_before = TRIM_TO_BUDGET.get();
        let trim_wake_before = TRIM_WAKEUPS.get();

        std::thread::sleep(Duration::from_millis(15));
        let mock_wddm = Arc::clone(&mock);
        let t1 = Instant::now();
        let wddm_tid = std::thread::spawn(move || {
            let tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
            mock_wddm.invoke_callback(D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET, 512 * M);
            // Giver must NEVER execute synchronously on WDDM's callback thread.
            assert_ne!(GIVER_TID.load(Ordering::Acquire), tid);
            tid
        })
        .join()
        .unwrap();

        let (reason2, given2, _) = wake_rx.recv_timeout(Duration::from_millis(250)).unwrap();
        let dt2 = t1.elapsed();
        assert!(dt2 < Duration::from_millis(100), "D3D12 trim wakeup took {dt2:?} (expected < 100 ms)");
        assert_eq!(
            reason2,
            WakeReason::Trim(TrimNotice {
                flags: D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET.0,
                num_bytes_to_trim: 512 * M,
            })
        );
        assert_eq!(given2, (512 + 256) * M);
        assert_eq!(CALL_COUNT.load(Ordering::Acquire), calls_before + 1);
        assert_eq!(GIVER_TID.load(Ordering::Acquire), observer_tid);
        assert_ne!(observer_tid, wddm_tid);
        assert!(TRIM_CALLBACKS.get() >= trim_cb_before + 1);
        assert!(TRIM_TO_BUDGET.get() >= trim_to_budget_before + 1);
        assert!(TRIM_WAKEUPS.get() >= trim_wake_before + 1);

        // 3. PERIODIC_TRIM / RESTART_PERIODIC_TRIM while under budget wakes & counts flags without
        //    falsely invoking over-budget givers.
        let periodic_before = TRIM_PERIODIC.get();
        let restart_before = TRIM_RESTART_PERIODIC.get();
        let calls_before_periodic = CALL_COUNT.load(Ordering::Acquire);
        mock.invoke_callback(
            D3D12TrimNotificationFlags(
                D3D12_TRIM_NOTIFICATION_FLAG_PERIODIC_TRIM.0
                    | D3D12_TRIM_NOTIFICATION_FLAG_RESTART_PERIODIC_TRIM.0,
            ),
            0,
        );
        let (reason3, given3, _) = wake_rx.recv_timeout(Duration::from_millis(250)).unwrap();
        assert!(matches!(reason3, WakeReason::Trim(_)));
        assert_eq!(given3, 0);
        assert_eq!(CALL_COUNT.load(Ordering::Acquire), calls_before_periodic);
        assert!(TRIM_PERIODIC.get() >= periodic_before + 1);
        assert!(TRIM_RESTART_PERIODIC.get() >= restart_before + 1);

        // Verify `apply_pressure` restores true DXGI `(CurrentUsage, Budget)` in `card_memory_info()`.
        let under_info = DXGI_QUERY_VIDEO_MEMORY_INFO {
            Budget: 13_800 * M,
            CurrentUsage: 12_000 * M,
            ..Default::default()
        };
        let _ = apply_pressure(
            &under_info,
            Some(TrimNotice {
                flags: D3D12_TRIM_NOTIFICATION_FLAG_TRIM_TO_BUDGET.0,
                num_bytes_to_trim: 256 * M,
            }),
        );
        assert_eq!(crate::residency::card_memory_info(), Some((12_000 * M, 13_800 * M)));

        // Clean shutdown.
        let t_stop = Instant::now();
        stop_event.signal();
        handle.join().unwrap();
        assert!(t_stop.elapsed() < Duration::from_millis(100));
        assert_eq!(mock.unregister_calls.load(Ordering::Acquire), 1);
        assert_eq!(mock.unregistered_cookie.load(Ordering::Acquire), 0x4242);
        assert!(mock.released.load(Ordering::Acquire));
    }

    #[test]
    fn clean_unregister_on_shutdown_and_drop() {
        let _serial = crate::serial();
        let adapter = test_dxgi_adapter();
        let (dev15, mock) = mock_device15(0x51A7_1234);
        let stop_event = Arc::new(WakeEvent::new(true).unwrap());
        let notify = BudgetNotifications::with_device15(
            Some(&adapter),
            Some(dev15),
            Arc::clone(&stop_event),
            true,
        )
        .unwrap();
        assert!(notify.has_dxgi());
        assert!(notify.has_trim());
        assert_eq!(mock.register_calls.load(Ordering::Acquire), 1);
        assert_eq!(mock.unregister_calls.load(Ordering::Acquire), 0);

        let (entered_tx, entered_rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            loop {
                if notify.wait(BUDGET_POLL_MS) == WakeReason::Stop {
                    break;
                }
            }
            // `notify` drops here: unregisters D3D12 trim cookie, then DXGI cookie, then closes handles.
        });
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        std::thread::sleep(Duration::from_millis(15));

        let mut observer = ObserverHandle { stop_event, thread: Some(thread) };
        let t0 = Instant::now();
        observer.stop_and_join();
        let dt = t0.elapsed();
        assert!(dt < Duration::from_millis(100), "shutdown took {dt:?} (expected < 100 ms)");
        assert_eq!(mock.unregister_calls.load(Ordering::Acquire), 1);
        assert_eq!(mock.unregistered_cookie.load(Ordering::Acquire), 0x51A7_1234);
        assert!(mock.released.load(Ordering::Acquire));
    }

    #[test]
    fn opt_out_skips_trim_callback_registration() {
        let _serial = crate::serial();
        let adapter = test_dxgi_adapter();
        let (dev15, mock) = mock_device15(0x9999);
        let stop_event = Arc::new(WakeEvent::new(true).unwrap());
        let notify = BudgetNotifications::with_device15(
            Some(&adapter),
            Some(dev15),
            stop_event,
            false,
        )
        .unwrap();
        assert!(notify.has_dxgi());
        assert!(!notify.has_trim());
        assert_eq!(mock.register_calls.load(Ordering::Acquire), 0);
        drop(notify);
        assert_eq!(mock.unregister_calls.load(Ordering::Acquire), 0);
        assert!(mock.released.load(Ordering::Acquire));
    }

    #[test]
    fn real_d3d12_device15_trim_notification_roundtrip() {
        let _serial = crate::serial();
        let dev = crate::card::probe::device(true);
        let adapter = adapter_by_luid(unsafe { dev.GetAdapterLuid() }).unwrap();
        let stop_event = Arc::new(WakeEvent::new(true).unwrap());

        let exposed = Device15::from_device(&dev).is_ok();
        if host::AGILITY_SDK_VERSION.is_some_and(|v| v >= 619) {
            assert!(exposed, "Agility SDK >= 1.619 must expose ID3D12Device15");
        }

        let notify = BudgetNotifications::new(Some(&adapter), Some(&dev), stop_event, true).unwrap();
        assert!(notify.has_dxgi(), "DXGI budget notification must register on real adapter");
        if exposed {
            assert!(notify.has_trim(), "RegisterTrimNotificationCallback must succeed when ID3D12Device15 is exposed");
        }
        eprintln!(
            "budget probe (WARP, agility={:?}): ID3D12Device15 exposed={exposed}, dxgi={}, trim={}",
            host::AGILITY_SDK_VERSION,
            notify.has_dxgi(),
            notify.has_trim(),
        );
        // Clean drop exercises real UnregisterTrimNotificationCallback + UnregisterVideoMemoryBudgetChangeNotification.
        drop(notify);

        // Also exercise real hardware adapter if present on this machine (non-fatal on headless/WARP-only systems).
        let hw_probe: Option<ID3D12Device> = (|| unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let mut i = 0u32;
            loop {
                let Ok(a) = f.EnumAdapters1(i) else { break None };
                i += 1;
                let Ok(d) = a.GetDesc1() else { continue };
                if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    continue;
                }
                let mut dev_hw: Option<ID3D12Device> = None;
                if windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(
                    &a,
                    windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0,
                    &mut dev_hw,
                )
                .is_ok()
                {
                    break dev_hw;
                }
            }
        })();
        if let Some(hw_dev) = hw_probe {
            let hw_adapter = adapter_by_luid(unsafe { hw_dev.GetAdapterLuid() }).unwrap();
            let hw_stop = Arc::new(WakeEvent::new(true).unwrap());
            let hw_exposed = Device15::from_device(&hw_dev).is_ok();
            let hw_notify = BudgetNotifications::new(Some(&hw_adapter), Some(&hw_dev), hw_stop, true).unwrap();
            assert!(hw_notify.has_dxgi(), "DXGI budget notification must register on hardware adapter");
            if hw_exposed {
                assert!(hw_notify.has_trim(), "RegisterTrimNotificationCallback must succeed on hardware ID3D12Device15");
            }
            eprintln!(
                "budget probe (HW, agility={:?}): ID3D12Device15 exposed={hw_exposed}, dxgi={}, trim={}",
                host::AGILITY_SDK_VERSION,
                hw_notify.has_dxgi(),
                hw_notify.has_trim(),
            );
            drop(hw_notify);
        }
    }

    #[test]
    fn ram_snapshot_reports_physical_commit_and_process_memory() {
        let phys = physical_memory().unwrap();
        assert!((1..=phys.ullTotalPhys).contains(&phys.ullAvailPhys));
        assert!((1..=phys.ullTotalPageFile).contains(&phys.ullAvailPageFile));
        let (avail, limit) = system_commit().unwrap();
        assert!((1..=limit).contains(&avail));
        let process = process_memory().unwrap();
        assert!(process.PrivateUsage > 0);
        assert!(process.WorkingSetSize > 0);
    }

    #[test]
    fn the_word_follows_the_card_and_never_passes_the_games_value() {
    let _serial = crate::serial();
        let start = 6236 * M;
        // Plenty of card room: the game's own value.
        assert_eq!(word_for(start, 0, 1000 * M, 9300 * M, 4000 * M, 0), start);
        // 3,000 MiB used by others, 2,000 MiB of streamed graphics on the card, 500 MiB system pages:
        // the card holds 9,300 - 3,000 = 6,300 MiB of graphics; word = 500 + 6,300, capped.
        assert_eq!(word_for(start, 0, 500 * M, 9300 * M, 5000 * M, 2000 * M), start);
        // A smaller budget (another program took card memory): lowered.
        assert_eq!(word_for(start, 0, 500 * M, 6000 * M, 5000 * M, 2000 * M), 3500 * M);
        // Over budget already: only the system pages remain.
        assert_eq!(word_for(start, 0, 500 * M, 2000 * M, 5000 * M, 2000 * M), 500 * M);
        // Never below what the loader already holds.
        assert_eq!(word_for(start, 4000 * M, 500 * M, 6000 * M, 5000 * M, 2000 * M), 4000 * M);
    }
}

#[cfg(test)]
mod commit_tests {
    /// The process's commit charge is read (a running test process holds more than 1 MB and less than 1 TB).
    #[test]
    fn the_process_commit_is_read() {
        let b = crate::process_commit();
        assert!(b > 1 << 20 && b < 1 << 40, "{b}");
    }
}
