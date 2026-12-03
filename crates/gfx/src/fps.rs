//! `VICTORY_FPS=<fps|0|unlocked>`: target frame rate override through the game's own video
//! settings frame-rate limit (`+0x210` in both the startup option block and the live settings
//! collection), so the engine's frame interval, simulation timestep floor, budget scaling, and
//! upscaler frame-time delta update coherently.
//!
//! - Unset or empty: stock behavior (unchanged).
//! - Positive integer `N` (clamped `30..=240`, e.g. `40`, `60`, `90`, `120`): writes `N` to the
//!   settings limit and paces frame-event waits to `round(1_000_000 / N)` microseconds.
//! - `0` / `unlocked` / `uncapped`: writes `1000` (never `0`, avoiding the engine's `30.0`
//!   fallback when VSync is off or divided) so the timestep floor drops to `1 ms` (variable `dt`),
//!   and disables frame-event sleep pacing.

use std::sync::OnceLock;

static APPLIED: host::Counter = host::Counter::new("gfx: frame-rate limit words overridden from VICTORY_FPS");

/// Parsed `VICTORY_FPS` operating mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `VICTORY_FPS` unset or invalid: stock title defaults and pacing.
    Stock,
    /// Explicit target frame rate (clamped `30..=240` fps).
    Cap(u32),
    /// Uncapped PC presentation (`0` / `unlocked` / `uncapped`): engine limit set to `1000`,
    /// frame-event sleep pacing off.
    Unlocked,
}

/// Offset of the 32-bit frame-rate limit word in the startup option block and live settings
/// collection (adjacent to the triple-buffer flag at `+0x20c`, which must remain untouched).
pub(crate) const LIMIT_OFFSET: usize = 0x210;

/// Engine limit written in unlocked mode so the timestep floor drops to `1 ms` without triggering
/// the zero-limit fallback to `30.0` fps.
pub(crate) const UNLOCKED_TITLE_FPS: u32 = 1000;

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Parse a `VICTORY_FPS` environment value.
pub(crate) fn parse(raw: Option<&str>) -> Mode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Mode::Stock;
    };
    if s.eq_ignore_ascii_case("unlocked") || s.eq_ignore_ascii_case("uncapped") {
        return Mode::Unlocked;
    }
    match s.parse::<u32>() {
        Ok(0) => Mode::Unlocked,
        Ok(n) => Mode::Cap(n.clamp(30, 240)),
        Err(_) => {
            host::log!("gfx: fps: ignoring unrecognized VICTORY_FPS={s:?} (expected integer 30..240, 0, or unlocked)");
            Mode::Stock
        }
    }
}

/// Active `VICTORY_FPS` mode for this process (or thread-local override in unit tests).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|t| t.get()) {
        return m;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_FPS").ok();
        let m = parse(raw.as_deref());
        match m {
            Mode::Stock => {}
            Mode::Cap(n) => host::log!(
                "gfx: fps: target {n} fps ({} us, 120Hz table={})",
                interval_us_for(n),
                if advertise_120hz_for(m) { "on" } else { "off" }
            ),
            Mode::Unlocked => host::log!(
                "gfx: fps: unlocked (engine limit {UNLOCKED_TITLE_FPS} fps, pacing off, 120Hz table=on)"
            ),
        }
        m
    })
}

#[inline]
pub(crate) fn active() -> bool {
    !matches!(mode(), Mode::Stock)
}

/// Rounded frame interval in microseconds for `fps` frames per second.
#[inline]
pub(crate) const fn interval_us_for(fps: u32) -> u32 {
    (1_000_000 + fps / 2) / fps
}

/// Value to write into the settings frame-rate limit word (`+0x210`), or `None` in stock mode.
#[inline]
pub(crate) fn title_fps() -> Option<u32> {
    title_fps_for(mode())
}

#[inline]
pub(crate) const fn title_fps_for(m: Mode) -> Option<u32> {
    match m {
        Mode::Stock => None,
        Mode::Cap(n) => Some(n),
        Mode::Unlocked => Some(UNLOCKED_TITLE_FPS),
    }
}

/// Desired frame-event pacing interval in microseconds:
/// - `None`: stock mode (honor `SetFrameIntervalX`'s length verbatim).
/// - `Some(0)`: unlocked mode (disable frame-event sleep pacing).
/// - `Some(us)`: pace to `us` once the title has established a non-zero frame interval.
#[inline]
pub(crate) fn pace_interval_us() -> Option<u32> {
    pace_interval_us_for(mode())
}

#[inline]
pub(crate) const fn pace_interval_us_for(m: Mode) -> Option<u32> {
    match m {
        Mode::Stock => None,
        Mode::Cap(n) => Some(interval_us_for(n)),
        Mode::Unlocked => Some(0),
    }
}

/// Target frame interval in microseconds used for telemetry slow-frame thresholds.
/// Unlocked mode uses `16667 us` (60 fps -> 20 ms slow-frame cutoff) so hitches remain visible.
#[inline]
pub(crate) fn telemetry_target_us() -> Option<u32> {
    match mode() {
        Mode::Stock => None,
        Mode::Cap(n) => Some(interval_us_for(n)),
        Mode::Unlocked => Some(interval_us_for(60)),
    }
}

/// Nominal FPS hint for scaling present-count-based retention windows (e.g. view cache age).
#[inline]
pub(crate) fn target_fps_hint() -> u32 {
    match mode() {
        Mode::Stock => 30,
        Mode::Cap(n) => n,
        Mode::Unlocked => 120,
    }
}

/// Whether `dxgi_refresh_rates` should advertise a 120 Hz mode so the engine selects its
/// 120 Hz frame-interval table (`8333 / 16667 / 25000 / 33333 us`).
#[inline]
pub(crate) fn advertise_120hz() -> bool {
    advertise_120hz_for(mode())
}

#[inline]
pub(crate) const fn advertise_120hz_for(m: Mode) -> bool {
    match m {
        Mode::Stock => false,
        Mode::Cap(n) => n > 60 || n == 40,
        Mode::Unlocked => true,
    }
}

/// Override the 32-bit frame-rate limit word at `base + 0x210` when `VICTORY_FPS` is active.
/// Leaves the triple-buffer flag (`+0x20c`) and all neighboring fields untouched.
///
/// # Safety
/// `base` must point to a valid startup option block or live settings collection (or be `0`).
pub(crate) unsafe fn override_limit(base: usize, what: &str) {
    let Some(fps) = title_fps() else { return };
    if base == 0 {
        return;
    }
    let ptr = (base + LIMIT_OFFSET) as *mut u32;
    let was = unsafe { *ptr };
    unsafe { *ptr = fps };
    if APPLIED.hit() <= 4 {
        host::log!("gfx: fps: {what} limit {was} -> {fps} (VICTORY_FPS)");
    }
}

/// Site `gfx_fps_apply` (`if-env VICTORY_FPS call-hook gfx_fps_apply`): post-hook on the
/// settings-apply helper call whose first argument (`rcx`) is the live settings collection,
/// right before the function reads `collection + 0x210` to update the frame budget and
/// simulation timestep floor.
///
/// # Safety
/// Called only by `host::bind`'s `call-hook` dispatcher with `collection` from `rcx`.
pub(crate) unsafe extern "system" fn apply(_ret: usize, collection: usize, _rdx: usize, _r8: usize, _r9: usize) {
    unsafe { override_limit(collection, "settings apply") };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes_intervals_and_refresh_advertising() {
        assert_eq!(parse(None), Mode::Stock);
        assert_eq!(parse(Some("")), Mode::Stock);
        assert_eq!(parse(Some("  ")), Mode::Stock);
        assert_eq!(parse(Some("bogus")), Mode::Stock);
        assert_eq!(parse(Some("0")), Mode::Unlocked);
        assert_eq!(parse(Some("unlocked")), Mode::Unlocked);
        assert_eq!(parse(Some("UNCAPPED")), Mode::Unlocked);
        assert_eq!(parse(Some("60")), Mode::Cap(60));
        assert_eq!(parse(Some("120")), Mode::Cap(120));
        assert_eq!(parse(Some("40")), Mode::Cap(40));
        assert_eq!(parse(Some("15")), Mode::Cap(30), "clamped to >= 30");
        assert_eq!(parse(Some("500")), Mode::Cap(240), "clamped to <= 240");

        assert_eq!(title_fps_for(Mode::Stock), None);
        assert_eq!(title_fps_for(Mode::Cap(60)), Some(60));
        assert_eq!(title_fps_for(Mode::Unlocked), Some(1000), "never writes 0 to avoid 30fps fallback");

        assert_eq!(pace_interval_us_for(Mode::Stock), None);
        assert_eq!(pace_interval_us_for(Mode::Cap(30)), Some(33_333));
        assert_eq!(pace_interval_us_for(Mode::Cap(40)), Some(25_000));
        assert_eq!(pace_interval_us_for(Mode::Cap(60)), Some(16_667));
        assert_eq!(pace_interval_us_for(Mode::Cap(90)), Some(11_111));
        assert_eq!(pace_interval_us_for(Mode::Cap(120)), Some(8_333));
        assert_eq!(pace_interval_us_for(Mode::Unlocked), Some(0));

        assert!(!advertise_120hz_for(Mode::Stock));
        assert!(!advertise_120hz_for(Mode::Cap(30)));
        assert!(advertise_120hz_for(Mode::Cap(40)));
        assert!(!advertise_120hz_for(Mode::Cap(60)));
        assert!(advertise_120hz_for(Mode::Cap(90)));
        assert!(advertise_120hz_for(Mode::Cap(120)));
        assert!(advertise_120hz_for(Mode::Unlocked));
    }

    #[test]
    fn override_and_apply_site_touch_only_frame_rate_limit_word() {
        let site = crate::exports().iter().find(|e| e.dll == "site" && e.name == "gfx_fps_apply").map(|e| e.addr as usize);
        assert_eq!(site, Some(apply as *const () as usize));

        let word = |v: &[u8], at: usize| u32::from_le_bytes(v[at..at + 4].try_into().unwrap());
        let put = |v: &mut [u8], at: usize, x: u32| v[at..at + 4].copy_from_slice(&x.to_le_bytes());

        let mut buf = vec![0u8; 0x240];
        buf[0x20c] = 0; // triple-buffer flag must stay 0
        put(&mut buf, 0x210, 30);
        put(&mut buf, 0x214, 2); // neighboring vsync word must stay untouched

        // Stock mode writes nothing.
        TEST_MODE.with(|t| t.set(Some(Mode::Stock)));
        unsafe { apply(0, buf.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!((buf[0x20c], word(&buf, 0x210), word(&buf, 0x214)), (0, 30, 2));

        // 60 fps writes 60 to +0x210 only.
        TEST_MODE.with(|t| t.set(Some(Mode::Cap(60))));
        unsafe { apply(0, buf.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!((buf[0x20c], word(&buf, 0x210), word(&buf, 0x214)), (0, 60, 2));

        // Unlocked mode writes 1000 (never 0) to +0x210 only.
        TEST_MODE.with(|t| t.set(Some(Mode::Unlocked)));
        unsafe { override_limit(buf.as_mut_ptr() as usize, "test") };
        assert_eq!((buf[0x20c], word(&buf, 0x210), word(&buf, 0x214)), (0, 1000, 2));

        TEST_MODE.with(|t| t.set(None));
    }

    #[test]
    fn dxgi_refresh_rates_advertises_120hz_only_when_needed() {
        use windows::Win32::Foundation::S_OK;
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_MODE_DESC1};

        // Stock and 60 fps return 0 modes (keep 60 Hz interval row).
        for m in [Mode::Stock, Mode::Cap(30), Mode::Cap(60)] {
            TEST_MODE.with(|t| t.set(Some(m)));
            let mut n = 99u32;
            let hr = unsafe { crate::dxgi_refresh_rates(std::ptr::null_mut(), 0, 0, &mut n, std::ptr::null_mut()) };
            assert_eq!((hr, n), (S_OK, 0), "mode {m:?} should not advertise 120 Hz");
        }

        // 40, 120, and unlocked advertise a single 120/1 Hz mode record.
        for m in [Mode::Cap(40), Mode::Cap(120), Mode::Unlocked] {
            TEST_MODE.with(|t| t.set(Some(m)));
            let mut n = 0u32;
            let hr = unsafe { crate::dxgi_refresh_rates(std::ptr::null_mut(), 0, 0, &mut n, std::ptr::null_mut()) };
            assert_eq!((hr, n), (S_OK, 1), "count query for {m:?}");

            let mut mode = DXGI_MODE_DESC1::default();
            let mut zero = 0u32;
            let hr_small = unsafe {
                crate::dxgi_refresh_rates(std::ptr::null_mut(), 0, 0, &mut zero, (&mut mode as *mut DXGI_MODE_DESC1).cast())
            };
            assert_eq!((hr_small, zero), (DXGI_ERROR_MORE_DATA, 1));

            let hr_fill = unsafe {
                crate::dxgi_refresh_rates(std::ptr::null_mut(), 28, 0, &mut n, (&mut mode as *mut DXGI_MODE_DESC1).cast())
            };
            assert_eq!((hr_fill, n), (S_OK, 1));
            assert_eq!((mode.RefreshRate.Numerator, mode.RefreshRate.Denominator), (120, 1));
        }

        TEST_MODE.with(|t| t.set(None));
    }
}
