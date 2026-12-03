//! `VICTORY_OUTPUT=<lines>` (lane I1 r3l; 1440 gives 2560x1440): the game's output at most that
//! many lines, through the game's own display option, as if its player had chosen that row of the
//! game's display table; the render kept at the size it has at the game's own output (on this
//! profile 2560x1440: the scale word 1.0 at a 1440 output), so only the output-sized targets shrink.
//! `VICTORY_OUTPUT_RENDER=game`: the scale left as the game sets it (the render follows the output
//! at 2/3), for comparison. Unset `VICTORY_OUTPUT`: everything as the game picks.
//!
//! exe: X-726 (the output's mode list is read for its refresh only: no row of it sizes anything);
//! X-727 (the output size: the option block's display size, read and snapped to the game's own
//! table at start, pushed again at each settings apply through the one function that writes the
//! output size; the window, the presented surface, so our swap chain and the stills, and the
//! upscaler's output follow it); X-728 (render = output x the upscaler's scale word, set to 2/3
//! before each render-size computation); X-730 (the presented surfaces' block, a fixed size
//! planned for two 3840x2160 surfaces and checked to be used within 2 MiB: sized here for the
//! surfaces at the output). Four sites in gfx.patches.txt and the addresses in gfx.sites.txt
//! (`output_size`, `output_buffers`, `output_format`), outside the tree.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

static FITTED: host::Counter = host::Counter::new("gfx: output sizes the game chose fitted to VICTORY_OUTPUT's lines (its display option at start, its output size at an apply)");
static SCALED: host::Counter = host::Counter::new("gfx: render scale words set to keep the render at the game's own output's size (VICTORY_OUTPUT)");

/// The game's own scale word (2/3), as the site's instruction writes it.
const GAME_SCALE: f32 = f32::from_bits(0x3f2a_aaab);
/// The largest output height the game chose (before the fit).
static CHOSEN: AtomicU32 = AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_SWITCH: std::cell::Cell<(u32, bool)> = const { std::cell::Cell::new((0, false)) };
    pub(crate) static TEST_SIZE_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static TEST_SURFACES: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// (lines, the game's render scale kept).
fn switch() -> (u32, bool) {
    #[cfg(test)]
    return TEST_SWITCH.with(|t| t.get());
    #[cfg(not(test))]
    {
        static S: std::sync::OnceLock<(u32, bool)> = std::sync::OnceLock::new();
        *S.get_or_init(|| {
            let n = std::env::var("VICTORY_OUTPUT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let game = std::env::var("VICTORY_OUTPUT_RENDER").as_deref() == Ok("game");
            if n != 0 {
                host::log!("gfx: output: at most {n} lines; render {}", if game { "as the game scales it" } else { "kept at the game's own output's size" });
            }
            (n, game)
        })
    }
}

/// (w, h) at most `n` lines, its shape kept; an unset option (h 0) is the 16:9 row of `n` lines.
/// `n` 0: unchanged.
fn fit(w: u32, h: u32, n: u32) -> (u32, u32) {
    match () {
        _ if n == 0 || (h != 0 && h <= n) => (w, h),
        _ if h == 0 => (n * 16 / 9, n),
        _ => ((w as u64 * n as u64 / h as u64) as u32, n),
    }
}

fn fitted(w: u32, h: u32, what: &str) -> (u32, u32) {
    CHOSEN.fetch_max(h, Relaxed);
    let f = fit(w, h, switch().0);
    if f != (w, h) && FITTED.hit() <= 4 {
        host::log!("gfx: output: {what} {w}x{h} fitted to {}x{} (VICTORY_OUTPUT)", f.0, f.1);
    }
    f
}

/// The scale that keeps the render at the game's own output's size: (2/3 x chosen) / now, at
/// most 1.0 (the upscaler's own ceiling); an unset option (chosen 0) renders at the output.
fn scale(chosen: u32, now: u32, n: u32, game: bool) -> f32 {
    match () {
        _ if n == 0 || game || now == 0 => GAME_SCALE,
        _ if chosen == 0 => 1.0,
        _ if chosen <= now => GAME_SCALE,
        _ => (GAME_SCALE * chosen as f32 / now as f32).min(1.0),
    }
}

static SECOND: host::Counter = host::Counter::new("gfx: the settings' second size set to the fitted display size (the game read it before the fit; VICTORY_OUTPUT)");

/// Site `gfx_output_option` (X-727: the start's read of the option block, at its byte copy;
/// registers: the block, the settings): the byte copy the site replaced, and the block's display
/// size fitted before the game reads it (the next instruction).
///
/// The game has by then already read the block once: the settings' second size (the size its
/// screen-space passes are laid out in: the videos and pictures before the world), which is the
/// block's own second size when the block's byte says it has one, else the display size. Read
/// before the fit, it stayed at the game's own output while the output shrank. So the game's read
/// is done again after the fit: with no second size of its own, and the settings' second size
/// still the display size the game read (anything else is not that read: left, and logged), the
/// settings' second size is the fitted display size.
///
/// Seen at a 1440-line output: with the second size left at 3840x2160, the pictures and videos
/// before the world covered the top-left 2/3 of the frame each way (output/own is that ratio);
/// with it set to the fitted size they fill the frame, and the world is as it was.
///
/// # Safety
/// Called by the site only, with the block and the settings.
pub(crate) unsafe extern "system" fn option(block: usize, settings: usize, _: usize, _: usize) {
    unsafe {
        let own_second = *((block + 0x1e8) as *const u8);
        *((settings + 0x13c) as *mut u8) = own_second;
        crate::fps::override_limit(block, "option block");
        let (pw, ph) = ((block + 0x204) as *mut u32, (block + 0x208) as *mut u32);
        let chosen = (*pw, *ph);
        let f = fitted(chosen.0, chosen.1, "display option");
        (*pw, *ph) = f;
        if f == chosen {
            return;
        }
        let (sw, sh) = ((settings + 0x134) as *mut u32, (settings + 0x138) as *mut u32);
        let was = (*sw, *sh);
        if own_second == 0 && was != chosen {
            host::log!("gfx: output: the settings' second size is {}x{}, not the display size {}x{} the game read: left as it is (VICTORY_OUTPUT)", was.0, was.1, chosen.0, chosen.1);
        } else if own_second == 0 {
            (*sw, *sh) = f;
            if SECOND.hit() <= 4 {
                host::log!("gfx: output: the settings' second size {}x{} set to the fitted {}x{} (VICTORY_OUTPUT)", was.0, was.1, f.0, f.1);
            }
        } else {
            host::log!("gfx: output: the block has a second size of its own, {}x{}: left as the game set it (VICTORY_OUTPUT fits the display size only)", was.0, was.1);
        }
    }
}

/// Site `gfx_output_size` (X-727: the one function that writes the output size after start,
/// jumped to with the game's (width, height)): both words written as it writes them, fitted.
///
/// # Safety
/// Called by the site only (or a test that set the size's address).
pub(crate) unsafe extern "system" fn size(w: u32, h: u32) {
    let (w, h) = fitted(w, h, "output size");
    let at = size_at();
    if at != 0 {
        unsafe { (*(at as *mut u32), *((at + 4) as *mut u32)) = (w, h) };
    }
}

/// The output size's two words (`output_size` in gfx.sites.txt; 0, and a stop, when absent).
fn size_at() -> usize {
    #[cfg(test)]
    return TEST_SIZE_AT.with(|t| t.get());
    #[cfg(not(test))]
    {
        static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *AT.get_or_init(|| crate::views::site("output_size").unwrap_or_else(|| host::stop!("gfx: no output_size in sites gfx.sites.txt with the output sites on: the output size is not written (X-727)", 0)))
    }
}

/// The presented surfaces' count (a word) and format (a byte), from the start's settings copy
/// (`output_buffers`, `output_format` in gfx.sites.txt; X-730).
fn surfaces() -> Option<(u32, u32)> {
    #[cfg(test)]
    return TEST_SURFACES.with(|t| t.get());
    #[cfg(not(test))]
    {
        static AT: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
        let (n, f) = (*AT.get_or_init(|| {
            let at = crate::views::site("output_buffers").zip(crate::views::site("output_format"));
            if at.is_none() {
                host::log!("gfx: no output_buffers or output_format in sites gfx.sites.txt: the presented surfaces' block keeps the game's size (X-730)");
            }
            at
        }))?;
        Some(unsafe { (*(n as *const u32), *(f as *const u8) as u32) })
    }
}

/// The block the game reserves for its presented surfaces, planned for two at 3840x2160 (X-730).
const PLANNED: (u32, u32) = (3840, 2160);
/// Its size on Series X.
const BLOCK_X: u64 = 0x400_0000;

static BLOCKS: host::Counter = host::Counter::new("gfx: presented surfaces' blocks sized for the output (the game's own slack kept)");

/// One presented surface's bytes as slot 25 answers them, as the game's carve rounds them (64 KiB).
fn surface_bytes(w: u32, h: u32, format: u32) -> Option<u64> {
    let d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w as u64, Height: h, DepthOrArraySize: 1, MipLevels: 1,
        Format: DXGI_FORMAT(format as i32), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let a = crate::allocation_answer(&crate::device()?, &[d]);
    (a.SizeInBytes != u64::MAX).then(|| (a.SizeInBytes + 0xffff) & !0xffff)
}

/// The block for `count` surfaces at the output (w, h) in `format`: the game's `block`, less what
/// the planned surfaces take beyond these (so its own slack is kept, and its check holds).
fn block_for(block: u64, count: u32, (w, h): (u32, u32), format: u32, bytes: impl Fn(u32, u32, u32) -> Option<u64>) -> u64 {
    if block != BLOCK_X || (w, h) == PLANNED || w == 0 || h == 0 {
        return block;
    }
    match (bytes(PLANNED.0, PLANNED.1, format), bytes(w, h, format)) {
        (Some(planned), Some(now)) => (block as i64 - count as i64 * (planned as i64 - now as i64)) as u64,
        _ => block,
    }
}

/// Site `gfx_output_block` (X-730: the presented surfaces' set-up, at its choice and store of the
/// block's size: `cmovnz rcx,rax; mov [rdi+8],rcx`, registers rdi rcx rax flags): the same choice,
/// the block sized for the output's surfaces.
///
/// # Safety
/// Called by the site only, with its registers.
pub(crate) unsafe extern "system" fn block(scope: usize, x: usize, s: usize, flags: usize) {
    let chosen = if flags & 0x40 == 0 { s } else { x } as u64;
    let at = size_at();
    let out = if at == 0 { (0, 0) } else { unsafe { (*(at as *const u32), *((at + 4) as *const u32)) } };
    let sized = match surfaces() {
        Some((count, format)) => block_for(chosen, count, out, format, surface_bytes),
        None => chosen,
    };
    if sized != chosen && BLOCKS.hit() <= 4 {
        host::log!("gfx: output: the presented surfaces' block {chosen} bytes sized {sized} for {}x{}", out.0, out.1);
    }
    unsafe { *((scope + 8) as *mut u64) = sized };
}

/// Site `gfx_output_scale` (X-728: the upscaler's set-up, at its store of the scale word;
/// register: the upscaler): the scale word, the game's 2/3 unless the switch keeps the render.
///
/// # Safety
/// Called by the site only, with the upscaler object.
pub(crate) unsafe extern "system" fn render_scale(upscaler: usize, _: usize, _: usize, _: usize) {
    let (n, game) = switch();
    let at = size_at();
    let now = if at == 0 { 0 } else { unsafe { *((at + 4) as *const u32) } };
    let s = scale(CHOSEN.load(Relaxed), now, n, game);
    if s != GAME_SCALE && SCALED.hit() == 1 {
        host::log!("gfx: output: render scale {s} (the game's {GAME_SCALE})");
    }
    unsafe { *((upscaler + 0x90) as *mut f32) = s };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_is_fitted_to_its_lines_and_the_render_kept_through_the_sites() {
        assert_eq!(fit(3840, 2160, 1440), (2560, 1440));
        assert_eq!(fit(2560, 1440, 1440), (2560, 1440));
        assert_eq!(fit(1920, 1080, 1440), (1920, 1080), "a smaller choice kept");
        assert_eq!(fit(0, 0, 1440), (2560, 1440), "an unset option: the 1440 row");
        assert_eq!(fit(3840, 2160, 0), (3840, 2160), "off: what the game picks");
        assert_eq!(scale(2160, 1440, 1440, false), 1.0, "(b): the render kept at 2560x1440");
        assert_eq!(scale(2160, 1800, 1800, false), GAME_SCALE * 2160.0 / 1800.0, "between: still 1440 lines of render");
        assert_eq!(scale(2160, 1080, 1080, false), 1.0, "at most 1.0");
        assert_eq!(scale(2160, 1440, 1440, true), GAME_SCALE, "(a): the game's own scale");
        assert_eq!(scale(2160, 2160, 0, false), GAME_SCALE, "off");
        assert_eq!(scale(0, 1440, 1440, false), 1.0, "an unset option: rendered at its 1440 lines");
        assert_eq!(scale(1080, 1080, 1440, false), GAME_SCALE, "the game's own smaller choice: its own scale");
        let site = |name: &str| crate::exports().iter().find(|e| e.dll == "site" && e.name == name).map(|e| e.addr as usize);
        assert_eq!(site("gfx_output_option"), Some(option as *const () as usize));
        assert_eq!(site("gfx_output_scale"), Some(render_scale as *const () as usize));
        // The option block and the settings as the start's read sees them.
        let mut block = vec![0u8; 0x300];
        let mut settings = vec![0u8; 0x200];
        block[0x1e8] = 0x5a;
        block[0x204..0x208].copy_from_slice(&3840u32.to_le_bytes());
        block[0x208..0x20c].copy_from_slice(&2160u32.to_le_bytes());
        let (b, s) = (block.as_mut_ptr() as usize, settings.as_mut_ptr() as usize);
        let word = |v: &[u8], at: usize| u32::from_le_bytes(v[at..at + 4].try_into().unwrap());
        unsafe { option(b, s, 0, 0) };
        assert_eq!((settings[0x13c], word(&block, 0x204), word(&block, 0x208)), (0x5a, 3840, 2160), "off: the site's byte copy only");
        TEST_SWITCH.with(|t| t.set((1440, false)));
        settings[0x13c] = 0;
        unsafe { option(b, s, 0, 0) };
        assert_eq!((settings[0x13c], word(&block, 0x204), word(&block, 0x208)), (0x5a, 2560, 1440));
        // The output size's writer, reached as the host's jump reaches it: the site's export.
        let mut out = [0u32; 2];
        TEST_SIZE_AT.with(|t| t.set(out.as_mut_ptr() as usize));
        let size: unsafe extern "system" fn(u32, u32) = unsafe { std::mem::transmute(site("gfx_output_size").unwrap()) };
        unsafe { size(3840, 2160) };
        assert_eq!(out, [2560, 1440]);
        // The upscaler's scale word at that output: 1.0, or the game's 2/3 for (a).
        let mut up = [0f32; 0x30];
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], 1.0);
        TEST_SWITCH.with(|t| t.set((1440, true)));
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], GAME_SCALE);
        TEST_SWITCH.with(|t| t.set((0, false)));
        unsafe { size(3840, 2160) };
        assert_eq!(out, [3840, 2160], "off: the game's function as it was");
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], GAME_SCALE, "off: the game's instruction as it was");
    }

    /// The settings' second size is read by the game before the site fits the display size: at a
    /// fitted output it follows the fit (the videos before the world covered 2/3 of a 1440-line
    /// frame while it did not), unless the block has a second size of its own; off, or with a
    /// choice already small enough, the settings are as the game wrote them.
    #[test]
    fn the_settings_second_size_follows_the_fitted_display_size() {
        let word = |v: &[u8], at: usize| u32::from_le_bytes(v[at..at + 4].try_into().unwrap());
        let put = |v: &mut [u8], at: usize, x: u32| v[at..at + 4].copy_from_slice(&x.to_le_bytes());
        // The block and the settings as the site finds them: the display size (w, h), the block's
        // own second size and its byte, and the settings' second size as the game's read left it.
        let run_seeded = |lines: u32, (w, h): (u32, u32), own: Option<(u32, u32)>, seed: Option<(u32, u32)>| {
            let mut block = vec![0u8; 0x300];
            let mut settings = vec![0u8; 0x200];
            put(&mut block, 0x204, w);
            put(&mut block, 0x208, h);
            if let Some((ow, oh)) = own {
                block[0x1e8] = 1;
                put(&mut block, 0x1ec, ow);
                put(&mut block, 0x1f0, oh);
            }
            let read = seed.unwrap_or(own.unwrap_or((w, h)));
            put(&mut settings, 0x134, read.0);
            put(&mut settings, 0x138, read.1);
            // Its neighbours, which the site must leave alone.
            put(&mut settings, 0x130, 0x1111_1111);
            TEST_SWITCH.with(|t| t.set((lines, false)));
            unsafe { option(block.as_mut_ptr() as usize, settings.as_mut_ptr() as usize, 0, 0) };
            TEST_SWITCH.with(|t| t.set((0, false)));
            assert_eq!((word(&settings, 0x130), settings[0x13c]), (0x1111_1111, own.is_some() as u8));
            assert_eq!((word(&block, 0x1ec), word(&block, 0x1f0)), own.unwrap_or((0, 0)), "the block's own second size is never written");
            ((word(&block, 0x204), word(&block, 0x208)), (word(&settings, 0x134), word(&settings, 0x138)))
        };
        let run = |lines, size, own| run_seeded(lines, size, own, None);
        assert_eq!(run(1440, (3840, 2160), None), ((2560, 1440), (2560, 1440)), "fitted: the second size is the fitted display size");
        assert_eq!(run(1080, (3840, 2160), None), ((1920, 1080), (1920, 1080)));
        assert_eq!(run(0, (3840, 2160), None), ((3840, 2160), (3840, 2160)), "off: as the game wrote them");
        assert_eq!(run(1440, (1920, 1080), None), ((1920, 1080), (1920, 1080)), "a choice already small enough: nothing written");
        assert_eq!(run(1440, (3840, 2160), Some((1920, 1080))), ((2560, 1440), (1920, 1080)), "a second size of the block's own is kept");
        assert_eq!(run(0, (3840, 2160), Some((1920, 1080))), ((3840, 2160), (1920, 1080)), "off, with a second size of its own");
        // A value no write of ours could leave: off and already small enough write nothing, and a
        // second size that is not the game's read of the display size is not ours to set.
        const OTHER: (u32, u32) = (7, 9);
        assert_eq!(run_seeded(0, (3840, 2160), None, Some(OTHER)), ((3840, 2160), OTHER), "off: not written");
        assert_eq!(run_seeded(1440, (1920, 1080), None, Some(OTHER)), ((1920, 1080), OTHER), "already small enough: not written");
        assert_eq!(run_seeded(1440, (3840, 2160), None, Some(OTHER)), ((2560, 1440), OTHER), "not the game's read: left");
    }

    #[test]
    fn option_block_overrides_frame_rate_limit_even_without_output_fit() {
        let word = |v: &[u8], at: usize| u32::from_le_bytes(v[at..at + 4].try_into().unwrap());
        let put = |v: &mut [u8], at: usize, x: u32| v[at..at + 4].copy_from_slice(&x.to_le_bytes());

        let mut block = vec![0u8; 0x240];
        let mut settings = vec![0u8; 0x200];
        put(&mut block, 0x204, 3840);
        put(&mut block, 0x208, 2160);
        block[0x20c] = 0; // tripleBuffered stays 0
        put(&mut block, 0x210, 30);

        TEST_SWITCH.with(|t| t.set((0, false)));
        crate::fps::TEST_MODE.with(|t| t.set(Some(crate::fps::Mode::Cap(60))));
        unsafe { option(block.as_mut_ptr() as usize, settings.as_mut_ptr() as usize, 0, 0) };
        crate::fps::TEST_MODE.with(|t| t.set(None));

        assert_eq!(
            (word(&block, 0x204), word(&block, 0x208), block[0x20c], word(&block, 0x210)),
            (3840, 2160, 0, 60),
            "VICTORY_FPS overrides +0x210 even when VICTORY_OUTPUT is off, leaving tripleBuffered=0"
        );
    }
}
