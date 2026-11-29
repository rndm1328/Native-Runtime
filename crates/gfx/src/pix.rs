//! Diag: a PIX GPU capture of world frames (`VICTORY_PIX_CAPTURE=<present>,<frames>[,<file>]`),
//! so a fault is hunted on one recorded frame, replayed on the card and on the software renderer,
//! instead of in live runs. Off by default, and in builds without debug assertions.
//!
//! - **Before the device:** PIX's capturer library (`WinPixGpuCapturer.dll`) must be in the process
//!   before the first Direct3D 12 call. If `pixtool launch` put it there it is used; otherwise the
//!   newest PIX under `%ProgramFiles%\Microsoft PIX\<version>\` is loaded (what pix3.h's
//!   `PIXLoadLatestWinPixGpuCapturerLibrary` does).
//! - **At present `<present>`** (gfx's own count, `gfx: presents`): the capturer's
//!   `CaptureNextFrame(file, frames)` (pix3.h's `PIXGpuCaptureNextFrames`): a present-to-present
//!   capture of the next `<frames>` frames, starting at the swap chain's next present. The file
//!   defaults to `<cache dir>\pix\present-<present>.wpix`.
//! - The capturer's exports and their signatures are pix3_win.h's (Microsoft's PixEvents
//!   repository): `CaptureNextFrame(PCWSTR, UINT32) -> HRESULT`,
//!   `BeginProgrammaticGpuCapture(const PIXCaptureParameters*) -> HRESULT`,
//!   `EndProgrammaticGpuCapture() -> HRESULT`, `GetIsAttachedToPix() -> bool`.

use windows::core::{HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

const CAPTURER: &str = "WinPixGpuCapturer.dll";

#[derive(Debug, PartialEq)]
pub(crate) struct Ask {
    /// The present after which the capture is asked for.
    pub at: u64,
    /// (orchestrator) `world+N` in place of a present: the Nth present whose frame had over 100 draws
    /// (the door's present number differs from run to run by hundreds).
    pub world: Option<u32>,
    pub frames: u32,
    pub file: std::path::PathBuf,
}

/// The switch's value, read: `<present>,<frames>[,<file>]`; anything else is no capture.
pub(crate) fn parse(v: &str, cache: &std::path::Path) -> Option<Ask> {
    let mut p = v.splitn(3, ',');
    let first = p.next()?.trim();
    let (at, world) = match first.strip_prefix("world") {
        Some(k) => (u64::MAX, Some(k.trim_start_matches('+').parse().ok().filter(|&k| k > 0).or((k.is_empty()).then_some(1))?)),
        None => (first.parse().ok()?, None),
    };
    let frames = p.next()?.trim().parse().ok().filter(|&f| f > 0)?;
    let file = p.next().map(|f| f.trim().into()).unwrap_or_else(|| cache.join("pix").join(if world.is_some() { "world.wpix".to_string() } else { format!("present-{at}.wpix") }));
    Some(Ask { at, world, frames, file })
}

fn ask() -> Option<&'static Ask> {
    static ASK: std::sync::OnceLock<Option<Ask>> = std::sync::OnceLock::new();
    ASK.get_or_init(|| {
        if !cfg!(debug_assertions) {
            return None;
        }
        let v = std::env::var("VICTORY_PIX_CAPTURE").ok()?;
        let a = parse(&v, &host::paths::cache_dir());
        if a.is_none() {
            host::log!("gfx: VICTORY_PIX_CAPTURE={v:?} is not <present>,<frames>[,<file>]: no capture");
        }
        a
    })
    .as_ref()
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// The capturer already in the process (pixtool's), else the newest installed PIX's, loaded.
fn capturer() -> Option<HMODULE> {
    if let Ok(m) = unsafe { GetModuleHandleW(PCWSTR(wide(CAPTURER).as_ptr())) } {
        host::log!("gfx: PIX capture: the capturer is already in the process (launched by PIX)");
        return Some(m);
    }
    let root = std::path::PathBuf::from(std::env::var_os("ProgramFiles")?).join("Microsoft PIX");
    let version = |n: &str| n.split('.').map(|p| p.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>();
    let newest = std::fs::read_dir(&root).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.join(CAPTURER).is_file())
        .max_by_key(|p| version(&p.file_name().unwrap_or_default().to_string_lossy()))?;
    let path = newest.join(CAPTURER);
    match unsafe { LoadLibraryW(PCWSTR(wide(&path.to_string_lossy()).as_ptr())) } {
        Ok(m) => {
            host::log!("gfx: PIX capture: loaded {} before the device", path.display());
            Some(m)
        }
        Err(e) => {
            host::log!("gfx: PIX capture: loading {} failed ({e}): no capture", path.display());
            None
        }
    }
}

static MODULE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// First in `make_device`, before any Direct3D 12 call: with the switch on, the capturer loaded.
/// Off: nothing (no module looked up or loaded).
pub(crate) fn before_device() {
    if let Some(a) = ask() {
        let m = *MODULE.get_or_init(|| capturer().map(|m| m.0 as usize));
        if m.is_some() {
            host::log!("gfx: PIX capture: {} frame(s) asked for after present {} into {}", a.frames, a.at, a.file.display());
        }
    }
}

fn export(name: &[u8]) -> Option<unsafe extern "system" fn() -> isize> {
    let m = (*MODULE.get()?)?;
    unsafe { GetProcAddress(HMODULE(m as _), PCSTR(name.as_ptr())) }
}

/// At each present (gfx's count): the capture asked for at the switch's present.
pub(crate) fn at_present(n: u64) {
    let Some(a) = ask() else { return };
    if let Some(k) = a.world {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
        static LAST: AtomicU64 = AtomicU64::new(0);
        static WORLD: AtomicU32 = AtomicU32::new(0);
        let d = crate::TALLIED[crate::DRAW].get();
        if d - LAST.swap(d, Relaxed) <= 100 || WORLD.fetch_add(1, Relaxed) + 1 != k {
            return;
        }
    } else if a.at != n {
        return;
    }
    match capture_next(&a.file, a.frames) {
        None => host::log!("gfx: PIX capture: no capturer in the process at present {n}: no capture"),
        Some(hr) => {
            host::log!("gfx: PIX capture: CaptureNextFrame({}, {}) at present {n}: {hr:?} (attached to PIX: {:?})", a.file.display(), a.frames, attached());
            if hr.is_ok() && !ASKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                host::on_trap(hold);
            }
        }
    }
}

static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A crash after the capture was asked (run 43: the watchdog ended the process while the
/// capturer's threads were still writing, the file cut short): the process stays until the
/// capturer has closed the file. Deliberately not quick: the game is over, the file is the product.
fn hold(_: usize, _: usize) {
    let Some(a) = ask() else { return };
    let t = std::time::Instant::now();
    let done = held_until_closed(&a.file, std::time::Duration::from_secs(15), std::time::Duration::from_secs(600));
    let bytes = std::fs::metadata(&a.file).map(|m| m.len()).unwrap_or(0);
    host::log!("gfx: PIX capture: held the process {:.1} s at the crash: {} ({bytes} bytes)", t.elapsed().as_secs_f32(), if done { "the capturer closed the file: complete" } else { "NOT closed in time: the file is cut short" });
}

/// True once `file` exists, is not empty and opens with no sharing (its writer has closed it).
/// `appear`: how long to wait for the file to exist at all; `limit`: for the whole wait.
fn held_until_closed(file: &std::path::Path, appear: std::time::Duration, limit: std::time::Duration) -> bool {
    use std::os::windows::fs::OpenOptionsExt;
    let t = std::time::Instant::now();
    loop {
        match std::fs::OpenOptions::new().read(true).share_mode(0).open(file) {
            Ok(f) if f.metadata().map(|m| m.len() > 0).unwrap_or(false) => return true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && t.elapsed() > appear => return false,
            _ => {}
        }
        if t.elapsed() > limit {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

/// The capturer's `CaptureNextFrame`: a capture of the next `frames` frames from the swap chain's
/// next present; None without a capturer.
fn capture_next(file: &std::path::Path, frames: u32) -> Option<HRESULT> {
    let f = export(b"CaptureNextFrame\0")?;
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let name = wide(&file.to_string_lossy());
    // pix3_win.h: typedef HRESULT (WINAPI* CaptureNextFrameFn)(PCWSTR, UINT32).
    let f: unsafe extern "system" fn(PCWSTR, u32) -> HRESULT = unsafe { std::mem::transmute(f) };
    Some(unsafe { f(PCWSTR(name.as_ptr()), frames) })
}

fn attached() -> Option<bool> {
    export(b"GetIsAttachedToPix\0").map(|g| {
        // pix3_win.h: typedef bool (WINAPI* GetIsAttachedToPixFn)(void).
        let g: unsafe extern "system" fn() -> bool = unsafe { std::mem::transmute(g) };
        unsafe { g() }
    })
}

/// pix3.h's `PIXCaptureParameters` union: for a GPU capture only its first member, the file name,
/// is read; the rest (the timing member's fields) zero.
#[repr(C)]
struct CaptureParameters {
    file: PCWSTR,
    rest: [u64; 8],
}

/// A programmatic capture of what is submitted between the two calls (tests: no swap chain).
#[cfg(test)]
pub(crate) fn begin(file: &std::path::Path) -> Option<HRESULT> {
    let f = export(b"BeginProgrammaticGpuCapture\0")?;
    let name = wide(&file.to_string_lossy());
    let p = CaptureParameters { file: PCWSTR(name.as_ptr()), rest: [0; 8] };
    // pix3_win.h: typedef HRESULT (WINAPI* BeginProgrammaticGpuCaptureFn)(const PPIXCaptureParameters).
    let f: unsafe extern "system" fn(*const CaptureParameters) -> HRESULT = unsafe { std::mem::transmute(f) };
    Some(unsafe { f(&p) })
}

#[cfg(test)]
pub(crate) fn end() -> Option<HRESULT> {
    let f = export(b"EndProgrammaticGpuCapture\0")?;
    // pix3_win.h: typedef HRESULT (WINAPI* EndProgrammaticGpuCaptureFn)(void).
    let f: unsafe extern "system" fn() -> HRESULT = unsafe { std::mem::transmute(f) };
    Some(unsafe { f() })
}

#[cfg(test)]
pub(crate) fn load_for_tests() -> bool {
    MODULE.get_or_init(|| capturer().map(|m| m.0 as usize)).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_present_frames_and_file() {
        let c = std::path::Path::new("C:\\cache");
        assert_eq!(parse("120,1", c), Some(Ask { at: 120, world: None, frames: 1, file: c.join("pix").join("present-120.wpix") }));
        assert_eq!(parse(" 7 , 2 ,D:\\x.wpix", c), Some(Ask { at: 7, world: None, frames: 2, file: "D:\\x.wpix".into() }));
        assert_eq!(parse("world+3,1", c).map(|a| (a.at, a.world, a.frames)), Some((u64::MAX, Some(3), 1)), "the third world frame");
        assert_eq!(parse("world,1", c).map(|a| a.world), Some(Some(1)));
        assert_eq!(parse("world+0,1", c), None);
        for bad in ["", "120", "120,0", "a,1", "120,b", "-1,1"] {
            assert_eq!(parse(bad, c), None, "{bad:?}");
        }
    }

    /// Off (the switch unset): the device step and every present load nothing and call nothing.
    #[test]
    fn the_hold_waits_for_the_writer_to_close_the_file() {
        use std::os::windows::fs::OpenOptionsExt;
        let ms = std::time::Duration::from_millis;
        let f = std::env::temp_dir().join(format!("victory-pix-hold-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&f);
        assert!(!held_until_closed(&f, ms(0), ms(300)), "no file: not complete");
        let w = std::fs::OpenOptions::new().write(true).create(true).share_mode(1).open(&f).unwrap();
        std::io::Write::write_all(&mut &w, b"x").unwrap();
        assert!(!held_until_closed(&f, ms(0), ms(600)), "the writer still has it open");
        drop(w);
        assert!(held_until_closed(&f, ms(0), ms(600)), "closed and not empty");
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn the_switch_off_loads_and_calls_nothing() {
        if std::env::var_os("VICTORY_PIX_CAPTURE").is_some() {
            return; // a run that set it on purpose
        }
        before_device();
        for n in 0..300 {
            at_present(n);
        }
        assert!(ask().is_none());
        assert!(MODULE.get().is_none(), "no capturer looked up");
        assert!(unsafe { GetModuleHandleW(PCWSTR(wide(CAPTURER).as_ptr())) }.is_err(), "no capturer in the process");
    }

    /// Run alone, with PIX installed (`cargo test -p gfx pix_captures -- --ignored --test-threads=1`;
    /// `VICTORY_PIX_TEST_DIR` names the folder, default `%TEMP%`): the capturer
    /// loaded before the process's first Direct3D 12 call, a WARP device, and a programmatic
    /// capture around a compute pass that writes a dispatch record and an indirect dispatch that
    /// reads it: the file the replay reader is tried on.
    #[test]
    #[ignore]
    fn pix_captures_an_indirect_dispatch_on_warp() {
        capture_an_indirect_dispatch("victory-pix-test.wpix", false);
    }

    /// As above, with the dispatch record in a heap opened over PC memory
    /// (`OpenExistingHeapFromAddress`: the game's pools in the PC-memory form): whether PIX takes
    /// such a heap (its capturer refuses shared heaps).
    #[test]
    #[ignore]
    fn pix_captures_a_record_in_a_heap_opened_over_pc_memory_on_warp() {
        capture_an_indirect_dispatch("victory-pix-test-opened.wpix", true);
    }

    /// The live path's call, `CaptureNextFrame`, on WARP: a hidden window's swap chain presents
    /// a cleared back buffer each frame; after the third present the capture of the next two
    /// frames is asked for, and five more presents follow. The file must appear.
    #[test]
    #[ignore]
    fn pix_captures_the_next_frames_of_a_swap_chain_on_warp() {
        use windows::core::{w, Interface};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::{Common::*, *};
        use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DefWindowProcW, RegisterClassW, WINDOW_EX_STYLE, WNDCLASSW, WS_OVERLAPPEDWINDOW};
        let file = std::env::var_os("VICTORY_PIX_TEST_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir).join("victory-pix-test-frames.wpix");
        let _ = std::fs::remove_file(&file);
        assert!(load_for_tests(), "PIX's capturer loaded");
        unsafe extern "system" fn proc(h: windows::Win32::Foundation::HWND, m: u32, w: windows::Win32::Foundation::WPARAM, l: windows::Win32::Foundation::LPARAM) -> windows::Win32::Foundation::LRESULT {
            unsafe { DefWindowProcW(h, m, w, l) }
        }
        unsafe {
            let class = WNDCLASSW { lpfnWndProc: Some(proc), lpszClassName: w!("victory pix test"), ..Default::default() };
            RegisterClassW(&class);
            let hwnd = CreateWindowExW(WINDOW_EX_STYLE(0), w!("victory pix test"), w!("victory pix test"), WS_OVERLAPPEDWINDOW, 0, 0, 256, 256, None, None, None, None).unwrap();
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            let dev = d.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let desc = DXGI_SWAP_CHAIN_DESC1 { Width: 256, Height: 256, Format: DXGI_FORMAT_R8G8B8A8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2, SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD, ..Default::default() };
            let swap: IDXGISwapChain3 = f.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None).unwrap().cast().unwrap();
            let rtvs: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            for frame in 1..=8u64 {
                let back: ID3D12Resource = swap.GetBuffer(swap.GetCurrentBackBufferIndex()).unwrap();
                let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
                dev.CreateRenderTargetView(&back, None, rtv);
                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                let barrier = |before, after| D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(&back), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: before, StateAfter: after }) },
                    ..Default::default()
                };
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                list.ClearRenderTargetView(rtv, &[frame as f32 / 8.0, 0.0, 0.0, 1.0], None);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                swap.Present(0, DXGI_PRESENT(0)).ok().unwrap();
                queue.Signal(&fence, frame).unwrap();
                while fence.GetCompletedValue() < frame {
                    std::thread::yield_now();
                }
                if frame == 3 {
                    assert_eq!(capture_next(&file, 2), Some(windows::Win32::Foundation::S_OK), "CaptureNextFrame");
                    println!("pix capture: attached to PIX: {:?}", attached());
                }
            }
        }
        let t = std::time::Instant::now();
        while !file.metadata().is_ok_and(|m| m.len() > 0) && t.elapsed().as_secs() < 120 {
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        println!("pix capture: {} ({len} bytes)", file.display());
        assert!(len > 0, "the capture file was written");
    }

    fn capture_an_indirect_dispatch(name: &str, opened: bool) {
        use windows::core::{s, Interface};
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob, D3D_FEATURE_LEVEL_11_0};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::{Common::DXGI_FORMAT_UNKNOWN, *};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        let file = std::env::var_os("VICTORY_PIX_TEST_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir).join(name);
        let _ = std::fs::remove_file(&file);
        assert!(load_for_tests(), "PIX's capturer loaded");
        let compile = |src: &str| -> Vec<u8> {
            let mut code: Option<ID3DBlob> = None;
            unsafe { D3DCompile(src.as_ptr() as *const _, src.len(), s!("t"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None) }.unwrap();
            let c = code.unwrap();
            unsafe { std::slice::from_raw_parts(c.GetBufferPointer() as *const u8, c.GetBufferSize()) }.to_vec()
        };
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            let dev = d.unwrap();
            let buffer = |name: &str| -> ID3D12Resource {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_UNKNOWN, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut r).unwrap();
                let r = r.unwrap();
                r.SetName(PCWSTR(wide(name).as_ptr())).unwrap();
                r
            };
            let (mut args, out) = (buffer("victory test: the dispatch record"), buffer("victory test: the indirect dispatch's output"));
            if opened {
                use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
                let pc = VirtualAlloc(None, 1 << 16, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                assert!(!pc.is_null());
                let dev3: ID3D12Device3 = dev.cast().unwrap();
                let heap: ID3D12Heap = dev3.OpenExistingHeapFromAddress(pc).unwrap();
                println!("pix capture: the opened heap's flags {:#x}", heap.GetDesc().Flags.0);
                // As mem places the game's buffers in its opened heaps (homes.rs): cross-adapter.
                let desc = D3D12_RESOURCE_DESC { Flags: args.GetDesc().Flags | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, ..args.GetDesc() };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut r).unwrap();
                args = r.unwrap();
                args.SetName(PCWSTR(wide("victory test: the dispatch record, in PC memory").as_ptr())).unwrap();
            }
            let params = [0u32, 1].map(|i| D3D12_ROOT_PARAMETER { ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV, Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: i, RegisterSpace: 0 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL });
            let rd = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
            let pso = |src: &str| -> ID3D12PipelineState {
                let cs = compile(src);
                let d = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const _, BytecodeLength: cs.len() }, ..Default::default() };
                let p = dev.CreateComputePipelineState(&d).unwrap();
                drop(std::mem::ManuallyDrop::into_inner(d.pRootSignature));
                p
            };
            let writer = pso("RWByteAddressBuffer a : register(u0); [numthreads(1,1,1)] void main() { a.Store3(0, uint3(3, 1, 1)); }");
            let reader = pso("RWByteAddressBuffer o : register(u1); [numthreads(1,1,1)] void main(uint3 g : SV_GroupID) { o.Store(g.x * 4, 7 + g.x); }");
            let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let sd = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
            let mut sig: Option<ID3D12CommandSignature> = None;
            dev.CreateCommandSignature(&sd, None, &mut sig).unwrap();
            let sig = sig.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

            assert_eq!(begin(&file), Some(windows::Win32::Foundation::S_OK), "BeginProgrammaticGpuCapture");
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, args.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            list.SetPipelineState(&writer);
            list.Dispatch(1, 1, 1);
            let to_args = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(&args), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS, StateAfter: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT }) },
                ..Default::default()
            };
            list.ResourceBarrier(&[to_args]);
            list.SetPipelineState(&reader);
            list.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            let ev = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            assert_eq!(WaitForSingleObject(ev, 30_000), WAIT_OBJECT_0);
            let _ = CloseHandle(ev);
            assert_eq!(end(), Some(windows::Win32::Foundation::S_OK), "EndProgrammaticGpuCapture");
        }
        // The capturer writes the file after the end call.
        let t = std::time::Instant::now();
        while !file.metadata().is_ok_and(|m| m.len() > 0) && t.elapsed().as_secs() < 120 {
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        println!("pix capture: {} ({len} bytes)", file.display());
        assert!(len > 0, "the capture file was written");
    }
}
