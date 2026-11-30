# Native-Runtime-AMD

A fork of [D33T0X/Native-Runtime](https://github.com/D33T0X/Native-Runtime) that is still in development. Upstream
was frozen on 2026-11-29. Native-Runtime is a Rust runtime for Windows 11 and Windows 10 (x64). It hosts a console
title's own x86-64 program and answers its console interfaces (graphics, memory, input, storage, audio) with PC code
on Direct3D 12. This fork targets AMD GPUs on Windows 11 (with Windows 10 compatibility via the DirectX 12 Agility SDK).

**It holds no game files.** You need your own copy of the title, from your own console, on your own disk. This
project is not affiliated with or endorsed by the title's developer or publisher.

## Status

The title is not yet playable. Primary work focuses on rendering and ray-tracing correctness alongside ongoing memory,
streaming, and frame-time improvements.

Measured on the fork's development PC:

| | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D |
| GPU | AMD Radeon RX 9070 XT, 16 GB (ReBAR / GPU upload heaps enabled) |
| RAM | 32 GB |
| OS | Windows 11 Home (build 26300), with DirectX 12 Agility SDK opt-in (`1.620.x`) |

On this PC:

- The title starts, runs its menus, and loads into the open world.
- Runs are made with ray tracing off (`VICTORY_RT_OFF=1`). Without it, interiors get no bounce light: rooms are
  near black, and faces in interior cutscenes draw black or red.
- Ray tracing in its plain mode builds the acceleration structures without a device loss (a 300-second run). The
  picture in that mode is wrong because the title's shaders read data that this mode does not write. Native mode
  stops the card at the first world frames.
- The 16-bit integer descriptor-table view bug that left cutscene facial animation weights zero has been fixed in
  `xlate` (requires rebuilding the engine shader cache). One character still draws without a head, and hands and arms
  show a speckled sheen.
- Sound plays (XMA2 is decoded in software).

### Performance (Windows 11, release build, 3840x2160, `VICTORY_RT_OFF=1`)

Measured on the development PC above using the release profile (`run-nodiag.bat`, `VICTORY_SHADERS=engine`, AMD
pipeline library bypassed in favour of the driver-managed shader cache and parallel pipeline creation):

| Mode | Time to first present | Menus | Open world (typical) | Median GPU time (world) | Peak VRAM / DXGI shared |
|---|---|---|---|---|---|
| PC pool (`VICTORY_MEM_POOL_IN_PC=1`) | ~2 s | 30 fps (`33.3 ms` median, `< 1 ms` GPU) | ~8–16 fps (`33–100 ms` median; streaming spikes into several hundred ms) | ~90–150 ms | ~11.0–13.8 GB / ~6.9–7.1 GB |
| GPU upload heaps (ReBAR VRAM, default on Win11) | ~21–36 s (includes ~4–9 s one-time fenced-heap driver wait) | 30 fps (`33.3 ms` median, `< 1 ms` GPU) | ~7–15 fps (`67–100 ms` median) | ~62–66 ms in lighter world scenes; spikes when over VRAM budget | ~14.6–15.5 GB / ~4.6–5.0 GB |

Key takeaways from current profiling:

- **Startup:** Deferring the streaming window's large zero-tile sweep past first present and bypassing AMD's pipeline
  library lock cut PC-pool startup to ~2 s.
- **Memory trade-off:** Placing the write-only pool in ReBAR VRAM (`D3D12_HEAP_TYPE_GPU_UPLOAD`) cuts DXGI shared
  memory by ~2 GB and roughly halves GPU time in lighter world intervals, but pushes local VRAM usage to ~14.6–15.5 GB—past
  Windows' ~13.7–14.3 GB budget—causing over-budget paging stalls in heavier scenes. Keeping the pool in PC memory avoids
  VRAM oversubscription while transferring more traffic over PCIe/GART.

Upstream's last measurement was on an NVIDIA PC (Ryzen 9 5950X, RTX 3080 10 GB) at 2560x1440. On that PC the menus
ran at 30 frames a second and the open world drew at about 0.6 to 1.6 seconds a frame. The public line this work
descends from is [Marvisak/VIctory](https://github.com/Marvisak/VIctory) and its forks.

## Layout

| Path | Role |
|---|---|
| `crates/host` | loads the title's program, binds its imports, logging, run reports, Agility SDK opt-in symbols |
| `crates/sys` | console system services (runtime, async tasks, users, saves, store, input, audio with the XMA2 decoder, speech, net) |
| `crates/mem` | the title's memory: homes, card memory budget, residency, rings |
| `crates/gfx` | the console's Direct3D 12 objects on PC Direct3D 12: lists, queues, views, pipelines, present |
| `crates/stream` | streaming: DirectStorage, file reads, texture decoding, Bink video, the streaming window |
| `crates/shader` | shader store reading, the lifter to HLSL, the shader cache, DXC loading |
| `crates/xlate` | the shader conversion engine (console shader containers to DXIL, edition 2024), the `xlate` tool |
| `crates/rt` | ray-tracing structures on the PC's hardware, including the title's packed geometry forms |
| `crates/app` | the runner (`victory-native`) and the standalone pipeline prebuild tool (`victory-prebuild`) |
| `scripts/` | clean-room PowerShell helpers for Agility SDK staging, shader cache builds, pipeline prebuilds, and runs |
| `tools/pix` | PIX capture inspection and comparison tooling |

## Building

### Prerequisites

- **OS:** Windows 11 x64 or Windows 10 x64 (Windows 10 requires the DirectX 12 Agility SDK below for enhanced barriers).
- **Rust:** Stable `x86_64-pc-windows-msvc` toolchain, **Rust 1.95+** (tested with 1.100; `crates/xlate` uses edition 2024 and `crates/gfx` uses `if let` match guards).
- **C++ Linker:** Visual Studio C++ Build Tools (MSVC linker for `/BASE:` and `/EXPORT:` args; no LLVM/clang required).
- **Windows SDK:** Provides `dxcompiler.dll` and `dxil.dll` for shader compilation/validation (auto-discovered from `%ProgramFiles(x86)%\Windows Kits\10\bin\*\x64` or `%ProgramFiles%\Microsoft PIX\*\AgilitySDK`, or override via `VICTORY_DXC` / `VICTORY_DXIL`).
- **System commit:** At least **24 GB free virtual commit** (RAM + page file) is recommended before launching live runs.
- **Dependencies:** Third-party crates are intentionally minimal (`windows`, plus `windows-sys` in `sys`).

```powershell
cargo build --profile diag -p app
```

This writes `target\diag\victory-native.exe` and `target\diag\victory-prebuild.exe`. The `diag` profile is release
with debug symbols, debug assertions, and overflow checks. Use `--profile release` for clean performance runs.

### DirectX 12 Agility SDK (optional on Windows 11, required on Windows 10)

Windows 11 ships with enhanced barriers and GPU upload heaps (`D3D12_HEAP_TYPE_GPU_UPLOAD`) out of the box, while
Windows 10's inbox Direct3D 12 lacks enhanced barriers (no `ID3D12Device10`). To pin a specific Agility SDK runtime on
Windows 11—or to run on Windows 10—set `VICTORY_AGILITY_SDK` to the `D3D12SDKVersion` of your Agility SDK package
(the package's minor version, e.g. `1.620.2` -> `620`):

```powershell
# Download Microsoft.Direct3D.D3D12 (and Microsoft.Direct3D.WARP for tests) into .local-deps\
# and stage D3D12\D3D12Core.dll, d3d12SDKLayers.dll, and d3d10warp.dll beside target\diag\
# (pass -Crate <name> to also build and stage next to that crate's Cargo test executables):
.\scripts\setup-agility.ps1 -Download -Profile diag -IncludeTests

$env:VICTORY_AGILITY_SDK = "620"
cargo build --profile diag -p app
```

Or stage DLLs manually from the `Microsoft.Direct3D.D3D12` NuGet package (`build\native\bin\x64`): copy
`D3D12Core.dll` (and `d3d12SDKLayers.dll` for the debug layer) into `target\<profile>\D3D12\`. Test executables
that create a device need the same `D3D12\` folder beside each test executable (under `target\<profile>\deps\` or
Cargo's `target\<profile>\build\<crate>\<hash>\out\`), and WARP tests also need `d3d10warp.dll` (from the
`Microsoft.Direct3D.WARP` NuGet package) directly beside the test executable, not inside `D3D12\`.

When `VICTORY_AGILITY_SDK` is set, `crates/host` defines `D3D12SDKVersion` and `D3D12SDKPath` (`.\D3D12\`) and every
binary / device-creating test crate exports them. When it is unset, nothing is exported and the system Direct3D 12 is
used unchanged.

### Tests

```powershell
cargo test --profile diag -p <crate>
```

Unit and WARP tests in `host`, `gfx`, and `xlate` run without external title files (install Windows Graphics Tools or
stage `d3d12SDKLayers.dll` if a test enables the D3D12 debug layer). Tests in `mem`, `shader`, and `stream` that load
title-derived tables require external `VICTORY_SITES` files.

### Offline Shader Cache

The runner (`VICTORY_SHADERS=engine`) uses an offline cache built from your own copy's `shaders.rpf`. Both `xlate build`
(for mesh-pixel pair fitting) and `--prebuild` (for raw console containers) also read extracted shader store metadata
from `VICTORY_CACHE\shader\`.

Use the clean-room helper script to run all four steps (`shader-tool extract`, `shader-tool containers`, `xlate build`,
and `xlate pack`):

```powershell
# AMD RDNA GPUs (64-lane waves + RDNA float mode; add -RtFastMiss when running with VICTORY_RT_OFF=1):
.\scripts\build-cache.ps1 -MaxWave 64 -Rdna

# Non-AMD / 32-lane GPUs:
.\scripts\build-cache.ps1 -MaxWave 32 -Rdna:$false
```

Or run the commands manually:

```powershell
cargo build --profile release -p shader --bin shader-tool -p xlate --bin xlate
.\target\release\shader-tool.exe extract
.\target\release\shader-tool.exe containers "$env:VICTORY_CACHE\shader\containers-report.md"
.\target\release\xlate.exe build "$env:VICTORY_GAME\shaders.rpf" --out "$env:VICTORY_ENGINE_CACHE\shader" --threads 12 --max-wave 64 --rdna
.\target\release\xlate.exe pack "$env:VICTORY_ENGINE_CACHE\shader"
```

Notes:
- `xlate build` enables renderer port 5 raw CBVs (`port_cbv=1`, `raw_views=2097152`) and slot remapping by default so
  caches run without extra alignment patches (pass `--no-port-cbv` or `VICTORY_PORT_CBV=0` to opt out).
- `--rt-fast-miss` is recorded directly in the cache's `index.tsv` marker (`rt_fast_miss=1`), so runtime on-demand
  translation adopts it automatically when ray tracing is off (`VICTORY_RT_OFF=1`).
- A cache matches one translator build (`xlate` version and source hash). Rebuild it after any change to `crates/xlate`.

### Pipeline Prebuild

Live runs record `<run>.pipelines.tsv` under `VICTORY_LOGS`. Prebuilding recorded lists warms pipelines ahead of boot:

```powershell
.\scripts\prebuild.ps1 -ListsDir "$env:VICTORY_LOGS" -Profile release
```

Important notes for AMD GPUs:
- **Use `victory-native --prebuild` (not `victory-prebuild`):** On AMD GPUs (`0x1002`) with driver-managed shader
  caching, `pipelib` bypasses `ID3D12PipelineLibrary1` and creates pipelines in parallel into AMD's driver cache, which
  is keyed by executable basename. Running `victory-prebuild.exe` warms the wrong cache entry for `victory-native.exe`.
- **Driver-compiler fault isolation:** `scripts\prebuild.ps1` runs parallel prebuild first, and if a driver compiler
  crash or hang occurs, falls back to single-threaded isolation (`VICTORY_PREBUILD_THREADS=1`), records offending stage
  hashes in `<VICTORY_CACHE>\driver-faults.txt`, and resumes automatically. Pass the same file at runtime via
  `VICTORY_DRIVER_FAULTS`.
- **Warm-list invalidation:** `pipelib` stamps `<VICTORY_CACHE>\pipelines\warm-marker.txt` with the active shader cache
  marker and automatically clears stale `warm-bound.tsv` entries whenever you switch or rebuild the shader cache.

## Running

The fallback paths in `crates/host/src/paths.rs` are upstream defaults. Set your own paths before building caches or
launching:

| Variable | Required | What it names |
|---|---|---|
| `VICTORY_GAME` | Yes | Folder holding your own console dump (the executable, its DLLs, and packs) |
| `VICTORY_EXE` | Optional | Explicit path to the title executable (defaults to `<VICTORY_GAME>\game_scarlett_master.exe`) |
| `VICTORY_SITES` | Yes | External folder holding game-derived patch sites and tables (never in git; see below) |
| `VICTORY_CACHE` | Yes | Disk cache folder (extracted store/containers under `shader\`, pipeline metadata under `pipelines\`) |
| `VICTORY_ENGINE_CACHE` | Yes | Engine shader cache folder built by `xlate` (parent of its `shader\` folder) |
| `VICTORY_LOGS` | Yes | Output folder for `<run>.log`, `<run>.frames.tsv`, `<run>.pipelines.tsv`, and stills |
| `VICTORY_STORAGE` | Yes | Folder for the title's persistent local storage and saves |
| `VICTORY_MODS` | Optional | Folder for shader overrides (`mods\shaders\<key>.dxil` / `.hlsl`) |
| `VICTORY_DXC` / `VICTORY_DXIL` | Optional | Override folder for `dxcompiler.dll`+`dxil.dll`, or explicit path to `dxil.dll` |
| `VICTORY_AGILITY_SDK` | Win10 / Opt-in | Agility SDK minor version (e.g. `620`) set at build time |

### External `VICTORY_SITES` Files

Game-derived data is never checked into git. Place your own title-matched site files under `VICTORY_SITES`:

| File | Role |
|---|---|
| `*.patches.txt` | Hash-checked runtime patch sites (`host::bind` logs a warning if none are found) |
| `shader.pack.txt` | Archive/store magic and layout keys used by `shader-tool` and `xlate` |
| `gfx.sites.txt` | Graphics runtime site offsets/constants |
| `mem.sites.txt` | Memory budget/layout site constants |
| `stream.bcpack.bin` | Streaming compression dictionary tables |
| `stream.watchdog.txt` | Optional streaming watchdog layout keys |
| `host.probe.txt`, `host.accept.txt`, `load.watch.expr.txt` | Optional diagnostic listener/watch tables (`diag` runs) |

### Launching

Use the clean-room runner script (performs commit-memory, cache, and Agility DLL preflight checks):

```powershell
.\scripts\run.ps1 -Name first_test -Profile release -Output 1440
```

Key runtime switches (handled automatically by `scripts\run.ps1`, or set manually when invoking `victory-native.exe`):

| Switch | Recommended | Purpose |
|---|---|---|
| `VICTORY_SHADERS=engine` | Required | Use the offline `xlate` engine shader cache |
| `VICTORY_RUN=<name>` | Recommended | Enable `<name>.log`, `<name>.frames.tsv`, scorecards, and `<name>.pipelines.tsv` |
| `VICTORY_RT_OFF=1` | Recommended | Disable ray tracing until native RT faults are resolved |
| `VICTORY_MEM_POOL_IN_PC=1` | Recommended (16 GB GPUs) | Keep the write-only streaming pool in PC RAM to avoid local VRAM oversubscription |
| `VICTORY_AREA_SHARED=1` | Recommended | Share the render-target area heap (+1.3–2.6 GB VRAM headroom with no FPS cost) |
| `VICTORY_OUTPUT=1440` | Optional (`0` = 4K) | Scale output-sized targets to 2560x1440 instead of 3840x2160 |
| `VICTORY_SOUND=1` | Recommended | Enable software XMA2 audio decoding |
| `VICTORY_DRIVER_FAULTS=<path>` | Recommended (AMD) | Skip shaders recorded by `prebuild.ps1` as crashing/hanging the driver compiler |
| `VICTORY_MISSING_PROGRAMS=skip` | Recommended | Skip draws/dispatches for skipped/missing programs instead of stopping |

## Licence

GNU General Public License, version 3 or later: see [LICENSE](LICENSE). `crates/xlate` is derived from the shader
translator of the VIctory line (GPL-3.0-or-later). The XMA2 decoder in `crates/sys/src/audio` follows FFmpeg's WMA
Pro decoder (LGPL-2.1-or-later, used under GPL-3.0-or-later). The rest was written for this repository.
