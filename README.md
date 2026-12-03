# Native-Runtime-AMD

A fork of [D33T0X/Native-Runtime](https://github.com/D33T0X/Native-Runtime) (frozen upstream on 2026-11-29) that is
still in development. Native-Runtime is a Rust runtime for Windows 11 and Windows 10 (x64). It hosts a console
title's own x86-64 program and answers its console interfaces (graphics, memory, input, storage, audio) with PC code
on Direct3D 12. This fork targets AMD GPUs on Windows 11. The public line this work descends from is
[Marvisak/VIctory](https://github.com/Marvisak/VIctory) and its forks.

**It holds no game files.** You need your own copy of the title, from your own console, on your own disk. This
project is not affiliated with or endorsed by the title's developer or publisher.

> **IMPORTANT — Fresh installation mandatory (incompatible with previous Victory projects):**
> Shaders, `shader.pack` files, `mods\shaders` overrides, and pipeline caches (`library-*.bin`, `warm-bound.tsv`,
> `driver-faults.txt`) from any previous or other Victory / Native-Runtime project are **not compatible** with
> `Native-Runtime-AMD`. A fresh installation via `.\scripts\setup.ps1` into its own isolated workspace is **mandatory
> before first run**. To prevent cross-pollination automatically, this fork uses dedicated executable names
> (`victory-native-amd.exe` for an exclusive AMD `DxcCache` and Adrenalin profile), fork-stamped shader caches
> (`runtime=native-runtime-amd` + `VXAMDPK` pack footer), shader-cache-scoped pipeline folders, and local
> `.victory-paths.json` isolation that ignores legacy global `VICTORY_*` environment variables.

## Quick Start

For the complete step-by-step guide and troubleshooting checklist, see **[SETUP.md](SETUP.md)**.

```powershell
# 1. One-time fresh setup (creates an exclusive workspace in .victory-work\, saves paths to
#    .victory-paths.json, generates the 5 VICTORY_SITES patch/site files, builds a fresh
#    shader cache, and compiles victory-native-amd.exe):
.\scripts\setup.ps1 -GameDir "D:\path\to\your\game-dump"

# 2. Place your own copy of stream.bcpack.bin under .victory-work\sites\ (not included in git),
#    then check anytime whether any setup step is missing or stale:
.\scripts\setup.ps1 -CheckOnly

# 3. Launch:
.\scripts\run.ps1 -Profile release

# 4. Optional after your first run: prebuild recorded pipelines to cut stutter:
.\scripts\prebuild.ps1 -Profile release
```

Long-running preparation steps display lightweight progress popups (`Please wait — preparing shaders`, `Please wait — building pipelines`, etc.) that close automatically. Pass `-NoPopups` (or set `$env:VICTORY_NO_POPUPS="1"`) for headless or automated runs.

In game, **F9** shows and hides a performance HUD over the window's top-left corner: native frame rate, frame time and
1 % low, GPU and CPU load (system and game), VRAM against Windows' budget for the game, and RAM against the PC's.
`VICTORY_HUD_KEY` picks another key (`F1`..`F24` or a virtual-key number), `VICTORY_HUD=1` starts with it shown,
`VICTORY_HUD=0` turns it off, and `VICTORY_HUD_SIZE` sets its text height in pixels.

## Status

The title is not yet playable.

- The title starts, runs its menus, and loads into the open world. Sound plays (XMA2 is decoded in software).
- Runs are made with ray tracing off (`VICTORY_RT_OFF=1`). Without it, interiors get no bounce light: rooms are
  near black, and faces in interior cutscenes draw black or red.
- Ray tracing on does not give a usable picture yet. Plain mode builds the acceleration structures without a device
  loss, but the picture is wrong. Native mode stops the card at the first world frames.
- Cutscene faces animate. One character still draws without a head, and hands and arms show a speckled sheen.

## Performance

Development PC:

| | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D |
| GPU | AMD Radeon RX 9070 XT, 16 GB |
| RAM | 32 GB |
| Driver | AMD Software: Agility SDK Retail Edition `26.20.12.04` (`32.0.32012.4004`) |
| OS | Windows 11 Home (build 26300), DirectX 12 Agility SDK `1.621.0` |

Open-world frame rate with the [recommended settings](#launching): release build, 2560x1440 output, ray tracing off,
150-second runs with a warm pipeline cache. The first column is the current build; the other three were measured
before the descriptor-path rework.

| Open world | Current build, standing still (5 runs) | Earlier build, standing still (5 runs) | Earlier build, reduced render size (1 run) | Earlier build, moving through the world (1 run) |
|---|---|---|---|---|
| Average frame rate | 27.5–28.0 fps | 25.4–27.7 fps | 27.5 fps | 23.9 fps |
| Median frame rate | 30 fps | 30 fps | 30 fps | 30 fps |
| 1% low | 10.0–14.9 fps | 10.0–14.9 fps | 14.9 fps | 10.0 fps |
| 0.1% low | 6.0–7.5 fps | 7.5–10.0 fps | 9.9 fps | 7.5 fps |
| Share of time in on-time (33 ms) frames | 85–88% | 71–85% | 84% | 61% |

- Three further runs of the current build, 180 seconds each with the listener, overlay and stills off, measured
  27.8–28.5 fps on average, a 1% low of 14.9–15.0 fps and 87–91% of world time in on-time frames. Their world
  frames: median 33.3 ms, 99th percentile 66.8–67.2 ms, 99.9th percentile 133–200 ms.
- The title paces itself at 30 fps, so 30 is the ceiling. The average falls below it because of late frames, which
  cluster in the first minute or so after the world loads and while new parts of the world stream in.
- Run-to-run spread is large. A frame is either on time (33 ms) or late by whole intervals (67 ms, 100 ms), so the
  1% low sits at about 15 fps when fewer than 1% of world frames take 100 ms or more, and at 10 fps otherwise. On
  both builds, four of the five standing-still runs measured 14.6–14.9 fps and one measured 10.0 fps.
- The reduced-render run sets `VICTORY_OUTPUT_RENDER=game`: the world is rendered at 1706x960 and the title's own
  upscaler fills the 2560x1440 output, where the default keeps the world render at 2560x1440. It is one run, and its
  figures are inside the range of the full-size runs.
- Menus run at 30 fps. First present comes about 2 seconds after launch.
- With the recommended settings the card stays under Windows' VRAM budget for the whole run. Without the shared
  target heap and the card-heap moves, the same runs average 25.6–26.8 fps with a 1% low of 10.0 fps, and the card is
  over the budget for about half of each run.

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
| `crates/app` | the runner (`victory-native-amd`), the clean-room site generator (`victory-setup-amd`), and the standalone pipeline prebuild tool (`victory-prebuild-amd`) |
| `scripts/` | PowerShell helpers for `VICTORY_SITES` generation, Agility SDK staging, shader cache builds, pipeline prebuilds, and runs |
| `tools/pix` | PIX capture inspection and comparison tooling |

## Building

Prerequisites:

- Windows 11 x64, or Windows 10 x64 with the DirectX 12 Agility SDK (below).
- DirectX 12 Ultimate GPU with Shader Model 6.6+, Enhanced Barriers, Resource Binding Tier 3, Mesh Shaders Tier 1, and Wave Ops (AMD RDNA 2+ primary target — **AMD Software: Agility SDK Retail Edition `26.20.12.04`** or newer Adrenalin driver with Agility SDK `1.621` support recommended for native depth/stencil UAVs; NVIDIA Turing/RTX 20+ or GTX 16+ with `VICTORY_RT_OFF=1` supported automatically — Pascal/GTX 10 lacks Mesh Shaders Tier 1).
- Rust stable `x86_64-pc-windows-msvc`, 1.95 or newer.
- Visual Studio C++ Build Tools (the MSVC linker).
- The Windows SDK, for `dxcompiler.dll` and `dxil.dll` (found automatically; override with `VICTORY_DXC` /
  `VICTORY_DXIL`).
- At least 24 GB of free virtual commit (RAM plus page file) before a live run.

```powershell
cargo build --profile release -p app    # performance runs
cargo build --profile diag -p app       # release with debug symbols, debug assertions, and overflow checks
```

Both write `victory-native-amd.exe`, `victory-setup-amd.exe`, and `victory-prebuild-amd.exe` under `target\<profile>\`.

### DirectX 12 Agility SDK & GPU Drivers (required on Windows 10, optional on Windows 11)

Windows 10's inbox Direct3D 12 lacks enhanced barriers. On Windows 11, opting into **DirectX 12 Agility SDK `1.621.0`**
paired with **AMD Software: Agility SDK Retail Edition `26.20.12.04`** (driver `32.0.32012.4004`, or newer Adrenalin
releases supporting Agility SDK `1.621`) unlocks **Native Depth/Stencil UAVs** (`D3D12_FEATURE_UAV_OF_DEPTH_STENCIL`,
opt-in via `VICTORY_NATIVE_DEPTH_UAV=1`) — avoiding colour-twin allocations and `depth <-> twin` copies on single-sampled
2D `D16`, `D32`, and separate-plane `D32S8` textures while falling back automatically to colour twins for `D24S8`, MSAA,
interleaved `D32S8`, or older drivers/runtimes.

Set `VICTORY_AGILITY_SDK` at build time to the package's minor version (`1.621.0` -> `621`, or `1.620.2` -> `620`) and
stage the matching `D3D12Core.dll` beside the executable:

```powershell
.\scripts\setup-agility.ps1 -Download -AgilityVersion 1.621.0 -Profile release -IncludeTests
$env:VICTORY_AGILITY_SDK = "621"
cargo build --profile release -p app

# Verify the active driver and Agility SDK expose native depth/stencil UAVs (uav_of_depth_stencil=1):
.\target\release\victory-setup-amd.exe --gpu-info
```

When `VICTORY_AGILITY_SDK` is unset, the system Direct3D 12 is used unchanged. After installing or switching GPU
drivers, re-run `.\scripts\prebuild.ps1 -Profile release` to re-warm AMD's `DxcCache` and driver-version-stamped
pipeline libraries (the offline `xlate` DXIL shader cache does not need to be rebuilt for a driver or Agility SDK update
alone).

### Tests

```powershell
cargo test --profile diag -p <crate>
```

Tests in `host`, `gfx`, and `xlate` run without title files. Tests in `mem`, `shader`, and `stream` that load
title-derived tables need external `VICTORY_SITES` files.

### Generating `VICTORY_SITES`

The 5 external patch and site files are generated locally from your own copy of the title under `VICTORY_GAME`
(no external branches or third-party tools required):

```powershell
.\scripts\setup-sites.ps1
```

`victory-setup-amd` inspects your title executable and `shaders.rpf` to write `shader.pack.txt`, `gfx.patches.txt`,
`mem.patches.txt`, `gfx.sites.txt`, and `mem.sites.txt` under `VICTORY_SITES`.

`stream.bcpack.bin` is **not** generated and is **not** included in this repository — you will need your own copy of
`stream.bcpack.bin` placed under `VICTORY_SITES` before launching.

### Offline shader cache

The runner uses an offline shader cache built from your own copy's `shaders.rpf`. Both `setup.ps1` and `build-cache.ps1`
automatically probe the active Direct3D 12 GPU (via `victory-setup-amd --gpu-info`) and select the right wave width and
shader mode (`-MaxWave 64 -Rdna:$true` on AMD RDNA, `-MaxWave 32 -Rdna:$false` on NVIDIA/Intel):

```powershell
# Auto-detects active GPU (AMD RDNA -> wave64 + RDNA mode; NVIDIA/Intel -> wave32 portable SM 6.6):
.\scripts\build-cache.ps1 -RtFastMiss

# Explicit override for non-AMD GPUs:
.\scripts\build-cache.ps1 -MaxWave 32 -Rdna:$false -RtFastMiss
```

Both preflight (`--check`) and runtime startup validate the shader cache's `max_wave` and `rdna` flags against the live
GPU and hard-reject mismatched caches. A cache also matches one translator build — rebuild it after any change to
`crates/xlate`.

### Pipeline prebuild

Live runs record `<run>.pipelines.tsv` under `VICTORY_LOGS`. Prebuilding the recorded lists warms the pipelines
before the next boot:

```powershell
.\scripts\prebuild.ps1 -ListsDir "$env:VICTORY_LOGS" -Profile release
```

On AMD GPUs the script prebuilds through `victory-native-amd --prebuild`, not `victory-prebuild-amd`: the driver's shader
cache is keyed by executable name, so using `victory-native-amd.exe` keeps AMD's `DxcCache` and Adrenalin profiles
strictly isolated from upstream `victory-native.exe`. Updating or switching GPU drivers (for example, moving to AMD
Agility SDK Retail Edition `26.20.12.04`) invalidates AMD's `DxcCache` and driver-version-stamped pipeline libraries, so
re-run `prebuild.ps1` after any driver change. Shaders that crash or hang the driver's compiler are recorded in
`<VICTORY_CACHE>\pipelines\<scope>\driver-faults.txt` (scoped per shader cache) and skipped from then on.

## Running

Set your own paths before building caches or launching:

| Variable | Required | What it names |
|---|---|---|
| `VICTORY_GAME` | Yes | Folder holding your own console dump (the executable, its DLLs, and packs) |
| `VICTORY_EXE` | Optional | Path to the title executable (defaults to `<VICTORY_GAME>\game_scarlett_master.exe`) |
| `VICTORY_SITES` | Yes | Folder holding game-derived patch sites and tables (never in git; see below) |
| `VICTORY_CACHE` | Yes | Disk cache folder (extracted shader store, pipeline metadata) |
| `VICTORY_ENGINE_CACHE` | Yes | Engine shader cache folder built by `build-cache.ps1` |
| `VICTORY_LOGS` | Yes | Output folder for `<run>.log`, `<run>.frames.tsv`, `<run>.pipelines.tsv`, and stills |
| `VICTORY_STORAGE` | Yes | Folder for the title's persistent local storage and saves |
| `VICTORY_MODS` | Optional | Folder for shader overrides (`mods\shaders\<key>.dxil` / `.hlsl`) |

### External `VICTORY_SITES` files

Game-derived data is never checked into git. Run `.\scripts\setup-sites.ps1` (above) to generate the 5 site/patch files
under `VICTORY_SITES` from your own title dump, and place your own copy of `stream.bcpack.bin` in the same folder:

| File | Role |
|---|---|
| `gfx.patches.txt`, `mem.patches.txt` | Hash-checked runtime patch sites (generated by `victory-setup-amd`) |
| `shader.pack.txt` | Archive/store magic and layout keys used by `shader-tool` and `xlate` (generated by `victory-setup-amd`) |
| `gfx.sites.txt` | Graphics runtime site addresses (generated by `victory-setup-amd`) |
| `mem.sites.txt` | Memory budget/layout site addresses (generated by `victory-setup-amd`) |
| `stream.bcpack.bin` | BCPack texture decoding tables (not included or generated — users need their own copy under `VICTORY_SITES`) |
| `stream.watchdog.txt` | Optional streaming watchdog layout keys |
| `host.probe.txt`, `host.accept.txt`, `load.watch.expr.txt` | Optional diagnostic listener/watch tables (`diag` runs) |

### Launching

```powershell
.\scripts\run.ps1 -Name first_test -Profile release -Output 1440
```

The script checks paths, free commit, the exclusive `native-runtime-amd` shader cache, and Agility DLLs, then launches
`victory-native-amd.exe` with the recommended settings below, all set by default (including `VICTORY_SHADER_OVERRIDES=0`
so stray legacy overrides cannot inject incompatible DXIL; pass `-AllowShaderOverrides` to opt in). Set them by hand when
invoking `victory-native-amd.exe` directly.

| Switch | Purpose |
|---|---|
| `VICTORY_SHADERS=engine` | Required. Use the offline engine shader cache |
| `VICTORY_RUN=<name>` | Write `<name>.log`, `<name>.frames.tsv`, a scorecard, and `<name>.pipelines.tsv` |
| `VICTORY_RT_OFF=1` | Ray tracing off |
| `VICTORY_OUTPUT=1440` | Fit the title's 3840x2160 output to 2560x1440 (`0` keeps 4K and needs more VRAM) |
| `VICTORY_MEM_POOL_IN_PC=1` | Keep the write-only streaming pool in PC memory; it does not fit in 16 GB of VRAM |
| `VICTORY_AREA_SHARED=1` | Place transient render targets in one shared card heap (about 2 GB of VRAM saved) |
| `VICTORY_OWNERSHIP_O3=b,c` | Move buffers that only the GPU uses onto card heaps (about 720 MB out of PC memory). Needs `VICTORY_AREA_SHARED=1` |
| `VICTORY_OWNERSHIP_TRIM_CARD_RESULTS=1` | Keep GPU-written pages the CPU never touches out of the working set (about 1.6 GB of RAM) |
| `VICTORY_STREAM_CONVERTER=0` | Convert streamed textures on the calling thread |
| `VICTORY_SOUND=1` | Software XMA2 audio decoding |
| `VICTORY_DRIVER_FAULTS=<path>` | AMD: skip the shaders listed in `driver-faults.txt` |
| `VICTORY_MISSING_PROGRAMS=skip` | Skip draws and dispatches whose program is missing instead of stopping |
| `VICTORY_NATIVE_DEPTH_UAV=1` | Optional (off by default). Use native D3D12 depth/stencil UAVs instead of colour twins on eligible `D16`/`D32`/`D32S8` targets; requires Agility SDK `1.621.0` + a supporting driver (e.g. AMD `26.20.12.04`), falling back cleanly to colour twins otherwise |

`VICTORY_OWNERSHIP_O3=b,c` is off in the runtime unless set; `run.ps1` enables it on GPUs with 14 GB+ dedicated VRAM
and automatically defaults it to `0` on `< 14 GB` GPUs (such as 8–12 GB NVIDIA/AMD cards) for VRAM headroom (override
with `-OwnershipO3 "b,c"` or `-OwnershipO3 0`). If the CPU touches a moved buffer, the runtime copies it back to PC memory for the rest of the run and logs a line starting
`mem o3: DEMOTED`. The log's closing `mem o3 summary` line gives the count, which has been 0 in every release run so
far.

## Licence

GNU General Public License, version 3 or later: see [LICENSE](LICENSE). `crates/xlate` is derived from the shader
translator of the VIctory line (GPL-3.0-or-later). The XMA2 decoder in `crates/sys/src/audio` follows FFmpeg's WMA
Pro decoder (LGPL-2.1-or-later, used under GPL-3.0-or-later). The rest was written for this repository.
