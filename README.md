# Native-Runtime-AMD

A fork of [D33T0X/Native-Runtime](https://github.com/D33T0X/Native-Runtime) that is still in development. Upstream
was frozen on 2026-11-29. Native-Runtime is a Rust runtime for Windows 10 and Windows 11 (x64). It hosts a console
title's own x86-64 program and answers its console interfaces (graphics, memory, input, storage, audio) with PC code
on Direct3D 12. This fork works on AMD graphics cards and on Windows 10, which needs the DirectX 12 Agility SDK.

**It holds no game files.** You need your own copy of the title, from your own console, on your own disk. This
project is not affiliated with or endorsed by the title's developer or publisher.

## Status

The title is not yet playable. The current work is to make the picture correct (rendering and ray tracing). Frame
rate work comes after that.

Measured on the fork's development PC:

| | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D |
| GPU | AMD Radeon RX 9070 XT, 16 GB |
| RAM | 32 GB |
| OS | Windows 10 22H2 (build 19045), with the Agility SDK opt-in below |

On this PC:

- The title starts, runs its menus, and loads into the open world.
- Runs are made with ray tracing off (`VICTORY_RT_OFF=1`). Without it, interiors get no bounce light: rooms are
  near black, and faces in interior cutscenes draw black or red.
- Ray tracing in its plain mode builds the acceleration structures without a device loss (a 300-second run). The
  picture in that mode is wrong because the title's shaders read data that this mode does not write. Native mode
  stops the card at the first world frames.
- In cutscenes, faces do not move with speech (the animation weights stay zero). One character draws without a
  head. Hands and arms show a speckled sheen.
- Sound plays (XMA2 is decoded in software). It stops about 130 seconds into every run.
- Frame rate has not been optimized.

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
| `crates/app` | the runner (`victory-native`) and the pipeline prebuild tool (`victory-prebuild`) |
| `tools/pix` | PIX capture inspection and comparison tooling |

## Building

You need Windows x64, Rust stable with the MSVC toolchain (`stable-x86_64-pc-windows-msvc`, tested with
1.100), and the Visual Studio C++ build tools for the linker. The `windows` crate is the only third-party
dependency.

```powershell
cargo build --profile diag -p app
```

This writes `target\diag\victory-native.exe` and `target\diag\victory-prebuild.exe`. The `diag` profile is release
with debug symbols, debug assertions and overflow checks.

### Windows 10 (DirectX 12 Agility SDK)

The Direct3D 12 that ships with Windows 10 has no enhanced barriers (no `ID3D12Device10`), so on Windows 10 you must
build with the Agility SDK. Set `VICTORY_AGILITY_SDK` to the `D3D12SDKVersion` of your Agility SDK package. This
number is the package's minor version, so package `1.620.x` gives `620`:

```powershell
$env:VICTORY_AGILITY_SDK = "620"
cargo build --profile diag -p app
```

Then copy `D3D12Core.dll` from the package's `build\native\bin\x64` folder into a `D3D12\` folder beside the
executable, as `target\diag\D3D12\`. The package is the `Microsoft.Direct3D.D3D12` NuGet package. Copy
`d3d12SDKLayers.dll` as well if you want the debug layer. Test executables that create a device need the same
folder beside them. Tests that run on WARP also need `d3d10warp.dll` beside the test executable itself, not in
`D3D12\`.

When the variable is set, `crates/host` defines `D3D12SDKVersion` and `D3D12SDKPath` (`.\D3D12\`). The app
binaries and the test executables that create devices export these symbols. When it is not set, nothing is
exported and the system's Direct3D 12 is used.

### Tests

```powershell
cargo test --profile diag -p <crate>
```

### Shader cache

The runner uses an offline cache of converted shaders, made from the title's `shaders.rpf` with `xlate`:

```powershell
cargo build --profile diag -p xlate --bin xlate
.\target\diag\xlate.exe build <game folder>\shaders.rpf --out <engine cache>\shader --threads 8 --max-wave 32
```

A cache matches one translator build. Rebuild it after any change to `crates/xlate`.

## Running

The default paths in `crates/host/src/paths.rs` belong to upstream's PC. Set these variables instead:

| Variable | What it names |
|---|---|
| `VICTORY_GAME` | the folder of your own dump of the title (the exe, its DLLs and packs) |
| `VICTORY_SITES` | the site files: game-derived patch sites and tables, loaded at run time, never in this repository |
| `VICTORY_ENGINE_CACHE` | the shader cache folder made by `xlate` (the parent of its `shader\` folder) |
| `VICTORY_CACHE` | disk caches, including the pipeline library |
| `VICTORY_DXC` | a folder that holds `dxcompiler.dll` and `dxil.dll`, for example the Windows SDK's `bin\<version>\x64` |
| `VICTORY_LOGS`, `VICTORY_STORAGE` | run logs and the title's own saves and local storage |

Run with `VICTORY_SHADERS=engine` so that the runner uses the converted cache. Ray tracing is on unless you
set `VICTORY_RT_OFF=1`. Set it until the open faults above are fixed. The site files and the shader cache are made for one
exact build of the title, and they are derived from it, so they are not part of this repository.

## Licence

GNU General Public License, version 3 or later: see [LICENSE](LICENSE). `crates/xlate` is derived from the shader
translator of the VIctory line (GPL-3.0-or-later). The XMA2 decoder in `crates/sys/src/audio` follows FFmpeg's WMA
Pro decoder (LGPL-2.1-or-later, used under GPL-3.0-or-later). The rest was written for this repository.
