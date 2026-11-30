# Native-Runtime-AMD

An active fork of [D33T0X/Native-Runtime](https://github.com/D33T0X/Native-Runtime) (frozen on 2026-11-29): a Rust
runtime for Windows 10 and Windows 11 (x64) that hosts a console title's own x86-64 program and answers its console
interfaces (graphics, memory, input, storage, audio) with PC code on Direct3D 12.

**Status: active fork.** Upstream `D33T0X/Native-Runtime` was frozen on 2026-11-29; this fork continues development
with a focus on AMD GPUs, Windows 10 support via the DirectX 12 Agility SDK, and ongoing graphics, ray-tracing, and
audio fixes.

**It holds no game files.** You need your own copy of the title, from your own console, on your own disk. This
project is not affiliated with or endorsed by the title's developer or publisher.

## Upstream baseline (when frozen on 2026-11-29)

Measured by upstream on one PC (Ryzen 9 5950X, RTX 3080 10 GB, 64 GB RAM), at 2560x1440:

- Menus run at the title's own 30 frames a second.
- The open world draws, at about 0.6 to 1.6 seconds a frame.
- With Direct3D's debug layer on, the graphics card was lost about two minutes into the open world, in two runs.
- An outdoor scene drew correctly; an indoor scene did not (the title's ray-traced light was off in every run).

It is not yet playable. The public line this work descends from is [Marvisak/VIctory](https://github.com/Marvisak/VIctory)
and its forks.

## Layout

| Path | Role |
|---|---|
| `crates/host` | loads the title's program, binds its imports, logging, run reports, Agility SDK opt-in symbols |
| `crates/sys` | console system services (runtime, async tasks, users, saves, store, input, audio, speech, net) |
| `crates/mem` | the title's memory: homes, card memory budget, residency, rings |
| `crates/gfx` | the console's Direct3D 12 objects on PC Direct3D 12: lists, queues, views, pipelines, present |
| `crates/stream` | streaming: DirectStorage, file reads, texture decoding, Bink video, the streaming window |
| `crates/shader` | shader store reading, the lifter to HLSL, the shader cache |
| `crates/xlate` | the shader conversion engine (console shader containers to DXIL, edition 2024) |
| `crates/rt` | ray-tracing structures on the PC's hardware |
| `crates/app` | the runner (`victory-native`) and the pipeline prebuild tool (`victory-prebuild`) |
| `tools/pix` | PIX capture inspection and comparison tooling |

## Building

Rust (stable, MSVC toolchain) on Windows:

```powershell
cargo build --profile diag -p app
```

### Windows 10 (DirectX 12 Agility SDK)

On Windows 10 systems whose inbox Direct3D 12 lacks enhanced barriers, opt in to the Agility SDK at build time by
setting `VICTORY_AGILITY_SDK` to the `D3D12SDKVersion` matching your Agility SDK package (for example, `620` for
package `1.620.x`):

```powershell
$env:VICTORY_AGILITY_SDK = "620"
cargo build --profile diag -p app
```

When set, `crates/host` defines `D3D12SDKVersion` and `D3D12SDKPath` (`.\D3D12\`) and the app binaries and
device-creating test executables export them so Direct3D 12 loads `D3D12Core.dll` (and optionally
`d3d12SDKLayers.dll`) from a `D3D12\` folder placed beside the executable. When unset, the system's Direct3D 12 is
used unchanged.

Running the title needs external site files (`VICTORY_SITES`) and a converted shader cache made for one exact build
of the title. They are derived from the title and are not part of this repository.

## Licence

GNU General Public License, version 3 or later: see [LICENSE](LICENSE). `crates/xlate` is derived from the
shader translator of the VIctory line (GPL-3.0-or-later); the rest was written for this repository.
