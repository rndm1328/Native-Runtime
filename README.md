# Native-Runtime

A Rust runtime for Windows 11 (x64) that hosts a console title's own x86-64 program and answers its console
interfaces (graphics, memory, input, storage, audio) with PC code on Direct3D 12.

**Status: frozen on 2026-11-29.** No further work is planned in this repository. It is kept as a record and as a
source of parts.

**It holds no game files.** You need your own copy of the title, from your own console, on your own disk. This
project is not affiliated with or endorsed by the title's developer or publisher.

## Where it stood when frozen

Measured on one PC (Ryzen 9 5950X, RTX 3080 10 GB, 64 GB RAM), at 2560x1440:

- Menus run at the title's own 30 frames a second.
- The open world draws, at about 0.6 to 1.6 seconds a frame.
- With Direct3D's debug layer on, the graphics card was lost about two minutes into the open world, in two runs.
- An outdoor scene drew correctly; an indoor scene did not (the title's ray-traced light was off in every run).

It is not playable. The public line this work descends from is further along:
[Marvisak/VIctory](https://github.com/Marvisak/VIctory) and its forks.

## Layout

| Crate | Role |
|---|---|
| `crates/host` | loads the title's program, binds its imports, logging and run reports |
| `crates/sys` | console system services |
| `crates/mem` | the title's memory: homes, card memory budget, residency |
| `crates/gfx` | the console's Direct3D 12 objects on PC Direct3D 12: lists, queues, pipelines, present |
| `crates/stream` | streaming: file reads, texture decoding, the streaming window |
| `crates/shader` | shader store reading, the lifter to HLSL, the shader cache |
| `crates/xlate` | the shader conversion engine (console shader containers to DXIL) |
| `crates/rt` | ray-tracing structures on the PC's hardware |
| `crates/app` | the program and the pipeline prebuild tool |

## Building

Rust (stable, MSVC toolchain) on Windows:

```powershell
cargo build --profile diag -p app
```

Running it needs site files and a converted shader cache made for one exact build of the title. They are derived
from the title and are not part of this repository.

## Licence

GNU General Public License, version 3 or later: see [LICENSE](LICENSE). `crates/xlate` is derived from the
shader translator of the VIctory line (GPL-3.0-or-later); the rest was written for this repository.
