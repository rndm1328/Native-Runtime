# For every agent working in this repository

This is the single source of truth for agents working in this checkout (`CLAUDE.md` and `GEMINI.md` point here).

## Project context

This repository (`BosequiousBohai/Native-Runtime-AMD`, working branch `orch`) is an **active
fork** of `D33T0X/Native-Runtime` (whose `origin/orch` branch was frozen on 2026-11-29). It hosts a console title's
own x86-64 Windows executable by mapping the exe, binding its imports to Rust implementations, applying runtime
hash-checked patches, and answering the console's platform APIs and Direct3D 12 with PC code.

This fork focuses on **AMD GPUs** on **Windows 11** (with native `D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR support),
retains **Windows 10 compatibility** via opt-in DirectX 12 Agility SDK exports, and continues graphics, ray-tracing,
audio, and memory/streaming performance development.

Upstream's earlier multi-lane orchestrator workflow (`LANES.md`, `notes` branch handoffs, and `exe\LEDGER.md`) is
**retired** and no longer in force. Do not treat the `notes` branch, old handoffs, or ledger entries as authoritative
instructions; treat them as historical leads to verify against the actual executable and current code.

## Build and test

- **Profile**: `diag` = release + debug symbols + debug assertions + overflow checks. Use `--profile diag` for builds
  and tests (use `--profile release` / `run-nodiag.bat` for clean performance measurements).
- **Build**: `cargo build --profile diag -p app` (add `--offline` when dependencies are cached). Produces
  `victory-native-amd` (the runner; also accepts `--prebuild` and `--check`, unique basename isolates AMD `DxcCache`),
  `victory-setup-amd` (clean-room `VICTORY_SITES` generator, `--check`, and `--gpu-info`), and `victory-prebuild-amd`
  (standalone pipeline prebuild).
- **Mandatory fresh setup & offline shader translation (before first run)**: Shaders, `shader.pack` files,
  `mods\shaders` overrides, and pipeline caches from any previous or other Victory / Native-Runtime project are **not
  compatible** and are hard-rejected at startup (`runtime=native-runtime-amd` stamp in `index.tsv`, `VXAMDPK` pack
  footer, and `VAMDPB04` scoped pipeline libraries under `pipelines\amd-<hash>\`). Both preflight and `gfx::card::check`
  also validate the cache's `max_wave` and `rdna` flags against the active GPU (hard-rejecting AMD `max_wave=64` or
  `rdna!=0` caches on 32-lane/non-AMD GPUs such as NVIDIA). A fresh offline shader translation (shader cache build)
  **must** be performed before the first run — and rebuilt whenever `crates/xlate` translation logic changes or the
  target GPU vendor/wave width changes:
  - First-time / fresh setup: run `.\scripts\setup.ps1 -GameDir <path>` (creates an isolated `.victory-work\`
    workspace, writes `.victory-paths.json`, generates the 5 `VICTORY_SITES` patch/site files via `victory-setup-amd`
    — users must supply their own copy of `stream.bcpack.bin` under `VICTORY_SITES` — probes the
    active Direct3D 12 GPU via `victory-setup-amd --gpu-info` to auto-select `-MaxWave 64 -Rdna:$true` on AMD RDNA or
    `-MaxWave 32 -Rdna:$false` on NVIDIA/Intel, extracts shader containers via `shader-tool`, runs mandatory offline
    DXIL shader translation via `xlate build` + `xlate pack`, and builds `victory-native-amd`).
  - Rebuilding the offline shader cache alone: run `.\scripts\build-cache.ps1 -RtFastMiss` (auto-detects active GPU;
    explicit override for non-AMD GPUs: `-MaxWave 32 -Rdna:$false`).
  - Verifying readiness without launching: run `.\scripts\setup.ps1 -CheckOnly` (or `victory-setup-amd --check`).
  - Warming GPU pipelines (recommended after the first live run records `*.pipelines.tsv`): run
    `.\scripts\prebuild.ps1` (`victory-native-amd --prebuild`) to pre-compile pipelines into the scoped cache and
    exclusive AMD `DxcCache` (`prebuild.ps1` raises its default Phase 1 timeout to `1800s` on non-AMD GPUs, and
    `run.ps1` defaults `VICTORY_OWNERSHIP_O3=0` on `< 14 GB` VRAM GPUs).
- **DirectX 12 Agility SDK**: set `VICTORY_AGILITY_SDK=<version>` (e.g. `620` for package `1.620.x`) at build time.
  Optional on Windows 11 (pins a known `D3D12Core.dll`), required on Windows 10 (for enhanced barriers).
  `crates/host/build.rs` emits `D3D12SDKVersion` and `D3D12SDKPath` (`.\D3D12\`), and each binary / device-creating
  test crate's `build.rs` exports them so Direct3D 12 loads `D3D12Core.dll` from `D3D12\` beside the exe. Unset, the
  system Direct3D 12 is used unchanged.
- **Check workspace**: `cargo check --workspace` (or `--offline`).
- **Tests**: `cargo test --profile diag -p <crate>` (single test: `cargo test --profile diag -p <crate> <substring>`
  with `-- --exact` or `-- --nocapture` to print `host::log!` output on stderr).
  - Unit and WARP tests (for example `gfx` and `host`) run on the CPU or software renderer without the title.
  - Tests that exercise title-derived tables or packs (`shader`, `mem`, and `stream` site/pack tests) require
    external site files via `VICTORY_SITES`, which are not in this repository.
- **Formatting / linting**: Do not run `cargo fmt` across the whole tree. No lint config exists.

## Architecture

- **Seam (`host`)**: owns `host::log!`, `host::stub!` (not yet written, title survives), `host::stop!` (not yet
  written, cannot continue), `host::Counter`, `host::paths`, the PE mapper, the import binder, and Agility SDK
  exports. Each platform crate exposes `pub fn exports() -> host::Exports`; `crates/app/src/main.rs` collects those
  tables and calls `host::run`. Never answer an import with a silent zero or silent success: stub, stop, or count.
- **Crate dependency graph**:
  - `host` (root; no workspace dependencies)
  - `sys` -> `host`
  - `mem` -> `host`
  - `shader` -> `host` (dev-deps: `gfx`, `xlate`)
  - `xlate` -> `host`, `shader` (edition 2024, GPL-3.0-or-later)
  - `gfx` -> `host`, `mem`, `shader`, `xlate`
  - `rt` -> `host`, `mem`, `gfx`, `xlate` (dev-dep: `shader`)
  - `stream` -> `host`, `mem`, `gfx`
  - `app` -> `host`, `sys`, `mem`, `gfx`, `shader`, `rt`, `stream`
  - Keep lower crates decoupled: when a lower crate needs an object from a higher crate (such as the real D3D12
    device), pass it as a value at the call site rather than adding reverse crate edges.
- **Crate roles**:
  - `sys`: runtime, async tasks, users, saves, store, input, audio, speech, net
  - `mem`: console memory model, residency, budgets, rings
  - `gfx`: console Direct3D 12 answered with PC Direct3D 12 (lists, roots, views, states, pipelines, present)
  - `shader`: console shader containers, ISA lifting to HLSL, DXIL/root signatures, cache
  - `xlate`: shader conversion engine (console shader containers to DXIL; used by `gfx` and `rt`)
  - `rt`: ray-tracing acceleration structures and pipelines
  - `stream`: DirectStorage, texture formats/swizzle, Bink video, streaming window
  - `app`: `victory-native-amd`, `victory-setup-amd`, and `victory-prebuild-amd` binaries
  - `tools/pix`: PIX capture reader and comparison helpers
- **Outside the tree (`crates/host/src/paths.rs`)**: paths are configured once via `.\scripts\setup.ps1 -GameDir <path>`
  (writing git-ignored `.victory-paths.json` pointing to an exclusive `.victory-work\` workspace, which takes precedence
  over legacy global `VICTORY_*` env vars to prevent cross-pollination from other Victory installs; override with
  `VICTORY_AMD_*` or opt into legacy env vars via `VICTORY_USE_ENV=1`). Shaders and pipelines from previous Victory
  projects are incompatible (`runtime=native-runtime-amd` cache stamp, `VXAMDPK` pack footer, `VAMDPB04` scoped pipeline
  libraries under `pipelines\amd-<hash>\`). Run `.\scripts\setup.ps1 -CheckOnly` (or `victory-native-amd --check`) to
  verify all setup steps. Slower fallback or diagnostic paths should remain explicit opt-in switches, never the default.

## Rules that shape every change

- **Clean-room boundary — nothing title-derived or console-kit-derived enters git (hard rule)**: No game bytes,
  addresses, offsets, byte patterns, shaders, decompiler output, logs, caches, or captures anywhere in git (code,
  comments, tests, docs, or commit messages). Likewise, never include or **mention** any proprietary console SDK /
  development kit anywhere in git — no kit/SDK names or acronyms, header/tool/DLL citations, local install paths,
  verbatim SDK text, or kit-harness environment variables/tests (public Windows SDK and DirectX 12 Agility SDK
  references are fine). Game-derived data goes strictly in external `VICTORY_SITES` files loaded at runtime. Clean-room
  runtime facts — import names, DLL names, interface slot numbers/argument layouts, struct sizes/field offsets, and
  format constants — are allowed when written neutrally without citing proprietary kits.
- **Evidence before claims**: Verify claims about what the executable expects against the binary (e.g. via Ghidra) or
  actual run traces rather than guessing.
- **Proper fixes**: Fix a class of fault at the single layer all such calls pass through, with a test. Avoid timeouts,
  skips, or silent "carry on" hacks.
- **Minimal dependencies**: Third-party dependencies are intentionally restricted (`windows` across crates, plus
  `windows-sys` in `sys`). Ask the owner before adding any dependency. Vendor C interfaces must use generated
  bindings with layout tests, never hand-typed structs.
- **Running the title**: Do not launch the game binary directly unless the owner asks. Prefer unit/WARP tests, and
  state clearly which log lines or diagnostic counters to check when a live run is needed.
- **Git & local tooling**: Work on this fork's `orch` branch (the `fork` remote's default); never push
  to upstream `origin/orch` or `notes`. Local agent files (`.claude/`, `.gemini/`, `.agents/`, `GEMINI.md`,
  `.mcp.json`) are excluded through `.git/info/exclude`; never stage or commit them.
