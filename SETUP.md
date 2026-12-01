# Setup Guide (Quickstart & Troubleshooting)

This guide is designed to be followed mechanically by both humans and automated agents.
**No game files live in this repository.** You only need a folder on disk holding your own extracted copy of the title (containing `shaders.rpf`, the title executable, and `.ttpf` packs).

## TL;DR — Two Commands

Run these from the repository root in PowerShell on Windows 11 (or Windows 10) x64:

```powershell
# 1. One-time setup: saves paths to .victory-paths.json, generates VICTORY_SITES,
#    builds the offline shader cache, and builds victory-native.exe.
.\scripts\setup.ps1 -GameDir "D:\path\to\your\game-dump"

# 2. Launch the title:
.\scripts\run.ps1 -Profile release
```

After your **first run** exits, warm the recorded graphics pipelines to cut shader compilation stutter on all future runs:

```powershell
# 3. Optional (recommended after first run): prebuild recorded pipelines
.\scripts\prebuild.ps1 -Profile release
```

> **Non-AMD GPUs**: pass `-MaxWave 32 -Rdna:$false` to `setup.ps1` (or `build-cache.ps1`).
> **Headless / CI / LLM automation**: add `-NoPopups` (or set `$env:VICTORY_NO_POPUPS = "1"`) to suppress GUI progress popups and keep plain console output.

---

## Check Setup Status (Was a Step Missed?)

Run this anytime to see every step's exact status (`[OK]`, `[MISSING]`, `[STALE]`, `[OPTIONAL]`) without changing anything:

```powershell
.\scripts\setup.ps1 -CheckOnly
```

Once `victory-native.exe` or `victory-setup.exe` is built, you can also run:

```powershell
.\target\release\victory-native.exe --check
```

- Exit code `0`: all required steps are complete (`READY TO RUN`).
- Exit code `1`: one or more required steps are missing (each missing line prints the exact `Fix:` command).
- Launching `victory-native.exe` directly also runs this preflight check automatically and opens an alert naming any missed step instead of crashing mid-boot.

---

## Prerequisites

1. **OS**: Windows 11 x64 (uses inbox Direct3D 12), or Windows 10 x64 (`setup.ps1` automatically downloads and stages the DirectX 12 Agility SDK).
2. **Rust**: `x86_64-pc-windows-msvc` stable **1.95+** (`cargo` / `rustc` on `PATH`).
3. **MSVC Build Tools**: Visual Studio C++ Build Tools (for the x64 linker).
4. **Windows 10/11 SDK**: provides `dxcompiler.dll` and `dxil.dll` for shader cache validation (auto-discovered; override with `VICTORY_DXC` / `VICTORY_DXIL`).
5. **Virtual memory**: at least **24 GB** free virtual commit (RAM + page file) before live runs.

---

## What Each Step Does & Expected Progress Popups

All long-running steps display a non-blocking `"Please wait..."` progress popup (which closes automatically when finished) and periodic terminal progress lines.

| Step | What it creates | Command (automatic via `setup.ps1`) | Typical time | Progress popup shown |
|---|---|---|---|---|
| **0. Paths** | `.victory-paths.json` (git-ignored) + `.victory-work\` folders | `.\scripts\setup.ps1 -GameDir "<dump>"` | Instant | None |
| **0b. Agility SDK** *(Win 10 only)* | `target\<profile>\D3D12\D3D12Core.dll` | `.\scripts\setup-agility.ps1 -Download -Profile release` | ~5s | None |
| **1. Runtime sites** | 6 files in `VICTORY_SITES`: `shader.pack.txt`, `gfx.patches.txt`, `mem.patches.txt`, `gfx.sites.txt`, `mem.sites.txt`, `stream.bcpack.bin` | `.\scripts\setup-sites.ps1 -Profile release` | ~20s | `Please wait — preparing runtime sites` |
| **2. Offline shader cache** | `VICTORY_CACHE\shader\{index.tsv, containers\*.dxbc}` and `VICTORY_ENGINE_CACHE\shader\{index.tsv, shader.pack}` | `.\scripts\build-cache.ps1 -RtFastMiss -Profile release` | 1–4 min | `Please wait — preparing shaders` |
| **3. Runner build** | `target\release\victory-native.exe` | `cargo build --profile release -p app --bin victory-native` | 10–60s | None |
| **4. Launch** | Live run + `VICTORY_LOGS\<run>.log` + `<run>.pipelines.tsv` | `.\scripts\run.ps1 -Profile release` | ~2s to first frame | `Please wait — starting game` (closes on frame 1) |
| **5. Pipeline prebuild** *(after first run)* | Warm pipeline library / AMD `DxcCache` + `driver-faults.txt` | `.\scripts\prebuild.ps1 -Profile release` | 1–3 min | `Please wait — building pipelines` |

---

## Path Resolution Order

You do **not** have to set environment variables in every terminal once `setup.ps1` has written `.victory-paths.json`. Every script and Rust binary checks paths in this order:

1. Explicit CLI parameter (e.g. `-GameDir`, `--game`).
2. Process environment variable (`VICTORY_GAME`, `VICTORY_EXE`, `VICTORY_SITES`, `VICTORY_CACHE`, `VICTORY_ENGINE_CACHE`, `VICTORY_LOGS`, `VICTORY_STORAGE`, `VICTORY_MODS`).
3. Local git-ignored `.victory-paths.json` in the repository root (created by `scripts/setup.ps1`).

To place generated caches on another drive (recommended if your repo drive has limited space), pass `-WorkDir`:

```powershell
.\scripts\setup.ps1 -GameDir "D:\path\to\game-dump" -WorkDir "D:\victory-work"
```

---

## Troubleshooting (Exact Symptom -> Fix)

| Symptom / Status Tag | Missed Step | Exact Fix |
|---|---|---|
| `[MISSING] Step 1: Game dump` | `VICTORY_GAME` unset or wrong folder | `.\scripts\setup.ps1 -GameDir "<folder with shaders.rpf>"` |
| `[MISSING] Step 2: Runtime sites` (or invalid `stream.bcpack.bin`) | `victory-setup` not run yet | `.\scripts\setup-sites.ps1 -Force` |
| `[MISSING] Step 4: Shader cache` | `build-cache.ps1` not run yet | `.\scripts\build-cache.ps1 -RtFastMiss` |
| `[STALE] Step 4: Shader cache` | `crates/xlate` changed since cache was built | `.\scripts\build-cache.ps1 -RtFastMiss` (or `.\scripts\setup.ps1`) |
| `[MISSING] Step 5: DirectX 12 Agility SDK` | Built with `VICTORY_AGILITY_SDK` (or Windows 10) without staging DLLs | `.\scripts\setup-agility.ps1 -Download -Profile release` |
| `dxcompiler.dll` / `dxil.dll` not found | Windows SDK not installed | Install the Windows 10/11 SDK or set `$env:VICTORY_DXC` & `$env:VICTORY_DXIL` |
| `Under 24 GB free virtual commit` | Small Windows page file | Increase Windows page file size, or pass `-SkipCommitCheck` to `run.ps1` |
| Stutter on first areas in-game | Pipelines not prebuilt yet | Play once, exit, then run `.\scripts\prebuild.ps1 -Profile release` |
| Need silent / non-GUI run (CI or LLM agent) | Popups enabled by default | Pass `-NoPopups` to any script or set `$env:VICTORY_NO_POPUPS = "1"` |
