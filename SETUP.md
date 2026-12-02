# Setup Guide (Quickstart & Troubleshooting)

This guide is designed to be followed mechanically by both humans and automated agents.
**No game files or BCPack tables live in this repository.** You need a folder on disk holding your own extracted copy of the title (containing `shaders.rpf`, the title executable, and `.ttpf` packs), plus your own copy of `stream.bcpack.bin` placed under `VICTORY_SITES` (default `.victory-work\sites\stream.bcpack.bin`).

> **IMPORTANT — Fresh installation mandatory (incompatible with previous Victory projects):**
> Shaders, `shader.pack` files, `mods\shaders` overrides, and pipeline caches (`library-*.bin`, `warm-bound.tsv`,
> `driver-faults.txt`) from any previous or other Victory / Native-Runtime project are **NOT compatible** with
> `Native-Runtime-AMD`. Always perform a fresh installation with `.\scripts\setup.ps1` before your first run.
>
> **Automatic 4-layer isolation built into this fork:**
> 1. **Exclusive workspace & path precedence**: `setup.ps1` creates an isolated `.victory-work\` workspace and saves `.victory-paths.json`, which takes precedence over any legacy global `VICTORY_*` environment variables (and `run.ps1` disables `VICTORY_SHADER_OVERRIDES` by default).
> 2. **Fork-stamped shader caches**: `xlate` stamps `runtime=native-runtime-amd` into `index.tsv` and `VXAMDPK` into `shader.pack`, cleaning stale files on rebuild; legacy Victory caches are hard-rejected.
> 3. **Shader-cache-scoped pipelines & faults**: pipeline libraries (`VAMDPB04` magic), warm lists, and `driver-faults.txt` live under `<VICTORY_CACHE>\pipelines\amd-<hash>\`, scoped strictly to the active shader cache.
> 4. **Exclusive binary names**: `victory-native-amd.exe` keeps AMD's `DxcCache`, Windows `D3DSCache`, and Adrenalin profiles completely separate from upstream `victory-native.exe`.

## TL;DR — Two Commands

Run these from the repository root in PowerShell on Windows 11 (or Windows 10) x64:

```powershell
# 1. Mandatory fresh setup: creates an isolated workspace in .victory-work\, writes
#    .victory-paths.json, generates the 5 VICTORY_SITES patch/site files, builds an
#    exclusive shader cache, and builds victory-native-amd.exe.
.\scripts\setup.ps1 -GameDir "D:\path\to\your\game-dump"

# 2. Place your own copy of stream.bcpack.bin under .victory-work\sites\
#    (not generated or included in git), then launch the title:
.\scripts\run.ps1 -Profile release
```

After your **first run** exits, warm the recorded graphics pipelines to cut shader compilation stutter on all future runs:

```powershell
# 3. Optional (recommended after first run): prebuild recorded pipelines
.\scripts\prebuild.ps1 -Profile release
```

> **Automatic GPU detection (AMD & NVIDIA)**: `setup.ps1` and `build-cache.ps1` automatically probe your active Direct3D 12 GPU via `victory-setup-amd --gpu-info` and select `-MaxWave 64 -Rdna:$true` on AMD RDNA GPUs or `-MaxWave 32 -Rdna:$false` (portable SM 6.6) on NVIDIA/Intel GPUs (even on dual-GPU AMD Ryzen iGPU + NVIDIA dGPU systems). On GPUs with `< 14 GB` VRAM, `run.ps1` also automatically disables `VICTORY_OWNERSHIP_O3` for VRAM headroom, and `prebuild.ps1` raises its default Phase 1 timeout to `1800s` on non-AMD GPUs.
> **Headless / CI / LLM automation**: add `-NoPopups` (or set `$env:VICTORY_NO_POPUPS = "1"`) to suppress GUI progress popups and keep plain console output.

---

## Check Setup Status (Was a Step Missed?)

Run this anytime to see every step's exact status (`[OK]`, `[MISSING]`, `[STALE]`, `[OPTIONAL]`) without changing anything:

```powershell
.\scripts\setup.ps1 -CheckOnly
```

Once built, you can also run either binary directly:

```powershell
.\target\release\victory-setup-amd.exe --check
.\target\release\victory-native-amd.exe --check
```

- Exit code `0`: all required steps are complete (`READY TO RUN`).
- Exit code `1`: one or more required steps are missing or incompatible (each missing line prints the exact `Fix:` command).
- Launching `victory-native-amd.exe` directly also runs this preflight check automatically and opens an alert naming any missed step (or incompatible legacy Victory cache) instead of crashing mid-boot.

---

## Prerequisites

1. **OS**: Windows 11 x64 (uses inbox Direct3D 12), or Windows 10 x64 (`setup.ps1` automatically downloads and stages the DirectX 12 Agility SDK).
2. **GPU**: DirectX 12 Ultimate GPU with Shader Model 6.6+, Enhanced Barriers, Resource Binding Tier 3, Mesh Shaders Tier 1, and Wave Ops.
   - **AMD**: RDNA 2 / 3 / 4 (primary target, wave64 + RDNA mode).
   - **NVIDIA**: Turing or newer (RTX 20 / 30 / 40 / 50 series, or GTX 16 series with `VICTORY_RT_OFF=1`; auto-configured to wave32 portable SM 6.6 with 1M-slot folded descriptor ring). Pascal (GTX 10 series) is unsupported because it lacks Mesh Shaders Tier 1.
3. **Rust**: `x86_64-pc-windows-msvc` stable **1.95+** (`cargo` / `rustc` on `PATH`).
4. **MSVC Build Tools**: Visual Studio C++ Build Tools (for the x64 linker).
5. **Windows 10/11 SDK**: provides `dxcompiler.dll` and `dxil.dll` for shader cache validation (auto-discovered; override with `VICTORY_DXC` / `VICTORY_DXIL`).
6. **Virtual memory**: at least **24 GB** free virtual commit (RAM + page file) before live runs.

---

## What Each Step Does & Expected Progress Popups

All long-running steps display a non-blocking `"Please wait..."` progress popup (which closes automatically when finished) and periodic terminal progress lines.

| Step | What it creates | Command (automatic via `setup.ps1`) | Typical time | Progress popup shown |
|---|---|---|---|---|
| **0. Paths** | `.victory-paths.json` (git-ignored) + isolated `.victory-work\` folders | `.\scripts\setup.ps1 -GameDir "<dump>"` | Instant | None |
| **0b. Agility SDK** *(Win 10 only)* | `target\<profile>\D3D12\D3D12Core.dll` | `.\scripts\setup-agility.ps1 -Download -Profile release` | ~5s | None |
| **1. Runtime sites** | 5 generated files in `VICTORY_SITES`: `shader.pack.txt`, `gfx.patches.txt`, `mem.patches.txt`, `gfx.sites.txt`, `mem.sites.txt` *(plus user-supplied `stream.bcpack.bin`)* | `.\scripts\setup-sites.ps1 -Profile release` | ~5s | `Please wait — preparing runtime sites` |
| **2. Offline shader cache** | `VICTORY_CACHE\shader\{index.tsv, containers\*.dxbc}` and fork-stamped `VICTORY_ENGINE_CACHE\shader\{index.tsv, shader.pack}` | `.\scripts\build-cache.ps1 -RtFastMiss -Profile release` | 1–4 min | `Please wait — preparing shaders` |
| **3. Runner build** | `target\release\victory-native-amd.exe` | `cargo build --profile release -p app` | 10–60s | None |
| **4. Launch** | Live run + `VICTORY_LOGS\<run>.log` + `<run>.pipelines.tsv` | `.\scripts\run.ps1 -Profile release` | ~2s to first frame | `Please wait — starting game` (closes on frame 1) |
| **5. Pipeline prebuild** *(after first run)* | Scoped pipeline library (`cache\pipelines\amd-<hash>\`) + exclusive AMD `DxcCache` + scoped `driver-faults.txt` | `.\scripts\prebuild.ps1 -Profile release` | 1–3 min | `Please wait — building pipelines` |

---

## Path Resolution Order (Zero Legacy Leakage)

Every script and Rust binary resolves paths in this strict isolation order:

1. Explicit CLI parameter (e.g. `-GameDir`, `--game`).
2. Fork-exclusive environment variable (`VICTORY_AMD_GAME`, `VICTORY_AMD_SITES`, `VICTORY_AMD_CACHE`, `VICTORY_AMD_ENGINE_CACHE`, `VICTORY_AMD_LOGS`, `VICTORY_AMD_STORAGE`, `VICTORY_AMD_MODS`).
3. Local git-ignored `.victory-paths.json` in the repository root (created by `scripts/setup.ps1`) — **overrides any legacy global `VICTORY_*` environment variables** unless `$env:VICTORY_USE_ENV = "1"` is explicitly set.
4. Legacy `VICTORY_*` environment variable (only when `.victory-paths.json` is absent or `VICTORY_USE_ENV=1`).
5. Isolated default `<repo>\.victory-work\<subdir>`.

To place generated caches on another drive (recommended if your repo drive has limited space), pass `-WorkDir`:

```powershell
.\scripts\setup.ps1 -GameDir "D:\path\to\game-dump" -WorkDir "D:\victory-amd-work"
```

---

## Troubleshooting (Exact Symptom -> Fix)

| Symptom / Status Tag | Missed Step | Exact Fix |
|---|---|---|
| `[MISSING] Step 0: GPU hardware` | GPU missing required Direct3D 12 Ultimate features (e.g. Mesh Shaders Tier 1 on Pascal GTX 10) | Update GPU drivers or use AMD RDNA 2+ / NVIDIA Turing (RTX 20+/GTX 16+ with RT off) / Intel Arc |
| `[MISSING] Step 1: Game dump` | `VICTORY_GAME` unset or wrong folder | `.\scripts\setup.ps1 -GameDir "<folder with shaders.rpf>"` |
| `[MISSING] Step 2: Runtime sites` (missing `.txt` site/patch files) | `victory-setup-amd` not run yet | `.\scripts\setup-sites.ps1` |
| `[MISSING] Step 2: Runtime sites` (missing or invalid `stream.bcpack.bin`) | User-supplied BCPack table missing or wrong size | Place your own copy of `stream.bcpack.bin` (77,982 bytes) in `VICTORY_SITES` (default `.victory-work\sites\`) |
| `[MISSING] Step 4: Shader cache` (or `incompatible shader cache` / `VXAMDPK` / `GPU mismatch`) | Cache missing, copied from a previous Victory project, or built for another GPU's wave width / RDNA mode | `.\scripts\build-cache.ps1 -RtFastMiss` (auto-detects GPU; or `.\scripts\setup.ps1 -ForceCache`) |
| `[STALE] Step 4: Shader cache` | `crates/xlate` changed since cache was built | `.\scripts\build-cache.ps1 -RtFastMiss` |
| `[MISSING] Step 5: DirectX 12 Agility SDK` | Built with `VICTORY_AGILITY_SDK` (or Windows 10) without staging DLLs | `.\scripts\setup-agility.ps1 -Download -Profile release` |
| `dxcompiler.dll` / `dxil.dll` not found | Windows SDK not installed | Install the Windows 10/11 SDK or set `$env:VICTORY_DXC` & `$env:VICTORY_DXIL` |
| `Under 24 GB free virtual commit` | Small Windows page file | Increase Windows page file size, or pass `-SkipCommitCheck` to `run.ps1` |
| Stutter on first areas in-game | Pipelines not prebuilt yet for the current shader cache scope | Play once, exit, then run `.\scripts\prebuild.ps1 -Profile release` |
| Need silent / non-GUI run (CI or LLM agent) | Popups enabled by default | Pass `-NoPopups` to any script or set `$env:VICTORY_NO_POPUPS = "1"` |
