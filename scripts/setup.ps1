<#
.SYNOPSIS
One-command fresh setup and status checker for Native-Runtime-AMD (exclusive workspace).

.DESCRIPTION
Shaders, shader.pack files, overrides, and pipeline caches from previous/other Victory projects
are NOT compatible with this fork. This script sets up an exclusive, isolated workspace so there
is zero cross-pollination with any existing Victory installation:
  1. Persists dedicated paths under `<repo>\.victory-work\` (or `-WorkDir`) in git-ignored
     `.victory-paths.json` (which takes precedence over any legacy global `VICTORY_*` env vars).
     You only need to provide `-GameDir` once.
  2. Checks prerequisites (Rust/Cargo, Windows SDK DXC/DXIL, OS version, free commit memory).
  3. On Windows 10 (or when `VICTORY_AGILITY_SDK` is set), stages the DirectX 12 Agility SDK.
  4. Generates the 5 `VICTORY_SITES` patch/site files via `scripts\setup-sites.ps1` (if missing).
     (Users must also place their own copy of `stream.bcpack.bin` in `VICTORY_SITES`.)
  5. Builds `victory-native-amd.exe` and `victory-setup-amd.exe` (unique basename isolates AMD's
     `DxcCache` and Adrenalin profiles from upstream `victory-native.exe`).
  6. Extracts and translates a fresh, fork-stamped offline shader cache via `scripts\build-cache.ps1`
     if missing or incompatible.

Progress popups ("Please wait — preparing runtime sites", "Please wait — preparing shaders")
appear automatically during long steps unless `-NoPopups` or `$env:VICTORY_NO_POPUPS="1"` is set.

.EXAMPLE
.\scripts\setup.ps1 -GameDir "D:\path\to\your\game-dump"

.EXAMPLE
.\scripts\setup.ps1 -CheckOnly

.EXAMPLE
.\scripts\setup.ps1 -GameDir "D:\dump" -WorkDir "D:\victory-amd-work" -Profile release -NoPopups
#>
[CmdletBinding()]
param(
    [string]$GameDir = "",
    [string]$ExePath = "",
    [string]$WorkDir = "",

    [ValidateSet("release", "diag")]
    [string]$Profile = "release",

    [switch]$CheckOnly,
    [switch]$SkipCache,
    [switch]$ForceSites,
    [switch]$ForceCache,

    [ValidateSet(0, 32, 64)]
    [int]$MaxWave = 0,
    [Nullable[bool]]$Rdna = $null,
    [bool]$RtFastMiss = $true,
    [int]$Threads = 0,

    [switch]$NoPopups,
    [switch]$Offline
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot "_common.ps1")

$prevNoPopups = $env:VICTORY_NO_POPUPS
if ($NoPopups) {
    $env:VICTORY_NO_POPUPS = "1"
}

try {
    # Load any existing .victory-paths.json (takes precedence over legacy global VICTORY_* vars).
    $loadedCfg = Import-VictoryPaths -RepoRoot $RepoRoot

    if ($CheckOnly) {
        $st = Get-VictoryStatus -RepoRoot $RepoRoot -Profile $Profile
        Show-VictoryStatus -Status $st
        if ($st.SetupBuilt) {
            # Verify this victory-setup-amd binary supports --check before invoking it.
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                $helpOut = (& $st.SetupExe --help 2>&1) -join "`n"
                if ($helpOut -match '--check') {
                    Write-Host "--- Deep check via victory-setup-amd --check ---" -ForegroundColor Cyan
                    & $st.SetupExe --check --no-popup
                    $checkRc = $LASTEXITCODE
                    exit $checkRc
                }
            } finally {
                $ErrorActionPreference = $prevEap
            }
        }
        if ($st.Ready) {
            Write-Host "Result: READY TO RUN (.\scripts\run.ps1 -Profile $Profile)" -ForegroundColor Green
            exit 0
        }
        Write-Host 'Result: SETUP INCOMPLETE. Run: .\scripts\setup.ps1 -GameDir "<path to your game dump>"' -ForegroundColor Red
        exit 1
    }

    # Resolve GameDir (CLI param > VICTORY_AMD_GAME / .victory-paths.json / VICTORY_GAME).
    if ([string]::IsNullOrWhiteSpace($GameDir)) {
        $GameDir = $env:VICTORY_GAME
    }
    if ([string]::IsNullOrWhiteSpace($GameDir)) {
        throw 'Game dump folder not configured. Pass -GameDir "<path to your game dump>" (folder containing shaders.rpf and the title executable).'
    }
    if (-not (Test-Path $GameDir)) {
        throw "Game dump folder does not exist: $GameDir"
    }
    $GameDir = (Resolve-Path $GameDir).Path

    # Always pin sites, caches, logs, storage, and mods to an exclusive workspace under -WorkDir
    # (never inherit pre-existing legacy global VICTORY_* cache/mods folders from other Victory apps).
    if ([string]::IsNullOrWhiteSpace($WorkDir)) {
        $WorkDir = Join-Path $RepoRoot ".victory-work"
    }
    $WorkDir = [System.IO.Path]::GetFullPath($WorkDir)

    function Resolve-ExclusiveDir([string]$AmdEnvName, [string]$Subdir) {
        $v = [Environment]::GetEnvironmentVariable($AmdEnvName)
        if (-not [string]::IsNullOrWhiteSpace($v)) { return $v }
        return (Join-Path $WorkDir $Subdir)
    }

    $paths = @{
        "VICTORY_GAME"         = $GameDir
        "VICTORY_SITES"        = Resolve-ExclusiveDir "VICTORY_AMD_SITES" "sites"
        "VICTORY_CACHE"        = Resolve-ExclusiveDir "VICTORY_AMD_CACHE" "cache"
        "VICTORY_ENGINE_CACHE" = Resolve-ExclusiveDir "VICTORY_AMD_ENGINE_CACHE" "engine-cache"
        "VICTORY_LOGS"         = Resolve-ExclusiveDir "VICTORY_AMD_LOGS" "logs"
        "VICTORY_STORAGE"      = Resolve-ExclusiveDir "VICTORY_AMD_STORAGE" "storage"
        "VICTORY_MODS"         = Resolve-ExclusiveDir "VICTORY_AMD_MODS" "mods"
    }
    if (-not [string]::IsNullOrWhiteSpace($ExePath)) {
        $paths["VICTORY_EXE"] = $ExePath
    } elseif (-not [string]::IsNullOrWhiteSpace($env:VICTORY_AMD_EXE)) {
        $paths["VICTORY_EXE"] = $env:VICTORY_AMD_EXE
    }

    foreach ($k in $paths.Keys) {
        [Environment]::SetEnvironmentVariable($k, $paths[$k], "Process")
    }
    foreach ($dirKey in @("VICTORY_SITES", "VICTORY_CACHE", "VICTORY_ENGINE_CACHE", "VICTORY_LOGS", "VICTORY_STORAGE", "VICTORY_MODS")) {
        New-Item -ItemType Directory -Force -Path $paths[$dirKey] | Out-Null
    }

    $savedCfg = Save-VictoryPaths -RepoRoot $RepoRoot -Paths $paths
    Write-Host "Saved exclusive workspace paths -> $savedCfg" -ForegroundColor Cyan

    $st = Get-VictoryStatus -RepoRoot $RepoRoot -Profile $Profile
    Show-VictoryStatus -Status $st

    if (-not $st.CargoOk) {
        throw "Rust/Cargo is required. Install rustup (x86_64-pc-windows-msvc >= 1.95) and re-run .\scripts\setup.ps1."
    }
    if (-not $st.GameOk) {
        throw "Game dump at '$GameDir' is missing shaders.rpf or the title executable (override with -ExePath if named differently)."
    }

    # Step A: DirectX 12 Agility SDK (Windows 10, or if VICTORY_AGILITY_SDK is explicitly set).
    if ($st.NeedsAgility -and -not $st.AgilityOk) {
        Write-Host "[Step A] Staging DirectX 12 Agility SDK..." -ForegroundColor White
        if ([string]::IsNullOrWhiteSpace($env:VICTORY_AGILITY_SDK)) {
            $env:VICTORY_AGILITY_SDK = "620"
            Write-Host "  Windows 10 detected: enabling VICTORY_AGILITY_SDK=620 for enhanced barriers." -ForegroundColor Yellow
        }
        & (Join-Path $PSScriptRoot "setup-agility.ps1") -Download -Profile $Profile
    }

    # Step B: Generate the 5 VICTORY_SITES patch/site files (stream.bcpack.bin is user-supplied).
    if ($ForceSites -or -not $st.GeneratedSitesOk) {
        Write-Host "[Step 1/3] Generating VICTORY_SITES patch/site files..." -ForegroundColor White
        $siteArgs = @{
            Profile  = $Profile
            GameDir  = $paths["VICTORY_GAME"]
            SitesDir = $paths["VICTORY_SITES"]
        }
        if ($paths.ContainsKey("VICTORY_EXE")) { $siteArgs["ExePath"] = $paths["VICTORY_EXE"] }
        if ($ForceSites) { $siteArgs["Force"] = $true }
        if ($Offline) { $siteArgs["Offline"] = $true }
        if ($NoPopups) { $siteArgs["NoPopups"] = $true }
        & (Join-Path $PSScriptRoot "setup-sites.ps1") @siteArgs
    } else {
        Write-Host "[Step 1/3] Generated VICTORY_SITES files already present (use -ForceSites to regenerate)." -ForegroundColor Green
    }

    # Step C: Build victory-native-amd and victory-setup-amd so we can verify cache compatibility.
    Write-Host "[Step 2/3] Building victory-native-amd and victory-setup-amd ($Profile)..." -ForegroundColor White
    Push-Location $RepoRoot
    try {
        $cargoArgs = @("build", "--profile", $Profile, "-p", "app")
        if ($Offline) { $cargoArgs += "--offline" }
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & cargo @cargoArgs
            if ($LASTEXITCODE -ne 0) { throw "cargo build app failed (exit code $LASTEXITCODE)" }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    } finally {
        Pop-Location
    }

    # Resolve target GPU via the freshly built victory-setup-amd --gpu-info (exact DXGI selection).
    $gpu = Get-VictoryGpuTarget -RepoRoot $RepoRoot -Profile $Profile
    $resolvedMaxWave = if ($MaxWave -gt 0) { $MaxWave } else { $gpu.RecommendedMaxWave }
    $resolvedRdna = if ($null -ne $Rdna) { [bool]$Rdna } else { [bool]$gpu.RecommendedRdna }
    $modeDesc = if ($resolvedRdna) { "--max-wave $resolvedMaxWave --rdna" } else { "--max-wave $resolvedMaxWave (portable SM 6.6)" }
    Write-Host "Target GPU: $($gpu.Name) [$($gpu.Vendor), $($gpu.Source)] -> $modeDesc" -ForegroundColor Cyan
    if (-not [string]::IsNullOrWhiteSpace($gpu.MissingFeatures)) {
        throw "Active GPU '$($gpu.Name)' is missing required Direct3D 12 feature(s): $($gpu.MissingFeatures)."
    }

    # Detect missing, legacy/incompatible, GPU-mismatched, or stale engine shader cache using victory-setup-amd --check.
    $setupExe = Join-Path $RepoRoot "target\$Profile\$($script:VictorySetupBin).exe"
    $checkOut = ""
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $checkOut = (& $setupExe --check --no-popup 2>&1) -join "`n"
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $cacheStale = $checkOut -match '\[STALE\]'
    $cacheGpuMismatch = Test-VictoryCacheGpuMatch -Marker $st.EngineMarker -Gpu $gpu
    $cacheMissing = (-not $st.EngineOk) -or (-not $st.ExtractOk) -or (-not [string]::IsNullOrWhiteSpace($cacheGpuMismatch)) -or ($checkOut -match '\[MISSING\]\s+Step 4:')

    # Step D: Build fresh exclusive offline shader cache (unless -SkipCache).
    if ($SkipCache) {
        Write-Host "[Step 3/3] Skipped offline shader cache (-SkipCache)." -ForegroundColor Yellow
    } elseif ($ForceCache -or $cacheMissing) {
        if (-not $st.DxcOk) {
            throw "Windows SDK dxcompiler.dll / dxil.dll not found. Install the Windows 10/11 SDK (or set VICTORY_DXC / VICTORY_DXIL) and re-run .\scripts\setup.ps1."
        }
        $reason = if ($ForceCache) {
            "-ForceCache"
        } elseif (-not [string]::IsNullOrWhiteSpace($cacheGpuMismatch)) {
            "rebuilding for $($gpu.Name): $cacheGpuMismatch"
        } elseif ($st.EngineLegacy -or $st.EnginePackBad) {
            "replacing incompatible legacy Victory cache"
        } else {
            "cache not built yet"
        }
        Write-Host "[Step 3/3] Building fresh exclusive shader cache ($reason — please wait, this takes a few minutes)..." -ForegroundColor White
        $cacheArgs = @{
            Profile        = $Profile
            GameDir        = $paths["VICTORY_GAME"]
            SitesDir       = $paths["VICTORY_SITES"]
            CacheDir       = $paths["VICTORY_CACHE"]
            EngineCacheDir = $paths["VICTORY_ENGINE_CACHE"]
            MaxWave        = $resolvedMaxWave
            Rdna           = $resolvedRdna
        }
        if ($RtFastMiss) { $cacheArgs["RtFastMiss"] = $true }
        if ($Threads -gt 0) { $cacheArgs["Threads"] = $Threads }
        if ($Offline) { $cacheArgs["Offline"] = $true }
        if ($NoPopups) { $cacheArgs["NoPopups"] = $true }
        & (Join-Path $PSScriptRoot "build-cache.ps1") @cacheArgs
    } elseif ($cacheStale) {
        $rebuildCmd = Get-VictoryCacheRebuildHint -Gpu $gpu
        Write-Host "[Step 3/3] Existing offline shader cache was built from an older crates/xlate revision (pass -ForceCache or run $rebuildCmd to rebuild)." -ForegroundColor Yellow
    } else {
        Write-Host "[Step 3/3] Exclusive offline shader cache already up to date (use -ForceCache to rebuild)." -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "=== Final Verification ===" -ForegroundColor White
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $setupExe --check --no-popup
        $finalRc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($finalRc -ne 0 -and -not $SkipCache) {
        $bcpackPath = Join-Path $paths["VICTORY_SITES"] "stream.bcpack.bin"
        if (-not (Test-Path $bcpackPath)) {
            Write-Host ""
            Write-Host "Automated setup finished, except stream.bcpack.bin is not present yet." -ForegroundColor Yellow
            Write-Host "Place your own copy of stream.bcpack.bin at: $bcpackPath" -ForegroundColor White
            Write-Host "Then verify with .\scripts\setup.ps1 -CheckOnly and launch with .\scripts\run.ps1 -Profile $Profile" -ForegroundColor Cyan
            return
        }
        throw "Final setup verification reported missing steps (exit code $finalRc)."
    }

    Write-Host ""
    Write-Host "Setup complete! Launch with:" -ForegroundColor Green
    Write-Host "  .\scripts\run.ps1 -Profile $Profile" -ForegroundColor White
    Write-Host "After your first run finishes, reduce shader stutter on future runs with:" -ForegroundColor Cyan
    Write-Host "  .\scripts\prebuild.ps1 -Profile $Profile" -ForegroundColor White
} finally {
    if ($null -ne $prevNoPopups) {
        $env:VICTORY_NO_POPUPS = $prevNoPopups
    } else {
        Remove-Item Env:\VICTORY_NO_POPUPS -ErrorAction SilentlyContinue
    }
}
