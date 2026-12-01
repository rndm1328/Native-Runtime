<#
.SYNOPSIS
One-command guided setup and status checker for Native-Runtime-AMD.

.DESCRIPTION
Makes first-time setup and status checking unambiguous for both humans and automated agents:
  1. Persists your paths in a local git-ignored `.victory-paths.json` (explicit `$env:VICTORY_*`
     variables always take precedence). You only need to provide `-GameDir` once.
  2. Checks prerequisites (Rust/Cargo, Windows SDK DXC/DXIL, OS version, free commit memory).
  3. On Windows 10 (or when `VICTORY_AGILITY_SDK` is set), stages the DirectX 12 Agility SDK.
  4. Generates all 6 required `VICTORY_SITES` files via `scripts\setup-sites.ps1` (if missing).
  5. Extracts and translates the offline shader cache via `scripts\build-cache.ps1` (if missing or stale).
  6. Builds `victory-native.exe` and runs `victory-native.exe --check` to verify every step.

Progress popups ("Please wait — preparing runtime sites", "Please wait — preparing shaders")
appear automatically during long steps unless `-NoPopups` or `$env:VICTORY_NO_POPUPS="1"` is set.

.EXAMPLE
.\scripts\setup.ps1 -GameDir "D:\path\to\your\game-dump"

.EXAMPLE
.\scripts\setup.ps1 -CheckOnly

.EXAMPLE
.\scripts\setup.ps1 -GameDir "D:\dump" -WorkDir "D:\victory-work" -Profile release -NoPopups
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

    [ValidateSet(32, 64)]
    [int]$MaxWave = 64,
    [bool]$Rdna = $true,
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
    # Load any existing .victory-paths.json without overriding explicit env vars.
    $loadedCfg = Import-VictoryPaths -RepoRoot $RepoRoot

    if ($CheckOnly) {
        $st = Get-VictoryStatus -RepoRoot $RepoRoot -Profile $Profile
        Show-VictoryStatus -Status $st
        if ($st.SetupBuilt) {
            # Verify this victory-setup binary supports --check before invoking it.
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                $helpOut = (& $st.SetupExe --help 2>&1) -join "`n"
                if ($helpOut -match '--check') {
                    Write-Host "--- Deep check via victory-setup --check ---" -ForegroundColor Cyan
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

    # Resolve GameDir (CLI parameter > env var / .victory-paths.json).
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

    # Default work root for sites, caches, logs, and storage when individual VICTORY_* vars are unset.
    if ([string]::IsNullOrWhiteSpace($WorkDir)) {
        $WorkDir = Join-Path $RepoRoot ".victory-work"
    }

    $paths = @{
        "VICTORY_GAME"         = $GameDir
        "VICTORY_SITES"        = $(if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_SITES)) { $env:VICTORY_SITES } else { Join-Path $WorkDir "sites" })
        "VICTORY_CACHE"        = $(if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_CACHE)) { $env:VICTORY_CACHE } else { Join-Path $WorkDir "cache" })
        "VICTORY_ENGINE_CACHE" = $(if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_ENGINE_CACHE)) { $env:VICTORY_ENGINE_CACHE } else { Join-Path $WorkDir "engine-cache" })
        "VICTORY_LOGS"         = $(if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_LOGS)) { $env:VICTORY_LOGS } else { Join-Path $WorkDir "logs" })
        "VICTORY_STORAGE"      = $(if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_STORAGE)) { $env:VICTORY_STORAGE } else { Join-Path $WorkDir "storage" })
    }
    if (-not [string]::IsNullOrWhiteSpace($ExePath)) {
        $paths["VICTORY_EXE"] = $ExePath
    } elseif (-not [string]::IsNullOrWhiteSpace($env:VICTORY_EXE)) {
        $paths["VICTORY_EXE"] = $env:VICTORY_EXE
    }
    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_MODS)) {
        $paths["VICTORY_MODS"] = $env:VICTORY_MODS
    }

    foreach ($k in $paths.Keys) {
        [Environment]::SetEnvironmentVariable($k, $paths[$k], "Process")
    }
    foreach ($dirKey in @("VICTORY_SITES", "VICTORY_CACHE", "VICTORY_ENGINE_CACHE", "VICTORY_LOGS", "VICTORY_STORAGE")) {
        New-Item -ItemType Directory -Force -Path $paths[$dirKey] | Out-Null
    }

    $savedCfg = Save-VictoryPaths -RepoRoot $RepoRoot -Paths $paths
    Write-Host "Saved local paths -> $savedCfg" -ForegroundColor Cyan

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

    # Step B: Generate VICTORY_SITES (all 6 files).
    if ($ForceSites -or -not $st.SitesOk) {
        Write-Host "[Step 1/3] Generating VICTORY_SITES (please wait, ~20s)..." -ForegroundColor White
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
        Write-Host "[Step 1/3] VICTORY_SITES already complete (use -ForceSites to regenerate)." -ForegroundColor Green
    }

    # Step C: Build victory-native and victory-setup so we can check if the engine cache is stale.
    Write-Host "[Step 2/3] Building victory-native and victory-setup ($Profile)..." -ForegroundColor White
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

    # Detect stale or missing engine shader cache using victory-setup --check (never launches the title).
    $setupExe = Join-Path $RepoRoot "target\$Profile\victory-setup.exe"
    $checkOut = ""
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $checkOut = (& $setupExe --check --no-popup 2>&1) -join "`n"
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $cacheStale = $checkOut -match '\[STALE\]'
    $cacheMissing = (-not $st.EngineOk) -or (-not $st.ExtractOk) -or ($checkOut -match '\[MISSING\]\s+Step 4:')

    # Step D: Build offline shader cache (unless -SkipCache).
    if ($SkipCache) {
        Write-Host "[Step 3/3] Skipped offline shader cache (-SkipCache)." -ForegroundColor Yellow
    } elseif ($ForceCache -or $cacheMissing) {
        if (-not $st.DxcOk) {
            throw "Windows SDK dxcompiler.dll / dxil.dll not found. Install the Windows 10/11 SDK (or set VICTORY_DXC / VICTORY_DXIL) and re-run .\scripts\setup.ps1."
        }
        $reason = if ($ForceCache) { "-ForceCache" } else { "cache not built yet" }
        Write-Host "[Step 3/3] Building offline shader cache ($reason — please wait, this takes a few minutes)..." -ForegroundColor White
        $cacheArgs = @{
            Profile        = $Profile
            GameDir        = $paths["VICTORY_GAME"]
            SitesDir       = $paths["VICTORY_SITES"]
            CacheDir       = $paths["VICTORY_CACHE"]
            EngineCacheDir = $paths["VICTORY_ENGINE_CACHE"]
            MaxWave        = $MaxWave
            Rdna           = $Rdna
        }
        if ($RtFastMiss) { $cacheArgs["RtFastMiss"] = $true }
        if ($Threads -gt 0) { $cacheArgs["Threads"] = $Threads }
        if ($Offline) { $cacheArgs["Offline"] = $true }
        if ($NoPopups) { $cacheArgs["NoPopups"] = $true }
        & (Join-Path $PSScriptRoot "build-cache.ps1") @cacheArgs
    } elseif ($cacheStale) {
        Write-Host "[Step 3/3] Existing offline shader cache was built from an older crates/xlate revision (pass -ForceCache or run .\scripts\build-cache.ps1 -RtFastMiss to rebuild)." -ForegroundColor Yellow
    } else {
        Write-Host "[Step 3/3] Offline shader cache already up to date (use -ForceCache to rebuild)." -ForegroundColor Green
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
