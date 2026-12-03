<#
.SYNOPSIS
Clean-room launcher for victory-native-amd with preflight checks and AMD-tested defaults.

.DESCRIPTION
Validates external paths, free system commit memory (>= 24 GB recommended), exclusive engine shader cache
(`runtime=native-runtime-amd`), and optional Agility SDK DLL staging; builds `victory-native-amd` (unless
-NoBuild); optionally warms recorded pipelines via scripts\prebuild.ps1; and launches the runner.

.EXAMPLE
.\scripts\run.ps1 -Name test1 -Profile diag

.EXAMPLE
.\scripts\run.ps1 -Name rt_1080 -Profile release -Seconds 150

.EXAMPLE
.\scripts\run.ps1 -Name fastmiss_1440 -Profile release -Output 1440 -RtOff:`$true
#>
[CmdletBinding()]
param(
    [string]$Name = "",

    [ValidateSet("diag", "release")]
    [string]$Profile = "diag",

    [int]$Seconds = 0,
    [int]$Output = 1080,
    # Target frame rate override (VICTORY_FPS): "" = stock 30 fps, "60", "120", or "0"/"unlocked".
    [string]$Fps = "",
    # Swap-chain VSync override (VICTORY_VSYNC): "" = auto (VRR/tearing when VICTORY_FPS is set, VSync at stock 30), "0" = tearing/VRR, "1" = strict VSync.
    [ValidateSet("", "auto", "0", "1")]
    [string]$Vsync = "",

    [bool]$MemPoolInPc = $false,
    [bool]$AreaShared = $true,
    [bool]$RtOff = $false,
    [bool]$Sound = $true,
    [bool]$TrimCardResults = $true,
    # Card-heap moves for buffers only the GPU uses (VICTORY_OWNERSHIP_O3). "0" turns them off.
    [string]$OwnershipO3 = "b,c",
    # Working-set trim for streamed graphics pages and parked processor-window spans (VICTORY_POOL_RELEASE). "0" turns it off.
    [string]$PoolRelease = "trim",
    # On-demand slab size in MiB when opening large PC-memory pools as Direct3D 12 heaps (VICTORY_OPENED_SLAB_MB). 0 opens whole regions.
    [int]$OpenedSlabMb = 2,
    # Thread affinity mode for game cores (VICTORY_CPU_AFFINITY): smt uses all logical threads, core pins 1 per physical core, none skips pinning.
    [ValidateSet("smt", "core", "none")]
    [string]$CpuAffinity = "smt",

    [string]$EngineCacheDir = "",
    [string]$FsrDll = "",
    [string]$PrebuildDir = "",
    [string]$DriverFaultsFile = "",
    [string[]]$GameArgs = @(),
    [hashtable]$ExtraEnv = @{},

    [switch]$D3dDebug,
    [switch]$Fsr,
    [switch]$GameRenderScale,
    [switch]$AllowShaderOverrides,
    [switch]$NoBuild,
    [switch]$NoPopups,
    [switch]$Offline,
    [switch]$SkipCommitCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot "_common.ps1")
$null = Import-VictoryPaths -RepoRoot $RepoRoot

if ([string]::IsNullOrWhiteSpace($Name)) {
    $Name = "local-" + (Get-Date -Format "yyyyMMdd-HHmmss")
}

# Refuse concurrent runs.
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^victory-native' }
if ($running) {
    throw "Another victory-native process is already running (PID $($running[0].Id))."
}

# Validate required external environment variables.
$missing = @()
foreach ($v in @("VICTORY_GAME", "VICTORY_SITES", "VICTORY_CACHE", "VICTORY_ENGINE_CACHE", "VICTORY_LOGS", "VICTORY_STORAGE")) {
    $val = [Environment]::GetEnvironmentVariable($v)
    if ([string]::IsNullOrWhiteSpace($val)) { $missing += $v }
}
if ($missing.Count -gt 0) {
    throw "Missing required path(s): $($missing -join ', '). Run .\scripts\setup.ps1 -GameDir `"<path to your game dump>`" first (see SETUP.md)."
}

if (-not (Test-Path $env:VICTORY_GAME)) { throw "VICTORY_GAME does not exist: $($env:VICTORY_GAME)" }
if (-not (Test-Path $env:VICTORY_SITES)) {
    throw "VICTORY_SITES does not exist: $($env:VICTORY_SITES). Run .\scripts\setup.ps1 (or .\scripts\setup-sites.ps1) first."
}
foreach ($reqSite in @("shader.pack.txt", "gfx.patches.txt", "mem.patches.txt", "gfx.sites.txt", "mem.sites.txt", "stream.bcpack.bin")) {
    $sitePath = Join-Path $env:VICTORY_SITES $reqSite
    if (-not (Test-Path $sitePath)) {
        if ($reqSite -eq "stream.bcpack.bin") {
            throw "Required BCPack table missing at $sitePath. Place your own copy of stream.bcpack.bin in $($env:VICTORY_SITES) before launching."
        }
        throw "Required site file missing at $sitePath. Run .\scripts\setup-sites.ps1 (or .\scripts\setup.ps1) first."
    }
}

$nativeRt = (-not $RtOff)
$activeEngineCache = if (-not [string]::IsNullOrWhiteSpace($EngineCacheDir)) {
    $EngineCacheDir
} elseif ($nativeRt -and [string]::IsNullOrWhiteSpace($env:VICTORY_AMD_ENGINE_CACHE)) {
    Get-VictoryRtEngineCacheDir -EngineCacheDir $env:VICTORY_ENGINE_CACHE
} else {
    $env:VICTORY_ENGINE_CACHE
}

$gpu = Get-VictoryGpuTarget -RepoRoot $RepoRoot -Profile $Profile
if (-not [string]::IsNullOrWhiteSpace($gpu.MissingFeatures)) {
    throw "Active GPU '$($gpu.Name)' is missing required Direct3D 12 feature(s): $($gpu.MissingFeatures)."
}

$cacheFix = Get-VictoryCacheRebuildHint -Gpu $gpu -NativeRt:$nativeRt
$engineIndex = Join-Path $activeEngineCache "shader\index.tsv"
if (-not (Test-Path $engineIndex)) {
    if ($nativeRt) {
        throw "Hardware RT engine shader cache not found at $engineIndex. Build it once with: $cacheFix (or pass -RtOff:`$true to use the fast-miss cache)."
    }
    throw "Engine shader cache not found at $engineIndex. Run $cacheFix (or .\scripts\setup.ps1) first."
}
$engineMarker = [string](Get-Content -Path $engineIndex -TotalCount 1 -ErrorAction SilentlyContinue)
if (-not ($engineMarker -match ("(^|\t)runtime=" + [regex]::Escape($script:VictoryRuntimeId) + "(\t|$)"))) {
    throw "Incompatible shader cache at $engineIndex (missing runtime=$($script:VictoryRuntimeId)). Shaders from previous Victory projects are not compatible — rebuild a fresh cache with: $cacheFix"
}
$enginePack = Join-Path $activeEngineCache "shader\shader.pack"
if ((Test-Path $enginePack) -and -not (Test-VictoryPackFooter -PackPath $enginePack)) {
    throw "Incompatible legacy shader.pack at $enginePack (expected VXAMDPK footer). Rebuild a fresh cache with: $cacheFix"
}
if ($nativeRt) {
    $isFastMiss = ($engineMarker -match '(?:^|\t)rt_fast_miss=1(?:\t|$)')
    $hasNativeRt = ($engineMarker -match '(?:^|\t)switches=[^\t]*VICTORY_NATIVE_RT=1')
    if ($isFastMiss -or -not $hasNativeRt) {
        throw "Shader cache at $engineIndex was not built for hardware ray tracing (marker: $engineMarker). Build the RT cache with: $cacheFix (or pass -RtOff:`$true to run without RT)."
    }
}

$resolvedFsrDll = $null
if (-not [string]::IsNullOrWhiteSpace($FsrDll)) {
    $resolvedFsrDll = $FsrDll
} elseif ($Fsr) {
    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_FSR_DLL)) {
        $resolvedFsrDll = $env:VICTORY_FSR_DLL
    } else {
        $defaultFsr = Join-Path $RepoRoot ".victory-work\fidelityfx\amd_fidelityfx_loader_dx12.dll"
        if (Test-Path $defaultFsr) {
            $resolvedFsrDll = $defaultFsr
        } else {
            throw "-Fsr requested, but PC FidelityFX loader DLL was not found at $defaultFsr. Stage amd_fidelityfx_loader_dx12.dll (+ sibling amd_fidelityfx_upscaler_dx12.dll) there or pass -FsrDll `"<path>`"."
        }
    }
}
if (-not [string]::IsNullOrWhiteSpace($resolvedFsrDll)) {
    if (-not (Test-Path $resolvedFsrDll)) {
        throw "FSR loader DLL does not exist: $resolvedFsrDll"
    }
    $gfxPatchesPath = Join-Path $env:VICTORY_SITES "gfx.patches.txt"
    if ((Test-Path $gfxPatchesPath) -and -not (Select-String -Path $gfxPatchesPath -Pattern '^gfx_fsr_select\b' -Quiet)) {
        Write-Warning "gfx.patches.txt is missing the opt-in gfx_fsr_select site; run .\scripts\setup-sites.ps1 so the title selects FSR on the default profile."
    }
}

$effectiveFps = if (-not [string]::IsNullOrWhiteSpace($Fps)) {
    $Fps
} elseif ($ExtraEnv.ContainsKey("VICTORY_FPS") -and -not [string]::IsNullOrWhiteSpace([string]$ExtraEnv["VICTORY_FPS"])) {
    [string]$ExtraEnv["VICTORY_FPS"]
} else {
    ""
}
if (-not [string]::IsNullOrWhiteSpace($effectiveFps)) {
    $gfxPatchesPath = Join-Path $env:VICTORY_SITES "gfx.patches.txt"
    if ((Test-Path $gfxPatchesPath) -and -not (Select-String -Path $gfxPatchesPath -Pattern '^gfx_fps_apply\b' -Quiet)) {
        Write-Warning "gfx.patches.txt is missing the opt-in gfx_fps_apply site; run .\scripts\setup-sites.ps1 so VICTORY_FPS updates the engine's live frame-rate limit and simulation timestep."
    }
}

$gpuMismatch = Test-VictoryCacheGpuMatch -Marker $engineMarker -Gpu $gpu
if (-not [string]::IsNullOrWhiteSpace($gpuMismatch)) {
    throw "Incompatible shader cache at $engineIndex ($gpuMismatch). Rebuild with: $cacheFix"
}
if (-not $PSBoundParameters.ContainsKey('MemPoolInPc') -and $gpu.LowVram) {
    $MemPoolInPc = $true
    Write-Host "GPU '$($gpu.Name)' has $($gpu.VramMb) MB dedicated VRAM (< 14 GB); defaulting VICTORY_MEM_POOL_IN_PC=1 for headroom (pass -MemPoolInPc:`$false to override)." -ForegroundColor Yellow
}
if (-not $PSBoundParameters.ContainsKey('OwnershipO3') -and $gpu.LowVram) {
    $OwnershipO3 = "0"
    Write-Host "GPU '$($gpu.Name)' has $($gpu.VramMb) MB dedicated VRAM (< 14 GB); defaulting VICTORY_OWNERSHIP_O3=0 for headroom (pass -OwnershipO3 'b,c' to override)." -ForegroundColor Yellow
}

if (-not $SkipCommitCheck) {
    $os = Get-CimInstance Win32_OperatingSystem
    $freeCommitGb = [int]($os.FreeVirtualMemory / 1MB)
    Write-Host "Free virtual commit at launch: ${freeCommitGb} GB"
    if ($freeCommitGb -lt 24) {
        throw "Under 24 GB free virtual commit (${freeCommitGb} GB). Increase the Windows page file or pass -SkipCommitCheck."
    }
}

New-Item -ItemType Directory -Force -Path $env:VICTORY_LOGS | Out-Null
New-Item -ItemType Directory -Force -Path $env:VICTORY_STORAGE | Out-Null

Push-Location $RepoRoot
try {
    if (-not $NoBuild) {
        $cargoArgs = @("build", "--profile", $Profile, "-p", "app", "--bin", $script:VictoryRunnerBin)
        if ($Offline) { $cargoArgs += "--offline" }
        Write-Host "Building $($script:VictoryRunnerBin) ($Profile)..."
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & cargo @cargoArgs
            if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }

    $exe = Join-Path $RepoRoot "target\$Profile\$($script:VictoryRunnerBin).exe"
    if (-not (Test-Path $exe)) { throw "Missing $exe" }

    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_AGILITY_SDK)) {
        $agilityDll = Join-Path $RepoRoot "target\$Profile\D3D12\D3D12Core.dll"
        if (-not (Test-Path $agilityDll)) {
            throw "VICTORY_AGILITY_SDK=$($env:VICTORY_AGILITY_SDK) is set, but $agilityDll is missing. Run .\scripts\setup-agility.ps1 -Profile $Profile first."
        }
    }

    $scopedPipeDir = Get-VictoryScopedPipelineDir -CacheDir $env:VICTORY_CACHE -EngineCacheDir $activeEngineCache
    if ([string]::IsNullOrWhiteSpace($DriverFaultsFile)) {
        $DriverFaultsFile = Join-Path $scopedPipeDir "driver-faults.txt"
    }

    if ([string]::IsNullOrWhiteSpace($PrebuildDir)) {
        $hasWarm = (Test-Path (Join-Path $scopedPipeDir "warm-marker.txt")) -or (Test-Path (Join-Path $scopedPipeDir "prebuild-made.txt"))
        $tsvCount = @(Get-ChildItem -Path $env:VICTORY_LOGS -Filter "*.pipelines.tsv" -ErrorAction SilentlyContinue).Count
        if (-not $hasWarm -and $tsvCount -gt 0) {
            $pbRt = if ($nativeRt) { " -NativeRt" } else { "" }
            Write-Host "Tip: found $tsvCount recorded *.pipelines.tsv list(s) with no warm pipeline cache yet for this shader cache. Run .\scripts\prebuild.ps1$pbRt -Profile $Profile to reduce shader stutter." -ForegroundColor Cyan
        }
    } else {
        $pbArgs = @{
            ListsDir = $PrebuildDir
            Profile = $Profile
            EngineCacheDir = $activeEngineCache
            DriverFaultsFile = $DriverFaultsFile
            NoBuild = $true
        }
        if ($NoPopups) { $pbArgs["NoPopups"] = $true }
        & (Join-Path $PSScriptRoot "prebuild.ps1") @pbArgs
    }

    $envMap = @{
        "VICTORY_RUN" = $Name
        "VICTORY_SHADERS" = "engine"
        "VICTORY_SHADER_OVERRIDES" = $(if ($AllowShaderOverrides) { "1" } else { "0" })
        "VICTORY_MISSING_PROGRAMS" = "skip"
        "VICTORY_STREAM_CONVERTER" = "0"
        "VICTORY_MEM_POOL_IN_PC" = $(if ($MemPoolInPc) { "1" } else { "0" })
        "VICTORY_AREA_SHARED" = $(if ($AreaShared) { "1" } else { "0" })
        "VICTORY_RT_OFF" = $(if ($RtOff) { "1" } else { "0" })
        "VICTORY_NATIVE_RT" = $(if ($nativeRt) { "1" } else { $null })
        "VICTORY_RT_SECOND" = $(if ($nativeRt) { "0" } else { $null })
        "VICTORY_ENGINE_CACHE" = $activeEngineCache
        "VICTORY_AMD_ENGINE_CACHE" = $activeEngineCache
        "VICTORY_SOUND" = $(if ($Sound) { "1" } else { "0" })
        "VICTORY_OUTPUT" = "$Output"
        "VICTORY_OUTPUT_RENDER" = $(if ($GameRenderScale) { "game" } else { $null })
        "VICTORY_FSR_DLL" = $resolvedFsrDll
        "VICTORY_OWNERSHIP_TRIM_CARD_RESULTS" = $(if ($TrimCardResults) { "1" } else { "0" })
        "VICTORY_OPENED_SLAB_MB" = "$OpenedSlabMb"
        "VICTORY_D3D_DEBUG" = $(if ($D3dDebug) { "1" } else { "0" })
        "VICTORY_CPU_AFFINITY" = $CpuAffinity
    }
    if (-not [string]::IsNullOrWhiteSpace($Fps)) {
        $envMap["VICTORY_FPS"] = $Fps
    }
    if (-not [string]::IsNullOrWhiteSpace($Vsync)) {
        $envMap["VICTORY_VSYNC"] = $Vsync
    }
    if (-not [string]::IsNullOrWhiteSpace($PoolRelease)) {
        $envMap["VICTORY_POOL_RELEASE"] = $PoolRelease
    }
    if (-not [string]::IsNullOrWhiteSpace($OwnershipO3)) {
        $envMap["VICTORY_OWNERSHIP_O3"] = $OwnershipO3
    }
    if ($Profile -eq "diag") {
        $envMap["VICTORY_UNWRITTEN"] = "continue"
        $envMap["VICTORY_LISTEN"] = "1"
    } else {
        $envMap["VICTORY_LISTEN"] = "0"
    }
    if ($NoPopups) {
        $envMap["VICTORY_NO_POPUPS"] = "1"
    }
    if (Test-Path $DriverFaultsFile) {
        $envMap["VICTORY_DRIVER_FAULTS"] = $DriverFaultsFile
    }
    foreach ($k in $ExtraEnv.Keys) {
        $envMap[$k] = [string]$ExtraEnv[$k]
    }

    $savedEnv = @{}
    foreach ($k in $envMap.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, $envMap[$k], "Process")
    }

    try {
        $rtLabel = if ($nativeRt) { "native" } else { "off" }
        $fsrLabel = if (-not [string]::IsNullOrWhiteSpace($resolvedFsrDll)) { "pc" } else { "shipped" }
        $fpsLabel = if (-not [string]::IsNullOrWhiteSpace($effectiveFps)) { $effectiveFps } else { "stock(30)" }
        Write-Host "Launching $exe (run=$Name, profile=$Profile, output=${Output}p, fps=$fpsLabel, rt=$rtLabel, fsr=$fsrLabel, cache=$activeEngineCache)..."
        $startParams = @{
            FilePath = $exe
            NoNewWindow = $true
            PassThru = $true
        }
        if ($GameArgs.Count -gt 0) {
            $startParams["ArgumentList"] = Format-Win32ArgList $GameArgs
        }
        $proc = Start-Process @startParams

        if ($Seconds -gt 0) {
            if (-not $proc.WaitForExit($Seconds * 1000)) {
                Write-Host "Run '$Name' reached ${Seconds}s limit; requesting clean shutdown..."
                $quitFile = Join-Path $env:VICTORY_LOGS "quit-now"
                try { Set-Content -Path $quitFile -Value "run.ps1 timeout" -NoNewline } catch {}
                if (-not $proc.WaitForExit(8000)) {
                    Write-Host "Run '$Name' did not exit within 8s after quit-now; forcing kill..."
                    try { $proc.Kill() } catch {}
                    $proc.WaitForExit(5000) | Out-Null
                }
            }
        } else {
            $proc.WaitForExit()
        }
        Write-Host "Run '$Name' exited with code $($proc.ExitCode). Log: $(Join-Path $env:VICTORY_LOGS "$Name.log")"
    } finally {
        foreach ($k in $savedEnv.Keys) {
            [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
        }
    }
} finally {
    Pop-Location
}
