<#
.SYNOPSIS
Builds the exclusive `native-runtime-amd` offline shader caches required by victory-native-amd and --prebuild.

.DESCRIPTION
Runs the complete offline shader workflow in order:
  1. Builds `shader-tool` and `xlate` (release profile by default for build speed).
  2. Runs `shader-tool extract` -> <VICTORY_CACHE>\shader\{entry0.bin, index.tsv, ...} (skipped if already present unless -ForceExtract).
  3. Runs `shader-tool containers` -> <VICTORY_CACHE>\shader\containers\*.dxbc (needed by --prebuild; skipped if present unless -ForceExtract).
  4. Runs `xlate build` -> <VICTORY_ENGINE_CACHE>\shader\ (port_cbv=1 by default).
  5. Runs `xlate pack` -> <VICTORY_ENGINE_CACHE>\shader\shader.pack (unless -NoPack).

Required paths may be supplied via parameters or environment variables:
  VICTORY_GAME, VICTORY_SITES, VICTORY_CACHE, VICTORY_ENGINE_CACHE.
Optional: VICTORY_DXC / VICTORY_DXIL (auto-discovers the newest Windows SDK if unset).

.EXAMPLE
.\scripts\build-cache.ps1 -NativeRt

.EXAMPLE
.\scripts\build-cache.ps1 -RtFastMiss

.EXAMPLE
.\scripts\build-cache.ps1 -MaxWave 32 -Rdna:`$false -RtFastMiss -Threads 12
#>
[CmdletBinding()]
param(
    [ValidateSet("diag", "release")]
    [string]$Profile = "release",

    [string]$GameDir = $env:VICTORY_GAME,
    [string]$SitesDir = $env:VICTORY_SITES,
    [string]$CacheDir = $env:VICTORY_CACHE,
    [string]$EngineCacheDir = $env:VICTORY_ENGINE_CACHE,

    [int]$Threads = 0,
    [ValidateSet(0, 32, 64)]
    [int]$MaxWave = 0,
    [Nullable[bool]]$Rdna = $null,
    [switch]$NativeRt,
    [switch]$RtFastMiss,
    [switch]$NoPortCbv,
    [switch]$ForceExtract,
    [switch]$NoPack,
    [switch]$NoBuild,
    [switch]$NoPopups,
    [switch]$Offline
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($NativeRt -and $RtFastMiss) {
    throw "Cannot specify both -NativeRt and -RtFastMiss."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot "_common.ps1")
$null = Import-VictoryPaths -RepoRoot $RepoRoot

if ([string]::IsNullOrWhiteSpace($GameDir)) { $GameDir = $env:VICTORY_GAME }
if ([string]::IsNullOrWhiteSpace($SitesDir)) { $SitesDir = $env:VICTORY_SITES }
if ([string]::IsNullOrWhiteSpace($CacheDir)) { $CacheDir = $env:VICTORY_CACHE }
if ([string]::IsNullOrWhiteSpace($EngineCacheDir)) { $EngineCacheDir = $env:VICTORY_ENGINE_CACHE }
if ($NativeRt -and -not $PSBoundParameters.ContainsKey('EngineCacheDir') -and -not [string]::IsNullOrWhiteSpace($EngineCacheDir)) {
    $EngineCacheDir = Get-VictoryRtEngineCacheDir -EngineCacheDir $EngineCacheDir
}

function Require-PathVar {
    param([string]$Value, [string]$Name, [switch]$MustExist)
    if ([string]::IsNullOrWhiteSpace($Value)) {
        throw "$Name is not set. Run .\scripts\setup.ps1 -GameDir `"<path>`" or set `$env:$Name."
    }
    if ($MustExist -and -not (Test-Path $Value)) {
        throw "$Name path does not exist: $Value (run .\scripts\setup.ps1 to configure and generate missing files)."
    }
    return $Value
}

$GameDir = Require-PathVar -Value $GameDir -Name "VICTORY_GAME" -MustExist
$SitesDir = Require-PathVar -Value $SitesDir -Name "VICTORY_SITES" -MustExist
$CacheDir = Require-PathVar -Value $CacheDir -Name "VICTORY_CACHE"
$EngineCacheDir = Require-PathVar -Value $EngineCacheDir -Name "VICTORY_ENGINE_CACHE"

$rpf = Join-Path $GameDir "shaders.rpf"
if (-not (Test-Path $rpf)) {
    throw "shaders.rpf not found in VICTORY_GAME ($GameDir)."
}
$packSites = Join-Path $SitesDir "shader.pack.txt"
if (-not (Test-Path $packSites)) {
    throw "shader.pack.txt not found in VICTORY_SITES ($SitesDir). Run .\scripts\setup-sites.ps1 first to generate VICTORY_SITES from your own dump."
}

if ($Threads -le 0) {
    $Threads = [Math]::Max(2, [Environment]::ProcessorCount - 2)
}

$gpu = Get-VictoryGpuTarget -RepoRoot $RepoRoot -Profile $Profile
$resolvedMaxWave = if ($MaxWave -gt 0) { $MaxWave } else { $gpu.RecommendedMaxWave }
$resolvedRdna = if ($null -ne $Rdna) { [bool]$Rdna } else { [bool]$gpu.RecommendedRdna }
$modeDesc = if ($resolvedRdna) { "--max-wave $resolvedMaxWave --rdna" } else { "--max-wave $resolvedMaxWave (portable SM 6.6)" }
Write-Host "Target GPU: $($gpu.Name) [$($gpu.Vendor), $($gpu.Source)] -> $modeDesc" -ForegroundColor Cyan
if ($resolvedMaxWave -gt $gpu.WaveMax) {
    Write-Warning "Requested -MaxWave $resolvedMaxWave exceeds $($gpu.Name)'s max wave size ($($gpu.WaveMax)). This cache will be rejected at runtime on this GPU."
}
if ($resolvedRdna -and -not $gpu.IsAmd) {
    Write-Warning "Requested -Rdna:`$true on $($gpu.Vendor) GPU ($($gpu.Name)). AMD RDNA shader intrinsics will be rejected at runtime on non-AMD GPUs."
}

$env:VICTORY_GAME = $GameDir
$env:VICTORY_SITES = $SitesDir
$env:VICTORY_CACHE = $CacheDir
$env:VICTORY_ENGINE_CACHE = $EngineCacheDir
if ($NoPortCbv) {
    $env:VICTORY_PORT_CBV = "0"
} else {
    $env:VICTORY_PORT_CBV = "1"
}

function Invoke-Native {
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [Parameter(Mandatory)][string[]]$Arguments,
        [Parameter(Mandatory)][string]$ErrorMessage
    )
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $FilePath @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$ErrorMessage (exit code $LASTEXITCODE)"
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

$prevNoPopups = $env:VICTORY_NO_POPUPS
$prevNativeRt = $env:VICTORY_NATIVE_RT
$prevRtSecond = $env:VICTORY_RT_SECOND
$prevRtFastMiss = $env:VICTORY_RT_FAST_MISS
$prevAmdEngine = $env:VICTORY_AMD_ENGINE_CACHE
if ($NoPopups) { $env:VICTORY_NO_POPUPS = "1" }
$env:VICTORY_AMD_ENGINE_CACHE = $EngineCacheDir
if ($NativeRt) {
    $env:VICTORY_NATIVE_RT = "1"
    $env:VICTORY_RT_SECOND = "0"
    Remove-Item Env:\VICTORY_RT_FAST_MISS -ErrorAction SilentlyContinue
    Write-Host "RT shader mode: native inline RayQuery (VICTORY_NATIVE_RT=1, VICTORY_RT_SECOND=0) -> $EngineCacheDir" -ForegroundColor Cyan
} else {
    Remove-Item Env:\VICTORY_NATIVE_RT -ErrorAction SilentlyContinue
    Remove-Item Env:\VICTORY_RT_SECOND -ErrorAction SilentlyContinue
}

Push-Location $RepoRoot
try {
    if (-not $NoBuild) {
        $cargoArgs = @("build", "--profile", $Profile, "-p", "shader", "--bin", "shader-tool", "-p", "xlate", "--bin", "xlate")
        if ($Offline) { $cargoArgs += "--offline" }
        Write-Host "Building shader-tool and xlate ($Profile)..."
        Invoke-Native -FilePath "cargo" -Arguments $cargoArgs -ErrorMessage "cargo build failed"
    }

    $shaderTool = Join-Path $RepoRoot "target\$Profile\shader-tool.exe"
    $xlateBin = Join-Path $RepoRoot "target\$Profile\xlate.exe"
    if (-not (Test-Path $shaderTool)) { throw "Missing $shaderTool" }
    if (-not (Test-Path $xlateBin)) { throw "Missing $xlateBin" }

    $nativeShaderDir = Join-Path $CacheDir "shader"
    $entry0 = Join-Path $nativeShaderDir "entry0.bin"
    $nativeIndex = Join-Path $nativeShaderDir "index.tsv"
    if ($ForceExtract -or -not (Test-Path $entry0) -or -not (Test-Path $nativeIndex)) {
        Write-Host "Step 1/4: Extracting shader store (shader-tool extract) -> $nativeShaderDir"
        Invoke-Native -FilePath $shaderTool -Arguments @("extract") -ErrorMessage "shader-tool extract failed"
    } else {
        Write-Host "Step 1/4: Native shader store already extracted at $nativeShaderDir (use -ForceExtract to redo)"
    }

    $containersDir = Join-Path $nativeShaderDir "containers"
    $hasContainers = (Test-Path $containersDir) -and (@(Get-ChildItem -Path $containersDir -Filter "*.dxbc" -ErrorAction SilentlyContinue | Select-Object -First 1).Count -gt 0)
    if ($ForceExtract -or -not $hasContainers) {
        $reportPath = Join-Path $nativeShaderDir "containers-report.md"
        Write-Host "Step 2/4: Extracting raw containers for --prebuild (shader-tool containers) -> $containersDir"
        Invoke-Native -FilePath $shaderTool -Arguments @("containers", $reportPath) -ErrorMessage "shader-tool containers failed"
    } else {
        Write-Host "Step 2/4: Raw containers already present at $containersDir (use -ForceExtract to redo)"
    }

    $engineOut = Join-Path $EngineCacheDir "shader"
    New-Item -ItemType Directory -Force -Path $engineOut | Out-Null

    $xlateArgs = @("build", $rpf, "--out", $engineOut, "--threads", "$Threads", "--max-wave", "$resolvedMaxWave")
    if ($resolvedRdna) { $xlateArgs += "--rdna" }
    if ($RtFastMiss) { $xlateArgs += "--rt-fast-miss" }
    if ($NoPortCbv) { $xlateArgs += "--no-port-cbv" }

    Write-Host "Step 3/4: Translating shader archive: xlate $($xlateArgs -join ' ')"
    Invoke-Native -FilePath $xlateBin -Arguments $xlateArgs -ErrorMessage "xlate build failed (inspect $(Join-Path $engineOut 'misses.tsv'))"

    if (-not $NoPack) {
        Write-Host "Step 4/4: Packing engine cache -> $(Join-Path $engineOut 'shader.pack')"
        Invoke-Native -FilePath $xlateBin -Arguments @("pack", $engineOut) -ErrorMessage "xlate pack failed"
    } else {
        Write-Host "Step 4/4: Skipped xlate pack (-NoPack)"
    }

    $marker = Get-Content -Path (Join-Path $engineOut "index.tsv") -TotalCount 1
    Write-Host ""
    Write-Host "Engine shader cache ready: $engineOut"
    Write-Host "Marker: $marker"
} finally {
    if ($null -ne $prevNoPopups) { $env:VICTORY_NO_POPUPS = $prevNoPopups } else { Remove-Item Env:\VICTORY_NO_POPUPS -ErrorAction SilentlyContinue }
    if ($null -ne $prevNativeRt) { $env:VICTORY_NATIVE_RT = $prevNativeRt } else { Remove-Item Env:\VICTORY_NATIVE_RT -ErrorAction SilentlyContinue }
    if ($null -ne $prevRtSecond) { $env:VICTORY_RT_SECOND = $prevRtSecond } else { Remove-Item Env:\VICTORY_RT_SECOND -ErrorAction SilentlyContinue }
    if ($null -ne $prevRtFastMiss) { $env:VICTORY_RT_FAST_MISS = $prevRtFastMiss } else { Remove-Item Env:\VICTORY_RT_FAST_MISS -ErrorAction SilentlyContinue }
    if ($null -ne $prevAmdEngine) { $env:VICTORY_AMD_ENGINE_CACHE = $prevAmdEngine } else { Remove-Item Env:\VICTORY_AMD_ENGINE_CACHE -ErrorAction SilentlyContinue }
    Pop-Location
}
