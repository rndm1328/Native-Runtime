<#
.SYNOPSIS
Warms pipeline states / driver shader cache from recorded *.pipelines.tsv lists using victory-native --prebuild.

.DESCRIPTION
Runs `target\<Profile>\victory-native.exe --prebuild <ListsDir>` (matching the executable basename
used at runtime so AMD's exe-keyed driver shader cache stays warm for live runs) with profile parity.

Phase 1 runs parallel prebuild across CPU cores (skipping any program hashes already recorded in
-DriverFaultsFile). If the driver compiler crashes or times out in Phase 1 (unless -NoFallback),
Phase 2 runs a single-threaded fault-isolation loop (`VICTORY_PREBUILD_THREADS=1`) with a per-pipeline
hang watchdog, appends faulting/hanging stage hashes to -DriverFaultsFile, and continues until all
remaining pipelines finish.

.EXAMPLE
.\scripts\prebuild.ps1 -ListsDir D:\victory-logs -Profile release

.EXAMPLE
.\scripts\prebuild.ps1 -ListsDir D:\victory-prebuild-in -Profile diag -TimeoutSeconds 600
#>
[CmdletBinding()]
param(
    [string]$ListsDir = "",

    [ValidateSet("diag", "release")]
    [string]$Profile = "diag",

    [string]$CacheDir = $env:VICTORY_CACHE,
    [string]$EngineCacheDir = $env:VICTORY_ENGINE_CACHE,
    [string]$DriverFaultsFile = "",

    [int]$TimeoutSeconds = 600,
    [int]$StallSeconds = 120,
    [int]$MaxRounds = 60,
    [int]$Threads = 0,

    [switch]$NoBuild,
    [switch]$Offline,
    [switch]$NoFallback
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    throw "VICTORY_CACHE is not set. Pass -CacheDir or set `$env:VICTORY_CACHE."
}
if ([string]::IsNullOrWhiteSpace($EngineCacheDir)) {
    throw "VICTORY_ENGINE_CACHE is not set. Pass -EngineCacheDir or set `$env:VICTORY_ENGINE_CACHE."
}
if ([string]::IsNullOrWhiteSpace($ListsDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_LOGS)) {
        $ListsDir = $env:VICTORY_LOGS
    } else {
        throw "Pass -ListsDir <folder containing *.pipelines.tsv> or set `$env:VICTORY_LOGS."
    }
}
if (-not (Test-Path $ListsDir)) {
    throw "ListsDir does not exist: $ListsDir"
}
if ([string]::IsNullOrWhiteSpace($DriverFaultsFile)) {
    $DriverFaultsFile = Join-Path $CacheDir "driver-faults.txt"
}

$skipFile = [System.IO.Path]::ChangeExtension($DriverFaultsFile, ".skip")
$logDir = if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_LOGS)) { $env:VICTORY_LOGS } else { $CacheDir }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $DriverFaultsFile) | Out-Null
if (-not (Test-Path $DriverFaultsFile)) {
    New-Item -ItemType File -Force -Path $DriverFaultsFile | Out-Null
}

function Write-SkipFile {
    $hashes = Get-Content -Path $DriverFaultsFile -ErrorAction SilentlyContinue |
        ForEach-Object { ($_ -split "`t")[0].Trim() } |
        Where-Object { $_ -match '^[0-9a-fA-F]{32}$' } |
        Select-Object -Unique
    [System.IO.File]::WriteAllLines($skipFile, [string[]]$hashes)
}

Push-Location $RepoRoot
try {
    if (-not $NoBuild) {
        $cargoArgs = @("build", "--profile", $Profile, "-p", "app", "--bin", "victory-native")
        if ($Offline) { $cargoArgs += "--offline" }
        Write-Host "Building victory-native ($Profile)..."
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & cargo @cargoArgs
            if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }

    $exe = Join-Path $RepoRoot "target\$Profile\victory-native.exe"
    if (-not (Test-Path $exe)) { throw "Missing $exe" }

    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_AGILITY_SDK)) {
        $agilityDll = Join-Path $RepoRoot "target\$Profile\D3D12\D3D12Core.dll"
        if (-not (Test-Path $agilityDll)) {
            throw "VICTORY_AGILITY_SDK=$($env:VICTORY_AGILITY_SDK) is set, but $agilityDll is missing. Run .\scripts\setup-agility.ps1 -Profile $Profile first."
        }
    }

    # Prepare clean child environment (clear VICTORY_RUN so --prebuild never overwrites a run log).
    $prevRun = $env:VICTORY_RUN
    $prevShaders = $env:VICTORY_SHADERS
    $prevMissing = $env:VICTORY_MISSING_PROGRAMS
    $prevSkip = $env:VICTORY_PREBUILD_SKIP
    $prevThreads = $env:VICTORY_PREBUILD_THREADS
    try {
        Remove-Item Env:\VICTORY_RUN -ErrorAction SilentlyContinue
        $env:VICTORY_CACHE = $CacheDir
        $env:VICTORY_ENGINE_CACHE = $EngineCacheDir
        $env:VICTORY_SHADERS = "engine"
        $env:VICTORY_MISSING_PROGRAMS = "skip"
        $env:VICTORY_PREBUILD_SKIP = $skipFile
        if ($Threads -gt 0) {
            $env:VICTORY_PREBUILD_THREADS = "$Threads"
        } else {
            Remove-Item Env:\VICTORY_PREBUILD_THREADS -ErrorAction SilentlyContinue
        }

        Write-SkipFile
        $parallelLog = Join-Path $logDir "prebuild-$Profile-parallel.out"
        Write-Host "Phase 1: Parallel prebuild ($exe --prebuild $ListsDir, timeout ${TimeoutSeconds}s)..."
        $proc = Start-Process -FilePath $exe -ArgumentList @("--prebuild", $ListsDir) `
            -NoNewWindow -PassThru -RedirectStandardOutput $parallelLog -RedirectStandardError "$parallelLog.err"

        $exited = $proc.WaitForExit($TimeoutSeconds * 1000)
        if (-not $exited) {
            Write-Warning "Parallel prebuild timed out after ${TimeoutSeconds}s; stopping process."
            try { $proc.Kill() } catch {}
            $proc.WaitForExit(5000) | Out-Null
            $rc = 124
        } else {
            $rc = $proc.ExitCode
        }

        $combined = @()
        if (Test-Path $parallelLog) { $combined += Get-Content $parallelLog -ErrorAction SilentlyContinue }
        if (Test-Path "$parallelLog.err") { $combined += Get-Content "$parallelLog.err" -ErrorAction SilentlyContinue }
        $summary = $combined | Where-Object { $_ -match '^prebuild:|prebuild: built in' } | Select-Object -Last 6
        foreach ($line in $summary) { Write-Host "  $line" }

        if ($rc -eq 0) {
            Write-Host "Prebuild succeeded."
            return
        }

        if ($NoFallback) {
            throw "Parallel prebuild exited with code $rc (see $parallelLog and $parallelLog.err)."
        }

        Write-Warning "Parallel prebuild ended with code $rc. Entering Phase 2 single-threaded fault-isolation loop..."
        $env:VICTORY_PREBUILD_THREADS = "1"
        $singleLog = Join-Path $logDir "prebuild-$Profile-isolate.out"

        for ($round = 1; $round -le $MaxRounds; $round++) {
            Write-SkipFile
            $p = Start-Process -FilePath $exe -ArgumentList @("--prebuild", $ListsDir) `
                -NoNewWindow -PassThru -RedirectStandardOutput $singleLog -RedirectStandardError "$singleLog.err"

            $seen = ""
            $same = 0
            $kind = ""
            while (-not $p.HasExited) {
                Start-Sleep -Seconds 5
                $errLines = if (Test-Path "$singleLog.err") { Get-Content "$singleLog.err" -Tail 40 -ErrorAction SilentlyContinue } else { @() }
                $lastBuild = $errLines | Where-Object { $_ -match 'prebuild: building ' } | Select-Object -Last 1
                if ($lastBuild -eq $seen -and -not [string]::IsNullOrEmpty($lastBuild)) {
                    $same += 5
                } else {
                    $same = 0
                    $seen = $lastBuild
                }
                $doneLine = $errLines | Where-Object { $_ -match 'built in .*; ' } | Select-Object -Last 1
                if ($same -ge $StallSeconds -and [string]::IsNullOrEmpty($doneLine)) {
                    $kind = "timeout (${StallSeconds}s)"
                    try { $p.Kill() } catch {}
                    $p.WaitForExit(5000) | Out-Null
                    break
                }
            }

            $outLines = @()
            if (Test-Path $singleLog) { $outLines += Get-Content $singleLog -ErrorAction SilentlyContinue }
            if (Test-Path "$singleLog.err") { $outLines += Get-Content "$singleLog.err" -ErrorAction SilentlyContinue }

            if ($outLines | Where-Object { $_ -match '^prebuild: .* descriptions from' }) {
                $outLines | Where-Object { $_ -match '^prebuild:|^\s+(built|build|cache|library|seconds)' } | Select-Object -Last 6 | ForEach-Object { Write-Host "  $_" }
                $faultCount = @(Get-Content $DriverFaultsFile -ErrorAction SilentlyContinue | Where-Object { $_.Trim() -ne "" }).Count
                Write-Host "Prebuild finished after $round isolation round(s); recorded driver faults: $faultCount ($DriverFaultsFile)."
                return
            }

            if ([string]::IsNullOrEmpty($kind)) {
                $crash = ($outLines | Where-Object { $_ -match '^CRASH' } | Select-Object -First 1)
                $kind = if ($crash) { "crash: $($crash.Substring(0, [Math]::Min(90, $crash.Length)))" } else { "exit $($p.ExitCode)" }
            }

            $lastLine = $outLines | Where-Object { $_ -match 'prebuild: building ' } | Select-Object -Last 1
            $matches = [regex]::Matches([string]$lastLine, '(VS|PS|CS|GS|HS|DS|MS|AS):([0-9a-fA-F]{32})')
            if ($matches.Count -eq 0) {
                throw "Prebuild isolation round $round failed ($kind) with no building description named. Inspect $singleLog and $singleLog.err."
            }
            $pairText = ($matches | ForEach-Object { $_.Value }) -join " "
            foreach ($m in $matches) {
                $stage = $m.Groups[1].Value
                $hash = $m.Groups[2].Value.ToLowerInvariant()
                Add-Content -Path $DriverFaultsFile -Value "$hash`t$stage`t$kind`t$pairText"
            }
            Write-Host "Round ${round}: recorded driver fault ($kind) -> $pairText"
        }

        throw "Prebuild did not finish within $MaxRounds isolation rounds."
    } finally {
        if ($null -ne $prevRun) { $env:VICTORY_RUN = $prevRun } else { Remove-Item Env:\VICTORY_RUN -ErrorAction SilentlyContinue }
        if ($null -ne $prevShaders) { $env:VICTORY_SHADERS = $prevShaders } else { Remove-Item Env:\VICTORY_SHADERS -ErrorAction SilentlyContinue }
        if ($null -ne $prevMissing) { $env:VICTORY_MISSING_PROGRAMS = $prevMissing } else { Remove-Item Env:\VICTORY_MISSING_PROGRAMS -ErrorAction SilentlyContinue }
        if ($null -ne $prevSkip) { $env:VICTORY_PREBUILD_SKIP = $prevSkip } else { Remove-Item Env:\VICTORY_PREBUILD_SKIP -ErrorAction SilentlyContinue }
        if ($null -ne $prevThreads) { $env:VICTORY_PREBUILD_THREADS = $prevThreads } else { Remove-Item Env:\VICTORY_PREBUILD_THREADS -ErrorAction SilentlyContinue }
    }
} finally {
    Pop-Location
}
