<#
.SYNOPSIS
Warms pipeline states / driver shader cache from recorded *.pipelines.tsv lists using victory-native-amd --prebuild.

.DESCRIPTION
Runs `target\<Profile>\victory-native-amd.exe --prebuild <ListsDir>` (matching the exclusive executable
basename used at runtime so AMD's exe-keyed driver shader cache stays warm and isolated from legacy
victory-native.exe installs) with profile parity.

Phase 1 runs parallel prebuild across CPU cores (skipping any program hashes already recorded in
-DriverFaultsFile). If the driver compiler crashes or times out in Phase 1 (unless -NoFallback),
Phase 2 runs a single-threaded fault-isolation loop (`VICTORY_PREBUILD_THREADS=1`) with a per-pipeline
hang watchdog, appends faulting/hanging stage hashes to -DriverFaultsFile (retrying `device removed`
exits once in isolation via `VICTORY_PREBUILD_ONLY` first so transient TDRs are not blacklisted), and
continues until all remaining pipelines finish.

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

    [int]$TimeoutSeconds = 900,
    [int]$StallSeconds = 120,
    [int]$MaxRounds = 60,
    [int]$Threads = 0,

    [switch]$NativeRt,
    [switch]$NoBuild,
    [switch]$NoPopups,
    [switch]$Offline,
    [switch]$NoFallback
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot "_common.ps1")
$null = Import-VictoryPaths -RepoRoot $RepoRoot

if ([string]::IsNullOrWhiteSpace($CacheDir)) { $CacheDir = $env:VICTORY_CACHE }
if ([string]::IsNullOrWhiteSpace($EngineCacheDir)) { $EngineCacheDir = $env:VICTORY_ENGINE_CACHE }
if ($NativeRt -and -not $PSBoundParameters.ContainsKey('EngineCacheDir') -and -not [string]::IsNullOrWhiteSpace($EngineCacheDir)) {
    $EngineCacheDir = Get-VictoryRtEngineCacheDir -EngineCacheDir $EngineCacheDir
}

if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    throw 'VICTORY_CACHE is not set. Run .\scripts\setup.ps1 -GameDir "<path>" or set $env:VICTORY_CACHE.'
}
if ([string]::IsNullOrWhiteSpace($EngineCacheDir)) {
    throw 'VICTORY_ENGINE_CACHE is not set. Run .\scripts\setup.ps1 -GameDir "<path>" or set $env:VICTORY_ENGINE_CACHE.'
}

$gpu = Get-VictoryGpuTarget -RepoRoot $RepoRoot -Profile $Profile
if (-not [string]::IsNullOrWhiteSpace($gpu.MissingFeatures)) {
    throw "Active GPU '$($gpu.Name)' is missing required Direct3D 12 feature(s): $($gpu.MissingFeatures)."
}
$engineIndex = Join-Path $EngineCacheDir "shader\index.tsv"
if (-not (Test-Path $engineIndex)) {
    throw "Engine shader cache not found at $engineIndex. Run $(Get-VictoryCacheRebuildHint -Gpu $gpu -NativeRt:$NativeRt) first."
}
$engineMarker = [string](Get-Content -Path $engineIndex -TotalCount 1 -ErrorAction SilentlyContinue)
if (-not ($engineMarker -match ("(^|\t)runtime=" + [regex]::Escape($script:VictoryRuntimeId) + "(\t|$)"))) {
    throw "Incompatible shader cache at $engineIndex (missing runtime=$($script:VictoryRuntimeId)). Rebuild with: $(Get-VictoryCacheRebuildHint -Gpu $gpu -NativeRt:$NativeRt)"
}
$gpuMismatch = Test-VictoryCacheGpuMatch -Marker $engineMarker -Gpu $gpu
if (-not [string]::IsNullOrWhiteSpace($gpuMismatch)) {
    throw "Incompatible shader cache at $engineIndex ($gpuMismatch). Rebuild with: $(Get-VictoryCacheRebuildHint -Gpu $gpu -NativeRt:$NativeRt)"
}
if (-not $PSBoundParameters.ContainsKey('TimeoutSeconds') -and -not $gpu.IsAmd) {
    $TimeoutSeconds = 1800
    Write-Host "Non-AMD GPU ($($gpu.Name)) uses serialized ID3D12PipelineLibrary1; raising default Phase 1 timeout to ${TimeoutSeconds}s (pass -TimeoutSeconds to override)." -ForegroundColor Cyan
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
$foundLists = @(Get-ChildItem -Path $ListsDir -Filter "*.pipelines.tsv" -ErrorAction SilentlyContinue)
if ($foundLists.Count -eq 0 -and -not (Test-Path -PathType Leaf $ListsDir)) {
    Write-Host "No *.pipelines.tsv files found in $ListsDir yet." -ForegroundColor Yellow
    Write-Host "Run the title once first (.\scripts\run.ps1) so it records pipeline lists, then re-run .\scripts\prebuild.ps1." -ForegroundColor Gray
    return
}
if ([string]::IsNullOrWhiteSpace($DriverFaultsFile)) {
    $scopedPipeDir = Get-VictoryScopedPipelineDir -CacheDir $CacheDir -EngineCacheDir $EngineCacheDir
    $DriverFaultsFile = Join-Path $scopedPipeDir "driver-faults.txt"
}

$skipFile = [System.IO.Path]::ChangeExtension($DriverFaultsFile, ".skip")
$logDir = if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_LOGS)) { $env:VICTORY_LOGS } else { $CacheDir }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $DriverFaultsFile) | Out-Null
if (-not (Test-Path $DriverFaultsFile)) {
    New-Item -ItemType File -Force -Path $DriverFaultsFile | Out-Null
}

function Write-SkipFile {
    $hashes = @(Get-Content -Path $DriverFaultsFile -ErrorAction SilentlyContinue |
        ForEach-Object { ($_ -split "`t")[0].Trim() } |
        Where-Object { $_ -match '^[0-9a-fA-F]{32}$' } |
        Select-Object -Unique)
    [System.IO.File]::WriteAllLines($skipFile, [string[]]$hashes)
}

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

    # Prepare clean child environment (clear VICTORY_RUN so --prebuild never overwrites a run log).
    $prevRun = $env:VICTORY_RUN
    $prevShaders = $env:VICTORY_SHADERS
    $prevMissing = $env:VICTORY_MISSING_PROGRAMS
    $prevSkip = $env:VICTORY_PREBUILD_SKIP
    $prevOnly = $env:VICTORY_PREBUILD_ONLY
    $prevThreads = $env:VICTORY_PREBUILD_THREADS
    $prevNoPopups = $env:VICTORY_NO_POPUPS
    $prevCache = $env:VICTORY_CACHE
    $prevAmdCache = $env:VICTORY_AMD_CACHE
    $prevEngine = $env:VICTORY_ENGINE_CACHE
    $prevAmdEngine = $env:VICTORY_AMD_ENGINE_CACHE
    $prevNativeRt = $env:VICTORY_NATIVE_RT
    $prevRtSecond = $env:VICTORY_RT_SECOND
    try {
        Remove-Item Env:\VICTORY_RUN -ErrorAction SilentlyContinue
        Remove-Item Env:\VICTORY_PREBUILD_ONLY -ErrorAction SilentlyContinue
        if ($NoPopups) { $env:VICTORY_NO_POPUPS = "1" }
        $env:VICTORY_CACHE = $CacheDir
        $env:VICTORY_AMD_CACHE = $CacheDir
        $env:VICTORY_ENGINE_CACHE = $EngineCacheDir
        $env:VICTORY_AMD_ENGINE_CACHE = $EngineCacheDir
        if ($engineMarker -match '(?:^|\t)switches=[^\t]*VICTORY_NATIVE_RT=1') {
            $env:VICTORY_NATIVE_RT = "1"
            $env:VICTORY_RT_SECOND = "0"
        } else {
            Remove-Item Env:\VICTORY_NATIVE_RT -ErrorAction SilentlyContinue
            Remove-Item Env:\VICTORY_RT_SECOND -ErrorAction SilentlyContinue
        }
        $env:VICTORY_SHADERS = "engine"
        $env:VICTORY_MISSING_PROGRAMS = "skip"
        $env:VICTORY_PREBUILD_SKIP = $skipFile
        if ($Threads -gt 0) {
            $env:VICTORY_PREBUILD_THREADS = "$Threads"
        } else {
            Remove-Item Env:\VICTORY_PREBUILD_THREADS -ErrorAction SilentlyContinue
        }

        Write-SkipFile
        $prebuildArgs = Format-Win32ArgList @("--prebuild", $ListsDir)
        $parallelLog = Join-Path $logDir "prebuild-$Profile-parallel.out"
        Write-Host "Phase 1: Parallel prebuild ($exe $prebuildArgs, timeout ${TimeoutSeconds}s)..."
        $proc = Start-Process -FilePath $exe -ArgumentList $prebuildArgs `
            -NoNewWindow -PassThru -RedirectStandardOutput $parallelLog -RedirectStandardError "$parallelLog.err"
        $null = $proc.Handle

        $exited = $proc.WaitForExit($TimeoutSeconds * 1000)
        if (-not $exited) {
            Write-Warning "Parallel prebuild timed out after ${TimeoutSeconds}s; stopping process."
            try { $proc.Kill() } catch {}
            $proc.WaitForExit(5000) | Out-Null
            $rc = 124
        } else {
            $proc.WaitForExit()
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
        $retryLog = Join-Path $logDir "prebuild-$Profile-retry.out"
        $onlyFile = [System.IO.Path]::ChangeExtension($DriverFaultsFile, ".retry-only")
        $transientRetries = @{}
        $maxTransientRetries = 2

        for ($round = 1; $round -le $MaxRounds; $round++) {
            Write-SkipFile
            Remove-Item Env:\VICTORY_PREBUILD_ONLY -ErrorAction SilentlyContinue
            $p = Start-Process -FilePath $exe -ArgumentList $prebuildArgs `
                -NoNewWindow -PassThru -RedirectStandardOutput $singleLog -RedirectStandardError "$singleLog.err"
            $null = $p.Handle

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
            if ($p.HasExited) { $p.WaitForExit() }

            $outLines = @()
            if (Test-Path $singleLog) { $outLines += Get-Content $singleLog -ErrorAction SilentlyContinue }
            if (Test-Path "$singleLog.err") { $outLines += Get-Content "$singleLog.err" -ErrorAction SilentlyContinue }

            if ($p.ExitCode -eq 0 -and ($outLines | Where-Object { $_ -match '^prebuild: .* descriptions from' }) -and -not ($outLines | Where-Object { $_ -match 'DEVICE REMOVED:' })) {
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

            # A device-removed exit (e.g. DXGI_ERROR_DRIVER_INTERNAL_ERROR / 0x887A0020) can be transient
            # (TDR / driver state from earlier pipelines). Retry the suspect stage hash(es) once in a fresh
            # process via VICTORY_PREBUILD_ONLY before permanently blacklisting them in driver-faults.txt.
            $isDeviceRemoved = ($kind -match 'device removed') -or ($p.ExitCode -eq 3 -and ($outLines | Where-Object { $_ -match 'device removed' }))
            if ($isDeviceRemoved) {
                $retryHashes = @($matches | ForEach-Object { $_.Groups[2].Value.ToLowerInvariant() } | Select-Object -Unique)
                [System.IO.File]::WriteAllLines($onlyFile, [string[]]$retryHashes)
                $retryPassed = $false
                try {
                    $env:VICTORY_PREBUILD_ONLY = $onlyFile
                    $rp = Start-Process -FilePath $exe -ArgumentList $prebuildArgs `
                        -NoNewWindow -PassThru -RedirectStandardOutput $retryLog -RedirectStandardError "$retryLog.err"
                    $null = $rp.Handle
                    $rSeen = ""
                    $rSame = 0
                    $rTimedOut = $false
                    while (-not $rp.HasExited) {
                        Start-Sleep -Seconds 5
                        $rErr = if (Test-Path "$retryLog.err") { Get-Content "$retryLog.err" -Tail 40 -ErrorAction SilentlyContinue } else { @() }
                        $rLast = $rErr | Where-Object { $_ -match 'prebuild: building ' } | Select-Object -Last 1
                        if ($rLast -eq $rSeen -and -not [string]::IsNullOrEmpty($rLast)) {
                            $rSame += 5
                        } else {
                            $rSame = 0
                            $rSeen = $rLast
                        }
                        $rDone = $rErr | Where-Object { $_ -match 'built in .*; ' } | Select-Object -Last 1
                        if ($rSame -ge $StallSeconds -and [string]::IsNullOrEmpty($rDone)) {
                            $rTimedOut = $true
                            try { $rp.Kill() } catch {}
                            $rp.WaitForExit(5000) | Out-Null
                            break
                        }
                    }
                    if ($rp.HasExited) { $rp.WaitForExit() }
                    $retryLines = @()
                    if (Test-Path $retryLog) { $retryLines += Get-Content $retryLog -ErrorAction SilentlyContinue }
                    if (Test-Path "$retryLog.err") { $retryLines += Get-Content "$retryLog.err" -ErrorAction SilentlyContinue }
                    $retryPassed = (-not $rTimedOut) -and ($rp.ExitCode -eq 0) `
                        -and [bool]($retryLines | Where-Object { $_ -match '^prebuild: .* descriptions from' }) `
                        -and [bool]($retryLines | Where-Object { $_ -match 'built [1-9][0-9]* \(.*\), refused 0,' }) `
                        -and -not ($retryLines | Where-Object { $_ -match '^CRASH|DEVICE REMOVED' })
                } finally {
                    Remove-Item Env:\VICTORY_PREBUILD_ONLY -ErrorAction SilentlyContinue
                    Remove-Item -Path $onlyFile -ErrorAction SilentlyContinue
                }

                if ($retryPassed) {
                    $count = if ($transientRetries.ContainsKey($pairText)) { $transientRetries[$pairText] + 1 } else { 1 }
                    $transientRetries[$pairText] = $count
                    Write-Warning "Round ${round}: transient device removed at $pairText; isolated retry passed (0 refused) -- NOT blacklisting (attempt $count/$maxTransientRetries)."
                    if ($count -ge $maxTransientRetries) {
                        throw "Prebuild hit repeated transient device removed on $pairText ($count times) despite passing in isolation; aborting instead of falsely blacklisting."
                    }
                    continue
                }
                $kind = "$kind (confirmed in isolation)"
            }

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
        if ($null -ne $prevOnly) { $env:VICTORY_PREBUILD_ONLY = $prevOnly } else { Remove-Item Env:\VICTORY_PREBUILD_ONLY -ErrorAction SilentlyContinue }
        if ($null -ne $prevThreads) { $env:VICTORY_PREBUILD_THREADS = $prevThreads } else { Remove-Item Env:\VICTORY_PREBUILD_THREADS -ErrorAction SilentlyContinue }
        if ($null -ne $prevNoPopups) { $env:VICTORY_NO_POPUPS = $prevNoPopups } else { Remove-Item Env:\VICTORY_NO_POPUPS -ErrorAction SilentlyContinue }
        if ($null -ne $prevCache) { $env:VICTORY_CACHE = $prevCache } else { Remove-Item Env:\VICTORY_CACHE -ErrorAction SilentlyContinue }
        if ($null -ne $prevAmdCache) { $env:VICTORY_AMD_CACHE = $prevAmdCache } else { Remove-Item Env:\VICTORY_AMD_CACHE -ErrorAction SilentlyContinue }
        if ($null -ne $prevEngine) { $env:VICTORY_ENGINE_CACHE = $prevEngine } else { Remove-Item Env:\VICTORY_ENGINE_CACHE -ErrorAction SilentlyContinue }
        if ($null -ne $prevAmdEngine) { $env:VICTORY_AMD_ENGINE_CACHE = $prevAmdEngine } else { Remove-Item Env:\VICTORY_AMD_ENGINE_CACHE -ErrorAction SilentlyContinue }
        if ($null -ne $prevNativeRt) { $env:VICTORY_NATIVE_RT = $prevNativeRt } else { Remove-Item Env:\VICTORY_NATIVE_RT -ErrorAction SilentlyContinue }
        if ($null -ne $prevRtSecond) { $env:VICTORY_RT_SECOND = $prevRtSecond } else { Remove-Item Env:\VICTORY_RT_SECOND -ErrorAction SilentlyContinue }
    }
} finally {
    Pop-Location
}
