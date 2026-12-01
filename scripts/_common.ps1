# Shared path resolution, local config persistence, scoped pipeline helpers, and preflight status
# dot-sourced by scripts\setup.ps1, setup-sites.ps1, build-cache.ps1, prebuild.ps1, and run.ps1.

$script:VictoryRuntimeId = "native-runtime-amd"
$script:VictoryRunnerBin = "victory-native-amd"
$script:VictorySetupBin  = "victory-setup-amd"

$script:VictoryPathVars = @(
    "VICTORY_GAME",
    "VICTORY_EXE",
    "VICTORY_SITES",
    "VICTORY_CACHE",
    "VICTORY_ENGINE_CACHE",
    "VICTORY_LOGS",
    "VICTORY_STORAGE",
    "VICTORY_MODS"
)

$script:VictoryRequiredSites = @(
    "shader.pack.txt",
    "gfx.patches.txt",
    "mem.patches.txt",
    "gfx.sites.txt",
    "mem.sites.txt",
    "stream.bcpack.bin"
)

$script:VictoryBcpackSize = 77982

function Get-VictoryConfigPath {
    param([Parameter(Mandatory)][string]$RepoRoot)
    return (Join-Path $RepoRoot ".victory-paths.json")
}

function Get-VictoryAmdVarName {
    param([Parameter(Mandatory)][string]$VarName)
    if ($VarName -match '^VICTORY_(.+)$') {
        return "VICTORY_AMD_$($matches[1])"
    }
    return ""
}

# Deterministic dual-lane 32-bit FNV-1a scope folder matching gfx::pipelib::cache_scope (`amd-<16hex>`).
function Get-VictoryPipelineScope {
    param([string]$Marker = "")
    $trimmed = if ($null -eq $Marker) { "" } else { $Marker.Trim() }
    if ([string]::IsNullOrEmpty($trimmed)) {
        return "amd-unmarked"
    }
    [long]$h0 = 0x811c9dc5
    [long]$h1 = 0x9e3779b9
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($trimmed)
    foreach ($b in $bytes) {
        $h0 = (($h0 -bxor [long]$b) * 0x01000193L) -band 0xFFFFFFFFL
        $h1 = (($h1 -bxor ([long]$b -bxor 0x5AL)) * 0x01000193L) -band 0xFFFFFFFFL
    }
    return ("amd-{0:x8}{1:x8}" -f $h0, $h1)
}

function Get-VictoryScopedPipelineDir {
    param(
        [string]$CacheDir,
        [string]$EngineCacheDir
    )
    if ([string]::IsNullOrWhiteSpace($CacheDir)) { return "" }
    $marker = ""
    if (-not [string]::IsNullOrWhiteSpace($EngineCacheDir)) {
        $idx = Join-Path $EngineCacheDir "shader\index.tsv"
        if (Test-Path $idx) {
            $marker = [string](Get-Content -Path $idx -TotalCount 1 -ErrorAction SilentlyContinue)
        }
    }
    $scope = Get-VictoryPipelineScope -Marker $marker
    return (Join-Path (Join-Path $CacheDir "pipelines") $scope)
}

function Test-VictoryPackFooter {
    param([string]$PackPath)
    if ([string]::IsNullOrWhiteSpace($PackPath) -or -not (Test-Path $PackPath)) {
        return $false
    }
    try {
        $fs = [System.IO.File]::OpenRead($PackPath)
        try {
            if ($fs.Length -lt 16) { return $false }
            [void]$fs.Seek($fs.Length - 8, [System.IO.SeekOrigin]::Begin)
            $buf = New-Object byte[] 8
            $n = $fs.Read($buf, 0, 8)
            if ($n -ne 8) { return $false }
            $expected = [byte[]]@(0x56, 0x58, 0x41, 0x4D, 0x44, 0x50, 0x4B, 0x00) # "VXAMDPK\0"
            for ($i = 0; $i -lt 8; $i++) {
                if ($buf[$i] -ne $expected[$i]) { return $false }
            }
            return $true
        } finally {
            $fs.Dispose()
        }
    } catch {
        return $false
    }
}

# Loads .victory-paths.json using this fork's strict isolation precedence:
#   1. VICTORY_AMD_* env var (always wins)
#   2. .victory-paths.json (overrides legacy global VICTORY_* env vars unless VICTORY_USE_ENV=1)
#   3. Legacy VICTORY_* env var (fallback when .victory-paths.json is absent)
function Import-VictoryPaths {
    param([Parameter(Mandatory)][string]$RepoRoot)
    $cfgPath = Get-VictoryConfigPath -RepoRoot $RepoRoot
    $obj = $null
    if (Test-Path $cfgPath) {
        try {
            $obj = Get-Content -Path $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            Write-Warning "Ignoring unreadable $cfgPath : $($_.Exception.Message)"
        }
    }
    $useLegacyEnv = ($env:VICTORY_USE_ENV -eq "1")
    foreach ($k in $script:VictoryPathVars) {
        $amdKey = Get-VictoryAmdVarName -VarName $k
        $amdVal = if ($amdKey) { [Environment]::GetEnvironmentVariable($amdKey) } else { $null }
        if (-not [string]::IsNullOrWhiteSpace($amdVal)) {
            [Environment]::SetEnvironmentVariable($k, $amdVal, "Process")
            continue
        }
        $cfgVal = $null
        if ($null -ne $obj) {
            $prop = $obj.PSObject.Properties[$k]
            if ($null -ne $prop -and -not [string]::IsNullOrWhiteSpace([string]$prop.Value)) {
                $cfgVal = [string]$prop.Value
            }
        }
        if (-not $useLegacyEnv -and -not [string]::IsNullOrWhiteSpace($cfgVal)) {
            [Environment]::SetEnvironmentVariable($k, $cfgVal, "Process")
            continue
        }
        $cur = [Environment]::GetEnvironmentVariable($k)
        if ([string]::IsNullOrWhiteSpace($cur) -and -not [string]::IsNullOrWhiteSpace($cfgVal)) {
            [Environment]::SetEnvironmentVariable($k, $cfgVal, "Process")
        }
    }
    return $(if (Test-Path $cfgPath) { $cfgPath } else { $null })
}

function Save-VictoryPaths {
    param(
        [Parameter(Mandatory)][string]$RepoRoot,
        [Parameter(Mandatory)][hashtable]$Paths
    )
    $cfgPath = Get-VictoryConfigPath -RepoRoot $RepoRoot
    $ordered = [ordered]@{}
    foreach ($k in $script:VictoryPathVars) {
        if ($Paths.ContainsKey($k) -and -not [string]::IsNullOrWhiteSpace([string]$Paths[$k])) {
            $ordered[$k] = [string]$Paths[$k]
        }
    }
    $json = $ordered | ConvertTo-Json -Depth 2
    [System.IO.File]::WriteAllText($cfgPath, $json + "`r`n", [System.Text.UTF8Encoding]::new($false))
    return $cfgPath
}

function Find-WindowsSdkDxc {
    if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_DXC)) {
        $d = $env:VICTORY_DXC
        if (Test-Path (Join-Path $d "dxcompiler.dll")) { return $d }
    }
    $roots = @()
    if (-not [string]::IsNullOrWhiteSpace(${env:ProgramFiles(x86)})) {
        $roots += (Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin")
    }
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $roots += (Join-Path $env:ProgramFiles "Windows Kits\10\bin")
    }
    foreach ($root in $roots) {
        if (-not (Test-Path $root)) { continue }
        $dirs = Get-ChildItem -Path $root -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
        foreach ($d in $dirs) {
            $x64 = Join-Path $d.FullName "x64"
            if ((Test-Path (Join-Path $x64 "dxcompiler.dll")) -and (Test-Path (Join-Path $x64 "dxil.dll"))) {
                return $x64
            }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $pix = Join-Path $env:ProgramFiles "Microsoft PIX"
        if (Test-Path $pix) {
            $dirs = Get-ChildItem -Path $pix -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
            foreach ($d in $dirs) {
                $ag = Join-Path $d.FullName "AgilitySDK"
                if ((Test-Path (Join-Path $ag "dxcompiler.dll")) -and (Test-Path (Join-Path $ag "dxil.dll"))) {
                    return $ag
                }
            }
        }
    }
    return $null
}

function Get-VictoryStatus {
    param(
        [Parameter(Mandatory)][string]$RepoRoot,
        [string]$Profile = "release"
    )
    $buildNum = [Environment]::OSVersion.Version.Build
    $isWin11 = $buildNum -ge 22000
    $needsAgility = (-not $isWin11) -or (-not [string]::IsNullOrWhiteSpace($env:VICTORY_AGILITY_SDK))

    $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    $cargoVersion = ""
    if ($cargoCmd) {
        try { $cargoVersion = (& rustc --version 2>$null | Select-Object -First 1) } catch {}
    }

    $dxcDir = Find-WindowsSdkDxc
    $os = Get-CimInstance Win32_OperatingSystem
    $freeCommitGb = [int]($os.FreeVirtualMemory / 1MB)

    $gameDir = $env:VICTORY_GAME
    $exePath = if (-not [string]::IsNullOrWhiteSpace($env:VICTORY_EXE)) { $env:VICTORY_EXE } elseif (-not [string]::IsNullOrWhiteSpace($gameDir)) { Join-Path $gameDir "game_scarlett_master.exe" } else { "" }
    $rpfPath = if (-not [string]::IsNullOrWhiteSpace($gameDir)) { Join-Path $gameDir "shaders.rpf" } else { "" }
    $gameOk = (-not [string]::IsNullOrWhiteSpace($gameDir)) -and (Test-Path $gameDir) -and (-not [string]::IsNullOrWhiteSpace($exePath)) -and (Test-Path $exePath) -and (Test-Path $rpfPath)

    $sitesDir = $env:VICTORY_SITES
    $missingSites = @()
    $bcpackBad = $false
    if ([string]::IsNullOrWhiteSpace($sitesDir) -or -not (Test-Path $sitesDir)) {
        $missingSites = $script:VictoryRequiredSites
    } else {
        foreach ($f in $script:VictoryRequiredSites) {
            $p = Join-Path $sitesDir $f
            if (-not (Test-Path $p)) {
                $missingSites += $f
            } else {
                $len = (Get-Item $p).Length
                if ($len -eq 0) { $missingSites += $f }
                elseif ($f -eq "stream.bcpack.bin" -and $len -ne $script:VictoryBcpackSize) { $bcpackBad = $true }
            }
        }
    }
    $sitesOk = ($missingSites.Count -eq 0) -and (-not $bcpackBad)

    $cacheDir = $env:VICTORY_CACHE
    $nativeIndex = if (-not [string]::IsNullOrWhiteSpace($cacheDir)) { Join-Path $cacheDir "shader\index.tsv" } else { "" }
    $containersDir = if (-not [string]::IsNullOrWhiteSpace($cacheDir)) { Join-Path $cacheDir "shader\containers" } else { "" }
    $hasContainers = (-not [string]::IsNullOrWhiteSpace($containersDir)) -and (Test-Path $containersDir) -and (@(Get-ChildItem -Path $containersDir -Filter "*.dxbc" -ErrorAction SilentlyContinue | Select-Object -First 1).Count -gt 0)
    $extractOk = (-not [string]::IsNullOrWhiteSpace($nativeIndex)) -and (Test-Path $nativeIndex) -and $hasContainers

    $engineDir = $env:VICTORY_ENGINE_CACHE
    $engineIndex = if (-not [string]::IsNullOrWhiteSpace($engineDir)) { Join-Path $engineDir "shader\index.tsv" } else { "" }
    $enginePack = if (-not [string]::IsNullOrWhiteSpace($engineDir)) { Join-Path $engineDir "shader\shader.pack" } else { "" }
    $engineMarker = ""
    $engineOk = $false
    $engineLegacy = $false
    $enginePackBad = $false
    $enginePacked = (-not [string]::IsNullOrWhiteSpace($enginePack)) -and (Test-Path $enginePack)
    if (-not [string]::IsNullOrWhiteSpace($engineIndex) -and (Test-Path $engineIndex)) {
        $engineMarker = [string](Get-Content -Path $engineIndex -TotalCount 1 -ErrorAction SilentlyContinue)
        $hasBase = ($engineMarker -match '(^|\t)engine=container(\t|$)') -and ($engineMarker -match '(^|\t)slot_remap=1(\t|$)')
        $hasRuntime = $engineMarker -match ("(^|\t)runtime=" + [regex]::Escape($script:VictoryRuntimeId) + "(\t|$)")
        if ($hasBase -and -not $hasRuntime) {
            $engineLegacy = $true
        } elseif ($hasBase -and $hasRuntime) {
            if ($enginePacked -and -not (Test-VictoryPackFooter -PackPath $enginePack)) {
                $enginePackBad = $true
            } else {
                $engineOk = $true
            }
        }
    }

    $agilityDll = Join-Path $RepoRoot "target\$Profile\D3D12\D3D12Core.dll"
    $agilityOk = (-not $needsAgility) -or (Test-Path $agilityDll)

    $runnerExe = Join-Path $RepoRoot "target\$Profile\$($script:VictoryRunnerBin).exe"
    $runnerBuilt = Test-Path $runnerExe
    $setupExe = Join-Path $RepoRoot "target\$Profile\$($script:VictorySetupBin).exe"
    $setupBuilt = Test-Path $setupExe

    $logsDir = $env:VICTORY_LOGS
    $tsvCount = 0
    if (-not [string]::IsNullOrWhiteSpace($logsDir) -and (Test-Path $logsDir)) {
        $tsvCount = @(Get-ChildItem -Path $logsDir -Filter "*.pipelines.tsv" -ErrorAction SilentlyContinue).Count
    }
    $pipeScope = Get-VictoryPipelineScope -Marker $engineMarker
    $pipeDir = if (-not [string]::IsNullOrWhiteSpace($cacheDir)) { Join-Path (Join-Path $cacheDir "pipelines") $pipeScope } else { "" }
    $pipeWarm = (-not [string]::IsNullOrWhiteSpace($pipeDir)) -and (Test-Path $pipeDir) -and (
        (Test-Path (Join-Path $pipeDir "warm-marker.txt")) -or
        (Test-Path (Join-Path $pipeDir "prebuild-made.txt")) -or
        (@(Get-ChildItem -Path $pipeDir -Filter "*.bin" -ErrorAction SilentlyContinue | Select-Object -First 1).Count -gt 0)
    )

    return [pscustomobject]@{
        Profile          = $Profile
        OsBuild          = $buildNum
        IsWin11          = $isWin11
        NeedsAgility     = $needsAgility
        AgilityOk        = $agilityOk
        AgilityDll       = $agilityDll
        CargoOk          = [bool]$cargoCmd
        RustcVersion     = $cargoVersion
        DxcDir           = $dxcDir
        DxcOk            = -not [string]::IsNullOrWhiteSpace($dxcDir)
        FreeCommitGb     = $freeCommitGb
        CommitOk         = $freeCommitGb -ge 24
        GameDir          = $gameDir
        ExePath          = $exePath
        GameOk           = $gameOk
        SitesDir         = $sitesDir
        MissingSites     = $missingSites
        BcpackBad        = $bcpackBad
        SitesOk          = $sitesOk
        CacheDir         = $cacheDir
        ExtractOk        = $extractOk
        EngineDir        = $engineDir
        EngineIndex      = $engineIndex
        EngineMarker     = $engineMarker
        EngineOk         = $engineOk
        EngineLegacy     = $engineLegacy
        EnginePackBad    = $enginePackBad
        EnginePacked     = $enginePacked
        RunnerExe        = $runnerExe
        RunnerBuilt      = $runnerBuilt
        SetupExe         = $setupExe
        SetupBuilt       = $setupBuilt
        LogsDir          = $logsDir
        TsvCount         = $tsvCount
        PipeScope        = $pipeScope
        PipeDir          = $pipeDir
        PipeWarm         = $pipeWarm
        Ready            = ($cargoCmd -and $gameOk -and $sitesOk -and $engineOk -and $agilityOk -and $runnerBuilt)
    }
}

function Show-VictoryStatus {
    param([Parameter(Mandatory)]$Status)

    function Line([string]$Tag, [string]$Label, [string]$Detail, [string]$Fix = "") {
        $color = switch ($Tag.Trim()) {
            "[OK]"       { "Green" }
            "[MISSING]"  { "Red" }
            "[WARN]"     { "Yellow" }
            "[STALE]"    { "Yellow" }
            default      { "Cyan" }
        }
        Write-Host ("  {0,-10} {1} — {2}" -f $Tag, $Label, $Detail) -ForegroundColor $color
        if (-not [string]::IsNullOrWhiteSpace($Fix)) {
            Write-Host ("             Fix: {0}" -f $Fix) -ForegroundColor Gray
        }
    }

    Write-Host "=== Native-Runtime-AMD Setup Status (profile=$($Status.Profile)) ===" -ForegroundColor White
    if ($Status.CargoOk) {
        Line "[OK]" "Toolchain" "$($Status.RustcVersion)"
    } else {
        Line "[MISSING]" "Toolchain" "cargo / rustc not found on PATH" "Install Rust (rustup, x86_64-pc-windows-msvc >= 1.95)"
    }
    if ($Status.DxcOk) {
        Line "[OK]" "Windows SDK DXC" "$($Status.DxcDir)"
    } else {
        Line "[WARN]" "Windows SDK DXC" "dxcompiler.dll + dxil.dll not auto-discovered (needed to build shader cache)" "Install Windows 10/11 SDK or set VICTORY_DXC / VICTORY_DXIL"
    }
    if ($Status.CommitOk) {
        Line "[OK]" "Virtual commit" "$($Status.FreeCommitGb) GB free (>= 24 GB recommended)"
    } else {
        Line "[WARN]" "Virtual commit" "$($Status.FreeCommitGb) GB free (< 24 GB recommended for live runs)" "Increase Windows page file size or pass -SkipCommitCheck to run.ps1"
    }
    if ($Status.AgilityOk) {
        if ($Status.NeedsAgility) {
            Line "[OK]" "DirectX 12 Agility" "staged at $($Status.AgilityDll)"
        } else {
            Line "[OK]" "DirectX 12" "Windows 11 build $($Status.OsBuild) (inbox Direct3D 12)"
        }
    } else {
        Line "[MISSING]" "DirectX 12 Agility" "missing $($Status.AgilityDll) (required on Windows 10 or when VICTORY_AGILITY_SDK is set)" ".\scripts\setup-agility.ps1 -Download -Profile $($Status.Profile)"
    }
    if ($Status.GameOk) {
        Line "[OK]" "Step 1: Game dump" "$($Status.GameDir)"
    } else {
        $d = if ([string]::IsNullOrWhiteSpace($Status.GameDir)) { "VICTORY_GAME is not set" } else { "missing executable or shaders.rpf in $($Status.GameDir)" }
        Line "[MISSING]" "Step 1: Game dump" $d '.\scripts\setup.ps1 -GameDir "<path to your game dump>"'
    }
    if ($Status.SitesOk) {
        Line "[OK]" "Step 2: Runtime sites" "all 6 files present in $($Status.SitesDir)"
    } elseif ($Status.BcpackBad) {
        Line "[MISSING]" "Step 2: Runtime sites" "stream.bcpack.bin has unexpected size in $($Status.SitesDir)" ".\scripts\setup-sites.ps1 -Force"
    } else {
        Line "[MISSING]" "Step 2: Runtime sites" "missing $($Status.MissingSites -join ', ')" ".\scripts\setup-sites.ps1"
    }
    if ($Status.ExtractOk) {
        Line "[OK]" "Step 3: Shader extract" "index.tsv + raw containers in $($Status.CacheDir)\shader"
    } else {
        Line "[OPTIONAL]" "Step 3: Shader extract" "not yet extracted (created by build-cache.ps1; needed for pipeline prebuild)" ".\scripts\build-cache.ps1 -RtFastMiss"
    }
    if ($Status.EngineOk) {
        $pnote = if ($Status.EnginePacked) { "shader.pack present" } else { "loose files" }
        Line "[OK]" "Step 4: Shader cache" "exclusive $($script:VictoryRuntimeId) cache ($pnote) in $($Status.EngineDir)\shader"
    } elseif ($Status.EngineLegacy) {
        Line "[MISSING]" "Step 4: Shader cache" "incompatible cache from a previous Victory project in $($Status.EngineDir)\shader (missing runtime=$($script:VictoryRuntimeId)); fresh cache mandatory" ".\scripts\build-cache.ps1 -RtFastMiss"
    } elseif ($Status.EnginePackBad) {
        Line "[MISSING]" "Step 4: Shader cache" "legacy/foreign shader.pack format in $($Status.EngineDir)\shader (expected VXAMDPK footer); fresh cache mandatory" ".\scripts\build-cache.ps1 -RtFastMiss"
    } else {
        $ed = if ([string]::IsNullOrWhiteSpace($Status.EngineDir)) { "VICTORY_ENGINE_CACHE is not set" } else { "missing or invalid index.tsv under $($Status.EngineDir)\shader" }
        Line "[MISSING]" "Step 4: Shader cache" $ed ".\scripts\build-cache.ps1 -RtFastMiss"
    }
    if ($Status.RunnerBuilt) {
        Line "[OK]" "Step 5: Runner binary" "$($Status.RunnerExe)"
    } else {
        Line "[MISSING]" "Step 5: Runner binary" "not built yet ($($Status.RunnerExe))" "cargo build --profile $($Status.Profile) -p app --bin $($script:VictoryRunnerBin)"
    }
    if ($Status.PipeWarm) {
        Line "[OK]" "Step 6: Pipelines" "scoped cache present in $($Status.PipeDir) ($($Status.TsvCount) recorded list(s))"
    } elseif ($Status.TsvCount -gt 0) {
        Line "[OPTIONAL]" "Step 6: Pipelines" "$($Status.TsvCount) recorded *.pipelines.tsv list(s) ready to prebuild for scope $($Status.PipeScope)" ".\scripts\prebuild.ps1 -Profile $($Status.Profile)"
    } else {
        Line "[OPTIONAL]" "Step 6: Pipelines" "no *.pipelines.tsv recorded yet for scope $($Status.PipeScope) (run once, then run .\scripts\prebuild.ps1)"
    }
    Write-Host ""
}
