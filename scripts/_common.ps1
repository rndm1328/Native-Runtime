# Shared path resolution, local config persistence, and preflight status helpers
# dot-sourced by scripts\setup.ps1, setup-sites.ps1, build-cache.ps1, prebuild.ps1, and run.ps1.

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

function Import-VictoryPaths {
    param([Parameter(Mandatory)][string]$RepoRoot)
    $cfgPath = Get-VictoryConfigPath -RepoRoot $RepoRoot
    if (-not (Test-Path $cfgPath)) { return $null }
    try {
        $obj = Get-Content -Path $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        Write-Warning "Ignoring unreadable $cfgPath : $($_.Exception.Message)"
        return $null
    }
    foreach ($k in $script:VictoryPathVars) {
        $cur = [Environment]::GetEnvironmentVariable($k)
        if ([string]::IsNullOrWhiteSpace($cur)) {
            $prop = $obj.PSObject.Properties[$k]
            if ($null -ne $prop -and -not [string]::IsNullOrWhiteSpace([string]$prop.Value)) {
                [Environment]::SetEnvironmentVariable($k, [string]$prop.Value, "Process")
            }
        }
    }
    return $cfgPath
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
    if (-not [string]::IsNullOrWhiteSpace($engineIndex) -and (Test-Path $engineIndex)) {
        $engineMarker = [string](Get-Content -Path $engineIndex -TotalCount 1 -ErrorAction SilentlyContinue)
        if ($engineMarker -match '(^|\t)engine=container(\t|$)' -and $engineMarker -match '(^|\t)slot_remap=1(\t|$)') {
            $engineOk = $true
        }
    }
    $enginePacked = (-not [string]::IsNullOrWhiteSpace($enginePack)) -and (Test-Path $enginePack)

    $agilityDll = Join-Path $RepoRoot "target\$Profile\D3D12\D3D12Core.dll"
    $agilityOk = (-not $needsAgility) -or (Test-Path $agilityDll)

    $runnerExe = Join-Path $RepoRoot "target\$Profile\victory-native.exe"
    $runnerBuilt = Test-Path $runnerExe
    $setupExe = Join-Path $RepoRoot "target\$Profile\victory-setup.exe"
    $setupBuilt = Test-Path $setupExe

    $logsDir = $env:VICTORY_LOGS
    $tsvCount = 0
    if (-not [string]::IsNullOrWhiteSpace($logsDir) -and (Test-Path $logsDir)) {
        $tsvCount = @(Get-ChildItem -Path $logsDir -Filter "*.pipelines.tsv" -ErrorAction SilentlyContinue).Count
    }
    $pipeDir = if (-not [string]::IsNullOrWhiteSpace($cacheDir)) { Join-Path $cacheDir "pipelines" } else { "" }
    $pipeWarm = (-not [string]::IsNullOrWhiteSpace($pipeDir)) -and (
        (Test-Path (Join-Path $pipeDir "warm.marker")) -or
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
        EnginePacked     = $enginePacked
        RunnerExe        = $runnerExe
        RunnerBuilt      = $runnerBuilt
        SetupExe         = $setupExe
        SetupBuilt       = $setupBuilt
        LogsDir          = $logsDir
        TsvCount         = $tsvCount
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

    Write-Host "=== Native-Runtime Setup Status (profile=$($Status.Profile)) ===" -ForegroundColor White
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
        Line "[OK]" "Step 4: Shader cache" "valid engine cache ($pnote) in $($Status.EngineDir)\shader"
    } else {
        $ed = if ([string]::IsNullOrWhiteSpace($Status.EngineDir)) { "VICTORY_ENGINE_CACHE is not set" } else { "missing or invalid index.tsv under $($Status.EngineDir)\shader" }
        Line "[MISSING]" "Step 4: Shader cache" $ed ".\scripts\build-cache.ps1 -RtFastMiss"
    }
    if ($Status.RunnerBuilt) {
        Line "[OK]" "Step 5: Runner binary" "$($Status.RunnerExe)"
    } else {
        Line "[MISSING]" "Step 5: Runner binary" "not built yet ($($Status.RunnerExe))" "cargo build --profile $($Status.Profile) -p app --bin victory-native"
    }
    if ($Status.PipeWarm) {
        Line "[OK]" "Step 6: Pipelines" "warm pipeline cache present ($($Status.TsvCount) recorded list(s))"
    } elseif ($Status.TsvCount -gt 0) {
        Line "[OPTIONAL]" "Step 6: Pipelines" "$($Status.TsvCount) recorded *.pipelines.tsv list(s) ready to prebuild" ".\scripts\prebuild.ps1 -Profile $($Status.Profile)"
    } else {
        Line "[OPTIONAL]" "Step 6: Pipelines" "no *.pipelines.tsv recorded yet (run once, then run .\scripts\prebuild.ps1)"
    }
    Write-Host ""
}
