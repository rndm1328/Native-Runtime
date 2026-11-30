<#
.SYNOPSIS
Stages DirectX 12 Agility SDK (D3D12Core.dll, d3d12SDKLayers.dll) and optional WARP (d3d10warp.dll)
DLLs beside compiled binaries and test executables.

.DESCRIPTION
When building with $env:VICTORY_AGILITY_SDK set (optional on Windows 11, required on Windows 10 for
enhanced barriers), Direct3D 12 loads D3D12Core.dll from .\D3D12\ beside each executable. WARP tests
also look for d3d10warp.dll directly beside the test executable in target\<Profile>\deps\.

Use -Download to fetch Microsoft.Direct3D.D3D12 (and Microsoft.Direct3D.WARP with -IncludeTests)
from nuget.org into -PackagesDir (default: <repo>\.local-deps, ignored by git), or pass -AgilityDir
and -WarpDir pointing at already extracted NuGet packages.

.EXAMPLE
.\scripts\setup-agility.ps1 -Download -Profile diag -IncludeTests

.EXAMPLE
.\scripts\setup-agility.ps1 -Profile release -AgilityDir C:\deps\agility\build\native\bin\x64
#>
[CmdletBinding()]
param(
    [ValidateSet("diag", "release")]
    [string]$Profile = "diag",

    [string]$AgilityDir = "",
    [string]$WarpDir = "",

    [switch]$Download,
    [string]$AgilityVersion = "1.620.2",
    [string]$WarpVersion = "1.0.22",
    [string]$PackagesDir = "",

    [switch]$IncludeTests,
    [string]$Crate = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($PackagesDir)) {
    $PackagesDir = Join-Path $RepoRoot ".local-deps"
}

function Get-NuGetPackage {
    param(
        [Parameter(Mandatory)][string]$Id,
        [Parameter(Mandatory)][string]$Version,
        [Parameter(Mandatory)][string]$DestRoot
    )
    $lowerId = $Id.ToLowerInvariant()
    $lowerVer = $Version.ToLowerInvariant()
    $extractDir = Join-Path $DestRoot "$Id.$Version"
    if (Test-Path $extractDir) {
        Write-Host "Using cached $Id $Version at $extractDir"
        return $extractDir
    }
    New-Item -ItemType Directory -Force -Path $DestRoot | Out-Null
    $nupkg = Join-Path $DestRoot "$Id.$Version.nupkg"
    $url = "https://api.nuget.org/v3-flatcontainer/$lowerId/$lowerVer/$lowerId.$lowerVer.nupkg"
    Write-Host "Downloading $url ..."
    Invoke-WebRequest -Uri $url -OutFile $nupkg -UseBasicParsing
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $tmpDir = "$extractDir.tmp"
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($nupkg, $tmpDir)
    Move-Item -Path $tmpDir -Destination $extractDir
    Remove-Item -Force $nupkg
    return $extractDir
}

function Resolve-AgilityBinDir {
    param([string]$Hint)
    if (-not [string]::IsNullOrWhiteSpace($Hint)) {
        $candidates = @(
            $Hint,
            (Join-Path $Hint "build\native\bin\x64")
        )
        foreach ($c in $candidates) {
            if (Test-Path (Join-Path $c "D3D12Core.dll")) { return (Resolve-Path $c).Path }
        }
        throw "D3D12Core.dll not found under '$Hint' (or its build\native\bin\x64 subfolder)."
    }
    $cached = Join-Path $PackagesDir "Microsoft.Direct3D.D3D12.$AgilityVersion\build\native\bin\x64"
    if (Test-Path (Join-Path $cached "D3D12Core.dll")) {
        return (Resolve-Path $cached).Path
    }
    if ($Download) {
        $pkg = Get-NuGetPackage -Id "Microsoft.Direct3D.D3D12" -Version $AgilityVersion -DestRoot $PackagesDir
        $bin = Join-Path $pkg "build\native\bin\x64"
        if (-not (Test-Path (Join-Path $bin "D3D12Core.dll"))) {
            throw "Extracted Microsoft.Direct3D.D3D12 package does not contain build\native\bin\x64\D3D12Core.dll"
        }
        return (Resolve-Path $bin).Path
    }
    throw "No Agility SDK directory specified. Pass -Download or -AgilityDir <path to D3D12Core.dll>."
}

function Resolve-WarpBinDir {
    param([string]$Hint)
    if (-not [string]::IsNullOrWhiteSpace($Hint)) {
        $candidates = @(
            $Hint,
            (Join-Path $Hint "build\native\bin\x64")
        )
        foreach ($c in $candidates) {
            if (Test-Path (Join-Path $c "d3d10warp.dll")) { return (Resolve-Path $c).Path }
        }
        throw "d3d10warp.dll not found under '$Hint' (or its build\native\bin\x64 subfolder)."
    }
    $cached = Join-Path $PackagesDir "Microsoft.Direct3D.WARP.$WarpVersion\build\native\bin\x64"
    if (Test-Path (Join-Path $cached "d3d10warp.dll")) {
        return (Resolve-Path $cached).Path
    }
    if ($Download) {
        $pkg = Get-NuGetPackage -Id "Microsoft.Direct3D.WARP" -Version $WarpVersion -DestRoot $PackagesDir
        $bin = Join-Path $pkg "build\native\bin\x64"
        if (-not (Test-Path (Join-Path $bin "d3d10warp.dll"))) {
            throw "Extracted Microsoft.Direct3D.WARP package does not contain build\native\bin\x64\d3d10warp.dll"
        }
        return (Resolve-Path $bin).Path
    }
    return ""
}

function Copy-AgilityBeside {
    param(
        [Parameter(Mandatory)][string]$TargetDir,
        [Parameter(Mandatory)][string]$SrcBin
    )
    $dest = Join-Path $TargetDir "D3D12"
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Copy-Item -Force (Join-Path $SrcBin "D3D12Core.dll") $dest
    $debugLayer = Join-Path $SrcBin "d3d12SDKLayers.dll"
    if (Test-Path $debugLayer) {
        Copy-Item -Force $debugLayer $dest
    }
    Write-Host "Staged Agility SDK -> $dest"
}

$agilityBin = Resolve-AgilityBinDir -Hint $AgilityDir
$targetDir = Join-Path $RepoRoot "target\$Profile"
Copy-AgilityBeside -TargetDir $targetDir -SrcBin $agilityBin

if ($IncludeTests) {
    $warpBin = Resolve-WarpBinDir -Hint $WarpDir
    $testDirs = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    [void]$testDirs.Add((Join-Path $targetDir "deps"))

    if (-not [string]::IsNullOrWhiteSpace($Crate)) {
        Push-Location $RepoRoot
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            $jsonLines = & cargo test --profile $Profile -p $Crate --no-run --message-format=json 2>$null
            if ($LASTEXITCODE -ne 0) {
                throw "cargo test --no-run -p $Crate failed with exit code $LASTEXITCODE"
            }
            foreach ($line in $jsonLines) {
                if ($line -match '"executable"\s*:\s*"([^"]+)"') {
                    $exePath = $matches[1] -replace '\\\\', '\'
                    if ($exePath -and (Test-Path $exePath)) {
                        [void]$testDirs.Add((Split-Path -Parent $exePath))
                    }
                }
            }
        } finally {
            $ErrorActionPreference = $prevEap
            Pop-Location
        }
    } else {
        $buildDir = Join-Path $targetDir "build"
        if (Test-Path $buildDir) {
            Get-ChildItem -Path $buildDir -Recurse -Filter "*.exe" -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -ne "build_script_build.exe" } |
                ForEach-Object { [void]$testDirs.Add($_.DirectoryName) }
        }
    }

    foreach ($dir in $testDirs) {
        Copy-AgilityBeside -TargetDir $dir -SrcBin $agilityBin
        if (-not [string]::IsNullOrWhiteSpace($warpBin)) {
            Copy-Item -Force (Join-Path $warpBin "d3d10warp.dll") $dir
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($warpBin)) {
        Write-Host "Staged WARP (d3d10warp.dll) into $($testDirs.Count) test directory(ies)."
    } else {
        Write-Warning "d3d10warp.dll not staged (pass -Download or -WarpDir <path> for WARP unit tests on Windows 10)."
    }
}

$parts = $AgilityVersion.Split(".")
if ($parts.Length -ge 2 -and ($parts[1] -match '^\d+$')) {
    Write-Host ""
    Write-Host "Build with Agility SDK exports enabled:"
    Write-Host "  `$env:VICTORY_AGILITY_SDK = `"$($parts[1])`""
    Write-Host "  cargo build --profile $Profile -p app"
}
