<#
.SYNOPSIS
Generates all required VICTORY_SITES files locally from your own title dump (VICTORY_GAME).

.DESCRIPTION
Builds `victory-setup` (release profile by default) and runs it against your own dump under
VICTORY_GAME to populate VICTORY_SITES with:
  - shader.pack.txt   (archive cipher tables, key table, column hashes, store/container magics)
  - gfx.patches.txt   (hash-checked runtime patch sites for graphics)
  - mem.patches.txt   (hash-checked runtime patch sites for memory)
  - gfx.sites.txt     (graphics runtime global addresses)
  - mem.sites.txt     (memory runtime global addresses)
  - stream.bcpack.bin (BCPack decoding tables built from MIT-licensed silicon-rans rANS models
                       and statistical analysis of your own .ttpf texture stores)

No external branches or proprietary tools are required.

.EXAMPLE
.\scripts\setup-sites.ps1

.EXAMPLE
.\scripts\setup-sites.ps1 -Force
#>
[CmdletBinding()]
param(
    [ValidateSet("diag", "release")]
    [string]$Profile = "release",

    [string]$GameDir = $env:VICTORY_GAME,
    [string]$ExePath = $env:VICTORY_EXE,
    [string]$SitesDir = $env:VICTORY_SITES,

    [switch]$Force,
    [switch]$NoBcpack,
    [switch]$NoBuild,
    [switch]$NoPopups,
    [switch]$Offline
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot "_common.ps1")
$null = Import-VictoryPaths -RepoRoot $RepoRoot

if ([string]::IsNullOrWhiteSpace($GameDir)) { $GameDir = $env:VICTORY_GAME }
if ([string]::IsNullOrWhiteSpace($ExePath)) { $ExePath = $env:VICTORY_EXE }
if ([string]::IsNullOrWhiteSpace($SitesDir)) { $SitesDir = $env:VICTORY_SITES }

if ([string]::IsNullOrWhiteSpace($GameDir)) {
    throw 'VICTORY_GAME is not set. Run .\scripts\setup.ps1 -GameDir "<path to your game dump>" or pass -GameDir.'
}
if (-not (Test-Path $GameDir)) {
    throw "VICTORY_GAME does not exist: $GameDir"
}
if ([string]::IsNullOrWhiteSpace($SitesDir)) {
    throw 'VICTORY_SITES is not set. Run .\scripts\setup.ps1 -GameDir "<path>" or pass -SitesDir / set $env:VICTORY_SITES.'
}

$rpf = Join-Path $GameDir "shaders.rpf"
if (-not (Test-Path $rpf)) {
    throw "shaders.rpf not found in VICTORY_GAME ($GameDir)."
}

New-Item -ItemType Directory -Force -Path $SitesDir | Out-Null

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

Push-Location $RepoRoot
try {
    if (-not $NoBuild) {
        $cargoArgs = @("build", "--profile", $Profile, "-p", "app", "--bin", $script:VictorySetupBin)
        if ($Offline) { $cargoArgs += "--offline" }
        Write-Host "Building $($script:VictorySetupBin) ($Profile)..."
        Invoke-Native -FilePath "cargo" -Arguments $cargoArgs -ErrorMessage "cargo build failed"
    }

    $setupBin = Join-Path $RepoRoot "target\$Profile\$($script:VictorySetupBin).exe"
    if (-not (Test-Path $setupBin)) {
        throw "Missing $setupBin"
    }

    $setupArgs = @("--game", $GameDir, "--sites", $SitesDir)
    if (-not [string]::IsNullOrWhiteSpace($ExePath)) {
        $setupArgs += @("--exe", $ExePath)
    }
    if ($Force) { $setupArgs += "--force" }
    if ($NoBcpack) { $setupArgs += "--no-bcpack" }
    if ($NoPopups) { $setupArgs += "--no-popup" }

    Write-Host "Generating VICTORY_SITES -> $SitesDir"
    Invoke-Native -FilePath $setupBin -Arguments $setupArgs -ErrorMessage "victory-setup failed"

    Write-Host ""
    Write-Host "VICTORY_SITES ready: $SitesDir"
    Write-Host "Next step: run .\scripts\build-cache.ps1 -RtFastMiss"
} finally {
    Pop-Location
}
