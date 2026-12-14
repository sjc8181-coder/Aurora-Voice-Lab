param(
    [string]$ModelRoot = ".\models\experimental_tts",
    [switch]$PersistToEnv = $false
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot
Set-Location ..

function Ensure-CheckpointDir {
    param([string]$Label, [string]$EnvVar, [string]$SubDir)

    $dir = Join-Path (Resolve-Path ".\" | Select-Object -ExpandProperty Path) $SubDir
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host ("[{0}] checkpoint dir: {1}" -f $Label, $dir)
    [PSCustomObject]@{
        Label      = $Label
        EnvVar     = $EnvVar
        Directory  = $dir
        EnvLine    = "$EnvVar=$dir"
    }
}

function Update-DotEnv {
    param([string]$Path, [string]$Key, [string]$Value)

    if (-not (Test-Path $Path)) {
        throw "Missing .env file. Run `Copy-Item .env.example .env` first."
    }

    $escaped = [regex]::Escape($Key)
    $lines = Get-Content $Path
    $kept = @()
    $replaced = $false

    foreach ($line in $lines) {
        if ($line -match "^\s*#?\s*$escaped\s*=") {
            if (-not $replaced) {
                $kept += "$Key=$Value"
                $replaced = $true
            }
            continue
        }
        $kept += $line
    }

    if (-not $replaced) {
        $kept += "$Key=$Value"
    }

    Set-Content -Path $Path -Value $kept -Encoding UTF8
}

$entries = @(
    [PSCustomObject]@{
        Label = "OpenVoice"
        EnvVar = "AURORA_OPENVOICE_CHECKPOINT_DIR"
        SubDir = (Join-Path $ModelRoot "openvoice")
    },
    [PSCustomObject]@{
        Label = "CosyVoice"
        EnvVar = "AURORA_COSYVOICE_CHECKPOINT_DIR"
        SubDir = (Join-Path $ModelRoot "cosyvoice")
    },
    [PSCustomObject]@{
        Label = "F5-TTS"
        EnvVar = "AURORA_F5_TTS_CHECKPOINT_DIR"
        SubDir = (Join-Path $ModelRoot "f5-tts")
    },
    [PSCustomObject]@{
        Label = "Fish-Speech"
        EnvVar = "AURORA_FISH_SPEECH_CHECKPOINT_DIR"
        SubDir = (Join-Path $ModelRoot "fish-speech")
    }
)

New-Item -ItemType Directory -Force -Path $ModelRoot | Out-Null

$meta = foreach ($entry in $entries) {
    Ensure-CheckpointDir -Label $entry.Label -EnvVar $entry.EnvVar -SubDir $entry.SubDir
}

Write-Host ""
Write-Host "Environment variables for experimental engines:"
$meta | ForEach-Object { Write-Host ("{0} -> {1}" -f $_.EnvVar, $_.Directory) }
Write-Host ""
Write-Host "Download targets are model-dependent. Place downloaded checkpoints into each directory above."
Write-Host "Example: .\models\experimental_tts\openvoice\your-openvoice-checkpoint-file"
Write-Host ""
Write-Host "To expose these engines:"
Write-Host '1) set AURORA_EXPERIMENTAL_TTS=1'
Write-Host '2) set each corresponding _CHECKPOINT_DIR env var to a real path'

if ($PersistToEnv) {
    Write-Host ""
    Write-Host "Updating .env with prepared checkpoint directories..."
    if (-not (Test-Path ".env")) {
        Copy-Item ".env.example" ".env"
    }

    Update-DotEnv -Path ".env" -Key "AURORA_EXPERIMENTAL_TTS" -Value "1"
    foreach ($entry in $meta) {
        Update-DotEnv -Path ".env" -Key $entry.EnvVar -Value $entry.Directory
        $envItem = [Environment]::GetEnvironmentVariable($entry.EnvVar)
        if ([string]::IsNullOrWhiteSpace($envItem)) {
            [Environment]::SetEnvironmentVariable($entry.EnvVar, $entry.Directory, "Process")
        }
    }
    Write-Host ".env has been updated and process env variables were set."
}
