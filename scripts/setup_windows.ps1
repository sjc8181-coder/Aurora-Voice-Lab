param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Set-Location ..

function Ensure-FfmpegOnPath {
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        Write-Host "ffmpeg already available."
        return
    }

    Write-Host "ffmpeg was not found. Installing Gyan FFmpeg with winget..."
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is not available on this system. Please install ffmpeg manually and add it to PATH."
    }

    & winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements | Out-Null

    $package = Get-ChildItem "$env:LocalAppData\Microsoft\WinGet\Packages" -Directory -Filter "Gyan.FFmpeg*" | Select-Object -First 1
    if ($package) {
        $ffmpegBin = Get-ChildItem $package.FullName -Recurse -Filter ffmpeg.exe -File | Select-Object -First 1
        if ($ffmpegBin) {
            $binDir = $ffmpegBin.Directory.FullName
            if ($env:Path -notlike "*$binDir*") {
                $env:Path = "$binDir;$env:Path"
            }
            Write-Host "ffmpeg installed and found at: $binDir"
            return
        }
    }

    throw "ffmpeg installed, but ffmpeg.exe could not be located automatically. Please add it to PATH manually."
}

Ensure-FfmpegOnPath
& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements.txt
if (-not (Test-Path ".\.env") -and (Test-Path ".\.env.example")) {
    Copy-Item ".env.example" ".env"
}
New-Item -ItemType Directory -Force -Path ".\outputs\voices", ".\outputs\manifests", ".\outputs\tts" | Out-Null

Write-Host "Dependencies installed."
Write-Host "Run: .\scripts\run_windows.ps1"
