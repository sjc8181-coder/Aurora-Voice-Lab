param(
    [string]$Host = "127.0.0.1",
    [int]$Port = 7860,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Set-Location ..

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    $package = Get-ChildItem "$env:LocalAppData\Microsoft\WinGet\Packages" -Directory -Filter "Gyan.FFmpeg*" | Select-Object -First 1
    if ($package) {
        $ffmpegBin = Get-ChildItem $package.FullName -Recurse -Filter ffmpeg.exe -File | Select-Object -First 1
        if ($ffmpegBin) {
            $binDir = $ffmpegBin.Directory.FullName
            if ($env:Path -notlike "*$binDir*") {
                $env:Path = "$binDir;$env:Path"
            }
        }
    }
}

$apiSrc = (Resolve-Path ".\apps\api\src").Path
$pkgSrc = (Resolve-Path ".\packages").Path
$env:PYTHONPATH = "$apiSrc;$pkgSrc;$env:PYTHONPATH"

& $Python -m uvicorn aurora_api.main:app --host $Host --port $Port --reload
