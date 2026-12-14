param(
    [string]$Python = "python",
    [string]$Node = "node"
)

Set-Location $PSScriptRoot
Set-Location ..

Write-Host "=== AURORA VOICE LAB Runtime Check ==="
Write-Host "Project: $((Get-Location).Path)"

Write-Host ""
Write-Host "[OS / Shell]"
Write-Host "OS: $((Get-CimInstance Win32_OperatingSystem).Caption)"
Write-Host "Edition: $((Get-CimInstance Win32_OperatingSystem).OSArchitecture)"

Write-Host ""
Write-Host "[Python]"
if (Get-Command $Python -ErrorAction SilentlyContinue) {
    & $Python --version
} else {
    Write-Host "Python not found in PATH"
}

Write-Host ""
Write-Host "[Node.js]"
if (Get-Command $Node -ErrorAction SilentlyContinue) {
    & $Node --version
} else {
    Write-Host "Node.js not found in PATH"
}

Write-Host ""
Write-Host "[FFmpeg]"
$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ffmpegCmd) {
    Write-Host "ffmpeg found: $($ffmpegCmd.Source)"
} else {
    Write-Host "ffmpeg not found in PATH"
    $ffmpegPackage = Get-ChildItem "$env:LocalAppData\Microsoft\WinGet\Packages" -Directory -Filter "Gyan.FFmpeg*" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ffmpegPackage) {
        $ffmpegBinary = Get-ChildItem $ffmpegPackage.FullName -Recurse -Filter ffmpeg.exe -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($ffmpegBinary) {
            Write-Host "Detected installed FFmpeg package binary: $($ffmpegBinary.FullName)"
        }
    }
}

Write-Host ""
Write-Host "[CUDA / GPU]"
try {
    $gpuInfo = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits
    if ($LASTEXITCODE -eq 0) {
        Write-Host $gpuInfo
    } else {
        Write-Host "nvidia-smi returned code $LASTEXITCODE"
    }
} catch {
    Write-Host "nvidia-smi unavailable"
}

Write-Host ""
Write-Host "[Python ML runtime]"
$probe = @'
import importlib.util

torch_ok = importlib.util.find_spec("torch") is not None
print("torch_available=", torch_ok)
if torch_ok:
    import torch
    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
'@
$tmp = Join-Path $env:TEMP "aurora_runtime_probe.py"
Set-Content $tmp $probe
& $Python $tmp
Remove-Item $tmp

Write-Host ""
Write-Host "[Project checks]"
foreach ($path in @(".env","requirements.txt","scripts\setup_windows.ps1","scripts\run_windows.ps1","apps\api\src\aurora_api\main.py")) {
    if (Test-Path $path) {
        Write-Host "ok: $path"
    } else {
        Write-Host "missing: $path"
    }
}
