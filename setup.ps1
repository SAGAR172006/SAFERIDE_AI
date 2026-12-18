<#
.SYNOPSIS
    SafeRide AI — Windows 11 Environment Setup Script
.DESCRIPTION
    Creates an isolated Python 3.11 virtual environment (.venv), installs pinned
    runtime & training dependencies (CPU PyTorch by default, or pass -Cuda),
    and downloads the official MediaPipe HandLandmarker model.
#>
param(
    [switch]$Cuda
)
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Find-Python311 {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    try {
        $pyOut = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $pyOut) { return $pyOut.Trim() }
    } catch {}
    throw "Python 3.11 was not found. Install Python 3.11 (64-bit) and re-run .\setup.ps1."
}

$Python311 = Find-Python311
Write-Host "[SafeRide AI] Using Python: $Python311" -ForegroundColor Cyan

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[SafeRide AI] Creating virtual environment (.venv)..." -ForegroundColor Cyan
    & $Python311 -m venv .venv
}

$VenvPython = ".\.venv\Scripts\python.exe"
Write-Host "[SafeRide AI] Upgrading pip..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip

if ($Cuda) {
    Write-Host "[SafeRide AI] Installing dependencies with CUDA PyTorch..." -ForegroundColor Cyan
    & $VenvPython -m pip install -r requirements-training.txt
} else {
    Write-Host "[SafeRide AI] Installing dependencies with CPU PyTorch..." -ForegroundColor Cyan
    & $VenvPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-training.txt
}

Write-Host "[SafeRide AI] Downloading official MediaPipe HandLandmarker model..." -ForegroundColor Cyan
& $VenvPython scripts\download_model.py

Write-Host "[SafeRide AI] Setup complete! Run .\run.ps1 to launch SafeRide AI." -ForegroundColor Green
