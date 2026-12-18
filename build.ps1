<#
.SYNOPSIS
    Package SafeRide AI as a standalone Windows distributable using PyInstaller.
#>
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Run .\setup.ps1 first."
}

Write-Host "[SafeRide AI] Packaging Windows application with PyInstaller..." -ForegroundColor Cyan
& $VenvPython -m PyInstaller `
    --noconfirm `
    --windowed `
    --name "SafeRideAI" `
    --add-data "configs;configs" `
    --add-data "app\ui\styles;app\ui\styles" `
    --add-data "models\pretrained;models\pretrained" `
    --add-data "data\dataset_registry.json;data" `
    --collect-all mediapipe `
    main.py

Write-Host "[SafeRide AI] Build finished -> dist\SafeRideAI\SafeRideAI.exe" -ForegroundColor Green
