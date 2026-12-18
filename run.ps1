<#
.SYNOPSIS
    Launch SafeRide AI desktop application using the isolated .venv Python 3.11 environment.
#>
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Run .\setup.ps1 first."
}

& $VenvPython main.py
