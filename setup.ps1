<#
.SYNOPSIS
  One-command setup on Windows: Python env from the lock file, .env, artifact check.

.DESCRIPTION
  Creates .venv with the Python version in .python-version (uv downloads it if needed),
  installs exactly the packages in requirements.txt, copies .env.example to .env and checks
  that the committed, pre-trained artifacts are present.

.PARAMETER Recreate
  Delete and rebuild .venv from scratch.

.PARAMETER WithData
  Also unpack nyc-taxi-trip-duration.zip (Kaggle) into data/raw and download the TLC
  taxi-zone shapefile. Only needed to retrain with `python run.py pipeline`.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
.NOTES
  @file setup.ps1
  @brief One-command environment setup for Windows.
  @author nitya
#>
param(
    [switch]$Recreate,
    [switch]$WithData
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string]$Label, [scriptblock]$Command) {
    Write-Host "==> $Label" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed ($Label), exit code $LASTEXITCODE" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. Install it, then re-run this script:" -ForegroundColor Red
    Write-Host "  https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
}

$python = (Get-Content .python-version -Raw).Trim()
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($Recreate -and (Test-Path .venv)) {
    Write-Host "==> Removing existing .venv" -ForegroundColor Cyan
    Remove-Item -Recurse -Force .venv
}
if (-not (Test-Path $venvPython)) {
    Invoke-Step "Creating .venv with Python $python" { uv venv .venv --python $python }
}
Invoke-Step "Installing locked dependencies (requirements.txt)" { uv pip sync requirements.txt --python $venvPython }

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "==> Created .env from .env.example" -ForegroundColor Cyan
}

if ($WithData) {
    Invoke-Step "Unpacking Kaggle data and taxi zones" { & $venvPython run.py setup-data }
}

Invoke-Step "Checking the trained artifacts" {
    & $venvPython -c "from src.models.artifacts import latest_version; from src.utils.config import load_config; v = latest_version(load_config().path('artifacts_dir')); print('Artifact version:', v) if v else exit('No trained artifacts in artifacts/. Run: python run.py pipeline')"
}

Write-Host ""
Write-Host "Setup complete. Start the app with: .\run.ps1" -ForegroundColor Green
