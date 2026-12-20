<#
.SYNOPSIS
  Start the web app on Windows, wait until it is healthy, open the browser. Ctrl+C stops it.

.PARAMETER Port
  Port to serve on. Default: MMI_PORT from .env, else 5055.

.PARAMETER Bind
  Address to bind. Default: MMI_HOST from .env, else 127.0.0.1.

.PARAMETER NoBrowser
  Do not open the browser (for CI and remote shells).

.PARAMETER Timeout
  Seconds to wait for the health check before giving up. Default: 120.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run.ps1 -Port 8080
.NOTES
  @file run.ps1
  @brief Windows launcher: start, health-check, open browser, stop on Ctrl+C.
  @author nitya
#>
param(
    [int]$Port = 0,
    [string]$Bind = "",
    [switch]$NoBrowser,
    [int]$Timeout = 120
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "No .venv found. Run .\setup.ps1 first." -ForegroundColor Red
    exit 1
}

# Load .env (KEY=VALUE lines) into this process; command-line options override it.
if (Test-Path .env) {
    foreach ($line in Get-Content .env) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
            Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2]
        }
    }
}
if ($Port -gt 0) { $env:MMI_PORT = "$Port" }
if ($Bind) { $env:MMI_HOST = $Bind }
if (-not $env:MMI_PORT) { $env:MMI_PORT = "5055" }
if (-not $env:MMI_HOST) { $env:MMI_HOST = "127.0.0.1" }

# Health checks always go to IPv4 loopback, also when binding 0.0.0.0.
$probeHost = if ($env:MMI_HOST -eq "0.0.0.0") { "127.0.0.1" } else { $env:MMI_HOST }
$url = "http://${probeHost}:$($env:MMI_PORT)"

Write-Host "==> Starting web app on $($env:MMI_HOST):$($env:MMI_PORT)" -ForegroundColor Cyan
$server = Start-Process -FilePath $venvPython -ArgumentList "run.py", "serve" -NoNewWindow -PassThru

try {
    $deadline = (Get-Date).AddSeconds($Timeout)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        if ($server.HasExited) { throw "The server exited with code $($server.ExitCode) before it became healthy." }
        $health = $null
        try { $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 2 } catch { }
        if ($null -eq $health) { Start-Sleep -Milliseconds 500; continue }
        if ($health.status -eq "ok") { $healthy = $true; break }
        throw "Health check says '$($health.status)': no trained artifacts. Run .\setup.ps1."
    }
    if (-not $healthy) { throw "The server did not become healthy within $Timeout s." }

    Write-Host "==> Ready: $url  (artifact version $($health.version))" -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process $url }
    Write-Host "Press Ctrl+C to stop."
    Wait-Process -Id $server.Id
}
finally {
    if (-not $server.HasExited) {
        Write-Host "==> Stopping web app" -ForegroundColor Cyan
        Stop-Process -Id $server.Id -Force
    }
}
