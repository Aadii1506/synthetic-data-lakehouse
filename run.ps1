# One-command runner for Synthetic Data Lakehouse
# Usage:
#   .\run.ps1                      # Full pipeline (Ollama on host)
#   .\run.ps1 -WithDocker          # Docker + pipeline + dashboard
#   .\run.ps1 -WithDocker -OpenBrowser

param(
    [switch]$WithDocker,
    [switch]$WithDashboard,
    [switch]$OpenBrowser,
    [string]$Source = "",
    [switch]$SkipFetch,
    [switch]$SkipSdv
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = ".\etl_env\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$args = @("run.py")
if ($WithDocker) { $args += "--with-docker" }
if ($WithDashboard) { $args += "--with-dashboard" }
if ($OpenBrowser) { $args += "--open-browser" }
if ($Source) { $args += "--source", $Source }
if ($SkipFetch) { $args += "--skip-fetch" }
if ($SkipSdv) { $args += "--skip-sdv" }

& $python @args
