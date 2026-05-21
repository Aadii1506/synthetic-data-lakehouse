# Start full Docker stack (Airflow + Ollama + Postgres + Dashboard)
# Usage: .\scripts\start_stack.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example — review DATA_SOURCE and Kaggle keys."
}

Write-Host "`n=== Starting Docker stack ===" -ForegroundColor Cyan
docker compose -f docker/docker-compose.yml up -d --build

Write-Host "`n=== Waiting for Ollama ===" -ForegroundColor Cyan
.\etl_env\Scripts\python.exe scripts\wait_for_ollama.py http://localhost:11434

Write-Host "`n=== Fetching real data (openapi) ===" -ForegroundColor Cyan
$env:OLLAMA_MOCK = "false"
$env:DATA_SOURCE = "openapi"
.\etl_env\Scripts\python.exe scripts\fetch_real_data.py --source openapi

Write-Host "`n=== Open in browser ===" -ForegroundColor Green
Write-Host "  Airflow:    http://localhost:8080  (admin / admin)"
Write-Host "  Dashboard:  http://localhost:8501"
Write-Host "  Ollama:     http://localhost:11434"
Write-Host "  Postgres:   localhost:5433"
Write-Host "`nRun pipeline locally:"
Write-Host "  .\etl_env\Scripts\python.exe scripts\run_local_pipeline.py"
Write-Host ""
