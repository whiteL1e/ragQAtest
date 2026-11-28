param(
    [string]$Python = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not (Test-Path $Python)) { $Python = "python" }
    Write-Host "Starting backend on http://localhost:8000 ..."
    Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000" -WorkingDirectory "backend"
    Write-Host "Starting frontend on http://localhost:8501 ..."
    Start-Process -FilePath $Python -ArgumentList "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501"
    Write-Host "Ensure Qdrant is running: docker compose up -d qdrant"
} finally {
    Pop-Location
}
