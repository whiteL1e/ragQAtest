param(
    [string]$Python = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = if (Test-Path $Python) {
        (Resolve-Path $Python).Path
    } elseif (Test-Path ".venv\Scripts\python.exe") {
        (Resolve-Path ".venv\Scripts\python.exe").Path
    } else {
        "python"
    }

    Write-Host "Starting Qdrant on http://localhost:6333 ..."
    docker compose up -d qdrant
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Qdrant failed to start; run: docker compose up -d qdrant"
    }

    Write-Host "Starting backend on http://localhost:8000 ..."
    Start-Process -FilePath $python `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--reload-dir", "backend", "--host", "0.0.0.0", "--port", "8000", "--reload" `
        -WorkingDirectory $root

    Write-Host "Starting frontend on http://localhost:8501 ..."
    Start-Process -FilePath $python `
        -ArgumentList "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501" `
        -WorkingDirectory $root
} finally {
    Pop-Location
}
