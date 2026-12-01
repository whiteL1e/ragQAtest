param(
    [switch]$Fix
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = if (Test-Path ".venv\Scripts\python.exe") {
        (Resolve-Path ".venv\Scripts\python.exe").Path
    } else {
        "python"
    }
    if ($Fix) {
        & $python -m ruff check --fix backend eval
        & $python -m ruff format backend eval
        & $python -m ruff check --fix --config backend\pyproject.toml frontend
        & $python -m ruff format --config backend\pyproject.toml frontend
    } else {
        & $python -m ruff check backend eval
        & $python -m ruff format --check backend eval
        & $python -m ruff check --config backend\pyproject.toml frontend
        & $python -m ruff format --check --config backend\pyproject.toml frontend
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Push-Location backend
    try {
        & $python -m pytest -m "not slow" -q
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
    & $python -m py_compile frontend/app.py frontend/api_client.py
} finally {
    Pop-Location
}
