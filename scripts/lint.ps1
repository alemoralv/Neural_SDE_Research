# Neural SDE Research - Lint Script (PowerShell)
# ===============================================

param(
    [switch]$Fix
)

if ($Fix) {
    Write-Host "Running linter with auto-fix..." -ForegroundColor Cyan
    ruff check src/ tests/ --fix
} else {
    Write-Host "Running linter..." -ForegroundColor Cyan
    ruff check src/ tests/
}

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n❌ Linting failed!" -ForegroundColor Red
    exit 1
} else {
    Write-Host "`n✅ Linting passed!" -ForegroundColor Green
}

