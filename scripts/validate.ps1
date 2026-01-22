# Neural SDE Research - Validation Script (PowerShell)
# =====================================================

Write-Host "Running full validation suite..." -ForegroundColor Cyan

$failed = @()

# Linting
Write-Host "`n[1/4] Running linter (ruff)..." -ForegroundColor Yellow
ruff check src/ tests/
if ($LASTEXITCODE -ne 0) {
    $failed += "Linting"
} else {
    Write-Host "✅ Linting passed" -ForegroundColor Green
}

# Format check
Write-Host "`n[2/4] Checking code format..." -ForegroundColor Yellow
ruff format --check src/ tests/
if ($LASTEXITCODE -ne 0) {
    $failed += "Formatting"
} else {
    Write-Host "✅ Formatting OK" -ForegroundColor Green
}

# Type checking
Write-Host "`n[3/4] Running type checker (mypy)..." -ForegroundColor Yellow
mypy src/ --ignore-missing-imports
if ($LASTEXITCODE -ne 0) {
    $failed += "Type checking"
} else {
    Write-Host "✅ Type checking passed" -ForegroundColor Green
}

# Tests
Write-Host "`n[4/4] Running tests..." -ForegroundColor Yellow
pytest tests/ -v -x
if ($LASTEXITCODE -ne 0) {
    $failed += "Tests"
} else {
    Write-Host "✅ Tests passed" -ForegroundColor Green
}

# Summary
Write-Host "`n" + "="*50 -ForegroundColor Cyan
if ($failed.Count -eq 0) {
    Write-Host "✅ All validation checks passed!" -ForegroundColor Green
    exit 0
} else {
    Write-Host "❌ Validation failed: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}

