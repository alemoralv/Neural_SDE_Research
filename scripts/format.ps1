# Neural SDE Research - Format Script (PowerShell)
# =================================================

param(
    [switch]$Check
)

if ($Check) {
    Write-Host "Checking code format..." -ForegroundColor Cyan
    ruff format --check src/ tests/
} else {
    Write-Host "Formatting code..." -ForegroundColor Cyan
    ruff format src/ tests/
}

if ($LASTEXITCODE -ne 0) {
    if ($Check) {
        Write-Host "`n❌ Code formatting check failed!" -ForegroundColor Red
        Write-Host "Run: .\scripts\format.ps1 to auto-format" -ForegroundColor Yellow
    } else {
        Write-Host "`n❌ Formatting failed!" -ForegroundColor Red
    }
    exit 1
} else {
    if ($Check) {
        Write-Host "`n✅ Code formatting OK!" -ForegroundColor Green
    } else {
        Write-Host "`n✅ Code formatted!" -ForegroundColor Green
    }
}

