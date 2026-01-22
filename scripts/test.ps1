# Neural SDE Research - Test Script (PowerShell)
# ===============================================

param(
    [switch]$Coverage,
    [switch]$Stochastic,
    [switch]$Numerical,
    [switch]$Fast,
    [string]$Markers = ""
)

Write-Host "Running Neural SDE Research tests..." -ForegroundColor Cyan

$pytestArgs = @("tests/", "-v")

if ($Coverage) {
    $pytestArgs += @("--cov=src", "--cov-report=term-missing", "--cov-report=html")
}

if ($Stochastic) {
    $pytestArgs += @("-m", "stochastic")
}

if ($Numerical) {
    $pytestArgs += @("-m", "numerical")
}

if ($Fast) {
    $pytestArgs += @("-x", "-m", "not slow")
}

if ($Markers) {
    $pytestArgs += @("-m", $Markers)
}

pytest $pytestArgs

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n❌ Tests failed!" -ForegroundColor Red
    exit 1
} else {
    Write-Host "`n✅ All tests passed!" -ForegroundColor Green
}

