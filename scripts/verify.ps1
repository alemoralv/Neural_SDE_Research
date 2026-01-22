# Neural SDE Research - Verification Script (PowerShell)
# =======================================================

Write-Host "Verifying Neural SDE Research installation..." -ForegroundColor Cyan

# Check Python imports
Write-Host "`n[1/4] Checking configuration..." -ForegroundColor Yellow
python -c "from src.config import settings; print(f'✅ Config loaded: {settings.project_name}')"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[2/4] Checking models..." -ForegroundColor Yellow
python -c "from src.models.sde import NeuralSDE; print('✅ Models imported')"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[3/4] Checking market module..." -ForegroundColor Yellow
python -c "from src.market.cde import MarketCDE; print('✅ Market module imported')"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n[4/4] Checking risk module..." -ForegroundColor Yellow
python -c "from src.risk.constraints import ArbitrageFreeConstraint; print('✅ Risk module imported')"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n✅ All modules verified!" -ForegroundColor Green

