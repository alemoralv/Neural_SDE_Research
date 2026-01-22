# Windows Setup Guide

This guide provides Windows-specific instructions for the Neural SDE Research project.

## Prerequisites

- **Python 3.10+** (Python 3.12 recommended)
- **PowerShell 5.1+** (comes with Windows 10/11)
- **Git for Windows** (optional, for version control)

## Installation Steps

### 1. Create Virtual Environment

```powershell
# Navigate to project directory
cd C:\Users\alexm\projects\NSDEs

# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\Activate.ps1
```

If you get an execution policy error, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. Install Dependencies

```powershell
# Install core dependencies (JAX-only, no PyTorch required)
pip install -e ".[dev]"

# Optional: Install with signatory support (requires PyTorch)
# pip install -e ".[dev,signatory]"
```

**Note:** The `signatory` package requires PyTorch. Since we provide a pure JAX implementation of path signatures in `src/market/signatures.py`, `signatory` is optional.

### 3. Verify Installation

```powershell
# Run verification script
.\scripts\verify.ps1

# Or manually check:
python -c "import jax; print(f'JAX devices: {jax.devices()}')"
python -c "from src.config import settings; print(f'Config loaded: {settings.project_name}')"
```

## Common Commands

### Testing

```powershell
# Run all tests
.\scripts\test.ps1

# Run with coverage
.\scripts\test.ps1 -Coverage

# Run only stochastic tests
.\scripts\test.ps1 -Stochastic

# Run only numerical tests
.\scripts\test.ps1 -Numerical

# Run fast tests (skip slow ones)
.\scripts\test.ps1 -Fast
```

### Code Quality

```powershell
# Run full validation
.\scripts\validate.ps1

# Linting
.\scripts\lint.ps1          # Check
.\scripts\lint.ps1 -Fix     # Auto-fix

# Formatting
.\scripts\format.ps1        # Format code
.\scripts\format.ps1 -Check # Check only
```

### Direct Python Commands

If you prefer not to use PowerShell scripts:

```powershell
# Tests
pytest tests/ -v

# Linting
ruff check src/ tests/

# Type checking
mypy src/ --ignore-missing-imports

# Formatting
ruff format src/ tests/
```

## Troubleshooting

### Issue: `make` command not found

**Solution:** Use PowerShell scripts instead:
- `make verify` → `.\scripts\verify.ps1`
- `make test` → `.\scripts\test.ps1`
- `make validate` → `.\scripts\validate.ps1`

### Issue: Signatory installation fails

**Solution:** Signatory is optional. The project includes a pure JAX implementation:
```python
from src.market.signatures import compute_signature, batch_signatures
```

If you need signatory, install PyTorch first:
```powershell
pip install torch
pip install -e ".[signatory]"
```

### Issue: PowerShell execution policy

**Error:** `cannot be loaded because running scripts is disabled`

**Solution:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Issue: JAX not detecting CPU

**Solution:** Verify JAX installation:
```powershell
python -c "import jax; print(jax.devices())"
```

Should show: `[CpuDevice(id=0)]`

### Issue: Import errors

**Solution:** Ensure you're in the project root and virtual environment is activated:
```powershell
# Check current directory
pwd

# Should be: C:\Users\alexm\projects\NSDEs

# Verify virtual environment
python --version
where python  # Should point to .venv\Scripts\python.exe
```

## Alternative: Using WSL

If you prefer a Linux-like environment:

1. Install WSL2 (Windows Subsystem for Linux)
2. Use Linux commands and Makefile as documented in README.md

## IDE Setup

### VS Code

1. Install Python extension
2. Select Python interpreter: `.venv\Scripts\python.exe`
3. Install recommended extensions:
   - Pylance (type checking)
   - Ruff (linting/formatting)

### PyCharm

1. Open project
2. File → Settings → Project → Python Interpreter
3. Select `.venv\Scripts\python.exe`
4. Enable Ruff as external tool

## Performance Notes

- JAX CPU performance is optimized but slower than GPU
- For large Monte Carlo simulations, consider:
  - Reducing batch size
  - Using `jax.checkpoint` for memory efficiency
  - Running on Linux/WSL for better performance

## Getting Help

- Check `.claude/commands/validate.md` for validation details
- Review test files in `tests/` for usage examples
- See `src/config.py` for configuration options

