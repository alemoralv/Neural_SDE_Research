# Scripts Directory

This directory contains platform-specific scripts for common development tasks.

## PowerShell Scripts (Windows)

All scripts are designed for PowerShell 5.1+ and can be run from the project root:

```powershell
# Verification
.\scripts\verify.ps1

# Testing
.\scripts\test.ps1
.\scripts\test.ps1 -Coverage
.\scripts\test.ps1 -Stochastic

# Code Quality
.\scripts\lint.ps1
.\scripts\lint.ps1 -Fix
.\scripts\format.ps1
.\scripts\format.ps1 -Check

# Full Validation
.\scripts\validate.ps1
```

## Script Descriptions

### `verify.ps1`
Verifies that all modules can be imported correctly. Quick sanity check after installation.

### `test.ps1`
Runs the test suite with various options:
- `-Coverage`: Generate coverage report
- `-Stochastic`: Run only stochastic tests
- `-Numerical`: Run only numerical precision tests
- `-Fast`: Skip slow tests
- `-Markers "marker1 or marker2"`: Custom pytest markers

### `lint.ps1`
Runs ruff linter:
- Default: Check for issues
- `-Fix`: Auto-fix issues where possible

### `format.ps1`
Formats code with ruff:
- Default: Format code
- `-Check`: Check formatting without modifying files

### `validate.ps1`
Runs complete validation suite:
1. Linting (ruff check)
2. Format checking
3. Type checking (mypy)
4. Tests (pytest)

## Linux/macOS Alternative

On Linux/macOS, use the Makefile instead:
```bash
make verify
make test
make validate
```

See `Makefile` in project root for all available commands.

