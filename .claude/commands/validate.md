# Ultimate Validation Command

## Purpose
This command performs comprehensive validation of the Neural SDE Research codebase, ensuring code quality, mathematical correctness, and adherence to best practices.

## Execution Steps

### 1. Code Quality Checks

```bash
# Type checking with mypy
mypy src/ --strict --ignore-missing-imports

# Linting with ruff
ruff check src/ tests/

# Format checking
ruff format --check src/ tests/
```

### 2. Unit Tests

```bash
# Run all tests with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Run only numerical precision tests
pytest tests/ -m numerical -v

# Run stochastic tests with extended tolerances
pytest tests/ -m stochastic -v
```

### 3. Mathematical Validation

Verify the following mathematical properties:

#### 3.1 SDE Well-Posedness
- Drift satisfies linear growth condition
- Diffusion satisfies Lipschitz condition
- Solutions remain finite over integration horizon

#### 3.2 Arbitrage-Free Constraints
- Martingale condition: E[S_T | F_t] = S_t (discounted)
- Positivity: S_t > 0 for all t
- Put-Call parity holds within tolerance

#### 3.3 Path Signature Properties
- Signature dimension matches formula: (d^{k+1} - d) / (d - 1)
- Signature kernel is positive semi-definite
- Level-1 signature equals path increment

### 4. Integration Tests

```bash
# Run full pipeline tests
pytest tests/test_integration.py -v --tb=long

# Test with different random seeds for robustness
for seed in 42 123 456; do
    NSDE_SEED=$seed pytest tests/ -m stochastic -v
done
```

### 5. Memory and Performance Checks

```bash
# Profile memory usage (optional)
python -c "
import jax
import jax.numpy as jnp
from src.models.sde import NeuralSDE
from src.config import settings

key = jax.random.PRNGKey(42)
model = NeuralSDE(state_dim=4, key=key)
ts = jnp.linspace(0, 1, 100)
x0 = jnp.ones(4)

# Warm-up
_ = model(ts, x0, key=key)

# Profile
import time
start = time.time()
for _ in range(10):
    _ = model(ts, x0, key=key)
print(f'Average time per path: {(time.time() - start) / 10:.4f}s')
"
```

### 6. Configuration Validation

```bash
# Verify configuration loads correctly
python -c "
from src.config import settings
print(f'Project: {settings.project_name}')
print(f'TIIE Basis: {settings.market.tiie_basis}')
print(f'Vol Surface Dim: {settings.market.vol_surface_dim}')
print(f'State Dim: {settings.model.state_dim}')
print(f'JAX Backend: {__import__(\"jax\").default_backend()}')
"
```

## Validation Checklist

- [ ] All type hints pass mypy strict mode
- [ ] No linting errors from ruff
- [ ] Code formatted consistently
- [ ] All unit tests pass
- [ ] Stochastic tests pass with tolerance
- [ ] Integration tests complete successfully
- [ ] Memory usage is reasonable (< 8GB for standard operations)
- [ ] Configuration loads without errors

## Quick Validation (CI/CD)

```bash
# One-liner for CI
ruff check src/ && mypy src/ --ignore-missing-imports && pytest tests/ -v -x
```

## Full Validation (Pre-commit)

```bash
# Complete validation suite
make validate  # If Makefile exists, otherwise:
ruff check src/ tests/ && \
ruff format --check src/ tests/ && \
mypy src/ --ignore-missing-imports && \
pytest tests/ -v --cov=src --cov-fail-under=80
```

## Troubleshooting

### Common Issues

1. **JAX not found**: Ensure `jax[cpu]` is installed: `pip install jax[cpu]`

2. **Type errors with JAX arrays**: Add `# type: ignore` for JAX-specific patterns that mypy doesn't understand

3. **Stochastic test failures**: Increase tolerance or number of samples for Monte Carlo tests

4. **Memory errors**: Reduce batch size or use `jax.checkpoint` for gradient computation

### Environment Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -e ".[dev]"

# Verify JAX CPU installation
python -c "import jax; print(jax.devices())"
```

