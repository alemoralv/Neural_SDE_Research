# Neural SDE Research

A research-grade implementation of **Neural Stochastic Differential Equations** for financial market simulation using the JAX ecosystem.

## Overview

This project implements Neural SDEs for market modeling, following the formulation:

$$dX(t) = \mu_\theta(X(t), t) \, dt + \sigma_\theta(X(t), t) \, dW(t)$$

where $\mu_\theta$ and $\sigma_\theta$ are neural networks parameterized by $\theta$.

### Key Features

- **Neural SDEs** with learnable drift and diffusion using Equinox
- **Controlled Differential Equations (CDEs)** for processing irregular time series
- **Path Signatures** for feature extraction from sequential data
- **Arbitrage-Free Constraints** ensuring financially meaningful models
- **Risk Metrics** (VaR, ES, Greeks) computed via Monte Carlo

## Installation

### Prerequisites

- Python 3.10+
- 32GB RAM recommended
- CPU-only (GPU optional)

### Setup

**Linux/macOS:**
```bash
# Clone the repository
git clone https://github.com/your-org/Neural_SDE_Research.git
cd Neural_SDE_Research

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Verify installation
python -c "import jax; print(f'JAX devices: {jax.devices()}')"
```

**Windows (PowerShell):**
```powershell
# Clone the repository
git clone https://github.com/your-org/Neural_SDE_Research.git
cd Neural_SDE_Research

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies (signatory is optional, requires PyTorch)
pip install -e ".[dev]"

# Verify installation
python -c "import jax; print(f'JAX devices: {jax.devices()}')"

# Run verification script
.\scripts\verify.ps1
```

> **Note:** The `signatory` package (PyTorch-based) is now optional. We provide a pure JAX implementation in `src/market/signatures.py`. To install with signatory support: `pip install -e ".[dev,signatory]"`

## Project Structure

```
Neural_SDE_Research/
├── src/
│   ├── config.py          # Pydantic configuration
│   ├── market/            # CDE and data processing
│   │   ├── cde.py         # Neural CDE implementation
│   │   ├── data.py        # Data loading utilities
│   │   └── signatures.py  # Path signature computation
│   ├── models/            # Neural SDE architectures
│   │   ├── sde.py         # Core Neural SDE
│   │   ├── latent.py      # Latent SDE models
│   │   └── training.py    # Training utilities
│   └── risk/              # Risk and constraints
│       ├── constraints.py # Arbitrage-free constraints
│       ├── metrics.py     # Risk metrics
│       └── calibration.py # Model calibration
├── tests/                 # Test suite
├── .claude/commands/      # Validation scripts
└── pyproject.toml         # Dependencies
```

## Quick Start

### Basic Neural SDE

```python
import jax
import jax.numpy as jnp
from src.models.sde import NeuralSDE
from src.config import settings

# Initialize model
key = jax.random.PRNGKey(42)
model = NeuralSDE(
    state_dim=4,
    noise_dim=4,
    hidden_dims=[64, 64],
    key=key,
)

# Generate sample paths
ts = jnp.linspace(0, 1, 100)
x0 = jnp.ones(4)
paths = model.sample_paths(ts, x0, num_samples=1000, key=key)

print(f"Generated {paths.shape[0]} paths of shape {paths.shape[1:]}")
```

### Computing Risk Metrics

```python
from src.risk.metrics import compute_all_metrics

# Assuming paths[:, :, 0] contains price paths
price_paths = paths[:, :, 0]
metrics = compute_all_metrics(price_paths)

print(f"VaR (99%): {metrics.var:.4f}")
print(f"Expected Shortfall: {metrics.expected_shortfall:.4f}")
print(f"Max Drawdown: {metrics.max_drawdown:.2%}")
```

### Path Signatures

```python
from src.market.signatures import compute_signature, batch_signatures

# Compute signature of a single path
sig = compute_signature(paths[0], depth=3)

# Batch computation
sigs = batch_signatures(paths, depth=3)
```

## Configuration

Configuration is managed via Pydantic and can be customized through environment variables:

```bash
# Environment variables (prefix: NSDE_)
export NSDE_SEED=42
export NSDE_DEBUG=true
export NSDE_NUMERICAL__DTYPE=float64
```

Key configuration sections:

| Section | Description |
|---------|-------------|
| `market` | TIIE basis, volatility surface dimensions |
| `model` | State/noise dimensions, network architecture |
| `training` | Learning rate, batch size, MC samples |
| `risk` | Martingale tolerance, VaR confidence |
| `numerical` | Precision, stability constants |

Access in code:

```python
from src.config import settings, TIIE_BASIS, VOL_SURFACE_DIM

print(f"TIIE Basis: {settings.market.tiie_basis}")
print(f"Vol Surface: {VOL_SURFACE_DIM}")
```

## Testing

**Linux/macOS:**
```bash
# Run all tests
make test
# or directly:
pytest tests/ -v

# Run with coverage
make test-cov

# Run specific test categories
pytest tests/ -m stochastic  # Stochastic process tests
pytest tests/ -m numerical   # Numerical precision tests
```

**Windows (PowerShell):**
```powershell
# Run all tests
.\scripts\test.ps1

# Run with coverage
.\scripts\test.ps1 -Coverage

# Run stochastic tests only
.\scripts\test.ps1 -Stochastic

# Run fast tests (exclude slow)
.\scripts\test.ps1 -Fast
```

## Mathematical Background

### Neural SDEs

The Neural SDE generalizes classical SDEs by parameterizing coefficients with neural networks:

- **Drift**: $\mu_\theta: \mathbb{R}^d \times [0,T] \to \mathbb{R}^d$
- **Diffusion**: $\sigma_\theta: \mathbb{R}^d \times [0,T] \to \mathbb{R}^{d \times m}$

### Arbitrage-Free Constraints

For financial applications, we enforce:

1. **Martingale Condition**: $\mathbb{E}^Q[e^{-r(T-t)} S_T | \mathcal{F}_t] = S_t$
2. **Positivity**: $S_t > 0$ for all $t$
3. **Moment Conditions**: Finite variance for numerical stability

### Path Signatures

The signature of a path $X: [0,T] \to \mathbb{R}^d$ captures its essential features:

$$\text{Sig}(X)_{t_0, t_1} = \left(1, \int_{t_0}^{t_1} dX, \int_{t_0 < s < t < t_1} dX_s \otimes dX_t, \ldots \right)$$

## Validation

Run the complete validation suite:

**Linux/macOS:**
```bash
# Quick validation
make validate

# Full validation
make validate-full
```

**Windows (PowerShell):**
```powershell
# Full validation suite
.\scripts\validate.ps1

# Individual checks
.\scripts\lint.ps1          # Linting
.\scripts\lint.ps1 -Fix     # Auto-fix linting issues
.\scripts\format.ps1        # Format code
.\scripts\format.ps1 -Check # Check formatting
```

See `.claude/commands/validate.md` for detailed validation steps.

## References

Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. Advances in Neural Information Processing Systems (NeurIPS), 31.

Elstrodt, J. (2018). Maß- und Integrationstheorie (8. Aufl.). Springer Spektrum.

Friedman, A., & Pinsky, M. A. (1973). Asymptotic behavior of solutions of linear stochastic differential systems. Transactions of the American Mathematical Society, 186, 331–358.

Friz, P. K., & Victoir, N. B. (2010). Multidimensional dimensional stochastic processes as rough paths. Cambridge University Press.

Karatzas, I., & Shreve, S. E. (1991). Brownian motion and stochastic calculus (2nd ed.). Springer.

Kidger, P. (2022). On neural differential equations [Doctoral thesis, University of Oxford]. Oxford University Research Archive.

Kidger, P., Foster, J., Li, X., Oberhauser, H., & Lyons, T. (2021). Neural SDEs as infinite-dimensional GANs. Proceedings of the 38th International Conference on Machine Learning (PMLR), 139, 5453–5463.

Lamberton, D., & Lapeyre, B. (2008). Introduction to stochastic calculus applied to finance (2nd ed.). CRC Press.

Le Gall, J.-F. (2016). Brownian motion, martingales, and stochastic calculus. Springer.

Li, X., Wong, T.-L. L., Chen, R. T. Q., & Duvenaud, D. K. (2020). Scalable gradients and variational inference for stochastic differential equations. Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics (AISTATS), 108, 1994–2004.

Mörters, P., & Peres, Y. (2010). Brownian motion. Cambridge University Press.

Øksendal, B. (2003). Stochastic differential equations: An introduction with applications (6th ed.). Springer.

Protter, P. E. (2005). Stochastic integration and differential equations. Springer.

Revuz, D., & Yor, M. (1999). Continuous martingales and Brownian motion (3rd ed.). Springer.

Schilling, R. L. (2017). Measures, integrals and martingales (2nd ed.). Cambridge University Press.

Schilling, R. L., & Partzsch, L. (2012). Brownian motion: An introduction to stochastic processes. De Gruyter.

Shreve, S. E. (2004). Stochastic calculus for finance II: Continuous-time models. Springer.

Williams, D. (1991). Probability with martingales. Cambridge University Press.#   N e u r a l _ S D E _ R e s e a r c h  
 