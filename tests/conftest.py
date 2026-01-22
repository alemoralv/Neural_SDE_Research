"""
Pytest Configuration and Shared Fixtures
=========================================

Provides:
- JAX PRNG key fixtures
- Sample data generators
- Model fixtures
- Numerical tolerance settings
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from src.config import settings


# =============================================================================
# Configuration
# =============================================================================


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "stochastic: mark test as involving stochastic processes")
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "numerical: mark test as numerical precision test")


# =============================================================================
# PRNG Key Fixtures
# =============================================================================


@pytest.fixture
def key():
    """Provide a deterministic JAX PRNG key for reproducibility."""
    return jax.random.PRNGKey(42)


@pytest.fixture
def key_sequence(key):
    """Provide a sequence of PRNG keys."""
    return jax.random.split(key, 10)


# =============================================================================
# Data Fixtures
# =============================================================================


@pytest.fixture
def sample_times():
    """Sample time grid for testing."""
    return jnp.linspace(0, 1, 101)


@pytest.fixture
def sample_path(key, sample_times):
    """Generate a sample random walk path matching sample_times length."""
    T = len(sample_times)
    d = 4
    increments = jax.random.normal(key, (T - 1, d)) * 0.01
    # Start at zero and cumsum increments
    path = jnp.concatenate([jnp.zeros((1, d)), jnp.cumsum(increments, axis=0)], axis=0)
    return path


@pytest.fixture
def sample_brownian_path(key, sample_times):
    """Generate a sample Brownian motion path."""
    dt = jnp.diff(sample_times)
    d = settings.model.brownian_dim

    key1, key2 = jax.random.split(key)
    increments = jax.random.normal(key1, (len(dt), d)) * jnp.sqrt(dt)[:, None]

    path = jnp.concatenate([jnp.zeros((1, d)), jnp.cumsum(increments, axis=0)], axis=0)

    return path


@pytest.fixture
def sample_gbm_path(key, sample_times):
    """Generate a sample Geometric Brownian Motion path."""
    S0 = 100.0
    mu = 0.05
    sigma = 0.2

    dt = jnp.diff(sample_times)
    n_steps = len(dt)

    # Generate log-returns
    dW = jax.random.normal(key, (n_steps,)) * jnp.sqrt(dt)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * dW

    # Compute prices
    log_prices = jnp.concatenate([jnp.array([jnp.log(S0)]), jnp.cumsum(log_returns)])
    prices = jnp.exp(log_prices)

    return prices[:, None]  # Shape (T, 1)


# =============================================================================
# Model Fixtures
# =============================================================================


@pytest.fixture
def drift_network(key):
    """Create a sample drift network."""
    from src.models.sde import DriftNetwork

    return DriftNetwork(
        state_dim=settings.model.state_dim,
        hidden_dims=[32, 32],
        key=key,
    )


@pytest.fixture
def diffusion_network(key):
    """Create a sample diffusion network."""
    from src.models.sde import DiffusionNetwork

    return DiffusionNetwork(
        state_dim=settings.model.state_dim,
        noise_dim=settings.model.brownian_dim,
        hidden_dims=[32, 32],
        noise_type="diagonal",
        key=key,
    )


@pytest.fixture
def neural_sde(key):
    """Create a sample Neural SDE model."""
    from src.models.sde import NeuralSDE

    return NeuralSDE(
        state_dim=settings.model.state_dim,
        noise_dim=settings.model.brownian_dim,
        hidden_dims=[32, 32],
        key=key,
    )


@pytest.fixture
def latent_sde(key):
    """Create a sample Latent SDE model."""
    from src.models.latent import LatentSDE

    return LatentSDE(
        input_dim=4,
        latent_dim=8,
        hidden_dim=32,
        key=key,
    )


# =============================================================================
# Numerical Tolerances
# =============================================================================


@pytest.fixture
def rtol():
    """Relative tolerance for numerical comparisons."""
    return 1e-5


@pytest.fixture
def atol():
    """Absolute tolerance for numerical comparisons."""
    return 1e-7


@pytest.fixture
def stochastic_rtol():
    """Relative tolerance for stochastic tests (looser)."""
    return 0.1


@pytest.fixture
def stochastic_atol():
    """Absolute tolerance for stochastic tests (looser)."""
    return 0.05


# =============================================================================
# Utility Functions
# =============================================================================


def assert_array_close(actual, expected, rtol=1e-5, atol=1e-7):
    """Assert two arrays are close within tolerances."""
    assert jnp.allclose(actual, expected, rtol=rtol, atol=atol), (
        f"Arrays not close:\n"
        f"  Max abs diff: {jnp.max(jnp.abs(actual - expected))}\n"
        f"  Max rel diff: {jnp.max(jnp.abs(actual - expected) / (jnp.abs(expected) + 1e-10))}"
    )


def assert_positive(array):
    """Assert all elements are positive."""
    assert jnp.all(array > 0), f"Found non-positive elements: min={jnp.min(array)}"


def assert_finite(array):
    """Assert all elements are finite."""
    assert jnp.all(jnp.isfinite(array)), "Found non-finite elements"
