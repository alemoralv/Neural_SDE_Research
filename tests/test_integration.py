"""
Integration Tests
==================

End-to-end tests verifying the complete pipeline:
- Model creation → training → inference
- CDE processing → SDE solving → risk computation
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from src.config import settings


class TestModelPipeline:
    """Tests for the complete model pipeline."""

    @pytest.mark.slow
    @pytest.mark.stochastic
    def test_latent_sde_training_step(self, latent_sde, sample_times, key):
        """Test a complete training step."""
        import equinox as eqx

        from src.models.training import create_optimizer, train_step

        # Generate synthetic data
        T = len(sample_times)
        d = 4
        key1, key2, key3 = jax.random.split(key, 3)
        xs = jax.random.normal(key1, (T, d))

        # Create optimizer
        optimizer = create_optimizer(learning_rate=1e-3)
        opt_state = optimizer.init(eqx.filter(latent_sde, eqx.is_array))

        # Run training step
        new_model, new_opt_state, metrics = train_step(
            latent_sde,
            opt_state,
            optimizer,
            sample_times,
            xs,
            key=key2,
            step=0,
        )

        # Check metrics exist
        assert "loss/total" in metrics
        assert "loss/reconstruction" in metrics
        assert "loss/kl" in metrics
        assert "grad_norm" in metrics

        # Check loss is finite
        assert jnp.isfinite(metrics["loss/total"])

    @pytest.mark.stochastic
    def test_neural_sde_risk_pipeline(self, neural_sde, sample_times, key):
        """Test generating paths and computing risk metrics."""
        from src.risk.metrics import compute_all_metrics

        # Initial condition (e.g., stock price)
        x0 = jnp.array([100.0, 100.0, 100.0, 100.0])

        # Generate sample paths
        paths = neural_sde.sample_paths(sample_times, x0, num_samples=100, key=key)

        # Take first dimension as price
        price_paths = paths[:, :, 0]

        # Compute risk metrics
        metrics = compute_all_metrics(price_paths)

        # Check all metrics are finite
        assert jnp.isfinite(metrics.var)
        assert jnp.isfinite(metrics.expected_shortfall)
        assert jnp.isfinite(metrics.sharpe_ratio)
        assert jnp.isfinite(metrics.max_drawdown)
        assert jnp.isfinite(metrics.volatility)


class TestCDEPipeline:
    """Tests for CDE processing pipeline."""

    def test_cde_forward_pass(self, key, sample_times):
        """Test complete CDE forward pass."""
        from src.market.cde import MarketCDE, create_cde_interpolation

        key1, key2 = jax.random.split(key)

        # Create model
        input_dim = 3
        hidden_dim = 16
        output_dim = 2

        model = MarketCDE(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            key=key1,
        )

        # Create synthetic control path
        T = len(sample_times)
        control_path = jax.random.normal(key2, (T, input_dim))

        # Create interpolation
        coeffs = create_cde_interpolation(sample_times, control_path, method="linear")

        # Forward pass
        output = model(sample_times, coeffs)

        assert output.shape == (T, output_dim)
        assert jnp.all(jnp.isfinite(output))


class TestConfigIntegration:
    """Tests for configuration integration."""

    def test_settings_jax_dtype(self):
        """Test JAX dtype configuration."""
        dtype = settings.numerical.jax_dtype

        # Should be a valid JAX dtype
        x = jnp.array([1.0], dtype=dtype)
        assert x.dtype == dtype

    def test_settings_directories(self, tmp_path):
        """Test directory creation."""
        from src.config import Settings

        # Create settings with temporary directories
        s = Settings(
            data_dir=tmp_path / "data",
            output_dir=tmp_path / "outputs",
            checkpoint_dir=tmp_path / "checkpoints",
        )

        s.create_directories()

        assert s.data_dir.exists()
        assert s.output_dir.exists()
        assert s.checkpoint_dir.exists()


class TestNumericalStability:
    """Tests for numerical stability."""

    @pytest.mark.numerical
    def test_drift_stability_extreme_inputs(self, drift_network, key):
        """Test drift network handles extreme inputs."""
        t = jnp.array(0.5)

        # Test with large inputs
        x_large = jnp.ones(settings.model.state_dim) * 1000
        output_large = drift_network(t, x_large)
        assert jnp.all(jnp.isfinite(output_large))

        # Test with small inputs
        x_small = jnp.ones(settings.model.state_dim) * 1e-6
        output_small = drift_network(t, x_small)
        assert jnp.all(jnp.isfinite(output_small))

    @pytest.mark.numerical
    def test_signature_stability(self, key):
        """Test signature computation stability."""
        from src.market.signatures import compute_signature

        # Create path with small increments
        T, d = 100, 3
        small_path = jax.random.normal(key, (T, d)) * 1e-8
        small_path = jnp.cumsum(small_path, axis=0)

        sig = compute_signature(small_path, depth=3)

        assert jnp.all(jnp.isfinite(sig))
