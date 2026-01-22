"""
Tests for Neural SDE Models
============================

Tests covering:
- Network architecture shapes
- Forward pass correctness
- Gradient computation
- SDE solving
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from src.config import settings
from src.models.sde import DiffusionNetwork


class TestDriftNetwork:
    """Tests for the drift network."""

    def test_output_shape(self, drift_network, key):
        """Test that drift network produces correct output shape."""
        t = jnp.array(0.5)
        x = jax.random.normal(key, (settings.model.state_dim,))

        output = drift_network(t, x)

        assert output.shape == (settings.model.state_dim,)

    def test_output_finite(self, drift_network, key):
        """Test that drift network produces finite outputs."""
        t = jnp.array(0.5)
        x = jax.random.normal(key, (settings.model.state_dim,))

        output = drift_network(t, x)

        assert jnp.all(jnp.isfinite(output))

    def test_time_dependence(self, drift_network, key):
        """Test that drift depends on time."""
        x = jax.random.normal(key, (settings.model.state_dim,))

        output_t0 = drift_network(jnp.array(0.0), x)
        output_t1 = drift_network(jnp.array(1.0), x)

        # Outputs should be different for different times
        assert not jnp.allclose(output_t0, output_t1)

    def test_gradient_exists(self, drift_network, key):
        """Test that gradients can be computed."""
        t = jnp.array(0.5)
        x = jax.random.normal(key, (settings.model.state_dim,))

        def loss_fn(model):
            return jnp.sum(model(t, x) ** 2)

        import equinox as eqx

        grads = eqx.filter_grad(loss_fn)(drift_network)

        # Check that gradients are computed
        assert grads is not None


class TestDiffusionNetwork:
    """Tests for the diffusion network."""

    @pytest.mark.parametrize("noise_type", ["scalar", "diagonal", "general"])
    def test_output_shape(self, key, noise_type):
        """Test output shape for different noise types."""
        state_dim = settings.model.state_dim
        noise_dim = settings.model.brownian_dim

        key1, key2 = jax.random.split(key)

        network = DiffusionNetwork(
            state_dim=state_dim,
            noise_dim=noise_dim,
            hidden_dims=[32],
            noise_type=noise_type,
            key=key1,
        )

        t = jnp.array(0.5)
        x = jax.random.normal(key2, (state_dim,))
        output = network(t, x)

        if noise_type == "scalar" or noise_type == "diagonal":
            expected_shape = (state_dim,)
        else:  # general
            expected_shape = (state_dim, noise_dim)

        assert output.shape == expected_shape

    def test_positivity(self, diffusion_network, key):
        """Test that diffusion is always positive."""
        t = jnp.array(0.5)
        x = jax.random.normal(key, (settings.model.state_dim,))

        output = diffusion_network(t, x)

        assert jnp.all(output > 0)


class TestNeuralSDE:
    """Tests for the complete Neural SDE model."""

    @pytest.mark.stochastic
    def test_path_generation(self, neural_sde, sample_times, key):
        """Test that SDE generates valid paths."""
        x0 = jnp.ones(settings.model.state_dim)

        path = neural_sde(sample_times, x0, key=key)

        assert path.shape == (len(sample_times), settings.model.state_dim)
        assert jnp.all(jnp.isfinite(path))

    @pytest.mark.stochastic
    def test_initial_condition(self, neural_sde, sample_times, key):
        """Test that paths start at initial condition."""
        x0 = jnp.array([1.0, 2.0, 3.0, 4.0])

        path = neural_sde(sample_times, x0, key=key)

        assert jnp.allclose(path[0], x0)

    @pytest.mark.stochastic
    def test_batch_sampling(self, neural_sde, sample_times, key):
        """Test batch path generation."""
        x0 = jnp.ones(settings.model.state_dim)
        num_samples = 50

        paths = neural_sde.sample_paths(sample_times, x0, num_samples, key=key)

        assert paths.shape == (num_samples, len(sample_times), settings.model.state_dim)

    @pytest.mark.stochastic
    def test_path_randomness(self, neural_sde, sample_times, key):
        """Test that different keys produce different paths."""
        x0 = jnp.ones(settings.model.state_dim)

        key1, key2 = jax.random.split(key)
        path1 = neural_sde(sample_times, x0, key=key1)
        path2 = neural_sde(sample_times, x0, key=key2)

        # Paths should be different
        assert not jnp.allclose(path1, path2)

    @pytest.mark.stochastic
    def test_reproducibility(self, neural_sde, sample_times, key):
        """Test that same key produces same paths."""
        x0 = jnp.ones(settings.model.state_dim)

        path1 = neural_sde(sample_times, x0, key=key)
        path2 = neural_sde(sample_times, x0, key=key)

        assert jnp.allclose(path1, path2)


class TestLatentSDE:
    """Tests for Latent SDE model."""

    def test_forward_pass(self, latent_sde, sample_times, key):
        """Test forward pass produces valid outputs."""
        T = len(sample_times)
        d = 4  # input_dim
        xs = jax.random.normal(key, (T, d))

        key1, key2 = jax.random.split(key)
        x_recon, kl = latent_sde(sample_times, xs, key=key1)

        assert x_recon.shape == xs.shape
        assert jnp.isscalar(kl) or kl.shape == ()
        assert kl >= 0  # KL divergence is non-negative

    @pytest.mark.stochastic
    def test_generation(self, latent_sde, sample_times, key):
        """Test generation from prior."""
        num_samples = 10

        samples = latent_sde.generate(sample_times, num_samples, key=key)

        assert samples.shape == (num_samples, len(sample_times), 4)
        assert jnp.all(jnp.isfinite(samples))
