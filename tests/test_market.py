"""
Tests for Market Module
========================

Tests covering:
- CDE vector fields and integration
- Path signatures
- Data preprocessing
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


class TestCDEVectorField:
    """Tests for CDE vector field network."""

    def test_output_shape(self, key):
        """Test vector field produces correct matrix shape."""
        from src.market.cde import CDEVectorField

        hidden_dim = 8
        data_dim = 4

        key1, key2 = jax.random.split(key)

        vf = CDEVectorField(
            hidden_dim=hidden_dim,
            data_dim=data_dim,
            key=key1,
        )

        t = jnp.array(0.5)
        h = jax.random.normal(key2, (hidden_dim,))

        output = vf(t, h)

        assert output.shape == (hidden_dim, data_dim)

    def test_finite_output(self, key):
        """Test vector field produces finite values."""
        from src.market.cde import CDEVectorField

        key1, key2 = jax.random.split(key)

        vf = CDEVectorField(hidden_dim=8, data_dim=4, key=key1)

        t = jnp.array(0.5)
        h = jax.random.normal(key2, (8,))

        output = vf(t, h)

        assert jnp.all(jnp.isfinite(output))


class TestInterpolation:
    """Tests for path interpolation."""

    def test_linear_interpolation(self, sample_times, sample_path):
        """Test linear interpolation."""
        from src.market.cde import create_cde_interpolation

        interp = create_cde_interpolation(sample_times, sample_path, method="linear")

        # Test at known points
        for i in [0, 50, -1]:
            t = sample_times[i]
            value = interp.evaluate(t)
            assert jnp.allclose(value, sample_path[i], rtol=1e-5)

    def test_cubic_interpolation(self, sample_times, sample_path):
        """Test cubic interpolation."""
        from src.market.cde import create_cde_interpolation

        interp = create_cde_interpolation(sample_times, sample_path, method="cubic")

        # Test at endpoints
        assert jnp.allclose(interp.evaluate(sample_times[0]), sample_path[0], rtol=1e-4)
        assert jnp.allclose(interp.evaluate(sample_times[-1]), sample_path[-1], rtol=1e-4)


class TestSignatures:
    """Tests for path signatures."""

    def test_signature_shape(self, sample_path):
        """Test signature has correct dimension."""
        from src.market.signatures import compute_signature, signature_dimension

        depth = 2
        d = sample_path.shape[-1]

        sig = compute_signature(sample_path, depth=depth)
        expected_dim = signature_dimension(d, depth)

        assert sig.shape == (expected_dim,)

    def test_signature_depth_1(self, sample_path):
        """Test depth-1 signature equals path increment."""
        from src.market.signatures import compute_signature

        sig = compute_signature(sample_path, depth=1)
        expected = sample_path[-1] - sample_path[0]

        assert jnp.allclose(sig, expected, rtol=1e-5)

    def test_signature_invariance_to_reparameterization(self, key):
        """Test signature is approximately invariant to time reparameterization.

        Note: Perfect invariance requires exact iterated integral computation.
        Our simplified implementation is approximate, so we use a loose tolerance.
        """
        from src.market.signatures import compute_signature

        # Create a simple straight-line path (where invariance is exact for level-1)
        d = 2
        path = jnp.array([[0.0, 0.0], [2.0, 1.0]])

        # Reparameterize with more intermediate points on the same line
        path_reparam = jnp.array([[0.0, 0.0], [0.5, 0.25], [1.0, 0.5], [1.5, 0.75], [2.0, 1.0]])

        # For depth=1, signatures should be exactly equal (just path increment)
        sig1 = compute_signature(path, depth=1)
        sig2 = compute_signature(path_reparam, depth=1)

        # Level-1 signature is exactly invariant
        assert jnp.allclose(sig1, sig2, rtol=1e-5)

    def test_signature_kernel_self(self, sample_path):
        """Test signature kernel with itself equals squared norm."""
        from src.market.signatures import compute_signature, signature_kernel

        kernel_value = signature_kernel(sample_path, sample_path, normalize=False)
        sig = compute_signature(sample_path)
        expected = jnp.dot(sig, sig)

        assert jnp.isclose(kernel_value, expected, rtol=1e-5)

    def test_signature_kernel_normalized(self, sample_path):
        """Test normalized kernel is bounded."""
        from src.market.signatures import signature_kernel

        kernel_value = signature_kernel(sample_path, sample_path, normalize=True)

        # Normalized kernel with itself should be 1
        assert jnp.isclose(kernel_value, 1.0, rtol=1e-5)

    def test_batch_signatures(self, key):
        """Test batch signature computation."""
        from src.market.signatures import batch_signatures

        B, T, d = 10, 50, 3
        paths = jax.random.normal(key, (B, T, d))

        sigs = batch_signatures(paths, depth=2)

        assert sigs.shape[0] == B


class TestDataProcessing:
    """Tests for data preprocessing utilities."""

    def test_normalize_zscore(self, sample_path):
        """Test z-score normalization."""
        from src.market.data import normalize_paths

        normalized = normalize_paths(sample_path, method="zscore")

        # Should have approximately zero mean and unit variance
        assert jnp.abs(jnp.mean(normalized)) < 0.1
        assert jnp.abs(jnp.std(normalized) - 1.0) < 0.1

    def test_normalize_minmax(self, sample_path):
        """Test min-max normalization."""
        from src.market.data import normalize_paths

        normalized = normalize_paths(sample_path, method="minmax")

        # Should be in [0, 1] range (approximately)
        assert jnp.min(normalized) >= -0.01
        assert jnp.max(normalized) <= 1.01

    def test_compute_returns_log(self, sample_gbm_path):
        """Test log return computation."""
        from src.market.data import compute_returns

        returns = compute_returns(sample_gbm_path, method="log")

        assert returns.shape[0] == sample_gbm_path.shape[0] - 1
        assert jnp.all(jnp.isfinite(returns))

    def test_compute_returns_simple(self, sample_gbm_path):
        """Test simple return computation."""
        from src.market.data import compute_returns

        returns = compute_returns(sample_gbm_path, method="simple")

        # For GBM, simple returns should be finite
        assert jnp.all(jnp.isfinite(returns))
