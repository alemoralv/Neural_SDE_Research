"""
Tests for Risk Module
======================

Tests covering:
- Arbitrage-free constraints
- Risk metrics (VaR, ES)
- Calibration utilities
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest


class TestConstraints:
    """Tests for arbitrage-free constraints."""

    @pytest.mark.stochastic
    def test_martingale_loss_martingale(self, key):
        """Test martingale loss is low for actual martingale."""
        from src.risk.constraints import martingale_loss

        # Generate martingale paths (Brownian motion)
        N, T, d = 1000, 50, 1
        dt = 1.0 / T

        increments = jax.random.normal(key, (N, T - 1, d)) * jnp.sqrt(dt)
        paths = jnp.concatenate([jnp.ones((N, 1, d)), 1 + jnp.cumsum(increments, axis=1)], axis=1)

        ts = jnp.linspace(0, 1, T)

        loss = martingale_loss(paths, ts, r=0.0)

        # Martingale loss should be small
        assert loss < 0.1

    def test_positivity_constraint_positive(self, sample_gbm_path):
        """Test positivity constraint is zero for positive paths."""
        from src.risk.constraints import positivity_constraint

        loss = positivity_constraint(sample_gbm_path, method="penalty")

        # Should be zero for positive paths
        assert jnp.isclose(loss, 0.0)

    def test_positivity_constraint_negative(self):
        """Test positivity constraint penalizes negative values."""
        from src.risk.constraints import positivity_constraint

        paths = jnp.array([-1.0, 0.5, -0.5, 1.0])

        loss = positivity_constraint(paths, method="penalty")

        # Should be positive due to negative values
        assert loss > 0

    def test_positivity_softplus_transform(self):
        """Test softplus ensures positivity."""
        from src.risk.constraints import positivity_constraint

        paths = jnp.array([-10.0, -1.0, 0.0, 1.0, 10.0])

        transformed = positivity_constraint(paths, method="softplus")

        assert jnp.all(transformed > 0)


class TestRiskMetrics:
    """Tests for risk metrics."""

    def test_var_computation(self, key):
        """Test VaR computation."""
        from src.risk.metrics import compute_var

        # Generate returns
        returns = jax.random.normal(key, (10000,)) * 0.02

        var = compute_var(returns, confidence=0.95)

        # VaR should be positive (potential loss)
        # For normal returns, 95% VaR ≈ 1.645 * std
        expected_var = 1.645 * 0.02
        assert jnp.abs(var - expected_var) < 0.01

    def test_expected_shortfall(self, key):
        """Test Expected Shortfall computation."""
        from src.risk.metrics import compute_expected_shortfall, compute_var

        returns = jax.random.normal(key, (10000,)) * 0.02

        es = compute_expected_shortfall(returns, confidence=0.95)
        var = compute_var(returns, confidence=0.95)

        # ES should be greater than VaR
        assert es >= var

    def test_sharpe_ratio(self, key):
        """Test Sharpe ratio computation."""
        from src.risk.metrics import compute_sharpe_ratio

        # Generate returns with known characteristics
        mean_return = 0.0005  # 5 bps daily
        volatility = 0.01  # 1% daily

        returns = mean_return + jax.random.normal(key, (252,)) * volatility

        sharpe = compute_sharpe_ratio(returns, risk_free_rate=0.0)

        # Should be finite
        assert jnp.isfinite(sharpe)

    def test_max_drawdown(self):
        """Test maximum drawdown computation."""
        from src.risk.metrics import compute_max_drawdown

        # Create prices with known drawdown
        # Peak at 100, drops to 80 (20% drawdown), recovers to 90
        prices = jnp.array([90.0, 100.0, 95.0, 80.0, 85.0, 90.0])

        mdd = compute_max_drawdown(prices)

        # Max drawdown should be 20%
        assert jnp.isclose(mdd, 0.2, rtol=0.01)

    def test_realized_volatility(self, key):
        """Test realized volatility computation."""
        from src.risk.metrics import compute_realized_volatility

        # Generate returns with known volatility
        daily_vol = 0.01
        returns = jax.random.normal(key, (252,)) * daily_vol

        realized_vol = compute_realized_volatility(returns)

        # Annualized vol should be approximately daily_vol * sqrt(252)
        expected_vol = daily_vol * jnp.sqrt(252)
        assert jnp.abs(realized_vol - expected_vol) < 0.05


class TestCalibration:
    """Tests for calibration utilities."""

    def test_black_scholes_call_put_parity(self):
        """Test put-call parity holds."""
        from src.risk.calibration import black_scholes_call, black_scholes_put

        spot = jnp.array(100.0)
        strike = jnp.array(100.0)
        T = jnp.array(1.0)
        r = jnp.array(0.05)
        vol = jnp.array(0.2)

        call = black_scholes_call(spot, strike, T, r, vol)
        put = black_scholes_put(spot, strike, T, r, vol)

        # Put-Call Parity: C - P = S - K*exp(-rT)
        lhs = call - put
        rhs = spot - strike * jnp.exp(-r * T)

        assert jnp.isclose(lhs, rhs, rtol=1e-5)

    def test_black_scholes_atm(self):
        """Test ATM Black-Scholes gives reasonable values."""
        from src.risk.calibration import black_scholes_call

        spot = jnp.array(100.0)
        strike = jnp.array(100.0)
        T = jnp.array(1.0)
        r = jnp.array(0.0)
        vol = jnp.array(0.2)

        call = black_scholes_call(spot, strike, T, r, vol)

        # ATM call should be approximately 0.4 * S * vol * sqrt(T)
        approx = 0.4 * spot * vol * jnp.sqrt(T)

        assert jnp.abs(call - approx) < 2.0

    def test_implied_volatility_roundtrip(self):
        """Test implied volatility recovers input vol."""
        from src.risk.calibration import black_scholes_call, implied_volatility

        spot = jnp.array(100.0)
        strike = jnp.array(100.0)
        T = jnp.array(1.0)
        r = jnp.array(0.05)
        true_vol = jnp.array(0.25)

        # Price option
        price = black_scholes_call(spot, strike, T, r, true_vol)

        # Recover implied vol
        impl_vol = implied_volatility(price, spot, strike, T, r)

        assert jnp.isclose(impl_vol, true_vol, rtol=0.01)

    @pytest.mark.stochastic
    def test_monte_carlo_pricing(self, key):
        """Test Monte Carlo option pricing."""
        from src.risk.calibration import black_scholes_call, monte_carlo_option_price

        # Generate GBM paths
        S0 = 100.0
        r = 0.05
        vol = 0.2
        T = 1.0
        N = 10000
        steps = 100

        dt = T / steps

        # Simulate paths
        key1, key2 = jax.random.split(key)
        dW = jax.random.normal(key1, (N, steps)) * jnp.sqrt(dt)
        log_returns = (r - 0.5 * vol**2) * dt + vol * dW
        log_prices = jnp.log(S0) + jnp.cumsum(log_returns, axis=1)
        paths = jnp.concatenate([jnp.full((N, 1), S0), jnp.exp(log_prices)], axis=1)

        strike = jnp.array(100.0)

        mc_price = monte_carlo_option_price(paths, strike, jnp.array(r), jnp.array(T), "call")
        bs_price = black_scholes_call(
            jnp.array(S0), strike, jnp.array(T), jnp.array(r), jnp.array(vol)
        )

        # MC price should be close to BS price
        assert jnp.abs(mc_price - bs_price) < 1.0  # Within $1
