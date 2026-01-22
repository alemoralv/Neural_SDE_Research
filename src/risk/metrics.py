"""
Risk Metrics
=============

Implementation of standard financial risk measures:
- Value at Risk (VaR)
- Expected Shortfall (ES / CVaR)
- Sharpe Ratio
- Maximum Drawdown
- Greeks (Delta, Gamma, Vega)

These metrics can be computed on Monte Carlo paths generated
by the Neural SDE models.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from src.config import settings


class RiskMetrics(NamedTuple):
    """Container for computed risk metrics."""

    var: Float[Array, ""]
    expected_shortfall: Float[Array, ""]
    sharpe_ratio: Float[Array, ""]
    max_drawdown: Float[Array, ""]
    volatility: Float[Array, ""]


def compute_var(
    returns: Float[Array, N],
    confidence: float | None = None,
    method: str = "historical",
) -> Float[Array, ""]:
    """
    Compute Value at Risk.

    VaR_α is the α-quantile of the loss distribution:
        P(Loss > VaR_α) = 1 - α

    Args:
        returns: Return samples (negative = loss)
        confidence: Confidence level (e.g., 0.99)
        method: "historical" or "parametric"

    Returns:
        VaR estimate (positive number = potential loss)
    """
    if confidence is None:
        confidence = settings.risk.var_confidence

    if method == "historical":
        # Historical simulation: use empirical quantile
        var = -jnp.percentile(returns, (1 - confidence) * 100)

    elif method == "parametric":
        # Assume normal distribution
        from jax.scipy import stats

        mean = jnp.mean(returns)
        std = jnp.std(returns)
        z = stats.norm.ppf(1 - confidence)
        var = -(mean + z * std)

    else:
        raise ValueError(f"Unknown method: {method}")

    return var


def compute_expected_shortfall(
    returns: Float[Array, N],
    confidence: float | None = None,
) -> Float[Array, ""]:
    """
    Compute Expected Shortfall (Conditional VaR).

    ES_α = E[Loss | Loss > VaR_α]

    This is a coherent risk measure, unlike VaR.

    Args:
        returns: Return samples
        confidence: Confidence level

    Returns:
        Expected Shortfall estimate
    """
    if confidence is None:
        confidence = settings.risk.es_confidence

    # Find VaR threshold
    var = compute_var(returns, confidence)

    # ES = mean of losses exceeding VaR
    losses = -returns
    tail_losses = jnp.where(losses >= var, losses, jnp.nan)

    # Use nanmean to handle the masking
    es = jnp.nanmean(tail_losses)

    # Fallback if no tail losses
    es = jnp.where(jnp.isnan(es), var, es)

    return es


def compute_sharpe_ratio(
    returns: Float[Array, N],
    risk_free_rate: float = 0.0,
    annualization_factor: float = 252.0,
) -> Float[Array, ""]:
    """
    Compute Sharpe Ratio.

    SR = (E[R] - r_f) / σ(R) * √T

    Args:
        returns: Return samples
        risk_free_rate: Risk-free rate (same frequency as returns)
        annualization_factor: Factor for annualization (252 for daily)

    Returns:
        Annualized Sharpe Ratio
    """
    excess_return = jnp.mean(returns) - risk_free_rate
    volatility = jnp.std(returns)

    # Avoid division by zero
    eps = settings.numerical.eps
    sharpe = excess_return / (volatility + eps)

    # Annualize
    return sharpe * jnp.sqrt(annualization_factor)


def compute_max_drawdown(
    prices: Float[Array, T],
) -> Float[Array, ""]:
    """
    Compute Maximum Drawdown.

    MDD = max_t (peak_t - price_t) / peak_t

    Args:
        prices: Price series

    Returns:
        Maximum drawdown (as positive fraction)
    """
    # Running maximum (peak)
    peaks = jax.lax.associative_scan(jnp.maximum, prices)

    # Drawdowns
    drawdowns = (peaks - prices) / (peaks + settings.numerical.eps)

    return jnp.max(drawdowns)


def compute_realized_volatility(
    returns: Float[Array, T],
    annualization_factor: float = 252.0,
) -> Float[Array, ""]:
    """
    Compute annualized realized volatility.

    Args:
        returns: Return series
        annualization_factor: Annualization factor

    Returns:
        Annualized volatility
    """
    return jnp.std(returns) * jnp.sqrt(annualization_factor)


def compute_all_metrics(
    paths: Float[Array, "N T"],
    risk_free_rate: float = 0.0,
) -> RiskMetrics:
    """
    Compute all risk metrics from price paths.

    Args:
        paths: Monte Carlo price paths (num_paths, num_times)
        risk_free_rate: Risk-free rate

    Returns:
        RiskMetrics containing all computed values
    """
    # Compute returns from terminal values
    terminal_returns = (paths[:, -1] - paths[:, 0]) / (paths[:, 0] + settings.numerical.eps)

    # Individual metrics
    var = compute_var(terminal_returns)
    es = compute_expected_shortfall(terminal_returns)
    sharpe = compute_sharpe_ratio(terminal_returns, risk_free_rate)

    # Max drawdown (average across paths)
    mdd = jnp.mean(jax.vmap(compute_max_drawdown)(paths))

    # Volatility
    vol = compute_realized_volatility(terminal_returns)

    return RiskMetrics(
        var=var,
        expected_shortfall=es,
        sharpe_ratio=sharpe,
        max_drawdown=mdd,
        volatility=vol,
    )


# =============================================================================
# Greeks Computation
# =============================================================================


def compute_delta(
    price_fn: Callable[[Float[Array, ""]], Float[Array, ""]],
    spot: Float[Array, ""],
    epsilon: float = 0.01,
) -> Float[Array, ""]:
    """
    Compute Delta (∂V/∂S) via finite differences.

    Args:
        price_fn: Function mapping spot to option price
        spot: Current spot price
        epsilon: Finite difference step

    Returns:
        Delta estimate
    """
    h = epsilon * spot
    result: Float[Array, ""] = (price_fn(spot + h) - price_fn(spot - h)) / (2 * h)
    return result


def compute_gamma(
    price_fn: Callable[[Float[Array, ""]], Float[Array, ""]],
    spot: Float[Array, ""],
    epsilon: float = 0.01,
) -> Float[Array, ""]:
    """
    Compute Gamma (∂²V/∂S²) via finite differences.

    Args:
        price_fn: Function mapping spot to option price
        spot: Current spot price
        epsilon: Finite difference step

    Returns:
        Gamma estimate
    """
    h = epsilon * spot
    result: Float[Array, ""] = (price_fn(spot + h) - 2 * price_fn(spot) + price_fn(spot - h)) / (
        h**2
    )
    return result


def compute_vega(
    price_fn: Callable[[Float[Array, ""]], Float[Array, ""]],
    vol: Float[Array, ""],
    epsilon: float = 0.01,
) -> Float[Array, ""]:
    """
    Compute Vega (∂V/∂σ) via finite differences.

    Args:
        price_fn: Function mapping volatility to option price
        vol: Current volatility
        epsilon: Finite difference step

    Returns:
        Vega estimate (scaled to 1% vol move)
    """
    h = epsilon
    result: Float[Array, ""] = (price_fn(vol + h) - price_fn(vol - h)) / (2 * h) * 0.01
    return result


__all__ = [
    "RiskMetrics",
    "compute_var",
    "compute_expected_shortfall",
    "compute_sharpe_ratio",
    "compute_max_drawdown",
    "compute_realized_volatility",
    "compute_all_metrics",
    "compute_delta",
    "compute_gamma",
    "compute_vega",
]
