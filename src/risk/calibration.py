"""
Model Calibration
==================

Utilities for calibrating Neural SDE models to market data:
- Calibration to vanilla options
- Implied volatility computation
- Moment matching

The calibration process finds model parameters θ such that
model prices match market prices:
    θ* = argmin_θ Σ_i (V_model(θ) - V_market)²
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray

from src.config import settings


class CalibrationResult(NamedTuple):
    """Result of model calibration."""

    params: dict
    loss: Float[Array, ""]
    num_iterations: int
    converged: bool
    implied_vols: Float[Array, N] | None


def black_scholes_call(
    spot: Float[Array, ""],
    strike: Float[Array, ""],
    time_to_maturity: Float[Array, ""],
    rate: Float[Array, ""],
    volatility: Float[Array, ""],
) -> Float[Array, ""]:
    """
    Black-Scholes call option price.

    Args:
        spot: Current spot price
        strike: Strike price
        time_to_maturity: Time to expiration (years)
        rate: Risk-free rate
        volatility: Implied volatility

    Returns:
        Call option price
    """
    from jax.scipy.stats import norm

    eps = settings.numerical.eps

    d1 = (jnp.log(spot / strike) + (rate + 0.5 * volatility**2) * time_to_maturity) / (
        volatility * jnp.sqrt(time_to_maturity) + eps
    )
    d2 = d1 - volatility * jnp.sqrt(time_to_maturity)

    call_price = spot * norm.cdf(d1) - strike * jnp.exp(-rate * time_to_maturity) * norm.cdf(d2)

    return call_price


def black_scholes_put(
    spot: Float[Array, ""],
    strike: Float[Array, ""],
    time_to_maturity: Float[Array, ""],
    rate: Float[Array, ""],
    volatility: Float[Array, ""],
) -> Float[Array, ""]:
    """
    Black-Scholes put option price via put-call parity.
    """
    call = black_scholes_call(spot, strike, time_to_maturity, rate, volatility)
    parity = strike * jnp.exp(-rate * time_to_maturity) - spot
    return call + parity


def implied_volatility(
    market_price: Float[Array, ""],
    spot: Float[Array, ""],
    strike: Float[Array, ""],
    time_to_maturity: Float[Array, ""],
    rate: Float[Array, ""],
    option_type: str = "call",
    initial_guess: float = 0.2,
    max_iter: int = 100,
    tolerance: float = 1e-6,
) -> Float[Array, ""]:
    """
    Compute implied volatility using Newton-Raphson.

    Args:
        market_price: Observed option price
        spot: Spot price
        strike: Strike price
        time_to_maturity: Time to expiration
        rate: Risk-free rate
        option_type: "call" or "put"
        initial_guess: Initial volatility guess
        max_iter: Maximum iterations
        tolerance: Convergence tolerance

    Returns:
        Implied volatility
    """
    price_fn = black_scholes_call if option_type == "call" else black_scholes_put

    def objective(vol: Array) -> Array:
        return price_fn(spot, strike, time_to_maturity, rate, vol) - market_price

    def vega(vol: Array) -> Array:
        # BS Vega = S * sqrt(T) * N'(d1)
        from jax.scipy.stats import norm

        eps = settings.numerical.eps
        d1 = (jnp.log(spot / strike) + (rate + 0.5 * vol**2) * time_to_maturity) / (
            vol * jnp.sqrt(time_to_maturity) + eps
        )
        return spot * jnp.sqrt(time_to_maturity) * norm.pdf(d1)

    def newton_step(vol: Array) -> Array:
        obj = objective(vol)
        v = vega(vol) + settings.numerical.eps
        return vol - obj / v

    # Run Newton-Raphson with jax.lax.while_loop
    def cond_fn(state: tuple[Array, Array, int]) -> Array:
        vol, prev_vol, i = state
        not_converged = jnp.abs(vol - prev_vol) > tolerance
        not_exhausted = i < max_iter
        return not_converged & not_exhausted

    def body_fn(state: tuple[Array, Array, int]) -> tuple[Array, Array, int]:
        vol, _, i = state
        new_vol = newton_step(vol)
        # Clamp to reasonable range
        new_vol = jnp.clip(new_vol, 0.001, 5.0)
        return (new_vol, vol, i + 1)

    init_state = (jnp.array(initial_guess), jnp.array(0.0), 0)
    final_vol, _, _ = jax.lax.while_loop(cond_fn, body_fn, init_state)

    return final_vol


def monte_carlo_option_price(
    paths: Float[Array, "N T"],
    strike: Float[Array, ""],
    rate: Float[Array, ""],
    time_to_maturity: Float[Array, ""],
    option_type: str = "call",
) -> Float[Array, ""]:
    """
    Price European option via Monte Carlo.

    Args:
        paths: Price paths (num_paths, num_times)
        strike: Strike price
        rate: Risk-free rate
        time_to_maturity: Time to expiration
        option_type: "call" or "put"

    Returns:
        Option price estimate
    """
    terminal_prices = paths[:, -1]

    if option_type == "call":
        payoffs = jnp.maximum(terminal_prices - strike, 0)
    else:
        payoffs = jnp.maximum(strike - terminal_prices, 0)

    # Discount to present
    discount = jnp.exp(-rate * time_to_maturity)

    return discount * jnp.mean(payoffs)


def calibrate_to_options(
    model_price_fn: Callable[[dict, Float[Array, K], Float[Array, T]], Float[Array, "K T"]],
    market_prices: Float[Array, "K T"],
    strikes: Float[Array, K],
    maturities: Float[Array, T],
    initial_params: dict,
    learning_rate: float = 0.01,
    max_iterations: int | None = None,
    tolerance: float | None = None,
    *,
    key: PRNGKeyArray,  # noqa: ARG001 - Reserved for future stochastic optimization
) -> CalibrationResult:
    """
    Calibrate model to option prices.

    Minimizes the sum of squared pricing errors:
        L(θ) = Σ_{K,T} (V_model(K,T;θ) - V_market(K,T))²

    Args:
        model_price_fn: Function computing model prices given params
        market_prices: Market option prices (num_strikes, num_maturities)
        strikes: Strike prices
        maturities: Option maturities
        initial_params: Initial parameter values
        learning_rate: Optimizer learning rate
        max_iterations: Maximum optimization iterations
        tolerance: Convergence tolerance
        key: PRNG key

    Returns:
        CalibrationResult with optimized parameters
    """
    if max_iterations is None:
        max_iterations = settings.risk.max_calibration_iter
    if tolerance is None:
        tolerance = settings.risk.calibration_tolerance

    def loss_fn(params: dict) -> Array:
        model_prices = model_price_fn(params, strikes, maturities)
        return jnp.mean((model_prices - market_prices) ** 2)

    # Setup optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(initial_params)

    # Optimization loop
    params = initial_params
    prev_loss = jnp.inf
    converged = False

    for _ in range(max_iterations):
        loss, grads = jax.value_and_grad(loss_fn)(params)

        # Check convergence
        if jnp.abs(prev_loss - loss) < tolerance:
            converged = True
            break

        prev_loss = loss

        # Update
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    return CalibrationResult(
        params=params,
        loss=loss,
        num_iterations=i + 1,
        converged=converged,
        implied_vols=None,
    )


__all__ = [
    "CalibrationResult",
    "black_scholes_call",
    "black_scholes_put",
    "implied_volatility",
    "monte_carlo_option_price",
    "calibrate_to_options",
]
