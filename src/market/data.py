"""
Market Data Loading and Preprocessing
======================================

Utilities for:
- Loading financial time series data
- Computing returns and transformations
- Path normalization for neural networks
- Handling missing data and irregular sampling
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pandas as pd
from jaxtyping import Array, Float
from loguru import logger

from src.config import settings


class MarketPath(NamedTuple):
    """Container for market path data."""

    times: Float[Array, T]
    values: Float[Array, "T d"]
    returns: Float[Array, "T-1 d"] | None = None


class MarketDataLoader:
    """
    Loader for market data with preprocessing capabilities.

    Handles:
    - CSV/Parquet file loading
    - Time series alignment
    - Missing value interpolation
    - Normalization for neural network training
    """

    def __init__(
        self,
        data_dir: Path | None = None,
        normalize: bool = True,
    ) -> None:
        """
        Initialize the data loader.

        Args:
            data_dir: Directory containing market data files
            normalize: Whether to normalize loaded paths
        """
        self.data_dir = data_dir or settings.data_dir
        self.normalize = normalize
        self._stats: dict[str, tuple[float, float]] = {}

    def load_prices(
        self,
        filename: str,
        columns: list[str] | None = None,
        date_column: str = "date",
    ) -> MarketPath:
        """
        Load price data from file.

        Args:
            filename: Name of the data file
            columns: Price columns to load (None = all numeric)
            date_column: Name of the date column

        Returns:
            MarketPath containing times and values
        """
        filepath = self.data_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Market data file not found: {filepath}")

        # Load based on extension
        if filepath.suffix == ".parquet":
            df = pd.read_parquet(filepath)
        else:
            df = pd.read_csv(filepath, parse_dates=[date_column])

        logger.info(f"Loaded {len(df)} rows from {filename}")

        # Extract times as year fractions
        if date_column in df.columns:
            dates = pd.to_datetime(df[date_column])
            # Convert to year fractions (trading days basis)
            times = jnp.array(
                (dates - dates.iloc[0]).dt.days.values / 252.0,
                dtype=settings.numerical.jax_dtype,
            )
            df = df.drop(columns=[date_column])
        else:
            times = jnp.arange(len(df), dtype=settings.numerical.jax_dtype) / 252.0

        # Select columns
        if columns is not None:
            df = df[columns]
        else:
            df = df.select_dtypes(include=["number"])

        values = jnp.array(df.values, dtype=settings.numerical.jax_dtype)

        # Compute returns
        returns = compute_returns(values)

        # Normalize if requested
        if self.normalize:
            values = normalize_paths(values)

        return MarketPath(times=times, values=values, returns=returns)

    def get_normalization_stats(self) -> dict[str, tuple[float, float]]:
        """Return stored normalization statistics."""
        return self._stats.copy()


def normalize_paths(
    paths: Float[Array, "... T d"],
    method: str = "zscore",
    axis: int = -2,
) -> Float[Array, "... T d"]:
    """
    Normalize paths for neural network processing.

    Args:
        paths: Input paths to normalize
        method: Normalization method ("zscore", "minmax", "robust")
        axis: Axis along which to compute statistics

    Returns:
        Normalized paths
    """
    eps = settings.numerical.eps

    if method == "zscore":
        mean = jnp.mean(paths, axis=axis, keepdims=True)
        std = jnp.std(paths, axis=axis, keepdims=True)
        return (paths - mean) / (std + eps)

    elif method == "minmax":
        pmin = jnp.min(paths, axis=axis, keepdims=True)
        pmax = jnp.max(paths, axis=axis, keepdims=True)
        return (paths - pmin) / (pmax - pmin + eps)

    elif method == "robust":
        # Use median and IQR for robustness to outliers
        median = jnp.median(paths, axis=axis, keepdims=True)
        q75 = jnp.percentile(paths, 75, axis=axis, keepdims=True)
        q25 = jnp.percentile(paths, 25, axis=axis, keepdims=True)
        iqr = q75 - q25
        return (paths - median) / (iqr + eps)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def compute_returns(
    prices: Float[Array, "T d"],
    method: str = "log",
) -> Float[Array, "T-1 d"]:
    """
    Compute returns from price series.

    Args:
        prices: Price time series of shape (T, d)
        method: Return computation method ("log", "simple", "diff")

    Returns:
        Returns of shape (T-1, d)
    """
    eps = settings.numerical.eps

    if method == "log":
        # Log returns: ln(P_t / P_{t-1})
        return jnp.log(prices[1:] / (prices[:-1] + eps))

    elif method == "simple":
        # Simple returns: (P_t - P_{t-1}) / P_{t-1}
        return (prices[1:] - prices[:-1]) / (prices[:-1] + eps)

    elif method == "diff":
        # First differences: P_t - P_{t-1}
        return jnp.diff(prices, axis=0)

    else:
        raise ValueError(f"Unknown return method: {method}")


def compute_realized_volatility(
    returns: Float[Array, "T d"],
    window: int = 21,
) -> Float[Array, "T-window+1 d"]:
    """
    Compute rolling realized volatility.

    Args:
        returns: Return series
        window: Rolling window size (default 21 = 1 month)

    Returns:
        Annualized realized volatility
    """
    from jax import lax

    def rolling_std(x: Float[Array, "T"]) -> Array:
        """Compute rolling standard deviation."""

        def scan_fn(carry: None, idx: Array) -> tuple[None, Array]:
            window_data = lax.dynamic_slice(x, (idx,), (window,))
            return carry, jnp.std(window_data)

        _, stds = lax.scan(scan_fn, None, jnp.arange(len(x) - window + 1))
        return stds

    # Apply to each asset and annualize
    vol = jax.vmap(rolling_std, in_axes=1, out_axes=1)(returns)
    return vol * jnp.sqrt(252.0)  # Annualize


# =============================================================================
# Data Augmentation: Random Subsequence Sampling
# =============================================================================


def random_subsequence_sample(
    times: Float[Array, "T"],
    values: Float[Array, "T d"],
    key: jax.Array,
    window_years: float = 1.0,
    min_length: int = 50,
) -> tuple[Float[Array, "W"], Float[Array, "W d"]]:
    """
    Sample a random subsequence (window) from the time series.

    This is a key data augmentation technique for "Regime-Aware" training:
    - Forces the model to see crash periods (e.g., 2022) as valid start points
    - Breaks the bias that "recent history = only up"
    - Improves generalization by exposing the model to diverse market regimes

    Args:
        times: Time points in years, shape (T,)
        values: Market values, shape (T, d)
        key: JAX PRNG key for random sampling
        window_years: Length of the subsequence window in years (default: 1.0)
        min_length: Minimum number of data points in the window

    Returns:
        Tuple of (windowed_times, windowed_values)

    Example:
        >>> key = jax.random.PRNGKey(42)
        >>> times = jnp.linspace(0, 5, 1260)  # 5 years
        >>> values = jnp.ones((1260, 4))
        >>> t_sub, v_sub = random_subsequence_sample(times, values, key, window_years=1.0)
        >>> print(t_sub.shape)  # Approximately (252,)
    """
    T = times.shape[0]
    total_duration = times[-1] - times[0]

    # Ensure window is not larger than total data
    effective_window = jnp.minimum(window_years, total_duration * 0.9)

    # Estimate points per year based on data density
    points_per_year = T / total_duration if total_duration > 0 else 252.0
    window_points = int(effective_window * points_per_year)
    window_points = max(window_points, min_length)
    window_points = min(window_points, T)

    # Sample a random start index
    max_start = T - window_points
    if max_start <= 0:
        # Return full data if window is too large
        return times, values

    start_idx = jax.random.randint(key, (), 0, max_start)
    end_idx = start_idx + window_points

    # Extract subsequence
    sub_times = jax.lax.dynamic_slice(times, (start_idx,), (window_points,))
    sub_values = jax.lax.dynamic_slice(values, (start_idx, 0), (window_points, values.shape[-1]))

    # Re-normalize times to start from 0
    sub_times = sub_times - sub_times[0]

    return sub_times, sub_values


def create_augmented_batches(
    times: Float[Array, "T"],
    values: Float[Array, "T d"],
    key: jax.Array,
    num_batches: int = 8,
    window_years: float = 1.0,
) -> list[tuple[Float[Array, "W"], Float[Array, "W d"]]]:
    """
    Create multiple augmented batches using random subsequence sampling.

    This generates diverse training examples from a single long time series,
    exposing the model to different market regimes and preventing overfitting
    to recent trends.

    Args:
        times: Full time series, shape (T,)
        values: Full value series, shape (T, d)
        key: JAX PRNG key
        num_batches: Number of random windows to sample
        window_years: Length of each window in years

    Returns:
        List of (times, values) tuples for each batch

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> batches = create_augmented_batches(times, values, key, num_batches=4)
        >>> for t, v in batches:
        ...     train_step(t, v)  # Train on diverse windows
    """
    keys = jax.random.split(key, num_batches)
    batches = []

    for k in keys:
        sub_times, sub_values = random_subsequence_sample(
            times, values, k, window_years=window_years
        )
        batches.append((sub_times, sub_values))

    return batches


def sample_regime_balanced_windows(
    times: Float[Array, "T"],
    values: Float[Array, "T d"],
    key: jax.Array,
    num_samples: int = 4,
    window_years: float = 1.0,
) -> list[tuple[Float[Array, "W"], Float[Array, "W d"]]]:
    """
    Sample windows that are balanced across different market regimes.

    This attempts to sample from:
    1. Bull periods (positive returns)
    2. Bear periods (negative returns)
    3. High volatility periods
    4. Low volatility periods

    This is more sophisticated than uniform random sampling and helps
    the model learn regime-switching behavior.

    Args:
        times: Full time series, shape (T,)
        values: Full value series, shape (T, d)
        key: JAX PRNG key
        num_samples: Number of windows to sample (should be divisible by 4)
        window_years: Length of each window in years

    Returns:
        List of (times, values) tuples balanced across regimes
    """
    T = times.shape[0]
    total_duration = times[-1] - times[0]
    points_per_year = T / total_duration if total_duration > 0 else 252.0
    window_points = int(window_years * points_per_year)
    window_points = max(window_points, 50)
    window_points = min(window_points, T)

    # Compute rolling returns for regime detection
    # Use first column as the primary indicator
    primary_values = values[:, 0] if values.ndim > 1 else values
    
    # Rolling returns over the window
    rolling_return = jnp.zeros(T - window_points)
    for i in range(T - window_points):
        start_val = primary_values[i]
        end_val = primary_values[i + window_points - 1]
        rolling_return = rolling_return.at[i].set(
            (end_val - start_val) / (jnp.abs(start_val) + 1e-8)
        )

    # Sort windows by return
    sorted_indices = jnp.argsort(rolling_return)

    # Sample from different quantiles
    n_per_regime = max(1, num_samples // 4)
    quartile_size = len(sorted_indices) // 4

    keys = jax.random.split(key, 4)
    batches = []

    # Q1: Most bearish
    q1_indices = sorted_indices[:quartile_size]
    for i in range(min(n_per_regime, len(q1_indices))):
        idx = q1_indices[jax.random.randint(keys[0], (), 0, len(q1_indices))]
        sub_times = jax.lax.dynamic_slice(times, (idx,), (window_points,))
        sub_values = jax.lax.dynamic_slice(values, (idx, 0), (window_points, values.shape[-1]))
        batches.append((sub_times - sub_times[0], sub_values))

    # Q2: Slightly bearish
    q2_indices = sorted_indices[quartile_size:2*quartile_size]
    for i in range(min(n_per_regime, len(q2_indices))):
        idx = q2_indices[jax.random.randint(keys[1], (), 0, len(q2_indices))]
        sub_times = jax.lax.dynamic_slice(times, (idx,), (window_points,))
        sub_values = jax.lax.dynamic_slice(values, (idx, 0), (window_points, values.shape[-1]))
        batches.append((sub_times - sub_times[0], sub_values))

    # Q3: Slightly bullish
    q3_indices = sorted_indices[2*quartile_size:3*quartile_size]
    for i in range(min(n_per_regime, len(q3_indices))):
        idx = q3_indices[jax.random.randint(keys[2], (), 0, len(q3_indices))]
        sub_times = jax.lax.dynamic_slice(times, (idx,), (window_points,))
        sub_values = jax.lax.dynamic_slice(values, (idx, 0), (window_points, values.shape[-1]))
        batches.append((sub_times - sub_times[0], sub_values))

    # Q4: Most bullish
    q4_indices = sorted_indices[3*quartile_size:]
    for i in range(min(n_per_regime, len(q4_indices))):
        idx = q4_indices[jax.random.randint(keys[3], (), 0, len(q4_indices))]
        sub_times = jax.lax.dynamic_slice(times, (idx,), (window_points,))
        sub_values = jax.lax.dynamic_slice(values, (idx, 0), (window_points, values.shape[-1]))
        batches.append((sub_times - sub_times[0], sub_values))

    return batches


__all__ = [
    "MarketPath",
    "MarketDataLoader",
    "normalize_paths",
    "compute_returns",
    "compute_realized_volatility",
    # Data augmentation
    "random_subsequence_sample",
    "create_augmented_batches",
    "sample_regime_balanced_windows",
]
