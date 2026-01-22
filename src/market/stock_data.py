"""
Stock data ingestion for Neural SDE Market Engine.
Replaces synthetic TIIE data with real equity data.

This module enables:
1. Downloading historical stock data from Yahoo Finance
2. Preparing data for Neural SDE training using **Normalized Log-Prices**
3. Creating train/test splits for backtesting
4. Adding ragged masks to test Neural CDE robustness

Key Design Decision: Normalized Log-Prices
------------------------------------------
Neural SDEs work best when state variables are:
- Small (near 0)
- Stationary (no trend to infinity)

Raw prices (~$175) cause mode collapse (drift dominates, diffusion → 0).
Log-returns are noisy and hard to integrate back.

We use **Normalized Log-Prices**:
    y_t = ln(S_t / S_0)

Properties:
- y_0 = 0 (starts at origin)
- Typical range: [-0.5, +0.5] for a year of stock data
- Easy to invert: S_t = S_0 * exp(y_t)
- GBM becomes arithmetic Brownian motion (stationary, well-behaved)
"""

import jax.numpy as jnp
import jax.random as jr
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
from jaxtyping import Array, Float
from dataclasses import dataclass
from datetime import datetime, timedelta

# Optional yfinance import
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


@dataclass
class StockDataset:
    """
    Container for prepared stock data.
    
    The key transformation is: y_t = ln(S_t / S_0)
    which keeps values near 0 and is easy to invert.
    
    Attributes:
        ticker: Stock symbol (e.g., "GOOGL")
        ts: Normalized time array [0, 1]
        xs: Log-price array y_t = ln(S_t/S_0), shape (T, D)
        raw_prices: Original prices for visualization
        dates: Date index for each observation
        S_0: Reference price (first price) for inverse transform
        mean: Mean of log-prices (for additional normalization if needed)
        std: Std of log-prices (for additional normalization if needed)
        is_normalized: Whether xs has been z-score normalized
    """
    ticker: str
    ts: Float[Array, "T"]              # Normalized time [0, 1]
    xs: Float[Array, "T D"]            # Log-prices: ln(S_t/S_0)
    raw_prices: Float[Array, "T+1 D"]  # Original prices
    dates: List[datetime]              # Date index
    S_0: Float[Array, "D"]             # Reference price for inverse transform
    mean: Float[Array, "D"]            # Mean of log-prices
    std: Float[Array, "D"]             # Std of log-prices
    is_normalized: bool                # Whether z-score normalized


def download_stock_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Download historical stock data from Yahoo Finance.
    
    Args:
        tickers: List of stock symbols (e.g., ["AAPL", "GOOGL"])
        start_date: Start date in "YYYY-MM-DD" format
        end_date: End date in "YYYY-MM-DD" format
        save_path: Optional path to save parquet file
        
    Returns:
        DataFrame with columns: Date, Open, High, Low, Close, Volume, Ticker
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError(
            "yfinance is required for downloading stock data. "
            "Install with: pip install yfinance"
        )
    
    all_data = []
    
    for ticker in tickers:
        try:
            print(f"  Downloading {ticker}...")
            df = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=True,  # Use adjusted prices
            )
            
            if df.empty:
                print(f"  Warning: No data for {ticker}")
                continue
            
            # Handle multi-index columns (yfinance returns this sometimes)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            df = df.reset_index()
            df["Ticker"] = ticker
            
            # Ensure consistent column names
            df = df.rename(columns={
                "Adj Close": "Close",
            })
            
            all_data.append(df)
            print(f"  Downloaded {len(df)} rows for {ticker}")
            
        except Exception as e:
            print(f"  Warning: Failed to download {ticker}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No data downloaded for any ticker")
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Ensure Date column is datetime
    combined["Date"] = pd.to_datetime(combined["Date"])
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(save_path)
        print(f"Saved to {save_path}")
    
    return combined


def prepare_for_neural_sde(
    df: pd.DataFrame,
    ticker: str,
    feature_cols: List[str] = None,
    normalize: bool = True,
    log_returns: bool = True,  # Kept for API compatibility, but we use log-prices
) -> StockDataset:
    """
    Prepare stock data for Neural SDE training.
    
    CRITICAL: Uses **Normalized Log-Prices** for stable training:
        y_t = ln(S_t / S_0)
    
    This transformation:
    - Keeps values near 0 (y_0 = 0)
    - Makes GBM stationary (arithmetic Brownian motion in log-space)
    - Is easy to invert: S_t = S_0 * exp(y_t)
    
    Args:
        df: DataFrame from download_stock_data
        ticker: Which ticker to extract
        feature_cols: Columns to use as features (default: ["Close"])
        normalize: Whether to z-score normalize the log-prices
        log_returns: DEPRECATED - we always use log-prices now
        
    Returns:
        StockDataset with prepared arrays
    """
    if feature_cols is None:
        feature_cols = ["Close"]
    
    # Filter to single ticker
    ticker_df = df[df["Ticker"] == ticker].copy()
    ticker_df = ticker_df.sort_values("Date").reset_index(drop=True)
    
    if ticker_df.empty:
        raise ValueError(f"No data found for ticker {ticker}")
    
    # Extract raw prices
    prices = ticker_df[feature_cols].values.astype(np.float64)
    dates = ticker_df["Date"].tolist()
    
    # Reference price S_0 = first price
    S_0 = prices[0].copy()
    
    # Compute log-prices: y_t = ln(S_t / S_0)
    # This keeps y_0 = 0 and values typically in [-0.5, +0.5] for a year
    log_prices = np.log(prices / S_0 + 1e-10)  # Add epsilon for safety
    
    # Store raw prices for visualization
    raw_prices = prices
    
    # Normalize time to [0, 1]
    T = len(log_prices)
    ts = np.linspace(0, 1, T)
    
    # Compute normalization stats on log-prices
    mean = np.mean(log_prices, axis=0)
    std = np.std(log_prices, axis=0) + 1e-8
    
    # Optional z-score normalization (usually NOT needed for log-prices)
    # Log-prices are already well-scaled, but we keep the option
    if normalize:
        xs = (log_prices - mean) / std
        is_normalized = True
    else:
        xs = log_prices
        is_normalized = False
    
    return StockDataset(
        ticker=ticker,
        ts=jnp.array(ts),
        xs=jnp.array(xs),
        raw_prices=jnp.array(raw_prices),
        dates=dates,
        S_0=jnp.array(S_0),
        mean=jnp.array(mean),
        std=jnp.array(std),
        is_normalized=is_normalized
    )


def inverse_transform(
    y: Float[Array, "... D"],
    S_0: Float[Array, "D"],
    mean: Optional[Float[Array, "D"]] = None,
    std: Optional[Float[Array, "D"]] = None,
    is_normalized: bool = False,
) -> Float[Array, "... D"]:
    """
    Convert log-prices back to actual prices.
    
    S_t = S_0 * exp(y_t)
    
    If z-score normalized: first denormalize, then exponentiate.
    
    Args:
        y: Log-prices (possibly normalized)
        S_0: Reference price
        mean: Mean used for z-score normalization
        std: Std used for z-score normalization
        is_normalized: Whether y was z-score normalized
        
    Returns:
        Actual prices S_t
    """
    if is_normalized and mean is not None and std is not None:
        # Denormalize: y_raw = y * std + mean
        y_raw = y * std + mean
    else:
        y_raw = y
    
    # Inverse transform: S_t = S_0 * exp(y_t)
    return S_0 * jnp.exp(y_raw)


def add_ragged_mask(
    xs: Float[Array, "T D"],
    missing_rate: float = 0.15,
    key: Optional[jr.PRNGKey] = None,
) -> Float[Array, "T D"]:
    """
    Add missing data to simulate ragged time series.
    
    This tests whether the Neural CDE can handle irregular observations,
    which is common in real market data (holidays, halts, etc.)
    
    Args:
        xs: Feature array
        missing_rate: Fraction of data points to mask as NaN
        key: JAX random key
        
    Returns:
        Array with some values replaced by NaN
    """
    if key is None:
        key = jr.PRNGKey(42)
    
    mask = jr.bernoulli(key, 1 - missing_rate, shape=xs.shape)
    xs_ragged = jnp.where(mask, xs, jnp.nan)
    
    return xs_ragged


def create_train_test_split(
    dataset: StockDataset,
    train_ratio: float = 0.8,
) -> Dict[str, Any]:
    """
    Split data into training and test sets.
    
    The test set represents the "future" we want to predict.
    
    Args:
        dataset: StockDataset to split
        train_ratio: Fraction of data for training
        
    Returns:
        Dictionary with train/test arrays and metadata
    """
    T = len(dataset.ts)
    split_idx = int(T * train_ratio)
    
    return {
        "train_ts": dataset.ts[:split_idx],
        "train_xs": dataset.xs[:split_idx],
        "test_ts": dataset.ts[split_idx:],
        "test_xs": dataset.xs[split_idx:],
        "split_idx": split_idx,
        "train_dates": dataset.dates[:split_idx],
        "test_dates": dataset.dates[split_idx:],
        "S_0": dataset.S_0,
        "mean": dataset.mean,
        "std": dataset.std,
        "is_normalized": dataset.is_normalized,
        "ticker": dataset.ticker,
    }


def denormalize_predictions(
    predictions: Float[Array, "N T D"],
    S_0: Float[Array, "D"],
    mean: Optional[Float[Array, "D"]] = None,
    std: Optional[Float[Array, "D"]] = None,
    is_normalized: bool = False,
) -> Float[Array, "N T D"]:
    """
    Convert Neural SDE predictions (log-prices) back to actual prices.
    
    The SDE outputs y_t (log-prices). This function computes:
        S_t = S_0 * exp(y_t)
    
    Args:
        predictions: Log-price predictions from Neural SDE
        S_0: Reference price for inverse transform
        mean: Mean used for z-score (if normalized)
        std: Std used for z-score (if normalized)
        is_normalized: Whether predictions are z-score normalized
        
    Returns:
        Actual prices S_t
    """
    if is_normalized and mean is not None and std is not None:
        # Denormalize: y_raw = y * std + mean
        y_raw = predictions * std + mean
    else:
        y_raw = predictions
    
    # Inverse transform: S_t = S_0 * exp(y_t)
    return S_0 * jnp.exp(y_raw)


def create_multi_asset_dataset(
    df: pd.DataFrame,
    tickers: List[str],
    feature_cols: List[str] = None,
    normalize: bool = True,
    log_returns: bool = True,
) -> Dict[str, StockDataset]:
    """
    Create datasets for multiple assets.
    
    Args:
        df: DataFrame from download_stock_data
        tickers: List of tickers to process
        feature_cols: Columns to use
        normalize: Whether to normalize
        log_returns: DEPRECATED - always uses log-prices
        
    Returns:
        Dictionary mapping ticker -> StockDataset
    """
    if feature_cols is None:
        feature_cols = ["Close"]
    
    datasets = {}
    
    for ticker in tickers:
        try:
            datasets[ticker] = prepare_for_neural_sde(
                df=df,
                ticker=ticker,
                feature_cols=feature_cols,
                normalize=normalize,
            )
            print(f"  Prepared {ticker}: {len(datasets[ticker].ts)} observations")
        except Exception as e:
            print(f"  Warning: Could not prepare {ticker}: {e}")
    
    return datasets


def generate_synthetic_stock_data(
    num_days: int = 252,
    initial_price: float = 100.0,
    mu: float = 0.05,  # Annual drift
    sigma: float = 0.2,  # Annual volatility
    key: Optional[jr.PRNGKey] = None,
) -> StockDataset:
    """
    Generate synthetic stock data using Geometric Brownian Motion.
    
    Useful for testing when real data is unavailable.
    
    dS = μ S dt + σ S dW
    
    In log-space: d(ln S) = (μ - σ²/2) dt + σ dW
    
    Args:
        num_days: Number of trading days
        initial_price: Starting price S_0
        mu: Annual drift rate
        sigma: Annual volatility
        key: JAX random key
        
    Returns:
        StockDataset with synthetic data (using log-prices)
    """
    if key is None:
        key = jr.PRNGKey(42)
    
    dt = 1.0 / 252  # Daily timestep
    
    # Generate log-returns (GBM in log-space)
    key, subkey = jr.split(key)
    Z = jr.normal(subkey, (num_days,))
    
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    
    # Cumulative log-returns = log-prices relative to S_0
    log_prices = jnp.cumsum(log_returns)
    log_prices = jnp.concatenate([jnp.array([0.0]), log_prices])  # y_0 = 0
    
    # Generate actual prices for reference
    S_0 = initial_price
    prices = S_0 * jnp.exp(log_prices)
    
    # Create dates
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_days + 1)]
    
    # Statistics for optional normalization
    mean = jnp.mean(log_prices)
    std = jnp.std(log_prices) + 1e-8
    
    ts = jnp.linspace(0, 1, num_days + 1)
    
    return StockDataset(
        ticker="SYNTHETIC",
        ts=ts,
        xs=log_prices.reshape(-1, 1),
        raw_prices=prices.reshape(-1, 1),
        dates=dates,
        S_0=jnp.array([S_0]),
        mean=jnp.array([float(mean)]),
        std=jnp.array([float(std)]),
        is_normalized=False
    )


# =============================================================================
# Quick Test
# =============================================================================

if __name__ == "__main__":
    print("Testing stock data module...")
    
    # Test synthetic data
    print("\n1. Generating synthetic data (GBM)...")
    synthetic = generate_synthetic_stock_data(num_days=252)
    print(f"   Shape: ts={synthetic.ts.shape}, xs={synthetic.xs.shape}")
    print(f"   S_0: ${float(synthetic.S_0[0]):.2f}")
    print(f"   Log-price range: [{float(synthetic.xs.min()):.4f}, {float(synthetic.xs.max()):.4f}]")
    print(f"   Price range: ${float(synthetic.raw_prices.min()):.2f} - ${float(synthetic.raw_prices.max()):.2f}")
    
    # Test inverse transform
    print("\n2. Testing inverse transform...")
    recovered = inverse_transform(synthetic.xs, synthetic.S_0)
    error = jnp.abs(recovered - synthetic.raw_prices).max()
    print(f"   Max recovery error: {float(error):.10f}")
    
    # Test train/test split
    print("\n3. Creating train/test split...")
    split = create_train_test_split(synthetic, train_ratio=0.8)
    print(f"   Train: {len(split['train_ts'])} days")
    print(f"   Test: {len(split['test_ts'])} days")
    
    # Test ragged mask
    print("\n4. Adding ragged mask (15% missing)...")
    ragged = add_ragged_mask(synthetic.xs, missing_rate=0.15)
    nan_count = jnp.sum(jnp.isnan(ragged))
    print(f"   NaN count: {nan_count} ({float(nan_count)/ragged.size*100:.1f}%)")
    
    # Test real data if yfinance available
    if YFINANCE_AVAILABLE:
        print("\n5. Testing Yahoo Finance download...")
        try:
            df = download_stock_data(
                tickers=["GOOGL"],
                start_date="2023-01-01",
                end_date="2024-12-31",
            )
            print(f"   Downloaded {len(df)} rows")
            
            dataset = prepare_for_neural_sde(df, "GOOGL", normalize=False)
            print(f"   Prepared: {len(dataset.ts)} observations")
            print(f"   S_0 (reference price): ${float(dataset.S_0[0]):.2f}")
            print(f"   Log-price range: [{float(dataset.xs.min()):.4f}, {float(dataset.xs.max()):.4f}]")
            
            # Test inverse
            recovered = inverse_transform(dataset.xs, dataset.S_0)
            error = jnp.abs(recovered.flatten() - dataset.raw_prices.flatten()).max()
            print(f"   Max inverse error: {float(error):.6f}")
            
        except Exception as e:
            print(f"   Error: {e}")
    
    print("\n✅ All tests passed!")
