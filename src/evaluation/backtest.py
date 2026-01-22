"""
Backtesting framework for Neural SDE predictions.

This module provides tools to evaluate how well a trained Neural SDE
predicts future market behavior by:
1. Encoding historical data to get the current latent state
2. Generating future paths from that state
3. Comparing predictions to actual outcomes

Key metrics:
- MSE, MAE for point predictions
- Coverage rates for prediction intervals
- Calibration of uncertainty estimates
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float
from typing import NamedTuple, Optional, Callable, Dict, Any, List
from dataclasses import dataclass
import equinox as eqx


class BacktestResult(NamedTuple):
    """Results from backtesting a Neural SDE model."""
    actual: Float[Array, "T D"]           # Actual future values
    predicted_mean: Float[Array, "T D"]   # Mean of predicted paths
    predicted_std: Float[Array, "T D"]    # Std of predicted paths
    predicted_paths: Float[Array, "N T D"]  # All sampled paths
    mse: float                            # Mean squared error
    mae: float                            # Mean absolute error
    rmse: float                           # Root mean squared error
    coverage_90: float                    # % of actuals within 90% CI
    coverage_50: float                    # % of actuals within 50% CI
    sharpe_ratio: Optional[float]         # If returns, compute Sharpe
    direction_accuracy: float             # % of correct direction predictions


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    num_samples: int = 1000        # Number of Monte Carlo paths
    confidence_levels: List[float] = None  # CI levels to compute
    compute_sharpe: bool = True    # Compute Sharpe ratio
    
    def __post_init__(self):
        if self.confidence_levels is None:
            self.confidence_levels = [0.5, 0.9, 0.95, 0.99]


def backtest_neural_sde(
    model: eqx.Module,
    train_ts: Float[Array, "T_train"],
    train_xs: Float[Array, "T_train D"],
    test_ts: Float[Array, "T_test"],
    test_xs: Float[Array, "T_test D"],
    num_samples: int = 1000,
    key: Optional[jr.PRNGKey] = None,
) -> BacktestResult:
    """
    Backtest the Neural SDE by:
    1. Encoding the training data to get initial latent state
    2. Generating future paths from that state
    3. Comparing predictions to actual test data
    
    Args:
        model: Trained LatentSDE or NeuralSDE model
        train_ts, train_xs: Historical data (what the model sees)
        test_ts, test_xs: Future data (what we're predicting)
        num_samples: Number of Monte Carlo paths to generate
        key: JAX random key
        
    Returns:
        BacktestResult with predictions and metrics
    """
    if key is None:
        key = jr.PRNGKey(0)
    
    # Step 1: Encode training data to get initial latent state
    key, subkey = jr.split(key)
    
    # Get the final latent state from training data
    # This represents "where the market is now"
    try:
        # For LatentSDE with encoder
        if hasattr(model, 'encoder'):
            h_T = model.encoder(train_ts, train_xs)
            if hasattr(model, 'project_to_latent'):
                y_0 = model.project_to_latent(h_T)
            else:
                y_0 = h_T
        else:
            # For NeuralSDE without encoder, use last observation
            y_0 = train_xs[-1]
    except Exception as e:
        print(f"Warning: Could not encode training data: {e}")
        y_0 = train_xs[-1]
    
    # Step 2: Generate future paths
    key, subkey = jr.split(key)
    
    try:
        if hasattr(model, 'sample_paths'):
            predicted_paths = model.sample_paths(
                ts=test_ts,
                x0=y_0,
                num_samples=num_samples,
                key=subkey,
            )
        elif hasattr(model, 'generate'):
            predicted_paths = model.generate(
                ts=test_ts,
                num_samples=num_samples,
                key=subkey,
            )
        else:
            # Fallback: sample multiple forward passes
            predicted_paths = _sample_paths_manual(
                model, test_ts, y_0, num_samples, subkey
            )
    except Exception as e:
        print(f"Warning: Path generation failed: {e}")
        # Return dummy predictions
        T_test = len(test_ts)
        D = test_xs.shape[-1] if test_xs.ndim > 1 else 1
        predicted_paths = jnp.zeros((num_samples, T_test, D))
    
    # Ensure correct shape: (num_samples, T_test, D)
    if predicted_paths.ndim == 2:
        predicted_paths = predicted_paths[:, :, None]
    
    # Step 3: Compute statistics
    predicted_mean = jnp.mean(predicted_paths, axis=0)
    predicted_std = jnp.std(predicted_paths, axis=0)
    
    # Ensure test_xs has correct shape
    if test_xs.ndim == 1:
        test_xs = test_xs[:, None]
    
    # Step 4: Compute metrics
    mse = float(jnp.mean((predicted_mean - test_xs) ** 2))
    mae = float(jnp.mean(jnp.abs(predicted_mean - test_xs)))
    rmse = float(jnp.sqrt(mse))
    
    # Coverage: what fraction of actual values fall within prediction intervals?
    lower_90 = jnp.percentile(predicted_paths, 5, axis=0)
    upper_90 = jnp.percentile(predicted_paths, 95, axis=0)
    coverage_90 = float(jnp.mean((test_xs >= lower_90) & (test_xs <= upper_90)))
    
    lower_50 = jnp.percentile(predicted_paths, 25, axis=0)
    upper_50 = jnp.percentile(predicted_paths, 75, axis=0)
    coverage_50 = float(jnp.mean((test_xs >= lower_50) & (test_xs <= upper_50)))
    
    # Compute Sharpe ratio if dealing with returns
    try:
        if test_xs.shape[0] > 1:
            # Assume first column is returns
            pred_returns = predicted_mean[:, 0]
            sharpe = float(jnp.mean(pred_returns) / (jnp.std(pred_returns) + 1e-8) * jnp.sqrt(252))
        else:
            sharpe = None
    except Exception:
        sharpe = None
    
    # Direction accuracy
    if test_xs.shape[0] > 1:
        actual_direction = jnp.sign(jnp.diff(test_xs[:, 0]))
        pred_direction = jnp.sign(jnp.diff(predicted_mean[:, 0]))
        direction_accuracy = float(jnp.mean(actual_direction == pred_direction))
    else:
        direction_accuracy = 0.0
    
    return BacktestResult(
        actual=test_xs,
        predicted_mean=predicted_mean,
        predicted_std=predicted_std,
        predicted_paths=predicted_paths,
        mse=mse,
        mae=mae,
        rmse=rmse,
        coverage_90=coverage_90,
        coverage_50=coverage_50,
        sharpe_ratio=sharpe,
        direction_accuracy=direction_accuracy
    )


def _sample_paths_manual(
    model: eqx.Module,
    ts: Float[Array, "T"],
    x0: Float[Array, "D"],
    num_samples: int,
    key: jr.PRNGKey,
) -> Float[Array, "N T D"]:
    """
    Manually sample paths by calling model multiple times.
    Fallback when model doesn't have sample_paths method.
    """
    paths = []
    keys = jr.split(key, num_samples)
    
    for i, k in enumerate(keys):
        try:
            path = model(ts, x0, key=k)
            paths.append(path)
        except Exception:
            # If model call fails, use random walk
            T = len(ts)
            D = x0.shape[-1] if x0.ndim > 0 else 1
            noise = jr.normal(k, (T, D)) * 0.01
            path = x0 + jnp.cumsum(noise, axis=0)
            paths.append(path)
    
    return jnp.stack(paths, axis=0)


def compute_rolling_backtest(
    model: eqx.Module,
    ts: Float[Array, "T"],
    xs: Float[Array, "T D"],
    window_size: int = 50,
    horizon: int = 10,
    step: int = 5,
    num_samples: int = 100,
    key: Optional[jr.PRNGKey] = None,
) -> List[BacktestResult]:
    """
    Perform rolling window backtests.
    
    This simulates real-world usage where we:
    1. Train on window [t-W, t]
    2. Predict [t, t+H]
    3. Roll forward by step S
    
    Args:
        model: Trained model
        ts: Full time array
        xs: Full feature array
        window_size: Training window size W
        horizon: Prediction horizon H
        step: Roll step S
        num_samples: Monte Carlo samples per window
        key: Random key
        
    Returns:
        List of BacktestResult for each window
    """
    if key is None:
        key = jr.PRNGKey(0)
    
    T = len(ts)
    results = []
    
    start_idx = window_size
    while start_idx + horizon <= T:
        # Training window
        train_ts = ts[start_idx - window_size:start_idx]
        train_xs = xs[start_idx - window_size:start_idx]
        
        # Test window
        test_ts = ts[start_idx:start_idx + horizon]
        test_xs = xs[start_idx:start_idx + horizon]
        
        # Backtest
        key, subkey = jr.split(key)
        result = backtest_neural_sde(
            model=model,
            train_ts=train_ts,
            train_xs=train_xs,
            test_ts=test_ts,
            test_xs=test_xs,
            num_samples=num_samples,
            key=subkey,
        )
        
        results.append(result)
        start_idx += step
    
    return results


def aggregate_backtest_results(results: List[BacktestResult]) -> Dict[str, Any]:
    """
    Aggregate metrics from multiple backtest windows.
    
    Args:
        results: List of BacktestResult from rolling backtest
        
    Returns:
        Dictionary with aggregated statistics
    """
    if not results:
        return {}
    
    mse_values = [r.mse for r in results]
    mae_values = [r.mae for r in results]
    coverage_90_values = [r.coverage_90 for r in results]
    coverage_50_values = [r.coverage_50 for r in results]
    direction_acc_values = [r.direction_accuracy for r in results]
    
    return {
        "num_windows": len(results),
        "mse_mean": float(np.mean(mse_values)),
        "mse_std": float(np.std(mse_values)),
        "mae_mean": float(np.mean(mae_values)),
        "mae_std": float(np.std(mae_values)),
        "coverage_90_mean": float(np.mean(coverage_90_values)),
        "coverage_90_std": float(np.std(coverage_90_values)),
        "coverage_50_mean": float(np.mean(coverage_50_values)),
        "coverage_50_std": float(np.std(coverage_50_values)),
        "direction_accuracy_mean": float(np.mean(direction_acc_values)),
        "direction_accuracy_std": float(np.std(direction_acc_values)),
    }


def plot_backtest(
    result: BacktestResult,
    title: str = "Backtest Results",
    show_paths: int = 50,
):
    """
    Visualize backtest results with matplotlib.
    
    Args:
        result: BacktestResult to visualize
        title: Plot title
        show_paths: Number of sample paths to display
        
    Returns:
        matplotlib Figure object
    """
    import matplotlib.pyplot as plt
    
    T = len(result.actual)
    t = np.arange(T)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Predictions vs Actual
    ax1 = axes[0]
    
    # Get first dimension for plotting
    actual = np.array(result.actual[:, 0] if result.actual.ndim > 1 else result.actual)
    pred_mean = np.array(result.predicted_mean[:, 0] if result.predicted_mean.ndim > 1 else result.predicted_mean)
    paths = np.array(result.predicted_paths[:, :, 0] if result.predicted_paths.ndim > 2 else result.predicted_paths)
    
    ax1.plot(t, actual, 'k-', label='Actual', linewidth=2)
    ax1.plot(t, pred_mean, 'b--', label='Predicted Mean', linewidth=2)
    
    # Confidence intervals
    lower_90 = np.percentile(paths, 5, axis=0)
    upper_90 = np.percentile(paths, 95, axis=0)
    ax1.fill_between(t, lower_90, upper_90, alpha=0.3, color='blue', label='90% CI')
    
    lower_50 = np.percentile(paths, 25, axis=0)
    upper_50 = np.percentile(paths, 75, axis=0)
    ax1.fill_between(t, lower_50, upper_50, alpha=0.5, color='blue', label='50% CI')
    
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Value')
    ax1.set_title(f'{title}\nMSE: {result.mse:.4f}, MAE: {result.mae:.4f}, RMSE: {result.rmse:.4f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Sample paths
    ax2 = axes[1]
    for i in range(min(show_paths, len(paths))):
        ax2.plot(t, paths[i], alpha=0.1, color='blue')
    ax2.plot(t, actual, 'k-', label='Actual', linewidth=2)
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Value')
    ax2.set_title(f'Sample Paths (Coverage 90%: {result.coverage_90:.1%}, 50%: {result.coverage_50:.1%})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_backtest_plotly(
    result: BacktestResult,
    title: str = "Backtest Results",
    show_paths: int = 50,
):
    """
    Visualize backtest results with Plotly (interactive).
    
    Args:
        result: BacktestResult to visualize
        title: Plot title
        show_paths: Number of sample paths to display
        
    Returns:
        Plotly Figure object
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    T = len(result.actual)
    t = np.arange(T)
    
    # Get first dimension
    actual = np.array(result.actual[:, 0] if result.actual.ndim > 1 else result.actual)
    pred_mean = np.array(result.predicted_mean[:, 0] if result.predicted_mean.ndim > 1 else result.predicted_mean)
    paths = np.array(result.predicted_paths[:, :, 0] if result.predicted_paths.ndim > 2 else result.predicted_paths)
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            f"Predictions vs Actual (MSE: {result.mse:.4f})",
            f"Sample Paths (Coverage 90%: {result.coverage_90:.1%})"
        ),
        vertical_spacing=0.12
    )
    
    # Plot 1: Main comparison
    # 90% CI
    lower_90 = np.percentile(paths, 5, axis=0)
    upper_90 = np.percentile(paths, 95, axis=0)
    
    fig.add_trace(go.Scatter(
        x=np.concatenate([t, t[::-1]]),
        y=np.concatenate([upper_90, lower_90[::-1]]),
        fill='toself',
        fillcolor='rgba(0, 100, 255, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='90% CI',
        showlegend=True
    ), row=1, col=1)
    
    # 50% CI
    lower_50 = np.percentile(paths, 25, axis=0)
    upper_50 = np.percentile(paths, 75, axis=0)
    
    fig.add_trace(go.Scatter(
        x=np.concatenate([t, t[::-1]]),
        y=np.concatenate([upper_50, lower_50[::-1]]),
        fill='toself',
        fillcolor='rgba(0, 100, 255, 0.4)',
        line=dict(color='rgba(255,255,255,0)'),
        name='50% CI',
        showlegend=True
    ), row=1, col=1)
    
    # Actual
    fig.add_trace(go.Scatter(
        x=t, y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='black', width=2)
    ), row=1, col=1)
    
    # Predicted mean
    fig.add_trace(go.Scatter(
        x=t, y=pred_mean,
        mode='lines',
        name='Predicted Mean',
        line=dict(color='blue', width=2, dash='dash')
    ), row=1, col=1)
    
    # Plot 2: Sample paths
    for i in range(min(show_paths, len(paths))):
        fig.add_trace(go.Scatter(
            x=t, y=paths[i],
            mode='lines',
            line=dict(color='blue', width=0.5),
            opacity=0.1,
            showlegend=False
        ), row=2, col=1)
    
    # Actual on sample paths plot
    fig.add_trace(go.Scatter(
        x=t, y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='black', width=2),
        showlegend=False
    ), row=2, col=1)
    
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=18)),
        height=700,
        paper_bgcolor='rgba(20,20,30,1)',
        plot_bgcolor='rgba(30,30,40,1)',
        font=dict(color='white'),
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='white',
            borderwidth=1
        )
    )
    
    fig.update_xaxes(
        gridcolor='rgba(100,100,100,0.3)',
        title_text='Time Step'
    )
    fig.update_yaxes(
        gridcolor='rgba(100,100,100,0.3)',
        title_text='Value'
    )
    
    return fig


def compute_prediction_intervals(
    predicted_paths: Float[Array, "N T D"],
    levels: List[float] = None
) -> Dict[float, Dict[str, Float[Array, "T D"]]]:
    """
    Compute prediction intervals at multiple confidence levels.
    
    Args:
        predicted_paths: Monte Carlo paths (N samples, T timesteps, D dims)
        levels: Confidence levels (e.g., 0.9 for 90% CI)
        
    Returns:
        Dictionary mapping level -> {"lower": array, "upper": array}
    """
    if levels is None:
        levels = [0.5, 0.9, 0.95, 0.99]
    
    intervals = {}
    
    for level in levels:
        alpha = (1 - level) / 2
        lower = jnp.percentile(predicted_paths, alpha * 100, axis=0)
        upper = jnp.percentile(predicted_paths, (1 - alpha) * 100, axis=0)
        
        intervals[level] = {
            "lower": lower,
            "upper": upper
        }
    
    return intervals


def compute_calibration(
    actual: Float[Array, "T D"],
    predicted_paths: Float[Array, "N T D"],
    levels: List[float] = None
) -> Dict[str, Any]:
    """
    Compute calibration metrics for uncertainty estimates.
    
    A well-calibrated model should have:
    - 90% of actuals within 90% CI
    - 50% of actuals within 50% CI
    - etc.
    
    Args:
        actual: Actual values
        predicted_paths: Monte Carlo predictions
        levels: Confidence levels to check
        
    Returns:
        Dictionary with expected vs observed coverage
    """
    if levels is None:
        levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    expected = []
    observed = []
    
    for level in levels:
        alpha = (1 - level) / 2
        lower = jnp.percentile(predicted_paths, alpha * 100, axis=0)
        upper = jnp.percentile(predicted_paths, (1 - alpha) * 100, axis=0)
        
        in_interval = (actual >= lower) & (actual <= upper)
        coverage = float(jnp.mean(in_interval))
        
        expected.append(level)
        observed.append(coverage)
    
    # Compute calibration error
    calibration_error = np.mean(np.abs(np.array(expected) - np.array(observed)))
    
    return {
        "expected_coverage": expected,
        "observed_coverage": observed,
        "calibration_error": calibration_error,
        "is_well_calibrated": calibration_error < 0.1
    }
