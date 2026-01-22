"""
Evaluation Module - Backtesting and Performance Analysis
=========================================================

This module provides tools for evaluating Neural SDE models:
- Backtesting framework for out-of-sample predictions
- Performance metrics and visualization
- Calibration analysis for uncertainty estimates
"""

from src.evaluation.backtest import (
    BacktestConfig,
    BacktestResult,
    aggregate_backtest_results,
    backtest_neural_sde,
    compute_calibration,
    compute_prediction_intervals,
    compute_rolling_backtest,
    plot_backtest,
    plot_backtest_plotly,
)

__all__ = [
    # Data structures
    "BacktestResult",
    "BacktestConfig",
    # Main functions
    "backtest_neural_sde",
    "compute_rolling_backtest",
    "aggregate_backtest_results",
    # Metrics
    "compute_prediction_intervals",
    "compute_calibration",
    # Visualization
    "plot_backtest",
    "plot_backtest_plotly",
]

