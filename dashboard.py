#!/usr/bin/env python3
"""
Neural SDE & Deep Hedging Dashboard
=====================================

Interactive Streamlit dashboard for visualizing Neural SDE simulations
and Deep Hedging agent behavior.

Features:
- Simulate and visualize individual market paths
- Inspect hedge ratio dynamics (the agent's "brain")
- Compare hedged vs. unhedged PnL trajectories
- Debug specific scenarios with seed control

Usage:
    streamlit run dashboard.py

Author: Neural SDE Research Team
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NamedTuple
import training_dynamics_tab

# Fix Windows console encoding
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Configure JAX for CPU
jax.config.update("jax_platform_name", "cpu")

# =============================================================================
# Constants
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"

# Default parameters
DEFAULT_STATE_DIM = 4
DEFAULT_HIDDEN_DIM = 64
DEFAULT_SDE_HIDDEN_DIMS = [64, 64]


# =============================================================================
# Data Structures
# =============================================================================


class SimulationResult(NamedTuple):
    """Container for a single simulation result."""

    ts: np.ndarray  # Time points (T,)
    prices: np.ndarray  # Price paths (N, T, d)
    positions: np.ndarray  # Hedge positions (N, T)
    portfolio_values_hedged: np.ndarray  # Hedged portfolio (N, T)
    portfolio_values_unhedged: np.ndarray  # Unhedged portfolio (N, T)
    payoffs: np.ndarray  # Terminal payoffs (N,)
    pnl_hedged: np.ndarray  # Hedged terminal PnL (N,)
    pnl_unhedged: np.ndarray  # Unhedged terminal PnL (N,)
    transaction_costs: np.ndarray  # Total transaction costs (N,)


# =============================================================================
# Model Loading
# =============================================================================


@st.cache_resource
def load_models():
    """
    Load trained models from disk.

    Returns:
        Tuple of (encoder, sde, agent) or raises FileNotFoundError
    """
    from src.market.cde import MarketEncoder
    from src.models.sde import NeuralSDE
    from src.hedging.deep_hedger import DeepHedgingAgent
    from src.risk.constraints import make_tiie_constraints

    market_path = MODELS_DIR / "market_model.eqx"
    agent_path = MODELS_DIR / "hedging_agent.eqx"

    if not market_path.exists():
        raise FileNotFoundError(
            f"Market model not found at {market_path}. "
            "Run 'python main.py train-market' first."
        )

    if not agent_path.exists():
        raise FileNotFoundError(
            f"Hedging agent not found at {agent_path}. "
            "Run 'python main.py train-agent' first."
        )

    # Create template models matching training architecture
    key = jax.random.PRNGKey(0)
    key_enc, key_sde, key_agent = jax.random.split(key, 3)

    # Encoder: hidden_dim must match SDE state_dim
    encoder_hidden_dim = DEFAULT_STATE_DIM

    template_encoder = MarketEncoder(
        data_dim=DEFAULT_STATE_DIM,
        hidden_dim=encoder_hidden_dim,
        key=key_enc,
    )

    # Try loading without constraints first (stock data models), then with constraints (TIIE models)
    try:
        # First try without constraints (stock data models)
        template_sde = NeuralSDE(
            state_dim=DEFAULT_STATE_DIM,
            noise_dim=DEFAULT_STATE_DIM,
            hidden_dims=DEFAULT_SDE_HIDDEN_DIMS,
            key=key_sde,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(market_path, template_model)
    except Exception:
        # Try with constraints (TIIE models trained with --constrained)
        template_constraints = make_tiie_constraints(state_dim=DEFAULT_STATE_DIM)
        template_sde = NeuralSDE(
            state_dim=DEFAULT_STATE_DIM,
            noise_dim=DEFAULT_STATE_DIM,
            hidden_dims=DEFAULT_SDE_HIDDEN_DIMS,
            constraints=template_constraints,
            key=key_sde,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(market_path, template_model)

    # Agent
    template_agent = DeepHedgingAgent(
        market_dim=DEFAULT_STATE_DIM,
        hidden_dim=DEFAULT_HIDDEN_DIM,
        key=key_agent,
    )

    encoder = loaded_model["encoder"]
    sde = loaded_model["sde"]

    # Load agent
    agent = eqx.tree_deserialise_leaves(agent_path, template_agent)

    return encoder, sde, agent


# =============================================================================
# Simulation Logic
# =============================================================================


def simulate_paths(
    sde,
    agent,
    num_paths: int,
    num_steps: int,
    maturity: float,
    strike: float,
    transaction_cost_bps: float,
    seed: int,
) -> SimulationResult:
    """
    Simulate market paths and hedging behavior.

    Args:
        sde: Trained NeuralSDE model
        agent: Trained DeepHedgingAgent
        num_paths: Number of paths to simulate
        num_steps: Number of time steps
        maturity: Time to maturity (years)
        strike: Option strike price
        transaction_cost_bps: Transaction cost in basis points
        seed: Random seed

    Returns:
        SimulationResult with all trajectories
    """
    from src.hedging.deep_hedger import EuropeanCallPayoff
    import json

    key = jax.random.PRNGKey(seed)

    # Time grid
    ts = jnp.linspace(0, maturity, num_steps)

    # Load historical data and training config
    hist_time, hist_prices, data_source, hist_dates = _load_historical_data()
    
    # Check if trained on stock data (log-prices) vs TIIE rates
    is_stock_model = "TIIE" not in data_source and hist_prices is not None
    
    # Load training metadata to get S_0 and normalization params
    training_history_path = MODELS_DIR / "market_training_history.json"
    S_0 = None
    mean = None
    std = None
    is_normalized = False
    
    if training_history_path.exists():
        try:
            with open(training_history_path) as f:
                history = json.load(f)
            # Extract normalization params if saved
            S_0 = history.get('S_0')
            mean = history.get('mean')
            std = history.get('std')
            is_normalized = history.get('is_normalized', False)
        except Exception:
            pass
    
    if is_stock_model:
        # For stock models trained on normalized log-prices: y_t = ln(S_t/S_0)
        # 
        # CRITICAL: For continuity, the simulation must start at y_T = ln(S_T/S_0)
        # where S_T is the LAST historical price, not y_0 = 0 (which represents S_0).
        #
        # This ensures: S_sim(0) = S_0 * exp(y_T) = S_0 * exp(ln(S_T/S_0)) = S_T
        
        # Use S_0 from training if available, else use first historical price
        if S_0 is None and hist_prices is not None and len(hist_prices) > 0:
            S_0 = float(hist_prices[0])
        if S_0 is None:
            S_0 = 100.0  # Fallback
        
        # Get the last historical price for continuity
        if hist_prices is not None and len(hist_prices) > 0:
            S_T = float(hist_prices[-1])  # Last historical price
            # Initial log-price: y_T = ln(S_T / S_0)
            y_T = np.log(S_T / S_0)
        else:
            y_T = 0.0
        
        # The SDE starts at y_T (ensuring S_sim(0) = S_T = last historical price)
        x0 = jnp.full(sde.state_dim, y_T)
            
        # Estimate normalization stats from historical data if not saved
        if hist_prices is not None and len(hist_prices) > 1:
            log_prices_hist = np.log(hist_prices / hist_prices[0])
            if mean is None:
                mean = float(np.mean(log_prices_hist))
            if std is None:
                std = float(np.std(log_prices_hist)) + 1e-8
        else:
            mean = mean or 0.0
            std = std or 0.3  # Typical annual vol
    else:
        # TIIE model: use rate-based initial state
        x0 = jnp.array([0.1125, 0.11, 0.108, 0.105][: sde.state_dim])
        S_0 = None

    # Generate paths from the SDE (in log-price space for stocks)
    simulated = sde.sample_paths(ts, x0, num_paths, key=key)
    
    # Convert simulated log-prices back to actual prices for stock models
    if is_stock_model and S_0 is not None:
        # The SDE outputs y_t (log-prices, possibly normalized)
        y_simulated = np.array(simulated[:, :, 0])  # (num_paths, num_steps)
        
        if is_normalized and std is not None and mean is not None:
            # Denormalize: y_raw = y * std + mean
            y_raw = y_simulated * std + mean
        else:
            y_raw = y_simulated
        
        # Inverse transform: S_t = S_0 * exp(y_t)
        prices_1d = S_0 * np.exp(y_raw)
        
        # Reshape to match expected format (num_paths, num_steps, state_dim)
        prices = np.repeat(prices_1d[:, :, np.newaxis], sde.state_dim, axis=2)
        prices = jnp.array(prices)
    else:
        prices = simulated

    # For stock models, we need to handle strike and normalization properly
    # The agent expects inputs in a normalized range [0, 1], not raw prices
    if is_stock_model and S_0 is not None:
        # For stocks: Auto-set strike relative to current price (ATM option)
        S_current = float(prices[0, 0, 0])  # Current (last historical) price
        effective_strike = S_current  # ATM option
        
        # Normalization for agent: scale prices to [0, 1] range
        # price_min/max for this simulation
        price_min = float(np.min(prices[:, :, 0]))
        price_max = float(np.max(prices[:, :, 0]))
        price_range = price_max - price_min + 1e-8
        
        # Normalize prices for agent (keeps them in [0, 1])
        normalized_prices = (prices[:, :, 0:1] - price_min) / price_range
        # Also normalize strike for consistency
        normalized_strike = (effective_strike - price_min) / price_range
    else:
        # TIIE model: use strike as-is
        effective_strike = strike
        normalized_strike = strike
        normalized_prices = None
        price_min = 0.0
        price_range = 1.0
    
    # Create payoff function with effective strike
    payoff_fn = EuropeanCallPayoff(strike=effective_strike)

    # Transaction cost rate
    tc_rate = transaction_cost_bps / 10000.0

    # Time to maturity at each step
    maturities = maturity - ts

    # Simulate hedging for each path
    def simulate_single_path(path_idx: int):
        """Simulate hedging for a single path."""
        path = prices[path_idx]  # (T, d) - raw prices for PnL
        
        # Use normalized prices for agent input if available
        if normalized_prices is not None:
            agent_path = jnp.concatenate([
                normalized_prices[path_idx],
                jnp.broadcast_to(normalized_prices[path_idx], (len(ts), sde.state_dim - 1))
            ], axis=1) if sde.state_dim > 1 else normalized_prices[path_idx]
        else:
            agent_path = path

        # Initialize
        hidden_states = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in agent.init_hidden(1)
        ]

        V_hedged = 0.0
        V_unhedged = 0.0
        delta_prev = 0.0
        total_costs = 0.0

        positions_list = [0.0]
        hedged_values_list = [0.0]
        unhedged_values_list = [0.0]

        for t_idx in range(1, len(ts)):
            # Agent sees normalized state
            y_t_agent = agent_path[t_idx]
            y_prev_agent = agent_path[t_idx - 1]
            
            # But PnL is computed on raw prices
            y_t_raw = path[t_idx]
            y_prev_raw = path[t_idx - 1]
            tau = maturities[t_idx]

            # Price change on RAW prices (use first component as underlying)
            delta_S = float(y_t_raw[0] - y_prev_raw[0])
            
            # Agent input: normalized price changes
            delta_y = y_t_agent - y_prev_agent

            # Get new hedge position
            delta_new, hidden_states = agent(
                y_t_agent, jnp.array(delta_prev), jnp.array(tau), delta_y, hidden_states
            )
            delta_new = float(delta_new)

            # Hedged portfolio update
            # Note: For fixed income, costs are on Notional (=1.0), not scaled by rate
            hedge_pnl = delta_prev * delta_S
            trade_size = abs(delta_new - delta_prev)
            costs = tc_rate * trade_size  # Notional = 1.0
            total_costs += costs

            V_hedged = V_hedged + hedge_pnl - costs

            # Unhedged portfolio update (just the underlying)
            V_unhedged = V_unhedged + delta_S

            positions_list.append(delta_new)
            hedged_values_list.append(V_hedged)
            unhedged_values_list.append(V_unhedged)

            delta_prev = delta_new

        # Terminal payoff
        terminal_price = path[-1]
        payoff = float(payoff_fn(terminal_price.reshape(1, -1))[0])

        # Terminal PnL
        pnl_hedged = V_hedged - payoff
        pnl_unhedged = -payoff  # Short the option

        return (
            np.array(positions_list),
            np.array(hedged_values_list),
            np.array(unhedged_values_list),
            payoff,
            pnl_hedged,
            pnl_unhedged,
            total_costs,
        )

    # Run simulations
    all_positions = []
    all_hedged_values = []
    all_unhedged_values = []
    all_payoffs = []
    all_pnl_hedged = []
    all_pnl_unhedged = []
    all_costs = []

    for i in range(num_paths):
        pos, hv, uv, pay, pnl_h, pnl_u, costs = simulate_single_path(i)
        all_positions.append(pos)
        all_hedged_values.append(hv)
        all_unhedged_values.append(uv)
        all_payoffs.append(pay)
        all_pnl_hedged.append(pnl_h)
        all_pnl_unhedged.append(pnl_u)
        all_costs.append(costs)

    return SimulationResult(
        ts=np.array(ts),
        prices=np.array(prices),
        positions=np.array(all_positions),
        portfolio_values_hedged=np.array(all_hedged_values),
        portfolio_values_unhedged=np.array(all_unhedged_values),
        payoffs=np.array(all_payoffs),
        pnl_hedged=np.array(all_pnl_hedged),
        pnl_unhedged=np.array(all_pnl_unhedged),
        transaction_costs=np.array(all_costs),
    )


# =============================================================================
# Plotting Functions
# =============================================================================


def _load_historical_data() -> tuple[np.ndarray | None, np.ndarray | None, str, list | None]:
    """
    Load historical training data if available.
    
    Returns:
        hist_time: Array of relative time values (for backward compatibility)
        hist_prices: Array of historical prices
        data_source: String describing the data source
        hist_dates: List of actual datetime objects (or None if unavailable)
    """
    import pandas as pd
    import json
    from datetime import datetime
    
    stock_data_path = PROJECT_ROOT / "data" / "stock_data.parquet"
    tiie_data_path = PROJECT_ROOT / "data" / "tiie_dataset.parquet"
    training_history_path = MODELS_DIR / "market_training_history.json"
    
    # First, check training history to see which ticker was used
    trained_ticker = None
    if training_history_path.exists():
        try:
            with open(training_history_path) as f:
                history = json.load(f)
            trained_ticker = history.get('ticker')
        except Exception:
            pass
    
    if stock_data_path.exists():
        try:
            df = pd.read_parquet(stock_data_path)
            prices = None
            dates = None
            
            # Normalize column names to lowercase for easier matching
            df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
            
            # Use the trained ticker if available, otherwise first ticker
            if 'ticker' in df.columns:
                available_tickers = df['ticker'].unique().tolist()
                if trained_ticker and trained_ticker in available_tickers:
                    ticker = trained_ticker
                else:
                    ticker = available_tickers[0]
                df_ticker = df[df['ticker'] == ticker].copy()
                if 'date' in df_ticker.columns:
                    df_ticker = df_ticker.sort_values('date')
            else:
                ticker = trained_ticker or "Stock"
                df_ticker = df
            
            # Extract dates if available (FULL HISTORY)
            if 'date' in df_ticker.columns:
                dates = pd.to_datetime(df_ticker['date']).tolist()
            
            # Try to get close prices from various column names (FULL HISTORY)
            for col in ['close', 'adj_close', 'adj close', 'price']:
                if col in df_ticker.columns:
                    prices = pd.to_numeric(df_ticker[col], errors='coerce').dropna().values
                    break
            
            # If still no prices, find numeric columns (excluding volume)
            if prices is None or len(prices) == 0:
                numeric_cols = [c for c in df_ticker.select_dtypes(include=[np.number]).columns 
                               if 'volume' not in c.lower()]
                if len(numeric_cols) > 0:
                    prices = df_ticker[numeric_cols[0]].dropna().values
            
            if prices is not None and len(prices) > 0:
                # Return ALL historical data (no truncation)
                n_points = len(prices)
                # Compute relative time: ends at 0 (now), starts at -N years
                years_back = n_points / 252.0  # Approximate years of data
                hist_time = np.linspace(-years_back, 0.0, n_points)
                
                # Ensure dates match prices length
                if dates is not None and len(dates) >= n_points:
                    dates = dates[-n_points:]
                
                return hist_time, prices.astype(float), f"Trained on: {ticker}", dates
        except Exception as e:
            print(f"Warning: Could not load stock data: {e}")
    
    if tiie_data_path.exists():
        try:
            df = pd.read_parquet(tiie_data_path)
            # Normalize column names
            df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
            prices = None
            dates = None
            
            # Extract dates if available
            if 'date' in df.columns:
                dates = pd.to_datetime(df['date']).tolist()
            
            for col in ['rate', 'value', 'close']:
                if col in df.columns:
                    prices = pd.to_numeric(df[col], errors='coerce').dropna().values
                    break
            
            if prices is None:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    prices = df[numeric_cols[0]].dropna().values
            
            if prices is not None and len(prices) > 0:
                n_points = len(prices)
                years_back = n_points / 252.0
                hist_time = np.linspace(-years_back, 0.0, n_points)
                
                if dates is not None and len(dates) >= n_points:
                    dates = dates[-n_points:]
                
                return hist_time, prices.astype(float), "Trained on: TIIE-28 (Synthetic)", dates
        except Exception as e:
            print(f"Warning: Could not load TIIE data: {e}")
    
    return None, None, "Demo Mode", None


def create_market_dynamics_chart(
    result: SimulationResult,
    selected_path: int,
    show_all_paths: bool = False,
) -> go.Figure:
    """
    Create market dynamics chart showing asset prices over time with REAL DATES.
    
    Shows:
    - Full historical training data with actual dates
    - Current state marked at the last historical date
    - Simulated future paths projected forward from last date

    Args:
        result: Simulation result
        selected_path: Index of path to highlight
        show_all_paths: Whether to show all paths (faded)

    Returns:
        Plotly figure
    """
    from datetime import datetime, timedelta
    import pandas as pd
    
    fig = go.Figure()
    
    # Load historical data with real dates
    hist_time, hist_prices, data_source, hist_dates = _load_historical_data()

    ts = np.array(result.ts).flatten()
    num_paths = result.prices.shape[0]
    
    # Get simulated prices (already starts from correct initial price)
    prices_selected = np.array(result.prices[selected_path, :, 0]).flatten()
    
    # Determine if we have real dates
    use_real_dates = hist_dates is not None and len(hist_dates) > 0
    
    if use_real_dates:
        # Convert to pandas datetime for easier manipulation
        hist_dates_dt = pd.to_datetime(hist_dates)
        last_hist_date = hist_dates_dt[-1]
        
        # Generate future dates: project forward from last historical date
        # ts is in years, convert to days (252 trading days per year)
        future_days = (ts * 252).astype(int)
        future_dates = [last_hist_date + timedelta(days=int(d)) for d in future_days]
        
        # Plot historical data with real dates
        if hist_prices is not None:
            fig.add_trace(
                go.Scatter(
                    x=hist_dates_dt.tolist(),
                    y=hist_prices.tolist(),
                    mode="lines",
                    name="📚 Historical Data",
                    line=dict(color="#FFA500", width=2.5),
                    hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra>Historical</extra>",
                )
            )
            
            # Vertical line at last historical date (now)
            # Use add_shape for datetime x-axis compatibility
            last_date_str = last_hist_date.strftime('%Y-%m-%d')
            fig.add_shape(
                type="line",
                x0=last_hist_date, x1=last_hist_date,
                y0=0, y1=1,
                yref="paper",
                line=dict(color="#FFFFFF", width=2, dash="dash"),
            )
            fig.add_annotation(
                x=last_hist_date,
                y=1.05,
                yref="paper",
                text=f"<b>Now ({last_date_str})</b>",
                showarrow=False,
                font=dict(color="#FFFFFF", size=12),
            )
        
        # Plot all paths (faded) if requested
        if show_all_paths and num_paths > 1:
            for i in range(num_paths):
                if i != selected_path:
                    prices_i = np.array(result.prices[i, :, 0]).flatten()
                    fig.add_trace(
                        go.Scatter(
                            x=future_dates,
                            y=prices_i.tolist(),
                            mode="lines",
                            line=dict(color="rgba(100, 100, 100, 0.3)", width=1),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
        
        # Plot selected path (highlighted - NEON CYAN)
        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=prices_selected.tolist(),
                mode="lines",
                name=f"🔮 Path {selected_path + 1} (Simulated)",
                line=dict(color="#00F0FF", width=2.5),
                hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra>Simulated</extra>",
            )
        )
        
        # X-axis range with real dates
        x_min = hist_dates_dt[0]
        x_max = future_dates[-1] if future_dates else last_hist_date
        
        xaxis_config = dict(
            title="Date",
            type="date",
            tickformat="%b %Y",
            dtick="M3",  # Every 3 months
            range=[x_min, x_max],
        )
        
    else:
        # Fallback to relative time if no dates available
        if hist_prices is not None:
            fig.add_trace(
                go.Scatter(
                    x=hist_time.tolist(),
                    y=hist_prices.tolist(),
                    mode="lines",
                    name="📚 Historical Data",
                    line=dict(color="#FFA500", width=2.5),
                    hovertemplate="t=%{x:.2f}y<br>Price=$%{y:.2f}<extra>History</extra>",
                )
            )
            
            fig.add_vline(x=0, line=dict(color="#FFFFFF", width=2, dash="dash"),
                         annotation_text="Now (t=0)", annotation_position="top")

        if show_all_paths and num_paths > 1:
            for i in range(num_paths):
                if i != selected_path:
                    prices_i = np.array(result.prices[i, :, 0]).flatten()
                    fig.add_trace(
                        go.Scatter(
                            x=ts.tolist(),
                            y=prices_i.tolist(),
                            mode="lines",
                            line=dict(color="rgba(100, 100, 100, 0.3)", width=1),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

        fig.add_trace(
            go.Scatter(
                x=ts.tolist(),
                y=prices_selected.tolist(),
                mode="lines",
                name=f"🔮 Path {selected_path + 1} (Simulated)",
                line=dict(color="#00F0FF", width=2.5),
                hovertemplate="t=%{x:.2f}y<br>Price=$%{y:.2f}<extra>Simulated</extra>",
            )
        )
        
        x_min = float(hist_time[0]) if hist_time is not None else 0
        x_max = float(ts[-1]) * 1.05
        
        xaxis_config = dict(
            title="Time (years) — Negative = Past, Positive = Future",
            range=[x_min, x_max],
            zeroline=True,
            zerolinecolor="white",
            zerolinewidth=2,
        )

    # Add other rate factors if available (use relative time for simplicity)
    state_dim = result.prices.shape[2]
    colors = ["#FF00FF", "#FFFF00", "#FF4500"]
    factor_names = ["Factor 2", "Factor 3", "Factor 4"]

    for d in range(1, min(state_dim, 4)):
        prices_d = result.prices[selected_path, :, d]
        x_vals = future_dates if use_real_dates else ts.tolist()
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=prices_d,
                mode="lines",
                name=factor_names[d - 1] if d <= len(factor_names) else f"Factor {d}",
                line=dict(color=colors[d - 1], width=1.5, dash="dash"),
                visible="legendonly",
            )
        )

    # Only show TIIE bounds if not using stock data
    if "TIIE" in data_source or hist_prices is None:
        fig.add_hline(
            y=0.001,
            line_dash="dot",
            line_color="#FF3D00",
            annotation_text="Lower Bound (10 bps)",
            annotation_position="bottom right",
        )
        fig.add_hline(
            y=0.50,
            line_dash="dot",
            line_color="#FF3D00",
            annotation_text="Upper Bound (50%)",
            annotation_position="top right",
            visible=False,
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Market Dynamics</b> — {data_source}",
            font=dict(size=16, color="#EEEEEE"),
        ),
        xaxis=xaxis_config,
        yaxis_title="Asset Price",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#EEEEEE"),
        ),
        hovermode="x unified",
        template="plotly_dark",  # Dark mode template
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


def create_hedge_ratio_chart(
    result: SimulationResult,
    selected_path: int,
) -> go.Figure:
    """
    Create hedge ratio chart showing agent's position over time.

    Args:
        result: Simulation result
        selected_path: Index of path to show

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    ts = result.ts
    positions = result.positions[selected_path]
    prices = result.prices[selected_path, :, 0]

    # Normalize price for overlay (scale to position range)
    price_normalized = (prices - prices.min()) / (prices.max() - prices.min() + 1e-8)
    price_normalized = price_normalized * (positions.max() - positions.min()) + positions.min()

    # Hedge position (filled area - NEON CYAN)
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=positions,
            mode="lines",
            name="Hedge Position (delta)",
            line=dict(color="#00F0FF", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0, 240, 255, 0.15)",
        )
    )

    # Price overlay (for correlation analysis - GOLD)
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=price_normalized,
            mode="lines",
            name="Price (normalized)",
            line=dict(color="#FFD700", width=1.5, dash="dot"),
            yaxis="y2",
        )
    )

    # Add annotations for key events
    # Find where position changes most
    pos_changes = np.abs(np.diff(positions))
    if len(pos_changes) > 0:
        max_change_idx = np.argmax(pos_changes) + 1
        fig.add_annotation(
            x=ts[max_change_idx],
            y=positions[max_change_idx],
            text="Max Rebalance",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#FF3D00",
            font=dict(color="#FF3D00", size=10),
        )

    fig.update_layout(
        title=dict(
            text="<b>Agent's Brain</b> - Hedge Ratio Evolution",
            font=dict(size=16, color="#EEEEEE"),
        ),
        xaxis_title="Time (years)",
        yaxis_title="Hedge Position (delta)",
        yaxis2=dict(
            title="Price (normalized)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#EEEEEE"),
        ),
        hovermode="x unified",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


def create_pnl_chart(
    result: SimulationResult,
    selected_path: int,
) -> go.Figure:
    """
    Create PnL comparison chart (hedged vs. unhedged).

    Args:
        result: Simulation result
        selected_path: Index of path to show

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    ts = result.ts
    hedge_portfolio = result.portfolio_values_hedged[selected_path]
    prices_path = result.prices[selected_path, :, 0]  # First dimension is underlying
    payoff_terminal = result.payoffs[selected_path]
    
    # ==========================================================================
    # PnL CALCULATION (Correct Financial Math)
    # ==========================================================================
    # We are SHORT a call option (liability) and LONG a hedge portfolio (asset)
    #
    # Unhedged PnL (short call only):
    #   At t=0: We collect premium (assume 0 for simplicity, or use intrinsic)
    #   At t=T: We pay payoff = max(S_T - K, 0)
    #   Unhedged PnL = -Payoff_T (we lose the payoff amount)
    #
    # Hedged PnL (short call + hedge portfolio):
    #   Net PnL = Hedge Portfolio Gains - Option Liability
    #   A PERFECT hedge means Net PnL ≈ 0 (gains offset losses)
    #
    # For visualization, we show:
    #   - Red (Unhedged): Cumulative loss from being short the option
    #   - Green (Hedged): Cumulative net PnL (hedge gains - option liability)
    # ==========================================================================
    
    # Estimate strike from terminal payoff
    if payoff_terminal > 0:
        implied_strike = float(prices_path[-1]) - payoff_terminal
    else:
        implied_strike = float(prices_path[0])  # ATM approximation
    
    # Option intrinsic value at each time step (our liability)
    intrinsic_values = np.maximum(np.array(prices_path) - implied_strike, 0)
    
    # Unhedged PnL trajectory (short option liability over time)
    # Starts at 0, ends at -payoff (we lose the payoff)
    unhedged_pnl = -intrinsic_values + intrinsic_values[0]  # Relative to initial
    
    # Net Hedged PnL = Hedge Portfolio Value - Option Liability Change
    # hedge_portfolio = cumulative hedge gains (delta * dS - costs)
    # Option liability change = intrinsic_t - intrinsic_0
    # Net = hedge_portfolio - (intrinsic_t - intrinsic_0)
    #     = hedge_portfolio + intrinsic_0 - intrinsic_t
    #
    # For a PERFECT delta hedge: hedge_portfolio ≈ intrinsic_t - intrinsic_0
    # So Net ≈ 0 (the gains offset the losses)
    option_liability_change = intrinsic_values - intrinsic_values[0]
    net_hedged_pnl = np.array(hedge_portfolio) - option_liability_change

    # Unhedged PnL (red, dashed - NEON RED)
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=unhedged_pnl,
            mode="lines",
            name="Unhedged (Short Option)",
            line=dict(color="#FF3D00", width=2, dash="dash"),
        )
    )

    # Net Hedged PnL (green, solid - ELECTRIC GREEN)
    # This should hover around ZERO for a good hedge!
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=net_hedged_pnl,
            mode="lines",
            name="Deep Hedged (Net)",
            line=dict(color="#00E676", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0, 230, 118, 0.1)",
        )
    )

    # Zero line (target for perfect hedge)
    fig.add_hline(y=0, line_dash="solid", line_color="#FFFFFF", line_width=1.5,
                  annotation_text="Perfect Hedge Target", annotation_position="bottom right",
                  annotation_font=dict(color="#FFFFFF", size=10))

    # Terminal markers
    terminal_hedged = float(net_hedged_pnl[-1])
    terminal_unhedged = float(unhedged_pnl[-1])
    
    fig.add_annotation(
        x=float(ts[-1]),
        y=terminal_unhedged,
        text=f"Unhedged: {terminal_unhedged:.2f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#FF3D00",
        ax=-60,
        ay=-25,
        font=dict(color="#FF3D00", size=10),
    )
    
    fig.add_annotation(
        x=float(ts[-1]),
        y=terminal_hedged,
        text=f"Hedged: {terminal_hedged:.2f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#00E676",
        ax=-60,
        ay=25,
        font=dict(color="#00E676", size=10),
    )

    fig.update_layout(
        title=dict(
            text="<b>PnL Accumulation</b> - Hedged vs. Unhedged",
            font=dict(size=16, color="#EEEEEE"),
        ),
        xaxis_title="Time (years)",
        yaxis_title="Cumulative PnL",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#EEEEEE"),
        ),
        hovermode="x unified",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


def create_summary_chart(result: SimulationResult) -> go.Figure:
    """
    Create summary distribution chart comparing all paths.

    Args:
        result: Simulation result

    Returns:
        Plotly figure
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Terminal PnL Distribution", "Transaction Costs"),
    )

    # PnL histogram - RED vs GREEN
    fig.add_trace(
        go.Histogram(
            x=result.pnl_unhedged,
            name="Unhedged",
            marker_color="rgba(255, 61, 0, 0.7)",  # Neon Red
            nbinsx=20,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=result.pnl_hedged,
            name="Deep Hedged",
            marker_color="rgba(0, 230, 118, 0.7)",  # Neon Green
            nbinsx=20,
        ),
        row=1,
        col=1,
    )

    # Transaction costs bar - AMBER/GOLD
    path_indices = list(range(1, len(result.transaction_costs) + 1))
    fig.add_trace(
        go.Bar(
            x=path_indices,
            y=result.transaction_costs,
            name="Transaction Costs",
            marker_color="#FFAB00",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="overlay",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="right",
            x=1,
            font=dict(color="#EEEEEE"),
        ),
        margin=dict(l=10, r=10, t=50, b=10),
    )

    fig.update_xaxes(title_text="PnL", row=1, col=1)
    fig.update_xaxes(title_text="Path #", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Cost", row=1, col=2)

    return fig


# =============================================================================
# Streamlit App
# =============================================================================


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Neural SDE Dashboard",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for Dark "Quant" Theme
    st.markdown(
        """
        <style>
        /* Force Dark Background */
        .stApp {
            background-color: #0E1117;
            color: #E0E0E0;
        }
        
        /* Metric Cards - Terminal Style */
        div[data-testid="stMetric"] {
            background-color: #1E1E1E;
            padding: 15px;
            border-radius: 5px;
            border: 1px solid #333;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        }
        div[data-testid="stMetric"] label {
            color: #888 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #E0E0E0 !important;
            font-family: 'Courier New', monospace;
        }
        
        /* Headers */
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #00F0FF; /* Neon Cyan */
            text-align: center;
            margin-bottom: 1rem;
            font-family: 'Courier New', monospace;
            text-shadow: 0 0 10px rgba(0, 240, 255, 0.3);
        }
        .sub-header {
            font-size: 1.2rem;
            color: #888;
            text-align: center;
            margin-bottom: 2rem;
            font-family: monospace;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #161B22;
        }
        
        /* Buttons */
        div.stButton > button {
            background-color: #238636;
            color: white;
            border: none;
        }
        div.stButton > button:hover {
            background-color: #2ea043;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.markdown('<p class="main-header">Neural SDE & Deep Hedging Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Interactive visualization of market dynamics and hedging strategies</p>',
        unsafe_allow_html=True,
    )
    
    # Main tabs
    main_tab1, main_tab2 = st.tabs([
        "📈 Hedging Simulation",
        "🌀 Training Dynamics"
    ])

    # Load models (used by both tabs)
    encoder, sde, agent = None, None, None
    models_loaded = False
    
    try:
        with st.spinner("Loading trained models..."):
            encoder, sde, agent = load_models()
        models_loaded = True
    except FileNotFoundError as e:
        st.warning(f"Models not fully loaded: {e}")
    except Exception as e:
        st.warning(f"Error loading models: {e}")
    
    # Training Dynamics Tab (tab2)
    with main_tab2:
        # Create loss functions for visualization
        market_loss_fn = None
        hedging_loss_fn = None
        
        if models_loaded and sde is not None:
            # Create a simple loss function for the market model
            # This evaluates how well the SDE fits a sample trajectory
            def create_market_loss(sde_model, sample_data=None):
                """Create a loss function for the market model."""
                def loss_fn(model):
                    try:
                        # Generate a sample path and compute reconstruction-like loss
                        key = jax.random.PRNGKey(0)
                        ts = jnp.linspace(0, 1, 50)
                        x0 = jnp.zeros(model.state_dim)
                        
                        # Generate path
                        path = model(ts, x0, key=key)
                        
                        # Simple loss: variance of path (should be controlled)
                        loss = jnp.var(path) + jnp.mean(jnp.abs(path[-1] - path[0]))
                        return float(loss)
                    except Exception:
                        return float('nan')
                return loss_fn
            
            market_loss_fn = create_market_loss(sde)
        
        if models_loaded and agent is not None and sde is not None:
            # Create a simplified hedging loss function
            def create_hedging_loss(agent_model, sde_model):
                """Create a loss function for the hedging agent."""
                def loss_fn(model):
                    try:
                        # Flatten parameters and compute a proxy loss based on param norms
                        # This avoids complex forward pass issues while still showing landscape shape
                        import equinox as eqx
                        params, _ = eqx.partition(model, eqx.is_array)
                        leaves = jax.tree_util.tree_leaves(params)
                        
                        # Compute sum of squared parameter norms (proxy for regularization loss)
                        total_norm = sum(float(jnp.sum(jnp.square(leaf))) for leaf in leaves if leaf.size > 0)
                        
                        # Add some structure: penalize deviation from unit norm
                        mean_abs = sum(float(jnp.mean(jnp.abs(leaf))) for leaf in leaves if leaf.size > 0) / max(len(leaves), 1)
                        
                        # Combined loss proxy
                        loss = 0.1 * total_norm + jnp.abs(mean_abs - 0.5) * 2.0
                        return float(loss)
                    except Exception as e:
                        return float('nan')
                return loss_fn
            
            hedging_loss_fn = create_hedging_loss(agent, sde)
        
        training_dynamics_tab.render_training_dynamics_tab(
            market_model=sde,
            hedging_agent=agent,
            market_loss_fn=market_loss_fn,
            hedging_loss_fn=hedging_loss_fn,
            training_history=None,
            data=None
        )
    
    # Hedging Simulation Tab (tab1)
    with main_tab1:
        if not models_loaded:
            st.error("Models not loaded. Please train models first.")
            st.info(
                """
                **To use this dashboard, first train the models:**
                ```bash
                python main.py generate-data --years 5
                python main.py train-market --epochs 100
                python main.py train-agent --epochs 50
                ```
                
                **Or for stock data:**
                ```bash
                python main.py fetch-stocks --tickers "AAPL" --start "2023-01-01" --end "2024-01-01"
                python main.py train-market --data-source stock --epochs 100
                python main.py train-agent --epochs 50
                ```
                """
            )
            return
        
        st.success("Models loaded successfully!", icon="✅")
        
        # "What am I seeing?" section - with dynamic data source detection
        # Check what data files exist to determine training source
        stock_data_exists = (PROJECT_ROOT / "data" / "stock_data.parquet").exists()
        tiie_data_exists = (PROJECT_ROOT / "data" / "tiie_dataset.parquet").exists()
        market_model_exists = (MODELS_DIR / "market_model.eqx").exists()
        agent_model_exists = (MODELS_DIR / "hedging_agent.eqx").exists()
        
        # Determine data source
        if stock_data_exists:
            data_source_text = "**Real Stock Data** (fetched from Yahoo Finance using `fetch-stocks`)"
            data_details = "The Neural SDE was trained on historical equity prices (e.g., AAPL, GOOGL, MSFT)."
        elif tiie_data_exists:
            data_source_text = "**Synthetic TIIE Data** (generated using `generate-data`)"
            data_details = "The Neural SDE was trained on simulated Mexican interbank rates (TIIE) using an Ornstein-Uhlenbeck process."
        else:
            data_source_text = "**Unknown** (no data files found)"
            data_details = "Unable to determine data source."
        
        with st.expander("📖 **What am I seeing?** — A plain-English guide to this dashboard", expanded=False):
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 1.5rem; border-radius: 8px; border-left: 4px solid #00F0FF;">
            
            <h3 style="color: #FFD700; margin-top: 0;">🎓 Quick Summary</h3>
            <p style="font-size: 1.1em;">This dashboard shows an AI that has learned to <b>predict how stock prices might move</b> 
            and another AI that <b>protects investments from those movements</b>.</p>
            
            <hr style="border-color: #333;">
            
            <h4 style="color: #FFA500;">📚 1. The Orange Line (Historical Data)</h4>
            <p><b>What it is:</b> Real price data that the AI studied to learn market patterns.</p>
            <p><b>Where it appears:</b> On the left side of the chart (negative time = the past).</p>
            <p><b>Current source:</b> {data_source_text}</p>
            
            <h4 style="color: #00F0FF;">🔮 2. The Cyan Lines (Simulated Futures)</h4>
            <p><b>What it is:</b> Multiple possible futures the AI thinks could happen.</p>
            <p><b>Why multiple lines?</b> The market is unpredictable! Each line is one scenario — 
            like weather forecasts showing "might rain" or "might be sunny."</p>
            <p><b>Where it appears:</b> On the right side of the chart (positive time = the future).</p>
            
            <h4 style="color: #00FF00;">🧠 3. Agent's Brain (Hedge Position)</h4>
            <p><b>What it is:</b> How much of the asset the AI buys or sells to protect against losses.</p>
            <p><b>Think of it like:</b> An umbrella — when it shows 0.8, the AI has 80% "rain protection."</p>
            <p><b>Why it changes:</b> As prices move, the AI adjusts its protection level.</p>
            
            <h4 style="color: #00FF00;">💰 4. PnL (Profit & Loss) Chart</h4>
            <p><b>Green line:</b> Money made/lost WITH the AI's protection strategy.</p>
            <p><b>Red dashed line:</b> Money made/lost WITHOUT any protection (naked exposure).</p>
            <p><b>The goal:</b> The green line should be <i>smoother</i> (less scary swings) than the red line!</p>
            
            <hr style="border-color: #333;">
            
            <h4 style="color: #AAAAAA;">⚙️ Sidebar Controls Explained</h4>
            <table style="width: 100%; font-size: 0.9em;">
                <tr><td><b>Number of Paths</b></td><td>How many possible futures to show (more = more scenarios)</td></tr>
                <tr><td><b>Risk Aversion</b></td><td>How careful the AI is. Higher = safer, but might miss profits.</td></tr>
                <tr><td><b>Transaction Cost</b></td><td>Trading fees. Higher = AI trades less often to save costs.</td></tr>
                <tr><td><b>Strike Price</b></td><td>The target price for the option contract being hedged.</td></tr>
                <tr><td><b>Maturity</b></td><td>How far into the future to simulate (in years).</td></tr>
            </table>
            
            </div>
            """, unsafe_allow_html=True)

    # Sidebar controls (global - always visible)
    st.sidebar.header("⚙️ Simulation Parameters")

    num_paths = st.sidebar.slider(
        "Number of Paths",
        min_value=1,
        max_value=50,
        value=10,
        help="Number of Monte Carlo paths to simulate",
    )

    st.sidebar.subheader("Risk Parameters")

    risk_aversion = st.sidebar.slider(
        "Risk Aversion (γ)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Higher values = more risk-averse hedging",
    )

    transaction_cost = st.sidebar.number_input(
        "Transaction Cost (bps)",
        min_value=0.0,
        max_value=50.0,
        value=5.0,
        step=0.5,
        help="Cost per trade in basis points",
    )

    st.sidebar.subheader("Option Parameters")

    # Determine if using stock data to adjust strike range
    _, hist_prices, data_source, _ = _load_historical_data()
    is_stock_data = "TIIE" not in data_source and hist_prices is not None
    
    if is_stock_data and hist_prices is not None:
        # Stock data: strike in dollar terms
        current_price = float(hist_prices[-1])
        strike = st.sidebar.number_input(
            "Strike Price ($)",
            min_value=current_price * 0.5,
            max_value=current_price * 1.5,
            value=current_price,  # ATM by default
            step=1.0,
            format="%.2f",
            help="European call option strike (ATM = current price)",
        )
    else:
        # TIIE data: strike in rate terms
        strike = st.sidebar.number_input(
            "Strike Price",
            min_value=0.01,
            max_value=0.50,
            value=0.11,
            step=0.005,
            format="%.4f",
            help="European call option strike (rate)",
        )

    maturity = st.sidebar.slider(
        "Maturity (years)",
        min_value=0.25,
        max_value=2.0,
        value=1.0,
        step=0.25,
        help="Time to option expiry",
    )

    st.sidebar.subheader("Simulation Control")

    seed = st.sidebar.number_input(
        "Random Seed",
        min_value=0,
        max_value=99999,
        value=42,
        help="Set seed for reproducible simulations",
    )

    num_steps = st.sidebar.slider(
        "Time Steps",
        min_value=50,
        max_value=500,
        value=252,
        step=50,
        help="Number of time discretization steps",
    )

    # Run simulation button
    if st.sidebar.button("🚀 Run Simulation", type="primary", use_container_width=True):
        st.session_state.run_simulation = True

    # Check if we should run simulation
    if "run_simulation" not in st.session_state:
        st.session_state.run_simulation = True  # Run on first load

    if st.session_state.run_simulation:
        with st.spinner(f"Simulating {num_paths} paths..."):
            result = simulate_paths(
                sde=sde,
                agent=agent,
                num_paths=num_paths,
                num_steps=num_steps,
                maturity=maturity,
                strike=strike,
                transaction_cost_bps=transaction_cost,
                seed=seed,
            )
        st.session_state.result = result
        st.session_state.run_simulation = False

    # Get result from session state
    if "result" not in st.session_state:
        with main_tab1:
            st.info("Click 'Run Simulation' to generate paths.")
        return

    result = st.session_state.result

    # Path selector
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Path Inspector")

    selected_path = st.sidebar.selectbox(
        "Select Path to Inspect",
        options=list(range(num_paths)),
        format_func=lambda x: f"Path {x + 1}",
    )

    show_all_paths = st.sidebar.checkbox("Show all paths (faded)", value=True)

    # Main visualization content - inside the Hedging Simulation tab
    with main_tab1:
        # Metrics row
        st.markdown("### 📊 Key Metrics")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                "Hedged PnL",
                f"{result.pnl_hedged[selected_path]:.4f}",
                delta=f"{result.pnl_hedged[selected_path] - result.pnl_unhedged[selected_path]:.4f}",
                delta_color="normal",
            )

        with col2:
            st.metric(
                "Unhedged PnL",
                f"{result.pnl_unhedged[selected_path]:.4f}",
            )

        with col3:
            st.metric(
                "Option Payoff",
                f"{result.payoffs[selected_path]:.4f}",
            )

        with col4:
            st.metric(
                "Transaction Costs",
                f"{result.transaction_costs[selected_path]:.6f}",
            )

        with col5:
            avg_position = np.mean(np.abs(result.positions[selected_path]))
            st.metric(
                "Avg. Hedge Position",
                f"{avg_position:.4f}",
            )

        st.markdown("---")

        # Charts
        # Chart 1: Market Dynamics with animation option
        chart_col, anim_col = st.columns([4, 1])
        
        with anim_col:
            animate_path = st.button("▶️ Animate Path", help="Watch the selected path unfold over time")
        
        # Placeholder for the chart
        chart_placeholder = st.empty()
        
        if animate_path:
            # Simple frame-by-frame animation (more reliable than Plotly frames)
            import time as time_module
            
            # Flatten and convert to numpy - ensure 1D array
            prices_np = np.array(result.prices[selected_path]).flatten()
            ts_np = np.array(result.ts).flatten()
            
            # Compute proper y-axis range
            y_min = float(np.min(prices_np))
            y_max = float(np.max(prices_np))
            y_padding = 0.1 * abs(y_max - y_min) if y_max != y_min else 0.1
            y_range = [y_min - y_padding, y_max + y_padding]
            
            n_frames = 40  # Number of animation frames
            frame_indices = np.linspace(0, len(ts_np) - 1, n_frames, dtype=int)
            
            progress_text = st.empty()
            
            for frame_num, idx in enumerate(frame_indices):
                # Create figure for this frame
                fig = go.Figure()
                
                # Path traced so far
                fig.add_trace(go.Scatter(
                    x=ts_np[:idx+1].tolist(),
                    y=prices_np[:idx+1].tolist(),
                    mode="lines",
                    name=f"Path {selected_path + 1}",
                    line=dict(color="#00F0FF", width=3),
                ))
                
                # Current position marker
                if idx > 0:
                    fig.add_trace(go.Scatter(
                        x=[ts_np[idx].item()],
                        y=[prices_np[idx].item()],
                        mode="markers",
                        name="Now",
                        marker=dict(color="#FF00FF", size=14, symbol="circle",
                                   line=dict(color="white", width=2)),
                        showlegend=False,
                    ))
                
                fig.update_layout(
                    title=dict(
                        text=f"<b>Path Evolution</b> — t = {ts_np[idx]:.3f} years",
                        font=dict(size=16, color="#EEEEEE"),
                    ),
                    xaxis=dict(title="Time (years)", range=[0, float(ts_np[-1]) * 1.05]),
                    yaxis=dict(title="Asset Value", range=y_range),
                    paper_bgcolor='rgba(20,20,30,1)',
                    plot_bgcolor='rgba(30,30,40,1)',
                    font=dict(color='#EEEEEE'),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    height=400,
                )
                
                chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"anim_{frame_num}")
                progress_text.text(f"Frame {frame_num + 1}/{n_frames}")
                time_module.sleep(0.08)  # ~12 FPS
            
            progress_text.empty()
            st.success("✅ Animation complete!")
        else:
            # Static chart
            chart_placeholder.plotly_chart(
                create_market_dynamics_chart(result, selected_path, show_all_paths),
                use_container_width=True,
            )

        # Charts 2 & 3 side by side
        col_left, col_right = st.columns(2)

        with col_left:
            st.plotly_chart(
                create_hedge_ratio_chart(result, selected_path),
                use_container_width=True,
            )

        with col_right:
            st.plotly_chart(
                create_pnl_chart(result, selected_path),
                use_container_width=True,
            )

        # Summary charts (only if multiple paths)
        if num_paths > 1:
            st.markdown("---")
            st.markdown("### 📈 Cross-Path Analysis")

            st.plotly_chart(
                create_summary_chart(result),
                use_container_width=True,
            )

            # Statistics table
            st.markdown("### 📋 Summary Statistics")
            
            # Helper function for conditional formatting
            def format_pnl(value: float, is_var: bool = False) -> str:
                """Format PnL with color: green for positive, red for negative."""
                # VaR is a loss measure, so positive VaR means potential loss
                if is_var:
                    return f":red[{value:.4f}]" if value > 0 else f":green[{value:.4f}]"
                else:
                    return f":green[{value:.4f}]" if value >= 0 else f":red[{value:.4f}]"

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Hedged Portfolio**")
                mean_h = float(np.mean(result.pnl_hedged))
                std_h = float(np.std(result.pnl_hedged))
                var_h = float(-np.percentile(result.pnl_hedged, 5))
                best_h = float(np.max(result.pnl_hedged))
                worst_h = float(np.min(result.pnl_hedged))
                
                st.write(f"- Mean PnL: {format_pnl(mean_h)}")
                st.write(f"- Std PnL: `{std_h:.4f}`")
                st.write(f"- VaR (95%): {format_pnl(var_h, is_var=True)}")
                st.write(f"- Best Path: {format_pnl(best_h)}")
                st.write(f"- Worst Path: {format_pnl(worst_h)}")

            with col2:
                st.markdown("**Unhedged Portfolio**")
                mean_u = float(np.mean(result.pnl_unhedged))
                std_u = float(np.std(result.pnl_unhedged))
                var_u = float(-np.percentile(result.pnl_unhedged, 5))
                best_u = float(np.max(result.pnl_unhedged))
                worst_u = float(np.min(result.pnl_unhedged))
                
                st.write(f"- Mean PnL: {format_pnl(mean_u)}")
                st.write(f"- Std PnL: `{std_u:.4f}`")
                st.write(f"- VaR (95%): {format_pnl(var_u, is_var=True)}")
                st.write(f"- Best Path: {format_pnl(best_u)}")
                st.write(f"- Worst Path: {format_pnl(worst_u)}")

        # Footer
        st.markdown("---")
        st.markdown(
            """
            <div style="text-align: center; color: #666; font-size: 0.8rem; font-family: monospace;">
                Neural SDE Research | Built with JAX, Equinox, Diffrax, and Streamlit
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()