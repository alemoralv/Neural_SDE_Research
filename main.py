#!/usr/bin/env python3
"""
Neural SDE Market Engine - CLI Application
============================================

Unified entry point for training and evaluation workflows.

Commands:
    - train-market: Train the MarketEncoder and NeuralSDE on TIIE data
    - train-agent: Train a Deep Hedging agent against a frozen market model
    - evaluate: Compare hedged vs. unhedged PnL distributions
    - generate-data: Generate synthetic TIIE data for training

Usage:
    python main.py train-market --epochs 100
    python main.py train-agent --epochs 50 --risk-aversion 1.0
    python main.py evaluate --num-paths 10000 --save-plot
    python main.py generate-data --years 5

Author: Neural SDE Research Team
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated, Optional


from src.market.stock_data import (
     download_stock_data,
     prepare_for_neural_sde,
     create_train_test_split,
     add_ragged_mask,
     generate_synthetic_stock_data,
 )
from src.evaluation.backtest import (
     backtest_neural_sde,
     plot_backtest_plotly,
     aggregate_backtest_results,
 )










# Fix Windows console encoding for Rich output
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    # Enable UTF-8 mode on Windows
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, OSError):
        pass

import equinox as eqx
import jax
import jax.numpy as jnp
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

# Configure JAX for CPU (deterministic)
jax.config.update("jax_platform_name", "cpu")

# Initialize Typer app
app = typer.Typer(
    name="nsde",
    help="Neural SDE Market Engine - Train and evaluate Neural SDEs for TIIE market simulation",
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()

# =============================================================================
# Directory Setup
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_directories() -> None:
    """Create necessary directories if they don't exist."""
    for dir_path in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)


def setup_logging(verbose: bool = False) -> None:
    """Configure loguru logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
        level=level,
        colorize=True,
    )
    logger.add(
        RESULTS_DIR / "logs" / "nsde_{time}.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )


# =============================================================================
# Model Serialization Utilities
# =============================================================================


def save_model(model: eqx.Module, path: Path) -> None:
    """
    Save an Equinox model to disk.

    Args:
        model: Equinox module to save
        path: Path to save the model
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path, model)
    logger.info(f"Model saved to {path}")


def load_model(path: Path, template: eqx.Module) -> eqx.Module:
    """
    Load an Equinox model from disk.

    Args:
        path: Path to the saved model
        template: A template model with the same structure (for deserialization)

    Returns:
        Loaded model
    """
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    model = eqx.tree_deserialise_leaves(path, template)
    logger.info(f"Model loaded from {path}")
    return model


# =============================================================================
# Generate Data Command
# =============================================================================


@app.command("generate-data")
def generate_data(
    years: Annotated[int, typer.Option("--years", "-y", help="Number of years to simulate")] = 5,
    seed: Annotated[int, typer.Option("--seed", "-s", help="Random seed")] = 42,
    missing_rate: Annotated[float, typer.Option("--missing-rate", help="Rate of missing data (ragged)")] = 0.15,
    scenario: Annotated[
        str,
        typer.Option(
            "--scenario",
            help="Stress scenario: 'standard' (mean-reverting), 'random_walk' (tests pure Delta hedging), 'regime_shift' (tests Model Risk)",
        ),
    ] = "standard",
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
) -> None:
    """
    Generate synthetic TIIE market data for training.

    Creates ragged time series for TIIE-28 and F-TIIE swap rates.

    Stress Scenarios:

    - standard: Mean-reverting O-U process (default). The predictable dynamics
      can be exploited by statistical arbitrage.

    - random_walk: Near-zero mean reversion. Tests PURE Delta-hedging ability.
      Use this to verify the agent isn't just doing stat-arb.

    - regime_shift: Sudden jump in long-term mean at midpoint.
      Simulates a Central Bank rate shock. Tests MODEL RISK.
    """
    ensure_directories()
    setup_logging(verbose)

    console.print("\n[bold blue]=== Synthetic Data Generation ===[/bold blue]\n")

    from src.market.data_generator import (
        DataGeneratorConfig,
        StressScenario,
        SCENARIO_PARAMS,
        generate_dataset,
        save_dataset,
        compute_dataset_statistics,
    )

    # Validate scenario
    try:
        scenario_enum = StressScenario(scenario)
    except ValueError:
        valid_scenarios = [s.value for s in StressScenario]
        console.print(f"[red]Error: Invalid scenario '{scenario}'[/red]")
        console.print(f"[yellow]Valid scenarios: {', '.join(valid_scenarios)}[/yellow]")
        raise typer.Exit(code=1)

    # Configure generator
    config = DataGeneratorConfig(
        n_years=years,
        missing_rate=missing_rate,
    )

    scenario_info = SCENARIO_PARAMS[scenario_enum]
    logger.info(f"Generating {years} years of synthetic TIIE data...")
    logger.info(f"Scenario: {scenario} - {scenario_info['description']}")
    logger.info(f"Missing rate: {missing_rate:.1%}")

    # Generate dataset with scenario
    df = generate_dataset(config=config, seed=seed, scenario=scenario_enum)

    # Save to parquet
    output_path = DATA_DIR / "synthetic_tiie.parquet"
    save_dataset(df, output_path)

    # Compute and display statistics
    stats = compute_dataset_statistics(df)

    table = Table(title="Dataset Statistics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")

    # Format date range
    date_start, date_end = stats["date_range"]
    date_range_str = f"{date_start.strftime('%Y-%m-%d')} to {date_end.strftime('%Y-%m-%d')}"

    table.add_row("Stress Scenario", scenario.upper())
    table.add_row("Total Observations", f"{stats['n_observations']:,}")
    table.add_row("Unique Dates", f"{stats['n_dates']:,}")
    table.add_row("Date Range", date_range_str)
    table.add_row("TIIE-28 Mean", f"{stats['tiie28']['mean']:.4%}")
    table.add_row("TIIE-28 Std", f"{stats['tiie28']['std']:.4%}")
    table.add_row("F-TIIE Mean", f"{stats['f_tiie']['mean']:.4%}")
    table.add_row("F-TIIE Std", f"{stats['f_tiie']['std']:.4%}")
    table.add_row("Effective Missing Rate", f"{stats['missing_rate']:.2%}")

    console.print(table)
    console.print(f"\n[green]Data saved to {output_path}[/green]\n")


# =============================================================================
# Train Market Command
# =============================================================================


@app.command("train-market")
def train_market(
    epochs: Annotated[int, typer.Option("--epochs", "-e", help="Number of training epochs")] = 100,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Training batch size")] = 32,
    learning_rate: Annotated[float, typer.Option("--lr", help="Learning rate")] = 1e-3,
    state_dim: Annotated[int, typer.Option("--state-dim", help="State dimension for SDE")] = 4,
    hidden_dim: Annotated[int, typer.Option("--hidden-dim", help="Hidden dimension for networks")] = 64,
    seed: Annotated[int, typer.Option("--seed", "-s", help="Random seed")] = 42,
    constrained: Annotated[bool, typer.Option("--constrained/--unconstrained", help="Use polytope constraints")] = True,
    data_source: Annotated[str, typer.Option("--data-source", "-d", help="Data source: 'tiie' or 'stock'")] = "tiie",
    ticker: Annotated[str, typer.Option("--ticker", help="Stock ticker (if data-source=stock)")] = "AAPL",
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
) -> None:
    """
    Train the MarketEncoder and NeuralSDE on market data.

    Supports two data sources:
    - 'tiie': Synthetic TIIE data (Mexican interest rates)
    - 'stock': Real stock data from Yahoo Finance

    Examples:
        # Train on TIIE data (default)
        python main.py train-market --epochs 100 --constrained

        # Train on stock data
        python main.py train-market --epochs 100 --data-source stock --ticker AAPL
    """
    ensure_directories()
    setup_logging(verbose)

    console.print("\n[bold blue]=== Market Model Training ===[/bold blue]\n")

    import pandas as pd

    from src.config import settings
    from src.market.cde import MarketEncoder
    from src.models.sde import NeuralSDE
    from src.risk.constraints import make_tiie_constraints

    # Load data based on source
    if data_source == "stock":
        # Load stock data
        data_path = DATA_DIR / "stock_data.parquet"
        if not data_path.exists():
            console.print("[red]Error: Stock data not found. Run 'fetch-stocks' first.[/red]")
            raise typer.Exit(code=1)

        logger.info(f"Loading stock data from {data_path}...")
        from src.market.stock_data import prepare_for_neural_sde

        df = pd.read_parquet(data_path)
        
        # Prepare data for the specified ticker
        available_tickers = df["Ticker"].unique().tolist()
        if ticker not in available_tickers:
            console.print(f"[red]Error: Ticker '{ticker}' not found. Available: {available_tickers}[/red]")
            raise typer.Exit(code=1)

        # prepare_for_neural_sde now returns a StockDataset object
        # Uses normalized log-prices: y_t = ln(S_t/S_0)
        dataset = prepare_for_neural_sde(
            df,
            ticker=ticker,
            feature_cols=["Close"],
            normalize=False,  # Log-prices are already well-scaled
        )
        ts = dataset.ts
        ys = dataset.xs
        
        # Store normalization parameters for inverse transform in dashboard
        stock_S_0 = float(dataset.S_0[0]) if dataset.S_0.size > 0 else None
        stock_mean = float(dataset.mean[0]) if dataset.mean.size > 0 else None
        stock_std = float(dataset.std[0]) if dataset.std.size > 0 else None
        stock_is_normalized = dataset.is_normalized

        # Expand to state_dim dimensions (replicate if needed for SDE compatibility)
        if ys.ndim == 1:
            ys = ys[:, None]
        if ys.shape[1] < state_dim:
            # Pad with zeros or repeat columns
            ys = jnp.concatenate([ys] * state_dim, axis=1)[:, :state_dim]

        console.print(f"[cyan]Using stock data: {ticker}[/cyan]")
        console.print(f"  S_0 (reference price): ${stock_S_0:.2f}")
        console.print(f"  Log-price range: [{float(dataset.xs.min()):.4f}, {float(dataset.xs.max()):.4f}]")
        # Disable constraints for stock data (not applicable)
        constrained = False

    else:
        # Load TIIE data (default)
        from src.market.data_generator import load_dataset, get_tiie28_series, get_ftiie_panel

        data_path = DATA_DIR / "synthetic_tiie.parquet"
        if not data_path.exists():
            console.print("[red]Error: Data file not found. Run 'generate-data' first.[/red]")
            raise typer.Exit(code=1)

        logger.info(f"Loading data from {data_path}...")
        df = load_dataset(data_path)

        # Extract time series
        tiie28 = get_tiie28_series(df)
        ftiie_panel = get_ftiie_panel(df)

        # Prepare training data
        # Combine TIIE28 with F-TIIE panel into a single array
        # Take first `state_dim` columns/features
        combined_df = pd.concat([tiie28.rename("TIIE28"), ftiie_panel], axis=1)
        combined_df = combined_df.iloc[:, :state_dim]  # Take first state_dim columns

        # Convert to JAX arrays
        ts = jnp.linspace(0, 1, len(combined_df))
        ys = jnp.array(combined_df.values, dtype=jnp.float32)

    # Handle NaNs by filling with zeros (the encoder will handle them)
    ys = jnp.nan_to_num(ys, nan=0.0)

    logger.info(f"Training data shape: ts={ts.shape}, ys={ys.shape}")

    # Initialize models
    key = jax.random.PRNGKey(seed)
    key_encoder, key_sde = jax.random.split(key)

    data_dim = ys.shape[1]

    # Note: For the encoder, we use hidden_dim that matches the SDE state_dim
    # This ensures the latent context can be used as initial condition for the SDE
    encoder_hidden_dim = state_dim  # Must match SDE state_dim for compatibility

    logger.info("Initializing MarketEncoder...")
    encoder = MarketEncoder(
        data_dim=data_dim,
        hidden_dim=encoder_hidden_dim,  # Match SDE state_dim
        key=key_encoder,
    )

    # Create constraints if requested
    constraints = None
    if constrained:
        logger.info("Creating TIIE polytope constraints...")
        constraints = make_tiie_constraints(state_dim=state_dim)

    logger.info("Initializing NeuralSDE...")
    sde = NeuralSDE(
        state_dim=state_dim,
        noise_dim=state_dim,
        hidden_dims=[hidden_dim, hidden_dim],
        constraints=constraints,
        key=key_sde,
    )

    # Display configuration
    table = Table(title="Training Configuration", show_header=True, header_style="bold magenta")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green", justify="right")

    table.add_row("Epochs", str(epochs))
    table.add_row("Batch Size", str(batch_size))
    table.add_row("Learning Rate", f"{learning_rate:.1e}")
    table.add_row("State Dimension", str(state_dim))
    table.add_row("Hidden Dimension", str(hidden_dim))
    table.add_row("Constrained", "Yes" if constrained else "No")
    table.add_row("Training Samples", f"{len(ts):,}")

    console.print(table)
    console.print()

    # Training loop (simplified for CLI - full training uses Trainer class)
    import optax

    logger.info("Starting training...")

    # Initialize optimizer
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate),
    )

    # Get initial state from encoder
    xi_0 = encoder(ts, ys, return_all_states=False)
    logger.info(f"Initial latent state shape: {xi_0.shape}")

    # For demonstration, we'll train the SDE to reconstruct the data
    # In practice, you'd use the full Trainer class
    models = (encoder, sde)
    opt_state = optimizer.init(eqx.filter(models, eqx.is_array))

    from tqdm import tqdm

    losses = []
    for epoch in tqdm(range(epochs), desc="Training"):
        key, step_key = jax.random.split(key)

        # Simple loss: simulate paths and compare to data
        @eqx.filter_jit
        def compute_loss(models, ts, ys, key):
            encoder, sde = models
            # Encode data
            xi_0 = encoder(ts, ys, return_all_states=False)
            # Generate paths
            paths = sde(ts, xi_0, key=key)
            # MSE loss
            return jnp.mean((paths - ys) ** 2)

        @eqx.filter_jit
        def train_step(models, opt_state, ts, ys, key):
            loss, grads = eqx.filter_value_and_grad(
                lambda m: compute_loss(m, ts, ys, key)
            )(models)
            updates, new_opt_state = optimizer.update(
                grads, opt_state, eqx.filter(models, eqx.is_array)
            )
            new_models = eqx.apply_updates(models, updates)
            return new_models, new_opt_state, loss

        models, opt_state, loss = train_step(models, opt_state, ts, ys, step_key)
        losses.append(float(loss))

        if (epoch + 1) % max(1, epochs // 10) == 0:
            logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.6f}")

    encoder, sde = models

    # Save models
    model_path = MODELS_DIR / "market_model.eqx"
    
    # Save both encoder and SDE together
    combined_model = {"encoder": encoder, "sde": sde}
    eqx.tree_serialise_leaves(model_path, combined_model)
    logger.info(f"Models saved to {model_path}")
    
    # Save training history for visualization
    import json
    history_path = MODELS_DIR / "market_training_history.json"
    training_history = {
        "loss_type": "MSE (Reconstruction)",
        "losses": losses,
        "epochs": list(range(1, len(losses) + 1)),
        "final_loss": float(losses[-1]),
        "data_source": data_source,
        "ticker": ticker if data_source == "stock" else "TIIE",
        "hyperparameters": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "state_dim": state_dim,
            "hidden_dim": hidden_dim,
            "constrained": constrained,
        }
    }
    
    # Add stock-specific normalization params for inverse transform
    if data_source == "stock":
        training_history["S_0"] = stock_S_0
        training_history["mean"] = stock_mean
        training_history["std"] = stock_std
        training_history["is_normalized"] = stock_is_normalized
    
    with open(history_path, "w") as f:
        json.dump(training_history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    # Display results
    console.print(f"\n[green]Training complete![/green]")
    console.print(f"  Final loss: {losses[-1]:.6f}")
    console.print(f"  Model saved to: {model_path}")
    console.print(f"  Training history saved to: {history_path}\n")


# =============================================================================
# Train Agent Command
# =============================================================================


@app.command("train-agent")
def train_agent(
    epochs: Annotated[int, typer.Option("--epochs", "-e", help="Number of training epochs")] = 100,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Number of paths per batch")] = 256,
    learning_rate: Annotated[float, typer.Option("--lr", help="Learning rate")] = 1e-3,
    risk_aversion: Annotated[float, typer.Option("--risk-aversion", "-g", help="Risk aversion (γ)")] = 1.0,
    transaction_cost: Annotated[float, typer.Option("--tc", help="Transaction cost in bps")] = 5.0,
    smoothing: Annotated[
        float,
        typer.Option("--smoothing", "-s", help="Smoothing weight λ (higher = smoother hedge ratios)"),
    ] = 0.1,
    strike: Annotated[float | None, typer.Option("--strike", help="Option strike price. Auto-set to S_0 for stock data if not specified.")] = None,
    maturity: Annotated[float, typer.Option("--maturity", help="Time to maturity (years)")] = 1.0,
    hidden_dim: Annotated[int, typer.Option("--hidden-dim", help="Agent hidden dimension")] = 64,
    seed: Annotated[int, typer.Option("--seed", help="Random seed")] = 42,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
) -> None:
    """
    Train a Deep Hedging agent against a frozen market model.

    Loads a pre-trained NeuralSDE and trains a neural hedging agent
    to minimize entropic utility loss with transaction costs.
    """
    ensure_directories()
    setup_logging(verbose)

    console.print("\n[bold blue]=== Deep Hedging Agent Training ===[/bold blue]\n")

    from src.models.sde import NeuralSDE
    from src.market.cde import MarketEncoder
    from src.hedging.deep_hedger import (
        DeepHedgingAgent,
        EuropeanCallPayoff,
        HedgerConfig,
        train_hedger,
    )

    # Load market model
    model_path = MODELS_DIR / "market_model.eqx"
    if not model_path.exists():
        console.print("[red]Error: Market model not found. Run 'train-market' first.[/red]")
        raise typer.Exit(code=1)

    logger.info(f"Loading market model from {model_path}...")

    # Create template models for deserialization
    # These must match the architecture used in train-market
    key = jax.random.PRNGKey(seed)
    key_template, key_agent, key_train = jax.random.split(key, 3)

    # Match the architecture from train-market
    state_dim = 4
    encoder_hidden_dim = state_dim  # Must match (encoder.hidden_dim == sde.state_dim)
    sde_hidden_dims = [hidden_dim, hidden_dim]

    from src.risk.constraints import make_tiie_constraints

    # Create template encoder matching train-market
    template_encoder = MarketEncoder(
        data_dim=state_dim,
        hidden_dim=encoder_hidden_dim,
        key=key_template,
    )

    # Try loading without constraints first (stock data models), then with constraints (TIIE models)
    key_template2 = jax.random.split(key_template)[0]
    
    try:
        # First try without constraints (stock data models)
        template_sde = NeuralSDE(
            state_dim=state_dim,
            noise_dim=state_dim,
            hidden_dims=sde_hidden_dims,
            key=key_template2,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(model_path, template_model)
        sde = loaded_model["sde"]
        logger.info("Loaded SDE (unconstrained/stock) successfully")
    except Exception:
        # Try with constraints (TIIE models trained with --constrained)
        template_constraints = make_tiie_constraints(state_dim=state_dim)
        template_sde = NeuralSDE(
            state_dim=state_dim,
            noise_dim=state_dim,
            hidden_dims=sde_hidden_dims,
            constraints=template_constraints,
            key=key_template2,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(model_path, template_model)
        sde = loaded_model["sde"]
        logger.info("Loaded SDE (constrained/TIIE) successfully")

    logger.info(f"Loaded SDE with state_dim={sde.state_dim}")

    # ==========================================================================
    # DYNAMIC STRIKE & INITIAL STATE LOGIC
    # ==========================================================================
    # Load training history to determine if model was trained on stock or TIIE data
    import json
    training_history_path = MODELS_DIR / "market_training_history.json"
    
    is_stock_model = False
    S_0 = None
    ticker = "TIIE"
    
    if training_history_path.exists():
        try:
            with open(training_history_path) as f:
                history = json.load(f)
            data_source = history.get("data_source", "tiie")
            ticker = history.get("ticker", "TIIE")
            S_0 = history.get("S_0")  # Reference price for stock data
            is_stock_model = data_source == "stock"
        except Exception as e:
            logger.warning(f"Could not load training history: {e}")
    
    # Determine strike price
    if strike is None:
        if is_stock_model and S_0 is not None:
            # AUTO-SET: Use S_0 (initial training price) as ATM strike
            effective_strike = S_0
            console.print(f"[green]✓ Auto-setting strike to S_0 = ${effective_strike:.2f} (ATM for {ticker})[/green]")
        elif is_stock_model and S_0 is None:
            # CRITICAL WARNING: Stock model without S_0 - user MUST provide strike
            console.print("[bold red]⚠ ERROR: Stock model detected but S_0 not found in training history![/bold red]")
            console.print("[yellow]  Please retrain the market model or provide --strike explicitly.[/yellow]")
            console.print("[yellow]  Example: python main.py train-agent --strike 150[/yellow]")
            raise typer.Exit(code=1)
        else:
            # Default to TIIE rate
            effective_strike = 0.11
            console.print(f"[cyan]Using default TIIE strike = {effective_strike}[/cyan]")
    else:
        effective_strike = strike
        console.print(f"[cyan]Using user-specified strike = ${effective_strike:.2f}[/cyan]")
    
    # Determine initial market state
    if is_stock_model:
        # For stock models trained on log-prices: start at y_0 = 0 (representing S_0)
        x0 = jnp.zeros(sde.state_dim)
        console.print(f"[cyan]Stock model detected ({ticker}): Using log-price initial state x0 = 0[/cyan]")
    else:
        # For TIIE models: use rate-based initial state
        x0 = jnp.array([0.1125, 0.11, 0.108, 0.105][:sde.state_dim])
        console.print(f"[cyan]TIIE model detected: Using rate-based initial state[/cyan]")
    
    # Create hedging agent
    logger.info("Initializing DeepHedgingAgent...")
    agent = DeepHedgingAgent(
        market_dim=sde.state_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        use_gru=True,
        key=key_agent,
    )

    # Create payoff function with determined strike
    payoff_fn = EuropeanCallPayoff(strike=effective_strike)
    console.print(f"[cyan]Option: European Call with K = {effective_strike}, T = {maturity} years[/cyan]")

    # Configure training
    config = HedgerConfig(
        hidden_dim=hidden_dim,
        risk_aversion=risk_aversion,
        transaction_cost_bps=transaction_cost,
        smoothing_weight=smoothing,
        learning_rate=learning_rate,
        batch_size=batch_size,
        num_epochs=epochs,
        maturity=maturity,
        log_every=max(1, epochs // 10),
    )

    # Display configuration
    table = Table(title="Agent Training Configuration", show_header=True, header_style="bold magenta")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green", justify="right")

    table.add_row("Epochs", str(epochs))
    table.add_row("Batch Size (paths)", str(batch_size))
    table.add_row("Learning Rate", f"{learning_rate:.1e}")
    table.add_row("Risk Aversion (γ)", f"{risk_aversion:.2f}")
    table.add_row("Transaction Cost", f"{transaction_cost:.1f} bps")
    table.add_row("Smoothing Weight (λ)", f"{smoothing:.2f}")
    table.add_row("Strike", f"{effective_strike:.4f}")
    table.add_row("Maturity", f"{maturity:.2f} years")
    table.add_row("Agent Hidden Dim", str(hidden_dim))

    console.print(table)
    console.print()

    # Train agent
    trained_agent, history = train_hedger(
        agent,
        sde,
        payoff_fn,
        x0,
        config=config,
        key=key_train,
    )

    # Save agent
    agent_path = MODELS_DIR / "hedging_agent.eqx"
    save_model(trained_agent, agent_path)
    
    # Save training history for visualization
    import json
    history_path = MODELS_DIR / "hedging_training_history.json"
    
    # Extract losses from history
    losses = [h.get('loss', 0) for h in history] if history else []
    mean_pnls = [h.get('mean_pnl', 0) for h in history] if history else []
    std_pnls = [h.get('std_pnl', 0) for h in history] if history else []
    
    hedging_history = {
        "loss_type": "Entropic Risk + Smoothing",
        "losses": [float(l) for l in losses],
        "mean_pnls": [float(p) for p in mean_pnls],
        "std_pnls": [float(s) for s in std_pnls],
        "epochs": list(range(1, len(losses) + 1)),
        "final_loss": float(losses[-1]) if losses else 0,
        "final_mean_pnl": float(mean_pnls[-1]) if mean_pnls else 0,
        "hyperparameters": {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "risk_aversion": risk_aversion,
            "transaction_cost_bps": transaction_cost,
            "smoothing_weight": smoothing,
            "strike": effective_strike,  # Use computed strike, not CLI param
            "maturity": maturity,
            "hidden_dim": hidden_dim,
            "is_stock_model": is_stock_model,
            "ticker": ticker,
            "S_0": S_0,
        }
    }
    with open(history_path, "w") as f:
        json.dump(hedging_history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")

    # Display results
    final_metrics = history[-1] if history else {}

    console.print(f"\n[green]Agent training complete![/green]")
    console.print(f"  Final loss: {final_metrics.get('loss', 'N/A'):.4f}")
    console.print(f"  Final mean PnL: {final_metrics.get('mean_pnl', 'N/A'):.4f}")
    console.print(f"  Agent saved to: {agent_path}")
    console.print(f"  Training history saved to: {history_path}\n")


# =============================================================================
# Evaluate Command
# =============================================================================


@app.command("evaluate")
def evaluate(
    num_paths: Annotated[int, typer.Option("--num-paths", "-n", help="Number of simulation paths")] = 10000,
    strike: Annotated[float, typer.Option("--strike", help="Option strike price")] = 0.11,
    maturity: Annotated[float, typer.Option("--maturity", help="Time to maturity (years)")] = 1.0,
    transaction_cost: Annotated[float, typer.Option("--tc", help="Transaction cost in bps")] = 5.0,
    save_plot: Annotated[bool, typer.Option("--save-plot/--no-plot", help="Save PnL histogram")] = False,
    seed: Annotated[int, typer.Option("--seed", "-s", help="Random seed")] = 42,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
) -> None:
    """
    Evaluate hedging performance: Unhedged vs. Deep Hedged PnL.

    Loads trained models, simulates many market paths, and compares
    the PnL distribution with and without hedging.
    """
    ensure_directories()
    setup_logging(verbose)

    console.print("\n[bold blue]=== Hedging Evaluation ===[/bold blue]\n")

    from src.models.sde import NeuralSDE
    from src.market.cde import MarketEncoder
    from src.hedging.deep_hedger import (
        DeepHedgingAgent,
        EuropeanCallPayoff,
        HedgerConfig,
        simulate_hedging_pnl,
        evaluate_hedger,
    )

    # Load models
    market_path = MODELS_DIR / "market_model.eqx"
    agent_path = MODELS_DIR / "hedging_agent.eqx"

    if not market_path.exists():
        console.print("[red]Error: Market model not found. Run 'train-market' first.[/red]")
        raise typer.Exit(code=1)

    if not agent_path.exists():
        console.print("[red]Error: Hedging agent not found. Run 'train-agent' first.[/red]")
        raise typer.Exit(code=1)

    key = jax.random.PRNGKey(seed)
    key_template, key_agent_template, key_sim = jax.random.split(key, 3)

    # Must match architectures from training
    state_dim = 4
    hidden_dim = 64
    encoder_hidden_dim = state_dim
    sde_hidden_dims = [hidden_dim, hidden_dim]

    from src.risk.constraints import make_tiie_constraints

    # Load market model
    logger.info("Loading market model...")
    template_encoder = MarketEncoder(
        data_dim=state_dim,
        hidden_dim=encoder_hidden_dim,
        key=key_template,
    )
    key_template2 = jax.random.split(key_template)[0]
    
    # Try loading without constraints first (stock data models), then with constraints (TIIE models)
    try:
        # First try without constraints (stock data models)
        template_sde = NeuralSDE(
            state_dim=state_dim,
            noise_dim=state_dim,
            hidden_dims=sde_hidden_dims,
            key=key_template2,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(market_path, template_model)
        sde = loaded_model["sde"]
        logger.info("Loaded SDE (unconstrained/stock) successfully")
    except Exception:
        # Try with constraints (TIIE models trained with --constrained)
        template_constraints = make_tiie_constraints(state_dim=state_dim)
        template_sde = NeuralSDE(
            state_dim=state_dim,
            noise_dim=state_dim,
            hidden_dims=sde_hidden_dims,
            constraints=template_constraints,
            key=key_template2,
        )
        template_model = {"encoder": template_encoder, "sde": template_sde}
        loaded_model = eqx.tree_deserialise_leaves(market_path, template_model)
        sde = loaded_model["sde"]
        logger.info("Loaded SDE (constrained/TIIE) successfully")

    # Load hedging agent
    logger.info("Loading hedging agent...")
    template_agent = DeepHedgingAgent(
        market_dim=sde.state_dim,
        hidden_dim=hidden_dim,
        key=key_agent_template,
    )
    agent = eqx.tree_deserialise_leaves(agent_path, template_agent)

    # Setup simulation
    payoff_fn = EuropeanCallPayoff(strike=strike)
    x0 = jnp.array([0.1125, 0.11, 0.108, 0.105][:sde.state_dim])
    ts = jnp.linspace(0, maturity, 252)  # Daily steps for 1 year

    logger.info(f"Simulating {num_paths:,} market paths...")

    # Generate paths
    prices = sde.sample_paths(ts, x0, num_paths, key=key_sim)

    # Compute payoffs
    terminal_prices = prices[:, -1, :]
    payoffs = payoff_fn(terminal_prices)

    # Unhedged PnL: Simply -Payoff (we sold the option, must pay the payoff)
    unhedged_pnl = -payoffs

    # Deep Hedged PnL
    logger.info("Simulating Deep Hedging strategy...")
    hedged_pnl, portfolio_values, positions = simulate_hedging_pnl(
        agent,
        prices,
        payoff_fn,
        transaction_cost_bps=transaction_cost,
        maturity=maturity,
    )

    # Compute risk metrics
    def compute_var(pnl: jnp.ndarray, confidence: float) -> float:
        """Compute Value at Risk."""
        return float(-jnp.percentile(pnl, (1 - confidence) * 100))

    def compute_es(pnl: jnp.ndarray, confidence: float) -> float:
        """Compute Expected Shortfall (CVaR)."""
        var = compute_var(pnl, confidence)
        return float(-jnp.mean(pnl[pnl <= -var]))

    # Unhedged metrics
    unhedged_mean = float(jnp.mean(unhedged_pnl))
    unhedged_std = float(jnp.std(unhedged_pnl))
    unhedged_var95 = compute_var(unhedged_pnl, 0.95)
    unhedged_var99 = compute_var(unhedged_pnl, 0.99)
    unhedged_es95 = compute_es(unhedged_pnl, 0.95)

    # Hedged metrics
    hedged_mean = float(jnp.mean(hedged_pnl))
    hedged_std = float(jnp.std(hedged_pnl))
    hedged_var95 = compute_var(hedged_pnl, 0.95)
    hedged_var99 = compute_var(hedged_pnl, 0.99)
    hedged_es95 = compute_es(hedged_pnl, 0.95)

    # Display results
    table = Table(
        title="Hedging Performance Comparison",
        show_header=True,
        header_style="bold magenta",
        title_style="bold white",
    )
    table.add_column("Metric", style="cyan", justify="left")
    table.add_column("Unhedged", style="red", justify="right")
    table.add_column("Deep Hedged", style="green", justify="right")
    table.add_column("Improvement", style="yellow", justify="right")

    def format_pct_improvement(unhedged: float, hedged: float, lower_is_better: bool = True) -> str:
        """Format percentage improvement."""
        if lower_is_better:
            improvement = (unhedged - hedged) / abs(unhedged) * 100 if unhedged != 0 else 0
        else:
            improvement = (hedged - unhedged) / abs(unhedged) * 100 if unhedged != 0 else 0
        sign = "+" if improvement > 0 else ""
        return f"{sign}{improvement:.1f}%"

    table.add_row(
        "Mean PnL",
        f"{unhedged_mean:.4f}",
        f"{hedged_mean:.4f}",
        format_pct_improvement(unhedged_mean, hedged_mean, lower_is_better=False),
    )
    table.add_row(
        "Std PnL",
        f"{unhedged_std:.4f}",
        f"{hedged_std:.4f}",
        format_pct_improvement(unhedged_std, hedged_std),
    )
    table.add_row("", "", "", "")
    table.add_row(
        "VaR (95%)",
        f"{unhedged_var95:.4f}",
        f"{hedged_var95:.4f}",
        format_pct_improvement(unhedged_var95, hedged_var95),
    )
    table.add_row(
        "VaR (99%)",
        f"{unhedged_var99:.4f}",
        f"{hedged_var99:.4f}",
        format_pct_improvement(unhedged_var99, hedged_var99),
    )
    table.add_row(
        "Expected Shortfall (95%)",
        f"{unhedged_es95:.4f}",
        f"{hedged_es95:.4f}",
        format_pct_improvement(unhedged_es95, hedged_es95),
    )

    console.print(table)

    # Additional statistics
    stats_table = Table(title="Additional Statistics", show_header=True, header_style="bold magenta")
    stats_table.add_column("Statistic", style="cyan")
    stats_table.add_column("Value", style="green", justify="right")

    avg_position = float(jnp.mean(jnp.abs(positions)))
    max_position = float(jnp.max(jnp.abs(positions)))
    avg_payoff = float(jnp.mean(payoffs))

    stats_table.add_row("Simulation Paths", f"{num_paths:,}")
    stats_table.add_row("Time Steps", f"{len(ts):,}")
    stats_table.add_row("Average Payoff", f"{avg_payoff:.4f}")
    stats_table.add_row("Avg Hedge Position", f"{avg_position:.4f}")
    stats_table.add_row("Max Hedge Position", f"{max_position:.4f}")

    console.print(stats_table)

    # Save plot if requested
    if save_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # PnL histogram
            axes[0].hist(unhedged_pnl, bins=50, alpha=0.7, label="Unhedged", color="red", density=True)
            axes[0].hist(hedged_pnl, bins=50, alpha=0.7, label="Deep Hedged", color="green", density=True)
            axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
            axes[0].axvline(unhedged_mean, color="red", linestyle=":", linewidth=2, label=f"Unhedged Mean: {unhedged_mean:.4f}")
            axes[0].axvline(hedged_mean, color="green", linestyle=":", linewidth=2, label=f"Hedged Mean: {hedged_mean:.4f}")
            axes[0].set_xlabel("PnL", fontsize=12)
            axes[0].set_ylabel("Density", fontsize=12)
            axes[0].set_title("PnL Distribution: Unhedged vs. Deep Hedged", fontsize=14)
            axes[0].legend(loc="upper left")
            axes[0].grid(True, alpha=0.3)

            # Sample hedge positions over time
            sample_idx = 0
            axes[1].plot(ts, positions[sample_idx], color="blue", linewidth=1)
            axes[1].fill_between(ts, 0, positions[sample_idx], alpha=0.3, color="blue")
            axes[1].set_xlabel("Time (years)", fontsize=12)
            axes[1].set_ylabel("Hedge Position (δ)", fontsize=12)
            axes[1].set_title("Sample Hedge Position Trajectory", fontsize=14)
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()

            plot_path = RESULTS_DIR / "hedging_evaluation.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()

            console.print(f"\n[green]Plot saved to {plot_path}[/green]")

        except ImportError:
            console.print("[yellow]Warning: matplotlib not available. Skipping plot.[/yellow]")

    console.print("\n[green]Evaluation complete![/green]\n")


# =============================================================================
# Info Command
# =============================================================================


@app.command("info")
def info() -> None:
    """
    Display system and environment information.
    """
    console.print("\n[bold blue]=== Neural SDE System Info ===[/bold blue]\n")

    import platform
    import jax
    import equinox
    import diffrax
    import optax

    table = Table(title="Environment", show_header=True, header_style="bold magenta")
    table.add_column("Component", style="cyan")
    table.add_column("Version / Info", style="green")

    table.add_row("Python", platform.python_version())
    table.add_row("Platform", platform.platform())
    table.add_row("JAX", jax.__version__)
    table.add_row("JAX Backend", str(jax.default_backend()))
    table.add_row("JAX Devices", str(jax.devices()))
    table.add_row("Equinox", equinox.__version__)
    table.add_row("Diffrax", diffrax.__version__)
    table.add_row("Optax", optax.__version__)

    console.print(table)

    # Directory status
    dir_table = Table(title="Directories", show_header=True, header_style="bold magenta")
    dir_table.add_column("Directory", style="cyan")
    dir_table.add_column("Status", style="green")
    dir_table.add_column("Files", style="yellow", justify="right")

    for name, path in [("Data", DATA_DIR), ("Models", MODELS_DIR), ("Results", RESULTS_DIR)]:
        exists = path.exists()
        file_count = len(list(path.glob("*"))) if exists else 0
        status = "[green]OK[/green]" if exists else "[red]Missing[/red]"
        dir_table.add_row(str(path), status, str(file_count))

    console.print(dir_table)
    console.print()


# =============================================================================
# Backtest Command
# =============================================================================


@app.command("backtest")
def backtest_cmd(
    train_end: Annotated[str, typer.Option("--train-end", help="End of training period (YYYY-MM-DD)")] = "2023-12-31",
    test_end: Annotated[str, typer.Option("--test-end", help="End of test period (YYYY-MM-DD)")] = "2024-06-01",
    ticker: Annotated[str, typer.Option("--ticker", help="Stock ticker to backtest")] = "AAPL",
    num_samples: Annotated[int, typer.Option("--num-samples", "-n", help="Number of Monte Carlo paths")] = 1000,
    save_plot: Annotated[bool, typer.Option("--save-plot", help="Save backtest plot")] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable verbose logging")] = False,
) -> None:
    """
    Backtest the trained Neural SDE on held-out stock data.

    This command:
    1. Loads the trained market model
    2. Splits stock data into train/test periods
    3. Generates future predictions from the training endpoint
    4. Compares predictions to actual test data

    Examples:
        # Backtest AAPL from Jan 2024 onwards
        python main.py backtest --train-end 2023-12-31 --test-end 2024-06-01 --ticker AAPL
    """
    ensure_directories()
    setup_logging(verbose)

    console.print("\n[bold blue]=== Neural SDE Backtest ===[/bold blue]\n")

    import pandas as pd
    import matplotlib.pyplot as plt

    from src.market.stock_data import prepare_for_neural_sde
    from src.models.sde import NeuralSDE
    from src.market.cde import MarketEncoder

    # Load stock data
    data_path = DATA_DIR / "stock_data.parquet"
    if not data_path.exists():
        console.print("[red]Error: Stock data not found. Run 'fetch-stocks' first.[/red]")
        raise typer.Exit(code=1)

    df = pd.read_parquet(data_path)

    # Check ticker exists
    available_tickers = df["Ticker"].unique().tolist()
    if ticker not in available_tickers:
        console.print(f"[red]Error: Ticker '{ticker}' not found. Available: {available_tickers}[/red]")
        raise typer.Exit(code=1)

    # Filter to ticker and date range
    ticker_df = df[df["Ticker"] == ticker].copy()
    ticker_df["Date"] = pd.to_datetime(ticker_df["Date"])
    ticker_df = ticker_df.sort_values("Date")

    train_end_dt = pd.to_datetime(train_end)
    test_end_dt = pd.to_datetime(test_end)

    train_df = ticker_df[ticker_df["Date"] <= train_end_dt]
    test_df = ticker_df[(ticker_df["Date"] > train_end_dt) & (ticker_df["Date"] <= test_end_dt)]

    if len(test_df) == 0:
        console.print("[red]Error: No test data in specified range.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Training period: {train_df['Date'].min().date()} to {train_df['Date'].max().date()}[/cyan]")
    console.print(f"[cyan]Test period: {test_df['Date'].min().date()} to {test_df['Date'].max().date()}[/cyan]")
    console.print(f"[cyan]Training samples: {len(train_df)}, Test samples: {len(test_df)}[/cyan]")

    # Prepare data
    # Use log returns for training
    train_prices = train_df["Close"].values
    test_prices = test_df["Close"].values

    # Normalize time
    train_ts = jnp.linspace(0, 1, len(train_prices))
    test_ts = jnp.linspace(1, 1 + len(test_prices) / len(train_prices), len(test_prices))

    # Log returns
    train_log_prices = jnp.log(train_prices)
    train_returns = jnp.diff(train_log_prices)
    train_ys = train_returns[:, None]  # Shape: (T-1, 1)

    test_log_prices = jnp.log(test_prices)
    test_returns = jnp.diff(test_log_prices)
    test_ys = test_returns[:, None]

    # Load model
    model_path = MODELS_DIR / "market_model.eqx"
    if not model_path.exists():
        console.print("[red]Error: Market model not found. Run 'train-market --data-source stock' first.[/red]")
        raise typer.Exit(code=1)

    # Initialize models with same architecture
    key = jax.random.PRNGKey(42)
    key_enc, key_sde = jax.random.split(key)

    state_dim = 4  # Must match training
    data_dim = 1
    sde_hidden_dims = [64, 64]

    encoder = MarketEncoder(data_dim=state_dim, hidden_dim=state_dim, key=key_enc)
    
    # Try loading without constraints first, then with constraints if that fails
    # This handles both stock data (no constraints) and TIIE data (with constraints)
    try:
        # First try without constraints (stock data models)
        sde = NeuralSDE(state_dim=state_dim, noise_dim=state_dim, hidden_dims=sde_hidden_dims, key=key_sde)
        combined_model = {"encoder": encoder, "sde": sde}
        combined_model = eqx.tree_deserialise_leaves(model_path, combined_model)
        encoder = combined_model["encoder"]
        sde = combined_model["sde"]
        logger.info("Loaded market model (unconstrained) successfully")
    except Exception:
        # Try with constraints (TIIE models trained with --constrained)
        try:
            from src.risk.constraints import make_tiie_constraints
            
            constraints = make_tiie_constraints(state_dim=state_dim)
            sde = NeuralSDE(
                state_dim=state_dim, 
                noise_dim=state_dim, 
                hidden_dims=sde_hidden_dims, 
                constraints=constraints,
                key=key_sde
            )
            combined_model = {"encoder": encoder, "sde": sde}
            combined_model = eqx.tree_deserialise_leaves(model_path, combined_model)
            encoder = combined_model["encoder"]
            sde = combined_model["sde"]
            logger.info("Loaded market model (constrained) successfully")
        except Exception as e:
            console.print(f"[red]Error loading model: {e}[/red]")
            console.print("[yellow]Hint: Model architecture mismatch. Try retraining with same settings.[/yellow]")
            raise typer.Exit(code=1)

    # Pad training data to match state_dim
    train_ys_padded = jnp.concatenate([train_ys] * state_dim, axis=1)[:, :state_dim]
    train_ts_adj = jnp.linspace(0, 1, len(train_ys_padded))

    # Encode training data to get initial condition
    xi_0 = encoder(train_ts_adj, train_ys_padded, return_all_states=False)
    logger.info(f"Encoded initial state shape: {xi_0.shape}")

    # Generate future paths
    console.print(f"\n[cyan]Generating {num_samples} Monte Carlo paths...[/cyan]")

    forecast_ts = jnp.linspace(0, len(test_ys) / len(train_ys), len(test_ys))

    key = jax.random.PRNGKey(123)
    keys = jax.random.split(key, num_samples)

    # Generate paths
    def generate_path(k):
        return sde(forecast_ts, xi_0, key=k)

    paths = jax.vmap(generate_path)(keys)  # Shape: (num_samples, T_test, state_dim)

    # Extract first dimension for comparison
    predicted_paths = paths[:, :, 0]  # Shape: (num_samples, T_test)

    # Compute statistics
    predicted_mean = jnp.mean(predicted_paths, axis=0)
    predicted_std = jnp.std(predicted_paths, axis=0)
    actual = test_ys[:, 0]

    # Metrics
    mse = float(jnp.mean((predicted_mean - actual) ** 2))
    mae = float(jnp.mean(jnp.abs(predicted_mean - actual)))

    # Coverage
    lower_90 = jnp.percentile(predicted_paths, 5, axis=0)
    upper_90 = jnp.percentile(predicted_paths, 95, axis=0)
    coverage_90 = float(jnp.mean((actual >= lower_90) & (actual <= upper_90)))

    # Display results
    table = Table(title="Backtest Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")

    table.add_row("MSE", f"{mse:.6f}")
    table.add_row("MAE", f"{mae:.6f}")
    table.add_row("90% Coverage", f"{coverage_90:.1%}")
    table.add_row("Predicted Mean (final)", f"{float(predicted_mean[-1]):.6f}")
    table.add_row("Actual (final)", f"{float(actual[-1]):.6f}")

    console.print(table)

    # Plot
    if save_plot:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        t = jnp.arange(len(actual))

        # Plot 1: Predictions vs Actual
        ax1 = axes[0]
        ax1.plot(t, actual, "k-", label="Actual", linewidth=2)
        ax1.plot(t, predicted_mean, "b--", label="Predicted Mean", linewidth=2)
        ax1.fill_between(t, lower_90, upper_90, alpha=0.3, color="blue", label="90% CI")
        ax1.set_xlabel("Days")
        ax1.set_ylabel("Log Return")
        ax1.set_title(f"Backtest: {ticker} | MSE: {mse:.6f}, MAE: {mae:.6f}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Sample paths
        ax2 = axes[1]
        for i in range(min(50, num_samples)):
            ax2.plot(t, predicted_paths[i], alpha=0.1, color="blue")
        ax2.plot(t, actual, "k-", label="Actual", linewidth=2)
        ax2.set_xlabel("Days")
        ax2.set_ylabel("Log Return")
        ax2.set_title(f"Sample Paths (Coverage 90%: {coverage_90:.1%})")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = RESULTS_DIR / f"backtest_{ticker}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        console.print(f"\n[green]Plot saved to {plot_path}[/green]")

    console.print("\n[green]Backtest complete![/green]\n")


# =============================================================================
# Main Entry Point
# =============================================================================


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-V", help="Show version and exit"),
    ] = None,
) -> None:
    """
    Neural SDE Market Engine - Quantitative Finance with Deep Learning

    A research-grade implementation of Neural Stochastic Differential Equations
    for market simulation and deep hedging.
    """
    if version:
        from src import __version__
        console.print(f"Neural SDE Market Engine v{__version__}")
        raise typer.Exit()




@app.command()
def fetch_stocks(
    tickers: str = typer.Option(
        "AAPL,GOOGL,MSFT",
        help="Comma-separated ticker symbols"
    ),
    start: str = typer.Option(
        "2020-01-01",
        help="Start date YYYY-MM-DD"
    ),
    end: str = typer.Option(
        "2024-12-01",
        help="End date YYYY-MM-DD"
    ),
    missing_rate: float = typer.Option(
        0.0,
        help="Artificial missing data rate for testing Neural CDE"
    ),
    output: str = typer.Option(
        "data/stock_data.parquet",
        help="Output file path"
    ),
):
    """
    Fetch real stock data from Yahoo Finance.
    
    This downloads historical OHLCV data and saves it in parquet format
    compatible with the Neural SDE training pipeline.
    
    Examples:
        # Download tech stocks
        python main.py fetch-stocks --tickers "AAPL,GOOGL,MSFT,AMZN"
        
        # Download with date range
        python main.py fetch-stocks --tickers "SPY" --start "2019-01-01" --end "2024-06-01"
        
        # Add ragged mask for CDE testing
        python main.py fetch-stocks --tickers "AAPL" --missing-rate 0.15
    """
    from src.market.stock_data import download_stock_data, add_ragged_mask, prepare_for_neural_sde
    import jax.random as jr
    
    ticker_list = [t.strip().upper() for t in tickers.split(",")]
    
    console.print(f"[bold cyan]Fetching data for: {ticker_list}[/bold cyan]")
    console.print(f"  Date range: {start} to {end}")
    
    try:
        df = download_stock_data(
            tickers=ticker_list,
            start_date=start,
            end_date=end,
            save_path=Path(output),
        )
        
        console.print(f"\n[green]✓ Downloaded {len(df)} total rows[/green]")
        
        # Show summary per ticker
        for ticker in ticker_list:
            ticker_df = df[df["Ticker"] == ticker]
            if not ticker_df.empty:
                console.print(f"  {ticker}: {len(ticker_df)} rows, "
                            f"${ticker_df['Close'].min():.2f} - ${ticker_df['Close'].max():.2f}")
        
        # If missing rate specified, show what ragged data looks like
        if missing_rate > 0:
            console.print(f"\n[yellow]Applying {missing_rate*100:.0f}% missing data mask...[/yellow]")
            for ticker in ticker_list[:1]:  # Show for first ticker only
                dataset = prepare_for_neural_sde(df, ticker)
                ragged = add_ragged_mask(dataset.xs, missing_rate, jr.PRNGKey(42))
                nan_pct = float(jnp.sum(jnp.isnan(ragged))) / ragged.size * 100
                console.print(f"  {ticker}: {nan_pct:.1f}% NaN after masking")
        
        console.print(f"\n[bold green]Data saved to: {output}[/bold green]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# =============================================================================
# Command: backtest
# =============================================================================

@app.command()
def backtest(
    ticker: str = typer.Option(
        "AAPL",
        help="Ticker to backtest"
    ),
    data_path: str = typer.Option(
        "data/stock_data.parquet",
        help="Path to stock data parquet file"
    ),
    model_path: str = typer.Option(
        "models/market_model.eqx",
        help="Path to trained market model"
    ),
    train_ratio: float = typer.Option(
        0.8,
        help="Fraction of data for training (rest is test)"
    ),
    num_samples: int = typer.Option(
        1000,
        help="Number of Monte Carlo paths"
    ),
    save_plot: bool = typer.Option(
        False,
        help="Save backtest plot to file"
    ),
):
    """
    Backtest a trained Neural SDE on stock data.
    
    This evaluates how well the model predicts future values by:
    1. Using historical data to encode the current market state
    2. Generating Monte Carlo paths for the future
    3. Comparing predictions to actual outcomes
    
    Examples:
        # Basic backtest
        python main.py backtest --ticker AAPL
        
        # With custom train/test split
        python main.py backtest --ticker AAPL --train-ratio 0.7
        
        # Generate more paths for tighter confidence intervals
        python main.py backtest --ticker AAPL --num-samples 5000 --save-plot
    """
    import pandas as pd
    import jax.random as jr
    from src.market.stock_data import prepare_for_neural_sde, create_train_test_split
    from src.evaluation.backtest import backtest_neural_sde, plot_backtest_plotly
    
    console.print(f"[bold cyan]Backtesting {ticker}[/bold cyan]")
    
    # Load data
    console.print(f"  Loading data from {data_path}...")
    try:
        df = pd.read_parquet(data_path)
    except FileNotFoundError:
        console.print(f"[red]Error: Data file not found. Run 'fetch-stocks' first.[/red]")
        raise typer.Exit(1)
    
    # Prepare data
    console.print(f"  Preparing data for {ticker}...")
    try:
        dataset = prepare_for_neural_sde(df, ticker)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    
    split = create_train_test_split(dataset, train_ratio)
    
    console.print(f"  Train: {len(split['train_ts'])} days")
    console.print(f"  Test: {len(split['test_ts'])} days")
    
    # Load model
    console.print(f"  Loading model from {model_path}...")
    try:
        import equinox as eqx
        # Note: You'll need to import your actual model class
        # from src.models import LatentSDE
        # model = eqx.tree_deserialise_leaves(model_path, LatentSDE(...))
        
        # For now, use a dummy model for demonstration
        console.print("[yellow]  Warning: Using demo mode (no model loaded)[/yellow]")
        model = None
    except Exception as e:
        console.print(f"[yellow]  Warning: Could not load model: {e}[/yellow]")
        model = None
    
    # Run backtest
    console.print(f"\n  Running backtest with {num_samples} Monte Carlo paths...")
    
    if model is None:
        # Demo mode: generate synthetic predictions
        console.print("[yellow]  Demo mode: generating synthetic predictions[/yellow]")
        
        class DemoModel:
            def sample_paths(self, ts, x0, num_samples, key):
                T = len(ts)
                D = 1
                paths = []
                keys = jr.split(key, num_samples)
                for k in keys:
                    noise = jr.normal(k, (T, D)) * 0.02
                    path = x0 + jnp.cumsum(noise, axis=0)
                    paths.append(path)
                return jnp.stack(paths)
        
        model = DemoModel()
    
    result = backtest_neural_sde(
        model=model,
        train_ts=split['train_ts'],
        train_xs=split['train_xs'],
        test_ts=split['test_ts'],
        test_xs=split['test_xs'],
        num_samples=num_samples,
        key=jr.PRNGKey(42),
    )
    
    # Display results
    console.print("\n[bold green]═══ Backtest Results ═══[/bold green]")
    console.print(f"  MSE:  {result.mse:.6f}")
    console.print(f"  MAE:  {result.mae:.6f}")
    console.print(f"  RMSE: {result.rmse:.6f}")
    console.print(f"  Coverage 90%: {result.coverage_90:.1%}")
    console.print(f"  Coverage 50%: {result.coverage_50:.1%}")
    console.print(f"  Direction Accuracy: {result.direction_accuracy:.1%}")
    
    if result.sharpe_ratio is not None:
        console.print(f"  Sharpe Ratio: {result.sharpe_ratio:.2f}")
    
    # Save plot
    if save_plot:
        console.print("\n  Generating plot...")
        fig = plot_backtest_plotly(result, title=f"{ticker} Backtest")
        
        plot_path = f"outputs/{ticker}_backtest.html"
        Path("outputs").mkdir(exist_ok=True)
        fig.write_html(plot_path)
        console.print(f"[green]  Plot saved to: {plot_path}[/green]")
    
    console.print("\n[bold green]✓ Backtest complete[/bold green]")


# =============================================================================
# Command: prepare-stock-data
# =============================================================================

@app.command()
def prepare_stock_data(
    ticker: str = typer.Option(..., help="Ticker symbol to prepare"),
    data_path: str = typer.Option(
        "data/stock_data.parquet",
        help="Path to raw stock data"
    ),
    output_path: str = typer.Option(
        "data/prepared",
        help="Output directory for prepared data"
    ),
    log_returns: bool = typer.Option(
        True,
        help="Use log returns (recommended for Neural SDE)"
    ),
    normalize: bool = typer.Option(
        True,
        help="Normalize features"
    ),
    train_ratio: float = typer.Option(
        0.8,
        help="Train/test split ratio"
    ),
):
    """
    Prepare stock data for Neural SDE training.
    
    This converts raw OHLCV data to the format expected by the training pipeline:
    - Computes log returns (or uses raw prices)
    - Normalizes features
    - Saves train/test splits
    
    Examples:
        python main.py prepare-stock-data --ticker AAPL
        python main.py prepare-stock-data --ticker AAPL --log-returns False
    """
    import pandas as pd
    import jax.numpy as jnp
    from src.market.stock_data import prepare_for_neural_sde, create_train_test_split
    
    console.print(f"[bold cyan]Preparing {ticker} data[/bold cyan]")
    
    # Load raw data
    df = pd.read_parquet(data_path)
    
    # Prepare
    dataset = prepare_for_neural_sde(
        df=df,
        ticker=ticker,
        normalize=normalize,
        log_returns=log_returns,
    )
    
    console.print(f"  Observations: {len(dataset.ts)}")
    console.print(f"  Features: {dataset.xs.shape[-1]}")
    console.print(f"  Log returns: {log_returns}")
    console.print(f"  Normalized: {normalize}")
    
    # Split
    split = create_train_test_split(dataset, train_ratio)
    
    # Save
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as numpy arrays
    import numpy as np
    np.savez(
        output_dir / f"{ticker}_prepared.npz",
        train_ts=np.array(split['train_ts']),
        train_xs=np.array(split['train_xs']),
        test_ts=np.array(split['test_ts']),
        test_xs=np.array(split['test_xs']),
        mean=np.array(dataset.mean),
        std=np.array(dataset.std),
    )
    
    console.print(f"\n[green]✓ Saved to {output_dir / f'{ticker}_prepared.npz'}[/green]")
    console.print(f"  Train: {len(split['train_ts'])} samples")
    console.print(f"  Test: {len(split['test_ts'])} samples")






if __name__ == "__main__":
    app()

