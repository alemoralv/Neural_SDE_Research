"""
Synthetic TIIE-28 and F-TIIE Data Generator
=============================================

Generates synthetic "ragged" datasets for Mexican fixed-income market simulation,
specifically for TIIE-28 (Tasa de Interés Interbancaria de Equilibrio) and
F-TIIE (Forward TIIE) swap rates.

Stochastic Model
----------------

**TIIE-28 (Base Rate):**
Follows an Ornstein-Uhlenbeck (OU) mean-reverting process:

    dr(t) = κ(θ - r(t))dt + σ dW(t)

where:
    - r(t): TIIE-28 rate at time t
    - κ (kappa): Mean reversion speed (default: 0.5, half-life ≈ 1.4 years)
    - θ (theta): Long-term mean rate (default: 10.0% based on historical average)
    - σ (sigma): Volatility (default: 1.5% annualized)
    - W(t): Standard Brownian motion

The OU process is discretized using the exact solution:
    r(t+Δt) = θ + (r(t) - θ)e^{-κΔt} + σ√((1-e^{-2κΔt})/(2κ)) ε

where ε ~ N(0,1).

**F-TIIE (Forward TIIE Swaps):**
Derived from TIIE-28 with a basis spread and idiosyncratic noise:

    F_TIIE(t, T) = TIIE28(t) - spread + η(t, T)

where:
    - spread: Basis spread (default: 24 bps = 0.0024)
    - η(t, T): Tenor-specific idiosyncratic noise ~ N(0, σ_η²)
    - σ_η: Idiosyncratic volatility (default: 5 bps = 0.0005)

**Ragged Data Generation:**
To simulate realistic market conditions with missing quotes:
    - Each observation has a 15% probability of being dropped
    - Missing data pattern is random but reproducible via JAX PRNG

Stress Scenarios
----------------

Three market scenarios are supported to test agent robustness:

**"standard" (Default):**
    Standard mean-reverting OU process with κ=0.5, θ=10%.
    The predictable mean reversion can be exploited by statistical arbitrage.

**"random_walk":**
    Near-zero mean reversion (κ=0.01) simulating a random walk / GBM-like behavior.
    Tests PURE Delta hedging ability without mean-reversion edge.
    Use this to verify the agent isn't just doing statistical arbitrage.

**"regime_shift":**
    OU process with a sudden jump in θ (10% → 15%) halfway through the simulation.
    Simulates a Central Bank rate hike shock (e.g., Banxico emergency meeting).
    Tests MODEL RISK and agent's ability to adapt to structural breaks.

Tenors
------
Standard Mexican swap tenors:
    - Short: 1M, 3M, 6M
    - Medium: 1Y, 2Y, 3Y, 5Y
    - Long: 7Y, 10Y, 15Y, 20Y, 30Y

References
----------
- Banco de México (Banxico) policy rate publications
- Mexican Derivatives Exchange (MexDer) swap conventions
- Hull, J.C. "Options, Futures, and Other Derivatives"
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import pandas as pd
from jaxtyping import Array, PRNGKeyArray
from loguru import logger

from src.config import settings


# =============================================================================
# Stress Scenario Definitions
# =============================================================================


class StressScenario(str, Enum):
    """
    Market stress scenarios for testing hedging agent robustness.

    Each scenario tests a different aspect of the agent's behavior:

    - STANDARD: Default mean-reverting market. Tests if the agent can exploit
      predictable dynamics (statistical arbitrage risk).

    - RANDOM_WALK: Near-zero mean reversion (κ ≈ 0). Price movements are
      unpredictable, testing PURE Delta-hedging ability without any
      mean-reversion edge. If the agent fails here, it's not actually hedging.

    - REGIME_SHIFT: Sudden jump in long-term mean θ halfway through simulation.
      Simulates a Central Bank rate hike shock. Tests MODEL RISK and the
      agent's ability to adapt to structural breaks in market dynamics.
    """

    STANDARD = "standard"
    RANDOM_WALK = "random_walk"
    REGIME_SHIFT = "regime_shift"


# Type alias for scenario specification
StressScenarioType = Literal["standard", "random_walk", "regime_shift"]


# Scenario-specific OU parameters
SCENARIO_PARAMS: dict[StressScenario, dict] = {
    StressScenario.STANDARD: {
        "kappa": 0.5,
        "theta": 0.10,
        "sigma": 0.015,
        "description": "Standard mean-reverting O-U process",
    },
    StressScenario.RANDOM_WALK: {
        "kappa": 0.01,  # Near-zero mean reversion → random walk
        "theta": 0.10,
        "sigma": 0.02,  # Slightly higher vol for more realistic random walk
        "description": "Random walk (tests pure Delta hedging)",
    },
    StressScenario.REGIME_SHIFT: {
        "kappa": 0.5,
        "theta": 0.10,  # Initial theta (jumps to 0.15 at midpoint)
        "theta_post_shift": 0.15,  # Theta after regime shift
        "sigma": 0.015,
        "description": "Regime shift at midpoint (tests Model Risk)",
    },
}


# =============================================================================
# Constants
# =============================================================================

# Standard Mexican swap tenors
TENORS: list[str] = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]

# Tenor to years mapping
TENOR_TO_YEARS: dict[str, float] = {
    "1M": 1 / 12,
    "3M": 3 / 12,
    "6M": 6 / 12,
    "1Y": 1.0,
    "2Y": 2.0,
    "3Y": 3.0,
    "5Y": 5.0,
    "7Y": 7.0,
    "10Y": 10.0,
    "15Y": 15.0,
    "20Y": 20.0,
    "30Y": 30.0,
}


class OUParameters(NamedTuple):
    """
    Parameters for the Ornstein-Uhlenbeck process.

    Attributes:
        kappa: Mean reversion speed (higher = faster reversion)
        theta: Long-term mean level
        sigma: Volatility (annualized standard deviation)
    """

    kappa: float
    theta: float
    sigma: float


class DataGeneratorConfig(NamedTuple):
    """
    Configuration for synthetic data generation.

    Attributes:
        initial_rate: Starting TIIE-28 rate (decimal, e.g., 0.1125 for 11.25%)
        ou_params: Ornstein-Uhlenbeck parameters for TIIE-28
        f_tiie_spread: Spread between TIIE28 and F-TIIE (default: 24 bps)
        idio_vol: Idiosyncratic volatility for F-TIIE tenors
        missing_rate: Probability of missing observation (ragged data)
        n_years: Number of years to simulate
        business_days_per_year: Trading days per year (Mexican market)
    """

    initial_rate: float = 0.1125  # 11.25%
    ou_params: OUParameters = OUParameters(kappa=0.5, theta=0.10, sigma=0.015)
    f_tiie_spread: float = 0.0024  # 24 basis points
    idio_vol: float = 0.0005  # 5 basis points
    missing_rate: float = 0.15  # 15% missing observations
    n_years: int = 5
    business_days_per_year: int = 252


# =============================================================================
# Ornstein-Uhlenbeck Simulation
# =============================================================================


def simulate_ou_process(
    key: PRNGKeyArray,
    initial_value: float,
    params: OUParameters,
    n_steps: int,
    dt: float,
) -> Array:
    """
    Simulate an Ornstein-Uhlenbeck process using exact discretization.

    The exact solution for the OU process is:
        X(t+dt) = θ + (X(t) - θ)e^{-κdt} + σ√((1-e^{-2κdt})/(2κ)) Z

    where Z ~ N(0,1).

    Args:
        key: JAX PRNG key for reproducibility
        initial_value: Starting value of the process
        params: OU parameters (kappa, theta, sigma)
        n_steps: Number of time steps to simulate
        dt: Time step size (in years)

    Returns:
        Array of simulated values at each time step
    """
    kappa, theta, sigma = params.kappa, params.theta, params.sigma

    # Precompute constants for exact discretization
    exp_minus_kappa_dt = jnp.exp(-kappa * dt)

    # Handle near-zero kappa (random walk case) to avoid division by zero
    # For κ → 0: variance → σ²dt
    variance_factor = jnp.where(
        kappa > 1e-6,
        sigma * jnp.sqrt((1 - jnp.exp(-2 * kappa * dt)) / (2 * kappa)),
        sigma * jnp.sqrt(dt),
    )

    # Generate all noise at once for efficiency
    noise = jax.random.normal(key, (n_steps,))

    def step_fn(x: Array, z: Array) -> tuple[Array, Array]:
        """Single OU step using exact discretization."""
        x_next = theta + (x - theta) * exp_minus_kappa_dt + variance_factor * z
        # Ensure rate stays positive (floor at 0.1%)
        x_next = jnp.maximum(x_next, 0.001)
        return x_next, x_next

    # Run simulation using scan for efficiency
    _, path = jax.lax.scan(step_fn, jnp.array(initial_value), noise)

    # Prepend initial value
    return jnp.concatenate([jnp.array([initial_value]), path])


def simulate_ou_with_regime_shift(
    key: PRNGKeyArray,
    initial_value: float,
    kappa: float,
    theta_pre: float,
    theta_post: float,
    sigma: float,
    n_steps: int,
    dt: float,
    shift_fraction: float = 0.5,
) -> Array:
    """
    Simulate an OU process with a regime shift in the long-term mean.

    At the shift point (default: midpoint), θ jumps from theta_pre to theta_post.
    This simulates a sudden Central Bank rate hike or policy shock.

    Args:
        key: JAX PRNG key
        initial_value: Starting value
        kappa: Mean reversion speed
        theta_pre: Long-term mean before shift
        theta_post: Long-term mean after shift
        sigma: Volatility
        n_steps: Number of time steps
        dt: Time step size
        shift_fraction: Fraction of simulation where shift occurs (default: 0.5)

    Returns:
        Array of simulated values with regime shift
    """
    shift_step = int(n_steps * shift_fraction)

    # Precompute constants
    exp_minus_kappa_dt = jnp.exp(-kappa * dt)
    variance_factor = sigma * jnp.sqrt((1 - jnp.exp(-2 * kappa * dt)) / (2 * kappa))

    # Generate all noise
    noise = jax.random.normal(key, (n_steps,))

    # Create theta array that changes at shift point
    theta_array = jnp.where(
        jnp.arange(n_steps) < shift_step,
        theta_pre,
        theta_post,
    )

    def step_fn(x: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        """Single OU step with time-varying theta."""
        z, theta = inputs
        x_next = theta + (x - theta) * exp_minus_kappa_dt + variance_factor * z
        x_next = jnp.maximum(x_next, 0.001)
        return x_next, x_next

    # Run simulation
    _, path = jax.lax.scan(step_fn, jnp.array(initial_value), (noise, theta_array))

    return jnp.concatenate([jnp.array([initial_value]), path])


def simulate_scenario(
    key: PRNGKeyArray,
    initial_value: float,
    scenario: StressScenario | StressScenarioType,
    n_steps: int,
    dt: float,
    custom_params: OUParameters | None = None,
) -> Array:
    """
    Simulate a rate path according to the specified stress scenario.

    This is the main entry point for scenario-based simulation. It dispatches
    to the appropriate simulation function based on the scenario type.

    Args:
        key: JAX PRNG key
        initial_value: Starting rate value
        scenario: Stress scenario to simulate
        n_steps: Number of time steps
        dt: Time step size
        custom_params: Optional custom OU parameters (overrides scenario defaults)

    Returns:
        Array of simulated rate values

    Example:
        >>> key = jax.random.PRNGKey(42)
        >>> path = simulate_scenario(key, 0.11, "regime_shift", 252, 1/252)
        >>> # Path will have a jump in mean at the midpoint
    """
    # Convert string to enum if needed
    if isinstance(scenario, str):
        scenario = StressScenario(scenario)

    scenario_config = SCENARIO_PARAMS[scenario]

    if scenario == StressScenario.STANDARD:
        if custom_params is not None:
            params = custom_params
        else:
            params = OUParameters(
                kappa=scenario_config["kappa"],
                theta=scenario_config["theta"],
                sigma=scenario_config["sigma"],
            )
        return simulate_ou_process(key, initial_value, params, n_steps, dt)

    elif scenario == StressScenario.RANDOM_WALK:
        # Use very low mean reversion for random walk behavior
        params = OUParameters(
            kappa=scenario_config["kappa"],  # 0.01
            theta=scenario_config["theta"],
            sigma=scenario_config["sigma"],
        )
        return simulate_ou_process(key, initial_value, params, n_steps, dt)

    elif scenario == StressScenario.REGIME_SHIFT:
        return simulate_ou_with_regime_shift(
            key=key,
            initial_value=initial_value,
            kappa=scenario_config["kappa"],
            theta_pre=scenario_config["theta"],
            theta_post=scenario_config["theta_post_shift"],
            sigma=scenario_config["sigma"],
            n_steps=n_steps,
            dt=dt,
            shift_fraction=0.5,
        )

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def generate_f_tiie_curve(
    key: PRNGKeyArray,
    tiie28_rate: float,
    spread: float,
    idio_vol: float,
    tenors: list[str],
) -> dict[str, float]:
    """
    Generate F-TIIE swap rates for all tenors from a single TIIE-28 observation.

    The F-TIIE rate for tenor T is:
        F_TIIE(T) = TIIE28 - spread + tenor_adjustment(T) + noise(T)

    where tenor_adjustment adds a small term structure slope.

    Args:
        key: JAX PRNG key
        tiie28_rate: Current TIIE-28 rate
        spread: Basis spread (TIIE28 - F_TIIE)
        idio_vol: Idiosyncratic noise volatility
        tenors: List of tenor strings

    Returns:
        Dictionary mapping tenor to F-TIIE rate
    """
    n_tenors = len(tenors)
    keys = jax.random.split(key, n_tenors)

    rates = {}
    for i, tenor in enumerate(tenors):
        # Tenor-specific adjustment (slight upward slope for longer tenors)
        years = TENOR_TO_YEARS[tenor]
        tenor_adjustment = 0.0002 * jnp.log1p(years)  # ~2bp per doubling of tenor

        # Idiosyncratic noise
        noise = jax.random.normal(keys[i], ()) * idio_vol

        # F-TIIE rate
        f_rate = tiie28_rate - spread + float(tenor_adjustment) + float(noise)

        # Ensure rate is positive
        rates[tenor] = max(f_rate, 0.001)

    return rates


# =============================================================================
# Ragged Data Generation
# =============================================================================


def apply_ragged_mask(
    key: PRNGKeyArray,
    data: pd.DataFrame,
    missing_rate: float,
) -> pd.DataFrame:
    """
    Apply ragged (missing data) pattern to the dataset.

    Randomly drops observations with specified probability to simulate
    real market conditions where not all instruments quote every day.

    Args:
        key: JAX PRNG key
        data: Complete dataset
        missing_rate: Probability of dropping each observation

    Returns:
        DataFrame with missing observations removed
    """
    import numpy as np

    n_rows = len(data)

    # Generate uniform random numbers
    uniform = jax.random.uniform(key, (n_rows,))

    # Keep rows where uniform > missing_rate
    mask = uniform > missing_rate

    # Convert to numpy boolean array for pandas indexing
    mask_np = np.array(mask, dtype=bool)

    n_dropped = int((~mask_np).sum())
    logger.info(
        f"Applying ragged mask: dropping {n_dropped} of {n_rows} observations ({missing_rate:.1%})"
    )

    return data.loc[mask_np].reset_index(drop=True)


# =============================================================================
# Main Dataset Generation
# =============================================================================


def generate_dataset(
    config: DataGeneratorConfig | None = None,
    seed: int | None = None,
    start_date: datetime | None = None,
    scenario: StressScenario | StressScenarioType = StressScenario.STANDARD,
) -> pd.DataFrame:
    """
    Generate a complete synthetic TIIE-28 and F-TIIE dataset.

    Creates a ragged time series dataset with:
    - TIIE-28 base rate following a stochastic process (scenario-dependent)
    - F-TIIE swap rates for multiple tenors
    - Random missing observations (15% by default)

    Stress Scenarios:
        - "standard": Mean-reverting OU (κ=0.5, θ=10%). Predictable.
        - "random_walk": Near-zero mean reversion (κ=0.01). Tests pure Delta hedging.
        - "regime_shift": θ jumps from 10% to 15% at midpoint. Tests Model Risk.

    Args:
        config: Data generation configuration (uses defaults if None)
        seed: Random seed for reproducibility (uses settings.seed if None)
        start_date: Starting date for simulation (defaults to n_years ago)
        scenario: Stress scenario to simulate (default: "standard")

    Returns:
        DataFrame with columns:
            - timestamp: Date of observation
            - tenor: Tenor string (e.g., '1M', '1Y', 'SPOT' for TIIE28)
            - rate_type: 'TIIE28' or 'F_TIIE'
            - value: Rate value (decimal)

    Example:
        >>> # Standard mean-reverting market
        >>> df = generate_dataset(scenario="standard")

        >>> # Random walk (no mean reversion) - tests pure hedging
        >>> df = generate_dataset(scenario="random_walk")

        >>> # Regime shift (Central Bank shock) - tests model risk
        >>> df = generate_dataset(scenario="regime_shift")
    """
    if config is None:
        config = DataGeneratorConfig()

    if seed is None:
        seed = settings.seed

    if start_date is None:
        # Use date only (no time component) for cleaner timestamps
        start_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = start_date - timedelta(days=config.n_years * 365)

    # Convert string to enum if needed
    if isinstance(scenario, str):
        scenario = StressScenario(scenario)

    scenario_config = SCENARIO_PARAMS[scenario]

    logger.info(
        f"Generating synthetic TIIE dataset: {config.n_years} years from {start_date.date()}"
    )
    logger.info(f"Stress Scenario: {scenario.value} - {scenario_config['description']}")

    if scenario == StressScenario.REGIME_SHIFT:
        logger.info(
            f"  θ will jump from {scenario_config['theta']:.2%} to "
            f"{scenario_config['theta_post_shift']:.2%} at midpoint"
        )
    else:
        logger.info(
            f"  OU parameters: κ={scenario_config['kappa']}, "
            f"θ={scenario_config['theta']:.2%}, σ={scenario_config['sigma']:.2%}"
        )

    # Setup PRNG
    key = jax.random.PRNGKey(seed)
    key_ou, key_ftiie, key_ragged = jax.random.split(key, 3)

    # Calculate simulation parameters
    n_days = config.n_years * config.business_days_per_year
    dt = 1.0 / config.business_days_per_year

    # Generate TIIE-28 path using scenario-based simulation
    logger.info(f"Simulating TIIE-28 path: {n_days} business days ({scenario.value} scenario)")
    tiie28_path = simulate_scenario(
        key=key_ou,
        initial_value=config.initial_rate,
        scenario=scenario,
        n_steps=n_days,
        dt=dt,
        custom_params=config.ou_params if scenario == StressScenario.STANDARD else None,
    )

    # Convert to numpy for pandas
    tiie28_path_np = jnp.asarray(tiie28_path)

    # Generate business dates (skip weekends)
    dates = []
    current_date = start_date
    for _ in range(n_days + 1):
        while current_date.weekday() >= 5:  # Skip weekends
            current_date += timedelta(days=1)
        dates.append(current_date)
        current_date += timedelta(days=1)

    # Build dataset rows
    rows = []

    # Split key for F-TIIE generation
    ftiie_keys = jax.random.split(key_ftiie, n_days + 1)

    for i, (date, tiie28_rate) in enumerate(zip(dates, tiie28_path_np)):
        # Add TIIE-28 observation
        rows.append(
            {
                "timestamp": date,
                "tenor": "SPOT",
                "rate_type": "TIIE28",
                "value": float(tiie28_rate),
            }
        )

        # Generate F-TIIE curve for this date
        f_tiie_rates = generate_f_tiie_curve(
            key=ftiie_keys[i],
            tiie28_rate=float(tiie28_rate),
            spread=config.f_tiie_spread,
            idio_vol=config.idio_vol,
            tenors=TENORS,
        )

        for tenor, rate in f_tiie_rates.items():
            rows.append(
                {
                    "timestamp": date,
                    "tenor": tenor,
                    "rate_type": "F_TIIE",
                    "value": rate,
                }
            )

    # Create DataFrame
    df = pd.DataFrame(rows)

    # Apply ragged mask (missing data)
    df = apply_ragged_mask(key_ragged, df, config.missing_rate)

    # Sort by timestamp and tenor
    df = df.sort_values(["timestamp", "rate_type", "tenor"]).reset_index(drop=True)

    logger.info(
        f"Generated dataset: {len(df)} observations, {df['timestamp'].nunique()} unique dates"
    )

    return df


def save_dataset(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """
    Save dataset to parquet format.

    Args:
        df: DataFrame to save
        output_path: Output file path (defaults to data/synthetic_tiie.parquet)

    Returns:
        Path to saved file
    """
    if output_path is None:
        output_path = settings.data_dir / "synthetic_tiie.parquet"
    else:
        output_path = Path(output_path)

    # Ensure directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to parquet
    df.to_parquet(output_path, index=False, engine="pyarrow")

    logger.info(f"Saved dataset to {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")

    return output_path


# =============================================================================
# Convenience Functions
# =============================================================================


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """
    Load a previously generated dataset.

    Args:
        path: Path to parquet file (defaults to data/synthetic_tiie.parquet)

    Returns:
        DataFrame with TIIE data
    """
    resolved_path = settings.data_dir / "synthetic_tiie.parquet" if path is None else Path(path)

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {resolved_path}. Run generate_dataset() first."
        )

    df = pd.read_parquet(resolved_path)
    logger.info(f"Loaded dataset: {len(df)} observations from {resolved_path}")

    return df


def get_tiie28_series(df: pd.DataFrame) -> pd.Series:
    """
    Extract TIIE-28 time series from dataset.

    Args:
        df: Full dataset

    Returns:
        Series indexed by timestamp with TIIE-28 values
    """
    tiie28 = df[df["rate_type"] == "TIIE28"].copy()
    tiie28 = tiie28.set_index("timestamp")["value"]
    tiie28.name = "TIIE28"
    return tiie28


def get_ftiie_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract F-TIIE panel data (wide format) from dataset.

    Args:
        df: Full dataset

    Returns:
        DataFrame with timestamp index and tenor columns
    """
    ftiie = df[df["rate_type"] == "F_TIIE"].copy()
    panel = ftiie.pivot(index="timestamp", columns="tenor", values="value")

    # Reorder columns by tenor maturity
    ordered_cols = [t for t in TENORS if t in panel.columns]
    panel = panel[ordered_cols]

    return panel


def compute_dataset_statistics(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for the dataset.

    Args:
        df: Dataset DataFrame

    Returns:
        Dictionary with statistics
    """
    tiie28 = df[df["rate_type"] == "TIIE28"]["value"]
    ftiie = df[df["rate_type"] == "F_TIIE"]["value"]

    stats = {
        "n_observations": len(df),
        "n_dates": df["timestamp"].nunique(),
        "date_range": (df["timestamp"].min(), df["timestamp"].max()),
        "tiie28": {
            "count": len(tiie28),
            "mean": float(tiie28.mean()),
            "std": float(tiie28.std()),
            "min": float(tiie28.min()),
            "max": float(tiie28.max()),
        },
        "f_tiie": {
            "count": len(ftiie),
            "mean": float(ftiie.mean()),
            "std": float(ftiie.std()),
            "min": float(ftiie.min()),
            "max": float(ftiie.max()),
        },
        "missing_rate": 1 - len(df) / (df["timestamp"].nunique() * (1 + len(TENORS))),
        "tenors": list(df[df["rate_type"] == "F_TIIE"]["tenor"].unique()),
    }

    return stats


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """Generate and save synthetic TIIE dataset."""
    logger.info("=" * 60)
    logger.info("Synthetic TIIE Data Generator")
    logger.info("=" * 60)

    # Generate dataset with default configuration
    df = generate_dataset()

    # Save to parquet
    output_path = save_dataset(df)

    # Print statistics
    stats = compute_dataset_statistics(df)
    logger.info("\nDataset Statistics:")
    logger.info(f"  Total observations: {stats['n_observations']:,}")
    logger.info(f"  Unique dates: {stats['n_dates']:,}")
    logger.info(f"  Date range: {stats['date_range'][0].date()} to {stats['date_range'][1].date()}")
    logger.info(f"  TIIE-28 mean: {stats['tiie28']['mean']:.4%}")
    logger.info(f"  TIIE-28 std: {stats['tiie28']['std']:.4%}")
    logger.info(f"  F-TIIE mean: {stats['f_tiie']['mean']:.4%}")
    logger.info(f"  Effective missing rate: {stats['missing_rate']:.2%}")
    logger.info(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()


__all__ = [
    # Stress Scenarios
    "StressScenario",
    "StressScenarioType",
    "SCENARIO_PARAMS",
    # Configuration
    "OUParameters",
    "DataGeneratorConfig",
    "TENORS",
    "TENOR_TO_YEARS",
    # Core functions
    "simulate_ou_process",
    "simulate_ou_with_regime_shift",
    "simulate_scenario",
    "generate_f_tiie_curve",
    "generate_dataset",
    "save_dataset",
    "load_dataset",
    # Utilities
    "get_tiie28_series",
    "get_ftiie_panel",
    "compute_dataset_statistics",
    "apply_ragged_mask",
]
