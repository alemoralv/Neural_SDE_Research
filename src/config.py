"""
Configuration Module for Neural SDE Research
=============================================

System-wide constants and configuration using Pydantic for validation.
Follows functional, mathematical architecture principles.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
from loguru import logger
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# =============================================================================
# Enumerations
# =============================================================================


class InterpolationMethod(str, Enum):
    """Interpolation methods for path construction."""

    LINEAR = "linear"
    CUBIC = "cubic"
    RECTILINEAR = "rectilinear"


class SDESolver(str, Enum):
    """Available SDE solvers from Diffrax."""

    EULER_MARUYAMA = "euler_maruyama"
    MILSTEIN = "milstein"
    SRA1 = "sra1"  # Strong order 1.5
    REVERSIBLE_HEUN = "reversible_heun"


class NoiseType(str, Enum):
    """Types of noise processes."""

    BROWNIAN = "brownian"
    FRACTIONAL_BROWNIAN = "fractional_brownian"
    LEVY = "levy"


# =============================================================================
# Market Configuration
# =============================================================================


class MarketConfig(BaseModel):
    """Configuration for market data and CDE processing."""

    # TIIE (Tasa de Interés Interbancaria de Equilibrio) configuration
    tiie_basis: int = Field(
        default=28, ge=1, le=91, description="TIIE tenor basis in days (standard: 28-day)"
    )
    tiie_rate_floor: float = Field(
        default=0.0, ge=0.0, description="Minimum TIIE rate (enforces non-negativity)"
    )
    tiie_rate_ceiling: float = Field(
        default=0.50, le=1.0, description="Maximum TIIE rate (50% cap for numerical stability)"
    )

    # Volatility surface dimensions
    vol_surface_strikes: int = Field(
        default=21, ge=5, le=100, description="Number of strike points on volatility surface"
    )
    vol_surface_tenors: int = Field(
        default=12, ge=3, le=60, description="Number of tenor points on volatility surface"
    )

    @property
    def vol_surface_dim(self) -> tuple[int, int]:
        """Total volatility surface dimensions (strikes × tenors)."""
        return (self.vol_surface_strikes, self.vol_surface_tenors)

    # Path signature configuration
    signature_depth: int = Field(
        default=3, ge=1, le=6, description="Depth of path signature truncation"
    )

    # Time discretization
    dt_default: float = Field(
        default=1 / 252, gt=0, description="Default time step (1 trading day = 1/252 year)"
    )

    # Interpolation
    interpolation: InterpolationMethod = Field(
        default=InterpolationMethod.LINEAR, description="Default interpolation method for paths"
    )


# =============================================================================
# Model Configuration
# =============================================================================


class ModelConfig(BaseModel):
    """Configuration for Neural SDE models."""

    # Network architecture
    hidden_dims: list[int] = Field(
        default=[64, 64, 32],
        min_length=1,
        description="Hidden layer dimensions for neural networks",
    )

    # SDE configuration
    state_dim: int = Field(default=4, ge=1, description="Dimension of the SDE state space")
    brownian_dim: int = Field(default=4, ge=1, description="Dimension of the Brownian motion")

    # Solver settings
    solver: SDESolver = Field(default=SDESolver.EULER_MARUYAMA, description="Default SDE solver")
    dt_solver: float = Field(default=0.01, gt=0, description="Integration step size for SDE solver")

    # CDE (Controlled Differential Equation) settings
    cde_hidden_dim: int = Field(
        default=32, ge=8, description="Hidden dimension for CDE vector fields"
    )

    # Noise configuration
    noise_type: NoiseType = Field(default=NoiseType.BROWNIAN, description="Type of noise process")

    # Regularization
    dropout_rate: float = Field(
        default=0.0, ge=0.0, le=0.5, description="Dropout rate for training"
    )

    @field_validator("hidden_dims")
    @classmethod
    def validate_hidden_dims(cls, v: list[int]) -> list[int]:
        """Ensure all hidden dimensions are positive."""
        if any(d <= 0 for d in v):
            raise ValueError("All hidden dimensions must be positive")
        return v


# =============================================================================
# Training Configuration
# =============================================================================


class TrainingConfig(BaseModel):
    """Configuration for training Neural SDEs."""

    # Optimization
    learning_rate: float = Field(default=1e-3, gt=0, description="Initial learning rate")
    weight_decay: float = Field(default=1e-4, ge=0, description="L2 regularization strength")
    max_grad_norm: float = Field(
        default=1.0, gt=0, description="Maximum gradient norm for clipping"
    )

    # Batch settings
    batch_size: int = Field(default=32, ge=1, description="Training batch size")
    num_epochs: int = Field(default=100, ge=1, description="Number of training epochs")

    # Monte Carlo settings
    num_mc_samples: int = Field(
        default=1000, ge=100, description="Number of Monte Carlo samples for expectations"
    )

    # Checkpointing
    checkpoint_every: int = Field(default=10, ge=1, description="Save checkpoint every N epochs")

    # Early stopping
    patience: int = Field(default=20, ge=1, description="Early stopping patience (epochs)")
    min_delta: float = Field(
        default=1e-6, ge=0, description="Minimum improvement for early stopping"
    )


# =============================================================================
# Risk Configuration
# =============================================================================


class RiskConfig(BaseModel):
    """Configuration for risk metrics and arbitrage constraints."""

    # Arbitrage-free constraints
    martingale_tolerance: float = Field(
        default=1e-6, gt=0, description="Tolerance for martingale condition violations"
    )
    positivity_epsilon: float = Field(
        default=1e-8, gt=0, description="Small constant for enforcing positivity"
    )

    # Risk measures
    var_confidence: float = Field(
        default=0.99, gt=0.5, lt=1.0, description="Confidence level for Value-at-Risk"
    )
    es_confidence: float = Field(
        default=0.975, gt=0.5, lt=1.0, description="Confidence level for Expected Shortfall"
    )

    # Calibration
    calibration_tolerance: float = Field(
        default=1e-4, gt=0, description="Tolerance for model calibration"
    )
    max_calibration_iter: int = Field(
        default=1000, ge=100, description="Maximum calibration iterations"
    )


# =============================================================================
# Numerical Configuration
# =============================================================================


class NumericalConfig(BaseModel):
    """Configuration for numerical precision and stability."""

    # Precision
    dtype: Literal["float32", "float64"] = Field(
        default="float64", description="Default floating-point precision"
    )

    # Stability
    eps: float = Field(default=1e-8, gt=0, description="Small constant for numerical stability")
    cholesky_jitter: float = Field(
        default=1e-6, gt=0, description="Jitter for Cholesky decomposition stability"
    )

    # Integration
    rtol: float = Field(default=1e-5, gt=0, description="Relative tolerance for adaptive solvers")
    atol: float = Field(default=1e-7, gt=0, description="Absolute tolerance for adaptive solvers")

    @property
    def jax_dtype(self) -> jnp.dtype:
        """Return JAX dtype from string specification."""
        return jnp.float64 if self.dtype == "float64" else jnp.float32  # type: ignore[no-any-return]


# =============================================================================
# Logging Configuration
# =============================================================================


class LoggingConfig(BaseModel):
    """Configuration for logging with Loguru."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Logging level"
    )
    format: str = Field(
        default="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>",
        description="Loguru format string",
    )
    rotation: str = Field(default="10 MB", description="Log file rotation size")
    retention: str = Field(default="7 days", description="Log file retention period")


# =============================================================================
# Main Settings Class
# =============================================================================


class Settings(BaseSettings):
    """
    Main settings class aggregating all configuration sections.

    Settings are loaded from environment variables with NSDE_ prefix,
    or from .env files.
    """

    model_config = SettingsConfigDict(
        env_prefix="NSDE_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # Project metadata
    project_name: str = Field(default="Neural_SDE_Research", description="Project name")
    debug: bool = Field(default=False, description="Enable debug mode")

    # Random seed for reproducibility
    seed: int = Field(default=42, ge=0, description="Global random seed")

    # Paths
    data_dir: Path = Field(default=Path("data"), description="Directory for data storage")
    output_dir: Path = Field(
        default=Path("outputs"), description="Directory for outputs and results"
    )
    checkpoint_dir: Path = Field(
        default=Path("checkpoints"), description="Directory for model checkpoints"
    )

    # Sub-configurations
    market: MarketConfig = Field(default_factory=MarketConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    numerical: NumericalConfig = Field(default_factory=NumericalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def setup_jax(self) -> Settings:
        """Configure JAX based on settings."""
        # Set precision
        if self.numerical.dtype == "float64":
            jax.config.update("jax_enable_x64", True)

        # Log configuration
        logger.info(f"JAX backend: {jax.default_backend()}")
        logger.info(f"JAX devices: {jax.devices()}")
        logger.debug(f"Using dtype: {self.numerical.dtype}")

        return self

    @property
    def jax_key(self) -> jax.Array:
        """Generate a JAX PRNG key from the seed."""
        return jax.random.PRNGKey(self.seed)

    def create_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        for dir_path in [self.data_dir, self.output_dir, self.checkpoint_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {dir_path}")


# =============================================================================
# Settings Singleton
# =============================================================================


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance (singleton pattern).

    Returns:
        Settings: Global settings instance
    """
    return Settings()


# Global settings instance
settings = get_settings()


# =============================================================================
# Convenience Constants (for direct imports)
# =============================================================================

# Market constants
TIIE_BASIS: int = settings.market.tiie_basis
VOL_SURFACE_DIM: tuple[int, int] = settings.market.vol_surface_dim
SIGNATURE_DEPTH: int = settings.market.signature_depth

# Model constants
STATE_DIM: int = settings.model.state_dim
BROWNIAN_DIM: int = settings.model.brownian_dim
HIDDEN_DIMS: list[int] = settings.model.hidden_dims

# Numerical constants
EPS: float = settings.numerical.eps
DTYPE: jnp.dtype = settings.numerical.jax_dtype

# Risk constants
MARTINGALE_TOL: float = settings.risk.martingale_tolerance
VAR_CONFIDENCE: float = settings.risk.var_confidence


__all__ = [
    # Main settings
    "Settings",
    "settings",
    "get_settings",
    # Sub-configs
    "MarketConfig",
    "ModelConfig",
    "TrainingConfig",
    "RiskConfig",
    "NumericalConfig",
    "LoggingConfig",
    # Enums
    "InterpolationMethod",
    "SDESolver",
    "NoiseType",
    # Constants
    "TIIE_BASIS",
    "VOL_SURFACE_DIM",
    "SIGNATURE_DEPTH",
    "STATE_DIM",
    "BROWNIAN_DIM",
    "HIDDEN_DIMS",
    "EPS",
    "DTYPE",
    "MARTINGALE_TOL",
    "VAR_CONFIDENCE",
]
