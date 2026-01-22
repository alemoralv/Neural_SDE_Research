"""
Risk Module - Arbitrage Constraints and Risk Metrics
======================================================

This module provides:
- Arbitrage-free constraint enforcement for Neural SDEs
- Martingale condition verification
- Risk metrics (VaR, ES, Greeks)
- Calibration utilities

The constraints ensure that generated price processes satisfy
no-arbitrage conditions required for financially meaningful models.

Key constraints implemented:
1. Martingale condition: E[S_T | F_t] = S_t (under risk-neutral measure)
2. Positivity: S_t > 0 for all t
3. Volatility bounds: σ(t, S) within reasonable ranges
"""

from src.risk.calibration import (
    calibrate_to_options,
    implied_volatility,
)
from src.risk.constraints import (
    ArbitrageFreeConstraint,
    ConstrainedDiffusion,
    ConstrainedDrift,
    ConstraintViolation,
    PolytopeConstraints,
    make_positivity_constraints,
    make_tiie_constraints,
    martingale_loss,
    positivity_constraint,
    project_to_martingale,
    volatility_regularization,
)
from src.risk.metrics import (
    compute_expected_shortfall,
    compute_sharpe_ratio,
    compute_var,
)


__all__ = [
    # Soft constraints (penalties)
    "martingale_loss",
    "positivity_constraint",
    "volatility_regularization",
    "ArbitrageFreeConstraint",
    "ConstraintViolation",
    "project_to_martingale",
    # Hard constraints (Friedman-Pinsky polytope)
    "PolytopeConstraints",
    "make_tiie_constraints",
    "make_positivity_constraints",
    "ConstrainedDrift",
    "ConstrainedDiffusion",
    # Metrics
    "compute_var",
    "compute_expected_shortfall",
    "compute_sharpe_ratio",
    # Calibration
    "calibrate_to_options",
    "implied_volatility",
]
