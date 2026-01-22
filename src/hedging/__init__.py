"""
Hedging Module - Deep Hedging and Risk Management
===================================================

This module provides reinforcement learning-based hedging strategies
for derivative instruments using Neural SDEs as market simulators.

Key Components:
    - DeepHedgingAgent: Neural network agent that learns optimal hedging
    - hedging_loss: Normalized entropic loss (always >= 0)
    - entropic_risk_measure: Raw entropic risk (can be negative)
    - train_hedger: Training loop for the hedging agent
    - Payoff functions: European call, put, swap, etc.

References:
    - Buehler et al. "Deep Hedging" (2019)
    - Carbonneau & Godin "Equal Risk Pricing of Derivatives" (2021)
"""

from src.hedging.deep_hedger import (
    DeepHedgingAgent,
    EuropeanCallPayoff,
    EuropeanPutPayoff,
    HedgerConfig,
    HedgingResult,
    SwapPayoff,
    entropic_loss,
    entropic_risk_measure,
    hedging_loss,
    simulate_hedging_pnl,
    train_hedger,
)


__all__ = [
    # Agent
    "DeepHedgingAgent",
    # Loss functions
    "entropic_risk_measure",  # Raw entropic risk (can be negative)
    "entropic_loss",  # Normalized loss (always >= 0)
    "hedging_loss",
    "simulate_hedging_pnl",
    # Training
    "train_hedger",
    "HedgerConfig",
    "HedgingResult",
    # Payoffs
    "EuropeanCallPayoff",
    "EuropeanPutPayoff",
    "SwapPayoff",
]

