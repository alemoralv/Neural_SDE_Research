"""
Neural SDE Market Engine
========================

A research-grade implementation of Neural Stochastic Differential Equations
for market simulation and deep hedging, built on the JAX ecosystem.

This package provides:
- Neural SDE models for market dynamics
- Controlled Differential Equations (CDEs) for market encoding
- Deep Hedging agents with entropic utility
- Path signature computation
- Risk metrics and constraints

Example:
    >>> from src.models import NeuralSDE, LatentSDE
    >>> from src.market import MarketEncoder
    >>> from src.hedging import DeepHedgingAgent
"""

__version__ = "0.1.0"
__author__ = "Neural SDE Research Team"

# Re-export key classes for convenience
from src.models import NeuralSDE, LatentSDE
from src.market import MarketEncoder
from src.hedging import DeepHedgingAgent

__all__ = [
    "__version__",
    "__author__",
    # Models
    "NeuralSDE",
    "LatentSDE",
    # Market
    "MarketEncoder",
    # Hedging
    "DeepHedgingAgent",
]
