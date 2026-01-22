"""
Models Module - Neural SDE Architectures
=========================================

This module provides Equinox-based neural network architectures for:
- Neural SDE drift and diffusion networks
- Latent SDE models for generative modeling
- Controlled neural SDEs for conditional generation
- Variational encoders for initial conditions

Architecture follows Kidger (2022) equation (4.4):
    y(0) = ζ_θ(v),                                    # Initial condition network
    dy(t) = μ_θ(t, y(t)) dt + σ_θ(t, y(t)) ∘ dw(t),  # Latent SDE dynamics
    x(t) = α_θ y(t) + β_θ,                            # Affine readout

where μ_θ and σ_θ are neural networks parameterized by θ.
"""

from src.models.latent import (
    AffineReadout,
    Decoder,
    Encoder,
    InitialNet,
    LatentSDE,
)
from src.models.sde import (
    AttentionalDrift,  # SOTA: Self-attention drift
    AttentionalDriftNetwork,
    BoundedDrift,  # Stable: tanh-bounded drift
    BoundedDriftNetwork,
    DiffusionNetwork,
    DriftNetwork,
    NeuralSDE,
    RegimeAwareDrift,  # SOTA: Continuous HMM / Regime switching
    RegimeAwareDriftNetwork,
    create_constrained_sde,
)
from src.models.training import (
    ModelPair,
    Trainer,
    TrainerConfig,
    TrainMetrics,
    TrainState,
    create_adam_optimizer,
    create_optimizer,
    create_sgdr_optimizer,  # SOTA: Cosine annealing with warm restarts
    create_train_state,
    drift_regularization_loss,  # SOTA: Martingale regularization
    kl_loss,
    log_reconstruction_loss,  # Log-space MSE for DSPANN stability
    loss_fn,
    make_step,
    normalized_log_reconstruction_loss,  # Normalized log-space loss
    reconstruction_loss,
    sde_trajectory_loss,
    sde_trajectory_loss_with_regularization,  # SOTA: Full regime-aware loss
    sde_trajectory_loss_with_signature,  # SOTA: Signature-based loss
    signature_loss,  # SOTA: Path signature loss
    train_step,
)


__all__ = [
    # Core SDE models
    "NeuralSDE",
    "DriftNetwork",
    "BoundedDrift",  # Stable: tanh-bounded drift
    "BoundedDriftNetwork",
    "AttentionalDrift",  # SOTA: Self-attention drift
    "AttentionalDriftNetwork",
    "RegimeAwareDrift",  # SOTA: Continuous HMM / Regime switching
    "RegimeAwareDriftNetwork",
    "DiffusionNetwork",
    "create_constrained_sde",
    # Latent models (following Kidger 2022 eq 4.4)
    "LatentSDE",
    "InitialNet",  # ζ_θ: initial condition network
    "AffineReadout",  # α_θ, β_θ: affine readout
    "Encoder",  # Variational encoder q(z₀|x)
    "Decoder",  # MLP decoder (more expressive than affine)
    # Training state
    "TrainState",
    "ModelPair",
    "TrainMetrics",
    "TrainerConfig",
    # Training utilities
    "Trainer",
    "create_optimizer",
    "create_adam_optimizer",
    "create_sgdr_optimizer",  # SOTA: Cosine annealing with warm restarts
    "reconstruction_loss",
    "log_reconstruction_loss",  # Log-space MSE for DSPANN stability
    "normalized_log_reconstruction_loss",  # Normalized log-space loss
    "kl_loss",
    "drift_regularization_loss",  # SOTA: Martingale regularization
    "signature_loss",  # SOTA: Path signature loss
    "sde_trajectory_loss",
    "sde_trajectory_loss_with_signature",  # SOTA: Signature-based loss
    "sde_trajectory_loss_with_regularization",  # SOTA: Full regime-aware loss
    "loss_fn",
    "make_step",
    "train_step",
    "create_train_state",
]
