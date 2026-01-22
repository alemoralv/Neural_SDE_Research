"""
Training Infrastructure for Neural SDEs
========================================

Provides differentiable training utilities for the Neural SDE market engine:
- Adjoint-based gradient computation for O(1) memory efficiency
- Encoder-SDE joint training pipeline
- Optax-based optimization with learning rate schedules
- Stability monitoring and early stopping

Training Architecture:
----------------------
1. **Encoder** (MarketEncoder): Transforms ragged TIIE data → latent ξ₀
2. **SDE** (NeuralSDE): Generates paths from ξ₀ via dξ = μ(ξ,t)dt + σ(ξ,t)dW
3. **Loss**: MSE between generated paths and interpolated market data

Memory Efficiency:
-----------------
Uses `diffrax.BacksolveAdjoint()` to compute gradients with O(1) memory
regardless of the number of integration steps—critical for fitting on 32GB RAM.

References:
    - Chen et al. "Neural ODEs" (NeurIPS 2018)
    - Kidger et al. "On Neural Differential Equations" (PhD Thesis 2022)
    - Li et al. "Scalable Gradients for SDEs" (AISTATS 2020)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree
from loguru import logger

from src.config import settings
from src.market.cde import MarketEncoder, create_cde_interpolation
from src.models.sde import NeuralSDE


# =============================================================================
# Training State
# =============================================================================


class TrainState(NamedTuple):
    """Container for training state."""

    params: PyTree
    opt_state: optax.OptState
    step: int
    key: PRNGKeyArray


class ModelPair(NamedTuple):
    """Container for encoder-SDE model pair."""

    encoder: MarketEncoder
    sde: NeuralSDE


class TrainMetrics(NamedTuple):
    """Container for training metrics."""

    loss: Array
    mse: Array
    grad_norm: Array


# =============================================================================
# Optimizer Creation
# =============================================================================


def create_optimizer(
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    warmup_steps: int = 1000,
    total_steps: int | None = None,
) -> optax.GradientTransformation:
    """
    Create optimizer with learning rate schedule.

    Uses AdamW with:
    - Linear warmup
    - Cosine decay (optional)
    - Gradient clipping

    Args:
        learning_rate: Peak learning rate
        weight_decay: L2 regularization
        warmup_steps: Number of warmup steps
        total_steps: Total training steps (for cosine decay)

    Returns:
        Optax optimizer
    """
    if learning_rate is None:
        learning_rate = settings.training.learning_rate
    if weight_decay is None:
        weight_decay = settings.training.weight_decay

    # Build learning rate schedule
    if total_steps is not None and total_steps > warmup_steps:
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=total_steps - warmup_steps,
            end_value=learning_rate * 0.01,
        )
    else:
        # Just warmup, then constant
        schedule = optax.join_schedules(
            schedules=[
                optax.linear_schedule(0.0, learning_rate, warmup_steps),
                optax.constant_schedule(learning_rate),
            ],
            boundaries=[warmup_steps],
        )

    # Build optimizer chain
    optimizer = optax.chain(
        optax.clip_by_global_norm(settings.training.max_grad_norm),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
    )

    return optimizer


def create_adam_optimizer(
    learning_rate: float | None = None,
) -> optax.GradientTransformation:
    """
    Create simple Adam optimizer without schedule.

    Args:
        learning_rate: Learning rate (default from config)

    Returns:
        Optax Adam optimizer with gradient clipping
    """
    if learning_rate is None:
        learning_rate = settings.training.learning_rate

    return optax.chain(
        optax.clip_by_global_norm(settings.training.max_grad_norm),
        optax.adam(learning_rate=learning_rate),
    )


def cosine_annealing_warm_restarts_schedule(
    init_value: float,
    t_0: int = 10,
    t_mult: int = 2,
    eta_min: float = 1e-6,
    total_steps: int = 1000,
) -> optax.Schedule:
    """
    Create Cosine Annealing with Warm Restarts (SGDR) learning rate schedule.

    This schedule helps the optimizer escape sharp local minima and settle into
    flatter minima, improving generalization and prediction.

    The learning rate follows:
        η_t = η_min + 0.5 * (η_max - η_min) * (1 + cos(π * T_cur / T_i))

    where T_cur is the number of epochs since the last restart and T_i is the
    length of the current cycle.

    Args:
        init_value: Initial (peak) learning rate (η_max)
        t_0: Number of epochs for first cycle
        t_mult: Multiplicative factor for cycle length after each restart
        eta_min: Minimum learning rate
        total_steps: Total number of training steps

    Returns:
        Optax learning rate schedule function

    References:
        - Loshchilov & Hutter "SGDR: Stochastic Gradient Descent with Warm Restarts"
          https://arxiv.org/abs/1608.03983
    """
    def schedule(step: int) -> float:
        # Find which cycle we're in
        cycle_length = t_0
        step_in_cycle = step
        cycle_num = 0

        while step_in_cycle >= cycle_length:
            step_in_cycle -= cycle_length
            cycle_length = cycle_length * t_mult
            cycle_num += 1

        # Cosine annealing within cycle
        progress = step_in_cycle / cycle_length
        cosine_decay = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))

        return eta_min + (init_value - eta_min) * cosine_decay

    return schedule


def create_sgdr_optimizer(
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    t_0: int = 10,
    t_mult: int = 2,
    total_steps: int = 1000,
) -> optax.GradientTransformation:
    """
    Create optimizer with Cosine Annealing and Warm Restarts (SGDR).

    This is a SOTA optimization technique that:
    1. Escapes sharp local minima (overfitting)
    2. Settles into flatter minima (better generalization)

    Args:
        learning_rate: Peak learning rate
        weight_decay: L2 regularization
        t_0: Epochs for first cycle (default: 10)
        t_mult: Cycle length multiplier (default: 2)
        total_steps: Total training steps

    Returns:
        Optax optimizer with SGDR schedule
    """
    if learning_rate is None:
        learning_rate = settings.training.learning_rate
    if weight_decay is None:
        weight_decay = settings.training.weight_decay

    # Create SGDR schedule
    schedule = cosine_annealing_warm_restarts_schedule(
        init_value=learning_rate,
        t_0=t_0,
        t_mult=t_mult,
        eta_min=learning_rate * 0.01,
        total_steps=total_steps,
    )

    # Build optimizer chain
    optimizer = optax.chain(
        optax.clip_by_global_norm(settings.training.max_grad_norm),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
    )

    return optimizer


# =============================================================================
# Loss Functions
# =============================================================================


def reconstruction_loss(
    x_true: Array,
    x_pred: Array,
    reduction: str = "mean",
) -> Array:
    """
    Compute reconstruction loss (MSE).

    Args:
        x_true: Ground truth values
        x_pred: Predicted values
        reduction: "mean", "sum", or "none"

    Returns:
        Loss value
    """
    squared_error = jnp.square(x_true - x_pred)

    if reduction == "mean":
        return jnp.mean(squared_error)
    elif reduction == "sum":
        return jnp.sum(squared_error)
    else:
        return squared_error


def log_reconstruction_loss(
    x_true: Array,
    x_pred: Array,
    reduction: str = "mean",
    eps: float = 1e-8,
) -> Array:
    """
    Compute reconstruction loss in log-space (Log-MSE).

    This is the DSPANN-stable loss function for financial time series:
        L = MSE(log(x_true), log(x_pred))

    Financial time series are homoscedastic in log-space (constant variance),
    making the optimization landscape smoother and training more stable.

    The SDE should interpret its output y(t) as LOG-PRICES:
        y(t) = log(S(t))
    And we compare in log-space, avoiding the scale mismatch where
    bounded drift (|μ| < 1) tries to predict raw prices (S ~ 150).

    Args:
        x_true: Ground truth values (raw prices, must be positive)
        x_pred: Predicted values (raw prices, must be positive)
        reduction: "mean", "sum", or "none"
        eps: Small constant for numerical stability

    Returns:
        Log-space MSE loss
    """
    # Ensure positive values for log
    x_true_safe = jnp.maximum(x_true, eps)
    x_pred_safe = jnp.maximum(jnp.abs(x_pred), eps)

    # Compute log of both
    log_true = jnp.log(x_true_safe)
    log_pred = jnp.log(x_pred_safe)

    # MSE in log-space
    squared_error = jnp.square(log_true - log_pred)

    if reduction == "mean":
        return jnp.mean(squared_error)
    elif reduction == "sum":
        return jnp.sum(squared_error)
    else:
        return squared_error


def normalized_log_reconstruction_loss(
    x_true: Array,
    x_pred: Array,
    reduction: str = "mean",
    eps: float = 1e-8,
) -> Array:
    """
    Compute reconstruction loss on normalized log-prices.

    This is the fully stationary loss where both target and prediction
    are interpreted as log-returns from the initial value:
        y(t) = log(S(t) / S(0))

    The SDE directly predicts log-returns (which are stationary),
    and we compare against the log-returns of the target.

    Args:
        x_true: Ground truth values (raw prices)
        x_pred: Predicted values (interpreted as log-returns or log-prices)
        reduction: "mean", "sum", or "none"
        eps: Small constant for numerical stability

    Returns:
        Normalized log-space MSE loss
    """
    # Ensure positive values for log
    x_true_safe = jnp.maximum(x_true, eps)

    # Compute log-returns for target (normalized to start at 0)
    log_true = jnp.log(x_true_safe)
    log_true_normalized = log_true - log_true[0:1]  # Start at 0

    # If prediction is already in log-space (from SDE), normalize it too
    # Handle both positive and negative predictions (log-prices can be any real number)
    log_pred_normalized = x_pred - x_pred[0:1]  # SDE output is already log-prices

    # MSE on normalized log-prices (both start at 0)
    squared_error = jnp.square(log_true_normalized - log_pred_normalized)

    if reduction == "mean":
        return jnp.mean(squared_error)
    elif reduction == "sum":
        return jnp.sum(squared_error)
    else:
        return squared_error


def kl_loss(
    kl_divergence: Array,
    beta: float = 1.0,
    annealing_step: int | None = None,
    current_step: int = 0,
) -> Array:
    """
    Compute KL loss with optional annealing.

    Implements β-VAE style annealing where β increases from 0 to target
    over the annealing period.

    Args:
        kl_divergence: Raw KL divergence
        beta: Target β coefficient
        annealing_step: Steps over which to anneal β
        current_step: Current training step

    Returns:
        Weighted KL loss
    """
    if annealing_step is not None and current_step < annealing_step:
        # Linear annealing
        beta_t = beta * (current_step / annealing_step)
    else:
        beta_t = beta

    return beta_t * kl_divergence


def signature_loss(
    x_true: Array,
    x_pred: Array,
    depth: int = 2,
    lambda_sig: float = 0.1,
) -> Array:
    """
    Compute signature-based loss for path matching.

    The signature captures the "order of events" in time series that MSE misses.
    This is a SOTA technique from rough path theory that improves generalization.

    Args:
        x_true: Ground truth paths, shape (batch, T, d) or (T, d)
        x_pred: Predicted paths, shape (batch, T, d) or (T, d)
        depth: Signature truncation depth (2 or 3 recommended)
        lambda_sig: Weight for signature loss term

    Returns:
        Weighted signature MSE loss

    References:
        - Lyons, T. "Rough paths, signatures and the modelling of functions on streams"
        - Kidger, P. & Lyons, T. "Signatory: differentiable computations of the signature"
    """
    from src.market.signatures import compute_signature

    # Handle batch dimension
    if x_true.ndim == 2:
        # Single path: (T, d)
        sig_true = compute_signature(x_true, depth=depth)
        sig_pred = compute_signature(x_pred, depth=depth)
    else:
        # Batch of paths: (batch, T, d)
        sig_true = jax.vmap(lambda p: compute_signature(p, depth=depth))(x_true)
        sig_pred = jax.vmap(lambda p: compute_signature(p, depth=depth))(x_pred)

    # MSE on signatures
    sig_mse = jnp.mean(jnp.square(sig_true - sig_pred))

    return lambda_sig * sig_mse


def drift_regularization_loss(
    sde: NeuralSDE,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
    lambda_drift: float = 1e-4,
    num_samples: int = 32,
) -> Array:
    """
    Compute drift regularization loss (L2 penalty on drift magnitude).

    This forces the drift to be conservative (close to zero/martingale) unless
    the data strongly proves otherwise. It kills "free lunch" exponential trends
    that lead to trend extrapolation.

    The penalty is:
        L_drift = λ_drift * E[||μ_θ(t, y)||²]

    where the expectation is taken over random time points and states sampled
    from the trajectory.

    Args:
        sde: Neural SDE model with drift network
        ts: Time points, shape (T,)
        ys: Market observations, shape (T, d)
        key: PRNG key for sampling
        lambda_drift: Regularization weight (default: 1e-4)
        num_samples: Number of (t, y) samples to evaluate

    Returns:
        Weighted L2 regularization loss

    Note:
        This implements "martingale regularization" - pushing the drift toward
        zero encourages the model to rely on diffusion (volatility) rather than
        deterministic trends, improving generalization.
    """
    T = ts.shape[0]
    d = ys.shape[-1] if ys.ndim > 1 else 1

    # Sample random indices for time and state
    key1, key2 = jax.random.split(key)
    time_indices = jax.random.randint(key1, (num_samples,), 0, T)
    
    # Get sampled (t, y) pairs
    sampled_ts = ts[time_indices]  # (num_samples,)
    
    # For states, handle NaNs by using forward fill
    valid_ys = jnp.where(jnp.isnan(ys), 0.0, ys)  # Simple nan handling
    sampled_ys = valid_ys[time_indices]  # (num_samples, d)

    # Evaluate drift at each (t, y) pair
    def eval_drift_norm(t, y):
        drift_val = sde.drift(t, y, args=None)
        return jnp.sum(jnp.square(drift_val))

    drift_norms_sq = jax.vmap(eval_drift_norm)(sampled_ts, sampled_ys)
    mean_drift_norm_sq = jnp.mean(drift_norms_sq)

    return lambda_drift * mean_drift_norm_sq


def sde_trajectory_loss_with_regularization(
    models: ModelPair,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
    adjoint: diffrax.AbstractAdjoint | None = None,
    lambda_sig: float = 0.1,
    lambda_drift: float = 1e-4,
    signature_depth: int = 2,
    use_log_space: bool = True,
) -> tuple[Array, dict[str, Array]]:
    """
    Compute trajectory loss with signature matching AND drift regularization.

    This is the full "Regime-Aware" loss function combining:
    1. Log-space MSE reconstruction loss (DSPANN stable)
    2. Signature loss for temporal structure
    3. Drift regularization to prevent trend extrapolation

    Total loss:
        L_total = L_LogMSE + λ_sig * L_signature + λ_drift * E[||μ_θ||²]

    Args:
        models: Tuple of (encoder, sde)
        ts: Time points, shape (T,)
        ys: Market observations, shape (T, data_dim)
        key: PRNG key for SDE sampling
        adjoint: Diffrax adjoint method
        lambda_sig: Weight for signature loss (default: 0.1)
        lambda_drift: Weight for drift regularization (default: 1e-4)
        signature_depth: Signature truncation depth (default: 2)
        use_log_space: If True, compute loss in log-space (default: True)

    Returns:
        Tuple of (total_loss, metrics_dict)
    """
    encoder, sde = models
    key1, key2 = jax.random.split(key)

    if adjoint is None:
        adjoint = diffrax.BacksolveAdjoint()

    # Step 1: Encode ragged data to initial latent state
    xi_0 = encoder(ts, ys)

    # Step 2: Create interpolated target
    target_path = create_cde_interpolation(ts, ys, method="linear", fill_nans=True)

    # Step 3: Solve SDE
    sde_paths = _solve_sde_with_adjoint(sde, ts, xi_0, key=key1, adjoint=adjoint)

    # Step 4: Evaluate target
    target_values = jax.vmap(target_path.evaluate)(ts)

    # Handle dimension mismatch
    min_dim = min(sde_paths.shape[-1], target_values.shape[-1])
    sde_out = sde_paths[..., :min_dim]
    target_out = target_values[..., :min_dim]

    # Step 5: Compute loss in log-space (DSPANN stable)
    if use_log_space:
        mse = normalized_log_reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "log_mse"
    else:
        mse = reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "mse"

    # Step 6: Compute Signature loss on log-returns
    if use_log_space:
        eps = 1e-8
        target_log = jnp.log(jnp.maximum(target_out, eps))
        target_log_norm = target_log - target_log[0:1]
        sde_log_norm = sde_out - sde_out[0:1]
        sig_loss = signature_loss(target_log_norm, sde_log_norm, depth=signature_depth, lambda_sig=lambda_sig)
    else:
        sig_loss = signature_loss(target_out, sde_out, depth=signature_depth, lambda_sig=lambda_sig)

    # Step 7: Compute Drift regularization
    drift_reg = drift_regularization_loss(sde, ts, ys, key=key2, lambda_drift=lambda_drift)

    # Total loss
    total_loss = mse + sig_loss + drift_reg

    metrics = {
        f"loss/{loss_type}": mse,
        "loss/signature": sig_loss,
        "loss/drift_reg": drift_reg,
        "loss/total": total_loss,
    }

    return total_loss, metrics


def sde_trajectory_loss_with_signature(
    models: ModelPair,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
    adjoint: diffrax.AbstractAdjoint | None = None,
    lambda_sig: float = 0.1,
    signature_depth: int = 2,
    use_log_space: bool = True,
) -> tuple[Array, dict[str, Array]]:
    """
    Compute trajectory loss with signature matching (SOTA).

    Combines:
    1. Log-space MSE reconstruction loss (DSPANN stable)
    2. Signature loss for path-wise matching

    The signature loss captures temporal structure that MSE misses.

    Args:
        models: Tuple of (encoder, sde)
        ts: Time points, shape (T,)
        ys: Market observations (may have NaNs), shape (T, data_dim)
        key: PRNG key for SDE sampling
        adjoint: Diffrax adjoint method (default: BacksolveAdjoint)
        lambda_sig: Weight for signature loss (default: 0.1)
        signature_depth: Signature truncation depth (default: 2)
        use_log_space: If True, compute MSE in log-space (default: True)

    Returns:
        Tuple of (total_loss, metrics_dict)
    """
    encoder, sde = models

    if adjoint is None:
        adjoint = diffrax.BacksolveAdjoint()

    # Step 1: Encode ragged data to initial latent state
    xi_0 = encoder(ts, ys)

    # Step 2: Create interpolated target
    target_path = create_cde_interpolation(ts, ys, method="linear", fill_nans=True)

    # Step 3: Solve SDE
    sde_paths = _solve_sde_with_adjoint(sde, ts, xi_0, key=key, adjoint=adjoint)

    # Step 4: Evaluate target
    target_values = jax.vmap(target_path.evaluate)(ts)

    # Handle dimension mismatch
    min_dim = min(sde_paths.shape[-1], target_values.shape[-1])
    sde_out = sde_paths[..., :min_dim]
    target_out = target_values[..., :min_dim]

    # Step 5: Compute loss in appropriate space
    if use_log_space:
        mse = normalized_log_reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "log_mse"
    else:
        mse = reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "mse"

    # Step 6: Compute Signature loss (SOTA improvement)
    # Note: Signature is computed on the log-return paths for stationarity
    if use_log_space:
        # Compute log-returns for signature
        eps = 1e-8
        target_log = jnp.log(jnp.maximum(target_out, eps))
        target_log_norm = target_log - target_log[0:1]
        sde_log_norm = sde_out - sde_out[0:1]
        sig_loss = signature_loss(target_log_norm, sde_log_norm, depth=signature_depth, lambda_sig=lambda_sig)
    else:
        sig_loss = signature_loss(target_out, sde_out, depth=signature_depth, lambda_sig=lambda_sig)

    # Total loss
    total_loss = mse + sig_loss

    metrics = {
        f"loss/{loss_type}": mse,
        "loss/signature": sig_loss,
        "loss/total": total_loss,
    }

    return total_loss, metrics


def sde_trajectory_loss(
    models: ModelPair,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
    adjoint: diffrax.AbstractAdjoint | None = None,
    use_log_space: bool = True,
) -> tuple[Array, dict[str, Array]]:
    """
    Compute trajectory loss for encoder-SDE training.

    This is the core loss function that:
    1. Encodes ragged market data → latent ξ₀
    2. Solves the SDE from ξ₀ using adjoint method
    3. Computes loss to interpolated target

    Memory: O(1) via BacksolveAdjoint for gradients

    LOG-SPACE MODE (default, use_log_space=True):
        - Target is transformed to log-prices: log(S_t / S_0)
        - SDE output is interpreted as log-prices
        - Loss is MSE in log-space (DSPANN stable)
        - This is homoscedastic and scale-invariant

    RAW MODE (use_log_space=False):
        - Target is raw prices
        - SDE output is interpreted as raw prices
        - Loss is MSE in raw space

    Args:
        models: Tuple of (encoder, sde)
        ts: Time points, shape (T,)
        ys: Market observations (may have NaNs), shape (T, data_dim)
        key: PRNG key for SDE sampling
        adjoint: Diffrax adjoint method (default: BacksolveAdjoint)
        use_log_space: If True, compute loss in log-space (default: True)

    Returns:
        Tuple of (loss, metrics_dict)

    Note:
        The encoder output dimension must match the SDE state dimension.
    """
    encoder, sde = models

    if adjoint is None:
        # O(1) memory adjoint method - critical for 32GB RAM
        adjoint = diffrax.BacksolveAdjoint()

    # Step 1: Encode ragged data to initial latent state
    xi_0 = encoder(ts, ys)  # Shape: (hidden_dim,)

    # Step 2: Create interpolated target for comparison
    # Forward-fill NaNs and create smooth path
    target_path = create_cde_interpolation(ts, ys, method="linear", fill_nans=True)

    # Step 3: Solve SDE from encoded initial condition
    # Using adjoint method for O(1) memory gradient computation
    sde_paths = _solve_sde_with_adjoint(
        sde, ts, xi_0, key=key, adjoint=adjoint
    )  # Shape: (T, state_dim)

    # Step 4: Evaluate target at same time points
    target_values = jax.vmap(target_path.evaluate)(ts)  # Shape: (T, data_dim)

    # Handle dimension mismatch: project SDE output to data dim if needed
    min_dim = min(sde_paths.shape[-1], target_values.shape[-1])
    sde_out = sde_paths[..., :min_dim]
    target_out = target_values[..., :min_dim]

    # Step 5: Compute loss in appropriate space
    if use_log_space:
        # LOG-SPACE LOSS: SDE predicts log-prices, compare in log-space
        # This is DSPANN stable and scale-invariant
        mse = normalized_log_reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "log_mse"
    else:
        # RAW SPACE LOSS: Traditional MSE
        mse = reconstruction_loss(target_out, sde_out, reduction="mean")
        loss_type = "mse"

    metrics = {
        f"loss/{loss_type}": mse,
        "loss/total": mse,
    }

    return mse, metrics


def _solve_sde_with_adjoint(
    sde: NeuralSDE,
    ts: Array,
    x0: Array,
    *,
    key: PRNGKeyArray,
    adjoint: diffrax.AbstractAdjoint,
) -> Array:
    """
    Solve SDE with specified adjoint method for gradient computation.

    Args:
        sde: Neural SDE model
        ts: Time points
        x0: Initial condition
        key: PRNG key
        adjoint: Diffrax adjoint method

    Returns:
        Solution trajectory, shape (T, state_dim)
    """
    solver = diffrax.Euler()
    dt = settings.model.dt_solver

    # Create Brownian motion
    bm = diffrax.VirtualBrownianTree(
        t0=ts[0],
        t1=ts[-1],
        tol=dt / 2,
        shape=(sde.noise_dim,),
        key=key,
    )

    # Get SDE terms
    terms = sde.get_terms(bm)

    # Solve with adjoint
    saveat = diffrax.SaveAt(ts=ts)
    solution = diffrax.diffeqsolve(
        terms,
        solver,
        t0=ts[0],
        t1=ts[-1],
        dt0=dt,
        y0=x0,
        saveat=saveat,
        adjoint=adjoint,
        max_steps=16**4,
    )

    return solution.ys  # type: ignore[no-any-return]


# =============================================================================
# Loss Function Interface (User-Specified Signature)
# =============================================================================


def loss_fn(
    models: tuple[MarketEncoder, NeuralSDE] | ModelPair,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
) -> Array:
    """
    Compute training loss for encoder-SDE model pair.

    This is the main loss function interface as specified:
    - models: tuple containing (encoder, sde)
    - ys: batch of ragged data with NaNs
    - Uses encoder to get latent context ξ₀
    - Uses SDE with BacksolveAdjoint() for O(1) memory
    - Returns MSE between SDE output and interpolated target

    Args:
        models: Tuple of (encoder, sde)
        ts: Time points, shape (T,)
        ys: Market observations with NaNs, shape (T, data_dim)
        key: PRNG key for stochastic elements

    Returns:
        Scalar MSE loss

    Example:
        >>> encoder = MarketEncoder(data_dim=13, hidden_dim=32, key=key1)
        >>> sde = NeuralSDE(state_dim=32, key=key2)
        >>> models = (encoder, sde)
        >>> loss = loss_fn(models, ts, ys, key=key3)
    """
    if isinstance(models, tuple):
        models = ModelPair(encoder=models[0], sde=models[1])

    loss, _ = sde_trajectory_loss(models, ts, ys, key=key)
    return loss


# =============================================================================
# Training Step
# =============================================================================


def make_step(
    models: ModelPair | tuple[MarketEncoder, NeuralSDE],
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
) -> tuple[ModelPair, optax.OptState, TrainMetrics]:
    """
    Single training step with gradient computation and update.

    Decorated internally with @eqx.filter_jit for JIT compilation.
    Uses eqx.filter_value_and_grad for proper Equinox gradient handling.

    Args:
        models: Tuple of (encoder, sde)
        opt_state: Current optimizer state
        optimizer: Optax optimizer
        ts: Time points
        ys: Observations (may have NaNs)
        key: PRNG key

    Returns:
        Tuple of (updated_models, updated_opt_state, metrics)
    """
    if isinstance(models, tuple):
        models = ModelPair(encoder=models[0], sde=models[1])

    return _make_step_impl(models, opt_state, optimizer, ts, ys, key=key)


@eqx.filter_jit
def _make_step_impl(
    models: ModelPair,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    ts: Array,
    ys: Array,
    *,
    key: PRNGKeyArray,
) -> tuple[ModelPair, optax.OptState, TrainMetrics]:
    """JIT-compiled training step implementation."""

    # Compute loss and gradients using Equinox filter
    def loss_wrapper(m: ModelPair) -> Array:
        return loss_fn(m, ts, ys, key=key)

    loss, grads = eqx.filter_value_and_grad(loss_wrapper)(models)

    # Compute gradient norm for monitoring
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grad_leaves))

    # Extract trainable parameters
    params = eqx.filter(models, eqx.is_array)

    # Compute updates
    updates, new_opt_state = optimizer.update(grads, opt_state, params)

    # Apply updates
    new_models = eqx.apply_updates(models, updates)

    metrics = TrainMetrics(
        loss=loss,
        mse=loss,  # MSE is our primary loss
        grad_norm=grad_norm,
    )

    return new_models, new_opt_state, metrics


# =============================================================================
# Trainer Class
# =============================================================================


@dataclass
class TrainerConfig:
    """Configuration for the Trainer."""

    learning_rate: float = 1e-3
    num_epochs: int = 100
    log_every: int = 10
    checkpoint_every: int = 50
    early_stop_patience: int = 20
    min_delta: float = 1e-6
    warmup_steps: int = 100


@dataclass
class Trainer:
    """
    Training manager for encoder-SDE model pairs.

    Handles:
    - Optimizer initialization (optax.adam)
    - Training loop with eqx.apply_updates
    - Loss logging with loguru
    - NaN stability checks
    - Early stopping

    Example:
        >>> encoder = MarketEncoder(data_dim=13, key=key1)
        >>> sde = NeuralSDE(state_dim=32, key=key2)
        >>> trainer = Trainer(encoder, sde)
        >>> trained_models = trainer.train(ts, ys, num_epochs=100)
    """

    encoder: MarketEncoder
    sde: NeuralSDE
    config: TrainerConfig = field(default_factory=TrainerConfig)

    # Training state (initialized in setup)
    _optimizer: optax.GradientTransformation = field(init=False, repr=False)
    _opt_state: optax.OptState = field(init=False, repr=False)
    _models: ModelPair = field(init=False, repr=False)
    _best_loss: float = field(init=False, default=float("inf"))
    _patience_counter: int = field(init=False, default=0)
    _is_setup: bool = field(init=False, default=False)

    def setup(self) -> None:
        """Initialize optimizer and training state."""
        self._models = ModelPair(encoder=self.encoder, sde=self.sde)
        self._optimizer = create_adam_optimizer(self.config.learning_rate)
        params = eqx.filter(self._models, eqx.is_array)
        self._opt_state = self._optimizer.init(params)
        self._best_loss = float("inf")
        self._patience_counter = 0
        self._is_setup = True
        logger.info(f"Trainer initialized with lr={self.config.learning_rate}")

    def train(
        self,
        ts: Array,
        ys: Array,
        *,
        key: PRNGKeyArray,
        num_epochs: int | None = None,
    ) -> ModelPair:
        """
        Train the encoder-SDE model pair.

        Args:
            ts: Time points, shape (T,)
            ys: Market observations (may have NaNs), shape (T, data_dim)
            key: PRNG key for stochastic training
            num_epochs: Number of epochs (default from config)

        Returns:
            Trained ModelPair (encoder, sde)

        Raises:
            RuntimeError: If loss becomes NaN (training instability)
        """
        if not self._is_setup:
            self.setup()

        if num_epochs is None:
            num_epochs = self.config.num_epochs

        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Data shape: ts={ts.shape}, ys={ys.shape}")

        models = self._models
        opt_state = self._opt_state

        for epoch in range(num_epochs):
            # Split key for this epoch
            key, subkey = jax.random.split(key)

            # Training step
            models, opt_state, metrics = make_step(
                models,
                opt_state,
                self._optimizer,
                ts,
                ys,
                key=subkey,
            )

            loss_val = float(metrics.loss)
            grad_norm_val = float(metrics.grad_norm)

            # NaN stability check
            if jnp.isnan(metrics.loss):
                logger.error(f"NaN loss detected at epoch {epoch}! Stopping training.")
                raise RuntimeError(
                    f"Training instability: NaN loss at epoch {epoch}. "
                    "Try reducing learning rate or checking data."
                )

            # Logging
            if epoch % self.config.log_every == 0:
                logger.info(
                    f"Epoch {epoch:4d} | Loss: {loss_val:.6f} | Grad Norm: {grad_norm_val:.4f}"
                )

            # Early stopping check
            if loss_val < self._best_loss - self.config.min_delta:
                self._best_loss = loss_val
                self._patience_counter = 0
            else:
                self._patience_counter += 1

            if self._patience_counter >= self.config.early_stop_patience:
                logger.info(f"Early stopping at epoch {epoch}. Best loss: {self._best_loss:.6f}")
                break

        # Update internal state
        self._models = models
        self._opt_state = opt_state

        logger.info(f"Training complete. Final loss: {loss_val:.6f}")

        return models

    def train_batched(
        self,
        ts_batch: Array,
        ys_batch: Array,
        *,
        key: PRNGKeyArray,
        num_epochs: int | None = None,
    ) -> ModelPair:
        """
        Train on batched data.

        Args:
            ts_batch: Batch of time points, shape (B, T)
            ys_batch: Batch of observations, shape (B, T, data_dim)
            key: PRNG key
            num_epochs: Number of epochs

        Returns:
            Trained ModelPair
        """
        if not self._is_setup:
            self.setup()

        if num_epochs is None:
            num_epochs = self.config.num_epochs

        batch_size = ts_batch.shape[0]
        logger.info(f"Starting batched training: {batch_size} samples, {num_epochs} epochs")

        models = self._models
        opt_state = self._opt_state

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            key, *batch_keys = jax.random.split(key, batch_size + 1)

            for i in range(batch_size):
                models, opt_state, metrics = make_step(
                    models,
                    opt_state,
                    self._optimizer,
                    ts_batch[i],
                    ys_batch[i],
                    key=batch_keys[i],
                )
                epoch_loss += float(metrics.loss)

                # NaN check
                if jnp.isnan(metrics.loss):
                    logger.error(f"NaN loss at epoch {epoch}, batch {i}!")
                    raise RuntimeError("Training instability: NaN loss")

            avg_loss = epoch_loss / batch_size

            if epoch % self.config.log_every == 0:
                logger.info(f"Epoch {epoch:4d} | Avg Loss: {avg_loss:.6f}")

        self._models = models
        self._opt_state = opt_state

        return models

    @property
    def models(self) -> ModelPair:
        """Get current model pair."""
        return self._models

    @property
    def best_loss(self) -> float:
        """Get best observed loss."""
        return self._best_loss


# =============================================================================
# Legacy Loss Function (for LatentSDE)
# =============================================================================


def latent_sde_loss_fn(
    model: eqx.Module,
    ts: Array,
    xs: Array,
    *,
    key: PRNGKeyArray,
    beta: float = 1.0,
    step: int = 0,
) -> tuple[Array, dict[str, Array]]:
    """
    Compute total loss for LatentSDE training (VAE-style).

    Loss = Reconstruction + β * KL

    Args:
        model: LatentSDE model
        ts: Time points
        xs: Observations
        key: PRNG key
        beta: KL coefficient
        step: Current step (for annealing)

    Returns:
        Tuple of (total_loss, loss_dict)
    """
    # Forward pass
    x_recon, kl = model(ts, xs, key=key)  # type: ignore[operator]

    # Losses
    recon = reconstruction_loss(xs, x_recon)
    kl_weighted = kl_loss(kl, beta=beta, annealing_step=5000, current_step=step)

    total = recon + kl_weighted

    metrics = {
        "loss/total": total,
        "loss/reconstruction": recon,
        "loss/kl": kl,
        "loss/kl_weighted": kl_weighted,
    }

    return total, metrics


@eqx.filter_jit
def train_step(
    model: eqx.Module,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    ts: Array,
    xs: Array,
    *,
    key: PRNGKeyArray,
    step: int = 0,
) -> tuple[eqx.Module, optax.OptState, dict[str, Any]]:
    """
    Single training step for LatentSDE.

    Args:
        model: Current model
        opt_state: Optimizer state
        optimizer: Optax optimizer
        ts: Time points
        xs: Observations
        key: PRNG key
        step: Current step

    Returns:
        Tuple of (updated_model, updated_opt_state, metrics)
    """
    # Compute gradients
    (loss, metrics), grads = eqx.filter_value_and_grad(
        lambda m: latent_sde_loss_fn(m, ts, xs, key=key, step=step),
        has_aux=True,
    )(model)

    # Update parameters
    updates, new_opt_state = optimizer.update(
        grads,
        opt_state,
        eqx.filter(model, eqx.is_array),
    )
    new_model = eqx.apply_updates(model, updates)

    # Add gradient norm to metrics
    grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grad_leaves))
    metrics["grad_norm"] = grad_norm

    return new_model, new_opt_state, metrics


def create_train_state(
    model: eqx.Module,
    optimizer: optax.GradientTransformation,
    key: PRNGKeyArray,
) -> TrainState:
    """
    Initialize training state.

    Args:
        model: Initial model
        optimizer: Optax optimizer
        key: PRNG key

    Returns:
        TrainState
    """
    params = eqx.filter(model, eqx.is_array)
    opt_state = optimizer.init(params)

    return TrainState(
        params=params,
        opt_state=opt_state,
        step=0,
        key=key,
    )


__all__ = [
    # State containers
    "TrainState",
    "ModelPair",
    "TrainMetrics",
    "TrainerConfig",
    # Optimizer creation
    "create_optimizer",
    "create_adam_optimizer",
    # Loss functions
    "reconstruction_loss",
    "kl_loss",
    "sde_trajectory_loss",
    "loss_fn",
    "latent_sde_loss_fn",
    # Training
    "make_step",
    "train_step",
    "create_train_state",
    "Trainer",
]
