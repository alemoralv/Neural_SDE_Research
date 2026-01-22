"""
Neural SDE Implementation
==========================

Core Neural SDE models using Equinox and Diffrax for arbitrage-free market simulation.

The Neural SDE takes the canonical Itô form:

    dξ_t = μ_θ(ξ_t, t) dt + σ_θ(ξ_t, t) dW_t

where:
    - ξ_t ∈ ℝ^d is the latent market factor state (e.g., TIIE levels and spreads)
    - μ_θ: ℝ^d × ℝ → ℝ^d is the **learned drift** ("learned physics")
    - σ_θ: ℝ^d × ℝ → ℝ^{d×m} is the **learned diffusion** ("learned volatility structure")
    - W_t ∈ ℝ^m is standard Brownian motion

This is the **SDE component** of the full architecture from Kidger (2022) eq. (4.4):

    y(0) = ζ_θ(v),                                    # InitialNet (see latent.py)
    dy(t) = μ_θ(t, y(t)) dt + σ_θ(t, y(t)) ∘ dw(t),  # THIS MODULE
    x(t) = α_θ y(t) + β_θ,                            # AffineReadout (see latent.py)

For the full variational/generative model, use LatentSDE which combines:
- InitialNet (ζ_θ): Maps noise v ~ N(0,I) to initial state y(0)
- NeuralSDE (μ_θ, σ_θ): Evolves latent dynamics
- Decoder/AffineReadout (α, β): Projects to observation space

Architecture Principles:
-----------------------
1. **Drift** represents deterministic dynamics: mean-reversion, momentum, fundamental relationships
2. **Diffusion** represents stochastic structure: volatility clustering, leverage effects, correlation
3. **Constraints** (optional) enforce state confinement: positivity, bounded spreads via Friedman-Pinsky

This module provides:
    - `Drift`: Neural network parameterizing the drift coefficient μ_θ
    - `Diffusion`: Neural network parameterizing the diffusion matrix σ_θ
    - `NeuralSDE`: Complete SDE system with Diffrax integration and optional constraints

References:

Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). Neural ordinary differential equations. Advances in Neural Information Processing Systems (NeurIPS), 31.

Elstrodt, J. (2018). Maß- und Integrationstheorie (8. Aufl.). Springer Spektrum.

Friedman, A., & Pinsky, M. A. (1973). Asymptotic behavior of solutions of linear stochastic differential systems. Transactions of the American Mathematical Society, 186, 331–358.

Friz, P. K., & Victoir, N. B. (2010). Multidimensional dimensional stochastic processes as rough paths. Cambridge University Press.

Karatzas, I., & Shreve, S. E. (1991). Brownian motion and stochastic calculus (2nd ed.). Springer.

Kidger, P. (2022). On neural differential equations [Doctoral thesis, University of Oxford]. Oxford University Research Archive.

Kidger, P., Foster, J., Li, X., Oberhauser, H., & Lyons, T. (2021). Neural SDEs as infinite-dimensional GANs. Proceedings of the 38th International Conference on Machine Learning (PMLR), 139, 5453–5463.

Lamberton, D., & Lapeyre, B. (2008). Introduction to stochastic calculus applied to finance (2nd ed.). CRC Press.

Le Gall, J.-F. (2016). Brownian motion, martingales, and stochastic calculus. Springer.

Li, X., Wong, T.-L. L., Chen, R. T. Q., & Duvenaud, D. K. (2020). Scalable gradients and variational inference for stochastic differential equations. Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics (AISTATS), 108, 1994–2004.

Mörters, P., & Peres, Y. (2010). Brownian motion. Cambridge University Press.

Øksendal, B. (2003). Stochastic differential equations: An introduction with applications (6th ed.). Springer.

Protter, P. E. (2005). Stochastic integration and differential equations. Springer.

Revuz, D., & Yor, M. (1999). Continuous martingales and Brownian motion (3rd ed.). Springer.

Schilling, R. L. (2017). Measures, integrals and martingales (2nd ed.). Cambridge University Press.

Schilling, R. L., & Partzsch, L. (2012). Brownian motion: An introduction to stochastic processes. De Gruyter.

Shreve, S. E. (2004). Stochastic calculus for finance II: Continuous-time models. Springer.

Williams, D. (1991). Probability with martingales. Cambridge University Press.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, PRNGKeyArray

from src.config import BROWNIAN_DIM, STATE_DIM, settings


# Import PolytopeConstraints with TYPE_CHECKING to avoid circular imports
if TYPE_CHECKING:
    from src.risk.constraints import PolytopeConstraints


# =============================================================================
# Drift Network
# =============================================================================


class Drift(eqx.Module):
    """
    Neural network parameterizing the drift coefficient μ_θ(ξ, t).

    The drift represents the **learned physics** of the system—the deterministic
    forces governing expected evolution. In financial contexts, this captures:
        - Mean-reversion dynamics (Ornstein-Uhlenbeck tendencies)
        - Term structure evolution (short rates → long rates)
        - Fundamental relationships (TIIE-28 → F-TIIE spreads)

    Architecture:
        Input: [t, ξ] ∈ ℝ^{1+d} (time concatenated with state)
        Output: μ ∈ ℝ^d (drift vector)

    The MLP learns the mapping without imposing parametric assumptions,
    allowing flexible discovery of drift structure from data.

    Attributes:
        mlp: Equinox MLP computing the drift
        state_dim: Dimension of the state space (d)
    """

    mlp: eqx.nn.MLP
    state_dim: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dims: list[int] | None = None,
        activation: str = "silu",
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the drift network.

        Args:
            state_dim: Dimension of the state space ξ ∈ ℝ^d
            hidden_dims: List of hidden layer widths (default from config)
            activation: Activation function name ('silu', 'tanh', 'relu')
            key: JAX PRNG key for parameter initialization

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> drift = Drift(state_dim=4, hidden_dims=[64, 64], key=key)
            >>> t, y = jnp.array(0.5), jnp.ones(4)
            >>> mu = drift(t, y, args=None)  # Shape: (4,)
        """
        if hidden_dims is None:
            hidden_dims = settings.model.hidden_dims

        self.state_dim = state_dim

        # Select activation function
        activation_fns: dict[str, Callable[[Array], Array]] = {
            "silu": jax.nn.silu,
            "tanh": jnp.tanh,
            "relu": jax.nn.relu,
            "gelu": jax.nn.gelu,
        }
        activation_fn = activation_fns.get(activation, jax.nn.silu)

        # MLP: input = [t, y] ∈ ℝ^{1+d}, output = μ ∈ ℝ^d
        self.mlp = eqx.nn.MLP(
            in_size=1 + state_dim,  # time + state
            out_size=state_dim,
            width_size=hidden_dims[0] if len(hidden_dims) == 1 else hidden_dims[0],
            depth=len(hidden_dims),
            activation=activation_fn,
            key=key,
        )

    def __call__(
        self,
        t: Any,
        y: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate drift at state y and time t.

        This method is Diffrax-compatible and follows the signature
        required by `diffrax.ODETerm`.

        Args:
            t: Current time (scalar, can be float or JAX array)
            y: Current state vector ξ_t ∈ ℝ^d
            args: Additional arguments (unused, for Diffrax compatibility)

        Returns:
            Drift vector μ_θ(ξ_t, t) ∈ ℝ^d

        Note:
            The input is formed as [t, y] to allow the network to learn
            time-dependent drift patterns (e.g., seasonality, maturity effects).
        """
        # Concatenate time and state: [t, y] ∈ ℝ^{1+d}
        t_arr = jnp.atleast_1d(jnp.asarray(t))
        x = jnp.concatenate([t_arr, y])
        return self.mlp(x)


# =============================================================================
# Bounded Drift Network (Stable)
# =============================================================================


class BoundedDrift(eqx.Module):
    """
    Neural network with bounded output for stable drift estimation.

    The drift is passed through tanh and scaled by a learnable parameter,
    preventing unbounded exponential growth in simulated paths.

    This addresses the "optimism bug" where unconstrained drift networks
    learn to extrapolate trends infinitely, which is financially unrealistic.

    Architecture:
        Input: [t, ξ] ∈ ℝ^{1+d}
        → MLP → tanh → drift_scale * output
        Output: μ ∈ ℝ^d (bounded to [-drift_scale, +drift_scale])

    Financial Interpretation:
        - Drift is bounded, matching real market physics
        - Large drift_scale allows mean-reversion dynamics
        - Small drift_scale forces near-martingale behavior

    Attributes:
        mlp: Equinox MLP computing the raw drift
        drift_scale: Learnable scaling parameter (initialized to 0.5)
        state_dim: Dimension of the state space (d)
    """

    mlp: eqx.nn.MLP
    drift_scale: Array  # Learnable scalar
    state_dim: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dims: list[int] | None = None,
        activation: str = "silu",
        initial_drift_scale: float = 0.5,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the bounded drift network.

        Args:
            state_dim: Dimension of the state space ξ ∈ ℝ^d
            hidden_dims: List of hidden layer widths (default from config)
            activation: Activation function name ('silu', 'tanh', 'relu')
            initial_drift_scale: Initial value for drift scaling (default: 0.5)
            key: JAX PRNG key for parameter initialization

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> drift = BoundedDrift(state_dim=4, hidden_dims=[64, 64], key=key)
            >>> t, y = jnp.array(0.5), jnp.ones(4)
            >>> mu = drift(t, y, args=None)  # Shape: (4,), bounded
        """
        if hidden_dims is None:
            hidden_dims = settings.model.hidden_dims

        self.state_dim = state_dim

        # Learnable drift scale (allows the model to learn appropriate magnitude)
        self.drift_scale = jnp.array(initial_drift_scale)

        # Select activation function
        activation_fns: dict[str, Callable[[Array], Array]] = {
            "silu": jax.nn.silu,
            "tanh": jnp.tanh,
            "relu": jax.nn.relu,
            "gelu": jax.nn.gelu,
        }
        activation_fn = activation_fns.get(activation, jax.nn.silu)

        # MLP: input = [t, y] ∈ ℝ^{1+d}, output = μ ∈ ℝ^d
        self.mlp = eqx.nn.MLP(
            in_size=1 + state_dim,
            out_size=state_dim,
            width_size=hidden_dims[0] if len(hidden_dims) == 1 else hidden_dims[0],
            depth=len(hidden_dims),
            activation=activation_fn,
            key=key,
        )

    def __call__(
        self,
        t: Any,
        y: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate bounded drift at state y and time t.

        The output is passed through tanh and scaled, ensuring:
            μ ∈ [-drift_scale, +drift_scale]^d

        This prevents the drift from growing linearly with price,
        which would cause exponential explosions in simulated paths.

        Args:
            t: Current time (scalar)
            y: Current state vector ξ_t ∈ ℝ^d
            args: Additional arguments (unused)

        Returns:
            Bounded drift vector μ_θ(ξ_t, t) ∈ ℝ^d
        """
        # Concatenate time and state: [t, y] ∈ ℝ^{1+d}
        t_arr = jnp.atleast_1d(jnp.asarray(t))
        x = jnp.concatenate([t_arr, y])

        # Compute raw drift
        raw_drift = self.mlp(x)

        # Apply tanh to bound to [-1, 1], then scale
        # This prevents unbounded exponential growth
        bounded_drift = jnp.tanh(raw_drift) * self.drift_scale

        return bounded_drift


# =============================================================================
# Attentional Drift Network (SOTA)
# =============================================================================


class AttentionalDrift(eqx.Module):
    """
    Neural network with Self-Attention for the drift coefficient μ_θ(ξ, t).

    This SOTA architecture uses self-attention to capture non-linear regime
    dependencies in the latent state. The attention mechanism allows the drift
    to react to specific "regime" features in the latent space.

    Architecture:
        Input: [t, ξ] ∈ ℝ^{1+d} (time concatenated with state)
        → Linear projection to hidden dim
        → Self-Attention block
        → Output projection to ℝ^d

    Attributes:
        input_proj: Projects input to hidden dimension
        attention: Multi-head self-attention layer
        output_proj: Projects attention output to state dimension
        layer_norm: Layer normalization for stability
        state_dim: Dimension of the state space (d)
        hidden_dim: Hidden dimension for attention
        num_heads: Number of attention heads
    """

    input_proj: eqx.nn.Linear
    query_proj: eqx.nn.Linear
    key_proj: eqx.nn.Linear
    value_proj: eqx.nn.Linear
    output_proj: eqx.nn.Linear
    layer_norm: eqx.nn.LayerNorm
    state_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = 64,
        num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the attentional drift network.

        Args:
            state_dim: Dimension of the state space ξ ∈ ℝ^d
            hidden_dim: Hidden dimension for attention (should be divisible by num_heads)
            num_heads: Number of attention heads
            key: JAX PRNG key for parameter initialization

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> drift = AttentionalDrift(state_dim=4, hidden_dim=64, num_heads=4, key=key)
            >>> t, y = jnp.array(0.5), jnp.ones(4)
            >>> mu = drift(t, y, args=None)  # Shape: (4,)
        """
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Ensure hidden_dim is divisible by num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        key1, key2, key3, key4, key5 = jax.random.split(key, 5)

        # Input projection: [t, y] → hidden
        self.input_proj = eqx.nn.Linear(1 + state_dim, hidden_dim, key=key1)

        # Attention projections (Q, K, V)
        self.query_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=key2)
        self.key_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=key3)
        self.value_proj = eqx.nn.Linear(hidden_dim, hidden_dim, key=key4)

        # Output projection
        self.output_proj = eqx.nn.Linear(hidden_dim, state_dim, key=key5)

        # Layer normalization
        self.layer_norm = eqx.nn.LayerNorm(hidden_dim)

    def __call__(
        self,
        t: Any,
        y: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate attentional drift at state y and time t.

        The self-attention mechanism computes attention scores on the hidden
        representation, allowing the drift to react non-linearly to specific
        "regime" features in the latent space.

        Args:
            t: Current time (scalar)
            y: Current state vector ξ_t ∈ ℝ^d
            args: Additional arguments (unused, for Diffrax compatibility)

        Returns:
            Drift vector μ_θ(ξ_t, t) ∈ ℝ^d
        """
        # Concatenate time and state: [t, y] ∈ ℝ^{1+d}
        t_arr = jnp.atleast_1d(jnp.asarray(t))
        x = jnp.concatenate([t_arr, y])

        # Project to hidden dimension
        h = jax.nn.silu(self.input_proj(x))  # (hidden_dim,)

        # Reshape for multi-head attention
        # Treat hidden_dim as (num_heads, head_dim)
        head_dim = self.hidden_dim // self.num_heads
        h_reshaped = h.reshape(self.num_heads, head_dim)  # (num_heads, head_dim)

        # Compute Q, K, V
        q = self.query_proj(h).reshape(self.num_heads, head_dim)
        k = self.key_proj(h).reshape(self.num_heads, head_dim)
        v = self.value_proj(h).reshape(self.num_heads, head_dim)

        # Scaled dot-product attention (per head)
        scale = jnp.sqrt(jnp.float32(head_dim))
        attn_scores = jnp.sum(q * k, axis=-1, keepdims=True) / scale  # (num_heads, 1)
        attn_weights = jax.nn.softmax(attn_scores, axis=0)  # Softmax over heads
        
        # Weighted sum of values
        attn_output = jnp.sum(attn_weights * v, axis=0)  # (head_dim,)
        
        # Broadcast back to hidden_dim and apply residual
        attn_output_full = jnp.tile(attn_output, self.num_heads)  # (hidden_dim,)
        
        # Residual connection + layer norm
        h_normed = self.layer_norm(h + attn_output_full)

        # Output projection
        return self.output_proj(h_normed)


# =============================================================================
# Regime-Aware Drift Network (Continuous HMM)
# =============================================================================


class RegimeAwareDrift(eqx.Module):
    """
    Regime-Aware Drift using eqx.nn.MultiheadAttention for "Soft Regime Switching".

    This architecture acts like a Continuous HMM, capable of switching between
    "Bull", "Bear", and "Mean-Reverting" dynamics based on context.

    The key innovation is using proper Multi-Head Self-Attention over the
    latent state features, allowing the drift to dynamically alter its physics
    based on detected market regimes.

    Architecture:
        Input: [t, ξ] ∈ ℝ^{1+d}
        → Token embedding (each feature becomes a token)
        → eqx.nn.MultiheadAttention (self-attention over tokens)
        → Pooled output + Output projection → μ ∈ ℝ^d

    The attention mechanism learns to:
    - Detect regime features (volatility clustering, trend strength)
    - Weight feature contributions dynamically
    - Switch between drift behaviors based on context

    Attributes:
        token_embed: Embeds each input feature as a token
        attention: Equinox MultiheadAttention module
        output_proj: Projects attention output to drift
        layer_norm_pre: Pre-attention layer normalization
        layer_norm_post: Post-attention layer normalization
        state_dim: Dimension of state space
        num_heads: Number of attention heads
        embed_dim: Token embedding dimension
    """

    token_embed: eqx.nn.Linear
    attention: eqx.nn.MultiheadAttention
    output_proj: eqx.nn.Linear
    ffn_up: eqx.nn.Linear
    ffn_down: eqx.nn.Linear
    layer_norm_pre: eqx.nn.LayerNorm
    layer_norm_post: eqx.nn.LayerNorm
    state_dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    embed_dim: int = eqx.field(static=True)
    num_tokens: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        embed_dim: int = 32,
        num_heads: int = 4,
        ffn_dim: int = 64,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the Regime-Aware Drift network.

        Args:
            state_dim: Dimension of the state space ξ ∈ ℝ^d
            embed_dim: Embedding dimension for each token (must be divisible by num_heads)
            num_heads: Number of attention heads
            ffn_dim: Hidden dimension for feed-forward network
            key: JAX PRNG key for parameter initialization

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> drift = RegimeAwareDrift(state_dim=4, embed_dim=32, num_heads=4, key=key)
            >>> t, y = jnp.array(0.5), jnp.ones(4)
            >>> mu = drift(t, y, args=None)  # Shape: (4,)
        """
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_tokens = 1 + state_dim  # time + each state dimension

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        keys = jax.random.split(key, 6)

        # Each input feature becomes a token: (1+d) tokens of embed_dim
        # We expand each scalar to embed_dim dimensions
        self.token_embed = eqx.nn.Linear(1, embed_dim, key=keys[0])

        # Multi-head self-attention using Equinox
        self.attention = eqx.nn.MultiheadAttention(
            num_heads=num_heads,
            query_size=embed_dim,
            key_size=embed_dim,
            value_size=embed_dim,
            output_size=embed_dim,
            key=keys[1],
        )

        # Feed-forward network for expressiveness
        self.ffn_up = eqx.nn.Linear(embed_dim, ffn_dim, key=keys[2])
        self.ffn_down = eqx.nn.Linear(ffn_dim, embed_dim, key=keys[3])

        # Output projection: pooled attention → drift
        self.output_proj = eqx.nn.Linear(embed_dim, state_dim, key=keys[4])

        # Layer normalization
        self.layer_norm_pre = eqx.nn.LayerNorm(embed_dim)
        self.layer_norm_post = eqx.nn.LayerNorm(embed_dim)

    def __call__(
        self,
        t: Any,
        y: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate regime-aware drift at state y and time t.

        The self-attention over tokens enables "soft regime switching":
        - Different heads can specialize in detecting Bull/Bear/Mean-Reversion
        - Attention weights dynamically adjust based on market context
        - The drift can express different physics for different regimes

        Args:
            t: Current time (scalar)
            y: Current state vector ξ_t ∈ ℝ^d
            args: Additional arguments (unused)

        Returns:
            Drift vector μ_θ(ξ_t, t) ∈ ℝ^d with regime-aware dynamics
        """
        # Create input: [t, y_1, y_2, ..., y_d]
        t_arr = jnp.atleast_1d(jnp.asarray(t))
        inputs = jnp.concatenate([t_arr, y])  # (1+d,)

        # Embed each scalar feature as a token: (1+d, embed_dim)
        tokens = jax.vmap(lambda x: self.token_embed(jnp.atleast_1d(x)))(inputs)

        # Pre-normalization (Pre-LN Transformer style)
        tokens_normed = jax.vmap(self.layer_norm_pre)(tokens)

        # Self-attention: each token attends to all tokens
        # Query, Key, Value are all the same (self-attention)
        attn_output = self.attention(
            query=tokens_normed,
            key_=tokens_normed,
            value=tokens_normed,
        )  # (1+d, embed_dim)

        # Residual connection
        tokens = tokens + attn_output

        # Feed-forward network with residual
        tokens_ffn = jax.vmap(self.layer_norm_post)(tokens)
        tokens_ffn = jax.vmap(lambda x: self.ffn_down(jax.nn.silu(self.ffn_up(x))))(tokens_ffn)
        tokens = tokens + tokens_ffn

        # Pool tokens: mean pooling over all tokens
        pooled = jnp.mean(tokens, axis=0)  # (embed_dim,)

        # Output projection to drift
        drift = self.output_proj(pooled)  # (state_dim,)

        return drift


# =============================================================================
# Diffusion Network
# =============================================================================


class Diffusion(eqx.Module):
    """
    Neural network parameterizing the diffusion coefficient σ_θ(ξ, t).

    The diffusion represents the **learned volatility structure**—the stochastic
    forces governing uncertainty and risk. In financial contexts, this captures:
        - State-dependent volatility (leverage effect, smile dynamics)
        - Time-varying volatility (term structure of vol)
        - Correlation structure between factors

    Architecture:
        Input: [t, ξ] ∈ ℝ^{1+d}
        Output: σ ∈ ℝ^{d×m} (diffusion matrix) or ℝ^d (diagonal)

    NUCLEAR FIX - Variance Floor Architecture:
        The output is: σ = BASE_VOLATILITY + softplus(network_output)
        
        This provides a HARD MATHEMATICAL FLOOR that:
        1. Cannot be learned away (it's additive, not multiplicative)
        2. Guarantees σ >= BASE_VOLATILITY always
        3. Prevents diffusion collapse no matter what the network learns
        
        For log-price dynamics:
        - BASE_VOLATILITY = 0.15 corresponds to ~15% annual volatility floor
        - The network can only ADD to this, never reduce below it

    Attributes:
        mlp: Equinox MLP computing raw diffusion adjustments
        state_dim: Dimension of the state space (d)
        noise_dim: Dimension of Brownian motion (m)
        noise_type: Structure of noise ('scalar', 'diagonal', 'general')
        base_volatility: HARD floor for volatility (cannot be learned away)
    """

    mlp: eqx.nn.MLP
    state_dim: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)
    noise_type: str = eqx.field(static=True)
    base_volatility: float = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        noise_dim: int = BROWNIAN_DIM,
        hidden_dims: list[int] | None = None,
        noise_type: Literal["scalar", "diagonal", "general"] = "diagonal",
        base_volatility: float = 0.15,
        min_diffusion: float = 0.01,  # Kept for API compatibility, but base_volatility is primary
        vol_scale: float = 0.2,       # Kept for API compatibility
        activation: str = "tanh",
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the diffusion network with HARD volatility floor.

        Args:
            state_dim: Dimension of the state space (d)
            noise_dim: Dimension of Brownian motion (m)
            hidden_dims: Hidden layer widths (default from config)
            noise_type: Type of noise structure:
                - 'scalar': Single coefficient broadcast to all dimensions
                - 'diagonal': Independent volatility per state dimension
                - 'general': Full d×m diffusion matrix
            base_volatility: HARD FLOOR for volatility (15% annual = 0.15).
                This is ADDED to the network output and cannot be learned away.
            min_diffusion: DEPRECATED - use base_volatility instead
            vol_scale: DEPRECATED - use base_volatility instead
            activation: Activation function name ('tanh' recommended)
            key: JAX PRNG key

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> diffusion = Diffusion(state_dim=4, noise_dim=4, base_volatility=0.15, key=key)
            >>> t, y = jnp.array(0.5), jnp.ones(4)
            >>> sigma = diffusion(t, y, args=None)  # Shape: (4,), all values >= 0.15
        """
        if hidden_dims is None:
            hidden_dims = settings.model.hidden_dims

        self.state_dim = state_dim
        self.noise_dim = noise_dim
        self.noise_type = noise_type
        # Use base_volatility as the primary floor, fallback to min_diffusion for old API
        self.base_volatility = max(base_volatility, min_diffusion)

        # Determine output dimension based on noise structure
        if noise_type == "scalar":
            out_size = 1
        elif noise_type == "diagonal":
            out_size = state_dim
        else:  # general
            out_size = state_dim * noise_dim

        activation_fns: dict[str, Callable[[Array], Array]] = {
            "silu": jax.nn.silu,
            "tanh": jnp.tanh,
            "relu": jax.nn.relu,
            "gelu": jax.nn.gelu,
        }
        activation_fn = activation_fns.get(activation, jnp.tanh)

        # MLP: input = [t, y], output = raw diffusion adjustments
        key1, key2 = jax.random.split(key)
        
        self.mlp = eqx.nn.MLP(
            in_size=1 + state_dim,
            out_size=out_size,
            width_size=hidden_dims[0] if len(hidden_dims) == 1 else hidden_dims[0],
            depth=len(hidden_dims),
            activation=activation_fn,
            key=key1,
        )
        
        # NUCLEAR FIX: Initialize output layer bias to POSITIVE values
        # This ensures the network starts with HIGH volatility, not zero
        # The bias is set to 0.5, so softplus(0.5) ≈ 0.97, ensuring high initial vol
        positive_bias = jnp.ones(out_size) * 0.5
        self.mlp = eqx.tree_at(
            lambda net: net.layers[-1].bias,
            self.mlp,
            positive_bias,
        )

    def __call__(
        self,
        t: Any,
        y: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate diffusion at state y and time t.

        NUCLEAR FIX FORMULA:
            σ(t, y) = BASE_VOLATILITY + softplus(network(t, y))
        
        This guarantees:
            - σ >= BASE_VOLATILITY always (hard mathematical floor)
            - Network can only ADD volatility, never remove the floor
            - No diffusion collapse possible

        Args:
            t: Current time (scalar, can be float or JAX array)
            y: Current state vector ξ_t ∈ ℝ^d
            args: Additional arguments (unused, for Diffrax compatibility)

        Returns:
            Diffusion coefficient σ_θ(ξ_t, t):
                - Shape (d,) for diagonal/scalar noise
                - Shape (d, m) for general noise
                - All values >= base_volatility (guaranteed)
        """
        # Concatenate time and state
        t_arr = jnp.atleast_1d(jnp.asarray(t))
        x = jnp.concatenate([t_arr, y])

        # Forward through MLP to get adjustment
        raw_adjustment = self.mlp(x)

        # NUCLEAR FIX: σ = BASE_VOL + softplus(adjustment)
        # This provides:
        #   - base_volatility: HARD FLOOR that cannot be learned away
        #   - softplus(adjustment): smooth, positive learned component
        # 
        # Mathematical guarantee: σ >= base_volatility ALWAYS
        # The network can only ADD to the floor, never reduce below it
        sigma = self.base_volatility + jax.nn.softplus(raw_adjustment)

        # Reshape based on noise structure
        if self.noise_type == "scalar":
            # Broadcast single value to all state dimensions
            return jnp.full((self.state_dim,), sigma[0])
        elif self.noise_type == "diagonal":
            # Independent volatility per dimension
            return sigma
        else:  # general
            # Full diffusion matrix
            return sigma.reshape(self.state_dim, self.noise_dim)


# =============================================================================
# Neural SDE System with Optional Constraints
# =============================================================================


class NeuralSDE(eqx.Module):
    """
    Complete Neural SDE system with optional Friedman-Pinsky polytope constraints.

    This class combines:
        - Drift network μ_θ: learned deterministic dynamics
        - Diffusion network σ_θ: learned stochastic structure
        - Constraints (optional): Friedman-Pinsky polytope for state confinement

    into a Diffrax-compatible system that can be solved numerically while
    ensuring the state remains within economically meaningful bounds.

    Mathematical Form:
        Without constraints:
            dξ_t = μ_θ(ξ_t, t) dt + σ_θ(ξ_t, t) dW_t

        With constraints (P = {x | Ax ≤ b}):
            dξ_t = μ̃(ξ_t, t) dt + σ̃(ξ_t, t) dW_t

        where:
            μ̃ = μ_θ + λ·φ(d(ξ))·∇d(ξ)  (drift pushed inward near boundary)
            σ̃ = P_tangent(σ_θ) + tanh(β·d(ξ))·P_normal(σ_θ)  (diffusion damped)

    Attributes:
        drift_net: Drift network μ_θ
        diffusion_net: Diffusion network σ_θ
        constraints: Optional PolytopeConstraints for state confinement
        state_dim: Dimension of state space
        noise_dim: Dimension of Brownian motion
        noise_type: Structure of diffusion ('scalar', 'diagonal', 'general')

    Example:
        >>> from src.risk import make_tiie_constraints
        >>> key = jax.random.PRNGKey(0)
        >>> constraints = make_tiie_constraints(state_dim=4)
        >>> model = NeuralSDE(state_dim=4, constraints=constraints, key=key)
        >>> ts = jnp.linspace(0, 1, 101)
        >>> x0 = jnp.array([0.11, 0.10, 0.09, 0.08])
        >>> paths = model(ts, x0, key=jax.random.PRNGKey(1))
        >>> # Paths will stay within the polytope!
    """

    drift_net: Drift
    diffusion_net: Diffusion
    constraints: PolytopeConstraints | None  # Optional Friedman-Pinsky constraints
    state_dim: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)
    noise_type: str = eqx.field(static=True)
    _has_constraints: bool = eqx.field(static=True)  # Static flag for JIT

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        noise_dim: int = BROWNIAN_DIM,
        hidden_dims: list[int] | None = None,
        noise_type: Literal["scalar", "diagonal", "general"] = "diagonal",
        base_volatility: float = 0.15,
        min_diffusion: float = 0.01,  # Kept for API compatibility
        vol_scale: float = 0.2,        # Kept for API compatibility
        activation: str = "tanh",
        constraints: PolytopeConstraints | None = None,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the Neural SDE system.

        Args:
            state_dim: Dimension of state space (d)
            noise_dim: Dimension of Brownian motion (m)
            hidden_dims: Hidden layer widths for both networks
            noise_type: Noise structure ('scalar', 'diagonal', 'general')
            base_volatility: HARD FLOOR for volatility (15% annual = 0.15).
                This is ADDED to the network output and cannot be learned away.
                Guarantees σ >= base_volatility always.
            min_diffusion: DEPRECATED - use base_volatility instead
            vol_scale: DEPRECATED - use base_volatility instead
            activation: Activation function for MLPs ('tanh' recommended for bounded output)
            constraints: Optional PolytopeConstraints for state confinement
                         If provided, drift and diffusion will be constrained
                         to keep the SDE solution within the polytope
            key: JAX PRNG key

        Example:
            >>> # Without constraints (stock data)
            >>> model = NeuralSDE(state_dim=4, base_volatility=0.15, key=key)

            >>> # With TIIE constraints
            >>> from src.risk import make_tiie_constraints
            >>> constraints = make_tiie_constraints(state_dim=4)
            >>> model = NeuralSDE(state_dim=4, constraints=constraints, key=key)
        """
        self.state_dim = state_dim
        self.noise_dim = noise_dim
        self.noise_type = noise_type
        self.constraints = constraints
        self._has_constraints = constraints is not None

        key_drift, key_diffusion = jax.random.split(key)

        self.drift_net = Drift(
            state_dim=state_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            key=key_drift,
        )

        self.diffusion_net = Diffusion(
            state_dim=state_dim,
            noise_dim=noise_dim,
            hidden_dims=hidden_dims,
            noise_type=noise_type,
            base_volatility=base_volatility,
            min_diffusion=min_diffusion,
            vol_scale=vol_scale,
            activation=activation,
            key=key_diffusion,
        )

    def get_terms(
        self,
        bm: diffrax.AbstractBrownianPath,
    ) -> diffrax.MultiTerm:
        """
        Get Diffrax terms for this SDE system.

        This is the core method for Diffrax integration. It returns a
        `MultiTerm` combining:
            - `ODETerm` for the drift (deterministic part)
            - `ControlTerm` for the diffusion (stochastic part)

        If constraints are provided, the drift and diffusion are wrapped
        to apply Friedman-Pinsky boundary behavior automatically.

        Args:
            bm: Brownian motion path (e.g., `diffrax.VirtualBrownianTree`)

        Returns:
            `diffrax.MultiTerm` ready for `diffrax.diffeqsolve`

        Example:
            >>> model = NeuralSDE(state_dim=4, key=jax.random.PRNGKey(0))
            >>> bm = diffrax.VirtualBrownianTree(
            ...     t0=0.0, t1=1.0, tol=1e-3, shape=(4,),
            ...     key=jax.random.PRNGKey(1)
            ... )
            >>> terms = model.get_terms(bm)
            >>> # Use with diffrax.diffeqsolve(terms, solver, ...)
        """
        # Create drift term with optional constraints
        if self._has_constraints and self.constraints is not None:
            # Constrained drift: μ̃(y) = constraints.constrain_drift(μ(y), y)
            def constrained_drift(t: Any, y: Any, args: Any) -> Array:
                raw_drift = self.drift_net(t, y, args)
                return self.constraints.constrain_drift(raw_drift, y)  # type: ignore[union-attr]

            drift_term = diffrax.ODETerm(constrained_drift)
        else:
            # Unconstrained drift
            drift_term = diffrax.ODETerm(self.drift_net)

        # Create diffusion term with optional constraints and Lineax wrapping
        if self._has_constraints and self.constraints is not None:
            # Constrained diffusion with Lineax operator
            def constrained_diffusion_with_lineax(
                t: Any,
                y: Any,
                args: Any,
            ) -> Any:
                """Apply constraints and wrap in Lineax operator."""
                raw_sigma = self.diffusion_net(t, y, args)
                constrained_sigma = self.constraints.constrain_diffusion(raw_sigma, y)  # type: ignore[union-attr]
                return self._wrap_diffusion(constrained_sigma)

            diffusion_term = diffrax.ControlTerm(constrained_diffusion_with_lineax, bm)
        else:
            # Unconstrained diffusion with Lineax operator
            def diffusion_with_lineax(
                t: Any,
                y: Any,
                args: Any,
            ) -> Any:
                """Wrap diffusion output in appropriate Lineax operator."""
                sigma = self.diffusion_net(t, y, args)
                return self._wrap_diffusion(sigma)

            diffusion_term = diffrax.ControlTerm(diffusion_with_lineax, bm)

        return diffrax.MultiTerm(drift_term, diffusion_term)

    def _wrap_diffusion(
        self,
        sigma: Array,
    ) -> lx.AbstractLinearOperator | Array:
        """
        Wrap diffusion output in appropriate Lineax operator.

        Diffrax 0.7.0+ requires `ControlTerm` to return a linear operator
        for structured noise (diagonal/scalar). This enables efficient
        matrix-vector products without forming dense matrices.

        Args:
            sigma: Raw diffusion output from network

        Returns:
            Lineax operator (diagonal/scalar) or raw matrix (general)
        """
        if self.noise_type in ("scalar", "diagonal"):
            return lx.DiagonalLinearOperator(sigma)
        else:
            return lx.MatrixLinearOperator(sigma)

    def __call__(
        self,
        ts: Array,
        x0: Array,
        *,
        key: PRNGKeyArray,
        solver: diffrax.AbstractSolver | None = None,
        dt: float | None = None,
    ) -> Array:
        """
        Solve the SDE and return solution at specified times.

        Args:
            ts: Time points for output (shape: (T,))
            x0: Initial condition ξ_0 ∈ ℝ^d
            key: PRNG key for Brownian motion sampling
            solver: Diffrax SDE solver (default: Euler-Maruyama)
            dt: Integration step size (default from config)

        Returns:
            Solution path at times ts, shape (T, d)

        Example:
            >>> model = NeuralSDE(state_dim=4, key=jax.random.PRNGKey(0))
            >>> ts = jnp.linspace(0, 1, 101)
            >>> x0 = jnp.array([0.1, 0.1, 0.05, 0.05])
            >>> path = model(ts, x0, key=jax.random.PRNGKey(1))
            >>> assert path.shape == (101, 4)
        """
        if solver is None:
            solver = diffrax.Euler()
        if dt is None:
            dt = settings.model.dt_solver

        # Create Brownian motion
        bm = diffrax.VirtualBrownianTree(
            t0=ts[0],
            t1=ts[-1],
            tol=dt / 2,
            shape=(self.noise_dim,),
            key=key,
        )

        # Get SDE terms (with constraints applied if configured)
        terms = self.get_terms(bm)

        # Solve
        saveat = diffrax.SaveAt(ts=ts)
        solution = diffrax.diffeqsolve(
            terms,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=dt,
            y0=x0,
            saveat=saveat,
            max_steps=16**4,
        )

        return solution.ys  # type: ignore[no-any-return]

    def sample_paths(
        self,
        ts: Array,
        x0: Array,
        num_samples: int,
        *,
        key: PRNGKeyArray,
        solver: diffrax.AbstractSolver | None = None,
    ) -> Array:
        """
        Generate multiple sample paths from the SDE.

        Uses `jax.vmap` for efficient parallel path generation.

        Args:
            ts: Time points (shape: T)
            x0: Initial condition ξ_0
            num_samples: Number of paths to generate (N)
            key: PRNG key (will be split for each path)
            solver: Diffrax solver

        Returns:
            Batch of paths, shape (N, T, d)

        Example:
            >>> model = NeuralSDE(state_dim=4, key=jax.random.PRNGKey(0))
            >>> ts = jnp.linspace(0, 1, 101)
            >>> x0 = jnp.zeros(4)
            >>> paths = model.sample_paths(ts, x0, num_samples=1000,
            ...                            key=jax.random.PRNGKey(1))
            >>> assert paths.shape == (1000, 101, 4)
        """
        keys = jax.random.split(key, num_samples)
        return jax.vmap(lambda k: self(ts, x0, key=k, solver=solver))(keys)

    @property
    def is_constrained(self) -> bool:
        """Check if this SDE has polytope constraints."""
        return self._has_constraints

    def get_diffusion_stats(
        self,
        x0: Array,
        key: PRNGKeyArray,
        num_test_points: int = 100,
    ) -> dict[str, float]:
        """
        Compute diffusion statistics to verify non-zero volatility.
        
        This is a SANITY CHECK to ensure the diffusion term is active.
        If mean_sigma ≈ base_volatility and std_sigma ≈ 0, the diffusion
        network is not contributing (but the floor is still active).
        
        Args:
            x0: Reference state for testing
            key: PRNG key for test points
            num_test_points: Number of random states to test
            
        Returns:
            Dictionary with diffusion statistics
        """
        # Generate random test states around x0
        key1, key2 = jax.random.split(key)
        test_states = x0 + 0.1 * jax.random.normal(key1, (num_test_points, self.state_dim))
        test_times = jax.random.uniform(key2, (num_test_points,))
        
        # Evaluate diffusion at each test point
        sigmas = jax.vmap(lambda t, y: self.diffusion_net(t, y, None))(test_times, test_states)
        
        # Compute statistics
        mean_sigma = float(jnp.mean(sigmas))
        std_sigma = float(jnp.std(sigmas))
        min_sigma = float(jnp.min(sigmas))
        max_sigma = float(jnp.max(sigmas))
        
        return {
            "mean_sigma": mean_sigma,
            "std_sigma": std_sigma,
            "min_sigma": min_sigma,
            "max_sigma": max_sigma,
            "base_volatility": self.diffusion_net.base_volatility,
            "is_active": min_sigma >= self.diffusion_net.base_volatility * 0.99,
        }

    def verify_stochasticity(
        self,
        ts: Array,
        x0: Array,
        num_paths: int = 10,
        *,
        key: PRNGKeyArray,
    ) -> dict[str, float]:
        """
        Verify that the SDE is actually stochastic (not collapsed to ODE).
        
        Generates multiple paths and checks if they diverge (as they should
        for a genuine SDE with non-zero diffusion).
        
        Args:
            ts: Time grid
            x0: Initial condition
            num_paths: Number of paths to compare
            key: PRNG key
            
        Returns:
            Dictionary with stochasticity verification results
        """
        # Generate paths
        paths = self.sample_paths(ts, x0, num_paths, key=key)  # (N, T, d)
        
        # Compute path-wise statistics
        terminal_states = paths[:, -1, 0]  # Terminal values of first dimension
        
        mean_terminal = float(jnp.mean(terminal_states))
        std_terminal = float(jnp.std(terminal_states))
        
        # Compute realized volatility from path differences
        path_diffs = jnp.diff(paths[:, :, 0], axis=1)  # (N, T-1)
        realized_vol = float(jnp.std(path_diffs))
        
        # Check if paths actually diverge
        is_stochastic = std_terminal > 1e-6
        
        return {
            "mean_terminal": mean_terminal,
            "std_terminal": std_terminal,
            "realized_vol": realized_vol,
            "is_stochastic": is_stochastic,
            "num_paths": num_paths,
        }


# =============================================================================
# Factory Functions
# =============================================================================


def create_constrained_sde(
    state_dim: int = STATE_DIM,
    noise_dim: int = BROWNIAN_DIM,
    hidden_dims: list[int] | None = None,
    noise_type: Literal["scalar", "diagonal", "general"] = "diagonal",
    rate_floor: float = 0.001,
    rate_ceiling: float = 0.50,
    spread_bound: float = 0.05,
    *,
    key: PRNGKeyArray,
) -> NeuralSDE:
    """
    Create a NeuralSDE with TIIE-specific polytope constraints.

    Convenience factory that creates both the SDE and appropriate
    TIIE market constraints in one call.

    Args:
        state_dim: Dimension of state space
        noise_dim: Dimension of Brownian motion
        hidden_dims: Hidden layer widths
        noise_type: Noise structure
        rate_floor: Minimum rate (positivity constraint)
        rate_ceiling: Maximum rate cap
        spread_bound: Maximum |TIIE-28 - F-TIIE| spread
        key: JAX PRNG key

    Returns:
        NeuralSDE with TIIE constraints configured

    Example:
        >>> model = create_constrained_sde(state_dim=4, key=jax.random.PRNGKey(0))
        >>> x0 = jnp.array([0.11, 0.10, 0.09, 0.08])
        >>> paths = model(jnp.linspace(0, 1, 100), x0, key=jax.random.PRNGKey(1))
    """
    # Import here to avoid circular import at module load time
    from src.risk.constraints import make_tiie_constraints

    constraints = make_tiie_constraints(
        state_dim=state_dim,
        rate_floor=rate_floor,
        rate_ceiling=rate_ceiling,
        spread_bound=spread_bound,
    )

    return NeuralSDE(
        state_dim=state_dim,
        noise_dim=noise_dim,
        hidden_dims=hidden_dims,
        noise_type=noise_type,
        constraints=constraints,
        key=key,
    )


# =============================================================================
# Legacy Aliases (for backward compatibility)
# =============================================================================

# Aliases matching the existing codebase
DriftNetwork = Drift
BoundedDriftNetwork = BoundedDrift
DiffusionNetwork = Diffusion
AttentionalDriftNetwork = AttentionalDrift
RegimeAwareDriftNetwork = RegimeAwareDrift


__all__ = [
    # Primary exports
    "Drift",
    "BoundedDrift",  # Stable: tanh-bounded drift for financial physics
    "AttentionalDrift",  # SOTA: Self-attention drift
    "RegimeAwareDrift",  # SOTA: Continuous HMM / Regime switching
    "Diffusion",
    "NeuralSDE",
    # Factory functions
    "create_constrained_sde",
    # Legacy aliases
    "DriftNetwork",
    "BoundedDriftNetwork",
    "AttentionalDriftNetwork",
    "RegimeAwareDriftNetwork",
    "DiffusionNetwork",
]
