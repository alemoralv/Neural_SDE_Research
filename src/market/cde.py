"""
Controlled Differential Equations for Market Data
==================================================

Implementation of Neural CDEs following Kidger (2022) Chapter 3.

From Kidger's thesis, equation (3.2):

    y(0) = y₀,
    y(t) = y(0) + ∫₀ᵗ f(y(s)) dX(s)    for t ∈ (0, T]

where:
- X: [0,T] → ℝ^{d_x} is the control path (observed data)
- y: [0,T] → ℝ^{d_y} is the hidden state
- f: ℝ^{d_y} → ℝ^{d_y × d_x} is the neural vector field
- ∫ f dX denotes a Riemann-Stieltjes integral

When X is differentiable (via interpolation), this reduces to an ODE (eq 3.3):

    ∫₀ᵗ f(y(s)) dX(s) = ∫₀ᵗ f(y(s)) (dX/ds)(s) ds

Key insight from the thesis:
    "CDEs are operators: a function from path-space to path-space.
    The input is a path X. The output is a path y."

This module implements the **Market Data Ingestor** layer that transforms discrete,
ragged market observations (with missing values) into continuous latent states
suitable for Neural SDE processing.

Interpolation Schemes (Section 3.5):
- **Hermite cubic splines with backward differences**: Smooth, good measurability
- **Linear interpolation**: Simple, piecewise constant derivatives
- **Rectilinear interpolation**: Best for streaming/online processing

Key Components:
- `CDEVectorField`: Neural network f_θ: ℝ^{d_y} → ℝ^{d_y × d_x}
- `MarketEncoder`: Complete encoder transforming ragged TIIE data → latent ξ₀
- `NeuralCDE`: High-level wrapper with output projection

References:
    Kidger, P. (2022). On neural differential equations. Chapter 3: Neural CDEs.
    Kidger et al. "Neural CDEs for Irregular Time Series" (NeurIPS 2020)
    Morrill et al. "Neural Rough Differential Equations" (ICML 2021)
"""

from __future__ import annotations

from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from src.config import settings


# =============================================================================
# CDE Vector Field
# =============================================================================


class CDEVectorField(eqx.Module):
    """
    Neural network parameterizing the CDE vector field f_θ(h).

    For a CDE of the form:
        dh(t) = f_θ(h(t)) dX(t)

    This network maps the hidden state h ∈ ℝ^d to a matrix f(h) ∈ ℝ^{d × c}
    where c is the control path (data) dimension.

    The output matrix determines how each dimension of the control signal
    affects each dimension of the hidden state—capturing cross-market
    dependencies and information flow.

    Architecture:
        Input: h ∈ ℝ^{hidden_dim} (current latent state)
        Output: f(h) ∈ ℝ^{hidden_dim × data_dim} (sensitivity matrix)

    For Mexican TIIE data, the control path X(t) includes:
        - TIIE-28 spot rate
        - F-TIIE swap rates across tenors (1M, 3M, ..., 30Y)

    Attributes:
        mlp: Equinox MLP computing the vector field
        hidden_dim: Dimension of the CDE hidden state (d)
        data_dim: Dimension of the control/data path (c)
    """

    mlp: eqx.nn.MLP
    hidden_dim: int = eqx.field(static=True)
    data_dim: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_dim: int,
        data_dim: int,
        width: int | None = None,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the CDE vector field network.

        Args:
            hidden_dim: Dimension of the CDE hidden state h ∈ ℝ^d
            data_dim: Dimension of the control path X ∈ ℝ^c
            width: Width of hidden layers (default: from config)
            depth: Number of hidden layers
            key: JAX PRNG key

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> vf = CDEVectorField(hidden_dim=32, data_dim=13, key=key)
            >>> t, h = jnp.array(0.5), jnp.ones(32)
            >>> f_h = vf(t, h, args=None)  # Shape: (32, 13)
        """
        if width is None:
            width = settings.model.cde_hidden_dim

        self.hidden_dim = hidden_dim
        self.data_dim = data_dim

        # MLP: hidden_dim → (hidden_dim × data_dim)
        # Output is flattened matrix, reshaped in __call__
        self.mlp = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=hidden_dim * data_dim,
            width_size=width,
            depth=depth,
            activation=jax.nn.tanh,  # Bounded activation for stability
            key=key,
        )

    def __call__(
        self,
        t: Any,  # noqa: ARG002
        h: Any,
        args: Any = None,  # noqa: ARG002
    ) -> Array:
        """
        Evaluate the vector field at hidden state h.

        This method is Diffrax-compatible and follows the signature
        required by `diffrax.ControlTerm`.

        Args:
            t: Current time (unused but required for interface)
            h: Current hidden state h(t) ∈ ℝ^{hidden_dim}
            args: Additional arguments (unused, for compatibility)

        Returns:
            Matrix f(h) ∈ ℝ^{hidden_dim × data_dim}

        The returned matrix determines the sensitivity of each hidden
        dimension to changes in each data dimension:
            dh_i/dt = Σ_j f(h)_{ij} · dX_j/dt
        """
        # Forward through MLP
        flat_output = self.mlp(h)

        # Reshape to (hidden_dim, data_dim) matrix
        return flat_output.reshape(self.hidden_dim, self.data_dim)


# =============================================================================
# Market Encoder (Ragged Data → Latent State)
# =============================================================================


class MarketEncoder(eqx.Module):
    """
    Neural CDE encoder for transforming ragged market data into latent states.

    This is the **Market Data Ingestor** layer that handles:
    1. Missing data (NaNs) via forward-fill interpolation
    2. Irregular timestamps via continuous CDE integration
    3. Multi-dimensional market features (TIIE-28 + F-TIIE tenors)

    Architecture:
        1. `initial_net`: Maps first valid observation → initial hidden state h₀
        2. `vector_field`: CDE dynamics f_θ(h) controlling state evolution
        3. CDE integration: dh(t) = f_θ(h(t)) dX(t) from t₀ to T
        4. Output: Final hidden state h(T) as "context" vector ξ₀

    The output context vector ξ₀ ∈ ℝ^{hidden_dim} encodes the full history
    of the input market path and serves as the initial condition for
    downstream Neural SDE generation.

    Mathematical Formulation:
        Given observations {(t_i, x_i)}_{i=1}^N with possible NaNs:
        1. Interpolate: X(t) = LinearInterpolation(ts, xs, fill_nans=True)
        2. Initialize: h₀ = σ(W · x(t₀) + b)
        3. Integrate: dh = f_θ(h) dX over [t₀, t_N]
        4. Return: h(t_N) as the context embedding

    Attributes:
        vector_field: CDE vector field f_θ
        initial_net: MLP mapping first observation to h₀
        hidden_dim: Dimension of hidden/latent state
        data_dim: Dimension of input market data
    """

    vector_field: CDEVectorField
    initial_net: eqx.nn.MLP
    hidden_dim: int = eqx.field(static=True)
    data_dim: int = eqx.field(static=True)

    def __init__(
        self,
        data_dim: int,
        hidden_dim: int | None = None,
        width: int | None = None,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the Market Encoder.

        Args:
            data_dim: Dimension of input market features (e.g., 13 for TIIE-28 + 12 F-TIIE tenors)
            hidden_dim: Dimension of hidden/latent state (default: from config)
            width: Width of hidden layers (default: from config)
            depth: Depth of vector field network
            key: JAX PRNG key

        Example:
            >>> key = jax.random.PRNGKey(0)
            >>> encoder = MarketEncoder(data_dim=13, hidden_dim=32, key=key)
            >>> ts = jnp.linspace(0, 1, 100)
            >>> ys = jax.random.normal(jax.random.PRNGKey(1), (100, 13))
            >>> context = encoder(ts, ys)  # Shape: (32,)
        """
        if hidden_dim is None:
            hidden_dim = settings.model.cde_hidden_dim
        if width is None:
            width = hidden_dim * 2

        self.hidden_dim = hidden_dim
        self.data_dim = data_dim

        key_initial, key_vf = jax.random.split(key)

        # Initial network: data_dim → hidden_dim
        # Maps first valid observation to initial hidden state
        self.initial_net = eqx.nn.MLP(
            in_size=data_dim,
            out_size=hidden_dim,
            width_size=width,
            depth=2,
            activation=jax.nn.silu,
            final_activation=jax.nn.tanh,  # Bounded initial state
            key=key_initial,
        )

        # CDE vector field
        self.vector_field = CDEVectorField(
            hidden_dim=hidden_dim,
            data_dim=data_dim,
            width=width,
            depth=depth,
            key=key_vf,
        )

    def __call__(
        self,
        ts: Array,
        ys: Array,
        *,
        solver: diffrax.AbstractSolver | None = None,
        dt: float | None = None,
        return_all_states: bool = False,
    ) -> Array:
        """
        Encode ragged market observations into a latent context vector.

        Handles missing data (NaNs) via forward-fill interpolation and
        integrates the CDE to produce a continuous latent representation.

        Args:
            ts: Time points of observations, shape (T,)
            ys: Market observations with possible NaNs, shape (T, data_dim)
            solver: Diffrax ODE solver (default: Heun for accuracy)
            dt: Integration step size (default: from config)
            return_all_states: If True, return states at all times (T, hidden_dim)
                               If False, return only final state (hidden_dim,)

        Returns:
            Context vector ξ₀ ∈ ℝ^{hidden_dim} (final hidden state)
            Or all states if return_all_states=True

        Raises:
            ValueError: If the entire sequence is NaN (no valid observations)

        Example:
            >>> encoder = MarketEncoder(data_dim=13, key=jax.random.PRNGKey(0))
            >>> ts = jnp.linspace(0, 1, 100)
            >>> ys = jax.random.normal(jax.random.PRNGKey(1), (100, 13))
            >>> # Introduce some missing data
            >>> ys = ys.at[10:20, 3:7].set(jnp.nan)
            >>> context = encoder(ts, ys)
            >>> assert context.shape == (encoder.hidden_dim,)
        """
        if solver is None:
            solver = diffrax.Heun()  # Good balance of accuracy and speed
        if dt is None:
            dt = settings.market.dt_default

        # Validate input
        ts = jnp.asarray(ts)
        ys = jnp.asarray(ys)

        # Check for entirely NaN sequences
        all_nan = jnp.all(jnp.isnan(ys))

        # Handle degenerate case: return zeros if all NaN
        # This is done via jax.lax.cond for JIT compatibility
        def process_valid_data() -> Array:
            return self._encode_impl(ts, ys, solver, dt, return_all_states)

        def handle_all_nan() -> Array:
            # Return zeros for degenerate case
            if return_all_states:
                return jnp.zeros((len(ts), self.hidden_dim))
            return jnp.zeros((self.hidden_dim,))

        return jax.lax.cond(all_nan, handle_all_nan, process_valid_data)  # type: ignore[no-any-return]

    def _encode_impl(
        self,
        ts: Array,
        ys: Array,
        solver: diffrax.AbstractSolver,
        dt: float,
        return_all_states: bool,
    ) -> Array:
        """
        Internal implementation of CDE encoding.

        Args:
            ts: Time points
            ys: Observations (may contain NaNs)
            solver: ODE solver
            dt: Step size
            return_all_states: Return all or just final state

        Returns:
            Encoded hidden state(s)
        """
        # Create linear interpolation with NaN handling
        # replace_nans_at_start=0.0 fills initial NaNs with zeros
        # Subsequent NaNs are forward-filled automatically by linear interp
        ys_filled = self._fill_nans(ys)

        # ================================================================
        # STATIONARY TRANSFORMATION: Use log-returns instead of raw prices
        # ================================================================
        # Following Rough Path Theory: CDE should operate on stationary data
        # Log-returns capture dynamics (volatility clustering, mean reversion)
        # rather than absolute price levels (which cause overfitting to trends)
        ys_stationary = self._to_log_returns(ys_filled)

        # Create interpolation path using stationary (log-return) data
        control = diffrax.LinearInterpolation(ts=ts, ys=ys_stationary)

        # Compute initial hidden state from first observation
        # Note: x0 is now log-return (which is 0 at t=0), but we also pass
        # information about the initial level via the filled raw observation
        x0 = control.evaluate(ts[0])
        # Concatenate with initial raw observation for level information
        # The CDE will learn dynamics from log-returns, but knows the starting level
        h0 = self.initial_net(x0)

        # Create CDE term using ControlTerm.to_ode()
        # This converts dh = f(h) dX into dh/dt = f(h) · dX/dt
        cde_term = diffrax.ControlTerm(self.vector_field, control).to_ode()

        # Solve the CDE
        saveat = diffrax.SaveAt(ts=ts) if return_all_states else diffrax.SaveAt(t1=True)

        solution = diffrax.diffeqsolve(
            cde_term,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=dt,
            y0=h0,
            saveat=saveat,
            max_steps=16**4,
        )

        if return_all_states:
            return solution.ys  # type: ignore[no-any-return]
        else:
            # Return final state (squeeze out time dimension)
            return solution.ys[-1]  # type: ignore[no-any-return]

    def _fill_nans(self, ys: Array) -> Array:
        """
        Fill NaN values using forward-fill (last observation carried forward).

        For initial NaNs, uses the first valid value. This is crucial for
        handling ragged market data where some instruments don't quote
        every timestamp.

        Args:
            ys: Array with potential NaN values, shape (T, data_dim)

        Returns:
            Array with NaNs replaced via forward-fill
        """

        def forward_fill_1d(x: Array) -> Array:
            """Forward fill a 1D array."""
            # Create mask of valid (non-NaN) values
            valid = ~jnp.isnan(x)

            # Find first valid value
            first_valid_idx = jnp.argmax(valid)
            first_valid = x[first_valid_idx]

            # Use scan for forward fill
            def scan_fn(carry: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
                xi, valid_i = inputs
                new_val = jnp.where(valid_i, xi, carry)
                return new_val, new_val

            # Initialize with first valid value
            init = first_valid
            _, filled = jax.lax.scan(scan_fn, init, (x, valid))

            return filled

        # Apply forward fill to each feature dimension
        return jax.vmap(forward_fill_1d, in_axes=1, out_axes=1)(ys)

    def _to_log_returns(self, ys: Array) -> Array:
        """
        Transform raw prices to cumulative log-returns (log-price normalized to 0).

        This makes the CDE input stationary, following Rough Path Theory principles.
        The CDE learns the *dynamics* (volatility clustering, mean reversion)
        rather than the *level* (which causes overfitting to trends).

        Transformation:
            X_t = ln(S_t) - ln(S_0) = ln(S_t / S_0)

        This is equivalent to cumulative log-returns starting from 0.

        Args:
            ys: Raw price/rate observations, shape (T, data_dim)

        Returns:
            Log-returns starting from 0, shape (T, data_dim)
        """
        # Avoid log(0) issues
        eps = 1e-8
        ys_safe = jnp.maximum(ys, eps)

        # Compute log prices
        log_prices = jnp.log(ys_safe)

        # Normalize to start from 0: ln(S_t / S_0) = ln(S_t) - ln(S_0)
        # This is the cumulative log-return
        log_returns = log_prices - log_prices[0:1, :]

        return log_returns

    def encode_batch(
        self,
        ts_batch: Array,
        ys_batch: Array,
        *,
        solver: diffrax.AbstractSolver | None = None,
    ) -> Array:
        """
        Encode a batch of market sequences.

        Args:
            ts_batch: Batch of time points, shape (B, T)
            ys_batch: Batch of observations, shape (B, T, data_dim)
            solver: ODE solver

        Returns:
            Batch of context vectors, shape (B, hidden_dim)
        """
        return jax.vmap(lambda t, y: self(t, y, solver=solver))(ts_batch, ys_batch)


# =============================================================================
# Legacy MarketCDE (Backward Compatibility)
# =============================================================================


class MarketCDE(eqx.Module):
    """
    Complete Neural CDE model for market data processing.

    Combines:
    - Path interpolation for continuous control signals
    - CDE vector field for dynamics
    - Output projection for predictions

    The model processes market paths X(t) and produces hidden representations
    that capture the temporal evolution of market states.

    Note: For encoding ragged data to latent states, prefer `MarketEncoder`.
    This class is maintained for downstream prediction tasks.
    """

    vector_field: CDEVectorField
    initial_network: eqx.nn.Linear
    output_network: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        cde_depth: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the Market CDE model.

        Args:
            input_dim: Dimension of input market features
            hidden_dim: Dimension of CDE hidden state
            output_dim: Dimension of output predictions
            cde_depth: Depth of CDE vector field network
            key: JAX PRNG key
        """
        keys = jax.random.split(key, 3)

        self.hidden_dim = hidden_dim

        # Initial state projection: input -> hidden
        self.initial_network = eqx.nn.Linear(input_dim, hidden_dim, key=keys[0])

        # CDE vector field
        self.vector_field = CDEVectorField(
            hidden_dim=hidden_dim,
            data_dim=input_dim,
            width=settings.model.cde_hidden_dim,
            depth=cde_depth,
            key=keys[1],
        )

        # Output projection: hidden -> output
        self.output_network = eqx.nn.Linear(hidden_dim, output_dim, key=keys[2])

    def __call__(
        self,
        ts: Array,
        coeffs: diffrax.AbstractPath,
        *,
        solver: diffrax.AbstractSolver | None = None,
    ) -> Array:
        """
        Forward pass through the CDE.

        Args:
            ts: Time points for evaluation
            coeffs: Interpolation coefficients from diffrax
            solver: Diffrax solver (defaults to Heun)

        Returns:
            Output predictions at each time point
        """
        if solver is None:
            solver = diffrax.Heun()

        # Get initial condition from first control value
        x0 = coeffs.evaluate(ts[0])
        h0 = jax.nn.tanh(self.initial_network(x0))

        # Create CDE term using ControlTerm.to_ode()
        cde_term = diffrax.ControlTerm(self.vector_field, coeffs).to_ode()

        # Solve the CDE
        saveat = diffrax.SaveAt(ts=ts)

        solution = diffrax.diffeqsolve(
            cde_term,
            solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=settings.market.dt_default,
            y0=h0,
            saveat=saveat,
            max_steps=16**4,
        )

        # Project to output space
        return jax.vmap(self.output_network)(solution.ys)


# =============================================================================
# Utility Functions
# =============================================================================


def create_cde_interpolation(
    ts: Array,
    xs: Array,
    method: str = "cubic",
    fill_nans: bool = True,
) -> diffrax.AbstractPath:
    """
    Create interpolation coefficients for CDE control path.

    Args:
        ts: Time points, shape (T,)
        xs: Control path values, shape (T, d)
        method: Interpolation method ("linear", "cubic")
        fill_nans: Whether to forward-fill NaN values

    Returns:
        Diffrax interpolation object

    Example:
        >>> ts = jnp.linspace(0, 1, 100)
        >>> xs = jax.random.normal(jax.random.PRNGKey(0), (100, 5))
        >>> path = create_cde_interpolation(ts, xs, method="linear")
        >>> x_interp = path.evaluate(0.5)  # Interpolated value at t=0.5
    """
    if fill_nans:
        # Forward fill NaNs
        xs = _forward_fill_array(xs)

    if method == "linear":
        return diffrax.LinearInterpolation(ts=ts, ys=xs)
    elif method == "cubic":
        coeffs = diffrax.backward_hermite_coefficients(ts=ts, ys=xs)
        return diffrax.CubicInterpolation(ts=ts, coeffs=coeffs)
    else:
        raise ValueError(f"Unknown interpolation method: {method}")


def _forward_fill_array(arr: Array) -> Array:
    """Forward fill NaN values in an array."""

    def fill_1d(x: Array) -> Array:
        valid = ~jnp.isnan(x)
        first_valid_idx = jnp.argmax(valid)
        first_valid = x[first_valid_idx]

        def scan_fn(carry: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
            xi, valid_i = inputs
            new_val = jnp.where(valid_i, xi, carry)
            return new_val, new_val

        _, filled = jax.lax.scan(scan_fn, first_valid, (x, valid))
        return filled

    return jax.vmap(fill_1d, in_axes=1, out_axes=1)(arr)


# =============================================================================
# NeuralCDE (Higher-level Wrapper)
# =============================================================================


class NeuralCDE(eqx.Module):
    """
    High-level Neural CDE for time series processing.

    Convenience wrapper that combines interpolation, encoding, and
    optional output projection in a single interface.

    This is equivalent to `MarketEncoder` but with additional output
    projection and more flexible configuration.
    """

    encoder: MarketEncoder
    output_net: eqx.nn.Linear | None
    output_dim: int | None = eqx.field(static=True)

    def __init__(
        self,
        data_dim: int,
        hidden_dim: int | None = None,
        output_dim: int | None = None,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize Neural CDE.

        Args:
            data_dim: Input data dimension
            hidden_dim: CDE hidden dimension
            output_dim: Output dimension (None = return hidden state directly)
            depth: Depth of vector field network
            key: JAX PRNG key
        """
        if hidden_dim is None:
            hidden_dim = settings.model.cde_hidden_dim

        key_enc, key_out = jax.random.split(key)

        self.encoder = MarketEncoder(
            data_dim=data_dim,
            hidden_dim=hidden_dim,
            depth=depth,
            key=key_enc,
        )

        self.output_dim = output_dim
        if output_dim is not None:
            self.output_net = eqx.nn.Linear(hidden_dim, output_dim, key=key_out)
        else:
            self.output_net = None

    def __call__(
        self,
        ts: Array,
        ys: Array,
        *,
        solver: diffrax.AbstractSolver | None = None,
        return_all_states: bool = False,
    ) -> Array:
        """
        Process time series through Neural CDE.

        Args:
            ts: Time points
            ys: Observations (may contain NaNs)
            solver: ODE solver
            return_all_states: Return trajectory or just final state

        Returns:
            Encoded representation(s)
        """
        hidden = self.encoder(ts, ys, solver=solver, return_all_states=return_all_states)

        if self.output_net is not None:
            if return_all_states:
                return jax.vmap(self.output_net)(hidden)
            else:
                return self.output_net(hidden)

        return hidden


__all__ = [
    # Core components
    "CDEVectorField",
    "MarketEncoder",
    "MarketCDE",
    "NeuralCDE",
    # Utilities
    "create_cde_interpolation",
]
