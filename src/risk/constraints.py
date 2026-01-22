"""
Arbitrage-Free Constraints
===========================

Implementations of constraints ensuring no-arbitrage conditions
for Neural SDE market models.

This module provides two categories of constraints:

1. **Soft Constraints** (Penalties):
   - Martingale: Discounted prices are martingales under Q
   - Positivity: Prices remain positive
   - Volatility bounds: Reasonable vol ranges

2. **Hard Constraints** (Friedman-Pinsky Polytope):
   - State space confinement: ξ ∈ P = {x | Ax ≤ b}
   - Drift modification: Push drift inward near boundary
   - Diffusion projection: Scale normal component to zero at boundary

The Friedman-Pinsky approach ensures the SDE solution remains within a
convex polytope P, which is essential for:
- Positive rates (TIIE-28 > 0, F-TIIE > 0)
- Bounded basis spreads (TIIE-28 - F-TIIE within limits)
- Economically meaningful state trajectories

References:
    - Friedman & Pinsky "Behavior of diffusion near boundary" (1973)
    - Lions & Sznitman "SDEs with reflecting boundary conditions" (1984)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from src.config import settings


# =============================================================================
# Constraint Violations Container
# =============================================================================


class ConstraintViolation(NamedTuple):
    """Container for constraint violation metrics."""

    martingale: Array
    positivity: Array
    volatility: Array
    total: Array


# =============================================================================
# Soft Constraints (Penalty-Based)
# =============================================================================


def martingale_loss(
    paths: Array,
    ts: Array,
    r: float = 0.0,
    tolerance: float | None = None,
) -> Array:
    """
    Compute martingale condition violation.

    Under the risk-neutral measure Q, the discounted price process
    should be a martingale:
        E^Q[e^{-r(T-t)} S_T | F_t] = S_t

    This loss penalizes deviations from this condition.

    Args:
        paths: Sample paths of shape (num_paths, num_times, dim)
        ts: Time points
        r: Risk-free rate (for discounting)
        tolerance: Tolerance for violations (default from settings)

    Returns:
        Martingale violation loss
    """
    if tolerance is None:
        tolerance = settings.risk.martingale_tolerance

    N, T, d = paths.shape

    # Compute discount factors
    discount = jnp.exp(-r * ts)

    # Discounted prices
    discounted = paths * discount[None, :, None]

    # Check martingale condition at each time step
    # E[S_{t+1} | F_t] ≈ mean(S_{t+1}) should equal S_t
    violations = []

    for t in range(T - 1):
        # Expected future discounted price
        expected_future = jnp.mean(discounted[:, t + 1 :, :], axis=(0, 1))
        # Current discounted price (mean across paths)
        current = jnp.mean(discounted[:, t, :], axis=0)

        # Violation: |E[S_T] - S_t|
        violation = jnp.abs(expected_future - current)
        violations.append(violation)

    # Aggregate violations
    total_violation = jnp.mean(jnp.stack(violations))

    # Soft constraint: penalize violations above tolerance
    return jax.nn.relu(total_violation - tolerance) ** 2


def positivity_constraint(
    paths: Array,
    epsilon: float | None = None,
    method: str = "softplus",
) -> Array:
    """
    Enforce or penalize positivity of price paths.

    Prices must remain strictly positive: S_t > 0 for all t.

    Args:
        paths: Price paths
        epsilon: Small constant for numerical stability
        method: "penalty" (returns loss) or "softplus" (returns transformed)

    Returns:
        Positivity loss or transformed paths
    """
    if epsilon is None:
        epsilon = settings.risk.positivity_epsilon

    if method == "penalty":
        # Penalize negative values
        negative_part = jax.nn.relu(-paths)
        return jnp.mean(negative_part**2)

    elif method == "softplus":
        # Transform to ensure positivity
        return jax.nn.softplus(paths) + epsilon

    elif method == "exp":
        # Exponential transformation (for log-prices)
        return jnp.exp(paths)

    else:
        raise ValueError(f"Unknown method: {method}")


def volatility_regularization(
    diffusion_fn: Callable[[Array, Array], Array],
    sample_points: Array,
    sample_times: Array,
    bounds: tuple[float, float] = (0.01, 2.0),
) -> Array:
    """
    Regularize volatility to stay within reasonable bounds.

    Penalizes:
    - Very low volatility (unrealistic, numerical issues)
    - Very high volatility (explosion, unrealistic)

    Args:
        diffusion_fn: Diffusion coefficient function σ(t, x)
        sample_points: State space sample points
        sample_times: Time sample points
        bounds: (min_vol, max_vol) bounds

    Returns:
        Volatility regularization loss
    """
    min_vol, max_vol = bounds

    # Evaluate diffusion at sample points
    def eval_vol(t: Array, x: Array) -> Array:
        sigma = diffusion_fn(t, x)
        # Handle different noise types
        if sigma.ndim == 0:
            return sigma
        elif sigma.ndim == 1:
            return jnp.mean(sigma)
        else:
            return jnp.mean(jnp.linalg.norm(sigma, axis=-1))

    # Vectorize over times and points
    vols = jax.vmap(lambda t: jax.vmap(lambda x: eval_vol(t, x))(sample_points))(sample_times)

    # Penalize violations
    too_low = jax.nn.relu(min_vol - vols) ** 2
    too_high = jax.nn.relu(vols - max_vol) ** 2

    return jnp.mean(too_low + too_high)


# =============================================================================
# Friedman-Pinsky Polytope Constraints
# =============================================================================


class PolytopeConstraints(eqx.Module):
    """
    Friedman-Pinsky convex polytope constraints for SDE state confinement.

    Ensures the SDE state ξ_t remains within the convex polytope:
        P = {x ∈ ℝ^d | Ax ≤ b}

    This is achieved through:
    1. **Drift Modification**: Adds inward-pointing penalty near boundary
    2. **Diffusion Projection**: Scales normal diffusion to zero at boundary

    Mathematical Background:
    -----------------------
    For a polytope P = {x | Ax ≤ b}, each row aᵢ defines a half-space:
        Hᵢ = {x | aᵢᵀx ≤ bᵢ}

    The signed distance from x to hyperplane i is:
        dᵢ(x) = (bᵢ - aᵢᵀx) / ||aᵢ||

    For points inside P, dᵢ(x) > 0 for all i.

    The smooth distance to boundary uses log-sum-exp:
        d(x) = -softplus⁻¹(Σᵢ exp(-α·dᵢ(x)))

    which is differentiable and approximates min_i dᵢ(x).

    Attributes:
        A: Constraint matrix, shape (m, d) where m = num constraints
        b: Constraint vector, shape (m,)
        a_norms: Precomputed row norms of A
        penalty_strength: λ for drift penalty
        boundary_sharpness: α for smooth min approximation
    """

    A: Array  # (m, d) constraint matrix
    b: Array  # (m,) constraint vector
    a_norms: Array  # (m,) precomputed ||aᵢ||
    penalty_strength: float = eqx.field(static=True)
    boundary_sharpness: float = eqx.field(static=True)
    diffusion_damping_rate: float = eqx.field(static=True)

    def __init__(
        self,
        A: Array,
        b: Array,
        penalty_strength: float = 10.0,
        boundary_sharpness: float = 10.0,
        diffusion_damping_rate: float = 5.0,
    ) -> None:
        """
        Initialize polytope constraints.

        Args:
            A: Constraint matrix (m, d) defining m half-spaces
            b: Constraint vector (m,) defining boundaries
            penalty_strength: λ for drift inward push (higher = stronger)
            boundary_sharpness: α for smooth min (higher = sharper approx)
            diffusion_damping_rate: Rate of diffusion damping near boundary

        Example:
            # Positivity constraint: x > 0 ⟺ -x ≤ 0
            >>> A = jnp.array([[-1, 0], [0, -1]])  # -x₁ ≤ 0, -x₂ ≤ 0
            >>> b = jnp.zeros(2)
            >>> constraints = PolytopeConstraints(A, b)
        """
        self.A = jnp.asarray(A)
        self.b = jnp.asarray(b)
        self.a_norms = jnp.linalg.norm(self.A, axis=1)
        self.penalty_strength = penalty_strength
        self.boundary_sharpness = boundary_sharpness
        self.diffusion_damping_rate = diffusion_damping_rate

    @property
    def num_constraints(self) -> int:
        """Number of half-space constraints."""
        return self.A.shape[0]

    @property
    def state_dim(self) -> int:
        """Dimension of state space."""
        return self.A.shape[1]

    def hyperplane_distances(self, x: Array) -> Array:
        """
        Compute signed distance from x to each constraint hyperplane.

        For constraint aᵢᵀx ≤ bᵢ, the signed distance is:
            dᵢ(x) = (bᵢ - aᵢᵀx) / ||aᵢ||

        Positive distance means x satisfies constraint (inside half-space).
        Negative distance means x violates constraint (outside).

        Args:
            x: State vector, shape (d,)

        Returns:
            Signed distances to each hyperplane, shape (m,)
        """
        # Ax gives (m,) vector of aᵢᵀx values
        ax = self.A @ x
        # Distance = (b - Ax) / ||a||
        return (self.b - ax) / (self.a_norms + settings.numerical.eps)

    def distance_to_boundary(self, x: Array) -> Array:
        """
        Compute smooth distance from x to polytope boundary.

        Uses log-sum-exp (softmin) for differentiable approximation:
            d(x) ≈ min_i dᵢ(x)

        The approximation: d(x) = -1/α · log(Σᵢ exp(-α·dᵢ(x)))

        Args:
            x: State vector, shape (d,)

        Returns:
            Smooth distance to boundary (scalar)
            - Positive if x is inside polytope
            - Negative if x is outside polytope
            - Zero if x is on boundary
        """
        distances = self.hyperplane_distances(x)

        # Smooth minimum via log-sum-exp (softmin)
        # softmin(d) = -logsumexp(-α*d) / α
        alpha = self.boundary_sharpness
        smooth_min = -jax.nn.logsumexp(-alpha * distances) / alpha

        return smooth_min

    def boundary_gradient(self, x: Array) -> Array:
        """
        Compute gradient of distance function ∇d(x).

        This points in the direction of steepest increase in distance,
        i.e., inward from the nearest boundary.

        Args:
            x: State vector, shape (d,)

        Returns:
            Gradient vector, shape (d,)
        """
        grad_fn = jax.grad(self.distance_to_boundary)
        return grad_fn(x)  # type: ignore[no-any-return]

    def normal_at_boundary(self, x: Array) -> Array:
        """
        Compute (soft) inward-pointing normal at x.

        Uses softmax weighting to blend normals from nearby constraints:
            n(x) = Σᵢ wᵢ · nᵢ,  where wᵢ ∝ exp(-α·dᵢ(x))

        Args:
            x: State vector, shape (d,)

        Returns:
            Weighted inward normal, shape (d,)
        """
        distances = self.hyperplane_distances(x)

        # Softmax weights (closer constraints get more weight)
        weights = jax.nn.softmax(-self.boundary_sharpness * distances)

        # Inward normals: -aᵢ / ||aᵢ||
        normals = -self.A / (self.a_norms[:, None] + settings.numerical.eps)

        # Weighted combination
        weighted_normal = jnp.sum(weights[:, None] * normals, axis=0)

        # Normalize
        norm = jnp.linalg.norm(weighted_normal) + settings.numerical.eps
        result: Array = weighted_normal / norm
        return result

    def constrain_drift(self, drift: Array, x: Array) -> Array:
        """
        Modify drift to push state inward near polytope boundary.

        Implements Friedman-Pinsky reflection via soft penalty:
            μ̃(x) = μ(x) + λ · φ(d(x)) · ∇d(x)

        where φ(d) grows asymptotically as d → 0:
            φ(d) = 1 / (d + ε) - 1 / (d_safe + ε)

        This creates a "soft wall" that increasingly pushes the drift
        inward as the state approaches the boundary.

        Args:
            drift: Raw drift vector μ(x, t), shape (d,)
            x: Current state, shape (d,)

        Returns:
            Constrained drift μ̃(x, t), shape (d,)
        """
        # Compute distance to boundary
        d = self.distance_to_boundary(x)

        # Safe distance threshold (no penalty beyond this)
        d_safe = 0.1

        # Penalty strength: grows as 1/d near boundary
        # Using softplus for smoothness: softplus(-α*d) ≈ -d when d < 0
        penalty_magnitude = jax.nn.softplus(-self.boundary_sharpness * (d - d_safe))

        # Scale by overall penalty strength
        penalty_magnitude = self.penalty_strength * penalty_magnitude

        # Inward direction (gradient of distance)
        inward_direction = self.boundary_gradient(x)
        inward_norm = jnp.linalg.norm(inward_direction) + settings.numerical.eps
        inward_unit = inward_direction / inward_norm

        # Add penalty term pointing inward
        drift_correction = penalty_magnitude * inward_unit

        result: Array = drift + drift_correction
        return result

    def constrain_diffusion(self, diffusion: Array, x: Array) -> Array:
        """
        Project and scale diffusion matrix near boundary.

        Decomposes diffusion into tangential and normal components:
            σ = σ_tangent + σ_normal

        Then scales the normal component based on distance to boundary:
            σ̃ = σ_tangent + tanh(β·d(x)) · σ_normal

        This ensures diffusion in the normal direction vanishes at the
        boundary, preventing paths from leaving the polytope.

        Args:
            diffusion: Raw diffusion matrix/vector σ(x, t)
                - Shape (d,) for diagonal noise
                - Shape (d, m) for general noise matrix
            x: Current state, shape (d,)

        Returns:
            Constrained diffusion with same shape as input
        """
        # Compute distance to boundary
        d = self.distance_to_boundary(x)

        # Damping factor: tanh(β*d) → 0 as d → 0, → 1 as d → ∞
        # Using sigmoid for smoother behavior: 2*sigmoid(β*d) - 1
        damping = jnp.tanh(self.diffusion_damping_rate * jax.nn.relu(d))

        # Get inward normal
        normal = self.normal_at_boundary(x)

        # Handle different diffusion shapes
        if diffusion.ndim == 1:
            # Diagonal noise: σ ∈ ℝ^d
            # Project onto tangent space
            return self._constrain_diagonal_diffusion(diffusion, normal, damping)
        else:
            # General noise matrix: σ ∈ ℝ^{d×m}
            return self._constrain_matrix_diffusion(diffusion, normal, damping)

    def _constrain_diagonal_diffusion(self, sigma: Array, normal: Array, damping: Array) -> Array:
        """
        Constrain diagonal diffusion vector.

        Decomposes into tangent + normal and damps normal component.
        """
        # Normal component: (σ · n) n
        sigma_normal_magnitude = jnp.dot(sigma, normal)
        sigma_normal = sigma_normal_magnitude * normal

        # Tangent component: σ - σ_normal
        sigma_tangent = sigma - sigma_normal

        # Recombine with damped normal
        return sigma_tangent + damping * sigma_normal

    def _constrain_matrix_diffusion(self, sigma: Array, normal: Array, damping: Array) -> Array:
        """
        Constrain general diffusion matrix.

        For each column of σ, decompose and damp.
        """
        # σ has shape (d, m) - each column is a diffusion direction
        # Project each column

        def project_column(col: Array) -> Array:
            # Normal component magnitude
            col_normal_mag = jnp.dot(col, normal)
            col_normal = col_normal_mag * normal
            col_tangent = col - col_normal
            return col_tangent + damping * col_normal

        # Apply to each column
        return jax.vmap(project_column, in_axes=1, out_axes=1)(sigma)

    def is_inside(self, x: Array) -> Array:
        """
        Check if x is strictly inside the polytope.

        Args:
            x: State vector

        Returns:
            Boolean scalar (True if inside)
        """
        distances = self.hyperplane_distances(x)
        return jnp.all(distances > 0)

    def project_to_interior(self, x: Array, margin: float = 0.01) -> Array:
        """
        Project x to polytope interior with margin.

        Uses gradient descent on a barrier function.

        Args:
            x: State vector
            margin: Minimum distance from boundary

        Returns:
            Projected state inside polytope
        """
        # Simple projection: move along gradient until inside
        d = self.distance_to_boundary(x)

        # If already inside with margin, return as-is
        def already_inside() -> Array:
            return x

        def need_projection() -> Array:
            # Move inward along gradient
            grad = self.boundary_gradient(x)
            step_size = margin - d + 0.01
            result: Array = x + step_size * grad / (jnp.linalg.norm(grad) + 1e-8)
            return result

        return jax.lax.cond(d >= margin, already_inside, need_projection)  # type: ignore[no-any-return]

    def sample_interior(self, key: PRNGKeyArray, num_samples: int = 100) -> Array:
        """
        Sample points uniformly from polytope interior (rejection sampling).

        Args:
            key: PRNG key
            num_samples: Number of samples to generate

        Returns:
            Samples inside polytope, shape (num_samples, d)
        """
        # Get bounding box from constraints
        # This is approximate - for more complex polytopes, use hit-and-run

        # Use simple rejection sampling within a reasonable box
        samples: list[Array] = []
        key_sample, key_check = jax.random.split(key)

        # Estimate center and scale
        center = jnp.zeros(self.state_dim)
        scale = jnp.abs(self.b).mean() + 1.0

        attempts = 0
        max_attempts = num_samples * 100

        while len(samples) < num_samples and attempts < max_attempts:
            key_sample, subkey = jax.random.split(key_sample)
            candidate = center + scale * jax.random.normal(subkey, (self.state_dim,))

            if self.is_inside(candidate):
                samples.append(candidate)
            attempts += 1

        if len(samples) < num_samples:
            # Fill remaining with center point
            samples.extend([center] * (num_samples - len(samples)))

        return jnp.stack(samples[:num_samples])


# =============================================================================
# TIIE-Specific Polytope Constraints
# =============================================================================


def make_tiie_constraints(
    state_dim: int = 4,
    rate_floor: float = 0.001,
    rate_ceiling: float = 0.50,
    spread_bound: float = 0.05,
    penalty_strength: float = 10.0,
) -> PolytopeConstraints:
    """
    Create polytope constraints for TIIE market state.

    Enforces economically meaningful constraints:
    1. **Positivity**: All rates > rate_floor (typically 10 bps)
    2. **Upper Bound**: All rates < rate_ceiling (50% cap)
    3. **Bounded Basis**: |TIIE-28 - F-TIIE| < spread_bound

    State Space Interpretation:
        ξ = [ξ₀, ξ₁, ξ₂, ξ₃]
        where:
        - ξ₀: TIIE-28 level factor
        - ξ₁: F-TIIE short-end factor
        - ξ₂: F-TIIE belly factor
        - ξ₃: F-TIIE long-end factor

    Polytope Definition:
        P = {ξ | Aξ ≤ b} with constraints:
        - -ξᵢ ≤ -rate_floor  (positivity: ξᵢ ≥ rate_floor)
        - ξᵢ ≤ rate_ceiling   (upper bound)
        - ξ₀ - ξ₁ ≤ spread_bound  (basis upper)
        - ξ₁ - ξ₀ ≤ spread_bound  (basis lower)

    Args:
        state_dim: Dimension of latent state
        rate_floor: Minimum rate (positivity)
        rate_ceiling: Maximum rate (cap)
        spread_bound: Maximum |TIIE-28 - F-TIIE| spread
        penalty_strength: Strength of drift correction

    Returns:
        PolytopeConstraints configured for TIIE market

    Example:
        >>> constraints = make_tiie_constraints(state_dim=4)
        >>> x = jnp.array([0.11, 0.10, 0.09, 0.08])  # Valid TIIE state
        >>> d = constraints.distance_to_boundary(x)
        >>> print(f"Distance to boundary: {d:.4f}")
    """
    constraints_A = []
    constraints_b = []

    # 1. Positivity: -ξᵢ ≤ -rate_floor  ⟺  ξᵢ ≥ rate_floor
    for i in range(state_dim):
        row = jnp.zeros(state_dim)
        row = row.at[i].set(-1.0)
        constraints_A.append(row)
        constraints_b.append(-rate_floor)

    # 2. Upper bound: ξᵢ ≤ rate_ceiling
    for i in range(state_dim):
        row = jnp.zeros(state_dim)
        row = row.at[i].set(1.0)
        constraints_A.append(row)
        constraints_b.append(rate_ceiling)

    # 3. Bounded basis spread (for first two dimensions: TIIE-28 and F-TIIE factor)
    if state_dim >= 2:
        # ξ₀ - ξ₁ ≤ spread_bound
        row1 = jnp.zeros(state_dim)
        row1 = row1.at[0].set(1.0)
        row1 = row1.at[1].set(-1.0)
        constraints_A.append(row1)
        constraints_b.append(spread_bound)

        # ξ₁ - ξ₀ ≤ spread_bound  (equivalently: -spread_bound ≤ ξ₀ - ξ₁)
        row2 = jnp.zeros(state_dim)
        row2 = row2.at[0].set(-1.0)
        row2 = row2.at[1].set(1.0)
        constraints_A.append(row2)
        constraints_b.append(spread_bound)

    A = jnp.stack(constraints_A)
    b = jnp.array(constraints_b)

    return PolytopeConstraints(
        A=A,
        b=b,
        penalty_strength=penalty_strength,
        boundary_sharpness=10.0,
        diffusion_damping_rate=5.0,
    )


def make_positivity_constraints(
    state_dim: int,
    floor: float = 0.0,
    ceiling: float | None = None,
) -> PolytopeConstraints:
    """
    Create simple positivity constraints.

    Args:
        state_dim: Dimension of state
        floor: Minimum value (default 0)
        ceiling: Maximum value (optional)

    Returns:
        PolytopeConstraints for box domain
    """
    constraints_A = []
    constraints_b = []

    # Floor constraints: -xᵢ ≤ -floor
    for i in range(state_dim):
        row = jnp.zeros(state_dim)
        row = row.at[i].set(-1.0)
        constraints_A.append(row)
        constraints_b.append(-floor)

    # Ceiling constraints: xᵢ ≤ ceiling
    if ceiling is not None:
        for i in range(state_dim):
            row = jnp.zeros(state_dim)
            row = row.at[i].set(1.0)
            constraints_A.append(row)
            constraints_b.append(ceiling)

    A = jnp.stack(constraints_A)
    b = jnp.array(constraints_b)

    return PolytopeConstraints(A=A, b=b)


# =============================================================================
# Constrained SDE Wrapper
# =============================================================================


class ConstrainedDrift(eqx.Module):
    """
    Wrapper that applies polytope constraints to a drift network.

    Usage:
        drift = Drift(state_dim=4, key=key)
        constraints = make_tiie_constraints()
        constrained_drift = ConstrainedDrift(drift, constraints)
    """

    base_drift: eqx.Module
    constraints: PolytopeConstraints

    def __call__(self, t: Array, x: Array, args: Array | None = None) -> Array:
        """Apply constrained drift."""
        raw_drift: Array = self.base_drift(t, x, args)  # type: ignore[operator]
        return self.constraints.constrain_drift(raw_drift, x)


class ConstrainedDiffusion(eqx.Module):
    """
    Wrapper that applies polytope constraints to a diffusion network.

    Usage:
        diffusion = Diffusion(state_dim=4, key=key)
        constraints = make_tiie_constraints()
        constrained_diffusion = ConstrainedDiffusion(diffusion, constraints)
    """

    base_diffusion: eqx.Module
    constraints: PolytopeConstraints

    def __call__(self, t: Array, x: Array, args: Array | None = None) -> Array:
        """Apply constrained diffusion."""
        raw_diffusion: Array = self.base_diffusion(t, x, args)  # type: ignore[operator]
        return self.constraints.constrain_diffusion(raw_diffusion, x)


# =============================================================================
# Legacy Soft Constraints
# =============================================================================


class ArbitrageFreeConstraint(eqx.Module):
    """
    Combined arbitrage-free constraint module (soft penalties).

    Aggregates multiple constraints into a single loss term
    that can be added to the training objective.

    Usage:
        constraint = ArbitrageFreeConstraint()
        total_loss = reconstruction_loss + constraint(model, paths, ts)
    """

    martingale_weight: float = eqx.field(static=True)
    positivity_weight: float = eqx.field(static=True)
    volatility_weight: float = eqx.field(static=True)
    risk_free_rate: float = eqx.field(static=True)

    def __init__(
        self,
        martingale_weight: float = 1.0,
        positivity_weight: float = 10.0,
        volatility_weight: float = 0.1,
        risk_free_rate: float = 0.0,
    ) -> None:
        """
        Initialize constraint module.

        Args:
            martingale_weight: Weight for martingale loss
            positivity_weight: Weight for positivity loss
            volatility_weight: Weight for volatility regularization
            risk_free_rate: Risk-free rate for discounting
        """
        self.martingale_weight = martingale_weight
        self.positivity_weight = positivity_weight
        self.volatility_weight = volatility_weight
        self.risk_free_rate = risk_free_rate

    def __call__(
        self,
        paths: Array,
        ts: Array,
        diffusion_fn: Callable | None = None,
    ) -> tuple[Array, ConstraintViolation]:
        """
        Compute total constraint loss.

        Args:
            paths: Sample paths
            ts: Time points
            diffusion_fn: Optional diffusion function for vol regularization

        Returns:
            Tuple of (total_loss, violation_metrics)
        """
        # Martingale constraint
        mart_loss = martingale_loss(paths, ts, r=self.risk_free_rate)

        # Positivity constraint
        pos_loss = positivity_constraint(paths, method="penalty")

        # Volatility regularization (if diffusion provided)
        if diffusion_fn is not None:
            sample_x = paths[:10, 0, :]  # Sample initial conditions
            sample_t = ts[:: max(1, len(ts) // 10)]
            vol_loss = volatility_regularization(diffusion_fn, sample_x, sample_t)
        else:
            vol_loss = jnp.array(0.0)

        # Weighted sum
        total = (
            self.martingale_weight * mart_loss
            + self.positivity_weight * pos_loss
            + self.volatility_weight * vol_loss
        )

        violations = ConstraintViolation(
            martingale=mart_loss,
            positivity=pos_loss,
            volatility=vol_loss,
            total=total,
        )

        return total, violations


def project_to_martingale(
    paths: Array,
    ts: Array,
    r: float = 0.0,
) -> Array:
    """
    Project paths to satisfy martingale condition (approximately).

    Uses a simple adjustment: scale terminal values so that
    the expected discounted terminal value equals the initial value.

    Args:
        paths: Input paths
        ts: Time points
        r: Risk-free rate

    Returns:
        Adjusted paths closer to martingale
    """
    # Discount factors
    T = ts[-1] - ts[0]
    discount = jnp.exp(-r * T)

    # Current adjustment factor
    S0 = paths[:, 0, :]  # Initial prices
    ST = paths[:, -1, :]  # Terminal prices

    expected_ST = jnp.mean(ST, axis=0)
    target_ST = jnp.mean(S0, axis=0) / discount

    # Scale factor
    scale = target_ST / (expected_ST + settings.numerical.eps)

    # Apply scaling (linear interpolation from 1 to scale)
    t_normalized = (ts - ts[0]) / T
    scales = 1 + (scale - 1) * t_normalized[None, :, None]

    return paths * scales


__all__ = [
    # Containers
    "ConstraintViolation",
    # Soft constraints (penalties)
    "martingale_loss",
    "positivity_constraint",
    "volatility_regularization",
    "ArbitrageFreeConstraint",
    "project_to_martingale",
    # Hard constraints (Friedman-Pinsky polytope)
    "PolytopeConstraints",
    "make_tiie_constraints",
    "make_positivity_constraints",
    # Constrained wrappers
    "ConstrainedDrift",
    "ConstrainedDiffusion",
]
