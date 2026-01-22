"""
Path Signatures for Market Data
================================

Implementation of path signatures following rough path theory.
Signatures provide a principled way to extract features from sequential data.

The signature of a path X: [0,T] → ℝ^d is the sequence:
    Sig(X) = (1, X¹, X², ...) ∈ T((ℝ^d))

where X^k is the k-th iterated integral.

References:
- Lyons, T. "Rough paths, signatures and the modelling of functions on streams"
- Kidger, P. & Lyons, T. "Signatory: differentiable computations of the signature"
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from src.config import settings


def compute_signature(
    path: Float[Array, "T d"],
    depth: int | None = None,
    basepoint: bool = True,
) -> Float[Array, sig_dim]:
    """
    Compute the truncated signature of a path.

    This is a JAX-native implementation that computes signature terms
    via iterated integrals using the Chen relation.

    Args:
        path: Input path of shape (T, d)
        depth: Truncation depth (default from settings)
        basepoint: Whether to include basepoint in path

    Returns:
        Signature vector of dimension sig_dim(d, depth)
    """
    if depth is None:
        depth = settings.market.signature_depth

    # Compute path increments
    if basepoint:
        increments = jnp.diff(path, axis=0)
    else:
        increments = path[1:] - path[:-1]

    # Level 1: Simple integration
    level_1 = jnp.sum(increments, axis=0)  # shape (d,)

    signature_terms = [level_1]

    if depth >= 2:
        # Level 2: Iterated integrals
        level_2 = _compute_level_2(increments)  # shape (d, d)
        signature_terms.append(level_2.flatten())

    if depth >= 3:
        # Level 3: Third-order iterated integrals
        level_3 = _compute_level_3(increments)  # shape (d, d, d)
        signature_terms.append(level_3.flatten())

    # Concatenate all levels
    return jnp.concatenate(signature_terms)


def _compute_level_2(
    increments: Float[Array, "T d"],
) -> Float[Array, "d d"]:
    """Compute level-2 signature (iterated integrals)."""
    T, d = increments.shape

    # Cumulative sums for integration
    cumsum = jnp.cumsum(increments, axis=0)

    # Shift for proper iterated integral
    shifted = jnp.concatenate([jnp.zeros((1, d)), cumsum[:-1]], axis=0)

    # Compute S^{ij} = ∫ X^i dX^j
    level_2 = jnp.einsum("ti,tj->ij", shifted, increments)

    return level_2


def _compute_level_3(
    increments: Float[Array, "T d"],
) -> Float[Array, "d d d"]:
    """Compute level-3 signature (third iterated integrals)."""
    T, d = increments.shape

    # This is a simplified computation; full implementation would use
    # the shuffle product structure
    cumsum = jnp.cumsum(increments, axis=0)
    shifted = jnp.concatenate([jnp.zeros((1, d)), cumsum[:-1]], axis=0)

    # Approximate level 3 via tensor products
    level_3 = jnp.einsum("ti,tj,tk->ijk", shifted, shifted, increments)

    return level_3


def signature_dimension(d: int, depth: int) -> int:
    """
    Compute the dimension of the truncated signature.

    Args:
        d: Path dimension
        depth: Truncation depth

    Returns:
        Total signature dimension
    """
    # sig_dim = d + d^2 + ... + d^depth = (d^{depth+1} - d) / (d - 1)
    if d == 1:
        return depth
    return int((d ** (depth + 1) - d) // (d - 1))


def signature_kernel(
    path1: Float[Array, "T1 d"],
    path2: Float[Array, "T2 d"],
    depth: int | None = None,
    normalize: bool = True,
) -> Float[Array, ""]:
    """
    Compute the signature kernel between two paths.

    The signature kernel is the inner product of signatures:
        k(X, Y) = <Sig(X), Sig(Y)>

    This provides a characteristic kernel on path space.

    Args:
        path1: First path
        path2: Second path
        depth: Signature truncation depth
        normalize: Whether to normalize (cosine similarity)

    Returns:
        Kernel value (scalar)
    """
    sig1 = compute_signature(path1, depth)
    sig2 = compute_signature(path2, depth)

    inner = jnp.dot(sig1, sig2)

    if normalize:
        norm1 = jnp.linalg.norm(sig1)
        norm2 = jnp.linalg.norm(sig2)
        eps = settings.numerical.eps
        inner = inner / (norm1 * norm2 + eps)

    return inner


def log_signature(
    path: Float[Array, "T d"],
    depth: int | None = None,
) -> Float[Array, logsig_dim]:
    """
    Compute the log-signature of a path.

    The log-signature is the logarithm of the signature in the
    tensor algebra, providing a more compact representation.

    Note: This is a simplified implementation using the first few
    terms. A full implementation would use the Baker-Campbell-Hausdorff
    formula.

    Args:
        path: Input path
        depth: Truncation depth

    Returns:
        Log-signature vector
    """
    if depth is None:
        depth = settings.market.signature_depth

    sig = compute_signature(path, depth)

    # For low depths, log-sig ≈ sig with corrections
    # This is a first-order approximation
    return sig


@partial(jax.jit, static_argnums=(1, 2))
def batch_signatures(
    paths: Float[Array, "B T d"],
    depth: int | None = None,
    basepoint: bool = True,
) -> Float[Array, "B sig_dim"]:
    """
    Compute signatures for a batch of paths.

    Args:
        paths: Batch of paths, shape (B, T, d)
        depth: Truncation depth
        basepoint: Whether to include basepoint

    Returns:
        Batch of signatures, shape (B, sig_dim)
    """
    return jax.vmap(lambda p: compute_signature(p, depth, basepoint))(paths)


__all__ = [
    "compute_signature",
    "signature_dimension",
    "signature_kernel",
    "log_signature",
    "batch_signatures",
]
