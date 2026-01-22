"""
Latent Neural SDE Models
=========================

Variational latent SDE models for generative modeling of time series.

Following Kidger (2022) equation (4.4), the complete architecture is:

    y(0) = ζ_θ(v),                                    # Initial condition network
    dy(t) = μ_θ(t, y(t)) dt + σ_θ(t, y(t)) ∘ dw(t),  # Latent SDE dynamics
    x(t) = α_θ y(t) + β_θ,                            # Affine readout

where:
- v ~ N(0, I_{d_v}) is initial noise
- y(t) ∈ R^{d_y} is the latent/hidden state
- x(t) ∈ R^{d_x} is the observed output
- ζ_θ: R^{d_v} → R^{d_y} is the initial condition network
- μ_θ, σ_θ: neural networks for drift and diffusion
- α_θ ∈ R^{d_x × d_y}, β_θ ∈ R^{d_x} are the affine readout parameters

Components:
- Encoder: q(z₀|x) maps observations to initial latent distribution (variational)
- InitialNet: ζ_θ(v) maps noise to initial latent state (prior/generative)
- Decoder/AffineReadout: p(x|z) maps latent paths to observations
- Prior: p(z) defined by the SDE dynamics

Training uses the ELBO (variational lower bound):
    L = E_q[log p(x|z)] - KL(q(z₀|x) || p(z₀))

References:
    Kidger, P. (2022). On neural differential equations. Chapter 4.
    Li, X., et al. (2020). Scalable gradients for stochastic differential equations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from src.models.sde import NeuralSDE


class LatentDistribution(NamedTuple):
    """Parameterization of latent Gaussian distribution."""

    mean: Float[Array, " d"]
    log_std: Float[Array, " d"]

    def sample(self, key: PRNGKeyArray) -> Float[Array, " d"]:
        """Sample from the distribution using reparameterization."""
        eps = jax.random.normal(key, self.mean.shape)
        return self.mean + jnp.exp(self.log_std) * eps

    def kl_divergence(self, prior_mean: Float[Array, " d"] | None = None) -> Float[Array, ""]:
        """Compute KL divergence to standard normal or specified prior."""
        if prior_mean is None:
            prior_mean = jnp.zeros_like(self.mean)

        # KL(q||p) for Gaussians
        var = jnp.exp(2 * self.log_std)
        kl = 0.5 * jnp.sum(var + (self.mean - prior_mean) ** 2 - 1 - 2 * self.log_std)
        return kl


class InitialNet(eqx.Module):
    """
    Initial condition network ζ_θ: R^{d_v} → R^{d_y}.

    Maps noise v ~ N(0, I) to the initial latent state y(0) = ζ_θ(v).
    This is used for **prior sampling/generation** (not variational inference).

    From Kidger (2022) equation (4.4):
        "There must be an additional source of noise for the initial condition,
        passed through a nonlinear ζ_θ, as x(0) = α_θ ζ_θ(v) + β_θ does not
        depend on the Brownian noise w."

    This ensures the generated samples have properly distributed initial conditions
    that the model learns, rather than sampling directly from N(0, I).
    """

    layers: list[eqx.nn.Linear]
    activation: Callable[[Array], Array]
    noise_dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        noise_dim: int,
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize initial condition network.

        Args:
            noise_dim: Dimension of input noise v (d_v)
            latent_dim: Dimension of latent space (d_y)
            hidden_dims: Hidden layer dimensions (default: [64, 64])
            key: JAX PRNG key
        """
        if hidden_dims is None:
            hidden_dims = [64, 64]

        self.noise_dim = noise_dim
        self.latent_dim = latent_dim
        self.activation = jax.nn.silu

        all_dims = [noise_dim, *hidden_dims, latent_dim]
        keys = jax.random.split(key, len(all_dims) - 1)

        self.layers = [
            eqx.nn.Linear(all_dims[i], all_dims[i + 1], key=keys[i])
            for i in range(len(all_dims) - 1)
        ]

    def __call__(self, v: Float[Array, " d_v"]) -> Float[Array, " d_y"]:
        """
        Map noise to initial latent state.

        Args:
            v: Input noise sampled from N(0, I)

        Returns:
            Initial latent state y(0) = ζ_θ(v)
        """
        h = v
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))
        return self.layers[-1](h)


class AffineReadout(eqx.Module):
    """
    Affine readout layer: x(t) = α_θ y(t) + β_θ.

    From Kidger (2022) equation (4.4), this is the theory-aligned projection
    from latent space to observation space. The affine form is the **minimum
    structure** required:
        - α_θ ∈ R^{d_x × d_y} is the projection matrix
        - β_θ ∈ R^{d_x} is the bias

    "The solution y represents hidden state. If it were the output, then
    future evolution would satisfy a Markov property which need not be true
    in general. This is the reason for the additional readout operation to x."
    """

    alpha: Float[Array, "d_x d_y"]  # Projection matrix
    beta: Float[Array, " d_x"]  # Bias vector

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize affine readout.

        Args:
            latent_dim: Dimension of latent space (d_y)
            output_dim: Dimension of observations (d_x)
            key: JAX PRNG key
        """
        # Initialize α as scaled random, β as zeros (standard practice)
        self.alpha = jax.random.normal(key, (output_dim, latent_dim)) * 0.1
        self.beta = jnp.zeros(output_dim)

    def __call__(self, y: Float[Array, "... d_y"]) -> Float[Array, "... d_x"]:
        """
        Apply affine readout.

        Args:
            y: Latent state(s)

        Returns:
            Observed output x = α y + β
        """
        return y @ self.alpha.T + self.beta


class Encoder(eqx.Module):
    """
    Variational encoder for initial latent distribution.

    Maps a sequence of observations to the parameters of q(z₀|x).
    Uses a recurrent architecture to process variable-length sequences.

    This is used during **training** (variational inference), not generation.
    For generation, use InitialNet instead.
    """

    input_proj: eqx.nn.Linear
    rnn: eqx.nn.GRUCell
    mean_head: eqx.nn.Linear
    logstd_head: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize encoder.

        Args:
            input_dim: Dimension of input observations
            hidden_dim: Hidden dimension of RNN
            latent_dim: Dimension of latent space
            key: JAX PRNG key
        """
        keys = jax.random.split(key, 4)

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.input_proj = eqx.nn.Linear(input_dim, hidden_dim, key=keys[0])
        self.rnn = eqx.nn.GRUCell(hidden_dim, hidden_dim, key=keys[1])
        self.mean_head = eqx.nn.Linear(hidden_dim, latent_dim, key=keys[2])
        self.logstd_head = eqx.nn.Linear(hidden_dim, latent_dim, key=keys[3])

    def __call__(
        self,
        xs: Float[Array, "T d"],
    ) -> LatentDistribution:
        """
        Encode observations to latent distribution.

        Args:
            xs: Observation sequence of shape (T, input_dim)

        Returns:
            LatentDistribution parameterizing q(z₀|x)
        """
        # Project inputs
        projected = jax.vmap(self.input_proj)(xs)

        # Run RNN backwards (encode from end to start)
        def scan_fn(h: Array, x: Array) -> tuple[Array, None]:
            h_new = self.rnn(x, h)
            return h_new, None

        h0 = jnp.zeros(self.hidden_dim)
        final_h, _ = jax.lax.scan(scan_fn, h0, projected[::-1])

        # Compute distribution parameters
        mean = self.mean_head(final_h)
        log_std = self.logstd_head(final_h)

        # Clamp log_std for stability
        log_std = jnp.clip(log_std, -5.0, 2.0)

        return LatentDistribution(mean=mean, log_std=log_std)


class Decoder(eqx.Module):
    """
    Observation decoder mapping latent paths to observations.

    Implements p(x_t | z_t) as a Gaussian with learned mean.
    """

    layers: list[eqx.nn.Linear]
    activation: Callable[[Array], Array]
    output_dim: int = eqx.field(static=True)

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize decoder.

        Args:
            latent_dim: Dimension of latent space
            hidden_dims: Hidden layer dimensions
            output_dim: Dimension of observations
            key: JAX PRNG key
        """
        self.output_dim = output_dim
        self.activation = jax.nn.silu

        keys = jax.random.split(key, len(hidden_dims) + 1)

        layers = []
        input_dim = latent_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(eqx.nn.Linear(input_dim, hidden_dim, key=keys[i]))
            input_dim = hidden_dim

        layers.append(eqx.nn.Linear(input_dim, output_dim, key=keys[-1]))

        self.layers = layers

    def __call__(
        self,
        z: Float[Array, "... latent_dim"],
    ) -> Float[Array, "... output_dim"]:
        """
        Decode latent states to observations.

        Args:
            z: Latent states

        Returns:
            Decoded observations (means of p(x|z))
        """
        h = z
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))
        return self.layers[-1](h)


class LatentSDE(eqx.Module):
    """
    Complete Latent Neural SDE model following Kidger (2022) equation (4.4).

    Architecture:
        y(0) = ζ_θ(v),                                    # InitialNet (prior)
        dy(t) = μ_θ(t, y(t)) dt + σ_θ(t, y(t)) ∘ dw(t),  # Neural SDE
        x(t) = α_θ y(t) + β_θ,                            # Readout

    Combines:
    - Encoder: q(z₀|x) for variational inference (training)
    - InitialNet: ζ_θ(v) for prior sampling (generation)
    - Neural SDE: latent dynamics μ_θ, σ_θ
    - Decoder: observation likelihood (MLP or affine)

    Training uses the ELBO:
        L = E_q[log p(x|z)] - KL(q(z₀|x) || p(z₀))
    """

    encoder: Encoder
    initial_net: InitialNet  # ζ_θ for prior sampling
    sde: NeuralSDE
    decoder: Decoder
    latent_dim: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)  # d_v for initial noise

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 64,
        noise_dim: int | None = None,
        sde_hidden_dims: list[int] | None = None,
        use_affine_readout: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize Latent SDE.

        Args:
            input_dim: Dimension of observations (d_x)
            latent_dim: Dimension of latent space (d_y)
            hidden_dim: Hidden dimension for encoder/decoder
            noise_dim: Dimension of initial noise v (d_v), defaults to latent_dim
            sde_hidden_dims: Hidden dimensions for SDE networks
            use_affine_readout: If True, use simple affine readout (theory-aligned)
                               If False, use MLP decoder (more expressive)
            key: JAX PRNG key
        """
        keys = jax.random.split(key, 4)

        self.latent_dim = latent_dim
        self.noise_dim = noise_dim if noise_dim is not None else latent_dim

        # Variational encoder q(z₀|x) - used during training
        self.encoder = Encoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            key=keys[0],
        )

        # Initial condition network ζ_θ - used for generation from prior
        self.initial_net = InitialNet(
            noise_dim=self.noise_dim,
            latent_dim=latent_dim,
            hidden_dims=[hidden_dim, hidden_dim],
            key=keys[1],
        )

        # Neural SDE for latent dynamics
        self.sde = NeuralSDE(
            state_dim=latent_dim,
            noise_dim=latent_dim,
            hidden_dims=sde_hidden_dims,
            key=keys[2],
        )

        # Observation decoder/readout
        if use_affine_readout:
            # Theory-aligned affine: x(t) = α_θ y(t) + β_θ
            self.decoder = AffineReadout(  # type: ignore[assignment]
                latent_dim=latent_dim,
                output_dim=input_dim,
                key=keys[3],
            )
        else:
            # More expressive MLP decoder
            self.decoder = Decoder(
                latent_dim=latent_dim,
                hidden_dims=[hidden_dim, hidden_dim],
                output_dim=input_dim,
                key=keys[3],
            )

    def __call__(
        self,
        ts: Float[Array, " T"],
        xs: Float[Array, "T d"],
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "T d"], Float[Array, ""]]:
        """
        Forward pass computing reconstruction and KL divergence.

        Args:
            ts: Time points
            xs: Observations
            key: PRNG key

        Returns:
            Tuple of (reconstructions, KL divergence)
        """
        key1, key2 = jax.random.split(key)

        # Encode to latent distribution
        q_z0 = self.encoder(xs)

        # Sample initial latent state
        z0 = q_z0.sample(key1)

        # Evolve through SDE
        z_path = self.sde(ts, z0, key=key2)

        # Decode to observations
        x_recon = jax.vmap(self.decoder)(z_path)

        # KL divergence
        kl = q_z0.kl_divergence()

        return x_recon, kl

    def generate(
        self,
        ts: Float[Array, " T"],
        num_samples: int,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "N T d"]:
        """
        Generate samples from the prior using Kidger (2022) equation (4.4).

        The generation process follows:
            v ~ N(0, I_{d_v})           # Sample initial noise
            y(0) = ζ_θ(v)               # Transform through InitialNet
            dy(t) = μ_θ dt + σ_θ dW_t   # Evolve through SDE
            x(t) = decoder(y(t))        # Project to observation space

        Args:
            ts: Time points
            num_samples: Number of samples
            key: PRNG key

        Returns:
            Generated observation sequences of shape (num_samples, T, d_x)
        """
        key1, key2 = jax.random.split(key)

        # Sample initial noise v ~ N(0, I_{d_v})
        vs = jax.random.normal(key1, (num_samples, self.noise_dim))

        # Transform to initial latent state: y(0) = ζ_θ(v)
        z0s = jax.vmap(self.initial_net)(vs)

        # Generate latent paths through SDE
        keys = jax.random.split(key2, num_samples)
        z_paths = jax.vmap(lambda z0, k: self.sde(ts, z0, key=k))(z0s, keys)

        # Decode to observations: x(t) = decoder(y(t))
        return jax.vmap(jax.vmap(self.decoder))(z_paths)


__all__ = [
    "LatentDistribution",
    "InitialNet",
    "AffineReadout",
    "Encoder",
    "Decoder",
    "LatentSDE",
]
