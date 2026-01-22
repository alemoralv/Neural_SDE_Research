"""
Deep Hedging Implementation
============================

Neural network-based hedging of derivatives using reinforcement learning principles.
The agent learns to optimally hedge a derivative by interacting with simulated
market paths from a trained Neural SDE.

Mathematical Framework:
-----------------------
The hedging problem is framed as minimizing risk-adjusted terminal PnL:

    min_θ  𝔼[ U(V_T - H(S_T)) ]

where:
    - V_T is the hedging portfolio value at maturity
    - H(S_T) is the derivative payoff
    - U is a risk measure (here: entropic utility)

Portfolio Dynamics:
    V_t = V_{t-1} + δ_{t-1} · ΔS_t - c · |Δδ_t| · S_t

where:
    - δ_t ∈ [0, 1] is the hedge ratio (position in the underlying)
    - ΔS_t = S_t - S_{t-1} is the price increment
    - c is the transaction cost (in basis points)

Entropic Utility:
    U_γ(x) = -1/γ · log(𝔼[e^{-γx}])

This is equivalent to optimizing the certainty equivalent under
exponential utility, accounting for higher moments of the PnL distribution.

References:
    - Buehler et al. "Deep Hedging" (2019)
    - Carbonneau & Godin "Equal Risk Pricing of Derivatives" (2021)
    - Cao et al. "Deep Hedging under Rough Volatility" (2021)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray
from loguru import logger
from pydantic import BaseModel, Field
from tqdm import tqdm

from src.models.sde import NeuralSDE


# =============================================================================
# Configuration
# =============================================================================


class HedgerConfig(BaseModel):
    """Configuration for the Deep Hedging agent and training."""

    # Agent architecture
    hidden_dim: int = Field(default=64, ge=8, description="Hidden state dimension for RNN")
    num_layers: int = Field(default=2, ge=1, description="Number of RNN layers")
    use_gru: bool = Field(default=True, description="Use GRU (True) or LSTM (False)")

    # Trading constraints
    position_limit: float = Field(
        default=1.0, gt=0, description="Maximum absolute position (normalized)"
    )
    allow_short: bool = Field(default=True, description="Allow short positions")

    # Risk parameters
    risk_aversion: float = Field(
        default=1.0, gt=0, description="Risk aversion coefficient γ for entropic utility"
    )
    transaction_cost_bps: float = Field(
        default=5.0, ge=0, description="Transaction cost in basis points"
    )
    smoothing_weight: float = Field(
        default=0.1,
        ge=0,
        description="Weight λ for smoothing regularization. Higher values = smoother hedge ratios",
    )

    # Training parameters
    learning_rate: float = Field(default=1e-3, gt=0, description="Learning rate")
    batch_size: int = Field(default=256, ge=1, description="Batch size (number of paths)")
    num_epochs: int = Field(default=100, ge=1, description="Number of training epochs")
    log_every: int = Field(default=10, ge=1, description="Log every N epochs")

    # Simulation parameters
    num_time_steps: int = Field(default=252, ge=2, description="Number of time steps")
    maturity: float = Field(default=1.0, gt=0, description="Time to maturity (years)")
    
    # Stock data scaling (for converting log-prices to raw prices)
    # S_0 is the reference price: raw_price = S_0 * exp(log_price)
    S_0: float | None = Field(default=None, description="Reference price S_0 for stock data. If None, prices are used as-is (TIIE mode).")
    
    model_config = {"arbitrary_types_allowed": True}


class HedgingResult(NamedTuple):
    """Container for hedging simulation results."""

    pnl: Float[Array, " N"]  # Terminal PnL for each path
    portfolio_values: Float[Array, "N T"]  # Portfolio value trajectory
    positions: Float[Array, "N T"]  # Hedge positions over time
    payoffs: Float[Array, " N"]  # Derivative payoffs
    mean_pnl: float
    std_pnl: float
    var_95: float  # Value at Risk (95%)
    cvar_95: float  # Conditional VaR (95%)


# =============================================================================
# Payoff Functions
# =============================================================================


def EuropeanCallPayoff(
    strike: float,
    notional: float = 1.0,
) -> Callable[[Float[Array, "... d"]], Float[Array, "..."]]:
    """
    Create a European call option payoff function.

    Payoff = max(S_T - K, 0) * notional

    Args:
        strike: Strike price K
        notional: Contract notional (multiplier)

    Returns:
        Callable that computes payoff given terminal prices

    Example:
        >>> payoff_fn = EuropeanCallPayoff(strike=100.0)
        >>> payoff = payoff_fn(jnp.array([105.0, 95.0, 110.0]))
        >>> # payoff = [5.0, 0.0, 10.0]
    """

    def payoff(S_T: Float[Array, "... d"]) -> Float[Array, "..."]:
        # Use first dimension as underlying price if multi-dimensional
        if S_T.ndim > 1:
            underlying = S_T[..., 0]
        else:
            underlying = S_T
        return notional * jax.nn.relu(underlying - strike)

    return payoff


def EuropeanPutPayoff(
    strike: float,
    notional: float = 1.0,
) -> Callable[[Float[Array, "... d"]], Float[Array, "..."]]:
    """
    Create a European put option payoff function.

    Payoff = max(K - S_T, 0) * notional

    Args:
        strike: Strike price K
        notional: Contract notional (multiplier)

    Returns:
        Callable that computes payoff given terminal prices
    """

    def payoff(S_T: Float[Array, "... d"]) -> Float[Array, "..."]:
        if S_T.ndim > 1:
            underlying = S_T[..., 0]
        else:
            underlying = S_T
        return notional * jax.nn.relu(strike - underlying)

    return payoff


def SwapPayoff(
    fixed_rate: float,
    notional: float = 1.0,
    pay_fixed: bool = True,
) -> Callable[[Float[Array, "... d"]], Float[Array, "..."]]:
    """
    Create a simple interest rate swap payoff function.

    For a pay-fixed swap:
        Payoff = (S_T - K) * notional  (receive floating, pay fixed)

    For a receive-fixed swap:
        Payoff = (K - S_T) * notional  (receive fixed, pay floating)

    Args:
        fixed_rate: Fixed rate K (e.g., 0.05 for 5%)
        notional: Contract notional
        pay_fixed: If True, pay fixed and receive floating

    Returns:
        Callable that computes swap value given terminal rate
    """

    def payoff(S_T: Float[Array, "... d"]) -> Float[Array, "..."]:
        if S_T.ndim > 1:
            floating_rate = S_T[..., 0]
        else:
            floating_rate = S_T

        if pay_fixed:
            return notional * (floating_rate - fixed_rate)
        else:
            return notional * (fixed_rate - floating_rate)

    return payoff


# =============================================================================
# Deep Hedging Agent
# =============================================================================


class DeepHedgingAgent(eqx.Module):
    """
    Neural network agent for learning optimal hedging strategies.

    The agent uses a recurrent architecture (GRU/LSTM) to maintain a summary
    of market history, combined with current market information to output
    the optimal hedge position.

    Architecture:
        Input features: [Y_t, δ_{t-1}, τ_t, ΔY_t]
            - Y_t: Current market observable (e.g., price level)
            - δ_{t-1}: Previous hedge position
            - τ_t: Time to maturity
            - ΔY_t: Price change (momentum signal)

        Processing:
            1. Feature projection → input embedding
            2. RNN (GRU/LSTM) → hidden state update
            3. Output MLP → hedge position δ_t

    Attributes:
        input_proj: Linear projection of input features
        rnn_cells: List of GRU/LSTM cells for sequential processing
        output_net: MLP mapping hidden state to hedge position
        hidden_dim: Dimension of RNN hidden state
        market_dim: Dimension of market observables
        use_gru: Whether using GRU (True) or LSTM (False)
        position_limit: Maximum absolute position
        allow_short: Whether short positions are allowed
    """

    input_proj: eqx.nn.Linear
    rnn_cells: list[eqx.nn.GRUCell | eqx.nn.LSTMCell]
    output_net: eqx.nn.MLP
    hidden_dim: int = eqx.field(static=True)
    market_dim: int = eqx.field(static=True)
    use_gru: bool = eqx.field(static=True)
    position_limit: float = eqx.field(static=True)
    allow_short: bool = eqx.field(static=True)

    def __init__(
        self,
        market_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        use_gru: bool = True,
        position_limit: float = 1.0,
        allow_short: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Initialize the Deep Hedging agent.

        Args:
            market_dim: Dimension of market observables (state_dim of SDE)
            hidden_dim: Hidden state dimension for RNN
            num_layers: Number of stacked RNN layers
            use_gru: Use GRU (True) or LSTM (False)
            position_limit: Maximum absolute hedge position
            allow_short: Allow negative (short) positions
            key: JAX PRNG key
        """
        self.hidden_dim = hidden_dim
        self.market_dim = market_dim
        self.use_gru = use_gru
        self.position_limit = position_limit
        self.allow_short = allow_short

        keys = jax.random.split(key, num_layers + 2)

        # Input features: [Y_t (market_dim), δ_{t-1} (1), τ (1), ΔY_t (market_dim)]
        input_size = 2 * market_dim + 2

        # Project input to hidden dimension
        self.input_proj = eqx.nn.Linear(
            in_features=input_size,
            out_features=hidden_dim,
            key=keys[0],
        )

        # Stack of RNN cells
        self.rnn_cells = []
        for i in range(num_layers):
            if use_gru:
                cell = eqx.nn.GRUCell(
                    input_size=hidden_dim,
                    hidden_size=hidden_dim,
                    key=keys[i + 1],
                )
            else:
                cell = eqx.nn.LSTMCell(
                    input_size=hidden_dim,
                    hidden_size=hidden_dim,
                    key=keys[i + 1],
                )
            self.rnn_cells.append(cell)

        # Output network: hidden state → hedge position
        self.output_net = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim // 2,
            depth=2,
            activation=jax.nn.tanh,
            key=keys[-1],
        )
        
        # ZERO INITIALIZATION FIX ("The Lobotomy")
        # Initialize the final layer with weight=0, bias=0
        # This ensures: sigmoid(0) = 0.5, so agent starts at Delta = 0.5 (ATM)
        # The agent must LEARN to move to 1.0 or 0.0 via gradient descent
        # This prevents the "Initial Saturation" trap where random weights
        # cause sigmoid to output ~0 or ~1 immediately
        self.output_net = eqx.tree_at(
            lambda net: net.layers[-1].weight,
            self.output_net,
            jnp.zeros_like(self.output_net.layers[-1].weight),
        )
        self.output_net = eqx.tree_at(
            lambda net: net.layers[-1].bias,
            self.output_net,
            jnp.zeros_like(self.output_net.layers[-1].bias),
        )

    def init_hidden(self, batch_size: int = 1) -> list[Array | tuple[Array, Array]]:
        """
        Initialize RNN hidden states.

        Args:
            batch_size: Number of parallel paths

        Returns:
            List of hidden states for each RNN layer
        """
        hidden_states = []
        for _ in self.rnn_cells:
            if self.use_gru:
                # GRU: single hidden state
                h = jnp.zeros((batch_size, self.hidden_dim))
                hidden_states.append(h)
            else:
                # LSTM: (hidden, cell) tuple
                h = jnp.zeros((batch_size, self.hidden_dim))
                c = jnp.zeros((batch_size, self.hidden_dim))
                hidden_states.append((h, c))
        return hidden_states

    def __call__(
        self,
        y_t: Float[Array, " d"],
        delta_prev: Float[Array, ""],
        tau: Float[Array, ""],
        delta_y: Float[Array, " d"],
        hidden_states: list[Array | tuple[Array, Array]],
    ) -> tuple[Float[Array, ""], list[Array | tuple[Array, Array]]]:
        """
        Compute optimal hedge position for current timestep.

        Args:
            y_t: Current market observable, shape (market_dim,)
            delta_prev: Previous hedge position, scalar
            tau: Time to maturity, scalar
            delta_y: Price change since last step, shape (market_dim,)
            hidden_states: List of RNN hidden states

        Returns:
            Tuple of:
                - New hedge position δ_t (scalar in [-position_limit, position_limit] or [0, position_limit])
                - Updated hidden states
        """
        # Construct input features
        # [Y_t, δ_{t-1}, τ, ΔY_t]
        features = jnp.concatenate([
            y_t,
            jnp.atleast_1d(delta_prev),
            jnp.atleast_1d(tau),
            delta_y,
        ])

        # Project to hidden dimension
        x = jax.nn.tanh(self.input_proj(features))

        # Process through RNN layers
        new_hidden_states = []
        for i, cell in enumerate(self.rnn_cells):
            if self.use_gru:
                h = hidden_states[i]
                new_h = cell(x, h)
                x = new_h
                new_hidden_states.append(new_h)
            else:
                h, c = hidden_states[i]
                new_h, new_c = cell(x, (h, c))
                x = new_h
                new_hidden_states.append((new_h, new_c))

        # Output hedge position
        raw_output = self.output_net(x)

        # FORCE SIGMOID ARCHITECTURE for hedging
        # For deep hedging, we typically want delta in [0, 1] (long only)
        # Using sigmoid ensures:
        #   - Output is bounded to [0, position_limit]
        #   - With zero-init: sigmoid(0) = 0.5 (neutral starting point)
        #   - Agent must LEARN to move away from 0.5
        #
        # Even if allow_short=True, we use sigmoid for stability
        # The agent can learn to stay near 0 (no hedge) or near 1 (full hedge)
        delta = self.position_limit * jax.nn.sigmoid(raw_output[0])

        return delta, new_hidden_states

    def forward_pass(
        self,
        prices: Float[Array, "T d"],
        maturities: Float[Array, " T"],
        initial_position: float = 0.0,
    ) -> Float[Array, " T"]:
        """
        Run forward pass over entire price path to get hedge positions.

        Uses jax.lax.scan for efficient sequential computation.

        Args:
            prices: Price path, shape (T, market_dim)
            maturities: Time to maturity at each step, shape (T,)
            initial_position: Starting hedge position

        Returns:
            Hedge positions at each timestep, shape (T,)
        """
        # Initialize hidden states (batch_size=1, will squeeze later)
        hidden_states = [h.squeeze(0) if h.ndim > 1 else h for h in self.init_hidden(1)]
        # Handle LSTM tuple states
        hidden_states = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in self.init_hidden(1)
        ]

        # Compute price changes (prepend zero for first step)
        delta_prices = jnp.diff(prices, axis=0, prepend=prices[:1])

        def scan_fn(
            carry: tuple[Float[Array, ""], list],
            inputs: tuple[Float[Array, " d"], Float[Array, ""], Float[Array, " d"]],
        ) -> tuple[tuple[Float[Array, ""], list], Float[Array, ""]]:
            delta_prev, hidden = carry
            y_t, tau, delta_y = inputs

            delta_new, new_hidden = self(y_t, delta_prev, tau, delta_y, hidden)
            return (delta_new, new_hidden), delta_new

        initial_carry = (jnp.array(initial_position), hidden_states)
        inputs = (prices, maturities, delta_prices)

        _, positions = jax.lax.scan(scan_fn, initial_carry, inputs)

        return positions


# =============================================================================
# Entropic Loss and Hedging Simulation
# =============================================================================


def entropic_risk_measure(
    pnl: Float[Array, " N"],
    risk_aversion: float = 1.0,
) -> Float[Array, ""]:
    """
    Compute entropic risk measure (certainty equivalent under exponential utility).

    ρ_γ(PnL) = (1/γ) · log(𝔼[e^{-γ · PnL}])

    This is the negative certainty equivalent. Can be negative when PnL is positive.

    Properties:
        - γ → 0: Approaches risk-neutral expectation
        - γ → ∞: Approaches worst-case (minimax) loss
        - γ > 0: Penalizes negative skewness and fat tails

    Args:
        pnl: Terminal PnL values, shape (N,) for N sample paths
        risk_aversion: Risk aversion coefficient γ > 0

    Returns:
        Entropic risk measure (scalar, can be negative if PnL > 0)

    Note:
        Uses log-sum-exp trick for numerical stability.
    """
    N = pnl.shape[0]
    # Log-sum-exp for stability
    return (jax.scipy.special.logsumexp(-risk_aversion * pnl) - jnp.log(N)) / risk_aversion


def entropic_loss(
    pnl: Float[Array, " N"],
    risk_aversion: float = 1.0,
    baseline_pnl: Float[Array, " N"] | None = None,
) -> Float[Array, ""]:
    """
    Compute normalized entropic loss (always non-negative).

    This is the entropic risk measure relative to a baseline (unhedged position),
    ensuring the loss follows the standard ML convention: L ≥ 0.

    L_γ(PnL) = ρ_γ(PnL_hedged) - ρ_γ(PnL_baseline) + max(0, -ρ_γ(PnL_hedged))

    When baseline is not provided, uses a soft lower bound to ensure L ≥ 0:
    L_γ(PnL) = softplus(ρ_γ(PnL))

    This ensures:
        - L = 0 when ρ_γ → -∞ (perfect hedging with infinite positive PnL)
        - L > 0 for imperfect hedging
        - L → ∞ for catastrophic losses

    Args:
        pnl: Terminal PnL values, shape (N,) for N sample paths
        risk_aversion: Risk aversion coefficient γ > 0
        baseline_pnl: Optional baseline PnL (e.g., unhedged position)

    Returns:
        Entropic loss (scalar, always ≥ 0)
    """
    hedged_risk = entropic_risk_measure(pnl, risk_aversion)

    if baseline_pnl is not None:
        # Relative loss: how much worse/better than baseline
        baseline_risk = entropic_risk_measure(baseline_pnl, risk_aversion)
        # Loss = improvement needed to match baseline (clamped to ≥ 0)
        return jnp.maximum(0.0, hedged_risk - baseline_risk)
    else:
        # Use softplus to ensure non-negative: softplus(x) = log(1 + exp(x))
        # This smoothly maps (-∞, ∞) → (0, ∞)
        return jax.nn.softplus(hedged_risk)


def simulate_hedging_pnl(
    agent: DeepHedgingAgent,
    prices: Float[Array, "N T d"],
    payoff_fn: Callable[[Float[Array, "N d"]], Float[Array, " N"]],
    transaction_cost_bps: float = 5.0,
    initial_position: float = 0.0,
    maturity: float = 1.0,
    strike: float | None = None,
    S_0: float | None = None,
) -> tuple[Float[Array, " N"], Float[Array, "N T"], Float[Array, "N T"]]:
    """
    Simulate hedging strategy over a batch of price paths.

    Portfolio dynamics (Fixed Income convention):
        V_t = V_{t-1} + δ_{t-1} · ΔS_t - c · |Δδ_t|

    where c = transaction_cost_bps / 10000 and Notional = 1.0.

    MONEYNESS FIX: The agent receives normalized inputs:
        - log_moneyness = ln(S_t / K) - context-aware price level
        - tau_normalized = τ / T - normalized time to maturity
        - delta_prev - previous hedge position
        - delta_log_price - log price change for momentum signal

    This ensures the agent sees inputs in a consistent scale regardless
    of whether we're trading TIIE rates (~0.11) or stocks (~$190).
    
    STOCK DATA HANDLING:
        When S_0 is provided (stock data mode), prices are assumed to be 
        LOG-PRICES (y_t = ln(S_t/S_0)). We convert to raw prices:
            S_t = S_0 * exp(y_t)
        before computing log-moneyness = ln(S_t / K).

    Args:
        agent: Deep hedging agent
        prices: Batch of price paths, shape (N, T, d)
                For stocks: log-prices (y_t = ln(S_t/S_0))
                For TIIE: raw rates
        payoff_fn: Function computing derivative payoff from terminal prices
        transaction_cost_bps: Transaction cost in basis points (on notional)
        initial_position: Initial hedge position
        maturity: Total time to maturity (for computing τ)
        strike: Option strike price for log-moneyness normalization.
                If None, uses initial price as reference.
        S_0: Reference price for stock data. If provided, prices are treated
             as log-prices and converted to raw prices.

    Returns:
        Tuple of:
            - Terminal PnL, shape (N,)
            - Portfolio values, shape (N, T)
            - Hedge positions, shape (N, T)
    """
    N, T, d = prices.shape
    transaction_cost = transaction_cost_bps / 10000.0
    
    # For stock data: convert log-prices to raw prices
    # y_t = ln(S_t / S_0) => S_t = S_0 * exp(y_t)
    is_stock_mode = S_0 is not None
    if is_stock_mode:
        # Convert log-prices to raw prices for payoff and agent inputs
        raw_prices = S_0 * jnp.exp(prices)
    else:
        # TIIE mode: prices are already raw rates
        raw_prices = prices

    # Time to maturity at each step (decreasing)
    times = jnp.linspace(0, maturity, T)
    maturities = maturity - times  # τ_t = T - t
    
    # Reference price for normalization (strike or initial price)
    if strike is None:
        # Use initial raw price as reference (ATM assumption)
        reference_price = jnp.mean(raw_prices[:, 0, 0])
    else:
        reference_price = strike

    def simulate_single_path(
        path: Float[Array, "T d"],
    ) -> tuple[Float[Array, ""], Float[Array, " T"], Float[Array, " T"]]:
        """Simulate hedging for a single price path."""

        # Initialize
        hidden_states = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in agent.init_hidden(1)
        ]

        def step_fn(
            carry: tuple[Float[Array, ""], Float[Array, ""], list],
            inputs: tuple[Float[Array, " d"], Float[Array, " d"], Float[Array, ""]],
        ) -> tuple[tuple[Float[Array, ""], Float[Array, ""], list], tuple[Float[Array, ""], Float[Array, ""]]]:
            """Single timestep of hedging simulation."""
            V_prev, delta_prev, hidden = carry
            y_t, y_prev, tau = inputs

            # Price change (raw, for PnL computation)
            delta_S = y_t[0] - y_prev[0]  # Use first dimension as underlying
            
            # MONEYNESS FIX: Normalize agent inputs
            # Instead of raw prices, give context-aware inputs:
            #   1. Log-moneyness: ln(S_t / K) - tells agent how far from strike
            #   2. Normalized time: τ / T - tells agent how much time left
            #   3. Previous delta: δ_{t-1} - current position
            #   4. Log price change: ln(S_t / S_{t-1}) - momentum signal
            
            # Safe log-moneyness: handle small/zero prices
            # For TIIE rates (~0.11) and stocks (~$190), this stays stable
            safe_price = jnp.maximum(y_t[0], 1e-8)
            safe_ref = jnp.maximum(reference_price, 1e-8)
            safe_prev = jnp.maximum(y_prev[0], 1e-8)
            
            log_moneyness = jnp.log(safe_price / safe_ref)
            tau_normalized = tau / (maturity + 1e-8)  # Normalize to [0, 1]
            log_price_change = jnp.log(safe_price / safe_prev)
            
            # Clip extreme values for stability
            log_moneyness = jnp.clip(log_moneyness, -5.0, 5.0)
            log_price_change = jnp.clip(log_price_change, -1.0, 1.0)
            
            # Construct normalized agent input
            # Shape: (d,) where d = market_dim = state_dim of SDE
            # We pack: [log_moneyness, tau_normalized, log_price_change, 0, ...]
            agent_state = jnp.zeros(y_t.shape[0])
            agent_state = agent_state.at[0].set(log_moneyness)
            if y_t.shape[0] > 1:
                agent_state = agent_state.at[1].set(tau_normalized)
            if y_t.shape[0] > 2:
                agent_state = agent_state.at[2].set(log_price_change)
            
            # Delta for agent is the change in normalized state
            delta_agent = jnp.zeros(y_t.shape[0])
            delta_agent = delta_agent.at[0].set(log_price_change)

            # Compute new hedge position using normalized inputs
            delta_new, new_hidden = agent(agent_state, delta_prev, tau_normalized, delta_agent, hidden)

            # Portfolio update: V_t = V_{t-1} + δ_{t-1} · ΔS_t - costs
            # Note: PnL is still computed on RAW prices, not normalized
            hedge_pnl = delta_prev * delta_S
            trade_size = jnp.abs(delta_new - delta_prev)
            costs = transaction_cost * trade_size  # Notional = 1.0

            V_new = V_prev + hedge_pnl - costs

            return (V_new, delta_new, new_hidden), (V_new, delta_new)

        # Prepare inputs: current prices, previous prices, time-to-maturity
        # Shift prices to get (current, previous) pairs
        y_curr = path[1:]  # t = 1, ..., T-1
        y_prev = path[:-1]  # t = 0, ..., T-2
        taus = maturities[1:]  # τ at t = 1, ..., T-1

        # Initial state
        initial_V = jnp.array(0.0)
        initial_delta = jnp.array(initial_position)
        initial_carry = (initial_V, initial_delta, hidden_states)

        # Run simulation (from t=1 to T-1)
        _, (V_trajectory, delta_trajectory) = jax.lax.scan(
            step_fn,
            initial_carry,
            (y_curr, y_prev, taus),
        )

        # Prepend initial values
        V_full = jnp.concatenate([jnp.array([0.0]), V_trajectory])
        delta_full = jnp.concatenate([jnp.array([initial_position]), delta_trajectory])

        # Terminal PnL = V_T - Payoff(S_T)
        # Note: payoff_fn expects RAW prices, not log-prices
        terminal_price = path[-1]
        payoff = payoff_fn(terminal_price.reshape(1, -1))[0]
        terminal_pnl = V_full[-1] - payoff

        return terminal_pnl, V_full, delta_full

    # Vectorize over batch dimension
    # IMPORTANT: Use raw_prices (converted from log-prices for stock data)
    pnl, portfolio_values, positions = jax.vmap(simulate_single_path)(raw_prices)

    return pnl, portfolio_values, positions


def hedging_loss(
    agent: DeepHedgingAgent,
    sde: NeuralSDE,
    payoff_fn: Callable[[Float[Array, "N d"]], Float[Array, " N"]],
    ts: Float[Array, " T"],
    x0: Float[Array, " d"],
    transaction_cost_bps: float,
    risk_aversion: float,
    num_paths: int,
    *,
    key: PRNGKeyArray,
    smoothing_weight: float = 0.1,
    strike: float | None = None,
    S_0: float | None = None,
) -> tuple[Float[Array, ""], dict[str, Any]]:
    """
    Compute the hedging loss for training the Deep Hedging agent.

    This function:
    1. Simulates price paths using the (frozen) Neural SDE
    2. Runs the agent's hedging strategy on these paths
    3. Computes the entropic loss on terminal PnL
    4. Adds a smoothing regularization term to encourage stable hedge ratios

    Loss function:
        L = Entropic_Risk(PnL) + λ * Smoothness_Penalty

    where:
        Smoothness_Penalty = mean((δ_t - δ_{t-1})^2)

    The smoothing term penalizes rapid changes in hedge position, encouraging
    the agent to trade only when the hedging benefit outweighs both the
    transaction cost AND the movement penalty. This produces visually smooth,
    executable strategies.

    Args:
        agent: Deep hedging agent (trainable)
        sde: Neural SDE market model (frozen)
        payoff_fn: Derivative payoff function
        ts: Time points for simulation
        x0: Initial market state
        transaction_cost_bps: Transaction cost in basis points
        risk_aversion: Risk aversion coefficient γ
        num_paths: Number of Monte Carlo paths
        key: JAX PRNG key
        smoothing_weight: Weight λ for smoothing regularization (default: 0.1)

    Returns:
        Tuple of (loss, metrics_dict)
    """
    # Generate market paths using the SDE (no gradients through SDE)
    prices = jax.lax.stop_gradient(
        sde.sample_paths(ts, x0, num_paths, key=key)
    )  # Shape: (N, T, d)

    # Keep maturity as JAX array for JIT compatibility
    maturity = ts[-1] - ts[0]

    # Simulate hedging
    # Pass S_0 for stock data to convert log-prices to raw prices
    pnl, portfolio_values, positions = simulate_hedging_pnl(
        agent,
        prices,
        payoff_fn,
        transaction_cost_bps=transaction_cost_bps,
        maturity=maturity,
        strike=strike,
        S_0=S_0,
    )

    # Compute unhedged PnL as baseline (short option, no hedge)
    payoffs = jax.vmap(lambda p: payoff_fn(p[-1].reshape(1, -1))[0])(prices)
    unhedged_pnl = -payoffs  # Short the option

    # ================================================================
    # SCALE-INVARIANT LOSS: Normalize PnL by initial price
    # ================================================================
    # This prevents gradient explosion when moving from TIIE (PnL~0.01)
    # to stocks (PnL~50.0). The exponential e^{-γ*PnL} would explode for
    # large PnL, causing gradient explosion and weight collapse.
    #
    # By normalizing to percentage returns, we have scale-invariant utility:
    #   pct_pnl = raw_pnl / S_0
    #
    # This means we maximize utility of *returns*, not utility of *dollars*.
    initial_price = S_0 if S_0 is not None else jnp.abs(x0[0]) + 1e-8
    pct_pnl = pnl / initial_price
    pct_unhedged_pnl = unhedged_pnl / initial_price

    # Compute entropic risk measures on percentage PnL
    hedged_risk = entropic_risk_measure(pct_pnl, risk_aversion)
    unhedged_risk = entropic_risk_measure(pct_unhedged_pnl, risk_aversion)

    # Compute normalized entropic loss (always non-negative)
    # Loss = 0 means perfect hedge, Loss > 0 means room for improvement
    entropic_loss_val = entropic_loss(pct_pnl, risk_aversion, baseline_pnl=pct_unhedged_pnl)

    # Compute smoothing penalty: mean squared position changes
    # positions shape: (N, T) - compute differences along time axis
    position_changes = positions[:, 1:] - positions[:, :-1]  # (N, T-1)
    smoothing_penalty = jnp.mean(position_changes ** 2)

    # Total loss = Normalized Entropic Loss + λ * Smoothness Penalty
    # Both terms are now ≥ 0, following ML conventions
    loss = entropic_loss_val + smoothing_weight * smoothing_penalty

    # Position change statistics for monitoring
    mean_abs_change = jnp.mean(jnp.abs(position_changes))
    max_abs_change = jnp.max(jnp.abs(position_changes))

    # Variance reduction ratio (key performance metric)
    var_reduction = 1.0 - jnp.var(pnl) / (jnp.var(unhedged_pnl) + 1e-8)

    metrics = {
        "loss": loss,  # Always ≥ 0 (normalized)
        "entropic_loss": entropic_loss_val,  # Always ≥ 0
        "hedged_risk": hedged_risk,  # Raw entropic risk (can be negative)
        "unhedged_risk": unhedged_risk,  # Baseline risk
        "risk_improvement": unhedged_risk - hedged_risk,  # Positive = better
        "smoothing_penalty": smoothing_penalty,
        "mean_pnl": jnp.mean(pnl),
        "std_pnl": jnp.std(pnl),
        "mean_unhedged_pnl": jnp.mean(unhedged_pnl),
        "std_unhedged_pnl": jnp.std(unhedged_pnl),
        "var_reduction": var_reduction,  # 1.0 = perfect hedge
        "mean_payoff": jnp.mean(payoffs),
        "mean_position": jnp.mean(jnp.abs(positions)),
        "max_position": jnp.max(jnp.abs(positions)),
        "mean_position_change": mean_abs_change,
        "max_position_change": max_abs_change,
    }

    return loss, metrics


# =============================================================================
# Training Loop
# =============================================================================


@eqx.filter_jit
def _train_step(
    agent: DeepHedgingAgent,
    sde: NeuralSDE,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    payoff_fn: Callable,
    ts: Float[Array, " T"],
    x0: Float[Array, " d"],
    transaction_cost_bps: float,
    risk_aversion: float,
    num_paths: int,
    key: PRNGKeyArray,
    smoothing_weight: float = 0.1,
    strike: float | None = None,
    S_0: float | None = None,
) -> tuple[DeepHedgingAgent, optax.OptState, dict[str, Any]]:
    """
    Single training step for the Deep Hedging agent.

    Computes gradients only with respect to agent parameters,
    keeping the SDE frozen.
    """

    def loss_wrapper(agent: DeepHedgingAgent) -> tuple[Float[Array, ""], dict]:
        return hedging_loss(
            agent,
            sde,
            payoff_fn,
            ts,
            x0,
            transaction_cost_bps,
            risk_aversion,
            num_paths,
            key=key,
            smoothing_weight=smoothing_weight,
            strike=strike,
            S_0=S_0,
        )

    # Compute loss and gradients (only for agent)
    (loss, metrics), grads = eqx.filter_value_and_grad(loss_wrapper, has_aux=True)(agent)

    # ================================================================
    # GRADIENT CLIPPING: Prevent gradient explosion
    # ================================================================
    # Even with scale-invariant loss, there can be occasional gradient spikes
    # from extreme market scenarios. Clipping prevents these from killing the network.
    max_grad_norm = 1.0
    grad_norm = optax.global_norm(grads)

    # Clip gradients by global norm
    def clip_grads(g: Any) -> Any:
        """Clip gradients to max_grad_norm."""
        if eqx.is_array(g):
            scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-8))
            return g * scale
        return g

    grads_clipped = jax.tree.map(clip_grads, grads)
    clipped_grad_norm = optax.global_norm(grads_clipped)

    # Update agent parameters with clipped gradients
    updates, new_opt_state = optimizer.update(
        grads_clipped,
        opt_state,
        eqx.filter(agent, eqx.is_array),
    )
    new_agent = eqx.apply_updates(agent, updates)

    metrics["grad_norm"] = grad_norm
    metrics["grad_norm_clipped"] = clipped_grad_norm

    return new_agent, new_opt_state, metrics


def train_hedger(
    agent: DeepHedgingAgent,
    sde: NeuralSDE,
    payoff_fn: Callable[[Float[Array, "N d"]], Float[Array, " N"]],
    x0: Float[Array, " d"],
    config: HedgerConfig | None = None,
    *,
    key: PRNGKeyArray,
) -> tuple[DeepHedgingAgent, list[dict[str, Any]]]:
    """
    Train the Deep Hedging agent.

    The agent learns to minimize entropic loss by optimally hedging
    the derivative across simulated market paths.

    Args:
        agent: Initial Deep Hedging agent
        sde: Trained Neural SDE market model (frozen during training)
        payoff_fn: Derivative payoff function
        x0: Initial market state for simulations
        config: Training configuration (defaults to HedgerConfig())
        key: JAX PRNG key

    Returns:
        Tuple of (trained_agent, training_history)

    Example:
        >>> # Setup
        >>> key = jax.random.PRNGKey(0)
        >>> sde = NeuralSDE(state_dim=4, key=jax.random.PRNGKey(1))
        >>> agent = DeepHedgingAgent(market_dim=4, key=jax.random.PRNGKey(2))
        >>> payoff = EuropeanCallPayoff(strike=0.11)
        >>> x0 = jnp.array([0.1125, 0.11, 0.108, 0.105])
        >>>
        >>> # Train
        >>> trained_agent, history = train_hedger(
        ...     agent, sde, payoff, x0,
        ...     config=HedgerConfig(num_epochs=100),
        ...     key=key
        ... )
    """
    if config is None:
        config = HedgerConfig()

    logger.info("=" * 60)
    logger.info("Deep Hedging Training")
    logger.info("=" * 60)
    logger.info(f"Risk aversion (γ): {config.risk_aversion}")
    logger.info(f"Transaction cost: {config.transaction_cost_bps} bps")
    logger.info(f"Smoothing weight (λ): {config.smoothing_weight}")
    logger.info(f"Batch size: {config.batch_size} paths")
    logger.info(f"Time steps: {config.num_time_steps}")
    logger.info(f"Maturity: {config.maturity} years")

    # Create time grid
    ts = jnp.linspace(0, config.maturity, config.num_time_steps)

    # Initialize optimizer
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate=config.learning_rate),
    )
    opt_state = optimizer.init(eqx.filter(agent, eqx.is_array))

    history = []

    logger.info("\nStarting training...")
    for epoch in tqdm(range(config.num_epochs), desc="Training"):
        key, step_key = jax.random.split(key)

        agent, opt_state, metrics = _train_step(
            agent,
            sde,
            opt_state,
            optimizer,
            payoff_fn,
            ts,
            x0,
            config.transaction_cost_bps,
            config.risk_aversion,
            config.batch_size,
            step_key,
            config.smoothing_weight,
        )

        # Convert JAX arrays to Python floats for logging
        metrics_python = {k: float(v) for k, v in metrics.items()}
        history.append(metrics_python)

        # Check for NaN
        if jnp.isnan(metrics["loss"]):
            logger.error(f"Loss became NaN at epoch {epoch}. Stopping.")
            break

        if (epoch + 1) % config.log_every == 0:
            logger.info(
                f"Epoch {epoch+1}/{config.num_epochs} | "
                f"Loss: {metrics_python['loss']:.4f} | "
                f"VarRed: {metrics_python['var_reduction']*100:.1f}% | "
                f"Smooth: {metrics_python['smoothing_penalty']:.4f} | "
                f"Mean PnL: {metrics_python['mean_pnl']:.4f}"
            )

    logger.info("\nTraining complete!")
    logger.info(f"Final loss: {history[-1]['loss']:.4f} (always >= 0)")
    logger.info(f"  - Entropic loss: {history[-1]['entropic_loss']:.4f}")
    logger.info(f"  - Smoothing penalty: {history[-1]['smoothing_penalty']:.4f}")
    logger.info(f"Variance reduction: {history[-1]['var_reduction']*100:.1f}%")
    logger.info(f"Final mean PnL: {history[-1]['mean_pnl']:.4f}")
    logger.info(f"Mean position change: {history[-1]['mean_position_change']:.4f}")

    return agent, history


def evaluate_hedger(
    agent: DeepHedgingAgent,
    sde: NeuralSDE,
    payoff_fn: Callable[[Float[Array, "N d"]], Float[Array, " N"]],
    x0: Float[Array, " d"],
    num_paths: int = 10000,
    config: HedgerConfig | None = None,
    *,
    key: PRNGKeyArray,
) -> HedgingResult:
    """
    Evaluate the trained Deep Hedging agent.

    Generates a large number of Monte Carlo paths and computes
    comprehensive hedging performance metrics.

    Args:
        agent: Trained Deep Hedging agent
        sde: Neural SDE market model
        payoff_fn: Derivative payoff function
        x0: Initial market state
        num_paths: Number of evaluation paths
        config: Configuration (for time grid)
        key: JAX PRNG key

    Returns:
        HedgingResult with performance metrics
    """
    if config is None:
        config = HedgerConfig()

    ts = jnp.linspace(0, config.maturity, config.num_time_steps)

    # Generate paths
    prices = sde.sample_paths(ts, x0, num_paths, key=key)

    # Simulate hedging
    pnl, portfolio_values, positions = simulate_hedging_pnl(
        agent,
        prices,
        payoff_fn,
        transaction_cost_bps=config.transaction_cost_bps,
        maturity=config.maturity,
    )

    # Compute payoffs
    payoffs = jax.vmap(lambda p: payoff_fn(p[-1].reshape(1, -1))[0])(prices)

    # Risk metrics
    sorted_pnl = jnp.sort(pnl)
    var_idx = int(0.05 * num_paths)
    var_95 = -sorted_pnl[var_idx]  # 95% VaR (loss)
    cvar_95 = -jnp.mean(sorted_pnl[:var_idx])  # Expected shortfall

    return HedgingResult(
        pnl=pnl,
        portfolio_values=portfolio_values,
        positions=positions,
        payoffs=payoffs,
        mean_pnl=float(jnp.mean(pnl)),
        std_pnl=float(jnp.std(pnl)),
        var_95=float(var_95),
        cvar_95=float(cvar_95),
    )


# =============================================================================
# Factory Functions
# =============================================================================


def create_hedging_agent(
    sde: NeuralSDE,
    config: HedgerConfig | None = None,
    *,
    key: PRNGKeyArray,
) -> DeepHedgingAgent:
    """
    Create a Deep Hedging agent compatible with a given Neural SDE.

    Args:
        sde: Neural SDE market model
        config: Agent configuration
        key: JAX PRNG key

    Returns:
        Initialized DeepHedgingAgent
    """
    if config is None:
        config = HedgerConfig()

    return DeepHedgingAgent(
        market_dim=sde.state_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        use_gru=config.use_gru,
        position_limit=config.position_limit,
        allow_short=config.allow_short,
        key=key,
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
    "evaluate_hedger",
    "HedgerConfig",
    "HedgingResult",
    # Payoffs
    "EuropeanCallPayoff",
    "EuropeanPutPayoff",
    "SwapPayoff",
    # Factory
    "create_hedging_agent",
]

