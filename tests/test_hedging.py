"""
Tests for Deep Hedging Module
==============================

Tests the Deep Hedging agent, loss functions, and training utilities.
"""

import jax
import jax.numpy as jnp
import pytest

from src.hedging.deep_hedger import (
    DeepHedgingAgent,
    EuropeanCallPayoff,
    EuropeanPutPayoff,
    SwapPayoff,
    HedgerConfig,
    entropic_loss,
    simulate_hedging_pnl,
    hedging_loss,
    create_hedging_agent,
)
from src.models.sde import NeuralSDE


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def key():
    """JAX PRNG key for tests."""
    return jax.random.PRNGKey(42)


@pytest.fixture
def agent(key):
    """Create a test Deep Hedging agent."""
    return DeepHedgingAgent(
        market_dim=4,
        hidden_dim=32,
        num_layers=2,
        use_gru=True,
        key=key,
    )


@pytest.fixture
def sde(key):
    """Create a test Neural SDE."""
    return NeuralSDE(
        state_dim=4,
        noise_dim=4,
        hidden_dims=[32, 32],
        key=key,
    )


@pytest.fixture
def call_payoff():
    """European call payoff function."""
    return EuropeanCallPayoff(strike=0.11, notional=1.0)


@pytest.fixture
def x0():
    """Initial market state (TIIE-like rates)."""
    return jnp.array([0.1125, 0.11, 0.108, 0.105])


# =============================================================================
# Payoff Function Tests
# =============================================================================


class TestPayoffFunctions:
    """Tests for derivative payoff functions."""

    def test_european_call_itm(self):
        """European call payoff for in-the-money case."""
        payoff_fn = EuropeanCallPayoff(strike=100.0)
        S_T = jnp.array([[110.0]])
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 10.0)

    def test_european_call_otm(self):
        """European call payoff for out-of-the-money case."""
        payoff_fn = EuropeanCallPayoff(strike=100.0)
        S_T = jnp.array([[90.0]])
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 0.0)

    def test_european_call_atm(self):
        """European call payoff for at-the-money case."""
        payoff_fn = EuropeanCallPayoff(strike=100.0)
        S_T = jnp.array([[100.0]])
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 0.0)

    def test_european_put_itm(self):
        """European put payoff for in-the-money case."""
        payoff_fn = EuropeanPutPayoff(strike=100.0)
        S_T = jnp.array([[90.0]])
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 10.0)

    def test_european_put_otm(self):
        """European put payoff for out-of-the-money case."""
        payoff_fn = EuropeanPutPayoff(strike=100.0)
        S_T = jnp.array([[110.0]])
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 0.0)

    def test_swap_payoff_pay_fixed(self):
        """Swap payoff for pay-fixed case."""
        payoff_fn = SwapPayoff(fixed_rate=0.05, pay_fixed=True)
        S_T = jnp.array([[0.06]])  # Floating rate is 6%
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], 0.01)  # Receive 6%, pay 5%

    def test_swap_payoff_receive_fixed(self):
        """Swap payoff for receive-fixed case."""
        payoff_fn = SwapPayoff(fixed_rate=0.05, pay_fixed=False)
        S_T = jnp.array([[0.06]])  # Floating rate is 6%
        result = payoff_fn(S_T)
        assert jnp.isclose(result[0], -0.01)  # Receive 5%, pay 6%

    def test_payoff_batched(self):
        """Payoff functions handle batched inputs."""
        payoff_fn = EuropeanCallPayoff(strike=100.0)
        S_T = jnp.array([[110.0], [90.0], [105.0]])
        result = payoff_fn(S_T)
        expected = jnp.array([10.0, 0.0, 5.0])
        assert jnp.allclose(result, expected)


# =============================================================================
# Agent Tests
# =============================================================================


class TestDeepHedgingAgent:
    """Tests for the Deep Hedging agent."""

    def test_agent_initialization(self, agent):
        """Agent initializes with correct dimensions."""
        assert agent.market_dim == 4
        assert agent.hidden_dim == 32
        assert len(agent.rnn_cells) == 2

    def test_agent_forward_pass(self, agent, key):
        """Agent produces valid hedge positions."""
        y_t = jnp.array([0.11, 0.105, 0.10, 0.095])
        delta_prev = jnp.array(0.5)
        tau = jnp.array(0.5)
        delta_y = jnp.array([0.001, 0.001, 0.001, 0.001])

        hidden = [h.squeeze(0) if h.ndim > 1 else h for h in agent.init_hidden(1)]
        # Handle LSTM tuples
        hidden = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in agent.init_hidden(1)
        ]

        delta_new, new_hidden = agent(y_t, delta_prev, tau, delta_y, hidden)

        # Check position is within bounds
        assert -agent.position_limit <= delta_new <= agent.position_limit
        # Check hidden states have correct shape
        assert len(new_hidden) == 2

    def test_agent_position_limits(self, key):
        """Agent respects position limits."""
        # Agent with no shorts allowed
        agent_no_short = DeepHedgingAgent(
            market_dim=4,
            hidden_dim=16,
            allow_short=False,
            position_limit=0.5,
            key=key,
        )

        y_t = jnp.array([0.11, 0.105, 0.10, 0.095])
        delta_prev = jnp.array(0.0)
        tau = jnp.array(0.5)
        delta_y = jnp.zeros(4)

        hidden = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in agent_no_short.init_hidden(1)
        ]

        delta_new, _ = agent_no_short(y_t, delta_prev, tau, delta_y, hidden)

        # Position should be in [0, 0.5]
        assert 0 <= delta_new <= 0.5

    def test_agent_lstm(self, key):
        """Agent works with LSTM cells."""
        agent_lstm = DeepHedgingAgent(
            market_dim=4,
            hidden_dim=16,
            use_gru=False,  # Use LSTM
            key=key,
        )

        y_t = jnp.array([0.11, 0.105, 0.10, 0.095])
        delta_prev = jnp.array(0.0)
        tau = jnp.array(0.5)
        delta_y = jnp.zeros(4)

        # LSTM returns tuples (h, c) for hidden states
        hidden = agent_lstm.init_hidden(1)
        hidden = [
            (h[0].squeeze(0), h[1].squeeze(0)) if isinstance(h, tuple) else h.squeeze(0)
            for h in hidden
        ]

        delta_new, new_hidden = agent_lstm(y_t, delta_prev, tau, delta_y, hidden)

        assert isinstance(delta_new, jax.Array)
        # Check LSTM hidden states are tuples
        for h in new_hidden:
            assert isinstance(h, tuple)


# =============================================================================
# Entropic Loss Tests
# =============================================================================


class TestEntropicLoss:
    """Tests for the entropic loss function."""

    def test_entropic_loss_basic(self):
        """Entropic loss is computed correctly."""
        pnl = jnp.array([1.0, -1.0, 0.0, 0.5, -0.5])
        loss = entropic_loss(pnl, risk_aversion=1.0)

        # Loss should be finite
        assert jnp.isfinite(loss)

    def test_entropic_loss_risk_aversion(self):
        """Higher risk aversion increases loss for volatile PnL."""
        # PnL with high variance
        pnl = jnp.array([10.0, -10.0, 5.0, -5.0])

        loss_low_gamma = entropic_loss(pnl, risk_aversion=0.1)
        loss_high_gamma = entropic_loss(pnl, risk_aversion=2.0)

        # Higher risk aversion penalizes variance more
        assert loss_high_gamma > loss_low_gamma

    def test_entropic_loss_zero_gamma_limit(self):
        """Small risk aversion approaches mean (using raw risk measure)."""
        from src.hedging.deep_hedger import entropic_risk_measure

        pnl = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])

        # With very small gamma, raw risk measure should approach -mean(pnl)
        risk = entropic_risk_measure(pnl, risk_aversion=0.001)
        expected = -jnp.mean(pnl)

        assert jnp.isclose(risk, expected, atol=0.01)

    def test_entropic_loss_always_nonnegative(self):
        """Normalized entropic loss is always non-negative."""
        pnl = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        loss = entropic_loss(pnl, risk_aversion=1.0)

        # Loss should always be >= 0 (normalized via softplus)
        assert loss >= 0

    def test_entropic_loss_with_baseline(self):
        """Entropic loss with baseline is clamped to >= 0."""
        pnl_hedged = jnp.array([0.5, 0.6, 0.4, 0.5, 0.5])  # Low variance
        pnl_unhedged = jnp.array([-5.0, -3.0, 2.0, 4.0, 1.0])  # High variance

        loss = entropic_loss(pnl_hedged, risk_aversion=1.0, baseline_pnl=pnl_unhedged)

        # Hedged is better, so loss should be 0 (clamped)
        assert loss >= 0


# =============================================================================
# Hedging Simulation Tests
# =============================================================================


class TestHedgingSimulation:
    """Tests for hedging simulation."""

    def test_simulate_hedging_pnl_shapes(self, agent, call_payoff, key):
        """Hedging simulation produces correct output shapes."""
        N, T, d = 10, 50, 4
        prices = jax.random.uniform(key, (N, T, d), minval=0.08, maxval=0.15)

        pnl, portfolio_values, positions = simulate_hedging_pnl(
            agent,
            prices,
            call_payoff,
            transaction_cost_bps=5.0,
            maturity=1.0,
        )

        assert pnl.shape == (N,)
        assert portfolio_values.shape == (N, T)
        assert positions.shape == (N, T)

    def test_simulate_hedging_pnl_finite(self, agent, call_payoff, key):
        """Hedging simulation produces finite values."""
        N, T, d = 10, 50, 4
        prices = jax.random.uniform(key, (N, T, d), minval=0.08, maxval=0.15)

        pnl, portfolio_values, positions = simulate_hedging_pnl(
            agent,
            prices,
            call_payoff,
            transaction_cost_bps=5.0,
            maturity=1.0,
        )

        assert jnp.all(jnp.isfinite(pnl))
        assert jnp.all(jnp.isfinite(portfolio_values))
        assert jnp.all(jnp.isfinite(positions))


# =============================================================================
# Hedging Loss Tests
# =============================================================================


class TestHedgingLoss:
    """Tests for the hedging loss function."""

    def test_hedging_loss_computes(self, agent, sde, call_payoff, x0, key):
        """Hedging loss computes without errors."""
        ts = jnp.linspace(0, 1.0, 50)

        loss, metrics = hedging_loss(
            agent,
            sde,
            call_payoff,
            ts,
            x0,
            transaction_cost_bps=5.0,
            risk_aversion=1.0,
            num_paths=10,
            key=key,
        )

        assert jnp.isfinite(loss)
        assert "mean_pnl" in metrics
        assert "std_pnl" in metrics

    def test_hedging_loss_differentiable(self, agent, sde, call_payoff, x0, key):
        """Hedging loss is differentiable with respect to agent."""
        ts = jnp.linspace(0, 1.0, 20)

        def loss_fn(agent):
            loss, _ = hedging_loss(
                agent,
                sde,
                call_payoff,
                ts,
                x0,
                transaction_cost_bps=5.0,
                risk_aversion=1.0,
                num_paths=5,
                key=key,
            )
            return loss

        # Compute gradients
        grads = eqx.filter_grad(loss_fn)(agent)

        # Check some gradients are non-zero
        grad_leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
        has_nonzero_grad = any(jnp.any(g != 0) for g in grad_leaves)
        assert has_nonzero_grad


# =============================================================================
# Factory Function Tests
# =============================================================================


class TestFactoryFunctions:
    """Tests for factory functions."""

    def test_create_hedging_agent(self, sde, key):
        """Factory creates compatible agent."""
        agent = create_hedging_agent(sde, key=key)

        assert agent.market_dim == sde.state_dim
        assert isinstance(agent, DeepHedgingAgent)


# =============================================================================
# Configuration Tests
# =============================================================================


class TestHedgerConfig:
    """Tests for HedgerConfig."""

    def test_default_config(self):
        """Default config has valid values."""
        config = HedgerConfig()

        assert config.hidden_dim > 0
        assert config.risk_aversion > 0
        assert config.transaction_cost_bps >= 0
        assert config.learning_rate > 0

    def test_custom_config(self):
        """Custom config values are accepted."""
        config = HedgerConfig(
            hidden_dim=128,
            risk_aversion=2.0,
            transaction_cost_bps=10.0,
            batch_size=512,
        )

        assert config.hidden_dim == 128
        assert config.risk_aversion == 2.0
        assert config.transaction_cost_bps == 10.0
        assert config.batch_size == 512


# Import equinox for gradient tests
import equinox as eqx

